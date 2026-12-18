# FSR4 4.0.2 近似路线离线评估与 pass 级 manifest（2026-12-18）

任务：`kc-fsr402-approx`（owner kc-conv）。目标是在稠密 cvt/quant 内核（kc-asm）落地前，先离线回答：
1) 14 pass 的机器可读 manifest（op/dtype/shape/scale/权重/等价分解/图缺口/分阶段计划）；
2) 用 stock f16 相位卷积 + f16 求和 + 量化替代 p0/p3/p6/p9/p11/p13 时，逐 pass 与端到端误差是否可接受；
3) 最小新原语清单与建议。

全部离线（无设备/adt），权重/模型只读。产出脚本与数据：
- `tools/xmnpu_fsr402_manifest.py` -> `artifacts/xmnpu/fsr402_manifest/fsr402_manifest.json`（14 passes / 10 gaps / staged_plan / accuracy_summary，306 KB）
- `tools/xmnpu_fsr402_approx.py` -> `artifacts/xmnpu/fsr402_approx/approx_results.json`（66 KB，含完整 per-pass/chain/attribution 指标）
- 参考精度验证：`fsr4_ref.run_model` 在 `tools/fsr4/tests/fsr4_ref_64x40_seed0.npz` 与 `fsr4_ref_320x240_seed7.npz`
  上 **14 pass 全部 bit-exact**（f16 按 uint16 位比较、i8 按值比较；已导出的 `passNN_scales` 与参考 scales 全等；
  manifest `weight_verification_ok=true`，weights sha/长度校验通过）。
- 复现：
  ```
  tools/mlvenv/bin/python tools/xmnpu_fsr402_approx.py \
    --out artifacts/xmnpu/fsr402_approx/approx_results.json
  tools/mlvenv/bin/python tools/xmnpu_fsr402_manifest.py \
    --out artifacts/xmnpu/fsr402_manifest/fsr402_manifest.json \
    --results artifacts/xmnpu/fsr402_approx/approx_results.json
  ```
  （两尺寸 total 约 10.3 s 离线运行；manifest 重建约数秒。）

---

## 1. Manifest 覆盖度

### 1.1 14 pass 清单（1080p，逻辑 NHWC）

| pass | op | 输入 dtype/scale | 输出 dtype / 逻辑 WHC | 输出 scale 模式 | 权重/偏置 | 等价分解（manifest `decomposition`） |
|---|---|---|---|---|---|---|
| p00 | conv2d_k2s2b_fp16 | f16 raw (1920,1080,7 storage 8) | i8 (960,540,16) | per_tensor 0.012475206516683102 | f16 raw [2,2,7,16] + f16 bias[16] | pad C 8→16 + 4 gather 相位 + 4×f16 1x1 conv（f32 acc→f16）+ `tile_add_f16` 树 + dense f16→i8 quant |
| p01 | convnext_block | i8 (960,540,16) in_scale 0.0124752 | i8 (960,540,16) | per_tensor | 3 个 i8 conv (3x3/1x1/1x1) + bias | i8 精确 body：conv3x3 + conv1x1+ReLU + conv1x1+residual；需 ReLU clamp、residual-before-quant |
| p02 | convnext_block | i8 (960,540,16) | i8 (960,540,16) | per_tensor | 同上 | 同上 |
| p03 | conv2d_k2s2b_quantized_output | i8 (960,540,16) in_scale 0.021448098123073578 | i8 (480,270,32) | grouped 两半 0.015869587659835815 / 0.016404252499341965 | i8 raw [2,2,16,32] w_scale 0.0033439691178500652 + f16 bias[32] | 4 gather 相位 + dense cvt i8→f16 + 4×f16 1x1 (16→32) + f16 树和 + dense i8 分组 quant |
| p04 | fasternet_block | i8 (480,270,32) in_scale 0.0214481 | i8 (480,270,32) | grouped 两半 | partial 3x3 group=2 (16→16) + 1x1 32→64 + 1x1 64→32 | FNB body：partial conv + raw copy/concat + expand+ReLU + contract + residual + grouped quant |
| p05 | fasternet_block | i8 (480,270,32) | i8 (480,270,32) | per_tensor | 同上 | 同上 |
| p06 | conv2d_k2s2b_quantized_output | i8 (480,270,32) in_scale 0.017254404723644257 | i8 (240,135,64) | grouped 两半 0.017495272681117058 / 0.025647982954978943 | i8 raw [2,2,32,64] w_scale 0.003348411526530981 + f16 bias[64] | 同 p03（16→64 相位 conv） |
| p07 | fasternet_block | i8 (240,135,64) in_scale 0.0172544 | i8 (240,135,64) | grouped 两半 | partial 3x3 group=4 + expand/contract | FNB body（C=64 分组需拆 4×(C16→OC8)+Slice 或自研） |
| p08 | fasternet_block | i8 (240,135,64) | i8 (240,135,64) | grouped 两半 | 同上 | 同上 |
| p09 | fasternet_block_ct2d_add | 输入 FNB 输出 i8 (240,135,64) + skip i8 (480,270,32) scale 0.0172544047 | i8 (480,270,32) | grouped 两半 0.02135251834988594 / 0.028955304995179176 | FNB 权重 + CT2D i8 [2,2,64,32] w_scale 0.0028017559088766576 + bias[32] | FNB body (groups=1) + CT2D 4 相位 1x1 + skip 加 + 两半 quant + interleave |
| p10 | fasternet_block | i8 (480,270,32) | i8 (480,270,32) | grouped 两半 | FNB C=32 | 同 p04/p05 |
| p11 | fasternet_block_ct2d_add | 输入 FNB i8 + skip i8 (960,540,16) scale 0.0214480981 | i8 (960,540,16) | per_tensor 0.024364154785871506 | CT2D i8 [2,2,32,16] w_scale 0.0028482277411967516 + bias[16] | FNB body + CT2D + skip 加 + 单 scale quant + interleave |
| p12 | convnext_block | i8 (960,540,16) in_scale 0.024364154785871506 | i8 (960,540,16) | per_tensor 0.03317117691040039 | 3 i8 conv (3x3 16→16, 1x1 16→32, 1x1 32→16) | CNB body 同 p01/p02 |
| p13 | convnext_block_ct2d | i8 (960,540,16) in_scale 0.03317117691040039（CNB body）→ CT2D 输入 cnbOutputScale=0.12926477193832397 | f16 (1920,1080,8) | none（f16 输出） | CNB 权重 + CT2D i8 [2,2,16,8] w_scale 0.00706574646756053 + f16 bias[8] | CNB body + CT2D i8→f16：a16=f16(acc*cnbScale*wScale)，out=f16(a16+bias16) + interleave |

完整 dtype/shape/byte-strides/每层 kernel/pad/scale/weight 文件路径/scale ranges 见 manifest 的 `passes[*]` 与 `accuracy_summary.definitions`；
`route_summary` 记录 6 个 special pass (`stock_f16_approx_passes=[0,3,6,9,11,13]`) 与 8 个 exact i8 body pass (`unchanged_i8_body_passes=[1,2,4,5,7,8,10,12]`)。

### 1.2 图操作缺口清单（manifest `gaps`，10 项）

| gap | 需求 | 影响 pass | blocking |
|---|---|---|---|
| `G_dense_cvt_i8_f16` | 稠密 i8→f16（4 元素/8 字节或 f16x2 写出；现有 CVT 内核稀疏 4B lane） | 3,6,9,11,13 | 是 |
| `G_dense_quant_f16_i8` | 稠密 f16→i8 RNE quant + bias + per-channel/两半 scale（clamp -128..127） | 0,3,6,9,11 | 是 |
| `G_dense_f16_epilogue` | 稠密 f16 bias/scale/两步舍入（p13）与 skip 混合 epilogue | 9,11,13 | 否 |
| `G_relu_clamp_i8` | i8 域 max(0)/min(127)（L1 expand 后 ReluClampS8） | 1,2,4,5,7,8,9,10,11,12,13 | 是 |
| `G_residual_add_epilogue` | quant 前残差加（i8 residual*res_scale + conv acc*scale + bias）/ skip add | 1,2,4,5,7,8,9,10,11,12,13 | 是 |
| `G_grouped_partial_conv_concat` | grouped partial 3x3 + raw 16ch copy + 通道拼接（可 Slice+双 1x1 sum 免 Concat） | 4,5,7,8,9,10,11 | 是 |
| `G_grouped_output_quant` | 两半 scale quant（q0/q1） | 3,4,6,7,8,9,10 | 是 |
| `G_stride2_conv_exact` | 精确 stride2 dense conv（p0 f16→f32 acc；p3/p6 i8→i32 acc） | 0,3,6 | 是（精确路线） |
| `G_ct2d_int32_interleave` | 精确 CT2D 2x2：i32/i32 相位累加 + skip/bias/quant + 交错 | 9,11,13 | 是（精确路线） |
| `G_interleave_gather` | 相位交错写回（gather K≤64 分块已真机验证，全宽需分块） | 9,11,13 | 否（task-3 已有 gather 分块原型） |

`staged_plan`（manifest，5 阶段）：
- stage 0 `offline_phase_math`：**done**（stride2/CT2D 相位等式、本近似评估）。
- stage 1 `minimal_pass0_e2e`：pass 0，缺口仅 `G_dense_quant_f16_i8`；p0 已有真机原型（host quant），补 dense quant 即可全设备。
- stage 2 `special_passes_approx`：p3,p6,p9,p11,p13，缺口 dense cvt i8→f16 / dense quant / dense f16 epilogue。
- stage 3 `full_chain_body_ops`：剩余 8 body pass，缺口 partial conv concat / ReLU clamp / residual add / grouped quant。
- stage 4 `exact_custom_kernels`：若近似误差不可接受，自研 f32/int32 累加的 stride2/CT2D 内核。

### 1.3 现有 xmnpu 原语（manifest `existing_primitives`）
- stock convSplitHW（i8 SDP：bias、per-channel scale、两半/单 scale、模式 p17/p18 1..8、s4 TMA box ≤256 float）覆盖 i8 1x1/3x3 C=16/32/64、OC%16==0 的 body 卷积；f16 1x1 conv 已有 raw/graph 节点。
- Gather（K≤64，越界填 0，f16/i8 8/8 真机 PASS）、Slice、tile_add_f16/f32、stock conv f16、tile/ALU 内核；**不存在的关键融合原语**即上表 gaps。

---

## 2. 离线近似定义（`tools/xmnpu_fsr402_approx.py`）

对 6 个 special pass 用 f16 相位近似替代，其余 8 pass 仍执行精确 i8 body（但输入为上游近似输出，模拟真实级联）：

- **相位索引**：`(ky,kx) ∈ {(0,0),(0,1),(1,0),(1,1)}`；p0/p3/p6 是 stride2 conv 的 4 个输入采样相位；
  p9/p11/p13 CT2D 是 4 个输出相位。相位和统一为树形 `(p00+p01)+(p10+p11)`，与原型 `tile_add_f16` 树一致。
- **primary（stock 路线主近似）**：每相位 1x1 f16 conv（输入 f16，权重为 `round_f16(w_i8 * w_scale)`；p0 权重为 f16 raw，
  C pad 7→16，通道 7..15=0）用 **f32 累加**（对标 dot2add 成对通道顺序）后写回 **f16**；4 相位用 f16 树形相加；
  epilogue 用 f32 做 `(sum*in_scale + bias)`（p0 为 `(sum+bias)`）、skip add、除以 out_scale，然后 `RNE` 量化到 int8
  clamp [-128,127]；p3/p6/p9 按输出通道两半分别 scale，p11/p0 单 scale。p13 输出 f16 两步舍入：
  `a16=f16(acc16*cnbOutputScale*w3_scale)`，`out=f16(a16+bias16)`。
- **f16acc**：与 primary 相同，但相位卷积用**纯 f16 顺序累加**（每乘加四舍五入到 f16），f16 树和，f32 epilogue。
- **f32sum（理想相位分解诊断）**：权重 f32 反量化（p0 仍 f16 raw）、相位累加与求和全 f32，epilogue f32；不做 f16 相位舍入与
  f16 权重舍入。p13 仍按参考输出 f16 两步舍入。用于分离“相位/求和精度”与“f16 舍入”。
- **f16epi**：primary 相位/树和，之后 epilogue 的乘加也舍入到 f16 再量化（p0: f16(sum+bias)；p3/p6: f16(f16(s*in_scale)+bias)；
  p9/p11: f16(f16(s*fnb_scale)+bias+f16(skip*skip_scale))；p13: f16(f16(s*f16(cnb_scale))+bias16)）。
- **wrong_phase_independent_quant（错误路线）**：p0/p3/p6 每个相位先独立量化到最终输出 scale 的 int8（clamp），
  再反量化求和 + bias 后重定量化。用来验证“必须求和后量化”。

误差指标：i8 为 mismatch 数/比例（整张量元素；另含像素级 any-channel 比例）与 maxabs LSB/dequant；
f16 为 value mismatch（d!=0）、bit mismatch（uint16）、maxabs、MAE、RMSE、PSNR（peak = exact final 的 max|v|，不是 1.0）。
两个测试尺寸：64x40（seed0，exact final peak=21.78125，20480 元素）与 320x240（seed7，peak=25.78125，614400 元素）。

---

## 3. 逐 pass 孤立误差（精确输入 → 近似输出 vs 精确输出）

`mismatch%` 为该 pass 输出元素不匹配比例；i8 的 max 为 LSB；p13 为 f16（括号为 PSNR/最大绝对误差）。

### 64x40（seed0）

| pass | 输出元素 | primary | f16acc | f32sum | f16epi | wrong route |
|---|---|---|---|---|---|---|
| p00 | 10240 i8 | 128 (1.250%), max1 | 250 (2.441%), max1 | **0** | 159 (1.553%), max1 | 4442 (43.38%), max2 |
| p03 | 5120 i8 | 89 (1.738%), max1 | 155 (3.027%), max1 | **0** | 105 (2.051%), max1 | 2259 (44.12%), max4 |
| p06 | 2560 i8 | 31 (1.211%), max1 | 71 (2.773%), max1 | **0** | 51 (1.992%), max1 | 1090 (42.58%), max2 |
| p09 | 5120 i8 | 31 (0.605%), max1 | 109 (2.129%), max1 | **0** | 62 (1.211%), max1 | — |
| p11 | 10240 i8 | 48 (0.469%), max1 | 136 (1.328%), max1 | **0** | 170 (1.660%), max1 | — |
| p13 | 20480 f16 | 8537 (41.685%), max0.015625 (88.55 dB) | 13415 (65.503%), max0.03125 (82.38 dB) | 19 (0.093%), max0.000977 (121.87 dB) | 8569 (41.841%), max0.015625 (88.86 dB) | — |

### 320x240（seed7）

| pass | 输出元素 | primary | f16acc | f32sum | f16epi | wrong route |
|---|---|---|---|---|---|---|
| p00 | 307200 i8 | 4368 (1.422%), max1 | 7217 (2.349%), max1 | **0** | 4830 (1.572%), max1 | 132489 (43.13%), max3 |
| p03 | 153600 i8 | 2561 (1.667%), max1 | 4576 (2.979%), max1 | **0** | 3184 (2.073%), max1 | 67417 (43.89%), max21 |
| p06 | 76800 i8 | 1095 (1.426%), max1 | 2140 (2.786%), max1 | **3 (0.0039%)**, max1 | 1398 (1.820%), max1 | 32133 (41.84%), max2 |
| p09 | 153600 i8 | 844 (0.549%), max1 | 3033 (1.975%), max1 | **0** | 1851 (1.205%), max1 | — |
| p11 | 307200 i8 | 1444 (0.470%), max1 | 3858 (1.256%), max1 | **0** | 4546 (1.480%), max1 | — |
| p13 | 614400 f16 | 257309 (41.880%), max0.015625 (90.47 dB) | 402842 (65.567%), max0.046875 (84.54 dB) | 452 (0.0736%), max0.007813 (120.47 dB) | 259771 (42.280%), max0.015625 (90.63 dB) | — |

**孤立结论**
- 若逐相位独立量化（wrong route），i8 mismatch 42–44%、max 可达 21 LSB；**必须相位求和后单次量化**。
- stock 路线两种 f16 模型（primary / f16acc）在 i8 special pass 上各产生 0.5–1.7%（主）或 1.3–3.0%（f16acc）的 1-LSB 翻转；
  p0/p3/p6 这些 i8 量化边界翻转在后续 pass 被继续放大。
- 纯 f16 相位到 i8（f16acc）明显比 f32→f16 差（约 2 倍 i8 mismatch）；f16epi 与 primary 同量级（略差）。
- f32sum 在 p0/p3/p9/p11 上 exact，在 p6 上 0/3 个 1-LSB、p13 上 19/452（≤1 ulp）；说明相位/求和精度是主要误差来源，
  f16 权重+相位写回+求和舍入导致了约 1–2% 的量化边界翻转（而 p13 的误差主要是 f16 输出本身的粒度，最大 0.015625）。
- p13 f16 输出的 41.9% mismatch 看似高，但最大只差 1–2 个 f16 ulp（PSNR 88.5–90.5 dB），远小于 i8 域翻转传播后的最终误差。

---

## 4. 整链（14 pass）端到端误差

### 4.1 最终输出 vs exact final（两个尺寸；peak 见上）

| 变体 | 64x40 value mismatch | maxabs / MAE / RMSE | PSNR | 320x240 value mismatch | maxabs / MAE / RMSE | PSNR |
|---|---|---|---|---|---|---|
| **primary** | 20275/20480 **98.999%** | 1.2832 / 0.05256 / 0.09099 | **47.58 dB** | 609110/614400 **99.139%** | 1.6797 / 0.05162 / 0.08675 | **49.46 dB** |
| f16acc | 20328 (99.258%) | 1.4688 / 0.05532 / 0.09531 | 47.18 dB | 610170 (99.312%) | 2.0898 / 0.05317 / 0.08961 | 49.18 dB |
| f32sum | 19 (0.093%) | 0.00098 / 5.0e-7 / 1.76e-5 | 121.87 dB | 71476 (11.633%) | 0.7189 / 0.00444 / 0.02083 | 61.85 dB |
| f16epi | 20293 (99.087%) | 1.1211 / 0.05324 / 0.09265 | 47.42 dB | 609234 (99.159%) | 1.6836 / 0.05198 / 0.08708 | 49.43 dB |

像素级（f16 任一通道不等）：primary 64x40 2560/2560=100%，320x240 76798/76800=99.997%；
f32sum 64x40 19/2560=0.742%，320x240 9429/76800=12.277%。
**注意 f32sum 的 320x240 11.6% 不是相位分解错误**：该链在 p06 有 3 个 1-LSB 翻转（f32 求和顺序与参考整数累加+一次乘法
的舍入差），经 p07(39) → p08(343) → p09(2032) → p10(4652) → p11(9089) → p12(15788) → p13(71476) 放大。
即使极少数中间 i8 量化边界翻转也会在 ReLU/后续卷积链中扩散；这也说明**若要 bit-exact，中间累加/量化必须逐位对齐参考**。

### 4.2 各 pass 整链 mismatch 传播（primary / f32sum）

| 64x40 | p00 | p01 | p02 | p03 | p04 | p05 | p06 | p07 | p08 | p09 | p10 | p11 | p12 | p13 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| primary | 128 | 1360 | 4413 | 2529 | 2836 | 3261 | 1403 | 1610 | 1777 | 3525 | 3734 | 6408 | 6699 | 20275 |
| f16acc | 250 | 2324 | 5473 | 2986 | 3018 | 3371 | 1513 | 1658 | 1836 | 3581 | 3780 | 6943 | 6905 | 20328 |
| f32sum | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 19 |
| f16epi | 159 | 1520 | 4611 | 2638 | 2901 | 3290 | 1410 | 1610 | 1756 | 3493 | 3699 | 6576 | 6734 | 20293 |

| 320x240 | p00 | p01 | p02 | p03 | p04 | p05 | p06 | p07 | p08 | p09 | p10 | p11 | p12 | p13 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| primary | 4368 | 46635 | 140155 | 79743 | 86303 | 98070 | 42445 | 49289 | 53236 | 104108 | 111678 | 196670 | 203970 | 609110 |
| f16acc | 7217 | 62533 | 158923 | 87228 | 90913 | 101207 | 43468 | 50009 | 53958 | 105710 | 112876 | 203292 | 208890 | 610170 |
| f32sum | 0 | 0 | 0 | 0 | 0 | 0 | 3 | 39 | 343 | 2032 | 4652 | 9089 | 15788 | 71476 |
| f16epi | 4830 | 49554 | 144219 | 81468 | 87234 | 98438 | 42802 | 49318 | 53154 | 104307 | 111597 | 198331 | 205183 | 609234 |

### 4.3 贡献归因（primary vs exact final；单近似/留一法）

| 64x40 | p00 | p03 | p06 | p09 | p11 | p13 |
|---|---|---|---|---|---|---|
| single (仅该 pass 近似) mismatch% / PSNR | 98.56 / 47.46 | 98.39 / 49.05 | 97.54 / 50.18 | 93.59 / 51.09 | 58.50 / 55.58 | 41.68 / 88.55 |
| LOO (该 pass 精确，其余近似) mismatch% / PSNR | 98.97 / 49.42 | 99.16 / 47.67 | 99.16 / 47.68 | 99.00 / 47.79 | 99.07 / 47.64 | 98.68 / 47.58 |

| 320x240 | p00 | p03 | p06 | p09 | p11 | p13 |
|---|---|---|---|---|---|---|
| single mismatch% / PSNR | 98.78 / 49.48 | 98.18 / 51.29 | 97.87 / 51.63 | 95.60 / 52.58 | 59.74 / 56.78 | 41.88 / 90.47 |
| LOO mismatch% / PSNR | 98.70 / 51.25 | 99.16 / 49.44 | 99.14 / 49.45 | 99.13 / 49.47 | 99.13 / 49.45 | 98.77 / 49.46 |

- 全链错误是**级联误差**：p0 单独近似就把最终 PSNR 拉到 ~47.5/49.5 dB（几乎等于全近似），因为 p0 的 1-LSB 翻转
  经过 p01 3x3 卷积扩展到约 10 倍数量，再经多轮量化/logistic 累积。反过来在 LOO 中把 p0 换成精确可把 PSNR 提高
  +1.84 dB（64x40）/+1.79 dB（320x240），是最大的单 pass 贡献；但其余特殊 pass 仍近似，所以最终值不匹配仍 ~99%。
- p13 单独近似只造成 0.015625 的 f16 最大误差（PSNR 88.5–90.5 dB），说明输出 CT2D epilogue 本身精度高；
  但上游 p11/p9/p0 的错误经 p12/p13 body 放大后在最终 f16 输出上表现为大范围小差异。
- 因此**"只改一个 pass 为精确"不足以让整链 bit-exact**；若目标只是 PSNR ≥ ~49 dB/肉眼容忍，stock f16 近似整链可跑；
  若要求逐位或高 PSNR，必须对全部特殊 pass 做精确/f32 相位累加（或按参考舍入顺序的融合内核）。

### 4.4 与真机 p0 原型的交叉核对
- 真机 p0 原型（`tools/xmnpu_fsr402_p0_probe.py`，stock gather + 4×f16 1x1 conv + tile_add_f16 + host quant）
  此前在设备上对 exact pass00 得 mismatch 129/10240 maxerr=1（离线 primary 仿真为 128/10240，差 1 个元素，
  来自设备 f16 求和/主机量化路径的 1 处差异；sum 输出与 host 不一致 334/20480 值，但只引起 1 个额外 int8 翻转）。
  离线 primary 模型与真机结果半定量一致，故本文整链预测可视为 stock f16 路线实际误差的下限（host quant 为 f32；
  若每 pass 都 host/f32 epilogue 与 primary 同定义）。

---

## 5. 结论与建议

1. **精度判定（stock f16 相位近似路线）**：
   - 单 pass i8 special 层误差约 0.5–1.7%（primary；f16acc 1.3–3.0%），最大 1 LSB；
   - 14 pass 级联后最终 f16 输出 99% 值不匹配，maxabs ~1.3（64x40）/1.7（320x240），PSNR **47.6 / 49.5 dB**
     （peak 21.8 / 25.8）；f16acc 更差（47.2 / 49.2 dB）；f16epi 与 primary 同量级。
   - **若“可接受”= PSNR ≥ 47 dB、无逐位要求**：stock f16 路线可作为一个快速原型；但 99% 值差异与局部 1.7 的 maxabs
     对图像/下游检测是否可接受需 lead 判定。**若要求 bit-exact 或 >60 dB，stock f16 近似不可接受**，必须自研精确相位累加内核。
   - 错误路线（逐相位独立量化）误差 42–44%，明确否定。
2. **精度杠杆**：
   - 最大杠杆是**相位输出/求和不落 f16**：f32sum 诊断在 p0/p3/p9/p11 上孤立完全 exact、p6 近乎 exact、p13 ≤1 ulp；
     代价是需要自研 f32/int32 累加相位 conv 或融合 stride2/CT2D 内核（`G_stride2_conv_exact`、`G_ct2d_int32_interleave`），
     MVS 探针粗估 5–30 ms/层（见 notes/xmnpu-mvs-probe.md）。
   - 若继续 stock f16 路线：避免 f16acc（误差约翻倍）；避免额外 f16 epilogue 舍入（f16epi 无收益）；
     p0 的 7→16 channel pad 与 f16 raw 权重是准确的；多余通道为 0 不贡献误差。
   - 未测试的缓解（需后续评估）：让相位 conv 输出以更大 scale/块浮点存放（减少 f16 舍入翻转）、对 p0–p13 的偏差做
     统计补偿或训练后 scale 重标定；这些不能保证 bit-exact，且会改变权重量化语义，暂不推荐。
   - **极少数量化边界翻转也会级联**（f32sum 的 3 个 p06 翻转→最终 11.6% 值差异）：若要求严格逐位一致，
     必须同时匹配参考的整数/浮点累加顺序与舍入点，不能只去掉 f16 舍入。
3. **最小可实施路线**（按 manifest staged_plan）：
   - **stage 0 已完成**：相位等式、manifest、本近似评估。
   - **stage 1（最短端到端）**：p0 已有真机原型（129/10240 max1）；只差 `G_dense_quant_f16_i8`（稠密 f16→i8 quant，
     含 bias、单 scale）即可整 pass 0 全设备，一个融合 f16 1x1 conv + 量化或 tile+quant 内核。p0 近似误差已是全链主因，
     做 stage 1 后可实测真机最终 PSNR/pass 误差，验证离线预测。
   - **stage 2（6 special 近似）**：补 dense cvt i8→f16（kc-asm）、dense quant f16→i8（含两半 scale 与 bias）、
     dense f16 epilogue（p13 两步舍入 + p9/p11 skip）；gather K≤64 分块交错（已真机验证）；CT2D 4 相位 1x1 + 树和。
   - **stage 3（8 个 body pass）**：partial conv 拆组/通道拼接、ReLU clamp、残差加前量化、两半 quant；可用 stock i8 SDP
     承担 bias/scale，其余需新 kernel。注意这些 body pass 目前保持 exact i8，误差来自上游近似输入。
   - **stage 4（精度）**：仅当 stage 1–3 真机误差不可接受时，优先自研 p0 的 f32 累加 stride2 内核（离线 f32sum 证明 p0 exact），
     其次 p3/p6 int32 累加，再 p9/p11/p13 CT2D int32/f32 + 交错写回。
4. **依赖/协作**：`G_dense_cvt_i8_f16` / `G_dense_quant_f16_i8` 由 kc-asm（task-1）进行中；p0 真机原型/ gather 分块已有
   脚本（task-2/3）；本任务不动系统分区、未改共享主文件，仅新增/更新 `tools/xmnpu_fsr402_{manifest,approx}.py`、
   `artifacts/xmnpu/fsr402_{manifest,approx}/` 与本 note（及 port 进度节）。

## 6. 附：完整数字位置
- 每 pass 孤立全指标（含 dequant MAE、像素级 mismatch）：`artifacts/xmnpu/fsr402_approx/approx_results.json`
  的 `sizes[<size>].passes[pXX][<variant>]`。
- 整链每 pass 指标：`...chain[<variant>].passes`；final：`...chain[<variant>].final`；
  归因：`...chain.primary.attribution.{single_pass_final,leave_one_out_final}`；错误路线：`...wrong_route`。
- manifest 摘要：`artifacts/xmnpu/fsr402_manifest/fsr402_manifest.json` 的 `accuracy_summary`、
  `reference_verification`、`gaps`、`staged_plan`、`passes[*].decomposition/route`。

## 8. stage-1 状态更新（2026-12-18 03:45，task-7）

- **pass0 设备端到端图已 PASS**（`notes/xmnpu-fsr402-p0-e2e.md`，`tools/xmnpu_fsr402_p0_e2e.py` /
  `tools/test_xmnpu_fsr402_p0.py`）：gather 7→16 + 相位 gather + 4×stock conv f16 1x1 + tile_add 树 +
  device epilogue（`f16epi` / `primary` 双路线，含 bias 与 `stock_quant_f16_i8`/`stock_quant_f32_i8`）。
  64×40 真机 y32 vs exact 129/10240 (1.26%, max 1 LSB)，device y32 vs 本 note 的 primary 7/10240；
  320×240（6 行块）y32 vs exact 4344/307200 (1.41%)，device vs primary 290/307200 (0.09%)。
- 本 note §2–§6 的离线 primary/f16epi 误差预测与真机一致；stage1 剩余：
  p3/p6（i8 SDP/per-channel scale）、p9/p11（skip add + 分组 scale）、p13（i8→f16 epilogue）。
- 新发现 stock 限制（详见 e2e note §3）：gather outer>65535 截断；convSplitHW f16 1x1 当 p5+p6≥0x80000 损坏。

## 9. p3/p6 stage-1 状态更新（2026-12-18 04:05，task-10）

- **p3/p6 图本地全部 PASS，真机因设备 root 丢失（03:50 重启后 `su` 不存在）待跑**：
  `notes/xmnpu-fsr402-p36-e2e.md`、`tools/xmnpu_fsr402_p36_e2e.py`、`tools/test_xmnpu_fsr402_p36.py`。
- 图：`dense_s8_f16 -> 行/列 gather（4 相位） -> 4×convSplitHW f16 1x1（w16=f16(w_i8*w_scale)） ->
  tile_add_f16 树 -> dense_f16_f32 -> elem_affine_f32(in_scale, bias) -> elem_mul_f32(per-channel 1/out_scale)
  -> stock_quant_f32_i8(scale=1)`（18 节点/块；elem ELF 由 GC 生成）。
- 本地（GC.interpret）四 case vs `approx primary` 0 mismatch；vs exact：
  64×40 p3 89/5120、p6 31/2560；320×240 p3 2561/153600、p6 1095/76800（均 max 1 LSB），与 §3 预测一致；
  64×40 四相位 conv 输出与 `AP.f16_mm` bit-exact。
- 1080p 规划：p3 输入 (540,960,16) → 25 块（22 行/块，尾 12）；p6 输入 (270,480,32) → 13 块（22 行/块，尾 6），
  每块 p5+p6=506880 < 0x80000。真机结果待 root 恢复后补入 §6/新 e2e note。
- **真机已 PASS**（08:38，root 恢复）：64×40 p3/p6 device vs local 4/5120、1/2560；320×240 p3/p6 143/153600、51/76800
  （均 0.04–0.09%，max 1 LSB）；device vs exact 1.25–1.70% max 1 LSB（与 primary 预测一致），详见
  `notes/xmnpu-fsr402-p36-e2e.md` §6 与 `artifacts/xmnpu/fsr402_p36e2e/results.json`。

## 10. stage-2 状态更新（2026-12-18 08:25，task-12）

- **p9/p11/p13 CT2D 离线图已 PASS**（`notes/xmnpu-fsr402-ct2d-e2e.md`，
  `tools/xmnpu_fsr402_ct2d_e2e.py` / `test_xmnpu_fsr402_ct2d.py`，`--local-only --shape both`）：
  - 结构：`dense_s8_f16(body) → convSplitHW f16 1x1 OC=4*Cout（4 相位堆叠）→ gather f16 交错
    → dense_f16_f32 → dense_s8_f32(skip) → elem_affine_f32 ×3 → p9 elem_mul_f32(per-half 1/scale 向量)
    / p11 elem_affine_f32(1/scale 标量) → stock_quant_f32_i8(scale=1)`（p9/p11 10 节点/块）；
    p13：`dense_s8_f16 → conv f16 1x1 OC=32 → gather → tile_mul_f16(f16(cnb_scale)) → tile_add_f16(bias16)`
    （5 节点/块）。
  - p9/p11 图 vs 本 note 的 primary **0 mismatch**（64×40 与 320×240，共 215040 i8 全等）；
    vs 精确 = primary_vs_exact：p9 0.61%/0.55%、p11 0.47%/0.47%（max 1 LSB）。
  - p13 图 vs primary：64×40 1591/20480 (7.77%, max 0.0078125)、320×240 46862/614400 (7.63%, max 0.015625)；
    根因是缺 `dense_f32_f16`（只用 `tile_mul_f16(f16(cnb_scale))`，标量 f16 舍入 ~6e-5）；需补稠密
    f32→f16 cvt 才能与 primary bit-exact。图 vs 精确 41.84%/42.28% max 0.015625（primary vs exact 41.68%/41.88%）。
  - 相位验证：`phase_int_f16`/`phase_deint_f16` 单测精确；实际 conv 输出 `[H2,W2,4,Cout]` host 重排
    `[4,H2,W2,Cout]` 过 `phase_int_f16` 与 gather 交错 f16 中间结果 0 mismatch（64×40 p9/p11/p13）。
  - 320×240 全分辨率：gather K=2W2 超过 stock 64 上限 → 列分块 `Wc≤32`（p9 2 块/p11 3 块/p13 5 块），
    分块图 vs 单块图 0 mismatch；分块后 p9 20 节点、p11 29、p13 22。
  - **真机已 PASS**（08:29–08:35，root 恢复后）：64×40 p9/p11/p13 device vs primary 0.02%/0.01%/8.96%，
    p13 max 0.0078；320×240 列分块（先切 body 列再 conv：p9/p11/p13 22/33/30 节点，max_col=32）device vs host
    0.019%/0.022%/1.21%，device vs primary 0.018%/0.022%/8.70%；device vs exact 0.55%/0.47%/42.31%。
    关键修复：先 gather 切 body 列再块内 conv，避免 stock conv 全分辨率尺寸损坏（p11/p13 `p5+p6>0x80000`，
    p9 全量 co 也观察到 62900/153600 f16 不一致）；详见 `notes/xmnpu-fsr402-ct2d-e2e.md` §6/§7。

## 11. body 精确线状态更新（2026-12-18 09:05，task-13，kc-elem）

- **8 个 body pass 精确图离线 bit-exact PASS**：p1/p2/p12（convnext_block）、p4/p5/p10/p7/p8
  （fasternet_block）用 stock 原语图复刻 `fsr4_ref`，`GC.compile_graph + GC.interpret` 输出 vs
  golden npz **0 mismatch**（20x32x16→10240、10x16x32→5120、5x8x64→2560 全部逐字节）。
  详见 `notes/xmnpu-fsr402-body-e2e.md`（含真机接入契约 §4、ELF 清单、限制/优化 §5）。
- 关键做法：i8 f16 conv 精确化 = 输入 base-16 两位 + 权重按 T 选 base-16/base-8/8 位平面
  （每层 4/6/16 个 conv，单输出≤2048、f32 部分和≤32768 全精确）；epilogue 逐 op 复刻
  fsr4_ref 的 f32 舍入顺序（affine 拆 2 op、ReLU 用 clamp 与 rint 交换、residual per-half
  scale 向量、FNB 分组残差/分组输出量化/分组 partial conv 用 gather 切片省 concat、l2 按 ≤64
  C 分块）。每 pass 103/137/241 节点（p1/p4/p7 类），buffer 3.2–5.5 MB。
- 代价：approx 线 1 个 f16 conv/层 → 精确线每层 4–16 个 conv；approx 结论（本 note §3–§5）
  仍是“近似是否可接受”的唯一依据（精确线只证明 bit-exact 可行，未测真机/性能）。
- 未改 `tools/xmnpu_graph_compiler.py`（task-12 所有）；新增文件仅
  `tools/xmnpu_fsr402_body_e2e.py`、`tools/test_xmnpu_fsr402_body.py`、本 note 与
  `notes/xmnpu-fsr402-body-e2e.md`。task-13 范围为离线，真机验证留给集成阶段（task-12/14）。

## 12. body 精确线真机结果（2026-12-18 09:45，task-18，kc-elem）

- 8 个 body pass（p1/p2/p12 CNB、p4/p5/p7/p8/p10 FNB）真机 bit-exact **全部 PASS**：
  - 64×40：8/8 PASS，0 mismatch（device vs fsr4_ref vs golden npz vs host interpret），
    每 pass 3.45–5.98 ms（103–241 节点）。
  - 320×240：8/8 PASS，0 mismatch，每 pass 15.8–39.7 ms（274–440 节点；CNB 4×30 行块、
    FNB p4/p5/p10 2×30 行块、p07/p08 单图 299 节点）。详见
    `notes/xmnpu-fsr402-body-e2e.md` §7（含 stock conv 两个根因/workaround：f16 conv 在
    W%16==8 且 OC>64 时损坏 → L1 沿 OC 拆 ≤64 块；conv p5+p6 ≥ 0x80000 → 行分块）。
- 脚本：`tools/xmnpu_fsr402_body_e2e.py --verify --shape {64x40,320x240,both} --iters 3`；
  结果 `artifacts/xmnpu/fsr402_body_e2e/results.json`。body 输出仍是 CT2D/skip 上游接口，
  与 kc-conv 的 p9/p11/p13 线独立。
