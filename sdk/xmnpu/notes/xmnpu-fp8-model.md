# FSR 4.0.2 `fp8_no_scale` 模型参考实现与 O3 移植评估（task-26, kc-fp8-model）

日期: 2026-12-18。状态: **离线参考/解析器/测试全部完成（ALL PASS）；O3 严格移植未落地（缺设备端 E4M3FN 量化内核）**。
写入范围仅 `tools/fsr4/fsr4_ref_fp8.py`、`tools/fsr4/parse_hlsl_fp8.py`、`tools/test_xmnpu_fsr4_fp8.py`、
`tools/xmnpu_fsr402_fp8.py`、`notes/xmnpu-fp8-model.md`、`sdk/xmnpu`；未改共享 `tools/xmnpu_graph_compiler.py` /
`tools/xmnpu_fsr402_full.py` / `tools/xmnpu_fsr402_body_e2e.py` / `review.py`，未上设备。

## 0. 结论摘要

1. **模型语义**：SDK `fsr4_model_v07_fp8_no_scale` 是纯 FP8 E4M3FN 网络，**没有 per-tensor/per-channel scale**——
   所有 HLSL 运算符调用的标量参数（quantScale/activationScaleFactor/quantOutputScale0/1）和激活
   `quantizationScale_*` 全部是 `1.0`；每个 pass 的输出由硬件 `CopySat` 直接量化到 E4M3FN 网格
   （RNE + 饱和到 ±448），p0 输入/权重为 f16，bias 全部 f32，p13 输出 f16。
2. **与 i8 balanced 不是同一权重**：拓扑/形状完全相同（14 pass），但权重数值、数据类型、bias 类型、scale
   语义都不同；同输入 64x40 输出 99.98% 元素不同（PSNR 15.12 dB）。不能用 i8 模型近似或简单重编码代替。
3. **O3 可复用点**：122880 个 E4M3FN 权重元素 **122880/122880 可无损解码为 f16**（3-bit 尾数是 fp16 的子集）；
   1x1/2x2s2 卷积可复用 f16 exactconv / exact_ct2d / phase 拆解路线；残差/偏置可用 elem/tile 节点。
4. **严格移植的阻断项**：设备端缺少 **E4M3FN 激活量化内核**（f32 → E4M3FN 网格，RNE+饱和，以 f16 网格值存储）；
   另外缺 f16 dense 3x3（非 dw）图节点、若干 f16 exactconv 规格（C16→OC32、C32→OC64、C32→OC16、C64→OC32、
   C16→OC8、C32→OC64、C64→OC128、C128→OC64）和 f16 CT2D 路线。
5. **不能省 FP8 量化**：在 64x40 seed0 上把每层 FP8 量化替换为 f32 或 f16 激活，输出 rmse=0.562/0.562、
   max_abs=10.26/10.23（相对严格输出 peak=59.19，PSNR≈40.45 dB，corr=0.988）；bias 截断为 f16 也 rmse=0.532。
   因此“f16-only 无逐层 FP8 量化”不是可接受的忠实移植（仅可作为质量对照）。
6. `tools/xmnpu_fsr402_fp8.py` 给出逐 pass 映射表 + 量化模拟；64x40 本地 full-chain **未落地**——阻断项
   FP8 量化内核补齐后才能做到严格等价（用现有内核硬拼只能得到上述近似误差）。

## 1. 输入、SDK 与文件清单

- 模型 HLSL：`artifacts/web/fsr4/fsr4-sdk-2.0.0/Kits/FidelityFX/upscalers/fsr4/internal/shaders/fsr4_model_v07_fp8_no_scale_passes_1080.hlsl`
  （1904 行；文件头第 7 行 `// Scratch memory size needed: 20880256 (19.91MB)`；`#define FP8_ENABLED 1`）。
- 入口：**14 个 main pass 函数** `pass0..pass13` + **13 个 post 函数** `pass0_post..pass12_post` = 27 个
  compute shader（与 4.1.0 静态仓库的 27 entrypoints 对应；4.1.0 把 pass0→prepass、pass13→postpass）。
  入口行号：p0=24、p0_post=90、p1=120、p1_post=231、p2=261、p2_post=372、p3=402、p3_post=468、
  p4=497、p4_post=607、p5=636、p5_post=747、p6=777、p6_post=843、p7=872、p7_post=982、
  p8=1011、p8_post=1121、p9=1150、p9_post=1294、p10=1323、p10_post=1433、p11=1462、p11_post=1607、
  p12=1637、p12_post=1748、p13=1778。
- preset：`.../shaders/fsr4_model_v07_fp8_no_scale_{balanced,drs,native,performance,quality,ultraperf}/initializers.bin`，
  **6 个目录**（lead 消息中的“5 个、无 drs”不准确；实际 6 个都存在，每个仅含 `initializers.bin`，均 130088 B，
  6 个 md5 互不相同）。`passes_1080.hlsl` 是 6 个 preset 共用的同一份文件——选择器在
  `internal/shader_selector.cpp:290-315` 按 preset 把对应 initializer 数据打包进 shader 常量，不存在独立
  balanced passes 文件。
- 运算符实现：`.../fsr4/dx12/ml2code_runtime/operators/float8_NHWC/`（`Conv2D_k2s2b.hlsli`、
  `Fused/ConvNextBlock.hlsli`、`Fused/FusedConv2D_k2s2b_QuantizedOutput.hlsli`、`Fused/FasterNetBlock.hlsli`、
  `Fused/FNB_CT2D_ADD.hlsli`）；最终层 `CNB_CT2D.hlsli` 在 `float16_NHWC/Fused/`（fp8 重载从 566 行起）。
- 参考权重解码表：`tools/xmnpu_fp8_decode.py`（OCP E4M3FN；`fp8_table` 74 行、`fp8_decode` 79 行、
  `fp8_encode` 85 行，RNE+饱和，NaN=0x7f/0xff）。与任务 23 结论一致（4.1.0 init blob 与 4.0.2 fp8 同 OCP E4M3FN）。
- 本任务新增/修改文件：
  - `tools/fsr4/parse_hlsl_fp8.py`：解析 HLSL 的 tensor 声明（`_parse_block_tensors` 130 行）、pass 块切分
    （`_slice_pass_blocks` 117 行）、`parse_file` 259 行、`extract_tensor` 328 行；`PRESETS` 37 行。
  - `tools/fsr4/fsr4_ref_fp8.py`：14-pass 参考；`encode_fp8` 57、`decode_fp8` 87、`quantize_fp8` 91、
    `load_weights` 113、`conv2d_f32` 124、`conv2d_transpose_f32` 155、`_convnext_block` 182、
    `_fasternet_body` 205、`_transpose_conv_fp8` 242、`run_model` 248、`make_input` 341。
  - `tools/test_xmnpu_fsr4_fp8.py`：8 组测试（`test_presets` 88、`test_fp8_codec` 122、`test_parser_model` 162、
    `test_conv_ops` 255、`test_model` 282、`test_o3_simulation` 330、`test_compare_i8` 347、
    `test_presets_compare` 367；`--npz` 保存各 pass）。
  - `tools/xmnpu_fsr402_fp8.py`：O3 映射与模拟（`PASS_PLAN` 56 行、`MISSING_SUMMARY` 106、`decode_all_weights` 123、
    `simulate` 181、CLI `--plan/--weights/--sim/--all`）。

## 2. 权重/初始化器布局（SDK fp8, 130088 B）

| 区域 | 偏移 | 大小 | 内容 |
|---|---|---|---|
| p0 f16 权重 | 0..1023 | 1024 B | `Conv2D_k2s2b` 权重，512 个 IEEE fp16，逻辑 (2,2,7,16)，HWNC strides (16,512,2,32)（7 通道按 8 通道存储/清零） |
| biases | 1024..7199 | 6176 B | 39 个 `Tensor1f`（**f32**）共 1544 个元素 + 8 B padding；bias 偏移 1024,1088,1152,…7168 |
| FP8 权重 | 7208..130087 | 122880 B | 38 个 `QuantizedTensor4f8_*` E4M3FN 张量（无 scale） |
| 合计 | | 130088 B | 无额外参数（4.1.0 的 888 B extra 区是 4.1.0 新增，4.0.2 fp8 没有） |

- **权重精确可转 f16**：122880/122880 个 E4M3FN 解码值满足 `f16(f32(x))==x`（`xmnpu_fsr402_fp8.py --weights`）。
- **bias 必须保持 f32**：1544 个 f32 bias 中 1527 个不能精确表示为 f16；若在 host 截成 f16，64x40 seed0 输出
  rmse=0.5324、max_abs=7.6875（见 §4）。
- 物理布局从 HLSL `storageByteStrides` + `threadGroupStorageByteOffset` 解析：
  - ConvNext/FasterNet 的 1x1/3x3 权重逻辑 (kx,ky,cin,cout)、strides 里 `cin` 连续（例如 p4 3x3 (3,3,16,16)
    strides (256,768,1,16)；p4 expand (1,1,32,64) strides (2048,2048,1,32)）；
  - CT2D 权重逻辑 (kx,ky,cout,cin)：p9 (2,2,32,64) strides (2048,4096,64,1)、p11 (2,2,16,32) strides (512,1024,32,1)、
    p13 (2,2,8,16) strides (128,256,16,1)；
  - p0 权重 `Conv2D_k2s2b` 是 f16 权重 + f16 输入，**不是** FP8。
- 与 i8 balanced 的差异：

| 维度 | fp8_no_scale (SDK 2.0.0) | i8 balanced (`tools/fsr4/fsr4_model.json`) |
|---|---|---|
| blob 大小 | 130088 B | 130088 B 容器布局相同但内容不同 |
| 权重 dtype | p0 f16 + 其余 E4M3FN（无 scale） | 全 int8 + per-tensor/per-channel scale（i8 模型） |
| bias dtype | f32（Tensor1f） | f16（i8 模型） |
| 激活量化 | 每层 `CopySat` 到 E4M3FN（RNE+饱和） | i8 量化 scale + 零点/round |
| 输出 | f16 (H,W,8) | f16 (H,W,8) |
| 权重数值 | 独立训练/导出的 FP8 权重 | 独立 i8 权重（不是 fp8 的重编码） |
| 同输入 64x40 输出 | — | 99.98% 元素不同，PSNR 15.12 dB |

- balanced vs quality：同为 fp8 模型但权重独立（max_abs=54.98、rmse=3.82、PSNR 23.80 dB），说明 preset 的质量差异
  来自不同权重集，而不是 scale 参数。

## 3. HLSL 数值语义（已逐条对照 hlsli）

所有 pass 标量参数为 1.0（解析器实测 14 个 pass 的 scales 集合均为 `{1.0}`），所以以下公式是“无 scale”版：

1. **E4M3FN 量化**：`CopySat` / `quantize_fp8` 把 f32 累加器按 RNE 舍入到 E4M3FN 网格，饱和到 ±448
   （max code 0x7e=448；NaN 0x7f/0xff 不产生）。参考实现用 `encode_fp8`（`xmnpu_fp8_decode.fp8_encode` 同样 RNE+饱和；
   边界以 OCP E4M3FN 表为准）。
2. **conv 累加**：全部 WMMA 以 F32 累加；p0 的 f16 权重/输入做 F32 累加后 `CopySat`；其余 conv 为 FP8×FP8→F32。
   bias **先装入累加器**（bias-first），再做乘加（例如 `ConvNextBlock.hlsli`: 3x3 bias 67→WMMA 84→CopySat 95；
   expand bias 105/106→WMMA 119→CopySat 137；contract bias 154→WMMA 163-169→**加 residual**→CopySat 186；
   `FusedConv2D...hlsli` bias 29/34→WMMA 59→CopySat 72；`FasterNetBlock.hlsli` 各层见 86/103/113、125/138/157、
   179/192/212）。参考实现 `conv2d_f32(..., bias_first=True)` 遵循此顺序；WMMA 内部归约树顺序与顺序累加可能差 ~1 ulp，
   只在 FP8 舍入临界点可能翻转个别元素（列为风险 R2）。
3. **ConvNextBlock (p1,p2,p12)**：dense 3x3（16→16，非 depthwise）→FP8；1x1 expand 16→32 + bias → **ReLU**
   (`max(x,0)`) → FP8；1x1 contract 32→16 + bias + residual（残差是输入 FP8 直接转 f32）→ FP8。
4. **FusedConv2D_k2s2b_QuantizedOutput (p3,p6)**：2x2 stride2 卷积 + bias → FP8（无 ReLU）。
5. **FasterNetBlock (p4,p5,p7,p8,p10)**：
   - `<32,1>`：partial 3x3 卷积仅对输入 ch0..15 做（16→16）+ bias → FP8，ch16..31 原样 copy（直接是输入 FP8 网格值）；
     concat 成 32 通道；expand 1x1 32→64 + bias → ReLU → FP8；contract 1x1 64→32 + bias + residual（原始输入 FP8）→ FP8。
   - `<64,2>`：2 组 partial 3x3（输入 ch0..15 与 ch16..31，各 16→16）+ bias → FP8；ch32..63 copy；expand 1x1 64→128
     + bias → ReLU → FP8；contract 1x1 128→64 + bias + residual → FP8。分组语义已用 HLSL hlsli 与权重 meta 核对
     （FasterNetBlock.hlsli:12 起、428 行 3-float 重载输出 scale 缺省 1.0；pass5 调用 736 行即该重载）。
   - “partial conv 的 group”是标准 group conv（每 16 输入通道一组、独立 16 输出通道），不是 depthwise。
6. **FNB_CT2D_ADD (p9,p11)**：3 层 FasterNet body（每层 bias-first + FP8 输出，同 p4/p7）→ 第 4 层 CT2D
   2x2 stride2（权重逻辑 (2,2,32,64)/(2,2,16,32)；`ct2d_bias` 先装入累加器）→ 加 skip（p9 skip=p5 输出，
   p11 skip=p2 输出，均验证自 HLSL 声明与偏移）→ FP8。`FNB_CT2D_ADD.hlsli` 第四层行 222-271 与 478-526 两个分支语义一致。
7. **CNB_CT2D (p13)**：先 3 层 ConvNextBlock（同 p1，每层 FP8 输出；共 16 通道），第 4 层 CT2D
   （权重 (2,2,8,16)，bias f32；`Fill(0)`→WMMA→`matElement += ctBias`）→ f32→**f16**（RNE），无 FP8 输出。
   对应 hlsli `CNB_CT2D.hlsli` fp8 重载 566–771 行（第四层 733-771：`half result[8]; result[i] = matElement;`）。
8. **skip 与形状**：p9 skip=`encoder3_DownscaleStridedConv2x2_skip` (480x270x32, offset 8342464)=p5 输出；
   p11 skip=`encoder2_DownscaleStridedConv2x2_skip` (960x540x16, offset 0)=p2 输出。p0 输入 `(H,W,7)` f16
   （存储按 8 通道），p0 输出 fp8 (H/2,W/2,16)；p13 输出 (H,W,8) f16。

## 4. 测试与数值结果

运行命令（系统 python3 无 numpy，必须用 venv）：

```bash
tools/mlvenv/bin/python tools/test_xmnpu_fsr4_fp8.py          # 8 组测试，0.37s，ALL PASS
tools/mlvenv/bin/python tools/xmnpu_fsr402_fp8.py --all       # O3 映射 + 权重 + 模拟
```

`test_xmnpu_fsr4_fp8.py` 输出（64x40 seed0，balanced）：

- presets: 6×130088B distinct md5；shared 1904-line shader 14 main + 13 post entrypoints。
- codec: E4M3FN table、RNE ties、饱和、NaN、f16 exactness 全 PASS。
- parser: 14 passes、scales={1.0}、6 skips mapped、所有 FP8 weights f16-exact、biases=1544（f16-inexact 1527）。
- conv ops: `conv2d_f32` / `conv2d_transpose_f32` 与标量逐元素循环逐位相等。
- model 64x40 seed0: 14 pass shapes/dtypes 全 OK；p0–p12 输出全部在 E4M3FN 网格上；确定性；0.06s。
- **fp8 balanced vs i8 balanced (同输入 64x40 seed0)**：max_abs=58.6406、mae=1.9725、rmse=3.8223、
  PSNR(peak=21.78)=15.12 dB、corr=0.2244、mismatch=99.98%。
- fp8 balanced vs quality preset：max_abs=54.9844、rmse=3.8216、PSNR(peak=59.19)=23.80 dB、corr=0.5236。
- 64x40 seed1：fp8 rms 3.686，vs i8 rmse 3.7926 / PSNR 17.45 / corr 0.2352；128x80 seed0/1：PSNR 16.68/15.66 dB
  （不同随机输入下 fp8/i8 差异同量级，均非同一模型）。

**O3 无量化模拟**（64x40 seed0；peak=59.19；`test_o3_simulation`/`tools/xmnpu_fsr402_fp8.py --sim`）：

| 模拟 | 含义 | max_abs | rmse | PSNR | corr |
|---|---|---|---|---|---|
| f32 激活 | 用 f32 存激活，不做每层 FP8 量化 | 10.2617 | 0.5619 | 40.45 dB | 0.9883 |
| f16 激活 | 用 f16 存激活，不做每层 FP8 量化 | 10.2344 | 0.5618 | 40.45 dB | 0.9883 |
| bias16 | 严格 FP8 量化，但把所有 f32 bias 截成 f16 | 7.6875 | 0.5324 | 40.92 dB | 0.9895 |
| 严格 fp8 | 参考输出 | 范围 -27.547..59.188 | rms 3.681 | — | — |

结论：逐层 FP8 量化不是可选细节；省略后输出误差远大于合理容忍度。权重可无损 f16，但 bias 必须 f32。

## 5. O3/xmnpu 适配性评估

### 5.1 逐 pass 映射（详见 `tools/xmnpu_fsr402_fp8.py` 的 `PASS_PLAN`）

| pass | HLSL op | 数据 | O3 路线（复用现有内核） | 缺口 |
|---|---|---|---|---|
| p0 | Conv2D_k2s2b 7→16 | f16 in/w, f32 bias, fp8 out | gather f16 ch7→16 + phase_deint_f16（4 相位）+ exactconv f16 p4 C16 OC16 + elem_affine(bias f32) + FP8 quant | FP8 quant |
| p1/2/12 | ConvNextBlock 16→16 | fp8 in/w, f32 bias, fp8 out | dense 3x3 f16 pad1 + bias；1x1 exactconv f16 C16→OC32 + bias + ReLU(clamp0)；1x1 exactconv f16 C32→OC16 + bias + residual；每步 FP8 quant | FP8 quant；f16 dense 3x3 图节点；f16 exactconv 规格 |
| p3/p6 | FusedConv2D k2s2 16→32 / 32→64 | fp8 in/w, f32 bias, fp8 out | phase_deint_f16 + exactconv f16 p4 C16→OC32 / C32→OC64 + elem_affine(bias) + FP8 quant | FP8 quant；f16 exactconv 规格 |
| p4/5/10 | FasterNetBlock<32,1> | fp8 in/w, f32 bias, fp8 out | partial 3x3 f16 16→16（ch0..15）+ copy ch16..31；expand 1x1 C32→OC64 + bias + ReLU；contract 1x1 C64→OC32 + bias + residual；每步 FP8 quant | FP8 quant；f16 3x3；concat/split 或零填充权重；f16 exactconv 规格 |
| p7/8 | FasterNetBlock<64,2> | fp8 in/w, f32 bias, fp8 out | 2 组 3x3 f16 16→16 + copy ch32..63；expand C64→OC128 + bias + ReLU；contract C128→OC64 + bias + residual；每步 FP8 quant | 同上，加 C64→OC128 / C128→OC64 |
| p9/p11 | FNB_CT2D_ADD | fp8 in/w, f32 bias, fp8 out | FNB body（同 p7/p4）→ q_fnb；CT2D 2x2s2 拆 4 个 1x1 exactconv f16（C64→OC32 / C32→OC16）+ phase_int_f16（或 f16 CT2D 内核）+ f32 bias + skip add（elem）+ FP8 quant | FP8 quant；f16 3x3；f16 exactconv；f16 CT2D/phase_int 路线 |
| p13 | CNB_CT2D 16→8 | fp8 in/w, f32 bias, f16 out | CNB body 3 层（同 p1）；CT2D 4 个 1x1 exactconv f16 C16→OC8 + phase_int_f16 + f32 bias → f16 输出（最终无需 FP8 quant） | f16 3x3；f16 exactconv C16→OC8；f16 CT2D 路线 |

可复用资产（引用）：`tools/xmnpu_exactconv_ops.py`（f16/f32 exactconv 内核生成/参考）、
`tools/xmnpu_fsr402_exact_ct2d.py`（p9/p11/p13 真 exact CT2D 链，含 4 相位、skip、f16 输出）、
`tools/xmnpu_kernels_dense.py` / `tools/xmnpu_dense.py`（f16/f32/f8 稠密 CVT）、`tools/xmnpu_phase.py`（f16 相位 deint/int，
约束 H/W 偶数、W*C≤2048）、`tools/xmnpu_graph_compiler.py` 的 elem/tile/gather/stock_quant/dense_cvt/exactconv 节点。
xnnl/stock 侧：`xmnpu_conv_ops.py`/stock conv raw 支持 f16/i8 的 1x1/3x3/k2s2；GC 的 `gather` 支持 f16（`gatherHalfTmaSt`，fmt=2）；
**GC 没有 concat/slice 节点**，FNB 的通道 concat/copy 只能用零填充权重或独立 buffer/双输入 exactconv 处理。

### 5.2 关键量化/数值风险

- **权重无损**：122880/122880 FP8 权重可 f16 精确表示，不需 scale 融合（因为模型本来无 scale）；但若用 i8 重编码，
  由于 E4M3FN 同时有 3-bit 尾数和 8-bit 指数（动态范围 2^17），任何 per-tensor affine int8 都不能无损表示，
  i8 路线必然引入额外量化误差（本轮未作为严格路线）。
- **bias**：必须 f32；现有 exactconv 支持 bias 仅 p4（`validate_spec: bias 仅 phases==4 && phase_base==0`），其余 bias 需
  `elem_affine_f32`（其顺序 `(a*ka+b*kb)+bias` 与 HLSL bias-first 累加顺序不同，见风险 R1）。bias 数值已 f32 解码。
- **累加顺序/精度**：exactconv 以 f16 输入×f16 权重→f32 累加；输入/权重均为 E4M3FN 网格值（精确 f16）或 p0 f16，乘积
  可由 f32 精确表示；但 F32 累加与 WMMA 内部归约顺序可能差 1 ulp。最坏界：K 项 ×448²，K≤64 时 ≤12.8M<2²⁴（整数积
  精确），K=128/144/256/576 时超过 2²⁴（不再整数量化精确）；实际误差为 f32 舍入级，不是整数溢出。若要求 0 mismatch，
  需在 FP8 舍入临界点逐元素对拍，必要时实现 HLSL/WMMA 的归约顺序。
- **FP8 量化内核是硬缺口**：ISA 已确认只有 f16/f32/int 族（`notes/xmnpu-isa*.md`），无 E4M3FN 硬件类型；需要在
  xmnpu 上实现 f32→E4M3FN 网格量化。可行思路：(a) 256 值表 + 整数位操作/查表（ISA 位操作/移位能力未确认，老 note 说无移位）；
  (b) f32→f16 后用 f16 指数/尾数截断+舍入实现 E4M3FN（f16 与 E4M3FN 同指数偏置 15，只需把 10-bit 尾数舍入到 3-bit，
  处理 NaN/次正规边界，用整数/标量比较选择，可能几十条 ALU/CVT 指令）；(c) 在 host 侧量化（不符合最终端到端部署语义，
  仅离线验证/本地拼装可用）。该内核还需同时处理饱和到 ±448 与 NaN 规则。
- **3x3 f16 / grouped conv**：现有 stock convSplitHW f16 支持 3x3 但未接入图编译器；FNB 的分组/partial conv 需要
  按 16 通道拆分或用 block-diagonal 权重（C=32/64→1x1）实现；两种都可等价（权重零填充后 1x1 exactconv 的乘加顺序
  与原始 partial conv 相同，但会把额外 0 乘积纳入累加顺序——0 不改变 f32 值；代价是 4×/2× 计算量）。
- **O3 端到端结构**：14 pass 图规模小于 4.0.2 i8 参考（无额外 scale 张量）；1080p 仅 scratch 20.9 MB（HLSL 常量）+
  权重 130 KB + 输入/输出 f16 33 MB；O3 侧可逐 pass 复用现有 full-chain 塔（tiling/chunking）但每 pass 需插入 FP8 量化，
  且 p0 输入 7→16、p13 输出 f16 需适配。
- **未验证假设**：`CopySat` 的舍入模式（假设 RNE）与硬件 NaN/饱和边界只能在 AMD RDNA4/WMMA 运行时实测；本任务只有
  HLSL 语义（SDK 未提供数值参考输出）。WMMA 累加树的实际顺序也未验证。

## 6. 可行路径与建议

**严格语义路线（推荐，端到端设备执行）**
1. **先补 FP8 量化内核**（阻断项）：在 xmnpu 上实现 f32→E4M3FN（RNE+饱和）并以 f16 网格值输出。离线先做 ISA ALU/CVT
   能力评估（指数/尾数抽取与比较），内核验证用 `tools/xmnpu_fp8_decode.py` 的 256-code 表对照 + 边界（RNE tie、
   448 饱和、±0、非正规）测试；真机需按 flock 规范。
2. 补齐 f16 3x3 dense 节点（复用 stock conv raw 或 exactconv 新 kernel）与 f16 exactconv 规格：
   C16→OC16/OC32/OC8、C32→OC16/OC64、C64→OC32/OC128、C128→OC64（p4/p9 等 bias 用 elem_affine f32）。
3. 用 phase_deint_f16/phase_int_f16 或 f16 CT2D 链接 p9/p11/p13；p0 用 gather f16 + phase + exactconv。
4. 64x40 本地拼装 strict full-chain，逐 pass 对比 `fsr4_ref_fp8.py`（先 per-pass f32 运算顺序对齐，再处理 FP8 舍入）；
   通过后走 320x240（窗口限制需分块，类似 task-17/19 的行/列分块）与 1080p 规划；最后设备真机对拍。
5. 可选后续：评估用 f16 近似替代 FP8 量化误差（如只做一次末端量化）的质量折中；但本轮数据（rmse 0.56）说明不值得
   作为严格模型；若目标是视觉质量可另立近似路线并与 4.1.0/approx 结果对比。

**已排除/不推荐**
- 直接把 FP8 权重重编码为 i8 或 f16 并用 i8 exactconv：权重本身无 scale、E4M3FN 指数范围大，per-tensor i8 不能无损；
  f16 权重可无损但激活无量化（误差见 §4），都不是语义等价。
- 用 4.1.0 的 27 pass 结构代替 4.0.2：两者并非同一模型（4.1.0 有 130088B 容器、额外 888B、动态权重/TAA 等），
  4.0.2 fp8 是独立可复现参考，不应混用。

## 7. 未决问题 / 后续任务拆分建议

- **R1（bias 运算顺序）**：HLSL 所有 conv 是 bias-first（累加器初值 bias），而现有 elem_affine 是乘积和后加 bias；
  严格 0 mismatch 需要确认 f32 舍入差异是否影响 FP8 临界值。若影响，需要 exactconv 支持 bias 或新增 bias-first 的
  elem/tile 变体。
- **R2（WMMA 归约顺序）**：参考按顺序累加；WMMA FP32 可树形/分组累加，f32 舍入在 FP8 量化边界可能产生少量 1-LSB 元素。
  需记录误差分布；若不能忽略，需实现与 HLSL/硬件一致的顺序（成本高，可能只能以 1-LSB 容忍）。
- **R3（CopySat 语义）**：假设 RNE+饱和到 448（OCP E4M3FN）；无 AMD 硬件运行时，NaN/±0/非正规边界未实测。
- **R4（输入/输出预处理）**：本参考只覆盖 ML 模型 14 pass；SDK 的 `pre_wmma.hlsl` / `post_wmma.hlsl`、输入打包
  （f16 7 通道、EOTF/曝光等）和输出后处理未纳入；端到端 FSR4 还需评估这些 shader。
- **R5（4.1.0 对比）**：4.1.0 静态模型结构与 fp8 4.0.2 的差异（27 entrypoint 命名、prepass/postpass、extra 888B、
  整数域 FP8 解码）见 `notes/xmnpu-fsr410-feasibility.md`；4.1.0 不是本任务 fp8_no_scale 的替代品。
- **后续任务建议**：
  1. `kc-fp8-quant-kernel`：设计并真机验证 xmnpu E4M3FN 量化内核（最高优先级，阻塞 strict full-chain）。
  2. `kc-fp8-f16-conv`：补齐 f16 dense 3x3 / f16 exactconv 规格 / f16 CT2D 路线（可按 p1/p4/p7/p13 优先级）。
  3. `kc-fp8-full-64x40`：本地严格 full-chain + per-pass 对拍（依赖 1、2；用 `fsr4_ref_fp8.py` 作 golden）。
  4. `kc-fp8-320p`：320x240 分块与设备验证（复用 task-17/19 分块经验），并统计 PSNR vs i8。
  5. `kc-fp8-perf`：1080p 资源/吞吐估算与核对（20.9 MB scratch、权重 130 KB、f16 激活内存、每 pass 量化开销）。

## 8. 复现命令与测试摘要

```bash
tools/mlvenv/bin/python tools/test_xmnpu_fsr4_fp8.py
# PASS presets / codec / parser / conv ops / model / O3 simulation / i8 compare / preset difference; ALL PASS (0.37s)

tools/mlvenv/bin/python tools/xmnpu_fsr402_fp8.py --weights
# {"fp8_weight_elems":122880,"fp8_weight_f16_exact":122880,"bias_elems":1544,"bias_f16_inexact":1527,...}

tools/mlvenv/bin/python tools/xmnpu_fsr402_fp8.py --plan
# 14-pass O3 映射表 + 缺失内核清单 + f32 精确界

tools/mlvenv/bin/python tools/xmnpu_fsr402_fp8.py --sim --shape 64x40 --seed 0
# f32 act: max_abs=10.2617 rmse=0.5619 psnr=40.45 dB corr=0.9883
# f16 act: max_abs=10.2344 rmse=0.5618 psnr=40.45 dB corr=0.9883
# bias16 : max_abs=7.6875 rmse=0.5324 psnr=40.92 dB corr=0.9895
```

SDK 同步：本笔记与上述工具已复制到 `sdk/xmnpu/notes/`、`sdk/xmnpu/tools/`、`sdk/xmnpu/tools/fsr4/`（如适用）。

## 9. task-30 实现与结果：64x40 严格链本地原型 (2026-12-18)

### 9.1 新增/改动文件

- `tools/xmnpu_fp8_quant.py` / `tools/xmnpu_kernels_fp8.py`：
  `Fp8QuantF32Kernel`（f32→E4M3FN，RNE+饱和±448）与 `Fp8DequantF16Kernel`
  （E4M3FN→f16 网格值）两个 512-lane TMA 内核；ELF
  `artifacts/xmnpu/fp8/fp8_quant.elf`（6528 B，md5
  `f9bc6951802dbc2ff0574e5abc218f3c`）。真机（flock）4 组对拍 PASS
  （quant R=1/4、dequant 全 256 code+R=1/4；日志见
  `tools/test_xmnpu_fp8_quant.py --device`）。
- `tools/xmnpu_graph_compiler.py`（最小 hunk，已同步 lead/kc-conv）：
  `import xmnpu_fp8_quant as FQ`、`FP8_OPS`（`fp8_quant`/`fp8_dequant`）；
  compile 按 TMA 3 参数（A in / B dummy / C out）+ 3×u32 生成 512-lane 节点，
  R=ceil(L/512)、dispatch=R、shared=0x20000、traversal=0；interpret 用
  `FQ.encode_e4m3fn_hw` / `decode_e4m3fn_hw`。其余 GC 语义未动。
- `tools/xmnpu_fsr402_fp8_full.py`：独立 GC 图构建 + `GC.compile_graph`/`interpret`
  本地执行 + 逐 pass 对拍 `fsr4_ref_fp8.run_model` 的严格链原型（本任务核心交付）。
- `tools/test_xmnpu_fp8_quant.py`：追加 `--no-full-chain` 可跳过的
  `test_full_chain()`（balanced seed0/1、quality seed0，64x40）。

### 9.2 严格链映射（无 host 中途计算，全部 GC 节点）

通用约束：权重 E4M3FN 字节经 `decode_fp8` 转 f16（122880/122880 无损），
bias f32 原值 hex 输入；f16 权重/激活全部在 exactconv 的 f32 累加器内计算；
每个 op 的 f32 结果先过 `fp8_quant`（E4M3FN RNE+饱和，scale=1.0）再
`fp8_dequant` 回 f16；所有中间结果通过 `fp8_quant`/`fp8_dequant` 写入 GC 图。

| pass | HLSL op | GC 图映射 |
|---|---|---|
| 0 | Conv2D_k2s2b（f16 输入/权重，7→16 补零到 16） | host 4-phase pack A + f16 exactconv phases=4 C16 OC16 (no bias) → elem_affine bias f32 → fp8_quant/dequant |
| 1,2,12 | ConvNextBlock | 3x3 pad1 分解为 9 个单相位 exactconv（每 tap copy2d 移位）→ 顺序 tile_add → bias elem → expand 1x1 + ReLU → contract 1x1 + dense_f16_f32(residual) tile_add → fp8_quant/dequant |
| 3,6 | FusedConv2D_k2s2b_QuantizedOutput | 2x2 stride2：4 个 phase 平面由 copy2d 交织抽取 → exactconv phases=4 → bias elem → fp8_quant/dequant。p6 C32 OC64 的 B row=16384B>8192B，自动降为 phases=2 (base0/base2) 两个内核 + tile_add |
| 4,5,7,8,10 | FasterNetBlock<32,1>/<64,2> | partial 3x3 每 16 通道一组（9 tap exactconv）+ copy 路径 raw 通道 → copy2d concat → expand 1x1+ReLU → contract 1x1 + residual tile_add → quant |
| 9,11 | FNB_CT2D_ADD | FNB body → CT2D phases=1 OC=4*cout（p9 C64→OC128 拆 2×C32 exactconv 相加）→ copy2d 按 (y,ky,kx) 行/列散射到 [2H,2W,cout] f32 → bias elem → skip 由 f16 dense_f16_f32 + tile_add 加回 → fp8_quant/dequant |
| 13 | CNB_CT2D | 3 层 ConvNext + CT2D phases=1 C16→OC32（4*8）→ 散射 → bias post（elem_affine）→ `dense_f32_f16`（最终 f16 输出，无 FP8 量化） |

注：p9 的 skip 取自 pass5 输出、p11 的 skip 取自 pass2 输出（与
`fsr4_ref_fp8.run_model` 一致）；residual 加回的是 op 的原始 f16 输入，
不是已量化残差。

### 9.3 对拍结果（本地 GC interpret vs fsr4_ref_fp8.run_model）

命令：`tools/mlvenv/bin/python tools/xmnpu_fsr402_fp8_full.py --preset balanced --w 64 --h 40 --seed 0`

- 64x40 balanced seed0：**14/14 pass 全部 0 mismatch**（全部 pass 元素总计
  104960 个，maxerr=0；最终 pass13 (40,64,8) f16 20480/20480 逐位一致）。
- 64x40 balanced seed1：14/14 pass 0 mismatch（104960 元素）。
- 64x40 quality seed0：14/14 pass 0 mismatch。
- 128x80 balanced seed0：**13/14 pass 0 mismatch**；p5 (20,32,32)
  1/20480 元素差 1 个 E4M3FN LSB（maxerr=0.00390625=2^-8）。其余 pass 全 0。
  该残差来自 f32 累加/偏置顺序（HLSL 为 bias-first + 顺序 c 累加，本链用
  exactconv 成对通道累加 + bias 后置 + 顺序 tap 求和）；64x40 未触发。
- 本地完整链耗时约 0.35s；`tools/mlvenv/bin/python tools/test_xmnpu_fp8_quant.py`
  总计约 0.87s，输出 `full-chain ... PASS`。

### 9.4 结论与剩余缺口

1. **fp8 模型语义可严格复现**：在权重 E4M3FN→f16 无损、激活 scale=1.0、
   bias 保留 f32 的前提下，64x40 全 14 pass 逐位一致（0 mismatch），证明
   no_scale 语义不依赖额外 per-channel scale；f16 网格足以承载 E4M3FN 值。
2. **B 窗口约束**：exactconv 单内核 B row 上限 8192B；p6 的 4-phase
   C32→OC64 需分相位（phases2），p9 CT2D C64→OC128 需拆输入通道为
   2×32；本地 interpret 通过 `ExactConvSpec` 部分相位已支持，但
   `exactconv.elf` 现有 6 内核不含 `f16 C32 OC64 phases=2 base0/2`，真机
   全链前需重新生成/追加内核 ELF（工作量小，复用 kernels_exactconv）。
3. **严格链当前仅本地 GC 解释器**：TMA/copy2d/scatter 节点均可编译成
   device plan（512-lane），但未做真机 full-chain 对拍；设备端仅
   fp8_quant/dequant 内核已 4 组 PASS。若做 320x240/1080p 还需按行/列分块
   与 8KB 窗口规划（复用 task-17/19 经验）。
4. **bias-first / WMMA 归约顺序**：64x40 未暴露差异，128x80 出现 1 个
   1-LSB；如需任意分辨率 0 mismatch，需要 exactconv 支持 f32 bias 或
   bias-first 初始化，或记录/容忍 1-LSB 分布。
5. **性能**：严格映射每层激活都做 quant+dequant（E4M3FN 存储为 u8，再解成
   f16），f16 激活内存为原始 FP8 的 2 倍；1080p 需重新评估 scratch/带宽
   （见 `notes/xmnpu-fsr410-feasibility.md` 与 task-30 §5 规划）。

## 10. task-34：fp8 严格链真机 64x40 full-chain 验证 (2026-12-18)

### 10.1 p6 f16 phases=2 内核与 exactconv_fp8.elf

- p6 是 f16 2x2 stride2 conv，C=32 → OC=64。4 相位权重/偏置 B row =
  4*32*64*2 = 16384 B，超过 exactconv 的 8 KB B 窗口；与 p6 s8 内核相同，
  拆成 `phases=2` 两个部分和内核（phase_base=0/2，单相位原生 f16 累加，
  无 bias/w_scale，输出原始 f32 部分和）：
  - `ExactConv_f16_wf16_p2_c32_o64_f32Kernel`（body 832 words）
  - `ExactConv_f16_wf16_p2_b2_c32_o64_f32Kernel`（body 848 words）
  - B row 均 8192 B（2*32*64*2），A 窗口 2048 B，C 窗口 2048 B，R=8。
- 代码：`tools/xmnpu_kernels_exactconv.py` 增加
  `P6_F16_SPEC_A/B`、`FP8_SPECS`（fp8 链全部 11 个 f16 规格）、
  `build_fp8_elf_bytes()` / `write_fp8_elf()`。既有
  `CANONICAL_SPECS`/`exactconv.elf`（40496 B md5
  `f6595503b719600d4713179bad27e61b`）未改动。
- 新 ELF：`artifacts/xmnpu/fp8/exactconv_fp8.elf`，**63640 B，md5
  `1cfd198a4475933da420090475b7e959`**，11 内核：
  - `p1_c16_o16`、`p1_c16_o32`、`p1_c32_o16`、`p1_c32_o64`、
    `p1_c32_o128`、`p1_c64_o32`、`p1_c64_o64`（3x3 tap / 1x1 / CT2D 输入拆块）
  - `p4_c16_o16`（p0）、`p4_c16_o32`（p3）
  - `p2_c32_o64`（p6 相位 0/1）、`p2_b2_c32_o64`（p6 相位 2/3）
  - 本地 `EO.simulate_kernel` vs `EO.reference_exact` 对 2 个 p6 f16 内核
    逐位一致（maxerr=0）；`xmnpu_kernels_exactconv.py --selftest` 通过。
- 设备依赖 ELF（7 个）：`exactconv_fp8.elf`、`fp8_quant.elf`（6528 B md5
  `f9bc6951802dbc2ff0574e5abc218f3c`）、`elem_b998e9da.elf`（GC 现场生成）、
  `dense_cvt.elf`、`demo_add_f16_copy.elf`、`demo_add_f32_copy.elf`、
  `demo_add_f32_add.elf`。

### 10.2 真机 64x40 full-chain（runner：xmnpu_kgraph_run，flock）

命令：
`tools/mlvenv/bin/python tools/xmnpu_fsr402_fp8_full.py --verify --preset balanced --seed 0`
（`tools/test_xmnpu_fp8_quant.py --verify` 自动跑 balanced seed0/1、quality seed0）。

| 配置 | nodes | plan | 输入 | 对所有 pass 对拍 fsr4_ref_fp8 | instantiate | launch | wall |
|---|---|---|---|---|---|---|---|
| balanced seed0 | 857 | 374086 B | 206 文件/4.68 MB | **14/14 pass 0 mismatch（104960 元素）** | 84.37 ms | 14.77 ms | 6.56 s（含首次推 ELF+输入 tar） |
| balanced seed1 | 857 | 374086 B | 同上 | **14/14 0 mismatch** | 89.29 ms | 15.07 ms | 0.58 s（设备缓存） |
| quality seed0 | 857 | 374086 B | 同上 | **14/14 0 mismatch** | 83.86 ms | 15.03 ms | 0.59 s |

- 逐 pass 输出缓冲名/fnv64（balanced seed0）：p0 `p0_d_7`
  `1174af47456d1012`；p1 `p01_c2_d_61` `b55d8308caef2b42`；p2
  `p02_c2_d_115` `0415c49ceb861ebc`；p3 `p03_d_122` `46772b37d3e5cec7`；
  p4 `p04_con_d_179` `8d98d7b15fe6dfa4`；p5 `p05_con_d_236`
  `abccad21d0979faf`；p6 `p06_d_246` `762ee8cf56f59ed4`；p7
  `p07_con_d_354` `c26ecbec68adb2c2`；p8 `p08_con_d_462`
  `cb8f19b02bc5a8b1`；p9 `p09_d_584` `b58c8d24d03f158b`；p10
  `p10_con_d_641` `94b8fb3a19ce813d`；p11 `p11_d_707` `26e80c47fe439b63`；
  p12 `p12_c2_d_761` `f0442699f9d6d01e`；p13 `p13_f16_821`（(40,64,8)
  f16 20480 元素）`c3861e0902b3f6da`。
- 说明：首个 64x40 balanced seed0 运行 6.56 s 主要是 adb 推 4.68 MB 输入
  tar 与 7 个 ELF；随后同图缓存推送量小，wall ~0.58 s；runner 自身日志
  instantiate ~84–89 ms、LaunchGraphAsync ~14.8–15.1 ms（857 节点）。
- 所有 11 个 f16 exactconv 规格都在真机 64x40 全链中被执行（p0
  `p4_c16_o16`、p3 `p4_c16_o32`、p6 `p2_c32_o64` + `p2_b2_c32_o64`、各
  3x3 tap/1x1/CT2D 的 7 个 `p1_*` 规格），逐 pass 0 mismatch 同时证明
  TMA/窗口/copy2d/scatter/elem/dense/quant 组合语义正确。
- runner 日志与 JSON：
  `artifacts/xmnpu/fp8/device_balanced_64x40_s0.json`、`device_balanced_64x40_s1.json`、
  `device_quality_64x40_s0.json`，日志在
  `artifacts/xmnpu/fp8/dev/device_<tag>.log`。

### 10.3 320x240 实测（附加，量力）

命令：`... --verify --preset balanced --w 320 --h 240 --seed 0`。

- 设备运行成功（runner_exit=0）：IR 节点 1941，compile 后 plan 节点 2241
  （GC 对大图部分节点展开），plan 1,090,115 B，206 个输入文件共
  114.95 MB，全部 buffer 447.32 MB；instantiate 262.5 ms、launch 113.4 ms，
  wall 2.48 s（含 115 MB tar 推送后的缓存态）。
- 对拍结果：**device 输出与本地严格链 14/14 pass 逐元素 0 mismatch**
  （含 p13 614400 元素；`device_balanced_320x240_s0_local_compare.json`）。
- 对拍 `fsr4_ref_fp8.run_model` 从 p0 起出现差异：p0 1/307200（maxerr
  0.0078125=2^-7），p1 13、p2 65、p3 76、p4 273、p5 721、p6 470、p7 1637、
  p8 3174、p9 11590、p10 16025、p11 34214、p12 43904、p13
  154325/614400（maxerr 12.9375）。**原因不是设备/内核错误**：本地严格链
  在 320x240 同样有 p0 1/307200 的差异（`device_balanced_320x240_s0_vs_local`
  验证 device==local 全 14 pass 0 mismatch）；`fsr4_ref_fp8.conv2d_f32`
  按通道顺序 `acc += x*w`，而 exactconv 内核按 `(x[c0]*w[c0] +
  x[c0+1]*w[c0+1])` 成对累加，在 320x240 出现 1 个 f32 舍入边界后经 14 层
  放大。128x80 p5 1-LSB 同源（§9.3）。如需 320x240 相对参考也 0 mismatch，
  需把参考累加顺序改为成对（或让内核支持顺序求和），属于数值参考约定问题，
  非本设备链缺陷。
- 限制：480x360/640x480 未跑；当前严格链无 GC arena/内存复用，320x240
  已占 447 MB buffers，1080p 按面积 ×9 约 4 GB buffers 且节点/输入更大，
  设备 15.7 GB 总内存/8.2 GB 可用下不可直接整图；需要 arena 复用、分块
  （行/列）与更少 f16 中间缓冲才能扩展到 1080p。

### 10.4 文件与同步

- 改动：`tools/xmnpu_kernels_exactconv.py`（p6 f16 规格 + fp8 ELF 辅助，
  共享 exactconv 生成器最小 hunk，仅新增不改 CANONICAL_SPECS）、
  `tools/xmnpu_fsr402_fp8_full.py`（`verify_device` 真机路径与 `--verify`）、
  `tools/test_xmnpu_fp8_quant.py`（`--verify` 三配置真机链）、
  `artifacts/xmnpu/fp8/exactconv_fp8.elf`、设备 JSON/日志、本 §10。
- `exactconv.elf` 未变（仍 40496 B md5 `f6595503...`）；既有
  `test_xmnpu_exactconv.py`/`xmnpu_kernels_exactconv.py --selftest` 不回归。
- 设备目录：`/data/local/tmp/fsr4_npu/xmnpu/fsr402_fp8/`（runner + 7 ELF），
  子目录 `<tag>/` 放 plan/inputs/out；锁 `/data/local/tmp/fsr4_npu/.devlock`；
  未改系统分区。
- 回归（2026-12-18 14:21）：`test_xmnpu_fp8_quant.py` 全 PASS（含 3 个
  full-chain 配置）；`xmnpu_kernels_exactconv.py --selftest` OK（既有 6 内核
  40496B md5 `f6595503...`）；`test_xmnpu_exactconv.py --full` RESULT 5/5
  PASS（p0/p3/p6 64x40/320x240 全 0 mismatch）；`xmnpu_fsr402_fp8_full.py`
  本地 14/14；`test_xmnpu_fsr4_fp8.py` ALL PASS。
- SDK 同步：`sdk/xmnpu/tools/{xmnpu_kernels_exactconv.py,
  xmnpu_fsr402_fp8_full.py,test_xmnpu_fp8_quant.py}`、
  `sdk/xmnpu/notes/xmnpu-fp8-model.md`、
  `sdk/xmnpu/artifacts/fp8/{exactconv_fp8.elf,device_*.json,dev/device_*.log}`
  已复制并 md5 校验一致（`xmnpu_kernels_exactconv.py` 为共享生成器最小 hunk：
  仅新增 P6_F16_SPEC_A/B、FP8_SPECS、build_fp8_elf_bytes/write_fp8_elf，
  未改 CANONICAL_SPECS/exactconv.elf；已告知 lead/kc-conv）。
