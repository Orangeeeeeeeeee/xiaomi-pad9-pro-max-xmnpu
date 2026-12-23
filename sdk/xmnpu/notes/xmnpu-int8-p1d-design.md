# P1-d 二阶段设计：设备可执行 int8/u8 QConv 与 compile 路径

> 状态：设计稿（2026-12-22，kc-ir，task-89 配套；写给 kc-conv2 / kc-asm / kc-elem / lead 评审）。
> 范围：设备可执行 int8/u8 量化路径的**数值约定、QConv 分解与 bit-exact 论证、接口/错误码、测试与真机计划**。
> 本文不改 tools；落盘实现由 kc-conv2（内核+GC hook）与 kc-asm（接线/报告）按写范围实施。

## 0. 结论摘要（先看这里）

1. **Golden 口径以 ReferenceEvaluator 语义为准**（`tools/xmnpu_onnx_int8.py` 的 `_ref_qconv` / `_exec_node` 即 golden 定义的逐字转写）；ORT 1.32 CPU 的 QLinearConv 有 int16 成对饱和 bug，不能当 golden。
2. **QLinearConv 不能用 stock i8 conv + SDP 的 f32 requant 做到 bit-exact**：即使全部累加精确，最后一步 `acc·ratio + yzp` 的 f32 舍入也会在 tie 处失配（两模型 f32 理想路径 5 / 2 个输出元素失配）；stock 方案（kc-conv2 12:15 初稿 p17=6/p18=7）在 golden 输入上失配 271,062 / 92,463 个元素（约占输出 4.06% / 4.74%），原因是 f32 SDP 无法表示 per-OC 组合与 dead 通道的大 bias/Σw 修正。
3. **推荐路线（Exact-First）**：把 `qconv_i8` 分解为
   `im2col/pad（padding 值 = x_zp） → exactconv（raw u8/s8 × s8，分块整数累加，每块界 < 2^24） → 逐块 f32→i32 相加（int32 wrap）→ 生成式精确 requant 内核（double-double 起步，必要处 triple-double 模拟 f64 RN53）→ u8 NHWC`。
   - 累加可证明精确：按 OC 的权重 L1 界分块 `C/K`，每块 `|partial| ≤ 255·Σ|w| ≤ 2^24`，exactconv 的 f32 累加是精确整数。
   - requant：two-term double-double（TwoProd/Dekker + TwoSum）在**两模型全部 6,678,112 / 1,950,200 个 QConv 输出元素上已仿真验证 0 mismatch**；一般情形（|acc|>2^24 或严格模拟 golden f64 舍入）用三 term / 精确整数 emulation（§4.4）。
4. **非 QConv 量化算子是完整 e2e 的一部分，不能漏**：
   - `qlinear_matmul_u8`：可复用 exactconv 累加（按列/权重 L1 分块后 int32 累加），但 requant 公式不同（**先 rint 再加 y_zp**，见 §2）。
   - `qlinear_add_u8`：两模型 QAdd 的 scales/zp 全为标量（per-tensor）；可实现为 **256×256 u8 LUT（64 KB/节点）** 或 f64-emulation 内核，保证逐位一致。
   - `qgap_u8`（MobileNetV2）：golden 为 f64 累加/求均值/除 y_scale；f64 内 49 项累加精确（见 §4.6），用 f64-emulation（DDD）复现 3 次 f64 舍入。
   - ShuffleNetV2 的 QDQ + layout 链（`dequant → reshape/transpose/concat/split → quant`，16 段，输入分支 scale 不同）**不是整数恒等**；按 f32 语义逐元素计算：`f32(x-zp_in)*s_in` 再 `f32(v/s_out)` rint + zp_out clip。可走 **字面分解**（新 `dequant_u8`/`quant_u8` 逐点内核 + 既有 f32 layout 扩展 `copy2d/gather`），不需要一次性做全部融合。
   - ShuffleNetV2 末尾 `dequant → reduce_mean_f32 → quant`（7×7×1024）：需按 numpy 顺序的 f32 均值和 f32 除/rint 内核（§4.6）。
5. **P-L2a 的 tma_loop_v1 真机 FAIL（c 全零）尚未修复**，本设计不使用循环内 TMA；新内核/分解只用已验证的 exactconv/ALU 模板或 P-M1 同构 `alu_loop_v1`。`TileBackend` 契约与 `tma_loop_v1` 不因本设计改变。
6. 首版验收口径（建议 lead 确认）：先本地 `--local-only` 在两模型上与 golden **逐位一致（0 mismatch / 全部输出元素）**，再按真机窗口分阶段（单节点→前 3 层→整 mobile→整 shuffle）验证并出正式报告；不再使用 `E_INT8_COMPILE_NOTIMPL` 掩盖未实现，改为精确的 `E_INT8_UNSUPPORTED_*`/`E_INT8_NATIVE_*` 诊断。

---

## 1. 现状与范围

- 语义 lowering + numpy interpret 已存在并验证：`tools/xmnpu_onnx_int8.py`（`lower_int8_graph`、`interpret_ir`、`interpret_gc`）、`tools/xmnpu_int8_ops.py`（`compile_node` 当前抛 `E_INT8_COMPILE_NOTIMPL`）、`tools/test_xmnpu_onnx_int8.py`（`--verify` 2/2 PASS，`models/golden/mobilenetv2_int8.ref.npz` / `shufflenetv2_int8.ref.npz` 对拍逐位 0/1000）。
- 语义 IR schema `xmnpu_int8_semantic_v1`（见 `notes/xmnpu-int8-p1d-skeleton.md`）：12 个语义 op，NHWC 物理布局、f32 输入/输出契约（见 `notes/xmnpu-int8-lowering.md` §3）。
- 现有可复用设备件：
  - `tools/xmnpu_exactconv_ops.py` + 已验证 ELF `exactconv.elf`（512-lane 1×1 phase conv；`in_kind ∈ {f16,s8,u8}`、`w_kind ∈ {f16,s8,u8,f32}`、`out_kind ∈ {f32,f16}`；raw 整数累加，f32 输出；OC∈{8,16,32,64,128,256,512} 且 R=512/OC；C∈[1,1024]；A 缓冲 [n_pix, C] 行主序，B 行 [C,OC] 权重（`replicated` 每 block 一份；`broadcast` 未真机验证）；约束见 `validate_spec` 与 `notes/xmnpu-exact-conv.md`）。
  - `tools/xmnpu_graph_compiler.py`（GC）：支持 `exactconv`、`copy2d`、`fill`、`f32_to_s32`、`quant_u8` 等；`interpret` 有 numpy 参考实现；layout 扩展 `xmnpu_layout_ops.expand_ir` 已支持 4D/5D layout。
  - kc-elem：`tilegen`、`alu_loop_v1`（已验证）、`tileir_ops`、`xmnpu_tileir_loopgen.py`（`tma_loop_v1` 仍 fail-closed）。
- 缺口：语义 op → 设备节点/内核的分解、QConv/MatMul 精确 requant、QAdd/QGAP/QDQ/ReduceMean 等非 QConv 量化算子、GC 接线与 e2e 真机验证。

## 2. Golden 数值约定（必须逐字对齐）

以下为 `tools/xmnpu_onnx_int8.py` 当前实现（即 `models/golden` 生成口径），`f32 = np.float32`，`f64 = float64`，`RN53` = round-to-nearest-even f64，`rint` = round-half-to-even，`wrap_i32` = 取低 32 位有符号整数：

**QLinearConv (`_ref_qconv`)**
```
res32[oc,oh,ow] = wrap_i32( Σ_{valid taps} int64(x - x_zp) * int64(w[oc]-w_zp[oc]) + int64(bias[oc]) )
ratio32[oc]     = f32( f32(x_scale) * f32(w_scale[oc]) / f32(y_scale) )     # 逐元素 f32 运算、逐 OC
R64             = f64(res32) * f64(ratio32) + f64(y_zp)                    # 先 f64 乘、再 f64 加
y               = clip_u8_or_i8( rint(R64) )
```
注：`out_dtype` 为 u8/i8；`x_zp` 标量；`w_zp` 标量或标量/逐 OC（两模型全部 `w_zp=0`）；`bias` 为 int32 或省略；padding 语义是 **对 `(x - x_zp)` 结果补 0**，不是对 `x` 补 `x_zp` 后再减。

**QLinearMatMul (`qlinear_matmul_u8`)**
```
C32 = wrap_i32( Σ_k A32[i,k] * B32[k,j] )          # A32=(a-x_zp), B32=(b-w_zp)
ratio32 = f32( f32(x_scale) * f32(w_scale[j]) / f32(y_scale) )
D = rint( f64(C32) * f64(ratio32) )                # 注意：这里先 rint
D = D + y_zp ;  clip 到输出 dtype
```
两模型均无输入 y_zp 之后的再 rint（y_zp 是整数）；注意与 QConv 的“先加 y_zp 再 rint”不同。

**QLinearAdd (`qlinear_add_u8`)**
```
r = ( f64(a) - a_zp ) * f64(a_scale) + ( f64(b) - b_zp ) * f64(b_scale)
r = r / f64(c_scale) + f64(c_zp)                    # f64 除法，不是乘倒数
y = clip( rint(r) )
```
两模型 QAdd 的所有 scales/zp 均为标量（见 §3）。

**QLinearGlobalAveragePool (`qgap_u8`)**
```
xf = ( f64(x) - f64(x_zp) ) * f64(x_scale)          # 逐元素 f64
yf = mean_f64(xf, spatial_axes)                     # f64 累加/除法
r  = yf / f64(y_scale) + f64(y_zp)
y  = clip( rint(r) )
```

**QuantizeLinear / DequantizeLinear（语义模块逐元素实现）**
```
quant:   q = rint( f32(x) / f32(scale) ) + zp ; clip 到 u8/i8
dequant: v = f32( f32(x) - f32(zp) ) * f32(scale)    # f32 运算
```
（`quant_u8_f32` 中 `x/scale` 为 f32 除法，`np.rint(q)` 对 f32 值做 half-even 后 cast int32，再加 zp、clip。）

**ReduceMean / MaxPool / layout 语义**
- `reduce_mean_f32`：numpy `np.mean(x_f32, axis=axes)`，f32 累加/除法顺序与 numpy 一致（见 §4.6）。
- `maxpool_u8`：u8 整数最大值，padding 按 `_maxpool2d`（ONNX MaxPool padding 值不参与，越界为 -inf 语义；u8 下等价于仅取有效位置）。
- `reshape/transpose/concat/split` 是纯数据重排（dtype 保持 u8 或 f32）。

**最终输出**：两模型 e2e 输出是 f32（经最终 DequantizeLinear）。`m1_*_int8` 报告的逐位比较按输出 dtype 逐字节/逐 bit；`bitwise=True` 要求 mismatch=0。

## 3. 两个模型的 int8 结构（统计自语义 IR，2026-12-22）

| 模型 | 语义节点 | QConv | 1×1 / 3×3 | group=1 / depthwise | stride1 / stride2 | QConv OC 集合 | QConv 空间范围 |
|---|---|---|---|---|---|---|---|
| mobilenetv2_int8 | 69 | 52 | 34 / 18 | 35 / 17 | 47 / 5 | 16,24,32,64,96,144,160,192,320,384,576,960,1280 | 224²→7² |
| shufflenetv2_int8 | 189 | 56 | 36 / 20 | 37 / 19 | 49 / 7 | 24,58,116,232,1024 | 224²→7² |

- 两模型 QConv 的 `w_zp` 全 0；`x_zp` u8 非零/零都有；per-OC `w_scale`（部分逐 OC）；所有 stride2 QConv 都是 3×3 depthwise/首层，3×3 的 `pads=1`（1×1 无 pad）。
- ShuffleNetV2 有 OC=**58 / 116 不是 8 的倍数**（58 mod 8=2，116 mod 8=4），`exactconv` 要求 OC 为 2 的幂且 ≥8 → **OC 补齐到 8 的倍数/2 的幂块并丢弃 padding 通道**（§4.3）。
- 非 QConv 量化节点：
  - mobilenetv2：`quant_u8_f32` 1、`dequant_u8_f32` 2、`qlinear_add_u8` 11（全部标量 scale/zp）、`qgap_u8` 1（输入 [1,7,7,1280] u8，`channels_last=0`，标量 scales）、`qlinear_matmul_u8` 1（[1,1280]×[1280,1000]，输入标量 scale、权重逐 OC 1000、输出标量）、`reshape_f32` 1（u8 的 [1,1,1,1280]→[1,1280] 重排）。
  - shufflenetv2：`quant_u8_f32` 18、`dequant_u8_f32` 34、`concat_f32` 16、`reshape_f32` 32、`transpose_f32` 16、`split_f32` 13、`maxpool_u8` 1（3×3 s2 p1，[1,56,56,24]）、`reduce_mean_f32` 1（f32 [1,7,7,1024] → [1,1024]，axes=(2,3)；前接 dequant，后接 quant → QMatMul）、`qlinear_matmul_u8` 1（输入标量 scale、权重逐 OC 1000、输出标量）、`qlinear_add_u8` 1（标量）。
  - ShuffleNetV2 的 16 段 QDQ+layout（concat/reshape/transpose）输入分支 scale 互不相同（同段内多个 dequant scale），**不是整数恒等**；`maxpool_u8` 先于 DQ，u8 整数 max 无损；末尾 Dequant→ReduceMean→Quant 不是恒等。

### 3.1 stock 路线分析结论（为什么不用 stock i8 conv + SDP）

分析脚本（/tmp，仅本地研究；可复算）结果：
- golden 输入上，以 exact 整数 acc 直接算 f32 理想 requant `f32(acc*ratio + yzp)`：mobile 5 个、shuffle 2 个元素失配（都在 `R` 距半整数约 4e-6 的 tie 位置）；把 ratio 改成 f64 仍 mobile 5 / shuffle 1 失配。**失配来自最终舍入精度，不是累加误差**。
- kc-conv2 初稿 p17=6 (`xs` 标量 + `xb` 数组) / p18=7 (`cs` 数组 + `cb` 标量)，`xs=x_scale`、`xb=bias*x_scale`、`cs=ws/y_s`、`cb=yzp-128`：对照 golden 失配 **mobile 271,062 / shuffle 92,463**（分布在各层；主要原因：SDP 在 f32 中计算 `(acc+xb)*cs+cb`，per-OC `ws/y_s` 组合精度不够，且 dead 通道的大 bias/修正超出 f32 整数精确范围）。
- SDP 参数数组约束：p17=5/p18=7 仅 1 个数组（`cs`）支持 OC≤224；p17=6/p18=7 两个数组（`xb,cs`）支持 OC≤96；超过后 stock 模板直接拒绝（OC=128 即失败）；QConv OC 最大 1280 → stock SDP 无法覆盖。
- stock i8 conv 只支持 stride=1（`notes/xmnpu-conv-raw.md`；stride 需全分辨率算完再 copy2d），depthwise 无可用 i8 stock 内核（xnnl dwconv f32 不可用/1×1 不可靠）；若用 im2col+dense 权重，SDP per-OC 仍不够精确。
- 结论：stock i8 conv 路线最多作为后续性能优化（需要新的精确 SDP/requant 型号或修 P-L2a），**不能作为 P1-d 验收路径**。

## 4. 选定路线：Exact-First 分解（推荐给 task-89 ①）

### 4.1 逻辑分解（对每个 `qconv_i8`）

```
u8/i8 输入 X (NHWC, [N,H,W,C_in])
  └─ (1) im2col/pad 打包: A_chunk = [n_pix_pad, K_chunk]（逐 block；padding 位置填 x_zp）
  └─ (2) 权重打包: W_chunk = [K_chunk, OC_chunk]（s8，按 K 位置行主序；OC_chunk 2 的幂）
  └─ (3) exactconv×J: partial_j = A_chunk_j · W_chunk_j（u8×s8 → f32 整数输出）
  └─ (4) int32 精确合并: acc = wrap_i32( B_i32[oc] + Σ_j cvt_i32_rne(partial_j) )
  └─ (5) 精确 requant: y = clip_u8( rint_exact( f64(acc) * f64(ratio[oc]) + y_zp ) )
  └─ 输出 NHWC u8（按 OC 块偏移写回）
```
- K 维 = 空间 tap × group 内输入通道（对 depthwise/group 的每组独立）；`B_i32[oc] = wrap_i32(bias[oc] - x_zp * Σ_{K_all} w[oc,k])`（`w_zp=0` 时；若 `w_zp≠0` 且不能保证为 0，见 §6 错误码 `E_INT8_UNSUPPORTED_WZP`，本阶段两模型均满足）。
- padding 必须由打包阶段填入 **x_zp**（因为 golden 等价于先算 `x-x_zp` 再对结果补 0：`(x_pad - x_zp)=0 ↔ x_pad=x_zp`），这样 `Σ x_pad w - x_zp·Σ_all w + bias` 对所有输出位置（含边界）一致，无需边界修正项。
- 1×1 stride=1、无 pad、且 `C_in` 不切块、且无需 OC 打包时，A 可零拷贝直接指向输入 NHWC（`[n_pix, C]` 连续）；其余都需 im2col/pack/gather 材质化。

### 4.2 exactconv 分块规则（必须满足 `validate_spec` 与 bit-exact 界）

1. **OC 分块**：`OC_chunk` 取 2 的幂且 `8≤OC_chunk≤512`；先按真实 OC 做 2 的幂分解（如 1280=512+512+256，1000=512+256+128+64+32+8，232=128+64+32+8），**OC 非 8 的倍数时先补到 8 的倍数**（58→64、116→120，padding 通道权重=0；或者直接补到 2 的幂；建议补到 8 的倍数再 2 的幂分解以减少无效通道）。输出只写回 `< 真实 OC` 的通道。
2. **n_pix**：`n_pix = N*OH*OW`；要求 `n_pix_pad = ceil(n_pix / R) * R`（`R=512/OC_chunk`），打包/填充额外行（输出丢弃）；`n_blocks = n_pix_pad / R`。
3. **C/K 分块（bit-exact 界 + TMA 8KB 窗口）**：每个 exactconv 调用内，对每个 OC 有 `|partial| ≤ 255 * L1_chunk[oc]`（u8 输入；s8 为 `128*L1`），其中 `L1_chunk[oc] = Σ_{k∈chunk} |w[oc,k]|`。要求 `max_oc 255*L1_chunk[oc] ≤ 2^24`（建议取安全阈值 `2^23`），即每块 `L1_chunk[oc] ≤ floor(2^24/255)=65793`（按 2^23 则 32896）。
   - **窗口硬约束（`EO.validate_spec`，phases=1, in=u8→in_elem=1, w=s8）**：`A window = n_a_planes*R*C*1 ≤ 8192`（n_a_planes=1）、`B row = C*OC ≤ 8192`、`C window = 512*out_elem = 2048 ≤ 8192`；`R=512/OC_chunk`。故 `C_chunk ≤ min(1024, 16*OC_chunk, floor(8192/OC_chunk))`，逐 OC_chunk：**8→128、16→256、32→256、64→128、128→64、256→32、512→16**（kc-conv2 12:55 复核更正；原稿只写 1024 过宽，会导致 validate_spec 拒绝）。
   - 分块算法（编译期，确定性）：对给定 OC_chunk，按 K 位置顺序贪心累加，维护每个 OC 的 L1 前缀；若再加入位置 k 会使任一 OC 超 L1 预算或 `K_chunk > C_chunk_max(OC_chunk)`，则在 k 前切块；得到 J 个 K 块。各 OC_chunk 可有不同的 K 分块（A 打包按块进行）；K 位置顺序固定为 `[tap][group_c]`（确定性，供重放/缓存）。
   - kc-conv2 按上述约束与贪心 2 的幂 OC 分块、**OC 先补到 8 的倍数再分块**估算并 Stage-1 数值验证：QConv 需 **1177 个 exactconv 节点**（mobile，52 个 qconv）/ **533 个**（shuffle，56 个 qconv；原 560 为未补 8 的旧算）；若强制 OC=8 则 **3643 / 1679** 个节点。kc-conv2 `sim_qconv_device.py`（/tmp/kc_conv2_int8，后续落 `tools/xmnpu_int8_device.py`）对两模型全部 QConv 输出与语义 golden 对拍：**exact64 与 DD 均 0 mismatch（6,678,112 / 1,950,200 元素），naive f32 5 / 2 mismatch**；max partial **211,434 / 337,027**（均 < 2^23）。两模型所有块的实际 L1 与窗口由编译器静态计算并写入 plan 元数据（供自检）；违反即 `E_INT8_EXACTCONV_CONSTRAINT`。
4. **depthwise/group**：按输出通道每 8 个一组（`OC_chunk=8, K_chunk=9*8=72`），W 为对角块（每 8 通道一组只含自身 8 个输入通道的 9 taps）；K L1 最大 `72*127=9144` → 255*9144=2.33M <2^24，单块；A 打包只取这 8 个通道的 3×3 窗口（padding 填 x_zp）。**dense block-diag 开销从 C× 降到 8× MAC**（对 C=384 约 8 倍而非 384 倍），权重 buffer 也小得多（例：112² depthwise 96ch → 每 8ch chunk B=72*8*196≈113KB replicated）。
5. **B 布局与权重内存（kc-conv2 12:55 实测估算，待按最终分块器复核）**：`exactconv` 的 B 行是 `[w_kind, OC]` 行主序，每 block 重复一份（`weight_mode="replicated"`）；`broadcast` 模式（P1[0]=0 pitch=0，B 只存 1 行）**尚未真机验证**。总 replicated B 字节 ≈ `n_pix_pad/512 * Σ K_chunk * OC_chunk²`（随 OC_chunk 线性增大；plan hex 传输再 ×2）。估算：贪心 2 的幂分块下 replicated **mobile ~144.4MB / 1177 节点、shuffle ~46.2MB / 560 节点**；强制 OC=8 分块下 replicated 降至 **mobile ~16.9MB / 3643 节点、shuffle ~5.4MB / 1679 节点**；broadcast 只需 **mobile ~3.21MB（1177 节点）、shuffle ~1.83MB（560 节点）**。首版建议：接口保留 `weight_mode` 参数；在 broadcast 未验证前可先用 **OC=8 replicated 低内存回退**（节点数多但 B 小）或 2 的幂 replicated，并请 lead 批准做 **n_blocks≥2 的最小 broadcast 单节点探针**（本地 interpret 后真机最小规模、持锁、timeout；PASS 后再切 broadcast）。权重常量预算需写入 plan/内存报告并用 liveness 复用 A/partial 缓冲。
   - **int32 wrap 边界（kc-conv2 Stage-1 复核）**：shuffle 有 4 层（v_465_quantized、v_548_quantized、v_580_quantized、v_596_quantized）的 `|acc+B_i32|` 峰值 **2,147,519,706 > INT32_MAX 2,147,483,647（超 36,059）**，不可写成“int32 内”。这些是 dead 通道（`w_scale ~1e-15`、bias = -2^31）：int32 wrap 后 `R≈±3.6e-6 → rint=0`，未 wrap 也 `→0`，golden 为 0；ONNX ReferenceEvaluator 的 golden 本身就是 int32 matmul wrap。因此设备端 int32 累加必须 **mod 2^32 wrap（不得饱和）**，并加入边界单测；im2col/xzp 修正项与 int32 wrap 交换顺序结果一致。
6. **exactconv 约束自检**：调用前必须通过 `EO.validate_spec` 与 `EO.geometry`（n_pix%R==0、C≤1024、OC 合法、A≤8192、B row≤8192、C window≤8192）；不满足即编译期报错 `E_INT8_EXACTCONV_CONSTRAINT`，不得静默改语义。

### 4.3 精确累加与 int32 合并

- 每个 exactconv 调用的 partial（f32）是 `|partial|≤2^24` 的整数，f32 精确表示；不同 K 块的 partial 必须按整数相加并处理 int32 wrap。
- 合并路径：
  - 单 K 块且 `|B_i32 + partial| < 2^24`（alive 通道）：可在 f32 直接加 B 后再 requant，但为统一与安全，**推荐一律走 int32 合并内核**：`f32_to_s32(partial)`（GC 已有：rint→clip int32；对精确整数等价）→ int32 加（ISA int32 add 自然 wrap）→ 再加 B_i32。
  - 多 K 块：所有 partial 缓冲保持 f32 精确整数；requant 内核内部逐个 `cvt_i32_rne(partial_j)` 后 int32 累加（或先用独立 `f32_to_s32` + int32 add 内核落成 int32 部分和，再由 requant 读取；两种都行，前者省内存/节点）。
- **静态死通道优化**：若在进入 requant 前可证明该 OC 对所有输入输出恒为 0 或 255（区间分析：`acc ∈ [B-255·Σ|w|, B+255·Σ|w|]` 不跨 int32 溢出且 `R` 全程 < -0.5 或 >255.5），编译期把该 OC 输出置常量（由 requant 直接写 255/0 或 `fill`），可跳过 dead 通道的 exactconv/requant 计算。只有满足“区间不跨 int32 wrap”才允许做该优化（否则按完整 int32 wrap 路径算）。两模型中有 dead 通道（mobile alive 静态界无超界、无静态恒饱和通道；shuffle 57 个静态恒饱和、16 个 alive 静态界超 2^24 但 golden 实际小），实现时按层输出统计验证优化前后 bitwise 一致。
- **ShuffleNetV2 的 16 个 alive 通道静态最坏界 >2^24**：worst-case 输入可能使某 K 块内 partial 超界？分块按权重 L1 已保证每块 `255*L1≤2^24`，所以即使总 acc 很大，每块仍精确；块后 int32 合并可覆盖到 2^31（总 |acc| ≤ 255·Σ|w| + |B|；若 >2^31 由 int32 wrap 处理，requant 的 f64(acc) 对全 32-bit 精确——f64 有 53 bit）。因此 **K 分块策略对任意 u8 输入都保持精确**，不依赖 golden 输入的值分布；前提是每块 L1 界满足，且 int32 合并提供 wrap。这样比“只对 golden 输入验证”更强。

### 4.4 精确 requant 内核（核心难点）

输入：`acc_i32`（int32，已含 B 与 wrap）、`ratio`（f32，逐 OC）、`y_zp`（标量/逐 OC int）、输出 dtype（u8/i8，两模型 QConv/QMatMul 均 u8 输出）。目标：
```
R_gold = f64(acc_i32) * f64(ratio) + f64(y_zp)     # f64 乘、加各一次 RN53
q      = rint(R_gold)                              # half-to-even
y      = clip(q, qmin, qmax)                       # u8: [0,255]
```
（QMatMul 变体：先 `q0 = rint(RN53(f64(C_i32)*f64(ratio)))`，再加 `y_zp`、clip——实现上加一个 `z_after_round` 标志。）

**方案 A（P1-d 首版推荐）：double-double（2-term f32 expansion）**
- 前提 `|acc_i32| ≤ 2^24`（alive 通道均满足；dead 走常量；其余见下）：此时 `f32(acc)` 精确；`ratio` 24-bit；乘积是 48-bit 精确，可在 f32 EFT 下用 `(hi,lo)` 两项精确表示；加 `y_zp`（整数 ≤255）用 TwoSum 保持两项扩展。
- 要点（可直接转写为 ALU 指令序列）：
  ```
  split(a): c = 4097*a; hi = c - (c - a); lo = a - hi        # f32 乘法/减法，无 fma
  two_prod(a,b): p = a*b; (ah,al)=split(a); (bh,bl)=split(b)
                 e = ((ah*bh - p) + ah*bl + al*bh) + al*bl
                 return (p, e)                             # 顺序按括号，f32 每步
  two_sum(a,b): s = a+b; v = s-a; e = (a-(s-v)) + (b-v)
  dd_add_yzp(hi,lo,z): (s,e)=two_sum(hi, f32(z)); e=e+lo; return two_sum(s,e)
  ```
  `R=(hi,lo)`；判定 rint：先取 `q=rint(hi)`，利用 hi/lo 精确比较残差处理 `.5` tie（`h=floor(hi); frac=hi-h; if frac==0.5 then tie→按 lo 符号/奇偶；否则按 hi 远离/靠近`）；等价做法是把 `(hi,lo)` 与半整数比较后 RNE。写 ALU 时可用 `756/0c`（f32→s32 RNE）对 hi 转换并结合 lo 残差修正。
- **已验证**：DD 仿真对两模型全部 QConv 输出 0 mismatch（6,678,112 / 1,950,200 元素；同脚本 f32 理想路径 5 / 2 mismatch）。详见附录 A 脚本 `dd_requant_check.py`。
- **边界/限制**：DD 仅为 48-bit 精度；golden 在 f64 中加 `y_zp` 后是 53-bit RN53。若 `R` 与半整数距离落在 DD 误差量级（约 `2^-40`）可能出现 1 个元素 tie 差异。对两模型 golden 数据不存在（已全量验证），但**严格全输入保证**需方案 B。首版可：alive 通道 `|acc|≤2^24` + DD + 编译期/离线告知该限制；对 `|acc|>2^24` 的 alive 通道或要求严格保证时走方案 B。

**方案 B（严格 bit-exact，建议作为 requant 最终形态）：三 term expansion（DDD）模拟 f64 RN53**
- 任意 int32 acc（32-bit）与 f32 ratio（24-bit）精确乘积 ≤56-bit；`+ y_zp` 整数（≤8 bit 整数部分）总精确位数 ≤56-bit（对齐后）；3-term f32 expansion 有约 72-bit 精度，足以精确持有“acc×ratio 精确值”和“+y_zp 精确值”，并按 RN53（53-bit mantissa）舍入得到与 golden 完全相同的 f64，再做 rint。
- 实现步骤：
  1. `acc_i32` 精确拆成两项 f32：`a_hi = f32(acc_i32)`（RNE），`a_lo = f32(acc_i32 - int64(a_hi))`（残差绝对值 <2^7 的整数，精确）。任意 int32 均可两者精确表示。
  2. 用 EFT `two_prod` 展开 `(a_hi+a_lo)*ratio`：需要三项扩展 `(p0,p1,p2)`（`two_prod(a_hi,r)`、`two_prod(a_lo,r)`、重正化/累加；只用 f32 加减乘，Dekker 分裂）。
  3. 加 `y_zp` 到三项扩展（TwoSum/Renormalize）。
  4. 把三项扩展**舍入到 53-bit f64 表示**：由高项指数确定 ulp，比较剩余低位与 sticky，实现 RN53；或者若所用设备最终支持 f64 则直接 f64。对于 |R|≥2^53 的大值，rint 前结果已是偶数整数，可直接 clip/饱和。
  5. 对 f64 结果做 half-even rint（等价于 compare `frac`），clip 到输出 dtype。
- 方案 B 仅在 ALU f32 原语上实现；指令数约为 DD 的 1.5–2 倍；先在两模型上离线仿真（对全部元素 + 随机压力，含精心构造的 tie）验证 0 mismatch 后再上真机。**对 P1-d gate（两模型）用 A 即可；B 用于去掉“golden 数据验证”限定，作为完成定义（DoD）的严格版本。**

**方案 C（可选，若只关心两个模型）**：在 alive 通道上直接用更高精度 f64 的主机预计算？不可行（acc 随输入动态）。仅备选：生成每个 OC 的查找表/分段线性？acc 范围大（±百 K），不适合。

**丢包/特殊值**：`ratio=0`（保护）→ R=y_zp，直接输出 clip(y_zp)；ratio 非有限/NaN 由编译器拒绝（`E_INT8_BAD_SCALE`）；`|acc|` 超出 f64 53-bit 时（|acc|>2^24 且 ratio 大）结果必饱和（|R|>255.5），可在步骤前用 f64 近似快速判定饱和；但需保证判定本身不会把接近 255.5 的误判，按方案 B 精确算即可（或边界情形直接走 B）。

### 4.5 其他量化算子路线

| 语义 op | 两模型实例 | 设备路径（建议） | bit-exact 关键 |
|---|---|---|---|
| `qlinear_matmul_u8` | 2（mobile/shuffle 各 1） | A=[1,K] u8 打包成 exactconv A（n_pix=1→pad 到 R；K 按 `C≤1024` 与 L1 分块，每块 partial 精确 int32 累加）；OC=1000 按 2 的幂分解（512+256+128+64+32+8，无 padding）；B 权重 [K,OC_chunk] s8（w_zp=0 模型；否则同 QConv 限制）；同一 requant 内核 `mode="matmul"`：`rint(RN53(f64(C)*f64(ratio))) + y_zp`、clip | 与 QConv 的差别是 **y_zp 在 rint 之后加**；`C` 的 int32 matmul wrap 与 numpy int32 matmul 相同；每块 partial 与 int32 合并同 §4.3 |
| `qlinear_add_u8` | 12（均为标量 scale/zp） | **推荐 LUT**：输入两 u8，per-tensor 标量参数 → 编译期用 numpy f64 golden 公式生成 256×256 的 u8 LUT（64 KB），设备单内核 `index = a*256 + b; y = LUT[index]`（u8 输出）；逐通道/广播版本需另设计（当前两模型无）。LUT 放在 plan 常量区（每节点 64 KB×12≈768 KB） | LUT 用 §2 的精确 f64 公式生成，逐元素 bit-exact；注意 golden 中 `r/csc + czp` 是 f64 除法；rint half-even；clip |
| `qgap_u8` | 1（mobile；[1,7,7,1280]→[1,1,1,1280]） | 新内核 `qgap_u8`：对每通道把 49 个 u8 加为整数 `S`（≤12495）；`xf` 求和精确：`xf_i = f64(x_i - x_zp)*f64(x_scale)`，因 `x_i-x_zp` ≤255、scale 24-bit → 每项 ≤32-bit 精确，49 项和 = `(S - N*x_zp)*x_scale` 精确（≤38-bit 可表示于 f64）；按 golden 的运算顺序做 f64 均值/除/加（需 f64 RN53，DDD 或整数+分数实现）；rint、clip | golden `np.mean` 的求和顺序：每项 f64 精确且数学和唯一、在 f64 中可精确表示（无需担心顺序）；舍入步骤只有 `yf = Sf64 / f64(N)`、`r = yf / f64(y_scale) + f64(y_zp)`；用 DDD 模拟三次 RN53；最后 rint |
| `reduce_mean_f32` + 前后 DQ/Q | shuffle 末尾 [1,1024,7,7] f32 | 按 f32 字面路径：`dequant_u8_f32`（[1,1024,7,7] u8→f32）→ `reduce_mean_f32`（axes 2,3；每通道 49 个 f32 按 numpy 顺序相加，再除以 49 f32）→ `quant_u8_f32`（f32 x/scale、rint、+zp、clip）→ QMatMul；或融合单内核减少内存 | 必须复现 numpy：`np.mean` 对 49 个连续元素按行主序顺序 f32 累加（当前 numpy 版本下 49<128 无 pairwise 分块；需在本地以 `np.add.reduce` 对随机数对拍确认；实现内核按顺序 49 次 f32 加，再 `/ f32(49)`）；quant 用 f32 除法 + RNE + clip |
| 16 段 DQ→layout→Q | shuffle | 字面分解：`dequant_u8_f32`（每分支按自身 scale/zp 生成 f32）→ 既有 f32 layout 扩展（reshape/transpose/concat/split；`xmnpu_layout_ops.expand_ir` 的 copy2d/gather 按 f32）→ `quant_u8_f32`（标量 scale/zp + f32 除 + rint + clip）；中间 f32 buffer 走现有内存规划 | golden DQ=`(f32(x)-f32(zp))*f32(scale)`；Q=`rint(f32(x)/f32(scale))+zp` clip；layout 是纯重排不改变值。若内存/性能需要再融合 DQ+Q 为单 `requant_layout`；正确性先用字面路径 |
| `dequant_u8_f32` | mobile 2、shuffle 34 | 逐点内核：u8→s32→f32（`f32(x-zp)`，注意减 zp 在 f32；|x-zp|≤255 精确）再乘 f32 scale；或现有 `cvt_u8_f32`+fma（确认 f32 运算顺序 `(x-zp)*scale` 与 golden 一致） | 输出 f32 两模型都用于最终输出/ReduceMean；逐位 |
| `quant_u8_f32` | mobile 1、shuffle 18 | 新内核（或组合 f32 除/rint/zp 的逐点内核）：逐元素 `q = rint_f32_to_i32(x / scale)` + zp clip；per-channel scale 在 final FC/QDQ 中可能逐 OC（检查具体节点；QDQ 的 scale 为标量或逐通道需按 meta），内核支持 per-channel 广播 | 必须与 numpy f32 除法+rint 完全一致；不能用 `x*(1/scale)` 代替除法 |
| `maxpool_u8` | shuffle 1（3×3 s2 p1） | 整数 max 内核/现有 pool 的 u8 扩展；padding 不参与 | 整数 max 精确 |
| `reshape_f32`（u8） | mobile 1 | 纯重排（u8 [1,1,1,1280]→[1,1280]）；现有 layout 扩展或直接别名 | 无算术 |
| 布局（transpose/concat/split）on f32 | shuffle 16 段 | 复用 `layout_*` + `copy2d`/`gather`；注意 NCHW 逻辑↔NHWC 物理与 axis 转换语义由既有 layer 处理 | 值不变 |

> 说明：两模型 e2e 设备路径还包含输入/输出的 f32↔u8 边界（`quant_u8_f32` 输入、`dequant_u8_f32` 输出），以及 mobile 的 `reshape_f32` 和 shuffle 的 `maxpool_u8`；上表已覆盖。建议实现顺序：QConv(+im2col+requant) → QMatMul → QAdd LUT → dequant/quant → ReduceMean/QGAP → layout/maxpool 复用。

### 4.6 性能/内存粗估与限制

- QConv 算术量：pointwise/depthwise 由 exactconv 的 512 lane tile 完成；depthwise 8 通道分组 block-diag 后 MAC 是真实 depthwise 的 8 倍（仍很小）；3×3 group1 stride2 用 im2col（输出像素数×9×C×OC）比 stock 直接卷积多 9× MAC？exactconv 是 1×1 GEMM：3×3 卷积 MAC = OH*OW*OC*C*9，与真实卷积相同，只是 im2col 把输入展开（多拷 9 倍输入字节）。**算术量不变（除 depthwise 8×）**，主要代价是 im2col 拷贝、weight replication 和中间 partial 缓冲（f32 4B/元素）。
- 权重/中间缓冲内存（**以 `tools/xmnpu_int8_device.py` inventory 实测为准**，13:24 复核；早先“144.4MB/46.2MB、broadcast 3.21/1.83MB”为粗估，已作废）：贪心 2 的幂 OC 分块 replicated **mobile 102,873,472 B / shuffle 38,528,448 B**；broadcast **mobile 2,639,328 B / shuffle 1,407,336 B**（未真机验证）；A **25,338,592 / 8,089,520 B**；partial C **46,092,288 / 15,478,784 B**；xpad **4,372,812 / 1,177,508 B**。节点：exactconv 1177/533、merge 960/432、requant 960/432、copy2d **109,645 / 36,189**、zero 0/13（全模型总节点约 11.2 万/4.6 万量级，进入 GC 前须评估分段/guard/instantiate 限制；唯一 exactconv 内核变体 mobile 25 / shuffle 17）。plan hex 传输 ×2；需 liveness 复用 A/partial，并优先推动 broadcast 最小探针（lead 批准后）。
- 性能是否“可接受”需真机测量：P1-d 目标先正确性；预计 shuttlenet/mobile 可能明显慢于 stock/f16 手写路径（im2col+多 chunk+requant），但用已有 exactconv/ALU，避免新 loop 依赖。记录每层节点数、buffer 峰值、计划内存与真机耗时，作为后续生成式内核优化依据。
- 尚未支持（本阶段返回明确错误码）：`w_zp≠0` 的 QConv/QMatMul（需生成式内核）；`group` 非 1/非 depthwise；`OC`/padding/dilation 超出 exactconv 约束；非整数/非有限 scale；控制流等非目标算子。

## 5. 精确性论证摘要

- **引理 1（partial 精确）**：若每块内 `255·L1_chunk ≤ 2^24`（u8 输入），则 exactconv 内部所有部分和的绝对值 ≤ 该上界（三角不等式），f32 可精确表示每个整数部分和，因此输出的 f32 值等于精确实数和。`u8` 输入使用 `x` 原始值（不预减 xzp），`B` 承担 `-x_zp·Σw` 项；im2col 把 padding 填 `x_zp`，使 `Σ x_pad w - x_zp Σ_all w` 恰为 `Σ_{valid}(x-x_zp)w`；等价于 golden int64 精确和后再 wrap int32（整数模 2^32 加法的结合律，任意分块顺序结果相同）。
- **引理 2（int32 合并）**：各块 partial 精确整数且 <2^24，`f32_to_s32`（rint）无损；ISA int32 加法按二补码 wrap，等于 golden `astype(int32)` 的低 32 位语义；`B_i32` 预先按 int64 计算后取低 32 位，和先加后取低位相同。
- **引理 3（requant）**：
  - 方案 B 的三项扩展精度足以精确表示 `acc_i32 × ratio`（≤56 bit）与 `+y_zp`，再经显式 RN53 得到与 golden 完全相同的 f64，随后 half-even rint/clip 即 golden 输出 → 对所有合法输入 bit-exact。
  - 方案 A（DD）对 `|acc|≤2^24` 的乘法精确（24×24=48 bit），加法在 DD 48-bit 内进行；与 golden（53-bit f64）的差异仅可能发生在 f64 低位舍入影响 rint 的边界情形（误差约 2^-40 级）；两模型全输出验证 0 mismatch（附录 A），作为 P1-d gate 实测 + 限制说明；若要求无限制保证则启用方案 B。
- **其他 op**：QAdd LUT 直接按 golden 公式预计算 → 逐元素 bit-exact；QMatMul 与 QConv 同引理 1/2/3，公式差异（y_zp 后置）由内核 flag 保证；QGAP 的 f64 求和精确性见 §4.5；f32 字面路径（DQ/ReduceMean/Q/layout）每步运算顺序与 dtype 对齐 numpy 即逐位一致（实现需用精确 f32 除法/乘法，不得改用近似倒数）。
- **验证覆盖**：静态分块保证不依赖测试输入；动态 golden 验证（两模型）作为端到端证据；构造性随机/tie 测试作为内核级证据。

## 6. 接口、错误码与 GC 集成建议

### 6.1 模块边界（不破坏现有语义路径）

- **语义 IR 保持原样**（golden oracle）：`lower_int8_graph(graph, *, strict=True)` 默认返回当前语义 IR；`interpret_ir`/`interpret_gc` 不变。
- 新增设备 lowering（建议放 `tools/xmnpu_onnx_int8.py` 或新模块 `tools/xmnpu_int8_device.py`，由 kc-conv2 主写；kc-ir 可协助数值/接口评审）：
  ```python
  def lower_int8_device(graph, *, strict=True) -> LoweringResult: ...
  ```
  输出 legacy IR（schema 建议 `xmnpu_int8_device_v1`）可由 GC compile/interpret 执行；保持 `io_layout`/f32 输入输出边界不变（输入先 `quant_u8_f32`，输出最终 `dequant_u8_f32`）。
- GC 接线：`xmnpu_int8_ops.compile_node` 对设备路径不再抛 `E_INT8_COMPILE_NOTIMPL`；在 `compile_model`/e2e 增加选择参数（建议 `--int8-backend {auto,device,semantic}`，默认 `auto`：语义校验通过后尝试 device；若 device 未实现则 **fail-closed** 报告 `blocked[compile]`，不得回退成假通过）；`GC.interpret` 对新设备节点用 numpy 参考实现（用于本地 `--local-only`）。
- 设备节点/内核建议（按实施优先级）：
  1. `im2col_pack_u8`（attrs：kernel/stride/pad/dilation/group、K_chunk 位置表、pad_value=x_zp、n_pix_pad；输出 [n_pix_pad, K_chunk] u8 或 s8）
  2. 复用 `exactconv`（`in_kind=u8/s8, w_kind=s8, out_kind=f32, phases=1, phase_base=0, weight_mode=replicated`）生成 partial
  3. `int8_requant`（新生成内核；attrs：`n_partials`, `oc_chunk`, `oc_offset`, `oc_total`, `mode="qconv"|"qmatmul"`, `z_after_round`, `y_zp`, 标量或 per-OC `B_i32`/`ratio` 常量表、DD/DDD 选择、输出 dtype/stride；输入 J 个 partial f32，输出 u8 写回 NHWC 对应列偏移）
  4. `qadd_lut_u8`（LUT 64KB 常量；输入 a,b u8，输出 u8）
  5. `qgap_u8`、`dequant_u8_f32`、`quant_u8_f32`、`reduce_mean_f32`（按 §4.5 语义）、`maxpool_u8`；layout 用既有扩展（必要时补 u8 copy2d/gather 支持）
  - 新内核/ELF 需按 kc-guard provenance 规则登记 recipe/guard（不放宽白名单），并遵循 `tma_loop_v1` 未验证不得使用的约束（requant 生成优先用已验证 ALU/`alu_loop_v1` 模板或 direct ALU 内核）。
- 输出 report 增补字段（m1 报告/本地）：`int8_backend`（semantic/device）、`int8_kernel`、`bitwise`、`golden_mismatch`、`compile.blockers`、`device_verified`；`P1-d` 状态文案按 lead 裁决 (a) 更新为 device 实现后的真实状态。

### 6.2 错误码（替换 `E_INT8_COMPILE_NOTIMPL`）

| 错误码 | 触发条件 |
|---|---|
| `E_INT8_UNSUPPORTED_OP` | 设备路径尚未实现的语义 op（列明 op 名） |
| `E_INT8_UNSUPPORTED_ATTR` | 不支持的属性（w_zp≠0、group∉{1,C}、dilation≠1、非 u8/i8 输出、ceil_mode≠0 等；两模型不应触发） |
| `E_INT8_EXACTCONV_CONSTRAINT` | 分块后仍违反 exactconv 约束（C>1024、OC 非 2 的幂、buffer 超 8192、n_pix 等） |
| `E_INT8_ACC_BOUND` | 无法在 L1 预算内切分 K（单权重项 |w| 过大/异常）或 int64 合并溢出 |
| `E_INT8_BAD_SCALE` | scale 非有限/≤0、ratio 计算溢出/NaN |
| `E_INT8_LAYOUT` | 布局/axis 转换失败（rank 不支持、物理形状不一致） |
| `E_INT8_NATIVE_COMPILE` | 新 ElF/模板组装/guard 校验失败（fail-closed；不得产假 plan） |
| `E_INT8_DEVICE_UNVERIFIED` | 设备路径未经真机验证时用于 e2e 设备执行（本地 --local-only 不受限） |
`E_INT8_COMPILE_NOTIMPL` 仅在过渡期保留给尚未迁移的节点，不再作为最终状态。

## 7. 测试与真机验证计划

1. **内核数值单元（本地，无设备）**
   - exactconv 分块+padding=xzp 重组：用 numpy 模拟（或 GC.interpret）逐元素对比 golden QConv 公式（随机 u8、x_zp∈{0,1,123,128,255}、w_zp=0、per-OC scale、stride/pad/group 组合）；要求 0 mismatch。
   - requant：方案 A（DD）与方案 B（DDD）在 `acc_i32` 全域（含 ±2^24/±2^31 边界）+ 随机/边界 ratio + y_zp 下与 golden f64 公式逐元素比较；构造 tie 样例（mobile 已知失配点、R 距 .5 为最小可表示/次小值）。DD 需报告与 golden 差异点（若有）及出现条件；DDD 要求 0。
   - QMatMul/QAdd LUT/QGAP/dequant/quant/ReduceMean 内核级对拍（numpy golden）。
2. **模型本地（`--local-only`）**
   - 两模型 device IR 编译通过、新 ELF guard/provenance 通过；GC.interpret/本地仿真对 golden 全输出逐位 0 mismatch；与语义 `interpret_ir` 中间层交叉验证；`m1_*` 报告更新。
   - 回归：`test_xmnpu_ir`、`test_xmnpu_onnx_int8 --verify`、`test_xmnpu_compile`、`test_xmnpu_lowering`、`test_xmnpu_e2e_model`、`test_xmnpu_tilegen`、QA 26/26；冻结 f16/f32 模型 plan sha 不变。
3. **真机（需 lead 窗口/持锁/timeout/guard 登记）**
   - 阶段 1：单节点最小 qconv_i8（如 C=8/16、OC=8/16、u8、x_zp=0 与非 0、per-OC scale、stride1，含 tie 构造输入与 0/255 极端值），`DeviceSync=0` 且输出逐位一致；记录 ELF/md5/fnv64/耗时。
   - 阶段 2：mobile 前三层（QConv→...）含 stride2 3×3 首层、x_zp=0/非 0 邻居；阶段 3：整 mobile；阶段 4：整 shuffle（含 depthwise 8×块、QDQ 链、ReduceMean）。每阶段最小输入、单次执行、带 timeout；结果异常立即停止离线分析（AGENTS §2/§7）。
   - 性能记录：每层/整网耗时、N_blocks/buffer 峰值、与 f16 FSR4 基线对比，判定“可接受”或需要后续优化（P2 内核生成/减少 weight replication）。
   - 不触碰未验证 TMA loop；不使用 P-L2a fail 的模板。
4. **证据落盘**：`artifacts/xmnpu/int8/` 下报告（local/device JSON、日志摘要、hash），notes 更新设计/限制与复现命令；kc-model 写 `m1_*_int8.json`，P4 报告按 lead 裁决记录真实状态。

## 8. 分工建议与风险

- **kc-conv2**（task-89 owner）：实现 §4 设备节点/内核与 GC 接线、本地 numpy 参考；主导实现，kc-ir 协助数值/接口评审（本文档）。
- **kc-asm / kc-elem**：模型接线与报告；layout/copy2d/loopgen 支持；provenance/guard 登记。**lead**：冻结 window、真机调度、验收口径确认。
- 风险：
  1. DD 与 golden f64 的理论 tie 边界差异（方案 A 为非严格保证）；用方案 B 或明确限制；两模型实测 0 mismatch。
  2. Shuffle QDQ/ReduceMean 的 f32 求和顺序、f32 除法/rint 需逐指令与 numpy 对齐；若设备 f32 操作实现有差异（如 DAZ/FTZ 非正规数）需验证 scales 范围（两模型 scales 非极端，风险低）。
  3. 新内核生成依赖：`tma_loop_v1` 真机 FAIL 未修复 → 只能 ALU/已验证模板；数值 emulation（DD/DDD）指令数较多，生成式实现工作量/性能需评估。
  4. weight replication 内存与 im2col 缓冲峰值（§4.6 实测：replicated mobile 102.9MB / shuffle 38.5MB；broadcast 2.64MB/1.41MB 未真机验证；copy2d 节点 10.96 万/3.62 万）；需 liveness 复用、评估 plan 节点数，并做 broadcast 最小探针。
  5. OC 非 8 倍数需 padding 通道；一点输出通道错位会破坏全图（测试需逐通道检查）。
  6. QAdd LUT 常量 12×64KB；若后续模型有 per-channel QAdd，需要通用 DDD 内核替代。
  7. 真机设备安全：任何新 ELF 先本地仿真+guard，再最小规模持锁 timeout；异常即停。

## 9. 复现命令与参考

- 语义/基线验证：`tools/mlvenv/bin/python tools/test_xmnpu_onnx_int8.py --verify`；`tools/mlvenv/bin/python tools/xmnpu_e2e_model.py --models mobilenetv2_int8 shufflenetv2_int8 --local-only --no-report`（当前预期 `blocked[compile] E_INT8_COMPILE_NOTIMPL`，device 实现后替换）。
- 本地分析脚本（本次临时放 `/tmp/kc_ir_int8/`，证据值见附录 A）：`exact_analysis.py`、`bound_analysis.py`、`dd_requant_check.py`、`design_stats.py`、`qdq_check.py`。需要时可由 notes 中数值复算。
- 相关文档：`notes/xmnpu-int8-lowering.md`、`notes/xmnpu-int8-p1d-skeleton.md`、`notes/xmnpu-exact-conv.md`、`notes/xmnpu-conv-raw.md`、`notes/xmnpu-isa-quant.md`、`notes/xnnl-fullgraph-design.md`、`notes/xmnpu-p2-loopgen-design.md`、`notes/xmnpu-p2-probes.md`。

## 附录 A：本地数值分析记录（2026-12-22，kc-ir）

- 两模型结构统计（§3）来自语义 IR（`lower_int8_graph`），脚本 `design_stats.py`。
- 静态界 `bound_analysis.py`：mobile 全部 OC `Σ|w|*128+|B| < 2^24`（0 超界）；shuffle 8090 个 OC 中 73 个界 >2^24：57 个可静态证明恒饱和（u8 0/255），16 个为 alive 通道但 worst-case 界保守；81 个超界通道分布 node#5/27/50/61/72/83/105/116/127/139/150/161/172（按 layer 索引）。golden 输入实际 `max|acc_s|`（alive，u8→s8 约定）mobile 622,554（node#53 ch22 OC160）、shuffle 463,923（node#150 ch99 OC232）；`max|acc|`（int32 wrap 后含 bias+corr）mobile 262,183、shuffle 270,086 < 2^24。
- `dd_requant_check.py`：用 two_prod(Dekker split 4097)+two_sum 实现 DD requant（`ratio=f32(xs*ws/ys)`，`acc=int32(acc_s+B)`，`f32(acc)`），对两模型全部 QConv 输出：mobile 6,678,112 元素、shuffle 1,950,200 元素，**DD mismatch 0**；同脚本 f32 ideal mismatch 5 / 2。gate：`f64` golden 为 `acc.astype(f64)*ratio.astype(f64)+yzp`（注意两模型 alive |acc|≤2^24，故 `f32(acc)` 精确）。
- 约定说明：本附录的静态界与 `acc_s` 统计用 `q_s = x - 128`（把 u8 视为 s8+128）的等价表示，故 per-tap 界取 `128*Σ|w|`；正文 §4.2 采用 raw u8 输入（`x` 原值、B 吸收 `-x_zp*Σw`），对应界为 `255*L1`，两者数值上换元等价（`acc_raw = acc_s + 128*Σw`）。
- 方案 A 的 DD 仿真只是数值验证；实现内核时须复现 `two_prod/two_sum` 的 f32 运算顺序（括号/无 fma）；如果硬件乘加为融合 fma 需替换 EFT 或关闭融合。

### 附录 A.1 原型 `tools/xmnpu_int8_device.py` 复核（2026-12-22 13:24，kc-ir）

- **独立复跑通过**：`simulate_model(mode="dd", w_mode="replicated")` 对 mobile/shuffle 分别为 52/56 层 qconv、1177/533 exactconv，0/6,678,112 与 0/1,950,200 元素 mismatch，`final_equal_golden=True`，输出与 `models/golden/*_int8.ref.npz` 逐位一致；`max_abs_acc`=345,905（mobile）/2,147,519,706（shuffle，wrap 语义）。
- **打包交叉检查**：两模型×{replicated,broadcast} 每 span 抽 3 个 chunk（156/168 chunk/模式）：`pack_chunk_a/pack_chunk_b` 长度等于计划 `b_buf_bytes`，`EO.unpack_b` 回读等于 `chunk_b_matrix`，`EO.reference_exact` 与 `_exactconv_ref` 逐位一致；A recipes 覆盖由全模型模拟间接验证。唯一 exactconv 内核变体 25/17 个。
- **待修问题（已发 kc-conv2）**：缺常量抛 `KeyError`（`build_plan:805-809` 直接索引，应 `E_INT8_DEVICE_CONST`）；未校验 x dtype==u8 / w dtype==i8（i8 x 会静默错误）与输出 physical_shape 一致性（i8/size 不匹配静默接受）；未显式调用 `EO.validate_spec`；`run_plan` 的 `bias` 参数未使用（bias 已折进 B_i32）；缺 `pack_chunk_b` 物化到计划 buffers 的接口（现模拟从 w 重算 B）；`E_INT8_DEVICE_WZP` 未带 node；全模型节点数过大需 Stage-2 分段/评估。
- **结论**：Stage-1 数值与打包逻辑正确，可继续 Stage-2；上述诊断/校验问题解决后再接 GC/guard。未触设备。

**复核更新（13:52）**：kc-conv2 已修完上述 1–7 项并新增 `tools/test_xmnpu_int8_device.py`（12/12 PASS，~9.5s）。kc-ir 独立复跑：`build_plan` 缺常量/ i8 输入/输出 shape 分别抛 `E_INT8_DEVICE_CONST/_DTYPE/_GEOM`（带 node）；DD 全链路 mobile 52 层/1177 exactconv、0/6,678,112、shuffle 56/533、0/1,950,200，输出与 golden npz 逐位一致；`i32_wrap` 已生效（shuffle max_abs_acc 2,147,519,706）。`run_plan` 已删除 bias 覆盖参数；`materialize_b_buffers` 替代从 w 重算。

### 附录 B：Stage-2 GC/接口约束（13:52 复核，已发 kc-conv2）

1. **exactconv 规格可行**：`ExactConvSpec(in_kind="u8", w_kind="s8", out_kind="f32", phases=1, phase_base=0, bias=False, post_scale=None, w_scale=1.0, weight_mode="replicated")` 合法；`validate_spec` 要求 w_scale 非 None，但 phases<4 的 epilogue **不乘** w_scale/bias/post_scale，输出 raw 整数部分 f32（<2^24 精确）。内核名 `ExactConv_u8_ws8_p1_c{C}_o{OC}_f32Kernel`（broadcast 加 `_bc`）。
2. **custom ELF 必需**：GC 默认 `exactconv.elf` 仅含 6 个 canonical 内核；int8 的 25/17 个变体须新建 ELF（`EO.build_elf_bytes(specs, module_name=...)` 确定性排序，参考 `tools/xmnpu_fsr402_fp8_full.py:31/720-760` 的 `exactconv_fp8.elf` 模式），节点带 `"elf"`，并走 kc-guard provenance/recipe 登记（新哈希）。
3. **GC exactconv 节点契约**：`op="exactconv", in=[a_buf,b_buf], out=..., spec={ExactConvSpec字段}, n_pix=n_pad`；GC 用 `EO.geometry` 建 A/B/out 缓冲并自行生成 `tma_arg_strings`（忽略节点 `name`/`tma`）。
4. **copy2d adapter**：device 模块 recipe 的 `src/dst` 须转 GC 的 `in:[src]/out:dst`；GC 自动把 copy>512 切 512 段 + 别名（`xmnpu_graph_compiler.py:650-725`）；`padbyte` 作为 legacy IR `inputs` 的 `hex:` 输入（GC 给输入 size +4096）。**2026-12-23 22:25 修正**：早先“`src_row=1` 填充语义与 GC 一致（实测通过）”结论错误——TMA p1/p2 张量宽会截断 box，`src_row<copy` 每行只写 `src_row` 字节，不能作为行广播；现已改用等宽 strip 常量+copy2d，GC 对 `src_row/dst_row < seg_max` 直接拒绝（见 `notes/xmnpu-int8-p1d-status.md` §19）。
5. **plan 大小/节点数**：全模型 replicated B 102.9MB→hex ~206MB；copy2d 109,645 / 总节点约 11.2 万；自动分段 `PLAN_SPLIT_SEGMENT_NODES=3000`、`PLAN_SINGLE_INSTANTIATE_MAX_NODES=7081`（`xmnpu_compile.py:54-55`），会切 ~38 段。全模型须先解决 broadcast 最小探针或运行时 weight-pack，再评估分段；分段按层/OC span。Stage-2 先做 v_480（1×1 C32→OC16，单 chunk，B≈200KB）垂直切片。
6. **新原语**：建议新增 `int32_merge`（partial f32 + B_i32，mod 2^32 wrap→s32；TMA 3 描述符→成对/树合并，单 chunk 时 `s32(partial)+B_i32`）与 `dd_requant`（acc_i32×ratio_f32+ y_zp→u8/i8，按 `two_prod/two_sum` 顺序无 FMA）。不要用现有 f32 quant/conv 组合（shuffle dead 通道 |acc|>2^24 会失精）。设备端 DD 不能依赖 f64：`hi=f32(acc); hi_i=s32(hi); lo=f32(acc-hi_i)` 的整数残差路径，需逐指令 numpy 仿真对拍（含 2^24/±2^31/tie/dead 通道）；`756/0c` RNE、`758/0b` s32→f32 可用。

### 附录 C：int8 Exact-First custom ELF / bundle / guard 接口清单（14:16 复核）

1. **Spec 构造**（kc-conv2 的 `ExactChunk` → `ExactConvSpec`）：`ExactConvSpec(in_kind="u8", w_kind="s8", out_kind="f32", C=chunk.c_in, OC=chunk.oc, phases=1, phase_base=0, bias=False, post_scale=None, w_scale=1.0, weight_mode="replicated")`；必须调 `EO.validate_spec(sp)`。`EO.kernel_name` 已包含 in/w/out/p/c/o/bias/scale/bc，**不含 w_scale/post_scale/bias 数值**；`phases=1` 的 epilogue 不执行 w_scale/bias/post_scale，输出 raw 整数 f32。
2. **Spec 去重/排序**：`EO.build_elf_bytes(specs)` 不做去重、不排序；需按 `EO.kernel_name(sp)` 去重（同名 spec 必须完全一致，否则报错），再按 kernel 名字典序排序后调用，保证 ELF 字节确定。示例：单 spec C=32/OC=16 replicated 产出 `ExactConv_u8_ws8_p1_c32_o16_f32Kernel`（37 字符），ELF 5288 B；**canonical `module_name="exactconv_int8_kernel.mida"` 时 sha256 `c5b974ef139c7aefc97668a0ef5dff0461c420dc601639947cb2bed8eaece58d`**（14:49–14:50 复核；14:16 记录的 `108fea23…` 来自 `module_name="xmnpu_int8_exactconv_test.mida"` 的测试构建，**非交付口径，已作废**）。`EO.build_elf_bytes` 默认 `module_name="exactconv_kernel.mida"`（5280 B / `3ebaf64d…`），调用时必须显式传 canonical 名。
3. **ELF 命名与放置**：建议每模型生成一个规格并集 ELF，文件名含内容哈希（如 `exactconv_int8_<sha12>.elf`）或固定名 `exactconv_int8.elf`；节点 `{"op":"exactconv", ..., "elf":"exactconv_int8.elf"}`。GC compile/interpret 均支持节点级 `elf`（`xmnpu_graph_compiler.py:895` 附近；interpret 用 `EO.reference_exact` 不读 ELF）。二进制须随 artifacts/out `elfs/` 交付并记录 sha256。
4. **bundle 缺口（需 kc-guard/lead 决定）**：`xmnpu_kgraph_bundle.materialize_elfs` 动态生成只认识 elem/phase/tile 三类；其他 token 走静态候选搜索（`artifacts/xmnpu/{kernels,quantraw,tile,conv_raw}` 等）。新 int8 ELF 必须：(a) 放进 `artifacts/xmnpu/kernels/`（或 compile out `elfs/` 且调用方确保 bundle 可见），或 (b) 给 bundle 增加 int8-exactconv 动态物化分支。Stage-2 v_480 单 ELF 走 (a) 最简单；Stage-3 全模型建议 (b)。
5. **guard/preflight 缺口**：14:16 实测把上述 custom ELF（/tmp/exactconv_int8_test.elf）交 `xmnpu_guard.py elf --summary` 为 FAIL（strict errors=42、waived=0）——**新 SHA 不在 `BASELINE_ELF_SHA256` 就无 policy waiver**。14:36 kc-guard2 已实现 task-95 的 exactconv_int8 builder provenance（`xmnpu_guard.py` §9.37：从 kernel 名反解 spec→`EO.build_elf_bytes(specs, module_name="exactconv_int8_kernel.mida")` 逐字节重放；仅成功才把 stock unverified ISA/CFG policy findings 降级为 waived，失败报 `ELF_EXACTCONV_PROVENANCE_MISMATCH` 不可豁免）。14:53 实测并集 `artifacts/xmnpu/kernels/exactconv_int8.elf` 为 PASS（strict errors=0、waived=3389）；`int8_kernels.elf` 补 128B 对齐后（15:16，sha `1e69227d…`）尚待 guard2 provenance/登记（strict FAIL errors=22，全为 dd 的 presave+stock policy findings；见附录 C.1 第 2 条）。
6. **新原语 ELF**：`int32_merge`/`dd_requant` 不是 exactconv spec，需各自手写/生成 ELF（可先用现有 `A.build_elf`/KernelDef 或 `alu_loop_v1` 模板），同样面临 bundle 静态候选 + guard SHA/模板注册；在引入 GC 前先在独立模块内以 dict 形式对拍。
7. **plan/节点规模**：1080p 全模型约 185,541 plan 节点（旧/新两版一致），自动 62 段×3000；copy2d 109,645 个；在 GC 接通前需完整分段/guard/bundle 流程与至少一份离线 plan 校验；Stage-2 单层 v_480 不受此影响。

### 附录 C.1：14:56 本地复核结果（kc-conv2 垂直切片）

1. **并集 ELF**（`xmnpu_int8_plan.union_specs()` / `exactconv_int8_elf_bytes()`，C32/OC16 等 37 个 u8×s8→f32 p1 base0 replicated 内核，按 `EO.kernel_name` 升序）：**325,192 B，sha256 `bf2b16917ba24db4814c28afa5ed1d5555d93a7d0195e4429817f1f050b1bac1`**；kc-ir 独立从两模型 IR 重建并集得到相同字节数/SHA，反解重放一致；14:53 guard PASS（errors=0，waived=3389）。kc-conv2 14:52 已落盘 `artifacts/xmnpu/kernels/exactconv_int8.elf`。
2. **新原语 ELF**（`tools/xmnpu_int8_kernels.py`：`Int8MergeS32Kernel` 1024B text（127 words + NOP pad）+ `Int8DdRequantU8Kernel` 2944B text（358 words + NOP pad），module `int8_kernels.mida`）：**5,768 B，sha256 `1e69227d7b402b272fd4f4a1399737826e2b71edcb22f86e8b64ac3718ec3e71`**；15:16 kc-conv2 更新 `artifacts/xmnpu/kernels/int8_kernels.elf`（旧 5,688 B / `f32c45fa…` 因 .k_text 未按 128B 对齐违反 `ELF_TEXT_SIZE_ALIGN`，已作废）；`test_xmnpu_int8_device.py` 12/12 PASS；自测 merge 0/2048、dd oc=8..512 各 0/4096、v480 dd 0/200704；kc-ir 独立压测 DD 随机 12,000,000 组与精确 .5 tie 530 组均 0 mismatch。guard strict 现剩 **22 errors 全在 dd**：`ISA_CTRL_UNVERIFIED d4c/06 @0x1e8 x4` + `ISA_SYNC_UNVERIFIED @0xd0 x18 (d60 b4=2 b5l=1)`，根因是 `TI._presave_words([6])` 7 words 前置把 stock 模板地址顺移；与 task-87 tma_loop 的 10 sync+2 ctrl 同源，待 kc-guard2 在 provenance/模板契约中覆盖（或要求换入口序列）；merge 已 0 error。bundle 静态候选也需纳入（见附录 C 第 4/6 条）。
3. **v480 垂直切片**（`xmnpu_int8_plan.build_v480_slice()`，`v_480_quantized`，x_in 401408 B / w_b 200704 B / bias_p 802816 B / r32_p 802816 B → y_u8 200704 B）：kc-ir 独立复跑一致——plan `n0 exactconv_int8.elf[ExactConv_u8_ws8_p1_c32_o16_f32Kernel]` → `n1 Int8MergeS32Kernel` → `n2 Int8DdRequantU8Kernel`，plan 1137 B sha256 `051755d3ccefd38a44619c3011c183afa7b4842ae66bf205713cb64ebd91df60`；`merge_mismatch=0`、`dd_gold_mismatch=0`、`dd_exact64_mismatch=0`（各 /200704）；输出 sha256 `76572381cd9442704d6ef24cfe772186c5a4f2404a89908230ea93093eb786a6` 与 golden 一致；ELFs 见上。**本项仅本地数值闭环，尚未真机**（待 kc-guard2 登记 int8_kernels.elf + lead 放行 + 持锁最小单次）。
   - 15:33 kc-ir 复核：`xmnpu_kgraph_bundle.materialize_elfs` 对本 plan 从 `artifacts/xmnpu/kernels/` 正确解析两 ELF（exactconv `bf2b1691…` / int8 `1e69227d…`，missing=[] errors=[]，无歧义）；`xmnpu_preflight.py --allow-waiver --elf-root <slice>` 对 plan 的结构/参数/TMA/缓冲检查全部通过（exactconv waived 3389），**唯一失败项** = `int8_kernels.elf` 的 dd 22 policy ERROR（preflight 汇总 4 条 unwaived 项，含 plan 内重复计数；无其他 plan error）。因此 guard2 覆盖 provenance 后 preflight 应直接 PASS。
   - 15:45–15:52 kc-ir 复测（guard2 落盘 §9.39 provenance 后）：v480 `preflight --allow-waiver --elf-root /tmp/kc_ir_v480 plan.xkg` **PASS**（errors=0，waived=3411=3389+22；`guard elf artifacts/xmnpu/kernels/int8_kernels.elf` PASS errors=0 waived=22）；篡改 1 bit 的 `/tmp/kc_ir_prov/int8_kernels.elf` → FAIL errors=23 waived=0（不可豁免生效）。guard2 同步 tma_loop v2a 新 sha/P3 后：`test_xmnpu_guard.py` 157/157 PASS、`test_xmnpu_preflight.py` 47/47 PASS（15:52）。
   - **15:59 真机单次 PASS**（lead 批准，`tools/test_xmnpu_int8_slice.py --device`，`notes/xmnpu-int8-lowering.md §7.3`）：runner rc=0/StreamSync=0、单次无重试无超时；3 节点 `n0_exactconv`→`n1_merge`→`n2_dd` 全部 `mida* -> 0`；输出 200,704 B 与 golden 逐位一致（ndiff=0，sha256 `76572381…`）；健康检查 root uid=0、boot_id 不变（无重启/无 root 丢失）；证据 `/tmp/kc_conv2_int8/v480_device_evidence_20261222_155920/`。ExactConv_u8_ws8_p1_c32_o16_f32Kernel → Int8MergeS32Kernel → Int8DdRequantU8Kernel 链（int32_merge + DD requant）真机逐位验证通过。
4. **已知近似**：DD 在近半 tie 且 |acc| 大、r 小的极端合成样本（如 acc=500、r=0.001f）存在 f32 delta+lo 丢修正（kc-conv2 报 5/2000 合成样本偏差；两模型 8.6M 元素、v480 200704 均 0 mismatch）。当前作为已知边界记录，暂不加校正 flag。
