> **更正（2026-12-17 00:38）：** `NPU_OUT_BASE=16684928` 为错误偏移（K1 读取基址应为 **16687104**，差 2176B=136px）；本文中的旧 golden `e3a34a50…` 与 `1a10067d…` 分别是错位输出，新 golden 为 `ed6a2ac6…` 与 `81cca8ab…`。详见 `notes/o3-npu-k1-offset-fix.md`。

# xnnl 整网 NPU 化方案笔记（工作中）

日期：2026-12-16
目标：FSR 4.1.2 Lite 的 27 个 op 全部在 O3 NPU 上执行（用户要求「编译成在 npu 跑全图」），输出与 `tools/npu/lite_ref.py` 逐字节一致（540×960 golden md5 `98eb12b1c07c7a5e3be17553a3882127`）。

## 1. Lite 整网结构（27 ops）

- 15 个 int8 conv（已确认可逐位一致，含 cache-clean 修复）：
  - 4 个 3×3 pad1：`l1_c3` 16→16 sh7、`l2_c3` 16→16 sh8、`l3_c3` 16→16 sh8
  - 2 个 2×2 s2：`l1_d_lo`/`l1_d_hi` 16→16 sh6/sh7
  - 9 个 1×1：`l1_e` 16→32 sh9、`l1_f` 32→16 sh6、`l2_e` 32→64 sh8、`l2_f_lo`/`hi` 64→16 sh6/7、`l3_e` 32→64 sh7、`l3_f_lo`/`hi` 64→16 sh6、`l3_up_lo`/`hi` 16→64 sh8（注：共 9 个 1×1 中 up 2 个）
- 3 个 int8 RELU：t2（32ch）、t9（64ch）、t16（64ch）
- 6 个 int8 ADD_SHIFT：`add_q(a,ea,b,eb,eo)` = round((a·2^ea + b·2^eb) / 2^eo)（RNE + clamp[-128,127]）
  - r=add(f1,1,x0,0,1)、e0_lo=add(f2_lo,1,d0_lo,0,1)、e0_hi=add(f2_hi,1,d0_hi,0,1)
  - z3_lo=add(f3_lo,1,e0_lo,1,1)、z3_hi=add(f3_hi,0,e0_hi,1,0)、up_sum=add(up_lo,1,up_hi,1,1)
- 2 个 int8 CONCAT（通道轴）：c2=[h2(16), d0_hi(16)]→32；c3=[h3(16), e0_hi(16)]→32
- 1 个 D2S_ADD：out=add(d2s(up_sum 64ch), r, 1,1,1)（DCR 布局，H/2×W/2×64 → H×W×16）

## 2. 整网 NPU 映射候选（待验证）

| op | 候选 NPU 实现 | 状态 |
|---|---|---|
| conv | `xnnlConvCreateGraph` + reorder（已验证逐位一致，含 cache-clean） | 已验证（非确定性修复） |
| RELU int8 | `xnnlQuantizeCreateGraph`：int8→uint8，in_zp=0,out_zp=0,scale=1 ⇒ clamp(x,0,255)，int8 负值字节变 0、正值位模式不变；或 `xnnlActivationCreateGraph` int8 若支持 | 待证明 |
| ADD_SHIFT | concat(a,b) 得 32ch → 1×1 conv 16→16（64→16 等）weight=[ea·I | eb·I]，xScale=1/2^eo，cScale=1，bias=0 ⇒ round((a·ea+b·eb)/2^eo)，逐位等价 | 待 concat 成立后验证 |
| CONCAT | 5D Transpose：连续内存 [2,H,W,16] permute (1,2,0,3) → [H,W,2,16] 视作 [H,W,32]（`Transpose1Byte` int8 9 参，rank 支持待确认） | 待证明 |
| D2S | 5D Transpose：`[H/2,W/2,2,2,16] → [H/2,2,W/2,2,16]`（按 lite_ref `depth_to_space2` 的 DCR 顺序确认） | 待证明 |
| D2S_ADD | d2s(up_sum) 与 r 走 ADD_SHIFT 路径（concat + 1×1 conv） | 依赖 CONCAT/D2S |

如果上述都成立：整网可由 15 conv + 3 quant(relu) + 6 conv(1×1 add) + 2 conv(1×1 add for d2s_add) + 3 transpose(2 concat + 1 d2s) 组成单个 mida graph。

## 3. 关键事实（本轮实测）

- 非确定性根因：dmabuf 分配留下脏 CPU cache 全零行；NPU 写完后 `midaMemoryCacheStart` 把脏零行刷回 DDR。修复：每次 `midaMemoryAlloc` 后立刻做一次 `midaMemoryCacheStart+End`。已加到 `tools/npu/src/xnnl_rt.cpp`、`tools/npu/src/fsr412_lite_npu_opt.cpp`、`tools/npu/src/fsr412_lite_frameloop.cpp`、`tools/npu/src/fsr412_lite_npu.cpp`、`tools/npu/src/fsr412_lite_pipeline.cpp`、`tools/npu/src/xnnl_ops_probe2.cpp`（`conv_probe` 的 222B 结构未改）。
- 修复后：单 conv 540×960 CU1/P0 与默认均 6/6 稳定（md5 `63ef170f34504e90c5a79ff240309c0c`）；xnnl_rt 全图 3 次 `98eb12b1c07c7a5e3be17553a3882127`；opt clean 6/6 golden；frameloop 10 帧输出 `x0 397f512f…`、`out e3a34a50…` 稳定。
- 540×960 1080p 帧时间（CU1/P0，含 3 次运行均值）：xnnl_rt 46.6ms（copy 0.1/glue 0.7/launch 9.2/init 33.2）；opt clean avg 81ms（init 37.6/launch 9.2/glue 5.2）。
- kernel 清单：int8 专用 add/relu/concat 图 op 不存在（Concat 仅 Float；Activation unary 仅 Float/Half；kernel 侧有 DequantAdd/DequantQuant_f16_s8/TransposeQuantAddKernel{Int8,Uint8}/Transpose1Byte/CRRUint8/DPPKernelHalf 等）。
- conv epilogue：act1Type/act2Type/ew 对 int8 conv 输出无影响（SDP 大小不变 192）；out HALF 可正常工作（int8→half 反量化）；xScaleMode=2 per-chn、xBias 在实数域加（`real=acc·xs+xb`，再乘 cScale 量化）。
- Matmul 路线由 matmul-add 验证中（`xnnlMatmulCreateGraph` 15 参）；kernel-node 路线由 kn-add 验证中（DemoAddKernel 6 参 / DequantAdd 7 参 / DequantQuant_f16_s8 8 参）；graph 路线由 ops-graph 验证中。
