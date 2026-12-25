# XMNPU P1 LayerNorm Host Lowering（channel-axis ReduceMean + 非恒定广播）

> 2026-12-25（Round57 后 follow-up，ice/ln-lowering，rebase on main `b955a43`）。
> 目标：补齐标准 LayerNormalization（axis=-1 / channel 轴）端到端 host lowering 所需的通用 IR primitive，
> 使 importer 分解后的子图可在 host lowering/interpret 路径跑通；不加 LayerNorm 专用 hack，不改 importer/guard/设备/ELF。

## Timeline / 范围
- Timeline: `tree=tree-0660ddd2eb4d0074; tasks=p1-layernorm-lowering`
- Worktree: `/tmp/free_eval/ice_ln_lower`（`ice/ln-lowering`）
- Baseline: `b955a43`（含 Round57 真正 `LayerNormalization` importer+fold）
- 仅主机/离线（`--local-only`/interpret/compile）；**不触设备/adb/su/NPU；不 push；不新建 ELF；不改 guard/阈值/默认行为/设备路径；不改 `tools/xmnpu_onnx_importer.py`**。

## 实现（`tools/xmnpu_lowering.py`）

### 1) Channel-axis ReduceMean/Sum/Max/Min/Prod（通用，复用 `xmnpu_ops.reduce`）
- rank-4 `[N,C,H,W]` axis=1/-3，keepdims=1：`outer=N*H*W, D=C, inner=1`；当 `C!=Cp` 先 compact NHWC 物理行到 `[outer,D]`（避免 pad 通道污染）再 reduce，结果 repack+zero-fill 到 `[N,H,W,align(1)]`。
- rank-3 `[N,L,C]` axis=2/-1：keepdims=1 -> `[N,L,align(1)]`；keepdims=0 -> rank-2 `[N,L]`（`Cp=align(L)`，NLC/NC 物理序一致）。
- rank-2 `[N,C]` axis=1/-1，keepdims=1 -> `[N,align(1)]`。
- 明确 `E_LOWERING`（不伪造）：rank-2 keepdims=0（无 rank-1 carrier/io_layout）；rank-4 keepdims=0（无 `[N,H,W]` carrier）；`ReduceProd` 且 `C!=Cp`（padding 零污染乘积）；保持既有 inner/MAX_DIM 约束。
- docstring/错误信息已与实际支持范围一致（去掉“channel-axis rejected clearly”的自相矛盾）。

### 2) 非恒定 elementwise 广播（copy2d materialize，无 stride-0 TMA）
- rank-2：`[1,C]`、`[N,1]`、`[1,1]` -> `[N,C]`。
- rank-3：`[1,1,C]`、`[1,L,C]`、`[N,1,C]`、`[N,L,1]` -> `[N,L,C]`。
- rank-4：`[1,C,1,1]`、`[N,C,1,1]`、`[1,1,1,1]` -> `[N,C,H,W]`。
- 其它模式显式 `E_LOWERING`（带 shape 明细），不静默错算。移除了早期死代码分支（scalar `all(d==1)` 先 raise 导致 rank-4 scalar 不可达）并补齐 scalar 测试。

### 3) Div / Pow / Sqrt（LN 分解所需通用 primitive，IR-only，fail-closed）
- `Div`：**保留**常量分母 fast path（f32 reciprocal，包括 const/const、const broadcast；不路由到 positive-only 通路；不吞错）。非恒定分母**仅在可证明 >0 时**允许，使用 `a * rsqrt(clamp(b,1e-6,65504))^2`（f32）；否则 `E_LOWERING`。这覆盖 LN `x / sqrt(var+eps)`（Sqrt 输入可证明为正）。动态非正分母不再静默错算（旧行为为 `E_LOWERING`）。
- `Sqrt`：**仅在输入可证明 >0 时** lowering（如 `ReduceMean(square(x)) + positive_const eps`）。对负输入/未知符号输入 fail-closed `E_LOWERING`（ONNX 负数 sqrt 为 NaN，本路径无 NaN lane；不再静默 clamp 成 sqrt(eps)）。clamp `[1e-6,65504]` 仅作已证明正值的数值 guard（f16 rounding/underflow），非语义负数支持。
- `Pow`：仅常量指数 `0/1/2`（`1/x/x*x`）。
- 正值证明（保守、无误判正向）：常量>0；`Sqrt`（仅当其输入已证明>0）；`Exp`；`Add(nonneg+positive)`；`Mul`（正*正 或 非零平方）；`Pow`(^2 非零、^0、^1 保持）；ReduceMean/Sum/Max 在输入可证明正时；Identity/Cast/Reshape/Unsqueeze/Squeeze 透传。无法证明则返回 false（fail-closed）。

## 真正 ONNX LayerNormalization 端到端（importer -> lowering -> interpret vs ReferenceEvaluator）
`test_xmnpu_lowering.py` 新增（真实 `LayerNormalization` 节点，经 importer 分解后 lowering+interpret；ReferenceEvaluator 对照；`fold_constants=True`，scale/bias 为 initializer）：
- `ln_onnx_r2_axis_neg1_bias` ([2,5], axis=-1, eps=1e-5, bias): **max_abs=0.000973**
- `ln_onnx_r2_axis_neg1_nobias` ([2,5], axis=-1, eps=1e-5, no bias): **max_abs=0.000940**
- `ln_onnx_r2_axis1_bias` ([2,5], axis=1, eps=1e-5, bias): **max_abs=0.002442**
- `ln_onnx_r3_axis_neg1_bias` ([2,3,4], axis=-1, eps=1e-5, bias): **max_abs=0.000995**
- `ln_onnx_r3_axis_neg1_nobias` ([2,3,4], axis=-1, eps=1e-5, no bias): **max_abs=0.001182**

（均 f16 输入/scale/bias，shape 完全一致；误差为 f16 lowering/interpret 累积，远低于错轴/错广播的 O(0.1+) 量级。）

## 其他新增回归（本轮）
- `reducemean_c_rank2_keep1/keep0`、`_r3_keep1/keep0`、`_r4_keep1`、`reducemean_c_rank2_keep0_rejected`
- `broadcast_r2_1c_add`、`broadcast_r2_n1_mul`、`broadcast_r4_c_sub`、`broadcast_r4_scalar_1111_add`、`broadcast_r2_scalar_11_mul`
- `div_dynamic_nonpositive_rejected`、`sqrt_unknown_sign_rejected`（fail-closed）
- `layernorm_like_r2_accuracy` / `_r3_accuracy`（手工分解图）仍通过

## 测试证据
```bash
cd /tmp/free_eval/ice_ln_lower
mkdir -p /tmp/free_eval/lead_ln_lower
tools/mlvenv/bin/python -m py_compile tools/xmnpu_lowering.py tools/test_xmnpu_lowering.py
tools/mlvenv/bin/python -u tools/test_xmnpu_lowering.py 2>&1 | tee /tmp/free_eval/lead_ln_lower/test_xmnpu_lowering4.log
tools/mlvenv/bin/python -u tools/test_xmnpu_ir.py 2>&1 | tee /tmp/free_eval/lead_ln_lower/test_xmnpu_ir.log
```
- `py_compile`：PASS
- `tools/test_xmnpu_lowering.py`：**SUMMARY 311 passed, 0 failed**（含原 291 baseline + 新增 LN/broadcast/fail-closed 用例）
- `tools/test_xmnpu_ir.py`：**36/36 passed**（含 `test_import_layernormalization_decomposition_and_fold`）

## 限制 / 未做
- 未改 `xmnpu_onnx_importer.py`（已由 Round57/main 提供 LayerNorm importer）；本轮只补 lowering/测试/笔记。
- rank-2 channel-axis ReduceMean keepdims=0 不支持（无 rank-1 carrier）；rank-4 keepdims=0 不支持（无 `[N,H,W]` carrier）。
- `ReduceProd` channel-axis 在 `C!=Cp` 时拒绝（padding 零会污染乘积）。
- `Div` 非恒定分母只接受“可证明 >0”；无法证明的动态分母（含可能为负/零）fail-closed `E_LOWERING`（不静默错算）。
- `Sqrt` 仅接受“可证明 >0”输入；负数/未知符号 fail-closed（不产 NaN、不静默 clamp）。
- `Pow` 仅常量指数 `0/1/2`；非恒定广播仅覆盖列出的 rank2/3/4 模式。
- 仅 host/interpret/compile 验证；**未做真机/NPU**；未引入新 ELF/未改 guard。Round57 集成后由 lead 做真机/端到端联测。
