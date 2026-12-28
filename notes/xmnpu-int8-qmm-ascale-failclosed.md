# Q59：int8 QLinearMatMul 编译路由 per-row a_scale/a_zp fail-closed

日期 2026-12-29 · 分支 `qwen/int8-qmm-ascale-guard`（基线 main `f0ad84a`）· 主机离线、不触设备、不 push。

## 问题（Q58 审计 P1）
- importer 接受 per-row `a_scale`/`a_zp`（同形，`tools/xmnpu_onnx_importer.py:3102-3124`），语义路由 numpy 广播正确（`tools/xmnpu_onnx_int8.py:697-716`）。
- 编译路由却只取标量：`tools/xmnpu_int8_device.py:891` `xs = a_scale.reshape(-1)[0]`；`_build_qmm`（`tools/xmnpu_int8_ops.py:261`）未校验 a_scale 形状 → per-row 时编译静默成功但结果错（各行误用第 0 行 scale），违反“禁止静默降级”。
- 复现（最小图 M=2,K=3,N=4，u8×i8，a_scale=[0.05,0.20]、a_zp=[1,2]）：修复前 per-row 静默成功，行 1 行因子语义值 0.08 被编译成 0.02（偏 4×）；修复后同图在 plan 生成前 raise。
- 当前 prepared 两个 int8 模型（mobilenetv2_int8 / shufflenetv2_int8）均标量 a_scale，不受影响。

## 修复（最小 hunk，fail-closed）
- 位置：`tools/xmnpu_int8_ops.py:335-352`（`_build_qmm` 内，const 存在性检查后、plan 生成前）。
- 判定：`a_scale`/`a_zp` 必须标量——`np.asarray(...).size == 1`（含 shape `[]`/`[1]`/`[1,1]`，与 device `reshape(-1)[0]` 语义一致）；size>1（per-row）即抛结构化错误。
- 错误码：沿用 `E_INT8_OP_UNSUPPORTED`（同 `_scalar_const` `tools/xmnpu_int8_ops.py:168-175` 与 rank-3 先例 `:277-281`）；消息明确 compile route 仅支持标量（per-tensor）a_scale/a_zp、importer/语义路由行为未改；hint 指向 `interpret_ir` 精确参考。
- 未改：importer 接受行为、语义路由、权重 per-channel `b_scale`（size==N）与标量 `y_scale` 支持均保留。
- device 侧无需补校验（保持最小 hunk）：per-row a_scale 只能经 QLinearMatMul→`_build_qmm` 进入编译路由——importer 对 QLinearConv x_scale/y_scale 强制标量（`tools/xmnpu_onnx_importer.py:2942/:2969`）、QLinearMatMul y_scale 强制标量/1 元素（`:3076`）、a_scale 与 a_zp 必须同形（`:3104`，E_SHAPE_INFER），单点已覆盖。

## 测试（`tools/mlvenv/bin/python`；worktree 经符号链接接入主仓 models/artifacts，均 gitignored）
- `tools/test_xmnpu_int8_qmm.py`：9/9 通过（原 5 项 + 新 4 项：标量 `[]`/`[1]` 放行、per-row a_scale raise、per-row a_zp raise、importer a_scale/a_zp 形状不符仍拒绝 E_SHAPE_INFER）。
- `tools/test_xmnpu_int8_graph_compile.py`：16/16 通过（真实模型 compile→plan→interpret 逐位 0 mismatch）。
- `tools/test_xmnpu_onnx_int8.py`：3/3 通过（mobile/shuffle bitwise，0 mismatch）。
- `tools/test_xmnpu_int8_qdq.py`：6/6 通过。
- `python -m py_compile` 两个变更文件通过。无设备测试。

## 限制与后续
- per-row a_scale/a_zp 的编译路径仍未实现——现在是清晰诊断而非静默错误；如需支持，应在 qconv plan 实现 per-row scale 或将 per-row 激活量化预折叠，勿恢复 `[0]` 近似。
- 语义路由（`interpret_ir`）仍是精确参考；importer 接受行为不变（Q58 已确认语义正确）。
- 审计详情见 `notes/xmnpu-p2-qlinearmatmul-int8-audit.md`（Q58，分支 `qwen/p2-qlinearmatmul-audit` @`658aa4e`）；本笔记不修改该文件。