# P1 GatherElements 常量索引 host MVP（2026-12-25）

> 仅主机/离线（无设备/adb/su/NPU）。不改 guard/preflight/阈值/默认行为；不新增 ELF/plan/设备/runtime lowering；不触主仓/其他 worktree/文档同步文件。

## 范围（MVP，保守）

- ONNX 算子：`GatherElements`（opset 13–17，按 ONNX 1.24/ReferenceEvaluator 语义对齐）。
- 仅支持 **常量索引**：`indices` 必须是 initializer / folded const，且 dtype 为 `int64`（ONNX 语义；动态/非 int64 拒绝）。
- 全静态 shape：`data`/`indices` rank >= 1 且 **rank 相同**；`axis` 默认 0，支持负轴归一化。
- 输出：`shape == indices.shape`，`dtype == data.dtype`。
- 轴语义：沿 `axis` 用 `indices[coord]` 选取 `data` 元素；非轴维坐标与 indices 一致。
- 形状约束（按规范/ReferenceEvaluator 校验）：对所有 `d != axis`，要求 `indices.shape[d] <= data.shape[d]`（axis 维可大于/小于/等于 data 对应维）。
- 索引归一化：负索引按 `data.shape[axis]` 归一化；越界报 `E_INDEX_OOB`（含坐标/轴/原值/归一化值/维度），禁止静默/原生 IndexError 泄漏。
- 不支持/非法：动态 indices -> `E_GATHER_DYNAMIC_INDEX`；非 int64 indices -> `E_DTYPE`；rank 不同/非轴维超界 -> `E_SHAPE_MISMATCH`；axis 越界 -> `E_ATTR_VALUE`；其它非法输入结构化报错。

## 实现

- `tools/xmnpu_onnx_importer.py`
  - 新增 `_op_GatherElements`（常量索引校验、轴/形状/负索引归一化/OOB 校验；无 fold）。
  - 从 `_UNSUPPORTED_HINTS` 移除 `GatherElements`（陈旧 hint）。
- `tools/xmnpu_ir.py`
  - `IR_OPS`/`EXTRA_OPS`/`OP_CATEGORY` 注册 `GatherElements`（index，非 lowerable）；registry 77 -> 78。
  - `Graph.interpret` 增加 `GatherElements` host 参考语义（与 importer 约束一致：同 rank、axis 归一化、非轴维检查、负索引归一化、OOB `E_INDEX_OOB`）。
- `tools/xmnpu_lowering.py`
  - `GatherElements` 显式 fail-closed `E_LOWERING`（"host IR/importer MVP exists but no device/kernel/runtime gather-elements ABI is wired"），不进入 plan/device lowering。

## 测试（host-only）

- 新增 `tools/test_xmnpu_onnx_gather_elements.py`（15/15 PASS）
  - 正例：rank2 axis=1 f32；rank2 axis=0 负索引；rank3 axis=-1 f16；rank3 axis=1 i32+u8；非轴维 indices 小于 data（合法）；axis 维 indices 大于 data（合法）。正例对拍独立 numpy 参考；onnx 可用时同时对拍 `onnx.reference.ReferenceEvaluator`。
  - 负例：动态 indices (`E_GATHER_DYNAMIC_INDEX`)；非 int64 indices (`E_DTYPE`)；rank 不一致 (`E_SHAPE_MISMATCH`)；axis 越界 (`E_ATTR_VALUE`)；非轴维越界 (`E_SHAPE_MISMATCH`)；OOB 正索引/负索引归一化后越界 (`E_INDEX_OOB`)；lowering fail-closed (`E_LOWERING`)。
- 回归（同 worktree，`TMPDIR=/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/.tmp_gatherelements`）：
  - `tools/test_xmnpu_ir.py`：36/36 PASS（含 registry 78 + GatherElements 注册断言）。
  - `tools/test_xmnpu_onnx_scatter.py`：12/12 PASS。
  - `tools/test_xmnpu_onnx_gather.py`：12/12 PASS。
  - `tools/test_xmnpu_lowering.py`：311/311 PASS（`SUMMARY 311 passed, 0 failed`）。
- `python -m py_compile`：改动 py 文件 PASS。

## 限制 / 未做

- 仅 host importer + IR interpret MVP；**无** plan/lowering/device/kernel/runtime/ABI 支持（lowering fail-closed）。
- 不支持动态/runtime indices、非 int64 indices、非静态 shape、rank 不匹配/非法 axis/非法 shape（均结构化诊断）。
- 未跑全量重型套件/QA/真机（按指令）；未改 guard/preflight/阈值/默认行为；未新增 ELF。
- 未触设备/adb/su/NPU；未 push；未改主仓/其他 worktree/文档同步文件。
