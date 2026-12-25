# P1 GatherND 常量索引 host MVP（2026-12-25）

> 仅主机/离线（无设备/adb/su/NPU）。不改 guard/preflight/阈值/默认行为；不新增 ELF/plan/设备/runtime lowering；不动主仓/其他 worktree/文档同步文件。

## ONNX 规范核实（ReferenceEvaluator / onnx 1.24, opset 13）

已用 onnx.reference.ReferenceEvaluator（onnx 1.24.0）核实：
- `indices` dtype：int64（spec 要求）；ReferenceEvaluator 对 int32 indices 也可运行但本 MVP 按 spec **严格要求 int64**（与 ScatterND/GatherElements MVP 一致）。
- `batch_dims`：默认 0；`batch_dims=1` 在参考实现中可运行（本 MVP **仅支持 batch_dims=0**，显式拒绝非 0）。
- 形状：`K = indices.shape[-1]`；输出 `indices.shape[:-1] + data.shape[batch_dims + K:]`（batch_dims=0 时为 `indices.shape[:-1] + data.shape[K:]`）。
- `K` 允许范围 `[0, rank(data)]`（K==0 合法，输出为按 indices 前缀复制整个 data 切片；K>rank(data) 报错）。
- 负索引：允许，按对应 data 轴维归一化（ReferenceEvaluator 验证）。
- 越界：报错（ReferenceEvaluator IndexError）；本实现报结构化 `E_INDEX_OOB`。
- indices rank>=1；data rank>=1；输出 dtype 与 data 相同。

## 范围（MVP，保守）

- ONNX 算子：`GatherND`（opset 13–17）。
- 仅支持 **常量索引**：`indices` 必须是 initializer / folded const，且 dtype 为 `int64`；全静态 shape。
- `batch_dims == 0` only（非 0 -> `E_ATTR_VALUE`）。
- `data.rank >= 1`，`indices.rank >= 1`，`K=indices.shape[-1]` in `[0, rank(data)]`（否则 `E_SHAPE_INFER`/`E_SHAPE_MISMATCH`）。
- 输出 shape=`indices.shape[:-1] + data.shape[K:]`，dtype=data.dtype。
- 负索引归一化；越界 `E_INDEX_OOB`（含 row/axis/原值/归一化值/维度），禁止原生 IndexError/静默。
- 不支持/非法：动态 indices -> `E_GATHER_DYNAMIC_INDEX`；非 int64 -> `E_DTYPE`；batch_dims!=0 -> `E_ATTR_VALUE`；K/rank/shape 非法 -> `E_SHAPE_MISMATCH`/`E_SHAPE_INFER`。

## 实现

- `tools/xmnpu_onnx_importer.py`
  - 新增 `_op_GatherND`（常量 int64 indices、batch_dims=0、K/shape 校验、负索引归一化/OOB 校验；无 fold）。
  - 从 `_UNSUPPORTED_HINTS` 移除 `GatherND`。
- `tools/xmnpu_ir.py`
  - `IR_OPS`/`EXTRA_OPS`/`OP_CATEGORY` 注册 `GatherND`（index，非 lowerable）；registry 77 -> 78（本分支基于 a61a8d0 自洽；Round63 落主仓后主线 registry 为 78+GatherElements，集成时需将计数调和为 79）。
  - `Graph.interpret` 增加 `GatherND` host 参考语义（batch_dims=0、K 校验、负索引归一化、OOB `E_INDEX_OOB`、K==0 支持）。
- `tools/xmnpu_lowering.py`
  - `GatherND` 显式 fail-closed `E_LOWERING`（host IR/importer MVP only；no device/kernel/runtime gathernd ABI wired）。

## 测试（host-only）

- 新增 `tools/test_xmnpu_onnx_gather_nd.py`：**15/15 PASS**
  - 正例：rank2 K=2 基本；rank2 K=1 切片；K==rank(data) 点取；batch indices (rank3 indices)；负索引；K==0；indices rank1 标量点取（K=2）；f16/i32/u8。正例对拍独立 numpy 参考；onnx 可用时同时对拍 `onnx.reference.ReferenceEvaluator`。
  - 负例：动态 indices (`E_GATHER_DYNAMIC_INDEX`)；非 int64 (`E_DTYPE`)；K>rank (`E_SHAPE_MISMATCH`)；OOB 正/负归一化后 (`E_INDEX_OOB`)；batch_dims!=0 (`E_ATTR_VALUE`)；lowering fail-closed (`E_LOWERING`)。
- 回归（`TMPDIR=/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/.tmp_gathernd`）：
  - `tools/test_xmnpu_ir.py`：36/36 PASS（含 registry 78 + GatherND 断言，本分支基线）。
  - `tools/test_xmnpu_onnx_gather.py`：12/12 PASS。
  - `tools/test_xmnpu_onnx_scatter.py`：12/12 PASS。
  - `tools/test_xmnpu_lowering.py`：311/311 PASS（`SUMMARY 311 passed, 0 failed`）。
- `python -m py_compile`：改动 py 文件 PASS。

## 限制 / 未做

- 仅 host importer + IR interpret MVP；**无** plan/lowering/device/kernel/runtime/ABI 支持（lowering fail-closed）。
- 仅支持 batch_dims=0、const int64 indices、全静态 shape、K in [0,rank(data)]；不支持 batch_dims>0、动态 indices、非 int64、非静态/非法形状（结构化诊断）。
- `test_xmnpu_onnx_gather_elements.py`（15/15）在本分支基线（a61a8d0）上不存在（该文件属 Round63/GatherElements 分支），故本分支未能运行；本分支未触碰 GatherElements 相关代码路径，且 gather/scatter/lowering/IR 回归均通过。
- 未跑全量 QA/重型套件/真机；未改 guard/preflight/阈值/默认行为；未新增 ELF。
- 未触设备/adb/su/NPU；未 push；未动主仓/其他 worktree/文档同步文件。
