# P1 ArgMax/ArgMin 主机 MVP（2026-12-25）

> 仅主机/离线（无设备/adb/su/NPU）。不改 guard/preflight/阈值/默认行为；不新增 ELF/plan/设备/kernel/runtime；不动主仓/其他 worktree/文档同步文件。

## ONNX 规范核实（onnx.defs + ReferenceEvaluator，onnx 1.24.0，opset 13）

- 算子：`ArgMax` / `ArgMin`（opset 13 schema）。
- 属性（默认值）：`axis=0`、`keepdims=1`、`select_last_index=0`（均 INT，可选）。
- 语义核实（ReferenceEvaluator）：
  - 默认 axis=0, keepdims=1：输出 shape 在 axis 维为 1，dtype int64。
  - `keepdims=0`：去掉 axis 维。
  - 负轴归一化：`axis=-1` 等价最后一维。
  - tie：`select_last_index=0` 取首个；`select_last_index=1` 取最后一个（示例 `[1,3,3,2]` -> 1 / 2）。
  - 输出 dtype：int64（各输入 dtype 样本 f16/i32/u8/i64/bool/f64 均返回 int64）。
  - rank0：spec 轴范围 `[-r, r-1]`，r=0 时为空（axis=0 非法）；ReferenceEvaluator 对 rank0 宽松返回 0，但本 MVP 按 spec **拒绝 rank0**（`E_SHAPE_INFER`）。
  - 非法 axis（越界）报错；本 MVP 显式报 `E_ATTR_VALUE`。
  - `select_last_index`/`keepdims` 非 0/1：ReferenceEvaluator 行为不严格；本 MVP **严格仅接受 0/1**（`E_ATTR_VALUE`），避免静默语义。

## 范围（MVP，保守）

- 仅 `ArgMax` / `ArgMin`（opset 13–17 导入）。
- 输入 data：全静态 shape；支持 graph input / 常量 initializer（importer/interpret 均可）。
- 属性：`axis` 默认 0（负轴归一化）；`keepdims` 默认 1（仅 0/1）；`select_last_index` 默认 0（仅 0/1）。
- 输出：dtype=`i64`；shape 按 keepdims 规则（keepdims=1 时 axis 维=1；keepdims=0 时去掉 axis 维）。
- dtype：接受 IR 支持的 dtype（`xmnpu_ir.DTYPES`，含 f32/f16/f64/i64/i32/i16/i8/u64/u32/u16/u8/bool/fp8 等）；不支持 dtype 报 `E_DTYPE`（不静默）。
- 不做 plan/lowering/device；host importer + IR interpret（含简单常量折叠）提供参考语义。

## 诊断（结构化，无静默/裸异常）

- rank0/scalar 输入：`E_SHAPE_INFER`。
- axis 越界（含负轴归一化后）：`E_ATTR_VALUE`。
- `keepdims` 非 0/1：`E_ATTR_VALUE`。
- `select_last_index` 非 0/1：`E_ATTR_VALUE`。
- 不支持 dtype：`E_DTYPE`。
- lowering：显式 fail-closed `E_LOWERING`（ArgMax/ArgMin host MVP only，无 device/kernel/runtime argreduce ABI）。

## 实现

- `tools/xmnpu_ir.py`：注册 `ArgMax`/`ArgMin`（`EXTRA_OPS`/`OP_CATEGORY=reduction`，非 lowerable）；`Graph.interpret` 增加 ArgMax/ArgMin host 参考语义（axis/keepdims/select_last_index 校验；select_last_index=1 通过 flip 取 last tie）。
- `tools/xmnpu_onnx_importer.py`：移除 `_UNSUPPORTED_HINTS` 中 ArgMax/ArgMin；新增 `_argreduce_ctx/_op_ArgMax/_op_ArgMin`（shape/dtype 推断、属性校验、i64 输出、常量折叠）。
- `tools/xmnpu_lowering.py`：ArgMax/ArgMin 显式 `E_LOWERING` fail-closed。
- `tools/test_xmnpu_ir.py`：registry 77 -> 79，断言 ArgMax/ArgMin 已注册且 non-lowerable / 在 IMPLEMENTED_OPS。

## 测试（host-only）

- 新增 `tools/test_xmnpu_onnx_argmaxmin.py`：**18/18 PASS**
  - 正例：rank2 默认；axis=1 keepdims=0；负轴（-1/-2）rank3；select_last_index 0/1 tie（ArgMax/ArgMin）；rank1；f16/i32/u8/bool/f64；常量 initializer 输入。独立 numpy 参考对拍；onnx 可用时同时对拍 `onnx.reference.ReferenceEvaluator`（仅 ImportError 跳过，不吞断言/运行异常）。
  - 负例：axis 越界（正/负）、keepdims 非法、select_last_index 非法、rank0 scalar；lowering fail-closed（ArgMax/ArgMin）。
- 回归（`TMPDIR=/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/.tmp_argmaxmin`）：
  - `tools/test_xmnpu_ir.py`：36/36 PASS（含 registry 79 断言）。
  - `tools/test_xmnpu_onnx_gather.py`：12/12 PASS。
  - `tools/test_xmnpu_onnx_scatter.py`：12/12 PASS。
  - `tools/test_xmnpu_lowering.py`：311/311 PASS（`SUMMARY 311 passed, 0 failed`，RC=0）。
- `python -m py_compile`：改动 py 文件 PASS。

## 限制 / 未做

- 仅 host importer + IR interpret MVP；**无** plan/lowering/device/kernel/runtime/ABI（lowering fail-closed）。
- `keepdims`/`select_last_index` 严格限 0/1；rank0 拒绝（按 spec 轴范围）；不支持 dtype 结构化报错。
- 本分支基线 `a61a8d0` 上不存在 `tools/test_xmnpu_onnx_gather_elements.py` / `tools/test_xmnpu_onnx_gather_nd.py`（属其他并行分支），本分支未触碰其代码路径，故未在此 worktree 运行；已跑存在的 gather/scatter/IR/lowering 回归。
- 未跑全量 QA/重型套件/真机；未改 guard/preflight/阈值/默认行为；未新增 ELF。
- 未触设备/adb/su/NPU；未 push；未动主仓/其他 worktree/文档同步文件。
