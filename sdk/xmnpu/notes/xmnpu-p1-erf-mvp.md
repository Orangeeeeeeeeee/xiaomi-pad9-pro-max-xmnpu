# xmnpu P1 Erf host MVP（importer + IR interpret）

- 日期：2026-12-25
- 分支：`ice/erf-gelu-mvp`（基线 `1f068da`）
- 约束：仅主机/离线（importer + IR interpret + 诊断/lowering fail-closed）；不触设备/adb/su/NPU；不改主仓/其他 worktree/文档同步文件；不改 guard/preflight/阈值/默认行为/ELF/alias/内核库；不 push。

## 1. 范围/语义

- ONNX `Erf`（opset 13–17 范围内可用，单输入单输出、无属性、elementwise、float）。
- importer：`_op_Erf` 走统一 `_unary_ctx`（`FLOAT_DTYPES`：f16/f32/f64），静态 shape；支持 const 折叠（输入为 initializer/常量时折叠为常量输出，节点消失）。
- IR：注册 `Erf`（`EXTRA_OPS`/`OP_CATEGORY=elementwise`，IR_OPS 83→84，非 lowerable）；`Graph.interpret` 增加 Erf 分支（1in/1out，float 输入检查）。
- 数值实现：`np.vectorize(math.erf, otypes=[np.float64])(x.astype(np.float64)).astype(x.dtype)`，即以 float64 计算 `math.erf` 后 cast 回输入 dtype，保持 f16/f32/f64 输出 dtype（f16 经 float64 参考后转回 f16）；NaN/+inf/-inf 按 math.erf/ONNX 语义传播。
- lowering：显式 fail-closed `E_LOWERING`（host IR/importer MVP 存在，但无 device/kernel/runtime Erf ABI），不崩溃/不静默。

## 2. 诊断/边界

- 非 float dtype（如 i32/bool）→ `E_DTYPE`（importer/IR dtype 检查）。
- 动态/未解析 shape（symbolic dim）→ importer/图构建阶段结构化拒绝（实测 `E_DYNAMIC_SHAPE`）。
- 非法输入数/属性等 → 统一 importer/IR 结构化诊断（`E_ATTR_VALUE`/`E_GRAPH` 等）。
- lowering 遇到 Erf → `E_LOWERING`，message 含 `Erf` 与 host-only 提示。

## 3. 未做/限制

- 仅 host MVP：无 plan/device/kernel/runtime/ELF/lowering 实现。
- 未实现 `Gelu`/`Swish`（非 opset 13–17 标准 Erf 语义/或非标准 op）；`_UNSUPPORTED_HINTS` 中 Gelu/Swish 提示保留，Erf hint 已移除。
- 未做 docs/SDK 同步；未改 guard/preflight/阈值/alias/内核库。
- 未跑设备/全量重型套件。

## 4. 测试/复现

环境：`TMPDIR=/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/.tmp_erf_gelu`，Python=`/vol1/1000/DeepSeek 工作区/小米Pad项目/tools/mlvenv/bin/python`。

```bash
cd "/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/ice_erf_gelu_mvp"
export TMPDIR="/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/.tmp_erf_gelu"
PY="/vol1/1000/DeepSeek 工作区/小米Pad项目/tools/mlvenv/bin/python"
$PY -m py_compile tools/xmnpu_ir.py tools/xmnpu_onnx_importer.py tools/xmnpu_lowering.py tools/test_xmnpu_ir.py tools/test_xmnpu_onnx_erf.py
$PY tools/test_xmnpu_onnx_erf.py
$PY tools/test_xmnpu_ir.py
$PY tools/test_xmnpu_lowering.py
$PY tools/test_xmnpu_passes.py
$PY tools/test_xmnpu_onnx_gather.py
$PY tools/test_xmnpu_onnx_scatter.py
$PY tools/test_xmnpu_onnx_gather_nd.py
$PY tools/test_xmnpu_onnx_gather_elements.py
```

实测（2026-12-25，本 worktree）：
- `py_compile`：PASS
- `test_xmnpu_onnx_erf.py`：12/12 PASS（f32 rank2/3/4、f16 rank2/4、f64 rank2、NaN/+inf/-inf 边界、const fold、i32 dtype 拒绝、动态 shape 拒绝、lowering E_LOWERING fail-closed、非法输入数拒绝=结构化 E_GRAPH）；数值对拍 `math.erf` 参考（f32 atol=1e-6 rtol=0；f16 atol=1e-3 rtol=1e-3；f64 同 float64 参考）；ReferenceEvaluator 可用时额外对拍（仅 `ImportError` 时跳过，不吞断言/异常）。
- `test_xmnpu_ir.py`：36/36 PASS（registry 83→84，Erf 非 lowerable/已注册）
- `test_xmnpu_lowering.py`：311/311 PASS
- `test_xmnpu_passes.py`：35/35 PASS
- `test_xmnpu_onnx_gather.py`：12/12 PASS
- `test_xmnpu_onnx_scatter.py`：12/12 PASS
- `test_xmnpu_onnx_gather_nd.py`：15/15 PASS
- `test_xmnpu_onnx_gather_elements.py`：15/15 PASS
