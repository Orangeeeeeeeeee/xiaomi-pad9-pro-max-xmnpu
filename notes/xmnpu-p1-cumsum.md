# P1 CumSum 常量轴主机 MVP（2026-12-26）

> 仅主机/离线（无设备/adb/su/NPU）。不改 guard/preflight/阈值/默认行为；不新增 ELF/plan/设备/kernel/runtime；不动主仓/其他 worktree/文档同步文件。

## ONNX 规范核实（onnx.defs + ReferenceEvaluator，onnx 1.24.0，opset 13）

- 算子：`CumSum`（opset 11 引入，13–17 均可用；本导入器全局限 opset 13–17）。
- 输入：`x`（T）、`axis`（T2 = `tensor(int32)` 或 `tensor(int64)`，rank-0 标量）。
- 输出：`y`（T），shape 与 `x` 相同。
- T 允许集：uint32/uint64/int32/int64/float16/float/double/bfloat16。
- 属性（默认 0）：`exclusive`、`reverse`（均 INT）。本 MVP **严格仅接受 0/1**，其余报 `E_ATTR_VALUE`（避免静默语义）。
- 语义核实（ReferenceEvaluator 对拍，x=[1,2,3,4]，axis=0）：
  - exclusive=0, reverse=0：`[1,3,6,10]`（标准前缀和）。
  - exclusive=0, reverse=1：`[10,9,7,4]`（自末端反向累加）。
  - exclusive=1, reverse=0：`[0,1,3,6]`（首元素为 0）。
  - exclusive=1, reverse=1：`[9,7,4,0]`（**零在末位**：参考实现先沿轴翻转再 exclusive 累加再翻回，即 y[i]=sum(x[j], j>i)）。
  - 负轴：按 rank 归一化（`axis=-1` 等价最后一维），ReferenceEvaluator 验证一致。
  - 累加 dtype = x.dtype（f16 以 f16 累加；整数溢出按 numpy 回绕）。
- rank0：spec 未约束 rank，但 rank0 无轴可累加；本 MVP **拒绝 rank0**（`E_SHAPE_INFER`）。

## 范围（MVP，保守）

- 支持输入 dtype：ONNX T ∩ IR dtype 注册表 = `{f32, f16, f64, i32, i64, u32, u64}`（`IR.CUMSUM_DTYPES`）。
  - **bfloat16 属 ONNX T 但 IR 无此 dtype，如实拒绝**（`E_DTYPE`），不静默接受。
  - i8/u8/i16/u16 不属 ONNX T（checker 亦拒），不在支持集。
- axis 必须是**常量标量** int32/int64（initializer 或常量折叠后）；按 rank 归一化负轴；越界/动态/非标量/非法 dtype 均结构化报错。
- 属性 `exclusive`/`reverse` 仅 0/1（默认 0）；语义精确匹配 ONNX 参考实现（共享 `IR.cumsum_host`，镜像 `onnx.reference.ops.op_cum_sum`）。
- 输出 shape 与 x 相同；常量全输入时走 fold 路径（节点折叠为常量）。
- 不要求 plan lowering/设备；不新增 ELF/alias/kernel/runtime。

## 诊断（结构化，fail-closed）

- 动态/运行时 axis（图输入）：`E_DYNAMIC_SHAPE`（"must be a compile-time constant initializer"）。
- axis 非标量（shape 非 rank-0）：`E_SHAPE_INFER`。
- axis dtype 非 int32/int64：`E_DTYPE`。
- axis 越界（归一化后）：`E_ATTR_VALUE`。
- X rank0：`E_SHAPE_INFER`；X dtype 不在支持集：`E_DTYPE`。
- `exclusive`/`reverse` 非 0/1 或非整数：`E_ATTR_VALUE`；未知属性：`E_ATTR_VALUE`。
- 输入数 ≠ 2：`E_GRAPH`（"expects at least/at most 2 input(s)"）。
- lowering：显式 `E_LOWERING`（"CumSum is not supported by P1 plan lowering … no device/kernel/runtime cumsum ABI is wired"），不崩溃/不静默。

## 实现

- `tools/xmnpu_ir.py`：
  - `CUMSUM_DTYPES`（支持 dtype 集，含 bfloat16 缺席说明）。
  - `EXTRA_OPS` 增 `"CumSum"`（IR_OPS 84→85）；`OP_CATEGORY["CumSum"]="reduce"`。
  - `cumsum_host(x, axis, exclusive, reverse)`：ONNX 参考语义的共享主机实现（reverse 先翻转变换、exclusive 置零首元素、dtype=x.dtype 累加），importer fold 与 `Graph.interpret` 共用，避免语义分叉。
  - `Graph.interpret` 增 CumSum 分支（2 入 1 出、rank≥1、dtype 集、axis 标量 int32/int64、负轴归一化、越界、属性 0/1 校验），并更新 docstring；`__all__` 增 `CUMSUM_DTYPES`/`cumsum_host`。
- `tools/xmnpu_onnx_importer.py`：
  - `_op_CumSum` handler（check_attrs/check_nouts/check_inputs、dtype/shape/常量 axis/属性校验、fold 调 `cumsum_host`）。
  - 移除 `_UNSUPPORTED_HINTS` 中过时的 `"CumSum"` 条目（该 op 现已支持，条目变 dead）。
  - 从 xmnpu_ir 导入 `CUMSUM_DTYPES`/`cumsum_host`。
- `tools/xmnpu_lowering.py`：`lower()` 节点分派中 Erf 块后增显式 CumSum `E_LOWERING` fail-closed 块（与 ScatterND/TopK/Erf 等主机 MVP 同模式）。
- `tools/test_xmnpu_ir.py`：注册表计数 84→85（两处）；`test_op_registry_and_coverage` 增 CumSum 断言（在 IR_OPS/IMPLEMENTED_OPS、不可 lowering）。
- `tools/test_xmnpu_onnx_cumsum.py`（新增，24 项）：
  - 正例：rank1/2/3（axis 正负）、exclusive/reverse 四种组合、axis 维长 1 的 exclusive、f32/f16/f64/i32（axis i32 与 i64）/i64/u32、常量 fold 路径。
  - 对拍：独立 numpy 参考（flip/concatenate 实现，与 `cumsum_host` 结构不同）+ `onnx.reference.ReferenceEvaluator`（ImportError 容忍，断言不吞）。
  - 容差：f32/f64/整数逐位一致（确定性 np.cumsum 累加）；f16 atol=1e-3/rtol=1e-3（f16 累加，对拍两参考）。
  - 负例：动态 axis、越界 axis（正/负）、rank0 X、bool/i8 X、float axis、非标量 axis、exclusive=2、reverse=-1、未知属性、1 输入、3 输入。
  - lowering fail-closed（rank-2 输入触达 CumSum 块，断言 `E_LOWERING` 且消息含 "CumSum"）。

## 测试（仅主机）

```bash
cd "/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/qwen_cumsum_mvp"
TMPDIR="/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/.tmp_qwen_cumsum" tools/mlvenv/bin/python tools/test_xmnpu_onnx_cumsum.py   # 24/24
TMPDIR=... tools/mlvenv/bin/python tools/test_xmnpu_ir.py            # 36/36（注册表 85/85）
TMPDIR=... tools/mlvenv/bin/python tools/test_xmnpu_onnx_erf.py      # 12/12
TMPDIR=... tools/mlvenv/bin/python tools/test_xmnpu_onnx_topk.py     # 26/26
TMPDIR=... tools/mlvenv/bin/python tools/test_xmnpu_onnx_argmaxmin.py # 18/18
TMPDIR=... tools/mlvenv/bin/python tools/test_xmnpu_lowering.py      # 311/311（临时只读链接 models/prepared+golden/mnist.npz，跑后删除）
TMPDIR=... tools/mlvenv/bin/python -m py_compile tools/xmnpu_ir.py tools/xmnpu_onnx_importer.py tools/xmnpu_lowering.py tools/test_xmnpu_ir.py tools/test_xmnpu_onnx_cumsum.py
```

## 限制 / 未做

- 仅主机 importer + IR interpret；**无 plan lowering/设备/kernel/runtime**（显式 `E_LOWERING`）。
- axis 仅常量标量；动态/运行时 axis、非标量 axis 不支持。
- bfloat16 不支持（IR 无此 dtype，如实 `E_DTYPE`）。
- 未跑全量重套件（按任务口径）；未触设备；未改 guard/preflight/阈值/默认行为/docs/SDK/README。