# P1 rank-3 NCL（1-D）逐点 Max/Min 主机 lowering（Q16 覆盖验证）

> 分支 `qwen/maxmin-ncl1d`，基线 `0ffa1d7`（Round 107 文档/SDK 同步）。
> 仅主机/离线，不触设备/adb/su/NPU，不 push；不改 README/toolchain/acceptance/SDK 同步文档（集成轮做）。
> 本文记录语义、支持矩阵、机制、fail-closed、测试计数/误差、限制与复现。

## 0. 结论（先行）

**rank-3 NCL `[N,C,L]` f16 逐点 Max/Min 已由既有通用 `_lower_elementwise` 路径完整覆盖，本任务未改动任何 lowering 代码。**
新增 `tools/test_xmnpu_onnx_ncl1d_maxmin.py`（80 项）做覆盖验证：正例 67 项数值/结构 + 负例 13 项 fail-closed，
全部通过；正例最大误差 numpy=0.010704 / onnx=0.010702（f16 容差 ATOL=2e-2 内）。
rank-4 NCHW / rank-3 NLC / rank-2 既有 Max/Min 与 NCL Add/Sub/Mul 行为逐字节不变（回归全过，见 §6）。

## 1. 背景与问题

Q3 已为 rank-3 NCL Add/Sub/Mul 补全 Stage B/C 常量广播（`notes/xmnpu-p1-ncl1d-bcast.md`、
`notes/xmnpu-p1-ncl1d-bcast-pos.md`）。Q16 要求为同布局的逐点 **Max/Min**（两输入及以上 elementwise
maximum/minimum）补齐主机 lowering，优先支持标量常量、同 shape ncl1d 动态 operand 与既有 NCL 广播集。

核实结论：`tools/xmnpu_lowering.py:155` 的 `ELEMENTWISE = {"Add":"add","Sub":"sub","Mul":"mul","Max":"max","Min":"min"}`
已含 Max/Min；`_lower_elementwise`（:2103）对 Max/Min 的 arity、ncl1d_ctx、Stage B/C 常量广播、
动态 operand 校验与左折叠二元 tile 发射均与 op 无关（Max/Min 仅 `op_name` 取 `max`/`min`）。
因此 Max/Min 无需新增代码路径；本任务为**覆盖验证 + 测试/笔记补齐**，未发现缺口。

## 2. 语义与支持范围

- **支持**：rank-3 NCL `[N,C,L]` f16 逐点 `Max`/`Min`，输出 logical NCL `[N,C,L]` / physical NHWC `[N,1,L,Cp]`
  （`Cp=align16(C)`），按 ncl1d ready/IO 输出（图输出 IO 与其他 ncl1d 算子同类：`logical_layout=NCL`、
  `physical_layout=NHWC`、`channel_pad=Cp`、`dtype=f16`）。
- **操作数形态**（两输入及以上，左折叠二元链）：
  - 标量常量（`size==1`，含 C=1/L=1 退化）；
  - 与输入同 shape 的动态 ncl1d operand（Conv1d/MaxPool1d/BN1d 输出，`ncl_logical==out_shape`）；
  - 常量广播集（与 Add/Sub/Mul Stage B/C 同一 helper `_ncl1d_const_bias_buf`）：
    通道偏置 `[C,1]`/`[1,C,1]`、位置偏置 `[C,L]`/`[1,C,L]`/`[1,1,L]`、批次偏置 `[N,C,1]`（N>1）；
  - variadic（3 输入）混合动态/常量左折叠；常量可在任一操作数位置（`Max(bias,conv)`）。
- **语义**：`out[n,c,l] = max/min(a[n,c,l], b[n,c,l])`，广播按 ONNX 规则；NaN/tie 语义同既有
  `tile_max_f16`/`tile_min_f16` 路径（与 ReduceMax/ReduceMin 一致）。
- **Cp padding**：非常量广播常量物化时填充区 `(Cp-C)` 为零（`_materialize_rows_block` 零填充约定），
  实测 C=17→Cp=32 时填充区全零（`pad_absmax=0.0`），不污染 logical 切片；常量操作数的 Cp padding
  语义与现有 Add/Sub/Mul 一致。

## 3. 机制（代码引用，均为既有路径，未改动）

- `tools/xmnpu_lowering.py:155` — `ELEMENTWISE` 含 `Max:"max"`、`Min:"min"`。
- `tools/xmnpu_lowering.py:192-193` — Max/Min strategy：`tile_max_f16`/`tile_min_f16`
  （n≥2 inputs，left-folded；broadcast via hex/copy2d materialization）。
- `tools/xmnpu_lowering.py:7613-7614` — dispatch：`if op in ELEMENTWISE: self._lower_elementwise(idx, node)`。
- `tools/xmnpu_lowering.py:2107-2110` — Max/Min arity 检查：`len(in_names) < 2` → `E_LOWERING`
  （「elementwise %s requires at least 2 inputs」）。
- `tools/xmnpu_lowering.py:2117-2125` — `ncl1d_ctx` 检测：任一 operand ready 带 `ncl1d` 标记 → 逻辑 `[N,C,L]`。
- `tools/xmnpu_lowering.py:2131-2138` — rank-3 形状分解：`ncl1d_ctx` 时 `N,C,L=out_shape`（NCL），否则
  `N,L,C`（NLC）；`Cp=_align(C)`，`n_el=N*L*Cp`。
- `tools/xmnpu_lowering.py:2152-2157` — 常量 operand + `ncl1d_ctx` + `arr.size>1` → Stage B/C
  `_ncl1d_const_bias_buf`（通道/位置/批次偏置；其余非标量形状在 helper 内 fail-closed）。
- `tools/xmnpu_lowering.py:2176-2181` — `ncl1d_ctx` 下动态 operand 非 ncl1d → `E_LOWERING`
  （「mixed NLC/NCL layout」）。
- `tools/xmnpu_lowering.py:2183-2189` — ncl1d operand `ncl_logical != out_shape` → `E_SHAPE_INFER`。
- `tools/xmnpu_lowering.py:2231-2242` — 左折叠二元 tile：`op_name=ELEMENTWISE[node.op]`，
  `_tile_nodes("binary", op_name, prev, bufs[bi], dst, n_el, "f16")` 或 legacy `tile_max_f16`/`tile_min_f16`；
  variadic 时 `prev=bufs[0]`，中间结果写 scratch，最后写 `out_buf`。

## 4. fail-closed 诊断（负例，全部结构化、无静默错算）

| 负例 | 诊断 code | 触发点 |
|---|---|---|
| Max 单输入（arity<2） | `E_GRAPH` | 导入期 arity 检查 |
| 动态图输入 `[1,C,1]`（非 ncl1d）+ ncl1d Conv 输出 | `E_SHAPE_INFER` | 导入期形状推导（mixed layout） |
| ncl1d Conv + ncl1d GAP `[N,C,1]` 动态广播（逻辑 shape 不匹配） | `E_SHAPE_INFER` | 导入期/`ncl_logical` 校验 |
| 常量 `[1,L]`（可广播但 helper 不支持） | `E_LOWERING` | `_ncl1d_const_bias_buf` |
| 常量 rank-1 `[C]`（C==L 可广播） | `E_LOWERING` | `_ncl1d_const_bias_buf` |
| 常量 `[N,1,1]`（N>1） | `E_LOWERING` | `_ncl1d_const_bias_buf` |
| 常量 `[3,1]` C 不匹配 | `E_SHAPE_INFER` | 导入期形状推导 |
| f64 常量 + f32 动态 | `E_DTYPE` | 导入期 dtype 检查 |
| 全 f64 图 | `E_LOWERING` | lowering「unsupported dtype 'f64'」 |
| 动态 shape（符号维度） | `E_DYNAMIC_SHAPE` | 导入期 |
| 双 ncl1d shape 不匹配（OC=5 vs 6） | `E_SHAPE_INFER` | 导入期广播失败 |
| NLC 图输入 + ncl1d Conv 输出（混用） | `E_LOWERING` | 「mixed NLC/NCL layout」 |
| rank-5 输出 | `E_LOWERING` | rank 不支持 |

## 5. 测试（`tools/test_xmnpu_onnx_ncl1d_maxmin.py`）

- **计数**：80 passed / 0 failed（正例 67 + 负例 13）。
- **正例最大误差**：numpy=0.010704，onnx=0.010702（f16 容差 ATOL=2e-2 内）。
- **覆盖**：
  - 标量广播：N=1/2 × C=5/8/16/17（对齐/非对齐）× L=1/3/7/33，Max/Min 两 op；
  - 常量广播形状集 `[C,1]`/`[1,C,1]`/`[C,L]`/`[1,C,L]`/`[1,1,L]`/`[N,C,1]` × Max/Min × 3 组 (N,C,L)；
  - 同 shape 动态 ncl1d（双 Conv1d）；variadic 3 输入；常量在前；
  - 链式：Conv1d→Max/Min→Relu/Add、BN1d→Max/Min、Conv1d→BN1d(fold)→Min、MaxPool1d→Max、GAP1d→Min（输出 `[N,C,1]`）；
  - 图 IO：Max/Min 输出 `logical_layout=NCL`、`physical_layout=NHWC`、`[N,1,L,Cp]`、`channel_pad`、`dtype=f16`；
  - Cp padding 不污染（C=17→Cp=32 填充区全零）。
- **双参考**：独立 numpy fp32 参考 + **onnxruntime CPUExecutionProvider**（ONNX gold standard，opset 13）。
  - **重要发现**：onnx 1.24.0 的 `onnx.reference.ReferenceEvaluator` 对 **BatchNormalization 实现有缺陷**。
    手算用例 `x=[1,2,3]` shape `[1,1,3]`、`scale=2,bias=1,mean=0,var=1,eps=1e-5` 期望 `[3,5,7]`；
    onnxruntime 给 `[2.99999,4.99998,6.99997]` ✓，ReferenceEvaluator 给 `[2.627344,4.661524,6.695704]` ✗。
    C=5 随机用例 onnxruntime-vs-numpy err=4.77e-07 ✓、ReferenceEvaluator-vs-numpy err=0.477 ✗。
    故 ONNX 侧参考用 onnxruntime 而非 ReferenceEvaluator（仓库惯例本就 ORT 与 ReferenceEvaluator 并用，
    量化模型用 ReferenceEvaluator、非量化用 ORT，见 `tools/xmnpu_model_lib.py`）。**lowering 的 BN 正确**
    （与 onnxruntime gold standard + 手工 + numpy 一致）；既有 `test_xmnpu_onnx_ncl1d_bcast.py` 的 BN 用例
    只用 numpy 参考（35/35 通过）佐证。建议集成轮知会工具链维护者核查 ReferenceEvaluator BN。

## 6. 回归（全部通过，无退化）

| 测试 | 结果 |
|---|---|
| `tools/test_xmnpu_lowering.py` | 311 passed / 0 failed |
| `tools/test_xmnpu_ir.py` | 36/36 |
| `tools/test_xmnpu_onnx_conv1d.py` | 13/13 |
| `tools/test_xmnpu_onnx_ncl1d_bcast.py` | 35/35（最大误差 0.013078） |
| `tools/test_xmnpu_onnx_ncl1d_bcast_pos.py` | 40/40（最大误差 0.011019） |
| `tools/test_xmnpu_p1_lowering_extra.py` | 65/65 |
| `py_compile tools/test_xmnpu_onnx_ncl1d_maxmin.py` | OK |

## 7. 限制 / 未做

- **未改动 lowering 代码**：Max/Min 已被既有通用路径覆盖，无缺口需补；未新增 kernel/ELF/runtime/plan ABI。
- rank-4 NCHW / rank-3 NLC / rank-2 既有 Max/Min 行为不变（回归全过）；NCL Add/Sub/Mul 行为不变。
- 动态广播（非常量、非精确同 shape 的 ncl1d operand）仍 fail-closed（与 Add/Sub/Mul 同口径）；
  不支持的常量形状、rank-5、f64、动态 shape、NLC/NCL 混用均 fail-closed（§4）。
- 仅主机/离线验证，**待真机验证**（本任务不触设备）。
- ReferenceEvaluator BN 缺陷为外部库问题，未在本仓修复（仅绕过 + 记录）；建议集成轮知会维护者。

## 8. 复现

```bash
cd "/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/qwen_maxmin_ncl1d"
export TMPDIR="/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/.tmp_qwen_maxmin_ncl1d"
tools/mlvenv/bin/python tools/test_xmnpu_onnx_ncl1d_maxmin.py     # 80 passed, 0 failed
# 回归
tools/mlvenv/bin/python tools/test_xmnpu_lowering.py              # 311/311
tools/mlvenv/bin/python tools/test_xmnpu_ir.py                    # 36/36
tools/mlvenv/bin/python tools/test_xmnpu_onnx_conv1d.py           # 13/13
tools/mlvenv/bin/python tools/test_xmnpu_onnx_ncl1d_bcast.py      # 35/35
tools/mlvenv/bin/python tools/test_xmnpu_onnx_ncl1d_bcast_pos.py  # 40/40
tools/mlvenv/bin/python tools/test_xmnpu_p1_lowering_extra.py     # 65/65
```

_最后更新：2026-12-28（Q16 rank-3 NCL Max/Min 覆盖验证；无 lowering 代码改动；ReferenceEvaluator BN 缺陷记录）。_