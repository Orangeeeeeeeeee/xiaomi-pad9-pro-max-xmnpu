# P1 Max/Min/Neg/Abs 主机 lowering 独立复核

日期：2026-12-24；复核：kc-guard3；Timeline tree=`tree-0660ddd2eb4d0074`；
Team task-33（`elem27-review`）；范围：只读复核 `tools/xmnpu_lowering.py`、
`tools/test_xmnpu_lowering.py`、`notes/xmnpu-p1-elementwise-ext.md`；仅新建本笔记。
**未触 adb/设备/NPU，未改源码/产物，未 commit。**

对象版本：`tools/xmnpu_lowering.py` SHA256
`44a5e485a8ea2de91ace663f9964e6d55e97018c7fb583c74747d6204a9cee30`；
`tools/test_xmnpu_lowering.py` SHA256
`82c98be230fd1fc87c06a6b22dfd2b28e3178d51f3d2f30fc811a789e835aab0`；
作者 note `notes/xmnpu-p1-elementwise-ext.md` SHA256
`5e488439a6bfa6da4d3bbfe31a9a1145ff3950320830d07856b6d6c02f39a774`。

## 0. 结论

**PASS（仅主机 lowering；无阻断）**。未发现 HIGH/崩溃/静默错误；发现 1 个 MEDIUM
与 2 个 LOW（另 1 个 INFO）。主机侧 135/135、34/34 测试通过；新增 rank4/3/2、
常量广播、非常量形状约束、Neg/Abs 的 NaN/±0/Inf、rank3 pack/unpack、常量物化均可用。
但 **不能宣称 TileIR 与 legacy 的 Max/Min 在所有 ±0 tie-break 上逐位一致**（见 F1），
且 **Neg 输出 padding 为 −0**（见 F2）；这两点在真机/下游使用前必须显式处置。

## 1. 复核命令与结果

| 命令 | 结果 |
|---|---|
| `tools/mlvenv/bin/python tools/test_xmnpu_lowering.py` | `SUMMARY 135 passed, 0 failed`；0 failed，5.45s |
| `tools/mlvenv/bin/python tools/test_xmnpu_ir.py` | `34/34 passed`；0 failed，5.68s |
| `python3 -m py_compile tools/xmnpu_lowering.py tools/test_xmnpu_lowering.py` | OK |
| 独立主机探针（/tmp/rev_elem，临时脚本不入库） | 见 §3；全部 host `import_onnx`→`lower_graph`→`GC.compile/interpret` |

工作树中本次被测改动为 `M tools/xmnpu_lowering.py`、`M tools/test_xmnpu_lowering.py`，
另有未跟踪的作者 note `notes/xmnpu-p1-elementwise-ext.md`；`tools/xmnpu_passes.py` 的修改
不属于本任务。本次只新建 `notes/xmnpu-p1-elementwise-review.md`。

## 2. 静态设计核对

- `tools/xmnpu_lowering.py:121` 的 `ELEMENTWISE` 为 `Add/Sub/Mul/Max/Min` 映射
  `add/sub/mul/max/min`；`LOWERING_OPS` 的 Max/Min 保持 elementwise 类别
  （`tools/xmnpu_lowering.py:157-160`）；dispatch 在 `:3737` 判断 `Neg/Abs`，
  `:3740` 判断 `ELEMENTWISE`。
- `Max/Min` 复用 `_lower_elementwise`（`tools/xmnpu_lowering.py:1295-1369`）：支持
  rank4 NCHW、rank3 NLC、rank2 NC；常量操作数走 `_full_from_const_array` 做完整
  广播/物化，非常量要求与输出同形同物理布局（否则 `E_LOWERING`）；优先
  `_tile_nodes("binary", "max"/"min", ...)`，无 tilegen 则回退
  `tile_max_f16/tile_min_f16`。未发现新增的常量广播或 rank 分支错误。
- `Neg/Abs`（`tools/xmnpu_lowering.py:1371-1419`）：`Neg = x * -1`；
  `Abs = max(x, x * -1) + +0`；`_scratch("absneg_*"/"absmax_*")` 与 `_out_buf(out)`
  均为唯一 buffer；`ready` 写 `buf/rank/N/H/W/C/Cp/logical_shape`，rank3 加 `L`。
  输出/临时 buffer 不与输入别名，顺序为 mul→max→add；host `-0` 规范化步骤有效。
- `Abs` 的 `+0` 使用 `_materialize_scalar(0.0, n_el)`，`-1` 使用 f16 常量，均为
  完整物理 buffer；大张量会增加 plan 常量 hex 负载，并多一个 `tile_add` 节点。
- rank3 的 `pack_input`/`unpack_output` 位于 `tools/xmnpu_lowering.py:4082-4155`；
  逻辑 `[N,L,C]`、物理 `[N,L,Cp]`，输入 padding 为 +0；`unpack_output` 丢弃 padding。
- 3+ 输入 `Max/Min` 仍被 importer 的 `_binary_ctx` 以 typed `E_GRAPH` 拒绝
  （`tools/xmnpu_onnx_importer.py:534-536` 的 `expects at most 2 input(s)`；
  `:764-767` 调用点），不是本次回归；作者 note §4 已列为限制。
- 原 `notes/xmnpu-lowering.md:408-411` 已记载 TileIR f16 `Max/Min/Relu` 的 ±0
  tie-break 例外；`:418-419` 明确 Add/Sub/Mul/Max/Min 的 0 填充通道输出为 0。
  本次新 note 没有把这两条限制转述到 Max/Min/Neg/Abs 新路径；见 F1/F2。

## 3. 独立主机验证

所有独立探针均在 host 上执行，无真实 NPU；数值参考使用 f16 输入（与实现一致）。

### 3.1 有限值、rank、常量与非常量

- rank4 `[1,4,2,3]` Max/Min 两输入：135 条测试的 legacy 路径与 NumPy f16 参考误差
  0；独立 `[1,1,2,3]` 的 NaN/±0 探针 legacy/tileir 均一致（见 §3.2）；rank3
  `[1,4,3]` 的 Max/Neg/Abs 与 rank2 `[3,5]` 的 Min/Abs 均正确；常量广播 rank4/rank3
  正确（legacy 135 测试；rank3 另由独立 tileir 探针验证）。
- 常量输入（`fold_constants=False`）：Neg/Abs 可物化，`Neg(-0,+2)=[+0,-2]`、
  `Abs(-0,+2)=[0,2]`；`fold_constants=True` 时折叠为常量，行为合理。
- 非常量广播 `Max([1,3,4,4],[1,3,1,1])` 触发受控 `E_LOWERING`（未静默丢数据）。
- 3 输入 Max 触发 `E_GRAPH`（见上），未静默接受。

### 3.2 NaN / ±0 / ±Inf 与 tie-break

- 独立探针 `Max/Min` 输入 `[NaN,-0,0,1,-2,65504]` 对
  `[1,-0,0,-1,2,-65504]`：legacy 与 tileir 的 mx 均为
  `[NaN,-0,0,1,2,65504]`，mn 均为 `[NaN,-0,0,-1,-2,-65504]`；`tileir_ops=2`。
- `Neg`：`Neg(+0)=-0`、`Neg(-0)=+0`、`Neg(NaN)=NaN`、`Neg(±Inf)=∓Inf` 均符合
  主机 f16 语义；`Abs`：`Abs(-0)=+0`、`Abs(+0)=+0`、`Abs(NaN)=NaN`、`Abs(±Inf)=+Inf`
  （legacy 与 tileir 均一致）。
- **F1**：`Max/Min` 的 legacy/tileir ±0 tie-break 不一致，见 §4。

### 3.3 rank3 padding 与 rank3 I/O

- `pack_input([1,4,3], Cp=16)` 物理字节 `1*4*16*2` 正确，输入 padding 为 +0，
  `unpack_output` 往返逐位一致；rank3 NLC 的 Max/Neg/Abs 有效输出正确。
- **F2**：`Neg` rank3/rank4 输出的物理 padding 为 `-0`（0x8000），而 `Abs/Max` 为
  `+0`；逻辑输出（丢弃 padding 后）正确。`notes/xmnpu-lowering.md:418-419` 的
  “0 填充通道输出为 0”未覆盖 Neg 新路径。
- `Abs` 的额外 `tile_add`、`-1`/`+0` 常量 buffer 以及 `Neg` 常量 buffer 均通过
  `_scratch`/`_out_buf` 独立命名；未发现别名或 ready 覆盖。

### 3.4 最小复现（F1，仅主机）

```python
# tools/mlvenv/bin/python /tmp/repro.py
import copy, os, sys, tempfile
import numpy as np, onnx
from onnx import helper, TensorProto
sys.path.insert(0, "tools")
from xmnpu_onnx_importer import import_onnx
import xmnpu_lowering as L, xmnpu_graph_compiler as GC

def run(tile):
    with tempfile.TemporaryDirectory() as td:
        g = helper.make_graph(
            [helper.make_node("Max", ["x", "y"], ["z"])], "m",
            [helper.make_tensor_value_info(n, TensorProto.FLOAT, [1, 1, 1, 2])
             for n in ("x", "y")],
            [helper.make_tensor_value_info("z", TensorProto.FLOAT, [1, 1, 1, 2])])
        m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 13)])
        m.ir_version = 8
        p = os.path.join(td, "max.onnx"); onnx.save(m, p)
        gg = import_onnx(p, fold_constants=True, verify=True)
        r = L.lower_graph(gg, precision="f16", tile_backend=tile)
        ir = copy.deepcopy(r.legacy_ir)
        for n, a in {"x": np.array([-0.0, 0.0]), "y": np.array([0.0, -0.0])}.items():
            e = r.io_layout["inputs"][n]
            [h for h in ir["inputs"] if h["name"] == e["buffer"]][0]["init"] = \
                "hex:" + L.pack_input(e, a.astype(np.float32)).tobytes().hex()
        env = GC.interpret(ir, GC.compile_graph(ir))
        e = r.io_layout["outputs"]["z"]
        return L.unpack_output(e, env[e["buffer"]]).reshape(-1)

for tile in (None, "tileir"):
    z = run(tile)
    print(tile, z, np.signbit(z))
# 实测：legacy [-0.0, 0.0] signbit [True, False]；tileir [0.0, -0.0] signbit [False, True]
```

`x=[-0,+0]`、`y=[+0,-0]` 时，legacy 有效 2 个逻辑输出为 `[-0,+0]`（与 NumPy
`maximum` 第一操作数 tie-break 一致），tileir 为 `[+0,-0]`（第二操作数 tie-break）；
仅符号位不同，数值幅度相等。这也说明 `notes/xmnpu-lowering.md:408-411` 的
“−0.0→+0.0”不是对 Max/Min 所有操作数顺序都成立。

F2 的最小检查（无需建 ONNX）：对 rank3 `[1,4,3]`、`Cp=16` 的 `Neg` 输出物理
buffer，`unpack_output` 之后 pad 被丢弃；直接检查
`env[io_layout["outputs"]["nx"]["buffer"]]` 的 `1*4*16` 个 f16，前 3 个有效列之外的
13 个 padding lane 为 `0x8000`。代码位置 `tools/xmnpu_lowering.py:1407-1418`。

## 4. 发现

| ID | 级别 | 位置 | 证据/影响 | 建议 |
|---|---|---|---|---|
| F1 | **MEDIUM**（既有 TileIR 语义，非新回归；主机无阻断） | `tools/xmnpu_lowering.py:1295-1369` 复用 `_lower_elementwise`；`notes/xmnpu-lowering.md:408-411`；`notes/xmnpu-p1-elementwise-ext.md:56` | legacy Max/Min tie-break 取第一操作数；tileir 取第二操作数；`x=[-0,+0], y=[+0,-0]` 时逻辑输出 `[-0,+0]` vs `[+0,-0]`。数值相等，但位模式/符号零不一致；新 note 未说明。 | 若 P1 要求 TileIR/legacy 逐位对拍，需明确 tie-break 契约并加测试；否则在 note/设备报告明确“逐位不保证”。不要把“−0→+0”作为 Max/Min 的普适声明。 |
| F2 | **LOW** | `tools/xmnpu_lowering.py:1407-1418`；`notes/xmnpu-lowering.md:418-419` | `Neg` 输出 padding `-0`（0x8000），`Abs/Max` 为 `+0`；`unpack_output` 丢弃 padding，逻辑输出正确。若下游直接消费物理 padded buffer，`-0` 与既有“0 填充”位模式不同（仍数值为零）。 | 若所有 elementwise 输出 padding 必须为 +0，建议 Neg 后补 `+0` 规范化，或仅写有效列；至少加 output padding 断言并记录例外。 |
| F3 | **LOW**（测试覆盖） | `tools/test_xmnpu_lowering.py:229-342`；`run_lowered` `:74-92` 不传 `tile_backend` | 135/135 只覆盖 legacy；未覆盖 Max/Min/Neg/Abs 的 TileIR、NaN/±0/Inf、输出 padding、3+ 输入。独立复核虽通过（除 F1），回归仍可能漏检。 | 新增 3–4 条 TileIR 测试（含 ±0 tie）、Neg warped padding、NaN/Inf、常量物化；测试计数需相应更新。 |
| I1 | INFO（范围限制） | `tools/xmnpu_onnx_importer.py:534-536,764-767` | 3+ 输入 Max/Min 仍以 typed `E_GRAPH` 拒绝；作者 note §4 已承认。无静默错误，非本次回归。 | 保持显式诊断；若 P1 要支持 ONNX 变参 Max/Min，另开 importer/IR lowering 任务。 |

## 5. 结论、限制与窗口前置

- **主机 lowering 结论：PASS**。设计复用、rank/常量广播/非常量约束、NaN/±0/Inf
  基础行为、rank3 pack/unpack、scratch/out/ready 均未发现阻断问题。
- 不构成阻断但需在真机/后续报告前处理：F1 的 TileIR/legacy ±0 tie-break 明确化、
  F2 的 Neg padding 约定与测试、F3 的测试覆盖。
- **device-only 风险**：本任务没有 adb/NPU；真实 `tile_max/min/mul/add` 的 NaN、
  ±0、Inf、舍入、padding 行为和 `Abs` 额外一拍的时序/资源未验证。若后续走设备，
  应在持锁、单次、超时、健康/清理检查下，用最小 rank4/rank3 案例先验证，且不要
  以本次 host 结果替代真机证据。
- 复核期间未改生成器/测试/author note/其它 notes；工作树其它 `M` 文件为其它任务
  的既有改动。本笔记仅落在 `notes/xmnpu-p1-elementwise-review.md`。

**本笔记文件：** `notes/xmnpu-p1-elementwise-review.md`。
