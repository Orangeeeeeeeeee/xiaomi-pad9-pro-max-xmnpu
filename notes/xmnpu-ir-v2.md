# xmnpu IR v2 与 ONNX importer v2（P0-IR）

> 范围：P0 基座。新增 3 个代码文件 + 本文档；**未修改** `tools/xmnpu_onnx_min.py` /
> `tools/xmnpu_graph_compiler.py` 及其他共享文件。
>
> - `tools/xmnpu_ir.py`：格式无关的 Graph IR v2（Value/Node/Graph、SSA、静态 shape、
>   确定性拓扑序、JSON round-trip、`verify()`、诊断错误对象）。
> - `tools/xmnpu_onnx_importer.py`：ONNX（opset 13–17，静态 shape）→ IR v2 importer
>   （shape/type 推导规则表、广播、动态维绑定、常量折叠、structured `E_*` 诊断、
>   CLI 入口、legacy P0 桥接）。
> - `tools/test_xmnpu_ir.py`：本地测试（onnx 包构造模型 + onnxruntime 参考 +
>   `models/prepared` 真实模型抽查），**34/34 通过**（2026-12-22 增量覆盖 int8
>   QLinearMatMul/QLinearAdd/QLinearGlobalAveragePool 与 `com.microsoft` 域）。
> - 2026-12-24 更新：`ConvTranspose` 加入 `EXTRA_OPS`/`OP_CATEGORY`，`IR_OPS`/
>   `IMPLEMENTED_OPS` 75→76；P1 lowering 复用 Conv 路径（见 `notes/xmnpu-lowering.md` §16）。

---

## 1. 设计概述

两层解耦，便于后续 P3 图优化/内存规划与 P2 后端复用：

1. **`xmnpu_ir`（IR 层）**：不依赖 ONNX。`Graph` 持有 `values`（每个 tensor 一条 `Value`，
   含 dtype/shape/layout/可选 const 字节/meta）、`nodes`（`Node`: op/inputs/outputs/attrs/
   name/domain）、`inputs`/`outputs` 名字列表、`opset`、`metadata`。SSA：每个 value 由
   唯一的 graph input、const 或 node output 定义。`to_dict()/to_json()` 默认先做
   `topo_sort()`，因此输出是**确定性拓扑序**（Kahn 算法按原节点顺序取最小可执行下标），
   JSON 用 `sort_keys=True`。
2. **`xmnpu_onnx_importer`（前端层）**：`OnnxImporter` 把 ONNX ModelProto 解析为
   `Graph`。每个可支持算子一个 `_op_<Name>` 处理器，负责输入数量/属性白名单/类型与形状
   推导、可选的常量折叠实现，并返回 `_OpResult`（输出 spec、输入名、清洗后的 attrs、
   可选 fold 回调）。所有失败统一抛 `XmnpuError`（`code/node/op/message/hint`）。

原则：**不静默降级**。不支持的 op/属性/dtype/动态维/自定义域/训练输出一律结构化报错，
不猜测、不忽略属性。

### 1.1 文件与依赖

- 运行环境：`tools/mlvenv/bin/python`（Python 3.11，onnx 1.24，onnxruntime，numpy）。
- `xmnpu_ir.py` 仅依赖 numpy；`xmnpu_onnx_importer.py` 依赖 `onnx`、numpy、`xmnpu_ir`；
  legacy 桥接延迟导入 `tools/xmnpu_onnx_min.py`（需要 `tools/` 在 `sys.path`，CLI 运行
  时脚本目录已自动在 `sys.path` 中）。

---

## 2. IR v2 规格

### 2.1 常量与 dtype

- `IR_VERSION = "2.0"`，`MIN_OPSET = 13`，`MAX_OPSET = 17`，`MAX_RANK = 8`，
  `MAX_NUMEL = 2**31 - 1`。
- `DTYPES`：`f32 f16 f64 i8 u8 i16 u16 i32 u32 i64 u64 bool fp8 fp8e5m2`
  （`fp8` = E4M3FN，`fp8e5m2` = E5M2；1 字节存储，字节序小端）。
- `DTYPE_ALIASES` 接受 `float32/float/half/int8/uint8/int32/float8_e4m3fn/...`，
  `canonical_dtype()` 归一化并校验。
- ONNX elem_type 映射：`1 f32, 2 u8, 3 i8, 4 u16, 5 i16, 6 i32, 7 i64, 9 bool, 10 f16,
  11 f64, 12 u32, 13 u64, 17 fp8(E4M3FN), 18 fp8e5m2(E5M2)`；`BFLOAT16(16)` 等不支持 →
  `E_DTYPE`。
- const 以**小端连续（C order）原始字节**存放于 `Value.const`；`array_to_bytes` /
  `bytes_to_array` 负责与 numpy 互转；`nbytes == itemsize * numel` 由 `verify()` 校验。

### 2.2 JSON 格式（`ir_version = "2.0"`）

```json
{
  "ir_version": "2.0",
  "name": "g",
  "opset": 17,
  "inputs": ["x"],
  "outputs": ["y"],
  "values": [
    {"name": "x", "dtype": "f32", "shape": [2, 3], "layout": null, "const": null, "meta": {}},
    {"name": "b", "dtype": "f32", "shape": [3], "const": "<base64 小端字节>", "meta": {}}
  ],
  "nodes": [
    {"op": "Add", "name": "add", "inputs": ["x", "b"], "outputs": ["y"],
     "attrs": {}, "domain": "ai.onnx"}
  ],
  "metadata": {}
}
```

- `values` 顺序：graph inputs 按 `inputs` 顺序、再 const/内部值按首次出现（拓扑）顺序。
- `const` 为 base64 字符串（`to_dict` 暴露 base64；`from_dict`/`from_json` 接受
  base64 字符串）。`from_json(..., verify=True)` 会校验并返回拓扑排序后的图。
- 未知 `ir_version`、缺失字段、非法 base64/长度不符等 → `E_GRAPH` / `E_MODEL_PARSE`
  等结构化错误（`Value.from_dict` 失败为 `E_MODEL_PARSE`）。

### 2.3 `Graph.verify()` 校验项

返回 `List[Diagnostic]`（不抛异常；`verify=True` 的入口用 `XmnpuError.from_diagnostics`
聚合抛出第一个 code）。校验：

- `ir_version` 必须为 `2.0`；`opset` 在 13–17（→ `E_UNSUPPORTED_OPSET`）；graph 至少一个
  output（`E_GRAPH`）。
- 每条 `Value`：dtype 合法（`E_DTYPE`）；shape 每维为 `int >= 0`（或统一实现为整数静态维；
  `verify` 对 symbol/字符串维 → `E_DYNAMIC_SHAPE`/`E_GRAPH`）；rank ≤ 8、numel ≤
  `MAX_NUMEL`（`E_LIMIT`）；const 长度与 dtype×shape 一致（`E_SHAPE_INFER`）。
- 每条 `Node`：op 必须在 `IR_OPS`（`E_UNSUPPORTED_OP`，带支持 op 列表/提示）；
  inputs/outputs 必须已定义/唯一（`E_SSA` / `E_GRAPH`）；`attrs` 必须可 JSON 序列化
  （`E_ATTR_VALUE`）；domain 仅 `""`/`ai.onnx`，或 `com.microsoft` 且 op 在白名单
  `COM_MICROSOFT_OPS = ("QLinearAdd", "QLinearGlobalAveragePool")`
  （`QLinearMatMul` 等规范 op 必须在默认域 `ai.onnx`）；其他自定义域 → `E_UNSUPPORTED_OP`。
- SSA：每个 value 至多一个定义者（graph input / const / 某 node 唯一输出），不能重复
  定义或被多个 node 输出重名（`E_SSA`）。
- 拓扑：node 只能使用 graph inputs、const 或**更早 node** 的输出；存在环 → 对环上每个
  node 报 `E_TOPOLOGY`（`node ... is part of a dependency cycle`）。`topo_sort()` 可把
  乱序节点稳定排序。
- `verify()` 不要求按序输入，但 `to_dict()/to_json()` 输出前会 `topo_sort()`。

### 2.4 诊断对象

```python
@dataclass(frozen=True)
class Diagnostic:
    code: str
    message: str
    node: Optional[str] = None
    op: Optional[str] = None
    hint: Optional[str] = None
    def to_dict(self) -> Dict[str, Any]: ...
    def __str__(self) -> str: ...   # "[E_SHAPE_INFER] node='n0' op=Conv ... (hint: ...)"

class XmnpuError(Exception):
    code: str; message: str; node: Optional[str]; op: Optional[str]; hint: Optional[str]
    diagnostics: List[Diagnostic]
    def format(self) -> str
    def to_dict(self) -> Dict[str, Any]      # {"error": {...}, "diagnostics": [...]}
    def to_json(self, indent: int = 2) -> str
    @classmethod
    def from_diagnostics(cls, diagnostics, message=None) -> "XmnpuError"
```

`Diagnostic.to_dict()` / `XmnpuError.to_dict()` 仅在字段非 `None` 时输出可选的
`node`/`op`/`hint` 键（2026-12-24 起；旧版会写 `null`）。`XmnpuError.code` 也可为
CLI/报告层错误码（如 `E_REPORT`、`E_INTERNAL` 等）；这些不属于下面 12 个 IR
diagnostic code 枚举，`DIAGNOSTIC_CODES` 保持不变。

`DIAGNOSTIC_CODES`（12 个）：

| code | 含义 |
|---|---|
| `E_UNSUPPORTED_OP` | op/domain 不在支持子集 |
| `E_UNSUPPORTED_OPSET` | ONNX opset 不在 13–17 或 IR opset 非法 |
| `E_DYNAMIC_SHAPE` | 动态维未绑定 / 形状参数非常量 / 运行期才知的维 |
| `E_SHAPE_INFER` | shape 推导失败、rank/通道不匹配、shape 覆盖非法、常量长度不符 |
| `E_DTYPE` | dtype 不支持或类型不匹配（含 zp/scale/weight dtype、BF16 等） |
| `E_ATTR_VALUE` | 属性缺失/类型错误/取值不支持/输出个数不符 |
| `E_LIMIT` | rank/numel/预算等静态上限 |
| `E_SSA` | 重复定义、消费未定义值、乱序/重名定义 |
| `E_TOPOLOGY` | 依赖环 |
| `E_GRAPH` | 畸形图（缺 output、空名、无定义输出等） |
| `E_MODEL_PARSE` | 读取/解析 ONNX/IR JSON 失败 |
| `E_LOWERING` | legacy P0 前端拒绝（非 P0 可 lowering op、旧前端限制等） |

---

## 3. Python API（供 CLI / 后续模块集成）

### 3.1 `xmnpu_ir`

```python
IR_VERSION: str; MIN_OPSET: int; MAX_OPSET: int; MAX_RANK: int; MAX_NUMEL: int
DTYPES: Dict[str, DTypeInfo]; DTYPE_ALIASES: Dict[str, str]
FLOAT_DTYPES, FP8_DTYPES, SIGNED_INT_DTYPES, UNSIGNED_INT_DTYPES, INT_DTYPES,
NUMERIC_DTYPES, ARITH_DTYPES, REAL_FLOAT_DTYPES: frozenset[str]
ONNX_ELEM_TO_DTYPE: Dict[int, str]; DTYPE_TO_ONNX_ELEM: Dict[str, int]

canonical_dtype(name: Any) -> Any
dtype_info(dtype: str) -> DTypeInfo
numpy_dtype(dtype: str) -> np.dtype
numel_of(shape: Sequence[int]) -> int
nbytes_of(dtype: str, shape: Sequence[int]) -> int
array_to_bytes(arr: Any, dtype: str) -> bytes
bytes_to_array(raw: bytes, dtype: str, shape: Sequence[int] = ()) -> np.ndarray

P0_LOWERABLE_OPS: tuple[str, ...]      # 15 个 legacy P0 前端可降级 op
REQUIRED_OPS: tuple[str, ...]          # 41 个任务要求覆盖 op
EXTRA_OPS: tuple[str, ...]             # 35 个附加 op（含 3 个 int8 QLinear*、FusedPointwise 与 ConvTranspose）
OP_CATEGORY: Dict[str, str]
IR_OPS: Dict[str, Dict[str, Any]]      # {"lowerable": bool, "category": str}
op_is_lowerable(op: str) -> bool

@dataclass
class Value:
    name: str; dtype: str; shape: Tuple[int, ...] = (); layout: Optional[str] = None
    const: Optional[bytes] = None; meta: Dict[str, Any] = field(default_factory=dict)
    def numel(self) -> int; def nbytes(self) -> int
    @property def is_const(self) -> bool
    def const_array(self) -> np.ndarray
    def to_dict(self) -> Dict[str, Any]
    @classmethod def from_dict(cls, d: Dict[str, Any]) -> "Value"

@dataclass
class Node:
    op: str; inputs: List[str]; outputs: List[str]; attrs: Dict[str, Any] = {}
    name: str = ""; domain: str = "ai.onnx"
    def to_dict(self) -> Dict[str, Any]
    @classmethod def from_dict(cls, d: Dict[str, Any]) -> "Node"

@dataclass
class Graph:
    name: str = "graph"; nodes: List[Node] = []; values: Dict[str, Value] = {}
    inputs: List[str] = []; outputs: List[str] = []; opset: int = 13
    metadata: Dict[str, Any] = {}; ir_version: str = "2.0"; doc_string: str = ""
    # builders
    def add_input(self, name, dtype, shape, layout=None, meta=None) -> Value
    def add_const(self, name, dtype, shape, data, layout=None, meta=None) -> Value  # data: array|bytes
    def add_value(self, name, dtype, shape, const=None, layout=None, meta=None) -> Value
    def add_output(self, name: str) -> None
    def add_node(self, op, inputs, outputs, attrs=None, name="", domain="ai.onnx") -> Node
    def value(self, name: str) -> Value
    def input_values(self) -> List[Value]
    def output_values(self) -> List[Value]
    # validation / serialization
    def topo_sort(self) -> "Graph"
    def verify(self, max_rank: int = MAX_RANK, max_numel: int = MAX_NUMEL) -> List[Diagnostic]
    def raise_if_invalid(self, max_rank: int = MAX_RANK, max_numel: int = MAX_NUMEL) -> None
    def to_dict(self) -> Dict[str, Any]
    def to_json(self, indent: Optional[int] = 2) -> str
    def save(self, path: str, indent: Optional[int] = 2) -> None
    @classmethod def from_dict(cls, obj, *, verify=True, max_rank=MAX_RANK, max_numel=MAX_NUMEL) -> "Graph"
    @classmethod def from_json(cls, data, *, verify=True, max_rank=MAX_RANK, max_numel=MAX_NUMEL) -> "Graph"
    @classmethod def load(cls, path, **kwargs) -> "Graph"
    def summary(self) -> Dict[str, Any]   # name/ir_version/opset/num_{inputs,outputs,values,consts,nodes}/ops
```

### 3.2 `xmnpu_onnx_importer`

```python
IMPORTER_VERSION = "2.0"
DEFAULT_FOLD_MAX_ELEMS = 1 << 20
IMPLEMENTED_OPS: frozenset[str]                 # 76 = 全部 IR_OPS（2026-12-24 加 ConvTranspose）
implemented_ops() -> List[str]

parse_shape_spec(shape: Any) -> Dict[str, Tuple[Optional[int], ...]]
# shape: None | {name: dims | "1x3x?x8"} | "x=1x3x224x224,y=..."（, 或 ; 分隔）
# dims 支持整数、? / -1 / None（unbound）
parse_default_dims(value: Any) -> Dict[str, int]
# value: None | {sym: int} | "batch=1,H=8"

class OnnxImporter:
    def __init__(self, *, shape=None, default_batch=None, default_dims=None,
                 fold_constants=True, max_rank=MAX_RANK, max_numel=MAX_NUMEL,
                 fold_max_elems=DEFAULT_FOLD_MAX_ELEMS, verify=True, seed=0)
    def import_source(self, source: Any) -> Graph   # path | bytes | ModelProto
    def import_model(self, model: Any, *, verify=None,
                     source_info: Optional[Dict[str, Any]] = None) -> Graph  # ModelProto|bytes

import_onnx(source: Any, *, shape=None, default_batch=None, default_dims=None,
            fold_constants=True, fold_max_elems=DEFAULT_FOLD_MAX_ELEMS,
            max_rank=MAX_RANK, max_numel=MAX_NUMEL, verify=True, seed=0) -> Graph

lowerable_diagnostics(graph: Graph) -> List[Diagnostic]
assert_lowerable(graph: Graph) -> None
to_legacy_ir(graph: Graph, *, onnx_source: Any = None,
             input_hex: Optional[Dict[str, str]] = None) -> Dict[str, Any]
```

`import_onnx` 输入：`str`/`PathLike`（文件路径，读不到 → `E_MODEL_PARSE`）、原始
`bytes`、`onnx.ModelProto`。返回已 `verify()` 的 `Graph`；失败抛 `XmnpuError`。

### 3.3 CLI 入口（P0 骨架，可由 `xmnpu_compile` 直接调用或复用）

```bash
tools/mlvenv/bin/python tools/xmnpu_onnx_importer.py --onnx model.onnx \
  [--out ir.json] [--shape x=1x3x224x224] [--default-dims H=8,W=4] \
  [--default-batch 1] [--fold-max-elems 1048576] [--no-fold] [--no-verify] \
  [--require-lowerable]
```

退出码 0 成功；`XmnpuError` → stderr 打印结构化单行诊断、退出码 2；成功时向 stdout 打印
JSON 摘要（graph/opset/inputs/outputs/nodes/values/constants/fold/out）。`--out` 写完整
IR v2 JSON（等价 `graph.to_json()`）。`--require-lowerable` 在写输出前调用
`assert_lowerable()`，非 P0 可 lowering 图报 `E_LOWERING`。

---

## 4. ONNX importer v2 覆盖

opset 13–17（模型有多个 default-domain opset 且冲突 → `E_MODEL_PARSE`；`com.microsoft`
域的 `QLinearAdd`/`QLinearGlobalAveragePool` 必须同时声明 `com.microsoft` 的 opset_import
（否则 `E_UNSUPPORTED_OPSET`），未声明或非白名单的自定义域 op 仍 → `E_UNSUPPORTED_OP`；
opset 12/18/19 等 → `E_UNSUPPORTED_OPSET`）。`CastLike` 也接受（折叠/分解为 `Cast`，
不作为 IR op 暴露），`Dropout` 是 `inference` 语义并有训练/seed 诊断。

### 4.1 覆盖算子（76 个 IR op，全部在 `IMPLEMENTED_OPS`）

| 类别 | 算子 |
|---|---|
| elementwise | `Add Sub Mul Div Min Max Pow Neg Abs Sqrt Exp Log Sin Cos Round Ceil Floor Sign Reciprocal Where Clip` |
| activation | `Relu LeakyRelu Elu Selu Sigmoid Tanh HardSigmoid HardSwish Softplus Softmax` |
| conv | `Conv ConvTranspose QLinearConv` |
| matmul | `MatMul Gemm` |
| movement | `Identity Reshape Flatten Transpose Concat Split Squeeze Unsqueeze Slice Gather Pad Cast Expand Tile DepthToSpace SpaceToDepth Dropout` |
| pool | `MaxPool AveragePool GlobalAveragePool GlobalMaxPool` |
| norm | `BatchNormalization InstanceNormalization LRN` |
| reduce | `ReduceMean ReduceMax ReduceMin ReduceSum ReduceProd` |
| quant | `QuantizeLinear DequantizeLinear QLinearConv QLinearMatMul QLinearAdd QLinearGlobalAveragePool` |
| resize | `Resize Upsample`（nearest/linear/cubic 属性记录于 IR attrs；float16/32 等） |
| const/shape | `Constant Shape ConstantOfShape` |

> 另有 IR 内部 op `FusedPointwise`（由 `xmnpu_passes.optimize_graph` 产生、在 lowering 前由
> `expand_fused` 还原，`lowerable=False`），importer 对其 ONNX 输入抛 `E_UNSUPPORTED_OP`。
> `QLinear*` 中 `QLinearConv` 为 `ai.onnx` 规范 op（已在表内），`QLinearMatMul` 为规范
> 默认域 op，`QLinearAdd`/`QLinearGlobalAveragePool` 为 `com.microsoft` 域白名单 op。

#### 4.1.1 int8 量化算子（QLinearMatMul / QLinearAdd / QLinearGlobalAveragePool）

- `QLinearMatMul`（默认域，8 输入 `A,a_scale,a_zero_point,B,b_scale,b_zero_point,
  y_scale,y_zero_point`）：A/B 为 `u8`/`i8`（可混合），scale 为 `f32`（有限且 >0），
  zero_point 与对应输入同 dtype；输出 dtype = `y_zero_point` dtype；shape 按 MatMul
  含 1-D/批广播。a 侧 aux 形状允许 scalar、1 元素、`[M]` 或 `(..., M, 1)`；b 侧允许
  scalar、1 元素、`[N]` 或 `(..., 1, N)`，且 `a_scale` 与 `a_zero_point` 同形、
  `b_scale` 与 `b_zero_point` 同形，`y_scale`/`y_zero_point` 必须 scalar/1 元素（否则
  `E_SHAPE_INFER`）。折叠语义按 ONNX 参考：int32 累加（减去 zero_point）→
  `rint(acc * (a_scale*b_scale/y_scale))` → **再加 y_zero_point** → 饱和到输出 dtype
  （与 `onnx.reference.ReferenceEvaluator` 位一致；注意 ORT 1.32 QLinearMatMul 仅接受
  scalar zp，不接受 per-row/col）。非标量常量 aux 也可折叠（参考实现虽拒绝 flat
  `[M]`/`[N]`，我方允许）。
- `QLinearAdd`（`com.microsoft` 域，8 输入）：A/B 为 `u8`/`i8`，按 NumPy 广播到输出
  shape；aux（scale/zp）形状必须可广播到输出 shape（a_scale/a_zp 等）；scale f32>0；
  zp 同输入 dtype / C_zp 决定输出 dtype。折叠语义按 ORT 1.32 实测：float32 反量化
  `a_q=(A-A_zp)*A_scale`、`b_q=(B-B_zp)*B_scale` → `rint((a_q+b_q)/C_scale + C_zp)` →
  饱和。A/B/aux 为常量时折叠；**注意** ORT 对 1-D B 广播实现有差异（用 `(1,N)`），我方
  按 NumPy 规则支持 1-D 广播。
- `QLinearGlobalAveragePool`（`com.microsoft` 域，5 输入 `X,x_scale,x_zero_point,y_scale,
  y_zero_point` + attr `channels_last`）：X 为 `u8`/`i8`，aux 必须 scalar/1 元素（否则
  `E_SHAPE_INFER`）；`channels_last=0` 输入 rank 3..5：NCHW 语义对 C 之后所有空间轴
  求均值 → `[N,C,1,...]`；`channels_last=1`：仅 rank 4 NHWC → `[N,1,1,C]`；输出 dtype =
  `y_zero_point` dtype。折叠按 ORT 语义：`rint(mean((X - x_zp)*x_scale) / y_scale) +
  y_zp` 再饱和。**边界**：在恰好 `.5` 的 tie（如采样均值使比值精确 7.5）ORT 1.32 输出
  7 而 `rint`（RNE）给出 8，二者差 1；我们按 ONNX 参考 RNE 语义实现（测试改用非 tie
  随机种子；已有探针记录该差异）。`channels_last` 非 0/1 或 rank 不合法 →
  `E_UNSUPPORTED_OP` / `E_ATTR_VALUE`。
- `MaxPool` 放宽到 `u8`/`i8`（常量折叠逐元素最大值）；`AveragePool` 仍仅 float。
- 量化算子不在 `P0_LOWERABLE_OPS`（`lowerable=False`, category `quant`），由 P1 的 int8
  lowering/内核路径消费；`QLinearConv` 的参考语义（先加 y_zp 再 rint）与 ORT QLinearConv
  的 int16 成对饱和 bug 不同，int8 对拍应使用 ONNX ReferenceEvaluator 或直接 int32 公式。

- 41 个 `REQUIRED_OPS` 全部覆盖（`REQUIRED_OPS ⊆ IMPLEMENTED_OPS`）；`P0_LOWERABLE_OPS`
  为 15 个：`Add Sub Mul Min Max Relu Neg Abs Identity QuantizeLinear DequantizeLinear
  Conv QLinearConv Gather Slice`。
- 每个 handler 用 `check_attrs()` 白名单校验属性；不支持的属性/取值 → `E_ATTR_VALUE`
  （hint 列出该 op 支持的属性）。多输出节点只允许 `Split`（变长）以及部分可选空输出；
  `MaxPool` 的 Indices 第二输出、`BatchNormalization` 训练输出、`Dropout` 非 inference
  等 → `E_ATTR_VALUE` / `E_GRAPH`。
- `Conv/QLinearConv` 属性：`auto_pad (NOTSET/SAME_UPPER/SAME_LOWER)、pads、strides、
  dilations、group、kernel_shape`；`QLinearConv` 输入 `(x,x_scale,x_zero_point,w,
  w_scale,w_zero_point,y_scale,y_zero_point[,B])`，支持 per-tensor scale 与 int32 bias。
- `QuantizeLinear/DequantizeLinear`：x 允许 `f32/f16`（或者量化输入 `u8/i8`），
  `zero_point` 必须 `u8/i8`（int32 zp 在 v1 之外 → `E_DTYPE`），支持 `axis` per-axis
  scale（1-D scale 长度须等于该轴维，zp 同 axis）；`QuantizeLinear` 舍入为 round-half-
  to-even + saturate，`DequantizeLinear` 线性反量化。

### 4.2 shape/type 推导规则（要点）

- 全图静态：graph input 的 dim 必须可解析为静态正整数（`dim_value >= 1` 或由绑定得到
  静态值）；symbolic dim 带 `dim_param` 必须经 `shape`/`default_dims`/`default_batch`
  绑定，否则 `E_DYNAMIC_SHAPE`。`shape` 覆盖的未给维度（None/`?`）回退到声明维/默认绑定；
  未知输入名、rank 不符、非正维 → `E_SHAPE_INFER`。
- 标量（rank 0）在 elementwise/Where/Clip 等中被接受；`Concat` 要求 rank 一致与
  `axis` 合法；`Transpose.perm` 必须为 0..rank-1 的排列；`Reshape` 支持 0（copy）与至多
  一个 -1，按 numel 推断，元组长度为 1-D int64 常量（可来自 initializer/折叠）；常量
  shape/axes 参数（Reshape/Expand/Tile/Split/Squeeze/Unsqueeze/Slice/Pad/Reduce 等）
  必须能在导入期得到常量，否则 `E_DYNAMIC_SHAPE`。
- `Flatten` 语义同 ONNX：`axis` 在 `[-r, r]`，负值取 `axis + r`（`[-1]` 在 `[2,3,4]` 上
  → `[6,4]`）。
- `Gather`：沿 `axis` 用 indices 形状替换该轴（indices 须为 `i32/i64`）；折叠时用
  `np.take` 语义（支持负索引），越界常量索引会跳过折叠并保留节点。
- `Slice`：支持 opset 13 输入形式（data, starts, ends[, axes[, steps]]）与 opset 10
  属性形式；负 start/end 按 ONNX 语义加 dim 后 clamp；负 step 时结束值 clamp 到 -1
  （即 exclusive，与 ORT 一致，测试覆盖 `ends=-4` → 3 个元素）。
- `Split`：opset 13 的 `split` 属性或 opset 13 第二输入 split；支持不等长切分与
  `num_outputs`（均分）校验；输出数不匹配 → `E_SHAPE_INFER`/`E_ATTR_VALUE`。
- `Pad`：支持 opset 13 输入形式 `(data, pads[, constant_value])` 与旧属性形式
  （`pads`/`value`）；`pads` 长度 `2*rank`（`[begin..., end...]`），负 pads（裁剪）与
  opset 18+ 的 `axes` 输入报 `E_ATTR_VALUE`；`mode` 支持 `constant/reflect/edge`。
- `Pool`：`kernel_shape/strides/pads/ceil_mode/auto_pad(SAME_UPPER/SAME_LOWER)`；
  `AveragePool.count_include_pad`；`ceil_mode=1` 时按 ONNX 输出维公式（含 ceil）。
- `Conv`：输出 `floor((in + pad_b + pad_e - dilation*(k-1) - 1)/stride) + 1`
  （非 auto_pad；auto_pad 先算 pads），校验 `C_in % group == 0`、group 卷积权重形状
  `[M, C_in/group, kH, kW]`、输出通道 `M`。`QLinearConv` 同规则且 `x` 为 `u8/i8`。
- `BatchNormalization`（inference）、`InstanceNormalization`、`LRN` 推导 shape 与输入一致；
  `Gemm` 支持 `alpha/beta/transA/transB`；`MatMul` 支持广播 batch 维。
- `Resize`：输入 `(X, roi, scales, sizes)` 的 opset 13–17 子集；`mode`
  `nearest/linear/cubic`、`coordinate_transformation_mode` 支持
  `half_pixel/align_corners/asymmetric/pytorch_half_pixel/tf_half_pixel_size/...`
  （`tf_crop_and_resize` 不支持 → `E_ATTR_VALUE`），`nearest_mode` 白名单，`axes/
  antialias/keep_aspect_ratio_policy`（opset 18+）→ `E_ATTR_VALUE` 说明需 opset<=17；
  `scales` 与 `sizes` 必须二选一，输出按 scales 推导（`floor(in*scale)`，与 ONNX Resize
  `output_dimension = floor(input_dimension * scale)` 一致）或按 `sizes` 常量给出。
- `Upsample`（弃用 op，兼容旧导出）：`scales` 输入或属性，`mode` nearest/linear，
  输出 `floor(in*scale)`。
- 输出 `ValueInfo` 校验：声明的 dtype 必须与推导 dtype 一致（`E_DTYPE`），声明 shape
  若非空必须与推导 shape 一致（`E_SHAPE_INFER`）；symbolic output dim 只要 rank 一致即
  接受（以推导的静态 shape 为准）。声明 `tensor_type.elem_type` 为 0（未指定）则跳过
  dtype 检查。
- `Constant` 节点：`value`、`value_float`、`value_int`、`value_floats`、`value_ints`、
  `sparse_value` 等按 ONNX 语义解析（sparse 不支持）；产物作为 const 进入 IR。

### 4.3 动态维绑定

```python
import_onnx("m.onnx", shape={"x": [1, 3, 224, 224]})          # 直接给全静态 shape
import_onnx("m.onnx", shape="x=1x3x224x224")                  # CLI 风格
import_onnx("m.onnx", default_batch=1, default_dims={"H": 8}) # 按符号名绑定
```

- `shape` 覆盖优先；`None`/`?`/`-1` 表示该维“不覆盖”，回退声明静态维或默认绑定。
- `default_batch` 等价于 `default_dims["batch"]`（只绑定符号名恰为 `batch` 的维）。
- 参数 `seed` 仅记录到 metadata 并保证确定性行为，importer 本身不做随机数生成。
- 例：`x` 声明 `["batch", 3, "H", "W"]`，`shape={"x":[1,None,8,8]}, default_dims={"W":4}`
  → `(1,3,8,8)`。

### 4.4 广播与常量折叠

- elementwise 二元/多元与 `Where` 使用 NumPy 风格广播（右对齐，维为 1 可扩展，缺失维
  视为 1）；rank 0 标量参与广播；不兼容 → `E_SHAPE_INFER`。`E_SHAPE_INFER` 中对广播
  失败会列出两个形状。
- 折叠：`initializer` 全部成为 const Value（不被当 graph input，除非同时在 graph.input
  声明则作为带 const 的 input？——当前实现：initializer 名称若也在 graph.input 中，
  视为常量输入绑定处理，详见代码 `_bind_inputs`）。`Constant` 节点直接物化为 const。
- 节点 fold 回调仅在**所有输入均为常量**且 `fold_constants=True` 时执行；成功则将
  输出写为 const Value 并移除该节点；失败/超预算则保留节点（若所有输入常量且保留，
  在 `metadata.fold.skipped_*` 记数，`notes` 记录原因）。
- **结构性折叠**：`Shape` 与 `ConstantOfShape`（及 `Reshape` 中 shape 参数若来自常量）
  属 `fold_always`，即使 `fold_constants=False` 也会在输入为常量时折叠（保证静态
  shape 计算可用）。
- 预算：`fold_max_elems`（默认 1,048,576）限制**单节点输出元素数之和**，超过则跳过
  折叠（`skipped_size`），不是全局预算。
- 跳过安全策略：浮点折叠对 NaN/Inf 保守（`skipped_unsafe`）；`QuantizeLinear/
  DequantizeLinear/QLinearConv` 在 `fold_constants=True` 且输入常量时折叠，数值按
  int/float 参考实现与 ORT 逐位一致（量化用 round-half-to-even）；`QLinearMatMul/
  QLinearAdd/QLinearGlobalAveragePool` 在输入及 aux 全为常量时按 §4.1.1 语义折叠
  （`QLinearMatMul` 对拍 ReferenceEvaluator，`QLinearAdd`/`QLinearGlobalAveragePool`
  对拍 ORT 1.32；`QLinearGlobalAveragePool` exact-tie 例外见 §4.1.1）。
- `metadata["fold"]` 字段：`enabled, max_elems, constant_nodes, folded_nodes,
  folded_ops, skipped_disabled, skipped_size, skipped_unsafe`。
- 默认 `fold_constants=True`；`fold_constants=False` 时只折 `Shape/ConstantOfShape`
  等结构节点，便于调试/回归“未折叠 IR”。

### 4.5 metadata

importer 附加在 `graph.metadata`：

```
importer: "xmnpu-onnx-importer"; importer_version: "2.0"; opset: 13|...|17; ir: "2.0"
seed: int                       # 记录传入 seed（默认 0）
source: {kind: "file"|"bytes"|"model", path?, size_bytes, bytes_sha256}
inputs:  [{name, dtype, shape, shape_sources:[{axis,source,dim|symbol}]}]
outputs: [{name, dtype, shape}]
bindings: {shape: {name: [dims...]}, default_dims: {...}}
fold: {...}; stats: {...}; notes: [...]
```

- 确定性：同一字节流重复导入、bytes vs ModelProto 导入（除 `source.kind` 外）产生
  完全相同的节点名/顺序/JSON；节点重名自动加 `_1` 后缀并记 `renamed_nodes`；未命名
  节点名为 `"<Op>_<原始节点下标>"`（如 `Flatten_3`）。
- 输入生成规则（供 golden/CLI 后续使用，不由 importer 生成）：测试与参考管线使用
  `np.random.default_rng(seed)` 生成输入，dtype/shape 取自 `graph.metadata["inputs"]`；
  浮点随机用标准正态/均匀（按用例声明），量化模型按 u8/i8 范围生成。IR metadata 保存
  `seed` 与 dtype/shape 供上层 golden 工具复现。

---

## 5. Legacy P0 前端桥接

`to_legacy_ir(graph, *, onnx_source=None, input_hex=None)`：

1. `assert_lowerable(graph)` 先检查所有节点 op 是否属于 `P0_LOWERABLE_OPS`；不是则抛
   `XmnpuError(E_LOWERING, diagnostics=[每节点...])`，不进入旧前端。
2. 定位原始 ONNX：`onnx_source`（bytes 或路径）优先；否则取
   `graph.metadata["source"]["path"]`；都没有（例如 bytes 导入且未传源）→ `E_LOWERING`。
3. 用旧解析器 `xmnpu_onnx_min.parse_model(raw)` + `Frontend(g, in_n, input_hex).run()`
   得到 legacy IR dict（`{"inputs":..., "nodes":..., "outputs":...}`）；把 IR v2 静态化
   后的输入 shape 写入 `g["input_dims"]`；旧前端的任何 `SystemExit/Exception`/`XmnpuError`
   包装为 `E_LOWERING`（诊断信息含旧前端原始文案，节点/op 字段尽量保留）。
4. 这样 CLI/lead 可以在 `--require-lowerable` 下确认 P0 可降级，然后沿用现有图编译器
   `xmnpu_graph_compiler.py` 流程（未修改旧文件）。

已知旧前端限制（IR v2 接受但桥接会 `E_LOWERING`）：Conv `C=1`（旧 convSplitHW 不支持）、
仅 `f16` Conv/weights、旧前端支持子集外的形状/属性/多输出等；`legacy` 仅支持 15 个
P0 op，其他 60 个 op 属于后续 P1/P2 lowering 范围。

---

## 6. 限制与未解决项

- v1 范围外：训练/反向、控制流（If/Loop/Scan）、动态 shape（运行期可变）、多 NPU 并行、
  白名单以外的自定义域 op（除 `com.microsoft.QLinearAdd/QLinearGlobalAveragePool` 外的
  自定义域/未声明域仍 → `E_UNSUPPORTED_OP`）、sparse tensor、
  bfloat16/fp8 ONNX 类型以外扩展（IR 支持 fp8/fp8e5m2 存储，但数值折叠仅覆盖现有
  测试用例涉及的 f32/f16/u8/i8 等）。
- 动态 shape 参数只支持常量（initializer/Constant/折叠得到）；来自运行时输入的 shape
  参数报 `E_DYNAMIC_SHAPE`。
- `Resize` 数值折叠未实现（默认仅推导 shape，节点保留在 IR）；`Upsample` 同。需要 P2
  后端提供降级。`cubic` 模式允许属性记录但不折叠。
- 折叠对量化只覆盖 per-tensor 与 per-axis 的常见 dtype/属性组合；若遇到未覆盖组合，
  节点会保留（而非错误折叠），并由后续 lowering 决定。
- `models/prepared` 18 个模型中 17 个可导入（含 `mobilenetv2_int8` 69 节点、
  `shufflenetv2_int8` 189 节点；QLinear* + com.microsoft 域通过验证），仅 `tinyyolov3`
  仍为已知 v1 范围外 → `E_ATTR_VALUE`（If/Loop 控制流）；均为结构化诊断非崩溃。
  `models/onnx` 原始下载模型为 opset 7–12，报 `E_UNSUPPORTED_OPSET`（需用 prepared 的
  opset 13 版本）。
- IR 层没有运行时执行器：本任务只做导入/校验/JSON，不做数值 `interpret`；语义测试通过
  onnxruntime 对照常量折叠结果完成。
- `IF`/`Loop` 等控制流 op 明确不支持；`CastLike` 未列入 `IR_OPS`（作为 importer 兼容
  输入分解为 `Cast`），若下游需要独立 `CastLike` 节点需另立任务。

---

## 7. 测试与结果

命令：

```bash
tools/mlvenv/bin/python tools/test_xmnpu_ir.py          # 全部
tools/mlvenv/bin/python tools/test_xmnpu_ir.py -k conv  # 过滤
```

当前结果（2026-12-22，`tools/mlvenv/bin/python`）：

```
34/34 passed in 5.81s, 0 failed
imported 17/18 prepared models in 1.44s;
fails: [('tinyyolov3','E_ATTR_VALUE')]
```

测试覆盖（34 个 case）：IR 模型/JSON round-trip/topo 确定性/verify 各错误码/const 编解码；
shape 表（Conv/QLinearConv/Gemm/MatMul/Transpose/Concat/Pad/Pool/Reduce/Softmax/Reshape/
Flatten/Split/Unsqueeze/Broadcast/ConstantOfShape 等）；动态维（`--shape`/default_batch/
default_dims/未知名/非正维/冲突绑定）；常量折叠语义与 ORT 对比（逐点、广播、Conv、
QLinearConv、Pool、Norm、Reduce、Where、Slice、Gather、QDQ、Cast 等，含 per-axis 与
负步长 Slice）；错误诊断（不支持 op/域、opset、属性、dtype、shape 不匹配、SSA 未定义/
重复定义、控制流、模型解析错误、限制）；lowerable gate + legacy 桥接（Add/Conv f16
成功，Softmax/C=1 失败诊断，bytes 无源报错）；metadata/确定性；`models/prepared` 真实
模型导入；int8 量化算子（QLinearMatMul/QLinearAdd/QLinearGlobalAveragePool 形状/类型/
折叠对拍 ReferenceEvaluator 与 ORT/canonical 域校验/错误诊断、MaxPool u8 与 AveragePool
仍 E_DTYPE、IR 手工 domain verify、FusedPointwise 拒绝导入）；CLI 冒烟。

---

## 8. 示例

```python
import sys
sys.path.insert(0, "tools")
from xmnpu_onnx_importer import import_onnx, to_legacy_ir, lowerable_diagnostics
from xmnpu_ir import Graph

g = import_onnx("models/prepared/resnet18_v2.onnx", seed=0)
print(g.summary())
print(g.metadata["inputs"][0], g.metadata["outputs"][0])
assert g.verify() == []
g.save("/tmp/resnet18.ir.json")
g2 = Graph.load("/tmp/resnet18.ir.json")
assert g2.to_json() == g.to_json()

# 有非 P0 可降级算子时：
diags = lowerable_diagnostics(g)
if diags:
    print([d.code for d in diags], diags[0].op, diags[0].node)

# 仅当 15 个 P0 op 以内（示例：构造 f16 Add 图后）：
# legacy = to_legacy_ir(g, onnx_source="...")
```

```bash
# CLI：导出 IR JSON 并检查可降级性
tools/mlvenv/bin/python tools/xmnpu_onnx_importer.py \
  --onnx models/prepared/mobilenetv2.onnx --out /tmp/mbv2.ir.json --require-lowerable
```
