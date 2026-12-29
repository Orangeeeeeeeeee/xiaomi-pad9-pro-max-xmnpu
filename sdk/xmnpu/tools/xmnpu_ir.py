#!/usr/bin/env python3
"""xmnpu Graph IR v2 for the Xuandie O3 xmnpu universal compiler (P0).

Pure-Python (stdlib + optional numpy for const helpers) in-memory graph IR:
  Value = {name, dtype, shape, layout?, const?, meta?}
  Node  = {op, inputs, outputs, attrs, name, domain}
  Graph = {inputs, outputs, values, nodes, opset, metadata}

Properties:
  * single static graph, SSA (each value defined exactly once), static integer
    shapes, acyclic node dependencies, deterministic topological order;
  * supported dtypes: f32/f16/f64, i8/u8/i16/u16/i32/u32/i64/u64, bool,
    fp8 (E4M3FN), fp8e5m2;
  * constants are raw little-endian bytes (hex in JSON);
  * structured diagnostics: Diagnostic(code, message, node, op, hint) and
    XmnpuError carrying code/message/node/op/hint/diagnostics;
  * deterministic JSON round-trip (to_json/from_json).

See notes/xmnpu-ir-v2.md for design, op coverage and API details.
"""
from __future__ import annotations

import copy
import heapq
import json
import math
import os
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

IR_VERSION = "2.0"
MIN_OPSET = 13
MAX_OPSET = 17
MAX_RANK = 8
MAX_NUMEL = 2 ** 31 - 1

# ---------------------------------------------------------------------------
# Dtypes
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DTypeInfo:
    name: str
    itemsize: int
    kind: str  # float | int | uint | bool


DTYPES: Dict[str, DTypeInfo] = {
    "f32": DTypeInfo("f32", 4, "float"),
    "f16": DTypeInfo("f16", 2, "float"),
    "f64": DTypeInfo("f64", 8, "float"),
    "i8": DTypeInfo("i8", 1, "int"),
    "u8": DTypeInfo("u8", 1, "uint"),
    "i16": DTypeInfo("i16", 2, "int"),
    "u16": DTypeInfo("u16", 2, "uint"),
    "i32": DTypeInfo("i32", 4, "int"),
    "u32": DTypeInfo("u32", 4, "uint"),
    "i64": DTypeInfo("i64", 8, "int"),
    "u64": DTypeInfo("u64", 8, "uint"),
    "bool": DTypeInfo("bool", 1, "bool"),
    "fp8": DTypeInfo("fp8", 1, "float"),
    "fp8e5m2": DTypeInfo("fp8e5m2", 1, "float"),
}

DTYPE_ALIASES: Dict[str, str] = {
    "float32": "f32",
    "float": "f32",
    "float16": "f16",
    "half": "f16",
    "float64": "f64",
    "double": "f64",
    "int8": "i8",
    "uint8": "u8",
    "int16": "i16",
    "uint16": "u16",
    "int32": "i32",
    "uint32": "u32",
    "int64": "i64",
    "uint64": "u64",
    "i1": "bool",
    "f8": "fp8",
    "fp8e4m3fn": "fp8",
    "float8": "fp8",
    "float8e4m3fn": "fp8",
    "float8_e4m3fn": "fp8",
    "float8e5m2": "fp8e5m2",
    "float8_e5m2": "fp8e5m2",
}

FLOAT_DTYPES = frozenset(("f32", "f16", "f64"))
FP8_DTYPES = frozenset(("fp8", "fp8e5m2"))
SIGNED_INT_DTYPES = frozenset(("i8", "i16", "i32", "i64"))
UNSIGNED_INT_DTYPES = frozenset(("u8", "u16", "u32", "u64"))
INT_DTYPES = SIGNED_INT_DTYPES | UNSIGNED_INT_DTYPES
NUMERIC_DTYPES = FLOAT_DTYPES | INT_DTYPES | FP8_DTYPES
ARITH_DTYPES = FLOAT_DTYPES | INT_DTYPES  # non-fp8 arithmetic
REAL_FLOAT_DTYPES = FLOAT_DTYPES  # excludes fp8 for compute ops
# CumSum host MVP supported input dtypes: ONNX CumSum T constraint
# (uint32/uint64/int32/int64/float16/float/double/bfloat16) intersected with
# the IR dtype registry. bfloat16 is part of ONNX T but absent from DTYPES,
# so it is honestly rejected (E_DTYPE) instead of silently accepted.
CUMSUM_DTYPES: frozenset = frozenset(("f32", "f16", "f64", "i32", "i64", "u32", "u64"))

# ONNX Range (opset 13-17) type T intersected with the IR dtype subset.
# The schema's T enumerates {float, double, int16, int32, int64}; float16 is not
# listed, but the ONNX checker accepts float16 Range inputs and onnx.reference
# computes them (float64 intermediate -> cast back to the input dtype), so f16 is
# supported here with reference-matching semantics. bf16/complex are outside the
# IR dtype set and rejected with a clear E_DTYPE by the importer.
RANGE_DTYPES: frozenset = frozenset(("f32", "f64", "f16", "i16", "i32", "i64"))

# ONNX TensorProto.DataType -> IR dtype name (None = unsupported)
ONNX_ELEM_TO_DTYPE: Dict[int, str] = {
    1: "f32",
    2: "u8",
    3: "i8",
    4: "u16",
    5: "i16",
    6: "i32",
    7: "i64",
    9: "bool",
    10: "f16",
    11: "f64",
    12: "u32",
    13: "u64",
    17: "fp8",
    18: "fp8e5m2",
}
DTYPE_TO_ONNX_ELEM: Dict[str, int] = {v: k for k, v in ONNX_ELEM_TO_DTYPE.items()}


def canonical_dtype(name: Any) -> Any:
    """Lower-case / alias-normalise a dtype name; unknown values pass through."""
    if not isinstance(name, str):
        return name
    key = name.strip().lower()
    key = DTYPE_ALIASES.get(key, key)
    if key in DTYPES:
        return key
    return key


def dtype_info(dtype: str) -> DTypeInfo:
    key = canonical_dtype(dtype)
    if key not in DTYPES:
        raise KeyError(dtype)
    return DTYPES[key]


def numpy_dtype(dtype: str):
    """Return a numpy dtype (ml_dtypes for fp8 variants)."""
    import numpy as np

    key = canonical_dtype(dtype)
    if key == "f32":
        return np.dtype("float32")
    if key == "f16":
        return np.dtype("float16")
    if key == "f64":
        return np.dtype("float64")
    if key == "i8":
        return np.dtype("int8")
    if key == "u8":
        return np.dtype("uint8")
    if key == "i16":
        return np.dtype("int16")
    if key == "u16":
        return np.dtype("uint16")
    if key == "i32":
        return np.dtype("int32")
    if key == "u32":
        return np.dtype("uint32")
    if key == "i64":
        return np.dtype("int64")
    if key == "u64":
        return np.dtype("uint64")
    if key == "bool":
        return np.dtype("bool")
    if key in FP8_DTYPES:
        try:
            import ml_dtypes  # type: ignore
        except Exception as exc:  # pragma: no cover - ml_dtypes is in mlvenv
            raise XmnpuError(
                "E_DTYPE",
                "fp8 constant handling requires ml_dtypes (%s)" % (exc,),
                hint="pip install ml_dtypes into the mlvenv",
            )
        return np.dtype(ml_dtypes.float8_e4m3fn if key == "fp8" else ml_dtypes.float8_e5m2)
    raise XmnpuError("E_DTYPE", "unsupported dtype %r" % (dtype,),
                     hint="supported: " + ", ".join(DTYPES))


def array_to_bytes(arr: Any, dtype: str) -> bytes:
    """Encode a python list / numpy array as raw little-endian bytes."""
    import numpy as np

    arr = np.asarray(arr)
    key = canonical_dtype(dtype)
    if key in ("bool",):
        return np.asarray(arr).astype(np.bool_).tobytes()
    if key in ("i8", "u8", "i16", "u16", "i32", "u32", "i64", "u64"):
        # integer arrays: cast via the exact target dtype (wrap-around semantics)
        return arr.astype(numpy_dtype(key)).tobytes()
    return arr.astype(numpy_dtype(key)).tobytes()


def bytes_to_array(raw: bytes, dtype: str, shape: Sequence[int] = ()):
    """Decode raw little-endian const bytes into a numpy array of `shape`."""
    import numpy as np

    key = canonical_dtype(dtype)
    if key in FP8_DTYPES:
        arr = np.frombuffer(raw, dtype=numpy_dtype(key)).copy()
    elif key == "bool":
        arr = np.frombuffer(raw, dtype=np.uint8).astype(np.bool_).copy()
    else:
        arr = np.frombuffer(raw, dtype=numpy_dtype(key)).copy()
    return arr.reshape(tuple(int(d) for d in shape))


def numel_of(shape: Sequence[int]) -> int:
    n = 1
    for d in shape:
        n *= int(d)
    return n


def nbytes_of(dtype: str, shape: Sequence[int]) -> int:
    return numel_of(shape) * dtype_info(dtype).itemsize


# ---------------------------------------------------------------------------
# Host reference semantics for P1 MVP ops (Range / OneHot)
# ---------------------------------------------------------------------------

def range_host(start, limit, delta, dtype):
    """ONNX Range (opset 13-17) reference semantics on the host.

    Mirrors ``onnx.reference.ops.op_range``: ``np.arange(start, limit, delta)``
    is computed with Python scalars (integer arithmetic for integer dtypes ->
    int64 intermediate, float arithmetic for float dtypes -> float64
    intermediate) and then cast to ``dtype``.  ``delta`` must be non-zero;
    callers validate.  ``start``/``limit``/``delta`` are scalars (Python
    int/float or 0-d/1-element arrays).  ``dtype`` may be an IR dtype name or a
    numpy dtype.
    """
    import numpy as np

    dt = numpy_dtype(dtype) if isinstance(dtype, str) else np.dtype(dtype)
    if np.issubdtype(dt, np.floating):
        arr = np.arange(float(start), float(limit), float(delta))
    else:
        arr = np.arange(int(start), int(limit), int(delta))
    return arr.astype(dt)


def range_length(start, limit, delta, dtype) -> Optional[int]:
    """Analytic output length of ONNX Range, matching ``np.arange`` exactly.

    Exact integer arithmetic for integer dtypes; ``ceil((limit-start)/delta)``
    for float dtypes (verified against ``np.arange`` on thousands of cases).
    Returns ``None`` when ``delta == 0``.  Callers must guard against huge
    lengths (e.g. ``max_numel``) BEFORE allocating via :func:`range_host`.
    """
    if delta == 0:
        return None
    key = canonical_dtype(dtype) if isinstance(dtype, str) else dtype
    if isinstance(key, str) and key in FLOAT_DTYPES:
        span = limit - start
        n = span / delta
        if n <= 0:
            return 0
        return int(math.ceil(n))
    # integer dtypes: exact integer arithmetic
    if delta > 0:
        a = limit - start
        return 0 if a <= 0 else (a + delta - 1) // delta
    a = start - limit
    d = -delta
    return 0 if a <= 0 else (a + d - 1) // d


def onehot_host(indices, depth, values, axis=-1):
    """ONNX OneHot (opset 16-17) reference semantics on the host.

    Mirrors ``onnx.reference.ops.op_one_hot``: negative in-range indices are
    wrapped (``+depth``); indices still out of range after wrapping (<0 or
    >=depth) match no depth position and receive ``off_value`` everywhere.
    ``axis`` is normalised as in the reference (``axis < 0 -> axis + rank + 1``).
    Output dtype equals ``values.dtype``.  ``values`` must be a 1-D array of
    length 2 ``[off, on]``; ``depth`` a positive integer.
    """
    import numpy as np

    indices = np.asarray(indices)
    values = np.asarray(values)
    rank = indices.ndim
    if axis < 0:
        axis += rank + 1
    depth_range = np.arange(depth)
    ls = indices.shape[0:axis]
    rs = indices.shape[axis:rank]
    new_shape = (1,) * len(ls) + depth_range.shape + (1,) * len(rs)
    targets = np.reshape(depth_range, new_shape)
    wrapped = np.where(indices < 0, indices + depth, indices)
    wrapped = np.reshape(wrapped, (*ls, 1, *rs))
    mask = targets == wrapped
    off_value, on_value = values
    return np.where(mask, on_value, off_value).astype(values.dtype)


# ---------------------------------------------------------------------------
# Diagnostics
# ---------------------------------------------------------------------------

DIAGNOSTIC_CODES: Dict[str, str] = {
    "E_UNSUPPORTED_OP": "operator not supported by the IR/importer/lowering subset",
    "E_UNSUPPORTED_OPSET": "ONNX opset or IR opset outside the supported range 13-17",
    "E_DYNAMIC_SHAPE": "dynamic or unresolved shape / non-constant shape parameter",
    "E_SHAPE_INFER": "shape inference failed or shape/const mismatch",
    "E_DTYPE": "dtype unsupported or dtype mismatch",
    "E_ATTR_VALUE": "attribute/parameter value invalid or unsupported",
    "E_LIMIT": "static limit exceeded or legacy lowering limit",
    "E_SSA": "SSA violation: duplicate or undefined value definition/use",
    "E_TOPOLOGY": "graph node dependencies contain a cycle",
    "E_GRAPH": "malformed graph / missing value definition",
    "E_MODEL_PARSE": "failed to read or parse an ONNX/IR JSON model",
    "E_LOWERING": "legacy P0 lowering (xmnpu_onnx_min.py) rejected the graph",
}


@dataclass(frozen=True)
class Diagnostic:
    code: str
    message: str
    node: Optional[str] = None
    op: Optional[str] = None
    hint: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {"code": self.code}
        if self.node is not None:
            out["node"] = self.node
        if self.op is not None:
            out["op"] = self.op
        out["message"] = self.message
        if self.hint is not None:
            out["hint"] = self.hint
        return out

    def __str__(self) -> str:
        s = "[%s]" % self.code
        if self.node:
            s += " node=%r" % self.node
        if self.op:
            s += " op=%s" % self.op
        s += " " + self.message
        if self.hint:
            s += " (hint: %s)" % self.hint
        return s


class XmnpuError(Exception):
    """Structured compiler error. Carries one or more Diagnostic records."""

    def __init__(
        self,
        code: str,
        message: str,
        *,
        node: Optional[str] = None,
        op: Optional[str] = None,
        hint: Optional[str] = None,
        diagnostics: Optional[Sequence[Diagnostic]] = None,
    ):
        self.code = code
        self.message = message
        self.node = node
        self.op = op
        self.hint = hint
        self.diagnostics: List[Diagnostic] = list(diagnostics) if diagnostics else [
            Diagnostic(code, message, node, op, hint)
        ]
        super().__init__(self.format())

    def format(self) -> str:
        parts = ["[%s]" % self.code]
        if self.node:
            parts.append("node=%r" % self.node)
        if self.op:
            parts.append("op=%s" % self.op)
        parts.append(self.message)
        if self.hint:
            parts.append("(hint: %s)" % self.hint)
        return " ".join(parts)

    def __str__(self) -> str:
        return self.format()

    def to_dict(self) -> Dict[str, Any]:
        err: Dict[str, Any] = {"code": self.code, "message": self.message}
        if self.node is not None:
            err["node"] = self.node
        if self.op is not None:
            err["op"] = self.op
        if self.hint is not None:
            err["hint"] = self.hint
        return {"error": err, "diagnostics": [d.to_dict() for d in self.diagnostics]}

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, sort_keys=True, ensure_ascii=False)

    @classmethod
    def from_diagnostics(
        cls, diagnostics: Sequence[Diagnostic], message: Optional[str] = None
    ) -> "XmnpuError":
        diags = list(diagnostics)
        if not diags:
            raise ValueError("XmnpuError.from_diagnostics requires diagnostics")
        first = diags[0]
        if message is None:
            message = first.message
            if len(diags) > 1:
                message += " (+%d more error%s)" % (len(diags) - 1, "s" if len(diags) > 2 else "")
        return cls(
            first.code,
            message,
            node=first.node,
            op=first.op,
            hint=first.hint,
            diagnostics=diags,
        )


# ---------------------------------------------------------------------------
# Op registry
# ---------------------------------------------------------------------------

#: Operators accepted by the IR. "lowerable" marks the P0 subset that
#: tools/xmnpu_onnx_min.py + xmnpu_graph_compiler.py can already lower/execute.
P0_LOWERABLE_OPS: Tuple[str, ...] = (
    "Add",
    "Sub",
    "Mul",
    "Min",
    "Max",
    "Relu",
    "Neg",
    "Abs",
    "Identity",
    "QuantizeLinear",
    "DequantizeLinear",
    "Conv",
    "QLinearConv",
    "Gather",
    "Slice",
)

REQUIRED_OPS: Tuple[str, ...] = (
    "Conv",
    "QLinearConv",
    "Add",
    "Sub",
    "Mul",
    "Min",
    "Max",
    "Relu",
    "Neg",
    "Abs",
    "Identity",
    "QuantizeLinear",
    "DequantizeLinear",
    "Gather",
    "Slice",
    "Reshape",
    "Flatten",
    "Gemm",
    "MatMul",
    "Transpose",
    "Concat",
    "Pad",
    "BatchNormalization",
    "GlobalAveragePool",
    "MaxPool",
    "AveragePool",
    "Softmax",
    "DepthToSpace",
    "LeakyRelu",
    "Clip",
    "Cast",
    "Upsample",
    "Resize",
    "Squeeze",
    "Unsqueeze",
    "Split",
    "ReduceMean",
    "ReduceMax",
    "ReduceSum",
    "Where",
    "Constant",
)

EXTRA_OPS: Tuple[str, ...] = (
    "Div",
    "ConvTranspose",
    "Pow",
    "Sigmoid",
    "Tanh",
    "Exp",
    "Log",
    "Sqrt",
    "Floor",
    "Ceil",
    "Reciprocal",
    "Sign",
    "Round",
    "Sin",
    "Cos",
    "Softplus",
    "HardSigmoid",
    "HardSwish",
    "Elu",
    "Selu",
    "Dropout",
    "Shape",
    "ConstantOfShape",
    "InstanceNormalization",
    "LRN",
    "GlobalMaxPool",
    "SpaceToDepth",
    "ReduceMin",
    "ReduceProd",
    "Tile",
    "Expand",
    "ScatterND",
    "ScatterElements",
    "GatherElements",
    "GatherND",
    "ArgMax",
    "ArgMin",
    "TopK",
    "Erf",
    "CumSum",
    "Range",
    "OneHot",
    "QLinearMatMul",
    "QLinearAdd",
    "QLinearGlobalAveragePool",
    # IR-internal op emitted by xmnpu_passes.optimize_graph and expanded
    # back to primitive nodes before lowering (never imported from ONNX).
    "FusedPointwise",
)

#: ONNX contrib domain used by the quantized helpers implemented on top of
#: P0 Q/DQ + int8 kernels.  Only the operators listed in COM_MICROSOFT_OPS
#: are accepted outside the default ''/ai.onnx domain (see Graph.verify()).
COM_MICROSOFT_DOMAIN = "com.microsoft"
COM_MICROSOFT_OPS: Tuple[str, ...] = ("QLinearAdd", "QLinearGlobalAveragePool")

# Internal fixed-geometry AB2b-M8N probe op (opt-in only; not ONNX-imported).
# Registered so emitted/validated IRv2 can carry it; lowering is handled by the
# dedicated M8N compile path, not the generic lowerer.
M8N_INTERNAL_OPS: Tuple[str, ...] = ("gemm_f32_m8k8_ab2b",)

#: category used for documentation / reporting
OP_CATEGORY: Dict[str, str] = {
    "gemm_f32_m8k8_ab2b": "matmul",
    "Conv": "conv",
    "ConvTranspose": "conv",
    "QLinearConv": "quant",
    "QLinearMatMul": "quant",
    "QLinearAdd": "quant",
    "QLinearGlobalAveragePool": "quant",
    "FusedPointwise": "elementwise",
    "ScatterND": "index",
    "ScatterElements": "index",
    "GatherElements": "index",
    "GatherND": "index",
    "ArgMax": "reduction",
    "ArgMin": "reduction",
    "TopK": "index",
    "Erf": "elementwise",
    "CumSum": "reduce",
    "Range": "shape",
    "OneHot": "index",
    "Add": "elementwise",
    "Sub": "elementwise",
    "Mul": "elementwise",
    "Div": "elementwise",
    "Pow": "elementwise",
    "Min": "elementwise",
    "Max": "elementwise",
    "Relu": "activation",
    "Neg": "elementwise",
    "Abs": "elementwise",
    "Identity": "movement",
    "QuantizeLinear": "quant",
    "DequantizeLinear": "quant",
    "Gather": "movement",
    "Slice": "movement",
    "Reshape": "movement",
    "Flatten": "movement",
    "Transpose": "movement",
    "Concat": "movement",
    "Split": "movement",
    "Squeeze": "movement",
    "Unsqueeze": "movement",
    "Pad": "movement",
    "Tile": "movement",
    "Expand": "movement",
    "Gemm": "matmul",
    "MatMul": "matmul",
    "BatchNormalization": "norm",
    "InstanceNormalization": "norm",
    "LRN": "norm",
    "GlobalAveragePool": "pool",
    "GlobalMaxPool": "pool",
    "MaxPool": "pool",
    "AveragePool": "pool",
    "Softmax": "activation",
    "DepthToSpace": "movement",
    "SpaceToDepth": "movement",
    "LeakyRelu": "activation",
    "Sigmoid": "activation",
    "Tanh": "activation",
    "Exp": "elementwise",
    "Log": "elementwise",
    "Sqrt": "elementwise",
    "Floor": "elementwise",
    "Ceil": "elementwise",
    "Reciprocal": "elementwise",
    "Sign": "elementwise",
    "Round": "elementwise",
    "Sin": "elementwise",
    "Cos": "elementwise",
    "Softplus": "activation",
    "HardSigmoid": "activation",
    "HardSwish": "activation",
    "Elu": "activation",
    "Selu": "activation",
    "Clip": "elementwise",
    "Cast": "movement",
    "Where": "elementwise",
    "ReduceMean": "reduce",
    "ReduceMax": "reduce",
    "ReduceMin": "reduce",
    "ReduceSum": "reduce",
    "ReduceProd": "reduce",
    "Upsample": "resize",
    "Resize": "resize",
    "Dropout": "movement",
    "Shape": "shape",
    "ConstantOfShape": "shape",
    "Constant": "const",
}

IR_OPS: Dict[str, Dict[str, Any]] = {}
for _op in REQUIRED_OPS + EXTRA_OPS + M8N_INTERNAL_OPS:
    IR_OPS[_op] = {
        "lowerable": _op in P0_LOWERABLE_OPS,
        "category": OP_CATEGORY.get(_op, "misc"),
    }


def op_is_lowerable(op: str) -> bool:
    info = IR_OPS.get(op)
    return bool(info and info["lowerable"])


def cumsum_host(x: "np.ndarray", axis: int, exclusive: int, reverse: int) -> "np.ndarray":
    """ONNX CumSum reference semantics on the host.

    Exact mirror of ``onnx.reference.ops.op_cum_sum``: ``reverse=1`` flips
    along ``axis`` before accumulation and flips the result back;
    ``exclusive=1`` zeroes the first element along the (possibly flipped)
    axis and accumulates ``x[:-1]`` into ``res[1:]``. Accumulation dtype
    equals ``x.dtype`` (integer overflow wraps like numpy). ``axis`` must be
    already normalized (non-negative) and in range; callers validate.
    """
    import numpy as np
    if reverse:
        rev = [slice(0, s) for s in x.shape]
        rev[axis] = slice(None, None, -1)
        x = x[tuple(rev)]
    if exclusive:
        ic = [slice(0, s) for s in x.shape]
        idd = [slice(0, s) for s in x.shape]
        ic[axis] = slice(0, -1)
        idd[axis] = slice(1, x.shape[axis])
        res = np.zeros(x.shape, dtype=x.dtype)
        np.cumsum(x[tuple(ic)], axis=axis, out=res[tuple(idd)])
    else:
        res = np.cumsum(x, axis=axis, dtype=x.dtype)
    if reverse:
        res = res[tuple(rev)]
    return res


# ---------------------------------------------------------------------------
# Attribute value encoding (JSON-safe)
# ---------------------------------------------------------------------------


def _json_safe(value: Any) -> Any:
    """Validate/normalise an attribute value for deterministic JSON output."""
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        if value != value or value in (float("inf"), float("-inf")):
            raise ValueError("non-finite float in attribute")
        return value
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, dict):
        out = {}
        for k in sorted(value):
            if not isinstance(k, str):
                raise ValueError("attribute dict keys must be strings")
            out[k] = _json_safe(value[k])
        return out
    raise ValueError("value of type %s is not JSON-serialisable" % type(value).__name__)


# ---------------------------------------------------------------------------
# Value / Node / Graph
# ---------------------------------------------------------------------------


@dataclass
class Value:
    name: str
    dtype: str
    shape: Tuple[int, ...] = ()
    layout: Optional[str] = None
    const: Optional[bytes] = None
    meta: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.dtype = canonical_dtype(self.dtype)
        if isinstance(self.shape, list):
            self.shape = tuple(self.shape)

    def numel(self) -> int:
        return numel_of(self.shape)  # type: ignore[arg-type]

    def nbytes(self) -> int:
        return nbytes_of(self.dtype, self.shape)  # type: ignore[arg-type]

    @property
    def is_const(self) -> bool:
        return self.const is not None

    def const_array(self):
        """Decode `const` bytes to a numpy array (raises XmnpuError if absent/invalid)."""
        if self.const is None:
            raise XmnpuError("E_GRAPH", "value %r has no constant data" % (self.name,))
        if self.dtype not in DTYPES:
            raise XmnpuError("E_DTYPE", "value %r has unsupported dtype %r" % (self.name, self.dtype))
        try:
            return bytes_to_array(self.const, self.dtype, self.shape)
        except Exception as exc:
            raise XmnpuError(
                "E_SHAPE_INFER",
                "value %r: cannot decode %d const bytes as %s%r (%s)"
                % (self.name, len(self.const), self.dtype, tuple(self.shape), exc),
            )

    def to_dict(self) -> Dict[str, Any]:
        d: Dict[str, Any] = {
            "name": self.name,
            "dtype": self.dtype,
            "shape": list(self.shape),
        }
        if self.layout is not None:
            d["layout"] = self.layout
        if self.const is not None:
            d["const"] = self.const.hex()
        if self.meta:
            d["meta"] = dict(self.meta)
        return d

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "Value":
        if not isinstance(d, dict):
            raise XmnpuError("E_GRAPH", "value entry must be a JSON object")
        for key in ("name", "dtype", "shape"):
            if key not in d:
                raise XmnpuError("E_GRAPH", "value entry missing required field %r" % key)
        name = d["name"]
        if not isinstance(name, str) or not name:
            raise XmnpuError("E_GRAPH", "value name must be a non-empty string")
        shape = d["shape"]
        if not isinstance(shape, (list, tuple)):
            raise XmnpuError("E_SHAPE_INFER", "value %r: shape must be a JSON array" % name)
        const = None
        if d.get("const") is not None:
            if not isinstance(d["const"], str):
                raise XmnpuError("E_SHAPE_INFER", "value %r: const must be a hex string" % name)
            try:
                const = bytes.fromhex(d["const"])
            except ValueError as exc:
                raise XmnpuError("E_SHAPE_INFER", "value %r: invalid const hex (%s)" % (name, exc))
        layout = d.get("layout")
        if layout is not None and not isinstance(layout, str):
            raise XmnpuError("E_ATTR_VALUE", "value %r: layout must be a string" % name)
        meta = d.get("meta") or {}
        if not isinstance(meta, dict):
            raise XmnpuError("E_GRAPH", "value %r: meta must be a JSON object" % name)
        return cls(
            name=name,
            dtype=canonical_dtype(d["dtype"]),
            shape=tuple(shape),
            layout=layout,
            const=const,
            meta=dict(meta),
        )


@dataclass
class Node:
    op: str
    inputs: List[str] = field(default_factory=list)
    outputs: List[str] = field(default_factory=list)
    attrs: Dict[str, Any] = field(default_factory=dict)
    name: str = ""
    domain: str = "ai.onnx"

    def __post_init__(self) -> None:
        if isinstance(self.inputs, tuple):
            self.inputs = list(self.inputs)
        if isinstance(self.outputs, tuple):
            self.outputs = list(self.outputs)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "op": self.op,
            "name": self.name,
            "inputs": list(self.inputs),
            "outputs": list(self.outputs),
            "attrs": _json_safe(self.attrs),
            "domain": self.domain,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "Node":
        if not isinstance(d, dict):
            raise XmnpuError("E_GRAPH", "node entry must be a JSON object")
        if "op" not in d:
            raise XmnpuError("E_GRAPH", "node entry missing required field 'op'")
        op = d["op"]
        if not isinstance(op, str) or not op:
            raise XmnpuError("E_UNSUPPORTED_OP", "node op must be a non-empty string")
        inputs = d.get("inputs", [])
        outputs = d.get("outputs", [])
        if not isinstance(inputs, list) or not all(isinstance(x, str) for x in inputs):
            raise XmnpuError("E_GRAPH", "node %r: inputs must be a list of strings", node=d.get("name"))
        if not isinstance(outputs, list) or not all(isinstance(x, str) for x in outputs):
            raise XmnpuError("E_GRAPH", "node %r: outputs must be a list of strings", node=d.get("name"))
        attrs = d.get("attrs", {})
        if attrs is None:
            attrs = {}
        if not isinstance(attrs, dict):
            raise XmnpuError("E_ATTR_VALUE", "node %r: attrs must be a JSON object", node=d.get("name"), op=op)
        name = d.get("name", "")
        if not isinstance(name, str):
            raise XmnpuError("E_GRAPH", "node name must be a string")
        domain = d.get("domain", "ai.onnx")
        if not isinstance(domain, str):
            raise XmnpuError("E_UNSUPPORTED_OP", "node %r: domain must be a string", node=name, op=op)
        return cls(op=op, inputs=list(inputs), outputs=list(outputs), attrs=dict(attrs), name=name, domain=domain)


def _display_node_name(node: Node, idx: int) -> str:
    return node.name or "%s_%d" % (node.op if isinstance(node.op, str) else "node", idx)


def _node_topo_order(nodes: Sequence[Node]):
    """Stable deterministic Kahn ordering. Returns (order_indices, cycle_indices)."""
    n = len(nodes)
    producers: Dict[str, int] = {}
    for i, nd in enumerate(nodes):
        if not isinstance(nd, Node):
            continue
        outs = nd.outputs if isinstance(nd.outputs, (list, tuple)) else []
        for o in outs:
            if isinstance(o, str) and o and o not in producers:
                producers[o] = i
    indeg = [0] * n
    dependents: List[set] = [set() for _ in range(n)]
    for i, nd in enumerate(nodes):
        if not isinstance(nd, Node):
            continue
        deps = set()
        ins = nd.inputs if isinstance(nd.inputs, (list, tuple)) else []
        for inp in ins:
            if isinstance(inp, str) and inp and inp in producers:
                deps.add(producers[inp])
        indeg[i] = len(deps)
        for j in deps:
            dependents[j].add(i)
    ready = [i for i in range(n) if indeg[i] == 0]
    heapq.heapify(ready)
    order: List[int] = []
    while ready:
        i = heapq.heappop(ready)
        order.append(i)
        for j in sorted(dependents[i]):
            indeg[j] -= 1
            if indeg[j] == 0:
                heapq.heappush(ready, j)
    if len(order) == n:
        return order, None
    cycle = [i for i in range(n) if indeg[i] > 0]
    return None, cycle


@dataclass
class Graph:
    name: str = "graph"
    nodes: List[Node] = field(default_factory=list)
    values: Dict[str, Value] = field(default_factory=dict)
    inputs: List[str] = field(default_factory=list)
    outputs: List[str] = field(default_factory=list)
    opset: int = MIN_OPSET
    metadata: Dict[str, Any] = field(default_factory=dict)
    ir_version: str = IR_VERSION
    doc_string: str = ""

    # -- construction helpers ------------------------------------------------
    def add_input(self, name: str, dtype: str, shape: Sequence[int], layout: Optional[str] = None,
                  meta: Optional[Dict[str, Any]] = None) -> Value:
        v = Value(name, canonical_dtype(dtype), tuple(int(d) for d in shape), layout=layout,
                  meta=dict(meta or {}))
        self.values[name] = v
        if name not in self.inputs:
            self.inputs.append(name)
        return v

    def add_const(self, name: str, dtype: str, shape: Sequence[int], data: Any,
                  layout: Optional[str] = None, meta: Optional[Dict[str, Any]] = None) -> Value:
        if isinstance(data, (bytes, bytearray, memoryview)):
            raw = bytes(data)
        else:
            raw = array_to_bytes(data, dtype)
        v = Value(name, canonical_dtype(dtype), tuple(int(d) for d in shape),
                  layout=layout, const=raw, meta=dict(meta or {}))
        self.values[name] = v
        return v

    def add_value(self, name: str, dtype: str, shape: Sequence[int], const: Optional[bytes] = None,
                  layout: Optional[str] = None, meta: Optional[Dict[str, Any]] = None) -> Value:
        v = Value(name, canonical_dtype(dtype), tuple(int(d) for d in shape), layout=layout,
                  const=const, meta=dict(meta or {}))
        self.values[name] = v
        return v

    def add_output(self, name: str) -> None:
        if name not in self.outputs:
            self.outputs.append(name)

    def add_node(self, op: str, inputs: Sequence[str], outputs: Sequence[str],
                 attrs: Optional[Dict[str, Any]] = None, name: str = "",
                 domain: str = "ai.onnx") -> Node:
        nd = Node(op=op, inputs=list(inputs), outputs=list(outputs),
                  attrs=dict(attrs or {}), name=name, domain=domain)
        self.nodes.append(nd)
        return nd

    def value(self, name: str) -> Value:
        return self.values[name]

    def input_values(self) -> List[Value]:
        return [self.values[n] for n in self.inputs if n in self.values]

    def output_values(self) -> List[Value]:
        return [self.values[n] for n in self.outputs if n in self.values]

    # -- canonical ordering --------------------------------------------------
    def topo_sort(self) -> "Graph":
        """Return a copy whose nodes are in deterministic topological order."""
        order, cycle = _node_topo_order(self.nodes)
        if cycle is not None:
            diags = []
            for idx in cycle:
                nd = self.nodes[idx]
                nname = _display_node_name(nd, idx)
                diags.append(Diagnostic(
                    "E_TOPOLOGY",
                    "node %r is part of a dependency cycle" % nname,
                    node=nname, op=nd.op if isinstance(nd.op, str) else None,
                    hint="IR nodes must form a DAG (SSA values produced once)",
                ))
            raise XmnpuError.from_diagnostics(diags)
        return Graph(
            name=self.name,
            nodes=[self.nodes[i] for i in order],
            values=dict(self.values),
            inputs=list(self.inputs),
            outputs=list(self.outputs),
            opset=self.opset,
            metadata=copy.deepcopy(self.metadata),
            ir_version=self.ir_version,
            doc_string=self.doc_string,
        )

    # -- verification --------------------------------------------------------
    def verify(self, max_rank: int = MAX_RANK, max_numel: int = MAX_NUMEL) -> List[Diagnostic]:
        """Validate the graph; returns a list of diagnostics (empty == valid)."""
        diags: List[Diagnostic] = []

        def add(code: str, msg: str, node: Optional[str] = None, op: Optional[str] = None,
                hint: Optional[str] = None) -> None:
            diags.append(Diagnostic(code, msg, node, op, hint))

        if not isinstance(self.ir_version, str) or self.ir_version != IR_VERSION:
            add("E_GRAPH", "unsupported IR version %r (expected %r)" % (self.ir_version, IR_VERSION))
        if (isinstance(self.opset, bool) or not isinstance(self.opset, int)
                or not (MIN_OPSET <= self.opset <= MAX_OPSET)):
            add("E_UNSUPPORTED_OPSET",
                "opset %r is not supported (supported: %d-%d)" % (self.opset, MIN_OPSET, MAX_OPSET),
                hint="re-export the model with opset 13-17 or convert with onnx.version_converter")
        if not isinstance(self.name, str):
            add("E_GRAPH", "graph name must be a string")
        if not isinstance(self.metadata, dict):
            add("E_GRAPH", "graph metadata must be a dict")

        # ---- values
        valid_values = set()
        if not isinstance(self.values, dict):
            add("E_GRAPH", "graph values must be a dict")
            values_items: List[Tuple[Any, Any]] = []
        else:
            values_items = list(self.values.items())
        for key, v in values_items:
            if not isinstance(key, str) or not key:
                add("E_GRAPH", "value name %r must be a non-empty string" % (key,))
                continue
            if not isinstance(v, Value):
                add("E_GRAPH", "value %r is not a Value object" % key)
                continue
            if v.name != key:
                add("E_GRAPH", "value key %r does not match Value.name %r" % (key, v.name))
            if v.dtype not in DTYPES:
                add("E_DTYPE", "value %r has unsupported dtype %r" % (key, v.dtype),
                    hint="supported: " + ", ".join(DTYPES))
            if not isinstance(v.shape, tuple):
                add("E_SHAPE_INFER", "value %r: shape must be a tuple of ints" % key)
                shape_ok = False
            else:
                shape_ok = True
                for axis, d in enumerate(v.shape):
                    if isinstance(d, str):
                        shape_ok = False
                        add("E_DYNAMIC_SHAPE",
                            "value %r has symbolic dim %r at axis %d" % (key, d, axis),
                            hint="bind dynamic dims with --shape NAME=D0xD1... or default_batch=1")
                    elif isinstance(d, bool) or not isinstance(d, int) or d < 0:
                        shape_ok = False
                        add("E_SHAPE_INFER",
                            "value %r has invalid dim %r at axis %d" % (key, d, axis))
                if len(v.shape) > max_rank:
                    add("E_LIMIT", "value %r rank %d exceeds max_rank=%d" % (key, len(v.shape), max_rank),
                        hint="reduce tensor rank or raise max_rank")
                if shape_ok and v.dtype in DTYPES:
                    n = numel_of(v.shape)
                    if n > max_numel:
                        add("E_LIMIT",
                            "value %r has %d elements, exceeds max_numel=%d" % (key, n, max_numel),
                            hint="reduce tensor size or raise max_numel")
            if v.layout is not None and not isinstance(v.layout, str):
                add("E_ATTR_VALUE", "value %r: layout must be a string or None" % key)
            if not isinstance(v.meta, dict):
                add("E_GRAPH", "value %r: meta must be a dict" % key)
            if v.const is not None:
                if not isinstance(v.const, (bytes, bytearray)):
                    add("E_SHAPE_INFER", "value %r: const must be bytes" % key)
                elif v.dtype in DTYPES and isinstance(v.shape, tuple) and shape_ok:
                    want = nbytes_of(v.dtype, v.shape)
                    if len(v.const) != want:
                        add("E_SHAPE_INFER",
                            "value %r: const length %d bytes != expected %d for %s%r"
                            % (key, len(v.const), want, v.dtype, tuple(v.shape)))
            if not shape_ok:
                continue
            valid_values.add(key)

        # ---- graph inputs
        if not isinstance(self.inputs, (list, tuple)):
            add("E_GRAPH", "graph inputs must be a list")
            input_list: Sequence[Any] = []
        else:
            input_list = self.inputs
        seen_inputs = set()
        for name in input_list:
            if not isinstance(name, str) or not name:
                add("E_GRAPH", "graph input name %r must be a non-empty string" % (name,))
                continue
            if name in seen_inputs:
                add("E_SSA", "duplicate graph input %r" % name)
                continue
            seen_inputs.add(name)
            if name not in self.values:
                add("E_GRAPH", "graph input %r is not defined in values" % name)
                continue
            if self.values[name].is_const:
                add("E_SSA", "graph input %r must not also be a constant" % name,
                    hint="initializers are constants, not runtime inputs")

        # ---- graph outputs
        if not isinstance(self.outputs, (list, tuple)):
            add("E_GRAPH", "graph outputs must be a list")
            output_list: Sequence[Any] = []
        else:
            output_list = self.outputs
        if not output_list:
            add("E_GRAPH", "graph has no outputs")
        seen_outputs = set()
        for name in output_list:
            if not isinstance(name, str) or not name:
                add("E_GRAPH", "graph output name %r must be a non-empty string" % (name,))
                continue
            if name in seen_outputs:
                add("E_GRAPH", "duplicate graph output %r" % name)
                continue
            seen_outputs.add(name)
            if name not in self.values:
                add("E_GRAPH", "graph output %r is not defined in values" % name)

        # ---- nodes
        defined = set(seen_inputs)
        defined |= {k for k, v in values_items
                    if isinstance(k, str) and isinstance(v, Value) and v.is_const}
        producers: Dict[str, int] = {}
        if not isinstance(self.nodes, (list, tuple)):
            add("E_GRAPH", "graph nodes must be a list")
            nodes_list: Sequence[Any] = []
        else:
            nodes_list = self.nodes
        for idx, nd in enumerate(nodes_list):
            if not isinstance(nd, Node):
                add("E_GRAPH", "node at index %d is not a Node object" % idx)
                continue
            nname = _display_node_name(nd, idx)
            op = nd.op if isinstance(nd.op, str) else None
            domain = nd.domain
            if op in COM_MICROSOFT_OPS:
                if domain != COM_MICROSOFT_DOMAIN:
                    add("E_UNSUPPORTED_OP",
                        "node %r: operator %r must use domain %r, got domain %r"
                        % (nname, op, COM_MICROSOFT_DOMAIN, domain),
                        node=nname, op=op,
                        hint="QLinearAdd/QLinearGlobalAveragePool follow the com.microsoft contrib schema")
                elif op not in IR_OPS:
                    add("E_UNSUPPORTED_OP", "unsupported operator %r" % (op,), node=nname, op=op)
            elif not isinstance(domain, str) or domain not in ("", "ai.onnx", COM_MICROSOFT_DOMAIN):
                add("E_UNSUPPORTED_OP",
                    "node %r: operator domain %r is not supported (allowed: '', 'ai.onnx', and "
                    "'com.microsoft' for %s)" % (nname, domain, ", ".join(COM_MICROSOFT_OPS)),
                    node=nname, op=op, hint="custom operator domains are not supported in v1")
            elif domain == COM_MICROSOFT_DOMAIN and op not in COM_MICROSOFT_OPS:
                add("E_UNSUPPORTED_OP",
                    "node %r: operator %r is not in the supported %s whitelist (%s)"
                    % (nname, op, COM_MICROSOFT_DOMAIN, ", ".join(COM_MICROSOFT_OPS)),
                    node=nname, op=op,
                    hint="only whitelisted contrib operators may use the com.microsoft domain")
            elif op not in IR_OPS:
                add("E_UNSUPPORTED_OP",
                    "unsupported operator %r" % (op,),
                    node=nname, op=op,
                    hint="see notes/xmnpu-ir-v2.md for the supported operator table")
            # outputs
            outs = nd.outputs if isinstance(nd.outputs, (list, tuple)) else None
            if not outs:
                add("E_GRAPH", "node %r must have at least one output" % nname, node=nname, op=op)
                outs = []
            for out in outs:
                if not isinstance(out, str) or not out:
                    add("E_SSA", "node %r has an invalid output name %r" % (nname, out), node=nname, op=op)
                    continue
                if out in defined:
                    add("E_SSA", "value %r is defined more than once (SSA violation; redefined by node %r)"
                        % (out, nname), node=nname, op=op,
                        hint="each value must have exactly one producer (node or graph input)")
                else:
                    defined.add(out)
                    producers[out] = idx
                if out not in self.values:
                    add("E_GRAPH", "node %r output %r is missing from values" % (nname, out),
                        node=nname, op=op)
            # inputs
            ins = nd.inputs if isinstance(nd.inputs, (list, tuple)) else None
            if ins is None:
                add("E_GRAPH", "node %r inputs must be a list" % nname, node=nname, op=op)
                ins = []
            for inp in ins:
                if inp == "":
                    continue  # omitted optional input
                if not isinstance(inp, str):
                    add("E_SSA", "node %r has an invalid input name %r" % (nname, inp), node=nname, op=op)
                    continue
                if inp not in self.values:
                    add("E_SSA", "node %r uses undefined value %r" % (nname, inp), node=nname, op=op)
            # attrs
            if not isinstance(nd.attrs, dict):
                add("E_ATTR_VALUE", "node %r attrs must be a dict" % nname, node=nname, op=op)
            else:
                for k, val in nd.attrs.items():
                    if not isinstance(k, str):
                        add("E_ATTR_VALUE", "node %r has non-string attribute key %r" % (nname, k),
                            node=nname, op=op)
                        continue
                    try:
                        _json_safe(val)
                    except ValueError as exc:
                        add("E_ATTR_VALUE", "node %r attribute %r is invalid: %s" % (nname, k, exc),
                            node=nname, op=op)

        # ---- dependency cycle check
        typed_nodes = [nd for nd in nodes_list if isinstance(nd, Node)]
        if len(typed_nodes) == len(nodes_list):
            _, cycle = _node_topo_order(typed_nodes)
            if cycle:
                shown = cycle[:8]
                for idx in shown:
                    nd = typed_nodes[idx]
                    nname = _display_node_name(nd, idx)
                    add("E_TOPOLOGY",
                        "node %r is part of a dependency cycle" % nname,
                        node=nname, op=nd.op if isinstance(nd.op, str) else None,
                        hint="IR nodes must form a DAG (SSA values produced once)")
                if len(cycle) > len(shown):
                    add("E_TOPOLOGY", "... and %d more node(s) in cycles" % (len(cycle) - len(shown)))
        return diags

    def raise_if_invalid(self, max_rank: int = MAX_RANK, max_numel: int = MAX_NUMEL) -> None:
        diags = self.verify(max_rank=max_rank, max_numel=max_numel)
        if diags:
            raise XmnpuError.from_diagnostics(diags)

    # -- serialization -------------------------------------------------------
    def _value_order(self) -> List[str]:
        order: List[str] = []
        seen = set()

        def push(name: Any) -> None:
            if isinstance(name, str) and name in self.values and name not in seen:
                seen.add(name)
                order.append(name)

        for n in self.inputs:
            push(n)
        for nd in self.nodes:
            if isinstance(nd, Node):
                for o in nd.outputs:
                    push(o)
        for n in sorted(self.values.keys(), key=lambda x: str(x)):
            push(n)
        return order

    def to_dict(self) -> Dict[str, Any]:
        g = self.topo_sort() if self.nodes else self
        values = [g.values[n].to_dict() for n in g._value_order()]
        d: Dict[str, Any] = {
            "ir_version": self.ir_version,
            "name": self.name,
            "opset": self.opset,
            "inputs": list(self.inputs),
            "outputs": list(self.outputs),
            "values": values,
            "nodes": [nd.to_dict() for nd in g.nodes],
            "metadata": _json_safe(self.metadata),
        }
        if self.doc_string:
            d["doc_string"] = self.doc_string
        return d

    def to_json(self, indent: Optional[int] = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, sort_keys=True, ensure_ascii=False)

    def save(self, path: str, indent: Optional[int] = 2) -> None:
        with open(path, "w", encoding="utf-8") as f:
            f.write(self.to_json(indent=indent))

    @classmethod
    def from_dict(cls, obj: Dict[str, Any], *, verify: bool = True,
                  max_rank: int = MAX_RANK, max_numel: int = MAX_NUMEL) -> "Graph":
        if not isinstance(obj, dict):
            raise XmnpuError("E_GRAPH", "IR JSON root must be an object")
        diags: List[Diagnostic] = []
        for key in ("nodes", "values", "inputs", "outputs"):
            if key not in obj:
                diags.append(Diagnostic("E_GRAPH", "IR JSON missing required field %r" % key))
        if diags:
            raise XmnpuError.from_diagnostics(diags)
        ir_version = obj.get("ir_version", IR_VERSION)
        if ir_version != IR_VERSION:
            raise XmnpuError(
                "E_GRAPH",
                "unsupported IR version %r (this tool reads IR %r)" % (ir_version, IR_VERSION),
                hint="re-import the ONNX model with xmnpu_onnx_importer",
            )
        raw_values = obj["values"]
        raw_nodes = obj["nodes"]
        raw_inputs = obj["inputs"]
        raw_outputs = obj["outputs"]
        if not isinstance(raw_values, list):
            raise XmnpuError("E_GRAPH", "IR JSON 'values' must be a list")
        if not isinstance(raw_nodes, list):
            raise XmnpuError("E_GRAPH", "IR JSON 'nodes' must be a list")
        if not isinstance(raw_inputs, list) or not all(isinstance(x, str) for x in raw_inputs):
            raise XmnpuError("E_GRAPH", "IR JSON 'inputs' must be a list of strings")
        if not isinstance(raw_outputs, list) or not all(isinstance(x, str) for x in raw_outputs):
            raise XmnpuError("E_GRAPH", "IR JSON 'outputs' must be a list of strings")
        values: Dict[str, Value] = {}
        for entry in raw_values:
            v = Value.from_dict(entry)
            if v.name in values:
                diags.append(Diagnostic("E_SSA", "duplicate value %r in IR JSON" % v.name))
                continue
            values[v.name] = v
        nodes = [Node.from_dict(entry) for entry in raw_nodes]
        metadata = obj.get("metadata") or {}
        if not isinstance(metadata, dict):
            raise XmnpuError("E_GRAPH", "IR JSON 'metadata' must be an object")
        opset = obj.get("opset", MIN_OPSET)
        name = obj.get("name", "graph")
        if not isinstance(name, str):
            raise XmnpuError("E_GRAPH", "IR JSON 'name' must be a string")
        doc_string = obj.get("doc_string", "")
        if not isinstance(doc_string, str):
            raise XmnpuError("E_GRAPH", "IR JSON 'doc_string' must be a string")
        g = cls(name=name, nodes=nodes, values=values, inputs=list(raw_inputs),
                outputs=list(raw_outputs), opset=opset, metadata=dict(metadata),
                ir_version=ir_version, doc_string=doc_string)
        if verify:
            diags.extend(g.verify(max_rank=max_rank, max_numel=max_numel))
            if diags:
                raise XmnpuError.from_diagnostics(diags)
            g = g.topo_sort()
        return g

    @classmethod
    def from_json(cls, data: Any, *, verify: bool = True,
                  max_rank: int = MAX_RANK, max_numel: int = MAX_NUMEL) -> "Graph":
        if isinstance(data, (bytes, bytearray)):
            data = data.decode("utf-8")
        if isinstance(data, str):
            try:
                obj = json.loads(data)
            except Exception as exc:
                raise XmnpuError("E_MODEL_PARSE", "cannot parse IR JSON: %s" % exc)
        elif isinstance(data, dict):
            obj = data
        else:
            raise XmnpuError("E_MODEL_PARSE", "Graph.from_json expects str/bytes/dict")
        return cls.from_dict(obj, verify=verify, max_rank=max_rank, max_numel=max_numel)

    @classmethod
    def load(cls, path: str, **kwargs: Any) -> "Graph":
        try:
            with open(path, "r", encoding="utf-8") as f:
                text = f.read()
        except OSError as exc:
            raise XmnpuError("E_MODEL_PARSE", "cannot read IR JSON %r: %s" % (path, exc))
        return cls.from_json(text, **kwargs)

    # -- reporting -----------------------------------------------------------
    def summary(self) -> Dict[str, Any]:
        ops: Dict[str, int] = {}
        for nd in self.nodes:
            ops[nd.op] = ops.get(nd.op, 0) + 1
        return {
            "name": self.name,
            "ir_version": self.ir_version,
            "opset": self.opset,
            "num_inputs": len(self.inputs),
            "num_outputs": len(self.outputs),
            "num_values": len(self.values),
            "num_consts": sum(1 for v in self.values.values() if v.is_const),
            "num_nodes": len(self.nodes),
            "ops": dict(sorted(ops.items())),
        }

    # -- host interpretation (minimal, for MVP/validation) ------------------
    def interpret(self, feeds: Dict[str, Any]) -> Dict[str, Any]:
        """Minimal host interpreter for IR v2 graphs.

        Host-only reference execution (no device/lowering) for a narrow
        registered dispatch subset: const/value plumbing plus Identity, Erf,
        Gather, GatherND, GatherElements, ScatterND, ScatterElements, ArgMax,
        ArgMin, TopK, CumSum, Range, and OneHot. Other ops are not interpreted here and raise
        ``E_UNSUPPORTED_OP``.
        """
        import numpy as np
        g = self.topo_sort()
        env: Dict[str, Any] = {}
        # consts
        for name, v in g.values.items():
            if v.is_const:
                env[name] = np.array(v.const_array(), copy=True)
        # inputs
        for name in g.inputs:
            if name not in feeds:
                raise XmnpuError("E_GRAPH", "interpret: missing feed for input %r" % (name,))
            arr = np.asarray(feeds[name])
            v = g.values.get(name)
            if v is not None:
                # cast to declared dtype where representable
                try:
                    dt = numpy_dtype(v.dtype)
                    arr = np.array(arr, dtype=dt).reshape(v.shape)
                except Exception:
                    arr = np.array(arr).reshape(v.shape)
            env[name] = arr
        for idx, nd in enumerate(g.nodes):
            op = nd.op
            ins = [env[i] for i in nd.inputs]
            if op == "ScatterND":
                if len(ins) != 3:
                    raise XmnpuError("E_GRAPH", "ScatterND interpret expects 3 inputs", node=nd.name, op=op)
                data, indices, updates = ins
                data = np.array(data, copy=True)
                indices = np.asarray(indices)
                if indices.dtype != np.int64:
                    # ONNX requires int64; be strict.
                    raise XmnpuError("E_DTYPE", "ScatterND indices must be int64 at interpret time", node=nd.name, op=op)
                updates = np.asarray(updates)
                out = np.array(data, copy=True)
                dshape = out.shape
                drank = out.ndim
                if indices.ndim < 1:
                    raise XmnpuError("E_SHAPE_INFER", "ScatterND indices rank must be >= 1", node=nd.name, op=op)
                K = int(indices.shape[-1])
                if K != drank:
                    raise XmnpuError("E_SCATTER_UNSUPPORTED", "ScatterND interpret MVP requires K == rank(data)", node=nd.name, op=op)
                expected_updates = tuple(int(x) for x in indices.shape[:-1])
                if tuple(int(x) for x in updates.shape) != expected_updates:
                    raise XmnpuError("E_SHAPE_INFER", "ScatterND updates shape mismatch at interpret time", node=nd.name, op=op)
                flat_idx = indices.reshape(-1, K)
                flat_up = updates.reshape(-1)
                seen = set()
                for row_i in range(flat_idx.shape[0]):
                    key = []
                    for axis in range(K):
                        idxv = int(flat_idx[row_i, axis])
                        dim = int(dshape[axis])
                        if idxv < 0:
                            idxv = idxv + dim
                        if idxv < 0 or idxv >= dim:
                            raise XmnpuError("E_INDEX_OOB",
                                             "ScatterND index out of bounds at interpret time (row=%d axis=%d index=%d dim=%d)" % (row_i, axis, int(flat_idx[row_i, axis]), dim),
                                             node=nd.name, op=op)
                        key.append(idxv)
                    tup = tuple(key)
                    if tup in seen:
                        raise XmnpuError("E_SCATTER_DUPLICATE_INDEX",
                                         "ScatterND duplicate index tuple %r at interpret time" % (list(tup),),
                                         node=nd.name, op=op)
                    seen.add(tup)
                    out[tup] = flat_up[row_i]
                if len(nd.outputs) != 1:
                    raise XmnpuError("E_GRAPH", "ScatterND expects 1 output", node=nd.name, op=op)
                env[nd.outputs[0]] = out
                continue
            if op == "ScatterElements":
                if len(ins) != 3:
                    raise XmnpuError("E_GRAPH", "ScatterElements interpret expects 3 inputs", node=nd.name, op=op)
                data, indices, updates = ins
                data = np.array(data, copy=True)
                indices = np.asarray(indices)
                if indices.dtype != np.int64:
                    raise XmnpuError("E_DTYPE", "ScatterElements indices must be int64 at interpret time", node=nd.name, op=op)
                updates = np.asarray(updates)
                out = np.array(data, copy=True)
                dshape = out.shape
                drank = out.ndim
                if indices.ndim != drank or updates.ndim != drank:
                    raise XmnpuError("E_SHAPE_INFER", "ScatterElements indices/updates rank must match data rank at interpret time", node=nd.name, op=op)
                if tuple(int(x) for x in indices.shape) != tuple(int(x) for x in updates.shape):
                    raise XmnpuError("E_SHAPE_INFER", "ScatterElements indices/updates shape mismatch at interpret time", node=nd.name, op=op)
                axis = int((nd.attrs or {}).get("axis", 0))
                if axis < 0:
                    axis += drank
                if axis < 0 or axis >= drank:
                    raise XmnpuError("E_ATTR_VALUE", "ScatterElements axis %d out of range for rank %d" % (int((nd.attrs or {}).get("axis", 0)), drank), node=nd.name, op=op)
                # ONNX ScatterElements: indices.shape[i] <= data.shape[i] for all i != axis.
                for i in range(drank):
                    if i == axis:
                        continue
                    if int(indices.shape[i]) > int(dshape[i]):
                        raise XmnpuError("E_SHAPE_INFER",
                                         "ScatterElements indices shape dim %d (%d) exceeds data shape dim %d (%d) for axis %d (indices %r data %r)" % (
                                             i, int(indices.shape[i]), i, int(dshape[i]), axis, list(indices.shape), list(dshape)),
                                         node=nd.name, op=op)
                dim = int(dshape[axis])
                # normalize indices and detect duplicates per destination slot (reduction=none)
                norm = np.array(indices, dtype=np.int64, copy=True)
                # duplicate detection: per same full output element index tuple (all coords, with axis replaced by normalized index).
                seen = set()
                it = np.ndindex(*indices.shape)
                for coord in it:
                    idxv = int(indices[coord])
                    orig = idxv
                    if idxv < 0:
                        idxv += dim
                    if idxv < 0 or idxv >= dim:
                        raise XmnpuError("E_INDEX_OOB",
                                         "ScatterElements index out of bounds at coord %r axis %d index %d dim %d" % (list(coord), axis, orig, dim),
                                         node=nd.name, op=op)
                    full = list(coord)
                    full[axis] = idxv
                    tup = tuple(full)
                    if tup in seen:
                        raise XmnpuError("E_SCATTER_DUPLICATE_INDEX",
                                         "ScatterElements duplicate target index tuple %r at interpret time" % (list(tup),),
                                         node=nd.name, op=op)
                    seen.add(tup)
                    norm[coord] = idxv
                # apply
                for coord in np.ndindex(*indices.shape):
                    dst = list(coord)
                    dst[axis] = int(norm[coord])
                    out[tuple(dst)] = updates[coord]
                if len(nd.outputs) != 1:
                    raise XmnpuError("E_GRAPH", "ScatterElements expects 1 output", node=nd.name, op=op)
                env[nd.outputs[0]] = out
                continue
            if op == "GatherElements":
                if len(ins) != 2:
                    raise XmnpuError("E_GRAPH", "GatherElements interpret expects 2 inputs", node=nd.name, op=op)
                data, indices = ins
                data = np.asarray(data)
                indices = np.asarray(indices)
                if indices.dtype not in (np.int32, np.int64):
                    raise XmnpuError("E_DTYPE", "GatherElements indices must be int32/int64 at interpret time", node=nd.name, op=op)
                indices = indices.astype(np.int64)
                drank = data.ndim
                irank = indices.ndim
                if drank < 1 or irank < 1:
                    raise XmnpuError("E_SHAPE_INFER", "GatherElements data/indices must have rank >= 1", node=nd.name, op=op)
                if drank != irank:
                    raise XmnpuError("E_SHAPE_MISMATCH", "GatherElements requires data and indices to have the same rank", node=nd.name, op=op)
                axis = int(nd.attrs.get("axis", 0))
                if axis < -drank or axis >= drank:
                    raise XmnpuError("E_ATTR_VALUE", "GatherElements axis %d out of range for rank %d" % (axis, drank), node=nd.name, op=op)
                ax = axis + drank if axis < 0 else axis
                dshape = tuple(int(x) for x in data.shape)
                ishape = tuple(int(x) for x in indices.shape)
                for d in range(drank):
                    if d == ax:
                        continue
                    if ishape[d] > dshape[d]:
                        raise XmnpuError("E_SHAPE_MISMATCH",
                                         "GatherElements indices shape %r exceeds data shape %r on non-axis dim %d" % (list(ishape), list(dshape), d),
                                         node=nd.name, op=op)
                out = np.empty(ishape, dtype=data.dtype)
                dim = int(dshape[ax])
                # normalize and bounds check indices
                norm_idx = np.empty(ishape, dtype=np.int64)
                it = np.nditer(indices, flags=['multi_index'])
                for v in it:
                    coord = it.multi_index
                    idxv = int(v)
                    if idxv < 0:
                        idxv = idxv + dim
                    if idxv < 0 or idxv >= dim:
                        raise XmnpuError("E_INDEX_OOB",
                                         "GatherElements index out of bounds (index=%d axis_dim=%d axis=%d coord=%r)" % (int(indices[coord]), dim, ax, list(coord)),
                                         node=nd.name, op=op)
                    norm_idx[coord] = idxv
                # gather per coordinate
                it2 = np.nditer(norm_idx, flags=['multi_index'])
                for v in it2:
                    coord = list(it2.multi_index)
                    src = list(coord)
                    src[ax] = int(v)
                    out[tuple(coord)] = data[tuple(src)]
                if len(nd.outputs) != 1:
                    raise XmnpuError("E_GRAPH", "GatherElements expects 1 output", node=nd.name, op=op)

                env[nd.outputs[0]] = out
                continue
            if op == "GatherND":
                if len(ins) != 2:
                    raise XmnpuError("E_GRAPH", "GatherND interpret expects 2 inputs", node=nd.name, op=op)
                data, indices = ins
                data = np.asarray(data)
                indices = np.asarray(indices)
                if indices.dtype != np.int64:
                    raise XmnpuError("E_DTYPE", "GatherND indices must be int64 at interpret time", node=nd.name, op=op)
                drank = data.ndim
                irank = indices.ndim
                if drank < 1:
                    raise XmnpuError("E_SHAPE_INFER", "GatherND data must have rank >= 1", node=nd.name, op=op)
                if irank < 1:
                    raise XmnpuError("E_SHAPE_INFER", "GatherND indices must have rank >= 1", node=nd.name, op=op)
                batch_dims = int(nd.attrs.get("batch_dims", 0))
                if batch_dims != 0:
                    raise XmnpuError("E_ATTR_VALUE",
                                     "GatherND interpret MVP supports batch_dims=0 only (got %d)" % batch_dims,
                                     node=nd.name, op=op)
                K = int(indices.shape[-1])
                if K < 0 or K > drank:
                    raise XmnpuError("E_SHAPE_MISMATCH",
                                     "GatherND indices last dim K=%d must be in [0, rank(data)=%d]" % (K, drank),
                                     node=nd.name, op=op)
                out_shape = tuple(int(x) for x in indices.shape[:-1]) + tuple(int(x) for x in data.shape[K:])
                out = np.empty(out_shape, dtype=data.dtype)
                nrows = int(np.prod(indices.shape[:-1])) if indices.shape[:-1] else 1
                flat_idx = indices.reshape(nrows, K)
                out_flat = out.reshape((nrows,) + tuple(int(x) for x in data.shape[K:]))
                for row_i in range(flat_idx.shape[0]):
                    key = []
                    for axis in range(K):
                        idxv = int(flat_idx[row_i, axis])
                        dim = int(data.shape[axis])
                        orig = idxv
                        if idxv < 0:
                            idxv = idxv + dim
                        if idxv < 0 or idxv >= dim:
                            raise XmnpuError("E_INDEX_OOB",
                                             "GatherND index out of bounds (row=%d axis=%d index=%d dim=%d)" % (row_i, axis, orig, dim),
                                             node=nd.name, op=op)
                        key.append(idxv)
                    # gather slice
                    if K == 0:
                        src = data
                    else:
                        src = data[tuple(key)]
                    if out_shape == ():
                        out[()] = src
                    else:
                        out_flat[row_i] = src
                if len(nd.outputs) != 1:
                    raise XmnpuError("E_GRAPH", "GatherND expects 1 output", node=nd.name, op=op)
                env[nd.outputs[0]] = np.array(out, copy=False)

                continue
            if op == "Identity":
                if len(ins) != 1 or len(nd.outputs) != 1:
                    raise XmnpuError("E_GRAPH", "Identity interpret expects 1 input/1 output", node=nd.name, op=op)
                env[nd.outputs[0]] = np.array(ins[0], copy=True)
                continue
            if op == "Erf":
                if len(ins) != 1 or len(nd.outputs) != 1:
                    raise XmnpuError("E_GRAPH", "Erf interpret expects 1 input/1 output", node=nd.name, op=op)
                x = np.asarray(ins[0])
                if x.dtype not in (np.float16, np.float32, np.float64):
                    raise XmnpuError("E_DTYPE", "Erf interpret requires float input, got %r" % (str(x.dtype),), node=nd.name, op=op)
                # vectorized math.erf computes in float64; cast back to input dtype (f16/f32 preserved).
                y = np.vectorize(math.erf, otypes=[np.float64])(x.astype(np.float64)).astype(x.dtype)
                env[nd.outputs[0]] = y
                continue
            if op in ("ArgMax", "ArgMin"):
                if len(ins) != 1 or len(nd.outputs) != 1:
                    raise XmnpuError("E_GRAPH", f"{op} interpret expects 1 input/1 output", node=nd.name, op=op)
                data = np.asarray(ins[0])
                rank = data.ndim
                if rank < 1:
                    raise XmnpuError("E_SHAPE_INFER", f"{op} input must have rank >= 1 (got scalar)", node=nd.name, op=op)
                axis = int(nd.attrs.get("axis", 0))
                keepdims = int(nd.attrs.get("keepdims", 1))
                select_last_index = int(nd.attrs.get("select_last_index", 0))
                if keepdims not in (0, 1):
                    raise XmnpuError("E_ATTR_VALUE", f"{op} keepdims must be 0 or 1, got {keepdims}", node=nd.name, op=op)
                if select_last_index not in (0, 1):
                    raise XmnpuError("E_ATTR_VALUE", f"{op} select_last_index must be 0 or 1, got {select_last_index}", node=nd.name, op=op)
                if axis < -rank or axis >= rank:
                    raise XmnpuError("E_ATTR_VALUE", f"{op} axis {axis} out of range for rank {rank}", node=nd.name, op=op)
                ax = axis + rank if axis < 0 else axis
                if select_last_index == 1:
                    flipped = np.flip(data, axis=ax)
                    idx = np.argmin(flipped, axis=ax) if op == "ArgMin" else np.argmax(flipped, axis=ax)
                    idx = (data.shape[ax] - 1) - idx
                else:
                    idx = np.argmin(data, axis=ax) if op == "ArgMin" else np.argmax(data, axis=ax)
                if keepdims:
                    idx = np.expand_dims(idx, axis=ax)
                env[nd.outputs[0]] = idx.astype(np.int64)
                continue
            if op == "TopK":
                if len(ins) != 2:
                    raise XmnpuError("E_GRAPH", "TopK interpret expects 2 inputs (X, K)", node=nd.name, op=op)
                if len(nd.outputs) != 2:
                    raise XmnpuError("E_GRAPH", "TopK interpret expects 2 outputs (Values, Indices)", node=nd.name, op=op)
                x = np.asarray(ins[0])
                k_arr = np.asarray(ins[1])
                if k_arr.dtype != np.int64:
                    # allow integer types that can be represented as int64 for safety? keep strict like Scatter*.
                    if not np.issubdtype(k_arr.dtype, np.integer):
                        raise XmnpuError("E_DTYPE", "TopK K must be int64 at interpret time, got %r" % (str(k_arr.dtype),), node=nd.name, op=op)
                    k_arr = k_arr.astype(np.int64)
                if tuple(int(v) for v in k_arr.shape) != (1,):
                    raise XmnpuError("E_ATTR_VALUE", "TopK K must be a 1-D single-element tensor (shape [1]) at interpret time, got shape %r" % (list(k_arr.shape),), node=nd.name, op=op)
                k = int(k_arr.reshape(-1)[0])
                rank = x.ndim
                if rank < 1:
                    raise XmnpuError("E_SHAPE_INFER", "TopK requires input rank >= 1", node=nd.name, op=op)
                axis_raw = int((nd.attrs or {}).get("axis", -1))
                axis = axis_raw + rank if axis_raw < 0 else axis_raw
                if axis < 0 or axis >= rank:
                    raise XmnpuError("E_ATTR_VALUE", "TopK axis %d out of range for rank %d" % (axis_raw, rank), node=nd.name, op=op)
                largest = int((nd.attrs or {}).get("largest", 1))
                sorted_attr = int((nd.attrs or {}).get("sorted", 1))
                if largest not in (0, 1):
                    raise XmnpuError("E_ATTR_VALUE", "TopK largest must be 0 or 1, got %r" % (largest,), node=nd.name, op=op)
                if sorted_attr not in (0, 1):
                    raise XmnpuError("E_ATTR_VALUE", "TopK sorted must be 0 or 1, got %r" % (sorted_attr,), node=nd.name, op=op)
                dim = int(x.shape[axis])
                if k < 1 or k > dim:
                    raise XmnpuError("E_ATTR_VALUE", "TopK k=%d out of range for axis dim %d (axis=%d, shape=%r)" % (k, dim, axis, list(x.shape)), node=nd.name, op=op)
                x_m = np.moveaxis(x, axis, -1)
                flat = x_m.reshape(-1, dim)
                vals_out = np.empty((flat.shape[0], k), dtype=x.dtype)
                idx_out = np.empty((flat.shape[0], k), dtype=np.int64)
                for r_i in range(flat.shape[0]):
                    row = flat[r_i]
                    idxs = np.arange(dim, dtype=np.int64)
                    # Primary key by value (desc for largest, asc for smallest), secondary by original index asc (tie: lower index first).
                    row_key = row.astype(np.float64) if row.dtype != np.float64 else row
                    if largest == 1:
                        order = np.lexsort((idxs, -row_key))
                    else:
                        order = np.lexsort((idxs, row_key))
                    sel = order[:k].copy()
                    if sorted_attr == 1:
                        sel_key = row[sel].astype(np.float64) if row.dtype != np.float64 else row[sel]
                        sel_idx = idxs[sel]
                        if largest == 1:
                            sel = sel[np.lexsort((sel_idx, -sel_key))]
                        else:
                            sel = sel[np.lexsort((sel_idx, sel_key))]
                    # sorted==0: deterministic selection order (value then index) is kept; ONNX order is undefined.
                    vals_out[r_i] = row[sel]
                    idx_out[r_i] = sel
                out_shape = list(x_m.shape[:-1]) + [k]
                values = np.moveaxis(vals_out.reshape(out_shape), -1, axis)
                indices = np.moveaxis(idx_out.reshape(out_shape), -1, axis)
                env[nd.outputs[0]] = np.array(values, copy=False).astype(x.dtype, copy=False)
                env[nd.outputs[1]] = np.array(indices, dtype=np.int64, copy=False)
                continue
            if op == "CumSum":
                if len(ins) != 2 or len(nd.outputs) != 1:
                    raise XmnpuError("E_GRAPH", "CumSum interpret expects 2 inputs (X, axis) / 1 output", node=nd.name, op=op)
                x = np.asarray(ins[0])
                if x.ndim < 1:
                    raise XmnpuError("E_SHAPE_INFER", "CumSum requires input X rank >= 1 (got scalar)", node=nd.name, op=op)
                allowed_np = {np.dtype(numpy_dtype(d)) for d in CUMSUM_DTYPES}
                if x.dtype not in allowed_np:
                    raise XmnpuError("E_DTYPE", "CumSum interpret supports %r, got %r" % (sorted(CUMSUM_DTYPES), str(x.dtype)), node=nd.name, op=op)
                axis_arr = np.asarray(ins[1])
                if axis_arr.dtype not in (np.int32, np.int64):
                    raise XmnpuError("E_DTYPE", "CumSum axis must be int32/int64 at interpret time, got %r" % (str(axis_arr.dtype),), node=nd.name, op=op)
                if axis_arr.ndim != 0:
                    raise XmnpuError("E_SHAPE_INFER", "CumSum axis must be a scalar (rank-0) tensor at interpret time, got rank %d" % axis_arr.ndim, node=nd.name, op=op)
                axis_raw = int(axis_arr.reshape(-1)[0])
                axis = axis_raw + x.ndim if axis_raw < 0 else axis_raw
                if axis < 0 or axis >= x.ndim:
                    raise XmnpuError("E_ATTR_VALUE", "CumSum axis %d out of range for rank %d" % (axis_raw, x.ndim), node=nd.name, op=op)
                exclusive = int((nd.attrs or {}).get("exclusive", 0))
                reverse = int((nd.attrs or {}).get("reverse", 0))
                if exclusive not in (0, 1):
                    raise XmnpuError("E_ATTR_VALUE", "CumSum exclusive must be 0 or 1, got %r" % (exclusive,), node=nd.name, op=op)
                if reverse not in (0, 1):
                    raise XmnpuError("E_ATTR_VALUE", "CumSum reverse must be 0 or 1, got %r" % (reverse,), node=nd.name, op=op)
                env[nd.outputs[0]] = cumsum_host(x, axis, exclusive, reverse)
                continue

            if op == "Range":
                # P1 MVP: scalar start/limit/delta (const-folded at import); the
                # interpreter recomputes the constant with reference semantics.
                if len(ins) != 3 or len(nd.outputs) != 1:
                    raise XmnpuError("E_GRAPH", "Range interpret expects 3 inputs (start, limit, delta) and 1 output", node=nd.name, op=op)
                start_a = np.asarray(ins[0]); limit_a = np.asarray(ins[1]); delta_a = np.asarray(ins[2])
                if start_a.dtype != limit_a.dtype or start_a.dtype != delta_a.dtype:
                    raise XmnpuError("E_DTYPE", "Range start/limit/delta must share a single dtype T at interpret time, got %r/%r/%r" % (str(start_a.dtype), str(limit_a.dtype), str(delta_a.dtype)), node=nd.name, op=op)
                for _nm, _a in (("start", start_a), ("limit", limit_a), ("delta", delta_a)):
                    if _a.size != 1:
                        raise XmnpuError("E_SHAPE_INFER", "Range interpret expects scalar %s, got shape %r" % (_nm, list(_a.shape)), node=nd.name, op=op)
                _start = start_a.reshape(-1)[0]; _limit = limit_a.reshape(-1)[0]; _delta = delta_a.reshape(-1)[0]
                if _delta == 0:
                    raise XmnpuError("E_ATTR_VALUE", "Range delta must be non-zero at interpret time, got 0", node=nd.name, op=op)
                env[nd.outputs[0]] = range_host(_start, _limit, _delta, start_a.dtype)
                continue

            if op == "OneHot":
                # P1 MVP: int32/int64 indices (values may be dynamic), const scalar
                # depth > 0, const 1-D values [off, on]; output dtype = values dtype.
                if len(ins) != 3 or len(nd.outputs) != 1:
                    raise XmnpuError("E_GRAPH", "OneHot interpret expects 3 inputs (indices, depth, values) and 1 output", node=nd.name, op=op)
                indices = np.asarray(ins[0]); depth_a = np.asarray(ins[1]); values = np.asarray(ins[2])
                if indices.dtype not in (np.int32, np.int64):
                    raise XmnpuError("E_DTYPE", "OneHot indices must be int32/int64 at interpret time, got %r" % (str(indices.dtype),), node=nd.name, op=op)
                if depth_a.size != 1:
                    raise XmnpuError("E_SHAPE_INFER", "OneHot depth must be a scalar at interpret time, got shape %r" % (list(depth_a.shape),), node=nd.name, op=op)
                if not np.issubdtype(depth_a.dtype, np.integer):
                    raise XmnpuError("E_DTYPE", "OneHot depth must be an integer at interpret time, got %r" % (str(depth_a.dtype),), node=nd.name, op=op)
                depth = int(depth_a.reshape(-1)[0])
                if depth <= 0:
                    raise XmnpuError("E_ATTR_VALUE", "OneHot depth must be positive, got %d" % (depth,), node=nd.name, op=op)
                if values.ndim != 1 or values.shape[0] != 2:
                    raise XmnpuError("E_SHAPE_INFER", "OneHot values must be 1-D length 2 [off, on], got shape %r" % (list(values.shape),), node=nd.name, op=op)
                axis_raw = int((nd.attrs or {}).get("axis", -1))
                rank = indices.ndim
                if axis_raw < -(rank + 1) or axis_raw > rank + 1:
                    raise XmnpuError("E_ATTR_VALUE", "OneHot axis %d out of range [-%d, %d] for rank %d" % (axis_raw, rank + 1, rank + 1, rank), node=nd.name, op=op)
                env[nd.outputs[0]] = onehot_host(indices, depth, values, axis_raw)
                continue

            raise XmnpuError("E_UNSUPPORTED_OP",
                             "interpret: op %r is not supported by minimal IR host interpreter" % (op,),
                             node=nd.name, op=op)
        out = {}
        for name in g.outputs:
            if name not in env:
                raise XmnpuError("E_GRAPH", "interpret: missing output %r" % (name,))
            out[name] = np.array(env[name], copy=True)
        return out


__all__ = [
    "IR_VERSION", "MIN_OPSET", "MAX_OPSET", "MAX_RANK", "MAX_NUMEL",
    "DTypeInfo", "DTYPES", "DTYPE_ALIASES", "FLOAT_DTYPES", "FP8_DTYPES",
    "SIGNED_INT_DTYPES", "UNSIGNED_INT_DTYPES", "INT_DTYPES", "NUMERIC_DTYPES",
    "ARITH_DTYPES", "REAL_FLOAT_DTYPES", "RANGE_DTYPES", "ONNX_ELEM_TO_DTYPE", "DTYPE_TO_ONNX_ELEM",
    "canonical_dtype", "dtype_info", "numpy_dtype", "array_to_bytes",
    "bytes_to_array", "numel_of", "nbytes_of", "range_host", "range_length", "onehot_host",
    "DIAGNOSTIC_CODES", "Diagnostic", "XmnpuError",
    "P0_LOWERABLE_OPS", "REQUIRED_OPS", "EXTRA_OPS", "OP_CATEGORY", "IR_OPS",
    "COM_MICROSOFT_DOMAIN", "COM_MICROSOFT_OPS",
    "CUMSUM_DTYPES", "cumsum_host",
    "op_is_lowerable", "Value", "Node", "Graph",
]


if __name__ == "__main__":  # tiny self-check
    g = Graph(name="demo")
    g.add_input("x", "f32", (1, 4))
    g.add_const("b", "f32", (4,), [1.0, 2.0, 3.0, 4.0])
    g.add_node("Add", ["x", "b"], ["s"], name="add0")
    g.add_output("s")
    g.add_value("s", "f32", (1, 4))
    print("summary:", g.summary())
    print("verify:", g.verify())
    text = g.to_json(indent=None)
    g2 = Graph.from_json(text)
    assert g2.to_json(indent=None) == text
    print("roundtrip OK:", len(text), "bytes")
