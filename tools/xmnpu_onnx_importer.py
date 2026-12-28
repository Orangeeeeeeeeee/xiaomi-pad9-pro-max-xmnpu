#!/usr/bin/env python3
"""xmnpu ONNX importer v2 --- ONNX (opset 13-17, static shape) -> xmnpu IR v2.

Pipeline
--------
    ONNX ModelProto (path / bytes / ModelProto)
        -> opset / dtype / static-shape validation
        -> per-node shape inference (opset 13-17 rule table with a small
           superset for newer/legacy attributes; see notes/xmnpu-ir-v2.md)
        -> best-effort constant folding (initializers and folded values)
        -> xmnpu_ir.Graph (verified)

Design rules
------------
* No silent fallback: unsupported ops, dtypes, attributes, dynamic dims and
  malformed graphs raise ``xmnpu_ir.XmnpuError`` with a structured
  ``E_*`` diagnostic (code / node / op / message / hint).
* Static shapes only.  Dynamic / symbolic dims in ``graph.input`` must be
  bound through ``shape=...``, ``default_dims=...`` or ``default_batch=...``
  and are staticised in the IR (``E_DYNAMIC_SHAPE`` otherwise).
* Folding is a pure optimisation: when disabled (``fold_constants=False``)
  or skipped (size / unsafe), the corresponding node stays in the IR.
  ``Shape`` / ``ConstantOfShape`` are marked ``fold_always`` so shape
  computations stay constant; their folded outputs are ordinary constants.
* Multi-output nodes in the supported subset: Split (variadic) and
  QuantizeLinear/DequantizeLinear are single-output; TopK produces two
  outputs (Values/Indices). MaxPool second (Indices) output,
  BatchNormalization training outputs and extra outputs on all other ops
  (except Split/TopK) are rejected with ``E_ATTR_VALUE``.

Public API (for the CLI / graph compiler)
-----------------------------------------
    import_onnx(source, *, shape=None, default_batch=None, default_dims=None,
                fold_constants=True, max_rank=8, max_numel=2**31-1,
                fold_max_elems=1<<20, verify=True, seed=0) -> Graph
    OnnxImporter(...).import_model(model, verify=True) -> Graph
    parse_shape_spec(value) -> Dict[str, Tuple[Optional[int], ...]]
    parse_default_dims(value) -> Dict[str, int]
    lowerable_diagnostics(graph) -> List[Diagnostic]      # P0 legacy lowering gate
    assert_lowerable(graph) -> None
    to_legacy_ir(graph, *, onnx_source=None, input_hex=None) -> legacy IR dict
    implemented_ops() -> List[str]
    IMPLEMENTED_OPS: frozenset[str]
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import onnx
from onnx import AttributeProto, ModelProto, TensorProto, numpy_helper

from xmnpu_ir import (
    ARITH_DTYPES,
    COM_MICROSOFT_DOMAIN,
    COM_MICROSOFT_OPS,
    CUMSUM_DTYPES,
    DIAGNOSTIC_CODES,
    DTYPE_TO_ONNX_ELEM,
    DTYPES,
    FLOAT_DTYPES,
    FP8_DTYPES,
    INT_DTYPES,
    IR_OPS,
    IR_VERSION,
    MAX_NUMEL,
    MAX_OPSET,
    MAX_RANK,
    MIN_OPSET,
    ONNX_ELEM_TO_DTYPE,
    P0_LOWERABLE_OPS,
    RANGE_DTYPES,
    REAL_FLOAT_DTYPES,
    Diagnostic,
    Graph,
    XmnpuError,
    bytes_to_array,
    canonical_dtype,
    cumsum_host,
    dtype_info,
    nbytes_of,
    numel_of,
    numpy_dtype,
    onehot_host,
    op_is_lowerable,
    range_host,
    range_length,
)

__all__ = [
    "IMPORTER_VERSION",
    "DEFAULT_FOLD_MAX_ELEMS",
    "IMPLEMENTED_OPS",
    "implemented_ops",
    "parse_shape_spec",
    "parse_default_dims",
    "OnnxImporter",
    "import_onnx",
    "lowerable_diagnostics",
    "assert_lowerable",
    "to_legacy_ir",
]

IMPORTER_VERSION = "2.0"
DEFAULT_FOLD_MAX_ELEMS = 1 << 20  # 1,048,576 elements (~4 MiB f32) per folded tensor

_MISSING = object()


class _FoldSkip(Exception):
    """Internal: constant folding not performed for this node."""


@dataclass
class _OpResult:
    specs: List[Tuple[str, Tuple[int, ...]]]
    inputs: List[str]
    attrs: Dict[str, Any] = field(default_factory=dict)
    fold: Optional[Callable[[Callable[[str], np.ndarray]], List[Any]]] = None
    fold_always: bool = False
    # Optional canonical IR op name when the ONNX op lowers to a different IR op
    # (e.g. CastLike -> Cast with attrs["to"]).
    op: Optional[str] = None
    # Optional explicit IR domain ("com.microsoft"); default is "ai.onnx".
    domain: Optional[str] = None


@dataclass
class _TensorAttr:
    dtype: str
    shape: Tuple[int, ...]
    raw: bytes


# ---------------------------------------------------------------------------
# Small generic helpers
# ---------------------------------------------------------------------------
def _fail(code: str, message: str, *, hint: Optional[str] = None) -> None:
    raise XmnpuError(code, message, hint=hint)


def _enrich_error(exc: XmnpuError, node: Optional[str], op: Optional[str]) -> XmnpuError:
    """Attach node/op context to diagnostics that lack it."""
    diags: List[Diagnostic] = []
    for d in exc.diagnostics:
        diags.append(Diagnostic(d.code, d.message, d.node or node, d.op or op, d.hint))
    return XmnpuError(
        exc.code, exc.message,
        node=exc.node or node, op=exc.op or op, hint=exc.hint,
        diagnostics=diags,
    )


def _array_to_raw(arr: Any, dtype: str) -> bytes:
    """Convert a numpy array to little-endian raw bytes of IR dtype."""
    dt = canonical_dtype(dtype)
    a = np.asarray(arr)
    if dt == "bool":
        return np.ascontiguousarray(a.astype(np.bool_)).tobytes()
    target = numpy_dtype(dt)
    with np.errstate(all="ignore"):
        cast = a.astype(target, copy=False)
    return np.ascontiguousarray(cast).tobytes()


def _check_rank_numel(rank: int, numel: int, what: str, *, max_rank: int, max_numel: int,
                      fail: Callable[..., Any]) -> None:
    if rank > max_rank:
        fail("E_LIMIT", f"{what}: rank {rank} exceeds max_rank {max_rank}",
             hint="raise max_rank if this model really needs higher-rank tensors")
    if numel > max_numel:
        fail("E_LIMIT", f"{what}: numel {numel} exceeds max_numel {max_numel}",
             hint="raise max_numel if this model really needs larger tensors")


def _decode_tensor_proto(tensor: Any, what: str, fail: Callable[..., Any]) -> Tuple[str, Tuple[int, ...], bytes]:
    """Decode an ONNX TensorProto into (IR dtype, static shape, raw bytes)."""
    if not isinstance(tensor, TensorProto):
        fail("E_ATTR_VALUE", f"{what}: expected a tensor, got {type(tensor).__name__}")
    et = int(tensor.data_type)
    dtype = ONNX_ELEM_TO_DTYPE.get(et)
    if dtype is None:
        fail("E_DTYPE", f"{what}: ONNX tensor elem_type {et} is not supported in v1",
             hint="supported element types: " + ", ".join(
                 f"{k}={v}" for k, v in sorted(ONNX_ELEM_TO_DTYPE.items())))
    dims = tuple(int(d) for d in tensor.dims)
    if any(d < 0 for d in dims):
        fail("E_SHAPE_INFER", f"{what}: negative dimension in tensor shape {list(dims)}")
    n = numel_of(dims)
    expected = n * dtype_info(dtype).itemsize
    if len(dims) > MAX_RANK:
        fail("E_LIMIT", f"{what}: tensor rank {len(dims)} exceeds max_rank {MAX_RANK}")
    if n > MAX_NUMEL:
        fail("E_LIMIT", f"{what}: tensor numel {n} exceeds max_numel {MAX_NUMEL}")
    if tensor.data_location == TensorProto.EXTERNAL:
        try:
            arr = np.asarray(numpy_helper.to_array(tensor))
        except Exception as exc:
            fail("E_MODEL_PARSE",
                 f"{what}: cannot load external tensor data ({type(exc).__name__}: {exc})",
                 hint="external-data ONNX models must be loaded from a file path with their data files available on disk")
        if arr.size != n or tuple(arr.shape) != dims:
            fail("E_MODEL_PARSE", f"{what}: external tensor shape {list(arr.shape)} does not match dims {list(dims)}")
        raw = _array_to_raw(arr, dtype)
        return dtype, dims, raw
    raw_data = bytes(tensor.raw_data)
    if len(raw_data) == expected:
        if dtype == "bool":
            raw_data = bytes(1 if b else 0 for b in raw_data)
        return dtype, dims, raw_data
    # Typed field (float_data/int32_data/...) or empty tensor; let onnx decode it.
    try:
        arr = np.asarray(numpy_helper.to_array(tensor))
    except Exception as exc:
        fail("E_MODEL_PARSE",
             f"{what}: cannot decode tensor data (raw_data has {len(raw_data)} bytes, expected {expected}; "
             f"{type(exc).__name__}: {exc})",
             hint="external data must be loaded with the model file path; corrupt/truncated raw_data is not recoverable")
    if arr.size != n or tuple(arr.shape) != dims:
        fail("E_MODEL_PARSE", f"{what}: decoded tensor shape {list(arr.shape)} does not match dims {list(dims)}")
    return dtype, dims, _array_to_raw(arr, dtype)


def _describe_elem(et: int) -> str:
    try:
        return str(TensorProto.DataType.Name(et))
    except Exception:
        return f"elem_type_{et}"


def _broadcast_shapes(*shapes: Sequence[int]) -> Tuple[int, ...]:
    """Numpy-style broadcasting of static shapes; raises ValueError on mismatch."""
    nd = max((len(s) for s in shapes), default=0)
    out: List[int] = []
    for i in range(nd):
        dim = 1
        for s in shapes:
            k = len(s) - nd + i
            if k < 0:
                continue
            d = int(s[k])
            if d == dim:
                continue
            if d == 1:
                continue
            if dim == 1:
                dim = d
            else:
                raise ValueError(
                    "shapes are not broadcastable at axis %d: %s"
                    % (i, " vs ".join(str(list(x)) for x in shapes)))
        out.append(dim)
    return tuple(out)


def _norm_axis(axis: int, rank: int, what: str, *, allow_rank: bool = False) -> int:
    """Normalise a possibly-negative axis into [0, rank[-1]]."""
    hi = rank if allow_rank else rank - 1
    if axis < -rank or axis > hi:
        raise ValueError("%s axis %d out of range for rank %d" % (what, axis, rank))
    return axis + rank if axis < 0 else axis


def _float_calc(a: np.ndarray) -> np.ndarray:
    if a.dtype == np.float16:
        return a.astype(np.float32)
    return a


def _clean_attr_value(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _clean_attr_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean_attr_value(v) for v in value]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def _clean_attrs(attrs: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    return {str(k): _clean_attr_value(v) for k, v in (attrs or {}).items()}


# ---------------------------------------------------------------------------
# --shape / --default-dims parsing
# ---------------------------------------------------------------------------
def _parse_one_dim_text(tok: str, *, where: str) -> Optional[int]:
    t = tok.strip()
    if t in ("", "?", "-1", "None", "none", "dynamic", "*"):
        return None
    try:
        v = int(t, 0)
    except ValueError:
        raise XmnpuError(
            "E_SHAPE_INFER",
            f"cannot parse dimension {tok!r} in {where}",
            hint="use concrete non-negative integers, or '?' / '-1' for unbound dynamic dims",
        )
    if v < 0:
        raise XmnpuError("E_SHAPE_INFER", f"negative dimension {v} in {where}")
    return v


def _parse_dims_seq(dims: Any, *, where: str) -> Tuple[Optional[int], ...]:
    if isinstance(dims, str):
        text = dims.strip()
        if text in ("", "()", "scalar"):
            return ()
        if text.startswith("(") and text.endswith(")"):
            text = text[1:-1].strip()
        # 'x' / '*' / ',' separators (commas only inside a JSON-ish list/dict form)
        toks = [t for t in text.replace("*", "x").replace(",", "x").split("x")]
        return tuple(_parse_one_dim_text(t, where=where) for t in toks)
    if isinstance(dims, (list, tuple)):
        out: List[Optional[int]] = []
        for d in dims:
            if d is None or isinstance(d, str):
                out.append(_parse_one_dim_text(str(d) if d is not None else "", where=where))
            elif isinstance(d, bool) or not isinstance(d, (int, np.integer)):
                raise XmnpuError("E_SHAPE_INFER", f"invalid dimension {d!r} in {where} (expected int, '?' or null)")
            else:
                v = int(d)
                if v < 0:
                    raise XmnpuError("E_SHAPE_INFER", f"negative dimension {v} in {where}")
                out.append(v)
        return tuple(out)
    raise XmnpuError(
        "E_SHAPE_INFER",
        f"invalid shape specification for {where}: {dims!r}",
        hint="provide a dict {input_name: [d0, d1, ...]} or 'input=d0xd1' / JSON",
    )


def parse_shape_spec(shape: Any) -> Dict[str, Tuple[Optional[int], ...]]:
    """Normalise a --shape argument into {input_name: (dim, ...)} (None = unbound).

    Accepted forms:
      * None / {}                      -> no bindings
      * dict {name: dims}              -> dims list/tuple or "1x3x224x224" string
      * JSON object string '{"x": [1, 3, 224, 224]}'
      * compact string "x=1x3x224x224;y=1x10"  (also ',' between bindings when '=' present)
    """
    if shape is None:
        return {}
    obj: Any = shape
    if isinstance(shape, str):
        text = shape.strip()
        if not text:
            return {}
        if text.startswith("{"):
            try:
                obj = json.loads(text)
            except Exception as exc:
                raise XmnpuError("E_SHAPE_INFER", f"cannot parse --shape JSON: {exc}",
                                 hint='use e.g. --shape "x=1x3x224x224" or --shape \'{"x":[1,3,224,224]}\'')
        else:
            out: Dict[str, Tuple[Optional[int], ...]] = {}
            tokens = [t.strip() for t in text.replace(";", ",").split(",") if t.strip()]
            for tok in tokens:
                if "=" not in tok:
                    raise XmnpuError(
                        "E_SHAPE_INFER",
                        f"cannot parse --shape token {tok!r}",
                        hint='use --shape "input=1x3x224x224" (multiple bindings separated by "," or ";")',
                    )
                name, dims_text = tok.split("=", 1)
                name = name.strip()
                if not name:
                    raise XmnpuError("E_SHAPE_INFER", f"empty input name in --shape token {tok!r}")
                if name in out:
                    raise XmnpuError("E_SHAPE_INFER", f"duplicate shape override for input {name!r}")
                out[name] = _parse_dims_seq(dims_text, where=f"shape[{name!r}]")
            return out
    if isinstance(obj, dict):
        out = {}
        for name, dims in obj.items():
            if not isinstance(name, str) or not name:
                raise XmnpuError("E_SHAPE_INFER", f"shape override keys must be non-empty input names, got {name!r}")
            if name in out:
                raise XmnpuError("E_SHAPE_INFER", f"duplicate shape override for input {name!r}")
            out[name] = _parse_dims_seq(dims, where=f"shape[{name!r}]")
        return out
    raise XmnpuError(
        "E_SHAPE_INFER",
        f"unsupported shape specification type {type(shape).__name__}",
        hint="pass a dict {input_name: [dims...]} or a string 'input=1x3x224x224'",
    )


def parse_default_dims(value: Any) -> Dict[str, int]:
    """Normalise --default-dims into {symbol_name: int}.

    Accepted forms: None, dict {symbol: int}, JSON object string, or
    "symbol=1,symbol2=4" / "symbol=1;symbol2=4".
    """
    if value is None:
        return {}
    obj: Any = value
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return {}
        if text.startswith("{"):
            try:
                obj = json.loads(text)
            except Exception as exc:
                raise XmnpuError("E_SHAPE_INFER", f"cannot parse --default-dims JSON: {exc}",
                                 hint='use e.g. --default-dims "batch_size=1"')
        else:
            obj = {}
            for tok in [t.strip() for t in text.replace(";", ",").split(",") if t.strip()]:
                if "=" not in tok:
                    raise XmnpuError("E_SHAPE_INFER", f"cannot parse --default-dims token {tok!r}",
                                     hint='use --default-dims "batch_size=1,seq=128"')
                k, v = tok.split("=", 1)
                obj[k.strip()] = v.strip()
    if not isinstance(obj, dict):
        raise XmnpuError("E_SHAPE_INFER", f"default_dims must be a dict or string, got {type(obj).__name__}")
    out: Dict[str, int] = {}
    for k, v in obj.items():
        if not isinstance(k, str) or not k:
            raise XmnpuError("E_SHAPE_INFER", f"default_dims keys must be non-empty symbolic dim names, got {k!r}")
        try:
            iv = int(v)
        except Exception:
            raise XmnpuError("E_SHAPE_INFER", f"default_dims[{k!r}] must be an integer, got {v!r}")
        if isinstance(v, bool) or iv < 0:
            raise XmnpuError("E_SHAPE_INFER", f"default_dims[{k!r}] must be a non-negative integer, got {v!r}")
        out[k] = iv
    return out


parse_dims = parse_default_dims


# ---------------------------------------------------------------------------
# Node attribute decoding (ONNX AttributeProto -> plain JSON-safe values)
# ---------------------------------------------------------------------------
def _decode_attrs(node: Any, ctx: "_Ctx") -> Dict[str, Any]:
    attrs: Dict[str, Any] = {}
    for a in node.attribute:
        nm = a.name
        if nm in attrs:
            ctx.fail("E_ATTR_VALUE", f"duplicate attribute {nm!r} on node {ctx.name!r}")
        t = a.type
        if t == AttributeProto.FLOAT:
            attrs[nm] = float(a.f)
        elif t == AttributeProto.INT:
            attrs[nm] = int(a.i)
        elif t == AttributeProto.STRING:
            try:
                attrs[nm] = a.s.decode("utf-8")
            except UnicodeDecodeError:
                ctx.fail("E_ATTR_VALUE", f"attribute {nm!r} string is not valid UTF-8")
        elif t == AttributeProto.TENSOR:
            attrs[nm] = _decode_tensor_attr(a.t, ctx, f"attribute {nm!r}")
        elif t == AttributeProto.FLOATS:
            attrs[nm] = [float(x) for x in a.floats]
        elif t == AttributeProto.INTS:
            attrs[nm] = [int(x) for x in a.ints]
        elif t == AttributeProto.STRINGS:
            vals = []
            for i, x in enumerate(a.strings):
                try:
                    vals.append(x.decode("utf-8"))
                except UnicodeDecodeError:
                    ctx.fail("E_ATTR_VALUE", f"attribute {nm!r} strings[{i}] is not valid UTF-8")
            attrs[nm] = vals
        elif t in (AttributeProto.GRAPH, AttributeProto.GRAPHS):
            ctx.fail(
                "E_ATTR_VALUE",
                f"subgraph attribute {nm!r} (control-flow body) is not supported in v1",
                hint="v1 non-goals: control-flow ops (If/Loop/Scan); export a straight-line static graph",
            )
        elif t in (AttributeProto.SPARSE_TENSOR, AttributeProto.SPARSE_TENSORS):
            ctx.fail("E_ATTR_VALUE", f"sparse tensor attribute {nm!r} is not supported in v1")
        elif t == AttributeProto.TENSORS:
            ctx.fail("E_ATTR_VALUE", f"tensor-list attribute {nm!r} is not supported in v1")
        elif t == 0:
            ctx.fail("E_ATTR_VALUE", f"attribute {nm!r} has undefined ONNX attribute type")
        else:
            ctx.fail("E_ATTR_VALUE", f"attribute {nm!r} has unsupported ONNX attribute type {t}")
    return attrs


def _decode_tensor_attr(tensor: Any, ctx: "_Ctx", what: str) -> _TensorAttr:
    dtype, dims, raw = _decode_tensor_proto(tensor, what, ctx.fail)
    return _TensorAttr(dtype=dtype, shape=dims, raw=raw)


# ---------------------------------------------------------------------------
# Per-node handler context
# ---------------------------------------------------------------------------
class _Ctx:
    """Per-node view handed to op handlers; raises node/op-attributed errors."""

    def __init__(self, importer: "OnnxImporter", node: Any, name: str, op: str,
                 outputs: Optional[Sequence[str]] = None):
        self.importer = importer
        self.node = node
        self.name = name
        self.op = op
        self.domain = node.domain or ""
        self.attrs: Dict[str, Any] = {}
        self.outputs: List[str] = list(node.output) if outputs is None else list(outputs)

    def fail(self, code: str, message: str, *, hint: Optional[str] = None) -> None:
        raise XmnpuError(code, message, node=self.name, op=self.op, hint=hint)

    # -- shapes / dtypes -----------------------------------------------------
    def dtype(self, value_name: str) -> str:
        return self.importer.env[value_name][0]

    def shape(self, value_name: str) -> Tuple[int, ...]:
        return self.importer.env[value_name][1]

    # -- inputs --------------------------------------------------------------
    def iname(self, idx: int, *, required: bool = True, what: Optional[str] = None) -> Optional[str]:
        ins = self.node.input
        if idx >= len(ins) or not ins[idx]:
            if required:
                lbl = f" ({what})" if what else ""
                raise XmnpuError(
                    "E_GRAPH",
                    f"{self.op} node {self.name!r} is missing required input {idx}{lbl}",
                    node=self.name, op=self.op,
                    hint="required ONNX input is absent or encoded as an empty name",
                )
            return None
        return ins[idx]

    def check_inputs(self, nmin: int, nmax: int) -> None:
        n = len(self.node.input)
        if n > nmax:
            self.fail("E_GRAPH", f"{self.op} expects at most {nmax} input(s), got {n}")
        if n < nmin:
            self.fail("E_GRAPH", f"{self.op} expects at least {nmin} input(s), got {n}")
        for i in range(min(nmin, n)):
            if not self.node.input[i]:
                self.fail("E_GRAPH", f"{self.op} is missing required input {i} (empty name)")

    def check_attrs(self, allowed: Sequence[str]) -> None:
        allowed_set = set(allowed)
        unknown = sorted(k for k in self.attrs if k not in allowed_set)
        if unknown:
            newer = [k for k in unknown if k in _OPSET18_ATTRS]
            if newer:
                hint = ("attribute(s) %s were introduced in opset 18+; this importer supports opset 13-17"
                        % ", ".join(repr(k) for k in newer))
            else:
                hint = (f"supported attributes for {self.op}: "
                        + (", ".join(sorted(allowed_set)) if allowed_set else "(none)")) % ()
            self.fail("E_ATTR_VALUE",
                      f"{self.op} attribute(s) not supported in v1: {', '.join(repr(k) for k in unknown)}",
                      hint=hint)

    def check_nouts(self, allowed: Sequence[int]) -> None:
        n = len(self.node.output)
        if n not in set(allowed):
            hint = None
            if n > 1:
                hint = "multi-output variants beyond this subset are not supported in v1"
            elif n == 0:
                hint = "every supported ONNX node must define at least one output"
            self.fail("E_ATTR_VALUE",
                      f"{self.op} node {self.name!r} has {n} output(s); supported output count(s): {sorted(set(allowed))}",
                      hint=hint)

    # -- attributes ----------------------------------------------------------
    def int_attr(self, name: str, default: Any = _MISSING, *, required: bool = False) -> int:
        if name not in self.attrs:
            if required:
                self.fail("E_ATTR_VALUE", f"{self.op} is missing required attribute {name!r}")
            if default is _MISSING:
                self.fail("E_ATTR_VALUE", f"{self.op} requires attribute {name!r}")
            return default
        v = self.attrs[name]
        if isinstance(v, bool) or not isinstance(v, int):
            self.fail("E_ATTR_VALUE",
                      f"{self.op} attribute {name!r} must be an integer, got {type(v).__name__} ({v!r})")
        return int(v)

    def ints_attr(self, name: str, default: Any = _MISSING, *, required: bool = False) -> List[int]:
        if name not in self.attrs:
            if required:
                self.fail("E_ATTR_VALUE", f"{self.op} is missing required attribute {name!r}")
            if default is _MISSING:
                self.fail("E_ATTR_VALUE", f"{self.op} requires attribute {name!r}")
            return list(default)
        v = self.attrs[name]
        if not isinstance(v, list) or any(isinstance(x, bool) or not isinstance(x, int) for x in v):
            self.fail("E_ATTR_VALUE",
                      f"{self.op} attribute {name!r} must be a list of integers, got {v!r}")
        return [int(x) for x in v]

    def float_attr(self, name: str, default: Any = _MISSING, *, required: bool = False,
                   allow_nonfinite: bool = False) -> float:
        if name not in self.attrs:
            if required:
                self.fail("E_ATTR_VALUE", f"{self.op} is missing required attribute {name!r}")
            if default is _MISSING:
                self.fail("E_ATTR_VALUE", f"{self.op} requires attribute {name!r}")
            return float(default)
        v = self.attrs[name]
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            self.fail("E_ATTR_VALUE",
                      f"{self.op} attribute {name!r} must be a number, got {type(v).__name__} ({v!r})")
        f = float(v)
        if not allow_nonfinite and not math.isfinite(f):
            self.fail("E_ATTR_VALUE", f"{self.op} attribute {name!r} must be finite, got {v!r}")
        return f

    def floats_attr(self, name: str, default: Any = _MISSING, *, required: bool = False) -> List[float]:
        if name not in self.attrs:
            if required:
                self.fail("E_ATTR_VALUE", f"{self.op} is missing required attribute {name!r}")
            if default is _MISSING:
                self.fail("E_ATTR_VALUE", f"{self.op} requires attribute {name!r}")
            return [float(x) for x in default]
        v = self.attrs[name]
        if not isinstance(v, list) or any(isinstance(x, bool) or not isinstance(x, (int, float)) for x in v):
            self.fail("E_ATTR_VALUE",
                      f"{self.op} attribute {name!r} must be a list of numbers, got {v!r}")
        out = [float(x) for x in v]
        if any(not math.isfinite(x) for x in out):
            self.fail("E_ATTR_VALUE", f"{self.op} attribute {name!r} must contain finite numbers, got {out}")
        return out

    def str_attr(self, name: str, default: Any = _MISSING, *, required: bool = False) -> str:
        if name not in self.attrs:
            if required:
                self.fail("E_ATTR_VALUE", f"{self.op} is missing required attribute {name!r}")
            if default is _MISSING:
                self.fail("E_ATTR_VALUE", f"{self.op} requires attribute {name!r}")
            return default
        v = self.attrs[name]
        if not isinstance(v, str):
            self.fail("E_ATTR_VALUE",
                      f"{self.op} attribute {name!r} must be a string, got {type(v).__name__} ({v!r})")
        return v

    def bool_attr_int(self, name: str, default: int = 0) -> int:
        if name not in self.attrs:
            return int(default)
        v = self.attrs[name]
        if isinstance(v, bool):
            return int(v)
        if isinstance(v, int) and v in (0, 1):
            return int(v)
        self.fail("E_ATTR_VALUE",
                  f"{self.op} attribute {name!r} must be 0 or 1 (boolean int), got {v!r}")
        return 0

    def tensor_attr(self, name: str, *, required: bool = False) -> Optional[_TensorAttr]:
        if name not in self.attrs:
            if required:
                self.fail("E_ATTR_VALUE", f"{self.op} is missing required tensor attribute {name!r}")
            return None
        v = self.attrs[name]
        if not isinstance(v, _TensorAttr):
            self.fail("E_ATTR_VALUE",
                      f"{self.op} attribute {name!r} must be a tensor, got {type(v).__name__}")
        return v

    # -- compile-time constants ---------------------------------------------
    def const_array(self, name: str, what: str) -> np.ndarray:
        imp = self.importer
        if name not in imp.consts:
            kind = "a runtime value" if name in imp.env else "undefined"
            self.fail(
                "E_DYNAMIC_SHAPE",
                f"{self.op} {what} input {name!r} must be a compile-time constant, but it is {kind}",
                hint="v1 requires static shapes: the shape/axes/repeats parameter must come from an initializer or folded constant",
            )
        return imp._get_const_array(name)

    def const_ints(self, name: str, what: str, *, ndim: Optional[int] = None) -> List[int]:
        dt = self.dtype(name)
        if dt not in INT_DTYPES:
            self.fail(
                "E_DTYPE",
                f"{self.op} {what} input {name!r} must have an integer dtype (int32/int64), got {dt}",
            )
        arr = self.const_array(name, what)
        if ndim is not None and arr.ndim != ndim:
            self.fail(
                "E_SHAPE_INFER",
                f"{self.op} {what} input {name!r} must be a {ndim}-D tensor, got shape {list(arr.shape)}",
            )
        return [int(v) for v in arr.reshape(-1)]

    def const_floats(self, name: str, what: str, *, ndim: Optional[int] = None) -> List[float]:
        dt = self.dtype(name)
        if dt not in FLOAT_DTYPES:
            self.fail(
                "E_DTYPE",
                f"{self.op} {what} input {name!r} must have a floating-point dtype, got {dt}",
            )
        arr = self.const_array(name, what)
        if ndim is not None and arr.ndim != ndim:
            self.fail(
                "E_SHAPE_INFER",
                f"{self.op} {what} input {name!r} must be a {ndim}-D tensor, got shape {list(arr.shape)}",
            )
        return [float(v) for v in arr.reshape(-1)]

    def const_scalar_int(self, name: str, what: str) -> int:
        vals = self.const_ints(name, what)
        if len(vals) != 1:
            self.fail("E_SHAPE_INFER",
                      f"{self.op} {what} input {name!r} must be a scalar (1 element), got {len(vals)} element(s)")
        return vals[0]

    def const_scalar_float(self, name: str, what: str) -> float:
        vals = self.const_floats(name, what)
        if len(vals) != 1:
            self.fail("E_SHAPE_INFER",
                      f"{self.op} {what} input {name!r} must be a scalar (1 element), got {len(vals)} element(s)")
        return vals[0]


_OPSET18_ATTRS = frozenset({
    "axes", "antialias", "keep_aspect_ratio_policy", "num_outputs",
    "noop_with_empty_axes", "training_mode", "saturate", "allowzero",
})

# ===========================================================================
# ONNX -> IR handlers (methods of OnnxImporter)
# ===========================================================================
class _HandlersMixin:
    """All per-op shape inference / validation / folding rules.

    Each handler returns _OpResult(specs, inputs, attrs, fold[, fold_always]).
    Handler names map 1:1 to IR op names (_op_<OpName>).
    """

    # -- dtype helpers -------------------------------------------------------
    def _require_dtype(self, ctx: _Ctx, dt: str, allowed: Sequence[str], what: str) -> None:
        if dt not in allowed:
            ctx.fail(
                "E_DTYPE",
                f"{what} has dtype {dt!r}, expected one of: {', '.join(sorted(allowed))}",
                hint="dtype is outside the supported IR v2 subset for this op",
            )

    def _norm_axis_ctx(self, ctx: _Ctx, axis: int, rank: int, what: str, *, allow_rank: bool = False) -> int:
        try:
            return _norm_axis(axis, rank, what, allow_rank=allow_rank)
        except ValueError as exc:
            ctx.fail("E_ATTR_VALUE", str(exc))
            raise  # unreachable

    # -- cheap constant helpers ---------------------------------------------
    def _static_ints(self, ctx: _Ctx, name: str, what: str, *, ndim: Optional[int] = None) -> List[int]:
        return ctx.const_ints(name, what, ndim=ndim)

    def _static_floats(self, ctx: _Ctx, name: str, what: str, *, ndim: Optional[int] = None) -> List[float]:
        return ctx.const_floats(name, what, ndim=ndim)

    # =======================================================================
    # Element-wise binary / ternary ops
    # =======================================================================
    def _binary_ctx(self, ctx: _Ctx, op: str) -> _OpResult:
        ctx.check_attrs(())
        ctx.check_nouts({1})
        ctx.check_inputs(2, 2)
        a = ctx.iname(0, what="A")
        b = ctx.iname(1, what="B")
        adt = ctx.dtype(a)
        bdt = ctx.dtype(b)
        ash = ctx.shape(a)
        bsh = ctx.shape(b)
        if op == "Pow":
            self._require_dtype(ctx, adt, ARITH_DTYPES, f"Pow base {a!r}")
            self._require_dtype(ctx, bdt, ARITH_DTYPES, f"Pow exponent {b!r}")
            out_dt = adt
        else:
            self._require_dtype(ctx, adt, ARITH_DTYPES, f"{op} input {a!r}")
            if bdt != adt:
                ctx.fail("E_DTYPE",
                         f"{op} inputs {a!r} ({adt}) and {b!r} ({bdt}) must have the same dtype")
            out_dt = adt
        try:
            out_shape = _broadcast_shapes(ash, bsh)
        except ValueError as exc:
            ctx.fail("E_SHAPE_INFER", f"{op} broadcast failed: {exc}")
            raise
        inputs = [a, b]

        def fold(get: Callable[[str], np.ndarray]) -> List[Any]:
            x = get(a)
            y = get(b)
            with np.errstate(all="ignore"):
                if op == "Add":
                    r = np.add(x, y)
                elif op == "Sub":
                    r = np.subtract(x, y)
                elif op == "Mul":
                    r = np.multiply(x, y)
                elif op == "Div":
                    if np.issubdtype(x.dtype, np.integer):
                        if np.any(y == 0):
                            raise _FoldSkip("integer division by zero")
                        if np.issubdtype(x.dtype, np.signedinteger):
                            q = np.floor_divide(x, y)
                            rem = x - q * y
                            q = q + ((rem != 0) & ((x < 0) != (y < 0))).astype(q.dtype)
                            r = q
                        else:
                            r = np.floor_divide(x, y)
                    else:
                        r = np.divide(x, y)
                elif op == "Pow":
                    r = np.power(x, y)
                elif op == "Min":
                    r = np.minimum(x, y)
                elif op == "Max":
                    r = np.maximum(x, y)
                else:  # pragma: no cover
                    raise _FoldSkip(f"no folder for {op}")
            return [r]

        return _OpResult([(out_dt, out_shape)], inputs, {}, fold)

    def _op_Add(self, ctx: _Ctx) -> _OpResult:
        return self._binary_ctx(ctx, "Add")

    def _op_Sub(self, ctx: _Ctx) -> _OpResult:
        return self._binary_ctx(ctx, "Sub")

    def _op_Mul(self, ctx: _Ctx) -> _OpResult:
        return self._binary_ctx(ctx, "Mul")

    def _op_Div(self, ctx: _Ctx) -> _OpResult:
        return self._binary_ctx(ctx, "Div")

    def _op_Pow(self, ctx: _Ctx) -> _OpResult:
        return self._binary_ctx(ctx, "Pow")

    def _variadic_minmax_ctx(self, ctx: _Ctx, op: str) -> _OpResult:
        """ONNX Max/Min accept two or more inputs (opset 13-17).

        All inputs must share one arithmetic dtype; the output shape is the
        left-to-right Numpy broadcast of every input.  The IR node keeps all
        inputs and P1 lowering folds it into a binary tile chain.
        """
        ctx.check_attrs(())
        ctx.check_nouts({1})
        n = len(ctx.node.input)
        if n < 2:
            ctx.fail("E_GRAPH", f"{op} expects at least 2 input(s), got {n}")
        names: List[str] = []
        dts: List[str] = []
        shapes: List[Tuple[int, ...]] = []
        for i in range(n):
            nm = ctx.iname(i, what="data_%d" % i)
            names.append(nm)
            dt = ctx.dtype(nm)
            self._require_dtype(ctx, dt, ARITH_DTYPES, f"{op} input {nm!r}")
            dts.append(dt)
            shapes.append(ctx.shape(nm))
        for nm, dt in zip(names[1:], dts[1:]):
            if dt != dts[0]:
                ctx.fail("E_DTYPE",
                         f"{op} inputs {names[0]!r} ({dts[0]}) and {nm!r} ({dt}) "
                         "must have the same dtype")
        out_shape = shapes[0]
        for nm, sh in zip(names[1:], shapes[1:]):
            try:
                out_shape = _broadcast_shapes(out_shape, sh)
            except ValueError as exc:
                ctx.fail("E_SHAPE_INFER", f"{op} broadcast failed: {exc}")
                raise

        def fold(get: Callable[[str], np.ndarray]) -> List[Any]:
            arrs = [get(nm) for nm in names]
            with np.errstate(all="ignore"):
                r = arrs[0]
                for arr in arrs[1:]:
                    r = np.maximum(r, arr) if op == "Max" else np.minimum(r, arr)
            return [r]

        return _OpResult([(dts[0], out_shape)], names, {}, fold)

    def _op_Min(self, ctx: _Ctx) -> _OpResult:
        return self._variadic_minmax_ctx(ctx, "Min")

    def _op_Max(self, ctx: _Ctx) -> _OpResult:
        return self._variadic_minmax_ctx(ctx, "Max")

    def _op_Where(self, ctx: _Ctx) -> _OpResult:
        ctx.check_attrs(())
        ctx.check_nouts({1})
        ctx.check_inputs(3, 3)
        cond = ctx.iname(0, what="condition")
        x = ctx.iname(1, what="X")
        y = ctx.iname(2, what="Y")
        cdt = ctx.dtype(cond)
        if cdt != "bool":
            ctx.fail("E_DTYPE", f"Where condition {cond!r} must have dtype bool, got {cdt!r}")
        xdt = ctx.dtype(x)
        ydt = ctx.dtype(y)
        if xdt != ydt:
            ctx.fail("E_DTYPE", f"Where branches {x!r} ({xdt}) and {y!r} ({ydt}) must have the same dtype")
        if xdt not in DTYPES:
            ctx.fail("E_DTYPE", f"Where output dtype {xdt!r} is not supported by IR v2")
        try:
            out_shape = _broadcast_shapes(ctx.shape(cond), ctx.shape(x), ctx.shape(y))
        except ValueError as exc:
            ctx.fail("E_SHAPE_INFER", f"Where broadcast failed: {exc}")
            raise

        def fold(get: Callable[[str], np.ndarray]) -> List[Any]:
            c = get(cond)
            a = get(x)
            b = get(y)
            with np.errstate(all="ignore"):
                return [np.where(c, a, b)]

        return _OpResult([(xdt, out_shape)], [cond, x, y], {}, fold)

    # =======================================================================
    # Element-wise unary ops
    # =======================================================================
    _UNARY_MATH = {
        "Neg": ("arith", lambda a: np.negative(a)),
        "Abs": ("arith", lambda a: np.abs(a)),
        "Relu": ("arith", lambda a: np.maximum(a, 0)),
        "Sign": ("arith", lambda a: np.sign(a)),
        "Sigmoid": ("float", lambda a: np.where(
            a >= 0, 1.0 / (1.0 + np.exp(-_float_calc(a))),
            np.exp(_float_calc(a)) / (1.0 + np.exp(_float_calc(a))))),
        "Tanh": ("float", lambda a: np.tanh(a)),
        "Exp": ("float", lambda a: np.exp(a)),
        "Log": ("float", lambda a: np.log(a)),
        "Sqrt": ("float", lambda a: np.sqrt(a)),
        "Floor": ("float", lambda a: np.floor(a)),
        "Ceil": ("float", lambda a: np.ceil(a)),
        "Round": ("float", lambda a: np.round(a)),
        "Sin": ("float", lambda a: np.sin(a)),
        "Cos": ("float", lambda a: np.cos(a)),
        "Reciprocal": ("float", lambda a: np.reciprocal(a)),
        "Softplus": ("float", lambda a: np.logaddexp(0.0, a)),
        # Erf: float-only elementwise; compute in float64 via math.erf then cast back to input dtype.
        "Erf": ("float", lambda a: np.vectorize(math.erf, otypes=[np.float64])(a.astype(np.float64)).astype(a.dtype)), 
    }

    def _unary_ctx(self, ctx: _Ctx, op: str) -> _OpResult:
        ctx.check_attrs(())
        ctx.check_nouts({1})
        ctx.check_inputs(1, 1)
        x = ctx.iname(0, what="input")
        dt = ctx.dtype(x)
        shape = ctx.shape(x)
        kind, fn = self._UNARY_MATH[op]
        allowed = ARITH_DTYPES if kind == "arith" else FLOAT_DTYPES
        self._require_dtype(ctx, dt, allowed, f"{op} input {x!r}")

        def fold(get: Callable[[str], np.ndarray]) -> List[Any]:
            a = get(x)
            with np.errstate(all="ignore"):
                r = fn(a)
            return [r]

        return _OpResult([(dt, shape)], [x], {}, fold)

    def _op_Neg(self, ctx: _Ctx) -> _OpResult:
        return self._unary_ctx(ctx, "Neg")

    def _op_Abs(self, ctx: _Ctx) -> _OpResult:
        return self._unary_ctx(ctx, "Abs")

    def _op_Relu(self, ctx: _Ctx) -> _OpResult:
        return self._unary_ctx(ctx, "Relu")

    def _op_Sign(self, ctx: _Ctx) -> _OpResult:
        return self._unary_ctx(ctx, "Sign")

    def _op_Sigmoid(self, ctx: _Ctx) -> _OpResult:
        return self._unary_ctx(ctx, "Sigmoid")

    def _op_Tanh(self, ctx: _Ctx) -> _OpResult:
        return self._unary_ctx(ctx, "Tanh")

    def _op_Exp(self, ctx: _Ctx) -> _OpResult:
        return self._unary_ctx(ctx, "Exp")

    def _op_Log(self, ctx: _Ctx) -> _OpResult:
        return self._unary_ctx(ctx, "Log")

    def _op_Sqrt(self, ctx: _Ctx) -> _OpResult:
        return self._unary_ctx(ctx, "Sqrt")

    def _op_Floor(self, ctx: _Ctx) -> _OpResult:
        return self._unary_ctx(ctx, "Floor")

    def _op_Ceil(self, ctx: _Ctx) -> _OpResult:
        return self._unary_ctx(ctx, "Ceil")

    def _op_Round(self, ctx: _Ctx) -> _OpResult:
        return self._unary_ctx(ctx, "Round")

    def _op_Sin(self, ctx: _Ctx) -> _OpResult:
        return self._unary_ctx(ctx, "Sin")

    def _op_Cos(self, ctx: _Ctx) -> _OpResult:
        return self._unary_ctx(ctx, "Cos")

    def _op_Reciprocal(self, ctx: _Ctx) -> _OpResult:
        return self._unary_ctx(ctx, "Reciprocal")

    def _op_Softplus(self, ctx: _Ctx) -> _OpResult:
        return self._unary_ctx(ctx, "Softplus")

    def _op_Erf(self, ctx: _Ctx) -> _OpResult:
        return self._unary_ctx(ctx, "Erf")

    def _op_LeakyRelu(self, ctx: _Ctx) -> _OpResult:
        ctx.check_attrs(("alpha",))
        ctx.check_nouts({1})
        ctx.check_inputs(1, 1)
        x = ctx.iname(0, what="X")
        dt = ctx.dtype(x)
        shape = ctx.shape(x)
        self._require_dtype(ctx, dt, FLOAT_DTYPES, f"LeakyRelu input {x!r}")
        alpha = ctx.float_attr("alpha", 0.01)

        def fold(get: Callable[[str], np.ndarray]) -> List[Any]:
            a = _float_calc(get(x))
            with np.errstate(all="ignore"):
                return [np.where(a > 0, a, alpha * a)]

        return _OpResult([(dt, shape)], [x], {"alpha": alpha}, fold)

    def _op_Elu(self, ctx: _Ctx) -> _OpResult:
        ctx.check_attrs(("alpha",))
        ctx.check_nouts({1})
        ctx.check_inputs(1, 1)
        x = ctx.iname(0, what="X")
        dt = ctx.dtype(x)
        shape = ctx.shape(x)
        self._require_dtype(ctx, dt, FLOAT_DTYPES, f"Elu input {x!r}")
        alpha = ctx.float_attr("alpha", 1.0)

        def fold(get: Callable[[str], np.ndarray]) -> List[Any]:
            a = _float_calc(get(x))
            with np.errstate(all="ignore"):
                return [np.where(a > 0, a, alpha * (np.exp(a) - 1.0))]

        return _OpResult([(dt, shape)], [x], {"alpha": alpha}, fold)

    def _op_Selu(self, ctx: _Ctx) -> _OpResult:
        ctx.check_attrs(("alpha", "gamma"))
        ctx.check_nouts({1})
        ctx.check_inputs(1, 1)
        x = ctx.iname(0, what="X")
        dt = ctx.dtype(x)
        shape = ctx.shape(x)
        self._require_dtype(ctx, dt, FLOAT_DTYPES, f"Selu input {x!r}")
        alpha = ctx.float_attr("alpha", 1.6732631921768188)
        gamma = ctx.float_attr("gamma", 1.0507010221481323)

        def fold(get: Callable[[str], np.ndarray]) -> List[Any]:
            a = _float_calc(get(x))
            with np.errstate(all="ignore"):
                return [gamma * np.where(a > 0, a, alpha * (np.exp(a) - 1.0))]

        return _OpResult([(dt, shape)], [x], {"alpha": alpha, "gamma": gamma}, fold)

    def _op_HardSigmoid(self, ctx: _Ctx) -> _OpResult:
        ctx.check_attrs(("alpha", "beta"))
        ctx.check_nouts({1})
        ctx.check_inputs(1, 1)
        x = ctx.iname(0, what="X")
        dt = ctx.dtype(x)
        shape = ctx.shape(x)
        self._require_dtype(ctx, dt, FLOAT_DTYPES, f"HardSigmoid input {x!r}")
        alpha = ctx.float_attr("alpha", 0.2)
        beta = ctx.float_attr("beta", 0.5)

        def fold(get: Callable[[str], np.ndarray]) -> List[Any]:
            a = _float_calc(get(x))
            with np.errstate(all="ignore"):
                return [np.clip(alpha * a + beta, 0.0, 1.0)]

        return _OpResult([(dt, shape)], [x], {"alpha": alpha, "beta": beta}, fold)

    def _op_HardSwish(self, ctx: _Ctx) -> _OpResult:
        ctx.check_attrs(())
        ctx.check_nouts({1})
        ctx.check_inputs(1, 1)
        x = ctx.iname(0, what="X")
        dt = ctx.dtype(x)
        shape = ctx.shape(x)
        self._require_dtype(ctx, dt, FLOAT_DTYPES, f"HardSwish input {x!r}")

        def fold(get: Callable[[str], np.ndarray]) -> List[Any]:
            a = _float_calc(get(x))
            with np.errstate(all="ignore"):
                return [a * np.clip(a / 6.0 + 0.5, 0.0, 1.0)]

        return _OpResult([(dt, shape)], [x], {}, fold)

    def _op_Clip(self, ctx: _Ctx) -> _OpResult:
        ctx.check_attrs(("min", "max"))
        ctx.check_nouts({1})
        ctx.check_inputs(1, 3)
        x = ctx.iname(0, what="input")
        dt = ctx.dtype(x)
        shape = ctx.shape(x)
        self._require_dtype(ctx, dt, ARITH_DTYPES, f"Clip input {x!r}")
        min_name = ctx.iname(1, required=False, what="min")
        max_name = ctx.iname(2, required=False, what="max")
        if min_name is not None and "min" in ctx.attrs:
            ctx.fail("E_ATTR_VALUE", "Clip mixes min input and legacy min attribute")
        if max_name is not None and "max" in ctx.attrs:
            ctx.fail("E_ATTR_VALUE", "Clip mixes max input and legacy max attribute")
        min_attr = None
        max_attr = None
        if "min" in ctx.attrs:
            v = ctx.float_attr("min", allow_nonfinite=True)
            if dt in INT_DTYPES and not float(v).is_integer():
                ctx.fail("E_ATTR_VALUE", f"Clip min attribute {v!r} must be an integer for dtype {dt}")
            min_attr = int(v) if dt in INT_DTYPES else v
        if "max" in ctx.attrs:
            v = ctx.float_attr("max", allow_nonfinite=True)
            if dt in INT_DTYPES and not float(v).is_integer():
                ctx.fail("E_ATTR_VALUE", f"Clip max attribute {v!r} must be an integer for dtype {dt}")
            max_attr = int(v) if dt in INT_DTYPES else v
        inputs = [x]
        for nm, role in ((min_name, "min"), (max_name, "max")):
            if nm is None:
                continue
            if ctx.dtype(nm) != dt:
                ctx.fail("E_DTYPE",
                         f"Clip {role} {nm!r} dtype {ctx.dtype(nm)} must match input dtype {dt}")
            if numel_of(ctx.shape(nm)) != 1:
                ctx.fail("E_SHAPE_INFER",
                         f"Clip {role} {nm!r} must contain exactly one element (scalar), got shape {list(ctx.shape(nm))}")
            inputs.append(nm)
        attrs: Dict[str, Any] = {
            "has_min": bool(min_name is not None or min_attr is not None),
            "has_max": bool(max_name is not None or max_attr is not None),
        }
        if min_name is None and min_attr is not None:
            attrs["min"] = min_attr
        if max_name is None and max_attr is not None:
            attrs["max"] = max_attr

        def fold(get: Callable[[str], np.ndarray]) -> List[Any]:
            a = get(x)
            lo = get(min_name).reshape(-1)[0] if min_name is not None else min_attr
            hi = get(max_name).reshape(-1)[0] if max_name is not None else max_attr
            with np.errstate(all="ignore"):
                return [np.clip(a, lo, hi)]

        return _OpResult([(dt, shape)], inputs, attrs, fold)

    def _op_Identity(self, ctx: _Ctx) -> _OpResult:
        ctx.check_attrs(())
        ctx.check_nouts({1})
        ctx.check_inputs(1, 1)
        x = ctx.iname(0, what="input")
        dt = ctx.dtype(x)
        if dt not in DTYPES:
            ctx.fail("E_DTYPE", f"Identity input {x!r} has unsupported dtype {dt!r}")
        shape = ctx.shape(x)

        def fold(get: Callable[[str], np.ndarray]) -> List[Any]:
            return [get(x)]

        return _OpResult([(dt, shape)], [x], {}, fold)

    def _op_Dropout(self, ctx: _Ctx) -> _OpResult:
        ctx.check_attrs(("seed", "ratio", "training_mode"))
        outs = list(ctx.node.output)
        while outs and outs[-1] == "":
            outs.pop()  # trailing empty mask output is optional
        if len(outs) not in (1, 2):
            ctx.fail("E_ATTR_VALUE",
                     f"Dropout node {ctx.name!r} has {len(outs)} output(s); supported output count(s): [1, 2]")
        has_mask = len(outs) == 2
        ctx.check_inputs(1, 3)
        x = ctx.iname(0, what="data")
        dt = ctx.dtype(x)
        if dt not in DTYPES:
            ctx.fail("E_DTYPE", f"Dropout data {x!r} has unsupported dtype {dt!r}")
        ratio_name = ctx.iname(1, required=False, what="ratio")
        tm_name = ctx.iname(2, required=False, what="training_mode")
        if ratio_name is not None and "ratio" in ctx.attrs:
            ctx.fail("E_ATTR_VALUE", "Dropout mixes ratio input and legacy ratio attribute")
        if tm_name is not None and "training_mode" in ctx.attrs:
            ctx.fail("E_ATTR_VALUE", "Dropout mixes training_mode input and legacy training_mode attribute")
        if ratio_name is not None:
            ratio = ctx.const_scalar_float(ratio_name, "ratio")
        elif "ratio" in ctx.attrs:
            ratio = ctx.float_attr("ratio")
        else:
            ratio = 0.5
        if not (0.0 <= ratio <= 1.0):
            ctx.fail("E_ATTR_VALUE", f"Dropout ratio must be in [0, 1], got {ratio}")
        if tm_name is not None:
            if ctx.dtype(tm_name) not in ("bool",) and ctx.dtype(tm_name) not in INT_DTYPES:
                ctx.fail("E_DTYPE", f"Dropout training_mode {tm_name!r} must be bool (or 0/1 int), got {ctx.dtype(tm_name)}")
            tm = ctx.const_scalar_int(tm_name, "training_mode") if ctx.dtype(tm_name) != "bool" else ctx.const_scalar_int(tm_name, "training_mode")
        else:
            tm = ctx.bool_attr_int("training_mode", 0)
        if tm != 0:
            ctx.fail("E_ATTR_VALUE",
                     "Dropout with training_mode=1 is not supported in v1 (inference only)",
                     hint="export the inference graph (Dropout is an identity at inference)")
        if "seed" in ctx.attrs:
            self._bump("dropout_seed")

        def fold(get: Callable[[str], np.ndarray]) -> List[Any]:
            data = get(x)
            if has_mask:
                # inference mode: the dropout mask is all ones
                return [data, np.ones(data.shape, dtype=bool)]
            return [data]

        specs: List[Tuple[str, Tuple[int, ...]]] = [(dt, ctx.shape(x))]
        if has_mask:
            specs.append(("bool", ctx.shape(x)))
        return _OpResult(specs, [x], {"ratio": float(ratio), "training_mode": 0}, fold)

    # =======================================================================
    # Cast / CastLike
    # =======================================================================
    def _cast_fold(self, dt_in: str, dt_out: str) -> Callable[[np.ndarray], np.ndarray]:
        def do_cast(a: np.ndarray) -> np.ndarray:
            if dt_out == "bool":
                return a != 0
            target = numpy_dtype(dt_out)
            with np.errstate(all="ignore"):
                return a.astype(target)

        return do_cast

    def _op_Cast(self, ctx: _Ctx) -> _OpResult:
        ctx.check_attrs(("to", "saturate"))
        ctx.check_nouts({1})
        ctx.check_inputs(1, 1)
        x = ctx.iname(0, what="input")
        dt = ctx.dtype(x)
        shape = ctx.shape(x)
        to_raw = ctx.int_attr("to", required=True)
        to = ONNX_ELEM_TO_DTYPE.get(int(to_raw))
        if to is None:
            ctx.fail("E_DTYPE",
                     f"Cast attribute 'to'={to_raw} is not a supported ONNX tensor type ({_describe_elem(int(to_raw))})",
                     hint="supported elem_types: " + ", ".join(f"{k}={v}" for k, v in sorted(ONNX_ELEM_TO_DTYPE.items())))
        if "saturate" in ctx.attrs:
            sat = ctx.bool_attr_int("saturate", 1)
            if to not in FP8_DTYPES:
                ctx.fail("E_ATTR_VALUE",
                         "Cast attribute 'saturate' is only valid for float8 target types")
        else:
            sat = 1
        attrs: Dict[str, Any] = {"to": to}
        if "saturate" in ctx.attrs:
            attrs["saturate"] = sat
        cast_fn = self._cast_fold(dt, to)

        def fold(get: Callable[[str], np.ndarray]) -> List[Any]:
            return [cast_fn(get(x))]

        return _OpResult([(to, shape)], [x], attrs, fold)

    def _op_CastLike(self, ctx: _Ctx) -> _OpResult:
        ctx.check_attrs(("saturate",))
        ctx.check_nouts({1})
        ctx.check_inputs(2, 2)
        x = ctx.iname(0, what="input")
        target = ctx.iname(1, what="target")
        to = ctx.dtype(target)
        if to not in DTYPES:
            ctx.fail("E_DTYPE", f"CastLike target {target!r} has unsupported dtype {to!r}")
        if "saturate" in ctx.attrs:
            sat = ctx.bool_attr_int("saturate", 1)
            if to not in FP8_DTYPES:
                ctx.fail("E_ATTR_VALUE", "CastLike attribute 'saturate' is only valid for float8 target dtypes")
        else:
            sat = 1
        dt = ctx.dtype(x)
        shape = ctx.shape(x)
        attrs: Dict[str, Any] = {"to": to}
        if "saturate" in ctx.attrs:
            attrs["saturate"] = sat
        cast_fn = self._cast_fold(dt, to)

        def fold(get: Callable[[str], np.ndarray]) -> List[Any]:
            return [cast_fn(get(x))]

        return _OpResult([(to, shape)], [x], attrs, fold, op="Cast")

    # =======================================================================
    # Constant materialisation (special-cased in _process_nodes)
    # =======================================================================
    def _op_Constant(self, ctx: _Ctx) -> _OpResult:  # pragma: no cover - handled specially
        ctx.fail("E_GRAPH", "internal: Constant nodes are materialised by the importer, not emitted as IR nodes")
        raise AssertionError

    def _materialize_constant(self, ctx: _Ctx) -> None:
        node = ctx.node
        if any(node.input):
            ctx.fail("E_GRAPH", f"Constant node {ctx.name!r} takes no inputs, got {list(node.input)!r}")
        ctx.check_nouts({1})
        allowed = {"value", "value_float", "value_floats", "value_int", "value_ints"}
        bad = sorted(k for k in ctx.attrs if k not in allowed and k not in ("value_string", "value_strings", "sparse_value"))
        if bad:
            ctx.fail("E_ATTR_VALUE",
                     f"unsupported attribute(s) on Constant node: {', '.join(bad)}",
                     hint="supported Constant attributes: value, value_float, value_floats, value_int, value_ints")
        if "value_string" in ctx.attrs or "value_strings" in ctx.attrs:
            ctx.fail("E_UNSUPPORTED_OP",
                     "Constant with string value is not supported in v1",
                     hint="string constants are only used by unsupported ops in v1")
        if "sparse_value" in ctx.attrs:
            ctx.fail("E_UNSUPPORTED_OP", "Constant with sparse_value is not supported in v1")
        present = [k for k in ("value", "value_float", "value_floats", "value_int", "value_ints") if k in ctx.attrs]
        if len(present) != 1:
            ctx.fail("E_ATTR_VALUE",
                     f"Constant node must have exactly one value attribute, got {present or 'none'}",
                     hint="use exactly one of value / value_float / value_floats / value_int / value_ints")
        key = present[0]
        if key == "value":
            t = ctx.tensor_attr("value", required=True)
            dt, shp, raw = t.dtype, t.shape, t.raw
        elif key == "value_float":
            v = ctx.float_attr("value_float", required=True, allow_nonfinite=True)
            dt, shp, raw = "f32", (), _array_to_raw(np.asarray(v, dtype=np.float32), "f32")
        elif key == "value_floats":
            vals = ctx.floats_attr("value_floats", required=True)
            arr = np.asarray(vals, dtype=np.float32)
            dt, shp, raw = "f32", (len(vals),), _array_to_raw(arr, "f32")
        elif key == "value_int":
            v = ctx.int_attr("value_int", required=True)
            dt, shp, raw = "i64", (), _array_to_raw(np.asarray(v, dtype=np.int64), "i64")
        else:  # value_ints
            vals = ctx.ints_attr("value_ints", required=True)
            arr = np.asarray(vals, dtype=np.int64)
            dt, shp, raw = "i64", (len(vals),), _array_to_raw(arr, "i64")
        _check_rank_numel(len(shp), numel_of(shp), f"Constant node {ctx.name!r}",
                          max_rank=self.max_rank, max_numel=self.max_numel, fail=ctx.fail)
        name = ctx.outputs[0]
        self.graph.add_const(name, dt, shp, raw, meta={"folded": True, "constant_node": True})
        self.env[name] = (dt, shp)
        self.consts[name] = raw
        self.origin[name] = f"Constant node {ctx.name!r}"
        self._bump("constant_nodes")

    # =======================================================================
    # Shape-dependent ops: Shape / ConstantOfShape
    # =======================================================================
    def _op_Shape(self, ctx: _Ctx) -> _OpResult:
        ctx.check_attrs(("start", "end"))
        ctx.check_nouts({1})
        ctx.check_inputs(1, 1)
        x = ctx.iname(0, what="data")
        shape = ctx.shape(x)
        rank = len(shape)
        start = ctx.int_attr("start", 0)
        end = ctx.int_attr("end", rank)
        if start < 0:
            start += rank
        if end < 0:
            end += rank
        start = min(max(start, 0), rank)
        end = min(max(end, 0), rank)
        if end < start:
            end = start
        out_shape = (end - start,)

        def fold(get: Callable[[str], np.ndarray]) -> List[Any]:
            return [np.array(list(shape)[start:end], dtype=np.int64)]

        return _OpResult([("i64", out_shape)], [x], {"start": int(start), "end": int(end)}, fold, fold_always=True)

    def _op_ConstantOfShape(self, ctx: _Ctx) -> _OpResult:
        ctx.check_attrs(("value",))
        ctx.check_nouts({1})
        ctx.check_inputs(1, 1)
        shp_name = ctx.iname(0, what="input")
        shape_vals = ctx.const_ints(shp_name, "shape", ndim=1)
        if any(d < 0 for d in shape_vals):
            ctx.fail("E_SHAPE_INFER", f"ConstantOfShape shape input contains negative dims {shape_vals}")
        out_shape = tuple(int(d) for d in shape_vals)
        if len(out_shape) > self.max_rank:
            ctx.fail("E_LIMIT", f"ConstantOfShape output rank {len(out_shape)} exceeds max_rank {self.max_rank}")
        if numel_of(out_shape) > self.max_numel:
            ctx.fail("E_LIMIT", f"ConstantOfShape output numel {numel_of(out_shape)} exceeds max_numel {self.max_numel}")
        vt = ctx.tensor_attr("value")
        if vt is None:
            fill_dt, fill = "f32", 0.0
        else:
            if numel_of(vt.shape) != 1:
                ctx.fail("E_SHAPE_INFER",
                         f"ConstantOfShape value attribute must contain exactly one element, got shape {list(vt.shape)}")
            fill_dt = vt.dtype
            arr = bytes_to_array(vt.raw, vt.dtype, vt.shape).reshape(-1)
            item = arr[0].item()
            if fill_dt == "bool":
                fill = bool(item)
            elif dtype_info(fill_dt).kind in ("int", "uint"):
                fill = int(item)
            else:
                fill = float(item)
        attrs: Dict[str, Any] = {"value": fill}

        def fold(get: Callable[[str], np.ndarray]) -> List[Any]:
            target = numpy_dtype(fill_dt)
            with np.errstate(all="ignore"):
                return [np.full(out_shape, fill, dtype=target)]

        return _OpResult([(fill_dt, out_shape)], [shp_name], attrs, fold, fold_always=True)

    # =======================================================================
    # Range / OneHot (P1 host MVP: const/static-shape, lowering fail-closed)
    # =======================================================================
    def _op_Range(self, ctx: _Ctx) -> _OpResult:
        """ONNX Range (opset 13-17): three scalar inputs start/limit/delta of a
        shared type T -> 1-D output of static length. v1 requires a static output
        length, so all three inputs must be compile-time constants (initializer or
        folded constant); non-constant inputs fail closed (E_DYNAMIC_SHAPE) rather
        than being silently kept. Type T is restricted to the IR subset
        {f32, f64, f16, i16, i32, i64}: the schema's T enumerates {f32, f64, i16,
        i32, i64}, but the ONNX checker accepts float16 Range inputs and
        onnx.reference computes them (float64 intermediate -> cast back), so f16
        is supported with reference-matching semantics; bf16/complex are rejected
        with a clear E_DTYPE. The
        folded output is a constant; when folding is disabled or the length exceeds
        the fold budget the node is kept and Graph.interpret recomputes it with
        reference semantics. No attributes exist in opset 13-17 (stash_type is
        opset 19+ and is rejected as an unknown attribute).
        """
        ctx.check_attrs(())  # opset 13-17 Range has no attributes (stash_type is opset 19+)
        ctx.check_nouts({1})
        ctx.check_inputs(3, 3)
        start_n = ctx.iname(0, what="start")
        limit_n = ctx.iname(1, what="limit")
        delta_n = ctx.iname(2, what="delta")
        # all three must be compile-time constants (const_array fails closed otherwise)
        start_a = ctx.const_array(start_n, "start")
        limit_a = ctx.const_array(limit_n, "limit")
        delta_a = ctx.const_array(delta_n, "delta")
        # shared type T
        dt = ctx.dtype(start_n)
        if ctx.dtype(limit_n) != dt or ctx.dtype(delta_n) != dt:
            ctx.fail("E_DTYPE",
                     f"Range start/limit/delta must share a single type T, got {dt}/{ctx.dtype(limit_n)}/{ctx.dtype(delta_n)}",
                     hint="ONNX Range requires all three scalar inputs to have the same type T")
        self._require_dtype(ctx, dt, RANGE_DTYPES, "Range type T")
        # each input must be a scalar (single element)
        for nm, what, a in ((start_n, "start", start_a), (limit_n, "limit", limit_a), (delta_n, "delta", delta_a)):
            if a.size != 1:
                ctx.fail("E_SHAPE_INFER", f"Range {what} input {nm!r} must be a scalar, got shape {list(a.shape)}")
        if dt in FLOAT_DTYPES:
            start_v = float(start_a.reshape(-1)[0])
            limit_v = float(limit_a.reshape(-1)[0])
            delta_v = float(delta_a.reshape(-1)[0])
        else:
            start_v = int(start_a.reshape(-1)[0])
            limit_v = int(limit_a.reshape(-1)[0])
            delta_v = int(delta_a.reshape(-1)[0])
        if delta_v == 0:
            ctx.fail("E_ATTR_VALUE", "Range delta must be non-zero, got 0",
                      hint="ONNX ReferenceEvaluator / np.arange raise on delta == 0")
        length = range_length(start_v, limit_v, delta_v, dt)
        if length is None:  # unreachable: delta_v != 0
            ctx.fail("E_ATTR_VALUE", "Range delta must be non-zero")
        out_shape = (length,)
        if length > self.max_numel:
            ctx.fail("E_LIMIT", f"Range output length {length} exceeds max_numel {self.max_numel}",
                      hint="raise max_numel if this model really needs larger tensors")

        def fold(get: Callable[[str], np.ndarray]) -> List[Any]:
            return [range_host(start_v, limit_v, delta_v, dt)]

        return _OpResult([(dt, out_shape)], [start_n, limit_n, delta_n], {}, fold)

    def _op_OneHot(self, ctx: _Ctx) -> _OpResult:
        """ONNX OneHot (opset 16-17): indices (int32/int64, static shape, values may
        be dynamic), depth (constant scalar integer > 0), values (constant 1-D
        length 2 [off, on]). Output dtype = values dtype; output shape =
        indices.shape[:axis] + [depth] + indices.shape[axis:] with axis normalised
        as in the reference (axis < 0 -> axis + rank + 1; default -1; raw axis valid
        in [-(rank+1), rank+1]). Negative in-range indices wrap (+depth); indices
        still out of range after wrapping match no depth position (all off_value).
        depth/values must be constant (non-constant fails closed); the node is kept
        in the IR (static shape) when indices are dynamic and lowering is
        fail-closed (E_LOWERING); when all three inputs are constant the node folds
        to a constant (subject to the fold budget) and Graph.interpret returns the
        folded value. Indices
        are conservatively restricted to int32/int64 and depth to int32/int64 (ONNX
        T1/T2 also allow other numerics); values dtype is restricted to the numeric
        arithmetic subset ARITH_DTYPES (ONNX T3 also allows bool/string/complex).
        """
        ctx.check_attrs(("axis",))
        ctx.check_nouts({1})
        ctx.check_inputs(3, 3)
        indices_n = ctx.iname(0, what="indices")
        depth_n = ctx.iname(1, what="depth")
        values_n = ctx.iname(2, what="values")
        # indices: int32/int64, static shape (values may be dynamic)
        idx_dt = ctx.dtype(indices_n)
        if idx_dt not in ("i32", "i64"):
            ctx.fail("E_DTYPE", f"OneHot indices must be int32/int64, got {idx_dt}",
                      hint="v1 OneHot MVP restricts indices to int32/int64 (ONNX T1 also allows other numerics)")
        idx_shape = ctx.shape(indices_n)
        if any(d < 0 for d in idx_shape):
            ctx.fail("E_DYNAMIC_SHAPE", f"OneHot indices shape {list(idx_shape)} has unresolved dimensions")
        rank = len(idx_shape)
        # axis attribute (default -1); raw axis valid in [-(rank+1), rank+1]
        axis_raw = ctx.int_attr("axis", -1)
        if axis_raw < -(rank + 1) or axis_raw > rank + 1:
            ctx.fail("E_ATTR_VALUE", f"OneHot axis {axis_raw} out of range [-{rank + 1}, {rank + 1}] for rank {rank}",
                      hint="axis is normalised as axis < 0 -> axis + rank + 1 into [0, rank + 1]")
        # depth: constant scalar integer > 0
        depth_a = ctx.const_array(depth_n, "depth")
        depth_dt = ctx.dtype(depth_n)
        if depth_dt not in ("i32", "i64"):
            ctx.fail("E_DTYPE", f"OneHot depth must be int32/int64, got {depth_dt}",
                      hint="v1 OneHot MVP restricts depth to int32/int64")
        if depth_a.size != 1:
            ctx.fail("E_SHAPE_INFER", f"OneHot depth must be a scalar, got shape {list(depth_a.shape)}")
        depth = int(depth_a.reshape(-1)[0])
        if depth <= 0:
            ctx.fail("E_ATTR_VALUE", f"OneHot depth must be positive, got {depth}",
                      hint="ONNX OneHot requires depth > 0")
        # values: constant 1-D length 2 [off, on]; output dtype = values dtype
        values_a = ctx.const_array(values_n, "values")
        val_dt = ctx.dtype(values_n)
        self._require_dtype(ctx, val_dt, ARITH_DTYPES, "OneHot values dtype")
        if values_a.ndim != 1 or values_a.shape[0] != 2:
            ctx.fail("E_SHAPE_INFER", f"OneHot values must be 1-D length 2 [off, on], got shape {list(values_a.shape)}")
        # output shape = indices.shape[:axis] + [depth] + indices.shape[axis:]
        axis = axis_raw + rank + 1 if axis_raw < 0 else axis_raw
        out_shape = tuple(idx_shape[:axis]) + (depth,) + tuple(idx_shape[axis:])
        if len(out_shape) > self.max_rank:
            ctx.fail("E_LIMIT", f"OneHot output rank {len(out_shape)} exceeds max_rank {self.max_rank}")
        if numel_of(out_shape) > self.max_numel:
            ctx.fail("E_LIMIT", f"OneHot output numel {numel_of(out_shape)} exceeds max_numel {self.max_numel}",
                      hint="raise max_numel if this model really needs larger tensors")

        def fold(get: Callable[[str], np.ndarray]) -> List[Any]:
            return [onehot_host(get(indices_n), depth, values_a, axis)]

        return _OpResult([(val_dt, out_shape)], [indices_n, depth_n, values_n], {"axis": int(axis_raw)}, fold)

    # =======================================================================
    # Reshape / Flatten / Transpose / Squeeze / Unsqueeze
    # =======================================================================
    def _op_Reshape(self, ctx: _Ctx) -> _OpResult:
        ctx.check_attrs(("allowzero",))
        ctx.check_nouts({1})
        ctx.check_inputs(1, 2)
        x = ctx.iname(0, what="data")
        dt = ctx.dtype(x)
        if dt not in DTYPES:
            ctx.fail("E_DTYPE", f"Reshape input {x!r} has unsupported dtype {dt!r}")
        shape = ctx.shape(x)
        total = numel_of(shape)
        allowzero = ctx.bool_attr_int("allowzero", 0)
        shp_name = ctx.iname(1, required=False, what="shape")
        if shp_name is not None:
            target = ctx.const_ints(shp_name, "shape", ndim=1)
        elif "shape" in ctx.attrs:
            target = ctx.ints_attr("shape")
        else:
            ctx.fail("E_GRAPH", f"Reshape node {ctx.name!r} is missing required input 1 (shape)",
                     hint="Reshape requires a constant shape input")
            raise AssertionError
        neg = [i for i, d in enumerate(target) if d == -1]
        if len(neg) > 1:
            ctx.fail("E_SHAPE_INFER", f"Reshape shape {target} contains more than one -1")
        zeros = [i for i, d in enumerate(target) if d == 0]
        if allowzero == 0:
            for i in zeros:
                if i >= len(shape):
                    ctx.fail("E_SHAPE_INFER",
                             f"Reshape shape {target} has 0 at axis {i}, but input rank is {len(shape)} (cannot copy dim)")
                target[i] = int(shape[i])
        else:
            if neg and zeros:
                ctx.fail("E_SHAPE_INFER",
                         f"Reshape with allowzero=1 cannot combine 0 and -1 in shape {target}",
                         hint="ONNX forbids both 0 and -1 when allowzero=1")
        target = list(target)
        if neg:
            i = neg[0]
            known = 1
            for j, d in enumerate(target):
                if j != i:
                    known *= d
            if known == 0:
                if total == 0:
                    ctx.fail("E_SHAPE_INFER",
                             f"Reshape cannot infer -1 in shape {target}: input has {total} elements and another dim is 0")
                ctx.fail("E_SHAPE_INFER", f"Reshape cannot infer -1 in shape {target}: another dim is 0")
            if total % known != 0:
                ctx.fail("E_SHAPE_INFER",
                         f"Reshape cannot reshape input of shape {list(shape)} ({total} elements) into {target}: {total} not divisible by {known}")
            target[i] = total // known
        else:
            prod = 1
            for d in target:
                prod *= d
            if prod != total:
                ctx.fail("E_SHAPE_INFER",
                         f"Reshape target shape {target} has {prod} elements, but input {x!r} has {total} elements (shape {list(shape)})")
        if any(d < 0 for d in target):
            ctx.fail("E_SHAPE_INFER", f"Reshape shape {target} contains invalid negative dims")
        out_shape = tuple(int(d) for d in target)
        if len(out_shape) > self.max_rank:
            ctx.fail("E_LIMIT", f"Reshape output rank {len(out_shape)} exceeds max_rank {self.max_rank}")
        if numel_of(out_shape) > self.max_numel:
            ctx.fail("E_LIMIT", f"Reshape output numel {numel_of(out_shape)} exceeds max_numel {self.max_numel}")
        inputs = [x]
        attrs: Dict[str, Any] = {"shape": list(out_shape)}
        if allowzero:
            attrs["allowzero"] = 1
        if shp_name is not None:
            inputs.append(shp_name)

        def fold(get: Callable[[str], np.ndarray]) -> List[Any]:
            a = get(x)
            try:
                r = a.reshape(out_shape)
            except Exception as exc:
                raise _FoldSkip(f"reshape failed: {exc}")
            return [r]

        return _OpResult([(dt, out_shape)], inputs, attrs, fold)

    def _op_Flatten(self, ctx: _Ctx) -> _OpResult:
        ctx.check_attrs(("axis",))
        ctx.check_nouts({1})
        ctx.check_inputs(1, 1)
        x = ctx.iname(0, what="input")
        dt = ctx.dtype(x)
        if dt not in DTYPES:
            ctx.fail("E_DTYPE", f"Flatten input {x!r} has unsupported dtype {dt!r}")
        shape = ctx.shape(x)
        rank = len(shape)
        axis = ctx.int_attr("axis", 1)
        ax = self._norm_axis_ctx(ctx, axis, rank, "Flatten", allow_rank=True)
        d0 = 1
        for d in shape[:ax]:
            d0 *= d
        d1 = 1
        for d in shape[ax:]:
            d1 *= d
        out_shape = (d0, d1)

        def fold(get: Callable[[str], np.ndarray]) -> List[Any]:
            return [get(x).reshape(out_shape)]

        return _OpResult([(dt, out_shape)], [x], {"axis": int(ax)}, fold)

    def _op_Transpose(self, ctx: _Ctx) -> _OpResult:
        ctx.check_attrs(("perm",))
        ctx.check_nouts({1})
        ctx.check_inputs(1, 1)
        x = ctx.iname(0, what="data")
        dt = ctx.dtype(x)
        if dt not in DTYPES:
            ctx.fail("E_DTYPE", f"Transpose input {x!r} has unsupported dtype {dt!r}")
        shape = ctx.shape(x)
        rank = len(shape)
        if "perm" in ctx.attrs:
            perm = ctx.ints_attr("perm")
        else:
            perm = list(reversed(range(rank)))
        if len(perm) != rank:
            ctx.fail("E_ATTR_VALUE", f"Transpose perm {perm} must have length {rank} (input rank)")
        if sorted(perm) != list(range(rank)):
            ctx.fail("E_ATTR_VALUE", f"Transpose perm {perm} is not a permutation of 0..{rank - 1}")
        out_shape = tuple(int(shape[p]) for p in perm)

        def fold(get: Callable[[str], np.ndarray]) -> List[Any]:
            a = get(x)
            return [np.ascontiguousarray(np.transpose(a, perm))]

        return _OpResult([(dt, out_shape)], [x], {"perm": [int(p) for p in perm]}, fold)

    def _op_Squeeze(self, ctx: _Ctx) -> _OpResult:
        ctx.check_attrs(("axes",))
        ctx.check_nouts({1})
        ctx.check_inputs(1, 2)
        x = ctx.iname(0, what="data")
        dt = ctx.dtype(x)
        if dt not in DTYPES:
            ctx.fail("E_DTYPE", f"Squeeze input {x!r} has unsupported dtype {dt!r}")
        shape = ctx.shape(x)
        rank = len(shape)
        axes_name = ctx.iname(1, required=False, what="axes")
        if axes_name is not None:
            if "axes" in ctx.attrs:
                ctx.fail("E_ATTR_VALUE", "Squeeze mixes axes input and legacy axes attribute")
            axes = ctx.const_ints(axes_name, "axes", ndim=1)
            axes_given = True
        elif "axes" in ctx.attrs:
            axes = ctx.ints_attr("axes")
            axes_given = True
        else:
            axes = [i for i, d in enumerate(shape) if d == 1]
            axes_given = False
        norm: List[int] = []
        for a in axes:
            if a < -rank or a >= rank:
                ctx.fail("E_ATTR_VALUE", f"Squeeze axis {a} out of range for input rank {rank}")
            na = a + rank if a < 0 else a
            if na in norm:
                ctx.fail("E_ATTR_VALUE", f"Squeeze axes {axes} contain duplicate axis {na}")
            norm.append(na)
        norm_sorted = sorted(norm)
        for a in norm_sorted:
            if shape[a] != 1:
                ctx.fail("E_SHAPE_INFER",
                         f"Squeeze axis {a} has dim {shape[a]} != 1 (input shape {list(shape)})",
                         hint="ONNX Squeeze only removes dimensions of size 1")
        keep = [i for i in range(rank) if i not in set(norm_sorted)]
        out_shape = tuple(shape[i] for i in keep)
        attrs = {"axes": [int(a) for a in norm_sorted]}
        inputs = [x] + ([axes_name] if axes_name is not None else [])

        def fold(get: Callable[[str], np.ndarray]) -> List[Any]:
            a = get(x)
            if not norm_sorted:
                return [a.copy()]
            return [np.squeeze(a, axis=tuple(norm_sorted))]

        return _OpResult([(dt, out_shape)], inputs, attrs, fold)

    def _op_Unsqueeze(self, ctx: _Ctx) -> _OpResult:
        ctx.check_attrs(("axes",))
        ctx.check_nouts({1})
        ctx.check_inputs(1, 2)
        x = ctx.iname(0, what="data")
        dt = ctx.dtype(x)
        if dt not in DTYPES:
            ctx.fail("E_DTYPE", f"Unsqueeze input {x!r} has unsupported dtype {dt!r}")
        shape = ctx.shape(x)
        rank = len(shape)
        axes_name = ctx.iname(1, required=False, what="axes")
        if axes_name is not None:
            if "axes" in ctx.attrs:
                ctx.fail("E_ATTR_VALUE", "Unsqueeze mixes axes input and legacy axes attribute")
            axes = ctx.const_ints(axes_name, "axes", ndim=1)
        elif "axes" in ctx.attrs:
            axes = ctx.ints_attr("axes")
        else:
            ctx.fail("E_GRAPH", f"Unsqueeze node {ctx.name!r} is missing required input 1 (axes)",
                     hint="Unsqueeze requires a constant axes input (or legacy axes attribute)")
            raise AssertionError
        if not axes:
            ctx.fail("E_ATTR_VALUE", "Unsqueeze axes must not be empty")
        out_rank = rank + len(axes)
        norm: List[int] = []
        for a in axes:
            if a < -out_rank or a >= out_rank:
                ctx.fail("E_ATTR_VALUE",
                         f"Unsqueeze axis {a} out of range for output rank {out_rank} (input rank {rank}, {len(axes)} axes)")
            na = a + out_rank if a < 0 else a
            if na in norm:
                ctx.fail("E_ATTR_VALUE", f"Unsqueeze axes {axes} contain duplicate axis {na}")
            norm.append(na)
        inserted = set(norm)
        out_shape_list: List[int] = []
        di = 0
        for pos in range(out_rank):
            if pos in inserted:
                out_shape_list.append(1)
            else:
                out_shape_list.append(int(shape[di]))
                di += 1
        out_shape = tuple(out_shape_list)
        attrs = {"axes": [int(a) for a in sorted(norm)]}
        inputs = [x] + ([axes_name] if axes_name is not None else [])

        def fold(get: Callable[[str], np.ndarray]) -> List[Any]:
            return [get(x).reshape(out_shape)]

        return _OpResult([(dt, out_shape)], inputs, attrs, fold)

    # =======================================================================
    # Concat / Split / Slice / Gather / Pad / Tile / Expand
    # =======================================================================
    def _op_Concat(self, ctx: _Ctx) -> _OpResult:
        ctx.check_attrs(("axis",))
        ctx.check_nouts({1})
        if len(ctx.node.input) < 1 or any(not nm for nm in ctx.node.input):
            ctx.fail("E_GRAPH", f"Concat expects one or more non-empty inputs, got {list(ctx.node.input)!r}")
        names = list(ctx.node.input)
        dts = [ctx.dtype(n) for n in names]
        shapes = [ctx.shape(n) for n in names]
        dt = dts[0]
        if dt not in DTYPES:
            ctx.fail("E_DTYPE", f"Concat input {names[0]!r} has unsupported dtype {dt!r}")
        for nm, d in zip(names[1:], dts[1:]):
            if d != dt:
                ctx.fail("E_DTYPE", f"Concat inputs must share one dtype; {names[0]!r} is {dt}, {nm!r} is {d}")
        rank = len(shapes[0])
        if rank < 1:
            ctx.fail("E_SHAPE_INFER", "Concat requires rank >= 1 inputs (got scalar shape [])")
        for nm, shp in zip(names[1:], shapes[1:]):
            if len(shp) != rank:
                ctx.fail("E_SHAPE_INFER", f"Concat input {nm!r} rank {len(shp)} != {rank}")
        axis = ctx.int_attr("axis", required=True)
        ax = self._norm_axis_ctx(ctx, axis, rank, "Concat")
        out_shape = list(shapes[0])
        total = 0
        for nm, shp in zip(names, shapes):
            for i in range(rank):
                if i == ax:
                    continue
                if shp[i] != shapes[0][i]:
                    ctx.fail("E_SHAPE_INFER",
                             f"Concat input {nm!r} shape {list(shp)} != {list(shapes[0])} on non-concat axis {i}")
            total += shp[ax]
        out_shape[ax] = total
        out_shape_t = tuple(out_shape)

        def fold(get: Callable[[str], np.ndarray]) -> List[Any]:
            return [np.concatenate([get(n) for n in names], axis=ax)]

        return _OpResult([(dt, out_shape_t)], names, {"axis": int(ax)}, fold)

    def _op_Split(self, ctx: _Ctx) -> _OpResult:
        ctx.check_attrs(("axis", "split", "num_outputs"))
        nouts = len(ctx.outputs)
        if nouts < 1:
            ctx.fail("E_ATTR_VALUE", "Split requires at least 1 output")
        ctx.check_inputs(1, 2)
        x = ctx.iname(0, what="input")
        dt = ctx.dtype(x)
        if dt not in DTYPES:
            ctx.fail("E_DTYPE", f"Split input {x!r} has unsupported dtype {dt!r}")
        shape = ctx.shape(x)
        rank = len(shape)
        if rank < 1:
            ctx.fail("E_ATTR_VALUE", "Split requires input rank >= 1 (cannot split a scalar)")
        axis = ctx.int_attr("axis", 0)
        ax = self._norm_axis_ctx(ctx, axis, rank, "Split")
        dim = shape[ax]
        split_name = ctx.iname(1, required=False, what="split")
        if split_name is not None:
            if "split" in ctx.attrs:
                ctx.fail("E_ATTR_VALUE", "Split mixes split input and legacy split attribute")
            splits = ctx.const_ints(split_name, "split", ndim=1)
        elif "split" in ctx.attrs:
            splits = ctx.ints_attr("split")
        else:
            splits = None
        if "num_outputs" in ctx.attrs:
            no = ctx.int_attr("num_outputs")
            if no != nouts:
                ctx.fail("E_ATTR_VALUE",
                         f"Split num_outputs={no} does not match number of node outputs {nouts}")
        if splits is None:
            if dim % nouts != 0:
                ctx.fail("E_SHAPE_INFER",
                         f"Split axis {ax} of size {dim} cannot be split evenly into {nouts} outputs",
                         hint="provide explicit split sizes (split input or legacy split attribute) or make the dimension divisible")
            splits = [dim // nouts] * nouts
        else:
            if len(splits) != nouts:
                ctx.fail("E_ATTR_VALUE",
                         f"Split sizes {splits} length {len(splits)} must equal number of outputs {nouts}")
            if any(s < 0 for s in splits):
                ctx.fail("E_ATTR_VALUE", f"Split sizes must be non-negative, got {splits}")
            if sum(splits) != dim:
                ctx.fail("E_SHAPE_INFER",
                         f"Split sizes {splits} sum to {sum(splits)}, but axis {ax} has size {dim}",
                         hint="ONNX Split sizes must sum to the split axis dimension")
        outputs = [(dt, shape[:ax] + (int(s),) + shape[ax + 1:]) for s in splits]
        attrs = {"axis": int(ax), "split": [int(s) for s in splits]}
        inputs = [x] + ([split_name] if split_name is not None else [])

        def fold(get: Callable[[str], np.ndarray]) -> List[Any]:
            a = get(x)
            bounds = list(np.cumsum(splits, dtype=np.int64))[:-1]
            parts = np.split(a, bounds, axis=ax)
            return [p.copy() for p in parts]

        return _OpResult(outputs, inputs, attrs, fold)

    def _op_TopK(self, ctx: _Ctx) -> _OpResult:
        # P1 MVP (host-only): constant K, static X shape, 2 outputs (Values, Indices).
        # No device/kernel/runtime/plan lowering.
        ctx.check_attrs(("axis", "largest", "sorted"))
        ctx.check_nouts({2})
        ctx.check_inputs(2, 2)
        x = ctx.iname(0, what="X")
        k_name = ctx.iname(1, what="K")
        dt = ctx.dtype(x)
        if dt not in DTYPES:
            ctx.fail("E_DTYPE", f"TopK input X {x!r} has unsupported dtype {dt!r}")
        xshape = tuple(int(v) for v in ctx.shape(x))
        rank = len(xshape)
        if rank < 1:
            ctx.fail("E_SHAPE_INFER", "TopK requires input X rank >= 1")
        kdt = ctx.dtype(k_name)
        if kdt != "i64":
            ctx.fail("E_DTYPE",
                     f"TopK K must be int64, got {kdt!r} (ONNX TopK-11 requires tensor(int64))")
        kshape = tuple(int(v) for v in ctx.shape(k_name))
        if kshape != (1,):
            ctx.fail("E_ATTR_VALUE",
                     f"TopK K must be a 1-D single-element tensor with shape [1], got shape {list(kshape)}",
                     hint="MVP requires constant K as 1-D int64 tensor of shape [1] (no 0-D/scalar, no multi-element K)")
        if k_name not in self.consts:
            kind = "a runtime value" if k_name in self.env else "undefined"
            ctx.fail("E_ATTR_VALUE",
                     f"TopK K {k_name!r} must be a compile-time constant initializer, but it is {kind}",
                     hint="MVP only supports constant K; dynamic/runtime K makes output shape non-static")
        k_arr = self._get_const_array(k_name).astype(np.int64).reshape(-1)
        if k_arr.size != 1:
            ctx.fail("E_ATTR_VALUE",
                     f"TopK K must contain exactly 1 element, got {int(k_arr.size)}")
        k = int(k_arr[0])
        axis_raw = ctx.int_attr("axis", -1)
        axis = int(axis_raw)
        if axis < 0:
            axis += rank
        if axis < 0 or axis >= rank:
            ctx.fail("E_ATTR_VALUE",
                     f"TopK axis {axis_raw} is out of range for input rank {rank}")
        dim = int(xshape[axis])
        if k < 1 or k > dim:
            ctx.fail("E_ATTR_VALUE",
                     f"TopK k={k} is out of range for axis {axis} dim {dim} (X shape {list(xshape)})",
                     hint="TopK requires k in [1, axis_dim]")
        largest = ctx.int_attr("largest", 1)
        sorted_attr = ctx.int_attr("sorted", 1)
        if largest not in (0, 1):
            ctx.fail("E_ATTR_VALUE", f"TopK largest must be 0 or 1, got {largest!r}")
        if sorted_attr not in (0, 1):
            ctx.fail("E_ATTR_VALUE", f"TopK sorted must be 0 or 1, got {sorted_attr!r}")
        out_shape = tuple(list(xshape[:axis]) + [k] + list(xshape[axis + 1:]))
        attrs = {"axis": int(axis_raw), "largest": int(largest), "sorted": int(sorted_attr)}

        def fold(get: Callable[[str], np.ndarray]) -> List[Any]:
            xarr = np.asarray(get(x))
            kk_arr = np.asarray(get(k_name)).astype(np.int64).reshape(-1)
            kk = int(kk_arr[0])
            ax = int(axis_raw)
            if ax < 0:
                ax += xarr.ndim
            xm = np.moveaxis(xarr, ax, -1)
            flat = xm.reshape(-1, xm.shape[-1])
            vals_out = np.empty((flat.shape[0], kk), dtype=xarr.dtype)
            idx_out = np.empty((flat.shape[0], kk), dtype=np.int64)
            for r_i in range(flat.shape[0]):
                row = flat[r_i]
                idxs = np.arange(xm.shape[-1], dtype=np.int64)
                row_key = row.astype(np.float64) if row.dtype != np.float64 else row
                if int(largest) == 1:
                    order = np.lexsort((idxs, -row_key))
                else:
                    order = np.lexsort((idxs, row_key))
                sel = order[:kk].copy()
                if int(sorted_attr) == 1:
                    sel_key = row[sel].astype(np.float64) if row.dtype != np.float64 else row[sel]
                    sel_idx = idxs[sel]
                    if int(largest) == 1:
                        sel = sel[np.lexsort((sel_idx, -sel_key))]
                    else:
                        sel = sel[np.lexsort((sel_idx, sel_key))]
                vals_out[r_i] = row[sel]
                idx_out[r_i] = sel
            out_s = list(xm.shape[:-1]) + [kk]
            values = np.moveaxis(vals_out.reshape(out_s), -1, ax).astype(xarr.dtype, copy=False)
            indices = np.moveaxis(idx_out.reshape(out_s), -1, ax).astype(np.int64, copy=False)
            return [values, indices]

        return _OpResult([(dt, out_shape), ("i64", out_shape)], [x, k_name], attrs, fold)

    def _op_CumSum(self, ctx: _Ctx) -> _OpResult:
        # P1 MVP (host-only): constant scalar axis (int32/int64), static X
        # shape rank>=1, attrs exclusive/reverse in {0,1}. No device/kernel/
        # runtime/plan lowering.
        ctx.check_attrs(("exclusive", "reverse"))
        ctx.check_nouts({1})
        ctx.check_inputs(2, 2)
        x = ctx.iname(0, what="X")
        axis_name = ctx.iname(1, what="axis")
        dt = ctx.dtype(x)
        self._require_dtype(ctx, dt, CUMSUM_DTYPES, f"CumSum input X {x!r}")
        xshape = tuple(int(v) for v in ctx.shape(x))
        rank = len(xshape)
        if rank < 1:
            ctx.fail("E_SHAPE_INFER", "CumSum requires input X rank >= 1 (got scalar)")
        adt = ctx.dtype(axis_name)
        if adt not in ("i32", "i64"):
            ctx.fail("E_DTYPE",
                     f"CumSum axis {axis_name!r} must be int32/int64, got {adt!r} (ONNX CumSum-11 T2 constraint)")
        ashape = tuple(int(v) for v in ctx.shape(axis_name))
        if ashape != ():
            ctx.fail("E_SHAPE_INFER",
                     f"CumSum axis {axis_name!r} must be a scalar (rank-0) tensor, got shape {list(ashape)}",
                     hint="MVP requires a constant scalar (rank-0) axis; non-scalar axis is not supported")
        if axis_name not in self.consts:
            kind = "a runtime value" if axis_name in self.env else "undefined"
            ctx.fail("E_DYNAMIC_SHAPE",
                     f"CumSum axis {axis_name!r} must be a compile-time constant initializer, but it is {kind}",
                     hint="MVP only supports a constant axis; dynamic/runtime axis is not supported")
        axis_raw = int(self._get_const_array(axis_name).reshape(-1)[0])
        axis = axis_raw + rank if axis_raw < 0 else axis_raw
        if axis < 0 or axis >= rank:
            ctx.fail("E_ATTR_VALUE",
                     f"CumSum axis {axis_raw} is out of range for input rank {rank}")
        exclusive = ctx.int_attr("exclusive", 0)
        reverse = ctx.int_attr("reverse", 0)
        if exclusive not in (0, 1):
            ctx.fail("E_ATTR_VALUE", f"CumSum exclusive must be 0 or 1, got {exclusive!r}")
        if reverse not in (0, 1):
            ctx.fail("E_ATTR_VALUE", f"CumSum reverse must be 0 or 1, got {reverse!r}")
        attrs = {"exclusive": int(exclusive), "reverse": int(reverse)}

        def fold(get: Callable[[str], np.ndarray]) -> List[Any]:
            xarr = np.asarray(get(x))
            ax_arr = np.asarray(get(axis_name))
            ax = int(ax_arr.reshape(-1)[0])
            ax = ax + xarr.ndim if ax < 0 else ax
            return [cumsum_host(xarr, ax, exclusive, reverse)]

        return _OpResult([(dt, xshape)], [x, axis_name], attrs, fold)

    def _op_Slice(self, ctx: _Ctx) -> _OpResult:
        ctx.check_attrs(("starts", "ends", "axes", "steps"))
        ctx.check_nouts({1})
        ctx.check_inputs(1, 5)
        x = ctx.iname(0, what="data")
        dt = ctx.dtype(x)
        if dt not in DTYPES:
            ctx.fail("E_DTYPE", f"Slice input {x!r} has unsupported dtype {dt!r}")
        shape = ctx.shape(x)
        rank = len(shape)
        starts_name = ctx.iname(1, required=False, what="starts")
        ends_name = ctx.iname(2, required=False, what="ends")
        axes_name = ctx.iname(3, required=False, what="axes")
        steps_name = ctx.iname(4, required=False, what="steps")
        if starts_name is not None or ends_name is not None:
            if starts_name is None or ends_name is None:
                ctx.fail("E_GRAPH", f"Slice node {ctx.name!r} needs both starts and ends inputs (or legacy attributes)",
                         hint="ONNX Slice inputs are [data, starts, ends, axes?, steps?]")
            if any(k in ctx.attrs for k in ("starts", "ends", "axes", "steps")):
                ctx.fail("E_ATTR_VALUE", "Slice mixes tensor inputs and legacy Slice-1 attributes (starts/ends/axes/steps)")
            starts = ctx.const_ints(starts_name, "starts", ndim=1)
            ends = ctx.const_ints(ends_name, "ends", ndim=1)
            axes = ctx.const_ints(axes_name, "axes", ndim=1) if axes_name is not None else None
            steps = ctx.const_ints(steps_name, "steps", ndim=1) if steps_name is not None else None
        else:
            if "starts" not in ctx.attrs or "ends" not in ctx.attrs:
                ctx.fail("E_GRAPH", f"Slice node {ctx.name!r} is missing starts/ends (inputs or legacy attributes)")
            starts = ctx.ints_attr("starts")
            ends = ctx.ints_attr("ends")
            axes = ctx.ints_attr("axes") if "axes" in ctx.attrs else None
            steps = ctx.ints_attr("steps") if "steps" in ctx.attrs else None
        n = len(starts)
        if len(ends) != n:
            ctx.fail("E_ATTR_VALUE", f"Slice starts length {len(starts)} != ends length {len(ends)}")
        if axes is None:
            axes = list(range(n))
        elif len(axes) != n:
            ctx.fail("E_ATTR_VALUE", f"Slice axes length {len(axes)} must equal starts length {n}")
        if steps is None:
            steps = [1] * n
        elif len(steps) != n:
            ctx.fail("E_ATTR_VALUE", f"Slice steps length {len(steps)} must equal starts length {n}")
        entries: List[Tuple[int, int, int, int, int]] = []
        seen: set = set()
        if n > 0 and rank == 0:
            ctx.fail("E_ATTR_VALUE", "Slice cannot slice a scalar (rank 0) with non-empty starts/ends")
        for i in range(n):
            st, en, ax0, sp = int(starts[i]), int(ends[i]), int(axes[i]), int(steps[i])
            if sp == 0:
                ctx.fail("E_ATTR_VALUE", f"Slice steps[{i}] must be non-zero")
            if ax0 < -rank or ax0 >= rank:
                ctx.fail("E_ATTR_VALUE", f"Slice axes[{i}]={ax0} out of range for input rank {rank}")
            ax = ax0 + rank if ax0 < 0 else ax0
            if ax in seen:
                ctx.fail("E_ATTR_VALUE", f"Slice axes {axes} contain duplicate axis {ax}")
            seen.add(ax)
            dim = shape[ax]
            s, e, length = _slice_bounds(st, en, sp, dim)
            entries.append((ax, s, e, sp, length))
        entries.sort(key=lambda t: t[0])
        out_shape = list(shape)
        for ax, s, e, sp, length in entries:
            out_shape[ax] = length
        attrs = {
            "axes": [t[0] for t in entries],
            "starts": [t[1] for t in entries],
            "ends": [t[2] for t in entries],
            "steps": [t[3] for t in entries],
            "lengths": [t[4] for t in entries],
        }
        inputs = [x]
        for nm in (starts_name, ends_name, axes_name, steps_name):
            if nm is not None:
                inputs.append(nm)

        def fold(get: Callable[[str], np.ndarray]) -> List[Any]:
            a = get(x)
            for ax, s, e, sp, length in entries:
                idxs = s + np.arange(length, dtype=np.int64) * sp
                a = np.take(a, idxs, axis=ax)
            return [a]

        return _OpResult([(dt, tuple(out_shape))], inputs, attrs, fold)

    def _op_Gather(self, ctx: _Ctx) -> _OpResult:
        ctx.check_attrs(("axis",))
        ctx.check_nouts({1})
        ctx.check_inputs(2, 2)
        data = ctx.iname(0, what="data")
        idx = ctx.iname(1, what="indices")
        dt = ctx.dtype(data)
        if dt not in DTYPES:
            ctx.fail("E_DTYPE", f"Gather data {data!r} has unsupported dtype {dt!r}")
        idt = ctx.dtype(idx)
        if idt not in ("i32", "i64"):
            ctx.fail("E_DTYPE", f"Gather indices {idx!r} must be int32 or int64, got {idt!r}")
        dshape = ctx.shape(data)
        ishape = ctx.shape(idx)
        rank = len(dshape)
        if rank < 1:
            ctx.fail("E_SHAPE_INFER", "Gather requires data rank >= 1 (got scalar data)")
        axis = ctx.int_attr("axis", 0)
        ax = self._norm_axis_ctx(ctx, axis, rank, "Gather")
        out_shape = dshape[:ax] + ishape + dshape[ax + 1:]

        def fold(get: Callable[[str], np.ndarray]) -> List[Any]:
            a = get(data)
            ind = get(idx).astype(np.int64)
            try:
                return [np.take(a, ind, axis=ax)]
            except Exception as exc:
                raise _FoldSkip(f"Gather indices out of range: {exc}")

        return _OpResult([(dt, out_shape)], [data, idx], {"axis": int(ax)}, fold)

    def _op_GatherElements(self, ctx: _Ctx) -> _OpResult:
        # P1 MVP: constant indices only, static shapes, host/IR interpret semantics.
        # No runtime/device lowering (lowering fail-closed).
        ctx.check_attrs(("axis",))
        ctx.check_nouts({1})
        ctx.check_inputs(2, 2)
        data = ctx.iname(0, what="data")
        indices = ctx.iname(1, what="indices")
        dt = ctx.dtype(data)
        if dt not in DTYPES:
            ctx.fail("E_DTYPE", f"GatherElements data {data!r} has unsupported dtype {dt!r}")
        idt = ctx.dtype(indices)
        if idt != "i64":
            ctx.fail("E_DTYPE",
                     f"GatherElements indices {indices!r} must be int64, got {idt!r} (MVP requires constant int64 indices)")
        dshape = tuple(int(x) for x in ctx.shape(data))
        ishape = tuple(int(x) for x in ctx.shape(indices))
        drank = len(dshape)
        irank = len(ishape)
        if drank < 1:
            ctx.fail("E_SHAPE_INFER", "GatherElements data must have rank >= 1")
        if irank < 1:
            ctx.fail("E_SHAPE_INFER", "GatherElements indices must have rank >= 1")
        if drank != irank:
            ctx.fail("E_SHAPE_MISMATCH",
                     f"GatherElements requires data rank ({drank}) == indices rank ({irank}) (same-rank per ONNX spec)")
        axis = ctx.int_attr("axis", 0)
        if axis < -drank or axis >= drank:
            ctx.fail("E_ATTR_VALUE", f"GatherElements axis {axis} out of range for rank {drank}")
        ax = axis + drank if axis < 0 else axis
        for d in range(drank):
            if d == ax:
                continue
            if ishape[d] > dshape[d]:
                ctx.fail("E_SHAPE_MISMATCH",
                         f"GatherElements indices shape {list(ishape)} exceeds data shape {list(dshape)} "
                         f"on non-axis dim {d} (axis={ax}); indices dim must be <= data dim for non-axis dims")
        # Indices must be constant initializer/folded const (static, auditable) for MVP.
        if indices not in self.consts:
            kind = "a runtime value" if indices in self.env else "undefined"
            ctx.fail("E_GATHER_DYNAMIC_INDEX",
                     f"GatherElements indices {indices!r} must be a compile-time constant initializer, but it is {kind}",
                     hint="MVP only supports constant indices; dynamic/runtime indices require future runtime kernel work")
        ind_arr = self._get_const_array(indices).astype(np.int64)
        if tuple(int(x) for x in ind_arr.shape) != ishape:
            ctx.fail("E_SHAPE_INFER",
                     f"GatherElements indices const shape {list(ind_arr.shape)} disagrees with declared shape {list(ishape)}")
        dim = int(dshape[ax])
        # Normalize negative indices and validate bounds (no silent/native IndexError).
        norm = np.empty_like(ind_arr)
        it = np.nditer(ind_arr, flags=["multi_index"])
        for v in it:
            coord = it.multi_index
            idxv = int(v)
            orig = idxv
            if idxv < 0:
                idxv = idxv + dim
            if idxv < 0 or idxv >= dim:
                ctx.fail("E_INDEX_OOB",
                         f"GatherElements index out of bounds at coord {list(coord)} axis {ax}: "
                         f"index {orig} normalized to {idxv} for dim {dim} (data shape {list(dshape)})")
            norm[coord] = idxv
        out_shape = ishape
        attrs = {"axis": int(ax)}
        return _OpResult([(dt, out_shape)], [data, indices], attrs, fold=None)

    def _op_ScatterND(self, ctx: _Ctx) -> _OpResult:
        # P1 MVP: constant indices only, reduction=none, static shapes, K == rank(data).
        # No runtime/device lowering; host/IR semantics only (numpy/ONNX reference).
        ctx.check_attrs(("reduction",))
        ctx.check_nouts({1})
        ctx.check_inputs(3, 3)
        data = ctx.iname(0, what="data")
        indices = ctx.iname(1, what="indices")
        updates = ctx.iname(2, what="updates")
        dt = ctx.dtype(data)
        udt = ctx.dtype(updates)
        idt = ctx.dtype(indices)
        if dt != udt:
            ctx.fail("E_DTYPE",
                     f"ScatterND updates dtype {udt!r} must match data dtype {dt!r}")
        if idt != "i64":
            ctx.fail("E_DTYPE",
                     f"ScatterND indices must be int64, got {idt!r} (ONNX ScatterND requires tensor(int64))")
        # Supported data/update dtypes (must be representable in IR/host interpret).
        _SCATTER_DT = {"f32", "f16", "i32", "i64", "i16", "i8", "u8", "u16", "u32", "u64", "bool"}
        if dt not in _SCATTER_DT:
            ctx.fail("E_DTYPE",
                     f"ScatterND data dtype {dt!r} is not supported by this MVP")
        reduction = ctx.str_attr("reduction", "none")
        if reduction != "none":
            ctx.fail("E_SCATTER_REDUCTION_UNSUPPORTED",
                     f"ScatterND reduction={reduction!r} is not supported (only 'none')")
        dshape = tuple(int(x) for x in ctx.shape(data))
        ishape = tuple(int(x) for x in ctx.shape(indices))
        ushape = tuple(int(x) for x in ctx.shape(updates))
        drank = len(dshape)
        irank = len(ishape)
        if drank < 1:
            ctx.fail("E_SHAPE_INFER", "ScatterND data must have rank >= 1")
        if irank < 1:
            ctx.fail("E_SHAPE_INFER", "ScatterND indices must have rank >= 1")
        K = int(ishape[-1])
        if K != drank:
            ctx.fail("E_SCATTER_UNSUPPORTED",
                     f"ScatterND MVP requires indices.shape[-1] (K={K}) == rank(data) ({drank}); "
                     f"slice updates (K < rank(data)) are not supported")
        if K < 1:
            ctx.fail("E_SHAPE_INFER", f"ScatterND indices last dim K must be >= 1, got {K}")
        expected_updates = tuple(int(x) for x in ishape[:-1])
        # K == rank(data) => updates shape must equal indices.shape[:-1]
        if ushape != expected_updates:
            ctx.fail("E_SHAPE_INFER",
                     f"ScatterND updates shape {list(ushape)} must equal indices.shape[:-1] {list(expected_updates)} "
                     f"when K == rank(data) (data shape {list(dshape)})")
        # Indices must be constant initializer/folded const (static, auditable).
        if indices not in self.consts:
            kind = "a runtime value" if indices in self.env else "undefined"
            ctx.fail("E_SCATTER_DYNAMIC_INDEX",
                     f"ScatterND indices {indices!r} must be a compile-time constant initializer, but it is {kind}",
                     hint="MVP only supports constant indices; dynamic/runtime indices require future runtime kernel work")
        ind_arr = self._get_const_array(indices).astype(np.int64)
        if tuple(int(x) for x in ind_arr.shape) != ishape:
            ctx.fail("E_SHAPE_INFER",
                     f"ScatterND indices const shape {list(ind_arr.shape)} disagrees with declared shape {list(ishape)}")
        # Normalize negative indices and validate bounds; detect duplicates.
        flat = ind_arr.reshape(-1, K)
        norm = np.empty_like(flat)
        seen = set()
        for row_i in range(flat.shape[0]):
            key_parts = []
            for axis in range(K):
                idxv = int(flat[row_i, axis])
                dim = int(dshape[axis])
                if idxv < 0:
                    idxv = idxv + dim
                if idxv < 0 or idxv >= dim:
                    ctx.fail("E_INDEX_OOB",
                             f"ScatterND index out of bounds at update {row_i} axis {axis}: "
                             f"index {int(flat[row_i, axis])} normalized to {idxv} for dim {dim} (data shape {list(dshape)})")
                norm[row_i, axis] = idxv
                key_parts.append(idxv)
            key = tuple(key_parts)
            if key in seen:
                ctx.fail("E_SCATTER_DUPLICATE_INDEX",
                         f"ScatterND duplicate index tuple {list(key)} at update {row_i} is not allowed for reduction='none'")
            seen.add(key)
        # MVP semantics are enforced at import time (const indices). Keep attrs minimal;
        # lowering is fail-closed (no device scatter kernel).
        attrs = {
            "reduction": "none",
        }
        return _OpResult([(dt, dshape)], [data, indices, updates], attrs, fold=None)

    def _op_GatherND(self, ctx: _Ctx) -> _OpResult:
        # P1 MVP: constant indices only, batch_dims=0, static shapes, host/IR interpret semantics.
        # No runtime/device lowering (lowering fail-closed).
        ctx.check_attrs(("batch_dims",))
        ctx.check_nouts({1})
        ctx.check_inputs(2, 2)
        data = ctx.iname(0, what="data")
        indices = ctx.iname(1, what="indices")
        dt = ctx.dtype(data)
        if dt not in DTYPES:
            ctx.fail("E_DTYPE", f"GatherND data {data!r} has unsupported dtype {dt!r}")
        idt = ctx.dtype(indices)
        if idt != "i64":
            # ONNX spec requires tensor(int64); keep strict for MVP (matches ScatterND).
            ctx.fail("E_DTYPE",
                     f"GatherND indices {indices!r} must be int64, got {idt!r} (MVP requires constant int64 indices)")
        dshape = tuple(int(x) for x in ctx.shape(data))
        ishape = tuple(int(x) for x in ctx.shape(indices))
        drank = len(dshape)
        irank = len(ishape)
        if drank < 1:
            ctx.fail("E_SHAPE_INFER", "GatherND data must have rank >= 1")
        if irank < 1:
            ctx.fail("E_SHAPE_INFER", "GatherND indices must have rank >= 1")
        batch_dims = ctx.int_attr("batch_dims", 0)
        if batch_dims != 0:
            ctx.fail("E_ATTR_VALUE",
                     f"GatherND batch_dims={batch_dims} is not supported by this MVP (only batch_dims=0)",
                     hint="reshape/loop batch_dims cases before export, or extend MVP")
        K = int(ishape[-1])
        if K < 0 or K > drank:
            ctx.fail("E_SHAPE_MISMATCH",
                     f"GatherND indices last dim K={K} must be in [0, rank(data)={drank}] (batch_dims=0)")
        # Indices must be constant initializer/folded const (static, auditable) for MVP.
        if indices not in self.consts:
            kind = "a runtime value" if indices in self.env else "undefined"
            ctx.fail("E_GATHER_DYNAMIC_INDEX",
                     f"GatherND indices {indices!r} must be a compile-time constant initializer, but it is {kind}",
                     hint="MVP only supports constant indices; dynamic/runtime indices require future runtime kernel work")
        ind_arr = self._get_const_array(indices).astype(np.int64)
        if tuple(int(x) for x in ind_arr.shape) != ishape:
            ctx.fail("E_SHAPE_INFER",
                     f"GatherND indices const shape {list(ind_arr.shape)} disagrees with declared shape {list(ishape)}")
        # Normalize negative indices and validate bounds (no silent/native IndexError).
        flat = ind_arr.reshape(-1, K) if K > 0 else np.empty((int(np.prod(ishape[:-1])) if ishape[:-1] else 1, 0), dtype=np.int64)
        for row_i in range(flat.shape[0]):
            for axis in range(K):
                idxv = int(flat[row_i, axis])
                dim = int(dshape[axis])
                orig = idxv
                if idxv < 0:
                    idxv = idxv + dim
                if idxv < 0 or idxv >= dim:
                    ctx.fail("E_INDEX_OOB",
                             f"GatherND index out of bounds at row {row_i} axis {axis}: "
                             f"index {orig} normalized to {idxv} for dim {dim} (data shape {list(dshape)})")
        out_shape = tuple(int(x) for x in ishape[:-1]) + tuple(int(x) for x in dshape[K:])
        attrs = {"batch_dims": int(batch_dims)}
        return _OpResult([(dt, out_shape)], [data, indices], attrs, fold=None)

    def _op_ScatterElements(self, ctx: _Ctx) -> _OpResult:
        # P1 MVP: constant indices only, reduction=none, static shapes, indices/updates
        # same shape and same rank as data. Host/IR semantics only (numpy/ONNX reference).
        ctx.check_attrs(("axis", "reduction"))
        ctx.check_nouts({1})
        ctx.check_inputs(3, 3)
        data = ctx.iname(0, what="data")
        indices = ctx.iname(1, what="indices")
        updates = ctx.iname(2, what="updates")
        dt = ctx.dtype(data)
        udt = ctx.dtype(updates)
        idt = ctx.dtype(indices)
        if dt != udt:
            ctx.fail("E_DTYPE",
                     f"ScatterElements updates dtype {udt!r} must match data dtype {dt!r}")
        if idt != "i64":
            ctx.fail("E_DTYPE",
                     f"ScatterElements indices must be int64, got {idt!r} (MVP requires tensor(int64))")
        _SCATTER_DT = {"f32", "f16", "i32", "i64", "i16", "i8", "u8", "u16", "u32", "u64", "bool"}
        if dt not in _SCATTER_DT:
            ctx.fail("E_DTYPE",
                     f"ScatterElements data dtype {dt!r} is not supported by this MVP")
        reduction = ctx.str_attr("reduction", "none")
        if reduction != "none":
            ctx.fail("E_SCATTER_REDUCTION_UNSUPPORTED",
                     f"ScatterElements reduction={reduction!r} is not supported (only 'none')")
        dshape = tuple(int(x) for x in ctx.shape(data))
        ishape = tuple(int(x) for x in ctx.shape(indices))
        ushape = tuple(int(x) for x in ctx.shape(updates))
        drank = len(dshape)
        if drank < 1:
            ctx.fail("E_SHAPE_INFER", "ScatterElements data must have rank >= 1")
        if len(ishape) != drank:
            ctx.fail("E_SHAPE_INFER",
                     f"ScatterElements indices rank {len(ishape)} must equal data rank {drank}")
        if len(ushape) != drank:
            ctx.fail("E_SHAPE_INFER",
                     f"ScatterElements updates rank {len(ushape)} must equal data rank {drank}")
        if ishape != ushape:
            ctx.fail("E_SHAPE_INFER",
                     f"ScatterElements indices shape {list(ishape)} must equal updates shape {list(ushape)}")
        axis_raw = ctx.int_attr("axis", 0)
        axis = int(axis_raw)
        if axis < 0:
            axis += drank
        if axis < 0 or axis >= drank:
            ctx.fail("E_ATTR_VALUE",
                     f"ScatterElements axis {axis_raw} is out of range for data rank {drank}")
        # ONNX ScatterElements: indices.shape[i] <= data.shape[i] for all i != axis.
        for i in range(drank):
            if i == axis:
                continue
            if int(ishape[i]) > int(dshape[i]):
                ctx.fail("E_SHAPE_INFER",
                         f"ScatterElements indices shape dim {i} ({ishape[i]}) exceeds data shape dim {i} ({dshape[i]}) for axis {axis} "
                         f"(indices {list(ishape)} data {list(dshape)})",
                         hint="ONNX ScatterElements requires indices.shape[i] <= data.shape[i] for all i != axis")
        # Indices must be constant initializer/folded const (static, auditable).
        if indices not in self.consts:
            kind = "a runtime value" if indices in self.env else "undefined"
            ctx.fail("E_SCATTER_DYNAMIC_INDEX",
                     f"ScatterElements indices {indices!r} must be a compile-time constant initializer, but it is {kind}",
                     hint="MVP only supports constant indices; dynamic/runtime indices require future runtime kernel work")
        ind_arr = self._get_const_array(indices).astype(np.int64)
        if tuple(int(x) for x in ind_arr.shape) != ishape:
            ctx.fail("E_SHAPE_INFER",
                     f"ScatterElements indices const shape {list(ind_arr.shape)} disagrees with declared shape {list(ishape)}")
        dim = int(dshape[axis])
        # Normalize negative indices and validate bounds; detect duplicate destination tuples.
        norm = np.array(ind_arr, dtype=np.int64, copy=True)
        seen = set()
        for coord in np.ndindex(*ishape):
            idxv = int(ind_arr[coord])
            orig = idxv
            if idxv < 0:
                idxv += dim
            if idxv < 0 or idxv >= dim:
                ctx.fail("E_INDEX_OOB",
                         f"ScatterElements index out of bounds at coord {list(coord)} axis {axis}: "
                         f"index {orig} normalized to {idxv} for dim {dim} (data shape {list(dshape)})")
            full = list(coord)
            full[axis] = idxv
            tup = tuple(int(x) for x in full)
            if tup in seen:
                ctx.fail("E_SCATTER_DUPLICATE_INDEX",
                         f"ScatterElements duplicate target index tuple {list(tup)} is not allowed for reduction='none'")
            seen.add(tup)
            norm[coord] = idxv
        attrs = {
            "axis": int(axis),
            "reduction": "none",
        }
        return _OpResult([(dt, dshape)], [data, indices, updates], attrs, fold=None)

    def _op_Pad(self, ctx: _Ctx) -> _OpResult:
        ctx.check_attrs(("mode", "pads", "value"))
        ctx.check_nouts({1})
        if len(ctx.node.input) > 3:
            ctx.fail("E_ATTR_VALUE",
                     f"Pad with {len(ctx.node.input)} inputs (axes input, opset 18+) is not supported in v1 (opset 13-17 only)",
                     hint="keep the graph at opset 13-17 and pad all spatial dims")
        ctx.check_inputs(1, 3)
        x = ctx.iname(0, what="data")
        dt = ctx.dtype(x)
        if dt not in DTYPES:
            ctx.fail("E_DTYPE", f"Pad input {x!r} has unsupported dtype {dt!r}")
        shape = ctx.shape(x)
        rank = len(shape)
        mode = ctx.str_attr("mode", "constant")
        if mode == "":
            mode = "constant"
        if mode not in ("constant", "reflect", "edge"):
            ctx.fail("E_ATTR_VALUE",
                     f"Pad mode {mode!r} is not supported in v1 (supported: constant, reflect, edge)",
                     hint="export with a supported pad mode or decompose the padding")
        pads_name = ctx.iname(1, required=False, what="pads")
        cv_name = ctx.iname(2, required=False, what="constant_value")
        if pads_name is not None:
            if "pads" in ctx.attrs:
                ctx.fail("E_ATTR_VALUE", "Pad mixes pads input and legacy pads attribute")
            pads = ctx.const_ints(pads_name, "pads", ndim=1)
        elif "pads" in ctx.attrs:
            pads = ctx.ints_attr("pads")
        else:
            ctx.fail("E_GRAPH", f"Pad node {ctx.name!r} is missing pads (input 1 or legacy pads attribute)")
            raise AssertionError
        if len(pads) != 2 * rank:
            ctx.fail("E_ATTR_VALUE",
                     f"Pad pads {pads} length {len(pads)} must equal 2*rank = {2 * rank} (begin..., end...)")
        if any(p < 0 for p in pads):
            ctx.fail("E_ATTR_VALUE",
                     f"negative pads (cropping) are not supported in v1, got pads={pads}",
                     hint="express cropping as an explicit Slice followed by Pad")
        const_val: Any = None
        has_cv = False
        if cv_name is not None:
            if "value" in ctx.attrs:
                ctx.fail("E_ATTR_VALUE", "Pad mixes constant_value input and legacy value attribute")
            if ctx.dtype(cv_name) != dt:
                ctx.fail("E_DTYPE",
                         f"Pad constant_value {cv_name!r} dtype {ctx.dtype(cv_name)} must match data dtype {dt}")
            carr = ctx.const_array(cv_name, "constant_value")
            if carr.size != 1:
                ctx.fail("E_SHAPE_INFER",
                         f"Pad constant_value {cv_name!r} must be a scalar (1 element), got shape {list(carr.shape)}")
            const_val = carr.reshape(-1)[0].item()
            has_cv = True
        elif "value" in ctx.attrs:
            if mode != "constant":
                ctx.fail("E_ATTR_VALUE", f"legacy Pad value attribute is only valid for mode='constant' (got {mode!r})")
            v = ctx.float_attr("value", 0.0, allow_nonfinite=True)
            if dtype_info(dt).kind in ("int", "uint"):
                if dt == "bool" or not float(v).is_integer():
                    ctx.fail("E_ATTR_VALUE", f"Pad value attribute {v!r} must be an integer for data dtype {dt}")
                const_val = int(v)
            elif dt == "bool":
                const_val = bool(v)
            else:
                const_val = float(v)
            has_cv = True
        if has_cv and dt == "bool":
            const_val = bool(const_val)
        elif has_cv and dtype_info(dt).kind in ("int", "uint"):
            const_val = int(const_val)
        elif has_cv:
            const_val = float(const_val)
        attrs: Dict[str, Any] = {"mode": mode, "pads": [int(p) for p in pads]}
        if has_cv:
            attrs["constant_value"] = const_val
        out_shape = tuple(int(shape[i]) + int(pads[i]) + int(pads[rank + i]) for i in range(rank))
        inputs = [x]
        for nm in (pads_name, cv_name):
            if nm is not None:
                inputs.append(nm)

        def fold(get: Callable[[str], np.ndarray]) -> List[Any]:
            a = get(x)
            widths = [(int(pads[i]), int(pads[rank + i])) for i in range(rank)]
            if not widths:
                return [a.copy()]
            if mode == "constant":
                cv = const_val
                if cv is None:
                    cv = False if dt == "bool" else 0
                if dt in FP8_DTYPES:
                    cv = np.asarray(cv).astype(numpy_dtype(dt)).item()
                return [np.pad(a, widths, mode="constant", constant_values=cv)]
            return [np.pad(a, widths, mode=mode)]

        return _OpResult([(dt, out_shape)], inputs, attrs, fold)

    def _op_Tile(self, ctx: _Ctx) -> _OpResult:
        ctx.check_attrs(())
        ctx.check_nouts({1})
        ctx.check_inputs(2, 2)
        x = ctx.iname(0, what="input")
        rep = ctx.iname(1, what="repeats")
        dt = ctx.dtype(x)
        if dt not in DTYPES:
            ctx.fail("E_DTYPE", f"Tile input {x!r} has unsupported dtype {dt!r}")
        shape = ctx.shape(x)
        rank = len(shape)
        reps = ctx.const_ints(rep, "repeats", ndim=1)
        if len(reps) != rank:
            ctx.fail("E_SHAPE_INFER",
                     f"Tile repeats {reps} length {len(reps)} must equal input rank {rank}",
                     hint="ONNX Tile repeats is a 1-D tensor with one repeat count per input axis")
        if any(r < 0 for r in reps):
            ctx.fail("E_ATTR_VALUE", f"Tile repeats must be non-negative, got {reps}")
        out_shape = tuple(int(shape[i]) * int(reps[i]) for i in range(rank))

        def fold(get: Callable[[str], np.ndarray]) -> List[Any]:
            a = get(x)
            if rank == 0:
                return [a.copy()]
            return [np.tile(a, reps)]

        return _OpResult([(dt, out_shape)], [x, rep], {"repeats": [int(r) for r in reps]}, fold)

    def _op_Expand(self, ctx: _Ctx) -> _OpResult:
        ctx.check_attrs(())
        ctx.check_nouts({1})
        ctx.check_inputs(2, 2)
        x = ctx.iname(0, what="input")
        shp_name = ctx.iname(1, what="shape")
        dt = ctx.dtype(x)
        if dt not in DTYPES:
            ctx.fail("E_DTYPE", f"Expand input {x!r} has unsupported dtype {dt!r}")
        shape = ctx.shape(x)
        target = ctx.const_ints(shp_name, "shape", ndim=1)
        if any(d < 0 for d in target):
            ctx.fail("E_SHAPE_INFER", f"Expand shape input contains negative dims {target}")
        try:
            out_shape = _broadcast_shapes(shape, tuple(int(d) for d in target))
        except ValueError as exc:
            ctx.fail("E_SHAPE_INFER", f"Expand shape {target} is not broadcast-compatible with input shape {list(shape)}: {exc}")
            raise
        if numel_of(out_shape) > self.max_numel:
            ctx.fail("E_LIMIT", f"Expand output numel {numel_of(out_shape)} exceeds max_numel {self.max_numel}")
        if len(out_shape) > self.max_rank:
            ctx.fail("E_LIMIT", f"Expand output rank {len(out_shape)} exceeds max_rank {self.max_rank}")

        def fold(get: Callable[[str], np.ndarray]) -> List[Any]:
            try:
                return [np.broadcast_to(get(x), out_shape).copy()]
            except Exception as exc:
                raise _FoldSkip(f"broadcast_to failed: {exc}")

        return _OpResult([(dt, out_shape)], [x, shp_name], {"shape": [int(d) for d in out_shape]}, fold)

    # =======================================================================
    # Convolution family
    # =======================================================================
    def _conv_geom(self, ctx: _Ctx, x_shape: Tuple[int, ...], w_shape: Tuple[int, ...], *,
                   what: str) -> Tuple[int, List[int], List[int], List[int], List[int], List[int], List[int]]:
        """Validate Conv attributes + shapes; return geometry tuple.

        Returns (group, kernel, strides, dilations, out_spatial, pads, out_channels).
        """
        rank = len(x_shape)
        if len(w_shape) != rank:
            ctx.fail("E_SHAPE_INFER",
                     f"{what} input rank {rank} (shape {list(x_shape)}) does not match weight rank {len(w_shape)} (shape {list(w_shape)})")
        if rank < 3 or rank > 5:
            ctx.fail("E_UNSUPPORTED_OP",
                     f"{what} supports only 1-D/2-D/3-D convolution (input rank 3..5), got rank {rank}",
                     hint="reshape/flatten higher-rank inputs before convolution")
        spatial = rank - 2
        group = ctx.int_attr("group", 1)
        if group < 1:
            ctx.fail("E_ATTR_VALUE", f"{what} group must be >= 1, got {group}")
        strides = ctx.ints_attr("strides", [1] * spatial)
        dilations = ctx.ints_attr("dilations", [1] * spatial)
        if len(strides) != spatial:
            ctx.fail("E_ATTR_VALUE", f"{what} strides {strides} length {len(strides)} != spatial rank {spatial}")
        if len(dilations) != spatial:
            ctx.fail("E_ATTR_VALUE", f"{what} dilations {dilations} length {len(dilations)} != spatial rank {spatial}")
        if any(s < 1 for s in strides):
            ctx.fail("E_ATTR_VALUE", f"{what} strides must be >= 1, got {strides}")
        if any(d < 1 for d in dilations):
            ctx.fail("E_ATTR_VALUE", f"{what} dilations must be >= 1, got {dilations}")
        kernel = list(w_shape[2:])
        if "kernel_shape" in ctx.attrs:
            ks = ctx.ints_attr("kernel_shape")
            if ks != kernel:
                ctx.fail("E_SHAPE_INFER",
                         f"{what} kernel_shape attribute {ks} does not match weight spatial dims {kernel}")
        if any(k < 1 for k in kernel):
            ctx.fail("E_SHAPE_INFER", f"{what} weight spatial dims must be >= 1, got {kernel}")
        auto_pad = ctx.str_attr("auto_pad", "NOTSET")
        if auto_pad == "":
            auto_pad = "NOTSET"
        if auto_pad not in ("NOTSET", "SAME_UPPER", "SAME_LOWER", "VALID"):
            ctx.fail("E_ATTR_VALUE", f"{what} auto_pad {auto_pad!r} is not supported (NOTSET/SAME_UPPER/SAME_LOWER/VALID)")
        if auto_pad == "NOTSET":
            if "pads" in ctx.attrs:
                pads = ctx.ints_attr("pads")
                if len(pads) != 2 * spatial:
                    ctx.fail("E_ATTR_VALUE", f"{what} pads {pads} length {len(pads)} != 2*spatial = {2 * spatial}")
                if any(p < 0 for p in pads):
                    ctx.fail("E_ATTR_VALUE", f"{what} pads must be non-negative, got {pads}")
            else:
                pads = [0] * (2 * spatial)
        elif auto_pad == "VALID":
            pads = [0] * (2 * spatial)
        else:
            # SAME_*: pad so output = ceil(dim / stride)
            pads = [0] * (2 * spatial)
            for i in range(spatial):
                dim = x_shape[2 + i]
                out = (dim + strides[i] - 1) // strides[i]
                total = max((out - 1) * strides[i] + (kernel[i] - 1) * dilations[i] + 1 - dim, 0)
                if auto_pad == "SAME_UPPER":
                    begin = total // 2
                else:
                    begin = total - total // 2
                pads[i] = begin
                pads[i + spatial] = total - begin
        if x_shape[1] % group != 0:
            ctx.fail("E_SHAPE_INFER",
                     f"{what} input channels {x_shape[1]} is not divisible by group {group}",
                     hint=f"group={group} requires C_in % group == 0 and weight C_in/group")
        if w_shape[1] != x_shape[1] // group:
            ctx.fail("E_SHAPE_INFER",
                     f"{what} weight in-channels {w_shape[1]} != input channels/group = {x_shape[1]}/{group} = {x_shape[1] // group}",
                     hint="weight shape must be [C_out, C_in/group, k...]; check group, NCHW layout and weight layout")
        out_channels = w_shape[0]
        if out_channels % group != 0:
            ctx.fail("E_SHAPE_INFER", f"{what} weight out-channels {out_channels} is not divisible by group {group}")
        out_spatial: List[int] = []
        for i in range(spatial):
            eff = (kernel[i] - 1) * dilations[i] + 1
            num = x_shape[2 + i] + pads[i] + pads[i + spatial] - eff
            if num < 0:
                ctx.fail("E_SHAPE_INFER",
                         f"{what} output spatial dim {i} is negative: input {x_shape[2 + i]} + pads {pads[i]}+{pads[i + spatial]} < effective kernel {eff}")
            o = num // strides[i] + 1
            if o < 1:
                ctx.fail("E_SHAPE_INFER",
                         f"{what} output spatial dim {i} is {o}: input {x_shape[2 + i]}, kernel {kernel[i]}, stride {strides[i]}, dilation {dilations[i]}, pads ({pads[i]},{pads[i + spatial]})")
            out_spatial.append(o)
        return group, kernel, strides, dilations, out_spatial, pads, out_channels

    def _op_Conv(self, ctx: _Ctx) -> _OpResult:
        ctx.check_attrs(("auto_pad", "dilations", "group", "kernel_shape", "pads", "strides"))
        ctx.check_nouts({1})
        ctx.check_inputs(2, 3)
        x = ctx.iname(0, what="X")
        w = ctx.iname(1, what="W")
        b = ctx.iname(2, required=False, what="B")
        dx, dw = ctx.dtype(x), ctx.dtype(w)
        self._require_dtype(ctx, dx, FLOAT_DTYPES, f"Conv input {x!r}")
        if dw != dx:
            ctx.fail("E_DTYPE", f"Conv weight {w!r} dtype {dw!r} must match input dtype {dx!r}")
        x_shape, w_shape = ctx.shape(x), ctx.shape(w)
        group, kernel, strides, dilations, out_spatial, pads, out_channels = self._conv_geom(
            ctx, x_shape, w_shape, what="Conv")
        if b is not None:
            if ctx.dtype(b) != dx:
                ctx.fail("E_DTYPE", f"Conv bias {b!r} dtype {ctx.dtype(b)!r} must match input dtype {dx!r}")
            b_shape = ctx.shape(b)
            if b_shape != (out_channels,):
                ctx.fail("E_SHAPE_INFER",
                         f"Conv bias {b!r} shape {list(b_shape)} must be [{out_channels}]")
        out_shape = (x_shape[0], out_channels) + tuple(out_spatial)
        attrs = {
            "auto_pad": "NOTSET",
            "pads": [int(p) for p in pads],
            "strides": [int(s) for s in strides],
            "dilations": [int(d) for d in dilations],
            "group": int(group),
            "kernel_shape": [int(k) for k in kernel],
        }
        inputs = [x, w] + ([b] if b is not None else [])

        def fold(get: Callable[[str], np.ndarray]) -> List[Any]:
            return [_fold_conv(get(x), get(w), get(b) if b is not None else None,
                               strides, pads, dilations, group)]

        return _OpResult([(dx, out_shape)], inputs, attrs, fold)

    def _op_ConvTranspose(self, ctx: _Ctx) -> _OpResult:
        ctx.check_attrs(("auto_pad", "dilations", "group", "kernel_shape", "output_padding",
                         "output_shape", "pads", "strides"))
        ctx.check_nouts({1})
        ctx.check_inputs(2, 3)
        x = ctx.iname(0, what="X")
        w = ctx.iname(1, what="W")
        b = ctx.iname(2, required=False, what="B")
        dx, dw = ctx.dtype(x), ctx.dtype(w)
        self._require_dtype(ctx, dx, FLOAT_DTYPES, f"ConvTranspose input {x!r}")
        if dw != dx:
            ctx.fail("E_DTYPE", f"ConvTranspose weight {w!r} dtype {dw!r} must match input dtype {dx!r}")
        x_shape, w_shape = ctx.shape(x), ctx.shape(w)
        rank = len(x_shape)
        if len(w_shape) != rank:
            ctx.fail("E_SHAPE_INFER",
                     f"ConvTranspose input rank {rank} does not match weight rank {len(w_shape)}")
        if rank < 3 or rank > 5:
            ctx.fail("E_UNSUPPORTED_OP",
                     f"ConvTranspose supports only 1-D/2-D/3-D convolution (input rank 3..5), got rank {rank}")
        spatial = rank - 2
        group = ctx.int_attr("group", 1)
        if group < 1:
            ctx.fail("E_ATTR_VALUE", f"ConvTranspose group must be >= 1, got {group}")
        strides = ctx.ints_attr("strides", [1] * spatial)
        dilations = ctx.ints_attr("dilations", [1] * spatial)
        out_pad = ctx.ints_attr("output_padding", [0] * spatial)
        if len(strides) != spatial:
            ctx.fail("E_ATTR_VALUE", f"ConvTranspose strides {strides} length != spatial rank {spatial}")
        if len(dilations) != spatial:
            ctx.fail("E_ATTR_VALUE", f"ConvTranspose dilations {dilations} length != spatial rank {spatial}")
        if len(out_pad) != spatial:
            ctx.fail("E_ATTR_VALUE", f"ConvTranspose output_padding {out_pad} length != spatial rank {spatial}")
        if any(s < 1 for s in strides) or any(d < 1 for d in dilations):
            ctx.fail("E_ATTR_VALUE", "ConvTranspose strides and dilations must be >= 1")
        for i in range(spatial):
            lim = max(strides[i], dilations[i])
            if out_pad[i] < 0 or out_pad[i] >= lim:
                ctx.fail("E_ATTR_VALUE",
                         f"ConvTranspose output_padding[{i}]={out_pad[i]} must satisfy 0 <= p < max(stride, dilation) = {lim}")
        kernel = list(w_shape[2:])
        if any(k < 1 for k in kernel):
            ctx.fail("E_SHAPE_INFER", f"ConvTranspose weight spatial dims must be >= 1, got {kernel}")
        if "kernel_shape" in ctx.attrs and ctx.ints_attr("kernel_shape") != kernel:
            ctx.fail("E_SHAPE_INFER",
                     f"ConvTranspose kernel_shape {ctx.ints_attr('kernel_shape')} does not match weight spatial dims {kernel}")
        if w_shape[0] != x_shape[1]:
            ctx.fail("E_SHAPE_INFER",
                     f"ConvTranspose weight in-channels {w_shape[0]} != input channels {x_shape[1]}",
                     hint="ConvTranspose weight shape is [C_in, C_out/group, k...]")
        if x_shape[1] % group != 0:
            ctx.fail("E_SHAPE_INFER", f"ConvTranspose input channels {x_shape[1]} not divisible by group {group}")
        per_group_in = x_shape[1] // group
        if w_shape[1] <= 0 or w_shape[1] != w_shape[1]:
            ctx.fail("E_SHAPE_INFER", f"ConvTranspose weight has invalid C_out/group {w_shape[1]}")
        out_channels = w_shape[1] * group
        # ONNX requires weight[0] == input C (always), weight[1] = C_out/group; also w_shape[0] == group*w_shape[1] when group>1? not strictly, but C_in = group * W_in_per_group and W_in_per_group == w_shape[0]/group? Our scatter uses w split by group along axis 0: each group has w[g] of shape (w_shape[0]/group, w_shape[1], k...). x channel per group = x_shape[1]/group must equal w_shape[0]/group => w_shape[0]==x_shape[1]. Good.
        auto_pad = ctx.str_attr("auto_pad", "NOTSET")
        if auto_pad == "":
            auto_pad = "NOTSET"
        if auto_pad not in ("NOTSET", "SAME_UPPER", "SAME_LOWER", "VALID"):
            ctx.fail("E_ATTR_VALUE", f"ConvTranspose auto_pad {auto_pad!r} is not supported")
        eff_k = [(kernel[i] - 1) * dilations[i] + 1 for i in range(spatial)]
        has_pads = "pads" in ctx.attrs
        has_os = "output_shape" in ctx.attrs
        pads_attr: List[int] = []
        if has_pads:
            pads_attr = ctx.ints_attr("pads")
            if len(pads_attr) != 2 * spatial or any(p < 0 for p in pads_attr):
                ctx.fail("E_ATTR_VALUE",
                         f"ConvTranspose pads {pads_attr} must have {2 * spatial} non-negative entries")
        if has_os:
            os_attr = ctx.ints_attr("output_shape")
            if len(os_attr) != spatial:
                ctx.fail("E_ATTR_VALUE",
                         f"ConvTranspose output_shape {os_attr} length != spatial rank {spatial}")
            if auto_pad not in ("NOTSET", "VALID"):
                ctx.fail("E_ATTR_VALUE",
                         "ConvTranspose output_shape cannot be combined with auto_pad SAME_UPPER/SAME_LOWER")
            if has_pads:
                ctx.fail("E_ATTR_VALUE", "ConvTranspose output_shape cannot be combined with pads")
            if any(p != 0 for p in out_pad):
                ctx.fail("E_ATTR_VALUE", "ConvTranspose output_shape cannot be combined with non-zero output_padding")
            out_spatial = []
            pads = [0] * (2 * spatial)
            for i in range(spatial):
                o = int(os_attr[i])
                need = strides[i] * (x_shape[2 + i] - 1) + eff_k[i] - o
                if need < 0:
                    ctx.fail("E_SHAPE_INFER",
                             f"ConvTranspose output_shape[{i}]={o} is too large for input {x_shape[2 + i]} (max {strides[i] * (x_shape[2 + i] - 1) + eff_k[i]})")
                pads[i] = need // 2
                pads[i + spatial] = need - pads[i]
                b_i = pads[i]
                e_i = pads[i + spatial]
                # Validate output via general formula (must be >= 1 and consistent)
                if o < 1:
                    ctx.fail("E_SHAPE_INFER", f"ConvTranspose output_shape[{i}]={o} must be >= 1")
                out_spatial.append(o)
                # sanity check formula
                chk = strides[i] * (x_shape[2 + i] - 1) + eff_k[i] - b_i - e_i
                if chk != o:
                    ctx.fail("E_SHAPE_INFER",
                             f"ConvTranspose output_shape[{i}]={o} is inconsistent with computed output {chk}")
        elif auto_pad in ("SAME_UPPER", "SAME_LOWER"):
            if has_pads:
                ctx.fail("E_ATTR_VALUE", "ConvTranspose auto_pad SAME_* cannot be combined with pads")
            out_spatial = []
            pads = [0] * (2 * spatial)
            for i in range(spatial):
                o = x_shape[2 + i] * strides[i]
                total = max(strides[i] * (x_shape[2 + i] - 1) + out_pad[i] + eff_k[i] - o, 0)
                if auto_pad == "SAME_UPPER":
                    b_i = total // 2
                else:
                    b_i = total - total // 2
                pads[i] = b_i
                pads[i + spatial] = total - b_i
                if o < 1:
                    ctx.fail("E_SHAPE_INFER", f"ConvTranspose output spatial dim {i} is {o} (< 1)")
                out_spatial.append(o)
        else:
            pads = pads_attr if has_pads else [0] * (2 * spatial)
            out_spatial = []
            for i in range(spatial):
                o = strides[i] * (x_shape[2 + i] - 1) + out_pad[i] + eff_k[i] - pads[i] - pads[i + spatial]
                if o < 1:
                    ctx.fail("E_SHAPE_INFER",
                             f"ConvTranspose output spatial dim {i} is {o}: stride {strides[i]}, input {x_shape[2 + i]}, output_padding {out_pad[i]}, effective kernel {eff_k[i]}, pads ({pads[i]},{pads[i + spatial]})")
                out_spatial.append(o)
        if b is not None:
            if ctx.dtype(b) != dx:
                ctx.fail("E_DTYPE", f"ConvTranspose bias {b!r} dtype {ctx.dtype(b)!r} must match input dtype {dx!r}")
            if ctx.shape(b) != (out_channels,):
                ctx.fail("E_SHAPE_INFER",
                         f"ConvTranspose bias {b!r} shape {list(ctx.shape(b))} must be [{out_channels}]")
        out_shape = (x_shape[0], out_channels) + tuple(out_spatial)
        attrs = {
            "pads": [int(p) for p in pads],
            "strides": [int(s) for s in strides],
            "dilations": [int(d) for d in dilations],
            "group": int(group),
            "kernel_shape": [int(k) for k in kernel],
            "output_padding": [int(p) for p in out_pad],
            "output_shape": [int(o) for o in out_spatial],
        }
        inputs = [x, w] + ([b] if b is not None else [])

        def fold(get: Callable[[str], np.ndarray]) -> List[Any]:
            return [_fold_conv_transpose(get(x), get(w), get(b) if b is not None else None,
                                         strides, pads, dilations, out_pad, group, tuple(out_spatial))]

        return _OpResult([(dx, out_shape)], inputs, attrs, fold)

    def _op_QLinearConv(self, ctx: _Ctx) -> _OpResult:
        ctx.check_attrs(("auto_pad", "dilations", "group", "kernel_shape", "pads", "strides"))
        ctx.check_nouts({1})
        ctx.check_inputs(8, 9)
        x = ctx.iname(0, what="x")
        xs = ctx.iname(1, what="x_scale")
        xzp = ctx.iname(2, what="x_zero_point")
        w = ctx.iname(3, what="w")
        ws = ctx.iname(4, what="w_scale")
        wzp = ctx.iname(5, what="w_zero_point")
        ys = ctx.iname(6, what="y_scale")
        yzp = ctx.iname(7, what="y_zero_point")
        b = ctx.iname(8, required=False, what="B")
        dx, dw = ctx.dtype(x), ctx.dtype(w)
        if dx not in ("i8", "u8"):
            ctx.fail("E_DTYPE", f"QLinearConv input {x!r} must be int8 or uint8, got {dx!r}")
        if dw not in ("i8", "u8"):
            ctx.fail("E_DTYPE", f"QLinearConv weight {w!r} must be int8 or uint8, got {dw!r}")
        if ctx.dtype(xzp) != dx:
            ctx.fail("E_DTYPE", f"QLinearConv x_zero_point {xzp!r} dtype {ctx.dtype(xzp)!r} must match input dtype {dx!r}")
        if ctx.dtype(wzp) != dw:
            ctx.fail("E_DTYPE", f"QLinearConv w_zero_point {wzp!r} dtype {ctx.dtype(wzp)!r} must match weight dtype {dw!r}")
        for nm, role in ((xs, "x_scale"), (ws, "w_scale"), (ys, "y_scale")):
            if ctx.dtype(nm) != "f32":
                ctx.fail("E_DTYPE", f"QLinearConv {role} {nm!r} must be float32, got {ctx.dtype(nm)!r}")
        dy = ctx.dtype(yzp)
        if dy not in ("i8", "u8"):
            ctx.fail("E_DTYPE", f"QLinearConv y_zero_point {yzp!r} must be int8 or uint8, got {dy!r}")
        if b is not None:
            if ctx.dtype(b) != "i32":
                ctx.fail("E_DTYPE", f"QLinearConv bias {b!r} must be int32, got {ctx.dtype(b)!r}")
        x_shape, w_shape = ctx.shape(x), ctx.shape(w)
        group, kernel, strides, dilations, out_spatial, pads, out_channels = self._conv_geom(
            ctx, x_shape, w_shape, what="QLinearConv")
        if b is not None and ctx.shape(b) not in ((out_channels,), (1,)):
            ctx.fail("E_SHAPE_INFER",
                     f"QLinearConv bias {b!r} shape {list(ctx.shape(b))} must be [{out_channels}] or [1]")
        # scale / zero point scalars & per-channel vectors (must be constants)
        x_scale = ctx.const_scalar_float(xs, "x_scale")
        y_scale = ctx.const_scalar_float(ys, "y_scale")
        if x_scale <= 0 or y_scale <= 0:
            ctx.fail("E_ATTR_VALUE", f"QLinearConv scales must be > 0, got x_scale={x_scale}, y_scale={y_scale}")
        x_zp = ctx.const_scalar_int(xzp, "x_zero_point")
        w_zp_arr = ctx.const_array(wzp, "w_zero_point")
        w_sc_arr = ctx.const_array(ws, "w_scale")
        for nm, role in ((wzp, "w_zero_point"), (ws, "w_scale")):
            shp = ctx.shape(nm)
            if shp not in ((1,), (out_channels,), ()):
                ctx.fail("E_SHAPE_INFER",
                         f"QLinearConv {role} {nm!r} must be scalar or 1-D of {out_channels} (per output channel), got shape {list(shp)}")
        if numel_of(ctx.shape(wzp)) != numel_of(ctx.shape(ws)):
            ctx.fail("E_SHAPE_INFER",
                     f"QLinearConv w_zero_point shape {list(ctx.shape(wzp))} and w_scale shape {list(ctx.shape(ws))} must have equal size")
        if np.any(w_sc_arr <= 0) or not np.all(np.isfinite(w_sc_arr)):
            ctx.fail("E_ATTR_VALUE", "QLinearConv w_scale values must be finite and > 0")
        ys_arr = ctx.const_array(ys, "y_scale")
        y_zp = ctx.const_scalar_int(yzp, "y_zero_point")
        yzp_arr = ctx.const_array(yzp, "y_zero_point")
        if yzp_arr.size != 1:
            ctx.fail("E_SHAPE_INFER",
                     f"QLinearConv y_zero_point {yzp!r} must be a scalar, got shape {list(ctx.shape(yzp))}")
        xzp_arr = ctx.const_array(xzp, "x_zero_point")
        if xzp_arr.size != 1:
            ctx.fail("E_SHAPE_INFER",
                     f"QLinearConv x_zero_point {xzp!r} must be a scalar, got shape {list(ctx.shape(xzp))}")
        if numel_of(ctx.shape(ys)) != 1:
            ctx.fail("E_SHAPE_INFER", f"QLinearConv y_scale {ys!r} must be a scalar, got shape {list(ctx.shape(ys))}")
        if numel_of(ctx.shape(xs)) != 1:
            ctx.fail("E_SHAPE_INFER", f"QLinearConv x_scale {xs!r} must be a scalar, got shape {list(ctx.shape(xs))}")
        out_shape = (x_shape[0], out_channels) + tuple(out_spatial)
        attrs = {
            "auto_pad": "NOTSET",
            "pads": [int(p) for p in pads],
            "strides": [int(s) for s in strides],
            "dilations": [int(d) for d in dilations],
            "group": int(group),
            "kernel_shape": [int(k) for k in kernel],
        }
        inputs = [x, xs, xzp, w, ws, wzp, ys, yzp] + ([b] if b is not None else [])
        if b is not None and ctx.shape(b) == (1,):
            attrs["bias_scalar"] = 1

        def fold(get: Callable[[str], np.ndarray]) -> List[Any]:
            # ONNX QLinearConv reference: integer convolution + int32 bias first,
            # then multiply by (x_scale * w_scale / y_scale), add y_zero_point,
            # round to nearest even and saturate to the output dtype.
            x_int = get(x).astype(np.int32) - int(x_zp)
            w_int = get(w).astype(np.int32)
            w_np = np.asarray(w_zp_arr).reshape(-1)
            if w_np.size == 1:
                w_np = np.repeat(w_np, out_channels)
            w_int = w_int - w_np.astype(np.int32).reshape(1, -1, *([1] * len(kernel)))
            ws_np = np.asarray(w_sc_arr, dtype=np.float32).reshape(-1)
            if ws_np.size == 1:
                ws_np = np.repeat(ws_np, out_channels)
            bias = None
            if b is not None:
                bias = get(b).astype(np.float64).reshape(out_channels)
            res = _fold_conv(x_int.astype(np.float64), w_int.astype(np.float64), bias,
                             strides, pads, dilations, group)
            factor = (np.float32(x_scale) * ws_np / np.float32(y_scale)).astype(np.float32)
            factor = factor.reshape((1, out_channels) + (1,) * len(kernel))
            yf = res * factor.astype(np.float64) + float(y_zp)
            yq = np.round(yf)
            info = np.iinfo(numpy_dtype(dy))
            yq = np.clip(yq, info.min, info.max)
            return [yq.astype(numpy_dtype(dy))]

        return _OpResult([(dy, out_shape)], inputs, attrs, fold)

    # =======================================================================
    # Quantized helpers: QLinearMatMul (default domain) and the
    # com.microsoft QLinearAdd / QLinearGlobalAveragePool contrib ops.
    # =======================================================================
    def _q_float_scale(self, ctx: _Ctx, name: str, what: str) -> np.ndarray:
        if ctx.dtype(name) != "f32":
            ctx.fail("E_DTYPE", f"{ctx.op} {what} {name!r} must be float32, got {ctx.dtype(name)!r}")
        arr = np.asarray(ctx.const_array(name, what), dtype=np.float32)
        if arr.size == 0 or not np.all(np.isfinite(arr)) or np.any(arr <= 0):
            ctx.fail("E_ATTR_VALUE", f"{ctx.op} {what} {name!r} values must be finite and > 0")
        return arr

    def _q_zero_point(self, ctx: _Ctx, name: str, what: str, *,
                      must_dtype: Optional[str] = None) -> np.ndarray:
        dt = ctx.dtype(name)
        if dt not in ("i8", "u8"):
            ctx.fail("E_DTYPE", f"{ctx.op} {what} {name!r} must be int8 or uint8, got {dt!r}")
        if must_dtype is not None and dt != must_dtype:
            ctx.fail("E_DTYPE", f"{ctx.op} {what} {name!r} dtype {dt!r} must match {must_dtype!r}")
        arr = np.asarray(ctx.const_array(name, what))
        info = np.iinfo(numpy_dtype(dt))
        if arr.size and (np.any(arr.astype(np.int64) < info.min) or np.any(arr.astype(np.int64) > info.max)):
            ctx.fail("E_ATTR_VALUE", f"{ctx.op} {what} {name!r} values fall outside the {dt} range")
        return arr

    def _q_broadcast_check(self, ctx: _Ctx, name: str, shape: Sequence[int],
                           out_shape: Sequence[int], what: str) -> None:
        try:
            _broadcast_shapes(tuple(shape), tuple(out_shape))
        except ValueError as exc:
            ctx.fail("E_SHAPE_INFER",
                     f"{ctx.op} {what} {name!r} shape {list(shape)} is not broadcastable to "
                     f"output shape {list(out_shape)}: {exc}")

    def _op_QLinearMatMul(self, ctx: _Ctx) -> _OpResult:
        ctx.check_attrs(())
        ctx.check_nouts({1})
        ctx.check_inputs(8, 8)
        a = ctx.iname(0, what="A")
        a_s = ctx.iname(1, what="a_scale")
        a_zp = ctx.iname(2, what="a_zero_point")
        b = ctx.iname(3, what="B")
        b_s = ctx.iname(4, what="b_scale")
        b_zp = ctx.iname(5, what="b_zero_point")
        y_s = ctx.iname(6, what="y_scale")
        y_zp = ctx.iname(7, what="y_zero_point")
        da, db = ctx.dtype(a), ctx.dtype(b)
        for nm, dt, role in ((a, da, "A"), (b, db, "B")):
            if dt not in ("i8", "u8"):
                ctx.fail("E_DTYPE", f"QLinearMatMul input {role} {nm!r} must be int8 or uint8, got {dt!r}")
        a_scale = self._q_float_scale(ctx, a_s, "a_scale")
        b_scale = self._q_float_scale(ctx, b_s, "b_scale")
        self._q_float_scale(ctx, y_s, "y_scale")
        a_zp_arr = self._q_zero_point(ctx, a_zp, "a_zero_point", must_dtype=da)
        b_zp_arr = self._q_zero_point(ctx, b_zp, "b_zero_point", must_dtype=db)
        dy = ctx.dtype(y_zp)
        y_zp_arr = self._q_zero_point(ctx, y_zp, "y_zero_point")
        ash, bsh = ctx.shape(a), ctx.shape(b)
        if len(ash) < 1 or len(bsh) < 1:
            ctx.fail("E_SHAPE_INFER",
                     f"QLinearMatMul requires inputs of rank >= 1, got shapes {list(ash)} and {list(bsh)}")
        if numel_of(ctx.shape(y_s)) != 1:
            ctx.fail("E_SHAPE_INFER",
                     f"QLinearMatMul y_scale {y_s!r} must be a scalar or 1-element tensor, got shape {list(ctx.shape(y_s))}")
        if numel_of(ctx.shape(y_zp)) != 1:
            ctx.fail("E_SHAPE_INFER",
                     f"QLinearMatMul y_zero_point {y_zp!r} must be a scalar or 1-element tensor, got shape {list(ctx.shape(y_zp))}")
        a2 = (1,) + tuple(ash) if len(ash) == 1 else tuple(ash)
        b2 = tuple(bsh) + (1,) if len(bsh) == 1 else tuple(bsh)
        if a2[-1] != b2[-2]:
            ctx.fail("E_SHAPE_INFER",
                     f"QLinearMatMul inner dimensions do not match: {list(ash)} @ {list(bsh)} "
                     f"(K={a2[-1]} vs {b2[-2]})",
                     hint="last dim of A must equal second-to-last dim of B")
        try:
            batch = _broadcast_shapes(a2[:-2], b2[:-2])
        except ValueError as exc:
            ctx.fail("E_SHAPE_INFER", f"QLinearMatMul batch dims are not broadcastable: {list(ash)} @ {list(bsh)}: {exc}")
            raise
        res = list(batch) + [a2[-2], b2[-1]]
        if len(ash) == 1:
            del res[-2]
        if len(bsh) == 1:
            del res[-1]
        out_shape = tuple(int(d) for d in res)
        if len(out_shape) > self.max_rank:
            ctx.fail("E_LIMIT", f"QLinearMatMul output rank {len(out_shape)} exceeds max_rank {self.max_rank}")
        if numel_of(out_shape) > self.max_numel:
            ctx.fail("E_LIMIT", f"QLinearMatMul output numel {numel_of(out_shape)} exceeds max_numel {self.max_numel}")
        if ctx.shape(a_s) != ctx.shape(a_zp):
            ctx.fail("E_SHAPE_INFER",
                     f"QLinearMatMul a_scale shape {list(ctx.shape(a_s))} must equal a_zero_point shape {list(ctx.shape(a_zp))}")
        if ctx.shape(b_s) != ctx.shape(b_zp):
            ctx.fail("E_SHAPE_INFER",
                     f"QLinearMatMul b_scale shape {list(ctx.shape(b_s))} must equal b_zero_point shape {list(ctx.shape(b_zp))}")
        m_dim, n_dim = int(a2[-2]), int(b2[-1])
        a_row_shape = tuple(a2[:-1]) + (1,)
        b_col_shape = tuple(b2[:-2]) + (1, n_dim)
        for nm, role in ((a_s, "a_scale"), (a_zp, "a_zero_point")):
            shp = tuple(ctx.shape(nm))
            ok = numel_of(shp) == 1 or shp == (m_dim,) or shp == a_row_shape
            if not ok:
                ctx.fail("E_SHAPE_INFER",
                         f"QLinearMatMul {role} {nm!r} shape {list(shp)} must be scalar, 1-element, "
                         f"[{m_dim}] or {list(a_row_shape)} (per-row)")
        for nm, role in ((b_s, "b_scale"), (b_zp, "b_zero_point")):
            shp = tuple(ctx.shape(nm))
            ok = numel_of(shp) == 1 or shp == (n_dim,) or shp == b_col_shape
            if not ok:
                ctx.fail("E_SHAPE_INFER",
                         f"QLinearMatMul {role} {nm!r} shape {list(shp)} must be scalar, 1-element, "
                         f"[{n_dim}] or {list(b_col_shape)} (per-column)")

        def fold(get: Callable[[str], np.ndarray]) -> List[Any]:
            # ONNX QLinearMatMul reference semantics: integer matmul with
            # zero-point offsets in int32, multiply by a_scale*b_scale/y_scale,
            # round to nearest even, THEN add y_zero_point and saturate.
            a_arr = np.asarray(get(a)).astype(np.int32)
            b_arr = np.asarray(get(b)).astype(np.int32)
            if a_arr.ndim == 1:
                a_arr = a_arr.reshape((1,) + a_arr.shape)
            if b_arr.ndim == 1:
                b_arr = b_arr.reshape(b_arr.shape + (1,))

            def norm_aux(arr: np.ndarray, which: str) -> np.ndarray:
                arr = np.asarray(arr)
                if arr.size == 1:
                    return arr.reshape(())
                if which == "a":
                    return arr.reshape((m_dim, 1)) if arr.shape == (m_dim,) else arr
                return arr.reshape((1, n_dim)) if arr.shape == (n_dim,) else arr

            a_arr = a_arr - norm_aux(get(a_zp), "a").astype(np.int32)
            b_arr = b_arr - norm_aux(get(b_zp), "b").astype(np.int32)
            acc = np.matmul(a_arr, b_arr)
            a_sc = norm_aux(get(a_s), "a")
            b_sc = norm_aux(get(b_s), "b")
            y_sc = np.asarray(get(y_s))
            prod = a_sc * b_sc / y_sc
            out = np.rint(acc * prod)
            out = out + np.asarray(get(y_zp), dtype=out.dtype)
            if len(ash) == 1:
                out = np.squeeze(out, axis=-2)
            if len(bsh) == 1:
                out = np.squeeze(out, axis=-1)
            info = np.iinfo(numpy_dtype(dy))
            out = np.clip(out, info.min, info.max)
            return [out.astype(numpy_dtype(dy))]

        inputs = [a, a_s, a_zp, b, b_s, b_zp, y_s, y_zp]
        return _OpResult([(dy, out_shape)], inputs, {}, fold)

    def _op_QLinearAdd(self, ctx: _Ctx) -> _OpResult:
        ctx.check_attrs(())
        ctx.check_nouts({1})
        ctx.check_inputs(8, 8)
        a = ctx.iname(0, what="A")
        a_s = ctx.iname(1, what="A_scale")
        a_zp = ctx.iname(2, what="A_zero_point")
        b = ctx.iname(3, what="B")
        b_s = ctx.iname(4, what="B_scale")
        b_zp = ctx.iname(5, what="B_zero_point")
        c_s = ctx.iname(6, what="C_scale")
        c_zp = ctx.iname(7, what="C_zero_point")
        da, db = ctx.dtype(a), ctx.dtype(b)
        for nm, dt, role in ((a, da, "A"), (b, db, "B")):
            if dt not in ("i8", "u8"):
                ctx.fail("E_DTYPE", f"QLinearAdd input {role} {nm!r} must be int8 or uint8, got {dt!r}")
        self._q_float_scale(ctx, a_s, "A_scale")
        self._q_float_scale(ctx, b_s, "B_scale")
        c_scale = self._q_float_scale(ctx, c_s, "C_scale")
        a_zp_arr = self._q_zero_point(ctx, a_zp, "A_zero_point", must_dtype=da)
        b_zp_arr = self._q_zero_point(ctx, b_zp, "B_zero_point", must_dtype=db)
        dy = ctx.dtype(c_zp)
        c_zp_arr = self._q_zero_point(ctx, c_zp, "C_zero_point")
        ash, bsh = ctx.shape(a), ctx.shape(b)
        try:
            out_shape = _broadcast_shapes(ash, bsh)
        except ValueError as exc:
            ctx.fail("E_SHAPE_INFER",
                     f"QLinearAdd inputs {a!r} {list(ash)} and {b!r} {list(bsh)} are not broadcastable: {exc}")
            raise
        out_shape = tuple(int(d) for d in out_shape)
        if len(out_shape) > self.max_rank:
            ctx.fail("E_LIMIT", f"QLinearAdd output rank {len(out_shape)} exceeds max_rank {self.max_rank}")
        if numel_of(out_shape) > self.max_numel:
            ctx.fail("E_LIMIT", f"QLinearAdd output numel {numel_of(out_shape)} exceeds max_numel {self.max_numel}")
        for nm, role in ((a_s, "A_scale"), (a_zp, "A_zero_point"),
                         (b_s, "B_scale"), (b_zp, "B_zero_point"),
                         (c_s, "C_scale"), (c_zp, "C_zero_point")):
            self._q_broadcast_check(ctx, nm, ctx.shape(nm), out_shape, role)

        def fold(get: Callable[[str], np.ndarray]) -> List[Any]:
            # ORT 1.32 com.microsoft QLinearAdd semantics (probed): float32
            # dequantize both inputs, add, divide by C_scale, add C_zero_point
            # in float, then round-to-nearest-even and saturate.
            def aux(arr: np.ndarray) -> np.ndarray:
                arr = np.asarray(arr, dtype=np.float32)
                pad = (1,) * (len(out_shape) - arr.ndim)
                return np.broadcast_to(arr.reshape(pad + arr.shape), out_shape)
            a_f = np.broadcast_to(get(a).astype(np.float32), out_shape)
            b_f = np.broadcast_to(get(b).astype(np.float32), out_shape)
            a_q = (a_f - aux(a_zp_arr)) * aux(get(a_s))
            b_q = (b_f - aux(b_zp_arr)) * aux(get(b_s))
            out = np.rint((a_q + b_q) / aux(c_scale) + aux(c_zp_arr))
            info = np.iinfo(numpy_dtype(dy))
            out = np.clip(out, info.min, info.max)
            return [out.astype(numpy_dtype(dy))]

        inputs = [a, a_s, a_zp, b, b_s, b_zp, c_s, c_zp]
        return _OpResult([(dy, out_shape)], inputs, {}, fold, domain=COM_MICROSOFT_DOMAIN)

    def _op_QLinearGlobalAveragePool(self, ctx: _Ctx) -> _OpResult:
        ctx.check_attrs(("channels_last",))
        ctx.check_nouts({1})
        ctx.check_inputs(5, 5)
        x = ctx.iname(0, what="X")
        xs = ctx.iname(1, what="x_scale")
        xzp = ctx.iname(2, what="x_zero_point")
        ys = ctx.iname(3, what="y_scale")
        yzp = ctx.iname(4, what="y_zero_point")
        dx = ctx.dtype(x)
        if dx not in ("i8", "u8"):
            ctx.fail("E_DTYPE", f"QLinearGlobalAveragePool input X {x!r} must be int8 or uint8, got {dx!r}")
        x_scale = self._q_float_scale(ctx, xs, "x_scale")
        y_scale = self._q_float_scale(ctx, ys, "y_scale")
        x_zp_arr = self._q_zero_point(ctx, xzp, "x_zero_point", must_dtype=dx)
        dy = ctx.dtype(yzp)
        y_zp_arr = self._q_zero_point(ctx, yzp, "y_zero_point")
        for nm, role in ((xs, "x_scale"), (xzp, "x_zero_point"),
                         (ys, "y_scale"), (yzp, "y_zero_point")):
            if numel_of(ctx.shape(nm)) != 1:
                ctx.fail("E_SHAPE_INFER",
                         f"QLinearGlobalAveragePool {role} {nm!r} must be a scalar or 1-element tensor, "
                         f"got shape {list(ctx.shape(nm))}")
        cl = ctx.bool_attr_int("channels_last", 0)
        shape = ctx.shape(x)
        rank = len(shape)
        if rank < 3 or rank > 5:
            ctx.fail("E_UNSUPPORTED_OP",
                     f"QLinearGlobalAveragePool supports input rank 3..5, got rank {rank} (shape {list(shape)})")
        if cl == 1:
            if rank != 4:
                ctx.fail("E_UNSUPPORTED_OP",
                         f"QLinearGlobalAveragePool channels_last=1 supports only rank-4 inputs, got rank {rank}")
            out_shape = (int(shape[0]), 1, 1, int(shape[3]))
            axes = (1, 2)
        else:
            out_shape = tuple(int(d) for d in shape[:2]) + (1,) * (rank - 2)
            axes = tuple(range(2, rank))
        x_sc = float(x_scale.reshape(-1)[0])
        y_sc = float(y_scale.reshape(-1)[0])
        x_zp_v = int(x_zp_arr.reshape(-1)[0])
        y_zp_v = int(y_zp_arr.reshape(-1)[0])

        def fold(get: Callable[[str], np.ndarray]) -> List[Any]:
            # ORT 1.32 com.microsoft QLinearGlobalAveragePool semantics:
            # mean_spatial((X - x_zp) * x_scale) / y_scale, rint, then + y_zp.
            xf = (get(x).astype(np.float32) - np.float32(x_zp_v)) * np.float32(x_sc)
            m = xf.mean(axis=axes, keepdims=True)
            out = np.rint(m / np.float32(y_sc)) + np.float32(y_zp_v)
            info = np.iinfo(numpy_dtype(dy))
            out = np.clip(out, info.min, info.max)
            return [out.astype(numpy_dtype(dy))]

        inputs = [x, xs, xzp, ys, yzp]
        return _OpResult([(dy, out_shape)], inputs, {"channels_last": int(cl)}, fold,
                         domain=COM_MICROSOFT_DOMAIN)

    def _op_FusedPointwise(self, ctx: _Ctx) -> _OpResult:
        ctx.fail(
            "E_UNSUPPORTED_OP",
            "FusedPointwise is an IR-internal fused op produced by xmnpu_passes.optimize_graph; "
            "it cannot appear in an ONNX model",
            hint="expand it with xmnpu_passes.expand_fused before lowering, or compile with optimize=False",
        )

    # =======================================================================
    # MatMul / Gemm
    # =======================================================================
    def _op_MatMul(self, ctx: _Ctx) -> _OpResult:
        ctx.check_attrs(())
        ctx.check_nouts({1})
        ctx.check_inputs(2, 2)
        a = ctx.iname(0, what="A")
        b = ctx.iname(1, what="B")
        da, db = ctx.dtype(a), ctx.dtype(b)
        self._require_dtype(ctx, da, FLOAT_DTYPES, f"MatMul input {a!r}")
        if db != da:
            ctx.fail("E_DTYPE", f"MatMul inputs {a!r} ({da}) and {b!r} ({db}) must have the same dtype")
        ash, bsh = ctx.shape(a), ctx.shape(b)
        if len(ash) < 1 or len(bsh) < 1:
            ctx.fail("E_SHAPE_INFER", f"MatMul requires inputs of rank >= 1, got shapes {list(ash)} and {list(bsh)}")
        a2 = (1,) + ash if len(ash) == 1 else ash
        b2 = bsh + (1,) if len(bsh) == 1 else bsh
        if a2[-1] != b2[-2]:
            ctx.fail("E_SHAPE_INFER",
                     f"MatMul inner dimensions do not match: {list(ash)} @ {list(bsh)} (K={a2[-1]} vs {b2[-2]})",
                     hint="last dim of A must equal second-to-last dim of B")
        try:
            batch = _broadcast_shapes(a2[:-2], b2[:-2])
        except ValueError as exc:
            ctx.fail("E_SHAPE_INFER", f"MatMul batch dims are not broadcastable: {list(ash)} @ {list(bsh)}: {exc}")
            raise
        res = list(batch) + [a2[-2], b2[-1]]
        if len(ash) == 1:
            del res[-2]
        if len(bsh) == 1:
            del res[-1]
        out_shape = tuple(res)
        if len(out_shape) > self.max_rank:
            ctx.fail("E_LIMIT", f"MatMul output rank {len(out_shape)} exceeds max_rank {self.max_rank}")
        if numel_of(out_shape) > self.max_numel:
            ctx.fail("E_LIMIT", f"MatMul output numel {numel_of(out_shape)} exceeds max_numel {self.max_numel}")

        def fold(get: Callable[[str], np.ndarray]) -> List[Any]:
            aa = get(a)
            bb = get(b)
            calc = np.float64 if aa.dtype == np.float64 else np.float32
            with np.errstate(all="ignore"):
                return [np.matmul(aa.astype(calc), bb.astype(calc)).astype(aa.dtype)]

        return _OpResult([(da, out_shape)], [a, b], {}, fold)

    def _op_Gemm(self, ctx: _Ctx) -> _OpResult:
        ctx.check_attrs(("alpha", "beta", "transA", "transB"))
        ctx.check_nouts({1})
        ctx.check_inputs(2, 3)
        a = ctx.iname(0, what="A")
        b = ctx.iname(1, what="B")
        c = ctx.iname(2, required=False, what="C")
        da, db = ctx.dtype(a), ctx.dtype(b)
        self._require_dtype(ctx, da, FLOAT_DTYPES, f"Gemm input {a!r}")
        if db != da:
            ctx.fail("E_DTYPE", f"Gemm inputs {a!r} ({da}) and {b!r} ({db}) must have the same dtype")
        if c is not None and ctx.dtype(c) != da:
            ctx.fail("E_DTYPE", f"Gemm bias {c!r} dtype {ctx.dtype(c)} must match input dtype {da}")
        ash, bsh = ctx.shape(a), ctx.shape(b)
        if len(ash) != 2 or len(bsh) != 2:
            ctx.fail("E_SHAPE_INFER",
                     f"Gemm requires 2-D A and B (use MatMul for batched inputs), got shapes {list(ash)} and {list(bsh)}")
        alpha = ctx.float_attr("alpha", 1.0)
        beta = ctx.float_attr("beta", 1.0)
        trans_a = ctx.bool_attr_int("transA", 0)
        trans_b = ctx.bool_attr_int("transB", 0)
        m, k_a = (ash[1], ash[0]) if trans_a else (ash[0], ash[1])
        # transB=0: B is [K, N]; transB=1: B is [N, K]
        k_b, n = (bsh[1], bsh[0]) if trans_b else (bsh[0], bsh[1])
        if k_a != k_b:
            ctx.fail("E_SHAPE_INFER",
                     f"Gemm inner dimensions do not match: A {list(ash)} (transA={trans_a}) K={k_a} vs B {list(bsh)} (transB={trans_b}) K={k_b}")
        out_shape = (m, n)
        if c is not None:
            csh = ctx.shape(c)
            try:
                bc = _broadcast_shapes(csh, out_shape)
            except ValueError as exc:
                ctx.fail("E_SHAPE_INFER", f"Gemm bias C shape {list(csh)} is not broadcastable to output {list(out_shape)}: {exc}")
                raise
            if bc != out_shape:
                ctx.fail("E_SHAPE_INFER",
                         f"Gemm bias C shape {list(csh)} broadcasts to {list(bc)}, expected output shape {list(out_shape)}")
        attrs = {"alpha": alpha, "beta": beta, "transA": trans_a, "transB": trans_b}
        inputs = [a, b] + ([c] if c is not None else [])

        def fold(get: Callable[[str], np.ndarray]) -> List[Any]:
            aa = get(a)
            bb = get(b)
            calc = np.float64 if aa.dtype == np.float64 else np.float32
            x = aa.astype(calc)
            y = bb.astype(calc)
            if trans_a:
                x = x.T
            if trans_b:
                y = y.T
            with np.errstate(all="ignore"):
                out = float(alpha) * (x @ y)
                if c is not None:
                    out = out + float(beta) * get(c).astype(calc)
            return [out.astype(aa.dtype)]

        return _OpResult([(da, out_shape)], inputs, attrs, fold)

    # =======================================================================
    # Normalisation / attention-ish ops
    # =======================================================================
    def _op_BatchNormalization(self, ctx: _Ctx) -> _OpResult:
        ctx.check_attrs(("epsilon", "momentum", "training_mode", "spatial"))
        ctx.check_nouts({1})
        ctx.check_inputs(5, 5)
        x = ctx.iname(0, what="X")
        scale = ctx.iname(1, what="scale")
        b = ctx.iname(2, what="B")
        mean = ctx.iname(3, what="input_mean")
        var = ctx.iname(4, what="input_var")
        dx = ctx.dtype(x)
        self._require_dtype(ctx, dx, FLOAT_DTYPES, f"BatchNormalization input {x!r}")
        for nm, role in ((scale, "scale"), (b, "B"), (mean, "input_mean"), (var, "input_var")):
            if ctx.dtype(nm) != dx:
                ctx.fail("E_DTYPE",
                         f"BatchNormalization {role} {nm!r} dtype {ctx.dtype(nm)!r} must match input dtype {dx!r}")
        shape = ctx.shape(x)
        if len(shape) < 1:
            ctx.fail("E_SHAPE_INFER", "BatchNormalization input must have rank >= 1")
        c = shape[1] if len(shape) >= 2 else 1
        for nm, role in ((scale, "scale"), (b, "B"), (mean, "input_mean"), (var, "input_var")):
            if ctx.shape(nm) != (c,):
                ctx.fail("E_SHAPE_INFER",
                         f"BatchNormalization {role} {nm!r} shape {list(ctx.shape(nm))} must be [{c}]")
        if ctx.bool_attr_int("training_mode", 0) != 0:
            ctx.fail("E_ATTR_VALUE",
                     "BatchNormalization with training_mode=1 is not supported in v1 (inference only)")
        eps = ctx.float_attr("epsilon", 1e-5)
        if eps < 0:
            ctx.fail("E_ATTR_VALUE", f"BatchNormalization epsilon must be >= 0, got {eps}")
        attrs = {"epsilon": eps, "training_mode": 0}
        inputs = [x, scale, b, mean, var]

        def fold(get: Callable[[str], np.ndarray]) -> List[Any]:
            xa = get(x)
            calc = np.float64 if xa.dtype == np.float64 else np.float32
            xf = xa.astype(calc)
            sc = get(scale).astype(calc)
            bb = get(b).astype(calc)
            mu = get(mean).astype(calc)
            va = get(var).astype(calc)
            bshape = (1, -1) + (1,) * (xf.ndim - 2) if xf.ndim >= 2 else (1,)
            with np.errstate(all="ignore"):
                y = (xf - mu.reshape(bshape)) / np.sqrt(va.reshape(bshape) + calc(eps)) * sc.reshape(bshape) + bb.reshape(bshape)
            return [y.astype(xa.dtype)]

        return _OpResult([(dx, shape)], inputs, attrs, fold)

    def _op_InstanceNormalization(self, ctx: _Ctx) -> _OpResult:
        ctx.check_attrs(("epsilon",))
        ctx.check_nouts({1})
        ctx.check_inputs(3, 3)
        x = ctx.iname(0, what="input")
        scale = ctx.iname(1, what="scale")
        b = ctx.iname(2, what="B")
        dx = ctx.dtype(x)
        self._require_dtype(ctx, dx, FLOAT_DTYPES, f"InstanceNormalization input {x!r}")
        for nm, role in ((scale, "scale"), (b, "B")):
            if ctx.dtype(nm) != dx:
                ctx.fail("E_DTYPE",
                         f"InstanceNormalization {role} {nm!r} dtype {ctx.dtype(nm)!r} must match input dtype {dx!r}")
        shape = ctx.shape(x)
        if len(shape) < 3:
            ctx.fail("E_SHAPE_INFER",
                     f"InstanceNormalization input rank must be >= 3 (N, C, spatial...), got shape {list(shape)}")
        c = shape[1]
        for nm, role in ((scale, "scale"), (b, "B")):
            if ctx.shape(nm) != (c,):
                ctx.fail("E_SHAPE_INFER",
                         f"InstanceNormalization {role} {nm!r} shape {list(ctx.shape(nm))} must be [{c}]")
        eps = ctx.float_attr("epsilon", 1e-5)
        if eps < 0:
            ctx.fail("E_ATTR_VALUE", f"InstanceNormalization epsilon must be >= 0, got {eps}")
        attrs = {"epsilon": eps}
        inputs = [x, scale, b]

        def fold(get: Callable[[str], np.ndarray]) -> List[Any]:
            xa = get(x)
            calc = np.float64 if xa.dtype == np.float64 else np.float32
            xf = xa.astype(calc)
            sc = get(scale).astype(calc)
            bb = get(b).astype(calc)
            axes = tuple(range(2, xf.ndim))
            with np.errstate(all="ignore"):
                mu = xf.mean(axis=axes, keepdims=True)
                var = ((xf - mu) ** 2).mean(axis=axes, keepdims=True)
                y = (xf - mu) / np.sqrt(var + calc(eps))
                bshape = (1, -1) + (1,) * (xf.ndim - 2)
                y = y * sc.reshape(bshape) + bb.reshape(bshape)
            return [y.astype(xa.dtype)]

        return _OpResult([(dx, shape)], inputs, attrs, fold)

    def _op_LRN(self, ctx: _Ctx) -> _OpResult:
        ctx.check_attrs(("alpha", "beta", "bias", "size"))
        ctx.check_nouts({1})
        ctx.check_inputs(1, 1)
        x = ctx.iname(0, what="X")
        dx = ctx.dtype(x)
        self._require_dtype(ctx, dx, FLOAT_DTYPES, f"LRN input {x!r}")
        shape = ctx.shape(x)
        if len(shape) < 3:
            ctx.fail("E_SHAPE_INFER", f"LRN input rank must be >= 3 (N, C, spatial...), got shape {list(shape)}")
        size = ctx.int_attr("size", required=True)
        if size < 1 or size % 2 == 0:
            ctx.fail("E_ATTR_VALUE", f"LRN size must be a positive odd integer, got {size}")
        alpha = ctx.float_attr("alpha", 1e-4)
        beta = ctx.float_attr("beta", 0.75)
        bias = ctx.float_attr("bias", 1.0)
        attrs = {"size": int(size), "alpha": alpha, "beta": beta, "bias": bias}

        def fold(get: Callable[[str], np.ndarray]) -> List[Any]:
            xa = get(x)
            calc = np.float64 if xa.dtype == np.float64 else np.float32
            xf = xa.astype(calc)
            c = xf.shape[1]
            half = (size - 1) // 2
            sq = xf * xf
            # channel prefix sums: shape (N, C+1, ...)
            pref = np.concatenate([np.zeros_like(sq[:, :1]), np.cumsum(sq, axis=1)], axis=1)
            lo = np.maximum(np.arange(c) - half, 0)
            hi = np.minimum(np.arange(c) + half + 1, c)
            denom = bias + (alpha / size) * (pref[:, hi] - pref[:, lo])
            with np.errstate(all="ignore"):
                y = xf / np.power(denom, beta)
            return [y.astype(xa.dtype)]

        return _OpResult([(dx, shape)], [x], attrs, fold)

    def _op_LayerNormalization(self, ctx: _Ctx) -> _OpResult:
        ctx.check_attrs(("axis", "epsilon", "stash_type"))
        if len(ctx.outputs) != 1:
            ctx.fail("E_ATTR_VALUE",
                     f"LayerNormalization node {ctx.name!r} has {len(ctx.outputs)} outputs; "
                     "only the Y output is supported in v1 (Mean/InvStdDev outputs are not)",
                     hint="export LayerNormalization with a single output")
            raise XmnpuError("E_ATTR_VALUE", "too many outputs")
        ctx.check_inputs(2, 3)
        x = ctx.iname(0, what="X")
        scale = ctx.iname(1, what="Scale")
        bias = ctx.iname(2, required=False, what="B")
        dx = ctx.dtype(x)
        self._require_dtype(ctx, dx, ("f16", "f32"), f"LayerNormalization input {x!r}")
        if ctx.dtype(scale) != dx:
            ctx.fail("E_DTYPE",
                     f"LayerNormalization Scale {scale!r} dtype {ctx.dtype(scale)!r} must match input dtype {dx!r}")
            raise XmnpuError("E_DTYPE", "dtype mismatch")
        shape = ctx.shape(x)
        rank = len(shape)
        axis = self._norm_axis_ctx(ctx, ctx.int_attr("axis", -1), rank, "axis")
        stash = int(ctx.int_attr("stash_type", 1))
        if stash != 1:
            ctx.fail("E_ATTR_VALUE",
                     f"LayerNormalization stash_type={stash} is not supported in v1 (only 1)",
                     hint="use stash_type=1 (stage 1 computed in float32, then cast back to X dtype)")
            raise XmnpuError("E_ATTR_VALUE", "unsupported stash_type")
        eps = float(ctx.float_attr("epsilon", 1e-5))
        if not (eps > 0 and math.isfinite(eps)):
            ctx.fail("E_ATTR_VALUE", f"LayerNormalization epsilon must be finite and >0, got {eps}")
            raise XmnpuError("E_ATTR_VALUE", "invalid epsilon")
        s_sh = ctx.shape(scale)
        try:
            _broadcast_shapes(s_sh, shape)
        except ValueError as exc:
            ctx.fail("E_SHAPE_INFER",
                     f"LayerNormalization Scale shape {list(s_sh)} is not broadcastable to input shape {list(shape)}: {exc}")
            raise
        if bias is not None:
            if ctx.dtype(bias) != dx:
                ctx.fail("E_DTYPE",
                         f"LayerNormalization B {bias!r} dtype {ctx.dtype(bias)!r} must match input dtype {dx!r}")
                raise XmnpuError("E_DTYPE", "dtype mismatch")
            b_sh = ctx.shape(bias)
            try:
                _broadcast_shapes(b_sh, shape)
            except ValueError as exc:
                ctx.fail("E_SHAPE_INFER",
                         f"LayerNormalization B shape {list(b_sh)} is not broadcastable to input shape {list(shape)}: {exc}")
                raise

        input_names = [x, scale] + ([bias] if bias is not None else [])
        if all(nm in self.consts for nm in input_names) and self.fold_constants:
            ax = axis if axis >= 0 else axis + rank

            def fold(get: Callable[[str], np.ndarray]) -> List[Any]:
                xa = get(x)
                xf = xa.astype(np.float32)
                X_shape = xf.shape
                X_rank = len(X_shape)
                a = ax
                if a < 0:
                    a = a + X_rank
                row_number = 1
                col_number = 1
                for i in range(X_rank):
                    if i < a:
                        row_number *= X_shape[i]
                    else:
                        col_number *= X_shape[i]
                x_mat = np.reshape(xf, (row_number, col_number)).astype(np.float32)
                x_mean = (np.sum(x_mat, axis=1, keepdims=True).astype(np.float32) /
                          np.float32(col_number))
                x_diff = x_mat - x_mean
                x_squared_diff = x_diff * x_diff
                variance = (np.sum(x_squared_diff, axis=1, keepdims=True).astype(np.float32) /
                            np.float32(col_number))
                variance_eps = variance + np.float32(eps)
                std_dev = np.sqrt(variance_eps)
                inv_std_dev = np.reciprocal(std_dev)
                y_mat = x_diff * inv_std_dev
                Y = np.reshape(y_mat, X_shape).astype(xa.dtype)
                Y = Y * get(scale)
                if bias is not None:
                    Y = Y + get(bias)
                return [np.asarray(Y).astype(xa.dtype)]

            return _OpResult([(dx, shape)], input_names, {}, op="Identity", fold=fold)

        def uniq(base: str) -> str:
            nm = base
            k = 0
            while nm in self.env:
                k += 1
                nm = "%s_%d" % (base, k)
            return nm

        # Stage 1 constants are always float32 (stash_type == 1).
        eps_name = uniq("%s_ln_eps" % ctx.name)
        eps_raw = _array_to_raw(np.asarray(eps, dtype=np.float32), "f32")
        self._add_const_value(eps_name, "f32", (), eps_raw, source="LayerNormalization eps (f32)")

        one_name = uniq("%s_ln_one" % ctx.name)
        one_raw = _array_to_raw(np.asarray(1.0, dtype=np.float32), "f32")
        self._add_const_value(one_name, "f32", (), one_raw, source="LayerNormalization one (f32)")

        # ONNX LayerNormalization normalizes over every dimension from `axis`
        # through the last dimension (not only `axis` itself).  For a rank-3
        # NCL tensor this means axis=1 reduces the (C, L) pair together, so
        # the mean/variance keepdims shapes are (N, 1, 1), not (N, 1, L).
        ln_axes = list(range(axis, rank))
        mean_shape = tuple(1 if i >= axis else shape[i] for i in range(rank))

        # Cast X to float32 for stage 1 when needed.
        if dx == "f32":
            x32 = x
        else:
            x32 = uniq("%s_ln_x32" % ctx.name)
            self.graph.add_value(x32, "f32", shape, meta={"onnx_op": "LayerNormalization", "onnx_node": ctx.name})
            self.env[x32] = ("f32", shape)
            self.origin[x32] = "LayerNormalization X cast to f32"
            self.graph.add_node("Cast", [x], [x32], attrs={"to": "f32"}, name=x32, domain="ai.onnx")
            self._bump("nodes")

        mean_name = uniq("%s_ln_mean" % ctx.name)
        self.graph.add_value(mean_name, "f32", mean_shape, meta={"onnx_op": "LayerNormalization", "onnx_node": ctx.name})
        self.env[mean_name] = ("f32", mean_shape)
        self.origin[mean_name] = "LayerNormalization mean"
        self.graph.add_node("ReduceMean", [x32], [mean_name],
                            attrs={"axes": ln_axes, "keepdims": 1}, name=mean_name, domain="ai.onnx")
        self._bump("nodes")

        diff_name = uniq("%s_ln_diff" % ctx.name)
        self.graph.add_value(diff_name, "f32", shape, meta={"onnx_op": "LayerNormalization", "onnx_node": ctx.name})
        self.env[diff_name] = ("f32", shape)
        self.origin[diff_name] = "LayerNormalization diff"
        self.graph.add_node("Sub", [x32, mean_name], [diff_name], attrs={}, name=diff_name, domain="ai.onnx")
        self._bump("nodes")

        sq_name = uniq("%s_ln_sq" % ctx.name)
        self.graph.add_value(sq_name, "f32", shape, meta={"onnx_op": "LayerNormalization", "onnx_node": ctx.name})
        self.env[sq_name] = ("f32", shape)
        self.origin[sq_name] = "LayerNormalization sq"
        self.graph.add_node("Mul", [diff_name, diff_name], [sq_name], attrs={}, name=sq_name, domain="ai.onnx")
        self._bump("nodes")

        var_name = uniq("%s_ln_var" % ctx.name)
        self.graph.add_value(var_name, "f32", mean_shape, meta={"onnx_op": "LayerNormalization", "onnx_node": ctx.name})
        self.env[var_name] = ("f32", mean_shape)
        self.origin[var_name] = "LayerNormalization var"
        self.graph.add_node("ReduceMean", [sq_name], [var_name],
                            attrs={"axes": ln_axes, "keepdims": 1}, name=var_name, domain="ai.onnx")
        self._bump("nodes")

        var_eps_name = uniq("%s_ln_vareps" % ctx.name)
        self.graph.add_value(var_eps_name, "f32", mean_shape, meta={"onnx_op": "LayerNormalization", "onnx_node": ctx.name})
        self.env[var_eps_name] = ("f32", mean_shape)
        self.origin[var_eps_name] = "LayerNormalization var_eps"
        self.graph.add_node("Add", [var_name, eps_name], [var_eps_name], attrs={}, name=var_eps_name, domain="ai.onnx")
        self._bump("nodes")

        std_name = uniq("%s_ln_std" % ctx.name)
        self.graph.add_value(std_name, "f32", mean_shape, meta={"onnx_op": "LayerNormalization", "onnx_node": ctx.name})
        self.env[std_name] = ("f32", mean_shape)
        self.origin[std_name] = "LayerNormalization std"
        self.graph.add_node("Sqrt", [var_eps_name], [std_name], attrs={}, name=std_name, domain="ai.onnx")
        self._bump("nodes")

        inv_std_name = uniq("%s_ln_invstd" % ctx.name)
        self.graph.add_value(inv_std_name, "f32", mean_shape, meta={"onnx_op": "LayerNormalization", "onnx_node": ctx.name})
        self.env[inv_std_name] = ("f32", mean_shape)
        self.origin[inv_std_name] = "LayerNormalization inv_std"
        self.graph.add_node("Div", [one_name, std_name], [inv_std_name], attrs={}, name=inv_std_name, domain="ai.onnx")
        self._bump("nodes")

        norm32_name = uniq("%s_ln_norm32" % ctx.name)
        self.graph.add_value(norm32_name, "f32", shape, meta={"onnx_op": "LayerNormalization", "onnx_node": ctx.name})
        self.env[norm32_name] = ("f32", shape)
        self.origin[norm32_name] = "LayerNormalization norm (f32)"
        self.graph.add_node("Mul", [diff_name, inv_std_name], [norm32_name], attrs={}, name=norm32_name, domain="ai.onnx")
        self._bump("nodes")

        # Cast normalized result back to X dtype before affine transform.
        if dx == "f32":
            norm_name = norm32_name
        else:
            norm_name = uniq("%s_ln_norm" % ctx.name)
            self.graph.add_value(norm_name, dx, shape, meta={"onnx_op": "LayerNormalization", "onnx_node": ctx.name})
            self.env[norm_name] = (dx, shape)
            self.origin[norm_name] = "LayerNormalization norm cast to X dtype"
            self.graph.add_node("Cast", [norm32_name], [norm_name], attrs={"to": dx}, name=norm_name, domain="ai.onnx")
            self._bump("nodes")

        cur = norm_name
        scaled_name = uniq("%s_ln_scaled" % ctx.name)
        self.graph.add_value(scaled_name, dx, shape, meta={"onnx_op": "LayerNormalization", "onnx_node": ctx.name})
        self.env[scaled_name] = (dx, shape)
        self.origin[scaled_name] = "LayerNormalization scaled"
        self.graph.add_node("Mul", [cur, scale], [scaled_name], attrs={}, name=scaled_name, domain="ai.onnx")
        self._bump("nodes")
        cur = scaled_name
        if bias is not None:
            biased_name = uniq("%s_ln_biased" % ctx.name)
            self.graph.add_value(biased_name, dx, shape, meta={"onnx_op": "LayerNormalization", "onnx_node": ctx.name})
            self.env[biased_name] = (dx, shape)
            self.origin[biased_name] = "LayerNormalization biased"
            self.graph.add_node("Add", [cur, bias], [biased_name], attrs={}, name=biased_name, domain="ai.onnx")
            self._bump("nodes")
            cur = biased_name

        ax = int(axis) if axis >= 0 else int(axis) + rank

        def fold(get: Callable[[str], np.ndarray]) -> List[Any]:
            xa = get(x)
            xf = xa.astype(np.float32)
            X_shape = xf.shape
            X_rank = len(X_shape)
            a = ax
            if a < 0:
                a = a + X_rank
            row_number = 1
            col_number = 1
            for i in range(X_rank):
                if i < a:
                    row_number *= X_shape[i]
                else:
                    col_number *= X_shape[i]
            x_mat = np.reshape(xf, (row_number, col_number)).astype(np.float32)
            x_mean = (np.sum(x_mat, axis=1, keepdims=True).astype(np.float32) /
                      np.float32(col_number))
            x_diff = x_mat - x_mean
            x_squared_diff = x_diff * x_diff
            variance = (np.sum(x_squared_diff, axis=1, keepdims=True).astype(np.float32) /
                        np.float32(col_number))
            variance_eps = variance + np.float32(eps)
            std_dev = np.sqrt(variance_eps)
            inv_std_dev = np.reciprocal(std_dev)
            y_mat = x_diff * inv_std_dev
            Y = np.reshape(y_mat, X_shape).astype(xa.dtype)
            Y = Y * get(scale)
            if bias is not None:
                Y = Y + get(bias)
            return [np.asarray(Y).astype(xa.dtype)]

        return _OpResult([(dx, shape)], [cur], {}, op="Identity")

    def _op_Softmax(self, ctx: _Ctx) -> _OpResult:
        ctx.check_attrs(("axis",))
        ctx.check_nouts({1})
        ctx.check_inputs(1, 1)
        x = ctx.iname(0, what="input")
        dx = ctx.dtype(x)
        self._require_dtype(ctx, dx, FLOAT_DTYPES, f"Softmax input {x!r}")
        shape = ctx.shape(x)
        if len(shape) < 1:
            ctx.fail("E_SHAPE_INFER", "Softmax input must have rank >= 1 (got scalar)")
        axis = ctx.int_attr("axis", -1)
        ax = self._norm_axis_ctx(ctx, axis, len(shape), "Softmax")

        def fold(get: Callable[[str], np.ndarray]) -> List[Any]:
            a = get(x)
            calc = np.float64 if a.dtype == np.float64 else np.float32
            af = a.astype(calc)
            with np.errstate(all="ignore"):
                m = np.max(af, axis=ax, keepdims=True)
                e = np.exp(af - m)
                y = e / np.sum(e, axis=ax, keepdims=True)
            return [y.astype(a.dtype)]

        return _OpResult([(dx, shape)], [x], {"axis": int(ax)}, fold)

    # =======================================================================
    # Reduce ops
    # =======================================================================
    def _reduce_ctx(self, ctx: _Ctx, op: str) -> _OpResult:
        ctx.check_attrs(("axes", "keepdims", "noop_with_empty_axes"))
        ctx.check_nouts({1})
        ctx.check_inputs(1, 2)
        x = ctx.iname(0, what="data")
        dx = ctx.dtype(x)
        self._require_dtype(ctx, dx, FLOAT_DTYPES, f"{op} input {x!r}")
        shape = ctx.shape(x)
        rank = len(shape)
        keepdims = ctx.bool_attr_int("keepdims", 1)
        noop = ctx.bool_attr_int("noop_with_empty_axes", 0)
        axes_name = ctx.iname(1, required=False, what="axes")
        if axes_name is not None:
            if "axes" in ctx.attrs:
                ctx.fail("E_ATTR_VALUE", f"{op} mixes axes input and legacy axes attribute")
            axes = ctx.const_ints(axes_name, "axes", ndim=1)
            axes_given = True
        elif "axes" in ctx.attrs:
            axes = ctx.ints_attr("axes")
            axes_given = True
        else:
            axes = []
            axes_given = False
        if axes_given and len(axes) == 0:
            if noop == 1:
                # no-op reduction: identity
                inputs = [x] + ([axes_name] if axes_name is not None else [])
                out_shape = shape

                def fold_noop(get: Callable[[str], np.ndarray]) -> List[Any]:
                    return [get(x).copy()]

                return _OpResult([(dx, out_shape)], inputs,
                                 {"keepdims": keepdims, "noop_with_empty_axes": 1, "axes": []}, fold_noop)
            axes_given = False
        if axes_given:
            norm: List[int] = []
            for a in axes:
                if a < -rank or a >= rank:
                    ctx.fail("E_ATTR_VALUE", f"{op} axis {a} out of range for input rank {rank}")
                na = a + rank if a < 0 else a
                if na in norm:
                    ctx.fail("E_ATTR_VALUE", f"{op} axes {axes} contain duplicate axis {na}")
                norm.append(na)
            axes_sorted = sorted(norm)
        else:
            axes_sorted = list(range(rank))
        if keepdims:
            out_shape = tuple(1 if i in axes_sorted else shape[i] for i in range(rank))
        else:
            out_shape = tuple(shape[i] for i in range(rank) if i not in set(axes_sorted))
        attrs: Dict[str, Any] = {"keepdims": int(keepdims)}
        if axes_given:
            attrs["axes"] = [int(a) for a in axes_sorted]
        if noop:
            attrs["noop_with_empty_axes"] = 1
        inputs = [x] + ([axes_name] if axes_name is not None else [])

        def fold(get: Callable[[str], np.ndarray]) -> List[Any]:
            a = get(x)
            tup = tuple(axes_sorted)
            with np.errstate(all="ignore"):
                if op == "ReduceSum":
                    r = np.sum(a, axis=tup, keepdims=bool(keepdims))
                elif op == "ReduceMean":
                    r = np.mean(a, axis=tup, keepdims=bool(keepdims))
                elif op == "ReduceMax":
                    r = np.max(a, axis=tup, keepdims=bool(keepdims))
                elif op == "ReduceMin":
                    r = np.min(a, axis=tup, keepdims=bool(keepdims))
                else:
                    r = np.prod(a, axis=tup, keepdims=bool(keepdims))
            return [r]

        return _OpResult([(dx, out_shape)], inputs, attrs, fold)

    def _argreduce_ctx(self, ctx: _Ctx, op: str) -> _OpResult:
        # ONNX ArgMax/ArgMin (opset 13): single input tensor; attrs axis(default 0),
        # keepdims(default 1), select_last_index(default 0). Output is int64.
        ctx.check_attrs(("axis", "keepdims", "select_last_index"))
        ctx.check_nouts({1})
        ctx.check_inputs(1, 1)
        x = ctx.iname(0, what="data")
        dx = ctx.dtype(x)
        # Accept numeric/bool dtypes supported by IR; ReferenceEvaluator is broader, but
        # we keep to IR-supported dtypes and report clearly otherwise.
        if dx not in DTYPES:
            ctx.fail("E_DTYPE", f"{op} input {x!r} has unsupported dtype {dx!r}")
        # Conservative: disallow fp8/bf16-like unsupported cases are already outside DTYPES;
        # allow numeric+bool as ONNX permits and IR represents.
        shape = ctx.shape(x)
        rank = len(shape)
        if rank < 1:
            ctx.fail("E_SHAPE_INFER", f"{op} input must have rank >= 1 (got scalar)")
        axis = ctx.int_attr("axis", 0)
        keepdims = ctx.int_attr("keepdims", 1)
        select_last_index = ctx.int_attr("select_last_index", 0)
        if keepdims not in (0, 1):
            ctx.fail("E_ATTR_VALUE", f"{op} keepdims must be 0 or 1, got {keepdims}")
        if select_last_index not in (0, 1):
            ctx.fail("E_ATTR_VALUE", f"{op} select_last_index must be 0 or 1, got {select_last_index}")
        if axis < -rank or axis >= rank:
            ctx.fail("E_ATTR_VALUE", f"{op} axis {axis} out of range for input rank {rank}")
        ax = axis + rank if axis < 0 else axis
        if keepdims:
            out_shape = tuple(1 if i == ax else shape[i] for i in range(rank))
        else:
            out_shape = tuple(shape[i] for i in range(rank) if i != ax)
        attrs = {"axis": int(axis), "keepdims": int(keepdims), "select_last_index": int(select_last_index)}

        def fold(get: Callable[[str], np.ndarray]) -> List[Any]:
            a = get(x)
            if select_last_index == 1:
                flipped = np.flip(a, axis=ax)
                idx = np.argmin(flipped, axis=ax) if op == "ArgMin" else np.argmax(flipped, axis=ax)
                idx = (a.shape[ax] - 1) - idx
            else:
                idx = np.argmin(a, axis=ax) if op == "ArgMin" else np.argmax(a, axis=ax)
            if keepdims:
                idx = np.expand_dims(idx, axis=ax)
            return [idx.astype(np.int64)]

        return _OpResult([("i64", out_shape)], [x], attrs, fold)

    def _op_ArgMax(self, ctx: _Ctx) -> _OpResult:
        return self._argreduce_ctx(ctx, "ArgMax")

    def _op_ArgMin(self, ctx: _Ctx) -> _OpResult:
        return self._argreduce_ctx(ctx, "ArgMin")

    def _op_ReduceSum(self, ctx: _Ctx) -> _OpResult:
        return self._reduce_ctx(ctx, "ReduceSum")

    def _op_ReduceMean(self, ctx: _Ctx) -> _OpResult:
        return self._reduce_ctx(ctx, "ReduceMean")

    def _op_ReduceMax(self, ctx: _Ctx) -> _OpResult:
        return self._reduce_ctx(ctx, "ReduceMax")

    def _op_ReduceMin(self, ctx: _Ctx) -> _OpResult:
        return self._reduce_ctx(ctx, "ReduceMin")

    def _op_ReduceProd(self, ctx: _Ctx) -> _OpResult:
        return self._reduce_ctx(ctx, "ReduceProd")

    # =======================================================================
    # Pooling ops
    # =======================================================================
    def _pool_ctx(self, ctx: _Ctx, op: str) -> _OpResult:
        if op in ("GlobalAveragePool", "GlobalMaxPool"):
            ctx.check_attrs(())
            ctx.check_nouts({1})
            ctx.check_inputs(1, 1)
            x = ctx.iname(0, what="X")
            dx = ctx.dtype(x)
            self._require_dtype(ctx, dx, FLOAT_DTYPES, f"{op} input {x!r}")
            shape = ctx.shape(x)
            if len(shape) < 3 or len(shape) > 5:
                ctx.fail("E_UNSUPPORTED_OP",
                         f"{op} supports input rank 3..5, got rank {len(shape)} (shape {list(shape)})")
            out_shape = (shape[0], shape[1]) + (1,) * (len(shape) - 2)
            axes = tuple(range(2, len(shape)))

            def fold(get: Callable[[str], np.ndarray]) -> List[Any]:
                a = get(x)
                if op == "GlobalAveragePool":
                    calc = np.float64 if a.dtype == np.float64 else np.float32
                    with np.errstate(all="ignore"):
                        r = a.astype(calc).mean(axis=axes, keepdims=True).astype(a.dtype)
                else:
                    r = np.max(a, axis=axes, keepdims=True)
                return [r]

            return _OpResult([(dx, out_shape)], [x], {}, fold)

        if op == "MaxPool":
            ctx.check_attrs(("auto_pad", "ceil_mode", "dilations", "kernel_shape", "pads",
                             "storage_order", "strides"))
            ctx.check_inputs(1, 1)
            if len(ctx.outputs) != 1:
                ctx.fail("E_ATTR_VALUE",
                         f"MaxPool node {ctx.name!r} has {len(ctx.outputs)} outputs; only the Y output is supported in v1 (Indices output is not)",
                         hint="export MaxPool without the second Indices output")
            if ctx.bool_attr_int("storage_order", 0) != 0:
                ctx.fail("E_ATTR_VALUE", "MaxPool storage_order=1 (column-major) is not supported in v1")
        elif op == "AveragePool":
            ctx.check_attrs(("auto_pad", "ceil_mode", "count_include_pad", "kernel_shape", "pads", "strides"))
            ctx.check_nouts({1})
            ctx.check_inputs(1, 1)
        else:  # pragma: no cover
            ctx.fail("E_UNSUPPORTED_OP", f"internal: unknown pool op {op!r}")
        x = ctx.iname(0, what="X")
        dx = ctx.dtype(x)
        allowed = set(FLOAT_DTYPES) | ({"i8", "u8"} if op == "MaxPool" else set())
        self._require_dtype(ctx, dx, allowed, f"{op} input {x!r}")
        shape = ctx.shape(x)
        rank = len(shape)
        if rank < 3 or rank > 5:
            ctx.fail("E_UNSUPPORTED_OP",
                     f"{op} supports only 1-D/2-D/3-D pooling (input rank 3..5), got rank {rank}",
                     hint="reshape inputs before pooling")
        spatial = rank - 2
        kernel = ctx.ints_attr("kernel_shape", required=True)
        if len(kernel) != spatial:
            ctx.fail("E_ATTR_VALUE",
                     f"{op} kernel_shape {kernel} length {len(kernel)} != spatial rank {spatial}")
        if any(k < 1 for k in kernel):
            ctx.fail("E_ATTR_VALUE", f"{op} kernel_shape entries must be >= 1, got {kernel}")
        strides = ctx.ints_attr("strides", [1] * spatial)
        if len(strides) != spatial:
            ctx.fail("E_ATTR_VALUE", f"{op} strides {strides} length != spatial rank {spatial}")
        if any(s < 1 for s in strides):
            ctx.fail("E_ATTR_VALUE", f"{op} strides must be >= 1, got {strides}")
        if op == "MaxPool":
            dilations = ctx.ints_attr("dilations", [1] * spatial)
            if len(dilations) != spatial or any(d < 1 for d in dilations):
                ctx.fail("E_ATTR_VALUE", f"MaxPool dilations {dilations} must have {spatial} entries >= 1")
        else:
            dilations = [1] * spatial
        ceil_mode = ctx.bool_attr_int("ceil_mode", 0)
        count_include_pad = ctx.bool_attr_int("count_include_pad", 0) if op == "AveragePool" else 0
        auto_pad = ctx.str_attr("auto_pad", "NOTSET")
        if auto_pad == "":
            auto_pad = "NOTSET"
        if auto_pad not in ("NOTSET", "SAME_UPPER", "SAME_LOWER", "VALID"):
            ctx.fail("E_ATTR_VALUE", f"{op} auto_pad {auto_pad!r} is not supported")
        eff_k = [(kernel[i] - 1) * dilations[i] + 1 for i in range(spatial)]
        if auto_pad in ("NOTSET", "VALID"):
            if auto_pad == "NOTSET" and "pads" in ctx.attrs:
                pads = ctx.ints_attr("pads")
                if len(pads) != 2 * spatial:
                    ctx.fail("E_ATTR_VALUE", f"{op} pads {pads} length != 2*spatial = {2 * spatial}")
                if any(p < 0 for p in pads):
                    ctx.fail("E_ATTR_VALUE", f"{op} pads must be non-negative, got {pads}")
            else:
                pads = [0] * (2 * spatial)
            out_spatial: List[int] = []
            for i in range(spatial):
                dim = shape[2 + i]
                num = dim + pads[i] + pads[i + spatial] - eff_k[i]
                if num < 0:
                    ctx.fail("E_SHAPE_INFER",
                             f"{op} output spatial dim {i} is negative (input {dim}, kernel {kernel[i]}, dilation {dilations[i]}, pads {pads[i]}+{pads[i + spatial]})")
                if ceil_mode:
                    o = -(-num // strides[i]) + 1
                    # ONNX: last pooling window must start inside the image (or padding)
                    if (o - 1) * strides[i] >= dim + pads[i]:
                        o -= 1
                else:
                    o = num // strides[i] + 1
                if o < 1:
                    ctx.fail("E_SHAPE_INFER",
                             f"{op} output spatial dim {i} is {o}: input {dim}, kernel {kernel[i]}, stride {strides[i]}, pads ({pads[i]},{pads[i + spatial]})")
                out_spatial.append(o)
        else:
            pads = [0] * (2 * spatial)
            out_spatial = []
            for i in range(spatial):
                dim = shape[2 + i]
                o = (dim + strides[i] - 1) // strides[i]
                total = max((o - 1) * strides[i] + eff_k[i] - dim, 0)
                begin = total // 2 if auto_pad == "SAME_UPPER" else total - total // 2
                pads[i] = begin
                pads[i + spatial] = total - begin
                if o < 1:
                    ctx.fail("E_SHAPE_INFER", f"{op} output spatial dim {i} is {o} (< 1)")
                out_spatial.append(o)
        out_shape = (shape[0], shape[1]) + tuple(out_spatial)
        attrs: Dict[str, Any] = {
            "auto_pad": "NOTSET",
            "pads": [int(p) for p in pads],
            "strides": [int(s) for s in strides],
            "kernel_shape": [int(k) for k in kernel],
            "ceil_mode": int(ceil_mode),
        }
        if op == "MaxPool":
            attrs["dilations"] = [int(d) for d in dilations]
        else:
            attrs["count_include_pad"] = int(count_include_pad)

        def fold(get: Callable[[str], np.ndarray]) -> List[Any]:
            a = get(x)
            return [_fold_pool(a, kernel, strides, pads, dilations, op, ceil_mode, count_include_pad,
                              tuple(out_spatial))]

        return _OpResult([(dx, out_shape)], [x], attrs, fold)

    def _op_MaxPool(self, ctx: _Ctx) -> _OpResult:
        return self._pool_ctx(ctx, "MaxPool")

    def _op_AveragePool(self, ctx: _Ctx) -> _OpResult:
        return self._pool_ctx(ctx, "AveragePool")

    def _op_GlobalAveragePool(self, ctx: _Ctx) -> _OpResult:
        return self._pool_ctx(ctx, "GlobalAveragePool")

    def _op_GlobalMaxPool(self, ctx: _Ctx) -> _OpResult:
        return self._pool_ctx(ctx, "GlobalMaxPool")

    # =======================================================================
    # DepthToSpace / SpaceToDepth
    # =======================================================================
    def _op_DepthToSpace(self, ctx: _Ctx) -> _OpResult:
        ctx.check_attrs(("blocksize", "mode"))
        ctx.check_nouts({1})
        ctx.check_inputs(1, 1)
        x = ctx.iname(0, what="input")
        dx = ctx.dtype(x)
        if dx not in DTYPES:
            ctx.fail("E_DTYPE", f"DepthToSpace input {x!r} has unsupported dtype {dx!r}")
        bs = ctx.int_attr("blocksize", required=True)
        if bs < 1:
            ctx.fail("E_ATTR_VALUE", f"DepthToSpace blocksize must be >= 1, got {bs}")
        mode = ctx.str_attr("mode", "DCR")
        if mode not in ("DCR", "CRD"):
            ctx.fail("E_ATTR_VALUE", f"DepthToSpace mode must be DCR or CRD, got {mode!r}")
        shape = ctx.shape(x)
        if len(shape) != 4:
            ctx.fail("E_UNSUPPORTED_OP",
                     f"DepthToSpace in v1 supports 4-D NCHW inputs only, got rank {len(shape)} (shape {list(shape)})")
        n, c, h, w = shape
        if c % (bs * bs) != 0:
            ctx.fail("E_SHAPE_INFER",
                     f"DepthToSpace input channels {c} must be divisible by blocksize^2 = {bs * bs}")
        out_shape = (n, c // (bs * bs), h * bs, w * bs)
        attrs = {"blocksize": int(bs), "mode": mode}

        def fold(get: Callable[[str], np.ndarray]) -> List[Any]:
            a = get(x)
            if mode == "DCR":
                r = a.reshape(n, bs, bs, c // (bs * bs), h, w).transpose(0, 3, 4, 1, 5, 2)
            else:
                r = a.reshape(n, c // (bs * bs), bs, bs, h, w).transpose(0, 1, 4, 2, 5, 3)
            return [np.ascontiguousarray(r.reshape(out_shape))]

        return _OpResult([(dx, out_shape)], [x], attrs, fold)

    def _op_SpaceToDepth(self, ctx: _Ctx) -> _OpResult:
        ctx.check_attrs(("blocksize",))
        ctx.check_nouts({1})
        ctx.check_inputs(1, 1)
        x = ctx.iname(0, what="input")
        dx = ctx.dtype(x)
        if dx not in DTYPES:
            ctx.fail("E_DTYPE", f"SpaceToDepth input {x!r} has unsupported dtype {dx!r}")
        bs = ctx.int_attr("blocksize", required=True)
        if bs < 1:
            ctx.fail("E_ATTR_VALUE", f"SpaceToDepth blocksize must be >= 1, got {bs}")
        shape = ctx.shape(x)
        if len(shape) != 4:
            ctx.fail("E_UNSUPPORTED_OP",
                     f"SpaceToDepth in v1 supports 4-D NCHW inputs only, got rank {len(shape)} (shape {list(shape)})")
        n, c, h, w = shape
        if h % bs != 0 or w % bs != 0:
            ctx.fail("E_SHAPE_INFER",
                     f"SpaceToDepth spatial dims ({h}, {w}) must be divisible by blocksize {bs}")
        out_shape = (n, c * bs * bs, h // bs, w // bs)
        attrs = {"blocksize": int(bs)}

        def fold(get: Callable[[str], np.ndarray]) -> List[Any]:
            a = get(x)
            r = a.reshape(n, c, h // bs, bs, w // bs, bs).transpose(0, 3, 5, 1, 2, 4)
            return [np.ascontiguousarray(r.reshape(out_shape))]

        return _OpResult([(dx, out_shape)], [x], attrs, fold)

    # =======================================================================
    # Resize (Upsample is not defined at opset 13-17)
    # =======================================================================
    def _op_Resize(self, ctx: _Ctx) -> _OpResult:
        ctx.check_attrs(("antialias", "axes", "coordinate_transformation_mode", "cubic_coeff_a",
                         "exclude_outside", "extrapolation_value", "keep_aspect_ratio_policy",
                         "mode", "nearest_mode"))
        if any(k in ctx.attrs for k in ("axes", "antialias", "keep_aspect_ratio_policy")):
            ctx.fail("E_UNSUPPORTED_OPSET",
                     "Resize attributes axes/antialias/keep_aspect_ratio_policy require opset >= 18, but importer supports opset 13-17",
                     hint="export the model with opset 17 or lower")
        ctx.check_nouts({1})
        ctx.check_inputs(1, 4)
        x = ctx.iname(0, what="X")
        dx = ctx.dtype(x)
        self._require_dtype(ctx, dx, ARITH_DTYPES, f"Resize input {x!r}")
        shape = ctx.shape(x)
        rank = len(shape)
        if rank < 1:
            ctx.fail("E_SHAPE_INFER", "Resize input must have rank >= 1 (got scalar)")
        mode = ctx.str_attr("mode", "nearest")
        if mode not in ("nearest", "linear", "cubic"):
            ctx.fail("E_ATTR_VALUE", f"Resize mode {mode!r} is not supported (nearest/linear/cubic)")
        ctm = ctx.str_attr("coordinate_transformation_mode", "half_pixel")
        ctms = ("half_pixel", "pytorch_half_pixel", "align_corners", "asymmetric",
                "tf_half_pixel_for_nn", "tf_crop_and_resize")
        if ctm not in ctms:
            ctx.fail("E_ATTR_VALUE",
                     f"Resize coordinate_transformation_mode {ctm!r} is not supported ({'/'.join(ctms)})")
        if ctm == "tf_crop_and_resize":
            ctx.fail("E_ATTR_VALUE",
                     "Resize coordinate_transformation_mode='tf_crop_and_resize' is not supported in v1",
                     hint="use half_pixel / asymmetric / align_corners instead")
        nearest_mode = ctx.str_attr("nearest_mode", "round_prefer_floor")
        nms = ("round_prefer_floor", "round_prefer_ceil", "floor", "ceil")
        if nearest_mode not in nms:
            ctx.fail("E_ATTR_VALUE", f"Resize nearest_mode {nearest_mode!r} is not supported ({'/'.join(nms)})")
        cubic_coeff_a = ctx.float_attr("cubic_coeff_a", -0.75)
        exclude_outside = ctx.bool_attr_int("exclude_outside", 0)
        extrapolation_value = ctx.float_attr("extrapolation_value", 0.0, allow_nonfinite=True)
        roi_name = ctx.iname(1, required=False, what="roi")
        scales_name = ctx.iname(2, required=False, what="scales")
        sizes_name = ctx.iname(3, required=False, what="sizes")
        if scales_name is not None and sizes_name is not None:
            ctx.fail("E_ATTR_VALUE",
                     "Resize specifies both scales and sizes inputs; exactly one is allowed",
                     hint="ONNX Resize takes either scales or sizes")
        if scales_name is None and sizes_name is None:
            ctx.fail("E_ATTR_VALUE",
                     "Resize requires either scales or sizes input (one of inputs 3/4 must be non-empty)")
        attrs: Dict[str, Any] = {
            "mode": mode,
            "coordinate_transformation_mode": ctm,
            "nearest_mode": nearest_mode,
            "cubic_coeff_a": cubic_coeff_a,
            "exclude_outside": int(exclude_outside),
            "extrapolation_value": extrapolation_value,
        }
        if roi_name is not None:
            # roi only affects tf_crop_and_resize (rejected above); validate const shape if static
            rdt = ctx.dtype(roi_name)
            if rdt not in FLOAT_DTYPES:
                ctx.fail("E_DTYPE", f"Resize roi {roi_name!r} must be a float tensor, got {rdt!r}")
            rsh = ctx.shape(roi_name)
            if rsh not in ((0,), (2 * rank,)):
                ctx.fail("E_SHAPE_INFER",
                         f"Resize roi {roi_name!r} shape {list(rsh)} must be [2*rank] = [{2 * rank}]")
        if scales_name is not None:
            scales = ctx.const_floats(scales_name, "scales", ndim=1)
            if len(scales) != rank:
                ctx.fail("E_SHAPE_INFER",
                         f"Resize scales length {len(scales)} must equal input rank {rank}",
                         hint="Resize scales is 1-D with one scale per input axis")
            if any((not math.isfinite(s)) or s <= 0 for s in scales):
                ctx.fail("E_ATTR_VALUE", f"Resize scales must be finite and > 0, got {scales}")
            out_shape = tuple(int(math.floor(shape[i] * scales[i])) for i in range(rank))
            for i, o in enumerate(out_shape):
                if o < 1:
                    ctx.fail("E_SHAPE_INFER",
                             f"Resize output dim {i} computed as floor({shape[i]} * {scales[i]}) = {o} (< 1)")
            attrs["scales"] = [float(s) for s in scales]
            inputs = [x] + ([roi_name] if roi_name is not None else []) + [scales_name]
        else:
            sizes = ctx.const_ints(sizes_name, "sizes", ndim=1)
            if len(sizes) != rank:
                ctx.fail("E_SHAPE_INFER",
                         f"Resize sizes length {len(sizes)} must equal input rank {rank}",
                         hint="Resize sizes is 1-D with one output dim per input axis")
            if any(s < 1 for s in sizes):
                ctx.fail("E_ATTR_VALUE", f"Resize sizes must be >= 1, got {sizes}")
            out_shape = tuple(int(s) for s in sizes)
            attrs["sizes"] = [int(s) for s in sizes]
            # keep canonical 4-input ONNX column positions via flags (missing roi/scales encoded via attrs)
            attrs["has_roi"] = bool(roi_name is not None)
            attrs["has_scales"] = False
            inputs = [x] + ([roi_name] if roi_name is not None else []) + [sizes_name]
        if numel_of(out_shape) > self.max_numel:
            ctx.fail("E_LIMIT", f"Resize output numel {numel_of(out_shape)} exceeds max_numel {self.max_numel}")
        # Not constant-folded: interpolation numerics are left to the lowering/runtime
        # (folding only applies if a handler opts in).
        return _OpResult([(dx, out_shape)], inputs, attrs, None)


# ===========================================================================
# Pure-numpy geometry/fold helpers (referenced by handlers at call time)
# ===========================================================================
def _slice_bounds(start: int, end: int, step: int, dim: int) -> Tuple[int, int, int]:
    """ONNX Slice index normalisation; returns (norm_start, norm_end, length)."""
    if dim == 0:
        return 0, 0, 0
    if step > 0:
        s = start + dim if start < 0 else start
        e = end + dim if end < 0 else end
        s = min(max(s, 0), dim)
        e = min(max(e, 0), dim)
        length = (e - s + step - 1) // step if e > s else 0
        return s, e, length
    s = start + dim if start < 0 else start
    e = end + dim if end < 0 else end
    s = min(max(s, 0), dim - 1)
    e = min(max(e, -1), dim - 1)
    length = (s - e + (-step) - 1) // (-step) if e < s else 0
    return s, e, length


def _calc_dtype(a: np.ndarray) -> Any:
    return np.float64 if a.dtype == np.float64 else np.float32


def _fold_conv(a: np.ndarray, w: np.ndarray, b: Optional[np.ndarray], strides: List[int],
               pads: List[int], dilations: List[int], group: int) -> np.ndarray:
    orig = a.dtype
    calc = _calc_dtype(a)
    af = a.astype(calc)
    wf = w.astype(calc)
    n, c = af.shape[:2]
    o = wf.shape[0]
    spatial = len(strides)
    widths = [(0, 0), (0, 0)] + [(pads[i], pads[i + spatial]) for i in range(spatial)]
    ap = np.pad(af, widths)
    eff_k = [(wf.shape[2 + i] - 1) * dilations[i] + 1 for i in range(spatial)]
    out_sp = [(af.shape[2 + i] + pads[i] + pads[i + spatial] - eff_k[i]) // strides[i] + 1
              for i in range(spatial)]
    out = np.zeros((n, o) + tuple(out_sp), dtype=calc)
    cg = c // group
    og = o // group
    for kpos in np.ndindex(*wf.shape[2:]):
        sl = tuple(slice(kpos[i] * dilations[i], kpos[i] * dilations[i] + (out_sp[i] - 1) * strides[i] + 1,
                         strides[i]) for i in range(spatial))
        src = ap[(slice(None), slice(None)) + sl]
        for g in range(group):
            src_g = src[:, g * cg:(g + 1) * cg]
            wg = wf[g * og:(g + 1) * og, :, *kpos]
            contrib = np.tensordot(src_g, wg, axes=([1], [1]))  # (N, *out_sp, og)
            contrib = np.moveaxis(contrib, -1, 1)
            out[:, g * og:(g + 1) * og] += contrib
    if b is not None:
        out += b.astype(calc).reshape((1, o) + (1,) * spatial)
    return out.astype(orig)


def _fold_conv_transpose(a: np.ndarray, w: np.ndarray, b: Optional[np.ndarray], strides: List[int],
                         pads: List[int], dilations: List[int], out_pad: List[int], group: int,
                         out_spatial: Tuple[int, ...]) -> np.ndarray:
    orig = a.dtype
    calc = _calc_dtype(a)
    af = a.astype(calc)
    wf = w.astype(calc)
    n, c = af.shape[:2]
    spatial = len(strides)
    out_c = wf.shape[1] * group
    cg = c // group
    og = wf.shape[1]
    full = [out_spatial[i] + pads[i] + pads[i + spatial] for i in range(spatial)]
    outp = np.zeros((n, out_c) + tuple(full), dtype=calc)
    for kpos in np.ndindex(*wf.shape[2:]):
        sl = tuple(slice(kpos[i] * dilations[i],
                         kpos[i] * dilations[i] + (af.shape[2 + i] - 1) * strides[i] + 1,
                         strides[i]) for i in range(spatial))
        for g in range(group):
            src_g = af[:, g * cg:(g + 1) * cg]
            wg = wf[g * cg:(g + 1) * cg, :, *kpos]  # (cg, og)
            contrib = np.tensordot(src_g, wg, axes=([1], [1]))  # (N, *in_sp, og)
            contrib = np.moveaxis(contrib, -1, 1)
            outp[(slice(None), slice(g * og, (g + 1) * og)) + sl] += contrib
    crop = (slice(None), slice(None)) + tuple(
        slice(pads[i], pads[i] + out_spatial[i]) for i in range(spatial))
    out = outp[crop]
    if b is not None:
        out = out + b.astype(calc).reshape((1, out_c) + (1,) * spatial)
    return np.ascontiguousarray(out.astype(orig))


def _fold_pool(a: np.ndarray, kernel: List[int], strides: List[int], pads: List[int],
               dilations: List[int], op: str, ceil_mode: int, count_include_pad: int,
               out_spatial: Tuple[int, ...]) -> np.ndarray:
    orig = a.dtype
    calc = _calc_dtype(a)
    af = a.astype(calc)
    n, c = af.shape[:2]
    spatial = len(kernel)
    grids = np.ix_(*[np.arange(d) for d in out_spatial])
    if op == "MaxPool":
        acc = np.full((n, c) + out_spatial, -np.inf, dtype=calc)
    else:
        acc = np.zeros((n, c) + out_spatial, dtype=calc)
        cnt = np.zeros(out_spatial, dtype=calc)
    for kpos in np.ndindex(*kernel):
        coords = []
        valid = np.ones(out_spatial, dtype=bool)
        in_pad_region = np.ones(out_spatial, dtype=bool)
        for i in range(spatial):
            bshape = [1] * spatial
            bshape[i] = out_spatial[i]
            idx = np.arange(out_spatial[i]) * strides[i] + kpos[i] * dilations[i] - pads[i]
            idxb = idx.reshape(bshape)
            valid &= (idxb >= 0) & (idxb < af.shape[2 + i])
            if op == "AveragePool" and count_include_pad:
                in_pad_region &= (idxb >= -pads[i]) & (idxb < af.shape[2 + i] + pads[i + spatial])
            clipped = np.clip(idx, 0, af.shape[2 + i] - 1)
            coords.append(clipped[grids[i]])
        vals = af[(slice(None), slice(None)) + tuple(coords)]
        if op == "MaxPool":
            v = np.where(valid, vals, -np.inf)
            np.maximum(acc, v, out=acc)
        else:
            acc += np.where(valid, vals, 0)
            if count_include_pad:
                cnt += np.where(in_pad_region, 1, 0)
            else:
                cnt += valid.astype(calc)
    if op == "AveragePool":
        with np.errstate(all="ignore"):
            acc = np.where(cnt > 0, acc / np.where(cnt > 0, cnt, 1), 0)
    return acc.astype(orig)


# ===========================================================================
# Importer driver
# ===========================================================================
_UNSUPPORTED_HINTS: Dict[str, str] = {
    "If": "control-flow ops (If/Loop/Scan) are outside v1 scope; export a straight-line static graph",
    "Loop": "control-flow ops (If/Loop/Scan) are outside v1 scope; unroll the loop at export time",
    "Scan": "control-flow ops (If/Loop/Scan) are outside v1 scope; unroll the scan at export time",
    "NonMaxSuppression": "NonMaxSuppression is outside v1 scope (no control flow / dynamic output shapes)",
    "Einsum": "Einsum is outside v1 scope; decompose it into MatMul/Transpose/ReduceSum before export",
    "ConvInteger": "ConvInteger is outside the current v1 op subset (use QLinearConv)",
    "MatMulInteger": "MatMulInteger is outside the current v1 op subset",
    "DynamicQuantizeLinear": "DynamicQuantizeLinear produces dynamic scales; quantize statically at export time",
    "DeformConv": "DeformConv is outside v1 scope",
    "GridSample": "GridSample is outside the current v1 op subset",
    "Attention": "Attention (opset 23) is outside the opset 13-17 subset; decompose into MatMul/Softmax",
    "GroupNormalization": "GroupNormalization is outside the current v1 op subset (opset 18+)",
    "NonZero": "NonZero produces dynamic output shapes and is outside v1 scope",
    "Compress": "Compress produces dynamic output shapes and is outside v1 scope",
    "Gelu": "Gelu (opset 20 com.microsoft) is outside the opset 13-17 subset; decompose into Erf/Tanh-free form or use an approximation supported by the lowering",
    "Swish": "Swish is not a standard ONNX op; use Sigmoid + Mul or HardSwish",
}


class OnnxImporter(_HandlersMixin):
    """Stateful ONNX (opset 13-17) -> xmnpu IR v2 importer.

    Parameters
    ----------
    shape : dict | str | None
        Static-shape bindings for dynamic dims, {input_name: dims} where dims is
        a sequence or "1x3x224x224"; "?" / -1 / None leaves a dim unbound (then
        it must come from a declared static dim or default binding).
    default_batch : int | None
        Convenience binding for symbolic dims named "batch".
    default_dims : dict | str | None
        {symbol_name: int} applied to *any* unbound symbolic dim with that
        dim_param, across all inputs.
    fold_constants : bool
        Enable best-effort constant folding (default True). Shape and
        ConstantOfShape are structural and always evaluated (given constant
        inputs) so static shape computations work with folding disabled.
    max_rank, max_numel : int
        Hard limits enforced on every IR value (defaults MAX_RANK/MAX_NUMEL).
    fold_max_elems : int
        Do not fold a node when the sum of its output element counts exceeds
        this budget (the node stays in the graph unfolded).
    verify : bool
        Run Graph.verify() at the end (raises E_GRAPH on invalid IR).
    seed : int
        Reserved for deterministic behaviour; recorded in metadata.
    """

    def __init__(self, *, shape: Any = None, default_batch: Optional[int] = None,
                 default_dims: Any = None, fold_constants: bool = True,
                 max_rank: int = MAX_RANK, max_numel: int = MAX_NUMEL,
                 fold_max_elems: int = DEFAULT_FOLD_MAX_ELEMS, verify: bool = True,
                 seed: int = 0):
        self.shape_spec: Dict[str, Tuple[Optional[int], ...]] = parse_shape_spec(shape)
        self.default_dims: Dict[str, int] = parse_default_dims(default_dims)
        if default_batch is not None:
            if isinstance(default_batch, bool) or not isinstance(default_batch, (int, np.integer)):
                raise XmnpuError("E_SHAPE_INFER", f"default_batch must be an integer, got {default_batch!r}")
            vb = int(default_batch)
            if vb < 0:
                raise XmnpuError("E_SHAPE_INFER", f"default_batch must be >= 0, got {vb}")
            self.default_dims.setdefault("batch", vb)
        self.fold_constants = bool(fold_constants)
        self.max_rank = int(max_rank)
        self.max_numel = int(max_numel)
        if self.max_rank < 1 or self.max_numel < 1:
            raise XmnpuError("E_LIMIT", "max_rank and max_numel must be >= 1")
        self.fold_max_elems = int(fold_max_elems)
        if self.fold_max_elems < 0:
            raise XmnpuError("E_LIMIT", "fold_max_elems must be >= 0")
        self.verify_default = bool(verify)
        self.seed = int(seed)
        self._reset()

    # -- lifecycle -----------------------------------------------------------
    def _reset(self) -> None:
        self.graph: Graph = Graph(name="graph")
        self.env: Dict[str, Tuple[str, Tuple[int, ...]]] = {}
        self.consts: Dict[str, bytes] = {}
        self.origin: Dict[str, str] = {}
        self.stats: Counter = Counter()
        self.fold_stats: Dict[str, int] = {
            "constant_nodes": 0, "folded_nodes": 0, "skipped_disabled": 0,
            "skipped_size": 0, "skipped_unsafe": 0,
        }
        self.fold_ops: Counter = Counter()
        self.notes: List[str] = []
        self.node_names: set = set()
        self.initializer_names: set = set()
        self.input_seen: set = set()
        self.output_seen: set = set()
        self.input_records: List[Dict[str, Any]] = []
        self.output_records: List[Dict[str, Any]] = []
        self.opset: Optional[int] = None
        self.extra_domains: Dict[str, int] = {}
        self.source_info: Optional[Dict[str, Any]] = None

    def _bump(self, key: str, n: int = 1) -> None:
        self.stats[key] += n
        if key in self.fold_stats:
            self.fold_stats[key] += n

    def _get_const_array(self, name: str) -> np.ndarray:
        dt, shape = self.env[name]
        arr = bytes_to_array(self.consts[name], dt, shape)
        return np.array(arr, copy=True)

    def _fail(self, code: str, message: str, *, hint: Optional[str] = None) -> None:
        raise XmnpuError(code, message, hint=hint)

    # -- entry points --------------------------------------------------------
    def import_source(self, source: Any) -> Graph:
        """Import from a path (str/PathLike), raw ONNX bytes or a ModelProto."""
        if isinstance(source, (str, os.PathLike)):
            path = os.fspath(source)
            try:
                with open(path, "rb") as f:
                    raw = f.read()
            except OSError as exc:
                raise XmnpuError("E_MODEL_PARSE", f"cannot read ONNX model {path!r}: {exc}",
                                 hint="check that the path exists and is readable") from exc
            info = {
                "kind": "file",
                "path": os.path.abspath(path),
                "size_bytes": len(raw),
                "bytes_sha256": hashlib.sha256(raw).hexdigest(),
            }
            return self.import_model(raw, source_info=info)
        if isinstance(source, (bytes, bytearray, memoryview)):
            raw = bytes(source)
            info = {
                "kind": "bytes",
                "size_bytes": len(raw),
                "bytes_sha256": hashlib.sha256(raw).hexdigest(),
            }
            return self.import_model(raw, source_info=info)
        if isinstance(source, ModelProto):
            raw = source.SerializeToString()
            info = {
                "kind": "model",
                "size_bytes": len(raw),
                "bytes_sha256": hashlib.sha256(raw).hexdigest(),
            }
            return self.import_model(source, source_info=info)
        raise XmnpuError(
            "E_MODEL_PARSE",
            f"unsupported ONNX source type {type(source).__name__}",
            hint="pass a file path (str/PathLike), raw model bytes, or an onnx.ModelProto",
        )

    def import_model(self, model: Any, *, verify: Optional[bool] = None,
                     source_info: Optional[Dict[str, Any]] = None) -> Graph:
        """Import an in-memory ONNX ModelProto or raw model bytes."""
        self._reset()
        if isinstance(model, (bytes, bytearray, memoryview)):
            raw = bytes(model)
            if source_info is None:
                source_info = {
                    "kind": "bytes",
                    "size_bytes": len(raw),
                    "bytes_sha256": hashlib.sha256(raw).hexdigest(),
                }
            model = _parse_model_bytes(raw)
        elif isinstance(model, ModelProto):
            if source_info is None:
                raw = model.SerializeToString()
                source_info = {
                    "kind": "model",
                    "size_bytes": len(raw),
                    "bytes_sha256": hashlib.sha256(raw).hexdigest(),
                }
        else:
            raise XmnpuError("E_MODEL_PARSE",
                             f"import_model expects an onnx.ModelProto or bytes, got {type(model).__name__}")
        self.source_info = dict(source_info or {})
        self.opset, self.extra_domains = self._check_model(model)
        self.graph.name = (model.graph.name or "onnx_graph")
        self.graph.opset = int(self.opset)
        self.graph.doc_string = model.graph.doc_string or ""
        self._collect_initializers(model)
        self._bind_inputs(model)
        self._process_nodes(model)
        self._finalize(model)
        self._attach_metadata()
        if self.verify_default if verify is None else verify:
            diags = self.graph.verify(max_rank=self.max_rank, max_numel=self.max_numel)
            if diags:
                raise XmnpuError.from_diagnostics(
                    diags, message="internal: importer produced an IR graph that failed verify()")
            self._bump("verified")
        return self.graph

    # -- model-level checks --------------------------------------------------
    def _check_model(self, model: ModelProto) -> Tuple[int, Dict[str, int]]:
        if not isinstance(model, ModelProto):
            raise XmnpuError("E_MODEL_PARSE", "not an onnx.ModelProto")
        size = model.ByteSize()
        if size == 0:
            raise XmnpuError("E_MODEL_PARSE", "empty ONNX model (0 bytes)",
                             hint="the file may be truncated or not an ONNX model")
        if int(model.ir_version) <= 0:
            raise XmnpuError("E_MODEL_PARSE",
                             f"invalid ONNX IR version {model.ir_version}",
                             hint="re-export the model with a recent onnx/export toolchain")
        onnx_ir = getattr(onnx, "IR_VERSION", None)
        if isinstance(onnx_ir, int) and int(model.ir_version) > onnx_ir + 1:
            raise XmnpuError("E_MODEL_PARSE",
                             f"model IR version {model.ir_version} is newer than this onnx package supports ({onnx.__version__}, IR {onnx_ir})",
                             hint="upgrade the onnx Python package or re-export the model")
        versions: List[int] = []
        extra: Dict[str, int] = {}
        for imp in model.opset_import:
            dom = imp.domain or ""
            if dom in ("", "ai.onnx"):
                versions.append(int(imp.version))
            else:
                extra[dom] = int(imp.version)
        if not versions:
            raise XmnpuError(
                "E_UNSUPPORTED_OPSET",
                "ONNX model has no default-domain (''/ai.onnx) opset_import entry",
                hint="re-export the model with opset 13-17 so the opset is declared",
            )
        if len(set(versions)) > 1:
            raise XmnpuError("E_MODEL_PARSE",
                             f"conflicting default-domain opset imports: {versions}")
        opset = versions[0]
        if opset < MIN_OPSET or opset > MAX_OPSET:
            raise XmnpuError(
                "E_UNSUPPORTED_OPSET",
                f"ONNX opset {opset} is not supported: importer v2 covers opset {MIN_OPSET}-{MAX_OPSET}",
                hint="re-export with opset 13-17 (e.g. onnx.version_converter.convert_version(model, 17))",
            )
        if len(model.functions) > 0:
            raise XmnpuError(
                "E_UNSUPPORTED_OP",
                f"model defines {len(model.functions)} local function(s); model-local functions are not supported in v1",
                hint="inline the function at export time or export a graph of primitive ops",
            )
        g = model.graph
        if len(g.sparse_initializer) > 0:
            raise XmnpuError("E_UNSUPPORTED_OP", "sparse initializers are not supported in v1")
        if len(g.node) == 0 and len(g.input) == 0 and len(g.initializer) == 0:
            raise XmnpuError("E_GRAPH", "ONNX model graph is empty (no nodes, inputs or initializers)")
        # validate node op types are non-empty strings early (ordering errors come later)
        return opset, extra

    # -- initializers --------------------------------------------------------
    def _collect_initializers(self, model: ModelProto) -> None:
        for t in model.graph.initializer:
            nm = t.name
            if not nm:
                raise XmnpuError("E_GRAPH", "initializer has an empty name")
            if nm in self.env:
                raise XmnpuError("E_GRAPH", f"duplicate initializer name {nm!r}")
            def fail(code: str, msg: str, *, hint: Optional[str] = None) -> None:
                raise XmnpuError(code, msg, hint=hint)
            dtype, dims, raw = _decode_tensor_proto(t, f"initializer {nm!r}", fail)
            self._add_const_value(nm, dtype, dims, raw, source="initializer", bump_stats=False)
            self.initializer_names.add(nm)
            self._bump("initializers")

    def _add_const_value(self, name: str, dtype: str, shape: Tuple[int, ...], raw: bytes,
                         *, source: str, bump_stats: bool = False) -> None:
        dtype = canonical_dtype(dtype)
        shape = tuple(int(d) for d in shape)
        _check_rank_numel(len(shape), numel_of(shape), f"constant {name!r}",
                          max_rank=self.max_rank, max_numel=self.max_numel, fail=self._fail)
        if name in self.env:
            raise XmnpuError("E_SSA", f"value {name!r} is defined more than once")
        self.graph.add_const(name, dtype, shape, raw, meta={"source": source})
        self.env[name] = (dtype, shape)
        self.consts[name] = raw
        self.origin[name] = source

    # -- quantization ops (opset 13) -----------------------------------------
    def _quant_scale_axis(self, ctx: _Ctx, x_shape: Tuple[int, ...], scale_name: str,
                          zp_name: Optional[str], scale_role: str, zp_role: str,
                          axis: int) -> Optional[int]:
        """Validate scale/zero_point shapes; return per-axis index or None (scalar)."""
        rank = len(x_shape)
        s_sh = ctx.shape(scale_name)
        if len(s_sh) == 0:
            ax: Optional[int] = None
        elif len(s_sh) == 1:
            if rank == 0:
                ctx.fail("E_SHAPE_INFER",
                         f"{ctx.op} per-axis {scale_role} {scale_name!r} requires a rank >= 1 input")
            if axis < -rank or axis >= rank:
                ctx.fail("E_SHAPE_INFER",
                         f"{ctx.op} axis {axis} is out of range for input rank {rank}")
            ax = axis % rank
            if int(s_sh[0]) != int(x_shape[ax]):
                ctx.fail("E_SHAPE_INFER",
                         f"{ctx.op} per-axis {scale_role} {scale_name!r} has {s_sh[0]} element(s), but input axis {ax} has size {x_shape[ax]}")
        else:
            ctx.fail("E_SHAPE_INFER",
                     f"{ctx.op} {scale_role} {scale_name!r} must be a scalar or 1-D tensor, got shape {list(s_sh)}")
        if zp_name is not None:
            z_sh = ctx.shape(zp_name)
            want = () if ax is None else (int(s_sh[0]),)
            if tuple(z_sh) != want:
                ctx.fail("E_SHAPE_INFER",
                         f"{ctx.op} {zp_role} {zp_name!r} shape {list(z_sh)} must be {list(want)} to match {scale_role} {scale_name!r} shape {list(s_sh)}")
        return ax

    def _op_QuantizeLinear(self, ctx: _Ctx) -> _OpResult:
        ctx.check_attrs(("axis",))
        ctx.check_nouts({1})
        ctx.check_inputs(2, 3)
        x = ctx.iname(0, what="x")
        yscale = ctx.iname(1, what="y_scale")
        yzp = ctx.iname(2, required=False, what="y_zero_point")
        dx = ctx.dtype(x)
        self._require_dtype(ctx, dx, ("f32", "f16"), f"QuantizeLinear input {x!r}")
        ds = ctx.dtype(yscale)
        self._require_dtype(ctx, ds, ("f32", "f16"), f"QuantizeLinear scale {yscale!r}")
        if yzp is None:
            odt = "u8"
        else:
            zdt = ctx.dtype(yzp)
            if zdt not in ("u8", "i8"):
                ctx.fail("E_DTYPE",
                         f"QuantizeLinear zero point {yzp!r} dtype {zdt!r} must be u8 or i8 (int32 zero point is outside v1)")
            odt = zdt
        shape = ctx.shape(x)
        axis = ctx.int_attr("axis", 1)
        ax = self._quant_scale_axis(ctx, shape, yscale, yzp, "y_scale", "y_zero_point", axis)
        inputs = [x, yscale] + ([yzp] if yzp is not None else [])
        attrs: Dict[str, Any] = {"axis": int(ax) if ax is not None else 0}
        out_dt = odt
        np_out = numpy_dtype(out_dt)
        info = np.iinfo(np_out)

        def fold(get: Callable[[str], np.ndarray]) -> List[Any]:
            xa = np.asarray(get(x), dtype=np.float32)
            sa = np.asarray(get(yscale), dtype=np.float32)
            if yzp is not None:
                zp = np.asarray(get(yzp), dtype=np.float32)
            else:
                zp = np.float32(0)
            if not np.all(np.isfinite(xa)):
                raise _FoldSkip("non-finite QuantizeLinear input")
            if sa.ndim == 0:
                sv = float(sa)
                if (not math.isfinite(sv)) or sv <= 0:
                    raise _FoldSkip("non-finite or non-positive QuantizeLinear scale")
            else:
                if not np.all(np.isfinite(sa)) or np.any(sa <= 0):
                    raise _FoldSkip("non-finite or non-positive per-axis QuantizeLinear scale")
                bshape = [1] * len(shape)
                bshape[ax] = int(sa.shape[0])
                sa = sa.reshape(bshape)
                if yzp is not None:
                    zp = zp.reshape(bshape)
            with np.errstate(all="ignore"):
                q = np.rint(xa / sa) + zp
                q = np.clip(q, float(info.min), float(info.max))
                return [q.astype(np_out)]

        return _OpResult([(out_dt, shape)], inputs, attrs, fold)

    def _op_DequantizeLinear(self, ctx: _Ctx) -> _OpResult:
        ctx.check_attrs(("axis",))
        ctx.check_nouts({1})
        ctx.check_inputs(2, 3)
        x = ctx.iname(0, what="x")
        xscale = ctx.iname(1, what="x_scale")
        xzp = ctx.iname(2, required=False, what="x_zero_point")
        dx = ctx.dtype(x)
        if dx not in ("u8", "i8"):
            ctx.fail("E_DTYPE",
                     f"DequantizeLinear input {x!r} dtype {dx!r} must be u8 or i8 (int32 input is outside v1)")
        ds = ctx.dtype(xscale)
        self._require_dtype(ctx, ds, ("f32", "f16"), f"DequantizeLinear scale {xscale!r}")
        if xzp is not None and ctx.dtype(xzp) != dx:
            ctx.fail("E_DTYPE",
                     f"DequantizeLinear zero point {xzp!r} dtype {ctx.dtype(xzp)!r} must match input dtype {dx!r}")
        shape = ctx.shape(x)
        axis = ctx.int_attr("axis", 1)
        ax = self._quant_scale_axis(ctx, shape, xscale, xzp, "x_scale", "x_zero_point", axis)
        inputs = [x, xscale] + ([xzp] if xzp is not None else [])
        attrs: Dict[str, Any] = {"axis": int(ax) if ax is not None else 0}
        out_dt = ds

        def fold(get: Callable[[str], np.ndarray]) -> List[Any]:
            xa = np.asarray(get(x), dtype=np.float32)
            sa = np.asarray(get(xscale), dtype=np.float32)
            if xzp is not None:
                zp = np.asarray(get(xzp), dtype=np.float32)
            else:
                zp = np.float32(0)
            if not np.all(np.isfinite(sa)) or not np.all(np.isfinite(xa)) or not np.all(np.isfinite(zp)):
                raise _FoldSkip("non-finite DequantizeLinear operand")
            if sa.ndim == 1:
                bshape = [1] * len(shape)
                bshape[ax] = int(sa.shape[0])
                sa = sa.reshape(bshape)
                if xzp is not None:
                    zp = zp.reshape(bshape)
            with np.errstate(all="ignore"):
                d = (xa - zp) * sa
                return [d.astype(np.float16 if out_dt == "f16" else np.float32)]

        return _OpResult([(out_dt, shape)], inputs, attrs, fold)

    # -- deprecated Upsample (opset 7-10, kept for opset 13-17 export quirks) --
    def _op_Upsample(self, ctx: _Ctx) -> _OpResult:
        ctx.check_attrs(("mode", "scales"))
        ctx.check_nouts({1})
        ctx.check_inputs(1, 2)
        x = ctx.iname(0, what="X")
        dx = ctx.dtype(x)
        self._require_dtype(ctx, dx, ARITH_DTYPES, f"Upsample input {x!r}")
        shape = ctx.shape(x)
        rank = len(shape)
        if rank < 1:
            ctx.fail("E_SHAPE_INFER", "Upsample input must have rank >= 1 (got scalar)")
        mode = ctx.str_attr("mode", "nearest")
        if mode not in ("nearest", "linear"):
            ctx.fail("E_ATTR_VALUE", f"Upsample mode {mode!r} is not supported (nearest/linear)")
        scales_name = ctx.iname(1, required=False, what="scales")
        has_attr = "scales" in ctx.attrs
        if scales_name is not None and has_attr:
            ctx.fail("E_ATTR_VALUE", "Upsample specifies scales both as input 1 and as an attribute",
                     hint="Upsample-9+ takes scales as input; Upsample-7 uses the scales attribute")
        if scales_name is None and not has_attr:
            ctx.fail("E_ATTR_VALUE", "Upsample requires scales (input 1 for opset >= 9, attribute for opset 7-8)")
        if scales_name is not None:
            scales = ctx.const_floats(scales_name, "scales", ndim=1)
        else:
            scales = ctx.floats_attr("scales")
        if len(scales) != rank:
            ctx.fail("E_SHAPE_INFER",
                     f"Upsample scales length {len(scales)} must equal input rank {rank}",
                     hint="Upsample scales is 1-D with one scale per input axis")
        if any((not math.isfinite(s)) or s <= 0 for s in scales):
            ctx.fail("E_ATTR_VALUE", f"Upsample scales must be finite and > 0, got {scales}")
        out_shape = tuple(int(math.floor(shape[i] * scales[i])) for i in range(rank))
        for i, o in enumerate(out_shape):
            if o < 1:
                ctx.fail("E_SHAPE_INFER",
                         f"Upsample output dim {i} computed as floor({shape[i]} * {scales[i]}) = {o} (< 1)")
        attrs: Dict[str, Any] = {"mode": mode, "scales": [float(s) for s in scales]}
        inputs = [x] + ([scales_name] if scales_name is not None else [])
        # Numerics are left to the lowering/runtime (like Resize); shape is static here.
        return _OpResult([(dx, out_shape)], inputs, attrs, None)

    # -- graph inputs --------------------------------------------------------
    def _bind_inputs(self, model: ModelProto) -> None:
        spec = dict(self.shape_spec)
        used_spec: set = set()
        records: List[Dict[str, Any]] = []
        known_inputs = {vi.name for vi in model.graph.input} | set(self.initializer_names)
        unknown_spec = sorted(set(spec) - known_inputs)
        if unknown_spec:
            avail = [vi.name for vi in model.graph.input if vi.name not in self.initializer_names]
            raise XmnpuError(
                "E_SHAPE_INFER",
                f"shape override names unknown graph input(s): {', '.join(repr(u) for u in unknown_spec)}",
                hint="runtime graph inputs: " + (", ".join(avail) if avail else "(none)"),
            )
        for vi in model.graph.input:
            name = vi.name
            if not name:
                raise XmnpuError("E_GRAPH", "graph input has an empty name")
            if name in self.input_seen:
                raise XmnpuError("E_GRAPH", f"duplicate graph input name {name!r}")
            self.input_seen.add(name)
            if not vi.type.HasField("tensor_type") or int(vi.type.tensor_type.elem_type) == 0:
                raise XmnpuError(
                    "E_DTYPE",
                    f"graph input {name!r} has no tensor element type (only dense tensor inputs are supported in v1)",
                )
            et = int(vi.type.tensor_type.elem_type)
            dtype = ONNX_ELEM_TO_DTYPE.get(et)
            if dtype is None:
                raise XmnpuError(
                    "E_DTYPE",
                    f"graph input {name!r} has unsupported ONNX elem_type {et} ({_describe_elem(et)})",
                    hint="supported element types: " + ", ".join(f"{k}={v}" for k, v in sorted(ONNX_ELEM_TO_DTYPE.items())),
                )
            dtype = canonical_dtype(dtype)
            tt = vi.type.tensor_type
            has_shape = tt.HasField("shape")
            declared: List[Tuple[str, Any]] = []
            if has_shape:
                for dim in tt.shape.dim:
                    if dim.HasField("dim_param") and dim.dim_param != "":
                        declared.append(("sym", dim.dim_param))
                    elif dim.HasField("dim_value"):
                        v = int(dim.dim_value)
                        declared.append(("static", v) if v >= 0 else ("unknown", None))
                    else:
                        declared.append(("unknown", None))
            if name in self.initializer_names:
                if name in spec:
                    self.notes.append(f"shape override for {name!r} ignored: it is also an initializer (not a runtime input)")
                    used_spec.add(name)
                continue
            override = spec.get(name)
            if override is not None:
                used_spec.add(name)
                if has_shape and len(override) != len(declared):
                    raise XmnpuError(
                        "E_SHAPE_INFER",
                        f"shape override for input {name!r} has rank {len(override)}, but the model declares rank {len(declared)}",
                        hint="override dims must keep the declared rank",
                    )
                bad = [d for d in override if d is not None and int(d) < 1]
                if bad:
                    raise XmnpuError(
                        "E_SHAPE_INFER",
                        f"shape override for input {name!r} has non-positive dimension(s) {bad}; static dims must be >= 1",
                        hint="ONNX 0/negative dims are not static shapes in xmnpu v1",
                    )
            if override is None and not has_shape:
                raise XmnpuError(
                    "E_DYNAMIC_SHAPE",
                    f"graph input {name!r} has no declared shape; bind a static shape with --shape {name}=D0xD1...",
                    hint=f'pass shape={{"{name}": [...]}} (CLI: --shape "{name}=D0xD1...")',
                )
            rank = len(override) if override is not None else len(declared)
            dims: List[int] = []
            detail: List[Dict[str, Any]] = []
            unresolved: List[Tuple[int, Optional[str]]] = []
            for axis in range(rank):
                sym: Optional[str] = None
                static: Optional[int] = None
                ov: Optional[int] = None
                if override is not None:
                    ov = override[axis]
                    if ov is not None:
                        dims.append(int(ov))
                        detail.append({"axis": axis, "source": "shape_override", "dim": int(ov)})
                        continue
                if has_shape and axis < len(declared):
                    kind, val = declared[axis]
                    if kind == "sym":
                        sym = str(val)
                    elif kind == "static":
                        static = int(val)
                if static is not None:
                    dims.append(static)
                    detail.append({"axis": axis, "source": "declare_static", "dim": static})
                elif sym is not None and sym in self.default_dims:
                    v = int(self.default_dims[sym])
                    dims.append(v)
                    detail.append({"axis": axis, "source": "default_dims", "symbol": sym, "dim": v})
                else:
                    unresolved.append((axis, sym))
                    dims.append(-1)  # placeholder
            if unresolved:
                un = ", ".join(
                    f"axis {a} " + (f"(symbol {s!r})" if s is not None else "(unnamed dynamic dim)")
                    for a, s in unresolved)
                parts: List[str] = []
                for axis in range(rank):
                    if any(a == axis for a, _ in unresolved):
                        parts.append("?")
                    else:
                        parts.append(str(dims[axis]))
                raise XmnpuError(
                    "E_DYNAMIC_SHAPE",
                    f"graph input {name!r} has unresolved dynamic dimension(s): {un}",
                    hint=(f'bind them with --shape "{name}={"x".join(parts)}" '
                          f'or --default-dims "symbol=1" / --default-batch 1'),
                )
            out_shape = tuple(int(d) for d in dims)
            _check_rank_numel(rank, numel_of(out_shape), f"graph input {name!r}",
                              max_rank=self.max_rank, max_numel=self.max_numel, fail=self._fail)
            self.graph.add_input(name, dtype, out_shape)
            self.env[name] = (dtype, out_shape)
            self.origin[name] = "graph_input"
            self._bump("inputs")
            records.append({
                "name": name,
                "dtype": dtype,
                "shape": list(out_shape),
                "shape_sources": detail,
            })
        unused = sorted(set(spec) - used_spec - self.initializer_names)
        if unused:
            avail = [r["name"] for r in records]
            raise XmnpuError(
                "E_SHAPE_INFER",
                f"shape override names unknown graph input(s): {', '.join(repr(u) for u in unused)}",
                hint="runtime graph inputs: " + (", ".join(avail) if avail else "(none)"),
            )
        self.input_records = records

    # -- nodes ---------------------------------------------------------------
    def _process_nodes(self, model: ModelProto) -> None:
        for idx, node in enumerate(model.graph.node):
            op = node.op_type or ""
            if not op:
                raise XmnpuError("E_GRAPH", f"node #{idx} has an empty op_type")
            raw_name = (node.name or "").strip()
            base = raw_name or f"{op}_{idx}"
            name = base
            if name in self.node_names:
                k = 1
                while f"{base}_{k}" in self.node_names:
                    k += 1
                name = f"{base}_{k}"
                self._bump("renamed_nodes")
            self.node_names.add(name)
            if not raw_name:
                self._bump("unnamed_nodes")
            domain = node.domain or ""
            norm_domain = "ai.onnx" if domain in ("", "ai.onnx") else domain
            if norm_domain == COM_MICROSOFT_DOMAIN:
                if op not in COM_MICROSOFT_OPS:
                    raise XmnpuError(
                        "E_UNSUPPORTED_OP",
                        f"operator {op!r} in domain {domain!r} is not in the supported "
                        f"com.microsoft whitelist ({', '.join(COM_MICROSOFT_OPS)})",
                        node=name, op=op,
                        hint="only whitelisted contrib operators may use the com.microsoft domain",
                    )
                if not self.extra_domains.get(COM_MICROSOFT_DOMAIN):
                    raise XmnpuError(
                        "E_UNSUPPORTED_OPSET",
                        f"node {name!r} ({op}) uses the {COM_MICROSOFT_DOMAIN!r} domain, but the model "
                        "does not declare a com.microsoft opset_import entry",
                        node=name, op=op,
                        hint="include opset_import domain 'com.microsoft' (version 1) in the ONNX model",
                    )
            elif domain not in ("", "ai.onnx"):
                raise XmnpuError(
                    "E_UNSUPPORTED_OP",
                    f"operator domain {domain!r} is not supported (only the default domain ''/'ai.onnx' "
                    f"and whitelisted {COM_MICROSOFT_DOMAIN!r} quantized ops are supported)",
                    node=name, op=op,
                    hint="custom-domain / contrib / quantized-domain / training operators are outside v1 scope",
                )
            elif op in COM_MICROSOFT_OPS:
                raise XmnpuError(
                    "E_UNSUPPORTED_OP",
                    f"operator {op!r} must use domain {COM_MICROSOFT_DOMAIN!r}, got domain {domain!r}",
                    node=name, op=op,
                    hint="QLinearAdd/QLinearGlobalAveragePool follow the com.microsoft contrib schema",
                )
            outs = [o for o in node.output]
            while outs and outs[-1] == "":
                outs.pop()
            if not outs:
                raise XmnpuError("E_GRAPH", f"node {name!r} has no named outputs", node=name, op=op)
            if any(o == "" for o in outs):
                raise XmnpuError(
                    "E_GRAPH",
                    f"node {name!r} ({op}) has an empty output name among its {len(outs)} outputs",
                    node=name, op=op,
                    hint="empty output names are only allowed for trailing unused optional outputs",
                )
            if len(set(outs)) != len(outs):
                raise XmnpuError("E_SSA", f"node {name!r} defines the same output name more than once: {outs}",
                                 node=name, op=op)
            handler = getattr(self, f"_op_{op}", None)
            if handler is None:
                raise XmnpuError(
                    "E_UNSUPPORTED_OP",
                    f"ONNX op {op!r} is not supported by importer v2 (opset 13-17 subset)",
                    node=name, op=op,
                    hint=_UNSUPPORTED_HINTS.get(op) or ("supported ops: " + ", ".join(implemented_ops())),
                )
            ctx = _Ctx(self, node, name, op, outputs=outs)
            ctx.attrs = _decode_attrs(node, ctx)
            if op == "Constant":
                self._materialize_constant(ctx)
                continue
            for inp in node.input:
                if inp and inp not in self.env:
                    raise XmnpuError(
                        "E_SSA",
                        f"node {name!r} ({op}) references undefined value {inp!r}",
                        node=name, op=op,
                        hint="every node input must be a graph input, initializer, or a preceding node output",
                    )
            res = handler(ctx)
            if not isinstance(res, _OpResult):
                raise XmnpuError("E_GRAPH", f"internal: handler for {op} returned no result", node=name, op=op)
            if len(res.specs) != len(outs):
                raise XmnpuError(
                    "E_GRAPH",
                    f"internal: handler for {op} produced {len(res.specs)} output spec(s) for {len(outs)} node output(s)",
                    node=name, op=op,
                )
            # validate output names + specs
            new_names: set = set()
            for (dt, shape), out_name in zip(res.specs, outs):
                if out_name in self.env or out_name in new_names:
                    prior = self.origin.get(out_name, "an earlier value")
                    raise XmnpuError(
                        "E_SSA",
                        f"value {out_name!r} is defined more than once (SSA violation: redefined by node {name!r} ({op}); first defined by {prior})",
                        node=name, op=op,
                        hint="ONNX graphs must be in SSA form; rename outputs at export time",
                    )
                new_names.add(out_name)
                dt = canonical_dtype(dt)
                if dt not in DTYPES:
                    raise XmnpuError("E_DTYPE", f"node {name!r} ({op}) produces unsupported dtype {dt!r}",
                                     node=name, op=op)
                if len(shape) > self.max_rank:
                    raise XmnpuError("E_LIMIT", f"node {name!r} ({op}) output {out_name!r} rank {len(shape)} exceeds max_rank {self.max_rank}",
                                     node=name, op=op, hint="reduce tensor rank or raise max_rank")
                if numel_of(shape) > self.max_numel:
                    raise XmnpuError("E_LIMIT", f"node {name!r} ({op}) output {out_name!r} has {numel_of(shape)} elements, exceeds max_numel {self.max_numel}",
                                     node=name, op=op, hint="raise max_numel if this model really needs larger tensors")
            # validate inputs exist (topological order)
            for inp in res.inputs:
                if not isinstance(inp, str) or not inp:
                    raise XmnpuError("E_GRAPH", f"internal: node {name!r} ({op}) produced an empty input name",
                                     node=name, op=op)
                if inp not in self.env:
                    raise XmnpuError(
                        "E_SSA",
                        f"input {inp!r} of node {name!r} ({op}) is not defined by any graph input, initializer or earlier node",
                        node=name, op=op,
                        hint="ONNX graphs must list nodes in topological order; re-save the model with onnx.utils or the original exporter",
                    )
            # constant folding decision
            folded_raw: Optional[List[bytes]] = None
            if res.fold is not None:
                all_const = all(nm in self.consts for nm in res.inputs)
                output_elems = sum(numel_of(s) for _, s in res.specs)
                do_fold = False
                if res.fold_always:
                    if output_elems > self.fold_max_elems:
                        raise XmnpuError(
                            "E_LIMIT",
                            f"node {name!r} ({op}) is structural (constant-folded) but its folded output has {output_elems} elements, exceeding fold_max_elems {self.fold_max_elems}",
                            node=name, op=op,
                            hint="raise fold_max_elems (folding budget) to allow this constant",
                        )
                    do_fold = True
                elif not self.fold_constants:
                    if all_const:
                        self._bump("skipped_disabled")
                    do_fold = False
                elif not all_const:
                    do_fold = False
                elif output_elems > self.fold_max_elems:
                    self._bump("skipped_size")
                    self.notes.append(
                        f"node {name!r} ({op}) kept unfolded: folded outputs would have {output_elems} elements > fold_max_elems={self.fold_max_elems}")
                    do_fold = False
                else:
                    do_fold = True
                if do_fold:
                    try:
                        arrays = res.fold(lambda nm: self._get_const_array(nm))
                    except _FoldSkip as exc:
                        self._bump("skipped_unsafe")
                        self.notes.append(f"node {name!r} ({op}) kept unfolded: {exc}")
                        arrays = None
                    except Exception as exc:  # numeric / domain failures -> keep node
                        self._bump("skipped_unsafe")
                        self.notes.append(
                            f"node {name!r} ({op}) kept unfolded: constant folding skipped ({type(exc).__name__}: {exc})")
                        arrays = None
                    if arrays is not None:
                        if len(arrays) != len(res.specs):
                            raise XmnpuError(
                                "E_GRAPH",
                                f"internal: constant folding for {op} produced {len(arrays)} arrays for {len(res.specs)} outputs",
                                node=name, op=op,
                            )
                        raw_list: List[bytes] = []
                        for arr, (dt, shape) in zip(arrays, res.specs):
                            a = np.asarray(arr)
                            if tuple(a.shape) != tuple(shape):
                                raise XmnpuError(
                                    "E_SHAPE_INFER",
                                    f"internal: constant folding for node {name!r} ({op}) produced shape {list(a.shape)}, expected {list(shape)}",
                                    node=name, op=op,
                                    hint="disable fold_constants and file a bug against the importer op rule",
                                )
                            raw_list.append(_array_to_raw(a, dt))
                        folded_raw = raw_list
            emit_op = res.op or op
            if folded_raw is not None:
                for (dt, shape), out_name, raw in zip(res.specs, outs, folded_raw):
                    self._add_const_value(out_name, dt, shape, raw,
                                          source=f"folded {op} node {name!r}", bump_stats=False)
                self._bump("folded_nodes")
                self.fold_ops[emit_op] += 1
            else:
                for (dt, shape), out_name in zip(res.specs, outs):
                    dt = canonical_dtype(dt)
                    self.graph.add_value(out_name, dt, shape, meta={"onnx_op": op, "onnx_node": name})
                    self.env[out_name] = (dt, tuple(int(d) for d in shape))
                    self.origin[out_name] = f"node {op} ({name})"
                out_domain = res.domain or (
                    COM_MICROSOFT_DOMAIN if domain == COM_MICROSOFT_DOMAIN else "ai.onnx")
                self.graph.add_node(emit_op, list(res.inputs), list(outs),
                                    attrs=_clean_attrs(res.attrs), name=name, domain=out_domain)
                self._bump("nodes")

    # -- outputs / metadata --------------------------------------------------
    def _finalize(self, model: ModelProto) -> None:
        g = model.graph
        if len(g.output) == 0:
            raise XmnpuError("E_GRAPH", "model graph has no outputs",
                             hint="an ONNX model must declare at least one graph.output")
        for vi in g.output:
            nm = vi.name
            if not nm:
                raise XmnpuError("E_GRAPH", "graph output has an empty name")
            if nm in self.output_seen:
                raise XmnpuError("E_SSA", f"graph output {nm!r} is listed more than once")
            self.output_seen.add(nm)
            if nm not in self.env:
                raise XmnpuError(
                    "E_SSA",
                    f"graph output {nm!r} is not produced by any node, graph input or initializer",
                    hint="check the graph.output names against node outputs",
                )
            dt, shape = self.env[nm]
            tt = vi.type.tensor_type if vi.type.HasField("tensor_type") else None
            if tt is not None and int(tt.elem_type) != 0:
                et = int(tt.elem_type)
                declared_dt = ONNX_ELEM_TO_DTYPE.get(et)
                if declared_dt is None:
                    raise XmnpuError(
                        "E_DTYPE",
                        f"graph output {nm!r} declares unsupported ONNX elem_type {et} ({_describe_elem(et)})",
                    )
                if canonical_dtype(declared_dt) != dt:
                    raise XmnpuError(
                        "E_DTYPE",
                        f"graph output {nm!r} declares dtype {declared_dt!r} but shape inference produced {dt!r}",
                        hint="check the ONNX exporter; declared output types must match the inferred IR types",
                    )
                if tt.HasField("shape"):
                    declared_dims: List[Optional[int]] = []
                    has_dyn = False
                    for dim in tt.shape.dim:
                        if dim.HasField("dim_value") and int(dim.dim_value) >= 0:
                            declared_dims.append(int(dim.dim_value))
                        else:
                            declared_dims.append(None)
                            has_dyn = True
                    if len(declared_dims) != len(shape):
                        raise XmnpuError(
                            "E_SHAPE_INFER",
                            f"graph output {nm!r} declares rank {len(declared_dims)} but shape inference produced rank {len(shape)} (shape {list(shape)})",
                        )
                    if not has_dyn and tuple(int(d) for d in declared_dims) != tuple(shape):
                        raise XmnpuError(
                            "E_SHAPE_INFER",
                            f"graph output {nm!r} declares shape {declared_dims} but shape inference produced {list(shape)}",
                            hint="check operator attributes and input shapes; the declared ONNX output shape must match the model",
                        )
            self.graph.add_output(nm)
            self._bump("outputs")
            self.output_records.append({"name": nm, "dtype": dt, "shape": list(shape)})

    def _attach_metadata(self) -> None:
        meta = dict(self.graph.metadata)
        meta.update({
            "importer": "xmnpu-onnx-importer",
            "importer_version": IMPORTER_VERSION,
            "opset": int(self.opset) if self.opset is not None else None,
            "ir": IR_VERSION,
            "seed": int(self.seed),
            "source": dict(self.source_info or {}),
            "inputs": list(self.input_records),
            "outputs": list(self.output_records),
            "bindings": {
                "shape": {k: list(v) for k, v in sorted(self.shape_spec.items())},
                "default_dims": dict(sorted(self.default_dims.items())),
            },
            "fold": {
                "enabled": bool(self.fold_constants),
                "max_elems": int(self.fold_max_elems),
                "constant_nodes": int(self.fold_stats["constant_nodes"]),
                "folded_nodes": int(self.fold_stats["folded_nodes"]),
                "folded_ops": dict(sorted(self.fold_ops.items())),
                "skipped_disabled": int(self.fold_stats["skipped_disabled"]),
                "skipped_size": int(self.fold_stats["skipped_size"]),
                "skipped_unsafe": int(self.fold_stats["skipped_unsafe"]),
            },
            "stats": {k: int(v) for k, v in sorted(self.stats.items())},
            "notes": list(self.notes),
        })
        self.graph.metadata = meta


# ===========================================================================
# Module helpers / public functions
# ===========================================================================
def _parse_model_bytes(raw: bytes) -> ModelProto:
    """Parse raw ONNX bytes into ModelProto, raising E_MODEL_PARSE on failure."""
    if not raw:
        raise XmnpuError("E_MODEL_PARSE", "empty ONNX model (0 bytes)",
                         hint="the file may be truncated or not an ONNX model")
    model = ModelProto()
    try:
        model.ParseFromString(raw)
    except Exception as exc:
        raise XmnpuError(
            "E_MODEL_PARSE",
            f"cannot parse ONNX protobuf: {type(exc).__name__}: {exc}",
            hint="verify the file is a valid binary ONNX model (onnx.load) and not a checker-only text or truncated file",
        ) from exc
    if model.ByteSize() == 0:
        raise XmnpuError("E_MODEL_PARSE", "empty ONNX model (0 bytes) or not an ONNX protobuf",
                         hint="check that the path points to a binary .onnx model")
    return model


def implemented_ops() -> List[str]:
    """Sorted list of ONNX ops importer v2 accepts (opset 13-17 subset)."""
    return sorted(IMPLEMENTED_OPS)


def lowerable_diagnostics(graph: Graph) -> List[Diagnostic]:
    """Return E_LOWERING diagnostics for ops/tensors the P0 legacy lowering rejects.

    The legacy graph compiler (tools/xmnpu_onnx_min.py + tools/xmnpu_graph_compiler.py)
    only lowers P0_LOWERABLE_OPS (Add/Sub/Mul/Min/Max/Neg/Abs/Relu/Conv/
    QLinearConv/QuantizeLinear/DequantizeLinear/Gather/Slice/Identity).  Other
    IR v2 ops are valid for the IR but have no legacy lowering yet; this gate
    reports them before lowering instead of failing inside the old frontend.
    """
    if not isinstance(graph, Graph):
        raise TypeError(f"lowerable_diagnostics expects a Graph, got {type(graph).__name__}")
    diags: List[Diagnostic] = []
    for nd in graph.nodes:
        if not op_is_lowerable(nd.op):
            diags.append(Diagnostic(
                "E_LOWERING",
                f"op {nd.op!r} is valid IR v2 but has no legacy P0 lowering in xmnpu_onnx_min.py",
                node=nd.name or None,
                op=nd.op,
                hint="P0 lowerable ops: " + ", ".join(sorted(P0_LOWERABLE_OPS)),
            ))
    return diags


def assert_lowerable(graph: Graph) -> None:
    """Raise XmnpuError(E_LOWERING, diagnostics=...) if graph has non-lowerable ops."""
    diags = lowerable_diagnostics(graph)
    if diags:
        raise XmnpuError.from_diagnostics(
            diags,
            message=f"graph {graph.name!r} is not fully lowerable by the legacy P0 frontend ({len(diags)} unsupported node(s))",
        )


def to_legacy_ir(graph: Graph, *, onnx_source: Any = None,
                 input_hex: Optional[Dict[str, str]] = None) -> Dict[str, Any]:
    """Lower an IR v2 graph to the legacy P0 IR dict via tools/xmnpu_onnx_min.py.

    This is the bridge between the new frontend and the existing graph compiler:
    it gates on P0_LOWERABLE_OPS, then feeds the *original ONNX bytes* through
    the legacy hand-written parser/front-end with static input dims patched in
    from IR v2 shape inference.  Non-lowerable graphs raise E_LOWERING with the
    offending nodes in ``exc.diagnostics``.

    Parameters
    ----------
    graph : Graph
        Output of import_onnx()/OnnxImporter.
    onnx_source : path | bytes | None
        Original ONNX model.  Defaults to graph.metadata["source"]["path"].
    input_hex : dict | None
        Optional {input_name: hex_string} used by the legacy frontend for
        compile-time constant evaluation.
    """
    if not isinstance(graph, Graph):
        raise TypeError(f"to_legacy_ir expects a Graph, got {type(graph).__name__}")
    assert_lowerable(graph)
    raw: Optional[bytes] = None
    if onnx_source is not None:
        if isinstance(onnx_source, (bytes, bytearray, memoryview)):
            raw = bytes(onnx_source)
        elif isinstance(onnx_source, (str, os.PathLike)):
            path = os.fspath(onnx_source)
            try:
                with open(path, "rb") as f:
                    raw = f.read()
            except OSError as exc:
                raise XmnpuError("E_LOWERING", f"cannot read ONNX source {path!r}: {exc}") from exc
        else:
            raise TypeError(
                f"onnx_source must be a path, bytes or None, got {type(onnx_source).__name__}")
    else:
        src = (graph.metadata or {}).get("source") or {}
        path = src.get("path") if isinstance(src, dict) else None
        if isinstance(path, str) and path:
            try:
                with open(path, "rb") as f:
                    raw = f.read()
            except OSError:
                raw = None
        if raw is None:
            raise XmnpuError(
                "E_LOWERING",
                "to_legacy_ir needs the original ONNX bytes and graph metadata has no readable source path",
                hint="pass onnx_source=<path or raw bytes> to to_legacy_ir()",
            )
    in_n: Dict[str, int] = {}
    for name in graph.inputs:
        v = graph.value(name)
        in_n[name] = numel_of(v.shape)
    try:
        from xmnpu_onnx_min import Frontend, parse_model as legacy_parse_model
    except Exception as exc:
        raise XmnpuError(
            "E_LOWERING",
            f"cannot import legacy frontend tools/xmnpu_onnx_min.py: {type(exc).__name__}: {exc}",
            hint="put the tools/ directory on sys.path or call from a script inside tools/",
        ) from exc
    try:
        g = legacy_parse_model(raw)
    except (Exception, SystemExit) as exc:
        raise XmnpuError(
            "E_LOWERING",
            f"legacy hand-written ONNX parser rejected the model: {type(exc).__name__}: {exc}",
            hint="the legacy parser is more limited than IR v2; inspect the original ONNX model structure",
        ) from exc
    if not isinstance(g, dict):
        raise XmnpuError("E_LOWERING", "legacy ONNX parser returned an unexpected object")
    try:
        if not isinstance(g.get("input_dims"), dict):
            g["input_dims"] = {}
        for name in graph.inputs:
            v = graph.value(name)
            g["input_dims"][name] = list(v.shape)
    except Exception as exc:
        raise XmnpuError("E_LOWERING", f"cannot patch legacy input_dims: {type(exc).__name__}: {exc}") from exc
    try:
        fe = Frontend(g, in_n, dict(input_hex or {}))
        ir = fe.run()
    except XmnpuError:
        raise
    except (Exception, SystemExit) as exc:
        raise XmnpuError(
            "E_LOWERING",
            f"legacy P0 frontend rejected the graph: {exc}",
            hint="the legacy P0 frontend supports fewer shapes/dtypes/attrs than IR v2 (see notes/xmnpu-ir-v2.md)",
        ) from exc
    if not isinstance(ir, dict):
        raise XmnpuError("E_LOWERING", "legacy frontend returned an unexpected result type")
    return ir


IMPLEMENTED_OPS: frozenset = frozenset(
    op for op in IR_OPS if hasattr(OnnxImporter, f"_op_{op}")
)


def import_onnx(source: Any, *, shape: Any = None, default_batch: Optional[int] = None,
                default_dims: Any = None, fold_constants: bool = True,
                fold_max_elems: int = DEFAULT_FOLD_MAX_ELEMS,
                max_rank: int = MAX_RANK, max_numel: int = MAX_NUMEL,
                verify: bool = True, seed: int = 0) -> Graph:
    """Import an ONNX model (opset 13-17, static shapes) into an xmnpu IR v2 Graph.

    Parameters
    ----------
    source : str | PathLike | bytes | onnx.ModelProto
        Model file path, raw binary proto bytes, or a loaded ModelProto.
    shape : dict | str | None
        Static bindings for dynamic dims, e.g. {"x": [1, 3, 224, 224]} or
        "x=1x3x224x224" (multiple bindings separated by "," or ";").  A '?'
        (or None/-1) dim overrides with "unbound" and must then be supplied by
        default_batch/default_dims or fail with E_DYNAMIC_SHAPE.
    default_batch : int | None
        Bind any unbound symbolic dim named "batch" to this value.
    default_dims : dict | str | None
        Bind unbound symbolic dims by dim_param name, e.g. {"seq": 128}.
    fold_constants : bool
        Best-effort constant folding (default True).  Shape/ConstantOfShape are
        structural and always evaluated so static shape ops keep working when
        folding is disabled.
    fold_max_elems : int
        Per-node folding budget (sum of folded output elements).  Larger
        constant subgraphs are left unfolded (zero-initializer Conv weights
        with many params stay as initializers, never folded nodes).
    max_rank, max_numel : int
        Hard tensor limits (E_LIMIT when exceeded).
    verify : bool
        Run Graph.verify() before returning (recommended).
    seed : int
        Recorded in metadata (folding is deterministic regardless).

    Returns
    -------
    Graph
        Verified xmnpu IR v2 graph (SSA, static shapes, 3-D/2-D value names,
        metadata under graph.metadata).

    Raises
    ------
    XmnpuError
        Structured diagnostic (.code E_*, .node, .op, .hint, .diagnostics,
        .format(), .to_dict(), .to_json()).
    """
    imp = OnnxImporter(
        shape=shape, default_batch=default_batch, default_dims=default_dims,
        fold_constants=fold_constants, fold_max_elems=fold_max_elems,
        max_rank=max_rank, max_numel=max_numel, verify=verify, seed=seed,
    )
    return imp.import_source(source)


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Small standalone driver: ONNX -> IR v2 JSON (for debugging / CI)."""
    import argparse
    import sys

    ap = argparse.ArgumentParser(
        prog="xmnpu_onnx_importer.py",
        description="Import an ONNX model (opset 13-17, static shapes) into xmnpu IR v2 JSON.")
    ap.add_argument("--onnx", required=True, help="input .onnx model path")
    ap.add_argument("--out", help="write IR v2 JSON here (default: print summary only)")
    ap.add_argument("--shape", action="append", default=[], metavar="NAME=DX...",
                    help="static shape binding(s) for dynamic dims, e.g. --shape x=1x3x224x224 (may repeat)")
    ap.add_argument("--default-dims", action="append", default=[], metavar="SYM=INT",
                    help="bind unbound symbolic dims by name, e.g. --default-dims batch=1")
    ap.add_argument("--default-batch", type=int, default=None, help="bind dimension symbol 'batch'")
    ap.add_argument("--no-fold", action="store_true", help="disable constant folding (Shape stays structural)")
    ap.add_argument("--fold-max-elems", type=int, default=DEFAULT_FOLD_MAX_ELEMS,
                    help=f"constant folding budget per node (default {DEFAULT_FOLD_MAX_ELEMS})")
    ap.add_argument("--no-verify", action="store_true", help="skip Graph.verify() (not recommended)")
    ap.add_argument("--require-lowerable", action="store_true",
                    help="fail (E_LOWERING) when the graph has ops without legacy P0 lowering")
    args = ap.parse_args(argv)
    shape_arg: Any = None
    if args.shape:
        merged: Dict[str, Tuple[Optional[int], ...]] = {}
        for item in args.shape:
            part = parse_shape_spec(item)
            for k, v in part.items():
                if k in merged:
                    raise XmnpuError("E_SHAPE_INFER", f"duplicate --shape binding for {k!r}")
                merged[k] = v
        shape_arg = merged
    dims_arg: Any = None
    if args.default_dims:
        merged_d: Dict[str, int] = {}
        for item in args.default_dims:
            part = parse_default_dims(item)
            for k, v in part.items():
                merged_d[k] = v
        dims_arg = merged_d
    try:
        g = import_onnx(args.onnx, shape=shape_arg, default_batch=args.default_batch,
                        default_dims=dims_arg, fold_constants=not args.no_fold,
                        fold_max_elems=args.fold_max_elems, verify=not args.no_verify)
        if args.require_lowerable:
            assert_lowerable(g)
        if args.out:
            g.save(args.out)
        info = {
            "graph": g.name,
            "opset": g.opset,
            "inputs": [{k: x[k] for k in ("name", "dtype", "shape")} for x in g.metadata.get("inputs", [])],
            "outputs": [{k: x[k] for k in ("name", "dtype", "shape")} for x in g.metadata.get("outputs", [])],
            "nodes": len(g.nodes),
            "values": len(g.values),
            "constants": sum(1 for v in g.values.values() if v.const is not None),
            "fold": g.metadata.get("fold", {}),
            "out": args.out,
        }
        print(json.dumps(info, indent=2, ensure_ascii=False))
        return 0
    except XmnpuError as exc:
        print(exc.format(), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
