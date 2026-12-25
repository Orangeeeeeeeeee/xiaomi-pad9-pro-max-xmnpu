#!/usr/bin/env python3
"""xmnpu int8/u8 quantized graph lowering (task-79/83, kc-asm).

P1-d skeleton (Scheme A, 2026-12-22):
  * ``lower_int8_graph(graph, *, strict=True)`` lowers an imported quantized
    Graph IR v2 graph to the legacy xkg IR (f32 external IO, dense physical
    NHWC activations). All quantized nodes keep their exact ONNX /
    ReferenceEvaluator semantics as explicit semantic nodes
    (``qconv_i8``, ``qlinear_add_u8``, ``qgap_u8``, ``qlinear_matmul_u8``,
    ``maxpool_u8``, ``quant_u8_f32``, ``dequant_u8_f32``,
    ``reduce_mean_f32``); float channel-shuffle subgraphs are preserved as
    semantic layout nodes (``reshape_f32``, ``transpose_f32``, ``concat_f32``,
    ``split_f32``); the semantic IR stays the exact reference contract.
  * ``interpret_ir(ir, feeds)`` is an exact numpy reference interpreter of the
    emitted legacy IR (used for local-only golden comparison).
  * Offline compilation of the covered semantic subset is implemented in
    ``xmnpu_int8_ops.lower_graph``: per-tensor scalar QDQ plus qconv_i8 /
    qlinear_add_u8 / qlinear_matmul_u8 / qgap_u8 / reshape_f32 /
    transpose_f32 / concat_f32 / split_f32 (layout ops via existing LO
    helpers), maxpool_u8 (u8->Cp pad/dense/maxpool_f16/dense/quant, existing
    kernels) and reduce_mean_f32 (validated 49-plane sequential f32 sum +
    simple2 exact /N recipe) expand to existing GC primitives for the
    covered shapes (validated by GC.interpret vs ONNX golden for both
    mobilenetv2_int8 and shufflenetv2_int8).  Unsupported geometries and
    per-axis QDQ raise typed ``E_INT8_*`` diagnostics; no fake plan is ever
    emitted.  ``compile_node`` remains the per-node typed refusal for direct
    semantic node calls.
"""
from __future__ import annotations

from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

from xmnpu_lowering import LoweringResult, _err
from xmnpu_ir import XmnpuError
import xmnpu_kernels_elem as KE

try:  # ONNX reference convolution implementation (int32 im2col matmul)
    from onnx.reference.ops.op_conv import _conv_implementation
except Exception:  # pragma: no cover - import kept lazy-safe for analysis
    _conv_implementation = None

_NP = {
    "f32": np.float32, "f16": np.float16, "f64": np.float64,
    "u8": np.uint8, "i8": np.int8, "u16": np.uint16, "i16": np.int16,
    "i32": np.int32, "i64": np.int64, "bool": np.bool_,
}
_BYTES = {k: np.dtype(v).itemsize for k, v in _NP.items()}

# Dtype-neutral aliases accepted by the interpreter (task-114).  The lowering
# keeps emitting the historical ``*_f32`` names for compatibility with
# kc-ir/task-107; they are dtype-agnostic in the reference implementation.
_OP_ALIASES = {
    "quant_f32_q": "quant_u8_f32",
    "dequant_q_f32": "dequant_u8_f32",
    "reshape": "reshape_f32",
    "transpose": "transpose_f32",
    "concat": "concat_f32",
    "split": "split_f32",
    "reduce_mean": "reduce_mean_f32",
    "maxpool": "maxpool_u8",
}


def _rt_err(code: str, msg: str, nd: Dict[str, Any], hint: str = None) -> XmnpuError:
    return XmnpuError(code, msg, node=str(nd.get("name") or nd.get("out") or ""),
                      op=str(nd.get("op", "")), hint=hint)


def _canonical_op(op: str) -> str:
    return _OP_ALIASES.get(op, op)


def _axis_param(param: Any, shape: Sequence[int], axis: int, nd: Dict[str, Any],
                what: str) -> np.ndarray:
    """Broadcast a per-tensor / 1-D per-axis Q/DQ parameter (strict checks)."""
    p = np.asarray(param)
    r = len(shape)
    ax = int(axis)
    if r > 0:
        if ax < -r or ax >= r:
            raise _rt_err("E_INT8_RUNTIME",
                          "%s axis %d out of range for rank %d" % (what, ax, r), nd)
        ax %= r
    if p.size == 1:
        return p.reshape(())
    if p.ndim != 1:
        raise _rt_err("E_INT8_RUNTIME",
                      "%s must be scalar or 1-D per-axis, got shape %r" % (what, p.shape),
                      nd)
    if r == 0:
        raise _rt_err("E_INT8_RUNTIME", "%s per-axis param on scalar input" % what, nd)
    if p.shape[0] != int(shape[ax]):
        raise _rt_err("E_INT8_RUNTIME",
                      "%s length %d != input dim %d at axis %d"
                      % (what, p.shape[0], int(shape[ax]), ax), nd)
    sh = [1] * r
    sh[ax] = p.size
    return p.reshape(sh)


def quantize_linear_ref(x: np.ndarray, scale: Any, zero_point: Any, axis: int = 0,
                        out_dtype: Any = np.uint8, nd: Dict[str, Any] = None) -> np.ndarray:
    """Exact ONNX ReferenceEvaluator QuantizeLinear (f32 in -> u8/i8 out).

    Formula: ``clip(rint(x / scale) + zp, qmin, qmax)`` in float32, preserving
    the exact arithmetic used by the model interpreter (np.rint = ties-to-even).
    """
    nd = nd or {"op": "quant_u8_f32", "out": "?"}
    x = np.asarray(x, dtype=np.float32)
    sc = np.asarray(scale, dtype=np.float32)
    zpi = np.asarray(zero_point)
    if sc.size == 1 and float(sc.reshape(())) <= 0.0:
        raise _rt_err("E_INT8_RUNTIME", "quantize scale must be > 0", nd)
    if sc.ndim == 1 and not np.all(sc > 0):
        raise _rt_err("E_INT8_RUNTIME", "quantize per-axis scale must be > 0", nd)
    if zpi.dtype not in (np.dtype(np.uint8), np.dtype(np.int8),
                         np.dtype(np.int32), np.dtype(np.int64)):
        raise _rt_err("E_INT8_RUNTIME", "quantize zero_point dtype %s unsupported" % zpi.dtype, nd)
    dt = np.dtype(out_dtype)
    if dt not in (np.dtype(np.uint8), np.dtype(np.int8)):
        raise _rt_err("E_INT8_RUNTIME", "quantize out_dtype %s unsupported" % dt, nd)
    scb = _axis_param(sc, x.shape, axis, nd, "scale")
    zpb = _axis_param(zpi, x.shape, axis, nd, "zero_point")
    with np.errstate(over="ignore"):
        q = x / scb
    qi = np.rint(q).astype(np.int32)
    qi = qi + zpb.astype(np.int32)
    lo, hi = (0, 255) if dt == np.uint8 else (-128, 127)
    return np.clip(qi, lo, hi).astype(dt)


def dequantize_linear_ref(x: np.ndarray, scale: Any, zero_point: Any,
                          axis: int = 0, nd: Dict[str, Any] = None) -> np.ndarray:
    """Exact ONNX ReferenceEvaluator DequantizeLinear (u8/i8 in -> f32 out)."""
    nd = nd or {"op": "dequant_u8_f32", "out": "?"}
    x = np.asarray(x)
    if x.dtype not in (np.dtype(np.uint8), np.dtype(np.int8)):
        raise _rt_err("E_INT8_RUNTIME", "dequantize input dtype %s unsupported" % x.dtype, nd)
    sc = np.asarray(scale, dtype=np.float32)
    zpi = np.asarray(zero_point)
    if sc.size == 1 and float(sc.reshape(())) <= 0.0:
        raise _rt_err("E_INT8_RUNTIME", "dequantize scale must be > 0", nd)
    scb = _axis_param(sc, x.shape, axis, nd, "scale")
    zpb = _axis_param(zpi, x.shape, axis, nd, "zero_point")
    dx = x.astype(np.float32) - zpb.astype(np.float32)
    return (dx * scb).astype(np.float32)


def _san(name: str) -> str:
    s = "".join(c if (c.isalnum() or c == "_") else "_" for c in str(name))
    return s or "x"


def _layout_of(shape: Sequence[int]) -> str:
    n = len(shape)
    if n == 4:
        return "NHWC"
    if n == 2:
        return "NC"
    return "logical"


def _phys_shape(shape: Sequence[int], layout: str) -> List[int]:
    sh = [int(x) for x in shape]
    if layout == "NHWC" and len(sh) == 4:
        return [sh[0], sh[2], sh[3], sh[1]]
    return sh


def _to_logical(arr: np.ndarray, meta: Dict[str, Any]) -> np.ndarray:
    if meta.get("layout") == "NHWC" and len(meta.get("shape", ())) == 4:
        return np.transpose(arr, (0, 3, 1, 2))
    return arr


def _to_physical(arr: np.ndarray, meta: Dict[str, Any]) -> np.ndarray:
    if meta.get("layout") == "NHWC" and len(meta.get("shape", ())) == 4:
        return np.ascontiguousarray(np.transpose(arr, (0, 2, 3, 1)))
    return arr


def _arr_from_hex(hexstr: str, dtype: str, shape: Sequence[int]) -> np.ndarray:
    raw = bytes.fromhex(hexstr)
    a = np.frombuffer(raw, dtype=np.dtype(_NP[dtype]).newbyteorder("<"))
    return a.reshape(tuple(int(x) for x in shape)).astype(_NP[dtype], copy=True)


def _meta_nbytes(meta: Dict[str, Any]) -> int:
    shape = meta.get("physical_shape", meta.get("shape", []))
    n = 1
    for d in shape:
        n *= int(d)
    return n * _BYTES[meta["dtype"]]


def _read_bytes(env: Dict[str, np.ndarray], name: str) -> bytes:
    return np.ascontiguousarray(env[name]).tobytes()


def _write_bytes(env: Dict[str, np.ndarray], name: str, raw: bytes,
                 meta: Dict[str, Any]) -> None:
    """Store raw physical bytes into ``env[name]`` using the buffer meta."""
    shape = [int(x) for x in meta.get("physical_shape", meta.get("shape", []))]
    n = _meta_nbytes(meta)
    raw = bytes(raw[:n]).ljust(n, b"\x00")
    arr = np.frombuffer(raw, dtype=np.dtype(_NP[meta["dtype"]]).newbyteorder("<"))
    env[name] = arr.reshape(shape).astype(_NP[meta["dtype"]], copy=True)


def _native_scalar_param(v: Any, kind: str):
    """Return a scalar f32 scale or integer zero_point, else None (fallback)."""
    if v is None or not getattr(v, "is_const", False):
        return None
    if int(np.prod(v.shape)) != 1:
        return None
    dt = str(v.dtype)
    if kind == "scale":
        if dt != "f32":
            return None
        arr = np.frombuffer(bytes(v.const), dtype="<f4")
        if arr.size != 1:
            return None
        val = float(arr[0])
        if not np.isfinite(val) or val <= 0.0:
            return None
        return np.float32(val)
    if dt not in ("u8", "i8", "i32", "i64"):
        return None
    arr = np.frombuffer(bytes(v.const), dtype=np.dtype(_NP[dt]).newbyteorder("<"))
    if arr.size != 1:
        return None
    return int(arr[0])


def _ir_scalar_param(meta: Any, kind: str):
    """Same contract as ``_native_scalar_param`` for an IR buffer meta."""
    if not isinstance(meta, dict) or meta.get("role") != "const":
        return None
    init = str(meta.get("init", ""))
    if not init.startswith("hex:"):
        return None
    shape = meta.get("shape") or []
    if shape and int(np.prod([int(x) for x in shape])) != 1:
        return None
    dt = str(meta.get("dtype"))
    try:
        raw = bytes.fromhex(init[4:])
    except ValueError:
        return None
    if kind == "scale":
        if dt != "f32" or len(raw) != 4:
            return None
        val = float(np.frombuffer(raw, dtype="<f4")[0])
        if not np.isfinite(val) or val <= 0.0:
            return None
        return float(np.float32(val))
    if dt not in ("u8", "i8", "i32", "i64"):
        return None
    width = {"i8": 1, "u8": 1, "i32": 4, "i64": 8}[dt]
    if len(raw) != width:
        return None
    arr = np.frombuffer(raw, dtype=np.dtype(_NP[dt]).newbyteorder("<"))
    return int(arr[0])


def lower_native_qdq(ir: Dict[str, Any], use_dd: bool = True, **kw: Any) -> int:
    """Rewrite per-tensor scalar f32 QDQ semantic nodes to native GC nodes.

    ``lower_int8_graph`` deliberately keeps the pure semantic IR (exact numpy
    reference, stable schema).  Compilation applies this opt-in pass to the
    IR before ``xmnpu_graph_compiler.compile_graph``:

    * QuantizeLinear -> elem_affine_f32 (hi/lo reciprocal split) + quant_u8/i8
      + copy2d trim (exact n output elements).
    * DequantizeLinear -> dense_u8/i8_f32 + optional zp subtract + scale
      multiply + copy2d trim.

    Nodes that do not match the native contract (per-axis scales, non-f32
    scale, non-const scale/zp, mismatched dtypes/shapes) stay semantic and
    hit the typed ``E_INT8_QDQ_UNSUPPORTED`` refusal in
    ``xmnpu_int8_ops.lower_graph`` (or ``E_INT8_COMPILE_NOTIMPL`` when a
    semantic node is passed to ``compile_node`` directly).

    Mutates ``ir`` in place and returns the number of semantic nodes
    converted.  Buffer naming is deterministic.
    """
    approx = bool(kw.get("approx", False) or kw.get("approximate", False)
                  or kw.get("use_approx", False))
    strict_dd = bool(kw.get("strict_dd", True))
    quant_mode = kw.get("quant_mode", None)
    if quant_mode is None:
        if approx or not use_dd or not strict_dd:
            quant_mode = "approx"
        else:
            quant_mode = "dd"
    try:
        import xmnpu_int8_quant_dd as _QDD
    except Exception:
        _QDD = None
    buffers = ir.get("buffers") or {}
    nodes = ir.get("nodes") or []
    used = set(buffers)

    def uniq(base: str) -> str:
        if base not in used:
            used.add(base)
            return base
        i = 1
        while "%s_%d" % (base, i) in used:
            i += 1
        name = "%s_%d" % (base, i)
        used.add(name)
        return name

    def add_flat(name: str, dtype: str, nelems: int) -> None:
        buffers[name] = {
            "dtype": dtype, "shape": [int(nelems)],
            "physical_shape": [int(nelems)], "layout": "logical",
            "role": "value", "logical_name": name,
        }

    def make(op: str, ins, out: str, **kw: Any) -> Dict[str, Any]:
        node = {"op": op, "name": "", "in": list(ins), "out": out}
        node.update(kw)
        return node

    out_nodes: List[Dict[str, Any]] = []
    converted = 0
    for nd in nodes:
        op = nd.get("op")
        if op not in ("quant_u8_f32", "dequant_u8_f32"):
            out_nodes.append(nd)
            continue
        ins = nd.get("in") or []
        out = nd.get("out")
        attrs = nd.get("attrs") or {}
        if len(ins) != 3 or not out or out not in buffers:
            out_nodes.append(nd)
            continue
        mx = buffers.get(ins[0]); mo = buffers.get(out)
        if not isinstance(mx, dict) or not isinstance(mo, dict):
            out_nodes.append(nd)
            continue
        scale = _ir_scalar_param(buffers.get(ins[1]), "scale")
        zp = _ir_scalar_param(buffers.get(ins[2]), "zero_point")
        if scale is None or zp is None:
            out_nodes.append(nd)
            continue
        in_dt = str(mx.get("dtype"))
        out_dt = str(mo.get("dtype"))
        xshape = attrs.get("in_shape") or mx.get("shape") or []
        n = int(np.prod([int(x) for x in xshape])) if xshape else 1
        oshape = mo.get("shape") or []
        n_out = int(np.prod([int(x) for x in oshape])) if oshape else n
        if n <= 0 or n_out != n:
            out_nodes.append(nd)
            continue
        N = ((n + 511) // 512) * 512

        if op == "quant_u8_f32":
            zp_meta = buffers.get(ins[2]) or {}
            if not (in_dt == "f32" and out_dt in ("u8", "i8")
                    and str(zp_meta.get("dtype")) == out_dt):
                out_nodes.append(nd)
                continue
            if (quant_mode == "dd" and out_dt == "u8" and _QDD is not None):
                xb = ins[0]
                ih, il = _QDD.inv2(scale)
                zp_buf = uniq("q_%s_zp" % out)
                add_flat(zp_buf, "f32", N)
                zp_arr = np.full(N, np.float32(zp), dtype=np.float32)
                buffers[zp_buf]["init"] = "hex:" + np.ascontiguousarray(zp_arr).tobytes().hex()
                ir.setdefault("inputs", []).append({
                    "name": zp_buf, "bytes": N * 4,
                    "init": buffers[zp_buf]["init"],
                })
                qb = uniq("q_%s_dd" % out)
                add_flat(qb, out_dt, N)
                out_nodes.append(make("quant_dd_u8", [xb, zp_buf], qb,
                                      len=N, scale=float(scale), zp=int(zp),
                                      ih_bits=int(_QDD.f32_bits(ih)),
                                      il_bits=int(_QDD.f32_bits(il))))
                for s0 in range(0, n, 60000):
                    rows = min(60000, n - s0)
                    out_nodes.append(make("copy2d", [qb], out, dtype="u8",
                                          src_off=s0, dst_off=s0, rows=rows,
                                          copy=1, src_row=1, dst_row=1))
                converted += 1
                continue
            xb = ins[0]
            inv64 = 1.0 / float(scale)
            ih = np.float32(inv64)
            il = np.float32(inv64 - float(ih))
            lo, hi = (0.0, 255.0) if out_dt == "u8" else (-128.0, 127.0)
            eb = uniq("q_%s_f32" % out)
            qb = uniq("q_%s_q" % out)
            add_flat(eb, "f32", N)
            add_flat(qb, out_dt, N * 4)
            out_nodes.append(make("elem_affine_f32", [xb, xb], eb,
                                  ka=float(ih), kb=float(il), bias=float(zp),
                                  lo=lo, hi=hi, len=N))
            out_nodes.append(make("quant_u8" if out_dt == "u8" else "quant_i8",
                                  [eb], qb, len=N))
            for s0 in range(0, n, 60000):
                rows = min(60000, n - s0)
                out_nodes.append(make("copy2d", [qb], out, dtype="u8",
                                      src_off=4 * s0, dst_off=s0, rows=rows,
                                      copy=1, src_row=4, dst_row=1))
            converted += 1
            continue

        # dequant_u8_f32
        zp_meta = buffers.get(ins[2]) or {}
        if not (in_dt in ("u8", "i8") and out_dt == "f32"
                and str(zp_meta.get("dtype")) == in_dt):
            out_nodes.append(nd)
            continue
        xb = ins[0]
        db = uniq("dq_%s_dense" % out)
        add_flat(db, "f32", N)
        out_nodes.append(make(
            "dense_u8_f32" if in_dt == "u8" else "dense_i8_f32",
            [xb], db, len=N))
        cur = db
        if zp != 0:
            sb = uniq("dq_%s_sub" % out)
            add_flat(sb, "f32", N)
            out_nodes.append(make("elem_affine_f32", [cur], sb, ka=1.0, kb=0.0,
                                  bias=-float(zp), lo=float("-inf"),
                                  hi=float("inf"), len=N))
            cur = sb
        fb = uniq("dq_%s_f32" % out)
        add_flat(fb, "f32", N)
        out_nodes.append(make("elem_affine_f32", [cur], fb,
                              ka=float(scale), kb=0.0, bias=0.0,
                              lo=float("-inf"), hi=float("inf"), len=N))
        for s0 in range(0, n, 60000):
            rows = min(60000, n - s0)
            out_nodes.append(make("copy2d", [fb], out, dtype="f32",
                                  src_off=s0, dst_off=s0, rows=rows,
                                  copy=1, src_row=1, dst_row=1))
        converted += 1

    if converted:
        ir["nodes"] = out_nodes
    return converted


def _native_elem_ref(nd: Dict[str, Any], raw_a: bytes,
                     raw_b: bytes = None) -> bytes:
    """Reference for native ``elem_affine_f32`` / ``elem_mul_f32`` nodes.

    Matches xmnpu_graph_compiler.elem_ref (same constant f32 canonicalisation
    via xmnpu_kernels_elem.norm_cfg and the exact rounding order).
    """
    L = int(nd.get("len", 512))
    R = max(1, (L + 511) // 512)
    N = R * 512
    mode = "mul" if nd.get("op") == "elem_mul_f32" else "affine"
    cfg = KE.norm_cfg(nd.get("ka", 1.0), nd.get("kb", 0.0), nd.get("bias", 0.0),
                      nd.get("lo", float("-inf")), nd.get("hi", float("inf")),
                      mode=mode)
    f = lambda k: np.float32(KE.bits_f32(cfg[k]))
    a = np.frombuffer(bytes(raw_a)[:N * 4].ljust(N * 4, b"\x00"), dtype="<f4")
    if raw_b is None:
        b = np.zeros(N, dtype=np.float32)
    else:
        b = np.frombuffer(bytes(raw_b)[:N * 4].ljust(N * 4, b"\x00"), dtype="<f4")
    if mode == "mul":
        s = (a * b).astype(np.float32) + f("bias")
    else:
        t1 = (a * f("ka")).astype(np.float32)
        t2 = (b * f("kb")).astype(np.float32)
        s = (t1 + t2).astype(np.float32) + f("bias")
    y = np.minimum(np.maximum(s, f("lo")), f("hi")).astype("<f4")
    return y.tobytes()


def _broadcast_axis(param: np.ndarray, shape: Tuple[int, ...], axis: int) -> np.ndarray:
    p = np.asarray(param)
    if p.size == 1:
        return p.reshape(())
    sh = [1] * len(shape)
    sh[int(axis) % len(shape)] = p.size
    return p.reshape(sh)


def _maxpool2d(x: np.ndarray, kh: int, kw: int, pads: Sequence[int],
               strides: Sequence[int], dilations: Sequence[int],
               ceil_mode: int = 0) -> np.ndarray:
    n, c, h, w = x.shape
    pt, pl, pb, pr = [int(v) for v in pads]
    sh, sw = [int(v) for v in strides]
    dh, dw = [int(v) for v in dilations]
    if ceil_mode:
        oh = int(np.ceil((h + pt + pb - dh * (kh - 1) - 1) / sh)) + 1
        ow = int(np.ceil((w + pl + pr - dw * (kw - 1) - 1) / sw)) + 1
    else:
        oh = (h + pt + pb - dh * (kh - 1) - 1) // sh + 1
        ow = (w + pl + pr - dw * (kw - 1) - 1) // sw + 1
    # max pooling pads with the minimum representable value (0 for u8)
    padval = 0 if x.dtype == np.uint8 else int(np.iinfo(x.dtype).min)
    xp = np.pad(x, ((0, 0), (0, 0), (max(pt, 0), max(pb, 0)), (max(pl, 0), max(pr, 0))),
                mode="constant", constant_values=padval)
    out = np.full((n, c, oh, ow), padval, dtype=x.dtype)
    for i in range(oh):
        for j in range(ow):
            y0 = i * sh
            x0 = j * sw
            # last partial window in ceil_mode may extend beyond padded input
            acc = None
            for ky in range(kh):
                yy = y0 + ky * dh
                if yy >= xp.shape[2]:
                    continue
                for kx in range(kw):
                    xx = x0 + kx * dw
                    if xx >= xp.shape[3]:
                        continue
                    v = xp[:, :, yy, xx]
                    acc = v.copy() if acc is None else np.maximum(acc, v)
            if acc is not None:
                out[:, :, i, j] = acc
    return out


def _ref_qconv(x, w, b, xs, xzp, ws, wzp, ys, yzp, attrs, out_dtype):
    """Exact ONNX ReferenceEvaluator QLinearConv semantics (op_qlinear_conv.py)."""
    if _conv_implementation is None:
        raise RuntimeError("onnx.reference is required for QLinearConv reference")
    X = x.astype(np.int32)
    if xzp is not None:
        X = X - xzp
    W = w.astype(np.int32)
    if wzp is not None:
        if len(wzp.shape) == 1 and wzp.shape[0] == W.shape[0]:
            W = W - wzp.reshape((wzp.shape[0],) + (1,) * (len(W.shape) - 1))
        else:
            W = W - wzp
    auto_pad = attrs.get("auto_pad") or "NOTSET"
    dilations = list(attrs.get("dilations") or [1, 1])
    group = int(attrs.get("group", 1))
    kernel_shape = list(attrs.get("kernel_shape") or w.shape[2:])
    pads = list(attrs.get("pads") or [0, 0, 0, 0])
    strides = list(attrs.get("strides") or [1, 1])
    res = _conv_implementation(X, W, b, auto_pad, dilations, group,
                               kernel_shape, pads, strides).astype(np.int32)
    ws_a = ws
    if np.size(ws_a) > 1:
        ws_a = np.expand_dims(ws_a, (0, 2, 3))
    R = res * (xs * ws_a / ys)
    if yzp is not None:
        R = R + yzp
    if out_dtype == np.int8:
        R = np.clip(R, -128, 127)
    else:
        R = np.clip(R, 0, 255)
    return np.round(R).astype(out_dtype)


def _exec_node(nd: Dict[str, Any], env: Dict[str, np.ndarray],
               metas: Dict[str, Dict[str, Any]]) -> None:
    op = _canonical_op(nd["op"])
    ins = [b for b in nd.get("in", [])]
    out = nd.get("out")
    outs = nd.get("outs") or ([out] if out is not None else [])

    def A(buf: str) -> np.ndarray:
        return env[buf]

    def L(buf: str) -> np.ndarray:
        return _to_logical(env[buf], metas[buf])

    def put(buf: str, y_logical: np.ndarray) -> None:
        env[buf] = _to_physical(y_logical, metas[buf])

    attrs = nd.get("attrs", {})

    # Native GC primitives emitted by the QDQ slice (no semantic round trip).
    if op in ("elem_affine_f32", "elem_mul_f32"):
        raw_a = _read_bytes(env, ins[0])
        raw_b = _read_bytes(env, ins[1]) if len(ins) > 1 and ins[1] else None
        _write_bytes(env, out, _native_elem_ref(nd, raw_a, raw_b), metas[out])
        return

    if op in ("dense_u8_f32", "dense_i8_f32"):
        L = int(nd.get("len", 512))
        R = max(1, (L + 511) // 512)
        N = R * 512
        raw = _read_bytes(env, ins[0])[:N].ljust(N, b"\x00")
        dt = np.uint8 if op == "dense_u8_f32" else np.int8
        y = np.frombuffer(raw, dtype=dt).astype(np.float32)
        _write_bytes(env, out, y.tobytes(), metas[out])
        return

    if op in ("quant_u8", "quant_i8"):
        L = int(nd.get("len", 512))
        R = max(1, (L + 511) // 512)
        N = R * 512
        raw = _read_bytes(env, ins[0])[:N * 4].ljust(N * 4, b"\x00")
        a = np.frombuffer(raw, dtype="<f4")
        lo, hi = (0.0, 255.0) if op == "quant_u8" else (-128.0, 127.0)
        r = np.clip(np.rint(a.astype(np.float64)), lo, hi).astype(np.int64)
        o = np.zeros(N * 4, dtype=np.uint8)
        o[0::4] = r.astype(np.uint8)
        _write_bytes(env, out, o.tobytes(), metas[out])
        return

    if op == "copy2d":
        dt = nd.get("dtype", "u8")
        dt = "u8" if dt in ("i8", "u8") else dt
        elem = 2 if dt == "f16" else (4 if dt == "f32" else 1)
        src = _read_bytes(env, ins[0])
        if out in env:
            dst = bytearray(_read_bytes(env, out))
        else:
            dst = bytearray(_meta_nbytes(metas[out]))
        src_off = int(nd.get("src_off", 0))
        dst_off = int(nd.get("dst_off", 0))
        rows = int(nd.get("rows", 1))
        copy = int(nd.get("copy", 0))
        src_row = int(nd.get("src_row", copy))
        dst_row = int(nd.get("dst_row", copy))
        if copy <= 0 or rows < 1 or src_off < 0 or dst_off < 0 or src_row < 0 or dst_row < 0:
            raise _rt_err("E_INT8_RUNTIME", "copy2d: bad geometry", nd)
        n = copy * elem
        for r in range(rows):
            so = (src_off + r * src_row) * elem
            do = (dst_off + r * dst_row) * elem
            if so + n > len(src):
                raise _rt_err("E_INT8_RUNTIME",
                              "copy2d: src row %d out of bounds" % r, nd)
            if do + n > len(dst):
                dst.extend(b"\x00" * (do + n - len(dst)))
            dst[do:do + n] = src[so:so + n]
        _write_bytes(env, out, bytes(dst), metas[out])
        return

    if op == "quant_u8_f32":
        axis = int(attrs.get("axis", 1))
        y = quantize_linear_ref(L(ins[0]), A(ins[1]), A(ins[2]), axis=axis,
                               out_dtype=_NP[metas[outs[0]]["dtype"]], nd=nd)
        put(outs[0], y)
        return

    if op == "dequant_u8_f32":
        axis = int(attrs.get("axis", 1))
        y = dequantize_linear_ref(L(ins[0]), A(ins[1]), A(ins[2]), axis=axis, nd=nd)
        put(outs[0], y)
        return

    if op == "qconv_i8":
        x = L(ins[0])
        xs, xzp = A(ins[1]), A(ins[2])
        w = A(ins[3])
        ws, wzp, ys, yzp = A(ins[4]), A(ins[5]), A(ins[6]), A(ins[7])
        b = None
        if len(ins) > 8 and ins[8]:
            b = A(ins[8])
        odt = _NP[metas[outs[0]]["dtype"]]
        y = _ref_qconv(x, w, b, xs, xzp, ws, wzp, ys, yzp, attrs, odt)
        put(outs[0], y)
        return

    if op == "qlinear_add_u8":
        # elementwise (physical layout aligns channel last for scales)
        a, b = A(ins[0]), A(ins[3])
        azp, bzp = np.asarray(A(ins[2]), dtype=np.int64), np.asarray(A(ins[5]), dtype=np.int64)
        asc, bsc = np.asarray(A(ins[1]), dtype=np.float64), np.asarray(A(ins[4]), dtype=np.float64)
        csc, czp = np.asarray(A(ins[6]), dtype=np.float64), np.asarray(A(ins[7]), dtype=np.float64)
        a64 = a.astype(np.int64) - azp
        b64 = b.astype(np.int64) - bzp
        r = (a64.astype(np.float64) * asc + b64.astype(np.float64) * bsc)
        r = r / csc + czp
        r = np.rint(r)
        dt = _NP[metas[outs[0]]["dtype"]]
        lo, hi = (0, 255) if dt == np.uint8 else (-128, 127)
        env[outs[0]] = np.clip(r, lo, hi).astype(dt)
        return

    if op == "qgap_u8":
        x = L(ins[0])
        xf = ((x.astype(np.float64) - np.asarray(A(ins[2]), dtype=np.float64))
              * np.asarray(A(ins[1]), dtype=np.float64))
        cl = int(attrs.get("channels_last", 0) or 0)
        axes = tuple(range(1, xf.ndim - 1)) if cl else tuple(range(2, xf.ndim))
        yf = xf.mean(axis=axes, keepdims=True)
        r = yf / np.asarray(A(ins[3]), dtype=np.float64) + np.asarray(A(ins[4]), dtype=np.float64)
        r = np.rint(r)
        dt = _NP[metas[outs[0]]["dtype"]]
        lo, hi = (0, 255) if dt == np.uint8 else (-128, 127)
        put(outs[0], np.clip(r, lo, hi).astype(dt))
        return

    if op == "qlinear_matmul_u8":
        a, b = A(ins[0]), A(ins[3])
        A32 = a.astype(np.int32)
        if ins[2]:
            A32 = A32 - A(ins[2]).astype(np.int32)
        B32 = b.astype(np.int32)
        if ins[5]:
            B32 = B32 - A(ins[5]).astype(np.int32)
        C = np.matmul(A32, B32)
        D = np.rint(C * (np.asarray(A(ins[1]), dtype=np.float32) *
                         np.asarray(A(ins[4]), dtype=np.float32) /
                         np.asarray(A(ins[6]), dtype=np.float32)))
        if ins[7]:
            D = D + A(ins[7])
            dt = A(ins[7]).dtype
        else:
            dt = a.dtype
        qmin, qmax = np.iinfo(dt).min, np.iinfo(dt).max
        env[outs[0]] = np.clip(D, qmin, qmax).astype(dt)
        return

    if op == "maxpool_u8":
        x = L(ins[0])
        ks = attrs.get("kernel_shape")
        if not ks or len(ks) != 2:
            raise _rt_err("E_INT8_RUNTIME", "maxpool requires 2-D kernel_shape", nd)
        pads = list(attrs.get("pads") or [0, 0, 0, 0])
        strides = list(attrs.get("strides") or [1, 1])
        dil = list(attrs.get("dilations") or [1, 1])
        if len(pads) not in (0, 4) or len(strides) != 2 or len(dil) != 2:
            raise _rt_err("E_INT8_RUNTIME", "maxpool pads/strides/dilations rank mismatch", nd)
        if any(int(v) < 0 for v in pads):
            raise _rt_err("E_INT8_RUNTIME", "maxpool negative pads unsupported", nd)
        if any(int(v) <= 0 for v in strides) or any(int(v) <= 0 for v in dil):
            raise _rt_err("E_INT8_RUNTIME", "maxpool strides/dilations must be > 0", nd)
        if str(attrs.get("auto_pad", "NOTSET") or "NOTSET") not in ("NOTSET", ""):
            raise _rt_err("E_INT8_RUNTIME", "maxpool auto_pad != NOTSET unsupported", nd)
        y = _maxpool2d(x, int(ks[0]), int(ks[1]), pads, strides, dil,
                       int(attrs.get("ceil_mode", 0) or 0))
        put(outs[0], y)
        return

    if op == "reduce_mean_f32":
        x = L(ins[0])
        axes = attrs.get("axes")
        if axes is None or not axes:
            axes_t = None
        else:
            axes_t = tuple(int(a) for a in axes)
            for a in axes_t:
                if a < -x.ndim or a >= x.ndim:
                    raise _rt_err("E_INT8_RUNTIME",
                                  "reduce_mean axis %d out of range for rank %d" % (a, x.ndim), nd)
        y = np.mean(x, axis=axes_t, keepdims=bool(attrs.get("keepdims", 1)))
        put(outs[0], np.asarray(y, dtype=np.float32))
        return

    if op == "reshape_f32":
        x = L(ins[0])
        out_shape = tuple(int(v) for v in metas[outs[0]]["shape"])
        if int(np.prod(x.shape)) != int(np.prod(out_shape)):
            raise _rt_err("E_INT8_RUNTIME",
                          "reshape element count mismatch: %r -> %r" % (x.shape, out_shape), nd)
        y = x.reshape(out_shape)
        put(outs[0], y)
        return

    if op == "transpose_f32":
        x = L(ins[0])
        perm = tuple(int(p) for p in attrs.get("perm", ()))
        if sorted(perm) != list(range(x.ndim)) or len(perm) != x.ndim:
            raise _rt_err("E_INT8_RUNTIME",
                          "transpose perm %r is not a permutation of rank %d" % (perm, x.ndim), nd)
        y = np.transpose(x, perm)
        put(outs[0], y)
        return

    if op == "concat_f32":
        xs = [L(b) for b in ins]
        r = xs[0].ndim
        axis = int(attrs.get("axis", 0))
        if axis < -r or axis >= r:
            raise _rt_err("E_INT8_RUNTIME", "concat axis %d out of range for rank %d" % (axis, r), nd)
        axis %= r
        if any(x.ndim != r or x.dtype != xs[0].dtype for x in xs):
            raise _rt_err("E_INT8_RUNTIME", "concat rank/dtype mismatch", nd)
        for x in xs[1:]:
            if any(int(a) != int(b) for i, (a, b) in enumerate(zip(x.shape, xs[0].shape)) if i != axis):
                raise _rt_err("E_INT8_RUNTIME", "concat non-axis dims mismatch %r" % (x.shape,), nd)
        y = np.concatenate(xs, axis=axis)
        put(outs[0], y)
        return

    if op == "split_f32":
        x = L(ins[0])
        axis = int(attrs["axis"])
        r = x.ndim
        if axis < -r or axis >= r:
            raise _rt_err("E_INT8_RUNTIME", "split axis %d out of range for rank %d" % (axis, r), nd)
        axis %= r
        split = attrs.get("split")
        if split:
            split = [int(s) for s in split]
            if len(split) != len(outs):
                raise _rt_err("E_INT8_RUNTIME",
                              "split lengths %d != outputs %d" % (len(split), len(outs)), nd)
            if sum(split) != int(x.shape[axis]):
                raise _rt_err("E_INT8_RUNTIME",
                              "split sum %d != dim %d at axis %d" % (sum(split), int(x.shape[axis]), axis), nd)
            idx = [0]
            for s in split:
                idx.append(idx[-1] + s)
            for k, ob in enumerate(outs):
                put(ob, np.take(x, range(idx[k], idx[k + 1]), axis=axis))
        else:
            if int(x.shape[axis]) % len(outs) != 0:
                raise _rt_err("E_INT8_RUNTIME",
                              "equal split of dim %d into %d outputs" % (int(x.shape[axis]), len(outs)), nd)
            parts = np.split(x, len(outs), axis=axis)
            for k, ob in enumerate(outs):
                put(ob, parts[k])
        return

    raise RuntimeError("xmnpu_onnx_int8: interpreter op %r not implemented" % op)


def interpret_buffers(ir: Dict[str, Any], env: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    """Run legacy IR on physical buffer arrays (mostly for tests/hooks)."""
    metas = ir["buffers"]
    for nd in ir["nodes"]:
        _exec_node(nd, env, metas)
    return env


def interpret_ir(ir: Dict[str, Any], feeds: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    """Exact numpy interpreter. ``feeds`` are logical (NCHW/NC) f32 arrays."""
    metas = ir["buffers"]
    env: Dict[str, np.ndarray] = {}
    for name, meta in metas.items():
        init = meta.get("init")
        if init and str(init).startswith("hex:"):
            env[name] = _arr_from_hex(str(init)[4:], meta["dtype"], meta["shape"])
        elif meta.get("role") == "input":
            ln = meta["logical_name"]
            if ln not in feeds:
                raise KeyError("missing feed %r" % ln)
            arr = np.asarray(feeds[ln], dtype=_NP[meta["dtype"]])
            env[name] = _to_physical(arr, meta)
    for nd in ir["nodes"]:
        _exec_node(nd, env, metas)
    out: Dict[str, np.ndarray] = {}
    for b in ir["outputs"]:
        meta = metas[b]
        out[meta.get("logical_name", b)] = np.asarray(_to_logical(env[b], meta))
    return out


def _const_meta(v: Any, buf: str) -> Dict[str, Any]:
    return {"dtype": v.dtype, "shape": list(v.shape), "layout": "logical",
            "init": "hex:" + bytes(v.const).hex(), "role": "const"}


def lower_int8_graph(graph: Any, *, strict: bool = True) -> LoweringResult:
    """Lower a quantized Graph IR v2 graph (f32 external IO) to semantic IR.

    Raises structured ``E_INT8_*`` diagnostics for unsupported attributes /
    shapes / ops when ``strict`` is true.
    """
    if strict:
        if hasattr(graph, "verify"):
            errs = graph.verify()
            if errs:
                raise _err("E_GRAPH", "Graph IR verify failed: %s" % errs)
    used: Dict[str, int] = {}

    def fresh(prefix: str, name: str) -> str:
        base = prefix + _san(name)
        if base not in used:
            used[base] = 0
            return base
        used[base] += 1
        return "%s_%d" % (base, used[base])

    buffers: Dict[str, Dict[str, Any]] = {}
    buf_of: Dict[str, str] = {}
    ir_inputs: List[Dict[str, Any]] = []
    io_in: Dict[str, Any] = {}
    io_out: Dict[str, Any] = {}

    # graph inputs (f32 logical NCHW/NC -> physical NHWC/NC)
    for name in graph.inputs:
        v = graph.values[name]
        if v.dtype != "f32":
            raise _err("E_INT8_DTYPE", "external input %r must be f32, got %s" % (name, v.dtype),
                       node=name, op="input")
        buf = fresh("in_", name)
        lay = _layout_of(v.shape)
        shape = [int(x) for x in v.shape]
        pshape = _phys_shape(shape, lay)
        nbytes = int(np.prod(pshape)) * _BYTES[v.dtype]
        buffers[buf] = {"dtype": "f32", "shape": shape, "physical_shape": pshape,
                        "layout": lay, "role": "input", "logical_name": name,
                        "bytes": nbytes}
        buf_of[name] = buf
        ir_inputs.append({"name": buf, "bytes": nbytes, "init": "in"})
        io_in[name] = {
            "buffer": buf, "dtype": "f32", "dtype_in": str(v.dtype),
            "logical_name": name, "logical_shape": shape,
            "logical_layout": "NCHW" if len(shape) == 4 else "NC",
            "physical_shape": pshape,
            "physical_layout": lay,
            "channel_pad": shape[1] if len(shape) == 4 else None,
            "channel_logical": shape[1] if len(shape) == 4 else None,
            "direction": "input",
        }

    def const_buf(name: str, v: Any) -> str:
        if name in buf_of:
            return buf_of[name]
        buf = fresh("c_", name)
        buffers[buf] = _const_meta(v, buf)
        n = len(v.const)
        ir_inputs.append({"name": buf, "bytes": n, "init": "hex:" + bytes(v.const).hex()})
        buf_of[name] = buf
        return buf

    def val_buf(name: str) -> str:
        if name in buf_of:
            return buf_of[name]
        v = graph.values[name]
        if v.is_const:
            return const_buf(name, v)
        # not produced yet: allocate output buffer lazily (normally not hit)
        buf = fresh("v_", name)
        lay = _layout_of(v.shape)
        shape = [int(x) for x in v.shape]
        buffers[buf] = {"dtype": v.dtype, "shape": shape, "layout": lay,
                        "physical_shape": _phys_shape(shape, lay), "role": "value",
                        "logical_name": name}
        buf_of[name] = buf
        return buf

    def out_buf(name: str, dtype: str, shape: Sequence[int], layout: str) -> str:
        buf = fresh("v_", name)
        shape = [int(x) for x in shape]
        buffers[buf] = {"dtype": dtype, "shape": shape, "layout": layout,
                        "physical_shape": _phys_shape(shape, layout),
                        "role": "value", "logical_name": name}
        buf_of[name] = buf
        return buf

    nodes: List[Dict[str, Any]] = []
    counts: Dict[str, int] = {}
    notes: List[str] = []

    def add(op: str, ins: List[str], out: str, attrs: Dict[str, Any]) -> None:
        counts[op] = counts.get(op, 0) + 1
        nodes.append({"op": op, "name": "", "in": ins, "out": out, "attrs": attrs})

    def add_native(op: str, ins: List[str], out: str, **kw: Any) -> None:
        counts[op] = counts.get(op, 0) + 1
        node = {"op": op, "name": "", "in": ins, "out": out, "attrs": {}}
        node.update(kw)
        nodes.append(node)

    def flat_buf(prefix: str, name: str, dtype: str, n: int) -> str:
        b = fresh(prefix, name)
        buffers[b] = {"dtype": dtype, "shape": [int(n)],
                      "physical_shape": [int(n)], "layout": "logical",
                      "role": "value", "logical_name": name}
        return b

    for nd in graph.nodes:
        gop = nd.op
        outs = nd.outputs
        if not outs:
            raise _err("E_INT8_GRAPH", "node %r has no outputs" % nd.name, node=nd.name, op=gop)
        ov = graph.values[outs[0]]
        oshape = [int(x) for x in ov.shape]
        odt = str(ov.dtype)

        if gop == "QuantizeLinear":
            if len(nd.inputs) < 2:
                raise _err("E_INT8_ATTR", "QuantizeLinear %r missing scale" % nd.name, node=nd.name, op=gop)
            x, sc = nd.inputs[0], nd.inputs[1]
            zp = nd.inputs[2] if len(nd.inputs) > 2 else None
            if not graph.values[sc].is_const or zp is None or not graph.values[zp].is_const:
                raise _err("E_INT8_ATTR", "QuantizeLinear %r requires constant scale/zp" % nd.name,
                           node=nd.name, op=gop)
            sb = const_buf(sc, graph.values[sc]); zb = const_buf(zp, graph.values[zp])
            if odt not in ("u8", "i8"):
                raise _err("E_INT8_DTYPE",
                           "QuantizeLinear %r output dtype %s unsupported (u8/i8 only)"
                           % (nd.name, odt), node=nd.name, op=gop)
            xsh = [int(v) for v in graph.values[x].shape]
            ax = int(nd.attrs.get("axis", 1))
            scv = graph.values[sc]
            sv = np.frombuffer(bytes(scv.const), dtype=_NP[str(scv.dtype)]).reshape(
                [int(d) for d in scv.shape])
            if sv.size > 1:
                ar = len(xsh)
                if ar == 0 or ax < -ar or ax >= ar or sv.ndim != 1 or sv.size != xsh[ax % ar]:
                    raise _err("E_INT8_ATTR",
                               "QuantizeLinear %r per-axis scale shape %r invalid for x %r axis %d"
                               % (nd.name, list(sv.shape), xsh, ax), node=nd.name, op=gop)
            ob = out_buf(outs[0], odt, oshape, _layout_of(oshape))
            add("quant_u8_f32", [val_buf(x), sb, zb], ob,
                {"axis": int(nd.attrs.get("axis", 1)),
                 "in_shape": list(graph.values[x].shape),
                 "in_dtype": str(graph.values[x].dtype)})
            continue

        if gop == "DequantizeLinear":
            if len(nd.inputs) < 2:
                raise _err("E_INT8_ATTR", "DequantizeLinear %r missing scale" % nd.name, node=nd.name, op=gop)
            x, sc = nd.inputs[0], nd.inputs[1]
            zp = nd.inputs[2] if len(nd.inputs) > 2 else None
            if not graph.values[sc].is_const or zp is None or not graph.values[zp].is_const:
                raise _err("E_INT8_ATTR", "DequantizeLinear %r requires constant scale/zp" % nd.name,
                           node=nd.name, op=gop)
            sb = const_buf(sc, graph.values[sc]); zb = const_buf(zp, graph.values[zp])
            if str(graph.values[x].dtype) not in ("u8", "i8"):
                raise _err("E_INT8_DTYPE",
                           "DequantizeLinear %r input dtype %s unsupported (u8/i8 only)"
                           % (nd.name, graph.values[x].dtype), node=nd.name, op=gop)
            xsh = [int(v) for v in graph.values[x].shape]
            ax = int(nd.attrs.get("axis", 1))
            scv = graph.values[sc]
            sv = np.frombuffer(bytes(scv.const), dtype=_NP[str(scv.dtype)]).reshape(
                [int(d) for d in scv.shape])
            if sv.size > 1:
                ar = len(xsh)
                if ar == 0 or ax < -ar or ax >= ar or sv.ndim != 1 or sv.size != xsh[ax % ar]:
                    raise _err("E_INT8_ATTR",
                               "DequantizeLinear %r per-axis scale shape %r invalid for x %r axis %d"
                               % (nd.name, list(sv.shape), xsh, ax), node=nd.name, op=gop)
            ob = out_buf(outs[0], odt, oshape, _layout_of(oshape))
            add("dequant_u8_f32", [val_buf(x), sb, zb], ob,
                {"axis": int(nd.attrs.get("axis", 1)),
                 "in_shape": list(graph.values[x].shape),
                 "in_dtype": str(graph.values[x].dtype)})
            continue

        if gop == "QLinearConv":
            if len(nd.inputs) < 8:
                raise _err("E_INT8_ATTR", "QLinearConv %r expects 8/9 inputs" % nd.name,
                           node=nd.name, op=gop)
            names = ["x", "x_scale", "x_zero_point", "w", "w_scale", "w_zero_point",
                     "y_scale", "y_zero_point", "bias"]
            for ii, nm in enumerate(names):
                if ii < len(nd.inputs) and nd.inputs[ii]:
                    v = graph.values[nd.inputs[ii]]
                    if ii in (1, 2, 4, 5, 6, 7) and not v.is_const:
                        raise _err("E_INT8_ATTR", "QLinearConv %r: %s must be const" % (nd.name, nm),
                                   node=nd.name, op=gop)
            has_b = len(nd.inputs) > 8 and bool(nd.inputs[8])
            bias_buf = const_buf(nd.inputs[8], graph.values[nd.inputs[8]]) if has_b else ""
            ob = out_buf(outs[0], odt, oshape, _layout_of(oshape))
            ins = [val_buf(nd.inputs[0]),
                   const_buf(nd.inputs[1], graph.values[nd.inputs[1]]),
                   const_buf(nd.inputs[2], graph.values[nd.inputs[2]]),
                   const_buf(nd.inputs[3], graph.values[nd.inputs[3]]),
                   const_buf(nd.inputs[4], graph.values[nd.inputs[4]]),
                   const_buf(nd.inputs[5], graph.values[nd.inputs[5]]),
                   const_buf(nd.inputs[6], graph.values[nd.inputs[6]]),
                   const_buf(nd.inputs[7], graph.values[nd.inputs[7]])]
            if has_b:
                ins.append(bias_buf)
            attrs = {"pads": list(nd.attrs.get("pads") or [0, 0, 0, 0]),
                     "strides": list(nd.attrs.get("strides") or [1, 1]),
                     "dilations": list(nd.attrs.get("dilations") or [1, 1]),
                     "group": int(nd.attrs.get("group", 1)),
                     "kernel_shape": list(nd.attrs.get("kernel_shape") or []),
                     "auto_pad": nd.attrs.get("auto_pad", "NOTSET"),
                     "x_shape": list(graph.values[nd.inputs[0]].shape),
                     "w_shape": list(graph.values[nd.inputs[3]].shape),
                     "b_shape": list(graph.values[nd.inputs[8]].shape) if has_b else None}
            add("qconv_i8", ins, ob, attrs)
            continue

        if gop == "QLinearAdd":
            if len(nd.inputs) < 8:
                raise _err("E_INT8_ATTR", "QLinearAdd %r expects 8 inputs" % nd.name,
                           node=nd.name, op=gop)
            ins = [val_buf(nd.inputs[0]),
                   const_buf(nd.inputs[1], graph.values[nd.inputs[1]]),
                   const_buf(nd.inputs[2], graph.values[nd.inputs[2]]),
                   val_buf(nd.inputs[3]),
                   const_buf(nd.inputs[4], graph.values[nd.inputs[4]]),
                   const_buf(nd.inputs[5], graph.values[nd.inputs[5]]),
                   const_buf(nd.inputs[6], graph.values[nd.inputs[6]]),
                   const_buf(nd.inputs[7], graph.values[nd.inputs[7]])]
            ob = out_buf(outs[0], odt, oshape, _layout_of(oshape))
            add("qlinear_add_u8", ins, ob, {})
            continue

        if gop == "QLinearGlobalAveragePool":
            if len(nd.inputs) < 5:
                raise _err("E_INT8_ATTR", "QLinearGlobalAveragePool %r expects 5 inputs" % nd.name,
                           node=nd.name, op=gop)
            ins = [val_buf(nd.inputs[0])] + [
                const_buf(nd.inputs[i], graph.values[nd.inputs[i]]) for i in range(1, 5)]
            ob = out_buf(outs[0], odt, oshape, _layout_of(oshape))
            add("qgap_u8", ins, ob, {"channels_last": int(nd.attrs.get("channels_last", 0) or 0)})
            continue

        if gop == "QLinearMatMul":
            if len(nd.inputs) < 8:
                raise _err("E_INT8_ATTR", "QLinearMatMul %r expects 8 inputs" % nd.name,
                           node=nd.name, op=gop)
            ins = [val_buf(nd.inputs[0]),
                   const_buf(nd.inputs[1], graph.values[nd.inputs[1]]),
                   const_buf(nd.inputs[2], graph.values[nd.inputs[2]]) if nd.inputs[2] else "",
                   const_buf(nd.inputs[3], graph.values[nd.inputs[3]]),
                   const_buf(nd.inputs[4], graph.values[nd.inputs[4]]),
                   const_buf(nd.inputs[5], graph.values[nd.inputs[5]]) if nd.inputs[5] else "",
                   const_buf(nd.inputs[6], graph.values[nd.inputs[6]]),
                   const_buf(nd.inputs[7], graph.values[nd.inputs[7]]) if nd.inputs[7] else ""]
            ob = out_buf(outs[0], odt, oshape, _layout_of(oshape))
            add("qlinear_matmul_u8", ins, ob, {})
            continue

        if gop == "MaxPool":
            if list(nd.attrs.get("dilations") or [1, 1]) != [1, 1]:
                raise _err("E_INT8_ATTR", "MaxPool %r: dilations != 1 unsupported" % nd.name,
                           node=nd.name, op=gop)
            if str(nd.attrs.get("auto_pad", "NOTSET") or "NOTSET") not in ("NOTSET", ""):
                raise _err("E_INT8_ATTR",
                           "MaxPool %r: auto_pad %r unsupported (NOTSET only)" % (nd.name, nd.attrs.get("auto_pad")),
                           node=nd.name, op=gop)
            if int(nd.attrs.get("storage_order", 0) or 0) != 0:
                raise _err("E_INT8_ATTR", "MaxPool %r: storage_order != 0 unsupported" % nd.name,
                           node=nd.name, op=gop)
            if len(list(nd.attrs.get("kernel_shape") or [])) != 2:
                raise _err("E_INT8_ATTR", "MaxPool %r: kernel_shape must be 2-D" % nd.name,
                           node=nd.name, op=gop)
            pads = list(nd.attrs.get("pads") or [0, 0, 0, 0])
            if len(pads) != 4 or any(int(v) < 0 for v in pads):
                raise _err("E_INT8_ATTR", "MaxPool %r: pads must be 4 non-negative ints" % nd.name,
                           node=nd.name, op=gop)
            if str(graph.values[nd.inputs[0]].dtype) not in ("u8", "i8"):
                raise _err("E_INT8_DTYPE",
                           "MaxPool %r input dtype %s unsupported (u8/i8 only)"
                           % (nd.name, graph.values[nd.inputs[0]].dtype), node=nd.name, op=gop)
            ob = out_buf(outs[0], odt, oshape, _layout_of(oshape))
            add("maxpool_u8", [val_buf(nd.inputs[0])], ob,
                {"dtype": odt,
                 "kernel_shape": list(nd.attrs.get("kernel_shape") or []),
                 "pads": pads,
                 "strides": list(nd.attrs.get("strides") or [1, 1]),
                 "dilations": list(nd.attrs.get("dilations") or [1, 1]),
                 "ceil_mode": int(nd.attrs.get("ceil_mode", 0) or 0),
                 "auto_pad": nd.attrs.get("auto_pad", "NOTSET")})
            continue

        if gop == "ReduceMean":
            if odt != "f32":
                raise _err("E_INT8_DTYPE",
                           "ReduceMean %r output dtype %s unsupported (f32 only)"
                           % (nd.name, odt), node=nd.name, op=gop)
            ob = out_buf(outs[0], odt, oshape, _layout_of(oshape))
            add("reduce_mean_f32", [val_buf(nd.inputs[0])], ob,
                {"dtype": odt,
                 "axes": list(nd.attrs.get("axes") or []),
                 "keepdims": int(nd.attrs.get("keepdims", 1))})
            continue

        if gop == "Reshape":
            if int(nd.attrs.get("allowzero", 0) or 0) != 0:
                raise _err("E_INT8_ATTR", "Reshape %r: allowzero=1 unsupported" % nd.name,
                           node=nd.name, op=gop)
            xsh = [int(v) for v in graph.values[nd.inputs[0]].shape]
            if int(np.prod(xsh)) != int(np.prod(oshape)):
                raise _err("E_INT8_ATTR",
                           "Reshape %r element count mismatch %r -> %r" % (nd.name, xsh, oshape),
                           node=nd.name, op=gop)
            ob = out_buf(outs[0], odt, oshape, _layout_of(oshape))
            add("reshape_f32", [val_buf(nd.inputs[0])], ob, {"dtype": odt})
            continue

        if gop == "Transpose":
            rank = len(oshape)
            perm = list(nd.attrs.get("perm") or reversed(range(rank)))
            perm_i = [int(p) for p in perm]
            if sorted(perm_i) != list(range(rank)):
                raise _err("E_INT8_ATTR", "Transpose %r: invalid perm %r for rank %d"
                           % (nd.name, perm_i, rank), node=nd.name, op=gop)
            ob = out_buf(outs[0], odt, oshape, _layout_of(oshape))
            add("transpose_f32", [val_buf(nd.inputs[0])], ob,
                {"dtype": odt, "perm": perm_i})
            continue

        if gop == "Concat":
            in_shapes = [[int(v) for v in graph.values[x].shape] for x in nd.inputs]
            rank = len(in_shapes[0])
            axis = int(nd.attrs.get("axis", 0))
            if axis < -rank or axis >= rank:
                raise _err("E_INT8_ATTR", "Concat %r: axis %d out of range" % (nd.name, axis),
                           node=nd.name, op=gop)
            axis %= rank
            for sh in in_shapes[1:]:
                if len(sh) != rank or any(sh[i] != in_shapes[0][i] for i in range(rank) if i != axis):
                    raise _err("E_INT8_ATTR",
                               "Concat %r: incompatible input shapes %r" % (nd.name, in_shapes),
                               node=nd.name, op=gop)
            ins = [
                (const_buf(x, graph.values[x]) if graph.values[x].is_const else val_buf(x))
                for x in nd.inputs]
            ob = out_buf(outs[0], odt, oshape, _layout_of(oshape))
            add("concat_f32", ins, ob, {"dtype": odt, "axis": axis})
            continue

        if gop == "Split":
            if len(nd.inputs) > 1 and nd.inputs[1]:
                # shape input present but importer should have folded split attr
                pass
            xsh = [int(v) for v in graph.values[nd.inputs[0]].shape]
            rank = len(xsh)
            axis = int(nd.attrs.get("axis", 0))
            if axis < -rank or axis >= rank:
                raise _err("E_INT8_ATTR", "Split %r: axis %d out of range" % (nd.name, axis),
                           node=nd.name, op=gop)
            axis %= rank
            split = [int(s) for s in (nd.attrs.get("split") or [])]
            if split:
                if len(split) != len(outs) or sum(split) != xsh[axis]:
                    raise _err("E_INT8_ATTR",
                               "Split %r: split %r invalid for dim %d and %d outputs"
                               % (nd.name, split, xsh[axis], len(outs)), node=nd.name, op=gop)
            elif xsh[axis] % len(outs) != 0:
                raise _err("E_INT8_ATTR",
                           "Split %r: cannot equally split dim %d into %d outputs"
                           % (nd.name, xsh[axis], len(outs)), node=nd.name, op=gop)
            obs = [out_buf(o, odt, list(graph.values[o].shape), _layout_of(list(graph.values[o].shape)))
                   for o in outs]
            counts["split_f32"] = counts.get("split_f32", 0) + 1
            nodes.append({"op": "split_f32", "name": "", "in": [val_buf(nd.inputs[0])],
                          "outs": obs,
                          "attrs": {"dtype": odt, "axis": axis, "split": split}})
            continue

        raise _err("E_INT8_UNSUPPORTED",
                   "int8 lowering: unsupported ONNX op %r (node %r)" % (gop, nd.name),
                   node=nd.name, op=gop,
                   hint="supported: Quantize/DequantizeLinear, QLinearConv, QLinearAdd, "
                        "QLinearGlobalAveragePool, QLinearMatMul, MaxPool, ReduceMean, "
                        "Reshape, Transpose, Concat, Split")

    # graph outputs: expose their buffers; convert logical NCHW to physical NHWC
    out_bufs: List[str] = []
    for name in graph.outputs:
        v = graph.values[name]
        b = buf_of.get(name)
        if b is None:
            raise _err("E_INT8_GRAPH", "graph output %r was not produced" % name, node=name, op="output")
        meta = buffers[b]
        # Node outputs are produced in the node's declared dtype (f32 at graph output).
        if meta.get("dtype") != "f32":
            raise _err("E_INT8_DTYPE", "graph output %r must be f32, got %s" % (name, meta.get("dtype")),
                       node=name, op="output")
        shape = [int(x) for x in v.shape]
        ph = _phys_shape(shape, meta.get("layout", _layout_of(shape)))
        io_out[name] = {
            "buffer": b, "dtype": "f32", "logical_name": name,
            "logical_shape": shape,
            "logical_layout": "NCHW" if len(shape) == 4 else "NC",
            "physical_shape": ph,
            "physical_layout": meta.get("layout", _layout_of(shape)),
            "channel_pad": shape[1] if len(shape) == 4 else None,
            "channel_logical": shape[1] if len(shape) == 4 else None,
            "direction": "output",
        }
        out_bufs.append(b)

    legacy = {
        "inputs": ir_inputs,
        "nodes": nodes,
        "outputs": out_bufs,
        "buffers": buffers,
        "schema": "xmnpu_int8_semantic_v1",
    }
    io_layout = {
        "inputs": io_in,
        "outputs": io_out,
        "internal_layout": "NHWC",
        "internal_dtype": "f32",
        "channel_align": 1,
        "logical_layout": ("NCHW/NC", "rank4: ONNX NCHW; rank2: NC"),
        "physical_layout": ("NHWC/NC", "rank4: [N,H,W,C]; rank2: NC"),
        "precision": "f32",
        "lowering": "int8_semantic_p1d",
    }
    stats = {
        "legacy_nodes": len(nodes),
        "legacy_inputs": len(ir_inputs),
        "emitted_nodes": len(nodes),
        "op_counts": dict(sorted(counts.items())),
        "const_buffers": sum(1 for b in buffers.values() if b.get("role") == "const"),
        "schema": "xmnpu_int8_semantic_v1",
        "note": "f32 external IO; semantic int8/layout nodes; compile the covered subset via xmnpu_int8_ops.lower_graph, or use interpret_ir",
    }
    notes = [
        "int8 quantized graph lowered to semantic nodes (qconv_i8/qlinear_*/maxpool_u8/quant/dequant/reduce_mean + float layout ops)",
        "interpreter implements exact ONNX ReferenceEvaluator + com.microsoft QLinearAdd/QGAP semantics",
        "P1-d phase 2 + int8-shuffle: xmnpu_int8_ops.lower_graph expands per-tensor QDQ + qconv_i8/qlinear_add_u8/qlinear_matmul_u8/qgap_u8/reshape_f32/transpose_f32/concat_f32/split_f32/maxpool_u8/reduce_mean_f32 (validated shapes) to existing GC/LO/PL primitives; unsupported geometries refuse with typed E_INT8_* diagnostics (no fake plan)",
        "device execution is not claimed by the offline compile path; validate on host with GC.interpret first",
    ]
    return LoweringResult(legacy_ir=legacy, io_layout=io_layout, stats=stats,
                          notes=notes, diagnostics=[])
