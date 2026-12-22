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
    ``split_f32``) awaiting a later copy2d expansion (P1-d phase 2).
  * ``interpret_ir(ir, feeds)`` is an exact numpy reference interpreter of the
    emitted legacy IR (used for local-only golden comparison).
  * Device compilation of the quantized nodes is intentionally NOT
    implemented yet: ``xmnpu_int8_ops.compile_node`` raises a clear
    E_INT8_COMPILE_NOTIMPL diagnostic. This module never emits a fake plan.
"""
from __future__ import annotations

from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

from xmnpu_lowering import LoweringResult, _err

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
    op = nd["op"]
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

    if op == "quant_u8_f32":
        x = L(ins[0])
        scale = np.asarray(A(ins[1]), dtype=np.float32)
        zp = A(ins[2])
        axis = int(attrs.get("axis", 1))
        scale = _broadcast_axis(scale, x.shape, axis)
        zp = _broadcast_axis(zp, x.shape, axis)
        with np.errstate(over="ignore"):
            q = x / scale
        qi = np.rint(q).astype(np.int32)
        qi = qi + zp.astype(np.int32)
        dt = _NP[metas[outs[0]]["dtype"]]
        lo, hi = (0, 255) if dt == np.uint8 else (-128, 127)
        put(outs[0], np.clip(qi, lo, hi).astype(dt))
        return

    if op == "dequant_u8_f32":
        x = L(ins[0])
        scale = np.asarray(A(ins[1]), dtype=np.float32)
        zp = A(ins[2])
        axis = int(attrs.get("axis", 1))
        scale = _broadcast_axis(scale, x.shape, axis)
        zp = _broadcast_axis(zp.astype(np.float32), x.shape, axis)
        dx = x.astype(np.float32) - zp
        y = dx * scale
        put(outs[0], y.astype(np.float32))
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
        y = _maxpool2d(x, int(attrs["kernel_shape"][0]), int(attrs["kernel_shape"][1]),
                       attrs.get("pads") or [0, 0, 0, 0],
                       attrs.get("strides") or [1, 1],
                       attrs.get("dilations") or [1, 1],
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
        y = np.mean(x, axis=axes_t, keepdims=bool(attrs.get("keepdims", 1)))
        put(outs[0], np.asarray(y, dtype=np.float32))
        return

    if op == "reshape_f32":
        x = L(ins[0])
        y = x.reshape(tuple(int(v) for v in metas[outs[0]]["shape"]))
        put(outs[0], y)
        return

    if op == "transpose_f32":
        x = L(ins[0])
        y = np.transpose(x, tuple(int(p) for p in attrs["perm"]))
        put(outs[0], y)
        return

    if op == "concat_f32":
        xs = [L(b) for b in ins]
        y = np.concatenate(xs, axis=int(attrs["axis"]))
        put(outs[0], y)
        return

    if op == "split_f32":
        x = L(ins[0])
        axis = int(attrs["axis"])
        split = attrs.get("split")
        if split:
            idx = [0]
            for s in split:
                idx.append(idx[-1] + int(s))
            for k, ob in enumerate(outs):
                put(ob, np.take(x, range(idx[k], idx[k + 1]), axis=axis))
        else:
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
            ob = out_buf(outs[0], odt, oshape, _layout_of(oshape))
            add("maxpool_u8", [val_buf(nd.inputs[0])], ob,
                {"kernel_shape": list(nd.attrs.get("kernel_shape") or []),
                 "pads": list(nd.attrs.get("pads") or [0, 0, 0, 0]),
                 "strides": list(nd.attrs.get("strides") or [1, 1]),
                 "dilations": list(nd.attrs.get("dilations") or [1, 1]),
                 "ceil_mode": int(nd.attrs.get("ceil_mode", 0) or 0),
                 "auto_pad": nd.attrs.get("auto_pad", "NOTSET")})
            continue

        if gop == "ReduceMean":
            ob = out_buf(outs[0], odt, oshape, _layout_of(oshape))
            add("reduce_mean_f32", [val_buf(nd.inputs[0])], ob,
                {"axes": list(nd.attrs.get("axes") or []),
                 "keepdims": int(nd.attrs.get("keepdims", 1))})
            continue

        if gop == "Reshape":
            ob = out_buf(outs[0], odt, oshape, _layout_of(oshape))
            add("reshape_f32", [val_buf(nd.inputs[0])], ob, {})
            continue

        if gop == "Transpose":
            ob = out_buf(outs[0], odt, oshape, _layout_of(oshape))
            add("transpose_f32", [val_buf(nd.inputs[0])], ob,
                {"perm": list(nd.attrs.get("perm") or reversed(range(len(oshape))))})
            continue

        if gop == "Concat":
            ins = [val_buf(x) for x in nd.inputs[:1]] if False else [
                (const_buf(x, graph.values[x]) if graph.values[x].is_const else val_buf(x))
                for x in nd.inputs]
            ob = out_buf(outs[0], odt, oshape, _layout_of(oshape))
            add("concat_f32", ins, ob, {"axis": int(nd.attrs.get("axis", 0))})
            continue

        if gop == "Split":
            if len(nd.inputs) > 1 and nd.inputs[1]:
                # shape input present but importer should have folded split attr
                pass
            obs = [out_buf(o, odt, list(graph.values[o].shape), _layout_of(list(graph.values[o].shape)))
                   for o in outs]
            counts["split_f32"] = counts.get("split_f32", 0) + 1
            nodes.append({"op": "split_f32", "name": "", "in": [val_buf(nd.inputs[0])],
                          "outs": obs,
                          "attrs": {"axis": int(nd.attrs.get("axis", 0)),
                                    "split": list(nd.attrs.get("split") or [])}})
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
        "note": "f32 external IO; semantic int8/layout nodes; compile E_INT8_COMPILE_NOTIMPL (Scheme A skeleton)",
    }
    notes = [
        "int8 quantized graph lowered to semantic nodes (qconv_i8/qlinear_*/maxpool_u8/quant/dequant/reduce_mean + float layout ops)",
        "interpreter implements exact ONNX ReferenceEvaluator + com.microsoft QLinearAdd/QGAP semantics",
        "P1-d phase 2: lower semantic nodes to existing GC kernels / new int8 kernels; float layout nodes to copy2d/transposes",
        "device compile intentionally raises E_INT8_COMPILE_NOTIMPL until qconv kernels are validated",
    ]
    return LoweringResult(legacy_ir=legacy, io_layout=io_layout, stats=stats,
                          notes=notes, diagnostics=[])
