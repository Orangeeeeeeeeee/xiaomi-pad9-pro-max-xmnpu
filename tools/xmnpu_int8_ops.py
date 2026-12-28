#!/usr/bin/env python3
"""GC integration hooks for xmnpu_onnx_int8 (task-79/83, kc-asm; P1 task-107).

The int8 lowering emits explicit semantic nodes (see xmnpu_onnx_int8.py).
Two tiers exist:

* Native tier (GC xmnpu_graph_compiler handles these directly, no hook):
  ``elem_affine_f32``/``elem_mul_f32`` (dynamic elem ELF), ``dense_u8_f32``/
  ``dense_i8_f32`` (dense_cvt.elf), ``quant_u8``/``quant_i8`` (quant.elf) and
  ``copy2d`` (trim wrapper).  Per-tensor scalar QuantizeLinear/DequantizeLinear
  lower to this tier, which has a real offline plan + DBG interpret path.
* Semantic tier (listed in OPS below): qconv_i8 / qlinear_add_u8 / qgap_u8 /
  qlinear_matmul_u8 / maxpool_u8 / reduce_mean_f32 / reshape_f32 /
  transpose_f32 / concat_f32 / split_f32.  Their numeric reference is
  ``interpret_ir``/``interpret_gc``.  For offline compile,
  ``lower_graph`` expands the covered subset (qconv_i8, qlinear_add_u8,
  qlinear_matmul_u8, qgap_u8, reshape_f32, transpose_f32, concat_f32,
  split_f32, maxpool_u8 and reduce_mean_f32 for the validated shapes, plus
  per-tensor scalar QDQ) into existing GC/LO/PL primitives; unsupported
  shapes/dtypes still raise typed E_INT8_* diagnostics and never emit a fake
  plan.  ``compile_node`` is the per-node hook and deliberately refuses
  semantic nodes directly.

``interpret_node`` is the registerable interpreter hook; ``interpret_ir`` is
the exact standalone numpy reference used by tests.
"""
from __future__ import annotations

from typing import Any, Dict

import numpy as np

import xmnpu_onnx_int8 as I8

# Semantic ops emitted by xmnpu_onnx_int8.lower_int8_graph.
OPS = {
    "qconv_i8", "qlinear_add_u8", "qgap_u8", "qlinear_matmul_u8",
    "maxpool_u8", "quant_u8_f32", "dequant_u8_f32", "reduce_mean_f32",
    "reshape_f32", "transpose_f32", "concat_f32", "split_f32",
}


def compile_node(nd: Dict[str, Any], *args: Any, **kwargs: Any):
    """GC compile hook entry for semantic int8 ops: refuse clearly.

    Native QDQ nodes (elem/dense/quant/copy2d) and the IR produced by
    ``lower_graph`` never reach this hook.  Direct calls with a semantic node
    (or an op outside the covered subset) fail with a typed diagnostic and no
    plan bytes.
    """
    op = nd.get("op", "?")
    from xmnpu_ir import XmnpuError

    raise XmnpuError(
        "E_INT8_COMPILE_NOTIMPL",
        "semantic int8 op %r is not compiled through the per-node hook; "
        "whole-graph compile_model() applies xmnpu_int8_ops.lower_graph first "
        "(per-tensor QDQ + qconv_i8/qlinear_add_u8/qlinear_matmul_u8/qgap_u8/"
        "reshape_f32/transpose_f32/concat_f32/split_f32/maxpool_u8/"
        "reduce_mean_f32 for validated shapes). No fake plan is emitted; use "
        "the compile API or xmnpu_onnx_int8.interpret_ir for local golden "
        "checks." % (op,),
        node=str(nd.get("name") or ""),
        op=str(op),
        hint="call xmnpu_compile.compile_model()/lower_graph(); this per-node "
             "hook intentionally refuses semantic ops",
    )


def interpret_node(nd: Dict[str, Any], env: Dict[str, np.ndarray],
                   metas: Dict[str, Dict[str, Any]]) -> None:
    """Single-node interpreter hook compatible with GC's env dict style."""
    I8._exec_node(nd, env, metas)


def interpret_ir(ir: Dict[str, Any], feeds: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    return I8.interpret_ir(ir, feeds)


def interpret_gc(ir: Dict[str, Any], compiled: Dict[str, Any]) -> Dict[str, np.ndarray]:
    """GC ``interpret(ir, compiled)`` hook.

    The int8 semantic IR carries typed physical buffers (dense NHWC f32 for
    external IO, NC for rank-2).  E2e injects golden inputs by replacing the
    ``init`` hex of ``ir['inputs']`` entries, so read those overrides first.
    Returns GC-style uint8 output buffers so the caller can decode them with
    the regular io contract.
    """
    metas = ir.get("buffers") or {}
    overrides = {str(it.get("name")): str(it.get("init", ""))
                 for it in (ir.get("inputs") or [])}
    env: Dict[str, np.ndarray] = {}
    for b, meta in metas.items():
        role = meta.get("role")
        init = overrides.get(b, meta.get("init", ""))
        dt = np.dtype(I8._NP[meta["dtype"]])
        if role == "const":
            hx = str(meta.get("init", ""))
            raw = bytes.fromhex(hx[4:] if hx.startswith("hex:") else hx)
            env[b] = np.frombuffer(raw, dtype=dt).reshape(meta["shape"]).copy()
        elif role == "input":
            pshape = tuple(int(x) for x in (meta.get("physical_shape") or meta["shape"]))
            n = int(np.prod(pshape))
            if init.startswith("hex:"):
                raw = bytes.fromhex(init[4:])
            else:
                # mirror GC "in" pattern (callers normally inject golden hex)
                raw = bytes(((i * 37 + 11) & 0xFF) for i in range(n * dt.itemsize))
            env[b] = np.frombuffer(raw[:n * dt.itemsize], dtype=dt).reshape(pshape).copy()
        else:
            pshape = tuple(int(x) for x in (meta.get("physical_shape") or meta["shape"]))
            env[b] = np.zeros(pshape, dtype=dt)
    I8.interpret_buffers(ir, env)
    out: Dict[str, np.ndarray] = {}
    bufs = (compiled or {}).get("bufs") or {}
    for b in ir.get("outputs", []):
        raw = np.ascontiguousarray(env[b]).tobytes()
        size = max(len(raw), int((bufs.get(b) or {}).get("size", 0)))
        arr = np.zeros(size, dtype=np.uint8)
        arr[:len(raw)] = np.frombuffer(raw, dtype=np.uint8)
        out[b] = arr
    return out


# ---------------------------------------------------------------------------
# Whole-graph lowering: semantic int8 IR -> native GC primitives
# ---------------------------------------------------------------------------
# The semantic tier is the exact reference contract.  For offline compile /
# interpret we expand the covered subset onto already-validated GC primitives
# (proto builders + existing kernels), then hand the flattened IR to
# ``xmnpu_graph_compiler.compile_graph``.  Nothing here writes a device kernel;
# anything not covered is refused with a typed E_INT8_* diagnostic and no plan.
_ERR_IMPORTED = []


def _get_xerr():
    if not _ERR_IMPORTED:
        from xmnpu_ir import XmnpuError
        _ERR_IMPORTED.append(XmnpuError)
    return _ERR_IMPORTED[0]


def _xerr(code: str, msg: str, nd: Dict[str, Any], hint: str = None):
    return _get_xerr()(
        code, msg, node=str(nd.get("name") or nd.get("out") or ""),
        op=str(nd.get("op") or ""), hint=hint)


_SUPPORTED_OPS = (
    "qconv_i8", "qlinear_add_u8", "qgap_u8", "qlinear_matmul_u8",
    "reshape_f32", "transpose_f32", "concat_f32", "split_f32",
    "maxpool_u8", "reduce_mean_f32",
)


def _meta_nbytes(meta: Dict[str, Any]) -> int:
    dt = str(meta.get("dtype", "u8"))
    bpe = {"u8": 1, "i8": 1, "f16": 2, "f32": 4, "i32": 4, "i64": 8}.get(dt)
    if bpe is None:
        raise ValueError("unsupported dtype %r" % (dt,))
    shape = meta.get("physical_shape") or meta.get("shape") or [1]
    n = 1
    for v in shape:
        n *= int(v)
    return n * bpe


def _scalar_const(consts, name, what, nd, integer=False, positive=False):
    if not name or str(name) not in consts:
        raise _xerr("E_INT8_OP_UNSUPPORTED",
                    "%s: missing/non-constant scalar %s %r" % (nd.get("out"), what, name),
                    nd, hint="only constant per-tensor scalar scales/zero points are supported")
    arr = np.asarray(consts[str(name)])
    if arr.size != 1:
        raise _xerr("E_INT8_OP_UNSUPPORTED",
                    "%s: %s %r must be scalar, got shape %r"
                    % (nd.get("out"), what, name, list(arr.shape)),
                    nd, hint="per-axis/channel quantization is not covered by the native path yet")
    v = arr.reshape(-1)[0]
    if integer:
        return int(v)
    f = float(np.float32(v))
    if not np.isfinite(f) or (positive and f <= 0.0):
        raise _xerr("E_INT8_OP_UNSUPPORTED",
                    "%s: %s %r must be a finite positive f32, got %r"
                    % (nd.get("out"), what, name, f), nd)
    return f


def _build_qconv(nd, buffers, consts, idx):
    from xmnpu_int8_ops_proto import build_qconv_ir
    ins = nd.get("in") or []
    if len(ins) < 8:
        raise _xerr("E_INT8_OP_UNSUPPORTED",
                    "%s: qconv_i8 expects >=8 inputs, got %d" % (nd.get("out"), len(ins)), nd)
    x_name = ins[0]
    if x_name not in buffers:
        raise _xerr("E_INT8_OP_UNSUPPORTED",
                    "%s: qconv input buffer %r has no metadata" % (nd.get("out"), x_name), nd)
    mx = buffers[x_name]
    if str(mx.get("dtype")) != "u8":
        raise _xerr("E_INT8_OP_UNSUPPORTED",
                    "%s: qconv input %r dtype %r is not u8"
                    % (nd.get("out"), x_name, mx.get("dtype")), nd,
                    hint="i8 activations are not covered yet")
    xb = _meta_nbytes(mx)
    m = {"env": {x_name: np.zeros(max(1, xb), dtype=np.uint8)}}
    try:
        sub, _plan = build_qconv_ir(m, nd, consts, buffers, w_mode="replicated")
    except SystemExit as exc:
        raise _xerr("E_INT8_OP_UNSUPPORTED",
                    "%s: qconv plan build failed: %s" % (nd.get("out"), exc), nd) from exc
    return sub, {"x": x_name}, {nd["out"]: nd["out"]}


def _build_qadd(nd, buffers, consts, idx):
    from xmnpu_int8_ops_proto import build_qadd_ir, _copy2d
    import xmnpu_int8_qadd as QA
    ins = nd.get("in") or []
    if len(ins) != 8:
        raise _xerr("E_INT8_OP_UNSUPPORTED",
                    "%s: qlinear_add_u8 expects 8 inputs, got %d" % (nd.get("out"), len(ins)), nd)
    a, a_s, a_z, b, b_s, b_z, c_s, c_z = ins
    for name, role in ((a, "a"), (b, "b")):
        m = buffers.get(name)
        if not isinstance(m, dict):
            raise _xerr("E_INT8_OP_UNSUPPORTED",
                        "%s: qadd operand %s buffer %r has no metadata" % (nd.get("out"), role, name), nd)
        if str(m.get("dtype")) != "u8":
            raise _xerr("E_INT8_OP_UNSUPPORTED",
                        "%s: qadd operand %s dtype %r is not u8 (only u8 QLinearAdd is covered)"
                        % (nd.get("out"), role, m.get("dtype")), nd)
    out = nd["out"]
    om = buffers.get(out)
    if not isinstance(om, dict) or str(om.get("dtype")) != "u8":
        raise _xerr("E_INT8_OP_UNSUPPORTED",
                    "%s: qadd output dtype %r is not u8" % (out, (om or {}).get("dtype")), nd)
    shape = list(om.get("physical_shape") or om.get("shape") or [])
    if not shape:
        raise _xerr("E_INT8_OP_UNSUPPORTED", "%s: qadd output has no shape" % out, nd)
    asc = _scalar_const(consts, a_s, "a scale", nd, positive=True)
    bsc = _scalar_const(consts, b_s, "b scale", nd, positive=True)
    csc = _scalar_const(consts, c_s, "c scale", nd, positive=True)
    azp = _scalar_const(consts, a_z, "a zero_point", nd, integer=True)
    bzp = _scalar_const(consts, b_z, "b zero_point", nd, integer=True)
    czp = _scalar_const(consts, c_z, "c zero_point", nd, integer=True)
    layer = QA.QAddLayer(model="", out=out, a=a, b=b,
                         a_scale=a_s, a_zp=a_z, b_scale=b_s, b_zp=b_z,
                         c_scale=c_s, c_zp=c_z, shape=shape,
                         asc=asc, bsc=bsc, csc=csc, azp=azp, bzp=bzp, czp=czp)
    n = int(layer.n)
    if n <= 0:
        raise _xerr("E_INT8_OP_UNSUPPORTED", "%s: qadd output has zero elements" % out, nd)
    sub = build_qadd_ir(layer, bytes(n), bytes(n))
    # stock_quant writes ceil(n/512)*512 bytes; trim to the semantic logical size.
    sub["nodes"].append(_copy2d("qa_y", "__qadd_out_local__", "u8", 1, n, n, n, 0, 0))
    sub["outputs"] = ["__qadd_out_local__"]
    return sub, {"qa_a": a, "qa_b": b}, {"__qadd_out_local__": out}


def _build_qmm(nd, buffers, consts, idx):
    from xmnpu_int8_ops_proto import build_qconv_ir
    ins = nd.get("in") or []
    if len(ins) != 8:
        raise _xerr("E_INT8_OP_UNSUPPORTED",
                    "%s: qlinear_matmul_u8 expects 8 inputs, got %d" % (nd.get("out"), len(ins)), nd)
    a, a_s, a_z, w, w_s, w_z, y_s, y_z = ins
    am = buffers.get(a)
    om = buffers.get(nd["out"])
    if not isinstance(am, dict) or not isinstance(om, dict):
        raise _xerr("E_INT8_OP_UNSUPPORTED",
                    "%s: qmm/missing operand metadata a=%r out=%r" % (nd.get("out"), a, nd.get("out")), nd)
    if str(am.get("dtype")) != "u8" or str(om.get("dtype")) != "u8":
        raise _xerr("E_INT8_OP_UNSUPPORTED",
                    "%s: qmm expects u8 input/output, got %s/%s"
                    % (nd.get("out"), am.get("dtype"), om.get("dtype")), nd)
    ashape = [int(v) for v in (am.get("shape") or [])]
    if len(ashape) != 2:
        raise _xerr("E_INT8_OP_UNSUPPORTED",
                    "%s: qmm u8 input must be rank-2 [M,K], got shape %r"
                    % (nd.get("out"), ashape), nd)
    M, K = ashape
    if w not in consts:
        raise _xerr("E_INT8_OP_UNSUPPORTED",
                    "%s: qmm weight %r is not a constant" % (nd.get("out"), w), nd)
    warr = np.asarray(consts[w])
    if warr.dtype != np.int8:
        raise _xerr("E_INT8_OP_UNSUPPORTED",
                    "%s: qmm weight dtype %s is not i8" % (nd.get("out"), warr.dtype), nd)
    wshape = [int(v) for v in (buffers.get(w) or {}).get("shape") or []]
    if len(wshape) == 2:
        if wshape[0] != K:
            raise _xerr("E_INT8_OP_UNSUPPORTED",
                        "%s: qmm weight K mismatch: input K=%d, weight shape=%r"
                        % (nd.get("out"), K, wshape), nd)
        N = wshape[1]
    elif warr.size % max(1, K) == 0:
        N = int(warr.size // K)
    else:
        raise _xerr("E_INT8_OP_UNSUPPORTED",
                    "%s: qmm weight size %d not divisible by K=%d"
                    % (nd.get("out"), warr.size, K), nd)
    if N <= 0:
        raise _xerr("E_INT8_OP_UNSUPPORTED", "%s: qmm empty N" % nd.get("out"), nd)
    w_kn = warr.reshape(K, N)
    if w_z and str(w_z) in consts:
        wz = np.asarray(consts[w_z])
        if np.any(wz != 0):
            raise _xerr("E_INT8_OP_UNSUPPORTED",
                        "%s: qmm weight zero_point %r is non-zero; the qconv prototype requires 0"
                        % (nd.get("out"), w_z), nd)
    else:
        raise _xerr("E_INT8_OP_UNSUPPORTED",
                    "%s: qmm missing weight zero_point constant %r"
                    % (nd.get("out"), w_z), nd)
    ws_arr = np.asarray(consts.get(w_s)) if w_s in consts else None
    if ws_arr is None or ws_arr.size == 0:
        raise _xerr("E_INT8_OP_UNSUPPORTED",
                    "%s: qmm missing weight scale %r" % (nd.get("out"), w_s), nd)
    ws_arr = ws_arr.reshape(-1).astype(np.float32)
    if ws_arr.size == 1:
        ws_arr = np.full(N, np.float32(ws_arr[0]), dtype=np.float32)
    elif ws_arr.size != N:
        raise _xerr("E_INT8_OP_UNSUPPORTED",
                    "%s: qmm weight scale size %d != N=%d (scalar/per-channel only)"
                    % (nd.get("out"), ws_arr.size, N), nd)
    for name, role in ((a_s, "a scale"), (w_s, "weight scale"), (y_s, "output scale")):
        if name not in consts:
            raise _xerr("E_INT8_OP_UNSUPPORTED",
                        "%s: qmm missing %s const %r" % (nd.get("out"), role, name), nd)
    for name, role in ((a_z, "a zp"), (y_z, "output zp")):
        if name not in consts:
            raise _xerr("E_INT8_OP_UNSUPPORTED",
                        "%s: qmm missing %s const %r" % (nd.get("out"), role, name), nd)
    # Compile route is scalar-only for activation quantization: the qconv plan
    # build reads a_scale/a_zp as element [0] (build_plan in
    # xmnpu_int8_device.py). The importer accepts per-row a_scale/a_zp (same
    # shape) and the semantic route handles them correctly via numpy broadcast,
    # but no compile implementation exists — fail closed instead of silently
    # approximating with a_scale[0] (Q58 audit P1). Weight per-channel b_scale
    # (size==N) and scalar y_scale stay supported as before.
    for name, role in ((a_s, "a_scale"), (a_z, "a_zp")):
        arr = np.asarray(consts[name])
        if arr.size != 1:
            raise _xerr("E_INT8_OP_UNSUPPORTED",
                        "%s: qmm %s %r size %d != 1: compile route supports scalar "
                        "(per-tensor) a_scale/a_zp only; per-row activation "
                        "quantization is accepted by the importer and handled by "
                        "the semantic route but has no compile path yet"
                        % (nd.get("out"), role, name, arr.size), nd,
                        hint="use scalar a_scale/a_zp for the compile route; "
                             "interpret_ir remains the exact semantic reference")

    fake_consts = dict(consts)
    fake_consts["__qmm_w"] = np.ascontiguousarray(w_kn.T.reshape(N, K, 1, 1)).astype(np.int8)
    fake_consts["__qmm_ws"] = np.ascontiguousarray(ws_arr)
    fake_consts["__qmm_wzp"] = np.zeros(N, dtype=np.int8)
    fake_meta = dict(buffers)
    fake_meta[a] = dict(am, shape=[1, K, M, 1], physical_shape=[1, M, 1, K],
                        layout="NHWC")
    fake_meta[nd["out"]] = dict(om, shape=[1, N, M, 1], physical_shape=[1, M, 1, N],
                                layout="NHWC")
    fake_nd = {
        "op": "qconv_i8", "name": nd.get("name", ""), "out": nd["out"],
        "in": [a, a_s, a_z, "__qmm_w", "__qmm_ws", "__qmm_wzp", y_s, y_z],
        "attrs": {"pads": [0, 0, 0, 0], "strides": [1, 1], "dilations": [1, 1],
                  "group": 1, "kernel_shape": [1, 1], "auto_pad": "NOTSET",
                  "x_shape": [1, K, M, 1], "w_shape": [N, K, 1, 1]},
    }
    m = {"env": {a: np.zeros(max(1, M * K), dtype=np.uint8)}}
    try:
        sub, _plan = build_qconv_ir(m, fake_nd, fake_consts, fake_meta,
                                    w_mode="replicated")
    except SystemExit as exc:
        raise _xerr("E_INT8_OP_UNSUPPORTED",
                    "%s: qmm plan build failed: %s" % (nd.get("out"), exc), nd) from exc
    return sub, {"x": a}, {nd["out"]: nd["out"]}


def _build_qgap(nd, buffers, consts, idx):
    from xmnpu_int8_ops_proto import _DdB, _copy2d, _zero_input, _tile
    ins = nd.get("in") or []
    if len(ins) != 5:
        raise _xerr("E_INT8_OP_UNSUPPORTED",
                    "%s: qgap_u8 expects 5 inputs [x,xscale,xzp,yscale,yzp], got %d"
                    % (nd.get("out"), len(ins)), nd)
    x, xs_n, xz_n, ys_n, yz_n = ins
    attrs = nd.get("attrs") or {}
    if int(attrs.get("channels_last", 0) or 0) != 0:
        raise _xerr("E_INT8_OP_UNSUPPORTED",
                    "%s: QLinearGlobalAveragePool channels_last=1 is not covered (only NCHW logical/channels_last=0)"
                    % nd.get("out"), nd)
    xm = buffers.get(x)
    om = buffers.get(nd["out"])
    if not isinstance(xm, dict) or not isinstance(om, dict):
        raise _xerr("E_INT8_OP_UNSUPPORTED",
                    "%s: qgap missing input/output metadata" % nd.get("out"), nd)
    if str(xm.get("dtype")) != "u8" or str(om.get("dtype")) != "u8":
        raise _xerr("E_INT8_OP_UNSUPPORTED",
                    "%s: qgap only supports u8 input/output, got %s/%s"
                    % (nd.get("out"), xm.get("dtype"), om.get("dtype")), nd)
    xp = [int(v) for v in (xm.get("physical_shape") or [])]
    if len(xp) != 4 or str(xm.get("layout", "")) != "NHWC":
        raise _xerr("E_INT8_OP_UNSUPPORTED",
                    "%s: qgap expects rank-4 NHWC physical input, got layout=%r shape=%r"
                    % (nd.get("out"), xm.get("layout"), xm.get("shape")), nd)
    N, H, W, C = xp
    if N != 1:
        raise _xerr("E_INT8_OP_UNSUPPORTED",
                    "%s: qgap batch=%d is not covered (batch=1 only)" % (nd.get("out"), N), nd)
    op = [int(v) for v in (om.get("physical_shape") or [])]
    if len(op) == 4 and op != [1, 1, 1, C]:
        raise _xerr("E_INT8_OP_UNSUPPORTED",
                    "%s: qgap output physical shape %r != [1,1,1,%d]"
                    % (nd.get("out"), op, C), nd)
    xs = _scalar_const(consts, xs_n, "input scale", nd, positive=True)
    ys = _scalar_const(consts, ys_n, "output scale", nd, positive=True)
    xzp = _scalar_const(consts, xz_n, "input zero_point", nd, integer=True)
    yzp = _scalar_const(consts, yz_n, "output zero_point", nd, integer=True)
    n_sp = H * W
    if n_sp <= 0 or C <= 0:
        raise _xerr("E_INT8_OP_UNSUPPORTED", "%s: qgap empty spatial/channel" % nd.get("out"), nd)
    Lpad = ((C + 511) // 512) * 512
    R = Lpad // 512
    nodes = []
    inputs = [_zero_input("gap_zero", Lpad * 4)]
    rowf = []
    for k in range(n_sp):
        row = "gap_row%d" % k
        rf = "gap_rowf%d" % k
        nodes.append(_copy2d("x", row, "u8", 1, C, C, Lpad, k * C, 0))
        nodes.append({"op": "dense_u8_f32", "in": [row], "out": rf, "len": Lpad})
        rowf.append(rf)
    cur = rowf[0]
    for k in range(1, n_sp):
        nxt = "gap_sum%d" % k
        nodes.append(_tile("add", cur, rowf[k], nxt, Lpad, "f32"))
        cur = nxt
    sub = "gap_sub"
    nodes.append({"op": "elem_affine_f32", "in": [cur], "out": sub,
                  "len": Lpad, "ka": 1.0, "kb": 0.0,
                  "bias": float(-n_sp * xzp)})
    dd = _DdB(nodes, "gapdd", "gap_zero", Lpad)
    r = float(np.float64(xs) / np.float64(n_sp) / np.float64(ys))
    rh = np.float32(r)
    rl = np.float32(r - float(rh))
    ph, pl = dd.two_prod_const(sub, float(rh))
    qh, ql = dd.two_prod_const(sub, float(rl))
    mh, ml = dd.dd_add_qadd(ph, pl, qh, ql)
    if yzp != 0:
        yv = np.full(Lpad, np.float32(yzp), dtype=np.float32)
        inputs.append({"name": "gap_yzp", "bytes": Lpad * 4,
                       "init": "hex:" + np.ascontiguousarray(yv).tobytes().hex()})
        h2, l2 = dd.dd_add_qadd(mh, ml, "gap_yzp", "gap_zero")
    else:
        h2, l2 = mh, ml
    rind = dd.rint(h2, l2)
    nodes.append({"op": "stock_quant_f32_u8", "in": [rind], "out": "gap_qout",
                  "len": Lpad, "W": 512, "R": R, "scale": 1.0, "zp": 0,
                  # int8 路径显式绑定 stock_quant 内核所在 ELF；避免与
                  # quant_u8 共用的 kernels/quant.elf 在 flat 目录重名冲突。
                  "elf": "quant_stock.elf"})
    nodes.append(_copy2d("gap_qout", "out", "u8", 1, C, C, C, 0, 0))
    return {"inputs": inputs, "nodes": nodes, "outputs": ["out"]}, {"x": x}, {"out": nd["out"]}


def _build_reshape(nd, buffers, consts, idx):
    ins = nd.get("in") or []
    if len(ins) != 1:
        raise _xerr("E_INT8_OP_UNSUPPORTED",
                    "%s: reshape_f32 expects 1 input, got %d" % (nd.get("out"), len(ins)), nd)
    x = ins[0]
    xm = buffers.get(x)
    om = buffers.get(nd["out"])
    if not isinstance(xm, dict) or not isinstance(om, dict):
        raise _xerr("E_INT8_OP_UNSUPPORTED",
                    "%s: reshape missing buffer metadata" % nd.get("out"), nd)
    dt = str(xm.get("dtype"))
    if dt != str(om.get("dtype")):
        raise _xerr("E_INT8_OP_UNSUPPORTED",
                    "%s: reshape dtype change %s -> %s is not covered"
                    % (nd.get("out"), xm.get("dtype"), om.get("dtype")), nd)
    if dt not in ("u8", "i8", "f16", "f32"):
        raise _xerr("E_INT8_OP_UNSUPPORTED",
                    "%s: reshape dtype %r is not covered" % (nd.get("out"), dt), nd)
    xshape = [int(v) for v in (xm.get("shape") or [])]
    oshape = [int(v) for v in (om.get("shape") or [])]
    if not xshape or not oshape:
        raise _xerr("E_INT8_OP_UNSUPPORTED",
                    "%s: reshape needs logical shapes, got %r -> %r"
                    % (nd.get("out"), xshape, oshape), nd)
    nx = int(np.prod(xshape))
    no = int(np.prod(oshape))
    if nx != no:
        raise _xerr("E_INT8_OP_UNSUPPORTED",
                    "%s: reshape element count %d -> %d is not byte-preserving"
                    % (nd.get("out"), nx, no), nd)
    if _meta_nbytes(xm) != _meta_nbytes(om):
        raise _xerr("E_INT8_OP_UNSUPPORTED",
                    "%s: reshape physical bytes %d -> %d differ"
                    % (nd.get("out"), _meta_nbytes(xm), _meta_nbytes(om)), nd)
    xl = str(xm.get("layout") or "logical")
    ol = str(om.get("layout") or "logical")
    # Byte-preserving special cases: non-NHWC layouts have physical == logical;
    # NHWC is logically NCHW.  A layout change is still byte-identical when
    # the NCHW transpose only moves singleton axes (common H=W=1 or C=1).
    fast = False
    if xl != "NHWC" and ol != "NHWC":
        fast = True
    elif xl == "NHWC" and ol == "NHWC" and xshape == oshape:
        fast = True
    elif (xl == "NHWC" and ol != "NHWC" and len(xshape) == 4
          and (xshape[1] == 1 or xshape[2] * xshape[3] == 1)):
        fast = True
    elif (xl != "NHWC" and ol == "NHWC" and len(oshape) == 4
          and (oshape[1] == 1 or oshape[2] * oshape[3] == 1)):
        fast = True
    nodes = []
    if fast:
        if no <= 65535:
            # Preserve the original single copy2d shape for the byte-identical
            # cases (e.g. mobilenetv2_int8's [1,1280,1,1] NHWC -> [1,1280] NC
            # reshape), keeping existing frozen plans byte-stable.
            nodes.append({"op": "copy2d", "in": [x], "out": "out", "dtype": dt,
                          "rows": 1, "copy": no, "src_row": no, "dst_row": no,
                          "src_off": 0, "dst_off": 0})
        else:
            nodes.extend(_flat_copy_nodes(x, "out", dt, no))
    else:
        cur = x
        if xl == "NHWC":
            if len(xshape) != 4:
                raise _xerr("E_INT8_OP_UNSUPPORTED",
                            "%s: NHWC reshape input is not rank-4: %r"
                            % (nd.get("out"), xshape), nd)
            tn = "rs_nchw"
            nodes.append({"op": "layout_transpose_nhwc_nchw", "in": [cur],
                          "out": tn, "n": xshape[0], "h": xshape[2],
                          "w": xshape[3], "c": xshape[1], "dtype": dt})
            cur = tn
        if ol == "NHWC":
            if len(oshape) != 4:
                raise _xerr("E_INT8_OP_UNSUPPORTED",
                            "%s: NHWC reshape output is not rank-4: %r"
                            % (nd.get("out"), oshape), nd)
            nodes.append({"op": "layout_transpose_nchw_nhwc", "in": [cur],
                          "out": "out", "n": oshape[0], "h": oshape[2],
                          "w": oshape[3], "c": oshape[1], "dtype": dt})
        else:
            nodes.extend(_flat_copy_nodes(cur, "out", dt, no))
    sub = {"inputs": [], "nodes": nodes, "outputs": ["out"]}
    _dry_expand(sub, nd, "reshape_f32")
    return sub, {x: x}, {"out": nd["out"]}


def _flat_copy_nodes(src, dst, dtype, nelems, prefix="cp"):
    """Contiguous copy as <=60000-row copy2d bands (TMA u16 row limit)."""
    nodes = []
    s0 = 0
    while s0 < int(nelems):
        rows = min(60000, int(nelems) - s0)
        nodes.append({"op": "copy2d", "in": [src], "out": dst, "dtype": dtype,
                      "rows": rows, "copy": 1, "src_row": 1, "dst_row": 1,
                      "src_off": s0, "dst_off": s0})
        s0 += rows
    return nodes


def _dry_expand(sub, nd, what):
    """Validate that existing LO/PL expanders accept the generated sub-IR."""
    import xmnpu_kernels_pool as PL
    import xmnpu_layout_ops as LO
    try:
        tmp = LO.expand_ir({
            "inputs": [dict(it) for it in sub.get("inputs", [])],
            "nodes": [dict(n) for n in sub.get("nodes", [])],
        })
        PL.expand_ir(tmp)
    except (Exception, SystemExit) as exc:
        raise _xerr(
            "E_INT8_OP_UNSUPPORTED",
            "%s: %s is not covered by the existing GC/LO/PL primitives: %s"
            % (nd.get("out"), what, exc), nd,
            hint="only validated layout/pool shapes are lowered offline; "
                 "no new kernel/ELF is generated and no plan is emitted; "
                 "keep using interpret_ir for the exact semantic reference",
        ) from exc


def _build_transpose(nd, buffers, consts, idx):
    ins = nd.get("in") or []
    if len(ins) != 1:
        raise _xerr("E_INT8_OP_UNSUPPORTED",
                    "%s: transpose_f32 expects 1 input, got %d"
                    % (nd.get("out"), len(ins)), nd)
    x = ins[0]
    xm = buffers.get(x)
    om = buffers.get(nd["out"])
    if not isinstance(xm, dict) or not isinstance(om, dict):
        raise _xerr("E_INT8_OP_UNSUPPORTED",
                    "%s: transpose missing buffer metadata" % nd.get("out"), nd)
    dt = str(xm.get("dtype"))
    if dt != str(om.get("dtype")):
        raise _xerr("E_INT8_OP_UNSUPPORTED",
                    "%s: transpose dtype change %s -> %s is not covered"
                    % (nd.get("out"), dt, om.get("dtype")), nd)
    if dt not in ("u8", "i8", "f16", "f32"):
        raise _xerr("E_INT8_OP_UNSUPPORTED",
                    "%s: transpose dtype %r is not covered" % (nd.get("out"), dt), nd)
    xshape = [int(v) for v in (xm.get("shape") or [])]
    oshape = [int(v) for v in (om.get("shape") or [])]
    attrs = nd.get("attrs") or {}
    perm = [int(v) for v in (attrs.get("perm") or [])]
    r = len(xshape)
    if not xshape or len(perm) != r or sorted(perm) != list(range(r)):
        raise _xerr("E_INT8_OP_UNSUPPORTED",
                    "%s: transpose perm %r is not a permutation of rank %d"
                    % (nd.get("out"), perm, r), nd)
    if oshape != [xshape[p] for p in perm]:
        raise _xerr("E_INT8_OP_UNSUPPORTED",
                    "%s: transpose output shape %r != input %r perm %r"
                    % (nd.get("out"), oshape, xshape, perm), nd)
    if r > 5:
        raise _xerr("E_INT8_OP_UNSUPPORTED",
                    "%s: transpose rank %d > 5 is not covered by layout_transpose"
                    % (nd.get("out"), r), nd)
    if _meta_nbytes(xm) != _meta_nbytes(om):
        raise _xerr("E_INT8_OP_UNSUPPORTED",
                    "%s: transpose byte size changed" % nd.get("out"), nd)
    xl = str(xm.get("layout") or "logical")
    ol = str(om.get("layout") or "logical")
    nodes = []
    cur = x
    if xl == "NHWC":
        if len(xshape) != 4:
            raise _xerr("E_INT8_OP_UNSUPPORTED",
                        "%s: NHWC transpose input is not rank-4: %r"
                        % (nd.get("out"), xshape), nd)
        nodes.append({"op": "layout_transpose_nhwc_nchw", "in": [cur],
                      "out": "tr_nchw", "n": xshape[0], "h": xshape[2],
                      "w": xshape[3], "c": xshape[1], "dtype": dt})
        cur = "tr_nchw"
    if ol == "NHWC":
        if len(oshape) != 4:
            raise _xerr("E_INT8_OP_UNSUPPORTED",
                        "%s: NHWC transpose output is not rank-4: %r"
                        % (nd.get("out"), oshape), nd)
        nodes.append({"op": "layout_transpose", "in": [cur], "out": "tr_log",
                      "dims": xshape, "perm": perm, "dtype": dt})
        nodes.append({"op": "layout_transpose_nchw_nhwc", "in": ["tr_log"],
                      "out": "out", "n": oshape[0], "h": oshape[2],
                      "w": oshape[3], "c": oshape[1], "dtype": dt})
    else:
        nodes.append({"op": "layout_transpose", "in": [cur], "out": "out",
                      "dims": xshape, "perm": perm, "dtype": dt})
    sub = {"inputs": [], "nodes": nodes, "outputs": ["out"]}
    _dry_expand(sub, nd, "transpose_f32")
    return sub, {x: x}, {"out": nd["out"]}


def _build_concat(nd, buffers, consts, idx):
    ins = [str(v) for v in (nd.get("in") or [])]
    if not ins:
        raise _xerr("E_INT8_OP_UNSUPPORTED",
                    "%s: concat_f32 has no inputs" % nd.get("out"), nd)
    xms = [buffers.get(s) for s in ins]
    om = buffers.get(nd["out"])
    if any(not isinstance(m, dict) for m in xms) or not isinstance(om, dict):
        raise _xerr("E_INT8_OP_UNSUPPORTED",
                    "%s: concat missing buffer metadata" % nd.get("out"), nd)
    dt = str(xms[0].get("dtype"))
    if dt not in ("u8", "i8", "f16", "f32"):
        raise _xerr("E_INT8_OP_UNSUPPORTED",
                    "%s: concat dtype %r is not covered" % (nd.get("out"), dt), nd)
    if any(str(m.get("dtype")) != dt for m in xms) or str(om.get("dtype")) != dt:
        raise _xerr("E_INT8_OP_UNSUPPORTED",
                    "%s: concat requires identical input/output dtype %s"
                    % (nd.get("out"), dt), nd)
    shapes = [[int(v) for v in (m.get("shape") or [])] for m in xms]
    oshape = [int(v) for v in (om.get("shape") or [])]
    attrs = nd.get("attrs") or {}
    if (any(len(sh) != 4 for sh in shapes) or len(oshape) != 4
            or any(str(m.get("layout")) != "NHWC" for m in xms)
            or str(om.get("layout")) != "NHWC"):
        raise _xerr(
            "E_INT8_OP_UNSUPPORTED",
            "%s: concat_f32 native lowering covers only rank-4 NHWC inputs/outputs, "
            "got layouts=%r" % (nd.get("out"), [m.get("layout") for m in xms] + [om.get("layout")]),
            nd, hint="semantic interpret_ir remains the exact reference for other layouts")
    axis = int(attrs.get("axis", 0))
    if axis < -4 or axis >= 4:
        raise _xerr("E_INT8_OP_UNSUPPORTED",
                    "%s: concat axis %d out of range for rank 4" % (nd.get("out"), axis), nd)
    axis %= 4
    if axis != 1:
        raise _xerr(
            "E_INT8_OP_UNSUPPORTED",
            "%s: concat_f32 native lowering covers channel axis=1 (NHWC), got axis=%d"
            % (nd.get("out"), axis), nd,
            hint="other axes need a generic row-major concat lowering; "
                 "semantic interpret_ir remains the exact reference")
    N, C0, H, W = shapes[0]
    cs = []
    for sh in shapes:
        if sh[0] != N or sh[2] != H or sh[3] != W:
            raise _xerr("E_INT8_OP_UNSUPPORTED",
                        "%s: concat non-channel dims mismatch %r vs %r"
                        % (nd.get("out"), sh, shapes[0]), nd)
        cs.append(sh[1])
    total_c = int(sum(cs))
    if oshape != [N, total_c, H, W]:
        raise _xerr("E_INT8_OP_UNSUPPORTED",
                    "%s: concat output shape %r != %r"
                    % (nd.get("out"), oshape, [N, total_c, H, W]), nd)
    offs = []
    acc = 0
    for c in cs:
        offs.append(acc)
        acc += c
    node = {"op": "layout_channel_concat", "in": ins, "out": "out",
            "n": N, "h": H, "w": W, "cs": cs, "src_cs": cs,
            "dst_c": total_c, "dst_offsets": offs, "dtype": dt}
    sub = {"inputs": [], "nodes": [node], "outputs": ["out"]}
    _dry_expand(sub, nd, "concat_f32")
    return sub, {s: s for s in ins}, {"out": nd["out"]}


def _build_split(nd, buffers, consts, idx):
    ins = [str(v) for v in (nd.get("in") or [])]
    outs = [str(v) for v in (nd.get("outs") or [])]
    if len(ins) != 1 or not outs:
        raise _xerr("E_INT8_OP_UNSUPPORTED",
                    "%s: split_f32 expects 1 input and outs=[...]"
                    % nd.get("out", nd.get("name")), nd)
    x = ins[0]
    xm = buffers.get(x)
    oms = [buffers.get(o) for o in outs]
    if not isinstance(xm, dict) or any(not isinstance(m, dict) for m in oms):
        raise _xerr("E_INT8_OP_UNSUPPORTED",
                    "%s: split missing buffer metadata" % nd.get("name", x), nd)
    dt = str(xm.get("dtype"))
    if dt not in ("u8", "i8", "f16", "f32"):
        raise _xerr("E_INT8_OP_UNSUPPORTED",
                    "%s: split dtype %r is not covered" % (nd.get("name"), dt), nd)
    if any(str(m.get("dtype")) != dt for m in oms):
        raise _xerr("E_INT8_OP_UNSUPPORTED",
                    "%s: split output dtype mismatch (input %s)"
                    % (nd.get("name"), dt), nd)
    xshape = [int(v) for v in (xm.get("shape") or [])]
    attrs = nd.get("attrs") or {}
    if len(xshape) != 4 or str(xm.get("layout")) != "NHWC":
        raise _xerr(
            "E_INT8_OP_UNSUPPORTED",
            "%s: split_f32 native lowering covers only rank-4 NHWC input, got %r/%r"
            % (nd.get("name"), xm.get("layout"), xshape), nd,
            hint="semantic interpret_ir remains the exact reference for other layouts")
    axis = int(attrs.get("axis"))
    if axis < -4 or axis >= 4:
        raise _xerr("E_INT8_OP_UNSUPPORTED",
                    "%s: split axis %d out of range for rank 4" % (nd.get("name"), axis), nd)
    axis %= 4
    if axis != 1:
        raise _xerr(
            "E_INT8_OP_UNSUPPORTED",
            "%s: split_f32 native lowering covers channel axis=1 (NHWC), got axis=%d"
            % (nd.get("name"), axis), nd,
            hint="other axes need a generic row-major split lowering; "
                 "semantic interpret_ir remains the exact reference")
    N, C, H, W = xshape
    parts = attrs.get("split")
    if parts is None:
        if len(outs) == 0 or C % len(outs) != 0:
            raise _xerr("E_INT8_OP_UNSUPPORTED",
                        "%s: equal split of C=%d into %d outputs is not integral"
                        % (nd.get("name"), C, len(outs)), nd)
        parts = [C // len(outs)] * len(outs)
    else:
        parts = [int(v) for v in parts]
    if len(parts) != len(outs) or any(p < 1 for p in parts) or sum(parts) != C:
        raise _xerr("E_INT8_OP_UNSUPPORTED",
                    "%s: split parts %r invalid for C=%d / %d outs"
                    % (nd.get("name"), parts, C, len(outs)), nd)
    for k, (o, p, m) in enumerate(zip(outs, parts, oms)):
        if str(m.get("layout")) != "NHWC":
            raise _xerr("E_INT8_OP_UNSUPPORTED",
                        "%s: split output %r layout %r is not NHWC"
                        % (nd.get("name"), o, m.get("layout")), nd)
        if [int(v) for v in (m.get("shape") or [])] != [N, p, H, W]:
            raise _xerr("E_INT8_OP_UNSUPPORTED",
                        "%s: split output %r shape %r != %r"
                        % (nd.get("name"), o, m.get("shape"), [N, p, H, W]), nd)
    offs = []
    acc = 0
    for p in parts:
        offs.append(acc)
        acc += p
    locals_ = ["sp_out_%d" % k for k in range(len(outs))]
    node = {"op": "layout_channel_split", "in": [x], "outs": locals_,
            "n": N, "h": H, "w": W, "c_in": C, "parts": parts,
            "ch_offsets": offs, "dtype": dt}
    sub = {"inputs": [], "nodes": [node], "outputs": list(locals_)}
    _dry_expand(sub, nd, "split_f32")
    return sub, {x: x}, {locals_[k]: outs[k] for k in range(len(outs))}


def _build_reduce_mean(nd, buffers, consts, idx):
    ins = [str(v) for v in (nd.get("in") or [])]
    if len(ins) != 1:
        raise _xerr("E_INT8_OP_UNSUPPORTED",
                    "%s: reduce_mean_f32 expects 1 input, got %d"
                    % (nd.get("out"), len(ins)), nd)
    x = ins[0]
    xm = buffers.get(x)
    om = buffers.get(nd["out"])
    if not isinstance(xm, dict) or not isinstance(om, dict):
        raise _xerr("E_INT8_OP_UNSUPPORTED",
                    "%s: reduce_mean missing buffer metadata" % nd.get("out"), nd)
    if str(xm.get("dtype")) != "f32" or str(om.get("dtype")) != "f32":
        raise _xerr("E_INT8_OP_UNSUPPORTED",
                    "%s: reduce_mean_f32 only supports f32, got %s -> %s"
                    % (nd.get("out"), xm.get("dtype"), om.get("dtype")), nd)
    xshape = [int(v) for v in (xm.get("shape") or [])]
    oshape = [int(v) for v in (om.get("shape") or [])]
    if len(xshape) != 4 or str(xm.get("layout")) != "NHWC":
        raise _xerr(
            "E_INT8_OP_UNSUPPORTED",
            "%s: reduce_mean_f32 native lowering covers rank-4 NHWC f32 input only, "
            "got %r/%r" % (nd.get("out"), xm.get("layout"), xshape), nd,
            hint="semantic interpret_ir remains the exact reference for other layouts")
    attrs = nd.get("attrs") or {}
    axes = attrs.get("axes")
    if axes is None:
        raise _xerr("E_INT8_OP_UNSUPPORTED",
                    "%s: reduce_mean without explicit axes is not covered" % nd.get("out"), nd)
    axes = [int(a) for a in axes]
    norm = []
    for a in axes:
        if a < -4 or a >= 4:
            raise _xerr("E_INT8_OP_UNSUPPORTED",
                        "%s: reduce_mean axis %d out of range for rank 4"
                        % (nd.get("out"), a), nd)
        norm.append(a % 4)
    if sorted(set(norm)) != [2, 3]:
        raise _xerr(
            "E_INT8_OP_UNSUPPORTED",
            "%s: reduce_mean_f32 native lowering covers axes [2,3] (H,W), got %r"
            % (nd.get("out"), axes), nd,
            hint="only the validated spatial-mean recipe is lowered; "
                 "semantic interpret_ir remains the exact reference")
    keepdims = int(attrs.get("keepdims", 1) or 0)
    if keepdims not in (0, 1):
        raise _xerr("E_INT8_OP_UNSUPPORTED",
                    "%s: reduce_mean_f32 native lowering covers keepdims in {0,1}, got %r"
                    % (nd.get("out"), attrs.get("keepdims")), nd)
    N, C, H, W = xshape
    if N != 1:
        raise _xerr("E_INT8_OP_UNSUPPORTED",
                    "%s: reduce_mean_f32 native lowering covers batch N=1 only, got %d"
                    % (nd.get("out"), N), nd)
    if keepdims == 0:
        exp_shape = [1, C]
        ok_layout = str(om.get("layout")) in ("NC", "logical")
        layout_hint = "[1,%d]/NC" % C
    else:
        # keepdims=1 for NCHW logical rank-4 mean over H,W -> [1,C,1,1].
        # NHWC physical buffer is [1,1,1,C] (same flat C elements as keepdims=0).
        exp_shape = [1, C, 1, 1]
        ok_layout = str(om.get("layout")) == "NHWC"
        layout_hint = "[1,%d,1,1]/NHWC" % C
    if [int(v) for v in oshape] != exp_shape or not ok_layout:
        raise _xerr("E_INT8_OP_UNSUPPORTED",
                    "%s: reduce_mean output shape/layout %r/%r != %s (keepdims=%d)"
                    % (nd.get("out"), oshape, om.get("layout"), layout_hint, keepdims), nd)
    n_sp = H * W
    if n_sp < 1 or C < 1:
        raise _xerr("E_INT8_OP_UNSUPPORTED",
                    "%s: reduce_mean empty spatial/channel" % nd.get("out"), nd)
    n_el = ((C + 511) // 512) * 512
    inputs = []

    def const_vec(name, value):
        arr = np.full(n_el, np.float32(value), dtype=np.float32)
        inputs.append({"name": name, "bytes": n_el * 4,
                       "init": "hex:" + np.ascontiguousarray(arr).tobytes().hex()})
        return name

    nodes = []

    def tile(op, a, b, out, length):
        return {"op": "tile_%s_f32" % op, "in": [a, b], "out": out,
                "len": int(length), "dtype": "f32"}

    planes = []
    for k in range(n_sp):
        pn = "rm_plane_%d" % k
        nodes.append({"op": "copy2d", "in": [x], "out": pn, "dtype": "f32",
                      "rows": 1, "copy": C, "src_row": C, "dst_row": C,
                      "src_off": k * C, "dst_off": 0})
        planes.append(pn)
    cur = planes[0]
    for k in range(1, n_sp):
        nxt = "rm_sum_%d" % k
        nodes.append(tile("add", cur, planes[k], nxt, C))
        cur = nxt
    ih = np.float32(np.float32(1.0) / np.float32(n_sp))
    c_ih = const_vec("rm_c_ih", ih)
    c_n = const_vec("rm_c_n", np.float32(n_sp))
    c_split = const_vec("rm_c_split", np.float32(4097.0))
    q0, p, c, t, ah, al = ("rm_q0", "rm_p", "rm_c", "rm_t", "rm_ah", "rm_al")
    e1, e2, e3, e = "rm_e1", "rm_e2", "rm_e3", "rm_e"
    r1, r, c2, q = "rm_r1", "rm_r", "rm_c2", "rm_q"
    nodes.append(tile("mul", cur, c_ih, q0, C))
    nodes.append(tile("mul", q0, c_n, p, C))
    nodes.append(tile("mul", q0, c_split, c, C))
    nodes.append(tile("sub", c, q0, t, C))
    nodes.append(tile("sub", c, t, ah, C))
    nodes.append(tile("sub", q0, ah, al, C))
    nodes.append(tile("mul", ah, c_n, e1, C))
    nodes.append(tile("sub", e1, p, e2, C))
    nodes.append(tile("mul", al, c_n, e3, C))
    nodes.append(tile("add", e2, e3, e, C))
    nodes.append(tile("sub", cur, p, r1, C))
    nodes.append(tile("sub", r1, e, r, C))
    nodes.append(tile("mul", r, c_ih, c2, C))
    nodes.append(tile("add", q0, c2, q, C))
    nodes.extend(_flat_copy_nodes(q, "out", "f32", C))
    sub = {"inputs": inputs, "nodes": nodes, "outputs": ["out"]}
    _dry_expand(sub, nd, "reduce_mean_f32")
    return sub, {x: x}, {"out": nd["out"]}


def _build_maxpool(nd, buffers, consts, idx):
    import xmnpu_kernels_pool as PL
    ins = [str(v) for v in (nd.get("in") or [])]
    if len(ins) != 1:
        raise _xerr("E_INT8_OP_UNSUPPORTED",
                    "%s: maxpool_u8 expects 1 input, got %d"
                    % (nd.get("out"), len(ins)), nd)
    x = ins[0]
    xm = buffers.get(x)
    om = buffers.get(nd["out"])
    if not isinstance(xm, dict) or not isinstance(om, dict):
        raise _xerr("E_INT8_OP_UNSUPPORTED",
                    "%s: maxpool missing buffer metadata" % nd.get("out"), nd)
    if str(xm.get("dtype")) != "u8" or str(om.get("dtype")) != "u8":
        raise _xerr(
            "E_INT8_OP_UNSUPPORTED",
            "%s: maxpool_u8 native lowering only supports u8 input/output, got %s/%s"
            % (nd.get("out"), xm.get("dtype"), om.get("dtype")), nd,
            hint="i8 signed max-pool would need signed-zero-padding semantics")
    xshape = [int(v) for v in (xm.get("shape") or [])]
    oshape = [int(v) for v in (om.get("shape") or [])]
    if (len(xshape) != 4 or str(xm.get("layout")) != "NHWC"
            or len(oshape) != 4 or str(om.get("layout")) != "NHWC"):
        raise _xerr(
            "E_INT8_OP_UNSUPPORTED",
            "%s: maxpool_u8 native lowering covers rank-4 NHWC only, got %r/%r -> %r/%r"
            % (nd.get("out"), xm.get("layout"), xshape, om.get("layout"), oshape), nd)
    N, C, H, W = xshape
    attrs = nd.get("attrs") or {}
    ks = attrs.get("kernel_shape")
    if not ks or len(ks) != 2:
        raise _xerr("E_INT8_OP_UNSUPPORTED",
                    "%s: maxpool kernel_shape must be 2-D, got %r"
                    % (nd.get("out"), ks), nd)
    kh, kw = int(ks[0]), int(ks[1])
    pads = [int(v) for v in (attrs.get("pads") or [0, 0, 0, 0])]
    if len(pads) != 4 or any(v < 0 for v in pads):
        raise _xerr("E_INT8_OP_UNSUPPORTED",
                    "%s: maxpool pads %r unsupported" % (nd.get("out"), pads), nd)
    strides = [int(v) for v in (attrs.get("strides") or [1, 1])]
    dil = [int(v) for v in (attrs.get("dilations") or [1, 1])]
    if len(strides) != 2 or len(dil) != 2 or any(v <= 0 for v in strides + dil):
        raise _xerr("E_INT8_OP_UNSUPPORTED",
                    "%s: maxpool strides/dilations invalid" % nd.get("out"), nd)
    if str(attrs.get("auto_pad", "NOTSET") or "NOTSET") not in ("NOTSET", ""):
        raise _xerr("E_INT8_OP_UNSUPPORTED",
                    "%s: maxpool auto_pad=%r is not covered"
                    % (nd.get("out"), attrs.get("auto_pad")), nd)
    if int(attrs.get("ceil_mode", 0) or 0) != 0:
        raise _xerr("E_INT8_OP_UNSUPPORTED",
                    "%s: maxpool ceil_mode=1 is not covered by the f16 pool primitive"
                    % nd.get("out"), nd)
    if dil != [1, 1]:
        raise _xerr("E_INT8_OP_UNSUPPORTED",
                    "%s: maxpool dilations=%r are not covered by the f16 pool primitive"
                    % (nd.get("out"), dil), nd)
    sh, sw = strides
    pt, pl, pb, pr = pads
    if H + pt + pb < kh or W + pl + pr < kw:
        raise _xerr("E_INT8_OP_UNSUPPORTED",
                    "%s: maxpool kernel larger than padded input" % nd.get("out"), nd)
    oh = (H + pt + pb - kh) // sh + 1
    ow = (W + pl + pr - kw) // sw + 1
    if oh < 1 or ow < 1 or oshape != [N, C, oh, ow]:
        raise _xerr("E_INT8_OP_UNSUPPORTED",
                    "%s: maxpool output shape %r != [%d,%d,%d,%d]"
                    % (nd.get("out"), oshape, N, C, oh, ow), nd)
    cp = ((C + 15) // 16) * 16
    pool_nd = {"op": "maxpool_f16", "in": ["mp_f16"], "out": "mp_pool",
               "dtype": "f16", "N": N, "H": H, "W": W, "C": C, "Cp": cp,
               "KH": kh, "KW": kw, "sh": sh, "sw": sw,
               "pt": pt, "pl": pl, "pb": pb, "pr": pr,
               "count_include_pad": 0, "dilation": 1, "ceil_mode": 0}
    try:
        PL.parse_pool(pool_nd)
    except (Exception, SystemExit) as exc:
        raise _xerr("E_INT8_OP_UNSUPPORTED",
                    "%s: maxpool geometry not supported by f16 pool primitive: %s"
                    % (nd.get("out"), exc), nd,
                    hint="u8 max pooling is lowered exactly through "
                         "channel_pad(u8->Cp) -> dense_u8_f16 -> maxpool_f16 -> "
                         "channel_slice -> dense_f16_f32 -> quant_u8; unsupported "
                         "pads/kernels/window geometry are refused, not approximated") from exc
    nelems = N * oh * ow * C
    nodes = [
        {"op": "layout_channel_pad", "in": [x], "out": "mp_pad",
         "n": N, "h": H, "w": W, "c_in": C, "c_pad": cp, "dtype": "u8"},
        {"op": "dense_u8_f16", "in": ["mp_pad"], "out": "mp_f16",
         "len": N * H * W * cp},
        pool_nd,
        {"op": "layout_channel_slice", "in": ["mp_pool"], "out": "mp_slice",
         "n": N, "h": oh, "w": ow, "c_in": cp, "c_out": C,
         "ch_off": 0, "dtype": "f16"},
        {"op": "dense_f16_f32", "in": ["mp_slice"], "out": "mp_f32",
         "len": nelems},
        {"op": "quant_u8", "in": ["mp_f32"], "out": "mp_sparse",
         "len": nelems},
    ]
    for s0 in range(0, nelems, 60000):
        rows = min(60000, nelems - s0)
        nodes.append({"op": "copy2d", "in": ["mp_sparse"], "out": "out",
                      "dtype": "u8", "rows": rows, "copy": 1,
                      "src_row": 4, "dst_row": 1,
                      "src_off": 4 * s0, "dst_off": s0})
    sub = {"inputs": [], "nodes": nodes, "outputs": ["out"]}
    _dry_expand(sub, nd, "maxpool_u8")
    return sub, {x: x}, {"out": nd["out"]}


def _merge_sub(state, idx, sub, data_in_map, out_map):
    """Rename one builder sub-IR's local names and merge into ``state``."""
    local_names = set()
    for it in sub.get("inputs", []) or []:
        local_names.add(it["name"])
    for n in sub.get("nodes", []) or []:
        for s in n.get("in", []) or []:
            local_names.add(s)
        if n.get("out"):
            local_names.add(n["out"])
        for s in n.get("outs", []) or []:
            local_names.add(s)
    rename = {}
    for name in sorted(local_names):
        if name in out_map:
            rename[name] = out_map[name]
        elif name in data_in_map:
            rename[name] = data_in_map[name]
        else:
            rename[name] = state["uniq"](name)
    for it in sub.get("inputs", []) or []:
        if it["name"] in data_in_map:
            # The semantic buffer is represented by the original graph input /
            # upstream producer / semantic const, not a duplicated local input.
            continue
        nm = rename[it["name"]]
        if nm in state["input_names"]:
            continue
        ni = dict(it)
        ni["name"] = nm
        state["inputs"].append(ni)
        state["input_names"].add(nm)
    for n in sub.get("nodes", []) or []:
        nn = dict(n)
        nn["in"] = [rename.get(s, s) for s in n.get("in", []) or []]
        if n.get("out"):
            nn["out"] = rename.get(n["out"], n["out"])
        if n.get("outs"):
            nn["outs"] = [rename.get(s, s) for s in n["outs"] or []]
        state["nodes"].append(nn)


def lower_graph(ir: Dict[str, Any]) -> int:
    """Expand the covered semantic int8 subset into GC primitives in place.

    Runs ``xmnpu_onnx_int8.lower_native_qdq`` first (idempotent), then expands
    ``qconv_i8`` (proto exactconv decomposition), ``qlinear_add_u8`` and
    ``qlinear_matmul_u8`` (proto DD pipelines; matmul as a 1x1 qconv),
    ``qgap_u8`` (proto DD global-average decomposition), ``reshape_f32``
    (layout-aware copy2d/NHWC transposes), ``transpose_f32`` / ``concat_f32``
    / ``split_f32`` (existing layout-op helpers expanded by GC/LO; shuffle
    NHWC channel semantics), ``maxpool_u8`` (channel pad + dense + existing
    f16 maxpool + dense + quant) and ``reduce_mean_f32`` (validated 49-plane
    sequential f32 sum + simple2 exact /N recipe for per-tensor u8 models;
    all existing kernels, no new ELF).  The local QDQ layout nodes produced
    by the first pass are preserved.

    Returns the number of expanded semantic nodes.  Unsupported nodes raise
    ``XmnpuError`` with ``E_INT8_*`` codes (no partial plan is produced by the
    caller); the semantic IR contract itself is unchanged and still interpretable
    through ``interpret_ir``.  ``ir['buffers']`` stays the semantic metadata
    table; only ``ir['nodes']`` / ``ir['inputs']`` are rewritten for compile.
    """
    n_qdq = I8.lower_native_qdq(ir)
    buffers = ir.get("buffers") or {}
    consts = _const_env(ir)
    used = set(buffers)
    for it in ir.get("inputs", []) or []:
        if isinstance(it, dict):
            used.add(str(it.get("name")))
    for nd in ir.get("nodes", []) or []:
        if nd.get("out"):
            used.add(str(nd["out"]))
        for s in nd.get("in", []) or []:
            used.add(str(s))

    def uniq(base: str) -> str:
        name = "g_" + str(base)
        if name not in used:
            used.add(name)
            return name
        i = 1
        while "%s_%d" % (name, i) in used:
            i += 1
        name = "%s_%d" % (name, i)
        used.add(name)
        return name

    state = {"nodes": [], "inputs": [], "input_names": set(), "uniq": uniq}
    counts: Dict[str, int] = {}
    for idx, nd in enumerate(ir.get("nodes", []) or []):
        op = nd.get("op")
        if op not in OPS or op in ("quant_u8_f32", "dequant_u8_f32"):
            if op in ("quant_u8_f32", "dequant_u8_f32"):
                raise _xerr(
                    "E_INT8_QDQ_UNSUPPORTED",
                    "semantic QDQ node %r was not converted to the native per-tensor "
                    "scalar f32 path" % (nd.get("out"),), nd,
                    hint="only per-tensor scalar f32 QuantizeLinear/DequantizeLinear "
                         "with matching u8/i8 dtype and constant scale/zp are covered")
            state["nodes"].append(nd)
            continue
        if op == "qconv_i8":
            sub, din, dout = _build_qconv(nd, buffers, consts, idx)
        elif op == "qlinear_add_u8":
            sub, din, dout = _build_qadd(nd, buffers, consts, idx)
        elif op == "qlinear_matmul_u8":
            sub, din, dout = _build_qmm(nd, buffers, consts, idx)
        elif op == "qgap_u8":
            sub, din, dout = _build_qgap(nd, buffers, consts, idx)
        elif op == "reshape_f32":
            sub, din, dout = _build_reshape(nd, buffers, consts, idx)
        elif op == "transpose_f32":
            sub, din, dout = _build_transpose(nd, buffers, consts, idx)
        elif op == "concat_f32":
            sub, din, dout = _build_concat(nd, buffers, consts, idx)
        elif op == "split_f32":
            sub, din, dout = _build_split(nd, buffers, consts, idx)
        elif op == "maxpool_u8":
            sub, din, dout = _build_maxpool(nd, buffers, consts, idx)
        elif op == "reduce_mean_f32":
            sub, din, dout = _build_reduce_mean(nd, buffers, consts, idx)
        else:
            raise _xerr(
                "E_INT8_OP_UNSUPPORTED",
                "semantic int8 op %r (%s) has no validated offline compile path yet"
                % (op, nd.get("out")), nd,
                hint="supported today: " + ", ".join(_SUPPORTED_OPS) +
                     "; keep using interpret_ir for the exact semantic reference")
        _merge_sub(state, idx, sub, din, dout)
        counts[str(op)] = counts.get(str(op), 0) + 1

    # Drop original constants that none of the final nodes references, but keep
    # every genuine graph input (metadata role=input) and every output buffer.
    refs = set()
    for nd in state["nodes"]:
        for s in nd.get("in", []) or []:
            refs.add(str(s))
    outputs = set(str(x) for x in (ir.get("outputs") or []))
    keep = []
    seen = set()
    for it in ir.get("inputs", []) or []:
        if not isinstance(it, dict):
            continue
        name = str(it.get("name"))
        role = str((buffers.get(name) or {}).get("role", ""))
        if name in refs or role == "input" or name in outputs:
            if name not in seen:
                keep.append(dict(it))
                seen.add(name)
    # Generated local inputs were already merged in state['inputs']; original
    # semantic consts that were consumed by the conversion are intentionally
    # dropped above (builders embed/flatten what they need).
    for it in state["inputs"]:
        name = str(it.get("name"))
        if name not in seen:
            keep.append(it)
            seen.add(name)
    ir["nodes"] = state["nodes"]
    ir["inputs"] = keep
    if counts or n_qdq:
        ir["lowering_stats"] = {"int8_expanded": counts,
                                "native_qdq": int(n_qdq)}
    return int(sum(counts.values())) + int(n_qdq)


def _const_env(ir: Dict[str, Any]) -> Dict[str, np.ndarray]:
    from xmnpu_int8_device import const_env_from_ir
    return const_env_from_ir(ir)


def semantic_ops_supported() -> tuple:
    """Covered semantic op names for diagnostics/tests."""
    return _SUPPORTED_OPS
