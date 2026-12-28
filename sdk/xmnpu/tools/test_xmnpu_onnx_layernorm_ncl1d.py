#!/usr/bin/env python3
"""P1 rank-3 LayerNormalization end-to-end host-lowering regression.

Scope: ONNX LayerNormalization on rank-3 tensors, static shape, single output
(Y only), f16 and f32 X, through xmnpu_onnx_importer (decomposition into
Cast/ReduceMean/Sub/Mul/ReduceMean/Add/Sqrt/Div/Mul[/Add]/Cast),
xmnpu_lowering (f16 pipeline) and the legacy xkg IR interpreter
(xmnpu_graph_compiler). Host-only: no device, no NPU, no guard/preflight,
no ELF/kernel/plan-ABI change.

Layouts exercised:
  * bare rank-3 graph input -> lowering's default NLC [N,L,C] linear layout
    (ONNX shape [N,C,L]); normalizing the last ONNX axis is the last physical
    axis, and axis=1 (ONNX axes {1,2}) normalizes both trailing dims.
  * Conv1d / BatchNormalization -> LayerNormalization: the producer makes the
    rank-3 input auto-lift to NCL [N,C,L] (physical NHWC [N,1,L,Cp] with
    Cp=align16(C)), so this is the true NCL path, including odd/non-16 C
    (C=5,17 -> Cp=16,32) and graph-IO NCL pack/unpack.

Semantics covered: axis=-1 (normalize L per (n,c)) primary; axis=1
(normalize the (C,L) pair per n) secondary; epsilon; Scale/B broadcast
[L], [1,C,1], [C,1], [N,C,L]; producers Conv1d, BatchNormalization; consumers
Relu, Add; graph output IO; large/small/constant amplitudes; negative
diagnostics (structured rejection, no silent wrong result).

References: independent numpy fp64 LayerNormalization (normalizes all axes
from `axis` to the last, matching ONNX) and ONNX Runtime (1.32) where the CPU
EP supports the model. onnx.reference is not used (known BatchNormalization
quirks). f16 tolerance is explicit and measured; f32 model input still runs
the f16 lowering pipeline, so it uses the same f16 tolerance.
"""
from __future__ import annotations

import copy
import os
import sys
import tempfile

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import xmnpu_graph_compiler as GC  # noqa: E402
import xmnpu_lowering as L  # noqa: E402
from xmnpu_ir import XmnpuError  # noqa: E402
from xmnpu_onnx_importer import import_onnx  # noqa: E402

try:
    import onnxruntime as ort
    _HAS_ORT = True
except Exception:  # pragma: no cover
    ort = None
    _HAS_ORT = False

PASS = 0
FAIL = 0


def check(name, cond, detail=""):
    global PASS, FAIL
    if cond:
        PASS += 1
        print("PASS  %s" % name)
    else:
        FAIL += 1
        print("FAIL  %s  %s" % (name, detail))
    return bool(cond)


# f16 output tolerance: the decomposition stages in f32 (stash_type=1) but
# every tensor in the P1 lowering pipeline is stored f16, so the result is
# f16-rounded and intermediate f16 rounding propagates into mean/var.  Budget
# is atol + rtol*|ref|; observed worst values are recorded in the test output
# and in notes/xmnpu-p1-layernorm-ncl1d.md.  ORT-vs-numpy (both references,
# ORT output itself f16) uses the same ballpark budget.
F16_ATOL = 5e-3
F16_RTOL = 5e-3


def _err_stats(got, ref):
    got = np.asarray(got, dtype=np.float64)
    ref = np.asarray(ref, dtype=np.float64)
    diff = np.abs(got - ref)
    limit = F16_ATOL + F16_RTOL * np.abs(ref)
    return float(diff.max()), bool(np.all(diff <= limit))


# ---------------------------------------------------------------- reference

def _ref_ln(x, axis=-1, scale=None, bias=None, eps=1e-5):
    """Independent numpy fp64 LayerNormalization reference.

    ONNX LayerNormalization normalizes over every axis from `axis` to the last
    axis (keepdims for mean/variance).  x is the ONNX tensor [N,C,L] (the
    lowering may reinterpret it as NLC internally; the element mapping is the
    same, so only the reduced axis set matters).  scale/bias broadcast per
    ONNX right-aligned numpy rules.
    """
    x = np.asarray(x, dtype=np.float64)
    rank = x.ndim
    a = axis if axis >= 0 else axis + rank
    axes = tuple(range(a, rank))
    mu = x.mean(axis=axes, keepdims=True)
    var = ((x - mu) ** 2).mean(axis=axes, keepdims=True)
    inv = 1.0 / np.sqrt(var + eps)
    y = (x - mu) * inv
    if scale is not None:
        y = y * np.asarray(scale, dtype=np.float64)
    if bias is not None:
        y = y + np.asarray(bias, dtype=np.float64)
    return y


def _ort_ref(model, feeds):
    """ONNX Runtime reference; returns the first output (or None if no ORT)."""
    if not _HAS_ORT:
        return None
    sess = ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"])
    out_name = sess.get_outputs()[0].name
    return sess.run([out_name], feeds)[0]


# ---------------------------------------------------------------- model build

def _make_ln_model(tmp, name, *, x_shape, axis, epsilon=1e-5, dtype=TensorProto.FLOAT16,
                   scale=None, bias=None, producer=None, consumer=None,
                   stash_type=None, opset=17, scale_dtype=None, check=True,
                   bn_mean=1.0):
    """Build an ONNX LayerNormalization model (optionally with a producer/consumer).

    producer: None | "conv1d" | "bn1d"  (rank-3 NCL [N,C,L] -> LN input)
    consumer: None | "relu" | "add"     (LN output -> extra op)
    scale_dtype: explicit numpy dtype for the Scale initializer (defaults to X dtype).
    """
    N, C, Ln = x_shape
    nodes, inits = [], []
    xdt = dtype
    f16 = (xdt == TensorProto.FLOAT16)

    def _init(nm, arr, dt=None):
        if dt is None:
            dt = np.float16 if f16 else np.float32
        a = np.asarray(arr, dtype=np.float32).astype(dt)
        inits.append(numpy_helper.from_array(a, nm))
        return nm

    ln_in = "x"
    if producer == "conv1d":
        w = np.ones((C, C, 1), dtype=np.float32)
        _init("conv_w", w)
        nodes.append(helper.make_node("Conv", ["x", "conv_w"], ["conv_out"],
                     kernel_shape=[1], pads=[0, 0], strides=[1], dilations=[1], group=1,
                     name="conv1d"))
        ln_in = "conv_out"
    elif producer == "bn1d":
        _init("bn_w", np.ones(C, dtype=np.float32))
        _init("bn_b", np.zeros(C, dtype=np.float32))
        _init("bn_rm", np.full(C, float(bn_mean), dtype=np.float32))
        _init("bn_va", np.ones(C, dtype=np.float32))
        nodes.append(helper.make_node("BatchNormalization",
                     ["x", "bn_w", "bn_b", "bn_rm", "bn_va"], ["bn_out"], name="bn1d"))
        ln_in = "bn_out"

    # ONNX LayerNormalization requires Scale (min 2 inputs); "bare" = Scale of ones.
    if scale is None:
        scale = np.ones([Ln] if int(axis) == -1 else [1, C, 1], dtype=np.float32)
    ln_inputs = [ln_in, _init("scale", scale, scale_dtype)]
    if bias is not None:
        ln_inputs.append(_init("bias", bias))
    attrs = dict(axis=int(axis), epsilon=float(epsilon))
    if stash_type is not None:
        attrs["stash_type"] = int(stash_type)
    nodes.append(helper.make_node("LayerNormalization", ln_inputs, ["ln_out"],
                 name="ln", **attrs))

    out_name, out_dt, out_shape = "ln_out", xdt, [N, C, Ln]
    if consumer == "relu":
        nodes.append(helper.make_node("Relu", ["ln_out"], ["y"], name="relu"))
        out_name = "y"
    elif consumer == "add":
        _init("add_b", np.ones([N, C, Ln], dtype=np.float32))
        nodes.append(helper.make_node("Add", ["ln_out", "add_b"], ["y"], name="add"))
        out_name = "y"

    graph = helper.make_graph(
        nodes, name,
        [helper.make_tensor_value_info("x", xdt, [N, C, Ln])],
        [helper.make_tensor_value_info(out_name, out_dt, out_shape)],
        inits,
    )
    m = helper.make_model(graph, opset_imports=[helper.make_opsetid("", opset)])
    m.ir_version = 8
    if check:
        onnx.checker.check_model(m)
    return m


def _run_ln(model, x):
    """Import -> lower -> interpret -> unpack; returns (out, res, io_in, io_out)."""
    g = import_onnx(model, fold_constants=True, verify=True)
    res = L.lower_graph(g, precision="f16")
    in_name = list(res.io_layout["inputs"].keys())[0]
    out_name = list(res.io_layout["outputs"].keys())[0]
    io_in = res.io_layout["inputs"][in_name]
    io_out = res.io_layout["outputs"][out_name]
    phys = L.pack_input(io_in, x)
    ir = copy.deepcopy(res.legacy_ir)
    patched = False
    for it in ir["inputs"]:
        if it["name"] == io_in["buffer"]:
            it["init"] = "hex:" + np.asarray(phys, dtype=np.uint8).tobytes().hex()
            patched = True
    assert patched, "input buffer %r not found in legacy_ir" % io_in["buffer"]
    comp = GC.compile_graph(ir)
    env = GC.interpret(ir, comp)
    got = L.unpack_output(io_out, env[io_out["buffer"]])
    return got, res, io_in, io_out


def _err_str(got, ref):
    mx, ok = _err_stats(got, ref)
    return mx, ok


def main():
    tmp = tempfile.mkdtemp(prefix="xmnpu_ln_ncl1d_")
    rng = np.random.default_rng(0)

    # ---- axis=-1 (normalize L per (n,c)), bare NLC, shape sweep ----
    # Includes N=1, C odd/non-16 (5,17 -> Cp=16,32), C=16, long L=33, L=1.
    for (N, C, Ln) in [(1, 8, 12), (2, 8, 12), (1, 5, 7), (2, 16, 33),
                       (1, 17, 3), (2, 5, 1), (1, 1, 1)]:
        x = rng.standard_normal((N, C, Ln)).astype(np.float16)
        m = _make_ln_model(tmp, "ln_axm1_%d_%d_%d" % (N, C, Ln), x_shape=(N, C, Ln), axis=-1)
        got, res, io_in, io_out = _run_ln(m, x)
        ref = _ref_ln(x, -1)
        mx, ok = _err_str(got, ref)
        check("LN axis=-1 N=%d C=%d L=%d shape+io" % (N, C, Ln),
              list(got.shape) == [N, C, Ln] and io_in["logical_layout"] == "linear"
              and io_out["logical_layout"] == "linear",
              "got=%s in=%s out=%s" % (got.shape, io_in.get("logical_layout"),
                                       io_out.get("logical_layout")))
        check("LN axis=-1 N=%d C=%d L=%d numeric (max=%.3e)" % (N, C, Ln, mx),
              ok, "max_abs=%g" % mx)

    # ---- axis=1 (normalize (C,L) per n), bare NLC ----
    for (N, C, Ln) in [(1, 8, 12), (2, 8, 12), (1, 5, 7), (2, 16, 33), (1, 17, 3)]:
        x = rng.standard_normal((N, C, Ln)).astype(np.float16)
        m = _make_ln_model(tmp, "ln_ax1_%d_%d_%d" % (N, C, Ln), x_shape=(N, C, Ln), axis=1)
        got, _, io_in, io_out = _run_ln(m, x)
        ref = _ref_ln(x, 1)
        mx, ok = _err_str(got, ref)
        check("LN axis=1 N=%d C=%d L=%d numeric (max=%.3e)" % (N, C, Ln, mx),
              ok, "max_abs=%g" % mx)

    # ---- Scale/B broadcast, bare axis=-1 (NLC internal) ----
    N, C, Ln = 2, 8, 12
    x = rng.standard_normal((N, C, Ln)).astype(np.float16)

    sc = rng.standard_normal((Ln,)).astype(np.float16)
    m = _make_ln_model(tmp, "ln_scale_L", x_shape=(N, C, Ln), axis=-1, scale=sc)
    got, _, _, _ = _run_ln(m, x)
    ref = _ref_ln(x, -1, scale=sc)
    mx, ok = _err_str(got, ref)
    check("LN axis=-1 Scale[L] numeric (max=%.3e)" % mx, ok, "max_abs=%g" % mx)

    sc = rng.standard_normal((1, C, 1)).astype(np.float16)
    m = _make_ln_model(tmp, "ln_scale_1C1", x_shape=(N, C, Ln), axis=-1, scale=sc)
    got, _, _, _ = _run_ln(m, x)
    ref = _ref_ln(x, -1, scale=sc)
    mx, ok = _err_str(got, ref)
    check("LN axis=-1 Scale[1,C,1] numeric (max=%.3e)" % mx, ok, "max_abs=%g" % mx)

    sc = rng.standard_normal((N, C, Ln)).astype(np.float16)
    m = _make_ln_model(tmp, "ln_scale_full", x_shape=(N, C, Ln), axis=-1, scale=sc)
    got, _, _, _ = _run_ln(m, x)
    ref = _ref_ln(x, -1, scale=sc)
    mx, ok = _err_str(got, ref)
    check("LN axis=-1 Scale[N,C,L] numeric (max=%.3e)" % mx, ok, "max_abs=%g" % mx)

    sc = rng.standard_normal((Ln,)).astype(np.float16)
    bi = rng.standard_normal((Ln,)).astype(np.float16)
    m = _make_ln_model(tmp, "ln_scale_bias_L", x_shape=(N, C, Ln), axis=-1, scale=sc, bias=bi)
    got, _, _, _ = _run_ln(m, x)
    ref = _ref_ln(x, -1, scale=sc, bias=bi)
    mx, ok = _err_str(got, ref)
    check("LN axis=-1 Scale[L]+Bias[L] numeric (max=%.3e)" % mx, ok, "max_abs=%g" % mx)

    # ---- Scale/B broadcast, bare axis=1 ----
    sc = rng.standard_normal((1, C, 1)).astype(np.float16)
    bi = rng.standard_normal((1, C, 1)).astype(np.float16)
    m = _make_ln_model(tmp, "ln_ax1_scale_bias", x_shape=(N, C, Ln), axis=1, scale=sc, bias=bi)
    got, _, _, _ = _run_ln(m, x)
    ref = _ref_ln(x, 1, scale=sc, bias=bi)
    mx, ok = _err_str(got, ref)
    check("LN axis=1 Scale[1,C,1]+Bias[1,C,1] numeric (max=%.3e)" % mx, ok, "max_abs=%g" % mx)

    sc = rng.standard_normal((Ln,)).astype(np.float16)
    m = _make_ln_model(tmp, "ln_ax1_scale_L", x_shape=(N, C, Ln), axis=1, scale=sc)
    got, _, _, _ = _run_ln(m, x)
    ref = _ref_ln(x, 1, scale=sc)
    mx, ok = _err_str(got, ref)
    check("LN axis=1 Scale[L] numeric (max=%.3e)" % mx, ok, "max_abs=%g" % mx)

    sc = rng.standard_normal((N, C, Ln)).astype(np.float16)
    m = _make_ln_model(tmp, "ln_ax1_scale_full", x_shape=(N, C, Ln), axis=1, scale=sc)
    got, _, _, _ = _run_ln(m, x)
    ref = _ref_ln(x, 1, scale=sc)
    mx, ok = _err_str(got, ref)
    check("LN axis=1 Scale[N,C,L] numeric (max=%.3e)" % mx, ok, "max_abs=%g" % mx)

    # ---- eps variations ----
    for eps in [1e-5, 1e-3, 1e-1]:
        x = rng.standard_normal((N, C, Ln)).astype(np.float16)
        m = _make_ln_model(tmp, "ln_eps_%g" % eps, x_shape=(N, C, Ln), axis=-1, epsilon=eps)
        got, _, _, _ = _run_ln(m, x)
        ref = _ref_ln(x, -1, eps=eps)
        mx, ok = _err_str(got, ref)
        check("LN axis=-1 eps=%g numeric (max=%.3e)" % (eps, mx), ok, "max_abs=%g" % mx)

    # ---- f32 model input: lowering pipeline is still f16 internally ----
    xf = rng.standard_normal((N, C, Ln)).astype(np.float32)
    m = _make_ln_model(tmp, "ln_f32", x_shape=(N, C, Ln), axis=-1, dtype=TensorProto.FLOAT)
    got, _, io_in, _ = _run_ln(m, xf)
    ref = _ref_ln(xf, -1)
    mx, ok = _err_str(got, ref)
    check("LN f32 input (f16 internal) axis=-1 numeric (max=%.3e)" % mx, ok,
          "max_abs=%g" % mx)

    # ---- chained producer: Conv1d -> LN (true NCL layout) ----
    x = rng.standard_normal((N, C, Ln)).astype(np.float16)
    conv_ref = np.einsum("ck,nkl->ncl", np.ones((C, C), dtype=np.float64),
                         x.astype(np.float64))
    for axis in (-1, 1):
        m = _make_ln_model(tmp, "ln_conv1d_ax%d" % axis, x_shape=(N, C, Ln), axis=axis,
                           producer="conv1d")
        got, _, io_in, io_out = _run_ln(m, x)
        ref = _ref_ln(conv_ref, axis)
        mx, ok = _err_str(got, ref)
        check("LN Conv1d->LN axis=%d shape+IO" % axis,
              list(got.shape) == [N, C, Ln] and io_in["logical_layout"] == "NCL"
              and io_out["logical_layout"] == "NCL",
              "got=%s in=%s out=%s" % (got.shape, io_in.get("logical_layout"),
                                       io_out.get("logical_layout")))
        check("LN Conv1d->LN axis=%d numeric (max=%.3e)" % (axis, mx), ok,
              "max_abs=%g" % mx)

    # Conv1d/BN1d with odd/non-16 C (Cpad) and non-square N,C,L.
    for (N2, C2, L2) in [(1, 5, 7), (2, 17, 3), (2, 1, 9)]:
        x2 = rng.standard_normal((N2, C2, L2)).astype(np.float16)
        conv2 = np.einsum("ck,nkl->ncl", np.ones((C2, C2), dtype=np.float64),
                          x2.astype(np.float64))
        for axis in (-1, 1):
            m = _make_ln_model(tmp, "ln_conv1d_%d_%d_%d_ax%d" % (N2, C2, L2, axis),
                               x_shape=(N2, C2, L2), axis=axis, producer="conv1d")
            got, _, io_in, io_out = _run_ln(m, x2)
            ref = _ref_ln(conv2, axis)
            mx, ok = _err_str(got, ref)
            check("LN Conv1d N=%d C=%d L=%d axis=%d NCL IO+numeric (max=%.3e)"
                  % (N2, C2, L2, axis, mx),
                  ok and io_in["logical_layout"] == "NCL"
                  and io_out["logical_layout"] == "NCL",
                  "max_abs=%g in=%s out=%s" % (mx, io_in.get("logical_layout"),
                                               io_out.get("logical_layout")))

    # ---- chained producer: BatchNormalization -> LN (true NCL layout) ----
    # BN with w=1,b=0,rm=1,va=1,eps=1e-5 maps x -> (x-1)/sqrt(1+eps); LN is
    # invariant to a shared affine shift/positive scale over the normalized
    # axes, so ref = LN(x) is exact semantics in fp64.
    x = rng.standard_normal((N, C, Ln)).astype(np.float16)
    for axis in (-1, 1):
        m = _make_ln_model(tmp, "ln_bn1d_ax%d" % axis, x_shape=(N, C, Ln), axis=axis,
                           producer="bn1d")
        got, _, io_in, io_out = _run_ln(m, x)
        ref = _ref_ln(x, axis)
        mx, ok = _err_str(got, ref)
        check("LN BN1d->LN axis=%d shape+IO" % axis,
              list(got.shape) == [N, C, Ln] and io_in["logical_layout"] == "NCL"
              and io_out["logical_layout"] == "NCL",
              "got=%s in=%s out=%s" % (got.shape, io_in.get("logical_layout"),
                                       io_out.get("logical_layout")))
        check("LN BN1d->LN axis=%d numeric (max=%.3e)" % (axis, mx), ok,
              "max_abs=%g" % mx)

    for (N2, C2, L2) in [(1, 5, 7), (2, 17, 3), (2, 1, 9)]:
        x2 = rng.standard_normal((N2, C2, L2)).astype(np.float16)
        for axis in (-1, 1):
            m = _make_ln_model(tmp, "ln_bn1d_%d_%d_%d_ax%d" % (N2, C2, L2, axis),
                               x_shape=(N2, C2, L2), axis=axis, producer="bn1d")
            got, _, _, _ = _run_ln(m, x2)
            ref = _ref_ln(x2, axis)
            mx, ok = _err_str(got, ref)
            check("LN BN1d N=%d C=%d L=%d axis=%d numeric (max=%.3e)"
                  % (N2, C2, L2, axis, mx), ok, "max_abs=%g" % mx)

    # ---- Scale/B broadcast with true NCL producer (BN1d) ----
    for axis in (-1, 1):
        shapes = [("L", (Ln,)), ("1C1", (1, C, 1)), ("full", (N, C, Ln))]
        if axis == 1:
            shapes.append(("C1", (C, 1)))
        for tag, shp in shapes:
            sc = rng.standard_normal(shp).astype(np.float16)
            bi = rng.standard_normal(shp).astype(np.float16)
            m = _make_ln_model(tmp, "ln_bn1d_scale_%d_%s" % (axis, tag),
                               x_shape=(N, C, Ln), axis=axis, producer="bn1d",
                               scale=sc, bias=bi)
            got, _, io_in, io_out = _run_ln(m, x)
            ref = _ref_ln(x, axis, scale=sc, bias=bi)
            mx, ok = _err_str(got, ref)
            check("LN BN1d->LN axis=%d Scale+Bias %s numeric (max=%.3e)" % (axis, tag, mx),
                  ok and io_out["logical_layout"] == "NCL",
                  "max_abs=%g out=%s" % (mx, io_out.get("logical_layout")))

    # ---- chained consumers: Relu, Add (bare NLC and true NCL BN chain) ----
    x = rng.standard_normal((N, C, Ln)).astype(np.float16)
    for consumer in ("relu", "add"):
        for axis in (-1, 1):
            m = _make_ln_model(tmp, "ln_%s_ax%d" % (consumer, axis), x_shape=(N, C, Ln),
                               axis=axis, consumer=consumer)
            got, _, _, _ = _run_ln(m, x)
            base = _ref_ln(x, axis)
            ref = np.maximum(base, 0.0) if consumer == "relu" else base + 1.0
            mx, ok = _err_str(got, ref)
            check("LN axis=%d -> %s numeric (max=%.3e)" % (axis, consumer, mx), ok,
                  "max_abs=%g" % mx)
            m = _make_ln_model(tmp, "ln_bn_%s_ax%d" % (consumer, axis),
                               x_shape=(N, C, Ln), axis=axis, producer="bn1d",
                               consumer=consumer)
            got, _, io_in, io_out = _run_ln(m, x)
            mx, ok = _err_str(got, ref)
            check("LN BN1d->LN axis=%d -> %s NCL IO+numeric (max=%.3e)"
                  % (axis, consumer, mx),
                  ok and io_in["logical_layout"] == "NCL"
                  and io_out["logical_layout"] == "NCL",
                  "max_abs=%g in=%s out=%s" % (mx, io_in.get("logical_layout"),
                                               io_out.get("logical_layout")))

    # ---- amplitude stress ----
    # Large magnitude: scale 40 keeps |diff| and diff^2 inside f16 range
    # (max f16 65504, sqrt(65504)=255.9); the decomposition squares the
    # centered f16 diff, so sigma=100 (|diff| up to ~350, square > 65504)
    # overflows f16 and is a documented limitation, not a test case here.
    x_big = (rng.standard_normal((N, C, Ln)) * 40.0).astype(np.float16)
    for axis in (-1, 1):
        m = _make_ln_model(tmp, "ln_big_ax%d" % axis, x_shape=(N, C, Ln), axis=axis,
                           producer="bn1d")
        got, _, _, _ = _run_ln(m, x_big)
        ref = _ref_ln(x_big, axis)
        mx, ok = _err_str(got, ref)
        check("LN large-magnitude (sigma=40) axis=%d numeric (max=%.3e)" % (axis, mx),
              ok, "max_abs=%g" % mx)

    # Small magnitude near-zero variance (eps dominates).  bn_mean=0 makes
    # BN -> x/sqrt(1+eps): a pure scale, so LN is invariant and the small
    # signal is not lost in the f16 representation of a ~-1 shifted value
    # (a BN shift near -1 would quantize 1e-3 differences away in f16, which
    # is a producer precision limit, not a LayerNorm lowering bug).
    x_small = (rng.standard_normal((N, C, Ln)) * 1e-3).astype(np.float16)
    for axis in (-1, 1):
        m = _make_ln_model(tmp, "ln_small_ax%d" % axis, x_shape=(N, C, Ln), axis=axis,
                           epsilon=1e-5, producer="bn1d", bn_mean=0.0)
        got, _, _, _ = _run_ln(m, x_small)
        ref = _ref_ln(x_small, axis, eps=1e-5)
        mx, ok = _err_str(got, ref)
        check("LN small-magnitude axis=%d numeric (max=%.3e)" % (axis, mx), ok,
              "max_abs=%g" % mx)

    # Constant input: variance=0 -> (x-mean)*1/sqrt(eps) = 0.
    x_const = np.full((N, C, Ln), 2.0, dtype=np.float16)
    m = _make_ln_model(tmp, "ln_const", x_shape=(N, C, Ln), axis=-1, epsilon=1e-5,
                       producer="bn1d")
    got, _, _, _ = _run_ln(m, x_const)
    ref = _ref_ln(x_const, -1, eps=1e-5)
    mx, ok = _err_str(got, ref)
    check("LN constant-input axis=-1 numeric (max=%.3e)" % mx, ok, "max_abs=%g" % mx)

    # ---- dual reference: ONNX Runtime agreement ----
    if _HAS_ORT:
        x = rng.standard_normal((N, C, Ln)).astype(np.float16)
        for axis, tag, sc, bi in [
            (-1, "scale[L]", rng.standard_normal((Ln,)).astype(np.float16), None),
            (1, "scale[1,C,1]+bias", rng.standard_normal((1, C, 1)).astype(np.float16),
             rng.standard_normal((1, C, 1)).astype(np.float16)),
            (-1, "scale[N,C,L]", rng.standard_normal((N, C, Ln)).astype(np.float16), None),
        ]:
            m = _make_ln_model(tmp, "ln_ort_%d_%s" % (axis, tag), x_shape=(N, C, Ln),
                               axis=axis, scale=sc, bias=bi)
            got, _, _, _ = _run_ln(m, x)
            ort_out = _ort_ref(m, {"x": x})
            ref_np = _ref_ln(x, axis, scale=sc, bias=bi)
            mx_o, ok_o = _err_str(ort_out, ref_np)
            mx_g, ok_g = _err_stats(got, ort_out)
            check("LN ORT-vs-numpy axis=%d %s (max=%.3e)" % (axis, tag, mx_o), ok_o,
                  "ort-vs-np max_abs=%g" % mx_o)
            check("LN lowered-vs-ORT axis=%d %s (max=%.3e)" % (axis, tag, mx_g), ok_g,
                  "lowered-vs-ort max_abs=%g" % mx_g)

    # ---- fail-closed negatives ----
    _negatives(tmp, rng, N, C, Ln)

    print("\nRESULT: %d passed, %d failed" % (PASS, FAIL))
    return 0 if FAIL == 0 else 1


def _expect_reject(name, build_fn, x, allowed_codes):
    """Assert import/lower raises a structured XmnpuError with an allowed code."""
    try:
        m = build_fn()
        _run_ln(m, x)
    except XmnpuError as e:
        code = getattr(e, "code", None) or getattr(e, "error_code", None)
        ok = code in allowed_codes
        check(name + " [code=%s]" % code, ok,
              "expected one of %s, got %r: %s" % (allowed_codes, code, str(e)[:160]))
        return
    except Exception as e:  # noqa: BLE001
        check(name, False, "unexpected %s: %s" % (type(e).__name__, str(e)[:160]))
        return
    check(name, False, "expected structured rejection but lowering succeeded")


def _negatives(tmp, rng, N, C, Ln):
    x = rng.standard_normal((N, C, Ln)).astype(np.float16)

    # ONNX axis semantics: axis=0 normalizes ALL dims including batch -> the
    # importer now emits axes [0,1,2]; lowering has no carrier for this and
    # must reject (not silently normalize only one axis).
    _expect_reject(
        "LN axis=0 (all-axis) rejected",
        lambda: _make_ln_model(tmp, "neg_ax0", x_shape=(N, C, Ln), axis=0),
        x, {"E_LOWERING", "E_SHAPE_INFER", "E_ONNX_IMPORT", "E_IR_VALIDATE"})

    # Out-of-range axis=3 (checker disabled so the importer validates attrs).
    _expect_reject(
        "LN axis=3 out-of-range rejected",
        lambda: _make_ln_model(tmp, "neg_ax3", x_shape=(N, C, Ln), axis=3, check=False),
        x, {"E_ATTR_VALUE", "E_ONNX_IMPORT", "E_LOWERING", "E_IR_VALIDATE"})

    # Scale not broadcastable to [N,C,L]: [C] is incompatible with the last
    # ONNX dim L=12 (C=8) for axis=-1.
    _expect_reject(
        "LN non-broadcastable Scale[C] rejected",
        lambda: _make_ln_model(tmp, "neg_scale", x_shape=(N, C, Ln), axis=-1,
                               scale=np.ones((C,), dtype=np.float32)),
        x, {"E_SHAPE_INFER", "E_ONNX_IMPORT", "E_LOWERING", "E_IR_VALIDATE"})

    # stash_type != 1 (importer constraint; layers normalize in f32 stage 1).
    _expect_reject(
        "LN stash_type=0 rejected",
        lambda: _make_ln_model(tmp, "neg_stash", x_shape=(N, C, Ln), axis=-1,
                               stash_type=0),
        x, {"E_ATTR_VALUE", "E_ONNX_IMPORT", "E_LOWERING", "E_IR_VALIDATE"})

    # Scale dtype must match X dtype.
    _expect_reject(
        "LN Scale dtype mismatch rejected",
        lambda: _make_ln_model(tmp, "neg_scaledt", x_shape=(N, C, Ln), axis=-1,
                               scale=np.ones((Ln,), dtype=np.float32),
                               scale_dtype=np.float32),
        x, {"E_DTYPE", "E_ONNX_IMPORT", "E_LOWERING", "E_IR_VALIDATE"})

    # Multiple outputs (Mean/InvStdDev requested) are not supported.
    def _two_outputs():
        N0, C0, L0 = N, C, Ln
        sc = np.ones((L0,), dtype=np.float16)
        node = helper.make_node("LayerNormalization", ["x", "scale"],
                                ["ln_out", "ln_mean", "ln_invstd"], name="ln",
                                axis=-1, epsilon=1e-5)
        graph = helper.make_graph(
            [node], "neg_multi",
            [helper.make_tensor_value_info("x", TensorProto.FLOAT16, [N0, C0, L0])],
            [helper.make_tensor_value_info("ln_out", TensorProto.FLOAT16, [N0, C0, L0]),
             helper.make_tensor_value_info("ln_mean", TensorProto.FLOAT16, [N0, C0, 1]),
             helper.make_tensor_value_info("ln_invstd", TensorProto.FLOAT16, [N0, C0, 1])],
            [numpy_helper.from_array(sc, "scale")],
        )
        m = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
        m.ir_version = 8
        onnx.checker.check_model(m)
        return m

    _expect_reject("LN multiple outputs rejected", _two_outputs, x,
                   {"E_ATTR_VALUE", "E_ONNX_IMPORT", "E_LOWERING", "E_IR_VALIDATE"})


if __name__ == "__main__":
    sys.exit(main())
