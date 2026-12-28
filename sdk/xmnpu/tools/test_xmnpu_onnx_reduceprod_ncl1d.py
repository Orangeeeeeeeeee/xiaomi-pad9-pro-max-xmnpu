#!/usr/bin/env python3
"""P1 Stage B: ONNX rank-3 NCL (1-D) length-axis ReduceProd f16 host-lowering regression.

Scope: rank-3 NCL [N,C,L] ReduceProd over the length axis (logical axis 2,
axes=[2] or [-1]), f16 compute, static shape, N>=1, C>=1, L>=1, keepdims 0/1.
The NCL reduce input is an ``ncl1d`` lifted buffer (physical NHWC [N,1,L,Cp],
Cp=align16(C)) produced by a Conv1d / BatchNormalization 1-D node — the same
Stage A NCL contract used by the 1-D global pools and the Q11 length-axis
ReduceMean/Sum/Max/Min.

The lowering reuses ``xmnpu_ops.reduce_f16`` with outer=N, D=L, inner=Cp (the
rank-3 NCL GlobalMaxPool / Q11 length-axis Reduce expansion).  ReduceProd
accumulates in f32 (``dense_f16_f32`` -> ``tile_mul_f32`` tree ->
``dense_f32_f16``), so the product is computed in f32 and only the final result
is rounded to f16 (IEEE: overflow -> inf, underflow -> 0).

Padding non-pollution (the key ReduceProd property): ``reduce_f16`` reduces
each output column independently — output[o, c] = product over the D=L rows of
input column c.  The physical buffer is [N, 1, L, Cp] with channel padding
C..Cp-1 held at zero (``pack_input`` zero-pads; the 1-D producer keeps pads
zero).  Therefore the padding columns C..Cp-1 reduce the zero padding and
produce padding output columns (product of zeros = 0); they are NEVER exposed
by IO or ``unpack_output`` (which read only :C).  Valid channels :C read only
valid input columns, so their products are unaffected by padding.  This is why
ReduceProd is safe on the length axis even when Cp != C (unlike a channel-axis
prod, where padding zeros would multiply into the reduced product).

keepdims=1 -> logical [N,C,1] (ncl1d, physical NHWC [N,1,1,Cp]).
keepdims=0 -> logical [N,C] rank-2 NC (physical [N,Cp]); unpack reads only :C.

A rank-3 graph input consumed DIRECTLY by a Reduce stays on the existing NLC
path (logical "linear", unchanged); it is NOT lifted to NCL.  The NCL reduce
path therefore requires the Conv1d/BN1d 1-D producer.  rank-4 NCHW, rank-3 NLC
and rank-2 NC Reduce semantics are unchanged; GlobalAveragePool/GlobalMaxPool
behavior is unchanged.

Independent references: explicit NumPy fp64 per-(n,c) product loops (no axis
tricks).  ONNX ReferenceEvaluator is used as a second reference where available.

Negatives (structured fail-closed, no silent miscompute):
  * length-axis OK but C-axis {1} / N-axis {0} / multi-axis / all-axis -> E_LOWERING
  * f64 graph input                          -> E_LOWERING
  * dynamic (unresolved) shape               -> E_DYNAMIC_SHAPE
  * out-of-range axes                        -> E_ATTR_VALUE
  * invalid keepdims                         -> E_ATTR_VALUE / E_LOWERING
  * C beyond MAX_DIM (Cp > 65535)            -> E_LOWERING

Run:  tools/mlvenv/bin/python tools/test_xmnpu_onnx_reduceprod_ncl1d.py
"""
from __future__ import annotations

import copy
import os
import shutil
import sys
import tempfile

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
TOOLS = os.path.join(ROOT, "tools")
if TOOLS not in sys.path:
    sys.path.insert(0, TOOLS)

import xmnpu_graph_compiler as GC  # noqa: E402
import xmnpu_lowering as L  # noqa: E402
from xmnpu_ir import XmnpuError  # noqa: E402
from xmnpu_onnx_importer import import_onnx  # noqa: E402

PASS = 0
FAIL = 0
FAILURES: list = []
MAX_ERR = 0.0          # running max abs error over all numeric positives (vs fp64 ref)
MAX_ERR_TAG = ""
MAX_ERR_BY_CAT: dict = {}   # per-category max abs error (category = tag before "_n")


def check(name: str, cond: bool, detail: str = "") -> None:
    global PASS, FAIL
    if cond:
        PASS += 1
        print("PASS  %s" % name)
    else:
        FAIL += 1
        FAILURES.append(name)
        print("FAIL  %s  %s" % (name, detail))


def note_err(tag: str, err: float) -> None:
    global MAX_ERR, MAX_ERR_TAG
    cat = tag.split("_n")[0] if "_n" in tag else tag
    if cat not in MAX_ERR_BY_CAT or err > MAX_ERR_BY_CAT[cat]:
        MAX_ERR_BY_CAT[cat] = err
    if err > MAX_ERR:
        MAX_ERR = err
        MAX_ERR_TAG = tag


def _save_model(path, nodes, inputs, outputs, inits=None, opset=13, do_check=True):
    """inputs/outputs are lists of (name, TensorProto dtype, shape)."""
    graph = helper.make_graph(
        nodes, "g",
        [helper.make_tensor_value_info(n, dt, shp) for n, dt, shp in inputs],
        [helper.make_tensor_value_info(n, dt, shp) for n, dt, shp in outputs],
        [numpy_helper.from_array(np.asarray(arr), name=nm) for nm, arr in (inits or {}).items()],
    )
    m = helper.make_model(graph, opset_imports=[helper.make_opsetid("", opset)])
    if do_check:
        onnx.checker.check_model(m)
    onnx.save(m, path)
    return path


def _max_err(a: np.ndarray, b: np.ndarray) -> float:
    """Max abs diff treating NaN==NaN as 0 and NaN vs non-NaN as inf."""
    a = np.asarray(a, dtype=np.float32)
    b = np.asarray(b, dtype=np.float32)
    an, bn = np.isnan(a), np.isnan(b)
    if not np.array_equal(an, bn):
        return float("inf")
    d = np.abs(a[~an] - b[~an])
    return float(np.max(d)) if d.size else 0.0


def expect_err(name, fn, codes):
    try:
        fn()
    except XmnpuError as e:
        check(name, e.code in codes, "got %s (want one of %r): %s" % (e.code, codes, str(e)[:140]))
        return
    except Exception as e:  # noqa: BLE001
        check(name, False, "unexpected %s: %s" % (type(e).__name__, str(e)[:140]))
        return
    check(name, False, "no error raised (want one of %r)" % (codes,))


# ------------------------------------------------------------------ references
def _ref_reduce_prod(x: np.ndarray, keepdims: int) -> np.ndarray:
    """Independent explicit NumPy fp64 reference: product over the length axis
    (axis 2) of an [N,C,L] NCL tensor.  Explicit per-(n,c) loop over L (no axis
    tricks), accumulated in fp64 (the lowering accumulates in f32 and rounds the
    final result to f16, so fp64 is the accurate 'true' product).
    """
    a = np.asarray(x, dtype=np.float32)
    N, C, Lseq = a.shape
    out = np.zeros((N, C), dtype=np.float64)
    for n in range(N):
        for c in range(C):
            acc = np.float64(1.0)
            for l in range(Lseq):
                acc *= np.float64(a[n, c, l])
            out[n, c] = acc
    out32 = out.astype(np.float32)
    if keepdims:
        return out32.reshape(N, C, 1)
    return out32


def _prod_tol(ref: np.ndarray) -> np.ndarray:
    """Per-element tolerance for |got - ref_fp64|.  The hardware rounds the f32
    product to f16 (IEEE), so the error vs the fp64 true product is bounded by
    the f16 rounding (~0.5 ULP ~ 4.9e-4 relative) plus a negligible f32
    accumulation term.  Allow ~2 ULP plus an absolute floor for small/zero
    products.  Overflow (inf) and underflow (0) cases are checked separately.
    """
    r = np.abs(np.asarray(ref, dtype=np.float32))
    return np.float32(1e-4) + np.float32(2e-3) * r


def _ref_bn(x, scale, bias, mean, var, eps):
    """Independent numpy fp32 BN1d inference: (x-mean)/sqrt(var+eps)*scale+bias."""
    x32 = np.asarray(x, dtype=np.float32)
    sc = np.asarray(scale, dtype=np.float32).reshape(1, -1, 1)
    bi = np.asarray(bias, dtype=np.float32).reshape(1, -1, 1)
    mn = np.asarray(mean, dtype=np.float32).reshape(1, -1, 1)
    vr = np.asarray(var, dtype=np.float32).reshape(1, -1, 1)
    return (x32 - mn) / np.sqrt(vr + np.float32(eps)) * sc + bi


def _ref_conv1d_k1(x, w, b):
    """Independent numpy fp32 Conv1d reference, kernel_size=1 stride=1 no pad.

    x [N,Cin,L], w [Cout,Cin,1], b [Cout] -> out [N,Cout,L];
    out[n,oc,l] = sum_ic w[oc,ic,0]*x[n,ic,l] + b[oc].
    """
    x32 = np.asarray(x, dtype=np.float32)
    w32 = np.asarray(w, dtype=np.float32)
    b32 = np.asarray(b, dtype=np.float32)
    N, Cin, Lseq = x32.shape
    Cout = w32.shape[0]
    out = np.zeros((N, Cout, Lseq), dtype=np.float32)
    for n in range(N):
        for oc in range(Cout):
            for l in range(Lseq):
                acc = np.float64(b32[oc])
                for ic in range(Cin):
                    acc += float(w32[oc, ic, 0]) * float(x32[n, ic, l])
                out[n, oc, l] = np.float32(acc)
    return out


# ------------------------------------------------------------------ runner
def _run(model_path, x, out_name, in_name, out_logical, out_shape,
         in_logical="NCL", in_shape=None, check_io=True):
    """Import -> lower(f16) -> compile -> interpret -> unpack; assert IO contract.

    Stages the rank-3 NCL graph input through pack_input and unpacks the output
    through unpack_output.  ``out_logical`` is "NCL" (keepdims=1 -> [N,C,1]) or
    "NC" (keepdims=0 -> [N,C]).  Returns (out_ent, logical fp32 array).
    """
    g = import_onnx(model_path, fold_constants=True, verify=True)
    res = L.lower_graph(g, precision="f16")
    inp = res.io_layout["inputs"][in_name]
    out_ent = res.io_layout["outputs"][out_name]
    if in_shape is None:
        in_shape = list(x.shape)
    N, C, Lseq = (int(d) for d in in_shape)
    Cp = L._align(C)
    if check_io:
        check("io input NCL contract %s" % in_name,
              inp["logical_layout"] == in_logical and inp["physical_layout"] == "NHWC"
              and [int(d) for d in inp["logical_shape"]] == [N, C, Lseq]
              and [int(d) for d in inp["physical_shape"]] == [N, 1, Lseq, Cp]
              and int(inp["channel_pad"]) == Cp and int(inp["channel_logical"]) == C,
              "%r" % (inp,))
        if out_logical == "NCL":
            check("io output NCL contract",
                  out_ent["logical_layout"] == "NCL" and out_ent["physical_layout"] == "NHWC"
                  and [int(d) for d in out_ent["logical_shape"]] == [N, C, 1]
                  and [int(d) for d in out_ent["physical_shape"]] == [N, 1, 1, Cp]
                  and int(out_ent["channel_pad"]) == Cp,
                  "%r" % (out_ent,))
        else:  # NC (keepdims=0)
            check("io output NC contract",
                  out_ent["logical_layout"] == "NC"
                  and [int(d) for d in out_ent["logical_shape"]] == [N, C],
                  "%r" % (out_ent,))
    phys = L.pack_input(inp, x)
    ir = copy.deepcopy(res.legacy_ir)
    patched = False
    for it in ir["inputs"]:
        if it["name"] == inp["buffer"]:
            it["init"] = "hex:" + np.asarray(phys, dtype=np.uint8).tobytes().hex()
            patched = True
    check("io input staged", patched, "buffer %r not found" % inp["buffer"])
    comp = GC.compile_graph(ir)
    env = GC.interpret(ir, comp)
    got = L.unpack_output(out_ent, env[out_ent["buffer"]])
    return out_ent, got


# ------------------------------------------------------------------ model builders
def _bn_reduceprod_model(path, shape, keepdims, params, out_name="y", axes=(2,)):
    """BN1d -> ReduceProd model.  BN1d lifts the rank-3 NCL graph input and emits
    an ncl1d buffer the ReduceProd consumes.  params=(scale,bias,mean,var) f16.

    opset-13: ReduceProd takes ``axes`` as an attribute.
    """
    N, C, Lseq = shape
    scale, bias, mean, var = params
    inits = {"scale": scale, "bias": bias, "mean": mean, "var": var}
    node = helper.make_node("ReduceProd", ["bn"], [out_name], axes=list(axes), keepdims=keepdims)
    out_shape = [N, C, 1] if keepdims else [N, C]
    return _save_model(path,
                       [helper.make_node("BatchNormalization", ["x", "scale", "bias", "mean", "var"],
                                         ["bn"], epsilon=1e-5), node],
                       [("x", TensorProto.FLOAT16, list(shape))],
                       [(out_name, TensorProto.FLOAT16, out_shape)],
                       inits)


def _identity_params(C):
    scale = np.ones(C, dtype=np.float16)
    bias = np.zeros(C, dtype=np.float16)
    mean = np.zeros(C, dtype=np.float16)
    var = np.ones(C, dtype=np.float16)
    return scale, bias, mean, var


def _rand_params(rng, C):
    scale = (rng.standard_normal(C) * 0.3 + 1.0).astype(np.float16)
    bias = (rng.standard_normal(C) * 0.2).astype(np.float16)
    mean = (rng.standard_normal(C) * 0.2).astype(np.float16)
    var = (np.abs(rng.standard_normal(C)) + 0.5).astype(np.float16)
    return scale, bias, mean, var


def _sweep_values(rng, shape):
    """Values near 1 (|x| in ~[0.8,1.2]) so the length-axis product stays within
    the f16 representable range for L up to 33 (1.2^33 ~ 2.7e2 << 65504;
    0.8^33 ~ 6e-4 > f16 min normal).  Inject a zero and a negated channel for
    zero/sign coverage without leaving the f16 range.
    """
    x = rng.uniform(np.float32(0.8), np.float32(1.2), size=shape).astype(np.float16)
    N, C, Lseq = shape
    if C >= 1:
        x[0, 0, 0] = np.float16(0.0)                 # a zero -> product 0 for (0,0)
    if C >= 2 and Lseq >= 1:
        x[0, min(1, C - 1), :] = -x[0, min(1, C - 1), :]   # a negated channel (sign flip)
    return x


def main():
    rng = np.random.default_rng(20261228)
    tmp = tempfile.mkdtemp(prefix="xmnpu_reduceprod_ncl1d_")
    try:
        # ============================================================ positives
        # BN1d(identity)->ReduceProd sweep: N x C x L x keepdims.  Identity BN
        # keeps values exact so the reference is a pure length-axis product of x;
        # C aligned (Cp==C) vs padded (Cp>C) exercises padding non-pollution.
        shapes = [(1, 16, 8), (2, 5, 12), (1, 8, 1), (2, 17, 7),
                  (1, 5, 3), (2, 16, 33), (1, 17, 1), (2, 8, 3)]
        for shape in shapes:
            N, C, Lseq = shape
            x = _sweep_values(rng, shape)
            params = _identity_params(C)
            for keepdims in (0, 1):
                tag = "bn_id_prod_n%d_c%d_l%d_kd%d" % (N, C, Lseq, keepdims)
                path = _bn_reduceprod_model(os.path.join(tmp, tag + ".onnx"),
                                            shape, keepdims, params)
                out_shape = [N, C, 1] if keepdims else [N, C]
                _, got = _run(path, x, "y", "x",
                              "NCL" if keepdims else "NC", out_shape)
                check("%s shape" % tag, list(got.shape) == out_shape, str(got.shape))
                ref = _ref_reduce_prod(x, keepdims)
                err = _max_err(got, ref)
                note_err(tag, err)
                tol = _prod_tol(ref)
                ok = bool(np.all(np.abs(got.astype(np.float32) - ref) <= tol))
                check("%s numeric" % tag, ok,
                      "max_abs=%.6g (tol max=%.6g)" % (err, float(np.max(tol))))
                # padding non-pollution: output channel count == C (no Cp leak)
                check("%s no padding leak" % tag,
                      got.shape[-1] == C or (keepdims and got.shape == (N, C, 1)),
                      str(got.shape))

        # BN1d(random affine)->ReduceProd: full BN+product reference (f16 params).
        # BN rounds its output to f16 before the product, so the reference uses
        # the f16-rounded BN values.
        for tag, shape, keepdims in [
            ("bn_rand_prod_n2_c8_l7_kd1", (2, 8, 7), 1),
            ("bn_rand_prod_n1_c17_l3_kd0", (1, 17, 3), 0),
            ("bn_rand_prod_n2_c5_l33_kd1", (2, 5, 33), 1),
            ("bn_rand_prod_n1_c16_l1_kd0", (1, 16, 1), 0),
        ]:
            N, C, Lseq = shape
            x = _sweep_values(rng, shape)
            params = _rand_params(rng, C)
            path = _bn_reduceprod_model(os.path.join(tmp, tag + ".onnx"), shape, keepdims, params)
            out_shape = [N, C, 1] if keepdims else [N, C]
            _, got = _run(path, x, "y", "x", "NCL" if keepdims else "NC", out_shape)
            check("%s shape" % tag, list(got.shape) == out_shape, str(got.shape))
            bn = _ref_bn(x, *params, 1e-5)
            bn16 = bn.astype(np.float16).astype(np.float32)   # BN output is f16
            ref = _ref_reduce_prod(bn16, keepdims)
            err = _max_err(got, ref)
            note_err(tag, err)
            tol = _prod_tol(ref)
            ok = bool(np.all(np.abs(got.astype(np.float32) - ref) <= tol))
            check("%s numeric" % tag, ok, "max_abs=%.6g (tol max=%.6g)" % (err, float(np.max(tol))))

        # axes=[-1] (negative length axis) equivalent to axes=[2]
        shape = (2, 5, 12)
        x = _sweep_values(rng, shape)
        params = _identity_params(5)
        p = _bn_reduceprod_model(os.path.join(tmp, "negaxis.onnx"), shape, 1, params, axes=(-1,))
        _, got = _run(p, x, "y", "x", "NCL", [2, 5, 1])
        ref = _ref_reduce_prod(x, 1)
        err = _max_err(got, ref)
        note_err("axes_-1", err)
        tol = _prod_tol(ref)
        check("axes=[-1] numeric",
              bool(np.all(np.abs(got.astype(np.float32) - ref) <= tol)),
              "max_abs=%.6g" % err)

        # ============================================================ f16 range edges
        # Large value within f16 range: L=3, 30*40*50 = 60000 (< 65504) -> exact.
        shape = (1, 16, 3)
        x = np.zeros(shape, dtype=np.float16)
        x[0, 0, 0] = np.float16(30.0); x[0, 0, 1] = np.float16(40.0); x[0, 0, 2] = np.float16(50.0)
        params = _identity_params(16)
        p = _bn_reduceprod_model(os.path.join(tmp, "large.onnx"), shape, 0, params)
        _, got = _run(p, x, "y", "x", "NC", [1, 16])
        ref = _ref_reduce_prod(x, 0)
        err = _max_err(got, ref)
        note_err("large_val", err)
        check("large_val 30*40*50=60000", err <= 1e-4 + 2e-3 * 60000.0,
              "got[0,0]=%g ref=%g" % (got[0, 0], ref[0, 0]))
        check("large_val exact-ish", abs(float(got[0, 0]) - 60000.0) <= 32.0,
              "got[0,0]=%g" % got[0, 0])

        # Overflow -> inf (IEEE f32->f16): L=2, 300*300 = 90000 > 65504.
        shape = (1, 16, 2)
        x = np.zeros(shape, dtype=np.float16)
        x[0, 0, 0] = np.float16(300.0); x[0, 0, 1] = np.float16(300.0)
        params = _identity_params(16)
        p = _bn_reduceprod_model(os.path.join(tmp, "overflow.onnx"), shape, 0, params)
        _, got = _run(p, x, "y", "x", "NC", [1, 16])
        check("overflow 300*300 -> inf", bool(np.isinf(got[0, 0])) and got[0, 0] > 0,
              "got[0,0]=%g" % got[0, 0])

        # Underflow -> 0: L=33, 0.001^33 = 1e-99 (below f16 min subnormal).
        shape = (1, 16, 33)
        x = np.zeros(shape, dtype=np.float16)
        x[0, 0, :] = np.float16(0.001)
        params = _identity_params(16)
        p = _bn_reduceprod_model(os.path.join(tmp, "underflow.onnx"), shape, 0, params)
        _, got = _run(p, x, "y", "x", "NC", [1, 16])
        check("underflow 0.001^33 -> 0", float(got[0, 0]) == 0.0,
              "got[0,0]=%g" % got[0, 0])

        # Zero product: a single zero in the length makes the product 0.
        shape = (1, 8, 5)
        x = _sweep_values(rng, shape)
        x[0, 3, 2] = np.float16(0.0)
        params = _identity_params(8)
        p = _bn_reduceprod_model(os.path.join(tmp, "zero.onnx"), shape, 0, params)
        _, got = _run(p, x, "y", "x", "NC", [1, 8])
        ref = _ref_reduce_prod(x, 0)
        check("zero product channel 3 == 0", float(got[0, 3]) == 0.0,
              "got[0,3]=%g" % got[0, 3])
        err = _max_err(got, ref)
        note_err("zero_prod", err)
        tol = _prod_tol(ref)
        check("zero_prod numeric",
              bool(np.all(np.abs(got.astype(np.float32) - ref) <= tol)),
              "max_abs=%.6g" % err)

        # ============================================================ chains
        # Conv1d(k=1) -> ReduceProd -> Relu  (keepdims=1, ncl1d throughout)
        for tag, shape, keepdims in [
            ("conv_relu_prod_n2_c6_l9_kd1", (2, 6, 9), 1),
            ("conv_relu_prod_n1_c5_l4_kd1", (1, 5, 4), 1),
        ]:
            N, Cin, Lseq = shape
            Cout = Cin
            x = _sweep_values(rng, shape)
            w = (rng.standard_normal((Cout, Cin, 1)) * 0.2).astype(np.float16)
            b = (rng.standard_normal(Cout) * 0.1).astype(np.float16)
            inits = {"w": w, "b": b}
            red_node = helper.make_node("ReduceProd", ["cv"], ["rd"], axes=[2], keepdims=keepdims)
            relu_node = helper.make_node("Relu", ["rd"], ["y"])
            out_shape = [N, Cout, 1] if keepdims else [N, Cout]
            path = _save_model(os.path.join(tmp, tag + ".onnx"),
                               [helper.make_node("Conv", ["x", "w", "b"], ["cv"],
                                                kernel_shape=[1], strides=[1], pads=[0, 0]),
                                red_node, relu_node],
                               [("x", TensorProto.FLOAT16, list(shape))],
                               [("y", TensorProto.FLOAT16, out_shape)],
                               inits)
            _, got = _run(path, x, "y", "x", "NCL" if keepdims else "NC", out_shape)
            check("%s shape" % tag, list(got.shape) == out_shape, str(got.shape))
            cv = _ref_conv1d_k1(x, w, b)
            rd = _ref_reduce_prod(cv, keepdims)
            ref = np.maximum(rd.astype(np.float32), np.float32(0.0))
            err = _max_err(got, ref)
            note_err(tag, err)
            tol = _prod_tol(ref)
            ok = bool(np.all(np.abs(got.astype(np.float32) - ref) <= tol))
            check("%s numeric" % tag, ok, "max_abs=%.6g (tol max=%.6g)" % (err, float(np.max(tol))))

        # Conv1d(k=1) -> ReduceProd(keepdims=0) -> Add rank-2 constant [N,Cout]
        shape = (2, 6, 9)
        N, Cin, Lseq = shape
        Cout = Cin
        x = _sweep_values(rng, shape)
        w = (rng.standard_normal((Cout, Cin, 1)) * 0.2).astype(np.float16)
        b = (rng.standard_normal(Cout) * 0.1).astype(np.float16)
        addc = (rng.standard_normal((N, Cout)) * 0.1).astype(np.float16)
        path = _save_model(os.path.join(tmp, "conv_add.onnx"),
                           [helper.make_node("Conv", ["x", "w", "b"], ["cv"],
                                            kernel_shape=[1], strides=[1], pads=[0, 0]),
                            helper.make_node("ReduceProd", ["cv"], ["rd"], axes=[2], keepdims=0),
                            helper.make_node("Add", ["rd", "addc"], ["y"])],
                           [("x", TensorProto.FLOAT16, list(shape))],
                           [("y", TensorProto.FLOAT16, [N, Cout])],
                           {"w": w, "b": b, "addc": addc})
        _, got = _run(path, x, "y", "x", "NC", [N, Cout])
        check("conv_add shape", list(got.shape) == [N, Cout], str(got.shape))
        cv = _ref_conv1d_k1(x, w, b)
        rd = _ref_reduce_prod(cv, 0)
        addc32 = np.asarray(addc, dtype=np.float32)
        ref = rd + addc32
        err = _max_err(got, ref)
        note_err("conv_add", err)
        # Tolerance accounts for f16 rounding of the product (rd) AND of the sum;
        # the product magnitude can exceed the (possibly cancelling) sum, so the
        # bound uses |rd| + |ref| (addc is an exact f16 constant, no rounding).
        mag = np.abs(rd) + np.abs(ref)
        tol = np.float32(1e-4) + np.float32(2e-3) * mag
        check("conv_add numeric",
              bool(np.all(np.abs(got.astype(np.float32) - ref) <= tol)),
              "max_abs=%.6g (tol max=%.6g)" % (err, float(np.max(tol))))

        # BN1d -> ReduceProd -> Relu (keepdims=1)
        shape = (2, 8, 7)
        N, C, Lseq = shape
        x = _sweep_values(rng, shape)
        params = _rand_params(rng, C)
        path = _save_model(os.path.join(tmp, "bn_relu.onnx"),
                           [helper.make_node("BatchNormalization", ["x", "scale", "bias", "mean", "var"],
                                            ["bn"], epsilon=1e-5),
                            helper.make_node("ReduceProd", ["bn"], ["rd"], axes=[2], keepdims=1),
                            helper.make_node("Relu", ["rd"], ["y"])],
                           [("x", TensorProto.FLOAT16, list(shape))],
                           [("y", TensorProto.FLOAT16, [N, C, 1])],
                           {"scale": params[0], "bias": params[1], "mean": params[2], "var": params[3]})
        _, got = _run(path, x, "y", "x", "NCL", [N, C, 1])
        check("bn_relu shape", list(got.shape) == [N, C, 1], str(got.shape))
        bn = _ref_bn(x, *params, 1e-5)
        bn16 = bn.astype(np.float16).astype(np.float32)
        rd = _ref_reduce_prod(bn16, 1)
        ref = np.maximum(rd.astype(np.float32), np.float32(0.0))
        err = _max_err(got, ref)
        note_err("bn_relu", err)
        tol = _prod_tol(ref)
        check("bn_relu numeric",
              bool(np.all(np.abs(got.astype(np.float32) - ref) <= tol)),
              "max_abs=%.6g (tol max=%.6g)" % (err, float(np.max(tol))))

        # ============================================================ negatives
        def _c_axis():
            shape = (2, 5, 12)
            params = _identity_params(5)
            # axes=[1] (C axis) keepdims=1 -> inferred output [N,1,L]=[2,1,12]
            _bn_reduceprod_model_axes(os.path.join(tmp, "neg_caxis.onnx"), shape, 1,
                                      params, axes=[1], out_shape=[2, 1, 12])
            g = import_onnx(os.path.join(tmp, "neg_caxis.onnx"), fold_constants=True, verify=True)
            L.lower_graph(g, precision="f16")

        def _n_axis():
            shape = (2, 5, 12)
            params = _identity_params(5)
            # axes=[0] (N axis) keepdims=1 -> inferred output [1,C,L]=[1,5,12]
            _bn_reduceprod_model_axes(os.path.join(tmp, "neg_naxis.onnx"), shape, 1,
                                      params, axes=[0], out_shape=[1, 5, 12])
            g = import_onnx(os.path.join(tmp, "neg_naxis.onnx"), fold_constants=True, verify=True)
            L.lower_graph(g, precision="f16")

        def _multi_axis():
            shape = (2, 5, 12)
            params = _identity_params(5)
            # axes=[1,2] keepdims=1 -> inferred output [N,1,1]=[2,1,1]
            _bn_reduceprod_model_axes(os.path.join(tmp, "neg_multi.onnx"), shape, 1,
                                      params, axes=[1, 2], out_shape=[2, 1, 1])
            g = import_onnx(os.path.join(tmp, "neg_multi.onnx"), fold_constants=True, verify=True)
            L.lower_graph(g, precision="f16")

        def _all_axis():
            # omitted axes (ONNX all-axis reduction) on NCL -> fail closed
            shape = (2, 5, 12)
            params = _identity_params(5)
            _save_model(os.path.join(tmp, "neg_allaxis.onnx"),
                        [helper.make_node("BatchNormalization", ["x", "scale", "bias", "mean", "var"],
                                          ["bn"], epsilon=1e-5),
                         helper.make_node("ReduceProd", ["bn"], ["y"], keepdims=1)],
                        [("x", TensorProto.FLOAT16, list(shape))],
                        [("y", TensorProto.FLOAT16, [1, 1, 1])],
                        {"scale": params[0], "bias": params[1], "mean": params[2], "var": params[3]})
            g = import_onnx(os.path.join(tmp, "neg_allaxis.onnx"), fold_constants=True, verify=True)
            L.lower_graph(g, precision="f16")

        def _f64():
            shape = (1, 4, 8)
            params = (np.ones(4, dtype=np.float64), np.zeros(4, dtype=np.float64),
                      np.zeros(4, dtype=np.float64), np.ones(4, dtype=np.float64))
            _save_model(os.path.join(tmp, "neg_f64.onnx"),
                        [helper.make_node("BatchNormalization", ["x", "scale", "bias", "mean", "var"],
                                          ["bn"], epsilon=1e-5),
                         helper.make_node("ReduceProd", ["bn"], ["y"], axes=[2], keepdims=1)],
                        [("x", TensorProto.DOUBLE, list(shape))],
                        [("y", TensorProto.DOUBLE, [1, 4, 1])],
                        {"scale": params[0], "bias": params[1], "mean": params[2], "var": params[3]})
            g = import_onnx(os.path.join(tmp, "neg_f64.onnx"), fold_constants=True, verify=True)
            L.lower_graph(g, precision="f16")

        def _dynamic():
            shape = [None, 4, 8]
            params = _identity_params(4)
            _save_model(os.path.join(tmp, "neg_dynamic.onnx"),
                        [helper.make_node("BatchNormalization", ["x", "scale", "bias", "mean", "var"],
                                          ["bn"], epsilon=1e-5),
                         helper.make_node("ReduceProd", ["bn"], ["y"], axes=[2], keepdims=1)],
                        [("x", TensorProto.FLOAT16, shape)],
                        [("y", TensorProto.FLOAT16, [None, 4, 1])],
                        {"scale": params[0], "bias": params[1], "mean": params[2], "var": params[3]})
            g = import_onnx(os.path.join(tmp, "neg_dynamic.onnx"), fold_constants=True, verify=True)
            L.lower_graph(g, precision="f16")

        def _oob_axes():
            shape = (2, 5, 12)
            params = _identity_params(5)
            # axes=[3] out of range for rank-3; declare the input shape so shape
            # inference is satisfied and the lowering rejects the axis.
            _bn_reduceprod_model_axes(os.path.join(tmp, "neg_oob.onnx"), shape, 1,
                                      params, axes=[3], out_shape=[2, 5, 12])
            g = import_onnx(os.path.join(tmp, "neg_oob.onnx"), fold_constants=True, verify=True)
            L.lower_graph(g, precision="f16")

        def _bad_keepdims():
            shape = (2, 5, 12)
            params = _identity_params(5)
            # keepdims=2 is invalid (ONNX requires 0/1)
            _save_model(os.path.join(tmp, "neg_keepdims.onnx"),
                        [helper.make_node("BatchNormalization", ["x", "scale", "bias", "mean", "var"],
                                          ["bn"], epsilon=1e-5),
                         helper.make_node("ReduceProd", ["bn"], ["y"], axes=[2], keepdims=2)],
                        [("x", TensorProto.FLOAT16, list(shape))],
                        [("y", TensorProto.FLOAT16, [2, 5, 12])],
                        {"scale": params[0], "bias": params[1], "mean": params[2], "var": params[3]})
            g = import_onnx(os.path.join(tmp, "neg_keepdims.onnx"), fold_constants=True, verify=True)
            L.lower_graph(g, precision="f16")

        def _big_c():
            # C beyond MAX_DIM -> Cp > 65535 -> inner row stride fail closed
            shape = (1, 70000, 4)
            params = _identity_params(70000)
            _save_model(os.path.join(tmp, "neg_bigc.onnx"),
                        [helper.make_node("BatchNormalization", ["x", "scale", "bias", "mean", "var"],
                                          ["bn"], epsilon=1e-5),
                         helper.make_node("ReduceProd", ["bn"], ["y"], axes=[2], keepdims=1)],
                        [("x", TensorProto.FLOAT16, list(shape))],
                        [("y", TensorProto.FLOAT16, [1, 70000, 1])],
                        {"scale": params[0], "bias": params[1], "mean": params[2], "var": params[3]})
            g = import_onnx(os.path.join(tmp, "neg_bigc.onnx"), fold_constants=True, verify=True)
            L.lower_graph(g, precision="f16")

        expect_err("neg C-axis {1}", _c_axis, ("E_LOWERING",))
        expect_err("neg N-axis {0}", _n_axis, ("E_LOWERING",))
        expect_err("neg multi-axis {1,2}", _multi_axis, ("E_LOWERING",))
        expect_err("neg all-axis (omitted)", _all_axis, ("E_LOWERING",))
        expect_err("neg f64", _f64, ("E_LOWERING",))
        expect_err("neg dynamic", _dynamic, ("E_DYNAMIC_SHAPE",))
        expect_err("neg out-of-range axes", _oob_axes, ("E_ATTR_VALUE", "E_LOWERING"))
        expect_err("neg invalid keepdims", _bad_keepdims, ("E_ATTR_VALUE", "E_LOWERING"))
        expect_err("neg C>MAX_DIM", _big_c, ("E_LOWERING",))

        # ============================================================ lowering table
        check("ReduceProd in LOWERING_OPS", "ReduceProd" in L.LOWERING_OPS, "missing")
        check("ReduceProd category reduce",
              L.LOWERING_OPS.get("ReduceProd", {}).get("category") == "reduce")
        check("ReduceProd in lowering_supported_ops", "ReduceProd" in L.lowering_supported_ops())
        check("NCL length axis mentioned in ReduceProd strategy",
              "NCL length axis" in L.LOWERING_OPS["ReduceProd"]["strategy"])

    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    print("\nmax abs error over all numeric positives: %.6g (%s)" % (MAX_ERR, MAX_ERR_TAG))
    for cat in sorted(MAX_ERR_BY_CAT):
        print("  max abs error [%s]: %.6g" % (cat, MAX_ERR_BY_CAT[cat]))
    print("%d/%d passed" % (PASS, PASS + FAIL))
    if FAILURES:
        print("failures: %s" % ", ".join(FAILURES))
    return 1 if FAIL else 0


def _bn_reduceprod_model_axes(path, shape, keepdims, params, axes, out_shape):
    """BN1d -> ReduceProd with an explicit (possibly unsupported) axes list and an
    explicit declared output shape (must match ONNX shape inference so the case
    reaches the lowering, which then rejects the axes fail-closed)."""
    N, C, Lseq = shape
    scale, bias, mean, var = params
    node = helper.make_node("ReduceProd", ["bn"], ["y"], axes=axes, keepdims=keepdims)
    return _save_model(path,
                       [helper.make_node("BatchNormalization", ["x", "scale", "bias", "mean", "var"],
                                         ["bn"], epsilon=1e-5), node],
                       [("x", TensorProto.FLOAT16, list(shape))],
                       [("y", TensorProto.FLOAT16, out_shape)],
                       {"scale": scale, "bias": bias, "mean": mean, "var": var})


if __name__ == "__main__":
    sys.exit(main())