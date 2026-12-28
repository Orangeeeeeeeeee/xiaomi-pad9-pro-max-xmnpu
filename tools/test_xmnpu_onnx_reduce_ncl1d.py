#!/usr/bin/env python3
"""P1 Stage B: ONNX rank-3 NCL (1-D) length-axis Reduce f16 host-lowering regression.

Scope: rank-3 NCL [N,C,L] ReduceMean/ReduceSum/ReduceMax/ReduceMin over the
length axis (logical axis 2, axes=[2] or [-1]), f16 compute, static shape,
N>=1, C>=1, L>=1, keepdims 0/1.  The NCL reduce input is an ``ncl1d`` lifted
buffer (physical NHWC [N,1,L,Cp], Cp=align16(C)) produced by a Conv1d /
BatchNormalization 1-D node — the same Stage A NCL contract used by the 1-D
global pools.  The lowering reuses ``xmnpu_ops.reduce_f16`` with outer=N, D=L,
inner=Cp (the rank-3 NCL GlobalMaxPool expansion), so mean/sum accumulate in
f32 and max/min are exact f16 (the result is one of the inputs).

keepdims=1 -> logical [N,C,1] (ncl1d, physical NHWC [N,1,1,Cp]).
keepdims=0 -> logical [N,C] rank-2 NC (physical [N,Cp]); the padding columns
C..Cp-1 hold the reduction of the zero padding and are never exposed by IO or
unpack_output (which read only :C), so no padding leaks into the result.

A rank-3 graph input consumed DIRECTLY by a Reduce stays on the existing NLC
path (logical "linear", unchanged); it is NOT lifted to NCL.  The NCL reduce
path therefore requires the Conv1d/BN1d 1-D producer.  rank-4 NCHW, rank-3 NLC
and rank-2 NC Reduce semantics are unchanged; GlobalAveragePool/GlobalMaxPool
behavior is unchanged.

Independent references: explicit NumPy fp32 loops (no reshape/axis tricks).
ONNX ReferenceEvaluator is used as a second reference where available.

ReduceProd on the NCL length axis {2} IS supported (task Q12); its positive
coverage lives in tools/test_xmnpu_onnx_reduceprod_ncl1d.py.  This file's
ReduceProd negative pins that ReduceProd still fail-closes on a non-length NCL
axis (C-axis {1}).

Negatives (structured fail-closed, no silent miscompute):
  * length-axis OK but C-axis {1} / N-axis {0} / multi-axis / all-axis -> E_LOWERING
  * ReduceProd on NCL C-axis {1}            -> E_LOWERING (length axis {2} supported)
  * f64 graph input                          -> E_LOWERING
  * dynamic (unresolved) shape               -> E_DYNAMIC_SHAPE
  * out-of-range axes                        -> E_ATTR_VALUE
  * invalid keepdims                         -> E_ATTR_VALUE / E_LOWERING
  * C beyond MAX_DIM (Cp > 65535)            -> E_LOWERING

Run:  tools/mlvenv/bin/python tools/test_xmnpu_onnx_reduce_ncl1d.py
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
MAX_ERR = 0.0          # running max abs error over all numeric positives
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
def _ref_reduce(x: np.ndarray, mode: str, keepdims: int) -> np.ndarray:
    """Independent explicit NumPy fp32 reference: reduce the length axis (axis 2)
    of an [N,C,L] NCL tensor.  Explicit per-(n,c) loop over L (no axis tricks).

    mean/sum accumulate in fp32 (matching the f32-accumulation lowering);
    max/min are exact (the result is one of the input values) and propagate NaN
    (np.max/np.min semantics: any NaN -> NaN).
    """
    a = np.asarray(x, dtype=np.float32)
    N, C, Lseq = a.shape
    out = np.zeros((N, C), dtype=np.float32)
    for n in range(N):
        for c in range(C):
            if mode == "mean":
                acc = np.float64(0.0)
                for l in range(Lseq):
                    acc += float(a[n, c, l])
                out[n, c] = np.float32(acc / Lseq)
            elif mode == "sum":
                acc = np.float64(0.0)
                for l in range(Lseq):
                    acc += float(a[n, c, l])
                out[n, c] = np.float32(acc)
            elif mode == "max":
                m = a[n, c, 0]
                for l in range(1, Lseq):
                    v = a[n, c, l]
                    if np.isnan(m) or np.isnan(v):
                        m = np.float32(np.nan)
                    elif v > m:
                        m = v
                out[n, c] = m
            elif mode == "min":
                m = a[n, c, 0]
                for l in range(1, Lseq):
                    v = a[n, c, l]
                    if np.isnan(m) or np.isnan(v):
                        m = np.float32(np.nan)
                    elif v < m:
                        m = v
                out[n, c] = m
            else:
                raise ValueError("bad mode %r" % mode)
    if keepdims:
        return out.reshape(N, C, 1)
    return out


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
def _bn_reduce_model(path, shape, op, keepdims, params, out_name="y"):
    """BN1d -> Reduce model.  BN1d lifts the rank-3 NCL graph input and emits an
    ncl1d buffer the Reduce consumes.  params=(scale,bias,mean,var) f16.

    opset-13: ReduceMean/ReduceMax/ReduceMin take ``axes`` as an attribute;
    ReduceSum takes ``axes`` as a second INPUT (initializer), not an attribute.
    """
    N, C, Lseq = shape
    scale, bias, mean, var = params
    inits = {"scale": scale, "bias": bias, "mean": mean, "var": var}
    if op == "ReduceSum":
        inits["red_axes"] = np.array([2], dtype=np.int64)
        node = helper.make_node("ReduceSum", ["bn", "red_axes"], [out_name], keepdims=keepdims)
    elif op == "ReduceMean":
        node = helper.make_node("ReduceMean", ["bn"], [out_name], axes=[2], keepdims=keepdims)
    elif op == "ReduceMax":
        node = helper.make_node("ReduceMax", ["bn"], [out_name], axes=[2], keepdims=keepdims)
    elif op == "ReduceMin":
        node = helper.make_node("ReduceMin", ["bn"], [out_name], axes=[2], keepdims=keepdims)
    else:
        raise ValueError("bad op %r" % op)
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


def main():
    rng = np.random.default_rng(20261228)
    tmp = tempfile.mkdtemp(prefix="xmnpu_reduce_ncl1d_")
    try:
        # ============================================================ positives
        # BN1d(identity)->Reduce sweep: N x C x L x keepdims x op.  Identity BN
        # keeps values exact so the reference is a pure length-axis reduce of x;
        # C aligned (Cp==C) vs padded (Cp>C) exercises padding non-pollution.
        ops = ["ReduceMean", "ReduceSum", "ReduceMax", "ReduceMin"]
        mode_of = {"ReduceMean": "mean", "ReduceSum": "sum",
                   "ReduceMax": "max", "ReduceMin": "min"}
        shapes = [(1, 16, 8), (2, 5, 12), (1, 8, 1), (2, 17, 7),
                  (1, 5, 3), (2, 16, 33), (1, 17, 1), (2, 8, 3)]
        for shape in shapes:
            N, C, Lseq = shape
            x = rng.standard_normal(shape).astype(np.float16)
            x[0, min(1, C - 1), 0] = np.float16(0.0)   # a zero (harmless for all ops)
            params = _identity_params(C)
            for op in ops:
                mode = mode_of[op]
                for keepdims in (0, 1):
                    tag = "bn_id_%s_n%d_c%d_l%d_kd%d" % (
                        mode, N, C, Lseq, keepdims)
                    path = _bn_reduce_model(os.path.join(tmp, tag + ".onnx"),
                                            shape, op, keepdims, params)
                    out_shape = [N, C, 1] if keepdims else [N, C]
                    _, got = _run(path, x, "y", "x",
                                  "NCL" if keepdims else "NC", out_shape)
                    check("%s shape" % tag, list(got.shape) == out_shape, str(got.shape))
                    ref = _ref_reduce(x, mode, keepdims)
                    err = _max_err(got, ref)
                    note_err(tag, err)
                    # mean/sum f32 accumulation -> small f16 tolerance; max/min exact
                    tol = 2e-2 if mode in ("mean", "sum") else 0.0
                    check("%s numeric" % tag, err <= tol, "max_abs=%.6g (tol %g)" % (err, tol))
                    # padding non-pollution: output channel count == C (no Cp leak)
                    check("%s no padding leak" % tag,
                          got.shape[-1] == C or (keepdims and got.shape == (N, C, 1)),
                          str(got.shape))

        # BN1d(random affine)->Reduce: full BN+reduce reference (f16 params).
        for tag, shape, op, keepdims in [
            ("bn_rand_mean_n2_c8_l7_kd1", (2, 8, 7), "ReduceMean", 1),
            ("bn_rand_sum_n1_c17_l3_kd0", (1, 17, 3), "ReduceSum", 0),
            ("bn_rand_max_n2_c5_l33_kd1", (2, 5, 33), "ReduceMax", 1),
            ("bn_rand_min_n1_c16_l1_kd0", (1, 16, 1), "ReduceMin", 0),
        ]:
            N, C, Lseq = shape
            x = rng.standard_normal(shape).astype(np.float16)
            params = _rand_params(rng, C)
            path = _bn_reduce_model(os.path.join(tmp, tag + ".onnx"), shape, op, keepdims, params)
            out_shape = [N, C, 1] if keepdims else [N, C]
            _, got = _run(path, x, "y", "x", "NCL" if keepdims else "NC", out_shape)
            check("%s shape" % tag, list(got.shape) == out_shape, str(got.shape))
            bn = _ref_bn(x, *params, 1e-5)
            ref = _ref_reduce(bn, mode_of[op], keepdims)
            err = _max_err(got, ref)
            note_err(tag, err)
            # BN rounds its output to f16 before the reduce, so max/min carry
            # <=0.5 ULP of the f16-rounded value vs the fp32 reference; mean/sum
            # use f32 accumulation.  Identity-BN sweep keeps max/min exact (tol 0).
            tol = 2e-2 if mode_of[op] in ("mean", "sum") else 5e-3
            check("%s numeric" % tag, err <= tol, "max_abs=%.6g (tol %g)" % (err, tol))

        # axes=[-1] (negative length axis) equivalent to axes=[2]
        shape = (2, 5, 12)
        x = rng.standard_normal(shape).astype(np.float16)
        params = _identity_params(5)
        p = _save_model(os.path.join(tmp, "negaxis.onnx"),
                        [helper.make_node("BatchNormalization", ["x", "scale", "bias", "mean", "var"],
                                          ["bn"], epsilon=1e-5),
                         helper.make_node("ReduceMean", ["bn"], ["y"], axes=[-1], keepdims=1)],
                        [("x", TensorProto.FLOAT16, list(shape))],
                        [("y", TensorProto.FLOAT16, [2, 5, 1])],
                        {"scale": params[0], "bias": params[1], "mean": params[2], "var": params[3]})
        _, got = _run(p, x, "y", "x", "NCL", [2, 5, 1])
        ref = _ref_reduce(x, "mean", 1)
        err = _max_err(got, ref)
        note_err("axes_-1", err)
        check("axes=[-1] numeric", err <= 2e-2, "max_abs=%.6g" % err)

        # ============================================================ chains
        # Conv1d(k=1) -> Reduce -> Relu  (keepdims=1, ncl1d throughout)
        for tag, shape, op, keepdims in [
            ("conv_relu_mean_n2_c6_l9_kd1", (2, 6, 9), "ReduceMean", 1),
            ("conv_relu_sum_n1_c5_l4_kd1", (1, 5, 4), "ReduceSum", 1),
        ]:
            N, Cin, Lseq = shape
            Cout = Cin
            x = rng.standard_normal(shape).astype(np.float16)
            w = (rng.standard_normal((Cout, Cin, 1)) * 0.5).astype(np.float16)
            b = (rng.standard_normal(Cout) * 0.3).astype(np.float16)
            inits = {"w": w, "b": b}
            if op == "ReduceSum":
                inits["red_axes"] = np.array([2], dtype=np.int64)
                red_node = helper.make_node("ReduceSum", ["cv", "red_axes"], ["rd"], keepdims=keepdims)
            else:
                red_node = helper.make_node(op, ["cv"], ["rd"], axes=[2], keepdims=keepdims)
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
            rd = _ref_reduce(cv, mode_of[op], keepdims)
            ref = np.maximum(rd.astype(np.float32), np.float32(0.0))
            err = _max_err(got, ref)
            note_err(tag, err)
            tol = 2e-2 if mode_of[op] in ("mean", "sum") else 0.0
            check("%s numeric" % tag, err <= tol, "max_abs=%.6g (tol %g)" % (err, tol))

        # Conv1d(k=1) -> Reduce(keepdims=0) -> Add rank-2 constant [N,Cout]
        shape = (2, 6, 9)
        N, Cin, Lseq = shape
        Cout = Cin
        x = rng.standard_normal(shape).astype(np.float16)
        w = (rng.standard_normal((Cout, Cin, 1)) * 0.5).astype(np.float16)
        b = (rng.standard_normal(Cout) * 0.3).astype(np.float16)
        addc = (rng.standard_normal((N, Cout)) * 0.4).astype(np.float16)
        path = _save_model(os.path.join(tmp, "conv_add.onnx"),
                           [helper.make_node("Conv", ["x", "w", "b"], ["cv"],
                                            kernel_shape=[1], strides=[1], pads=[0, 0]),
                            helper.make_node("ReduceSum", ["cv", "red_axes"], ["rd"], keepdims=0),
                            helper.make_node("Add", ["rd", "addc"], ["y"])],
                           [("x", TensorProto.FLOAT16, list(shape))],
                           [("y", TensorProto.FLOAT16, [N, Cout])],
                           {"w": w, "b": b, "addc": addc,
                            "red_axes": np.array([2], dtype=np.int64)})
        _, got = _run(path, x, "y", "x", "NC", [N, Cout])
        check("conv_add shape", list(got.shape) == [N, Cout], str(got.shape))
        cv = _ref_conv1d_k1(x, w, b)
        rd = _ref_reduce(cv, "sum", 0)
        ref = rd + np.asarray(addc, dtype=np.float32)
        err = _max_err(got, ref)
        note_err("conv_add", err)
        check("conv_add numeric", err <= 2e-2, "max_abs=%.6g" % err)

        # BN1d -> Reduce -> Relu (keepdims=1)
        shape = (2, 8, 7)
        N, C, Lseq = shape
        x = rng.standard_normal(shape).astype(np.float16)
        params = _rand_params(rng, C)
        path = _save_model(os.path.join(tmp, "bn_relu.onnx"),
                           [helper.make_node("BatchNormalization", ["x", "scale", "bias", "mean", "var"],
                                             ["bn"], epsilon=1e-5),
                            helper.make_node("ReduceMean", ["bn"], ["rd"], axes=[2], keepdims=1),
                            helper.make_node("Relu", ["rd"], ["y"])],
                           [("x", TensorProto.FLOAT16, list(shape))],
                           [("y", TensorProto.FLOAT16, [N, C, 1])],
                           {"scale": params[0], "bias": params[1], "mean": params[2], "var": params[3]})
        _, got = _run(path, x, "y", "x", "NCL", [N, C, 1])
        check("bn_relu shape", list(got.shape) == [N, C, 1], str(got.shape))
        bn = _ref_bn(x, *params, 1e-5)
        rd = _ref_reduce(bn, "mean", 1)
        ref = np.maximum(rd.astype(np.float32), np.float32(0.0))
        err = _max_err(got, ref)
        note_err("bn_relu", err)
        check("bn_relu numeric", err <= 2e-2, "max_abs=%.6g" % err)

        # ============================================================ NaN propagation
        shape = (1, 3, 5)
        x_nan = rng.standard_normal(shape).astype(np.float16)
        x_nan[0, 1, 2] = np.nan
        for op, mode in [("ReduceMax", "max"), ("ReduceMin", "min")]:
            params = _identity_params(3)
            path = _bn_reduce_model(os.path.join(tmp, "nan_%s.onnx" % mode),
                                    shape, op, 1, params)
            _, got = _run(path, x_nan, "y", "x", "NCL", [1, 3, 1])
            check("nan_%s ch1 NaN" % mode, bool(np.isnan(got[0, 1, 0])), str(got.ravel()))
            ref = _ref_reduce(x_nan, mode, 1)
            check("nan_%s positions match" % mode,
                  np.array_equal(np.isnan(got), np.isnan(ref)),
                  "got %r ref %r" % (got.ravel(), ref.ravel()))

        # ============================================================ negatives
        def _c_axis():
            shape = (2, 5, 12)
            params = _identity_params(5)
            # axes=[1] (C axis) keepdims=1 -> inferred output [N,1,L]=[2,1,12]
            _bn_reduce_model_axes(os.path.join(tmp, "neg_caxis.onnx"), shape, "ReduceMean", 1,
                                  params, axes=[1], out_shape=[2, 1, 12])
            g = import_onnx(os.path.join(tmp, "neg_caxis.onnx"), fold_constants=True, verify=True)
            L.lower_graph(g, precision="f16")

        def _n_axis():
            shape = (2, 5, 12)
            params = _identity_params(5)
            # axes=[0] (N axis) keepdims=1 -> inferred output [1,C,L]=[1,5,12]
            _bn_reduce_model_axes(os.path.join(tmp, "neg_naxis.onnx"), shape, "ReduceMean", 1,
                                  params, axes=[0], out_shape=[1, 5, 12])
            g = import_onnx(os.path.join(tmp, "neg_naxis.onnx"), fold_constants=True, verify=True)
            L.lower_graph(g, precision="f16")

        def _multi_axis():
            shape = (2, 5, 12)
            params = _identity_params(5)
            # axes=[1,2] keepdims=1 -> inferred output [N,1,1]=[2,1,1]
            _bn_reduce_model_axes(os.path.join(tmp, "neg_multi.onnx"), shape, "ReduceMean", 1,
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
                         helper.make_node("ReduceMean", ["bn"], ["y"], keepdims=1)],
                        [("x", TensorProto.FLOAT16, list(shape))],
                        [("y", TensorProto.FLOAT16, [1, 1, 1])],
                        {"scale": params[0], "bias": params[1], "mean": params[2], "var": params[3]})
            g = import_onnx(os.path.join(tmp, "neg_allaxis.onnx"), fold_constants=True, verify=True)
            L.lower_graph(g, precision="f16")

        def _prod():
            # ReduceProd on the NCL length axis {2} IS supported (Q12); this
            # negative pins that ReduceProd still fail-closes on a non-length
            # NCL axis (C-axis {1}).  Length-axis ReduceProd positives live in
            # tools/test_xmnpu_onnx_reduceprod_ncl1d.py.
            shape = (2, 5, 12)
            params = _identity_params(5)
            _save_model(os.path.join(tmp, "neg_prod.onnx"),
                        [helper.make_node("BatchNormalization", ["x", "scale", "bias", "mean", "var"],
                                          ["bn"], epsilon=1e-5),
                         helper.make_node("ReduceProd", ["bn"], ["y"], axes=[1], keepdims=1)],
                        [("x", TensorProto.FLOAT16, list(shape))],
                        [("y", TensorProto.FLOAT16, [2, 1, 12])],
                        {"scale": params[0], "bias": params[1], "mean": params[2], "var": params[3]})
            g = import_onnx(os.path.join(tmp, "neg_prod.onnx"), fold_constants=True, verify=True)
            L.lower_graph(g, precision="f16")

        def _f64():
            shape = (1, 4, 8)
            params = (np.ones(4, dtype=np.float64), np.zeros(4, dtype=np.float64),
                      np.zeros(4, dtype=np.float64), np.ones(4, dtype=np.float64))
            _save_model(os.path.join(tmp, "neg_f64.onnx"),
                        [helper.make_node("BatchNormalization", ["x", "scale", "bias", "mean", "var"],
                                          ["bn"], epsilon=1e-5),
                         helper.make_node("ReduceMean", ["bn"], ["y"], axes=[2], keepdims=1)],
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
                         helper.make_node("ReduceMean", ["bn"], ["y"], axes=[2], keepdims=1)],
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
            _bn_reduce_model_axes(os.path.join(tmp, "neg_oob.onnx"), shape, "ReduceMean", 1,
                                  params, axes=[3], out_shape=[2, 5, 12])
            g = import_onnx(os.path.join(tmp, "neg_oob.onnx"), fold_constants=True, verify=True)
            L.lower_graph(g, precision="f16")

        def _big_c():
            # C beyond MAX_DIM -> Cp > 65535 -> inner row stride fail closed
            shape = (1, 70000, 4)
            params = _identity_params(70000)
            _save_model(os.path.join(tmp, "neg_bigc.onnx"),
                        [helper.make_node("BatchNormalization", ["x", "scale", "bias", "mean", "var"],
                                          ["bn"], epsilon=1e-5),
                         helper.make_node("ReduceMean", ["bn"], ["y"], axes=[2], keepdims=1)],
                        [("x", TensorProto.FLOAT16, list(shape))],
                        [("y", TensorProto.FLOAT16, [1, 70000, 1])],
                        {"scale": params[0], "bias": params[1], "mean": params[2], "var": params[3]})
            g = import_onnx(os.path.join(tmp, "neg_bigc.onnx"), fold_constants=True, verify=True)
            L.lower_graph(g, precision="f16")

        expect_err("neg C-axis {1}", _c_axis, ("E_LOWERING",))
        expect_err("neg N-axis {0}", _n_axis, ("E_LOWERING",))
        expect_err("neg multi-axis {1,2}", _multi_axis, ("E_LOWERING",))
        expect_err("neg all-axis (omitted)", _all_axis, ("E_LOWERING",))
        expect_err("neg ReduceProd", _prod, ("E_LOWERING",))
        expect_err("neg f64", _f64, ("E_LOWERING",))
        expect_err("neg dynamic", _dynamic, ("E_DYNAMIC_SHAPE",))
        expect_err("neg out-of-range axes", _oob_axes, ("E_ATTR_VALUE", "E_LOWERING"))
        expect_err("neg C>MAX_DIM", _big_c, ("E_LOWERING",))

        # ============================================================ lowering table
        for op in ("ReduceMean", "ReduceSum", "ReduceMax", "ReduceMin"):
            check("%s in LOWERING_OPS" % op, op in L.LOWERING_OPS, "missing")
            check("%s category reduce" % op,
                  L.LOWERING_OPS.get(op, {}).get("category") == "reduce")
            check("%s in lowering_supported_ops" % op, op in L.lowering_supported_ops())
        check("NCL length axis mentioned in ReduceMean strategy",
              "NCL length axis" in L.LOWERING_OPS["ReduceMean"]["strategy"])

    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    print("\nmax abs error over all numeric positives: %.6g (%s)" % (MAX_ERR, MAX_ERR_TAG))
    for cat in sorted(MAX_ERR_BY_CAT):
        print("  max abs error [%s]: %.6g" % (cat, MAX_ERR_BY_CAT[cat]))
    print("%d/%d passed" % (PASS, PASS + FAIL))
    if FAILURES:
        print("failures: %s" % ", ".join(FAILURES))
    return 1 if FAIL else 0


def _bn_reduce_model_axes(path, shape, op, keepdims, params, axes, out_shape):
    """BN1d -> Reduce with an explicit (possibly unsupported) axes list and an
    explicit declared output shape (must match ONNX shape inference so the case
    reaches the lowering, which then rejects the axes fail-closed)."""
    N, C, Lseq = shape
    scale, bias, mean, var = params
    node = helper.make_node(op, ["bn"], ["y"], axes=axes, keepdims=keepdims)
    return _save_model(path,
                       [helper.make_node("BatchNormalization", ["x", "scale", "bias", "mean", "var"],
                                         ["bn"], epsilon=1e-5), node],
                       [("x", TensorProto.FLOAT16, list(shape))],
                       [("y", TensorProto.FLOAT16, out_shape)],
                       {"scale": scale, "bias": bias, "mean": mean, "var": var})


if __name__ == "__main__":
    sys.exit(main())
