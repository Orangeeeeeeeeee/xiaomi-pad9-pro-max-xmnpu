#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""P1 Stage B ext (task Q5): ONNX rank-3 NCL (1D) MaxPool/AveragePool with
dilation>1 and/or ceil_mode=1 — conservative host-lowering extension.

Scope
-----
The rank-3 NCL [N,C,L] 1-D pool lowering (tools/xmnpu_lowering.py) is extended
to support, via the gather+tile fallback only:
  * MaxPool   dilations>1   (kernel taps spread to o*S + k*dil)
  * MaxPool   ceil_mode=1   (output length rounded up; out-of-range taps read -inf pad)
  * AveragePool ceil_mode=1 (out-of-range taps read 0 pad; divisor per count_include_pad)
  * MaxPool   dilation>1 AND ceil_mode=1 combined
The kc-asm `xmnpu_kernels_pool` path is gated on dilation==1 / ceil_mode==0, so
any dilation>1 or ceil_mode=1 rank-3 pool falls back to gather+tile.  rank-4 2-D
pool dilation/ceil remain fail-closed (byte-level regression — `_pool_common`
unchanged).  AveragePool has no `dilations` attribute in ONNX (the checker
rejects it), so AveragePool dilation is not applicable.

References
----------
Primary: ONNX `ReferenceEvaluator` (gold standard, fp32).  Cross-check: an
independent explicit-loop numpy reference (no numpy pooling shortcuts) for the
headline features, validating that ReferenceEvaluator and numpy agree.  The
lowering output (f16 compute) is compared against both.  Tolerance atol=rtol=2e-2
(pooling does not amplify error; matches the Conv1d/pool1d Stage A suites).

Host-only.  No device, no NPU, no adb/su.  Self-contained temp fixture, cleaned up.

Run:  tools/mlvenv/bin/python tools/test_xmnpu_onnx_pool1d_ext.py
"""
from __future__ import annotations

import copy
import os
import sys
import tempfile

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
from onnx.reference import ReferenceEvaluator

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import xmnpu_graph_compiler as GC  # noqa: E402
import xmnpu_lowering as L  # noqa: E402
from xmnpu_ir import XmnpuError  # noqa: E402
from xmnpu_onnx_importer import import_onnx  # noqa: E402

PASS = 0
FAIL = 0
FAILURES: list = []
MAX_ERR = 0.0  # track the largest observed |lowering - reference| across cases

ATOL = 2e-2
RTOL = 2e-2


def check(name, cond, detail=""):
    global PASS, FAIL
    if cond:
        PASS += 1
        print("PASS  %s" % name)
    else:
        FAIL += 1
        FAILURES.append(name)
        print("FAIL  %s  %s" % (name, detail))
    return bool(cond)


def _save_model(path, nodes, inputs, outputs, inits, opset=13):
    graph = helper.make_graph(
        nodes, "g",
        [helper.make_tensor_value_info(n, dt, shp) for n, dt, shp in inputs],
        [helper.make_tensor_value_info(n, dt, shp) for n, dt, shp in outputs],
        [numpy_helper.from_array(np.asarray(a), name=n) for n, a in inits.items()],
    )
    m = helper.make_model(graph, opset_imports=[helper.make_opsetid("", opset)])
    onnx.checker.check_model(m)
    onnx.save(m, path)
    return path


# ---------------------------------------------------------------- references
def _ref_maxpool1d(x, K, S, pl=0, pr=0, dil=1, ceil=0):
    """Independent explicit-loop MaxPool1d reference (fp32, -inf padding).

    Window o covers input positions o*S - pl + k*dil for k in 0..K-1; positions
    outside [0,L) are -inf.  dil>1 spreads the taps; ceil=1 rounds OL up (ONNX).
    """
    x = np.asarray(x, dtype=np.float32)
    N, C, Lin = x.shape
    eff_k = (K - 1) * dil + 1
    num = Lin + pl + pr - eff_k
    if ceil:
        OL = -(-num // S) + 1
        if (OL - 1) * S >= Lin + pl:
            OL -= 1
    else:
        OL = num // S + 1
    out = np.full((N, C, OL), -np.inf, dtype=np.float32)
    for n in range(N):
        for c in range(C):
            for o in range(OL):
                best = -np.inf
                for k in range(K):
                    j = o * S - pl + k * dil
                    if 0 <= j < Lin and x[n, c, j] > best:
                        best = x[n, c, j]
                out[n, c, o] = best
    return out


def _ref_avgpool1d(x, K, S, pl=0, pr=0, cip=0, ceil=0):
    """Independent explicit-loop AveragePool1d reference (fp32, zero padding).

    Padded/out-of-range positions contribute 0 to the sum.  count_include_pad=0
    -> divisor = number of valid positions; =1 -> divisor = K.  ceil=1 rounds OL up.
    """
    x = np.asarray(x, dtype=np.float32)
    N, C, Lin = x.shape
    eff_k = K  # AveragePool has no dilation
    num = Lin + pl + pr - eff_k
    if ceil:
        OL = -(-num // S) + 1
        if (OL - 1) * S >= Lin + pl:
            OL -= 1
    else:
        OL = num // S + 1
    out = np.zeros((N, C, OL), dtype=np.float32)
    for n in range(N):
        for c in range(C):
            for o in range(OL):
                s = 0.0
                cnt = 0
                for k in range(K):
                    j = o * S - pl + k
                    if 0 <= j < Lin:
                        s += x[n, c, j]
                        cnt += 1
                    elif cip == 1:
                        cnt += 1
                out[n, c, o] = (s / cnt) if cnt > 0 else 0.0
    return out


def _ref_conv1d(x, w, *, stride=1, pads=(0, 0)):
    """Independent explicit-loop Conv1d reference (fp32), for chained tests."""
    x = np.asarray(x, dtype=np.float32)
    w = np.asarray(w, dtype=np.float32)
    N, C, Lx = x.shape
    OC, Cg, K = w.shape
    pl, pr = [int(p) for p in pads]
    xpad = np.pad(x, ((0, 0), (0, 0), (pl, pr)))
    OL = (Lx + pl + pr - K) // stride + 1
    y = np.zeros((N, OC, OL), dtype=np.float32)
    for n in range(N):
        for oc in range(OC):
            for ic in range(C):
                for k in range(K):
                    pos = k
                    y[n, oc] += xpad[n, ic, pos:pos + OL * stride:stride] * w[oc, ic, k]
    return y.astype(np.float32)


# ---------------------------------------------------------------- run helpers
def _run_pool1d(model_path, x, out_name=None):
    """Import -> lower(f16) -> compile -> interpret; return output as NCL fp32."""
    g = import_onnx(model_path, fold_constants=True, verify=True)
    res = L.lower_graph(g, precision="f16")
    inp = res.io_layout["inputs"]["x"]
    out_ent = (res.io_layout["outputs"][out_name] if out_name
               else list(res.io_layout["outputs"].values())[0])
    check("io input layout NCL/NHWC",
          inp["logical_layout"] == "NCL" and inp["physical_layout"] == "NHWC", "%r" % (inp,))
    check("io output layout NCL/NHWC",
          out_ent["logical_layout"] == "NCL" and out_ent["physical_layout"] == "NHWC", "%r" % (out_ent,))
    N, C, Lx = [int(d) for d in inp["logical_shape"]]
    Cp = int(inp["channel_pad"])
    phys = np.zeros((N, 1, Lx, Cp), dtype=np.float16)
    phys[:, 0, :, :C] = np.asarray(x, dtype=np.float16).transpose(0, 2, 1)
    ir = copy.deepcopy(res.legacy_ir)
    for it in ir["inputs"]:
        if it["name"] == inp["buffer"]:
            it["init"] = "hex:" + phys.tobytes().hex()
    comp = GC.compile_graph(ir)
    env = GC.interpret(ir, comp)
    ob = env[out_ent["buffer"]]
    arr = np.frombuffer(ob, dtype=np.float16).astype(np.float32)
    No, Co, Lo = [int(d) for d in out_ent["logical_shape"]]
    CpO = int(out_ent["channel_pad"])
    out_phys = arr[:No * 1 * Lo * CpO].reshape(No, 1, Lo, CpO)
    return out_phys[:, 0, :, :Co].transpose(0, 2, 1).reshape(No, Co, Lo)


def _ref_eval(model_path, feeds):
    m = onnx.load(model_path)
    fe = ReferenceEvaluator(m)
    return fe.run(None, {k: np.asarray(v, dtype=np.float32) for k, v in feeds.items()})[0]


def _max_err(a, b):
    global MAX_ERR
    a = np.asarray(a, np.float32)
    b = np.asarray(b, np.float32)
    diff = np.abs(a - b)
    both_neginf = np.isneginf(a) & np.isneginf(b)
    diff = np.where(both_neginf, 0.0, diff)
    e = float(np.max(diff))
    if np.isfinite(e) and e > MAX_ERR:
        MAX_ERR = e
    return e


def _tol_ok(e, ref):
    return e <= ATOL + RTOL * float(np.max(np.abs(ref)))


def expect_err(name, fn, codes):
    try:
        fn()
    except XmnpuError as ex:
        check(name, ex.code in codes, "code=%s msg=%s" % (ex.code, str(ex)[:100]))
        return
    except Exception as ex:  # noqa: BLE001
        check(name, False, "unexpected %s: %s" % (type(ex).__name__, str(ex)[:100]))
        return
    check(name, False, "no error raised (expected %s)" % (codes,))


# ---------------------------------------------------------------- main
def main():
    rng = np.random.default_rng(20261228)
    tmp = tempfile.mkdtemp(prefix="xmnpu_pool1d_ext_")
    try:
        # ---- 0) reference cross-check: ReferenceEvaluator vs independent numpy --
        # Validate the gold-standard reference against an explicit-loop numpy ref
        # for the headline features (MaxPool dilation, MaxPool ceil, AvgPool ceil).
        for (tag, op, xsh, kw, ref_fn) in [
            ("xchk_max_dil2", "MaxPool", (1, 2, 6), dict(kernel=2, stride=2, dil=2),
             lambda x: _ref_maxpool1d(x, 2, 2, dil=2)),
            ("xchk_max_ceil", "MaxPool", (1, 2, 7), dict(kernel=3, stride=2, ceil=1),
             lambda x: _ref_maxpool1d(x, 3, 2, ceil=1)),
            ("xchk_avg_ceil", "AveragePool", (1, 2, 6), dict(kernel=2, stride=2, ceil=1, cip=0),
             lambda x: _ref_avgpool1d(x, 2, 2, ceil=0 + 1, cip=0)),
        ]:
            N, C, Lin = xsh
            K, S = kw["kernel"], kw["stride"]
            pl, pr = kw.get("pl", 0), kw.get("pr", 0)
            dil, ceil, cip = kw.get("dil", 1), kw.get("ceil", 0), kw.get("cip", 0)
            eff_k = (K - 1) * dil + 1
            num = Lin + pl + pr - eff_k
            if ceil:
                OL = -(-num // S) + 1
                if (OL - 1) * S >= Lin + pl:
                    OL -= 1
            else:
                OL = num // S + 1
            na = {"kernel_shape": [K], "strides": [S], "pads": [pl, pr],
                  "auto_pad": "NOTSET", "ceil_mode": int(ceil)}
            if op == "MaxPool":
                na["dilations"] = [dil]
            else:
                na["count_include_pad"] = int(cip)
            node = helper.make_node(op, ["x"], ["y"], **na)
            p = _save_model(os.path.join(tmp, tag + ".onnx"), [node],
                            [("x", TensorProto.FLOAT, [N, C, Lin])],
                            [("y", TensorProto.FLOAT, [N, C, OL])], {})
            x = rng.standard_normal(xsh).astype(np.float32)
            ref_np = ref_fn(x)
            ref_or = _ref_eval(p, {"x": x})
            e = _max_err(ref_or, ref_np)
            check(tag + " ref OR==numpy", e <= 1e-5, "max_abs=%.2e" % e)

        # ---- 1) MaxPool dilation>1 matrix -------------------------------------
        for (tag, xsh, kw) in [
            ("max_dil2_k2s2_L6", (1, 2, 6), dict(kernel=2, stride=2, dil=2)),
            ("max_dil2_k3s1_L7", (1, 2, 7), dict(kernel=3, stride=1, dil=2)),
            ("max_dil3_k2s2_L8", (1, 3, 8), dict(kernel=2, stride=2, dil=3)),
            ("max_dil2_k2s1_pad_L5", (1, 2, 5), dict(kernel=2, stride=1, dil=2, pl=1, pr=1)),
            ("max_dil2_n2_L6", (2, 2, 6), dict(kernel=2, stride=2, dil=2)),
            ("max_dil2_k2s2_Lodd", (1, 2, 7), dict(kernel=2, stride=2, dil=2)),
            ("max_dil2_k2s2_Lsmall", (1, 1, 4), dict(kernel=2, stride=2, dil=2)),
            ("max_dil4_k2s1_L6", (1, 2, 6), dict(kernel=2, stride=1, dil=4)),
        ]:
            N, C, Lin = xsh
            K, S = kw["kernel"], kw["stride"]
            pl, pr = kw.get("pl", 0), kw.get("pr", 0)
            dil = kw["dil"]
            eff_k = (K - 1) * dil + 1
            OL = (Lin + pl + pr - eff_k) // S + 1
            node = helper.make_node("MaxPool", ["x"], ["y"], kernel_shape=[K], strides=[S],
                                    pads=[pl, pr], auto_pad="NOTSET", ceil_mode=0, dilations=[dil])
            p = _save_model(os.path.join(tmp, tag + ".onnx"), [node],
                            [("x", TensorProto.FLOAT, [N, C, Lin])],
                            [("y", TensorProto.FLOAT, [N, C, OL])], {})
            x = rng.standard_normal(xsh).astype(np.float32)
            out = _run_pool1d(p, x)
            ref = _ref_eval(p, {"x": x})
            ref_np = _ref_maxpool1d(x, K, S, pl, pr, dil=dil)
            e = _max_err(out, ref)
            check(tag + " numeric", _tol_ok(e, ref), "max_abs=%.6f" % e)
            check(tag + " shape", out.shape == ref.shape, "%s vs %s" % (out.shape, ref.shape))
            e_np = _max_err(ref, ref_np)
            check(tag + " OR==numpy", e_np <= 1e-5, "max_abs=%.2e" % e_np)

        # ---- 2) MaxPool ceil_mode=1 matrix ------------------------------------
        for (tag, xsh, kw) in [
            ("max_ceil_k2s2_L6", (1, 2, 6), dict(kernel=2, stride=2, ceil=1)),
            ("max_ceil_k3s2_L7", (1, 2, 7), dict(kernel=3, stride=2, ceil=1)),
            ("max_ceil_k2s3_L5", (1, 2, 5), dict(kernel=2, stride=3, ceil=1)),
            ("max_ceil_k2s2_pad_L4", (1, 2, 4), dict(kernel=2, stride=2, ceil=1, pl=1, pr=0)),
            ("max_ceil_n2_L6", (2, 2, 6), dict(kernel=2, stride=2, ceil=1)),
            ("max_ceil_k2s2_Lodd", (1, 2, 7), dict(kernel=2, stride=2, ceil=1)),
            ("max_ceil_k3s3_L5", (1, 2, 5), dict(kernel=3, stride=3, ceil=1)),
        ]:
            N, C, Lin = xsh
            K, S = kw["kernel"], kw["stride"]
            pl, pr = kw.get("pl", 0), kw.get("pr", 0)
            eff_k = K
            num = Lin + pl + pr - eff_k
            OL = -(-num // S) + 1
            if (OL - 1) * S >= Lin + pl:
                OL -= 1
            node = helper.make_node("MaxPool", ["x"], ["y"], kernel_shape=[K], strides=[S],
                                    pads=[pl, pr], auto_pad="NOTSET", ceil_mode=1)
            p = _save_model(os.path.join(tmp, tag + ".onnx"), [node],
                            [("x", TensorProto.FLOAT, [N, C, Lin])],
                            [("y", TensorProto.FLOAT, [N, C, OL])], {})
            x = rng.standard_normal(xsh).astype(np.float32)
            out = _run_pool1d(p, x)
            ref = _ref_eval(p, {"x": x})
            ref_np = _ref_maxpool1d(x, K, S, pl, pr, ceil=1)
            e = _max_err(out, ref)
            check(tag + " numeric", _tol_ok(e, ref), "max_abs=%.6f" % e)
            check(tag + " shape", out.shape == ref.shape, "%s vs %s" % (out.shape, ref.shape))
            e_np = _max_err(ref, ref_np)
            check(tag + " OR==numpy", e_np <= 1e-5, "max_abs=%.2e" % e_np)

        # ---- 3) MaxPool dilation>1 AND ceil_mode=1 combined -------------------
        for (tag, xsh, kw) in [
            ("max_dil2_ceil_k2s2_L6", (1, 2, 6), dict(kernel=2, stride=2, dil=2, ceil=1)),
            ("max_dil3_ceil_k2s3_L7", (1, 2, 7), dict(kernel=2, stride=3, dil=3, ceil=1)),
            ("max_dil2_ceil_pad_L5", (1, 2, 5), dict(kernel=2, stride=2, dil=2, ceil=1, pl=1, pr=0)),
        ]:
            N, C, Lin = xsh
            K, S = kw["kernel"], kw["stride"]
            pl, pr = kw.get("pl", 0), kw.get("pr", 0)
            dil, ceil = kw["dil"], kw["ceil"]
            eff_k = (K - 1) * dil + 1
            num = Lin + pl + pr - eff_k
            OL = -(-num // S) + 1
            if (OL - 1) * S >= Lin + pl:
                OL -= 1
            node = helper.make_node("MaxPool", ["x"], ["y"], kernel_shape=[K], strides=[S],
                                    pads=[pl, pr], auto_pad="NOTSET", ceil_mode=1, dilations=[dil])
            p = _save_model(os.path.join(tmp, tag + ".onnx"), [node],
                            [("x", TensorProto.FLOAT, [N, C, Lin])],
                            [("y", TensorProto.FLOAT, [N, C, OL])], {})
            x = rng.standard_normal(xsh).astype(np.float32)
            out = _run_pool1d(p, x)
            ref = _ref_eval(p, {"x": x})
            ref_np = _ref_maxpool1d(x, K, S, pl, pr, dil=dil, ceil=1)
            e = _max_err(out, ref)
            check(tag + " numeric", _tol_ok(e, ref), "max_abs=%.6f" % e)
            check(tag + " shape", out.shape == ref.shape, "%s vs %s" % (out.shape, ref.shape))
            e_np = _max_err(ref, ref_np)
            check(tag + " OR==numpy", e_np <= 1e-5, "max_abs=%.2e" % e_np)

        # ---- 4) AveragePool ceil_mode=1 matrix (cip 0/1, pads, N=2) -----------
        for (tag, xsh, kw) in [
            ("avg_ceil_k2s2_L6_cip0", (1, 2, 6), dict(kernel=2, stride=2, ceil=1, cip=0)),
            ("avg_ceil_k2s2_L6_cip1", (1, 2, 6), dict(kernel=2, stride=2, ceil=1, cip=1)),
            ("avg_ceil_k3s2_L7_cip0", (1, 2, 7), dict(kernel=3, stride=2, ceil=1, cip=0)),
            ("avg_ceil_n2_L6_cip0", (2, 2, 6), dict(kernel=2, stride=2, ceil=1, cip=0)),
            ("avg_ceil_k2s3_pad_L5_cip1", (1, 2, 5), dict(kernel=2, stride=3, ceil=1, cip=1, pl=1, pr=0)),
            ("avg_ceil_k2s2_Lodd_cip0", (1, 2, 7), dict(kernel=2, stride=2, ceil=1, cip=0)),
        ]:
            N, C, Lin = xsh
            K, S = kw["kernel"], kw["stride"]
            pl, pr = kw.get("pl", 0), kw.get("pr", 0)
            cip, ceil = kw["cip"], kw["ceil"]
            num = Lin + pl + pr - K
            OL = -(-num // S) + 1
            if (OL - 1) * S >= Lin + pl:
                OL -= 1
            node = helper.make_node("AveragePool", ["x"], ["y"], kernel_shape=[K], strides=[S],
                                    pads=[pl, pr], auto_pad="NOTSET", ceil_mode=1,
                                    count_include_pad=int(cip))
            p = _save_model(os.path.join(tmp, tag + ".onnx"), [node],
                            [("x", TensorProto.FLOAT, [N, C, Lin])],
                            [("y", TensorProto.FLOAT, [N, C, OL])], {})
            x = rng.standard_normal(xsh).astype(np.float32)
            out = _run_pool1d(p, x)
            ref = _ref_eval(p, {"x": x})
            ref_np = _ref_avgpool1d(x, K, S, pl, pr, cip=cip, ceil=1)
            e = _max_err(out, ref)
            check(tag + " numeric", _tol_ok(e, ref), "max_abs=%.6f" % e)
            check(tag + " shape", out.shape == ref.shape, "%s vs %s" % (out.shape, ref.shape))
            e_np = _max_err(ref, ref_np)
            check(tag + " OR==numpy", e_np <= 1e-5, "max_abs=%.2e" % e_np)

        # ---- 5) chained Conv -> Pool (ncl1d intermediate) ---------------------
        # Conv1d (ONNX "Conv", kernel_shape=[K]) -> MaxPool(dilation) / AveragePool(ceil)
        for (tag, op, xsh, OC, Kc, pool_kw, OL_pool) in [
            ("chain_max_dil2", "MaxPool", (1, 3, 8), 4, 3, dict(kernel=2, stride=2, dil=2), 2),
            ("chain_avg_ceil", "AveragePool", (1, 3, 7), 4, 3, dict(kernel=2, stride=2, ceil=1, cip=0), 3),
            ("chain_max_ceil_n2", "MaxPool", (2, 3, 7), 4, 3, dict(kernel=2, stride=2, ceil=1), 3),
        ]:
            N, C, Lin = xsh
            w = (rng.standard_normal((OC, C, Kc)) * 0.3).astype(np.float32)
            conv_out = (Lin - Kc) // 1 + 1
            node_conv = helper.make_node("Conv", ["x", "w"], ["c"], kernel_shape=[Kc], strides=[1])
            pk = pool_kw
            if op == "MaxPool":
                node_pool = helper.make_node("MaxPool", ["c"], ["y"], kernel_shape=[pk["kernel"]],
                                             strides=[pk["stride"]], dilations=[pk.get("dil", 1)],
                                             ceil_mode=int(pk.get("ceil", 0)))
            else:
                node_pool = helper.make_node("AveragePool", ["c"], ["y"], kernel_shape=[pk["kernel"]],
                                             strides=[pk["stride"]], ceil_mode=int(pk.get("ceil", 0)),
                                             count_include_pad=int(pk.get("cip", 0)))
            p = _save_model(os.path.join(tmp, tag + ".onnx"), [node_conv, node_pool],
                            [("x", TensorProto.FLOAT, [N, C, Lin])],
                            [("y", TensorProto.FLOAT, [N, OC, OL_pool])], {"w": w})
            x = rng.standard_normal(xsh).astype(np.float32)
            out = _run_pool1d(p, x, out_name="y")
            ref = _ref_eval(p, {"x": x})
            e = _max_err(out, ref)
            check(tag + " numeric", _tol_ok(e, ref), "max_abs=%.6f" % e)
            check(tag + " shape", out.shape == ref.shape, "%s vs %s" % (out.shape, ref.shape))

        # ---- 6) negatives / unsupported combinations (fail-closed) ------------
        # rank-4 2-D pool dilation=2 with the CORRECT output shape -> still rejected
        # by `_pool_common` (byte-level regression: rank-4 path unchanged).
        def _neg_r4_dil():
            node = helper.make_node("MaxPool", ["x"], ["y"], kernel_shape=[2, 2], strides=[2, 2],
                                    dilations=[2, 2])
            # eff_k=3 -> OL=(6-3)//2+1=2  (correct dilation-aware shape)
            p = _save_model(os.path.join(tmp, "neg_r4_dil.onnx"), [node],
                            [("x", TensorProto.FLOAT, [1, 2, 6, 6])],
                            [("y", TensorProto.FLOAT, [1, 2, 2, 2])], {})
            g = import_onnx(p, fold_constants=True, verify=True)
            L.lower_graph(g, precision="f16")
        expect_err("neg rank-4 dilation=2", _neg_r4_dil, ("E_LOWERING", "E_SHAPE_INFER"))

        # rank-4 2-D pool ceil_mode=1 -> still rejected.
        def _neg_r4_ceil():
            node = helper.make_node("MaxPool", ["x"], ["y"], kernel_shape=[2, 2], strides=[2, 2],
                                    ceil_mode=1)
            p = _save_model(os.path.join(tmp, "neg_r4_ceil.onnx"), [node],
                            [("x", TensorProto.FLOAT, [1, 2, 6, 6])],
                            [("y", TensorProto.FLOAT, [1, 2, 3, 3])], {})
            g = import_onnx(p, fold_constants=True, verify=True)
            L.lower_graph(g, precision="f16")
        expect_err("neg rank-4 ceil_mode=1", _neg_r4_ceil, ("E_LOWERING", "E_SHAPE_INFER"))

        # AveragePool with a dilations attribute -> ONNX checker rejects (no such attr).
        def _neg_avg_dil():
            node = helper.make_node("AveragePool", ["x"], ["y"], kernel_shape=[2], strides=[2],
                                    dilations=[2])
            _save_model(os.path.join(tmp, "neg_avg_dil.onnx"), [node],
                        [("x", TensorProto.FLOAT, [1, 2, 6])],
                        [("y", TensorProto.FLOAT, [1, 2, 3])], {})
        try:
            _neg_avg_dil()
            check("neg AveragePool dilations", False, "no error raised (expected checker rejection)")
        except onnx.checker.ValidationError as ex:
            check("neg AveragePool dilations", "dilations" in str(ex), "msg=%s" % str(ex)[:80])
        except Exception as ex:  # noqa: BLE001
            check("neg AveragePool dilations", False, "unexpected %s: %s" % (type(ex).__name__, str(ex)[:80]))

        # MaxPool dilation making eff_k > L+pad -> output length < 1 -> fail-closed.
        def _neg_dil_too_big():
            node = helper.make_node("MaxPool", ["x"], ["y"], kernel_shape=[3], strides=[1],
                                    dilations=[4])  # eff_k=9 > L=6
            p = _save_model(os.path.join(tmp, "neg_dil_big.onnx"), [node],
                            [("x", TensorProto.FLOAT, [1, 2, 6])],
                            [("y", TensorProto.FLOAT, [1, 2, 1])], {})
            g = import_onnx(p, fold_constants=True, verify=True)
            L.lower_graph(g, precision="f16")
        expect_err("neg dilation eff_k>L", _neg_dil_too_big, ("E_SHAPE_INFER", "E_LOWERING"))

        print("\nSUMMARY  %d passed, %d failed" % (PASS, FAIL))
        print("max |lowering - ReferenceEvaluator| across all cases = %.6f" % MAX_ERR)
        if FAILURES:
            print("failures: %s" % ", ".join(FAILURES))
        return 1 if FAIL else 0
    finally:
        import shutil
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())