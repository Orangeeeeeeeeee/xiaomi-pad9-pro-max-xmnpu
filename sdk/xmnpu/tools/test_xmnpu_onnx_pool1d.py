#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""P1 Stage B: ONNX rank-3 NCL (1D) MaxPool/AveragePool f16 N>=1 host-lowering regression.

Scope: rank-3 NCL [N,C,L] MaxPool/AveragePool, f16 compute, N>=1 (batch),
static shape, auto_pad normalized to pads by the importer.  The lowering lifts
the 1-D geometry to the equivalent 2-D pool on [N,C,1,L] (KH=1, KW=K; strides
[1,S]; pads [0,p_begin,0,p_end]) and reuses the existing 2-D pool path / kernel
selection — the same registration/lowering contract Conv1d uses for rank-3 NCL
graph inputs and outputs (physical NHWC [N,1,L,Cp]).  Stage B removes the
Stage A N==1 gate: both emission paths are already batch-aware (xmnpu_kernels_pool
expansion loops per batch with src_off/dst_off; the gather+tile fallback carries
dims=[N,H*W,Cp] and per-batch copy2d), proven by the rank-4 N=2 pool cases.
N=1 behavior is unchanged (regression cases kept below).

Each positive case builds a tiny ONNX graph, imports it
(`xmnpu_onnx_importer.import_onnx`), lowers it (`xmnpu_lowering.lower_graph`,
precision="f16"), compiles + interprets the legacy xkg IR
(`xmnpu_graph_compiler`), and compares against an INDEPENDENT explicit-loop
numpy fp32 reference (no numpy pooling shortcuts).  Negative cases assert a
structured `XmnpuError` code (fail-closed: no crash, no silent truncation, no
silent miscompute).

Covered (N=1 Stage A matrix, kept): MaxPool/AveragePool x kernel {2,3} x stride
{1,2} x pads {0, asymmetric}, kernel 1 identity, count_include_pad {0,1} with
pads, auto_pad SAME_UPPER / SAME_LOWER / VALID via the importer, f16
graph-input dtype, channel padding (Cp>C and Cp==C), multi-band output, chained
Conv1d->MaxPool and MaxPool->MaxPool (ncl1d intermediates).
Covered (Stage B batch): N=2/3/4 MaxPool/AveragePool, asymmetric pads,
count_include_pad, auto_pad, f16 input dtype, Cp>C, multi-band (banded
fallback), chained Conv1d->MaxPool N=2/3 and MaxPool->MaxPool N=2.
Negatives (fail-closed): rank-5, f64 / i8 dtype, wrong declared output shape,
empty window, AveragePool zero-valid window.  (task Q5: MaxPool dilation>1 and
ceil_mode=1 moved from negatives to positives — see pos dilation=2 / pos
ceil_mode=1 above and tools/test_xmnpu_onnx_pool1d_ext.py for the full matrix.)

Run:  tools/mlvenv/bin/python tools/test_xmnpu_onnx_pool1d.py
No device, no NPU, no adb/su.  Host-only.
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

PASS = 0
FAIL = 0
FAILURES: list = []

# f16 compute tolerance (matches the Conv1d Stage A suite; pooling does not
# amplify error, so 2e-2 is generous for max and 3e-2 for chained conv+pool).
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
        [numpy_helper.from_array(np.asarray(arr), name=nm) for nm, arr in inits.items()],
    )
    m = helper.make_model(graph, opset_imports=[helper.make_opsetid("", opset)])
    onnx.checker.check_model(m)
    onnx.save(m, path)
    return path


# ---------------------------------------------------------------- references
def _ref_maxpool1d(x, K, S, pl=0, pr=0, dil=1, ceil=0):
    """Independent explicit-loop MaxPool1d reference (fp32, -inf padding).

    x [N,C,L] -> [N,C,OL]; window o covers input positions o*S-pl + k*dil for
    k in 0..K-1; positions outside [0,L) are -inf (ONNX MaxPool padding).
    dil>1 spreads the taps (task Q5); ceil=1 rounds the output length up using
    the ONNX rule.  dil=1 / ceil=0 reproduce the pre-existing behaviour exactly.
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


def _ref_avgpool1d(x, K, S, pl=0, pr=0, cip=0):
    """Independent explicit-loop AveragePool1d reference (fp32, zero padding).

    x [N,C,L] -> [N,C,OL].  Padded positions contribute 0 to the sum.
    count_include_pad=0 -> divisor = number of valid (non-pad) positions;
    count_include_pad=1 -> divisor = K (pad cells counted).  A window with zero
    valid positions and cip=0 is undefined (ONNX) — the lowering rejects it, so
    this reference is only used for windows with >=1 valid position.
    """
    x = np.asarray(x, dtype=np.float32)
    N, C, Lin = x.shape
    OL = (Lin + pl + pr - K) // S + 1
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


def _ref_conv1d(x, w, b, *, stride=1, dilation=1, pads=(0, 0)):
    """Independent explicit-loop Conv1d reference (fp32), for the chained test."""
    x = np.asarray(x, dtype=np.float32)
    w = np.asarray(w, dtype=np.float32)
    N, C, Lx = x.shape
    OC, Cg, K = w.shape
    pl, pr = [int(p) for p in pads]
    xpad = np.pad(x, ((0, 0), (0, 0), (pl, pr)))
    OL = (Lx + pl + pr - dilation * (K - 1) - 1) // stride + 1
    y = np.zeros((N, OC, OL), dtype=np.float32)
    for n in range(N):
        for oc in range(OC):
            for ic in range(C):
                for k in range(K):
                    pos = k * dilation
                    y[n, oc] += xpad[n, ic, pos:pos + OL * stride:stride] * w[oc, ic, k]
    if b is not None:
        y += np.asarray(b, dtype=np.float32).reshape(1, -1, 1)
    return y.astype(np.float32)


# ---------------------------------------------------------------- geometry helpers
def _pool_ol(dim, K, S, pl=0, pr=0, dil=1, ceil=0):
    """Output spatial length matching the importer's shape inference."""
    eff_k = (K - 1) * dil + 1
    num = dim + pl + pr - eff_k
    if num < 0:
        return None
    if ceil:
        o = -(-num // S) + 1
        if (o - 1) * S >= dim + pl:
            o -= 1
    else:
        o = num // S + 1
    return o if o >= 1 else None


def _auto_pad_pads(dim, K, S, auto_pad, dil=1):
    """(p_begin, p_end) matching the importer's auto_pad normalization
    (tools/xmnpu_onnx_importer.py:3886-3925).  VALID -> zero pads; SAME_* ->
    o=ceil(dim/S), total=max((o-1)*S+eff_k-dim,0), begin split by UPPER/LOWER."""
    if auto_pad == "VALID":
        return 0, 0
    eff_k = (K - 1) * dil + 1
    o = -(-dim // S)  # ceil(dim / S)
    total = max((o - 1) * S + eff_k - dim, 0)
    begin = total // 2 if auto_pad == "SAME_UPPER" else total - total // 2
    return begin, total - begin


# ---------------------------------------------------------------- run helpers
def _run_pool1d(model_path, x, out_name=None):
    """Import -> lower(f16) -> compile -> interpret; return output as NCL fp32.

    Asserts the Stage A io contract: rank-3 NCL logical <-> NHWC [N,1,L,Cp]
    physical for both input and output.  Staging is manual per io_entry
    (pack_input's rank-3 NCL branch is a pre-existing Stage C gap).
    """
    g = import_onnx(model_path, fold_constants=True, verify=True)
    res = L.lower_graph(g, precision="f16")
    inp = res.io_layout["inputs"]["x"]
    out_ent = res.io_layout["outputs"][out_name] if out_name else list(res.io_layout["outputs"].values())[0]
    check("io input layout NCL/NHWC",
          inp["logical_layout"] == "NCL" and inp["physical_layout"] == "NHWC",
          "%r" % (inp,))
    check("io output layout NCL/NHWC",
          out_ent["logical_layout"] == "NCL" and out_ent["physical_layout"] == "NHWC",
          "%r" % (out_ent,))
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
    out_arr = np.frombuffer(ob, dtype=np.float16).astype(np.float32)
    No, Co, Lo = [int(d) for d in out_ent["logical_shape"]]
    CpO = int(out_ent["channel_pad"])
    out_phys = out_arr[:No * 1 * Lo * CpO].reshape(No, 1, Lo, CpO)
    return out_phys[:, 0, :, :Co].transpose(0, 2, 1).reshape(No, Co, Lo)


def _make_pool1d_model(tmp, op, x_shape, kernel, stride, *, pads=None, auto_pad=None,
                       cip=None, ceil=0, dil=1, in_dtype=TensorProto.FLOAT,
                       out_shape=None, tag="p"):
    """Build a rank-3 pool ONNX model; returns (path, OL)."""
    N, C, Lin = x_shape
    if auto_pad is not None:
        pl, pr = _auto_pad_pads(Lin, kernel, stride, auto_pad, dil=dil)
    elif pads is not None:
        pl, pr = int(pads[0]), int(pads[1])
    else:
        pl, pr = 0, 0
    OL = _pool_ol(Lin, kernel, stride, pl, pr, dil=dil, ceil=ceil)
    attrs = {"kernel_shape": [int(kernel)], "strides": [int(stride)],
             "pads": [pl, pr], "auto_pad": "NOTSET", "ceil_mode": int(ceil)}
    if auto_pad is not None:
        attrs["auto_pad"] = auto_pad
    if op == "MaxPool":
        attrs["dilations"] = [int(dil)]
    else:
        attrs["count_include_pad"] = int(cip or 0)
    node = helper.make_node(op, ["x"], ["y"], **attrs)
    if out_shape is None:
        out_shape = [N, C, OL]
    path = os.path.join(tmp, "%s.onnx" % tag)
    # Pool preserves dtype: the importer infers the output dtype from the input,
    # so the declared output type must match (f16 in -> f16 out, f32 in -> f32 out).
    return _save_model(path, [node],
                       [("x", in_dtype, [N, C, Lin])],
                       [("y", in_dtype, out_shape)],
                       {}), OL


def expect_err(name, fn, codes):
    """Assert fn() raises XmnpuError with code in `codes` (fail-closed)."""
    try:
        fn()
    except XmnpuError as ex:
        ok = ex.code in codes
        check(name, ok, "code=%s msg=%s" % (ex.code, str(ex)[:100]))
        return
    except Exception as ex:  # noqa: BLE001
        check(name, False, "unexpected %s: %s" % (type(ex).__name__, str(ex)[:100]))
        return
    check(name, False, "no error raised (expected %s)" % (codes,))


def _max_err(a, b):
    a = np.asarray(a, np.float32)
    b = np.asarray(b, np.float32)
    diff = np.abs(a - b)
    # A fully-padded MaxPool window legitimately yields -inf in BOTH the
    # reference and the lowering; |(-inf)-(-inf)| is nan, so treat matching
    # -inf as zero error.  A one-sided -inf (ref finite, lowering -inf or vice
    # versa) is a real mismatch and stays inf -> fails the tolerance check.
    both_neginf = np.isneginf(a) & np.isneginf(b)
    diff = np.where(both_neginf, 0.0, diff)
    return float(np.max(diff))


# ---------------------------------------------------------------- main
def main():
    rng = np.random.default_rng(20261226)
    tmp = tempfile.mkdtemp(prefix="xmnpu_pool1d_")
    try:
        # ---- MaxPool: kernel x stride x pads matrix -------------------------
        for (K, S, pads, tagname) in [
            (2, 1, (0, 0), "max_k2_s1_p0"),
            (3, 2, (0, 0), "max_k3_s2_p0"),
            (2, 2, (0, 0), "max_k2_s2_p0"),
            (3, 1, (0, 2), "max_k3_s1_p02"),
            (2, 2, (1, 2), "max_k2_s2_p12"),
            (3, 2, (1, 0), "max_k3_s2_p10"),
        ]:
            Lin = 6 + pads[0] + pads[1]
            x = rng.standard_normal((1, 2, Lin)).astype(np.float32)
            p, OL = _make_pool1d_model(tmp, "MaxPool", (1, 2, Lin), K, S, pads=pads, tag=tagname)
            out = _run_pool1d(p, x)
            ref = _ref_maxpool1d(x, K, S, pads[0], pads[1])
            e = _max_err(out, ref)
            check(tagname + " shape", out.shape == ref.shape, "%r vs %r" % (out.shape, ref.shape))
            check(tagname + " numeric", e <= ATOL + RTOL * float(np.max(np.abs(ref))),
                  "max_abs_err=%.6f" % e)

        # ---- MaxPool kernel=1 identity --------------------------------------
        x = rng.standard_normal((1, 3, 8)).astype(np.float32)
        p, OL = _make_pool1d_model(tmp, "MaxPool", (1, 3, 8), 1, 1, tag="max_k1")
        out = _run_pool1d(p, x)
        e = _max_err(out, x)
        check("max_k1 identity", out.shape == x.shape and e <= ATOL, "max_abs_err=%.6f" % e)

        # ---- AveragePool: kernel x stride x pads x count_include_pad --------
        for (K, S, pads, cip, tagname) in [
            (2, 2, (0, 0), 0, "avg_k2_s2_p0"),
            (3, 1, (0, 0), 0, "avg_k3_s1_p0"),
            (2, 2, (1, 0), 0, "avg_k2_s2_p10_cip0"),
            (2, 2, (1, 0), 1, "avg_k2_s2_p10_cip1"),
            (3, 2, (1, 1), 0, "avg_k3_s2_p11_cip0"),
            (2, 1, (0, 2), 1, "avg_k2_s1_p02_cip1"),
        ]:
            Lin = 6
            x = rng.standard_normal((1, 2, Lin)).astype(np.float32)
            p, OL = _make_pool1d_model(tmp, "AveragePool", (1, 2, Lin), K, S,
                                       pads=pads, cip=cip, tag=tagname)
            out = _run_pool1d(p, x)
            ref = _ref_avgpool1d(x, K, S, pads[0], pads[1], cip)
            e = _max_err(out, ref)
            check(tagname + " shape", out.shape == ref.shape, "%r vs %r" % (out.shape, ref.shape))
            check(tagname + " numeric", e <= ATOL + RTOL * float(np.max(np.abs(ref))),
                  "max_abs_err=%.6f" % e)

        # ---- auto_pad via importer (SAME_UPPER / SAME_LOWER / VALID) --------
        for (op, K, S, ap, tagname) in [
            ("MaxPool", 3, 2, "SAME_UPPER", "max_k3_s2_same_upper"),
            ("MaxPool", 2, 2, "SAME_LOWER", "max_k2_s2_same_lower"),
            ("AveragePool", 2, 2, "SAME_UPPER", "avg_k2_s2_same_upper"),
            ("MaxPool", 2, 2, "VALID", "max_k2_s2_valid"),
        ]:
            Lin = 7
            x = rng.standard_normal((1, 2, Lin)).astype(np.float32)
            p, OL = _make_pool1d_model(tmp, op, (1, 2, Lin), K, S, auto_pad=ap, tag=tagname)
            out = _run_pool1d(p, x)
            pl, pr = _auto_pad_pads(Lin, K, S, ap)
            if op == "MaxPool":
                ref = _ref_maxpool1d(x, K, S, pl, pr)
            else:
                ref = _ref_avgpool1d(x, K, S, pl, pr, cip=0)
            e = _max_err(out, ref)
            check(tagname + " numeric", e <= ATOL + RTOL * float(np.max(np.abs(ref))),
                  "max_abs_err=%.6f OL=%d" % (e, OL))

        # ---- channel padding: Cp==C and Cp>C --------------------------------
        for (C, tagname) in [(16, "max_C16_Cp16"), (5, "max_C5_Cp16")]:
            x = rng.standard_normal((1, C, 10)).astype(np.float32)
            p, OL = _make_pool1d_model(tmp, "MaxPool", (1, C, 10), 2, 2, tag=tagname)
            out = _run_pool1d(p, x)
            ref = _ref_maxpool1d(x, 2, 2)
            e = _max_err(out, ref)
            check(tagname + " numeric", e <= ATOL + RTOL * float(np.max(np.abs(ref))),
                  "max_abs_err=%.6f" % e)

        # ---- f16 graph-input dtype ------------------------------------------
        x = rng.standard_normal((1, 2, 8)).astype(np.float32)
        p, OL = _make_pool1d_model(tmp, "MaxPool", (1, 2, 8), 2, 2,
                                   in_dtype=TensorProto.FLOAT16, tag="max_f16_in")
        out = _run_pool1d(p, x)
        ref = _ref_maxpool1d(x, 2, 2)
        e = _max_err(out, ref)
        check("max_f16_in numeric", e <= ATOL + RTOL * float(np.max(np.abs(ref))),
              "max_abs_err=%.6f" % e)

        # ---- multi-band output (OL > 256 exercises gather banding) ---------
        Lin = 520
        x = rng.standard_normal((1, 2, Lin)).astype(np.float32)
        p, OL = _make_pool1d_model(tmp, "MaxPool", (1, 2, Lin), 2, 2, tag="max_multiband")
        out = _run_pool1d(p, x)
        ref = _ref_maxpool1d(x, 2, 2)
        e = _max_err(out, ref)
        check("max_multiband shape", out.shape == ref.shape and OL == 260,
              "%r OL=%d" % (out.shape, OL))
        check("max_multiband numeric", e <= ATOL + RTOL * float(np.max(np.abs(ref))),
              "max_abs_err=%.6f" % e)

        # ---- chained Conv1d -> MaxPool (ncl1d intermediate) ----------------
        C, OC, Lx, Kc, Kp, Sp = 4, 4, 12, 3, 2, 2
        x = rng.standard_normal((1, C, Lx)).astype(np.float32)
        w = rng.standard_normal((OC, C, Kc)).astype(np.float32) * 0.5
        OLc = _pool_ol(Lx, Kc, 1, 1, 1)  # conv pad=1 -> same length
        OLp = _pool_ol(OLc, Kp, Sp)
        node_conv = helper.make_node("Conv", ["x", "w"], ["y1"],
                                     kernel_shape=[Kc], strides=[1], pads=[1, 1])
        node_pool = helper.make_node("MaxPool", ["y1"], ["y2"],
                                     kernel_shape=[Kp], strides=[Sp])
        p = _save_model(os.path.join(tmp, "chain_conv_pool.onnx"),
                        [node_conv, node_pool],
                        [("x", TensorProto.FLOAT, [1, C, Lx])],
                        [("y2", TensorProto.FLOAT, [1, OC, OLp])],
                        {"w": w})
        out = _run_pool1d(p, x, out_name="y2")
        ref = _ref_maxpool1d(_ref_conv1d(x, w, None, pads=(1, 1)), Kp, Sp)
        e = _max_err(out, ref)
        check("chain_conv_pool shape", out.shape == ref.shape, "%r vs %r" % (out.shape, ref.shape))
        check("chain_conv_pool numeric", e <= 3e-2 + RTOL * float(np.max(np.abs(ref))),
              "max_abs_err=%.6f" % e)

        # ---- chained MaxPool -> MaxPool (ncl1d intermediate) ---------------
        x = rng.standard_normal((1, 2, 16)).astype(np.float32)
        node1 = helper.make_node("MaxPool", ["x"], ["y1"], kernel_shape=[2], strides=[2])
        node2 = helper.make_node("MaxPool", ["y1"], ["y2"], kernel_shape=[3], strides=[1])
        OL1 = _pool_ol(16, 2, 2)
        OL2 = _pool_ol(OL1, 3, 1)
        p = _save_model(os.path.join(tmp, "chain_pool_pool.onnx"),
                        [node1, node2],
                        [("x", TensorProto.FLOAT, [1, 2, 16])],
                        [("y2", TensorProto.FLOAT, [1, 2, OL2])],
                        {})
        out = _run_pool1d(p, x, out_name="y2")
        ref = _ref_maxpool1d(_ref_maxpool1d(x, 2, 2), 3, 1)
        e = _max_err(out, ref)
        check("chain_pool_pool numeric", e <= ATOL + RTOL * float(np.max(np.abs(ref))),
              "max_abs_err=%.6f" % e)

        # ==================================================================
        # Stage B: batch N>=1 (the Stage A N==1 gate is removed; every batch
        # must land in its own physical NHWC slice [n,1,L,Cp] — per-batch
        # random data below makes any batch mixing/misalignment fail loudly).
        # ==================================================================

        # ---- batch MaxPool: N x kernel x stride x pads ---------------------
        for (N, K, S, pads, C, tagname) in [
            (2, 2, 1, (0, 0), 2, "max_n2_k2_s1_p0"),
            (2, 2, 2, (0, 0), 2, "max_n2_k2_s2_p0"),
            (3, 3, 2, (0, 0), 5, "max_n3_k3_s2_p0"),   # C=5 -> Cp=16 padding
            (4, 2, 1, (0, 2), 2, "max_n4_k2_s1_p02"),  # asymmetric right pad
            (2, 2, 2, (1, 2), 2, "max_n2_k2_s2_p12"),  # edge-clamped windows
        ]:
            Lin = 8 + pads[0] + pads[1]
            x = rng.standard_normal((N, C, Lin)).astype(np.float32)
            p, OL = _make_pool1d_model(tmp, "MaxPool", (N, C, Lin), K, S, pads=pads,
                                       tag=tagname)
            out = _run_pool1d(p, x)
            ref = _ref_maxpool1d(x, K, S, pads[0], pads[1])
            e = _max_err(out, ref)
            check(tagname + " shape", out.shape == ref.shape, "%r vs %r" % (out.shape, ref.shape))
            check(tagname + " numeric", e <= ATOL + RTOL * float(np.max(np.abs(ref))),
                  "max_abs_err=%.6f" % e)

        # ---- batch AveragePool: pads x count_include_pad -------------------
        for (N, K, S, pads, cip, tagname) in [
            (2, 2, 2, (1, 0), 0, "avg_n2_k2_s2_p10_cip0"),  # fallback (pads)
            (3, 3, 1, (0, 0), 1, "avg_n3_k3_s1_p0_cip1"),   # kc-asm full window
            (2, 2, 2, (1, 1), 1, "avg_n2_k2_s2_p11_cip1"),  # fallback (pads)
        ]:
            Lin = 6
            x = rng.standard_normal((N, 2, Lin)).astype(np.float32)
            p, OL = _make_pool1d_model(tmp, "AveragePool", (N, 2, Lin), K, S,
                                       pads=pads, cip=cip, tag=tagname)
            out = _run_pool1d(p, x)
            ref = _ref_avgpool1d(x, K, S, pads[0], pads[1], cip)
            e = _max_err(out, ref)
            check(tagname + " shape", out.shape == ref.shape, "%r vs %r" % (out.shape, ref.shape))
            check(tagname + " numeric", e <= ATOL + RTOL * float(np.max(np.abs(ref))),
                  "max_abs_err=%.6f" % e)

        # ---- batch auto_pad (importer-normalized) --------------------------
        Lin = 7
        x = rng.standard_normal((2, 2, Lin)).astype(np.float32)
        p, OL = _make_pool1d_model(tmp, "MaxPool", (2, 2, Lin), 3, 2,
                                   auto_pad="SAME_UPPER", tag="max_n2_same_upper")
        out = _run_pool1d(p, x)
        pl, pr = _auto_pad_pads(Lin, 3, 2, "SAME_UPPER")
        ref = _ref_maxpool1d(x, 3, 2, pl, pr)
        e = _max_err(out, ref)
        check("max_n2_same_upper numeric", e <= ATOL + RTOL * float(np.max(np.abs(ref))),
              "max_abs_err=%.6f OL=%d" % (e, OL))

        # ---- batch f16 graph-input dtype -----------------------------------
        x = rng.standard_normal((2, 2, 8)).astype(np.float32)
        p, OL = _make_pool1d_model(tmp, "MaxPool", (2, 2, 8), 2, 2,
                                   in_dtype=TensorProto.FLOAT16, tag="max_n2_f16_in")
        out = _run_pool1d(p, x)
        ref = _ref_maxpool1d(x, 2, 2)
        e = _max_err(out, ref)
        check("max_n2_f16_in numeric", e <= ATOL + RTOL * float(np.max(np.abs(ref))),
              "max_abs_err=%.6f" % e)

        # ---- batch multi-band (OL=260 > gather band -> banded fallback) ----
        Lin = 520
        x = rng.standard_normal((2, 2, Lin)).astype(np.float32)
        p, OL = _make_pool1d_model(tmp, "MaxPool", (2, 2, Lin), 2, 2, tag="max_n2_multiband")
        out = _run_pool1d(p, x)
        ref = _ref_maxpool1d(x, 2, 2)
        e = _max_err(out, ref)
        check("max_n2_multiband shape", out.shape == ref.shape and OL == 260,
              "%r OL=%d" % (out.shape, OL))
        check("max_n2_multiband numeric", e <= ATOL + RTOL * float(np.max(np.abs(ref))),
              "max_abs_err=%.6f" % e)

        # ---- chained Conv1d -> MaxPool, N=2 / N=3 (ncl1d intermediates) ----
        C, OC, Lx, Kc, Kp, Sp = 4, 4, 12, 3, 2, 2
        for N in (2, 3):
            x = rng.standard_normal((N, C, Lx)).astype(np.float32)
            w = rng.standard_normal((OC, C, Kc)).astype(np.float32) * 0.5
            OLc = _pool_ol(Lx, Kc, 1, 1, 1)  # conv pad=1 -> same length
            OLp = _pool_ol(OLc, Kp, Sp)
            node_conv = helper.make_node("Conv", ["x", "w"], ["y1"],
                                         kernel_shape=[Kc], strides=[1], pads=[1, 1])
            node_pool = helper.make_node("MaxPool", ["y1"], ["y2"],
                                         kernel_shape=[Kp], strides=[Sp])
            p = _save_model(os.path.join(tmp, "chain_conv_pool_n%d.onnx" % N),
                            [node_conv, node_pool],
                            [("x", TensorProto.FLOAT, [N, C, Lx])],
                            [("y2", TensorProto.FLOAT, [N, OC, OLp])],
                            {"w": w})
            out = _run_pool1d(p, x, out_name="y2")
            ref = _ref_maxpool1d(_ref_conv1d(x, w, None, pads=(1, 1)), Kp, Sp)
            e = _max_err(out, ref)
            check("chain_conv_pool_n%d shape" % N, out.shape == ref.shape,
                  "%r vs %r" % (out.shape, ref.shape))
            check("chain_conv_pool_n%d numeric" % N,
                  e <= 3e-2 + RTOL * float(np.max(np.abs(ref))),
                  "max_abs_err=%.6f" % e)

        # ---- chained MaxPool -> MaxPool, N=2 (ncl1d intermediate) ----------
        x = rng.standard_normal((2, 2, 16)).astype(np.float32)
        node1 = helper.make_node("MaxPool", ["x"], ["y1"], kernel_shape=[2], strides=[2])
        node2 = helper.make_node("MaxPool", ["y1"], ["y2"], kernel_shape=[3], strides=[1])
        OL1 = _pool_ol(16, 2, 2)
        OL2 = _pool_ol(OL1, 3, 1)
        p = _save_model(os.path.join(tmp, "chain_pool_pool_n2.onnx"),
                        [node1, node2],
                        [("x", TensorProto.FLOAT, [2, 2, 16])],
                        [("y2", TensorProto.FLOAT, [2, 2, OL2])],
                        {})
        out = _run_pool1d(p, x, out_name="y2")
        ref = _ref_maxpool1d(_ref_maxpool1d(x, 2, 2), 3, 1)
        e = _max_err(out, ref)
        check("chain_pool_pool_n2 numeric", e <= ATOL + RTOL * float(np.max(np.abs(ref))),
              "max_abs_err=%.6f" % e)

        # ---- negatives: fail-closed structured errors ----------------------

        # rank-5 3D pool (graph input rank gate)
        def _rank5():
            node = helper.make_node("MaxPool", ["x"], ["y"],
                                    kernel_shape=[2, 2, 2], strides=[2, 2, 2])
            pth = _save_model(os.path.join(tmp, "neg_r5.onnx"), [node],
                              [("x", TensorProto.FLOAT, [1, 1, 2, 4, 4])],
                              [("y", TensorProto.FLOAT, [1, 1, 1, 2, 2])], {})
            g = import_onnx(pth, fold_constants=True, verify=True)
            L.lower_graph(g, precision="f16")
        expect_err("neg rank-5", _rank5, ("E_LOWERING", "E_SHAPE_INFER"))

        # dilation=2 now SUPPORTED (task Q5): MaxPool dilations=[2] lowers via the
        # gather+tile fallback (taps at o*S + k*dil).  Was a fail-closed negative;
        # updated to a positive numeric case against the dilation-aware reference.
        x = rng.standard_normal((1, 2, 6)).astype(np.float32)
        OLd = _pool_ol(6, 2, 2, dil=2)  # eff_k=3 -> OL=2
        p, _ = _make_pool1d_model(tmp, "MaxPool", (1, 2, 6), 2, 2, dil=2,
                                  out_shape=[1, 2, OLd], tag="pos_dil2")
        out = _run_pool1d(p, x)
        ref = _ref_maxpool1d(x, 2, 2, dil=2)
        e = _max_err(out, ref)
        check("pos dilation=2 numeric", e <= ATOL + RTOL * float(np.max(np.abs(ref))),
              "max_abs_err=%.6f" % e)

        # ceil_mode=1 now SUPPORTED (task Q5): MaxPool ceil_mode=1 lowers via the
        # gather+tile fallback (out-of-range taps read -inf pad).  Was a fail-closed
        # negative; updated to a positive numeric case against the ceil-aware reference.
        p, OLc = _make_pool1d_model(tmp, "MaxPool", (1, 2, 6), 2, 2, ceil=1, tag="pos_ceil")
        out = _run_pool1d(p, x)
        ref = _ref_maxpool1d(x, 2, 2, ceil=1)
        e = _max_err(out, ref)
        check("pos ceil_mode=1 numeric", e <= ATOL + RTOL * float(np.max(np.abs(ref))),
              "max_abs_err=%.6f" % e)

        # f64 dtype (graph input gate)
        def _f64():
            node = helper.make_node("MaxPool", ["x"], ["y"],
                                    kernel_shape=[2], strides=[2])
            pth = _save_model(os.path.join(tmp, "neg_f64.onnx"), [node],
                              [("x", TensorProto.DOUBLE, [1, 2, 6])],
                              [("y", TensorProto.DOUBLE, [1, 2, 3])], {})
            g = import_onnx(pth, fold_constants=True, verify=True)
            L.lower_graph(g, precision="f16")
        expect_err("neg f64 dtype", _f64, ("E_LOWERING",))

        # i8 MaxPool dtype (pool dtype gate)
        def _i8():
            node = helper.make_node("MaxPool", ["x"], ["y"],
                                    kernel_shape=[2], strides=[2])
            pth = _save_model(os.path.join(tmp, "neg_i8.onnx"), [node],
                              [("x", TensorProto.INT8, [1, 2, 6])],
                              [("y", TensorProto.INT8, [1, 2, 3])], {})
            g = import_onnx(pth, fold_constants=True, verify=True)
            L.lower_graph(g, precision="f16")
        expect_err("neg i8 dtype", _i8, ("E_LOWERING",))

        # wrong declared output shape (import shape inference)
        def _badshape():
            node = helper.make_node("MaxPool", ["x"], ["y"],
                                    kernel_shape=[2], strides=[2])
            pth = _save_model(os.path.join(tmp, "neg_badshape.onnx"), [node],
                              [("x", TensorProto.FLOAT, [1, 2, 6])],
                              [("y", TensorProto.FLOAT, [1, 2, 4])], {})  # actual OL=3
            g = import_onnx(pth, fold_constants=True, verify=True)
            L.lower_graph(g, precision="f16")
        expect_err("neg wrong output shape", _badshape, ("E_SHAPE_INFER",))

        # empty window: L + pads < kernel (import shape inference)
        def _emptywin():
            node = helper.make_node("MaxPool", ["x"], ["y"],
                                    kernel_shape=[3], strides=[1], pads=[0, 0])
            pth = _save_model(os.path.join(tmp, "neg_emptywin.onnx"), [node],
                              [("x", TensorProto.FLOAT, [1, 2, 2])],
                              [("y", TensorProto.FLOAT, [1, 2, 1])], {})
            g = import_onnx(pth, fold_constants=True, verify=True)
            L.lower_graph(g, precision="f16")
        expect_err("neg empty window", _emptywin, ("E_SHAPE_INFER",))

        # AveragePool cip=0 with a fully-padded window (zero valid elements)
        def _avgzerowin():
            # L=2, K=2, S=1, pads=(2,0): window o=0 covers [-2,-1] -> zero valid
            node = helper.make_node("AveragePool", ["x"], ["y"],
                                    kernel_shape=[2], strides=[1], pads=[2, 0],
                                    count_include_pad=0)
            pth = _save_model(os.path.join(tmp, "neg_avgzero.onnx"), [node],
                              [("x", TensorProto.FLOAT, [1, 2, 2])],
                              [("y", TensorProto.FLOAT, [1, 2, 3])], {})
            g = import_onnx(pth, fold_constants=True, verify=True)
            L.lower_graph(g, precision="f16")
        expect_err("neg avg zero-valid window", _avgzerowin, ("E_LOWERING",))

    finally:
        import shutil
        shutil.rmtree(tmp, ignore_errors=True)

    print("\n%d/%d passed" % (PASS, PASS + FAIL))
    if FAILURES:
        print("failures: %s" % ", ".join(FAILURES))
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())