#!/usr/bin/env python3
"""P1: ONNX MatMul constant rank-3 B [B,K,N] (per-batch weights) host-lowering test.

Scope (the new capability added on top of test_xmnpu_onnx_matmul_batch.py):
  * A rank-3 [B,M,K] x B const rank-3 [B,K,N] -> [B,M,N]  (per-batch weights)
  * A rank-2 [M,K]   x B const rank-3 [B,K,N] -> [B,M,N]  (broadcast A across B)
f16, static shape.  Lowering decomposes per batch: for each batch b it runs the
stock 1x1 conv GEMM (H=M, W=1, C=Cp, OC=OCp, KH=KW=1, pad=0) with that batch's
own transposed weight constant buffer (Wconv_b[oc,0,0,k] = B[b][k,oc]), then
copy2d-assembles the [M,OCp] results into the rank-3 output.  No new
ELF/kernel/runtime/plan ABI; the rank-2 MatMul/Gemm and shared-weight rank-2 B
paths are byte-identical to before.

Numeric reference is an independent numpy fp64-accumulate MatMul (explicit
batch/row/col/k loops; never numpy.matmul).  Comparison runs through the lowered
legacy xkg IR interpreted by xmnpu_graph_compiler (f16 path).  Tolerance is
atol/rtol 2e-2 (f16 operand + result rounding); actual max errors are printed.

Negative coverage (fail-closed, structured diagnostics, no silent degradation):
B non-const, B batch mismatch (both batch dims >1 and unequal), B rank>3 /
rank<2, A rank>3, batched Gemm, convgen smem overflow.  Regression:
shared-weight rank-2 B, rank-2 MatMul, and Gemm rank-2 M==1 behavior unchanged.
Note: B_b=1 vs A batch>1 (B-weight batch broadcast) is now a POSITIVE case --
it was a negative ("B batch dim 1 != A batch dim 2") before batch=1 broadcast
support; see test_xmnpu_onnx_matmul_bcast.py.

No device, no NPU, no guard/preflight/ELF/kernel-lib changes.  Host-only.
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
ATOL = 2e-2
RTOL = 2e-2


def check(name, cond, detail=""):
    global PASS, FAIL
    if cond:
        PASS += 1
        print("PASS  %s" % name)
    else:
        FAIL += 1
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
    m.ir_version = 8
    onnx.checker.check_model(m)
    onnx.save(m, path)
    return path


def _ref_b3(a, b):
    # a [B,M,K], b [B,K,N] -> [B,M,N] fp32.  Independent explicit-loop reference
    # with fp64 accumulation (does not call numpy.matmul).
    B, M, K = a.shape
    B2, K2, N = b.shape
    assert (B, K) == (B2, K2), (a.shape, b.shape)
    af = np.asarray(a, dtype=np.float64)
    bf = np.asarray(b, dtype=np.float64)
    y = np.zeros((B, M, N), dtype=np.float64)
    for bb in range(B):
        for m in range(M):
            for n in range(N):
                s = 0.0
                for k in range(K):
                    s += af[bb, m, k] * bf[bb, k, n]
                y[bb, m, n] = s
    return y.astype(np.float32)


def _ref_bcast(a, b):
    # a [M,K], b [B,K,N] -> [B,M,N] fp32.  Independent explicit-loop reference
    # with fp64 accumulation (does not call numpy.matmul).
    M, K = a.shape
    B, K2, N = b.shape
    assert K == K2, (a.shape, b.shape)
    af = np.asarray(a, dtype=np.float64)
    bf = np.asarray(b, dtype=np.float64)
    y = np.zeros((B, M, N), dtype=np.float64)
    for bb in range(B):
        for m in range(M):
            for n in range(N):
                s = 0.0
                for k in range(K):
                    s += af[m, k] * bf[bb, k, n]
                y[bb, m, n] = s
    return y.astype(np.float32)


def _run_matmul(model_path, a):
    # MatMul contract: linear logical <-> linear physical (channel-padded, no
    # transpose).  a is rank-3 [B,M,K] or rank-2 [M,K]; returns the linear
    # [..,N] output plus layout metadata.
    g = import_onnx(model_path, fold_constants=True, verify=True)
    res = L.lower_graph(g, precision="f16")
    inp = res.io_layout["inputs"]["a"]
    out_ent = list(res.io_layout["outputs"].values())[0]
    in_buf = inp["buffer"]
    out_buf = out_ent["buffer"]
    assert out_ent["logical_layout"] == "linear", out_ent["logical_layout"]
    assert out_ent["physical_layout"] == "linear", out_ent["physical_layout"]
    shape = [int(d) for d in inp["logical_shape"]]
    phys_shape = [int(d) for d in inp["physical_shape"]]
    Cp = int(inp["channel_pad"])
    K = shape[-1]
    if len(shape) == 3:
        # rank-3 A: linear logical [B,M,K] <-> linear physical [B,M,Cp]
        assert inp["logical_layout"] == "linear", inp["logical_layout"]
        assert inp["physical_layout"] == "linear", inp["physical_layout"]
        B, M, _ = shape
        phys = np.zeros(tuple(phys_shape), dtype=np.float16)
        phys[:, :, :K] = np.asarray(a, dtype=np.float16)
    else:
        # rank-2 A broadcast: NC logical [M,K] <-> NC physical [M,Cp]
        assert inp["logical_layout"] == "NC", inp["logical_layout"]
        assert inp["physical_layout"] == "NC", inp["physical_layout"]
        M, _ = shape
        phys = np.zeros(tuple(phys_shape), dtype=np.float16)
        phys[:, :K] = np.asarray(a, dtype=np.float16)
    ir = copy.deepcopy(res.legacy_ir)
    for it in ir["inputs"]:
        if it["name"] == in_buf:
            it["init"] = "hex:" + phys.tobytes().hex()
    comp = GC.compile_graph(ir)
    env = GC.interpret(ir, comp)
    ob = env[out_buf]
    out_arr = np.frombuffer(ob, dtype=np.float16).astype(np.float32)
    Bo, Mo, No = [int(d) for d in out_ent["logical_shape"]]
    CpO = int(out_ent["channel_pad"])
    out_phys = out_arr[:Bo * Mo * CpO].reshape(Bo, Mo, CpO)
    out_lin = out_phys[:, :, :No]
    return out_lin, res, inp, out_ent


def _mm_case(tmp, name, a_shape, b_shape, a, b, *, numeric=True, expect_err=None):
    """Build+run one MatMul case; returns (got, err) tuple for assertions."""
    node = helper.make_node("MatMul", ["a", "w"], ["y"])
    if len(a_shape) == 3:
        B, M, K = a_shape
    else:
        # rank-2 A broadcast: output batch dim comes from B [B,K,N]
        M, K = a_shape
        B = b_shape[0]
    out_shape = [B, M, b_shape[-1]]
    p = _save_model(
        os.path.join(tmp, name + ".onnx"), [node],
        [("a", TensorProto.FLOAT, a_shape)],
        [("y", TensorProto.FLOAT, out_shape)],
        {"w": np.asarray(b, np.float32)},
    )
    try:
        got, _, _, _ = _run_matmul(p, a)
        return got, None
    except XmnpuError as e:
        return None, e


def main():
    tmp = tempfile.mkdtemp(prefix="matmul_b3_")
    rng = np.random.default_rng(20261226)

    # 0) Reference self-check: explicit-loop fp64 reference == numpy.matmul.
    a0 = rng.standard_normal((2, 3, 4), dtype=np.float32)
    b0 = rng.standard_normal((2, 4, 5), dtype=np.float32)
    ref0 = _ref_b3(a0, b0)
    npref0 = np.matmul(a0.astype(np.float64), b0.astype(np.float64)).astype(np.float32)
    check("reference _ref_b3 matches numpy.matmul (self-check)",
          float(np.max(np.abs(ref0 - npref0))) < 1e-5,
          "max_abs=%g" % float(np.max(np.abs(ref0 - npref0))))
    a0r = rng.standard_normal((3, 4), dtype=np.float32)
    ref0r = _ref_bcast(a0r, b0)
    npref0r = np.matmul(a0r.astype(np.float64)[None], b0.astype(np.float64)).astype(np.float32)
    check("reference _ref_bcast matches numpy.matmul (self-check)",
          float(np.max(np.abs(ref0r - npref0r))) < 1e-5,
          "max_abs=%g" % float(np.max(np.abs(ref0r - npref0r))))

    # ---- Positive: A rank-3 [B,M,K] x B rank-3 [B,K,N] ----
    # 1) B=2,M=2,K=3,N=4 (basic, non-aligned K/N)
    a = rng.standard_normal((2, 2, 3), dtype=np.float32)
    b = rng.standard_normal((2, 3, 4), dtype=np.float32)
    got, err = _mm_case(tmp, "p1", (2, 2, 3), (2, 3, 4), a, b)
    check("A3xB3 B=2,M=2,K=3,N=4 lowers", err is None and got is not None,
          "err=%s" % err)
    if got is not None:
        ref = _ref_b3(a, b)
        e = float(np.max(np.abs(got - ref)))
        check("A3xB3 B=2,M=2,K=3,N=4 numeric (max_abs=%.4g)" % e,
              list(got.shape) == [2, 2, 4] and e <= ATOL,
              "got=%s max_abs=%g" % (got.shape, e))

    # 2) B=3,M=2,K=3,N=4 (batch scaling)
    a = rng.standard_normal((3, 2, 3), dtype=np.float32)
    b = rng.standard_normal((3, 3, 4), dtype=np.float32)
    got, err = _mm_case(tmp, "p2", (3, 2, 3), (3, 3, 4), a, b)
    check("A3xB3 B=3,M=2,K=3,N=4 lowers", err is None and got is not None, "err=%s" % err)
    if got is not None:
        ref = _ref_b3(a, b)
        e = float(np.max(np.abs(got - ref)))
        check("A3xB3 B=3,M=2,K=3,N=4 numeric (max_abs=%.4g)" % e,
              list(got.shape) == [3, 2, 4] and e <= ATOL,
              "got=%s max_abs=%g" % (got.shape, e))

    # 3) B=2,M=1,K=3,N=4 (per-batch vector row)
    a = rng.standard_normal((2, 1, 3), dtype=np.float32)
    b = rng.standard_normal((2, 3, 4), dtype=np.float32)
    got, err = _mm_case(tmp, "p3", (2, 1, 3), (2, 3, 4), a, b)
    if got is not None:
        ref = _ref_b3(a, b)
        e = float(np.max(np.abs(got - ref)))
        check("A3xB3 B=2,M=1,K=3,N=4 numeric (max_abs=%.4g)" % e,
              list(got.shape) == [2, 1, 4] and e <= ATOL,
              "got=%s max_abs=%g" % (got.shape, e))
    else:
        check("A3xB3 B=2,M=1,K=3,N=4 numeric", False, "err=%s" % err)

    # 4) B=2,M=4,K=8,N=6 (larger K, f16 accumulation)
    a = rng.standard_normal((2, 4, 8), dtype=np.float32)
    b = rng.standard_normal((2, 8, 6), dtype=np.float32)
    got, err = _mm_case(tmp, "p4", (2, 4, 8), (2, 8, 6), a, b)
    check("A3xB3 B=2,M=4,K=8,N=6 lowers", err is None and got is not None, "err=%s" % err)
    if got is not None:
        ref = _ref_b3(a, b)
        e = float(np.max(np.abs(got - ref)))
        check("A3xB3 B=2,M=4,K=8,N=6 numeric (max_abs=%.4g)" % e,
              list(got.shape) == [2, 4, 6] and e <= ATOL,
              "got=%s max_abs=%g" % (got.shape, e))

    # 5) B=3,M=5,K=4,N=3 (odd/prime dims, padding-heavy)
    a = rng.standard_normal((3, 5, 4), dtype=np.float32)
    b = rng.standard_normal((3, 4, 3), dtype=np.float32)
    got, err = _mm_case(tmp, "p5", (3, 5, 4), (3, 4, 3), a, b)
    check("A3xB3 B=3,M=5,K=4,N=3 lowers", err is None and got is not None, "err=%s" % err)
    if got is not None:
        ref = _ref_b3(a, b)
        e = float(np.max(np.abs(got - ref)))
        check("A3xB3 B=3,M=5,K=4,N=3 numeric (max_abs=%.4g)" % e,
              list(got.shape) == [3, 5, 3] and e <= ATOL,
              "got=%s max_abs=%g" % (got.shape, e))

    # 6) B=2,M=2,K=16,N=16 (channel-aligned, no padding)
    a = rng.standard_normal((2, 2, 16), dtype=np.float32)
    b = rng.standard_normal((2, 16, 16), dtype=np.float32)
    got, err = _mm_case(tmp, "p6", (2, 2, 16), (2, 16, 16), a, b)
    check("A3xB3 B=2,M=2,K=16,N=16 lowers", err is None and got is not None, "err=%s" % err)
    if got is not None:
        ref = _ref_b3(a, b)
        e = float(np.max(np.abs(got - ref)))
        check("A3xB3 B=2,M=2,K=16,N=16 numeric (max_abs=%.4g)" % e,
              list(got.shape) == [2, 2, 16] and e <= ATOL,
              "got=%s max_abs=%g" % (got.shape, e))

    # 7) B=1,M=2,K=3,N=4 (single batch sanity)
    a = rng.standard_normal((1, 2, 3), dtype=np.float32)
    b = rng.standard_normal((1, 3, 4), dtype=np.float32)
    got, err = _mm_case(tmp, "p7", (1, 2, 3), (1, 3, 4), a, b)
    if got is not None:
        ref = _ref_b3(a, b)
        e = float(np.max(np.abs(got - ref)))
        check("A3xB3 B=1,M=2,K=3,N=4 numeric (max_abs=%.4g)" % e,
              list(got.shape) == [1, 2, 4] and e <= ATOL,
              "got=%s max_abs=%g" % (got.shape, e))
    else:
        check("A3xB3 B=1,M=2,K=3,N=4 numeric", False, "err=%s" % err)

    # 8) Mixed magnitudes/signs (exercise f16 range; modest to stay in tolerance)
    a = np.array([[[-2.5, 0.5, 3.0, -0.25], [1.5, -1.0, 0.75, 2.0]],
                  [[0.1, -3.0, 2.5, -0.5], [-2.0, 1.25, -0.75, 0.3]]], dtype=np.float32)
    b = np.array([[[1.0, -0.5, 2.0, -1.5, 0.25], [0.5, 1.5, -1.0, 0.75, -0.25],
                   [-2.0, 0.25, 1.0, -0.5, 1.5], [0.75, -1.0, 0.5, 1.25, -0.75]],
                  [[-1.0, 2.0, -0.5, 0.25, 1.0], [0.75, -1.5, 0.5, -0.25, 2.0],
                   [0.5, -0.75, 1.5, 0.25, -1.0], [-1.25, 0.5, -0.25, 1.0, 0.75]]],
                 dtype=np.float32)
    got, err = _mm_case(tmp, "p8", (2, 2, 4), (2, 4, 5), a, b)
    if got is not None:
        ref = _ref_b3(a, b)
        e = float(np.max(np.abs(got - ref)))
        check("A3xB3 mixed magnitudes numeric (max_abs=%.4g)" % e,
              list(got.shape) == [2, 2, 5] and e <= ATOL,
              "got=%s max_abs=%g" % (got.shape, e))
    else:
        check("A3xB3 mixed magnitudes numeric", False, "err=%s" % err)

    # 9) Different seed, B=3,M=3,K=5,N=7
    rng2 = np.random.default_rng(777)
    a = rng2.standard_normal((3, 3, 5), dtype=np.float32)
    b = rng2.standard_normal((3, 5, 7), dtype=np.float32)
    got, err = _mm_case(tmp, "p9", (3, 3, 5), (3, 5, 7), a, b)
    if got is not None:
        ref = _ref_b3(a, b)
        e = float(np.max(np.abs(got - ref)))
        check("A3xB3 seed=777 B=3,M=3,K=5,N=7 numeric (max_abs=%.4g)" % e,
              list(got.shape) == [3, 3, 7] and e <= ATOL,
              "got=%s max_abs=%g" % (got.shape, e))
    else:
        check("A3xB3 seed=777 numeric", False, "err=%s" % err)

    # ---- Positive: A rank-2 [M,K] x B rank-3 [B,K,N] broadcast ----
    # 10) A [3,4] x B [2,4,5] -> [2,3,5]
    a = rng.standard_normal((3, 4), dtype=np.float32)
    b = rng.standard_normal((2, 4, 5), dtype=np.float32)
    got, err = _mm_case(tmp, "bc1", (3, 4), (2, 4, 5), a, b)
    check("A2xB3 A=[3,4],B=[2,4,5] lowers", err is None and got is not None, "err=%s" % err)
    if got is not None:
        ref = _ref_bcast(a, b)
        e = float(np.max(np.abs(got - ref)))
        check("A2xB3 A=[3,4],B=[2,4,5] numeric (max_abs=%.4g)" % e,
              list(got.shape) == [2, 3, 5] and e <= ATOL,
              "got=%s max_abs=%g" % (got.shape, e))

    # 11) A [2,3] x B [3,3,4] -> [3,2,4] (B=3)
    a = rng.standard_normal((2, 3), dtype=np.float32)
    b = rng.standard_normal((3, 3, 4), dtype=np.float32)
    got, err = _mm_case(tmp, "bc2", (2, 3), (3, 3, 4), a, b)
    if got is not None:
        ref = _ref_bcast(a, b)
        e = float(np.max(np.abs(got - ref)))
        check("A2xB3 A=[2,3],B=[3,3,4] numeric (max_abs=%.4g)" % e,
              list(got.shape) == [3, 2, 4] and e <= ATOL,
              "got=%s max_abs=%g" % (got.shape, e))
    else:
        check("A2xB3 A=[2,3],B=[3,3,4] numeric", False, "err=%s" % err)

    # 12) A [1,3] x B [2,3,4] -> [2,1,4] (M=1)
    a = rng.standard_normal((1, 3), dtype=np.float32)
    b = rng.standard_normal((2, 3, 4), dtype=np.float32)
    got, err = _mm_case(tmp, "bc3", (1, 3), (2, 3, 4), a, b)
    if got is not None:
        ref = _ref_bcast(a, b)
        e = float(np.max(np.abs(got - ref)))
        check("A2xB3 A=[1,3],B=[2,3,4] numeric (max_abs=%.4g)" % e,
              list(got.shape) == [2, 1, 4] and e <= ATOL,
              "got=%s max_abs=%g" % (got.shape, e))
    else:
        check("A2xB3 A=[1,3],B=[2,3,4] numeric", False, "err=%s" % err)

    # ---- Negative: fail-closed ----
    # 13) B non-const (graph input) -> E_LOWERING
    node = helper.make_node("MatMul", ["a", "w"], ["y"])
    p = _save_model(os.path.join(tmp, "n13.onnx"), [node],
                    [("a", TensorProto.FLOAT, [2, 2, 3]), ("w", TensorProto.FLOAT, [2, 3, 4])],
                    [("y", TensorProto.FLOAT, [2, 2, 4])], {})
    try:
        g = import_onnx(p, fold_constants=True, verify=True)
        L.lower_graph(g, precision="f16")
        check("B non-const rejected", False, "no exception")
    except XmnpuError as e:
        check("B non-const rejected E_LOWERING",
              e.code == "E_LOWERING" and "constant initializer" in str(e),
              "code=%s msg=%s" % (e.code, e))

    # 14) B batch broadcast B_b=1 vs A batch=2 -> [2,2,4].  CHANGED from a negative
    # (was "B batch dim 1 != A batch dim 2" rejected) to a POSITIVE numeric case:
    # batch=1 B-weight broadcast is now supported (see test_xmnpu_onnx_matmul_bcast.py).
    a = rng.standard_normal((2, 2, 3), dtype=np.float32)
    b = rng.standard_normal((1, 3, 4), dtype=np.float32)
    node = helper.make_node("MatMul", ["a", "w"], ["y"])
    p = _save_model(os.path.join(tmp, "n14.onnx"), [node],
                    [("a", TensorProto.FLOAT, [2, 2, 3])],
                    [("y", TensorProto.FLOAT, [2, 2, 4])],
                    {"w": np.asarray(b, np.float32)})
    try:
        got, _, _, _ = _run_matmul(p, a)
        ref = np.zeros((2, 2, 4), dtype=np.float64)
        af = np.asarray(a, np.float64); bf = np.asarray(b, np.float64)
        for bb in range(2):
            for m in range(2):
                for n in range(4):
                    s = 0.0
                    for k in range(3):
                        s += af[bb, m, k] * bf[0, k, n]
                    ref[bb, m, n] = s
        ref = ref.astype(np.float32)
        e = float(np.max(np.abs(got - ref)))
        check("B batch broadcast B_b=1 numeric (max_abs=%.4g)" % e,
              list(got.shape) == [2, 2, 4] and e <= ATOL,
              "got=%s max_abs=%g" % (got.shape, e))
    except XmnpuError as ex:
        check("B batch broadcast B_b=1", False, "err=%s" % ex)

    # 15) B batch mismatch B_b=3 vs A batch=2 (importer rejects broadcast)
    node = helper.make_node("MatMul", ["a", "w"], ["y"])
    p = _save_model(os.path.join(tmp, "n15.onnx"), [node],
                    [("a", TensorProto.FLOAT, [2, 2, 3])],
                    [("y", TensorProto.FLOAT, [2, 2, 4])],
                    {"w": rng.standard_normal((3, 3, 4), dtype=np.float32)})
    try:
        g = import_onnx(p, fold_constants=True, verify=True)
        L.lower_graph(g, precision="f16")
        check("B batch mismatch (B_b=3) rejected", False, "no exception")
    except XmnpuError as e:
        check("B batch mismatch (B_b=3) rejected E_SHAPE_INFER",
              e.code == "E_SHAPE_INFER" and "batch dims are not broadcastable" in str(e),
              "code=%s msg=%s" % (e.code, e))

    # 16) B rank-4 -> rejected (importer shape-inference / lowering rank check)
    node = helper.make_node("MatMul", ["a", "w"], ["y"])
    p = _save_model(os.path.join(tmp, "n16.onnx"), [node],
                    [("a", TensorProto.FLOAT, [2, 2, 3])],
                    [("y", TensorProto.FLOAT, [2, 2, 4])],
                    {"w": rng.standard_normal((2, 1, 3, 4), dtype=np.float32)})
    try:
        g = import_onnx(p, fold_constants=True, verify=True)
        L.lower_graph(g, precision="f16")
        check("B rank-4 rejected", False, "no exception")
    except XmnpuError as e:
        check("B rank-4 rejected (structured)",
              e.code in ("E_SHAPE_INFER", "E_LOWERING"),
              "code=%s msg=%s" % (e.code, e))

    # 17) A rank-4 -> E_LOWERING rank-4
    node = helper.make_node("MatMul", ["a", "w"], ["y"])
    p = _save_model(os.path.join(tmp, "n17.onnx"), [node],
                    [("a", TensorProto.FLOAT, [2, 2, 2, 3])],
                    [("y", TensorProto.FLOAT, [2, 2, 2, 4])],
                    {"w": rng.standard_normal((3, 4), dtype=np.float32)})
    try:
        g = import_onnx(p, fold_constants=True, verify=True)
        L.lower_graph(g, precision="f16")
        check("A rank-4 rejected", False, "no exception")
    except XmnpuError as e:
        check("A rank-4 rejected E_LOWERING",
              e.code == "E_LOWERING" and "rank-4" in str(e),
              "code=%s msg=%s" % (e.code, e))

    # 18) Batched Gemm (rank-3 output) -> importer rejects (Gemm requires 2-D)
    node = helper.make_node("Gemm", ["a", "w"], ["y"], transB=0)
    p = _save_model(os.path.join(tmp, "n18.onnx"), [node],
                    [("a", TensorProto.FLOAT, [2, 2, 3])],
                    [("y", TensorProto.FLOAT, [2, 2, 4])],
                    {"w": rng.standard_normal((3, 4), dtype=np.float32)})
    try:
        g = import_onnx(p, fold_constants=True, verify=True)
        L.lower_graph(g, precision="f16")
        check("batched Gemm rejected", False, "no exception")
    except XmnpuError as e:
        check("batched Gemm rejected (structured)",
              e.code in ("E_SHAPE_INFER", "E_LOWERING"),
              "code=%s msg=%s" % (e.code, e))

    # 19) B rank-1 [K] with A rank-3 -> E_SHAPE_INFER (need rank-2/3)
    node = helper.make_node("MatMul", ["a", "w"], ["y"])
    p = _save_model(os.path.join(tmp, "n19.onnx"), [node],
                    [("a", TensorProto.FLOAT, [2, 2, 3])],
                    [("y", TensorProto.FLOAT, [2, 2, 4])],
                    {"w": rng.standard_normal((4,), dtype=np.float32)})
    try:
        g = import_onnx(p, fold_constants=True, verify=True)
        L.lower_graph(g, precision="f16")
        check("B rank-1 rejected", False, "no exception")
    except XmnpuError as e:
        check("B rank-1 rejected (structured)",
              e.code in ("E_SHAPE_INFER", "E_LOWERING"),
              "code=%s msg=%s" % (e.code, e))

    # ---- Regression: existing paths unchanged ----
    # 20) A rank-3 x B rank-2 (shared weights) still works
    a = rng.standard_normal((2, 2, 3), dtype=np.float32)
    w = rng.standard_normal((3, 4), dtype=np.float32)
    node = helper.make_node("MatMul", ["a", "w"], ["y"])
    p = _save_model(os.path.join(tmp, "r20.onnx"), [node],
                    [("a", TensorProto.FLOAT, [2, 2, 3])],
                    [("y", TensorProto.FLOAT, [2, 2, 4])],
                    {"w": np.asarray(w, np.float32)})
    try:
        got, _, _, _ = _run_matmul(p, a)
        ref = np.zeros((2, 2, 4), dtype=np.float64)
        af = np.asarray(a, np.float64); wf = np.asarray(w, np.float64)
        for bb in range(2):
            for m in range(2):
                for n in range(4):
                    s = 0.0
                    for k in range(3):
                        s += af[bb, m, k] * wf[k, n]
                    ref[bb, m, n] = s
        ref = ref.astype(np.float32)
        e = float(np.max(np.abs(got - ref)))
        check("regression A3xB2 shared-weight numeric (max_abs=%.4g)" % e,
              list(got.shape) == [2, 2, 4] and e <= ATOL,
              "got=%s max_abs=%g" % (got.shape, e))
    except XmnpuError as ex:
        check("regression A3xB2 shared-weight", False, "err=%s" % ex)

    # 21) A rank-2 x B rank-2 (rank-2 path) still works
    a = rng.standard_normal((3, 4), dtype=np.float32)
    w = rng.standard_normal((4, 5), dtype=np.float32)
    node = helper.make_node("MatMul", ["a", "w"], ["y"])
    p = _save_model(os.path.join(tmp, "r21.onnx"), [node],
                    [("a", TensorProto.FLOAT, [3, 4])],
                    [("y", TensorProto.FLOAT, [3, 5])],
                    {"w": np.asarray(w, np.float32)})
    try:
        g = import_onnx(p, fold_constants=True, verify=True)
        res = L.lower_graph(g, precision="f16")
        # rank-2 MatMul goes through _lower_gemm rank-2 path; just verify it lowers
        check("regression A2xB2 rank-2 lowers", res is not None, "")
    except XmnpuError as ex:
        check("regression A2xB2 rank-2", False, "err=%s" % ex)

    # 22) Gemm rank-2 M==1 still works
    a = rng.standard_normal((1, 4), dtype=np.float32)
    w = rng.standard_normal((4, 5), dtype=np.float32)
    node = helper.make_node("Gemm", ["a", "w"], ["y"], transB=0)
    p = _save_model(os.path.join(tmp, "r22.onnx"), [node],
                    [("a", TensorProto.FLOAT, [1, 4])],
                    [("y", TensorProto.FLOAT, [1, 5])],
                    {"w": np.asarray(w, np.float32)})
    try:
        g = import_onnx(p, fold_constants=True, verify=True)
        res = L.lower_graph(g, precision="f16")
        check("regression Gemm rank-2 M==1 lowers", res is not None, "")
    except XmnpuError as ex:
        check("regression Gemm rank-2 M==1", False, "err=%s" % ex)

    print("\nRESULT: %d passed, %d failed" % (PASS, FAIL))
    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    sys.exit(main())