#!/usr/bin/env python3
"""P1: ONNX MatMul rank-3 batch-dim broadcast (batch=1) host-lowering test.

Scope (the new capability added on top of test_xmnpu_onnx_matmul_b3.py):
  * A rank-3 [1,M,K] x B const rank-3 [B,K,N] -> [B,M,N]   (A batch=1 broadcast
    across every B batch; A's single batch slice / physical buffer is reused)
  * A rank-3 [B,M,K] x B const rank-3 [1,K,N] -> [B,M,N]   (B weight batch
    broadcast; reuses the rank-2 shared-weight path -- ONE weight constant
    buffer, no per-batch duplication)
  * A/B batch dims both 1 -> output batch=1 still works.
f16, static shape.  Lowering decomposes per batch: for each batch b it runs the
stock 1x1 conv GEMM (H=M, W=1, C=Cp, OC=OCp, KH=KW=1, pad=0).  For A batch=1 the
same A offset (a_off=0) feeds every batch; for B batch=1 the same transposed
weight constant (Wconv from B[0]) feeds every batch.  Then copy2d-assembles the
[M,OCp] results into the rank-3 output.  No new ELF/kernel/runtime/plan ABI; the
rank-2 MatMul/Gemm, per-batch rank-3 B, and shared-weight rank-2 B paths are
byte-identical to before.

Numeric reference is an independent numpy fp64-accumulate MatMul (explicit
batch/row/col/k loops; never numpy.matmul).  Comparison runs through the lowered
legacy xkg IR interpreted by xmnpu_graph_compiler (f16 path).  Tolerance is
atol/rtol 2e-2 (f16 operand + result rounding); actual max errors are printed.

Negative coverage (fail-closed, structured diagnostics, no silent degradation):
A batch>1 vs B batch>1 mismatch (both !=1 and unequal), B non-const, B rank>3,
A rank>4, batched Gemm, K mismatch.  Regression: per-batch rank-3 B, A rank-2 x
B rank-3 broadcast, A rank-3 x B rank-2 shared, rank-2 MatMul, and Gemm
rank-2 M==1 behavior unchanged.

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


def _ref_a_bcast(a, b):
    # a [1,M,K], b [B,K,N] -> [B,M,N] fp32.  Independent explicit-loop reference
    # with fp64 accumulation (does not call numpy.matmul).  A's batch=1 slice is
    # reused for every B batch.
    _, M, K = a.shape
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
                    s += af[0, m, k] * bf[bb, k, n]
                y[bb, m, n] = s
    return y.astype(np.float32)


def _ref_b_bcast(a, b):
    # a [B,M,K], b [1,K,N] -> [B,M,N] fp32.  Independent explicit-loop reference
    # with fp64 accumulation (does not call numpy.matmul).  B's batch=1 slice is
    # reused for every A batch (shared weight).
    B, M, K = a.shape
    _, K2, N = b.shape
    assert K == K2, (a.shape, b.shape)
    af = np.asarray(a, dtype=np.float64)
    bf = np.asarray(b, dtype=np.float64)
    y = np.zeros((B, M, N), dtype=np.float64)
    for bb in range(B):
        for m in range(M):
            for n in range(N):
                s = 0.0
                for k in range(K):
                    s += af[bb, m, k] * bf[0, k, n]
                y[bb, m, n] = s
    return y.astype(np.float32)


def _ref_perbatch(a, b):
    # a [B,M,K], b [B,K,N] -> [B,M,N] fp32.  Explicit-loop per-batch reference
    # (fp64 accumulation; does not call numpy.matmul).
    B, M, K = a.shape
    B2, K2, N = b.shape
    assert (B, M, K) == (B2, K2, N) or (B, K) == (B2, K2), (a.shape, b.shape)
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


def _ref_a2_b3(a, b):
    # a [M,K], b [B,K,N] -> [B,M,N] fp32.  Explicit-loop broadcast-A reference
    # (fp64 accumulation; does not call numpy.matmul).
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


def _ref_shared(a, b):
    # a [B,M,K], b [K,N] -> [B,M,N] fp32.  Explicit-loop shared-weight reference
    # (fp64 accumulation; does not call numpy.matmul).
    B, M, K = a.shape
    K2, N = b.shape
    assert K == K2, (a.shape, b.shape)
    af = np.asarray(a, dtype=np.float64)
    bf = np.asarray(b, dtype=np.float64)
    y = np.zeros((B, M, N), dtype=np.float64)
    for bb in range(B):
        for m in range(M):
            for n in range(N):
                s = 0.0
                for k in range(K):
                    s += af[bb, m, k] * bf[k, n]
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


def _mm_case(tmp, name, a_shape, b_shape, a, b, *, expect_err=None):
    """Build+run one MatMul broadcast case; returns (got, err) tuple.

    Computes the ONNX batch-broadcast output shape: batch dim 1 broadcasts,
    non-1 dims must match.  A rank-2 [M,K] -> batch comes from B [B,K,N].
    """
    node = helper.make_node("MatMul", ["a", "w"], ["y"])
    if len(a_shape) == 3:
        Ab, M, K = a_shape
    else:
        M, K = a_shape
        Ab = 1
    Bb, K2, N = b_shape
    assert (Ab == 1 or Bb == 1 or Ab == Bb), (a_shape, b_shape)
    B = Bb if Ab == 1 else Ab
    out_shape = [B, M, N]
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


def _numeric(name, got, ref, out_shape):
    e = float(np.max(np.abs(got - ref)))
    return check("%s (max_abs=%.4g)" % (name, e),
                 list(got.shape) == list(out_shape) and e <= ATOL,
                 "got=%s ref=%s max_abs=%g" % (got.shape, ref.shape, e))


def _conv_weight_hexes(res):
    # Collect the per-conv weight constant payloads (w_hex) from the lowered IR.
    ir = res.legacy_ir
    return [nd.get("w_hex") for nd in ir["nodes"] if nd.get("op") == "conv"]


def main():
    tmp = tempfile.mkdtemp(prefix="matmul_bcast_")
    rng = np.random.default_rng(20261226)

    # 0) Reference self-check: explicit-loop fp64 references == numpy.matmul.
    a0 = rng.standard_normal((1, 3, 4), dtype=np.float32)
    b0 = rng.standard_normal((2, 4, 5), dtype=np.float32)
    ref0 = _ref_a_bcast(a0, b0)
    npref0 = np.matmul(a0.astype(np.float64), b0.astype(np.float64)).astype(np.float32)
    check("reference _ref_a_bcast matches numpy.matmul (self-check)",
          float(np.max(np.abs(ref0 - npref0))) < 1e-5,
          "max_abs=%g" % float(np.max(np.abs(ref0 - npref0))))
    a0b = rng.standard_normal((3, 3, 4), dtype=np.float32)
    b0b = rng.standard_normal((1, 4, 5), dtype=np.float32)
    ref0b = _ref_b_bcast(a0b, b0b)
    npref0b = np.matmul(a0b.astype(np.float64), b0b.astype(np.float64)).astype(np.float32)
    check("reference _ref_b_bcast matches numpy.matmul (self-check)",
          float(np.max(np.abs(ref0b - npref0b))) < 1e-5,
          "max_abs=%g" % float(np.max(np.abs(ref0b - npref0b))))

    # ---- Positive direction 1: A [1,M,K] x B [B,K,N] -> [B,M,N] ----
    # d1) B=2,M=2,K=3,N=4 (basic, non-aligned K/N)
    a = rng.standard_normal((1, 2, 3), dtype=np.float32)
    b = rng.standard_normal((2, 3, 4), dtype=np.float32)
    got, err = _mm_case(tmp, "d1", (1, 2, 3), (2, 3, 4), a, b)
    check("dir1 A[1,2,3]xB[2,3,4] lowers", err is None and got is not None,
          "err=%s" % err)
    if got is not None:
        _numeric("dir1 B=2,M=2,K=3,N=4 numeric", got, _ref_a_bcast(a, b), [2, 2, 4])
    # d2) B=3,M=2,K=3,N=4
    a = rng.standard_normal((1, 2, 3), dtype=np.float32)
    b = rng.standard_normal((3, 3, 4), dtype=np.float32)
    got, err = _mm_case(tmp, "d2", (1, 2, 3), (3, 3, 4), a, b)
    if got is not None:
        _numeric("dir1 B=3,M=2,K=3,N=4 numeric", got, _ref_a_bcast(a, b), [3, 2, 4])
    else:
        check("dir1 B=3,M=2,K=3,N=4 numeric", False, "err=%s" % err)
    # d3) B=2,M=1,K=3,N=4 (M=1)
    a = rng.standard_normal((1, 1, 3), dtype=np.float32)
    b = rng.standard_normal((2, 3, 4), dtype=np.float32)
    got, err = _mm_case(tmp, "d3", (1, 1, 3), (2, 3, 4), a, b)
    if got is not None:
        _numeric("dir1 B=2,M=1,K=3,N=4 numeric", got, _ref_a_bcast(a, b), [2, 1, 4])
    else:
        check("dir1 B=2,M=1,K=3,N=4 numeric", False, "err=%s" % err)
    # d4) B=2,M=4,K=8,N=6 (larger M/K)
    a = rng.standard_normal((1, 4, 8), dtype=np.float32)
    b = rng.standard_normal((2, 8, 6), dtype=np.float32)
    got, err = _mm_case(tmp, "d4", (1, 4, 8), (2, 8, 6), a, b)
    if got is not None:
        _numeric("dir1 B=2,M=4,K=8,N=6 numeric", got, _ref_a_bcast(a, b), [2, 4, 6])
    else:
        check("dir1 B=2,M=4,K=8,N=6 numeric", False, "err=%s" % err)
    # d5) B=3,M=5,K=4,N=3 (odd/prime dims)
    a = rng.standard_normal((1, 5, 4), dtype=np.float32)
    b = rng.standard_normal((3, 4, 3), dtype=np.float32)
    got, err = _mm_case(tmp, "d5", (1, 5, 4), (3, 4, 3), a, b)
    if got is not None:
        _numeric("dir1 B=3,M=5,K=4,N=3 numeric", got, _ref_a_bcast(a, b), [3, 5, 3])
    else:
        check("dir1 B=3,M=5,K=4,N=3 numeric", False, "err=%s" % err)
    # d6) B=2,M=2,K=16,N=16 (aligned K/N)
    a = rng.standard_normal((1, 2, 16), dtype=np.float32)
    b = rng.standard_normal((2, 16, 16), dtype=np.float32)
    got, err = _mm_case(tmp, "d6", (1, 2, 16), (2, 16, 16), a, b)
    if got is not None:
        _numeric("dir1 B=2,M=2,K=16,N=16 numeric", got, _ref_a_bcast(a, b), [2, 2, 16])
    else:
        check("dir1 B=2,M=2,K=16,N=16 numeric", False, "err=%s" % err)
    # d7) B=2,M=4,K=5,N=7 (different seed, non-aligned)
    rng2 = np.random.default_rng(777)
    a = rng2.standard_normal((1, 4, 5), dtype=np.float32)
    b = rng2.standard_normal((2, 5, 7), dtype=np.float32)
    got, err = _mm_case(tmp, "d7", (1, 4, 5), (2, 5, 7), a, b)
    if got is not None:
        _numeric("dir1 B=2,M=4,K=5,N=7 numeric", got, _ref_a_bcast(a, b), [2, 4, 7])
    else:
        check("dir1 B=2,M=4,K=5,N=7 numeric", False, "err=%s" % err)
    # d8) mixed magnitude/sign, B=2,M=2,K=4,N=2
    a = np.array([[[1.0, -2.0, 0.5, 3.0], [0.0, 1.5, -1.0, 2.0]]], dtype=np.float32)
    b = np.array([[[0.5, 1.0], [-1.0, 2.0], [0.25, -0.5], [4.0, 0.0]],
                  [[1.0, -1.0], [0.5, 0.5], [-2.0, 1.0], [0.0, 3.0]]], dtype=np.float32)
    got, err = _mm_case(tmp, "d8", (1, 2, 4), (2, 4, 2), a, b)
    if got is not None:
        _numeric("dir1 mixed-magnitude B=2,M=2,K=4,N=2 numeric", got, _ref_a_bcast(a, b), [2, 2, 2])
    else:
        check("dir1 mixed-magnitude numeric", False, "err=%s" % err)

    # ---- Positive direction 2: A [B,M,K] x B [1,K,N] -> [B,M,N] ----
    # e1) B=2,M=2,K=3,N=4 (basic)
    a = rng.standard_normal((2, 2, 3), dtype=np.float32)
    b = rng.standard_normal((1, 3, 4), dtype=np.float32)
    got, err = _mm_case(tmp, "e1", (2, 2, 3), (1, 3, 4), a, b)
    check("dir2 A[2,2,3]xB[1,3,4] lowers", err is None and got is not None,
          "err=%s" % err)
    if got is not None:
        _numeric("dir2 B=2,M=2,K=3,N=4 numeric", got, _ref_b_bcast(a, b), [2, 2, 4])
    # e2) B=3,M=2,K=3,N=4
    a = rng.standard_normal((3, 2, 3), dtype=np.float32)
    b = rng.standard_normal((1, 3, 4), dtype=np.float32)
    got, err = _mm_case(tmp, "e2", (3, 2, 3), (1, 3, 4), a, b)
    if got is not None:
        _numeric("dir2 B=3,M=2,K=3,N=4 numeric", got, _ref_b_bcast(a, b), [3, 2, 4])
    else:
        check("dir2 B=3,M=2,K=3,N=4 numeric", False, "err=%s" % err)
    # e3) B=2,M=1,K=3,N=4 (M=1)
    a = rng.standard_normal((2, 1, 3), dtype=np.float32)
    b = rng.standard_normal((1, 3, 4), dtype=np.float32)
    got, err = _mm_case(tmp, "e3", (2, 1, 3), (1, 3, 4), a, b)
    if got is not None:
        _numeric("dir2 B=2,M=1,K=3,N=4 numeric", got, _ref_b_bcast(a, b), [2, 1, 4])
    else:
        check("dir2 B=2,M=1,K=3,N=4 numeric", False, "err=%s" % err)
    # e4) B=2,M=4,K=8,N=6 (larger M/K)
    a = rng.standard_normal((2, 4, 8), dtype=np.float32)
    b = rng.standard_normal((1, 8, 6), dtype=np.float32)
    got, err = _mm_case(tmp, "e4", (2, 4, 8), (1, 8, 6), a, b)
    if got is not None:
        _numeric("dir2 B=2,M=4,K=8,N=6 numeric", got, _ref_b_bcast(a, b), [2, 4, 6])
    else:
        check("dir2 B=2,M=4,K=8,N=6 numeric", False, "err=%s" % err)
    # e5) B=3,M=5,K=4,N=3 (odd/prime dims)
    a = rng.standard_normal((3, 5, 4), dtype=np.float32)
    b = rng.standard_normal((1, 4, 3), dtype=np.float32)
    got, err = _mm_case(tmp, "e5", (3, 5, 4), (1, 4, 3), a, b)
    if got is not None:
        _numeric("dir2 B=3,M=5,K=4,N=3 numeric", got, _ref_b_bcast(a, b), [3, 5, 3])
    else:
        check("dir2 B=3,M=5,K=4,N=3 numeric", False, "err=%s" % err)
    # e6) B=2,M=2,K=16,N=16 (aligned K/N)
    a = rng.standard_normal((2, 2, 16), dtype=np.float32)
    b = rng.standard_normal((1, 16, 16), dtype=np.float32)
    got, err = _mm_case(tmp, "e6", (2, 2, 16), (1, 16, 16), a, b)
    if got is not None:
        _numeric("dir2 B=2,M=2,K=16,N=16 numeric", got, _ref_b_bcast(a, b), [2, 2, 16])
    else:
        check("dir2 B=2,M=2,K=16,N=16 numeric", False, "err=%s" % err)
    # e7) mixed magnitude/sign, B=2,M=2,K=4,N=2
    a = np.array([[[1.0, -2.0, 0.5, 3.0], [0.0, 1.5, -1.0, 2.0]],
                  [[2.0, 0.5, -1.0, 1.0], [-0.5, 1.0, 0.0, 3.0]]], dtype=np.float32)
    b = np.array([[[0.5, 1.0], [-1.0, 2.0], [0.25, -0.5], [4.0, 0.0]]], dtype=np.float32)
    got, err = _mm_case(tmp, "e7", (2, 2, 4), (1, 4, 2), a, b)
    if got is not None:
        _numeric("dir2 mixed-magnitude B=2,M=2,K=4,N=2 numeric", got, _ref_b_bcast(a, b), [2, 2, 2])
    else:
        check("dir2 mixed-magnitude numeric", False, "err=%s" % err)

    # ---- Positive: both batch dims = 1 -> output batch=1 ----
    # f1) A [1,2,3] x B [1,3,4] -> [1,2,4]
    a = rng.standard_normal((1, 2, 3), dtype=np.float32)
    b = rng.standard_normal((1, 3, 4), dtype=np.float32)
    got, err = _mm_case(tmp, "f1", (1, 2, 3), (1, 3, 4), a, b)
    if got is not None:
        _numeric("both-batch-1 A[1,2,3]xB[1,3,4] numeric", got, _ref_a_bcast(a, b), [1, 2, 4])
    else:
        check("both-batch-1 A[1,2,3]xB[1,3,4] numeric", False, "err=%s" % err)
    # f2) A [1,4,5] x B [1,5,6] -> [1,4,6] (M=4)
    a = rng.standard_normal((1, 4, 5), dtype=np.float32)
    b = rng.standard_normal((1, 5, 6), dtype=np.float32)
    got, err = _mm_case(tmp, "f2", (1, 4, 5), (1, 5, 6), a, b)
    if got is not None:
        _numeric("both-batch-1 A[1,4,5]xB[1,5,6] numeric", got, _ref_a_bcast(a, b), [1, 4, 6])
    else:
        check("both-batch-1 A[1,4,5]xB[1,5,6] numeric", False, "err=%s" % err)

    # ---- Structural: weight-buffer sharing (no per-batch duplication) ----
    # s1) dir2 B[1,K,N]: all batches share ONE weight constant buffer
    a = rng.standard_normal((3, 2, 3), dtype=np.float32)
    b = rng.standard_normal((1, 3, 4), dtype=np.float32)
    node = helper.make_node("MatMul", ["a", "w"], ["y"])
    p = _save_model(os.path.join(tmp, "s1.onnx"), [node],
                    [("a", TensorProto.FLOAT, [3, 2, 3])],
                    [("y", TensorProto.FLOAT, [3, 2, 4])],
                    {"w": np.asarray(b, np.float32)})
    try:
        _, res, _, _ = _run_matmul(p, a)
        hexes = _conv_weight_hexes(res)
        check("dir2 B[1,K,N] shares one weight buffer (distinct=%d, batches=%d)"
              % (len(set(hexes)), len(hexes)),
              len(hexes) == 3 and len(set(hexes)) == 1,
              "distinct=%d" % len(set(hexes)))
    except XmnpuError as ex:
        check("dir2 weight sharing", False, "err=%s" % ex)
    # s2) per-batch B[B,K,N]: each batch gets its OWN weight buffer (not shared)
    a = rng.standard_normal((3, 2, 3), dtype=np.float32)
    b = rng.standard_normal((3, 3, 4), dtype=np.float32)
    node = helper.make_node("MatMul", ["a", "w"], ["y"])
    p = _save_model(os.path.join(tmp, "s2.onnx"), [node],
                    [("a", TensorProto.FLOAT, [3, 2, 3])],
                    [("y", TensorProto.FLOAT, [3, 2, 4])],
                    {"w": np.asarray(b, np.float32)})
    try:
        _, res, _, _ = _run_matmul(p, a)
        hexes = _conv_weight_hexes(res)
        check("per-batch B[B,K,N] uses distinct weight buffers (distinct=%d, batches=%d)"
              % (len(set(hexes)), len(hexes)),
              len(hexes) == 3 and len(set(hexes)) == 3,
              "distinct=%d" % len(set(hexes)))
    except XmnpuError as ex:
        check("per-batch weight distinctness", False, "err=%s" % ex)

    # ---- Negative: fail-closed, structured diagnostics ----
    # n1) A batch=2 x B batch=3 (both !=1, unequal) -> importer rejects broadcast
    node = helper.make_node("MatMul", ["a", "w"], ["y"])
    p = _save_model(os.path.join(tmp, "n1.onnx"), [node],
                    [("a", TensorProto.FLOAT, [2, 2, 3])],
                    [("y", TensorProto.FLOAT, [2, 2, 4])],
                    {"w": rng.standard_normal((3, 3, 4), dtype=np.float32)})
    try:
        g = import_onnx(p, fold_constants=True, verify=True)
        L.lower_graph(g, precision="f16")
        check("A batch=2 x B batch=3 rejected", False, "no exception")
    except XmnpuError as e:
        check("A batch=2 x B batch=3 rejected E_SHAPE_INFER",
              e.code == "E_SHAPE_INFER" and "batch dims are not broadcastable" in str(e),
              "code=%s msg=%s" % (e.code, e))
    # n2) A batch=3 x B batch=2 -> importer rejects broadcast
    node = helper.make_node("MatMul", ["a", "w"], ["y"])
    p = _save_model(os.path.join(tmp, "n2.onnx"), [node],
                    [("a", TensorProto.FLOAT, [3, 2, 3])],
                    [("y", TensorProto.FLOAT, [3, 2, 4])],
                    {"w": rng.standard_normal((2, 3, 4), dtype=np.float32)})
    try:
        g = import_onnx(p, fold_constants=True, verify=True)
        L.lower_graph(g, precision="f16")
        check("A batch=3 x B batch=2 rejected", False, "no exception")
    except XmnpuError as e:
        check("A batch=3 x B batch=2 rejected E_SHAPE_INFER",
              e.code == "E_SHAPE_INFER" and "batch dims are not broadcastable" in str(e),
              "code=%s msg=%s" % (e.code, e))
    # n3) B non-const (A [1,2,3] x w input [2,3,4]) -> E_LOWERING constant initializer
    node = helper.make_node("MatMul", ["a", "w"], ["y"])
    p = _save_model(os.path.join(tmp, "n3.onnx"), [node],
                    [("a", TensorProto.FLOAT, [1, 2, 3]), ("w", TensorProto.FLOAT, [2, 3, 4])],
                    [("y", TensorProto.FLOAT, [2, 2, 4])], {})
    try:
        g = import_onnx(p, fold_constants=True, verify=True)
        L.lower_graph(g, precision="f16")
        check("B non-const rejected", False, "no exception")
    except XmnpuError as e:
        check("B non-const rejected E_LOWERING",
              e.code == "E_LOWERING" and "constant initializer" in str(e),
              "code=%s msg=%s" % (e.code, e))
    # n4) B rank-4 -> rejected (importer shape-inference / lowering rank check)
    node = helper.make_node("MatMul", ["a", "w"], ["y"])
    p = _save_model(os.path.join(tmp, "n4.onnx"), [node],
                    [("a", TensorProto.FLOAT, [1, 2, 3])],
                    [("y", TensorProto.FLOAT, [2, 2, 4])],
                    {"w": rng.standard_normal((2, 1, 3, 4), dtype=np.float32)})
    try:
        g = import_onnx(p, fold_constants=True, verify=True)
        L.lower_graph(g, precision="f16")
        check("B rank-4 rejected", False, "no exception")
    except XmnpuError as e:
        check("B rank-4 rejected (structured)",
              e.code in ("E_SHAPE_INFER", "E_LOWERING", "E_LIMIT"),
              "code=%s msg=%s" % (e.code, e))
    # n5) A rank-4 -> E_LOWERING rank-4
    node = helper.make_node("MatMul", ["a", "w"], ["y"])
    p = _save_model(os.path.join(tmp, "n5.onnx"), [node],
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
    # n6) Batched Gemm (rank-3 output) -> importer rejects (Gemm requires 2-D)
    node = helper.make_node("Gemm", ["a", "w"], ["y"], transB=0)
    p = _save_model(os.path.join(tmp, "n6.onnx"), [node],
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
    # n7) K mismatch A [1,2,3] x B [2,4,5] -> importer inner-dims reject
    node = helper.make_node("MatMul", ["a", "w"], ["y"])
    p = _save_model(os.path.join(tmp, "n7.onnx"), [node],
                    [("a", TensorProto.FLOAT, [1, 2, 3])],
                    [("y", TensorProto.FLOAT, [2, 2, 5])],
                    {"w": rng.standard_normal((2, 4, 5), dtype=np.float32)})
    try:
        g = import_onnx(p, fold_constants=True, verify=True)
        L.lower_graph(g, precision="f16")
        check("K mismatch rejected", False, "no exception")
    except XmnpuError as e:
        check("K mismatch rejected E_SHAPE_INFER",
              e.code == "E_SHAPE_INFER" and "inner dimensions do not match" in str(e),
              "code=%s msg=%s" % (e.code, e))

    # ---- Regression: existing paths unchanged ----
    # r1) A rank-3 [2,2,3] x B rank-3 [2,3,4] per-batch still works
    a = rng.standard_normal((2, 2, 3), dtype=np.float32)
    b = rng.standard_normal((2, 3, 4), dtype=np.float32)
    got, err = _mm_case(tmp, "r1", (2, 2, 3), (2, 3, 4), a, b)
    if got is not None:
        _numeric("regression per-batch A[2,2,3]xB[2,3,4] numeric", got,
                 _ref_perbatch(a, b), [2, 2, 4])
    else:
        check("regression per-batch", False, "err=%s" % err)
    # r2) A rank-2 [3,4] x B rank-3 [2,4,5] broadcast-A still works
    a = rng.standard_normal((3, 4), dtype=np.float32)
    b = rng.standard_normal((2, 4, 5), dtype=np.float32)
    node = helper.make_node("MatMul", ["a", "w"], ["y"])
    p = _save_model(os.path.join(tmp, "r2.onnx"), [node],
                    [("a", TensorProto.FLOAT, [3, 4])],
                    [("y", TensorProto.FLOAT, [2, 3, 5])],
                    {"w": np.asarray(b, np.float32)})
    try:
        got, _, _, _ = _run_matmul(p, a)
        _numeric("regression broadcast-A A[3,4]xB[2,4,5] numeric", got,
                 _ref_a2_b3(a, b), [2, 3, 5])
    except XmnpuError as ex:
        check("regression broadcast-A", False, "err=%s" % ex)
    # r3) A rank-3 [2,2,3] x B rank-2 [3,4] shared weights still works
    a = rng.standard_normal((2, 2, 3), dtype=np.float32)
    w = rng.standard_normal((3, 4), dtype=np.float32)
    node = helper.make_node("MatMul", ["a", "w"], ["y"])
    p = _save_model(os.path.join(tmp, "r3.onnx"), [node],
                    [("a", TensorProto.FLOAT, [2, 2, 3])],
                    [("y", TensorProto.FLOAT, [2, 2, 4])],
                    {"w": np.asarray(w, np.float32)})
    try:
        got, _, _, _ = _run_matmul(p, a)
        _numeric("regression shared A[2,2,3]xB[3,4] numeric", got,
                 _ref_shared(a, w), [2, 2, 4])
    except XmnpuError as ex:
        check("regression shared A3xB2", False, "err=%s" % ex)
    # r4) A [1,2,3] x B rank-2 [3,4] -> [1,2,4] (a_shared + rank-2 B)
    a = rng.standard_normal((1, 2, 3), dtype=np.float32)
    w = rng.standard_normal((3, 4), dtype=np.float32)
    node = helper.make_node("MatMul", ["a", "w"], ["y"])
    p = _save_model(os.path.join(tmp, "r4.onnx"), [node],
                    [("a", TensorProto.FLOAT, [1, 2, 3])],
                    [("y", TensorProto.FLOAT, [1, 2, 4])],
                    {"w": np.asarray(w, np.float32)})
    try:
        got, _, _, _ = _run_matmul(p, a)
        _numeric("regression A[1,2,3]xB[3,4] numeric", got,
                 _ref_shared(a, w), [1, 2, 4])
    except XmnpuError as ex:
        check("regression A[1,2,3]xB[3,4]", False, "err=%s" % ex)
    # r5) A rank-2 [3,4] x B rank-3 [1,4,5] -> [1,3,5] (b_shared_w + rank-2 A)
    a = rng.standard_normal((3, 4), dtype=np.float32)
    b = rng.standard_normal((1, 4, 5), dtype=np.float32)
    node = helper.make_node("MatMul", ["a", "w"], ["y"])
    p = _save_model(os.path.join(tmp, "r5.onnx"), [node],
                    [("a", TensorProto.FLOAT, [3, 4])],
                    [("y", TensorProto.FLOAT, [1, 3, 5])],
                    {"w": np.asarray(b, np.float32)})
    try:
        got, _, _, _ = _run_matmul(p, a)
        _numeric("regression A[3,4]xB[1,4,5] numeric", got,
                 _ref_a2_b3(a, b), [1, 3, 5])
    except XmnpuError as ex:
        check("regression A[3,4]xB[1,4,5]", False, "err=%s" % ex)
    # r6) A rank-2 x B rank-2 (rank-2 path) still lowers
    a = rng.standard_normal((3, 4), dtype=np.float32)
    w = rng.standard_normal((4, 5), dtype=np.float32)
    node = helper.make_node("MatMul", ["a", "w"], ["y"])
    p = _save_model(os.path.join(tmp, "r6.onnx"), [node],
                    [("a", TensorProto.FLOAT, [3, 4])],
                    [("y", TensorProto.FLOAT, [3, 5])],
                    {"w": np.asarray(w, np.float32)})
    try:
        g = import_onnx(p, fold_constants=True, verify=True)
        res = L.lower_graph(g, precision="f16")
        check("regression A2xB2 rank-2 lowers", res is not None, "")
    except XmnpuError as ex:
        check("regression A2xB2 rank-2", False, "err=%s" % ex)
    # r7) Gemm rank-2 M==1 still lowers
    a = rng.standard_normal((1, 4), dtype=np.float32)
    w = rng.standard_normal((4, 5), dtype=np.float32)
    node = helper.make_node("Gemm", ["a", "w"], ["y"], transB=0)
    p = _save_model(os.path.join(tmp, "r7.onnx"), [node],
                    [("a", TensorProto.FLOAT, [1, 4])],
                    [("y", TensorProto.FLOAT, [1, 5])],
                    {"w": np.asarray(w, np.float32)})
    try:
        g = import_onnx(p, fold_constants=True, verify=True)
        res = L.lower_graph(g, precision="f16")
        check("regression Gemm rank-2 M==1 lowers", res is not None, "")
    except XmnpuError as ex:
        check("regression Gemm rank-2 M==1", False, "err=%s" % ex)

    print("\n%d/%d checks passed" % (PASS, PASS + FAIL))
    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    sys.exit(main())