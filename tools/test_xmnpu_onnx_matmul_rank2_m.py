#!/usr/bin/env python3
"""P1: ONNX MatMul rank-2 materialized A (M>1) host-lowering regression.

Scope: MatMul A rank-2 [M,K] (materialized, M>1) x B const rank-2 [K,N] ->
output rank-2 [M,N], f16, static shape.  The rank-2 A materializes to physical
[M, Cp] row-major (ready rank2 N=M, Cp=_align(K)); the existing single-image
1x1 conv GEMM reads it as [H=M, W=1, C=Cp], so M rows are produced by one conv
(no new ELF/kernel/runtime, no per-batch copy2d).  M==1 keeps the original
single-row path byte-identical (conv_H=1).  Gemm rank-2 M>1 is now supported
(see test_xmnpu_onnx_gemm_rank2_m.py for full alpha/beta/C coverage); this file
keeps a Gemm M>1 == MatMul equivalence check below.  Batched/rank-3 Gemm unchanged.

Numeric reference is an independent numpy fp64-accumulate MatMul (explicit
row/col/k loops; does not call numpy.matmul), cross-checked against
numpy.matmul to validate the reference itself.  Comparison runs through the
lowered legacy xkg IR interpreted by xmnpu_graph_compiler (f16 path).
Tolerance atol 2e-2 / rtol 2e-2 accounts for f16 operand + accumulation
rounding (actual max errors are printed and stay well inside the bound).

No device, no NPU, no guard/preflight/ELF/kernel-lib changes.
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


def _ref_matmul2(a, w):
    # a [M,K], w [K,N] -> [M,N] fp32.  Independent explicit-loop reference with
    # fp64 accumulation (does not call numpy.matmul).
    M, K = a.shape
    K2, N = w.shape
    assert K == K2, (K, K2)
    af = np.asarray(a, dtype=np.float64)
    wf = np.asarray(w, dtype=np.float64)
    y = np.zeros((M, N), dtype=np.float64)
    for m in range(M):
        for n in range(N):
            s = 0.0
            for k in range(K):
                s += af[m, k] * wf[k, n]
            y[m, n] = s
    return y.astype(np.float32)


def _run_matmul2(model_path, a, w):
    # rank-2 MatMul contract: NC logical [M,K] <-> NC physical [M,Cp]
    # (channel-padded rows, no transpose).  Returns logical [M,N] slice.
    g = import_onnx(model_path, fold_constants=True, verify=True)
    res = L.lower_graph(g, precision="f16")
    inp = res.io_layout["inputs"]["a"]
    out_ent = list(res.io_layout["outputs"].values())[0]
    in_buf = inp["buffer"]
    out_buf = out_ent["buffer"]
    assert inp["logical_layout"] == "NC", inp["logical_layout"]
    assert inp["physical_layout"] == "NC", inp["physical_layout"]
    assert out_ent["logical_layout"] == "NC", out_ent["logical_layout"]
    assert out_ent["physical_layout"] == "NC", out_ent["physical_layout"]
    M, K = [int(d) for d in inp["logical_shape"]]
    Cp = int(inp["channel_pad"])
    phys = np.zeros((M, Cp), dtype=np.float16)
    phys[:, :K] = np.asarray(a, dtype=np.float16)
    ir = copy.deepcopy(res.legacy_ir)
    for it in ir["inputs"]:
        if it["name"] == in_buf:
            it["init"] = "hex:" + phys.tobytes().hex()
    comp = GC.compile_graph(ir)
    env = GC.interpret(ir, comp)
    ob = env[out_buf]
    out_arr = np.frombuffer(ob, dtype=np.float16).astype(np.float32)
    Mo, No = [int(d) for d in out_ent["logical_shape"]]
    CpO = int(out_ent["channel_pad"])
    out_phys = out_arr[:Mo * CpO].reshape(Mo, CpO)
    out_nc = out_phys[:, :No]
    return out_nc, res, inp, out_ent


def _make_matmul2_model(tmp, *, a_shape, w, name="m.onnx", op="MatMul", extra_attrs=None):
    M, K = a_shape
    K2, N = w.shape
    attrs = dict(extra_attrs or {})
    node = helper.make_node(op, ["a", "w"], ["y"], **attrs)
    return _save_model(
        os.path.join(tmp, name), [node],
        [("a", TensorProto.FLOAT, [M, K])],
        [("y", TensorProto.FLOAT, [M, N])],
        {"w": np.asarray(w, np.float32)},
    )


def main():
    tmp = tempfile.mkdtemp(prefix="xmnpu_matmul_r2m_")
    rng = np.random.default_rng(0)

    # 0) Reference self-check: explicit-loop fp64 == numpy.matmul (validates ref)
    a0 = rng.standard_normal((3, 5), dtype=np.float32)
    w0 = rng.standard_normal((5, 4), dtype=np.float32)
    r0 = _ref_matmul2(a0, w0)
    nm = (a0.astype(np.float64) @ w0.astype(np.float64)).astype(np.float32)
    check("ref self-check explicit-loop == numpy.matmul",
          float(np.max(np.abs(r0 - nm))) < 1e-5,
          "diff=%g" % float(np.max(np.abs(r0 - nm))))

    # Positive rank-2 MatMul M>1: (M, K, N) covering aligned/unaligned K and N.
    cases = [
        (2, 3, 4),    # basic small
        (3, 3, 4),    # M=3
        (4, 5, 6),    # M=4, unaligned K/N
        (5, 4, 3),    # M=5, odd/prime dims (padding-heavy)
        (2, 16, 16),  # channel-aligned K=16 N=16 (no padding)
        (3, 8, 6),    # M=3 K=8 aligned, N=6 unaligned
        (4, 7, 5),    # M=4 unaligned K=7 N=5
        (5, 16, 8),   # M=5 K=16 aligned, N=8 aligned
    ]
    worst = 0.0
    for i, (M, K, N) in enumerate(cases):
        a = rng.standard_normal((M, K), dtype=np.float32)
        w = rng.standard_normal((K, N), dtype=np.float32)
        p = _make_matmul2_model(tmp, a_shape=(M, K), w=w, name="r2m_%d.onnx" % i)
        got, res, inp, out_ent = _run_matmul2(p, a, w)
        ref = _ref_matmul2(a, w)
        err = float(np.max(np.abs(got - ref)))
        worst = max(worst, err)
        check("matmul_r2m M=%d K=%d N=%d shape/layout" % (M, K, N),
              list(got.shape) == [M, N] and inp["logical_layout"] == "NC"
              and out_ent["physical_layout"] == "NC"
              and res.stats.get("gemm_fused_conv", 0) >= 1,
              "got=%s inp=%s out=%s stats=%s" % (got.shape, inp, out_ent, res.stats))
        check("matmul_r2m M=%d K=%d N=%d numeric (max_abs=%.4g)" % (M, K, N, err),
              err <= ATOL, "max_abs=%g atol=%g" % (err, ATOL))

    print("  [info] worst max_abs over positive cases = %.4g (atol=%g)" % (worst, ATOL))

    # Negative 1: non-constant B (graph input) fail-closed
    try:
        node = helper.make_node("MatMul", ["a", "w"], ["y"])
        p = _save_model(os.path.join(tmp, "nc.onnx"), [node],
                        [("a", TensorProto.FLOAT, [3, 3]), ("w", TensorProto.FLOAT, [3, 4])],
                        [("y", TensorProto.FLOAT, [3, 4])], {})
        gg = import_onnx(p)
        L.lower_graph(gg, precision="f16")
        check("matmul_r2m non-const B rejected", False, "no exception")
    except XmnpuError as e:
        check("matmul_r2m non-const B rejected E_LOWERING",
              e.code == "E_LOWERING" and "constant initializer" in str(e),
              "code=%s msg=%s" % (e.code, e))

    # Negative 2: B rank-3 (broadcast) fail-closed.  With rank-2 A the MatMul
    # broadcast yields a rank-3 result, so shape inference rejects the rank-2
    # output declaration (E_SHAPE_INFER); either way it is a structured error,
    # never a silent wrong result.  B rank-3/broadcast is not in scope.
    try:
        node = helper.make_node("MatMul", ["a", "w"], ["y"])
        p = _save_model(os.path.join(tmp, "b3.onnx"), [node],
                        [("a", TensorProto.FLOAT, [3, 3])],
                        [("y", TensorProto.FLOAT, [3, 4])],
                        {"w": rng.standard_normal((2, 3, 4), dtype=np.float32)})
        gg = import_onnx(p)
        L.lower_graph(gg, precision="f16")
        check("matmul_r2m B rank-3 rejected", False, "no exception")
    except XmnpuError as e:
        check("matmul_r2m B rank-3 rejected (structured E_SHAPE_INFER)",
              e.code == "E_SHAPE_INFER" and ("rank" in str(e) or "shape" in str(e).lower()),
              "code=%s msg=%s" % (e.code, e))

    # Negative 3: A rank-4 (rank>3) fail-closed
    try:
        node = helper.make_node("MatMul", ["a", "w"], ["y"])
        p = _save_model(os.path.join(tmp, "a4.onnx"), [node],
                        [("a", TensorProto.FLOAT, [2, 2, 2, 3])],
                        [("y", TensorProto.FLOAT, [2, 2, 2, 4])],
                        {"w": rng.standard_normal((3, 4), dtype=np.float32)})
        gg = import_onnx(p)
        L.lower_graph(gg, precision="f16")
        check("matmul_r2m A rank-4 rejected", False, "no exception")
    except XmnpuError as e:
        check("matmul_r2m A rank-4 rejected E_LOWERING",
              e.code == "E_LOWERING",
              "code=%s msg=%s" % (e.code, e))

    # Negative 4 (now positive): Gemm rank-2 M>1 is supported.  With alpha=beta=1
    # and no C, Gemm reduces to MatMul, so this verifies the Gemm M>1 lowering
    # path produces correct numerics (full alpha/beta/transB/C coverage lives in
    # test_xmnpu_onnx_gemm_rank2_m.py).
    a = rng.standard_normal((3, 3), dtype=np.float32)
    w = rng.standard_normal((3, 4), dtype=np.float32)
    p = _make_matmul2_model(tmp, a_shape=(3, 3), w=w, name="g3.onnx", op="Gemm")
    got, res, inp, out_ent = _run_matmul2(p, a, w)
    ref = _ref_matmul2(a, w)
    err = float(np.max(np.abs(got - ref)))
    check("matmul_r2m gemm M>1 supported numeric (max_abs=%.4g)" % err,
          list(got.shape) == [3, 4] and err <= ATOL,
          "got=%s max_abs=%g" % (got.shape, err))

    # Negative 5: wrong weight shape (K mismatch) fail-closed
    try:
        node = helper.make_node("MatMul", ["a", "w"], ["y"])
        # A [3,3] but W [4,4] -> K mismatch (A logical C=3 != W K=4)
        p = _save_model(os.path.join(tmp, "kmis.onnx"), [node],
                        [("a", TensorProto.FLOAT, [3, 3])],
                        [("y", TensorProto.FLOAT, [3, 4])],
                        {"w": rng.standard_normal((4, 4), dtype=np.float32)})
        gg = import_onnx(p, verify=True)
        L.lower_graph(gg, precision="f16")
        check("matmul_r2m K mismatch rejected", False, "no exception")
    except XmnpuError as e:
        check("matmul_r2m K mismatch rejected (structured error)",
              e.code in ("E_SHAPE_INFER", "E_LOWERING"),
              "code=%s msg=%s" % (e.code, e))

    # Regression: rank-2 MatMul M==1 still lowers + numeric (unchanged path)
    a = rng.standard_normal((1, 3), dtype=np.float32)
    w = rng.standard_normal((3, 4), dtype=np.float32)
    p = _make_matmul2_model(tmp, a_shape=(1, 3), w=w, name="r2m1.onnx")
    try:
        got, _, _, _ = _run_matmul2(p, a, w)
        ref = _ref_matmul2(a, w)
        err = float(np.max(np.abs(got - ref)))
        check("matmul rank-2 M=1 regression numeric (max_abs=%.4g)" % err,
              list(got.shape) == [1, 4] and err <= ATOL,
              "got=%s max_abs=%g" % (got.shape, err))
    except XmnpuError as e:
        check("matmul rank-2 M=1 regression", False,
              "unexpected XmnpuError code=%s msg=%s" % (e.code, e))

    # Regression: rank-2 Gemm M==1 still lowers + numeric (bias/alpha/beta unchanged)
    a = rng.standard_normal((1, 3), dtype=np.float32)
    w = rng.standard_normal((3, 4), dtype=np.float32)
    p = _make_matmul2_model(tmp, a_shape=(1, 3), w=w, name="g1.onnx", op="Gemm")
    try:
        got, _, _, _ = _run_matmul2(p, a, w)
        ref = _ref_matmul2(a, w)  # Gemm alpha=beta=1, no C -> same as MatMul
        err = float(np.max(np.abs(got - ref)))
        check("gemm rank-2 M=1 regression numeric (max_abs=%.4g)" % err,
              list(got.shape) == [1, 4] and err <= ATOL,
              "got=%s max_abs=%g" % (got.shape, err))
    except XmnpuError as e:
        check("gemm rank-2 M=1 regression", False,
              "unexpected XmnpuError code=%s msg=%s" % (e.code, e))

    print("\nRESULT: %d passed, %d failed" % (PASS, FAIL))
    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())