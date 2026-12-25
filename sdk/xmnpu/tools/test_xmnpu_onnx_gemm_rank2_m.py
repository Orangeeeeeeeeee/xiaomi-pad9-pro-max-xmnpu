#!/usr/bin/env python3
"""P1: ONNX Gemm rank-2 materialized A (M>1) host-lowering regression.

Scope: Gemm A rank-2 [M,K] (materialized, M>1) x B const rank-2 [K,N] (transB=0)
or [N,K] (transB=1) -> output rank-2 [M,N], f16, static shape.  Semantics are
strictly ONNX Gemm:  Y = alpha * A' * B' + beta * C, transA only 0.  The rank-2
A materializes to physical [M, Cp] row-major (ready rank2 N=M, Cp=_align(K));
the existing single-image 1x1 conv GEMM reads it as [H=M, W=1, C=Cp], so M rows
are produced by one conv (no new ELF/kernel/runtime, no per-batch copy2d).
alpha is applied on the weights (W_mat scaled before Wconv fill, padding stays
zero); beta*C is a column-broadcast bias added via _bias_broadcast(rows=M).

C support (M>1): omitted, scalar, [N], [1,N] column broadcast (unchanged
_bias_broadcast path), plus full [M,N] matrix C and [M,1] per-row scalar C --
the latter two build a per-row [M,OCp] f16 bias matrix added via tile_add_f16
(same f16 second-rounding semantics as the column path).  Any other
(non-broadcastable) C shape stays fail-closed with a structured diagnostic --
never the legacy silent bias=None that would drop beta*C and yield wrong
numbers.  M==1 keeps the original legacy C-handling byte-identical (Gemm M==1
behaviour unchanged).

Numeric reference is an independent numpy fp64-accumulate Gemm (explicit
row/col/k loops; does not call numpy.matmul), cross-checked against a
numpy-matmul Gemm to validate the reference itself.  Comparison runs through
the lowered legacy xkg IR interpreted by xmnpu_graph_compiler (f16 path).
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


def _ref_gemm2(a, w, c=None, alpha=1.0, beta=1.0, transA=0, transB=0):
    # Y = alpha * A' * B' + beta * C, fp64 accumulation, explicit row/col/k
    # loops (does NOT call numpy.matmul).  transA/transB applied by transposing
    # first so the contraction is always af[m,k]*wf[k,n].
    af = np.asarray(a, dtype=np.float64)
    wf = np.asarray(w, dtype=np.float64)
    if transA:
        af = af.T
    if transB:
        wf = wf.T
    M, K = af.shape
    K2, N = wf.shape
    assert K == K2, (K, K2)
    y = np.zeros((M, N), dtype=np.float64)
    for m in range(M):
        for n in range(N):
            s = 0.0
            for k in range(K):
                s += af[m, k] * wf[k, n]
            y[m, n] = alpha * s
    if c is not None:
        cf = np.asarray(c, dtype=np.float64)
        bc = np.broadcast_to(cf, (M, N))
        y = y + beta * bc
    return y.astype(np.float32)


def _ref_gemm2_np(a, w, c=None, alpha=1.0, beta=1.0, transA=0, transB=0):
    # numpy-matmul Gemm used ONLY to cross-validate _ref_gemm2 (the reference
    # under test never calls matmul).
    x = np.asarray(a, dtype=np.float64)
    y = np.asarray(w, dtype=np.float64)
    if transA:
        x = x.T
    if transB:
        y = y.T
    out = alpha * (x @ y)
    if c is not None:
        out = out + beta * np.broadcast_to(np.asarray(c, dtype=np.float64), out.shape)
    return out.astype(np.float32)


def _run_gemm2(model_path, a):
    # rank-2 Gemm contract: NC logical [M,K] <-> NC physical [M,Cp]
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


def _make_gemm2_model(tmp, *, a_shape, w, c=None, name="g.onnx",
                      alpha=1.0, beta=1.0, transA=0, transB=0):
    M, K = a_shape  # transA=0
    if transB:
        N = int(w.shape[0])   # B is [N,K]
    else:
        N = int(w.shape[1])   # B is [K,N]
    attrs = {}
    if alpha != 1.0:
        attrs["alpha"] = alpha
    if beta != 1.0:
        attrs["beta"] = beta
    if transA:
        attrs["transA"] = transA
    if transB:
        attrs["transB"] = transB
    inputs = ["a", "w"] + (["c"] if c is not None else [])
    node = helper.make_node("Gemm", inputs, ["y"], **attrs)
    inits = {"w": np.asarray(w, np.float32)}
    if c is not None:
        inits["c"] = np.asarray(c, np.float32)
    return _save_model(
        os.path.join(tmp, name), [node],
        [("a", TensorProto.FLOAT, list(a_shape))],
        [("y", TensorProto.FLOAT, [M, N])],
        inits,
    )


def _make_c(rng, kind, M, N):
    if kind == "omit":
        return None
    if kind == "scalar":
        return np.float32(rng.standard_normal() * 0.1)   # 0-d
    if kind == "vec":
        return (rng.standard_normal((N,)) * 0.1).astype(np.float32)
    if kind == "row1":
        return (rng.standard_normal((1, N)) * 0.1).astype(np.float32)
    if kind == "full":
        return (rng.standard_normal((M, N)) * 0.1).astype(np.float32)
    if kind == "rowm":
        return (rng.standard_normal((M, 1)) * 0.1).astype(np.float32)
    raise ValueError(kind)


def main():
    tmp = tempfile.mkdtemp(prefix="xmnpu_gemm_r2m_")
    rng = np.random.default_rng(0)

    # 0) Reference self-check: explicit-loop fp64 Gemm == numpy-matmul Gemm
    #    (validates the reference itself across transB / alpha / beta / C kinds)
    a0 = rng.standard_normal((3, 5), dtype=np.float32)
    w0 = rng.standard_normal((5, 4), dtype=np.float32)
    c0 = (rng.standard_normal((4,)) * 0.1).astype(np.float32)
    c_full = (rng.standard_normal((3, 4)) * 0.1).astype(np.float32)
    c_rowm = (rng.standard_normal((3, 1)) * 0.1).astype(np.float32)
    ok_ref = True
    for (tb, al, be, cc) in [(0, 1.0, 1.0, None), (0, 0.5, 2.0, c0),
                             (1, 2.0, 1.0, np.float32(0.3)), (1, 0.5, 2.0, c0),
                             (0, 1.0, 1.0, c_full), (1, 0.5, 2.0, c_rowm)]:
        w_in = w0.T if tb else w0
        r = _ref_gemm2(a0, w_in, cc, alpha=al, beta=be, transB=tb)
        rn = _ref_gemm2_np(a0, w_in, cc, alpha=al, beta=be, transB=tb)
        if float(np.max(np.abs(r - rn))) >= 1e-5:
            ok_ref = False
    check("ref self-check explicit-loop Gemm == numpy-matmul Gemm", ok_ref,
          "explicit-loop ref diverges from numpy ref")

    # Positive Gemm rank-2 M>1: (M, K, N, transB, alpha, beta, c_kind)
    # covering M=2/3/4/5, aligned/unaligned K and N, transB=0/1,
    # alpha/beta in {1/1, 0.5/2, 2/1}, C in {omit, scalar, [N], [1,N],
    # full [M,N], [M,1] row broadcast}.
    cases = [
        (2, 3, 4, 0, 1.0, 1.0, "omit"),    # basic small, no C
        (3, 3, 4, 0, 1.0, 1.0, "vec"),     # M=3, [N] column bias
        (4, 5, 6, 0, 0.5, 2.0, "scalar"),  # M=4 unaligned, alpha/beta, scalar C
        (5, 4, 3, 0, 2.0, 1.0, "vec"),     # M=5 odd/prime dims, alpha=2 beta=1
        (2, 16, 16, 0, 1.0, 1.0, "vec"),   # channel-aligned K=16 N=16 (no pad)
        (3, 8, 6, 1, 0.5, 2.0, "row1"),    # transB=1, M=3, [1,N] bias
        (4, 7, 5, 1, 2.0, 1.0, "vec"),     # transB=1 unaligned K=7 N=5
        (5, 16, 8, 0, 1.0, 1.0, "omit"),   # M=5 K=16 aligned, no C
        (2, 4, 4, 1, 0.5, 2.0, "scalar"),  # transB=1 scalar C
        (3, 6, 4, 0, 2.0, 1.0, "row1"),    # M=3 [1,N] bias, alpha=2 beta=1
        # full [M,N] matrix C and [M,1] row-broadcast C (per-row bias path):
        (2, 3, 4, 0, 1.0, 1.0, "full"),     # full C basic, M=2 unaligned
        (3, 4, 5, 0, 0.5, 2.0, "full"),     # full C, alpha/beta combo
        (5, 4, 3, 0, 2.0, 1.0, "full"),     # full C, M=5 odd dims, alpha=2
        (3, 3, 4, 1, 0.5, 2.0, "full"),     # full C transB=1
        (4, 7, 5, 0, 1.0, 1.0, "full"),     # full C unaligned K=7 N=5
        (2, 5, 6, 0, 1.0, 1.0, "rowm"),     # [M,1] row bias basic
        (3, 5, 4, 1, 2.0, 1.0, "rowm"),     # [M,1] row bias transB=1 alpha=2
        (5, 16, 8, 0, 0.5, 2.0, "rowm"),    # [M,1] row bias K=16 aligned
    ]
    worst = 0.0
    for i, (M, K, N, tb, al, be, ck) in enumerate(cases):
        a = rng.standard_normal((M, K), dtype=np.float32)
        w = rng.standard_normal((N, K) if tb else (K, N), dtype=np.float32)
        c = _make_c(rng, ck, M, N)
        p = _make_gemm2_model(tmp, a_shape=(M, K), w=w, c=c,
                              name="gr2m_%d.onnx" % i, alpha=al, beta=be, transB=tb)
        got, res, inp, out_ent = _run_gemm2(p, a)
        # w is already in stored form ([N,K] for transB=1, [K,N] for transB=0);
        # _ref_gemm2 applies transB internally, so pass it un-transposed.
        ref = _ref_gemm2(a, w, c, alpha=al, beta=be, transB=tb)
        err = float(np.max(np.abs(got - ref)))
        worst = max(worst, err)
        check("gemm_r2m M=%d K=%d N=%d transB=%d a=%g b=%g C=%s shape/layout"
              % (M, K, N, tb, al, be, ck),
              list(got.shape) == [M, N] and inp["logical_layout"] == "NC"
              and out_ent["physical_layout"] == "NC"
              and res.stats.get("gemm_fused_conv", 0) >= 1,
              "got=%s inp=%s out=%s stats=%s" % (got.shape, inp, out_ent, res.stats))
        check("gemm_r2m M=%d K=%d N=%d transB=%d a=%g b=%g C=%s numeric (max_abs=%.4g)"
              % (M, K, N, tb, al, be, ck, err),
              err <= ATOL, "max_abs=%g atol=%g" % (err, ATOL))

    print("  [info] worst max_abs over positive cases = %.4g (atol=%g)" % (worst, ATOL))

    # Negative 1: C not broadcastable to the output (e.g. [2,4] vs [3,5]) is
    # fail-closed at the importer.  Full [M,N] matrix C and [M,1] row-broadcast
    # C are now supported for M>1 (positive cases above); only non-
    # broadcastable C shapes remain rejected -- and never the legacy silent
    # bias=None that would drop beta*C and yield wrong numbers.
    M, K, N = 3, 4, 5
    cbad = (rng.standard_normal((M - 1, N - 1)) * 0.1).astype(np.float32)  # [2,4] vs out [3,5]
    p = _make_gemm2_model(tmp, a_shape=(M, K), w=rng.standard_normal((K, N), dtype=np.float32),
                          c=cbad, name="gcb.onnx")
    try:
        import_onnx(p, fold_constants=True, verify=True)
        check("gemm_r2m C not broadcastable rejected", False, "no exception")
    except XmnpuError as e:
        check("gemm_r2m C not broadcastable rejected (importer E_SHAPE_INFER)",
              e.code == "E_SHAPE_INFER" and "broadcastable" in str(e),
              "code=%s msg=%s" % (e.code, e))

    # Negative 2: non-constant B (graph input) fail-closed
    p = _save_model(os.path.join(tmp, "gnc.onnx"),
                    [helper.make_node("Gemm", ["a", "w"], ["y"])],
                    [("a", TensorProto.FLOAT, [3, 3]), ("w", TensorProto.FLOAT, [3, 4])],
                    [("y", TensorProto.FLOAT, [3, 4])], {})
    try:
        L.lower_graph(import_onnx(p), precision="f16")
        check("gemm_r2m non-const B rejected", False, "no exception")
    except XmnpuError as e:
        check("gemm_r2m non-const B rejected E_LOWERING",
              e.code == "E_LOWERING" and "constant initializer" in str(e),
              "code=%s msg=%s" % (e.code, e))

    # Negative 3: B rank-3 fail-closed (importer requires 2-D Gemm operands)
    p = _save_model(os.path.join(tmp, "gb3.onnx"),
                    [helper.make_node("Gemm", ["a", "w"], ["y"])],
                    [("a", TensorProto.FLOAT, [3, 3])],
                    [("y", TensorProto.FLOAT, [3, 4])],
                    {"w": rng.standard_normal((2, 3, 4), dtype=np.float32)})
    try:
        import_onnx(p, fold_constants=True, verify=True)
        check("gemm_r2m B rank-3 rejected", False, "no exception")
    except XmnpuError as e:
        check("gemm_r2m B rank-3 rejected (structured E_SHAPE_INFER)",
              e.code == "E_SHAPE_INFER" and "2-D" in str(e),
              "code=%s msg=%s" % (e.code, e))

    # Negative 4: transA=1 fail-closed (lowering rejects)
    p = _make_gemm2_model(tmp, a_shape=(3, 3), w=rng.standard_normal((3, 4), dtype=np.float32),
                          name="gta.onnx", transA=1)
    try:
        L.lower_graph(import_onnx(p, fold_constants=True, verify=True), precision="f16")
        check("gemm_r2m transA=1 rejected", False, "no exception")
    except XmnpuError as e:
        check("gemm_r2m transA=1 rejected E_LOWERING",
              e.code == "E_LOWERING" and "transA=1" in str(e),
              "code=%s msg=%s" % (e.code, e))

    # Negative 5: A rank-3 (batched-like, non-flatten) fail-closed (importer)
    p = _save_model(os.path.join(tmp, "ga3.onnx"),
                    [helper.make_node("Gemm", ["a", "w"], ["y"])],
                    [("a", TensorProto.FLOAT, [2, 3, 3])],
                    [("y", TensorProto.FLOAT, [2, 3, 4])],
                    {"w": rng.standard_normal((3, 4), dtype=np.float32)})
    try:
        import_onnx(p, fold_constants=True, verify=True)
        check("gemm_r2m A rank-3 rejected", False, "no exception")
    except XmnpuError as e:
        check("gemm_r2m A rank-3 rejected (structured E_SHAPE_INFER)",
              e.code == "E_SHAPE_INFER" and "2-D" in str(e),
              "code=%s msg=%s" % (e.code, e))

    # Negative 6: A rank-4 (rank>2) fail-closed (importer)
    p = _save_model(os.path.join(tmp, "ga4.onnx"),
                    [helper.make_node("Gemm", ["a", "w"], ["y"])],
                    [("a", TensorProto.FLOAT, [2, 2, 2, 3])],
                    [("y", TensorProto.FLOAT, [2, 2, 2, 4])],
                    {"w": rng.standard_normal((3, 4), dtype=np.float32)})
    try:
        import_onnx(p, fold_constants=True, verify=True)
        check("gemm_r2m A rank-4 rejected", False, "no exception")
    except XmnpuError as e:
        check("gemm_r2m A rank-4 rejected (structured E_SHAPE_INFER)",
              e.code == "E_SHAPE_INFER" and "2-D" in str(e),
              "code=%s msg=%s" % (e.code, e))

    # Negative 7: K mismatch (shape error) fail-closed (importer)
    p = _save_model(os.path.join(tmp, "gkm.onnx"),
                    [helper.make_node("Gemm", ["a", "w"], ["y"])],
                    [("a", TensorProto.FLOAT, [3, 3])],
                    [("y", TensorProto.FLOAT, [3, 4])],
                    {"w": rng.standard_normal((4, 4), dtype=np.float32)})
    try:
        import_onnx(p, fold_constants=True, verify=True)
        check("gemm_r2m K mismatch rejected", False, "no exception")
    except XmnpuError as e:
        check("gemm_r2m K mismatch rejected (structured E_SHAPE_INFER)",
              e.code == "E_SHAPE_INFER" and ("inner" in str(e) or "shape" in str(e).lower()),
              "code=%s msg=%s" % (e.code, e))

    # Regression: Gemm rank-2 M==1 still lowers + numeric (bias/alpha/beta unchanged)
    a = rng.standard_normal((1, 3), dtype=np.float32)
    w = rng.standard_normal((3, 4), dtype=np.float32)
    c = (rng.standard_normal((4,)) * 0.1).astype(np.float32)
    p = _make_gemm2_model(tmp, a_shape=(1, 3), w=w, c=c, name="gm1.onnx", alpha=0.5, beta=2.0)
    try:
        got, _, _, _ = _run_gemm2(p, a)
        ref = _ref_gemm2(a, w, c, alpha=0.5, beta=2.0)
        err = float(np.max(np.abs(got - ref)))
        check("gemm rank-2 M=1 regression numeric (max_abs=%.4g)" % err,
              list(got.shape) == [1, 4] and err <= ATOL,
              "got=%s max_abs=%g" % (got.shape, err))
    except XmnpuError as e:
        check("gemm rank-2 M=1 regression", False,
              "unexpected XmnpuError code=%s msg=%s" % (e.code, e))

    # Regression: Gemm rank-2 M==1 no-C still lowers + numeric (== MatMul path)
    a = rng.standard_normal((1, 3), dtype=np.float32)
    w = rng.standard_normal((3, 4), dtype=np.float32)
    p = _make_gemm2_model(tmp, a_shape=(1, 3), w=w, name="gm1n.onnx")
    try:
        got, _, _, _ = _run_gemm2(p, a)
        ref = _ref_gemm2(a, w, None)
        err = float(np.max(np.abs(got - ref)))
        check("gemm rank-2 M=1 no-C regression numeric (max_abs=%.4g)" % err,
              list(got.shape) == [1, 4] and err <= ATOL,
              "got=%s max_abs=%g" % (got.shape, err))
    except XmnpuError as e:
        check("gemm rank-2 M=1 no-C regression", False,
              "unexpected XmnpuError code=%s msg=%s" % (e.code, e))

    print("\nRESULT: %d passed, %d failed" % (PASS, FAIL))
    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
