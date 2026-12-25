#!/usr/bin/env python3
"""P1: ONNX MatMul batched (rank-3 A) host-lowering regression.

Scope: MatMul A rank-3 [B,M,K] x B const rank-2 [K,N] (shared weights) or
rank-3 [B,K,N] (per-batch weights) -> output rank-3 [B,M,N], f16, static shape.
Lowering decomposes per batch (copy2d extract -> single-image 1x1 conv GEMM on
the lifted H=M, W=1 geometry -> copy2d assemble) on the linear NLC [B,M,Cp]
physical layout, so no new ELF/kernel/runtime and no rank-2 MatMul/Gemm behavior
change.  B must be a constant initializer; B batch mismatch (rank-3 B batch dim
!= A batch dim), A rank>3, and batched Gemm stay fail-closed with structured
diagnostics.

Numeric reference is an independent numpy fp64-accumulate MatMul (explicit
batch/row/col/k loops); comparison is run through the lowered legacy xkg IR
interpreted by xmnpu_graph_compiler (f16 path).  Tolerance accounts for f16
rounding of the operand and the accumulated result (atol 2e-2, rtol 2e-2),
matching the conv1d/conv2d batch suites; K is kept modest so f16 accumulation
error stays well inside that bound (actual max errors are printed).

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


def _ref_matmul(a, w):
    # a [B,M,K], w [K,N] -> [B,M,N] fp32.  Independent explicit-loop reference
    # with fp64 accumulation (does not call numpy.matmul).
    B, M, K = a.shape
    K2, N = w.shape
    assert K == K2, (K, K2)
    af = np.asarray(a, dtype=np.float64)
    wf = np.asarray(w, dtype=np.float64)
    y = np.zeros((B, M, N), dtype=np.float64)
    for b in range(B):
        for m in range(M):
            for n in range(N):
                s = 0.0
                for k in range(K):
                    s += af[b, m, k] * wf[k, n]
                y[b, m, n] = s
    return y.astype(np.float32)


def _run_matmul(model_path, a):
    # Batched MatMul contract: linear logical [B,M,K] <-> linear physical
    # [B,M,Cp] (channel-padded, no transpose).
    g = import_onnx(model_path, fold_constants=True, verify=True)
    res = L.lower_graph(g, precision="f16")
    inp = res.io_layout["inputs"]["a"]
    out_ent = list(res.io_layout["outputs"].values())[0]
    in_buf = inp["buffer"]
    out_buf = out_ent["buffer"]
    assert inp["logical_layout"] == "linear", inp["logical_layout"]
    assert inp["physical_layout"] == "linear", inp["physical_layout"]
    assert out_ent["logical_layout"] == "linear", out_ent["logical_layout"]
    assert out_ent["physical_layout"] == "linear", out_ent["physical_layout"]
    B, M, K = [int(d) for d in inp["logical_shape"]]
    Cp = int(inp["channel_pad"])
    phys = np.zeros((B, M, Cp), dtype=np.float16)
    phys[:, :, :K] = np.asarray(a, dtype=np.float16)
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


def _make_matmul_model(tmp, *, a_shape, w, name="m.onnx"):
    B, M, K = a_shape
    K2, N = w.shape
    node = helper.make_node("MatMul", ["a", "w"], ["y"])
    return _save_model(
        os.path.join(tmp, name), [node],
        [("a", TensorProto.FLOAT, [B, M, K])],
        [("y", TensorProto.FLOAT, [B, M, N])],
        {"w": np.asarray(w, np.float32)},
    )


def main():
    tmp = tempfile.mkdtemp(prefix="xmnpu_matmul_batch_")
    rng = np.random.default_rng(0)

    # 1) B=2 basic M=2 K=3 N=4
    a = rng.standard_normal((2, 2, 3), dtype=np.float32)
    w = rng.standard_normal((3, 4), dtype=np.float32)
    p = _make_matmul_model(tmp, a_shape=a.shape, w=w)
    got, res, inp, out_ent = _run_matmul(p, a)
    ref = _ref_matmul(a, w)
    err = float(np.max(np.abs(got - ref)))
    check("matmul_batch B=2 basic shape/layout",
          list(got.shape) == [2, 2, 4] and inp["logical_layout"] == "linear"
          and out_ent["physical_layout"] == "linear",
          "got=%s inp=%s out=%s" % (got.shape, inp, out_ent))
    check("matmul_batch B=2 basic numeric (max_abs=%.4g)" % err, err <= ATOL, "max_abs=%g" % err)

    # 2) B=3 (batch dim scales beyond 2)
    a = rng.standard_normal((3, 2, 3), dtype=np.float32)
    w = rng.standard_normal((3, 4), dtype=np.float32)
    p = _make_matmul_model(tmp, a_shape=a.shape, w=w, name="m3.onnx")
    got, _, _, _ = _run_matmul(p, a)
    ref = _ref_matmul(a, w)
    err = float(np.max(np.abs(got - ref)))
    check("matmul_batch B=3 shape", list(got.shape) == list(ref.shape), "got=%s ref=%s" % (got.shape, ref.shape))
    check("matmul_batch B=3 numeric (max_abs=%.4g)" % err, err <= ATOL, "max_abs=%g" % err)

    # 3) B=2 M=1 (per-batch vector row)
    a = rng.standard_normal((2, 1, 3), dtype=np.float32)
    w = rng.standard_normal((3, 4), dtype=np.float32)
    p = _make_matmul_model(tmp, a_shape=a.shape, w=w, name="mm1.onnx")
    got, _, _, _ = _run_matmul(p, a)
    ref = _ref_matmul(a, w)
    err = float(np.max(np.abs(got - ref)))
    check("matmul_batch B=2 M=1 shape", list(got.shape) == list(ref.shape), "got=%s ref=%s" % (got.shape, ref.shape))
    check("matmul_batch B=2 M=1 numeric (max_abs=%.4g)" % err, err <= ATOL, "max_abs=%g" % err)

    # 4) B=2 M=4 K=8 N=6 (larger K exercises f16 accumulation)
    a = rng.standard_normal((2, 4, 8), dtype=np.float32)
    w = rng.standard_normal((8, 6), dtype=np.float32)
    p = _make_matmul_model(tmp, a_shape=a.shape, w=w, name="mk8.onnx")
    got, _, _, _ = _run_matmul(p, a)
    ref = _ref_matmul(a, w)
    err = float(np.max(np.abs(got - ref)))
    check("matmul_batch B=2 M=4 K=8 N=6 shape", list(got.shape) == list(ref.shape), "got=%s ref=%s" % (got.shape, ref.shape))
    check("matmul_batch B=2 M=4 K=8 N=6 numeric (max_abs=%.4g)" % err, err <= ATOL, "max_abs=%g" % err)

    # 5) B=1 sanity — single batch through the batched path
    a = rng.standard_normal((1, 2, 3), dtype=np.float32)
    w = rng.standard_normal((3, 4), dtype=np.float32)
    p = _make_matmul_model(tmp, a_shape=a.shape, w=w, name="mb1.onnx")
    got, _, _, _ = _run_matmul(p, a)
    ref = _ref_matmul(a, w)
    err = float(np.max(np.abs(got - ref)))
    check("matmul_batch B=1 sanity numeric (max_abs=%.4g)" % err, err <= ATOL, "max_abs=%g" % err)

    # 6) B=3 M=5 K=4 N=3 (odd/prime dims, padding-heavy)
    a = rng.standard_normal((3, 5, 4), dtype=np.float32)
    w = rng.standard_normal((4, 3), dtype=np.float32)
    p = _make_matmul_model(tmp, a_shape=a.shape, w=w, name="modd.onnx")
    got, _, _, _ = _run_matmul(p, a)
    ref = _ref_matmul(a, w)
    err = float(np.max(np.abs(got - ref)))
    check("matmul_batch B=3 M=5 K=4 N=3 shape", list(got.shape) == list(ref.shape), "got=%s ref=%s" % (got.shape, ref.shape))
    check("matmul_batch B=3 M=5 K=4 N=3 numeric (max_abs=%.4g)" % err, err <= ATOL, "max_abs=%g" % err)

    # 7) B=2 K=16 N=16 (channel-aligned, no padding)
    a = rng.standard_normal((2, 2, 16), dtype=np.float32)
    w = rng.standard_normal((16, 16), dtype=np.float32)
    p = _make_matmul_model(tmp, a_shape=a.shape, w=w, name="mk16.onnx")
    got, _, _, _ = _run_matmul(p, a)
    ref = _ref_matmul(a, w)
    err = float(np.max(np.abs(got - ref)))
    check("matmul_batch B=2 K=16 N=16 shape", list(got.shape) == list(ref.shape), "got=%s ref=%s" % (got.shape, ref.shape))
    check("matmul_batch B=2 K=16 N=16 numeric (max_abs=%.4g)" % err, err <= ATOL, "max_abs=%g" % err)

    # 8) Negative: non-constant B (graph input) fail-closed
    try:
        node = helper.make_node("MatMul", ["a", "w"], ["y"])
        p = _save_model(os.path.join(tmp, "nonconst.onnx"), [node],
                        [("a", TensorProto.FLOAT, [2, 2, 3]), ("w", TensorProto.FLOAT, [3, 4])],
                        [("y", TensorProto.FLOAT, [2, 2, 4])], {})
        gg = import_onnx(p)
        L.lower_graph(gg, precision="f16")
        check("matmul_batch non-const B rejected", False, "no exception")
    except XmnpuError as e:
        check("matmul_batch non-const B rejected E_LOWERING",
              e.code == "E_LOWERING" and "constant initializer" in str(e),
              "code=%s msg=%s" % (e.code, e))

    # 9) Negative: batched Gemm fail-closed (importer requires 2-D Gemm operands)
    try:
        node = helper.make_node("Gemm", ["a", "w"], ["y"], transB=0)
        p = _save_model(os.path.join(tmp, "gemm3.onnx"), [node],
                        [("a", TensorProto.FLOAT, [2, 2, 3])],
                        [("y", TensorProto.FLOAT, [2, 2, 4])],
                        {"w": rng.standard_normal((3, 4), dtype=np.float32)})
        gg = import_onnx(p)
        L.lower_graph(gg, precision="f16")
        check("matmul_batch gemm rank3 rejected", False, "no exception")
    except XmnpuError as e:
        check("matmul_batch gemm rank3 rejected E_SHAPE_INFER",
              e.code == "E_SHAPE_INFER" and "Gemm" in str(e),
              "code=%s msg=%s" % (e.code, e))

    # 10) B rank-3 [B,K,N] per-batch weights is now SUPPORTED (previously
    # fail-closed; the batched path lowers each batch with its own transposed
    # weight constant buffer).  Verify it lowers and matches the fp64 reference.
    try:
        a = rng.standard_normal((2, 2, 3), dtype=np.float32)
        w = rng.standard_normal((2, 3, 4), dtype=np.float32)
        node = helper.make_node("MatMul", ["a", "w"], ["y"])
        p = _save_model(os.path.join(tmp, "brank3.onnx"), [node],
                        [("a", TensorProto.FLOAT, [2, 2, 3])],
                        [("y", TensorProto.FLOAT, [2, 2, 4])],
                        {"w": np.asarray(w, np.float32)})
        got, _, _, _ = _run_matmul(p, a)
        af = np.asarray(a, dtype=np.float64)
        wf = np.asarray(w, dtype=np.float64)
        ref = np.zeros((2, 2, 4), dtype=np.float64)
        for b in range(2):
            for m in range(2):
                for n in range(4):
                    s = 0.0
                    for k in range(3):
                        s += af[b, m, k] * wf[b, k, n]
                    ref[b, m, n] = s
        ref = ref.astype(np.float32)
        err = float(np.max(np.abs(got - ref)))
        check("matmul_batch B rank-3 supported numeric (max_abs=%.4g)" % err,
              list(got.shape) == [2, 2, 4] and err <= ATOL,
              "got=%s max_abs=%g" % (got.shape, err))
    except XmnpuError as e:
        check("matmul_batch B rank-3 supported", False,
              "unexpected XmnpuError code=%s msg=%s" % (e.code, e))

    # 11) Negative: A rank-4 fail-closed (rank>3 unsupported)
    try:
        node = helper.make_node("MatMul", ["a", "w"], ["y"])
        p = _save_model(os.path.join(tmp, "arank4.onnx"), [node],
                        [("a", TensorProto.FLOAT, [2, 2, 2, 3])],
                        [("y", TensorProto.FLOAT, [2, 2, 2, 4])],
                        {"w": rng.standard_normal((3, 4), dtype=np.float32)})
        gg = import_onnx(p)
        L.lower_graph(gg, precision="f16")
        check("matmul_batch A rank-4 rejected", False, "no exception")
    except XmnpuError as e:
        check("matmul_batch A rank-4 rejected E_LOWERING",
              e.code == "E_LOWERING" and "rank-4" in str(e),
              "code=%s msg=%s" % (e.code, e))

    # 12) Regression: rank-2 MatMul M=1 still lowers (existing behavior)
    a = rng.standard_normal((1, 3), dtype=np.float32)
    w = rng.standard_normal((3, 4), dtype=np.float32)
    node = helper.make_node("MatMul", ["a", "w"], ["y"])
    p = _save_model(os.path.join(tmp, "r2m1.onnx"), [node],
                    [("a", TensorProto.FLOAT, [1, 3])],
                    [("y", TensorProto.FLOAT, [1, 4])],
                    {"w": np.asarray(w, np.float32)})
    try:
        gg = import_onnx(p)
        res = L.lower_graph(gg, precision="f16")
        inp = res.io_layout["inputs"]["a"]
        out_ent = list(res.io_layout["outputs"].values())[0]
        in_buf = inp["buffer"]
        out_buf = out_ent["buffer"]
        Cp = int(inp["channel_pad"])
        phys = np.zeros((1, Cp), dtype=np.float16)
        phys[0, :3] = np.asarray(a, dtype=np.float16)
        ir = copy.deepcopy(res.legacy_ir)
        for it in ir["inputs"]:
            if it["name"] == in_buf:
                it["init"] = "hex:" + phys.tobytes().hex()
        comp = GC.compile_graph(ir)
        env = GC.interpret(ir, comp)
        ob = env[out_buf]
        out_arr = np.frombuffer(ob, dtype=np.float16).astype(np.float32)
        CpO = int(out_ent["channel_pad"])
        got = out_arr[:1 * CpO].reshape(1, CpO)[:, :4]
        ref = (a.astype(np.float64) @ w.astype(np.float64)).astype(np.float32)
        err = float(np.max(np.abs(got - ref)))
        check("matmul rank-2 M=1 regression numeric (max_abs=%.4g)" % err,
              list(got.shape) == [1, 4] and err <= ATOL,
              "got=%s max_abs=%g" % (got.shape, err))
    except XmnpuError as e:
        check("matmul rank-2 M=1 regression", False, "unexpected XmnpuError code=%s msg=%s" % (e.code, e))

    # 13) rank-2 MatMul M>1 is now SUPPORTED (previously fail-closed; the
    # rank-2 M>1 extension lowers it as a per-row 1x1 conv GEMM).  Verify it
    # lowers and matches the fp64 reference.  Full rank-2 M>1 coverage lives in
    # test_xmnpu_onnx_matmul_rank2_m.py.
    try:
        a = rng.standard_normal((3, 3), dtype=np.float32)
        w = rng.standard_normal((3, 4), dtype=np.float32)
        node = helper.make_node("MatMul", ["a", "w"], ["y"])
        p = _save_model(os.path.join(tmp, "r2m3.onnx"), [node],
                        [("a", TensorProto.FLOAT, [3, 3])],
                        [("y", TensorProto.FLOAT, [3, 4])],
                        {"w": np.asarray(w, np.float32)})
        gg = import_onnx(p, fold_constants=True, verify=True)
        res = L.lower_graph(gg, precision="f16")
        inp = res.io_layout["inputs"]["a"]
        out_ent = list(res.io_layout["outputs"].values())[0]
        assert inp["logical_layout"] == "NC", inp["logical_layout"]
        M, K = [int(d) for d in inp["logical_shape"]]
        Cp = int(inp["channel_pad"])
        CpO = int(out_ent["channel_pad"])
        phys = np.zeros((M, Cp), dtype=np.float16)
        phys[:, :K] = np.asarray(a, dtype=np.float16)
        ir = copy.deepcopy(res.legacy_ir)
        for it in ir["inputs"]:
            if it["name"] == inp["buffer"]:
                it["init"] = "hex:" + phys.tobytes().hex()
        comp = GC.compile_graph(ir)
        env = GC.interpret(ir, comp)
        ob = env[out_ent["buffer"]]
        arr = np.frombuffer(ob, dtype=np.float16).astype(np.float32)
        got = arr[:M * CpO].reshape(M, CpO)[:, :4]
        ref = _ref_matmul(a.reshape(1, M, K), w).reshape(M, 4)
        err = float(np.max(np.abs(got - ref)))
        check("matmul rank-2 M>1 supported numeric (max_abs=%.4g)" % err,
              list(got.shape) == [3, 4] and err <= ATOL,
              "got=%s max_abs=%g" % (got.shape, err))
    except XmnpuError as e:
        check("matmul rank-2 M>1 supported", False,
              "unexpected XmnpuError code=%s msg=%s" % (e.code, e))

    print("\nRESULT: %d passed, %d failed" % (PASS, FAIL))
    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())