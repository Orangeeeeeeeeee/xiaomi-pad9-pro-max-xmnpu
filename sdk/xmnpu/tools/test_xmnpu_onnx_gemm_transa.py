#!/usr/bin/env python3
"""P1: ONNX Gemm transA=1 常量 A 主机 lowering（物化 A^T，复用 rank-2 Gemm 路径）。

范围：Gemm transA=1 且 A 为常量 [K,M]（initializer / Constant 节点 / 常量折叠子图）
× B 常量 rank-2 [K,N]（transB=0）或 [N,K]（transB=1）→ 输出 rank-2 [M,N]，f16，
静态 shape。常量 A 被转置物化为物理 NLC [M, Cp=_align(K)] f16（通道零填充），随后
复用现有 rank-2 Gemm 1x1-conv GEMM 路径——不引入新 kernel/ELF/ABI，不触设备路径。
alpha 作用在权重上（alpha*(A^T@B') == A^T@(alpha*B')，与 transA=0 路径 f16 舍入一致），
beta*C 的 bias 支持与 transA=0 完全相同。

动态 A + transA=1 保持 fail-closed（结构化 E_LOWERING + hint）；transA 只接受 0/1
（importer E_ATTR_VALUE；lowering _attr_bool01 防御）；B 必须常量 rank-2；C 支持矩阵
与 transA=0 对齐（M==1：仅列 bias [N]/[1,N]，scalar 拒绝；M>1：scalar/[N]/[1,N]/
[M,N]/[M,1]）。transA=0 与 MatMul 路径字节级不变（回归：gemm_rank2_m / matmul_rank2_m /
matmul_batch / lowering / ir）。

数值参考：独立 numpy fp64 累加 Gemm（显式 row/col/k 循环，不调用 numpy.matmul），
并与 numpy-matmul Gemm 及 onnx.reference.ReferenceEvaluator 交叉验证参考自身。对比经
lowered legacy xkg IR 由 xmnpu_graph_compiler 解释（f16 路径）。容差 atol/rtol 2e-2
（f16 操作数 + 累加舍入；实际最大误差打印且远小于界）。

仅主机/离线：不触设备/adb/su/NPU；不改 guard/preflight/ELF/内核库/plan ABI。
"""
from __future__ import annotations

import copy
import os
import sys
import tempfile
import types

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


def _save_model(path, nodes, inputs, outputs, inits, opset=13, do_check=True):
    graph = helper.make_graph(
        nodes, "g",
        [helper.make_tensor_value_info(n, dt, shp) for n, dt, shp in inputs],
        [helper.make_tensor_value_info(n, dt, shp) for n, dt, shp in outputs],
        [numpy_helper.from_array(np.asarray(arr), name=nm) for nm, arr in inits.items()],
    )
    m = helper.make_model(graph, opset_imports=[helper.make_opsetid("", opset)])
    m.ir_version = 8
    if do_check:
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


def _ref_gemm2_refeval(model_path):
    # onnx.reference.ReferenceEvaluator cross-check of ONNX Gemm transA=1 semantics.
    from onnx.reference import ReferenceEvaluator
    m = onnx.load(model_path)
    ref = ReferenceEvaluator(m)
    out = ref.run(["y"], {})  # no graph inputs; initializers bound from the model
    if isinstance(out, dict):
        out = out["y"]
    else:
        out = out[0]
    return np.asarray(out, dtype=np.float32)


def _run_const_a(model_path, fold_constants=False, fold_max_elems=None):
    # Constant-A Gemm: no graph inputs; interpret and read the output buffer.
    kw = {"fold_constants": fold_constants, "verify": True}
    if fold_max_elems is not None:
        kw["fold_max_elems"] = fold_max_elems
    g = import_onnx(model_path, **kw)
    res = L.lower_graph(g, precision="f16")
    out_ent = list(res.io_layout["outputs"].values())[0]
    assert out_ent["logical_layout"] == "NC", out_ent["logical_layout"]
    assert out_ent["physical_layout"] == "NC", out_ent["physical_layout"]
    ir = copy.deepcopy(res.legacy_ir)
    comp = GC.compile_graph(ir)
    env = GC.interpret(ir, comp)
    ob = env[out_ent["buffer"]]
    out_arr = np.frombuffer(ob, dtype=np.float16).astype(np.float32)
    Mo, No = [int(d) for d in out_ent["logical_shape"]]
    CpO = int(out_ent["channel_pad"])
    out_nc = out_arr[:Mo * CpO].reshape(Mo, CpO)[:, :No]
    return out_nc, res, out_ent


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


def _make_transa_model(tmp, *, a, w, c=None, name="gta.onnx", alpha=1.0, beta=1.0,
                       transB=0, a_source="init"):
    # a is the CONSTANT A in stored form [K, M] (transA=1).  w is [N, K] if
    # transB else [K, N].  a_source selects how A becomes a constant:
    #   "init"       -> A is an initializer (graph has no graph inputs)
    #   "const_node" -> A comes from a Constant node (always const, fold-independent)
    #   "folded"     -> A = Add(c1, c2) constant-folded subgraph (needs fold budget)
    K, M = [int(d) for d in np.asarray(a).shape]
    N = int(np.asarray(w).shape[0]) if transB else int(np.asarray(w).shape[1])
    attrs = {"transA": 1}
    if transB:
        attrs["transB"] = transB
    if alpha != 1.0:
        attrs["alpha"] = alpha
    if beta != 1.0:
        attrs["beta"] = beta
    inits = {"w": np.asarray(w, np.float32)}
    if c is not None:
        inits["c"] = np.asarray(c, np.float32)
    nodes = []
    gemm_inputs = ["A", "w"] + (["c"] if c is not None else [])
    if a_source == "init":
        inits["A"] = np.asarray(a, np.float32)
    elif a_source == "const_node":
        nodes.append(helper.make_node(
            "Constant", [], ["A"],
            value=numpy_helper.from_array(np.asarray(a, np.float32))))
    elif a_source == "folded":
        # c1 + c2 == a exactly in fp32 (0.5*x is exact, sum is exact)
        half = (np.asarray(a, np.float32) * np.float32(0.5))
        inits["c1"] = half
        inits["c2"] = half
        nodes.append(helper.make_node("Add", ["c1", "c2"], ["A"]))
    else:
        raise ValueError(a_source)
    nodes.append(helper.make_node("Gemm", gemm_inputs, ["y"], **attrs))
    return _save_model(
        os.path.join(tmp, name), nodes,
        [], [("y", TensorProto.FLOAT, [M, N])], inits,
    )


def main():
    tmp = tempfile.mkdtemp(prefix="xmnpu_gemm_transa_")
    rng = np.random.default_rng(0)

    # 0) Reference self-check: explicit-loop fp64 == numpy-matmul == ReferenceEvaluator
    #    for transA=1 across transB / alpha / beta / C kinds.
    A0 = rng.standard_normal((3, 5), dtype=np.float32)   # [K=3, M=5], transA=1
    N0 = 4
    combos = [
        (0, 1.0, 1.0, None),
        (0, 0.5, 2.0, (rng.standard_normal((N0,)) * 0.1).astype(np.float32)),
        (1, 2.0, 1.0, np.float32(0.3)),
        (1, 0.5, 2.0, (rng.standard_normal((5, N0)) * 0.1).astype(np.float32)),
        (0, 1.0, 1.0, (rng.standard_normal((5, N0)) * 0.1).astype(np.float32)),
    ]
    ok_ref = True
    worst_np = 0.0
    worst_refe = 0.0
    for i, (tb, al, be, cc) in enumerate(combos):
        w0 = rng.standard_normal((N0, 3) if tb else (3, N0), dtype=np.float32)
        p = _make_transa_model(tmp, a=A0, w=w0, c=cc, name="sc%d.onnx" % i,
                               alpha=al, beta=be, transB=tb, a_source="init")
        ref = _ref_gemm2(A0, w0, cc, alpha=al, beta=be, transA=1, transB=tb)
        refn = _ref_gemm2_np(A0, w0, cc, alpha=al, beta=be, transA=1, transB=tb)
        refe = _ref_gemm2_refeval(p)
        e_np = float(np.max(np.abs(ref.astype(np.float64) - refn.astype(np.float64))))
        e_re = float(np.max(np.abs(refe.astype(np.float64) - ref.astype(np.float64))))
        worst_np = max(worst_np, e_np)
        worst_refe = max(worst_refe, e_re)
        if e_np >= 1e-5 or e_re >= 1e-3:
            ok_ref = False
    check("ref self-check explicit-loop Gemm(transA=1) == numpy == ReferenceEvaluator",
          ok_ref, "worst_np=%.4g worst_refe=%.4g" % (worst_np, worst_refe))
    print("  [info] self-check worst: numpy=%.4g refeval=%.4g" % (worst_np, worst_refe))

    # Positive Gemm transA=1 rank-2: (M, K, N, transB, alpha, beta, c_kind, a_source)
    # covering M=1/2/3/4/5, aligned/unaligned K and N, K=1/N=1 edges, transB=0/1,
    # alpha/beta in {1/1, 0.5/2, 2/1}, C in {omit, scalar, [N], [1,N], full [M,N],
    # [M,1] row broadcast}, and A in {initializer, Constant node, folded subgraph}.
    cases = [
        (1, 3, 4, 0, 1.0, 1.0, "omit", "init"),       # M=1 basic
        (1, 3, 4, 0, 0.5, 2.0, "vec", "init"),        # M=1 alpha/beta + [N] bias
        (1, 5, 3, 1, 1.0, 1.0, "omit", "init"),       # M=1 transB=1
        (1, 4, 5, 0, 1.0, 1.0, "full", "init"),       # M=1 full C [1,N]
        (2, 3, 4, 0, 1.0, 1.0, "omit", "init"),       # M=2 basic
        (3, 3, 4, 0, 1.0, 1.0, "vec", "init"),        # M=3 [N] column bias
        (4, 5, 6, 0, 0.5, 2.0, "scalar", "init"),     # M=4 unaligned alpha/beta scalar
        (5, 4, 3, 0, 2.0, 1.0, "vec", "init"),        # M=5 odd/prime dims alpha=2
        (2, 16, 16, 0, 1.0, 1.0, "vec", "init"),      # channel-aligned K=16 N=16
        (3, 8, 6, 1, 0.5, 2.0, "row1", "init"),       # transB=1 M=3 [1,N] bias
        (4, 7, 5, 1, 2.0, 1.0, "vec", "init"),        # transB=1 unaligned K=7 N=5
        (5, 16, 8, 0, 1.0, 1.0, "omit", "init"),      # M=5 K=16 aligned no C
        (2, 4, 4, 1, 0.5, 2.0, "scalar", "init"),     # transB=1 scalar C
        (3, 6, 4, 0, 2.0, 1.0, "row1", "init"),       # M=3 [1,N] bias alpha=2
        (2, 3, 4, 0, 1.0, 1.0, "full", "init"),       # full [M,N] C basic
        (3, 4, 5, 0, 0.5, 2.0, "full", "init"),       # full C alpha/beta combo
        (5, 4, 3, 0, 2.0, 1.0, "full", "init"),       # full C M=5 odd dims
        (3, 3, 4, 1, 0.5, 2.0, "full", "init"),       # full C transB=1
        (4, 7, 5, 0, 1.0, 1.0, "full", "init"),       # full C unaligned K=7 N=5
        (2, 5, 6, 0, 1.0, 1.0, "rowm", "init"),       # [M,1] row bias basic
        (3, 5, 4, 1, 2.0, 1.0, "rowm", "init"),       # [M,1] row bias transB=1
        (5, 16, 8, 0, 0.5, 2.0, "rowm", "init"),      # [M,1] row bias K=16 aligned
        (3, 1, 4, 0, 1.0, 1.0, "omit", "init"),       # K=1 edge (A [1,M])
        (4, 3, 1, 0, 1.0, 1.0, "omit", "init"),       # N=1 edge (B [K,1])
        (2, 2, 3, 0, 1.0, 1.0, "omit", "const_node"), # A from Constant node
        (2, 2, 3, 0, 1.0, 1.0, "vec", "folded"),      # A from folded Add subgraph
    ]
    worst = 0.0
    for i, (M, K, N, tb, al, be, ck, src) in enumerate(cases):
        a = rng.standard_normal((K, M), dtype=np.float32)   # stored [K, M]
        w = rng.standard_normal((N, K) if tb else (K, N), dtype=np.float32)
        c = _make_c(rng, ck, M, N)
        # fold settings per A source:
        #   init/const_node -> folding disabled so the Gemm node survives import
        #   folded          -> folding enabled, budget tuned so Add folds (A const)
        #                      but the Gemm output stays unfolded
        if src == "folded":
            fold_constants, fme = True, 4   # Add out [2,2]=4 <= 4 folds; Gemm out 6 > 4 stays
        else:
            fold_constants, fme = False, None
        p = _make_transa_model(tmp, a=a, w=w, c=c, name="gta_%d.onnx" % i,
                               alpha=al, beta=be, transB=tb, a_source=src)
        got, res, out_ent = _run_const_a(p, fold_constants=fold_constants,
                                         fold_max_elems=fme)
        ref = _ref_gemm2(a, w, c, alpha=al, beta=be, transA=1, transB=tb)
        err = float(np.max(np.abs(got - ref)))
        worst = max(worst, err)
        check("gemm_transA=1 M=%d K=%d N=%d transB=%d a=%g b=%g C=%s src=%s shape/layout"
              % (M, K, N, tb, al, be, ck, src),
              list(got.shape) == [M, N] and out_ent["physical_layout"] == "NC"
              and res.stats.get("gemm_fused_conv", 0) >= 1,
              "got=%s out=%s stats=%s" % (got.shape, out_ent, res.stats))
        check("gemm_transA=1 M=%d K=%d N=%d transB=%d a=%g b=%g C=%s src=%s numeric (max_abs=%.4g)"
              % (M, K, N, tb, al, be, ck, src, err),
              err <= ATOL, "max_abs=%g atol=%g" % (err, ATOL))

    print("  [info] worst max_abs over positive cases = %.4g (atol=%g)" % (worst, ATOL))

    # Negative 1: dynamic A (graph input) + transA=1 -> lowering fail-closed
    p = _save_model(os.path.join(tmp, "gta_dyn.onnx"),
                    [helper.make_node("Gemm", ["a", "w"], ["y"], transA=1)],
                    [("a", TensorProto.FLOAT, [3, 2])],
                    [("y", TensorProto.FLOAT, [2, 4])],
                    {"w": rng.standard_normal((3, 4), dtype=np.float32)})
    try:
        L.lower_graph(import_onnx(p, fold_constants=True, verify=True), precision="f16")
        check("gemm_transA=1 dynamic A rejected", False, "no exception")
    except XmnpuError as e:
        check("gemm_transA=1 dynamic A rejected E_LOWERING",
              e.code == "E_LOWERING" and "transA=1" in str(e) and "constant" in str(e),
              "code=%s msg=%s" % (e.code, e))

    # Negative 2: invalid transA=2 -> importer E_ATTR_VALUE (never silently 0/1)
    p = _save_model(os.path.join(tmp, "gta_bad2.onnx"),
                    [helper.make_node("Gemm", ["A", "w"], ["y"], transA=2)],
                    [], [("y", TensorProto.FLOAT, [2, 4])],
                    {"A": rng.standard_normal((3, 2), dtype=np.float32),
                     "w": rng.standard_normal((3, 4), dtype=np.float32)},
                    do_check=False)
    try:
        import_onnx(p, fold_constants=True, verify=True)
        check("gemm transA=2 rejected", False, "no exception")
    except XmnpuError as e:
        check("gemm transA=2 rejected E_ATTR_VALUE",
              e.code == "E_ATTR_VALUE" and "must be 0 or 1" in str(e),
              "code=%s msg=%s" % (e.code, e))

    # Negative 3: invalid transA=-1 -> importer E_ATTR_VALUE
    p = _save_model(os.path.join(tmp, "gta_badm1.onnx"),
                    [helper.make_node("Gemm", ["A", "w"], ["y"], transA=-1)],
                    [], [("y", TensorProto.FLOAT, [2, 4])],
                    {"A": rng.standard_normal((3, 2), dtype=np.float32),
                     "w": rng.standard_normal((3, 4), dtype=np.float32)},
                    do_check=False)
    try:
        import_onnx(p, fold_constants=True, verify=True)
        check("gemm transA=-1 rejected", False, "no exception")
    except XmnpuError as e:
        check("gemm transA=-1 rejected E_ATTR_VALUE",
              e.code == "E_ATTR_VALUE" and "must be 0 or 1" in str(e),
              "code=%s msg=%s" % (e.code, e))

    # Negative 4: non-constant B (graph input) + transA=1 -> lowering fail-closed
    p = _save_model(os.path.join(tmp, "gta_dynb.onnx"),
                    [helper.make_node("Gemm", ["A", "w"], ["y"], transA=1)],
                    [("w", TensorProto.FLOAT, [3, 4])],
                    [("y", TensorProto.FLOAT, [2, 4])],
                    {"A": rng.standard_normal((3, 2), dtype=np.float32)})
    try:
        L.lower_graph(import_onnx(p, fold_constants=True, verify=True), precision="f16")
        check("gemm_transA=1 non-const B rejected", False, "no exception")
    except XmnpuError as e:
        check("gemm_transA=1 non-const B rejected E_LOWERING",
              e.code == "E_LOWERING" and "constant initializer" in str(e),
              "code=%s msg=%s" % (e.code, e))

    # Negative 5: constant A rank-3 -> importer E_SHAPE_INFER (Gemm needs 2-D A).
    # do_check=False: the ONNX checker may reject the rank-3 operand during its own
    # shape inference; we test the importer's structured rejection, not the checker's.
    p = _save_model(os.path.join(tmp, "gta_a3.onnx"),
                    [helper.make_node("Gemm", ["A", "w"], ["y"], transA=1)],
                    [], [("y", TensorProto.FLOAT, [2, 4])],
                    {"A": rng.standard_normal((2, 3, 2), dtype=np.float32),
                     "w": rng.standard_normal((3, 4), dtype=np.float32)},
                    do_check=False)
    try:
        import_onnx(p, fold_constants=True, verify=True)
        check("gemm_transA=1 constant A rank-3 rejected", False, "no exception")
    except XmnpuError as e:
        check("gemm_transA=1 constant A rank-3 rejected E_SHAPE_INFER",
              e.code == "E_SHAPE_INFER" and "2-D" in str(e),
              "code=%s msg=%s" % (e.code, e))

    # Negative 6: K mismatch (A [K,M] inner != B inner) -> importer E_SHAPE_INFER
    p = _save_model(os.path.join(tmp, "gta_km.onnx"),
                    [helper.make_node("Gemm", ["A", "w"], ["y"], transA=1)],
                    [], [("y", TensorProto.FLOAT, [2, 5])],
                    {"A": rng.standard_normal((3, 2), dtype=np.float32),    # K=3
                     "w": rng.standard_normal((4, 5), dtype=np.float32)})   # K=4 mismatch
    try:
        import_onnx(p, fold_constants=True, verify=True)
        check("gemm_transA=1 K mismatch rejected", False, "no exception")
    except XmnpuError as e:
        check("gemm_transA=1 K mismatch rejected E_SHAPE_INFER",
              e.code == "E_SHAPE_INFER" and "inner" in str(e),
              "code=%s msg=%s" % (e.code, e))

    # Negative 7: M==1 + scalar C -> lowering E_SHAPE_INFER (column-bias only at M==1).
    # fold_constants=False so the Gemm node survives import (all-const inputs would
    # otherwise be folded away, hiding the lowering-level C rejection).
    p = _save_model(os.path.join(tmp, "gta_m1s.onnx"),
                    [helper.make_node("Gemm", ["A", "w", "c"], ["y"], transA=1)],
                    [], [("y", TensorProto.FLOAT, [1, 4])],
                    {"A": rng.standard_normal((3, 1), dtype=np.float32),
                     "w": rng.standard_normal((3, 4), dtype=np.float32),
                     "c": np.float32(0.3)})
    try:
        L.lower_graph(import_onnx(p, fold_constants=False, verify=True), precision="f16")
        check("gemm_transA=1 M=1 scalar C rejected", False, "no exception")
    except XmnpuError as e:
        check("gemm_transA=1 M=1 scalar C rejected E_SHAPE_INFER",
              e.code == "E_SHAPE_INFER" and "C shape" in str(e),
              "code=%s msg=%s" % (e.code, e))

    # Negative 8: M>1 + non-broadcastable C -> importer E_SHAPE_INFER
    p = _save_model(os.path.join(tmp, "gta_cbad.onnx"),
                    [helper.make_node("Gemm", ["A", "w", "c"], ["y"], transA=1)],
                    [], [("y", TensorProto.FLOAT, [3, 5])],
                    {"A": rng.standard_normal((4, 3), dtype=np.float32),
                     "w": rng.standard_normal((4, 5), dtype=np.float32),
                     "c": (rng.standard_normal((2, 4)) * 0.1).astype(np.float32)})  # [2,4] vs [3,5]
    try:
        import_onnx(p, fold_constants=True, verify=True)
        check("gemm_transA=1 C not broadcastable rejected", False, "no exception")
    except XmnpuError as e:
        check("gemm_transA=1 C not broadcastable rejected E_SHAPE_INFER",
              e.code == "E_SHAPE_INFER" and "broadcastable" in str(e),
              "code=%s msg=%s" % (e.code, e))

    # Negative 9: dynamic C (graph input) + transA=1 -> lowering fail-closed.
    # C is a rank-2 graph input [1,N] (passes the graph-input rank check) but is not
    # a constant, so the Gemm C-operand const check fires with a structured error.
    p = _save_model(os.path.join(tmp, "gta_dync.onnx"),
                    [helper.make_node("Gemm", ["A", "w", "c"], ["y"], transA=1)],
                    [("c", TensorProto.FLOAT, [1, 4])],
                    [("y", TensorProto.FLOAT, [2, 4])],
                    {"A": rng.standard_normal((3, 2), dtype=np.float32),
                     "w": rng.standard_normal((3, 4), dtype=np.float32)})
    try:
        L.lower_graph(import_onnx(p, fold_constants=True, verify=True), precision="f16")
        check("gemm_transA=1 dynamic C rejected", False, "no exception")
    except XmnpuError as e:
        check("gemm_transA=1 dynamic C rejected E_LOWERING",
              e.code == "E_LOWERING" and "C operand must be constant" in str(e),
              "code=%s msg=%s" % (e.code, e))

    # Unit: _attr_bool01 strict boolean-int read (lowering defence for hand-built IR)
    fake = types.SimpleNamespace(name="g", op="Gemm")
    ok_unit = True
    for v, exp in [(0, 0), (1, 1), (False, 0), (True, 1)]:
        try:
            r = L._attr_bool01({"transA": v}, "transA", fake, "y")
            if r != exp:
                ok_unit = False
        except XmnpuError:
            ok_unit = False
    for v in [2, -1, 1.0, "1", None, (0,), [1]]:
        try:
            L._attr_bool01({"transA": v}, "transA", fake, "y")
            ok_unit = False   # must raise
        except XmnpuError as e:
            if e.code != "E_ATTR_VALUE":
                ok_unit = False
    # missing attr defaults to 0
    try:
        ok_unit = ok_unit and L._attr_bool01({}, "transA", fake, "y") == 0
    except XmnpuError:
        ok_unit = False
    check("unit _attr_bool01 accepts 0/1/False/True, rejects others, default 0", ok_unit, "")

    print("\nRESULT: %d passed, %d failed" % (PASS, FAIL))
    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())