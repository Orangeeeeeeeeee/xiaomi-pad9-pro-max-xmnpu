#!/usr/bin/env python3
"""P2: static f16 Gemm/MatMul row/OC chunking (convgen) regression.

Scope: static rank-2 f16 MatMul and Gemm (M rows > 1, const B) whose physical
1x1-conv mapping (H=M, W=1, C=align16(K), OC=align16(N)) exceeds the stock
conv shared-memory budget (p5+p6+p7 < 0x80000).  The lowering falls back to
``tools/xmnpu_convgen.py`` row/OC chunking (``rows=True``,
``oc_chunk_policy="balanced"``); no new kernel/ELF/guard change, M==1 and
stock-fitting shapes keep their previous byte-identical path.

What this file verifies (host-only, no device, no adb, no push):
 1. ``gemm_f16_limits`` K boundaries (estimate accepts the printed max K and
    rejects K+16) and the convgen lowering-layout (OC_pad=align16(N)) limits;
 2. OC-chunk policies: greedy (default, unchanged) vs balanced (new lowering
    policy) on large shapes; invalid policy rejected with a clear message;
 3. clear E_LOWERING diagnostics for shapes that are still impossible
    (e.g. M=2,K=10000,N=3 where lowering must use OC_pad=16);
 4. numeric equivalence of the chunked lowering via host interpretation:
    MatMul (8,1024,256), (4,4096,64), (2,8000,16) -> 2/8/2 conv chunks and
    1/2/1 OC chunks, plus Gemm transB=1 with a full [M,N] bias C (8,1024,256)
    and the stock-conv control (4,64,32);
 5. budget tool (``tools/xmnpu_p2_gemm_budget.py``) estimate vs actual
    generated plan: IR-node estimate >= actual, padded weight bytes equal,
    rejected shapes consistent, MAC formulas exact.

Numerics: inputs are f32 random (seed 0), A cast to f16 in the physical
buffer, weights scaled 1/sqrt(K) so outputs are O(1).  Reference is an
independent explicit-loop fp64 accumulation over k ascending (not
numpy.matmul), rounded to f32; the kernel accumulates in f16 over 16-channel
C slices.  Tolerance: atol=2e-2, rtol=2e-2 (same as the existing rank-2 M
tests); actual max errors are printed and are ~1e-3 on these cases.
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

import xmnpu_convgen as CG  # noqa: E402
import xmnpu_graph_compiler as GC  # noqa: E402
import xmnpu_lowering as L  # noqa: E402
import xmnpu_p2_gemm_budget as B  # noqa: E402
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
    # independent explicit-loop fp64 accumulation (k ascending), no numpy.matmul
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


def _ref_gemm2(a, w, c=None, alpha=1.0, beta=1.0, transB=0):
    M, K = a.shape
    if transB:
        N = int(w.shape[0])
        assert K == int(w.shape[1]), (K, w.shape)
        wf = np.asarray(w, dtype=np.float64).T
    else:
        N = int(w.shape[1])
        assert K == int(w.shape[0]), (K, w.shape)
        wf = np.asarray(w, dtype=np.float64)
    af = np.asarray(a, dtype=np.float64)
    y = np.zeros((M, N), dtype=np.float64)
    for m in range(M):
        for n in range(N):
            s = 0.0
            for k in range(K):
                s += af[m, k] * wf[k, n]
            y[m, n] = float(alpha) * s
    if c is not None:
        y = y + float(beta) * np.broadcast_to(np.asarray(c, dtype=np.float64), (M, N))
    return y.astype(np.float32)


def _run_rank2(model_path, a, out_name="y"):
    g = import_onnx(model_path, fold_constants=True, verify=True)
    res = L.lower_graph(g, precision="f16")
    inp = res.io_layout["inputs"]["a"]
    out_ent = res.io_layout["outputs"][out_name]
    in_buf = inp["buffer"]
    out_buf = out_ent["buffer"]
    assert inp["logical_layout"] == "NC", inp["logical_layout"]
    assert out_ent["logical_layout"] == "NC", out_ent["logical_layout"]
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
    out_arr = np.frombuffer(env[out_buf], dtype=np.float16).astype(np.float32)
    Mo, No = [int(d) for d in out_ent["logical_shape"]]
    CpO = int(out_ent["channel_pad"])
    out_phys = out_arr[:Mo * CpO].reshape(Mo, CpO)
    return out_phys[:, :No], res, inp, out_ent


def _conv_nodes(ir):
    return [nd for nd in ir["nodes"] if nd.get("op") == "conv"]


def _ref_matmul_batch(a, w):
    # a [B,M,K], w [K,N] -> [B,M,N] fp32; independent fp64 explicit loops.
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


def _run_batch(model_path, a):
    g = import_onnx(model_path, fold_constants=True, verify=True)
    res = L.lower_graph(g, precision="f16")
    inp = res.io_layout["inputs"]["a"]
    out_ent = list(res.io_layout["outputs"].values())[0]
    in_buf = inp["buffer"]
    out_buf = out_ent["buffer"]
    assert inp["logical_layout"] == "linear", inp["logical_layout"]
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
    out_arr = np.frombuffer(env[out_buf], dtype=np.float16).astype(np.float32)
    Bo, Mo, No = [int(d) for d in out_ent["logical_shape"]]
    CpO = int(out_ent["channel_pad"])
    out_phys = out_arr[:Bo * Mo * CpO].reshape(Bo, Mo, CpO)
    return out_phys[:, :, :No], res, inp, out_ent


def _make_batch(tmp, B, M, K, w, name):
    K2, N = w.shape
    assert K == K2
    node = helper.make_node("MatMul", ["a", "w"], ["y"])
    return _save_model(
        os.path.join(tmp, name), [node],
        [("a", TensorProto.FLOAT, [B, M, K])],
        [("y", TensorProto.FLOAT, [B, M, N])],
        {"w": np.asarray(w, np.float32)})


def _make_batch_r3(tmp, B, M, K, w3, name):
    assert w3.shape[0] == B and w3.shape[1] == K
    N = int(w3.shape[2])
    node = helper.make_node("MatMul", ["a", "w"], ["y"])
    return _save_model(
        os.path.join(tmp, name), [node],
        [("a", TensorProto.FLOAT, [B, M, K])],
        [("y", TensorProto.FLOAT, [B, M, N])],
        {"w": np.asarray(w3, np.float32)})


def _make_matmul2(tmp, M, K, w, name):
    K2, N = w.shape
    assert K == K2
    node = helper.make_node("MatMul", ["a", "w"], ["y"])
    return _save_model(
        os.path.join(tmp, name), [node],
        [("a", TensorProto.FLOAT, [M, K])],
        [("y", TensorProto.FLOAT, [M, N])],
        {"w": np.asarray(w, np.float32)})


def _make_gemm2(tmp, M, K, w, c, name, transB=0):
    node = helper.make_node("Gemm", ["a", "w", "c"], ["y"], transB=int(transB),
                            alpha=1.0, beta=1.0)
    if transB:
        N = int(w.shape[0])
        assert K == int(w.shape[1])
    else:
        N = int(w.shape[1])
        assert K == int(w.shape[0])
    return _save_model(
        os.path.join(tmp, name), [node],
        [("a", TensorProto.FLOAT, [M, K])],
        [("y", TensorProto.FLOAT, [M, N])],
        {"w": np.asarray(w, np.float32), "c": np.asarray(c, np.float32)})


def _err(name, cond, detail=""):
    return check(name, cond, detail)


def test_limits(tmp):
    lim = CG.gemm_f16_limits()
    check("limits mapping has max_k_by_n keys",
          set(lim["max_k_by_n"]) == {"n_eq_1", "n_eq_2", "n_3_to_4",
                                     "n_5_to_8", "n_ge_9"}, str(lim))
    pairs = [(1, "n_eq_1"), (2, "n_eq_2"), (3, "n_3_to_4"),
             (4, "n_3_to_4"), (5, "n_5_to_8"), (8, "n_5_to_8"),
             (9, "n_ge_9"), (16, "n_ge_9"), (100, "n_ge_9")]
    for N, key in pairs:
        K = lim["max_k_by_n"][key]
        est = CG.estimate_gemm_f16(1, K, N)
        check("gemm_f16_limits N=%d max K=%d accepted" % (N, K),
              est["C_pad"] == K and est["gemm_K"] == K,
              "est C_pad=%s gemm_K=%s" % (est.get("C_pad"), est.get("gemm_K")))
        rejected = False
        try:
            CG.estimate_gemm_f16(1, K + 16, N)
        except CG.ConvGenError:
            rejected = True
        check("gemm_f16_limits N=%d K=%d rejected" % (N, K + 16), rejected)

    # Lowering layout forces OC_pad=align16(N), so N<=8 has the same K limit
    # as N in 9..16 (8176): verify estimate_conv_f16 agrees at the boundary.
    for N in (3, 8, 16):
        K = 8176
        g = CG.estimate_conv_f16(1, 1, K, N, 1, 1, OC_pad=CG.align16(N))
        check("lowering-layout N=%d K=%d accepted" % (N, K),
              g["C_pad"] == K and g["n_chunks"] == 1 and g["n_oc_chunks"] == 1)
        for badk in (K + 1, K + 16):
            bad = False
            try:
                CG.estimate_conv_f16(1, 1, badk, N, 1, 1, OC_pad=CG.align16(N))
            except CG.ConvGenError:
                bad = True
            check("lowering-layout N=%d K=%d rejected" % (N, badk), bad)


def test_policies():
    # Default (greedy) must stay the previous behavior; balanced reduces the
    # conv-node count on large shapes without changing total bytes.
    gd = CG.estimate_gemm_f16(128, 1280, 1000)
    gg = CG.estimate_gemm_f16(128, 1280, 1000, oc_chunk_policy="greedy")
    gb = CG.estimate_gemm_f16(128, 1280, 1000, oc_chunk_policy="balanced")
    check("policy default == greedy byte-identical", gd == gg)
    check("policy balanced reduces conv nodes (greedy=%d balanced=%d)"
          % (gg["n_chunks"], gb["n_chunks"]),
          gb["n_chunks"] < gg["n_chunks"])
    for tag, g in (("greedy", gg), ("balanced", gb)):
        check("policy %s chunks sum to OC_pad" % tag,
              sum(c["oc_pad"] for c in g["oc_chunks"]) == g["OC_pad"]
              and all(c["oc_pad"] % 16 == 0 for c in g["oc_chunks"]))
        check("policy %s weight/MACs unchanged" % tag,
              g["weight_bytes"] == gg["weight_bytes"]
              and g["true_macs"] == gg["true_macs"]
              and g["exec_macs"] == gg["exec_macs"])
    check("policy balanced scratch <= greedy scratch (balanced=%d greedy=%d)"
          % (gb["scratch_bytes"], gg["scratch_bytes"]),
          gb["scratch_bytes"] <= gg["scratch_bytes"])
    bad = None
    try:
        CG.estimate_gemm_f16(8, 1024, 256, oc_chunk_policy="bogus")
    except CG.ConvGenError as exc:
        bad = str(exc)
    check("invalid oc_chunk_policy rejected clearly",
          bad is not None and "oc_chunk_policy" in bad, str(bad))


def test_diagnostics(tmp):
    cases = [(2, 10000, 3), (2, 8192, 16)]
    for i, (M, K, N) in enumerate(cases):
        w = np.zeros((K, N), dtype=np.float32)
        p = _make_matmul2(tmp, M, K, w, "rej_%d.onnx" % i)
        code, msg = None, None
        try:
            L.lower_graph(import_onnx(p, fold_constants=True, verify=True),
                          precision="f16")
        except XmnpuError as exc:
            code, msg = exc.code, str(exc)
        check("reject M=%d,K=%d,N=%d E_LOWERING diagnostic" % (M, K, N),
              code == "E_LOWERING"
              and ("GEMM [M=%d,K=%d,N=%d]" % (M, K, N)) in msg
              and "0x80000" in msg and "gemm_f16_limits" in msg,
              "code=%s msg=%s" % (code, msg))


def test_numeric(tmp, rng):
    # Extended chunked MatMul shapes: M>1 where stock conv p5+p6+p7 fails.
    cases = [
        # (M, K, N, expected OC chunks widths, row bands, conv nodes)
        (8, 1024, 256, [176, 80], [2, 1], 3),
        (4, 4096, 64, [32, 32], [4, 4], 8),
        (2, 8000, 16, [16], [2], 2),
    ]
    worst = 0.0
    for i, (M, K, N, ocw, bands, nconv) in enumerate(cases):
        a = rng.standard_normal((M, K), dtype=np.float32)
        w = (rng.standard_normal((K, N), dtype=np.float32)
             / np.sqrt(float(K))).astype(np.float32)
        p = _make_matmul2(tmp, M, K, w, "chunk_%d.onnx" % i)
        got, res, inp, out_ent = _run_rank2(p, a)
        nodes = _conv_nodes(res.legacy_ir)
        got_oc = [int(nd["OC"]) for nd in nodes]
        # conv nodes are emitted in OC-chunk order, row bands inside each chunk
        exp_oc = []
        for width, nb in zip(ocw, bands):
            exp_oc.extend([width] * nb)
        check("chunk M=%d K=%d N=%d layout" % (M, K, N),
              list(got.shape) == [M, N] and got_oc == exp_oc
              and len(nodes) == nconv
              and res.stats.get("gemm_fused_conv", 0) >= 1,
              "got=%s oc=%s exp_oc=%s nodes=%d" % (got.shape, got_oc, exp_oc,
                                                   len(nodes)))
        check("chunk M=%d K=%d N=%d no stock conv (chunked path)" % (M, K, N),
              res.stats.get("conv_stock", 0) == 0)
        ref = _ref_matmul2(a, w)
        err = float(np.max(np.abs(got - ref)))
        worst = max(worst, err)
        limit = ATOL + RTOL * float(np.max(np.abs(ref)))
        check("chunk M=%d K=%d N=%d numeric (max_abs=%.4g)" % (M, K, N, err),
              err <= limit, "max_abs=%g limit=%g" % (err, limit))

    # Gemm transB=1 with a full [M,N] bias C on a chunked shape.
    M, K, N = 8, 1024, 256
    a = rng.standard_normal((M, K), dtype=np.float32)
    w = (rng.standard_normal((K, N), dtype=np.float32)
         / np.sqrt(float(K))).astype(np.float32)
    w_nk = np.ascontiguousarray(w.T)
    c = (rng.standard_normal((M, N), dtype=np.float32) * 0.1).astype(np.float32)
    p = _make_gemm2(tmp, M, K, w_nk, c, "chunk_gemm.onnx", transB=1)
    got, res, inp, out_ent = _run_rank2(p, a)
    ref = _ref_gemm2(a, w_nk, c, 1.0, 1.0, transB=1)
    err = float(np.max(np.abs(got - ref)))
    worst = max(worst, err)
    limit = ATOL + RTOL * float(np.max(np.abs(ref)))
    check("gemm transB=1 + full C chunked layout",
          list(got.shape) == [M, N] and len(_conv_nodes(res.legacy_ir)) == 3
          and any(nd.get("op") == "tile_add_f16" for nd in res.legacy_ir["nodes"]),
          "shape=%s nodes=%s" % (got.shape,
                                 [nd.get("op") for nd in res.legacy_ir["nodes"]]))
    check("gemm transB=1 + full C chunked numeric (max_abs=%.4g)" % err,
          err <= limit, "max_abs=%g limit=%g" % (err, limit))

    # Stock-conv control stays on the old path (single conv, embedded w_hex).
    M, K, N = 4, 64, 32
    a = rng.standard_normal((M, K), dtype=np.float32)
    w = (rng.standard_normal((K, N), dtype=np.float32)
         / np.sqrt(float(K))).astype(np.float32)
    p = _make_matmul2(tmp, M, K, w, "stock_ctl.onnx")
    got, res, inp, out_ent = _run_rank2(p, a)
    nodes = _conv_nodes(res.legacy_ir)
    ref = _ref_matmul2(a, w)
    err = float(np.max(np.abs(got - ref)))
    worst = max(worst, err)
    check("stock control M=4 K=64 N=32 single conv node",
          len(nodes) == 1 and int(nodes[0]["OC"]) == 32
          and "w_hex" in nodes[0] and res.stats.get("conv_stock", 0) >= 1,
          "nodes=%d stat=%s" % (len(nodes), res.stats.get("conv_stock")))
    check("stock control numeric (max_abs=%.4g)" % err,
          err <= ATOL + RTOL * float(np.max(np.abs(ref))), "max_abs=%g" % err)
    # Batched rank-3 MatMul (shared const B) whose per-batch GEMM overflows the
    # stock conv budget: per-batch convgen chunking on the linear [B,M,Cp] layout.
    B, M, K, N = 2, 4, 1024, 256
    a = rng.standard_normal((B, M, K), dtype=np.float32)
    w = (rng.standard_normal((K, N), dtype=np.float32)
         / np.sqrt(float(K))).astype(np.float32)
    p = _make_batch(tmp, B, M, K, w, "chunk_batch.onnx")
    got, res, inp, out_ent = _run_batch(p, a)
    nodes = _conv_nodes(res.legacy_ir)
    ref = _ref_matmul_batch(a, w)
    err = float(np.max(np.abs(got - ref)))
    worst = max(worst, err)
    limit = ATOL + RTOL * float(np.max(np.abs(ref)))
    got_oc = [int(nd["OC"]) for nd in nodes]
    check("batched chunk B=2 M=4 K=1024 N=256 layout",
          list(got.shape) == [B, M, N] and inp["physical_layout"] == "linear"
          and res.stats.get("conv_stock", 0) == 0
          and got_oc.count(176) == B and got_oc.count(80) == B
          and len(nodes) == 2 * B,
          "shape=%s conv_nodes=%d OC=%s stats=%s"
          % (got.shape, len(nodes), got_oc, res.stats.get("conv_stock")))
    check("batched chunk numeric (max_abs=%.4g)" % err, err <= limit,
          "max_abs=%g limit=%g" % (err, limit))

    # Per-batch rank-3 B [B,K,N] (not shared) on the same chunked shape.
    w3 = (rng.standard_normal((B, K, N), dtype=np.float32)
          / np.sqrt(float(K))).astype(np.float32)
    p = _make_batch_r3(tmp, B, M, K, w3, "chunk_batch_r3.onnx")
    got, res, inp, out_ent = _run_batch(p, a)
    ref = np.concatenate([_ref_matmul_batch(a[b:b + 1], w3[b])
                          for b in range(B)], axis=0)
    err = float(np.max(np.abs(got - ref)))
    worst = max(worst, err)
    limit = ATOL + RTOL * float(np.max(np.abs(ref)))
    got_oc = [int(nd["OC"]) for nd in _conv_nodes(res.legacy_ir)]
    check("batched chunk per-batch B [B,K,N] layout",
          list(got.shape) == [B, M, N] and res.stats.get("conv_stock", 0) == 0
          and got_oc.count(176) == B and got_oc.count(80) == B,
          "shape=%s OC=%s" % (got.shape, got_oc))
    check("batched chunk per-batch B numeric (max_abs=%.4g)" % err,
          err <= limit, "max_abs=%g limit=%g" % (err, limit))
    print("  [info] worst numeric max_abs over all cases = %.4g (atol=%g rtol=%g)"
          % (worst, ATOL, RTOL))


def test_budget_tool():
    # Cross-check the pre-build budget estimate against the actual generated
    # plan for representative shapes (stock, chunked, rejected).
    expect = {
        (1, 16, 4): ("stock", 1),
        (4, 64, 32): ("stock", 1),
        (8, 1024, 256): ("chunk", 10),
        (4, 4096, 64): ("chunk", 22),
        (2, 8000, 16): ("chunk", 8),
    }
    for (M, K, N), (kind, ir_nodes) in expect.items():
        row = B.budget_row(M, K, N, oc_chunk_policy="balanced", seed=0)
        e, m, chk = row["estimate"], row["measured"], row["check"]
        ok = (e["ok"] and m["ok"] and e["ir_nodes_est"] >= m["ir_nodes_actual"]
              and chk["ir_nodes_est_ge_actual"] and chk["weight_bytes_match"]
              and e["true_macs"] == M * K * N
              and e["exec_macs"] == M * 16 * e["C_pad"] * sum(e["oc_chunk_widths"])
              and e["weight_bytes"] == m["weight_total_bytes"]
              and m["plan_bytes"] > 0 and m["plan_nodes_actual"] > 0)
        if kind == "stock":
            ok = ok and e["stock_conv_path"] and m["weight_embedded_bytes"] > 0
        else:
            ok = ok and (not e["stock_conv_path"]) and m["weight_embedded_bytes"] == 0
        check("budget M=%d K=%d N=%d %s est>=actual/bytes/macs"
              % (M, K, N, kind),
              ok, "est=%s meas=%s chk=%s" % (
                  {k: e.get(k) for k in ("ok", "stock_conv_path", "ir_nodes_est",
                                         "weight_bytes", "exec_macs", "true_macs")},
                  {k: m.get(k) for k in ("ok", "ir_nodes_actual",
                                         "weight_total_bytes", "plan_nodes_actual",
                                         "plan_bytes")}, chk))
        check("budget M=%d K=%d N=%d IR node count" % (M, K, N),
              m["ir_nodes_actual"] == ir_nodes,
              "actual=%s expect=%s" % (m.get("ir_nodes_actual"), ir_nodes))
    for (M, K, N) in ((2, 10000, 3), (2, 8192, 16)):
        row = B.budget_row(M, K, N, oc_chunk_policy="balanced", seed=0)
        e, m = row["estimate"], row["measured"]
        check("budget reject M=%d K=%d N=%d consistent" % (M, K, N),
              (not e["ok"]) and (not m["ok"]) and e.get("diagnostic")
              and "GEMM [M=%d,K=%d,N=%d]" % (M, K, N) in e["diagnostic"],
              "est=%s meas=%s" % (e.get("ok"), m.get("ok")))


def main():
    tmp = tempfile.mkdtemp(prefix="xmnpu_gemm_chunking_")
    rng = np.random.default_rng(0)
    test_limits(tmp)
    test_policies()
    test_diagnostics(tmp)
    test_numeric(tmp, rng)
    test_budget_tool()
    print("SUMMARY: PASS=%d FAIL=%d" % (PASS, FAIL))
    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
