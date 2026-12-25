#!/usr/bin/env python3
"""P1 Stage A: ONNX rank-3 NCL GlobalAveragePool (1-D GAP) host-lowering regression.

Scope: rank-3 NCL [N,C,L] -> GlobalAveragePool -> [N,C,1], f16, static shape.
Stage A supports N>=1 (N>1 verified per-batch through the existing N-aware GAP
kernel/fallback paths), C aligned or padded (Cp=_align16(C) >= C), L>=1.  The
lowering lifts 1-D NCL [N,C,L] to NCHW [N,C,1,L] / physical NHWC [N,1,L,Cp]
inside xmnpu_lowering and reuses the existing gap_f16 kernel (f32 accumulation)
or the gather+tile_add fallback (f16 accumulation, L>1024).  No new ELF/kernel/
runtime/plan ABI; the rank-4 GAP path is byte-identical.

Numeric reference is an independent numpy fp32 mean over the L axis; comparison
runs through the lowered legacy xkg IR interpreted by xmnpu_graph_compiler
(f16 path), so tolerance accounts for f16 rounding (atol 2e-2, matching the
Conv1d/Pool1d suites).  Staging is manual (legacy interpret env bytes):
NCL logical <-> NHWC [N,1,L,Cp] physical; the qwen/io-ncl1d boundary pack/
unpack fix is NOT assumed.

io_entry contract checked: logical_shape [N,C,1] / logical_layout NCL,
physical_shape [N,1,1,Cp] / physical_layout NHWC, channel_pad=Cp,
channel_logical=C; only the first C output channels are meaningful (padding
channels read back as zero for zero-staged inputs).

Negative cases fail closed with structured diagnostics: rank-5 input, NLC
rank-3 input, wrong output shape/channels, non-f16 precision/dtype.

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

import xmnpu_compile as XC  # noqa: E402
import xmnpu_graph_compiler as GC  # noqa: E402
import xmnpu_lowering as XL  # noqa: E402
from xmnpu_ir import XmnpuError  # noqa: E402
from xmnpu_onnx_importer import import_onnx  # noqa: E402

PASS = 0
FAIL = 0
MAX_ERR = 0.0          # max abs error over all positive numeric checks
ATOL = 2e-2            # f16 tolerance (f32-accum kernel path; fallback f16 accum
RTOL = 2e-2            #   measured << atol, see notes/xmnpu-p1-gap1d.md)


def check(name, cond, detail=""):
    global PASS, FAIL
    if cond:
        PASS += 1
        print("PASS  %s" % name)
    else:
        FAIL += 1
        print("FAIL  %s  %s" % (name, detail))
    return bool(cond)


def _save_model(tmp, name, nodes, inputs, outputs, inits, opset=13):
    graph = helper.make_graph(
        nodes, "g",
        [helper.make_tensor_value_info(n, dt, shp) for n, dt, shp in inputs],
        [helper.make_tensor_value_info(n, dt, shp) for n, dt, shp in outputs],
        [numpy_helper.from_array(np.asarray(a), name=nm) for nm, a in inits.items()],
    )
    m = helper.make_model(graph, opset_imports=[helper.make_opsetid("", opset)])
    m.ir_version = 8
    onnx.checker.check_model(m)
    p = os.path.join(tmp, name)
    onnx.save(m, p)
    return p


def _ref_gap1d(x):
    """Independent numpy fp32 reference: mean over the L axis of [N,C,L].

    Explicit triple loop (no np.mean) so the reference is independent of the
    lowered kernel's accumulation order; fp32 accumulation, sum/L.
    """
    x = np.asarray(x, dtype=np.float32)
    N, C, L = x.shape
    y = np.zeros((N, C, 1), dtype=np.float32)
    for n in range(N):
        for c in range(C):
            s = np.float32(0.0)
            for l in range(L):
                s = np.float32(s + x[n, c, l])
            y[n, c, 0] = np.float32(s / np.float32(L))
    return y


def _stage_and_run(tmp, model_path, x, in_name="x", out_name="y"):
    """Manual staging + lowering + GC interpret for a rank-3 NCL GAP graph.

    Stages the NCL logical input [N,C,L] as the physical NHWC buffer
    [N,1,L,Cp] f16 (legacy interpret env bytes; no pack_input/unpack_output).
    Returns (out_ncl [N,C,1] fp32, res, inp_ent, out_ent, out_phys [N,1,1,Cp],
    out_raw_bytes).
    """
    g = import_onnx(model_path, fold_constants=True, verify=True)
    res = XL.lower_graph(g, precision="f16")
    inp = res.io_layout["inputs"][in_name]
    out_ent = list(res.io_layout["outputs"].values())[0]
    in_buf, out_buf = inp["buffer"], out_ent["buffer"]
    N, C, Lx = [int(d) for d in inp["logical_shape"]]
    Cp = int(inp["channel_pad"])
    phys = np.zeros((N, 1, Lx, Cp), dtype=np.float16)
    phys[:, 0, :, :C] = np.asarray(x, dtype=np.float16).transpose(0, 2, 1)
    ir = copy.deepcopy(res.legacy_ir)
    hit = [it for it in ir["inputs"] if it["name"] == in_buf]
    assert len(hit) == 1, (in_buf, hit)
    hit[0]["init"] = "hex:" + phys.tobytes().hex()
    comp = GC.compile_graph(ir)
    env = GC.interpret(ir, comp)
    ob = env[out_buf]
    out_arr = np.frombuffer(ob, dtype=np.float16).astype(np.float32)
    No, Co, _ = [int(d) for d in out_ent["logical_shape"]]
    CpO = int(out_ent["channel_pad"])
    out_phys = out_arr[:No * 1 * 1 * CpO].reshape(No, 1, 1, CpO)
    out_ncl = out_phys[:, 0, 0, :Co].reshape(No, Co, 1)
    return out_ncl, res, inp, out_ent, out_phys, np.frombuffer(ob, dtype=np.uint8)


def _check_io_entry(inp, out_ent, N, C, L, Cp, No, Co, CpO, tag):
    """io_entry field contract for a rank-3 NCL GAP graph (in/out)."""
    check(f"{tag}_in_logical", inp["logical_layout"] == "NCL"
          and [int(d) for d in inp["logical_shape"]] == [N, C, L],
          f"got {inp['logical_layout']} {inp['logical_shape']}")
    check(f"{tag}_in_physical", inp["physical_layout"] == "NHWC"
          and [int(d) for d in inp["physical_shape"]] == [N, 1, L, Cp],
          f"got {inp['physical_layout']} {inp['physical_shape']}")
    check(f"{tag}_in_channels", int(inp["channel_pad"]) == Cp
          and int(inp["channel_logical"]) == C and inp["dtype"] == "f16",
          f"got Cp={inp['channel_pad']} C={inp['channel_logical']} dt={inp['dtype']}")
    check(f"{tag}_out_logical", out_ent["logical_layout"] == "NCL"
          and [int(d) for d in out_ent["logical_shape"]] == [No, Co, 1],
          f"got {out_ent['logical_layout']} {out_ent['logical_shape']}")
    check(f"{tag}_out_physical", out_ent["physical_layout"] == "NHWC"
          and [int(d) for d in out_ent["physical_shape"]] == [No, 1, 1, CpO],
          f"got {out_ent['physical_layout']} {out_ent['physical_shape']}")
    check(f"{tag}_out_channels", int(out_ent["channel_pad"]) == CpO
          and int(out_ent["channel_logical"]) == Co and out_ent["dtype"] == "f16",
          f"got Cp={out_ent['channel_pad']} C={out_ent['channel_logical']} dt={out_ent['dtype']}")


def _check_physical_layout(out_phys, out_raw, ref, N, C, Cp, tag):
    """Physical byte layout: [N,1,1,Cp], only the first C channels meaningful."""
    check(f"{tag}_phys_shape", out_phys.shape == (N, 1, 1, Cp),
          f"got {out_phys.shape}")
    check(f"{tag}_phys_bytes", len(out_raw) >= N * 1 * 1 * Cp * 2,
          f"raw bytes {len(out_raw)} < {N * Cp * 2}")
    pad = out_phys[:, 0, 0, C:]
    check(f"{tag}_pad_zero", bool(np.all(pad == 0)) if pad.size else True,
          f"padding channels nonzero: {pad}")


def _expect_err(label, fn, code=None, substr=None):
    """Negative-case diagnostic: structured fail-closed, never silent."""
    try:
        fn()
    except XmnpuError as e:
        ok = True
        if code is not None and e.code != code:
            ok = False
        if substr is not None and substr not in str(e):
            ok = False
        check(f"neg_{label}", ok, f"code={e.code} msg={str(e)[:120]}")
        return
    except Exception as e:  # noqa: BLE001
        check(f"neg_{label}", False, f"{type(e).__name__}: {str(e)[:120]}")
        return
    check(f"neg_{label}", False, "no error raised (must fail closed)")


def _numeric(tag, out_ncl, ref):
    global MAX_ERR
    err = float(np.abs(out_ncl - ref).max())
    MAX_ERR = max(MAX_ERR, err)
    ok = err <= ATOL and np.abs(out_ncl - ref).max() <= ATOL + RTOL * float(np.abs(ref).max())
    check(f"{tag}_accuracy", ok, f"max_abs={err:.6f} (atol={ATOL})")
    return err


def main():
    rng = np.random.default_rng(20261226)
    with tempfile.TemporaryDirectory() as tmp:
        # ---------------------------------------------------------- positives
        # 1) N=1, C=5 (Cp=16, unaligned), L=13 — graph input NCL
        N, C, L = 1, 5, 13
        x = rng.standard_normal((N, C, L)).astype(np.float32)
        p = _save_model(tmp, "g1.onnx",
                        [helper.make_node("GlobalAveragePool", ["x"], ["y"])],
                        [("x", TensorProto.FLOAT, [N, C, L])],
                        [("y", TensorProto.FLOAT, [N, C, 1])], {})
        out, res, inp, out_ent, out_phys, out_raw = _stage_and_run(tmp, p, x)
        ref = _ref_gap1d(x)
        _numeric("gap1d_n1_c5_l13", out, ref)
        _check_io_entry(inp, out_ent, N, C, L, 16, N, C, 16, "gap1d_n1_c5_l13")
        _check_physical_layout(out_phys, out_raw, ref, N, C, 16, "gap1d_n1_c5_l13")
        check("gap1d_n1_c5_l13_kernel", any("gap_f16" in n for n in res.notes), str(res.notes))

        # 2) N=1, C=16 (aligned, Cp==C), L=4
        N, C, L = 1, 16, 4
        x = rng.standard_normal((N, C, L)).astype(np.float32)
        p = _save_model(tmp, "g2.onnx",
                        [helper.make_node("GlobalAveragePool", ["x"], ["y"])],
                        [("x", TensorProto.FLOAT, [N, C, L])],
                        [("y", TensorProto.FLOAT, [N, C, 1])], {})
        out, res, inp, out_ent, out_phys, out_raw = _stage_and_run(tmp, p, x)
        ref = _ref_gap1d(x)
        _numeric("gap1d_n1_c16_l4", out, ref)
        _check_io_entry(inp, out_ent, N, C, L, 16, N, C, 16, "gap1d_n1_c16_l4")
        _check_physical_layout(out_phys, out_raw, ref, N, C, 16, "gap1d_n1_c16_l4")

        # 3) N=1, C=8, L=1 — degenerate single-position mean (identity)
        N, C, L = 1, 8, 1
        x = rng.standard_normal((N, C, L)).astype(np.float32)
        p = _save_model(tmp, "g3.onnx",
                        [helper.make_node("GlobalAveragePool", ["x"], ["y"])],
                        [("x", TensorProto.FLOAT, [N, C, L])],
                        [("y", TensorProto.FLOAT, [N, C, 1])], {})
        out, res, inp, out_ent, out_phys, out_raw = _stage_and_run(tmp, p, x)
        ref = _ref_gap1d(x)
        _numeric("gap1d_n1_c8_l1", out, ref)
        _check_io_entry(inp, out_ent, N, C, L, 16, N, C, 16, "gap1d_n1_c8_l1")
        _check_physical_layout(out_phys, out_raw, ref, N, C, 16, "gap1d_n1_c8_l1")

        # 4) N=1, C=3 (Cp=16), L=260 — many-tap kernel path
        N, C, L = 1, 3, 260
        x = rng.standard_normal((N, C, L)).astype(np.float32)
        p = _save_model(tmp, "g4.onnx",
                        [helper.make_node("GlobalAveragePool", ["x"], ["y"])],
                        [("x", TensorProto.FLOAT, [N, C, L])],
                        [("y", TensorProto.FLOAT, [N, C, 1])], {})
        out, res, inp, out_ent, out_phys, out_raw = _stage_and_run(tmp, p, x)
        ref = _ref_gap1d(x)
        _numeric("gap1d_n1_c3_l260", out, ref)
        _check_io_entry(inp, out_ent, N, C, L, 16, N, C, 16, "gap1d_n1_c3_l260")
        _check_physical_layout(out_phys, out_raw, ref, N, C, 16, "gap1d_n1_c3_l260")

        # 5) N=2, C=5 (Cp=16), L=13 — batch (N-aware GAP kernel)
        N, C, L = 2, 5, 13
        x = rng.standard_normal((N, C, L)).astype(np.float32)
        p = _save_model(tmp, "g5.onnx",
                        [helper.make_node("GlobalAveragePool", ["x"], ["y"])],
                        [("x", TensorProto.FLOAT, [N, C, L])],
                        [("y", TensorProto.FLOAT, [N, C, 1])], {})
        out, res, inp, out_ent, out_phys, out_raw = _stage_and_run(tmp, p, x)
        ref = _ref_gap1d(x)
        _numeric("gap1d_n2_c5_l13", out, ref)
        _check_io_entry(inp, out_ent, N, C, L, 16, N, C, 16, "gap1d_n2_c5_l13")
        _check_physical_layout(out_phys, out_raw, ref, N, C, 16, "gap1d_n2_c5_l13")

        # 6) N=2, C=7 (Cp=16), L=26 — batch, unaligned C
        N, C, L = 2, 7, 26
        x = rng.standard_normal((N, C, L)).astype(np.float32)
        p = _save_model(tmp, "g6.onnx",
                        [helper.make_node("GlobalAveragePool", ["x"], ["y"])],
                        [("x", TensorProto.FLOAT, [N, C, L])],
                        [("y", TensorProto.FLOAT, [N, C, 1])], {})
        out, res, inp, out_ent, out_phys, out_raw = _stage_and_run(tmp, p, x)
        ref = _ref_gap1d(x)
        _numeric("gap1d_n2_c7_l26", out, ref)
        _check_io_entry(inp, out_ent, N, C, L, 16, N, C, 16, "gap1d_n2_c7_l26")
        _check_physical_layout(out_phys, out_raw, ref, N, C, 16, "gap1d_n2_c7_l26")

        # 7) Conv1d -> GlobalAveragePool chain, N=1 (independent staging)
        N, C, L, K, OC = 1, 4, 17, 3, 6
        x = rng.standard_normal((N, C, L)).astype(np.float32)
        w = (rng.standard_normal((OC, C, K)) * 0.5).astype(np.float32)
        p = _save_model(tmp, "chain1.onnx",
                        [helper.make_node("Conv", ["x", "w"], ["c"], kernel_shape=[K], pads=[1, 1]),
                         helper.make_node("GlobalAveragePool", ["c"], ["y"])],
                        [("x", TensorProto.FLOAT, [N, C, L])],
                        [("y", TensorProto.FLOAT, [N, OC, 1])], {"w": w})
        out, res, inp, out_ent, out_phys, out_raw = _stage_and_run(tmp, p, x)
        # fp32 reference: Conv1d pad=1 (same length) then mean over L
        xpad = np.pad(x.astype(np.float32), ((0, 0), (0, 0), (1, 1)))
        yconv = np.zeros((N, OC, L), dtype=np.float32)
        for n in range(N):
            for oc in range(OC):
                for ic in range(C):
                    for k in range(K):
                        yconv[n, oc] += xpad[n, ic, k:k + L] * w[oc, ic, k]
        ref = _ref_gap1d(yconv)
        _numeric("gap1d_chain_n1", out, ref)
        _check_io_entry(inp, out_ent, N, C, L, 16, N, OC, 16, "gap1d_chain_n1")
        _check_physical_layout(out_phys, out_raw, ref, N, OC, 16, "gap1d_chain_n1")
        check("gap1d_chain_n1_notes", any("GlobalAveragePool" in n for n in res.notes), str(res.notes))

        # 8) Conv1d -> GlobalAveragePool chain, N=2 (per-batch conv + GAP)
        N, C, L, K, OC = 2, 4, 17, 3, 6
        x = rng.standard_normal((N, C, L)).astype(np.float32)
        w = (rng.standard_normal((OC, C, K)) * 0.5).astype(np.float32)
        p = _save_model(tmp, "chain2.onnx",
                        [helper.make_node("Conv", ["x", "w"], ["c"], kernel_shape=[K], pads=[1, 1]),
                         helper.make_node("GlobalAveragePool", ["c"], ["y"])],
                        [("x", TensorProto.FLOAT, [N, C, L])],
                        [("y", TensorProto.FLOAT, [N, OC, 1])], {"w": w})
        out, res, inp, out_ent, out_phys, out_raw = _stage_and_run(tmp, p, x)
        xpad = np.pad(x.astype(np.float32), ((0, 0), (0, 0), (1, 1)))
        yconv = np.zeros((N, OC, L), dtype=np.float32)
        for n in range(N):
            for oc in range(OC):
                for ic in range(C):
                    for k in range(K):
                        yconv[n, oc] += xpad[n, ic, k:k + L] * w[oc, ic, k]
        ref = _ref_gap1d(yconv)
        _numeric("gap1d_chain_n2", out, ref)
        _check_io_entry(inp, out_ent, N, C, L, 16, N, OC, 16, "gap1d_chain_n2")
        _check_physical_layout(out_phys, out_raw, ref, N, OC, 16, "gap1d_chain_n2")

        # 9) fallback path L=1100 (> 1024 taps): gather+tile_add, f16 accum
        N, C, L = 1, 5, 1100
        x = rng.standard_normal((N, C, L)).astype(np.float32)
        p = _save_model(tmp, "fb1.onnx",
                        [helper.make_node("GlobalAveragePool", ["x"], ["y"])],
                        [("x", TensorProto.FLOAT, [N, C, L])],
                        [("y", TensorProto.FLOAT, [N, C, 1])], {})
        out, res, inp, out_ent, out_phys, out_raw = _stage_and_run(tmp, p, x)
        ref = _ref_gap1d(x)
        _numeric("gap1d_fallback_n1_l1100", out, ref)
        _check_io_entry(inp, out_ent, N, C, L, 16, N, C, 16, "gap1d_fallback_n1_l1100")
        _check_physical_layout(out_phys, out_raw, ref, N, C, 16, "gap1d_fallback_n1_l1100")
        check("gap1d_fallback_n1_l1100_path", any("gather+tile_add fallback" in n for n in res.notes),
              str(res.notes))

        # 10) fallback path, N=2
        N, C, L = 2, 5, 1100
        x = rng.standard_normal((N, C, L)).astype(np.float32)
        p = _save_model(tmp, "fb2.onnx",
                        [helper.make_node("GlobalAveragePool", ["x"], ["y"])],
                        [("x", TensorProto.FLOAT, [N, C, L])],
                        [("y", TensorProto.FLOAT, [N, C, 1])], {})
        out, res, inp, out_ent, out_phys, out_raw = _stage_and_run(tmp, p, x)
        ref = _ref_gap1d(x)
        _numeric("gap1d_fallback_n2_l1100", out, ref)
        _check_io_entry(inp, out_ent, N, C, L, 16, N, C, 16, "gap1d_fallback_n2_l1100")
        _check_physical_layout(out_phys, out_raw, ref, N, C, 16, "gap1d_fallback_n2_l1100")

        # ---------------------------------------------------------- negatives
        # rank-5 GAP input: fail closed at graph-input registration
        def neg_rank5():
            p = _save_model(tmp, "n5.onnx",
                            [helper.make_node("GlobalAveragePool", ["x"], ["y"])],
                            [("x", TensorProto.FLOAT, [1, 2, 2, 2, 2])],
                            [("y", TensorProto.FLOAT, [1, 2, 1, 1, 1])], {})
            g = import_onnx(p, fold_constants=True, verify=True)
            XL.lower_graph(g, precision="f16")
        _expect_err("rank5", neg_rank5, code="E_LOWERING", substr="unsupported rank 5")

        # NLC rank-3 constant input: with fold_constants=False the GAP node
        # survives and lowering materializes the const as NLC [N,L,C] without
        # the ncl1d marker -> fail closed. (With fold_constants=True the
        # importer constant-folds GAP(const) away, so no GAP node reaches the
        # lowering and no error is raised — that folding is correct behavior.)
        def neg_nlc_const():
            c = rng.standard_normal((1, 5, 13)).astype(np.float32)  # NLC-materialized
            p = _save_model(tmp, "nlc.onnx",
                            [helper.make_node("GlobalAveragePool", ["c"], ["y"])],
                            [], [("y", TensorProto.FLOAT, [1, 5, 1])], {"c": c})
            g = import_onnx(p, fold_constants=False, verify=True)
            XL.lower_graph(g, precision="f16")
        _expect_err("nlc_const", neg_nlc_const, code="E_LOWERING",
                    substr="NLC rank-3 input is not supported")

        # wrong output shape [N,C,2]: importer shape inference rejects
        def neg_wrong_shape():
            p = _save_model(tmp, "nws.onnx",
                            [helper.make_node("GlobalAveragePool", ["x"], ["y"])],
                            [("x", TensorProto.FLOAT, [1, 5, 13])],
                            [("y", TensorProto.FLOAT, [1, 5, 2])], {})
            import_onnx(p, fold_constants=True, verify=True)
        _expect_err("wrong_out_shape", neg_wrong_shape, code="E_SHAPE_INFER",
                    substr="shape inference produced")

        # wrong output channels [N,7,1] for C=5 input: importer rejects
        def neg_wrong_ch():
            p = _save_model(tmp, "nwc.onnx",
                            [helper.make_node("GlobalAveragePool", ["x"], ["y"])],
                            [("x", TensorProto.FLOAT, [1, 5, 13])],
                            [("y", TensorProto.FLOAT, [1, 7, 1])], {})
            import_onnx(p, fold_constants=True, verify=True)
        _expect_err("wrong_out_channels", neg_wrong_ch, code="E_SHAPE_INFER",
                    substr="shape inference produced")

        # f64 lowering precision: fail closed
        def neg_f64_prec():
            p = _save_model(tmp, "nf64.onnx",
                            [helper.make_node("GlobalAveragePool", ["x"], ["y"])],
                            [("x", TensorProto.FLOAT, [1, 5, 13])],
                            [("y", TensorProto.FLOAT, [1, 5, 1])], {})
            g = import_onnx(p, fold_constants=True, verify=True)
            XL.lower_graph(g, precision="f64")
        _expect_err("f64_precision", neg_f64_prec, code="E_LOWERING",
                    substr="unsupported lowering precision")

        # f64 (DOUBLE) graph input dtype: fail closed
        def neg_f64_in():
            p = _save_model(tmp, "nf64in.onnx",
                            [helper.make_node("GlobalAveragePool", ["x"], ["y"])],
                            [("x", TensorProto.DOUBLE, [1, 5, 13])],
                            [("y", TensorProto.DOUBLE, [1, 5, 1])], {})
            g = import_onnx(p, fold_constants=True, verify=True)
            XL.lower_graph(g, precision="f16")
        _expect_err("f64_input", neg_f64_in, code="E_LOWERING", substr="unsupported dtype")

        # f32 precision via compile_model: fail closed (P1 computes f16 only)
        def neg_f32_compile():
            p = _save_model(tmp, "nf32.onnx",
                            [helper.make_node("GlobalAveragePool", ["x"], ["y"])],
                            [("x", TensorProto.FLOAT, [1, 5, 13])],
                            [("y", TensorProto.FLOAT, [1, 5, 1])], {})
            XC.compile_model(p, out_dir=os.path.join(tmp, "o32"),
                             precision="f32", lowering="p1")
        _expect_err("f32_compile", neg_f32_compile, code="E_DTYPE",
                    substr="P1 lowering computes in f16 only")

        # f64 precision via compile_model: fail closed
        def neg_f64_compile():
            p = _save_model(tmp, "nf64c.onnx",
                            [helper.make_node("GlobalAveragePool", ["x"], ["y"])],
                            [("x", TensorProto.FLOAT, [1, 5, 13])],
                            [("y", TensorProto.FLOAT, [1, 5, 1])], {})
            XC.compile_model(p, out_dir=os.path.join(tmp, "o64"),
                             precision="f64", lowering="p1")
        _expect_err("f64_compile", neg_f64_compile, code="E_DTYPE",
                    substr="unsupported --precision")

    print("-" * 60)
    print("gap1d: PASS=%d FAIL=%d  max_abs_error=%.6f (atol=%.0e)" % (PASS, FAIL, MAX_ERR, ATOL))
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())