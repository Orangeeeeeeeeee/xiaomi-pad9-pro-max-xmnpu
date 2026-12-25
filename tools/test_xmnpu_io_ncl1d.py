#!/usr/bin/env python3
"""P1 Stage C boundary IO: rank-3 NCL (Conv1d) pack_input/unpack_output regression.

Scope: host-side boundary helpers in xmnpu_lowering only. Verifies that
``pack_input``/``unpack_output`` honor ``logical_layout == "NCL"`` rank-3 io
entries (Conv1d [N,C,L] logical <-> NHWC [N,1,L,Cp] physical, channel last with
Cp-C zero pad), and that every legacy path (rank-3 NLC "linear", rank-4
NCHW/NHWC, rank-2 NC, missing logical_layout) stays byte-for-byte unchanged.

Coverage:
  - real Conv1d ONNX lowering produces NCL io entries; pack/unpack through the
    real lowerer + legacy xkg interpret staged path matches an independent
    numpy transpose+zero-pad reference bitwise (f16) and round-trips exactly;
  - N=1/N=2, aligned (C=16, Cp=16) and unaligned (Cp>C) channels, varying L,
    seeded random / asymmetric / extreme values, padding region stays zero;
  - hand-constructed Pool1d-equivalent NCL io entry (Pool1d Stage A lowering is
    not in this baseline; fields mirror the ncl1d _io_entry contract);
  - f16 input packing, L=0/C=0 degenerate shapes do not crash;
  - regressions: rank-3 NLC, rank-4 NCHW/NHWC, rank-2 NC bitwise vs old formula;
  - negatives: shape mismatch, unknown rank, mislabeled/inconsistent NCL entry,
    missing fields -> clear ValueError, never a crash.

No device, no NPU, no adb/su. Host-only, offline.
"""
from __future__ import annotations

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
from xmnpu_onnx_importer import import_onnx  # noqa: E402

PASS = 0
FAIL = 0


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
    onnx.checker.check_model(m)
    onnx.save(m, path)
    return path


def _make_conv1d_model(tmp, *, x_shape, w, b=None, stride=1, pads=(0, 0)):
    N, C, Lx = x_shape
    OC, Cg, K = w.shape
    pl, pr = pads
    OL = (Lx + pl + pr - (K - 1) - 1) // stride + 1
    node = helper.make_node("Conv", ["x", "w"] + (["b"] if b is not None else []), ["y"],
                            kernel_shape=[int(K)], strides=[int(stride)],
                            pads=[int(pl), int(pr)])
    inits = {"w": np.asarray(w, np.float32)}
    if b is not None:
        inits["b"] = np.asarray(b, np.float32)
    return _save_model(
        os.path.join(tmp, "m.onnx"), [node],
        [("x", TensorProto.FLOAT, [N, C, Lx])],
        [("y", TensorProto.FLOAT, [N, OC, OL])],
        inits,
    )


def _lower_conv1d(tmp, x_shape, w, b=None, stride=1, pads=(0, 0)):
    """Lower a real Conv1d graph; return (legacy_ir, io_input_entry, io_output_entry)."""
    p = _make_conv1d_model(tmp, x_shape=x_shape, w=w, b=b, stride=stride, pads=pads)
    g = import_onnx(p, fold_constants=True, verify=True)
    res = L.lower_graph(g, precision="f16")
    inp = res.io_layout["inputs"]["x"]
    out_ent = list(res.io_layout["outputs"].values())[0]
    return res.legacy_ir, inp, out_ent


def _ref_pack_ncl(x, N, C, L, Cp):
    """Independent reference: NCL [N,C,L] -> NHWC [N,1,L,Cp] f16 (transpose + zero pad)."""
    ref = np.zeros((N, 1, L, Cp), dtype=np.float16)
    ref[:, 0, :, :C] = np.asarray(x, dtype=np.float16).transpose(0, 2, 1)
    return ref


def _ncl_entry(N, C, Lx, Cp=None, name="x"):
    """Hand-constructed NCL io entry mirroring the ncl1d _io_entry contract."""
    align = L.PAD_ALIGN
    Cp = int(Cp if Cp is not None else
             (align if C <= align else ((C + align - 1) // align) * align))
    return {
        "buffer": "buf_" + name, "dtype": "f16", "logical_name": name,
        "logical_shape": [N, C, Lx], "logical_layout": "NCL",
        "physical_shape": [N, 1, Lx, Cp], "physical_layout": "NHWC",
        "channel_pad": Cp, "channel_logical": C, "direction": "input",
    }


def main():
    tmp = tempfile.mkdtemp(prefix="xmnpu_io_ncl1d_")
    rng = np.random.default_rng(1234)

    # ---------------------------------------------------------------- 1) real Conv1d graph
    x = rng.standard_normal((1, 3, 5), dtype=np.float32)
    w = rng.standard_normal((3, 3, 3), dtype=np.float32)
    b = rng.standard_normal((3,), dtype=np.float32)
    ir, inp, out_ent = _lower_conv1d(tmp, x.shape, w, b, pads=(1, 1))

    check("lowerer emits NCL io entries",
          inp["logical_layout"] == "NCL" and inp["physical_layout"] == "NHWC"
          and out_ent["logical_layout"] == "NCL" and out_ent["physical_layout"] == "NHWC"
          and inp["logical_shape"] == [1, 3, 5] and inp["physical_shape"] == [1, 1, 5, inp["channel_pad"]],
          "inp=%s out=%s" % (inp, out_ent))

    N, C, Lx = inp["logical_shape"]
    Cp = int(inp["channel_pad"])
    raw = L.pack_input(inp, x)
    check("pack_input returns uint8 1-D", raw.dtype == np.uint8 and raw.ndim == 1,
          "dtype=%s ndim=%d" % (raw.dtype, raw.ndim))
    check("pack N=1 byte count == N*1*L*Cp*2", len(raw) == N * 1 * Lx * Cp * 2,
          "len=%d expect=%d" % (len(raw), N * 1 * Lx * Cp * 2))
    ref = _ref_pack_ncl(x, N, C, Lx, Cp)
    check("pack N=1 bitwise vs independent transpose+pad reference",
          raw.tobytes() == ref.astype("<f2").tobytes())
    phys = np.frombuffer(raw, dtype="<f2").reshape(N, 1, Lx, Cp)
    check("pack N=1 padding region zero bytes", not phys[..., C:].any(),
          "pad nonzero")
    out = L.unpack_output(inp, raw)
    check("unpack N=1 shape/dtype/contig",
          out.shape == (N, C, Lx) and out.dtype == np.float32 and out.flags["C_CONTIGUOUS"],
          "shape=%s dtype=%s" % (out.shape, out.dtype))
    check("unpack N=1 roundtrip exact (f16 quantized)",
          np.array_equal(out, x.astype(np.float16).astype(np.float32)))

    # output entry round-trip: pack a synthetic output, unpack via output entry
    No, Co, Lo = out_ent["logical_shape"]
    CpO = int(out_ent["channel_pad"])
    y = rng.standard_normal((No, Co, Lo), dtype=np.float32)
    yraw = L.pack_input(out_ent, y)
    check("output-entry pack byte count", len(yraw) == No * 1 * Lo * CpO * 2,
          "len=%d expect=%d" % (len(yraw), No * 1 * Lo * CpO * 2))
    yout = L.unpack_output(out_ent, yraw)
    check("output-entry roundtrip exact",
          yout.shape == (No, Co, Lo) and np.array_equal(yout, y.astype(np.float16).astype(np.float32)))

    # ------------------------------------------------- 2) staged path through legacy interpret
    # Stage input via pack_input into the legacy IR init, compile + interpret, then
    # unpack the output via unpack_output. Must match the manual-staging path
    # (as done by test_xmnpu_onnx_conv1d) bitwise and the numpy Conv1d reference.
    in_buf = inp["buffer"]
    out_buf = out_ent["buffer"]
    ir2 = dict(ir)
    ir2["inputs"] = [dict(it) for it in ir["inputs"]]
    for it in ir2["inputs"]:
        if it["name"] == in_buf:
            it["init"] = "hex:" + raw.tobytes().hex()
    comp = GC.compile_graph(ir2)
    env = GC.interpret(ir2, comp)
    ob = np.asarray(env[out_buf], dtype=np.uint8)
    got = L.unpack_output(out_ent, ob)

    # manual staging reference (conv1d-test style)
    phys_manual = np.zeros((N, 1, Lx, Cp), dtype=np.float16)
    phys_manual[:, 0, :, :C] = np.asarray(x, dtype=np.float16).transpose(0, 2, 1)
    ir3 = dict(ir)
    ir3["inputs"] = [dict(it) for it in ir["inputs"]]
    for it in ir3["inputs"]:
        if it["name"] == in_buf:
            it["init"] = "hex:" + phys_manual.astype("<f2").tobytes().hex()
    comp3 = GC.compile_graph(ir3)
    env3 = GC.interpret(ir3, comp3)
    ob_manual = np.asarray(env3[out_buf], dtype=np.uint8)

    check("staged path: pack_input staging == manual staging bitwise",
          ob.tobytes() == ob_manual.tobytes())

    # independent numpy fp32 Conv1d reference (stride 1, pad 1, k=3)
    xp = np.pad(x.astype(np.float32), ((0, 0), (0, 0), (1, 1)))
    refy = np.zeros((N, w.shape[0], Lo), dtype=np.float32)
    for n in range(N):
        for oc in range(w.shape[0]):
            for l in range(Lo):
                refy[n, oc, l] = float(np.sum(xp[n, :, l:l + 3] * w[oc])) \
                    + (float(b[oc]) if b is not None else 0.0)
    err = float(np.max(np.abs(got - refy)))
    check("staged path numeric vs numpy Conv1d (max_abs=%.4g)" % err,
          got.shape == (No, Co, Lo) and err <= 2e-2, "max_abs=%g" % err)

    # ------------------------------------------------------------- 3) N=2 batch
    x2 = rng.standard_normal((2, 3, 7), dtype=np.float32)
    w2 = rng.standard_normal((4, 3, 3), dtype=np.float32)
    b2 = rng.standard_normal((4,), dtype=np.float32)
    _, inp2, out2 = _lower_conv1d(tmp, x2.shape, w2, b2, pads=(1, 1))
    N2, C2, L2 = inp2["logical_shape"]
    Cp2 = int(inp2["channel_pad"])
    raw2 = L.pack_input(inp2, x2)
    ref2 = _ref_pack_ncl(x2, N2, C2, L2, Cp2)
    check("pack N=2 bitwise + byte count",
          len(raw2) == N2 * 1 * L2 * Cp2 * 2 and raw2.tobytes() == ref2.astype("<f2").tobytes())
    phys2 = np.frombuffer(raw2, dtype="<f2").reshape(N2, 1, L2, Cp2)
    check("pack N=2 per-batch padding zero", not phys2[..., C2:].any())
    out2arr = L.unpack_output(inp2, raw2)
    check("unpack N=2 roundtrip exact",
          out2arr.shape == (N2, C2, L2)
          and np.array_equal(out2arr, x2.astype(np.float16).astype(np.float32)))

    # ------------------------------------------------- 4) aligned C=16 (Cp == C)
    x16 = rng.standard_normal((1, 16, 9), dtype=np.float32)
    w16 = rng.standard_normal((2, 16, 3), dtype=np.float32)
    _, inp16, _ = _lower_conv1d(tmp, x16.shape, w16)
    Cp16 = int(inp16["channel_pad"])
    raw16 = L.pack_input(inp16, x16)
    ref16 = _ref_pack_ncl(x16, 1, 16, 9, Cp16)
    check("aligned C=16 pack bitwise (Cp==C, no pad bytes)",
          len(raw16) == 1 * 1 * 9 * Cp16 * 2 and raw16.tobytes() == ref16.astype("<f2").tobytes())
    out16 = L.unpack_output(inp16, raw16)
    check("aligned C=16 roundtrip exact",
          np.array_equal(out16, x16.astype(np.float16).astype(np.float32)))

    # ------------------------------------------------- 5) unaligned C=5 (Cp>C), varying L
    for Lx in (1, 4, 13):
        x5 = rng.standard_normal((1, 5, Lx), dtype=np.float32) * 3.0
        ent5 = _ncl_entry(1, 5, Lx)
        Cp5 = int(ent5["channel_pad"])
        raw5 = L.pack_input(ent5, x5)
        ref5 = _ref_pack_ncl(x5, 1, 5, Lx, Cp5)
        check("unaligned C=5 L=%d pack bitwise (Cp=%d>C)" % (Lx, Cp5),
              len(raw5) == 1 * 1 * Lx * Cp5 * 2 and raw5.tobytes() == ref5.astype("<f2").tobytes())
        phys5 = np.frombuffer(raw5, dtype="<f2").reshape(1, 1, Lx, Cp5)
        check("unaligned C=5 L=%d pad zero" % Lx, not phys5[..., 5:].any())
        out5 = L.unpack_output(ent5, raw5)
        check("unaligned C=5 L=%d roundtrip exact" % Lx,
              out5.shape == (1, 5, Lx) and np.array_equal(out5, x5.astype(np.float16).astype(np.float32)))

    # ------------------------------------------------- 6) asymmetric / extreme values
    xasym = np.array([[[1.0, -2.5, 0.0, 3.14159, -0.001]],
                      [[-7.25, 100.0, -1e-4, 0.5, 42.0]]], dtype=np.float32)  # N=2, C=1, L=5
    ent_asym = _ncl_entry(2, 1, 5)
    raw_asym = L.pack_input(ent_asym, xasym)
    ref_asym = _ref_pack_ncl(xasym, 2, 1, 5, int(ent_asym["channel_pad"]))
    check("asymmetric/extreme pack bitwise",
          raw_asym.tobytes() == ref_asym.astype("<f2").tobytes())
    out_asym = L.unpack_output(ent_asym, raw_asym)
    check("asymmetric/extreme roundtrip exact",
          np.array_equal(out_asym, xasym.astype(np.float16).astype(np.float32)))

    # NaN / inf survive f16 pack-unpack (bitwise pattern preserved)
    xnan = np.array([[[np.nan, np.inf, -np.inf, 1.0, np.nan]]], dtype=np.float32)
    ent_nan = _ncl_entry(1, 1, 5)
    raw_nan = L.pack_input(ent_nan, xnan)
    out_nan = L.unpack_output(ent_nan, raw_nan)
    check("NaN/inf pack-unpack pattern preserved",
          np.array_equal(out_nan.view(np.uint32).reshape(1, 1, 5),
                         xnan.astype(np.float16).astype(np.float32).view(np.uint32).reshape(1, 1, 5)))

    # ------------------------------------------------- 7) f16 input to pack_input
    x_f16 = rng.standard_normal((1, 3, 5), dtype=np.float32).astype(np.float16)
    ent_f16 = _ncl_entry(1, 3, 5)
    raw_f16 = L.pack_input(ent_f16, x_f16)
    raw_f32 = L.pack_input(ent_f16, x_f16.astype(np.float32))
    check("f16 input packs identically to f32 input (lossless roundtrip)",
          raw_f16.tobytes() == raw_f32.tobytes())

    # ------------------------------------------------- 8) degenerate L=0 / C=0
    ent_L0 = _ncl_entry(1, 3, 0)
    raw_L0 = L.pack_input(ent_L0, np.zeros((1, 3, 0), dtype=np.float32))
    out_L0 = L.unpack_output(ent_L0, raw_L0)
    check("L=0 does not crash, empty roundtrip",
          len(raw_L0) == 0 and out_L0.shape == (1, 3, 0))
    ent_C0 = _ncl_entry(1, 0, 4)
    raw_C0 = L.pack_input(ent_C0, np.zeros((1, 0, 4), dtype=np.float32))
    out_C0 = L.unpack_output(ent_C0, raw_C0)
    check("C=0 does not crash, empty roundtrip",
          len(raw_C0) == 1 * 1 * 4 * int(ent_C0["channel_pad"]) * 2
          and out_C0.shape == (1, 0, 4) and not out_C0.size)

    # ------------------------------------------------- 9) hand-constructed Pool1d-equivalent entry
    # Pool1d Stage A lowering is not in this baseline (Round82); the entry below
    # mirrors the ncl1d _io_entry contract verified against the real Conv1d graph.
    ent_pool = _ncl_entry(2, 4, 6, name="p")
    xp = rng.standard_normal((2, 4, 6), dtype=np.float32)
    raw_pool = L.pack_input(ent_pool, xp)
    ref_pool = _ref_pack_ncl(xp, 2, 4, 6, int(ent_pool["channel_pad"]))
    check("Pool1d-equivalent NCL entry pack bitwise",
          len(raw_pool) == 2 * 1 * 6 * int(ent_pool["channel_pad"]) * 2
          and raw_pool.tobytes() == ref_pool.astype("<f2").tobytes())
    out_pool = L.unpack_output(ent_pool, raw_pool)
    check("Pool1d-equivalent NCL entry roundtrip exact",
          out_pool.shape == (2, 4, 6) and np.array_equal(out_pool, xp.astype(np.float16).astype(np.float32)))

    # ------------------------------------------------- 10) regressions: legacy paths unchanged
    # rank-3 NLC ("linear") — old formula: phys [N,L,Cp], last-dim pad
    ent_nlc = {"buffer": "b", "dtype": "f16", "logical_name": "x",
               "logical_shape": [1, 8, 5], "logical_layout": "linear",
               "physical_shape": [1, 8, 16], "physical_layout": "linear",
               "channel_pad": 16, "channel_logical": 5, "direction": "input"}
    y = rng.standard_normal((1, 8, 5), dtype=np.float32)
    raw_nlc = L.pack_input(ent_nlc, y)
    ref_nlc = np.zeros((1, 8, 16), dtype=np.float16)
    ref_nlc[:, :, :5] = y.astype(np.float16)
    check("rank-3 NLC pack bitwise unchanged",
          raw_nlc.tobytes() == ref_nlc.astype("<f2").tobytes())
    check("rank-3 NLC roundtrip unchanged",
          np.array_equal(L.unpack_output(ent_nlc, raw_nlc), y.astype(np.float16).astype(np.float32)))

    # rank-3 entry WITHOUT logical_layout field -> old NLC behavior
    ent_nold = {k: v for k, v in ent_nlc.items() if k != "logical_layout"}
    raw_nold = L.pack_input(ent_nold, y)
    check("rank-3 missing logical_layout -> NLC behavior unchanged",
          raw_nold.tobytes() == raw_nlc.tobytes()
          and np.array_equal(L.unpack_output(ent_nold, raw_nold),
                             L.unpack_output(ent_nlc, raw_nlc)))

    # rank-4 NCHW / NHWC
    ent_nchw = {"buffer": "b", "dtype": "f16", "logical_name": "x",
                "logical_shape": [1, 3, 4, 4], "logical_layout": "NCHW",
                "physical_shape": [1, 4, 4, 16], "physical_layout": "NHWC",
                "channel_pad": 16, "channel_logical": 3, "direction": "input"}
    z = rng.standard_normal((1, 3, 4, 4), dtype=np.float32)
    raw_nchw = L.pack_input(ent_nchw, z)
    ref_nchw = np.zeros((1, 4, 4, 16), dtype=np.float16)
    ref_nchw[..., :3] = np.transpose(z, (0, 2, 3, 1)).astype(np.float16)
    check("rank-4 NCHW pack bitwise unchanged",
          raw_nchw.tobytes() == ref_nchw.astype("<f2").tobytes())
    check("rank-4 NCHW roundtrip unchanged",
          np.array_equal(L.unpack_output(ent_nchw, raw_nchw), z.astype(np.float16).astype(np.float32)))

    ent_nhwc = {"buffer": "b", "dtype": "f16", "logical_name": "x",
                "logical_shape": [1, 4, 4, 3], "logical_layout": "NHWC",
                "physical_shape": [1, 4, 4, 16], "physical_layout": "NHWC",
                "channel_pad": 16, "channel_logical": 3, "direction": "input"}
    raw_nhwc = L.pack_input(ent_nhwc, z.transpose(0, 2, 3, 1))
    ref_nhwc = np.zeros((1, 4, 4, 16), dtype=np.float16)
    ref_nhwc[..., :3] = z.transpose(0, 2, 3, 1).astype(np.float16)
    check("rank-4 NHWC pack bitwise unchanged",
          raw_nhwc.tobytes() == ref_nhwc.astype("<f2").tobytes())
    check("rank-4 NHWC roundtrip unchanged",
          np.array_equal(L.unpack_output(ent_nhwc, raw_nhwc),
                        z.transpose(0, 2, 3, 1).astype(np.float16).astype(np.float32)))

    # rank-2 NC
    ent_nc = {"buffer": "b", "dtype": "f16", "logical_name": "x",
              "logical_shape": [2, 5], "logical_layout": "NC",
              "physical_shape": [2, 16], "physical_layout": "NC",
              "channel_pad": 16, "channel_logical": 5, "direction": "input"}
    v = rng.standard_normal((2, 5), dtype=np.float32)
    raw_nc = L.pack_input(ent_nc, v)
    ref_nc = np.zeros((2, 16), dtype=np.float16)
    ref_nc[:, :5] = v.astype(np.float16)
    check("rank-2 NC pack bitwise unchanged",
          raw_nc.tobytes() == ref_nc.astype("<f2").tobytes())
    check("rank-2 NC roundtrip unchanged",
          np.array_equal(L.unpack_output(ent_nc, raw_nc), v.astype(np.float16).astype(np.float32)))

    # ------------------------------------------------- 11) negatives -> clear ValueError
    def _expect_value_error(name, fn):
        try:
            fn()
        except ValueError as exc:
            check(name, True)
            return
        except Exception as exc:  # noqa: BLE001
            check(name, False, "raised %s: %s" % (type(exc).__name__, exc))
            return
        check(name, False, "no exception raised")

    _expect_value_error("negative: input shape mismatch -> ValueError",
                        lambda: L.pack_input(inp, np.zeros((1, 3, 6), dtype=np.float32)))
    _expect_value_error("negative: unknown rank 5 -> ValueError",
                        lambda: L.pack_input({"logical_shape": [1, 2, 3, 4, 5], "channel_pad": 16},
                                             np.zeros((1, 2, 3, 4, 5), dtype=np.float32)))
    _expect_value_error("negative: unknown rank 1 -> ValueError",
                        lambda: L.pack_input({"logical_shape": [8], "channel_pad": 16},
                                             np.zeros((8,), dtype=np.float32)))
    _expect_value_error("negative: NCL mislabeled physical_shape -> ValueError",
                        lambda: L.pack_input({"logical_shape": [1, 3, 5], "logical_layout": "NCL",
                                              "physical_shape": [1, 5, 3, 16], "channel_pad": 16},
                                             np.zeros((1, 3, 5), dtype=np.float32)))
    _expect_value_error("negative: NCL channel_pad < C -> ValueError",
                        lambda: L.pack_input({"logical_shape": [1, 3, 5], "logical_layout": "NCL",
                                              "physical_shape": [1, 1, 5, 2], "channel_pad": 2},
                                             np.zeros((1, 3, 5), dtype=np.float32)))
    _expect_value_error("negative: missing logical_shape -> ValueError",
                        lambda: L.pack_input({"logical_layout": "NCL", "channel_pad": 16},
                                             np.zeros((1, 3, 5), dtype=np.float32)))
    _expect_value_error("negative: missing channel_pad -> ValueError",
                        lambda: L.pack_input({"logical_shape": [1, 3, 5], "logical_layout": "NCL"},
                                             np.zeros((1, 3, 5), dtype=np.float32)))
    _expect_value_error("negative: unpack missing channel_pad -> ValueError",
                        lambda: L.unpack_output({"logical_shape": [1, 3, 5], "logical_layout": "NCL"},
                                                np.zeros(160, dtype=np.uint8)))
    _expect_value_error("negative: unpack unknown rank -> ValueError",
                        lambda: L.unpack_output({"logical_shape": [1, 2, 3, 4, 5], "channel_pad": 16},
                                                np.zeros(10, dtype=np.uint8)))
    _expect_value_error("negative: unpack NCL mislabeled physical_shape -> ValueError",
                        lambda: L.unpack_output({"logical_shape": [1, 3, 5], "logical_layout": "NCL",
                                                 "physical_shape": [1, 5, 3, 16], "channel_pad": 16},
                                                np.zeros(320, dtype=np.uint8)))

    print("\nRESULT: %d passed, %d failed" % (PASS, FAIL))
    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())