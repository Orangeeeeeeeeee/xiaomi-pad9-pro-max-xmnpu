#!/usr/bin/env python3
"""P1 Stage B: ONNX rank-3 NCL (1-D) GlobalMaxPool f16 host-lowering regression.

Scope: rank-3 NCL [N,C,L] GlobalMaxPool, f16 compute, static shape, N>=1,
output logical [N,C,1] on physical NHWC [N,1,1,Cp] (Cp=align16(C)).  The
lowering reuses the ReduceMax spatial-reduction primitive (xmnpu_ops.reduce_f16
mode="max", outer=N, D=L, inner=Cp) over the lifted NHWC buffer [N,1,L,Cp] —
the same expansion as ReduceMax axes={2,3} keepdims=1 — so NaN/tie semantics
match the existing ReduceMax path (tile_max_f16 -> np.maximum, NaN propagates;
the importer folds GlobalMaxPool with np.max, which also propagates NaN).
No new kernel/ELF/plan ABI; the rank-4 NCHW GMP behavior is unchanged.

Contract covered (import_onnx -> lower_graph(f16) -> compile -> interpret):
  * N=1/2/3 batches; C aligned (Cp==C) and padded (Cp>C); L=1 (D=1 reduce fast
    path), non-power-of-2 L, odd L (reduce tree with a tail row), long L=520
    (deep reduce tree); negative / mixed / zero / extreme values.
  * NCL graph input staged through pack_input (logical NCL -> physical NHWC
    [N,1,L,Cp]) and output unpacked through unpack_output (physical -> logical
    NCL f32); io_entry logical/physical layout + channel_pad asserted at both
    ends (Stage C NCL boundary helpers).
  * NaN propagation (input NaN -> output NaN at that channel), matching the
    importer's np.max fold and the ReduceMax primitive.
  * f32 graph input is staged into the f16 physical buffer (P1 internal
    compute is always f16); reference is the f16-rounded input max.
  * chained GlobalMaxPool -> GlobalMaxPool (idempotent on [N,C,1], D=1).
  * rank-4 NCHW GMP regression spot-check (unchanged Stage A behavior).

Negatives (structured fail-closed, no silent truncation / attribute ignored):
  * rank-5 3-D global pooling        -> E_LOWERING (graph input rank 5)
  * f64 graph input                  -> E_LOWERING (unsupported dtype)
  * dynamic (unresolved) shape       -> E_DYNAMIC_SHAPE (importer)
  * wrong declared output shape      -> E_SHAPE_INFER (import shape inference)
  * const NLC rank-3 buffer -> GMP   -> E_LOWERING (needs the NCL lifted buffer)

Positive swap view (since Q15/R108): rank-3 NLC -> Transpose [0,2,1] -> NCL
is a zero-copy logical re-label, so GlobalMaxPool over the resulting NCL L axis
(= the original NLC C axis) lowers and matches the exact f16 max reference.

Run:  tools/mlvenv/bin/python tools/test_xmnpu_onnx_gmp1d.py
"""
from __future__ import annotations

import copy
import os
import shutil
import sys
import tempfile

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
TOOLS = os.path.join(ROOT, "tools")
if TOOLS not in sys.path:
    sys.path.insert(0, TOOLS)

import xmnpu_graph_compiler as GC  # noqa: E402
import xmnpu_lowering as L  # noqa: E402
from xmnpu_ir import XmnpuError  # noqa: E402
from xmnpu_onnx_importer import import_onnx  # noqa: E402

PASS = 0
FAIL = 0
FAILURES: list = []


def check(name: str, cond: bool, detail: str = "") -> None:
    global PASS, FAIL
    if cond:
        PASS += 1
        print("PASS  %s" % name)
    else:
        FAIL += 1
        FAILURES.append(name)
        print("FAIL  %s  %s" % (name, detail))


def _save_model(path, nodes, inputs, outputs, inits=None, opset=13, do_check=True):
    """inputs/outputs are lists of (name, TensorProto dtype, shape)."""
    graph = helper.make_graph(
        nodes, "g",
        [helper.make_tensor_value_info(n, dt, shp) for n, dt, shp in inputs],
        [helper.make_tensor_value_info(n, dt, shp) for n, dt, shp in outputs],
        [numpy_helper.from_array(np.asarray(arr), name=nm) for nm, arr in (inits or {}).items()],
    )
    m = helper.make_model(graph, opset_imports=[helper.make_opsetid("", opset)])
    if do_check:
        onnx.checker.check_model(m)
    onnx.save(m, path)
    return path


def _gmp1d_model(path, in_name, in_dt, in_shape, out_name, out_dt, out_shape, extra_nodes=None):
    """Single-GlobalMaxPool model (optionally with extra_nodes before it)."""
    nodes = list(extra_nodes or [])
    nodes.append(helper.make_node("GlobalMaxPool", [in_name], [out_name]))
    return _save_model(path, nodes,
                       [(in_name, in_dt, in_shape)],
                       [(out_name, out_dt, out_shape)])


def _ref_gmp1d(x: np.ndarray) -> np.ndarray:
    """Independent explicit NumPy fp32 reference: max over the L axis.

    Explicit per-(n,c) loop over L (no reshape/axis tricks), computed in fp32
    from the (f16) input.  Max is exact in f16 (the result is one of the input
    values, no accumulation), so the f16 lowering must match this reference
    bit-for-bit.  NaN propagates (np.max semantics: any NaN -> NaN).
    """
    a = np.asarray(x, dtype=np.float32)
    N, C, L = a.shape
    out = np.zeros((N, C), dtype=np.float32)
    for n in range(N):
        for c in range(C):
            m = a[n, c, 0]
            for l in range(1, L):
                v = a[n, c, l]
                if np.isnan(m) or np.isnan(v):
                    m = np.float32(np.nan)
                elif v > m:
                    m = v
            out[n, c] = m
    return out.reshape(N, C, 1)


def _ref_gmp4(x: np.ndarray) -> np.ndarray:
    """Independent explicit NumPy fp32 reference for the rank-4 spot-check."""
    a = np.asarray(x, dtype=np.float32)
    N, C, H, W = a.shape
    out = np.zeros((N, C), dtype=np.float32)
    for n in range(N):
        for c in range(C):
            m = a[n, c, 0, 0]
            for h in range(H):
                for w in range(W):
                    v = a[n, c, h, w]
                    if np.isnan(m) or np.isnan(v):
                        m = np.float32(np.nan)
                    elif v > m:
                        m = v
            out[n, c] = m
    return out.reshape(N, C, 1, 1)


def _run_gmp1d(model_path, x, out_name, in_name="x"):
    """Import -> lower(f16) -> compile -> interpret; return (out_ent, logical fp32).

    Stages the rank-3 NCL graph input through pack_input (logical NCL [N,C,L]
    -> physical NHWC [N,1,L,Cp] f16) and unpacks the output through
    unpack_output (physical -> logical NCL [N,C,1] f32), asserting the Stage B
    io contract (NCL logical / NHWC physical, channel_pad) for both ends.
    """
    g = import_onnx(model_path, fold_constants=True, verify=True)
    res = L.lower_graph(g, precision="f16")
    inp = res.io_layout["inputs"][in_name]
    out_ent = res.io_layout["outputs"][out_name]
    N, C, Lseq = (int(d) for d in x.shape)
    Cp = L._align(C)
    check("io input NCL contract %s" % in_name,
          inp["logical_layout"] == "NCL" and inp["physical_layout"] == "NHWC"
          and [int(d) for d in inp["logical_shape"]] == [N, C, Lseq]
          and [int(d) for d in inp["physical_shape"]] == [N, 1, Lseq, Cp]
          and int(inp["channel_pad"]) == Cp and int(inp["channel_logical"]) == C,
          "%r" % (inp,))
    check("io output NCL contract",
          out_ent["logical_layout"] == "NCL" and out_ent["physical_layout"] == "NHWC"
          and [int(d) for d in out_ent["logical_shape"]] == [N, C, 1]
          and [int(d) for d in out_ent["physical_shape"]] == [N, 1, 1, Cp]
          and int(out_ent["channel_pad"]) == Cp,
          "%r" % (out_ent,))
    phys = L.pack_input(inp, x)
    ir = copy.deepcopy(res.legacy_ir)
    patched = False
    for it in ir["inputs"]:
        if it["name"] == inp["buffer"]:
            it["init"] = "hex:" + np.asarray(phys, dtype=np.uint8).tobytes().hex()
            patched = True
    check("io input staged", patched, "buffer %r not found in ir inputs" % inp["buffer"])
    comp = GC.compile_graph(ir)
    env = GC.interpret(ir, comp)
    got = L.unpack_output(out_ent, env[out_ent["buffer"]])
    return out_ent, got


def _run_gmp4(model_path, x, out_name, in_name="x"):
    """Rank-4 NCHW spot-check runner (unchanged Stage A behavior)."""
    g = import_onnx(model_path, fold_constants=True, verify=True)
    res = L.lower_graph(g, precision="f16")
    inp = res.io_layout["inputs"][in_name]
    out_ent = res.io_layout["outputs"][out_name]
    check("io rank4 input layout",
          inp["logical_layout"] in ("NCHW", "NHWC") and inp["physical_layout"] == "NHWC",
          "%r" % (inp,))
    check("io rank4 output layout",
          out_ent["logical_layout"] == "NCHW" and out_ent["physical_layout"] == "NHWC",
          "%r" % (out_ent,))
    phys = L.pack_input(inp, x)
    ir = copy.deepcopy(res.legacy_ir)
    for it in ir["inputs"]:
        if it["name"] == inp["buffer"]:
            it["init"] = "hex:" + np.asarray(phys, dtype=np.uint8).tobytes().hex()
    comp = GC.compile_graph(ir)
    env = GC.interpret(ir, comp)
    got = L.unpack_output(out_ent, env[out_ent["buffer"]])
    return out_ent, got


def _max_err(a: np.ndarray, b: np.ndarray) -> float:
    """Max abs diff treating NaN==NaN as 0 and NaN vs non-NaN as inf."""
    a = np.asarray(a, dtype=np.float32)
    b = np.asarray(b, dtype=np.float32)
    an, bn = np.isnan(a), np.isnan(b)
    if not np.array_equal(an, bn):
        return float("inf")
    d = np.abs(a[~an] - b[~an])
    return float(np.max(d)) if d.size else 0.0


def expect_err(name, fn, codes):
    try:
        fn()
    except XmnpuError as e:
        check(name, e.code in codes, "got %s (want one of %r): %s" % (e.code, codes, str(e)[:120]))
        return
    except Exception as e:  # noqa: BLE001
        check(name, False, "unexpected %s: %s" % (type(e).__name__, str(e)[:120]))
        return
    check(name, False, "no error raised (want one of %r)" % (codes,))


def main():
    rng = np.random.default_rng(20261226)
    tmp = tempfile.mkdtemp(prefix="xmnpu_gmp1d_")
    try:
        # ---------------------------------------------------------------- positives
        # (N, C, L): batch variety, C aligned vs padded, L=1 / non-power-of-2 /
        # odd (tree tail) / long (deep tree)
        cases = [
            ("n1_c16_l8", (1, 16, 8)),      # Cp==C (aligned), power-of-2 L
            ("n2_c5_l12", (2, 5, 12)),      # Cp=16 > C (padded), non-power-of-2 L
            ("n3_c7_l1", (3, 7, 1)),        # N=3, L=1 (D=1 reduce fast path)
            ("n1_c3_l49", (1, 3, 49)),      # odd L, reduce tree with tail row
            ("n2_c6_l64", (2, 6, 64)),      # power-of-2 L, Cp=16 > C
            ("n2_c32_l520", (2, 32, 520)),  # long L, deep reduce tree (multi-band)
        ]
        for tag, shape in cases:
            N, C, Lseq = shape
            x = rng.standard_normal(shape).astype(np.float16)
            x[0, 0, 0] = np.float16(-3.0e4)               # extreme negative
            if N > 1:
                x[N - 1, C - 1, Lseq - 1] = np.float16(3.0e4)  # extreme positive
            x[0, min(1, C - 1), 0] = np.float16(0.0)      # zero
            ref = _ref_gmp1d(x)
            path = _gmp1d_model(os.path.join(tmp, tag + ".onnx"),
                                "x", TensorProto.FLOAT16, list(shape),
                                "y", TensorProto.FLOAT16, [N, C, 1])
            _, got = _run_gmp1d(path, x, out_name="y")
            check("%s shape" % tag, got.shape == (N, C, 1), str(got.shape))
            err = _max_err(got, ref)
            check("%s numeric (max exact in f16)" % tag, err == 0.0, "max_abs=%.6g" % err)

        # negative / mixed values explicit sweep (all-negative, all-positive, zero)
        for tag, gen in [
            ("all_neg", lambda s: -np.abs(rng.standard_normal(s)).astype(np.float16) - np.float16(0.5)),
            ("all_pos", lambda s: np.abs(rng.standard_normal(s)).astype(np.float16) + np.float16(0.5)),
            ("zeros", lambda s: np.zeros(s, dtype=np.float16)),
        ]:
            shape = (2, 6, 15)
            x = gen(shape)
            ref = _ref_gmp1d(x)
            path = _gmp1d_model(os.path.join(tmp, tag + ".onnx"),
                                "x", TensorProto.FLOAT16, list(shape),
                                "y", TensorProto.FLOAT16, [2, 6, 1])
            _, got = _run_gmp1d(path, x, out_name="y")
            err = _max_err(got, ref)
            check("%s numeric" % tag, err == 0.0, "max_abs=%.6g" % err)

        # NaN propagation: a NaN anywhere in a channel's L window -> NaN output
        shape = (1, 3, 5)
        x_nan = rng.standard_normal(shape).astype(np.float16)
        x_nan[0, 1, 2] = np.nan
        ref_nan = _ref_gmp1d(x_nan)
        path = _gmp1d_model(os.path.join(tmp, "nan.onnx"),
                            "x", TensorProto.FLOAT16, list(shape),
                            "y", TensorProto.FLOAT16, [1, 3, 1])
        _, got = _run_gmp1d(path, x_nan, out_name="y")
        check("nan propagates (ch1 NaN)", bool(np.isnan(got[0, 1, 0])), str(got.ravel()))
        check("nan matches reference positions",
              np.array_equal(np.isnan(got), np.isnan(ref_nan)),
              "got %r ref %r" % (got.ravel(), ref_nan.ravel()))
        check("nan non-NaN channels exact",
              _max_err(got[~np.isnan(got)], ref_nan[~np.isnan(ref_nan)]) == 0.0)

        # f32 graph input staged into f16 physical buffer; reference = f16-rounded max
        shape = (2, 5, 12)
        x_f32 = rng.standard_normal(shape).astype(np.float32)
        ref_f32 = _ref_gmp1d(x_f32.astype(np.float16))
        path = _gmp1d_model(os.path.join(tmp, "f32_in.onnx"),
                            "x", TensorProto.FLOAT, list(shape),
                            "y", TensorProto.FLOAT, [2, 5, 1])
        _, got = _run_gmp1d(path, x_f32, out_name="y")
        check("f32_in shape", got.shape == (2, 5, 1), str(got.shape))
        err = _max_err(got, ref_f32)
        check("f32_in numeric (f16 exact max)", err == 0.0, "max_abs=%.6g" % err)

        # chained GlobalMaxPool -> GlobalMaxPool (idempotent on [N,C,1], D=1)
        shape = (2, 5, 12)
        x = rng.standard_normal(shape).astype(np.float16)
        ref = _ref_gmp1d(x)
        path = _save_model(os.path.join(tmp, "chain.onnx"),
                           [helper.make_node("GlobalMaxPool", ["x"], ["g1"]),
                            helper.make_node("GlobalMaxPool", ["g1"], ["y"])],
                           [("x", TensorProto.FLOAT16, list(shape))],
                           [("y", TensorProto.FLOAT16, [2, 5, 1])])
        _, got = _run_gmp1d(path, x, out_name="y")
        check("chain shape", got.shape == (2, 5, 1), str(got.shape))
        err = _max_err(got, ref)
        check("chain idempotent numeric", err == 0.0, "max_abs=%.6g" % err)

        # ---------------------------------------------------------------- rank-4 regression spot-check
        for tag, shape in [("r4_n2_c5_3x4", (2, 5, 3, 4)), ("r4_n1_c16_1x1", (1, 16, 1, 1))]:
            N, C, H, W = shape
            x = rng.standard_normal(shape).astype(np.float16)
            x[0, 0, 0, 0] = np.float16(-3.0e4)
            ref = _ref_gmp4(x)
            path = _save_model(os.path.join(tmp, tag + ".onnx"),
                               [helper.make_node("GlobalMaxPool", ["x"], ["y"])],
                               [("x", TensorProto.FLOAT16, list(shape))],
                               [("y", TensorProto.FLOAT16, [N, C, 1, 1])])
            _, got = _run_gmp4(path, x, out_name="y")
            check("%s shape" % tag, got.shape == (N, C, 1, 1), str(got.shape))
            err = _max_err(got, ref)
            check("%s numeric (rank-4 unchanged)" % tag, err == 0.0, "max_abs=%.6g" % err)

        # rank-3 channel-swap view (NLC -> Transpose [0,2,1] -> NCL) is supported
        # since Q15/R108 (zero-copy logical re-label): GlobalMaxPool reduces the
        # resulting NCL L axis = the original NLC C axis; max is exact in f16.
        x_sw = rng.standard_normal((1, 4, 8)).astype(np.float16)
        x_sw[0, 0, 0] = np.float16(-3.0e4)
        x_sw[0, 3, 7] = np.float16(3.0e4)
        path_sw = _save_model(os.path.join(tmp, "swap_view.onnx"),
                              [helper.make_node("Transpose", ["x"], ["xt"], perm=[0, 2, 1]),
                               helper.make_node("GlobalMaxPool", ["xt"], ["y"])],
                              [("x", TensorProto.FLOAT16, [1, 4, 8])],
                              [("y", TensorProto.FLOAT16, [1, 8, 1])])
        g_sw = import_onnx(path_sw, fold_constants=True, verify=True)
        res_sw = L.lower_graph(g_sw, precision="f16")
        inp_sw = res_sw.io_layout["inputs"]["x"]
        out_sw = res_sw.io_layout["outputs"]["y"]
        phys_sw = L.pack_input(inp_sw, x_sw)
        ir_sw = copy.deepcopy(res_sw.legacy_ir)
        for it in ir_sw["inputs"]:
            if it["name"] == inp_sw["buffer"]:
                it["init"] = "hex:" + np.asarray(phys_sw, dtype=np.uint8).tobytes().hex()
        env_sw = GC.interpret(ir_sw, GC.compile_graph(ir_sw))
        got_sw = L.unpack_output(out_sw, env_sw[out_sw["buffer"]])
        ref_sw = x_sw.astype(np.float32).max(axis=1).reshape(1, 8, 1)
        err_sw = _max_err(got_sw, ref_sw)
        check("swap view (NLC->Transpose->NCL) supported exact",
              got_sw.shape == (1, 8, 1) and err_sw == 0.0,
              "shape=%r max_abs=%.6g" % (got_sw.shape, err_sw))

        # ---------------------------------------------------------------- negatives
        def _rank5():
            _gmp1d_model(os.path.join(tmp, "neg_rank5.onnx"),
                         "x", TensorProto.FLOAT16, [1, 2, 3, 4, 5],
                         "y", TensorProto.FLOAT16, [1, 2, 1, 1, 1])
            g = import_onnx(os.path.join(tmp, "neg_rank5.onnx"), fold_constants=True, verify=True)
            L.lower_graph(g, precision="f16")

        def _f64():
            _gmp1d_model(os.path.join(tmp, "neg_f64.onnx"),
                         "x", TensorProto.DOUBLE, [1, 4, 8],
                         "y", TensorProto.DOUBLE, [1, 4, 1])
            g = import_onnx(os.path.join(tmp, "neg_f64.onnx"), fold_constants=True, verify=True)
            L.lower_graph(g, precision="f16")

        def _dynamic():
            _gmp1d_model(os.path.join(tmp, "neg_dynamic.onnx"),
                         "x", TensorProto.FLOAT16, [None, 4, 8],
                         "y", TensorProto.FLOAT16, [None, 4, 1])
            g = import_onnx(os.path.join(tmp, "neg_dynamic.onnx"), fold_constants=True, verify=True)
            L.lower_graph(g, precision="f16")

        def _badout_dim():
            # rank-3 NCL is supported; a wrong declared output dim must fail closed.
            _gmp1d_model(os.path.join(tmp, "neg_badout_dim.onnx"),
                         "x", TensorProto.FLOAT16, [1, 4, 8],
                         "y", TensorProto.FLOAT16, [1, 4, 2])
            g = import_onnx(os.path.join(tmp, "neg_badout_dim.onnx"), fold_constants=True, verify=True)
            L.lower_graph(g, precision="f16")

        def _badout_rank2():
            _gmp1d_model(os.path.join(tmp, "neg_badout2.onnx"),
                         "x", TensorProto.FLOAT16, [1, 4, 8],
                         "y", TensorProto.FLOAT16, [1, 4])
            g = import_onnx(os.path.join(tmp, "neg_badout2.onnx"), fold_constants=True, verify=True)
            L.lower_graph(g, precision="f16")

        def _const_nlc():
            # A constant rank-3 buffer is materialized as plain NLC (rank-3
            # default, no ncl1d); GlobalMaxPool requires the NCL lifted buffer
            # -> fail closed.  fold_constants=False is required so the importer
            # does NOT constant-fold GlobalMaxPool(const) away before lowering
            # (with folding on, the node is folded and never reaches lowering).
            const = rng.standard_normal((1, 4, 8)).astype(np.float16)
            _save_model(os.path.join(tmp, "neg_const_nlc.onnx"),
                        [helper.make_node("Constant", [], ["k"],
                                          value=numpy_helper.from_array(const, "k")),
                         helper.make_node("GlobalMaxPool", ["k"], ["y"])],
                        [],
                        [("y", TensorProto.FLOAT16, [1, 4, 1])])
            g = import_onnx(os.path.join(tmp, "neg_const_nlc.onnx"), fold_constants=False, verify=True)
            L.lower_graph(g, precision="f16")

        expect_err("neg rank5", _rank5, ("E_LOWERING", "E_SHAPE_INFER"))
        expect_err("neg f64", _f64, ("E_LOWERING",))
        expect_err("neg dynamic", _dynamic, ("E_DYNAMIC_SHAPE",))
        expect_err("neg badout dim", _badout_dim, ("E_SHAPE_INFER",))
        expect_err("neg badout rank2", _badout_rank2, ("E_SHAPE_INFER",))
        expect_err("neg const NLC buffer", _const_nlc, ("E_LOWERING",))

        # ---------------------------------------------------------------- lowering table
        check("GlobalMaxPool in LOWERING_OPS", "GlobalMaxPool" in L.LOWERING_OPS,
              "missing from lowering table")
        check("GlobalMaxPool category pool",
              L.LOWERING_OPS.get("GlobalMaxPool", {}).get("category") == "pool")
        check("lowering_supported_ops includes GlobalMaxPool",
              "GlobalMaxPool" in L.lowering_supported_ops())

    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    print("\n%d/%d passed" % (PASS, PASS + FAIL))
    if FAILURES:
        print("failures: %s" % ", ".join(FAILURES))
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
