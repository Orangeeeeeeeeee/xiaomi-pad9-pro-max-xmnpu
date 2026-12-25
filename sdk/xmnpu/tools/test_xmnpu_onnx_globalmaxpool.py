#!/usr/bin/env python3
"""P1 Stage A: ONNX rank-4 NCHW GlobalMaxPool f16 host-lowering regression.

Scope: rank-4 NCHW [N,C,H,W] GlobalMaxPool, f16 compute, static shape, N>=1,
output [N,C,1,1] on physical NHWC [N,1,1,Cp] (Cp=align16(C)).  The lowering
reuses the ReduceMax spatial-reduction primitive (xmnpu_ops.reduce_f16
mode="max", outer=N, D=H*W, inner=Cp) — the same expansion as ReduceMax
axes={2,3} keepdims=1 — so NaN/tie semantics match the existing ReduceMax path
(tile_max_f16 -> np.maximum, NaN propagates; the importer folds GlobalMaxPool
with np.max, which also propagates NaN).  No new kernel/ELF/plan ABI.

Contract covered (import_onnx -> lower_graph(f16) -> compile -> interpret):
  * N=1/2/3 batches; C aligned (Cp==C) and padded (Cp>C); non-square H/W and
    H=1 / W=1; H=W=1 (D=1 reduce fast path); negative / mixed / zero values.
  * NCHW graph input (physical NHWC) and NHWC graph input routed through the
    existing Transpose [0,3,1,2] -> NCHW zero-copy view (same as GAP).
  * graph input/output io_entry logical/physical layout + channel_pad.
  * NaN propagation (input NaN -> output NaN at that channel), matching the
    importer's np.max fold and the ReduceMax primitive.
  * f32 graph input is staged into the f16 physical buffer (P1 internal
    compute is always f16); reference is the f16-rounded input max.

Negatives (structured fail-closed, no silent truncation / attribute ignored):
  * rank-5 3-D global pooling        -> E_LOWERING (graph input rank 5)
  * rank-3 NCL bad output shape      -> E_SHAPE_INFER (rank-3 NCL GMP itself is
    supported since Stage B; full rank-3 coverage lives in
    test_xmnpu_onnx_gmp1d.py — this negative pins the output-shape gate)
  * f64 graph input                  -> E_LOWERING (unsupported dtype)
  * dynamic (unresolved) shape       -> E_DYNAMIC_SHAPE (importer)
  * wrong declared output shape      -> E_SHAPE_INFER (import shape inference)
  * unsupported attribute            -> E_ATTR_VALUE (importer check_attrs)
  * NHWC logical input view          -> E_LOWERING (transpose to NCHW first)

Run:  tools/mlvenv/bin/python tools/test_xmnpu_onnx_globalmaxpool.py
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


def _gmp_model(path, in_name, in_dt, in_shape, out_name, out_dt, out_shape, extra_nodes=None):
    """Single-GlobalMaxPool model (optionally with extra_nodes before it)."""
    nodes = list(extra_nodes or [])
    nodes.append(helper.make_node("GlobalMaxPool", [in_name], [out_name]))
    return _save_model(path, nodes,
                       [(in_name, in_dt, in_shape)],
                       [(out_name, out_dt, out_shape)])


def _ref_gmp(x: np.ndarray) -> np.ndarray:
    """Independent explicit NumPy reference: max over the spatial dims (H, W).

    Computed in fp32 from the (f16) input.  Max is exact in f16 (the result is
    one of the input values, no accumulation), so the f16 lowering must match
    this reference bit-for-bit.  NaN propagates (np.max semantics).
    """
    a = np.asarray(x, dtype=np.float32)
    N, C, H, W = a.shape
    flat = a.reshape(N, C, H * W)
    return flat.max(axis=2).reshape(N, C, 1, 1)


def _run_gmp(model_path, x, out_name, in_name="x"):
    """Import -> lower(f16) -> compile -> interpret; return (out_ent, logical fp32).

    Stages the graph input through pack_input (logical NCHW/NHWC -> physical
    NHWC f16) and unpacks the output through unpack_output, asserting the
    Stage A io contract (physical NHWC, channel_pad) for both ends.
    """
    g = import_onnx(model_path, fold_constants=True, verify=True)
    res = L.lower_graph(g, precision="f16")
    inp = res.io_layout["inputs"][in_name]
    out_ent = res.io_layout["outputs"][out_name]
    check("io input layout %s" % in_name,
          inp["logical_layout"] in ("NCHW", "NHWC") and inp["physical_layout"] == "NHWC",
          "%r" % (inp,))
    check("io output layout",
          out_ent["logical_layout"] == "NCHW" and out_ent["physical_layout"] == "NHWC",
          "%r" % (out_ent,))
    check("io output channel_pad",
          int(out_ent["channel_pad"]) == L._align(int(out_ent["logical_shape"][1])),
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
    tmp = tempfile.mkdtemp(prefix="xmnpu_gmp_")
    try:
        # ---------------------------------------------------------------- positives
        # (N, C, H, W): batch variety, C aligned vs padded, non-square, H=1, W=1, D=1
        cases = [
            ("n1_c16_4x4", (1, 16, 4, 4)),    # Cp==C (aligned)
            ("n2_c5_3x4", (2, 5, 3, 4)),      # Cp=16 > C (padded), non-square
            ("n3_c7_1x8", (3, 7, 1, 8)),      # N=3, H=1, Cp=16 > C
            ("n2_c16_1x1", (2, 16, 1, 1)),    # D=1 reduce fast path
            ("n1_c3_7x7", (1, 3, 7, 7)),      # D=49 reduce tree, Cp=16 > C
            ("n2_c32_5x6", (2, 32, 5, 6)),    # Cp==C==32 (aligned, larger C)
        ]
        for tag, shape in cases:
            N, C, H, W = shape
            x = rng.standard_normal(shape).astype(np.float16)
            x[0, 0, 0, 0] = np.float16(-3.0e4)          # extreme negative
            if N > 1:
                x[N - 1, C - 1, H - 1, W - 1] = np.float16(3.0e4)  # extreme positive
            x[0, min(1, C - 1), 0, 0] = np.float16(0.0)  # zero
            ref = _ref_gmp(x)
            path = _gmp_model(os.path.join(tmp, tag + ".onnx"),
                              "x", TensorProto.FLOAT16, list(shape),
                              "y", TensorProto.FLOAT16, [N, C, 1, 1])
            _, got = _run_gmp(path, x, out_name="y")
            check("%s shape" % tag, got.shape == (N, C, 1, 1), str(got.shape))
            err = _max_err(got, ref)
            check("%s numeric (max exact in f16)" % tag, err == 0.0, "max_abs=%.6g" % err)

        # negative / mixed values explicit sweep (all-negative, all-positive, zero)
        for tag, gen in [
            ("all_neg", lambda s: -np.abs(rng.standard_normal(s)).astype(np.float16) - np.float16(0.5)),
            ("all_pos", lambda s: np.abs(rng.standard_normal(s)).astype(np.float16) + np.float16(0.5)),
            ("zeros", lambda s: np.zeros(s, dtype=np.float16)),
        ]:
            shape = (2, 6, 3, 5)
            x = gen(shape)
            ref = _ref_gmp(x)
            path = _gmp_model(os.path.join(tmp, tag + ".onnx"),
                              "x", TensorProto.FLOAT16, list(shape),
                              "y", TensorProto.FLOAT16, [2, 6, 1, 1])
            _, got = _run_gmp(path, x, out_name="y")
            err = _max_err(got, ref)
            check("%s numeric" % tag, err == 0.0, "max_abs=%.6g" % err)

        # NHWC graph input routed through Transpose [0,3,1,2] -> NCHW view
        N, H, W, C = 2, 3, 4, 5
        x_nhwc = rng.standard_normal((N, H, W, C)).astype(np.float16)
        ref_nhwc = _ref_gmp(x_nhwc.transpose(0, 3, 1, 2))  # interpret as NCHW [N,C,H,W]
        path = _save_model(os.path.join(tmp, "nhwc_transpose.onnx"),
                           [helper.make_node("Transpose", ["x"], ["xt"], perm=[0, 3, 1, 2]),
                            helper.make_node("GlobalMaxPool", ["xt"], ["y"])],
                           [("x", TensorProto.FLOAT16, [N, H, W, C])],
                           [("y", TensorProto.FLOAT16, [N, C, 1, 1])])
        _, got = _run_gmp(path, x_nhwc, out_name="y")
        check("nhwc_transpose shape", got.shape == (N, C, 1, 1), str(got.shape))
        err = _max_err(got, ref_nhwc)
        check("nhwc_transpose numeric", err == 0.0, "max_abs=%.6g" % err)

        # NaN propagation: a NaN anywhere in a channel's spatial window -> NaN output
        shape = (1, 3, 2, 3)
        x_nan = rng.standard_normal(shape).astype(np.float16)
        x_nan[0, 1, 0, 0] = np.nan
        ref_nan = _ref_gmp(x_nan)
        path = _gmp_model(os.path.join(tmp, "nan.onnx"),
                          "x", TensorProto.FLOAT16, list(shape),
                          "y", TensorProto.FLOAT16, [1, 3, 1, 1])
        _, got = _run_gmp(path, x_nan, out_name="y")
        check("nan propagates (ch1 NaN)", bool(np.isnan(got[0, 1, 0, 0])), str(got.ravel()))
        check("nan matches reference positions",
              np.array_equal(np.isnan(got), np.isnan(ref_nan)),
              "got %r ref %r" % (got.ravel(), ref_nan.ravel()))
        check("nan non-NaN channels exact",
              _max_err(got[~np.isnan(got)], ref_nan[~np.isnan(ref_nan)]) == 0.0)

        # f32 graph input staged into f16 physical buffer; reference = f16-rounded max
        shape = (2, 5, 3, 4)
        x_f32 = rng.standard_normal(shape).astype(np.float32)
        ref_f32 = _ref_gmp(x_f32.astype(np.float16))
        path = _gmp_model(os.path.join(tmp, "f32_in.onnx"),
                          "x", TensorProto.FLOAT, list(shape),
                          "y", TensorProto.FLOAT, [2, 5, 1, 1])
        _, got = _run_gmp(path, x_f32, out_name="y")
        check("f32_in shape", got.shape == (2, 5, 1, 1), str(got.shape))
        err = _max_err(got, ref_f32)
        check("f32_in numeric (f16 exact max)", err == 0.0, "max_abs=%.6g" % err)

        # chained GlobalMaxPool -> GlobalMaxPool (idempotent on [N,C,1,1], D=1)
        shape = (2, 5, 3, 4)
        x = rng.standard_normal(shape).astype(np.float16)
        ref = _ref_gmp(x)
        path = _save_model(os.path.join(tmp, "chain.onnx"),
                           [helper.make_node("GlobalMaxPool", ["x"], ["g1"]),
                            helper.make_node("GlobalMaxPool", ["g1"], ["y"])],
                           [("x", TensorProto.FLOAT16, list(shape))],
                           [("y", TensorProto.FLOAT16, [2, 5, 1, 1])])
        _, got = _run_gmp(path, x, out_name="y")
        err = _max_err(got, ref)
        check("chain idempotent numeric", err == 0.0, "max_abs=%.6g" % err)

        # ---------------------------------------------------------------- negatives
        def _rank5():
            _gmp_model(os.path.join(tmp, "neg_rank5.onnx"),
                       "x", TensorProto.FLOAT16, [1, 2, 3, 4, 5],
                       "y", TensorProto.FLOAT16, [1, 2, 1, 1, 1])
            g = import_onnx(os.path.join(tmp, "neg_rank5.onnx"), fold_constants=True, verify=True)
            L.lower_graph(g, precision="f16")

        def _rank3_badout():
            # rank-3 NCL [1,4,8] GMP is supported (Stage B); a wrong declared
            # output shape [1,4,2] must still fail closed at import shape inference.
            _gmp_model(os.path.join(tmp, "neg_rank3_badout.onnx"),
                       "x", TensorProto.FLOAT16, [1, 4, 8],
                       "y", TensorProto.FLOAT16, [1, 4, 2])
            g = import_onnx(os.path.join(tmp, "neg_rank3_badout.onnx"), fold_constants=True, verify=True)
            L.lower_graph(g, precision="f16")

        def _f64():
            _gmp_model(os.path.join(tmp, "neg_f64.onnx"),
                       "x", TensorProto.DOUBLE, [1, 4, 3, 3],
                       "y", TensorProto.DOUBLE, [1, 4, 1, 1])
            g = import_onnx(os.path.join(tmp, "neg_f64.onnx"), fold_constants=True, verify=True)
            L.lower_graph(g, precision="f16")

        def _dynamic():
            _gmp_model(os.path.join(tmp, "neg_dynamic.onnx"),
                       "x", TensorProto.FLOAT16, [None, 4, 3, 3],
                       "y", TensorProto.FLOAT16, [None, 4, 1, 1])
            g = import_onnx(os.path.join(tmp, "neg_dynamic.onnx"), fold_constants=True, verify=True)
            L.lower_graph(g, precision="f16")

        def _badout_spatial():
            _gmp_model(os.path.join(tmp, "neg_badout.onnx"),
                       "x", TensorProto.FLOAT16, [1, 4, 3, 3],
                       "y", TensorProto.FLOAT16, [1, 4, 2, 2])
            g = import_onnx(os.path.join(tmp, "neg_badout.onnx"), fold_constants=True, verify=True)
            L.lower_graph(g, precision="f16")

        def _badout_rank2():
            _gmp_model(os.path.join(tmp, "neg_badout2.onnx"),
                       "x", TensorProto.FLOAT16, [1, 4, 3, 3],
                       "y", TensorProto.FLOAT16, [1, 4])
            g = import_onnx(os.path.join(tmp, "neg_badout2.onnx"), fold_constants=True, verify=True)
            L.lower_graph(g, precision="f16")

        def _bad_attr():
            # GlobalMaxPool has no ONNX attributes; any attribute is rejected.
            # Bypass the ONNX checker (which rejects unknown attrs) so the
            # importer's check_attrs(()) gate is exercised.
            _save_model(os.path.join(tmp, "neg_attr.onnx"),
                        [helper.make_node("GlobalMaxPool", ["x"], ["y"], kernel_shape=[3, 3])],
                        [("x", TensorProto.FLOAT16, [1, 4, 3, 3])],
                        [("y", TensorProto.FLOAT16, [1, 4, 1, 1])], do_check=False)
            g = import_onnx(os.path.join(tmp, "neg_attr.onnx"), fold_constants=True, verify=True)
            L.lower_graph(g, precision="f16")

        def _nhwc_view():
            # NCHW -> Transpose [0,2,3,1] -> NHWC logical view -> GlobalMaxPool
            _save_model(os.path.join(tmp, "neg_nhwcview.onnx"),
                        [helper.make_node("Transpose", ["x"], ["xn"], perm=[0, 2, 3, 1]),
                         helper.make_node("GlobalMaxPool", ["xn"], ["y"])],
                        [("x", TensorProto.FLOAT16, [2, 5, 3, 4])],
                        [("y", TensorProto.FLOAT16, [2, 3, 1, 1])])
            g = import_onnx(os.path.join(tmp, "neg_nhwcview.onnx"), fold_constants=True, verify=True)
            L.lower_graph(g, precision="f16")

        expect_err("neg rank5", _rank5, ("E_LOWERING", "E_SHAPE_INFER"))
        expect_err("neg rank3 badout", _rank3_badout, ("E_SHAPE_INFER",))
        expect_err("neg f64", _f64, ("E_LOWERING",))
        expect_err("neg dynamic", _dynamic, ("E_DYNAMIC_SHAPE",))
        expect_err("neg badout spatial", _badout_spatial, ("E_SHAPE_INFER",))
        expect_err("neg badout rank2", _badout_rank2, ("E_SHAPE_INFER",))
        expect_err("neg bad attr", _bad_attr, ("E_ATTR_VALUE",))
        expect_err("neg nhwc logical view", _nhwc_view, ("E_LOWERING",))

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