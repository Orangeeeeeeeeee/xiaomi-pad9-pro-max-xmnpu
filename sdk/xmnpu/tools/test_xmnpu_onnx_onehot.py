#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Host-only tests for P1 OneHot MVP (importer + IR interpret, no lowering/device).

Cross-checks against an independent numpy reference and, when available,
``onnx.reference.ReferenceEvaluator``. Fixed random seed for the statistical
host check.
"""
from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / "tools"
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

import xmnpu_ir as IR  # noqa: E402
import xmnpu_onnx_importer as IM  # noqa: E402
import xmnpu_lowering as L  # noqa: E402

try:
    from onnx.reference import ReferenceEvaluator  # type: ignore
except ImportError:
    ReferenceEvaluator = None  # type: ignore

PASS = FAIL = 0
_TMPDIR = os.environ.get("TMPDIR", "/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/.tmp_qwen_range_onehot")
os.makedirs(_TMPDIR, exist_ok=True)
os.environ.setdefault("TMPDIR", _TMPDIR)
tempfile.tempdir = _TMPDIR

# IR dtype name -> (TensorProto elem, numpy dtype)
TP = {
    "f32": (TensorProto.FLOAT, np.float32),
    "f64": (TensorProto.DOUBLE, np.float64),
    "f16": (TensorProto.FLOAT16, np.float16),
    "i16": (TensorProto.INT16, np.int16),
    "i32": (TensorProto.INT32, np.int32),
    "i64": (TensorProto.INT64, np.int64),
}

SEED = 20261226


def test(name, fn):
    global PASS, FAIL
    try:
        fn()
        print("  [PASS] %s" % name)
        PASS += 1
    except Exception as e:
        print("  [FAIL] %s: %s" % (name, e))
        FAIL += 1


def _np_onehot_ref(indices, depth, off, on, axis, dtype):
    """Independent numpy reference for ONNX OneHot (verified against
    onnx.reference.ReferenceEvaluator and IR.onehot_host on 300 random cases)."""
    idx = np.asarray(indices)
    rank = idx.ndim
    a = axis if axis >= 0 else axis + rank + 1
    wrapped = np.where(idx < 0, idx + depth, idx)
    valid = (wrapped >= 0) & (wrapped < depth)
    flat = np.full(idx.shape + (depth,), off, dtype=dtype)
    batch = np.arange(idx.size)
    idx_flat = idx.reshape(-1)
    wrapped_flat = wrapped.reshape(-1)
    valid_flat = valid.reshape(-1)
    flat2 = flat.reshape(-1, depth)
    flat2[batch[valid_flat], wrapped_flat[valid_flat]] = on
    flat = flat2.reshape(idx.shape + (depth,))
    return np.moveaxis(flat, -1, a)


def _mk_onehot_model(dt_idx, dt_val, indices, depth, values, axis=None, *,
                     dt_depth="i64", indices_input=False, depth_input=False,
                     values_input=False, idx_shape=None, opset=17):
    tp_idx, npdt_idx = TP[dt_idx]
    tp_val, npdt_val = TP[dt_val]
    tp_dep, npdt_dep = TP[dt_depth]
    idx_arr = np.asarray(indices, dtype=npdt_idx)
    rank = idx_arr.ndim
    axis_eff = -1 if axis is None else axis
    a = axis_eff if axis_eff >= 0 else axis_eff + rank + 1
    out_shape = tuple(idx_arr.shape[:a]) + (int(depth),) + tuple(idx_arr.shape[a:])
    inits = []
    inputs = []
    if indices_input:
        shape = idx_shape if idx_shape is not None else list(idx_arr.shape)
        inputs.append(helper.make_tensor_value_info("idx", tp_idx, shape))
    else:
        inits.append(numpy_helper.from_array(idx_arr, "idx"))
    if depth_input:
        inputs.append(helper.make_tensor_value_info("dep", tp_dep, []))
    else:
        inits.append(numpy_helper.from_array(np.array(depth, dtype=npdt_dep), "dep"))
    if values_input:
        vshape = list(np.asarray(values).shape)
        inputs.append(helper.make_tensor_value_info("val", tp_val, vshape))
    else:
        inits.append(numpy_helper.from_array(np.asarray(values, dtype=npdt_val), "val"))
    attrs = {} if axis is None else {"axis": int(axis)}
    node = helper.make_node("OneHot", ["idx", "dep", "val"], ["y"], **attrs)
    g = helper.make_graph([node], "onehot_g", inputs,
                          [helper.make_tensor_value_info("y", tp_val, list(out_shape))],
                          initializer=inits)
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", opset)])
    m.ir_version = 8
    onnx.checker.check_model(m)
    return m


def _assert_onehot(dt_idx, dt_val, indices, depth, values, axis=None, *, dt_depth="i64"):
    """Import + fold + interpret; compare against independent numpy reference
    (and ReferenceEvaluator when available). All inputs constant -> folded."""
    tp_val, npdt_val = TP[dt_val]
    m = _mk_onehot_model(dt_idx, dt_val, indices, depth, values, axis, dt_depth=dt_depth)
    gi = IM.import_onnx(m.SerializeToString())
    assert not any(nd.op == "OneHot" for nd in gi.nodes), "OneHot with const inputs should fold"
    y = gi.interpret({})["y"]
    off, on = float(np.asarray(values).reshape(-1)[0]), float(np.asarray(values).reshape(-1)[1])
    want = _np_onehot_ref(indices, depth, off, on, -1 if axis is None else axis, npdt_val)
    assert y.dtype == npdt_val, (dt_val, y.dtype)
    assert y.shape == want.shape, (dt_val, y.shape, want.shape)
    np.testing.assert_array_equal(y, want)
    if ReferenceEvaluator is not None:
        yr = ReferenceEvaluator(m).run(None, {})[0]
        assert yr.shape == want.shape, (dt_val, yr.shape, want.shape)
        np.testing.assert_array_equal(yr, want)
    return y


# ---------------------------------------------------------------------------
# Positive cases
# ---------------------------------------------------------------------------

def test_onehot_f32_basic():
    _assert_onehot("i64", "f32", [0, 1, 2], 3, [0.0, 1.0])


def test_onehot_negative_index_wrap():
    # -1 wraps to depth-1; -depth wraps to 0
    _assert_onehot("i64", "f32", [-1, -3, 0], 3, [0.0, 1.0])


def test_onehot_out_of_range_all_off():
    # index >= depth (and < -depth) matches no position -> all off_value
    _assert_onehot("i64", "f32", [3, 4, -4], 3, [7.0, 2.0])


def test_onehot_dynamic_indices_interpret():
    # indices as a graph input (dynamic values, static shape) -> node kept,
    # Graph.interpret recomputes it from the feed.
    m = _mk_onehot_model("i64", "f32", [0, 1, 2, 3], 3, [0.0, 1.0], indices_input=True)
    gi = IM.import_onnx(m.SerializeToString())
    assert any(nd.op == "OneHot" for nd in gi.nodes), "OneHot with dynamic indices should be kept"
    y = gi.interpret({"idx": np.array([0, 1, -1, 5], dtype=np.int64)})["y"]
    want = _np_onehot_ref([0, 1, -1, 5], 3, 0.0, 1.0, -1, np.float32)
    assert y.shape == want.shape, (y.shape, want.shape)
    np.testing.assert_array_equal(y, want)
    if ReferenceEvaluator is not None:
        yr = ReferenceEvaluator(m).run(None, {"idx": np.array([0, 1, -1, 5], dtype=np.int64)})[0]
        np.testing.assert_array_equal(yr, want)


def test_onehot_axis_zero():
    _assert_onehot("i64", "f32", [0, 1, 2], 3, [0.0, 1.0], axis=0)


def test_onehot_axis_default_minus_one():
    # axis omitted -> default -1 (same as explicit -1)
    _assert_onehot("i64", "f32", [0, 1, 2], 3, [0.0, 1.0], axis=None)
    _assert_onehot("i64", "f32", [0, 1, 2], 3, [0.0, 1.0], axis=-1)


def test_onehot_axis_middle_rank2():
    # rank-2 indices, axis=1 (middle): output (2, depth, 2)
    idx = [[0, -1], [4, 1]]
    _assert_onehot("i64", "f32", idx, 3, [0.0, 1.0], axis=1)


def test_onehot_i32_indices():
    _assert_onehot("i32", "f32", [0, 1, 2], 4, [0.0, 1.0])


def test_onehot_f16_values():
    _assert_onehot("i64", "f16", [0, 1, 2], 3, [0.0, 1.0])


def test_onehot_depth_i32():
    _assert_onehot("i64", "f32", [0, 1, 2], 3, [0.0, 1.0], dt_depth="i32")


def test_onehot_values_f64():
    _assert_onehot("i64", "f64", [0, 1, 2], 3, [0.0, 1.0])


def test_onehot_host_matches_numpy_reference():
    # Statistical check of onehot_host against the independent numpy reference
    # (fixed seed; ranks 0-2, all axes, negative/out-of-range indices).
    rng = np.random.default_rng(SEED)
    mismatches = 0
    for _ in range(500):
        rank = int(rng.integers(0, 3))
        shape = tuple(int(rng.integers(1, 4)) for _ in range(rank))
        depth = int(rng.integers(1, 6))
        idx = rng.integers(-depth - 1, 2 * depth, size=shape).astype(np.int64)
        axis = int(rng.integers(-(rank + 1), rank + 1))
        off = float(rng.uniform(-1, 1))
        on = float(rng.uniform(-1, 1))
        got = IR.onehot_host(idx, depth, np.array([off, on], dtype=np.float32), axis)
        want = _np_onehot_ref(idx, depth, off, on, axis, np.float32)
        if got.shape != want.shape or not np.array_equal(got, want):
            mismatches += 1
    assert mismatches == 0, "onehot_host mismatched numpy reference on %d/500 cases" % mismatches


# ---------------------------------------------------------------------------
# Negative cases (fail-closed diagnostics)
# ---------------------------------------------------------------------------

def test_depth_non_constant_rejected():
    m = _mk_onehot_model("i64", "f32", [0, 1, 2], 3, [0.0, 1.0], depth_input=True)
    try:
        IM.import_onnx(m.SerializeToString())
        assert False, "non-constant depth should be rejected"
    except IR.XmnpuError as e:
        assert e.code == "E_DYNAMIC_SHAPE", (e.code, e.message)


def test_depth_non_positive_rejected():
    m = _mk_onehot_model("i64", "f32", [0], 0, [0.0, 1.0])
    try:
        IM.import_onnx(m.SerializeToString())
        assert False, "depth <= 0 should be rejected"
    except IR.XmnpuError as e:
        assert e.code == "E_ATTR_VALUE", (e.code, e.message)


def test_depth_dtype_rejected():
    # depth as float -> E_DTYPE (must be int32/int64)
    m = _mk_onehot_model("i64", "f32", [0, 1, 2], 3, [0.0, 1.0], dt_depth="f32")
    try:
        IM.import_onnx(m.SerializeToString())
        assert False, "float depth should be rejected"
    except IR.XmnpuError as e:
        assert e.code == "E_DTYPE", (e.code, e.message)


def test_values_shape_rejected():
    # values with 3 elements -> E_SHAPE_INFER (must be 1-D length 2)
    m = _mk_onehot_model("i64", "f32", [0, 1, 2], 3, [0.0, 1.0, 2.0])
    try:
        IM.import_onnx(m.SerializeToString())
        assert False, "values length != 2 should be rejected"
    except IR.XmnpuError as e:
        assert e.code == "E_SHAPE_INFER", (e.code, e.message)


def test_indices_dtype_rejected():
    # indices as float -> E_DTYPE (must be int32/int64)
    m = _mk_onehot_model("f32", "f32", [0.0, 1.0], 3, [0.0, 1.0])
    try:
        IM.import_onnx(m.SerializeToString())
        assert False, "float indices should be rejected"
    except IR.XmnpuError as e:
        assert e.code == "E_DTYPE", (e.code, e.message)


def test_axis_out_of_range_rejected():
    # rank-1 indices: valid raw axis in [-2, 2]; axis=3 -> E_ATTR_VALUE
    m = _mk_onehot_model("i64", "f32", [0, 1, 2], 3, [0.0, 1.0], axis=3)
    try:
        IM.import_onnx(m.SerializeToString())
        assert False, "axis out of range should be rejected"
    except IR.XmnpuError as e:
        assert e.code == "E_ATTR_VALUE", (e.code, e.message)


def test_indices_dynamic_shape_rejected():
    # indices graph input with an unresolved dimension -> E_DYNAMIC_SHAPE
    m = _mk_onehot_model("i64", "f32", [0, 1, 2], 3, [0.0, 1.0],
                         indices_input=True, idx_shape=[None])
    try:
        IM.import_onnx(m.SerializeToString())
        assert False, "dynamic-shape indices should be rejected"
    except IR.XmnpuError as e:
        assert e.code == "E_DYNAMIC_SHAPE", (e.code, e.message)


def test_values_non_constant_rejected():
    m = _mk_onehot_model("i64", "f32", [0, 1, 2], 3, [0.0, 1.0], values_input=True)
    try:
        IM.import_onnx(m.SerializeToString())
        assert False, "non-constant values should be rejected"
    except IR.XmnpuError as e:
        assert e.code == "E_DYNAMIC_SHAPE", (e.code, e.message)


def test_lowering_fail_closed():
    # fold disabled keeps the OneHot node; lowering must fail closed (E_LOWERING).
    m = _mk_onehot_model("i64", "f32", [0, 1, 2], 3, [0.0, 1.0])
    gi = IM.import_onnx(m.SerializeToString(), fold_constants=False)
    assert any(nd.op == "OneHot" for nd in gi.nodes)
    try:
        L.lower_graph(gi)
        assert False, "lowering should fail-closed for OneHot"
    except IR.XmnpuError as e:
        assert e.code == "E_LOWERING", (e.code, e.message)
        assert "OneHot" in e.message, e.message


def main():
    print("=== OneHot host MVP ===")
    test("onehot f32 basic", test_onehot_f32_basic)
    test("onehot negative index wrap", test_onehot_negative_index_wrap)
    test("onehot out-of-range all off", test_onehot_out_of_range_all_off)
    test("onehot dynamic indices interpret", test_onehot_dynamic_indices_interpret)
    test("onehot axis=0", test_onehot_axis_zero)
    test("onehot axis default -1", test_onehot_axis_default_minus_one)
    test("onehot axis middle rank2", test_onehot_axis_middle_rank2)
    test("onehot i32 indices", test_onehot_i32_indices)
    test("onehot f16 values", test_onehot_f16_values)
    test("onehot depth i32", test_onehot_depth_i32)
    test("onehot values f64", test_onehot_values_f64)
    test("onehot_host vs numpy reference", test_onehot_host_matches_numpy_reference)
    test("depth non-constant rejected", test_depth_non_constant_rejected)
    test("depth non-positive rejected", test_depth_non_positive_rejected)
    test("depth dtype rejected", test_depth_dtype_rejected)
    test("values shape rejected", test_values_shape_rejected)
    test("indices dtype rejected", test_indices_dtype_rejected)
    test("axis out-of-range rejected", test_axis_out_of_range_rejected)
    test("indices dynamic shape rejected", test_indices_dynamic_shape_rejected)
    test("values non-constant rejected", test_values_non_constant_rejected)
    test("lowering fail-closed", test_lowering_fail_closed)
    print("RESULT %d/%d passed, %d failed" % (PASS, PASS + FAIL, FAIL))
    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
