#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Host-only tests for P1 Range MVP (importer + IR interpret, no lowering/device).

Cross-checks against an independent numpy reference (``np.arange``) and, when
available, ``onnx.reference.ReferenceEvaluator``. Fixed random seed for the
statistical length/host checks.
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


def _mk_range_model(dt, start, limit, delta, *, out_len=None, opset=17):
    """Build a Range model whose start/limit/delta are initializers (constants)."""
    tp, npdt = TP[dt]
    inits = [
        numpy_helper.from_array(np.array([start], dtype=npdt), "s"),
        numpy_helper.from_array(np.array([limit], dtype=npdt), "l"),
        numpy_helper.from_array(np.array([delta], dtype=npdt), "d"),
    ]
    node = helper.make_node("Range", ["s", "l", "d"], ["y"])
    if out_len is None:
        out_len = len(np.arange(start, limit, delta))
    g = helper.make_graph([node], "range_g", [],
                          [helper.make_tensor_value_info("y", tp, [out_len])],
                          initializer=inits)
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", opset)])
    m.ir_version = 8
    onnx.checker.check_model(m)
    return m


def _assert_range(dt, start, limit, delta, *, atol=0.0):
    """Import + fold + interpret; compare against numpy reference (and ReferenceEvaluator)."""
    tp, npdt = TP[dt]
    m = _mk_range_model(dt, start, limit, delta)
    gi = IM.import_onnx(m.SerializeToString())
    # all inputs constant -> folded to a constant (no Range node remains)
    assert not any(nd.op == "Range" for nd in gi.nodes), "Range with const inputs should fold"
    y = gi.interpret({})["y"]
    want = np.arange(start, limit, delta).astype(npdt)
    assert y.dtype == npdt, (dt, y.dtype)
    assert y.shape == want.shape, (dt, y.shape, want.shape)
    if np.issubdtype(npdt, np.floating):
        np.testing.assert_allclose(y.astype(np.float64), want.astype(np.float64), atol=atol, rtol=0)
    else:
        np.testing.assert_array_equal(y, want)
    if ReferenceEvaluator is not None:
        yr = ReferenceEvaluator(m).run(None, {})[0]
        assert yr.shape == want.shape, (dt, yr.shape, want.shape)
        if np.issubdtype(npdt, np.floating):
            np.testing.assert_allclose(yr.astype(np.float64), want.astype(np.float64), atol=atol, rtol=0)
        else:
            np.testing.assert_array_equal(yr, want)
    return y


# ---------------------------------------------------------------------------
# Positive cases
# ---------------------------------------------------------------------------

def test_range_f32_basic():
    _assert_range("f32", 0.0, 5.0, 1.0)


def test_range_f32_fractional_delta():
    _assert_range("f32", 0.0, 1.0, 0.25)


def test_range_f64():
    _assert_range("f64", -2.0, 2.0, 0.5)


def test_range_f16():
    # f16 is not in the schema's T list, but the checker accepts it and the
    # reference computes it (float64 intermediate -> cast); we match that.
    _assert_range("f16", 0.0, 1.0, 0.25)


def test_range_i32():
    _assert_range("i32", 0, 5, 2)


def test_range_i64():
    _assert_range("i64", -3, 4, 1)


def test_range_i16():
    _assert_range("i16", 0, 6, 3)


def test_range_negative_step():
    _assert_range("i32", 5, 0, -1)
    _assert_range("f32", 2.0, -2.0, -1.0)


def test_range_empty():
    # start == limit -> empty; limit beyond start with opposite-sign delta -> empty
    _assert_range("i32", 5, 5, 1)
    _assert_range("f32", 0.0, 5.0, -1.0)


def test_range_interpret_path_fold_disabled():
    # fold_constants=False keeps the Range node; Graph.interpret recomputes it.
    m = _mk_range_model("f32", 0.0, 5.0, 1.0)
    gi = IM.import_onnx(m.SerializeToString(), fold_constants=False)
    assert any(nd.op == "Range" for nd in gi.nodes), "Range node should be kept when folding disabled"
    y = gi.interpret({})["y"]
    want = np.arange(0.0, 5.0, 1.0).astype(np.float32)
    np.testing.assert_array_equal(y, want)
    if ReferenceEvaluator is not None:
        yr = ReferenceEvaluator(m).run(None, {})[0]
        np.testing.assert_array_equal(yr, want)


def test_range_length_matches_numpy_reference():
    # Statistical check of the analytic length against np.arange (fixed seed).
    rng = np.random.default_rng(SEED)
    mismatches = 0
    for _ in range(2000):
        dt = rng.choice(["f32", "f64", "f16", "i16", "i32", "i64"])
        tp, npdt = TP[dt]
        if np.issubdtype(npdt, np.floating):
            s = float(rng.uniform(-50, 50))
            l = float(rng.uniform(-50, 50))
            d = float(rng.uniform(0.01, 5)) * float(rng.choice([1.0, -1.0]))
        else:
            s = int(rng.integers(-50, 50))
            l = int(rng.integers(-50, 50))
            d = int(rng.integers(1, 8)) * int(rng.choice([1, -1]))
        want_len = len(np.arange(s, l, d))
        got_len = IR.range_length(s, l, d, dt)
        if got_len != want_len:
            mismatches += 1
    assert mismatches == 0, "range_length mismatched np.arange on %d/2000 cases" % mismatches


def test_range_host_matches_numpy_reference():
    # Statistical check of host values against np.arange + cast (fixed seed).
    rng = np.random.default_rng(SEED + 1)
    mismatches = 0
    for _ in range(1000):
        dt = rng.choice(["f32", "f64", "f16", "i16", "i32", "i64"])
        tp, npdt = TP[dt]
        if np.issubdtype(npdt, np.floating):
            s = float(rng.uniform(-30, 30))
            l = float(rng.uniform(-30, 30))
            d = float(rng.uniform(0.05, 4)) * float(rng.choice([1.0, -1.0]))
        else:
            s = int(rng.integers(-30, 30))
            l = int(rng.integers(-30, 30))
            d = int(rng.integers(1, 6)) * int(rng.choice([1, -1]))
        got = IR.range_host(s, l, d, dt)
        want = np.arange(s, l, d).astype(npdt)
        if got.shape != want.shape or not np.array_equal(got, want):
            mismatches += 1
    assert mismatches == 0, "range_host mismatched np.arange on %d/1000 cases" % mismatches


# ---------------------------------------------------------------------------
# Negative cases (fail-closed diagnostics)
# ---------------------------------------------------------------------------

def test_non_constant_input_rejected():
    # start/limit/delta as graph inputs (not constants) must fail closed.
    vi = [helper.make_tensor_value_info(n, TensorProto.FLOAT, []) for n in ("s", "l", "d")]
    node = helper.make_node("Range", ["s", "l", "d"], ["y"])
    g = helper.make_graph([node], "g", vi, [helper.make_tensor_value_info("y", TensorProto.FLOAT, [-1])])
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 17)])
    m.ir_version = 8
    try:
        IM.import_onnx(m.SerializeToString())
        assert False, "non-constant Range inputs should be rejected"
    except IR.XmnpuError as e:
        assert e.code == "E_DYNAMIC_SHAPE", (e.code, e.message)


def test_delta_zero_rejected():
    m = _mk_range_model("f32", 0.0, 5.0, 0.0, out_len=0)
    try:
        IM.import_onnx(m.SerializeToString())
        assert False, "delta == 0 should be rejected"
    except IR.XmnpuError as e:
        assert e.code == "E_ATTR_VALUE", (e.code, e.message)


def test_dtype_mismatch_rejected():
    # start f32 / limit i32 / delta f32 -> not a single type T.
    inits = [
        numpy_helper.from_array(np.array([0.0], dtype=np.float32), "s"),
        numpy_helper.from_array(np.array([5], dtype=np.int32), "l"),
        numpy_helper.from_array(np.array([1.0], dtype=np.float32), "d"),
    ]
    node = helper.make_node("Range", ["s", "l", "d"], ["y"])
    g = helper.make_graph([node], "g", [],
                          [helper.make_tensor_value_info("y", TensorProto.FLOAT, [-1])],
                          initializer=inits)
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 17)])
    m.ir_version = 8
    try:
        IM.import_onnx(m.SerializeToString())
        assert False, "dtype mismatch should be rejected"
    except IR.XmnpuError as e:
        assert e.code == "E_DTYPE", (e.code, e.message)


def test_unsupported_dtype_rejected():
    # i8 is outside RANGE_DTYPES (and outside ONNX Range's T) -> E_DTYPE.
    inits = [
        numpy_helper.from_array(np.array([0], dtype=np.int8), "s"),
        numpy_helper.from_array(np.array([5], dtype=np.int8), "l"),
        numpy_helper.from_array(np.array([1], dtype=np.int8), "d"),
    ]
    node = helper.make_node("Range", ["s", "l", "d"], ["y"])
    g = helper.make_graph([node], "g", [],
                          [helper.make_tensor_value_info("y", TensorProto.INT8, [-1])],
                          initializer=inits)
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 17)])
    m.ir_version = 8
    try:
        IM.import_onnx(m.SerializeToString())
        assert False, "i8 Range should be rejected"
    except IR.XmnpuError as e:
        assert e.code == "E_DTYPE", (e.code, e.message)


def test_length_exceeds_max_numel_rejected():
    # i64 range 0..200 with max_numel=100 -> E_LIMIT (no allocation before check).
    m = _mk_range_model("i64", 0, 200, 1)
    try:
        IM.import_onnx(m.SerializeToString(), max_numel=100)
        assert False, "length > max_numel should be rejected"
    except IR.XmnpuError as e:
        assert e.code == "E_LIMIT", (e.code, e.message)


def test_non_scalar_input_rejected():
    # start with 2 elements -> not a scalar.
    inits = [
        numpy_helper.from_array(np.array([0.0, 1.0], dtype=np.float32), "s"),
        numpy_helper.from_array(np.array([5.0], dtype=np.float32), "l"),
        numpy_helper.from_array(np.array([1.0], dtype=np.float32), "d"),
    ]
    node = helper.make_node("Range", ["s", "l", "d"], ["y"])
    g = helper.make_graph([node], "g", [],
                          [helper.make_tensor_value_info("y", TensorProto.FLOAT, [-1])],
                          initializer=inits)
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 17)])
    m.ir_version = 8
    try:
        IM.import_onnx(m.SerializeToString())
        assert False, "non-scalar start should be rejected"
    except IR.XmnpuError as e:
        assert e.code == "E_SHAPE_INFER", (e.code, e.message)


def test_lowering_fail_closed():
    # fold disabled keeps the Range node; lowering must fail closed (E_LOWERING).
    m = _mk_range_model("f32", 0.0, 5.0, 1.0)
    gi = IM.import_onnx(m.SerializeToString(), fold_constants=False)
    assert any(nd.op == "Range" for nd in gi.nodes)
    try:
        L.lower_graph(gi)
        assert False, "lowering should fail-closed for Range"
    except IR.XmnpuError as e:
        assert e.code == "E_LOWERING", (e.code, e.message)
        assert "Range" in e.message, e.message


def main():
    print("=== Range host MVP ===")
    test("range f32 basic", test_range_f32_basic)
    test("range f32 fractional delta", test_range_f32_fractional_delta)
    test("range f64", test_range_f64)
    test("range f16", test_range_f16)
    test("range i32", test_range_i32)
    test("range i64", test_range_i64)
    test("range i16", test_range_i16)
    test("range negative step", test_range_negative_step)
    test("range empty", test_range_empty)
    test("range interpret (fold disabled)", test_range_interpret_path_fold_disabled)
    test("range_length vs numpy reference", test_range_length_matches_numpy_reference)
    test("range_host vs numpy reference", test_range_host_matches_numpy_reference)
    test("non-constant input rejected", test_non_constant_input_rejected)
    test("delta == 0 rejected", test_delta_zero_rejected)
    test("dtype mismatch rejected", test_dtype_mismatch_rejected)
    test("unsupported dtype i8 rejected", test_unsupported_dtype_rejected)
    test("length > max_numel rejected", test_length_exceeds_max_numel_rejected)
    test("non-scalar input rejected", test_non_scalar_input_rejected)
    test("lowering fail-closed", test_lowering_fail_closed)
    print("RESULT %d/%d passed, %d failed" % (PASS, PASS + FAIL, FAIL))
    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
