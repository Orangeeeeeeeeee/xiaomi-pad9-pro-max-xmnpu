#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Host-only tests for P1 CumSum MVP (importer + IR interpret, no lowering/device).

Semantics cross-checked against an independent numpy reference and, when
available, onnx.reference.ReferenceEvaluator (ImportError tolerated; assertion
errors are never swallowed).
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
_TMPDIR = os.environ.get("TMPDIR", "/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/.tmp_qwen_cumsum")
os.makedirs(_TMPDIR, exist_ok=True)
os.environ.setdefault("TMPDIR", _TMPDIR)
tempfile.tempdir = _TMPDIR

TP = {"f32": TensorProto.FLOAT, "f16": TensorProto.FLOAT16, "f64": TensorProto.DOUBLE,
      "i32": TensorProto.INT32, "i64": TensorProto.INT64, "u32": TensorProto.UINT32}
TA = {"i32": TensorProto.INT32, "i64": TensorProto.INT64}


def test(name, fn):
    global PASS, FAIL
    try:
        fn()
        print("  [PASS] %s" % name)
        PASS += 1
    except Exception as e:
        print("  [FAIL] %s: %s" % (name, e))
        FAIL += 1


def _mk_cumsum(x_shape, axis_val, *, exclusive=0, reverse=0, dtype="f32",
               axis_dtype="i64", axis_as_input=False):
    """Build a CumSum model. Axis defaults to a constant scalar initializer
    (the MVP requirement); axis_as_input=True makes it a graph input (dynamic,
    used only for negative tests)."""
    dt = TP[dtype]
    shp = list(x_shape)
    vi = helper.make_tensor_value_info("X", dt, shp)
    out = helper.make_tensor_value_info("Y", dt, shp)
    node = helper.make_node("CumSum", ["X", "A"], ["Y"],
                            exclusive=int(exclusive), reverse=int(reverse))
    inputs = [vi]
    inits = []
    if axis_as_input:
        inputs.append(helper.make_tensor_value_info("A", TA[axis_dtype], []))
    else:
        inits.append(helper.make_tensor("A", TA[axis_dtype], [], [axis_val]))
    g = helper.make_graph([node], "cumsum_g", inputs, [out], initializer=inits)
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 13)])
    m.ir_version = 8
    onnx.checker.check_model(m)
    return m


def _ref_cumsum(x, axis, exclusive, reverse):
    """Independent numpy reference for ONNX CumSum, structurally different from
    IR.cumsum_host (flip/concatenate instead of reversed-slice/out-slice):
    reverse flips along the axis before accumulation and back; exclusive
    prepends a zero along the (possibly flipped) axis and drops the last
    element, then accumulates in x.dtype."""
    a = np.asarray(x)
    rank = a.ndim
    ax = axis + rank if axis < 0 else axis
    if reverse:
        a = np.flip(a, ax)
    n = a.shape[ax]
    if exclusive:
        if n == 0:
            return a.copy()
        pad_shape = list(a.shape)
        pad_shape[ax] = 1
        pad = np.zeros(pad_shape, dtype=a.dtype)
        idx = [slice(None)] * rank
        idx[ax] = slice(0, n - 1)
        shifted = np.concatenate([pad, a[tuple(idx)]], axis=ax)
        y = np.cumsum(shifted, axis=ax, dtype=a.dtype)
    else:
        y = np.cumsum(a, axis=ax, dtype=a.dtype)
    if reverse:
        y = np.flip(y, ax)
    return y


def _assert_cumsum(model, x, axis, *, exclusive=0, reverse=0, atol_f16=1e-3):
    """Import -> interpret -> compare with independent reference and
    ReferenceEvaluator. Tolerance policy: f32/f64/integer dtypes must match
    bit-exactly (deterministic np.cumsum accumulation in x.dtype); f16 uses
    atol=1e-3/rtol=1e-3 (f16 accumulation) against both references."""
    g = IM.import_onnx(model.SerializeToString())
    assert any(nd.op == "CumSum" for nd in g.nodes), "CumSum node should remain for runtime input"
    x_arr = np.asarray(x)
    outs = g.interpret({"X": x_arr})
    y = outs["Y"]
    assert y.dtype == x_arr.dtype, (y.dtype, x_arr.dtype)
    assert y.shape == x_arr.shape, (y.shape, x_arr.shape)
    ref = _ref_cumsum(x_arr, axis, exclusive, reverse)
    if x_arr.dtype == np.float16:
        np.testing.assert_allclose(y.astype(np.float32), ref.astype(np.float32),
                                   atol=atol_f16, rtol=1e-3)
    else:
        np.testing.assert_array_equal(y, ref)
    if ReferenceEvaluator is not None:
        yr = ReferenceEvaluator(model).run(None, {"X": x_arr})[0]
        if x_arr.dtype == np.float16:
            np.testing.assert_allclose(y.astype(np.float32), yr.astype(np.float32),
                                       atol=atol_f16, rtol=1e-3)
        else:
            np.testing.assert_array_equal(y, yr)


def _expect_import_error(name, model, code):
    def fn():
        try:
            IM.import_onnx(model.SerializeToString())
        except IR.XmnpuError as e:
            assert e.code == code, (name, e.code, e.message)
            return
        raise AssertionError("expected XmnpuError %s, got no error" % code)
    test(name, fn)


# ---------------------------------------------------------------------------
# positive: rank 1, all exclusive/reverse combinations
# ---------------------------------------------------------------------------

def test_cumsum_f32_rank1_attr_combos():
    x = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
    for exclusive in (0, 1):
        for reverse in (0, 1):
            _assert_cumsum(_mk_cumsum((4,), 0, exclusive=exclusive, reverse=reverse),
                           x, 0, exclusive=exclusive, reverse=reverse)


def test_cumsum_f32_rank2_axes():
    x = np.arange(6, dtype=np.float32).reshape(2, 3)
    for axis in (0, 1, -1, -2):
        for exclusive in (0, 1):
            for reverse in (0, 1):
                _assert_cumsum(_mk_cumsum((2, 3), axis, exclusive=exclusive, reverse=reverse),
                               x, axis, exclusive=exclusive, reverse=reverse)


def test_cumsum_f32_rank3_axes():
    x = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
    for axis in (0, 1, 2, -1, -3):
        _assert_cumsum(_mk_cumsum((2, 3, 4), axis, exclusive=(axis % 2), reverse=(axis % 2 == 0)),
                       x, axis, exclusive=(axis % 2), reverse=(axis % 2 == 0))


def test_cumsum_f32_axis_dim1_exclusive():
    # exclusive with axis length 1 -> zero at that position
    x = np.array([[5.0], [7.0]], dtype=np.float32)
    _assert_cumsum(_mk_cumsum((2, 1), 0, exclusive=1), x, 0, exclusive=1)


# ---------------------------------------------------------------------------
# positive: dtypes
# ---------------------------------------------------------------------------

def test_cumsum_f16_rank1_rank2():
    # small exactly-representable values; f16 accumulation cross-checked
    x1 = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float16)
    _assert_cumsum(_mk_cumsum((4,), 0, dtype="f16"), x1, 0)
    _assert_cumsum(_mk_cumsum((4,), 0, exclusive=1, reverse=1, dtype="f16"), x1, 0,
                   exclusive=1, reverse=1)
    x2 = np.arange(6, dtype=np.float16).reshape(2, 3)
    _assert_cumsum(_mk_cumsum((2, 3), -1, dtype="f16"), x2, -1)


def test_cumsum_f64_rank1():
    x = np.array([1.5, -2.5, 3.25, -0.125], dtype=np.float64)
    _assert_cumsum(_mk_cumsum((4,), 0, dtype="f64"), x, 0)
    _assert_cumsum(_mk_cumsum((4,), 0, exclusive=1, dtype="f64"), x, 0, exclusive=1)


def test_cumsum_i32_axis_i32_and_i64():
    x = np.array([1, 2, 3, 4], dtype=np.int32)
    _assert_cumsum(_mk_cumsum((4,), 0, dtype="i32", axis_dtype="i32"), x, 0)
    _assert_cumsum(_mk_cumsum((4,), 0, dtype="i32", axis_dtype="i64"), x, 0)
    _assert_cumsum(_mk_cumsum((4,), -1, exclusive=1, dtype="i32", axis_dtype="i32"), x, -1, exclusive=1)


def test_cumsum_i64_rank1():
    x = np.array([1, 2, 3, 4], dtype=np.int64)
    _assert_cumsum(_mk_cumsum((4,), 0, dtype="i64"), x, 0)


def test_cumsum_u32_rank1():
    x = np.array([1, 2, 3, 4], dtype=np.uint32)
    _assert_cumsum(_mk_cumsum((4,), 0, dtype="u32"), x, 0)


# ---------------------------------------------------------------------------
# constant folding path
# ---------------------------------------------------------------------------

def test_cumsum_const_fold():
    x = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
    x_init = numpy_helper.from_array(x, "X")
    a_init = numpy_helper.from_array(np.array(0, dtype=np.int64), "A")
    out = helper.make_tensor_value_info("Y", TensorProto.FLOAT, [4])
    node = helper.make_node("CumSum", ["X", "A"], ["Y"], exclusive=1, reverse=0)
    g = helper.make_graph([node], "g", [], [out], initializer=[x_init, a_init])
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 13)])
    m.ir_version = 8
    onnx.checker.check_model(m)
    gi = IM.import_onnx(m.SerializeToString())
    # folded: no CumSum node remains (const folded by importer)
    assert not any(nd.op == "CumSum" for nd in gi.nodes)
    y = gi.interpret({})["Y"]
    np.testing.assert_array_equal(y, _ref_cumsum(x, 0, 1, 0))


# ---------------------------------------------------------------------------
# negative: structured fail-closed diagnostics
# ---------------------------------------------------------------------------

def test_negative_dynamic_axis():
    # axis as graph input (runtime value) -> E_DYNAMIC_SHAPE
    _expect_import_error("dynamic axis rejected",
                         _mk_cumsum((4,), 0, axis_as_input=True), "E_DYNAMIC_SHAPE")


def test_negative_axis_out_of_range():
    _expect_import_error("axis OOB positive rejected", _mk_cumsum((4,), 5), "E_ATTR_VALUE")
    _expect_import_error("axis OOB negative rejected", _mk_cumsum((2, 3, 4), -4), "E_ATTR_VALUE")


def test_negative_rank0_x():
    vi = helper.make_tensor_value_info("X", TensorProto.FLOAT, [])
    out = helper.make_tensor_value_info("Y", TensorProto.FLOAT, [])
    node = helper.make_node("CumSum", ["X", "A"], ["Y"])
    ai = helper.make_tensor("A", TensorProto.INT64, [], [0])
    g = helper.make_graph([node], "g", [vi], [out], initializer=[ai])
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 13)])
    m.ir_version = 8
    # schema-valid (T has no rank constraint); importer must reject rank 0
    _expect_import_error("rank0 X rejected", m, "E_SHAPE_INFER")


def test_negative_x_dtype_rejected():
    # bool X: not in ONNX CumSum T and not in CUMSUM_DTYPES -> E_DTYPE
    vi = helper.make_tensor_value_info("X", TensorProto.BOOL, [4])
    out = helper.make_tensor_value_info("Y", TensorProto.BOOL, [4])
    node = helper.make_node("CumSum", ["X", "A"], ["Y"])
    ai = helper.make_tensor("A", TensorProto.INT64, [], [0])
    g = helper.make_graph([node], "g", [vi], [out], initializer=[ai])
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 13)])
    m.ir_version = 8
    _expect_import_error("bool X rejected", m, "E_DTYPE")
    # i8 X: not in ONNX CumSum T (T excludes int8) -> E_DTYPE
    vi = helper.make_tensor_value_info("X", TensorProto.INT8, [4])
    out = helper.make_tensor_value_info("Y", TensorProto.INT8, [4])
    node = helper.make_node("CumSum", ["X", "A"], ["Y"])
    g = helper.make_graph([node], "g", [vi], [out], initializer=[ai])
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 13)])
    m.ir_version = 8
    _expect_import_error("i8 X rejected", m, "E_DTYPE")


def test_negative_axis_dtype_rejected():
    # float32 axis: violates T2 (int32/int64) -> E_DTYPE (schema-invalid model,
    # importer must still diagnose cleanly)
    vi = helper.make_tensor_value_info("X", TensorProto.FLOAT, [4])
    out = helper.make_tensor_value_info("Y", TensorProto.FLOAT, [4])
    node = helper.make_node("CumSum", ["X", "A"], ["Y"])
    ai = helper.make_tensor("A", TensorProto.FLOAT, [], [0.0])
    g = helper.make_graph([node], "g", [vi], [out], initializer=[ai])
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 13)])
    m.ir_version = 8
    _expect_import_error("float axis rejected", m, "E_DTYPE")


def test_negative_axis_non_scalar():
    # axis initializer with shape [1] (not rank-0) -> E_SHAPE_INFER
    vi = helper.make_tensor_value_info("X", TensorProto.FLOAT, [4])
    out = helper.make_tensor_value_info("Y", TensorProto.FLOAT, [4])
    node = helper.make_node("CumSum", ["X", "A"], ["Y"])
    ai = helper.make_tensor("A", TensorProto.INT64, [1], [0])
    g = helper.make_graph([node], "g", [vi], [out], initializer=[ai])
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 13)])
    m.ir_version = 8
    _expect_import_error("non-scalar axis rejected", m, "E_SHAPE_INFER")


def test_negative_attr_values():
    _expect_import_error("exclusive=2 rejected", _mk_cumsum((4,), 0, exclusive=2), "E_ATTR_VALUE")
    _expect_import_error("reverse=-1 rejected", _mk_cumsum((4,), 0, reverse=-1), "E_ATTR_VALUE")


def test_negative_unknown_attr():
    vi = helper.make_tensor_value_info("X", TensorProto.FLOAT, [4])
    out = helper.make_tensor_value_info("Y", TensorProto.FLOAT, [4])
    node = helper.make_node("CumSum", ["X", "A"], ["Y"], foo=1)
    ai = helper.make_tensor("A", TensorProto.INT64, [], [0])
    g = helper.make_graph([node], "g", [vi], [out], initializer=[ai])
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 13)])
    m.ir_version = 8
    _expect_import_error("unknown attr rejected", m, "E_ATTR_VALUE")


def test_negative_input_count():
    # 1 input (axis missing) -> E_GRAPH
    vi = helper.make_tensor_value_info("X", TensorProto.FLOAT, [4])
    out = helper.make_tensor_value_info("Y", TensorProto.FLOAT, [4])
    node = helper.make_node("CumSum", ["X"], ["Y"])
    g = helper.make_graph([node], "g", [vi], [out])
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 13)])
    m.ir_version = 8
    _expect_import_error("1 input rejected", m, "E_GRAPH")
    # 3 inputs -> E_GRAPH
    vi = helper.make_tensor_value_info("X", TensorProto.FLOAT, [4])
    va = helper.make_tensor_value_info("A", TensorProto.INT64, [])
    vx = helper.make_tensor_value_info("X2", TensorProto.FLOAT, [4])
    out = helper.make_tensor_value_info("Y", TensorProto.FLOAT, [4])
    node = helper.make_node("CumSum", ["X", "A", "X2"], ["Y"])
    g = helper.make_graph([node], "g", [vi, va, vx], [out])
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 13)])
    m.ir_version = 8
    _expect_import_error("3 inputs rejected", m, "E_GRAPH")


# ---------------------------------------------------------------------------
# lowering: explicit fail-closed (no device/plan path)
# ---------------------------------------------------------------------------

def test_lowering_fail_closed():
    # rank-2 input so lowering input validation passes and the CumSum node
    # block is reached; must raise E_LOWERING naming CumSum.
    vi = helper.make_tensor_value_info("X", TensorProto.FLOAT, [2, 3])
    out = helper.make_tensor_value_info("Y", TensorProto.FLOAT, [2, 3])
    node = helper.make_node("CumSum", ["X", "A"], ["Y"], exclusive=1, reverse=1)
    ai = helper.make_tensor("A", TensorProto.INT64, [], [-1])
    g = helper.make_graph([node], "g", [vi], [out], initializer=[ai])
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 13)])
    m.ir_version = 8
    onnx.checker.check_model(m)
    gi = IM.import_onnx(m.SerializeToString())
    try:
        L.lower_graph(gi)
        assert False, "lowering should fail-closed"
    except IR.XmnpuError as e:
        assert e.code == "E_LOWERING", (e.code, e.message)
        assert "CumSum" in e.message


def main():
    print("test_xmnpu_onnx_cumsum (host-only P1 CumSum MVP):")
    test("f32 rank1 attr combos", test_cumsum_f32_rank1_attr_combos)
    test("f32 rank2 axes", test_cumsum_f32_rank2_axes)
    test("f32 rank3 axes", test_cumsum_f32_rank3_axes)
    test("f32 axis dim1 exclusive", test_cumsum_f32_axis_dim1_exclusive)
    test("f16 rank1/rank2", test_cumsum_f16_rank1_rank2)
    test("f64 rank1", test_cumsum_f64_rank1)
    test("i32 axis i32/i64", test_cumsum_i32_axis_i32_and_i64)
    test("i64 rank1", test_cumsum_i64_rank1)
    test("u32 rank1", test_cumsum_u32_rank1)
    test("const fold", test_cumsum_const_fold)
    test_negative_dynamic_axis()
    test_negative_axis_out_of_range()
    test_negative_rank0_x()
    test_negative_x_dtype_rejected()
    test_negative_axis_dtype_rejected()
    test_negative_axis_non_scalar()
    test_negative_attr_values()
    test_negative_unknown_attr()
    test_negative_input_count()
    test("lowering fail-closed", test_lowering_fail_closed)
    print("RESULT %d/%d passed, %d failed" % (PASS, PASS + FAIL, FAIL))
    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    sys.exit(main())