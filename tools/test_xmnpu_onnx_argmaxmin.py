#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Host-only tests for P1 ArgMax/ArgMin MVP (opset 13-17).

Covers importer shape/dtype/attr inference, IR host interpret semantics,
ReferenceEvaluator cross-check (when available), and fail-closed lowering/diagnostics.
No device access, no network.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, List, Sequence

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

TP = {
    "f32": TensorProto.FLOAT,
    "f16": TensorProto.FLOAT16,
    "i32": TensorProto.INT32,
    "i64": TensorProto.INT64,
    "i8": TensorProto.INT8,
    "u8": TensorProto.UINT8,
    "bool": TensorProto.BOOL,
    "f64": TensorProto.DOUBLE,
}
NP = {
    "f32": np.float32,
    "f16": np.float16,
    "i32": np.int32,
    "i64": np.int64,
    "i8": np.int8,
    "u8": np.uint8,
    "bool": np.bool_,
    "f64": np.float64,
}

TESTS: List[Any] = []


def case(fn):
    TESTS.append(fn)
    return fn


def vi(name: str, dtype: str, shape):
    if shape is None:
        return helper.make_tensor_value_info(name, TP[dtype], None)
    return helper.make_tensor_value_info(name, TP[dtype], list(shape))


def init(name: str, arr: np.ndarray):
    return numpy_helper.from_array(np.asarray(arr), name)


def mk_model(op: str, data, dtype: str, *, axis=None, keepdims=None, select_last_index=None,
             input_name="x", as_initializer=False, opset=13):
    data = np.asarray(data, dtype=NP[dtype])
    attrs = {}
    if axis is not None:
        attrs["axis"] = int(axis)
    if keepdims is not None:
        attrs["keepdims"] = int(keepdims)
    if select_last_index is not None:
        attrs["select_last_index"] = int(select_last_index)
    node = helper.make_node(op, [input_name], ["y"], **attrs)
    if as_initializer:
        inputs = []
        inits = [init(input_name, data)]
    else:
        inputs = [vi(input_name, dtype, data.shape)]
        inits = []
    # output shape left dynamic for onnx checker convenience; importer infers.
    outputs = [vi("y", "i64", None)]
    g = helper.make_graph([node], "g", inputs, outputs, inits)
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", opset)])
    m.ir_version = 8
    return m, data


def import_model(model, **kw):
    raw = model.SerializeToString()
    return IM.import_onnx(raw, **kw), raw, model


def expect_error(fn, code: str, contains: str | None = None):
    try:
        fn()
    except IR.XmnpuError as exc:
        assert exc.code == code, (code, exc.code, exc)
        if contains is not None:
            msg = exc.format()
            assert contains in msg, (contains, msg)
        return exc
    raise AssertionError(f"expected {code}")


def ref_arg(op: str, data: np.ndarray, axis: int, keepdims: int, select_last_index: int):
    a = np.asarray(data)
    rank = a.ndim
    ax = axis + rank if axis < 0 else axis
    if select_last_index == 1:
        flipped = np.flip(a, axis=ax)
        idx = np.argmin(flipped, axis=ax) if op == "ArgMin" else np.argmax(flipped, axis=ax)
        idx = (a.shape[ax] - 1) - idx
    else:
        idx = np.argmin(a, axis=ax) if op == "ArgMin" else np.argmax(a, axis=ax)
    if keepdims:
        idx = np.expand_dims(idx, axis=ax)
    return idx.astype(np.int64)


def run_case(op: str, data, dtype: str, *, axis=None, keepdims=None, select_last_index=None,
             as_initializer=False):
    model, data = mk_model(op, data, dtype, axis=axis, keepdims=keepdims,
                           select_last_index=select_last_index, as_initializer=as_initializer)
    # output shape is inferred by importer; some onnx checker versions reject None shape.
    try:
        onnx.checker.check_model(model)
    except onnx.checker.ValidationError as e:
        # 仅容忍旧版 checker 对未显式写出输出 shape 的拒绝；真实模型错误必须暴露。
        if "shape" not in str(e).lower():
            raise
    g, _, _ = import_model(model, fold_constants=False)
    # inferred output meta
    out = g.values[g.outputs[0]]
    axis_v = 0 if axis is None else int(axis)
    keep_v = 1 if keepdims is None else int(keepdims)
    sli_v = 0 if select_last_index is None else int(select_last_index)
    ref = ref_arg(op, data, axis_v, keep_v, sli_v)
    assert out.dtype == "i64", (out.dtype, op)
    assert tuple(out.shape) == tuple(ref.shape), (out.shape, ref.shape, op)
    # interpret
    feed = {} if as_initializer else {"x": data}
    got = g.interpret(feed)["y"]
    np.testing.assert_array_equal(got, ref)
    assert got.dtype == np.int64
    # ReferenceEvaluator cross-check when available (must not swallow failures).
    try:
        from onnx.reference import ReferenceEvaluator
    except ImportError:
        ReferenceEvaluator = None
    if ReferenceEvaluator is not None:
        ref2 = ReferenceEvaluator(model).run(None, {} if as_initializer else {"x": data})[0]
        np.testing.assert_array_equal(got, ref2)
    return got


@case
def test_argmax_default_axis_keepdims_rank2_f32():
    data = np.array([[2, 1, 2], [3, 0, 1]], dtype=np.float32)
    run_case("ArgMax", data, "f32")


@case
def test_argmin_default_axis_keepdims_rank2_f32():
    data = np.array([[2, 1, 2], [3, 0, 1]], dtype=np.float32)
    run_case("ArgMin", data, "f32")


@case
def test_argmax_axis1_keepdims0():
    data = np.array([[2, 1, 2], [3, 0, 1]], dtype=np.float32)
    run_case("ArgMax", data, "f32", axis=1, keepdims=0)


@case
def test_argmin_axis1_keepdims0():
    data = np.array([[2, 1, 2], [3, 0, 1]], dtype=np.float32)
    run_case("ArgMin", data, "f32", axis=1, keepdims=0)


@case
def test_argmax_negative_axis_last():
    data = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
    run_case("ArgMax", data, "f32", axis=-1, keepdims=1)


@case
def test_argmin_negative_axis_rank3_keepdims0():
    data = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
    data[0, 1, 2] = -5
    run_case("ArgMin", data, "f32", axis=-2, keepdims=0)


@case
def test_argmax_select_last_index_tie():
    data = np.array([1, 3, 3, 2], dtype=np.float32)
    got0 = run_case("ArgMax", data, "f32", axis=0, keepdims=1, select_last_index=0)
    got1 = run_case("ArgMax", data, "f32", axis=0, keepdims=1, select_last_index=1)
    assert got0.tolist() == [1]
    assert got1.tolist() == [2]


@case
def test_argmin_select_last_index_tie():
    data = np.array([3, 1, 2, 1], dtype=np.float32)
    got0 = run_case("ArgMin", data, "f32", axis=0, keepdims=1, select_last_index=0)
    got1 = run_case("ArgMin", data, "f32", axis=0, keepdims=1, select_last_index=1)
    assert got0.tolist() == [1]
    assert got1.tolist() == [3]


@case
def test_argmax_rank1_axis0():
    data = np.array([5, 2, 9, 1], dtype=np.int32)
    run_case("ArgMax", data, "i32", axis=0, keepdims=1)


@case
def test_argmax_f16_i32_u8_dtypes():
    run_case("ArgMax", np.array([[1, 2], [3, 0]], dtype=np.float16), "f16", axis=1, keepdims=1)
    run_case("ArgMax", np.array([[1, 2], [3, 0]], dtype=np.int32), "i32", axis=0, keepdims=0)
    run_case("ArgMin", np.array([[1, 2], [3, 0]], dtype=np.uint8), "u8", axis=1, keepdims=0)


@case
def test_argmax_bool_and_f64():
    run_case("ArgMax", np.array([[True, False], [False, True]]), "bool", axis=1, keepdims=1)
    run_case("ArgMin", np.array([[1.5, -2.0], [3.0, 4.0]], dtype=np.float64), "f64", axis=0, keepdims=1)


@case
def test_argmax_const_initializer_input():
    # constant/initializer input should import and interpret without runtime feed.
    data = np.array([[1, 9, 3], [4, 2, 8]], dtype=np.float32)
    model, _ = mk_model("ArgMax", data, "f32", axis=1, keepdims=1, as_initializer=True)
    # output shape is inferred by importer; some onnx checker versions reject None shape.
    try:
        onnx.checker.check_model(model)
    except onnx.checker.ValidationError as e:
        # 仅容忍旧版 checker 对未显式写出输出 shape 的拒绝；真实模型错误必须暴露。
        if "shape" not in str(e).lower():
            raise
    g, _, _ = import_model(model, fold_constants=False)
    got = g.interpret({})["y"]
    ref = ref_arg("ArgMax", data, 1, 1, 0)
    np.testing.assert_array_equal(got, ref)


@case
def test_reject_axis_out_of_range():
    data = np.array([[1, 2, 3], [4, 5, 6]], dtype=np.float32)
    model, _ = mk_model("ArgMax", data, "f32", axis=2, keepdims=1)
    expect_error(lambda: import_model(model), "E_ATTR_VALUE", "out of range")


@case
def test_reject_negative_axis_out_of_range():
    data = np.array([[1, 2, 3], [4, 5, 6]], dtype=np.float32)
    model, _ = mk_model("ArgMin", data, "f32", axis=-3, keepdims=1)
    expect_error(lambda: import_model(model), "E_ATTR_VALUE", "out of range")


@case
def test_reject_invalid_keepdims():
    data = np.array([1, 2, 3], dtype=np.float32)
    model, _ = mk_model("ArgMax", data, "f32", axis=0, keepdims=2)
    expect_error(lambda: import_model(model), "E_ATTR_VALUE", "keepdims")


@case
def test_reject_invalid_select_last_index():
    data = np.array([1, 2, 3], dtype=np.float32)
    model, _ = mk_model("ArgMax", data, "f32", axis=0, select_last_index=2)
    expect_error(lambda: import_model(model), "E_ATTR_VALUE", "select_last_index")


@case
def test_reject_rank0_scalar():
    # ONNX spec axis range is [-r, r-1]; for rank0 this is empty. Reject clearly.
    model, _ = mk_model("ArgMax", np.array(1.0, dtype=np.float32), "f32", axis=0, keepdims=1)
    expect_error(lambda: import_model(model), "E_SHAPE_INFER", "rank >= 1")


@case
def test_lowering_fail_closed_argmax_argmin():
    data = np.array([[1, 2], [3, 0]], dtype=np.float32)
    for op in ("ArgMax", "ArgMin"):
        model, _ = mk_model(op, data, "f32", axis=1, keepdims=1)
        g, _, _ = import_model(model, fold_constants=False)
        got = g.interpret({"x": data})["y"]
        ref = ref_arg(op, data, 1, 1, 0)
        np.testing.assert_array_equal(got, ref)
        expect_error(lambda: L.lower_graph(g), "E_LOWERING", op)


def main() -> int:
    passed = 0
    failed = 0
    for fn in TESTS:
        try:
            fn()
            print(f"[PASS] {fn.__name__}")
            passed += 1
        except Exception as exc:
            print(f"[FAIL] {fn.__name__}: {exc}")
            failed += 1
    print(f"RESULT {passed}/{passed+failed} passed, {failed} failed")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
