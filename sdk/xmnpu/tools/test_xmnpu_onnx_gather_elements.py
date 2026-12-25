#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Host-only tests for P1 GatherElements MVP (constant indices).

Covers importer + IR host interpret semantics and fail-closed lowering/diagnostics.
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
}
NP = {
    "f32": np.float32,
    "f16": np.float16,
    "i32": np.int32,
    "i64": np.int64,
    "i8": np.int8,
    "u8": np.uint8,
}

TESTS: List[Any] = []


def case(fn):
    TESTS.append(fn)
    return fn


def vi(name: str, dtype: str, shape: Sequence[int]):
    return helper.make_tensor_value_info(name, TP[dtype], list(shape))


def init(name: str, arr: np.ndarray):
    return numpy_helper.from_array(np.asarray(arr), name)


def mk_model(nodes, inputs, outputs, initializers=(), opset=13, ir_version=8, name="g"):
    g = helper.make_graph(list(nodes), name, list(inputs), list(outputs), list(initializers))
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", opset)])
    m.ir_version = ir_version
    return m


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


def ref_gather_elements(data: np.ndarray, indices: np.ndarray, axis: int = 0) -> np.ndarray:
    data = np.asarray(data)
    indices = np.asarray(indices).astype(np.int64)
    rank = data.ndim
    ax = axis + rank if axis < 0 else axis
    out = np.empty(indices.shape, dtype=data.dtype)
    dim = data.shape[ax]
    it = np.nditer(indices, flags=["multi_index"])
    for v in it:
        coord = list(it.multi_index)
        idxv = int(v)
        if idxv < 0:
            idxv += dim
        if idxv < 0 or idxv >= dim:
            raise IndexError("oob")
        src = list(coord)
        src[ax] = idxv
        out[tuple(coord)] = data[tuple(src)]
    return out


def run_ge_case(data, indices, axis=0, dtype="f32", rtol=0, atol=0):
    data = np.asarray(data, dtype=NP[dtype])
    indices = np.asarray(indices, dtype=np.int64)
    model = mk_model(
        [helper.make_node("GatherElements", ["data", "indices"], ["y"], axis=int(axis))],
        [vi("data", dtype, data.shape)],
        [vi("y", dtype, indices.shape)],
        [init("indices", indices)],
        opset=13,
    )
    onnx.checker.check_model(model)
    g, _, _ = import_model(model, fold_constants=True)
    got = g.interpret({"data": data})["y"]
    ref = ref_gather_elements(data, indices, axis=axis)
    np.testing.assert_allclose(got, ref, rtol=rtol, atol=atol)
    assert got.shape == indices.shape
    assert got.dtype == data.dtype
    # ReferenceEvaluator cross-check when available.
    try:
        from onnx.reference import ReferenceEvaluator
    except ImportError:
        ReferenceEvaluator = None
    if ReferenceEvaluator is not None:
        ref2 = ReferenceEvaluator(model).run(None, {"data": data})[0]
        np.testing.assert_allclose(got, ref2, rtol=rtol, atol=atol)
    return got


@case
def test_gather_elements_rank2_axis1_f32():
    data = np.arange(6, dtype=np.float32).reshape(2, 3)
    indices = np.array([[0, 2], [1, 0]], dtype=np.int64)
    run_ge_case(data, indices, axis=1, dtype="f32")


@case
def test_gather_elements_rank2_axis0_negative():
    data = np.arange(6, dtype=np.float32).reshape(2, 3)
    # axis 0, negative indices; non-axis dim (1) must be <= data dim 3
    indices = np.array([[-1, 0, -2]], dtype=np.int64)
    run_ge_case(data, indices, axis=0, dtype="f32")


@case
def test_gather_elements_rank3_axis_neg1_f16():
    rng = np.random.default_rng(1)
    data = rng.standard_normal((2, 3, 4)).astype(np.float16)
    indices = np.array([[[0, 1, 2, 3], [3, 2, 1, 0], [0, 0, 0, 0]],
                        [[1, 1, 1, 1], [2, 2, 2, 2], [3, 3, 3, 3]]], dtype=np.int64)
    run_ge_case(data, indices, axis=-1, dtype="f16")


@case
def test_gather_elements_rank3_axis1_i32_u8():
    data_i32 = np.arange(24, dtype=np.int32).reshape(2, 3, 4)
    indices = np.zeros((2, 2, 4), dtype=np.int64)
    indices[0, 0, :] = [0, 1, 2, 0]
    indices[0, 1, :] = [2, 1, 0, 1]
    indices[1, :, :] = indices[0]
    run_ge_case(data_i32, indices, axis=1, dtype="i32")

    data_u8 = np.arange(24, dtype=np.uint8).reshape(2, 3, 4)
    run_ge_case(data_u8, indices, axis=1, dtype="u8")


@case
def test_gather_elements_non_axis_dim_smaller_ok():
    # indices.shape[0]=1 < data.shape[0]=3 on non-axis dim 0 (axis=1) is legal
    data = np.arange(12, dtype=np.float32).reshape(3, 4)
    indices = np.array([[0, 1, 2, 3]], dtype=np.int64)
    run_ge_case(data, indices, axis=1, dtype="f32")


@case
def test_gather_elements_axis_dim_larger_ok():
    # indices.shape[axis] can be larger than data.shape[axis]
    data = np.arange(12, dtype=np.float32).reshape(3, 4)
    indices = np.zeros((2, 5), dtype=np.int64)
    run_ge_case(data, indices, axis=1, dtype="f32")


@case
def test_gather_elements_reject_dynamic_indices():
    model = mk_model(
        [helper.make_node("GatherElements", ["data", "indices"], ["y"], axis=1)],
        [vi("data", "f32", [2, 3]), vi("indices", "i64", [2, 2])],
        [vi("y", "f32", [2, 2])],
        [],
        opset=13,
    )
    expect_error(lambda: import_model(model), "E_GATHER_DYNAMIC_INDEX", "constant")


@case
def test_gather_elements_reject_non_int64_indices():
    model = mk_model(
        [helper.make_node("GatherElements", ["data", "indices"], ["y"], axis=0)],
        [vi("data", "f32", [2, 3])],
        [vi("y", "f32", [2, 3])],
        [init("indices", np.array([[0, 1, 0], [1, 0, 1]], dtype=np.int32))],
        opset=13,
    )
    expect_error(lambda: import_model(model), "E_DTYPE", "int64")


@case
def test_gather_elements_reject_rank_mismatch():
    model = mk_model(
        [helper.make_node("GatherElements", ["data", "indices"], ["y"], axis=0)],
        [vi("data", "f32", [2, 3])],
        [vi("y", "f32", [2])],
        [init("indices", np.array([0, 1], dtype=np.int64))],
        opset=13,
    )
    expect_error(lambda: import_model(model), "E_SHAPE_MISMATCH", "same-rank")


@case
def test_gather_elements_reject_axis_out_of_range():
    model = mk_model(
        [helper.make_node("GatherElements", ["data", "indices"], ["y"], axis=2)],
        [vi("data", "f32", [2, 3])],
        [vi("y", "f32", [2, 3])],
        [init("indices", np.zeros((2, 3), dtype=np.int64))],
        opset=13,
    )
    expect_error(lambda: import_model(model), "E_ATTR_VALUE", "axis")


@case
def test_gather_elements_reject_non_axis_dim_too_large():
    # indices.shape[0]=3 > data.shape[0]=2 on non-axis dim 0 (axis=1)
    model = mk_model(
        [helper.make_node("GatherElements", ["data", "indices"], ["y"], axis=1)],
        [vi("data", "f32", [2, 3])],
        [vi("y", "f32", [3, 2])],
        [init("indices", np.zeros((3, 2), dtype=np.int64))],
        opset=13,
    )
    expect_error(lambda: import_model(model), "E_SHAPE_MISMATCH", "non-axis dim")


@case
def test_gather_elements_reject_oob():
    model = mk_model(
        [helper.make_node("GatherElements", ["data", "indices"], ["y"], axis=1)],
        [vi("data", "f32", [2, 3])],
        [vi("y", "f32", [2, 2])],
        [init("indices", np.array([[0, 3], [1, 0]], dtype=np.int64))],
        opset=13,
    )
    expect_error(lambda: import_model(model), "E_INDEX_OOB", "out of bounds")


@case
def test_gather_elements_reject_oob_negative():
    model = mk_model(
        [helper.make_node("GatherElements", ["data", "indices"], ["y"], axis=1)],
        [vi("data", "f32", [2, 3])],
        [vi("y", "f32", [2, 2])],
        [init("indices", np.array([[0, -4], [1, 0]], dtype=np.int64))],
        opset=13,
    )
    expect_error(lambda: import_model(model), "E_INDEX_OOB", "normalized")


@case
def test_gather_elements_reject_scalar_rank0():
    # data rank 0 not representable as ONNX tensor here, but indices rank 1 vs data rank 2 mismatch caught;
    # use rank mismatch / rank>=1 via manual graph? easiest: indices scalar-like rank 0 not possible in onnx helper shape
    # Instead test rank mismatch path by giving data rank 1 and indices rank 2? no - ranks must differ.
    model = mk_model(
        [helper.make_node("GatherElements", ["data", "indices"], ["y"], axis=0)],
        [vi("data", "f32", [3])],
        [vi("y", "f32", [2, 1])],
        [init("indices", np.array([[0], [1]], dtype=np.int64))],
        opset=13,
    )
    expect_error(lambda: import_model(model), "E_SHAPE_MISMATCH", "same-rank")


@case
def test_gather_elements_lowering_fail_closed():
    data = np.arange(6, dtype=np.float32).reshape(2, 3)
    indices = np.array([[0, 1, 2], [1, 0, 1]], dtype=np.int64)
    model = mk_model(
        [helper.make_node("GatherElements", ["data", "indices"], ["y"], axis=1)],
        [vi("data", "f32", data.shape)],
        [vi("y", "f32", indices.shape)],
        [init("indices", indices)],
        opset=13,
    )
    onnx.checker.check_model(model)
    g, _, _ = import_model(model, fold_constants=True)
    # host interpret works
    got = g.interpret({"data": data})["y"]
    np.testing.assert_allclose(got, ref_gather_elements(data, indices, axis=1))
    # lowering must fail-closed
    expect_error(lambda: L.lower_graph(g), "E_LOWERING", "GatherElements")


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
