#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Host-only tests for P1 GatherND MVP (constant indices, batch_dims=0).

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


def ref_gather_nd(data: np.ndarray, indices: np.ndarray, batch_dims: int = 0) -> np.ndarray:
    data = np.asarray(data)
    indices = np.asarray(indices).astype(np.int64)
    assert batch_dims == 0
    K = indices.shape[-1]
    out_shape = tuple(indices.shape[:-1]) + tuple(data.shape[K:])
    out = np.empty(out_shape, dtype=data.dtype)
    nrows = int(np.prod(indices.shape[:-1])) if indices.shape[:-1] else 1
    flat = indices.reshape(nrows, K)
    out_flat = out.reshape((nrows,) + tuple(data.shape[K:]))
    for i in range(flat.shape[0]):
        key = []
        for axis in range(K):
            v = int(flat[i, axis])
            dim = data.shape[axis]
            if v < 0:
                v += dim
            if v < 0 or v >= dim:
                raise IndexError("oob")
            key.append(v)
        src = data if K == 0 else data[tuple(key)]
        if out_shape == ():
            out[()] = src
        else:
            out_flat[i] = src
    return out


def run_gnd_case(data, indices, dtype="f32", rtol=0, atol=0):
    data = np.asarray(data, dtype=NP[dtype])
    indices = np.asarray(indices, dtype=np.int64)
    model = mk_model(
        [helper.make_node("GatherND", ["data", "indices"], ["y"])],
        [vi("data", dtype, data.shape)],
        [vi("y", dtype, tuple(indices.shape[:-1]) + tuple(data.shape[indices.shape[-1]:]))],
        [init("indices", indices)],
        opset=13,
    )
    onnx.checker.check_model(model)
    g, _, _ = import_model(model, fold_constants=True)
    got = g.interpret({"data": data})["y"]
    ref = ref_gather_nd(data, indices)
    np.testing.assert_allclose(got, ref, rtol=rtol, atol=atol)
    assert got.shape == ref.shape
    assert got.dtype == data.dtype
    try:
        from onnx.reference import ReferenceEvaluator
    except ImportError:
        ReferenceEvaluator = None
    if ReferenceEvaluator is not None:
        ref2 = ReferenceEvaluator(model).run(None, {"data": data})[0]
        np.testing.assert_allclose(got, ref2, rtol=rtol, atol=atol)
    return got


@case
def test_gathernd_rank2_k2_basic_f32():
    data = np.arange(12, dtype=np.float32).reshape(3, 4)
    indices = np.array([[0, 1], [2, 3], [1, 0]], dtype=np.int64)
    run_gnd_case(data, indices, dtype="f32")


@case
def test_gathernd_rank2_k1_slice():
    data = np.arange(12, dtype=np.float32).reshape(3, 4)
    indices = np.array([[0], [2], [1]], dtype=np.int64)
    run_gnd_case(data, indices, dtype="f32")


@case
def test_gathernd_k_equals_rank_point():
    data = np.arange(12, dtype=np.float32).reshape(3, 4)
    indices = np.array([[0, 1], [2, 3]], dtype=np.int64)
    run_gnd_case(data, indices, dtype="f32")


@case
def test_gathernd_batch_indices_rank3_f16():
    rng = np.random.default_rng(2)
    data = rng.standard_normal((3, 4)).astype(np.float16)
    indices = np.array([[[0, 1], [1, 2]], [[2, 3], [0, 0]]], dtype=np.int64)
    run_gnd_case(data, indices, dtype="f16")


@case
def test_gathernd_negative_indices():
    data = np.arange(12, dtype=np.float32).reshape(3, 4)
    indices = np.array([[-1, -2], [0, -1]], dtype=np.int64)
    run_gnd_case(data, indices, dtype="f32")


@case
def test_gathernd_k0():
    data = np.arange(12, dtype=np.float32).reshape(3, 4)
    indices = np.zeros((2, 3, 0), dtype=np.int64)
    run_gnd_case(data, indices, dtype="f32")


@case
def test_gathernd_indices_rank1_scalar_point():
    data = np.arange(12, dtype=np.float32).reshape(3, 4)
    indices = np.array([1, 2], dtype=np.int64)  # K=2, indices.shape[:-1]=()
    run_gnd_case(data, indices, dtype="f32")


@case
def test_gathernd_i32_u8_data():
    data_i32 = np.arange(24, dtype=np.int32).reshape(2, 3, 4)
    indices = np.array([[0, 1], [1, 2]], dtype=np.int64)
    run_gnd_case(data_i32, indices, dtype="i32")
    data_u8 = np.arange(12, dtype=np.uint8).reshape(3, 4)
    indices2 = np.array([[2, 1], [0, 0]], dtype=np.int64)
    run_gnd_case(data_u8, indices2, dtype="u8")


@case
def test_gathernd_reject_dynamic_indices():
    model = mk_model(
        [helper.make_node("GatherND", ["data", "indices"], ["y"])],
        [vi("data", "f32", [3, 4]), vi("indices", "i64", [2, 2])],
        [vi("y", "f32", [2])],
        [],
        opset=13,
    )
    expect_error(lambda: import_model(model), "E_GATHER_DYNAMIC_INDEX", "constant")


@case
def test_gathernd_reject_non_int64_indices():
    model = mk_model(
        [helper.make_node("GatherND", ["data", "indices"], ["y"])],
        [vi("data", "f32", [3, 4])],
        [vi("y", "f32", [2])],
        [init("indices", np.array([[0, 1], [1, 2]], dtype=np.int32))],
        opset=13,
    )
    expect_error(lambda: import_model(model), "E_DTYPE", "int64")


@case
def test_gathernd_reject_k_gt_rank():
    model = mk_model(
        [helper.make_node("GatherND", ["data", "indices"], ["y"])],
        [vi("data", "f32", [3, 4])],
        [vi("y", "f32", [1])],
        [init("indices", np.array([[0, 1, 2]], dtype=np.int64))],
        opset=13,
    )
    expect_error(lambda: import_model(model), "E_SHAPE_MISMATCH", "K=3")


@case
def test_gathernd_reject_oob():
    model = mk_model(
        [helper.make_node("GatherND", ["data", "indices"], ["y"])],
        [vi("data", "f32", [3, 4])],
        [vi("y", "f32", [1])],
        [init("indices", np.array([[3, 0]], dtype=np.int64))],
        opset=13,
    )
    expect_error(lambda: import_model(model), "E_INDEX_OOB", "out of bounds")


@case
def test_gathernd_reject_oob_negative():
    model = mk_model(
        [helper.make_node("GatherND", ["data", "indices"], ["y"])],
        [vi("data", "f32", [3, 4])],
        [vi("y", "f32", [1])],
        [init("indices", np.array([[0, -5]], dtype=np.int64))],
        opset=13,
    )
    expect_error(lambda: import_model(model), "E_INDEX_OOB", "normalized")


@case
def test_gathernd_reject_batch_dims_nonzero():
    data = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
    indices = np.array([[1, 0], [0, 2]], dtype=np.int64)
    model = mk_model(
        [helper.make_node("GatherND", ["data", "indices"], ["y"], batch_dims=1)],
        [vi("data", "f32", data.shape)],
        [vi("y", "f32", [2])],
        [init("indices", indices)],
        opset=13,
    )
    expect_error(lambda: import_model(model), "E_ATTR_VALUE", "batch_dims")


@case
def test_gathernd_lowering_fail_closed():
    data = np.arange(12, dtype=np.float32).reshape(3, 4)
    indices = np.array([[0, 1], [1, 2]], dtype=np.int64)
    model = mk_model(
        [helper.make_node("GatherND", ["data", "indices"], ["y"])],
        [vi("data", "f32", data.shape)],
        [vi("y", "f32", [2])],
        [init("indices", indices)],
        opset=13,
    )
    g, _, _ = import_model(model, fold_constants=True)
    got = g.interpret({"data": data})["y"]
    np.testing.assert_allclose(got, ref_gather_nd(data, indices))
    expect_error(lambda: L.lower_graph(g), "E_LOWERING", "GatherND")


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
