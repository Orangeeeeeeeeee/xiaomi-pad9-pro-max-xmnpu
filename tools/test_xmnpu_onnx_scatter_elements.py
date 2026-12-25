#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Host-only tests for P1 ScatterElements MVP (constant indices, reduction=none).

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


def ref_scatter_elements(data, indices, updates, axis=0):
    out = np.array(data, copy=True)
    ind = np.asarray(indices).astype(np.int64)
    upd = np.asarray(updates)
    axis = int(axis)
    if axis < 0:
        axis += out.ndim
    for coord in np.ndindex(*ind.shape):
        idxv = int(ind[coord])
        if idxv < 0:
            idxv += out.shape[axis]
        dst = list(coord)
        dst[axis] = idxv
        out[tuple(dst)] = upd[coord]
    return out


def run_case(data, indices, updates, *, dtype="f32", axis=0, rtol=0, atol=0):
    data = np.asarray(data, dtype=NP[dtype])
    updates = np.asarray(updates, dtype=NP[dtype])
    indices = np.asarray(indices, dtype=np.int64)
    model = mk_model(
        [helper.make_node("ScatterElements", ["data", "indices", "updates"], ["y"], axis=int(axis))],
        [vi("data", dtype, data.shape), vi("updates", dtype, updates.shape)],
        [vi("y", dtype, data.shape)],
        [init("indices", indices)],
        opset=13,
    )
    onnx.checker.check_model(model)
    g, _, _ = import_model(model, fold_constants=True)
    got = g.interpret({"data": data, "updates": updates})["y"]
    ref = ref_scatter_elements(data, indices, updates, axis=axis)
    np.testing.assert_allclose(got, ref, rtol=rtol, atol=atol)
    assert got.shape == data.shape
    assert got.dtype == data.dtype
    # ReferenceEvaluator cross-check when available (ImportError only; assertion
    # mismatches must fail the test, not be swallowed).
    try:
        from onnx.reference import ReferenceEvaluator
    except ImportError:
        ReferenceEvaluator = None
    if ReferenceEvaluator is not None:
        ref2 = ReferenceEvaluator(model).run(None, {"data": data, "updates": updates})[0]
        np.testing.assert_allclose(got, ref2, rtol=rtol, atol=atol)
    return got


@case
def test_scatterelements_rank2_axis0_f32():
    data = np.arange(6, dtype=np.float32).reshape(2, 3)
    indices = np.array([[1, 0, 1], [0, 1, 0]], dtype=np.int64)
    updates = np.array([[100, 200, 300], [400, 500, 600]], dtype=np.float32)
    run_case(data, indices, updates, dtype="f32", axis=0)


@case
def test_scatterelements_rank2_axis1_f32_negative_axis():
    data = np.arange(6, dtype=np.float32).reshape(2, 3)
    # includes negative axis (-1 == 1) and negative indices (-1 -> 2, -3 -> 0)
    indices = np.array([[0, -1, 1], [-1, -3, -2]], dtype=np.int64)  # normalizes to [[0,2,1],[2,0,1]]
    updates = np.array([[10, 20, 30], [40, 50, 60]], dtype=np.float32)
    run_case(data, indices, updates, dtype="f32", axis=-1)


@case
def test_scatterelements_rank3_axis1_f16_negative_index():
    rng = np.random.default_rng(0)
    data = rng.standard_normal((2, 3, 4)).astype(np.float16)
    # negative indices present; each (batch, width) column has unique target axis indices.
    indices = np.zeros((2, 2, 4), dtype=np.int64)
    indices[0] = np.array([[-1, 0, 1, -2], [0, 2, -3, 2]], dtype=np.int64)
    indices[1] = np.array([[1, -1, 0, 2], [2, 0, -2, 0]], dtype=np.int64)
    updates = rng.standard_normal(indices.shape).astype(np.float16)
    run_case(data, indices, updates, dtype="f16", axis=1, rtol=0, atol=0)


@case
def test_scatterelements_i32_u8():
    data_i32 = np.zeros((2, 3), dtype=np.int32)
    indices = np.array([[0, 1, 0], [1, 0, 1]], dtype=np.int64)
    updates = np.array([[1, 2, 3], [4, 5, 6]], dtype=np.int32)
    run_case(data_i32, indices, updates, dtype="i32", axis=0)

    data_u8 = np.zeros((2, 3), dtype=np.uint8)
    run_case(data_u8, indices, np.array([[9, 8, 7], [6, 5, 4]], dtype=np.uint8), dtype="u8", axis=0)


@case
def test_scatterelements_reject_dynamic_indices():
    model = mk_model(
        [helper.make_node("ScatterElements", ["data", "indices", "updates"], ["y"], axis=0)],
        [vi("data", "f32", [2, 3]), vi("indices", "i64", [2, 3]), vi("updates", "f32", [2, 3])],
        [vi("y", "f32", [2, 3])],
        [],
    )
    expect_error(lambda: IM.import_onnx(model.SerializeToString(), fold_constants=True), "E_SCATTER_DYNAMIC_INDEX")


@case
def test_scatterelements_reject_reduction_add():
    model = mk_model(
        [helper.make_node("ScatterElements", ["data", "indices", "updates"], ["y"], axis=0, reduction="add")],
        [vi("data", "f32", [2, 3]), vi("updates", "f32", [2, 3])],
        [vi("y", "f32", [2, 3])],
        [init("indices", np.zeros((2, 3), dtype=np.int64))],
    )
    expect_error(lambda: IM.import_onnx(model.SerializeToString(), fold_constants=True), "E_SCATTER_REDUCTION_UNSUPPORTED")


@case
def test_scatterelements_reject_non_int64_indices():
    model = mk_model(
        [helper.make_node("ScatterElements", ["data", "indices", "updates"], ["y"], axis=0)],
        [vi("data", "f32", [2, 3]), vi("updates", "f32", [2, 3])],
        [vi("y", "f32", [2, 3])],
        [init("indices", np.zeros((2, 3), dtype=np.int32))],
    )
    expect_error(lambda: IM.import_onnx(model.SerializeToString(), fold_constants=True), "E_DTYPE", "int64")


@case
def test_scatterelements_reject_shape_mismatch():
    model = mk_model(
        [helper.make_node("ScatterElements", ["data", "indices", "updates"], ["y"], axis=0)],
        [vi("data", "f32", [2, 3]), vi("updates", "f32", [2, 2])],
        [vi("y", "f32", [2, 3])],
        [init("indices", np.zeros((2, 3), dtype=np.int64))],
    )
    expect_error(lambda: IM.import_onnx(model.SerializeToString(), fold_constants=True), "E_SHAPE_INFER", "updates shape")


@case
def test_scatterelements_reject_rank_mismatch():
    model = mk_model(
        [helper.make_node("ScatterElements", ["data", "indices", "updates"], ["y"], axis=0)],
        [vi("data", "f32", [2, 3]), vi("updates", "f32", [2, 3])],
        [vi("y", "f32", [2, 3])],
        [init("indices", np.zeros((6,), dtype=np.int64))],
    )
    expect_error(lambda: IM.import_onnx(model.SerializeToString(), fold_constants=True), "E_SHAPE_INFER", "rank")


@case
def test_scatterelements_reject_bad_axis():
    model = mk_model(
        [helper.make_node("ScatterElements", ["data", "indices", "updates"], ["y"], axis=2)],
        [vi("data", "f32", [2, 3]), vi("updates", "f32", [2, 3])],
        [vi("y", "f32", [2, 3])],
        [init("indices", np.zeros((2, 3), dtype=np.int64))],
    )
    expect_error(lambda: IM.import_onnx(model.SerializeToString(), fold_constants=True), "E_ATTR_VALUE", "axis")


@case
def test_scatterelements_reject_oob_and_duplicate():
    model_oob = mk_model(
        [helper.make_node("ScatterElements", ["data", "indices", "updates"], ["y"], axis=1)],
        [vi("data", "f32", [2, 3]), vi("updates", "f32", [2, 3])],
        [vi("y", "f32", [2, 3])],
        [init("indices", np.array([[0, 1, 3], [1, 0, 2]], dtype=np.int64))],
    )
    expect_error(lambda: IM.import_onnx(model_oob.SerializeToString(), fold_constants=True), "E_INDEX_OOB")

    model_dup = mk_model(
        [helper.make_node("ScatterElements", ["data", "indices", "updates"], ["y"], axis=0)],
        [vi("data", "f32", [2, 3]), vi("updates", "f32", [2, 3])],
        [vi("y", "f32", [2, 3])],
        [init("indices", np.array([[0, 1, -2], [0, 0, 1]], dtype=np.int64))],  # (0,0) duplicated
    )
    expect_error(lambda: IM.import_onnx(model_dup.SerializeToString(), fold_constants=True), "E_SCATTER_DUPLICATE_INDEX")


@case
def test_scatterelements_lowering_fail_closed():
    g = IR.Graph(name="s")
    g.add_input("data", "f32", (2, 3))
    g.add_input("updates", "f32", (2, 3))
    g.add_const("indices", "i64", (2, 3), np.zeros((2, 3), dtype=np.int64))
    g.add_node("ScatterElements", ["data", "indices", "updates"], ["y"], attrs={"axis": 0, "reduction": "none"})
    g.add_value("y", "f32", (2, 3))
    g.add_output("y")
    expect_error(lambda: L.lower_graph(g), "E_LOWERING", "ScatterElements")


@case
def test_non_axis_dim_exceeds_data_rejected():
    # ONNX: indices.shape[i] <= data.shape[i] for all i != axis.
    # axis=0 => dim1 is non-axis; indices dim1=4 > data dim1=3 must fail clearly (no native IndexError).
    data = np.arange(6, dtype=np.float32).reshape(2, 3)
    indices = np.zeros((2, 4), dtype=np.int64)
    updates = np.zeros((2, 4), dtype=np.float32)
    model = mk_model(
        [helper.make_node("ScatterElements", ["data", "indices", "updates"], ["y"], axis=0)],
        [vi("data", "f32", data.shape), vi("updates", "f32", updates.shape)],
        [vi("y", "f32", data.shape)],
        [init("indices", indices)],
        opset=13,
    )
    onnx.checker.check_model(model)
    expect_error(lambda: import_model(model), "E_SHAPE_INFER", "indices shape dim 1 (4) exceeds data shape dim 1 (3)")


@case
def test_interpret_non_axis_dim_exceeds_data_fail_closed():
    # Bypass importer to ensure IR interpret is also fail-closed (structured XmnpuError, not IndexError).
    data = np.arange(6, dtype=np.float32).reshape(2, 3)
    indices = np.zeros((2, 4), dtype=np.int64)  # dim1 exceeds data dim1
    updates = np.zeros((2, 4), dtype=np.float32)
    g = IR.Graph(name="g")
    g.add_input("data", "f32", (2, 3))
    g.add_input("updates", "f32", (2, 4))
    g.add_const("indices", "i64", (2, 4), indices)
    g.add_node("ScatterElements", ["data", "indices", "updates"], ["y"], attrs={"axis": 0, "reduction": "none"}, name="se")
    g.add_value("y", "f32", (2, 3))
    g.add_output("y")
    try:
        g.interpret({"data": data, "updates": updates})
    except IR.XmnpuError as exc:
        assert exc.code == "E_SHAPE_INFER", exc
        msg = exc.format()
        assert "indices shape dim 1 (4) exceeds data shape dim 1 (3)" in msg, msg
        return
    except IndexError as exc:
        raise AssertionError(f"interpret raised native IndexError instead of XmnpuError: {exc}")
    raise AssertionError("expected E_SHAPE_INFER")


@case
def test_rank2_axis0_non_axis_dim_smaller_than_data():
    # indices.shape[1]=3 < data.shape[1]=4 is legal (non-axis dim may be smaller).
    rng = np.random.default_rng(7)
    data = rng.standard_normal((3, 4), dtype=np.float32)
    indices = np.array([[0, 2, 1],
                        [2, 0, 2]], dtype=np.int64)  # (2,3)
    updates = rng.standard_normal((2, 3), dtype=np.float32)
    run_case(data, indices, updates, dtype="f32", axis=0, atol=0, rtol=0)


@case
def test_scatternd_still_supported():
    # Regression: ScatterND MVP must remain supported.
    data = np.arange(6, dtype=np.float32).reshape(2, 3)
    indices = np.array([[0, 1], [1, 2]], dtype=np.int64)
    updates = np.array([100.0, 200.0], dtype=np.float32)
    model = mk_model(
        [helper.make_node("ScatterND", ["data", "indices", "updates"], ["y"])],
        [vi("data", "f32", [2, 3]), vi("updates", "f32", [2])],
        [vi("y", "f32", [2, 3])],
        [init("indices", indices)],
    )
    g, _, _ = import_model(model, fold_constants=True)
    got = g.interpret({"data": data, "updates": updates})["y"]
    np.testing.assert_allclose(got, np.array([[0, 100, 2], [3, 4, 200]], dtype=np.float32))


def main(argv: Sequence[str] | None = None) -> int:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("-k", "--only", default=None)
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args(argv)
    tests = [(fn.__name__, fn) for fn in TESTS]
    if args.list:
        for n, _ in tests:
            print(n)
        return 0
    if args.only:
        keys = [s for s in args.only.split(",") if s]
        tests = [(n, fn) for n, fn in tests if any(k in n for k in keys)]
    failed = []
    for i, (name, fn) in enumerate(tests, 1):
        try:
            fn()
            print(f"PASS {i:2d}/{len(tests)} {name}")
        except Exception as exc:
            print(f"FAIL {i:2d}/{len(tests)} {name}: {type(exc).__name__}: {exc}")
            failed.append((name, exc))
    print(f"\n{len(tests)-len(failed)}/{len(tests)} passed, {len(failed)} failed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
