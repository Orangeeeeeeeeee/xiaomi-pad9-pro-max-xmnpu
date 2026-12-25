#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Host-only tests for P1 ScatterND MVP (constant indices, reduction=none).

Covers importer + IR host interpret semantics and fail-closed lowering/diagnostics.
No device access, no network.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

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


def ref_scatternd(data, indices, updates):
    out = np.array(data, copy=True)
    ind = np.asarray(indices).astype(np.int64)
    upd = np.asarray(updates)
    K = ind.shape[-1]
    flat_idx = ind.reshape(-1, K)
    flat_up = upd.reshape(-1)
    for i in range(flat_idx.shape[0]):
        key = []
        for axis in range(K):
            v = int(flat_idx[i, axis])
            dim = out.shape[axis]
            if v < 0:
                v += dim
            key.append(v)
        out[tuple(key)] = flat_up[i]
    return out


def run_scatter_case(data, indices, updates, dtype="f32", rtol=0, atol=0):
    data = np.asarray(data, dtype=NP[dtype])
    updates = np.asarray(updates, dtype=NP[dtype])
    indices = np.asarray(indices, dtype=np.int64)
    model = mk_model(
        [helper.make_node("ScatterND", ["data", "indices", "updates"], ["y"])],
        [vi("data", dtype, data.shape), vi("updates", dtype, updates.shape)],
        [vi("y", dtype, data.shape)],
        [init("indices", indices)],
        opset=13,
    )
    onnx.checker.check_model(model)
    g, _, _ = import_model(model, fold_constants=True)
    got = g.interpret({"data": data, "updates": updates})["y"]
    ref = ref_scatternd(data, indices, updates)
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
def test_scatternd_rank2_f32_basic():
    data = np.arange(6, dtype=np.float32).reshape(2, 3)
    indices = np.array([[0, 1], [1, 2]], dtype=np.int64)
    updates = np.array([100.0, 200.0], dtype=np.float32)
    run_scatter_case(data, indices, updates, dtype="f32")


@case
def test_scatternd_rank3_f16_negative_index():
    rng = np.random.default_rng(0)
    data = rng.standard_normal((2, 3, 4)).astype(np.float16)
    indices = np.array([[0, -1, 2], [1, 0, -4]], dtype=np.int64)
    updates = np.array([np.float16(7.5), np.float16(-2.25)], dtype=np.float16)
    run_scatter_case(data, indices, updates, dtype="f16", rtol=0, atol=0)


@case
def test_scatternd_i32_and_u8():
    data_i32 = np.zeros((2, 2), dtype=np.int32)
    run_scatter_case(data_i32, np.array([[0, 0], [1, 1]], dtype=np.int64), np.array([9, -3], dtype=np.int32), dtype="i32")
    data_u8 = np.zeros((2, 3), dtype=np.uint8)
    run_scatter_case(data_u8, np.array([[0, 2], [1, 0]], dtype=np.int64), np.array([255, 7], dtype=np.uint8), dtype="u8")


@case
def test_scatternd_reject_dynamic_indices():
    model = mk_model(
        [helper.make_node("ScatterND", ["data", "indices", "updates"], ["y"])],
        [vi("data", "f32", [2, 3]), vi("indices", "i64", [2, 2]), vi("updates", "f32", [2])],
        [vi("y", "f32", [2, 3])],
        [],
    )
    expect_error(lambda: IM.import_onnx(model.SerializeToString(), fold_constants=True), "E_SCATTER_DYNAMIC_INDEX")


@case
def test_scatternd_reject_reduction_add():
    model = mk_model(
        [helper.make_node("ScatterND", ["data", "indices", "updates"], ["y"], reduction="add")],
        [vi("data", "f32", [2, 3]), vi("updates", "f32", [1])],
        [vi("y", "f32", [2, 3])],
        [init("indices", np.array([[0, 0]], dtype=np.int64))],
    )
    expect_error(lambda: IM.import_onnx(model.SerializeToString(), fold_constants=True), "E_SCATTER_REDUCTION_UNSUPPORTED")


@case
def test_scatternd_reject_k_not_rank():
    model = mk_model(
        [helper.make_node("ScatterND", ["data", "indices", "updates"], ["y"])],
        [vi("data", "f32", [2, 3, 4]), vi("updates", "f32", [2, 4])],
        [vi("y", "f32", [2, 3, 4])],
        [init("indices", np.array([[0, 1], [1, 2]], dtype=np.int64))],  # K=2 rank=3
    )
    expect_error(lambda: IM.import_onnx(model.SerializeToString(), fold_constants=True), "E_SCATTER_UNSUPPORTED", "K")


@case
def test_scatternd_reject_non_int64_indices():
    model = mk_model(
        [helper.make_node("ScatterND", ["data", "indices", "updates"], ["y"])],
        [vi("data", "f32", [2, 3]), vi("updates", "f32", [1])],
        [vi("y", "f32", [2, 3])],
        [init("indices", np.array([[0, 1]], dtype=np.int32))],
    )
    expect_error(lambda: IM.import_onnx(model.SerializeToString(), fold_constants=True), "E_DTYPE", "int64")


@case
def test_scatternd_reject_oob_and_duplicate():
    base_data = np.zeros((2, 3), dtype=np.float32)
    base_updates = np.array([1.0], dtype=np.float32)
    model_oob = mk_model(
        [helper.make_node("ScatterND", ["data", "indices", "updates"], ["y"])],
        [vi("data", "f32", [2, 3]), vi("updates", "f32", [1])],
        [vi("y", "f32", [2, 3])],
        [init("indices", np.array([[2, 0]], dtype=np.int64))],
    )
    expect_error(lambda: IM.import_onnx(model_oob.SerializeToString(), fold_constants=True), "E_INDEX_OOB")

    model_dup = mk_model(
        [helper.make_node("ScatterND", ["data", "indices", "updates"], ["y"])],
        [vi("data", "f32", [2, 3]), vi("updates", "f32", [2])],
        [vi("y", "f32", [2, 3])],
        [init("indices", np.array([[0, 1], [-2, 1]], dtype=np.int64))],  # same after normalize
    )
    expect_error(lambda: IM.import_onnx(model_dup.SerializeToString(), fold_constants=True), "E_SCATTER_DUPLICATE_INDEX")


@case
def test_scatternd_reject_bad_updates_shape():
    model = mk_model(
        [helper.make_node("ScatterND", ["data", "indices", "updates"], ["y"])],
        [vi("data", "f32", [2, 3]), vi("updates", "f32", [2, 1])],
        [vi("y", "f32", [2, 3])],
        [init("indices", np.array([[0, 1], [1, 2]], dtype=np.int64))],
    )
    expect_error(lambda: IM.import_onnx(model.SerializeToString(), fold_constants=True), "E_SHAPE_INFER", "updates shape")


@case
def test_scatternd_lowering_fail_closed():
    # Craft a valid ScatterND IR graph with rank-2+ inputs so lowering reaches
    # op dispatch (not pre-scan rank guard) and emits explicit ScatterND diagnostic.
    # data rank2 (2,2), indices const shape (2,1,2) => K=2==rank(data),
    # updates shape (2,1) rank2 (valid), output (2,2).
    g = IR.Graph(name="s")
    g.add_input("data", "f32", (2, 2))
    g.add_input("updates", "f32", (2, 1))
    g.add_const("indices", "i64", (2, 1, 2), np.array([[[0, 0]], [[1, 1]]], dtype=np.int64))
    g.add_node("ScatterND", ["data", "indices", "updates"], ["y"], attrs={"reduction": "none"})
    g.add_value("y", "f32", (2, 2))
    g.add_output("y")
    expect_error(lambda: L.lower_graph(g), "E_LOWERING", "ScatterND")


@case
def test_scatterelements_dynamic_indices_rejected():
    # ScatterElements const-index MVP is supported; dynamic (non-const) indices remain rejected.
    model = mk_model(
        [helper.make_node("ScatterElements", ["data", "indices", "updates"], ["y"], axis=0)],
        [vi("data", "f32", [2, 3]), vi("indices", "i64", [2, 3]), vi("updates", "f32", [2, 3])],
        [vi("y", "f32", [2, 3])],
        [],
    )
    expect_error(lambda: IM.import_onnx(model.SerializeToString(), fold_constants=True), "E_SCATTER_DYNAMIC_INDEX", "ScatterElements")


@case
def test_scatternd_reject_non_initializer_indices_even_if_const_foldable_expr_not_possible_here():
    # Runtime-shaped indices (graph input) must be rejected.
    model = mk_model(
        [helper.make_node("ScatterND", ["data", "indices", "updates"], ["y"])],
        [vi("data", "f16", [2, 2]), vi("indices", "i64", [1, 2]), vi("updates", "f16", [1])],
        [vi("y", "f16", [2, 2])],
        [],
    )
    expect_error(lambda: IM.import_onnx(model.SerializeToString(), fold_constants=True), "E_SCATTER_DYNAMIC_INDEX")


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
