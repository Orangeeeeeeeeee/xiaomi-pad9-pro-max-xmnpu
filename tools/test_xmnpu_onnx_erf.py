#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Host-only tests for P1 Erf MVP (importer + IR interpret, no lowering/device)."""
from __future__ import annotations

import math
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
_TMPDIR = os.environ.get("TMPDIR", "/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/.tmp_erf_gelu")
os.makedirs(_TMPDIR, exist_ok=True)
os.environ.setdefault("TMPDIR", _TMPDIR)
tempfile.tempdir = _TMPDIR

TP = {"f32": TensorProto.FLOAT, "f16": TensorProto.FLOAT16, "f64": TensorProto.DOUBLE, "i32": TensorProto.INT32}


def test(name, fn):
    global PASS, FAIL
    try:
        fn()
        print("  [PASS] %s" % name)
        PASS += 1
    except Exception as e:
        print("  [FAIL] %s: %s" % (name, e))
        FAIL += 1


def _mk_erf_model(shape, dtype="f32", *, dynamic_dim=None):
    dt = TP[dtype]
    shp = list(shape)
    if dynamic_dim is not None:
        # encode dynamic dim as string name dim param for ONNX value_info; importer should reject unresolved.
        vi = helper.make_tensor_value_info("X", dt, [shp[0] if i != dynamic_dim else "N" for i in range(len(shp))])
    else:
        vi = helper.make_tensor_value_info("X", dt, shp)
    out = helper.make_tensor_value_info("Y", dt, shp if dynamic_dim is None else [shp[0] if i != dynamic_dim else "N" for i in range(len(shp))])
    node = helper.make_node("Erf", ["X"], ["Y"])
    g = helper.make_graph([node], "erf_g", [vi], [out])
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 13)])
    m.ir_version = 8
    onnx.checker.check_model(m)
    return m


def _ref_erf(x: np.ndarray) -> np.ndarray:
    y = np.vectorize(math.erf, otypes=[np.float64])(x.astype(np.float64))
    return y.astype(x.dtype)


def _assert_erf(model, x, *, atol_f32=1e-6, atol_f16=1e-3):
    g = IM.import_onnx(model.SerializeToString())
    assert any(nd.op == "Erf" for nd in g.nodes), "Erf node should remain for runtime input"
    outs = g.interpret({"X": np.asarray(x)})
    y = outs["Y"]
    ref = _ref_erf(np.asarray(x))
    assert y.dtype == np.asarray(x).dtype
    assert y.shape == np.asarray(x).shape
    if np.asarray(x).dtype == np.float16:
        np.testing.assert_allclose(y.astype(np.float32), ref.astype(np.float32), atol=atol_f16, rtol=1e-3)
    else:
        np.testing.assert_allclose(y, ref, atol=atol_f32, rtol=0)
    # Optional ReferenceEvaluator cross-check (only if available; ImportError handled at module load).
    if ReferenceEvaluator is not None:
        yr = ReferenceEvaluator(model).run(None, {"X": np.asarray(x)})[0]
        if np.asarray(x).dtype == np.float16:
            np.testing.assert_allclose(y.astype(np.float32), yr.astype(np.float32), atol=atol_f16, rtol=1e-3)
        else:
            np.testing.assert_allclose(y, yr, atol=atol_f32, rtol=0)


def test_erf_f32_rank2():
    x = np.array([[-1.5, -0.5, 0.0, 0.5, 1.5], [2.0, -2.0, 0.1, -0.1, 3.0]], dtype=np.float32)
    _assert_erf(_mk_erf_model(x.shape, "f32"), x)


def test_erf_f32_rank3():
    x = np.linspace(-2.0, 2.0, 24, dtype=np.float32).reshape(2, 3, 4)
    _assert_erf(_mk_erf_model(x.shape, "f32"), x)


def test_erf_f32_rank4():
    x = np.linspace(-3.0, 3.0, 2 * 3 * 4 * 5, dtype=np.float32).reshape(2, 3, 4, 5)
    _assert_erf(_mk_erf_model(x.shape, "f32"), x)


def test_erf_f16_rank2():
    x = np.array([[-1.0, -0.25, 0.0, 0.25, 1.0], [2.0, -2.0, 0.5, -0.5, 1.5]], dtype=np.float16)
    _assert_erf(_mk_erf_model(x.shape, "f16"), x)


def test_erf_f16_rank4():
    x = np.linspace(-1.5, 1.5, 2 * 1 * 3 * 4, dtype=np.float16).reshape(2, 1, 3, 4)
    _assert_erf(_mk_erf_model(x.shape, "f16"), x)

def test_erf_f64_rank2():
    x = np.array([[-1.5, -0.5, 0.0, 0.5, 1.5], [2.0, -2.0, 0.1, -0.1, 3.0]], dtype=np.float64)
    _assert_erf(_mk_erf_model(x.shape, "f64"), x)


def test_erf_nan_inf():
    # ONNX Erf edge semantics: erf(nan)=nan, erf(+inf)=+1, erf(-inf)=-1.
    for dtype, atol in [("f32", 1e-6), ("f16", 1e-3)]:
        x = np.array([np.nan, np.inf, -np.inf, 0.0, -0.5], dtype=np.float32 if dtype == "f32" else np.float16)
        model = _mk_erf_model(x.shape, dtype)
        g = IM.import_onnx(model.SerializeToString())
        y = g.interpret({"X": x})["Y"]
        assert y.dtype == x.dtype, (dtype, y.dtype)
        assert np.isnan(y[0]), (dtype, y[0])
        np.testing.assert_allclose(y[1:3].astype(np.float32), np.array([1.0, -1.0], dtype=np.float32), atol=atol, rtol=0)
        np.testing.assert_allclose(y[3:].astype(np.float32), _ref_erf(x[3:]).astype(np.float32), atol=atol, rtol=(1e-3 if dtype == "f16" else 0))
        if ReferenceEvaluator is not None:
            yr = ReferenceEvaluator(model).run(None, {"X": x})[0]
            assert np.isnan(yr[0])
            np.testing.assert_allclose(yr[1:3].astype(np.float32), np.array([1.0, -1.0], dtype=np.float32), atol=atol, rtol=0)



def test_erf_const_fold():
    x = np.array([[0.1, -0.2], [0.3, -0.4]], dtype=np.float32)
    x_init = numpy_helper.from_array(x, "X")
    out = helper.make_tensor_value_info("Y", TensorProto.FLOAT, [2, 2])
    node = helper.make_node("Erf", ["X"], ["Y"])
    g = helper.make_graph([node], "g", [], [out], initializer=[x_init])
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 13)])
    m.ir_version = 8
    onnx.checker.check_model(m)
    gi = IM.import_onnx(m.SerializeToString())
    # folded: no Erf node remains (const folded by importer)
    assert not any(nd.op == "Erf" for nd in gi.nodes)
    y = gi.interpret({})["Y"]
    np.testing.assert_allclose(y, _ref_erf(x), atol=1e-6, rtol=0)


def test_dtype_rejected_i32():
    x = helper.make_tensor_value_info("X", TensorProto.INT32, [2, 3])
    y = helper.make_tensor_value_info("Y", TensorProto.INT32, [2, 3])
    node = helper.make_node("Erf", ["X"], ["Y"])
    g = helper.make_graph([node], "g", [x], [y])
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 13)])
    m.ir_version = 8
    try:
        IM.import_onnx(m.SerializeToString())
        assert False, "int32 should be rejected"
    except IR.XmnpuError as e:
        assert e.code == "E_DTYPE", (e.code, e.message)


def test_dynamic_shape_rejected():
    # unresolved symbolic dim 'N' must be rejected (static-shape contract)
    x = helper.make_tensor_value_info("X", TensorProto.FLOAT, ["N", 3])
    y = helper.make_tensor_value_info("Y", TensorProto.FLOAT, ["N", 3])
    node = helper.make_node("Erf", ["X"], ["Y"])
    g = helper.make_graph([node], "g", [x], [y])
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 13)])
    m.ir_version = 8
    try:
        IM.import_onnx(m.SerializeToString())
        assert False, "dynamic shape should be rejected"
    except IR.XmnpuError as e:
        assert e.code in ("E_DYNAMIC_SHAPE", "E_SHAPE_UNRESOLVED", "E_GRAPH", "E_ATTR_VALUE"), (e.code, e.message)


def test_lowering_fail_closed():
    x = np.array([[-1.0, 1.0]], dtype=np.float32)
    m = _mk_erf_model(x.shape, "f32")
    g = IM.import_onnx(m.SerializeToString())
    try:
        L.lower_graph(g)
        assert False, "lowering should fail-closed"
    except IR.XmnpuError as e:
        assert e.code == "E_LOWERING", (e.code, e.message)
        assert "Erf" in e.message


def test_invalid_input_count_rejected():
    # Erf expects 1 input; model with 2 inputs is invalid for Erf schema but importer should diagnose cleanly.
    x = helper.make_tensor_value_info("X", TensorProto.FLOAT, [2])
    x2 = helper.make_tensor_value_info("X2", TensorProto.FLOAT, [2])
    y = helper.make_tensor_value_info("Y", TensorProto.FLOAT, [2])
    node = helper.make_node("Erf", ["X", "X2"], ["Y"])
    g = helper.make_graph([node], "g", [x, x2], [y])
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 13)])
    m.ir_version = 8
    # onnx checker may reject this schema-invalid graph; importer path should still give structured XmnpuError.
    try:
        IM.import_onnx(m.SerializeToString())
        assert False, "should reject"
    except IR.XmnpuError as e:
        assert e.code == "E_GRAPH", (e.code, e.message)
        assert "Erf expects at most 1 input" in e.message, (e.code, e.message)
        assert "got 2" in e.message, (e.code, e.message)


def main():
    print("=== Erf host MVP ===")
    test("erf f32 rank2", test_erf_f32_rank2)
    test("erf f32 rank3", test_erf_f32_rank3)
    test("erf f32 rank4", test_erf_f32_rank4)
    test("erf f16 rank2", test_erf_f16_rank2)
    test("erf f16 rank4", test_erf_f16_rank4)
    test("erf f64 rank2", test_erf_f64_rank2)
    test("erf nan/inf boundary", test_erf_nan_inf)
    test("erf const fold", test_erf_const_fold)
    test("dtype rejected i32", test_dtype_rejected_i32)
    test("dynamic shape rejected", test_dynamic_shape_rejected)
    test("lowering fail-closed", test_lowering_fail_closed)
    test("invalid input count rejected", test_invalid_input_count_rejected)
    print("RESULT %d/%d passed, %d failed" % (PASS, PASS + FAIL, FAIL))
    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
