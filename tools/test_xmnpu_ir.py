#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Local tests for xmnpu IR v2 (tools/xmnpu_ir.py) and ONNX importer v2
(tools/xmnpu_onnx_importer.py).

Run with the repository venv:

    tools/mlvenv/bin/python tools/test_xmnpu_ir.py
    tools/mlvenv/bin/python tools/test_xmnpu_ir.py --only fold
    tools/mlvenv/bin/python tools/test_xmnpu_ir.py --list

No device access, no network: pure host-side checks (numpy + onnx + optional
onnxruntime reference for constant-folding numerics).
"""
from __future__ import annotations

import json
import math
import os
import sys
import tempfile
import time
import traceback
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / "tools"
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

import onnx  # noqa: E402
from onnx import TensorProto, helper, numpy_helper  # noqa: E402

import xmnpu_ir as IR  # noqa: E402
import xmnpu_onnx_importer as IM  # noqa: E402

TP: Dict[str, int] = {
    "f32": TensorProto.FLOAT,
    "f16": TensorProto.FLOAT16,
    "f64": TensorProto.DOUBLE,
    "i8": TensorProto.INT8,
    "u8": TensorProto.UINT8,
    "i16": TensorProto.INT16,
    "i32": TensorProto.INT32,
    "i64": TensorProto.INT64,
    "bool": TensorProto.BOOL,
    "fp8": TensorProto.FLOAT8E4M3FN,
    "fp8e5m2": TensorProto.FLOAT8E5M2,
}
NP: Dict[str, Any] = {
    "f32": np.float32,
    "f16": np.float16,
    "f64": np.float64,
    "i8": np.int8,
    "u8": np.uint8,
    "i16": np.int16,
    "i32": np.int32,
    "i64": np.int64,
    "bool": np.bool_,
}

TESTS: List[Any] = []
_ORT_MODULE: Any = None


def case(fn: Any) -> Any:
    TESTS.append(fn)
    return fn


# ---------------------------------------------------------------------------
# Model / graph helpers
# ---------------------------------------------------------------------------
def vi(name: str, dtype: str = "f32", shape: Any = None) -> Any:
    """ONNX ValueInfo with an xmnpu dtype name and optional shape."""
    return helper.make_tensor_value_info(name, TP[dtype], list(shape) if shape is not None else None)


def init(name: str, arr: Any) -> Any:
    a = np.asarray(arr)
    return numpy_helper.from_array(a, name)


def mk_model(nodes: Sequence[Any], inputs: Sequence[Any], outputs: Sequence[Any],
             initializers: Sequence[Any] = (), opset: int = 17,
             ir_version: int = 8, name: str = "test") -> Any:
    g = helper.make_graph(list(nodes), name, list(inputs), list(outputs), list(initializers))
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", opset)])
    m.ir_version = ir_version
    return m


def model_bytes(model: Any) -> bytes:
    return model.SerializeToString()


def import_model(nodes: Sequence[Any], inputs: Sequence[Any], outputs: Sequence[Any],
                 initializers: Sequence[Any] = (), opset: int = 17,
                 ir_version: int = 8, **kw: Any) -> Tuple[IR.Graph, bytes, Any]:
    model = mk_model(nodes, inputs, outputs, initializers, opset=opset, ir_version=ir_version)
    raw = model_bytes(model)
    return IM.import_onnx(raw, **kw), raw, model


def check_shape(label: str, nodes: Sequence[Any], inputs: Sequence[Any],
                outputs: Sequence[Any], initializers: Sequence[Any] = (),
                opset: int = 17, **kw: Any) -> IR.Graph:
    """Import a model whose declared output dtypes/shapes are the expected ones.

    import_onnx validates every declared graph output against inferred dtype
    and shape, so a clean import asserts the operator's shape/dtype rule.
    """
    try:
        graph, _, _ = import_model(nodes, inputs, outputs, initializers, opset=opset, **kw)
    except Exception as exc:
        raise AssertionError(f"shape case {label!r} failed: {type(exc).__name__}: {exc}") from exc
    assert graph.verify() == []
    return graph


def expect_error(fn: Any, code: Any, contains: Optional[str] = None) -> Any:
    codes = (code,) if isinstance(code, str) else tuple(code)
    try:
        fn()
    except IR.XmnpuError as exc:
        assert exc.code in codes, f"expected {codes}, got {exc.code}: {exc}"
        if contains is not None:
            text = str(exc)
            assert contains.lower() in text.lower(), f"{contains!r} not in error: {text}"
        # structured diagnostics must serialize
        as_dict = exc.to_dict()
        assert as_dict["error"]["code"] == exc.code
        assert as_dict["diagnostics"][0]["code"] == exc.code
        parsed = json.loads(exc.to_json())
        assert parsed["error"]["code"] == exc.code
        assert isinstance(exc.diagnostics, list) and len(exc.diagnostics) >= 1
        return exc
    except AssertionError:
        raise
    except Exception as exc:  # pragma: no cover - diagnostic regression
        raise AssertionError(f"expected XmnpuError {codes}, got {type(exc).__name__}: {exc}") from exc
    raise AssertionError(f"expected XmnpuError {codes}, but call succeeded")


def val_array(graph: IR.Graph, name: str) -> np.ndarray:
    v = graph.value(name)
    assert v.const is not None, f"value {name!r} is not a constant"
    return IR.bytes_to_array(v.const, v.dtype, v.shape)


def fold_stats(graph: IR.Graph) -> Dict[str, Any]:
    return dict((graph.metadata or {}).get("fold", {}))


def ort_run(model_or_raw: Any, feeds: Optional[Dict[str, np.ndarray]] = None) -> Dict[str, np.ndarray]:
    global _ORT_MODULE
    if _ORT_MODULE is None:
        import onnxruntime as ort
        _ORT_MODULE = ort
    raw = model_or_raw if isinstance(model_or_raw, (bytes, bytearray)) else model_or_raw.SerializeToString()
    so = _ORT_MODULE.SessionOptions()
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    so.log_severity_level = 3
    sess = _ORT_MODULE.InferenceSession(bytes(raw), sess_options=so, providers=["CPUExecutionProvider"])
    outs = sess.run(None, {k: np.asarray(v) for k, v in (feeds or {}).items()})
    names = [o.name for o in sess.get_outputs()]
    return dict(zip(names, outs))


def assert_close(actual: Any, expected: Any, *, rtol: float = 1e-5, atol: float = 1e-6,
                 label: str = "") -> None:
    a = np.asarray(actual)
    e = np.asarray(expected)
    assert a.shape == e.shape, f"{label}: shape {a.shape} != {e.shape}"
    if a.dtype.kind == "f" or e.dtype.kind == "f":
        np.testing.assert_allclose(a.astype(np.float64), e.astype(np.float64),
                                   rtol=rtol, atol=atol, equal_nan=True, err_msg=label)
    else:
        np.testing.assert_array_equal(a, e, err_msg=label)


# ===========================================================================
# 1. IR v2 core
# ===========================================================================
@case
def test_ir_builder_json_roundtrip() -> None:
    assert IR.IR_VERSION == "2.0" and IR.MIN_OPSET == 13 and IR.MAX_OPSET == 17
    g = IR.Graph(name="basic", opset=17)
    x = g.add_input("x", "float32", (2, 3), layout="NC")  # alias -> f32
    assert x.dtype == "f32" and x.shape == (2, 3) and x.layout == "NC"
    w = np.arange(6, dtype=np.float32).reshape(3, 2)
    g.add_const("w", "f32", (3, 2), w)
    g.add_value("h", "f32", (2, 2))
    g.add_value("y", "f32", (2, 2))
    g.add_node("MatMul", ["x", "w"], ["h"], name="mm")
    g.add_node("Relu", ["h"], ["y"])
    g.add_output("y")
    assert g.verify() == []
    assert g.nodes[0].op == "MatMul" and g.nodes[0].inputs == ["x", "w"]
    assert g.nodes[1].outputs == ["y"]
    np.testing.assert_array_equal(val_array(g, "w"), w)

    s = g.to_json()
    obj = json.loads(s)
    for key in ("ir_version", "nodes", "values", "inputs", "outputs"):
        assert key in obj, f"missing JSON key {key}"
    assert obj["ir_version"] == "2.0"
    g2 = IR.Graph.from_json(s)
    assert g2.verify() == []
    assert g2.to_json() == s
    assert g2.outputs == ["y"] and [n.op for n in g2.nodes] == ["MatMul", "Relu"]
    np.testing.assert_array_equal(val_array(g2, "w"), w)

    # from_dict/to_dict round-trip
    g3 = IR.Graph.from_dict(g.to_dict())
    assert g3.to_json() == s

    with tempfile.TemporaryDirectory() as td:
        path = os.path.join(td, "g.json")
        g.save(path)
        g4 = IR.Graph.load(path)
        assert g4.to_json() == s


@case
def test_ir_dtypes_and_byte_codecs() -> None:
    assert set(IR.DTYPES) >= {"f32", "f16", "i8", "u8", "fp8", "fp8e5m2", "bool", "i32", "i64"}
    assert IR.DTYPES["f32"].itemsize == 4 and IR.DTYPES["f16"].itemsize == 2
    assert IR.DTYPES["fp8"].itemsize == 1 and IR.DTYPES["u8"].itemsize == 1
    assert IR.numpy_dtype("f32") == np.float32 and IR.numpy_dtype("f16") == np.float16
    assert IR.numel_of((2, 3, 4)) == 24 and IR.numel_of(()) == 1
    assert IR.nbytes_of("f32", (2, 3)) == 24 and IR.nbytes_of("f16", (2, 3)) == 12

    for dt, arr in [
        ("f32", np.arange(6, dtype=np.float32).reshape(2, 3)),
        ("f16", np.arange(6, dtype=np.float16).reshape(2, 3)),
        ("i8", np.array([-128, -1, 0, 1, 127], dtype=np.int8)),
        ("u8", np.array([0, 1, 127, 255], dtype=np.uint8)),
        ("bool", np.array([True, False, True], dtype=bool)),
    ]:
        raw = IR.array_to_bytes(arr, dt)
        assert len(raw) == arr.size * IR.DTYPES[dt].itemsize
        assert raw == arr.tobytes()
        back = IR.bytes_to_array(raw, dt, arr.shape)
        assert back.dtype == IR.numpy_dtype(dt)
        np.testing.assert_array_equal(back, arr)

    # alias canonicalisation through the builder/JSON path
    g = IR.Graph(name="aliases")
    g.add_input("a", "int8", (2,))
    g.add_input("b", "uint8", (2,))
    g.add_input("c", "float16", (2,))
    g.add_input("d", "float8e4m3fn", (2,))
    assert g.value("a").dtype == "i8" and g.value("b").dtype == "u8"
    assert g.value("c").dtype == "f16" and g.value("d").dtype == "fp8"


@case
def test_ir_verify_diagnostics() -> None:
    # cycle -> E_TOPOLOGY
    g = IR.Graph(name="cycle")
    g.add_input("x", "f32", (2,))
    g.add_value("a", "f32", (2,))
    g.add_value("b", "f32", (2,))
    g.add_node("Relu", ["b"], ["a"], name="n0")
    g.add_node("Neg", ["a"], ["b"], name="n1")
    g.add_output("a")
    codes = [d.code for d in g.verify()]
    assert "E_TOPOLOGY" in codes and codes.count("E_TOPOLOGY") == 2
    expect_error(g.topo_sort, "E_TOPOLOGY")
    try:
        g.verify()
    except Exception as exc:  # verify returns list, topo_sort raises
        raise AssertionError(f"verify() should return diagnostics, raised {exc!r}")

    # duplicate definition -> E_SSA
    g = IR.Graph(name="dup")
    g.add_input("x", "f32", (2,))
    g.add_value("y", "f32", (2,))
    g.add_value("z", "f32", (2,))
    g.add_node("Relu", ["x"], ["y"], name="n0")
    g.add_node("Neg", ["x"], ["y"], name="n1")
    g.add_node("Abs", ["y"], ["z"], name="n2")
    g.add_output("z")
    assert [d.code for d in g.verify()] == ["E_SSA"]

    # bad const length -> E_SHAPE_INFER
    g = IR.Graph(name="const")
    g.add_input("x", "f32", (2,))
    g.add_value("c", "f32", (2,), const=b"\x00" * 4)
    g.add_value("y", "f32", (2,))
    g.add_node("Add", ["x", "c"], ["y"], name="n0")
    g.add_output("y")
    assert [d.code for d in g.verify()] == ["E_SHAPE_INFER"]

    # symbolic dim -> E_DYNAMIC_SHAPE
    g = IR.Graph(name="dyn")
    g.add_input("x", "f32", (2,))
    g.values["y"] = IR.Value(name="y", dtype="f32", shape=("N",))
    g.add_node("Relu", ["x"], ["y"], name="n0")
    g.add_output("y")
    assert [d.code for d in g.verify()] == ["E_DYNAMIC_SHAPE"]

    # unsupported dtype -> E_DTYPE
    g = IR.Graph(name="dt")
    g.add_input("x", "f32", (2,))
    g.add_value("y", "bf16", (2,))
    g.add_node("Relu", ["x"], ["y"], name="n0")
    g.add_output("y")
    assert [d.code for d in g.verify()] == ["E_DTYPE"]

    # undefined input -> E_SSA
    g = IR.Graph(name="undef")
    g.add_input("x", "f32", (2,))
    g.add_value("y", "f32", (2,))
    g.add_node("Relu", ["missing"], ["y"], name="n0")
    g.add_output("y")
    assert [d.code for d in g.verify()] == ["E_SSA"]

    # undefined output -> E_GRAPH
    g = IR.Graph(name="out")
    g.add_input("x", "f32", (2,))
    g.add_output("nope")
    assert [d.code for d in g.verify()] == ["E_GRAPH"]

    # unknown op -> E_UNSUPPORTED_OP
    g = IR.Graph(name="op")
    g.add_input("x", "f32", (2,))
    g.add_value("y", "f32", (2,))
    g.add_node("FooBar", ["x"], ["y"], name="n0")
    g.add_output("y")
    assert [d.code for d in g.verify()] == ["E_UNSUPPORTED_OP"]

    # bad opset / ir_version -> E_UNSUPPORTED_OPSET / E_GRAPH
    g = IR.Graph(name="opset")
    g.opset = 99
    assert "E_UNSUPPORTED_OPSET" in [d.code for d in g.verify()]
    g = IR.Graph(name="ver")
    g.ir_version = "1"
    assert "E_GRAPH" in [d.code for d in g.verify()]

    # non JSON-serialisable attr -> E_ATTR_VALUE
    g = IR.Graph(name="attr")
    g.add_input("x", "f32", (2,))
    g.add_value("y", "f32", (2,))
    g.add_node("Relu", ["x"], ["y"], attrs={"bad": object()}, name="n0")
    g.add_output("y")
    assert [d.code for d in g.verify()] == ["E_ATTR_VALUE"]

    # JSON parse errors preserve structured diagnostics
    e1 = expect_error(lambda: IR.Graph.from_json("not json"), "E_MODEL_PARSE", contains="JSON")
    assert e1.diagnostics[0].code == "E_MODEL_PARSE"
    e2 = expect_error(lambda: IR.Graph.from_json('{"ir_version": "2.0"}'), "E_GRAPH")
    assert len(e2.diagnostics) >= 2
    print("      IR diagnostic sample:", str(e2).splitlines()[0][:110])


@case
def test_ir_topo_sort_deterministic() -> None:
    g = IR.Graph(name="unsorted")
    g.add_input("x", "f32", (2,))
    g.add_value("b", "f32", (2,))
    g.add_value("y", "f32", (2,))
    g.add_value("z", "f32", (2,))
    g.add_node("Neg", ["b"], ["y"], name="n0")
    g.add_node("Relu", ["x"], ["b"], name="n1")
    g.add_node("Abs", ["y"], ["z"], name="n2")
    g.add_output("z")
    assert g.verify() == []
    s = g.topo_sort()
    assert [n.name for n in s.nodes] == ["n1", "n0", "n2"]
    assert s.verify() == []
    assert g.topo_sort().to_json() == s.to_json()  # deterministic
    assert [n.name for n in g.nodes] == ["n0", "n1", "n2"]  # original untouched


@case
def test_op_registry_and_coverage() -> None:
    assert isinstance(IR.IR_OPS, dict) and len(IR.IR_OPS) == 87
    assert set(IR.REQUIRED_OPS) <= set(IR.IR_OPS)
    assert set(IR.REQUIRED_OPS) <= set(IM.IMPLEMENTED_OPS)
    assert set(IM.IMPLEMENTED_OPS) == set(IR.IR_OPS)
    assert len(IM.IMPLEMENTED_OPS) == 87
    assert sorted(IM.IMPLEMENTED_OPS) == IM.implemented_ops()
    for op in IR.P0_LOWERABLE_OPS:
        assert IR.op_is_lowerable(op) is True and IR.IR_OPS[op]["lowerable"] is True
    assert IR.op_is_lowerable("Softmax") is False and IR.op_is_lowerable("NotAnOp") is False
    # int8 quantization ops and the IR-internal fused op are registered but not
    # part of the P0 lowerable set (lowering owns them).
    for op in ("QLinearMatMul", "QLinearAdd", "QLinearGlobalAveragePool", "FusedPointwise"):
        assert op in IR.IR_OPS and IR.op_is_lowerable(op) is False

    # P1 host-only MVP ops (registered/imported/interpretable, not lowerable).
    for op in ("ScatterND", "ScatterElements", "TopK"):
        assert op in IR.IR_OPS and IR.op_is_lowerable(op) is False
        assert op in IM.IMPLEMENTED_OPS
        assert op not in IR.P0_LOWERABLE_OPS
    # Erf host-side MVP (elementwise, no lowering ABI).
    assert "Erf" in IR.IR_OPS and IR.op_is_lowerable("Erf") is False
    assert "Erf" in IM.IMPLEMENTED_OPS
    # CumSum host-side MVP (const scalar axis, no lowering ABI).
    assert "CumSum" in IR.IR_OPS and IR.op_is_lowerable("CumSum") is False
    assert "CumSum" in IM.IMPLEMENTED_OPS
    # ScatterND/ScatterElements/GatherElements/GatherND MVP is host-side (importer + IR interpret) only: no lowering.
    assert "ScatterND" in IR.IR_OPS and IR.op_is_lowerable("ScatterND") is False
    assert "ScatterND" in IM.IMPLEMENTED_OPS
    assert "ScatterElements" in IR.IR_OPS and IR.op_is_lowerable("ScatterElements") is False
    assert "ScatterElements" in IM.IMPLEMENTED_OPS
    assert "GatherElements" in IR.IR_OPS and IR.op_is_lowerable("GatherElements") is False
    assert "GatherElements" in IM.IMPLEMENTED_OPS
    assert "GatherND" in IR.IR_OPS and IR.op_is_lowerable("GatherND") is False
    assert "GatherND" in IM.IMPLEMENTED_OPS
    # ArgMax/ArgMin MVP are host-side (importer + IR interpret) only: no lowering.
    assert "ArgMax" in IR.IR_OPS and IR.op_is_lowerable("ArgMax") is False
    assert "ArgMin" in IR.IR_OPS and IR.op_is_lowerable("ArgMin") is False
    assert "ArgMax" in IM.IMPLEMENTED_OPS
    assert "ArgMin" in IM.IMPLEMENTED_OPS
    # Range/OneHot host-side MVP (importer + IR interpret + constant folding) only:
    # lowering is fail-closed (E_LOWERING), no device ABI.
    assert "Range" in IR.IR_OPS and IR.op_is_lowerable("Range") is False
    assert "Range" in IM.IMPLEMENTED_OPS
    assert "OneHot" in IR.IR_OPS and IR.op_is_lowerable("OneHot") is False
    assert "OneHot" in IM.IMPLEMENTED_OPS
    assert len(IR.P0_LOWERABLE_OPS) == 15
    for op in ("Conv", "QLinearConv", "Add", "Relu", "Slice", "Gather", "QuantizeLinear",
               "DequantizeLinear", "Upsample", "Resize", "Dropout"):
        assert op in IM.IMPLEMENTED_OPS, f"{op} missing from IMPLEMENTED_OPS"
    # CastLike is accepted but decomposed to Cast (not an IR op)
    gl = IM.import_onnx(model_bytes(mk_model(
        [helper.make_node("CastLike", ["x", "like"], ["y"])],
        [vi("x", "f32", [2, 2])], [vi("y", "f16", [2, 2])],
        [init("like", np.zeros((1,), dtype=np.float16))])))
    assert [n.op for n in gl.nodes] == ["Cast"] and gl.nodes[0].attrs["to"] == "f16"


# ===========================================================================
# 2. Importer: simple graph, shapes, broadcast, folding
# ===========================================================================
@case
def test_import_conv_relu_add() -> None:
    w = (np.arange(9, dtype=np.float32).reshape(1, 1, 3, 3) / 10.0)
    b = np.array([0.25], dtype=np.float32)
    other = np.ones((1, 1, 2, 2), dtype=np.float32)
    nodes = [
        helper.make_node("Conv", ["x", "w", "b"], ["c"], strides=[1, 1], pads=[0, 0, 0, 0], name="conv"),
        helper.make_node("Relu", ["c"], ["r"], name="relu"),
        helper.make_node("Add", ["r", "y"], ["z"], name="add"),
    ]
    g, raw, model = import_model(
        nodes,
        [vi("x", "f32", [1, 1, 4, 4]), vi("y", "f32", [1, 1, 2, 2])],
        [vi("z", "f32", [1, 1, 2, 2])],
        [init("w", w), init("b", b)],
    )
    assert g.verify() == []
    assert [n.op for n in g.nodes] == ["Conv", "Relu", "Add"]
    assert g.value("c").shape == (1, 1, 2, 2) and g.value("r").dtype == "f32"
    assert g.value("w").const is not None and g.value("b").const is not None
    assert g.value("c").const is None and g.value("z").const is None
    assert g.nodes[0].attrs.get("strides") == [1, 1]
    assert g.nodes[0].attrs.get("pads") == [0, 0, 0, 0]
    assert g.metadata["outputs"][0]["name"] == "z"
    assert g.metadata["outputs"][0]["shape"] == [1, 1, 2, 2]
    assert [i["name"] for i in g.metadata["inputs"]] == ["x", "y"]
    # numeric check against ORT
    x_np = np.arange(16, dtype=np.float32).reshape(1, 1, 4, 4) / 16.0
    y_np = np.full((1, 1, 2, 2), 0.5, dtype=np.float32)
    ref = ort_run(raw, {"x": x_np, "y": y_np})["z"]
    # manual conv reference (NCHW, stride 1, no pad, cross-correlation)
    c = np.zeros((1, 1, 2, 2), dtype=np.float32)
    for i in range(2):
        for j in range(2):
            c[0, 0, i, j] = float(np.sum(x_np[0, 0, i:i + 3, j:j + 3] * w[0, 0])) + b[0]
    ref2 = np.maximum(c, 0) + y_np
    assert_close(ref, ref2, rtol=1e-5, atol=1e-5, label="conv+relu+add")
    # round-trip imported graph JSON
    g2 = IR.Graph.from_json(g.to_json())
    assert g2.verify() == [] and g2.to_json() == g.to_json()


@case
def test_import_dynamic_shape_binding() -> None:
    nodes = [helper.make_node("Relu", ["x"], ["y"])]
    model = mk_model(
        nodes,
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, ["batch", 3, "H", "W"])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, None)],
    )
    raw = model_bytes(model)
    e = expect_error(lambda: IM.import_onnx(raw), "E_DYNAMIC_SHAPE")
    assert "x" in str(e)
    assert e.diagnostics and e.diagnostics[0].code == "E_DYNAMIC_SHAPE"

    g = IM.import_onnx(raw, shape={"x": [1, 3, 8, 8]})
    assert g.value("x").shape == (1, 3, 8, 8) and g.value("y").shape == (1, 3, 8, 8)
    assert g.verify() == []
    g = IM.import_onnx(raw, shape="x=2x3x4x6")
    assert g.value("y").shape == (2, 3, 4, 6)

    g = IM.import_onnx(raw, default_batch=2, default_dims={"H": 8, "W": 4})
    assert g.value("x").shape == (2, 3, 8, 4) and g.value("y").shape == (2, 3, 8, 4)
    g = IM.import_onnx(raw, default_batch=2, default_dims="H=8,W=4")
    assert g.value("x").shape == (2, 3, 8, 4)
    expect_error(lambda: IM.import_onnx(raw, default_batch=2), "E_DYNAMIC_SHAPE")
    expect_error(lambda: IM.import_onnx(raw, default_dims={"H": 8}), "E_DYNAMIC_SHAPE")
    # partial binding: explicit None falls back to the declared dim (resolved here by override/default)
    g = IM.import_onnx(raw, shape={"x": [1, None, 8, 8]}, default_dims={"W": 4})
    assert g.value("x").shape == (1, 3, 8, 8)
    # wrong rank / unknown input / negative dim
    expect_error(lambda: IM.import_onnx(raw, shape={"x": [1, 3, 8]}), ("E_SHAPE_INFER", "E_DYNAMIC_SHAPE"))
    expect_error(lambda: IM.import_onnx(raw, shape={"nope": [1, 3, 8, 8]}), ("E_SHAPE_INFER", "E_MODEL_PARSE", "E_GRAPH"))
    expect_error(lambda: IM.import_onnx(raw, shape={"x": [1, 3, 0, 8]}), ("E_SHAPE_INFER", "E_LIMIT", "E_DYNAMIC_SHAPE"))
    # parse helpers
    assert IM.parse_shape_spec("x=1x3x8x8") == {"x": (1, 3, 8, 8)}
    assert IM.parse_shape_spec("a=2x3;b=4x5") == {"a": (2, 3), "b": (4, 5)}
    assert IM.parse_default_dims("H=8,W=4") == {"H": 8, "W": 4}


@case
def test_import_broadcast_elementwise() -> None:
    for op in ("Add", "Sub", "Mul", "Div"):
        g = check_shape(op, [helper.make_node(op, ["x", "y"], ["z"])],
                        [vi("x", "f32", [2, 1]), vi("y", "f32", [1, 3])],
                        [vi("z", "f32", [2, 3])])
        assert g.value("z").dtype == "f32" and g.value("z").const is None
    check_shape("Add3d", [helper.make_node("Add", ["x", "y"], ["z"])],
                [vi("x", "f32", [2, 1, 3, 4]), vi("y", "f32", [1, 4])],
                [vi("z", "f32", [2, 1, 3, 4])])
    check_shape("AddScalar", [helper.make_node("Add", ["x", "y"], ["z"])],
                [vi("x", "f32", [2, 3])], [vi("z", "f32", [2, 3])],
                [init("y", np.array(1.5, dtype=np.float32))])
    e = expect_error(
        lambda: IM.import_onnx(model_bytes(mk_model(
            [helper.make_node("Add", ["x", "y"], ["z"])],
            [vi("x", "f32", [2, 3]), vi("y", "f32", [2, 2])],
            [vi("z", "f32", [2, 3])]))),
        "E_SHAPE_INFER", contains="broadcast")
    assert e.op == "Add" and e.node == "Add_0"


@case
def test_import_variadic_max_min() -> None:
    # Max over three runtime inputs with Numpy broadcasting.
    g = check_shape(
        "Max3", [helper.make_node("Max", ["x", "y", "z"], ["o"])],
        [vi("x", "f32", [2, 1, 4]), vi("y", "f32", [1, 3, 1]),
         vi("z", "f32", [1, 1, 4])],
        [vi("o", "f32", [2, 3, 4])])
    nd = next(n for n in g.nodes if n.op == "Max")
    assert list(nd.inputs) == ["x", "y", "z"]
    assert tuple(g.value("o").shape) == (2, 3, 4)

    # Min over three runtime inputs + one constant.
    init_val = np.array([[[0.1, -0.2, 0.3, 0.4]]], dtype=np.float32)
    g = check_shape(
        "Min4", [helper.make_node("Min", ["x", "y", "z", "c"], ["o"])],
        [vi("x", "f32", [2, 1, 4]), vi("y", "f32", [1, 3, 1]),
         vi("z", "f32", [1, 1, 4])],
        [vi("o", "f32", [2, 3, 4])], [init("c", init_val)])
    nd = next(n for n in g.nodes if n.op == "Min")
    assert list(nd.inputs) == ["x", "y", "z", "c"]

    # Dtype mismatch on a later input is rejected.
    e = expect_error(
        lambda: IM.import_onnx(model_bytes(mk_model(
            [helper.make_node("Max", ["x", "y", "z"], ["o"])],
            [vi("x", "f32", [2, 3]), vi("y", "i32", [2, 3]),
             vi("z", "f32", [2, 3])],
            [vi("o", "f32", [2, 3])]))),
        "E_DTYPE", contains="must have the same dtype")
    assert e.op == "Max"

    # Broadcast failure involving a later input.
    expect_error(
        lambda: IM.import_onnx(model_bytes(mk_model(
            [helper.make_node("Max", ["x", "y", "z"], ["o"])],
            [vi("x", "f32", [2, 3]), vi("y", "f32", [3]),
             vi("z", "f32", [2])],
            [vi("o", "f32", [2, 3])]))),
        "E_SHAPE_INFER", contains="broadcast")

    # A single-input Max/Min stays rejected (importer contract: 2+ inputs).
    expect_error(
        lambda: IM.import_onnx(model_bytes(mk_model(
            [helper.make_node("Max", ["x"], ["o"])],
            [vi("x", "f32", [2, 3])], [vi("o", "f32", [2, 3])]))),
        "E_GRAPH", contains="at least 2")

    # All-constant variadic Max folds over every input (not just the first two).
    a = np.array([[1.0, 5.0], [3.0, 2.0]], dtype=np.float32)
    b = np.array([[-2.0, 4.0]], dtype=np.float32)
    c = np.array([[7.0], [0.0]], dtype=np.float32)
    raw, _ = _const_model(
        [helper.make_node("Max", ["a", "b", "c"], ["o"])],
        [("o", "f32", [2, 2])], [init("a", a), init("b", b), init("c", c)])
    g_fold = IM.import_onnx(raw, fold_constants=True)
    assert not [n for n in g_fold.nodes if n.op == "Max"]
    want = np.maximum(np.maximum(a, b), c).astype(np.float32)
    np.testing.assert_array_equal(val_array(g_fold, "o"), want)

    # fold_constants=False keeps the 3-input Max node.
    g_keep = IM.import_onnx(raw, fold_constants=False)
    kept = next(n for n in g_keep.nodes if n.op == "Max")
    assert list(kept.inputs) == ["a", "b", "c"]
    assert g_keep.verify() == []


@case
def test_import_constant_folding_arithmetic_and_shapes() -> None:
    rng = np.random.default_rng(1234)
    a = rng.standard_normal((2, 3)).astype(np.float32)
    b = (rng.standard_normal((2, 3)) * 0.5).astype(np.float32)
    pos = (np.abs(b) + 1.5).astype(np.float32)
    lo = np.array(-0.25, dtype=np.float32)
    hi = np.array(0.25, dtype=np.float32)
    inits = [init("a", a), init("b", b), init("posb", pos), init("lo", lo), init("hi", hi)]
    ops = [
        ("Add", ["a", "b"], {}), ("Sub", ["a", "b"], {}), ("Mul", ["a", "b"], {}),
        ("Div", ["a", "posb"], {}), ("Min", ["a", "b"], {}), ("Max", ["a", "b"], {}),
        ("Neg", ["a"], {}), ("Abs", ["a"], {}), ("Relu", ["a"], {}),
        ("Clip", ["a", "lo", "hi"], {}),
        ("Sigmoid", ["a"], {}), ("Tanh", ["a"], {}), ("Exp", ["a"], {}),
        ("Log", ["posb"], {}), ("Sqrt", ["posb"], {}), ("Floor", ["a"], {}),
        ("Ceil", ["a"], {}), ("Reciprocal", ["posb"], {}), ("Sign", ["a"], {}),
        ("Round", ["a"], {}), ("Softplus", ["a"], {}),
    ]
    nodes, outs = [], []
    for i, (op, ins, attrs) in enumerate(ops):
        nm = f"t_{i}"
        nodes.append(helper.make_node(op, ins, [nm], name=f"{op}_{i}", **attrs))
        outs.append(helper.make_tensor_value_info(nm, TensorProto.FLOAT, None))
    # shape/movement/reduce constants from the same inputs
    ext = [
        helper.make_node("Transpose", ["a"], ["t_T"], perm=[1, 0]),
        helper.make_node("Reshape", ["a", "sh32"], ["t_R"]),
        helper.make_node("Flatten", ["a"], ["t_F"], axis=0),
        helper.make_node("Concat", ["a", "b"], ["t_C"], axis=1),
        helper.make_node("Slice", ["a", "st", "en", "ax", "sp"], ["t_S"]),
        helper.make_node("Gather", ["g_data", "g_idx"], ["t_G"], axis=0),
        helper.make_node("Pad", ["a", "pads", "zero"], ["t_P"]),
        helper.make_node("Squeeze", ["sw", "sq_ax"], ["t_Sq"]),
        helper.make_node("Unsqueeze", ["a", "us_ax"], ["t_Us"]),
        helper.make_node("Split", ["a", "split"], ["t_Sp0", "t_Sp1"], axis=1),
        helper.make_node("Tile", ["a", "reps"], ["t_Tile"]),
        helper.make_node("Expand", ["a1", "sh23"], ["t_Exp"]),
        helper.make_node("Where", ["cond", "a", "b"], ["t_W"]),
        helper.make_node("ReduceMean", ["a"], ["t_RM"], axes=[1], keepdims=1),
        helper.make_node("ReduceSum", ["a", "ax1"], ["t_RS"], keepdims=0),
        helper.make_node("ReduceMax", ["a"], ["t_RMax"], axes=[1], keepdims=0),
        helper.make_node("ReduceMin", ["a"], ["t_RMin"], axes=[1], keepdims=0),
        helper.make_node("ReduceProd", ["a"], ["t_RP"], axes=[1], keepdims=0),
        helper.make_node("Softmax", ["a"], ["t_Soft"], axis=1),
        helper.make_node("Shape", ["a"], ["t_Shape"]),
        helper.make_node("ConstantOfShape", ["sh32"], ["t_COS"],
                         value=numpy_helper.from_array(np.array([2.5], dtype=np.float32))),
    ]
    nodes += ext
    inits += [
        init("sh32", np.array([3, 2], dtype=np.int64)),
        init("st", np.array([0, 1], dtype=np.int64)),
        init("en", np.array([2, 3], dtype=np.int64)),
        init("ax", np.array([0, 1], dtype=np.int64)),
        init("sp", np.array([1, 1], dtype=np.int64)),
        init("g_data", np.arange(12, dtype=np.float32).reshape(3, 4)),
        init("g_idx", np.array([2, 0], dtype=np.int64)),
        init("pads", np.array([1, 0, 0, 2], dtype=np.int64)),
        init("zero", np.array(0.0, dtype=np.float32)),
        init("sw", np.ones((1, 3, 1, 4), dtype=np.float32)),
        init("sq_ax", np.array([0, 2], dtype=np.int64)),
        init("us_ax", np.array([0, 2], dtype=np.int64)),
        init("split", np.array([1, 2], dtype=np.int64)),
        init("reps", np.array([2, 1], dtype=np.int64)),
        init("a1", np.array([[1.0, 2.0, 3.0]], dtype=np.float32)),
        init("sh23", np.array([2, 3], dtype=np.int64)),
        init("cond", np.array([[True, False, True], [False, True, False]], dtype=bool)),
        init("ax1", np.array([1], dtype=np.int64)),
    ]
    out_names = [f"t_{i}" for i in range(len(ops))] + [
        "t_T", "t_R", "t_F", "t_C", "t_S", "t_G", "t_P", "t_Sq", "t_Us",
        "t_Sp0", "t_Sp1", "t_Tile", "t_Exp", "t_W", "t_RM", "t_RS", "t_RMax",
        "t_RMin", "t_RP", "t_Soft", "t_Shape", "t_COS",
    ]
    out_types = {n: TensorProto.FLOAT for n in out_names}
    out_types["t_Sp0"] = TensorProto.FLOAT
    out_types["t_Shape"] = TensorProto.INT64
    outputs = [helper.make_tensor_value_info(n, out_types[n], None) for n in out_names]
    model = mk_model(nodes, [], outputs, inits)
    raw = model_bytes(model)
    g = IM.import_onnx(raw)
    assert g.verify() == []
    assert g.nodes == [], f"expected every node folded, left {[n.op for n in g.nodes]}"
    names = [o.name for o in model.graph.output]
    assert g.outputs == names
    ref = ort_run(raw)
    for n in names:
        assert g.value(n).const is not None, f"{n} not folded"
        assert_close(val_array(g, n), ref[n], rtol=1e-5, atol=2e-5, label=n)
    assert fold_stats(g)["folded_nodes"] == len(nodes)
    assert fold_stats(g)["skipped_size"] == 0
    np.testing.assert_array_equal(val_array(g, "t_Shape"), np.array([2, 3], dtype=np.int64))
    np.testing.assert_allclose(val_array(g, "t_COS"), np.full((3, 2), 2.5, dtype=np.float32))


@case
def test_import_fold_decisions_and_budget() -> None:
    a = np.arange(6, dtype=np.float32).reshape(2, 3)
    b = np.ones((2, 3), dtype=np.float32)
    # runtime x + folded constant branch
    nodes = [
        helper.make_node("Add", ["a", "b"], ["c"], name="fold_me"),
        helper.make_node("Add", ["x", "c"], ["y"], name="runtime"),
    ]
    model = mk_model(nodes, [vi("x", "f32", [2, 3])], [vi("y", "f32", [2, 3])],
                     [init("a", a), init("b", b)])
    raw = model_bytes(model)
    g = IM.import_onnx(raw)
    assert [n.op for n in g.nodes] == ["Add"] and g.nodes[0].inputs == ["x", "c"]
    assert g.value("c").const is not None and g.value("y").const is None
    np.testing.assert_allclose(val_array(g, "c"), a + b)
    assert fold_stats(g)["folded_nodes"] == 1
    x_np = np.full((2, 3), 3.0, dtype=np.float32)
    assert_close(ort_run(raw, {"x": x_np})["y"], x_np + a + b, label="runtime+folded")

    # fold_constants=False keeps arithmetic nodes, structural Shape/Reshape still fold
    nodes2 = [
        helper.make_node("Add", ["a", "b"], ["c"], name="add"),
        helper.make_node("Relu", ["c"], ["r"], name="relu"),
        helper.make_node("Reshape", ["r", "sh"], ["y"], name="reshape"),
        helper.make_node("Shape", ["x"], ["s"], name="shape"),
    ]
    model2 = mk_model(nodes2, [vi("x", "f32", [2, 3])], [vi("y", "f32", [6]), vi("s", "i64", [2])],
                      [init("a", a), init("b", b), init("sh", np.array([6], dtype=np.int64))])
    g2 = IM.import_onnx(model_bytes(model2), fold_constants=False)
    assert [n.op for n in g2.nodes] == ["Add", "Relu", "Reshape"]
    assert g2.value("c").const is None and g2.value("r").const is None
    assert g2.value("s").const is not None
    np.testing.assert_array_equal(val_array(g2, "s"), [2, 3])
    st = fold_stats(g2)
    assert st["folded_nodes"] == 1 and st["folded_ops"] == {"Shape": 1}
    assert st["skipped_disabled"] >= 1

    # small folding budget: Add kept unfolded, structural ConstantOfShape over budget -> E_LIMIT
    g3 = IM.import_onnx(model_bytes(model), fold_max_elems=4)
    assert [n.op for n in g3.nodes] == ["Add", "Add"]  # both Add nodes unfolded (const branch 6 > 4)
    assert fold_stats(g3)["skipped_size"] >= 1
    assert any("fold_max_elems" in note for note in g3.metadata.get("notes", []))

    model4 = mk_model([helper.make_node("ConstantOfShape", ["sh"], ["y"])], [],
                      [vi("y", "f32", [8])], [init("sh", np.array([8], dtype=np.int64))])
    expect_error(lambda: IM.import_onnx(model_bytes(model4), fold_max_elems=4), "E_LIMIT",
                 contains="fold_max_elems")

    # initializers larger than the folding budget still import as constants (never folded nodes)
    big = np.zeros((10, 10), dtype=np.float32)
    model5 = mk_model([helper.make_node("Relu", ["x"], ["y"])],
                      [vi("x", "f32", [10, 10])], [vi("y", "f32", [10, 10])], [init("w", big)])
    g5 = IM.import_onnx(model_bytes(model5), fold_max_elems=4)
    assert g5.value("w").const is not None and g5.value("w").shape == (10, 10)
    assert [n.op for n in g5.nodes] == ["Relu"]


@case
def test_import_constant_nodes_and_duplicate_initializer() -> None:
    arr = np.arange(6, dtype=np.float32).reshape(2, 3)
    nodes = [
        helper.make_node("Constant", [], ["c"], value=numpy_helper.from_array(arr, "c")),
        helper.make_node("Constant", [], ["cf"], value_float=1.25),
        helper.make_node("Constant", [], ["ci"], value_int=7),
        helper.make_node("Constant", [], ["cfs"], value_floats=[1.0, 2.0]),
        helper.make_node("Constant", [], ["cis"], value_ints=[3, 4]),
        helper.make_node("Add", ["c", "c"], ["y"]),
    ]
    model = mk_model(nodes, [], [vi("y", "f32", [2, 3]), vi("cf", "f32", []),
                                 vi("ci", "i64", []), vi("cfs", "f32", [2]),
                                 vi("cis", "i64", [2])])
    g = IM.import_onnx(model_bytes(model))
    assert g.nodes == []  # Constant materialised + Add folded
    np.testing.assert_array_equal(val_array(g, "c"), arr)
    np.testing.assert_allclose(val_array(g, "y"), arr * 2)
    assert float(val_array(g, "cf")) == 1.25 and float(val_array(g, "cf").reshape(-1)[0]) == 1.25
    assert int(val_array(g, "ci").reshape(-1)[0]) == 7
    np.testing.assert_allclose(val_array(g, "cfs").reshape(-1), [1.0, 2.0])
    np.testing.assert_array_equal(val_array(g, "cis").reshape(-1), [3, 4])
    # ORT cross-check for the Constant variants
    ref = ort_run(model_bytes(model))
    for n in ("y", "cf", "ci", "cfs", "cis"):
        assert_close(val_array(g, n), ref[n], label=n)

    # initializer that is ALSO listed as a graph input is treated as a constant
    w = np.ones((2, 2), dtype=np.float32) * 2.0
    model2 = mk_model([helper.make_node("Add", ["x", "w"], ["y"])],
                      [vi("x", "f32", [2, 2]), vi("w", "f32", [2, 2])],
                      [vi("y", "f32", [2, 2])], [init("w", w)])
    g2, raw2, _ = import_model(
        [helper.make_node("Add", ["x", "w"], ["y"])],
        [vi("x", "f32", [2, 2]), vi("w", "f32", [2, 2])],
        [vi("y", "f32", [2, 2])], [init("w", w)])
    assert g2.value("w").const is not None and g2.value("x").const is None
    # the ONNX input list still contains w; IR inputs should only expose runtime inputs
    assert "w" not in g2.inputs and "x" in g2.inputs
    x_np = np.full((2, 2), 3.0, dtype=np.float32)
    assert_close(ort_run(raw2, {"x": x_np})["y"], x_np + w, label="init+input")


# ===========================================================================
# 3. Quantization ops (QuantizeLinear / DequantizeLinear)
# ===========================================================================
@case
def test_quantize_dequantize_fold() -> None:
    # QuantizeLinear: scalar scale/zp, u8
    xv = np.array([[-3.2, -1.0, -0.6, -0.125], [0.0, 0.125, 0.5, 2.4]], dtype=np.float32)
    scale = 0.25
    zp = 128
    exp = np.clip(np.rint(xv / np.float32(scale)) + np.float32(zp), 0, 255).astype(np.uint8).reshape(xv.shape)
    model = mk_model(
        [helper.make_node("QuantizeLinear", ["x", "s", "zp"], ["y"])],
        [], [vi("y", "u8", xv.shape)],
        [init("x", xv), init("s", np.array(scale, dtype=np.float32)), init("zp", np.array(zp, dtype=np.uint8))])
    raw = model_bytes(model)
    g = IM.import_onnx(raw)
    assert g.nodes == [] and g.value("y").dtype == "u8"
    np.testing.assert_array_equal(val_array(g, "y"), exp)
    np.testing.assert_array_equal(ort_run(raw)["y"], exp)

    # default zero point (u8, 0) and i8 zero point
    g0 = IM.import_onnx(model_bytes(mk_model(
        [helper.make_node("QuantizeLinear", ["x", "s"], ["y"])], [],
        [vi("y", "u8", xv.shape)], [init("x", xv), init("s", np.array(1.0, dtype=np.float32))])))
    assert g0.value("y").dtype == "u8"
    np.testing.assert_array_equal(val_array(g0, "y"),
                                  np.clip(np.rint(xv / np.float32(1.0)), 0, 255).astype(np.uint8))
    xb = np.array([-200.0, -1.2, 0.4, 126.7], dtype=np.float32)
    gi = IM.import_onnx(model_bytes(mk_model(
        [helper.make_node("QuantizeLinear", ["x", "s", "zp"], ["y"])], [],
        [vi("y", "i8", xb.shape)],
        [init("x", xb), init("s", np.array(1.0, dtype=np.float32)), init("zp", np.array(0, dtype=np.int8))])))
    assert gi.value("y").dtype == "i8"
    np.testing.assert_array_equal(val_array(gi, "y"),
                                  np.clip(np.rint(xb), -128, 127).astype(np.int8))

    # per-axis scale/zp (axis=1), runtime x keeps node with dtype/shape
    x2 = np.arange(6, dtype=np.float32).reshape(2, 3) * 0.37 - 0.4
    sc = np.array([0.5, 0.25, 0.125], dtype=np.float32)
    zpa = np.array([128, 120, 130], dtype=np.uint8)
    sv = sc.reshape(1, 3)
    zv = zpa.astype(np.float32).reshape(1, 3)
    expp = np.clip(np.rint(x2 / sv) + zv, 0, 255).astype(np.uint8)
    gp = IM.import_onnx(model_bytes(mk_model(
        [helper.make_node("QuantizeLinear", ["x", "s", "zp"], ["y"], axis=1)], [],
        [vi("y", "u8", x2.shape)],
        [init("x", x2), init("s", sc), init("zp", zpa)])))
    np.testing.assert_array_equal(val_array(gp, "y"), expp)
    gr = IM.import_onnx(model_bytes(mk_model(
        [helper.make_node("QuantizeLinear", ["x", "s", "zp"], ["y"], axis=1)],
        [vi("x", "f32", x2.shape)], [vi("y", "u8", x2.shape)],
        [init("s", sc), init("zp", zpa)])))
    assert [n.op for n in gr.nodes] == ["QuantizeLinear"]
    assert gr.value("y").dtype == "u8" and gr.value("y").shape == (2, 3)

    # DequantizeLinear scalar / implicit zero point / per-axis / f16 output
    q = np.array([[0, 1, 128], [255, 64, 200]], dtype=np.uint8)
    expd = ((q.astype(np.float32) - np.float32(128)) * np.float32(0.5))
    gd = IM.import_onnx(model_bytes(mk_model(
        [helper.make_node("DequantizeLinear", ["x", "s", "zp"], ["y"])], [],
        [vi("y", "f32", q.shape)],
        [init("x", q), init("s", np.array(0.5, dtype=np.float32)), init("zp", np.array(128, dtype=np.uint8))])))
    assert gd.nodes == [] and gd.value("y").dtype == "f32"
    assert_close(val_array(gd, "y"), expd, rtol=0, atol=0, label="dequant")
    expd0 = q.astype(np.float32) * np.float32(0.25)
    gd0 = IM.import_onnx(model_bytes(mk_model(
        [helper.make_node("DequantizeLinear", ["x", "s"], ["y"])], [],
        [vi("y", "f32", q.shape)], [init("x", q), init("s", np.array(0.25, dtype=np.float32))])))
    assert_close(val_array(gd0, "y"), expd0, rtol=0, atol=0, label="dequant-nozp")
    expdp = (q.astype(np.float32) - zpa.astype(np.float32).reshape(1, 3)) * sc.reshape(1, 3)
    gdp = IM.import_onnx(model_bytes(mk_model(
        [helper.make_node("DequantizeLinear", ["x", "s", "zp"], ["y"], axis=1)], [],
        [vi("y", "f32", q.shape)],
        [init("x", q), init("s", sc), init("zp", zpa)])))
    assert_close(val_array(gdp, "y"), expdp, rtol=0, atol=0, label="dequant-axis")
    # cross-check with ORT (per-axis)
    raw_ax = model_bytes(mk_model(
        [helper.make_node("DequantizeLinear", ["x", "s", "zp"], ["y"], axis=1)], [],
        [vi("y", "f32", q.shape)],
        [init("x", q), init("s", sc), init("zp", zpa)]))
    assert_close(ort_run(raw_ax)["y"], expdp, rtol=0, atol=0, label="dequant-axis-ort")
    # i8 input with i8 zero point
    qi = np.array([-128, -1, 0, 1, 127], dtype=np.int8)
    gdi = IM.import_onnx(model_bytes(mk_model(
        [helper.make_node("DequantizeLinear", ["x", "s", "zp"], ["y"])], [],
        [vi("y", "f32", qi.shape)],
        [init("x", qi), init("s", np.array(0.5, dtype=np.float32)), init("zp", np.array(2, dtype=np.int8))])))
    assert_close(val_array(gdi, "y"), (qi.astype(np.float32) - 2) * 0.5, rtol=0, atol=0)
    # f16 scale -> f16 output
    gf = IM.import_onnx(model_bytes(mk_model(
        [helper.make_node("DequantizeLinear", ["x", "s", "zp"], ["y"])], [],
        [vi("y", "f16", q.shape)],
        [init("x", q), init("s", np.array(0.5, dtype=np.float16)), init("zp", np.array(128, dtype=np.uint8))])))
    assert gf.value("y").dtype == "f16"
    assert_close(val_array(gf, "y"), expd.astype(np.float16), rtol=0, atol=0, label="dequant-f16")
    # runtime input keeps node and has expected output dtype
    gdr = IM.import_onnx(model_bytes(mk_model(
        [helper.make_node("DequantizeLinear", ["x", "s", "zp"], ["y"])],
        [vi("x", "u8", q.shape)], [vi("y", "f32", q.shape)],
        [init("s", np.array(0.5, dtype=np.float32)), init("zp", np.array(128, dtype=np.uint8))])))
    assert [n.op for n in gdr.nodes] == ["DequantizeLinear"] and gdr.value("y").dtype == "f32"


@case
def test_quantize_dequantize_diagnostics() -> None:
    s32 = init("s", np.array(0.25, dtype=np.float32))
    s64 = init("s", np.array(0.25, dtype=np.float64))
    zpu8 = init("zp", np.array(128, dtype=np.uint8))
    zpi32 = init("zp", np.array(0, dtype=np.int32))
    zpi8 = init("zp", np.array(0, dtype=np.int8))
    x32 = vi("x", "f32", [2, 3])
    xu8 = vi("x", "u8", [2, 3])

    def qmodel(nodes_inputs, outputs, inits, attrs=None, op="QuantizeLinear"):
        return model_bytes(mk_model(
            [helper.make_node(op, nodes_inputs, ["y"], **(attrs or {}))],
            [x32], outputs, inits))

    # QuantizeLinear errors
    expect_error(lambda: IM.import_onnx(model_bytes(mk_model(
        [helper.make_node("QuantizeLinear", ["x", "s", "zp"], ["y"])], [xu8], [vi("y", "u8", [2, 3])],
        [s32, zpu8]))), "E_DTYPE", contains="QuantizeLinear")
    expect_error(lambda: IM.import_onnx(model_bytes(mk_model(
        [helper.make_node("QuantizeLinear", ["x", "s", "zp"], ["y"])], [x32], [vi("y", "u8", [2, 3])],
        [s64, zpu8]))), "E_DTYPE", contains="scale")
    expect_error(lambda: IM.import_onnx(model_bytes(mk_model(
        [helper.make_node("QuantizeLinear", ["x", "s", "zp"], ["y"])], [x32], [vi("y", "u8", [2, 3])],
        [s32, zpi32]))), "E_DTYPE", contains="zero point")
    gqz = IM.import_onnx(model_bytes(mk_model(
        [helper.make_node("QuantizeLinear", ["x", "s"], ["y"])], [x32], [vi("y", "u8", [2, 3])],
        [s32])))
    assert [n.op for n in gqz.nodes] == ["QuantizeLinear"] and gqz.value("y").dtype == "u8"
    # per-axis scale length mismatch
    expect_error(lambda: IM.import_onnx(model_bytes(mk_model(
        [helper.make_node("QuantizeLinear", ["x", "s", "zp"], ["y"], axis=1)], [x32],
        [vi("y", "u8", [2, 3])],
        [init("s", np.array([0.5, 0.25], dtype=np.float32)),
         init("zp", np.array([128, 128], dtype=np.uint8))]))),
        "E_SHAPE_INFER", contains="per-axis")
    expect_error(lambda: IM.import_onnx(model_bytes(mk_model(
        [helper.make_node("QuantizeLinear", ["x", "s", "zp"], ["y"], axis=1)], [x32],
        [vi("y", "u8", [2, 3])],
        [init("s", np.array([0.5, 0.25, 0.125], dtype=np.float32)), zpu8]))),
        "E_SHAPE_INFER", contains="zero_point")
    expect_error(lambda: IM.import_onnx(model_bytes(mk_model(
        [helper.make_node("QuantizeLinear", ["x", "s", "zp"], ["y"], axis=5)], [x32],
        [vi("y", "u8", [2, 3])],
        [init("s", np.array([0.5, 0.25, 0.125], dtype=np.float32)),
         init("zp", np.array([128, 128, 128], dtype=np.uint8))]))),
        "E_SHAPE_INFER", contains="out of range")
    expect_error(lambda: IM.import_onnx(model_bytes(mk_model(
        [helper.make_node("QuantizeLinear", ["x", "s", "zp"], ["y"])], [x32],
        [vi("y", "u8", [2, 3])],
        [init("s", np.ones((2, 2), dtype=np.float32)), zpu8]))),
        "E_SHAPE_INFER", contains="scalar or 1-D")
    expect_error(lambda: IM.import_onnx(model_bytes(mk_model(
        [helper.make_node("QuantizeLinear", ["x", "s", "zp"], ["y"], axis_bogus=1)], [x32],
        [vi("y", "u8", [2, 3])], [s32, zpu8]))),
        "E_ATTR_VALUE", contains="axis_bogus")

    # DequantizeLinear errors
    expect_error(lambda: IM.import_onnx(model_bytes(mk_model(
        [helper.make_node("DequantizeLinear", ["x", "s"], ["y"])], [x32], [vi("y", "f32", [2, 3])],
        [s32]))), "E_DTYPE", contains="DequantizeLinear")
    expect_error(lambda: IM.import_onnx(model_bytes(mk_model(
        [helper.make_node("DequantizeLinear", ["x", "s"], ["y"])], [xu8], [vi("y", "f32", [2, 3])],
        [s64]))), "E_DTYPE", contains="scale")
    expect_error(lambda: IM.import_onnx(model_bytes(mk_model(
        [helper.make_node("DequantizeLinear", ["x", "s", "zp"], ["y"])], [xu8],
        [vi("y", "f32", [2, 3])], [s32, zpi8]))),
        "E_DTYPE", contains="zero point")
    expect_error(lambda: IM.import_onnx(model_bytes(mk_model(
        [helper.make_node("DequantizeLinear", ["x", "s", "zp"], ["y"], axis=1)], [xu8],
        [vi("y", "f32", [2, 3])],
        [init("s", np.array([0.5, 0.25], dtype=np.float32)),
         init("zp", np.array([128, 128], dtype=np.uint8))]))),
        "E_SHAPE_INFER", contains="per-axis")

    # non-finite / non-positive scale -> folding skipped safely, graph stays valid
    xfull = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=np.float32)
    gskip = IM.import_onnx(model_bytes(mk_model(
        [helper.make_node("QuantizeLinear", ["x", "s", "zp"], ["y"])], [],
        [vi("y", "u8", [2, 3])],
        [init("x", xfull), init("s", np.array(0.0, dtype=np.float32)), zpu8])))
    assert [n.op for n in gskip.nodes] == ["QuantizeLinear"]
    assert gskip.value("y").const is None and gskip.verify() == []
    assert fold_stats(gskip)["skipped_unsafe"] == 1
    # non-finite input -> folding skipped
    gnan = IM.import_onnx(model_bytes(mk_model(
        [helper.make_node("QuantizeLinear", ["x", "s", "zp"], ["y"])], [],
        [vi("y", "u8", [2, 3])],
        [init("x", np.array([[np.nan, 1.0, 2.0], [0.0, 1.0, 2.0]], dtype=np.float32)),
         s32, zpu8])))
    assert [n.op for n in gnan.nodes] == ["QuantizeLinear"]


# ===========================================================================
# 4. Upsample / Resize
# ===========================================================================
@case
def test_upsample_rules() -> None:
    x = [vi("x", "f32", [1, 2, 3, 3])]
    sc = init("sc", np.array([1.0, 1.0, 2.0, 2.0], dtype=np.float32))
    g = check_shape("Upsample-int", [helper.make_node("Upsample", ["x", "sc"], ["y"], mode="nearest")],
                    x, [vi("y", "f32", [1, 2, 6, 6])], [sc])
    assert [n.op for n in g.nodes] == ["Upsample"]
    assert g.nodes[0].attrs.get("mode") == "nearest"
    assert g.nodes[0].attrs.get("scales") == [1.0, 1.0, 2.0, 2.0]
    assert g.value("y").const is None  # numerics left to lowering (like Resize)

    # fractional scales: floor(in * scale)
    g2 = check_shape("Upsample-frac", [helper.make_node("Upsample", ["x", "sc"], ["y"], mode="nearest")],
                     x, [vi("y", "f32", [1, 2, 4, 7])],
                     [init("sc", np.array([1.0, 1.0, 1.5, 2.5], dtype=np.float32))])
    assert g2.value("y").const is None
    # linear mode: shape-level support, numerics deferred
    g3 = check_shape("Upsample-linear", [helper.make_node("Upsample", ["x", "sc"], ["y"], mode="linear")],
                     x, [vi("y", "f32", [1, 2, 6, 6])], [sc])
    assert g3.nodes[0].attrs["mode"] == "linear"
    # legacy attribute form (Upsample-7 style) also accepted inside opset 13-17
    g4 = check_shape("Upsample-attr", [helper.make_node("Upsample", ["x"], ["y"], mode="nearest",
                                                       scales=[1.0, 1.0, 2.0, 2.0])],
                     x, [vi("y", "f32", [1, 2, 6, 6])])
    assert g4.nodes[0].inputs == ["x"] and g4.nodes[0].attrs["scales"] == [1.0, 1.0, 2.0, 2.0]

    def bad(nodes, inputs, outputs, inits=()):
        return lambda: IM.import_onnx(model_bytes(mk_model(nodes, inputs, outputs, list(inits))))

    expect_error(bad([helper.make_node("Upsample", ["x", "sc"], ["y"])],
                     [vi("x", "f32", [1, 2, 3, 3]), vi("sc", "f32", [4])],
                     [vi("y", "f32", [1, 2, 6, 6])]), "E_DYNAMIC_SHAPE")
    expect_error(bad([helper.make_node("Upsample", ["x", "sc"], ["y"])], x,
                     [vi("y", "f32", [1, 2, 6, 6])],
                     [init("sc", np.array([2.0, 2.0], dtype=np.float32))]),
                 "E_SHAPE_INFER", contains="length")
    expect_error(bad([helper.make_node("Upsample", ["x", "sc"], ["y"])], x,
                     [vi("y", "f32", [1, 2, 6, 6])],
                     [init("sc", np.array([1.0, 1.0, -2.0, 2.0], dtype=np.float32))]),
                 "E_ATTR_VALUE", contains="finite and > 0")
    expect_error(bad([helper.make_node("Upsample", ["x", "sc"], ["y"], scales=[1.0, 1.0, 2.0, 2.0])], x,
                     [vi("y", "f32", [1, 2, 6, 6])], [sc]),
                 "E_ATTR_VALUE", contains="both")
    expect_error(bad([helper.make_node("Upsample", ["x"], ["y"])], x,
                     [vi("y", "f32", [1, 2, 6, 6])]), "E_ATTR_VALUE", contains="requires scales")
    expect_error(bad([helper.make_node("Upsample", ["x", "sc"], ["y"], mode="cubic")], x,
                     [vi("y", "f32", [1, 2, 6, 6])], [sc]), "E_ATTR_VALUE", contains="mode")
    expect_error(bad([helper.make_node("Upsample", ["x", "sc"], ["y"])], x,
                     [vi("y", "f32", [1, 1, 1, 1])],
                     [init("sc", np.array([1.0, 1.0, 0.25, 0.25], dtype=np.float32))]),
                 "E_SHAPE_INFER", contains="< 1")
    # Upsample input from a runtime (non-const) scales path must fail clearly
    expect_error(bad([helper.make_node("Upsample", ["x", "sc"], ["y"])],
                     x + [vi("sc", "f32", [4])], [vi("y", "f32", [1, 2, 6, 6])]),
                 "E_DYNAMIC_SHAPE", contains="constant")


@case
def test_resize_rules() -> None:
    x = [vi("x", "f32", [1, 2, 3, 3])]
    sc = init("sc", np.array([1.0, 1.0, 2.0, 2.0], dtype=np.float32))
    g = check_shape("Resize-scales",
                    [helper.make_node("Resize", ["x", "", "sc"], ["y"], mode="nearest",
                                      coordinate_transformation_mode="asymmetric")],
                    x, [vi("y", "f32", [1, 2, 6, 6])], [sc])
    assert [n.op for n in g.nodes] == ["Resize"] and g.value("y").const is None
    assert g.nodes[0].attrs["mode"] == "nearest"
    assert g.nodes[0].attrs["coordinate_transformation_mode"] == "asymmetric"
    assert g.nodes[0].inputs == ["x", "sc"]  # empty optional roi dropped
    # sizes form (4th input); empty roi + empty scales placeholders
    g2 = check_shape("Resize-sizes",
                     [helper.make_node("Resize", ["x", "", "", "sz"], ["y"], mode="linear")],
                     x, [vi("y", "f32", [1, 3, 5, 5])],
                     [init("sz", np.array([1, 3, 5, 5], dtype=np.int64))])
    assert g2.nodes[0].attrs["sizes"] == [1, 3, 5, 5]
    # constant input is still not folded (interpolation numerics handled by lowering)
    gc = IM.import_onnx(model_bytes(mk_model(
        [helper.make_node("Resize", ["x", "", "sc"], ["y"], mode="nearest")], [],
        [vi("y", "f32", [1, 2, 6, 6])],
        [init("x", np.ones((1, 2, 3, 3), dtype=np.float32)), sc])))
    assert [n.op for n in gc.nodes] == ["Resize"] and gc.value("y").const is None

    def bad(nodes, inputs, outputs, inits=(), **kw):
        return lambda: IM.import_onnx(model_bytes(mk_model(nodes, inputs, outputs, list(inits), **kw)))

    expect_error(bad([helper.make_node("Resize", ["x", "", "sc"], ["y"])],
                     x + [vi("sc", "f32", [4])], [vi("y", "f32", [1, 2, 6, 6])]),
                 "E_DYNAMIC_SHAPE", contains="constant")
    expect_error(bad([helper.make_node("Resize", ["x", "", "sc", "sz"], ["y"])], x,
                     [vi("y", "f32", [1, 2, 6, 6])],
                     [sc, init("sz", np.array([1, 2, 6, 6], dtype=np.int64))]),
                 "E_ATTR_VALUE", contains="both scales and sizes")
    expect_error(bad([helper.make_node("Resize", ["x"], ["y"])], x, [vi("y", "f32", [1, 2, 6, 6])]),
                 "E_ATTR_VALUE", contains="either scales or sizes")
    expect_error(bad([helper.make_node("Resize", ["x", "", "sc"], ["y"])], x,
                     [vi("y", "f32", [1, 2, 6, 6])],
                     [init("sc", np.array([1.0, 1.0, 0.0, 2.0], dtype=np.float32))]),
                 "E_ATTR_VALUE", contains="finite and > 0")
    expect_error(bad([helper.make_node("Resize", ["x", "", "sc"], ["y"])], x,
                     [vi("y", "f32", [1, 2, 6, 6])],
                     [init("sc", np.array([1.0, 2.0], dtype=np.float32))]),
                 "E_SHAPE_INFER", contains="length")
    expect_error(bad([helper.make_node("Resize", ["x", "", "sc"], ["y"], mode="bilinear")], x,
                     [vi("y", "f32", [1, 2, 6, 6])], [sc]),
                 "E_ATTR_VALUE", contains="mode")
    expect_error(bad([helper.make_node("Resize", ["x", "", "sc"], ["y"],
                                      coordinate_transformation_mode="bogus")], x,
                     [vi("y", "f32", [1, 2, 6, 6])], [sc]),
                 "E_ATTR_VALUE", contains="coordinate_transformation_mode")
    expect_error(bad([helper.make_node("Resize", ["x", "", "sc"], ["y"], axes=[2, 3])], x,
                     [vi("y", "f32", [1, 2, 6, 6])], [sc]),
                 "E_UNSUPPORTED_OPSET", contains="axes")
    expect_error(bad([helper.make_node("Resize", ["x", "", "", "sz"], ["y"])], x,
                     [vi("y", "f32", [1, 2, 6, 6])],
                     [init("sz", np.array([1, 2, 0, 6], dtype=np.int64))]),
                 "E_ATTR_VALUE", contains=">= 1")
    # roi must be empty or [2*rank] float
    expect_error(bad([helper.make_node("Resize", ["x", "roi", "", "sz"], ["y"])], x,
                     [vi("y", "f32", [1, 2, 6, 6])],
                     [init("roi", np.array([0.0, 0.0, 1.0, 1.0], dtype=np.float32)),
                      init("sz", np.array([1, 2, 6, 6], dtype=np.int64))]),
                 ("E_SHAPE_INFER", "E_ATTR_VALUE"))


# ===========================================================================
# 5. Required operator shape/type inference table (opset 13-17)
# ===========================================================================
@case
def test_shape_table_conv_and_linear() -> None:
    rng = np.random.default_rng(7)
    # Conv: pads [pad_top, pad_left, pad_bottom, pad_right], attributes round-trip as lists
    check_shape("Conv-basic",
                [helper.make_node("Conv", ["x", "w", "b"], ["y"], strides=[2, 2],
                                  pads=[1, 0, 1, 0], dilations=[1, 1], group=1, kernel_shape=[3, 3])],
                [vi("x", "f32", [1, 2, 8, 8])], [vi("y", "f32", [1, 4, 4, 3])],
                [init("w", rng.standard_normal((4, 2, 3, 3)).astype(np.float32)),
                 init("b", rng.standard_normal((4,)).astype(np.float32))])
    check_shape("Conv-nobias",
                [helper.make_node("Conv", ["x", "w"], ["y"], pads=[2, 2, 2, 2])],
                [vi("x", "f32", [1, 1, 4, 4])], [vi("y", "f32", [1, 3, 6, 6])],
                [init("w", rng.standard_normal((3, 1, 3, 3)).astype(np.float32))])
    check_shape("Conv-asympad-stride",
                [helper.make_node("Conv", ["x", "w"], ["y"], strides=[1, 1], pads=[0, 1, 2, 0])],
                [vi("x", "f32", [1, 1, 5, 5])], [vi("y", "f32", [1, 1, 5, 4])],
                [init("w", rng.standard_normal((1, 1, 3, 3)).astype(np.float32))])
    check_shape("Conv-f16",
                [helper.make_node("Conv", ["x", "w"], ["y"], pads=[1, 1, 1, 1])],
                [vi("x", "f16", [1, 1, 3, 3])], [vi("y", "f16", [1, 1, 3, 3])],
                [init("w", rng.standard_normal((1, 1, 3, 3)).astype(np.float16))])
    check_shape("Conv-dilation",
                [helper.make_node("Conv", ["x", "w"], ["y"], dilations=[2, 2])],
                [vi("x", "f32", [1, 1, 5, 5])], [vi("y", "f32", [1, 1, 1, 1])],
                [init("w", rng.standard_normal((1, 1, 3, 3)).astype(np.float32))])
    # QLinearConv: (x, x_scale, x_zp, w, w_scale, w_zp, y_scale, y_zp[, B])
    check_shape("QLinearConv",
                [helper.make_node("QLinearConv", ["x", "xs", "xz", "w", "ws", "wz", "ys", "yz"],
                                  ["y"], pads=[0, 0, 0, 0])],
                [vi("x", "u8", [1, 1, 4, 4])], [vi("y", "u8", [1, 2, 2, 2])],
                [init("xs", np.array(0.05, dtype=np.float32)), init("xz", np.array(128, dtype=np.uint8)),
                 init("w", np.arange(1, 19, dtype=np.int8).reshape(2, 1, 3, 3)),
                 init("ws", np.array(0.1, dtype=np.float32)), init("wz", np.array(0, dtype=np.int8)),
                 init("ys", np.array(0.2, dtype=np.float32)), init("yz", np.array(100, dtype=np.uint8))])
    # Conv shape error: channels / group mismatch
    expect_error(lambda: IM.import_onnx(model_bytes(mk_model(
        [helper.make_node("Conv", ["x", "w"], ["y"])],
        [vi("x", "f32", [1, 2, 4, 4])], [vi("y", "f32", [1, 1, 2, 2])],
        [init("w", rng.standard_normal((1, 3, 3, 3)).astype(np.float32))]))),
        "E_SHAPE_INFER")
    # Conv dtype rule: input and weight must agree
    expect_error(lambda: IM.import_onnx(model_bytes(mk_model(
        [helper.make_node("Conv", ["x", "w"], ["y"])],
        [vi("x", "f32", [1, 1, 4, 4])], [vi("y", "f32", [1, 1, 2, 2])],
        [init("w", rng.standard_normal((1, 1, 3, 3)).astype(np.float16))]))),
        "E_DTYPE")
    # unknown Conv attr -> E_ATTR_VALUE
    expect_error(lambda: IM.import_onnx(model_bytes(mk_model(
        [helper.make_node("Conv", ["x", "w"], ["y"], ceil_mode=1)],
        [vi("x", "f32", [1, 1, 4, 4])], [vi("y", "f32", [1, 1, 4, 4])],
        [init("w", rng.standard_normal((1, 1, 3, 3)).astype(np.float32))]))),
        "E_ATTR_VALUE")

    # Gemm / MatMul
    check_shape("MatMul-2d",
                [helper.make_node("MatMul", ["a", "b"], ["y"])],
                [vi("a", "f32", [2, 3]), vi("b", "f32", [3, 4])], [vi("y", "f32", [2, 4])])
    check_shape("MatMul-batched",
                [helper.make_node("MatMul", ["a", "b"], ["y"])],
                [vi("a", "f32", [2, 3, 4]), vi("b", "f32", [4, 5])], [vi("y", "f32", [2, 3, 5])])
    check_shape("MatMul-vector",
                [helper.make_node("MatMul", ["a", "b"], ["y"])],
                [vi("a", "f32", [2, 3]), vi("b", "f32", [3])], [vi("y", "f32", [2])])
    check_shape("Gemm-NN",
                [helper.make_node("Gemm", ["a", "b", "c"], ["y"])],
                [vi("a", "f32", [2, 3]), vi("b", "f32", [3, 4]), vi("c", "f32", [4])],
                [vi("y", "f32", [2, 4])])
    check_shape("Gemm-TN",
                [helper.make_node("Gemm", ["a", "b", "c"], ["y"], transA=1, alpha=0.5, beta=2.0)],
                [vi("a", "f32", [3, 2]), vi("b", "f32", [3, 4]), vi("c", "f32", [2, 1])],
                [vi("y", "f32", [2, 4])])
    check_shape("Gemm-TT",
                [helper.make_node("Gemm", ["a", "b"], ["y"], transA=1, transB=1)],
                [vi("a", "f32", [3, 2]), vi("b", "f32", [4, 3])], [vi("y", "f32", [2, 4])])
    expect_error(lambda: IM.import_onnx(model_bytes(mk_model(
        [helper.make_node("Gemm", ["a", "b"], ["y"])],
        [vi("a", "f32", [2, 3]), vi("b", "f32", [4, 3])], [vi("y", "f32", [2, 3])]))),
        "E_SHAPE_INFER", contains="Gemm inner")
    expect_error(lambda: IM.import_onnx(model_bytes(mk_model(
        [helper.make_node("Gemm", ["a", "b"], ["y"])],
        [vi("a", "f32", [2, 3, 1]), vi("b", "f32", [3, 4])], [vi("y", "f32", [2, 4])]))),
        "E_SHAPE_INFER", contains="2-D")
    check_shape("MatMul-const-fold",
                [helper.make_node("MatMul", ["a", "b"], ["y"])],
                [], [vi("y", "f32", [2, 2])],
                [init("a", np.array([[1, 2], [3, 4]], dtype=np.float32)),
                 init("b", np.array([[5, 6], [7, 8]], dtype=np.float32))])


@case
def test_shape_table_pooling_norm_depth() -> None:
    rng = np.random.default_rng(11)
    x = [vi("x", "f32", [1, 2, 4, 4])]
    check_shape("MaxPool-basic",
                [helper.make_node("MaxPool", ["x"], ["y"], kernel_shape=[2, 2], strides=[2, 2])],
                x, [vi("y", "f32", [1, 2, 2, 2])])
    check_shape("MaxPool-pads-ceil",
                [helper.make_node("MaxPool", ["x"], ["y"], kernel_shape=[3, 3], strides=[2, 2],
                                  pads=[1, 1, 1, 1], ceil_mode=1)],
                x, [vi("y", "f32", [1, 2, 3, 3])])
    check_shape("MaxPool-1d",
                [helper.make_node("MaxPool", ["x"], ["y"], kernel_shape=[2], strides=[2])],
                [vi("x", "f32", [1, 2, 6])], [vi("y", "f32", [1, 2, 3])])
    check_shape("MaxPool-3d",
                [helper.make_node("MaxPool", ["x"], ["y"], kernel_shape=[2, 2, 2], strides=[2, 2, 2])],
                [vi("x", "f32", [1, 1, 4, 4, 4])], [vi("y", "f32", [1, 1, 2, 2, 2])])
    check_shape("AvgPool-pads",
                [helper.make_node("AveragePool", ["x"], ["y"], kernel_shape=[3, 3], strides=[2, 2],
                                  pads=[1, 1, 1, 1], count_include_pad=1)],
                x, [vi("y", "f32", [1, 2, 2, 2])])
    check_shape("AvgPool-SAME_UPPER",
                [helper.make_node("AveragePool", ["x"], ["y"], kernel_shape=[3, 3], strides=[2, 2],
                                  auto_pad="SAME_UPPER")],
                x, [vi("y", "f32", [1, 2, 2, 2])])
    check_shape("GlobalAvgPool",
                [helper.make_node("GlobalAveragePool", ["x"], ["y"])],
                [vi("x", "f32", [1, 2, 4, 4])], [vi("y", "f32", [1, 2, 1, 1])])
    check_shape("GlobalMaxPool",
                [helper.make_node("GlobalMaxPool", ["x"], ["y"])],
                [vi("x", "f32", [1, 2, 4, 4])], [vi("y", "f32", [1, 2, 1, 1])])
    # pooling second output / odd attributes are rejected
    expect_error(lambda: IM.import_onnx(model_bytes(mk_model(
        [helper.make_node("MaxPool", ["x"], ["y", "idx"], kernel_shape=[2, 2], strides=[2, 2])],
        x, [vi("y", "f32", [1, 2, 2, 2]), vi("idx", "i64", [1, 2, 2, 2])]))),
        "E_ATTR_VALUE", contains="Indices")
    expect_error(lambda: IM.import_onnx(model_bytes(mk_model(
        [helper.make_node("MaxPool", ["x"], ["y"], kernel_shape=[2, 2])],
        [vi("x", "i32", [1, 2, 4, 4])], [vi("y", "i32", [1, 2, 2, 2])]))),
        "E_DTYPE", contains="MaxPool")
    expect_error(lambda: IM.import_onnx(model_bytes(mk_model(
        [helper.make_node("AveragePool", ["x"], ["y"], kernel_shape=[2, 2], dilations=[1, 1])],
        x, [vi("y", "f32", [1, 2, 3, 3])]))),
        "E_ATTR_VALUE")

    # BatchNormalization (inference)
    bn_inits = [init("s", rng.standard_normal((2,)).astype(np.float32)),
                init("b", rng.standard_normal((2,)).astype(np.float32)),
                init("m", rng.standard_normal((2,)).astype(np.float32)),
                init("v", (np.abs(rng.standard_normal((2,))) + 0.5).astype(np.float32))]
    bn_nodes = [helper.make_node("BatchNormalization", ["x", "s", "b", "m", "v"], ["y"], epsilon=1e-5)]
    gbn = IM.import_onnx(model_bytes(mk_model(
        bn_nodes, [vi("x", "f32", [1, 2, 4, 4])], [vi("y", "f32", [1, 2, 4, 4])], bn_inits)))
    assert [n.op for n in gbn.nodes] == ["BatchNormalization"]
    assert gbn.value("y").shape == (1, 2, 4, 4)
    expect_error(lambda: IM.import_onnx(model_bytes(mk_model(
        [helper.make_node("BatchNormalization", ["x", "s", "b", "m", "v"], ["y"], training_mode=1)],
        x, [vi("y", "f32", [1, 2, 4, 4])], bn_inits))),
        "E_ATTR_VALUE", contains="training_mode")
    expect_error(lambda: IM.import_onnx(model_bytes(mk_model(
        [helper.make_node("BatchNormalization", ["x", "s", "b", "m", "v"], ["y"])],
        x, [vi("y", "f32", [1, 2, 4, 4])],
        [init("s", np.ones((3,), dtype=np.float32)), bn_inits[1], bn_inits[2], bn_inits[3]]))),
        "E_SHAPE_INFER", contains="BatchNormalization")

    check_shape("InstanceNorm",
                [helper.make_node("InstanceNormalization", ["x", "s", "b"], ["y"], epsilon=1e-5)],
                [vi("x", "f32", [1, 2, 3, 3])], [vi("y", "f32", [1, 2, 3, 3])], bn_inits[:2])
    check_shape("LRN",
                [helper.make_node("LRN", ["x"], ["y"], size=3, alpha=1e-4, beta=0.75, bias=1.0)],
                [vi("x", "f32", [1, 4, 3, 3])], [vi("y", "f32", [1, 4, 3, 3])])
    expect_error(lambda: IM.import_onnx(model_bytes(mk_model(
        [helper.make_node("LRN", ["x"], ["y"], size=2)], [vi("x", "f32", [1, 4, 3, 3])],
        [vi("y", "f32", [1, 4, 3, 3])]))), "E_ATTR_VALUE", contains="LRN size")
    expect_error(lambda: IM.import_onnx(model_bytes(mk_model(
        [helper.make_node("LRN", ["x"], ["y"])], [vi("x", "f32", [1, 4, 3, 3])],
        [vi("y", "f32", [1, 4, 3, 3])]))), "E_ATTR_VALUE", contains="size")

    # DepthToSpace / SpaceToDepth
    check_shape("DepthToSpace-DCR",
                [helper.make_node("DepthToSpace", ["x"], ["y"], blocksize=2, mode="DCR")],
                [vi("x", "f32", [1, 8, 2, 3])], [vi("y", "f32", [1, 2, 4, 6])])
    check_shape("DepthToSpace-CRD",
                [helper.make_node("DepthToSpace", ["x"], ["y"], blocksize=2, mode="CRD")],
                [vi("x", "f32", [1, 8, 2, 3])], [vi("y", "f32", [1, 2, 4, 6])])
    expect_error(lambda: IM.import_onnx(model_bytes(mk_model(
        [helper.make_node("DepthToSpace", ["x"], ["y"], blocksize=2)],
        [vi("x", "f32", [1, 6, 2, 3])], [vi("y", "f32", [1, 1, 4, 6])]))),
        "E_SHAPE_INFER", contains="DepthToSpace")
    check_shape("SpaceToDepth",
                [helper.make_node("SpaceToDepth", ["x"], ["y"], blocksize=2)],
                [vi("x", "f32", [1, 2, 4, 6])], [vi("y", "f32", [1, 8, 2, 3])])
    expect_error(lambda: IM.import_onnx(model_bytes(mk_model(
        [helper.make_node("DepthToSpace", ["x"], ["y"], blocksize=2)],
        [vi("x", "f32", [2, 8, 3])], [vi("y", "f32", [2, 2, 6])]))),
        "E_UNSUPPORTED_OP")


@case
def test_shape_table_movement_and_reduce() -> None:
    # Reshape (0 = copy dim, -1 = infer)
    check_shape("Reshape",
                [helper.make_node("Reshape", ["x", "sh"], ["y"], allowzero=0)],
                [vi("x", "f32", [2, 3, 4])], [vi("y", "f32", [2, 12])],
                [init("sh", np.array([0, -1], dtype=np.int64))])
    check_shape("Reshape-5d",
                [helper.make_node("Reshape", ["x", "sh"], ["y"])],
                [vi("x", "f32", [24])], [vi("y", "f32", [2, 2, 2, 3, 1])],
                [init("sh", np.array([2, 2, 2, 3, 1], dtype=np.int64))])
    # dynamic Reshape shape input -> E_DYNAMIC_SHAPE
    expect_error(lambda: IM.import_onnx(model_bytes(mk_model(
        [helper.make_node("Reshape", ["x", "sh"], ["y"])],
        [vi("x", "f32", [2, 3]), vi("sh", "i64", [2])], [vi("y", "f32", [3, 2])]))),
        "E_DYNAMIC_SHAPE", contains="Reshape")
    expect_error(lambda: IM.import_onnx(model_bytes(mk_model(
        [helper.make_node("Reshape", ["x", "sh"], ["y"])],
        [vi("x", "f32", [2, 3])], [vi("y", "f32", [3, 2])],
        [init("sh", np.array([-1, -2], dtype=np.int64))]))),
        "E_SHAPE_INFER", contains="Reshape")
    expect_error(lambda: IM.import_onnx(model_bytes(mk_model(
        [helper.make_node("Reshape", ["x", "sh"], ["y"])],
        [vi("x", "f32", [2, 3])], [vi("y", "f32", [3, 2])],
        [init("sh", np.array([4, 2], dtype=np.int64))]))),
        "E_SHAPE_INFER", contains="Reshape")
    # Flatten: default axis=1, axis=0, axis=-1
    check_shape("Flatten-default",
                [helper.make_node("Flatten", ["x"], ["y"])],
                [vi("x", "f32", [2, 3, 4])], [vi("y", "f32", [2, 12])])
    check_shape("Flatten-axis0",
                [helper.make_node("Flatten", ["x"], ["y"], axis=0)],
                [vi("x", "f32", [2, 3])], [vi("y", "f32", [1, 6])])
    check_shape("Flatten-neg",
                [helper.make_node("Flatten", ["x"], ["y"], axis=-1)],
                [vi("x", "f32", [2, 3, 4])], [vi("y", "f32", [6, 4])])
    # Transpose
    check_shape("Transpose-default",
                [helper.make_node("Transpose", ["x"], ["y"])],
                [vi("x", "f32", [2, 3, 4])], [vi("y", "f32", [4, 3, 2])])
    check_shape("Transpose-perm",
                [helper.make_node("Transpose", ["x"], ["y"], perm=[0, 2, 1])],
                [vi("x", "f32", [2, 3, 4])], [vi("y", "f32", [2, 4, 3])])
    expect_error(lambda: IM.import_onnx(model_bytes(mk_model(
        [helper.make_node("Transpose", ["x"], ["y"], perm=[0, 0, 1])],
        [vi("x", "f32", [2, 3, 4])], [vi("y", "f32", [2, 2, 4])]))),
        "E_ATTR_VALUE", contains="perm")
    # Concat
    check_shape("Concat-axis1",
                [helper.make_node("Concat", ["a", "b", "c"], ["y"], axis=1)],
                [vi("a", "f32", [2, 1]), vi("b", "f32", [2, 3]), vi("c", "f32", [2, 0])],
                [vi("y", "f32", [2, 4])])
    check_shape("Concat-neg",
                [helper.make_node("Concat", ["a", "b"], ["y"], axis=-1)],
                [vi("a", "f32", [2, 3]), vi("b", "f32", [2, 5])], [vi("y", "f32", [2, 8])])
    expect_error(lambda: IM.import_onnx(model_bytes(mk_model(
        [helper.make_node("Concat", ["a", "b"], ["y"], axis=0)],
        [vi("a", "f32", [2, 3]), vi("b", "f32", [2, 4])], [vi("y", "f32", [4, 3])]))),
        "E_SHAPE_INFER", contains="Concat")
    # Squeeze / Unsqueeze
    check_shape("Squeeze-attrs",
                [helper.make_node("Squeeze", ["x"], ["y"], axes=[0, 2])],
                [vi("x", "f32", [1, 3, 1, 4])], [vi("y", "f32", [3, 4])])
    check_shape("Squeeze-input",
                [helper.make_node("Squeeze", ["x", "ax"], ["y"])],
                [vi("x", "f32", [1, 3, 1, 4])], [vi("y", "f32", [3, 4])],
                [init("ax", np.array([0, -2], dtype=np.int64))])
    check_shape("Unsqueeze-attrs",
                [helper.make_node("Unsqueeze", ["x"], ["y"], axes=[0, 3])],
                [vi("x", "f32", [2, 3])], [vi("y", "f32", [1, 2, 3, 1])])
    check_shape("Unsqueeze-input",
                [helper.make_node("Unsqueeze", ["x", "ax"], ["y"])],
                [vi("x", "f32", [2, 3])], [vi("y", "f32", [2, 1, 3, 1])],
                [init("ax", np.array([1, 3], dtype=np.int64))])
    expect_error(lambda: IM.import_onnx(model_bytes(mk_model(
        [helper.make_node("Squeeze", ["x"], ["y"], axes=[1])],
        [vi("x", "f32", [2, 3])], [vi("y", "f32", [2, 3])]))),
        ("E_SHAPE_INFER", "E_ATTR_VALUE"), contains="Squeeze")
    # Pad: pads = [x1_begin, x2_begin, ..., x1_end, x2_end, ...]
    check_shape("Pad-constant",
                [helper.make_node("Pad", ["x", "pads", "val"], ["y"], mode="constant")],
                [vi("x", "f32", [2, 3])], [vi("y", "f32", [3, 5])],
                [init("pads", np.array([1, 0, 0, 2], dtype=np.int64)),
                 init("val", np.array(1.5, dtype=np.float32))])
    check_shape("Pad-reflect",
                [helper.make_node("Pad", ["x", "pads"], ["y"], mode="reflect")],
                [vi("x", "f32", [1, 1, 3, 3])], [vi("y", "f32", [1, 1, 5, 5])],
                [init("pads", np.array([0, 0, 1, 1, 0, 0, 1, 1], dtype=np.int64))])
    check_shape("Pad-edge",
                [helper.make_node("Pad", ["x", "pads"], ["y"], mode="edge")],
                [vi("x", "f32", [2, 3])], [vi("y", "f32", [4, 4])],
                [init("pads", np.array([1, 0, 1, 1], dtype=np.int64))])
    expect_error(lambda: IM.import_onnx(model_bytes(mk_model(
        [helper.make_node("Pad", ["x", "pads"], ["y"])],
        [vi("x", "f32", [2, 3])], [vi("y", "f32", [2, 3])],
        [init("pads", np.array([1, 2, 3], dtype=np.int64))]))),
        ("E_ATTR_VALUE", "E_SHAPE_INFER"), contains="Pad")
    # Gather
    check_shape("Gather-axis0",
                [helper.make_node("Gather", ["data", "idx"], ["y"], axis=0)],
                [vi("data", "f32", [5, 3]), vi("idx", "i64", [2, 4])], [vi("y", "f32", [2, 4, 3])])
    check_shape("Gather-axis1",
                [helper.make_node("Gather", ["data", "idx"], ["y"], axis=1)],
                [vi("data", "f32", [2, 5, 3]), vi("idx", "i32", [2])], [vi("y", "f32", [2, 2, 3])])
    expect_error(lambda: IM.import_onnx(model_bytes(mk_model(
        [helper.make_node("Gather", ["data", "idx"], ["y"], axis=2)],
        [vi("data", "f32", [2, 3]), vi("idx", "i64", [2])], [vi("y", "f32", [2, 2])]))),
        ("E_SHAPE_INFER", "E_ATTR_VALUE"), contains="axis")
    expect_error(lambda: IM.import_onnx(model_bytes(mk_model(
        [helper.make_node("Gather", ["data", "idx"], ["y"], axis=0)],
        [vi("data", "f32", [2, 3]), vi("idx", "f32", [2])], [vi("y", "f32", [2, 3])]))),
        "E_DTYPE", contains="Gather")
    # Slice (opset 13 inputs)
    check_shape("Slice",
                [helper.make_node("Slice", ["x", "st", "en", "ax", "sp"], ["y"])],
                [vi("x", "f32", [2, 3, 4])], [vi("y", "f32", [2, 3, 2])],
                [init("st", np.array([0, 1], dtype=np.int64)),
                 init("en", np.array([2, 4], dtype=np.int64)),
                 init("ax", np.array([0, 2], dtype=np.int64)),
                 init("sp", np.array([1, 2], dtype=np.int64))])
    check_shape("Slice-neg-steps",
                [helper.make_node("Slice", ["x", "st", "en", "ax", "sp"], ["y"])],
                [vi("x", "f32", [2, 3])], [vi("y", "f32", [2, 3])],
                [init("st", np.array([-1, -1], dtype=np.int64)),
                 init("en", np.array([-4, -4], dtype=np.int64)),
                 init("ax", np.array([0, 1], dtype=np.int64)),
                 init("sp", np.array([-1, -1], dtype=np.int64))])
    expect_error(lambda: IM.import_onnx(model_bytes(mk_model(
        [helper.make_node("Slice", ["x", "st", "en"], ["y"])],
        [vi("x", "f32", [2, 3]), vi("st", "i64", [2]), vi("en", "i64", [2])],
        [vi("y", "f32", [2, 3])]))),
        "E_DYNAMIC_SHAPE", contains="constant")
    expect_error(lambda: IM.import_onnx(model_bytes(mk_model(
        [helper.make_node("Slice", ["x", "st", "en", "ax", "sp"], ["y"])],
        [vi("x", "f32", [2, 3])], [vi("y", "f32", [2, 3])],
        [init("st", np.array([0], dtype=np.int64)), init("en", np.array([2], dtype=np.int64)),
         init("ax", np.array([0], dtype=np.int64)), init("sp", np.array([0], dtype=np.int64))]))),
        "E_ATTR_VALUE", contains="Slice")
    # Split
    check_shape("Split-uniform",
                [helper.make_node("Split", ["x"], ["y0", "y1", "y2"], axis=1, num_outputs=3)],
                [vi("x", "f32", [2, 6])], [vi("y0", "f32", [2, 2]), vi("y1", "f32", [2, 2]),
                                          vi("y2", "f32", [2, 2])])
    check_shape("Split-sizes",
                [helper.make_node("Split", ["x", "sp"], ["y0", "y1"], axis=1)],
                [vi("x", "f32", [2, 6])], [vi("y0", "f32", [2, 2]), vi("y1", "f32", [2, 4])],
                [init("sp", np.array([2, 4], dtype=np.int64))])
    expect_error(lambda: IM.import_onnx(model_bytes(mk_model(
        [helper.make_node("Split", ["x", "sp"], ["y0", "y1"], axis=1)],
        [vi("x", "f32", [2, 6])], [vi("y0", "f32", [2, 2]), vi("y1", "f32", [2, 4])],
        [init("sp", np.array([2, 2], dtype=np.int64))]))),
        "E_SHAPE_INFER", contains="Split")

    # Reduction ops
    check_shape("ReduceMean-keep",
                [helper.make_node("ReduceMean", ["x"], ["y"], axes=[1], keepdims=1)],
                [vi("x", "f32", [2, 3, 4])], [vi("y", "f32", [2, 1, 4])])
    check_shape("ReduceMean-noaxes",
                [helper.make_node("ReduceMean", ["x"], ["y"], keepdims=0)],
                [vi("x", "f32", [2, 3, 4])], [vi("y", "f32", [])])
    check_shape("ReduceSum-inputaxes",
                [helper.make_node("ReduceSum", ["x", "ax"], ["y"], keepdims=0, noop_with_empty_axes=0)],
                [vi("x", "f32", [2, 3, 4])], [vi("y", "f32", [4])],
                [init("ax", np.array([0, 1], dtype=np.int64))])
    for op in ("ReduceMax", "ReduceMin", "ReduceProd"):
        check_shape(op,
                    [helper.make_node(op, ["x"], ["y"], axes=[-1], keepdims=1)],
                    [vi("x", "f32", [2, 3, 4])], [vi("y", "f32", [2, 3, 1])])
    check_shape("ReduceMean-f16",
                [helper.make_node("ReduceMean", ["x"], ["y"], axes=[1])],
                [vi("x", "f16", [2, 3])], [vi("y", "f16", [2, 1])])
    expect_error(lambda: IM.import_onnx(model_bytes(mk_model(
        [helper.make_node("ReduceMean", ["x"], ["y"], axes=[5])],
        [vi("x", "f32", [2, 3])], [vi("y", "f32", [2, 3])]))),
        ("E_ATTR_VALUE", "E_SHAPE_INFER"), contains="axis")


@case
def test_shape_table_activation_cast_extra() -> None:
    # Softmax: normalises along the given axis only
    check_shape("Softmax-axis1",
                [helper.make_node("Softmax", ["x"], ["y"], axis=1)],
                [vi("x", "f32", [2, 3, 4])], [vi("y", "f32", [2, 3, 4])])
    check_shape("Softmax-f16",
                [helper.make_node("Softmax", ["x"], ["y"], axis=-1)],
                [vi("x", "f16", [2, 3])], [vi("y", "f16", [2, 3])])
    expect_error(lambda: IM.import_onnx(model_bytes(mk_model(
        [helper.make_node("Softmax", ["x"], ["y"], axis=1)], [vi("x", "i8", [2, 3])],
        [vi("y", "f32", [2, 3])]))), "E_DTYPE", contains="Softmax")
    # Clip: inputs + legacy attributes
    check_shape("Clip-inputs",
                [helper.make_node("Clip", ["x", "lo", "hi"], ["y"])],
                [vi("x", "f32", [2, 3])], [vi("y", "f32", [2, 3])],
                [init("lo", np.array(-1.0, dtype=np.float32)), init("hi", np.array(1.0, dtype=np.float32))])
    check_shape("Clip-legacy-attrs",
                [helper.make_node("Clip", ["x"], ["y"], min=-1.0, max=1.0)],
                [vi("x", "f32", [2, 3])], [vi("y", "f32", [2, 3])], opset=13)
    expect_error(lambda: IM.import_onnx(model_bytes(mk_model(
        [helper.make_node("Clip", ["x", "lo"], ["y"], min=-1.0)],
        [vi("x", "f32", [2, 3])], [vi("y", "f32", [2, 3])],
        [init("lo", np.array(-1.0, dtype=np.float32))], opset=17))),
        "E_ATTR_VALUE", contains="Clip")
    expect_error(lambda: IM.import_onnx(model_bytes(mk_model(
        [helper.make_node("Clip", ["x", "lo"], ["y"])],
        [vi("x", "f32", [2, 3])], [vi("y", "f32", [2, 3])],
        [init("lo", np.array([-1.0, -2.0], dtype=np.float32))]))),
        "E_SHAPE_INFER", contains="Clip")
    # Cast / CastLike
    check_shape("Cast-f16",
                [helper.make_node("Cast", ["x"], ["y"], to=TP["f16"])],
                [vi("x", "f32", [2, 3])], [vi("y", "f16", [2, 3])])
    check_shape("Cast-i8",
                [helper.make_node("Cast", ["x"], ["y"], to=TP["i8"])],
                [vi("x", "u8", [4])], [vi("y", "i8", [4])])
    check_shape("CastLike",
                [helper.make_node("CastLike", ["x", "like"], ["y"])],
                [vi("x", "f32", [2, 3])], [vi("y", "f16", [2, 3])],
                [init("like", np.zeros((1,), dtype=np.float16))])
    gcl = IM.import_onnx(model_bytes(mk_model(
        [helper.make_node("CastLike", ["x", "like"], ["y"])],
        [vi("x", "f32", [2, 3])], [vi("y", "f16", [2, 3])],
        [init("like", np.zeros((1,), dtype=np.float16))])))
    assert gcl.nodes[0].op == "Cast" and gcl.nodes[0].attrs["to"] == "f16"
    assert gcl.value("y").const is None
    # runtime target dtype is inferred statically for CastLike
    gclr = IM.import_onnx(model_bytes(mk_model(
        [helper.make_node("CastLike", ["x", "like"], ["y"])],
        [vi("x", "f32", [2, 3]), vi("like", "i8", [2, 3])], [vi("y", "i8", [2, 3])])))
    assert gclr.nodes[0].op == "Cast" and gclr.nodes[0].attrs["to"] == "i8"

    # Extra activation / math ops and Shape / ConstantOfShape
    unary = ["Relu", "Neg", "Abs", "Sigmoid", "Tanh", "Exp", "Log", "Sqrt", "Floor", "Ceil",
             "Reciprocal", "Sign", "Round", "Sin", "Cos", "Softplus", "HardSigmoid",
             "HardSwish", "Elu", "Selu", "Identity"]
    for op in unary:
        check_shape(op, [helper.make_node(op, ["x"], ["y"])],
                    [vi("x", "f32", [2, 3])], [vi("y", "f32", [2, 3])])
    check_shape("LeakyRelu", [helper.make_node("LeakyRelu", ["x"], ["y"], alpha=0.1)],
                [vi("x", "f32", [2, 3])], [vi("y", "f32", [2, 3])])
    check_shape("Dropout-1out",
                [helper.make_node("Dropout", ["x"], ["y"])],
                [vi("x", "f32", [2, 3])], [vi("y", "f32", [2, 3])])
    check_shape("Dropout-2out",
                [helper.make_node("Dropout", ["x"], ["y", "mask"], ratio=0.5)],
                [vi("x", "f32", [2, 3])], [vi("y", "f32", [2, 3]), vi("mask", "bool", [2, 3])])
    gdrop = IM.import_onnx(model_bytes(mk_model(
        [helper.make_node("Dropout", ["x"], ["y", "mask"])],
        [vi("x", "f32", [2, 3])], [vi("y", "f32", [2, 3]), vi("mask", "bool", [2, 3])],
        [init("x", np.arange(6, dtype=np.float32).reshape(2, 3))])))
    assert gdrop.nodes == []
    np.testing.assert_array_equal(val_array(gdrop, "mask"), np.ones((2, 3), dtype=bool))
    expect_error(lambda: IM.import_onnx(model_bytes(mk_model(
        [helper.make_node("Dropout", ["x"], ["y"], training_mode=1)],
        [vi("x", "f32", [2, 3])], [vi("y", "f32", [2, 3])]))),
        "E_ATTR_VALUE", contains="training_mode")
    check_shape("Shape",
                [helper.make_node("Shape", ["x"], ["y"])],
                [vi("x", "f32", [2, 3, 4])], [vi("y", "i64", [3])])
    gshape = IM.import_onnx(model_bytes(mk_model(
        [helper.make_node("Shape", ["x"], ["y"], start=1, end=3)],
        [vi("x", "f32", [2, 3, 4, 5])], [vi("y", "i64", [2])])))
    np.testing.assert_array_equal(val_array(gshape, "y"), [3, 4])
    check_shape("ConstantOfShape",
                [helper.make_node("ConstantOfShape", ["sh"], ["y"],
                                  value=numpy_helper.from_array(np.array([2.5], dtype=np.float32)))],
                [], [vi("y", "f32", [3, 2])], [init("sh", np.array([3, 2], dtype=np.int64))])
    gcos = IM.import_onnx(model_bytes(mk_model(
        [helper.make_node("ConstantOfShape", ["sh"], ["y"])],
        [], [vi("y", "f32", [2, 2])], [init("sh", np.array([2, 2], dtype=np.int64))])))
    np.testing.assert_array_equal(val_array(gcos, "y"), np.zeros((2, 2), dtype=np.float32))


# ===========================================================================
# 7. Folded numerics vs ONNX Runtime / numpy
# ===========================================================================
def _const_model(nodes: Sequence[Any], outputs_spec: Sequence[Tuple[str, str, Any]],
                 inits: Sequence[Any], opset: int = 17) -> Tuple[bytes, Any]:
    """Model with only initializers/constants (no runtime inputs)."""
    outs = [vi(n, dt, sh) for n, dt, sh in outputs_spec]
    m = mk_model(nodes, [], outs, inits, opset=opset)
    return model_bytes(m), m


@case
def test_semantics_conv_bn_qconv_pool_norm() -> None:
    rng = np.random.default_rng(77)
    # --- Conv + BN + Relu chain, all constant -> fully folded
    x = rng.standard_normal((1, 2, 5, 5)).astype(np.float32)
    w = (rng.standard_normal((3, 2, 3, 3)) * 0.3).astype(np.float32)
    b = rng.standard_normal((3,)).astype(np.float32)
    bn = [rng.standard_normal((3,)).astype(np.float32) * 0.2 + 1.0,
          rng.standard_normal((3,)).astype(np.float32) * 0.2,
          rng.standard_normal((3,)).astype(np.float32) * 0.2,
          np.abs(rng.standard_normal((3,))).astype(np.float32) + 0.5]
    nodes = [
        helper.make_node("Conv", ["x", "w", "b"], ["c"], strides=[2, 2], pads=[1, 1, 1, 1], group=1),
        helper.make_node("BatchNormalization", ["c", "s", "bb", "m", "v"], ["bn"], epsilon=1e-5),
        helper.make_node("Relu", ["bn"], ["r"]),
    ]
    inits = [init("x", x), init("w", w), init("b", b), init("s", bn[0]), init("bb", bn[1]),
             init("m", bn[2]), init("v", bn[3])]
    raw, _ = _const_model(nodes, [("c", "f32", [1, 3, 3, 3]), ("bn", "f32", [1, 3, 3, 3]),
                                  ("r", "f32", [1, 3, 3, 3])], inits)
    g = IM.import_onnx(raw)
    assert g.nodes == []
    ref = ort_run(raw)
    for n in ("c", "bn", "r"):
        assert_close(val_array(g, n), ref[n], rtol=2e-5, atol=2e-5, label=f"conv-bn-{n}")
    assert np.all(val_array(g, "r") >= 0)

    # --- QLinearConv (u8 x, i8 w, u8 y, per-tensor scales, i32 bias) vs ORT
    qx = rng.integers(0, 256, size=(1, 2, 4, 4), dtype=np.uint8)
    qw = rng.integers(-40, 41, size=(2, 2, 3, 3), dtype=np.int8)
    qnodes = [helper.make_node("QLinearConv", ["x", "xs", "xz", "w", "ws", "wz", "ys", "yz", "bias"],
                               ["y"], pads=[0, 0, 0, 0], strides=[2, 2])]
    qinits = [init("x", qx), init("xs", np.array(0.031, dtype=np.float32)),
              init("xz", np.array(128, dtype=np.uint8)), init("w", qw),
              init("ws", np.array(0.017, dtype=np.float32)), init("wz", np.array(0, dtype=np.int8)),
              init("ys", np.array(0.043, dtype=np.float32)), init("yz", np.array(120, dtype=np.uint8)),
              init("bias", np.array([5, -7], dtype=np.int32))]
    qraw, _ = _const_model(qnodes, [("y", "u8", [1, 2, 1, 1])], qinits, opset=13)
    gq = IM.import_onnx(qraw)
    assert gq.nodes == [] and gq.value("y").dtype == "u8"
    qref = ort_run(qraw)["y"]
    assert_close(val_array(gq, "y"), qref, rtol=0, atol=0, label="QLinearConv-fold")
    # runtime input keeps the node with expected shape/dtype
    gqr = IM.import_onnx(model_bytes(mk_model(qnodes, [vi("x", "u8", [1, 2, 4, 4])],
                                              [vi("y", "u8", [1, 2, 1, 1])], qinits[1:])))
    assert [n.op for n in gqr.nodes] == ["QLinearConv"]
    assert gqr.value("y").dtype == "u8" and gqr.value("y").shape == (1, 2, 1, 1)
    assert gqr.verify() == []

    # --- Pooling matrix vs ORT
    px = rng.standard_normal((1, 2, 5, 5)).astype(np.float32)
    pool_cases = [
        ("MaxPool", dict(kernel_shape=[2, 2], strides=[2, 2]), [1, 2, 2, 2]),
        ("MaxPool", dict(kernel_shape=[3, 3], strides=[2, 2], pads=[1, 1, 1, 1], ceil_mode=1), [1, 2, 3, 3]),
        ("AveragePool", dict(kernel_shape=[3, 3], strides=[2, 2], pads=[1, 1, 1, 1], count_include_pad=1), [1, 2, 3, 3]),
        ("AveragePool", dict(kernel_shape=[3, 3], strides=[2, 2], pads=[1, 1, 1, 1], count_include_pad=0), [1, 2, 3, 3]),
        ("AveragePool", dict(kernel_shape=[2, 2], strides=[2, 2], ceil_mode=1), [1, 2, 3, 3]),
        ("AveragePool", dict(kernel_shape=[3, 3], strides=[2, 2], auto_pad="SAME_UPPER"), [1, 2, 3, 3]),
        ("AveragePool", dict(kernel_shape=[3, 3], strides=[2, 2], auto_pad="SAME_LOWER"), [1, 2, 3, 3]),
        ("GlobalAveragePool", {}, [1, 2, 1, 1]),
        ("GlobalMaxPool", {}, [1, 2, 1, 1]),
    ]
    for i, (op, attrs, osh) in enumerate(pool_cases):
        pr, _ = _const_model([helper.make_node(op, ["x"], ["y"], **attrs)],
                             [("y", "f32", osh)], [init("x", px)])
        gp = IM.import_onnx(pr)
        assert gp.nodes == [], f"pool case {i} ({op}) not folded"
        assert_close(val_array(gp, "y"), ort_run(pr)["y"], rtol=2e-5, atol=2e-5, label=f"pool-{i}-{op}")
    # MaxPool ceil_mode with pads vs ORT
    mr, _ = _const_model([helper.make_node("MaxPool", ["x"], ["y"], kernel_shape=[3, 3], strides=[2, 2],
                                           pads=[1, 1, 1, 1], ceil_mode=1)], [("y", "f32", [1, 2, 3, 3])],
                         [init("x", px)])
    gm = IM.import_onnx(mr)
    assert_close(val_array(gm, "y"), ort_run(mr)["y"], rtol=0, atol=0, label="maxpool-ceil")

    # --- InstanceNormalization, LRN, DepthToSpace (DCR/CRD), SpaceToDepth vs ORT
    ix = rng.standard_normal((1, 3, 4, 4)).astype(np.float32)
    inc = [init("x", ix), init("s", np.array([1.2, 0.8, 1.5], dtype=np.float32)),
           init("b", np.array([0.1, -0.2, 0.3], dtype=np.float32))]
    ir, _ = _const_model([helper.make_node("InstanceNormalization", ["x", "s", "b"], ["y"], epsilon=1e-5)],
                         [("y", "f32", [1, 3, 4, 4])], inc)
    gi = IM.import_onnx(ir)
    assert gi.nodes == []
    assert_close(val_array(gi, "y"), ort_run(ir)["y"], rtol=2e-5, atol=2e-5, label="instancenorm")

    lx = np.abs(rng.standard_normal((1, 4, 3, 3))).astype(np.float32) + 0.5
    lr, _ = _const_model([helper.make_node("LRN", ["x"], ["y"], size=3, alpha=1e-3, beta=0.75, bias=1.0)],
                         [("y", "f32", [1, 4, 3, 3])], [init("x", lx)])
    gl = IM.import_onnx(lr)
    assert gl.nodes == []
    assert_close(val_array(gl, "y"), ort_run(lr)["y"], rtol=2e-5, atol=2e-5, label="LRN")

    dx = np.arange(1 * 8 * 2 * 3, dtype=np.float32).reshape(1, 8, 2, 3)
    for mode in ("DCR", "CRD"):
        dr, _ = _const_model([helper.make_node("DepthToSpace", ["x"], ["y"], blocksize=2, mode=mode)],
                             [("y", "f32", [1, 2, 4, 6])], [init("x", dx)])
        gd = IM.import_onnx(dr)
        assert gd.nodes == []
        assert_close(val_array(gd, "y"), ort_run(dr)["y"], rtol=0, atol=0, label=f"depthtospace-{mode}")
    sx = np.arange(1 * 2 * 4 * 6, dtype=np.float32).reshape(1, 2, 4, 6)
    sr, _ = _const_model([helper.make_node("SpaceToDepth", ["x"], ["y"], blocksize=2)],
                         [("y", "f32", [1, 8, 2, 3])], [init("x", sx)])
    gs = IM.import_onnx(sr)
    assert gs.nodes == []
    assert_close(val_array(gs, "y"), ort_run(sr)["y"], rtol=0, atol=0, label="spacetodepth")


@case
def test_semantics_reduce_softmax_where_pad_slice_gather() -> None:
    rng = np.random.default_rng(808)
    x = rng.standard_normal((2, 3, 4)).astype(np.float32)

    # Softmax axis semantics
    for axis in (0, 1, -1):
        raw, _ = _const_model([helper.make_node("Softmax", ["x"], ["y"], axis=axis)],
                              [("y", "f32", [2, 3, 4])], [init("x", x)])
        g = IM.import_onnx(raw)
        assert g.nodes == []
        assert_close(val_array(g, "y"), ort_run(raw)["y"], rtol=2e-5, atol=2e-5, label=f"softmax-{axis}")

    # Reductions
    for op in ("ReduceMean", "ReduceMax", "ReduceMin", "ReduceProd"):
        for keep in (0, 1):
            osh = [2, 1, 4] if keep else [2, 4]
            raw, _ = _const_model([helper.make_node(op, ["x"], ["y"], axes=[1], keepdims=keep)],
                                  [("y", "f32", osh)], [init("x", x)])
            g = IM.import_onnx(raw)
            assert g.nodes == [], f"{op} keep={keep} not folded"
            assert_close(val_array(g, "y"), ort_run(raw)["y"],
                         rtol=2e-5, atol=2e-5, label=f"{op}-keep{keep}")
    for keep in (0, 1):
        osh = [2, 1, 4] if keep else [2, 4]
        raw, _ = _const_model([helper.make_node("ReduceSum", ["x", "ax"], ["y"], keepdims=keep)],
                              [("y", "f32", osh)],
                              [init("x", x), init("ax", np.array([1], dtype=np.int64))])
        g = IM.import_onnx(raw)
        assert g.nodes == [], f"ReduceSum keep={keep} not folded"
        assert_close(val_array(g, "y"), ort_run(raw)["y"], rtol=2e-5, atol=2e-5,
                     label=f"ReduceSum-keep{keep}")
    # ReduceSum with axes input and noop_with_empty_axes
    raw, _ = _const_model([helper.make_node("ReduceSum", ["x", "ax"], ["y"], keepdims=0)],
                          [("y", "f32", [4])], [init("x", x),
                                                init("ax", np.array([0, 1], dtype=np.int64))])
    g = IM.import_onnx(raw)
    assert g.nodes == []
    assert_close(val_array(g, "y"), ort_run(raw)["y"], rtol=2e-5, atol=2e-5, label="ReduceSum-axes-input")

    # Where with broadcasting
    cond = np.array([[True], [False]], dtype=bool)
    a = np.array([[1.0, 2.0, 3.0]], dtype=np.float32)
    b = rng.standard_normal((2, 3)).astype(np.float32)
    raw, _ = _const_model([helper.make_node("Where", ["cond", "a", "b"], ["y"])],
                          [("y", "f32", [2, 3])], [init("cond", cond), init("a", a), init("b", b)])
    g = IM.import_onnx(raw)
    assert g.nodes == []
    assert_close(val_array(g, "y"), ort_run(raw)["y"], rtol=0, atol=0, label="Where")

    # Tile / Expand
    t = np.arange(6, dtype=np.float32).reshape(2, 3)
    raw, _ = _const_model([helper.make_node("Tile", ["x", "reps"], ["y"])], [("y", "f32", [4, 6])],
                          [init("x", t), init("reps", np.array([2, 2], dtype=np.int64))])
    g = IM.import_onnx(raw)
    assert g.nodes == []
    assert_close(val_array(g, "y"), ort_run(raw)["y"], rtol=0, atol=0, label="Tile")
    raw, _ = _const_model([helper.make_node("Expand", ["x", "sh"], ["y"])], [("y", "f32", [2, 3])],
                          [init("x", np.array([[1.0, 2.0, 3.0]], dtype=np.float32)),
                           init("sh", np.array([2, 3], dtype=np.int64))])
    g = IM.import_onnx(raw)
    assert g.nodes == []
    assert_close(val_array(g, "y"), ort_run(raw)["y"], rtol=0, atol=0, label="Expand")

    # Pad modes vs ORT
    p2 = rng.standard_normal((2, 3)).astype(np.float32)
    pads4 = np.array([1, 0, 1, 2], dtype=np.int64)
    for mode in ("constant", "edge", "reflect"):
        inits = [init("x", p2), init("pads", pads4)]
        if mode == "constant":
            inits.append(init("val", np.array(0.75, dtype=np.float32)))
        raw, _ = _const_model([helper.make_node("Pad", ["x", "pads", "val"] if mode == "constant" else ["x", "pads"],
                                                ["y"], mode=mode)],
                              [("y", "f32", [4, 5])], inits)
        g = IM.import_onnx(raw)
        assert g.nodes == []
        assert_close(val_array(g, "y"), ort_run(raw)["y"], rtol=0, atol=0, label=f"Pad-{mode}")

    # Slice negative steps vs numpy (full reverse: ends -5 clamp to before index 0)
    sl = np.arange(12, dtype=np.float32).reshape(3, 4)
    raw, _ = _const_model(
        [helper.make_node("Slice", ["x", "st", "en", "ax", "sp"], ["y"])],
        [("y", "f32", [3, 4])],
        [init("x", sl), init("st", np.array([-1, -1], dtype=np.int64)),
         init("en", np.array([-5, -5], dtype=np.int64)),
         init("ax", np.array([0, 1], dtype=np.int64)),
         init("sp", np.array([-1, -1], dtype=np.int64))])
    g = IM.import_onnx(raw)
    assert g.nodes == []
    assert_close(val_array(g, "y"), sl[::-1, ::-1], rtol=0, atol=0, label="Slice-neg")
    # ONNX Slice with ends -4 on 4-wide dim yields 3 elements (start 3, stop 0 exclusive)
    raw, _ = _const_model(
        [helper.make_node("Slice", ["x", "st", "en", "ax", "sp"], ["y"])],
        [("y", "f32", [3, 3])],
        [init("x", sl), init("st", np.array([-1, -1], dtype=np.int64)),
         init("en", np.array([-4, -4], dtype=np.int64)),
         init("ax", np.array([0, 1], dtype=np.int64)),
         init("sp", np.array([-1, -1], dtype=np.int64))])
    g = IM.import_onnx(raw)
    assert g.nodes == []
    assert_close(val_array(g, "y"), sl[::-1, 3:0:-1], rtol=0, atol=0, label="Slice-neg-end4")
    # normal slice with steps vs ORT
    raw, _ = _const_model(
        [helper.make_node("Slice", ["x", "st", "en", "ax", "sp"], ["y"])],
        [("y", "f32", [2, 3, 2])],
        [init("x", np.arange(24, dtype=np.float32).reshape(2, 3, 4)),
         init("st", np.array([0, 1], dtype=np.int64)), init("en", np.array([2, 4], dtype=np.int64)),
         init("ax", np.array([0, 2], dtype=np.int64)), init("sp", np.array([1, 2], dtype=np.int64))])
    g = IM.import_onnx(raw)
    assert_close(val_array(g, "y"), ort_run(raw)["y"], rtol=0, atol=0, label="Slice-step2")

    # Gather with negative indices vs ORT
    data = np.arange(20, dtype=np.float32).reshape(4, 5)
    idx = np.array([-1, 0, 2], dtype=np.int64)
    raw, _ = _const_model([helper.make_node("Gather", ["data", "idx"], ["y"], axis=0)],
                          [("y", "f32", [3, 5])], [init("data", data), init("idx", idx)])
    g = IM.import_onnx(raw)
    assert g.nodes == []
    assert_close(val_array(g, "y"), ort_run(raw)["y"], rtol=0, atol=0, label="Gather-negative")

    # Clip inputs and Cast numeric
    cx = np.array([[-3.0, -0.4, 0.2, 2.5], [0.0, 5.0, -5.0, 1.0]], dtype=np.float32)
    raw, _ = _const_model([helper.make_node("Clip", ["x", "lo", "hi"], ["y"])], [("y", "f32", [2, 4])],
                          [init("x", cx), init("lo", np.array(-1.0, dtype=np.float32)),
                           init("hi", np.array(1.5, dtype=np.float32))])
    g = IM.import_onnx(raw)
    assert g.nodes == []
    assert_close(val_array(g, "y"), ort_run(raw)["y"], rtol=0, atol=0, label="Clip")
    raw, _ = _const_model([helper.make_node("Cast", ["x"], ["y"], to=TP["i8"])], [("y", "i8", [2, 3])],
                          [init("x", np.array([[-130.0, -1.6, 0.0], [1.4, 127.6, 300.0]], dtype=np.float32))])
    g = IM.import_onnx(raw)
    assert g.nodes == [] and g.value("y").dtype == "i8"
    assert_close(val_array(g, "y"), ort_run(raw)["y"], rtol=0, atol=0, label="Cast-i8")


def random_fold_model(raw: bytes) -> bytes:
    """Identity helper kept to make fold-vs-ORT comparisons explicit in failures."""
    return raw


@case
def test_semantics_split_concat_transpose_flatten_reshape() -> None:
    a = np.arange(6, dtype=np.float32).reshape(2, 3)
    b = (np.arange(6, dtype=np.float32).reshape(2, 3) + 10.0)
    c = np.arange(8, dtype=np.float32).reshape(2, 4) * 100.0
    c2 = np.ones((2, 2), dtype=np.float32) * 5.0
    d2 = np.ones((2, 4), dtype=np.float32) * 7.0
    nodes = [
        helper.make_node("Concat", ["a", "b"], ["cat"], axis=1),
        helper.make_node("Transpose", ["cat"], ["tr"], perm=[1, 0]),
        helper.make_node("Flatten", ["tr"], ["fl"], axis=1),
        helper.make_node("Reshape", ["fl", "sh"], ["rs"]),
        helper.make_node("Split", ["cat", "sp"], ["s0", "s1"], axis=1),
        helper.make_node("Add", ["s0", "c2"], ["a1"]),
        helper.make_node("Add", ["s1", "d2"], ["a2"]),
        helper.make_node("Squeeze", ["sq_x", "sq_ax"], ["sq"]),
        helper.make_node("Unsqueeze", ["a", "us_ax"], ["us"]),
    ]
    inits = [init("a", a), init("b", b), init("c", c), init("sh", np.array([2, 6], dtype=np.int64)),
             init("sp", np.array([2, 4], dtype=np.int64)),
             init("c2", c2), init("d2", d2),
             init("sq_x", np.arange(12, dtype=np.float32).reshape(1, 2, 1, 6)),
             init("sq_ax", np.array([0, 2], dtype=np.int64)),
             init("us_ax", np.array([0, 3], dtype=np.int64))]
    outs = [("cat", "f32", [2, 6]), ("tr", "f32", [6, 2]), ("fl", "f32", [6, 2]),
            ("rs", "f32", [2, 6]), ("s0", "f32", [2, 2]), ("s1", "f32", [2, 4]),
            ("a1", "f32", [2, 2]), ("a2", "f32", [2, 4]),
            ("sq", "f32", [2, 6]), ("us", "f32", [1, 2, 3, 1])]
    raw, _ = _const_model(nodes, outs, inits)
    g = IM.import_onnx(raw)
    assert g.nodes == [], f"expected full fold, got {[n.op for n in g.nodes]}"
    ref = ort_run(raw)
    for n in ref:
        assert_close(val_array(g, n), ref[n], rtol=0, atol=0, label=n)
    np.testing.assert_array_equal(val_array(g, "a1"), a[:, :2] + c2)
    np.testing.assert_array_equal(val_array(g, "a2"), np.concatenate([a[:, 2:], b], axis=1) + d2)
    assert val_array(g, "a1").shape == (2, 2) and val_array(g, "a2").shape == (2, 4)
    np.testing.assert_array_equal(val_array(g, "us"), a[None, :, :, None])


# ===========================================================================
# 8. Importer diagnostics
# ===========================================================================
@case
def test_import_diagnostics_control_flow_and_opsets() -> None:
    # Loop / If / Scan are outside v1 -> clear E_UNSUPPORTED_OP
    for op in ("Loop", "If", "Scan"):
        m = mk_model([helper.make_node(op, ["x"], ["y"], name=f"{op}_node")],
                     [vi("x", "f32", [2])], [vi("y", "f32", [2])])
        e = expect_error(lambda: IM.import_onnx(model_bytes(m)), "E_UNSUPPORTED_OP", contains=op)
        assert e.node == f"{op}_node" and e.op == op
        assert e.hint and "If" in e.hint  # hint lists unsupported control-flow ops
    # A real Loop carries a body GraphProto; the unsupported-op diagnostic
    # must win over generic subgraph-attribute decoding (E_ATTR_VALUE).
    body = helper.make_graph([], "loop_body", [], [])
    m = mk_model([helper.make_node("Loop", ["x"], ["y"], name="loop_with_body", body=body)],
                 [vi("x", "f32", [2])], [vi("y", "f32", [2])])
    e = expect_error(lambda: IM.import_onnx(model_bytes(m)), "E_UNSUPPORTED_OP", contains="Loop")
    assert e.node == "loop_with_body" and e.op == "Loop"
    assert e.hint and "control-flow" in e.hint and "Loop" in e.hint
    # unknown standard op
    e = expect_error(lambda: IM.import_onnx(model_bytes(mk_model(
        [helper.make_node("FooBar", ["x"], ["y"], name="fb")], [vi("x", "f32", [2])],
        [vi("y", "f32", [2])]))), "E_UNSUPPORTED_OP", contains="FooBar")
    assert e.node == "fb"
    # IR-internal fused op must never be imported from ONNX
    m = mk_model([helper.make_node("FusedPointwise", ["x"], ["y"], name="fp")],
                 [vi("x", "f32", [2])], [vi("y", "f32", [2])])
    e = expect_error(lambda: IM.import_onnx(model_bytes(m)), "E_UNSUPPORTED_OP", contains="IR-internal")
    # com.microsoft-domain ops: require the custom opset_import to be declared
    def _qladd_model(ms_ver: Optional[int]) -> Any:
        mm = mk_model(
            [helper.make_node("QLinearAdd",
                              ["x", "xs", "xz", "b", "bs", "bz", "cs", "cz"],
                              ["y"], domain="com.microsoft", name="qa")],
            [vi("x", "u8", [2, 3])], [vi("y", "u8", [2, 3])],
            [init("xs", np.array([0.5], dtype=np.float32)),
             init("xz", np.array([128], dtype=np.uint8)),
             init("b", np.array([1, 2, 3], dtype=np.uint8)),
             init("bs", np.array([0.25], dtype=np.float32)),
             init("bz", np.array([128], dtype=np.uint8)),
             init("cs", np.array([1.0], dtype=np.float32)),
             init("cz", np.array([128], dtype=np.uint8))], opset=13)
        if ms_ver is not None:
            mm.opset_import.extend([helper.make_opsetid("com.microsoft", ms_ver)])
        return mm
    expect_error(lambda: IM.import_onnx(model_bytes(_qladd_model(None))),
                 "E_UNSUPPORTED_OPSET", contains="com.microsoft")
    g_qa = IM.import_onnx(model_bytes(_qladd_model(1)))
    assert g_qa.verify() == [] and g_qa.nodes[0].domain == "com.microsoft"
    assert g_qa.nodes[0].op == "QLinearAdd" and g_qa.nodes[0].outputs == ["y"]
    assert g_qa.value("y").dtype == "u8"
    # whitelist: other ops in com.microsoft (even with the declared opset) are rejected
    m_ms = mk_model([helper.make_node("QLinearSigmoid", ["x"], ["y"],
                                      domain="com.microsoft", name="qs")],
                    [vi("x", "u8", [2])], [vi("y", "u8", [2])], opset=13)
    m_ms.opset_import.extend([helper.make_opsetid("com.microsoft", 1)])
    expect_error(lambda: IM.import_onnx(model_bytes(m_ms)), "E_UNSUPPORTED_OP",
                 contains="com.microsoft")
    # QLinearAdd in the default domain is not a standard ONNX op
    m_std = mk_model([helper.make_node("QLinearAdd", ["x"], ["y"], name="qa_std")],
                     [vi("x", "u8", [2])], [vi("y", "u8", [2])], opset=13)
    expect_error(lambda: IM.import_onnx(model_bytes(m_std)), "E_UNSUPPORTED_OP")
    # unknown custom domain
    m_foo = mk_model([helper.make_node("FooAdd", ["x"], ["y"], domain="com.example", name="fa")],
                     [vi("x", "f32", [2])], [vi("y", "f32", [2])], opset=13)
    m_foo.opset_import.extend([helper.make_opsetid("com.example", 1)])
    expect_error(lambda: IM.import_onnx(model_bytes(m_foo)), "E_UNSUPPORTED_OP",
                 contains="domain")

    # opset gates
    for opset in (12, 11, 7, 18, 19):
        m = mk_model([helper.make_node("Relu", ["x"], ["y"])], [vi("x", "f32", [2])],
                     [vi("y", "f32", [2])], opset=opset)
        expect_error(lambda: IM.import_onnx(model_bytes(m)), "E_UNSUPPORTED_OPSET", contains=str(opset))
    # model without default-domain opset
    bare = helper.make_model(helper.make_graph([helper.make_node("Relu", ["x"], ["y"])], "g",
                                               [vi("x", "f32", [2])], [vi("y", "f32", [2])]))
    bare.ClearField("opset_import")
    expect_error(lambda: IM.import_onnx(model_bytes(bare)), "E_UNSUPPORTED_OPSET")
    # conflicting duplicate default-domain opsets
    m = mk_model([helper.make_node("Relu", ["x"], ["y"])], [vi("x", "f32", [2])],
                 [vi("y", "f32", [2])], opset=17)
    dup = onnx.ModelProto()
    dup.CopyFrom(m)
    dup.opset_import.extend([helper.make_opsetid("", 13)])
    expect_error(lambda: IM.import_onnx(model_bytes(dup)), "E_MODEL_PARSE", contains="opset")
    # extra domain opset import alongside is fine
    m2 = mk_model([helper.make_node("Relu", ["x"], ["y"])], [vi("x", "f32", [2])],
                  [vi("y", "f32", [2])], opset=13)
    m2.opset_import.extend([helper.make_opsetid("ai.onnx.ml", 1)])
    assert IM.import_onnx(model_bytes(m2)).verify() == []
    # opset 13 and 17 accept standard ops
    for opset in (13, 14, 15, 16, 17):
        m = mk_model([helper.make_node("Relu", ["x"], ["y"])], [vi("x", "f32", [2])],
                     [vi("y", "f32", [2])], opset=opset)
        assert IM.import_onnx(model_bytes(m)).opset == opset


@case
def test_import_diagnostics_types_shapes_attrs() -> None:
    # unsupported ONNX elem types on graph input
    for elem, tag in ((TensorProto.BFLOAT16, "BFLOAT16"), (TensorProto.STRING, "STRING"),
                      (TensorProto.COMPLEX64, "COMPLEX64")):
        m = mk_model([helper.make_node("Identity", ["x"], ["y"])],
                     [helper.make_tensor_value_info("x", elem, [2])],
                     [vi("y", "f32", [2])])
        e = expect_error(lambda: IM.import_onnx(model_bytes(m)), "E_DTYPE")
        assert "x" in str(e)
    # int types that ARE supported pass through
    for elem, dt in ((TensorProto.INT64, "i64"), (TensorProto.INT32, "i32"),
                     (TensorProto.BOOL, "bool"), (TensorProto.UINT8, "u8")):
        m = mk_model([helper.make_node("Identity", ["x"], ["y"])],
                     [helper.make_tensor_value_info("x", elem, [3])],
                     [helper.make_tensor_value_info("y", elem, [3])])
        g = IM.import_onnx(model_bytes(m))
        assert g.value("x").dtype == dt and g.value("y").dtype == dt
    # rank / numel limits
    m = mk_model([helper.make_node("Identity", ["x"], ["y"])],
                 [vi("x", "f32", [2] * 10)], [vi("y", "f32", [2] * 10)])
    expect_error(lambda: IM.import_onnx(model_bytes(m), max_rank=8), "E_LIMIT", contains="rank")
    m = mk_model([helper.make_node("Identity", ["x"], ["y"])],
                 [vi("x", "f32", [3, 3])], [vi("y", "f32", [3, 3])])
    expect_error(lambda: IM.import_onnx(model_bytes(m), max_numel=8), "E_LIMIT", contains="numel")

    # declared output mismatches
    e = expect_error(lambda: IM.import_onnx(model_bytes(mk_model(
        [helper.make_node("Relu", ["x"], ["y"])], [vi("x", "f32", [2, 3])],
        [vi("y", "f32", [2, 4])]))), "E_SHAPE_INFER", contains="graph output")
    assert "'y'" in str(e)
    e = expect_error(lambda: IM.import_onnx(model_bytes(mk_model(
        [helper.make_node("Relu", ["x"], ["y"])], [vi("x", "f32", [2, 3])],
        [vi("y", "f16", [2, 3])]))), "E_DTYPE", contains="graph output")
    assert "'y'" in str(e)
    # symbolic output dims with matching rank are accepted (inferred static shape wins)
    gsym = IM.import_onnx(model_bytes(mk_model(
        [helper.make_node("Relu", ["x"], ["y"])], [vi("x", "f32", [2, 3])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, ["N", 3])])))
    assert gsym.value("y").shape == (2, 3)
    # undeclared output
    expect_error(lambda: IM.import_onnx(model_bytes(mk_model(
        [helper.make_node("Relu", ["x"], ["y"])], [vi("x", "f32", [2, 3])],
        [vi("z", "f32", [2, 3])]))), "E_SSA", contains="z")
    # no outputs at all
    expect_error(lambda: IM.import_onnx(model_bytes(mk_model(
        [helper.make_node("Relu", ["x"], ["y"])], [vi("x", "f32", [2, 3])], []))),
        "E_GRAPH", contains="output")
    # duplicate output name
    expect_error(lambda: IM.import_onnx(model_bytes(mk_model(
        [helper.make_node("Relu", ["x"], ["y"])], [vi("x", "f32", [2])],
        [vi("y", "f32", [2]), vi("y", "f32", [2])]))), ("E_SSA", "E_GRAPH", "E_MODEL_PARSE"))
    # input with no uses / initializer unused: allowed
    g = IM.import_onnx(model_bytes(mk_model(
        [helper.make_node("Relu", ["x"], ["y"])],
        [vi("x", "f32", [2]), vi("unused", "f32", [5])], [vi("y", "f32", [2])],
        [init("extra", np.zeros((1,), dtype=np.float32))])))
    assert g.verify() == []

    # required input missing -> structured error
    expect_error(lambda: IM.import_onnx(model_bytes(mk_model(
        [helper.make_node("Add", ["x"], ["y"])], [vi("x", "f32", [2])],
        [vi("y", "f32", [2])]))), "E_GRAPH", contains="Add")
    expect_error(lambda: IM.import_onnx(model_bytes(mk_model(
        [helper.make_node("Reshape", ["x"], ["y"])], [vi("x", "f32", [2])],
        [vi("y", "f32", [2])]))), "E_GRAPH", contains="Reshape")
    # node referencing an undefined tensor
    expect_error(lambda: IM.import_onnx(model_bytes(mk_model(
        [helper.make_node("Relu", ["missing"], ["y"])], [vi("x", "f32", [2])],
        [vi("y", "f32", [2])]))), ("E_SSA", "E_GRAPH"))
    # unsupported attribute + hint
    e = expect_error(lambda: IM.import_onnx(model_bytes(mk_model(
        [helper.make_node("Relu", ["x"], ["y"], alpha=0.1, name="badrelu")],
        [vi("x", "f32", [2])], [vi("y", "f32", [2])]))), "E_ATTR_VALUE", contains="alpha")
    assert e.node == "badrelu" and e.op == "Relu" and "Relu" in (e.hint or "")
    # wrong attribute type
    expect_error(lambda: IM.import_onnx(model_bytes(mk_model(
        [helper.make_node("Transpose", ["x"], ["y"], perm=[0.5, 1])],
        [vi("x", "f32", [2, 3])], [vi("y", "f32", [3, 2])]))),
        ("E_ATTR_VALUE", "E_DTYPE"))
    # node with empty outputs
    expect_error(lambda: IM.import_onnx(model_bytes(mk_model(
        [helper.make_node("Relu", ["x"], [])], [vi("x", "f32", [2])],
        [vi("y", "f32", [2])]))), ("E_GRAPH", "E_SSA"))


@case
def test_import_source_errors() -> None:
    expect_error(lambda: IM.import_onnx(b""), "E_MODEL_PARSE", contains="empty")
    expect_error(lambda: IM.import_onnx(b"\x08\xff\xff\xff\xff\xff\xff\xff\xff\xff"), "E_MODEL_PARSE")
    with tempfile.TemporaryDirectory() as td:
        missing = os.path.join(td, "nope.onnx")
        expect_error(lambda: IM.import_onnx(missing), "E_MODEL_PARSE", contains="cannot read")
        garbage = os.path.join(td, "garbage.onnx")
        Path(garbage).write_bytes(b"this is not a protobuf model")
        expect_error(lambda: IM.import_onnx(garbage), "E_MODEL_PARSE")
        # valid file path and ModelProto both accepted
        m = mk_model([helper.make_node("Relu", ["x"], ["y"])], [vi("x", "f32", [2])],
                     [vi("y", "f32", [2])])
        good = os.path.join(td, "good.onnx")
        Path(good).write_bytes(model_bytes(m))
        gp = IM.import_onnx(good)
        gb = IM.import_onnx(model_bytes(m))
        go = IM.import_onnx(m)
        def strip_source(g: "IR.Graph") -> Dict[str, Any]:
            d = json.loads(g.to_json())
            d["metadata"].pop("source", None)
            return d
        assert strip_source(gp) == strip_source(gb) == strip_source(go)
        assert gp.metadata["source"]["kind"] == "file"
        assert gp.metadata["source"]["path"] == good
        assert gp.metadata["source"]["bytes_sha256"] == gb.metadata["source"]["bytes_sha256"]
        assert gb.metadata["source"]["kind"] == "bytes"
        assert "path" not in gb.metadata["source"]
        assert go.metadata["source"]["kind"] == "model"
        assert "path" not in go.metadata["source"]
    # bad import options
    expect_error(lambda: IM.import_onnx(m, fold_max_elems=-1), "E_LIMIT")
    expect_error(lambda: IM.import_onnx(m, max_rank=0), "E_LIMIT")
    expect_error(lambda: IM.import_onnx(m, shape={"x": [1, 2]}), ("E_SHAPE_INFER", "E_DYNAMIC_SHAPE"))
    expect_error(lambda: IM.import_onnx(m, shape="not a shape spec"), ("E_SHAPE_INFER", "E_MODEL_PARSE", "E_GRAPH"))


# ===========================================================================
# 9. Lowerability gate + legacy bridge
# ===========================================================================
@case
def test_lowerable_gate_and_legacy_bridge() -> None:
    # Add f16 constant branch: fully lowerable by the legacy P0 frontend
    b = np.ones((1, 16), dtype=np.float16) * 0.5
    raw_add = model_bytes(mk_model(
        [helper.make_node("Add", ["x", "b"], ["y"], name="add")],
        [vi("x", "f16", [1, 16])], [vi("y", "f16", [1, 16])], [init("b", b)]))
    g_add = IM.import_onnx(raw_add)
    assert IM.lowerable_diagnostics(g_add) == []
    assert IM.assert_lowerable(g_add) is None
    legacy = IM.to_legacy_ir(g_add, onnx_source=raw_add)
    assert isinstance(legacy, dict) and set(legacy) >= {"inputs", "nodes", "outputs"}
    assert isinstance(legacy["nodes"], list) and len(legacy["nodes"]) >= 1
    ops = [str(nd.get("op", "")).lower() for nd in legacy["nodes"]]
    assert any("add" in o for o in ops), f"legacy nodes missing add: {ops}"
    assert legacy["outputs"], f"legacy outputs empty: {legacy}"

    # Conv f16 C=16 lowers via legacy
    rng = np.random.default_rng(5)
    raw_conv = model_bytes(mk_model(
        [helper.make_node("Conv", ["x", "w"], ["y"], pads=[1, 1, 1, 1], name="conv")],
        [vi("x", "f16", [1, 16, 8, 8]), vi("w", "f16", [16, 16, 3, 3])],
        [vi("y", "f16", [1, 16, 8, 8])],
        [init("w", rng.standard_normal((16, 16, 3, 3)).astype(np.float16))]))
    g_conv = IM.import_onnx(raw_conv)
    assert IM.lowerable_diagnostics(g_conv) == []
    legacy_conv = IM.to_legacy_ir(g_conv, onnx_source=raw_conv)
    assert any(str(nd.get("op", "")).lower() == "conv" for nd in legacy_conv["nodes"])

    # Non-lowerable op (Softmax) in the middle of a graph
    raw_sm = model_bytes(mk_model(
        [helper.make_node("Relu", ["x"], ["h"], name="pre"), helper.make_node("Softmax", ["h"], ["y"], name="sm")],
        [vi("x", "f32", [1, 16])], [vi("y", "f32", [1, 16])]))
    g_sm = IM.import_onnx(raw_sm)
    diags = IM.lowerable_diagnostics(g_sm)
    assert [d.code for d in diags] == ["E_LOWERING"]
    assert diags[0].op == "Softmax" and diags[0].node == "sm"
    try:
        IM.assert_lowerable(g_sm)
        raise AssertionError("assert_lowerable should have raised")
    except IR.XmnpuError as exc:
        assert exc.code == "E_LOWERING" and "Softmax" in str(exc)
        assert exc.diagnostics and exc.diagnostics[0].code == "E_LOWERING"
    expect_error(lambda: IM.to_legacy_ir(g_sm, onnx_source=raw_sm), "E_LOWERING", contains="Softmax")
    # bytes-imported graph has no source path: needs onnx_source explicitly
    expect_error(lambda: IM.to_legacy_ir(g_add), "E_LOWERING", contains="onnx_source")
    # legacy frontend-specific rejection (C=1 Conv) is reported as E_LOWERING
    raw_c1 = model_bytes(mk_model(
        [helper.make_node("Conv", ["x", "w"], ["y"], pads=[0, 0, 0, 0], name="c1")],
        [vi("x", "f16", [1, 1, 8, 8]), vi("w", "f16", [1, 1, 3, 3])],
        [vi("y", "f16", [1, 1, 6, 6])],
        [init("w", np.ones((1, 1, 3, 3), dtype=np.float16))]))
    g_c1 = IM.import_onnx(raw_c1)  # IR v2 accepts C=1
    assert g_c1.verify() == []
    e = expect_error(lambda: IM.to_legacy_ir(g_c1, onnx_source=raw_c1), "E_LOWERING")
    assert "legacy" in str(e).lower()
    assert "C=1" in str(e) or "conv" in str(e).lower()


@case
def test_import_metadata_json_determinism() -> None:
    rng = np.random.default_rng(3)
    nodes = [
        helper.make_node("Conv", ["x", "w"], ["c"], pads=[1, 1, 1, 1], name="Conv_0"),
        helper.make_node("Relu", ["c"], ["r"], name="Relu_0"),
        helper.make_node("GlobalAveragePool", ["r"], ["g"], name="GAP"),
        helper.make_node("Flatten", ["g"], ["f"], axis=1),
        helper.make_node("Gemm", ["f", "gemm_w", "gemm_b"], ["logits"], transB=1, name="Gemm"),
    ]
    inits = [init("w", rng.standard_normal((4, 3, 3, 3)).astype(np.float32)),
             init("gemm_w", rng.standard_normal((5, 4)).astype(np.float32)),
             init("gemm_b", rng.standard_normal((5,)).astype(np.float32))]
    m = mk_model(nodes, [vi("x", "f32", [1, 3, 8, 8])], [vi("logits", "f32", [1, 5])], inits)
    raw = model_bytes(m)
    g1 = IM.import_onnx(raw)
    g2 = IM.import_onnx(raw)
    assert g1.verify() == []
    assert g1.to_json() == g2.to_json()  # deterministic for identical source bytes
    jm = json.loads(IM.import_onnx(m).to_json())
    j1 = json.loads(g1.to_json())
    jm["metadata"].pop("source", None)
    j1["metadata"].pop("source", None)
    assert j1 == jm  # ModelProto and bytes inputs produce the same graph
    assert [n.name for n in g1.nodes] == ["Conv_0", "Relu_0", "GAP", "Flatten_3", "Gemm"]
    assert g1.metadata["inputs"][0]["name"] == "x"
    assert g1.metadata["outputs"][0]["name"] == "logits"
    assert g1.metadata["seed"] == 0 and IM.import_onnx(raw, seed=7).metadata["seed"] == 7
    fold = fold_stats(g1)
    assert set(fold) >= {"folded_nodes", "skipped_disabled", "skipped_size", "skipped_unsafe"}
    # full JSON round-trip after importer
    g3 = IR.Graph.from_json(g1.to_json())
    assert g3.verify() == [] and g3.to_json() == g1.to_json()
    # Graph summary helper exists and does not crash
    if hasattr(g1, "summary"):
        s = g1.summary()
        assert isinstance(s, dict) and s["num_nodes"] == len(g1.nodes) and "ops" in s


# ===========================================================================
# 9b. int8 quantization ops and the com.microsoft domain
# ===========================================================================
def _ms_model(nodes: Sequence[Any], inputs: Sequence[Any], outputs: Sequence[Any],
              initializers: Sequence[Any] = (), opset: int = 13, ms_opset: int = 1) -> Any:
    m = mk_model(nodes, inputs, outputs, initializers, opset=opset)
    m.opset_import.extend([helper.make_opsetid("com.microsoft", ms_opset)])
    return m


def _ref_eval(model: Any, feeds: Optional[Dict[str, np.ndarray]] = None) -> List[np.ndarray]:
    from onnx.reference import ReferenceEvaluator
    return ReferenceEvaluator(model).run(None, feeds or {})


def _set_init(model: Any, name: str, tensor: Any) -> None:
    names = [t.name for t in model.graph.initializer]
    idx = names.index(name)
    del model.graph.initializer[idx]
    model.graph.initializer.insert(idx, tensor)


def _qlm_model(a: np.ndarray, b: np.ndarray, a_dt: str, b_dt: str, y_dt: str,
               a_sc: Any, a_zp: Any, b_sc: Any, b_zp: Any,
               y_sc: Any = 0.05, y_zp: Any = 128, out_shape: Any = None,
               inputs: bool = False) -> Any:
    npa = IR.numpy_dtype(a_dt)
    npb = IR.numpy_dtype(b_dt)
    npy = IR.numpy_dtype(y_dt)
    inits = [
        init("a_s", np.asarray(a_sc, dtype=np.float32)),
        init("a_z", np.asarray(a_zp, dtype=npa)),
        init("b_s", np.asarray(b_sc, dtype=np.float32)),
        init("b_z", np.asarray(b_zp, dtype=npb)),
        init("y_s", np.asarray(y_sc, dtype=np.float32)),
        init("y_z", np.asarray(y_zp, dtype=npy)),
    ]
    graph_inputs: List[Any] = []
    if inputs:
        graph_inputs = [vi("A", a_dt, list(a.shape)), vi("B", b_dt, list(b.shape))]
    else:
        inits = [init("A", a.astype(npa)), init("B", b.astype(npb))] + inits
    if out_shape is None:
        batch = np.broadcast_shapes(a.shape[:-2] if a.ndim > 2 else (),
                                    b.shape[:-2] if b.ndim > 2 else ())
        dims = list(batch)
        if a.ndim != 1:
            dims.append(int(a.shape[-2]))
        if b.ndim != 1:
            dims.append(int(b.shape[-1]))
        out_shape = tuple(dims) if dims else (1,)
    node = helper.make_node("QLinearMatMul",
                            ["A", "a_s", "a_z", "B", "b_s", "b_z", "y_s", "y_z"],
                            ["Y"], name="qlm")
    return mk_model([node], graph_inputs, [vi("Y", y_dt, list(out_shape))], inits, opset=13)


@case
def test_import_qlinear_matmul_semantics() -> None:
    rng = np.random.default_rng(1101)
    a_u8 = rng.integers(0, 256, size=(2, 3), dtype=np.uint8)
    b_u8 = rng.integers(0, 256, size=(3, 4), dtype=np.uint8)

    # scalar scales/zero-points: fold == ONNX ReferenceEvaluator
    m = _qlm_model(a_u8, b_u8, "u8", "u8", "u8", 0.04, 128, 0.06, 127)
    g = IM.import_onnx(model_bytes(m))
    assert g.verify() == []
    ref = _ref_eval(m)[0]
    out = val_array(g, "Y")
    assert out.dtype == np.uint8 and out.shape == (2, 4)
    np.testing.assert_array_equal(out, ref)
    # the folded node must be gone (single constant output)
    assert g.nodes == []

    # per-row a (M,1) and per-column b (1,N) quantization parameters
    m2 = _qlm_model(a_u8, b_u8, "u8", "u8", "u8",
                    np.array([[0.04], [0.07]], dtype=np.float32), np.array([[128], [120]], dtype=np.uint8),
                    np.array([[0.05, 0.06, 0.04, 0.08]], dtype=np.float32),
                    np.array([[127, 125, 130, 128]], dtype=np.uint8), y_sc=0.05, y_zp=128)
    g2 = IM.import_onnx(model_bytes(m2))
    assert g2.verify() == []
    np.testing.assert_array_equal(val_array(g2, "Y"), _ref_eval(m2)[0])

    # int8 signed path + 1-D vector inputs (A [K], B [K,N])
    a_i8 = rng.integers(-128, 128, size=(3,), dtype=np.int8)
    b_i8 = rng.integers(-128, 128, size=(3, 4), dtype=np.int8)
    m3b = _qlm_model(a_i8, b_i8, "i8", "i8", "i8", 0.03, -5, 0.05, 7, y_sc=0.04, y_zp=-9,
                     out_shape=None)
    g3 = IM.import_onnx(model_bytes(m3b))
    assert g3.verify() == []
    assert g3.metadata["outputs"][0]["shape"] == [4]
    np.testing.assert_array_equal(val_array(g3, "Y"), _ref_eval(m3b)[0])

    # mismatch between a_scale and a_zero_point shapes
    m_bad = _qlm_model(a_u8, b_u8, "u8", "u8", "u8",
                       np.array([[0.04], [0.07]], dtype=np.float32), 128,
                       np.array([[0.05, 0.06, 0.04, 0.08]], dtype=np.float32),
                       np.array([[127, 125, 130, 128]], dtype=np.uint8))
    expect_error(lambda: IM.import_onnx(model_bytes(m_bad)), "E_SHAPE_INFER", contains="a_scale shape")


@case
def test_import_qlinear_matmul_diagnostics() -> None:
    a = np.arange(6, dtype=np.uint8).reshape(2, 3)
    b = np.arange(12, dtype=np.uint8).reshape(3, 4)
    # A not int8/uint8
    node = helper.make_node("QLinearMatMul",
                            ["A", "a_s", "a_z", "B", "b_s", "b_z", "y_s", "y_z"], ["Y"], name="qlm")
    mm = mk_model([node], [vi("A", "f32", [2, 3])], [vi("Y", "u8", [2, 4])],
                  [init("a_s", np.array(0.04, np.float32)), init("a_z", np.array(128, np.uint8)),
                   init("B", b), init("b_s", np.array(0.06, np.float32)),
                   init("b_z", np.array(127, np.uint8)), init("y_s", np.array(0.05, np.float32)),
                   init("y_z", np.array(128, np.uint8))], opset=13)
    expect_error(lambda: IM.import_onnx(model_bytes(mm)), "E_DTYPE", contains="A")
    # scale must be float32
    m = _qlm_model(a, b, "u8", "u8", "u8", 0.04, 128, 0.06, 127)
    _set_init(m, "a_s", numpy_helper.from_array(np.array([0.04], dtype=np.float16), "a_s"))
    expect_error(lambda: IM.import_onnx(model_bytes(m)), "E_DTYPE", contains="a_scale")
    # zero point dtype must match A/B dtype
    m = _qlm_model(a, b, "u8", "u8", "u8", 0.04, 128, 0.06, 127)
    _set_init(m, "a_z", numpy_helper.from_array(np.array([-1], dtype=np.int8), "a_z"))
    expect_error(lambda: IM.import_onnx(model_bytes(m)), "E_DTYPE", contains="a_zero_point")
    # non-constant scale -> E_DYNAMIC_SHAPE
    m = _qlm_model(a, b, "u8", "u8", "u8", 0.04, 128, 0.06, 127, inputs=True)
    idx = [t.name for t in m.graph.initializer].index("a_s")
    del m.graph.initializer[idx]
    m.graph.input.append(vi("a_s_dyn", "f32", [1]))
    m.graph.node[0].input[1] = "a_s_dyn"
    expect_error(lambda: IM.import_onnx(model_bytes(m)), "E_DYNAMIC_SHAPE", contains="a_scale")
    # y_scale must be scalar or 1-element tensor
    m = _qlm_model(a, b, "u8", "u8", "u8", 0.04, 128, 0.06, 127)
    _set_init(m, "y_s", numpy_helper.from_array(np.array([[0.05, 0.05]], dtype=np.float32), "y_s"))
    expect_error(lambda: IM.import_onnx(model_bytes(m)), "E_SHAPE_INFER", contains="y_scale")
    # inner dimension mismatch
    m = _qlm_model(a, np.arange(8, dtype=np.uint8).reshape(2, 4), "u8", "u8", "u8",
                   0.04, 128, 0.06, 127)
    expect_error(lambda: IM.import_onnx(model_bytes(m)), "E_SHAPE_INFER", contains="inner")
    # declared output dtype/shape mismatch is caught by graph output validation
    m = _qlm_model(a, b, "u8", "u8", "u8", 0.04, 128, 0.06, 127)
    m.graph.output[0].type.tensor_type.elem_type = onnx.TensorProto.INT8
    expect_error(lambda: IM.import_onnx(model_bytes(m)), "E_DTYPE")
    # non-positive scale
    m = _qlm_model(a, b, "u8", "u8", "u8", 0.0, 128, 0.06, 127)
    expect_error(lambda: IM.import_onnx(model_bytes(m)), "E_ATTR_VALUE", contains="a_scale")


@case
def test_import_qlinear_add_semantics() -> None:
    a = np.array([[1, 3, 200, 10], [255, 0, 128, 7]], dtype=np.uint8)
    b = np.array([[10, 15, 100, 20]], dtype=np.uint8)  # broadcast over rows
    inits = [
        init("A", a), init("A_s", np.array(0.02, np.float32)),
        init("A_z", np.array(128, np.uint8)),
        init("B", b), init("B_s", np.array(0.02, np.float32)),
        init("B_z", np.array(120, np.uint8)),
        init("C_s", np.array(0.02, np.float32)),
        init("C_z", np.array(128, np.uint8)),
    ]
    node = helper.make_node("QLinearAdd", ["A", "A_s", "A_z", "B", "B_s", "B_z", "C_s", "C_z"],
                            ["Y"], domain="com.microsoft", name="qa")
    m = _ms_model([node], [], [vi("Y", "u8", [2, 4])], inits)
    g = IM.import_onnx(model_bytes(m))
    assert g.verify() == [] and g.nodes == []
    out = val_array(g, "Y")
    ref = ort_run(m)["Y"]
    np.testing.assert_array_equal(out, ref)
    # expected values from the ORT 1.32 probe: rounding includes C_zero_point
    np.testing.assert_array_equal(out, np.array([[0, 0, 180, 0], [145, 0, 108, 0]], dtype=np.uint8))

    # tie rounding case (0.5 rounds to even) matches ORT
    a2 = np.array([[1, 2, 3, 4]], dtype=np.uint8)
    b2 = np.array([[0, 0, 0, 0]], dtype=np.uint8)
    inits2 = [
        init("A", a2), init("A_s", np.array(0.5, np.float32)),
        init("A_z", np.array(0, np.uint8)),
        init("B", b2), init("B_s", np.array(0.5, np.float32)),
        init("B_z", np.array(0, np.uint8)),
        init("C_s", np.array(1.0, np.float32)),
        init("C_z", np.array(128, np.uint8)),
    ]
    # A_q = [0.5, 1, 1.5, 2], B_q = 0 -> rint([0.5, 1, 1.5, 2]) = [0, 1, 2, 2] (ties to even)
    m2 = _ms_model([helper.make_node("QLinearAdd",
                                     ["A", "A_s", "A_z", "B", "B_s", "B_z", "C_s", "C_z"],
                                     ["Y"], domain="com.microsoft", name="qa2")],
                   [], [vi("Y", "u8", [1, 4])], inits2)
    g2 = IM.import_onnx(model_bytes(m2))
    np.testing.assert_array_equal(val_array(g2, "Y"), ort_run(m2)["Y"])

    # non-folded path keeps the node, domain, and broadcast shape
    m3 = _ms_model([helper.make_node("QLinearAdd",
                                     ["A", "A_s", "A_z", "B", "B_s", "B_z", "C_s", "C_z"],
                                     ["Y"], domain="com.microsoft", name="qa3")],
                   [vi("A", "u8", [2, 4])], [vi("Y", "u8", [2, 4])], inits)
    g3 = IM.import_onnx(model_bytes(m3), fold_constants=False)
    assert g3.verify() == [] and len(g3.nodes) == 1
    assert g3.nodes[0].domain == "com.microsoft" and g3.nodes[0].op == "QLinearAdd"
    assert g3.value("Y").shape == (2, 4) and g3.value("Y").dtype == "u8"


@case
def test_import_qlinear_add_and_gap_diagnostics() -> None:
    a = np.zeros((2, 4), dtype=np.uint8)
    b = np.zeros((1, 4), dtype=np.uint8)
    base = [
        init("A", a), init("A_s", np.array(0.02, np.float32)),
        init("A_z", np.array(128, np.uint8)),
        init("B", b), init("B_s", np.array(0.02, np.float32)),
        init("B_z", np.array(128, np.uint8)),
        init("C_s", np.array(0.02, np.float32)),
        init("C_z", np.array(128, np.uint8)),
    ]
    names = ["A", "A_s", "A_z", "B", "B_s", "B_z", "C_s", "C_z"]

    def ql_add(initializers: Any = None, out_shape: Any = (2, 4), out_dtype: str = "u8",
               domain: str = "com.microsoft", extra: Any = None) -> Any:
        node = helper.make_node("QLinearAdd", names, ["Y"], domain=domain, name="qa")
        inits = base if initializers is None else initializers
        outs = [vi("Y", out_dtype, list(out_shape))]
        if extra:
            inits = inits + extra
        return _ms_model([node], [], outs, inits)

    # incompatible broadcast shapes
    bad_b = [init("B", np.zeros((3, 4), dtype=np.uint8))] + base[4:]
    expect_error(lambda: IM.import_onnx(model_bytes(
        ql_add(base[:3] + bad_b))), "E_SHAPE_INFER", contains="broadcast")
    # scale must be float32 and > 0
    inits = list(base)
    inits[1] = init("A_s", np.array(0.02, np.float16))
    expect_error(lambda: IM.import_onnx(model_bytes(ql_add(inits))), "E_DTYPE", contains="A_scale")
    inits = list(base)
    inits[6] = init("C_s", np.array(-1.0, np.float32))
    expect_error(lambda: IM.import_onnx(model_bytes(ql_add(inits))), "E_ATTR_VALUE")
    # zero point must be int8/uint8 and match the operand dtype
    inits = list(base)
    inits[2] = init("A_z", np.array(1, np.int8))
    expect_error(lambda: IM.import_onnx(model_bytes(ql_add(inits))), "E_DTYPE", contains="A_zero_point")
    inits = list(base)
    inits[7] = init("C_z", np.array(128, np.float32))
    expect_error(lambda: IM.import_onnx(model_bytes(ql_add(inits))), "E_DTYPE", contains="C_zero_point")
    # non-constant C_scale
    node = helper.make_node("QLinearAdd",
                            ["A", "A_s", "A_z", "B", "B_s", "B_z", "C_s_dyn", "C_z"], ["Y"],
                            domain="com.microsoft", name="qa")
    m = _ms_model([node], [vi("C_s_dyn", "f32", [])], [vi("Y", "u8", [2, 4])],
                  [t for t in base if t.name != "C_s"])
    expect_error(lambda: IM.import_onnx(model_bytes(m)), "E_DYNAMIC_SHAPE", contains="C_scale")

    # ---- QLinearGlobalAveragePool ----
    x = np.random.default_rng(11).integers(0, 256, size=(2, 3, 4, 4), dtype=np.uint8)
    u8 = np.uint8
    good_aux = [init("xs", np.array(0.02, np.float32)), init("xz", np.array(128, u8)),
                init("ys", np.array(0.05, np.float32)), init("yz", np.array(100, u8))]

    def qgap(x_arr: Any, cl: int = 0, x_dt: str = "u8", y_dt: str = "u8",
             x_init: bool = False, aux: Any = None, out_shape: Any = None,
             in_shape: Any = None) -> Any:
        node = helper.make_node("QLinearGlobalAveragePool", ["X", "xs", "xz", "ys", "yz"],
                                ["Y"], domain="com.microsoft", name="qg", channels_last=cl)
        ins = [] if x_init else [vi("X", x_dt, list(in_shape if in_shape is not None else x_arr.shape))]
        inits = ([init("X", x_arr)] if x_init else []) + (good_aux if aux is None else aux)
        if out_shape is None:
            if cl == 0:
                sh = in_shape if in_shape is not None else x_arr.shape
                out_shape = list(sh[:2]) + [1] * (len(sh) - 2)
            else:
                out_shape = [x_arr.shape[0], 1, 1, x_arr.shape[3]]
        return _ms_model([node], ins, [vi("Y", y_dt, list(out_shape))], inits)

    m_qg = qgap(x)
    g0 = IM.import_onnx(model_bytes(m_qg), fold_constants=False)
    assert g0.verify() == [] and g0.nodes[0].domain == "com.microsoft"
    assert g0.nodes[0].attrs == {"channels_last": 0}
    assert g0.value("Y").shape == (2, 3, 1, 1) and g0.value("Y").dtype == "u8"

    m_fold = qgap(x, x_init=True)
    g_fold = IM.import_onnx(model_bytes(m_fold))
    assert g_fold.verify() == [] and g_fold.nodes == []
    np.testing.assert_array_equal(val_array(g_fold, "Y"), ort_run(m_fold)["Y"])

    # channels_last=1 (rank-4 NHWC)
    x_nhwc = np.random.default_rng(13).integers(0, 256, size=(2, 4, 4, 3), dtype=np.uint8)
    m_cl = qgap(x_nhwc, cl=1, x_init=True)
    g_cl = IM.import_onnx(model_bytes(m_cl))
    assert g_cl.verify() == []
    np.testing.assert_array_equal(val_array(g_cl, "Y"), ort_run(m_cl)["Y"])

    # diagnostics
    x3 = np.zeros((1, 2, 3), dtype=np.uint8)
    expect_error(lambda: IM.import_onnx(model_bytes(qgap(x3, cl=1, out_shape=[1, 1, 3]))),
                 "E_UNSUPPORTED_OP",
                 contains="channels_last")
    aux_bad = [init("xs", np.array(0.02, np.float32)), init("xz", np.array(128, u8)),
               init("ys", np.array(0.05, np.float32)),
               init("yz", np.array([100, 101, 102], u8))]
    expect_error(lambda: IM.import_onnx(model_bytes(qgap(x, aux=aux_bad))),
                 "E_SHAPE_INFER", contains="y_zero_point")
    aux_bad = [init("xs", np.array(0.02, np.float32)), init("xz", np.array(128, np.int32)),
               init("ys", np.array(0.05, np.float32)), init("yz", np.array(100, u8))]
    expect_error(lambda: IM.import_onnx(model_bytes(qgap(x, aux=aux_bad))),
                 "E_DTYPE", contains="x_zero_point")
    aux_bad = [init("xs", np.array(0.02, np.float32)), init("xz", np.array(128, u8)),
               init("ys", np.array([0.05, 0.06, 0.07], np.float32)),
               init("yz", np.array(100, u8))]
    expect_error(lambda: IM.import_onnx(model_bytes(qgap(x, aux=aux_bad))),
                 "E_SHAPE_INFER", contains="y_scale")
    expect_error(lambda: IM.import_onnx(model_bytes(qgap(x.astype(np.float32), x_dt="f32"))),
                 "E_DTYPE", contains="X")
    # rank-2 and rank-6 inputs are rejected
    x2 = np.zeros((3, 4), dtype=np.uint8)
    expect_error(lambda: IM.import_onnx(model_bytes(qgap(x2, out_shape=[3, 4]))),
                 "E_UNSUPPORTED_OP", contains="rank")
    x6 = np.zeros((1, 2, 2, 2, 2, 2), dtype=np.uint8)
    expect_error(lambda: IM.import_onnx(model_bytes(qgap(x6, out_shape=[1, 2, 1, 1, 1, 1]))),
                 "E_UNSUPPORTED_OP", contains="rank")


@case
def test_import_maxpool_int8_and_ir_domain_verify() -> None:
    # MaxPool preserves int8/uint8 dtype and folds constants value-wise
    x = np.arange(16, dtype=np.uint8).reshape(1, 1, 4, 4)
    node = helper.make_node("MaxPool", ["X"], ["Y"], kernel_shape=[2, 2], strides=[2, 2])
    m = mk_model([node], [], [vi("Y", "u8", [1, 1, 2, 2])], [init("X", x)], opset=13)
    g = IM.import_onnx(model_bytes(m))
    assert g.verify() == []
    assert g.value("Y").dtype == "u8" and g.value("Y").shape == (1, 1, 2, 2)
    np.testing.assert_array_equal(val_array(g, "Y"),
                                  np.array([[[[5, 7], [13, 15]]]], dtype=np.uint8))
    # AveragePool is still float-only
    node = helper.make_node("AveragePool", ["X"], ["Y"], kernel_shape=[2, 2])
    m = mk_model([node], [vi("X", "u8", [1, 1, 4, 4])], [vi("Y", "u8", [1, 1, 3, 3])], opset=13)
    expect_error(lambda: IM.import_onnx(model_bytes(m)), "E_DTYPE", contains="AveragePool")

    # IR-level domain validation: Node.domain + Graph.verify()
    g = IR.Graph(name="domain_manual")
    g.add_input("a", "u8", (2,))
    for nm, dt, sh, val in (("a_s", "f32", (1,), np.array([0.5], np.float32)),
                            ("a_z", "u8", (1,), np.array([128], np.uint8)),
                            ("b", "u8", (2,), None), ("b_s", "f32", (1,), np.array([0.5], np.float32)),
                            ("b_z", "u8", (1,), np.array([128], np.uint8)),
                            ("c_s", "f32", (1,), np.array([1.0], np.float32)),
                            ("c_z", "u8", (1,), np.array([128], np.uint8))):
        if val is None:
            g.add_input(nm, dt, sh)
        else:
            g.add_const(nm, dt, sh, val)
    g.add_value("y", "u8", (2,))
    nd = g.add_node("QLinearAdd", ["a", "a_s", "a_z", "b", "b_s", "b_z", "c_s", "c_z"],
                    ["y"], name="qa", domain=IR.COM_MICROSOFT_DOMAIN)
    g.add_output("y")
    assert g.verify() == [] and nd.domain == IR.COM_MICROSOFT_DOMAIN
    # QLinearAdd is only legal in the com.microsoft domain
    nd.domain = ""
    assert [d.code for d in g.verify()] == ["E_UNSUPPORTED_OP"]
    nd.domain = "com.example"
    assert [d.code for d in g.verify()] == ["E_UNSUPPORTED_OP"]
    nd.domain = IR.COM_MICROSOFT_DOMAIN
    assert g.verify() == []
    # QLinearGlobalAveragePool allowed; other ops in com.microsoft are not
    g2 = IR.Graph(name="domain_manual2")
    g2.add_input("x", "u8", (2, 2, 2, 2))
    for nm, dt, val in (("xs", "f32", np.array(0.5, np.float32)),
                        ("xz", "u8", np.array(128, np.uint8)),
                        ("ys", "f32", np.array(0.5, np.float32)),
                        ("yz", "u8", np.array(128, np.uint8))):
        g2.add_const(nm, dt, (), val)
    g2.add_value("y", "u8", (2, 2, 1, 1))
    g2.add_node("QLinearGlobalAveragePool", ["x", "xs", "xz", "ys", "yz"], ["y"],
                name="qg", domain=IR.COM_MICROSOFT_DOMAIN)
    g2.add_output("y")
    assert g2.verify() == []
    g2.nodes[0].op = "Relu"
    assert [d.code for d in g2.verify()] == ["E_UNSUPPORTED_OP"]
    # FusedPointwise is IR-internal and must not be lowered in P0
    g3 = IR.Graph(name="fused")
    g3.add_input("x", "f32", (2,))
    g3.add_value("y", "f32", (2,))
    g3.add_node("FusedPointwise", ["x"], ["y"])
    g3.add_output("y")
    assert g3.verify() == []
    assert "FusedPointwise" in IR.IR_OPS and IR.op_is_lowerable("FusedPointwise") is False
    expect_error(lambda: IM.import_onnx(model_bytes(mk_model(
        [helper.make_node("FusedPointwise", ["x"], ["y"], name="fp")],
        [vi("x", "f32", [2])], [vi("y", "f32", [2])]))),
        "E_UNSUPPORTED_OP", contains="IR-internal")


# ===========================================================================
# 10. Real models in models/prepared
# ===========================================================================
PREPARED_EXPECT_OK = [
    "candy", "densenet121", "efficientnet_lite4", "emotion_ferplus", "googlenet",
    "inceptionv1", "mnist", "mobilenetv2", "mobilenetv2_int8", "resnet18_v2", "shufflenetv2",
    "shufflenetv2_int8",
    "squeezenet11", "super_resolution", "tinyyolov2", "ultraface_rfb320",
]


@case
def test_real_models_prepared() -> None:
    d = ROOT / "models" / "prepared"
    if not d.is_dir():
        print("      SKIP: models/prepared not present")
        return
    files = sorted(d.glob("*.onnx"))
    assert len(files) >= 15, f"expected >=15 prepared models, found {len(files)}"
    t0 = time.time()
    ok: Dict[str, IR.Graph] = {}
    fails: Dict[str, IR.XmnpuError] = {}
    for f in files:
        try:
            g = IM.import_onnx(str(f))
            assert g.verify() == [], f"{f.name} verify failed"
            assert g.opset == 13
            ok[f.stem] = g
        except IR.XmnpuError as exc:
            fails[f.stem] = exc
        except AssertionError:
            raise
        except Exception as exc:  # unexpected: must fail the test explicitly
            raise AssertionError(f"{f.name}: unexpected {type(exc).__name__}: {exc}") from exc
    elapsed = time.time() - t0
    missing = [n for n in PREPARED_EXPECT_OK if n not in ok]
    assert not missing, (f"expected to import: {missing}; failures: "
                         f"{ {k: (v.code, str(v).splitlines()[0]) for k, v in fails.items()} }")
    # known-v1 limitations: must fail with a clear diagnostic, not crash
    for name, code in (("tinyyolov3", "E_UNSUPPORTED_OP"),):
        if name in fails:
            assert fails[name].code == code, f"{name}: expected {code}, got {fails[name].code}: {fails[name]}"
        else:
            assert name in ok, f"{name} neither imported nor failed"
    # int8 QDQ models now import cleanly: QLinearConv/MatMul stay default-domain,
    # QLinearAdd/QLinearGlobalAveragePool carry the com.microsoft domain.
    m8 = ok["mobilenetv2_int8"]
    assert len(m8.nodes) == 69
    assert {n.domain for n in m8.nodes} == {"ai.onnx", "com.microsoft"}
    assert sum(1 for n in m8.nodes if n.op == "QLinearAdd") == 11
    assert sum(1 for n in m8.nodes if n.op == "QLinearGlobalAveragePool") == 1
    assert sum(1 for n in m8.nodes if n.op == "QLinearMatMul") == 1
    assert sum(1 for n in m8.nodes if n.op == "QLinearConv") == 52
    qgap = next(n for n in m8.nodes if n.op == "QLinearGlobalAveragePool")
    assert qgap.attrs.get("channels_last") == 0 and qgap.domain == "com.microsoft"
    qadd = next(n for n in m8.nodes if n.op == "QLinearAdd")
    assert qadd.domain == "com.microsoft" and len(qadd.inputs) == 8
    s8 = ok["shufflenetv2_int8"]
    assert len(s8.nodes) == 189
    assert sum(1 for n in s8.nodes if n.op == "MaxPool") == 1
    assert sum(1 for n in s8.nodes if n.op == "QLinearAdd") == 1
    mp = next(n for n in s8.nodes if n.op == "MaxPool")
    assert s8.value(mp.inputs[0]).dtype == "u8" and s8.value(mp.outputs[0]).dtype == "u8"
    # shape/metadata spot checks
    assert ok["resnet18_v2"].metadata["outputs"][0]["shape"] == [1, 1000]
    assert ok["squeezenet11"].metadata["outputs"][0]["shape"] == [1, 1000]
    assert ok["tinyyolov2"].metadata["outputs"][0]["shape"] == [1, 125, 13, 13]
    assert ok["super_resolution"].metadata["outputs"][0]["shape"] == [1, 1, 672, 672]
    outs = ok["ultraface_rfb320"].metadata["outputs"]
    assert [o["shape"] for o in outs] == [[1, 4420, 2], [1, 4420, 4]]
    assert "resnet18_v2" in ok
    r18 = ok["resnet18_v2"]
    assert r18.metadata["source"]["path"].endswith("resnet18_v2.onnx")
    assert isinstance(r18.metadata["source"]["size_bytes"], int) and r18.metadata["source"]["size_bytes"] > 0
    print(f"      imported {len(ok)}/{len(files)} prepared models in {elapsed:.2f}s; "
          f"fails: {sorted((k, fails[k].code) for k in fails)}")


# ===========================================================================
# 11. CLI smoke (tools/xmnpu_onnx_importer.py)
# ===========================================================================
@case
def test_cli_importer_driver() -> None:
    import subprocess
    script = str(TOOLS / "xmnpu_onnx_importer.py")
    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        # foldable tiny model: Conv+Relu+Add all constant -> nodes 0
        raw = model_bytes(mk_model(
            [helper.make_node("Conv", ["x", "w"], ["c"], pads=[0, 0, 0, 0], name="conv"),
             helper.make_node("Relu", ["c"], ["r"], name="relu"),
             helper.make_node("Add", ["r", "c"], ["y"], name="add")],
            [], [vi("y", "f32", [1, 1, 2, 2])],
            [init("x", np.arange(16, dtype=np.float32).reshape(1, 1, 4, 4)),
             init("w", np.ones((1, 1, 3, 3), dtype=np.float32))]))
        mpath = tdp / "m.onnx"
        mpath.write_bytes(raw)
        opath = tdp / "m.json"
        proc = subprocess.run([sys.executable, script, "--onnx", str(mpath), "--out", str(opath)],
                              cwd=str(ROOT), capture_output=True, text=True, timeout=60)
        assert proc.returncode == 0, f"CLI failed: {proc.stderr}"
        info = json.loads(proc.stdout)
        assert info["opset"] == 17 and info["nodes"] == 0 and info["outputs"][0]["name"] == "y"
        g = IR.Graph.load(str(opath))
        assert g.verify() == [] and g.value("y").const is not None
        assert_close(val_array(g, "y"), ort_run(raw)["y"], rtol=1e-5, atol=1e-5, label="cli-fold")
        # --no-fold keeps the arithmetic nodes
        proc2 = subprocess.run([sys.executable, script, "--onnx", str(mpath), "--no-fold"],
                               cwd=str(ROOT), capture_output=True, text=True, timeout=60)
        assert proc2.returncode == 0
        assert json.loads(proc2.stdout)["nodes"] >= 1
        # runtime-input model and --require-lowerable failure
        soft = model_bytes(mk_model(
            [helper.make_node("Softmax", ["x"], ["y"])],
            [vi("x", "f32", [2, 3])], [vi("y", "f32", [2, 3])]))
        spath = tdp / "soft.onnx"
        spath.write_bytes(soft)
        proc3 = subprocess.run([sys.executable, script, "--onnx", str(spath), "--require-lowerable"],
                               cwd=str(ROOT), capture_output=True, text=True, timeout=60)
        assert proc3.returncode != 0 and "E_LOWERING" in proc3.stderr, proc3.stderr
        # missing file -> diagnostic on stderr
        proc4 = subprocess.run([sys.executable, script, "--onnx", str(tdp / "missing.onnx")],
                               cwd=str(ROOT), capture_output=True, text=True, timeout=60)
        assert proc4.returncode != 0 and "E_MODEL_PARSE" in proc4.stderr
        # dynamic shapes via --shape
        dyn = mk_model([helper.make_node("Relu", ["x"], ["y"])],
                       [helper.make_tensor_value_info("x", TensorProto.FLOAT, ["N", 3, "H", "W"])],
                       [helper.make_tensor_value_info("y", TensorProto.FLOAT, None)])
        dpath = tdp / "dyn.onnx"
        dpath.write_bytes(model_bytes(dyn))
        dproc = subprocess.run([sys.executable, script, "--onnx", str(dpath), "--shape", "x=1x3x8x8",
                                "--out", str(tdp / "dyn.json")],
                               cwd=str(ROOT), capture_output=True, text=True, timeout=60)
        assert dproc.returncode == 0, dproc.stderr
        gd = IR.Graph.load(str(tdp / "dyn.json"))
        assert gd.value("x").shape == (1, 3, 8, 8) and gd.value("y").shape == (1, 3, 8, 8)
        # --help
        proc5 = subprocess.run([sys.executable, script, "--help"], cwd=str(ROOT),
                               capture_output=True, text=True, timeout=60)
        assert proc5.returncode == 0 and "--onnx" in proc5.stdout



@case
def test_import_layernormalization_decomposition_and_fold() -> None:
    rng = np.random.default_rng(12345)

    # Dynamic decomposition: structure, dtype and shape for f32/f16.
    for dtype in ("f32", "f16"):
        x_shape = (2, 4, 5)
        scale_shape = (5,)
        bias_shape = (5,)
        nodes = [helper.make_node("LayerNormalization", ["x", "scale", "bias"], ["y"],
                                  axis=-1, epsilon=1e-3, stash_type=1)]
        g, _, _ = import_model(
            nodes,
            [vi("x", dtype, x_shape), vi("scale", dtype, scale_shape), vi("bias", dtype, bias_shape)],
            [vi("y", dtype, x_shape)],
            fold_constants=False,
        )
        ops = [n.op for n in g.nodes]
        if dtype == "f32":
            expected_ops = ["ReduceMean", "Sub", "Mul", "ReduceMean", "Add", "Sqrt",
                            "Div", "Mul", "Mul", "Add", "Identity"]
        else:
            expected_ops = ["Cast", "ReduceMean", "Sub", "Mul", "ReduceMean", "Add",
                            "Sqrt", "Div", "Mul", "Cast", "Mul", "Add", "Identity"]
        assert ops == expected_ops, (dtype, ops)
        assert g.value("y").dtype == dtype and g.value("y").shape == x_shape
        if dtype == "f32":
            assert g.value(g.nodes[0].outputs[0]).dtype == "f32"
            assert g.value(g.nodes[0].outputs[0]).shape == (2, 4, 1)
            assert g.value(g.nodes[1].outputs[0]).dtype == "f32"
            assert g.value(g.nodes[1].outputs[0]).shape == x_shape
            assert g.value(g.nodes[7].outputs[0]).dtype == "f32"
            assert g.value(g.nodes[7].outputs[0]).shape == x_shape
            assert g.value(g.nodes[8].outputs[0]).dtype == "f32"
            assert g.value(g.nodes[9].outputs[0]).dtype == "f32"
        else:
            assert g.value(g.nodes[0].outputs[0]).dtype == "f32"
            assert g.value(g.nodes[0].outputs[0]).shape == x_shape
            assert g.value(g.nodes[1].outputs[0]).dtype == "f32"
            assert g.value(g.nodes[1].outputs[0]).shape == (2, 4, 1)
            assert g.value(g.nodes[8].outputs[0]).dtype == "f32"
            assert g.value(g.nodes[8].outputs[0]).shape == x_shape
            assert g.value(g.nodes[9].outputs[0]).dtype == "f16"
            assert g.value(g.nodes[9].outputs[0]).shape == x_shape
            assert g.value(g.nodes[10].outputs[0]).dtype == "f16"
            assert g.value(g.nodes[11].outputs[0]).dtype == "f16"

    # Default stash_type is accepted and explicit stash_type=1 is accepted.
    g_default, _, _ = import_model(
        [helper.make_node("LayerNormalization", ["x", "scale"], ["y"], axis=-1)],
        [vi("x", "f32", (2, 3)), vi("scale", "f32", (3,))],
        [vi("y", "f32", (2, 3))],
        fold_constants=False,
    )
    assert [n.op for n in g_default.nodes][:2] == ["ReduceMean", "Sub"]
    g_explicit, _, _ = import_model(
        [helper.make_node("LayerNormalization", ["x", "scale"], ["y"], axis=-1, stash_type=1)],
        [vi("x", "f32", (2, 3)), vi("scale", "f32", (3,))],
        [vi("y", "f32", (2, 3))],
        fold_constants=False,
    )
    assert [n.op for n in g_explicit.nodes][:2] == ["ReduceMean", "Sub"]

    # Error paths: diagnostics must be structured and non-crashing.
    expect_error(
        lambda: import_model(
            [helper.make_node("LayerNormalization", ["x", "scale"], ["y"], stash_type=0)],
            [vi("x", "f32", (2, 3)), vi("scale", "f32", (3,))],
            [vi("y", "f32", (2, 3))],
            fold_constants=False,
        )[0],
        "E_ATTR_VALUE",
    )
    expect_error(
        lambda: import_model(
            [helper.make_node("LayerNormalization", ["x", "scale"], ["y"], stash_type=2)],
            [vi("x", "f32", (2, 3)), vi("scale", "f32", (3,))],
            [vi("y", "f32", (2, 3))],
            fold_constants=False,
        )[0],
        "E_ATTR_VALUE",
    )
    expect_error(
        lambda: import_model(
            [helper.make_node("LayerNormalization", ["x"], ["y"])],
            [vi("x", "f32", (2, 3))],
            [vi("y", "f32", (2, 3))],
            fold_constants=False,
        )[0],
        "E_GRAPH",
    )
    expect_error(
        lambda: import_model(
            [helper.make_node("LayerNormalization", ["x", "scale"], ["y"])],
            [vi("x", "f32", (2, 3)), vi("scale", "f16", (3,))],
            [vi("y", "f32", (2, 3))],
            fold_constants=False,
        )[0],
        "E_DTYPE",
    )
    expect_error(
        lambda: import_model(
            [helper.make_node("LayerNormalization", ["x", "scale"], ["y"])],
            [vi("x", "f64", (2, 3)), vi("scale", "f64", (3,))],
            [vi("y", "f64", (2, 3))],
            fold_constants=False,
        )[0],
        "E_DTYPE",
    )
    expect_error(
        lambda: import_model(
            [helper.make_node("LayerNormalization", ["x", "scale"], ["y", "mean"])],
            [vi("x", "f32", (2, 3)), vi("scale", "f32", (3,))],
            [vi("y", "f32", (2, 3)), vi("mean", "f32", (2, 3))],
            fold_constants=False,
        )[0],
        "E_ATTR_VALUE",
    )
    expect_error(
        lambda: import_model(
            [helper.make_node("LayerNormalization", ["x", "scale"], ["y"])],
            [vi("x", "f32", (2, 3)), vi("scale", "f32", (3, 2))],
            [vi("y", "f32", (2, 3))],
            fold_constants=False,
        )[0],
        "E_SHAPE_INFER",
    )
    expect_error(
        lambda: import_model(
            [helper.make_node("LayerNormalization", ["x", "scale", "bias"], ["y"])],
            [vi("x", "f32", (2, 3)), vi("scale", "f32", (3,)), vi("bias", "f32", (3, 2))],
            [vi("y", "f32", (2, 3))],
            fold_constants=False,
        )[0],
        "E_SHAPE_INFER",
    )

    # Constant folding vs ONNX ReferenceEvaluator: exact 0 ULP for the folded
    # output (same f32 stage-1 reference formula and cast-back).
    for dtype in ("f32", "f16"):
        np_dtype = np.float32 if dtype == "f32" else np.float16
        cases = [
            ((4, 5), -1, (5,)),
            ((2, 3, 4), 1, (3, 4)),
            ((1, 3, 4, 4), -1, (4,)),
            ((1, 3, 4, 4), 1, (3, 1, 1)),
        ]
        for shape, axis, scale_shape in cases:
            x = (rng.standard_normal(shape).astype(np.float64) * 0.5).astype(np_dtype)
            scale = (rng.standard_normal(scale_shape).astype(np.float64) * 0.3 + 1.0).astype(np_dtype)
            bias = (rng.standard_normal(scale_shape).astype(np.float64) * 0.2).astype(np_dtype)
            nodes = [helper.make_node("LayerNormalization", ["x", "scale", "bias"], ["y"],
                                      axis=axis, epsilon=1e-4)]
            inits = [init("x", x), init("scale", scale), init("bias", bias)]
            raw, model = _const_model(nodes, [("y", dtype, list(x.shape))], inits)
            g = IM.import_onnx(raw)
            assert g.nodes == [], (dtype, shape, axis)
            from onnx.reference import ReferenceEvaluator
            ref = ReferenceEvaluator(model).run(None, {})[0]
            actual = val_array(g, "y")
            max_abs = float(np.max(np.abs(actual.astype(np.float64) - ref.astype(np.float64))))
            assert max_abs == 0.0, (dtype, shape, axis, max_abs)
            ort_out = ort_run(raw)["y"]
            atol = 2e-3 if dtype == "f16" else 1e-6
            assert_close(actual, ort_out, rtol=0, atol=atol,
                         label=f"ln-fold-{dtype}-{shape}-{axis}")

            # No-bias variant.
            nodes_nb = [helper.make_node("LayerNormalization", ["x", "scale"], ["y"],
                                         axis=axis, epsilon=1e-4)]
            inits_nb = [init("x", x), init("scale", scale)]
            raw_nb, model_nb = _const_model(nodes_nb, [("y", dtype, list(x.shape))], inits_nb)
            g_nb = IM.import_onnx(raw_nb)
            assert g_nb.nodes == []
            ref_nb = ReferenceEvaluator(model_nb).run(None, {})[0]
            actual_nb = val_array(g_nb, "y")
            max_abs_nb = float(np.max(np.abs(actual_nb.astype(np.float64) - ref_nb.astype(np.float64))))
            assert max_abs_nb == 0.0, (dtype, shape, axis, max_abs_nb)

    # Standard LayerNormalization lowering is not supported in P1 and must fail
    # with a structured E_LOWERING diagnostic rather than crashing.
    import xmnpu_lowering as L
    gdyn, _, _ = import_model(
        [helper.make_node("LayerNormalization", ["x", "scale"], ["y"], axis=-1)],
        [vi("x", "f32", (2, 4)), vi("scale", "f32", (4,))],
        [vi("y", "f32", (2, 4))],
        fold_constants=False,
    )
    try:
        L.lower_graph(gdyn)
    except IR.XmnpuError as exc:
        assert exc.code == "E_LOWERING", exc.code
    else:
        raise AssertionError("expected E_LOWERING from standard LayerNormalization lowering")

# ===========================================================================
# Runner
# ===========================================================================
def main(argv: Optional[Sequence[str]] = None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description="Run xmnpu IR v2 / ONNX importer v2 local tests")
    ap.add_argument("-k", "--only", default=None, help="comma-separated substrings of test names to run")
    ap.add_argument("--list", action="store_true", help="list test names and exit")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args(argv)
    tests = [(fn.__name__, fn) for fn in TESTS]
    if args.list:
        for n, _ in tests:
            print(n)
        return 0
    if args.only:
        keys = [s.strip() for s in args.only.split(",") if s.strip()]
        tests = [(n, fn) for n, fn in tests if any(k in n for k in keys)]
        if not tests:
            print(f"no tests match {args.only!r}", file=sys.stderr)
            return 2
    failed: List[Tuple[str, str]] = []
    t0 = time.time()
    for i, (name, fn) in enumerate(tests, 1):
        s = time.time()
        try:
            fn()
            print(f"PASS {i:2d}/{len(tests)} {name} ({time.time() - s:.2f}s)")
        except Exception as exc:
            print(f"FAIL {i:2d}/{len(tests)} {name} ({time.time() - s:.2f}s): {type(exc).__name__}: {exc}")
            tb = traceback.format_exc()
            if args.verbose:
                print(tb)
            failed.append((name, tb))
    print(f"\n{len(tests) - len(failed)}/{len(tests)} passed in {time.time() - t0:.2f}s, "
          f"{len(failed)} failed")
    if failed:
        print("\nFailures:")
        for n, tb in failed:
            print(f"- {n}: {tb.strip().splitlines()[-1]}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
