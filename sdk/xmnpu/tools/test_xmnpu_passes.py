#!/usr/bin/env python3
"""Local tests for xmnpu_passes.py (P3 Graph IR v2 optimization passes).

Run with:
    tools/mlvenv/bin/python tools/test_xmnpu_passes.py
    tools/mlvenv/bin/python tools/test_xmnpu_passes.py --only fold,fuse -v

纯主机测试：不触设备、不联网；编译相关用例使用 compile_model(...) 的 host 端
interpret 参考输出（run_reference=True），不做任何 adb/device 操作。
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / "tools"
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

import xmnpu_ir as IR  # noqa: E402
import xmnpu_passes as P  # noqa: E402

MODELS = ROOT / "models" / "prepared"
SCRATCH = Path(tempfile.gettempdir()) / "xmnpu_p3_passes_test"


def _dec(g: IR.Graph, name: str) -> np.ndarray:
    v = g.values[name]
    assert v.const is not None, "value %r is not a constant" % name
    return IR.bytes_to_array(v.const, v.dtype, v.shape)


def _bits(arr: np.ndarray) -> bytes:
    return np.ascontiguousarray(arr).tobytes()


# ---------------------------------------------------------------------------
# tiny numpy evaluator for IR graphs (only ops used in numeric tests)
# ---------------------------------------------------------------------------
def _eval_graph(g: IR.Graph, env: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    vals: Dict[str, np.ndarray] = {}
    for name in g.inputs:
        v = g.values[name]
        vals[name] = np.asarray(env[name], dtype=IR.numpy_dtype(v.dtype))
    for name, v in g.values.items():
        if v.const is not None and name not in vals:
            vals[name] = IR.bytes_to_array(v.const, v.dtype, v.shape)
    for nd in g.nodes:
        args = [vals[x] for x in nd.inputs if x]
        dt = args[0].dtype
        if nd.op == "Relu":
            r = np.maximum(args[0], np.zeros((), dtype=dt))
        elif nd.op == "Neg":
            r = np.negative(args[0])
        elif nd.op == "Abs":
            r = np.abs(args[0])
        elif nd.op == "Add":
            r = np.add(args[0], args[1])
        elif nd.op == "Sub":
            r = np.subtract(args[0], args[1])
        elif nd.op == "Mul":
            r = np.multiply(args[0], args[1])
        elif nd.op == "Div":
            r = np.divide(args[0], args[1])
        elif nd.op == "Min":
            r = np.minimum(args[0], args[1])
        elif nd.op == "Max":
            r = np.maximum(args[0], args[1])
        elif nd.op == "Clip":
            lo = float(np.asarray(args[1]).reshape(-1)[0]) if len(args) > 1 else None
            hi = float(np.asarray(args[2]).reshape(-1)[0]) if len(args) > 2 else None
            r = np.clip(args[0], lo, hi).astype(dt)
        elif nd.op in ("Identity", "Dropout"):
            r = args[0]
        elif nd.op == "Transpose":
            perm = nd.attrs.get("perm")
            if perm is None:
                perm = list(reversed(range(args[0].ndim)))
            r = np.transpose(args[0], perm)
        else:
            raise AssertionError("test evaluator does not implement %r" % nd.op)
        vals[nd.outputs[0]] = np.asarray(r).astype(dt, copy=False)
    return vals


def _make_chain_graph() -> IR.Graph:
    """x,y,z f16 (2,3,4) with Relu->Add->Mul->Clip->Add(mul, y) chain."""
    g = IR.Graph(name="chain")
    g.add_input("x", "f16", (2, 3, 4))
    g.add_input("y", "f16", (2, 3, 4))
    g.add_input("z", "f16", (2, 3, 4))
    g.add_const("lo", "f16", (1,), [-1.5])
    g.add_const("hi", "f16", (1,), [2.5])
    g.add_value("a", "f16", (2, 3, 4))
    g.add_node("Relu", ["x"], ["a"], name="relu0")
    g.add_value("b", "f16", (2, 3, 4))
    g.add_node("Add", ["a", "y"], ["b"], name="add0")
    g.add_value("c", "f16", (2, 3, 4))
    g.add_node("Mul", ["b", "z"], ["c"], name="mul0")
    g.add_value("d", "f16", (2, 3, 4))
    g.add_node("Clip", ["c", "lo", "hi"], ["d"], name="clip0")
    g.add_value("out", "f16", (2, 3, 4))
    g.add_node("Add", ["d", "y"], ["out"], name="add1")
    g.add_output("out")
    return g


def _graph_equiv(a: IR.Graph, b: IR.Graph) -> None:
    assert a.inputs == b.inputs and a.outputs == b.outputs
    assert len(a.nodes) == len(b.nodes), (len(a.nodes), len(b.nodes))
    for i, (na, nb) in enumerate(zip(a.nodes, b.nodes)):
        assert na.op == nb.op, (i, na.op, nb.op)
        assert na.inputs == nb.inputs, (i, na.inputs, nb.inputs)
        assert na.outputs == nb.outputs, (i, na.outputs, nb.outputs)
        assert na.attrs == nb.attrs, (i, na.attrs, nb.attrs)
        assert na.name == nb.name, (i, na.name, nb.name)
        assert na.domain == nb.domain


# ===========================================================================
# tests
# ===========================================================================
def test_verify_shapes_basic_ok():
    g = IR.Graph(name="ok")
    g.add_input("x", "f16", (1, 3, 8, 8))
    g.add_input("y", "f16", (1, 3, 1, 1))
    g.add_value("h", "f16", (1, 3, 8, 8))
    g.add_node("Add", ["x", "y"], ["h"], name="add0")
    g.add_value("o", "f16", (1, 3, 8, 8))
    g.add_node("Relu", ["h"], ["o"], name="relu0")
    g.add_output("o")
    rep: Dict[str, Any] = {}
    diags = P.verify_shapes(g, report=rep)
    assert diags == [], diags
    assert rep["unchecked_ops"] == [] and rep["checked_nodes"] == 2
    assert rep["checked_ops"] == {"Add": 1, "Relu": 1}


def test_verify_shapes_detects_errors():
    cases: List[Tuple[str, IR.Graph, str]] = []

    g = IR.Graph(name="bad_bcast")
    g.add_input("x", "f16", (2, 3))
    g.add_input("y", "f16", (4,))
    g.add_value("o", "f16", (2, 3))
    g.add_node("Add", ["x", "y"], ["o"])
    g.add_output("o")
    cases.append(("bad_bcast", g, "E_SHAPE_INFER"))

    g = IR.Graph(name="bad_dtype")
    g.add_input("x", "f16", (2, 3))
    g.add_input("y", "f32", (2, 3))
    g.add_value("o", "f32", (2, 3))
    g.add_node("Add", ["x", "y"], ["o"])
    g.add_output("o")
    cases.append(("bad_dtype", g, "E_DTYPE"))

    g = IR.Graph(name="bad_declared_shape")
    g.add_input("x", "f16", (2, 3))
    g.add_value("o", "f16", (3, 3))
    g.add_node("Relu", ["x"], ["o"])
    g.add_output("o")
    cases.append(("bad_declared_shape", g, "E_SHAPE_INFER"))

    g = IR.Graph(name="bad_reshape")
    g.add_input("x", "f16", (2, 3))
    g.add_value("o", "f16", (2, 4))
    g.add_node("Reshape", ["x"], ["o"], attrs={"shape": [2, 4]})
    g.add_output("o")
    cases.append(("bad_reshape", g, "E_SHAPE_INFER"))

    g = IR.Graph(name="bad_transpose")
    g.add_input("x", "f16", (2, 3, 4))
    g.add_value("o", "f16", (3, 2, 4))
    g.add_node("Transpose", ["x"], ["o"], attrs={"perm": [1, 0, 0]})
    g.add_output("o")
    cases.append(("bad_transpose", g, "E_ATTR_VALUE"))

    g = IR.Graph(name="bad_conv")
    g.add_input("x", "f16", (1, 3, 8, 8))
    g.add_input("w", "f16", (4, 3, 3, 3))
    g.add_value("o", "f16", (1, 4, 8, 8))
    g.add_node("Conv", ["x", "w"], ["o"], attrs={"kernel_shape": [3, 3], "pads": [0, 0, 0, 0]})
    g.add_output("o")
    cases.append(("bad_conv", g, "E_SHAPE_INFER"))

    g = IR.Graph(name="bad_concat")
    g.add_input("x", "f16", (2, 3))
    g.add_input("y", "f16", (2, 4))
    g.add_value("o", "f16", (4, 3))
    g.add_node("Concat", ["x", "y"], ["o"], attrs={"axis": 0})
    g.add_output("o")
    cases.append(("bad_concat", g, "E_SHAPE_INFER"))

    g = IR.Graph(name="bad_split")
    g.add_input("x", "f16", (2, 5))
    for nm in ("a", "b"):
        g.add_value(nm, "f16", (2, 2))
    g.add_node("Split", ["x"], ["a", "b"], attrs={"axis": 1, "split": [2, 2]})
    g.add_output("a")
    g.add_output("b")
    cases.append(("bad_split", g, "E_SHAPE_INFER"))

    g = IR.Graph(name="bad_unsqueeze")
    g.add_input("x", "f16", (2, 3))
    g.add_value("o", "f16", (1, 2, 3, 1))
    g.add_node("Unsqueeze", ["x"], ["o"], attrs={"axes": [0, 0]})
    g.add_output("o")
    cases.append(("bad_unsqueeze", g, "E_ATTR_VALUE"))

    g = IR.Graph(name="bad_fused")
    g.add_input("x", "f16", (2, 3))
    g.add_value("o", "f16", (2, 3))
    g.add_node(P.FUSED_OP, ["x"], ["o"],
               attrs={"ops": [{"op": "NotARealOp", "inputs": ["@0"], "out_name": "o"}]})
    g.add_output("o")
    cases.append(("bad_fused", g, "E_UNSUPPORTED_OP"))

    g = IR.Graph(name="bad_fused_ref")
    g.add_input("x", "f16", (2, 3))
    g.add_value("o", "f16", (2, 3))
    g.add_node(P.FUSED_OP, ["x"], ["o"],
               attrs={"ops": [{"op": "Relu", "inputs": ["$5"], "out_name": "o"}]})
    g.add_output("o")
    cases.append(("bad_fused_ref", g, "E_ATTR_VALUE"))

    for name, g, want in cases:
        diags = P.verify_shapes(g)
        codes = [d.code for d in diags]
        assert want in codes, "%s: expected %s in %r (%r)" % (name, want, codes,
                                                               [str(d) for d in diags])
        for d in diags:
            assert d.code in IR.DIAGNOSTIC_CODES, (name, d.code)

    # unknown op: graph.verify reports E_UNSUPPORTED_OP, documented in unchecked_ops
    g = IR.Graph(name="unknown")
    g.add_input("x", "f16", (2, 3))
    g.add_value("o", "f16", (2, 3))
    g.add_node("FakeOp", ["x"], ["o"])
    g.add_output("o")
    rep: Dict[str, Any] = {}
    diags = P.verify_shapes(g, report=rep)
    assert any(d.code == "E_UNSUPPORTED_OP" for d in diags)
    assert "FakeOp" in rep["unchecked_ops"]


def test_verify_shapes_prepared_models():
    names = ["mnist", "super_resolution", "googlenet", "mobilenetv2",
             "emotion_ferplus", "shufflenetv2", "mobilenetv2_int8",
             "resnet18_v2", "squeezenet11", "tinyyolov2"]
    import xmnpu_onnx_importer as IM
    for nm in names:
        path = MODELS / (nm + ".onnx")
        if not path.exists():
            continue
        g = IM.import_onnx(str(path), default_batch=1)
        rep: Dict[str, Any] = {}
        diags = P.verify_shapes(g, report=rep)
        assert diags == [], "%s: %r" % (nm, [str(d) for d in diags[:5]])
        assert rep["unchecked_ops"] == [], (nm, rep["unchecked_ops"])


def test_fold_arithmetic_f16():
    g = IR.Graph(name="fold_arith")
    a = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float16)
    b = np.array([[0.5, 2.0], [4.0, 1.0]], dtype=np.float16)
    g.add_const("a", "f16", a.shape, a)
    g.add_const("b", "f16", b.shape, b)
    g.add_value("t", "f16", a.shape)
    g.add_node("Add", ["a", "b"], ["t"], name="add0")
    g.add_value("u", "f16", a.shape)
    g.add_node("Relu", ["t"], ["u"], name="relu0")
    g.add_value("v", "f16", a.shape)
    g.add_node("Neg", ["u"], ["v"], name="neg0")
    g.add_value("o", "f16", a.shape)
    g.add_node("Abs", ["v"], ["o"], name="abs0")
    g.add_value("out", "f16", a.shape)
    g.add_node("Relu", ["o"], ["out"], name="out_wrap")
    g.add_output("out")
    before = g.to_json(indent=None)
    res = P.fold_constants(g)
    assert res.stats["folded_nodes"] == 4, res.stats
    assert res.stats["by_op"] == {"Add": 1, "Relu": 1, "Neg": 1, "Abs": 1}
    assert [nd.op for nd in res.graph.nodes] == ["Relu"], res.graph.nodes
    want = np.abs(-np.maximum(np.add(a, b), np.float16(0)))
    assert _bits(_dec(res.graph, "o")) == _bits(want)
    assert _bits(_dec(res.graph, "t")) == _bits(np.add(a, b))
    assert res.graph.verify() == []
    # input graph untouched
    assert g.to_json(indent=None) == before


def test_fold_structural_ops():
    # Reshape
    arr = np.arange(6, dtype=np.float16).reshape(2, 3)
    g = IR.Graph(name="fr")
    g.add_const("x", "f16", arr.shape, arr)
    g.add_value("o", "f16", (3, 2))
    g.add_node("Reshape", ["x"], ["o"], attrs={"shape": [3, 2]})
    g.add_value("out", "f16", (3, 2))
    g.add_node("Relu", ["o"], ["out"])
    g.add_output("out")
    r = P.fold_constants(g)
    assert r.stats["folded_nodes"] == 1 and [nd.op for nd in r.graph.nodes] == ["Relu"]
    assert _bits(_dec(r.graph, "o")) == _bits(arr.reshape(3, 2))

    # Transpose
    g = IR.Graph(name="ft")
    g.add_const("x", "f16", arr.shape, arr)
    g.add_value("o", "f16", (3, 2))
    g.add_node("Transpose", ["x"], ["o"], attrs={"perm": [1, 0]})
    g.add_value("out", "f16", (3, 2))
    g.add_node("Relu", ["o"], ["out"])
    g.add_output("out")
    r = P.fold_constants(g)
    assert r.stats["folded_nodes"] == 1 and [nd.op for nd in r.graph.nodes] == ["Relu"]
    assert _bits(_dec(r.graph, "o")) == _bits(arr.T)

    # Concat + Split + Slice (negative step)
    g = IR.Graph(name="fcs")
    g.add_const("a", "f16", (2, 1), np.array([[1], [2]], dtype=np.float16))
    g.add_const("b", "f16", (2, 1), np.array([[3], [4]], dtype=np.float16))
    g.add_value("c", "f16", (2, 2))
    g.add_node("Concat", ["a", "b"], ["c"], attrs={"axis": 1}, name="cat0")
    g.add_value("s0", "f16", (2, 1))
    g.add_value("s1", "f16", (2, 1))
    g.add_node("Split", ["c"], ["s0", "s1"], attrs={"axis": 1, "split": [1, 1]}, name="split0")
    g.add_value("sl", "f16", (2, 2))
    g.add_node("Slice", ["c"], ["sl"],
               attrs={"starts": [1], "ends": [-3], "axes": [1], "steps": [-1]}, name="slice0")
    for src in ("s0", "s1", "sl"):
        g.add_value("out_" + src, "f16", (2, 1) if src != "sl" else (2, 2))
        g.add_node("Relu", [src], ["out_" + src])
        g.add_output("out_" + src)
    r = P.fold_constants(g)
    assert r.stats["folded_nodes"] == 3, r.stats
    assert [nd.op for nd in r.graph.nodes] == ["Relu", "Relu", "Relu"]
    cat = np.concatenate([np.array([[1], [2]]), np.array([[3], [4]])], axis=1).astype(np.float16)
    assert _bits(_dec(r.graph, "c")) == _bits(cat)
    assert _bits(_dec(r.graph, "s0")) == _bits(cat[:, :1])
    assert _bits(_dec(r.graph, "s1")) == _bits(cat[:, 1:])
    assert _bits(_dec(r.graph, "sl")) == _bits(cat[:, ::-1])


def test_fold_f16_bit_exact_rounding():
    g = IR.Graph(name="f16r")
    a = np.array([2048.0], dtype=np.float16)
    b = np.array([1.0], dtype=np.float16)
    g.add_const("a", "f16", (1,), a)
    g.add_const("b", "f16", (1,), b)
    g.add_value("o", "f16", (1,))
    g.add_node("Add", ["a", "b"], ["o"])
    g.add_value("out", "f16", (1,))
    g.add_node("Relu", ["o"], ["out"])
    g.add_output("out")
    r = P.fold_constants(g)
    assert r.stats["folded_nodes"] == 1
    assert _bits(_dec(r.graph, "o")) == _bits(np.add(a, b))
    # f16 native multiply rounding
    a = np.array([0.1], dtype=np.float16)
    b = np.array([0.2], dtype=np.float16)
    g = IR.Graph(name="f16m")
    g.add_const("a", "f16", (1,), a)
    g.add_const("b", "f16", (1,), b)
    g.add_value("o", "f16", (1,))
    g.add_node("Mul", ["a", "b"], ["o"])
    g.add_value("out", "f16", (1,))
    g.add_node("Relu", ["o"], ["out"])
    g.add_output("out")
    r = P.fold_constants(g)
    assert _bits(_dec(r.graph, "o")) == _bits(np.multiply(a, b))


def test_fold_unsafe_skips():
    def wrap(g, src="o", dt="f16"):
        """Add a non-folded Relu wrapper so ``src`` is not a graph output."""
        g.add_value("out", dt, tuple(g.values[src].shape))
        g.add_node("Relu", [src], ["out"])
        g.add_output("out")
        return g

    # Max(+0.0, -0.0): sign ambiguity -> skip
    g = IR.Graph(name="maxzero")
    g.add_const("a", "f16", (1,), np.array([0.0], dtype=np.float16))
    g.add_const("b", "f16", (1,), np.array([-0.0], dtype=np.float16))
    g.add_value("o", "f16", (1,))
    g.add_node("Max", ["a", "b"], ["o"])
    wrap(g)
    r = P.fold_constants(g)
    assert r.stats["folded_nodes"] == 0 and r.stats["skipped_unsafe"] == 1, r.stats
    assert r.graph.values["o"].const is None

    # Relu(-0.0) -> skip
    g = IR.Graph(name="reluzero")
    g.add_const("a", "f16", (1,), np.array([-0.0], dtype=np.float16))
    g.add_value("o", "f16", (1,))
    g.add_node("Relu", ["a"], ["o"])
    wrap(g)
    r = P.fold_constants(g)
    assert r.stats["folded_nodes"] == 0 and r.stats["skipped_unsafe"] == 1, r.stats

    # Inf input -> skip
    g = IR.Graph(name="inf")
    g.add_const("a", "f16", (1,), np.array([np.inf], dtype=np.float16))
    g.add_const("b", "f16", (1,), np.array([1.0], dtype=np.float16))
    g.add_value("o", "f16", (1,))
    g.add_node("Add", ["a", "b"], ["o"])
    wrap(g)
    r = P.fold_constants(g)
    assert r.stats["folded_nodes"] == 0 and r.stats["skipped_unsafe"] == 1, r.stats

    # f16 overflow -> skip
    g = IR.Graph(name="ovf")
    g.add_const("a", "f16", (1,), np.array([60000.0], dtype=np.float16))
    g.add_const("b", "f16", (1,), np.array([60000.0], dtype=np.float16))
    g.add_value("o", "f16", (1,))
    g.add_node("Add", ["a", "b"], ["o"])
    wrap(g)
    r = P.fold_constants(g)
    assert r.stats["folded_nodes"] == 0 and r.stats["skipped_unsafe"] == 1, r.stats

    # Clip with zero bound -> skip; Clip safe -> fold
    g = IR.Graph(name="clipzero")
    g.add_const("x", "f16", (3,), np.array([-2.0, 0.5, 3.0], dtype=np.float16))
    g.add_const("lo", "f16", (1,), np.array([-1.0], dtype=np.float16))
    g.add_const("hi", "f16", (1,), np.array([0.0], dtype=np.float16))
    g.add_value("o", "f16", (3,))
    g.add_node("Clip", ["x", "lo", "hi"], ["o"])
    wrap(g)
    r = P.fold_constants(g)
    assert r.stats["folded_nodes"] == 0 and r.stats["skipped_unsafe"] == 1, r.stats

    g = IR.Graph(name="clipsafe")
    g.add_const("x", "f16", (3,), np.array([-2.0, 0.5, 3.0], dtype=np.float16))
    g.add_const("lo", "f16", (1,), np.array([-1.0], dtype=np.float16))
    g.add_const("hi", "f16", (1,), np.array([2.0], dtype=np.float16))
    g.add_value("o", "f16", (3,))
    g.add_node("Clip", ["x", "lo", "hi"], ["o"])
    wrap(g)
    r = P.fold_constants(g)
    assert r.stats["folded_nodes"] == 1, r.stats
    assert _bits(_dec(r.graph, "o")) == _bits(np.clip(
        np.array([-2.0, 0.5, 3.0], dtype=np.float16),
        np.float16(-1.0), np.float16(2.0)))

    # size limit -> skip
    g = IR.Graph(name="large")
    g.add_const("a", "f16", (4,), np.array([1, 2, 3, 4], dtype=np.float16))
    g.add_const("b", "f16", (4,), np.array([1, 1, 1, 1], dtype=np.float16))
    g.add_value("o", "f16", (4,))
    g.add_node("Add", ["a", "b"], ["o"])
    wrap(g)
    r = P.fold_constants(g, max_elems=2)
    assert r.stats["folded_nodes"] == 0 and r.stats["skipped_large"] == 1, r.stats

    # graph output is never folded (kept node-produced)
    g = IR.Graph(name="outnotfold")
    g.add_const("a", "f16", (1,), np.array([1.0], dtype=np.float16))
    g.add_const("b", "f16", (1,), np.array([2.0], dtype=np.float16))
    g.add_value("o", "f16", (1,))
    g.add_node("Add", ["a", "b"], ["o"])
    g.add_output("o")
    r = P.fold_constants(g)
    assert r.stats["folded_nodes"] == 0 and len(r.graph.nodes) == 1
    assert r.graph.values["o"].const is None


def test_variadic_max_min_verify_and_fold_skip():
    # 3-input Max: the shape verifier must check every input (not only the
    # first two), and the binary-only constant folder must skip it rather
    # than silently drop inputs[2:].
    a = np.array([[1.0, 5.0], [3.0, 2.0]], dtype=np.float16)
    b = np.array([[-2.0, 4.0]], dtype=np.float16)
    c = np.array([[7.0], [0.0]], dtype=np.float16)
    g = IR.Graph(name="varmax")
    g.add_const("a", "f16", a.shape, a)
    g.add_const("b", "f16", b.shape, b)
    g.add_const("c", "f16", c.shape, c)
    g.add_value("o", "f16", (2, 2))
    g.add_node("Max", ["a", "b", "c"], ["o"])
    g.add_value("out", "f16", (2, 2))
    g.add_node("Relu", ["o"], ["out"])
    g.add_output("out")
    assert P.verify_shapes(g) == []
    r = P.fold_constants(g)
    assert r.stats["folded_nodes"] == 0, r.stats
    assert r.graph.values["o"].const is None
    assert [nd.op for nd in r.graph.nodes] == ["Max", "Relu"]
    assert P.verify_shapes(r.graph) == []
    # A mismatch on the third input is diagnosed by the shape verifier.
    g_bad = IR.Graph(name="varmaxbad")
    g_bad.add_const("a", "f16", (2, 2), a)
    g_bad.add_const("b", "f16", (2, 2), a)
    g_bad.add_const("c", "f32", (2, 2), a.astype(np.float32))
    g_bad.add_value("o", "f16", (2, 2))
    g_bad.add_node("Max", ["a", "b", "c"], ["o"])
    g_bad.add_output("o")
    codes = [d.code for d in P.verify_shapes(g_bad)]
    assert "E_DTYPE" in codes, codes


def test_simplify_rules():
    g = IR.Graph(name="simp")
    g.add_input("x", "f16", (4,))
    g.add_const("zneg", "f16", (1,), np.array([-0.0], dtype=np.float16))
    g.add_const("zpos", "f16", (1,), np.array([0.0], dtype=np.float16))
    g.add_const("one", "f16", (1,), np.array([1.0], dtype=np.float16))
    g.add_const("two", "f16", (1,), np.array([2.0], dtype=np.float16))
    g.add_value("a", "f16", (4,))
    g.add_node("Add", ["x", "zneg"], ["a"], name="n_add_negzero")
    g.add_value("b", "f16", (4,))
    g.add_node("Add", ["x", "zpos"], ["b"], name="n_add_poszero")
    g.add_value("c", "f16", (4,))
    g.add_node("Mul", ["a", "one"], ["c"], name="n_mul_one")
    g.add_value("d", "f16", (4,))
    g.add_node("Div", ["c", "one"], ["d"], name="n_div_one")
    g.add_value("e", "f16", (4,))
    g.add_node("Relu", ["d"], ["e"], name="n_relu1")
    g.add_value("f", "f16", (4,))
    g.add_node("Relu", ["e"], ["f"], name="n_relu2")
    g.add_value("gg", "f16", (4,))
    g.add_node("Neg", ["f"], ["gg"], name="n_neg1")
    g.add_value("h", "f16", (4,))
    g.add_node("Neg", ["gg"], ["h"], name="n_neg2")
    g.add_value("out", "f16", (4,))
    g.add_node("Sigmoid", ["h"], ["out"], name="n_sig")
    g.add_output("out")
    assert P.verify_shapes(g) == []
    r = P.algebraic_simplify(g)
    st = r.stats
    assert st["simplified_nodes"] == 5, st
    assert st["rules"].get("x+zero") == 1
    assert st["rules"].get("x*one") == 1
    assert st["rules"].get("x/one") == 1
    assert st["rules"].get("relu(relu(x))") == 1
    assert st["rules"].get("neg(neg(x))") == 1
    ops = [nd.op for nd in r.graph.nodes]
    assert ops == ["Add", "Relu", "Neg", "Sigmoid"], ops
    # x + (+0.0) must NOT be simplified (would flip -0.0)
    assert any(nd.name == "n_add_poszero" for nd in r.graph.nodes)
    # chain collapses to x; final Sigmoid consumes x
    sig = [nd for nd in r.graph.nodes if nd.name == "n_sig"][0]
    assert sig.inputs == ["x"], sig.inputs
    assert r.graph.verify() == []

    # integer identities
    g = IR.Graph(name="simpi")
    g.add_input("x", "i32", (2,))
    g.add_const("z", "i32", (1,), [0])
    g.add_const("one", "i32", (1,), [1])
    g.add_value("a", "i32", (2,))
    g.add_node("Add", ["x", "z"], ["a"])
    g.add_value("b", "i32", (2,))
    g.add_node("Mul", ["a", "one"], ["b"])
    g.add_value("c", "i32", (2,))
    g.add_node("Sub", ["b", "z"], ["c"])
    g.add_value("out", "i32", (2,))
    g.add_node("Abs", ["c"], ["out"])
    g.add_output("out")
    r = P.algebraic_simplify(g)
    assert r.stats["simplified_nodes"] == 3, r.stats
    assert [nd.op for nd in r.graph.nodes] == ["Abs"]
    assert r.graph.nodes[0].inputs == ["x"]

    # outputs are never simplified
    g = IR.Graph(name="simpout")
    g.add_input("x", "f16", (2,))
    g.add_const("z", "f16", (1,), np.array([-0.0], dtype=np.float16))
    g.add_value("o", "f16", (2,))
    g.add_node("Add", ["x", "z"], ["o"])
    g.add_output("o")
    r = P.algebraic_simplify(g)
    assert r.stats["simplified_nodes"] == 0 and len(r.graph.nodes) == 1


def test_simplify_transpose_inverse_pairs():
    # positive: p then p^{-1} (the output of the second Transpose feeds Relu,
    # so the second output is not a graph output and the pair can collapse).
    g = IR.Graph(name="tpinv")
    g.add_input("x", "f16", (2, 3, 4))
    g.add_value("t", "f16", (2, 4, 3))
    g.add_node("Transpose", ["x"], ["t"], attrs={"perm": [0, 2, 1]}, name="t1")
    g.add_value("u", "f16", (2, 3, 4))
    g.add_node("Transpose", ["t"], ["u"], attrs={"perm": [0, 2, 1]}, name="t2")
    g.add_value("r", "f16", (2, 3, 4))
    g.add_node("Relu", ["u"], ["r"], name="relu")
    g.add_output("r")
    assert P.verify_shapes(g) == []
    r = P.algebraic_simplify(g)
    assert r.stats["simplified_nodes"] == 2, r.stats
    assert r.stats["rules"].get("transpose(transpose_inv(x))") == 2, r.stats
    assert [nd.op for nd in r.graph.nodes] == ["Relu"], [nd.op for nd in r.graph.nodes]
    assert r.graph.nodes[0].inputs == ["x"]
    assert r.graph.verify() == []

    # default perm (reverse) is also an involution
    g = IR.Graph(name="tpdef")
    g.add_input("x", "f16", (2, 3, 4))
    g.add_value("t", "f16", (4, 3, 2))
    g.add_node("Transpose", ["x"], ["t"], name="t1")
    g.add_value("u", "f16", (2, 3, 4))
    g.add_node("Transpose", ["t"], ["u"], name="t2")
    g.add_value("r", "f16", (2, 3, 4))
    g.add_node("Relu", ["u"], ["r"], name="relu")
    g.add_output("r")
    assert P.verify_shapes(g) == []
    r = P.algebraic_simplify(g)
    assert r.stats["rules"].get("transpose(transpose_inv(x))") == 2, r.stats
    assert [nd.op for nd in r.graph.nodes] == ["Relu"], [nd.op for nd in r.graph.nodes]
    assert r.graph.nodes[0].inputs == ["x"]
    assert r.graph.verify() == []

    # negative: duplicate perm is invalid and must not be treated as inverse
    g = IR.Graph(name="tpdup")
    g.add_input("x", "i8", (2, 3, 4))
    g.add_value("t", "i8", (2, 4, 3))
    g.add_node("Transpose", ["x"], ["t"], attrs={"perm": [0, 2, 1]}, name="t1")
    g.add_value("u", "i8", (2, 2, 3))
    g.add_node("Transpose", ["t"], ["u"], attrs={"perm": [0, 0, 1]}, name="t2")
    g.add_value("r", "i8", (2, 2, 3))
    g.add_node("Relu", ["u"], ["r"], name="relu")
    g.add_output("r")
    r = P.algebraic_simplify(g)
    assert r.stats["simplified_nodes"] == 0, r.stats
    assert len(r.graph.nodes) == 3

    # negative: second Transpose output is a graph output -> keep both
    g = IR.Graph(name="tpout")
    g.add_input("x", "f16", (2, 3, 4))
    g.add_value("t", "f16", (2, 4, 3))
    g.add_node("Transpose", ["x"], ["t"], attrs={"perm": [0, 2, 1]}, name="t1")
    g.add_value("u", "f16", (2, 3, 4))
    g.add_node("Transpose", ["t"], ["u"], attrs={"perm": [0, 2, 1]}, name="t2")
    g.add_value("r", "f16", (2, 3, 4))
    g.add_node("Relu", ["u"], ["r"], name="relu")
    g.add_output("u")
    g.add_output("r")
    r = P.algebraic_simplify(g)
    assert r.stats["simplified_nodes"] == 0, r.stats
    assert [nd.op for nd in r.graph.nodes] == ["Transpose", "Transpose", "Relu"]

    # intermediate consumer: outer pair collapses but inner Transpose output
    # must stay for the other consumer.
    g = IR.Graph(name="tpmid")
    g.add_input("x", "f16", (2, 3, 4))
    g.add_value("t", "f16", (2, 4, 3))
    g.add_node("Transpose", ["x"], ["t"], attrs={"perm": [0, 2, 1]}, name="t1")
    g.add_value("u", "f16", (2, 3, 4))
    g.add_node("Transpose", ["t"], ["u"], attrs={"perm": [0, 2, 1]}, name="t2")
    g.add_value("r", "f16", (2, 3, 4))
    g.add_node("Relu", ["u"], ["r"], name="relu_u")
    g.add_value("s", "f16", (2, 4, 3))
    g.add_node("Relu", ["t"], ["s"], name="relu_t")
    g.add_output("r")
    g.add_output("s")
    r = P.algebraic_simplify(g)
    assert r.stats["simplified_nodes"] == 1, r.stats
    # outer Transpose removed, inner kept for relu_t
    assert [nd.op for nd in r.graph.nodes] == ["Transpose", "Relu", "Relu"], \
        [nd.op for nd in r.graph.nodes]
    by_name = {nd.name: nd for nd in r.graph.nodes}
    assert by_name["relu_u"].inputs == ["x"]
    assert by_name["relu_t"].inputs == ["t"]
    assert r.graph.verify() == []


def test_simplify_transpose_compose():
    # positive: two non-inverse adjacent Transposes compose into one.
    g = IR.Graph(name="tpcompose")
    g.add_input("x", "f16", (2, 3, 4))
    g.add_value("t", "f16", (3, 4, 2))
    g.add_node("Transpose", ["x"], ["t"], attrs={"perm": [1, 2, 0]}, name="t1")
    g.add_value("u", "f16", (3, 2, 4))
    g.add_node("Transpose", ["t"], ["u"], attrs={"perm": [0, 2, 1]}, name="t2")
    g.add_value("r", "f16", (3, 2, 4))
    g.add_node("Relu", ["u"], ["r"], name="relu")
    g.add_output("r")
    assert P.verify_shapes(g) == []
    rng = np.random.default_rng(20261225)
    x = rng.standard_normal((2, 3, 4)).astype(np.float16)
    before = _eval_graph(g, {"x": x})["r"]
    r = P.algebraic_simplify(g)
    assert r.stats["simplified_nodes"] == 1, r.stats
    assert r.stats["rules"].get("transpose(transpose_compose)") == 1, r.stats
    assert [nd.op for nd in r.graph.nodes] == ["Transpose", "Relu"], \
        [nd.op for nd in r.graph.nodes]
    tn = r.graph.nodes[0]
    assert tn.inputs == ["x"] and tn.attrs.get("perm") == [1, 0, 2], (tn.inputs, tn.attrs)
    assert P.verify_shapes(r.graph) == [] and r.graph.verify() == []
    after = _eval_graph(r.graph, {"x": x})["r"]
    assert _bits(before) == _bits(after)

    # positive: missing perm uses the ONNX default (reverse) before composition.
    g = IR.Graph(name="tpdefcomp")
    g.add_input("x", "f16", (2, 3, 4))
    g.add_value("t", "f16", (4, 3, 2))
    g.add_node("Transpose", ["x"], ["t"], name="t1")
    g.add_value("u", "f16", (3, 4, 2))
    g.add_node("Transpose", ["t"], ["u"], attrs={"perm": [1, 0, 2]}, name="t2")
    g.add_value("r", "f16", (3, 4, 2))
    g.add_node("Relu", ["u"], ["r"], name="relu")
    g.add_output("r")
    assert P.verify_shapes(g) == []
    before = _eval_graph(g, {"x": x})["r"]
    r = P.algebraic_simplify(g)
    assert r.stats["rules"].get("transpose(transpose_compose)") == 1, r.stats
    assert r.stats["simplified_nodes"] == 1, r.stats
    assert [nd.op for nd in r.graph.nodes] == ["Transpose", "Relu"]
    tn = r.graph.nodes[0]
    assert tn.inputs == ["x"] and tn.attrs.get("perm") == [1, 2, 0], (tn.inputs, tn.attrs)
    assert P.verify_shapes(r.graph) == [] and r.graph.verify() == []
    after = _eval_graph(r.graph, {"x": x})["r"]
    assert _bits(before) == _bits(after)

    # positive: three chained Transposes collapse to one.
    g = IR.Graph(name="tpchain")
    g.add_input("x", "f16", (2, 3, 4))
    g.add_value("t", "f16", (3, 4, 2))
    g.add_node("Transpose", ["x"], ["t"], attrs={"perm": [1, 2, 0]}, name="t1")
    g.add_value("u", "f16", (3, 2, 4))
    g.add_node("Transpose", ["t"], ["u"], attrs={"perm": [0, 2, 1]}, name="t2")
    g.add_value("v", "f16", (4, 3, 2))
    g.add_node("Transpose", ["u"], ["v"], attrs={"perm": [2, 0, 1]}, name="t3")
    g.add_value("r", "f16", (4, 3, 2))
    g.add_node("Relu", ["v"], ["r"], name="relu")
    g.add_output("r")
    assert P.verify_shapes(g) == []
    before = _eval_graph(g, {"x": x})["r"]
    r = P.algebraic_simplify(g)
    assert r.stats["simplified_nodes"] == 2, r.stats
    assert r.stats["rules"].get("transpose(transpose_compose)") == 2, r.stats
    assert [nd.op for nd in r.graph.nodes] == ["Transpose", "Relu"], \
        [nd.op for nd in r.graph.nodes]
    tn = r.graph.nodes[0]
    assert tn.inputs == ["x"] and tn.attrs.get("perm") == [2, 1, 0], (tn.inputs, tn.attrs)
    assert P.verify_shapes(r.graph) == [] and r.graph.verify() == []
    after = _eval_graph(r.graph, {"x": x})["r"]
    assert _bits(before) == _bits(after)

    # negative: inner Transpose output has another consumer -> keep both.
    g = IR.Graph(name="tpcompose_shared")
    g.add_input("x", "f16", (2, 3, 4))
    g.add_value("t", "f16", (3, 4, 2))
    g.add_node("Transpose", ["x"], ["t"], attrs={"perm": [1, 2, 0]}, name="t1")
    g.add_value("u", "f16", (3, 2, 4))
    g.add_node("Transpose", ["t"], ["u"], attrs={"perm": [0, 2, 1]}, name="t2")
    g.add_value("r", "f16", (3, 2, 4))
    g.add_node("Relu", ["u"], ["r"], name="relu_u")
    g.add_value("s", "f16", (3, 4, 2))
    g.add_node("Relu", ["t"], ["s"], name="relu_t")
    g.add_output("r")
    g.add_output("s")
    assert P.verify_shapes(g) == []
    r = P.algebraic_simplify(g)
    assert r.stats["simplified_nodes"] == 0, r.stats
    assert [nd.op for nd in r.graph.nodes] == ["Transpose", "Transpose", "Relu", "Relu"]
    t2 = [nd for nd in r.graph.nodes if nd.name == "t2"][0]
    assert t2.inputs == ["t"], t2.inputs
    assert r.graph.verify() == []

    # negative: inner Transpose output is a graph output -> keep both.
    g = IR.Graph(name="tpcompose_out")
    g.add_input("x", "f16", (2, 3, 4))
    g.add_value("t", "f16", (3, 4, 2))
    g.add_node("Transpose", ["x"], ["t"], attrs={"perm": [1, 2, 0]}, name="t1")
    g.add_value("u", "f16", (3, 2, 4))
    g.add_node("Transpose", ["t"], ["u"], attrs={"perm": [0, 2, 1]}, name="t2")
    g.add_value("r", "f16", (3, 2, 4))
    g.add_node("Relu", ["u"], ["r"], name="relu")
    g.add_output("r")
    g.add_output("t")
    assert P.verify_shapes(g) == []
    r = P.algebraic_simplify(g)
    assert r.stats["simplified_nodes"] == 0, r.stats
    assert [nd.op for nd in r.graph.nodes] == ["Transpose", "Transpose", "Relu"]
    assert r.graph.verify() == []


def test_simplify_max_min_idempotent():
    g = IR.Graph(name="maxmin")
    g.add_input("x", "f16", (2, 3))
    g.add_value("a", "f16", (2, 3))
    g.add_node("Max", ["x", "x"], ["a"], name="max0")
    g.add_value("b", "f16", (2, 3))
    g.add_node("Min", ["x", "x"], ["b"], name="min0")
    g.add_value("c", "f16", (2, 3))
    g.add_node("Add", ["a", "b"], ["c"], name="add0")
    g.add_value("r", "f16", (2, 3))
    g.add_node("Relu", ["c"], ["r"], name="relu")
    g.add_output("r")
    assert P.verify_shapes(g) == []
    env = {"x": np.array([[0.0, -0.0], [np.inf, -np.inf]],
                         dtype=np.float16)}
    # NaN payloads (quiet and signalling bit patterns) must be preserved
    raw = np.array([0x7E01, 0x7C01, 0xFE01, 0x8000, 0x0000, 0x3C00],
                   dtype=np.uint16).reshape(2, 3)
    x2 = raw.view(np.float16)
    env2 = {"x": x2}
    before1 = _eval_graph(g, env)
    before2 = _eval_graph(g, env2)
    r = P.algebraic_simplify(g)
    assert r.stats["rules"].get("max(x,x)") == 1, r.stats
    assert r.stats["rules"].get("min(x,x)") == 1, r.stats
    assert [nd.op for nd in r.graph.nodes] == ["Add", "Relu"], \
        [nd.op for nd in r.graph.nodes]
    add0 = [nd for nd in r.graph.nodes if nd.name == "add0"][0]
    assert add0.inputs == ["x", "x"]
    assert r.graph.verify() == []
    after1 = _eval_graph(r.graph, env)
    after2 = _eval_graph(r.graph, env2)
    assert _bits(before1["r"]) == _bits(after1["r"])
    assert _bits(before2["r"]) == _bits(after2["r"])

    # integer/uint Max/Min are idempotent too
    g = IR.Graph(name="maxmini")
    g.add_input("x", "i32", (2,))
    g.add_value("a", "i32", (2,))
    g.add_node("Max", ["x", "x"], ["a"], name="max0")
    g.add_value("r", "i32", (2,))
    g.add_node("Add", ["a", "x"], ["r"], name="add0")
    g.add_output("r")
    r = P.algebraic_simplify(g)
    assert r.stats["rules"].get("max(x,x)") == 1, r.stats
    assert [nd.op for nd in r.graph.nodes] == ["Add"]

    # negative: different operands are unchanged
    g = IR.Graph(name="maxne")
    g.add_input("x", "f16", (2,))
    g.add_input("y", "f16", (2,))
    g.add_value("a", "f16", (2,))
    g.add_node("Max", ["x", "y"], ["a"])
    g.add_value("r", "f16", (2,))
    g.add_node("Relu", ["a"], ["r"])
    g.add_output("r")
    r = P.algebraic_simplify(g)
    assert r.stats["simplified_nodes"] == 0, r.stats

    # negative: output is a graph output -> unchanged (consistent with pass policy)
    g = IR.Graph(name="maxout")
    g.add_input("x", "f16", (2,))
    g.add_value("a", "f16", (2,))
    g.add_node("Max", ["x", "x"], ["a"])
    g.add_output("a")
    r = P.algebraic_simplify(g)
    assert r.stats["simplified_nodes"] == 0, r.stats
    assert len(r.graph.nodes) == 1

    # negative: fp8 (no bit-exact numpy host reference in this repo) is skipped
    g = IR.Graph(name="maxfp8")
    g.add_input("x", "fp8", (2,))
    g.add_value("a", "fp8", (2,))
    g.add_node("Max", ["x", "x"], ["a"])
    g.add_value("r", "fp8", (2,))
    g.add_node("Relu", ["a"], ["r"])
    g.add_output("r")
    r = P.algebraic_simplify(g)
    assert r.stats["simplified_nodes"] == 0, r.stats


def test_simplify_abs_idempotent():
    g = IR.Graph(name="abs2")
    g.add_input("x", "f16", (2, 3))
    g.add_value("a", "f16", (2, 3))
    g.add_node("Abs", ["x"], ["a"], name="abs1")
    g.add_value("b", "f16", (2, 3))
    g.add_node("Abs", ["a"], ["b"], name="abs2")
    g.add_value("r", "f16", (2, 3))
    g.add_node("Relu", ["b"], ["r"], name="relu")
    g.add_output("r")
    assert P.verify_shapes(g) == []
    raw = np.array([0x8000, 0x0000, 0x7E01, 0xFE01, 0x3C00, 0xBC00],
                   dtype=np.uint16).reshape(2, 3)
    env = {"x": raw.view(np.float16)}
    before = _eval_graph(g, env)
    r = P.algebraic_simplify(g)
    assert r.stats["rules"].get("abs(abs(x))") == 1, r.stats
    assert [nd.op for nd in r.graph.nodes] == ["Abs", "Relu"], \
        [nd.op for nd in r.graph.nodes]
    assert [nd.name for nd in r.graph.nodes] == ["abs1", "relu"]
    assert r.graph.verify() == []
    after = _eval_graph(r.graph, env)
    assert _bits(before["r"]) == _bits(after["r"])

    # integer abs(INT32_MIN) has the same bit pattern after one or two passes;
    # the rule is still bit-exact, just numerically wrapping as numpy does.
    g = IR.Graph(name="abs2i")
    g.add_input("x", "i32", (2,))
    g.add_value("a", "i32", (2,))
    g.add_node("Abs", ["x"], ["a"])
    g.add_value("b", "i32", (2,))
    g.add_node("Abs", ["a"], ["b"])
    g.add_value("r", "i32", (2,))
    g.add_node("Add", ["b", "x"], ["r"])
    g.add_output("r")
    r = P.algebraic_simplify(g)
    assert r.stats["rules"].get("abs(abs(x))") == 1, r.stats
    assert [nd.op for nd in r.graph.nodes] == ["Abs", "Add"]

    # negative: inner Abs has multiple outputs; outer Abs consumes only one;
    # the rule must not redirect consumers to another output of the inner node.
    g = IR.Graph(name="absmulti")
    g.add_input("x", "f16", (2,))
    g.add_value("a", "f16", (2,))
    g.add_value("b", "f16", (2,))
    g.add_node("Abs", ["x"], ["a", "b"], name="abs1")
    g.add_value("c", "f16", (2,))
    g.add_node("Abs", ["b"], ["c"], name="abs2")
    g.add_value("r", "f16", (2,))
    g.add_node("Relu", ["c"], ["r"], name="relu")
    g.add_output("r")
    assert g.verify() == []
    assert P.verify_shapes(g) == []
    r = P.algebraic_simplify(g)
    assert r.stats["simplified_nodes"] == 0, r.stats
    assert [nd.op for nd in r.graph.nodes] == ["Abs", "Abs", "Relu"]
    assert [(nd.name, nd.inputs) for nd in r.graph.nodes] == [
        ("abs1", ["x"]), ("abs2", ["b"]), ("relu", ["c"])]

    # negative: Abs(Abs(x)) whose result is a graph output is unchanged
    g = IR.Graph(name="absout")
    g.add_input("x", "f16", (2,))
    g.add_value("a", "f16", (2,))
    g.add_node("Abs", ["x"], ["a"])
    g.add_value("b", "f16", (2,))
    g.add_node("Abs", ["a"], ["b"])
    g.add_value("r", "f16", (2,))
    g.add_node("Relu", ["b"], ["r"])
    g.add_output("b")
    g.add_output("r")
    r = P.algebraic_simplify(g)
    assert r.stats["simplified_nodes"] == 0, r.stats

    # negative: fp8 is skipped
    g = IR.Graph(name="absfp8")
    g.add_input("x", "fp8", (2,))
    g.add_value("a", "fp8", (2,))
    g.add_node("Abs", ["x"], ["a"])
    g.add_value("b", "fp8", (2,))
    g.add_node("Abs", ["a"], ["b"])
    g.add_value("r", "fp8", (2,))
    g.add_node("Relu", ["b"], ["r"])
    g.add_output("r")
    r = P.algebraic_simplify(g)
    assert r.stats["simplified_nodes"] == 0, r.stats


def test_identity_elimination():
    g = IR.Graph(name="ident")
    g.add_input("x", "f16", (2, 3, 4))
    g.add_value("r", "f16", (2, 3, 4))
    g.add_node("Reshape", ["x"], ["r"], attrs={"shape": [2, 3, 4]}, name="r0")
    g.add_value("t", "f16", (2, 3, 4))
    g.add_node("Transpose", ["r"], ["t"], attrs={"perm": [0, 1, 2]}, name="t0")
    g.add_value("c", "f16", (2, 3, 4))
    g.add_node("Concat", ["t"], ["c"], attrs={"axis": 0}, name="c0")
    g.add_value("s", "f16", (2, 3, 4))
    g.add_node("Split", ["c"], ["s"], attrs={"axis": 0, "split": [2]}, name="s0")
    g.add_value("fl", "f16", (6, 4))
    g.add_node("Flatten", ["s"], ["fl"], attrs={"axis": 2}, name="f0")
    g.add_output("fl")
    assert P.verify_shapes(g) == []
    r = P.eliminate_identity_reshape(g)
    assert r.stats["identity_removed"] == 4, r.stats
    assert r.stats["by_op"] == {"Reshape": 1, "Transpose": 1, "Concat": 1, "Split": 1}
    assert [nd.op for nd in r.graph.nodes] == ["Flatten"]
    assert r.graph.nodes[0].inputs == ["x"]

    # identity node producing a graph output is kept
    g = IR.Graph(name="identout")
    g.add_input("x", "f16", (2, 3))
    g.add_value("r", "f16", (2, 3))
    g.add_node("Reshape", ["x"], ["r"], attrs={"shape": [2, 3]})
    g.add_output("r")
    r = P.eliminate_identity_ops(g)
    assert r.stats["identity_removed"] == 0 and len(r.graph.nodes) == 1
    # same-shape non-identity transpose must be kept
    g = IR.Graph(name="sqtrans")
    g.add_input("x", "f16", (2, 2))
    g.add_value("t", "f16", (2, 2))
    g.add_node("Transpose", ["x"], ["t"], attrs={"perm": [1, 0]})
    g.add_value("o", "f16", (2, 2))
    g.add_node("Relu", ["t"], ["o"])
    g.add_output("o")
    r = P.eliminate_identity_ops(g)
    assert r.stats["identity_removed"] == 0 and len(r.graph.nodes) == 2


def test_dce_and_fused_intermediate_recreation():
    g = _make_chain_graph()
    # unused const + dead node branch
    g.add_const("unused_c", "f16", (2,), np.array([1, 2], dtype=np.float16))
    g.add_value("dead", "f16", (2, 2))
    g.add_node("Relu", ["x"], ["dead"], name="dead_relu")
    # note: dead branch shares x; its output is unused
    fused = P.fuse_pointwise_chains(g).graph
    assert any(nd.op == P.FUSED_OP for nd in fused.nodes)
    r = P.dead_code_elimination(fused)
    assert "unused_c" not in r.graph.values
    assert "dead" not in r.graph.values
    assert all(nd.name != "dead_relu" for nd in r.graph.nodes)
    # fused intermediates removed by DCE ...
    for nm in ("a", "b", "c", "d"):
        assert nm not in r.graph.values, nm
    # ... but expand restores them from FusedPointwise attrs
    ex = P.expand_fused(r.graph)
    for nm in ("a", "b", "c", "d"):
        assert nm in ex.values
        assert ex.values[nm].dtype == "f16" and tuple(ex.values[nm].shape) == (2, 3, 4)
    # reachability: only nodes needed for out survive
    ops = [nd.op for nd in ex.nodes]
    assert ops == ["Relu", "Add", "Mul", "Clip", "Add"], ops


def test_fuse_expand_and_numeric():
    g = _make_chain_graph()
    assert P.verify_shapes(g) == []
    assert not P.has_fused_nodes(g)
    res = P.fuse_pointwise_chains(g)
    st = res.stats
    assert st["fused_groups"] == 1 and st["fused_nodes"] == 5, st
    assert st["chain_lengths"] == {"5": 1}
    fg = res.graph
    assert len(fg.nodes) == 1 and fg.nodes[0].op == P.FUSED_OP
    fn = fg.nodes[0]
    assert fn.inputs == ["x", "y", "z", "lo", "hi"], fn.inputs
    assert fn.outputs == ["out"]
    assert len(fn.attrs["ops"]) == 5
    assert P.verify_shapes(fg) == []
    # expand (without DCE) restores original node sequence
    ex = P.expand_fused(fg)
    assert ex.nodes and len(ex.nodes) == 5
    assert P.verify_shapes(ex) == []
    _graph_equiv(g, ex)
    # expand is a no-op on non-fused graphs
    ex2 = P.expand_fused(g)
    _graph_equiv(g, ex2)

    # numeric bitwise equality (original vs fuse -> DCE -> expand)
    rng = np.random.default_rng(1234)
    for seed in range(3):
        env = {
            "x": rng.standard_normal((2, 3, 4)).astype(np.float16),
            "y": rng.standard_normal((2, 3, 4)).astype(np.float16),
            "z": rng.standard_normal((2, 3, 4)).astype(np.float16),
        }
        before = _eval_graph(g, env)["out"]
        dce = P.dead_code_elimination(fg)
        ex3 = P.expand_fused(dce.graph)
        after = _eval_graph(ex3, env)["out"]
        assert _bits(before) == _bits(after), "seed %d numeric mismatch" % seed
        # also evaluating original vs tune? enough: expand-after-DCE == original


def test_fuse_boundaries():
    # fan-out intermediate -> no fusion (each chain length 1)
    g = IR.Graph(name="fanout")
    g.add_input("x", "f16", (2, 3))
    g.add_value("a", "f16", (2, 3))
    g.add_node("Relu", ["x"], ["a"])
    g.add_value("b", "f16", (2, 3))
    g.add_node("Neg", ["a"], ["b"])
    g.add_value("c", "f16", (2, 3))
    g.add_node("Abs", ["a"], ["c"])
    g.add_output("b")
    g.add_output("c")
    r = P.fuse_pointwise_chains(g)
    assert r.stats["fused_groups"] == 0 and len(r.graph.nodes) == 3

    # graph output intermediate stops chain
    g = IR.Graph(name="outmid")
    g.add_input("x", "f16", (2, 3))
    g.add_value("a", "f16", (2, 3))
    g.add_node("Relu", ["x"], ["a"])
    g.add_value("b", "f16", (2, 3))
    g.add_node("Neg", ["a"], ["b"])
    g.add_output("a")
    g.add_output("b")
    r = P.fuse_pointwise_chains(g)
    assert r.stats["fused_groups"] == 0

    # chain ending in a graph output DOES fuse
    g = IR.Graph(name="outend")
    g.add_input("x", "f16", (2, 3))
    g.add_value("a", "f16", (2, 3))
    g.add_node("Relu", ["x"], ["a"])
    g.add_value("b", "f16", (2, 3))
    g.add_node("Neg", ["a"], ["b"])
    g.add_output("b")
    r = P.fuse_pointwise_chains(g)
    assert r.stats["fused_groups"] == 1 and r.stats["fused_nodes"] == 2
    assert P.expand_fused(r.graph).verify() == []
    _graph_equiv(g, P.expand_fused(r.graph))

    # broadcasting external input allowed; non-fusable op stops the chain
    g = IR.Graph(name="bcast")
    g.add_input("x", "f16", (2, 3))
    g.add_input("y", "f16", (2, 3))
    g.add_const("bias", "f16", (1, 3), np.zeros((1, 3), dtype=np.float16))
    g.add_value("a", "f16", (2, 3))
    g.add_node("Add", ["x", "y"], ["a"])
    g.add_value("b", "f16", (2, 3))
    g.add_node("Relu", ["a"], ["b"])
    g.add_value("c", "f16", (2, 3))
    g.add_node("Add", ["b", "bias"], ["c"])
    g.add_value("out", "f16", (2, 3))
    g.add_node("Softmax", ["c"], ["out"])
    g.add_output("out")
    assert P.verify_shapes(g) == []
    r = P.fuse_pointwise_chains(g)
    assert r.stats["fused_groups"] == 1 and r.stats["fused_nodes"] == 3, r.stats
    fn = [nd for nd in r.graph.nodes if nd.op == P.FUSED_OP][0]
    assert fn.inputs == ["x", "y", "bias"] and fn.outputs == ["c"], (fn.inputs, fn.outputs)
    _graph_equiv(g, P.expand_fused(r.graph))


def test_fuse_mixed_dtype_not_fused():
    g = IR.Graph(name="mixed")
    g.add_input("x", "f16", (2, 3))
    g.add_input("y", "f32", (2, 3))
    g.add_value("a", "f16", (2, 3))
    g.add_node("Relu", ["x"], ["a"])
    g.add_value("b", "f16", (2, 3))
    g.add_node("Neg", ["a"], ["b"])
    g.add_value("out", "f16", (2, 3))
    g.add_node("Abs", ["b"], ["out"])
    g.add_output("out")
    r = P.fuse_pointwise_chains(g)
    assert r.stats["fused_groups"] == 1 and r.stats["fused_nodes"] == 3
    # int graph: fusion refuses non-float dtypes
    g = IR.Graph(name="intg")
    g.add_input("x", "i32", (2, 3))
    g.add_value("a", "i32", (2, 3))
    g.add_node("Relu", ["x"], ["a"])
    g.add_value("b", "i32", (2, 3))
    g.add_node("Neg", ["a"], ["b"])
    g.add_output("b")
    # Relu/Neg on i32 are not valid in lowering char; _is_fusable_node checks float kind
    r = P.fuse_pointwise_chains(g)
    assert r.stats["fused_groups"] == 0


def _make_conv_affine_graph(final_output: bool = False):
    """f32 Conv -> BN -> Mul(per-channel const) -> Add(per-channel const) [-> Relu]."""
    rng = np.random.default_rng(7)
    w = rng.normal(size=(3, 2, 3, 3)).astype(np.float32)
    scale = np.array([1.5, 0.5, 2.0], dtype=np.float32)
    bbn = np.array([0.1, -0.2, 0.3], dtype=np.float32)
    mean = np.array([0.2, 0.1, -0.15], dtype=np.float32)
    var = np.array([0.5, 1.2, 2.0], dtype=np.float32)
    eps = 1e-5
    mv = np.array([1.2, 0.8, -0.5], dtype=np.float32).reshape(3, 1, 1)
    av = np.array([0.05, -0.1, 0.25], dtype=np.float32).reshape(3, 1, 1)
    g = IR.Graph(name="conv_affine")
    g.add_input("x", "f32", (1, 2, 4, 4))
    g.add_const("w", "f32", w.shape, w)
    g.add_value("y", "f32", (1, 3, 4, 4))
    g.add_node("Conv", ["x", "w"], ["y"],
               attrs={"strides": [1, 1], "pads": [1, 1, 1, 1], "dilations": [1, 1],
                      "kernel_shape": [3, 3], "group": 1, "auto_pad": "NOTSET"},
               name="Conv_0")
    g.add_const("bn_scale", "f32", scale.shape, scale)
    g.add_const("bn_bias", "f32", bbn.shape, bbn)
    g.add_const("bn_mean", "f32", mean.shape, mean)
    g.add_const("bn_var", "f32", var.shape, var)
    g.add_value("z", "f32", (1, 3, 4, 4))
    g.add_node("BatchNormalization", ["y", "bn_scale", "bn_bias", "bn_mean", "bn_var"], ["z"],
               attrs={"epsilon": eps}, name="bn0")
    g.add_const("mul_c", "f32", mv.shape, mv)
    g.add_const("add_c", "f32", av.shape, av)
    g.add_value("w1", "f32", (1, 3, 4, 4))
    g.add_node("Mul", ["z", "mul_c"], ["w1"], name="mul0")
    g.add_value("q", "f32", (1, 3, 4, 4))
    g.add_node("Add", ["w1", "add_c"], ["q"], name="add0")
    if final_output:
        g.add_output("q")
    else:
        g.add_value("out", "f32", (1, 3, 4, 4))
        g.add_node("Relu", ["q"], ["out"], name="relu0")
        g.add_output("out")
    # expected f32 folded weights/bias (same operation order as the pass)
    var_eps = (var + eps).astype(np.float32)
    inv = (1.0 / np.sqrt(var_eps)).astype(np.float32)
    sc = (scale * inv).astype(np.float32)
    sh = (bbn - mean * sc).astype(np.float32)
    w2 = (w * sc.reshape(3, 1, 1, 1)).astype(np.float32)
    b2 = (np.zeros(3, dtype=np.float32) * sc + sh).astype(np.float32)
    w3 = (w2 * mv.reshape(3, 1, 1, 1)).astype(np.float32)
    b3 = (b2 * mv.reshape(3)).astype(np.float32)
    b4 = (b3 + av.reshape(3)).astype(np.float32)
    return g, w3, b4


def test_conv_affine_unit():
    g, w_exp, b_exp = _make_conv_affine_graph()
    before = g.to_json(indent=None)
    r = P.fold_conv_affine(g)
    assert g.to_json(indent=None) == before, "fold_conv_affine mutated its input"
    gg = r.graph
    assert [nd.op for nd in gg.nodes] == ["Conv", "Relu"], [nd.op for nd in gg.nodes]
    assert gg.outputs == ["out"]
    conv = gg.nodes[0]
    assert conv.outputs == ["q"], conv.outputs
    assert conv.attrs["pads"] == [1, 1, 1, 1] and conv.attrs["strides"] == [1, 1]
    wname, bname = conv.inputs[1], conv.inputs[2]
    assert wname.startswith("K_affine_w_Conv_0") and bname.startswith("K_affine_b_Conv_0"), conv.inputs
    wv = gg.values[wname]
    bv = gg.values[bname]
    assert wv.dtype == "f32" and wv.shape == (3, 2, 3, 3), (wv.dtype, wv.shape)
    assert bv.dtype == "f32" and bv.shape == (3,), (bv.dtype, bv.shape)
    assert _bits(_dec(gg, wname)) == _bits(w_exp), "folded weight mismatch"
    assert _bits(_dec(gg, bname)) == _bits(b_exp), "folded bias mismatch"
    # removed intermediate values are gone, graph still valid
    for nm in ("z", "w1", "bn_scale", "mul_c", "add_c"):
        assert nm not in gg.values, nm
    assert gg.verify() == []
    assert P.verify_shapes(gg) == []
    st = r.stats
    assert st["affine_folded_groups"] == 1 and st["affine_removed_nodes"] == 3, st
    assert st["affine_folded_bn"] == 1 and st["affine_folded_mul"] == 1
    assert st["affine_folded_add"] == 1

    # final output is the Add output itself: allowed, output name kept
    g, w_exp, b_exp = _make_conv_affine_graph(final_output=True)
    r = P.fold_conv_affine(g)
    gg = r.graph
    assert [nd.op for nd in gg.nodes] == ["Conv"]
    assert gg.outputs == ["q"] and gg.nodes[0].outputs == ["q"]
    assert _bits(_dec(gg, gg.nodes[0].inputs[2])) == _bits(b_exp)
    assert gg.verify() == [] and P.verify_shapes(gg) == []


def test_conv_affine_f16():
    """f16 node dtype: new weight const stored as f16, bias as f32."""
    w = (np.arange(18, dtype=np.float32).reshape(2, 1, 3, 3) - 9.0).astype(np.float16)
    mul_c = np.array([0.5, -0.25], dtype=np.float16).reshape(2, 1, 1)
    add_c = np.array([0.125, 0.5], dtype=np.float16).reshape(2, 1, 1)
    g = IR.Graph(name="conv_affine_f16")
    g.add_input("x", "f16", (1, 1, 4, 4))
    g.add_const("w", "f16", w.shape, w)
    g.add_value("y", "f16", (1, 2, 4, 4))
    g.add_node("Conv", ["x", "w"], ["y"], attrs={"pads": [1, 1, 1, 1]}, name="conv_f16")
    g.add_const("bn_scale", "f16", (2,), np.ones(2, np.float16))
    g.add_const("bn_bias", "f16", (2,), np.zeros(2, np.float16))
    g.add_const("bn_mean", "f16", (2,), np.zeros(2, np.float16))
    g.add_const("bn_var", "f16", (2,), np.ones(2, np.float16))
    g.add_value("z", "f16", (1, 2, 4, 4))
    g.add_node("BatchNormalization", ["y", "bn_scale", "bn_bias", "bn_mean", "bn_var"], ["z"],
               attrs={"epsilon": 1e-5}, name="bn0")
    g.add_const("mul_c", "f16", mul_c.shape, mul_c)
    g.add_const("add_c", "f16", add_c.shape, add_c)
    g.add_value("w1", "f16", (1, 2, 4, 4))
    g.add_node("Mul", ["z", "mul_c"], ["w1"], name="mul0")
    g.add_value("q", "f16", (1, 2, 4, 4))
    g.add_node("Add", ["w1", "add_c"], ["q"], name="add0")
    g.add_value("out", "f16", (1, 2, 4, 4))
    g.add_node("Relu", ["q"], ["out"], name="relu0")
    g.add_output("out")
    r = P.fold_conv_affine(g)
    gg = r.graph
    assert [nd.op for nd in gg.nodes] == ["Conv", "Relu"], [nd.op for nd in gg.nodes]
    conv = gg.nodes[0]
    wname, bname = conv.inputs[1], conv.inputs[2]
    assert gg.values[wname].dtype == "f16" and gg.values[bname].dtype == "f32"
    inv = (1.0 / np.sqrt((np.ones(2, np.float32) + 1e-5).astype(np.float32))).astype(np.float32)
    w_exp = (w.astype(np.float32) * inv.reshape(2, 1, 1, 1)).astype(np.float32)
    w_exp = (w_exp * mul_c.astype(np.float32).reshape(2, 1, 1, 1)).astype(np.float32)
    b_exp = add_c.astype(np.float32).reshape(2)
    assert _bits(_dec(gg, wname)) == _bits(w_exp.astype(np.float16))
    assert _bits(_dec(gg, bname)) == _bits(b_exp)
    assert gg.verify() == [] and P.verify_shapes(gg) == []


def test_conv_affine_skips():
    # note: the helper builds Mul/Add after BN; here we replace the Mul
    # const with a spatially varying tensor -> not per-channel -> skip.
    g, _, _ = _make_conv_affine_graph()
    spatial = np.arange(16, dtype=np.float32).reshape(1, 1, 4, 4)
    g.values["mul_c"] = IR.Value(name="mul_c", dtype="f32", shape=spatial.shape,
                                 layout=None, const=IR.array_to_bytes(spatial, "f32"), meta={})
    before = g.to_json(indent=None)
    r = P.fold_conv_affine(g)
    assert r.stats["affine_folded_groups"] == 0 and r.stats["affine_skipped"] >= 1
    assert r.graph.to_json(indent=None) == before

    # non-finite BN param -> skip
    g, _, _ = _make_conv_affine_graph()
    bad = np.array([1.0, np.nan, 1.0], dtype=np.float32)
    g.values["bn_scale"] = IR.Value(name="bn_scale", dtype="f32", shape=(3,),
                                    layout=None, const=IR.array_to_bytes(bad, "f32"), meta={})
    before = g.to_json(indent=None)
    r = P.fold_conv_affine(g)
    assert r.stats["affine_folded_groups"] == 0
    assert r.graph.to_json(indent=None) == before

    # BN followed directly by Relu (no Mul/Add): leave BN to the lowerer
    g, _, _ = _make_conv_affine_graph()
    g.nodes = [nd for nd in g.nodes if nd.op not in ("Mul", "Add", "Relu")]
    for nm in ("w1", "q", "mul_c", "add_c", "out"):
        g.values.pop(nm, None)
    g.add_value("out", "f32", (1, 3, 4, 4))
    g.add_node("Relu", ["z"], ["out"], name="relu0")
    g.outputs = ["out"]
    before = g.to_json(indent=None)
    r = P.fold_conv_affine(g)
    assert r.stats["affine_folded_groups"] == 0
    assert [nd.op for nd in r.graph.nodes] == ["Conv", "BatchNormalization", "Relu"]
    assert r.graph.to_json(indent=None) == before

    # scalar Mul/Add constants are uniform per-channel -> accepted
    g, _, _ = _make_conv_affine_graph()
    g.values["mul_c"] = IR.Value(name="mul_c", dtype="f32", shape=(1,), layout=None,
                                 const=IR.array_to_bytes(np.array([0.5], np.float32), "f32"), meta={})
    r = P.fold_conv_affine(g)
    assert r.stats["affine_folded_groups"] == 1, r.stats
    conv = r.graph.nodes[0]
    wv = _dec(r.graph, conv.inputs[1])
    bv = _dec(r.graph, conv.inputs[2])
    rng = np.random.default_rng(7)
    w = rng.normal(size=(3, 2, 3, 3)).astype(np.float32)
    scale = np.array([1.5, 0.5, 2.0], dtype=np.float32)
    bbn = np.array([0.1, -0.2, 0.3], dtype=np.float32)
    mean = np.array([0.2, 0.1, -0.15], dtype=np.float32)
    var = np.array([0.5, 1.2, 2.0], dtype=np.float32)
    av = np.array([0.05, -0.1, 0.25], dtype=np.float32)
    inv = (1.0 / np.sqrt((var + 1e-5).astype(np.float32))).astype(np.float32)
    sc = (scale * inv).astype(np.float32)
    sh = (bbn - mean * sc).astype(np.float32)
    want_w = (w * sc.reshape(3, 1, 1, 1) * np.float32(0.5)).astype(np.float32)
    want_b = ((sh * np.float32(0.5)).astype(np.float32) + av).astype(np.float32)
    assert _bits(wv) == _bits(want_w)
    assert _bits(bv) == _bits(want_b)


def test_conv_affine_pipeline_and_ordering():
    g, w_exp, b_exp = _make_conv_affine_graph()
    # default passes never include conv_affine
    assert "conv_affine" not in P.DEFAULT_PASSES
    r0 = P.optimize_graph(g)
    assert "conv_affine" not in r0.stats["passes"]
    assert not any(nm.startswith("K_affine_") for nm in r0.graph.values)
    assert any(nd.op == "BatchNormalization" for nd in r0.graph.nodes)
    # explicit pass list: conv_affine is auto-moved before fuse even if listed later
    r1 = P.optimize_graph(g, passes=["fuse", "conv_affine", "dce", "fold", "simplify", "identity"])
    assert r1.stats["passes"]["conv_affine"]["affine_folded_groups"] == 1, r1.stats["passes"]
    assert r1.stats["requested_passes"].index("conv_affine") < r1.stats["requested_passes"].index("fuse")
    assert r1.applied == ["conv_affine", "fuse"] or r1.applied[0] == "conv_affine", r1.applied
    assert r1.graph.verify() == [] and P.verify_shapes(r1.graph) == []
    assert not any(nd.op == "BatchNormalization" for nd in r1.graph.nodes)
    # expand_fused reproduces a lowering-ready graph with identical values
    exp = P.expand_fused(r1.graph)
    assert not P.has_fused_nodes(exp) and P.verify_shapes(exp) == []
    conv = [nd for nd in r1.graph.nodes if nd.op == "Conv"][0]
    assert _bits(_dec(r1.graph, conv.inputs[1])) == _bits(w_exp)
    assert _bits(_dec(r1.graph, conv.inputs[2])) == _bits(b_exp)
    # idempotent: running conv_affine again changes nothing
    r2 = P.fold_conv_affine(r1.graph)
    assert r2.stats["affine_folded_groups"] == 0


def test_conv_affine_densenet_local():
    path = MODELS / "densenet121.onnx"
    if not path.exists():
        return
    import xmnpu_compile as XC
    import xmnpu_e2e_model as EM
    case = EM.default_case("densenet121")
    golden, _ = EM.load_golden_checked(case)
    base = XC.compile_model(str(path), precision="f16", default_batch=1)
    opt = XC.compile_model(str(path), precision="f16", default_batch=1, run_reference=True,
                           optimize=True, passes=list(P.AFFINE_PASSES))
    assert base.status == "ok" and opt.status == "ok", (base.status, opt.status)
    assert "optimization" not in base.report
    st = opt.report["optimization"]["stats"]["passes"]["conv_affine"]
    assert st["affine_folded_groups"] >= 50, st
    assert st["affine_removed_nodes"] >= 150, st
    n_base = sum(1 for ln in base.compiled["plan"].splitlines() if ln.startswith("node "))
    n_opt = sum(1 for ln in opt.compiled["plan"].splitlines() if ln.startswith("node "))
    assert n_opt < n_base, (n_base, n_opt)
    parts = EM.extract_compile_parts(opt, str(path), str(SCRATCH))
    contract = EM.build_io_contract(parts.get("io_layout"), golden["inputs"], golden["outputs"],
                                    precision="f16", spec=case.spec)
    binding = EM.bind_io_buffers(contract, parts["compiled"], parts["legacy_ir"])
    local = EM.run_local(contract, golden["inputs"], golden["outputs"], binding,
                         parts["compiled"], parts["legacy_ir"], precision="f16",
                         strict_ulp=False, model_id="densenet121")
    assert local.get("ok") is True, (local.get("ok"), local.get("fail_count"), local.get("max_abs"))
    assert local.get("fail_count") == 0, (local.get("fail_count"), local.get("max_abs"))


def test_optimize_pipeline_and_optin():
    import xmnpu_onnx_importer as IM
    g = IM.import_onnx(str(MODELS / "mnist.onnx"), default_batch=1)
    before = g.to_json(indent=None)
    r1 = P.optimize_graph(g)
    r2 = P.optimize_graph(g)
    assert g.to_json(indent=None) == before, "optimize_graph mutated its input"
    assert r1.graph.to_json(indent=None) == r2.graph.to_json(indent=None), "non-deterministic"
    assert "xmnpu_passes" in r1.graph.metadata
    assert r1.graph.verify() == []
    assert len(r1.graph.nodes) <= len(g.nodes)
    assert r1.stats["input"]["nodes"] == len(g.nodes)
    assert r1.stats["output"]["nodes"] == len(r1.graph.nodes)
    assert "dce" in r1.applied
    # strict=False returns diagnostics on an invalid graph without raising
    bad = IR.Graph(name="bad")
    bad.add_input("x", "f16", (2, 3))
    bad.add_input("y", "f16", (4,))
    bad.add_value("o", "f16", (2, 3))
    bad.add_node("Add", ["x", "y"], ["o"])
    bad.add_output("o")
    rbad = P.optimize_graph(bad, strict=False)
    assert rbad.diagnostics and any(d.code == "E_SHAPE_INFER" for d in rbad.diagnostics)
    assert rbad.applied == []
    try:
        P.optimize_graph(bad, strict=True)
        raise AssertionError("expected XmnpuError")
    except IR.XmnpuError as exc:
        assert any(d.code == "E_SHAPE_INFER" for d in exc.diagnostics)
    # unknown pass -> E_ATTR_VALUE
    try:
        P.optimize_graph(g, passes=["bogus"])
        raise AssertionError("expected XmnpuError")
    except IR.XmnpuError as exc:
        assert exc.code == "E_ATTR_VALUE"
    # explicit pass subset: no fuse
    r3 = P.optimize_graph(g, passes=["fold", "simplify", "identity"])
    assert all(nd.op != P.FUSED_OP for nd in r3.graph.nodes)
    assert "dce" not in r3.stats["passes"]


def test_unregistered_fused_op_fallback():
    g = _make_chain_graph()
    saved = IR.IR_OPS.pop(P.FUSED_OP, None)
    assert saved is not None
    try:
        res = P.optimize_graph(g)
        assert not P.has_fused_nodes(res.graph)
        assert any("fusion skipped" in n for n in res.notes), res.notes
        try:
            P.fuse_pointwise_chains(g)
            raise AssertionError("expected XmnpuError")
        except IR.XmnpuError as exc:
            assert exc.code == "E_UNSUPPORTED_OP"
    finally:
        IR.IR_OPS[P.FUSED_OP] = saved
    # restored -> works again
    assert P.fuse_pointwise_chains(g).stats["fused_groups"] == 1


def _compile_pair(name: str) -> Tuple[Any, Any]:
    import xmnpu_compile as XC
    path = MODELS / (name + ".onnx")
    base = XC.compile_model(str(path), precision="f16", default_batch=1, run_reference=True)
    opt = XC.compile_model(str(path), precision="f16", default_batch=1, run_reference=True,
                           optimize=True)
    return base, opt


def test_compile_default_sha_and_optin():
    import xmnpu_compile as XC
    path = MODELS / "mnist.onnx"
    base = XC.compile_model(str(path), precision="f16", default_batch=1)
    sha = hashlib.sha256(base.compiled["plan"].encode("utf-8")).hexdigest()
    assert sha == "5c650c473905b449a04e03c9f709d9602274241a0437d5c2beac8123142393f4", sha
    assert "optimization" not in base.report and "memplan" not in base.report
    p2 = MODELS / "super_resolution.onnx"
    base2 = XC.compile_model(str(p2), precision="f16", default_batch=1)
    sha2 = hashlib.sha256(base2.compiled["plan"].encode("utf-8")).hexdigest()
    assert sha2 == "baa804278ab745daf6bb05ad5639dc6e78329d2bfe17a2c6637f6e9b428d673d", sha2
    # --opt CLI smoke (JSON)
    with tempfile.TemporaryDirectory() as td:
        outs = os.path.join(td, "out")
        proc = subprocess.run(
            [sys.executable, str(TOOLS / "xmnpu_compile.py"), str(path),
             "--precision", "f16", "--default-batch", "1", "--opt", "--json", "--out", outs],
            cwd=str(ROOT), capture_output=True, text=True, timeout=120)
        assert proc.returncode == 0, proc.stderr[-500:]
        rep = json.loads(proc.stdout)
        assert rep["status"] == "ok" and "optimization" in rep
        assert rep["optimization"]["stats"]["input"]["nodes"] == 11
        assert os.path.isfile(os.path.join(outs, "plan.xkg"))
    # bad --passes -> E_ATTR_VALUE exit 2
    proc = subprocess.run(
        [sys.executable, str(TOOLS / "xmnpu_compile.py"), str(path),
         "--precision", "f16", "--default-batch", "1", "--opt", "--passes", "bogus"],
        cwd=str(ROOT), capture_output=True, text=True, timeout=120)
    assert proc.returncode == 2 and "E_ATTR_VALUE" in proc.stderr, (proc.returncode, proc.stderr)


def test_e2e_local_models_bitwise():
    cases = ["mnist", "super_resolution", "emotion_ferplus", "googlenet", "mobilenetv2"]
    for nm in cases:
        if not (MODELS / (nm + ".onnx")).exists():
            continue
        base, opt = _compile_pair(nm)
        assert base.status == "ok" and opt.status == "ok", (nm, base.status, opt.status)
        assert base.outputs_fnv64 and base.outputs_fnv64 == opt.outputs_fnv64, (
            nm, base.outputs_fnv64, opt.outputs_fnv64)
        assert "optimization" in opt.report and "optimization" not in base.report
        assert "memplan" not in opt.report
        ob = opt.report["optimization"]
        assert ob["stats"]["output"]["nodes"] <= ob["stats"]["input"]["nodes"]
        # expanded graph must be valid + equal reference
        if ob.get("expand_fused"):
            assert ob["expand_fused"]["expanded_nodes"] >= ob["stats"]["passes"]["fuse"]["fused_nodes"]
        # compile has not touched any device path


def test_cli_passes_json_and_errors():
    path = MODELS / "super_resolution.onnx"
    with tempfile.TemporaryDirectory() as td:
        out_ir = os.path.join(td, "opt.json")
        exp_ir = os.path.join(td, "exp.json")
        proc = subprocess.run(
            [sys.executable, str(TOOLS / "xmnpu_passes.py"), str(path),
             "--default-batch", "1", "--json", "--out", out_ir, "--out-expanded", exp_ir],
            cwd=str(ROOT), capture_output=True, text=True, timeout=120)
        assert proc.returncode == 0, proc.stderr[-800:]
        d = json.loads(proc.stdout)
        assert d["stats"]["input"]["nodes"] == 10
        assert "passes" in d["stats"]
        g = IR.Graph.load(out_ir)
        assert g.verify() == []
        ge = IR.Graph.load(exp_ir)
        assert ge.verify() == [] and not P.has_fused_nodes(ge)
    proc = subprocess.run(
        [sys.executable, str(TOOLS / "xmnpu_passes.py"), str(path),
         "--default-batch", "1", "--passes", "nope", "--json"],
        cwd=str(ROOT), capture_output=True, text=True, timeout=120)
    assert proc.returncode == 2
    assert json.loads(proc.stdout)["error"]["code"] == "E_ATTR_VALUE"
    proc = subprocess.run(
        [sys.executable, str(TOOLS / "xmnpu_passes.py"), "/nonexistent/model.onnx", "--json"],
        cwd=str(ROOT), capture_output=True, text=True, timeout=120)
    assert proc.returncode == 2


def test_diagnostic_codes_all_known():
    # every diagnostic emitted by our passes must use an E_* code known to IR
    known = set(IR.DIAGNOSTIC_CODES) | {"E_INTERNAL"}
    assert all(c.startswith("E_") for c in known)
    assert {"E_SHAPE_INFER", "E_DTYPE", "E_ATTR_VALUE", "E_GRAPH",
            "E_UNSUPPORTED_OP", "E_DYNAMIC_SHAPE"} <= known


# ===========================================================================
# qdq_conv opt-in pass tests (P3 fusion prototype)
# ===========================================================================
def _make_qdq_conv_graph(seed: int = 7, with_bias: bool = True,
                         exact_weights: bool = True):
    """Build a QDQ + f32 Conv + QDQ graph that is eligible for qdq_conv."""
    rng = np.random.default_rng(seed)
    C, OC, H, W, K = 2, 3, 6, 6, 3
    xs = np.float32(0.05)
    ys = np.float32(0.07)
    w_scale = np.array([0.01, 0.02, 0.015], dtype=np.float32)
    if exact_weights:
        w_int = rng.integers(-4, 5, size=(OC, C, K, K)).astype(np.int8)
        w = (w_int.astype(np.float32) * w_scale[:, None, None, None]).astype(np.float32)
        b_int = rng.integers(-3, 4, size=(OC,)).astype(np.int64)
        b = (b_int.astype(np.float64) * (float(xs) * w_scale)).astype(np.float32)
    else:
        w = rng.normal(size=(OC, C, K, K)).astype(np.float32) * np.float32(0.35)
        b = rng.normal(size=(OC,)).astype(np.float32) * np.float32(0.1)
    x = rng.uniform(-0.8, 0.8, size=(1, C, H, W)).astype(np.float32)

    g = IR.Graph(name="qdq_conv")
    g.add_input("x", "f32", (1, C, H, W))
    g.add_const("xs", "f32", (1,), [float(xs)])
    g.add_const("xzp", "i8", (1,), [0])
    g.add_value("qx", "i8", (1, C, H, W))
    g.add_node("QuantizeLinear", ["x", "xs", "xzp"], ["qx"], name="q0")
    g.add_value("xdq", "f32", (1, C, H, W))
    g.add_node("DequantizeLinear", ["qx", "xs", "xzp"], ["xdq"], name="d0")
    g.add_const("w", "f32", tuple(w.shape), w)
    out_shape = (1, OC, H, W)
    g.add_value("conv_out", "f32", out_shape)
    conv_inputs = ["xdq", "w"]
    if with_bias:
        g.add_const("b", "f32", (OC,), b)
        conv_inputs.append("b")
    g.add_node("Conv", conv_inputs, ["conv_out"],
               attrs={"strides": [1, 1], "pads": [1, 1, 1, 1],
                      "dilations": [1, 1], "kernel_shape": [K, K],
                      "group": 1, "auto_pad": "NOTSET"},
               name="conv0")
    g.add_const("ys", "f32", (1,), [float(ys)])
    g.add_const("yzp", "i8", (1,), [0])
    g.add_value("qy", "i8", out_shape)
    g.add_node("QuantizeLinear", ["conv_out", "ys", "yzp"], ["qy"], name="q1")
    g.add_value("ydq", "f32", out_shape)
    g.add_node("DequantizeLinear", ["qy", "ys", "yzp"], ["ydq"], name="d1")
    g.add_output("ydq")
    return g, float(xs), float(ys), w_scale, w, b if with_bias else None, x


def _conv2d_f32(x, w, b, pads):
    N, C, H, W = x.shape
    OC, _, KH, KW = w.shape
    ph0, pw0, ph1, pw1 = pads
    H2 = (H + ph0 + ph1 - KH) // 1 + 1
    W2 = (W + pw0 + pw1 - KW) // 1 + 1
    out = np.zeros((N, OC, H2, W2), dtype=np.float64)
    xp = np.pad(x.astype(np.float64), ((0, 0), (0, 0), (ph0, ph1), (pw0, pw1)))
    for n in range(N):
        for oc in range(OC):
            for i in range(H2):
                for j in range(W2):
                    acc = 0.0
                    for c in range(C):
                        for kh in range(KH):
                            for kw in range(KW):
                                acc += xp[n, c, i + kh, j + kw] * float(w[oc, c, kh, kw])
                    if b is not None:
                        acc += float(b[oc])
                    out[n, oc, i, j] = acc
    return out.astype(np.float32)


def test_qdq_conv_optin_and_rewrite():
    g, xs, ys, w_scale, w, b, x = _make_qdq_conv_graph()
    before = g.to_json(indent=None)
    r = P.optimize_graph(g, passes=["qdq_conv", "dce"])
    assert g.to_json(indent=None) == before, "optimize_graph mutated input"
    assert "qdq_conv" in r.stats["passes"], r.stats
    st = r.stats["passes"]["qdq_conv"]
    assert st.get("qdq_conv_fused", 0) == 1, st
    assert st.get("qdq_conv_removed_nodes", 0) == 3, st
    assert any(nd.op == "QLinearConv" for nd in r.graph.nodes), [nd.op for nd in r.graph.nodes]
    assert not any(nd.op == "Conv" for nd in r.graph.nodes), [nd.op for nd in r.graph.nodes]
    assert r.graph.verify() == [], r.graph.verify()
    assert P.verify_shapes(r.graph) == [], P.verify_shapes(r.graph)
    g2, *_ = _make_qdq_conv_graph(seed=9)
    r0 = P.optimize_graph(g2)
    assert not any(nd.op == "QLinearConv" for nd in r0.graph.nodes)
    assert "qdq_conv" not in r0.stats["passes"]


def test_qdq_conv_lowering():
    import xmnpu_lowering as L
    g, *_ = _make_qdq_conv_graph(seed=11)
    r = P.optimize_graph(g, passes=["qdq_conv", "dce"])
    assert r.stats["passes"]["qdq_conv"].get("qdq_conv_fused", 0) == 1
    lr = L.lower_graph(r.graph, precision="f32")
    assert not lr.diagnostics, lr.diagnostics
    ops = [n.get("op") for n in lr.legacy_ir.get("nodes", [])]
    assert ops == ["quant_u8_f32", "qconv_i8", "dequant_u8_f32"], ops


def test_qdq_conv_numeric_tolerance():
    g, xs, ys, w_scale, w, b, x = _make_qdq_conv_graph(seed=21, with_bias=True)
    qx = np.clip(np.rint(x / np.float32(xs)), -128, 127).astype(np.int8)
    xdq = (qx.astype(np.float32) * np.float32(xs))
    conv = _conv2d_f32(xdq, w, b, [1, 1, 1, 1])
    qy_orig = np.clip(np.rint(conv / np.float32(ys)), -128, 127).astype(np.int8)
    x_int = qx.astype(np.int32)
    qw = np.zeros(w.shape, dtype=np.int8)
    for oc in range(w.shape[0]):
        qw[oc] = np.clip(np.rint(w[oc] / float(w_scale[oc])), -127, 127).astype(np.int8)
    bias_int = None
    if b is not None:
        bias_int = np.rint(b / (xs * w_scale)).astype(np.int64).astype(np.int32)
    N, C, H, W = x.shape
    OC, _, KH, KW = w.shape
    OH, OW = conv.shape[2], conv.shape[3]
    acc = np.zeros((N, OC, OH, OW), dtype=np.int64)
    xp = np.pad(x_int.astype(np.int64), ((0, 0), (0, 0), (1, 1), (1, 1)))
    for n in range(N):
        for oc in range(OC):
            for i in range(OH):
                for j in range(OW):
                    s = 0
                    for c in range(C):
                        for kh in range(KH):
                            for kw in range(KW):
                                s += int(xp[n, c, i + kh, j + kw]) * int(qw[oc, c, kh, kw])
                    if bias_int is not None:
                        s += int(bias_int[oc])
                    acc[n, oc, i, j] = s
    factor = (xs * w_scale / ys).astype(np.float64)
    real = acc.astype(np.float64) * factor.reshape(1, OC, 1, 1)
    qy_fused = np.clip(np.rint(real), -128, 127).astype(np.int8)
    max_unit_diff = int(np.max(np.abs(qy_orig.astype(np.int64) - qy_fused.astype(np.int64))))
    assert max_unit_diff <= 1, max_unit_diff
    g2 = IR.Graph.from_json(g.to_json())
    r = P.optimize_graph(g2, passes=["qdq_conv", "dce"])
    assert r.stats["passes"]["qdq_conv"].get("qdq_conv_fused", 0) == 1
    assert r.graph.verify() == [] and P.verify_shapes(r.graph) == []


def test_qdq_conv_skips():
    cases = []
    g, *_ = _make_qdq_conv_graph(seed=1)
    g.values["xzp"] = IR.Value(name="xzp", dtype="i8", shape=(1,), layout=None,
                               const=IR.array_to_bytes(np.array([5], dtype=np.int8), "i8"), meta={})
    cases.append(("zp", g))
    g, *_ = _make_qdq_conv_graph(seed=2)
    g.values["xs"] = IR.Value(name="xs", dtype="f32", shape=(3,), layout=None,
                               const=IR.array_to_bytes(np.array([0.05, 0.05, 0.05], dtype=np.float32), "f32"), meta={})
    cases.append(("xscale", g))
    g, *_ = _make_qdq_conv_graph(seed=3)
    for nd in g.nodes:
        if nd.op == "Conv":
            nd.attrs["pads"] = [0, 1, 2, 1]
    cases.append(("pads", g))
    g, *_ = _make_qdq_conv_graph(seed=4)
    for nm, sh in (("qx", (2, 2, 6, 6)), ("xdq", (2, 2, 6, 6)),
                   ("conv_out", (2, 3, 6, 6)), ("qy", (2, 3, 6, 6)),
                   ("ydq", (2, 3, 6, 6))):
        g.values[nm].shape = sh
    g.inputs = ["x"]
    g.values["x"].shape = (2, 2, 6, 6)
    cases.append(("batch", g))
    g, *_ = _make_qdq_conv_graph(seed=5, with_bias=False)
    w2 = np.zeros((2, 1, 3, 3), dtype=np.float32)
    g.values["w"] = IR.Value(name="w", dtype="f32", shape=w2.shape, layout=None,
                             const=IR.array_to_bytes(w2, "f32"), meta={})
    for nm, sh in (("conv_out", (1, 2, 6, 6)), ("qy", (1, 2, 6, 6)), ("ydq", (1, 2, 6, 6))):
        g.values[nm].shape = sh
    for nd in g.nodes:
        if nd.op == "Conv":
            nd.attrs["group"] = 2
            nd.attrs["kernel_shape"] = [3, 3]
    cases.append(("group", g))
    g, *_ = _make_qdq_conv_graph(seed=6)
    for nm, sh in (("conv_out", (1, 3, 3, 3)), ("qy", (1, 3, 3, 3)), ("ydq", (1, 3, 3, 3))):
        g.values[nm].shape = sh
    for nd in g.nodes:
        if nd.op == "Conv":
            nd.attrs["strides"] = [2, 2]
    cases.append(("stride", g))
    g, *_ = _make_qdq_conv_graph(seed=7)
    for nm, sh in (("conv_out", (1, 3, 4, 4)), ("qy", (1, 3, 4, 4)), ("ydq", (1, 3, 4, 4))):
        g.values[nm].shape = sh
    for nd in g.nodes:
        if nd.op == "Conv":
            nd.attrs["dilations"] = [2, 2]
    cases.append(("dilation", g))
    g, *_ = _make_qdq_conv_graph(seed=8)
    for nd in g.nodes:
        if nd.op == "Conv":
            nd.attrs["auto_pad"] = "SAME_UPPER"
    cases.append(("autopad", g))
    g, *_ = _make_qdq_conv_graph(seed=9)
    badw = np.zeros((3, 2, 3, 3), dtype=np.float32)
    badw[0, 0, 0, 0] = np.nan
    g.values["w"] = IR.Value(name="w", dtype="f32", shape=badw.shape, layout=None,
                             const=IR.array_to_bytes(badw, "f32"), meta={})
    cases.append(("nanw", g))
    g, *_ = _make_qdq_conv_graph(seed=10)
    badb = np.array([0.0, np.inf, 0.0], dtype=np.float32)
    g.values["b"] = IR.Value(name="b", dtype="f32", shape=(3,), layout=None,
                             const=IR.array_to_bytes(badb, "f32"), meta={})
    cases.append(("nanb", g))
    g, *_ = _make_qdq_conv_graph(seed=11)
    g.add_value("extra", "f32", (1, 3, 6, 6))
    g.add_node("Relu", ["conv_out"], ["extra"], name="extra_relu")
    g.add_output("extra")
    cases.append(("multiconsumer_conv", g))
    g, *_ = _make_qdq_conv_graph(seed=12)
    g.add_value("extra2", "i8", (1, 2, 6, 6))
    g.add_node("Relu", ["qx"], ["extra2"], name="extra_qx")
    g.add_output("extra2")
    cases.append(("multiconsumer_qx", g))
    g, *_ = _make_qdq_conv_graph(seed=13)
    if "xdq" not in g.outputs:
        g.outputs.append("xdq")
    cases.append(("xdq_output", g))

    for label, g in cases:
        before = g.to_json(indent=None)
        r = P.optimize_graph(g, passes=["qdq_conv", "dce"])
        assert g.to_json(indent=None) == before, label
        st = r.stats["passes"].get("qdq_conv", {})
        assert st.get("qdq_conv_fused", 0) == 0, (label, st)
        assert not any(nd.op == "QLinearConv" for nd in r.graph.nodes), label


def test_qdq_conv_gate_skips_random_weights():
    g, *_ = _make_qdq_conv_graph(seed=99, exact_weights=False)
    before = g.to_json(indent=None)
    r = P.optimize_graph(g, passes=["qdq_conv", "dce"])
    assert g.to_json(indent=None) == before
    st = r.stats["passes"].get("qdq_conv", {})
    assert st.get("qdq_conv_fused", 0) == 0, st
    assert st.get("qdq_conv_skipped", 0) >= 1, st
    assert not any(nd.op == "QLinearConv" for nd in r.graph.nodes)


def test_qdq_conv_default_not_enabled():
    g, *_ = _make_qdq_conv_graph(seed=123)
    r = P.optimize_graph(g)
    assert "qdq_conv" not in r.stats["passes"]
    assert not any(nd.op == "QLinearConv" for nd in r.graph.nodes)


TESTS: List[Callable[[], None]] = [
    test_verify_shapes_basic_ok,
    test_verify_shapes_detects_errors,
    test_verify_shapes_prepared_models,
    test_fold_arithmetic_f16,
    test_fold_structural_ops,
    test_fold_f16_bit_exact_rounding,
    test_fold_unsafe_skips,
    test_variadic_max_min_verify_and_fold_skip,
    test_simplify_rules,
    test_simplify_transpose_inverse_pairs,
    test_simplify_transpose_compose,
    test_simplify_max_min_idempotent,
    test_simplify_abs_idempotent,
    test_identity_elimination,
    test_dce_and_fused_intermediate_recreation,
    test_fuse_expand_and_numeric,
    test_fuse_boundaries,
    test_fuse_mixed_dtype_not_fused,
    test_conv_affine_unit,
    test_conv_affine_f16,
    test_conv_affine_skips,
    test_conv_affine_pipeline_and_ordering,
    test_conv_affine_densenet_local,
    test_optimize_pipeline_and_optin,
    test_unregistered_fused_op_fallback,
    test_compile_default_sha_and_optin,
    test_e2e_local_models_bitwise,
    test_cli_passes_json_and_errors,
    test_diagnostic_codes_all_known,
    test_qdq_conv_optin_and_rewrite,
    test_qdq_conv_lowering,
    test_qdq_conv_numeric_tolerance,
    test_qdq_conv_skips,
    test_qdq_conv_gate_skips_random_weights,
    test_qdq_conv_default_not_enabled,
]

# Tests that read the untracked models/prepared tree or call compile_model
# (which may need artifacts/).  --self-contained skips these so the CI
# host-local job can run the pure graph-pass suite from a clean checkout.
MODEL_DEPENDENT_TESTS = frozenset({
    "test_verify_shapes_prepared_models",
    "test_conv_affine_densenet_local",
    "test_optimize_pipeline_and_optin",
    "test_compile_default_sha_and_optin",
    "test_e2e_local_models_bitwise",
    "test_cli_passes_json_and_errors",
})


def main(argv: Optional[Sequence[str]] = None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description="Run xmnpu_passes local tests")
    ap.add_argument("-k", "--only", default=None, help="comma-separated substrings of test names")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("-v", "--verbose", action="store_true")
    ap.add_argument("--self-contained", action="store_true",
                    help="skip tests that depend on untracked models/prepared or artifacts")
    args = ap.parse_args(argv)
    tests = [(fn.__name__, fn) for fn in TESTS]
    if args.self_contained:
        tests = [(n, fn) for n, fn in tests if n not in MODEL_DEPENDENT_TESTS]
    if args.list:
        for n, _ in tests:
            print(n)
        return 0
    if args.only:
        keys = [s.strip() for s in args.only.split(",") if s.strip()]
        tests = [(n, fn) for n, fn in tests if any(k in n for k in keys)]
        if not tests:
            print("no tests match %r" % args.only, file=sys.stderr)
            return 2
    if not tests:
        print("no tests selected", file=sys.stderr)
        return 2
    failed: List[Tuple[str, str]] = []
    t0 = time.time()
    for i, (name, fn) in enumerate(tests, 1):
        s = time.time()
        try:
            fn()
            print("PASS %2d/%d %s (%.2fs)" % (i, len(tests), name, time.time() - s))
        except Exception as exc:
            print("FAIL %2d/%d %s (%.2fs): %s: %s"
                  % (i, len(tests), name, time.time() - s, type(exc).__name__, exc))
            tb = traceback.format_exc()
            if args.verbose:
                print(tb)
            failed.append((name, tb))
    print("\n%d/%d passed in %.2fs, %d failed"
          % (len(tests) - len(failed), len(tests), time.time() - t0, len(failed)))
    if failed:
        print("\nFailures:")
        for n, tb in failed:
            print("- %s: %s" % (n, tb.strip().splitlines()[-1]))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
