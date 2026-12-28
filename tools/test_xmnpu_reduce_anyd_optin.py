#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""P2 reduce_anyd_v1 opt-in 接入回归（仅主机/离线）。"""

import json
import os
import subprocess
import sys
import tempfile

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from xmnpu_ir import Graph, Value, Node, XmnpuError
from xmnpu_lowering import lower_graph, probe_lowering


def _run(cmd, cwd=None):
    p = subprocess.run(cmd, cwd=cwd or _HERE, stdout=subprocess.PIPE,
                       stderr=subprocess.STDOUT, text=True)
    return p.returncode, p.stdout


def _mk_reduce_graph(dtype, shape, mode, axes, keepdims):
    out_shape = [shape[0], 1] if (list(axes) == [1] and len(shape) == 2) else list(shape)
    op = {"sum":"ReduceSum","mean":"ReduceMean","max":"ReduceMax","min":"ReduceMin","prod":"ReduceProd"}[mode]
    return Graph(
        name="g",
        nodes=[Node(op=op, name="r", inputs=["x"], outputs=["y"],
                    attrs={"axes": list(axes), "keepdims": 1 if keepdims else 0})],
        values={
            "x": Value("x", dtype, tuple(shape)),
            "y": Value("y", dtype, tuple(out_shape)),
        },
        inputs=["x"],
        outputs=["y"],
        opset=17,
    )


def _write_model(model_dict, td):
    p = os.path.join(td, "m.json")
    with open(p, "w", encoding="utf-8") as f:
        json.dump(model_dict, f)
    return p


def _mk_reduce_model_dict(dtype, shape, mode, axes, keepdims):
    out_shape = [shape[0], 1] if (list(axes) == [1] and len(shape) == 2) else list(shape)
    return {
        "format": "xmnpu_model_v2",
        "ir_version": "xmnpu_ir_v2",
        "opset": 17,
        "name": "g",
        "inputs": ["x"],
        "outputs": ["y"],
        "values": [
            {"name": "x", "type": {"kind": "tensor", "dtype": dtype, "shape": list(shape)}},
            {"name": "y", "type": {"kind": "tensor", "dtype": dtype, "shape": out_shape}},
        ],
        "nodes": [{"op": {"sum":"ReduceSum","mean":"ReduceMean","max":"ReduceMax","min":"ReduceMin","prod":"ReduceProd"}[mode], "name": "r", "inputs": ["x"], "outputs": ["y"],
                   "attrs": {"axes": list(axes), "keepdims": 1 if keepdims else 0}}],
        "constants": {},
        "metadata": {},
    }


def test_default_off_no_reduce_anyd():
    g = _mk_reduce_graph("float16", [2, 128], "sum", [1], True)
    r = lower_graph(g, precision="f16")
    ops = [n.get('op') for n in r.legacy_ir['nodes']]
    assert r.stats.get("reduce_anyd_nodes", 0) == 0
    assert r.stats.get("reduce_anyd_ops", 0) == 0
    assert "tile_reduce" not in ops
    assert "reduce" in ops or "reduce_f16" in ops
    p = probe_lowering(g, precision="f16")
    assert p["reduce_anyd"] == "off"
    assert p["legacy_op_counts"].get("tile_reduce", 0) == 0
    assert (p["legacy_op_counts"].get("reduce_f16", 0) + p["legacy_op_counts"].get("reduce", 0)) >= 1


def test_opt_in_on_uses_reduce_anyd_nodes():
    g = _mk_reduce_graph("float16", [2, 128], "sum", [1], True)
    r = lower_graph(g, precision="f16", reduce_anyd="on")
    ops = [n.get('op') for n in r.legacy_ir['nodes']]
    assert r.stats.get("reduce_anyd_nodes", 0) > 0
    assert r.stats.get("reduce_anyd_ops", 0) == 1
    assert "tile_reduce" in ops
    assert "tile_pointwise" in ops
    assert "copy2d" in ops
    # 对照：off 走旧 reduce
    r0 = lower_graph(g, precision="f16", reduce_anyd="off")
    ops0 = [n.get('op') for n in r0.legacy_ir['nodes']]
    assert "reduce" in ops or "reduce_f16" in ops0
    assert "tile_reduce" not in ops0


def test_invalid_reduce_anyd_rejected():
    g = _mk_reduce_graph("float16", [2, 64], "sum", [1], True)
    try:
        lower_graph(g, precision="f16", reduce_anyd="badmode")
    except XmnpuError as e:
        assert e.code == "E_LOWERING"
        assert "reduce_anyd" in str(e)
    else:
        raise AssertionError("expected E_LOWERING")


def test_opt_in_unsupported_case_fallback_no_raise():
    # max + tail 元素数非 64B 对齐，reduce_anyd_v1.validate 会报 E_ALIGN；
    # opt-in 下必须回退旧路径而不是抛错。
    g = _mk_reduce_graph("float16", [2, 130], "max", [1], True)
    r = lower_graph(g, precision="f16", reduce_anyd="on")
    ops = [n.get('op') for n in r.legacy_ir['nodes']]
    assert r.stats.get("reduce_anyd_ops", 0) == 0
    assert r.stats.get("reduce_anyd_fallback", 0) >= 1
    assert "reduce" in ops or "reduce_f16" in ops
    assert "tile_reduce" not in ops
    assert any("fallback to legacy reduce" in n for n in r.notes)


def test_compile_cli_reduce_anyd_report_and_default():
    import onnx
    from onnx import TensorProto, helper
    td = tempfile.mkdtemp(prefix="xmnpu_ra_cli_")
    try:
        x = helper.make_tensor_value_info("x", TensorProto.FLOAT16, [2, 128])
        y = helper.make_tensor_value_info("y", TensorProto.FLOAT16, [2, 1])
        node = helper.make_node("ReduceSum", ["x"], ["y"], axes=[1], keepdims=1)
        g = helper.make_graph([node], "g", [x], [y])
        m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 13)])
        m.ir_version = 7
        mpath = os.path.join(td, "m.onnx")
        onnx.save(m, mpath)
        out = os.path.join(td, "out")
        os.makedirs(out, exist_ok=True)
        rc, txt = _run([sys.executable, os.path.join(_HERE, "xmnpu_compile.py"),
                        mpath, "--out", out, "--analyze-only", "--json", "--lowering", "p1"])
        assert rc == 0, txt
        rep = json.loads(txt)
        assert rep["lowering"]["reduce_anyd"] == "off"
        rc, txt = _run([sys.executable, os.path.join(_HERE, "xmnpu_compile.py"),
                        mpath, "--out", out, "--analyze-only", "--json", "--lowering", "p1",
                        "--reduce-anyd", "on"])
        assert rc == 0, txt
        rep = json.loads(txt)
        assert rep["lowering"]["reduce_anyd"] == "reduce_anyd_v1"
        # 非法值：argparse choices 会直接拒绝（exit 2），错误信息应明确提及 reduce_anyd/invalid choice
        rc, txt = _run([sys.executable, os.path.join(_HERE, "xmnpu_compile.py"),
                        mpath, "--out", out, "--analyze-only", "--json", "--lowering", "p1",
                        "--reduce-anyd", "badmode"])
        assert rc != 0
        assert ("reduce_anyd" in txt) or ("invalid choice" in txt) or ("E_LOWERING" in txt)
    finally:
        import shutil
        shutil.rmtree(td, ignore_errors=True)


def main():
    tests = [
        test_default_off_no_reduce_anyd,
        test_opt_in_on_uses_reduce_anyd_nodes,
        test_invalid_reduce_anyd_rejected,
        test_opt_in_unsupported_case_fallback_no_raise,
        test_compile_cli_reduce_anyd_report_and_default,
    ]
    ok = 0
    for t in tests:
        t()
        print("OK", t.__name__)
        ok += 1
    print("PASS %d/%d" % (ok, len(tests)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
