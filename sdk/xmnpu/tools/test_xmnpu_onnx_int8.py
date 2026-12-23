#!/usr/bin/env python3
"""Local golden test for the xmnpu int8 P1-d semantic lowering skeleton.

Usage:
    tools/mlvenv/bin/python tools/test_xmnpu_onnx_int8.py
    tools/mlvenv/bin/python tools/test_xmnpu_onnx_int8.py --model mobile
    tools/mlvenv/bin/python tools/test_xmnpu_onnx_int8.py --verify
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))

import xmnpu_onnx_importer as IM  # noqa: E402
import xmnpu_lowering as L  # noqa: E402
import xmnpu_onnx_int8 as I8  # noqa: E402
import xmnpu_int8_ops as I8OPS  # noqa: E402
from xmnpu_ir import XmnpuError  # noqa: E402

MODELS = {
    "mobile": ("mobilenetv2_int8.onnx", "mobilenetv2_int8.ref.npz"),
    "shuffle": ("shufflenetv2_int8.onnx", "shufflenetv2_int8.ref.npz"),
}


def _meta(dtype, shape, role="value", logical=None):
    sh = [int(v) for v in shape]
    out = {"dtype": dtype, "shape": sh, "layout": I8._layout_of(sh), "role": role}
    if logical is not None:
        out["logical_name"] = logical
    return out


def _mini_ir(buffers, nodes, inputs, outputs):
    return {"buffers": buffers, "nodes": nodes, "inputs": inputs, "outputs": outputs}


def check_reference_semantics():
    """Quant/Dequant ties, clipping, per-axis (+/-) and strict error paths."""
    # ties-to-even + clipping (QuantizeLinear formula: rint(x/scale)+zp)
    x = np.array([0.25, 0.75, 1.5, 2.5, -0.5, -1.5, 1000.0, -1000.0], dtype=np.float32)
    got = I8.quantize_linear_ref(x, np.float32(0.5), np.uint8(128), axis=0)
    want = np.array([128, 130, 131, 133, 127, 125, 255, 0], dtype=np.uint8)
    assert np.array_equal(got, want), (got, want)
    # int8 output dtype clip
    got8 = I8.quantize_linear_ref(np.array([-1000.0, 1000.0], dtype=np.float32),
                                  np.float32(1.0), np.int8(0), axis=0, out_dtype=np.int8)
    assert np.array_equal(got8, np.array([-128, 127], dtype=np.int8)), got8
    # per-axis axis=1 / axis=-1 and broadcasting
    x4 = np.array([[[[1.0, 2.0, 4.0], [3.0, 5.0, 9.0]]]], dtype=np.float32)  # NCHW (1,1,2,3)
    sc = np.array([1.0, 2.0, 4.0], dtype=np.float32)
    zp = np.array([10, 20, 30], dtype=np.uint8)
    g1 = I8.quantize_linear_ref(x4, sc, zp, axis=3)
    g2 = I8.quantize_linear_ref(x4, sc, zp, axis=-1)
    assert np.array_equal(g1, g2)
    want4 = np.clip(np.rint(x4 / sc.reshape(1, 1, 1, 3)) + zp.reshape(1, 1, 1, 3),
                    0, 255).astype(np.uint8)
    assert np.array_equal(g1, want4), (g1, want4)
    # dequantize per-axis
    q = np.array([[[[10, 21, 31], [11, 22, 32]]]], dtype=np.uint8)
    dq = I8.dequantize_linear_ref(q, sc, zp, axis=3)
    dwant = ((q.astype(np.float32) - zp.reshape(1, 1, 1, 3)) * sc.reshape(1, 1, 1, 3)).astype(np.float32)
    assert np.array_equal(dq, dwant)
    # negative runtime error paths
    bad_cases = [
        lambda: I8.quantize_linear_ref(x, np.float32(0.0), np.uint8(0), axis=0),
        lambda: I8.quantize_linear_ref(x4, sc, zp, axis=1),
        lambda: I8.quantize_linear_ref(x, np.array([[1.0, 2.0]], dtype=np.float32), np.uint8(0), axis=0),
        lambda: I8.dequantize_linear_ref(x4.astype(np.float32), sc, zp, axis=3),
        lambda: I8.dequantize_linear_ref(q, sc, zp, axis=0),
        lambda: I8.quantize_linear_ref(x, np.float32(1.0), np.uint8(0), axis=9),
    ]
    for k, fn in enumerate(bad_cases):
        try:
            fn()
        except XmnpuError as e:
            assert e.code == "E_INT8_RUNTIME", (k, e.code)
        else:
            raise AssertionError("bad quant/dequant case %d did not raise" % k)
    return True


def check_layout_interp():
    """Interpreter dtype-neutral aliases + u8 maxpool padding/boundary semantics."""
    # u8 maxpool 3x3 pad1 stride1, kernel 2x2 -> expected 4x4 output
    x = np.arange(1, 10, dtype=np.uint8).reshape(1, 1, 3, 3)
    bufs = {
        "in_a": _meta("u8", [1, 1, 3, 3], "input", "a"),
        "v_mp": _meta("u8", [1, 1, 4, 4]),
    }
    nodes = [{"op": "maxpool", "name": "mp", "in": ["in_a"], "out": "v_mp",
              "attrs": {"kernel_shape": [2, 2], "pads": [1, 1, 1, 1],
                        "strides": [1, 1], "dilations": [1, 1]}}]
    got = I8.interpret_ir(_mini_ir(bufs, nodes, ["a"], ["v_mp"]), {"a": x})["v_mp"]
    want = np.array([[1, 2, 3, 3], [4, 5, 6, 6], [7, 8, 9, 9], [7, 8, 9, 9]],
                    dtype=np.uint8).reshape(1, 1, 4, 4)
    assert np.array_equal(got, want), (got, want)
    # alias layout ops on u8: reshape, transpose, concat, split (2D NC -> no NHWC transpose)
    bufs = {
        "in_a": _meta("u8", [2, 3], "input", "a"),
        "v_r": _meta("u8", [3, 2]),
        "v_t": _meta("u8", [2, 3]),
        "v_c": _meta("u8", [4, 3]),
        "v_s0": _meta("u8", [1, 3]),
        "v_s1": _meta("u8", [1, 3]),
        "v_s2": _meta("u8", [1, 3]),
        "v_s3": _meta("u8", [1, 3]),
        "v_m": _meta("f32", [2, 3], "input", "m"),
        "v_mean": _meta("f32", [2]),
    }
    nodes = [
        {"op": "reshape", "name": "r", "in": ["in_a"], "out": "v_r", "attrs": {}},
        {"op": "transpose", "name": "t", "in": ["v_r"], "out": "v_t",
         "attrs": {"perm": [1, 0]}},
        {"op": "concat", "name": "c", "in": ["in_a", "v_t"], "out": "v_c",
         "attrs": {"axis": 0}},
        {"op": "split", "name": "sp", "in": ["v_c"], "outs": ["v_s0", "v_s1", "v_s2", "v_s3"],
         "attrs": {"axis": 0}},
        {"op": "reduce_mean", "name": "rm", "in": ["v_m"], "out": "v_mean",
         "attrs": {"axes": [1], "keepdims": 0}},
    ]
    a = np.arange(6, dtype=np.uint8).reshape(2, 3)
    m = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 7.0]], dtype=np.float32)
    res = I8.interpret_ir(_mini_ir(bufs, nodes, ["a", "m"],
                                   ["v_c", "v_s0", "v_s3", "v_mean"]), {"a": a, "m": m})
    assert np.array_equal(res["v_c"], np.concatenate([a, a.reshape(3, 2).T], axis=0))
    assert np.array_equal(res["v_s0"], res["v_c"][0:1])
    assert np.array_equal(res["v_s3"], res["v_c"][3:4])
    assert np.array_equal(res["v_mean"], np.mean(m, axis=1, keepdims=False).astype(np.float32))
    # negative layout error paths
    bad_nodes = [
        [{"op": "reshape", "name": "r", "in": ["in_a"], "out": "v_r"}],
        [{"op": "transpose", "name": "t", "in": ["in_a"], "out": "v_t", "attrs": {"perm": [0, 0]}}],
        [{"op": "concat", "name": "c", "in": ["in_a"], "out": "v_c", "attrs": {"axis": 5}}],
        [{"op": "split", "name": "sp", "in": ["in_a"], "outs": ["v_s0", "v_s1"], "attrs": {"axis": 0}}],
        [{"op": "maxpool", "name": "mp", "in": ["in_a"], "out": "v_mp",
          "attrs": {"kernel_shape": [2, 2], "pads": [0, 0, 0, 0], "strides": [1, 1],
                    "auto_pad": "SAME_UPPER"}}],
    ]
    bad_bufs = {
        "in_a": _meta("u8", [1, 1, 3, 3], "input", "a"),
        "v_r": _meta("u8", [5, 2]),
        "v_t": _meta("u8", [1, 1, 3, 3]),
        "v_c": _meta("u8", [1, 1, 3, 3]),
        "v_s0": _meta("u8", [1, 1, 1, 3]),
        "v_s1": _meta("u8", [1, 1, 2, 3]),
        "v_mp": _meta("u8", [1, 1, 3, 3]),
    }
    xin = np.zeros((1, 1, 3, 3), dtype=np.uint8)
    for k, nodes in enumerate(bad_nodes):
        outs = nodes[0].get("outs") or [nodes[0]["out"]]
        try:
            I8.interpret_ir(_mini_ir(bad_bufs, nodes, ["a"], outs), {"a": xin})
        except XmnpuError as e:
            assert e.code == "E_INT8_RUNTIME", (k, e.code)
        else:
            raise AssertionError("bad layout case %d did not raise" % k)
    return True


def check_model(tag: str, verify: bool = False):
    onnx_name, ref_name = MODELS[tag]
    onnx_path = ROOT / "models/prepared" / onnx_name
    ref_path = ROOT / "models/golden" / ref_name
    if not onnx_path.exists():
        raise RuntimeError("missing model %s" % onnx_path)
    if not ref_path.exists():
        raise RuntimeError("missing golden %s" % ref_path)
    g = IM.import_onnx(onnx_path)
    assert L.needs_int8_lowering(g, precision="f32") is True
    assert L.needs_int8_lowering(g, precision="f16") is False
    t0 = time.time()
    res = L.lower_graph(g, precision="f32")
    lower_ms = (time.time() - t0) * 1000.0
    counts = dict(res.stats.get("op_counts", {}))
    assert res.stats.get("schema") == "xmnpu_int8_semantic_v1"
    assert res.io_layout["internal_layout"] == "NHWC"
    assert res.io_layout["internal_dtype"] == "f32"
    # external IO contract: f32 logical NCHW input / NC output, physical NHWC
    inp = res.io_layout["inputs"]["input"]
    out = res.io_layout["outputs"]["output"]
    assert inp["dtype"] == "f32" and inp["physical_layout"] == "NHWC"
    assert inp["logical_shape"] == [1, 3, 224, 224]
    assert inp["physical_shape"] == [1, 224, 224, 3]
    assert out["dtype"] == "f32" and out["logical_shape"] == [1, 1000]
    # Semantic IR stays the exact reference contract.  Whole-graph compile
    # expands the covered subset through xmnpu_int8_ops.lower_graph (tested in
    # test_xmnpu_int8_graph_compile.py); the per-node compile_node hook still
    # intentionally refuses a semantic node directly with a typed diagnostic.
    sem = [n for n in res.legacy_ir["nodes"] if n.get("op") in I8OPS.OPS]
    assert sem, "%s: expected semantic int8 nodes" % tag
    try:
        I8OPS.compile_node(sem[0])
        raise AssertionError("compile_node must refuse semantic op (E_INT8_COMPILE_NOTIMPL)")
    except XmnpuError as e:
        assert e.code == "E_INT8_COMPILE_NOTIMPL"

    data = np.load(ref_path)
    in_key = next(k for k in data.files if k.startswith("in::"))
    out_key = next(k for k in data.files if k.startswith("out::"))
    feed = np.asarray(data[in_key], dtype=np.float32)
    golden = np.asarray(data[out_key], dtype=np.float32)
    t0 = time.time()
    got = I8.interpret_ir(res.legacy_ir, {"input": feed})["output"]
    interp_ms = (time.time() - t0) * 1000.0
    if got.shape != golden.shape:
        raise AssertionError("%s: shape %r != %r" % (tag, got.shape, golden.shape))
    if got.dtype != golden.dtype:
        raise AssertionError("%s: dtype %r != %r" % (tag, got.dtype, golden.dtype))
    diff = np.abs(got.astype(np.float64) - golden.astype(np.float64))
    nbad = int(np.count_nonzero(got != golden))
    nnan = int(np.count_nonzero(np.isnan(got)))
    if nbad or nnan:
        idx = int(np.argmax(diff))
        raise AssertionError(
            "%s: golden mismatch bad=%d nan=%d max_abs=%.6g at %d got=%r want=%r"
            % (tag, nbad, nnan, float(diff.max()), idx, got.reshape(-1)[idx], golden.reshape(-1)[idx]))
    if verify:
        ref = np.asarray(golden, dtype=np.float32)
        assert np.array_equal(got, ref)
    return {
        "model": tag, "pass": True, "bitwise": True, "max_abs": 0.0,
        "n_bad": 0, "lower_ms": round(lower_ms, 2), "interp_ms": round(interp_ms, 2),
        "op_counts": counts, "nodes": res.stats["legacy_nodes"],
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=sorted(MODELS), action="append")
    ap.add_argument("--verify", action="store_true", help="extra bitwise assertion")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--no-neg", dest="neg", action="store_false",
                    help="skip helper/interpreter negative tests")
    args = ap.parse_args(argv)
    tags = args.model or list(MODELS)
    out = []
    ok = True
    if args.neg:
        try:
            check_reference_semantics()
            check_layout_interp()
            print("[negative/boundary] PASS (quant ties/clip/per-axis, u8 maxpool pad, "
                  "alias layout ops, strict runtime errors)")
        except Exception as exc:
            ok = False
            print("[negative/boundary] FAIL: %s" % exc)
    for tag in tags:
        try:
            r = check_model(tag, verify=args.verify)
            out.append(r)
            print("[%s] PASS bitwise (max_abs=0, 0/%d mismatch, lower=%.1fms interp=%.1fms, %d nodes)"
                  % (tag, 1000, r["lower_ms"], r["interp_ms"], r["nodes"]))
            print("  ops: %s" % json.dumps(r["op_counts"], sort_keys=True))
        except Exception as exc:
            ok = False
            print("[%s] FAIL: %s" % (tag, exc))
    if args.json:
        print(json.dumps({"pass": ok, "results": out}, indent=2, sort_keys=True))
    ntot = len(tags) + (1 if args.neg else 0)
    nok = sum(1 for x in out if x["pass"]) + (1 if (args.neg and ok) else 0)
    print("xmnpu_onnx_int8 tests: %d/%d PASS" % (nok, ntot))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
