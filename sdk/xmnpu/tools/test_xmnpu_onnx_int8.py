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
    # no fake device plan: compile hook must refuse clearly
    try:
        I8OPS.compile_node(res.legacy_ir["nodes"][0])
        raise AssertionError("compile_node must refuse (E_INT8_COMPILE_NOTIMPL)")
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
    args = ap.parse_args(argv)
    tags = args.model or list(MODELS)
    out = []
    ok = True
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
    print("xmnpu_onnx_int8 tests: %d/%d PASS" % (sum(1 for x in out if x["pass"]), len(tags)))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
