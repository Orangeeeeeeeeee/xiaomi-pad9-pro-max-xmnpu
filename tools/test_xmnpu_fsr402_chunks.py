#!/usr/bin/env python3
"""Regression tests for FSR4 4.0.2 chunked-builder IR naming + strict output check.

Covers the 1080p row-chunk name-collision bug (task-94):
  * chunked body builders share a name registry and deterministically add
    `_r{r0}` only to colliding later names (non-colliding names and the
    64x40/320x240/480x360/640x480 plan shas stay unchanged);
  * `validate_unique_ir_names` allows copy2d/gather multi-writer buffers but
    rejects any other duplicate output / duplicate inputs;
  * 960x544 IR has no non-allowed duplicate names and the four historical
    collisions are resolved with the `_r116` suffix;
  * `compare_strict_output` accepts only exact declared size with a fixed
    +4096 zero tail and bitwise-compares the reference prefix;
  * `--full`: 1080p pass1/pass13 single-pass local interpret vs fsr4_ref golden.

Usage:
  tools/mlvenv/bin/python tools/test_xmnpu_fsr402_chunks.py
  tools/mlvenv/bin/python tools/test_xmnpu_fsr402_chunks.py --full
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import os
import sys
import time

import numpy as np

WS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (os.path.join(WS, "tools"), os.path.join(WS, "tools", "fsr4")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import xmnpu_fsr402_full as F  # noqa: E402
import xmnpu_fsr402_body_e2e as BE  # noqa: E402
import xmnpu_fsr402_exact_ct2d as EC  # noqa: E402
import xmnpu_graph_compiler as GC  # noqa: E402

OLD_PLAN_SHAS = {
    (40, 64): "00675eda6d3af1d5178bd93ffe43d5a01350787a9c3f675eb79e63ef4775994d",
    (240, 320): "e20d83c25693c599d0a7592efdb2864af8dd1b0145bd0c75d3474bd9fefc9947",
}


def test_validate_unique_ir_names():
    # copy2d/gather multi-writers are allowed; names may overlap only via them.
    ir = {"inputs": [{"name": "x"}, {"name": "w"}], "outputs": ["out"],
          "nodes": [
              {"op": "copy2d", "in": ["x"], "out": "part"},
              {"op": "copy2d", "in": ["w"], "out": "part"},
              {"op": "gather", "in": ["x"], "out": "rows"},
              {"op": "gather", "in": ["x", "w"], "out": "rows"},
              {"op": "dense_f16_f32", "in": ["x"], "out": "d"},
          ]}
    assert BE.validate_unique_ir_names(ir, allow_multi_out=("copy2d", "gather")) is True
    # duplicate non-allowed op output raises
    bad = {"inputs": [], "outputs": [], "nodes": [
        {"op": "dense_f16_f32", "in": ["x"], "out": "dup"},
        {"op": "dense_f16_f32", "in": ["x"], "out": "dup"}]}
    try:
        BE.validate_unique_ir_names(bad, allow_multi_out=("copy2d", "gather"))
        raise AssertionError("expected ValueError for duplicate dense output")
    except ValueError as e:
        assert "duplicate output name 'dup'" in str(e), str(e)
    # one allowed + one non-allowed writer of the same name still raises
    bad2 = {"inputs": [], "outputs": [], "nodes": [
        {"op": "copy2d", "in": ["x"], "out": "mix"},
        {"op": "dense_f16_f32", "in": ["x"], "out": "mix"}]}
    try:
        BE.validate_unique_ir_names(bad2, allow_multi_out=("copy2d", "gather"))
        raise AssertionError("expected ValueError for copy2d+dense duplicate")
    except ValueError:
        pass
    # duplicate input names raise
    bad3 = {"inputs": [{"name": "x"}, {"name": "x"}], "nodes": [], "outputs": []}
    try:
        BE.validate_unique_ir_names(bad3)
        raise AssertionError("expected ValueError for duplicate input")
    except ValueError:
        pass
    # node output equal to an input name raises
    bad4 = {"inputs": [{"name": "x"}], "outputs": ["x"],
            "nodes": [{"op": "dense_f16_f32", "in": ["x"], "out": "x"}]}
    try:
        BE.validate_unique_ir_names(bad4)
        raise AssertionError("expected ValueError for out==input")
    except ValueError:
        pass


def test_graph_builder_shared_registry_suffix():
    used = set()
    g1 = BE.GraphBuilder("p04c11", used_names=used, unique_suffix="_r11")
    g2 = BE.GraphBuilder("p04c116", used_names=used, unique_suffix="_r116")
    for _ in range(67):
        g1.node({"op": "dense_f16_f32", "in": ["x"], "len": 1})
    for _ in range(6):
        g2.node({"op": "dense_f16_f32", "in": ["x"], "len": 1})
    # collision: g1 counter 67 -> n_p04c1167; g2 counter 7 would collide
    g2.node({"op": "dense_f16_f32", "in": ["x"], "len": 1})
    n1 = g1.nodes[-1]["out"]
    n2 = g2.nodes[-1]["out"]
    assert n1 == "n_p04c1167", n1
    assert n2 == "n_p04c1167_r116", n2
    ir = {"inputs": [], "outputs": [], "nodes": g1.nodes + g2.nodes}
    assert BE.validate_unique_ir_names(ir) is True
    assert len({nd["out"] for nd in ir["nodes"]}) == len(ir["nodes"])
    # explicit duplicate out / duplicate input names are rejected by the builder
    g = BE.GraphBuilder("pX")
    g.node({"op": "dense_f16_f32", "in": ["x"], "out": "explicit", "len": 1})
    try:
        g.node({"op": "dense_f16_f32", "in": ["x"], "out": "explicit", "len": 1})
        raise AssertionError("expected duplicate explicit out ValueError")
    except ValueError:
        pass
    g.add_input_bytes("inp", b"\x00")
    try:
        g.add_input_bytes("inp", b"\x00")
        raise AssertionError("expected duplicate input ValueError")
    except ValueError:
        pass


def test_uncollided_plan_shas_unchanged():
    model = BE.load_model()
    for shp, chunked in [((40, 64), False), ((240, 320), True)]:
        x = np.zeros(shp + (7,), dtype=np.float16)
        if chunked:
            ir, cur, shapes, po = F.build_full_ir_chunked(model, x)
        else:
            ir, cur, shapes, po = F.build_full_ir(model, x)
        comp = GC.compile_graph(ir)
        GC.pack_arena(comp, pin_names=set(po.values()) | set(ir.get("outputs", [])))
        sha = hashlib.sha256(comp["plan"].encode()).hexdigest()
        assert sha == OLD_PLAN_SHAS[shp], (shp, sha, OLD_PLAN_SHAS[shp])


def test_960_ir_no_bad_duplicates_and_suffixes():
    model = BE.load_model()
    x = np.zeros((544, 960, 7), dtype=np.float16)
    ir, cur, shapes, po = F.build_full_ir_chunked(model, x)
    assert BE.validate_unique_ir_names(ir, allow_multi_out=("copy2d", "gather")) is True
    prods = collections.defaultdict(list)
    for nd in ir["nodes"]:
        if nd.get("out"):
            prods[nd["out"]].append(nd.get("op"))
    bad = {k: v for k, v in prods.items()
           if len(v) > 1 and not all(op in ("copy2d", "gather") for op in v)}
    assert not bad, bad
    names = {nd.get("out") for nd in ir["nodes"]}
    for suf in ("p04_n_p04c1167_r116", "p05_n_p05c1167_r116",
                "p10_n_p10c1167_r116", "p11_n_p11c1167_r116"):
        assert suf in names, suf


def test_compare_strict_output():
    ref = np.arange(8, dtype=np.int8).reshape(2, 4)
    raw = ref.tobytes()
    declared = ref.nbytes + 4096
    info, got = F.compare_strict_output(raw + b"\x00" * 4096, ref, declared)
    assert info["size_ok"] and info["tail_zero"] and info["tail_bytes"] == 4096
    assert got is not None and np.array_equal(got, ref)
    # exact size without tail slack is accepted
    info, got = F.compare_strict_output(raw, ref, ref.nbytes)
    assert info["size_ok"] and info["tail_bytes"] == 0
    assert np.array_equal(got, ref)
    # arbitrary non-4096 slack rejected (no loose truncation)
    info, got = F.compare_strict_output(raw + b"\x00" * 100, ref, ref.nbytes + 100)
    assert not info["size_ok"] and got is None and "slack" in info["error"]
    # nonzero tail rejected
    tail = bytearray(b"\x00" * 4096)
    tail[-1] = 1
    info, got = F.compare_strict_output(raw + bytes(tail), ref, declared)
    assert not info["size_ok"] and got is None and "tail" in info["error"]
    # got size != declared rejected
    info, got = F.compare_strict_output(raw, ref, declared)
    assert not info["size_ok"] and got is None
    info, got = F.compare_strict_output(raw + b"\x00" * 4096 + b"\x00", ref, declared)
    assert not info["size_ok"] and got is None
    # declared smaller than reference rejected
    info, got = F.compare_strict_output(raw[:4], ref, 4)
    assert not info["size_ok"] and got is None


def _fnv64(b: bytes) -> str:
    h = 0xcbf29ce484222325
    for x in b:
        h ^= x
        h = (h * 0x100000001b3) & 0xFFFFFFFFFFFFFFFF
    return "%016x" % h


def test_1080_single_pass_golden():
    model, base, x_in, res = EC.load_case("1920x1080", seed=0)
    results = {}
    for idx in (1, 12, 13):
        t = time.time()
        x = res[idx - 1]
        skip = None
        if idx in (9, 11, 13):
            sp = EC.skip_producer(idx, model)
            skip = res[sp] if sp is not None else None
        ir, meta = F.build_static_pass_ir(model, idx, x, skip, "1920x1080")
        got, comp, env = F.evaluate_static(ir, meta, res[idx].shape)
        ref = res[idx]
        mism = int((got != ref).sum())
        assert mism == 0, (idx, mism, ref.size)
        assert _fnv64(np.ascontiguousarray(got).tobytes()) == _fnv64(
            np.ascontiguousarray(ref).tobytes())
        results[idx] = {"nodes": len(ir["nodes"]), "mismatch": mism,
                        "seconds": round(time.time() - t, 1)}
    print("  1080p single-pass golden:", results)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--full", action="store_true",
                    help="also run 1080p pass1/pass12/pass13 single-pass local "
                         "interpret vs fsr4_ref golden (~100s)")
    a = ap.parse_args(argv)
    tests = [
        test_validate_unique_ir_names,
        test_graph_builder_shared_registry_suffix,
        test_uncollided_plan_shas_unchanged,
        test_960_ir_no_bad_duplicates_and_suffixes,
        test_compare_strict_output,
    ]
    if a.full:
        tests.append(test_1080_single_pass_golden)
    t0 = time.time()
    for fn in tests:
        t = time.time()
        fn()
        print("ok   %s (%.2fs)" % (fn.__name__, time.time() - t))
    print("xmnpu_fsr402_chunks tests: %d/%d pass in %.2fs"
          % (len(tests), len(tests), time.time() - t0))


if __name__ == "__main__":
    main()
