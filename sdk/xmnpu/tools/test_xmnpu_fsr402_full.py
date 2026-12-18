#!/usr/bin/env python3
"""Tests for tools/xmnpu_fsr402_full.py (FSR4 4.0.2 full 14-pass exact chain).

Default: local-only tests (fast, no device):
  1. 64x40 single graph: all 14 pass outputs byte-exact vs fsr4_ref arrays;
     final output fnv64 == c2e8670c422a5b89; nodes=1897, inputs=66.
  2. 320x240 per-pass static chain: all 14 pass outputs byte-exact;
     final output fnv64 == df2f33b7d7790e7f.
  3. column_chunks geometry: n_pix % (512/OC) == 0, W*C <= 2048, K <= 64,
     widths cover W, padding only on the last chunk.
  4. p6 480x360 padded column chunks (kc-elem reported geometry corner):
     chunked graph == numpy stride-2 reference, 0 mismatch.
  5. 320x240 chunked single graph (copy2d/subbuf/gather banding).
  6. compile-only stats smoke test (chunked builder, no interpret).
With --all: also runs 480x360, 640x480 and 960x544 chunked single-graph local
checks (including GC.pack_arena arena/zero-dedup statistics).
With --verify: also runs 64x40/320x240/480x360/640x480/960x544 single graphs on
device under flock and asserts every pass is 0 mismatch vs fsr4_ref and vs host
interpret.  480/640/960 device runs use GC.pack_arena (e.g. 960x544 buffers
8.97 GB -> 512 MB) and the runner's --split-nodes 3000 --no-inspect.
With --offline: 1920x1080 compile-only feasibility stats (no interpret/device).

Usage:
  tools/mlvenv/bin/python tools/test_xmnpu_fsr402_full.py
  tools/mlvenv/bin/python tools/test_xmnpu_fsr402_full.py --all
  tools/mlvenv/bin/python tools/test_xmnpu_fsr402_full.py --verify
  tools/mlvenv/bin/python tools/test_xmnpu_fsr402_full.py --offline
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

WS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (os.path.join(WS, "tools"), os.path.join(WS, "tools", "fsr4")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import xmnpu_fsr402_full as F  # noqa: E402
import xmnpu_fsr402_body_e2e as BE  # noqa: E402
import xmnpu_graph_compiler as GC  # noqa: E402
import fsr4_ref as R  # noqa: E402

BASE = os.path.join(WS, "tools", "fsr4")


def test_chunk_geometry():
    cases = [
        (40, 64, 16, 16), (20, 32, 16, 32), (10, 16, 32, 64),      # 64x40
        (240, 320, 16, 16), (120, 160, 16, 32), (60, 80, 32, 64),   # 320x240
        (360, 480, 16, 16), (180, 240, 16, 32), (90, 120, 32, 64),  # 480x360
        (544, 960, 16, 16), (272, 480, 16, 32), (136, 240, 32, 64), # 960x544
        (1080, 1920, 16, 16), (540, 960, 16, 32), (270, 480, 32, 64), # 1920x1080
    ]
    for H, W, C, OC in cases:
        chunks = F.column_chunks(H, W, C, OC, max_w=64)
        assert sum(c1 - c0 for c0, c1, _ in chunks) == W, (H, W, C, OC, chunks)
        Rq = 512 // OC
        assert 512 % OC == 0
        for i, (c0, c1, wc_pad) in enumerate(chunks):
            assert wc_pad % 2 == 0 and wc_pad >= c1 - c0
            assert wc_pad * C <= 2048, (H, W, C, wc_pad)
            assert wc_pad <= 64, (H, W, C, wc_pad)
            n_pix = (H // 2) * (wc_pad // 2)
            assert n_pix % Rq == 0, (H, W, C, OC, chunks, n_pix, Rq)
            if i < len(chunks) - 1:
                assert wc_pad == c1 - c0, (H, W, C, OC, chunks)
            else:
                assert wc_pad - (c1 - c0) < 2 * (Rq // int(np.gcd(H // 2, Rq)))
    print("test_chunk_geometry: OK (%d shapes)" % len(cases))


def test_p6_480x360():
    model = BE.load_model()
    base = BASE
    H, W, C = 90, 120, 32
    rng = np.random.default_rng(7)
    x = rng.integers(-30, 30, size=(H, W, C), dtype=np.int8)
    b = {"inputs": [F.hexbuf("x", x.tobytes())], "nodes": [], "outputs": []}
    chunks = F.add_p36_nodes(b, "x", H, W, C, 6, model, base)
    assert [(c["c0"], c["c1"], c["wc_pad"]) for c in chunks] == [(0, 64, 64), (64, 120, 64)]
    b["outputs"] = [c["out"] for c in chunks]
    comp = GC.compile_graph(b)
    env = GC.interpret(b, comp)
    got = F.combine_column_chunks(env, chunks, 45, 60, 64)
    l = model["passes"][6]["layers"][0]
    w = R.load_conv_weight(l["weights"], base)
    bias = R.load_bias(l, base).astype(np.float32)
    wsc = np.float32(l["weights"]["scale"])
    isc = np.float32(l["in_scale"])
    acc = np.zeros((45, 60, 64), dtype=np.int64)
    for ky in range(2):
        for kx in range(2):
            for c in range(C):
                acc += (x[ky::2, kx::2, c][:, :, None].astype(np.int64)
                        * w[:, ky, kx, c].astype(np.int64)[None, None, :])
    sca = model["passes"][6]["scalars"]
    inv = np.empty(64, dtype=np.float32)
    inv[:32] = np.float32(1.0 / float(sca["quantOutputScale0"]))
    inv[32:] = np.float32(1.0 / float(sca["quantOutputScale1"]))
    ref = np.clip(np.rint((acc.astype(np.float32) * wsc * isc + bias) * inv),
                  -128, 127).astype(np.int8)
    mism = int((got != ref).sum())
    assert mism == 0, "p6 480x360 mismatches=%d/%d" % (mism, ref.size)
    print("test_p6_480x360: OK (padded chunks, 0/%d mismatch)" % ref.size)


def test_local_64x40():
    rec = F.evaluate_local("64x40", verbose=False)
    assert rec["mode"] == "single-graph"
    # kc-elem task-20: OC>64 stock conv f16 needs l1_split regardless of W%16;
    # 1723->1897 nodes, inputs 63->66, plan 1,094,747 B.
    assert rec["nodes"] == 1897 and rec["inputs"] == 66, (rec["nodes"], rec["inputs"])
    assert rec["plan_bytes"] == 1094747, rec["plan_bytes"]
    assert rec["all_zero"], [p for p in rec["passes"] if p["element_mismatch"]]
    assert rec["final_bits"] == "c2e8670c422a5b89", rec["final_bits"]
    print("test_local_64x40: OK (14/14 pass 0 mismatch, bits=%s)" % rec["final_bits"])


def test_local_320x240():
    rec = F.evaluate_local("320x240", verbose=False)
    assert rec["mode"] == "per-pass-static"
    assert rec["all_zero"], [p for p in rec["passes"] if p["element_mismatch"]]
    assert rec["final_bits"] == "df2f33b7d7790e7f", rec["final_bits"]
    print("test_local_320x240: OK (14/14 pass 0 mismatch, per-pass bits=%s)" % rec["final_bits"])


def test_local_320x240_full():
    rec = F.evaluate_local_full("320x240", verbose=False)
    assert rec["mode"] == "single-graph-chunked"
    assert rec["all_zero"], [p for p in rec["passes"] if p["element_mismatch"]]
    assert rec["final_bits"] == "df2f33b7d7790e7f", rec["final_bits"]
    assert rec["aliases"] > 0
    print("test_local_320x240_full: OK (single chunked graph, nodes=%d inputs=%d "
          "plan=%dB aliases=%d arena_total=%.1fMB bits=%s)"
          % (rec["nodes"], rec["inputs"], rec["plan_bytes"], rec["aliases"],
             rec["arena"]["buf_bytes_after"] / 1e6, rec["final_bits"]))


def test_compile_only_64x40():
    rec = F.evaluate_compile_only("64x40", verbose=False)
    assert rec["mode"] == "compile-only"
    assert rec["nodes"] == 1961 and rec["inputs"] == 66, (rec["nodes"], rec["inputs"])
    assert rec["plan_bytes"] == 1136742 and rec["plan_bytes_arena"] == 1350186
    assert rec["plan_nodes"] == 1961 and rec["plan_edges"] == 6350
    assert rec["hex_files"] == 871 and rec["hex_file_bytes"] == 7001088
    assert rec["split_segments"] == 1
    assert rec["final_ref_bits"] == "c2e8670c422a5b89", rec["final_ref_bits"]
    print("test_compile_only_64x40: OK (plan=%dB hex_files=%d segs=%d)"
          % (rec["plan_bytes_arena"], rec["hex_files"], rec["split_segments"]))


def test_local_480x360():
    rec = F.evaluate_local_full("480x360", verbose=False)
    assert rec["mode"] == "single-graph-chunked"
    assert rec["nodes"] == 9553 and rec["inputs"] == 479, (rec["nodes"], rec["inputs"])
    assert rec["plan_bytes"] == 6108905, rec["plan_bytes"]
    assert rec["aliases"] == 2774, rec["aliases"]
    assert rec["all_zero"], [p for p in rec["passes"] if p["element_mismatch"]]
    assert rec["final_bits"] == "6086b5ead78cade0", rec["final_bits"]
    a = rec["arena"]
    assert a["arena_size"] == 16412672 and a["kept_bytes"] == 159789072, a
    assert a["zero_size"] == 737280 and a["buf_bytes_after"] == 176939024, a
    # strong_edges: every user of the previous owner has an edge to the next
    # owner; a single last-user edge gives far fewer (7673 with the old code).
    assert a["reuse_edges"] == 19473, a["reuse_edges"]
    print("test_local_480x360: OK (nodes=%d plan=%dB arena_total=%.1fMB edges=%d bits=%s)"
          % (rec["nodes"], rec["plan_bytes"], a["buf_bytes_after"] / 1e6,
             a["reuse_edges"], rec["final_bits"]))


def test_local_640x480():
    rec = F.evaluate_local_full("640x480", verbose=False)
    assert rec["mode"] == "single-graph-chunked"
    assert rec["nodes"] == 15718 and rec["inputs"] == 864, (rec["nodes"], rec["inputs"])
    assert rec["plan_bytes"] == 10295389, rec["plan_bytes"]
    assert rec["aliases"] == 5701, rec["aliases"]
    assert rec["all_zero"], [p for p in rec["passes"] if p["element_mismatch"]]
    assert rec["final_bits"] == "1db8b9e6f479922f", rec["final_bits"]
    a = rec["arena"]
    assert a["arena_size"] == 17707008 and a["kept_bytes"] == 280222944, a
    assert a["zero_size"] == 1228800 and a["buf_bytes_after"] == 299158752, a
    assert a["reuse_edges"] == 32110, a["reuse_edges"]
    print("test_local_640x480: OK (nodes=%d plan=%dB arena_total=%.1fMB edges=%d bits=%s)"
          % (rec["nodes"], rec["plan_bytes"], a["buf_bytes_after"] / 1e6,
             a["reuse_edges"], rec["final_bits"]))


def test_local_960x544():
    rec = F.evaluate_local_full("960x544", verbose=False)
    assert rec["mode"] == "single-graph-chunked"
    assert rec["nodes"] == 27369 and rec["inputs"] == 1804, (rec["nodes"], rec["inputs"])
    assert rec["plan_bytes"] == 18791483, rec["plan_bytes"]
    assert rec["plan_bytes_arena"] == 22008887, rec["plan_bytes_arena"]
    assert rec["aliases"] == 14283, rec["aliases"]
    assert rec["all_zero"], [p for p in rec["passes"] if p["element_mismatch"]]
    assert rec["final_bits"] == "56eff91651b3122a", rec["final_bits"]
    a = rec["arena"]
    assert a["arena_size"] == 31145984 and a["kept_bytes"] == 478802720, a
    assert a["zero_size"] == 2088960 and a["buf_bytes_after"] == 512037664, a
    assert a["reuse_edges"] == 56846, a["reuse_edges"]
    print("test_local_960x544: OK (nodes=%d plan=%dB arena_plan=%dMB arena_total=%.1fMB "
          "edges=%d bits=%s)"
          % (rec["nodes"], rec["plan_bytes"], rec["plan_bytes_arena"] // 1000000,
             a["buf_bytes_after"] / 1e6, a["reuse_edges"], rec["final_bits"]))


def test_offline_1080p_stats():
    rec = F.evaluate_compile_only("1920x1080", verbose=False)
    assert rec["mode"] == "compile-only"
    assert rec["nodes"] == 128698 and rec["inputs"] == 12019, (rec["nodes"], rec["inputs"])
    assert rec["bufs"] == 233016 and rec["aliases"] == 120574
    assert rec["plan_bytes"] == 99051566, rec["plan_bytes"]
    assert rec["plan_bytes_arena"] == 116545542, rec["plan_bytes_arena"]
    assert rec["plan_nodes"] == 185541 and rec["plan_edges"] == 537496
    assert rec["plan_buf_lines"] == 64516 and rec["plan_subbuf_lines"] == 289076
    assert rec["split_segments"] == 62, rec["split_segments"]
    assert rec["hex_files"] == 63102 and rec["hex_file_bytes"] == 1722644944
    assert rec["hex_chars"] == 2938528672
    a = rec["arena"]
    assert a["arena_size"] == 84062208 and a["kept_bytes"] == 1963741008, a
    assert a["zero_size"] == 8294400 and a["buf_bytes_after"] == 2056097616, a
    assert a["kept_bufs"] == 64514 and a["reuse_edges"] == 324072, a
    assert rec["final_ref_bits"] == "d9e5a5d1054db4f9", rec["final_ref_bits"]
    print("test_offline_1080p_stats: OK (nodes=%d plan=%.1fMB plan_nodes=%d "
          "segs=%d hex_files=%d hex=%.1fMB arena_total=%.1fMB)"
          % (rec["nodes"], rec["plan_bytes"] / 1e6, rec["plan_nodes"],
             rec["split_segments"], rec["hex_files"],
             rec["hex_file_bytes"] / 1e6, a["buf_bytes_after"] / 1e6))


def test_device_64x40():
    rec = F.verify_device("64x40", verbose=True)
    assert rec["all_zero"], [p for p in rec["passes"] if p.get("element_mismatch") != 0]
    for p in rec["passes"]:
        assert p.get("device_vs_host_elems") == 0, p
    print("test_device_64x40: OK (14/14 pass device == host == ref, %.1fs)"
          % rec["seconds"])


def test_device_320x240():
    rec = F.verify_device("320x240", verbose=True)
    assert rec["all_zero"], [p for p in rec["passes"] if p.get("element_mismatch") != 0]
    for p in rec["passes"]:
        assert p.get("device_vs_host_elems") == 0, p
    print("test_device_320x240: OK (14/14 pass device == host == ref, %.1fs)"
          % rec["seconds"])


def test_device_480x360():
    rec = F.verify_device("480x360", verbose=True)
    assert rec["all_zero"], [p for p in rec["passes"] if p.get("element_mismatch") != 0]
    for p in rec["passes"]:
        assert p.get("device_vs_host_elems") == 0, p
    a = rec["arena"]
    assert a["arena_size"] == 16412672 and a["kept_bytes"] == 159789072, a
    assert a["reuse_edges"] == 19473, a["reuse_edges"]
    print("test_device_480x360: OK (14/14 pass device == host == ref, arena=%.1fMB, %.1fs)"
          % (a["buf_bytes_after"] / 1e6, rec["seconds"]))


def test_device_640x480():
    rec = F.verify_device("640x480", verbose=True)
    assert rec["all_zero"], [p for p in rec["passes"] if p.get("element_mismatch") != 0]
    for p in rec["passes"]:
        assert p.get("device_vs_host_elems") == 0, p
    a = rec["arena"]
    assert a["arena_size"] == 17707008 and a["kept_bytes"] == 280222944, a
    assert a["reuse_edges"] == 32110, a["reuse_edges"]
    print("test_device_640x480: OK (14/14 pass device == host == ref, arena=%.1fMB, %.1fs)"
          % (a["buf_bytes_after"] / 1e6, rec["seconds"]))


def test_device_960x544():
    rec = F.verify_device("960x544", verbose=True)
    assert rec["all_zero"], [p for p in rec["passes"] if p.get("element_mismatch") != 0]
    for p in rec["passes"]:
        assert p.get("device_vs_host_elems") == 0, p
    a = rec["arena"]
    assert a["arena_size"] == 31145984 and a["kept_bytes"] == 478802720, a
    assert a["zero_size"] == 2088960 and a["buf_bytes_after"] == 512037664, a
    assert a["reuse_edges"] == 56846, a["reuse_edges"]
    assert rec["plan_bytes"] == 22008887, rec["plan_bytes"]
    assert rec["device_segments"] == 12, rec["device_segments"]
    assert rec["device_launch_ms"] > 0, rec
    print("test_device_960x544: OK (14/14 pass device == host == ref, "
          "segs=%d inst=%.1fms launch=%.1fms, %.1fs)"
          % (rec["device_segments"], rec["device_instantiate_ms"],
             rec["device_launch_ms"], rec["seconds"]))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--all", action="store_true",
                    help="also run 480x360/640x480/960x544 local chunked checks")
    ap.add_argument("--offline", action="store_true",
                    help="run 1920x1080 compile-only stats (no interpret/device)")
    a = ap.parse_args(argv)
    test_chunk_geometry()
    test_p6_480x360()
    test_local_64x40()
    test_local_320x240()
    test_local_320x240_full()
    test_compile_only_64x40()
    if a.all or a.verify:
        test_local_480x360()
        test_local_640x480()
        test_local_960x544()
    if a.offline:
        test_offline_1080p_stats()
    if a.verify:
        test_device_64x40()
        test_device_320x240()
        test_device_480x360()
        test_device_640x480()
        test_device_960x544()
    print("ALL TESTS PASSED")


if __name__ == "__main__":
    main()
