#!/usr/bin/env python3
"""Local regression for FSR4 4.0.2 p3/p6 e2e graph (kc-conv, task-10).

Checks, without a device:
  * 64x40 and 320x240 p3/p6 graph compile + numpy interpret are bit-exact with
    `approx_stride2_i8(..., 'primary')` (0 mismatches)
  * local vs exact matches the known primary error counts
    (64x40: p3 89/5120 max1, p6 31/2560 max1;
     320x240: p3 2561/153600 max1, p6 1095/76800 max1)
  * 64x40 phase convs (f16_mm primary) are bit-exact with graph conv outputs
  * elem ELF per graph is generated non-empty (GC.elem_elf_bytes)
  * row-chunk planner satisfies gather/conv constraints for 1080p-like shapes

Usage:
  tools/mlvenv/bin/python tools/test_xmnpu_fsr402_p36.py
  tools/mlvenv/bin/python tools/test_xmnpu_fsr402_p36.py --verify   # + device
"""
import argparse
import os
import sys
import tempfile

WS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(WS, "tools"))

import xmnpu_fsr402_p36_e2e as P
import xmnpu_graph_compiler as GC

EXPECTED = {
    ("64x40", 3): (89, 5120),
    ("64x40", 6): (31, 2560),
    ("320x240", 3): (2561, 153600),
    ("320x240", 6): (1095, 76800),
}


def check_local():
    for sn in ("64x40", "320x240"):
        for pidx in (3, 6):
            ir, chunks, comp, env, got, res, pri, exact, x, params = P.evaluate_local(
                sn, pidx, diag=(sn == "64x40"))
            m_loc = res["local"]["y_vs_primary"]
            assert m_loc["mismatch"] == 0, (sn, pidx, "local vs primary", m_loc)
            m_ex = res["local"]["y_vs_exact"]
            want_n, want_el = EXPECTED[(sn, pidx)]
            assert (m_ex["mismatch"], m_ex["elements"]) == (want_n, want_el), (
                sn, pidx, m_ex["mismatch"], m_ex["elements"])
            assert m_ex["max_abs_lsb"] == 1
            assert res["chunks"][0]["r0"] == 0 and res["chunks"][-1]["r1"] == x.shape[0]
            assert len(comp["nodes"]) == 18 and len(chunks) == 1
            assert comp["elem_elf"] and comp["elem_elf"].endswith(".elf")
            eb = GC.elem_elf_bytes(comp)
            assert eb and len(eb) > 1000, (sn, pidx, "elem elf bytes")
            if sn == "64x40":
                for k, v in res["local"]["phases"].items():
                    assert v["value_mismatch"] == 0 and v["max_abs"] == 0.0, (k, v)
            assert res["host"]["primary_vs_exact"]["mismatch"] == want_n
            print("PASS local %s p%d: local_vs_primary=0, vs_exact=%d/%d (max%d), nodes=%d, elf=%s(%dB)" % (
                sn, pidx, m_ex["mismatch"], m_ex["elements"], m_ex["max_abs_lsb"],
                len(comp["nodes"]), comp["elem_elf"], len(eb)))


def check_chunk_plan():
    # 1080p-like pass inputs (H,W,C) and out channels
    cases = [
        (540, 960, 16, 32, 3),
        (270, 480, 32, 64, 6),
    ]
    for H, W, C, OC, pidx in cases:
        chunks = P.row_chunks(H, W, C, OC)
        assert chunks[0][0] == 0 and chunks[-1][1] == H
        for (a, b), (c, _) in zip(chunks, chunks[1:]):
            assert b == c
        for r0, r1 in chunks:
            rows = r1 - r0
            assert rows >= 2 and rows % 2 == 0
            OH, OW = rows // 2, W // 2
            assert OH * OW <= P.MAX_OUTER
            assert P.conv_size_sum(rows, W, C, OC) < P.MAX_CONV_SUM
            assert (OH * OW * OC) % 512 == 0
        print("PASS chunk plan 1080p-like p%d: %d chunks, max rows=%d, max conv_sum=%d" % (
            pidx, len(chunks), max(b - a for a, b in chunks),
            max(P.conv_size_sum(b - a, W, C, OC) for a, b in chunks)))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify", action="store_true", help="also run device")
    ap.add_argument("--local-only", action="store_true")
    a = ap.parse_args(argv)
    check_local()
    check_chunk_plan()
    if a.verify and not a.local_only:
        with tempfile.TemporaryDirectory(prefix="xmnpu_p36_test_") as td:
            out = os.path.join(td, "results.json")
            rc = P.main(["--verify", "--shape", "both", "--out", out])
            assert rc == 0
            import json
            r = json.load(open(out))
            for tag, v in r.items():
                dv = v.get("device", {})
                assert dv.get("rc") == 0, (tag, dv.get("rc"), dv.get("log_tail"))
                m = dv.get("metrics", {}).get("y_vs_local")
                # Device f32/FMA accumulation can differ from the numpy
                # interpreter by ~0.04-0.09% 1-LSB values; require the same
                # small tolerance as the p0 e2e test.
                assert m is not None and m.get("max_abs_lsb", 99) <= 1 and m.get("mismatch_pct", 99) <= 0.5, (tag, m)
                print("PASS device %s: y_vs_local mismatch=%d/%d (%.3f%%, max %d LSB), wall=%.2fs" % (
                    tag, m["mismatch"], m["elements"], m["mismatch_pct"],
                    m["max_abs_lsb"], dv.get("wall_s", -1)))
    print("ALL PASS tools/test_xmnpu_fsr402_p36.py")


if __name__ == "__main__":
    sys.exit(main())
