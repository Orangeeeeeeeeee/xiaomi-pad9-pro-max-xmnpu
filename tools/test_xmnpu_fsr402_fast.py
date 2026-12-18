#!/usr/bin/env python3
"""Tests for xmnpu_fsr402_fast.py (task-25, kc-elem).

Selftest (CPU only):
  * chunk-plan geometry (64x40 single chunk; 320x240 period-p0/p13 chunking;
    480x360 p6 padded row chunking; 1080p static chunk counts)
  * 64x40 fast chain vs fsr4_ref npz: body passes are approximate-chain
    outputs, all 14 passes MUST equal xmnpu_fsr402_approx.run_chain(primary)
    bit-exactly, final PSNR in the expected 47-50 dB band (47.58 dB)
  * 320x240 / 480x360 same checks (--selftest-large)

Device:
  tools/mlvenv/bin/python tools/test_xmnpu_fsr402_fast.py --verify --shapes 64x40
  tools/mlvenv/bin/python tools/test_xmnpu_fsr402_fast.py --verify --shapes 480x360

NOTE (task-25): this module does not touch any system partition; device runs
only write /data/local/tmp/fsr4_npu/xmnpu/fsr402_fast and hold .devlock.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

WS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(WS, "tools"))
sys.path.insert(0, os.path.join(WS, "tools", "fsr4"))

import xmnpu_fsr402_fast as F  # noqa: E402
import xmnpu_graph_compiler as GC  # noqa: E402


def test_plan():
    model = F.MODEL
    # 64x40: every pass single chunk
    s64 = F.pass_shapes(40, 64)
    for i in F.PASSES:
        assert F.plan_pass_chunks(i, s64, model)["n"] == 1, i
    # 320x240 chunk pattern measured in results_320x240.json
    s320 = F.pass_shapes(240, 320)
    want320 = {0: 6, 1: 4, 2: 4, 3: 1, 4: 2, 5: 2, 6: 1, 7: 1, 8: 1,
               9: 3, 10: 2, 11: 3, 12: 4, 13: 5}
    got320 = {i: F.plan_pass_chunks(i, s320, model)["n"] for i in F.PASSES}
    assert got320 == want320, (got320, want320)
    # p09 CT2D conv has OC=128: column chunks must be <=16 wide (W=32 is
    # actually ok for the stock conv, but W=20/24/28/36/40 are not; see notes
    # section 9).  480x360: 60 -> 16,16,16,12 in one row chunk (H=45 ok).
    p9 = F.ct2d_plan(9, 45, 60, 64, model)
    assert p9["rows"] == [(0, 45)] and p9["cols"] == [
        (0, 16), (16, 32), (32, 48), (48, 60)], p9
    # 480x360: p6 needs padded row chunks (H=90 -> Hpad=92, 2 chunks)
    p6 = F.plan_pass_chunks(6, F.pass_shapes(360, 480), model)
    assert p6["kind"] == "p36" and p6["Hpad"] == 92 and p6["n"] == 2, p6
    assert p6["rows"] and p6["rows"][0][0] == 0 and p6["rows"][-1][1] == 92
    # p6 at 320x240 stays single chunk, no padding
    p6_320 = F.plan_pass_chunks(6, s320, model)
    assert p6_320["Hpad"] == 60 and p6_320["n"] == 1, p6_320
    # 1080p static estimate counts
    s1080 = F.pass_shapes(1080, 1920)
    want1080 = {0: 180, 1: 108, 2: 108, 3: 25, 4: 54, 5: 54, 6: 13,
                7: 17, 8: 17, 9: 30, 10: 54, 11: 60, 12: 108, 13: 120}
    got1080 = {i: F.plan_pass_chunks(i, s1080, model)["n"] for i in F.PASSES}
    assert got1080 == want1080, (got1080, want1080)
    print("[plan] chunk-plan checks PASS (64x40 single; 320x240; 480x360 p6 pad; 1080p counts)")


def _check_shape(sn, want_psnr, want_mismatch, tol=0.15):
    rec = F.run_local(sn, verbose=False, save=True)
    assert rec["vs_ap_primary"], sn
    bad = {k: v for k, v in rec["vs_ap_primary"].items() if v["mismatch"] != 0}
    assert not bad, "%s chain != AP primary: %r" % (sn, bad)
    psnr = rec["final"]["psnr_db"]
    if want_psnr is not None:
        assert abs(psnr - want_psnr) <= tol, (sn, psnr, want_psnr)
    if want_mismatch is not None:
        assert rec["final"]["mismatch"] == want_mismatch, (
            sn, rec["final"]["mismatch"], want_mismatch)
    print("[chain %s] PASS: all 14 passes == AP primary; final mism=%d/%d "
          "max=%s psnr=%.2f dB nodes=%d plan=%.2fMB chunks=%s"
          % (sn, rec["final"]["mismatch"], rec["final"]["total"],
             rec["final"]["max_abs"], psnr, rec["stats"]["nodes"],
             rec["stats"]["plan_bytes"] / 1e6,
             {k: v for k, v in rec["chunks"].items() if v > 1}))
    return rec


def test_small():
    _check_shape("64x40", 47.581766348583265, 20275, tol=0.01)


def test_large():
    _check_shape("320x240", 49.46092301696882, 609110, tol=0.01)
    _check_shape("480x360", 51.657570221994085, 1370170, tol=0.01)


def test_estimate():
    est = F.estimate_shape("1080p", 1920, 1080, verbose=False)
    assert est["total_chunk_draws"] == 948, est["total_chunk_draws"]
    assert est["chunks"]["p00"] == 180 and est["chunks"]["p13"] == 120
    print("[estimate] 1080p static chunk counts PASS (total 948 draws)")
    return est


def test_split():
    """build_chain_split_ir: local-equivalent to the single plan; 480x360 parts
    each under the device graph-size limit found in notes section 9."""
    case = F.load_case("64x40")
    x = case["x"]
    ir, pass_outs, shapes = F.build_chain_ir(x, F.MODEL, outputs="final")
    env = GC.interpret(ir, GC.compile_graph(ir))
    hf = F.slice_env(env, pass_outs[13], shapes[13], np.float16)
    parts = F.build_chain_split_ir(x, F.MODEL, split_after=9)
    cA = GC.compile_graph(parts["A"])
    envA = GC.interpret(parts["A"], cA)
    ins = []
    for it in parts["B"]["inputs"]:
        if it.get("init", "in") == "in":
            e = parts["B_ext"][it["name"]]
            buf = envA[parts["A_cross"][e]]
            nb = int(np.prod(shapes[e])) * (2 if F.pass_dtype(e) == np.float16 else 1)
            raw = np.ascontiguousarray(buf).reshape(-1).view(np.uint8)[:nb].tobytes()
            ins.append({"name": it["name"], "bytes": nb, "init": "hex:" + raw.hex()})
        else:
            ins.append(it)
    irB = dict(parts["B"])
    irB["inputs"] = ins
    envB = GC.interpret(irB, GC.compile_graph(irB))
    final = F.slice_env(envB, parts["final"], shapes[13], np.float16)
    assert np.array_equal(final.view(np.uint16), hf.view(np.uint16)), "split != full"
    # 480x360: two plans, each under the 6800-node device cap (6678 + 4318)
    x2 = F.load_case("480x360")["x"]
    parts2 = F.build_chain_split_ir(x2, F.MODEL, split_after=9)
    nA = len(GC.compile_graph(parts2["A"])["nodes"])
    nB = len(GC.compile_graph(parts2["B"])["nodes"])
    assert (nA, nB) == (6678, 4318), (nA, nB)
    assert nA <= 6800 and nB <= 6800
    print("[split] PASS: 64x40 split == full bit-exact; 480x360 split nodes A=%d B=%d"
          % (nA, nB))


def test_device(shapes):
    recs = []
    for sn in shapes:
        rec = F.verify_device(sn, verbose=True, save=True)
        assert rec.get("ok"), rec.get("error", rec)
        assert rec["host_match_ok"] and rec["device_sync_ok"], rec
        recs.append(rec)
    print("[device] PASS:", [(r["shape"], r["device_vs_host_bytes_mismatch"],
                              round(r["final"]["psnr_db"], 2), r["device_s"])
                             for r in recs])
    return recs


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--selftest-large", action="store_true")
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--shapes", default="64x40")
    args = ap.parse_args(argv)
    t0 = time.time()
    if args.selftest or not (args.verify or args.selftest_large):
        test_plan()
        test_small()
        test_estimate()
    if args.selftest_large:
        test_plan()
        test_small()
        test_large()
        test_split()
        test_estimate()
    if args.verify:
        test_device([s.strip() for s in args.shapes.split(",") if s.strip()])
    print("ALL PASS (%.1fs)" % (time.time() - t0))
    return 0


if __name__ == "__main__":
    sys.exit(main())
