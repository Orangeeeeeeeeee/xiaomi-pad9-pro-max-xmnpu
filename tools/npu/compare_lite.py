#!/usr/bin/env python3
"""Compare fsr412_lite_npu output + optional intermediate dumps against lite_ref."""
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lite_ref


def reference_intermediates(x, g):
    out = {}
    out["h1"] = lite_ref.conv2d_q(x, g["l1_c3"][0], g["l1_c3"][1], 7, 1, 1)
    out["m1"] = lite_ref.relu_q(lite_ref.conv2d_q(out["h1"], g["l1_e"][0], g["l1_e"][1], 9, 1, 0))
    out["f1"] = lite_ref.conv2d_q(out["m1"], g["l1_f"][0], g["l1_f"][1], 6, 1, 0)
    out["r"] = lite_ref.add_q(out["f1"], 1, x, 0, 1)
    wd, bd = g["l1_d"]
    out["d0_lo"] = lite_ref.conv2d_q(out["r"], wd[:16], bd[:16], 6, 2, 0)
    out["d0_hi"] = lite_ref.conv2d_q(out["r"], wd[16:], bd[16:], 7, 2, 0)
    out["h2"] = lite_ref.conv2d_q(out["d0_lo"], g["l2_c3"][0], g["l2_c3"][1], 8, 1, 1)
    c2 = lite_ref.concat_c(out["h2"], out["d0_hi"])
    out["m2"] = lite_ref.relu_q(lite_ref.conv2d_q(c2, g["l2_e"][0], g["l2_e"][1], 8, 1, 0))
    wf, bf = g["l2_f"]
    out["f2_lo"] = lite_ref.conv2d_q(out["m2"], wf[:16], bf[:16], 6, 1, 0)
    out["f2_hi"] = lite_ref.conv2d_q(out["m2"], wf[16:], bf[16:], 7, 1, 0)
    out["e0_lo"] = lite_ref.add_q(out["f2_lo"], 1, out["d0_lo"], 0, 1)
    out["e0_hi"] = lite_ref.add_q(out["f2_hi"], 1, out["d0_hi"], 0, 1)
    out["h3"] = lite_ref.conv2d_q(out["e0_lo"], g["l3_c3"][0], g["l3_c3"][1], 8, 1, 1)
    c3 = lite_ref.concat_c(out["h3"], out["e0_hi"])
    out["m3"] = lite_ref.relu_q(lite_ref.conv2d_q(c3, g["l3_e"][0], g["l3_e"][1], 7, 1, 0))
    wf, bf = g["l3_f"]
    out["f3_lo"] = lite_ref.conv2d_q(out["m3"], wf[:16], bf[:16], 6, 1, 0)
    out["f3_hi"] = lite_ref.conv2d_q(out["m3"], wf[16:], bf[16:], 6, 1, 0)
    out["z3_lo"] = lite_ref.add_q(out["f3_lo"], 1, out["e0_lo"], 1, 1)
    out["z3_hi"] = lite_ref.add_q(out["f3_hi"], 0, out["e0_hi"], 1, 0)
    wu, bu = g["l3_up"]
    out["up_lo"] = lite_ref.conv2d_q(out["z3_lo"], wu[:, :16], bu, 8, 1, 0)
    out["up_hi"] = lite_ref.conv2d_q(out["z3_hi"], wu[:, 16:], np.zeros(64, dtype=np.int32), 8, 1, 0)
    up_sum = lite_ref.add_q(out["up_lo"], 1, out["up_hi"], 1, 1)
    out["up_d2s"] = lite_ref.depth_to_space2(up_sum)
    out["final"] = lite_ref.add_q(out["up_d2s"], 1, out["r"], 1, 1)
    return out


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--h", type=int, required=True)
    ap.add_argument("--w", type=int, required=True)
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--npu-out", required=True)
    ap.add_argument("--dump-dir", default=None)
    ap.add_argument("--limit", type=int, default=10, help="print at most N worst elements for final")
    a = ap.parse_args()
    Wt = lite_ref.load_weights()
    x = np.fromfile(a.inp, dtype=np.int8).reshape(a.h, a.w, 16)
    refs = reference_intermediates(x, Wt)
    worst_final = None
    for name in ["h1", "m1", "f1", "r", "d0_lo", "d0_hi", "h2", "m2", "f2_lo", "f2_hi",
                 "e0_lo", "e0_hi", "h3", "m3", "f3_lo", "f3_hi", "z3_lo", "z3_hi",
                 "up_lo", "up_hi", "up_d2s", "final"]:
        if name == "final":
            got = np.fromfile(a.npu_out, dtype=np.int8).reshape(refs[name].shape)
        else:
            if not a.dump_dir:
                continue
            p = Path(a.dump_dir) / (name + ".bin")
            if not p.exists():
                continue
            got = np.fromfile(p, dtype=np.int8).reshape(refs[name].shape)
        ref = refs[name]
        d = got.astype(np.int32) - ref.astype(np.int32)
        nd = int((d != 0).sum())
        print(f"{name:7s} ndiff={nd:6d}/{d.size} ({100.0*nd/d.size:5.2f}%) maxabs={int(abs(d).max())} mean={d.mean():+.5f}")
        if name == "final":
            worst = np.argsort(-np.abs(d).ravel())[:a.limit]
            for idx in worst:
                if d.ravel()[idx] == 0:
                    break
                yy, xx, cc = np.unravel_index(idx, d.shape)
                print(f"   at y={yy} x={xx} c={cc}: got={got[yy,xx,cc]} ref={ref[yy,xx,cc]}")
    print("final stats: got sum=%d min=%d max=%d nonzero=%d" % (
        int(np.fromfile(a.npu_out, dtype=np.int8).astype(np.int64).sum()),
        int(np.fromfile(a.npu_out, dtype=np.int8).min()),
        int(np.fromfile(a.npu_out, dtype=np.int8).max()),
        int((np.fromfile(a.npu_out, dtype=np.int8) != 0).sum())))


if __name__ == "__main__":
    main()
