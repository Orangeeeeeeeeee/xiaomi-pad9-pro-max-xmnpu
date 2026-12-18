#!/usr/bin/env python3
"""Compare the WGSL (wgpu/lavapipe) run NPZ against the NumPy reference NPZ."""
import argparse
import sys

import numpy as np


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("ref", help="reference NPZ from tools/fsr4/fsr4_ref.py")
    ap.add_argument("wgsl", help="NPZ from tools/fsr4/wgsl_run.py")
    ap.add_argument("--strict", action="store_true", help="exit 1 on any mismatch")
    a = ap.parse_args(argv)
    r = np.load(a.ref)
    g = np.load(a.wgsl)
    ok = True
    for p in range(14):
        k = f"pass{p:02d}"
        ra, ga = r[k], g[k]
        if ra.shape != ga.shape:
            print(f"{k}: SHAPE MISMATCH ref {ra.shape} wgsl {ga.shape}")
            ok = False
            continue
        if ra.dtype == np.int8:
            ra, ga = ra.astype(np.int16), ga.astype(np.int16)
            diff = np.abs(ra - ga)
            n = int((diff != 0).sum())
            rk = f"{k}_scales"
            sc = np.array_equal(r[rk], g[rk]) if rk in r and rk in g else None
            print(f"{k}: int8 mismatches {n}/{ra.size}  max|d| {int(diff.max())}  "
                  f"eq_frac {1.0 - n / ra.size:.6f}  scales_equal={sc}")
            if n:
                ok = False
                idx = np.argwhere(diff != 0)[:5]
                for ix in idx:
                    t = tuple(int(v) for v in ix)
                    print(f"    first diff at {t}: ref={int(ra[t])} wgsl={int(ga[t])}")
        else:
            ra, ga = ra.astype(np.float32), ga.astype(np.float32)
            diff = np.abs(ra - ga)
            n = int((diff != 0).sum())
            print(f"{k}: fp16 mismatches {n}/{ra.size}  max|d| {float(diff.max()):.6g}  "
                  f"mean|d| {float(diff.mean()):.6g}")
            if n:
                ok = False
    print("RESULT:", "IDENTICAL" if ok else "DIFFERENCES")
    if a.strict and not ok:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
