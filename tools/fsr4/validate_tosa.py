#!/usr/bin/env python3
"""Validate the TOSA lowering in lower_tosa.py against fsr4_ref.py NPZ output.

Usage:
  tools/mlvenv/bin/python tools/fsr4/validate_tosa.py --ref tools/fsr4/tests/fsr4_ref_64x40_seed0.npz \
      --h 40 --w 64 [--passes 0,1,...] [--workdir /tmp/tosaval] [--chain] [--json report.json]

Per pass: run our pass graph with the reference upstream tensor(s) as inputs and
compare with the reference pass output.  --chain runs the full 14-pass pipeline
on our own outputs and compares the final output with the reference output.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from lower_tosa import Lowerer, input_storage_from_ref  # noqa: E402
from nxhost import host_run  # noqa: E402


def ref_inputs(z, k, H, W):
    if k == 0:
        return [input_storage_from_ref(z["input"])]
    if k == 9:
        return [z["pass08"], z["pass05"]]
    if k == 11:
        return [z["pass10"], z["pass02"]]
    return [z[f"pass{k - 1:02d}"]]


def cmp_i8(a, b):
    a = np.asarray(a).reshape(b.shape).astype(np.int16)
    b = b.astype(np.int16)
    d = a - b
    ad = np.abs(d)
    n = ad.size
    out = dict(n=int(n), ndiff=int((d != 0).sum()),
               npct=round(100.0 * float((d != 0).sum()) / n, 4),
               maxdiff=int(ad.max()), mean=round(float(ad.mean()), 6))
    return out


def cmp_f16(a, b):
    a = np.asarray(a).reshape(b.shape).astype(np.float32)
    b = b.astype(np.float32)
    d = np.abs(a - b)
    return dict(n=int(d.size), ndiff=int((d != 0).sum()),
                npct=round(100.0 * float((d != 0).sum()) / d.size, 4),
                maxdiff=float(d.max()), mean=round(float(d.mean()), 8))


def run_one(L, k, H, W, inp, workdir, tag=""):
    mlir, spec, out = L.make_pass_graph(k, H0=H, W0=W)
    assert len(spec) == len(inp), (k, spec)
    ins = [(nm, dt, shp, a) for (nm, dt, shp), a in zip(spec, inp)]
    t0 = time.time()
    res = host_run(mlir, ins, out[0], os.path.join(workdir, f"p{k}{tag}"), name=f"p{k}", out_shape=out[1])
    return res, time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True)
    ap.add_argument("--h", type=int, required=True)
    ap.add_argument("--w", type=int, required=True)
    ap.add_argument("--passes", default=None)
    ap.add_argument("--workdir", default="/tmp/tosaval")
    ap.add_argument("--chain", action="store_true")
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    z = np.load(a.ref, allow_pickle=True)
    L = Lowerer()
    H, W = a.h, a.w
    passes = list(range(14)) if a.passes is None else [int(x) for x in a.passes.split(",")]
    report = {"ref": a.ref, "h": H, "w": W, "passes": {}, "chain": None}
    fails = 0
    for k in passes:
        inp = ref_inputs(z, k, H, W)
        try:
            res, dt = run_one(L, k, H, W, inp, a.workdir)
        except Exception as e:  # noqa: BLE001
            print(f"p{k:02d} ERROR: {str(e)[:1500]}")
            report["passes"][k] = {"error": str(e)[:3000]}
            fails += 1
            continue
        if k == 13:
            st = cmp_f16(res, z["pass13"])
            st["ours_shape"] = list(res.shape)
        else:
            st = cmp_i8(res, z[f"pass{k:02d}"])
        st["seconds"] = round(dt, 2)
        report["passes"][k] = st
        print(f"p{k:02d} {st} {dt:.2f}s", flush=True)
    if a.chain:
        print("--- chain ---", flush=True)
        try:
            x = input_storage_from_ref(z["input"])
            outs = {}
            t0 = time.time()
            for k in range(14):
                if k == 0:
                    ins = [x]
                elif k == 9:
                    ins = [outs[8], outs[5]]
                elif k == 11:
                    ins = [outs[10], outs[2]]
                else:
                    ins = [outs[k - 1]]
                res, dt = run_one(L, k, H, W, ins, a.workdir, tag="_chain")
                outs[k] = res
                print(f"chain p{k:02d} {dt:.2f}s", flush=True)
            st = cmp_f16(outs[13], z["output"])
            st["seconds"] = round(time.time() - t0, 2)
            # also per-pass chain vs reference
            for k in range(14):
                if k == 13:
                    cst = cmp_f16(outs[13], z["pass13"])
                else:
                    cst = cmp_i8(outs[k], z[f"pass{k:02d}"])
                report.setdefault("chain_passes", {})[k] = cst
            report["chain"] = st
            print("chain final:", st)
        except Exception as e:  # noqa: BLE001
            print("chain ERROR:", str(e)[:2000])
            report["chain"] = {"error": str(e)[:3000]}
            fails += 1
    if a.json:
        json.dump(report, open(a.json, "w"), indent=1)
    print("FAILS", fails)
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
