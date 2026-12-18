#!/usr/bin/env python3
"""Full-pipeline validation: run the single-module 14-pass TOSA graph on host
(Lavapipe + Arm ML emulation layer) and compare with a fsr4_ref NPZ.

Usage:
  tools/mlvenv/bin/python tools/fsr4/run_full.py --ref tools/fsr4/tests/fsr4_ref_320x240_seed7.npz \
      --workdir /tmp/tosaval/full_320x240 [--emit-mlir out/fsr4_yingtian/fsr4_320x240.tosa.mlir] \
      [--emit-vgf out/fsr4_yingtian/fsr4_320x240.vgf] [--report out/report.json]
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
from nxhost import convert, host_run  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True)
    ap.add_argument("--workdir", default="/tmp/tosaval/full")
    ap.add_argument("--emit-mlir", default=None)
    ap.add_argument("--emit-vgf", default=None)
    ap.add_argument("--report", default=None)
    a = ap.parse_args()
    z = np.load(a.ref, allow_pickle=True)
    H, W = z["input"].shape[0], z["input"].shape[1]
    L = Lowerer()
    t0 = time.time()
    mlir, dt, shp = L.make_model_graph(H0=H, W0=W)
    t_gen = time.time() - t0
    print(f"model graph {H}x{W} (1,{H},{W},8) fp16 out; mlir {len(mlir)} bytes; gen {t_gen:.2f}s", flush=True)
    if a.emit_mlir:
        os.makedirs(os.path.dirname(a.emit_mlir), exist_ok=True)
        open(a.emit_mlir, "w").write(mlir)
    if a.emit_vgf:
        os.makedirs(os.path.dirname(a.emit_vgf), exist_ok=True)
        t = time.time()
        vgf = convert(mlir, os.path.join(a.workdir, "vgf"), name="model")
        import shutil
        shutil.copyfile(vgf, a.emit_vgf)
        print(f"vgf {os.path.getsize(vgf)} bytes -> {a.emit_vgf} ({time.time()-t:.2f}s)", flush=True)
    t = time.time()
    out = host_run(mlir, [("NHWC_inputs", "f16", (1, H, W, 8), input_storage_from_ref(z["input"]))],
                   "f16", os.path.join(a.workdir, "run"), name="model", out_shape=shp)
    t_run = time.time() - t
    ref = z["output"].astype(np.float32)
    ours = out.reshape(ref.shape).astype(np.float32)
    d = np.abs(ours - ref)
    mse = float((d ** 2).mean())
    var = float(((ref - ref.mean()) ** 2).mean())
    rep = dict(ref=a.ref, h=H, w=W, mlir_bytes=len(mlir), gen_seconds=round(t_gen, 2),
               run_seconds=round(t_run, 2), n=int(d.size), ndiff=int((d != 0).sum()),
               npct=round(100.0 * float((d != 0).sum()) / d.size, 4),
               maxdiff=float(d.max()), mean=float(d.mean()), mse=mse,
               snr_db=float(10 * np.log10(var / mse)) if mse > 0 else float("inf"),
               ref_range=[float(ref.min()), float(ref.max())], ref_std=float(ref.std()))
    print(json.dumps(rep, indent=1), flush=True)
    if a.report:
        os.makedirs(os.path.dirname(a.report), exist_ok=True)
        json.dump(rep, open(a.report, "w"), indent=1)


if __name__ == "__main__":
    main()
