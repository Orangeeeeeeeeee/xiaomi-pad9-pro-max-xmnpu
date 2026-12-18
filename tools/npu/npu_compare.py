#!/usr/bin/env python3
"""Compare a device-side NPU output (raw float16 from fsr4_timvx_run) with the
NumPy FSR4 reference NPZ (key 'output', shape HxWx8 float16).

The NPU graph's TIM-VX IO tensors are shaped WHCN {W,H,8,1}; OVXLIB/TIM-VX
memory layout for WHCN is NCHW (C,H,W) with W fastest (docs/Programming_Guide:
"WHCN in OpenVX is NCHW in Caffe"). This tool reads the device file as (8,H,W)
and transposes it back to (H,W,8) before comparing. Pass --assume-nhwc to test
the other interpretation instead.

Usage:
  npu_compare.py --ref tests/fsr4_ref_64x40_seed0.npz --device-out out.f16
"""
import argparse
import sys

import numpy as np


def metrics(a, b, label):
    a = a.astype(np.float32)
    b = b.astype(np.float32)
    d = a - b
    mse = float(np.mean(d * d))
    sig = float(np.mean(b * b))
    snr = float(10.0 * np.log10((sig + 1e-30) / (mse + 1e-30)))
    print(f"{label}: shape={a.shape} ndiff={int(np.sum(a != b))}/{a.size} "
          f"maxdiff={float(np.max(np.abs(d))):.6f} meandiff={float(np.mean(np.abs(d))):.6f} "
          f"mse={mse:.6g} snr={snr:.2f} dB")
    return snr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True, help="reference NPZ with 'output' (H,W,8)")
    ap.add_argument("--device-out", required=True, help="raw f16 device output file")
    ap.add_argument("--assume-nhwc", action="store_true",
                    help="read device output as HWC instead of NCHW")
    a = ap.parse_args()

    z = np.load(a.ref)
    ref = z["output"].astype(np.float16)
    H, W, C = ref.shape
    raw = np.fromfile(a.device_out, dtype=np.float16)
    if raw.size != H * W * C:
        print(f"size mismatch: device {raw.size} vs ref {H * W * C}", file=sys.stderr)
        return 2
    if a.assume_nhwc:
        got = raw.reshape(H, W, C)
        metrics(got, ref, "nhwc")
    else:
        got = raw.reshape(C, H, W).transpose(1, 2, 0)
        metrics(got, ref, "nchw->hwc")
        # also the alternative interpretation, for information only
        alt = raw.reshape(H, W, C)
        metrics(alt, ref, "as-nhwc")
    return 0


if __name__ == "__main__":
    sys.exit(main())
