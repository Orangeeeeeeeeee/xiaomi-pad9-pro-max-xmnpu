#!/usr/bin/env python3
"""Create a synthetic FSR4 network input (1,H,W,8) float16 .npy for device tests.

Usage:
  <sdk>/tools/mlvenv/bin/python <sdk>/device/make_input.py --h 1080 --w 1920 --seed 0 --out NHWC_inputs.npy

Uses fsr4_ref.make_input (7-channel fp16 signal) and pads channel 7 with zeros
(the exact layout expected by the FSR4 VGF graph).
"""
import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SDK = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(SDK, "tools", "fsr4"))
from fsr4_ref import make_input  # noqa: E402
from lower_tosa import input_storage_from_ref  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--h", type=int, default=1080)
    ap.add_argument("--w", type=int, default=1920)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="NHWC_inputs.npy")
    a = ap.parse_args()
    x7 = make_input(a.w, a.h, a.seed)
    arr = input_storage_from_ref(x7)
    np.save(a.out, arr)
    print("wrote", a.out, arr.shape, arr.dtype)


if __name__ == "__main__":
    main()
