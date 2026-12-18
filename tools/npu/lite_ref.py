#!/usr/bin/env python3
"""Reference implementation of the FSR 4.1.2 Lite (DroidDeck/vela wpack) int8 U-Net.

Semantics follow scripts/pack_fsr412_lite_weights.py: every op quantizes its output
to int8 with per-tensor scales (powers of two). Rounding = round-half-to-even (RNE),
matching the AMD shaders (`roundEven` / the `(x + 2^(k-1) - 1 + ((x>>k)&1)) >> k`
idiom seen in the converted GLSL).

Weights are extracted from the genuine AMD shaders + weights.bin via
pack_fsr412_lite_weights.load_all_weights.
"""
import importlib.util
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
PACK_PATH = ROOT / "artifacts/mac/fsr412_layer/scripts/pack_fsr412_lite_weights.py"
WEIGHTS_BIN = ROOT / "artifacts/mac/fsr4_assets/fsr412_lite/weights.bin"
VELA_LITE_DIR = Path(os.environ.get("VELA_LITE_DIR", "/tmp/vela-git/provider/spirv-sources/lite/converted"))


def load_pack_module():
    spec = importlib.util.spec_from_file_location("pack_lite", str(PACK_PATH))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_weights():
    mod = load_pack_module()
    return mod.load_all_weights(str(VELA_LITE_DIR), str(WEIGHTS_BIN))


def rne_div_pow2(x, k):
    """RNE(x / 2^k) for int array (k >= 0)."""
    if k <= 0:
        return x << (-k)
    x = np.asarray(x, dtype=np.int64)
    return (x + (1 << (k - 1)) - 1 + ((x >> k) & 1)) >> k


def rne_scaled_sum(a, ea, b, eb, eo):
    """RNE((a*2^ea + b*2^eb) / 2^eo) exactly, ea/eb/eo are integer exponents of the scales."""
    m = min(ea, eb, eo)
    num = (np.asarray(a, dtype=np.int64) << (ea - m)) + (np.asarray(b, dtype=np.int64) << (eb - m))
    return rne_div_pow2(num, eo - m)


def clamp_i8(x):
    return np.clip(x, -128, 127).astype(np.int8)


def conv2d_q(x, w, b, shift, stride=1, pad=0):
    """x: int8 [H,W,C]; w: int8 [OC,IC,KH,KW]; b: int32 [OC]; out_q = clamp(rne((acc+b)/2^shift))."""
    H, W, C = x.shape
    OC, IC, KH, KW = w.shape
    assert IC == C
    OH = (H + 2 * pad - KH) // stride + 1
    OW = (W + 2 * pad - KW) // stride + 1
    xf = x.astype(np.float64)
    if pad:
        xf = np.pad(xf, ((pad, pad), (pad, pad), (0, 0)))
    acc = np.zeros((OH, OW, OC), dtype=np.float64)
    for ky in range(KH):
        for kx in range(KW):
            xs = xf[ky:ky + OH * stride:stride, kx:kx + OW * stride:stride, :]
            xs2 = xs.reshape(OH * OW, C)
            w2 = w[:, :, ky, kx].astype(np.float64).T  # [C, OC]
            acc += (xs2 @ w2).reshape(OH, OW, OC)
    acc_i = np.rint(acc).astype(np.int64)  # exact integers (<2^53)
    acc_i += b.astype(np.int64)[None, None, :]
    return clamp_i8(rne_div_pow2(acc_i, shift))


def relu_q(x):
    return np.maximum(x, 0).astype(np.int8)


def add_q(a, ea, b, eb, eo):
    return clamp_i8(rne_scaled_sum(a, ea, b, eb, eo))


def concat_c(a, b):
    return np.concatenate([a, b], axis=2)


def slice_ch(x, c0, c1):
    return x[:, :, c0:c1]


def depth_to_space2(x):
    """QNN DepthToSpace DCR (per 0007.comp / pack_fsr412_lite_weights.py):
    channel c = (dy*2 + dx)*16 + oc (C=64 -> 16), output pixel (2y+dy, 2x+dx), channel oc."""
    H, W, C = x.shape
    assert C == 64
    x5 = x.reshape(H, W, 2, 2, C // 4)  # [H, W, dy, dx, oc]
    out = np.empty((H * 2, W * 2, C // 4), dtype=x.dtype)
    for dy in range(2):
        for dx in range(2):
            out[dy::2, dx::2, :] = x5[:, :, dy, dx, :]
    return out


def run_lite(x0, Wt, checks=True):
    """x0: int8 [H,W,16] (scale 1.0). Returns int8 [H,W,16] (scale 2.0)."""
    g = Wt
    h1 = conv2d_q(x0, g["l1_c3"][0], g["l1_c3"][1], 7, 1, 1)
    m1 = relu_q(conv2d_q(h1, g["l1_e"][0], g["l1_e"][1], 9, 1, 0))
    f1 = conv2d_q(m1, g["l1_f"][0], g["l1_f"][1], 6, 1, 0)
    r = add_q(f1, 1, x0, 0, 1)
    w_d, b_d = g["l1_d"]
    d0_lo = conv2d_q(r, w_d[:16], b_d[:16], 6, 2, 0)
    d0_hi = conv2d_q(r, w_d[16:], b_d[16:], 7, 2, 0)
    if checks:
        print("after block1: h1[%d,%d] m1[%d,%d] f1[%d,%d] r[%d,%d] d0_lo[%d,%d] d0_hi[%d,%d]" % (
            h1.min(), h1.max(), m1.min(), m1.max(), f1.min(), f1.max(), r.min(), r.max(),
            d0_lo.min(), d0_lo.max(), d0_hi.min(), d0_hi.max()), flush=True)
    h2 = conv2d_q(d0_lo, g["l2_c3"][0], g["l2_c3"][1], 8, 1, 1)
    c2 = concat_c(h2, d0_hi)
    m2 = relu_q(conv2d_q(c2, g["l2_e"][0], g["l2_e"][1], 8, 1, 0))
    wf, bf = g["l2_f"]
    f2_lo = conv2d_q(m2, wf[:16], bf[:16], 6, 1, 0)
    f2_hi = conv2d_q(m2, wf[16:], bf[16:], 7, 1, 0)
    e0_lo = add_q(f2_lo, 1, d0_lo, 0, 1)
    e0_hi = add_q(f2_hi, 1, d0_hi, 0, 1)
    if checks:
        print("after block2: h2[%d,%d] m2[%d,%d] f2_lo[%d,%d] f2_hi[%d,%d] e0_lo[%d,%d] e0_hi[%d,%d]" % (
            h2.min(), h2.max(), m2.min(), m2.max(), f2_lo.min(), f2_lo.max(), f2_hi.min(), f2_hi.max(),
            e0_lo.min(), e0_lo.max(), e0_hi.min(), e0_hi.max()), flush=True)
    h3 = conv2d_q(e0_lo, g["l3_c3"][0], g["l3_c3"][1], 8, 1, 1)
    c3 = concat_c(h3, e0_hi)
    m3 = relu_q(conv2d_q(c3, g["l3_e"][0], g["l3_e"][1], 7, 1, 0))
    wf, bf = g["l3_f"]
    f3_lo = conv2d_q(m3, wf[:16], bf[:16], 6, 1, 0)
    f3_hi = conv2d_q(m3, wf[16:], bf[16:], 6, 1, 0)
    z3_lo = add_q(f3_lo, 1, e0_lo, 1, 1)
    z3_hi = add_q(f3_hi, 0, e0_hi, 1, 0)
    wu, bu = g["l3_up"]
    up_lo = conv2d_q(z3_lo, wu[:, :16], bu, 8, 1, 0)
    up_hi = conv2d_q(z3_hi, wu[:, 16:], np.zeros(64, dtype=np.int32), 8, 1, 0)
    up_sum = add_q(up_lo, 1, up_hi, 1, 1)
    up_d2s = depth_to_space2(up_sum)
    out = add_q(up_d2s, 1, r, 1, 1)
    if checks:
        print("block3: h3[%d,%d] m3[%d,%d] f3_lo[%d,%d] f3_hi[%d,%d] z3_lo[%d,%d] z3_hi[%d,%d]" % (
            h3.min(), h3.max(), m3.min(), m3.max(), f3_lo.min(), f3_lo.max(), f3_hi.min(), f3_hi.max(),
            z3_lo.min(), z3_lo.max(), z3_hi.min(), z3_hi.max()), flush=True)
        print("up_lo[%d,%d] up_hi[%d,%d] up_sum[%d,%d] out[%d,%d]" % (
            up_lo.min(), up_lo.max(), up_hi.min(), up_hi.max(), up_sum.min(), up_sum.max(),
            out.min(), out.max()), flush=True)
    return out


def make_input(H, W, seed=0, amp=48):
    rng = np.random.default_rng(seed)
    return rng.integers(-amp, amp + 1, size=(H, W, 16), dtype=np.int16).astype(np.int8)


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--h", type=int, default=16)
    ap.add_argument("--w", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--amp", type=int, default=48)
    ap.add_argument("--in", dest="inp", default=None)
    ap.add_argument("--out", dest="out", default=None)
    a = ap.parse_args()
    Wt = load_weights()
    if a.inp:
        x = np.fromfile(a.inp, dtype=np.int8).reshape(a.h, a.w, 16)
    else:
        x = make_input(a.h, a.w, a.seed, a.amp)
    y = run_lite(x, Wt)
    print("out stats: sum=%d min=%d max=%d mean=%.3f nonzero=%d" % (
        int(y.astype(np.int64).sum()), y.min(), y.max(), y.mean(), int((y != 0).sum())))
    if a.out:
        y.tofile(a.out)
        print("wrote", a.out, y.size)


if __name__ == "__main__":
    main()
