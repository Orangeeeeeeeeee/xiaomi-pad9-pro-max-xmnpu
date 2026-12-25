#!/usr/bin/env python3
"""Host-only simulation of f16 conv accumulation/rounding variants.

This is an offline numerical probe for P4 strict-ULP feasibility. It does not
touch devices, guard rules, acceptance thresholds, or repository algorithms.
"""
from __future__ import annotations

import argparse
import numpy as np


def f16_ulp(x):
    x = np.asarray(x, dtype=np.float16)
    bits = x.view(np.uint16).astype(np.int32)
    exp = (bits >> 10) & 0x1F
    out = np.where(exp == 0, np.float32(2 ** -24), np.ldexp(np.float32(1.0), exp - 25))
    out = np.where(x == 0, np.float32(2 ** -24), out)
    return out.astype(np.float64)


def ulp_distance(a, b):
    a = np.asarray(a, dtype=np.float16)
    b = np.asarray(b, dtype=np.float16)
    denom = f16_ulp(b)
    denom = np.where(denom == 0, 1.0, denom)
    return np.abs(a.astype(np.float64) - b.astype(np.float64)) / denom


def conv_once(H, W, C, OC, K, seed):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(H, W, C)).astype(np.float16)
    w = rng.normal(size=(OC, K, K, C)).astype(np.float16)
    bias = rng.normal(size=(OC,)).astype(np.float16)

    pad = K // 2
    Hp, Wp = H + 2 * pad, W + 2 * pad
    OH, OW = H, W
    xpad = np.zeros((Hp, Wp, C), dtype=np.float64)
    xpad[pad:pad + H, pad:pad + W, :] = x.astype(np.float64)
    wf = w.astype(np.float64)
    bf = bias.astype(np.float64)

    # High-precision reference: f64 accumulation, bias in f64, single final cast.
    acc64 = np.zeros((OH, OW, OC), dtype=np.float64)
    for kh in range(K):
        for kw in range(K):
            acc64 += xpad[kh:kh + OH, kw:kw + OW, :] @ wf[:, kh, kw, :].T
    ref = (acc64 + bf[None, None, :]).astype(np.float16)

    # Current stock-like path: f32 accum, cast f16, then f16 bias add (second rounding).
    acc32 = np.zeros((OH, OW, OC), dtype=np.float32)
    for kh in range(K):
        for kw in range(K):
            acc32 += (xpad[kh:kh + OH, kw:kw + OW, :].astype(np.float32)
                      @ wf[:, kh, kw, :].T.astype(np.float32))
    current = acc32.astype(np.float16)
    current = (current.astype(np.float32) + bias.astype(np.float32)).astype(np.float16)

    # Fused path: keep accum in f32, add bias in f32, single final cast.
    fused = (acc32 + bias.astype(np.float32)).astype(np.float16)

    d_current = ulp_distance(current, ref)
    d_fused = ulp_distance(fused, ref)
    d_bias_effect = ulp_distance(current, fused)
    return {
        "max_ulp_current_vs_ref": float(np.max(d_current)),
        "max_ulp_fused_vs_ref": float(np.max(d_fused)),
        "max_ulp_current_vs_fused": float(np.max(d_bias_effect)),
        "mean_ulp_current_vs_ref": float(np.mean(d_current)),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--shape", default="4,4,8,8,3")
    args = ap.parse_args()
    H, W, C, OC, K = [int(v) for v in args.shape.split(",")]
    rows = []
    for s in range(args.seeds):
        r = conv_once(H, W, C, OC, K, 1000 + s)
        rows.append(r)
        print("seed=%d %s" % (s, " ".join("%s=%.3f" % (k, v) for k, v in r.items())))
    print("aggregate max_current_vs_ref=%.3f max_fused_vs_ref=%.3f max_bias_effect=%.3f" % (
        max(r["max_ulp_current_vs_ref"] for r in rows),
        max(r["max_ulp_fused_vs_ref"] for r in rows),
        max(r["max_ulp_current_vs_fused"] for r in rows),
    ))


if __name__ == "__main__":
    main()
