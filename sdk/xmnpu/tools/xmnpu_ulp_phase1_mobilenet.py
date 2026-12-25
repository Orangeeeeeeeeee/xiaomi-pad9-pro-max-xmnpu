#!/usr/bin/env python3
"""Host-only Phase 1 estimate for fused-bias second rounding in a small
MobileNetV2-like inverted residual block.

This does not modify graph compiler/lowering/interpret or default device paths.
It quantifies how much of the observed ULP error is attributable to bias being
added after the conv output has already been rounded to f16.
"""
from __future__ import annotations

import argparse
import numpy as np

from xmnpu_ulp_accum_sim import f16_ulp, ulp_distance


def conv_layer(x, w, bias, pad, fused_bias):
    H, W, C = x.shape
    OC, K, _, _ = w.shape
    Hp, Wp = H + 2 * pad, W + 2 * pad
    OH, OW = H, W
    xpad = np.zeros((Hp, Wp, C), dtype=np.float64)
    xpad[pad:pad + H, pad:pad + W, :] = x.astype(np.float64)
    wf = w.astype(np.float64)
    acc32 = np.zeros((OH, OW, OC), dtype=np.float32)
    for kh in range(K):
        for kw in range(K):
            acc32 += (xpad[kh:kh + OH, kw:kw + OW, :].astype(np.float32)
                      @ wf[:, kh, kw, :].T.astype(np.float32))
    if fused_bias:
        out = (acc32 + bias.astype(np.float32)).astype(np.float16)
    else:
        out = acc32.astype(np.float16)
        out = (out.astype(np.float32) + bias.astype(np.float32)).astype(np.float16)
    return out


def high_precision_block(x, w1, b1, w2, b2, w3, b3, residual):
    h = conv_layer(x.astype(np.float64), w1.astype(np.float64), b1.astype(np.float64), 0, True)
    Cexp = w2.shape[0]
    dw = np.zeros((Cexp, 3, 3, Cexp), dtype=np.float64)
    for c in range(Cexp):
        dw[c, :, :, c] = w2[c].astype(np.float64)
    h2 = conv_layer(h.astype(np.float64), dw, b2.astype(np.float64), 1, True)
    out = conv_layer(h2.astype(np.float64), w3.astype(np.float64), b3.astype(np.float64), 0, True)
    out = (out.astype(np.float64) + residual.astype(np.float64)).astype(np.float16)
    return out


def f16_block(x, w1, b1, w2, b2, w3, b3, residual, fused_bias):
    Cexp = w2.shape[0]
    h = conv_layer(x, w1, b1, 0, fused_bias)
    dw = np.zeros((Cexp, 3, 3, Cexp), dtype=np.float16)
    for c in range(Cexp):
        dw[c, :, :, c] = w2[c]
    h2 = conv_layer(h, dw, b2, 1, fused_bias)
    out = conv_layer(h2, w3, b3, 0, fused_bias)
    out = (out.astype(np.float32) + residual.astype(np.float32)).astype(np.float16)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--channels", type=int, default=16)
    args = ap.parse_args()
    C = args.channels
    CE = C * 2
    agg = {"current": [], "fused": []}
    for s in range(args.seeds):
        r = np.random.default_rng(1000 + s)
        H = W = 8
        x = r.normal(size=(H, W, C)).astype(np.float16)
        w1 = r.normal(size=(CE, 1, 1, C)).astype(np.float16) * 0.1
        b1 = r.normal(size=(CE,)).astype(np.float16) * 0.1
        w2 = r.normal(size=(CE, 3, 3)).astype(np.float16) * 0.1
        b2 = r.normal(size=(CE,)).astype(np.float16) * 0.1
        w3 = r.normal(size=(C, 1, 1, CE)).astype(np.float16) * 0.1
        b3 = r.normal(size=(C,)).astype(np.float16) * 0.1
        residual = x.copy()

        ref = high_precision_block(x, w1, b1, w2, b2, w3, b3, residual)
        cur = f16_block(x, w1, b1, w2, b2, w3, b3, residual, False)
        fus = f16_block(x, w1, b1, w2, b2, w3, b3, residual, True)

        dc = float(np.max(ulp_distance(cur, ref)))
        df = float(np.max(ulp_distance(fus, ref)))
        agg["current"].append(dc)
        agg["fused"].append(df)
        print("seed=%d current_max_ulp=%.3f fused_max_ulp=%.3f" % (s, dc, df))
    print("aggregate current_max=%.3f fused_max=%.3f" % (
        max(agg["current"]), max(agg["fused"])))
    print("note: second-rounding removal alone does not address deep f16 storage accumulation")


if __name__ == "__main__":
    main()
