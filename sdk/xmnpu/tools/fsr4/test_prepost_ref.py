#!/usr/bin/env python3
"""Tests for tools/fsr4/fx_prepost_ref.py (FSR4 4.0.2 pre/post NumPy reference).

Run:  tools/mlvenv/bin/python tools/fsr4/test_prepost_ref.py
      tools/mlvenv/bin/python -m unittest tools/fsr4/test_prepost_ref.py

The tests compare the vectorised NumPy port against scalar per-pixel
transliterations of the HLSL (``_s_*`` helpers below), check the embedded
constant tables in pre.hlsl / post.hlsl byte-for-byte against the extracted
model weights, and run the pre -> fsr4_ref model -> post pipeline on
64x40 and 320x240 test cases.
"""

import json
import math
import os
import sys
import tempfile
import unittest

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import fx_prepost_ref as F  # noqa: E402

F32 = np.float32
F16 = np.float16

ROOT = os.path.dirname(os.path.dirname(HERE))
SDK = os.path.join(ROOT, "artifacts", "web", "fsr4", "fsr4-sdk-2.0.0", "Kits",
                   "FidelityFX", "upscalers", "fsr4")
SHADER_DIR = os.path.join(SDK, "internal", "shaders", "fsr4_model_v07_i8_balanced")
WEIGHTS_DIR = os.path.join(HERE, "weights")


# ===========================================================================
# Scalar transliterations of the HLSL (one pixel at a time)
# ===========================================================================
def _s_remove_srgb(x):
    x = F32(x)
    if x < F32(0.04045):
        return x / F32(12.92)
    return np.power((x + F32(0.055)) / F32(1.055), F32(2.4))


def _s_apply_srgb(x):
    x = F32(x)
    if x < F32(0.0031308):
        return F32(12.92) * x
    return F32(1.055) * np.power(x, F32(1.0) / F32(2.4)) - F32(0.055)


def _s_apply_pq(c):
    paper_white = F32(300.0)
    nit_max = F32(10000.0)
    m1 = F32(2610.0 / 4096.0 / 4.0)
    m2 = F32(2523.0 / 4096.0 * 128.0)
    c1 = F32(3424.0 / 4096.0)
    c2 = F32(2413.0 / 4096.0 * 32.0)
    c3 = F32(2392.0 / 4096.0 * 32.0)
    scale = paper_white / nit_max
    out = []
    for v in c:
        lp = np.power(np.maximum(F32(v) * scale, F32(1e-10)), m1)
        tm = np.power((c1 + c2 * lp) / (F32(1.0) + c3 * lp), m2)
        out.append(np.fmax(tm, F32(0.0)))
    return out


def _s_remove_pq(c):
    paper_white = F32(300.0)
    nit_max = F32(10000.0)
    m1 = F32(2610.0 / 4096.0 / 4.0)
    m2 = F32(2523.0 / 4096.0 * 128.0)
    c1 = F32(3424.0 / 4096.0)
    c2 = F32(2413.0 / 4096.0 * 32.0)
    c3 = F32(2392.0 / 4096.0 * 32.0)
    out = []
    for v in c:
        np_ = np.power(F32(v), F32(1.0) / m2)
        lin = np.power(np.maximum(np_ - c1, F32(0.0)) / (c2 - c3 * np_), F32(1.0) / m1)
        lin = lin * (nit_max / paper_white)
        out.append(np.fmax(lin, F32(0.0)))
    return out


def _s_apply_mulaw(c, cs):
    c = [F32(v) for v in c]
    if cs == F.COLORSPACE_NON_LINEAR:
        return c
    if cs == F.COLORSPACE_SRGB:
        c = [_s_remove_srgb(v) for v in c]
    elif cs == F.COLORSPACE_PQ:
        c = _s_remove_pq(c)
    out = []
    for v in c:
        t = F32(0.1174) * np.log(F32(1.0) + F32(150.0) * v)
        out.append(np.fmax(t, F32(0.0)))
    return out


def _s_remove_mulaw(c, cs):
    c = [F32(v) for v in c]
    if cs == F.COLORSPACE_NON_LINEAR:
        return c
    out = []
    for v in c:
        o = (np.exp(F32(8.51788) * v) - F32(1.0)) / F32(150.0)
        out.append(np.fmax(o, F32(0.0)))
    if cs == F.COLORSPACE_SRGB:
        out = [_s_apply_srgb(v) for v in out]
    elif cs == F.COLORSPACE_PQ:
        out = _s_apply_pq(out)
    return out


def _s_rgb2ycbcr(rgb):
    r, g, b = F32(rgb[0]), F32(rgb[1]), F32(rgb[2])
    y = r * F32(0.2126) + g * F32(0.7152) + b * F32(0.0722)
    cb = (b - y) / F32(1.8556)
    cr = (r - y) / F32(1.5748)
    return [y, cb, cr]


def _s_gauss(dist, factor):
    x = F32(factor) * F32(dist)
    return np.exp(x * x * F._EXP_INPUT_FACTOR)


def _s_cubic(x, b, c):
    x = F32(x)
    x2 = x * x
    x3 = x * x * x
    b = F32(b)
    c = F32(c)
    if x < F32(1.0):
        y = ((F32(12.0) - F32(9.0) * b - F32(6.0) * c) * x3
             + (F32(-18.0) + F32(12.0) * b + F32(6.0) * c) * x2
             + (F32(6.0) - F32(2.0) * b))
    elif x <= F32(2.0):
        y = ((F32(-1.0) * b - F32(6.0) * c) * x3
             + (F32(6.0) * b + F32(30.0) * c) * x2
             + (F32(-12.0) * b - F32(48.0) * c) * x
             + (F32(8.0) * b + F32(24.0) * c))
    else:
        y = F32(0.0)
    return y / F32(6.0)


def _s_bilinear(tex, u, v, round_fp16=False):
    """Texture2D<T>.SampleLevel(g_history_sampler, float2(u,v), 0)."""
    h, w = tex.shape[:2]
    x = np.fmin(np.fmax(F32(u) * F32(w) - F32(0.5), F32(0.0)), F32(w - 1))
    y = np.fmin(np.fmax(F32(v) * F32(h) - F32(0.5), F32(0.0)), F32(h - 1))
    x0 = int(np.floor(x))
    y0 = int(np.floor(y))
    fx = F32(x - F32(x0))
    fy = F32(y - F32(y0))
    x1 = min(x0 + 1, w - 1)
    y1 = min(y0 + 1, h - 1)
    x0 = min(max(x0, 0), w - 1)
    y0 = min(max(y0, 0), h - 1)
    t00 = tex[y0, x0].astype(F32)
    t10 = tex[y0, x1].astype(F32)
    t01 = tex[y1, x0].astype(F32)
    t11 = tex[y1, x1].astype(F32)
    val = ((F32(1.0) - fx) * (F32(1.0) - fy) * t00
           + fx * (F32(1.0) - fy) * t10
           + (F32(1.0) - fx) * fy * t01
           + fx * fy * t11)
    if round_fp16:
        val = val.astype(F16).astype(F32)
    return val


def _s_catmull(tex, u, v, tex_size, round_fp16=False):
    tx, ty = F32(tex_size[0]), F32(tex_size[1])
    u = F32(u)
    v = F32(v)
    sx = u * tx
    sy = v * ty
    px1 = np.floor(sx - F32(0.5)) + F32(0.5)
    py1 = np.floor(sy - F32(0.5)) + F32(0.5)
    fx = sx - px1
    fy = sy - py1
    w0x = fx * (F32(-0.5) + fx * (F32(1.0) - F32(0.5) * fx))
    w1x = F32(1.0) + fx * fx * (F32(-2.5) + F32(1.5) * fx)
    w2x = fx * (F32(0.5) + fx * (F32(2.0) - F32(1.5) * fx))
    w3x = fx * fx * (F32(-0.5) + F32(0.5) * fx)
    w0y = fy * (F32(-0.5) + fy * (F32(1.0) - F32(0.5) * fy))
    w1y = F32(1.0) + fy * fy * (F32(-2.5) + F32(1.5) * fy)
    w2y = fy * (F32(0.5) + fy * (F32(2.0) - F32(1.5) * fy))
    w3y = fy * fy * (F32(-0.5) + F32(0.5) * fy)
    w12x = w1x + w2x
    w12y = w1y + w2y
    off12x = w2x / w12x
    off12y = w2y / w12y
    px0 = (px1 - F32(1.0)) / tx
    px3 = (px1 + F32(2.0)) / tx
    px12 = (px1 + off12x) / tx
    py0 = (py1 - F32(1.0)) / ty
    py3 = (py1 + F32(2.0)) / ty
    py12 = (py1 + off12y) / ty
    taps = [
        (px0, py0, w0x, w0y),
        (px12, py0, w12x, w0y),
        (px3, py0, w3x, w0y),
        (px0, py12, w0x, w12y),
        (px12, py12, w12x, w12y),
        (px3, py12, w3x, w12y),
        (px0, py3, w0x, w3y),
        (px12, py3, w12x, w3y),
        (px3, py3, w3x, w3y),
    ]
    res = np.zeros(tex.shape[2], dtype=F32)
    for (uu, vv, wx, wy) in taps:
        res = res + (_s_bilinear(tex, uu, vv, round_fp16) * wx) * wy
    return res


def _s_round(x):
    x = F32(x)
    if x >= F32(0.0):
        return int(np.floor(x + F32(0.5)))
    return int(np.ceil(x - F32(0.5)))


def _s_depth(depth, ix, iy):
    h, w = depth.shape[:2]
    if ix < 0 or iy < 0 or ix >= w or iy >= h:
        return F32(0.0)
    return F32(depth[iy, ix])


def _s_dilate(depth, tid_x, tid_y, p):
    if not p.low_res_mv:
        return (int(tid_x), int(tid_y))
    inv_x, inv_y = p.inv_scale
    ox, oy = p.origin_offset
    cx = _s_round(F32(tid_x) * inv_x + ox)
    cy = _s_round(F32(tid_y) * inv_y + oy)
    closest = _s_depth(depth, cx, cy)
    sel = (cx, cy)
    for (dx, dy) in F._DEPTH_OFFSETS:
        nx = _s_round((F32(tid_x) + F32(dx)) * inv_x + ox)
        ny = _s_round((F32(tid_y) + F32(dy)) * inv_y + oy)
        d = _s_depth(depth, nx, ny)
        if (d > closest) if p.depth_inverted else (d < closest):
            closest = d
            sel = (nx, ny)
    return sel


def _s_upscale(color_lr, x, y, p, exposure):
    h_lr, w_lr = color_lr.shape[:2]
    inv_sx, inv_sy = p.inv_scale
    sx, sy = p.scale
    jsx, jsy = p.jitter
    pos_x = ((F32(-0.5) + inv_sx / F32(2.0)) + F32(x) * inv_sx) + jsx
    pos_y = ((F32(-0.5) + inv_sy / F32(2.0)) + F32(y) * inv_sy) + jsy
    xl = int(np.floor(pos_x))
    xr = xl + 1
    yt = int(np.floor(pos_y))
    yb = yt + 1

    def load(ix, iy):
        ix = min(max(ix, 0), w_lr - 1)
        iy = min(max(iy, 0), h_lr - 1)
        return _s_apply_mulaw(color_lr[iy, ix] * exposure, p.colorspace)

    s_tl = load(xl, yt)
    s_tr = load(xr, yt)
    s_bl = load(xl, yb)
    s_br = load(xr, yb)
    x1 = _s_gauss(abs(F32(xl) - pos_x), sx)
    x2 = _s_gauss(abs(F32(xr) - pos_x), sx)
    y1 = _s_gauss(abs(F32(yt) - pos_y), sy)
    y2 = _s_gauss(abs(F32(yb) - pos_y), sy)
    w_tl = x1 * y1
    w_tr = x2 * y1
    w_bl = x1 * y2
    w_br = x2 * y2
    wsum = w_tl + w_tr + w_bl + w_br
    cw = np.fmax(np.fmax(np.fmax(w_tl, w_tr), w_bl), w_br)
    rgb = [(w_tl * s_tl[i] + w_tr * s_tr[i] + w_bl * s_bl[i] + w_br * s_br[i]) / wsum
           for i in range(3)]
    return rgb, cw


def _s_norm_half(v, fp16_math):
    if fp16_math:
        h = F16(v)
        return F16(F16(2) * h - F16(1))
    h = F32(F16(v))
    return F16(F32(2.0) * h - F32(1.0))


def _s_pre_pixel(color_lr, p, depth, vel, hist_tex, rec_tex, exposure, x, y,
                 fp16_storage, fp16_math):
    up_rgb, cw = _s_upscale(color_lr, x, y, p, exposure)
    tsw = cw * F32(0.1)
    mvp = _s_dilate(depth, x, y, p)
    # r_velocity[mvp] (unchecked load: OOB -> 0)
    vh, vw = vel.shape[0], vel.shape[1]
    if 0 <= mvp[0] < vw and 0 <= mvp[1] < vh:
        v0 = F32(vel[mvp[1], mvp[0], 0]) * p.mv_scale[0]
        v1 = F32(vel[mvp[1], mvp[0], 1]) * p.mv_scale[1]
    else:
        v0 = F32(0.0) * p.mv_scale[0]
        v1 = F32(0.0) * p.mv_scale[1]
    if p.jittered_motion_vectors:
        v0 = v0 - p.jitter_cancellation[0]
        v1 = v1 - p.jitter_cancellation[1]
    dis = (math.isnan(float(v0)) or math.isnan(float(v1))
           or math.isinf(float(v0)) or math.isinf(float(v1))
           or v0 > F32(1000000.0) or v1 > F32(1000000.0))
    if dis:
        v0, v1 = F32(0.0), F32(0.0)
    if p.reset:
        hist = [F32(up_rgb[0]), F32(up_rgb[1]), F32(up_rgb[2])]
        rec = [F32(0.0)] * 4
    else:
        hist = [F32(0.0)] * 3
        rec = [F32(0.0)] * 4
        if not dis:
            hx = F32(x) + v0 * F32(p.width)
            hy = F32(y) + v1 * F32(p.height)
            uu = (hx + F32(0.5)) / p.tex_size[0]
            vv = (hy + F32(0.5)) / p.tex_size[1]
            if F32(0.0) <= hx <= F32(p.width - 1) and F32(0.0) <= hy <= F32(p.height - 1):
                hist = list(_s_catmull(hist_tex, uu, vv, p.tex_size, fp16_storage))
                rec = list(_s_bilinear(rec_tex, uu, vv, fp16_storage))
            hist = [np.fmax(h, F32(0.0)) for h in hist]
            hist = [tsw * up_rgb[i] + (F32(1.0) - tsw) * hist[i] for i in range(3)]
    reproj = [F16(h) if fp16_storage else F32(h) for h in hist]
    yc_in = _s_rgb2ycbcr(up_rgb)
    yc_hist = _s_rgb2ycbcr(hist)
    dcb = yc_in[1] - yc_hist[1]
    dcr = yc_in[2] - yc_hist[2]
    dist = np.sqrt(dcb * dcb + dcr * dcr + F32(1e-6))
    feats = np.empty(7, dtype=F16)
    if fp16_storage:
        feats[0] = _s_norm_half(yc_in[0], fp16_math)
        feats[1] = _s_norm_half(yc_hist[0], fp16_math)
        feats[2] = F16(dist)
        for i in range(4):
            feats[3 + i] = _s_norm_half(rec[i], fp16_math)
    else:
        feats[0] = F32(2.0) * yc_in[0] - F32(1.0)
        feats[1] = F32(2.0) * yc_hist[0] - F32(1.0)
        feats[2] = dist
        for i in range(4):
            feats[3 + i] = F32(2.0) * rec[i] - F32(1.0)
    return {
        "features": feats,
        "reproj": np.array(reproj, dtype=F16 if fp16_storage else F32),
        "history": np.array(hist, dtype=F32),
        "upscaled": np.array(up_rgb, dtype=F32),
        "center_weight": F32(cw),
        "tsw": F32(tsw),
        "velocity": (F32(v0), F32(v1)),
        "disocclusion": bool(dis),
        "mv_pos": mvp,
    }


def _s_model_filter(color_lr, reproj, filt, p, exposure, x, y):
    h_lr, w_lr = color_lr.shape[:2]
    f0, f1, f2, f3 = (F32(v) for v in filt)
    e_pos = np.exp(f0)
    e_neg = np.exp(-f0)
    correlation = (e_pos - e_neg) / (e_pos + e_neg)
    sfx = F32(2.0) / (F32(1.0) + np.exp(-f1))
    sfy = F32(2.0) / (F32(1.0) + np.exp(-f2))
    sfx2 = sfx * sfx
    sfy2 = sfy * sfy
    sfxy = sfx * sfy
    inv_sx, inv_sy = p.inv_scale
    jsx, jsy = p.jitter
    lr_pos_x = ((F32(-0.5) + inv_sx / F32(2.0)) + F32(x) * inv_sx) + jsx
    lr_pos_y = ((F32(-0.5) + inv_sy / F32(2.0)) + F32(y) * inv_sy) + jsy
    lr_ix = _s_round(lr_pos_x)
    lr_iy = _s_round(lr_pos_y)
    up = [F32(0.0)] * 3
    total = F32(0.0)
    for dy in range(3):
        y_in_u = (lr_iy + dy - 1) & 0xFFFFFFFF
        y_in_f = F32(float(y_in_u))
        y_in_i = np.int32(np.uint32(y_in_u))
        y_dist = (y_in_f - lr_pos_y) * p.scale[1]
        y_dist2 = y_dist * y_dist
        for dx in range(3):
            x_in_u = (lr_ix + dx - 1) & 0xFFFFFFFF
            x_in_f = F32(float(x_in_u))
            x_in_i = np.int32(np.uint32(x_in_u))
            x_dist = (x_in_f - lr_pos_x) * p.scale[0]
            x_dist2 = x_dist * x_dist
            quad = x_dist2 * sfx2 + (F32(2.0) * correlation * (x_dist * y_dist)) * sfxy + y_dist2 * sfy2
            gw = np.exp(F._EXP_INPUT_FACTOR * quad)
            total = total + gw
            xi = min(max(int(x_in_i), 0), w_lr - 1)
            yi = min(max(int(y_in_i), 0), h_lr - 1)
            s = _s_apply_mulaw(color_lr[yi, xi] * exposure, p.colorspace)
            for i in range(3):
                up[i] = up[i] + s[i] * gw
    up = [up[i] / total for i in range(3)]
    bf = F32(1.0) / (F32(1.0) + np.exp(-f3))
    res = [up[i] * (F32(1.0) - bf) + F32(reproj[y, x, i]) * bf for i in range(3)]
    return np.array(res, dtype=F32), bf


def _s_post_pixel(mo, color_lr, reproj, p, exposure, x, y, rec_dtype):
    model_color, bf = _s_model_filter(color_lr, reproj, mo[y, x, 0:4], p, exposure, x, y)
    rec = mo[y, x, 4:8].astype(F32)
    sig = F32(1.0) / (F32(1.0) + np.exp(-rec))
    if rec_dtype == "u8":
        q = np.clip(sig, F32(0.0), F32(1.0)) * F32(255.0)
        recv = np.rint(q).astype(F32) / F32(255.0)
        recv = recv.astype(F32)
    else:
        recv = sig.astype(F16)
    hist = model_color.astype(F16)
    if p.rcas_enabled:
        final = model_color.copy()
    else:
        final = np.array(_s_remove_mulaw(list(model_color), p.colorspace), dtype=F32) / exposure
    final = np.fmin(np.fmax(final, F32(0.0)), F32(64000.0)).astype(F32)
    return final, hist, recv, model_color, bf


# ===========================================================================
# Helpers
# ===========================================================================
def _make_case(seed, h_lr, w_lr, scale=2, **kw):
    rng = np.random.default_rng(seed)
    h = int(round(h_lr * scale))
    w = int(round(w_lr * scale))
    p = F.MLSRParams(w, h, w_lr, h_lr, **kw)
    return rng, p


# ===========================================================================
# 1. Constants / colourspace / weights tables
# ===========================================================================
class TestConstantsAndColorspace(unittest.TestCase):
    def test_hlsl_scalar_constants_exact(self):
        # float32 literals as written in the HLSL sources
        self.assertEqual(float(F._MULAW_A), float(np.float32(0.1174)))
        self.assertEqual(float(F._MULAW_B), float(np.float32(150.0)))
        self.assertEqual(float(F._INVMULAW_A), float(np.float32(8.51788)))
        self.assertEqual(float(F._OUTPUT_MAX), float(np.float32(64000.0)))
        self.assertEqual(float(F._HISTORY_RECT_ALPHA), float(np.float32(0.1)))
        # -0.5f / (0.47f * 0.47f): both operands are float literals -> float arithmetic
        expected = np.float32(-0.5) / (np.float32(0.47) * np.float32(0.47))
        self.assertEqual(float(F._EXP_INPUT_FACTOR), float(expected))
        # the float32 constant must stay within 1 double-ulp of the true value
        self.assertAlmostEqual(float(F._EXP_INPUT_FACTOR), -0.5 / (0.47 * 0.47), places=6)

    def test_mulaw_literal_formula(self):
        rng = np.random.default_rng(1)
        x = rng.uniform(0.0, 1.0, size=(3, 4, 3)).astype(F32)
        got = F.apply_mulaw(x, "linear")
        exp = (np.float32(0.1174) * np.log(np.float32(1.0) + np.float32(150.0) * x)).astype(F32)
        np.testing.assert_array_equal(got, exp)
        # scalar transliteration agrees bit-exactly
        for i in range(3):
            for j in range(4):
                s = _s_apply_mulaw(x[i, j], F.COLORSPACE_LINEAR)
                np.testing.assert_array_equal(got[i, j], np.array(s, dtype=F32))
        got2 = F.apply_mulaw(x, "nonlinear")
        np.testing.assert_array_equal(got2, x)
        # negative input -> max(...,0) -> 0 (log(NaN) -> NaN -> max(NaN,0) = 0 in D3D)
        neg = np.array([[[-0.1, 0.5, -1.0]]], dtype=F32)
        out = F.apply_mulaw(neg, "linear")
        self.assertEqual(float(out[0, 0, 0]), 0.0)
        self.assertEqual(float(out[0, 0, 2]), 0.0)
        self.assertGreater(float(out[0, 0, 1]), 0.0)

    def test_remove_mulaw_literal_formula(self):
        rng = np.random.default_rng(2)
        x = rng.uniform(0.0, 0.8, size=(2, 3, 3)).astype(F32)
        got = F.remove_mulaw(x, "linear")
        exp = np.maximum((np.exp(np.float32(8.51788) * x) - np.float32(1.0)) / np.float32(150.0),
                         np.float32(0.0)).astype(F32)
        np.testing.assert_array_equal(got, exp)
        got2 = F.remove_mulaw(x, "nonlinear")
        np.testing.assert_array_equal(got2, x)
        for i in range(2):
            for j in range(3):
                s = _s_remove_mulaw(x[i, j], F.COLORSPACE_LINEAR)
                np.testing.assert_array_equal(got[i, j], np.array(s, dtype=F32))

    def test_mulaw_roundtrip(self):
        rng = np.random.default_rng(3)
        x = rng.uniform(0.0, 1.0, size=(16, 16, 3)).astype(F32)
        for cs in ("linear", "srgb", "pq"):
            y = F.apply_mulaw(x, cs)
            z = F.remove_mulaw(y, cs)
            np.testing.assert_allclose(z, x, rtol=2e-5, atol=2e-6, err_msg=cs)
        # srgb/pq encode-decode vector vs scalar
        for cs_name, ENC, DEC in (("srgb", F.apply_srgb, F.remove_srgb), ("pq", F.apply_pq, F.remove_pq)):
            enc = ENC(x)
            dec = DEC(enc)
            np.testing.assert_allclose(dec, x, rtol=2e-4, atol=5e-5, err_msg=cs_name)
            for i in range(3):
                for j in range(3):
                    if cs_name == "srgb":
                        s = _s_apply_srgb(F32(x[i, j, 0]))
                        self.assertAlmostEqual(float(enc[i, j, 0]), float(s), places=6)
                    else:
                        s = _s_apply_pq([x[i, j, 0]])[0]
                        self.assertAlmostEqual(float(enc[i, j, 0]), float(s), places=6)

    def test_rgb2ycbcr_known(self):
        out = F.rgb_to_ycbcr(np.array([[[1, 1, 1], [0, 0, 0], [1, 0, 0], [0.5, 0.5, 0.5]]],
                                      dtype=F32))
        np.testing.assert_allclose(out[0, 0], [1.0, 0.0, 0.0], atol=1e-6)
        np.testing.assert_allclose(out[0, 1], [0.0, 0.0, 0.0], atol=1e-6)
        np.testing.assert_allclose(out[0, 2], [0.2126, -0.2126 / 1.8556, 0.7874 / 1.5748], atol=1e-6)
        np.testing.assert_allclose(out[0, 3], [0.5, 0.0, 0.0], atol=1e-6)
        for k in range(4):
            s = _s_rgb2ycbcr(np.array([[[1, 1, 1], [0, 0, 0], [1, 0, 0], [0.5, 0.5, 0.5]]],
                                      dtype=F32)[0, k])
            np.testing.assert_array_equal(out[0, k], np.array(s, dtype=F32))

    def test_gaussian_filter_weight(self):
        f = F.filter_weight_gaussian
        self.assertEqual(float(f(0.0, 2.0)), 1.0)
        for dist, fac in [(0.25, 2.0), (0.5, 1.5), (1.0, 2.0), (0.05, 2.0)]:
            x = fac * dist
            exp = math.exp(x * x * (-0.5 / (0.47 * 0.47)))
            self.assertAlmostEqual(float(f(dist, fac)), exp, delta=2e-6)
            self.assertAlmostEqual(float(f(dist, fac)), float(_s_gauss(dist, fac)), delta=0)

    def test_cubic_filter_weight(self):
        f = F.filter_weight_cubic
        self.assertEqual(float(f(0.0, 0.0, 0.5)), 1.0)
        self.assertEqual(float(f(1.0, 0.0, 0.5)), 0.0)
        self.assertAlmostEqual(float(f(1.5, 0.0, 0.5)), -0.0625, places=6)
        self.assertEqual(float(f(2.5, 0.0, 0.5)), 0.0)
        for x in (0.0, 0.3, 0.9, 1.0, 1.2, 1.9, 2.0, 2.1):
            self.assertEqual(float(f(x, 0.25, 0.5)), float(_s_cubic(x, 0.25, 0.5)))

    def _extract_dwords(self, path, name):
        import re
        src = open(path, "r").read()
        m = re.search(r"static const uint %s\[(\d+)\]\s*=\s*\{(.*?)\};" % re.escape(name), src, re.S)
        if not m:
            raise AssertionError("array %s not found in %s" % (name, path))
        body = re.sub(r"//[^\n]*", "", m.group(2))
        return np.array([int(x, 16) for x in re.findall(r"0x[0-9a-fA-F]+", body)], dtype=np.uint32)

    def test_hlsl_pre_tables_byte_exact(self):
        """pre.hlsl embedded p0 weights/bias/quant scale == model.json / weights/p00_*.bin."""
        pre = os.path.join(SHADER_DIR, "pre.hlsl")
        wbin = os.path.join(WEIGHTS_DIR, "p00_weights.bin")
        bbin = os.path.join(WEIGHTS_DIR, "p00_bias.bin")
        if not (os.path.exists(pre) and os.path.exists(wbin)):
            self.skipTest("SDK / weights not available")
        dw = self._extract_dwords(pre, "embedded_encoder1_DownscaleStridedConv2x2_downscale_conv_weight_dwords")
        self.assertEqual(len(dw), 256)
        blob = b"".join(int(x).to_bytes(4, "little") for x in dw)
        self.assertEqual(blob, open(wbin, "rb").read())
        db = self._extract_dwords(pre, "embedded_encoder1_DownscaleStridedConv2x2_downscale_conv_bias_dwords")
        self.assertEqual(len(db), 8)
        bblob = b"".join(int(x & 0xffff).to_bytes(2, "little") + int((x >> 16) & 0xffff).to_bytes(2, "little")
                         for x in db)
        self.assertEqual(bblob, open(bbin, "rb").read())
        # quantization scale
        import re
        src = open(pre, "r").read()
        m = re.search(r"downscale_quantizationScale\s*=\s*([0-9.eE+-]+);", src)
        self.assertIsNotNone(m)
        with open(os.path.join(HERE, "model.json")) as f:
            mj = json.load(f)
        q_model = mj["passes"][0]["output"]["scale"]
        self.assertEqual(float(m.group(1)), q_model)
        self.assertEqual(np.float32(float(m.group(1))), np.float32(q_model))
        self.assertEqual(mj["passes"][0]["role"], "prepass")
        self.assertEqual(mj["passes"][0]["name"], "encoder1.DownscaleStridedConv2x2")

    def test_hlsl_post_tables_byte_exact(self):
        """post.hlsl embedded p13 tables == weights/p13_*.bin; call scalars == model.json."""
        post = os.path.join(SHADER_DIR, "post.hlsl")
        if not os.path.exists(post):
            self.skipTest("SDK not available")
        import re
        with open(os.path.join(HERE, "model.json")) as f:
            mj = json.load(f)
        p13 = mj["passes"][13]
        pairs_w = [
            ("dw_weight", "embedded__decoder2_ResidualBlock_2_body_conv_dw_weight_quant_export_handler_QuantizeLinear_output_0_dwords"),
            ("pw_expand_weight", "embedded__decoder2_ResidualBlock_2_body_conv_pw_expand_weight_quant_export_handler_QuantizeLinear_output_0_dwords"),
            ("pw_contract_weight", "embedded__decoder2_ResidualBlock_2_body_conv_pw_contract_weight_quant_export_handler_QuantizeLinear_output_0_dwords"),
            ("ct2d_weight", "embedded_hwcn__decoder2_UpscaleConvTranspose2x2_upscale_conv_weight_quant_export_handler_QuantizeLinear_output_0_dwords"),
        ]
        for key, name in pairs_w:
            dw = self._extract_dwords(post, name)
            blob = b"".join(int(x).to_bytes(4, "little") for x in dw)
            wpath = os.path.join(HERE, p13["weights"][key]["raw_file"])
            if not os.path.exists(wpath):
                self.skipTest("weights not extracted")
            self.assertEqual(blob, open(wpath, "rb").read(), key)
        pairs_b = [
            ("dw_bias", "embedded_decoder2_ResidualBlock_2_body_conv_dw_bias_dwords"),
            ("pw_expand_bias", "embedded_decoder2_ResidualBlock_2_body_conv_pw_expand_bias_dwords"),
            ("pw_contract_bias", "embedded_decoder2_ResidualBlock_2_body_conv_pw_contract_bias_dwords"),
            ("ct2d_bias", "embedded_decoder2_UpscaleConvTranspose2x2_upscale_conv_bias_dwords"),
        ]
        for key, name in pairs_b:
            dw = self._extract_dwords(post, name)
            blob = b"".join(int(x & 0xffff).to_bytes(2, "little") + int((x >> 16) & 0xffff).to_bytes(2, "little")
                            for x in dw)
            wpath = os.path.join(HERE, p13["weights"][key]["raw_file"])
            if not os.path.exists(wpath):
                self.skipTest("weights not extracted")
            self.assertEqual(blob, open(wpath, "rb").read(), key)
        src = open(post, "r").read()
        m = re.search(r"FusedConv2D_DW_Conv2D_PW_Relu_Conv2D_Add_ConvTranspose2D\(([^)]*)\)", src)
        self.assertIsNotNone(m)
        nums = [float(v.strip()) for v in m.group(1).split(",")[:5]]
        sc = p13["scalars"]
        exp = [sc["rcprOutputScale0"], sc["inputScale1"], sc["rcprOutputScale1"],
               sc["inputScale2"], sc["cnbOutputScale"]]
        self.assertEqual(nums, exp)
        self.assertEqual(p13["role"], "post")


# ===========================================================================
# 2. Texture primitives
# ===========================================================================
class TestTexturePrimitives(unittest.TestCase):
    def test_hround_ties_away(self):
        cases = {0.5: 1, -0.5: -1, 1.5: 2, -1.5: -2, 2.5: 3, 0.49: 0, 0.51: 1, -0.49: 0, -0.51: -1, 0.0: 0}
        for x, e in cases.items():
            self.assertEqual(int(F._hround(np.float32(x))), e, x)

    def test_bilinear_clamp_matches_scalar(self):
        rng = np.random.default_rng(10)
        tex = rng.uniform(0, 1, size=(5, 4, 3)).astype(F16)
        us = np.array([-0.3, 0.0, 0.1, 0.5, 0.9, 1.0, 1.4, 0.37], dtype=F32)
        vs = np.array([-0.2, 1.3, 0.0, 0.25, 0.75, 1.0, 0.5, 0.62], dtype=F32)
        uu, vv = np.meshgrid(us, vs)
        got = F.bilinear_clamp(tex, uu, vv, round_fp16=True)
        for i in range(len(vs)):
            for j in range(len(us)):
                exp = _s_bilinear(tex, us[j], vs[i], round_fp16=True)
                np.testing.assert_array_equal(got[i, j], exp)
        got2 = F.bilinear_clamp(tex, uu, vv, round_fp16=False)
        for i in range(len(vs)):
            for j in range(len(us)):
                exp = _s_bilinear(tex, us[j], vs[i], round_fp16=False)
                np.testing.assert_array_equal(got2[i, j], exp)

    def test_catmull_rom_matches_scalar(self):
        rng = np.random.default_rng(11)
        tex = rng.uniform(0, 1, size=(13, 11, 3)).astype(F16)
        tex_size = (F32(11), F32(13))
        us = np.array([-0.1, 0.0, 0.13, 0.5, 0.87, 1.0, 1.1], dtype=F32)
        vs = np.array([0.0, 0.33, 1.0, 0.5, 0.9, 0.07], dtype=F32)
        uu, vv = np.meshgrid(us, vs)
        for round_samples in (True, False):
            got = F.sample_texture_catmull_rom(tex, uu, vv, tex_size, round_samples=round_samples)
            for i in range(len(vs)):
                for j in range(len(us)):
                    exp = _s_catmull(tex, us[j], vs[i], tex_size, round_samples)
                    np.testing.assert_array_equal(got[i, j], exp,
                                                  err_msg="u=%s v=%s" % (us[j], vs[i]))

    def test_gather_oob_zero_and_clamped(self):
        tex = np.arange(12, dtype=F32).reshape(3, 4)
        ix = np.array([[-1, 0, 3, 4], [1, 2, -5, 10]])
        iy = np.array([[-1, 0, 2, 3], [0, 2, 1, 1]])
        got = F.gather_zero(tex, ix, iy)
        exp = np.zeros_like(got)
        for i in range(2):
            for j in range(4):
                if 0 <= ix[i, j] < 4 and 0 <= iy[i, j] < 3:
                    exp[i, j] = tex[iy[i, j], ix[i, j]]
        np.testing.assert_array_equal(got, exp)
        gotc = F.gather_clamped(tex, ix, iy)
        for i in range(2):
            for j in range(4):
                self.assertEqual(float(gotc[i, j]),
                                 float(tex[min(max(iy[i, j], 0), 2), min(max(ix[i, j], 0), 3)]))


# ===========================================================================
# 3. Upscale / dilate / pre
# ===========================================================================
class TestUpscaleDilatePre(unittest.TestCase):
    def test_optimized_upscale_matches_scalar(self):
        for (wl, hl, w, h, jitter) in [(9, 6, 18, 12, (0.3, -0.25)), (10, 8, 15, 12, (0.0, 0.0)),
                                       (7, 5, 21, 15, (0.4, 0.2))]:
            rng = np.random.default_rng(wl * 100 + hl)
            p = F.MLSRParams(w, h, wl, hl, jitter=jitter)
            color = rng.uniform(0, 1, size=(hl, wl, 3)).astype(F32)
            xs = np.arange(w, dtype=F32)
            ys = np.arange(h, dtype=F32)
            for exposure in (1.0, 0.5, 2.3):
                got_rgb, got_cw = F.optimized_input_upscale_user(
                    xs, ys, p.origin_offset, F32(exposure), color, p)
                for y in range(h):
                    for x in range(w):
                        exp_rgb, exp_cw = _s_upscale(color, x, y, p, F32(exposure))
                        np.testing.assert_array_equal(
                            got_rgb[y, x], np.array(exp_rgb, dtype=F32),
                            err_msg="rgb (%d,%d) size %dx%d" % (x, y, w, h))
                        self.assertEqual(float(got_cw[y, x]), float(exp_cw),
                                         "cw (%d,%d) size %dx%d" % (x, y, w, h))

    def test_dilate_mv_matches_scalar_and_modes(self):
        rng = np.random.default_rng(20)
        for inverted in (False, True):
            for (wl, hl, w, h) in [(8, 6, 16, 12), (10, 8, 15, 12)]:
                p = F.MLSRParams(w, h, wl, hl, depth_inverted=inverted)
                depth = rng.uniform(0.1, 2.0, size=(hl, wl)).astype(F32)
                git = np.broadcast_to(np.arange(w, dtype=F32)[None, :], (h, w))
                gity = np.broadcast_to(np.arange(h, dtype=F32)[:, None], (h, w))
                got = F.dilate_mv(git, gity, p.origin_offset, depth, p)
                for y in range(h):
                    for x in range(w):
                        exp = _s_dilate(depth, x, y, p)
                        self.assertEqual((int(got[y, x, 0]), int(got[y, x, 1])), exp,
                                         "x=%d y=%d inv=%s" % (x, y, inverted))
        # high-res MV: identity
        p_hr = F.MLSRParams(16, 12, 8, 6, low_res_mv=False)
        git = np.broadcast_to(np.arange(16, dtype=F32)[None, :], (12, 16))
        gity = np.broadcast_to(np.arange(12, dtype=F32)[:, None], (12, 16))
        got = F.dilate_mv(git, gity, p_hr.origin_offset, None, p_hr)
        np.testing.assert_array_equal(got[..., 0], git.astype(np.int32))
        np.testing.assert_array_equal(got[..., 1], gity.astype(np.int32))

    def test_pre_reset_matches_scalar(self):
        rng, p = _make_case(30, 6, 9, reset=True)
        wl, hl = 9, 6
        color = rng.uniform(0, 1, size=(hl, wl, 3)).astype(F32)
        exposure = 1.25
        res = F.pre_process(color, p, input_exposure=exposure, keep_debug=True)
        self.assertEqual(res.features.shape, (12, 18, 7))
        self.assertEqual(res.features.dtype, F16)
        self.assertEqual(res.reprojected_color.dtype, F16)
        w, h = 18, 12
        empty = np.zeros((hl, wl, 2), dtype=F32)
        zd = np.zeros((hl, wl), dtype=F32)
        for y in range(h):
            for x in range(w):
                s = _s_pre_pixel(color, p, zd, empty, None, None, F32(exposure), x, y, True, True)
                np.testing.assert_array_equal(res.features[y, x], s["features"],
                                              "features (%d,%d)" % (x, y))
                np.testing.assert_array_equal(res.reprojected_color[y, x], s["reproj"])
                np.testing.assert_array_equal(res.upscaled_color[y, x], s["upscaled"])
                np.testing.assert_array_equal(res.history[y, x], s["history"])
                self.assertEqual(float(res.center_weight[y, x]), float(s["center_weight"]))
                self.assertEqual(bool(res.disocclusion[y, x]), False)
        # reset ignores history/recurrent even if provided
        hist = rng.uniform(0.1, 0.5, size=(h, w, 3)).astype(F16)
        rec = rng.uniform(0, 1, size=(h, w, 4)).astype(F16)
        res2 = F.pre_process(color, p, history_color=hist, recurrent=rec,
                             input_exposure=exposure)
        np.testing.assert_array_equal(res2.features, res.features)
        np.testing.assert_array_equal(res2.reprojected_color, res.reprojected_color)

    def test_pre_temporal_matches_scalar(self):
        for (wl, hl, w, h, jitter, jmv, inverted) in [
                (9, 6, 18, 12, (0.3, -0.2), False, False),
                (10, 8, 15, 12, (0.0, 0.0), True, True),
        ]:
            rng = np.random.default_rng(40 + wl)
            p = F.MLSRParams(w, h, wl, hl, jitter=jitter, jittered_motion_vectors=jmv,
                             previous_jitter=(0.1, -0.05) if jmv else None,
                             depth_inverted=inverted, reset=False)
            color = rng.uniform(0, 1, size=(hl, wl, 3)).astype(F32)
            depth = rng.uniform(0.0, 2.0, size=(hl, wl)).astype(F32)
            vel = rng.uniform(-0.15, 0.15, size=(hl, wl, 2)).astype(F32)
            hist_tex = rng.uniform(0.0, 0.6, size=(h, w, 3)).astype(F16)
            rec_tex = rng.uniform(0.0, 1.0, size=(h, w, 4)).astype(F16)
            exposure = 0.8
            res = F.pre_process(color, p, depth=depth, velocity=vel,
                                history_color=hist_tex, recurrent=rec_tex,
                                input_exposure=exposure, keep_debug=True)
            for y in range(h):
                for x in range(w):
                    s = _s_pre_pixel(color, p, depth, vel, hist_tex, rec_tex, F32(exposure),
                                     x, y, True, True)
                    np.testing.assert_array_equal(res.features[y, x], s["features"],
                                                  "size %dx%d features (%d,%d)" % (w, h, x, y))
                    np.testing.assert_array_equal(res.reprojected_color[y, x], s["reproj"])
                    np.testing.assert_array_equal(res.history[y, x], s["history"])
                    np.testing.assert_array_equal(res.upscaled_color[y, x], s["upscaled"])
                    self.assertEqual(float(res.center_weight[y, x]), float(s["center_weight"]))
                    self.assertEqual(float(res.temporal_sample_weight[y, x]), float(s["tsw"]))
                    self.assertEqual(bool(res.disocclusion[y, x]), s["disocclusion"])
                    np.testing.assert_array_equal(res.velocity[y, x],
                                                  np.array(s["velocity"], dtype=F32))
                    self.assertEqual(tuple(int(v) for v in res.mv_dilated_pos[y, x]), s["mv_pos"])

    def test_pre_disocclusion_and_offscreen(self):
        wl, hl, w, h = 8, 6, 16, 12
        p = F.MLSRParams(w, h, wl, hl, reset=False)
        color = np.full((hl, wl, 3), 0.4, dtype=F32)
        vel = np.zeros((hl, wl, 2), dtype=F32)
        vel[0, 0] = np.nan
        vel[0, 1, 0] = np.inf
        vel[0, 2, 1] = 2e6
        hist_tex = np.full((h, w, 3), 0.25, dtype=F16)
        rec_tex = np.full((h, w, 4), 0.5, dtype=F16)
        res = F.pre_process(color, p, velocity=vel, history_color=hist_tex,
                            recurrent=rec_tex, keep_debug=True)
        for (yy, xx) in [(0, 0), (0, 1), (0, 2)]:
            self.assertTrue(bool(res.disocclusion[yy, xx]))
            np.testing.assert_array_equal(res.velocity[yy, xx], np.array([0.0, 0.0], dtype=F32))
            # disocclusion: the whole reprojection+blend block is skipped -> history=0,
            # recurrent=0 -> ch1 = -1, ch3..6 = -1
            np.testing.assert_array_equal(res.history[yy, xx], np.zeros(3, dtype=F32))
            self.assertEqual(float(res.features[yy, xx, 1]), -1.0)
            for k in range(3, 7):
                self.assertEqual(float(res.features[yy, xx, k]), -1.0)
        # offscreen: push history outside
        vel2 = np.zeros((hl, wl, 2), dtype=F32)
        vel2[:, :, 0] = 1.0  # history_xy.x = x + 16 >= width-1 for all x (only x=0 -> 16 > 15)
        res2 = F.pre_process(color, p, velocity=vel2, history_color=hist_tex,
                             recurrent=rec_tex, keep_debug=True)
        self.assertFalse(bool(res2.disocclusion[5, 10]))
        # for x >= 1: hx = x + 16 > 15 -> offscreen -> history = tsw*upscaled (not zero, blended)
        self.assertGreater(float(res2.history[5, 10, 0]), 0.0)
        # for x=0: hx = 16 > 15 as well -> offscreen
        self.assertEqual(bool(res2.disocclusion[0, 0]), False)

    def test_pre_no_velocity_identity_and_defaults(self):
        rng, p = _make_case(50, 6, 9)
        hl, wl, h, w = 6, 9, 12, 18
        color = rng.uniform(0, 1, size=(6, 9, 3)).astype(F32)
        hist_tex = rng.uniform(0.0, 0.6, size=(12, 18, 3)).astype(F16)
        res = F.pre_process(color, p, history_color=hist_tex, keep_debug=True)
        self.assertFalse(bool(res.disocclusion.any()))
        # zero velocity -> history_xy == dtid -> Catmull-Rom at texel centres is the identity
        hist_f32 = hist_tex.astype(F32)
        np.testing.assert_allclose(res.history_pre_blend, hist_f32, atol=0.0)
        tsw = res.temporal_sample_weight
        exp_hist = tsw[..., None] * res.upscaled_color + (1.0 - tsw[..., None]) * hist_f32
        np.testing.assert_array_equal(res.history, exp_hist.astype(F32))
        # default history=0 / recurrent=0: zero history sampled via Catmull-Rom,
        # blended with upscaled; recurrent normalised from 0 -> -1
        res0 = F.pre_process(color, p)
        z_hist = np.zeros((h, w, 3), dtype=F16)
        z_rec = np.zeros((h, w, 4), dtype=F16)
        for (yy, xx) in [(0, 0), (5, 7), (11, 17)]:
            s = _s_pre_pixel(color, p, np.zeros((hl, wl), dtype=F32),
                             np.zeros((hl, wl, 2), dtype=F32),
                             z_hist, z_rec, F32(1.0), xx, yy, True, True)
            np.testing.assert_array_equal(res0.features[yy, xx], s["features"])
            np.testing.assert_array_equal(res0.reprojected_color[yy, xx], s["reproj"])
            np.testing.assert_array_equal(res0.history[yy, xx], s["history"])
        for k in range(3, 7):
            self.assertEqual(float(res0.features[0, 0, k]), -1.0)

    def test_pre_high_res_mv(self):
        rng, p = _make_case(51, 6, 9, low_res_mv=False)
        color = rng.uniform(0, 1, size=(6, 9, 3)).astype(F32)
        vel = rng.uniform(-0.05, 0.05, size=(12, 18, 2)).astype(F32)
        hist_tex = rng.uniform(0.0, 0.6, size=(12, 18, 3)).astype(F16)
        rec_tex = rng.uniform(0.0, 1.0, size=(12, 18, 4)).astype(F16)
        res = F.pre_process(color, p, velocity=vel, history_color=hist_tex,
                            recurrent=rec_tex, keep_debug=True)
        # depth ignored -> mv pos == tid
        git = np.broadcast_to(np.arange(18, dtype=np.int32)[None, :], (12, 18))
        gity = np.broadcast_to(np.arange(12, dtype=np.int32)[:, None], (12, 18))
        np.testing.assert_array_equal(res.mv_dilated_pos[..., 0], git)
        np.testing.assert_array_equal(res.mv_dilated_pos[..., 1], gity)
        for y in range(12):
            for x in range(18):
                s = _s_pre_pixel(color, p, None, vel, hist_tex, rec_tex, F32(1.0),
                                 x, y, True, True)
                np.testing.assert_array_equal(res.features[y, x], s["features"])
                np.testing.assert_array_equal(res.history[y, x], s["history"])
        with self.assertRaises(ValueError):
            F.pre_process(color, p, velocity=np.zeros((6, 9, 2), dtype=F32))

    def test_pre_jitter_cancellation(self):
        wl, hl = 8, 6
        p = F.MLSRParams(16, 12, wl, hl, jitter=(0.4, -0.3), previous_jitter=(-0.1, 0.2),
                         jittered_motion_vectors=True)
        self.assertAlmostEqual(float(p.jitter_cancellation[0]), float((F32(-0.1) - F32(0.4)) / F32(wl)))
        self.assertAlmostEqual(float(p.jitter_cancellation[1]), float((F32(0.2) - F32(-0.3)) / F32(hl)))
        # explicit jitter_cancellation overrides
        p2 = F.MLSRParams(16, 12, wl, hl, jitter=(0.4, -0.3), jittered_motion_vectors=True,
                          jitter_cancellation=(0.01, 0.02))
        self.assertEqual(float(p2.jitter_cancellation[0]), float(F32(0.01)))
        # default: zero cancellation
        p3 = F.MLSRParams(16, 12, wl, hl)
        self.assertEqual(p3.jitter_cancellation, (F32(0.0), F32(0.0)))
        rng = np.random.default_rng(52)
        color = rng.uniform(0, 1, size=(hl, wl, 3)).astype(F32)
        vel = rng.uniform(-0.1, 0.1, size=(hl, wl, 2)).astype(F32)
        hist_tex = rng.uniform(0, 0.6, size=(12, 16, 3)).astype(F16)
        rec_tex = rng.uniform(0, 1, size=(12, 16, 4)).astype(F16)
        res = F.pre_process(color, p, velocity=vel, history_color=hist_tex,
                            recurrent=rec_tex, keep_debug=True)
        mv = res.mv_dilated_pos
        vsel = vel[mv[..., 1], mv[..., 0]]
        exp_vel = (vsel * np.array(p.mv_scale, dtype=F32) - np.array(p.jitter_cancellation, dtype=F32))
        np.testing.assert_array_equal(res.velocity, exp_vel.astype(F32))

    def test_pre_exposure_and_params(self):
        # LoadExposureValue: linear / auto / zero
        p = F.MLSRParams(16, 12, 8, 6)
        self.assertEqual(float(F.load_exposure_value(p, None, None)), 1.0)
        self.assertEqual(float(F.load_exposure_value(p, 2.0, None)), 2.0)
        self.assertEqual(float(F.load_exposure_value(p, 0.0, None)), 1.0)
        p2 = F.MLSRParams(16, 12, 8, 6, pre_exposure=2.0)
        self.assertEqual(float(F.load_exposure_value(p2, 4.0, None)), 2.0)
        p3 = F.MLSRParams(16, 12, 8, 6, auto_exposure=True, pre_exposure=2.0)
        self.assertEqual(float(F.load_exposure_value(p3, None, 3.0)), 1.5)
        p4 = F.MLSRParams(16, 12, 8, 6, colorspace="srgb")
        self.assertEqual(float(F.load_exposure_value(p4, 4.0, None)), 1.0)
        # host derivations
        p5 = F.MLSRParams(320, 240, 160, 120, motion_vector_scale=(2.0, -2.0))
        self.assertEqual(p5.scale, (F32(2.0), F32(2.0)))
        self.assertEqual(p5.inv_scale, (F32(0.5), F32(0.5)))
        self.assertEqual(p5.inv_size, (F32(1.0 / 320.0), F32(1.0 / 240.0)))
        self.assertEqual(p5.mv_scale, (F32(2.0) / F32(160), F32(-2.0) / F32(120)))
        self.assertEqual(p5.origin_offset, (F32(-0.25), F32(-0.25)))
        self.assertEqual(p5.mv_size, (F32(160), F32(120)))
        p6 = F.MLSRParams(320, 240, 160, 120, low_res_mv=False)
        self.assertEqual(p6.mv_size, (F32(320), F32(240)))
        # non-2x scales
        p7 = F.MLSRParams(15, 12, 10, 8)
        self.assertEqual(p7.scale, (F32(1.5), F32(1.5)))
        # validation
        with self.assertRaises(ValueError):
            F.MLSRParams(0, 10, 5, 5)
        with self.assertRaises(ValueError):
            F.MLSRParams(10, 10, 5, 5, colorspace="bogus")

    def test_pre_validation_errors(self):
        p = F.MLSRParams(16, 12, 8, 6)
        with self.assertRaises(ValueError):
            F.pre_process(np.zeros((6, 8, 4), dtype=F32), p)
        with self.assertRaises(ValueError):
            F.pre_process(np.zeros((7, 8, 3), dtype=F32), p)
        with self.assertRaises(ValueError):
            F.pre_process(np.zeros((6, 8, 3), dtype=F32), p,
                          history_color=np.zeros((12, 16, 4), dtype=F16))
        with self.assertRaises(ValueError):
            F.pre_process(np.zeros((6, 8, 3), dtype=F32), p,
                          velocity=np.zeros((6, 8), dtype=F32))


# ===========================================================================
# 4. Model filter / post
# ===========================================================================
class TestModelFilterPost(unittest.TestCase):
    def _filter_case(self, wl, hl, w, h, jitter, exposure, seed, colorspace="linear"):
        rng = np.random.default_rng(seed)
        p = F.MLSRParams(w, h, wl, hl, jitter=jitter, colorspace=colorspace)
        color = rng.uniform(0, 1, size=(hl, wl, 3)).astype(F32)
        filt = rng.uniform(-2.0, 2.0, size=(h, w, 4)).astype(F32)
        reproj = rng.uniform(0, 1, size=(h, w, 3)).astype(F32)
        got, got_bf = F.apply_model_filter(color, reproj, filt, p, F32(exposure))
        for y in range(h):
            for x in range(w):
                exp, ebf = _s_model_filter(color, reproj, filt[y, x], p, F32(exposure), x, y)
                np.testing.assert_allclose(got[y, x], exp, rtol=0, atol=1e-6,
                                           err_msg="(%d,%d) %dx%d" % (x, y, w, h))
                self.assertAlmostEqual(float(got_bf[y, x]), float(ebf), places=6)
        return got, got_bf

    def test_apply_model_filter_matches_scalar(self):
        self._filter_case(9, 6, 18, 12, (0.3, -0.2), 1.0, 60)
        self._filter_case(10, 8, 15, 12, (0.0, 0.0), 0.6, 61)
        self._filter_case(7, 5, 21, 15, (0.4, 0.1), 2.0, 62, colorspace="nonlinear")

    def test_apply_model_filter_extremes(self):
        rng = np.random.default_rng(63)
        wl, hl, w, h = 8, 6, 16, 12
        p = F.MLSRParams(w, h, wl, hl)
        color = rng.uniform(0.1, 0.9, size=(hl, wl, 3)).astype(F32)
        reproj = rng.uniform(0, 1, size=(h, w, 3)).astype(F32)
        # blending_factor = sigmoid(f3) -> 1: result == reproj
        filt = np.zeros((h, w, 4), dtype=F32)
        filt[..., 3] = 40.0
        got, bf = F.apply_model_filter(color, reproj, filt, p, F32(1.0))
        self.assertTrue(np.all(bf > 0.999))
        np.testing.assert_allclose(got, reproj, atol=1e-5)
        # blending_factor -> 0: pure filtered current frame
        filt[..., 3] = -40.0
        got0, bf0 = F.apply_model_filter(color, reproj, filt, p, F32(1.0))
        self.assertTrue(np.all(bf0 < 1e-5))
        self.assertTrue(np.isfinite(got0).all())
        # f0 large -> correlation_factor -> 1; f1/f2 large -> scale factors -> 2
        filt[..., 0] = 30.0
        filt[..., 1] = 30.0
        filt[..., 2] = -30.0
        filt[..., 3] = 0.0
        got2, _ = F.apply_model_filter(color, reproj, filt, p, F32(1.0))
        self.assertTrue(np.isfinite(got2).all())
        # correlation_factor formula check
        f0 = np.float32(1.3)
        cf = (np.exp(f0) - np.exp(-f0)) / (np.exp(f0) + np.exp(-f0))
        self.assertAlmostEqual(math.tanh(1.3), float(cf), places=6)

    def test_post_matches_scalar(self):
        for (wl, hl, w, h, jitter, exposure, rec_dtype, rcas, cs) in [
                (9, 6, 18, 12, (0.3, -0.2), 1.0, "fp16", False, "linear"),
                (10, 8, 15, 12, (0.0, 0.0), 0.7, "u8", False, "linear"),
                (8, 6, 16, 12, (0.1, 0.1), 1.4, "fp16", True, "linear"),
                (8, 6, 16, 12, (0.0, 0.0), 1.0, "fp16", False, "nonlinear"),
        ]:
            seed = 70 + wl + (100 if rcas else 0) + (10 if rec_dtype == "u8" else 0)
            rng = np.random.default_rng(seed)
            p = F.MLSRParams(w, h, wl, hl, jitter=jitter, rcas_enabled=rcas, colorspace=cs)
            color = rng.uniform(0, 1, size=(hl, wl, 3)).astype(F32)
            mo = rng.uniform(-3.0, 3.0, size=(h, w, 8)).astype(F16)
            reproj = rng.uniform(0, 0.7, size=(h, w, 3)).astype(F16)
            res = F.post_process(mo, color, reproj, p, input_exposure=exposure,
                                 recurrent_dtype=rec_dtype, keep_debug=True)
            self.assertEqual(res.final_color.dtype, F32)
            self.assertEqual(res.history_color.dtype, F16)
            self.assertEqual(res.recurrent.dtype, F16 if rec_dtype == "fp16" else F32)
            for y in range(h):
                for x in range(w):
                    ef, eh, er, emc, ebf = _s_post_pixel(
                        mo, color, reproj, p, F32(exposure), x, y, rec_dtype)
                    np.testing.assert_allclose(res.final_color[y, x], ef, rtol=0, atol=1e-5,
                                               err_msg="final (%d,%d) %s %s" % (x, y, rec_dtype, cs))
                    np.testing.assert_array_equal(res.history_color[y, x], eh)
                    np.testing.assert_array_equal(res.recurrent[y, x], er)
                    self.assertAlmostEqual(float(res.blending_factor[y, x]), float(ebf), places=6)
                    np.testing.assert_allclose(res.model_color[y, x], emc, rtol=0, atol=1e-6)

    def test_post_rcas_and_clamp(self):
        wl, hl = 6, 4
        p = F.MLSRParams(12, 8, wl, hl, rcas_enabled=True)
        color = np.full((hl, wl, 3), 0.5, dtype=F32)
        mo = np.zeros((8, 12, 8), dtype=F16)
        reproj = np.full((8, 12, 3), 0.3, dtype=F16)
        res = F.post_process(mo, color, reproj, p)
        # rcas enabled: final_color = clamp(model_color, 0, 64000); model_color = 0.5*upscaled + 0.5*reproj
        np.testing.assert_array_equal(res.final_color, np.clip(res.model_color, 0, 64000).astype(F32))
        self.assertFalse(np.array_equal(res.final_color, F.remove_mulaw(res.model_color, "linear")))
        # non-rcas: final_color == RemoveMuLaw(model_color)/exposure
        p2 = F.MLSRParams(12, 8, wl, hl, rcas_enabled=False)
        res2 = F.post_process(mo, color, reproj, p2, input_exposure=2.0)
        exp = F.remove_mulaw(res2.model_color, "linear") / F32(2.0)
        np.testing.assert_array_equal(res2.final_color, np.clip(exp, 0, 64000).astype(F32))
        # u8 recurrent quantization: multiples of 1/255
        res3 = F.post_process(mo, color, reproj, p2, recurrent_dtype="u8")
        q = res3.recurrent * 255.0
        np.testing.assert_allclose(q, np.round(q), atol=1e-4)

    def test_post_validation(self):
        p = F.MLSRParams(12, 8, 6, 4)
        color = np.zeros((4, 6, 3), dtype=F32)
        reproj = np.zeros((8, 12, 3), dtype=F32)
        with self.assertRaises(ValueError):
            F.post_process(np.zeros((8, 12, 7), dtype=F16), color, reproj, p)
        with self.assertRaises(ValueError):
            F.post_process(np.zeros((8, 12, 8), dtype=F16), color, np.zeros((8, 12, 2), dtype=F32), p)
        with self.assertRaises(ValueError):
            F.post_process(np.zeros((8, 12, 8), dtype=F16), color, reproj, p, recurrent_dtype="x")


# ===========================================================================
# 5. End-to-end pipeline (pre -> fsr4_ref model -> post)
# ===========================================================================
class TestPipelineEndToEnd(unittest.TestCase):
    def test_pipeline_64x40_reset_and_model_match(self):
        import fsr4_ref
        wl, hl, w, h = 32, 20, 64, 40
        color = F.make_pattern_lr(wl, hl)
        pipe = F.FSR4PrePost(wl, hl, w, h, reset_on_first_frame=True)
        out = pipe.step(color)
        self.assertTrue(out["reset"])
        self.assertEqual(out["features"].shape, (h, w, 7))
        self.assertEqual(out["features"].dtype, F16)
        self.assertEqual(out["model_output"].shape, (h, w, 8))
        self.assertEqual(out["model_output"].dtype, F16)
        self.assertEqual(out["final_color"].shape, (h, w, 3))
        self.assertEqual(out["final_color"].dtype, F32)
        self.assertTrue(np.isfinite(out["final_color"]).all())
        self.assertGreaterEqual(float(out["final_color"].min()), 0.0)
        self.assertLessEqual(float(out["final_color"].max()), 1.05)
        # model_output == fsr4_ref.run_model(features)[13]
        with open(os.path.join(HERE, "model.json")) as f:
            model = json.load(f)
        res, _, _ = fsr4_ref.run_model(model, HERE, out["features"], verbose=False)
        np.testing.assert_array_equal(out["model_output"], res[13])
        # frame 0 reset == direct pre_process/post_process
        params = pipe.make_params(reset=True)
        pre = F.pre_process(color, params)
        np.testing.assert_array_equal(pre.features, out["features"])
        post = F.post_process(out["model_output"], color, pre.reprojected_color, params)
        np.testing.assert_array_equal(post.final_color, out["final_color"])
        self.assertEqual(pipe.frame_index, 1)
        self.assertEqual(pipe.history_color.dtype, F16)
        self.assertEqual(pipe.recurrent.dtype, F16)

    def test_pipeline_64x40_temporal_frames(self):
        wl, hl, w, h = 32, 20, 64, 40
        pipe = F.FSR4PrePost(wl, hl, w, h, reset_on_first_frame=True)
        c0 = F.make_pattern_lr(wl, hl, 0.0, 0.0)
        out0 = pipe.step(c0)
        # frame 1: content shifts by (+2, +1) LR px; synthesise LR velocity = -(shift)
        c1 = F.make_pattern_lr(wl, hl, 2.0, 1.0)
        vel = np.broadcast_to(np.array([-2.0, -1.0], dtype=F32)[None, None, :], (hl, wl, 2)).copy()
        out1 = pipe.step(c1, velocity=vel)
        self.assertFalse(out1["reset"])
        self.assertTrue(np.isfinite(out1["final_color"]).all())
        self.assertGreaterEqual(float(out1["final_color"].min()), 0.0)
        self.assertLessEqual(float(out1["final_color"].max()), 1.05)
        # history is actually used: reprojected color != 0 (on-screen)
        self.assertGreater(float(np.abs(out1["pre"].reprojected_color).mean()), 1e-3)
        # frame 2: identical content, zero velocity -> history should dominate -> smooth
        out2 = pipe.step(c1, velocity=np.zeros((hl, wl, 2), dtype=F32))
        self.assertFalse(out2["reset"])
        self.assertTrue(np.isfinite(out2["final_color"]).all())
        # temporal result differs from pure single-frame reset result
        pipe_reset = F.FSR4PrePost(wl, hl, w, h, reset_on_first_frame=True)
        out_reset = pipe_reset.step(c1)
        self.assertGreater(float(np.abs(out2["final_color"] - out_reset["final_color"]).max()), 1e-4)
        # u8 recurrent variant
        pipe_u8 = F.FSR4PrePost(wl, hl, w, h, recurrent_dtype="u8")
        outu = pipe_u8.step(c0)
        self.assertEqual(outu["post"].recurrent.dtype, F32)
        q = outu["post"].recurrent * 255.0
        np.testing.assert_allclose(q, np.round(q), atol=1e-4)

    def test_pipeline_320x240_smoke(self):
        wl, hl, w, h = 160, 120, 320, 240
        color = F.make_pattern_lr(wl, hl)
        pipe = F.FSR4PrePost(wl, hl, w, h, reset_on_first_frame=True)
        out = pipe.step(color)
        self.assertEqual(out["features"].shape, (h, w, 7))
        self.assertEqual(out["final_color"].shape, (h, w, 3))
        self.assertTrue(np.isfinite(out["final_color"]).all())
        self.assertGreaterEqual(float(out["final_color"].min()), 0.0)
        self.assertLessEqual(float(out["final_color"].max()), 1.05)
        # final output should be more similar to the underlying pattern than black/constant
        self.assertGreater(float(out["final_color"].std()), 0.05)

    def test_fp16_storage_and_math_flags(self):
        wl, hl, w, h = 8, 6, 16, 12
        rng = np.random.default_rng(80)
        color = rng.uniform(0, 1, size=(hl, wl, 3)).astype(F32)
        hist_tex = rng.uniform(0, 0.6, size=(h, w, 3)).astype(F16)
        rec_tex = rng.uniform(0, 1, size=(h, w, 4)).astype(F16)
        vel = rng.uniform(-0.1, 0.1, size=(hl, wl, 2)).astype(F32)
        p = F.MLSRParams(w, h, wl, hl)
        r_tt = F.pre_process(color, p, velocity=vel, history_color=hist_tex,
                             recurrent=rec_tex, fp16_storage=True, fp16_math=True)
        r_tf = F.pre_process(color, p, velocity=vel, history_color=hist_tex,
                             recurrent=rec_tex, fp16_storage=True, fp16_math=False)
        r_ff = F.pre_process(color, p, velocity=vel, history_color=hist_tex,
                             recurrent=rec_tex, fp16_storage=False, fp16_math=False)
        self.assertEqual(r_tt.features.dtype, F16)
        self.assertEqual(r_tf.features.dtype, F16)
        self.assertEqual(r_ff.features.dtype, F32)
        # math mode only changes the normalized channels (0,1,3..6), never color_distance
        diff = np.abs(r_tt.features.astype(F32) - r_tf.features.astype(F32))
        self.assertLess(float(diff[..., 2].max()), 1e-7)
        self.assertLessEqual(float(diff.max()), 2.0 * float(np.finfo(F16).eps) * 2)
        # storage=False loses fp16 quantization of inputs/outputs -> f32 reference differs slightly
        d2 = np.abs(r_tt.features.astype(F32) - r_ff.features.astype(F32))
        self.assertLess(float(d2.max()), 0.05)
        self.assertLess(float(np.median(d2)), 2e-3)
        # reproj dtype
        self.assertEqual(r_tt.reprojected_color.dtype, F16)
        self.assertEqual(r_ff.reprojected_color.dtype, F32)


# ===========================================================================
# 6. CLI
# ===========================================================================
class TestCLI(unittest.TestCase):
    def test_cli_pre_post_demo(self):
        import fx_prepost_ref as M
        with tempfile.TemporaryDirectory() as tmp:
            wl, hl, w, h = 16, 12, 32, 24
            color = F.make_pattern_lr(wl, hl)
            lr_png = os.path.join(tmp, "lr.png")
            F._save_png_rgb(lr_png, color)
            pre_npz = os.path.join(tmp, "pre.npz")
            rc = M.main(["pre", "--width-lr", str(wl), "--height-lr", str(hl),
                         "--width", str(w), "--height", str(h),
                         "--color-lr", lr_png, "--reset", "--out", pre_npz])
            self.assertEqual(rc, 0)
            z = np.load(pre_npz)
            self.assertEqual(z["features"].shape, (h, w, 7))
            self.assertEqual(z["reprojected_color"].shape, (h, w, 3))
            # run the model and save 8ch output
            import fsr4_ref
            with open(os.path.join(HERE, "model.json")) as f:
                model = json.load(f)
            res, _, _ = fsr4_ref.run_model(model, HERE, z["features"], verbose=False)
            mo_npz = os.path.join(tmp, "model_out.npz")
            np.savez(mo_npz, output=res[13])
            out_png = os.path.join(tmp, "final.png")
            rc = M.main(["post", "--width-lr", str(wl), "--height-lr", str(hl),
                         "--width", str(w), "--height", str(h),
                         "--color-lr", lr_png, "--model-output", mo_npz,
                         "--reprojected", pre_npz, "--out", out_png])
            self.assertEqual(rc, 0)
            self.assertTrue(os.path.exists(out_png))
            from PIL import Image
            img = Image.open(out_png)
            self.assertEqual(img.size, (w, h))
            img.verify()
            # demo subcommand (full pipeline, writes artifacts into tmp)
            rc = M.main(["demo", "--width-lr", str(wl), "--height-lr", str(hl),
                         "--out-dir", tmp, "--tag", "demo_small"])
            self.assertEqual(rc, 0)
            for suffix in ("_input_lr.png", "_final.png", "_features.png",
                           "_history_rgb.png", "_recurrent.png", "_raw.npz", "_summary.json"):
                self.assertTrue(os.path.exists(os.path.join(tmp, "demo_small" + suffix)), suffix)


if __name__ == "__main__":
    unittest.main(verbosity=2)
