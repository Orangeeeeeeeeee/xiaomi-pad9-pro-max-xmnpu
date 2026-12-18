#!/usr/bin/env python3
"""fx_prepost_ref.py -- faithful NumPy reference for the FSR4 4.0.2 pre/post GPU passes.

Ports the HLSL of the AMD FidelityFX SDK 2.0.0 `fsr4_model_v07_i8_balanced` variant
for the passes that surround the INT8 ML model:

  * pre  : ``internal/shaders/fsr4_model_v07_i8_balanced/pre.hlsl`` +
           ``include/gpu/fsr4/pre_common.hlsli`` (the fused pre-processing +
           encoder1 Downscale conv2x2, whose scalar front part is what we port)
  * shared: ``include/gpu/fsr4/mlsr_optimized_includes.hlsli``,
            ``include/gpu/fsr4/ffx_fsr4_upscale_resources.h``,
            ``include/gpu/fsr4/ffx_fsr4_gpu_colorspace_common.h``
  * post : ``internal/shaders/fsr4_model_v07_i8_balanced/post.hlsl`` +
           ``include/gpu/fsr4/post_common.hlsli`` (apply_model_filter + the
           CT2D epilogue that writes recurrent/history/output; only the scalar
           post-processing is ported here -- the CT2D convolution itself is the
           model's p13 and stays in ``fsr4_ref.py``)

Per-frame dataflow implemented here
-----------------------------------
pre_process(color_lr, params, depth, velocity, history_color, recurrent,
            input_exposure, auto_exposure_value)
    1. ``optimized_input_upscale_user``: gaussian-weighted 2x2 upsample of
       ApplyMuLaw(color * exposure) in model colour space; also returns the
       centre weight used for the temporal blend.
    2. ``dilate_mv`` + ``LoadInputVelocity`` + ``local_disocclusion_user``.
    3. Temporal reprojection (Catmull-Rom 9-tap history, bilinear recurrent)
       with the ``temporal_sample_weight = 0.1 * center_weight`` history blend.
    4. 7-channel feature vector (NETWORK_DATA_TYPE = float16):
         ch0 = 2*Y(upscaled)-1        (MODEL_COLOR_NORMALIZE(NETWORK_DATA_TYPE(Y_cur)))
         ch1 = 2*Y(history)-1
         ch2 = sqrt((Cb_cur-Cb_hist)^2 + (Cr_cur-Cr_hist)^2 + 1e-6)
         ch3..6 = 2*recurrent[0..3]-1 (MODEL_RFM_NORMALIZE)
       plus ``rw_reprojected_color = fp16(history)``.
    Output: ``PreResult(features=(H,W,7) fp16, reprojected_color=(H,W,3) fp16, ...)``.

model_fn(features) -> (H,W,8) fp16   (e.g. fsr4_ref.run_model(...)[0][13])

post_process(model_output, color_lr, reprojected_color, params, ...)
    * ``apply_model_filter``: gaussian 3x3 correlation filter (params ch0..3 are
      tanh / sigmoid-scaled kernel parameters) applied to the current LR colour
      in mu-law space, blended with the reprojected history colour by the
      sigmoid of ch3.
    * recurrent = sigmoid(ch4..7) written to rw_recurrent_0 (fp16 or unorm8).
    * rw_history_color = fp16(model_color) (mu-law / model space, NOT final RGB).
    * final = RemoveMuLaw(model_color) / exposure, clamped to [0, 64000]
      (when rcas_enabled the mu-law removal is deferred to RCAS, not ported).
    Output: ``PostResult(final_color=(H,W,3) f32, history_color, recurrent, ...)``.

Input defaults for data that is often unavailable offline
---------------------------------------------------------
* ``velocity=None``   -> all-zero motion vectors.  The shader then reprojects
  history onto the same output pixel (history_xy == dtid), i.e. no motion
  compensation: static scenes are fine, moving content ghosts.
* ``depth=None``      -> constant zero depth (for the default ``depth_inverted
  =False`` convention).  ``dilate_mv`` finds no strictly closer neighbour, so
  the selected position is the centre position; identical effect to "no depth"
  for MV dilation in most frames.  (With ``depth_inverted=True`` pass ones.)
  Depth is completely unused when ``low_res_mv=False`` (high-res MV path).
* ``history_color=None`` / ``recurrent=None`` -> zero textures.  Only legal for
  temporal frames if you accept "black history"; the first frame of a sequence
  should be ``reset=True``.
* ``input_exposure=None`` -> 1.0 (the host's default exposure resource is
  {1,1}); with linear colours ``LoadExposureValue() = (exp==0 ? 1 : exp)/preExposure``.
* ``auto_exposure_value=None`` -> 1.0 (only used when ``auto_exposure=True``).

Precision notes
---------------
The shaders are built with ``-enable-16bit-types -HV 2021 -O3``: ``half`` is
real IEEE fp16.  Resources: r_history_color / r_reprojected_color /
rw_history_color / r_recurrent_0 / rw_recurrent_0 are fp16 (R16G16B16A16_FLOAT
or R8G8B8A8_UNORM), the model output is fp16.  Two flags control the emulation:

* ``fp16_storage`` (default True): round values when written to fp16 resources
  and when a bilinear texture fetch returns fp16 (D3D converts the filter result
  to the texture format), and round features to fp16.
* ``fp16_math`` (default True): emulate the half-precision arithmetic the HLSL
  compiler emits inside ``MODEL_COLOR_NORMALIZE`` / ``MODEL_RFM_NORMALIZE``
  (``2*half - 1`` in half).  The sigmoid and the filter are computed in f32 and
  only rounded at the resource write; see notes/fsr402-prepost.md for the
  assumptions and measured impact.

Set both to False for an "ideal float32" reference.

Usage (CLI)
-----------
  python tools/fsr4/fx_prepost_ref.py demo --width-lr 160 --height-lr 120 \
      --out-dir artifacts/npu/prepost --tag 320x240_reset
  python tools/fsr4/fx_prepost_ref.py demo --width-lr 160 --height-lr 120 \
      --frames 2 --shift 2 1 --out-dir artifacts/npu/prepost --tag 320x240_temporal
  python tools/fsr4/fx_prepost_ref.py pre  --color-lr lr.png --num 1 ... --out pre.npz
  python tools/fsr4/fx_prepost_ref.py post --model-output out.npz --color-lr lr.png \
      --num 1 --reprojected reproj.npy --out final.png
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))

F32 = np.float32
F16 = np.float16

# FFX_MLSR_COLORSPACE_* (ffx_fsr4_gpu_colorspace_common.h)
COLORSPACE_LINEAR = 0
COLORSPACE_NON_LINEAR = 1
COLORSPACE_SRGB = 2
COLORSPACE_PQ = 3

_COLORSPACE_BY_NAME = {
    "linear": COLORSPACE_LINEAR,
    "nonlinear": COLORSPACE_NON_LINEAR,
    "non-linear": COLORSPACE_NON_LINEAR,
    "srgb": COLORSPACE_SRGB,
    "pq": COLORSPACE_PQ,
}

# HLSL scalar constants (kept as float32, as in the shader)
_EXP_INPUT_FACTOR = F32(-0.5) / (F32(0.47) * F32(0.47))   # -0.5f / (0.47f * 0.47f)
_HISTORY_RECT_ALPHA = F32(0.1)                            # history_rect_alpha
_MULAW_A = F32(0.1174)                                    # 0.1174f
_MULAW_B = F32(150.0)                                     # 150.f
_INVMULAW_A = F32(8.51788)                                # 8.51788f
_OUTPUT_MAX = F32(64000.0)                                # clamp(final_color, 0, 64000)

# kDepthOffsets in dilate_mv (mlsr_optimized_includes.hlsli)
_DEPTH_OFFSETS = (
    (-1, -1), (-1, 0), (-1, 1),
    (0, -1), (0, 1),
    (1, -1), (1, 0), (1, 1),
)


def resolve_colorspace(value) -> int:
    if isinstance(value, str):
        key = value.strip().lower()
        if key not in _COLORSPACE_BY_NAME:
            raise ValueError("unknown colorspace %r (use linear/nonlinear/srgb/pq)" % (value,))
        return _COLORSPACE_BY_NAME[key]
    cs = int(value)
    if cs not in (COLORSPACE_LINEAR, COLORSPACE_NON_LINEAR, COLORSPACE_SRGB, COLORSPACE_PQ):
        raise ValueError("unknown colorspace id %r" % (value,))
    return cs


# ---------------------------------------------------------------------------
# HLSL arithmetic helpers
# ---------------------------------------------------------------------------
def _hmax(a, b):
    """HLSL max(): if one operand is NaN the other is returned (fmax)."""
    return np.fmax(a, b)


def _hmin(a, b):
    return np.fmin(a, b)


def _hclamp(x, lo, hi):
    """HLSL clamp() = min(max(x, lo), hi) with NaN-as-other-operand semantics."""
    return np.fmin(np.fmax(x, lo), hi)


def _hround(x):
    """HLSL round(): round to nearest integer, ties away from zero (C roundf).

    Unlike np.rint (ties to even).  Implemented as floor(x+0.5)/ceil(x-0.5).
    """
    x = np.asarray(x, dtype=F32)
    return np.where(x >= F32(0.0), np.floor(x + F32(0.5)), np.ceil(x - F32(0.5)))


# ---------------------------------------------------------------------------
# Colourspace / mu-law (ffx_fsr4_gpu_colorspace_common.h)
# ---------------------------------------------------------------------------
def apply_srgb(x):
    """ApplySRGB (used by RemoveMuLaw for FFX_MLSR_COLORSPACE_SRGB)."""
    x = np.asarray(x, dtype=F32)
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        curve = F32(1.055) * np.power(np.maximum(x, F32(0.0)), F32(1.0) / F32(2.4)) - F32(0.055)
    return np.where(x < F32(0.0031308), F32(12.92) * x, curve).astype(F32)


def remove_srgb(x):
    """RemoveSRGB (used by ApplyMuLaw for FFX_MLSR_COLORSPACE_SRGB)."""
    x = np.asarray(x, dtype=F32)
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        curve = np.power(np.maximum((x + F32(0.055)) / F32(1.055), F32(0.0)), F32(2.4))
    return np.where(x < F32(0.04045), x / F32(12.92), curve).astype(F32)


def _pq_constants():
    paper_white = F32(300.0)
    nit_max = F32(10000.0)
    m1 = F32(2610.0 / 4096.0 / 4.0)
    m2 = F32(2523.0 / 4096.0 * 128.0)
    c1 = F32(3424.0 / 4096.0)
    c2 = F32(2413.0 / 4096.0 * 32.0)
    c3 = F32(2392.0 / 4096.0 * 32.0)
    scale = paper_white / nit_max
    return paper_white, nit_max, m1, m2, c1, c2, c3, scale


def apply_pq(f_rgb):
    """ApplyPQ: linear scene RGB -> PQ encoded (used by RemoveMuLaw for PQ mode)."""
    x = np.asarray(f_rgb, dtype=F32)
    paper_white, nit_max, m1, m2, c1, c2, c3, scale = _pq_constants()
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        lp = np.power(np.maximum(x * scale, F32(1e-10)), m1)
        tonemapped = np.power((c1 + c2 * lp) / (F32(1.0) + c3 * lp), m2)
    return _hmax(tonemapped, F32(0.0)).astype(F32)


def remove_pq(f_rgb):
    """RemovePQ: PQ encoded -> linear scene RGB (used by ApplyMuLaw for PQ mode)."""
    x = np.asarray(f_rgb, dtype=F32)
    paper_white, nit_max, m1, m2, c1, c2, c3, scale = _pq_constants()
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        np_ = np.power(x, F32(1.0) / m2)
        lin = np.power(np.maximum(np_ - c1, F32(0.0)) / (c2 - c3 * np_), F32(1.0) / m1)
    lin = lin * (nit_max / paper_white)
    return _hmax(lin, F32(0.0)).astype(F32)


def apply_mulaw(rgb, colorspace=COLORSPACE_LINEAR):
    """ApplyMuLaw(float3) from mlsr_optimized_includes.hlsli."""
    x = np.asarray(rgb, dtype=F32)
    cs = resolve_colorspace(colorspace)
    if cs == COLORSPACE_NON_LINEAR:
        return x.copy()
    if cs == COLORSPACE_SRGB:
        x = remove_srgb(x)
    elif cs == COLORSPACE_PQ:
        x = remove_pq(x)
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        tonemapped = _MULAW_A * np.log(F32(1.0) + _MULAW_B * x)
    # HLSL max(NaN, 0) returns 0 (DXIL max.f32: NaN operand is replaced by the other).
    return _hmax(tonemapped, F32(0.0)).astype(F32)


def remove_mulaw(rgb, colorspace=COLORSPACE_LINEAR):
    """RemoveMuLaw(float3) from mlsr_optimized_includes.hlsli."""
    x = np.asarray(rgb, dtype=F32)
    cs = resolve_colorspace(colorspace)
    if cs == COLORSPACE_NON_LINEAR:
        return x.copy()
    with np.errstate(over="ignore", invalid="ignore"):
        out = (np.exp(_INVMULAW_A * x) - F32(1.0)) / F32(150.0)
    out = _hmax(out, F32(0.0))
    if cs == COLORSPACE_SRGB:
        out = apply_srgb(out)
    elif cs == COLORSPACE_PQ:
        out = apply_pq(out)
    return out.astype(F32)


def rgb_to_ycbcr(rgb):
    """RGBtoYCbCr(float3) from mlsr_optimized_includes.hlsli."""
    x = np.asarray(rgb, dtype=F32)
    r, g, b = x[..., 0], x[..., 1], x[..., 2]
    y = r * F32(0.2126) + g * F32(0.7152) + b * F32(0.0722)
    cb = (b - y) / F32(1.8556)
    cr = (r - y) / F32(1.5748)
    return np.stack([y, cb, cr], axis=-1).astype(F32)


def _norm_half(x, fp16_math: bool):
    """MODEL_COLOR_NORMALIZE(NETWORK_DATA_TYPE(x)) / MODEL_RFM_NORMALIZE.

    NETWORK_DATA_TYPE is float16_t.  With fp16_math the ``2*x - 1`` is evaluated
    in half (as the HLSL compiler emits for half operands with literal 2 / 1),
    otherwise the rounded fp16 value is promoted, computed in f32 and rounded
    once on store.  Result is always float16.
    """
    if fp16_math:
        h = np.asarray(x, dtype=F32).astype(F16)
        return (F16(2) * h - F16(1)).astype(F16)
    h = np.asarray(x, dtype=F32).astype(F16).astype(F32)
    return (F32(2) * h - F32(1)).astype(F16)


# Legacy utilities kept 1:1 for completeness (unused by the active shader path:
# ``Reproject`` is commented out in pre_common.hlsli and ``FilterWeightCubic`` is
# therefore dead code).
def filter_weight_cubic(x, b, c):
    """FilterWeightCubic(float x, float B, float C)."""
    x = np.asarray(x, dtype=F32)
    x2 = x * x
    x3 = x * x * x
    b = F32(b)
    c = F32(c)
    y_inner = ((F32(12.0) - F32(9.0) * b - F32(6.0) * c) * x3
               + (F32(-18.0) + F32(12.0) * b + F32(6.0) * c) * x2
               + (F32(6.0) - F32(2.0) * b))
    y_outer = ((F32(-1.0) * b - F32(6.0) * c) * x3
               + (F32(6.0) * b + F32(30.0) * c) * x2
               + (F32(-12.0) * b - F32(48.0) * c) * x
               + (F32(8.0) * b + F32(24.0) * c))
    y = np.where(x < F32(1.0), y_inner, np.where(x <= F32(2.0), y_outer, F32(0.0)))
    return (y / F32(6.0)).astype(F32)


def filter_weight_gaussian(dist, upscale_factor):
    """FilterWeightGaussian(float dist, float upscale_factor)."""
    dist = np.asarray(dist, dtype=F32)
    x = F32(upscale_factor) * dist
    return np.exp(x * x * _EXP_INPUT_FACTOR).astype(F32)


# ---------------------------------------------------------------------------
# Texture sampling primitives
# ---------------------------------------------------------------------------
def bilinear_clamp(tex, u, v, *, round_fp16=False):
    """Texture2D<T>.SampleLevel(g_history_sampler, float2(u,v), 0).

    ``tex`` is (H, W) or (H, W, C); the sampler is linear min/mag/mip + clamp
    addressing (FFX_FILTER_TYPE_MINMAGMIP_LINEAR).  D3D clamps the normalized
    coordinate to the texture extents, i.e. bilinear interpolation between edge
    texel centres clamped to [0, size-1].  The filtered result is converted to
    the texture format; with ``round_fp16`` the returned value is rounded to
    fp16 (textures are R16G16B16A16_FLOAT in this pipeline).  Returns float32.
    """
    tex = np.asarray(tex)
    h, w = tex.shape[:2]
    u = np.asarray(u, dtype=F32)
    v = np.asarray(v, dtype=F32)
    x = _hclamp(u * F32(w) - F32(0.5), F32(0.0), F32(w - 1))
    y = _hclamp(v * F32(h) - F32(0.5), F32(0.0), F32(h - 1))
    x0 = np.floor(x).astype(np.int32)
    y0 = np.floor(y).astype(np.int32)
    fx = (x - x0.astype(F32)).astype(F32)
    fy = (y - y0.astype(F32)).astype(F32)
    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)
    x0 = np.clip(x0, 0, w - 1)
    y0 = np.clip(y0, 0, h - 1)
    t00 = tex[y0, x0].astype(F32)
    t10 = tex[y0, x1].astype(F32)
    t01 = tex[y1, x0].astype(F32)
    t11 = tex[y1, x1].astype(F32)
    if tex.ndim == 3:
        fx = fx[..., None]
        fy = fy[..., None]
    val = ((F32(1.0) - fx) * (F32(1.0) - fy) * t00
           + fx * (F32(1.0) - fy) * t10
           + (F32(1.0) - fx) * fy * t01
           + fx * fy * t11)
    if round_fp16:
        val = val.astype(F16).astype(F32)
    return val.astype(F32)


def gather_zero(tex, ix, iy):
    """Texture2D<T>[int2(ix, iy)] / Load(): out-of-bounds reads return 0.

    D3D ``Texture2D::operator[]`` with integer coordinates performs an unchecked
    load; coordinates outside the resource return 0.  ``tex`` is (H, W) or
    (H, W, C).  Returns float32 array of shape broadcast(ix, iy) + (C,).
    """
    tex = np.asarray(tex)
    h, w = tex.shape[:2]
    ix = np.asarray(ix)
    iy = np.asarray(iy)
    bshape = np.broadcast_shapes(ix.shape, iy.shape)
    ix_b = np.broadcast_to(ix, bshape)
    iy_b = np.broadcast_to(iy, bshape)
    valid = (ix_b >= 0) & (ix_b < w) & (iy_b >= 0) & (iy_b < h)
    out = np.zeros(bshape + tex.shape[2:], dtype=F32)
    if np.any(valid):
        out[valid] = tex[iy_b[valid], ix_b[valid]].astype(F32)
    return out


def gather_clamped(tex, ix, iy):
    """LoadInputColor(): clamp int2 to [0, size-1] then read."""
    tex = np.asarray(tex)
    h, w = tex.shape[:2]
    ix = np.asarray(ix)
    iy = np.asarray(iy)
    bshape = np.broadcast_shapes(ix.shape, iy.shape)
    xi = np.clip(np.broadcast_to(ix, bshape), 0, w - 1)
    yi = np.clip(np.broadcast_to(iy, bshape), 0, h - 1)
    return tex[yi, xi].astype(F32)


def sample_texture_catmull_rom(tex, u, v, tex_size, *, round_samples=True):
    """SampleTextureCatmullRom(float2 reprojectedPos, float2 texSize, out float3).

    ``u, v`` are the normalized reprojection coordinates (``history_uv``),
    ``tex_size`` is the cbuffer ``tex_size`` = (maxUpscaleSize.width,
    maxUpscaleSize.height) used for the UV math; the actual texture dimensions
    are taken from ``tex.shape`` (they are equal in the stock provider).
    Each of the 9 bilinear taps returns the fp16-rounded value when
    ``round_samples`` is set (texture is fp16).  Returns float32 (..., C).
    """
    tex = np.asarray(tex)
    tx, ty = F32(tex_size[0]), F32(tex_size[1])
    u = np.asarray(u, dtype=F32)
    v = np.asarray(v, dtype=F32)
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
    if tex.ndim == 3:
        w0x, w1x, w2x, w3x = (w[..., None] for w in (w0x, w1x, w2x, w3x))
        w12x, w0y, w1y, w2y, w3y, w12y = (w[..., None] for w in (w12x, w0y, w1y, w2y, w3y, w12y))

    def fetch(uu, vv):
        return bilinear_clamp(tex, uu, vv, round_fp16=round_samples)

    result = fetch(px0, py0) * w0x * w0y
    result += fetch(px12, py0) * w12x * w0y
    result += fetch(px3, py0) * w3x * w0y
    result += fetch(px0, py12) * w0x * w12y
    result += fetch(px12, py12) * w12x * w12y
    result += fetch(px3, py12) * w3x * w12y
    result += fetch(px0, py3) * w0x * w3y
    result += fetch(px12, py3) * w12x * w3y
    result += fetch(px3, py3) * w3x * w3y
    return result.astype(F32)


def reproject_bicubic(history_tex, reprojected_pos, size, *, round_samples=True):
    """Reproject(): the (commented out) 16-tap cubic history sample.

    Not used by pre.hlsl (``SampleTextureCatmullRom`` is used instead); kept for
    completeness.  ``reprojected_pos`` is in texture pixel coordinates,
    ``size`` = (width, height) of the output.  Returns (history_color, ok).
    """
    tex = np.asarray(history_tex)
    tx, ty = F32(size[0]), F32(size[1])
    px = np.asarray(reprojected_pos[..., 0], dtype=F32)
    py = np.asarray(reprojected_pos[..., 1], dtype=F32)
    total = np.zeros(np.broadcast_shapes(px.shape, py.shape) + (3,), dtype=F32)
    total_weight = np.zeros(np.broadcast_shapes(px.shape, py.shape), dtype=F32)
    for ty_i in range(-1, 3):
        for tx_i in range(-1, 3):
            sxp = np.floor(px + F32(tx_i))
            syp = np.floor(py + F32(ty_i))
            val = gather_zero(tex, sxp.astype(np.int32), syp.astype(np.int32))
            dx = np.abs(sxp - px)
            dy = np.abs(syp - py)
            wgt = filter_weight_cubic(dx, 0.0, 0.5) * filter_weight_cubic(dy, 0.0, 0.5)
            oob = (sxp < 0) | (sxp >= tx) | (syp < 0) | (syp >= ty)
            wgt = np.where(oob, F32(0.0), wgt)
            total += val * wgt[..., None]
            total_weight += wgt
    ok = total_weight >= F32(0.0001)
    safe = np.where(ok, total_weight, F32(1.0))
    hist = np.fmax(total / safe[..., None], F32(0.0))
    return hist.astype(F32), ok


# ---------------------------------------------------------------------------
# Parameters (MLSR_Optimized_Constants cbuffer + host derivation)
# ---------------------------------------------------------------------------
class MLSRParams:
    """Mirror of the FSR4 pre/post cbuffer filled by ffx_provider_fsr4_dx12.cpp.

    Host derivations reproduced here (lines ~1751-1785 of the provider):
      inv_size  = 1 / upscaleSize
      scale     = upscaleSize / renderSize
      inv_scale = 1 / scale
      mv_scale  = motionVectorScale / mvSize,  mvSize = renderSize if low_res_mv
                  else upscaleSize
      fMotionVectorJitterCancellation = (previousJitter - jitter) / mvSize
                                        (only when jittered_motion_vectors)
      tex_size  = maxUpscaleSize (defaults to the output size)
      reset     = desc->reset || forceReset
    """

    def __init__(
        self,
        width: int,
        height: int,
        width_lr: int,
        height_lr: int,
        *,
        tex_size: Optional[Tuple[float, float]] = None,
        jitter: Tuple[float, float] = (0.0, 0.0),
        motion_vector_scale: Tuple[float, float] = (1.0, 1.0),
        low_res_mv: bool = True,
        depth_inverted: bool = False,
        auto_exposure: bool = False,
        jittered_motion_vectors: bool = False,
        jitter_cancellation: Optional[Tuple[float, float]] = None,
        previous_jitter: Optional[Tuple[float, float]] = None,
        colorspace="linear",
        reset: bool = False,
        rcas_enabled: bool = False,
        pre_exposure: float = 1.0,
        previous_pre_exposure: Optional[float] = None,
        rcas_sharpness: float = 0.0,
    ):
        self.width = int(width)
        self.height = int(height)
        self.width_lr = int(width_lr)
        self.height_lr = int(height_lr)
        if min(self.width, self.height, self.width_lr, self.height_lr) <= 0:
            raise ValueError("all dimensions must be positive")
        if tex_size is None:
            tex_size = (float(self.width), float(self.height))
        self.tex_size = (F32(tex_size[0]), F32(tex_size[1]))
        self.jitter = (F32(jitter[0]), F32(jitter[1]))
        # host: scale = 1.f * upscaleWidth / renderSize.width; inv_scale = 1.f / scale
        self.scale = (F32(self.width) / F32(self.width_lr), F32(self.height) / F32(self.height_lr))
        self.inv_scale = (F32(1.0) / self.scale[0], F32(1.0) / self.scale[1])
        self.inv_size = (F32(1.0) / F32(self.width), F32(1.0) / F32(self.height))
        self.low_res_mv = bool(low_res_mv)
        self.depth_inverted = bool(depth_inverted)
        self.auto_exposure = bool(auto_exposure)
        self.jittered_motion_vectors = bool(jittered_motion_vectors)
        self.colorspace = resolve_colorspace(colorspace)
        self.reset = bool(reset)
        self.rcas_enabled = bool(rcas_enabled)
        self.pre_exposure = F32(pre_exposure)
        self.previous_pre_exposure = F32(
            pre_exposure if previous_pre_exposure is None else previous_pre_exposure
        )
        self.rcas_sharpness = F32(rcas_sharpness)
        mv_w = F32(self.width_lr if self.low_res_mv else self.width)
        mv_h = F32(self.height_lr if self.low_res_mv else self.height)
        self.mv_size = (mv_w, mv_h)
        self.mv_scale = (
            F32(motion_vector_scale[0]) / mv_w,
            F32(motion_vector_scale[1]) / mv_h,
        )
        if jitter_cancellation is not None:
            self.jitter_cancellation = (F32(jitter_cancellation[0]), F32(jitter_cancellation[1]))
        elif self.jittered_motion_vectors and previous_jitter is not None:
            pj = (F32(previous_jitter[0]), F32(previous_jitter[1]))
            self.jitter_cancellation = (
                (pj[0] - self.jitter[0]) / mv_w,
                (pj[1] - self.jitter[1]) / mv_h,
            )
        else:
            self.jitter_cancellation = (F32(0.0), F32(0.0))

    @property
    def origin_offset(self) -> Tuple[np.float32, np.float32]:
        """origin_offset = 0.5 * inv_scale - 0.5f (pre_common.hlsli main)."""
        return (F32(0.5) * self.inv_scale[0] - F32(0.5),
                F32(0.5) * self.inv_scale[1] - F32(0.5))

    @property
    def tex_hw(self) -> Tuple[int, int]:
        """Integer (height, width) of the history / recurrent / maxUpscaleSize textures."""
        return (int(round(float(self.tex_size[1]))), int(round(float(self.tex_size[0]))))

    def __repr__(self):
        return ("MLSRParams(width=%d, height=%d, width_lr=%d, height_lr=%d, scale=(%g,%g), "
                "jitter=(%g,%g), reset=%s, colorspace=%d, low_res_mv=%s, rcas_enabled=%s, "
                "pre_exposure=%g)" % (
                    self.width, self.height, self.width_lr, self.height_lr,
                    float(self.scale[0]), float(self.scale[1]),
                    float(self.jitter[0]), float(self.jitter[1]), self.reset,
                    self.colorspace, self.low_res_mv, self.rcas_enabled, float(self.pre_exposure)))


def load_exposure_value(params: MLSRParams, input_exposure=None, auto_exposure_value=None) -> np.float32:
    """LoadExposureValue() from ffx_fsr4_upscale_resources.h:186."""
    if params.colorspace != COLORSPACE_LINEAR:
        return F32(1.0)
    if params.auto_exposure:
        val = F32(1.0) if auto_exposure_value is None else F32(auto_exposure_value)
        return val / params.pre_exposure
    if input_exposure is None:
        val = F32(1.0)
    else:
        val = F32(input_exposure)
        if val == F32(0.0):
            val = F32(1.0)
    return val / params.pre_exposure


# ---------------------------------------------------------------------------
# pre pass
# ---------------------------------------------------------------------------
@dataclass
class PreResult:
    features: np.ndarray                  # (H,W,7) fp16 [or f32 if fp16_storage=False]
    reprojected_color: np.ndarray         # (H,W,3) fp16 [or f32]  rw_reprojected_color
    exposure_value: float
    reset: bool = False
    # diagnostics (computed only when keep_debug=True)
    upscaled_color: Optional[np.ndarray] = None          # (H,W,3) f32: upscale_input.rgb (mu-law space)
    center_weight: Optional[np.ndarray] = None           # (H,W) f32: upscale_input.a
    temporal_sample_weight: Optional[np.ndarray] = None  # (H,W) f32
    history: Optional[np.ndarray] = None                 # (H,W,3) f32: history after blend (input to features)
    history_pre_blend: Optional[np.ndarray] = None       # (H,W,3) f32: history before tsw blend / max
    recurrent_sampled: Optional[np.ndarray] = None       # (H,W,4) f32: sampled recurrent (before normalize)
    velocity: Optional[np.ndarray] = None                # (H,W,2) f32: after jitter cancellation & disocclusion zeroing
    mv_dilated_pos: Optional[np.ndarray] = None          # (H,W,2) int32
    disocclusion: Optional[np.ndarray] = None            # (H,W) bool


@dataclass
class PostResult:
    final_color: np.ndarray               # (H,W,3) f32: rw_mlsr_output_color values (post clamp)
    history_color: np.ndarray             # (H,W,3) fp16/f32: rw_history_color (model space)
    recurrent: np.ndarray                 # (H,W,4) fp16/f32: rw_recurrent_0
    model_color: np.ndarray               # (H,W,3) f32: apply_model_filter result (mu-law/model space)
    exposure_value: float
    rcas_enabled: bool = False
    blending_factor: Optional[np.ndarray] = None  # (H,W) f32 debug


def dilate_mv(tid_x, tid_y, origin_offset, depth, params: MLSRParams) -> np.ndarray:
    """dilate_mv(uint2 tid, float2 origin_offset, Texture2D<float> depth_tex) -> int2."""
    tid_x = np.asarray(tid_x, dtype=F32)
    tid_y = np.asarray(tid_y, dtype=F32)
    if not params.low_res_mv:
        # High-resolution MV is assumed pre-dilated by the game.
        return np.stack([tid_x.astype(np.int32), tid_y.astype(np.int32)], axis=-1)
    inv_x, inv_y = params.inv_scale
    ox, oy = F32(origin_offset[0]), F32(origin_offset[1])
    cx = _hround((tid_x * inv_x) + ox).astype(np.int32)
    cy = _hround((tid_y * inv_y) + oy).astype(np.int32)
    closest = gather_zero(depth, cx, cy)
    sel_x, sel_y = cx, cy
    for off_x, off_y in _DEPTH_OFFSETS:
        nx = _hround(((tid_x + F32(off_x)) * inv_x) + ox).astype(np.int32)
        ny = _hround(((tid_y + F32(off_y)) * inv_y) + oy).astype(np.int32)
        d = gather_zero(depth, nx, ny)
        better = (d > closest) if params.depth_inverted else (d < closest)
        sel_x = np.where(better, nx, sel_x).astype(np.int32)
        sel_y = np.where(better, ny, sel_y).astype(np.int32)
        closest = np.where(better, d, closest).astype(F32)
    return np.stack([sel_x, sel_y], axis=-1)


def optimized_input_upscale_user(tid_x, tid_y, origin_offset, exposure_value, color_lr, params: MLSRParams):
    """optimized_input_upscale_user(uint2 tid, float2 origin_offset, float exposureValue).

    The shader computes this per output pixel; the math is separable in x and y,
    so ``tid_x`` is the (W,) x coordinate vector and ``tid_y`` the (H,) y vector.
    Returns (rgb (H,W,3) f32, center_weight (H,W) f32) -- the float4 of the shader
    split for convenience.  All math in float32, matching the shader.
    ``origin_offset`` is unused by the shader function (kept for signature fidelity).
    """
    color = color_lr
    h_lr, w_lr = color.shape[:2]
    inv_sx, inv_sy = params.inv_scale
    sx, sy = params.scale
    jsx, jsy = params.jitter
    tid_x = np.asarray(tid_x, dtype=F32)
    tid_y = np.asarray(tid_y, dtype=F32)
    if tid_x.ndim != 1 or tid_y.ndim != 1:
        raise ValueError("tid_x/tid_y must be 1D (separable coordinates)")
    # (-0.5 + inv_scale/2 + float2(tid)*inv_scale) + jitter
    pos_x = ((F32(-0.5) + inv_sx / F32(2.0)) + tid_x * inv_sx) + jsx
    pos_y = ((F32(-0.5) + inv_sy / F32(2.0)) + tid_y * inv_sy) + jsy
    x_l = np.floor(pos_x).astype(np.int64)
    y_t = np.floor(pos_y).astype(np.int64)
    x_r = x_l + 1
    y_b = y_t + 1
    # LoadInputColor(uint2(...)): bit-preserving uint cast then clamp to LR extents.
    # Positions here are small ints (float(tid) domain), so uint cast == identity.
    xl_c = np.clip(x_l, 0, w_lr - 1)
    xr_c = np.clip(x_r, 0, w_lr - 1)
    yt_c = np.clip(y_t, 0, h_lr - 1)
    yb_c = np.clip(y_b, 0, h_lr - 1)

    def load(yy, xx):
        # color[ix_(yy, xx)] -> (H, W, 3) [yy indexes rows, xx indexes cols]
        return apply_mulaw(color[np.ix_(yy, xx)] * exposure_value, params.colorspace)

    s_tl = load(yt_c, xl_c)
    s_tr = load(yt_c, xr_c)
    s_bl = load(yb_c, xl_c)
    s_br = load(yb_c, xr_c)
    x1 = filter_weight_gaussian(np.abs(x_l.astype(F32) - pos_x), sx)
    x2 = filter_weight_gaussian(np.abs(x_r.astype(F32) - pos_x), sx)
    y1 = filter_weight_gaussian(np.abs(y_t.astype(F32) - pos_y), sy)
    y2 = filter_weight_gaussian(np.abs(y_b.astype(F32) - pos_y), sy)
    w_tl = x1[None, :] * y1[:, None]
    w_tr = x2[None, :] * y1[:, None]
    w_bl = x1[None, :] * y2[:, None]
    w_br = x2[None, :] * y2[:, None]
    weight_sum = ((w_tl + w_tr) + w_bl) + w_br
    # center_weight = max(max3(wTL, wTR, wBL), wBR)
    center_weight = _hmax(_hmax(_hmax(w_tl, w_tr), w_bl), w_br)
    total = w_tl[..., None] * s_tl
    total = total + w_tr[..., None] * s_tr
    total = total + w_bl[..., None] * s_bl
    total = total + w_br[..., None] * s_br
    rgb = (total / weight_sum[..., None]).astype(F32)
    return rgb, center_weight.astype(F32)


def _validate_color(color_lr, width_lr, height_lr):
    a = np.asarray(color_lr)
    if a.ndim != 3 or a.shape[2] != 3:
        raise ValueError("color_lr must be (H_lr, W_lr, 3), got %r" % (a.shape,))
    if a.shape[1] != width_lr or a.shape[0] != height_lr:
        raise ValueError("color_lr must be (%d, %d, 3), got %r"
                         % (height_lr, width_lr, a.shape))
    return a.astype(F32)


def pre_process(
    color_lr,
    params: MLSRParams,
    *,
    depth=None,
    velocity=None,
    history_color=None,
    recurrent=None,
    input_exposure=None,
    auto_exposure_value=None,
    fp16_storage: bool = True,
    fp16_math: bool = True,
    keep_debug: bool = True,
) -> PreResult:
    """NumPy port of pre.hlsl main() (excluding the encoder1 conv2x2, which is p0 of the model).

    Inputs
    ------
    color_lr          : (height_lr, width_lr, 3) float -- r_input_color (Texture2D<float3>)
    depth             : (height_lr, width_lr) float -- r_depth (Texture2D<float>), unused if low_res_mv=False.
                        None -> zeros (see module docstring).
    velocity          : (height_lr, width_lr, 2) float if low_res_mv else (height, width, 2) -- r_velocity
                        (Texture2D<float2>), raw motion vectors in the units expected by motionVectorScale
                        (default: render pixels when low_res_mv). None -> zeros.
    history_color     : (tex_h, tex_w, 3) fp16 -- r_history_color (previous rw_history_color), required for
                        non-reset frames if you expect real history; None -> zero texture.
    recurrent         : (tex_h, tex_w, 4) fp16 -- r_recurrent_0 (previous rw_recurrent_0); None -> zeros.
    input_exposure    : scalar r_input_exposure[0,0].r; None -> 1.0.
    auto_exposure_value: scalar r_auto_exposure_texture[0,0].r (only if params.auto_exposure).

    Returns PreResult (features (H,W,7), reprojected_color (H,W,3), plus debug fields).
    """
    p = params
    h_out, w_out = p.height, p.width
    h_lr, w_lr = p.height_lr, p.width_lr
    color = _validate_color(color_lr, w_lr, h_lr)
    exposure = load_exposure_value(p, input_exposure, auto_exposure_value)

    # --- default / validated velocity + depth resources -------------------
    if p.low_res_mv:
        if depth is None:
            depth = np.zeros((h_lr, w_lr), dtype=F32)
        else:
            depth = np.asarray(depth, dtype=F32)
            if depth.ndim != 2:
                raise ValueError("depth must be 2D (H_lr, W_lr), got %r" % (depth.shape,))
        if velocity is None:
            velocity = np.zeros((h_lr, w_lr, 2), dtype=F32)
        else:
            velocity = np.asarray(velocity, dtype=F32)
            if velocity.ndim != 3 or velocity.shape[2] != 2:
                raise ValueError("low_res_mv velocity must be (H_lr, W_lr, 2), got %r" % (velocity.shape,))
    else:
        if depth is None:
            depth = np.zeros((1, 1), dtype=F32)
        else:
            depth = np.asarray(depth, dtype=F32)
        if velocity is None:
            velocity = np.zeros((h_out, w_out, 2), dtype=F32)
        else:
            velocity = np.asarray(velocity, dtype=F32)
            if velocity.shape != (h_out, w_out, 2):
                raise ValueError("high-res velocity must be (%d, %d, 2), got %r"
                                 % (h_out, w_out, velocity.shape))

    # --- history / recurrent textures --------------------------------------
    tex_h, tex_w = p.tex_hw
    store_dt = F16 if fp16_storage else F32
    if history_color is None:
        history_tex = np.zeros((tex_h, tex_w, 3), dtype=store_dt)
    else:
        history_tex = np.asarray(history_color)
        if history_tex.shape != (tex_h, tex_w, 3):
            raise ValueError("history_color must be (%d, %d, 3) [tex_size], got %r"
                             % (tex_h, tex_w, history_tex.shape))
    if recurrent is None:
        recurrent_tex = np.zeros((tex_h, tex_w, 4), dtype=store_dt)
    else:
        recurrent_tex = np.asarray(recurrent)
        if recurrent_tex.shape != (tex_h, tex_w, 4):
            raise ValueError("recurrent must be (%d, %d, 4) [tex_size], got %r"
                             % (tex_h, tex_w, recurrent_tex.shape))

    xs = np.arange(w_out, dtype=F32)
    ys = np.arange(h_out, dtype=F32)
    grid_x = np.broadcast_to(xs[None, :], (h_out, w_out))
    grid_y = np.broadcast_to(ys[:, None], (h_out, w_out))

    # --- 1. gaussian upsample of ApplyMuLaw(color * exposure) --------------
    origin_offset = p.origin_offset
    upscaled, center_weight = optimized_input_upscale_user(
        xs, ys, origin_offset, exposure, color, p)
    temporal_sample_weight = center_weight * _HISTORY_RECT_ALPHA

    # --- 2. MV dilation + load + disocclusion -----------------------------
    mv_pos = dilate_mv(grid_x, grid_y, origin_offset, depth, p)
    vel = gather_zero(velocity, mv_pos[..., 0], mv_pos[..., 1])  # (H,W,2)
    vel = (vel * np.array(p.mv_scale, dtype=F32)).astype(F32)
    if p.jittered_motion_vectors:
        vel = (vel - np.array(p.jitter_cancellation, dtype=F32)).astype(F32)
    with np.errstate(invalid="ignore"):
        bad = (np.isnan(vel).any(-1)
               | np.isinf(vel).any(-1)
               | (vel > F32(1000000.0)).any(-1))
    disocclusion = bad.astype(bool)
    if disocclusion.any():
        vel = np.where(disocclusion[..., None], F32(0.0), vel).astype(F32)

    # --- 3. temporal reprojection -----------------------------------------
    history = np.zeros((h_out, w_out, 3), dtype=F32)
    history_pre_blend = np.zeros((h_out, w_out, 3), dtype=F32)
    recurrent_raw = np.zeros((h_out, w_out, 4), dtype=F32)
    if p.reset:
        # model is trained to the current frame as both input and history
        history = upscaled.copy()
        history_pre_blend = history.copy()
    else:
        dst_w = F32(p.width)
        dst_h = F32(p.height)
        hx = grid_x + vel[..., 0] * dst_w
        hy = grid_y + vel[..., 1] * dst_h
        tx, ty = p.tex_size
        uv_x = (hx + F32(0.5)) / tx
        uv_y = (hy + F32(0.5)) / ty
        onscreen = ((~disocclusion)
                    & (hx >= F32(0.0)) & (hx <= F32(p.width - 1))
                    & (hy >= F32(0.0)) & (hy <= F32(p.height - 1)))
        cr = sample_texture_catmull_rom(history_tex, uv_x, uv_y, p.tex_size,
                                        round_samples=fp16_storage)
        rec_sample = bilinear_clamp(recurrent_tex, uv_x, uv_y, round_fp16=fp16_storage)
        if cr.ndim == 2:
            cr = np.repeat(cr[..., None], 3, axis=-1)
        history = np.where(onscreen[..., None], cr, F32(0.0)).astype(F32)
        recurrent_raw = np.where(onscreen[..., None], rec_sample, F32(0.0)).astype(F32)
        history_pre_blend = history.copy()
        # History is unclamped PQ right now: don't saturate at 1, but clamp to >= 0.
        history_pos = _hmax(history, F32(0.0))
        tsw = temporal_sample_weight
        blended = (tsw[..., None] * upscaled
                   + (F32(1.0) - tsw[..., None]) * history_pos).astype(F32)
        # HLSL: the whole reprojection + blend block is skipped when disocclusion.
        history = np.where(disocclusion[..., None], F32(0.0), blended).astype(F32)

    # --- rw_reprojected_color = DATA_TYPE3(history) -------------------------
    reprojected = history.astype(store_dt)

    # --- 4. 7-channel features ---------------------------------------------
    input_ycbcr = rgb_to_ycbcr(upscaled)
    history_ycbcr = rgb_to_ycbcr(history)
    dcb = input_ycbcr[..., 1] - history_ycbcr[..., 1]
    dcr = input_ycbcr[..., 2] - history_ycbcr[..., 2]
    # HLSL: sqrt(pow(dcb, 2) + pow(dcr, 2) + 1e-6f)  (pow(x,2) == x*x here)
    color_distance = np.sqrt(dcb * dcb + dcr * dcr + F32(1e-6)).astype(F32)

    if fp16_storage:
        feats = np.empty((h_out, w_out, 7), dtype=F16)
        feats[..., 0] = _norm_half(input_ycbcr[..., 0], fp16_math)
        feats[..., 1] = _norm_half(history_ycbcr[..., 0], fp16_math)
        feats[..., 2] = color_distance.astype(F16)
        for i in range(4):
            feats[..., 3 + i] = _norm_half(recurrent_raw[..., i], fp16_math)
    else:
        feats = np.empty((h_out, w_out, 7), dtype=F32)
        feats[..., 0] = F32(2.0) * input_ycbcr[..., 0] - F32(1.0)
        feats[..., 1] = F32(2.0) * history_ycbcr[..., 0] - F32(1.0)
        feats[..., 2] = color_distance
        feats[..., 3:7] = F32(2.0) * recurrent_raw - F32(1.0)

    res = PreResult(
        features=feats,
        reprojected_color=reprojected,
        exposure_value=float(exposure),
        reset=p.reset,
    )
    if keep_debug:
        res.upscaled_color = upscaled
        res.center_weight = center_weight
        res.temporal_sample_weight = temporal_sample_weight.astype(F32)
        res.history = history
        res.history_pre_blend = history_pre_blend
        res.recurrent_sampled = recurrent_raw
        res.velocity = vel
        res.mv_dilated_pos = mv_pos
        res.disocclusion = disocclusion
    return res


# ---------------------------------------------------------------------------
# post pass
# ---------------------------------------------------------------------------
def apply_model_filter(color_lr, reprojected_color, filter, params: MLSRParams, exposure_value):
    """apply_model_filter(uint x, uint y, const float4 filter, const float exposureValue).

    Vectorized over all output pixels.  ``filter`` is (H, W, 4) (the first four
    channels of the model output, values at fp16 precision promoted to f32);
    ``color_lr`` is (H_lr, W_lr, 3); ``reprojected_color`` is (H, W, 3).
    Returns (model_color (H,W,3) f32, blending_factor (H,W) f32).
    """
    p = params
    h_out, w_out = p.height, p.width
    h_lr, w_lr = p.height_lr, p.width_lr
    color = np.asarray(color_lr, dtype=F32)
    filter = np.asarray(filter, dtype=F32)
    if filter.shape != (h_out, w_out, 4):
        raise ValueError("filter must be (%d, %d, 4), got %r" % (h_out, w_out, filter.shape))
    reproj = np.asarray(reprojected_color, dtype=F32)
    if reproj.shape != (h_out, w_out, 3):
        raise ValueError("reprojected_color must be (%d, %d, 3), got %r" % (h_out, w_out, reproj.shape))

    f0 = filter[..., 0]
    f1 = filter[..., 1]
    f2 = filter[..., 2]
    f3 = filter[..., 3]
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        # correlation_factor = (exp(f0) - exp(-f0)) / (exp(f0) + exp(-f0))
        e_pos = np.exp(f0)
        e_neg = np.exp(-f0)
        correlation_factor = (e_pos - e_neg) / (e_pos + e_neg)
        scale_factor_x = F32(2.0) / (F32(1.0) + np.exp(-f1))
        scale_factor_y = F32(2.0) / (F32(1.0) + np.exp(-f2))
        blending_factor = F32(1.0) / (F32(1.0) + np.exp(-f3))
    sfx2 = scale_factor_x * scale_factor_x
    sfy2 = scale_factor_y * scale_factor_y
    sfxy = scale_factor_x * scale_factor_y

    xs = np.arange(w_out, dtype=F32)
    ys = np.arange(h_out, dtype=F32)
    inv_sx, inv_sy = p.inv_scale
    jsx, jsy = p.jitter
    lr_pos_x = ((F32(-0.5) + inv_sx / F32(2.0)) + xs * inv_sx) + jsx
    lr_pos_y = ((F32(-0.5) + inv_sy / F32(2.0)) + ys * inv_sy) + jsy
    lr_i_x = _hround(lr_pos_x).astype(np.int64)
    lr_i_y = _hround(lr_pos_y).astype(np.int64)

    upscaled = np.zeros((h_out, w_out, 3), dtype=F32)
    total_weight = np.zeros((h_out, w_out), dtype=F32)
    kernel_size = 3
    kernel_radius = kernel_size >> 1
    sx, sy = p.scale

    for dy in range(kernel_size):
        uy = (lr_i_y + dy - kernel_radius) & 0xFFFFFFFF
        fy_u = uy.astype(np.uint32).astype(F32)  # float(y_in) as unsigned
        yi = uy.astype(np.uint32).astype(np.int32)  # uint2 -> int2 bit pattern
        yc = np.clip(yi, 0, h_lr - 1)
        y_dist = (fy_u - lr_pos_y) * sy
        y_dist2 = y_dist * y_dist
        for dx in range(kernel_size):
            ux = (lr_i_x + dx - kernel_radius) & 0xFFFFFFFF
            fx_u = ux.astype(np.uint32).astype(F32)
            xi = ux.astype(np.uint32).astype(np.int32)
            xc = np.clip(xi, 0, w_lr - 1)
            x_dist = (fx_u - lr_pos_x) * sx
            x_dist2 = x_dist * x_dist
            quad = (x_dist2[None, :] * sfx2
                    + (F32(2.0) * correlation_factor * (x_dist[None, :] * y_dist[:, None])) * sfxy
                    + y_dist2[:, None] * sfy2)
            gauss_weight = np.exp(_EXP_INPUT_FACTOR * quad).astype(F32)
            total_weight += gauss_weight
            sample = apply_mulaw(color[np.ix_(yc, xc)] * exposure_value, p.colorspace)
            upscaled += sample * gauss_weight[..., None]
    upscaled /= total_weight[..., None]
    res = (upscaled * (F32(1.0) - blending_factor[..., None])
           + reproj * blending_factor[..., None]).astype(F32)
    return res, blending_factor.astype(F32)


def post_process(
    model_output,
    color_lr,
    reprojected_color,
    params: MLSRParams,
    *,
    input_exposure=None,
    auto_exposure_value=None,
    fp16_storage: bool = True,
    fp16_math: bool = True,
    recurrent_dtype: str = "fp16",
    keep_debug: bool = False,
) -> PostResult:
    """NumPy port of the post-processing part of post.hlsl / post_common.hlsli.

    The CT2D part of p13 (which produces the 8 channels) is assumed already done
    (``fsr4_ref.run_model(...)[0][13]``).  This function implements the CT2D
    epilogue: sigmoid -> rw_recurrent_0, apply_model_filter -> rw_history_color,
    RemoveMuLaw/exposure + clamp -> rw_mlsr_output_color.

    model_output      : (H, W, 8) -- ch0..3 = model_parameters (apply_model_filter
                        filter), ch4..7 = recurrent logits (pre-sigmoid).  Pass the
                        fp16 model output (or float32 values already at fp16 precision).
    color_lr          : (H_lr, W_lr, 3) -- r_input_color (float3)
    reprojected_color : (H, W, 3) -- r_reprojected_color (fp16 values from pre_process)
    recurrent_dtype   : "fp16" (R16G16B16A16_FLOAT) or "u8" (R8G8B8A8_UNORM)
    """
    p = params
    h_out, w_out = p.height, p.width
    mo = np.asarray(model_output, dtype=F32)
    if mo.shape != (h_out, w_out, 8):
        raise ValueError("model_output must be (%d, %d, 8), got %r"
                         % (h_out, w_out, mo.shape))
    exposure = load_exposure_value(p, input_exposure, auto_exposure_value)
    filter = mo[..., 0:4]
    latent = mo[..., 4:8]
    model_color, blending = apply_model_filter(
        color_lr, reprojected_color, filter, p, exposure)

    # recurrent = 1.0f / (1.0f + exp(-recurrent)); rw_recurrent_0[tid] = recurrent
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        sig = F32(1.0) / (F32(1.0) + np.exp(-latent))
    if recurrent_dtype == "u8":
        # R8G8B8A8_UNORM store: round-to-nearest-even(saturate(x) * 255) / 255
        q = np.rint(np.clip(sig, F32(0.0), F32(1.0)) * F32(255.0)).astype(F32)
        recurrent = (q / F32(255.0)).astype(F32)
    elif recurrent_dtype == "fp16":
        recurrent = sig.astype(F16 if fp16_storage else F32)
    else:
        raise ValueError("recurrent_dtype must be 'fp16' or 'u8', got %r" % (recurrent_dtype,))

    # rw_history_color[tid] = model_color  (model colour space / mu-law retained)
    history_color = model_color.astype(F16 if fp16_storage else F32)

    # "Final" colour is converted to input colour space unless RCAS is enabled,
    # in which case RCAS converts it.
    final_color = model_color.copy()
    if not p.rcas_enabled:
        final_color = remove_mulaw(final_color, p.colorspace) / exposure
    final_color = _hclamp(final_color, F32(0.0), _OUTPUT_MAX).astype(F32)

    out = PostResult(
        final_color=final_color,
        history_color=history_color,
        recurrent=recurrent,
        model_color=model_color,
        exposure_value=float(exposure),
        rcas_enabled=p.rcas_enabled,
    )
    if keep_debug:
        out.blending_factor = blending
    return out


# ---------------------------------------------------------------------------
# Full pre -> model -> post pipeline with frame-to-frame state
# ---------------------------------------------------------------------------
_DEFAULT_MODEL_CACHE: Dict[str, Any] = {}


def default_model_fn(features):
    """Run the INT8 model reference (fsr4_ref.py): 7ch fp16 -> 8ch fp16 (p13 output)."""
    import fsr4_ref  # local import: only needed when the model is actually run

    cache = _DEFAULT_MODEL_CACHE
    if "model" not in cache:
        with open(os.path.join(HERE, "model.json"), "r") as f:
            cache["model"] = json.load(f)
        cache["base"] = HERE
    x = np.asarray(features, dtype=np.float16)
    results, _scales, _pmeta = fsr4_ref.run_model(
        cache["model"], cache["base"], x, verbose=False)
    return results[13].astype(np.float16)


class FSR4PrePost:
    """Stateful multi-frame wrapper: pre -> (model_fn or given 8ch) -> post.

    Keeps the frame-to-frame state owned by the host provider / graph nodes:
    history_color, recurrent, previous_jitter, previous_pre_exposure, frame index.
    The first frame defaults to reset=True (equivalent to desc->reset / forceReset).
    """

    def __init__(
        self,
        width_lr: int,
        height_lr: int,
        width: int,
        height: int,
        *,
        tex_size: Optional[Tuple[float, float]] = None,
        jitter: Tuple[float, float] = (0.0, 0.0),
        motion_vector_scale: Tuple[float, float] = (1.0, 1.0),
        low_res_mv: bool = True,
        depth_inverted: bool = False,
        auto_exposure: bool = False,
        jittered_motion_vectors: bool = False,
        colorspace="linear",
        rcas_enabled: bool = False,
        pre_exposure: float = 1.0,
        fp16_storage: bool = True,
        fp16_math: bool = True,
        recurrent_dtype: str = "fp16",
        reset_on_first_frame: bool = True,
        model_fn=None,
    ):
        self.width_lr = int(width_lr)
        self.height_lr = int(height_lr)
        self.width = int(width)
        self.height = int(height)
        self.tex_size = tex_size
        self.jitter = (F32(jitter[0]), F32(jitter[1]))
        self.motion_vector_scale = (F32(motion_vector_scale[0]), F32(motion_vector_scale[1]))
        self.low_res_mv = bool(low_res_mv)
        self.depth_inverted = bool(depth_inverted)
        self.auto_exposure = bool(auto_exposure)
        self.jittered_motion_vectors = bool(jittered_motion_vectors)
        self.colorspace = resolve_colorspace(colorspace)
        self.rcas_enabled = bool(rcas_enabled)
        self.pre_exposure = F32(pre_exposure)
        self.fp16_storage = bool(fp16_storage)
        self.fp16_math = bool(fp16_math)
        self.recurrent_dtype = recurrent_dtype
        self.reset_on_first_frame = bool(reset_on_first_frame)
        self.model_fn = model_fn or default_model_fn
        self.history_color = None
        self.recurrent = None
        self.frame_index = 0
        self.previous_jitter = (F32(0.0), F32(0.0))
        self.previous_pre_exposure = F32(pre_exposure)

    def make_params(self, *, reset: bool, jitter=None, pre_exposure=None) -> MLSRParams:
        if jitter is None:
            jitter = self.jitter
        if pre_exposure is None:
            pre_exposure = self.pre_exposure
        return MLSRParams(
            self.width, self.height, self.width_lr, self.height_lr,
            tex_size=self.tex_size,
            jitter=jitter,
            motion_vector_scale=self.motion_vector_scale,
            low_res_mv=self.low_res_mv,
            depth_inverted=self.depth_inverted,
            auto_exposure=self.auto_exposure,
            jittered_motion_vectors=self.jittered_motion_vectors,
            previous_jitter=self.previous_jitter if self.jittered_motion_vectors else None,
            colorspace=self.colorspace,
            reset=reset,
            rcas_enabled=self.rcas_enabled,
            pre_exposure=pre_exposure,
            previous_pre_exposure=self.previous_pre_exposure,
        )

    def step(
        self,
        color_lr,
        *,
        depth=None,
        velocity=None,
        input_exposure=None,
        auto_exposure_value=None,
        reset: Optional[bool] = None,
        jitter: Optional[Tuple[float, float]] = None,
        pre_exposure: Optional[float] = None,
        model_output=None,
        model_fn=None,
        recurrent_dtype: Optional[str] = None,
        keep_debug: bool = False,
    ) -> Dict[str, Any]:
        """Process one frame.  Returns dict with keys pre, post, model_output, params, features, final_color."""
        if reset is None:
            reset = self.reset_on_first_frame and self.frame_index == 0
        if jitter is None:
            jitter = self.jitter
        if pre_exposure is None:
            pre_exposure = self.pre_exposure
        if recurrent_dtype is None:
            recurrent_dtype = self.recurrent_dtype
        jitter = (F32(jitter[0]), F32(jitter[1]))
        params = self.make_params(reset=reset, jitter=jitter, pre_exposure=pre_exposure)
        pre = pre_process(
            color_lr, params, depth=depth, velocity=velocity,
            history_color=self.history_color, recurrent=self.recurrent,
            input_exposure=input_exposure, auto_exposure_value=auto_exposure_value,
            fp16_storage=self.fp16_storage, fp16_math=self.fp16_math,
            keep_debug=keep_debug,
        )
        if model_output is None:
            fn = model_fn or self.model_fn
            model_output = fn(pre.features)
        model_output = np.asarray(model_output)
        if model_output.shape != (self.height, self.width, 8):
            raise ValueError("model output must be (%d, %d, 8), got %r"
                             % (self.height, self.width, model_output.shape))
        post = post_process(
            model_output, color_lr, pre.reprojected_color, params,
            input_exposure=input_exposure, auto_exposure_value=auto_exposure_value,
            fp16_storage=self.fp16_storage, fp16_math=self.fp16_math,
            recurrent_dtype=recurrent_dtype, keep_debug=keep_debug,
        )
        self.history_color = post.history_color
        self.recurrent = post.recurrent
        self.previous_jitter = jitter
        self.previous_pre_exposure = F32(pre_exposure)
        self.frame_index += 1
        return {
            "pre": pre,
            "post": post,
            "model_output": model_output,
            "params": params,
            "features": pre.features,
            "final_color": post.final_color,
            "reset": reset,
        }


# ---------------------------------------------------------------------------
# Demo patterns, PNG helpers, CLI
# ---------------------------------------------------------------------------
def make_pattern_lr(width_lr: int, height_lr: int, ox: float = 0.0, oy: float = 0.0):
    """Analytic colourful test scene rendered at LR pixel centres with sub-pixel shift.

    The pattern is defined in "scene" coordinates (u = x + 0.5 + ox, v = y + 0.5 + oy);
    shifting (ox, oy) produces a translated frame for temporal tests.  Returns
    (H_lr, W_lr, 3) float32 in [0, 1].
    """
    yy, xx = np.mgrid[0:height_lr, 0:width_lr].astype(F32)
    # u, v in [0,1] across the full frame (scene coordinates, in LR pixel units)
    u = (xx + F32(0.5) + F32(ox)) / F32(width_lr)
    v = (yy + F32(0.5) + F32(oy)) / F32(height_lr)
    # background gradient (warm -> cool) with vertical banding
    r = F32(0.15) + F32(0.75) * u
    g = F32(0.10) + F32(0.70) * v
    b = F32(0.85) - F32(0.55) * u * v
    # colour bars in the upper part
    bar = (u * F32(4.0)).astype(F32)
    bars = np.stack([
        np.where((bar >= 0) & (bar < 1), F32(1.0), np.where((bar >= 2) & (bar < 3), F32(0.9), F32(0.15))),
        np.where((bar >= 1) & (bar < 2), F32(0.9), np.where((bar >= 3), F32(0.8), F32(0.2))),
        np.where((bar >= 2) & (bar < 3), F32(0.9), np.where((bar >= 0) & (bar < 1), F32(0.2), F32(0.7))),
    ], axis=-1).astype(F32)
    upper = (v < F32(0.32))
    r = np.where(upper, bars[..., 0], r)
    g = np.where(upper, bars[..., 1], g)
    b = np.where(upper, bars[..., 2], b)
    # white/black checker in the lower-left
    cx = ((u - F32(0.08)) / F32(0.22) * F32(6.0)).astype(F32)
    cy = ((v - F32(0.42)) / F32(0.48) * F32(4.0)).astype(F32)
    inside = (cx >= 0) & (cx < 6) & (cy >= 0) & (cy < 4)
    chec = ((np.floor(cx).astype(F32) + np.floor(cy).astype(F32)) % 2.0).astype(F32)
    ch = np.where(inside & (chec > 0.5), F32(0.92), F32(0.06))
    r = np.where(inside, ch, r)
    g = np.where(inside, ch, g)
    b = np.where(inside, ch, b)
    # soft coloured disc lower-right
    dd = np.sqrt((u - F32(0.72)) ** 2 + (v - F32(0.66)) ** 2)
    disc = dd < F32(0.24)
    r = np.where(disc, F32(0.95) * (F32(1.0) - F32(0.45) * np.clip(dd / F32(0.24), 0, 1) ** 2), r)
    g = np.where(disc, F32(0.42) * (F32(1.0) - F32(0.5) * np.clip(dd / F32(0.24), 0, 1) ** 2), g)
    b = np.where(disc, F32(0.20) + F32(0.45) * np.clip(dd / F32(0.24), 0, 1), b)
    # a few thin diagonal lines (hard to reconstruct; good upscaling stress)
    line = np.abs(((u * F32(1.0) + v * F32(0.7)) * F32(14.0)) - np.round((u * F32(1.0) + v * F32(0.7)) * F32(14.0))) < F32(0.08)
    r = np.where(line, F32(1.0) - r, r)
    g = np.where(line, F32(1.0) - g, g)
    b = np.where(line, F32(1.0) - b, b)
    return np.clip(np.stack([r, g, b], axis=-1), F32(0.0), F32(1.0)).astype(F32)


def _load_png_rgb(path):
    from PIL import Image

    img = Image.open(path).convert("RGB")
    return (np.asarray(img, dtype=np.float32) / 255.0).astype(F32)


def _save_png_rgb(path, rgb):
    from PIL import Image

    arr = np.clip(np.asarray(rgb, dtype=F32), F32(0.0), F32(1.0))
    # Linear display clamp: values are assumed to be display-referred [0,1].
    u8 = np.rint(arr * F32(255.0)).astype(np.uint8)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    Image.fromarray(u8, "RGB").save(path)


def _save_feature_preview(path, feats):
    """Save (H, W, 7) feature map preview: RGB = (ch0, ch1, ch2), ch3..6 not shown."""
    f = np.asarray(feats, dtype=F32)
    vis = np.stack([
        np.clip((f[..., 0] + 1.0) * 0.5, 0, 1),
        np.clip((f[..., 1] + 1.0) * 0.5, 0, 1),
        np.clip(f[..., 2], 0, 1),
    ], axis=-1)
    _save_png_rgb(path, vis)


def _bilinear_upsample_png(rgb_lr, width, height):
    """Reference bilinear upscale of an LR float RGB image (via PIL BILINEAR)."""
    from PIL import Image

    u8 = np.rint(np.clip(rgb_lr, 0, 1) * 255.0).astype(np.uint8)
    img = Image.fromarray(u8, "RGB").resize((width, height), Image.BILINEAR)
    return (np.asarray(img, dtype=np.float32) / 255.0).astype(F32)


def _stats(rgb, name, bits=None):
    x = np.asarray(rgb, dtype=F32)
    finite = np.isfinite(x)
    d = {
        "name": name,
        "shape": list(x.shape),
        "dtype": str(np.asarray(rgb).dtype),
        "min": float(np.nanmin(x)),
        "max": float(np.nanmax(x)),
        "mean": float(np.nanmean(x)),
        "nan": int((np.isnan(x)).sum()),
        "inf": int((np.isinf(x)).sum()),
    }
    return d


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def _make_params_from_args(a):
    width = a.width if getattr(a, "width", None) else int(round(a.width_lr * a.scale))
    height = a.height if getattr(a, "height", None) else int(round(a.height_lr * a.scale))
    return width, height


def _demo(a):
    t0 = time.time()
    width, height = _make_params_from_args(a)
    out_dir = a.out_dir
    os.makedirs(out_dir, exist_ok=True)
    tag = a.tag or ("%dx%d" % (width, height))
    frames = a.frames
    shift_x, shift_y = a.shift
    steps = [0] if frames == 1 else list(range(frames))
    pipe = FSR4PrePost(
        a.width_lr, a.height_lr, width, height,
        colorspace=a.colorspace, reset_on_first_frame=True,
        depth_inverted=(a.depth_mode == "ones"),
    )
    results = []
    prev_shift = (0.0, 0.0)
    for k in steps:
        ox = shift_x * k
        oy = shift_y * k
        color_lr = _load_png_rgb(a.input_image) if a.input_image else None
        if color_lr is None:
            color_lr = make_pattern_lr(a.width_lr, a.height_lr, ox, oy)
        else:
            if color_lr.shape[0] != a.height_lr or color_lr.shape[1] != a.width_lr:
                raise SystemExit("input image is %dx%d, expected width-lr x height-lr = %dx%d" % (
                    color_lr.shape[1], color_lr.shape[0], a.width_lr, a.height_lr))
            # if user gave an LR image and asks for temporal, shift via integer translate
            if k > 0:
                dx = int(round(shift_x))
                dy = int(round(shift_y))
                color_lr = np.roll(np.roll(color_lr, -dy, axis=0), -dx, axis=1)
        reset = (k == 0)
        velocity = None
        if k > 0 and not a.no_velocity:
            # content moves from (ox_prev, oy_prev) to (ox, oy); history_xy = cur + mv*scale
            # => raw mv (LR px) = prev_pos - cur_pos = (-(ox-ox_prev), -(oy-oy_prev))
            mv = (F32(-(ox - prev_shift[0])), F32(-(oy - prev_shift[1])))
            velocity = np.broadcast_to(
                np.array(mv, dtype=F32)[None, None, :], (a.height_lr, a.width_lr, 2)).copy()
        depth = None
        if pipe.low_res_mv:
            depth = np.full((a.height_lr, a.width_lr), 1.0 if a.depth_mode == "ones" else 0.0, dtype=F32)
        st = time.time()
        out = pipe.step(color_lr, depth=depth, velocity=velocity, reset=reset, keep_debug=False,
                        recurrent_dtype=a.recurrent_dtype)
        dt = time.time() - st
        frame_tag = tag if frames == 1 else "%s_f%d" % (tag, k)
        _save_png_rgb(os.path.join(out_dir, frame_tag + "_input_lr.png"), color_lr)
        _save_png_rgb(os.path.join(out_dir, frame_tag + "_final.png"), out["final_color"])
        _save_feature_preview(os.path.join(out_dir, frame_tag + "_features.png"), out["features"])
        _save_png_rgb(os.path.join(out_dir, frame_tag + "_history_rgb.png"), out["post"].history_color)
        rec = np.asarray(out["post"].recurrent, dtype=F32)
        _save_png_rgb(os.path.join(out_dir, frame_tag + "_recurrent.png"), rec[..., 0:3])
        np.savez_compressed(
            os.path.join(out_dir, frame_tag + "_raw.npz"),
            input_lr=color_lr,
            features=out["features"],
            model_output=np.asarray(out["model_output"]),
            final_color=out["final_color"],
            history_color=np.asarray(out["post"].history_color),
            recurrent=np.asarray(out["post"].recurrent),
            reprojected_color=out["pre"].reprojected_color,
            exposure_value=np.float32(out["pre"].exposure_value),
        )
        bil = _bilinear_upsample_png(color_lr, width, height)
        st_final = _stats(out["final_color"], "final")
        # PSNR vs bilinear baseline (final is in linear scene space, bilinear is too)
        mse_bil = float(np.mean((out["final_color"] - bil) ** 2))
        psnr_bil = float(10.0 * np.log10(1.0 / max(mse_bil, 1e-12)))
        st_final.update({
            "frame": k,
            "reset": bool(reset),
            "step_seconds": round(dt, 3),
            "psnr_vs_bilinear_db": round(psnr_bil, 3),
        })
        results.append(st_final)
        print(json.dumps(st_final), flush=True)
        prev_shift = (ox, oy)
    summary = {
        "tag": tag,
        "width_lr": a.width_lr, "height_lr": a.height_lr,
        "width": width, "height": height,
        "frames": frames,
        "seconds": round(time.time() - t0, 2),
        "out_dir": out_dir,
        "frames_info": results,
    }
    with open(os.path.join(out_dir, tag + "_summary.json"), "w") as f:
        json.dump(summary, f, indent=1)
    print(json.dumps(summary, indent=1))


def _cli_pre(a):
    width, height = _make_params_from_args(a)
    color = _load_png_rgb(a.color_lr)
    if color.shape[1] != a.width_lr or color.shape[0] != a.height_lr:
        raise SystemExit("color-lr PNG is %dx%d, expected %dx%d" % (
            color.shape[1], color.shape[0], a.width_lr, a.height_lr))
    depth = np.load(a.depth) if a.depth else None
    velocity = np.load(a.velocity) if a.velocity else None
    history = np.load(a.history) if a.history else None
    recurrent = np.load(a.recurrent) if a.recurrent else None
    params = MLSRParams(
        width, height, a.width_lr, a.height_lr,
        jitter=(a.jitter[0], a.jitter[1]),
        low_res_mv=not a.high_res_mv,
        depth_inverted=a.depth_inverted,
        colorspace=a.colorspace,
        reset=bool(a.reset),
        pre_exposure=a.pre_exposure,
    )
    res = pre_process(color, params, depth=depth, velocity=velocity,
                      history_color=history, recurrent=recurrent,
                      input_exposure=a.input_exposure, auto_exposure_value=a.auto_exposure_value,
                      keep_debug=True)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    np.savez_compressed(a.out, features=res.features, reprojected_color=res.reprojected_color,
                        exposure_value=np.float32(res.exposure_value),
                        upscaled_color=res.upscaled_color, history=res.history,
                        velocity=res.velocity, disocclusion=res.disocclusion)
    print(json.dumps({"out": a.out, "features_shape": list(res.features.shape),
                      "exposure_value": res.exposure_value}))


def _cli_post(a):
    width, height = _make_params_from_args(a)
    color = _load_png_rgb(a.color_lr)
    mo = np.load(a.model_output)
    if hasattr(mo, "files"):
        key = "output" if "output" in mo.files else mo.files[0]
        mo = mo[key]
    else:
        mo = np.asarray(mo)
    reproj = None
    if a.reprojected:
        z = np.load(a.reprojected)
        if hasattr(z, "files"):
            reproj = z["reprojected_color"] if "reprojected_color" in z.files else z[z.files[0]]
        else:
            reproj = np.asarray(z)
    if reproj is None:
        raise SystemExit("--reprojected is required (npy/npz from pre --out)")
    params = MLSRParams(
        width, height, a.width_lr, a.height_lr,
        jitter=(a.jitter[0], a.jitter[1]),
        low_res_mv=not a.high_res_mv,
        depth_inverted=a.depth_inverted,
        colorspace=a.colorspace,
        reset=bool(a.reset),
        rcas_enabled=bool(a.rcas),
        pre_exposure=a.pre_exposure,
    )
    post = post_process(mo, color, reproj, params, input_exposure=a.input_exposure,
                        auto_exposure_value=a.auto_exposure_value,
                        recurrent_dtype=a.recurrent_dtype, keep_debug=True)
    if a.out:
        _save_png_rgb(a.out, post.final_color)
    print(json.dumps({"out": a.out, "final_shape": list(post.final_color.shape),
                      "history_color_dtype": str(post.history_color.dtype),
                      "recurrent_dtype": str(post.recurrent.dtype),
                      "exposure_value": post.exposure_value,
                      "final_min": float(post.final_color.min()),
                      "final_max": float(post.final_color.max())}))


def _add_common_dims(ap):
    ap.add_argument("--width-lr", type=int, default=160)
    ap.add_argument("--height-lr", type=int, default=120)
    ap.add_argument("--width", type=int, default=None)
    ap.add_argument("--height", type=int, default=None)
    ap.add_argument("--scale", type=float, default=2.0)


def main(argv=None):
    ap = argparse.ArgumentParser(description="FSR4 4.0.2 pre/post NumPy reference")
    sub = ap.add_subparsers(dest="cmd")

    demo = sub.add_parser("demo", help="full pre -> model reference -> post demo with PNG output")
    _add_common_dims(demo)
    demo.add_argument("--out-dir", default="artifacts/npu/prepost")
    demo.add_argument("--tag", default=None)
    demo.add_argument("--frames", type=int, default=1)
    demo.add_argument("--shift", type=float, nargs=2, default=(0.0, 0.0),
                      help="per-frame LR pixel shift for temporal frames (content shift x y)")
    demo.add_argument("--no-velocity", action="store_true",
                      help="do not synthesise motion vectors for temporal frames (test ghosting)")
    demo.add_argument("--input-image", default=None, help="LR PNG instead of synthetic pattern")
    demo.add_argument("--colorspace", default="linear")
    demo.add_argument("--depth-mode", choices=["zeros", "ones"], default="zeros")
    demo.add_argument("--recurrent-dtype", choices=["fp16", "u8"], default="fp16")
    demo.set_defaults(func=_demo)

    pre = sub.add_parser("pre", help="run pre_process only; write features/reprojected npz")
    _add_common_dims(pre)
    pre.add_argument("--color-lr", required=True)
    pre.add_argument("--depth", default=None)
    pre.add_argument("--velocity", default=None)
    pre.add_argument("--history", default=None)
    pre.add_argument("--recurrent", default=None)
    pre.add_argument("--jitter", type=float, nargs=2, default=(0.0, 0.0))
    pre.add_argument("--reset", action="store_true")
    pre.add_argument("--high-res-mv", action="store_true")
    pre.add_argument("--depth-inverted", action="store_true")
    pre.add_argument("--colorspace", default="linear")
    pre.add_argument("--pre-exposure", type=float, default=1.0)
    pre.add_argument("--input-exposure", type=float, default=None)
    pre.add_argument("--auto-exposure-value", type=float, default=None)
    pre.add_argument("--out", required=True)
    pre.set_defaults(func=_cli_pre)

    post = sub.add_parser("post", help="run post_process on an 8ch model output; write PNG")
    _add_common_dims(post)
    post.add_argument("--color-lr", required=True)
    post.add_argument("--model-output", required=True, help="npy/npz with (H,W,8) or key 'output'")
    post.add_argument("--reprojected", required=True, help="npz from `pre --out` (or npy (H,W,3))")
    post.add_argument("--jitter", type=float, nargs=2, default=(0.0, 0.0))
    post.add_argument("--reset", action="store_true")
    post.add_argument("--rcas", action="store_true")
    post.add_argument("--high-res-mv", action="store_true")
    post.add_argument("--depth-inverted", action="store_true")
    post.add_argument("--colorspace", default="linear")
    post.add_argument("--pre-exposure", type=float, default=1.0)
    post.add_argument("--input-exposure", type=float, default=None)
    post.add_argument("--auto-exposure-value", type=float, default=None)
    post.add_argument("--recurrent-dtype", choices=["fp16", "u8"], default="fp16")
    post.add_argument("--out", default=None)
    post.set_defaults(func=_cli_post)

    a = ap.parse_args(argv)
    if not getattr(a, "cmd", None):
        ap.print_help()
        return 1
    a.func(a)
    return 0


if __name__ == "__main__":
    sys.exit(main())
