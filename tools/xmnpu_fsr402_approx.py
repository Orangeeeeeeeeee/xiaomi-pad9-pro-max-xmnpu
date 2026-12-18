#!/usr/bin/env python3
"""FSR4 4.0.2 (i8_balanced) stock f16 phase-convolution approximation analysis.

Offline-only. Builds exact references with tools/fsr4/fsr4_ref.py (verified
bit-exact against tools/fsr4/tests/*.npz), then evaluates the two f16 phase
approximations requested for task kc-fsr402-approx:

  primary  f32 accumulation per phase -> f16 phase output; f16 tile-sum tree
           (p00+p01)+(p10+p11); f32 epilogue + RNE int8 quantize; int8 weights
           dequantized to f16 as round_f16(w_i8 * w_scale).  This is what the
           stock f16 convSplitHW + tile_add_f16 + dense epilogue prototype does.
  f16acc   same as primary, except each phase conv accumulates products
           sequentially in f16 (pure f16 accumulation).
  f32sum   diagnostic ideal phase decomposition: f32 dequantized weights,
           f32 phase accumulation and f32 sum (no f16 phase rounding).
  f16epi   primary phases/tree, then epilogue arithmetic rounded to f16 before
           quantization (tests f16 epilogue sensitivity).

Special passes: 0 (stride2 f16->i8), 3/6 (stride2 i8->i8 grouped),
9/11 (FNB + CT2D skip i8->i8), 13 (CNB + CT2D i8->f16).
Remaining passes (1,2,4,5,7,8,10,12) are exact i8 body ops applied to the
upstream (possibly approximate) outputs.

Also reports:
  * isolated per-pass errors (approximate pass on exact inputs vs exact output)
  * per-pass chain propagation and final-output PSNR/max-abs/pixel-diff ratio
  * attribution: single approximate pass (others exact), and leave-one-out
    (all special approximate except one fixed) on the primary variant
  * wrong route for p0/p3/p6: each phase quantized independently to int8 at the
    final output scale (clamped), then summed dequantized + bias and requantized.

Usage:
  tools/mlvenv/bin/python tools/xmnpu_fsr402_approx.py \
     --out artifacts/xmnpu/fsr402_approx/approx_results.json
"""
import argparse
import json
import os
import sys
import time

import numpy as np

WS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FSR4 = os.path.join(WS, "tools", "fsr4")
sys.path.insert(0, FSR4)
import fsr4_ref as R  # noqa: E402

MODEL_PATH = os.path.join(FSR4, "model.json")
DEFAULT_OUT = os.path.join(WS, "artifacts", "xmnpu", "fsr402_approx", "approx_results.json")
DEFAULT_NPZS = [
    os.path.join(FSR4, "tests", "fsr4_ref_64x40_seed0.npz"),
    os.path.join(FSR4, "tests", "fsr4_ref_320x240_seed7.npz"),
]
SPECIAL_OPS = (
    "conv2d_k2s2b_fp16",
    "conv2d_k2s2b_quantized_output",
    "fasternet_block_ct2d_add",
    "convnext_block_ct2d",
)
SPECIAL_PASSES = (0, 3, 6, 9, 11, 13)
VARIANTS = ("primary", "f16acc", "f32sum", "f16epi")

DEFINITIONS = {
    "primary": (
        "phase conv f32 accumulation (dot2add-like channel-pair order) -> f16 phase output; "
        "f16 tree sum (p00+p01)+(p10+p11); f32 epilogue (in_scale, bias, skip, out_scale) and "
        "R.int8 RNE quantization; int8 weights dequantized as round_f16(w_i8*w_scale); "
        "p0 weights are raw f16 with C padded 7->16; p13 epilogue follows the reference two-step "
        "f16 rounding a16=f16(acc*scale), out=f16(a16+bias16)"
    ),
    "f16acc": (
        "same as primary except each phase conv accumulates products sequentially in f16 "
        "(round_f16(x*w) then round_f16(acc+product)); f16 tree sum; f32 epilogue"
    ),
    "f32sum": (
        "diagnostic ideal phase decomposition: f32 dequantized weights and f32 phase accumulation "
        "and f32 sum, f32 epilogue (p0 uses raw f16 weights; p13 still ends in f16 output); no f16 "
        "phase rounding; expected close to exact except summation order"
    ),
    "f16epi": (
        "primary phases/tree, then epilogue arithmetic rounded to f16 before quant: p0 "
        "v16=f16(s+bias16); p3/p6 v16=f16(f16(s*f16(in_scale))+bias16); p9/p11 "
        "v16=f16(f16(phase16*f16(fnb_scale))+bias16+f16(skip16*f16(skip_scale))); p13 "
        "a16=f16(phase16*f16(cnb_scale)), out=f16(a16+bias16)"
    ),
    "wrong_phase_independent_quant": (
        "p0/p3/p6 only: each phase's exact f32 dequantized output is quantized independently to "
        "int8 at the final per-channel output scale (clamped), then summed as dequantized codes, "
        "bias added, and requantized at the final output scale"
    ),
    "tree": "(p00+p01)+(p10+p11) where phase index maps to input offset (ky,kx) in {(0,0),(0,1),(1,0),(1,1)}",
    "peak_for_psnr": "peak = max(abs(exact_final_float32)) over the output tensor (signal range, not 1.0)",
}


# ---------------------------------------------------------------------------
# Basic helpers
# ---------------------------------------------------------------------------
def _f32(a):
    return np.asarray(a, dtype=np.float32)


def _f16(a):
    return np.asarray(a, dtype=np.float16)


def _tree_sum(ph, mode):
    if mode == "f32sum":
        return (ph[(0, 0)] + ph[(0, 1)]) + (ph[(1, 0)] + ph[(1, 1)])
    a = _f16(ph[(0, 0)] + ph[(0, 1)])
    b = _f16(ph[(1, 0)] + ph[(1, 1)])
    return _f16(a + b)


def _quant_halves(v, out_scale, scalars, cout):
    v32 = _f32(v)
    if out_scale is not None:
        s = float(out_scale)
        return R.rint_s8(v32 * np.float32(1.0 / s)), [s]
    s0 = float(scalars["quantOutputScale0"])
    s1 = float(scalars["quantOutputScale1"])
    half = cout // 2
    out = np.empty(v32.shape, dtype=np.int8)
    out[..., :half] = R.rint_s8(v32[..., :half] * np.float32(1.0 / s0))
    out[..., half:] = R.rint_s8(v32[..., half:] * np.float32(1.0 / s1))
    return out, [s0, s1]


def dequant_weight(w_i8, w_scale, mode):
    w32 = w_i8.astype(np.float32) * np.float32(w_scale)
    if mode == "f32sum":
        return w32
    return w32.astype(np.float16)


def f16_mm(x16, w16, mode):
    """(M,Cin) f16/f32 x (Cin,Cout) -> phase conv output.

    f32 accumulation in channel pairs (dot2add-like); f16acc uses sequential
    f16 multiply/add; f32sum keeps f32 output without f16 rounding.
    """
    x16 = np.asarray(x16)
    w16 = np.asarray(w16)
    M, Cin = x16.shape
    Cout = w16.shape[1]
    if mode == "f16acc":
        x = x16.astype(np.float16, copy=False)
        w = w16.astype(np.float16, copy=False)
        acc = np.zeros((M, Cout), dtype=np.float16)
        for c in range(Cin):
            p = x[:, c:c + 1] * w[c:c + 1, :]
            acc = acc + p
        return acc
    x32 = x16.astype(np.float32, copy=False)
    w32 = w16.astype(np.float32, copy=False)
    acc = np.zeros((M, Cout), dtype=np.float32)
    c = 0
    while c < Cin:
        p = x32[:, c:c + 1] * w32[c:c + 1, :]
        if c + 1 < Cin:
            p = p + x32[:, c + 1:c + 2] * w32[c + 1:c + 2, :]
            c += 2
        else:
            c += 1
        acc = acc + p
    if mode == "f32sum":
        return acc
    return acc.astype(np.float16)


def _skip_input_scale(p):
    for inp in p["inputs"]:
        if inp.get("role") == "skip":
            return float(inp["scale"])
    raise AssertionError("pass %d has no skip input" % p["pass_index"])


def _exact_inputs(p, x, exact_results):
    ins = []
    for inp in p["inputs"]:
        prod = inp.get("producer")
        ins.append(x if prod is None else exact_results[prod])
    return ins


# ---------------------------------------------------------------------------
# Approximate special-pass implementations
# ---------------------------------------------------------------------------
def approx_p0(x, p, base, mode):
    l = p["layers"][0]
    out_scale = float(l["out_scale"])
    w = R.load_conv_weight(l["weights"], base)  # f16 (16,2,2,7)
    b = R.load_bias(l, base).astype(np.float32)
    H, Wd, _ = x.shape
    Ho, Wo = H // 2, Wd // 2
    x16 = np.zeros((H, Wd, 16), dtype=np.float16)
    x16[..., :7] = x.astype(np.float16)
    w16 = np.zeros((16, 2, 2, 16), dtype=np.float16)
    if mode == "f32sum":
        w16 = w16.astype(np.float32)
        w16[:, :, :, :7] = _f32(w)
    else:
        w16[:, :, :, :7] = w.astype(np.float16)
    ph = {}
    for ky in range(2):
        for kx in range(2):
            xs = x16[ky::2, kx::2, :].reshape(-1, 16)
            wmat = w16[:, ky, kx, :].T  # (16,16)
            ph[(ky, kx)] = f16_mm(xs, wmat, mode).reshape(Ho, Wo, 16)
    s = _tree_sum(ph, mode)
    inv = np.float32(1.0 / out_scale)
    if mode == "f32sum":
        v = (_f32(s) + b[None, None, :]) * inv
        return R.rint_s8(v), [out_scale]
    if mode == "f16epi":
        v16 = _f16(_f16(s) + b.astype(np.float16)[None, None, :])
        return R.rint_s8(_f32(v16) * inv), [out_scale]
    v = (_f32(s) + b[None, None, :]) * inv
    return R.rint_s8(v), [out_scale]


def approx_stride2_i8(x, p, base, mode):
    l = p["layers"][0]
    w_i8 = R.load_conv_weight(l["weights"], base)  # (Cout,2,2,Cin)
    w = dequant_weight(w_i8, l["weights"]["scale"], mode)
    b = R.load_bias(l, base).astype(np.float32)
    x16 = x.astype(np.float16)
    H, Wd, Cin = x.shape
    Ho, Wo = H // 2, Wd // 2
    Cout = w_i8.shape[0]
    in_scale = np.float32(l["in_scale"])
    ph = {}
    for ky in range(2):
        for kx in range(2):
            xs = x16[ky::2, kx::2, :].reshape(-1, Cin)
            wmat = w[:, ky, kx, :].T  # (Cin,Cout)
            ph[(ky, kx)] = f16_mm(xs, wmat, mode).reshape(Ho, Wo, Cout)
    s = _tree_sum(ph, mode)
    if mode == "f32sum":
        v = _f32(s) * in_scale + b[None, None, :]
        return _quant_halves(v, l.get("out_scale"), p["scalars"], Cout)
    if mode == "f16epi":
        tmp = _f16(_f16(s) * np.float16(in_scale))
        v16 = _f16(tmp + b.astype(np.float16)[None, None, :])
        return _quant_halves(_f32(v16), l.get("out_scale"), p["scalars"], Cout)
    v = _f32(s) * in_scale + b[None, None, :]
    return _quant_halves(v, l.get("out_scale"), p["scalars"], Cout)


def _ct2d_phases(q_in, w, mode):
    """q_in: (H,W,Cin) int8; w: (Cout,2,2,Cin) f16/f32. Returns (2H,2W,Cout)."""
    H, Wd, Cin = q_in.shape
    Cout = w.shape[0]
    x16 = q_in.astype(np.float16).reshape(-1, Cin)
    out_dtype = np.float32 if mode == "f32sum" else np.float16
    out_arr = np.empty((2 * H, 2 * Wd, Cout), dtype=out_dtype)
    for py in range(2):
        for px in range(2):
            wmat = w[:, py, px, :].T  # (Cin,Cout)
            ph = f16_mm(x16, wmat, mode).reshape(H, Wd, Cout)
            out_arr[py::2, px::2, :] = ph
    return out_arr


def approx_fnb_ct2d(p, ins, base, mode):
    layers = p["layers"]
    scalars = p["scalars"]
    v_fnb, nf, half = R._fnb_body(ins[0], layers[:3], scalars, base)
    q_fnb, _ = R._quant_grouped_or_single(v_fnb, layers[2], scalars, nf // 2, None)
    l3 = layers[3]
    w_i8 = R.load_ct2d_weight(l3["weights"], base)  # (Cout,2,2,Cin)
    w = dequant_weight(w_i8, l3["weights"]["scale"], mode)
    b = R.load_bias(l3, base).astype(np.float32)
    out_arr = _ct2d_phases(q_fnb, w, mode)
    skip = ins[1] if len(ins) > 1 else None
    if skip is None:
        raise AssertionError("p%d requires skip input" % p["pass_index"])
    skip_scale = np.float32(_skip_input_scale(p))
    fnb_scale = layers[2].get("out_scale")
    if fnb_scale is None:
        fnb_scale = scalars["fnbOutputScale"]
    fnb_scale = np.float32(fnb_scale)
    Cout = w_i8.shape[0]
    if mode == "f32sum":
        v = _f32(out_arr) * fnb_scale + b[None, None, :] + _f32(skip) * skip_scale
        return _quant_halves(v, l3.get("out_scale"), scalars, Cout)
    if mode == "f16epi":
        tmp = _f16(_f16(out_arr) * np.float16(fnb_scale))
        tmp = _f16(tmp + b.astype(np.float16)[None, None, :])
        tmp = _f16(tmp + _f16(_f16(skip) * np.float16(skip_scale)))
        return _quant_halves(_f32(tmp), l3.get("out_scale"), scalars, Cout)
    v = _f32(out_arr) * fnb_scale + b[None, None, :] + _f32(skip) * skip_scale
    return _quant_halves(v, l3.get("out_scale"), scalars, Cout)


def approx_cnb_ct2d(p, ins, base, mode):
    layers = p["layers"]
    scalars = p["scalars"]
    q3 = R.run_cnb(ins[0], layers[:3], base)
    l3 = layers[3]
    w_i8 = R.load_ct2d_weight(l3["weights"], base)
    w = dequant_weight(w_i8, l3["weights"]["scale"], mode)
    b = R.load_bias(l3, base).astype(np.float32)
    b16 = b.astype(np.float16)
    out_arr = _ct2d_phases(q3, w, mode)
    cnb_scale = np.float32(scalars["cnbOutputScale"])
    if mode == "f32sum":
        a16 = (_f32(out_arr) * cnb_scale).astype(np.float16)
        return (a16 + b16[None, None, :]).astype(np.float16), None
    if mode == "f16epi":
        a16 = _f16(_f16(out_arr) * np.float16(cnb_scale))
        return _f16(a16 + b16[None, None, :]), None
    a16 = (_f32(out_arr) * cnb_scale).astype(np.float16)
    return (a16 + b16[None, None, :]).astype(np.float16), None


def approx_pass(p, ins, base, variant):
    op = p["op"]
    if op == "conv2d_k2s2b_fp16":
        return approx_p0(ins[0], p, base, variant)
    if op == "conv2d_k2s2b_quantized_output":
        return approx_stride2_i8(ins[0], p, base, variant)
    if op == "fasternet_block_ct2d_add":
        return approx_fnb_ct2d(p, ins, base, variant)
    if op == "convnext_block_ct2d":
        return approx_cnb_ct2d(p, ins, base, variant)
    raise AssertionError("not a special pass: %s" % op)


def exact_pass(p, ins, base):
    op = p["op"]
    layers = p["layers"]
    scalars = p.get("scalars", {})
    if op == "conv2d_k2s2b_fp16":
        return R.run_p0(ins[0], layers[0], base), [float(p["output"]["scale"])]
    if op == "convnext_block":
        return R.run_cnb(ins[0], layers, base), [float(layers[-1]["out_scale"])]
    if op == "conv2d_k2s2b_quantized_output":
        return R.run_fusedconv(ins[0], layers[0], scalars, base)
    if op == "fasternet_block":
        return R.run_fnb(ins[0], layers, scalars, base)
    if op == "fasternet_block_ct2d_add":
        return R.run_fnb_ct2d(
            ins[0], ins[1] if len(ins) > 1 else None, layers, scalars, p["inputs"], base
        )
    if op == "convnext_block_ct2d":
        return R.run_cnb_ct2d(ins[0], layers, scalars, base)
    raise AssertionError("unknown pass op %r" % (op,))


# ---------------------------------------------------------------------------
# Wrong route: per-phase independent int8 quantization
# ---------------------------------------------------------------------------
def wrong_phase_quant(p, ins, base):
    """Only p0/p3/p6. Returns int8 output from phase-wise separate quantize."""
    idx = p["pass_index"]
    if idx not in (0, 3, 6):
        raise AssertionError("wrong route only defined for p0/p3/p6")
    l = p["layers"][0]
    H, Wd, _ = ins[0].shape
    Ho, Wo = H // 2, Wd // 2
    if idx == 0:
        w = R.load_conv_weight(l["weights"], base)  # f16 OHWI cin=7
        x = ins[0].astype(np.float16)
        ph = {}
        for ky in range(2):
            for kx in range(2):
                # f32 pair accumulation without bias
                xs = x[ky::2, kx::2, :].reshape(-1, 7)
                wm = w[:, ky, kx, :].T  # (7,16) f16 -> f32
                acc = np.zeros((Ho * Wo, 16), dtype=np.float32)
                x32 = xs.astype(np.float32)
                w32 = wm.astype(np.float32)
                c = 0
                while c < 7:
                    p1 = x32[:, c:c + 1] * w32[c:c + 1, :]
                    if c + 1 < 7:
                        p1 = p1 + x32[:, c + 1:c + 2] * w32[c + 1:c + 2, :]
                        c += 2
                    else:
                        c += 1
                    acc = acc + p1
                ph[(ky, kx)] = acc.reshape(Ho, Wo, 16)
        out_scale = float(l["out_scale"])
        inv = np.float32(1.0 / out_scale)
        b = R.load_bias(l, base).astype(np.float32)
        sum_q = np.zeros((Ho, Wo, 16), dtype=np.float32)
        for k in ph:
            q = R.rint_s8(ph[k] * inv)
            sum_q += q.astype(np.float32) * np.float32(out_scale)
        fin = R.rint_s8((sum_q + b[None, None, :]) * inv)
        return fin, [out_scale]
    # p3/p6 int8 stride2
    x = ins[0]
    Cin = x.shape[2]
    w_i8 = R.load_conv_weight(l["weights"], base)  # (Cout,2,2,Cin)
    w_scale = np.float32(l["weights"]["scale"])
    in_scale = np.float32(l["in_scale"])
    b = R.load_bias(l, base).astype(np.float32)
    x32 = x.astype(np.int32).reshape(H, Wd, Cin)
    out_scales = None
    if l.get("out_scale") is not None:
        s0 = s1 = float(l["out_scale"])
        out_scales = [s0]
    else:
        s0 = float(p["scalars"]["quantOutputScale0"])
        s1 = float(p["scalars"]["quantOutputScale1"])
        out_scales = [s0, s1]
    Cout = w_i8.shape[0]
    # exact per-phase int32 code * in_scale*w_scale -> f32 phase value
    sum_q = np.zeros((Ho, Wo, Cout), dtype=np.float32)
    for ky in range(2):
        for kx in range(2):
            xs = x[ky::2, kx::2, :].reshape(-1, Cin).astype(np.int32)
            wm = w_i8[:, ky, kx, :].T.astype(np.int32)  # (Cin,Cout)
            acc = xs @ wm  # int32
            phv = (acc.astype(np.float32) * w_scale) * in_scale
            phv = phv.reshape(Ho, Wo, Cout)
            q = np.empty_like(phv, dtype=np.int8)
            half = Cout // 2
            if l.get("out_scale") is not None:
                q[:, :, :] = R.rint_s8(phv * np.float32(1.0 / s0))
                sum_q += q.astype(np.float32) * np.float32(s0)
            else:
                q[:, :, :half] = R.rint_s8(phv[:, :, :half] * np.float32(1.0 / s0))
                q[:, :, half:] = R.rint_s8(phv[:, :, half:] * np.float32(1.0 / s1))
                sum_q[:, :, :half] += q[:, :, :half].astype(np.float32) * np.float32(s0)
                sum_q[:, :, half:] += q[:, :, half:].astype(np.float32) * np.float32(s1)
    v = sum_q + b[None, None, :]
    out = np.empty((Ho, Wo, Cout), dtype=np.int8)
    half = Cout // 2
    if l.get("out_scale") is not None:
        out[:, :, :] = R.rint_s8(v * np.float32(1.0 / s0))
    else:
        out[:, :, :half] = R.rint_s8(v[:, :, :half] * np.float32(1.0 / s0))
        out[:, :, half:] = R.rint_s8(v[:, :, half:] * np.float32(1.0 / s1))
    return out, out_scales


# ---------------------------------------------------------------------------
# Chain runners
# ---------------------------------------------------------------------------
def run_chain(model, base, x, variant="primary", selector=None):
    """selector(pass_index) -> bool: use approximation on that special pass."""
    results = {}
    scales = {}
    for p in model["passes"]:
        i = p["pass_index"]
        ins = []
        for inp in p["inputs"]:
            prod = inp.get("producer")
            ins.append(x if prod is None else results[prod])
        if p["op"] in SPECIAL_OPS and (selector is None or selector(i)):
            out, sc = approx_pass(p, ins, base, variant)
        else:
            out, sc = exact_pass(p, ins, base)
        results[i] = out
        scales[i] = sc
    return results, scales


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def _dequant_scales(scale_list, C):
    if not scale_list:
        return None
    if len(scale_list) == 1:
        return np.full((C,), np.float32(scale_list[0]), dtype=np.float32)
    half = C // 2
    arr = np.empty((C,), dtype=np.float32)
    arr[:half] = np.float32(scale_list[0])
    arr[half:] = np.float32(scale_list[1])
    return arr


def metrics_int8(got, ref, scales=None, compact=False):
    if got.shape != ref.shape:
        raise AssertionError("shape mismatch %r vs %r" % (got.shape, ref.shape))
    d = got.astype(np.int32) - ref.astype(np.int32)
    nz = d != 0
    m = {
        "dtype": "int8",
        "elements": int(got.size),
        "mismatch": int(nz.sum()),
        "mismatch_pct": float(100.0 * nz.mean()),
        "max_abs_lsb": int(np.abs(d).max()) if d.size else 0,
    }
    if not compact:
        m["mae_lsb"] = float(np.abs(d).mean())
        if got.ndim == 3:
            px = nz.any(axis=2)
            m["pixel_total"] = int(px.size)
            m["pixel_mismatch"] = int(px.sum())
            m["pixel_mismatch_pct"] = float(100.0 * px.mean())
        if scales:
            sc = _dequant_scales(scales, got.shape[-1])
            deq = np.abs(d.astype(np.float32)) * sc[None, None, :]
            m["dequant_max_abs"] = float(deq.max())
            m["dequant_mae"] = float(deq.mean())
    return m


def metrics_f16(got, ref, peak=None, compact=False):
    g = got.astype(np.float32)
    r = ref.astype(np.float32)
    d = g - r
    ad = np.abs(d)
    m = {
        "dtype": "float16",
        "elements": int(got.size),
        "value_mismatch": int((d != 0).sum()),
        "value_mismatch_pct": float(100.0 * (d != 0).mean()),
    }
    if got.dtype == np.float16 and ref.dtype == np.float16:
        bm = (got.view(np.uint16) != ref.view(np.uint16))
        m["bit_mismatch"] = int(bm.sum())
        m["bit_mismatch_pct"] = float(100.0 * bm.mean())
    if not compact:
        if peak is None:
            peak = float(np.max(np.abs(r))) if r.size else 1.0
            if peak == 0:
                peak = 1.0
        m["max_abs"] = float(ad.max()) if ad.size else 0.0
        m["mae"] = float(ad.mean())
        rmse = float(np.sqrt(np.mean(d.astype(np.float64) ** 2)))
        m["rmse"] = rmse
        m["peak"] = peak
        if rmse > 0:
            m["psnr_db"] = float(20.0 * np.log10(peak / rmse))
        else:
            m["psnr_db"] = None
            m["exact"] = True
        if got.ndim == 3:
            px = (d != 0).any(axis=2)
            m["pixel_total"] = int(px.size)
            m["pixel_mismatch"] = int(px.sum())
            m["pixel_mismatch_pct"] = float(100.0 * px.mean())
            if "bit_mismatch" in m:
                pxb = (got.view(np.uint16) != ref.view(np.uint16)).any(axis=2)
                m["pixel_bit_mismatch"] = int(pxb.sum())
                m["pixel_bit_mismatch_pct"] = float(100.0 * pxb.mean())
    return m


def pass_metrics(got, ref, scales=None):
    if got.dtype == np.float16 or ref.dtype == np.float16:
        return metrics_f16(got, ref, peak=None, compact=True)
    return metrics_int8(got, ref, scales=scales, compact=True)


# ---------------------------------------------------------------------------
# Verification and per-size evaluation
# ---------------------------------------------------------------------------
def verify_exact(model, base, z, x):
    res, sc, _ = R.run_model(model, base, x, verbose=False)
    checks = []
    for i in range(len(model["passes"])):
        got = res[i]
        ref = z["pass%02d" % i]
        if got.dtype == np.float16 or ref.dtype == np.float16:
            ok = bool(got.shape == ref.shape and np.array_equal(got.view(np.uint16), ref.view(np.uint16)))
        else:
            ok = bool(got.shape == ref.shape and np.array_equal(got, ref))
        skey = "pass%02d_scales" % i
        sc_ok = None
        if skey in z and sc.get(i) is not None:
            sc_ok = bool(np.array_equal(
                np.asarray(sc[i], dtype=np.float32), z[skey].astype(np.float32)))
        checks.append({"pass": i, "dtype": "float16" if got.dtype == np.float16 else "int8",
                       "bit_exact": ok, "scales_match_npz": sc_ok})
    return {
        "all_bits_exact": all(c["bit_exact"] for c in checks),
        "all_available_scales_match": all(c["scales_match_npz"] is not False for c in checks),
        "passes": checks,
    }, res, sc


def evaluate_size(model, base, npz_path, verbose=True):
    z = np.load(npz_path)
    x = z["input"].astype(np.float16)
    H, Wd = x.shape[0], x.shape[1]
    size_key = "%dx%d" % (Wd, H)
    t0 = time.time()
    exact_ver, exact_res, exact_sc = verify_exact(model, base, z, x)
    if not exact_ver["all_bits_exact"]:
        raise AssertionError("exact reference mismatch vs %s: %r" % (npz_path, exact_ver))
    rec = {
        "npz": os.path.relpath(npz_path, WS),
        "input_whc": [int(Wd), int(H), int(x.shape[2])],
        "exact_verification": exact_ver,
        "exact_final_peak": float(np.max(np.abs(exact_res[13].astype(np.float32)))),
        "passes": {},
        "chain": {},
        "wrong_route": {},
    }
    # ---- isolated per-pass errors on exact inputs ----
    for idx in SPECIAL_PASSES:
        p = model["passes"][idx]
        ins = _exact_inputs(p, x, exact_res)
        ref = exact_res[idx]
        row = {}
        for v in VARIANTS:
            out, sc = approx_pass(p, ins, base, v)
            if out.dtype == np.float16:
                row[v] = metrics_f16(out, ref, peak=None)
            else:
                row[v] = metrics_int8(out, ref, scales=sc)
        if idx in (0, 3, 6):
            wout, wsc = wrong_phase_quant(p, ins, base)
            row["wrong_phase_independent_quant"] = metrics_int8(wout, ref, scales=wsc)
        rec["passes"]["p%02d" % idx] = row
        if verbose:
            print("  isolated p%02d done" % idx)
    # ---- chain variants ----
    exact_final = exact_res[13]
    peak = rec["exact_final_peak"]
    chain_variants = {}
    for v in VARIANTS:
        res, sc = run_chain(model, base, x, variant=v)
        per_pass = {}
        for i in range(14):
            if res[i].dtype == np.float16:
                per_pass["p%02d" % i] = metrics_f16(res[i], exact_res[i], peak=None, compact=True)
            else:
                per_pass["p%02d" % i] = metrics_int8(res[i], exact_res[i], scales=sc.get(i), compact=True)
        final_metrics = metrics_f16(res[13], exact_final, peak=peak)
        chain_variants[v] = {
            "passes": per_pass,
            "final": final_metrics,
        }
        if verbose:
            fm = final_metrics
            print("  chain %-8s final mismatch=%.2f%% maxabs=%.5g psnr=%s" % (
                v, fm["value_mismatch_pct"], fm["max_abs"], fm["psnr_db"]))
        if v == "primary":
            primary_res = res
    # ---- attribution on primary ----
    attribution = {"single_pass_final": {}, "leave_one_out_final": {}}
    for s in SPECIAL_PASSES:
        res, sc = run_chain(model, base, x, variant="primary",
                            selector=lambda i, s=s: i == s)
        fm = metrics_f16(res[13], exact_final, peak=peak)
        attribution["single_pass_final"]["p%02d" % s] = fm
        if verbose:
            print("  attribution single p%02d final mismatch=%.2f%% psnr=%s" % (
                s, fm["value_mismatch_pct"], fm["psnr_db"]))
    for s in SPECIAL_PASSES:
        res, sc = run_chain(model, base, x, variant="primary",
                            selector=lambda i, s=s: (i != s))
        fm = metrics_f16(res[13], exact_final, peak=peak)
        attribution["leave_one_out_final"]["p%02d_exact" % s] = fm
        if verbose:
            print("  attribution loo p%02d exact final mismatch=%.2f%% psnr=%s" % (
                s, fm["value_mismatch_pct"], fm["psnr_db"]))
    chain_variants["primary"]["attribution"] = attribution
    # ---- wrong route isolated (already in passes) and chain wrong route p0/p3/p6? ----
    for idx in (0, 3, 6):
        p = model["passes"][idx]
        ins = _exact_inputs(p, x, exact_res)
        wout, wsc = wrong_phase_quant(p, ins, base)
        rec["wrong_route"]["p%02d" % idx] = metrics_int8(wout, exact_res[idx], scales=wsc)
    rec["chain"] = chain_variants
    rec["elapsed_s"] = round(time.time() - t0, 2)
    return size_key, rec


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default=MODEL_PATH)
    ap.add_argument("--base", default=FSR4)
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--npz", action="append", default=None)
    ap.add_argument("--sizes", default=None,
                    help="optional comma sizes subset, e.g. 64x40,320x240")
    args = ap.parse_args(argv)
    model = json.load(open(args.model))
    npzs = args.npz if args.npz else DEFAULT_NPZS
    results = {
        "schema": "xmnpu-fsr402-approx/1",
        "model": os.path.relpath(args.model, WS),
        "definitions": DEFINITIONS,
        "sizes": {},
    }
    want = None
    if args.sizes:
        want = set(s.strip() for s in args.sizes.split(",") if s.strip())
    for path in npzs:
        z = np.load(path)
        x = z["input"]
        sk = "%dx%d" % (x.shape[1], x.shape[0])
        if want and sk not in want:
            continue
        print("evaluating", sk, path, flush=True)
        key, rec = evaluate_size(model, args.base, path)
        results["sizes"][key] = rec
        print("done", key, "in", rec["elapsed_s"], "s", flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(results, f, indent=1, ensure_ascii=False)
    print("wrote", args.out, os.path.getsize(args.out), "bytes")
    # human summary
    for sk, rec in results["sizes"].items():
        print("== size", sk, "==")
        for idx in SPECIAL_PASSES:
            row = rec["passes"]["p%02d" % idx]
            print(" isolated p%02d:" % idx, " | ".join(
                "%s mism=%s max=%s%s" % (
                    v, row[v].get("mismatch", row[v].get("value_mismatch")),
                    row[v].get("max_abs_lsb", row[v].get("max_abs")),
                    (" psnr=%.2f" % row[v]["psnr_db"]) if row[v].get("psnr_db") is not None else "")
                for v in row))
        for v in VARIANTS:
            f = rec["chain"][v]["final"]
            print(" chain %-8s value_mism=%.2f%% bit_mism=%.2f%% max=%.5g mae=%.5g psnr=%s" % (
                v, f["value_mismatch_pct"], f.get("bit_mismatch_pct", 0.0),
                f["max_abs"], f["mae"], f.get("psnr_db")))
        att = rec["chain"]["primary"]["attribution"]
        print(" attribution single final value_mism%:", {
            k: round(v["value_mismatch_pct"], 2) for k, v in att["single_pass_final"].items()})
        print(" attribution loo final value_mism%:", {
            k: round(v["value_mismatch_pct"], 2) for k, v in att["leave_one_out_final"].items()})
        print(" wrong route:", {
            k: round(v["mismatch_pct"], 2) for k, v in rec["wrong_route"].items()})
    return 0


if __name__ == "__main__":
    sys.exit(main())
