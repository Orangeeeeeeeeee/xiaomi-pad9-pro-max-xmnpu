#!/usr/bin/env python3
"""NumPy reference forward for the FidelityFX FSR4 4.0.2 fp8_no_scale model.

The model is the SDK 2.0.0 ``fsr4_model_v07_fp8_no_scale`` ML2Code shader
(14 main passes, 1920x1080 native).  It is a pure FP8 E4M3FN network:

* every weight / activation tensor carries no per-tensor or per-channel
  scale -- all scalar arguments of the ML2Code operator calls are 1.0 and
  every activation ``quantizationScale_*`` is 1.0;
* pass 0 consumes FP16 input + FP16 weights with FP32 accumulation and
  saturates its FP32 accumulator into E4M3FN (``CopySat``);
* passes 1..12 consume and produce E4M3FN activations (weights are raw
  E4M3FN bytes), accumulate in FP32 and convert every activation back to
  E4M3FN with saturating round-to-nearest-even (``CopySat``);
* pass 13 (CNB_CT2D) ends with FP32->FP16 conversion (no FP8 output).

This module is independent of ``fsr4_ref.py`` (the int8 reference): it uses
the parser in ``parse_hlsl_fp8.py`` for tensor offsets/shapes/layouts and
``xmnpu_fp8_decode.py`` for the E4M3FN code table.  Arithmetic uses float32
with sequential channel accumulation (WMMA internal reduction order may
differ by ~1 ulp, which is immaterial for FP8 output rounding).

CLI:
    python tools/fsr4/fsr4_ref_fp8.py --preset balanced --w 64 --h 40 --seed 0 \
        --out /tmp/fp8_ref.npz
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
TOOLS = HERE.parent
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import xmnpu_fp8_decode as F8  # noqa: E402
import parse_hlsl_fp8 as P  # noqa: E402

# Native logical size of the HLSL model
NATIVE_W, NATIVE_H = 1920, 1080
# FP8 E4M3FN positive finite values / codes (0x00..0x7e); 0x7f is NaN.
_TABLE = np.asarray(F8.fp8_table("e4m3fn"), dtype=np.float32)
_POS_CODES = np.arange(0x00, 0x7F, dtype=np.uint8)
_POS_VALS = _TABLE[_POS_CODES].astype(np.float32)
_FP8_MAX = np.float32(_POS_VALS[-1])  # 448.0


def encode_fp8(x) -> np.ndarray:
    """Vectorised f32 -> E4M3FN with saturation and round-to-nearest-even.

    Mirrors the arithmetic of ``xmnpu_fp8_decode.fp8_encode`` but clamps
    out-of-range magnitudes to the finite maximum (0x7e / 448.0), as the
    hardware ``CopySat`` conversion does.
    """
    x = np.asarray(x, dtype=np.float32)
    sign = np.signbit(x)
    ax = np.abs(x)
    nan = np.isnan(ax)
    ax = np.minimum(ax, _FP8_MAX, dtype=np.float32)
    # index of first value >= ax
    idx = np.searchsorted(_POS_VALS, ax, side="left")
    n = len(_POS_VALS)
    i0 = np.clip(idx - 1, 0, n - 1)
    i1 = np.clip(idx, 0, n - 1)
    d0 = ax - _POS_VALS[i0]
    d1 = _POS_VALS[i1] - ax
    choose = np.where(
        d1 < d0,
        i1,
        np.where(d0 < d1, i0, np.where((i0 & 1) == 0, i0, i1)),
    )
    codes = choose.astype(np.uint8) | (sign.astype(np.uint8) << 7)
    if nan.any():
        codes = np.where(nan, np.uint8(0x7F), codes)
    return codes


def decode_fp8(codes) -> np.ndarray:
    return _TABLE[np.asarray(codes, dtype=np.uint8)]


def quantize_fp8(x) -> np.ndarray:
    """Round an f32 tensor to the E4M3FN grid (returns float32 values)."""
    return _TABLE[encode_fp8(x)]


# ---------------------------------------------------------------------------
# Weight / bias loading from the SDK initializers.bin
# ---------------------------------------------------------------------------
def _load_tensor(meta, init_buf, cache):
    key = (meta["name"], meta["offset"], tuple(meta["logical"])
           if not isinstance(meta["logical"], int) else meta["logical"])
    if key in cache:
        return cache[key]
    arr = P.extract_tensor(meta, init_buf)
    if meta["dtype"] == "fp8":
        arr = decode_fp8(arr)
    elif meta["dtype"] in ("f16", "f32"):
        arr = arr.astype(np.float32)
    cache[key] = arr
    return arr


def load_weights(preset: str = "balanced", parsed: dict | None = None):
    """Return (parsed_model, init_bytes, weight_cache)."""
    model = parsed or P.parse_file()
    init_buf = P.load_initializers(preset)
    cache = {}
    return model, init_buf, cache


# ---------------------------------------------------------------------------
# Operator implementations
# ---------------------------------------------------------------------------
def conv2d_f32(x, w, b, stride=1, pad=0, bias_first=True):
    """NHWC f32 conv; w is [kx, ky, cin, cout] as declared by HWNC tensors.

    Accumulation is float32; channels are summed sequentially.
    """
    h, wd, cin = x.shape
    kx_n, ky_n, cin_w, cout = w.shape
    assert cin == cin_w, (x.shape, w.shape)
    if pad:
        xp = np.pad(x, ((pad, pad), (pad, pad), (0, 0)))
    else:
        xp = x
    hout = (h + 2 * pad - ky_n) // stride + 1
    wout = (wd + 2 * pad - kx_n) // stride + 1
    if bias_first:
        acc = np.broadcast_to(b.astype(np.float32), (hout, wout, cout)).copy()
    else:
        acc = np.zeros((hout, wout, cout), dtype=np.float32)
    for ky in range(ky_n):
        ysl = slice(ky, ky + stride * hout, stride)
        for kx in range(kx_n):
            xsl = slice(kx, kx + stride * wout, stride)
            patch = xp[ysl, xsl, :]
            wk = w[kx, ky]  # (cin, cout)
            for c in range(cin):
                acc += patch[:, :, c:c + 1] * wk[c][None, None, :]
    if not bias_first:
        acc += b.astype(np.float32)[None, None, :]
    return acc


def conv2d_transpose_f32(x, w, bias=None, bias_first=False):
    """2x2 stride-2 transposed conv.

    w is [kx, ky, cout, cin] (HWCN declaration order);
    out[2y+ky, 2x+kx, f] = sum_c x[y,x,c] * w[kx,ky,f,c] (+ bias).
    """
    h, wd, cin = x.shape
    kx_n, ky_n, cout, cin_w = w.shape
    assert kx_n == 2 and ky_n == 2 and cin == cin_w, (x.shape, w.shape)
    out = np.zeros((h * 2, wd * 2, cout), dtype=np.float32)
    for ky in range(2):
        for kx in range(2):
            acc = np.zeros((h, wd, cout), dtype=np.float32)
            if bias_first and bias is not None:
                acc[:] = bias.astype(np.float32)
            wk = w[kx, ky]  # (cout, cin)
            for c in range(cin):
                acc += x[:, :, c:c + 1] * wk[:, c][None, None, :]
            if (not bias_first) and bias is not None and kx == 0 and ky == 0:
                # bias is added once per output pixel below
                pass
            out[ky::2, kx::2, :] = acc
    if bias is not None and not bias_first:
        out += bias.astype(np.float32)[None, None, :]
    return out


def _convnext_block(x, weights, biases, init_buf, cache):
    """ConvNextBlock: dense 3x3 pad1 -> expand 1x1 + ReLU -> contract 1x1 + residual.

    The HLSL name says "conv_dw" but the tensor is a dense [3,3,16,16]
    convolution (no groups); see ConvNextBlock.hlsli.  Every intermediate
    result is saturated to E4M3FN (CopySat), and the residual is the raw
    input activation (already on the E4M3FN grid as float32).
    """
    w0 = _load_tensor(weights[0], init_buf, cache)
    b0 = _load_tensor(biases[0], init_buf, cache)
    w1 = _load_tensor(weights[1], init_buf, cache)
    b1 = _load_tensor(biases[1], init_buf, cache)
    w2 = _load_tensor(weights[2], init_buf, cache)
    b2 = _load_tensor(biases[2], init_buf, cache)
    q0 = quantize_fp8(conv2d_f32(x, w0, b0, stride=1, pad=1, bias_first=True))
    e = conv2d_f32(q0, w1, b1, stride=1, pad=0, bias_first=True)
    np.maximum(e, np.float32(0.0), out=e)
    q1 = quantize_fp8(e)
    c = conv2d_f32(q1, w2, b2, stride=1, pad=0, bias_first=True)
    c += x
    return quantize_fp8(c)


def _fasternet_body(x, nf, weights, biases, init_buf, cache):
    """FasterNetBlock body (partial conv + copy path + expand + contract).

    Returns the FP8-quantized output tensor (nf channels).

    Layout semantics verified against FasterNetBlock.hlsli:
      nf=32: partial 3x3 dense 16->16 on input ch0..15, copy input ch16..31,
             expand 32->64, ReLU, contract 64->32, residual = raw input;
      nf=64: partial 3x3 grouped 2x(16->16) on input ch0..15 / 16..31,
             copy input ch32..63, expand 64->128, ReLU, contract 128->64,
             residual = raw input.
    """
    assert nf in (32, 64), nf
    w0 = _load_tensor(weights[0], init_buf, cache)
    b0 = _load_tensor(biases[0], init_buf, cache)
    w1 = _load_tensor(weights[1], init_buf, cache)
    b1 = _load_tensor(biases[1], init_buf, cache)
    w2 = _load_tensor(weights[2], init_buf, cache)
    b2 = _load_tensor(biases[2], init_buf, cache)
    half = nf // 2
    ng = half // 16
    parts = []
    for g in range(ng):
        xg = x[:, :, g * 16:(g + 1) * 16]
        wg = w0[:, :, :, g * 16:(g + 1) * 16]  # (kx,ky,16,16)
        bg = b0[g * 16:(g + 1) * 16]
        parts.append(conv2d_f32(xg, wg, bg, stride=1, pad=1, bias_first=True))
    partial = quantize_fp8(np.concatenate(parts, axis=2))
    mid = np.concatenate([partial, x[:, :, half:]], axis=2)
    e = conv2d_f32(mid, w1, b1, stride=1, pad=0, bias_first=True)
    np.maximum(e, np.float32(0.0), out=e)
    q1 = quantize_fp8(e)
    c = conv2d_f32(q1, w2, b2, stride=1, pad=0, bias_first=True)
    c += x
    return quantize_fp8(c)


def _transpose_conv_fp8(x, w3, b3, init_buf, cache):
    w = _load_tensor(w3, init_buf, cache)
    b = _load_tensor(b3, init_buf, cache)
    return conv2d_transpose_f32(x, w, bias=b, bias_first=True)


def run_model(preset="balanced", x_fp16=None, parsed=None, init_buf=None,
              verbose=True):
    """Run the 14-pass fp8_no_scale model.

    Returns (results, pass_meta) where results[i] is a float32 NHWC array in
    the appropriate shape: for passes 0..12 the values are exactly on the
    E4M3FN grid (the logical FP8 activations); pass 13 is float16.
    """
    model, init_buf2, cache = load_weights(preset, parsed)
    if init_buf is not None:
        init_buf2 = init_buf
    if x_fp16 is None:
        raise ValueError("x_fp16 required")
    h, w, c = x_fp16.shape
    if c != 7:
        raise ValueError("input must have 7 channels (H,W,7), got %r" % (c,))
    if h % 8 or w % 8:
        raise ValueError("H and W must be divisible by 8 (got %dx%d)" % (h, w))
    # The model input is Tensor3h_NHWC (IEEE fp16): round caller-provided
    # float32 values to fp16 first, like the HLSL input buffer.
    x0 = np.asarray(x_fp16, dtype=np.float16).astype(np.float32)
    results = {}
    pmeta = []
    t0 = time.time()
    sx, sy = w / NATIVE_W, h / NATIVE_H
    for i in range(14):
        e = model["passes"][i]
        op = e["op"]
        x = x0 if i == 0 else results[i - 1]
        if op == "Conv2D_k2s2b":
            w0 = _load_tensor(e["weights"][0], init_buf2, cache)
            b0 = _load_tensor(e["biases"][0], init_buf2, cache)
            acc = conv2d_f32(x, w0, b0, stride=2, pad=0, bias_first=True)
            out = quantize_fp8(acc)
            out_dtype = "fp8"
        elif op == "ConvNextBlock":
            out = _convnext_block(x, e["weights"], e["biases"], init_buf2, cache)
            out_dtype = "fp8"
        elif op == "FusedConv2D_k2s2b_QuantizedOutput":
            w0 = _load_tensor(e["weights"][0], init_buf2, cache)
            b0 = _load_tensor(e["biases"][0], init_buf2, cache)
            out = quantize_fp8(conv2d_f32(x, w0, b0, stride=2, pad=0,
                                          bias_first=True))
            out_dtype = "fp8"
        elif op == "FasterNetBlock":
            nf = int(e["template"][0])
            out = _fasternet_body(x, nf, e["weights"], e["biases"], init_buf2, cache)
            out_dtype = "fp8"
        elif op == "FNB_CT2D_ADD":
            nf = int(e["template"][0])
            q_fnb = _fasternet_body(x, nf, e["weights"], e["biases"], init_buf2,
                                    cache)
            acc = _transpose_conv_fp8(q_fnb, e["weights"][3], e["biases"][3],
                                      init_buf2, cache)
            # Skip connections verified from the HLSL tensor table:
            #   pass 9  skip = encoder3_DownscaleStridedConv2x2_skip...
            #            (480x270x32, scratch offset 8342464) == pass 5 out
            #   pass 11 skip = encoder2_DownscaleStridedConv2x2_skip...
            #            (960x540x16, scratch offset 0)      == pass 2 out
            skip_pass = 5 if i == 9 else 2
            acc += results[skip_pass]
            out = quantize_fp8(acc)
            out_dtype = "fp8"
        elif op == "CNB_CT2D":
            q = _convnext_block(x, e["weights"][:3], e["biases"][:3],
                                init_buf2, cache)
            w3 = _load_tensor(e["weights"][3], init_buf2, cache)
            b3 = _load_tensor(e["biases"][3], init_buf2, cache)
            acc = conv2d_transpose_f32(q, w3, bias=b3, bias_first=False)
            out = acc.astype(np.float16)
            out_dtype = "f16"
        else:
            raise NotImplementedError(op)
        # expected spatial scale for this pass
        exp_h = int(round(h * e["output"]["logical"][1] / NATIVE_H))
        exp_w = int(round(w * e["output"]["logical"][0] / NATIVE_W))
        exp_c = int(e["output"]["logical"][2])
        if out.shape != (exp_h, exp_w, exp_c):
            raise AssertionError("pass %d (%s): got %r expected %r"
                                 % (i, op, out.shape,
                                    (exp_h, exp_w, exp_c)))
        results[i] = out
        pmeta.append({"pass": i, "op": op, "shape_whc": list(out.shape),
                      "dtype": out_dtype})
        if verbose:
            print("p%02d %-35s %-22s -> %-15s dtype=%s"
                  % (i, op, str(e["input"]["logical"]), str(out.shape),
                     out_dtype))
    if verbose:
        print("ran 14 passes in %.2fs" % (time.time() - t0))
    return results, pmeta


def make_input(w, h, seed=0, kind="uniform"):
    rng = np.random.default_rng(seed)
    if kind == "zero":
        return np.zeros((h, w, 7), dtype=np.float16)
    return rng.uniform(-1.0, 1.0, size=(h, w, 7)).astype(np.float16)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--preset", default="balanced", choices=P.PRESETS)
    ap.add_argument("--w", type=int, default=64)
    ap.add_argument("--h", type=int, default=40)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--zero-input", action="store_true")
    ap.add_argument("--out", help="optional .npz output with input/output/per-pass")
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args()
    x = make_input(a.w, a.h, a.seed, "zero" if a.zero_input else "uniform")
    res, pmeta = run_model(a.preset, x, verbose=not a.quiet)
    out = res[13]
    print("final output: shape=%r dtype=%s min=%.6g max=%.6g"
          % (out.shape, out.dtype, float(out.min()), float(out.max())))
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        d = {"input": x, "output": out}
        for i, arr in res.items():
            d["pass%02d" % i] = arr
        d["meta"] = np.array(json.dumps({"model": "fp8_no_scale",
                                         "preset": a.preset,
                                         "input_shape_whc": list(x.shape),
                                         "passes": pmeta}))
        np.savez_compressed(a.out, **d)
        print("wrote", a.out)
