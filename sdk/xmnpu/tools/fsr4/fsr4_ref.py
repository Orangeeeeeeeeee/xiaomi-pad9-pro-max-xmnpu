#!/usr/bin/env python3
"""fsr4_ref.py — NumPy reference forward for the FSR4 4.0.2 INT8 ML2Code model.

The model graph, weights, scales and per-layer metadata are read from
``tools/fsr4/model.json`` (produced by ``parse_hlsl.py`` / ``extract_weights.py``).
Operators are implemented to mirror the HLSL semantics in
``Kits/FidelityFX/upscalers/fsr4/dx12/ml2code_runtime/operators/int8_NHWC`` and
``float16_NHWC``:

  * int8 convolutions accumulate in int32 (dot4add_i8packed is exact).
  * per-tensor int8 quantization: round-half-even (HLSL ``round``) then clamp to
    [-128,127]; ReLU steps clamp to [0,127] (``ReluClampS8``).
  * p0 (prepass) is an fp16 2x2 stride-2 conv7->16 with fp32 accumulation,
    followed by ``round((acc + bias_fp16) * (1 / out_scale))`` clamp int8.
  * p13 (final CNB_CT2D) converts the int8 CT2D accumulator to fp16 output.

Spatial sizes are parameterized: the real network is 1920x1080 (three 2x
downscale stages and three 2x upscale stages), but any W,H divisible by 8 works
with identical topology.  Selected logical tensors at native resolution:
  1920x1080 (7ch in / 8ch out) -> 960x540 (16ch) -> 480x270 (32ch) ->
  240x135 (64ch) -> 135x240? no, 240x135 (bottleneck) -> 480x270 -> 960x540 ->
  1920x1080 (8ch out).

Scatter / scratch offsets in the HLSL are a storage detail only; everything
here is computed as dense logical NHWC tensors.  Grouped-scale tensors (first
half channels at scale[0], second half at scale[1]) are represented as a single
int8 tensor plus a 2-element scale list, exactly as the model layers describe.

Usage:
  python fsr4_ref.py --w 64 --h 40 --seed 0 --out tests/fsr4_ref_64x40_seed0.npz
  python fsr4_ref.py --w 1920 --h 1080 --seed 0 --out tests/fsr4_ref_1080p.npz
  python fsr4_ref.py --compare a.npz b.npz

NPZ keys: ``input`` (fp16 NHWC 7ch), ``output`` (fp16 NHWC 8ch),
``passNN`` (int8, or fp16 for pass13), ``passNN_scales`` (float32, 1 or 2),
``meta`` (JSON string: variant, resolution, scales per pass, notes).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_MODEL = os.path.join(HERE, "model.json")
NATIVE_W = 1920
NATIVE_H = 1080


# ---------------------------------------------------------------------------
# HLSL quantization helpers
# ---------------------------------------------------------------------------
def rint_s8(v):
    """HLSL round() (ties-to-even) then clamp [-128,127], as int8."""
    r = np.rint(np.asarray(v, dtype=np.float32))
    return np.clip(r, -128.0, 127.0).astype(np.int8)


def rint_u7(v):
    """round() then ReluClampS8: clamp [0,127], as int8."""
    r = np.rint(np.asarray(v, dtype=np.float32))
    return np.clip(r, 0.0, 127.0).astype(np.int8)


# ---------------------------------------------------------------------------
# Weight / bias loading
# ---------------------------------------------------------------------------
def _read_bytes(base, rel):
    return np.fromfile(os.path.join(base, rel), dtype=np.uint8)


def load_bias(layer, base):
    b = layer.get("bias")
    if not b:
        return None
    raw = _read_bytes(base, b["raw_file"])
    dt = b.get("dtype", "float16")
    n = int(np.prod(b["raw_shape"]))
    if dt == "float16":
        arr = np.frombuffer(raw.tobytes(), dtype="<f2").astype(np.float32)
    elif dt == "float32":
        arr = np.frombuffer(raw.tobytes(), dtype="<f4")
    elif dt == "int32":
        arr = np.frombuffer(raw.tobytes(), dtype="<i4").astype(np.float32)
    else:
        raise ValueError("unsupported bias dtype: %r" % (dt,))
    return arr[:n].copy()


def load_conv_weight(wmeta, base):
    """Conv weight from raw bytes.

    raw memory order is [cout][ky][kx][cin_storage] (see model.json
    weights.*.memory_order); raw_shape is [kx, ky, cin_logical, cout].
    Returns (cout, ky, kx, cin_logical), int8 or fp16.
    """
    raw = _read_bytes(base, wmeta["raw_file"])
    kx, ky, cin, cout = wmeta["raw_shape"]
    cs = wmeta.get("cin_storage") or cin
    dt = wmeta.get("dtype", "int8")
    if dt == "float16":
        arr = np.frombuffer(raw.tobytes(), dtype="<f2").reshape(cout, ky, kx, cs)
        return arr[:, :, :, :cin].copy()
    if dt == "int8":
        arr = raw.view(np.int8).reshape(cout, ky, kx, cs)
        return arr[:, :, :, :cin].copy()
    raise ValueError("unsupported conv weight dtype: %r" % (dt,))


def load_ct2d_weight(wmeta, base):
    """Transposed-conv (2x2 stride2) weight.

    raw memory order is [ky][kx][cout][cin] (QuantizedTensor4i8_HWCN);
    raw_shape is [ky, kx, cout, cin].  Returns (cout, ky, kx, cin) int8.
    """
    raw = _read_bytes(base, wmeta["raw_file"])
    ky, kx, cout, cin = wmeta["raw_shape"]
    arr = raw.view(np.int8).reshape(ky, kx, cout, cin)
    return arr.transpose(2, 0, 1, 3).copy()


# ---------------------------------------------------------------------------
# Dense logical convolutions
# ---------------------------------------------------------------------------
def conv2d_int32(x, w, stride=1, pad=0):
    """Exact int32 accumulation of int8 NHWC x with OHWI w.

    x: (H,W,Cin) int8; w: (Cout,KH,KW,Cin) int8 (or int32).
    Returns int32 (Hout,Wout,Cout).
    """
    x32 = x.astype(np.int32, copy=False)
    w32 = w.astype(np.int32, copy=False)
    if pad:
        x32 = np.pad(x32, ((pad, pad), (pad, pad), (0, 0)))
    kh, kw = w32.shape[1], w32.shape[2]
    win = np.lib.stride_tricks.sliding_window_view(x32, (kh, kw), axis=(0, 1))
    win = win[::stride, ::stride]  # (Hout,Wout,Cin,KH,KW)
    acc = np.tensordot(win, w32, axes=([2, 3, 4], [3, 1, 2]))
    return np.asarray(acc, dtype=np.int32)


def conv2d_fp32_sequential(x, w, out_scale, bias):
    """p0: fp16 2x2 stride-2 conv 7->16, fp32 accumulation as in Conv2D_k2s2b.

    Emulates dot2add accumulation order: for ky { for kx { pairs of channels
    (0,1),(2,3),(4,5),(6,7) } }; products of two fp16 values are exact in fp32.
    """
    xf = np.asarray(x, dtype=np.float32)
    wf = w.astype(np.float32)
    h, wd, _ = xf.shape
    cout = wf.shape[0]
    acc = np.zeros((h // 2, wd // 2, cout), dtype=np.float32)
    for ky in range(2):
        for kx in range(2):
            xs = xf[ky::2, kx::2, :]  # (H/2, W/2, 7)
            for c0 in range(0, 7, 2):
                p = xs[:, :, c0][..., None] * wf[:, ky, kx, c0][None, None, :]
                if c0 + 1 < 7:
                    p = p + xs[:, :, c0 + 1][..., None] * wf[:, ky, kx, c0 + 1][None, None, :]
                acc = acc + p
    v = (acc + bias[None, None, :]) * np.float32(1.0 / out_scale)
    return rint_s8(v)


def conv2d_transpose_int32(x, w):
    """2x2 stride-2 transposed conv: out[2y+py, 2x+px, f] = sum_c x[y,x,c]*w[f,py,px,c]."""
    h, wd, _ = x.shape
    x32 = x.astype(np.int32, copy=False)
    out = np.empty((h * 2, wd * 2, w.shape[0]), dtype=np.int32)
    for py in range(2):
        for px in range(2):
            out[py::2, px::2, :] = np.tensordot(
                x32, w[:, py, px, :].astype(np.int32), axes=([2], [1])
            )
    return out


# ---------------------------------------------------------------------------
# Operator implementations
# ---------------------------------------------------------------------------
def run_conv_layer(x, layer, base, relu=False, residual=None):
    """One int8 conv layer with optional ReLU and optional residual add.

    residual = (tensor_int8, [(c0,c1,scale), ...]) added as raw_int8 * scale
    before output quantization (HLSL order: contract result * wscale *
    in_scale + bias, then residual, then multiply by 1/out_scale).
    """
    w = load_conv_weight(layer["weights"], base)
    b = load_bias(layer, base)
    acc = conv2d_int32(
        x, w, stride=layer["stride"][0], pad=layer["padding"][0]
    ).astype(np.float32)
    ws = np.float32(layer["weights"]["scale"])
    isc = np.float32(layer["in_scale"])
    v = (acc * ws) * isc + b[None, None, :]
    if residual is not None:
        rt, ranges = residual
        for c0, c1, sc in ranges:
            v[:, :, c0:c1] += rt[:, :, c0:c1].astype(np.float32) * np.float32(sc)
    v = v * np.float32(1.0 / layer["out_scale"])
    return rint_u7(v) if relu else rint_s8(v)


def _residual_ranges(layer):
    res = layer.get("residual")
    if not res:
        return None
    return [
        (int(r["channels"][0]), int(r["channels"][1]), r["scale"])
        for r in res.get("channel_ranges", [])
    ]


def run_p0(x, layer, base):
    w = load_conv_weight(layer["weights"], base)
    b = load_bias(layer, base)
    return conv2d_fp32_sequential(x, w, layer["out_scale"], b)


def run_cnb(x, layers, base):
    """ConvNextBlock: dense 3x3 16->16 -> ReLU expand 1x1 16->32 -> contract 1x1
    32->16 + residual (raw pass input * in_scale)."""
    q1 = run_conv_layer(x, layers[0], base)
    q2 = run_conv_layer(q1, layers[1], base, relu=True)
    ranges = _residual_ranges(layers[2])
    q3 = run_conv_layer(
        q2, layers[2], base, residual=(x, ranges) if ranges else None
    )
    return q3


def run_fusedconv(x, layer, scalars, base):
    """2x2 stride-2 dense conv with grouped per-output-half scales."""
    w = load_conv_weight(layer["weights"], base)
    b = load_bias(layer, base)
    acc = conv2d_int32(x, w, stride=2, pad=0).astype(np.float32)
    ws = np.float32(layer["weights"]["scale"])
    isc = np.float32(layer["in_scale"])
    v = (acc * ws) * isc + b[None, None, :]
    cout = v.shape[2]
    half = cout // 2
    out = np.empty(v.shape, dtype=np.int8)
    s0 = scalars["quantOutputScale0"]
    s1 = scalars["quantOutputScale1"]
    out[:, :, :half] = rint_s8(v[:, :, :half] * np.float32(1.0 / s0))
    out[:, :, half:] = rint_s8(v[:, :, half:] * np.float32(1.0 / s1))
    return out, [s0, s1]


def _fnb_body(x, layers, scalars, base):
    """FasterNetBlock core: grouped partial conv on first half of input,
    raw copy of second half, 1x1 expand 2x+ReLU, 1x1 contract+residual.

    Returns (v_float32_before_output_quant, nf, half) where residual has been
    added.  Output quantization is done by the caller (grouped vs single).
    """
    l0, l1, l2 = layers[0], layers[1], layers[2]
    h, wd, _ = x.shape
    ng = l0["groups"]
    out_ch = l0["out_channels"]
    half = out_ch
    nf = l1["in_channels"]
    if half != nf // 2:
        raise ValueError("unexpected FNB channel layout: %d/%d/%d" % (half, nf, ng))
    w0 = load_conv_weight(l0["weights"], base)  # (out_ch, ky, kx, cin_group)
    out_per = out_ch // ng
    w0g = w0.reshape(ng, out_per, w0.shape[1], w0.shape[2], w0.shape[3])
    b0 = load_bias(l0, base)
    acc = np.empty((h, wd, half), dtype=np.int32)
    gins = l0["group_input_channels"]
    for g in range(ng):
        c0, c1 = int(gins[g][0]), int(gins[g][1])
        xg = x[:, :, c0:c1]
        acc[:, :, g * out_per:(g + 1) * out_per] = conv2d_int32(
            xg, w0g[g], stride=1, pad=l0["padding"][0]
        )
    q0 = np.float32(scalars["quantScale0"])
    s0 = q0 * np.float32(l0["weights"]["scale"])
    v = acc.astype(np.float32) * s0 + b0[None, None, :]
    qp = rint_s8(v * np.float32(1.0 / l0["out_scale"]))
    mid = np.empty((h, wd, nf), dtype=np.int8)
    mid[:, :, :half] = qp
    cc0, cc1 = l0["copy_input_channels"]
    mid[:, :, half:] = x[:, :, int(cc0):int(cc1)]
    q2 = run_conv_layer(mid, l1, base, relu=True)
    w2 = load_conv_weight(l2["weights"], base)
    b2 = load_bias(l2, base)
    acc2 = conv2d_int32(q2, w2, stride=1, pad=0).astype(np.float32)
    ws2 = np.float32(l2["weights"]["scale"])
    is2 = np.float32(l2["in_scale"])
    v = (acc2 * ws2) * is2 + b2[None, None, :]
    ranges = _residual_ranges(l2)
    if ranges:
        for c0, c1, sc in ranges:
            v[:, :, c0:c1] += x[:, :, c0:c1].astype(np.float32) * np.float32(sc)
    return v, nf, half


def _quant_grouped_or_single(v, layer, scalars, half_out, base_scales):
    osc = layer.get("out_scale")
    if osc is not None:
        return rint_s8(v * np.float32(1.0 / osc)), [osc]
    s0 = scalars["quantOutputScale0"]
    s1 = scalars["quantOutputScale1"]
    out = np.empty(v.shape, dtype=np.int8)
    out[:, :, :half_out] = rint_s8(v[:, :, :half_out] * np.float32(1.0 / s0))
    out[:, :, half_out:] = rint_s8(v[:, :, half_out:] * np.float32(1.0 / s1))
    return out, [s0, s1]


def run_fnb(x, layers, scalars, base):
    v, nf, half = _fnb_body(x, layers, scalars, base)
    return _quant_grouped_or_single(v, layers[2], scalars, nf // 2, None)


def run_fnb_ct2d(x, skip, layers, scalars, inputs, base):
    """FNB followed by 2x2 stride-2 transposed conv (2x upsample) + skip add."""
    fnb, nf, half = _fnb_body(x, layers[:3], scalars, base)
    q_fnb, fnb_scales = _quant_grouped_or_single(fnb, layers[2], scalars, nf // 2, None)
    fnb_scale = layers[2]["out_scale"]
    if fnb_scale is None:
        fnb_scale = scalars["fnbOutputScale"]
    l3 = layers[3]
    w3 = load_ct2d_weight(l3["weights"], base)
    b3 = load_bias(l3, base)
    acc = conv2d_transpose_int32(q_fnb, w3).astype(np.float32)
    ct_scale = np.float32(fnb_scale) * np.float32(l3["weights"]["scale"])
    v = acc * ct_scale + b3[None, None, :]
    skip_spec = None
    for inp in inputs:
        if inp.get("role") == "skip":
            skip_spec = inp
            break
    if skip_spec is None:
        raise ValueError("FNB_CT2D pass without skip input")
    if skip is None:
        raise ValueError("FNB_CT2D pass needs skip tensor from producer %r" % (skip_spec,))
    skip_scale = np.float32(skip_spec["scale"])
    v += skip.astype(np.float32) * skip_scale
    cout = v.shape[2]
    out, scales = _quant_grouped_or_single(v, l3, scalars, cout // 2, None)
    return out, scales


def run_cnb_ct2d(x, layers, scalars, base):
    """ConvNextBlock (dense) + 2x2 stride-2 transposed conv -> fp16 output."""
    q3 = run_cnb(x, layers[:3], base)
    l3 = layers[3]
    w3 = load_ct2d_weight(l3["weights"], base)
    b3 = load_bias(l3, base)
    acc = conv2d_transpose_int32(q3, w3).astype(np.float32)
    ct_scale = np.float32(scalars["cnbOutputScale"]) * np.float32(l3["weights"]["scale"])
    v = acc * ct_scale + b3[None, None, :]
    # FSR4 shaders are built with ``-enable-16bit-types`` (BuildFSR4UpscalerShaders.bat),
    # so ``half`` is true fp16 here:
    #   half4 first  = half4(accumulator * inputsScale.xxxx)   // f32 mul -> fp16 RNE
    #   half4 result = first + Unpack4h(biasDwords.xy);        // fp16 add -> fp16 RNE
    #   Pack4h(result)                                         // stored fp16
    # ``acc * ct_scale`` is computed in fp32 (int4*float -> float), then rounded once
    # to fp16; the bias add is a true fp16 add.
    a16 = (acc * ct_scale).astype(np.float16)
    b16 = b3.astype(np.float16)
    out = (a16 + b16[None, None, :]).astype(np.float16)
    return out, None


# ---------------------------------------------------------------------------
# Model runner
# ---------------------------------------------------------------------------
def expected_shape(pass_out, w, h):
    wm, hm = pass_out["logical_whc"][0], pass_out["logical_whc"][1]
    if (w * wm) % NATIVE_W or (h * hm) % NATIVE_H:
        raise ValueError(
            "resolution %dx%d does not scale pass shape %dx%d" % (w, h, wm, hm)
        )
    return (h * hm // NATIVE_H, w * wm // NATIVE_W, pass_out["logical_whc"][2])


def run_model(model, base, x_fp16, verbose=True, source_scales=None):
    """Run all passes.  Returns (results, scales, pass_meta).

    results[i]  : ndarray int8 (or float16 for p13) in NHWC logical layout.
    scales[i]   : [scale] or [s0, s1] (or None for fp16 output).
    """
    h, w, c = x_fp16.shape
    if h % 8 or w % 8:
        raise ValueError("H and W must be divisible by 8 (got %dx%d)" % (h, w))
    results, scales, pmeta = {}, {}, []
    t0 = time.time()
    for p in model["passes"]:
        i = p["pass_index"]
        ins = []
        for inp in p["inputs"]:
            prod = inp.get("producer")
            ins.append(x_fp16 if prod is None else results[prod])
        op = p["op"]
        if op == "conv2d_k2s2b_fp16":
            out = run_p0(ins[0], p["layers"][0], base)
            sc = [p["output"]["scale"]]
        elif op == "convnext_block":
            out = run_cnb(ins[0], p["layers"], base)
            sc = [p["layers"][-1]["out_scale"]]
        elif op == "conv2d_k2s2b_quantized_output":
            out, sc = run_fusedconv(ins[0], p["layers"][0], p["scalars"], base)
        elif op == "fasternet_block":
            out, sc = run_fnb(ins[0], p["layers"], p["scalars"], base)
        elif op == "fasternet_block_ct2d_add":
            skip = ins[1] if len(ins) > 1 else None
            out, sc = run_fnb_ct2d(
                ins[0], skip, p["layers"], p["scalars"], p["inputs"], base
            )
        elif op == "convnext_block_ct2d":
            out, sc = run_cnb_ct2d(ins[0], p["layers"], p["scalars"], base)
        else:
            raise NotImplementedError("pass %d: unknown op %r" % (i, op))
        exp = expected_shape(p["output"], w, h)
        if out.shape != exp:
            raise AssertionError(
                "pass %d (%s): got shape %r, expected %r" % (i, op, out.shape, exp)
            )
        if out.dtype not in (np.int8, np.float16):
            raise AssertionError("pass %d: unexpected dtype %r" % (i, out.dtype))
        results[i] = out
        scales[i] = sc
        pmeta.append(
            {
                "pass": i,
                "op": op,
                "shape_whc": list(out.shape),
                "dtype": str(out.dtype),
                "scales": sc,
                "out_min": int(out.min()) if out.dtype == np.int8 else float(out.min()),
                "out_max": int(out.max()) if out.dtype == np.int8 else float(out.max()),
            }
        )
        if verbose:
            scs = "None" if sc is None else ",".join("%.9g" % s for s in sc)
            print(
                "p%02d %-28s %-13s -> %-15s scales=[%s]"
                % (i, op, str(p["inputs"][0]["dtype"]), str(out.shape), scs)
            )
    if verbose:
        print("ran %d passes in %.2fs" % (len(model["passes"]), time.time() - t0))
    return results, scales, pmeta


# ---------------------------------------------------------------------------
# NPZ I/O and comparison
# ---------------------------------------------------------------------------
def _load_input(path):
    if path.endswith(".npz"):
        z = np.load(path)
        key = "input" if "input" in z.files else z.files[0]
        return z[key].astype(np.float16)
    return np.load(path).astype(np.float16)


def make_input(w, h, seed, kind="uniform"):
    rng = np.random.default_rng(seed)
    if kind == "zero":
        return np.zeros((h, w, 7), dtype=np.float16)
    return rng.uniform(-1.0, 1.0, size=(h, w, 7)).astype(np.float16)


def save_npz(path, model, x, results, scales, pmeta, extra=None, compress=True):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    d = {"input": np.asarray(x, dtype=np.float16)}
    for i, arr in results.items():
        d["pass%02d" % i] = arr
        if scales.get(i) is not None:
            d["pass%02d_scales" % i] = np.asarray(scales[i], dtype=np.float32)
    d["output"] = results[max(results)]
    meta = {
        "schema": "fsr4-ref-npz/1",
        "model": model.get("model"),
        "model_variant": model.get("model_variant"),
        "resolution": model.get("resolution"),
        "input_shape_whc": list(x.shape),
        "passes": pmeta,
        "notes": [
            "NHWC logical tensors; int8 = unquantized int8 values",
            "scales: passNN_scales float32, [s] or [s0,s1] for grouped-output passes",
            "pass13/output is float16 (network output, 8 channels)",
            "rounding: HLSL round (ties-to-even) + clamp int8; ReLU clamp [0,127]",
        ],
    }
    if extra:
        meta.update(extra)
    d["meta"] = np.array(json.dumps(meta))
    fn = np.savez_compressed if compress else np.savez
    fn(path, **d)
    if os.path.exists(path):
        return os.path.getsize(path)
    # np.savez appends .npz when not present
    return os.path.getsize(path + ".npz")


def compare_npz(path_a, path_b):
    a = np.load(path_a)
    b = np.load(path_b)
    keys = sorted(k for k in (set(a.files) | set(b.files)) if k != "meta")
    n_bad = 0
    for k in keys:
        if k not in a.files or k not in b.files:
            print("%-18s MISSING in %s" % (k, "A" if k not in a.files else "B"))
            n_bad += 1
            continue
        xa, xb = a[k], b[k]
        if xa.shape != xb.shape:
            print("%-18s SHAPE %r vs %r" % (k, xa.shape, xb.shape))
            n_bad += 1
            continue
        if xa.dtype.kind == "i" or xb.dtype.kind == "i":
            xa3 = xa.astype(np.int32)
            xb3 = xb.astype(np.int32)
            diff = np.abs(xa3 - xb3)
            nmis = int((diff != 0).sum())
            pct = 100.0 * nmis / max(1, xa.size)
            print(
                "%-18s int8  mismatches=%d/%d (%.4f%%) max_abs=%d"
                % (k, nmis, xa.size, pct, int(diff.max()))
            )
            n_bad += nmis
        else:
            af = xa.astype(np.float32)
            bf = xb.astype(np.float32)
            d = np.abs(af - bf)
            print(
                "%-18s fp    max_abs=%.6g mean_abs=%.6g rms=%.6g"
                % (k, float(d.max()), float(d.mean()), float(np.sqrt((d * d).mean())))
            )
    print("compare done: %d mismatching/special entries" % n_bad)
    return n_bad


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser(
        description="NumPy reference forward for FSR4 4.0.2 INT8 model (fsr4_model_v07_i8_*)"
    )
    ap.add_argument("--model", default=DEFAULT_MODEL, help="model.json path")
    ap.add_argument("--weights-dir", default=HERE, help="base dir for weights/... paths")
    ap.add_argument("--w", type=int, default=64, help="input width (multiple of 8; native 1920)")
    ap.add_argument("--h", type=int, default=40, help="input height (multiple of 8; native 1080)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--zero-input", action="store_true", help="use all-zero input")
    ap.add_argument("--input", help="optional .npy/.npz input (H,W,7) fp16")
    ap.add_argument("--out", help="write NPZ with input, per-pass outputs/scales, output, meta")
    ap.add_argument(
        "--compare",
        nargs=2,
        metavar=("A_NPZ", "B_NPZ"),
        help="compare two reference NPZ files (per-pass int8 exact-match stats)",
    )
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args(argv)

    if args.compare:
        return 1 if compare_npz(*args.compare) else 0

    with open(args.model, "r", encoding="utf-8") as f:
        model = json.load(f)
    if args.input:
        x = _load_input(args.input)
    else:
        x = make_input(args.w, args.h, args.seed, "zero" if args.zero_input else "uniform")
    if x.ndim != 3 or x.shape[2] != 7:
        print("error: input must be (H,W,7), got %r" % (x.shape,), file=sys.stderr)
        return 2
    print(
        "model=%s variant=%s native_res=%s ref_res=%s"
        % (model.get("model"), model.get("model_variant"), model.get("resolution"), list(x.shape))
    )
    results, scales, pmeta = run_model(model, args.weights_dir, x, verbose=not args.quiet)
    out = results[max(results)]
    print(
        "final output: shape=%r dtype=%s min=%.6g max=%.6g"
        % (out.shape, out.dtype, float(out.min()), float(out.max()))
    )
    if args.out:
        sz = save_npz(
            args.out,
            model,
            x,
            results,
            scales,
            pmeta,
            extra={
                "input_kind": "input-file" if args.input else ("zero" if args.zero_input else "uniform[-1,1]"),
                "seed": args.seed if not args.input else None,
                "input_file": args.input,
                "ref_script": "tools/fsr4/fsr4_ref.py",
            },
        )
        print("wrote %s (%d bytes)" % (args.out, sz))
    return 0


if __name__ == "__main__":
    sys.exit(main())
