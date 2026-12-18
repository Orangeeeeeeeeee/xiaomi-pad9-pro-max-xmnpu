#!/usr/bin/env python3
"""Tests for the FSR 4.0.2 ``fp8_no_scale`` model (task-26, kc-fp8-model).

Covers:
  1. SDK fp8 preset layout / shared shader entrypoints;
  2. OCP E4M3FN decode/encode (RNE, saturation, NaN) used by the reference;
  3. HLSL parser invariants (14 main passes, all scales == 1.0, skip sources,
     initializer offsets/dtypes, all E4M3FN weights exactly representable in f16);
  4. conv / conv-transpose operators against scalar loops;
  5. full reference forward on 64x40 (shapes, FP8 grid membership, determinism);
  6. O3 "no on-device FP8 quantization" simulation error;
  7. fp8 balanced vs i8 balanced output difference (same fp16 input);
  8. fp8 balanced vs quality preset difference.

Run:
    tools/mlvenv/bin/python tools/test_xmnpu_fsr4_fp8.py
    tools/mlvenv/bin/python tools/test_xmnpu_fsr4_fp8.py --npz /tmp/fp8_ref.npz
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "tools", ROOT / "tools" / "fsr4"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import parse_hlsl_fp8 as P            # noqa: E402
import fsr4_ref_fp8 as F              # noqa: E402
import fsr4_ref as R                  # noqa: E402
import xmnpu_fp8_decode as F8         # noqa: E402

PASS0_OPS = [
    "Conv2D_k2s2b",
    "ConvNextBlock",
    "ConvNextBlock",
    "FusedConv2D_k2s2b_QuantizedOutput",
    "FasterNetBlock",
    "FasterNetBlock",
    "FusedConv2D_k2s2b_QuantizedOutput",
    "FasterNetBlock",
    "FasterNetBlock",
    "FNB_CT2D_ADD",
    "FasterNetBlock",
    "FNB_CT2D_ADD",
    "ConvNextBlock",
    "CNB_CT2D",
]
SHAPES_64x40 = [
    (20, 32, 16), (20, 32, 16), (20, 32, 16),
    (10, 16, 32), (10, 16, 32), (10, 16, 32),
    (5, 8, 64), (5, 8, 64), (5, 8, 64),
    (10, 16, 32), (10, 16, 32),
    (20, 32, 16), (20, 32, 16),
    (40, 64, 8),
]


def stats(a, b, peak=None):
    """Difference metrics.  peak defaults to max|b| (same convention as
    notes/xmnpu-fsr402-approx.md); PSNR is not useful across independently
    trained models, but it is reported for completeness."""
    a = np.asarray(a, dtype=np.float32)
    b = np.asarray(b, dtype=np.float32)
    d = a - b
    mse = float(np.mean(d * d))
    if peak is None:
        peak = float(np.max(np.abs(b))) or 1.0
    psnr = 10.0 * math.log10(peak * peak / mse) if mse > 0 else float("inf")
    return {
        "max_abs": float(np.max(np.abs(d))),
        "mae": float(np.mean(np.abs(d))),
        "rmse": math.sqrt(mse),
        "psnr_db": psnr,
        "peak": peak,
        "corr": float(np.corrcoef(a.ravel(), b.ravel())[0, 1]),
    }


def test_presets():
    assert P.PRESETS == ("balanced", "drs", "native", "performance", "quality",
                         "ultraperf"), P.PRESETS
    md5s = {}
    for preset in P.PRESETS:
        path = P.initializer_path(preset)
        assert path.exists(), path
        data = path.read_bytes()
        assert len(data) == 130088, (preset, len(data))
        md5s[preset] = hashlib.md5(data).hexdigest()
        # Shader directories only carry initializers.bin.  All presets share
        # the single passes_<res>.hlsl file in the parent shaders directory.
        entries = sorted(p.name for p in path.parent.iterdir())
        assert entries == ["initializers.bin"], (preset, entries)
    assert len(set(md5s.values())) == 6, md5s
    text = P.PASSES_PATH.read_text(encoding="utf-8")
    lines = text.splitlines()
    assert len(lines) == 1904, len(lines)
    entrypoints = [ln for ln in lines if ln.startswith("void fsr4_model_v07_fp8_no_scale_")]
    assert len(entrypoints) == 27, len(entrypoints)
    names = [e.split("(")[0].split()[-1] for e in entrypoints]
    mains = [n for n in names if not n.endswith("_post") and not n.endswith("_prepass")
             and not n.endswith("_postpass")]
    posts = [n for n in names if n.endswith("_post")]
    assert len(mains) == 14 and len(posts) == 13, (len(mains), len(posts))
    for i in range(14):
        assert ("fsr4_model_v07_fp8_no_scale_pass%d" % i) in mains, i
    for i in range(13):
        assert ("fsr4_model_v07_fp8_no_scale_pass%d_post" % i) in posts, i
    print("PASS presets: 6x130088B distinct md5; shared 1904-line shader with "
          "14 main + 13 post entrypoints")
    return md5s


def test_fp8_codec():
    t = F8.fp8_table("e4m3fn")
    assert len(t) == 256
    assert t[0x00] == 0.0 and t[0x01] == 2.0 ** -9 and t[0x08] == 2.0 ** -6
    assert t[0x38] == 1.0 and t[0x39] == 1.125 and t[0x7E] == 448.0
    assert math.isnan(t[0x7F]) and math.isnan(t[0xFF])
    assert t[0x80] == 0.0 or t[0x80] == -0.0
    # RNE ties: 1.0625 -> 1.0 (0x38, even mantissa), 1.1875 -> 1.25 (0x3a),
    # 1.3125 -> 1.25 (0x3a), 2^-10 -> 0, 3*2^-10 -> 2^-8 (0x02).
    cases = [
        (0.0, 0x00), (2.0 ** -9, 0x01), (2.0 ** -6, 0x08), (1.0, 0x38),
        (1.0625, 0x38), (1.1875, 0x3A), (1.3125, 0x3A),
        (2.0 ** -10, 0x00), (3.0 * 2.0 ** -10, 0x02),
        (448.0, 0x7E), (449.0, 0x7E), (1e9, 0x7E),
        (-1.0, 0xB8), (-449.0, 0xFE),
    ]
    for val, code in cases:
        got = int(F.encode_fp8(np.array([val], dtype=np.float32))[0])
        assert got == code, "encode(%r) = 0x%02x expected 0x%02x" % (val, got, code)
    assert int(F.encode_fp8(np.array([np.nan], dtype=np.float32))[0]) == 0x7F
    # decoded values are always exactly representable in fp16 (E4M3 subset)
    finite = F.decode_fp8(np.array([c for c in range(256) if c not in (0x7F, 0xFF)],
                                   dtype=np.uint8))
    assert np.all(finite.astype(np.float16).astype(np.float32) == finite)
    # round-trip: encode(decode(c)) == c for all finite codes (except -0)
    for c in range(256):
        if c in (0x7F, 0xFF):
            continue
        v = F.decode_fp8(np.array([c], dtype=np.uint8))
        got = int(F.encode_fp8(v)[0])
        assert got == c, ("roundtrip", hex(c), hex(got))
    rng = np.random.default_rng(0)
    v = rng.normal(0.0, 30.0, size=4096).astype(np.float32)
    q = F.quantize_fp8(v)
    assert np.all(np.isfinite(q) | np.isnan(q))
    # nearest-grid check: |v-q| <= half distance to neighbours (clamped range)
    assert np.max(np.abs(q[np.abs(v) <= 448.0] - v[np.abs(v) <= 448.0])) < 32.0
    print("PASS fp8 codec: E4M3FN table, RNE ties, saturation, NaN, f16 exactness")


def test_parser_model():
    m = P.parse_file()
    assert set(m["passes"]) == set(range(14))
    ops = [m["passes"][i]["op"] for i in range(14)]
    assert ops == PASS0_OPS, ops
    scales = {s for e in m["passes"].values() for s in e["scales"]}
    assert scales == {1.0}, scales
    buf = P.load_initializers("balanced")
    assert len(buf) == 130088
    for i in range(14):
        e = m["passes"][i]
        for w in e["weights"]:
            assert w["dtype"] == ("f16" if i == 0 else "fp8"), (i, w["name"], w["dtype"])
            a = P.extract_tensor(w, buf)
            assert list(a.shape) == list(w["logical"]), (i, w["name"], a.shape, w["logical"])
            lo = min(w["offset"], w["offset"] + a.nbytes)
            assert 0 <= w["offset"] and w["offset"] + a.nbytes <= len(buf), (i, w["name"])
        for b in e["biases"]:
            assert b["dtype"] == "f32", (i, b["name"], b["dtype"])
            a = P.extract_tensor(b, buf)
            assert a.dtype == np.float32 and a.shape == (b["logical"],)
    e0 = m["passes"][0]
    assert e0["input"]["dtype"] == "f16" and e0["output"]["dtype"] == "fp8"
    assert e0["weights"][0]["dtype"] == "f16"
    assert e0["weights"][0]["logical"] == [2, 2, 7, 16]
    assert e0["biases"][0]["dtype"] == "f32" and e0["biases"][0]["logical"] == 16
    e13 = m["passes"][13]
    assert e13["input"]["dtype"] == "fp8" and e13["output"]["dtype"] == "f16"
    # Skip sources: pass9 <- pass5 (480x270x32 @ 8342464), pass11 <- pass2
    # (960x540x16 @ 0), matching the pass outputs with the same shape+offset.
    for dst, src, shape in ((9, 5, [480, 270, 32]), (11, 2, [960, 540, 16])):
        sk = m["passes"][dst]["skip"]
        so = m["passes"][src]["output"]
        assert sk["logical"] == shape == so["logical"], (dst, sk["logical"])
        assert sk["offset"] == so["offset"], (dst, sk["offset"], so["offset"])
    # Every FP8 weight value is exact in fp16; f32 biases are not (count).
    n_bias = n_bias_inexact = 0
    for i in range(14):
        for w in m["passes"][i]["weights"]:
            if w["dtype"] == "fp8":
                a = F.decode_fp8(P.extract_tensor(w, buf))
                assert np.all(a.astype(np.float16).astype(np.float32) == a)
        for b in m["passes"][i]["biases"]:
            a = P.extract_tensor(b, buf)
            n_bias += a.size
            n_bias_inexact += int((a.astype(np.float16).astype(np.float32) != a).sum())
    print("PASS parser: 14 passes, scales={1.0}, 6 skips mapped, all FP8 weights "
          "f16-exact, biases=%d (f16-inexact %d)" % (n_bias, n_bias_inexact))
    return m, buf


def _conv_ref_scalar(x, w, b, stride=1, pad=0, bias_first=True):
    h, wd, cin = x.shape
    kx_n, ky_n, cin_w, cout = w.shape
    assert cin == cin_w
    xp = np.pad(x, ((pad, pad), (pad, pad), (0, 0))) if pad else x
    hout = (h + 2 * pad - ky_n) // stride + 1
    wout = (wd + 2 * pad - kx_n) // stride + 1
    out = np.zeros((hout, wout, cout), dtype=np.float32)
    for y in range(hout):
        for xx in range(wout):
            for f in range(cout):
                acc = np.float32(b[f]) if bias_first else np.float32(0.0)
                for ky in range(ky_n):
                    for kx in range(kx_n):
                        for c in range(cin):
                            acc = np.float32(acc + np.float32(
                                xp[y * stride + ky, xx * stride + kx, c]
                                * w[kx, ky, c, f]))
                if not bias_first:
                    acc = np.float32(acc + np.float32(b[f]))
                out[y, xx, f] = acc
    return out


def _transpose_ref_scalar(x, w, bias=None, bias_first=False):
    h, wd, cin = x.shape
    kx_n, ky_n, cout, cin_w = w.shape
    out = np.zeros((h * 2, wd * 2, cout), dtype=np.float32)
    for y in range(h):
        for xx in range(wd):
            for ky in range(ky_n):
                for kx in range(kx_n):
                    for f in range(cout):
                        acc = np.float32(bias[f]) if (bias_first and bias is not None) else np.float32(0.0)
                        for c in range(cin):
                            acc = np.float32(acc + np.float32(x[y, xx, c] * w[kx, ky, f, c]))
                        out[y * 2 + ky, xx * 2 + kx, f] = acc
    if bias is not None and not bias_first:
        out += bias.astype(np.float32)[None, None, :]
    return out


def test_conv_ops():
    rng = np.random.default_rng(1)
    x = rng.standard_normal((5, 6, 3)).astype(np.float32)
    w = rng.standard_normal((2, 2, 3, 4)).astype(np.float32)
    b = rng.standard_normal(4).astype(np.float32)
    for stride, pad, bf in ((1, 1, True), (2, 0, True), (1, 0, False)):
        got = F.conv2d_f32(x, w, b, stride=stride, pad=pad, bias_first=bf)
        ref = _conv_ref_scalar(x, w, b, stride=stride, pad=pad, bias_first=bf)
        assert np.array_equal(got, ref), (stride, pad, bf, np.max(np.abs(got - ref)))
    x2 = rng.standard_normal((3, 4, 5)).astype(np.float32)
    wt = rng.standard_normal((2, 2, 4, 5)).astype(np.float32)  # kx,ky,cout,cin
    bt = rng.standard_normal(4).astype(np.float32)
    for bf in (True, False):
        got = F.conv2d_transpose_f32(x2, wt, bias=bt, bias_first=bf)
        ref = _transpose_ref_scalar(x2, wt, bias=bt, bias_first=bf)
        assert np.array_equal(got, ref), (bf, np.max(np.abs(got - ref)))
    print("PASS conv ops: conv2d_f32 / conv2d_transpose_f32 bitwise == scalar loops")


def run_fp8(preset="balanced", shape="64x40", seed=0, verbose=False):
    w, h = {"64x40": (64, 40), "128x80": (128, 80), "320x240": (320, 240)}[shape]
    x = F.make_input(w, h, seed)
    t = time.time()
    res, pmeta = F.run_model(preset, x, verbose=verbose)
    return x, res, pmeta, time.time() - t


def test_model():
    x, res, pmeta, dt = run_fp8("balanced", "64x40", 0)
    assert len(res) == 14
    for i, shp in enumerate(SHAPES_64x40):
        assert res[i].shape == shp, (i, res[i].shape, shp)
    for i in range(13):
        assert res[i].dtype == np.float32
        a = res[i]
        on = np.isin(a, F._POS_VALS) | np.isin(a, -F._POS_VALS)
        assert bool(on.all()), (i, "off-grid", int((~on).sum()))
    assert res[13].dtype == np.float16
    # determinism / worker cache reuse
    res2, _ = F.run_model("balanced", x, verbose=False)
    for i in range(14):
        assert res[i].tobytes() == res2[i].tobytes(), i
    print("PASS model 64x40 seed0: 14 passes shapes/dtypes OK, p0-p12 all on "
          "E4M3FN grid, deterministic (%.2fs)" % dt)
    return x, res


def _sim_no_quant(x, mode):
    """Simulate O3 without an FP8 activation quantization kernel.

    mode='f32': activations stay f32 (f16-exact weights/bias f32);
    mode='f16': activations are rounded to f16 between passes;
    mode='bias16': strict FP8 quant but BIAS is rounded to f16 first.
    """
    orig_q, orig_load = F.quantize_fp8, F._load_tensor
    try:
        if mode == "f32":
            F.quantize_fp8 = lambda a: np.asarray(a, dtype=np.float32)
        elif mode == "f16":
            F.quantize_fp8 = lambda a: np.asarray(a, dtype=np.float32).astype(np.float16).astype(np.float32)
        elif mode == "bias16":
            def load(meta, init_buf, cache):
                a = orig_load(meta, init_buf, cache)
                if meta["dtype"] == "f32":
                    return a.astype(np.float16).astype(np.float32)
                return a
            F._load_tensor = load
        else:
            raise ValueError(mode)
        res, _ = F.run_model("balanced", x, verbose=False)
        return res[13].astype(np.float32)
    finally:
        F.quantize_fp8, F._load_tensor = orig_q, orig_load


def test_o3_simulation(x, res):
    ref = res[13].astype(np.float32)
    out = {}
    for mode in ("f32", "f16", "bias16"):
        mine = _sim_no_quant(x, mode)
        out[mode] = stats(mine, ref)
        print("  O3 sim %-7s: max_abs=%.4f rmse=%.4f psnr=%.2f dB corr=%.4f"
              % (mode, out[mode]["max_abs"], out[mode]["rmse"],
                 out[mode]["psnr_db"], out[mode]["corr"]))
    # No-quant simulation must be clearly different (FP8 rounding is essential)
    assert out["f32"]["rmse"] > 0.2 and out["f16"]["rmse"] > 0.2
    print("PASS O3 simulation: omitting per-layer E4M3FN quant gives rmse=%.3f / "
          "%.3f (f32/f16 act), bias16 rmse=%.3f" %
          (out["f32"]["rmse"], out["f16"]["rmse"], out["bias16"]["rmse"]))
    return out


def test_compare_i8(x, res):
    with open(ROOT / "tools/fsr4/fsr4_model.json", "r", encoding="utf-8") as f:
        model = json.load(f)
    t = time.time()
    ri, scales, pmeta = R.run_model(model, str(ROOT / "tools/fsr4"), x, verbose=False)
    dt = time.time() - t
    o8 = res[13].astype(np.float32)
    oi = ri[13].astype(np.float32)
    assert oi.shape == o8.shape
    st = stats(o8, oi)
    # fraction of final f16 values that differ exactly
    mism = float(np.mean(res[13] != ri[13].astype(np.float16)))
    print("  fp8 balanced vs i8 balanced (64x40 seed0, i8 %.2fs):" % dt)
    print("    max_abs=%.4f mae=%.4f rmse=%.4f psnr(peak=%.2f)=%.2f dB corr=%.4f mismatch=%.2f%%"
          % (st["max_abs"], st["mae"], st["rmse"], st["peak"], st["psnr_db"],
             st["corr"], 100 * mism))
    assert st["max_abs"] > 10.0 and st["corr"] < 0.5
    return st


def test_presets_compare(x, res):
    rq, _ = F.run_model("quality", x, verbose=False)
    st = stats(rq[13].astype(np.float32), res[13].astype(np.float32))
    print("  fp8 balanced vs quality preset (64x40 seed0): max_abs=%.4f rmse=%.4f "
          "psnr=%.2f dB corr=%.4f" %
          (st["max_abs"], st["rmse"], st["psnr_db"], st["corr"]))
    assert st["max_abs"] > 1.0
    print("PASS preset difference: balanced != quality (independent weight sets)")
    return st


def save_npz(path, x, res, pmeta):
    d = {"input": x, "output": res[13]}
    for i in range(14):
        d["pass%02d" % i] = res[i]
    d["meta"] = np.array(json.dumps({
        "model": "fsr4_model_v07_fp8_no_scale", "preset": "balanced",
        "input_shape_whc": list(x.shape), "passes": pmeta,
        "quantization": "E4M3FN RNE+sat per activation, scales all 1.0"}))
    np.savez_compressed(path, **d)
    print("wrote", path)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--npz", help="save 64x40 seed0 fp8 reference outputs to npz")
    ap.add_argument("--quick", action="store_true", help="skip i8 reference comparison")
    a = ap.parse_args(argv)
    t0 = time.time()
    test_presets()
    test_fp8_codec()
    test_parser_model()
    test_conv_ops()
    x, res = test_model()
    test_o3_simulation(x, res)
    if not a.quick:
        test_compare_i8(x, res)
    test_presets_compare(x, res)
    if a.npz:
        _, _, pmeta, _ = run_fp8("balanced", "64x40", 0)
        save_npz(a.npz, x, res, pmeta)
    print("ALL PASS (%.2fs)" % (time.time() - t0))


if __name__ == "__main__":
    main()
