#!/usr/bin/env python3
"""FSR 4.0.2 ``fp8_no_scale`` model -> O3/xmnpu mapping & feasibility (task-26).

This module is intentionally independent of the shared graph compiler /
full-chain pipeline (no edits to xmnpu_graph_compiler.py, xmnpu_fsr402_full.py,
xmnpu_fsr402_body_e2e.py or review.py).  It provides:

  * PASS_PLAN: per-pass mapping of the 14-pass fp8 model onto existing xmnpu
    kernels (f16 exactconv / stock conv / dense cvt / phase / gather / elem /
    tile) and the missing kernels;
  * weight decoding check: every E4M3FN weight decodes losslessly to f16 (all
    3-bit mantissa values are an exact subset of IEEE fp16), while biases are
    f32 and 1527/1544 are NOT representable in f16;
  * O3 simulations that quantify what happens if the (currently missing)
    device-side E4M3FN activation quantization kernel is omitted:
      - f32 activation storage (no per-layer FP8 rounding),
      - f16 activation storage (no per-layer FP8 rounding),
      - strict FP8 model but biases rounded to f16;
  * product-bound analysis for f32 accumulation in f16 exactconv versus the
    WMMA F32 accumulator;
  * CLI: ``--plan``, ``--sim``, ``--w/--h/--seed/--preset``.

Conclusion (see notes/xmnpu-fp8-model.md):
  * Offline strict reference is implemented in tools/fsr4/fsr4_ref_fp8.py;
  * weights can be converted FP8 -> f16 losslessly, so no weight requantization
    is needed; f32 biases must stay f32;
  * a strict O3 port is blocked by one missing kernel -- E4M3FN activation
    quantization (f32 -> E4M3FN RNE/saturate, represented as f16 grid values) --
    plus f16 dense-3x3 / f16 exactconv variants and f16 CT2D variants;
  * omitting FP8 activation rounding gives rmse ~0.56 (maxabs ~10) on 64x40,
    so f16-only approximation is not acceptable for model-faithful execution;
  * re-encoding FP8 to i8 is NOT semantics-preserving (E4M3FN spans 2^17
    dynamic range with 3-bit relative precision; an affine int8 grid cannot
    represent it).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "tools", ROOT / "tools" / "fsr4"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import fsr4_ref_fp8 as F          # noqa: E402
import parse_hlsl_fp8 as P        # noqa: E402

# Per-pass mapping.  "o3" lists the kernel/op family; "missing" lists what is
# not available today on O3/xmnpu.
PASS_PLAN = [
    dict(p=0, op="Conv2D_k2s2b (f16 7->16, k2s2)", act="f16 in, f16 w, f32 bias, fp8 out",
         o3="gather f16 ch7->16 (stock gatherHalfTmaSt) + phase_deint_f16 (4 phases) + "
            "exactconv f16 p4 C16 OC16 bias=False + elem_affine f32 bias + FP8 quant",
         missing="FP8 E4M3FN quant kernel"),
    dict(p=1, op="ConvNextBlock (16->16)", act="fp8 in/w, f32 bias, fp8 out",
         o3="dense 3x3 f16 pad1 + f32 bias; 1x1 exactconv f16 C16 OC32 + bias + ReLU(clamp0); "
            "1x1 exactconv f16 C32 OC16 + bias + residual; FP8 quant after each",
         missing="FP8 quant; f16 3x3 graph conv (stock convSplitHW exists, no GC node); "
                 "f16 exactconv C16 OC32 / C32 OC16 specs"),
    dict(p=2, op="ConvNextBlock (16->16)", act="fp8 in/w, f32 bias, fp8 out",
         o3="same as p1", missing="same as p1"),
    dict(p=3, op="FusedConv2D_k2s2b_QuantizedOutput (16->32)", act="fp8 in/w, f32 bias, fp8 out",
         o3="phase_deint_f16 + exactconv f16 p4 C16 OC32 bias=False + elem_affine f32 bias + FP8 quant",
         missing="FP8 quant; f16 exactconv p4 C16 OC32"),
    dict(p=4, op="FasterNetBlock<32,1>", act="fp8 in/w, f32 bias, fp8 out",
         o3="partial 3x3 f16 16->16 (ch0..15) + copy input16..31; expand 1x1 C32 OC64 + bias + ReLU; "
            "contract 1x1 C64 OC32 + bias + residual; FP8 quant after partial/expand/contract",
         missing="FP8 quant; f16 3x3; concat/split or zero-padded 1x1 weights; "
                 "f16 exactconv C32 OC64 / C64 OC32"),
    dict(p=5, op="FasterNetBlock<32,1>", act="fp8 in/w, f32 bias, fp8 out",
         o3="same as p4", missing="same as p4"),
    dict(p=6, op="FusedConv2D_k2s2b_QuantizedOutput (32->64)", act="fp8 in/w, f32 bias, fp8 out",
         o3="phase_deint_f16 + exactconv f16 p4 C32 OC64 bias=False + elem_affine f32 bias + FP8 quant",
         missing="FP8 quant; f16 exactconv p4 C32 OC64"),
    dict(p=7, op="FasterNetBlock<64,2>", act="fp8 in/w, f32 bias, fp8 out",
         o3="2 groups 3x3 f16 16->16 (ch0..15,16..31) + copy input32..63; expand 1x1 C64 OC128 + bias + "
            "ReLU; contract 1x1 C128 OC64 + bias + residual; FP8 quant",
         missing="FP8 quant; f16 3x3 (2 groups); concat/split or block-diagonal 1x1; "
                 "f16 exactconv C64 OC128 / C128 OC64"),
    dict(p=8, op="FasterNetBlock<64,2>", act="fp8 in/w, f32 bias, fp8 out",
         o3="same as p7", missing="same as p7"),
    dict(p=9, op="FNB_CT2D_ADD<64,2> (CT2D 64->32 + skip)", act="fp8 in/w, f32 bias, fp8 out",
         o3="FNB body (as p7) -> q_fnb FP8; CT2D 2x2s2 C64 OC32 as 4x 1x1 exactconv f16 C64 OC32 "
            "+ phase_int_f16 (or a f16 CT2D kernel) + f32 bias + skip add (elem) + FP8 quant",
         missing="FP8 quant; f16 3x3; f16 exactconv C64 OC32; f16 CT2D/phase_int route"),
    dict(p=10, op="FasterNetBlock<32,1>", act="fp8 in/w, f32 bias, fp8 out",
         o3="same as p4", missing="same as p4"),
    dict(p=11, op="FNB_CT2D_ADD<32,1> (CT2D 32->16 + skip)", act="fp8 in/w, f32 bias, fp8 out",
         o3="FNB body (as p4) -> q_fnb FP8; 4x 1x1 exactconv f16 C32 OC16 + phase_int_f16 + f32 bias + "
            "skip add + FP8 quant",
         missing="FP8 quant; f16 3x3; f16 exactconv C32 OC16; f16 CT2D/phase_int route"),
    dict(p=12, op="ConvNextBlock (16->16)", act="fp8 in/w, f32 bias, fp8 out",
         o3="same as p1", missing="same as p1"),
    dict(p=13, op="CNB_CT2D<8> (CNB 16->16 + CT2D 16->8, f16 out)", act="fp8 in/w, f32 bias, f16 out",
         o3="CNB body as p1 (no final FP8 quant on CT2D output); 4x 1x1 exactconv f16 C16 OC8 + "
            "phase_int_f16 + f32 bias -> f16 output (no FP8 quant needed for the final cast)",
         missing="f16 3x3; f16 exactconv C16 OC8; f16 CT2D/phase_int route"),
]

MISSING_SUMMARY = {
    "fp8_quant_kernel": "device-side f32 -> E4M3FN (RNE, saturate 448) quantizer; "
                        "required after every pass 0..12 (and partial/expand/contract inside blocks)",
    "f16_3x3": "f16 dense 3x3 pad1 conv as a graph node or new exactconv kernel "
               "(stock convSplitHW supports it in raw runner, not wired in GC)",
    "f16_exactconv_variants": "f16 exactconv specs C16->OC32, C32->OC64, C32->OC16, C64->OC32, "
                              "C16->OC8, C32->OC64, C64->OC128, C128->OC64, C64->OC32; "
                              "bias must stay f32 (use bias=False + elem_affine)",
    "f16_ct2d": "CT2D 2x2s2 C64->32, C32->16, C16->8 in f16 (4-phase 1x1 + phase_int or new CT2D kernel)",
}


def product_bound(k):
    """Worst-case |sum| of k products of two E4M3FN values (max 448)."""
    return k * 448.0 * 448.0


def decode_all_weights(preset="balanced"):
    """Return (weights_f16_exact, bias_stats) for all parsed tensors."""
    parsed = P.parse_file()
    buf = P.load_initializers(preset)
    n_w = n_w_f16_exact = 0
    n_bias = n_bias_inexact = 0
    for i in range(14):
        e = parsed["passes"][i]
        for w in e["weights"]:
            if w["dtype"] == "fp8":
                a = F.decode_fp8(P.extract_tensor(w, buf))
                n_w += a.size
                n_w_f16_exact += int((a.astype(np.float16).astype(np.float32) == a).sum())
        for b in e["biases"]:
            a = P.extract_tensor(b, buf)
            n_bias += a.size
            n_bias_inexact += int((a.astype(np.float16).astype(np.float32) != a).sum())
    return dict(fp8_weight_elems=n_w, fp8_weight_f16_exact=n_w_f16_exact,
                bias_elems=n_bias, bias_f16_inexact=n_bias_inexact,
                preset=preset, blob_bytes=len(buf))


def _simulate_no_quant(x, mode):
    """mode in {'f32','f16','bias16'} (see test_xmnpu_fsr4_fp8.py)."""
    orig_q, orig_load = F.quantize_fp8, F._load_tensor
    try:
        if mode == "f32":
            F.quantize_fp8 = lambda a: np.asarray(a, dtype=np.float32)
        elif mode == "f16":
            F.quantize_fp8 = lambda a: (np.asarray(a, dtype=np.float32)
                                        .astype(np.float16).astype(np.float32))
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


def diff_stats(a, b):
    a = np.asarray(a, dtype=np.float32)
    b = np.asarray(b, dtype=np.float32)
    d = a - b
    mse = float(np.mean(d * d))
    peak = float(np.max(np.abs(b))) or 1.0
    psnr = 10.0 * math.log10(peak * peak / mse) if mse > 0 else float("inf")
    return dict(max_abs=float(np.max(np.abs(d))), mae=float(np.mean(np.abs(d))),
                rmse=math.sqrt(mse), psnr_db=psnr, peak=peak,
                corr=float(np.corrcoef(a.ravel(), b.ravel())[0, 1]))


def simulate(shape="64x40", seed=0, preset="balanced", verbose=True):
    wh = {"64x40": (64, 40), "128x80": (128, 80), "320x240": (320, 240)}
    w, h = wh[shape]
    x = F.make_input(w, h, seed)
    strict, _ = F.run_model(preset, x, verbose=False)
    ref = strict[13].astype(np.float32)
    out = {"shape": shape, "seed": seed, "preset": preset, "strict_rms":
           float(np.sqrt(np.mean(ref ** 2))), "strict_min": float(ref.min()),
           "strict_max": float(ref.max())}
    for mode in ("f32", "f16", "bias16"):
        out[mode] = diff_stats(_simulate_no_quant(x, mode), ref)
    if verbose:
        print("strict fp8 output: range %.3f..%.3f rms %.3f (peak=%.2f)"
              % (out["strict_min"], out["strict_max"], out["strict_rms"],
                 float(np.max(np.abs(ref)))))
        for mode in ("f32", "f16", "bias16"):
            s = out[mode]
            print("  O3 sim %-7s max_abs=%.4f mae=%.4f rmse=%.4f psnr=%.2f dB corr=%.4f"
                  % (mode, s["max_abs"], s["mae"], s["rmse"], s["psnr_db"], s["corr"]))
    return out


def print_plan():
    for row in PASS_PLAN:
        print("p%02d %-46s | %s" % (row["p"], row["op"], row["act"]))
        print("    O3 : %s" % row["o3"])
        print("    gap: %s" % row["missing"])
    print("\nMissing kernel families:")
    for k, v in MISSING_SUMMARY.items():
        print("  * %s: %s" % (k, v))
    print("\nWorst-case |sum| vs f32 exact integer limit 2^24 (16777216):")
    for k in (16, 32, 64, 128, 144, 256, 576):
        b = product_bound(k)
        print("  K=%-4d %12.0f  %s" % (k, b, "exact" if b < 2 ** 24 else "can exceed 2^24"))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--plan", action="store_true", help="print O3 pass mapping")
    ap.add_argument("--sim", action="store_true", help="run O3 no-FP8-quant simulations")
    ap.add_argument("--weights", action="store_true", help="check FP8->f16 weight exactness")
    ap.add_argument("--all", action="store_true", help="plan + weights + sim")
    ap.add_argument("--shape", default="64x40", choices=("64x40", "128x80", "320x240"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--preset", default="balanced", choices=P.PRESETS)
    ap.add_argument("--json", help="write simulation result json")
    a = ap.parse_args(argv)
    if not (a.plan or a.sim or a.weights or a.all or a.json):
        a.all = True
    if a.plan or a.all:
        print_plan()
    if a.weights or a.all:
        print("\nWeights:", json.dumps(decode_all_weights(a.preset), indent=2))
    out = None
    if a.sim or a.all or a.json:
        print("\nSimulation:")
        out = simulate(a.shape, a.seed, a.preset)
        if a.json:
            Path(a.json).write_text(json.dumps(out, indent=2), encoding="utf-8")
            print("wrote", a.json)


if __name__ == "__main__":
    main()
