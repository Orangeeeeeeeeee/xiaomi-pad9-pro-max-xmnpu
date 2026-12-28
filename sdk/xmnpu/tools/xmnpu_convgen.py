#!/usr/bin/env python3
"""xmnpu_convgen.py — generic f16 Conv / GEMM / GAP-classifier helpers for the
legacy xmnpu_graph_compiler (kc-conv, team task-40).

The helpers emit *legacy* xkg IR fragments (node dicts + constant buffer
declarations) that `tools/xmnpu_graph_compiler.py` compiles/interpreted without
any graph-compiler modification.  Only already device-verified primitives are
used:

   * `conv`     — stock convSplitHW, f16; requires C%16==0, OC in {1,2,4,8}
                  or OC%16==0, KH==KW, stride=dilation=group=1, pad symmetric
                  scalar, and p5+p6+p7 < 0x80000 (512 KiB; p7 = weight buffer;
                  device-confirmed 2026-12-21 notes/xmnpu-m1-report.md §8.1).
  * `copy2d`   — self-hosted tile demo_add_f16_copy.elf strided 2D copy
                 (element-unit offsets/strides, auto-split at 512 elements per
                 segment); also used for zero padding, channel padding,
                 halo-row slicing, output stitching and stride downsampling.
  * `tile_add_f16` — self-hosted tile demo_add_f16_add.elf for bias Add.

Canonical f16 convolution pipeline (all in one helper):

  1. channel-pad C -> C_pad = align16(C) (zero channels); if the caller
     passes C_pad explicitly, `x` is already physical NHWC [H,W,C_pad] with
     zero-padded channels and this copy is skipped (kc-ir Lowerer mode);
  2. dense-weight expansion: group/depthwise -> zero block-diagonal dense
     [OC_pad, KH_eff, KW_eff, C_pad]; dilation -> zero-inserted taps;
     padding to square K = max(KH_eff, KW_eff) with weights kept at the
     top-left; regular NHWC zero-padding buffer X_pad of shape
     [H + pt + pb + (K-KH_eff), W + pl + pr + (K-KW_eff), C_pad];
  3. full-resolution stride-1 convolution (pad=0) on X_pad -> F
     [Hf, Wf, OC_pad]; rows are split into bands such that each conv node
     satisfies p5+p6+p7 < 0x80000; chunk input halos are copy2d-sliced from X_pad
     and chunk outputs stitched back into F by copy2d.  If even one output row
     exceeds the limit (large p7 weights such as depthwise 192->192 or GEMM
     1280->1000), output channels are additionally split into 16-aligned
     `oc_chunks`; each chunk packs its own dense weight buffer and the partial
     [oh,Wf,ocw] outputs are interleaved back into F by per-pixel copy2d;
  4. stride/dilation-aware downsample + OC slice via copy2d F -> out.
     Default: compact NHWC f16 [OH, OW, OC] (one node for stride=1 and
     OC_pad==OC; per-output-column nodes otherwise). If the caller passes
     OC_pad explicitly (kc-ir physical mode), out is NHWC [OH, OW, OC_pad]
     with zero padded channels and no slice; callers read the first OC
     channels of each pixel;
  5. optional bias: repeated f16 bias buffer + `tile_add_f16` node
     `out = conv_out + bias` (fp16 add, no bias inside stock f16 conv).

Because the stock conv is stride-1 only, stride>1 executes a full-resolution
conv and samples rows/columns on write-back.  That is correct (and cheap for
small P1 models) but costs `(sh*sw)`x more conv MACs than true strided conv;
`stats['exec_macs']` reports the actual cost.  Depthwise/group expansion is
also dense (zero weights): correctness first, wall-clock/plan size may be
upscaled; stats expose `weight_bytes`, `exec_macs`, `dense_ratio_num/den`.

Every helper also has a `lower_*` ctx wrapper for kc-ir:
    lower_conv(ctx, *, out, x, w_np, bias_f16, H, W, C, OC, KH, KW,
               strides=(1,1), dilations=(1,1), pads=(0,0,0,0), group=1,
               dtype="f16", C_pad=None, OC_pad=None, emit_bias=False, **kw)
    lower_gemm(ctx, *, out, x, w_np, bias_f16, M, K, N, dtype="f16",
               H=None, W=None, C_pad=None, emit_bias=None, **kw)
    lower_gap_classifier(ctx, *, out, x, w_cn, bias_f16, H, W, C, N,
                         dtype="f16", **kw)

lower_conv defaults to emit_bias=False (add the bias buffer with kc-ir's
external `_bias_broadcast` Add). lower_gemm with C_pad + H/W treats x as a
physical NHWC [1,H,W,C_pad] flatten view and emits a full-window conv; the
  fallback lowers oversized weights (including GEMM N=1280->1000) via the same
  row + 16-aligned OC chunking; it still needs one output row and the smallest
  16-channel OC chunk to satisfy p5+p6+p7 < 0x80000 (no W/column chunking with
  partial-sum accumulation yet). lower_gemm without C_pad is
the compact gemm_f16 path. lower_gemm auto-selects trans_b for [K,N]/[N,K]
weights (square defaults to [K,N]).

`ctx` supports (in order): `add_input(dict)` / `add_node(dict)`; kc-ir
Lowerer's `_add_input(name, bytes, init)` / `_emit(op, in_list, out, **kw)`;
otherwise plain `.inputs` (or `.ir_inputs`) and `.nodes` list appends.

The returned fragment is

    {"input": x_name, "output": out_name,
     "inputs": [{"name": ..., "bytes": ..., "init": "hex:..."} ...],
     "nodes":  [{"op": "conv"/"copy2d"/"tile_add_f16", ...} ...],
     "outputs": [out_name],
     "stats": {...}}

`inputs` contains only *new constant* buffer declarations (packed weights
under name `out+"__w"`, repeated bias under `out+"__bias"`); activation input
`x` is not declared by the helper (the caller supplies it as a graph input or
producer).  All internal buffer names are derived from `out`, so **out must be
unique within the graph**.  Weights are declared in the physical stock f16
layout `[C_pad/16][K][K][OC_pad][16]` (identical to
xmnpu_graph_compiler._conv_pack_weights for C_pad%16==0) so both the legacy
compiler and kc-ir's in-file emitter can load them via `--in-file`.  `stats`
reports geometry/cost/guard numbers (`C_pad`, `OC_pad`, `out_phys_c`,
`input_phys_c`, `padded_output`, `needs_channel_copy`, `K`, `OH`, `OW`,
  `weight_bytes`, `exec_macs`, `n_chunks`, `chunks`, `n_oc_chunks`, `oc_chunks`,
  `max_weight_chunk_bytes`, `p5`/`p6`/`p7`, `nodes_emitted`, `constants_emitted`, ...).

Public API summary
------------------
ConvGenError
align(x, a)
align16(x) / oc_pad(OC)
normalize_pads(pads)
estimate_conv_f16(H, W, C, OC, KH, KW, *, stride=1, dilation=1, pads=0,
                  group=1, bias=None, C_pad=None, OC_pad=None,
                  allow_large=False, **limits) -> dict
conv_f16(x, out, H, W, C, OC, weight, *, KH=None, KW=None, bias=None,
         stride=1, dilation=1, pads=0, group=1, dtype="f16",
         C_pad=None, OC_pad=None, weight_layout="oihw", emit_bias=True,
         allow_large=False, max_weight_bytes=..., max_exec_macs=...,
         max_scratch_bytes=..., max_plan_nodes=None) -> dict
gemm_f16(x, out, M, K, N, weight, *, bias=None, trans_b=False, ...) -> dict
gap_classifier_params(H, W, C, N, *, dtype="f16") -> dict
gap_classifier_weights(weight_cn, H, W, dtype=np.float16) -> np.ndarray
gap_classifier_f16(x, out, H, W, C, N, weight_cn, *, bias=None, ...) -> dict
lower_conv(ctx, *, out, x, w_np, bias_f16, H, W, C, OC, KH, KW,
           strides=(1,1), dilations=(1,1), pads=(0,0,0,0), group=1,
           dtype="f16", C_pad=None, OC_pad=None, emit_bias=False, **kw) -> dict
lower_gemm(ctx, *, out, x, w_np, bias_f16, M, K, N, dtype="f16",
           H=None, W=None, C_pad=None, emit_bias=None, **kw) -> dict
lower_gap_classifier(ctx, *, out, x, w_cn, bias_f16, H, W, C, N,
                     dtype="f16", **kw) -> dict

Conventions / limitations
-------------------------
* f16 compute only; f32/i8 not supported by this module.
* Default mode: `x` is NHWC physical f16 contiguous with *logical* C channels
  (the helper pads channels internally).  Outputs are NHWC f16 contiguous
  with OC logical channels (OC_pad slice applied; only OH*OW*OC f16 elements
  are meaningful; trailing bytes up to the graph buffer size are left
  zero/pad).  With `C_pad`/`OC_pad` (kc-ir physical mode) `x`/out are NHWC
  [H,W,C_pad]/[OH,OW,OC_pad] with zero pad channels; the helper writes the
  full padded output and performs no slice.
* weight layout "oihw": [OC, IC//group, KH, KW] (ONNX Conv weight layout).
  weight layout "ohwi": [OC, KH, KW, IC//group].  Values are cast to f16.
* bias is added after convolution via tile_add_f16 in fp16 (ONNX adds bias
  before final cast, so bias results may differ by ~1 f16 ULP from a fused
  reference); emit_bias=False returns the pre-bias output and a broadcast
  bias buffer descriptor for caller-managed Add.
* `max_weight_bytes` default 256 MiB, `max_exec_macs` default 100e9,
  `max_scratch_bytes` default 512 MiB (sum of helper-created buffers including
  weights, excluding the caller's x and other graph buffers); set
  `allow_large=True` or pass explicit limits to tune.  `gap_classifier_f16`
  also checks `max_weight_bytes` before materializing weights; for a 7x7
  1280->1000 MobileNetV2 classifier the full-window weight is ~126.4 MB
  (hex ~252.9 MB), so prefer kc-ir's GAP-pool + 1x1 path for that head and
  use `gap_classifier_params` for planning / `gap_classifier_f16` for small
  spatial sizes (e.g. pooled 1x1/2x2/4x4).
 * `p7` is the packed dense weight buffer OC_pad*K*K*C_pad*2 and is identical
   for every row chunk.  When full-OC p7 makes even a 1-row chunk exceed
   0x80000 (e.g. depthwise C=OC=192, or GEMM 1280->1000 with p7=2,580,480),
   `_plan_oc_chunks` splits OC_pad into maximal 16-aligned chunks whose
   per-chunk p7_c/p6_c fit; partial outputs are interleaved into F by
   copy2d (row bands are further kept at <=60000 pixels per copy node).
   OC chunking is transparent inside `conv_f16`/`lower_conv`/`lower_gemm`;
   callers still pass the full logical OC/N.
 * Row and OC chunking cannot reduce width-related memory.  If even a 1-row
   conv with a 16-channel OC chunk violates p5+p6+p7 < 0x80000, ConvGenError
   is raised (W/column chunking with partial-sum accumulation is not
   implemented; e.g. a full-window flatten GEMM over a very wide map whose
   p5 alone is too large cannot be lowered by this helper).
 * `conv_f16` return: single-OC fragment has top-level `weight_hex` (legacy
   deterministic hex string) and `weight_buffer`; multi-OC fragment has
   `weight_hex=None`, `weight_buffer=None`, `weight_hexes`/`weight_buffers`
   lists and declares one packed weight buffer per OC chunk.  Stats always
   expose `oc_chunks` (full per-chunk geometry/weight sizes) and
   `n_oc_chunks`; `weight_hex` strings are intentionally kept out of stats.
* K>5 (e.g. 7x7) and some OC tail paths are supported mathematically by the
  stock kernel layout and validated by the local interpreter, but 7x7/non-square/
  dilation/group device runs are not covered by the old single-kernel probes;
  treat them as local-verified until a real-device regression is recorded.
* Local plan preflight: both a direct conv_f16 fragment plan and a plan
  produced by kc-ir's Lowerer on a synthetic asym-pad stride-2 conv+bias model
  pass `tools/xmnpu_preflight.py --allow-waiver --elf-root <dir>` with 0
  unwaived findings (waived = baseline ELF ISA findings; no zero-extent TMA).
  The earlier Lowerer zero-row-stride bias copy (`src_row=0`) was fixed on
  the kc-ir side after this was reported (2026-12-21).
"""
from __future__ import annotations

import copy
import inspect
import math
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

__all__ = [
    "ConvGenError", "align", "align16", "oc_pad", "normalize_pads",
    "estimate_conv_f16", "estimate_gemm_f16", "conv_f16", "gemm_f16",
    "gemm_f16_limits",
    "gap_classifier_params", "gap_classifier_weights", "gap_classifier_f16",
    "lower_conv", "lower_gemm", "lower_gap_classifier",
    "MAX_WEIGHT_BYTES", "MAX_EXEC_MACS", "MAX_SCRATCH_BYTES", "CONV_MEM_LIMIT",
]

# Legacy graph compiler limits (see xmnpu_graph_compiler._conv_mem_check).
CONV_MEM_LIMIT = 0x80000
MAX_WEIGHT_BYTES = 256 * 1024 * 1024
MAX_EXEC_MACS = 100_000_000_000
MAX_SCRATCH_BYTES = 512 * 1024 * 1024

# ---------------------------------------------------------------------------

class ConvGenError(ValueError):
    """Raised for unsupported Conv/GEMM shapes or guard-limit violations."""


def align(x: int, a: int) -> int:
    return ((int(x) + a - 1) // a) * a


def align16(x: int) -> int:
    return align(x, 16)


def oc_pad(oc: int) -> int:
    """Smallest legal stock f16 OC >= oc: {1,2,4,8} or 16-multiple."""
    oc = int(oc)
    if oc <= 0:
        raise ConvGenError("OC must be positive, got %r" % (oc,))
    if oc <= 8:
        # {1,2,4,8}: round up to the next legal power-of-two size.
        for v in (1, 2, 4, 8):
            if oc <= v:
                return v
        return 8
    if oc % 16 == 0:
        return oc
    return align16(oc)


def _is_seq(v) -> bool:
    return isinstance(v, (tuple, list, np.ndarray))


def _pair(v, name: str) -> Tuple[int, int]:
    if _is_seq(v):
        if len(v) != 2:
            raise ConvGenError("%s must have 2 values, got %r" % (name, v))
        return int(v[0]), int(v[1])
    return int(v), int(v)


def normalize_pads(pads) -> Tuple[int, int, int, int]:
    """Return (top, left, bottom, right) from int / 2-tuple / ONNX 4-tuple."""
    if pads is None:
        return (0, 0, 0, 0)
    if _is_seq(pads):
        if len(pads) == 2:
            ph, pw = int(pads[0]), int(pads[1])
            return (ph, pw, ph, pw)
        if len(pads) == 4:
            return tuple(int(v) for v in pads)  # type: ignore[return-value]
        raise ConvGenError("pads must be int, 2-tuple or 4-tuple (t,l,b,r), got %r" % (pads,))
    p = int(pads)
    return (p, p, p, p)


def _norm_limits(max_weight_bytes=None, max_exec_macs=None, max_scratch_bytes=None,
                 max_plan_nodes=None, allow_large=False, **extra):
    if extra:
        raise ConvGenError("unknown convgen keyword argument(s): %s"
                           % ", ".join(sorted(extra)))
    lim = {
        "max_weight_bytes": MAX_WEIGHT_BYTES if max_weight_bytes is None else int(max_weight_bytes),
        "max_exec_macs": MAX_EXEC_MACS if max_exec_macs is None else int(max_exec_macs),
        "max_scratch_bytes": MAX_SCRATCH_BYTES if max_scratch_bytes is None else int(max_scratch_bytes),
        "max_plan_nodes": None if max_plan_nodes is None else int(max_plan_nodes),
        "allow_large": bool(allow_large),
    }
    lim.update(extra)
    return lim


def _conv_pack_weights_f16(w_padded: np.ndarray, K: int, Cpad: int, OCpad: int) -> bytes:
    """Padded logical [OCpad, K, K, Cpad] f16 -> stock packed layout
    [Cpad/16][K][K][OCpad][16]."""
    w = np.ascontiguousarray(w_padded, dtype=np.float16)
    if w.shape != (OCpad, K, K, Cpad):
        raise ConvGenError("internal weight shape mismatch: %r" % (w.shape,))
    if Cpad % 16 != 0:
        raise ConvGenError("internal Cpad=%d not 16-aligned" % Cpad)
    wf = w.reshape(OCpad, K, K, Cpad // 16, 16)
    return np.ascontiguousarray(wf.transpose(3, 1, 2, 0, 4)).tobytes()


# ---------------------------------------------------------------------------
# Conv geometry / planning / guard
# ---------------------------------------------------------------------------

def _plan_conv_geometry(H, W, C, OC, KH, KW, *, stride=1, dilation=1, pads=0,
                        group=1, C_pad=None, OC_pad=None):
    H, W, C, OC, KH, KW = (int(H), int(W), int(C), int(OC), int(KH), int(KW))
    group = int(group)
    sh, sw = _pair(stride, "stride")
    dh, dw = _pair(dilation, "dilation")
    pt, pl, pb, pr = normalize_pads(pads)
    if min(H, W, C, OC, KH, KW) <= 0:
        raise ConvGenError("all dimensions/kernel sizes must be positive (H=%d W=%d C=%d OC=%d KH=%d KW=%d)"
                           % (H, W, C, OC, KH, KW))
    if min(sh, sw, dh, dw) <= 0:
        raise ConvGenError("stride/dilation must be positive: stride=(%d,%d) dilation=(%d,%d)"
                           % (sh, sw, dh, dw))
    if min(pt, pl, pb, pr) < 0:
        raise ConvGenError("negative pads are unsupported: pads=(%d,%d,%d,%d)"
                           % (pt, pl, pb, pr))
    if group <= 0 or C % group != 0 or OC % group != 0:
        raise ConvGenError("group=%d must divide C=%d and OC=%d" % (group, C, OC))

    kh_eff = (KH - 1) * dh + 1
    kw_eff = (KW - 1) * dw + 1
    h_pad = H + pt + pb
    w_pad = W + pl + pr
    if h_pad < kh_eff or w_pad < kw_eff:
        raise ConvGenError("padded input %dx%d smaller than effective kernel %dx%d"
                           % (h_pad, w_pad, kh_eff, kw_eff))
    OH = (h_pad - kh_eff) // sh + 1
    OW = (w_pad - kw_eff) // sw + 1
    if OH <= 0 or OW <= 0:
        raise ConvGenError("empty output: OH=%d OW=%d" % (OH, OW))

    if C_pad is None:
        Cpad = align16(C)
        needs_channel_copy = (Cpad != C)
    else:
        Cpad = int(C_pad)
        if Cpad < C or Cpad % 16 != 0:
            raise ConvGenError("C_pad=%d must be >= C=%d and 16-aligned" % (Cpad, C))
        needs_channel_copy = False
    if OC_pad is None:
        OCpad = oc_pad(OC)
        padded_output = False
    else:
        OCpad = int(OC_pad)
        if OCpad < OC or not (OCpad in (1, 2, 4, 8) or OCpad % 16 == 0):
            raise ConvGenError("OC_pad=%d must be >= OC=%d and in {1,2,4,8} or a 16-multiple"
                               % (OCpad, OC))
        padded_output = True
    out_c = OCpad if padded_output else OC
    K = max(kh_eff, kw_eff)
    # Canonical zero-padded input for (pad=0, stride=1, KxK) conv.
    H2 = h_pad + (K - kh_eff)
    W2 = w_pad + (K - kw_eff)
    Hf = H2 - K + 1   # = h_pad - kh_eff + 1  (full-res output rows before stride)
    Wf = W2 - K + 1   # = w_pad - kw_eff + 1
    if Hf != OH and (Hf - 1) // sh + 1 != OH:
        # Should never happen; keep as a sanity guard.
        raise ConvGenError("internal output mismatch Hf=%d OH=%d sh=%d" % (Hf, OH, sh))
    if Wf != OW and (Wf - 1) // sw + 1 != OW:
        raise ConvGenError("internal output mismatch Wf=%d OW=%d sw=%d" % (Wf, OW, sw))
    # task-54 geometry workaround: the canonical full-res conv is itself a
    # stock f16 convSplitHW node (input width W2, pad 0, output width Wf).
    # Device probes show that convs with OW>16 and OW%16!=0 corrupt output
    # tiles (notes/xmnpu-conv-geometry.md).  This also applies to K==1:
    # resnet18_v2 stage2_conv2 (1x1 stride2, C64->OC128, W=56) and
    # stage3_conv2 (1x1 stride2, C128->OC256, W=28) showed the same
    # 8-row x 16-col x 16-OC tile corruption (dump C 2026-12-21 22:30;
    # earlier K==1 probes only covered OC<=64).  K==1 small-width convs are
    # also affected at large OC: resnet18_v2 stage4_conv2 (1x1 stride2,
    # C256->OC512, W=14, dump D 2026-12-21 23:05; first bad buffer) and
    # squeezenet11 conv25 (1x1 C512->OC1000, W=13, all-NaN).  Single-node
    # probes (2026-12-21 23:22): K=1 W=14 aligned rowbytes fails at OC>=384
    # and H>=11, passes at W=16 aligned (H=10 OC=512 Q8) and W=13/15;
    # W=14 H=11 OC=256/320/352/448 pass (non-monotonic OC boundary), so
    # right-pad every non-aligned K==1 width (not only Wf>16).  Right-pad
    # the canonical input so the conv output width becomes align16(Wf);
    # downstream copies keep using the physical row stride W_conv and
    # sample only the logical first Wf columns (and OW outputs after
    # stride).
    # K>=2 small-width squares are unsafe too: squeezenet11 conv21/conv24
    # (3x3 pad1, H=13 W=13 C64 OC256, unpadded) dumped Inf/NaN on device
    # (dump T 2026-12-22 00:09) and single-node probe G2 failed 36.2%,
    # while width-padded G3/G4 passed exact; C48/OC192 (G1) and C64/OC64
    # (G5) happened to pass, so the small-width exemption is not a safe
    # predicate.  Right-pad every K>=1 square conv with Wf%16!=0.
    width_pad = 0
    if Wf % 16 != 0:
        width_pad = (-int(Wf)) % 16
    W_conv = Wf + width_pad
    W_canon = W2 + width_pad

    weight_elems = OCpad * K * K * Cpad
    weight_bytes = weight_elems * 2
    # True conv MACs (logical) vs. canonical full-res conv MACs actually run.
    true_macs = int(OH) * int(OW) * int(OC) * int(KH * KW) * int(C // group)
    exec_macs = int(Hf) * int(W_conv) * int(Cpad) * int(OCpad) * int(K * K)
    dense_ratio_num = C // group if group > 1 else 1
    dense_ratio_den = 1  # ratio = OCpad*K*K*Cpad / (OH*OW*...*true) simplified below
    expansion = (int(Hf) * int(W_conv) * int(Cpad) * int(OCpad) * int(K * K))
    true_work = int(OH) * int(OW) * int(OC) * int(KH * KW) * int(C // group)
    return {
        "H": H, "W": W, "C": C, "OC": OC, "KH": KH, "KW": KW,
        "KH_eff": kh_eff, "KW_eff": kw_eff, "K": K,
        "C_pad": Cpad, "OC_pad": OCpad,
        "needs_channel_copy": needs_channel_copy,
        "padded_output": padded_output,
        "out_phys_c": out_c,
        "input_phys_c": Cpad if C_pad is not None else C,
        "stride": [sh, sw], "dilation": [dh, dw],
        "pads": [pt, pl, pb, pr], "group": group,
        "H_pad": h_pad, "W_pad": w_pad,
        "H_canon": H2, "W_canon": W_canon, "W_canon_logical": W2,
        "H_full": Hf, "W_full": W_conv, "W_full_logical": Wf,
        "width_pad": width_pad,
        "OH": OH, "OW": OW,
        "weight_elems": weight_elems, "weight_bytes": weight_bytes,
        "true_macs": true_macs, "exec_macs": exec_macs,
        "expansion_ratio": (float(exec_macs) / true_work) if true_work else 0.0,
        "input_bytes": H * W * C * 2,
        "input_phys_bytes": H * W * (Cpad if C_pad is not None else C) * 2,
        "output_bytes": OH * OW * OC * 2,
        "xpad_bytes": H2 * W_canon * Cpad * 2,
        "full_bytes": Hf * W_conv * OCpad * 2,
    }


def _conv_mem_ok(oh: int, Cpad: int, W2: int, Wf: int, OCpad: int, K: int) -> bool:
    hin = oh + K - 1
    p5 = hin * Cpad * align16(W2) * 2
    p6 = oh * align(OCpad * Wf * 2, 512)
    p7 = OCpad * K * K * Cpad * 2
    return p5 + p6 + p7 < CONV_MEM_LIMIT


def _conv_mem_stats(oh: int, Cpad: int, W2: int, Wf: int, OCpad: int, K: int):
    hin = oh + K - 1
    p5 = hin * Cpad * align16(W2) * 2
    p6 = oh * align(OCpad * Wf * 2, 512)
    p7 = OCpad * K * K * Cpad * 2
    return p5, p6, p7


def _plan_row_chunks(g: Dict[str, Any], oc_pad: Optional[int] = None) -> List[Dict[str, int]]:
    """Plan spatial-row bands for one output-channel width ``oc_pad``.

    Each returned band is one stock convSplitHW node with
    ``p5 + p6 + p7 < 0x80000`` (p7 is the packed dense weight size for this
    ``oc_pad``).  Raises ConvGenError when even a 1-row band exceeds smem.
    """
    Fh = g["H_full"]
    Cpad, W2, Wf, K = g["C_pad"], g["W_canon"], g["W_full"], g["K"]
    ocpad = g["OC_pad"] if oc_pad is None else int(oc_pad)
    if _conv_mem_ok(Fh, Cpad, W2, Wf, ocpad, K):
        p5, p6, p7 = _conv_mem_stats(Fh, Cpad, W2, Wf, ocpad, K)
        return [{"r0": 0, "oh": Fh, "hin": Fh + K - 1, "p5": p5, "p6": p6, "p7": p7}]
    if not _conv_mem_ok(1, Cpad, W2, Wf, ocpad, K):
        p5, p6, p7 = _conv_mem_stats(1, Cpad, W2, Wf, ocpad, K)
        raise ConvGenError(
            "conv row chunking cannot satisfy p5+p6+p7<0x80000: even 1 output row needs "
            "p5=%d p6=%d p7=%d (sum=%d) for W_canon=%d C_pad=%d OC_pad=%d K=%d"
            % (p5, p6, p7, p5 + p6 + p7, W2, Cpad, ocpad, K))
    lo, hi, best = 1, Fh, 1
    while lo <= hi:
        mid = (lo + hi) // 2
        if _conv_mem_ok(mid, Cpad, W2, Wf, ocpad, K):
            best = mid
            lo = mid + 1
        else:
            hi = mid - 1
    chunks = []
    r0 = 0
    while r0 < Fh:
        oh = min(best, Fh - r0)
        hin = oh + K - 1
        p5, p6, p7 = _conv_mem_stats(oh, Cpad, W2, Wf, ocpad, K)
        chunks.append({"r0": r0, "oh": oh, "hin": hin, "p5": p5, "p6": p6, "p7": p7})
        r0 += oh
    return chunks


_OC_CHUNK_POLICIES = ("greedy", "balanced")


def _oc_plan_for_width(g: Dict[str, Any], ocp_full: int, c0: int,
                       ocw: int) -> Dict[str, Any]:
    rows = _plan_row_chunks(g, ocw)
    return {"c0": c0, "oc_pad": ocw, "chunks": rows}


def _plan_oc_chunks(g: Dict[str, Any], policy: str = "greedy") -> List[Dict[str, Any]]:
    """Plan output-channel (OC) chunks and their spatial-row bands.

    Fast path: the full OC fits one spatial row -> one OC chunk with the
    usual row-chunk plan (identical node sequence to convgen v1).

    Overflow path: p7 (=OCpad*K*K*Cpad*2) and/or p6 alone exceed smem even
    for a 1-row conv.  Split output channels into 16-aligned chunks (each
    chunk's dense weights have p7_c=OCc*K*K*Cpad*2, p6_c=oh*align512(OCc*Wf*2))
    and row-split each chunk independently; chunk outputs are stitched into
    the full [Hf,Wf,OCpad] feature map by a per-pixel copy2d.

    ``policy`` only affects the overflow path; the fast path (and the
    default ``"greedy"``) is byte-identical to convgen v1.

    * ``"greedy"``: largest single 16-aligned chunk width that fits one row
      (all full-width chunks share it; the last chunk is the 16-aligned
      remainder).  Historically the only behaviour.
    * ``"balanced"``: enumerate 16-aligned chunk widths and pick the one
      minimising total conv nodes (sum of row bands over all OC chunks),
      then the number of OC chunks, then prefer the wider width.  Opt-in
      only; callers such as the rank-2 GEMM path may request it.

    Returns a list of dicts {"c0", "oc_pad", "chunks": [row bands]}.
    Raises ConvGenError if even a 16-channel OC chunk cannot fit one row.
    """
    if policy not in _OC_CHUNK_POLICIES:
        raise ConvGenError("oc_chunk_policy must be one of %r, got %r"
                           % (_OC_CHUNK_POLICIES, policy))
    ocp_full = g["OC_pad"]
    try:
        rows = _plan_row_chunks(g, ocp_full)
        return [{"c0": 0, "oc_pad": ocp_full, "chunks": rows}]
    except ConvGenError as full_err:
        if ocp_full % 16 != 0:
            raise
        Cpad, W2, Wf, K = g["C_pad"], g["W_canon"], g["W_full"], g["K"]
        if not _conv_mem_ok(1, Cpad, W2, Wf, 16, K):
            p5, p6, p7 = _conv_mem_stats(1, Cpad, W2, Wf, 16, K)
            raise ConvGenError(
                "conv weight/OC chunking cannot satisfy p5+p6+p7<0x80000: even 1 output row "
                "with the smallest 16-channel OC chunk needs p5=%d p6=%d p7=%d (sum=%d) "
                "for W_canon=%d C_pad=%d K=%d (OC_pad=%d full p7=%d); full-OC error: %s"
                % (p5, p6, p7, p5 + p6 + p7, W2, Cpad, K, ocp_full,
                   ocp_full * K * K * Cpad * 2, str(full_err)))
        if policy == "greedy":
            best = 0
            for ocw in range(ocp_full, 15, -16):
                if _conv_mem_ok(1, Cpad, W2, Wf, ocw, K):
                    best = ocw
                    break
            best_w = best
        else:
            # Balanced: cost every 16-aligned chunk width that can host one
            # row.  Row counts depend only on the chunk width, so the search
            # stays O(#widths * log(Fh)) without materialising full plans.
            best_key = None
            best_w = 0
            for ocw in range(16, ocp_full, 16):
                if not _conv_mem_ok(1, Cpad, W2, Wf, ocw, K):
                    continue
                n_full = ocp_full // ocw
                tail = ocp_full % ocw
                n_conv = n_full * len(_plan_row_chunks(g, ocw))
                n_chunks = n_full
                if tail:
                    n_conv += len(_plan_row_chunks(g, tail))
                    n_chunks += 1
                key = (n_conv, n_chunks, -ocw)
                if best_key is None or key < best_key:
                    best_key, best_w = key, ocw
            if best_w <= 0:  # pragma: no cover - 16-channel feasibility proved above
                raise ConvGenError(
                    "conv weight/OC chunking: no 16-aligned OC chunk width fits for "
                    "OC_pad=%d (internal inconsistency)" % ocp_full)
        plan: List[Dict[str, Any]] = []
        c0 = 0
        while c0 < ocp_full:
            ocw = min(best_w, ocp_full - c0)  # multiples of 16 on both sides
            plan.append(_oc_plan_for_width(g, ocp_full, c0, ocw))
            c0 += ocw
        return plan


def _flatten_chunks(oc_plan: List[Dict[str, Any]]) -> List[Dict[str, int]]:
    """Flatten OC chunks + row bands into one list for stats/emission."""
    out: List[Dict[str, int]] = []
    for oi, ocp in enumerate(oc_plan):
        for ri, ch in enumerate(ocp["chunks"]):
            d = dict(ch)
            d.update({"c0": ocp["c0"], "oc_pad": ocp["oc_pad"],
                      "oc_i": oi, "row_i": ri})
            out.append(d)
    return out


def _estimate_scratch_bytes(g: Dict[str, Any], oc_plan, chunks, bias_bytes: int) -> Dict[str, Any]:
    """Conservative sum of unique helper-created buffer sizes (bytes)."""
    H, W, C, H2, W2, Cpad = g["H"], g["W"], g["C"], g["H_canon"], g["W_canon"], g["C_pad"]
    Fh, Wf, OCpad, K = g["H_full"], g["W_full"], g["OC_pad"], g["K"]
    bufs = {}
    # All OC chunks' weight buffers together equal the full dense weight size.
    bufs["weight"] = g["weight_bytes"]
    if bias_bytes:
        bufs["bias"] = bias_bytes
    # channel expansion / spatial pad copies
    if g.get("needs_channel_copy", Cpad != C):
        bufs["xch"] = H * W * Cpad * 2
    if not (H2 == H and W2 == W and g["pads"][0] == 0 and g["pads"][1] == 0):
        bufs["xpad"] = H2 * W2 * Cpad * 2
    multi_oc = len(oc_plan) > 1
    multi_row = len(chunks) > 1
    # The full-resolution canonical feature map F [Hf,Wf,OCpad].
    bufs["full"] = Fh * Wf * OCpad * 2
    # Input halo-row slices are cached by (r0,hin) and shared across OC chunks.
    for r0, hin in sorted({(ch["r0"], ch["hin"]) for ch in chunks
                           if not (ch["r0"] == 0 and ch["hin"] == H2)}):
        bufs["cin_%d_%d" % (r0, hin)] = hin * W2 * Cpad * 2
    # A chunk's conv writes F directly only when it is the sole conv node.
    if multi_oc or multi_row:
        for ch in chunks:
            bufs["cout_%d_%d_%d" % (ch["c0"], ch["r0"], ch["oc_pad"])] = \
                ch["oh"] * Wf * ch["oc_pad"] * 2
    # final out/pre buffer and optional bias Add output
    out_c = g.get("out_phys_c", g["OC"])
    bufs["out"] = g["OH"] * g["OW"] * out_c * 2
    if bias_bytes:
        bufs["pre"] = g["OH"] * g["OW"] * out_c * 2
    total = sum(max(0, v) for v in bufs.values())
    return {"scratch_bufs": bufs, "scratch_bytes": int(total)}


def _guard_stats(g: Dict[str, Any], oc_plan, chunks, bias_bytes: int,
                 limits: Dict[str, Any]):
    g = dict(g)
    multi_oc = len(oc_plan) > 1
    multi_row = len(chunks) > 1
    g["n_chunks"] = len(chunks)
    g["n_oc_chunks"] = len(oc_plan)
    g["oc_chunks"] = [{
        "c0": ocp["c0"], "oc_pad": ocp["oc_pad"],
        "n_row_chunks": len(ocp["chunks"]),
        "weight_bytes": ocp["oc_pad"] * g["K"] * g["K"] * g["C_pad"] * 2,
    } for ocp in oc_plan]
    g["max_chunk_p5p6"] = max(ch["p5"] + ch["p6"] for ch in chunks)
    g["max_chunk_p5p6p7"] = max(ch["p5"] + ch["p6"] + ch["p7"] for ch in chunks)
    g["max_weight_chunk_bytes"] = max(ocp["oc_pad"] * g["K"] * g["K"] * g["C_pad"] * 2
                                      for ocp in oc_plan)
    g["chunks"] = chunks
    sc = _estimate_scratch_bytes(g, oc_plan, chunks, bias_bytes)
    g.update(sc)
    # Rough plan node count: pad copy (<=2) + convs + unique halo cuts +
    # chunk stitch copies (only when >1 conv / OC chunk) + final copy
    # (<=max(1, OW)) + bias add.
    H2 = g["H_canon"]
    unique_cuts = len({(ch["r0"], ch["hin"]) for ch in chunks
                       if not (ch["r0"] == 0 and ch["hin"] == H2)})
    est_nodes = 2 + len(chunks) + unique_cuts + max(1, g["OW"])
    if multi_oc or multi_row:
        est_nodes += len(chunks)
    if bias_bytes:
        est_nodes += 1
    g["plan_nodes_est"] = est_nodes
    wm = limits.get("max_weight_bytes")
    mm = limits.get("max_exec_macs")
    sm = limits.get("max_scratch_bytes")
    nm = limits.get("max_plan_nodes")
    if not limits.get("allow_large"):
        if wm is not None and g["weight_bytes"] > wm:
            raise ConvGenError("weight_bytes=%d > max_weight_bytes=%d (OC_pad=%d K=%d C_pad=%d); "
                               "pass allow_large=True or raise max_weight_bytes"
                               % (g["weight_bytes"], wm, g["OC_pad"], g["K"], g["C_pad"]))
        if mm is not None and g["exec_macs"] > mm:
            raise ConvGenError("exec_macs=%d > max_exec_macs=%d (true_macs=%d, expansion=%.2fx); "
                               "pass allow_large=True or raise max_exec_macs"
                               % (g["exec_macs"], mm, g["true_macs"], g["expansion_ratio"]))
        if sm is not None and g["scratch_bytes"] > sm:
            raise ConvGenError("scratch_bytes=%d > max_scratch_bytes=%d; pass allow_large=True "
                               "or raise max_scratch_bytes" % (g["scratch_bytes"], sm))
        if nm is not None and g["plan_nodes_est"] > nm:
            raise ConvGenError("plan_nodes_est=%d > max_plan_nodes=%d" % (g["plan_nodes_est"], nm))
    return g


def _normalize_weight(weight, OC, C, KH, KW, group, weight_layout="oihw") -> np.ndarray:
    w = np.asarray(weight)
    if w.ndim != 4:
        raise ConvGenError("weight must be 4-D [OC,IC/G,KH,KW] (oihw) or [OC,KH,KW,IC/G] (ohwi), got %r" % (w.shape,))
    if weight_layout in ("oihw", "oihw_onnx", "nchw"):
        if w.shape != (OC, C // group, KH, KW):
            raise ConvGenError("weight shape %r != expected OIHW (%d, %d, %d, %d) for group=%d"
                               % (w.shape, OC, C // group, KH, KW, group))
    elif weight_layout in ("ohwi", "nhwc"):
        if w.shape != (OC, KH, KW, C // group):
            raise ConvGenError("weight shape %r != expected OHWI (%d, %d, %d, %d) for group=%d"
                               % (w.shape, OC, KH, KW, C // group, group))
        w = np.transpose(w, (0, 3, 1, 2))
    else:
        raise ConvGenError("weight_layout=%r unsupported (oihw/ohwi)" % (weight_layout,))
    if not np.all(np.isfinite(w)):
        raise ConvGenError("weight contains NaN/Inf")
    return w


def _build_dense_weight(w: np.ndarray, KH, KW, dh, dw, K, C, Cpad, OC, OCpad,
                        group) -> np.ndarray:
    """Expand logical [OC, C/group, KH, KW] into padded canonical
    [OCpad, K, K, Cpad] f16."""
    ocg = OC // group
    cg = C // group
    wd = np.zeros((OCpad, K, K, Cpad), dtype=np.float16)
    wf = np.asarray(w, dtype=np.float16)
    for kh in range(KH):
        for kw in range(KW):
            for g in range(group):
                oc0, ic0 = g * ocg, g * cg
                # logical [OC, IC, KH, KW] -> canonical [OC, K, K, Cpad]
                wd[oc0:oc0 + ocg, kh * dh, kw * dw, ic0:ic0 + cg] = wf[oc0:oc0 + ocg, :, kh, kw]
    return wd


# ---------------------------------------------------------------------------
# Public estimate API
# ---------------------------------------------------------------------------

def estimate_conv_f16(H, W, C, OC, KH, KW, *, stride=1, dilation=1, pads=0,
                      pad=None, group=1, bias=None, C_pad=None, OC_pad=None,
                      allow_large=False,
                      max_weight_bytes=None, max_exec_macs=None,
                      max_scratch_bytes=None, max_plan_nodes=None,
                      oc_chunk_policy="greedy", **extra) -> Dict[str, Any]:
    """Geometry/cost estimate with guard check; no arrays are allocated.

    ``oc_chunk_policy`` ("greedy" default | "balanced") selects the OC chunk
    width on the overflow path only; see ``_plan_oc_chunks``.
    """
    if pad is not None:
        pp = normalize_pads(pad)
        if pads not in (0, None) and normalize_pads(pads) != pp:
            raise ConvGenError("both pads=%r and pad=%r given and differ" % (pads, pad))
        pads = pp
    g = _plan_conv_geometry(H, W, C, OC, KH, KW, stride=stride, dilation=dilation,
                            pads=pads, group=group, C_pad=C_pad, OC_pad=OC_pad)
    # C_pad is always a multiple of 16, so the physical packed weight size is
    # exactly OC_pad*K*K*C_pad*2 bytes (same as the logical padded weight).
    g["weight_pack_bytes"] = g["weight_bytes"]
    oc_plan = _plan_oc_chunks(g, oc_chunk_policy)
    g["oc_chunk_policy"] = oc_chunk_policy
    chunks = _flatten_chunks(oc_plan)
    bias_bytes = 0
    if bias is not None:
        b = np.asarray(bias)
        if b.ndim != 1 or b.size != int(OC):
            raise ConvGenError("bias must be 1-D length OC=%d, got %r" % (OC, b.shape))
        bias_bytes = g["OH"] * g["OW"] * g.get("out_phys_c", g["OC"]) * 2
    limits = _norm_limits(max_weight_bytes, max_exec_macs, max_scratch_bytes,
                          max_plan_nodes, allow_large, **extra)
    g = _guard_stats(g, oc_plan, chunks, bias_bytes, limits)
    g["limits"] = limits
    return g


# ---------------------------------------------------------------------------
# Fragment helpers
# ---------------------------------------------------------------------------

def _copy2d(src: str, out: str, *, src_off: int, dst_off: int, rows: int,
            copy_n: int, src_row: int, dst_row: int,
            src_bytes: int, out_bytes: int) -> Dict[str, Any]:
    return {
        "op": "copy2d", "dtype": "f16", "in": [src], "out": out,
        "src_off": int(src_off), "dst_off": int(dst_off),
        "rows": int(rows), "copy": int(copy_n),
        "src_row": int(src_row), "dst_row": int(dst_row),
        "src_bytes": int(src_bytes), "out_bytes": int(out_bytes),
    }


def _conv_node(cin: str, w_name: str, cout: str, Hin: int, W2: int,
               Cpad: int, OCpad: int, K: int) -> Dict[str, Any]:
    return {
        "op": "conv", "in": [cin, w_name], "out": cout,
        "H": int(Hin), "W": int(W2), "C": int(Cpad), "OC": int(OCpad),
        "KH": int(K), "KW": int(K), "pad": 0, "dtype": "f16",
    }


def conv_f16(x: str, out: str, H, W, C, OC, weight, *, KH=None, KW=None,
             bias=None, stride=1, dilation=1, pads=0, pad=None, group=1, dtype="f16",
             C_pad=None, OC_pad=None,
             weight_layout="oihw", emit_bias=True, allow_large=False,
             max_weight_bytes=None, max_exec_macs=None,
             max_scratch_bytes=None, max_plan_nodes=None,
             oc_chunk_policy="greedy", **extra) -> Dict[str, Any]:
    """Build a legacy xkg IR fragment for a general f16 Conv.

    Parameters
    ----------
    x, out : str
        Input NHWC f16 buffer name (caller-declared, logical C channels) and
        unique output buffer name (NHWC f16 contiguous, logical OC channels).
    H, W, C, OC : int
        Logical input/output spatial/channel dimensions (not padded).
    weight : array-like
        [OC, C//group, KH, KW] for weight_layout="oihw" (default) or
        [OC, KH, KW, C//group] for "ohwi". Cast to f16.
    KH, KW : int, optional
        Kernel size; inferred from weight when omitted.
    bias : array-like [OC] or None
        Per-output-channel bias (cast to f16). Added with tile_add_f16 unless
        emit_bias=False.
    stride : int or (sh, sw); dilation : int or (dh, dw)
    pads : int or (t, l, b, r) or (ph, pw)
    group : int (depthwise: group==C==OC with weight [OC,1,KH,KW])
    dtype : only "f16" is supported.
    emit_bias : if False and bias is provided, do not emit tile_add; the
        output is pre-bias and ``bias_buffer`` / ``bias_len`` are returned for
        caller-managed Add.
    allow_large / max_* : guard limits (see module docstring).

    Returns
    -------
    dict fragment (see module docstring); raises ConvGenError on invalid
    geometry or guard violation.
    """
    if dtype != "f16":
        raise ConvGenError("conv_f16: dtype=%r unsupported (only f16)" % (dtype,))
    if pad is not None:
        pp = normalize_pads(pad)
        if pads not in (0, None) and normalize_pads(pads) != pp:
            raise ConvGenError("both pads=%r and pad=%r given and differ" % (pads, pad))
        pads = pp
    if not isinstance(x, str) or not isinstance(out, str) or not x or not out:
        raise ConvGenError("x/out must be non-empty buffer name strings")
    if x == out:
        raise ConvGenError("x and out must differ (x=%r out=%r)" % (x, out))
    H, W, C, OC = int(H), int(W), int(C), int(OC)
    w_np = np.asarray(weight)
    if w_np.ndim != 4:
        raise ConvGenError("weight must be 4-D, got shape %r" % (w_np.shape,))
    if KH is None:
        KH = w_np.shape[2] if weight_layout in ("oihw", "oihw_onnx", "nchw") else w_np.shape[1]
    if KW is None:
        KW = w_np.shape[3] if weight_layout in ("oihw", "oihw_onnx", "nchw") else w_np.shape[2]
    KH, KW = int(KH), int(KW)
    g = _plan_conv_geometry(H, W, C, OC, KH, KW, stride=stride, dilation=dilation,
                            pads=pads, group=group, C_pad=C_pad, OC_pad=OC_pad)
    w = _normalize_weight(w_np, OC, C, KH, KW, int(group), weight_layout)
    # w currently logical [OC, C/group, KH, KW]
    b_arr = None
    if bias is not None:
        b_arr = np.asarray(bias)
        if b_arr.ndim != 1 or b_arr.size != OC:
            raise ConvGenError("bias must be 1-D length OC=%d, got shape %r" % (OC, b_arr.shape))
        b_arr = b_arr.astype(np.float16)
    out_c = g["out_phys_c"]
    bias_bytes = g["OH"] * g["OW"] * out_c * 2 if b_arr is not None else 0
    oc_plan = _plan_oc_chunks(g, oc_chunk_policy)
    g["oc_chunk_policy"] = oc_chunk_policy
    chunks = _flatten_chunks(oc_plan)
    limits = _norm_limits(max_weight_bytes, max_exec_macs, max_scratch_bytes,
                          max_plan_nodes, allow_large, **extra)
    g = _guard_stats(g, oc_plan, chunks, bias_bytes, limits)

    sh, sw = g["stride"]
    dh, dw = g["dilation"]
    pt, pl, pb, pr = g["pads"]
    Cpad, OCpad, K = g["C_pad"], g["OC_pad"], g["K"]
    H2, W2, Hf, Wf = g["H_canon"], g["W_canon"], g["H_full"], g["W_full"]
    OH, OW = g["OH"], g["OW"]
    full_bytes = Hf * Wf * OCpad * 2

    inputs: List[Dict[str, Any]] = []
    nodes: List[Dict[str, Any]] = []

    # --- 1/2. canonical input Xpad (channel pad + spatial pad), at most 2 copy2d
    xpad = out + "__xpad"
    cur = x
    cur_bytes = H * W * (Cpad if C_pad is not None else C) * 2
    if g["needs_channel_copy"]:
        xch = out + "__xch"
        # rows per copy2d capped at 60000 (TMA descriptor row-count field is
        # 16-bit on this kernel; >65535 rows misbehave as seen with gather).
        npix = H * W
        band = 60000
        for p0 in range(0, npix, band):
            nrow = min(band, npix - p0)
            nodes.append(_copy2d(x, xch, src_off=p0 * C, dst_off=p0 * Cpad,
                                 rows=nrow, copy_n=C,
                                 src_row=C, dst_row=Cpad, src_bytes=cur_bytes,
                                 out_bytes=H * W * Cpad * 2))
        cur = xch
        cur_bytes = H * W * Cpad * 2
    if not (H2 == H and W2 == W and pt == 0 and pl == 0):
        nodes.append(_copy2d(cur, xpad, src_off=0,
                             dst_off=(pt * W2 + pl) * Cpad, rows=H,
                             copy_n=W * Cpad, src_row=W * Cpad,
                             dst_row=W2 * Cpad, src_bytes=cur_bytes,
                             out_bytes=H2 * W2 * Cpad * 2))
        xpad_name = xpad
    else:
        xpad_name = cur  # x (no padding at all)

    # --- weight constant(s) (packed stock layout) & dense expansion
    wd = _build_dense_weight(w, KH, KW, dh, dw, K, C, Cpad, OC, OCpad, int(group))
    multi_oc = len(oc_plan) > 1
    multi_row = len(chunks) > 1
    weight_info: List[Dict[str, Any]] = []
    oc_weight: Dict[int, str] = {}
    packed = None
    w_name = out + "__w"
    if not multi_oc:
        packed = _conv_pack_weights_f16(wd, K, Cpad, OCpad)
        inputs.append({"name": w_name, "bytes": len(packed),
                       "init": "hex:" + packed.hex()})
        weight_info.append({"name": w_name, "bytes": len(packed),
                            "hex": packed.hex(), "c0": 0, "oc_pad": OCpad})
        oc_weight[0] = w_name
    else:
        # Output-channel (OC) weight chunking: each 16-aligned OC chunk has
        # its own packed dense weight buffer so p7_c=oc_pad*K*K*Cpad*2 fits the
        # stock convSplitHW smem guard; all chunks partition OCpad.
        for ocp in oc_plan:
            c0, ocw = ocp["c0"], ocp["oc_pad"]
            wc = np.ascontiguousarray(wd[c0:c0 + ocw])
            packed_c = _conv_pack_weights_f16(wc, K, Cpad, ocw)
            wn = out + "__w_c%d" % c0
            inputs.append({"name": wn, "bytes": len(packed_c),
                           "init": "hex:" + packed_c.hex()})
            oc_weight[c0] = wn
            weight_info.append({"name": wn, "bytes": len(packed_c),
                                "hex": packed_c.hex(), "c0": c0, "oc_pad": ocw})

    # --- 3. full-res conv with row chunks and optional OC chunks
    full_name = out + "__full"
    if len(chunks) == 1 and not multi_oc:
        ch = chunks[0]
        # chunk hin == H2 and Xpad is contiguous -> use it directly
        nodes.append(_conv_node(xpad_name, w_name, full_name, ch["hin"], W2,
                                Cpad, OCpad, K))
    else:
        cin_cache: Dict[Tuple[int, int], str] = {}
        for ch in chunks:
            c0, ocw = ch["c0"], ch["oc_pad"]
            r0, oh, hin = ch["r0"], ch["oh"], ch["hin"]
            wcur = oc_weight[c0]
            cin = xpad_name
            if not (r0 == 0 and hin == H2):
                key = (r0, hin)
                cin = cin_cache.get(key)
                if cin is None:
                    cin = out + "__cin_%d_%d" % key
                    cin_cache[key] = cin
                    nodes.append(_copy2d(xpad_name, cin,
                                         src_off=r0 * W2 * Cpad, dst_off=0,
                                         rows=hin, copy_n=W2 * Cpad,
                                         src_row=W2 * Cpad, dst_row=W2 * Cpad,
                                         src_bytes=H2 * W2 * Cpad * 2,
                                         out_bytes=hin * W2 * Cpad * 2))
            if multi_oc:
                cout = out + "__oc%d_r%d_out" % (c0, r0)
            else:
                cout = out + "__c%d_out" % ch["row_i"]
            nodes.append(_conv_node(cin, wcur, cout, hin, W2, Cpad, ocw, K))
            if not multi_oc:
                # Single OC chunk: row bands are contiguous in F.
                nodes.append(_copy2d(cout, full_name, src_off=0,
                                     dst_off=r0 * Wf * OCpad, rows=oh,
                                     copy_n=Wf * OCpad, src_row=Wf * OCpad,
                                     dst_row=Wf * OCpad,
                                     src_bytes=oh * Wf * OCpad * 2,
                                     out_bytes=full_bytes))
            else:
                # OC chunk output [oh,Wf,ocw] -> interleave per pixel into
                # full [Hf,Wf,OCpad] at channel offset c0.  TMA rows field is
                # 16-bit; limit each copy2d node to 60000 pixel rows.
                n_px = oh * Wf
                for p0 in range(0, n_px, 60000):
                    nr = min(60000, n_px - p0)
                    nodes.append(_copy2d(
                        cout, full_name,
                        src_off=p0 * ocw,
                        dst_off=(r0 * Wf + p0) * OCpad + c0,
                        rows=nr, copy_n=ocw, src_row=ocw, dst_row=OCpad,
                        src_bytes=oh * Wf * ocw * 2, out_bytes=full_bytes))

    # --- 4. output downsample + OC slice into out
    # With emit_bias=False the pre-bias output still lands in `out`; the
    # broadcast bias buffer is returned separately for a caller-managed Add.
    pre_name = out + "__pre" if (b_arr is not None and emit_bias) else out
    out_bytes = OH * OW * out_c * 2
    src_off0 = 0
    if sh == 1 and OCpad == out_c:
        if sw == 1:
            # whole image in one copy2d
            nodes.append(_copy2d(full_name, pre_name, src_off=0, dst_off=0,
                                 rows=OH, copy_n=OW * out_c, src_row=Wf * out_c,
                                 dst_row=OW * out_c, src_bytes=full_bytes,
                                 out_bytes=out_bytes))
        else:
            # sample every sw-th column; rows already stride 1 -> one node/image
            for ox in range(OW):
                nodes.append(_copy2d(full_name, pre_name,
                                     src_off=ox * sw * OCpad, dst_off=ox * out_c,
                                     rows=OH, copy_n=out_c,
                                     src_row=Wf * OCpad, dst_row=OW * out_c,
                                     src_bytes=full_bytes, out_bytes=out_bytes))
    elif sw == 1 and OCpad == out_c:
        # stride only along rows, full-width contiguous rows -> one copy2d
        nodes.append(_copy2d(full_name, pre_name, src_off=0, dst_off=0,
                             rows=OH, copy_n=OW * out_c,
                             src_row=sh * Wf * OCpad, dst_row=OW * out_c,
                             src_bytes=full_bytes, out_bytes=out_bytes))
    else:
        # general: rows sampled with sh, columns sampled with sw, OC slice OCpad->OC
        for ox in range(OW):
            nodes.append(_copy2d(full_name, pre_name,
                                 src_off=ox * sw * OCpad, dst_off=ox * out_c,
                                 rows=OH, copy_n=out_c,
                                 src_row=sh * Wf * OCpad, dst_row=OW * out_c,
                                 src_bytes=full_bytes, out_bytes=out_bytes))

    bias_info = None
    if b_arr is not None:
        bias_name = out + "__bias"
        bv = np.zeros(out_c, dtype=np.float16)
        bv[:OC] = b_arr
        rep = np.tile(bv, OH * OW)
        bhex = rep.tobytes().hex()
        inputs.append({"name": bias_name, "bytes": len(rep) * 2, "init": "hex:" + bhex})
        bias_info = {"buffer": bias_name, "len": OH * OW * out_c,
                     "shape": [OH, OW, out_c], "bias_f16": rep}
        if emit_bias:
            nodes.append({"op": "tile_add_f16", "in": [pre_name, bias_name],
                          "out": out, "len": OH * OW * out_c})
    stats = dict(g)
    stats["emit_bias"] = bool(emit_bias and b_arr is not None)
    stats["bias_buffer"] = bias_info["buffer"] if bias_info else None
    stats["bias_len"] = bias_info["len"] if bias_info else 0
    stats["weight_buffer"] = w_name if not multi_oc else None
    stats["weight_buffers"] = [w["name"] for w in weight_info]
    stats["n_oc_chunks"] = len(oc_plan)
    stats["n_row_chunks"] = len(chunks)
    stats["full_buffer"] = full_name
    stats["output_buffer"] = out
    stats["nodes_emitted"] = len(nodes)
    stats["constants_emitted"] = len(inputs)
    stats["limits"] = limits
    stats["out_phys_c"] = out_c
    stats["padded_output"] = bool(OC_pad is not None)
    stats["input_phys_c"] = Cpad if C_pad is not None else C
    return {
        "input": x, "output": out,
        "inputs": inputs, "nodes": nodes, "outputs": [out],
        "stats": stats,
        "weight_hex": packed.hex() if packed is not None else None,
        "weight_hexes": [w["hex"] for w in weight_info],
        "weight_buffers": [w["name"] for w in weight_info],
        "weight_buffer": w_name if not multi_oc else None,
        "weight_layout": "packed_f16_cb_kh_kw_oc16",
        "bias_buffer": bias_info["buffer"] if bias_info else None,
        "bias_len": bias_info["len"] if bias_info else 0,
        "bias_data": bias_info,
        "emit_bias": bool(emit_bias),
    }


# ---------------------------------------------------------------------------
# GEMM (MatMul/Gemm) as a 1x1 conv
# ---------------------------------------------------------------------------

def _gemm_max_cpad(oc_min: int) -> int:
    """Largest 16-aligned C_pad that fits one GEMM output row with an
    OC chunk of width ``oc_min`` (used by gemm_f16_limits and diagnostics)."""
    best = 0
    c = 16
    while _conv_mem_ok(1, c, 16, 1, oc_min, 1):
        best = c
        c += 16
    return best


def gemm_f16_limits() -> Dict[str, Any]:
    """Static shape limits of the stock 1x1-conv GEMM lowering (no arrays).

    A GEMM [M,K] x [K,N] maps to conv_f16(H=M, W=1, C=K, OC=N, KH=KW=1):
    W is padded 1->16 (W_canon=16), C_pad=align16(K), OC_pad=oc_pad(N).
    One output row needs p5+p6+p7 = 32*C_pad + align512(OC*2) +
    2*OC*C_pad < 0x80000.  M>1 rows are split into bands (row chunking
    always reaches 1 row); N>8 may split OC into 16-aligned chunks.  So the
    only hard failure is K too large for the smallest available OC unit:
    OC_pad in {1,2,4,8} for N<=8, or the 16-channel chunk for N>=9.

    These are the smem-geometry limits only; the convgen guard limits
    (max_weight_bytes/max_exec_macs/max_scratch_bytes/max_plan_nodes,
    allow_large) still apply on top.
    """
    return {
        "mapping": "gemm_f16 -> conv_f16(H=M, W=1, C=K, OC=N, KH=KW=1)",
        "c_align": 16,
        "width_pad": 16,
        "exec_mac_expansion": 16,
        "smem_limit_bytes": CONV_MEM_LIMIT,
        "max_k_by_n": {
            "n_eq_1": _gemm_max_cpad(1),
            "n_eq_2": _gemm_max_cpad(2),
            "n_3_to_4": _gemm_max_cpad(4),
            "n_5_to_8": _gemm_max_cpad(8),
            "n_ge_9": _gemm_max_cpad(16),
        },
        "oc_pad_rule": "N<=8 -> OC_pad=oc_pad(N) in {1,2,4,8} (no OC chunking); "
                       "N>8 -> OC_pad=align16(N), chunks are 16-aligned",
        "row_chunking": "M rows split into bands; a single row always fits when K<=max_k",
        "oc_chunk_policies": _OC_CHUNK_POLICIES,
    }


def _gemm_wrap_error(exc: Exception, M: int, K: int, N: int,
                     oc_pad_override: Optional[int] = None) -> ConvGenError:
    """Wrap a convgen geometry/guard error with GEMM shape context and the
    actionable stock-conv mapping limits (original message preserved).

    ``oc_pad_override`` reports the physical OC pad when the caller forces a
    different one than the standalone ``gemm_f16`` rule (the lowering uses
    ``align16(N)``).
    """
    try:
        cpad = align16(int(K))
        ocp = int(oc_pad_override) if oc_pad_override is not None else oc_pad(int(N))
    except Exception:  # pragma: no cover - defensive
        cpad = ocp = -1
    msg = str(exc)
    if "0x80000" in msg:
        hint = (
            "GEMM [M=%d,K=%d,N=%d] cannot be mapped to the stock 1x1-conv path "
            "under the p5+p6+p7<0x80000 smem bound (C_pad=%d, OC_pad=%d, output "
            "width padded 1->16; OC chunking needs N>8 and 16-channel chunks; "
            "row chunking splits M down to 1 row; smem allows K<=%d for N=1, "
            "K<=%d for N=2, K<=%d for N=3..4, K<=%d for N=5..8, K<=%d for "
            "N>=9; see gemm_f16_limits() for the static K/N limits). Reduce "
            "K/N, or split the GEMM manually (no K/W chunking or partial-sum "
            "reduction in this path)."
            % (M, K, N, cpad, ocp, _gemm_max_cpad(1), _gemm_max_cpad(2),
               _gemm_max_cpad(4), _gemm_max_cpad(8), _gemm_max_cpad(16)))
    else:
        hint = (
            "GEMM [M=%d,K=%d,N=%d] rejected (C_pad=%d, OC_pad=%d); check the "
            "convgen guard limits or reduce M/K/N (see gemm_f16_limits())."
            % (M, K, N, cpad, ocp))
    return ConvGenError("%s | %s" % (msg, hint))


def estimate_gemm_f16(M, K, N, *, bias=None, allow_large=False,
                      oc_chunk_policy="greedy", **limits) -> Dict[str, Any]:
    """Estimate a f16 GEMM [M,K] x [K,N] lowered to a 1x1 conv (C=K, OC=N).

    Same shape rules as gemm_f16; raises ConvGenError with GEMM-specific
    context when the shape is outside the stock 1x1-conv smem bound.  See
    gemm_f16_limits() for static K/N limits and oc_chunk_policy for the
    "greedy"/"balanced" OC chunk selection (overflow path only).
    """
    M, K, N = int(M), int(K), int(N)
    try:
        g = estimate_conv_f16(M, 1, K, N, 1, 1, stride=1, dilation=1, pads=0,
                              group=1, bias=bias, allow_large=allow_large,
                              oc_chunk_policy=oc_chunk_policy, **limits)
    except ConvGenError as exc:
        raise _gemm_wrap_error(exc, M, K, N) from None
    g["gemm_M"], g["gemm_K"], g["gemm_N"] = M, K, N
    return g


def gemm_f16(x: str, out: str, M, K, N, weight, *, bias=None, trans_b=False,
             allow_large=False, oc_chunk_policy="greedy", **kw) -> Dict[str, Any]:
    """f16 MatMul/Gemm [M,K] @ [K,N] (+ optional bias [N]), lowered to a 1x1
    conv.  `x` is contiguous f16 [M,K] (= NHWC H=M,W=1,C=K); output `out` is
    contiguous f16 [M,N] (= NHWC M,1,N, logical N channels).

    weight: [K,N] float/f16; with trans_b=True input weight is [N,K].
    bias: optional [N]; added by tile_add_f16 (emit_bias=True default).
    oc_chunk_policy: "greedy" (default, byte-identical to v1) or "balanced"
      OC chunk width on the overflow path; see _plan_oc_chunks.
    Extra kwargs are forwarded to conv_f16 (e.g. emit_bias, guard limits).
    Shape/guard errors are wrapped with GEMM context and the stock 1x1-conv
    limits (see gemm_f16_limits()).
    """
    M, K, N = int(M), int(K), int(N)
    w = np.asarray(weight)
    if trans_b:
        if w.shape != (N, K):
            raise ConvGenError("gemm trans_b=True expects weight [N,K]=(%d,%d), got %r" % (N, K, w.shape))
        w_kn = w.T
    else:
        if w.shape != (K, N):
            raise ConvGenError("gemm expects weight [K,N]=(%d,%d), got %r (use trans_b=True for [N,K])" % (K, N, w.shape))
        w_kn = w
    # 1x1 OIHW = [OC=N, Cin=K, 1, 1]
    w_oihw = np.ascontiguousarray(np.transpose(w_kn, (1, 0))).reshape(N, K, 1, 1)
    try:
        return conv_f16(x, out, M, 1, K, N, w_oihw, KH=1, KW=1, bias=bias,
                        stride=1, dilation=1, pads=0, group=1, dtype="f16",
                        weight_layout="oihw", allow_large=allow_large,
                        oc_chunk_policy=oc_chunk_policy, **kw)
    except ConvGenError as exc:
        raise _gemm_wrap_error(exc, M, K, N) from None


# ---------------------------------------------------------------------------
# GAP + classifier folded into a full-window conv
# ---------------------------------------------------------------------------

def gap_classifier_params(H, W, C, N, *, dtype="f16") -> Dict[str, Any]:
    """Shape/cost parameters for GAP(H,W,C) followed by MatMul [C,N] folded
    into one full-window f16 conv (kernel HxW, pad=0, stride=1, output 1x1xN).

    y[n] = (1/(H*W)) * sum_{h,w,c} x[h,w,c] * Wmat[c,n] + bias[n]
         = full-window conv(x, Wmat/(H*W); KH=H, KW=W) + bias.
    """
    if dtype != "f16":
        raise ConvGenError("gap_classifier: only f16 supported")
    H, W, C, N = int(H), int(W), int(C), int(N)
    if min(H, W, C, N) <= 0:
        raise ConvGenError("H,W,C,N must be positive")
    est = estimate_conv_f16(H, W, C, N, H, W, stride=1, dilation=1, pads=0, group=1)
    est.update({"dtype": "f16", "classifier_N": N, "params": {
        "H": H, "W": W, "C": C, "N": N,
        "C_pad": est["C_pad"], "N_pad": est["OC_pad"],
        "KH": H, "KW": W, "K": est["K"],
        "conv_OH": est["OH"], "conv_OW": est["OW"],
        "weight_bytes": est["weight_bytes"],
        "weight_hex_chars": est["weight_bytes"] * 2,
        "exec_macs": est["exec_macs"],
        "scale": 1.0 / (H * W),
    }})
    return est


def gap_classifier_weights(weight_cn, H, W, C=None, N=None, *, dtype=np.float16):
    """Build full-window conv weights [N,C,H,W] (logical, padded C only if
    C/N given) for GAP+MatMul folded conv.

    weight_cn: [C,N] matrix (MatMul weights, row-major).
    Returns float16 [N,C,H,W] with every spatial tap = weight_cn[c,n]/(H*W).
    Use conv_f16(..., KH=H, KW=W, pads=0) with these weights; if C/N are not
    supplied they are inferred.  Unpadded channels are zero.
    """
    w = np.asarray(weight_cn)
    if w.ndim != 2:
        raise ConvGenError("gap_classifier_weights expects [C,N], got %r" % (w.shape,))
    Cw, Nw = int(w.shape[0]), int(w.shape[1])
    if C is not None and int(C) != Cw:
        raise ConvGenError("weight C=%d mismatch C=%r" % (Cw, C))
    if N is not None and int(N) != Nw:
        raise ConvGenError("weight N=%d mismatch N=%r" % (Nw, N))
    H, W = int(H), int(W)
    scale = 1.0 / (H * W)
    # scale in f32, cast once -> f16; [C,N] -> [N,C] -> broadcast H,W
    wn = (w.astype(np.float32) * scale).T.astype(np.float16)  # [N,C]
    out = np.broadcast_to(wn[:, :, None, None], (Nw, Cw, H, W)).astype(np.float16, copy=True)
    return out


def gap_classifier_f16(x: str, out: str, H, W, C, N, weight_cn, *, bias=None,
                       allow_large=False, **kw) -> Dict[str, Any]:
    """GAP + classifier folded into one full-window f16 conv (see
    gap_classifier_params).  weight_cn is [C,N] (MatMul layout).  bias [N] is
    added with tile_add_f16 unless emit_bias=False.

    Companion helpers for memory-constrained callers:
      * gap_classifier_params(...) -> shape/weight_bytes/exec_macs without
        allocating weights (check guard before calling this helper);
      * gap_classifier_weights(weight_cn,H,W) -> [N,C,H,W] weights to pass to
        conv_f16 directly (allows custom chunking/policy).
    """
    H, W, C, N = int(H), int(W), int(C), int(N)
    params = gap_classifier_params(H, W, C, N)
    if not allow_large:
        wm = kw.get("max_weight_bytes")
        wm = MAX_WEIGHT_BYTES if wm is None else int(wm)
        if params["weight_bytes"] > wm:
            raise ConvGenError(
                "gap_classifier full-window weight_bytes=%d > max_weight_bytes=%d "
                "(N_pad=%d C_pad=%d %dx%d; hex would be %d bytes); raise max_weight_bytes "
                "or allow_large=True, or use gap_classifier_params/weights to stage manually"
                % (params["weight_bytes"], wm, params["OC_pad"], params["C_pad"],
                   H, W, params["weight_bytes"] * 2))
    w_full = gap_classifier_weights(weight_cn, H, W)
    if w_full.shape[1] != C:
        raise ConvGenError("weight_cn shape %r does not match C=%d" % (w_full.shape, C))
    if w_full.shape[0] != N:
        raise ConvGenError("weight_cn shape %r does not match N=%d" % (w_full.shape, N))
    return conv_f16(x, out, H, W, C, N, w_full, KH=H, KW=W, bias=bias,
                    stride=1, dilation=1, pads=0, group=1, dtype="f16",
                    weight_layout="oihw", allow_large=allow_large, **kw)


# ---------------------------------------------------------------------------
# kc-ir ctx wrappers
# ---------------------------------------------------------------------------

def _ctx_emit(ctx, frag: Dict[str, Any]):
    """Append fragment constants/nodes to a kc-ir lowering ctx.

    Supported ctx interfaces:
      * ctx.add_input(dict) / ctx.add_node(dict) if present;
      * fallback ctx.inputs.append(dict) / ctx.nodes.append(dict).
    Also tolerates add_input(name, bytes, init) by retrying positional args
    on TypeError.
    """
    if ctx is None:
        return
    add_input = getattr(ctx, "add_input", None)
    add_input_priv = getattr(ctx, "_add_input", None)
    add_node = getattr(ctx, "add_node", None)
    emit = getattr(ctx, "_emit", None)
    nodes = getattr(ctx, "nodes", None)
    inputs = getattr(ctx, "inputs", None)
    if inputs is None:
        inputs = getattr(ctx, "ir_inputs", None)
    for decl in frag["inputs"]:
        if callable(add_input):
            try:
                add_input(decl)
            except TypeError:
                add_input(decl["name"], decl["bytes"], decl["init"])
        elif callable(add_input_priv):
            add_input_priv(decl["name"], decl["bytes"], decl["init"])
        elif inputs is not None:
            inputs.append(decl)
        else:
            raise ConvGenError("ctx has neither add_input() nor .inputs")
    for nd in frag["nodes"]:
        if callable(add_node):
            add_node(nd)
        elif callable(emit):
            kw = {k: v for k, v in nd.items() if k not in ("op", "in", "out")}
            emit(nd["op"], list(nd["in"]), nd["out"], **kw)
        elif nodes is not None:
            nodes.append(nd)
        else:
            raise ConvGenError("ctx has neither add_node() nor .nodes")


def lower_conv(ctx, *, out, x, w_np, bias_f16, H, W, C, OC, KH, KW,
               strides=(1, 1), dilations=(1, 1), pads=(0, 0, 0, 0), group=1,
               dtype="f16", C_pad=None, OC_pad=None, emit_bias=False,
               **kw) -> Dict[str, Any]:
    """kc-ir wrapper for conv_f16: emits fragment into ctx and returns it.

    w_np: folded logical weights [OC, IC/G, KH, KW] (ONNX OIHW); bias_f16:
    [OC] or [OC_pad] f16 or None.  `out` must be a unique buffer name
    (kc-ir guarantees).

    C_pad / OC_pad: optional pre-padded physical layouts.  C_pad means `x` is
    already NHWC with C_pad channels per pixel (logical C channels + zero pad);
    OC_pad means `out` is NHWC with OC_pad channels per pixel (padded output
    channels are written as zero).  kc-ir's physical buffers use this mode.

    emit_bias defaults to False here: kc-ir applies its own bias-broadcast Add
    after conv lowering.  Pass emit_bias=True only if the caller will not add
    bias itself.  Other extra kw (allow_large, guard limits) goes to conv_f16.
    """
    if dtype != "f16":
        raise ConvGenError("lower_conv: only dtype='f16' supported, got %r" % (dtype,))
    bias_arg = None
    if bias_f16 is not None and emit_bias:
        ba = np.asarray(bias_f16).reshape(-1)
        if ba.size == int(OC):
            bias_arg = ba
        elif OC_pad is not None and ba.size == int(OC_pad):
            bias_arg = ba[:int(OC)]
        elif ba.size > int(OC):
            bias_arg = ba[:int(OC)]
        else:
            raise ConvGenError("lower_conv: bias_f16 length %d < OC=%d" % (ba.size, int(OC)))
    frag = conv_f16(x, out, H, W, C, OC, w_np, KH=KH, KW=KW, bias=bias_arg,
                    stride=strides, dilation=dilations, pads=pads,
                    group=group, dtype="f16", weight_layout="oihw",
                    C_pad=C_pad, OC_pad=OC_pad, emit_bias=bool(emit_bias),
                    **kw)
    _ctx_emit(ctx, frag)
    return frag


def lower_gemm(ctx, *, out, x, w_np, bias_f16, M, K, N, dtype="f16",
               H=None, W=None, C_pad=None, emit_bias=None,
               rows=False, **kw) -> Dict[str, Any]:
    """kc-ir wrapper for gemm_f16.  w_np is [K,N] (MatMul layout); use
    trans_b=True for [N,K].  x is contiguous f16 [M,K], out [M,N].

    C_pad (physical kc-ir buffer) has two layouts:
    * default (rows=False): flatten view x=[1,H,W,C_pad] (H,W optional,
      H*W divides K) treated as a full-window conv (legacy behaviour);
    * rows=True: rank-2 row layout x=[M,C_pad] (each row is one GEMM row
      with K logical channels, C_pad physical), out=[M,align16(N)]; emitted
      as one 1x1 conv with H=M, W=1 (row/OC chunking inside conv_f16,
      oc_chunk_policy forwarded).  Requires H/W omitted.
    """
    if dtype != "f16":
        raise ConvGenError("lower_gemm: only dtype='f16' supported, got %r" % (dtype,))
    rows = bool(rows)
    if rows and C_pad is None:
        raise ConvGenError("lower_gemm: rows=True requires C_pad (physical [M,C_pad] layout)")
    trans_b = kw.pop("trans_b", None)
    w = np.asarray(w_np)
    if trans_b is None:
        if w.shape == (K, N) and w.shape != (N, K):
            trans_b = False
        elif w.shape == (N, K) and w.shape != (K, N):
            trans_b = True
        elif w.shape == (K, N):
            trans_b = False  # documented [K,N] layout is used for square weights
        else:
            raise ConvGenError("lower_gemm: w_np shape %r matches neither [K,N]=(%d,%d) "
                               "nor [N,K]=(%d,%d); pass trans_b= explicitly"
                               % (w.shape, K, N, N, K))
    trans_b = bool(trans_b)
    w_kn = w.T if trans_b else w
    if w_kn.shape != (K, N):
        raise ConvGenError("lower_gemm: w_np shape %r with trans_b=%r != [K,N]=(%d,%d)"
                           % (w.shape, trans_b, K, N))
    if C_pad is not None and rows:
        # Physical rank-2 input [M,C_pad]: M GEMM rows in one 1x1 conv.
        M = int(M)
        if H is not None or W is not None:
            raise ConvGenError("lower_gemm: rows=True is the physical [M,C_pad] layout; "
                               "do not pass H/W (got H=%r W=%r)" % (H, W))
        if M <= 0 or int(K) <= 0:
            raise ConvGenError("lower_gemm: rows=True requires M>0,K>0, got M=%r K=%r"
                               % (M, K))
        w_ohwi = np.ascontiguousarray(w_kn.T).reshape(N, 1, 1, K)
        if emit_bias is None:
            emit_bias = bias_f16 is not None
        bias_arg = bias_f16 if emit_bias else None
        try:
            frag = conv_f16(x, out, M, 1, K, N, w_ohwi,
                            KH=1, KW=1, bias=bias_arg, stride=1, dilation=1,
                            pads=0, group=1, dtype="f16", weight_layout="ohwi",
                            C_pad=C_pad, OC_pad=align16(N),
                            emit_bias=bool(emit_bias),
                            allow_large=kw.pop("allow_large", False), **kw)
        except ConvGenError as exc:
            raise _gemm_wrap_error(exc, M, int(K), N,
                                   oc_pad_override=align16(N)) from None
        _ctx_emit(ctx, frag)
        return frag
    if C_pad is not None:
        # Physical kc-ir-style input: NHWC [1,H,W,C_pad] (flatten view of a
        # rank-4 physical buffer).  Treat the GEMM as a full-window conv.
        Hv = 1 if H is None else int(H)
        Wv = 1 if W is None else int(W)
        if Hv <= 0 or Wv <= 0 or K % (Hv * Wv) != 0:
            raise ConvGenError("lower_gemm: K=%d is not divisible by H*W=%dx%d"
                               % (K, Hv, Wv))
        Clog = K // (Hv * Wv)
        w_ohwi = np.ascontiguousarray(
            w_kn.reshape(Clog, Hv, Wv, N).transpose(3, 1, 2, 0))
        if emit_bias is None:
            emit_bias = bias_f16 is not None
        bias_arg = bias_f16 if emit_bias else None
        frag = conv_f16(x, out, Hv, Wv, Clog, N, w_ohwi,
                        KH=Hv, KW=Wv, bias=bias_arg, stride=1, dilation=1,
                        pads=0, group=1, dtype="f16", weight_layout="ohwi",
                        C_pad=C_pad, OC_pad=align16(N), emit_bias=bool(emit_bias),
                        allow_large=kw.pop("allow_large", False), **kw)
        _ctx_emit(ctx, frag)
        return frag
    if emit_bias is None:
        emit_bias = True
    bias_arg = bias_f16 if emit_bias else None
    frag = gemm_f16(x, out, M, K, N, w, bias=bias_arg, trans_b=trans_b,
                     allow_large=kw.pop("allow_large", False),
                     emit_bias=bool(emit_bias), **kw)
    _ctx_emit(ctx, frag)
    return frag


def lower_gap_classifier(ctx, *, out, x, w_cn, bias_f16, H, W, C, N,
                         dtype="f16", **kw) -> Dict[str, Any]:
    """kc-ir wrapper for gap_classifier_f16.  w_cn is [C,N] MatMul weights."""
    if dtype != "f16":
        raise ConvGenError("lower_gap_classifier: only dtype='f16' supported, got %r" % (dtype,))
    frag = gap_classifier_f16(x, out, H, W, C, N, w_cn, bias=bias_f16, **kw)
    _ctx_emit(ctx, frag)
    return frag
