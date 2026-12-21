#!/usr/bin/env python3
"""xmnpu_conv_geometry.py -- static geometry guard for stock convSplitHW.

Task-57 (P1-GUARD).  Host-only, standard-library-only helpers used by
``xmnpu_guard.py`` / ``xmnpu_preflight.py`` and the local tests.

Why this exists
---------------
The stock device kernel ``convSplitHW.elf`` (conv_16x16_c16_oc16_3x3_f16.elf)
corrupts output tiles for some f16 geometries even though the local
``interpret`` and ONNX/NumPy reference are exact.  The device-probed matrix in
``notes/xmnpu-conv-geometry.md`` (task-54, kc-ir) found:

* PASS: OW <= 16, OW % 16 == 0, and C=16 or OC=16 (sampled geometries);
* FAIL: K>=3, OW > 16, OW % 16 in 1..12 with C>=32 and OC>=32
  (e.g. resnet18_v2 stage1_conv0 H=28 W=56 C=64 OC=64 K=3 pad=1, W=40,
  W=56; K=5 cases; C=128 W=17/28/40).

Task-65 update (2026-12-21 22:35, resnet18_v2 dump C): the K=1 special
case is FALSE for OC>64.  A 1x1 stock convSplitHW with full-resolution
OW>16 and OW%16!=0 corrupts the same 8-row x 16-col x 16-OC tiles
(stage2_conv2 K=1 stride2 C64->OC128 input 56x56; stage3_conv2 C128->OC256
input 28x28).  The earlier K=1 probes only covered OC<=64; those PASS
(C1_k1_w56_c64oc64, C1_h27w27c128oc64k1, C1_h16w32c256oc48k1), and the
FSR4 OC>64 column probes recorded "OC=64 all OK" / "OC<=64 all safe"
(notes/xmnpu-fsr402-fast.md 9.2, notes/xmnpu-fsr402-scale.md 5.2).
C=16 is NOT an exception for K=1/OC>64: FSR4 scale 5.2 measured
C=16 OC=128 H=23 W=40/60 BAD.

Task-67 update (2026-12-21 23:34, kc-conv2 device single-node probes
/tmp/conv_probe_kconv2/batch_K1big*.json): the 1x1 bug also fires at
width<=16.  resnet18_v2 stage4_conv2 is K=1 Wf=14 OC=512 H=11, a full-
resolution 11x14x512 row band; the last output row is written into the
weight smem C-block0 and corrupts OC>=192 output.  H11 W14 OC512/OC384,
H12/H13/H14 W14 C128 OC512 and stride2 W14 fail; W13, W15, W16, H<=10 and
W14->W16 width_pad pass.  The probe is non-monotonic in OC (OC192, 256,
320, 352, 448 pass at H11 W14), so the guard rule is deliberately
conservative/fail-closed:

    K=1 AND full-resolution OW%16!=0 AND OC>64 -> UNSAFE

OC<=64 remains device-verified safe for K=1 (task-54 + FSR4 probes; the
previous K=1 class), and width_pad to 16-aligned OW is the recommended fix
(probe P12 H11 W14->16 OC256 PASS; K=1 aligned OC256 passes).  For stride2
the check is on the full-resolution (canonical unit-stride) output width
before downsampling -- stage4_conv2 Wf=14 stride2 is still OW=14 and
UNSAFE; stage3's stride2 logical output width is 14 but its canonical conv
width is 28 (also UNSAFE).  i8 and non-unit stride remain rejected as
unverified (the K=1 width rule is still evaluated for them so an unaligned
K=1 node gets a geometry diagnostic rather than being hidden behind the
dtype/stride rejection).

Task-69 update (2026-12-22, kc-conv2 squeezed-net11 conv21 / probe_G.json):
the old task-54 single-column exemption ``OW<=16 => safe`` is ALSO false
for OC>64 with K>=2.  squeezenet11 conv21 is K=3 pad=1 H=13 W=13 C=64
OC=256 (full-res OW=13); G2 single-node probe measured
ndiff=15646/43264=36.2%, max_abs=1056, with bad 8-row x 16-OC blocks, and
the output contains NaN.  Width-padded to W16 (OW=16) G3/G4 are exact PASS;
G5 (C=64 OC=64 W13) and G1 (C=48 OC=192 W13) were device PASS, while the
unified guard rule deliberately rejects ALL K>=1, OW%16!=0, OC>64 as
conservative/fail-closed (G1 is a documented conservative false positive):

    K>=1 AND full-resolution OW%16!=0 AND OC>64 -> UNSAFE

The OW<=16 exemption is therefore removed for OC>64.  Safe classes kept
with current evidence: aligned OW%16==0; K=1 with OC<=64; K>=2 with
OW<=16 AND OC<=64 (task-54 single-column matrix + task-69 G5 K3 W13 C64
OC64); and C=16 or OC=16 for OC<=64 (task-54 sample all PASS).  C=16 is
not an exception when OC>64 and OW is unaligned.  This classification is
intentionally conservative and does not prove every C/K combination safe
(e.g. G1 C=48 OC=192 W13 PASS is rejected; K>=2 OC<=64 with OW>16 and
OW%16!=0 remains rejected per the task-54 matrix).

The conservative rule accepted for task-57/task-65/task-67/task-69 rejects
every f16 geometry that is not in the verified-safe classes, plus the
pre-existing stock-kernel hard constraints (C%16==0, OC in {1,2,4,8} or
OC%16==0, square kernel, stride/dilation/group == 1, p5+p6+p7 < 0x80000).
It intentionally errs on the safe side: a few geometries known to PASS
(e.g. task-69 G1 C=48 OC=192 K=3 W13 PASS, C=32/OC=64 W=17/24,
C=64/OC=64 K=3 pad=1 OW%16 in {13,14,15}) are still rejected until more
evidence is collected.  i8 is outside the task-54 matrix and is rejected
as unverified; none of the current artifacts plans contain an i8
convSplitHW node (all 41718 nodes across 51 plans are f16).

Public API
----------
    check_convsplit_geometry(dtype, H, W, C, OC, KH, KW, pad=0,
                             stride=1, dilation=1, group=1)
        -> (safe: bool, reason: str, suggestion: str)

    parse_conv_split_node_args(args) -> (geometry: dict | None, error: str | None)
        ``args`` are the node's argument tokens (with or without ``arg=``).
        Descriptor bytes are decoded exactly like tools/xmnpu_conv_ops.py
        (s0 input/s1 weight/s2 output TMA structs + s3 56-byte conv descriptor)
        and cross-checked against p5..p19.  The geometry is rebuilt from the
        descriptor and the fifteen u32 scalars:
            p5..p7 = smem bytes p5,p6,p7
            p8=OH p9=OW p10=Hp p11=Wp p12=p13=-pad
            p14=p15=stride p16=is_i8 p17/p18=SDP modes p19=f16 flag

    parse_conv_split_node_line(line) -> (geometry | None, error | None)

The diagnostic code emitted by xmnpu_guard.validate_plan for a rejected node
is ``E_CONV_GEOMETRY`` (hard / non-waivable).
"""
from __future__ import annotations

import struct
from typing import Any, Dict, List, Optional, Sequence, Tuple

SMEM_LIMIT = 0x80000  # 512 KiB, stock convSplitHW shared-memory corruption bound
_ARG_PREFIXES = ("u32", "u64", "ptr", "va", "va5", "raw", "tma")
_DESC_PREFIXES = ("va5", "va", "raw")


def _align(x: int, a: int) -> int:
    return (x + a - 1) // a * a


def _kprime(dtype: str, C: int, OC: int, KH: int, KW: int) -> int:
    """Mirror tools/xmnpu_conv_ops.kprime (without importing numpy)."""
    if dtype == "i8":
        return KH * _align(KW * C, 32)
    if C % 16 == 0 and OC % 16 == 0:
        return KH * KW * C
    return _align(KH * KW * C, 32)


def _smem(dtype: str, H: int, W: int, C: int, OC: int, KH: int, KW: int,
          pad: int) -> Tuple[int, int, int, int, int, int, int, int]:
    """Return (p5,p6,p7,OH,OW,Hp,Wp,Kp) exactly as conv_node_params."""
    is_i8 = dtype == "i8"
    bpp = 1 if is_i8 else 2
    align_w = 32 if is_i8 else 16
    Hp = H + 2 * pad
    Wp = W + 2 * pad
    OH = Hp - KH + 1
    OW = Wp - KW + 1
    Kp = _kprime(dtype, C, OC, KH, KW)
    p5 = Hp * C * _align(Wp, align_w) * bpp
    p6 = OH * _align(OW * OC * bpp, 512)
    p7 = OC * Kp * bpp
    return p5, p6, p7, OH, OW, Hp, Wp, Kp


def _max_band_h(dtype: str, H: int, W: int, C: int, OC: int, KH: int,
                KW: int, pad: int) -> int:
    """Largest row-band H' (same W/K/pad, padded columns) under SMEM_LIMIT.

    Used only for the advisory suggestion text; returns 0 if no row band fits.
    """
    best = 0
    for h in range(1, H + 1):
        p5, p6, p7, OH, OW, Hp, Wp, Kp = _smem(
            dtype, h, W, C, OC, KH, KW, pad)
        if OH <= 0 or OW <= 0:
            continue
        if p5 + p6 + p7 < SMEM_LIMIT:
            best = h
    return best


def _shape_desc(H: int, W: int, C: int, OC: int, KH: int, KW: int,
                pad: int, stride: int) -> str:
    return ("H=%d W=%d C=%d OC=%d K=%dx%d pad=%d stride=%d"
            % (H, W, C, OC, KH, KW, pad, stride))


def _width_pad_suggestion(dtype: str, H: int, W: int, C: int, OC: int,
                          KH: int, KW: int, pad: int, OH: int, OW: int
                          ) -> Tuple[str, int, int]:
    """Advisory right-pad + copy2d slice text for an unsafe output width.

    Returns ``(suggestion, padded_smem, padded_W)``.  ``OW`` is the
    full-resolution output width (K=1 stride2: before downsampling).
    """
    delta = (16 - (OW % 16)) % 16
    W2 = W + delta
    p5b, p6b, p7b, OH2, OW2, Hp2, Wp2, Kp2 = _smem(
        dtype, H, W2, C, OC, KH, KW, pad)
    smem2 = p5b + p6b + p7b
    if smem2 < SMEM_LIMIT:
        sug = (
            "pad input W to W'=%d (delta=%d right zero pad; OW'=%d is a "
            "multiple of 16), run conv, then copy2d rows=%d copy=%d "
            "src_row=%d dst_row=%d to slice output back to OW=%d; padded "
            "smem p5'+p6'+p7'=%d < 0x80000"
            % (W2, delta, OW2, OH, OW * OC, OW2 * OC, OW * OC, OW, smem2))
    else:
        maxh = _max_band_h(dtype, H, W2, C, OC, KH, KW, pad)
        band = ("; reduce row band to H<=%d with padded W'=%d (recompute p5/"
                "p6/p7)" % (maxh, W2)) if 0 < maxh < H else (
                "; row-band H<=%d does not fit either" % H)
        sug = (
            "pad input W to W'=%d (delta=%d right zero pad; OW'=%d), output "
            "slice via copy2d rows=%d copy=%d src_row=%d dst_row=%d, but "
            "p5'+p6'+p7'=%d >= 0x80000%s; split W into segments or fall "
            "back to convgen"
            % (W2, delta, OW2, OH, OW * OC, OW2 * OC, OW * OC, smem2, band))
    return sug, smem2, W2


def check_convsplit_geometry(dtype: str, H: int, W: int, C: int, OC: int,
                             KH: int, KW: int, pad: int = 0, stride: int = 1,
                             dilation: int = 1, group: int = 1
                             ) -> Tuple[bool, str, str]:
    """Conservatively classify a stock ``convSplitHW`` geometry.

    Returns ``(safe, reason, suggestion)``.  ``safe`` is True only for f16
    geometries covered by the task-54 device matrix and satisfying the stock
    kernel's hard layout constraints.  The function is pure and deterministic;
    it never touches a device.
    """
    # ---- basic validation ---------------------------------------------
    try:
        dtype_s = str(dtype).lower()
        H, W, C, OC = int(H), int(W), int(C), int(OC)
        KH, KW = int(KH), int(KW)
        pad, stride, dilation, group = (
            int(pad), int(stride), int(dilation), int(group))
    except (TypeError, ValueError):
        return (False, "unsafe: geometry fields must be integers",
                "fix the conv shape parameters")

    if min(H, W, C, OC, KH, KW) <= 0:
        return (False,
                "unsafe: non-positive geometry H=%d W=%d C=%d OC=%d K=%dx%d"
                % (H, W, C, OC, KH, KW),
                "use positive H,W,C,OC,KH,KW")
    if pad < 0 or stride <= 0 or dilation <= 0 or group <= 0:
        return (False,
                "unsafe: invalid pad/stride/dilation/group (pad=%d stride=%d "
                "dilation=%d group=%d)" % (pad, stride, dilation, group),
                "use non-negative pad and positive stride/dilation/group")

    # Normalize common dtype aliases, but the device matrix only covers f16.
    if dtype_s in ("fp16", "half", "float16"):
        dtype_s = "f16"
    elif dtype_s in ("int8", "s8", "i8"):
        dtype_s = "i8"

    # ---- hard stock convSplitHW constraints ---------------------------
    if KH != KW:
        return (False,
                "unsafe: non-square kernel KH=%d KW=%d (stock convSplitHW is "
                "square-only)" % (KH, KW),
                "pad the kernel to a square KxK or fall back to convgen")
    if C % 16 != 0:
        return (False,
                "unsafe: C=%d is not a multiple of 16 (stock f16 convSplitHW "
                "requires C%%16==0)" % C,
                "pad C to the next multiple of 16 (C'=%d)" % _align(C, 16))
    if OC not in (1, 2, 4, 8) and OC % 16 != 0:
        if OC < 16:
            oc_hint = ("pad OC to 16 (or use the stock depthwise/1x1 "
                       "channel counts 1/2/4/8)")
        else:
            oc_hint = ("pad OC to the next multiple of 16 (OC'=%d)"
                       % _align(OC, 16))
        return (False,
            "unsafe: OC=%d is not in {1,2,4,8} and not a multiple of 16 "
            "(stock f16 convSplitHW rejects this channel count)" % OC,
            oc_hint)

    # ---- K>=1 full-resolution width alignment (task-65/67 + task-69) ----
    # The stock kernel's tile bug fires for K>=1 convs when OC>64 and the
    # full-resolution conv output width is not 16-aligned.
    # task-65 found K=1 OW>16 cases; task-67 stage4_conv2 (Wf=14 OC=512
    # H=11 row band) shows K=1 OW<=16 also fails; task-69 kc-conv2
    # squeezenet11 conv21 (K=3 pad=1 H=13 W=13 C=64 OC=256, OW=13) shows
    # the task-54 "OW<=16 single-column" exemption is false for OC>64
    # with K>=2 too (36.2% ndiff, NaN, bad 8-row x 16-OC blocks; W16 pad
    # G3/G4 PASS; G5 OC=64 W13 PASS).
    # OC<=64 is a device-verified safe class for K=1 regardless of width
    # (task-54 C1_k1_w56_c64oc64 etc PASS; FSR4 "OC<=64 all safe"; bad
    # tiles repeat per 64-OC block), and for K>=2 only at OW<=16
    # (task-54 single-column matrix + task-69 G5).  C=16 is NOT an
    # exception when OC>64: FSR4 scale 5.2 measured C=16 OC=128 H=23
    # W=40/60 BAD, and task-69 removes the OW<=16 exemption for OC>64.
    # G1 (C=48 OC=192 K=3 W13) is device PASS but is conservatively
    # rejected by this unified rule.
    # For a stride>1 layer OW is the canonical unit-stride width BEFORE
    # the downsample copy (stage3_conv2: W=28 stride2 -> logical OW=14 but
    # canonical OW=28 is UNSAFE; stage4_conv2: W=14 stride2 -> logical OW=7
    # but full-res OW=14 is UNSAFE).  Evaluate this for f16 and i8 / stride1
    # and stride2 before the dtype/stride rejections so an unaligned node
    # always receives the geometry diagnostic.
    if dtype_s in ("f16", "i8") and OC > 64:
        Hp0 = H + 2 * pad
        Wp0 = W + 2 * pad
        OH0 = Hp0 - KH + 1
        OW0 = Wp0 - KW + 1  # full-resolution width, ignoring stride
        if OW0 % 16 != 0:
            sug0, smem0, _W20 = _width_pad_suggestion(
                dtype_s, H, W, C, OC, KH, KW, pad, OH0, OW0)
            stride_note = (
                " (stride=%d: full-resolution output width before stride "
                "downsampling is OW=%d)" % (stride, OW0)
                if stride != 1 else "")
            if KH == 1:
                return (False,
                        "unsafe: K=1 %s convSplitHW width alignment %s -> "
                        "OH=%d OW=%d (OW%%16=%d)%s; K=1 stock convSplitHW "
                        "corrupts output tiles when full-res OW%%16!=0 and "
                        "OC>64 (task-65: resnet18_v2 stage2_conv2 K=1 stride2 "
                        "C64->OC128 W=56, stage3_conv2 C128->OC256 W=28; "
                        "task-67: stage4_conv2 K=1 Wf=14 OC=512 H=11 row band "
                        "writes last output row into weight smem C-block0; "
                        "batch_K1big*.json raw probes show P7 W13 OC512 PASS, "
                        "Q5 W14 OC448 PASS, Q7 W15 OC256 PASS, P12 pad "
                        "W14->16 PASS (and other H<=10/aligned cases), so this "
                        "unified OC>64 unaligned rejection is "
                        "conservative/fail-closed)"
                        % (dtype_s, _shape_desc(H, W, C, OC, KH, KW, pad,
                                                stride),
                           OH0, OW0, OW0 % 16, stride_note),
                        sug0)
            return (False,
                    "unsafe: K=%d %s convSplitHW width alignment %s -> "
                    "OH=%d OW=%d (OW%%16=%d)%s; K>=2 stock convSplitHW "
                    "corrupts output tiles when full-res OW%%16!=0 and "
                    "OC>64 (task-69 kc-conv2 squeezenet11 conv21 K=3 pad=1 "
                    "H=13 W=13 C=64->OC=256: 36.2%% ndiff, max_abs=1056, "
                    "bad 8-row x 16-OC blocks/NaN; G2 single-node reproduced "
                    "it; width-pad W13->W16 G3/G4 PASS; G5 C=64 OC=64 W13 "
                    "PASS; G1 C=48 OC=192 W13 raw PASS is conservatively "
                    "rejected by the OC>64 rule; task-54's OW<=16 exemption "
                    "is removed for OC>64 and C=16/OC=16 is not an "
                    "exception; fail-closed)"
                    % (KH, dtype_s, _shape_desc(H, W, C, OC, KH, KW, pad,
                                                stride),
                       OH0, OW0, OW0 % 16, stride_note),
                    sug0)

    if dtype_s != "f16":
        return (False,
                "unsafe: dtype=%s is not covered by the convSplitHW geometry "
                "safety matrix (task-54 measured f16 only; i8 tile safety is "
                "unverified)" % dtype_s,
                "use f16 for stock convSplitHW until i8 geometry is device-"
                "probed; otherwise use convgen")

    if stride != 1 or dilation != 1 or group != 1:
        return (False,
                "unsafe: stride=%d dilation=%d group=%d (stock convSplitHW "
                "only supports stride=dilation=group=1)"
                % (stride, dilation, group),
                "use convgen for strided/dilated/grouped conv, or lower to "
                "K=1 / unit stride")

    p5, p6, p7, OH, OW, Hp, Wp, Kp = _smem(
        dtype_s, H, W, C, OC, KH, KW, pad)
    if OH <= 0 or OW <= 0:
        return (False,
                "unsafe: invalid output size OH=%d OW=%d for %s"
                % (OH, OW, _shape_desc(H, W, C, OC, KH, KW, pad, stride)),
                "increase H/W or reduce kernel/padding so OH>0 and OW>0")
    smem = p5 + p6 + p7
    if smem >= SMEM_LIMIT:
        maxh = _max_band_h(dtype_s, H, W, C, OC, KH, KW, pad)
        hint = ("; max safe row band H<=%d with this W" % maxh
                if 0 < maxh < H else "")
        return (False,
                "unsafe: smem p5+p6+p7=%d (p5=%d p6=%d p7=%d) >= 0x80000 "
                "(512 KiB) for %s"
                % (smem, p5, p6, p7,
                   _shape_desc(H, W, C, OC, KH, KW, pad, stride)),
                "split rows/columns into smaller segments%s or fall back to "
                "convgen; stock convSplitHW corrupts output at >= 0x80000"
                % hint)

    # ---- verified-safe classes (task-54 + task-65/67 + task-69) --------
    # K>=1 OC>64 unaligned full-res OW was rejected above.  Remaining safe
    # classes are: K=1 OC<=64; aligned OW%16==0; K>=2 OW<=16 with OC<=64
    # (task-54 single-column matrix + task-69 G5 K3 W13 C64 OC64; the
    # OW<=16 exemption no longer applies to OC>64); and C=16/OC=16 for
    # OC<=64 (task-54 sample).  Conservative: not every C/K combination is
    # proof-checked; G1 C=48 OC=192 W13 is rejected despite raw PASS.
    if KH == 1 and OC <= 64:
        return (True,
                "safe: K=1 f16 OC=%d <= 64 (task-54 K1 probes OC48/64 "
                "W13..64 PASS; FSR4 probes OC<=64 all PASS; task-67 "
                "OC<=64 safe class retained; bad tiles repeat per 64-OC "
                "block; %s OW=%d)"
                % (OC, _shape_desc(H, W, C, OC, KH, KW, pad, stride), OW),
                "")
    if OW % 16 == 0:
        return (True,
                "safe: OW=%d is a multiple of 16 (task-54 matrix; task-69 "
                "aligned class retained; %s)"
                % (OW, _shape_desc(H, W, C, OC, KH, KW, pad, stride)),
                "")
    if OW <= 16 and OC <= 64:
        return (True,
                "safe: K>=2 OW=%d <= 16 with OC=%d <= 64 single-column tile "
                "(task-54 matrix + task-69 G5 K3 W13 C64 OC64 PASS; "
                "OW<=16 no longer exempts OC>64; conservative for all C/K; "
                "%s)"
                % (OW, OC, _shape_desc(H, W, C, OC, KH, KW, pad, stride)),
                "")
    if C == 16 or OC == 16:
        return (True,
                "safe: C=16 or OC=16 with OC<=64 (task-54 matrix sample all "
                "PASS; task-69 C=16 is not an exception for OC>64; %s OW=%d)"
                % (_shape_desc(H, W, C, OC, KH, KW, pad, stride), OW),
                "")

    # ---- conservative UNSAFE: remaining non-aligned multi-tile shapes --
    sug, smem2, W2 = _width_pad_suggestion(
        dtype_s, H, W, C, OC, KH, KW, pad, OH, OW)
    shape = _shape_desc(H, W, C, OC, KH, KW, pad, stride)
    reason = (
        "unsafe: f16 convSplitHW geometry %s -> OH=%d OW=%d (OW%%16=%d); "
        "K>=2, OW>16, OW%%16 != 0, C=%d OC=%d; stock kernel corrupts output "
        "tiles in the task-54 matrix (e.g. resnet18_v2 stage1_conv0 "
        "H=28 W=56 C=64 OC=64 K=3 p=1)"
        % (shape, OH, OW, OW % 16, C, OC))
    return (False, reason, sug)


# ---------------------------------------------------------------------------
# Plan node parsing (stock convSplitHW node line / arg list)
# ---------------------------------------------------------------------------

def _parse_uint(s: str) -> Optional[int]:
    s = s.strip()
    if not s:
        return None
    try:
        return int(s, 0)
    except ValueError:
        if s.isdigit():
            return int(s, 10)
        return None


def _collect_args(args: Sequence[str]) -> List[str]:
    """Return normalized ``prefix:...`` arg tokens (strip ``arg=``)."""
    out: List[str] = []
    for raw in args:
        t = str(raw).strip()
        if not t:
            continue
        if t.startswith("arg="):
            out.append(t[4:])
        elif ":" in t and t.split(":", 1)[0] in _ARG_PREFIXES:
            out.append(t)
    return out


def _arg_hex(tok: str) -> Tuple[Optional[bytes], Optional[str]]:
    parts = tok.split(":")
    if len(parts) < 2:
        return None, "missing hex payload in %r" % tok
    if parts[0] not in _DESC_PREFIXES:
        return None, "unsupported descriptor prefix %r in %r" % (parts[0], tok)
    h = parts[1].strip()
    if h[:2].lower() == "0x":
        h = h[2:]
    try:
        return bytes.fromhex(h), None
    except ValueError as exc:
        return None, "bad hex payload in %s descriptor: %s" % (parts[0], exc)


def _u16(buf: bytes, off: int, what: str) -> int:
    if off + 2 > len(buf):
        raise ValueError("%s truncated (need offset %#x, have %d bytes)"
                         % (what, off, len(buf)))
    return struct.unpack_from("<H", buf, off)[0]


def _u16x3(buf: bytes, off: int, what: str) -> Tuple[int, int, int]:
    return (_u16(buf, off, what), _u16(buf, off + 2, what),
            _u16(buf, off + 4, what))


def parse_conv_split_node_args(args: Sequence[str]
                               ) -> Tuple[Optional[Dict[str, Any]],
                                          Optional[str]]:
    """Decode a stock ``convSplitHW`` node's geometry from plan arguments.

    Returns ``(geometry, None)`` on success or ``(None, error)`` if the args
    cannot be safely reconstructed or are internally inconsistent.  The caller
    (``xmnpu_guard.validate_plan``) turns errors into hard
    ``E_CONV_GEOMETRY`` findings.
    """
    toks = _collect_args(args)
    if len(toks) < 20:
        return None, ("expected 5 descriptors + 15 u32 scalars (20 args), "
                      "got %d" % len(toks))
    descs = toks[:5]
    # s0..s2 are the input/weight/output TMA structs; s3 is the 56-byte
    # conv_s3 descriptor; s4 is the SDP TMA (raw for f16, va5 for i8).
    for i in range(3):
        if descs[i].split(":", 1)[0] not in ("va5", "va"):
            return None, ("s%d descriptor must be va5/va (got %r)"
                          % (i, descs[i].split(":", 1)[0]))
    if descs[3].split(":", 1)[0] != "raw":
        return None, ("s3 descriptor must be raw:... (got %r)"
                      % descs[3].split(":", 1)[0])
    if descs[4].split(":", 1)[0] not in ("raw", "va5", "va"):
        return None, ("s4 descriptor must be raw/va5 (got %r)"
                      % descs[4].split(":", 1)[0])

    blocks: List[bytes] = []
    for i, d in enumerate(descs[:3]):
        b, err = _arg_hex(d)
        if err:
            return None, "s%d descriptor: %s" % (i, err)
        assert b is not None
        if len(b) < 0x20:
            return None, ("s%d TMA descriptor too short (%d bytes, need >=32)"
                          % (i, len(b)))
        blocks.append(b)
    s0, s1, s2 = blocks
    s3, err = _arg_hex(descs[3])
    if err:
        return None, "s3 descriptor: %s" % err
    assert s3 is not None
    if len(s3) < 0x22:
        return None, ("s3 conv descriptor too short (%d bytes, need >=34)"
                      % len(s3))
    s4, err = _arg_hex(descs[4])
    if err:
        return None, "s4 descriptor: %s" % err
    assert s4 is not None
    if len(s4) < 0x10:
        return None, ("s4 SDP descriptor too short (%d bytes)" % len(s4))

    vals: List[int] = []
    for tok in toks[5:20]:
        parts = tok.split(":")
        if len(parts) < 2 or parts[0] not in ("u32", "u64"):
            return None, ("scalar argument %r is not u32/u64" % tok)
        v = _parse_uint(parts[1])
        if v is None or v < 0 or v > 0xFFFFFFFF:
            return None, "bad u32 scalar %r" % tok
        vals.append(v)
    (p5, p6, p7, OH, OW, Hp, Wp, pad_neg1, pad_neg2,
     stride1, stride2, is_i8_flag, p17, p18, p19) = vals

    # ---- s3 conv descriptor ------------------------------------------
    b0, b1 = s3[0], s3[1]
    if b0 == 0 or b0 % 16 != 0 or b1 == 0 or b1 % 16 != 0:
        return None, ("s3 kernel bytes invalid: b0=%#x b1=%#x "
                      "(expected 16*KH/16*KW)" % (b0, b1))
    KH, KW = b0 // 16, b1 // 16
    gate = s3[3]
    if gate == 0x52:
        dtype = "f16"
    elif gate == 0x20:
        dtype = "i8"
    else:
        return None, ("s3 dtype gate %#x is neither 0x52 (f16) nor 0x20 "
                      "(i8)" % gate)
    if is_i8_flag not in (0, 1):
        return None, "p16 (is_i8) must be 0 or 1, got %d" % is_i8_flag
    if (gate == 0x20) != bool(is_i8_flag):
        return None, ("s3 dtype gate %#x disagrees with p16 is_i8=%d"
                      % (gate, is_i8_flag))

    C, Wp3, Hp3 = _u16x3(s3, 0x0e, "s3 dims(C,Wp,Hp)")
    OC, OW3, OH3 = _u16x3(s3, 0x14, "s3 dims(OC,OW,OH)")
    if (Wp3, Hp3) != (Wp, Hp):
        return None, ("s3 Hp/Wp=(%d,%d) disagree with p10/p11=(%d,%d)"
                      % (Hp3, Wp3, Hp, Wp))
    if (OC, OW3, OH3) != (OC, OW, OH):
        return None, ("s3 OC/OW/OH=(%d,%d,%d) disagree with p9/p8/OC="
                      "(%d,%d,%d)" % (OC, OW3, OH3, OC, OW, OH))
    if pad_neg1 != pad_neg2:
        return None, ("asymmetric pad p12=%d p13=%d (stock convSplitHW "
                      "descriptor expects symmetric -pad)" % (pad_neg1, pad_neg2))
    signed_pad = pad_neg1 if pad_neg1 < 0x80000000 else pad_neg1 - 0x100000000
    if signed_pad > 0:
        return None, ("p12/p13=%d is not a two's-complement -pad value"
                      % pad_neg1)
    pad = -signed_pad
    if stride1 != stride2:
        return None, ("p14=%d p15=%d disagree (expected stride,stride)"
                      % (stride1, stride2))
    stride = stride1
    if stride <= 0:
        return None, "p14/p15 stride=%d must be positive" % stride
    if p17 < 0 or p18 < 0 or p19 not in (0, 1):
        return None, "invalid p17/p18/p19=%d/%d/%d" % (p17, p18, p19)
    if p19 != (0 if is_i8_flag else 1):
        return None, ("p19=%d disagrees with p16 is_i8=%d (f16 flag)"
                      % (p19, is_i8_flag))

    H = Hp - 2 * pad
    W = Wp - 2 * pad
    if H <= 0 or W <= 0:
        return None, ("reconstructed H=%d W=%d non-positive from Hp=%d "
                      "Wp=%d pad=%d" % (H, W, Hp, Wp, pad))
    exp_OH = (Hp - KH) // stride + 1
    exp_OW = (Wp - KW) // stride + 1
    if OH != exp_OH or OW != exp_OW:
        return None, ("output dims p8/p9=(%d,%d) disagree with Hp=%d Wp=%d "
                      "K=%dx%d stride=%d (expected %d,%d)"
                      % (OH, OW, Hp, Wp, KH, KW, stride, exp_OH, exp_OW))

    # ---- cross-check TMA descriptors s0,s1,s2 --------------------------
    c0, w0, h0 = _u16x3(s0, 0x08, "s0 dims(C,W,H)")
    c0b, wp0, hp0 = _u16x3(s0, 0x1a, "s0 padded dims(C,Wp,Hp)")
    if (c0, w0, h0) != (C, W, H):
        return None, ("s0 logical dims (C,W,H)=(%d,%d,%d) disagree with "
                      "reconstructed (%d,%d,%d)" % (c0, w0, h0, C, W, H))
    if (c0b, wp0, hp0) != (C, Wp, Hp):
        return None, ("s0 padded dims (C,Wp,Hp)=(%d,%d,%d) disagree with "
                      "(%d,%d,%d)" % (c0b, wp0, hp0, C, Wp, Hp))
    kp = _kprime(dtype, C, OC, KH, KW)
    kp1, oc1, n1 = _u16x3(s1, 0x08, "s1 dims(Kp,OC,1)")
    if (kp1, oc1, n1) != (kp, OC, 1):
        return None, ("s1 weight dims (Kp,OC,1)=(%d,%d,%d) disagree with "
                      "computed (%d,%d,1)" % (kp1, oc1, n1, kp, OC))
    oc2, ow2, oh2 = _u16x3(s2, 0x08, "s2 dims(OC,OW,OH)")
    if (oc2, ow2, oh2) != (OC, OW, OH):
        return None, ("s2 output dims (OC,OW,OH)=(%d,%d,%d) disagree with "
                      "(%d,%d,%d)" % (oc2, ow2, oh2, OC, OW, OH))

    # ---- cross-check p5..p7 smem against conv_node_params formulas -----
    bpp = 1 if dtype == "i8" else 2
    align_w = 32 if dtype == "i8" else 16
    p5c = Hp * C * _align(Wp, align_w) * bpp
    p6c = OH * _align(OW * OC * bpp, 512)
    p7c = OC * kp * bpp
    if (p5, p6, p7) != (p5c, p6c, p7c):
        return None, ("p5/p6/p7=(%d,%d,%d) disagree with geometry formulas "
                      "(%d,%d,%d)" % (p5, p6, p7, p5c, p6c, p7c))

    return ({
        "dtype": dtype,
        "is_i8": bool(is_i8_flag),
        "H": H, "W": W, "C": C, "OC": OC,
        "KH": KH, "KW": KW, "pad": pad, "stride": stride,
        "dilation": 1, "group": 1,
        "Hp": Hp, "Wp": Wp, "OH": OH, "OW": OW, "Kp": kp,
        "p5": p5, "p6": p6, "p7": p7, "smem": p5 + p6 + p7,
        "p17": p17, "p18": p18, "p19": p19,
    }, None)


def parse_conv_split_node_line(line: str
                               ) -> Tuple[Optional[Dict[str, Any]],
                                          Optional[str]]:
    """Decode a plan text line beginning with ``node ... convSplitHW ...``."""
    toks = line.split("#", 1)[0].strip().split()
    if len(toks) < 4 or toks[0] != "node":
        return None, "not a plan node line"
    if toks[3] != "convSplitHW":
        return None, "kernel %r is not convSplitHW" % toks[3]
    return parse_conv_split_node_args(toks[4:])


__all__ = [
    "SMEM_LIMIT",
    "check_convsplit_geometry",
    "parse_conv_split_node_args",
    "parse_conv_split_node_line",
]
