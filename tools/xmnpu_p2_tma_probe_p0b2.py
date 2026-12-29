#!/usr/bin/env python3
"""P2-AB2b-W4bLite: dispatch=2, K=2, B box rows=2, 8-row B tensor offline probe.

This is the P0-D W4b-lite mechanism probe from
``notes/xmnpu-p2-ab2b-full-resolution-plan.md`` (commit 523a091).  It is a
new, independent kernel/ELF/plan contract (the frozen W2/W3/W4a ELF is NOT
reused or modified):

  * A: box1 / tensor rows 8, f00=0x1b010, window [0x0000,0x0800),
       TMA ``512,1,1:512,8,1,1:512,1,1,1``
  * B: box2 / tensor rows 8, f00=0x10, window [0x8000,0x9000),
       subbuf ab+0x4000 (8*512 f32 = 16384 B), TMA
       ``512,8,1:512,8,1,1:512,2,1,1`` (source rows d..d+1 for block d;
       max consumed tensor row = (dispatch-1)+(box_rows-1) = 2 < 8)
  * C: box1 / tensor rows 8, f10=0x1006, window [0x4000,0x4800),
       C buffer 16384 B, only out[0:4096) (C rows 0 and 1) is compared
  * launch: dispatch=2, block=512, traversal=0, shared=0x20000, K=2
  * plan: buf ab 32768 zero / subbuf a ab 0 16384 /
          subbuf b ab 16384 16384 / buf c 16384 zero / single node dispatch=2

The new 128-word kernel ``ProbeAb2bW4bLiteD2K2N512F32`` is assembled from
pinned stock/AB2 words plus a new 24-word K=2 body: prefix 55 (word48 B
window 0x8000), body 24 (ramp 3 with acc=1.0f + two 8-word rounds + C store
5), suffix 44, NOP pad 5.  Each round k in {0,1} is
``movi_v(v9, 4k); a00 T=9 A[d,k]; movi_v(v2, 0x8000+0x800k); B_CFG;
a00 T=2 B vector; SYNC4; MUL; ADD``, i.e. the pinned M8N round pattern
truncated to two rounds; no new f00/f10/window immediate is guessed.

The sentinel design distinguishes: the offset application point
(TMA source row vs VMEM/read-address vs double application), A/B/C row
offsets under dispatch=2, K=2 accumulation order, and FMA vs two-step
rounding with a non-zero initial accumulator (1.0f).  A CPU oracle and
exact-Fraction hypothesis predictions are provided; every hypothesis
prediction is pairwise distinct over the 4096 compared bytes.

Device NOT RUN: exact ELF/plan SHAs are generated and frozen offline; a
single device window requires separate lead approval.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import struct
import subprocess
import sys
from fractions import Fraction
from typing import Any

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import xmnpu_asm as A
import xmnpu_elf as E
import xmnpu_p2_gemm_ab2 as AB2

# ---------------------------------------------------------------------------
# Probe identity / contract names (independent of W2/W3/W4a)
# ---------------------------------------------------------------------------

P0B2_DIR_DEFAULT = os.path.join("artifacts", "xmnpu", "p2gemm_static",
                               "ab2b_p0b2")

P0B2_PROBE = "P2-AB2b-P0B2"
P0B2_STAGE = "P2-AB2b-P0B2"
P0B2_TEMPLATE = "tma_probe_ab2b_p0b2_f32"
P0B2_CONTRACT_NAME = "tma_probe_ab2b_p0b2_f32_plan"
P0B2_MARKER = "P2-AB2b-P0B2"
P0B2_KERNEL = "ProbeAb2bW4bLiteD2K2N512F32"
P0B2_MODULE = "probe_p2_ab2b_w4b_lite.mida"
P0B2_STEM = "tma_ab2b_p0b2_d2k2n512"

# Pinned digests (filled from the first offline build; see note)
P0B2_ELF_SHA256 = "9bda4e7d3d0dddd23f96795f0eb0af49af82275febf8e1c37f2bf7a0c43f3c40"
P0B2_INPUT_SHA256 = "ed13298534e49ca7734f94bb4524255bf89ac5a9f4cebc79cdd3e341119fcb4f"
P0B2_EXPECTED_SHA256 = "a3521e7ec334ef541c0ed2d1ea6f4105fe817cc8273d1eae5b7bf2de4f553eba"
P0B2_PLAN_SHA256 = "c5bf499b4ba2d5d0d1fc4404166de1f848050c0cd4a54b832c415fa71d70f0f6"
P0B2_META_SHA256 = "b9a7e660d64b5073bee719742a69035ea63c6a1971a646e67302747b7b77d00e"

P0B2_WAIVED_COUNT = 12  # 2x d4c/06 + 10x d60 in the new ELF

P0B2_INPUT_SEED = None  # explicit sentinel pattern; no RNG

# ---------------------------------------------------------------------------
# Geometry constants (all windows / f00 / f10 reused from pinned W2/W3/W4a)
# ---------------------------------------------------------------------------

P0B2_WIDTH = 512
P0B2_ROWS = 8
P0B2_K = 2
P0B2_DISPATCH = 2
P0B2_BLOCK = 512
P0B2_TRAVERSAL = 0
P0B2_SHARED = 0x20000

P0B2_A_BOX_ROWS = 1
P0B2_B_BOX_ROWS = 8
P0B2_C_BOX_ROWS = 2
P0B2_A_TENSOR_ROWS = 8
P0B2_B_TENSOR_ROWS = 8
P0B2_C_TENSOR_ROWS = 8

P0B2_A_WINDOW_START = 0x0000
P0B2_A_WINDOW_END = 0x0800
P0B2_C_WINDOW_START = 0x4000
P0B2_C_WINDOW_END = 0x4800
P0B2_C_WORST_WRITE_END = 0x6000
P0B2_C_ALLOC_END = 0x8000
P0B2_DECLARED_WINDOW_OVERRUN_BYTES = 0x1800
P0B2_B_WINDOW_START = 0x8000
P0B2_B_WINDOW_END = 0xC000
P0B2_B_TENSOR_END = P0B2_B_WINDOW_START + P0B2_B_TENSOR_ROWS * P0B2_WIDTH * 4
P0B2_STOCK_B_WINDOW_START = 0x0000  # stock DemoAdd B window before the move

P0B2_ROW_BYTES = P0B2_WIDTH * 4                 # 0x800 = 2048 B
P0B2_A_BOX_BYTES = P0B2_A_BOX_ROWS * P0B2_ROW_BYTES   # 0x800
P0B2_B_BOX_BYTES = P0B2_B_BOX_ROWS * P0B2_ROW_BYTES   # 0x1000 = 4096 B
P0B2_C_BOX_BYTES = P0B2_C_BOX_ROWS * P0B2_ROW_BYTES   # 0x1000
P0B2_C_BOX_END = P0B2_C_WINDOW_START + P0B2_C_BOX_BYTES   # 0x5000
P0B2_C_ALLOC_END = 0x8000  # C allocation upper bound [0x4000,0x8000)
P0B2_A_BYTES = P0B2_ROWS * P0B2_ROW_BYTES        # 16384
P0B2_B_BYTES = P0B2_ROWS * P0B2_ROW_BYTES        # 16384
P0B2_C_BYTES = P0B2_ROWS * P0B2_ROW_BYTES        # 16384
P0B2_B_SUBBUF_OFFSET = P0B2_A_BYTES             # 0x4000 = 16384
P0B2_INPUT_BYTES = P0B2_A_BYTES + P0B2_B_BYTES   # 32768
P0B2_OUTPUT_BYTES = P0B2_C_BYTES                # 16384
P0B2_COMPARE_ROWS = (0, 1)
P0B2_COMPARE_BYTES = len(P0B2_COMPARE_ROWS) * P0B2_ROW_BYTES  # 4096
P0B2_VALID_OUTPUT_BYTES = P0B2_COMPARE_BYTES    # 4096
P0B2_EXPECTED_BYTES = P0B2_COMPARE_BYTES        # 4096
P0B2_UNDEFINED_ROWS = (2, 3, 4, 5, 6, 7)
P0B2_COMPARE_RANGE = "out[0:4096]"

# TMA geometry strings: box/tensor rows are pinned except B P3 box rows=2.
P0B2_TMA_GEOMETRY = {
    "a": "512,1,1:512,8,1,1:512,1,1,1",
    "b": "512,8,1:512,8,1,1:512,8,1,1",
    "c": "512,2,1:512,8,1,1:512,2,1,1",
}
P0B2_PLAN_ARGS = (
    "tma:a:3:0:512,1,1:512,8,1,1:512,1,1,1",
    "tma:b:3:1:512,8,1:512,8,1,1:512,8,1,1",
    "tma:c:3:2:512,2,1:512,8,1,1:512,2,1,1",
    "u32:0",
    "u32:0",
    "u32:0",
)
P0B2_LAUNCH = ("block=%d dispatch=%d traversal=%d shared=0x%x"
              % (P0B2_BLOCK, P0B2_DISPATCH, P0B2_TRAVERSAL, P0B2_SHARED))
P0B2_PLAN_BUFFER_LINES = (
    "buf ab 32768 zero",
    "subbuf a ab 0 16384",
    "subbuf b ab 16384 16384",
    "buf c 16384 out",
)

# ---------------------------------------------------------------------------
# Kernel word layout: 55 prefix + 24 body + 44 suffix + 5 NOP pad = 128
# ---------------------------------------------------------------------------

P0B2_PREFIX_WORDS_COUNT = 55
P0B2_BODY_WORDS_COUNT = 24
P0B2_SUFFIX_WORDS_COUNT = 44
P0B2_TOTAL_WORDS = 128
P0B2_PAD_WORDS_COUNT = 5
P0B2_BODY_START = 55
P0B2_SUFFIX_START = P0B2_BODY_START + P0B2_BODY_WORDS_COUNT   # 79
P0B2_PAD_START = P0B2_SUFFIX_START + P0B2_SUFFIX_WORDS_COUNT  # 123
P0B2_EXIT_POSITION = 108
P0B2_W_NOP = AB2.AB2_W_NOP

P0B2_W_A_F00 = 0xF00000000001B010
P0B2_W_B_WINDOW = 0xD2000F0100008000
P0B2_W_B_F00 = 0xF000000000000010
P0B2_W_C_WINDOW = 0xD2001F0100004000
P0B2_W_C_F10 = 0xF100000000001006
P0B2_W_ACC_INIT = A.movi_v(1, 0x3F800000)   # one-hot: v1 = 1.0f every lane

P0B2_BODY_WORDS = (
    # ramp config words (pinned stock DemoAdd words 55/56) + non-zero acc
    AB2.AB2_STOCK_WORDS[55],
    AB2.AB2_STOCK_WORDS[56],
    P0B2_W_ACC_INIT,
    # round k=0: A[d,0] uniform scalar + B window row 0 (B[d])
    A.movi_v(9, 0),
    AB2.AB2_W_A00_A,
    A.movi_v(2, 0x8000),
    AB2.AB2_W_B_CFG,
    AB2.AB2_W_A00_B,
    AB2.AB2_W_SYNC4_LOW0,
    AB2.AB2_W_MUL,
    AB2.AB2_W_ADD,
    # round k=1: A[d,1] uniform scalar + B window row 1 (B[d+1])
    A.movi_v(9, 4),
    AB2.AB2_W_A00_A,
    A.movi_v(2, 0x8800),
    AB2.AB2_W_B_CFG,
    AB2.AB2_W_A00_B,
    AB2.AB2_W_SYNC4_LOW0,
    AB2.AB2_W_MUL,
    AB2.AB2_W_ADD,
    # C store (rows 0/1 per block)
    AB2.AB2_W_STORE_BASE,
    AB2.AB2_W_STORE_CFG,
    AB2.AB2_W_A20,
    AB2.AB2_W_SYNC7,
    AB2.AB2_W_SYNC3,
)

P0B2_D44_POSITIONS = (12, 83)
P0B2_D4C_POSITIONS = (54, 79)
P0B2_A00_POSITIONS = (59, 62, 67, 70)
P0B2_A20_POSITIONS = (76,)
P0B2_T9_POSITIONS = (59, 67)
P0B2_T2_POSITIONS = (62, 70)
P0B2_D60_POSITIONS = (19, 39, 51, 52, 53, 63, 71, 77, 78, 90)
P0B2_D60_COUNT = len(P0B2_D60_POSITIONS)      # 10

P0B2_KEY_WORDS = {
    "A_f00": (34, P0B2_W_A_F00),
    "B_window": (48, P0B2_W_B_WINDOW),
    "B_f00": (49, P0B2_W_B_F00),
    "C_window": (105, P0B2_W_C_WINDOW),
    "C_f10": (106, P0B2_W_C_F10),
    "d44_prefix": (12, 0xD44F7F0200000026),
    "d44_suffix": (83, 0xD44F7F0200000018),
    "marker_54": (54, 0xD4C00F0600000000),
    "marker_79": (79, 0xD4C00F0600000000),
    "exit_108": (108, 0xD400000100000000),
}

P0B2_COMMENT_LINES = (
    "# xmnpu P2-AB2b-P0B2 D2 K=2 B-box2 C-box2 N=512 f32 plan-only "
    "probe (device_verified=false)",
    "# new 128-word K=2 ELF (independent contract; not the frozen W2/W3/W4a "
    "ELF)",
    "# A box1/tensor8 f00=0x1b010 window [0x0000,0x0800); B box2/tensor8 "
    "f00=0x10 window [0x8000,0x9000); C box2/tensor8 f10=0x1006 window "
    "[0x4000,0x4800) (declared end 0x4800 < C box end 0x5000)",
    "# per round k: movi_v(v9,4k)+a00 T=9 A[d,k]; movi_v(v2,0x8000+0x800k) + "
    "B_CFG B vector; 24-word body; dispatch=2",
    "# baseline H1: C[d,i] = rn_f32(rn_f32(1.0 + rn_f32(A[d,0]*B[d,i])) + "
    "rn_f32(A[d,1]*B[d+1,i]))",
    "# marker P2-AB2b-P0B2; device NOT RUN; rows 0..1 compared (out[0:4096]); "
    "single window only after lead approval",
)

# ---------------------------------------------------------------------------
# Sentinel input design (nonzero init, non-linear collision-free)
# ---------------------------------------------------------------------------

# A[d,k]: d=0..7 rows; only columns k=0,1 are non-zero (k=2..511 are +0.0f).
# A0_d = f32(1 + (d+1)*0.1234567); A1_d = f32(1 + (d+1)*0.2345678 + 2^-21)
P0B2_A0_D = tuple(float(np.float32(1 + (d + 1) * 0.1234567))
                 for d in range(8))
P0B2_A1_D = tuple(float(np.float32(1 + (d + 1) * 0.2345678 + 2.0 ** -21))
                 for d in range(8))

# B[r,i] special lanes (r=0..7):
#   lane0 = 1.0
#   lane1 = 2^(r-3) -> 0.125, 0.25, 0.5, 1, 2, 4, 8, 16
#   lane2..5 = four master rounding-sentinel columns (r=0..3 listed; r=4..7
#              use mv[r-4] * (1.5 + 0.25*(r-4)))
#   lane6 = r + 2 ; lane7 = -(r + 2)
#   lane i>=8 = f32(((r*131 + i*17) % 509 + 1) / 37.0)
P0B2_B_LANE0 = 1.0
P0B2_B_LANE1_D = tuple(float(np.float32(2.0 ** (r - 3))) for r in range(8))
P0B2_B_MASTER_LANES = (
    (1.55778563, 0.687399626, 2.3161304, 2.54222488),
    (2.81961751, 0.892931461, 14.6867666, 0.460380852),
    (1.60496938, 2.43814731, 15.9873018, 1.35524952),
    (0.838096678, 2.95320082, 13.6729403, 4.71468735),
)
P0B2_B_LANE6_D = tuple(float(r + 2) for r in range(8))
P0B2_B_LANE7_D = tuple(float(-(r + 2)) for r in range(8))
P0B2_B_MASTER_ROW_SCALE = (1.5, 1.75, 2.0, 2.25)

P0B2_H1_ROW0_FIRST8 = (
    3.358025074005127, 1.449074149131775, 3.5987467765808105,
    5.270102500915527, 5.813172340393066, 5.587492942810059,
    6.950618267059326, -4.950618267059326)
P0B2_H1_ROW1_FIRST8 = (
    3.7160496711730957, 2.0462963581085205, 5.259839057922363,
    23.690265655517578, 27.527679443359375, 24.769794464111328,
    10.617284774780273, -8.617284774780273)

# Hypothesis names (per-row / observed C rows).  "h1" is the baseline:
#   C[d,i] = rn_f32(rn_f32(1.0 + rn_f32(A[d,0]*B[d,i]))
#                    + rn_f32(A[d,1]*B[d+1,i]))        (two separate roundings)
P0B2_PER_ROW_HYPOTHESES = (
    "h1",
    "fma1",            # round1 fused: acc = rn(acc1 + A1*B1 exact)
    "fma0",            # round0 fused: acc1 = rn(1.0 + A0*B0 exact)
    "fma01",           # both rounds fused
    "single",          # one single rounding of 1 + p0 + p1
    "zero_init",       # accumulator starts at +0.0f
    "order_swapped",   # round1 accumulated first, then round0
    "k_only_k0",       # only round k=0 applied (1 + rn(A0*B0))
    "a_k1_reload",     # round1 reuses A[d,0] (A K offset not applied)
    "a_k0_reload",     # round0 uses A[d,1] (A K offset wrong way)
    "a_off0",          # block1 reads A[0] (A dispatch offset missing)
    "a_off2",          # block1 reads A[2] (A dispatch double)
    "b_kstride0",      # round1 re-reads B[d] (B box2 row1 wrong / stride 0)
    "b_off2",          # block1 round1 reads B[3] (B dispatch double)
    "b_off0",          # block1 reads B[0],B[1] (B dispatch offset missing)
    "vmem_fixed_tma",  # TMA start fixed 0 + B-only VMEM row d (row2 unloaded)
    "dbl_tma_vmem",    # TMA start busycyc d + B-only VMEM row d (row2 zero)
)
P0B2_C_HYPOTHESES = (
    "c_off0",          # block1 also writes C row0 (block1 wins) -> (H1row1, 0)
    "c_off2",          # block1 writes C row2 -> (H1row0, 0)
)
P0B2_HYPOTHESES = P0B2_PER_ROW_HYPOTHESES + P0B2_C_HYPOTHESES

P0B2_CLASSIFICATIONS = (
    "h1_exact",
    "hyp_fma1", "hyp_fma0", "hyp_fma01", "hyp_single", "hyp_zero_init",
    "hyp_order_swapped", "hyp_k_only_k0", "hyp_a_k1_reload",
    "hyp_a_k0_reload", "hyp_a_off0", "hyp_a_off2", "hyp_b_kstride0",
    "hyp_b_off2", "hyp_b_off0", "hyp_vmem_fixed_tma", "hyp_dbl_tma_vmem",
    "hyp_c_off0", "hyp_c_off2",
    "row_mismatch", "garbage_or_nan", "zero_row", "missing_row",
    "short_output", "oob_hang",
)

P0B2_RESULT_MATRIX = (
    {"observation": "out[0:4096] byte-identical to H1 expected "
                    "(row0/row1 = exact-Fraction H1 rows; lanes 0..7 = "
                    "[3.358..., 1.449..., ...])",
     "classification": "h1_exact",
     "interpretation": "H1 confirmed: block d consumes A row d, B rows "
                       "d..d+1 (k stride 1), writes C row d; K=2 two-round "
                       "two-step f32 (no FMA), nonzero init 1.0f, order k0 "
                       "then k1",
     "next": "single-node dispatch=2 K=2 mechanism confirmed; W4b-lite "
             "closes the dispatch/K=2 offset+rounding question"},
    {"observation": "out[0:4096] byte-identical to a non-H1 hypothesis row "
                    "pair (hyp_* classification in result.json)",
     "classification": "hyp_<name>",
     "interpretation": "see hypotheses table: FMA/order/single-rounding, "
                       "init, A/B/C row offset, or TMA-vs-VMEM offset "
                       "difference",
     "next": "stop; record FROZEN with that hypothesis; no retry"},
    {"observation": "row0 matches H1 but row1 differs (or vice versa)",
     "classification": "row_mismatch",
     "interpretation": "dispatch=2 row offset partly wrong (A/B/C offset "
                       "for block1) or undefined row content",
     "next": "fail-stop FROZEN; offline triage; no retry"},
    {"observation": "NaN / inf present in out[0:4096]",
     "classification": "garbage_or_nan",
     "interpretation": "illegal read/OOB or wrong row producer; B max "
                       "consumed row under H1 is 2 (<8) so an OOB read "
                       "implies an offset hypothesis",
     "next": "fail-stop FROZEN; offline triage"},
    {"observation": "row0 and/or row1 all +0.0f",
     "classification": "zero_row",
     "interpretation": "C row not written (C offset wrong) or zero "
                       "operands (window unloaded); see c_off0/c_off2",
     "next": "fail-stop FROZEN; offline triage"},
    {"observation": "out shorter than 4096 B (or missing)",
     "classification": "short_output / missing_row",
     "interpretation": "C window/box or runner output path wrong",
     "next": "fail-stop FROZEN; no retry"},
    {"observation": "runner timeout / non-zero rc / hang",
     "classification": "oob_hang",
     "interpretation": "hardware does not tolerate this K=2/dispatch=2 "
                       "configuration (unexpected: B rows are in-bounds)",
     "next": "stop; write FROZEN; no retry"},
)


class ProbeW4BError(Exception):
    pass


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _opcode(w: int) -> int:
    return (w >> 52) & 0xFFF


def _b4(w: int) -> int:
    return (w >> 32) & 0xFF


def elf_name_for_sha(elf_sha: str) -> str:
    return "probe_%s_%s.elf" % (P0B2_KERNEL, elf_sha[:10])


# ---------------------------------------------------------------------------
# Geometry / word checks
# ---------------------------------------------------------------------------

def check_probe_p0b2_geometry() -> list[str]:
    issues: list[str] = []
    if P0B2_WIDTH != 512:
        issues.append("width %d != 512" % P0B2_WIDTH)
    if P0B2_K != 2:
        issues.append("K %d != 2" % P0B2_K)
    if (P0B2_A_BOX_ROWS, P0B2_B_BOX_ROWS, P0B2_C_BOX_ROWS) != (1, 8, 2):
        issues.append("box rows A/B/C != 1/8/2")
    if (P0B2_A_TENSOR_ROWS, P0B2_B_TENSOR_ROWS, P0B2_C_TENSOR_ROWS) != (8, 8, 8):
        issues.append("tensor rows A/B/C != 8/8/8")
    if (P0B2_A_BOX_BYTES, P0B2_B_BOX_BYTES, P0B2_C_BOX_BYTES) != \
            (0x800, 0x4000, 0x1000):
        issues.append("box bytes A/B/C != 0x800/0x4000/0x1000")
    if P0B2_B_BOX_BYTES != P0B2_B_BOX_ROWS * P0B2_WIDTH * 4:
        issues.append("B box bytes != 8*512*4")
    if (P0B2_A_WINDOW_START, P0B2_A_WINDOW_END) != (0x0000, 0x0800):
        issues.append("A window != [0x0000,0x0800)")
    if (P0B2_C_WINDOW_START, P0B2_C_WINDOW_END) != (0x4000, 0x4800):
        issues.append("C window != [0x4000,0x4800)")
    if (P0B2_B_WINDOW_START, P0B2_B_WINDOW_END) != (0x8000, 0xC000):
        issues.append("B window != [0x8000,0xC000)")
    if P0B2_B_WINDOW_END != 0xC000:
        issues.append("B window is not [0x8000, 0x8000 + B box bytes)")
    if P0B2_B_TENSOR_END != P0B2_B_WINDOW_START + P0B2_B_TENSOR_ROWS * P0B2_ROW_BYTES:
        issues.append("B tensor end != 0x8000 + 8 rows")
    if P0B2_B_TENSOR_END > P0B2_SHARED:
        issues.append("B tensor end exceeds shared")
    if P0B2_A_WINDOW_END > P0B2_C_WINDOW_START \
            or P0B2_C_WINDOW_END > P0B2_B_WINDOW_START:
        issues.append("windows are not ordered A < C < B")
    if P0B2_B_WINDOW_START < P0B2_C_WINDOW_END:
        issues.append("B window overlaps/precedes C window")
    if P0B2_B_SUBBUF_OFFSET != P0B2_A_BYTES:
        issues.append("B subbuf offset != 16384")
    if P0B2_B_SUBBUF_OFFSET + P0B2_B_BYTES != P0B2_INPUT_BYTES:
        issues.append("B subbuf does not fit in ab")
    if (P0B2_DISPATCH, P0B2_BLOCK, P0B2_TRAVERSAL, P0B2_SHARED) != \
            (2, 512, 0, 0x20000):
        issues.append("launch constants != dispatch=2/block=512/traversal=0/"
                      "shared=0x20000")
    # In-bounds proof for the H1 hypothesis: block d consumes B rows
    # d..d+1 (box rows=2) => max consumed row = (dispatch-1)+(K-1) = 2.
    max_row = (P0B2_DISPATCH - 1) + (P0B2_K - 1)
    if max_row >= P0B2_B_TENSOR_ROWS:
        issues.append("B max consumed tensor row %d >= tensor rows %d"
                      % (max_row, P0B2_B_TENSOR_ROWS))
    if P0B2_B_WINDOW_START + (P0B2_B_BOX_ROWS - 1) * P0B2_ROW_BYTES \
            >= P0B2_B_TENSOR_END:
        issues.append("B box window exceeds B tensor end")
    if P0B2_C_BOX_END > P0B2_C_ALLOC_END:
        issues.append("C box end %#x exceeds C allocation end %#x"
                      % (P0B2_C_BOX_END, P0B2_C_ALLOC_END))
    if P0B2_C_BOX_END > P0B2_B_WINDOW_START:
        issues.append("C box end %#x overlaps B base %#x"
                      % (P0B2_C_BOX_END, P0B2_B_WINDOW_START))
    if P0B2_PLAN_BUFFER_LINES != (
            "buf ab 32768 zero", "subbuf a ab 0 16384",
            "subbuf b ab 16384 16384", "buf c 16384 out"):
        issues.append("plan buffer lines differ")
    if P0B2_TMA_GEOMETRY != {
            "a": "512,1,1:512,8,1,1:512,1,1,1",
            "b": "512,8,1:512,8,1,1:512,8,1,1",
            "c": "512,2,1:512,8,1,1:512,2,1,1"}:
        issues.append("TMA geometry differs")
    if P0B2_INPUT_BYTES != 32768:
        issues.append("input bytes != 32768")
    if P0B2_EXPECTED_BYTES != 4096 or P0B2_COMPARE_BYTES != 4096:
        issues.append("expected/compare bytes != 4096")
    if P0B2_VALID_OUTPUT_BYTES != 4096:
        issues.append("valid output bytes != 4096")
    if P0B2_OUTPUT_BYTES != 16384:
        issues.append("C output bytes != 16384")
    if P0B2_COMPARE_RANGE != "out[0:4096]":
        issues.append("compare range != out[0:4096]")
    if P0B2_UNDEFINED_ROWS != (2, 3, 4, 5, 6, 7):
        issues.append("undefined rows != 2..7")
    if P0B2_PAD_WORDS_COUNT != 5 or P0B2_BODY_WORDS_COUNT != 24:
        issues.append("body/pad word counts != 24/5")
    if P0B2_LAUNCH != "block=512 dispatch=2 traversal=0 shared=0x20000":
        issues.append("launch line mismatch")
    if P0B2_ELF_SHA256 in (getattr(_import_w2(), "W2_ELF_SHA256", None),):
        issues.append("W4b ELF SHA must differ from W2")
    return issues


def _import_w2():
    import xmnpu_p2_tma_probe_w2 as _W2
    return _W2


def check_probe_p0b2_words(words) -> list[str]:
    """Structural check for the exact 128-word W4b-lite K=2 kernel."""
    issues: list[str] = []
    ws = [int(w) & 0xFFFFFFFFFFFFFFFF for w in words]
    if len(ws) != P0B2_TOTAL_WORDS:
        return ["word count %d != %d" % (len(ws), P0B2_TOTAL_WORDS)]
    exp_prefix = list(AB2.AB2_PREFIX_WORDS)
    exp_prefix[48] = P0B2_W_B_WINDOW
    if ws[:P0B2_PREFIX_WORDS_COUNT] != exp_prefix:
        diff = next(i for i, (a, b) in enumerate(
            zip(ws, exp_prefix)) if a != b)
        issues.append("prefix differs at word %d: %s != %s"
                      % (diff, hex(ws[diff]), hex(exp_prefix[diff])))
    exp_body = list(P0B2_BODY_WORDS)
    if ws[P0B2_BODY_START:P0B2_SUFFIX_START] != exp_body:
        for i, (g, e) in enumerate(zip(ws[P0B2_BODY_START:P0B2_SUFFIX_START],
                                       exp_body)):
            if g != e:
                issues.append("body word %d: %s != %s"
                              % (P0B2_BODY_START + i, hex(g), hex(e)))
                break
    exp_suffix = list(AB2.AB2_SUFFIX_WORDS)
    if ws[P0B2_SUFFIX_START:P0B2_PAD_START] != exp_suffix:
        issues.append("suffix differs from AB2a stock suffix")
    if ws[P0B2_PAD_START:] != [P0B2_W_NOP] * P0B2_PAD_WORDS_COUNT:
        issues.append("pad words %d..%d are not all NOP"
                      % (P0B2_PAD_START, P0B2_TOTAL_WORDS - 1))
    for name, (idx, want) in P0B2_KEY_WORDS.items():
        if ws[idx] != want:
            issues.append("%s word %d=%s != %s"
                          % (name, idx, hex(ws[idx]), hex(want)))
    ops = [_opcode(w) for w in ws]
    d44 = tuple(i for i, op in enumerate(ops) if op == 0xD44)
    if d44 != P0B2_D44_POSITIONS:
        issues.append("d44 positions %r != %r" % (d44, P0B2_D44_POSITIONS))
    d4c = tuple(i for i, op in enumerate(ops) if op == 0xD4C)
    if d4c != P0B2_D4C_POSITIONS:
        issues.append("d4c positions %r != %r" % (d4c, P0B2_D4C_POSITIONS))
    if any(_b4(ws[i]) != 0x06 for i in d4c):
        issues.append("d4c markers must all be b4=0x06 (no d4c/02 back-edge)")
    if any(op == 0xD02 for op in ops):
        issues.append("d02 count instruction must not appear")
    if any(op == 0xD54 for op in ops):
        issues.append("d54 branch must not appear")
    if any(_opcode(w) == 0xD4C and _b4(w) == 0x02 for w in ws):
        issues.append("d4c/02 back-edge must not appear")
    a00 = tuple(i for i, op in enumerate(ops) if op == 0xA00)
    if a00 != P0B2_A00_POSITIONS:
        issues.append("a00 positions %r != %r" % (a00, P0B2_A00_POSITIONS))
    a20 = tuple(i for i, op in enumerate(ops) if op == 0xA20)
    if a20 != P0B2_A20_POSITIONS:
        issues.append("a20 positions %r != %r" % (a20, P0B2_A20_POSITIONS))
    t9 = tuple(i for i in a00 if ((ws[i] >> 12) & 0xF) == 9)
    t2 = tuple(i for i in a00 if ((ws[i] >> 12) & 0xF) == 2)
    if t9 != P0B2_T9_POSITIONS:
        issues.append("T=9 a00 positions %r != %r" % (t9, P0B2_T9_POSITIONS))
    if t2 != P0B2_T2_POSITIONS:
        issues.append("T=2 a00 positions %r != %r" % (t2, P0B2_T2_POSITIONS))
    d60 = tuple(i for i, op in enumerate(ops) if op == 0xD60)
    if d60 != P0B2_D60_POSITIONS:
        issues.append("d60 positions %r != %r" % (d60, P0B2_D60_POSITIONS))
    if ws[P0B2_EXIT_POSITION] != 0xD400000100000000:
        issues.append("exit word %d is not d400000100000000"
                      % P0B2_EXIT_POSITION)
    # The two round loads must be ordered with distinct A offset (0,4) and
    # distinct B base (0x8000,0x8800) and the SAME pinned B_CFG/A00_B words.
    if ws[58] != A.movi_v(9, 0) or ws[66] != A.movi_v(9, 4):
        issues.append("round A offsets are not 4-byte 0 then 4")
    if ws[60] != A.movi_v(2, 0x8000) or ws[68] != A.movi_v(2, 0x8800):
        issues.append("round B bases are not 0x8000 then 0x8800")
    if ws[61] != AB2.AB2_W_B_CFG or ws[69] != AB2.AB2_W_B_CFG:
        issues.append("round B_CFG words are not the pinned stock word")
    if ws[57] != P0B2_W_ACC_INIT:
        issues.append("acc init word 57 is not movi_v(v1, 1.0f)")
    return issues


def build_probe_p0b2_words() -> list[int]:
    prefix = list(AB2.AB2_PREFIX_WORDS)
    prefix[48] = P0B2_W_B_WINDOW
    suffix = list(AB2.AB2_SUFFIX_WORDS)
    words = (prefix + list(P0B2_BODY_WORDS) + suffix
             + [P0B2_W_NOP] * P0B2_PAD_WORDS_COUNT)
    issues = check_probe_p0b2_words(words)
    if issues:
        raise ProbeW4BError("built W4b words failed check: "
                            + "; ".join(issues))
    if len(words) != P0B2_TOTAL_WORDS:
        raise ProbeW4BError("W4b word count %d != %d"
                            % (len(words), P0B2_TOTAL_WORDS))
    return words


# ---------------------------------------------------------------------------
# ELF
# ---------------------------------------------------------------------------

def build_probe_p0b2_elf() -> tuple[bytes, list[int]]:
    words = build_probe_p0b2_words()
    asm = A.Asm()
    asm.words_raw(words)
    kd = A.kernel_def(
        P0B2_KERNEL, asm, sreg=AB2.AB2_SREG, vreg=AB2.AB2_VREG,
        arg=AB2.AB2_KERNEL_ARG, dsmem=AB2.AB2_DSMEM_BYTES,
        abi=AB2.AB2_ABI, info=AB2.AB2_KERNEL_INFO,
        control_raw=AB2.AB2_CONTROL_RAW, mode_raw=AB2.AB2_MODE_RAW,
        align=128,
    )
    if len(kd.text) != P0B2_TOTAL_WORDS * 8:
        raise ProbeW4BError("kernel text length %d != %d"
                            % (len(kd.text), P0B2_TOTAL_WORDS * 8))
    if kd.text != b"".join(struct.pack("<Q", w) for w in words):
        raise ProbeW4BError("kernel text bytes differ from W4b words")
    mbuild = E.MidaElf(module_name=P0B2_MODULE)
    mbuild.syms = [
        E.Sym("", 0, 0, "undef", 0, 0),
        E.Sym(P0B2_MODULE, 4, 0, "abs", 0, 0),
        E.Sym(P0B2_KERNEL, 0x12, 0, "ktext:" + P0B2_KERNEL, 0,
              len(kd.text)),
        E.Sym("llvm.xmnpu.kernel.%s.dsmem" % P0B2_KERNEL, 0x01, 0,
              "bss", 0, AB2.AB2_DSMEM_BYTES),
    ]
    mbuild.kernels = [
        E.Kernel(name=kd.name, text=kd.text, abi=kd.abi, info=kd.info,
                 arg=kd.arg, dsmem=kd.dsmem)
    ]
    elfb = mbuild.build()
    m = E.MidaElf.parse(elfb)
    if len(m.kernels) != 1 or m.kernels[0].name != P0B2_KERNEL:
        raise ProbeW4BError("W4b ELF kernel name mismatch")
    pk = m.kernels[0]
    if (pk.arg != AB2.AB2_KERNEL_ARG or pk.abi != AB2.AB2_ABI
            or pk.info != AB2.AB2_KERNEL_INFO
            or pk.dsmem != AB2.AB2_DSMEM_BYTES):
        raise ProbeW4BError("W4b ELF metadata mismatch")
    if len(pk.text) != P0B2_TOTAL_WORDS * 8:
        raise ProbeW4BError("parsed kernel text length mismatch")
    return elfb, words


# ---------------------------------------------------------------------------
# Input / oracle / exact hypothesis predictions
# ---------------------------------------------------------------------------

def make_probe_p0b2_b_matrix() -> np.ndarray:
    b = np.zeros((P0B2_ROWS, P0B2_WIDTH), dtype=np.float32)
    for r in range(P0B2_ROWS):
        b[r, 0] = np.float32(P0B2_B_LANE0)
        b[r, 1] = np.float32(2.0 ** (r - 3))
        for j, mv in enumerate(P0B2_B_MASTER_LANES):
            val = mv[r] if r < 4 else \
                mv[r - 4] * (1.5 + 0.25 * (r - 4))
            b[r, 2 + j] = np.float32(val)
        b[r, 6] = np.float32(r + 2)
        b[r, 7] = np.float32(-(r + 2))
        for i in range(8, P0B2_WIDTH):
            b[r, i] = np.float32(((r * 131 + i * 17) % 509 + 1) / 37.0)
    return b


def make_probe_p0b2_input() -> bytes:
    """32768 B input: A(8x512 f32) || B(8x512 f32)."""
    a = np.zeros((P0B2_ROWS, P0B2_WIDTH), dtype=np.float32)
    for d in range(8):
        a[d, 0] = np.float32(P0B2_A0_D[d])
        a[d, 1] = np.float32(P0B2_A1_D[d])
    b = make_probe_p0b2_b_matrix()
    raw = (np.ascontiguousarray(a.astype("<f4")).tobytes()
           + np.ascontiguousarray(b.astype("<f4")).tobytes())
    if len(raw) != P0B2_INPUT_BYTES:
        raise ProbeW4BError("input bytes %d != %d"
                            % (len(raw), P0B2_INPUT_BYTES))
    return raw


def unpack_probe_p0b2(x) -> tuple[np.ndarray, np.ndarray]:
    if isinstance(x, np.ndarray):
        raw = x.tobytes()
    else:
        raw = bytes(x)
    if len(raw) != P0B2_INPUT_BYTES:
        raise ProbeW4BError("input length %d != %d"
                            % (len(raw), P0B2_INPUT_BYTES))
    a = np.frombuffer(raw, dtype="<f4", count=P0B2_ROWS * P0B2_WIDTH,
                      offset=0).reshape(P0B2_ROWS, P0B2_WIDTH)
    b = np.frombuffer(raw, dtype="<f4", count=P0B2_ROWS * P0B2_WIDTH,
                      offset=P0B2_A_BYTES).reshape(P0B2_ROWS, P0B2_WIDTH)
    return a.astype(np.float32, copy=True), b.astype(np.float32, copy=True)


def simulate_probe_p0b2(x) -> np.ndarray:
    """CPU H1 oracle for C rows 0,1 (2x512 f32 = 4096 B).

    H1 baseline: acc=1.0f; for k in (0,1): prod=rn_f32(A[d,k]*B[d+k,i]);
    acc=rn_f32(acc+prod) -- two separate f32 roundings (MUL then ADD, no
    FMA), nonzero init, order k=0 then k=1.
    """
    a, b = unpack_probe_p0b2(x)
    rows = []
    for d in P0B2_COMPARE_ROWS:
        acc = np.full(P0B2_WIDTH, np.float32(1.0), dtype=np.float32)
        for k in range(P0B2_K):
            prod = np.multiply(np.float32(a[d, k]), b[d + k],
                               dtype=np.float32)
            acc = np.add(acc, prod, dtype=np.float32)
        rows.append(acc)
    return np.stack(rows).astype(np.float32)


# --- exact f32 rounding on Fractions (hypothesis predictions) --------------

def _round_half_even(q: Fraction) -> int:
    n, d = q.numerator, q.denominator
    fl = n // d
    tw = 2 * (n - fl * d)
    return fl + 1 if (tw > d or (tw == d and fl % 2 == 1)) else fl


def _rn_f32_exact(q: Fraction) -> Fraction:
    if q == 0:
        return Fraction(0)
    sign = 1 if q > 0 else -1
    a = abs(q)
    e = a.numerator.bit_length() - a.denominator.bit_length()
    t = Fraction(2) ** e if e >= 0 else Fraction(1, 2 ** (-e))
    while not (t <= a < 2 * t):
        e += 1 if a >= 2 * t else -1
        t = Fraction(2) ** e if e >= 0 else Fraction(1, 2 ** (-e))
    if e < -126:
        m = _round_half_even(a * (2 ** 149))
        if m == 0:
            return Fraction(0)
        m = min(m, 1 << 23)
        return Fraction(sign * m, 2 ** 149)
    m = _round_half_even(a / (Fraction(2) ** (e - 23)))
    if m >= (1 << 24):
        m >>= 1
        e += 1
    if e > 127:
        raise ProbeW4BError("exact f32 overflow in hypothesis oracle")
    return Fraction(sign * m) * Fraction(2) ** (e - 23)


def _q(x) -> Fraction:
    return Fraction(float(x))


def _r(q: Fraction) -> Fraction:
    return _rn_f32_exact(q)


def _f32_bytes(q: Fraction) -> bytes:
    return struct.pack("<f", float(q))


def _op_two(init: Fraction, a0: Fraction, a1: Fraction, b0: Fraction,
            b1: Fraction) -> Fraction:
    acc = _r(init + _r(a0 * b0))
    return _r(acc + _r(a1 * b1))


def _op_fma1(init, a0, a1, b0, b1):
    acc = _r(init + _r(a0 * b0))
    return _r(acc + a1 * b1)


def _op_fma0(init, a0, a1, b0, b1):
    acc = _r(init + a0 * b0)
    return _r(acc + _r(a1 * b1))


def _op_fma01(init, a0, a1, b0, b1):
    acc = _r(init + a0 * b0)
    return _r(acc + a1 * b1)


def _op_single(init, a0, a1, b0, b1):
    return _r(init + a0 * b0 + a1 * b1)


def _op_zero(init, a0, a1, b0, b1):
    return _r(_r(a0 * b0) + _r(a1 * b1))


def _op_order(init, a0, a1, b0, b1):
    acc = _r(init + _r(a1 * b1))
    return _r(acc + _r(a0 * b0))


def _op_k0_only(init, a0, a1, b0, b1):
    return _r(init + _r(a0 * b0))


def _predict_row(name: str, d: int) -> tuple[bytes, float]:
    """Compute one 512-lane C row prediction for hypothesis ``name`` at row d."""
    A0 = [_q(v) for v in P0B2_A0_D]
    A1 = [_q(v) for v in P0B2_A1_D]
    Braw = make_probe_p0b2_b_matrix()
    B = [[_q(v) for v in row] for row in Braw]
    zero = _q(0.0)
    a0, a1 = A0[d], A1[d]
    b0row, b1row = B[d], B[d + 1]
    fn = _op_two
    init = _q(1.0)
    if name == "h1":
        pass
    elif name == "fma1":
        fn = _op_fma1
    elif name == "fma0":
        fn = _op_fma0
    elif name == "fma01":
        fn = _op_fma01
    elif name == "single":
        fn = _op_single
    elif name == "zero_init":
        fn = _op_zero
    elif name == "order_swapped":
        fn = _op_order
    elif name == "k_only_k0":
        fn = _op_k0_only
    elif name == "a_k1_reload":
        a1 = a0
    elif name == "a_k0_reload":
        a0 = a1
    elif name == "a_off0":
        if d == 1:
            a0, a1 = A0[0], A1[0]
    elif name == "a_off2":
        if d == 1:
            a0, a1 = A0[2], A1[2]
    elif name == "b_kstride0":
        b1row = B[d]
    elif name == "b_off2":
        if d == 1:
            b0row, b1row = B[2], B[3]
    elif name == "b_off0":
        if d == 1:
            b0row, b1row = B[0], B[1]
    elif name == "vmem_fixed_tma":
        if d == 1:
            b0row, b1row = B[1], [zero] * P0B2_WIDTH
    elif name == "dbl_tma_vmem":
        if d == 1:
            b0row, b1row = B[2], [zero] * P0B2_WIDTH
    elif name in ("c_off0", "c_off2"):
        raise ProbeW4BError("c_* hypotheses are observation-level")
    else:
        raise ProbeW4BError("unknown hypothesis %s" % name)
    payload = b"".join(
        _f32_bytes(fn(init, a0, a1, b0row[i], b1row[i]))
        for i in range(P0B2_WIDTH))
    first = struct.unpack("<f", payload[:4])[0]
    return payload, first


_PRED_CACHE: dict[str, tuple[bytes, bytes]] | None = None


def probe_p0b2_predictions() -> dict[str, tuple[bytes, bytes]]:
    """Return hypothesis name -> (row0 bytes, row1 bytes), cached."""
    global _PRED_CACHE
    if _PRED_CACHE is not None:
        return _PRED_CACHE
    preds: dict[str, tuple[bytes, bytes]] = {}
    for name in P0B2_PER_ROW_HYPOTHESES:
        r0, _ = _predict_row(name, 0)
        r1, _ = _predict_row(name, 1)
        preds[name] = (r0, r1)
    zero = b"\x00" * P0B2_ROW_BYTES
    # C offset observations (block1 also writes C row0 / C row2)
    preds["c_off0"] = (preds["h1"][1], zero)
    preds["c_off2"] = (preds["h1"][0], zero)
    _PRED_CACHE = preds
    return preds


def check_probe_p0b2_predictions() -> list[str]:
    issues: list[str] = []
    preds = probe_p0b2_predictions()
    if tuple(sorted(preds)) != tuple(sorted(P0B2_HYPOTHESES)):
        issues.append("prediction names differ from hypotheses")
        return issues
    h1 = preds["h1"]
    exp = h1[0] + h1[1]
    if len(exp) != P0B2_EXPECTED_BYTES:
        issues.append("H1 expected bytes != 4096")
    first0 = struct.unpack("<8f", h1[0][:32])
    first1 = struct.unpack("<8f", h1[1][:32])
    if first0 != P0B2_H1_ROW0_FIRST8:
        issues.append("H1 row0 lanes0..7 != pinned %r" % (first0,))
    if first1 != P0B2_H1_ROW1_FIRST8:
        issues.append("H1 row1 lanes0..7 != pinned %r" % (first1,))
    # pairwise distinct over both compared rows
    names = list(P0B2_HYPOTHESES)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            if preds[a] == preds[b]:
                issues.append("hypothesis collision %s == %s" % (a, b))
    # every non-H1 must differ from H1
    for n in names:
        if n != "h1" and preds[n] == h1:
            issues.append("hypothesis %s equals H1" % n)
    # semantic rounding variants must differ on BOTH rows
    for n in ("fma1", "fma0", "fma01", "single", "zero_init",
              "order_swapped", "k_only_k0"):
        for d in (0, 1):
            if preds[n][d] == h1[d]:
                issues.append("%s row %d does not differ from H1" % (n, d))
    # offset hypotheses that should differ only on row1
    for n in ("a_off0", "a_off2", "b_off0", "b_off2",
              "vmem_fixed_tma", "dbl_tma_vmem"):
        if preds[n][0] != h1[0]:
            issues.append("%s row0 should equal H1" % n)
        if preds[n][1] == h1[1]:
            issues.append("%s row1 does not differ from H1" % n)
    # A/B k-step hypotheses differ on both rows
    for n in ("a_k1_reload", "a_k0_reload", "b_kstride0"):
        for d in (0, 1):
            if preds[n][d] == h1[d]:
                issues.append("%s row %d does not differ from H1" % (n, d))
    # C offset observations have an all-zero row1
    zero = b"\x00" * P0B2_ROW_BYTES
    for n in ("c_off0", "c_off2"):
        if preds[n][1] != zero:
            issues.append("%s row1 must be all zero" % n)
        if preds[n] == h1:
            issues.append("%s equals H1" % n)
    return issues


# ---------------------------------------------------------------------------
# Plan
# ---------------------------------------------------------------------------

def gen_probe_p0b2_plan(elf_name: str) -> str:
    args = " ".join("arg=" + a for a in P0B2_PLAN_ARGS)
    return "\n".join([
        *P0B2_COMMENT_LINES,
        *P0B2_PLAN_BUFFER_LINES,
        "node n0 %s %s %s %s" % (elf_name, P0B2_KERNEL, args, P0B2_LAUNCH),
    ]) + "\n"


def check_probe_p0b2_plan(plan: str, elf_name: str | None = None) -> list[str]:
    issues: list[str] = []
    if elf_name is None:
        m = re.search(r"node n0 (\S+) %s " % re.escape(P0B2_KERNEL), plan)
        if not m:
            return ["plan has no node line for kernel %s" % P0B2_KERNEL]
        expected = gen_probe_p0b2_plan(m.group(1))
    else:
        expected = gen_probe_p0b2_plan(elf_name)
    if P0B2_MARKER not in plan:
        issues.append("plan missing W4b marker %s" % P0B2_MARKER)
    for bad_marker in ("P2-AB2b-W2", "P2-AB2b-W3", "P2-AB2b-B8",
                       "P2-AB2b-W4a", "P2-AB2b-M8N", "P2-TMA-Probe-A"):
        if bad_marker in plan:
            issues.append("plan must not contain foreign marker %s"
                          % bad_marker)
    if plan != expected:
        n = min(len(plan), len(expected))
        pos = next((i for i in range(n) if plan[i] != expected[i]), n)
        issues.append("plan text differs from exact recipe at byte %d: "
                      "%r != %r" % (pos, plan[max(0, pos - 16):pos + 16],
                                    expected[max(0, pos - 16):pos + 16]))
    return issues


# ---------------------------------------------------------------------------
# Metadata / contract
# ---------------------------------------------------------------------------

def _probe_p0b2_plan_fields() -> dict[str, Any]:
    return {
        "dispatch": P0B2_DISPATCH,
        "block": P0B2_BLOCK,
        "shared": "0x%x" % P0B2_SHARED,
        "traversal": P0B2_TRAVERSAL,
        "launch": P0B2_LAUNCH,
        "geometry": dict(P0B2_TMA_GEOMETRY),
        "box_rows": {"a": P0B2_A_BOX_ROWS, "b": P0B2_B_BOX_ROWS,
                     "c": P0B2_C_BOX_ROWS},
        "tensor_rows": {"a": P0B2_A_TENSOR_ROWS,
                        "b": P0B2_B_TENSOR_ROWS, "c": P0B2_C_TENSOR_ROWS},
        "K": P0B2_K,
        "args": list(P0B2_PLAN_ARGS),
        "buffer_lines": list(P0B2_PLAN_BUFFER_LINES),
    }


def _probe_p0b2_geometry_fields() -> dict[str, Any]:
    return {
        "A": {"box_bytes": P0B2_A_BOX_BYTES,
              "window_start": "0x%04x" % P0B2_A_WINDOW_START,
              "window_end": "0x%04x" % P0B2_A_WINDOW_END,
              "box_rows": P0B2_A_BOX_ROWS,
              "tensor_rows": P0B2_A_TENSOR_ROWS},
        "B": {"box_bytes": P0B2_B_BOX_BYTES,
              "window_start": "0x%04x" % P0B2_B_WINDOW_START,
              "window_end": "0x%04x" % P0B2_B_WINDOW_END,
              "tensor_end": "0x%04x" % P0B2_B_TENSOR_END,
              "box_rows": P0B2_B_BOX_ROWS,
              "tensor_rows": P0B2_B_TENSOR_ROWS,
              "subbuf_offset": "0x%04x" % P0B2_B_SUBBUF_OFFSET},
        "C": {"box_bytes": P0B2_C_BOX_BYTES,
              "window_start": "0x%04x" % P0B2_C_WINDOW_START,
              "window_end": "0x%04x" % P0B2_C_WINDOW_END,
              "box_rows": P0B2_C_BOX_ROWS,
              "tensor_rows": P0B2_C_TENSOR_ROWS},
        "shared": "0x%x" % P0B2_SHARED,
        "dispatch": P0B2_DISPATCH,
        "K": P0B2_K,
        "max_consumed_B_tensor_row_under_H1": (P0B2_DISPATCH - 1) + (P0B2_K - 1),
        "assertions": {
            "A_C_windows_unchanged": (
                P0B2_A_WINDOW_START == 0x0000
                and P0B2_A_WINDOW_END == 0x0800
                and P0B2_C_WINDOW_START == 0x4000
                and P0B2_C_WINDOW_END == 0x4800),
            "B_box_0x4000": P0B2_B_BOX_BYTES == 0x4000,
            "B_window_0x8000_0xc000": (
                P0B2_B_WINDOW_START == 0x8000
                and P0B2_B_WINDOW_END == 0xC000),
            "B_tensor_0x8000_0xc000": P0B2_B_TENSOR_END == 0xC000,
            "B_end_below_shared": P0B2_B_TENSOR_END < P0B2_SHARED,
            "A_below_C_below_B": (
                P0B2_A_WINDOW_END <= P0B2_C_WINDOW_START
                and P0B2_C_WINDOW_END <= P0B2_B_WINDOW_START),
            "windows_pairwise_disjoint": not check_probe_p0b2_geometry(),
            "dispatch_2": P0B2_DISPATCH == 2,
            "K_2_two_rounds": P0B2_K == 2,
            "B_rows_in_bounds": (
                (P0B2_DISPATCH - 1) + (P0B2_K - 1) < P0B2_B_TENSOR_ROWS),
        },
    }


def _probe_p0b2_word_binding(words: list[int]) -> dict[str, Any]:
    return {
        "word_count": len(words),
        "word_bytes": len(words) * 8,
        "prefix_words": P0B2_PREFIX_WORDS_COUNT,
        "body_words": P0B2_BODY_WORDS_COUNT,
        "suffix_words": P0B2_SUFFIX_WORDS_COUNT,
        "pad_words": P0B2_PAD_WORDS_COUNT,
        "key_words": {
            k: {"idx": i, "value": "0x%016x" % w,
                "matches": bool(i < len(words) and words[i] == w)}
            for k, (i, w) in P0B2_KEY_WORDS.items()
        },
        "B_window_moved_in_kernel": bool(words[48] == P0B2_W_B_WINDOW),
        "C_window_unchanged_in_kernel": bool(words[105] == P0B2_W_C_WINDOW),
        "C_f10_unchanged_in_kernel": bool(words[106] == P0B2_W_C_F10),
        "acc_init_word": "0x%016x" % P0B2_W_ACC_INIT,
        "round_body": {
            "k0": [hex(w) for w in P0B2_BODY_WORDS[3:11]],
            "k1": [hex(w) for w in P0B2_BODY_WORDS[11:19]],
        },
        "check_probe_p0b2_words_clean": not check_probe_p0b2_words(words),
    }


def _probe_p0b2_meta(elfb: bytes, xb: bytes, yb: bytes, plan: str,
                    words: list[int]) -> dict[str, Any]:
    elf_sha = _sha(elfb)
    plan_sha = _sha(plan.encode())
    preds = probe_p0b2_predictions()
    return {
        "probe": P0B2_PROBE,
        "stage": P0B2_STAGE,
        "template": P0B2_TEMPLATE,
        "contract_name": P0B2_CONTRACT_NAME,
        "device_verified": False,
        "elf_name": elf_name_for_sha(elf_sha),
        "kernel": P0B2_KERNEL,
        "module": P0B2_MODULE,
        "sha256": elf_sha,
        "plan_name": P0B2_STEM + ".xkg",
        "plan_sha256": plan_sha,
        "input_name": P0B2_STEM + ".input.bin",
        "input_sha256": _sha(xb),
        "input_bytes": len(xb),
        "expected_name": P0B2_STEM + ".expected.bin",
        "expected_sha256": _sha(yb),
        "expected_bytes": len(yb),
        "compare_bytes": P0B2_COMPARE_BYTES,
        "compare_range": P0B2_COMPARE_RANGE,
        "valid_output_bytes": P0B2_VALID_OUTPUT_BYTES,
        "output_bytes": P0B2_OUTPUT_BYTES,
        "C_worst_write_end": "0x%04x" % P0B2_C_WORST_WRITE_END,
        "C_alloc_end": "0x%04x" % P0B2_C_ALLOC_END,
        "declared_window_overrun_bytes": P0B2_DECLARED_WINDOW_OVERRUN_BYTES,
        "undefined_rows": list(P0B2_UNDEFINED_ROWS),
        "words": len(words),
        "word_bytes": len(words) * 8,
        "new_elf": {
            "independent_contract": True,
            "reuses_frozen_elf": False,
            "elf_bytes": len(elfb),
            "kernel": P0B2_KERNEL,
            "module": P0B2_MODULE,
            "body_words": P0B2_BODY_WORDS_COUNT,
            "changes_vs_w2": [
                "body 16 -> 24 words: second 8-word round (k=1) added",
                "acc init movi_v(v1, +0.0f) -> movi_v(v1, 1.0f)",
                "word positions after body shift +8 (d44_suffix 75->83, "
                "d4c_suffix 71->79, d60 69/70/82 -> 77/78/90, exit 100->108, "
                "C window/f10 97/98 -> 105/106)",
                "B TMA P3 box rows 8 -> 2 only (P1 tensor rows stays 8)",
            ],
        },
        "geometry": _probe_p0b2_geometry_fields(),
        "plan": _probe_p0b2_plan_fields(),
        "word_binding": _probe_p0b2_word_binding(words),
        "abi": {
            "abi_hex": AB2.AB2_ABI.hex(),
            "info_hex": AB2.AB2_KERNEL_INFO.hex(),
            "arg_hex": AB2.AB2_KERNEL_ARG.hex(),
            "arg_halfwords": [int(x) for x in struct.unpack(
                "<6H", AB2.AB2_KERNEL_ARG)],
            "desc_slots": list(AB2.AB2_DESC_SLOTS),
            "u32_slots": list(AB2.AB2_U32_SLOTS),
            "sreg": AB2.AB2_SREG,
            "vreg": AB2.AB2_VREG,
            "dsmem_bytes": AB2.AB2_DSMEM_BYTES,
        },
        "semantics": (
            "H1 baseline: for d in {0,1}: acc=1.0f; for k in {0,1}: "
            "acc=rn_f32(acc + rn_f32(A[d,k]*B[d+k,i])); C[d,i]=acc. "
            "Block d consumes A row d, B source rows d..d+1 (TMA start row "
            "d, box rows 2, k stride 1) and writes C row d; MUL then ADD "
            "(two roundings, no FMA), nonzero init 1.0f, order k0 then k1; "
            "only out[0:4096] (rows 0,1) compared; rows 2..7 undefined; "
            "classification=%s" % ", ".join(P0B2_CLASSIFICATIONS)),
        "oracle": (
            "H1 two-step f32 (no FMA): expected = concat(C row0, C row1) "
            "1024 f32 little-endian (4096 B); exact-Fraction predictions "
            "for all 19 hypotheses are pairwise distinct over these 4096 B"),
        "input_seed": P0B2_INPUT_SEED,
        "input_layout": {
            "A": "bytes [0,16384) = 8x512 f32; A[d,0]=f32(1+(d+1)*0.1234567), "
                 "A[d,1]=f32(1+(d+1)*0.2345678+2^-21) for d=0..7; all other "
                 "A entries +0.0f",
            "B": "bytes [16384,32768) = 8x512 f32; lane0=1.0; lane1=2^(r-3); "
                 "lanes2..5=masters %r (r>=4: mv[r-4]*(1.5+0.25*(r-4))); "
                 "lane6=r+2; lane7=-(r+2); lanes i>=8 = "
                 "f32(((r*131+i*17)%%509+1)/37.0)" % (P0B2_B_MASTER_LANES,),
        },
        "sentinel": {
            "A0_d": list(P0B2_A0_D),
            "A1_d": list(P0B2_A1_D),
            "init": 1.0,
            "B_lane0": P0B2_B_LANE0,
            "B_lane1_d": list(P0B2_B_LANE1_D),
            "B_master_lanes": [list(m) for m in P0B2_B_MASTER_LANES],
            "B_lane6_d": list(P0B2_B_LANE6_D),
            "B_lane7_d": list(P0B2_B_LANE7_D),
            "nonlinear": True,
            "collision_free": True,
            "fma_sensitive": True,
            "nonzero_init": True,
        },
        "hypotheses": list(P0B2_HYPOTHESES),
        "classification": list(P0B2_CLASSIFICATIONS),
        "expected_rows": [
            {"row": d,
             "lane0": struct.unpack("<f", yb[d * P0B2_ROW_BYTES:
                                            d * P0B2_ROW_BYTES + 4])[0],
             "first8": list(struct.unpack(
                 "<8f", yb[d * P0B2_ROW_BYTES:
                            d * P0B2_ROW_BYTES + 32])),
             "h1_sha256": _sha(yb[d * P0B2_ROW_BYTES:
                                  (d + 1) * P0B2_ROW_BYTES])}
            for d in P0B2_COMPARE_ROWS
        ],
        "hypothesis_row_sha256": {
            n: [_sha(preds[n][0]), _sha(preds[n][1])]
            for n in P0B2_HYPOTHESES
        },
        "result_matrix": [dict(m) for m in P0B2_RESULT_MATRIX],
        "guard": {
            "status": "registered_exact_plan",
            "contract": P0B2_CONTRACT_NAME,
            "template": P0B2_TEMPLATE,
            "marker": P0B2_MARKER,
            "plan_sha256": plan_sha,
            "elf_sha256": elf_sha,
            "waived_count": P0B2_WAIVED_COUNT,
        },
        "contract_uniqueness": {
            "elf_sha_to_template_contract": {elf_sha: P0B2_TEMPLATE},
            "plan_sha_to_plan_contract": {plan_sha: P0B2_CONTRACT_NAME},
            "p0b2_template_contract": P0B2_TEMPLATE,
            "p0b2_marker": P0B2_MARKER,
            "note": "new ELF SHA maps uniquely to the W4b template contract; "
                    "W4b-lite is selected by its own ELF SHA, exact plan SHA "
                    "and marker, with its own non-waivable PLAN_AB2B_P0B2_* "
                    "checks and a separate 12-finding exact-SHA waiver",
        },
        "deviations_from_design": [
            "design prose emitted 'movi_v(2,2)' for the ramp word; the "
            "implemented words 55/56 are the pinned stock DemoAdd words "
            "0x70201F0200000002/0x60200F3300001100 and the accumulator init "
            "is word 57 movi_v(v1,1.0f); no new encoding",
            "the plan keeps the canonical AB2a/W2 order "
            "'block=512 dispatch=2 traversal=0 shared=0x20000'",
            "wall-related plan comments and marker P2-AB2b-W4bLite are "
            "newly authored; the 5 semantic lines are the reviewed recipe",
        ],
        "risks": [
            "dispatch x B box-row semantics is hardware-unverified at K=2: "
            "under H1 block d consumes B rows d..d+1 (max row 2 < 8, "
            "in-bounds); any other offset hypothesis is still in-bounds or "
            "reads at most B[3] (b_off2 diagnostic)",
            "the B window 0x8000 and B box P3=2 are applied to the pinned "
            "d2000f01/f00 descriptor words; the box-row field semantics is "
            "inferred, not field-decoded",
            "rows 2..7 of C are undefined (only out[0:4096] compared)",
            "if hardware silently fuses MUL+ADD into one rounding or "
            "reorders the two rounds, out will match a hyp_* row pair and "
            "be classified fail-stop, not PASS",
            "no device execution in this offline phase; a single window "
            "requires separate lead approval and the locked runner SHA gate",
        ],
    }


def probe_p0b2_check_contract_meta(meta: dict) -> list[str]:
    issues: list[str] = []

    def need(cond: bool, msg: str) -> None:
        if not cond:
            issues.append(msg)

    need(meta.get("probe") == P0B2_PROBE, "probe field")
    need(meta.get("stage") == P0B2_STAGE, "stage field")
    need(meta.get("template") == P0B2_TEMPLATE, "template field")
    need(meta.get("contract_name") == P0B2_CONTRACT_NAME, "contract_name")
    need(meta.get("device_verified") is False, "device_verified must be false")
    need(meta.get("kernel") == P0B2_KERNEL, "kernel name")
    need(meta.get("words") == P0B2_TOTAL_WORDS, "word count != 128")
    need(meta.get("word_bytes") == P0B2_TOTAL_WORDS * 8, "word bytes")
    need(meta.get("sha256") == P0B2_ELF_SHA256, "ELF sha mismatch")
    need(meta.get("plan_sha256") == P0B2_PLAN_SHA256, "plan sha mismatch")
    need(meta.get("input_sha256") == P0B2_INPUT_SHA256,
         "input sha mismatch")
    need(meta.get("expected_sha256") == P0B2_EXPECTED_SHA256,
         "expected sha mismatch")
    need(meta.get("input_bytes") == P0B2_INPUT_BYTES, "input bytes")
    need(meta.get("expected_bytes") == P0B2_EXPECTED_BYTES, "expected bytes")
    need(meta.get("compare_bytes") == P0B2_COMPARE_BYTES, "compare bytes")
    need(meta.get("compare_range") == P0B2_COMPARE_RANGE, "compare range")
    need(meta.get("valid_output_bytes") == P0B2_VALID_OUTPUT_BYTES,
         "valid output bytes")
    need(meta.get("output_bytes") == P0B2_OUTPUT_BYTES, "output bytes")
    need(meta.get("C_worst_write_end") == "0x%04x" % P0B2_C_WORST_WRITE_END,
         "C worst write end")
    need(meta.get("C_alloc_end") == "0x%04x" % P0B2_C_ALLOC_END,
         "C alloc end")
    need(P0B2_C_WORST_WRITE_END <= P0B2_C_ALLOC_END,
         "C worst write exceeds alloc")
    need(P0B2_C_WORST_WRITE_END <= P0B2_B_WINDOW_START,
         "C worst write reaches B")
    need(meta.get("input_seed") is None, "input seed must be null (no RNG)")
    need(meta.get("undefined_rows") == list(P0B2_UNDEFINED_ROWS),
         "undefined rows list")
    need(meta.get("new_elf", {}).get("reuses_frozen_elf") is False,
         "new ELF must not reuse frozen ELF")
    need(meta.get("new_elf", {}).get("independent_contract") is True,
         "new ELF independent contract flag")
    _w2 = _import_w2()
    need(P0B2_ELF_SHA256 != _w2.W2_ELF_SHA256, "W4b ELF SHA != W2")
    need(P0B2_PLAN_SHA256 != _w2.W2_PLAN_SHA256, "W4b plan SHA != W2")
    geo = meta.get("geometry", {})
    need(geo.get("B", {}).get("box_bytes") == 0x4000, "B box bytes")
    need(geo.get("B", {}).get("box_rows") == 8, "B box rows")
    need(geo.get("B", {}).get("tensor_rows") == 8, "B tensor rows")
    need(geo.get("B", {}).get("window_start") == "0x8000", "B window start")
    need(geo.get("B", {}).get("window_end") == "0xc000", "B window end")
    need(geo.get("B", {}).get("tensor_end") == "0xc000", "B tensor end")
    need(geo.get("B", {}).get("subbuf_offset") == "0x4000", "B subbuf offset")
    need(geo.get("C", {}).get("window_start") == "0x4000",
         "C window start unchanged")
    need(geo.get("C", {}).get("window_end") == "0x4800",
         "C window end unchanged")
    need(geo.get("A", {}).get("window_start") == "0x0000",
         "A window start unchanged")
    need(geo.get("A", {}).get("window_end") == "0x0800",
         "A window end unchanged")
    need(geo.get("dispatch") == 2, "geometry dispatch")
    need(geo.get("K") == 2, "geometry K")
    need(geo.get("max_consumed_B_tensor_row_under_H1") == 2,
         "max consumed B tensor row")
    for key in ("B_end_below_shared", "windows_pairwise_disjoint",
                "A_below_C_below_B", "A_C_windows_unchanged",
                "B_box_0x4000", "B_window_0x8000_0xc000",
                "B_tensor_0x8000_0xc000", "dispatch_2", "K_2_two_rounds",
                "B_rows_in_bounds"):
        need(geo.get("assertions", {}).get(key) is True,
             "geometry assertion %s" % key)
    pw = meta.get("plan", {})
    need(pw.get("dispatch") == 2, "parse dispatch")
    need(pw.get("block") == 512, "parse block")
    need(pw.get("shared") == "0x20000", "parse shared")
    need(pw.get("traversal") == 0, "parse traversal")
    need(pw.get("launch") == P0B2_LAUNCH, "parse launch")
    need(pw.get("box_rows") == {"a": 1, "b": 8, "c": 2}, "plan box rows")
    for key in ("a", "b", "c"):
        need(pw.get("geometry", {}).get(key) == P0B2_TMA_GEOMETRY[key],
             "plan geometry %s" % key)
    wb = meta.get("word_binding", {})
    need(wb.get("word_count") == P0B2_TOTAL_WORDS, "word_binding count")
    need(wb.get("prefix_words") == 55, "prefix words")
    need(wb.get("body_words") == 24, "body words")
    need(wb.get("suffix_words") == 44, "suffix words")
    need(wb.get("pad_words") == 5, "pad words")
    need(all(k["matches"] for k in wb.get("key_words", {}).values()),
         "key words binding")
    need(wb.get("B_window_moved_in_kernel") is True, "B window kernel")
    need(wb.get("C_window_unchanged_in_kernel") is True, "C window kernel")
    need(wb.get("C_f10_unchanged_in_kernel") is True, "C f10 kernel")
    need(wb.get("check_probe_p0b2_words_clean") is True, "words clean")
    need(meta.get("hypotheses") == list(P0B2_HYPOTHESES),
         "hypotheses list")
    need(meta.get("classification") == list(P0B2_CLASSIFICATIONS),
         "classification set")
    uniq = meta.get("contract_uniqueness", {})
    need(uniq.get("p0b2_template_contract") == P0B2_TEMPLATE,
         "contract uniqueness template")
    need(uniq.get("p0b2_marker") == P0B2_MARKER, "contract uniqueness marker")
    need((uniq.get("elf_sha_to_template_contract") or {}).get(
        meta.get("sha256")) == P0B2_TEMPLATE,
        "ELF SHA must map uniquely to the W4b template contract")
    need((uniq.get("plan_sha_to_plan_contract") or {}).get(
        meta.get("plan_sha256")) == P0B2_CONTRACT_NAME,
        "W4b plan SHA must map uniquely to W4b plan")
    exp = meta.get("expected_rows", [])
    need(len(exp) == 2, "expected rows count")
    for d, row in enumerate(exp):
        need(row.get("row") == d, "expected row index %d" % d)
        need(tuple(row.get("first8", [])) ==
             (P0B2_H1_ROW0_FIRST8 if d == 0 else P0B2_H1_ROW1_FIRST8),
             "expected row %d first8" % d)
    pred_sha = meta.get("hypothesis_row_sha256", {})
    need(set(pred_sha) == set(P0B2_HYPOTHESES),
         "hypothesis row sha map keys")
    return issues


def probe_p0b2_contract(meta: dict) -> dict[str, Any]:
    return {
        "name": P0B2_CONTRACT_NAME,
        "template": P0B2_TEMPLATE,
        "probe": P0B2_PROBE,
        "device_verified": False,
        "validator": "tools/xmnpu_guard.py plan --summary --elf-root",
        "elf_sha256": P0B2_ELF_SHA256,
        "plan_sha256": P0B2_PLAN_SHA256,
        "marker": P0B2_MARKER,
        "input_seed": P0B2_INPUT_SEED,
        "input_bytes": P0B2_INPUT_BYTES,
        "expected_bytes": P0B2_EXPECTED_BYTES,
        "compare_bytes": P0B2_COMPARE_BYTES,
        "compare_range": P0B2_COMPARE_RANGE,
        "valid_output_bytes": P0B2_VALID_OUTPUT_BYTES,
        "output_bytes": P0B2_OUTPUT_BYTES,
        "undefined_rows": list(P0B2_UNDEFINED_ROWS),
        "word_count": P0B2_TOTAL_WORDS,
        "word_bytes": P0B2_TOTAL_WORDS * 8,
        "semantics": meta.get("semantics"),
        "oracle": meta.get("oracle"),
        "geometry": meta.get("geometry"),
        "risks": meta.get("risks"),
        "result_matrix": meta.get("result_matrix"),
        "classification": meta.get("classification"),
        "sentinel": meta.get("sentinel"),
        "hypotheses": meta.get("hypotheses"),
        "contract_uniqueness": meta.get("contract_uniqueness"),
        "sha256": {
            "elf": meta.get("sha256"),
            "plan": meta.get("plan_sha256"),
            "input": meta.get("input_sha256"),
            "expected": meta.get("expected_sha256"),
            "meta": _sha(json.dumps(meta, indent=2, sort_keys=True).encode()),
        },
    }


def build_probe_p0b2_variant() -> tuple[bytes, bytes, bytes, str, dict]:
    elfb, words = build_probe_p0b2_elf()
    elf_sha = _sha(elfb)
    if P0B2_ELF_SHA256.startswith("PLACEHOLDER"):
        raise ProbeW4BError("P0B2_ELF_SHA256 is not pinned yet")
    if elf_sha != P0B2_ELF_SHA256:
        raise ProbeW4BError("W4b ELF sha256 %s != pinned %s"
                            % (elf_sha, P0B2_ELF_SHA256))
    if len(words) != P0B2_TOTAL_WORDS:
        raise ProbeW4BError("W4b word count %d != %d"
                            % (len(words), P0B2_TOTAL_WORDS))
    word_issues = check_probe_p0b2_words(words)
    if word_issues:
        raise ProbeW4BError("W4b word check failed: "
                            + "; ".join(word_issues))
    geo_issues = check_probe_p0b2_geometry()
    if geo_issues:
        raise ProbeW4BError("W4b geometry check failed: "
                            + "; ".join(geo_issues))
    pred_issues = check_probe_p0b2_predictions()
    if pred_issues:
        raise ProbeW4BError("W4b prediction check failed: "
                            + "; ".join(pred_issues))
    xb = make_probe_p0b2_input()
    if _sha(xb) != P0B2_INPUT_SHA256:
        raise ProbeW4BError("W4b input sha256 %s != pinned %s"
                            % (_sha(xb), P0B2_INPUT_SHA256))
    y = simulate_probe_p0b2(xb)
    yb = y.astype("<f4").tobytes()
    if len(yb) != P0B2_EXPECTED_BYTES:
        raise ProbeW4BError("expected bytes %d != %d"
                            % (len(yb), P0B2_EXPECTED_BYTES))
    if _sha(yb) != P0B2_EXPECTED_SHA256:
        raise ProbeW4BError("W4b expected sha256 %s != pinned %s"
                            % (_sha(yb), P0B2_EXPECTED_SHA256))
    preds = probe_p0b2_predictions()
    if yb != preds["h1"][0] + preds["h1"][1]:
        raise ProbeW4BError("numpy two-step oracle differs from exact-Fraction "
                            "H1 prediction")
    elf_name = elf_name_for_sha(elf_sha)
    plan = gen_probe_p0b2_plan(elf_name)
    plan_issues = check_probe_p0b2_plan(plan, elf_name)
    if plan_issues:
        raise ProbeW4BError("W4b plan check failed: "
                            + "; ".join(plan_issues))
    plan_sha = _sha(plan.encode())
    if P0B2_PLAN_SHA256.startswith("PLACEHOLDER"):
        raise ProbeW4BError("P0B2_PLAN_SHA256 is not pinned yet")
    if plan_sha != P0B2_PLAN_SHA256:
        raise ProbeW4BError("W4b plan sha256 %s != pinned reviewed %s"
                            % (plan_sha, P0B2_PLAN_SHA256))
    meta = _probe_p0b2_meta(elfb, xb, yb, plan, words)
    meta_issues = probe_p0b2_check_contract_meta(meta)
    if meta_issues:
        raise ProbeW4BError("W4b meta check failed: "
                            + "; ".join(meta_issues))
    before = json.loads(json.dumps(meta))
    meta["contract"] = probe_p0b2_contract(meta)
    after = json.loads(json.dumps(meta))
    if before["sha256"] != after["sha256"] or \
            before["plan_sha256"] != after["plan_sha256"]:
        raise ProbeW4BError("contract digest changed on round trip")
    return elfb, xb, yb, plan, meta


# ---------------------------------------------------------------------------
# Artifacts and CLI
# ---------------------------------------------------------------------------

def _artifact_payloads(meta: dict, elfb: bytes, xb: bytes, yb: bytes,
                       plan: str) -> dict[str, bytes]:
    return {
        meta["elf_name"]: elfb,
        meta["plan_name"]: plan.encode(),
        meta["input_name"]: xb,
        meta["expected_name"]: yb,
        "meta.json": json.dumps(meta, indent=2, sort_keys=True).encode(),
    }


def _artifact_names(meta: dict) -> list[str]:
    return sorted([
        meta["elf_name"], meta["plan_name"], meta["input_name"],
        meta["expected_name"], "meta.json", "SHA256SUMS",
    ])


def _write_probe_p0b2_files(out_dir: str, meta: dict, elfb: bytes,
                           xb: bytes, yb: bytes, plan: str) -> None:
    payloads = _artifact_payloads(meta, elfb, xb, yb, plan)
    for name, data in payloads.items():
        with open(os.path.join(out_dir, name), "wb") as fh:
            fh.write(data)


def check_probe_p0b2_artifacts(out_dir: str | None = None) -> list[str]:
    out_dir = out_dir or P0B2_DIR_DEFAULT
    issues: list[str] = []
    if not os.path.isdir(out_dir):
        return ["artifact directory missing: %s" % out_dir]
    try:
        elfb, xb, yb, plan, meta = build_probe_p0b2_variant()
    except ProbeW4BError as e:
        return ["W4b build failed: %s" % e]
    names = _artifact_names(meta)
    actual = sorted(os.listdir(out_dir))
    if actual != names:
        issues.append("artifact file set %r != %r" % (actual, names))
    payloads = _artifact_payloads(meta, elfb, xb, yb, plan)
    for name, data in payloads.items():
        path = os.path.join(out_dir, name)
        if not os.path.isfile(path):
            issues.append("missing artifact %s" % name)
            continue
        with open(path, "rb") as fh:
            got = fh.read()
        if got != data:
            issues.append("artifact %s differs from fresh build" % name)
        if _sha(got) != _sha(data):
            issues.append("artifact %s SHA-256 differs from fresh build"
                          % name)
    meta_path = os.path.join(out_dir, "meta.json")
    if os.path.isfile(meta_path):
        with open(meta_path, "rb") as fh:
            got = fh.read()
        if _sha(got) != P0B2_META_SHA256:
            issues.append("meta.json SHA-256 != pinned meta sha")
    sums_path = os.path.join(out_dir, "SHA256SUMS")
    if not os.path.isfile(sums_path):
        issues.append("missing artifact SHA256SUMS")
    else:
        listed_names = sorted(payloads)
        sums_expected = "".join(
            "%s  %s\n" % (_sha(payloads[n]), n) for n in listed_names
        ).encode()
        with open(sums_path, "rb") as fh:
            sums_got = fh.read()
        if sums_got != sums_expected:
            issues.append("SHA256SUMS differs from fresh build")
        listed: dict[str, str] = {}
        for line in sums_got.decode(errors="replace").splitlines():
            if not line.strip():
                continue
            if "  " not in line:
                issues.append("malformed SHA256SUMS line %r" % line)
                continue
            digest, name = line.split("  ", 1)
            listed[name] = digest
        if sorted(listed) != listed_names:
            issues.append("SHA256SUMS lists %r != %r"
                          % (sorted(listed), listed_names))
        for name, digest in sorted(listed.items()):
            path = os.path.join(out_dir, name)
            if not os.path.isfile(path):
                issues.append("SHA256SUMS lists missing file %s" % name)
                continue
            with open(path, "rb") as fh:
                got = fh.read()
            if _sha(got) != digest:
                issues.append("SHA256SUMS digest mismatch for %s" % name)
    return issues


def emit_probe_p0b2(out_dir: str | None = None) -> dict:
    out_dir = out_dir or P0B2_DIR_DEFAULT
    os.makedirs(out_dir, exist_ok=True)
    elfb, xb, yb, plan, meta = build_probe_p0b2_variant()
    _write_probe_p0b2_files(out_dir, meta, elfb, xb, yb, plan)
    payloads = _artifact_payloads(meta, elfb, xb, yb, plan)
    names = sorted(payloads)
    lines = ["%s  %s" % (_sha(payloads[n]), n) for n in names]
    with open(os.path.join(out_dir, "SHA256SUMS"), "w") as fh:
        fh.write("\n".join(lines) + "\n")
    return meta


def load_probe_p0b2_meta(out_dir: str | None = None) -> dict:
    path = os.path.join(out_dir or P0B2_DIR_DEFAULT, "meta.json")
    with open(path) as fh:
        return json.load(fh)


def _summary(meta: dict) -> str:
    return (
        "AB2bW4bLite words=%d word_bytes=%d kernel=%s elf=%s sha256=%s "
        "plan=%s plan_sha256=%s input_sha256=%s expected_sha256=%s "
        "input_bytes=%d expected_bytes=%d compare_bytes=%d output_bytes=%d "
        "dispatch=%d K=%d B_window=[%s,%s) B_box=0x%x rows=2 compare=%s"
        % (meta["words"], meta["word_bytes"], meta["kernel"],
           meta["elf_name"], meta["sha256"], meta["plan_name"],
           meta["plan_sha256"], meta["input_sha256"],
           meta["expected_sha256"], meta["input_bytes"],
           meta["expected_bytes"], meta["compare_bytes"],
           meta["output_bytes"], meta["plan"]["dispatch"],
           meta["plan"]["K"], meta["geometry"]["B"]["window_start"],
           meta["geometry"]["B"]["window_end"],
           meta["geometry"]["B"]["box_bytes"], meta["compare_range"]))


def _run_guard(out_dir: str, meta: dict,
               no_waiver: bool = False) -> tuple[int, str]:
    """Run guard's plan summary check strictly; read-only, never registers."""
    guard = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                         "xmnpu_guard.py")
    plan_path = os.path.join(out_dir, meta["plan_name"])
    cmd = [sys.executable, guard, "plan", "--summary"]
    if no_waiver:
        cmd.append("--no-waiver")
    cmd += ["--elf-root", out_dir, plan_path]
    cp = subprocess.run(cmd, capture_output=True, text=True)
    out = cp.stdout
    if cp.stderr:
        out += cp.stderr
    return cp.returncode, out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description="P2-AB2b-W4bLite: dispatch=2 K=2 B box2 8-row offset/"
                    "FMA probe with a new independent K=2 ELF (offline, "
                    "device NOT RUN)")
    ap.add_argument("--emit", action="store_true",
                    help="write ELF/plan/input/expected/meta/SHA256SUMS "
                         "(artifacts dir is gitignored)")
    ap.add_argument("--build", action="store_true", help="alias of --emit")
    ap.add_argument("--check", action="store_true",
                    help="verify existing artifacts against a fresh build "
                         "and run the strict guard precheck (writes nothing)")
    ap.add_argument("--dry-run", action="store_true",
                    help="build in memory and print the contract without "
                         "writing any file or invoking adb")
    ap.add_argument("--out-dir", default=None,
                    help="output directory (default: %s)" % P0B2_DIR_DEFAULT)
    ap.add_argument("--list", action="store_true",
                    help="print metadata/sha of the current output directory")
    args = ap.parse_args(argv)
    modes = sum(1 for x in (args.emit or args.build, args.check,
                            args.dry_run, args.list) if x)
    if modes > 1:
        print("REFUSED: choose one of --emit/--check/--dry-run/--list",
              file=sys.stderr)
        return 2
    try:
        if args.emit or args.build:
            meta = emit_probe_p0b2(args.out_dir)
        elif args.check:
            out_dir = args.out_dir or P0B2_DIR_DEFAULT
            issues = check_probe_p0b2_artifacts(out_dir)
            if issues:
                print("AB2bW4bLite CHECK: FAIL (%d issues)" % len(issues))
                for issue in issues:
                    print("  - " + issue)
                return 1
            meta = load_probe_p0b2_meta(out_dir)
            print("AB2bW4bLite CHECK: OK (artifacts/recipe)")
            rc, guard_out = _run_guard(out_dir, meta)
            if guard_out:
                print(guard_out, end="" if guard_out.endswith("\n") else "\n")
            ok = (rc == 0
                  and re.search(r"PASS \(strict=True errors=0\b",
                                guard_out) is not None)
            if not ok:
                print("AB2bW4bLite GUARD: FAIL (strict precheck)")
                return 1
            rc_neg, neg_out = _run_guard(out_dir, meta, no_waiver=True)
            neg_ok = (rc_neg != 0
                      and re.search(r"FAIL \(strict=True errors=%d\b"
                                    % P0B2_WAIVED_COUNT,
                                    neg_out) is not None)
            if neg_out:
                print(neg_out, end="" if neg_out.endswith("\n") else "\n")
            if not neg_ok:
                print("AB2bW4bLite GUARD: FAIL (--no-waiver negative != %d)"
                      % P0B2_WAIVED_COUNT)
                return 1
            print("AB2bW4bLite GUARD: PASS (strict precheck; --no-waiver "
                  "negative=%d FAIL; contract=%s)"
                  % (P0B2_WAIVED_COUNT, P0B2_CONTRACT_NAME))
        elif args.dry_run:
            _, _, _, _, meta = build_probe_p0b2_variant()
            print("AB2bW4bLite DRY-RUN: OK (built in memory; no files "
                  "written, no adb)")
        elif args.list:
            meta = load_probe_p0b2_meta(args.out_dir)
        else:
            _, _, _, _, meta = build_probe_p0b2_variant()
    except (ProbeW4BError, OSError, ValueError) as e:
        print("AB2bW4bLite ERROR: %s" % e, file=sys.stderr)
        return 1
    print(_summary(meta))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
