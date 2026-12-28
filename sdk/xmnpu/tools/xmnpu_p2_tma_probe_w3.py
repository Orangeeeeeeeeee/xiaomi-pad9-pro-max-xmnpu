#!/usr/bin/env python3
"""P2-AB2b-W3: nonlinear sentinel probe on the reused W2 ELF (offline only).

W3 reuses the exact P2-AB2b-W2 128-word ELF byte-for-byte (same geometry,
same windows, same f00/f10, same 5 semantic plan lines, dispatch=2, K=1);
only the input sentinel / oracle and the plan header/marker change.  The W3
plan is the distinct, exact-SHA contract ``tma_probe_ab2b_w3_f32_plan``
(template contract ``tma_probe_ab2b_w3_f32``); because the ELF SHA is shared
with W2, the ELF-SHA -> template-contract mapping stays W2 and the plan SHA +
marker select W3 (one SHA -> one contract, no ambiguity).

Device NOT RUN.  ``--emit`` writes the gitignored artifacts deterministically;
``--check`` validates a fresh build and runs xmnpu_guard.py strictly.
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
from typing import Any

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import xmnpu_p2_gemm_ab2 as AB2  # noqa: E402
import xmnpu_p2_tma_probe_w2 as W2  # noqa: E402

W3_DIR_DEFAULT = os.path.join("artifacts", "xmnpu", "p2gemm_static",
                              "ab2b_w3")
W3_PROBE = "P2-AB2b-W3"
W3_STAGE = "P2-AB2b-W3"
W3_TEMPLATE = "tma_probe_ab2b_w3_f32"
W3_CONTRACT_NAME = "tma_probe_ab2b_w3_f32_plan"
W3_MARKER = "P2-AB2b-W3"
W3_KERNEL = W2.W2_KERNEL
W3_MODULE = W2.W2_MODULE
W3_STEM = "tma_ab2b_w3_d2k1n512"

# The W3 ELF is the W2 ELF byte-for-byte; the SHA is pinned once and shared.
W3_ELF_SHA256 = W2.W2_ELF_SHA256
# Frozen by this generator on 2026-12-29 (plan text is W3-specific).
W3_PLAN_SHA256 = (
    "c0cedf23a79a9054149d3be2e8feccb5f0f98d65b34873b7df281e5c4a93900e")


class ProbeW3Error(Exception):
    """AB2b-W3 recipe or artifact error."""


# ---------------------------------------------------------------------------
# Geometry / layout (identical to W2; aliases keep W3 self-documenting)
# ---------------------------------------------------------------------------

W3_WIDTH = W2.W2_WIDTH
W3_K = W2.W2_K
W3_ROWS = W2.W2_ROWS
W3_A_BOX_ROWS = W2.W2_A_BOX_ROWS
W3_A_TENSOR_ROWS = W2.W2_A_TENSOR_ROWS
W3_B_BOX_ROWS = W2.W2_B_BOX_ROWS
W3_B_TENSOR_ROWS = W2.W2_B_TENSOR_ROWS
W3_C_BOX_ROWS = W2.W2_C_BOX_ROWS
W3_C_TENSOR_ROWS = W2.W2_C_TENSOR_ROWS
W3_ROW_BYTES = W2.W2_ROW_BYTES
W3_A_WINDOW_START = W2.W2_A_WINDOW_START
W3_A_WINDOW_END = W2.W2_A_WINDOW_END
W3_B_WINDOW_START = W2.W2_B_WINDOW_START
W3_B_WINDOW_END = W2.W2_B_WINDOW_END
W3_C_WINDOW_START = W2.W2_C_WINDOW_START
W3_C_WINDOW_END = W2.W2_C_WINDOW_END
W3_SHARED = W2.W2_SHARED
W3_DISPATCH = W2.W2_DISPATCH
W3_BLOCK = W2.W2_BLOCK
W3_TRAVERSAL = W2.W2_TRAVERSAL
W3_A_BYTES = W2.W2_A_BYTES
W3_B_BYTES = W2.W2_B_BYTES
W3_C_BYTES = W2.W2_C_BYTES
W3_INPUT_BYTES = W2.W2_INPUT_BYTES
W3_EXPECTED_BYTES = W2.W2_EXPECTED_BYTES
W3_COMPARE_BYTES = W2.W2_COMPARE_BYTES
W3_VALID_OUTPUT_BYTES = W2.W2_VALID_OUTPUT_BYTES
W3_OUTPUT_BYTES = W2.W2_OUTPUT_BYTES
W3_B_SUBBUF_OFFSET = W2.W2_B_SUBBUF_OFFSET
W3_TMA_GEOMETRY = dict(W2.W2_TMA_GEOMETRY)
W3_PLAN_ARGS = W2.W2_PLAN_ARGS
W3_LAUNCH = W2.W2_LAUNCH
W3_PLAN_BUFFER_LINES = W2.W2_PLAN_BUFFER_LINES
W3_PREFIX_WORDS_COUNT = W2.W2_PREFIX_WORDS_COUNT
W3_BODY_WORDS_COUNT = W2.W2_BODY_WORDS_COUNT
W3_SUFFIX_WORDS_COUNT = W2.W2_SUFFIX_WORDS_COUNT
W3_TOTAL_WORDS = W2.W2_TOTAL_WORDS
W3_PAD_WORDS_COUNT = W2.W2_PAD_WORDS_COUNT
W3_BODY_START = W2.W2_BODY_START
W3_SUFFIX_START = W2.W2_SUFFIX_START
W3_PAD_START = W2.W2_PAD_START
W3_EXIT_POSITION = W2.W2_EXIT_POSITION

W3_BODY_WORDS = W2.W2_BODY_WORDS
W3_D44_POSITIONS = W2.W2_D44_POSITIONS
W3_D4C_POSITIONS = W2.W2_D4C_POSITIONS
W3_A00_POSITIONS = W2.W2_A00_POSITIONS
W3_A20_POSITIONS = W2.W2_A20_POSITIONS
W3_T9_POSITIONS = W2.W2_T9_POSITIONS
W3_T2_POSITIONS = W2.W2_T2_POSITIONS
W3_D60_POSITIONS = W2.W2_D60_POSITIONS
W3_D60_COUNT = W2.W2_D60_COUNT
W3_KEY_WORDS = dict(W2.W2_KEY_WORDS)
W3_W_B_WINDOW = W2.W2_W_B_WINDOW
W3_W_C_WINDOW = W2.W2_W_C_WINDOW
W3_W_A_F00 = W2.W2_W_A_F00
W3_W_B_F00 = W2.W2_W_B_F00
W3_W_C_F10 = W2.W2_W_C_F10

# W3 plan header differs from W2 (new marker, new note) so the plan SHA is
# distinct even though the 5 semantic lines and the ELF are identical.
W3_COMMENT_LINES = (
    "# xmnpu P2-AB2b-W3 3-descriptor M=8 K=1 N=512 f32 dispatch=2 nonlinear "
    "sentinel probe (device_verified=false)",
    "# reuses the W2 128-word ELF byte-for-byte; the W3 plan is the distinct "
    "contract (same A/B/C geometry)",
    "# A box1/tensor8 f00=0x1b010 window [0x0000,0x0800); B box8/tensor8 "
    "f00=0x10 window [0x8000,0xC000); C box1/tensor8 f10=0x1006 window "
    "[0x4000,0x4800)",
    "# K=1 single-round body 128 words; dispatch=2; only C row0+row1 "
    "compared (out[0:4096]); rows 2..7 undefined",
    "# device NOT RUN; single-window only after lead approval; sentinel and "
    "result matrix in notes/xmnpu-p2-ab2b-w3.md",
)

# ---------------------------------------------------------------------------
# Nonlinear, collision-free row sentinels
# ---------------------------------------------------------------------------

# A[d,0] = 2**(d+1) -> 2,4,8,...,256 (mutually distinct, f32 exact)
W3_A_ROW_LANE0_VALUES = tuple(float(2 ** (d + 1)) for d in range(8))
# B[r,0] = 1.0; B[r,1] = r+2 -> 2..9 (mutually distinct, f32 exact)
W3_B_LANE0 = 1.0
W3_B_LANE1_VALUES = tuple(float(r + 2) for r in range(8))

W3_A_ROW0_LANE0 = W3_A_ROW_LANE0_VALUES[0]   # 2.0
W3_A_ROW1_LANE0 = W3_A_ROW_LANE0_VALUES[1]   # 4.0
W3_B_ROW0_LANE1 = W3_B_LANE1_VALUES[0]       # 2.0
W3_B_ROW1_LANE1 = W3_B_LANE1_VALUES[1]       # 3.0

# H1 baseline: out[b] = A[b] x B[b], lane0 = 2**(b+1), lane1 = 2**(b+1)*(b+2)
W3_ROW0_EXPECTED_LANE0 = 2.0
W3_ROW0_EXPECTED_LANE1 = 4.0
W3_ROW1_EXPECTED_LANE0 = 4.0
W3_ROW1_EXPECTED_LANE1 = 12.0

W3_INPUT_SEED = None   # explicit nonlinear sentinel; no RNG

W3_UNDEFINED_ROWS = ("2", "3", "4", "5", "6", "7")

W3_CLASSIFICATIONS = (
    "both_shift_plus1",
    "A_no_shift_B_plus1",
    "A_no_shift_B_plus2",
    "A_plus1_B_no_shift",
    "A_plus1_B_plus2",
    "garbage_or_nan",
    "zero_row",
    "oob_hang",
)

# Observed row1 (L=lane0=A_used, R=lane1/lane0=B_used lane1) -> classification
# (design notes/xmnpu-p2-ab2b-w3-design.md section 5/6, row0 must be H1 row0).
W3_ROW1_PAIR_MAP = {
    (4.0, 3.0): "both_shift_plus1",
    (2.0, 3.0): "A_no_shift_B_plus1",
    (2.0, 4.0): "A_no_shift_B_plus2",
    (4.0, 2.0): "A_plus1_B_no_shift",
    (4.0, 5.0): "A_plus1_B_plus2",
}

W3_RESULT_MATRIX = (
    {"observation": "row0 = H1 row0 (L=2, R=2) and row1 L=4, R=3",
     "classification": "both_shift_plus1",
     "interpretation": "H1 confirmed: A/B/C each offset +1 row per block "
                       "(block b uses A row b and B row b)",
     "next": "W4a dispatch=8 K=1 nonlinear validation of d=0..7"},
    {"observation": "row1 L=2, R=3",
     "classification": "A_no_shift_B_plus1",
     "interpretation": "A not shifted, B offset +1 row",
     "next": "evaluate A no-shift compensation / per-node scheme"},
    {"observation": "row1 L=2, R=4",
     "classification": "A_no_shift_B_plus2",
     "interpretation": "A not shifted, B offset +2 rows (resolves W2 "
                       "ambiguity)",
     "next": "B stride 2; single-node dispatch=8 K=8 may be OOB; prefer "
             "8-node M8N"},
    {"observation": "row1 L=4, R=2",
     "classification": "A_plus1_B_no_shift",
     "interpretation": "A offset +1, B not shifted (B shares row0)",
     "next": "B shared row0; W4 decides whether K=8 single-node is viable"},
    {"observation": "row1 L=4, R=5",
     "classification": "A_plus1_B_plus2",
     "interpretation": "mixed strides (A +1, B +2)",
     "next": "W4 per-d validation required"},
    {"observation": "NaN / inf / garbage or row0 != H1 row0",
     "classification": "garbage_or_nan",
     "interpretation": "OOB or illegal read (possibly d x box_rows)",
     "next": "stop, no retry, move to 8-node M8N"},
    {"observation": "row1 all zero (or both rows all zero)",
     "classification": "zero_row",
     "interpretation": "C not written / zero offset",
     "next": "check C offset and node scheduling, no retry"},
    {"observation": "hang / timeout / runner failure / insufficient output",
     "classification": "oob_hang",
     "interpretation": "hardware does not tolerate offset/OOB",
     "next": "stop, write FROZEN, resolve offline"},
)


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def elf_name_for_sha(elf_sha: str) -> str:
    return "probe_%s_%s.elf" % (W3_KERNEL, elf_sha[:10])


# ---------------------------------------------------------------------------
# Geometry / kernel checks
# ---------------------------------------------------------------------------

def check_probe_w3_geometry() -> list[str]:
    """W3 geometry is the W2 geometry; verify the aliases and layout."""
    issues: list[str] = []
    issues.extend("W2 geometry: " + x for x in W2.check_probe_w2_geometry())
    if W3_K != 1 or W3_DISPATCH != 2 or W3_BLOCK != 512:
        issues.append("W3 K/dispatch/block must be 1/2/512")
    if W3_B_BOX_ROWS != 8 or W3_B_TENSOR_ROWS != 8:
        issues.append("W3 B box/tensor rows must be 8/8")
    if W3_B_WINDOW_START != 0x8000 or W3_B_WINDOW_END != 0xC000:
        issues.append("W3 B window must be [0x8000,0xC000)")
    if W3_A_WINDOW_END > W3_C_WINDOW_START:
        issues.append("W3 A/C windows overlap")
    if W3_C_WINDOW_END > W3_B_WINDOW_START:
        issues.append("W3 C/B windows overlap")
    if W3_B_WINDOW_END >= W3_SHARED:
        issues.append("W3 B window reaches shared")
    if W3_INPUT_BYTES != 32768 or W3_EXPECTED_BYTES != 4096:
        issues.append("W3 input/expected byte sizes")
    if W3_OUTPUT_BYTES != 16384:
        issues.append("W3 full output must be 16384 B")
    if W3_ELF_SHA256 != W2.W2_ELF_SHA256:
        issues.append("W3 must reuse the exact W2 ELF SHA")
    if len(W3_A_ROW_LANE0_VALUES) != 8 or len(set(W3_A_ROW_LANE0_VALUES)) != 8:
        issues.append("W3 A sentinel rows must be 8 distinct values")
    if len(W3_B_LANE1_VALUES) != 8 or len(set(W3_B_LANE1_VALUES)) != 8:
        issues.append("W3 B sentinel lane1 values must be distinct")
    if W3_ROW1_PAIR_MAP.get((4.0, 3.0)) != "both_shift_plus1":
        issues.append("W3 H1 classification mapping broken")
    return issues


def check_probe_w3_words(words) -> list[str]:
    """The W3 kernel is the exact W2 128-word kernel."""
    issues = list(W2.check_probe_w2_words(words))
    if len(words) != W3_TOTAL_WORDS:
        issues.append("W3 word count %d != %d" % (len(words), W3_TOTAL_WORDS))
    return issues


def build_probe_w3_elf() -> tuple[bytes, list[int]]:
    elfb, words = W2.build_probe_w2_elf()
    sha = _sha(elfb)
    if sha != W3_ELF_SHA256:
        raise ProbeW3Error("W3 reused ELF sha256 %s != pinned W2 %s"
                           % (sha, W3_ELF_SHA256))
    if len(words) != W3_TOTAL_WORDS:
        raise ProbeW3Error("W3 word count %d != %d"
                           % (len(words), W3_TOTAL_WORDS))
    return elfb, words


# ---------------------------------------------------------------------------
# Input / oracle
# ---------------------------------------------------------------------------

def make_probe_w3_input() -> bytes:
    """32768 B input: A(8x512 f32) || B(8x512 f32).

    A[d,0] = 2**(d+1) (d=0..7 -> 2,4,...,256), all other A lanes +0.0f.
    B[r,0] = 1.0, B[r,1] = r+2 (r=0..7 -> 2..9), all other B lanes +0.0f.
    The sentinel values are nonlinear and collision-free, so the output
    lane0 reads the A row index and lane1/lane0 reads the B row index.
    """
    a = np.zeros((W3_ROWS, W3_WIDTH), dtype=np.float32)
    for d in range(W3_ROWS):
        a[d, 0] = np.float32(W3_A_ROW_LANE0_VALUES[d])
    b = np.zeros((W3_ROWS, W3_WIDTH), dtype=np.float32)
    for r in range(W3_ROWS):
        b[r, 0] = np.float32(W3_B_LANE0)
        b[r, 1] = np.float32(W3_B_LANE1_VALUES[r])
    raw = (np.ascontiguousarray(a.astype("<f4")).tobytes()
           + np.ascontiguousarray(b.astype("<f4")).tobytes())
    if len(raw) != W3_INPUT_BYTES:
        raise ProbeW3Error("input bytes %d != %d"
                           % (len(raw), W3_INPUT_BYTES))
    return raw


def unpack_probe_w3(x) -> tuple[np.ndarray, np.ndarray]:
    if isinstance(x, np.ndarray):
        raw = x.tobytes()
    else:
        raw = bytes(x)
    if len(raw) != W3_INPUT_BYTES:
        raise ProbeW3Error("input length %d != %d"
                           % (len(raw), W3_INPUT_BYTES))
    a = np.frombuffer(raw, dtype="<f4", count=W3_ROWS * W3_WIDTH,
                      offset=0).reshape(W3_ROWS, W3_WIDTH)
    b = np.frombuffer(raw, dtype="<f4", count=W3_ROWS * W3_WIDTH,
                      offset=W3_A_BYTES).reshape(W3_ROWS, W3_WIDTH)
    return a.astype(np.float32, copy=True), b.astype(np.float32, copy=True)


def simulate_probe_w3(x) -> np.ndarray:
    """CPU H1 oracle for C row0 + row1 (1024 f32, 4096 B).

    H1 baseline: C[d,i] = rn_f32(+0.0f + rn_f32(A[d,0] * B[d,i])) for
    d in {0,1}; two separate f32 roundings (MUL then ADD, no FMA).
    """
    a, b = unpack_probe_w3(x)
    rows = []
    for d in range(2):
        prod = np.multiply(np.float32(a[d, 0]), b[d], dtype=np.float32)
        acc = np.add(np.float32(0.0), prod, dtype=np.float32)
        rows.append(acc)
    return np.concatenate(rows).astype(np.float32)


def simulate_probe_w3_candidate_row(x, a_row: int, b_row: int) -> np.ndarray:
    """Diagnostic C row1 if block1 used A[a_row] and B[b_row]."""
    a, b = unpack_probe_w3(x)
    prod = np.multiply(np.float32(a[a_row, 0]), b[b_row], dtype=np.float32)
    return np.add(np.float32(0.0), prod, dtype=np.float32)


# ---------------------------------------------------------------------------
# Plan
# ---------------------------------------------------------------------------

def gen_probe_w3_plan(elf_name: str) -> str:
    args = " ".join("arg=" + a for a in W3_PLAN_ARGS)
    return "\n".join([
        *W3_COMMENT_LINES,
        *W3_PLAN_BUFFER_LINES,
        "node n0 %s %s %s %s" % (elf_name, W3_KERNEL, args, W3_LAUNCH),
    ]) + "\n"


def check_probe_w3_plan(plan: str, elf_name: str | None = None) -> list[str]:
    """Exact-recipe W3 plan check; the reviewed plan SHA is pinned in meta."""
    issues: list[str] = []
    if elf_name is None:
        m = re.search(r"node n0 (\S+) %s " % re.escape(W3_KERNEL), plan)
        if not m:
            return ["plan has no node line for kernel %s" % W3_KERNEL]
        expected = gen_probe_w3_plan(m.group(1))
    else:
        expected = gen_probe_w3_plan(elf_name)
    if W3_MARKER not in plan:
        issues.append("plan missing W3 marker %s" % W3_MARKER)
    for bad_marker in ("P2-AB2b-W2", "P2-AB2b-B8", "P2-TMA-Probe-A",
                       "P2-AB2b-W3"):
        if bad_marker == W3_MARKER:
            continue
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

def _probe_w3_meta(elfb: bytes, xb: bytes, yb: bytes, plan: str,
                   words: list[int]) -> dict[str, Any]:
    elf_sha = _sha(elfb)
    plan_sha = _sha(plan.encode())
    return {
        "probe": W3_PROBE,
        "stage": W3_STAGE,
        "template": W3_TEMPLATE,
        "contract_name": W3_CONTRACT_NAME,
        "device_verified": False,
        "elf_name": elf_name_for_sha(elf_sha),
        "kernel": W3_KERNEL,
        "module": W3_MODULE,
        "sha256": elf_sha,
        "plan_name": W3_STEM + ".xkg",
        "plan_sha256": plan_sha,
        "input_name": W3_STEM + ".input.bin",
        "input_sha256": _sha(xb),
        "input_bytes": len(xb),
        "expected_name": W3_STEM + ".expected.bin",
        "expected_sha256": _sha(yb),
        "expected_bytes": len(yb),
        "compare_bytes": W3_COMPARE_BYTES,
        "valid_output_bytes": W3_VALID_OUTPUT_BYTES,
        "output_bytes": W3_OUTPUT_BYTES,
        "undefined_rows": list(W3_UNDEFINED_ROWS),
        "words": len(words),
        "word_bytes": len(words) * 8,
        "reuses": {
            "elf": "P2-AB2b-W2",
            "elf_sha256": W2.W2_ELF_SHA256,
            "elf_bytes": len(elfb),
            "identical_bytes": bool(_sha(elfb) == W2.W2_ELF_SHA256),
            "kernel_words": len(words),
        },
        "geometry": {
            **W2._probe_w2_geometry_fields(),
            "note": "W3 geometry/windows/f00/f10 are identical to W2",
        },
        "window_change": {
            "B_stock_start": "0x%04x" % W2.W2_STOCK_B_WINDOW_START,
            "B_new_start": "0x%04x" % W3_B_WINDOW_START,
            "B_window_word": "0x%016x" % W3_W_B_WINDOW,
            "A_f00_unchanged": "0x%016x" % W3_W_A_F00,
            "B_f00_unchanged": "0x%016x" % W3_W_B_F00,
            "C_window_unchanged": "0x%016x" % W3_W_C_WINDOW,
            "C_f10_unchanged": "0x%016x" % W3_W_C_F10,
        },
        "plan": W2._probe_w2_plan_fields(),
        "word_binding": W2._probe_w2_word_binding(words),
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
            "H1 baseline: for d in 0..1: C[d,i] = rn_f32(+0.0f + "
            "rn_f32(A[d,0]*B[d,i])); MUL then ADD (two roundings, no FMA); "
            "K=1 single round; A[d,0]=2**(d+1), B[r,0]=1.0, B[r,1]=r+2; "
            "only C row0+row1 defined/compared (4096 B); rows 2..7 "
            "undefined; lane0 read out A_used row, lane1/lane0 reads out "
            "B_used row+2; classification set = %s"
            % ", ".join(W3_CLASSIFICATIONS)),
        "oracle": (
            "H1: acc=+0.0f; prod=rn_f32(A[d,0]*B[d,i]); acc=rn_f32(acc+prod); "
            "expected = concat(C row0, C row1) 1024 f32 little-endian "
            "(4096 B); row0 = [2,4,0...], row1 = [4,12,0...]; no FMA, no "
            "f64 accumulation"),
        "input_seed": W3_INPUT_SEED,
        "input_layout": {
            "A": "bytes [0,16384) = 8x512 f32; A[d,0]=2**(d+1) "
                 "(d=0..7 -> 2,4,8,16,32,64,128,256); all other A entries "
                 "+0.0f",
            "B": "bytes [16384,32768) = 8x512 f32; B[r,0]=1.0 and "
                 "B[r,1]=r+2 (r=0..7 -> 2..9); all other B entries +0.0f",
        },
        "sentinel": {
            "A_row_lane0": list(W3_A_ROW_LANE0_VALUES),
            "B_row_lane0": W3_B_LANE0,
            "B_row_lane1": list(W3_B_LANE1_VALUES),
            "nonlinear": True,
            "collision_free": True,
        },
        "classification": list(W3_CLASSIFICATIONS),
        "row1_pair_map": [
            {"L": l, "R": r, "classification": c}
            for (l, r), c in sorted(W3_ROW1_PAIR_MAP.items())
        ],
        "result_matrix": [dict(m) for m in W3_RESULT_MATRIX],
        "guard": {
            "status": "registered_exact_plan",
            "contract": W3_CONTRACT_NAME,
            "marker": W3_MARKER,
            "plan_sha256": plan_sha,
            "elf_sha256": elf_sha,
        },
        "contract_uniqueness": {
            "elf_sha_to_template_contract": {
                W2.W2_ELF_SHA256: W2.W2_TEMPLATE,
            },
            "plan_sha_to_plan_contract": {
                plan_sha: W3_CONTRACT_NAME,
            },
            "w3_template_contract": W3_TEMPLATE,
            "w3_marker": W3_MARKER,
            "note": "shared ELF SHA maps uniquely to the W2 template "
                    "contract; W3 is selected by exact plan SHA + marker "
                    "and has its own non-waivable PLAN_AB2B_W3_* checks",
        },
        "deviations_from_design": [
            "W3 plan header comments and marker P2-AB2b-W3 are newly "
            "authored; the 5 semantic lines and the ELF are byte-identical "
            "to W2, so W3 is identified by plan SHA + marker (the shared "
            "ELF SHA stays mapped to the W2 template contract)",
            "the plan text refers to 'the W2 128-word ELF' without writing "
            "the W2 marker string, so the guard's W2 marker rule cannot "
            "trigger on a W3 plan",
            "design notes the classification A_plus1_B_plus2 as row1 "
            "L=4,R=5; the classifier uses the design table pairs verbatim "
            "(R is lane1/lane0 = B_used lane1, not the B row index)",
        ],
        "risks": [
            "dispatch x B box-row semantics is unverified hardware behavior; "
            "W3 is a single K=1 window and does not test K=8",
            "if dispatch offsets B by d*box_rows, block1 attempts B row 8 "
            "(OOB relative to the 8-row tensor) and may produce 0/NaN/"
            "garbage or fault/hang",
            "rows 2..7 of C are undefined; only out[0:4096] is compared; "
            "full out must still be 16384 B",
            "W3 PASS only resolves the W2 ambiguity and is not production "
            "readiness or Gate M2; W4a/W4b require separate approval",
            "no device execution in this offline phase; a single window "
            "requires separate lead approval",
        ],
    }


def probe_w3_check_contract_meta(meta: dict) -> list[str]:
    issues: list[str] = []

    def need(cond: bool, msg: str) -> None:
        if not cond:
            issues.append(msg)

    need(meta.get("probe") == W3_PROBE, "probe field")
    need(meta.get("stage") == W3_STAGE, "stage field")
    need(meta.get("template") == W3_TEMPLATE, "template field")
    need(meta.get("contract_name") == W3_CONTRACT_NAME, "contract_name")
    need(meta.get("device_verified") is False, "device_verified must be false")
    need(meta.get("kernel") == W3_KERNEL, "kernel name")
    need(meta.get("words") == W3_TOTAL_WORDS, "word count != 128")
    need(meta.get("word_bytes") == W3_TOTAL_WORDS * 8, "word bytes")
    need(meta.get("sha256") == W3_ELF_SHA256, "ELF sha mismatch")
    need(meta.get("plan_sha256") == W3_PLAN_SHA256, "plan sha mismatch")
    need(meta.get("input_bytes") == W3_INPUT_BYTES, "input bytes")
    need(meta.get("expected_bytes") == W3_EXPECTED_BYTES, "expected bytes")
    need(meta.get("compare_bytes") == W3_COMPARE_BYTES, "compare bytes")
    need(meta.get("valid_output_bytes") == W3_VALID_OUTPUT_BYTES,
         "valid output bytes")
    need(meta.get("output_bytes") == W3_OUTPUT_BYTES, "output bytes")
    need(meta.get("input_seed") is None, "input seed must be null (no RNG)")
    need(meta.get("undefined_rows") == list(W3_UNDEFINED_ROWS),
         "undefined rows must be 2..7")
    need(meta.get("reuses", {}).get("elf_sha256") == W2.W2_ELF_SHA256,
         "reused ELF sha")
    need(meta.get("reuses", {}).get("identical_bytes") is True,
         "reused ELF must be byte-identical")
    need(meta.get("classification") == list(W3_CLASSIFICATIONS),
         "classification set")
    need(meta.get("sentinel", {}).get("A_row_lane0")
         == list(W3_A_ROW_LANE0_VALUES), "A sentinel values")
    need(meta.get("sentinel", {}).get("B_row_lane1")
         == list(W3_B_LANE1_VALUES), "B sentinel values")
    geo = meta.get("geometry", {})
    need(geo.get("B", {}).get("box_bytes") == 0x4000, "B box bytes")
    need(geo.get("B", {}).get("window_start") == "0x8000", "B window start")
    need(geo.get("B", {}).get("window_end") == "0xc000", "B window end")
    need(geo.get("B", {}).get("subbuf_offset") == "0x4000",
         "B subbuf offset")
    need(geo.get("C", {}).get("window_start") == "0x4000",
         "C window start unchanged")
    need(geo.get("C", {}).get("window_end") == "0x4800",
         "C window end unchanged")
    need(geo.get("A", {}).get("window_start") == "0x0000",
         "A window start unchanged")
    need(geo.get("A", {}).get("window_end") == "0x0800",
         "A window end unchanged")
    need(geo.get("dispatch") == 2, "geometry dispatch")
    need(geo.get("K") == 1, "geometry K")
    for key in ("B_end_below_shared", "windows_pairwise_disjoint",
                "A_below_C_below_B", "A_C_windows_unchanged",
                "B_box_0x4000", "B_window_0x8000", "dispatch_2",
                "K_1_single_round"):
        need(geo.get("assertions", {}).get(key) is True,
             "geometry assertion %s" % key)
    pw = meta.get("plan", {})
    need(pw.get("dispatch") == 2, "parse dispatch")
    need(pw.get("block") == 512, "parse block")
    need(pw.get("shared") == "0x20000", "parse shared")
    need(pw.get("traversal") == 0, "parse traversal")
    for key in ("a", "b", "c"):
        need(pw.get("geometry", {}).get(key) == W3_TMA_GEOMETRY[key],
             "plan geometry %s" % key)
    wb = meta.get("word_binding", {})
    need(wb.get("word_count") == W3_TOTAL_WORDS, "word_binding count")
    need(wb.get("prefix_words") == 55, "prefix words")
    need(wb.get("body_words") == 16, "body words")
    need(wb.get("suffix_words") == 44, "suffix words")
    need(wb.get("pad_words") == 13, "pad words")
    need(all(k["matches"] for k in wb.get("key_words", {}).values()),
         "key words binding")
    need(wb.get("B_window_moved_in_kernel") is True, "B window kernel")
    need(wb.get("C_window_unchanged_in_kernel") is True, "C window kernel")
    need(wb.get("C_f10_unchanged_in_kernel") is True, "C f10 kernel")
    need(wb.get("check_probe_w2_words_clean") is True, "words clean")
    uniq = meta.get("contract_uniqueness", {})
    need(uniq.get("w3_template_contract") == W3_TEMPLATE,
         "contract uniqueness W3 template")
    need(uniq.get("w3_marker") == W3_MARKER, "contract uniqueness marker")
    need((uniq.get("elf_sha_to_template_contract") or {}).get(
        W2.W2_ELF_SHA256) == W2.W2_TEMPLATE,
        "ELF SHA must map uniquely to the W2 template contract")
    need((uniq.get("plan_sha_to_plan_contract") or {}).get(plan_sha_of(meta))
         == W3_CONTRACT_NAME, "W3 plan SHA must map uniquely to W3 plan")
    need(W3_PLAN_SHA256 != W2.W2_PLAN_SHA256,
         "W3 plan SHA must differ from W2 plan SHA")
    return issues


def plan_sha_of(meta: dict) -> str:
    return str(meta.get("plan_sha256"))


def probe_w3_contract(meta: dict) -> dict[str, Any]:
    return {
        "name": W3_CONTRACT_NAME,
        "template": W3_TEMPLATE,
        "probe": W3_PROBE,
        "device_verified": False,
        "validator": "tools/xmnpu_guard.py plan --summary --elf-root",
        "elf_sha256": W3_ELF_SHA256,
        "reuses_elf_of": W2.W2_CONTRACT_NAME,
        "plan_sha256": W3_PLAN_SHA256,
        "marker": W3_MARKER,
        "input_seed": W3_INPUT_SEED,
        "input_bytes": W3_INPUT_BYTES,
        "expected_bytes": W3_EXPECTED_BYTES,
        "compare_bytes": W3_COMPARE_BYTES,
        "valid_output_bytes": W3_VALID_OUTPUT_BYTES,
        "output_bytes": W3_OUTPUT_BYTES,
        "undefined_rows": list(W3_UNDEFINED_ROWS),
        "word_count": W3_TOTAL_WORDS,
        "word_bytes": W3_TOTAL_WORDS * 8,
        "semantics": meta.get("semantics"),
        "oracle": meta.get("oracle"),
        "geometry": meta.get("geometry"),
        "risks": meta.get("risks"),
        "result_matrix": meta.get("result_matrix"),
        "classification": meta.get("classification"),
        "sentinel": meta.get("sentinel"),
        "contract_uniqueness": meta.get("contract_uniqueness"),
        "sha256": {
            "elf": meta.get("sha256"),
            "plan": meta.get("plan_sha256"),
            "input": meta.get("input_sha256"),
            "expected": meta.get("expected_sha256"),
            "meta": _sha(json.dumps(meta, indent=2, sort_keys=True).encode()),
        },
    }


def build_probe_w3_variant() -> tuple[bytes, bytes, bytes, str, dict]:
    elfb, words = build_probe_w3_elf()
    elf_sha = _sha(elfb)
    if elf_sha != W3_ELF_SHA256:
        raise ProbeW3Error("W3 ELF sha256 %s != pinned %s"
                           % (elf_sha, W3_ELF_SHA256))
    if len(words) != W3_TOTAL_WORDS:
        raise ProbeW3Error("W3 word count %d != %d"
                           % (len(words), W3_TOTAL_WORDS))
    word_issues = check_probe_w3_words(words)
    if word_issues:
        raise ProbeW3Error("W3 word check failed: "
                           + "; ".join(word_issues))
    geo_issues = check_probe_w3_geometry()
    if geo_issues:
        raise ProbeW3Error("W3 geometry check failed: "
                           + "; ".join(geo_issues))
    xb = make_probe_w3_input()
    yb = simulate_probe_w3(xb).astype("<f4").tobytes()
    if len(yb) != W3_EXPECTED_BYTES:
        raise ProbeW3Error("expected bytes %d != %d"
                           % (len(yb), W3_EXPECTED_BYTES))
    if yb[0:4] != struct.pack("<f", W3_ROW0_EXPECTED_LANE0) \
            or yb[4:8] != struct.pack("<f", W3_ROW0_EXPECTED_LANE1) \
            or yb[2048:2052] != struct.pack("<f", W3_ROW1_EXPECTED_LANE0) \
            or yb[2052:2056] != struct.pack("<f", W3_ROW1_EXPECTED_LANE1):
        raise ProbeW3Error("W3 oracle row0/row1 lanes are not H1 sentinels")
    elf_name = elf_name_for_sha(elf_sha)
    plan = gen_probe_w3_plan(elf_name)
    plan_issues = check_probe_w3_plan(plan, elf_name)
    if plan_issues:
        raise ProbeW3Error("W3 plan check failed: "
                           + "; ".join(plan_issues))
    plan_sha = _sha(plan.encode())
    if W3_PLAN_SHA256.startswith("PLACEHOLDER"):
        raise ProbeW3Error("W3_PLAN_SHA256 is not pinned yet")
    if plan_sha != W3_PLAN_SHA256:
        raise ProbeW3Error("W3 plan sha256 %s != pinned reviewed %s"
                           % (plan_sha, W3_PLAN_SHA256))
    meta = _probe_w3_meta(elfb, xb, yb, plan, words)
    meta_issues = probe_w3_check_contract_meta(meta)
    if meta_issues:
        raise ProbeW3Error("W3 meta check failed: "
                           + "; ".join(meta_issues))
    before = json.loads(json.dumps(meta))
    meta["contract"] = probe_w3_contract(meta)
    after = json.loads(json.dumps(meta))
    if before["sha256"] != after["sha256"] or \
            before["plan_sha256"] != after["plan_sha256"]:
        raise ProbeW3Error("contract digest changed on round trip")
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


def _write_probe_w3_files(out_dir: str, meta: dict, elfb: bytes,
                          xb: bytes, yb: bytes, plan: str) -> None:
    payloads = _artifact_payloads(meta, elfb, xb, yb, plan)
    for name, data in payloads.items():
        with open(os.path.join(out_dir, name), "wb") as fh:
            fh.write(data)


def check_probe_w3_artifacts(out_dir: str | None = None) -> list[str]:
    out_dir = out_dir or W3_DIR_DEFAULT
    issues: list[str] = []
    if not os.path.isdir(out_dir):
        return ["artifact directory missing: %s" % out_dir]
    try:
        elfb, xb, yb, plan, meta = build_probe_w3_variant()
    except ProbeW3Error as e:
        return ["W3 build failed: %s" % e]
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


def emit_probe_w3(out_dir: str | None = None) -> dict:
    out_dir = out_dir or W3_DIR_DEFAULT
    os.makedirs(out_dir, exist_ok=True)
    elfb, xb, yb, plan, meta = build_probe_w3_variant()
    _write_probe_w3_files(out_dir, meta, elfb, xb, yb, plan)
    payloads = _artifact_payloads(meta, elfb, xb, yb, plan)
    names = sorted(payloads)
    lines = ["%s  %s" % (_sha(payloads[n]), n) for n in names]
    with open(os.path.join(out_dir, "SHA256SUMS"), "w") as fh:
        fh.write("\n".join(lines) + "\n")
    return meta


def load_probe_w3_meta(out_dir: str | None = None) -> dict:
    path = os.path.join(out_dir or W3_DIR_DEFAULT, "meta.json")
    with open(path) as fh:
        return json.load(fh)


def _summary(meta: dict) -> str:
    return (
        "AB2bW3 words=%d word_bytes=%d kernel=%s elf=%s sha256=%s plan=%s "
        "plan_sha256=%s input_sha256=%s expected_sha256=%s input_bytes=%d "
        "expected_bytes=%d compare_bytes=%d output_bytes=%d dispatch=%d "
        "B_window=[%s,%s) B_box=0x%x sentinel=L(A)=%s R(B+2)=%s"
        % (meta["words"], meta["word_bytes"], meta["kernel"],
           meta["elf_name"], meta["sha256"], meta["plan_name"],
           meta["plan_sha256"], meta["input_sha256"],
           meta["expected_sha256"], meta["input_bytes"],
           meta["expected_bytes"], meta["compare_bytes"],
           meta["output_bytes"], meta["plan"]["dispatch"],
           meta["geometry"]["B"]["window_start"],
           meta["geometry"]["B"]["window_end"],
           meta["geometry"]["B"]["box_bytes"],
           meta["sentinel"]["A_row_lane0"],
           meta["sentinel"]["B_row_lane1"]))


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
        description="P2-AB2b-W3: nonlinear sentinel probe on the reused W2 "
                    "128-word ELF (dispatch=2, K=1, offline, device NOT RUN)")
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
                    help="output directory (default: %s)" % W3_DIR_DEFAULT)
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
            meta = emit_probe_w3(args.out_dir)
        elif args.check:
            out_dir = args.out_dir or W3_DIR_DEFAULT
            issues = check_probe_w3_artifacts(out_dir)
            if issues:
                print("AB2bW3 CHECK: FAIL (%d issues)" % len(issues))
                for issue in issues:
                    print("  - " + issue)
                return 1
            meta = load_probe_w3_meta(out_dir)
            print("AB2bW3 CHECK: OK (artifacts/recipe)")
            rc, guard_out = _run_guard(out_dir, meta)
            if guard_out:
                print(guard_out, end="" if guard_out.endswith("\n") else "\n")
            ok = (rc == 0
                  and re.search(r"PASS \(strict=True errors=0\b",
                                guard_out) is not None)
            if not ok:
                print("AB2bW3 GUARD: FAIL (strict precheck)")
                return 1
            # Negative check: --no-waiver must still fail with exactly the
            # 11 policy findings (2x ctrl + 9x sync); a waiver can never
            # turn a structural error into a pass.
            rc_neg, neg_out = _run_guard(out_dir, meta, no_waiver=True)
            neg_ok = (rc_neg != 0
                      and re.search(r"FAIL \(strict=True errors=11\b",
                                    neg_out) is not None)
            if neg_out:
                print(neg_out, end="" if neg_out.endswith("\n") else "\n")
            if not neg_ok:
                print("AB2bW3 GUARD: FAIL (--no-waiver negative != 11)")
                return 1
            print("AB2bW3 GUARD: PASS (strict precheck; --no-waiver "
                  "negative=11 FAIL; contract=%s)" % W3_CONTRACT_NAME)
        elif args.dry_run:
            _, _, _, _, meta = build_probe_w3_variant()
            print("AB2bW3 DRY-RUN: OK (built in memory; no files written, "
                  "no adb)")
        elif args.list:
            meta = load_probe_w3_meta(args.out_dir)
        else:
            _, _, _, _, meta = build_probe_w3_variant()
    except (ProbeW3Error, OSError, ValueError) as e:
        print("AB2bW3 ERROR: %s" % e, file=sys.stderr)
        return 1
    print(_summary(meta))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
