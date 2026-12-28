#!/usr/bin/env python3
"""P2-AB2b-W4a: dispatch=8 K=1 B box8 full 8-row probe (offline only).

W4a reuses the exact P2-AB2b-W2 128-word ELF byte-for-byte (same geometry,
same windows, same f00/f10, same 5 semantic plan lines, K=1); only dispatch
2 -> 8, the plan header/marker and the expected oracle (all 8 C rows,
16384 B) change.  The W4a plan is the distinct exact-SHA contract
``tma_probe_ab2b_w4a_f32_plan`` (template contract ``tma_probe_ab2b_w4a_f32``);
the shared ELF SHA stays mapped uniquely to the W2 template contract and
the plan SHA + marker select W4a.

Input is byte-identical to W3 (32768 B nonlinear sentinel); expected is the
new H1 8-row oracle: row d lane0 = 2**(d+1), lane1 = 2**(d+1)*(d+2), all
other lanes +0.0f.  Device NOT RUN.  ``--emit`` writes the gitignored
artifacts deterministically; ``--check`` validates a fresh build and runs
xmnpu_guard.py strictly.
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
import xmnpu_p2_tma_probe_w3 as W3  # noqa: E402

W4A_DIR_DEFAULT = os.path.join("artifacts", "xmnpu", "p2gemm_static",
                               "ab2b_w4a")
W4A_PROBE = "P2-AB2b-W4a"
W4A_STAGE = "P2-AB2b-W4a"
W4A_TEMPLATE = "tma_probe_ab2b_w4a_f32"
W4A_CONTRACT_NAME = "tma_probe_ab2b_w4a_f32_plan"
W4A_MARKER = "P2-AB2b-W4a"
W4A_KERNEL = W2.W2_KERNEL
W4A_MODULE = W2.W2_MODULE
W4A_STEM = "tma_ab2b_w4a_d8k1n512"

# The W4a ELF is the W2 ELF byte-for-byte; the SHA is pinned once and shared.
W4A_ELF_SHA256 = W2.W2_ELF_SHA256
# Input is byte-identical to W3.
W4A_INPUT_SHA256 = (
    "379fd6984b1cd456082b03f483d5bb79c3cc880b9c11b74d3187ccb4de8db27c")
# Frozen by this generator on 2026-12-29 (plan text is W4a-specific).
W4A_PLAN_SHA256 = (
    "c1a9897517c63a294377ad9fcf6ebb851a519d9256f87840a5c61a425f46dfb9")
# Frozen by this generator on 2026-12-29 (expected is new for W4a).
W4A_EXPECTED_SHA256 = (
    "66878cb4fcf7f42de1a594bf66d2b97fc77cc1bd937b3c1c59b07b232c3c44f2")


class ProbeW4AError(Exception):
    """AB2b-W4a recipe or artifact error."""


# ---------------------------------------------------------------------------
# Geometry / layout (identical to W2/W3; only dispatch differs)
# ---------------------------------------------------------------------------

W4A_WIDTH = W2.W2_WIDTH
W4A_K = W2.W2_K
W4A_ROWS = W2.W2_ROWS
W4A_A_BOX_ROWS = W2.W2_A_BOX_ROWS
W4A_A_TENSOR_ROWS = W2.W2_A_TENSOR_ROWS
W4A_B_BOX_ROWS = W2.W2_B_BOX_ROWS
W4A_B_TENSOR_ROWS = W2.W2_B_TENSOR_ROWS
W4A_C_BOX_ROWS = W2.W2_C_BOX_ROWS
W4A_C_TENSOR_ROWS = W2.W2_C_TENSOR_ROWS
W4A_ROW_BYTES = W2.W2_ROW_BYTES
W4A_A_WINDOW_START = W2.W2_A_WINDOW_START
W4A_A_WINDOW_END = W2.W2_A_WINDOW_END
W4A_B_WINDOW_START = W2.W2_B_WINDOW_START
W4A_B_WINDOW_END = W2.W2_B_WINDOW_END
W4A_C_WINDOW_START = W2.W2_C_WINDOW_START
W4A_C_WINDOW_END = W2.W2_C_WINDOW_END
W4A_SHARED = W2.W2_SHARED
W4A_DISPATCH = 8
W4A_BLOCK = W2.W2_BLOCK
W4A_TRAVERSAL = W2.W2_TRAVERSAL
W4A_A_BYTES = W2.W2_A_BYTES
W4A_B_BYTES = W2.W2_B_BYTES
W4A_C_BYTES = W2.W2_C_BYTES
W4A_INPUT_BYTES = W2.W2_INPUT_BYTES
W4A_EXPECTED_BYTES = W4A_ROWS * W4A_ROW_BYTES      # 16384 B (all 8 rows)
W4A_COMPARE_BYTES = W4A_EXPECTED_BYTES
W4A_VALID_OUTPUT_BYTES = W4A_EXPECTED_BYTES
W4A_OUTPUT_BYTES = W2.W2_OUTPUT_BYTES               # 16384 B
W4A_B_SUBBUF_OFFSET = W2.W2_B_SUBBUF_OFFSET
W4A_TMA_GEOMETRY = dict(W2.W2_TMA_GEOMETRY)
W4A_PLAN_ARGS = W2.W2_PLAN_ARGS
W4A_LAUNCH = ("block=%d dispatch=%d traversal=%d shared=0x%x"
              % (W4A_BLOCK, W4A_DISPATCH, W4A_TRAVERSAL, W4A_SHARED))
W4A_PLAN_BUFFER_LINES = W2.W2_PLAN_BUFFER_LINES
W4A_PREFIX_WORDS_COUNT = W2.W2_PREFIX_WORDS_COUNT
W4A_BODY_WORDS_COUNT = W2.W2_BODY_WORDS_COUNT
W4A_SUFFIX_WORDS_COUNT = W2.W2_SUFFIX_WORDS_COUNT
W4A_TOTAL_WORDS = W2.W2_TOTAL_WORDS
W4A_PAD_WORDS_COUNT = W2.W2_PAD_WORDS_COUNT
W4A_BODY_START = W2.W2_BODY_START
W4A_SUFFIX_START = W2.W2_SUFFIX_START
W4A_PAD_START = W2.W2_PAD_START

W4A_BODY_WORDS = W2.W2_BODY_WORDS
W4A_D44_POSITIONS = W2.W2_D44_POSITIONS
W4A_D4C_POSITIONS = W2.W2_D4C_POSITIONS
W4A_A00_POSITIONS = W2.W2_A00_POSITIONS
W4A_A20_POSITIONS = W2.W2_A20_POSITIONS
W4A_T9_POSITIONS = W2.W2_T9_POSITIONS
W4A_T2_POSITIONS = W2.W2_T2_POSITIONS
W4A_D60_POSITIONS = W2.W2_D60_POSITIONS
W4A_D60_COUNT = W2.W2_D60_COUNT
W4A_KEY_WORDS = dict(W2.W2_KEY_WORDS)
W4A_W_B_WINDOW = W2.W2_W_B_WINDOW
W4A_W_C_WINDOW = W2.W2_W_C_WINDOW
W4A_W_A_F00 = W2.W2_W_A_F00
W4A_W_B_F00 = W2.W2_W_B_F00
W4A_W_C_F10 = W2.W2_W_C_F10

W4A_COMMENT_LINES = (
    "# xmnpu P2-AB2b-W4a 3-descriptor M=8 K=1 N=512 f32 dispatch=8 nonlinear "
    "sentinel probe (device_verified=false)",
    "# reuses the W2 128-word ELF byte-for-byte; the W4a plan is the distinct "
    "contract (same A/B/C geometry, only dispatch=8 differs)",
    "# A box1/tensor8 f00=0x1b010 window [0x0000,0x0800); B box8/tensor8 "
    "f00=0x10 window [0x8000,0xC000); C box1/tensor8 f10=0x1006 window "
    "[0x4000,0x4800)",
    "# K=1 single-round body 128 words; dispatch=8; all 8 C rows "
    "(out[0:16384]) compared byte-for-byte",
    "# device NOT RUN; single-window only after lead approval; sentinel and "
    "result matrix in notes/xmnpu-p2-ab2b-w4a.md",
)

# ---------------------------------------------------------------------------
# Nonlinear, collision-free row sentinels (identical to W3)
# ---------------------------------------------------------------------------

W4A_A_ROW_LANE0_VALUES = W3.W3_A_ROW_LANE0_VALUES
W4A_B_LANE0 = W3.W3_B_LANE0
W4A_B_LANE1_VALUES = W3.W3_B_LANE1_VALUES
W4A_INPUT_SEED = None

# H1 baseline for every row d=0..7:
#   x lane0 = 2**(d+1), lane1 = 2**(d+1)*(d+2), all other lanes +0.0f
W4A_ROW_LANE_PAIRS = tuple(
    (float(2 ** (d + 1)), float(2 ** (d + 1) * (d + 2)))
    for d in range(8))
W4A_ROW_EXPECTED_LANE0 = tuple(p[0] for p in W4A_ROW_LANE_PAIRS)
W4A_ROW_EXPECTED_LANE1 = tuple(p[1] for p in W4A_ROW_LANE_PAIRS)

W4A_UNDEFINED_ROWS = ()

W4A_CLASSIFICATIONS = (
    "h1_exact",
    "row_mismatch",
    "garbage_or_nan",
    "zero_row",
    "missing_row",
    "short_output",
    "oob_hang",
)

# Observed per-row (L=lane0=A_used, R=lane1/lane0=B_used lane1) ->
# classification.  H1 expects row d -> (2**(d+1), d+2).
W4A_ROW_PAIR_MAP = {
    (float(2 ** (d + 1)), float(d + 2)): "h1_row_%d" % d
    for d in range(8)
}

W4A_RESULT_MATRIX = (
    {"observation": "all 8 rows byte-identical to H1 expected "
                    "(row d: L=2**(d+1), R=d+2; d=7=(256,2304))",
     "classification": "h1_exact",
     "interpretation": "H1 confirmed at dispatch=8: block d uses A row d, "
                       "B row d, writes C row d; d=7 does not fault",
     "next": "single-node dispatch=8 K=1 is structurally validated; W4b "
             "may investigate K=8"},
    {"observation": "row d lane0 != 2**(d+1) (or row missing/short)",
     "classification": "row_mismatch",
     "interpretation": "A offset != d or C write skipped for some block",
     "next": "fail-stop; offline triage, no retry"},
    {"observation": "row d R=lane1/lane0 != d+2",
     "classification": "row_mismatch",
     "interpretation": "B offset != d for some block",
     "next": "fail-stop; offline triage, no retry"},
    {"observation": "rows 1..7 all zero while row0 holds block7 value",
     "classification": "zero_row",
     "interpretation": "C not offset per block (all blocks write C row0)",
     "next": "fail-stop; conflicts with AB2a/W3, no retry"},
    {"observation": "NaN / inf / garbage lane values",
     "classification": "garbage_or_nan",
     "interpretation": "OOB or illegal read (P1 row 7..14 is 14336 B OOB)",
     "next": "fail-stop; write FROZEN, resolve offline"},
    {"observation": "hang / timeout / runner failure / insufficient output",
     "classification": "oob_hang",
     "interpretation": "hardware does not tolerate offset/OOB at dispatch=8",
     "next": "stop, write FROZEN, no retry, prepare W4b"},
)


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def elf_name_for_sha(elf_sha: str) -> str:
    return "probe_%s_%s.elf" % (W4A_KERNEL, elf_sha[:10])


# ---------------------------------------------------------------------------
# Geometry / kernel checks
# ---------------------------------------------------------------------------

def check_probe_w4a_geometry() -> list[str]:
    """W4a geometry is the W2/W3 geometry; only dispatch differs (8)."""
    issues: list[str] = []
    issues.extend("W2 geometry: " + x for x in W2.check_probe_w2_geometry())
    if W4A_K != 1 or W4A_DISPATCH != 8 or W4A_BLOCK != 512:
        issues.append("W4a K/dispatch/block must be 1/8/512")
    if W4A_B_BOX_ROWS != 8 or W4A_B_TENSOR_ROWS != 8:
        issues.append("W4a B box/tensor rows must be 8/8")
    if W4A_B_WINDOW_START != 0x8000 or W4A_B_WINDOW_END != 0xC000:
        issues.append("W4a B window must be [0x8000,0xC000)")
    if W4A_A_WINDOW_END > W4A_C_WINDOW_START:
        issues.append("W4a A/C windows overlap")
    if W4A_C_WINDOW_END > W4A_B_WINDOW_START:
        issues.append("W4a C/B windows overlap")
    if W4A_B_WINDOW_END >= W4A_SHARED:
        issues.append("W4a B window reaches shared")
    if W4A_INPUT_BYTES != 32768 or W4A_EXPECTED_BYTES != 16384:
        issues.append("W4a input/expected byte sizes")
    if W4A_OUTPUT_BYTES != 16384:
        issues.append("W4a full output must be 16384 B")
    if W4A_ELF_SHA256 != W2.W2_ELF_SHA256:
        issues.append("W4a must reuse the exact W2 ELF SHA")
    if len(W4A_A_ROW_LANE0_VALUES) != 8 or \
            len(set(W4A_A_ROW_LANE0_VALUES)) != 8:
        issues.append("W4a A sentinel rows must be 8 distinct values")
    if len(W4A_B_LANE1_VALUES) != 8 or \
            len(set(W4A_B_LANE1_VALUES)) != 8:
        issues.append("W4a B sentinel lane1 values must be distinct")
    if len(W4A_ROW_PAIR_MAP) != 8:
        issues.append("W4a row pair map must cover all 8 rows")
    for d in range(8):
        if W4A_ROW_PAIR_MAP.get((float(2 ** (d + 1)), float(d + 2))) \
                != "h1_row_%d" % d:
            issues.append("W4a H1 row %d classification mapping broken" % d)
    if W4A_UNDEFINED_ROWS:
        issues.append("W4a must compare all 8 rows (no undefined rows)")
    if W4A_LAUNCH != "block=512 dispatch=8 traversal=0 shared=0x20000":
        issues.append("W4a launch line mismatch")
    return issues


def check_probe_w4a_words(words) -> list[str]:
    """The W4a kernel is the exact W2 128-word kernel."""
    issues = list(W2.check_probe_w2_words(words))
    if len(words) != W4A_TOTAL_WORDS:
        issues.append("W4a word count %d != %d"
                      % (len(words), W4A_TOTAL_WORDS))
    return issues


def build_probe_w4a_elf() -> tuple[bytes, list[int]]:
    elfb, words = W2.build_probe_w2_elf()
    sha = _sha(elfb)
    if sha != W4A_ELF_SHA256:
        raise ProbeW4AError("W4a reused ELF sha256 %s != pinned W2 %s"
                            % (sha, W4A_ELF_SHA256))
    if len(words) != W4A_TOTAL_WORDS:
        raise ProbeW4AError("W4a word count %d != %d"
                            % (len(words), W4A_TOTAL_WORDS))
    return elfb, words


# ---------------------------------------------------------------------------
# Input / oracle
# ---------------------------------------------------------------------------

def make_probe_w4a_input() -> bytes:
    """32768 B input, byte-identical to W3: A(8x512 f32) || B(8x512 f32)."""
    raw = W3.make_probe_w3_input()
    sha = _sha(raw)
    if sha != W4A_INPUT_SHA256:
        raise ProbeW4AError("W4a input sha256 %s != pinned W3 %s"
                            % (sha, W4A_INPUT_SHA256))
    return raw


def unpack_probe_w4a(x) -> tuple[np.ndarray, np.ndarray]:
    if isinstance(x, np.ndarray):
        raw = x.tobytes()
    else:
        raw = bytes(x)
    if len(raw) != W4A_INPUT_BYTES:
        raise ProbeW4AError("input length %d != %d"
                            % (len(raw), W4A_INPUT_BYTES))
    a = np.frombuffer(raw, dtype="<f4", count=W4A_ROWS * W4A_WIDTH,
                      offset=0).reshape(W4A_ROWS, W4A_WIDTH)
    b = np.frombuffer(raw, dtype="<f4", count=W4A_ROWS * W4A_WIDTH,
                      offset=W4A_A_BYTES).reshape(W4A_ROWS, W4A_WIDTH)
    return a.astype(np.float32, copy=True), b.astype(np.float32, copy=True)


def simulate_probe_w4a(x) -> np.ndarray:
    """CPU H1 oracle for all 8 C rows (4096 f32, 16384 B).

    H1 baseline: for d in 0..7: C[d,i] = rn_f32(+0.0f + rn_f32(A[d,0] *
    B[d,i])); two separate f32 roundings (MUL then ADD, no FMA).
    """
    a, b = unpack_probe_w4a(x)
    rows = []
    for d in range(8):
        prod = np.multiply(np.float32(a[d, 0]), b[d], dtype=np.float32)
        acc = np.add(np.float32(0.0), prod, dtype=np.float32)
        rows.append(acc)
    return np.concatenate(rows).astype(np.float32)


def simulate_probe_w4a_candidate_row(x, a_row: int, b_row: int) -> np.ndarray:
    """Diagnostic C row if a block used A[a_row] and B[b_row]."""
    a, b = unpack_probe_w4a(x)
    prod = np.multiply(np.float32(a[a_row, 0]), b[b_row], dtype=np.float32)
    return np.add(np.float32(0.0), prod, dtype=np.float32)


# ---------------------------------------------------------------------------
# Plan
# ---------------------------------------------------------------------------

def gen_probe_w4a_plan(elf_name: str) -> str:
    args = " ".join("arg=" + a for a in W4A_PLAN_ARGS)
    return "\n".join([
        *W4A_COMMENT_LINES,
        *W4A_PLAN_BUFFER_LINES,
        "node n0 %s %s %s %s" % (elf_name, W4A_KERNEL, args, W4A_LAUNCH),
    ]) + "\n"


def check_probe_w4a_plan(plan: str, elf_name: str | None = None) -> list[str]:
    """Exact-recipe W4a plan check; the reviewed plan SHA is pinned in meta."""
    issues: list[str] = []
    if elf_name is None:
        m = re.search(r"node n0 (\S+) %s " % re.escape(W4A_KERNEL), plan)
        if not m:
            return ["plan has no node line for kernel %s" % W4A_KERNEL]
        expected = gen_probe_w4a_plan(m.group(1))
    else:
        expected = gen_probe_w4a_plan(elf_name)
    if W4A_MARKER not in plan:
        issues.append("plan missing W4a marker %s" % W4A_MARKER)
    for bad_marker in ("P2-AB2b-W2", "P2-AB2b-W3", "P2-AB2b-B8",
                       "P2-TMA-Probe-A"):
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

def _probe_w4a_geometry_fields() -> dict[str, Any]:
    geo = dict(W2._probe_w2_geometry_fields())
    assertions = dict(geo["assertions"])
    assertions.pop("dispatch_2", None)
    assertions["dispatch_8"] = W4A_DISPATCH == 8
    geo["assertions"] = assertions
    geo["dispatch"] = W4A_DISPATCH
    geo["K"] = W4A_K
    geo["note"] = ("W4a geometry/windows/f00/f10 are identical to W2/W3; "
                   "only dispatch=8 differs")
    return geo


def _probe_w4a_plan_fields() -> dict[str, Any]:
    plan = dict(W2._probe_w2_plan_fields())
    plan["dispatch"] = W4A_DISPATCH
    plan["launch"] = W4A_LAUNCH
    return plan


def _probe_w4a_meta(elfb: bytes, xb: bytes, yb: bytes, plan: str,
                    words: list[int]) -> dict[str, Any]:
    elf_sha = _sha(elfb)
    plan_sha = _sha(plan.encode())
    return {
        "probe": W4A_PROBE,
        "stage": W4A_STAGE,
        "template": W4A_TEMPLATE,
        "contract_name": W4A_CONTRACT_NAME,
        "device_verified": False,
        "elf_name": elf_name_for_sha(elf_sha),
        "kernel": W4A_KERNEL,
        "module": W4A_MODULE,
        "sha256": elf_sha,
        "plan_name": W4A_STEM + ".xkg",
        "plan_sha256": plan_sha,
        "input_name": W4A_STEM + ".input.bin",
        "input_sha256": _sha(xb),
        "input_bytes": len(xb),
        "expected_name": W4A_STEM + ".expected.bin",
        "expected_sha256": _sha(yb),
        "expected_bytes": len(yb),
        "compare_bytes": W4A_COMPARE_BYTES,
        "compare_range": "out[0:16384]",
        "valid_output_bytes": W4A_VALID_OUTPUT_BYTES,
        "output_bytes": W4A_OUTPUT_BYTES,
        "undefined_rows": list(W4A_UNDEFINED_ROWS),
        "words": len(words),
        "word_bytes": len(words) * 8,
        "reuses": {
            "elf": "P2-AB2b-W2",
            "elf_sha256": W2.W2_ELF_SHA256,
            "elf_bytes": len(elfb),
            "identical_bytes": bool(_sha(elfb) == W2.W2_ELF_SHA256),
            "input": "P2-AB2b-W3",
            "input_sha256": W4A_INPUT_SHA256,
            "input_identical_bytes": bool(_sha(xb) == W4A_INPUT_SHA256),
            "kernel_words": len(words),
        },
        "geometry": _probe_w4a_geometry_fields(),
        "window_change": {
            "B_stock_start": "0x%04x" % W2.W2_STOCK_B_WINDOW_START,
            "B_new_start": "0x%04x" % W4A_B_WINDOW_START,
            "B_window_word": "0x%016x" % W4A_W_B_WINDOW,
            "A_f00_unchanged": "0x%016x" % W4A_W_A_F00,
            "B_f00_unchanged": "0x%016x" % W4A_W_B_F00,
            "C_window_unchanged": "0x%016x" % W4A_W_C_WINDOW,
            "C_f10_unchanged": "0x%016x" % W4A_W_C_F10,
        },
        "plan": _probe_w4a_plan_fields(),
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
            "H1 baseline at dispatch=8: for d in 0..7: C[d,i] = rn_f32(+0.0f "
            "+ rn_f32(A[d,0]*B[d,i])); MUL then ADD (two roundings, no FMA); "
            "K=1 single round; A[d,0]=2**(d+1), B[r,0]=1.0, B[r,1]=r+2; all "
            "8 C rows defined/compared (out[0:16384]); lane0 reads out A_used "
            "row, lane1/lane0 reads out B_used row+2; classification set = %s"
            % ", ".join(W4A_CLASSIFICATIONS)),
        "oracle": (
            "H1: for d in 0..7 acc=+0.0f; prod=rn_f32(A[d,0]*B[d,i]); "
            "acc=rn_f32(acc+prod); expected = concat(C row0..row7) 4096 f32 "
            "little-endian (16384 B); row d = [2**(d+1), 2**(d+1)*(d+2), "
            "0...], d=7=(256,2304); no FMA, no f64 accumulation"),
        "input_seed": W4A_INPUT_SEED,
        "input_layout": {
            "A": "bytes [0,16384) = 8x512 f32; A[d,0]=2**(d+1) "
                 "(d=0..7 -> 2,4,8,16,32,64,128,256); all other A entries "
                 "+0.0f",
            "B": "bytes [16384,32768) = 8x512 f32; B[r,0]=1.0 and "
                 "B[r,1]=r+2 (r=0..7 -> 2..9); all other B entries +0.0f",
        },
        "sentinel": {
            "A_row_lane0": list(W4A_A_ROW_LANE0_VALUES),
            "B_row_lane0": W4A_B_LANE0,
            "B_row_lane1": list(W4A_B_LANE1_VALUES),
            "nonlinear": True,
            "collision_free": True,
        },
        "expected_rows": [
            {"row": d, "lane0": W4A_ROW_EXPECTED_LANE0[d],
             "lane1": W4A_ROW_EXPECTED_LANE1[d],
             "L": W4A_ROW_EXPECTED_LANE0[d], "R": d + 2}
            for d in range(8)
        ],
        "classification": list(W4A_CLASSIFICATIONS),
        "row_pair_map": [
            {"row": d, "L": W4A_ROW_LANE_PAIRS[d][0],
             "R": W4A_ROW_LANE_PAIRS[d][1] / W4A_ROW_LANE_PAIRS[d][0],
             "classification": "h1_row_%d" % d}
            for d in range(8)
        ],
        "result_matrix": [dict(m) for m in W4A_RESULT_MATRIX],
        "guard": {
            "status": "registered_exact_plan",
            "contract": W4A_CONTRACT_NAME,
            "marker": W4A_MARKER,
            "plan_sha256": plan_sha,
            "elf_sha256": elf_sha,
        },
        "contract_uniqueness": {
            "elf_sha_to_template_contract": {
                W2.W2_ELF_SHA256: W2.W2_TEMPLATE,
            },
            "plan_sha_to_plan_contract": {
                plan_sha: W4A_CONTRACT_NAME,
            },
            "w4a_template_contract": W4A_TEMPLATE,
            "w4a_marker": W4A_MARKER,
            "note": "shared ELF SHA maps uniquely to the W2 template "
                    "contract; W4a is selected by exact plan SHA + marker "
                    "and has its own non-waivable PLAN_AB2B_W4A_* checks",
        },
        "deviations_from_design": [
            "W4a plan header comments and marker P2-AB2b-W4a are newly "
            "authored; the 5 semantic lines (except dispatch=8 in the launch "
            "line) and the ELF are byte-identical to W2, so W4a is "
            "identified by plan SHA + marker (the shared ELF SHA stays "
            "mapped to the W2 template contract)",
            "the plan text refers to 'the W2 128-word ELF' without writing "
            "the W2 marker string, so the guard's W2 marker rule cannot "
            "trigger on a W4a plan",
            "input is byte-identical to W3; expected is newly computed for "
            "all 8 H1 rows (16384 B, compared in full)",
        ],
        "risks": [
            "P1 (TMA start row = block d): block d reads B rows d..d+7; at "
            "d=7 rows 8..14 are 7 rows = 14336 B beyond the 8-row B tensor "
            "and buffer (W3 only proved one row = 2048 B OOB at d=1)",
            "if dispatch offsets B by d*box_rows, block7 reads 14336 B OOB "
            "and may produce 0/NaN/garbage or fault/hang; kernel K=1 reads "
            "only window row 0, descriptors declare tensor 8 rows (clamp "
            "expected) but this is unverified hardware behavior",
            "any NaN/garbage/zero/missing row, row7 anomaly or (L,R) outside "
            "the H1 table is fail-stop FROZEN, never partial PASS",
            "no device execution in this offline phase; a single window "
            "requires separate lead approval and the locked runner SHA gate",
        ],
    }


def probe_w4a_check_contract_meta(meta: dict) -> list[str]:
    issues: list[str] = []

    def need(cond: bool, msg: str) -> None:
        if not cond:
            issues.append(msg)

    need(meta.get("probe") == W4A_PROBE, "probe field")
    need(meta.get("stage") == W4A_STAGE, "stage field")
    need(meta.get("template") == W4A_TEMPLATE, "template field")
    need(meta.get("contract_name") == W4A_CONTRACT_NAME, "contract_name")
    need(meta.get("device_verified") is False, "device_verified must be false")
    need(meta.get("kernel") == W4A_KERNEL, "kernel name")
    need(meta.get("words") == W4A_TOTAL_WORDS, "word count != 128")
    need(meta.get("word_bytes") == W4A_TOTAL_WORDS * 8, "word bytes")
    need(meta.get("sha256") == W4A_ELF_SHA256, "ELF sha mismatch")
    need(meta.get("plan_sha256") == W4A_PLAN_SHA256, "plan sha mismatch")
    need(meta.get("input_sha256") == W4A_INPUT_SHA256,
         "input sha must match W3")
    need(meta.get("expected_sha256") == W4A_EXPECTED_SHA256,
         "expected sha mismatch")
    need(meta.get("input_bytes") == W4A_INPUT_BYTES, "input bytes")
    need(meta.get("expected_bytes") == W4A_EXPECTED_BYTES, "expected bytes")
    need(meta.get("compare_bytes") == W4A_COMPARE_BYTES, "compare bytes")
    need(meta.get("compare_range") == "out[0:16384]", "compare range")
    need(meta.get("valid_output_bytes") == W4A_VALID_OUTPUT_BYTES,
         "valid output bytes")
    need(meta.get("output_bytes") == W4A_OUTPUT_BYTES, "output bytes")
    need(meta.get("input_seed") is None, "input seed must be null (no RNG)")
    need(meta.get("undefined_rows") == [], "undefined rows must be empty")
    need(meta.get("reuses", {}).get("elf_sha256") == W2.W2_ELF_SHA256,
         "reused ELF sha")
    need(meta.get("reuses", {}).get("identical_bytes") is True,
         "reused ELF must be byte-identical")
    need(meta.get("reuses", {}).get("input_sha256") == W4A_INPUT_SHA256,
         "reused input sha")
    need(meta.get("reuses", {}).get("input_identical_bytes") is True,
         "reused input must be byte-identical to W3")
    need(meta.get("classification") == list(W4A_CLASSIFICATIONS),
         "classification set")
    need(meta.get("sentinel", {}).get("A_row_lane0")
         == list(W4A_A_ROW_LANE0_VALUES), "A sentinel values")
    need(meta.get("sentinel", {}).get("B_row_lane1")
         == list(W4A_B_LANE1_VALUES), "B sentinel values")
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
    need(geo.get("dispatch") == 8, "geometry dispatch")
    need(geo.get("K") == 1, "geometry K")
    for key in ("B_end_below_shared", "windows_pairwise_disjoint",
                "A_below_C_below_B", "A_C_windows_unchanged",
                "B_box_0x4000", "B_window_0x8000", "dispatch_8",
                "K_1_single_round"):
        need(geo.get("assertions", {}).get(key) is True,
             "geometry assertion %s" % key)
    pw = meta.get("plan", {})
    need(pw.get("dispatch") == 8, "parse dispatch")
    need(pw.get("block") == 512, "parse block")
    need(pw.get("shared") == "0x20000", "parse shared")
    need(pw.get("traversal") == 0, "parse traversal")
    need(pw.get("launch") == W4A_LAUNCH, "parse launch")
    for key in ("a", "b", "c"):
        need(pw.get("geometry", {}).get(key) == W4A_TMA_GEOMETRY[key],
             "plan geometry %s" % key)
    wb = meta.get("word_binding", {})
    need(wb.get("word_count") == W4A_TOTAL_WORDS, "word_binding count")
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
    need(uniq.get("w4a_template_contract") == W4A_TEMPLATE,
         "contract uniqueness W4a template")
    need(uniq.get("w4a_marker") == W4A_MARKER,
         "contract uniqueness marker")
    need((uniq.get("elf_sha_to_template_contract") or {}).get(
        W2.W2_ELF_SHA256) == W2.W2_TEMPLATE,
        "ELF SHA must map uniquely to the W2 template contract")
    need((uniq.get("plan_sha_to_plan_contract") or {}).get(
        meta.get("plan_sha256")) == W4A_CONTRACT_NAME,
        "W4a plan SHA must map uniquely to W4a plan")
    need(W4A_PLAN_SHA256 != W2.W2_PLAN_SHA256,
         "W4a plan SHA must differ from W2 plan SHA")
    need(W4A_PLAN_SHA256 != W3.W3_PLAN_SHA256,
         "W4a plan SHA must differ from W3 plan SHA")
    exp = meta.get("expected_rows", [])
    need(len(exp) == 8, "expected rows count")
    for d, row in enumerate(exp):
        need(row.get("row") == d, "expected row index %d" % d)
        need(row.get("lane0") == W4A_ROW_EXPECTED_LANE0[d],
             "expected row %d lane0" % d)
        need(row.get("lane1") == W4A_ROW_EXPECTED_LANE1[d],
             "expected row %d lane1" % d)
    return issues


def probe_w4a_contract(meta: dict) -> dict[str, Any]:
    return {
        "name": W4A_CONTRACT_NAME,
        "template": W4A_TEMPLATE,
        "probe": W4A_PROBE,
        "device_verified": False,
        "validator": "tools/xmnpu_guard.py plan --summary --elf-root",
        "elf_sha256": W4A_ELF_SHA256,
        "reuses_elf_of": W2.W2_CONTRACT_NAME,
        "reuses_input_of": W3.W3_CONTRACT_NAME,
        "plan_sha256": W4A_PLAN_SHA256,
        "marker": W4A_MARKER,
        "input_seed": W4A_INPUT_SEED,
        "input_bytes": W4A_INPUT_BYTES,
        "expected_bytes": W4A_EXPECTED_BYTES,
        "compare_bytes": W4A_COMPARE_BYTES,
        "compare_range": "out[0:16384]",
        "valid_output_bytes": W4A_VALID_OUTPUT_BYTES,
        "output_bytes": W4A_OUTPUT_BYTES,
        "undefined_rows": list(W4A_UNDEFINED_ROWS),
        "row_pair_map": meta.get("row_pair_map"),
        "word_count": W4A_TOTAL_WORDS,
        "word_bytes": W4A_TOTAL_WORDS * 8,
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


def build_probe_w4a_variant() -> tuple[bytes, bytes, bytes, str, dict]:
    elfb, words = build_probe_w4a_elf()
    elf_sha = _sha(elfb)
    if elf_sha != W4A_ELF_SHA256:
        raise ProbeW4AError("W4a ELF sha256 %s != pinned %s"
                            % (elf_sha, W4A_ELF_SHA256))
    if len(words) != W4A_TOTAL_WORDS:
        raise ProbeW4AError("W4a word count %d != %d"
                            % (len(words), W4A_TOTAL_WORDS))
    word_issues = check_probe_w4a_words(words)
    if word_issues:
        raise ProbeW4AError("W4a word check failed: "
                            + "; ".join(word_issues))
    geo_issues = check_probe_w4a_geometry()
    if geo_issues:
        raise ProbeW4AError("W4a geometry check failed: "
                            + "; ".join(geo_issues))
    xb = make_probe_w4a_input()
    yb = simulate_probe_w4a(xb).astype("<f4").tobytes()
    if len(yb) != W4A_EXPECTED_BYTES:
        raise ProbeW4AError("expected bytes %d != %d"
                            % (len(yb), W4A_EXPECTED_BYTES))
    if _sha(yb) != W4A_EXPECTED_SHA256:
        raise ProbeW4AError("W4a expected sha256 %s != pinned %s"
                            % (_sha(yb), W4A_EXPECTED_SHA256))
    for d in range(8):
        off = d * W4A_ROW_BYTES
        lane0, lane1 = struct.unpack("<2f", yb[off:off + 8])
        if (lane0 != W4A_ROW_EXPECTED_LANE0[d]
                or lane1 != W4A_ROW_EXPECTED_LANE1[d]):
            raise ProbeW4AError(
                "W4a oracle row %d lanes (%r,%r) != H1"
                % (d, lane0, lane1))
        if any(v != 0.0 for v in struct.unpack(
                "<%df" % (W4A_WIDTH - 2),
                yb[off + 8:off + W4A_ROW_BYTES])):
            raise ProbeW4AError("W4a oracle row %d lanes 2..511 not zero"
                                % d)
    elf_name = elf_name_for_sha(elf_sha)
    plan = gen_probe_w4a_plan(elf_name)
    plan_issues = check_probe_w4a_plan(plan, elf_name)
    if plan_issues:
        raise ProbeW4AError("W4a plan check failed: "
                            + "; ".join(plan_issues))
    plan_sha = _sha(plan.encode())
    if W4A_PLAN_SHA256.startswith("PLACEHOLDER"):
        raise ProbeW4AError("W4A_PLAN_SHA256 is not pinned yet")
    if plan_sha != W4A_PLAN_SHA256:
        raise ProbeW4AError("W4a plan sha256 %s != pinned reviewed %s"
                            % (plan_sha, W4A_PLAN_SHA256))
    meta = _probe_w4a_meta(elfb, xb, yb, plan, words)
    meta_issues = probe_w4a_check_contract_meta(meta)
    if meta_issues:
        raise ProbeW4AError("W4a meta check failed: "
                            + "; ".join(meta_issues))
    before = json.loads(json.dumps(meta))
    meta["contract"] = probe_w4a_contract(meta)
    after = json.loads(json.dumps(meta))
    if before["sha256"] != after["sha256"] or \
            before["plan_sha256"] != after["plan_sha256"]:
        raise ProbeW4AError("contract digest changed on round trip")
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


def _write_probe_w4a_files(out_dir: str, meta: dict, elfb: bytes,
                           xb: bytes, yb: bytes, plan: str) -> None:
    payloads = _artifact_payloads(meta, elfb, xb, yb, plan)
    for name, data in payloads.items():
        with open(os.path.join(out_dir, name), "wb") as fh:
            fh.write(data)


def check_probe_w4a_artifacts(out_dir: str | None = None) -> list[str]:
    out_dir = out_dir or W4A_DIR_DEFAULT
    issues: list[str] = []
    if not os.path.isdir(out_dir):
        return ["artifact directory missing: %s" % out_dir]
    try:
        elfb, xb, yb, plan, meta = build_probe_w4a_variant()
    except ProbeW4AError as e:
        return ["W4a build failed: %s" % e]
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


def emit_probe_w4a(out_dir: str | None = None) -> dict:
    out_dir = out_dir or W4A_DIR_DEFAULT
    os.makedirs(out_dir, exist_ok=True)
    elfb, xb, yb, plan, meta = build_probe_w4a_variant()
    _write_probe_w4a_files(out_dir, meta, elfb, xb, yb, plan)
    payloads = _artifact_payloads(meta, elfb, xb, yb, plan)
    names = sorted(payloads)
    lines = ["%s  %s" % (_sha(payloads[n]), n) for n in names]
    with open(os.path.join(out_dir, "SHA256SUMS"), "w") as fh:
        fh.write("\n".join(lines) + "\n")
    return meta


def load_probe_w4a_meta(out_dir: str | None = None) -> dict:
    path = os.path.join(out_dir or W4A_DIR_DEFAULT, "meta.json")
    with open(path) as fh:
        return json.load(fh)


def _summary(meta: dict) -> str:
    return (
        "AB2bW4a words=%d word_bytes=%d kernel=%s elf=%s sha256=%s plan=%s "
        "plan_sha256=%s input_sha256=%s expected_sha256=%s input_bytes=%d "
        "expected_bytes=%d compare_bytes=%d output_bytes=%d dispatch=%d "
        "B_window=[%s,%s) B_box=0x%x rows=8"
        % (meta["words"], meta["word_bytes"], meta["kernel"],
           meta["elf_name"], meta["sha256"], meta["plan_name"],
           meta["plan_sha256"], meta["input_sha256"],
           meta["expected_sha256"], meta["input_bytes"],
           meta["expected_bytes"], meta["compare_bytes"],
           meta["output_bytes"], meta["plan"]["dispatch"],
           meta["geometry"]["B"]["window_start"],
           meta["geometry"]["B"]["window_end"],
           meta["geometry"]["B"]["box_bytes"]))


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
        description="P2-AB2b-W4a: dispatch=8 K=1 B box8 8-row probe on the "
                    "reused W2 128-word ELF (offline, device NOT RUN)")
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
                    help="output directory (default: %s)" % W4A_DIR_DEFAULT)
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
            meta = emit_probe_w4a(args.out_dir)
        elif args.check:
            out_dir = args.out_dir or W4A_DIR_DEFAULT
            issues = check_probe_w4a_artifacts(out_dir)
            if issues:
                print("AB2bW4a CHECK: FAIL (%d issues)" % len(issues))
                for issue in issues:
                    print("  - " + issue)
                return 1
            meta = load_probe_w4a_meta(out_dir)
            print("AB2bW4a CHECK: OK (artifacts/recipe)")
            rc, guard_out = _run_guard(out_dir, meta)
            if guard_out:
                print(guard_out, end="" if guard_out.endswith("\n") else "\n")
            ok = (rc == 0
                  and re.search(r"PASS \(strict=True errors=0\b",
                                guard_out) is not None)
            if not ok:
                print("AB2bW4a GUARD: FAIL (strict precheck)")
                return 1
            rc_neg, neg_out = _run_guard(out_dir, meta, no_waiver=True)
            neg_ok = (rc_neg != 0
                      and re.search(r"FAIL \(strict=True errors=11\b",
                                    neg_out) is not None)
            if neg_out:
                print(neg_out, end="" if neg_out.endswith("\n") else "\n")
            if not neg_ok:
                print("AB2bW4a GUARD: FAIL (--no-waiver negative != 11)")
                return 1
            print("AB2bW4a GUARD: PASS (strict precheck; --no-waiver "
                  "negative=11 FAIL; contract=%s)" % W4A_CONTRACT_NAME)
        elif args.dry_run:
            _, _, _, _, meta = build_probe_w4a_variant()
            print("AB2bW4a DRY-RUN: OK (built in memory; no files written, "
                  "no adb)")
        elif args.list:
            meta = load_probe_w4a_meta(args.out_dir)
        else:
            _, _, _, _, meta = build_probe_w4a_variant()
    except (ProbeW4AError, OSError, ValueError) as e:
        print("AB2bW4a ERROR: %s" % e, file=sys.stderr)
        return 1
    print(_summary(meta))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
