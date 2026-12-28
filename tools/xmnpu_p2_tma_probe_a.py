#!/usr/bin/env python3
"""P2-TMA-Probe-A: single-block 3-descriptor B box rows=2 f32 offline probe.

Candidate A of notes/xmnpu-p2-tma-probe-design.md, resolved against the real
kernel sources.  It reuses the *exact* already reviewed AB2a ELF
``probe_ProbeGemmAb2aM8K1N512F32_7cca64e1d8.elf`` byte-for-byte (kernel body
= A scalar * B vector + 0, T=9/T=2/MUL/ADD, no FMA, 128 words; stock DemoAdd
prefix/suffix, f00/f10/window words, d44@12/75 and markers 54/71 all
unchanged).  No new kernel, no new ELF and no new f00/f10/cfg/window word is
compiled here.

The only plan changes against AB2a are:
  * B TMA: ``512,1,1:512,8,1,1:512,1,1,1``
        -> ``512,2,1:512,2,1,1:512,2,1,1`` (box rows p3[1]=2, tensor rows
           p1[1]=p2[1]=2; B box bytes = 512*2*4 = 0x1000; shared B window
           [0x2000,0x3000) is strictly below the C window at 0x4000);
  * launch dispatch 8 -> 1 (block=512, traversal=0, shared=0x20000 kept).
A and C keep the exact AB2a TMA geometry (tensor 512x8, box 512x1), the
buffer/subbuf layout and the 6-arg (3 TMA + 3 u32:0) ABI.

The AB2a kernel reads only B row 0 in block 0 (B vector at shared 0x2000),
so the defined/compared output is C row 0 only (512 f32 = 2048 B).  The CPU
oracle is ``C[0,i] = rn(+0.0f + rn(A[0,0] * B[0,i]))`` with A[0,0]=1.0 and B
row0 from the fixed AB2a seed/edge pattern; B row1 is ``-2.0 * row0`` and is
loaded by the box-2 TMA but NOT consumed (its mapping is not verified).

Offline only: this module never touches the device, never runs the runner
and generates no device script.  A single device window requires separate
lead+user approval.  The new exact plan contract is registered in
tools/xmnpu_guard.py (contract ``tma_probe_a_b2_f32_plan``); the existing
AB2a ELF contract (``gemm_probe_ab2a_3desc_f32``) is unchanged.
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

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import xmnpu_elf as E
import xmnpu_p2_gemm_ab2 as AB2


class ProbeAError(Exception):
    """Probe-A recipe or artifact error."""


PROBE_A_DIR_DEFAULT = os.path.join("artifacts", "xmnpu", "p2gemm_static",
                                   "tma_probe_a")
PROBE_A_STAGE = "P2-TMA-Probe-A"
PROBE_A_PROBE = "P2-TMA-Probe-A"
PROBE_A_TEMPLATE = "tma_probe_a_b2_f32"
PROBE_A_CONTRACT_NAME = "tma_probe_a_b2_f32_plan"
PROBE_A_KERNEL = AB2.AB2_KERNEL
PROBE_A_MODULE = AB2.AB2_MODULE
PROBE_A_STEM = "tma_probe_a_b2_f32"

# Exact reused AB2a ELF (never rebuilt with different words in this module).
PROBE_A_ELF_SHA256 = (
    "7cca64e1d8b31eedfc6fdec9320315866d7d905ffd7709cbc85ccb433ef4f395")
PROBE_A_ELF_NAME = "probe_%s_%s.elf" % (PROBE_A_KERNEL,
                                       PROBE_A_ELF_SHA256[:10])
AB2A_PLAN_SHA256 = (
    "ac50c5c53aff34feed7c3c5f92c9560b72b9afae11b88ff889c349c3c87814ed")
# Exact SHA256 of the reviewed candidate-A plan (new plan SHA; the AB2a
# plan SHA above is the unchanged old plan).  build_probe_a_variant refuses
# to emit if plan text drifts from this reviewed digest.
PROBE_A_PLAN_SHA256 = (
    "7b4dcc324e657aa61a760b04afe61375c4d9b7c3e5f77ba6b0ce3c481fbe5c53")

# Geometry / bytes.
PROBE_A_WIDTH = 512
PROBE_A_ELEM_BYTES = 4
PROBE_A_ROW_BYTES = PROBE_A_WIDTH * PROBE_A_ELEM_BYTES          # 0x800
PROBE_A_A_TENSOR_ROWS = 8
PROBE_A_A_BOX_ROWS = 1
PROBE_A_B_TENSOR_ROWS = 2
PROBE_A_B_BOX_ROWS = 2
PROBE_A_C_TENSOR_ROWS = 8
PROBE_A_C_BOX_ROWS = 1
PROBE_A_A_BOX_BYTES = (PROBE_A_WIDTH * PROBE_A_A_BOX_ROWS
                       * PROBE_A_ELEM_BYTES)                    # 0x800
PROBE_A_B_BOX_BYTES = (PROBE_A_WIDTH * PROBE_A_B_BOX_ROWS
                       * PROBE_A_ELEM_BYTES)                    # 0x1000
PROBE_A_C_BOX_BYTES = (PROBE_A_WIDTH * PROBE_A_C_BOX_ROWS
                       * PROBE_A_ELEM_BYTES)                    # 0x800
PROBE_A_A_WINDOW_START = 0x0000                                # AB2a A window
PROBE_A_B_WINDOW_START = 0x2000                                # AB2a B window
PROBE_A_B_WINDOW_END = PROBE_A_B_WINDOW_START + PROBE_A_B_BOX_BYTES  # 0x3000
PROBE_A_C_WINDOW_START = 0x4000                                # AB2a C window
PROBE_A_C_WINDOW_END = PROBE_A_C_WINDOW_START + PROBE_A_C_BOX_BYTES  # 0x4800

PROBE_A_A_BYTES = 16384            # A_tensor 8x512 f32 (AB2a subbuf size)
PROBE_A_B_BYTES = 16384            # B_tensor 8x512 f32 (AB2a subbuf size)
PROBE_A_C_BYTES = 16384            # C buffer (AB2a size; only row0 compared)
PROBE_A_INPUT_BYTES = PROBE_A_A_BYTES + PROBE_A_B_BYTES       # 32768
PROBE_A_EXPECTED_BYTES = PROBE_A_WIDTH * PROBE_A_ELEM_BYTES   # 2048 (C row0)
PROBE_A_COMPARE_BYTES = PROBE_A_EXPECTED_BYTES
PROBE_A_VALID_OUTPUT_BYTES = PROBE_A_EXPECTED_BYTES

PROBE_A_DISPATCH = 1
PROBE_A_BLOCK = 512
PROBE_A_SHARED = 0x20000
PROBE_A_LAUNCH = "block=512 dispatch=1 traversal=0 shared=0x20000"

PROBE_A_INPUT_SEED = AB2.AB2_INPUT_SEED          # 20261230
PROBE_A_A00 = 1.0
PROBE_A_B_ROW1_SCALE = -2.0

PROBE_A_TMA_GEOMETRY = {
    "a": "512,1,1:512,8,1,1:512,1,1,1",
    "b": "512,2,1:512,2,1,1:512,2,1,1",
    "c": "512,1,1:512,8,1,1:512,1,1,1",
}
PROBE_A_PLAN_ARGS = (
    "tma:a:3:0:" + PROBE_A_TMA_GEOMETRY["a"],
    "tma:b:3:1:" + PROBE_A_TMA_GEOMETRY["b"],
    "tma:c:3:2:" + PROBE_A_TMA_GEOMETRY["c"],
    "u32:0",
    "u32:0",
    "u32:0",
)
PROBE_A_PLAN_BUFFER_LINES = (
    "buf ab %d zero" % PROBE_A_INPUT_BYTES,
    "subbuf a ab 0 %d" % PROBE_A_A_BYTES,
    "subbuf b ab %d %d" % (PROBE_A_A_BYTES, PROBE_A_B_BYTES),
    "buf c %d zero" % PROBE_A_C_BYTES,
)
PROBE_A_MARKER = "P2-TMA-Probe-A"
PROBE_A_COMMENT_LINES = (
    "# xmnpu P2-TMA-Probe-A candidate A: 3-descriptor A/B/C, B box rows=2, "
    "single block (device_verified=false)",
    "# reuse exact AB2a ELF sha256=%s unchanged; no new kernel/ELF/f00/f10/"
    "window words" % PROBE_A_ELF_SHA256,
    "# A/C keep AB2a TMA geometry (tensor 512x8, box 512x1); only B TMA "
    "changes to %s" % PROBE_A_TMA_GEOMETRY["b"],
    "# B box bytes = 512*2*4 = 0x1000; shared B window [0x2000,0x3000) < C "
    "window 0x4000",
    "# A[0,0]=1.0, B row0 fixed seed/edges, B row1=-2*row0; oracle "
    "C[0,i]=rn(0.0f+rn(A[0,0]*B[0,i]))",
    "# launch: block=512 dispatch=1 traversal=0 shared=0x20000; compare C "
    "row0 2048 B; device NOT RUN",
)

# Key unchanged kernel words (exact AB2a ELF; all verified in check below).
# (name, index, expected word, role)
PROBE_A_KEY_WORDS = (
    ("demo_load_config", 8, 0x60209F2000002101,
     "DemoAdd load config; NOT a literal d44"),
    ("d44_12", 12, 0xD44F7F0200000026, "stock DemoAdd 3-desc d44"),
    ("A_f00", 34, 0xF00000000001B010, "A f00=0x1b010 (unchanged)"),
    ("B_window", 48, 0xD2000F0100002000,
     "B window 0x2000 (unchanged)"),
    ("B_f00", 49, 0xF000000000000010, "B f00=0x10 (unchanged)"),
    ("marker_54", 54, 0xD4C00F0600000000, "D4C/06 marker"),
    ("a00_t9", 58, 0xA000300004109000,
     "A scalar T=9 reg3 (AB2a body)"),
    ("a00_t2", 61, 0xA000200004102000,
     "B vector T=2 reg2 (stock DemoAdd)"),
    ("mul", 64, 0x60202F0000003102,
     "MUL v2=v2*v3 (AB2a body)"),
    ("add", 65, 0x60201F0100002101, "ADD v1=v1+v2 (AB2a body)"),
    ("a20", 68, 0xA200100004100000, "a20 T=0 store (AB2a body)"),
    ("marker_71", 71, 0xD4C00F0600000000, "D4C/06 marker"),
    ("d44_75", 75, 0xD44F7F0200000018, "shifted stock d44"),
    ("C_window", 97, 0xD2001F0100004000,
     "C window 0x4000 (unchanged)"),
    ("C_f10", 98, 0xF100000000001006, "C f10=0x1006 (unchanged)"),
    ("C_tail", 99, 0xD00F7F21000000F7, "shifted stock C tail"),
    ("exit", 100, 0xD400000100000000, "shifted stock exit"),
)


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _word_hex(w: int) -> str:
    return "0x%016X" % w


def _opcode(w: int) -> int:
    return (w >> 52) & 0xFFF


def _b4(w: int) -> int:
    return (w >> 32) & 0xFF


# ---------------------------------------------------------------------------
# Geometry assertions
# ---------------------------------------------------------------------------

def check_probe_a_geometry() -> list[str]:
    """Assert the byte/window geometry of candidate A."""
    issues: list[str] = []

    def chk(cond: bool, msg: str) -> None:
        if not cond:
            issues.append(msg)

    chk(PROBE_A_WIDTH == 512, "width != 512")
    chk(PROBE_A_B_BOX_ROWS == 2, "B box rows != 2")
    chk(PROBE_A_B_BOX_BYTES == 0x1000,
        "B box bytes %#x != 0x1000" % PROBE_A_B_BOX_BYTES)
    chk(PROBE_A_B_TENSOR_ROWS == PROBE_A_B_BOX_ROWS,
        "B tensor rows != B box rows")
    chk(PROBE_A_B_WINDOW_START == 0x2000,
        "B window start %#x != 0x2000" % PROBE_A_B_WINDOW_START)
    chk(PROBE_A_B_WINDOW_END == 0x3000,
        "B window end %#x != 0x3000" % PROBE_A_B_WINDOW_END)
    chk(PROBE_A_B_WINDOW_END < PROBE_A_C_WINDOW_START,
        "B window end %#x must be < C window start %#x"
        % (PROBE_A_B_WINDOW_END, PROBE_A_C_WINDOW_START))
    chk(PROBE_A_C_WINDOW_START == 0x4000,
        "C window start %#x != 0x4000" % PROBE_A_C_WINDOW_START)
    chk(PROBE_A_A_BOX_ROWS == 1 and PROBE_A_C_BOX_ROWS == 1,
        "A/C box rows must stay 1")
    chk(PROBE_A_A_BOX_BYTES == 0x800 and PROBE_A_C_BOX_BYTES == 0x800,
        "A/C box bytes must be 0x800")
    chk(PROBE_A_A_TENSOR_ROWS == 8 and PROBE_A_C_TENSOR_ROWS == 8,
        "A/C tensor rows must stay 8")
    chk(PROBE_A_A_TENSOR_ROWS >= PROBE_A_A_BOX_ROWS
        and PROBE_A_B_TENSOR_ROWS >= PROBE_A_B_BOX_ROWS
        and PROBE_A_C_TENSOR_ROWS >= PROBE_A_C_BOX_ROWS,
        "tensor rows must cover box rows")
    chk(PROBE_A_INPUT_BYTES == 32768, "input bytes != 32768")
    chk(PROBE_A_A_BYTES == 16384 and PROBE_A_B_BYTES == 16384,
        "A/B subbuf bytes must be 16384")
    chk(PROBE_A_B_BYTES >= PROBE_A_B_BOX_BYTES,
        "B subbuf smaller than B box bytes")
    chk(PROBE_A_C_BYTES >= PROBE_A_C_BOX_BYTES,
        "C buffer smaller than C box bytes")
    chk(PROBE_A_EXPECTED_BYTES == 2048,
        "expected bytes != 2048")
    chk(PROBE_A_COMPARE_BYTES == PROBE_A_EXPECTED_BYTES,
        "compare bytes != expected bytes")
    chk(PROBE_A_C_BYTES >= PROBE_A_COMPARE_BYTES,
        "C buffer smaller than compare bytes")
    chk(PROBE_A_DISPATCH == 1, "dispatch != 1")
    chk(PROBE_A_BLOCK == 512, "block != 512")
    chk(PROBE_A_SHARED == 0x20000, "shared != 0x20000")
    chk(PROBE_A_LAUNCH == "block=512 dispatch=1 traversal=0 shared=0x20000",
        "launch string mismatch")
    return issues


# ---------------------------------------------------------------------------
# Input / CPU oracle
# ---------------------------------------------------------------------------

def make_probe_a_input() -> bytes:
    """Deterministic 32768-byte input for candidate A.

    A region (16384 B) is byte-identical to the AB2a input A region
    (A[0,0]=1.0, other A lanes/rows zero).  B region: row0 is byte-identical
    to the AB2a B row0 (seed 20261230, edge lanes, lane511=1e20); row1 is
    -2.0*row0; rows 2..7 are +0 (the plan declares B tensor rows=2, so rows
    2..7 are outside the declared tensor and never loaded).
    """
    x_ab2 = AB2.make_ab2_input()
    a_region = x_ab2[:PROBE_A_A_BYTES]
    b_row0_raw = x_ab2[PROBE_A_A_BYTES:
                      PROBE_A_A_BYTES + PROBE_A_ROW_BYTES]
    b0 = np.frombuffer(b_row0_raw, dtype="<f4").astype(np.float32, copy=True)
    b1 = (np.float32(PROBE_A_B_ROW1_SCALE) * b0).astype(np.float32)
    if not np.isfinite(b1).all():
        raise ProbeAError("B row1 overflowed f32")
    if PROBE_A_A00 != float(np.float32(1.0)):
        raise ProbeAError("A[0,0] pin changed")
    b_region = (b0.astype("<f4").tobytes() + b1.astype("<f4").tobytes()
                + bytes(PROBE_A_B_BYTES - PROBE_A_B_BOX_BYTES))
    xb = a_region + b_region
    if len(xb) != PROBE_A_INPUT_BYTES:
        raise ProbeAError("input bytes %d != %d"
                          % (len(xb), PROBE_A_INPUT_BYTES))
    return xb


def unpack_probe_a(x) -> tuple[np.ndarray, np.ndarray]:
    raw = x.tobytes() if isinstance(x, np.ndarray) else bytes(x)
    if len(raw) != PROBE_A_INPUT_BYTES:
        raise ProbeAError("ProbeA input length %d != %d"
                          % (len(raw), PROBE_A_INPUT_BYTES))
    a = np.frombuffer(raw, dtype="<f4",
                      count=PROBE_A_A_TENSOR_ROWS * PROBE_A_WIDTH,
                      offset=0).reshape(
        PROBE_A_A_TENSOR_ROWS, PROBE_A_WIDTH).astype(np.float32, copy=True)
    b_off = PROBE_A_A_BYTES
    b = np.frombuffer(raw, dtype="<f4",
                      count=PROBE_A_B_TENSOR_ROWS * PROBE_A_WIDTH,
                      offset=b_off).reshape(
        PROBE_A_B_TENSOR_ROWS, PROBE_A_WIDTH).astype(np.float32, copy=True)
    return a, b


def simulate_probe_a(x) -> np.ndarray:
    """Candidate-A CPU oracle for the AB2a multiply kernel, block 0 only.

    out[i] = rn(+0.0f + rn(A[0,0] * B[0,i])) for i=0..511.  The multiply and
    add are separate f32 roundings (no FMA).  Only block 0 / B row 0 is
    consumed; B row 1 is loaded by the box-2 TMA but never read by the
    AB2a kernel.
    """
    a, b = unpack_probe_a(x)
    out = np.empty((PROBE_A_WIDTH,), dtype=np.float32)
    zero = np.float32(0.0)
    a00 = np.float32(a[0, 0])
    for i in range(PROBE_A_WIDTH):
        prod = np.float32(a00 * np.float32(b[0, i]))
        out[i] = np.float32(zero + prod)
    return out


# ---------------------------------------------------------------------------
# Kernel word binding (exact AB2a ELF)
# ---------------------------------------------------------------------------

def check_probe_a_words(words) -> list[str]:
    """Return issues if ``words`` is not the exact pinned AB2a 128-word body."""
    issues: list[str] = []
    words = list(words)

    def chk(cond: bool, msg: str) -> None:
        if not cond:
            issues.append(msg)

    ab2_issues = AB2.check_ab2_words(words) if len(words) == 128 else [
        "text words %d != 128" % len(words)]
    if ab2_issues:
        issues.extend("AB2a word check: " + s for s in ab2_issues)
        return issues
    ab2_words = AB2.build_ab2_words()
    chk(words == ab2_words, "words must equal the AB2a 128-word construction")
    for name, idx, want, role in PROBE_A_KEY_WORDS:
        if idx >= len(words):
            issues.append("word %s index %d out of range" % (name, idx))
            continue
        chk(words[idx] == want,
            "word %s (idx %d) = %s != %s (%s)"
            % (name, idx, _word_hex(words[idx]), _word_hex(want), role))
    # Explicitly pin the unchanged f00/f10/window/d44/marker/T9/T2/MUL/ADD
    # words (redundant with the key-word table, kept as a clear audit list).
    chk(words[34] == 0xF00000000001B010, "A f00 word 34 changed")
    chk(words[49] == 0xF000000000000010, "B f00 word 49 changed")
    chk(words[48] == 0xD2000F0100002000, "B window word 48 changed")
    chk(words[97] == 0xD2001F0100004000, "C window word 97 changed")
    chk(words[98] == 0xF100000000001006, "C f10 word 98 changed")
    chk(words[12] == 0xD44F7F0200000026
        and words[75] == 0xD44F7F0200000018, "d44 words 12/75 changed")
    chk(words[54] == 0xD4C00F0600000000
        and words[71] == 0xD4C00F0600000000, "markers 54/71 changed")
    chk(words[58] == 0xA000300004109000, "A scalar T=9 word 58 changed")
    chk(words[61] == 0xA000200004102000, "B vector T=2 word 61 changed")
    chk(words[64] == 0x60202F0000003102, "MUL word 64 changed")
    chk(words[65] == 0x60201F0100002101, "ADD word 65 changed")
    chk(words[68] == 0xA200100004100000, "a20 word 68 changed")
    chk(_opcode(words[8]) != 0xD44, "word8 must not be literal d44")
    chk(not any(_opcode(w) == 0xD02 for w in words), "d02 word present")
    chk(not any(_opcode(w) == 0xD54 for w in words), "d54 word present")
    chk(not any(_opcode(w) == 0xD4C and _b4(w) == 0x02 for w in words),
        "d4c/02 back-edge present")
    return issues


def _probe_a_word_binding(words) -> dict[str, Any]:
    return {
        "ab2a_words_equal": list(words) == AB2.build_ab2_words(),
        "word_count": len(words),
        "words_sha256_le": _sha(
            b"".join(struct.pack("<Q", w) for w in words)),
        "ab2a_parser_check_clean": AB2.check_ab2_words(words) == [],
        "probe_a_check_clean": check_probe_a_words(words) == [],
        "key_words": [
            {"name": name, "index": idx, "word": _word_hex(want),
             "role": role}
            for name, idx, want, role in PROBE_A_KEY_WORDS
        ],
    }


# ---------------------------------------------------------------------------
# Plan
# ---------------------------------------------------------------------------

def gen_probe_a_plan(elf_name: str | None = None) -> str:
    elf_name = elf_name or PROBE_A_ELF_NAME
    args = " ".join("arg=" + a for a in PROBE_A_PLAN_ARGS)
    return "\n".join([
        *PROBE_A_COMMENT_LINES,
        *PROBE_A_PLAN_BUFFER_LINES,
        "node n0 %s %s %s %s"
        % (elf_name, PROBE_A_KERNEL, args, PROBE_A_LAUNCH),
    ]) + "\n"


def _parse_tma_geometry(geom: str) -> dict[str, list[int]] | None:
    parts = geom.split(":")
    if len(parts) != 3:
        return None
    out: dict[str, list[int]] = {}
    for key, part in zip(("p1", "p2", "p3"), parts):
        try:
            out[key] = [int(x) for x in part.split(",")]
        except ValueError:
            return None
    return out


def check_probe_a_plan(plan: str, elf_name: str | None = None) -> list[str]:
    issues: list[str] = []
    elf_name = elf_name or PROBE_A_ELF_NAME

    def chk(cond: bool, msg: str) -> None:
        if not cond:
            issues.append(msg)

    chk(PROBE_A_MARKER in plan,
        "plan missing marker %r" % PROBE_A_MARKER)
    lines = [l.strip() for l in plan.splitlines()
             if l.strip() and not l.lstrip().startswith("#")]
    if len(lines) != 5:
        return ["plan must have 5 non-comment lines (4 buffer + 1 node), "
                "got %d" % len(lines)]
    for want in PROBE_A_PLAN_BUFFER_LINES:
        chk(want in lines, "plan missing buffer line %r" % want)
    nodes = [l for l in lines if l.startswith("node ")]
    if len(nodes) != 1:
        issues.append("plan must have exactly one node, got %d"
                      % len(nodes))
        return issues
    node = nodes[0]
    parts = node.split()
    if len(parts) < 4 or parts[0] != "node" or parts[1] != "n0":
        issues.append("plan node must be 'node n0 ELF KERNEL ...'")
        return issues
    chk(parts[2] == elf_name, "plan node references ELF %s, expected %s"
        % (parts[2], elf_name))
    chk(parts[3] == PROBE_A_KERNEL, "plan node kernel %s != %s"
        % (parts[3], PROBE_A_KERNEL))
    args = [p[4:] for p in parts if p.startswith("arg=")]
    chk(args == list(PROBE_A_PLAN_ARGS),
        "plan args %r != %r" % (args, list(PROBE_A_PLAN_ARGS)))
    tma = [a for a in args if a.startswith("tma:")]
    chk(len(tma) == 3, "plan must have 3 TMA args, got %d" % len(tma))
    chk(all(t.startswith(("tma:a:", "tma:b:", "tma:c:")) for t in tma),
        "plan must use tma:a, tma:b, tma:c descriptors")
    chk(not any(a.startswith("u64:") for a in args),
        "plan must not use a u64 argument")
    chk(len([a for a in args if a.startswith("u32:")]) == 3,
        "plan must have exactly 3 u32 args")
    geom_ok = True
    for arg in tma:
        seg = arg.split(":", 4)
        name = seg[1] if len(seg) > 1 else ""
        if len(seg) != 5 or seg[4] != PROBE_A_TMA_GEOMETRY.get(name):
            issues.append("TMA geometry of %s is not %r"
                          % (arg, PROBE_A_TMA_GEOMETRY.get(name)))
            geom_ok = False
            continue
        parsed = _parse_tma_geometry(seg[4])
        if parsed is None:
            issues.append("cannot parse TMA geometry of %s" % arg)
            geom_ok = False
            continue
        if name == "b":
            chk(parsed["p1"] == [512, 2, 1],
                "B P1 %r != [512,2,1]" % (parsed["p1"],))
            chk(parsed["p2"] == [512, 2, 1, 1],
                "B P2 %r != [512,2,1,1]" % (parsed["p2"],))
            chk(parsed["p3"] == [512, 2, 1, 1],
                "B P3 %r != [512,2,1,1]" % (parsed["p3"],))
            b_bytes = parsed["p3"][0] * parsed["p3"][1] * 4
            chk(b_bytes == 0x1000,
                "B box bytes %d != 512*2*4 = 0x1000" % b_bytes)
            chk(PROBE_A_B_WINDOW_START + b_bytes
                < PROBE_A_C_WINDOW_START,
                "B window end %#x not < C window start %#x"
                % (PROBE_A_B_WINDOW_START + b_bytes,
                   PROBE_A_C_WINDOW_START))
        else:
            chk(parsed["p1"] == [512, 1, 1],
                "%s P1 %r != [512,1,1]" % (name, parsed["p1"]))
            chk(parsed["p2"] == [512, 8, 1, 1],
                "%s P2 %r != [512,8,1,1]" % (name, parsed["p2"]))
            chk(parsed["p3"] == [512, 1, 1, 1],
                "%s P3 %r != [512,1,1,1]" % (name, parsed["p3"]))
    chk((" " + PROBE_A_LAUNCH) in (" " + node + " "),
        "plan launch line is not %s" % PROBE_A_LAUNCH)
    expected_node = ("node n0 %s %s %s %s"
                     % (elf_name, PROBE_A_KERNEL,
                        " ".join("arg=" + a for a in PROBE_A_PLAN_ARGS),
                        PROBE_A_LAUNCH))
    chk(node == expected_node,
        "plan node line differs from the exact expected form")
    chk(plan == gen_probe_a_plan(elf_name),
        "plan text differs from the deterministic Probe-A plan")
    if geom_ok:
        chk(check_probe_a_geometry() == [],
            "geometry assertion failure: %r" % check_probe_a_geometry())
    return issues


# ---------------------------------------------------------------------------
# Variant / meta
# ---------------------------------------------------------------------------

def _probe_a_plan_fields() -> dict[str, Any]:
    return {
        "buffers": list(PROBE_A_PLAN_BUFFER_LINES),
        "args": ["arg=" + a for a in PROBE_A_PLAN_ARGS],
        "nodes": 1,
        "node": "n0",
        "geometry": {
            "a": PROBE_A_TMA_GEOMETRY["a"],
            "b": PROBE_A_TMA_GEOMETRY["b"],
            "c": PROBE_A_TMA_GEOMETRY["c"],
        },
        "launch": PROBE_A_LAUNCH,
        "dispatch": PROBE_A_DISPATCH,
        "block": PROBE_A_BLOCK,
        "shared": "0x20000",
        "box_rows": {"a": PROBE_A_A_BOX_ROWS, "b": PROBE_A_B_BOX_ROWS,
                     "c": PROBE_A_C_BOX_ROWS},
        "tensor_rows": {"a": PROBE_A_A_TENSOR_ROWS,
                        "b": PROBE_A_B_TENSOR_ROWS,
                        "c": PROBE_A_C_TENSOR_ROWS},
        "input_binding": ("ab (parent); a=ab[0:16384], "
                          "b=ab[16384:32768]"),
        "output_binding": "c",
        "compare": "c[0:2048] only (C row0; rest of c undefined)",
    }


def _probe_a_before_after() -> dict[str, Any]:
    return {
        "B_tma_arg_before": "arg=tma:b:3:1:" + AB2.AB2_TMA_GEOMETRY,
        "B_tma_arg_after": "arg=tma:b:3:1:" + PROBE_A_TMA_GEOMETRY["b"],
        "A_tma_arg_before": "arg=tma:a:3:0:" + AB2.AB2_TMA_GEOMETRY,
        "A_tma_arg_after": "arg=tma:a:3:0:" + PROBE_A_TMA_GEOMETRY["a"],
        "C_tma_arg_before": "arg=tma:c:3:2:" + AB2.AB2_TMA_GEOMETRY,
        "C_tma_arg_after": "arg=tma:c:3:2:" + PROBE_A_TMA_GEOMETRY["c"],
        "launch_before": AB2.AB2_LAUNCH,
        "launch_after": PROBE_A_LAUNCH,
        "buffer_lines_before": list(AB2.AB2_PLAN_BUFFER_LINES),
        "buffer_lines_after": list(PROBE_A_PLAN_BUFFER_LINES),
        "fields_changed": [
            "B TMA p1 rows 8 -> 2, p2 rows 8 -> 2, p3 rows 1 -> 2 "
            "(same 512-wide tensor and f32 format; B box bytes 0x800 -> "
            "0x1000)",
            "launch dispatch 8 -> 1 (single block; block=512, traversal=0, "
            "shared=0x20000 unchanged)",
        ],
        "fields_unchanged": [
            "ELF token/bytes (sha256=%s)" % PROBE_A_ELF_SHA256,
            "kernel name %s" % PROBE_A_KERNEL,
            "all 128 kernel words / f00 / f10 / windows / d44 / markers",
            "buffer lines: buf ab 32768 zero, subbuf a/b 16384, "
            "buf c 16384 zero",
            "A and C TMA args: 512,1,1:512,8,1,1:512,1,1,1",
            "3 TMA + 3 u32:0 args in the same order",
            "node id n0, block=512, traversal=0, shared=0x20000",
        ],
    }


def _probe_a_differences_vs_ab2a() -> list[str]:
    return [
        "ELF/kernel: identical (same 128 words, sha256 %s); no new "
        "kernel/ELF/f00/f10/window word." % PROBE_A_ELF_SHA256,
        "Plan buffers: identical (buf ab 32768 zero; subbuf a ab 0 16384; "
        "subbuf b ab 16384 16384; buf c 16384 zero).",
        "A/C TMA args: identical to AB2a (512,1,1:512,8,1,1:512,1,1,1; "
        "box 512x1, tensor 512x8).",
        "B TMA arg: AB2a 512,1,1:512,8,1,1:512,1,1,1 -> Probe A "
        "512,2,1:512,2,1,1:512,2,1,1 (p1 rows 8->2, p2 rows 8->2, p3 rows "
        "1->2; box bytes 0x800->0x1000; window start 0x2000 unchanged).",
        "Launch: dispatch 8->1; block=512, traversal=0, shared=0x20000 "
        "unchanged; args remain 6 (3 TMA + 3 u32:0) in the same order.",
        "Input: A region byte-identical to AB2a; B row0 byte-identical to "
        "AB2a B row0; B row1=-2.0*row0 (new); B rows 2..7 zero (AB2a had "
        "8 replicated copies of row0).",
        "Defined/compared output: 16384 B (8 C rows in AB2a) -> 2048 B "
        "(C row0 only; single dispatch block).",
        "Plan sha256 changes (new exact plan contract); ELF sha256 is "
        "unchanged.",
    ]


def _probe_a_deviations_from_design() -> list[str]:
    return [
        "Kernel/oracle inconsistency resolved: design section 3.1 says "
        "'reuse DEMO_ADD_STOCK_WORDS verbatim' (stock DemoAdd body is "
        "elementwise A+B) while its oracle is "
        "C[0,i]=rn(0.0f+rn(A[0,0]*B[0,i])) (multiply).  This candidate "
        "reuses the exact AB2a ELF (multiply body: T=9 A scalar, T=2 B "
        "vector, MUL/ADD, no FMA) byte-for-byte; the oracle is the design's "
        "multiply formula.  A stock DemoAdd run would compute A+B and "
        "contradict the oracle; no stock A+B expected is generated here.",
        "A/C TMA geometry: design section 3.1's table shows "
        "'512,1,1:512,1,1,1:512,1,1,1' for A/C, but the same section says "
        "A/C stay box1.  This candidate keeps AB2a's exact A/C args "
        "(512,1,1:512,8,1,1:512,1,1,1: tensor rows 8, box rows 1): only "
        "B and dispatch change, the minimal delta; changing A/C tensor "
        "shape is unnecessary and unproven.",
        "Dispatch 8->1 differs from AB2a dispatch=8; block 0 executes the "
        "same AB2a kernel row0 semantics, but this single-block launch is "
        "a new combination and is not device verified.",
        "Guard: design section 4 said this round would not modify guard; "
        "this task explicitly added the new exact plan contract "
        "tma_probe_a_b2_f32_plan (new plan SHA, non-waivable codes) "
        "without changing any old contract/threshold/waiver/SHA.  The ELF "
        "contract remains gemm_probe_ab2a_3desc_f32 because the ELF bytes "
        "are identical.",
        "B box rows=2 / tensor rows=2 with dispatch=1 is new; all 3-desc "
        "corpus samples have p3[1]=1.  f00/f10/window words are kept "
        "unchanged per hypothesis H_A.",
    ]


def _probe_a_meta(elfb: bytes, xb: bytes, yb: bytes, plan: str,
                  words: list[int]) -> dict[str, Any]:
    sha = _sha(elfb)
    return {
        "probe": PROBE_A_PROBE,
        "stage": PROBE_A_STAGE,
        "template": PROBE_A_TEMPLATE,
        "contract_name": PROBE_A_CONTRACT_NAME,
        "template_origin": (
            "tools/xmnpu_p2_gemm_ab2.py build_ab2_elf() -> exact existing "
            "AB2a ELF %s (kernel %s, 128 words, sha256=%s); AB2a itself "
            "keeps the stock DemoAdd 3-descriptor prefix/suffix, f00/f10/"
            "window words, d44@12/75 and markers 54/71 and inserts a "
            "16-word multiply body.  Probe A compiles no new kernel/ELF."
            % (PROBE_A_ELF_NAME, PROBE_A_KERNEL, PROBE_A_ELF_SHA256)),
        "device_verified": False,
        "stage_note": (
            "offline candidate A only; NOT device run; no runner script is "
            "generated; a single device window needs lead+user approval"),
        "kernel": PROBE_A_KERNEL,
        "kernel_semantics": "multiply (AB2a MUL/ADD, no FMA)",
        "module": PROBE_A_MODULE,
        "words": len(words),
        "text_bytes": len(words) * 8,
        "elf_name": PROBE_A_ELF_NAME,
        "sha256": sha,
        "elf_bytes": len(elfb),
        "elf_sha256": sha,
        "elf_source": "tools/xmnpu_p2_gemm_ab2.py::build_ab2_elf "
                      "(exact existing AB2a ELF, reused byte-for-byte)",
        "word_binding": _probe_a_word_binding(words),
        "plan_name": PROBE_A_STEM + ".xkg",
        "plan_sha256": _sha(plan.encode()),
        "plan_bytes": len(plan.encode()),
        "input_name": PROBE_A_STEM + ".input.bin",
        "input_bytes": len(xb),
        "input_sha256": _sha(xb),
        "expected_name": PROBE_A_STEM + ".expected.bin",
        "expected_bytes": len(yb),
        "expected_sha256": _sha(yb),
        "compare_bytes": PROBE_A_COMPARE_BYTES,
        "valid_output_bytes": PROBE_A_VALID_OUTPUT_BYTES,
        "readback": "C buffer first 2048 B (C row0); rest of C undefined",
        "input_seed": PROBE_A_INPUT_SEED,
        "a00": PROBE_A_A00,
        "b_row1_scale": PROBE_A_B_ROW1_SCALE,
        "input_layout": (
            "32768 B parent ab = A tensor (8x512 f32, 16384 B, "
            "byte-identical to AB2a A region: row0 lane0=1.0, other A "
            "lanes/rows zero) || B region (16384 B): row0 = fixed seed "
            "%d standard_normal f32 with edge lanes (-0.0,2.0,1e-10,"
            "-1e-10,1e-20) and lane511=1e20 (byte-identical to AB2a B "
            "row0); row1 = -2.0*row0; rows 2..7 = +0 (B tensor rows=2, so "
            "rows 2..7 are outside the declared tensor and not loaded)."
            % PROBE_A_INPUT_SEED),
        "oracle": (
            "C[0,i] = rn(+0.0f + rn(A[0,0] * B[0,i])), i=0..511; two "
            "separate f32 roundings, no FMA; A[0,0]=1.0; B row0 as "
            "specified; only block 0 / B row0 is consumed by the AB2a "
            "kernel."),
        "semantics": (
            "block 0 of AB2a kernel: a00 T=9 reg3 loads A[0,0]=1.0 (4 B), "
            "a00 T=2 reg2 loads B row0 vector (512 f32), MUL v2=v2*v3, "
            "ADD v1=v1+v2 (+0.0 accumulator), a20 T=0 stores C row0; "
            "C[0,i]=rn(0.0f+rn(A[0,0]*B[0,i])); C row0 is the only "
            "compared output (2048 B).  B row1 is loaded by the box-2 TMA "
            "into shared 0x2200..0x2fff but is NOT consumed; B row1 "
            "mapping is NOT verified."),
        "plan": _probe_a_plan_fields(),
        "plan_before_after_vs_ab2a": _probe_a_before_after(),
        "geometry": {
            "width": PROBE_A_WIDTH,
            "elem_bytes": PROBE_A_ELEM_BYTES,
            "row_bytes": PROBE_A_ROW_BYTES,
            "A": {
                "tensor_rows": PROBE_A_A_TENSOR_ROWS,
                "box_rows": PROBE_A_A_BOX_ROWS,
                "box_bytes": PROBE_A_A_BOX_BYTES,
                "window_start": "0x0000",
                "tma": PROBE_A_TMA_GEOMETRY["a"],
            },
            "B": {
                "tensor_rows": PROBE_A_B_TENSOR_ROWS,
                "box_rows": PROBE_A_B_BOX_ROWS,
                "box_bytes": PROBE_A_B_BOX_BYTES,
                "window_start": "0x2000",
                "window_end": "0x3000",
                "tma": PROBE_A_TMA_GEOMETRY["b"],
            },
            "C": {
                "tensor_rows": PROBE_A_C_TENSOR_ROWS,
                "box_rows": PROBE_A_C_BOX_ROWS,
                "box_bytes": PROBE_A_C_BOX_BYTES,
                "window_start": "0x4000",
                "window_end": "0x4800",
                "compare_bytes": PROBE_A_COMPARE_BYTES,
                "tma": PROBE_A_TMA_GEOMETRY["c"],
            },
            "dispatch": PROBE_A_DISPATCH,
            "block": PROBE_A_BLOCK,
            "shared": "0x20000",
            "assertions": {
                "B_box_bytes": "512*2*4 = 0x1000",
                "B_window": "[0x2000,0x3000)",
                "B_window_below_C": "0x3000 < 0x4000",
                "A_box_rows": 1,
                "C_box_rows": 1,
                "A_tensor_rows": 8,
                "C_tensor_rows": 8,
                "compare_scope": "C row0 only, 2048 B",
                "geometry_check_clean": check_probe_a_geometry() == [],
            },
        },
        "differences_vs_ab2a": _probe_a_differences_vs_ab2a(),
        "deviations_from_design": _probe_a_deviations_from_design(),
        "risks": [
            "main new combination: 3-descriptor B box rows=2 (tensor rows=2)"
            " with dispatch=1; all 3-desc corpus samples use p3[1]=1, so "
            "box>1 has no direct 3-desc reference.",
            "f00/f10/window words are kept identical to the box1 AB2a ELF "
            "per H_A; if the TMA config encodes box rows, this candidate "
            "is invalid and may hang; the probe cannot separate f00 from "
            "window/timing factors.",
            "the AB2a kernel consumes only B row0 in block 0; PASS validates "
            "B box2 legality + row0 data + runner health, NOT B row1 "
            "mapping or B box8.",
            "A/C keep AB2a tensor rows=8 with box1; dispatch=1 runs only "
            "block 0, so the 8-block layout is not exercised.",
            "shared B window [0x2000,0x3000) stays below C 0x4000 by "
            "construction, but runtime timing/storage behavior is not "
            "proven; guard structural PASS does not decode f00/f10/window "
            "semantics.",
            "expected row0 assumes the TMA places B row0 at shared 0x2000; "
            "an offset/window mapping error would change C row0.",
            "device NOT RUN; a failed window freezes this plan SHA and no "
            "re-try is allowed without a new candidate and approval.",
        ],
        "failure_triage": [
            "if guard reports new forms: record exact opcode/form/count; do "
            "not add a waiver; report to lead/guard reviewer.",
            "if C row0 lane0 is 1.0 while other lanes match B row0: suspect "
            "stock ADD (A+B) semantics or a wrong kernel; stop and analyze.",
            "if C row0 is all zero / stale: check C binding, a20 store, "
            "dispatch=1; do not re-run the same plan.",
            "if C row0 is shifted/scrambled: check B window 0x2000, B TMA "
            "box rows, A00 T=9 and subbuf bindings.",
            "if hang/timeout/reboot: stop all device work per AGENTS.md "
            "section 2; root may be lost after reboot; offline analysis "
            "only.",
            "any device FAIL freezes the plan SHA; no repeat without a new "
            "candidate and lead approval.",
        ],
        "guard": {
            "status": "registered_exact_plan",
            "contract": PROBE_A_CONTRACT_NAME,
            "plan_sha256": _sha(plan.encode()),
            "elf_sha256": PROBE_A_ELF_SHA256,
            "elf_contract": AB2.AB2_TEMPLATE,
            "marker": PROBE_A_MARKER,
            "nonwaivable_codes": [
                "PLAN_TMA_PROBE_A_SHA",
                "PLAN_TMA_PROBE_A_ELF_SHA",
                "PLAN_TMA_PROBE_A_ARGS",
                "PLAN_TMA_PROBE_A_TMA",
                "PLAN_TMA_PROBE_A_U32",
                "PLAN_TMA_PROBE_A_BUFFER",
                "PLAN_TMA_PROBE_A_LAUNCH",
                "PLAN_TMA_PROBE_A_LAYOUT",
            ],
            "precheck_command": (
                "tools/mlvenv/bin/python tools/xmnpu_guard.py plan "
                "--summary --elf-root artifacts/xmnpu/p2gemm_static/"
                "tma_probe_a artifacts/xmnpu/p2gemm_static/tma_probe_a/"
                "tma_probe_a_b2_f32.xkg"),
            "waiver": (
                "no new waiver; only the existing reviewed-AB2a-ELF policy "
                "waiver (11 ISA findings) applies; the new plan contract "
                "codes are non-waivable"),
            "requirement": (
                "a lead+user approved single device window is required "
                "before execution; this module generates no runner script "
                "and never touches the device"),
        },
        "artifacts": [
            PROBE_A_ELF_NAME, PROBE_A_STEM + ".xkg",
            PROBE_A_STEM + ".input.bin", PROBE_A_STEM + ".expected.bin",
            "meta.json", "SHA256SUMS",
        ],
        "negative_tests": [
            "wrong B p1/p2/p3 rows or B box bytes",
            "wrong A/C geometry or box rows changed",
            "wrong dispatch/shared/block/traversal",
            "u64 arg / missing u32:0 / extra arg / arg reorder",
            "wrong ELF token or same-name ELF substitution",
            "mutated f00/f10/window/d44/marker/T9/T2/MUL/ADD words",
            "artifact payload/meta/SHA256SUMS tampering",
        ],
    }


def probe_a_check_contract_meta(meta: dict) -> list[str]:
    issues: list[str] = []

    def chk(cond: bool, msg: str) -> None:
        if not cond:
            issues.append(msg)

    chk(meta.get("sha256") == PROBE_A_ELF_SHA256, "ELF sha not pinned")
    chk(meta.get("words") == 128, "word count not 128")
    chk(meta.get("device_verified") is False, "device_verified must be False")
    chk(meta.get("expected_bytes") == PROBE_A_EXPECTED_BYTES,
        "expected bytes mismatch")
    chk(meta.get("compare_bytes") == PROBE_A_COMPARE_BYTES,
        "compare bytes mismatch")
    chk(meta.get("plan", {}).get("dispatch") == 1,
        "plan dispatch not 1")
    chk(meta.get("plan", {}).get("launch") == PROBE_A_LAUNCH,
        "plan launch mismatch")
    chk(meta.get("plan", {}).get("geometry", {}).get("b")
        == PROBE_A_TMA_GEOMETRY["b"], "B TMA geometry mismatch")
    chk(meta.get("plan", {}).get("geometry", {}).get("a")
        == PROBE_A_TMA_GEOMETRY["a"]
        and meta.get("plan", {}).get("geometry", {}).get("c")
        == PROBE_A_TMA_GEOMETRY["c"], "A/C TMA geometry mismatch")
    chk(meta.get("guard", {}).get("status") == "registered_exact_plan",
        "guard status mismatch")
    chk(meta.get("guard", {}).get("plan_sha256") == meta.get("plan_sha256"),
        "guard plan sha mismatch")
    chk("MUL" in meta.get("semantics", "")
        and "ADD" in meta.get("semantics", ""),
        "semantics missing MUL/ADD")
    chk("A+B" not in meta.get("oracle", ""),
        "oracle contains add semantics")
    return issues


def probe_a_contract(meta: dict) -> dict[str, Any]:
    return {
        "template": PROBE_A_TEMPLATE,
        "probe": PROBE_A_PROBE,
        "stage": PROBE_A_STAGE,
        "contract_name": PROBE_A_CONTRACT_NAME,
        "kernel": PROBE_A_KERNEL,
        "words": 128,
        "device_verified": False,
        "sha256": {
            "elf": meta["sha256"],
            "plan": meta["plan_sha256"],
            "input": meta["input_sha256"],
            "expected": meta["expected_sha256"],
        },
        "valid_output_bytes": PROBE_A_VALID_OUTPUT_BYTES,
        "compare_bytes": PROBE_A_COMPARE_BYTES,
        "guard": {
            "status": "registered_exact_plan",
            "contract": PROBE_A_CONTRACT_NAME,
            "elf_contract": AB2.AB2_TEMPLATE,
            "plan_sha256": meta["plan_sha256"],
            "elf_sha256": PROBE_A_ELF_SHA256,
        },
        "required": [
            "exact AB2a ELF 7cca64e1d8 (multiply body, 128 words); no new "
            "kernel/ELF/f00/f10/window word",
            "3 TMA descriptors (a/b/c fmt 3 gid 0/1/2) + 3 u32:0 args in "
            "that order",
            "A/C TMA 512,1,1:512,8,1,1:512,1,1,1 (box1, tensor rows 8)",
            "B TMA 512,2,1:512,2,1,1:512,2,1,1 (B box rows=2, tensor rows=2, "
            "box bytes 0x1000)",
            "B window [0x2000,0x3000) strictly below C window 0x4000",
            "launch block=512 dispatch=1 traversal=0 shared=0x20000",
            "buffers: buf ab 32768 zero; subbuf a ab 0 16384; subbuf b ab "
            "16384 16384; buf c 16384 zero",
            "CPU oracle C[0,i]=rn(0.0f+rn(A[0,0]*B[0,i])), A[0,0]=1.0, "
            "no FMA, 2048 B compared (C row0 only)",
            "device NOT RUN; lead+user approval required for a single "
            "window",
        ],
        "forbidden": [
            "no new kernel/ELF or f00/f10/cfg/window word; no box8",
            "no B box rows other than 2; no p1/p2/p3 row mismatch",
            "no dispatch other than 1; no shared != 0x20000",
            "no A/C geometry change (must stay AB2a box1/tensor rows 8)",
            "no 8-row C expected/compare (row0 only, 2048 B)",
            "no waiver added for the new plan contract; no --skip-guard "
            "bypass",
            "no stock DemoAdd A+B oracle for this multiply kernel",
            "no device run or runner script in this offline task",
        ],
        "artifacts": list(meta["artifacts"]),
    }


def build_probe_a_variant() -> tuple[bytes, bytes, bytes, str, dict]:
    elfb, words = AB2.build_ab2_elf()
    sha = _sha(elfb)
    if sha != PROBE_A_ELF_SHA256:
        raise ProbeAError("reused AB2a ELF sha256 %s != pinned %s"
                          % (sha, PROBE_A_ELF_SHA256))
    if len(words) != 128:
        raise ProbeAError("AB2a word count %d != 128" % len(words))
    word_issues = check_probe_a_words(words)
    if word_issues:
        raise ProbeAError("Probe-A word check failed: "
                          + "; ".join(word_issues))
    geo_issues = check_probe_a_geometry()
    if geo_issues:
        raise ProbeAError("Probe-A geometry check failed: "
                          + "; ".join(geo_issues))
    xb = make_probe_a_input()
    yb = simulate_probe_a(xb).astype("<f4").tobytes()
    if len(yb) != PROBE_A_EXPECTED_BYTES:
        raise ProbeAError("expected bytes %d != %d"
                          % (len(yb), PROBE_A_EXPECTED_BYTES))
    plan = gen_probe_a_plan(PROBE_A_ELF_NAME)
    plan_issues = check_probe_a_plan(plan, PROBE_A_ELF_NAME)
    if plan_issues:
        raise ProbeAError("Probe-A plan check failed: "
                          + "; ".join(plan_issues))
    plan_sha = _sha(plan.encode())
    if plan_sha != PROBE_A_PLAN_SHA256:
        raise ProbeAError("Probe-A plan sha256 %s != pinned reviewed %s"
                          % (plan_sha, PROBE_A_PLAN_SHA256))
    meta = _probe_a_meta(elfb, xb, yb, plan, words)
    meta_issues = probe_a_check_contract_meta(meta)
    if meta_issues:
        raise ProbeAError("Probe-A meta check failed: "
                          + "; ".join(meta_issues))
    meta["contract"] = probe_a_contract(meta)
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


def _write_probe_a_files(out_dir: str, meta: dict, elfb: bytes, xb: bytes,
                         yb: bytes, plan: str) -> None:
    payloads = _artifact_payloads(meta, elfb, xb, yb, plan)
    for name, data in payloads.items():
        with open(os.path.join(out_dir, name), "wb") as fh:
            fh.write(data)


def check_probe_a_artifacts(out_dir: str | None = None) -> list[str]:
    out_dir = out_dir or PROBE_A_DIR_DEFAULT
    issues: list[str] = []
    if not os.path.isdir(out_dir):
        return ["artifact directory missing: %s" % out_dir]
    try:
        elfb, xb, yb, plan, meta = build_probe_a_variant()
    except ProbeAError as e:
        return ["Probe-A build failed: %s" % e]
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


def emit_probe_a(out_dir: str | None = None) -> dict:
    out_dir = out_dir or PROBE_A_DIR_DEFAULT
    os.makedirs(out_dir, exist_ok=True)
    elfb, xb, yb, plan, meta = build_probe_a_variant()
    _write_probe_a_files(out_dir, meta, elfb, xb, yb, plan)
    payloads = _artifact_payloads(meta, elfb, xb, yb, plan)
    names = sorted(payloads)
    lines = ["%s  %s" % (_sha(payloads[n]), n) for n in names]
    with open(os.path.join(out_dir, "SHA256SUMS"), "w") as fh:
        fh.write("\n".join(lines) + "\n")
    return meta


def load_probe_a_meta(out_dir: str | None = None) -> dict:
    path = os.path.join(out_dir or PROBE_A_DIR_DEFAULT, "meta.json")
    with open(path) as fh:
        return json.load(fh)


def _summary(meta: dict) -> str:
    return (
        "ProbeA words=%d elf=%s sha256=%s plan=%s plan_sha256=%s "
        "input_sha256=%s expected_sha256=%s input_bytes=%d "
        "expected_bytes=%d compare_bytes=%d dispatch=%d"
        % (meta["words"], meta["elf_name"], meta["sha256"],
           meta["plan_name"], meta["plan_sha256"], meta["input_sha256"],
           meta["expected_sha256"], meta["input_bytes"],
           meta["expected_bytes"], meta["compare_bytes"],
           meta["plan"]["dispatch"]))


def _run_guard(out_dir: str, meta: dict) -> tuple[int, str]:
    """Run guard's plan summary check strictly; read-only, never registers."""
    guard = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                         "xmnpu_guard.py")
    plan_path = os.path.join(out_dir, meta["plan_name"])
    cmd = [sys.executable, guard, "plan", "--summary",
           "--elf-root", out_dir, plan_path]
    cp = subprocess.run(cmd, capture_output=True, text=True)
    out = cp.stdout
    if cp.stderr:
        out += cp.stderr
    return cp.returncode, out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description="P2-TMA-Probe-A: single-block 3-descriptor B box rows=2 "
                    "f32 offline candidate (reuses exact AB2a ELF; device "
                    "NOT RUN)")
    ap.add_argument("--emit", action="store_true",
                    help="write ELF/plan/input/expected/meta/SHA256SUMS "
                         "(artifacts dir is gitignored)")
    ap.add_argument("--build", action="store_true",
                    help="alias of --emit")
    ap.add_argument("--check", action="store_true",
                    help="verify existing artifacts against a fresh build "
                         "and run the strict guard precheck (writes "
                         "nothing; no --skip-guard bypass exists)")
    ap.add_argument("--out-dir", default=None,
                    help="output directory (default: %s)"
                         % PROBE_A_DIR_DEFAULT)
    ap.add_argument("--list", action="store_true",
                    help="print metadata/sha of the current output directory")
    args = ap.parse_args(argv)
    try:
        if args.emit or args.build:
            meta = emit_probe_a(args.out_dir)
        elif args.check:
            out_dir = args.out_dir or PROBE_A_DIR_DEFAULT
            issues = check_probe_a_artifacts(out_dir)
            if issues:
                print("ProbeA CHECK: FAIL (%d issues)" % len(issues))
                for issue in issues:
                    print("  - " + issue)
                return 1
            meta = load_probe_a_meta(out_dir)
            print("ProbeA CHECK: OK (artifacts/recipe)")
            rc, guard_out = _run_guard(out_dir, meta)
            if guard_out:
                print(guard_out, end="" if guard_out.endswith("\n") else "\n")
            ok = (rc == 0
                  and re.search(r"PASS \(strict=True errors=0\b",
                                guard_out) is not None)
            if not ok:
                print("ProbeA GUARD: FAIL (strict precheck)")
                return 1
            print("ProbeA GUARD: PASS (strict precheck; "
                  "contract=%s)" % PROBE_A_CONTRACT_NAME)
        elif args.list:
            meta = load_probe_a_meta(args.out_dir)
        else:
            _, _, _, _, meta = build_probe_a_variant()
    except (ProbeAError, OSError, ValueError) as e:
        print("ProbeA ERROR: %s" % e, file=sys.stderr)
        return 1
    print(_summary(meta))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
