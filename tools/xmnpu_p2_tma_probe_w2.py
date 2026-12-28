#!/usr/bin/env python3
"""P2-AB2b-W2: B box rows=8 + dispatch=2, K=1 single-round offline probe.

This is the single-variable isolation probe designed by beam in
notes/xmnpu-p2-ab2b-w2-design.md.  Every geometry value, f00/f10 field and
VMEM window is reused from the already-pinned AB2a / AB2b-B8 probes; only the
combination is new:

  * A: box1 / tensor rows 8, f00=0x1b010, window [0x0000,0x0800),
       TMA ``512,1,1:512,8,1,1:512,1,1,1``
  * B: box8 / tensor rows 8, f00=0x10, window [0x8000,0xC000),
       subbuf ab+0x4000 (8*512 f32 = 16384 B),
       TMA ``512,8,1:512,8,1,1:512,8,1,1``
  * C: box1 / tensor rows 8, f10=0x1006, window [0x4000,0x4800),
       C buffer 16384 B, only the first 4096 B (rows 0 and 1) are compared
  * launch: dispatch=2, block=512, traversal=0, shared=0x20000, K=1
  * plan: buf ab 32768 zero / subbuf a ab 0 16384 /
          subbuf b ab 16384 16384 / buf c 16384 zero / single node dispatch=2

The 128-word kernel ``ProbeAb2bW2D2K1N512F32`` is assembled from pinned
stock/pinned body words only: prefix 55 (same as AB2a, word48 B window
0x8000), body 16 (ramp 3 + one round 8 + C store 5), suffix 44, NOP pad 13.
No new f00/f10/window immediate is guessed.

Device NOT RUN: the exact ELF/plan SHAs are generated and frozen offline;
a single device window requires separate lead approval.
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

import xmnpu_asm as A
import xmnpu_elf as E
import xmnpu_p2_gemm_ab2 as AB2

W2_DIR_DEFAULT = os.path.join("artifacts", "xmnpu", "p2gemm_static",
                              "ab2b_w2")
W2_PROBE = "P2-AB2b-W2"
W2_STAGE = "P2-AB2b-W2"
W2_TEMPLATE = "tma_probe_ab2b_w2_f32"
W2_CONTRACT_NAME = "tma_probe_ab2b_w2_f32_plan"
W2_MARKER = "P2-AB2b-W2"
W2_KERNEL = "ProbeAb2bW2D2K1N512F32"
W2_MODULE = "probe_p2_ab2b_w2.mida"
W2_STEM = "tma_ab2b_w2_d2k1n512"


# ---------------------------------------------------------------------------
# Pinned SHAs (frozen by this generator on 2026-12-29)
# ---------------------------------------------------------------------------

W2_ELF_SHA256 = (
    "1b34824c652308daf280cb72bca5183ac94d4768bf518ed68ccb3b79dd2aa91b")
W2_PLAN_SHA256 = (
    "2b82b539aa21e5373e925104c0682960893a0542646df9cbada1dc2a95f5e61c")


class ProbeW2Error(Exception):
    """AB2b-W2 recipe or artifact error."""


# ---------------------------------------------------------------------------
# Geometry / layout
# ---------------------------------------------------------------------------

W2_WIDTH = 512
W2_K = 1
W2_ROWS = 8

W2_A_BOX_ROWS = 1
W2_A_TENSOR_ROWS = 8
W2_B_BOX_ROWS = 8
W2_B_TENSOR_ROWS = 8
W2_C_BOX_ROWS = 1
W2_C_TENSOR_ROWS = 8

W2_ROW_BYTES = 0x800                 # 512 f32
W2_A_BOX_BYTES = W2_A_BOX_ROWS * W2_ROW_BYTES
W2_B_BOX_BYTES = W2_B_BOX_ROWS * W2_ROW_BYTES
W2_C_BOX_BYTES = W2_C_BOX_ROWS * W2_ROW_BYTES

W2_A_WINDOW_START = 0x0000
W2_A_WINDOW_END = 0x0800
W2_C_WINDOW_START = 0x4000
W2_C_WINDOW_END = 0x4800
W2_B_WINDOW_START = 0x8000
W2_B_WINDOW_END = 0xC000
W2_STOCK_B_WINDOW_START = 0x2000

W2_SHARED = 0x20000
W2_DISPATCH = 2
W2_BLOCK = 512
W2_TRAVERSAL = 0

W2_A_BYTES = 8 * W2_ROW_BYTES         # 16384
W2_B_BYTES = 8 * W2_ROW_BYTES         # 16384
W2_C_BYTES = 8 * W2_ROW_BYTES         # 16384
W2_INPUT_BYTES = W2_A_BYTES + W2_B_BYTES   # 32768
W2_EXPECTED_BYTES = 2 * W2_ROW_BYTES       # 4096 (row0 + row1)
W2_COMPARE_BYTES = W2_EXPECTED_BYTES       # 4096
W2_VALID_OUTPUT_BYTES = W2_EXPECTED_BYTES  # 4096
W2_OUTPUT_BYTES = W2_C_BYTES               # 16384 (C buffer)

# B subbuf offset inside ``ab`` (verified AB2b-B8 layout).
W2_B_SUBBUF_OFFSET = W2_A_BYTES            # 16384 = 0x4000

W2_TMA_GEOMETRY = {
    "a": "512,1,1:512,8,1,1:512,1,1,1",
    "b": "512,8,1:512,8,1,1:512,8,1,1",
    "c": "512,1,1:512,8,1,1:512,1,1,1",
}
W2_PLAN_ARGS = (
    "tma:a:3:0:" + W2_TMA_GEOMETRY["a"],
    "tma:b:3:1:" + W2_TMA_GEOMETRY["b"],
    "tma:c:3:2:" + W2_TMA_GEOMETRY["c"],
    "u32:0",
    "u32:0",
    "u32:0",
)
W2_LAUNCH = "block=512 dispatch=2 traversal=0 shared=0x20000"
W2_PLAN_BUFFER_LINES = (
    "buf ab %d zero" % W2_INPUT_BYTES,
    "subbuf a ab 0 %d" % W2_A_BYTES,
    "subbuf b ab %d %d" % (W2_A_BYTES, W2_B_BYTES),
    "buf c %d zero" % W2_C_BYTES,
)
W2_COMMENT_LINES = (
    "# xmnpu P2-AB2b-W2 3-descriptor M=8 K=1 N=512 f32 dispatch=2 probe "
    "(device_verified=false)",
    "# DemoAdd 3-desc ABI: TMA a/b/c slots 0/2/4 + u32 slots 6/7/8; "
    "A box1/tensor8 f00=0x1b010 window [0x0000,0x0800)",
    "# B box8/tensor8 f00=0x10 window [0x8000,0xC000) subbuf ab+0x4000; "
    "C box1/tensor8 f10=0x1006 window [0x4000,0x4800)",
    "# K=1 single-round body, 128 words; dispatch=2; only C row0+row1 "
    "compared (out[0:4096]); rows 2..7 undefined",
    "# device NOT RUN; single-window only after lead approval; result "
    "matrix in notes/xmnpu-p2-ab2b-w2.md",
)

# ---------------------------------------------------------------------------
# Kernel word layout: 128 words = prefix 55 + body 16 + suffix 44 + pad 13
# ---------------------------------------------------------------------------

W2_PREFIX_WORDS_COUNT = 55
W2_BODY_WORDS_COUNT = 16
W2_SUFFIX_WORDS_COUNT = 44
W2_TOTAL_WORDS = 128
W2_PAD_WORDS_COUNT = (W2_TOTAL_WORDS - W2_PREFIX_WORDS_COUNT
                      - W2_BODY_WORDS_COUNT - W2_SUFFIX_WORDS_COUNT)  # 13
W2_BODY_START = W2_PREFIX_WORDS_COUNT                 # 55
W2_SUFFIX_START = W2_BODY_START + W2_BODY_WORDS_COUNT  # 71
W2_PAD_START = W2_SUFFIX_START + W2_SUFFIX_WORDS_COUNT  # 115
W2_EXIT_POSITION = 100

W2_W_NOP = AB2.AB2_W_NOP
W2_W_B_WINDOW = 0xD2000F0100008000   # pinned AB2b-B8 word48 (0x8000)
W2_W_C_WINDOW = 0xD2001F0100004000
W2_W_A_F00 = 0xF00000000001B010
W2_W_B_F00 = 0xF000000000000010
W2_W_C_F10 = 0xF100000000001006

W2_BODY_WORDS = (
    AB2.AB2_STOCK_WORDS[55],    # pinned ramp config (value 2; same as AB2a)
    AB2.AB2_STOCK_WORDS[56],    # pinned load config
    AB2.AB2_W_ACC0,             # movi_v(1,0): +0.0f accumulator
    A.movi_v(9, 0),             # v9 = 0: 4-byte A scalar at shared offset 0
    AB2.AB2_W_A00_A,            # a00 T=9 reg3: A[d,0] uniform scalar broadcast
    A.movi_v(2, W2_B_WINDOW_START),  # B shared base 0x8000
    AB2.AB2_W_B_CFG,            # B offset = v0 + 0x8000
    AB2.AB2_W_A00_B,            # a00 T=2 reg2: B[0,:] vector
    AB2.AB2_W_SYNC4_LOW0,       # wait for both loads
    AB2.AB2_W_MUL,              # reg2 = reg2 * reg3
    AB2.AB2_W_ADD,              # reg1 = reg1 + reg2
    AB2.AB2_W_STORE_BASE,       # store base 0x4000
    AB2.AB2_W_STORE_CFG,        # store setup
    AB2.AB2_W_A20,              # a20 T=0 reg1: store C vector
    AB2.AB2_W_SYNC7,            # store sync
    AB2.AB2_W_SYNC3,
)
assert len(W2_BODY_WORDS) == W2_BODY_WORDS_COUNT

W2_D44_POSITIONS = (12, 75)
W2_D4C_POSITIONS = (54, 71)
W2_A00_POSITIONS = (59, 62)
W2_A20_POSITIONS = (68,)
W2_T9_POSITIONS = (59,)
W2_T2_POSITIONS = (62,)
W2_D60_POSITIONS = (19, 39, 51, 52, 53, 63, 69, 70, 82)
W2_D60_COUNT = len(W2_D60_POSITIONS)   # 9
W2_KEY_WORDS = {
    "A_f00": (34, W2_W_A_F00),
    "B_window": (48, W2_W_B_WINDOW),
    "B_f00": (49, W2_W_B_F00),
    "C_window": (97, W2_W_C_WINDOW),
    "C_f10": (98, W2_W_C_F10),
    "d44_12": (12, 0xD44F7F0200000026),
    "d44_75": (75, 0xD44F7F0200000018),
    "marker_54": (54, 0xD4C00F0600000000),
    "marker_71": (71, 0xD4C00F0600000000),
    "exit_100": (100, 0xD400000100000000),
}

# Input / oracle
W2_SENTINEL = (-0.0, 2.0, -2.0, 0.5, -0.5, 1.0, 3.0, -1.0)
W2_INPUT_SEED = None   # explicit sentinel pattern; no RNG
W2_A_ROW0_LANE0 = 2.0
W2_A_ROW1_LANE0 = 3.0

W2_RESULT_MATRIX = (
    {"observation": "row0 = 2*B0 and row1 = 3*B0, no anomaly",
     "interpretation": "dispatch does not offset B for an 8-row tensor",
     "next": "dispatch=8 x B box8 or M8K8 may be considered; not production"},
    {"observation": "row1 = 3*B_r for r=1..6",
     "interpretation": "dispatch selects/adds a B source row (stride or "
                       "row-select) instead of B0",
     "next": "B needs stride/row-select semantics or per-row nodes"},
    {"observation": "row1 = 3*B7",
     "interpretation": "dispatch offsets B and clamps to the last row",
     "next": "B needs stride/row-select or per-row nodes"},
    {"observation": "row1 = 0 / NaN / other garbage",
     "interpretation": "dispatch offsets B by 8 rows (OOB relative to the "
                       "8-row tensor) or an illegal read",
     "next": "do not use dispatch with B box8 until semantics are resolved"},
    {"observation": "exception / timeout / hang",
     "interpretation": "dispatch-offset B OOB is not tolerated by hardware",
     "next": "stop device work; resolve offline; use per-row nodes"},
    {"observation": "row1 = 3*B0 but row0 mismatch or wrap ambiguity",
     "interpretation": "no offset or hardware wraps to B0; residual ambiguity",
     "next": "needs 16-row W2' or a memory canary to distinguish"},
)


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _opcode(w: int) -> int:
    return (w >> 52) & 0xFFF


def _b4(w: int) -> int:
    return (w >> 32) & 0xFF


def check_probe_w2_geometry() -> list[str]:
    issues: list[str] = []
    if W2_WIDTH != 512:
        issues.append("width %d != 512" % W2_WIDTH)
    if W2_K != 1:
        issues.append("K %d != 1" % W2_K)
    if (W2_A_BOX_ROWS, W2_B_BOX_ROWS, W2_C_BOX_ROWS) != (1, 8, 1):
        issues.append("box rows A/B/C != 1/8/1")
    if (W2_A_TENSOR_ROWS, W2_B_TENSOR_ROWS, W2_C_TENSOR_ROWS) != (8, 8, 8):
        issues.append("tensor rows A/B/C != 8/8/8")
    if W2_A_BOX_BYTES != 0x800 or W2_B_BOX_BYTES != 0x4000 \
            or W2_C_BOX_BYTES != 0x800:
        issues.append("box bytes A/B/C != 0x800/0x4000/0x800")
    if W2_B_BOX_BYTES != W2_B_BOX_ROWS * W2_WIDTH * 4:
        issues.append("B box bytes != 8*512*4")
    if (W2_A_WINDOW_START, W2_A_WINDOW_END) != (0x0000, 0x0800):
        issues.append("A window != [0x0000,0x0800)")
    if (W2_C_WINDOW_START, W2_C_WINDOW_END) != (0x4000, 0x4800):
        issues.append("C window != [0x4000,0x4800)")
    if (W2_B_WINDOW_START, W2_B_WINDOW_END) != (0x8000, 0xC000):
        issues.append("B window != [0x8000,0xC000)")
    if (W2_B_WINDOW_START != 0x8000
            or W2_B_WINDOW_END != W2_B_WINDOW_START + W2_B_BOX_BYTES):
        issues.append("B window is not [0x8000, 0x8000 + 0x4000)")
    if W2_B_WINDOW_START < W2_C_WINDOW_END:
        issues.append("B window overlaps/precedes C window")
    if W2_B_WINDOW_END > W2_SHARED:
        issues.append("B window end exceeds shared")
    if W2_A_WINDOW_END > W2_C_WINDOW_START \
            or W2_C_WINDOW_END > W2_B_WINDOW_START:
        issues.append("windows are not ordered A < C < B")
    if W2_B_SUBBUF_OFFSET != W2_A_BYTES:
        issues.append("B subbuf offset != 16384")
    if W2_B_SUBBUF_OFFSET + W2_B_BYTES != W2_INPUT_BYTES:
        issues.append("B subbuf does not fit in ab")
    if (W2_DISPATCH, W2_BLOCK, W2_TRAVERSAL, W2_SHARED) != \
            (2, 512, 0, 0x20000):
        issues.append("launch constants != dispatch=2/block=512/traversal=0/"
                      "shared=0x20000")
    if W2_PLAN_BUFFER_LINES != (
            "buf ab 32768 zero", "subbuf a ab 0 16384",
            "subbuf b ab 16384 16384", "buf c 16384 zero"):
        issues.append("plan buffer lines differ")
    if W2_TMA_GEOMETRY != {
            "a": "512,1,1:512,8,1,1:512,1,1,1",
            "b": "512,8,1:512,8,1,1:512,8,1,1",
            "c": "512,1,1:512,8,1,1:512,1,1,1"}:
        issues.append("TMA geometry differs")
    if W2_INPUT_BYTES != 32768:
        issues.append("input bytes != 32768")
    if W2_EXPECTED_BYTES != 4096 or W2_COMPARE_BYTES != 4096:
        issues.append("expected/compare bytes != 4096")
    if W2_OUTPUT_BYTES != 16384:
        issues.append("C output bytes != 16384")
    if W2_PAD_WORDS_COUNT != 13:
        issues.append("pad words %d != 13" % W2_PAD_WORDS_COUNT)
    return issues


def check_probe_w2_words(words) -> list[str]:
    """Structural check for the exact 128-word W2 kernel."""
    issues: list[str] = []
    ws = [int(w) & 0xFFFFFFFFFFFFFFFF for w in words]
    if len(ws) != W2_TOTAL_WORDS:
        return ["word count %d != %d" % (len(ws), W2_TOTAL_WORDS)]
    exp_prefix = list(AB2.AB2_PREFIX_WORDS)
    exp_prefix[48] = W2_W_B_WINDOW
    if ws[:W2_PREFIX_WORDS_COUNT] != exp_prefix:
        diff = next(i for i, (a, b) in enumerate(
            zip(ws, exp_prefix)) if a != b)
        issues.append("prefix differs at word %d: %s != %s"
                      % (diff, hex(ws[diff]), hex(exp_prefix[diff])))
    exp_body = list(W2_BODY_WORDS)
    if ws[W2_BODY_START:W2_SUFFIX_START] != exp_body:
        for i, (g, e) in enumerate(zip(ws[W2_BODY_START:W2_SUFFIX_START],
                                       exp_body)):
            if g != e:
                issues.append("body word %d: %s != %s"
                              % (W2_BODY_START + i, hex(g), hex(e)))
                break
    exp_suffix = list(AB2.AB2_SUFFIX_WORDS)
    if ws[W2_SUFFIX_START:W2_PAD_START] != exp_suffix:
        issues.append("suffix differs from AB2a stock suffix")
    if ws[W2_PAD_START:] != [W2_W_NOP] * W2_PAD_WORDS_COUNT:
        issues.append("pad words %d..%d are not all NOP"
                      % (W2_PAD_START, W2_TOTAL_WORDS - 1))
    # f00/f10/window key words (no unverified field may move).
    for name, (idx, want) in W2_KEY_WORDS.items():
        if ws[idx] != want:
            issues.append("%s word %d=%s != %s"
                          % (name, idx, hex(ws[idx]), hex(want)))
    ops = [_opcode(w) for w in ws]
    d44 = tuple(i for i, op in enumerate(ops) if op == 0xD44)
    if d44 != W2_D44_POSITIONS:
        issues.append("d44 positions %r != %r" % (d44, W2_D44_POSITIONS))
    d4c = tuple(i for i, op in enumerate(ops) if op == 0xD4C)
    if d4c != W2_D4C_POSITIONS:
        issues.append("d4c positions %r != %r" % (d4c, W2_D4C_POSITIONS))
    if any(_b4(ws[i]) != 0x06 for i in d4c):
        issues.append("d4c markers must all be b4=0x06 (no d4c/02 back-edge)")
    if any(op == 0xD02 for op in ops):
        issues.append("d02 count instruction must not appear")
    if any(op == 0xD54 for op in ops):
        issues.append("d54 branch must not appear")
    if any(_opcode(w) == 0xD4C and _b4(w) == 0x02 for w in ws):
        issues.append("d4c/02 back-edge must not appear")
    a00 = tuple(i for i, op in enumerate(ops) if op == 0xA00)
    if a00 != W2_A00_POSITIONS:
        issues.append("a00 positions %r != %r" % (a00, W2_A00_POSITIONS))
    a20 = tuple(i for i, op in enumerate(ops) if op == 0xA20)
    if a20 != W2_A20_POSITIONS:
        issues.append("a20 positions %r != %r" % (a20, W2_A20_POSITIONS))
    t9 = tuple(i for i in a00 if ((ws[i] >> 12) & 0xF) == 9)
    t2 = tuple(i for i in a00 if ((ws[i] >> 12) & 0xF) == 2)
    if t9 != W2_T9_POSITIONS:
        issues.append("T=9 a00 positions %r != %r" % (t9, W2_T9_POSITIONS))
    if t2 != W2_T2_POSITIONS:
        issues.append("T=2 a00 positions %r != %r" % (t2, W2_T2_POSITIONS))
    d60 = tuple(i for i, op in enumerate(ops) if op == 0xD60)
    if d60 != W2_D60_POSITIONS:
        issues.append("d60 positions %r != %r" % (d60, W2_D60_POSITIONS))
    if ws[W2_EXIT_POSITION] != 0xD400000100000000:
        issues.append("exit word %d is not d400000100000000"
                      % W2_EXIT_POSITION)
    return issues


def build_probe_w2_words() -> list[int]:
    prefix = list(AB2.AB2_PREFIX_WORDS)
    prefix[48] = W2_W_B_WINDOW
    suffix = list(AB2.AB2_SUFFIX_WORDS)
    words = (prefix + list(W2_BODY_WORDS) + suffix
             + [W2_W_NOP] * W2_PAD_WORDS_COUNT)
    issues = check_probe_w2_words(words)
    if issues:
        raise ProbeW2Error("built W2 words failed check: "
                           + "; ".join(issues))
    if len(words) != W2_TOTAL_WORDS:
        raise ProbeW2Error("W2 word count %d != %d"
                           % (len(words), W2_TOTAL_WORDS))
    return words


# ---------------------------------------------------------------------------
# ELF
# ---------------------------------------------------------------------------

def build_probe_w2_elf() -> tuple[bytes, list[int]]:
    words = build_probe_w2_words()
    asm = A.Asm()
    asm.words_raw(words)
    kd = A.kernel_def(
        W2_KERNEL, asm, sreg=AB2.AB2_SREG, vreg=AB2.AB2_VREG,
        arg=AB2.AB2_KERNEL_ARG, dsmem=AB2.AB2_DSMEM_BYTES,
        abi=AB2.AB2_ABI, info=AB2.AB2_KERNEL_INFO,
        control_raw=AB2.AB2_CONTROL_RAW, mode_raw=AB2.AB2_MODE_RAW,
        align=128,
    )
    if len(kd.text) != W2_TOTAL_WORDS * 8:
        raise ProbeW2Error("kernel text length %d != %d"
                           % (len(kd.text), W2_TOTAL_WORDS * 8))
    if kd.text != b"".join(struct.pack("<Q", w) for w in words):
        raise ProbeW2Error("kernel text bytes differ from W2 words")
    mbuild = E.MidaElf(module_name=W2_MODULE)
    mbuild.syms = [
        E.Sym("", 0, 0, "undef", 0, 0),
        E.Sym(W2_MODULE, 4, 0, "abs", 0, 0),
        E.Sym(W2_KERNEL, 0x12, 0, "ktext:" + W2_KERNEL, 0,
              len(kd.text)),
        E.Sym("llvm.xmnpu.kernel.%s.dsmem" % W2_KERNEL, 0x01, 0,
              "bss", 0, AB2.AB2_DSMEM_BYTES),
    ]
    mbuild.kernels = [
        E.Kernel(name=kd.name, text=kd.text, abi=kd.abi, info=kd.info,
                 arg=kd.arg, dsmem=kd.dsmem)
    ]
    elfb = mbuild.build()
    m = E.MidaElf.parse(elfb)
    if len(m.kernels) != 1 or m.kernels[0].name != W2_KERNEL:
        raise ProbeW2Error("W2 ELF kernel name mismatch")
    pk = m.kernels[0]
    if (pk.arg != AB2.AB2_KERNEL_ARG or pk.abi != AB2.AB2_ABI
            or pk.info != AB2.AB2_KERNEL_INFO
            or pk.dsmem != AB2.AB2_DSMEM_BYTES):
        raise ProbeW2Error("W2 ELF metadata mismatch")
    if len(pk.text) != W2_TOTAL_WORDS * 8:
        raise ProbeW2Error("parsed kernel text length mismatch")
    return elfb, words


# ---------------------------------------------------------------------------
# Input / oracle
# ---------------------------------------------------------------------------

def make_probe_w2_input() -> bytes:
    """32768 B input: A(8x512 f32) || B(8x512 f32).

    A: all zeros except A[0,0]=2.0 and A[1,0]=3.0.
    B row0: explicit non-zero sentinel vector tiled over 512 lanes:
    (-0.0, 2.0, -2.0, 0.5, -0.5, 1.0, 3.0, -1.0).  B rows 1..7 are canary
    rows ``(r+1)*B0`` (r is the 0-based row index; B row7 = 8*B0).
    """
    a = np.zeros((W2_ROWS, W2_WIDTH), dtype=np.float32)
    a[0, 0] = np.float32(W2_A_ROW0_LANE0)
    a[1, 0] = np.float32(W2_A_ROW1_LANE0)
    pat = np.array(W2_SENTINEL, dtype=np.float32)
    b0 = np.tile(pat, W2_WIDTH // len(pat)).astype(np.float32)
    b = np.empty((W2_ROWS, W2_WIDTH), dtype=np.float32)
    for r in range(W2_ROWS):
        b[r] = np.multiply(np.float32(r + 1), b0, dtype=np.float32)
    raw = (np.ascontiguousarray(a.astype("<f4")).tobytes()
           + np.ascontiguousarray(b.astype("<f4")).tobytes())
    if len(raw) != W2_INPUT_BYTES:
        raise ProbeW2Error("input bytes %d != %d"
                           % (len(raw), W2_INPUT_BYTES))
    return raw


def unpack_probe_w2(x) -> tuple[np.ndarray, np.ndarray]:
    if isinstance(x, np.ndarray):
        raw = x.tobytes()
    else:
        raw = bytes(x)
    if len(raw) != W2_INPUT_BYTES:
        raise ProbeW2Error("input length %d != %d"
                           % (len(raw), W2_INPUT_BYTES))
    a = np.frombuffer(raw, dtype="<f4", count=W2_ROWS * W2_WIDTH,
                      offset=0).reshape(W2_ROWS, W2_WIDTH)
    b = np.frombuffer(raw, dtype="<f4", count=W2_ROWS * W2_WIDTH,
                      offset=W2_A_BYTES).reshape(W2_ROWS, W2_WIDTH)
    return a.astype(np.float32, copy=True), b.astype(np.float32, copy=True)


def simulate_probe_w2(x) -> np.ndarray:
    """CPU oracle for C row0 + row1 (1024 f32, 4096 B).

    No-offset expectation with two separate f32 roundings (no FMA):
        C[d,i] = rn_f32(+0.0f + rn_f32(A[d,0] * B0[i])), d in {0,1}
    """
    a, b = unpack_probe_w2(x)
    rows = []
    for d in range(2):
        prod = np.multiply(np.float32(a[d, 0]), b[0], dtype=np.float32)
        acc = np.add(np.float32(0.0), prod, dtype=np.float32)
        rows.append(acc)
    return np.concatenate(rows).astype(np.float32)


def simulate_probe_w2_canary_row(x, row: int) -> np.ndarray:
    """Diagnostic C row1 if dispatch selected B row ``row`` (1..7)."""
    a, b = unpack_probe_w2(x)
    prod = np.multiply(np.float32(a[1, 0]), b[row], dtype=np.float32)
    return np.add(np.float32(0.0), prod, dtype=np.float32)


# ---------------------------------------------------------------------------
# Plan
# ---------------------------------------------------------------------------

def elf_name_for_sha(elf_sha: str) -> str:
    return "probe_%s_%s.elf" % (W2_KERNEL, elf_sha[:10])


def gen_probe_w2_plan(elf_name: str) -> str:
    args = " ".join("arg=" + a for a in W2_PLAN_ARGS)
    return "\n".join([
        *W2_COMMENT_LINES,
        *W2_PLAN_BUFFER_LINES,
        "node n0 %s %s %s %s" % (elf_name, W2_KERNEL, args, W2_LAUNCH),
    ]) + "\n"


def check_probe_w2_plan(plan: str, elf_name: str | None = None) -> list[str]:
    """Exact-recipe plan check.  The reviewed plan SHA is pinned in meta."""
    issues: list[str] = []
    if elf_name is None:
        m = re.search(r"node n0 (\S+) %s " % re.escape(W2_KERNEL), plan)
        if not m:
            return ["plan has no node line for kernel %s" % W2_KERNEL]
        expected = gen_probe_w2_plan(m.group(1))
    else:
        expected = gen_probe_w2_plan(elf_name)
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

def _probe_w2_plan_fields() -> dict[str, Any]:
    return {
        "dispatch": W2_DISPATCH,
        "block": W2_BLOCK,
        "shared": "0x%x" % W2_SHARED,
        "traversal": W2_TRAVERSAL,
        "geometry": dict(W2_TMA_GEOMETRY),
        "box_rows": {"a": W2_A_BOX_ROWS, "b": W2_B_BOX_ROWS,
                     "c": W2_C_BOX_ROWS},
        "tensor_rows": {"a": W2_A_TENSOR_ROWS,
                        "b": W2_B_TENSOR_ROWS,
                        "c": W2_C_TENSOR_ROWS},
        "args": list(W2_PLAN_ARGS),
        "buffer_lines": list(W2_PLAN_BUFFER_LINES),
    }


def _probe_w2_geometry_fields() -> dict[str, Any]:
    return {
        "A": {"box_bytes": W2_A_BOX_BYTES,
              "window_start": "0x%04x" % W2_A_WINDOW_START,
              "window_end": "0x%04x" % W2_A_WINDOW_END},
        "B": {"box_bytes": W2_B_BOX_BYTES,
              "window_start": "0x%04x" % W2_B_WINDOW_START,
              "window_end": "0x%04x" % W2_B_WINDOW_END,
              "subbuf_offset": "0x%04x" % W2_B_SUBBUF_OFFSET},
        "C": {"box_bytes": W2_C_BOX_BYTES,
              "window_start": "0x%04x" % W2_C_WINDOW_START,
              "window_end": "0x%04x" % W2_C_WINDOW_END},
        "shared": "0x%x" % W2_SHARED,
        "dispatch": W2_DISPATCH,
        "K": W2_K,
        "assertions": {
            "A_C_windows_unchanged": (
                W2_A_WINDOW_START == 0x0000
                and W2_A_WINDOW_END == 0x0800
                and W2_C_WINDOW_START == 0x4000
                and W2_C_WINDOW_END == 0x4800),
            "B_box_0x4000": W2_B_BOX_BYTES == 0x4000,
            "B_window_0x8000": W2_B_WINDOW_START == 0x8000,
            "B_end_below_shared": W2_B_WINDOW_END < W2_SHARED,
            "A_below_C_below_B": (
                W2_A_WINDOW_END <= W2_C_WINDOW_START
                and W2_C_WINDOW_END <= W2_B_WINDOW_START),
            "windows_pairwise_disjoint": not check_probe_w2_geometry(),
            "dispatch_2": W2_DISPATCH == 2,
            "K_1_single_round": W2_K == 1,
        },
    }


def _probe_w2_word_binding(words: list[int]) -> dict[str, Any]:
    return {
        "word_count": len(words),
        "word_bytes": len(words) * 8,
        "prefix_words": W2_PREFIX_WORDS_COUNT,
        "body_words": W2_BODY_WORDS_COUNT,
        "suffix_words": W2_SUFFIX_WORDS_COUNT,
        "pad_words": W2_PAD_WORDS_COUNT,
        "key_words": {
            k: {"idx": i, "value": "0x%016x" % w,
                "matches": bool(i < len(words) and words[i] == w)}
            for k, (i, w) in W2_KEY_WORDS.items()
        },
        "A_window_moved_in_kernel": False,
        "B_window_moved_in_kernel": bool(
            words[48] == W2_W_B_WINDOW),
        "C_window_unchanged_in_kernel": bool(
            words[97] == W2_W_C_WINDOW),
        "C_f10_unchanged_in_kernel": bool(words[98] == W2_W_C_F10),
        "check_probe_w2_words_clean": not check_probe_w2_words(words),
    }


def _probe_w2_meta(elfb: bytes, xb: bytes, yb: bytes, plan: str,
                   words: list[int]) -> dict[str, Any]:
    elf_sha = _sha(elfb)
    plan_sha = _sha(plan.encode())
    return {
        "probe": W2_PROBE,
        "stage": W2_STAGE,
        "template": W2_TEMPLATE,
        "contract_name": W2_CONTRACT_NAME,
        "device_verified": False,
        "elf_name": elf_name_for_sha(elf_sha),
        "kernel": W2_KERNEL,
        "module": W2_MODULE,
        "sha256": elf_sha,
        "plan_name": W2_STEM + ".xkg",
        "plan_sha256": plan_sha,
        "input_name": W2_STEM + ".input.bin",
        "input_sha256": _sha(xb),
        "input_bytes": len(xb),
        "expected_name": W2_STEM + ".expected.bin",
        "expected_sha256": _sha(yb),
        "expected_bytes": len(yb),
        "compare_bytes": W2_COMPARE_BYTES,
        "valid_output_bytes": W2_VALID_OUTPUT_BYTES,
        "output_bytes": W2_OUTPUT_BYTES,
        "words": len(words),
        "word_bytes": len(words) * 8,
        "geometry": _probe_w2_geometry_fields(),
        "window_change": {
            "B_stock_start": "0x%04x" % W2_STOCK_B_WINDOW_START,
            "B_new_start": "0x%04x" % W2_B_WINDOW_START,
            "B_window_word": "0x%016x" % W2_W_B_WINDOW,
            "A_f00_unchanged": "0x%016x" % W2_W_A_F00,
            "B_f00_unchanged": "0x%016x" % W2_W_B_F00,
            "C_window_unchanged": "0x%016x" % W2_W_C_WINDOW,
            "C_f10_unchanged": "0x%016x" % W2_W_C_F10,
        },
        "plan": _probe_w2_plan_fields(),
        "word_binding": _probe_w2_word_binding(words),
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
            "for d in 0..1: C[d,i] = rn_f32(+0.0f + rn_f32(A[d,0]*B0[i])); "
            "MUL then ADD (two roundings, no FMA); K=1 single round; "
            "A[0,0]=2.0, A[1,0]=3.0, B0=sentinel; only C row0+row1 "
            "defined/compared (4096 B); rows2..7 undefined"),
        "oracle": (
            "acc=+0.0f; prod=rn_f32(A[d,0]*B0[i]); acc=rn_f32(acc+prod); "
            "expected = concat(C row0, C row1) 1024 f32 little-endian "
            "(4096 B); no FMA, no f64 accumulation"),
        "input_seed": W2_INPUT_SEED,
        "input_layout": {
            "A": "bytes [0,16384) = 8x512 f32; A[0,0]=2.0, A[1,0]=3.0, "
                 "all other A entries +0.0f",
            "B": "bytes [16384,32768) = 8x512 f32; B row0 = sentinel "
                 "(-0.0,2,-2,0.5,-0.5,1,3,-1) tiled to 512 lanes; "
                 "B rows r=1..7 = f32((r+1)*B0) canary rows",
        },
        "result_matrix": [dict(m) for m in W2_RESULT_MATRIX],
        "guard": {
            "status": "registered_exact_plan",
            "contract": W2_CONTRACT_NAME,
            "marker": W2_MARKER,
            "plan_sha256": plan_sha,
            "elf_sha256": elf_sha,
        },
        "deviations_from_design": [
            "design prose says ramp 'movi_v(2,2)'; the implemented word 55 is "
            "the pinned AB2a/AB2b-B8 stock ramp word 0x70201F0200000002 "
            "(movi_v(1,2) encoding; value 2) with acc-zero moved to word 57 "
            "as the design's ramp 3-word ordering requires; no new encoding",
            "design section 7 node example lists dispatch before block; the "
            "plan keeps the canonical AB2a/AB2b-B8 order "
            "'block=512 dispatch=2 traversal=0 shared=0x20000'",
            "plan header comments and marker P2-AB2b-W2 are newly authored; "
            "semantic lines are the reviewed 5-line recipe",
        ],
        "risks": [
            "dispatch x B box-row semantics is unverified hardware behavior; "
            "B window 0x8000 is an inferred d2000f01 immediate, not "
            "field-decoded",
            "if dispatch offsets B by d*box_rows, block1 attempts B rows 8..15 "
            "relative to an 8-row tensor (out of bounds) and may produce "
            "0/NaN/garbage, clamp to B7, or fault/hang",
            "rows 2..7 of C are undefined; only out[0:4096] is compared",
            "a W2 PASS does not prove production readiness, Gate M2, or "
            "dispatch consistency for other B geometries; wrap-to-B0 ambiguity "
            "remains until an independent canary distinguishes it",
            "no device execution in this offline phase; a single window "
            "requires separate lead approval",
        ],
    }


def probe_w2_check_contract_meta(meta: dict) -> list[str]:
    issues: list[str] = []

    def need(cond: bool, msg: str) -> None:
        if not cond:
            issues.append(msg)

    need(meta.get("probe") == W2_PROBE, "probe field")
    need(meta.get("stage") == W2_STAGE, "stage field")
    need(meta.get("template") == W2_TEMPLATE, "template field")
    need(meta.get("contract_name") == W2_CONTRACT_NAME, "contract_name")
    need(meta.get("device_verified") is False, "device_verified must be false")
    need(meta.get("kernel") == W2_KERNEL, "kernel name")
    need(meta.get("words") == W2_TOTAL_WORDS, "word count != 128")
    need(meta.get("word_bytes") == W2_TOTAL_WORDS * 8, "word bytes")
    need(meta.get("sha256") == W2_ELF_SHA256, "ELF sha mismatch")
    need(meta.get("plan_sha256") == W2_PLAN_SHA256, "plan sha mismatch")
    need(meta.get("input_bytes") == W2_INPUT_BYTES, "input bytes")
    need(meta.get("expected_bytes") == W2_EXPECTED_BYTES, "expected bytes")
    need(meta.get("compare_bytes") == W2_COMPARE_BYTES, "compare bytes")
    need(meta.get("valid_output_bytes") == W2_VALID_OUTPUT_BYTES,
         "valid output bytes")
    need(meta.get("output_bytes") == W2_OUTPUT_BYTES, "output bytes")
    need(meta.get("input_seed") is None, "input seed must be null (no RNG)")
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
        need(pw.get("geometry", {}).get(key) == W2_TMA_GEOMETRY[key],
             "plan geometry %s" % key)
    wb = meta.get("word_binding", {})
    need(wb.get("word_count") == W2_TOTAL_WORDS, "word_binding count")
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
    return issues


def probe_w2_contract(meta: dict) -> dict[str, Any]:
    return {
        "name": W2_CONTRACT_NAME,
        "probe": W2_PROBE,
        "device_verified": False,
        "validator": "tools/xmnpu_guard.py plan --summary --elf-root",
        "elf_sha256": W2_ELF_SHA256,
        "plan_sha256": W2_PLAN_SHA256,
        "input_seed": W2_INPUT_SEED,
        "input_bytes": W2_INPUT_BYTES,
        "expected_bytes": W2_EXPECTED_BYTES,
        "compare_bytes": W2_COMPARE_BYTES,
        "valid_output_bytes": W2_VALID_OUTPUT_BYTES,
        "output_bytes": W2_OUTPUT_BYTES,
        "word_count": W2_TOTAL_WORDS,
        "word_bytes": W2_TOTAL_WORDS * 8,
        "semantics": meta.get("semantics"),
        "oracle": meta.get("oracle"),
        "geometry": meta.get("geometry"),
        "risks": meta.get("risks"),
        "result_matrix": meta.get("result_matrix"),
        "sha256": {
            "elf": meta.get("sha256"),
            "plan": meta.get("plan_sha256"),
            "input": meta.get("input_sha256"),
            "expected": meta.get("expected_sha256"),
            "meta": _sha(json.dumps(meta, indent=2, sort_keys=True).encode()),
        },
    }


def build_probe_w2_variant() -> tuple[bytes, bytes, bytes, str, dict]:
    elfb, words = build_probe_w2_elf()
    elf_sha = _sha(elfb)
    if W2_ELF_SHA256.startswith("PLACEHOLDER"):
        raise ProbeW2Error("W2_ELF_SHA256 is not pinned yet")
    if elf_sha != W2_ELF_SHA256:
        raise ProbeW2Error("W2 ELF sha256 %s != pinned %s"
                           % (elf_sha, W2_ELF_SHA256))
    if len(words) != W2_TOTAL_WORDS:
        raise ProbeW2Error("W2 word count %d != %d"
                           % (len(words), W2_TOTAL_WORDS))
    word_issues = check_probe_w2_words(words)
    if word_issues:
        raise ProbeW2Error("W2 word check failed: "
                           + "; ".join(word_issues))
    geo_issues = check_probe_w2_geometry()
    if geo_issues:
        raise ProbeW2Error("W2 geometry check failed: "
                           + "; ".join(geo_issues))
    xb = make_probe_w2_input()
    yb = simulate_probe_w2(xb).astype("<f4").tobytes()
    if len(yb) != W2_EXPECTED_BYTES:
        raise ProbeW2Error("expected bytes %d != %d"
                           % (len(yb), W2_EXPECTED_BYTES))
    elf_name = elf_name_for_sha(elf_sha)
    plan = gen_probe_w2_plan(elf_name)
    plan_issues = check_probe_w2_plan(plan, elf_name)
    if plan_issues:
        raise ProbeW2Error("W2 plan check failed: "
                           + "; ".join(plan_issues))
    plan_sha = _sha(plan.encode())
    if W2_PLAN_SHA256.startswith("PLACEHOLDER"):
        raise ProbeW2Error("W2_PLAN_SHA256 is not pinned yet")
    if plan_sha != W2_PLAN_SHA256:
        raise ProbeW2Error("W2 plan sha256 %s != pinned reviewed %s"
                           % (plan_sha, W2_PLAN_SHA256))
    meta = _probe_w2_meta(elfb, xb, yb, plan, words)
    meta_issues = probe_w2_check_contract_meta(meta)
    if meta_issues:
        raise ProbeW2Error("W2 meta check failed: "
                           + "; ".join(meta_issues))
    before = json.loads(json.dumps(meta))
    meta["contract"] = probe_w2_contract(meta)
    after = json.loads(json.dumps(meta))
    if before["sha256"] != after["sha256"] or \
            before["plan_sha256"] != after["plan_sha256"]:
        raise ProbeW2Error("contract digest changed on round trip")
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


def _write_probe_w2_files(out_dir: str, meta: dict, elfb: bytes,
                          xb: bytes, yb: bytes, plan: str) -> None:
    payloads = _artifact_payloads(meta, elfb, xb, yb, plan)
    for name, data in payloads.items():
        with open(os.path.join(out_dir, name), "wb") as fh:
            fh.write(data)


def check_probe_w2_artifacts(out_dir: str | None = None) -> list[str]:
    out_dir = out_dir or W2_DIR_DEFAULT
    issues: list[str] = []
    if not os.path.isdir(out_dir):
        return ["artifact directory missing: %s" % out_dir]
    try:
        elfb, xb, yb, plan, meta = build_probe_w2_variant()
    except ProbeW2Error as e:
        return ["W2 build failed: %s" % e]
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


def emit_probe_w2(out_dir: str | None = None) -> dict:
    out_dir = out_dir or W2_DIR_DEFAULT
    os.makedirs(out_dir, exist_ok=True)
    elfb, xb, yb, plan, meta = build_probe_w2_variant()
    _write_probe_w2_files(out_dir, meta, elfb, xb, yb, plan)
    payloads = _artifact_payloads(meta, elfb, xb, yb, plan)
    names = sorted(payloads)
    lines = ["%s  %s" % (_sha(payloads[n]), n) for n in names]
    with open(os.path.join(out_dir, "SHA256SUMS"), "w") as fh:
        fh.write("\n".join(lines) + "\n")
    return meta


def load_probe_w2_meta(out_dir: str | None = None) -> dict:
    path = os.path.join(out_dir or W2_DIR_DEFAULT, "meta.json")
    with open(path) as fh:
        return json.load(fh)


def _summary(meta: dict) -> str:
    return (
        "AB2bW2 words=%d word_bytes=%d kernel=%s elf=%s sha256=%s plan=%s "
        "plan_sha256=%s input_sha256=%s expected_sha256=%s input_bytes=%d "
        "expected_bytes=%d compare_bytes=%d dispatch=%d B_window=[%s,%s) "
        "B_box=0x%x"
        % (meta["words"], meta["word_bytes"], meta["kernel"],
           meta["elf_name"], meta["sha256"], meta["plan_name"],
           meta["plan_sha256"], meta["input_sha256"],
           meta["expected_sha256"], meta["input_bytes"],
           meta["expected_bytes"], meta["compare_bytes"],
           meta["plan"]["dispatch"], meta["geometry"]["B"]["window_start"],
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
        description="P2-AB2b-W2: B box rows=8 + dispatch=2, K=1 single-round "
                    "3-descriptor f32 offline probe (device NOT RUN)")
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
                    help="output directory (default: %s)" % W2_DIR_DEFAULT)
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
            meta = emit_probe_w2(args.out_dir)
        elif args.check:
            out_dir = args.out_dir or W2_DIR_DEFAULT
            issues = check_probe_w2_artifacts(out_dir)
            if issues:
                print("AB2bW2 CHECK: FAIL (%d issues)" % len(issues))
                for issue in issues:
                    print("  - " + issue)
                return 1
            meta = load_probe_w2_meta(out_dir)
            print("AB2bW2 CHECK: OK (artifacts/recipe)")
            rc, guard_out = _run_guard(out_dir, meta)
            if guard_out:
                print(guard_out, end="" if guard_out.endswith("\n") else "\n")
            ok = (rc == 0
                  and re.search(r"PASS \(strict=True errors=0\b",
                                guard_out) is not None)
            if not ok:
                print("AB2bW2 GUARD: FAIL (strict precheck)")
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
                print("AB2bW2 GUARD: FAIL (--no-waiver negative != 11)")
                return 1
            print("AB2bW2 GUARD: PASS (strict precheck; --no-waiver "
                  "negative=11 FAIL; contract=%s)" % W2_CONTRACT_NAME)
        elif args.dry_run:
            _, _, _, _, meta = build_probe_w2_variant()
            print("AB2bW2 DRY-RUN: OK (built in memory; no files written, "
                  "no adb)")
        elif args.list:
            meta = load_probe_w2_meta(args.out_dir)
        else:
            _, _, _, _, meta = build_probe_w2_variant()
    except (ProbeW2Error, OSError, ValueError) as e:
        print("AB2bW2 ERROR: %s" % e, file=sys.stderr)
        return 1
    print(_summary(meta))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
