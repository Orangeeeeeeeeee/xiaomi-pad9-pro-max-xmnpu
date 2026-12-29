#!/usr/bin/env python3
"""P2-AB2b-M8N: offline 3-descriptor B box rows=8 / K=8 static-unroll probe.

Implements the preferred AB2b-M8N design in
notes/xmnpu-p2-ab2b-window-design.md, resolved against the real AB2a/DemoAdd
sources and the assembler:

  * 3-descriptor DemoAdd template ABI (3 TMA + 3 u32:0; TMA slots 0/2/4,
    u32 slots 6/7/8), A/C geometry unchanged
    (A/C: ``512,1,1:512,8,1,1:512,1,1,1``), B geometry
    ``512,8,1:512,8,1,1:512,8,1,1`` (box8 = 512*8*4 = 0x4000 B);
    launch block=512 dispatch=1 traversal=0 shared=0x20000.
  * A window [0x0000,0x0800), C window [0x4000,0x4800) unchanged;
    B window moved from 0x2000 to 0x8000 -> [0x8000,0xC000), so B/A/C
    windows are pairwise disjoint and B end 0xC000 < shared 0x20000.
  * f00/f10 control words unchanged: A f00=0x1b010, B f00=0x10,
    C f10=0x1006.  Only the B ``d2000f01`` window immediate changes
    (0x2000 -> 0x8000), plus the body B base immediates.
  * Body: stock DemoAdd prefix (55 words) + ramp setup + acc=+0.0f +
    8 unrolled rounds k=0..7 (A[0,k] T=9 4-byte uniform scalar, B[k,:]
    T=2 vector at zmm window 0x8000+0x800*k, sync4 low=0, MUL, ADD) +
    stock C store (a20 T=0 reg1, sync7, sync3), then stock suffix (44
    words) and NOP padding to exactly 192 words (1536 B).  No FMA, no
    loop/back-edge, no d02/13, no d4c/02.

Input/oracle (seed 20261230):
  A[0,k] = 2^k for k=0..7 (rest zero); B0[512] = fixed-seed standard
  normal with explicit edge lanes (-0.0, 2.0, 1e-10, -1e-10, 1e-20,
  lane511=1e20); B[k,i] = (k+1) * B0[i] rounded to f32.  The CPU oracle
  uses two separate f32 roundings per k in k=0..7 order:
      prod = rn(A[0,k] * B[k,i]); acc = rn(acc + prod), acc0 = +0.0f.
  Only C row 0 (2048 B) is defined and compared.

Offline only: this module never touches the device and never runs the
device runner.  The new exact plan/ELF contract
``tma_probe_ab2b_m8k8_f32_plan`` is registered in tools/xmnpu_guard.py; old
contracts, thresholds, waiver rules and SHA sets are unchanged.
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


class ProbeAB2bError(Exception):
    """AB2b-M8N recipe or artifact error."""


AB2B_DIR_DEFAULT = os.path.join("artifacts", "xmnpu", "p2gemm_static",
                                "ab2b_m8n")
AB2B_STAGE = "P2-AB2b-M8N"
AB2B_PROBE = "P2-AB2b-M8N"
AB2B_TEMPLATE = "tma_probe_ab2b_m8k8_f32"
AB2B_CONTRACT_NAME = "tma_probe_ab2b_m8k8_f32_plan"
AB2B_KERNEL = "ProbeAb2bM8K8N512F32"
AB2B_MODULE = "probe_p2_ab2b_m8n.mida"
AB2B_STEM = "tma_ab2b_m8n_m8k8n512"
AB2B_ELF_TOKEN = "probe_ProbeAb2bM8K8N512F32_fa430f5545.elf"

# Pinned once the reviewed generator is frozen (collision-checked below).
AB2B_ELF_SHA256 = (
    "fa430f55455a38d7edcec9c1e3f64982593b36ff13f710eeb6b13f945ea5ceda")
AB2B_PLAN_SHA256 = (
    "4293a6750d4421b7ee368d6cf87bf7e2bea829434bb46cbac8461d93f8c41ff5")

# Geometry / bytes (f32 = 4 B).
AB2B_WIDTH = 512
AB2B_ELEM_BYTES = 4
AB2B_K = 8
AB2B_ROW_BYTES = AB2B_WIDTH * AB2B_ELEM_BYTES                # 0x800
AB2B_A_TENSOR_ROWS = 8
AB2B_A_BOX_ROWS = 1
AB2B_B_TENSOR_ROWS = 8
AB2B_B_BOX_ROWS = 8
AB2B_C_TENSOR_ROWS = 8
AB2B_C_BOX_ROWS = 1
AB2B_A_BOX_BYTES = AB2B_WIDTH * AB2B_A_BOX_ROWS * AB2B_ELEM_BYTES  # 0x800
AB2B_B_BOX_BYTES = AB2B_WIDTH * AB2B_B_BOX_ROWS * AB2B_ELEM_BYTES  # 0x4000
AB2B_C_BOX_BYTES = AB2B_WIDTH * AB2B_C_BOX_ROWS * AB2B_ELEM_BYTES  # 0x800

AB2B_A_WINDOW_START = 0x0000
AB2B_A_WINDOW_END = AB2B_A_WINDOW_START + AB2B_A_BOX_BYTES   # 0x0800
AB2B_B_WINDOW_START = 0x8000       # moved from AB2a/Probe-A 0x2000
AB2B_B_WINDOW_END = AB2B_B_WINDOW_START + AB2B_B_BOX_BYTES   # 0xC000
AB2B_C_WINDOW_START = 0x4000       # unchanged
AB2B_C_WINDOW_END = AB2B_C_WINDOW_START + AB2B_C_BOX_BYTES   # 0x4800
AB2B_SHARED = 0x20000
AB2B_STOCK_B_WINDOW_START = 0x2000

# Buffers: exactly AB2a's layout; only plan geometry and kernel change.
AB2B_A_BYTES = 16384
AB2B_B_BYTES = 16384
AB2B_C_BYTES = 16384
AB2B_INPUT_BYTES = AB2B_A_BYTES + AB2B_B_BYTES              # 32768
AB2B_EXPECTED_BYTES = AB2B_C_BYTES                          # 16384 (8 rows)
AB2B_COMPARE_BYTES = AB2B_EXPECTED_BYTES
AB2B_VALID_OUTPUT_BYTES = AB2B_EXPECTED_BYTES

# Stable 8-node layout: node d gets its own A/C row subbuffer (2048 B) and
# all nodes share one B subbuffer (8x512 f32 = 16384 B).
AB2B_M_ROWS = 8
AB2B_NODE_COUNT = 8
AB2B_NODE_BYTES = AB2B_ROW_BYTES                            # 0x800
AB2B_B_OFFSET_IN_AB = AB2B_M_ROWS * AB2B_NODE_BYTES         # 16384

AB2B_DISPATCH = 1
AB2B_BLOCK = 512
AB2B_LAUNCH = "block=512 dispatch=1 traversal=0 shared=0x20000"
AB2B_SLOT_TOTAL = 6
AB2B_DESC_SLOTS = (0, 2, 4)
AB2B_U32_SLOTS = (6, 7, 8)
AB2B_INPUT_SEED = AB2.AB2_INPUT_SEED              # 20261230

AB2B_TMA_GEOMETRY = {
    "a": "512,1,1:512,8,1,1:512,1,1,1",
    "b": "512,8,1:512,8,1,1:512,8,1,1",
    "c": "512,1,1:512,8,1,1:512,1,1,1",
}
def _plan_args_for_row(d: int) -> tuple[str, ...]:
    return (
        "tma:a%d:3:0:%s" % (d, AB2B_TMA_GEOMETRY["a"]),
        "tma:b:3:1:" + AB2B_TMA_GEOMETRY["b"],
        "tma:c%d:3:2:%s" % (d, AB2B_TMA_GEOMETRY["c"]),
        "u32:0",
        "u32:0",
        "u32:0",
    )


AB2B_PLAN_ARGS_BY_ROW = tuple(
    _plan_args_for_row(d) for d in range(AB2B_NODE_COUNT))
AB2B_PLAN_ARGS = AB2B_PLAN_ARGS_BY_ROW[0]
AB2B_PLAN_BUFFER_LINES = (
    "buf ab %d zero" % AB2B_INPUT_BYTES,
    *("subbuf a%d ab %d %d" % (d, d * AB2B_NODE_BYTES, AB2B_NODE_BYTES)
      for d in range(AB2B_NODE_COUNT)),
    "subbuf b ab %d %d" % (AB2B_B_OFFSET_IN_AB, AB2B_B_BYTES),
    "buf c %d zero" % AB2B_C_BYTES,
    *("subbuf c%d c %d %d" % (d, d * AB2B_NODE_BYTES, AB2B_NODE_BYTES)
      for d in range(AB2B_NODE_COUNT)),
)
AB2B_MARKER = "P2-AB2b-M8N"
AB2B_COMMENT_LINES = (
    "# xmnpu P2-AB2b-M8N: 8 dispatch=1 nodes on one ELF; each node d binds "
    "A row d (box1) and C row d (box1), all share one B box8 (0x4000 B); "
    "K=8 static unroll (device_verified=false)",
    "# DemoAdd 3-desc ABI unchanged: 3 TMA (slots 0/2/4) + 3 u32:0 "
    "(slots 6/7/8); A/C geometry 512x1 box / 512x8 tensor unchanged",
    "# B TMA geometry changes to %s; B window moved 0x2000 -> 0x8000 "
    "[0x8000,0xC000), C [0x4000,0x4800), A [0x0000,0x0800)" % AB2B_TMA_GEOMETRY["b"],
    "# f00/f10 unchanged: A f00=0x1b010, B f00=0x10, C f10=0x1006; only B "
    "d2000f01 window immediate and body B base immediates move",
    "# body: 8 unrolled rounds k=0..7, A[0,k]=2^k T=9, B[k,:] T=2, sync4 "
    "low=0, MUL, ADD (no FMA); 192 words total; 8 nodes write C rows 0..7",
    "# node d: subbuf a<d> = ab+d*2048, subbuf c<d> = c+d*2048, shared "
    "subbuf b = ab+16384 (16384 B); compare C 16384 B",
    "# launch per node: block=512 dispatch=1 traversal=0 shared=0x20000; "
    "device NOT RUN (a single device window requires separate lead+user "
    "approval)",
)

# Exact word positions in the new 192-word kernel.
AB2B_PREFIX_WORDS_COUNT = 55
AB2B_BODY_START = 55
AB2B_BODY_WORDS_COUNT = 2 + 1 + AB2B_K * 8 + 5          # 72
AB2B_SUFFIX_START = AB2B_BODY_START + AB2B_BODY_WORDS_COUNT  # 127
AB2B_TOTAL_WORDS = 192
AB2B_PAD_START = AB2B_SUFFIX_START + 44                  # 171
AB2B_PAD_WORDS = AB2B_TOTAL_WORDS - AB2B_PAD_START       # 21

AB2B_W_B_WINDOW = A.movi_s(0, 0x8000)
AB2B_W_NOP = A.nop()

AB2B_ROUND_WORDS = 8
AB2B_SYNC4_OFFSET = 5          # inside each 8-word round
AB2B_MUL_OFFSET = 6
AB2B_ADD_OFFSET = 7
AB2B_A00_T9_OFFSET = 1
AB2B_A00_T2_OFFSET = 4


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _opcode(w: int) -> int:
    return (w >> 52) & 0xFFF


def _b4(w: int) -> int:
    return (w >> 32) & 0xFF


def _low(w: int) -> int:
    return w & 0xFFFFFFFF


def check_probe_ab2b_geometry() -> list[str]:
    """Verify the static geometry/window contract (no device evidence)."""
    issues: list[str] = []
    if AB2B_B_BOX_BYTES != 512 * 8 * 4:
        issues.append("B box bytes %#x != 0x4000" % AB2B_B_BOX_BYTES)
    if AB2B_B_BOX_BYTES != 0x4000:
        issues.append("B box bytes %#x != 0x4000" % AB2B_B_BOX_BYTES)
    if AB2B_B_WINDOW_START != 0x8000:
        issues.append("B window start %#x != 0x8000" % AB2B_B_WINDOW_START)
    if AB2B_B_WINDOW_END != 0xC000:
        issues.append("B window end %#x != 0xC000" % AB2B_B_WINDOW_END)
    if AB2B_C_WINDOW_START != 0x4000 or AB2B_C_WINDOW_END != 0x4800:
        issues.append("C window changed: [%#x,%#x)"
                      % (AB2B_C_WINDOW_START, AB2B_C_WINDOW_END))
    if AB2B_A_WINDOW_START != 0 or AB2B_A_WINDOW_END != 0x800:
        issues.append("A window changed: [%#x,%#x)"
                      % (AB2B_A_WINDOW_START, AB2B_A_WINDOW_END))
    if AB2B_B_WINDOW_END >= AB2B_SHARED:
        issues.append("B window end %#x >= shared %#x"
                      % (AB2B_B_WINDOW_END, AB2B_SHARED))
    windows = (
        ("A", AB2B_A_WINDOW_START, AB2B_A_WINDOW_END),
        ("B", AB2B_B_WINDOW_START, AB2B_B_WINDOW_END),
        ("C", AB2B_C_WINDOW_START, AB2B_C_WINDOW_END),
    )
    for i in range(len(windows)):
        for j in range(i + 1, len(windows)):
            n1, s1, e1 = windows[i]
            n2, s2, e2 = windows[j]
            if max(s1, s2) < min(e1, e2):
                issues.append("windows %s [%#x,%#x) and %s [%#x,%#x) "
                              "overlap" % (n1, s1, e1, n2, s2, e2))
    if AB2B_B_WINDOW_START == AB2B_STOCK_B_WINDOW_START:
        issues.append("B window did not move from stock 0x2000")
    # Buffer layout (unchanged AB2a): A+B fit in ab, C separate, no overlap
    # between the parent buffer and c.
    if AB2B_A_BYTES + AB2B_B_BYTES != AB2B_INPUT_BYTES:
        issues.append("A+B bytes != input bytes")
    if AB2B_A_BYTES < AB2B_A_BOX_BYTES:
        issues.append("A subbuf too small")
    if AB2B_B_BYTES < AB2B_B_BOX_BYTES:
        issues.append("B subbuf too small")
    if AB2B_C_BYTES < AB2B_C_BOX_BYTES:
        issues.append("C buffer too small")
    if AB2B_NODE_COUNT != AB2B_M_ROWS or AB2B_NODE_COUNT != 8:
        issues.append("node count %d != 8 rows" % AB2B_NODE_COUNT)
    if AB2B_NODE_BYTES != AB2B_A_BOX_BYTES or AB2B_NODE_BYTES != 2048:
        issues.append("node row bytes %d != 2048" % AB2B_NODE_BYTES)
    if AB2B_M_ROWS * AB2B_NODE_BYTES != AB2B_A_BYTES:
        issues.append("8 A rows do not fill A buffer")
    if AB2B_B_OFFSET_IN_AB != AB2B_A_BYTES:
        issues.append("B subbuffer offset %d != A bytes %d"
                      % (AB2B_B_OFFSET_IN_AB, AB2B_A_BYTES))
    if len(AB2B_PLAN_BUFFER_LINES) != 2 + 2 * AB2B_NODE_COUNT + 1:
        issues.append("plan buffer/sub line count %d"
                      % len(AB2B_PLAN_BUFFER_LINES))
    if AB2B_EXPECTED_BYTES != AB2B_M_ROWS * AB2B_ROW_BYTES:
        issues.append("expected bytes %d != 8 rows" % AB2B_EXPECTED_BYTES)
    # Boxes must fit inside their declared subbuf/buffer sizes.
    if AB2B_B_BOX_BYTES != 0x4000 or AB2B_B_BOX_BYTES > AB2B_B_BYTES:
        issues.append("B box does not fit B subbuf")
    return issues


def check_probe_ab2b_words(words) -> list[str]:
    """Structural + exact check of the 192-word AB2b-M8N kernel."""
    issues: list[str] = []
    ws = list(words)
    if len(ws) != AB2B_TOTAL_WORDS:
        return ["word count %d != %d" % (len(ws), AB2B_TOTAL_WORDS)]
    stock = list(AB2.AB2_STOCK_WORDS)
    prefix = list(AB2.AB2_PREFIX_WORDS)
    # ---- prefix: exact stock prefix except B window word 48 ------------
    exp_prefix = list(prefix)
    if exp_prefix[48] != 0xD2000F0100002000:
        issues.append("stock B window word[48] changed unexpectedly")
    exp_prefix[48] = AB2B_W_B_WINDOW
    if ws[:55] != exp_prefix:
        for i in range(55):
            if ws[i] != exp_prefix[i]:
                issues.append("prefix word[%d]=%#018x != %#018x"
                              % (i, ws[i], exp_prefix[i]))
        if not any("prefix word" in x for x in issues):
            issues.append("prefix differs from stock with B window 0x8000")
    # ---- f00 / f10 / windows explicit binding ---------------------------
    # C window/f10 positions: stock 94/95 -> +59 shift = 153/154.
    key_words = (
        ("A_f00", 34, 0xF00000000001B010),
        ("B_window", 48, 0xD2000F0100008000),
        ("B_f00", 49, 0xF000000000000010),
        ("C_window", 153, 0xD2001F0100004000),
        ("C_f10", 154, 0xF100000000001006),
    )
    for name, idx, expect in key_words:
        if ws[idx] != expect:
            issues.append("%s word[%d]=%#018x != %#018x"
                          % (name, idx, ws[idx], expect))
    if ws[48] != A.movi_s(0, 0x8000):
        issues.append("B window word is not movi_s(0, 0x8000)")
    if ws[34] != stock[34] or ws[49] != stock[49]:
        issues.append("A/B f00 word changed from stock")
    if ws[153] != stock[94] or ws[154] != stock[95]:
        issues.append("C window/f10 word changed from stock")
    # ---- body: ramp setup, acc, 8 exact rounds, store ----------------
    exp_body: list[int] = [stock[55], stock[56], AB2.AB2_W_ACC0]
    for k in range(AB2B_K):
        exp_body.extend([
            A.movi_v(9, 4 * k),
            AB2.AB2_W_A00_A,
            A.movi_v(2, 0x8000 + 0x800 * k),
            AB2.AB2_W_B_CFG,
            AB2.AB2_W_A00_B,
            AB2.AB2_W_SYNC4_LOW0,
            AB2.AB2_W_MUL,
            AB2.AB2_W_ADD,
        ])
    exp_body.extend([
        AB2.AB2_W_STORE_BASE,
        AB2.AB2_W_STORE_CFG,
        AB2.AB2_W_A20,
        AB2.AB2_W_SYNC7,
        AB2.AB2_W_SYNC3,
    ])
    if len(exp_body) != AB2B_BODY_WORDS_COUNT:
        issues.append("internal body length %d != %d"
                      % (len(exp_body), AB2B_BODY_WORDS_COUNT))
    body = ws[AB2B_BODY_START:AB2B_SUFFIX_START]
    if body != exp_body:
        for i, (got, exp) in enumerate(zip(body, exp_body)):
            if got != exp:
                issues.append("body[%d] (word %d)=%#018x != %#018x"
                              % (i, AB2B_BODY_START + i, got, exp))
        if len(body) != len(exp_body):
            issues.append("body length %d != %d"
                          % (len(body), len(exp_body)))
    # Derived structural checks independent of expected-array equality.
    def count_op(seq, op, b4v=None):
        n = 0
        for w in seq:
            if _opcode(w) == op and (b4v is None or _b4(w) == b4v):
                n += 1
        return n

    if count_op(body, 0xA00) != 16:
        issues.append("body a00 count %d != 16 (8x T=9 + 8x T=2)"
                      % count_op(body, 0xA00))
    if count_op(body, 0x602, 0x00) != 8:
        issues.append("body MUL count %d != 8"
                      % count_op(body, 0x602, 0x00))
    if count_op(body, 0x602, 0x01) != 8:
        issues.append("body ADD count %d != 8"
                      % count_op(body, 0x602, 0x01))
    def count_sync(seq, sync_id, b4v=0x01):
        return sum(1 for w in seq if _opcode(w) == 0xD60 and _b4(w) == b4v
                   and ((w >> 40) & 0xF) == sync_id)

    if count_sync(body, 0x4) != 8:
        issues.append("body sync4 count %d != 8" % count_sync(body, 0x4))
    if count_sync(body, 0x7) != 1 or count_sync(body, 0x3, 0x02) != 1:
        issues.append("body store sync7/sync3 count mismatch")
    if count_op(body, 0xA20, 0x00) != 1:
        issues.append("body a20 T=0 store count %d != 1"
                      % count_op(body, 0xA20, 0x00))
    # A scalar T=9 appears exactly once per round, before T=2; B base k.
    for k in range(AB2B_K):
        base = AB2B_BODY_START + 3 + 8 * k
        if ws[base + AB2B_A00_T9_OFFSET] != AB2.AB2_W_A00_A:
            issues.append("round %d A T=9 word mismatch" % k)
        if ws[base + AB2B_A00_T2_OFFSET] != AB2.AB2_W_A00_B:
            issues.append("round %d B T=2 word mismatch" % k)
        if ws[base] != A.movi_v(9, 4 * k):
            issues.append("round %d A offset word mismatch" % k)
        if ws[base + 2] != A.movi_v(2, 0x8000 + 0x800 * k):
            issues.append("round %d B base word mismatch" % k)
        if ws[base + 5] != AB2.AB2_W_SYNC4_LOW0:
            issues.append("round %d sync4 low=0 mismatch" % k)
        if ws[base + 6] != AB2.AB2_W_MUL:
            issues.append("round %d MUL mismatch" % k)
        if ws[base + 7] != AB2.AB2_W_ADD:
            issues.append("round %d ADD mismatch" % k)
    # No forbidden control flow / descriptor words / loop counters.
    for idx, w in enumerate(ws):
        if _opcode(w) == 0xD02 and _b4(w) == 0x13:
            issues.append("forbidden d02/13 at word %d" % idx)
        if _opcode(w) == 0xD4C and _b4(w) == 0x02:
            issues.append("forbidden d4c/02 back-edge at word %d" % idx)
        if _opcode(w) == 0xD54 and _b4(w) == 0x02:
            issues.append("forbidden d54/02 at word %d" % idx)
        if _opcode(w) == 0xD40 and _b4(w) == 0x01 and idx != 156:
            issues.append("unexpected exit word at %d" % idx)
    if _opcode(ws[156]) != 0xD40 or _b4(ws[156]) != 0x01:
        issues.append("exit word not at 156")
    # d44 positions (stock 12 and shifted 75+56=131), forward targets.
    if ws[12] != stock[12]:
        issues.append("d44 word[12] changed")
    if ws[131] != stock[72]:
        issues.append("d44 word[131]=%#018x != stock[72]=%#018x"
                      % (ws[131], stock[72]))
    # markers (stock 54 and shifted 68+59=127) and suffix exact.
    if ws[54] != stock[54] or ws[127] != stock[68]:
        issues.append("D4C/06 markers changed")
    suffix = ws[AB2B_SUFFIX_START:AB2B_PAD_START]
    if suffix != list(AB2.AB2_SUFFIX_WORDS):
        for i, (got, exp) in enumerate(zip(suffix,
                                           list(AB2.AB2_SUFFIX_WORDS))):
            if got != exp:
                issues.append("suffix[%d] (word %d)=%#018x != %#018x"
                              % (i, AB2B_SUFFIX_START + i, got, exp))
    # padding: exactly 21 extra NOPs + stock tail NOPs 157..170.
    for idx in range(157, 192):
        if ws[idx] != AB2B_W_NOP:
            issues.append("expected NOP at word %d, got %#018x"
                          % (idx, ws[idx]))
    if ws[AB2B_PAD_START:AB2B_TOTAL_WORDS] != [AB2B_W_NOP] * AB2B_PAD_WORDS:
        issues.append("padding block not all NOP")
    return issues


# ---------------------------------------------------------------------------
# Words / ELF
# ---------------------------------------------------------------------------

def build_probe_ab2b_words() -> list[int]:
    """Build the 192-word AB2b-M8N kernel (prefix + body + suffix + pad)."""
    words = list(AB2.AB2_PREFIX_WORDS)
    if len(words) != AB2B_PREFIX_WORDS_COUNT:
        raise ProbeAB2bError("AB2a prefix length %d != %d"
                             % (len(words), AB2B_PREFIX_WORDS_COUNT))
    # Move the B window 0x2000 -> 0x8000; nothing else in the prefix changes.
    if words[48] != 0xD2000F0100002000:
        raise ProbeAB2bError("unexpected stock B window word %#x" % words[48])
    words[48] = AB2B_W_B_WINDOW
    # Body: stock dtype/ramp words, acc, 8 unrolled rounds, stock C store.
    words += [AB2.AB2_STOCK_WORDS[55], AB2.AB2_STOCK_WORDS[56],
              AB2.AB2_W_ACC0]
    for k in range(AB2B_K):
        words += [
            A.movi_v(9, 4 * k),              # A[0,k] byte offset in A box
            AB2.AB2_W_A00_A,                 # T=9 uniform 4-byte A scalar
            A.movi_v(2, 0x8000 + 0x800 * k),  # B[k,:] window base
            AB2.AB2_W_B_CFG,                 # v2 = v0 + v2 (4-byte ramp)
            AB2.AB2_W_A00_B,                 # T=2 B vector load
            AB2.AB2_W_SYNC4_LOW0,            # wait for both loads
            AB2.AB2_W_MUL,                   # v2 = v2 * v3
            AB2.AB2_W_ADD,                   # v1 = v1 + v2 (no FMA)
        ]
    words += [
        AB2.AB2_W_STORE_BASE,                # store base 0x4000 (C window)
        AB2.AB2_W_STORE_CFG,
        AB2.AB2_W_A20,                       # a20 T=0 reg1: store C row0
        AB2.AB2_W_SYNC7,
        AB2.AB2_W_SYNC3,
    ]
    words += list(AB2.AB2_SUFFIX_WORDS)
    if len(words) > AB2B_TOTAL_WORDS:
        raise ProbeAB2bError("AB2b raw word count %d > %d"
                             % (len(words), AB2B_TOTAL_WORDS))
    words += [AB2B_W_NOP] * (AB2B_TOTAL_WORDS - len(words))
    if len(words) != AB2B_TOTAL_WORDS:
        raise ProbeAB2bError("AB2b-M8N word count %d != %d"
                             % (len(words), AB2B_TOTAL_WORDS))
    issues = check_probe_ab2b_words(words)
    if issues:
        raise ProbeAB2bError("AB2b-M8N word check failed: " + "; ".join(issues))
    return words


def build_probe_ab2b_elf() -> tuple[bytes, list[int]]:
    """Build the ELF for the new 192-word kernel and verify metadata."""
    words = build_probe_ab2b_words()
    asm = A.Asm()
    asm.words_raw(words)
    kd = A.kernel_def(
        AB2B_KERNEL, asm, sreg=AB2.AB2_SREG, vreg=AB2.AB2_VREG,
        arg=AB2.AB2_KERNEL_ARG, dsmem=AB2.AB2_DSMEM_BYTES,
        abi=AB2.AB2_ABI, info=AB2.AB2_KERNEL_INFO,
        control_raw=AB2.AB2_CONTROL_RAW, mode_raw=AB2.AB2_MODE_RAW,
        align=128,
    )
    if len(kd.text) != AB2B_TOTAL_WORDS * 8:
        raise ProbeAB2bError("kernel text length %d != %d"
                             % (len(kd.text), AB2B_TOTAL_WORDS * 8))
    if kd.text != b"".join(struct.pack("<Q", w) for w in words):
        raise ProbeAB2bError("kernel text bytes differ from AB2b-M8N words")
    mbuild = E.MidaElf(module_name=AB2B_MODULE)
    mbuild.syms = [
        E.Sym("", 0, 0, "undef", 0, 0),
        E.Sym(AB2B_MODULE, 4, 0, "abs", 0, 0),
        E.Sym(AB2B_KERNEL, 0x12, 0, "ktext:" + AB2B_KERNEL, 0,
              len(kd.text)),
        E.Sym("llvm.xmnpu.kernel.%s.dsmem" % AB2B_KERNEL, 0x01, 0,
              "bss", 0, AB2.AB2_DSMEM_BYTES),
    ]
    mbuild.kernels = [
        E.Kernel(name=kd.name, text=kd.text, abi=kd.abi, info=kd.info,
                 arg=kd.arg, dsmem=kd.dsmem)
    ]
    elfb = mbuild.build()
    m = E.MidaElf.parse(elfb)
    if len(m.kernels) != 1 or m.kernels[0].name != AB2B_KERNEL:
        raise ProbeAB2bError("AB2b ELF kernel name mismatch")
    pk = m.kernels[0]
    if (pk.arg != AB2.AB2_KERNEL_ARG or pk.abi != AB2.AB2_ABI
            or pk.info != AB2.AB2_KERNEL_INFO
            or pk.dsmem != AB2.AB2_DSMEM_BYTES):
        raise ProbeAB2bError("AB2b ELF metadata mismatch")
    if len(pk.text) != AB2B_TOTAL_WORDS * 8:
        raise ProbeAB2bError("parsed kernel text length mismatch")
    return elfb, words


# ---------------------------------------------------------------------------
# Input / oracle
# ---------------------------------------------------------------------------

def make_probe_ab2b_input() -> bytes:
    """32768 B input: A(8x512 f32) || B(8x512 f32).

    A[d,k]=2^(d+k) for d=0..7, k=0..7 (row-distinguishing exact powers of
    two), all other A entries +0.0f.  B0 is the AB2a fixed-seed standard
    normal with explicit edge lanes; B[k,i] = rn_f32((k+1) * B0[i]).
    """
    rng = np.random.default_rng(AB2B_INPUT_SEED)
    b0 = rng.standard_normal(AB2B_WIDTH).astype(np.float32)
    for lane, value in AB2.AB2_B_EDGES:
        b0[lane] = np.float32(value)
    b0[AB2B_WIDTH - 1] = np.float32(AB2.AB2_B_LANE511)
    a = np.zeros((AB2B_M_ROWS, AB2B_WIDTH), dtype=np.float32)
    for d in range(AB2B_M_ROWS):
        for k in range(AB2B_K):
            a[d, k] = np.float32(2 ** (d + k))
    b = np.empty((AB2B_K, AB2B_WIDTH), dtype=np.float32)
    for k in range(AB2B_K):
        b[k] = np.multiply(np.float32(k + 1), b0, dtype=np.float32)
    raw = (np.ascontiguousarray(a.astype("<f4")).tobytes()
           + np.ascontiguousarray(b.astype("<f4")).tobytes())
    if len(raw) != AB2B_INPUT_BYTES:
        raise ProbeAB2bError("input bytes %d != %d"
                             % (len(raw), AB2B_INPUT_BYTES))
    return raw


def unpack_probe_ab2b(x) -> tuple[np.ndarray, np.ndarray]:
    if isinstance(x, np.ndarray):
        raw = x.tobytes()
    else:
        raw = bytes(x)
    if len(raw) != AB2B_INPUT_BYTES:
        raise ProbeAB2bError("input length %d != %d"
                             % (len(raw), AB2B_INPUT_BYTES))
    a = np.frombuffer(raw, dtype="<f4", count=AB2B_M_ROWS * AB2B_WIDTH,
                      offset=0).reshape(AB2B_M_ROWS, AB2B_WIDTH)
    b = np.frombuffer(raw, dtype="<f4", count=AB2B_K * AB2B_WIDTH,
                      offset=AB2B_A_BYTES).reshape(AB2B_K, AB2B_WIDTH)
    return a.astype(np.float32, copy=True), b.astype(np.float32, copy=True)


def simulate_probe_ab2b(x) -> np.ndarray:
    """CPU oracle for all C rows (8x512 f32) with separate f32 roundings.

    For d=0..7, i=0..511, k=0..7 in order:
        prod_k = rn_f32(A[d,k] * B[k,i])
        acc    = rn_f32(acc + prod_k),  acc0 = +0.0f
    No FMA, no reordering, no f64 accumulation.
    """
    a, b = unpack_probe_ab2b(x)
    acc = np.zeros((AB2B_M_ROWS, AB2B_WIDTH), dtype=np.float32)
    for d in range(AB2B_M_ROWS):
        for k in range(AB2B_K):
            prod = np.multiply(np.float32(a[d, k]), b[k],
                               dtype=np.float32)
            acc[d] = np.add(acc[d], prod, dtype=np.float32)
    return acc.astype(np.float32)


# ---------------------------------------------------------------------------
# Plan
# ---------------------------------------------------------------------------

def elf_name_for_sha(elf_sha: str) -> str:
    return "probe_%s_%s.elf" % (AB2B_KERNEL, elf_sha[:10])


def gen_probe_ab2b_plan(elf_name: str) -> str:
    lines = [
        *AB2B_COMMENT_LINES,
        *AB2B_PLAN_BUFFER_LINES,
    ]
    for d in range(AB2B_NODE_COUNT):
        args = " ".join("arg=" + a for a in AB2B_PLAN_ARGS_BY_ROW[d])
        lines.append("node n%d %s %s %s %s"
                     % (d, elf_name, AB2B_KERNEL, args, AB2B_LAUNCH))
    return "\n".join(lines) + "\n"


def check_probe_ab2b_plan(plan: str, elf_name: str | None = None) -> list[str]:
    """Exact-recipe plan check.  The reviewed plan SHA is pinned in meta."""
    issues: list[str] = []
    if elf_name is None:
        # Any single ELF name for this kernel is acceptable for syntax; the
        # exact ELF name is verified against the ELF SHA in build/guard.
        m = re.search(r"node n0 (\S+) %s " % re.escape(AB2B_KERNEL), plan)
        if not m:
            return ["plan has no node line for kernel %s" % AB2B_KERNEL]
        expected = gen_probe_ab2b_plan(m.group(1))
    else:
        expected = gen_probe_ab2b_plan(elf_name)
    if plan != expected:
        # Locate the first differing character for a useful diagnostic.
        n = min(len(plan), len(expected))
        pos = next((i for i in range(n) if plan[i] != expected[i]), n)
        issues.append("plan text differs from exact recipe at byte %d: "
                      "%r != %r" % (pos, plan[max(0, pos - 16):pos + 16],
                                    expected[max(0, pos - 16):pos + 16]))
    return issues


# ---------------------------------------------------------------------------
# Metadata / contract
# ---------------------------------------------------------------------------

def _probe_ab2b_plan_fields() -> dict[str, Any]:
    return {
        "dispatch": AB2B_DISPATCH,
        "node_count": AB2B_NODE_COUNT,
        "node_ids": ["n%d" % d for d in range(AB2B_NODE_COUNT)],
        "block": AB2B_BLOCK,
        "shared": "0x%x" % AB2B_SHARED,
        "traversal": 0,
        "geometry": dict(AB2B_TMA_GEOMETRY),
        "box_rows": {"a": AB2B_A_BOX_ROWS, "b": AB2B_B_BOX_ROWS,
                     "c": AB2B_C_BOX_ROWS},
        "tensor_rows": {"a": AB2B_A_TENSOR_ROWS,
                        "b": AB2B_B_TENSOR_ROWS,
                        "c": AB2B_C_TENSOR_ROWS},
        "args_by_row": [list(a) for a in AB2B_PLAN_ARGS_BY_ROW],
        "buffer_lines": list(AB2B_PLAN_BUFFER_LINES),
        "node_layout": {
            "A_row_d": "ab + d*%d (%d B each)" % (AB2B_NODE_BYTES,
                                                  AB2B_NODE_BYTES),
            "B_shared": "ab + %d (%d B)" % (AB2B_B_OFFSET_IN_AB,
                                            AB2B_B_BYTES),
            "C_row_d": "c + d*%d (%d B each)" % (AB2B_NODE_BYTES,
                                                 AB2B_NODE_BYTES),
        },
    }


def _probe_ab2b_geometry_fields() -> dict[str, Any]:
    return {
        "A": {"box_bytes": AB2B_A_BOX_BYTES,
              "window_start": "0x%04x" % AB2B_A_WINDOW_START,
              "window_end": "0x%04x" % AB2B_A_WINDOW_END},
        "B": {"box_bytes": AB2B_B_BOX_BYTES,
              "window_start": "0x%04x" % AB2B_B_WINDOW_START,
              "window_end": "0x%04x" % AB2B_B_WINDOW_END},
        "C": {"box_bytes": AB2B_C_BOX_BYTES,
              "window_start": "0x%04x" % AB2B_C_WINDOW_START,
              "window_end": "0x%04x" % AB2B_C_WINDOW_END},
        "shared": "0x%x" % AB2B_SHARED,
        "assertions": {
            "B_box_0x4000": AB2B_B_BOX_BYTES == 0x4000,
            "B_window_moved_to_0x8000": AB2B_B_WINDOW_START == 0x8000,
            "B_end_below_shared": AB2B_B_WINDOW_END < AB2B_SHARED,
            "B_below_C_window": AB2B_B_WINDOW_END > AB2B_C_WINDOW_START,
            "windows_pairwise_disjoint": not check_probe_ab2b_geometry(),
        },
    }


def _probe_ab2b_word_binding(words: list[int]) -> dict[str, Any]:
    key = {
        "A_f00": (34, 0xF00000000001B010),
        "B_window": (48, 0xD2000F0100008000),
        "B_f00": (49, 0xF000000000000010),
        "C_window": (153, 0xD2001F0100004000),
        "C_f10": (154, 0xF100000000001006),
        "d44_12": (12, 0xD44F7F0200000026),
        "d44_131": (131, 0xD44F7F0200000018),
        "marker_54": (54, 0xD4C00F0600000000),
        "marker_127": (127, 0xD4C00F0600000000),
        "exit_156": (156, 0xD400000100000000),
    }
    return {
        "word_count": len(words),
        "word_bytes": len(words) * 8,
        "prefix_words": AB2B_PREFIX_WORDS_COUNT,
        "body_words": AB2B_BODY_WORDS_COUNT,
        "suffix_words": 44,
        "pad_words": AB2B_PAD_WORDS,
        "key_words": {k: {"idx": i, "value": "0x%016x" % w,
                          "matches": bool(i < len(words) and words[i] == w)}
                      for k, (i, w) in key.items()},
        "A_window_moved_in_kernel": False,
        "B_window_moved_in_kernel": words[48] == 0xD2000F0100008000,
        "C_window_unchanged_in_kernel": words[153] == 0xD2001F0100004000,
        "check_probe_ab2b_words_clean": not check_probe_ab2b_words(words),
    }


def _probe_ab2b_meta(elfb: bytes, xb: bytes, yb: bytes, plan: str,
                     words: list[int]) -> dict[str, Any]:
    elf_sha = _sha(elfb)
    plan_sha = _sha(plan.encode())
    return {
        "probe": AB2B_PROBE,
        "stage": AB2B_STAGE,
        "template": AB2B_TEMPLATE,
        "contract_name": AB2B_CONTRACT_NAME,
        "device_verified": False,
        "elf_name": elf_name_for_sha(elf_sha),
        "kernel": AB2B_KERNEL,
        "module": AB2B_MODULE,
        "sha256": elf_sha,
        "plan_name": AB2B_STEM + ".xkg",
        "plan_sha256": plan_sha,
        "input_name": AB2B_STEM + ".input.bin",
        "input_sha256": _sha(xb),
        "input_bytes": len(xb),
        "expected_name": AB2B_STEM + ".expected.bin",
        "expected_sha256": _sha(yb),
        "expected_bytes": len(yb),
        "compare_bytes": AB2B_COMPARE_BYTES,
        "valid_output_bytes": AB2B_VALID_OUTPUT_BYTES,
        "words": len(words),
        "word_bytes": len(words) * 8,
        "geometry": _probe_ab2b_geometry_fields(),
        "window_change": {
            "B_stock_start": "0x%04x" % AB2B_STOCK_B_WINDOW_START,
            "B_new_start": "0x%04x" % AB2B_B_WINDOW_START,
            "B_window_word": "0xd2000f0100008000",
            "A_window_word_unchanged": "0xf00000000001b010",
            "B_f00_unchanged": "0xf000000000000010",
            "C_f10_unchanged": "0xf100000000001006",
        },
        "plan": _probe_ab2b_plan_fields(),
        "word_binding": _probe_ab2b_word_binding(words),
        "abi": {
            "abi_hex": AB2.AB2_ABI.hex(),
            "info_hex": AB2.AB2_KERNEL_INFO.hex(),
            "arg_hex": AB2.AB2_KERNEL_ARG.hex(),
            "arg_halfwords": [int(x) for x in struct.unpack(
                "<6H", AB2.AB2_KERNEL_ARG)],
            "desc_slots": list(AB2B_DESC_SLOTS),
            "u32_slots": list(AB2B_U32_SLOTS),
            "sreg": AB2.AB2_SREG,
            "vreg": AB2.AB2_VREG,
            "dsmem_bytes": AB2.AB2_DSMEM_BYTES,
        },
        "semantics": (
            "8 nodes n0..n7 share one ELF; node d reads A row d via subbuf "
            "a<d> = ab+d*2048 (box1) and shared B box8 via subbuf b = "
            "ab+16384, writes C row d via subbuf c<d> = c+d*2048 (box1); "
            "C[d,i] = sequential k=0..7 f32 accumulate of A[d,k]*B[k,i]; "
            "MUL then ADD (two roundings, no FMA); A[d,k]=2^(d+k); "
            "B[k,i]=(k+1)*B0[i]; all 8 C rows (16384 B) defined/compared"),
        "oracle": (
            "for d=0..7,i=0..511: acc=+0.0f; for k=0..7: "
            "prod=rn_f32(A[d,k]*B[k,i]); acc=rn_f32(acc+prod); "
            "expected C[d,i] 8x512 f32 little-endian (16384 B)"),
        "input_seed": AB2B_INPUT_SEED,
        "input_layout": {
            "A": "bytes [0,16384) = 8x512 f32; A[d,k]=2^(d+k) "
                 "(d=0..7,k=0..7); other A entries +0.0f",
            "B": "bytes [16384,32768) = 8x512 f32; B[k,i]=f32((k+1)*B0[i]); "
                 "B0 from seed 20261230 with edge lanes",
        },
        "guard": {
            "status": "registered_exact_plan",
            "contract": AB2B_CONTRACT_NAME,
            "marker": AB2B_MARKER,
            "plan_sha256": plan_sha,
            "elf_sha256": elf_sha,
        },
        "deviations_from_design": [
            "uses the conservative 8-node x dispatch=1 form (not single-node "
            "dispatch=8): identical 192-word AB2b-M8N body, one ELF shared by "
            "8 plan nodes; device NOT RUN",
            "C input rows use A[d,k]=2^(d+k) so row permutation/omission is "
            "detectable; B window moved to 0x8000 per lead-approved design",
        ],
        "risks": [
            "the B d2000f01 window immediate semantics is inferred, not "
            "field-decoded; moving 0x2000->0x8000 is the hypothesis under test",
            "B box rows=8 with P2/P3 tensor rows=8 and dispatch=1 is an "
            "unverified hardware combination",
            "A[d,k] at byte offset 4k with T=9 scalar load is verified only at "
            "offset 0 (AB2a) in this 3-desc family; K=8 scalar offsets are new",
            "8 plan nodes are dependency-free and share the read-only B "
            "subbuffer; runtime node scheduling order/concurrency is not "
            "enforced by the runner (each node has private VMEM and distinct "
            "A/C subbuffers)",
            "no device execution in this phase; a single device window still "
            "requires separate lead+user approval",
        ],
    }


def probe_ab2b_check_contract_meta(meta: dict) -> list[str]:
    issues: list[str] = []
    def need(cond: bool, msg: str) -> None:
        if not cond:
            issues.append(msg)

    need(meta.get("probe") == AB2B_PROBE, "probe field")
    need(meta.get("stage") == AB2B_STAGE, "stage field")
    need(meta.get("template") == AB2B_TEMPLATE, "template field")
    need(meta.get("contract_name") == AB2B_CONTRACT_NAME, "contract_name")
    need(meta.get("device_verified") is False, "device_verified must be false")
    need(meta.get("kernel") == AB2B_KERNEL, "kernel name")
    need(meta.get("words") == AB2B_TOTAL_WORDS, "word count != 192")
    need(meta.get("word_bytes") == AB2B_TOTAL_WORDS * 8, "word bytes")
    need(meta.get("sha256") == AB2B_ELF_SHA256, "ELF sha mismatch")
    need(meta.get("plan_sha256") == AB2B_PLAN_SHA256, "plan sha mismatch")
    need(meta.get("input_bytes") == AB2B_INPUT_BYTES, "input bytes")
    need(meta.get("expected_bytes") == AB2B_EXPECTED_BYTES,
         "expected bytes")
    need(meta.get("expected_bytes") == 16384, "expected bytes != 16384")
    need(meta.get("compare_bytes") == AB2B_COMPARE_BYTES, "compare bytes")
    need(meta.get("valid_output_bytes") == AB2B_VALID_OUTPUT_BYTES,
         "valid output bytes")
    need(meta.get("input_seed") == AB2B_INPUT_SEED, "input seed")
    geo = meta.get("geometry", {})
    need(geo.get("B", {}).get("box_bytes") == 0x4000, "B box bytes")
    need(geo.get("B", {}).get("window_start") == "0x8000", "B window start")
    need(geo.get("B", {}).get("window_end") == "0xc000", "B window end")
    need(geo.get("C", {}).get("window_start") == "0x4000",
         "C window start unchanged")
    need(geo.get("A", {}).get("window_start") == "0x0000",
         "A window start unchanged")
    need(geo.get("assertions", {}).get("B_end_below_shared") is True,
         "B end below shared assertion")
    need(geo.get("assertions", {}).get("windows_pairwise_disjoint") is True,
         "window disjointness assertion")
    pw = meta.get("plan", {})
    need(pw.get("dispatch") == 1, "parse dispatch")
    need(pw.get("node_count") == AB2B_NODE_COUNT, "node count")
    need(pw.get("node_ids") == ["n%d" % d for d in range(AB2B_NODE_COUNT)],
         "node ids")
    need(len(pw.get("args_by_row", [])) == AB2B_NODE_COUNT,
         "args by row")
    need(pw.get("buffer_lines") == list(AB2B_PLAN_BUFFER_LINES),
         "buffer lines")
    need(pw.get("node_layout", {}).get("B_shared")
         == "ab + 16384 (16384 B)", "B shared layout")
    need(pw.get("block") == 512, "parse block")
    need(pw.get("shared") == "0x20000", "parse shared")
    need(pw.get("traversal") == 0, "parse traversal")
    need(pw.get("geometry", {}).get("b") == AB2B_TMA_GEOMETRY["b"],
         "plan B geometry")
    wb = meta.get("word_binding", {})
    need(wb.get("word_count") == AB2B_TOTAL_WORDS, "word_binding count")
    need(all(k["matches"] for k in wb.get("key_words", {}).values()),
         "key words binding")
    need(wb.get("B_window_moved_in_kernel") is True, "B window kernel")
    need(wb.get("C_window_unchanged_in_kernel") is True, "C window kernel")
    need(wb.get("check_probe_ab2b_words_clean") is True, "words clean")
    return issues


def probe_ab2b_contract(meta: dict) -> dict[str, Any]:
    return {
        "name": AB2B_CONTRACT_NAME,
        "probe": AB2B_PROBE,
        "device_verified": False,
        "validator": "tools/xmnpu_guard.py plan --summary --elf-root",
        "elf_sha256": AB2B_ELF_SHA256,
        "plan_sha256": AB2B_PLAN_SHA256,
        "input_seed": AB2B_INPUT_SEED,
        "input_bytes": AB2B_INPUT_BYTES,
        "expected_bytes": AB2B_EXPECTED_BYTES,
        "compare_bytes": AB2B_COMPARE_BYTES,
        "valid_output_bytes": AB2B_VALID_OUTPUT_BYTES,
        "word_count": AB2B_TOTAL_WORDS,
        "word_bytes": AB2B_TOTAL_WORDS * 8,
        "semantics": meta.get("semantics"),
        "oracle": meta.get("oracle"),
        "geometry": meta.get("geometry"),
        "risks": meta.get("risks"),
        "sha256": {
            "elf": meta.get("sha256"),
            "plan": meta.get("plan_sha256"),
            "input": meta.get("input_sha256"),
            "expected": meta.get("expected_sha256"),
            "meta": _sha(json.dumps(meta, indent=2, sort_keys=True).encode()),
        },
    }


def build_probe_ab2b_variant() -> tuple[bytes, bytes, bytes, str, dict]:
    elfb, words = build_probe_ab2b_elf()
    elf_sha = _sha(elfb)
    if AB2B_ELF_SHA256.startswith("PLACEHOLDER"):
        raise ProbeAB2bError("AB2B_ELF_SHA256 is not pinned yet")
    if elf_sha != AB2B_ELF_SHA256:
        raise ProbeAB2bError("AB2b ELF sha256 %s != pinned %s"
                             % (elf_sha, AB2B_ELF_SHA256))
    if len(words) != AB2B_TOTAL_WORDS:
        raise ProbeAB2bError("AB2b-M8N word count %d != %d"
                             % (len(words), AB2B_TOTAL_WORDS))
    word_issues = check_probe_ab2b_words(words)
    if word_issues:
        raise ProbeAB2bError("AB2b-M8N word check failed: "
                             + "; ".join(word_issues))
    geo_issues = check_probe_ab2b_geometry()
    if geo_issues:
        raise ProbeAB2bError("AB2b geometry check failed: "
                             + "; ".join(geo_issues))
    xb = make_probe_ab2b_input()
    yb = simulate_probe_ab2b(xb).astype("<f4").tobytes()
    if len(yb) != AB2B_EXPECTED_BYTES:
        raise ProbeAB2bError("expected bytes %d != %d"
                             % (len(yb), AB2B_EXPECTED_BYTES))
    elf_name = elf_name_for_sha(elf_sha)
    plan = gen_probe_ab2b_plan(elf_name)
    plan_issues = check_probe_ab2b_plan(plan, elf_name)
    if plan_issues:
        raise ProbeAB2bError("AB2b plan check failed: "
                             + "; ".join(plan_issues))
    plan_sha = _sha(plan.encode())
    if AB2B_PLAN_SHA256.startswith("PLACEHOLDER"):
        raise ProbeAB2bError("AB2B_PLAN_SHA256 is not pinned yet")
    if plan_sha != AB2B_PLAN_SHA256:
        raise ProbeAB2bError("AB2b plan sha256 %s != pinned reviewed %s"
                             % (plan_sha, AB2B_PLAN_SHA256))
    meta = _probe_ab2b_meta(elfb, xb, yb, plan, words)
    meta_issues = probe_ab2b_check_contract_meta(meta)
    if meta_issues:
        raise ProbeAB2bError("AB2b meta check failed: "
                             + "; ".join(meta_issues))
    # Contract digest must be stable across a dump/load round trip.
    before = json.loads(json.dumps(meta))
    meta["contract"] = probe_ab2b_contract(meta)
    after = json.loads(json.dumps(meta))
    if before["sha256"] != after["sha256"] or \
            before["plan_sha256"] != after["plan_sha256"]:
        raise ProbeAB2bError("contract digest changed on round trip")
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


def _write_probe_ab2b_files(out_dir: str, meta: dict, elfb: bytes,
                            xb: bytes, yb: bytes, plan: str) -> None:
    payloads = _artifact_payloads(meta, elfb, xb, yb, plan)
    for name, data in payloads.items():
        with open(os.path.join(out_dir, name), "wb") as fh:
            fh.write(data)


def check_probe_ab2b_artifacts(out_dir: str | None = None) -> list[str]:
    out_dir = out_dir or AB2B_DIR_DEFAULT
    issues: list[str] = []
    if not os.path.isdir(out_dir):
        return ["artifact directory missing: %s" % out_dir]
    try:
        elfb, xb, yb, plan, meta = build_probe_ab2b_variant()
    except ProbeAB2bError as e:
        return ["AB2b build failed: %s" % e]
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


def emit_probe_ab2b(out_dir: str | None = None) -> dict:
    out_dir = out_dir or AB2B_DIR_DEFAULT
    os.makedirs(out_dir, exist_ok=True)
    elfb, xb, yb, plan, meta = build_probe_ab2b_variant()
    _write_probe_ab2b_files(out_dir, meta, elfb, xb, yb, plan)
    payloads = _artifact_payloads(meta, elfb, xb, yb, plan)
    names = sorted(payloads)
    lines = ["%s  %s" % (_sha(payloads[n]), n) for n in names]
    with open(os.path.join(out_dir, "SHA256SUMS"), "w") as fh:
        fh.write("\n".join(lines) + "\n")
    return meta


def load_probe_ab2b_meta(out_dir: str | None = None) -> dict:
    path = os.path.join(out_dir or AB2B_DIR_DEFAULT, "meta.json")
    with open(path) as fh:
        return json.load(fh)


def _summary(meta: dict) -> str:
    return (
        "AB2bM8N words=%d word_bytes=%d kernel=%s elf=%s sha256=%s plan=%s "
        "plan_sha256=%s input_sha256=%s expected_sha256=%s input_bytes=%d "
        "expected_bytes=%d compare_bytes=%d nodes=%d dispatch=%d "
        "B_window=[%s,%s) B_box=0x%x"
        % (meta["words"], meta["word_bytes"], meta["kernel"],
           meta["elf_name"], meta["sha256"], meta["plan_name"],
           meta["plan_sha256"], meta["input_sha256"],
           meta["expected_sha256"], meta["input_bytes"],
           meta["expected_bytes"], meta["compare_bytes"],
           meta["plan"]["node_count"], meta["plan"]["dispatch"],
           meta["geometry"]["B"]["window_start"],
           meta["geometry"]["B"]["window_end"],
           meta["geometry"]["B"]["box_bytes"]))


def _run_guard(out_dir: str, meta: dict,
               no_waiver: bool = False) -> tuple[int, str]:
    """Run guard's plan summary check strictly; read-only, never registers."""
    guard = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                         "xmnpu_guard.py")
    plan_path = os.path.join(out_dir, meta["plan_name"])
    cmd = [sys.executable, guard, "plan"]
    if no_waiver:
        cmd.append("--no-waiver")
    cmd += ["--summary", "--elf-root", out_dir, plan_path]
    cp = subprocess.run(cmd, capture_output=True, text=True)
    out = cp.stdout
    if cp.stderr:
        out += cp.stderr
    return cp.returncode, out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description="P2-AB2b-M8N: B box rows=8 / K=8 static-unroll 3-descriptor "
                    "f32 offline probe (B window 0x8000; device NOT RUN)")
    ap.add_argument("--emit", action="store_true",
                    help="write ELF/plan/input/expected/meta/SHA256SUMS "
                         "(artifacts dir is gitignored)")
    ap.add_argument("--build", action="store_true", help="alias of --emit")
    ap.add_argument("--check", action="store_true",
                    help="verify existing artifacts against a fresh build "
                         "and run the strict guard precheck (writes nothing)")
    ap.add_argument("--out-dir", default=None,
                    help="output directory (default: %s)" % AB2B_DIR_DEFAULT)
    ap.add_argument("--list", action="store_true",
                    help="print metadata/sha of the current output directory")
    args = ap.parse_args(argv)
    try:
        if args.emit or args.build:
            meta = emit_probe_ab2b(args.out_dir)
        elif args.check:
            out_dir = args.out_dir or AB2B_DIR_DEFAULT
            issues = check_probe_ab2b_artifacts(out_dir)
            if issues:
                print("AB2bM8N CHECK: FAIL (%d issues)" % len(issues))
                for issue in issues:
                    print("  - " + issue)
                return 1
            meta = load_probe_ab2b_meta(out_dir)
            print("AB2bM8N CHECK: OK (artifacts/recipe)")
            rc, guard_out = _run_guard(out_dir, meta)
            if guard_out:
                print(guard_out, end="" if guard_out.endswith("\n") else "\n")
            ok = (rc == 0
                  and re.search(r"PASS \(strict=True errors=0\b",
                                guard_out) is not None)
            if not ok:
                print("AB2bM8N GUARD: FAIL (strict precheck)")
                return 1
            print("AB2bM8N GUARD: PASS (strict precheck; contract=%s)"
                  % AB2B_CONTRACT_NAME)
            rc_nw, nw_out = _run_guard(out_dir, meta, no_waiver=True)
            nw_ok = (rc_nw != 0
                     and re.search(r"FAIL \(strict=True errors=18\b",
                                   nw_out) is not None
                     and "waived=0" in nw_out)
            if not nw_ok:
                print("AB2bM8N GUARD: FAIL (--no-waiver branch must FAIL 18 "
                      "policy findings; rc=%d)" % rc_nw)
                return 1
            print("AB2bM8N GUARD: --no-waiver FAIL 18 as designed "
                  "(waived=0; policy-only d4c/06 x2 + d60 x16)")
        elif args.list:
            meta = load_probe_ab2b_meta(args.out_dir)
        else:
            _, _, _, _, meta = build_probe_ab2b_variant()
    except (ProbeAB2bError, OSError, ValueError) as e:
        print("AB2bM8N ERROR: %s" % e, file=sys.stderr)
        return 1
    print(_summary(meta))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


# ---------------------------------------------------------------------------
# M8N real-input packing helpers (Q128 中3 closure)
# ---------------------------------------------------------------------------

M8N_INPUT_NAME = "ab"
M8N_INPUT_BYTES = AB2B_INPUT_BYTES
M8N_A_SHAPE = (AB2B_M_ROWS, AB2B_K)
M8N_A_STORAGE_SHAPE = (AB2B_M_ROWS, AB2B_WIDTH)
M8N_B_SHAPE = (AB2B_K, AB2B_WIDTH)
M8N_PACK_RULE = (
    "pack_m8n_ab(a[8,8] f32, b[8,512] f32) -> 32768 bytes: "
    "A is written into the first 8 columns of each 512-wide row of the "
    "16384-byte A zone (columns 8..511 are zero padding); B (8x512) follows "
    "as 16384 bytes. Total 32768 bytes."
)


def _m8n_as_f32(x, name):
    if isinstance(x, (list, tuple)):
        arr = np.asarray(x, dtype=np.float32)
    else:
        arr = np.asarray(x)
        if arr.dtype != np.float32:
            raise ValueError("%s dtype must be float32 (got %s)" % (name, arr.dtype))
    if not np.issubdtype(arr.dtype, np.floating):
        raise ValueError("%s must be floating point (got %s)" % (name, arr.dtype))
    arr = np.ascontiguousarray(arr, dtype=np.float32)
    if not np.all(np.isfinite(arr)):
        raise ValueError("E_M8N_INPUT_NONFINITE: %s contains non-finite values" % name)
    return np.ascontiguousarray(arr, dtype=np.float32)


def pack_m8n_ab(a, b):
    a_arr = _m8n_as_f32(a, "A")
    if a_arr.shape == M8N_A_SHAPE:
        a_zone = np.zeros(M8N_A_STORAGE_SHAPE, dtype=np.float32)
        a_zone[:, :AB2B_K] = a_arr
    elif a_arr.shape == M8N_A_STORAGE_SHAPE:
        a_zone = a_arr.copy()
        if np.any(a_zone[:, AB2B_K:].view(np.uint32) != 0):
            raise ValueError(
                "A padding columns %d..%d must be exactly zero"
                % (AB2B_K, AB2B_WIDTH - 1))
    else:
        raise ValueError(
            "A shape must be %r or %r (got %r)"
            % (M8N_A_SHAPE, M8N_A_STORAGE_SHAPE, a_arr.shape))
    b_arr = _m8n_as_f32(b, "B")
    if b_arr.shape != M8N_B_SHAPE:
        raise ValueError(
            "B shape must be %r (got %r)" % (M8N_B_SHAPE, b_arr.shape))
    raw = (np.ascontiguousarray(a_zone, dtype="<f4").tobytes()
           + np.ascontiguousarray(b_arr, dtype="<f4").tobytes())
    if len(raw) != AB2B_INPUT_BYTES:
        raise ValueError("packed ab bytes %d != %d"
                         % (len(raw), AB2B_INPUT_BYTES))
    return raw


def unpack_m8n_ab(x):
    a_zone, b = unpack_probe_ab2b(x)
    a = a_zone[:, :AB2B_K].copy()
    return a, a_zone, b


def validate_m8n_ab(data):
    if isinstance(data, np.ndarray):
        if data.dtype == np.uint8:
            raw = data.tobytes()
        else:
            raise ValueError("packed ab array must be uint8 bytes")
    else:
        raw = bytes(data)
    if len(raw) != AB2B_INPUT_BYTES:
        raise ValueError("ab length %d != %d" % (len(raw), AB2B_INPUT_BYTES))
    a_zone = np.frombuffer(raw[:AB2B_A_BYTES], dtype="<f4").reshape(
        AB2B_M_ROWS, AB2B_WIDTH)
    b_zone = np.frombuffer(raw[AB2B_A_BYTES:], dtype="<f4").reshape(
        AB2B_K, AB2B_WIDTH)
    if np.any(a_zone[:, AB2B_K:].view(np.uint32) != 0):
        raise ValueError("A padding columns %d..%d are not zero"
                         % (AB2B_K, AB2B_WIDTH - 1))
    if not np.all(np.isfinite(a_zone)):
        raise ValueError("E_M8N_INPUT_NONFINITE: packed ab A zone contains non-finite values")
    if not np.all(np.isfinite(b_zone)):
        raise ValueError("E_M8N_INPUT_NONFINITE: packed ab B zone contains non-finite values")
    return True


def simulate_m8n_ab(x):
    return simulate_probe_ab2b(x)
