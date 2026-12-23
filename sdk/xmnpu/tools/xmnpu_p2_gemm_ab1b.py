#!/usr/bin/env python3
"""P2-AB1b: A-window K=7 static accumulation probe, M=8 K=7 N=512 f32.

Offline-only generator for the third A-window probe (notes/xmnpu-p2-gemm-next.md
§4.1): extend AB1a's verified 2-descriptor/4-argument A-window + a00 T=9
4-byte uniform scalar broadcast to K=7 sequential static accumulation.

Contract
--------
* One kernel, 576 words.  The stock 4-argument ABI (sreg28/vreg11/dsmem128),
  stock A/C 512x8 TMA setup (A f00=0x1700c, C f10=0x100c) and stock word8
  d44 are retained.  There is no count read/update and no d4c/02 back-edge.
* The A window (8x512 f32) is pre-packed by the host:
      rows 0..6 = B[k,:] for k=0..6 (a00 T=4, vector offsets v4=0x800*k)
      row 7    = first 56 f32 are A[m,k] in k-major order
                 A[m,k] at 0x3800 + 4*(8*k + m)  (a00 T=9, uniform v9)
      the rest is zero.
  The scalar layout is the 32-byte k-slice generalisation of AB1a's
  0x800+4*m formula: k=0 uses 0x3800+4*m, k=1 uses 0x3820+4*m, etc.
  T=9 is copied word-for-word from rowparam/AB1a (low 0x04109000); T=4,
  MUL 602/00, ADD 602/01, a20 T=8 and sync4 low=0/0x7000 are copied from
  S1i/AB0/AB1a.  No new low field is guessed.
* For each output row m=0..7, one 61-word group:
      movi_v v8=0x10000+0x800m; BASE_C; v1=+0.0;
      for k=0..6:
        movi_v v4=0x800k; BASE_B; movi_v v9=0x3800+4*(8k+m);
        a00 T=4 reg2; a00 T=9 reg3; sync4 low=0;
        MUL reg2; ADD reg1;
      a20 T=8 reg1; sync4 low=0x7000.
  Semantics (two f32 roundings, no FMA):
      acc_0 = +0.0f
      prod_k = rn(A[m,k] * B[k,i]); acc_(k+1) = rn(acc_k + prod_k)
      out[m,i] = acc_7
  for m=0..7 and i=0..511.  All eight C rows are computed and compared:
  expected 8x512 f32 = 16384 B.
* The body replaces the stock 67-word 8-row ABS/ADD body.  The tail is
  sync7/sync3/D4C-06, stock cleanup, stock C_SETUP, stock EXIT and NOP
  padding, as in AB0/AB1a, but relocated after the 488-word body.

This module is offline-only.  It never accesses adb/the device and never
modifies the guard or any AB0/S1/AB1a file.  A new ELF/plan SHA must be
exact-registered before any lead-approved single device window.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import struct
import sys
from typing import Any

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import xmnpu_asm as A  # noqa: E402
import xmnpu_elf as E  # noqa: E402
import xmnpu_p2_tmaloop_v5 as V5  # noqa: E402


class GemmAb1bError(Exception):
    pass


# ---------------------------------------------------------------------------
# Pinned geometry / names / ABI
# ---------------------------------------------------------------------------
AB1B_DIR_DEFAULT = os.path.join("artifacts", "xmnpu", "p2gemm_static", "ab1b")
AB1B_M = 8
AB1B_K = 7
AB1B_N = 512
AB1B_WIDTH = 512
AB1B_ROWS = 8
AB1B_INPUT_SEED = 20261229
AB1B_KERNEL = "ProbeGemmAb1bM8K7N512F32"
AB1B_MODULE = "probe_p2_gemm_ab1b.mida"
AB1B_TEMPLATE = "gemm_probe_ab1b_f32"
AB1B_PROBE = "P2-AB1b"
AB1B_STEM = "gemm_ab1b_m8k7n512"
AB1B_INPUT_BYTES = AB1B_ROWS * AB1B_WIDTH * 4
AB1B_OUTPUT_BYTES = AB1B_ROWS * AB1B_WIDTH * 4
AB1B_EXPECTED_BYTES = AB1B_M * AB1B_N * 4
AB1B_VALID_OUTPUT_BYTES = AB1B_EXPECTED_BYTES
AB1B_GEOMETRY = "512,8,1:512,8,1,1:512,8,1,1"
AB1B_DSMEM_UNITS = 128
AB1B_DSMEM_BYTES = AB1B_DSMEM_UNITS * 1024
AB1B_KERNEL_ARG = bytes.fromhex("0003020304020502")
AB1B_KERNEL_INFO = bytes.fromhex("000000000000000007000000")
AB1B_ABI = bytes.fromhex("1c0b00012026000018000000")
# Eight rows of seven f32 A values (fixed; includes +0.0/-0.0 and tiny values).
AB1B_A_VALUES = (
    (1.0, -0.5, 0.25, 2.0, -1.5, 0.75, 3.0),
    (0.0, 1.0, -1.0, 3.25, 1e-20, -2.0, 0.5),
    (-1.0, 2.0, 0.5, -0.25, 4.0, -0.0, 0.0),
    (0.125, -0.75, 2.5, -3.0, 0.5, 1.5, -2.25),
    (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    (-0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0),
    (5.0, -4.0, 3.0, -2.0, 1.0, 0.5, -0.5),
    (1e-20, -1e-20, 2.0, 0.5, -0.125, 7.0, 0.25),
)
# B edge lanes applied to every B[k,:]; lane 511 has a per-k sign pattern.
AB1B_B_EDGES = (
    (0, -0.0),
    (1, 2.0),
    (2, 1e-10),
    (3, -1e-10),
)
AB1B_B_LANE511 = (1e20, 1e20, -1e20, -1e20, -1e20, -1e20, -1e20)
AB1B_A_ROW = 7
AB1B_A_BASE = 0x3800
AB1B_C_BASE = 0x10000
AB1B_ROW_BYTES = 0x800
AB1B_PLAN_ARGS = (
    "tma:a:3:0:" + AB1B_GEOMETRY,
    "tma:c:3:1:" + AB1B_GEOMETRY,
    "u32:0",
    "u32:0",
)
AB1B_LAUNCH = "block=512 dispatch=1 traversal=0 shared=0x20000"
AB1B_TOTAL_WORDS = 576

# ---------------------------------------------------------------------------
# Exact stock slices and instruction words
# ---------------------------------------------------------------------------
# The stock unaryABSFloat words are the device-PASS source of the S1x
# skeleton.  They are copied through V5 (not the S1 generator) so AB1b can be
# audited in isolation.
AB1B_STOCK_WORDS = tuple(V5.STOCK_UNARY_WORDS)
if len(AB1B_STOCK_WORDS) != 144:
    raise GemmAb1bError("stock unary words length %d != 144"
                        % len(AB1B_STOCK_WORDS))
AB1B_PREFIX_WORDS = tuple(AB1B_STOCK_WORDS[0:35])
AB1B_CLEANUP_WORDS = tuple(AB1B_STOCK_WORDS[102:106])
AB1B_C_SETUP_WORDS = tuple(AB1B_STOCK_WORDS[106:130])
AB1B_EXIT_WORD = AB1B_STOCK_WORDS[130]

AB1B_D4C06_WORD = 0xD4C00F0600000000
AB1B_W_NOP = A.nop()
AB1B_W_RAMP0 = A.movi_v(1, 2)
AB1B_W_RAMP1 = A.op_(0x602, 0x33, 0x1100, reg=0)
AB1B_W_INIT_V4 = A.movi_v(4, 0)
AB1B_W_BASE_B = A.vec_binary(0x14, reg=4, src_a=0, src_b=4, mode=1)
AB1B_W_INIT_A0 = A.movi_v(5, 0)
AB1B_W_INIT_C = A.movi_v(8, 0x10000)
AB1B_W_BASE_C = A.vec_binary(0x14, reg=8, src_a=0, src_b=8, mode=1)
AB1B_W_STEP_B_IMM = A.movi_v(6, 0x800)
AB1B_W_STEP_A_IMM = A.movi_v(7, 4)
AB1B_W_ACC0 = A.movi_v(1, 0)
AB1B_W_A00_B = A.word(0xA00, 0x00, 0x04100000 | (4 << 12), reg=2, b5l=0)
AB1B_W_A00_A = A.word(0xA00, 0x00, 0x04100000 | (9 << 12), reg=3, b5l=0)
AB1B_W_SYNC_LOW0 = A.sync(0x01, 0, 0, 4)
AB1B_W_SYNC_WAIT = A.sync(0x01, 0x7000, 0, 4)
AB1B_W_MUL = A.vec_binary(0x00, reg=2, src_a=2, src_b=3, mode=1)
AB1B_W_ADD = A.vec_binary(0x01, reg=1, src_a=1, src_b=2, mode=1)
AB1B_W_A20_OUT = A.word(0xA20, 0x00, 0x04100000 | (8 << 12), reg=1, b5l=0)
AB1B_W_SYNC7 = A.sync(0x01, 0, 0, 7)
AB1B_W_SYNC3 = A.sync(0x02, 0, 0, 3)

AB1B_INIT_WORDS = (
    AB1B_W_RAMP0,
    AB1B_W_RAMP1,
    AB1B_W_INIT_V4,           # word37: v4 base 0 (each k sets its own B row)
    AB1B_W_BASE_B,
    AB1B_W_INIT_A0,           # retained S1d/S1i setup word (T=5 not used)
    AB1B_W_INIT_C,
    AB1B_W_BASE_C,
    AB1B_W_STEP_B_IMM,
    AB1B_W_STEP_A_IMM,
    AB1B_W_ACC0,
)

# Layout: 35-word prefix + 10-word init + 8x61 body + 30-word tail, padded
# with 11 NOPs to 576 words (4608 bytes, 128-BYTE aligned).
AB1B_ROW_STRIDE_WORDS = 61
AB1B_ROW_STARTS = tuple(45 + AB1B_ROW_STRIDE_WORDS * m
                        for m in range(AB1B_M))
AB1B_V8_POSITIONS = tuple(s + 0 for s in AB1B_ROW_STARTS)
AB1B_BASE_C_POSITIONS = tuple(s + 1 for s in AB1B_ROW_STARTS)
AB1B_ACC_POSITIONS = tuple(s + 2 for s in AB1B_ROW_STARTS)
AB1B_V4_POSITIONS = tuple(s + 3 + 8 * k
                          for s in AB1B_ROW_STARTS for k in range(AB1B_K))
AB1B_BASE_B_POSITIONS = tuple(s + 4 + 8 * k
                              for s in AB1B_ROW_STARTS for k in range(AB1B_K))
AB1B_V9_POSITIONS = tuple(s + 5 + 8 * k
                          for s in AB1B_ROW_STARTS for k in range(AB1B_K))
AB1B_T4_POSITIONS = tuple(s + 6 + 8 * k
                          for s in AB1B_ROW_STARTS for k in range(AB1B_K))
AB1B_T9_POSITIONS = tuple(s + 7 + 8 * k
                          for s in AB1B_ROW_STARTS for k in range(AB1B_K))
AB1B_LOAD_WAIT_POSITIONS = tuple(s + 8 + 8 * k
                                 for s in AB1B_ROW_STARTS
                                 for k in range(AB1B_K))
AB1B_MUL_POSITIONS = tuple(s + 9 + 8 * k
                           for s in AB1B_ROW_STARTS for k in range(AB1B_K))
AB1B_ADD_POSITIONS = tuple(s + 10 + 8 * k
                           for s in AB1B_ROW_STARTS for k in range(AB1B_K))
AB1B_A20_POSITIONS = tuple(s + 59 for s in AB1B_ROW_STARTS)
AB1B_STORE_WAIT_POSITIONS = tuple(s + 60 for s in AB1B_ROW_STARTS)
AB1B_A00_POSITIONS = tuple(sorted(AB1B_T4_POSITIONS + AB1B_T9_POSITIONS))
AB1B_TAIL_SYNC_POSITIONS = (533, 534)
AB1B_MARKER_POSITIONS = (34, 535)
AB1B_D44_POSITIONS = (8, 539)
AB1B_CLEANUP_POSITIONS = (536, 537, 538, 539)
AB1B_C_SETUP_START = 540
AB1B_EXIT_POSITION = 564
AB1B_PAD_NOP_POSITIONS = tuple(range(565, AB1B_TOTAL_WORDS))
AB1B_COUNT_READ_WORD = 0xD02FAF1300006004
AB1B_COUNT_UPDATE_WORD = 0xD02FAF130000C004
AB1B_WORD_T9 = 0xA000300004109000
AB1B_WORD_T4 = 0xA000200004104000


def _check_recipe() -> None:
    """Fail hard if the stock helper or ABI no longer matches the recipe."""
    if len(AB1B_STOCK_WORDS) != 144:
        raise GemmAb1bError("stock words length != 144")
    if A.make_abi(28, 11, AB1B_DSMEM_UNITS, control_raw=0x2620,
                  mode_raw=0x18) != AB1B_ABI:
        raise GemmAb1bError("AB1B_ABI does not encode sreg28/vreg11/dsmem128")
    if len(AB1B_KERNEL_ARG) != 8 or len(AB1B_KERNEL_INFO) != 12:
        raise GemmAb1bError("AB1b ABI byte lengths unexpected")
    if AB1B_STOCK_WORDS[8] != 0xD44F7F0200000017:
        raise GemmAb1bError("stock word8 is not the expected d44")
    if AB1B_W_A00_B != AB1B_WORD_T4:
        raise GemmAb1bError("a00 T=4 reg2 word changed from 0x%016X"
                            % AB1B_WORD_T4)
    if AB1B_W_A00_A != AB1B_WORD_T9:
        raise GemmAb1bError("a00 T=9 reg3 word changed from 0x%016X"
                            % AB1B_WORD_T9)
    if AB1B_INIT_WORDS[2] != A.movi_v(4, 0):
        raise GemmAb1bError("word37 is not movi_v v4=0")
    if len(AB1B_INIT_WORDS) != 10:
        raise GemmAb1bError("AB1b init words are not 10 words")
    if (AB1B_M, AB1B_K, AB1B_N) != (8, 7, 512):
        raise GemmAb1bError("AB1b target is not M=8 K=7 N=512")
    if AB1B_TOTAL_WORDS != 576:
        raise GemmAb1bError("AB1b total words are not 576")
    if (AB1B_A_ROW, AB1B_A_BASE) != (7, 0x3800):
        raise GemmAb1bError("AB1b A-scalar row/base changed")
    if AB1B_ROW_STARTS[-1] + AB1B_ROW_STRIDE_WORDS != 533:
        raise GemmAb1bError("AB1b row body does not end at word 533")
    if AB1B_C_SETUP_START + 24 != AB1B_EXIT_POSITION:
        raise GemmAb1bError("AB1b C_SETUP/EXIT positions inconsistent")
    if AB1B_PAD_NOP_POSITIONS != tuple(range(565, 576)):
        raise GemmAb1bError("AB1b padding is not 565..575")
    if len(AB1B_A00_POSITIONS) != 112:
        raise GemmAb1bError("AB1b must have 112 a00 words")


_check_recipe()


def _opcode(w: int) -> int:
    return (w >> 52) & 0xFFF


def _b4(w: int) -> int:
    # a word is (b7<<56)|(b6<<48)|(b5<<40)|(b4<<32)|low; b4 is bits 39:32,
    # not the high byte of b6.  Using bits 55:48 made the d4c/02 and d02/13
    # guards inert (AB1b test injects both forms and requires rejection).
    return (w >> 32) & 0xFF


# ---------------------------------------------------------------------------
# Input packing / reference
# ---------------------------------------------------------------------------
def make_ab1b_input() -> np.ndarray:
    """Return the canonical 8x512 f32 pre-packed A window.

    Rows 0..6 are B[k,:] (seed 20261229 plus explicit edge lanes).  Row 7
    begins with the 56 f32 scalars A[m,k] in k-major order, i.e.
    A[m,k] at byte offset 0x3800 + 4*(8*k + m); the remaining row-7 lanes
    are zero.  All eight rows are loaded by the stock A box; rows 0..6 are
    B rows and row 7 is the 56-scalar row.
    """
    rng = np.random.default_rng(AB1B_INPUT_SEED)
    b = rng.standard_normal((AB1B_K, AB1B_N)).astype(np.float32)
    for k in range(AB1B_K):
        for lane, value in AB1B_B_EDGES:
            b[k, lane] = np.float32(value)
        b[k, AB1B_N - 1] = np.float32(AB1B_B_LANE511[k])
    x = np.zeros((AB1B_ROWS, AB1B_WIDTH), dtype=np.float32)
    x[:AB1B_K, :] = b
    scalars = [AB1B_A_VALUES[m][k]
               for k in range(AB1B_K) for m in range(AB1B_M)]
    x[AB1B_A_ROW, :AB1B_K * AB1B_M] = np.asarray(scalars, dtype=np.float32)
    return np.ascontiguousarray(x, dtype=np.float32)


def unpack_ab1b(x) -> tuple[np.ndarray, np.ndarray]:
    """Unpack the window into A scalars (8,7) and B rows (7,512)."""
    arr = np.asarray(x, dtype=np.float32)
    if arr.shape != (AB1B_ROWS, AB1B_WIDTH):
        raise GemmAb1bError("AB1b input shape %r != (%d, %d)"
                           % (arr.shape, AB1B_ROWS, AB1B_WIDTH))
    flat = arr[AB1B_A_ROW, :AB1B_K * AB1B_M]
    a = flat.reshape(AB1B_K, AB1B_M).T.copy()
    b = arr[:AB1B_K, :].copy()
    return a, b


def simulate_ab1b(x) -> np.ndarray:
    """Independent numpy reference for AB1b (f32, two roundings, no FMA).

    Each output lane is accumulated in k=0..6 order:
        prod_k = rn(A[m,k] * B[k,i])
        acc_(k+1) = rn(acc_k + prod_k), acc_0 = +0.0f
    All eight output rows are valid.
    """
    a, b = unpack_ab1b(x)
    out = np.zeros((AB1B_M, AB1B_N), dtype=np.float32)
    for m in range(AB1B_M):
        for k in range(AB1B_K):
            prod = np.multiply(np.float32(a[m, k]), b[k], dtype=np.float32)
            out[m] = np.add(out[m], prod, dtype=np.float32)
    return out.astype(np.float32)


# ---------------------------------------------------------------------------
# Words / checks
# ---------------------------------------------------------------------------
def ab1b_row_group(row: int) -> list[int]:
    """Return one 61-word row group for output row 0..7.

    Body order: v8=C row offset; BASE_C; v1=+0.0; for k=0..6:
    movi v4=0x800*k; BASE_B; movi v9=0x3800+4*(8*k+row); a00 T=4 reg2;
    a00 T=9 reg3; sync4 low=0; MUL; ADD; then a20 T=8 reg1; store wait.
    """
    if row not in range(AB1B_M):
        raise GemmAb1bError("AB1b row %r out of range 0..%d"
                           % (row, AB1B_M - 1))
    out = [
        A.movi_v(8, AB1B_C_BASE + AB1B_ROW_BYTES * row),
        AB1B_W_BASE_C,
        AB1B_W_ACC0,
    ]
    for k in range(AB1B_K):
        out += [
            A.movi_v(4, AB1B_ROW_BYTES * k),
            AB1B_W_BASE_B,
            A.movi_v(9, AB1B_A_BASE + 4 * (AB1B_M * k + row)),
            AB1B_W_A00_B,
            AB1B_W_A00_A,
            AB1B_W_SYNC_LOW0,
            AB1B_W_MUL,
            AB1B_W_ADD,
        ]
    out += [AB1B_W_A20_OUT, AB1B_W_SYNC_WAIT]
    if len(out) != AB1B_ROW_STRIDE_WORDS:
        raise GemmAb1bError("AB1b row group length %d != %d"
                           % (len(out), AB1B_ROW_STRIDE_WORDS))
    return out


def ab1b_row_groups() -> list[int]:
    out: list[int] = []
    for row in range(AB1B_M):
        out += ab1b_row_group(row)
    if len(out) != AB1B_ROW_STRIDE_WORDS * AB1B_M:
        raise GemmAb1bError("AB1b row groups length %d != %d"
                           % (len(out), AB1B_ROW_STRIDE_WORDS * AB1B_M))
    return out


def build_ab1b_words() -> list[int]:
    """Return the exact 576-word AB1b text."""
    tail = (
        [AB1B_W_SYNC7, AB1B_W_SYNC3, AB1B_D4C06_WORD]
        + list(AB1B_CLEANUP_WORDS) + list(AB1B_C_SETUP_WORDS)
        + [AB1B_EXIT_WORD]
    )
    words = (
        list(AB1B_PREFIX_WORDS) + list(AB1B_INIT_WORDS) + ab1b_row_groups()
        + tail
    )
    if len(words) > AB1B_TOTAL_WORDS:
        raise GemmAb1bError("AB1b raw words %d > %d"
                           % (len(words), AB1B_TOTAL_WORDS))
    while len(words) < AB1B_TOTAL_WORDS:
        words.append(AB1B_W_NOP)
    return words


def check_ab1b_words(words) -> list[str]:
    issues: list[str] = []
    words = list(words)

    def chk(cond: bool, msg: str) -> None:
        if not cond:
            issues.append(msg)

    if len(words) != AB1B_TOTAL_WORDS:
        return ["text words %d != %d" % (len(words), AB1B_TOTAL_WORDS)]
    expected = build_ab1b_words()
    chk(words == expected,
        "AB1b words must equal the fixed 576-word construction")
    chk(words[0:35] == list(AB1B_PREFIX_WORDS),
        "words[0:35] must equal stock unary (word8 d44, A_SETUP, marker34)")
    chk(words[34] == AB1B_D4C06_WORD, "word34 must be d4c/06 marker")
    chk(words[8] == AB1B_STOCK_WORDS[8]
        and _opcode(words[8]) == 0xD44,
        "word8 must be the stock d44")
    chk(words[35:45] == list(AB1B_INIT_WORDS),
        "init 35..44 mismatch")
    chk(words[37] == A.movi_v(4, 0),
        "word37 must be movi_v v4=0 (S1i/AB0/AB1a form)")
    chk(words[45:533] == ab1b_row_groups(),
        "words 45..532 must equal the eight 61-word K=7 row groups")
    chk(words[533:536] == [AB1B_W_SYNC7, AB1B_W_SYNC3, AB1B_D4C06_WORD],
        "tail sync7/sync3/marker 533..535 mismatch")
    chk(words[536:540] == list(AB1B_CLEANUP_WORDS),
        "cleanup 536..539 must equal stock cleanup")
    chk(words[540:564] == list(AB1B_C_SETUP_WORDS),
        "C_SETUP 540..563 must equal stock C_SETUP")
    chk(words[564] == AB1B_EXIT_WORD, "EXIT must be at word564")
    chk(all(w == AB1B_W_NOP for w in words[565:]),
        "words 565..575 must be NOP padding")
    a00s = [i for i, w in enumerate(words) if _opcode(w) == 0xA00]
    a20s = [i for i, w in enumerate(words) if _opcode(w) == 0xA20]
    chk(a00s == list(AB1B_A00_POSITIONS),
        "a00 positions %r != %r" % (a00s, list(AB1B_A00_POSITIONS)))
    chk(a20s == list(AB1B_A20_POSITIONS),
        "a20 positions %r != %r" % (a20s, list(AB1B_A20_POSITIONS)))
    markers = [i for i, w in enumerate(words) if w == AB1B_D4C06_WORD]
    chk(markers == list(AB1B_MARKER_POSITIONS),
        "marker positions %r != %r" % (markers, list(AB1B_MARKER_POSITIONS)))
    d44s = [i for i, w in enumerate(words) if _opcode(w) == 0xD44]
    chk(d44s == list(AB1B_D44_POSITIONS),
        "d44 positions %r != %r" % (d44s, list(AB1B_D44_POSITIONS)))
    low0s = [i for i, w in enumerate(words) if w == AB1B_W_SYNC_LOW0]
    chk(low0s == list(AB1B_LOAD_WAIT_POSITIONS),
        "sync4 low=0 positions %r != %r"
        % (low0s, list(AB1B_LOAD_WAIT_POSITIONS)))
    waits = [i for i, w in enumerate(words) if w == AB1B_W_SYNC_WAIT]
    chk(waits == list(AB1B_STORE_WAIT_POSITIONS),
        "sync4 low=0x7000 positions %r != %r"
        % (waits, list(AB1B_STORE_WAIT_POSITIONS)))
    chk(words[533] == AB1B_W_SYNC7 and words[534] == AB1B_W_SYNC3,
        "tail 533/534 must be sync7/sync3")
    chk(all(w != AB1B_COUNT_READ_WORD for w in words),
        "AB1b must not contain the count read")
    chk(all(w != AB1B_COUNT_UPDATE_WORD for w in words),
        "AB1b must not contain the count update")
    chk(not any(_opcode(w) == 0xD4C and _b4(w) == 0x02 for w in words),
        "AB1b must not contain any d4c/02 back-edge")
    chk(not any(_opcode(w) == 0xD02 and _b4(w) == 0x13 for w in words),
        "AB1b must not contain any d02/13 count instruction")
    for pos in AB1B_T4_POSITIONS:
        w = words[pos]
        chk(w == AB1B_W_A00_B,
            "a00 T=4 word%d must be %016X" % (pos, AB1B_W_A00_B))
        chk(((w >> 12) & 0xF) == 4,
            "a00 T=4 word%d T=%d" % (pos, (w >> 12) & 0xF))
        chk(A.reg_of(w) == 2,
            "a00 T=4 word%d reg=%d" % (pos, A.reg_of(w)))
    for pos in AB1B_T9_POSITIONS:
        w = words[pos]
        chk(w == AB1B_W_A00_A,
            "a00 T=9 word%d must be %016X" % (pos, AB1B_W_A00_A))
        chk(((w >> 12) & 0xF) == 9,
            "a00 T=9 word%d T=%d" % (pos, (w >> 12) & 0xF))
        chk(A.reg_of(w) == 3,
            "a00 T=9 word%d reg=%d" % (pos, A.reg_of(w)))
    for pos in AB1B_A20_POSITIONS:
        w = words[pos]
        chk(w == AB1B_W_A20_OUT,
            "a20 word%d must be %016X" % (pos, AB1B_W_A20_OUT))
        chk(((w >> 12) & 0xF) == 8 and A.reg_of(w) == 1,
            "a20 word%d must be T=8 reg=1" % pos)
    for pos in AB1B_ACC_POSITIONS:
        chk(words[pos] == AB1B_W_ACC0,
            "word%d accumulator must start at +0.0" % pos)
    for pos in AB1B_MUL_POSITIONS:
        chk(words[pos] == AB1B_W_MUL, "word%d must be MUL" % pos)
    for pos in AB1B_ADD_POSITIONS:
        chk(words[pos] == AB1B_W_ADD, "word%d must be ADD" % pos)
    for row, start in enumerate(AB1B_ROW_STARTS):
        chk(words[start] == A.movi_v(8, AB1B_C_BASE + AB1B_ROW_BYTES * row),
            "row%d v8 C offset mismatch" % row)
        chk(words[start + 1] == AB1B_W_BASE_C,
            "row%d BASE_C mismatch" % row)
        chk(words[start + 2] == AB1B_W_ACC0,
            "row%d accumulator must start at +0.0" % row)
        for k in range(AB1B_K):
            off = start + 3 + 8 * k
            chk(words[off] == A.movi_v(4, AB1B_ROW_BYTES * k),
                "row%d k%d v4 offset mismatch" % (row, k))
            chk(words[off + 1] == AB1B_W_BASE_B,
                "row%d k%d BASE_B mismatch" % (row, k))
            chk(words[off + 2] == A.movi_v(
                9, AB1B_A_BASE + 4 * (AB1B_M * k + row)),
                "row%d k%d v9 A-scalar offset mismatch" % (row, k))
            chk(words[off + 3] == AB1B_W_A00_B,
                "row%d k%d T=4 word mismatch" % (row, k))
            chk(words[off + 4] == AB1B_W_A00_A,
                "row%d k%d T=9 word mismatch" % (row, k))
            chk(words[off + 5] == AB1B_W_SYNC_LOW0,
                "row%d k%d load-wait mismatch" % (row, k))
            chk(words[off + 6] == AB1B_W_MUL,
                "row%d k%d MUL mismatch" % (row, k))
            chk(words[off + 7] == AB1B_W_ADD,
                "row%d k%d ADD mismatch" % (row, k))
        chk(words[start + 59] == AB1B_W_A20_OUT,
            "row%d a20 mismatch" % row)
        chk(words[start + 60] == AB1B_W_SYNC_WAIT,
            "row%d store-wait mismatch" % row)
    t4 = [i for i, w in enumerate(words)
          if _opcode(w) == 0xA00 and ((w >> 12) & 0xF) == 4]
    t9 = [i for i, w in enumerate(words)
          if _opcode(w) == 0xA00 and ((w >> 12) & 0xF) == 9]
    t5 = [i for i, w in enumerate(words)
          if _opcode(w) == 0xA00 and ((w >> 12) & 0xF) == 5]
    chk(t4 == list(AB1B_T4_POSITIONS),
        "a00 T=4 positions %r != %r" % (t4, list(AB1B_T4_POSITIONS)))
    chk(t9 == list(AB1B_T9_POSITIONS),
        "a00 T=9 positions %r != %r" % (t9, list(AB1B_T9_POSITIONS)))
    chk(not t5, "AB1b must not contain a00 T=5")
    return issues


# ---------------------------------------------------------------------------
# ELF
# ---------------------------------------------------------------------------
def build_ab1b_elf() -> tuple[bytes, list[int]]:
    words = build_ab1b_words()
    issues = check_ab1b_words(words)
    if issues:
        raise GemmAb1bError("AB1b words check failed: " + "; ".join(issues))
    _check_recipe()
    asm = A.Asm()
    asm.words_raw(words)
    kd = A.kernel_def(AB1B_KERNEL, asm, sreg=28, vreg=11,
                      arg=AB1B_KERNEL_ARG, dsmem=AB1B_DSMEM_BYTES,
                      abi=AB1B_ABI, info=AB1B_KERNEL_INFO,
                      control_raw=0x2620, mode_raw=0x18, align=128)
    if len(kd.text) != len(words) * 8:
        raise GemmAb1bError("kernel text length %d != %d"
                           % (len(kd.text), len(words) * 8))
    if kd.text != b"".join(struct.pack("<Q", w) for w in words):
        raise GemmAb1bError("kernel text bytes differ from AB1b words")
    mbuild = E.MidaElf(module_name=AB1B_MODULE)
    mbuild.syms = [
        E.Sym("", 0, 0, "undef", 0, 0),
        E.Sym(AB1B_MODULE, 4, 0, "abs", 0, 0),
        E.Sym(AB1B_KERNEL, 0x12, 0, "ktext:" + AB1B_KERNEL, 0,
              len(kd.text)),
        E.Sym("llvm.xmnpu.kernel.%s.dsmem" % AB1B_KERNEL, 0x01, 0,
              "bss", 0, AB1B_DSMEM_BYTES),
    ]
    mbuild.kernels = [
        E.Kernel(name=kd.name, text=kd.text, abi=kd.abi, info=kd.info,
                 arg=kd.arg, dsmem=kd.dsmem)
    ]
    elfb = mbuild.build()
    m = E.MidaElf.parse(elfb)
    if len(m.kernels) != 1 or m.kernels[0].name != AB1B_KERNEL:
        raise GemmAb1bError("AB1b ELF kernel name mismatch")
    pk = m.kernels[0]
    if (pk.arg != AB1B_KERNEL_ARG or pk.abi != AB1B_ABI
            or pk.info != AB1B_KERNEL_INFO or pk.dsmem != AB1B_DSMEM_BYTES):
        raise GemmAb1bError("AB1b ELF metadata mismatch")
    return elfb, words


# ---------------------------------------------------------------------------
# Plan (a/c two-descriptor, 4-arg u32) and metadata
# ---------------------------------------------------------------------------
def gen_ab1b_plan(elf_name: str) -> str:
    args = " ".join("arg=" + a for a in AB1B_PLAN_ARGS)
    return "\n".join([
        "# xmnpu P2-AB1b A-window K=7 static accumulation M=8 K=7 N=512 f32 "
        "(device_verified=false)",
        "# A window 8 rows pre-packed: rows0..6=B[k,:]; row7 first 224B=A[m,k] "
        "k-major at 0x3800+4*(8*k+m)",
        "# A/C boxes 512x8 (stock unary f00=0x1700c / f10=0x100c geometry)",
        "buf a %d zero" % AB1B_INPUT_BYTES,
        "buf c %d zero" % AB1B_OUTPUT_BYTES,
        "node n0 %s %s %s %s"
        % (elf_name, AB1B_KERNEL, args, AB1B_LAUNCH),
    ]) + "\n"


def check_ab1b_plan(plan: str, elf_name: str | None = None) -> list[str]:
    issues: list[str] = []
    lines = [l.strip() for l in plan.splitlines()
             if l.strip() and not l.lstrip().startswith("#")]
    if len(lines) != 3:
        issues.append("plan must have 3 non-comment lines (2 buf + 1 node), "
                      "got %d" % len(lines))
        return issues
    if "buf a %d zero" % AB1B_INPUT_BYTES not in lines:
        issues.append("plan input buffer is not a %d zero" % AB1B_INPUT_BYTES)
    if "buf c %d zero" % AB1B_OUTPUT_BYTES not in lines:
        issues.append("plan output buffer is not c %d zero" % AB1B_OUTPUT_BYTES)
    nodes = [l for l in lines if l.startswith("node ")]
    if len(nodes) != 1:
        issues.append("plan must have exactly one node, got %d" % len(nodes))
        return issues
    node = nodes[0]
    if elf_name and (" " + elf_name + " ") not in node:
        issues.append("plan node does not reference ELF %s" % elf_name)
    if (" " + AB1B_KERNEL + " ") not in node:
        issues.append("plan node does not reference kernel %s" % AB1B_KERNEL)
    parts = node.split()
    args = [p[4:] for p in parts if p.startswith("arg=")]
    if args != list(AB1B_PLAN_ARGS):
        issues.append("plan args %r != %r" % (args, list(AB1B_PLAN_ARGS)))
    tma_args = [a for a in args if a.startswith("tma:")]
    if len(tma_args) != 2:
        issues.append("plan must have 2 TMA args, got %d" % len(tma_args))
    if any(a.startswith("tma:b:") for a in args):
        issues.append("plan must not use a tma:b descriptor")
    if any(a.startswith("u64:") for a in args):
        issues.append("plan must not use a u64 count argument")
    if (" %s " % AB1B_LAUNCH) not in (" " + node + " "):
        issues.append("plan launch line is not %s" % AB1B_LAUNCH)
    for arg in tma_args:
        seg = arg.split(":")
        if len(seg) != 7:
            issues.append("malformed TMA arg %r" % arg)
            continue
        for geom in seg[4:7]:
            dims = geom.split(",")
            if (len(dims) < 2 or dims[0] != str(AB1B_WIDTH)
                    or dims[1] != str(AB1B_ROWS)):
                issues.append("TMA %s geometry %r is not %dx%d"
                              % (seg[1], geom, AB1B_WIDTH, AB1B_ROWS))
    return issues


def _word_diff_summary(a: list[int], b: list[int]) -> dict[str, Any]:
    """Structured comparison; common indices equal/differ and length delta."""
    common = min(len(a), len(b))
    differ = [i for i in range(common) if a[i] != b[i]]
    return {
        "a_words": len(a),
        "b_words": len(b),
        "common": common,
        "differing_indices": differ,
        "only_in_a": list(range(common, len(a))),
        "only_in_b": list(range(common, len(b))),
    }


def _diff_vs_stock() -> list[str]:
    return [
        "words[0:35] identical to stock unaryABSFloat prefix (prologue 0..7, "
        "word8 d44 0xD44F7F0200000017, A_SETUP 9..33, D4C/06 marker 34); "
        "kernel metadata uses vreg11 (AB0/S1i/AB1a form) vs stock vreg10, "
        "with the same 4-arg/u32 ABI shape",
        "body replaced: stock 67-word 8-row ABS/ADD body (35..101) vs AB1b "
        "init 35..44 (word37 v4=0) + eight 61-word K=7 row groups 45..532; "
        "each k step is a00 T=4 reg2 (B) + a00 T=9 reg3 (A scalar) + sync4 "
        "low=0 + MUL + ADD; each row ends with a20 T=8 reg1 + sync4 "
        "low=0x7000; counts 112 a00 (56 T=4 + 56 T=9) / 56 MUL / 56 ADD / "
        "56 load waits / 8 a20 / 8 store waits",
        "tail: AB1b sync7/sync3/D4C-06 at 533..535; stock cleanup 536..539, "
        "stock C_SETUP 540..563, EXIT 564, 11 NOPs 565..575; total 576 "
        "words vs stock 144; no count/back-edge",
        "input/expected: stock 8x512 f32 x and y=x+1 (16384B); AB1b uses a "
        "pre-packed A window (rows0..6=B[k,:], row7 56 A[m,k] scalars) and "
        "compares all 8 output rows 16384B; A/C box geometry is unchanged",
    ]


def _diff_vs_s1d() -> list[str]:
    return [
        "S1d is 144 words: prefix 0..34 and init 35..44 identical except "
        "word37 v4=0x800 (A row1); AB1b word37 v4=0 and each k row sets "
        "v4/v9/v8 explicitly",
        "body: S1d 45..54 is one T=4/T=5 product (a00 pair + sync low=0 + "
        "MUL/ADD + a20 + store wait) then tail at 52..54; AB1b 45..532 is "
        "eight 61-word K=7 groups, each with seven T=4/T=9 pairs and a20 + "
        "store wait",
        "S1d counts 2 a00 / 1 MUL / 1 ADD / 1 low=0 / 1 a20 / 1 wait; AB1b "
        "counts 112 a00 / 56 MUL / 56 ADD / 56 low=0 / 8 a20 / 8 waits",
        "tail: S1d cleanup 55..58, C_SETUP 59..82, EXIT 83, 60 NOPs; AB1b "
        "cleanup 536..539, C_SETUP 540..563, EXIT 564, 11 NOPs; 576 vs 144 "
        "words",
        "same 4-arg k_arg 0003020304020502, ABI vreg11/dsmem128, A/C boxes "
        "512x8 and plan a/c 16384; S1d expected 2048B (row0 only), AB1b "
        "expected 16384B (all 8 rows), seeds 20261229 vs S1b",
    ]


def _diff_vs_s1i() -> list[str]:
    return [
        "AB1b keeps S1i's 35-word prefix, 10-word init (word37 v4=0), word8 "
        "d44, marker34, 4-arg k_arg 0003020304020502, ABI vreg11/dsmem128 "
        "and A/C 512x8 boxes",
        "S1i: 176 words; row0 7-word group 45..51 + seven 13-word T=4/T=5 "
        "groups 52..142 for x[r,i]*x[r,0].  AB1b: 576 words; eight 61-word "
        "groups 45..532; T=4 loads B rows 0..6 and T=9 loads 56 A scalars; "
        "no T=5",
        "S1i tail 143..145, cleanup 146..149, C_SETUP 150..173, EXIT 174, "
        "NOP 175; AB1b tail 533..535, cleanup 536..539, C_SETUP 540..563, "
        "EXIT 564, 11 NOPs 565..575 (400 extra words)",
        "counts: S1i 16 a00 / 8 low=0 / 8 a20 / 8 waits / 8 MUL / 8 ADD; "
        "AB1b 112 a00 / 56 low=0 / 56 MUL / 56 ADD / 8 a20 / 8 waits",
        "semantics: S1i y[r,i]=rn(x[r,i]*x[r,0]); AB1b y[m,i]=K=7 static "
        "sequential accumulation of A[m,k]*B[k,i] with two roundings; both "
        "compare all 8 rows 16384B; seeds 20261226 vs 20261229",
    ]


def _diff_vs_ab0() -> list[str]:
    return [
        "AB0: 144 words, M=3 K=2 N=512, three 21-word rows; A window row0/1 "
        "= B[k=0/1], rows2..7 = uniform A[m,k] via a00 T=5; 12 a00 (T=4/5), "
        "6 low=0 syncs, 6 MUL, 6 ADD, 3 a20, 3 store waits; only first 3 C "
        "rows defined/compared (6144B)",
        "AB1b: 576 words, M=8 K=7 N=512, eight 61-word rows; A window rows "
        "0..6 = B[k,:] and row7 = 56 A[m,k] scalars via a00 T=9; 112 a00 "
        "(56 T=4 + 56 T=9), 56 low=0 syncs, 56 MUL, 56 ADD, 8 a20, 8 store "
        "waits; all 8 C rows defined/compared (16384B)",
        "both share prefix/init/word37 v4=0/tail order/4-arg ABI/A/C 512x8 "
        "boxes; AB0 pads 4 NOPs (140..143) vs AB1b 11 NOPs (565..575); AB0 "
        "seed 20261227 expected 6144B vs AB1b seed 20261229 expected 16384B",
        "AB0 was the initial 2-descriptor A-window gate; AB1b keeps the "
        "same 2-descriptor/4-arg ABI and extends the static body to K=7, "
        "not a mutation of AB0 artifacts",
    ]


def _diff_vs_ab1a() -> list[str]:
    return [
        "AB1a: 192 words, M=8 K=1 N=512, eight 13-word rows; row0=B[0,:] and "
        "row1 holds A[m] at 0x800+4m via a00 T=9; one MUL/ADD per row; 8 a20; "
        "expected 16384B; device PASS",
        "AB1b: 576 words, M=8 K=7 N=512, eight 61-word rows; rows0..6=B[k,:] "
        "and row7 holds A[m,k] at 0x3800+4*(8*k+m) via a00 T=9; 7 MUL/ADD "
        "pairs per row (56 total); 8 a20; expected 16384B; not device-run",
        "AB1b generalizes AB1a's 0x800+4*m scalar recipe to 32B k-slices on "
        "row7 (base 0x3800); k=0's slice is 0x3800+4*m, matching AB1a's "
        "layout shifted to row7.  Both keep prefix/init/word37 v4=0, 4-arg "
        "ABI and A/C 512x8 boxes; no B descriptor",
        "AB1b inserts seven k sub-blocks (v4/v9/BASE_B/T4/T9/sync/MUL/ADD) "
        "before each a20; AB1a has one such sub-block per row.  Seeds are "
        "20261228 vs 20261229; AB1a input/expected are not reused",
    ]


def _diff_vs_rowparam() -> list[str]:
    return [
        "rowparam kernel is 128 words, 6-arg/3-descriptor (x,p,y), plan has "
        "4 nodes; its T=9 reads a 4-byte scalar from the p TMA window at "
        "shared offset 0x2000 and passed 1024/1024 on device",
        "AB1b is 576 words, 4-arg/2-descriptor (A,C), one node; its T=9 "
        "reads from the A window at 0x3800+4*(8*k+m) for m=0..7, k=0..6 "
        "with the same low 0x04109000/reg3 word copied from rowparam",
        "S1i supplies the verified T=5 row-aligned broadcast and T=4/T=5 "
        "MUL/ADD/a20/sync4 structure; AB1b uses T=4 for B vectors and T=9 "
        "for A scalars and removes T=5 entirely",
    ]


def ab1b_contract(meta: dict) -> dict:
    required = [
        "single kernel %s, %d words (%dB text); module %s; .bss 0x20000 with "
        "llvm.xmnpu.kernel.%s.dsmem symbol"
        % (meta["kernel"], meta["words"], meta["text_bytes"], meta["module"],
           meta["kernel"]),
        "k_arg = %s; k_abi = %s; info = %s; 4-arg/u32 ABI, sreg28/vreg11/"
        "dsmem128"
        % (meta["abi"]["arg_bytes"], meta["abi"]["abi_bytes"],
           meta["abi"]["info_bytes"]),
        "words[0:35] = stock unaryABSFloat prefix (prologue 0..7, word8 d44 "
        "0xD44F7F0200000017, A_SETUP 9..33, D4C/06 at 34); words[35:45] = "
        "init (word37 v4=0)",
        "words[45:533] = eight 61-word K=7 groups: v8 C setup; BASE_C; "
        "v1=+0.0; per k=0..6: movi v4=0x800k; BASE_B; movi v9=0x3800+"
        "4*(8k+m); a00 T=4 reg2; a00 T=9 reg3; sync4 low=0; MUL reg2; ADD "
        "reg1; then a20 T=8 reg1; sync4 low=0x7000",
        "words[533:536] = sync7 + sync3 + D4C/06; words[536:540] = stock "
        "cleanup; words[540:564] = stock C_SETUP; word564 = stock EXIT; "
        "words[565:576] = NOP",
        "plan: buf a 16384 zero; buf c 16384 zero; one node; args %s; A/C "
        "boxes 512x8; launch %s"
        % (" + ".join(meta["plan"]["args"]), meta["plan"]["launch"]),
        "input: 8x512 f32 pre-packed A window, 16384B; rows0..6 = B[k,:] "
        "(seed 20261229 plus edge lanes); row7 first 56 f32 = A[m,k] in "
        "k-major order at 0x3800+4*(8k+m); rest zero",
        "expected: independent numpy f32 8x512 = 16384B; for k=0..6: "
        "prod_k=rn(A[m,k]*B[k,i]); acc_(k+1)=rn(acc_k+prod_k), acc_0=+0.0f; "
        "no FMA; all 8 rows valid and compared",
        "no count read, no count update, no d4c/02 back-edge; word8 stock "
        "d44 kept; no B descriptor, no AB2",
        "A-scalar layout rationale: row7 base 0x3800 and index 8*k+m is the "
        "32-byte k-slice generalization of AB1a's 0x800+4*m; k=0 slice is "
        "0x3800+4*m",
        "T=9 low 0x04109000 and T=4/T=5-derived words copied from "
        "rowparam/S1i/AB0/AB1a; no unverified low field invented",
    ]
    forbidden = [
        "d4c/02 back-edge, any loop, or d02/13 count read/update",
        "removing/changing word8 stock d44 or markers 34/535",
        "changing T=9 to T=5, changing reg3, or changing the T=4 B vector "
        "word; any missing row, a00 pair, load wait, MUL, ADD, a20 or store "
        "wait",
        "tma:b descriptor, AB2, u64 count argument, third descriptor, or "
        "changing A/C box geometry, ABI, or launch",
        "leaving any of the eight C rows undefined or comparing fewer than "
        "16384 output bytes",
        "reusing AB0/S1b/S1d/S1h/S1i/AB1a/rowparam input/expected bytes or "
        "artifacts",
        "registering or running on device before exact guard registration "
        "and a lead-approved single window; no retry after a FAIL",
    ]
    return {
        "template": meta["template"],
        "probe": meta["probe"],
        "kernel": meta["kernel"],
        "words": meta["words"],
        "sha256": {
            "elf": meta["sha256"],
            "plan": meta["plan_sha256"],
            "input": meta["input_sha256"],
            "expected": meta["expected_sha256"],
        },
        "required": required,
        "forbidden": forbidden,
        "abi": meta["abi"],
        "plan": meta["plan"],
        "geometry": meta["geometry"],
        "compare": meta["compare"],
        "semantics": meta["semantics"],
        "input_row_layout": meta["input_row_layout"],
        "a_scalar_layout": meta["a_scalar_layout"],
        "differences_vs_stock": meta["differences_vs_stock"],
        "differences_vs_s1d": meta["differences_vs_s1d"],
        "differences_vs_s1i": meta["differences_vs_s1i"],
        "differences_vs_ab0": meta["differences_vs_ab0"],
        "differences_vs_ab1a": meta["differences_vs_ab1a"],
        "differences_vs_rowparam": meta["differences_vs_rowparam"],
        "risks": meta["risks"],
        "negative_tests": (
            "tools/test_xmnpu_p2_gemm_ab1b.py::"
            "test_words_and_negatives,test_plan_and_negatives,"
            "test_artifacts_determinism_and_tamper"
        ),
        "artifact_dir": AB1B_DIR_DEFAULT,
        "artifacts": [
            meta["elf_name"], meta["plan_name"], meta["input_name"],
            meta["expected_name"], "meta.json", "SHA256SUMS",
        ],
        "valid_output_bytes": AB1B_VALID_OUTPUT_BYTES,
        "guard": (
            "offline only; new ELF/plan SHA not registered by this module; "
            "guard registration and a single lead-approved window are "
            "prerequisites"
        ),
    }


def _ab1b_layout() -> dict:
    rows = []
    for m, start in enumerate(AB1B_ROW_STARTS):
        k_groups = []
        for k in range(AB1B_K):
            off = start + 3 + 8 * k
            k_groups.append({
                "k": k,
                "start": off,
                "v4_offset": "0x%X" % (AB1B_ROW_BYTES * k),
                "v9_offset": "0x%X" % (AB1B_A_BASE
                                       + 4 * (AB1B_M * k + m)),
                "a00_t4": off + 3,
                "a00_t9": off + 4,
                "load_wait": off + 5,
                "mul": off + 6,
                "add": off + 7,
            })
        rows.append({
            "row": m,
            "start": start,
            "end": start + 60,
            "c_setup": [start, start + 1],
            "acc0": start + 2,
            "v8_offset": "0x%X" % (AB1B_C_BASE + AB1B_ROW_BYTES * m),
            "k_groups": k_groups,
            "a20": start + 59,
            "store_wait": start + 60,
        })
    return {
        "prefix": [0, 34],
        "init": [35, 44],
        "row_stride_words": AB1B_ROW_STRIDE_WORDS,
        "row_groups": rows,
        "a00_positions": list(AB1B_A00_POSITIONS),
        "a20_positions": list(AB1B_A20_POSITIONS),
        "load_wait_positions": list(AB1B_LOAD_WAIT_POSITIONS),
        "store_wait_positions": list(AB1B_STORE_WAIT_POSITIONS),
        "mul_positions": list(AB1B_MUL_POSITIONS),
        "add_positions": list(AB1B_ADD_POSITIONS),
        "acc_positions": list(AB1B_ACC_POSITIONS),
        "tail_syncs_marker": [533, 535],
        "cleanup": [536, 539],
        "c_setup_start": AB1B_C_SETUP_START,
        "exit": AB1B_EXIT_POSITION,
        "pad_nops": 11,
        "word8": "stock d44 0xD44F7F0200000017",
        "word37_v4": "0x0 (S1i/AB0/AB1a form)",
        "load_wait_low": "0x0 (56 positions)",
        "store_wait_low": "0x7000 (8 positions)",
        "t9_word": "0xA000300004109000 (reg3, low 0x04109000)",
        "t4_word": "0xA000200004104000 (reg2, low 0x04104000)",
        "a_scalar_layout": (
            "row7 base 0x3800; A[m,k] at 0x3800+4*(8*k+m); 32B per k slice; "
            "k-major; generalizes AB1a 0x800+4*m"
        ),
        "b_layout": "rows0..6 = B[k,:]",
        "counts": {
            "a00": 112, "t4": 56, "t9": 56, "mul": 56, "add": 56,
            "load_wait": 56, "a20": 8, "store_wait": 8, "acc": 8,
            "row_groups": 8, "words": 576,
        },
    }


def build_ab1b_variant() -> tuple[bytes, bytes, bytes, str, dict]:
    elfb, words = build_ab1b_elf()
    sha = hashlib.sha256(elfb).hexdigest()
    x = make_ab1b_input()
    xb = x.astype("<f4").tobytes()
    yb = simulate_ab1b(x).astype("<f4").tobytes()
    if len(yb) != AB1B_EXPECTED_BYTES:
        raise GemmAb1bError("expected bytes %d != %d"
                           % (len(yb), AB1B_EXPECTED_BYTES))
    arg_raw = list(struct.unpack("<4H", AB1B_KERNEL_ARG))
    elf_name = "probe_%s_%s.elf" % (AB1B_KERNEL, sha[:10])
    plan = gen_ab1b_plan(elf_name)
    issues = check_ab1b_plan(plan, elf_name)
    if issues:
        raise GemmAb1bError("AB1b plan check failed: " + "; ".join(issues))
    meta = {
        "probe": AB1B_PROBE,
        "template": AB1B_TEMPLATE,
        "device_verified": False,
        "variant": "ab1b",
        "kernel": AB1B_KERNEL,
        "module": AB1B_MODULE,
        "words": len(words),
        "text_bytes": len(words) * 8,
        "elf_name": elf_name,
        "sha256": sha,
        "elf_bytes": len(elfb),
        "input_name": AB1B_STEM + ".input.bin",
        "input_bytes": len(xb),
        "input_sha256": hashlib.sha256(xb).hexdigest(),
        "expected_name": AB1B_STEM + ".expected.bin",
        "expected_bytes": len(yb),
        "expected_sha256": hashlib.sha256(yb).hexdigest(),
        "valid_output_bytes": AB1B_VALID_OUTPUT_BYTES,
        "plan_name": AB1B_STEM + ".xkg",
        "plan_sha256": hashlib.sha256(plan.encode()).hexdigest(),
        "input_seed": AB1B_INPUT_SEED,
        "a_values": [list(row) for row in AB1B_A_VALUES],
        "b_edges": [[int(lane), float(value)]
                    for lane, value in AB1B_B_EDGES],
        "b_lane511": [float(v) for v in AB1B_B_LANE511],
        "abi": {
            "sreg": 28,
            "vreg": 11,
            "dsmem_units": AB1B_DSMEM_UNITS,
            "bss_bytes": AB1B_DSMEM_BYTES,
            "control_raw": 0x2620,
            "mode_raw": 0x18,
            "info_word2": 7,
            "arg_raw": arg_raw,
            "arg_bytes": AB1B_KERNEL_ARG.hex(),
            "abi_bytes": AB1B_ABI.hex(),
            "info_bytes": AB1B_KERNEL_INFO.hex(),
            "dsmem_symbol": "llvm.xmnpu.kernel.%s.dsmem" % AB1B_KERNEL,
        },
        "tma": {
            "A": {"slot": 0, "gid": 0, "box": "512x8 f32",
                  "p1": "512,8,1", "p2": "512,8,1,1", "p3": "512,8,1,1",
                  "window": "0x0000",
                  "rows_used": "0..6 B rows; row7 A scalars"},
            "C": {"slot": 2, "gid": 1, "box": "512x8 f32",
                  "p1": "512,8,1", "p2": "512,8,1,1", "p3": "512,8,1,1",
                  "window": "0x10000"},
            "B": "absent; AB1b uses only the 2-descriptor a/c layout",
        },
        "semantics": (
            "for m=0..7,i=0..511: for k=0..6: prod_k=rn(A[m,k]*B[k,i]); "
            "acc_(k+1)=rn(acc_k+prod_k), acc_0=+0.0f; out[m,i]=acc_7; "
            "a00 T=4 reg2 loads B[k,:], a00 T=9 reg3 loads the 4-byte "
            "uniform A[m,k]; MUL 602/00 + ADD 602/01, two f32 roundings, "
            "no FMA; all 8 output rows defined/compared"
        ),
        "a_scalar_layout": (
            "row7 base 0x3800; A[m,k] at 0x3800+4*(8*k+m) for m=0..7, "
            "k=0..6 (56 f32, 224B); k-major, 32B per k slice; this is the "
            "row7 generalization of AB1a's 0x800+4*m row1 recipe"
        ),
        "geometry": {
            "A_box": "512x8 f32",
            "C_box": "512x8 f32",
            "input_rows": AB1B_ROWS,
            "output_rows": AB1B_ROWS,
            "input_bytes": len(xb),
            "output_bytes": AB1B_OUTPUT_BYTES,
            "expected_bytes": len(yb),
            "valid_output_bytes": AB1B_VALID_OUTPUT_BYTES,
            "computed_output_rows": list(range(AB1B_M)),
            "compared_output_rows": list(range(AB1B_M)),
            "undefined_output_rows": [],
            "kernel_a_rows_used": list(range(AB1B_ROWS)),
            "kernel_a_rows_loaded_unused": [],
            "tma_store_rows": AB1B_ROWS,
            "note": ("A window rows0..6=B[k,:] (k=0..6), row7 first 56 "
                     "f32=A[m,k] k-major; all eight C rows are written "
                     "by eight a20 T=8 stores and compared; no undefined "
                     "output row remains."),
        },
        "compare": {
            "rows": list(range(AB1B_M)),
            "bytes": len(yb),
            "note": ("compare all 8 output rows 16384B with expected; "
                     "valid_output_bytes=16384"),
        },
        "input_row_layout": {
            "row0": "B[0,:] (512 f32), seed 20261229 + edges",
            "row1": "B[1,:] (512 f32), seed 20261229 + edges",
            "row2": "B[2,:] (512 f32), seed 20261229 + edges",
            "row3": "B[3,:] (512 f32), seed 20261229 + edges",
            "row4": "B[4,:] (512 f32), seed 20261229 + edges",
            "row5": "B[5,:] (512 f32), seed 20261229 + edges",
            "row6": "B[6,:] (512 f32), seed 20261229 + edges",
            "row7": ("A[m,k] k-major at 0x3800+4*(8*k+m), m=0..7,k=0..6 "
                     "(56 f32 at byte offsets 0x3800..0x38dc); rest zero"),
            "seed": AB1B_INPUT_SEED,
            "note": ("rows0..6 are B[0..6,:]; row7 is the A-scalar row. "
                     "Every B row has lanes 0..3 = -0.0, 2.0, 1e-10, "
                     "-1e-10 and lane 511 = [1e20, 1e20, -1e20, -1e20, "
                     "-1e20, -1e20, -1e20]; A includes 0.0, -0.0, 1e-20 "
                     "and 3.25. No non-finite inputs."),
        },
        "layout": _ab1b_layout(),
        "differences_vs_stock": _diff_vs_stock(),
        "differences_vs_s1d": _diff_vs_s1d(),
        "differences_vs_s1i": _diff_vs_s1i(),
        "differences_vs_ab0": _diff_vs_ab0(),
        "differences_vs_ab1a": _diff_vs_ab1a(),
        "differences_vs_rowparam": _diff_vs_rowparam(),
        "risks": [
            "first new risk: 56 repeated 2xa00 + sync4 low=0 sequences "
            "versus AB1a's 8; if one wait/order is wrong, later B/A reads "
            "can use stale data or a lane/row becomes zero/1.0.  This "
            "exact static repetition is not device-verified",
            "K accumulation must be sequential k=0..6 with one product "
            "rounding and one add rounding per step, no FMA.  A finite "
            "low-bit difference versus the independent reference is an "
            "order/FMA issue to analyze offline, not retry",
            "A scalar row7 packing is 0x3800+4*(8*k+m); a wrong v9 offset "
            "or k-major order shows as a per-k or per-row scale/zero "
            "pattern.  The row7 k-slices are 32 bytes; row7 remainder "
            "must stay zero",
            "A_SETUP loads 8 rows (rows0..6 B, row7 A scalars); C_SETUP "
            "stores all 8 computed C rows (16384B).  No output row may be "
            "left undefined; per-row a20+wait repeats eight times",
            "AB1b has no T=5 and no B descriptor; all T=4/T=9/MUL/ADD/"
            "a20/sync words are copied from verified S1i/AB0/AB1a/"
            "rowparam forms.  Guard strict is expected to reject the "
            "unregistered new SHA and likely flag repeated sync/control "
            "forms",
            "failure triage: (1) all 1.0/wrong even row0 -> d44/load-wait "
            "or TMA setup; (2) row/k-dependent zero/scale -> v4/v9 offset "
            "or row7 packing; (3) consistent k-th-order low-bit errors -> "
            "expected no-FMA order; (4) all 8 rows nonzero but one wrong "
            "-> a single missing wait/a20.  Do not retry",
        ],
    }
    meta["plan"] = {
        "buffers": ["a %d zero" % AB1B_INPUT_BYTES,
                    "c %d zero" % AB1B_OUTPUT_BYTES],
        "nodes": 1,
        "args": list(AB1B_PLAN_ARGS),
        "launch": AB1B_LAUNCH,
    }
    meta["contract"] = ab1b_contract(meta)
    return elfb, xb, yb, plan, meta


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


def _write_ab1b_files(out_dir: str, meta: dict, elfb: bytes, xb: bytes,
                      yb: bytes, plan: str) -> None:
    payloads = _artifact_payloads(meta, elfb, xb, yb, plan)
    for name, data in payloads.items():
        with open(os.path.join(out_dir, name), "wb") as fh:
            fh.write(data)


def check_ab1b_artifacts(out_dir: str | None = None) -> list[str]:
    """Verify an existing AB1b directory against a fresh in-memory build.

    Returns a list of issues (empty means clean).  Used by ``--check`` and by
    tests to fail closed on a wrong file set, wrong SHA-256 sum, or changed
    artifact bytes.
    """
    out_dir = out_dir or AB1B_DIR_DEFAULT
    issues: list[str] = []
    if not os.path.isdir(out_dir):
        return ["artifact directory missing: %s" % out_dir]
    try:
        elfb, xb, yb, plan, meta = build_ab1b_variant()
    except GemmAb1bError as e:
        return ["AB1b build failed: %s" % e]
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
        if hashlib.sha256(got).hexdigest() != hashlib.sha256(data).hexdigest():
            issues.append("artifact %s SHA-256 differs from fresh build"
                          % name)
    sums_path = os.path.join(out_dir, "SHA256SUMS")
    if not os.path.isfile(sums_path):
        issues.append("missing artifact SHA256SUMS")
    else:
        listed_names = sorted(payloads)
        sums_expected = "".join(
            "%s  %s\n" % (hashlib.sha256(payloads[n]).hexdigest(), n)
            for n in listed_names
        ).encode()
        with open(sums_path, "rb") as fh:
            sums_got = fh.read()
        if sums_got != sums_expected:
            issues.append("SHA256SUMS differs from fresh build")
        listed = {}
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
            if hashlib.sha256(got).hexdigest() != digest:
                issues.append("SHA256SUMS digest mismatch for %s" % name)
    return issues


def emit_ab1b(out_dir: str | None = None) -> dict:
    """Build and write ab1b artifacts plus meta.json and SHA256SUMS."""
    out_dir = out_dir or AB1B_DIR_DEFAULT
    os.makedirs(out_dir, exist_ok=True)
    elfb, xb, yb, plan, meta = build_ab1b_variant()
    _write_ab1b_files(out_dir, meta, elfb, xb, yb, plan)
    payloads = _artifact_payloads(meta, elfb, xb, yb, plan)
    names = sorted(payloads)
    lines = ["%s  %s" % (hashlib.sha256(payloads[n]).hexdigest(), n)
             for n in names]
    with open(os.path.join(out_dir, "SHA256SUMS"), "w") as fh:
        fh.write("\n".join(lines) + "\n")
    return meta


def load_ab1b_meta(out_dir: str | None = None) -> dict:
    path = os.path.join(out_dir or AB1B_DIR_DEFAULT, "meta.json")
    with open(path) as fh:
        return json.load(fh)


def _summary(meta: dict) -> str:
    return (
        "AB1b words=%d elf=%s sha256=%s plan=%s plan_sha256=%s "
        "input_sha256=%s expected_sha256=%s input_bytes=%d "
        "expected_bytes=%d valid_output_bytes=%d"
        % (meta["words"], meta["elf_name"], meta["sha256"],
           meta["plan_name"], meta["plan_sha256"], meta["input_sha256"],
           meta["expected_sha256"], meta["input_bytes"],
           meta["expected_bytes"], meta["valid_output_bytes"])
    )


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description="P2-AB1b A-window K=7 static accumulation probe "
                    "(offline only)")
    ap.add_argument("--build", action="store_true",
                    help="build and write ELF/plan/input/expected/meta/"
                         "SHA256SUMS")
    ap.add_argument("--emit", action="store_true",
                    help="alias of --build (AB0-style flag)")
    ap.add_argument("--check", action="store_true",
                    help="verify existing artifacts against a fresh build; "
                         "write nothing")
    ap.add_argument("--out-dir", default=None,
                    help="output directory (default: %s)" % AB1B_DIR_DEFAULT)
    ap.add_argument("--list", action="store_true",
                    help="print metadata/sha of the current output directory")
    args = ap.parse_args(argv)
    try:
        if args.build or args.emit:
            meta = emit_ab1b(args.out_dir)
        elif args.check:
            issues = check_ab1b_artifacts(args.out_dir)
            if issues:
                print("AB1b CHECK: FAIL (%d issues)" % len(issues))
                for issue in issues:
                    print("  - " + issue)
                return 1
            meta = load_ab1b_meta(args.out_dir)
            print("AB1b CHECK: OK")
        elif args.list:
            meta = load_ab1b_meta(args.out_dir)
        else:
            _, _, _, _, meta = build_ab1b_variant()
    except (GemmAb1bError, OSError) as e:
        print("AB1b ERROR: %s" % e, file=sys.stderr)
        return 1
    print(_summary(meta))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
