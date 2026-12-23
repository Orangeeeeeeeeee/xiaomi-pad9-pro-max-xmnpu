#!/usr/bin/env python3
"""P2-AB1a: A-window 4-byte uniform broadcast probe, M=8 K=1 N=512 f32.

Offline-only generator for the next gate after AB0 (notes/xmnpu-p2-gemm-next.md
§4.1): isolate the rowparam-verified ``a00 T=9`` 4-byte uniform offset inside
the stock A/C 8-row window, with the stock 4-argument ABI and only two TMA
descriptors (A and C).

Contract
--------
* One kernel, 192 words, stock 4-argument ABI (sreg28/vreg11/dsmem128),
  stock A/C 512x8 TMA setup (A f00=0x1700c, C f10=0x100c), stock word8 d44,
  no count read/update and no d4c/02 back-edge.
* The A window (8x512 f32) is pre-packed by the host:
      row 0 = B[0,:] (512 f32)          (a00 T=4, vector offset v4=0x000)
      row 1 = first 8 f32 are A[m,0]    (a00 T=9, uniform offset v9=0x800+4*m)
      rows 2..7 = zero and unused
  T=9 is copied word-for-word from the rowparam probe (low 0x04109000);
  T=4, MUL 602/00, ADD 602/01, a20 T=8 and sync4 low=0/0x7000 are copied
  from S1i/AB0.  No new low field is guessed.
* For each output row m=0..7, one 13-word group:
      movi_v v4=0; BASE_B; movi_v v9=0x800+4m; movi_v v8=0x10000+0x800m;
      BASE_C; a00 T=4 reg2; a00 T=9 reg3; sync4 low=0; v1=+0.0;
      MUL reg2; ADD reg1; a20 T=8 reg1; sync4 low=0x7000.
  Semantics: acc=rn(+0.0f + rn(A[m,0]*B[0,i])) for every m=0..7, no FMA.
  All eight C rows are computed and compared: expected 8x512 f32 = 16384 B.
* The body replaces S1i/AB0's varying row group with eight identical T=9
  groups, then places sync7/sync3/D4C-06, stock cleanup/C_SETUP/EXIT and
  NOP padding at the stock-consistent positions established by AB0.

This module is offline-only.  It never accesses adb/the device and never
modifies the guard.  A new ELF/plan SHA must be exact-registered before any
lead-approved single device window.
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


class GemmAb1aError(Exception):
    pass


# ---------------------------------------------------------------------------
# Pinned geometry / names / ABI
# ---------------------------------------------------------------------------
AB1_DIR_DEFAULT = os.path.join("artifacts", "xmnpu", "p2gemm_static", "ab1")
AB1_M = 8
AB1_K = 1
AB1_N = 512
AB1_WIDTH = 512
AB1_ROWS = 8
AB1_INPUT_SEED = 20261228
AB1_KERNEL = "ProbeGemmAb1aM8K1N512F32"
AB1_MODULE = "probe_p2_gemm_ab1a.mida"
AB1_TEMPLATE = "gemm_probe_ab1a_f32"
AB1_PROBE = "P2-AB1a"
AB1_STEM = "gemm_ab1a_m8k1n512"
AB1_INPUT_BYTES = AB1_ROWS * AB1_WIDTH * 4
AB1_OUTPUT_BYTES = AB1_ROWS * AB1_WIDTH * 4
AB1_EXPECTED_BYTES = AB1_M * AB1_N * 4
AB1_VALID_OUTPUT_BYTES = AB1_EXPECTED_BYTES
AB1_GEOMETRY = "512,8,1:512,8,1,1:512,8,1,1"
AB1_DSMEM_UNITS = 128
AB1_DSMEM_BYTES = AB1_DSMEM_UNITS * 1024
AB1_KERNEL_ARG = bytes.fromhex("0003020304020502")
AB1_KERNEL_INFO = bytes.fromhex("000000000000000007000000")
AB1_ABI = bytes.fromhex("1c0b00012026000018000000")
AB1_A_VALUES = (1.0, -0.5, 0.0, -0.0, 2.0, 1e-20, -1.5, 3.25)
AB1_B_EDGES = (
    (0, -0.0),
    (1, 2.0),
    (2, 1e-10),
    (3, -1e-10),
    (511, 1e20),
)
AB1_PLAN_ARGS = (
    "tma:a:3:0:" + AB1_GEOMETRY,
    "tma:c:3:1:" + AB1_GEOMETRY,
    "u32:0",
    "u32:0",
)
AB1_LAUNCH = "block=512 dispatch=1 traversal=0 shared=0x20000"
AB1_TOTAL_WORDS = 192

# ---------------------------------------------------------------------------
# Exact stock slices and instruction words
# ---------------------------------------------------------------------------
# The stock unaryABSFloat words are the device-PASS source of the S1x
# skeleton.  Copy the local instruction words below (rather than importing
# the S1 generator) so AB1a can be audited in isolation.
AB1_STOCK_WORDS = tuple(V5.STOCK_UNARY_WORDS)
if len(AB1_STOCK_WORDS) != 144:
    raise GemmAb1aError("stock unary words length %d != 144"
                        % len(AB1_STOCK_WORDS))
AB1_PREFIX_WORDS = tuple(AB1_STOCK_WORDS[0:35])
AB1_CLEANUP_WORDS = tuple(AB1_STOCK_WORDS[102:106])
AB1_C_SETUP_WORDS = tuple(AB1_STOCK_WORDS[106:130])
AB1_EXIT_WORD = AB1_STOCK_WORDS[130]

AB1_D4C06_WORD = 0xD4C00F0600000000
AB1_W_NOP = A.nop()
AB1_W_RAMP0 = A.movi_v(1, 2)
AB1_W_RAMP1 = A.op_(0x602, 0x33, 0x1100, reg=0)
AB1_W_INIT_V4 = A.movi_v(4, 0)
AB1_W_BASE_B = A.vec_binary(0x14, reg=4, src_a=0, src_b=4, mode=1)
AB1_W_INIT_A0 = A.movi_v(5, 0)
AB1_W_INIT_C = A.movi_v(8, 0x10000)
AB1_W_BASE_C = A.vec_binary(0x14, reg=8, src_a=0, src_b=8, mode=1)
AB1_W_STEP_B_IMM = A.movi_v(6, 0x800)
AB1_W_STEP_A_IMM = A.movi_v(7, 4)
AB1_W_ACC0 = A.movi_v(1, 0)
AB1_W_A00_B = A.word(0xA00, 0x00, 0x04100000 | (4 << 12), reg=2, b5l=0)
AB1_W_A00_A = A.word(0xA00, 0x00, 0x04100000 | (9 << 12), reg=3, b5l=0)
AB1_W_SYNC_LOW0 = A.sync(0x01, 0, 0, 4)
AB1_W_SYNC_WAIT = A.sync(0x01, 0x7000, 0, 4)
AB1_W_MUL = A.vec_binary(0x00, reg=2, src_a=2, src_b=3, mode=1)
AB1_W_ADD = A.vec_binary(0x01, reg=1, src_a=1, src_b=2, mode=1)
AB1_W_A20_OUT = A.word(0xA20, 0x00, 0x04100000 | (8 << 12), reg=1, b5l=0)
AB1_W_SYNC7 = A.sync(0x01, 0, 0, 7)
AB1_W_SYNC3 = A.sync(0x02, 0, 0, 3)

AB1_INIT_WORDS = (
    AB1_W_RAMP0,
    AB1_W_RAMP1,
    AB1_W_INIT_V4,           # word37: B row starts at A row0
    AB1_W_BASE_B,
    AB1_W_INIT_A0,           # retained S1d/S1i setup word (T=5 not used)
    AB1_W_INIT_C,
    AB1_W_BASE_C,
    AB1_W_STEP_B_IMM,
    AB1_W_STEP_A_IMM,
    AB1_W_ACC0,
)

AB1_ROW_STARTS = tuple(45 + 13 * m for m in range(AB1_M))
AB1_T4_POSITIONS = tuple(s + 5 for s in AB1_ROW_STARTS)
AB1_T9_POSITIONS = tuple(s + 6 for s in AB1_ROW_STARTS)
AB1_LOAD_WAIT_POSITIONS = tuple(s + 7 for s in AB1_ROW_STARTS)
AB1_A20_POSITIONS = tuple(s + 11 for s in AB1_ROW_STARTS)
AB1_STORE_WAIT_POSITIONS = tuple(s + 12 for s in AB1_ROW_STARTS)
AB1_A00_POSITIONS = tuple(
    pos for pair in zip(AB1_T4_POSITIONS, AB1_T9_POSITIONS) for pos in pair)
AB1_TAIL_SYNC_POSITIONS = (149, 150)
AB1_MARKER_POSITIONS = (34, 151)
AB1_D44_POSITIONS = (8, 155)
AB1_CLEANUP_POSITIONS = (152, 153, 154, 155)
AB1_C_SETUP_START = 156
AB1_EXIT_POSITION = 180
AB1_PAD_NOP_POSITIONS = tuple(range(181, AB1_TOTAL_WORDS))
AB1_COUNT_READ_WORD = 0xD02FAF1300006004
AB1_COUNT_UPDATE_WORD = 0xD02FAF130000C004
AB1_WORD_T9 = 0xA000300004109000
AB1_WORD_T4 = 0xA000200004104000


def _opcode(w: int) -> int:
    return (w >> 52) & 0xFFF


def _b4(w: int) -> int:
    return (w >> 48) & 0xFF


def _check_recipe() -> None:
    """Fail hard if the stock helper or ABI no longer matches the recipe."""
    if len(AB1_STOCK_WORDS) != 144:
        raise GemmAb1aError("stock words length != 144")
    if A.make_abi(28, 11, AB1_DSMEM_UNITS, control_raw=0x2620,
                  mode_raw=0x18) != AB1_ABI:
        raise GemmAb1aError("AB1_ABI does not encode sreg28/vreg11/dsmem128")
    if len(AB1_KERNEL_ARG) != 8 or len(AB1_KERNEL_INFO) != 12:
        raise GemmAb1aError("AB1a ABI byte lengths unexpected")
    if AB1_STOCK_WORDS[8] != 0xD44F7F0200000017:
        raise GemmAb1aError("stock word8 is not the expected d44")
    if AB1_W_A00_B != AB1_WORD_T4:
        raise GemmAb1aError("a00 T=4 reg2 word changed from 0x%016X"
                            % AB1_WORD_T4)
    if AB1_W_A00_A != AB1_WORD_T9:
        raise GemmAb1aError("a00 T=9 reg3 word changed from 0x%016X"
                            % AB1_WORD_T9)
    if AB1_INIT_WORDS[2] != A.movi_v(4, 0):
        raise GemmAb1aError("word37 is not movi_v v4=0")
    if len(AB1_INIT_WORDS) != 10:
        raise GemmAb1aError("AB1a init words are not 10 words")


_check_recipe()


# ---------------------------------------------------------------------------
# Input packing / reference
# ---------------------------------------------------------------------------
def make_ab1a_input() -> np.ndarray:
    """Return the canonical 8x512 f32 pre-packed A window.

    Row 0 is B[0,:] (normal seed 20261228 plus explicit edge lanes).  Row 1
    starts with the eight f32 scalars A[m,0] at byte offsets 0x800+4*m; its
    remaining 504 lanes are zero.  Rows 2..7 are zero and unused by the
    kernel.  The edge lanes exercise signed zero, tiny/normal and large finite
    values without introducing non-finite inputs.
    """
    rng = np.random.default_rng(AB1_INPUT_SEED)
    b = rng.standard_normal(AB1_N).astype(np.float32)
    for lane, value in AB1_B_EDGES:
        b[lane] = np.float32(value)
    x = np.zeros((AB1_ROWS, AB1_WIDTH), dtype=np.float32)
    x[0, :] = b
    x[1, :AB1_M] = np.asarray(AB1_A_VALUES, dtype=np.float32)
    return np.ascontiguousarray(x, dtype=np.float32)


def unpack_ab1a(x) -> tuple[np.ndarray, np.ndarray]:
    """Unpack the packed window into A scalars (8,) and B row (512,)."""
    arr = np.asarray(x, dtype=np.float32)
    if arr.shape != (AB1_ROWS, AB1_WIDTH):
        raise GemmAb1aError("AB1a input shape %r != (%d, %d)"
                           % (arr.shape, AB1_ROWS, AB1_WIDTH))
    a = arr[1, :AB1_M].copy()
    b = arr[0, :].copy()
    return a, b


def simulate_ab1a(x) -> np.ndarray:
    """Independent numpy reference for AB1a (f32, no FMA).

    The hardware path is a00 T=4 (B row), a00 T=9 (A scalar broadcast),
    MUL, then ADD onto a +0.0 accumulator, so:
        out[m,i] = rn(+0.0f + rn(A[m]*B[0,i]))
    Every one of the eight output rows is valid.
    """
    a, b = unpack_ab1a(x)
    out = np.zeros((AB1_M, AB1_N), dtype=np.float32)
    for m in range(AB1_M):
        prod = np.multiply(np.float32(a[m]), b, dtype=np.float32)
        out[m] = np.add(np.float32(0.0), prod, dtype=np.float32)
    return out.astype(np.float32)


# ---------------------------------------------------------------------------
# Words / checks
# ---------------------------------------------------------------------------
def ab1a_row_group(row: int) -> list[int]:
    """Return one 13-word row group for output row 0..7."""
    if row not in range(AB1_M):
        raise GemmAb1aError("AB1a row %r out of range 0..%d"
                           % (row, AB1_M - 1))
    return [
        A.movi_v(4, 0),
        AB1_W_BASE_B,
        A.movi_v(9, 0x800 + 4 * row),
        A.movi_v(8, 0x10000 + 0x800 * row),
        AB1_W_BASE_C,
        AB1_W_A00_B,
        AB1_W_A00_A,
        AB1_W_SYNC_LOW0,
        AB1_W_ACC0,
        AB1_W_MUL,
        AB1_W_ADD,
        AB1_W_A20_OUT,
        AB1_W_SYNC_WAIT,
    ]


def ab1a_row_groups() -> list[int]:
    out: list[int] = []
    for row in range(AB1_M):
        out += ab1a_row_group(row)
    if len(out) != 13 * AB1_M:
        raise GemmAb1aError("AB1a row groups length %d != %d"
                           % (len(out), 13 * AB1_M))
    return out


def build_ab1a_words() -> list[int]:
    """Return the exact 192-word AB1a text."""
    tail = (
        [AB1_W_SYNC7, AB1_W_SYNC3, AB1_D4C06_WORD]
        + list(AB1_CLEANUP_WORDS) + list(AB1_C_SETUP_WORDS)
        + [AB1_EXIT_WORD]
    )
    words = (
        list(AB1_PREFIX_WORDS) + list(AB1_INIT_WORDS) + ab1a_row_groups()
        + tail
    )
    if len(words) > AB1_TOTAL_WORDS:
        raise GemmAb1aError("AB1a raw words %d > %d"
                           % (len(words), AB1_TOTAL_WORDS))
    while len(words) < AB1_TOTAL_WORDS:
        words.append(AB1_W_NOP)
    return words


def check_ab1a_words(words) -> list[str]:
    issues: list[str] = []
    words = list(words)

    def chk(cond: bool, msg: str) -> None:
        if not cond:
            issues.append(msg)

    if len(words) != AB1_TOTAL_WORDS:
        return ["text words %d != %d" % (len(words), AB1_TOTAL_WORDS)]
    expected = build_ab1a_words()
    chk(words == expected,
        "AB1a words must equal the fixed 192-word construction")
    chk(words[0:35] == list(AB1_PREFIX_WORDS),
        "words[0:35] must equal stock unary (word8 d44, A_SETUP, marker34)")
    chk(words[34] == AB1_D4C06_WORD, "word34 must be d4c/06 marker")
    chk(words[8] == AB1_STOCK_WORDS[8]
        and _opcode(words[8]) == 0xD44,
        "word8 must be the stock d44")
    chk(words[35:45] == list(AB1_INIT_WORDS),
        "init 35..44 mismatch")
    chk(words[37] == A.movi_v(4, 0),
        "word37 must be movi_v v4=0 (S1i/AB0 form)")
    chk(words[45:149] == ab1a_row_groups(),
        "words 45..148 must equal the eight 13-word T=9 row groups")
    chk(words[149:152] == [AB1_W_SYNC7, AB1_W_SYNC3, AB1_D4C06_WORD],
        "tail sync7/sync3/marker 149..151 mismatch")
    chk(words[152:156] == list(AB1_CLEANUP_WORDS),
        "cleanup 152..155 must equal stock cleanup")
    chk(words[156:180] == list(AB1_C_SETUP_WORDS),
        "C_SETUP 156..179 must equal stock C_SETUP")
    chk(words[180] == AB1_EXIT_WORD, "EXIT must be at word180")
    chk(all(w == AB1_W_NOP for w in words[181:]),
        "words 181..191 must be NOP padding")
    a00s = [i for i, w in enumerate(words) if _opcode(w) == 0xA00]
    a20s = [i for i, w in enumerate(words) if _opcode(w) == 0xA20]
    chk(a00s == list(AB1_A00_POSITIONS),
        "a00 positions %r != %r" % (a00s, list(AB1_A00_POSITIONS)))
    chk(a20s == list(AB1_A20_POSITIONS),
        "a20 positions %r != %r" % (a20s, list(AB1_A20_POSITIONS)))
    markers = [i for i, w in enumerate(words) if w == AB1_D4C06_WORD]
    chk(markers == list(AB1_MARKER_POSITIONS),
        "marker positions %r != %r" % (markers, list(AB1_MARKER_POSITIONS)))
    d44s = [i for i, w in enumerate(words) if _opcode(w) == 0xD44]
    chk(d44s == list(AB1_D44_POSITIONS),
        "d44 positions %r != %r" % (d44s, list(AB1_D44_POSITIONS)))
    low0s = [i for i, w in enumerate(words) if w == AB1_W_SYNC_LOW0]
    chk(low0s == list(AB1_LOAD_WAIT_POSITIONS),
        "sync4 low=0 positions %r != %r"
        % (low0s, list(AB1_LOAD_WAIT_POSITIONS)))
    waits = [i for i, w in enumerate(words) if w == AB1_W_SYNC_WAIT]
    chk(waits == list(AB1_STORE_WAIT_POSITIONS),
        "sync4 low=0x7000 positions %r != %r"
        % (waits, list(AB1_STORE_WAIT_POSITIONS)))
    chk(words[149] == AB1_W_SYNC7 and words[150] == AB1_W_SYNC3,
        "tail 149/150 must be sync7/sync3")
    chk(all(w != AB1_COUNT_READ_WORD for w in words),
        "AB1a must not contain the count read")
    chk(all(w != AB1_COUNT_UPDATE_WORD for w in words),
        "AB1a must not contain the count update")
    chk(not any(_opcode(w) == 0xD4C and _b4(w) == 0x02 for w in words),
        "AB1a must not contain any d4c/02 back-edge")
    chk(not any(_opcode(w) == 0xD02 and _b4(w) == 0x13 for w in words),
        "AB1a must not contain any d02/13 count instruction")
    for pos in AB1_T4_POSITIONS:
        w = words[pos]
        chk(((w >> 12) & 0xF) == 4,
            "a00 T=4 word%d T=%d" % (pos, (w >> 12) & 0xF))
        chk(A.reg_of(w) == 2,
            "a00 T=4 word%d reg=%d" % (pos, A.reg_of(w)))
    for pos in AB1_T9_POSITIONS:
        w = words[pos]
        chk(((w >> 12) & 0xF) == 9,
            "a00 T=9 word%d T=%d" % (pos, (w >> 12) & 0xF))
        chk(A.reg_of(w) == 3,
            "a00 T=9 word%d reg=%d" % (pos, A.reg_of(w)))
    for pos in AB1_A20_POSITIONS:
        w = words[pos]
        chk(((w >> 12) & 0xF) == 8 and A.reg_of(w) == 1,
            "a20 word%d must be T=8 reg=1" % pos)
    for row, start in enumerate(AB1_ROW_STARTS):
        chk(words[start + 2] == A.movi_v(9, 0x800 + 4 * row),
            "row%d v9 offset mismatch" % row)
        chk(words[start + 3] == A.movi_v(8, 0x10000 + 0x800 * row),
            "row%d v8 C offset mismatch" % row)
        chk(words[start + 8] == AB1_W_ACC0,
            "row%d accumulator must start at +0.0" % row)
    t4 = [i for i, w in enumerate(words)
          if _opcode(w) == 0xA00 and ((w >> 12) & 0xF) == 4]
    t9 = [i for i, w in enumerate(words)
          if _opcode(w) == 0xA00 and ((w >> 12) & 0xF) == 9]
    t5 = [i for i, w in enumerate(words)
          if _opcode(w) == 0xA00 and ((w >> 12) & 0xF) == 5]
    chk(t4 == list(AB1_T4_POSITIONS),
        "a00 T=4 positions %r != %r" % (t4, list(AB1_T4_POSITIONS)))
    chk(t9 == list(AB1_T9_POSITIONS),
        "a00 T=9 positions %r != %r" % (t9, list(AB1_T9_POSITIONS)))
    chk(not t5, "AB1a must not contain a00 T=5")
    return issues


# ---------------------------------------------------------------------------
# ELF
# ---------------------------------------------------------------------------
def build_ab1a_elf() -> tuple[bytes, list[int]]:
    words = build_ab1a_words()
    issues = check_ab1a_words(words)
    if issues:
        raise GemmAb1aError("AB1a words check failed: " + "; ".join(issues))
    _check_recipe()
    asm = A.Asm()
    asm.words_raw(words)
    kd = A.kernel_def(AB1_KERNEL, asm, sreg=28, vreg=11,
                      arg=AB1_KERNEL_ARG, dsmem=AB1_DSMEM_BYTES,
                      abi=AB1_ABI, info=AB1_KERNEL_INFO,
                      control_raw=0x2620, mode_raw=0x18, align=128)
    if len(kd.text) != len(words) * 8:
        raise GemmAb1aError("kernel text length %d != %d"
                           % (len(kd.text), len(words) * 8))
    if kd.text != b"".join(struct.pack("<Q", w) for w in words):
        raise GemmAb1aError("kernel text bytes differ from AB1a words")
    mbuild = E.MidaElf(module_name=AB1_MODULE)
    mbuild.syms = [
        E.Sym("", 0, 0, "undef", 0, 0),
        E.Sym(AB1_MODULE, 4, 0, "abs", 0, 0),
        E.Sym(AB1_KERNEL, 0x12, 0, "ktext:" + AB1_KERNEL, 0,
              len(kd.text)),
        E.Sym("llvm.xmnpu.kernel.%s.dsmem" % AB1_KERNEL, 0x01, 0,
              "bss", 0, AB1_DSMEM_BYTES),
    ]
    mbuild.kernels = [
        E.Kernel(name=kd.name, text=kd.text, abi=kd.abi, info=kd.info,
                 arg=kd.arg, dsmem=kd.dsmem)
    ]
    elfb = mbuild.build()
    m = E.MidaElf.parse(elfb)
    if len(m.kernels) != 1 or m.kernels[0].name != AB1_KERNEL:
        raise GemmAb1aError("AB1a ELF kernel name mismatch")
    pk = m.kernels[0]
    if (pk.arg != AB1_KERNEL_ARG or pk.abi != AB1_ABI
            or pk.info != AB1_KERNEL_INFO or pk.dsmem != AB1_DSMEM_BYTES):
        raise GemmAb1aError("AB1a ELF metadata mismatch")
    return elfb, words


# ---------------------------------------------------------------------------
# Plan (a/c two-descriptor, 4-arg u32) and metadata
# ---------------------------------------------------------------------------
def gen_ab1a_plan(elf_name: str) -> str:
    args = " ".join("arg=" + a for a in AB1_PLAN_ARGS)
    return "\n".join([
        "# xmnpu P2-AB1a A-window 4-byte uniform broadcast M=8 K=1 N=512 f32 "
        "(device_verified=false)",
        "# A window 8 rows pre-packed: row0=B[0,:]; row1 first 32B=A[m] "
        "scalars; rows2..7 unused",
        "# A/C boxes 512x8 (stock unary f00=0x1700c / f10=0x100c geometry)",
        "buf a %d zero" % AB1_INPUT_BYTES,
        "buf c %d zero" % AB1_OUTPUT_BYTES,
        "node n0 %s %s %s %s"
        % (elf_name, AB1_KERNEL, args, AB1_LAUNCH),
    ]) + "\n"


def check_ab1a_plan(plan: str, elf_name: str | None = None) -> list[str]:
    issues: list[str] = []
    lines = [l.strip() for l in plan.splitlines()
             if l.strip() and not l.lstrip().startswith("#")]
    if len(lines) != 3:
        issues.append("plan must have 3 non-comment lines (2 buf + 1 node), "
                      "got %d" % len(lines))
        return issues
    if "buf a %d zero" % AB1_INPUT_BYTES not in lines:
        issues.append("plan input buffer is not a %d zero" % AB1_INPUT_BYTES)
    if "buf c %d zero" % AB1_OUTPUT_BYTES not in lines:
        issues.append("plan output buffer is not c %d zero" % AB1_OUTPUT_BYTES)
    nodes = [l for l in lines if l.startswith("node ")]
    if len(nodes) != 1:
        issues.append("plan must have exactly one node, got %d" % len(nodes))
        return issues
    node = nodes[0]
    if elf_name and (" " + elf_name + " ") not in node:
        issues.append("plan node does not reference ELF %s" % elf_name)
    if (" " + AB1_KERNEL + " ") not in node:
        issues.append("plan node does not reference kernel %s" % AB1_KERNEL)
    parts = node.split()
    args = [p[4:] for p in parts if p.startswith("arg=")]
    if args != list(AB1_PLAN_ARGS):
        issues.append("plan args %r != %r" % (args, list(AB1_PLAN_ARGS)))
    tma_args = [a for a in args if a.startswith("tma:")]
    if len(tma_args) != 2:
        issues.append("plan must have 2 TMA args, got %d" % len(tma_args))
    if any(a.startswith("tma:b:") for a in args):
        issues.append("plan must not use a tma:b descriptor")
    if any(a.startswith("u64:") for a in args):
        issues.append("plan must not use a u64 count argument")
    if (" %s " % AB1_LAUNCH) not in (" " + node + " "):
        issues.append("plan launch line is not %s" % AB1_LAUNCH)
    for arg in tma_args:
        seg = arg.split(":")
        if len(seg) != 7:
            issues.append("malformed TMA arg %r" % arg)
            continue
        for geom in seg[4:7]:
            dims = geom.split(",")
            if (len(dims) < 2 or dims[0] != str(AB1_WIDTH)
                    or dims[1] != str(AB1_ROWS)):
                issues.append("TMA %s geometry %r is not %dx%d"
                              % (seg[1], geom, AB1_WIDTH, AB1_ROWS))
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
        "kernel metadata uses vreg11 (AB0/S1i form) vs stock vreg10, with "
        "the same 4-arg/u32 ABI shape",
        "body replaced: stock 67-word 8-row ABS/ADD body (35..101) vs AB1a "
        "S1i/AB0 init 35..44 (word37 v4=0) + eight identical 13-word T=9 "
        "row groups 45..148",
        "data per row: a00 T=4 reg2 (B vector) + a00 T=9 reg3 (A scalar "
        "4-byte uniform offset) + sync4 low=0 + v1=+0.0 + MUL/ADD + a20 "
        "T=8 reg1 + sync4 low=0x7000; 16 a00 / 8 MUL / 8 ADD / 8 low=0 / "
        "8 a20 / 8 store waits total",
        "tail: AB1a inserts sync7/sync3/D4C-06 at 149..151; stock cleanup "
        "102..105 moves to 152..155, stock C_SETUP 106..129 to 156..179, "
        "EXIT 130 to 180; AB1a pads 11 NOPs at 181..191.  Total 192 words "
        "vs stock 144; no count/back-edge",
        "input/expected: stock 8x512 f32 x and y=x+1 (16384B); AB1a "
        "pre-packed rows (row0 B, row1 8 A scalars) and full 8x512 outer "
        "product 16384B; A/C box geometry unchanged (512x8)",
    ]


def _diff_vs_s1d() -> list[str]:
    return [
        "S1d is 144 words: prefix 0..34 and init 35..44 identical except "
        "word37 v4=0x800 (A row1); AB1a v4=0 (S1i/AB0 form) and each T=9 "
        "row group sets v4/v9/v8 explicitly",
        "body: S1d 45..54 is one T=4/T=5 product (a00 pair + sync low=0 + "
        "MUL/ADD + a20 + store wait) followed by sync7/sync3/D4C-06 at "
        "52..54; AB1a 45..148 is eight 13-word T=9 groups, each one "
        "2xa00/T=4+T=9 + sync low=0 + MUL/ADD + a20 + wait",
        "S1d counts 2 a00 / 1 MUL / 1 ADD / 1 low=0 / 1 a20 / 1 wait; AB1a "
        "16 a00 (8 T=4 + 8 T=9) / 8 MUL / 8 ADD / 8 low=0 / 8 a20 / 8 wait",
        "tail: S1d cleanup 55..58, C_SETUP 59..82, EXIT 83, 60 NOPs; AB1a "
        "cleanup 152..155, C_SETUP 156..179, EXIT 180, 11 NOPs.  192 vs "
        "144 words",
        "same 4-arg k_arg 0003020304020502, ABI vreg11/dsmem128, A/C boxes "
        "512x8 and plan a/c 16384; S1d input S1b 8x512 and expected 2048B "
        "(row0 only, rows1..7 undefined); AB1a seed 20261228 expected "
        "16384B (all 8 rows compared)",
    ]


def _diff_vs_s1i() -> list[str]:
    return [
        "words[0:35], init 35..44 (word37 v4=0), word8 d44, marker34, "
        "4-arg k_arg 0003020304020502, ABI vreg11/dsmem128 and A/C 512x8 "
        "boxes are identical to S1i",
        "S1i: 176 words; row0 7-word group 45..51 + seven 13-word groups "
        "52..142 using a00 T=4/T=5 for x[r,i]*x[r,0].  AB1a: 192 words; "
        "eight identical 13-word groups 45..148 using a00 T=4 (B row0) + "
        "a00 T=9 (A scalar row1), no T=5",
        "S1i tail 143..145, cleanup 146..149, C_SETUP 150..173, EXIT 174, "
        "NOP 175; AB1a tail 149..151, cleanup 152..155, C_SETUP 156..179, "
        "EXIT 180, 11 NOPs 181..191 (16 extra words)",
        "counts both 16 a00 / 8 sync low=0 / 8 a20 / 8 store waits; AB1a "
        "replaces 8 T=5 scalar loads by 8 T=9 uniform loads and uses one "
        "uniform row for all eight output rows",
        "semantics: S1i y[r,i]=rn(x[r,i]*x[r,0]) (same-row scalar); AB1a "
        "y[m,i]=rn(+0+rn(A[m]*B[0,i])) with B row0 and eight A scalars; "
        "both compare all 8 rows 16384B; seeds 20261226 vs 20261228; "
        "AB1a expected is independent and not reused",
    ]


def _diff_vs_ab0() -> list[str]:
    return [
        "AB0: 144 words, M=3 K=2 N=512, three 21-word rows; A window row0/1 "
        "= B[k=0/1], rows2..7 = uniform A[m,k] via a00 T=5; 12 a00 (T=4/5), "
        "6 low=0 syncs, 6 MUL, 6 ADD, 3 a20, 3 store waits; only first 3 C "
        "rows defined/compared (6144B)",
        "AB1a: 192 words, M=8 K=1 N=512, eight 13-word rows; A window row0 "
        "= B[0,:], row1 = 8 A scalars at 0x800+4m via a00 T=9; 16 a00 "
        "(8 T=4 + 8 T=9), 8 low=0 syncs, 8 MUL, 8 ADD, 8 a20, 8 store "
        "waits; all 8 C rows defined/compared (16384B)",
        "both share prefix/init/word37 v4=0/tail order/4-arg ABI/A/C 512x8 "
        "boxes; AB0 pads 4 NOPs (140..143) vs AB1a 11 NOPs (181..191); AB0 "
        "seed 20261227 expected 6144B vs AB1a seed 20261228 expected 16384B",
        "AB1a adds no B descriptor, no count, no back-edge; AB1a removes "
        "the T=5 scalar path and the K=2 repeated pair in favor of eight "
        "T=9 groups, so it is not a mutation of AB0 artifacts",
    ]


def _diff_vs_rowparam() -> list[str]:
    return [
        "rowparam kernel is 128 words, 6-arg/3-descriptor (x,p,y), plan has "
        "4 nodes; its T=9 reads a 4-byte scalar from the p TMA window at "
        "shared offset 0x2000 and passed 1024/1024 on device",
        "AB1a is 192 words, 4-arg/2-descriptor (A,C), one node; its "
        "T=9 reads from the A window at 0x800+4m for m=0..7 with the same "
        "low 0x04109000/reg3 word copied from rowparam",
        "S1i supplies the verified T=5 row-aligned broadcast and the "
        "T=4/T=5 MUL/ADD/a20/sync4 structure; AB1a keeps T=4 for the B "
        "vector and T=9 for the A scalar, removing T=5 entirely",
    ]


def ab1a_contract(meta: dict) -> dict:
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
        "0xD44F7F0200000017, A_SETUP 9..33, D4C/06 at 34)",
        "words[35:45] = init (word37 v4=0); words[45:149] = eight 13-word "
        "T=9 groups: a00 T=4 reg2 + a00 T=9 reg3 + sync4 low=0 + v1=+0.0 + "
        "MUL + ADD + a20 T=8 reg1 + sync4 low=0x7000; row m uses v9="
        "0x800+4m and v8=0x10000+0x800m",
        "words[149:152] = sync7 + sync3 + D4C/06; words[152:156] = stock "
        "cleanup; words[156:180] = stock C_SETUP; word180 = stock EXIT; "
        "words[181:192] = NOP",
        "plan: buf a 16384 zero; buf c 16384 zero; one node; args %s; A/C "
        "boxes 512x8; launch %s"
        % (" + ".join(meta["plan"]["args"]), meta["plan"]["launch"]),
        "input: 8x512 f32 pre-packed A window, 16384B; row0 = B[0,:] "
        "(seed 20261228 plus edge lanes); row1 first 8 f32 = A[m] at "
        "0x800+4m; rows2..7 and the rest of row1 zero/unused",
        "expected: independent numpy f32 8x512 = 16384B; "
        "out[m,i]=rn(+0.0f+rn(A[m]*B[0,i])); all 8 rows valid and compared",
        "no count read, no count update, no d4c/02 back-edge; word8 stock "
        "d44 kept; no B descriptor, no AB2",
        "T=9 low 0x04109000 and T=4/T=5-derived words copied from "
        "rowparam/S1i/AB0; no unverified low field invented",
    ]
    forbidden = [
        "d4c/02 back-edge, any loop, or d02/13 count read/update",
        "removing/changing word8 stock d44 or markers 34/151",
        "changing T=9 to T=5, changing reg3, or changing the T=4 B vector "
        "word; any missing row, a00 pair, load wait, a20 or store wait",
        "tma:b descriptor, AB2, u64 count argument, third descriptor, or "
        "changing A/C box geometry, ABI, or launch",
        "leaving any of the eight C rows undefined or comparing fewer than "
        "16384 output bytes",
        "reusing AB0/S1b/S1d/S1h/S1i/rowparam input/expected bytes or "
        "artifacts",
        "registering or running on device before exact guard registration and "
        "a lead-approved single window; no retry after a FAIL",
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
        "differences_vs_stock": meta["differences_vs_stock"],
        "differences_vs_s1d": meta["differences_vs_s1d"],
        "differences_vs_s1i": meta["differences_vs_s1i"],
        "differences_vs_ab0": meta["differences_vs_ab0"],
        "differences_vs_rowparam": meta["differences_vs_rowparam"],
        "risks": meta["risks"],
        "negative_tests": (
            "tools/test_xmnpu_p2_gemm_ab1.py::test_words_and_negatives, "
            "test_plan_and_negatives, test_artifacts_determinism_and_tamper"
        ),
        "artifact_dir": AB1_DIR_DEFAULT,
        "artifacts": [
            meta["elf_name"], meta["plan_name"], meta["input_name"],
            meta["expected_name"], "meta.json", "SHA256SUMS",
        ],
        "valid_output_bytes": AB1_VALID_OUTPUT_BYTES,
        "guard": (
            "offline only; new ELF/plan SHA not registered by this module; "
            "guard registration and a single lead-approved window are "
            "prerequisites"
        ),
    }


def _ab1a_layout() -> dict:
    return {
        "prefix": [0, 34],
        "init": [35, 44],
        "row_groups": [
            {
                "row": r,
                "start": 45 + 13 * r,
                "end": 45 + 13 * r + 12,
                "v4_offset": 0,
                "v9_offset": "0x%X" % (0x800 + 4 * r),
                "v8_offset": "0x%X" % (0x10000 + 0x800 * r),
                "a00_t4": 45 + 13 * r + 5,
                "a00_t9": 45 + 13 * r + 6,
                "load_wait": 45 + 13 * r + 7,
                "a20": 45 + 13 * r + 11,
                "store_wait": 45 + 13 * r + 12,
            }
            for r in range(AB1_M)
        ],
        "a00_positions": list(AB1_A00_POSITIONS),
        "a20_positions": list(AB1_A20_POSITIONS),
        "load_wait_positions": list(AB1_LOAD_WAIT_POSITIONS),
        "store_wait_positions": list(AB1_STORE_WAIT_POSITIONS),
        "tail_syncs_marker": [149, 151],
        "cleanup": [152, 155],
        "c_setup_start": 156,
        "exit": 180,
        "pad_nops": 11,
        "word8": "stock d44 0xD44F7F0200000017",
        "word37_v4": "0x0 (A row0) (S1i/AB0 form)",
        "load_wait_low": "0x0 at 52,65,78,91,104,117,130,143",
        "store_wait_low": "0x7000 at 57,70,83,96,109,122,135,148",
        "t9_word": "0xA000300004109000 (reg3, low 0x04109000)",
        "t4_word": "0xA000200004104000 (reg2, low 0x04104000)",
    }


def build_ab1a_variant() -> tuple[bytes, bytes, bytes, str, dict]:
    elfb, words = build_ab1a_elf()
    sha = hashlib.sha256(elfb).hexdigest()
    x = make_ab1a_input()
    xb = x.astype("<f4").tobytes()
    yb = simulate_ab1a(x).astype("<f4").tobytes()
    if len(yb) != AB1_EXPECTED_BYTES:
        raise GemmAb1aError("expected bytes %d != %d"
                           % (len(yb), AB1_EXPECTED_BYTES))
    arg_raw = list(struct.unpack("<4H", AB1_KERNEL_ARG))
    elf_name = "probe_%s_%s.elf" % (AB1_KERNEL, sha[:10])
    plan = gen_ab1a_plan(elf_name)
    issues = check_ab1a_plan(plan, elf_name)
    if issues:
        raise GemmAb1aError("AB1a plan check failed: " + "; ".join(issues))
    meta = {
        "probe": AB1_PROBE,
        "template": AB1_TEMPLATE,
        "device_verified": False,
        "variant": "ab1a",
        "kernel": AB1_KERNEL,
        "module": AB1_MODULE,
        "words": len(words),
        "text_bytes": len(words) * 8,
        "elf_name": elf_name,
        "sha256": sha,
        "elf_bytes": len(elfb),
        "input_name": AB1_STEM + ".input.bin",
        "input_bytes": len(xb),
        "input_sha256": hashlib.sha256(xb).hexdigest(),
        "expected_name": AB1_STEM + ".expected.bin",
        "expected_bytes": len(yb),
        "expected_sha256": hashlib.sha256(yb).hexdigest(),
        "valid_output_bytes": AB1_VALID_OUTPUT_BYTES,
        "plan_name": AB1_STEM + ".xkg",
        "plan_sha256": hashlib.sha256(plan.encode()).hexdigest(),
        "input_seed": AB1_INPUT_SEED,
        "a_values": list(AB1_A_VALUES),
        "b_edges": [[int(lane), float(value)]
                    for lane, value in AB1_B_EDGES],
        "abi": {
            "sreg": 28,
            "vreg": 11,
            "dsmem_units": AB1_DSMEM_UNITS,
            "bss_bytes": AB1_DSMEM_BYTES,
            "control_raw": 0x2620,
            "mode_raw": 0x18,
            "info_word2": 7,
            "arg_raw": arg_raw,
            "arg_bytes": AB1_KERNEL_ARG.hex(),
            "abi_bytes": AB1_ABI.hex(),
            "info_bytes": AB1_KERNEL_INFO.hex(),
            "dsmem_symbol": "llvm.xmnpu.kernel.%s.dsmem" % AB1_KERNEL,
        },
        "tma": {
            "A": {"slot": 0, "gid": 0, "box": "512x8 f32",
                  "p1": "512,8,1", "p2": "512,8,1,1", "p3": "512,8,1,1",
                  "window": "0x0000"},
            "C": {"slot": 2, "gid": 1, "box": "512x8 f32",
                  "p1": "512,8,1", "p2": "512,8,1,1", "p3": "512,8,1,1",
                  "window": "0x10000"},
            "B": "absent; AB1a uses only the 2-descriptor a/c layout",
        },
        "semantics": (
            "out[m,i]=rn(+0.0f+rn(A[m]*B[0,i])) for m=0..7,i=0..511; "
            "A[m] is at row1 byte offset 0x800+4*m; B is row0; "
            "a00 T=4 reg2 loads the B vector, a00 T=9 reg3 loads the "
            "4-byte uniform A scalar; 602/00 MUL + 602/01 ADD, one f32 "
            "round each, no FMA; all 8 output rows defined/compared"
        ),
        "geometry": {
            "A_box": "512x8 f32",
            "C_box": "512x8 f32",
            "input_rows": AB1_ROWS,
            "output_rows": AB1_ROWS,
            "input_bytes": len(xb),
            "output_bytes": AB1_OUTPUT_BYTES,
            "expected_bytes": len(yb),
            "valid_output_bytes": AB1_VALID_OUTPUT_BYTES,
            "computed_output_rows": list(range(AB1_M)),
            "compared_output_rows": list(range(AB1_M)),
            "undefined_output_rows": [],
            "kernel_a_rows_used": [0, 1],
            "kernel_a_rows_loaded_unused": [2, 3, 4, 5, 6, 7],
            "tma_store_rows": AB1_ROWS,
            "note": ("A window row0=B[0,:], row1 first 8 f32=A[m]; rows "
                     "2..7 are loaded but unused. All eight C rows are "
                     "written by eight a20 T=8 stores and compared; no "
                     "undefined output row remains."),
        },
        "compare": {
            "rows": list(range(AB1_M)),
            "bytes": len(yb),
            "note": ("compare all 8 output rows 16384B with expected; "
                     "valid_output_bytes=16384"),
        },
        "input_row_layout": {
            "row0": "B[0,:] (512 f32), seed 20261228 + edges",
            "row1": ("A scalars A[m] at 0x800+4*m, m=0..7 (8 f32 at byte "
                     "offsets 0x800..0x81c); rest zero"),
            "row2": "unused zero",
            "row3": "unused zero",
            "row4": "unused zero",
            "row5": "unused zero",
            "row6": "unused zero",
            "row7": "unused zero",
            "seed": AB1_INPUT_SEED,
            "note": ("row0 is the only B row; row1 holds eight f32 A "
                     "scalars at offsets 0x800+4*m. Edge lanes: B[0,0]="
                     "-0.0, B[0,1]=2.0, B[0,2]=1e-10, B[0,3]=-1e-10, "
                     "B[0,511]=1e20; A values include 0.0, -0.0, 1e-20 "
                     "and 3.25. No non-finite inputs."),
        },
        "layout": _ab1a_layout(),
        "differences_vs_stock": _diff_vs_stock(),
        "differences_vs_s1d": _diff_vs_s1d(),
        "differences_vs_s1i": _diff_vs_s1i(),
        "differences_vs_ab0": _diff_vs_ab0(),
        "differences_vs_rowparam": _diff_vs_rowparam(),
        "risks": [
            "first new risk: rowparam-verified a00 T=9 4-byte uniform offset "
            "is applied inside the A window (base 0x800+4m) rather than the "
            "3-descriptor p window at 0x2000; this exact 2-descriptor/4-arg "
            "A-window combination has no device precedent",
            "eight repeated 2xa00 + sync4 low=0 waits: each row repeats "
            "S1i/AB0's T=4/T=5 pair structure with T=9; if rows are all 1.0 "
            "or zeroes, suspect word8 d44/load-wait ordering before T=9",
            "T=9 reads only 4 bytes; row1's first eight f32 must be at "
            "0x800..0x81c and all remainders zero. A wrong v9 offset or "
            "row1 packing would show as per-row scale/zero errors",
            "A_SETUP loads eight A rows (16 KiB) although rows2..7 are "
            "unused; C_SETUP stores eight computed C rows (16384B). "
            "No output row may be left undefined",
            "all T=4/T=9/MUL/ADD/a20/sync words are copied from verified "
            "S1i/AB0/rowparam forms; no new low field is guessed. Guard "
            "strict is expected to reject the unregistered new SHA and "
            "possibly flag the repeated sync/control markers",
            "failure triage: (1) all 1.0/wrong even row0 -> d44/load-wait "
            "or TMA setup; (2) row-dependent zero/scale -> T=9 offset or "
            "row1 layout; (3) lane errors -> B T=4 vector/MUL; (4) finite "
            "low-bit differences -> expected f32 order/no-FMA, not a retry",
        ],
    }
    meta["plan"] = {
        "buffers": ["a %d zero" % AB1_INPUT_BYTES,
                    "c %d zero" % AB1_OUTPUT_BYTES],
        "nodes": 1,
        "args": list(AB1_PLAN_ARGS),
        "launch": AB1_LAUNCH,
    }
    meta["contract"] = ab1a_contract(meta)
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


def _write_ab1a_files(out_dir: str, meta: dict, elfb: bytes, xb: bytes,
                      yb: bytes, plan: str) -> None:
    payloads = _artifact_payloads(meta, elfb, xb, yb, plan)
    for name, data in payloads.items():
        with open(os.path.join(out_dir, name), "wb") as fh:
            fh.write(data)


def check_ab1a_artifacts(out_dir: str | None = None) -> list[str]:
    """Verify an existing AB1a directory against a fresh in-memory build.

    Returns a list of issues (empty means clean).  Used by ``--check`` and by
    tests to fail closed on a wrong file set, wrong SHA-256 sum, or changed
    artifact bytes.
    """
    out_dir = out_dir or AB1_DIR_DEFAULT
    issues: list[str] = []
    if not os.path.isdir(out_dir):
        return ["artifact directory missing: %s" % out_dir]
    try:
        elfb, xb, yb, plan, meta = build_ab1a_variant()
    except GemmAb1aError as e:
        return ["AB1a build failed: %s" % e]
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


def emit_ab1a(out_dir: str | None = None) -> dict:
    """Build and write ab1a artifacts plus meta.json and SHA256SUMS."""
    out_dir = out_dir or AB1_DIR_DEFAULT
    os.makedirs(out_dir, exist_ok=True)
    elfb, xb, yb, plan, meta = build_ab1a_variant()
    _write_ab1a_files(out_dir, meta, elfb, xb, yb, plan)
    payloads = _artifact_payloads(meta, elfb, xb, yb, plan)
    names = sorted(payloads)
    lines = ["%s  %s" % (hashlib.sha256(payloads[n]).hexdigest(), n)
             for n in names]
    with open(os.path.join(out_dir, "SHA256SUMS"), "w") as fh:
        fh.write("\n".join(lines) + "\n")
    return meta


def load_ab1a_meta(out_dir: str | None = None) -> dict:
    path = os.path.join(out_dir or AB1_DIR_DEFAULT, "meta.json")
    with open(path) as fh:
        return json.load(fh)


def _summary(meta: dict) -> str:
    return (
        "AB1a words=%d elf=%s sha256=%s plan=%s plan_sha256=%s "
        "input_sha256=%s expected_sha256=%s input_bytes=%d "
        "expected_bytes=%d valid_output_bytes=%d"
        % (meta["words"], meta["elf_name"], meta["sha256"],
           meta["plan_name"], meta["plan_sha256"], meta["input_sha256"],
           meta["expected_sha256"], meta["input_bytes"],
           meta["expected_bytes"], meta["valid_output_bytes"])
    )


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description="P2-AB1a A-window 4-byte uniform broadcast probe "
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
                    help="output directory (default: %s)" % AB1_DIR_DEFAULT)
    ap.add_argument("--list", action="store_true",
                    help="print metadata/sha of the current output directory")
    args = ap.parse_args(argv)
    try:
        if args.build or args.emit:
            meta = emit_ab1a(args.out_dir)
        elif args.check:
            issues = check_ab1a_artifacts(args.out_dir)
            if issues:
                print("AB1a CHECK: FAIL (%d issues)" % len(issues))
                for issue in issues:
                    print("  - " + issue)
                return 1
            meta = load_ab1a_meta(args.out_dir)
            print("AB1a CHECK: OK")
        elif args.list:
            meta = load_ab1a_meta(args.out_dir)
        else:
            _, _, _, _, meta = build_ab1a_variant()
    except (GemmAb1aError, OSError) as e:
        print("AB1a ERROR: %s" % e, file=sys.stderr)
        return 1
    print(_summary(meta))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
