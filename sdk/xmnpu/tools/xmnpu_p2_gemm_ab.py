#!/usr/bin/env python3
"""P2-AB0: first static A*B (true matmul) probe, M=3 K=2 N=512 f32 (offline).

This is the minimal true A*B probe approved after the design report
(notes/xmnpu-p2-gemm-next.md, lead m03998/m04219).  It is intentionally a
NEW, isolated file: it does not import or edit the S1 family generator
(xmnpu_p2_gemm_static.py) and does not reuse any S1x input/expected bytes.

Kernel contract
---------------
* One kernel, 144 words, stock 4-argument ABI (sreg28/vreg11/dsmem128), same
  stock unaryABSFloat A/C 512x8 TMA setup (A f00=0x1700c, C f10=0x100c),
  word8 stock d44, no count read, no count update, no d4c/02 back-edge.
* The A TMA window is pre-packed by the host into its 8 rows:
      row 0 = B[k=0, :]          (vector read by a00 T=4, offset v4=0)
      row 1 = B[k=1, :]          (vector read by a00 T=4, offset v4=0x800)
      row 2 = A[m=0,k=0] x 512   (scalar read by a00 T=5, offset 0x1000)
      row 3 = A[m=0,k=1] x 512   (scalar read by a00 T=5, offset 0x1800)
      row 4 = A[m=1,k=0] x 512   (scalar read by a00 T=5, offset 0x2000)
      row 5 = A[m=1,k=1] x 512   (scalar read by a00 T=5, offset 0x2800)
      row 6 = A[m=2,k=0] x 512   (scalar read by a00 T=5, offset 0x3000)
      row 7 = A[m=2,k=1] x 512   (scalar read by a00 T=5, offset 0x3800)
  The A window rows 2..7 are filled uniformly; a00 T=5 consumes only the
  scalar at the row start (v5 offset register holds a uniform value).
* Data path per row m=0..2 (21 words):
      movi_v v4=0; BASE_B; movi_v v5=0x800*(2+2m); movi_v v8=0x10000+0x800*m;
      BASE_C; a00 T=4 reg2; a00 T=5 reg3; sync4 low=0; movi_v v1=0;
      MUL reg2; ADD reg1; movi_v v4=0x800; BASE_B;
      movi_v v5=0x800*(3+2m); a00 T=4; a00 T=5; sync4 low=0;
      MUL; ADD; a20 T=8 reg1; sync4 low=0x7000.
  In short: each output row accumulates k=0 then k=1 as
      acc = +0.0f
      acc = rn(acc + rn(A[m,k] * B[k,i]))
  with NO FMA.  The encodings of a00 T=4/T=5, MUL 602/00, ADD 602/01,
  a20 T=8 and the sync4 low=0 / low=0x7000 waits are taken word-for-word
  from the device-verified S1d/S1h/S1i path.
* C TMA box is 512x8, so the plan's C store writes all 8 SMEM rows.  Only
  SMEM rows 0..2 were computed; output rows 3..7 are undefined and are
  never compared.  expected is therefore exactly 3x512 f32 = 6144 bytes.
* The steady-state skeleton is S1d/S1i's stock 144-word form; the body is
  replaced by three 21-word row groups.  Tail sync7/sync3/marker are moved
  after the rows (as in S1i), stock cleanup/C_SETUP/EXIT are kept, and the
  result is NOP-padded to 144 words.

This module is offline-only.  It never accesses adb/the device and never
modifies the guard.  A new ELF/plan SHA must be exact-registered by the
guard before any lead-approved single device window.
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


class GemmAb0Error(Exception):
    pass


# ---------------------------------------------------------------------------
# Pinned geometry / names / ABI
# ---------------------------------------------------------------------------
AB0_DIR_DEFAULT = os.path.join("artifacts", "xmnpu", "p2gemm_static", "ab0")
AB0_M = 3
AB0_K = 2
AB0_N = 512
AB0_WIDTH = 512
AB0_ROWS = 8
AB0_INPUT_SEED = 20261227
AB0_KERNEL = "ProbeGemmAb0M3K2N512F32"
AB0_MODULE = "probe_p2_gemm_ab0.mida"
AB0_TEMPLATE = "gemm_probe_ab0_f32"
AB0_PROBE = "P2-AB0"
AB0_STEM = "gemm_ab0_m3k2n512"
AB0_INPUT_BYTES = AB0_ROWS * AB0_WIDTH * 4
AB0_OUTPUT_BYTES = AB0_ROWS * AB0_WIDTH * 4
AB0_EXPECTED_BYTES = AB0_M * AB0_N * 4
AB0_GEOMETRY = "512,8,1:512,8,1,1:512,8,1,1"
AB0_DSMEM_UNITS = 128
AB0_DSMEM_BYTES = AB0_DSMEM_UNITS * 1024
AB0_KERNEL_ARG = bytes.fromhex("0003020304020502")
AB0_KERNEL_INFO = bytes.fromhex("000000000000000007000000")
AB0_ABI = bytes.fromhex("1c0b00012026000018000000")
AB0_A_VALUES = (
    (1.0, 2.0),
    (-3.0, 4.5),
    (0.25, -0.5),
)
AB0_PLAN_ARGS = (
    "tma:a:3:0:" + AB0_GEOMETRY,
    "tma:c:3:1:" + AB0_GEOMETRY,
    "u32:0",
    "u32:0",
)
AB0_LAUNCH = "block=512 dispatch=1 traversal=0 shared=0x20000"

# ---------------------------------------------------------------------------
# Exact stock slices and instruction words
# ---------------------------------------------------------------------------
# The stock unaryABSFloat words are the device-PASS source of the S1x
# skeleton.  We copy the local instruction word encodings below (rather than
# importing the S1 generator) so AB0 can be audited in isolation.
AB0_STOCK_WORDS = tuple(V5.STOCK_UNARY_WORDS)
if len(AB0_STOCK_WORDS) != 144:
    raise GemmAb0Error("stock unary words length %d != 144"
                       % len(AB0_STOCK_WORDS))
AB0_PREFIX_WORDS = tuple(AB0_STOCK_WORDS[0:35])
AB0_CLEANUP_WORDS = tuple(AB0_STOCK_WORDS[102:106])
AB0_C_SETUP_WORDS = tuple(AB0_STOCK_WORDS[106:130])
AB0_EXIT_WORD = AB0_STOCK_WORDS[130]

AB0_D4C06_WORD = 0xD4C00F0600000000
AB0_W_NOP = A.nop()
AB0_W_RAMP0 = A.movi_v(1, 2)
AB0_W_RAMP1 = A.op_(0x602, 0x33, 0x1100, reg=0)
AB0_W_INIT_B = A.movi_v(4, 0x800)
AB0_W_BASE_B = A.vec_binary(0x14, reg=4, src_a=0, src_b=4, mode=1)
AB0_W_INIT_A0 = A.movi_v(5, 0)
AB0_W_INIT_C = A.movi_v(8, 0x10000)
AB0_W_BASE_C = A.vec_binary(0x14, reg=8, src_a=0, src_b=8, mode=1)
AB0_W_STEP_B_IMM = A.movi_v(6, 0x800)
AB0_W_STEP_A_IMM = A.movi_v(7, 4)
AB0_W_ACC0 = A.movi_v(1, 0)
AB0_W_A00_B = A.word(0xA00, 0x00, 0x04100000 | (4 << 12), reg=2, b5l=0)
AB0_W_A00_A = A.word(0xA00, 0x00, 0x04100000 | (5 << 12), reg=3, b5l=0)
AB0_W_SYNC_LOW0 = A.sync(0x01, 0, 0, 4)
AB0_W_SYNC_WAIT = A.sync(0x01, 0x7000, 0, 4)
AB0_W_MUL = A.vec_binary(0x00, reg=2, src_a=2, src_b=3, mode=1)
AB0_W_ADD = A.vec_binary(0x01, reg=1, src_a=1, src_b=2, mode=1)
AB0_W_A20_OUT = A.word(0xA20, 0x00, 0x04100000 | (8 << 12), reg=1, b5l=0)
AB0_W_SYNC7 = A.sync(0x01, 0, 0, 7)
AB0_W_SYNC3 = A.sync(0x02, 0, 0, 3)

AB0_INIT_WORDS = (
    AB0_W_RAMP0,
    AB0_W_RAMP1,
    A.movi_v(4, 0),          # word37: row0 starts at A row0 (S1i/S1d offset form)
    AB0_W_BASE_B,
    AB0_W_INIT_A0,
    AB0_W_INIT_C,
    AB0_W_BASE_C,
    AB0_W_STEP_B_IMM,
    AB0_W_STEP_A_IMM,
    AB0_W_ACC0,
)
AB0_ROW_STARTS = (45, 66, 87)
AB0_A00_POSITIONS = (50, 51, 59, 60, 71, 72, 80, 81, 92, 93, 101, 102)
AB0_A20_POSITIONS = (64, 85, 106)
AB0_LOAD_WAIT_POSITIONS = (52, 61, 73, 82, 94, 103)
AB0_STORE_WAIT_POSITIONS = (65, 86, 107)
AB0_MARKER_POSITIONS = (34, 110)
AB0_D44_POSITIONS = (8, 114)
AB0_TAIL_SYNC_POSITIONS = (108, 109)
AB0_CLEANUP_POSITIONS = (111, 112, 113, 114)
AB0_C_SETUP_START = 115
AB0_EXIT_POSITION = 139
AB0_PAD_NOP_POSITIONS = (140, 141, 142, 143)
AB0_COUNT_READ_WORD = 0xD02FAF1300006004
AB0_COUNT_UPDATE_WORD = 0xD02FAF130000C004


def _opcode(w: int) -> int:
    return (w >> 52) & 0xFFF


def _b4(w: int) -> int:
    return (w >> 48) & 0xFF


def _check_recipe() -> None:
    """Fail hard if the stock helper or ABI no longer matches the recipe."""
    if len(AB0_STOCK_WORDS) != 144:
        raise GemmAb0Error("stock words length != 144")
    if A.make_abi(28, 11, AB0_DSMEM_UNITS, control_raw=0x2620,
                  mode_raw=0x18) != AB0_ABI:
        raise GemmAb0Error("AB0_ABI does not encode sreg28/vreg11/dsmem128")
    if len(AB0_KERNEL_ARG) != 8 or len(AB0_KERNEL_INFO) != 12:
        raise GemmAb0Error("AB0 ABI byte lengths unexpected")
    if AB0_STOCK_WORDS[8] != 0xD44F7F0200000017:
        raise GemmAb0Error("stock word8 is not the expected d44")


_check_recipe()


# ---------------------------------------------------------------------------
# Input packing / reference
# ---------------------------------------------------------------------------
def ab0_scalar_row(m: int, k: int) -> int:
    """Input row holding the uniform A[m,k] scalar (2..7)."""
    if m not in range(AB0_M) or k not in range(AB0_K):
        raise GemmAb0Error("A scalar index out of range")
    return 2 + 2 * m + k


def make_ab0_input() -> np.ndarray:
    """Return the canonical 8x512 f32 pre-packed A window.

    Rows 0/1 are B k=0/1 (standard normal seed 20261227 with a few explicit
    edge lanes).  Rows 2..7 are uniform rows for
    A[0,0],A[0,1],A[1,0],A[1,1],A[2,0],A[2,1] in that order.
    The edge lanes exercise signed zero, large/small magnitudes, and lane 511
    (the last vector element), without introducing non-finite values.
    """
    rng = np.random.default_rng(AB0_INPUT_SEED)
    b = rng.standard_normal((AB0_K, AB0_N)).astype(np.float32)
    b[0, 0] = np.float32(-0.0)
    b[1, 0] = np.float32(1.0)
    b[0, 1] = np.float32(2.0)
    b[1, 1] = np.float32(-3.0)
    b[0, 2] = np.float32(1e-20)
    b[1, 2] = np.float32(-1e-20)
    b[0, 511] = np.float32(1e20)
    b[1, 511] = np.float32(-1e20)
    x = np.empty((AB0_ROWS, AB0_N), dtype=np.float32)
    x[0:2, :] = b
    for m in range(AB0_M):
        for k in range(AB0_K):
            x[2 + 2 * m + k, :] = np.full(
                AB0_N, np.float32(AB0_A_VALUES[m][k]), dtype=np.float32)
    return np.ascontiguousarray(x, dtype=np.float32)


def unpack_ab0(x) -> tuple[np.ndarray, np.ndarray]:
    """Unpack a pre-packed 8x512 window into A (3x2) and B (2x512)."""
    arr = np.asarray(x, dtype=np.float32)
    if arr.shape != (AB0_ROWS, AB0_N):
        raise GemmAb0Error("AB0 input shape %r != (%d, %d)"
                           % (arr.shape, AB0_ROWS, AB0_N))
    if not np.all(arr[2:, :] == arr[2:, :1]):
        raise GemmAb0Error("AB0 A scalar rows 2..7 must be uniform")
    a = arr[2:8, 0].reshape(AB0_M, AB0_K).copy()
    b = arr[0:2, :].copy()
    return a, b


def simulate_ab0(x) -> np.ndarray:
    """Independent numpy reference for AB0 (f32, k=0 then k=1, no FMA).

    y[m,i] = rn(+0.0f + rn(a[m,k=0]*b[0,i]) + rn(a[m,k=1]*b[1,i]))
    using two sequential f32 multiply/add rounds.  NumPy's BLAS matmul may
    fuse or reorder the accumulation; it is deliberately NOT used here.
    """
    a, b = unpack_ab0(x)
    out = np.zeros((AB0_M, AB0_N), dtype=np.float32)
    for k in range(AB0_K):
        prod = np.multiply(a[:, k:k + 1], b[k:k + 1, :], dtype=np.float32)
        out = np.add(out, prod, dtype=np.float32)
    return out.astype(np.float32)


# ---------------------------------------------------------------------------
# Words / checks
# ---------------------------------------------------------------------------
def ab0_row_group(row: int) -> list[int]:
    """Return one 21-word true A*B row group for output row 0..2."""
    if row not in range(AB0_M):
        raise GemmAb0Error("AB0 row %r out of range 0..%d"
                           % (row, AB0_M - 1))
    base_b0 = 0x800 * (2 + 2 * row)
    base_b1 = 0x800 * (3 + 2 * row)
    base_out = 0x10000 + 0x800 * row
    return [
        A.movi_v(4, 0),
        AB0_W_BASE_B,
        A.movi_v(5, base_b0),
        A.movi_v(8, base_out),
        AB0_W_BASE_C,
        AB0_W_A00_B,
        AB0_W_A00_A,
        AB0_W_SYNC_LOW0,
        AB0_W_ACC0,
        AB0_W_MUL,
        AB0_W_ADD,
        A.movi_v(4, 0x800),
        AB0_W_BASE_B,
        A.movi_v(5, base_b1),
        AB0_W_A00_B,
        AB0_W_A00_A,
        AB0_W_SYNC_LOW0,
        AB0_W_MUL,
        AB0_W_ADD,
        AB0_W_A20_OUT,
        AB0_W_SYNC_WAIT,
    ]


def ab0_row_groups() -> list[int]:
    out: list[int] = []
    for row in range(AB0_M):
        out += ab0_row_group(row)
    if len(out) != 21 * AB0_M:
        raise GemmAb0Error("AB0 row groups length %d != %d"
                           % (len(out), 21 * AB0_M))
    return out


def build_ab0_words() -> list[int]:
    """Return the exact 144-word AB0 text."""
    tail = (
        [AB0_W_SYNC7, AB0_W_SYNC3, AB0_D4C06_WORD]
        + list(AB0_CLEANUP_WORDS) + list(AB0_C_SETUP_WORDS)
        + [AB0_EXIT_WORD]
    )
    words = (
        list(AB0_PREFIX_WORDS) + list(AB0_INIT_WORDS) + ab0_row_groups()
        + tail
    )
    if len(words) > 144:
        raise GemmAb0Error("AB0 raw words %d > 144" % len(words))
    while len(words) < 144:
        words.append(AB0_W_NOP)
    return words


def check_ab0_words(words) -> list[str]:
    issues: list[str] = []
    words = list(words)

    def chk(cond: bool, msg: str) -> None:
        if not cond:
            issues.append(msg)

    if len(words) != 144:
        return ["text words %d != 144" % len(words)]
    n = len(words)
    expected = build_ab0_words()
    chk(words == expected,
        "AB0 words must equal the fixed 144-word A*B construction")
    chk(n == 144, "words length != 144")
    chk(words[0:35] == list(AB0_PREFIX_WORDS),
        "words[0:35] must equal stock unary (word8 d44, A_SETUP, marker34)")
    chk(words[34] == AB0_D4C06_WORD, "word34 must be d4c/06 marker")
    chk(words[8] == AB0_STOCK_WORDS[8]
        and _opcode(words[8]) == 0xD44,
        "word8 must be the stock d44")
    chk(words[35:45] == list(AB0_INIT_WORDS),
        "init 35..44 mismatch")
    chk(words[45:66] == ab0_row_group(0),
        "row0 group 45..65 mismatch")
    chk(words[66:87] == ab0_row_group(1),
        "row1 group 66..86 mismatch")
    chk(words[87:108] == ab0_row_group(2),
        "row2 group 87..107 mismatch")
    chk(words[108:111] == [AB0_W_SYNC7, AB0_W_SYNC3, AB0_D4C06_WORD],
        "tail sync7/sync3/marker 108..110 mismatch")
    chk(words[111:115] == list(AB0_CLEANUP_WORDS),
        "cleanup 111..114 must equal stock cleanup")
    chk(words[115:139] == list(AB0_C_SETUP_WORDS),
        "C_SETUP 115..138 must equal stock C_SETUP")
    chk(words[139] == AB0_EXIT_WORD, "EXIT must be at word139")
    chk(all(w == AB0_W_NOP for w in words[140:]),
        "words 140..143 must be NOP padding")
    a00s = [i for i, w in enumerate(words) if _opcode(w) == 0xA00]
    a20s = [i for i, w in enumerate(words) if _opcode(w) == 0xA20]
    chk(a00s == list(AB0_A00_POSITIONS),
        "a00 positions %r != %r" % (a00s, list(AB0_A00_POSITIONS)))
    chk(a20s == list(AB0_A20_POSITIONS),
        "a20 positions %r != %r" % (a20s, list(AB0_A20_POSITIONS)))
    markers = [i for i, w in enumerate(words) if w == AB0_D4C06_WORD]
    chk(markers == list(AB0_MARKER_POSITIONS),
        "marker positions %r != %r" % (markers, list(AB0_MARKER_POSITIONS)))
    d44s = [i for i, w in enumerate(words) if _opcode(w) == 0xD44]
    chk(d44s == list(AB0_D44_POSITIONS),
        "d44 positions %r != %r" % (d44s, list(AB0_D44_POSITIONS)))
    low0s = [i for i, w in enumerate(words) if w == AB0_W_SYNC_LOW0]
    chk(low0s == list(AB0_LOAD_WAIT_POSITIONS),
        "sync4 low=0 positions %r != %r"
        % (low0s, list(AB0_LOAD_WAIT_POSITIONS)))
    waits = [i for i, w in enumerate(words) if w == AB0_W_SYNC_WAIT]
    chk(waits == list(AB0_STORE_WAIT_POSITIONS),
        "sync4 low=0x7000 positions %r != %r"
        % (waits, list(AB0_STORE_WAIT_POSITIONS)))
    chk(words[108] == AB0_W_SYNC7 and words[109] == AB0_W_SYNC3,
        "tail 108/109 must be sync7/sync3")
    chk(all(w != AB0_COUNT_READ_WORD for w in words),
        "AB0 must not contain the count read")
    chk(all(w != AB0_COUNT_UPDATE_WORD for w in words),
        "AB0 must not contain the count update")
    chk(not any(_opcode(w) == 0xD4C and _b4(w) == 0x02 for w in words),
        "AB0 must not contain any d4c/02 back-edge")
    chk(not any(_opcode(w) == 0xD02 and _b4(w) == 0x13 for w in words),
        "AB0 must not contain any d02/13 count instruction")
    # Registers and T fields used by the data path.
    for pos, tval, reg in (
            (50, 4, 2), (51, 5, 3), (59, 4, 2), (60, 5, 3),
            (71, 4, 2), (72, 5, 3), (80, 4, 2), (81, 5, 3),
            (92, 4, 2), (93, 5, 3), (101, 4, 2), (102, 5, 3)):
        w = words[pos]
        chk(((w >> 12) & 0xF) == tval,
            "a00 word%d T=%d != %d" % (pos, (w >> 12) & 0xF, tval))
        chk(A.reg_of(w) == reg,
            "a00 word%d reg=%d != %d" % (pos, A.reg_of(w), reg))
    for pos in AB0_A20_POSITIONS:
        w = words[pos]
        chk(((w >> 12) & 0xF) == 8 and A.reg_of(w) == 1,
            "a20 word%d must be T=8 reg=1" % pos)
    return issues


# ---------------------------------------------------------------------------
# ELF
# ---------------------------------------------------------------------------
def build_ab0_elf() -> tuple[bytes, list[int]]:
    words = build_ab0_words()
    issues = check_ab0_words(words)
    if issues:
        raise GemmAb0Error("AB0 words check failed: " + "; ".join(issues))
    _check_recipe()
    asm = A.Asm()
    asm.words_raw(words)
    kd = A.kernel_def(AB0_KERNEL, asm, sreg=28, vreg=11,
                      arg=AB0_KERNEL_ARG, dsmem=AB0_DSMEM_BYTES,
                      abi=AB0_ABI, info=AB0_KERNEL_INFO,
                      control_raw=0x2620, mode_raw=0x18, align=128)
    if len(kd.text) != len(words) * 8:
        raise GemmAb0Error("kernel text length %d != %d"
                           % (len(kd.text), len(words) * 8))
    if kd.text != b"".join(struct.pack("<Q", w) for w in words):
        raise GemmAb0Error("kernel text bytes differ from AB0 words")
    mbuild = E.MidaElf(module_name=AB0_MODULE)
    mbuild.syms = [
        E.Sym("", 0, 0, "undef", 0, 0),
        E.Sym(AB0_MODULE, 4, 0, "abs", 0, 0),
        E.Sym(AB0_KERNEL, 0x12, 0, "ktext:" + AB0_KERNEL, 0,
              len(kd.text)),
        E.Sym("llvm.xmnpu.kernel.%s.dsmem" % AB0_KERNEL, 0x01, 0,
              "bss", 0, AB0_DSMEM_BYTES),
    ]
    mbuild.kernels = [
        E.Kernel(name=kd.name, text=kd.text, abi=kd.abi, info=kd.info,
                 arg=kd.arg, dsmem=kd.dsmem)
    ]
    elfb = mbuild.build()
    m = E.MidaElf.parse(elfb)
    if len(m.kernels) != 1 or m.kernels[0].name != AB0_KERNEL:
        raise GemmAb0Error("AB0 ELF kernel name mismatch")
    pk = m.kernels[0]
    if (pk.arg != AB0_KERNEL_ARG or pk.abi != AB0_ABI
            or pk.info != AB0_KERNEL_INFO or pk.dsmem != AB0_DSMEM_BYTES):
        raise GemmAb0Error("AB0 ELF metadata mismatch")
    return elfb, words


# ---------------------------------------------------------------------------
# Plan (a/c two-descriptor, 4-arg u32) and metadata
# ---------------------------------------------------------------------------
def gen_ab0_plan(elf_name: str) -> str:
    args = " ".join("arg=" + a for a in AB0_PLAN_ARGS)
    return "\n".join([
        "# xmnpu P2-AB0 static A*B M=3 K=2 N=512 f32 (device_verified=false)",
        "# A window 8 rows pre-packed: rows 0/1 = B k=0/1; rows 2..7 = A[m,k]",
        "# A/C boxes 512x8 (stock unary f00=0x1700c / f10=0x100c geometry)",
        "buf a %d zero" % AB0_INPUT_BYTES,
        "buf c %d zero" % AB0_OUTPUT_BYTES,
        "node n0 %s %s %s %s"
        % (elf_name, AB0_KERNEL, args, AB0_LAUNCH),
    ]) + "\n"


def check_ab0_plan(plan: str, elf_name: str | None = None) -> list[str]:
    issues: list[str] = []
    lines = [l.strip() for l in plan.splitlines()
             if l.strip() and not l.lstrip().startswith("#")]
    if len(lines) != 3:
        issues.append("plan must have 3 non-comment lines (2 buf + 1 node), "
                      "got %d" % len(lines))
        return issues
    if "buf a %d zero" % AB0_INPUT_BYTES not in lines:
        issues.append("plan input buffer is not a %d zero" % AB0_INPUT_BYTES)
    if "buf c %d zero" % AB0_OUTPUT_BYTES not in lines:
        issues.append("plan output buffer is not c %d zero" % AB0_OUTPUT_BYTES)
    nodes = [l for l in lines if l.startswith("node ")]
    if len(nodes) != 1:
        issues.append("plan must have exactly one node, got %d" % len(nodes))
        return issues
    node = nodes[0]
    if elf_name and (" " + elf_name + " ") not in node:
        issues.append("plan node does not reference ELF %s" % elf_name)
    if (" " + AB0_KERNEL + " ") not in node:
        issues.append("plan node does not reference kernel %s" % AB0_KERNEL)
    parts = node.split()
    args = [p[4:] for p in parts if p.startswith("arg=")]
    if args != list(AB0_PLAN_ARGS):
        issues.append("plan args %r != %r" % (args, list(AB0_PLAN_ARGS)))
    tma_args = [a for a in args if a.startswith("tma:")]
    if len(tma_args) != 2:
        issues.append("plan must have 2 TMA args, got %d" % len(tma_args))
    if any(a.startswith("tma:b:") for a in args):
        issues.append("plan must not use a tma:b descriptor")
    if any(a.startswith("u64:") for a in args):
        issues.append("plan must not use a u64 count argument")
    if (" %s " % AB0_LAUNCH) not in (" " + node + " "):
        issues.append("plan launch line is not %s" % AB0_LAUNCH)
    for arg in tma_args:
        seg = arg.split(":")
        if len(seg) != 7:
            issues.append("malformed TMA arg %r" % arg)
            continue
        for geom in seg[4:7]:
            dims = geom.split(",")
            if len(dims) < 2 or dims[0] != str(AB0_WIDTH) or dims[1] != str(AB0_ROWS):
                issues.append("TMA %s geometry %r is not %dx%d"
                              % (seg[1], geom, AB0_WIDTH, AB0_ROWS))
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
        "words[0:35] identical to stock unaryABSFloat: prologue 0..7, word8 d44, "
        "A_SETUP 9..33, D4C/06 marker 34",
        "body replaced: stock 67-word 8-row ABS/ADD body (35..101) vs AB0 "
        "S1d-style init 35..44 (word37 v4=0) + three 21-word true A*B row "
        "groups 45..65, 66..86, 87..107",
        "AB0 data per row: two 2xa00 T=4/T=5 + sync4 low=0 + MUL/ADD pairs "
        "(k=0, k=1) and one a20 T=8 + sync4 low=0x7000 store; 12 a00, 6 load "
        "syncs, 3 a20, 3 store waits total",
        "tail: AB0 inserts sync7/sync3/D4C/06 at 108..110; stock cleanup "
        "102..105 moves to 111..114, stock C_SETUP 106..129 to 115..138, "
        "EXIT 130 to 139; 4 NOPs at 140..143 vs stock NOPs 131..143",
        "same 4-arg ABI (k_arg 0003020304020502, sreg28/vreg11/dsmem128, "
        ".bss 0x20000) and same A/C 512x8 setup; stock unaryABSFloat used "
        "vreg10; new kernel/module names and new ELF SHA",
        "input/expected: stock 8x512 f32 and y=x+1 (16384B), AB0 pre-packed "
        "8x512 and 3x512 A*B so only first 6144B compared; output rows 3..7 "
        "are TMA-copied from uncomputed SMEM",
    ]


def _diff_vs_s1d() -> list[str]:
    return [
        "words[0:35] identical to S1d; init 35..44 identical except word37: "
        "S1d movi_v v4=0x800 (A row1), AB0 movi_v v4=0; AB0 row groups set "
        "v4/v5/v8 explicitly before each pair",
        "body: S1d 45..54 is one 2xa00 T=4/T=5 + sync low=0 + MUL/ADD + a20 + "
        "sync low=0x7000 product followed by sync7/sync3/marker 52..54; AB0 "
        "45..107 is three 21-word true A*B rows, each with TWO product pairs "
        "(k=0 and k=1) accumulating into v1, one a20 and one store wait",
        "AB0 has 12 a00 / 6 MUL / 6 ADD / 6 sync4 low=0 / 3 a20 / 3 sync4 "
        "low=0x7000; S1d has 2 a00 / 1 MUL / 1 ADD / 1 low=0 / 1 a20 / 1 wait",
        "tail: AB0 has sync7/sync3/D4C/06 at 108..110 (S1d 52..54), stock "
        "cleanup 111..114 (S1d 55..58), C_SETUP 115..138 (S1d 59..82), EXIT "
        "139 (S1d 83); AB0 pads 4 NOPs vs S1d 60",
        "both are 144 words, word8 d44, 4-arg k_arg 0003020304020502, ABI "
        "vreg11/dsmem128, A/C boxes 512x8 and plan a/c 16384; AB0 input is a "
        "new pre-packed 8x512 (seed 20261227), expected 6144B (3 rows), "
        "S1d input S1b 8x512 and expected 2048B (row0 only)",
    ]


def _diff_vs_s1i() -> list[str]:
    return [
        "words[0:35] and init 35..44 identical to S1i (word37 v4=0, word8 "
        "d44, stock A_SETUP, marker34); both use 4-arg k_arg "
        "0003020304020502, ABI vreg11/dsmem128, A/C boxes 512x8",
        "rows: S1i has seven 13-word independent groups after a 7-word row0 "
        "(52..142) for 8 single-product rows; AB0 has three 21-word true A*B "
        "groups 45..107, each combining two 2xa00+sync low=0+MUL/ADD pairs "
        "for k=0/1 in one accumulator v1 and one a20 T=8 store",
        "S1i total 176 words: row0 45..51, rows 52..142, tail "
        "143..145, cleanup 146..149, C_SETUP 150..173, EXIT 174, NOP 175; "
        "AB0 total 144 words: rows 45..107, tail 108..110, cleanup 111..114, "
        "C_SETUP 115..138, EXIT 139, NOPs 140..143",
        "counts: AB0 12 a00 / 6 load waits / 3 a20 / 3 store waits; S1i "
        "16 a00 / 8 load waits / 8 a20 / 8 store waits",
        "input/expected: S1i 8 independent standard-normal rows (seed "
        "20261226), y[r,i]=rn(x[r,i]*x[r,0]) full 8 rows (16384B); AB0 "
        "pre-packed A window (seed 20261227) for a true 3x2 by 2x512 A*B, "
        "expected 3 rows (6144B), only rows 0..2 compared",
    ]


def ab0_contract(meta: dict) -> dict:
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
        "words[35:108] = S1d/S1i init (word37 v4=0) + three 21-word true A*B "
        "row groups 45..65, 66..86, 87..107; each pair is a00 T=4/T=5 + "
        "sync4 low=0 + MUL + ADD, followed by a20 T=8 + sync4 low=0x7000; "
        "first pair accumulator starts from +0.0f",
        "words[108:111] = sync7 + sync3 + D4C/06; words[111:115] = stock "
        "cleanup; words[115:139] = stock C_SETUP; word139 = stock EXIT; "
        "words[140:144] = NOP",
        "plan: buf a 16384 zero; buf c 16384 zero; one node; args %s; A/C "
        "boxes 512x8; launch %s"
        % (" + ".join(meta["plan"]["args"]), meta["plan"]["launch"]),
        "input: 8x512 f32 pre-packed A window; rows 0/1 = B[k=0/1]; rows "
        "2..7 = uniform A[m,k] scalars in order "
        "A[0,0],A[0,1],A[1,0],A[1,1],A[2,0],A[2,1]; seed 20261227 plus "
        "explicit edge lanes",
        "expected: independent numpy f32 sequential outer products k=0,k=1; "
        "y[m,i]=rn(rn(+0.0f+rn(A[m,0]*B[0,i]))+rn(A[m,1]*B[1,i])); exactly "
        "3x512 f32 = 6144B; compare output prefix out[0:6144] only",
        "output rows 3..7 are TMA-copied from SMEM rows never computed; they "
        "are undefined and must not be read or compared",
        "no count read, no count update, no d4c/02 back-edge; word8 stock d44 "
        "kept; no B descriptor, no AB2",
    ]
    forbidden = [
        "d4c/02 back-edge, any loop, or d02/13 count read/update",
        "removing/changing word8 stock d44 or marker word34/110",
        "any word difference from the fixed 144-word construction, missing "
        "per-row a00 pair, store, load wait, or store wait",
        "tma:b descriptor, AB2, u64 count argument, or B box rows != 1 "
        "(AB0 has no B descriptor; A/C boxes stay 512x8)",
        "adding a third descriptor or changing buf a/c sizes, ABI, or launch",
        "comparing output rows 3..7 or reading undefined rows",
        "reusing S1b/S1d/S1h/S1i or static8 input/expected bytes",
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
        "risks": meta["risks"],
        "negative_tests": (
            "tools/test_xmnpu_p2_gemm_ab.py::test_ab0_words_negatives and "
            "test_ab0_plan_negatives"
        ),
        "artifact_dir": AB0_DIR_DEFAULT,
        "artifacts": [
            meta["elf_name"], meta["plan_name"], meta["input_name"],
            meta["expected_name"], "meta.json", "SHA256SUMS",
        ],
        "guard": (
            "offline only; new ELF/plan SHA not registered by this module; "
            "kc-guard3 must review/register before a single device window"
        ),
    }


def _ab0_layout() -> dict:
    return {
        "prefix": [0, 34],
        "init": [35, 44],
        "row0": [45, 65],
        "row1": [66, 86],
        "row2": [87, 107],
        "row_groups": [
            {"row": r, "start": 45 + 21 * r,
             "a00": [50 + 21 * r, 51 + 21 * r, 59 + 21 * r, 60 + 21 * r],
             "load_waits": [52 + 21 * r, 61 + 21 * r],
             "a20": 64 + 21 * r,
             "store_wait": 65 + 21 * r}
            for r in range(AB0_M)
        ],
        "a00_positions": list(AB0_A00_POSITIONS),
        "a20_positions": list(AB0_A20_POSITIONS),
        "load_wait_positions": list(AB0_LOAD_WAIT_POSITIONS),
        "store_wait_positions": list(AB0_STORE_WAIT_POSITIONS),
        "tail_syncs_marker": [108, 110],
        "cleanup": [111, 114],
        "c_setup_start": 115,
        "exit": 139,
        "pad_nops": 4,
        "word8": "stock d44 0xD44F7F0200000017",
        "word37_v4": "0x0 (A row0) (S1i form, not S1d 0x800)",
        "load_wait_low": "0x0 at 52/61/73/82/94/103",
        "store_wait_low": "0x7000 at 65/86/107",
    }


def build_ab0_variant() -> tuple[bytes, bytes, bytes, str, dict]:
    elfb, words = build_ab0_elf()
    sha = hashlib.sha256(elfb).hexdigest()
    x = make_ab0_input()
    xb = x.astype("<f4").tobytes()
    yb = simulate_ab0(x).astype("<f4").tobytes()
    if len(yb) != AB0_EXPECTED_BYTES:
        raise GemmAb0Error("expected bytes %d != %d"
                           % (len(yb), AB0_EXPECTED_BYTES))
    arg_raw = list(struct.unpack("<4H", AB0_KERNEL_ARG))
    elf_name = "probe_%s_%s.elf" % (AB0_KERNEL, sha[:10])
    plan = gen_ab0_plan(elf_name)
    issues = check_ab0_plan(plan, elf_name)
    if issues:
        raise GemmAb0Error("AB0 plan check failed: " + "; ".join(issues))
    meta = {
        "probe": AB0_PROBE,
        "template": AB0_TEMPLATE,
        "device_verified": False,
        "variant": "ab0",
        "kernel": AB0_KERNEL,
        "module": AB0_MODULE,
        "words": len(words),
        "text_bytes": len(words) * 8,
        "elf_name": elf_name,
        "sha256": sha,
        "elf_bytes": len(elfb),
        "input_name": AB0_STEM + ".input.bin",
        "input_bytes": len(xb),
        "input_sha256": hashlib.sha256(xb).hexdigest(),
        "expected_name": AB0_STEM + ".expected.bin",
        "expected_bytes": len(yb),
        "expected_sha256": hashlib.sha256(yb).hexdigest(),
        "plan_name": AB0_STEM + ".xkg",
        "plan_sha256": hashlib.sha256(plan.encode()).hexdigest(),
        "input_seed": AB0_INPUT_SEED,
        "a_values": [list(r) for r in AB0_A_VALUES],
        "abi": {
            "sreg": 28,
            "vreg": 11,
            "dsmem_units": AB0_DSMEM_UNITS,
            "bss_bytes": AB0_DSMEM_BYTES,
            "control_raw": 0x2620,
            "mode_raw": 0x18,
            "info_word2": 7,
            "arg_raw": arg_raw,
            "arg_bytes": AB0_KERNEL_ARG.hex(),
            "abi_bytes": AB0_ABI.hex(),
            "info_bytes": AB0_KERNEL_INFO.hex(),
            "dsmem_symbol": "llvm.xmnpu.kernel.%s.dsmem" % AB0_KERNEL,
        },
        "tma": {
            "A": {"slot": 0, "gid": 0, "box": "512x8 f32",
                  "p1": "512,8,1", "p2": "512,8,1,1", "p3": "512,8,1,1",
                  "window": "0x0000"},
            "C": {"slot": 2, "gid": 1, "box": "512x8 f32",
                  "p1": "512,8,1", "p2": "512,8,1,1", "p3": "512,8,1,1",
                  "window": "0x10000"},
            "B": "absent; AB0 uses only the 2-descriptor a/c layout",
        },
        "semantics": (
            "out[m,i]=rn(rn(+0.0f+rn(A[m,0]*B[0,i]))+rn(A[m,1]*B[1,i])) "
            "for m=0..2,i=0..511; A is the 3x2 pre-packed window (rows "
            "2..7), B is rows 0..1; 602/00 MUL + 602/01 ADD, two f32 "
            "rounds, no FMA; only output rows 0..2 are defined/compared; "
            "rows 3..7 undefined"
        ),
        "geometry": {
            "A_box": "512x8 f32",
            "C_box": "512x8 f32",
            "input_rows": AB0_ROWS,
            "output_rows": AB0_ROWS,
            "input_bytes": len(xb),
            "output_bytes": AB0_OUTPUT_BYTES,
            "expected_bytes": len(yb),
            "computed_output_rows": list(range(AB0_M)),
            "compared_output_rows": list(range(AB0_M)),
            "undefined_output_rows": list(range(AB0_M, AB0_ROWS)),
            "kernel_a_rows_used": list(range(AB0_ROWS)),
            "kernel_a_rows_loaded_unused": [],
            "tma_store_rows": AB0_ROWS,
            "note": ("A is pre-packed: rows 0/1 are B k=0/1; rows 2..7 are "
                     "uniform A[m,k] scalar rows. Output rows 0..2 are "
                     "computed; C TMA box 8 also copies uncomputed SMEM rows "
                     "3..7, which are undefined and not compared."),
        },
        "compare": {
            "rows": list(range(AB0_M)),
            "bytes": len(yb),
            "note": ("compare out[0:6144] with expected (3 rows); output "
                     "bytes 6144..16383 (rows 3..7) are undefined and must "
                     "never be compared"),
        },
        "input_row_layout": {
            "row0": "B[k=0,:] (512 f32)",
            "row1": "B[k=1,:] (512 f32)",
            "row2": "A[m=0,k=0] x 512 uniform (T=5 offset 0x1000)",
            "row3": "A[m=0,k=1] x 512 uniform (T=5 offset 0x1800)",
            "row4": "A[m=1,k=0] x 512 uniform (T=5 offset 0x2000)",
            "row5": "A[m=1,k=1] x 512 uniform (T=5 offset 0x2800)",
            "row6": "A[m=2,k=0] x 512 uniform (T=5 offset 0x3000)",
            "row7": "A[m=2,k=1] x 512 uniform (T=5 offset 0x3800)",
            "seed": AB0_INPUT_SEED,
            "note": ("rows 2..7 are filled uniformly; a00 T=5 consumes only "
                     "the scalar at the row start. Edge lanes: B[0,0] = -0.0, "
                     "B[1,0] = 1.0, B[0,1] = 2.0, B[1,1] = -3.0, lanes 2 are "
                     "+/-1e-20, lane 511 are +/-1e20."),
        },
        "layout": _ab0_layout(),
        "differences_vs_stock": _diff_vs_stock(),
        "differences_vs_s1d": _diff_vs_s1d(),
        "differences_vs_s1i": _diff_vs_s1i(),
        "risks": [
            "first new sequence: two a00 T=4/T=5 pairs per output row "
            "accumulate in v1 without an intervening a20; S1d/S1i each "
            "verify a single pair per row (or a fresh v1 reset per row)",
            "three 21-word row groups with per-row a20 T=8 and sync4 "
            "low=0x7000 waits; S1h/S1i verify per-row stores but not this "
            "exact 3-row 144-word layout",
            "new semantics: T=4 B rows 0/1 and T=5 uniform scalar A rows "
            "2..7 are individually verified offsets, but this K=2 true A*B "
            "combination is not device-verified",
            "C TMA box 8 writes uncomputed SMEM rows 3..7; they must not be "
            "read; expected is only 6144B",
            "no count/back-edge/word8 d44 change; d4c/06 markers remain; "
            "guard strict is expected to reject the unregistered new SHA",
            "single-window first failure triage: (1) all output 1.0 or wrong "
            "even row0 -> suspect word8 d44/load-wait ordering; (2) row0 ok "
            "but row1/2 wrong -> suspect per-row a00 offset/acc order; "
            "(3) all values finite but off by low bits -> check f32 order "
            "(no FMA) and expected rounding, not a runtime retry",
        ],
    }
    meta["plan"] = {
        "buffers": ["a %d zero" % AB0_INPUT_BYTES,
                    "c %d zero" % AB0_OUTPUT_BYTES],
        "nodes": 1,
        "args": list(AB0_PLAN_ARGS),
        "launch": AB0_LAUNCH,
    }
    meta["contract"] = ab0_contract(meta)
    return elfb, xb, yb, plan, meta


def _write_ab0_files(out_dir: str, meta: dict, elfb: bytes, xb: bytes,
                     yb: bytes, plan: str) -> None:
    with open(os.path.join(out_dir, meta["elf_name"]), "wb") as fh:
        fh.write(elfb)
    with open(os.path.join(out_dir, meta["input_name"]), "wb") as fh:
        fh.write(xb)
    with open(os.path.join(out_dir, meta["expected_name"]), "wb") as fh:
        fh.write(yb)
    with open(os.path.join(out_dir, meta["plan_name"]), "w") as fh:
        fh.write(plan)


def emit_ab0(out_dir: str | None = None) -> dict:
    """Build and write ab0 artifacts plus meta.json and SHA256SUMS."""
    out_dir = out_dir or AB0_DIR_DEFAULT
    os.makedirs(out_dir, exist_ok=True)
    elfb, xb, yb, plan, meta = build_ab0_variant()
    _write_ab0_files(out_dir, meta, elfb, xb, yb, plan)
    with open(os.path.join(out_dir, "meta.json"), "w") as fh:
        json.dump(meta, fh, indent=2, sort_keys=True)
    names = sorted([meta["elf_name"], meta["plan_name"], meta["input_name"],
                    meta["expected_name"], "meta.json"])
    lines = []
    for name in names:
        with open(os.path.join(out_dir, name), "rb") as fh:
            data = fh.read()
        lines.append("%s  %s" % (hashlib.sha256(data).hexdigest(), name))
    with open(os.path.join(out_dir, "SHA256SUMS"), "w") as fh:
        fh.write("\n".join(lines) + "\n")
    return meta


def load_ab0_meta(out_dir: str | None = None) -> dict:
    path = os.path.join(out_dir or AB0_DIR_DEFAULT, "meta.json")
    with open(path) as fh:
        return json.load(fh)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description="P2-AB0 true static A*B probe generator (offline only)")
    ap.add_argument("--emit", action="store_true",
                    help="emit ELF/plan/input/expected/meta/SHA256SUMS")
    ap.add_argument("--out-dir", default=None,
                    help="output directory (default: %s)" % AB0_DIR_DEFAULT)
    ap.add_argument("--list", action="store_true",
                    help="print metadata/sha of the current output directory")
    args = ap.parse_args(argv)
    try:
        if args.emit:
            meta = emit_ab0(args.out_dir)
        elif args.list:
            meta = load_ab0_meta(args.out_dir)
        else:
            _, _, _, _, meta = build_ab0_variant()
    except GemmAb0Error as e:
        print("AB0 ERROR: %s" % e, file=sys.stderr)
        return 1
    print("AB0 words=%d elf=%s sha256=%s plan=%s plan_sha256=%s "
          "input_sha256=%s expected_sha256=%s input_bytes=%d expected_bytes=%d"
          % (meta["words"], meta["elf_name"], meta["sha256"],
             meta["plan_name"], meta["plan_sha256"], meta["input_sha256"],
             meta["expected_sha256"], meta["input_bytes"],
             meta["expected_bytes"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
