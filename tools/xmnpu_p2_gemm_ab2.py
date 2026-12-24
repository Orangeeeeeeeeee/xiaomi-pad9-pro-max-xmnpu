#!/usr/bin/env python3
"""P2-AB2a: 3-descriptor M=8,K=1,N=512 f32 offline probe.

This is the provable fallback to the full P2-AB2 (M=8,K=8) design.  It reuses
the verified 3-descriptor DemoAdd template (A/B/C descriptors, 6 inline
arguments, 1-row TMA boxes) and the verified TILE_OPS ``box=1, dispatch=R``
plan recipe.  The body is changed from elementwise A+B to
``A[m,0] * B[0,:] + 0`` using the verified T=9 4-byte uniform broadcast;
each of the eight dispatch blocks writes one C row.  All eight C rows are
defined and compared (16384 B).

The full K=8 body, an 8-row B box, and the 3-descriptor 8-row C_SETUP are
*not* claimed here: no device-verified setup for those combinations exists in
the repo.  See notes/xmnpu-p2-gemm-ab2.md.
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
import xmnpu_kernels_dense as KD


class GemmAb2Error(Exception):
    """AB2/AB2a recipe or artifact error."""


AB2_DIR_DEFAULT = os.path.join("artifacts", "xmnpu", "p2gemm_static", "ab2")
AB2_STAGE = "AB2a"
AB2_PROBE = "P2-AB2a"
AB2_TEMPLATE = "gemm_probe_ab2a_3desc_f32"
AB2_KERNEL = "ProbeGemmAb2aM8K1N512F32"
AB2_MODULE = "probe_p2_gemm_ab2a.mida"
AB2_STEM = "gemm_ab2a_m8k1n512"

AB2_M = 8
AB2_K = 1
AB2_N = 512
AB2_WIDTH = 512
AB2_ROWS = 8
AB2_INPUT_SEED = 20261230
AB2_ROW_BYTES = 0x800                    # 512 f32
AB2_A_BYTES = AB2_ROWS * AB2_ROW_BYTES   # 16384
AB2_B_BYTES = AB2_A_BYTES
AB2_C_BYTES = AB2_A_BYTES
AB2_INPUT_BYTES = AB2_A_BYTES + AB2_B_BYTES
AB2_EXPECTED_BYTES = AB2_M * AB2_N * 4
AB2_VALID_OUTPUT_BYTES = AB2_C_BYTES

AB2_A_VALUES = (1.0, -0.5, 0.0, -0.0, 2.0, 1e-20, -1.5, 3.25)
AB2_B_EDGES = (
    (0, -0.0),
    (1, 2.0),
    (2, 1e-10),
    (3, -1e-10),
    (4, 1e-20),
)
AB2_B_LANE511 = 1e20

AB2_DSMEM_UNITS = 128
AB2_DSMEM_BYTES = AB2_DSMEM_UNITS * 1024
AB2_SREG = 32
AB2_VREG = 16
AB2_CONTROL_RAW = 0x2630
AB2_MODE_RAW = 0x18
AB2_KERNEL_ARG = bytes(KD.ARG)
AB2_KERNEL_INFO = bytes(KD.INFO)
AB2_ABI = bytes(KD.ABI)
AB2_ARG_VALUES = list(struct.unpack("<6H", AB2_KERNEL_ARG))
AB2_DESC_SLOTS = (0, 2, 4)
AB2_U32_SLOTS = (6, 7, 8)

AB2_BOX_ROWS = 1
AB2_DISPATCH = 8
AB2_BLOCK = 512
AB2_SHARED = 0x20000
AB2_TMA_GEOMETRY = "512,1,1:512,8,1,1:512,1,1,1"
AB2_LAUNCH = "block=512 dispatch=8 traversal=0 shared=0x20000"
AB2_PLAN_ARGS = (
    "tma:a:3:0:" + AB2_TMA_GEOMETRY,
    "tma:b:3:1:" + AB2_TMA_GEOMETRY,
    "tma:c:3:2:" + AB2_TMA_GEOMETRY,
    "u32:0",
    "u32:0",
    "u32:0",
)

# ---------------------------------------------------------------------------
# Stock 3-descriptor DemoAdd template and our word insertion
# ---------------------------------------------------------------------------

AB2_STOCK_WORDS = tuple(KD.DEMO_ADD_STOCK_WORDS)
AB2_DEMO_ADD_BODY_START = int(KD.BODY_START)
AB2_DEMO_ADD_BODY_END = int(KD.BODY_END)

if len(AB2_STOCK_WORDS) != 112:
    raise GemmAb2Error("DemoAdd stock template length != 112")
if (AB2_DEMO_ADD_BODY_START, AB2_DEMO_ADD_BODY_END) != (55, 68):
    raise GemmAb2Error("DemoAdd stock body range changed")

AB2_PREFIX_WORDS = AB2_STOCK_WORDS[:AB2_DEMO_ADD_BODY_START]
AB2_SUFFIX_WORDS = AB2_STOCK_WORDS[AB2_DEMO_ADD_BODY_END:]
AB2_D4C06_WORD = 0xD4C00F0600000000
AB2_W_NOP = A.nop()
AB2_W_V9_ZERO = A.movi_v(9, 0)
AB2_W_ACC0 = A.movi_v(1, 0)
AB2_W_A00_B = AB2_STOCK_WORDS[60]       # a00 T=2 reg2 (B vector)
AB2_W_A00_A = A.word(0xA00, 0x00, 0x04100000 | (9 << 12), reg=3, b5l=0)
AB2_W_MUL = A.vec_binary(0x00, reg=2, src_a=2, src_b=3, mode=1)
AB2_W_ADD = AB2_STOCK_WORDS[62]         # ADD reg1 = reg1 + reg2
AB2_W_A20 = AB2_STOCK_WORDS[65]         # a20 T=0 reg1
AB2_W_SYNC4_LOW0 = AB2_STOCK_WORDS[61]
AB2_W_SYNC7 = AB2_STOCK_WORDS[66]
AB2_W_SYNC3 = AB2_STOCK_WORDS[67]
AB2_W_BASE_B = AB2_STOCK_WORDS[58]      # movi_v(2, 0x2000)
AB2_W_B_CFG = AB2_STOCK_WORDS[59]       # 602/14 reg2 = r0 + reg2
AB2_W_STORE_BASE = AB2_STOCK_WORDS[63]
AB2_W_STORE_CFG = AB2_STOCK_WORDS[64]

AB2_BODY_WORDS = (
    AB2_STOCK_WORDS[55],  # dtype / load opcode selector (stock word55)
    AB2_STOCK_WORDS[56],  # load-channel ramp/config (stock word56)
    AB2_W_V9_ZERO,        # v9 = 0: 4-byte A scalar at shared offset 0
    AB2_W_A00_A,          # a00 T=9 reg3: uniform 4-byte A[m,0] broadcast
    AB2_W_BASE_B,         # B shared base 0x2000
    AB2_W_B_CFG,          # B offset = v0 + 0x2000
    AB2_W_A00_B,          # a00 T=2 reg2: B vector
    AB2_W_SYNC4_LOW0,     # wait for both loads
    AB2_W_ACC0,           # +0.0f accumulator
    AB2_W_MUL,            # reg2 = reg2 * reg3
    AB2_W_ADD,            # reg1 = reg1 + reg2
    AB2_W_STORE_BASE,     # store base 0x4000
    AB2_W_STORE_CFG,      # stock store setup
    AB2_W_A20,            # a20 T=0 reg1: store C vector
    AB2_W_SYNC7,          # store sync
    AB2_W_SYNC3,
)

AB2_BODY_START = 55
AB2_SUFFIX_START = AB2_BODY_START + len(AB2_BODY_WORDS)   # 71
AB2_TOTAL_WORDS = 128

AB2_BODY_INDEX = {
    "dtype_cfg": 55,
    "ramp_cfg": 56,
    "v9_zero": 57,
    "a00_t9": 58,
    "b_base": 59,
    "b_cfg": 60,
    "a00_t2": 61,
    "load_wait": 62,
    "acc0": 63,
    "mul": 64,
    "add": 65,
    "store_base": 66,
    "store_cfg": 67,
    "a20": 68,
    "sync7": 69,
    "sync3": 70,
}
AB2_MARKER_POSITIONS = (54, 71)
AB2_D44_POSITIONS = (12, 75)
AB2_A00_POSITIONS = (58, 61)
AB2_A20_POSITIONS = (68,)
AB2_C_SETUP_START = 76
AB2_C_SETUP_END = 98
AB2_WORD99_POSITION = 99
AB2_EXIT_POSITION = 100
AB2_NOP_POSITIONS = tuple(range(101, AB2_TOTAL_WORDS))
AB2_RAW_WORDS_LENGTH = (len(AB2_PREFIX_WORDS) + len(AB2_BODY_WORDS)
                        + len(AB2_SUFFIX_WORDS))
AB2_PAD_WORDS = AB2_TOTAL_WORDS - AB2_RAW_WORDS_LENGTH


def _opcode(w: int) -> int:
    return (w >> 52) & 0xFFF


def _b4(w: int) -> int:
    # b4 is bits 39:32.  The AB1b test caught that using bits 55:48 made
    # d4c/02 and d02/13 guards inert.
    return (w >> 32) & 0xFF


def _check_recipe() -> None:
    if len(AB2_STOCK_WORDS) != 112:
        raise GemmAb2Error("DemoAdd stock template length != 112")
    if (AB2_DEMO_ADD_BODY_START, AB2_DEMO_ADD_BODY_END) != (55, 68):
        raise GemmAb2Error("DemoAdd stock body range changed")
    if len(AB2_PREFIX_WORDS) != 55 or len(AB2_SUFFIX_WORDS) != 44:
        raise GemmAb2Error("DemoAdd prefix/suffix lengths changed")
    if AB2_STOCK_WORDS[54] != AB2_D4C06_WORD or AB2_STOCK_WORDS[68] != AB2_D4C06_WORD:
        raise GemmAb2Error("DemoAdd stock markers 54/68 changed")
    if AB2_STOCK_WORDS[12] != 0xD44F7F0200000026 or AB2_STOCK_WORDS[72] != 0xD44F7F0200000018:
        raise GemmAb2Error("DemoAdd stock d44 positions changed")
    if _opcode(AB2_STOCK_WORDS[8]) == 0xD44:
        raise GemmAb2Error("DemoAdd word8 unexpectedly d44")
    if AB2_STOCK_WORDS[55] != 0x70201F0200000002 or AB2_STOCK_WORDS[56] != 0x60200F3300001100:
        raise GemmAb2Error("DemoAdd load ramp words changed")
    if AB2_STOCK_WORDS[57] != 0xA000100004100000:
        raise GemmAb2Error("DemoAdd A vector word changed")
    if AB2_STOCK_WORDS[58] != 0x70202F0200002000 or AB2_STOCK_WORDS[59] != 0x60202F1400002100:
        raise GemmAb2Error("DemoAdd B offset words changed")
    if AB2_STOCK_WORDS[60] != 0xA000200004102000 or AB2_STOCK_WORDS[61] != 0xD600040100000000:
        raise GemmAb2Error("DemoAdd B load/sync words changed")
    if AB2_STOCK_WORDS[62] != 0x60201F0100002101:
        raise GemmAb2Error("DemoAdd ADD word changed")
    if (AB2_STOCK_WORDS[63], AB2_STOCK_WORDS[64]) != (0x70202F0200004000, 0x60200F3100002100):
        raise GemmAb2Error("DemoAdd store setup words changed")
    if (AB2_STOCK_WORDS[65], AB2_STOCK_WORDS[66], AB2_STOCK_WORDS[67]) != (
            0xA200100004100000, 0xD600070100000000, 0xD600030200000000):
        raise GemmAb2Error("DemoAdd store/sync tail words changed")
    if AB2_STOCK_WORDS[96] != 0xD00F7F21000000F7 or AB2_STOCK_WORDS[97] != 0xD400000100000000:
        raise GemmAb2Error("DemoAdd C tail words changed")
    if len(AB2_KERNEL_ARG) != 12 or len(AB2_ABI) != 12 or len(AB2_KERNEL_INFO) != 12:
        raise GemmAb2Error("AB2 ABI/arg/info lengths are not all 12")
    if A.make_abi(AB2_SREG, AB2_VREG, AB2_DSMEM_UNITS,
                  control_raw=AB2_CONTROL_RAW, mode_raw=AB2_MODE_RAW) != AB2_ABI:
        raise GemmAb2Error("AB2_ABI does not encode sreg32/vreg16/dsmem128")
    if A.make_arg_raw(AB2_ARG_VALUES) != AB2_KERNEL_ARG:
        raise GemmAb2Error("AB2 kernel arg bytes do not match 6 halfwords")
    if AB2_KERNEL_INFO[8:12] != struct.pack("<I", 7):
        raise GemmAb2Error("AB2 info word2 is not 7")
    if AB2_W_A00_A != 0xA000300004109000:
        raise GemmAb2Error("AB2 a00 T=9 reg3 word changed")
    if AB2_W_MUL != 0x60202F0000003102:
        raise GemmAb2Error("AB2 MUL word changed")
    if AB2_BODY_INDEX["a00_t9"] != 58 or AB2_BODY_INDEX["a20"] != 68:
        raise GemmAb2Error("AB2 body layout changed")
    if AB2_SUFFIX_START != 71 or AB2_MARKER_POSITIONS != (54, 71):
        raise GemmAb2Error("AB2 suffix/marker layout changed")
    if AB2_C_SETUP_START + 23 != AB2_C_SETUP_END + 1:
        raise GemmAb2Error("AB2 C_SETUP range inconsistent")
    if AB2_EXIT_POSITION != 100 or AB2_NOP_POSITIONS != tuple(range(101, 128)):
        raise GemmAb2Error("AB2 exit/NOP region inconsistent")
    if AB2_TOTAL_WORDS != 128 or AB2_RAW_WORDS_LENGTH != 115 or AB2_PAD_WORDS != 13:
        raise GemmAb2Error("AB2 word count/layout inconsistent")
    if AB2_BODY_INDEX["a20"] != 68 or AB2_BODY_INDEX["sync7"] != 69 or AB2_BODY_INDEX["sync3"] != 70:
        raise GemmAb2Error("AB2 body tail indices inconsistent")


_check_recipe()


# ---------------------------------------------------------------------------
# Input packing and independent-reference-compatible simulator
# ---------------------------------------------------------------------------

def make_ab2_input() -> bytes:
    """Return the 32768-byte input: A_tensor rows (8x512 f32) || B_tensor rows."""
    rng = np.random.default_rng(AB2_INPUT_SEED)
    b = rng.standard_normal(AB2_N).astype(np.float32)
    for lane, value in AB2_B_EDGES:
        b[lane] = np.float32(value)
    b[AB2_N - 1] = np.float32(AB2_B_LANE511)
    a = np.zeros((AB2_ROWS, AB2_WIDTH), dtype=np.float32)
    a[:, 0] = np.array(AB2_A_VALUES, dtype=np.float32)
    b_rows = np.repeat(b[None, :], AB2_ROWS, axis=0).astype(np.float32)
    return (np.ascontiguousarray(a.astype("<f4")).tobytes()
            + np.ascontiguousarray(b_rows.astype("<f4")).tobytes())


def unpack_ab2(x) -> tuple[np.ndarray, np.ndarray]:
    """Unpack the packed A/B container into (8,512) f32 arrays."""
    if isinstance(x, np.ndarray):
        raw = x.tobytes()
    else:
        raw = bytes(x)
    if len(raw) != AB2_INPUT_BYTES:
        raise GemmAb2Error("AB2 input length %d != %d"
                           % (len(raw), AB2_INPUT_BYTES))
    a = np.frombuffer(raw, dtype="<f4", count=AB2_ROWS * AB2_WIDTH,
                      offset=0).reshape(AB2_ROWS, AB2_WIDTH).astype(np.float32, copy=True)
    b = np.frombuffer(raw, dtype="<f4", count=AB2_ROWS * AB2_WIDTH,
                      offset=AB2_A_BYTES).reshape(AB2_ROWS, AB2_WIDTH).astype(np.float32, copy=True)
    return a, b


def simulate_ab2(x) -> np.ndarray:
    """AB2a reference: out[m,i] = rn(+0.0f + rn(A[m,0] * B[m,i])).

    B rows are replicated, so B[m,i] == B[0,i]; indexing the block's own row
    mirrors the dispatch path.  Multiply and add are separate f32 operations
    (no FMA).
    """
    a, b = unpack_ab2(x)
    out = np.empty((AB2_M, AB2_N), dtype=np.float32)
    zero = np.float32(0.0)
    for m in range(AB2_M):
        scalar = np.float32(a[m, 0])
        for i in range(AB2_N):
            prod = np.float32(scalar * np.float32(b[m, i]))
            out[m, i] = np.float32(zero + prod)
    return out


# ---------------------------------------------------------------------------
# Words
# ---------------------------------------------------------------------------

def build_ab2_words() -> list[int]:
    raw = (list(AB2_PREFIX_WORDS) + list(AB2_BODY_WORDS)
           + list(AB2_SUFFIX_WORDS))
    words = raw + [AB2_W_NOP] * (AB2_TOTAL_WORDS - len(raw))
    if len(words) != AB2_TOTAL_WORDS:
        raise GemmAb2Error("AB2 word count %d != %d"
                           % (len(words), AB2_TOTAL_WORDS))
    return words


def check_ab2_words(words) -> list[str]:
    issues: list[str] = []
    words = list(words)

    def chk(cond: bool, msg: str) -> None:
        if not cond:
            issues.append(msg)

    if len(words) != AB2_TOTAL_WORDS:
        return ["text words %d != %d" % (len(words), AB2_TOTAL_WORDS)]
    chk(words == build_ab2_words(),
        "AB2 words must equal the fixed 128-word construction")
    chk(words[:55] == list(AB2_PREFIX_WORDS),
        "words[0:55] must equal the DemoAdd 3-descriptor prefix")
    chk(words[71:115] == list(AB2_SUFFIX_WORDS),
        "words[71:115] must equal the shifted DemoAdd 3-descriptor suffix")
    chk(words[55:71] == list(AB2_BODY_WORDS),
        "words 55..70 must equal the 16-word AB2a body")
    chk(words[54] == AB2_D4C06_WORD, "word54 must be the prefix D4C/06 marker")
    chk(words[71] == AB2_D4C06_WORD, "word71 must be the suffix D4C/06 marker")
    chk(words[8] == AB2_STOCK_WORDS[8],
        "word8 must remain the DemoAdd load-config word (not literal d44)")
    chk(_opcode(words[8]) != 0xD44,
        "word8 must not be a literal d44; the DemoAdd 3-desc template uses "
        "d44 at words 12/75 instead")
    chk(_opcode(words[12]) == 0xD44 and words[12] == AB2_STOCK_WORDS[12],
        "word12 must be the stock d44")
    chk(_opcode(words[75]) == 0xD44 and words[75] == AB2_STOCK_WORDS[72],
        "word75 must be the shifted stock d44")
    chk(AB2_BODY_INDEX["a00_t9"] in AB2_A00_POSITIONS
        and words[AB2_BODY_INDEX["a00_t9"]] == AB2_W_A00_A,
        "word58 must be a00 T=9 reg3 (A scalar broadcast)")
    chk(((words[58] >> 12) & 0xF) == 9 and A.reg_of(words[58]) == 3,
        "word58 must encode T=9 and reg3")
    chk(AB2_BODY_INDEX["a00_t2"] in AB2_A00_POSITIONS
        and words[AB2_BODY_INDEX["a00_t2"]] == AB2_W_A00_B,
        "word61 must be a00 T=2 reg2 (B vector)")
    chk(((words[61] >> 12) & 0xF) == 2 and A.reg_of(words[61]) == 2,
        "word61 must encode T=2 and reg2")
    chk(words[57] == A.movi_v(9, 0),
        "word57 must be movi_v(9,0): A scalar shared offset 0")
    chk(words[62] == AB2_W_SYNC4_LOW0,
        "word62 must be sync4 low=0 after the two a00 loads")
    chk(words[63] == AB2_W_ACC0,
        "word63 must initialize the accumulator to +0.0f")
    chk(words[64] == AB2_W_MUL, "word64 must be MUL v2=v2*v3")
    chk(words[65] == AB2_W_ADD, "word65 must be ADD v1=v1+v2")
    chk(words[68] == AB2_W_A20, "word68 must be a20 T=0 reg1")
    chk(((words[68] >> 12) & 0xF) == 0 and A.reg_of(words[68]) == 1,
        "word68 must encode T=0 and reg1")
    chk(words[69] == AB2_W_SYNC7, "word69 must be sync7")
    chk(words[70] == AB2_W_SYNC3, "word70 must be sync3")
    chk(words[66] == AB2_W_STORE_BASE and words[67] == AB2_W_STORE_CFG,
        "words66/67 must be the stock store setup")
    chk(words[76:99] == list(AB2_STOCK_WORDS[73:96]),
        "words76..98 must be the shifted stock C_SETUP")
    chk(words[99] == AB2_STOCK_WORDS[96] and words[100] == AB2_STOCK_WORDS[97],
        "words99/100 must be the shifted stock C tail/EXIT")
    chk(all(w == AB2_W_NOP for w in words[101:128]),
        "words101..127 must be NOP padding")
    a00s = [i for i, w in enumerate(words) if _opcode(w) == 0xA00]
    a20s = [i for i, w in enumerate(words) if _opcode(w) == 0xA20]
    d44s = [i for i, w in enumerate(words) if _opcode(w) == 0xD44]
    markers = [i for i, w in enumerate(words) if w == AB2_D4C06_WORD]
    chk(a00s == list(AB2_A00_POSITIONS),
        "a00 positions %r != %r" % (a00s, list(AB2_A00_POSITIONS)))
    chk(a20s == list(AB2_A20_POSITIONS),
        "a20 positions %r != %r" % (a20s, list(AB2_A20_POSITIONS)))
    chk(d44s == list(AB2_D44_POSITIONS),
        "d44 positions %r != %r" % (d44s, list(AB2_D44_POSITIONS)))
    chk(markers == list(AB2_MARKER_POSITIONS),
        "marker positions %r != %r" % (markers, list(AB2_MARKER_POSITIONS)))
    chk(not any(_opcode(w) == 0xD4C and _b4(w) == 0x02 for w in words),
        "AB2 must not contain any d4c/02 back-edge")
    chk(not any(_opcode(w) == 0xD02 and _b4(w) == 0x13 for w in words),
        "AB2 must not contain any d02/13 count instruction")
    chk(not any(w == 0xD02FAF1300006004 for w in words),
        "AB2 must not contain the stock count read")
    chk(not any(w == 0xD02FAF130000C004 for w in words),
        "AB2 must not contain the stock count update")
    t4s = [i for i, w in enumerate(words)
           if _opcode(w) == 0xA00 and ((w >> 12) & 0xF) == 4]
    t5s = [i for i, w in enumerate(words)
           if _opcode(w) == 0xA00 and ((w >> 12) & 0xF) == 5]
    t9s = [i for i, w in enumerate(words)
           if _opcode(w) == 0xA00 and ((w >> 12) & 0xF) == 9]
    chk(t4s == [], "AB2a must not contain an a00 T=4 (B is T=2 in DemoAdd)")
    chk(t5s == [], "AB2a must not contain an a00 T=5")
    chk(t9s == [58], "AB2a must contain exactly one a00 T=9 at word58")
    return issues


# ---------------------------------------------------------------------------
# ELF
# ---------------------------------------------------------------------------

def build_ab2_elf() -> tuple[bytes, list[int]]:
    words = build_ab2_words()
    issues = check_ab2_words(words)
    if issues:
        raise GemmAb2Error("AB2 words check failed: " + "; ".join(issues))
    _check_recipe()
    asm = A.Asm()
    asm.words_raw(words)
    kd = A.kernel_def(
        AB2_KERNEL, asm, sreg=AB2_SREG, vreg=AB2_VREG,
        arg=AB2_KERNEL_ARG, dsmem=AB2_DSMEM_BYTES, abi=AB2_ABI,
        info=AB2_KERNEL_INFO, control_raw=AB2_CONTROL_RAW,
        mode_raw=AB2_MODE_RAW, align=128,
    )
    if len(kd.text) != len(words) * 8:
        raise GemmAb2Error("kernel text length %d != %d"
                           % (len(kd.text), len(words) * 8))
    if kd.text != b"".join(struct.pack("<Q", w) for w in words):
        raise GemmAb2Error("kernel text bytes differ from AB2 words")
    mbuild = E.MidaElf(module_name=AB2_MODULE)
    mbuild.syms = [
        E.Sym("", 0, 0, "undef", 0, 0),
        E.Sym(AB2_MODULE, 4, 0, "abs", 0, 0),
        E.Sym(AB2_KERNEL, 0x12, 0, "ktext:" + AB2_KERNEL, 0,
              len(kd.text)),
        E.Sym("llvm.xmnpu.kernel.%s.dsmem" % AB2_KERNEL, 0x01, 0,
              "bss", 0, AB2_DSMEM_BYTES),
    ]
    mbuild.kernels = [
        E.Kernel(name=kd.name, text=kd.text, abi=kd.abi, info=kd.info,
                 arg=kd.arg, dsmem=kd.dsmem)
    ]
    elfb = mbuild.build()
    m = E.MidaElf.parse(elfb)
    if len(m.kernels) != 1 or m.kernels[0].name != AB2_KERNEL:
        raise GemmAb2Error("AB2 ELF kernel name mismatch")
    pk = m.kernels[0]
    if (pk.arg != AB2_KERNEL_ARG or pk.abi != AB2_ABI
            or pk.info != AB2_KERNEL_INFO or pk.dsmem != AB2_DSMEM_BYTES):
        raise GemmAb2Error("AB2 ELF metadata mismatch")
    return elfb, words


# ---------------------------------------------------------------------------
# Plan
# ---------------------------------------------------------------------------

AB2_PLAN_BUFFER_LINES = (
    "buf ab %d zero" % AB2_INPUT_BYTES,
    "subbuf a ab 0 %d" % AB2_A_BYTES,
    "subbuf b ab %d %d" % (AB2_A_BYTES, AB2_B_BYTES),
    "buf c %d zero" % AB2_C_BYTES,
)


def gen_ab2_plan(elf_name: str) -> str:
    args = " ".join("arg=" + a for a in AB2_PLAN_ARGS)
    return "\n".join([
        "# xmnpu P2-AB2a 3-descriptor M=8 K=1 N=512 f32 probe "
        "(device_verified=false)",
        "# DemoAdd 3-desc ABI, 3 TMA + 3 u32: A/B/C boxes 512x1 f32; "
        "tensor shape 512x8; dispatch=8 selects block row m",
        "# A_tensor row m: lane0=A[m,0], rest 0; B_tensor rows are copies of "
        "B[0,:]; C 8 rows all valid (16384B)",
        "# Not full AB2: B box8 and 3-desc C_SETUP box8 are NOT verified; "
        "K reduced from 8 to 1 for this bridge",
        *AB2_PLAN_BUFFER_LINES,
        "node n0 %s %s %s %s" % (elf_name, AB2_KERNEL, args, AB2_LAUNCH),
    ]) + "\n"


def check_ab2_plan(plan: str, elf_name: str | None = None) -> list[str]:
    issues: list[str] = []
    lines = [l.strip() for l in plan.splitlines()
             if l.strip() and not l.lstrip().startswith("#")]
    if len(lines) != 5:
        return ["plan must have 5 non-comment lines (4 buffer + 1 node), "
                "got %d" % len(lines)]
    for want in AB2_PLAN_BUFFER_LINES:
        if want not in lines:
            issues.append("plan missing buffer line %r" % want)
    nodes = [l for l in lines if l.startswith("node ")]
    if len(nodes) != 1:
        issues.append("plan must have exactly one node, got %d" % len(nodes))
        return issues
    node = nodes[0]
    parts = node.split()
    if len(parts) < 4 or parts[0] != "node" or parts[1] != "n0":
        issues.append("plan node must be 'node n0 ELF KERNEL ...'")
        return issues
    if elf_name and parts[2] != elf_name:
        issues.append("plan node references ELF %s, expected %s"
                      % (parts[2], elf_name))
    if parts[3] != AB2_KERNEL:
        issues.append("plan node kernel %s != %s" % (parts[3], AB2_KERNEL))
    args = [p[4:] for p in parts if p.startswith("arg=")]
    if args != list(AB2_PLAN_ARGS):
        issues.append("plan args %r != %r" % (args, list(AB2_PLAN_ARGS)))
    tma = [a for a in args if a.startswith("tma:")]
    if len(tma) != 3:
        issues.append("plan must have 3 TMA args, got %d" % len(tma))
    if any(not t.startswith(("tma:a:", "tma:b:", "tma:c:")) for t in tma):
        issues.append("plan must use tma:a, tma:b, tma:c descriptors")
    if any(a.startswith("u64:") for a in args):
        issues.append("plan must not use a u64 argument")
    if len([a for a in args if a.startswith("u32:")]) != 3:
        issues.append("plan must have exactly 3 u32 args")
    for arg in tma:
        seg = arg.split(":", 4)
        if len(seg) != 5 or seg[4] != AB2_TMA_GEOMETRY:
            issues.append("TMA geometry of %s is not %s"
                          % (arg, AB2_TMA_GEOMETRY))
    if (" " + AB2_LAUNCH) not in (" " + node + " "):
        issues.append("plan launch line is not %s" % AB2_LAUNCH)
    expected_node = ("node n0 %s %s %s %s"
                     % (elf_name or parts[2], AB2_KERNEL,
                        " ".join("arg=" + a for a in AB2_PLAN_ARGS),
                        AB2_LAUNCH))
    if node != expected_node:
        issues.append("plan node line differs from the exact expected form")
    return issues


# ---------------------------------------------------------------------------
# Device-diff / contract helpers
# ---------------------------------------------------------------------------

AB2_WORD_MAP_VS_DEMO_ADD = [
    {"ab2a": 55, "demo_add": 55, "kind": "same"},
    {"ab2a": 56, "demo_add": 56, "kind": "same"},
    {"ab2a": 57, "kind": "insert", "word": "movi_v(9,0)"},
    {"ab2a": 58, "demo_add": 57, "kind": "replace",
     "old": "a00 T=0 reg1 (A vector)", "new": "a00 T=9 reg3 (A scalar)"},
    {"ab2a": 59, "demo_add": 58, "kind": "same"},
    {"ab2a": 60, "demo_add": 59, "kind": "same"},
    {"ab2a": 61, "demo_add": 60, "kind": "same"},
    {"ab2a": 62, "demo_add": 61, "kind": "same"},
    {"ab2a": 63, "kind": "insert", "word": "movi_v(1,0) (+0.0 accumulator)"},
    {"ab2a": 64, "kind": "insert", "word": "MUL v2=v2*v3"},
    {"ab2a": 65, "demo_add": 62, "kind": "same"},
    {"ab2a": 66, "demo_add": 63, "kind": "same"},
    {"ab2a": 67, "demo_add": 64, "kind": "same"},
    {"ab2a": 68, "demo_add": 65, "kind": "same"},
    {"ab2a": 69, "demo_add": 66, "kind": "same"},
    {"ab2a": 70, "demo_add": 67, "kind": "same"},
]


def _diff_vs_demo_add() -> list[str]:
    return [
        "template: DemoAddKernel 3-descriptor stock words 0..111; prefix "
        "0..54 and suffix 68..111 are unchanged in content, shifted by the "
        "16-word body (3 words longer than stock body 55..67)",
        "same prefix: prologue/load config 0..12, A setup 13..34 "
        "(bind 14/15, f00 word34=0x1b010), B setup 35..49 (bind 36/37, f00 "
        "word49=0x10), common sync/marker 50..54",
        "body 55..70 (16 words) vs stock 55..67 (13 words): insert "
        "movi_v(9,0) at 57; replace stock word57 a00 T=0 reg1 with a00 "
        "T=9 reg3 at 58; keep B setup/load at 59..62; insert ACC0 at 63 and "
        "MUL at 64; replace stock ADD semantic with ADD at 65; keep stock "
        "store/sync words at 66..70",
        "suffix moved +3: marker 71 (stock 68); cleanup 72..75 (d44 at 75, "
        "stock 72); C_SETUP 76..98 (stock 73..95); word99/EXIT 100 (stock "
        "96/97); NOP 101..127 (stock 98..111 plus 13 new NOPs)",
        "DemoAdd ABI/info/arg and descriptor setup (A/B/C box 512x1) are "
        "unchanged; ABI 201000013026000018000000, arg "
        "000302030403060207020802",
        "DemoAdd word8 is the load-config word 0x60209f2000002101, not d44; "
        "d44 remains at 12 and 75.  A literal word8=d44 cannot be combined "
        "with the verified DemoAdd 3-descriptor prologue; this candidate "
        "preserves the template and must report that conflict",
        "body semantics: DemoAdd computes A+B; AB2a computes "
        "A[m,0]*B[0,:]+0; one node uses dispatch=8 with 8-row TMA tensor "
        "shape and box=1, whereas DemoAdd is a single elementwise dispatch",
    ]


def _diff_vs_ab1b() -> list[str]:
    return [
        "AB1b: 2 descriptors a/c, 4 args, sreg28/vreg11, 576 words, A/C "
        "box 512x8, dispatch=1, 8 explicit 61-word row groups, K=7, A "
        "scalars at 0x3800+4*(8*k+m), store wait 0x7000",
        "AB2a: 3 descriptors A/B/C, 6 args, sreg32/vreg16, 128 words, "
        "boxes 512x1, tensor 8 rows, dispatch=8, one 16-word body reused "
        "for all 8 blocks, K=1, A scalar at shared offset 0, stock a20 "
        "T=0 + sync7/sync3 store (no 0x7000 store-wait word)",
        "AB1b keeps stock unary prefix (word8 d44); AB2a keeps DemoAdd "
        "3-descriptor prefix (d44 at 12/75)",
    ]


def _diff_vs_ab1a() -> list[str]:
    return [
        "AB1a: 2 descriptors a/c, 4 args, 192 words, A/C box 512x8, "
        "dispatch=1, explicit 8 row groups of 13 words, K=1, A scalar at "
        "0x800+4*m with T=9, store wait 0x7000",
        "AB2a: 3 descriptors, 6 args, 128 words, boxes 512x1, dispatch=8, "
        "one repeated body, K=1, A scalar lane0 of each A tensor row (shared "
        "offset 0), B tensor row per block, stock per-row store sequence",
    ]


def ab2_check_contract_meta(meta: dict) -> list[str]:
    """Structural checks on a meta dict (used by tests/contracts)."""
    issues: list[str] = []
    required = {
        "probe", "stage", "template", "device_verified", "far_ab2_implemented",
        "kernel", "module", "words", "text_bytes", "elf_name", "sha256",
        "elf_bytes", "input_name", "input_bytes", "input_sha256",
        "expected_name", "expected_bytes", "expected_sha256",
        "valid_output_bytes", "plan_name", "plan_sha256", "plan_bytes",
        "input_seed", "a_values", "b_edges", "b_lane511", "abi", "tma",
        "plan", "geometry", "input_row_layout", "a_scalar_layout",
        "compare", "layout", "semantics", "differences_vs_demo_add",
        "differences_vs_ab1b", "differences_vs_ab1a", "full_ab2_limits",
        "ab2_bridge", "risks", "failure_triage", "guard",
    }
    for key in sorted(required):
        if key not in meta:
            issues.append("meta missing key %s" % key)
    if meta.get("far_ab2_implemented") is not False:
        issues.append("meta.far_ab2_implemented must be false")
    if meta.get("stage") != AB2_STAGE:
        issues.append("meta.stage != %s" % AB2_STAGE)
    if meta.get("words") != AB2_TOTAL_WORDS:
        issues.append("meta.words != %d" % AB2_TOTAL_WORDS)
    if meta.get("valid_output_bytes") != AB2_VALID_OUTPUT_BYTES:
        issues.append("meta.valid_output_bytes != %d"
                      % AB2_VALID_OUTPUT_BYTES)
    if meta.get("input_bytes") != AB2_INPUT_BYTES:
        issues.append("meta.input_bytes != %d" % AB2_INPUT_BYTES)
    for key in ("sha256", "plan_sha256", "input_sha256", "expected_sha256"):
        val = meta.get(key)
        if not isinstance(val, str) or not re.fullmatch(r"[0-9a-f]{64}", val):
            issues.append("meta.%s is not a sha256" % key)
    if meta.get("guard", {}).get("status") != "unregistered":
        issues.append("meta.guard.status must be unregistered")
    return issues


def ab2_contract(meta: dict) -> dict:
    required = [
        "single kernel %s, %d words (%dB text); module %s; .bss 0x20000 with "
        "llvm.xmnpu.kernel.%s.dsmem symbol"
        % (meta["kernel"], meta["words"], meta["text_bytes"], meta["module"],
           meta["kernel"]),
        "k_arg = %s; k_abi = %s; info = %s; 6-arg DemoAdd ABI, "
        "sreg32/vreg16/dsmem128, 3 TMA descriptor args + 3 u32"
        % (meta["abi"]["arg_bytes"], meta["abi"]["abi_bytes"],
           meta["abi"]["info_bytes"]),
        "kernel words: 128 total; stock DemoAdd prefix 0..54; 16-word body "
        "55..70 with movi v9=0, a00 T=9 reg3 (A scalar at offset 0), "
        "movi v1=+0.0, MUL reg2=reg2*reg3, ADD reg1=reg1+reg2; stock suffix "
        "shifted +3 to 71..114; NOP 115..127",
        "word8 remains DemoAdd load config (d44 is at 12/75); no literal "
        "word8 d44 possible with the verified 3-descriptor prefix",
        "plan: %s; one node; args %s; A/B/C TMA tensor geometry %s; launch %s"
        % ("; ".join(meta["plan"]["buffers"]),
           " + ".join(meta["plan"]["args"]), meta["plan"]["geometry"],
           meta["plan"]["launch"]),
        "input: ab=A_tensor||B_tensor; A 8x512 f32 (total 16384B; row m "
        "lane0=A[m,0]); B 8x512 f32 (total 16384B; all rows replicated "
        "from B[0,:]); seed %d; edge lanes %s; lane511=%r"
        % (meta["input_seed"], meta["b_edges"], meta["b_lane511"]),
        "expected: 8x512 f32 = 16384B; out[m,i]=rn(+0.0f+rn(A[m,0]*B[m,i])) "
        "(B[m,:]=B[0,:]); MUL and ADD are separate f32 operations, no FMA; "
        "all 8 rows valid and compared",
        "no count read/update, no d4c/02 back-edge, no d02/13; no a00 T=5; "
        "exactly one a00 T=9 at word58 and one a00 T=2 at word61",
        "AB2a only: B box 8 rows and 3-descriptor C_SETUP box 8 are NOT "
        "implemented or claimed; full K=8/8 MUL-ADD per row is NOT claimed",
        "AB2 chain: AB1a/AB1b passed; this AB2a is the 3-desc box1+dispatch "
        "bridge; next must validate B/A/C box8 setup and 3-desc C_SETUP, "
        "then restore K=8",
        "guard strict registration: not registered by this module; precheck "
        "result must be reported without adding waivers; exact ELF/plan SHA "
        "registration and a lead-approved single window are prerequisites",
    ]
    forbidden = [
        "any d4c/02 back-edge, loop, d02/13 count instruction, count "
        "read/update, u64 count argument, or synthetic count",
        "claiming or testing B box8 / 3-descriptor C_SETUP box8 / K=8 / "
        "8 MUL+ADD per row with this candidate",
        "changing the DemoAdd 112-word prefix/suffix, f00/f10 setup, ABI, "
        "k_arg, 3-descriptor slots, or word8 load config",
        "changing the a00 T=9 low form, T=2 B load, sync4 low=0, stores, or "
        "removing/duplicating a00/a20/MUL/ADD/marker/d44",
        "using a multi-dispatch plan other than the verified TILE_OPS box1 "
        "geometry, dropping the B descriptor, or adding a 4th descriptor",
        "reusing AB0/S1b/S1d/S1h/S1i/AB1a/AB1b expected/input/artifacts or "
        "comparing fewer than all 16384 output bytes",
        "registering guard, running an unregistered ELF/plan on device, "
        "using adb, or retrying after a FAIL without a new lead window",
    ]
    return {
        "template": meta["template"],
        "probe": meta["probe"],
        "stage": meta["stage"],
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
        "word_map_vs_demo_add": meta["word_map_vs_demo_add"],
        "differences_vs_demo_add": meta["differences_vs_demo_add"],
        "differences_vs_ab1b": meta["differences_vs_ab1b"],
        "differences_vs_ab1a": meta["differences_vs_ab1a"],
        "full_ab2_limits": meta["full_ab2_limits"],
        "ab2_bridge": meta["ab2_bridge"],
        "risks": meta["risks"],
        "negative_tests": (
            "tools/test_xmnpu_p2_gemm_ab2.py::"
            "test_words_and_negatives,test_elf_and_plan,"
            "test_artifacts_determinism_and_tamper"
        ),
        "artifact_dir": AB2_DIR_DEFAULT,
        "artifacts": [
            meta["elf_name"], meta["plan_name"], meta["input_name"],
            meta["expected_name"], "meta.json", "SHA256SUMS",
        ],
        "valid_output_bytes": AB2_VALID_OUTPUT_BYTES,
        "guard": meta["guard"],
    }


def _ab2_layout() -> dict[str, Any]:
    return {
        "prefix": [0, 54],
        "body": [55, 70],
        "suffix_shifted": [71, 114],
        "pad_nops": [115, 127],
        "body_indices": dict(AB2_BODY_INDEX),
        "a00_positions": list(AB2_A00_POSITIONS),
        "a20_positions": list(AB2_A20_POSITIONS),
        "marker_positions": list(AB2_MARKER_POSITIONS),
        "d44_positions": list(AB2_D44_POSITIONS),
        "c_setup": [AB2_C_SETUP_START, AB2_C_SETUP_END],
        "word99": AB2_WORD99_POSITION,
        "exit": AB2_EXIT_POSITION,
        "nop_positions": list(AB2_NOP_POSITIONS),
        "word8": "0x%016X (DemoAdd load config; not d44)"
                 % AB2_STOCK_WORDS[8],
        "d44_words": {
            "12": "0x%016X" % AB2_STOCK_WORDS[12],
            "75": "0x%016X" % AB2_STOCK_WORDS[72],
        },
        "a00_t9_word": "0x%016X (reg3, low 0x04109000)" % AB2_W_A00_A,
        "a00_t2_word": "0x%016X (reg2, low 0x04102000)" % AB2_W_A00_B,
        "body_word_list": ["0x%016X" % w for w in AB2_BODY_WORDS],
        "counts": {
            "words": AB2_TOTAL_WORDS,
            "t9": 1,
            "t2": 1,
            "t4": 0,
            "t5": 0,
            "mul": 1,
            "add": 1,
            "a20": 1,
            "markers": len(AB2_MARKER_POSITIONS),
            "d44": len(AB2_D44_POSITIONS),
        },
    }


def build_ab2_variant() -> tuple[bytes, bytes, bytes, str, dict]:
    elfb, words = build_ab2_elf()
    sha = hashlib.sha256(elfb).hexdigest()
    xb = make_ab2_input()
    yb = simulate_ab2(xb).astype("<f4").tobytes()
    if len(yb) != AB2_EXPECTED_BYTES:
        raise GemmAb2Error("expected bytes %d != %d"
                           % (len(yb), AB2_EXPECTED_BYTES))
    elf_name = "probe_%s_%s.elf" % (AB2_KERNEL, sha[:10])
    plan = gen_ab2_plan(elf_name)
    issues = check_ab2_plan(plan, elf_name)
    if issues:
        raise GemmAb2Error("AB2 plan check failed: " + "; ".join(issues))
    arg_raw = list(struct.unpack("<6H", AB2_KERNEL_ARG))
    meta: dict[str, Any] = {
        "probe": AB2_PROBE,
        "stage": AB2_STAGE,
        "template": AB2_TEMPLATE,
        "template_origin": (
            "tools/xmnpu_kernels_dense.py::DEMO_ADD_STOCK_WORDS (112 words, "
            "3-descriptor A/B/C ABI; unmodified prefix/suffix)"
        ),
        "device_verified": False,
        "stage_note": (
            "AB2a: provable 3-descriptor box1+dispatch bridge; full AB2 "
            "K=8 and B box8/3-desc C_SETUP box8 are not implemented"
        ),
        "far_ab2_implemented": False,
        "variant": "ab2a",
        "kernel": AB2_KERNEL,
        "module": AB2_MODULE,
        "words": len(words),
        "text_bytes": len(words) * 8,
        "elf_name": elf_name,
        "sha256": sha,
        "elf_bytes": len(elfb),
        "input_name": AB2_STEM + ".input.bin",
        "input_bytes": len(xb),
        "input_sha256": hashlib.sha256(xb).hexdigest(),
        "expected_name": AB2_STEM + ".expected.bin",
        "expected_bytes": len(yb),
        "expected_sha256": hashlib.sha256(yb).hexdigest(),
        "valid_output_bytes": AB2_VALID_OUTPUT_BYTES,
        "plan_name": AB2_STEM + ".xkg",
        "plan_sha256": hashlib.sha256(plan.encode()).hexdigest(),
        "plan_bytes": len(plan.encode()),
        "input_seed": AB2_INPUT_SEED,
        "a_values": [float(x) for x in AB2_A_VALUES],
        "b_edges": [[int(lane), float(value)]
                    for lane, value in AB2_B_EDGES],
        "b_lane511": float(AB2_B_LANE511),
        "b_row_replication": (
            "all 8 B tensor rows are copies of row0 (K=1); dispatch block m "
            "uses B tensor row m"
        ),
        "abi": {
            "sreg": AB2_SREG,
            "vreg": AB2_VREG,
            "dsmem_units": AB2_DSMEM_UNITS,
            "bss_bytes": AB2_DSMEM_BYTES,
            "control_raw": AB2_CONTROL_RAW,
            "mode_raw": AB2_MODE_RAW,
            "info_word2": 7,
            "arg_raw": arg_raw,
            "arg_bytes": AB2_KERNEL_ARG.hex(),
            "abi_bytes": AB2_ABI.hex(),
            "info_bytes": AB2_KERNEL_INFO.hex(),
            "dsmem_symbol": "llvm.xmnpu.kernel.%s.dsmem" % AB2_KERNEL,
            "descriptor_slots": list(AB2_DESC_SLOTS),
            "u32_slots": list(AB2_U32_SLOTS),
            "arg_order": ["tma:a:3:0", "tma:b:3:1", "tma:c:3:2",
                          "u32:0", "u32:0", "u32:0"],
        },
        "tma": {
            "A": {
                "slot": 0, "gid": 0, "name": "a", "func": "tma:a:3:0",
                "box": "512x1 f32", "tensor": "512x8 f32",
                "window": "0x0000", "f00": "0x1b010",
                "setup": "DemoAdd A_SETUP words 13..34 (bind 14/15, f00 34)",
            },
            "B": {
                "slot": 2, "gid": 1, "name": "b", "func": "tma:b:3:1",
                "box": "512x1 f32", "tensor": "512x8 f32",
                "window": "0x2000", "f00": "0x10",
                "setup": "DemoAdd B_SETUP words 35..49 (bind 36/37, f00 49)",
            },
            "C": {
                "slot": 4, "gid": 2, "name": "c", "func": "tma:c:3:2",
                "box": "512x1 f32", "tensor": "512x8 f32",
                "window": "0x4000", "f10": "0x1006",
                "setup": "DemoAdd C_SETUP words 73..95 (bind 74/75, f10 95)",
            },
            "note": (
                "all f00/f10 setup words are the unmodified DemoAdd stock "
                "box-1 configuration; no box-8 setup is claimed or derived"
            ),
        },
        "plan": {
            "buffers": list(AB2_PLAN_BUFFER_LINES),
            "args": list(AB2_PLAN_ARGS),
            "nodes": 1,
            "node": "n0",
            "geometry": AB2_TMA_GEOMETRY,
            "launch": AB2_LAUNCH,
            "dispatch": AB2_DISPATCH,
            "block": AB2_BLOCK,
            "box_rows": AB2_BOX_ROWS,
            "tensor_rows": AB2_ROWS,
            "input_binding": "ab (parent); a=ab[0:16384], b=ab[16384:32768]",
            "output_binding": "c",
        },
        "geometry": {
            "tma_geometry": AB2_TMA_GEOMETRY,
            "A_tensor": "8x512 f32 (row m lane0=A[m,0])",
            "B_tensor": "8x512 f32 (each row is a copy of B[0,:])",
            "C_tensor": "8x512 f32",
            "box_rows": AB2_BOX_ROWS,
            "tensor_rows": AB2_ROWS,
            "dispatch": AB2_DISPATCH,
            "block": AB2_BLOCK,
            "shared": "0x20000",
            "valid_output_bytes": AB2_VALID_OUTPUT_BYTES,
            "box8_used": False,
        },
        "input_row_layout": (
            "parent ab = A_tensor (8x512 f32, 16384B) || B_tensor (8x512 f32, "
            "16384B); A row m: lane0=A[m,0], lanes1..511=+0; B rows 0..7 are "
            "all copies of the same 512-f32 row (seed %d, edge lanes, "
            "lane511=1e20); input file is the full 32768B parent"
            % AB2_INPUT_SEED
        ),
        "a_scalar_layout": (
            "A_tensor row m at byte offset 0x800*m; A[m,0] at row base +0 "
            "(4 bytes).  dispatch block m sees row m in the A window at "
            "shared 0x0000; a00 T=9 uses v9=0 and reads exactly 4 bytes "
            "uniformly.  Rows2/3 are +0.0/-0.0, giving signed-zero cases."
        ),
        "semantics": (
            "for m=0..7, i=0..511: prod = rn(A[m,0] * B[m,i]); "
            "out[m,i] = rn(+0.0f + prod); B[m,:] = B[0,:] (replicated); "
            "MUL 602/00 reg2 then ADD 602/01 reg1 are separate f32 "
            "roundings, no FMA; a00 T=2 reg2 loads B vector, a00 T=9 reg3 "
            "loads the 4-byte A scalar; all 8 C rows are defined and "
            "compared (16384B).  This is K=1; full AB2 needs K=8 with eight "
            "MUL/ADD pairs per row."
        ),
        "compare": {
            "rows": list(range(AB2_M)),
            "row_bytes": AB2_ROW_BYTES,
            "valid_output_bytes": AB2_VALID_OUTPUT_BYTES,
            "undefined_rows": [],
            "expected_bytes": AB2_EXPECTED_BYTES,
            "note": "all 8 rows valid; C is 8x512 f32; 16384B compared",
        },
        "layout": _ab2_layout(),
        "word_map_vs_demo_add": AB2_WORD_MAP_VS_DEMO_ADD,
        "differences_vs_demo_add": _diff_vs_demo_add(),
        "differences_vs_ab1b": _diff_vs_ab1b(),
        "differences_vs_ab1a": _diff_vs_ab1a(),
        "full_ab2_limits": [
            "full AB2 requires B descriptor box rows=8, and a 3-descriptor "
            "C_SETUP for box rows=8; neither setup has device-verified "
            "evidence in the repo and this candidate does not guess them",
            "AB2a uses box rows=1 for A/B/C and obtains 8 rows via "
            "dispatch=8; B tensor has 8 rows but each dispatch block loads "
            "only one B row (box1)",
            "AB2a reduces K from 8 to 1; it does not exercise 8 MUL/ADD "
            "pairs, 8 B rows per output row, or the per-row K=8 accumulation",
            "literal stock-unary word8 d44 and the verified DemoAdd "
            "3-descriptor prefix cannot coexist; this candidate preserves "
            "DemoAdd (d44 at 12/75) and reports the conflict",
            "no 3-descriptor 8-row A box is needed here; A is box1 and its "
            "8 tensor rows are selected by dispatch",
        ],
        "ab2_bridge": [
            "AB2a: this candidate validates 3-descriptor ABI/slots and 3 "
            "u32 args, A T=9 4-byte broadcast in the DemoAdd setup, 8-row "
            "tensor/dispatch row selection (box1) and 8-row C store.",
            "AB2b (next): construct and prove a 3-descriptor setup with "
            "A/B/C box rows=8 (or at least B box8) using stock A_SETUP/C_SETUP "
            "evidence without guessing f00/f10; validate with a minimal "
            "no-ALU or M=1/K=8 control and report exact guard forms.",
            "AB2 (full): once box8 B and 3-desc 8-row C_SETUP pass, restore "
            "K=8 in one body with 8 MUL/ADD per output row, no FMA, "
            "independent NumPy expected, and all 8 rows compared.",
            "Graph-level K split is only a correctness fallback; it is not "
            "claimed here and has no performance promise.",
        ],
        "risks": [
            "main new combination: a00 T=9 reg3 in the DemoAdd 3-descriptor "
            "setup with v9=0 (A shared offset 0). T=9 is device-verified in "
            "rowparam/AB1a 2-descriptor A-window context, and the 3-desc "
            "DemoAdd prefix is device-verified, but their conjunction is new",
            "dispatch=8 + box1 geometry is the TILE_OPS elementwise recipe "
            "(verified for 3 descriptors); this kernel's new body and subbuf "
            "binding are not device-verified",
            "B rows are replicated; if dispatch row selection/B window "
            "binding were wrong, the identical rows would hide a B-row "
            "mapping error in the output (only A/C row mapping is exposed)",
            "store sequence is the DemoAdd a20 T=0 + sync7/sync3 form, not "
            "AB1b's a20 T=8 + sync4 low=0x7000; no box8 store timing is proven",
            "A and B inputs share one parent buffer via subbufs; wrong parent "
            "binding or offsets would produce wrong rows",
            "guard is not registered; no device run is allowed before exact "
            "SHA registration and a lead single window",
            "word8 d44: the 3-desc DemoAdd prologue cannot be combined with "
            "literal stock word8 d44; if the lead requires the literal rule, "
            "a new prologue derivation is a blocker",
        ],
        "failure_triage": [
            "if all rows are 0 or 1.0: stop; check A T=9 word/reg and v9=0, "
            "the A/B template words, subbuf input binding, and ELF/plan "
            "registration.  Do not re-try same SHA on device",
            "if row0 correct and other rows zero: dispatch/tensor geometry or "
            "row mapping is wrong; verify tensor shape 512x8, box1, "
            "dispatch=8 and launch line before any device retry",
            "if rows shifted: check A row lane0 position, B replication, and "
            "dispatch row index; offline expected uses B[m,i]",
            "if C rows contain NaN/Inf or stale bytes: check store sequence "
            "(a20 T=0, sync7/sync3), C setup shift and C buffer binding",
            "if guard reports new forms: record exact opcode/form/count; do "
            "not add waiver; report to lead/guard reviewer for registration",
            "a FAIL freezes this ELF/plan SHA; no repeat window without a "
            "new candidate, registration and lead approval",
        ],
        "guard": {
            "status": "unregistered",
            "elf_sha256": sha,
            "plan_sha256": hashlib.sha256(plan.encode()).hexdigest(),
            "precheck_command": (
                "tools/mlvenv/bin/python tools/xmnpu_guard.py plan --summary "
                "--elf-root artifacts/xmnpu/p2gemm_static/ab2 "
                "artifacts/xmnpu/p2gemm_static/ab2/gemm_ab2a_m8k1n512.xkg"
            ),
            "requirement": (
                "exact guard registration and a lead-approved single device "
                "window are required before execution; this module does not "
                "modify guard or register SHA"
            ),
        },
    }
    meta_issues = ab2_check_contract_meta(meta)
    if meta_issues:
        raise GemmAb2Error("AB2 meta check failed: " + "; ".join(meta_issues))
    meta["contract"] = ab2_contract(meta)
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


def _write_ab2_files(out_dir: str, meta: dict, elfb: bytes, xb: bytes,
                     yb: bytes, plan: str) -> None:
    payloads = _artifact_payloads(meta, elfb, xb, yb, plan)
    for name, data in payloads.items():
        with open(os.path.join(out_dir, name), "wb") as fh:
            fh.write(data)


def check_ab2_artifacts(out_dir: str | None = None) -> list[str]:
    out_dir = out_dir or AB2_DIR_DEFAULT
    issues: list[str] = []
    if not os.path.isdir(out_dir):
        return ["artifact directory missing: %s" % out_dir]
    try:
        elfb, xb, yb, plan, meta = build_ab2_variant()
    except GemmAb2Error as e:
        return ["AB2 build failed: %s" % e]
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
            issues.append("artifact %s SHA-256 differs from fresh build" % name)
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
            if hashlib.sha256(got).hexdigest() != digest:
                issues.append("SHA256SUMS digest mismatch for %s" % name)
    return issues


def emit_ab2(out_dir: str | None = None) -> dict:
    out_dir = out_dir or AB2_DIR_DEFAULT
    os.makedirs(out_dir, exist_ok=True)
    elfb, xb, yb, plan, meta = build_ab2_variant()
    _write_ab2_files(out_dir, meta, elfb, xb, yb, plan)
    payloads = _artifact_payloads(meta, elfb, xb, yb, plan)
    names = sorted(payloads)
    lines = ["%s  %s" % (hashlib.sha256(payloads[n]).hexdigest(), n)
             for n in names]
    with open(os.path.join(out_dir, "SHA256SUMS"), "w") as fh:
        fh.write("\n".join(lines) + "\n")
    return meta


def load_ab2_meta(out_dir: str | None = None) -> dict:
    path = os.path.join(out_dir or AB2_DIR_DEFAULT, "meta.json")
    with open(path) as fh:
        return json.load(fh)


def _summary(meta: dict) -> str:
    return (
        "AB2a words=%d elf=%s sha256=%s plan=%s plan_sha256=%s "
        "input_sha256=%s expected_sha256=%s input_bytes=%d "
        "expected_bytes=%d valid_output_bytes=%d"
        % (meta["words"], meta["elf_name"], meta["sha256"],
           meta["plan_name"], meta["plan_sha256"], meta["input_sha256"],
           meta["expected_sha256"], meta["input_bytes"],
           meta["expected_bytes"], meta["valid_output_bytes"])
    )


def _run_guard(out_dir: str, meta: dict) -> tuple[int, str]:
    """Run guard's plan summary check; read-only and never registers SHA."""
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
        description="P2-AB2a 3-descriptor M=8 K=1 N=512 f32 offline probe "
                    "(not full AB2)")
    ap.add_argument("--build", action="store_true",
                    help="build and write ELF/plan/input/expected/meta/"
                         "SHA256SUMS")
    ap.add_argument("--emit", action="store_true",
                    help="alias of --build (AB0/AB1b-style flag)")
    ap.add_argument("--check", action="store_true",
                    help="verify existing artifacts against a fresh build; "
                         "write nothing")
    ap.add_argument("--skip-guard", action="store_true",
                    help="with --check: skip the read-only guard strict "
                         "precheck (artifacts/recipe only)")
    ap.add_argument("--out-dir", default=None,
                    help="output directory (default: %s)" % AB2_DIR_DEFAULT)
    ap.add_argument("--list", action="store_true",
                    help="print metadata/sha of the current output directory")
    args = ap.parse_args(argv)
    try:
        if args.build or args.emit:
            meta = emit_ab2(args.out_dir)
        elif args.check:
            issues = check_ab2_artifacts(args.out_dir)
            if issues:
                print("AB2a CHECK: FAIL (%d issues)" % len(issues))
                for issue in issues:
                    print("  - " + issue)
                return 1
            meta = load_ab2_meta(args.out_dir)
            if args.skip_guard:
                print("AB2a CHECK: OK (artifacts/recipe; guard skipped)")
            else:
                print("AB2a CHECK: OK (artifacts/recipe)")
                rc, guard_out = _run_guard(args.out_dir or AB2_DIR_DEFAULT,
                                           meta)
                if guard_out:
                    print(guard_out, end="" if guard_out.endswith("\n") else "\n")
                ok = (rc == 0
                      and re.search(r"PASS \(strict=True errors=0\b",
                                    guard_out) is not None)
                if not ok:
                    print("AB2a GUARD: FAIL (strict precheck; "
                          "SHA registration required)")
                    return 1
                print("AB2a GUARD: PASS (strict precheck)")
        elif args.list:
            meta = load_ab2_meta(args.out_dir)
        else:
            _, _, _, _, meta = build_ab2_variant()
    except (GemmAb2Error, OSError, ValueError) as e:
        print("AB2a ERROR: %s" % e, file=sys.stderr)
        return 1
    print(_summary(meta))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
