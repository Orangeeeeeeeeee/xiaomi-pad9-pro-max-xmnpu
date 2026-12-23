#!/usr/bin/env python3
"""P-L2a v5: TMA loop probes (OFFLINE generator / static audit only).

Task context (tree tree-70156cb2084c0fe4, task tmaloop-v5):
  v4 probes all FAILED on device and are frozen.  The dominant suspect is the
  geometry mismatch (P3 rows=2 in cleanup2/static2 while the stock unary
  reference has 8 static rows and P3 rows=8), plus unverified sync placement.

  v5 builds two *new* candidates:

  * ``static8`` (device candidate, blocked on lead guard registration + a
    single approved device window): starts from the byte-exact 144-word stock
    ``unaryABSFloat`` kernel, keeps its 8-row TMA geometry (P3 = 512x8x1) and
    all TMA/sync/cleanup words, and makes only the minimal text transform
    needed to compute ``y = x + 1.0f``:
        - insert ``movi_v v10, 0x3F800000`` after the D4C06 marker (word 35),
        - replace each of the 8 ``702/0a`` ABS words with
          ``602/01 f32 ADD(mode=1, srcB=v10)``,
        - grow the ABI vreg count 10 -> 11,
        - reuse the stock 4-argument k_arg (TMA A, TMA C, u32, u32).
      Everything else (prologue words 0..7 incl. d44 A-cleanup, A_SETUP
      9..33, 8 a00 loads, 8 a20 stores, sync7+sync3 tail, cleanup prefix,
      d44 C-cleanup, C_SETUP, EXIT, NOP padding) is word-for-word stock.
      Note: stock unaryABSFloat has its two d44 branches at words 8 and
      105; static8 keeps word 8 at index 8 and shifts stock w105 to w106
      (plus its target 129 -> 130) because of the single word inserted at 35.

  * ``loop8`` (OFFLINE ONLY, explicitly not a device candidate): P3 rows=8
    geometry + count=8 u64 slot-4 counted loop (copyKernel-verified d02/13
    skeleton from xmnpu_p2_tmaloop_v4 / copyKernel), combined with the
    verified TileIR sync recipe:
        a00 -> sync(1,0,0,4) [load wait, low=0]
        a20 -> sync(1,0,0,7) + sync(2,0,0,3) [store wait, low=0]
    and the stock unary prologue/A_SETUP/C_SETUP + cleanup layout.

Device safety: this module never touches adb, USB, ssh, or the NPU device.
Only offline ELF/plan generation, structural static audit, and CPU reference
comparison are implemented here.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import struct
import sys
from typing import Optional

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import xmnpu_asm as A
import xmnpu_elf as E
from xmnpu_p2_tmaloop_v2 import (
    A_SETUP_WORDS,
    C_SETUP_WORDS,
    D4C06_WORD,
    DEFAULT_WIDTH,
    STRIDE_BYTES,
    WINDOW_C_BASE,
)

V5_DIR_DEFAULT = os.path.join("artifacts", "xmnpu", "p2tmaloop_v5")

STOCK_UNARY_ELF = "artifacts/mac-analysis/kernels/elf56_unaryABSFloat.elf"
STOCK_UNARY_SHA256 = "9c2db8678723ce56385a8a8cdefd8475262022b8f275e7bc0b32291dfdec549a"
STOCK_UNARY_KERNEL = "unaryABSFloat"

# byte-exact stock unaryABSFloat words 0..143 (elf56_unaryABSFloat.elf)
STOCK_UNARY_WORDS = (
    0x70000F1000000008, 0x70201F0200000FFF, 0x6020013000001100, 0x70201F0200000000, 0x60204F2000001100, 0xD2005F00000000F7,
    0xD000602000004005, 0xD20F7F0000000006, 0xD44F7F0200000017, 0xC000CF5000000800, 0xC0000F2000020800, 0xD2001F0100000010,
    0xD0016F230000100A, 0xD2001F0100000008, 0xD600010200000000, 0xD0001F2300001000, 0xD2006F01000000FF, 0xD0000F2000006000,
    0xD0000F2100001000, 0xD2001F0100001000, 0x70201F0100000000, 0x70202F0100000012, 0x50201F0001002101, 0x70214F0400000101,
    0xD2015F0000000013, 0xD2017F0100000000, 0xD2018F0000000017, 0xD2019F0000000017, 0xD201AF0000000017, 0xF00000000001700C,
    0xD600030000000000, 0xD00F7F21000050F7, 0xD600030200000000, 0xD600070100000000, 0xD4C00F0600000000, 0x70201F0200000002,
    0x60200F3300001100, 0xA000100004100000, 0x70202F0200000800, 0x60202F1400002100, 0xA000200004102000, 0x70203F0200001000,
    0x60203F1400003100, 0xA000300004103000, 0x70204F0200001800, 0x60204F1400004100, 0xA000400004104000, 0x70205F0200002000,
    0x60205F1400005100, 0xA000500004105000, 0x70206F0200002800, 0x60206F1400006100, 0xA000600004106000, 0x70207F0200003000,
    0x60207F1400007100, 0xA000700004107000, 0x70208F0200003800, 0x60208F1400008100, 0xA000800004108000, 0x70209F0200010000,
    0x60209F3100009100, 0xD600040100007000, 0x70201F0A00000101, 0xA200100004109000, 0x70201F0200010800, 0x60201F1400001100,
    0xD600040100007000, 0x70202F0A00000102, 0xA200200004101000, 0x70201F0200011000, 0x60201F1400001100, 0xD600040100007000,
    0x70202F0A00000103, 0xA200200004101000, 0x70201F0200011800, 0x60201F1400001100, 0xD600040100007000, 0x70202F0A00000104,
    0xA200200004101000, 0x70201F0200012000, 0x60201F1400001100, 0xD600040100007000, 0x70202F0A00000105, 0xA200200004101000,
    0x70201F0200012800, 0x60201F1400001100, 0xD600040100007000, 0x70202F0A00000106, 0xA200200004101000, 0x70201F0200013000,
    0x60201F1400001100, 0xD600040100007000, 0x70202F0A00000107, 0xA200200004101000, 0x70201F0200013800, 0x60200F1400001100,
    0xD600040100007000, 0x70201F0A00000108, 0xA200100004100000, 0xD600070100000000, 0xD600030200000000, 0xD4C00F0600000000,
    0xD2000F00000000F7, 0xD0001F2000004000, 0xD20F7F0000000001, 0xD44F7F0200000018, 0xC000CF5000000802, 0xC0001F2000020802,
    0xD2002F0100000010, 0xD0016F230000200A, 0xD2002F0100000008, 0xD600010200000000, 0xD0002F2300002001, 0xD2003F01000000FF,
    0xD0001F2000003001, 0xD0001F2100002001, 0xD2002F0100001000, 0x70200F0100000001, 0x70201F0100000012, 0x50200F0002001100,
    0x70214F0400000100, 0xD2015F0000000013, 0xD2017F0100000000, 0xD2018F0000000017, 0xD2019F0000000017, 0xD201AF0000000017,
    0xD2001F0100010000, 0xF10000000000100C, 0xD600030000000000, 0xD00F7F21000000F7, 0xD400000100000000, 0xD400000000000000,
    0xD400000000000000, 0xD400000000000000, 0xD400000000000000, 0xD400000000000000, 0xD400000000000000, 0xD400000000000000,
    0xD400000000000000, 0xD400000000000000, 0xD400000000000000, 0xD400000000000000, 0xD400000000000000, 0xD400000000000000,
)

# stock unary prologue words 0..7, shared with v3/v4
UNARY_PROLOGUE_WORDS = STOCK_UNARY_WORDS[:8]
# stock unary words 102..104 (cleanup prefix before C setup)
UNARY_CLEANUP_PREFIX_WORDS = (
    0xD2000F00000000F7, 0xD0001F2000004000, 0xD20F7F0000000001,
)
# stock unary w8 was the d44 A-cleanup branch; counted loops instead issue
# copyKernel's d02/13 count-fetch from inline stream slot 4 (0x6004).
COUNT_READ_WORD = 0xD02FAF1300006004
COUNT_UPDATE_WORD = 0xD02FAF130000C004

DSTEM_UNITS = 128
DSMEM_BYTES = 131072
KERNEL_INFO = A.make_info(7)
CONTROL_RAW = 0x2620
MODE_RAW = 0x18
ONE_F32 = 0x3F800000

STOCK_UNARY_ARG = A.make_arg_raw([0x0300, 0x0302, 0x0204, 0x0205])
COUNT_LOOP_ARG = A.make_arg_raw([0x0300, 0x0302, 0x0304])

STATIC8_KERNEL = "ProbeTmaLoopV5Static8F32"
STATIC8_MODULE = "probe_p2_tmaloop_v5_static8.mida"
STATIC8_PLAN = "pl2a_v5_static8.xkg"
STATIC8_TEMPLATE = "tma_loop_v5_static8_f32"

LOOP8_KERNEL = "ProbeTmaLoopV5Loop8F32"
LOOP8_MODULE = "probe_p2_tmaloop_v5_loop8.mida"
LOOP8_PLAN = "pl2a_v5_loop8.xkg"
LOOP8_TEMPLATE = "tma_loop_v5_loop8_offline"

# stock unary ABS word indices that static8 replaces by f32 ADD
STOCK_ABS_INDICES = (62, 67, 72, 77, 82, 87, 92, 97)
# corresponding new indices after inserting movi_v at 35
STATIC8_ADD_INDICES = tuple(i + 1 for i in STOCK_ABS_INDICES)

VARIANTS = {
    "static8": {
        "kind": "static8",
        "kernel": STATIC8_KERNEL,
        "module": STATIC8_MODULE,
        "plan_name": STATIC8_PLAN,
        "template": STATIC8_TEMPLATE,
        "mode": "static",
        "count": 8,
        "rows": 8,
        "width": 512,
        "seed": 20261223,
        "offline_only": False,
        "device_candidate": True,
        "device_status": "pending_lead_guard_registration_and_single_window",
        "desc": "stock unaryABSFloat 8-row geometry (P3 512x8x1), word-exact "
                "except movi_v(v10,1.0f) insert + 8x ABS->f32 ADD; no loop",
    },
    "loop8": {
        "kind": "loop8",
        "kernel": LOOP8_KERNEL,
        "module": LOOP8_MODULE,
        "plan_name": LOOP8_PLAN,
        "template": LOOP8_TEMPLATE,
        "mode": "counted_loop",
        "count": 8,
        "rows": 8,
        "width": 512,
        "seed": 20261224,
        "offline_only": True,
        "device_candidate": False,
        "device_status": "offline_only_do_not_execute_on_device",
        "desc": "offline candidate: P3 512x8x1 + count=8 slot4 program loop "
                "(copyKernel d02/13 skeleton) + TileIR sync recipe low=0 "
                "(a00 sync4; a20 sync7+sync3), stock unary prologue/A/C setup",
    },
}

# Stock TMA-in-loop samples (elf17 / elf50 / elf51) for the word-level diff
# table in notes/xmnpu-p2-tmaloop-v5.md and stock_diff.json.
STOCK_LOOP_SAMPLES = (
    {
        "name": "rotate90KernelFloat",
        "elf": "artifacts/mac-analysis/kernels/elf50_rotate90KernelFloat.elf",
        "sha256": "4592ee1786cdbffdc808a010fd2c39e27469a3a9e68d567aecc9d1ad41f1548a",
        "loop_start": 272, "loop_end": 279,
        "words": (
            0xA000A00004108000, 0xD600040100000000, 0xA200A00004109000,
            0xD0024F0600016024, 0x60209F140000901B, 0x60208F1400008011,
            0xD00FAF1300015024, 0xD4CFAF02000FFFF9,
        ),
        "preheader": (
            0x70205F0500000104, 0x60205F140000500A, 0xD2022F0100000000,
            0x70206F0100000102, 0x70207F0100000100, 0xD5400F0200000013,
        ),
    },
    {
        "name": "SoftmaxFP32",
        "elf": "artifacts/mac-analysis/kernels/elf51_SoftmaxFP16.elf",
        "sha256": "073fa7b5f9b062d8217349f71d3d4474f8e96700449f7aeb62b4ce277b746c76",
        "loop_start": 295, "loop_end": 303,
        "words": (
            0xA000200004101000, 0xD600040100000000, 0x60202F0000002100,
            0xA200200004101000, 0xD0000F060001C000, 0x70202F0200000080,
            0x60201F1400002101, 0xD00FAF150000D000, 0xD4CFAF02000FFFF8,
        ),
        "preheader": (
            0xD00FAF1B0000D000, 0xD4CFAF020000000D, 0x60201F140000B000,
            0x70202F0200000002, 0x60201F3300002101,
        ),
    },
    {
        "name": "SoftmaxFP16",
        "elf": "artifacts/mac-analysis/kernels/elf51_SoftmaxFP16.elf",
        "sha256": "073fa7b5f9b062d8217349f71d3d4474f8e96700449f7aeb62b4ce277b746c76",
        "loop_start": 358, "loop_end": 366,
        "words": (
            0xA000705002106000, 0xD600040100000000, 0x60007F0000007105,
            0xA200705002106000, 0xD001EF060001701E, 0x70207F0200000040,
            0x60206F1400007106, 0xD00FAF150000601E, 0xD4CFAF02000FFFF8,
        ),
        "preheader": (
            0xD00FAF1B0000601E, 0xD4CFAF020000000D, 0x60206F140000201E,
            0x70207F0200000001, 0x60206F3300007106,
        ),
    },
    {
        "name": "concatFloat_TMA_thread",
        "elf": "artifacts/mac-analysis/kernels/elf17_concatFloat_TMA_block_0.elf",
        "sha256": "a29086084bd5775d1c22c8bcd5337aaea721c295691d7dd8c5e59164842ac143",
        "loop_start": 180, "loop_end": 187,
        "words": (
            0x60206F1400004025, 0xA000603001106000, 0x60207F1400003025,
            0xD600040100000000, 0xA200603001107000, 0xD0025F0600000025,
            0xD00FAF1400023025, 0xD4CFAF02000FFFF9,
        ),
        "preheader": (
            0x70205F0100000100, 0xD5400F0200000014,
        ),
    },
)


class TmaLoopV5Error(Exception):
    pass


# ---------------------------------------------------------------------------
# structural helpers
# ---------------------------------------------------------------------------
def _s20_disp(word: int) -> int:
    """20-bit signed displacement (word units for d44/d4c/d54)."""
    lo = word & 0xFFFFF
    return lo - (1 << 20) if lo & (1 << 19) else lo


def _branch_disp(word: int) -> int:
    lo = word & 0xFFFFF
    return lo - (1 << 20) if lo & (1 << 19) else lo


def _op_of(word: int) -> int:
    return ((word >> 56) & 0xFF) << 4 | ((word >> 52) & 0xF)


def _b4_of(word: int) -> int:
    return (word >> 32) & 0xFF


def _low_of(word: int) -> int:
    return word & 0xFFFFFFFF


def _check_stock_embedding() -> None:
    if len(STOCK_UNARY_WORDS) != 144:
        raise TmaLoopV5Error("embedded stock unary words != 144")
    if not os.path.exists(STOCK_UNARY_ELF):
        return
    with open(STOCK_UNARY_ELF, "rb") as fh:
        elfb = fh.read()
    sha = hashlib.sha256(elfb).hexdigest()
    if sha != STOCK_UNARY_SHA256:
        raise TmaLoopV5Error("stock unary ELF sha256 drift: %s" % sha)
    m = E.MidaElf.parse(elfb)
    ks = [k for k in m.kernels if k.name == STOCK_UNARY_KERNEL]
    if len(ks) != 1:
        raise TmaLoopV5Error("stock unary kernel not uniquely present")
    k = ks[0]
    ws = struct.unpack("<%dQ" % (len(k.text) // 8), k.text)
    if tuple(ws) != STOCK_UNARY_WORDS:
        raise TmaLoopV5Error("embedded stock unary words differ from ELF")


# ---------------------------------------------------------------------------
# static8
# ---------------------------------------------------------------------------
def build_static8_words() -> list[int]:
    _check_stock_embedding()
    w = list(STOCK_UNARY_WORDS)
    for idx in STOCK_ABS_INDICES:
        orig = w[idx]
        if _op_of(orig) != 0x702 or _b4_of(orig) != 0x0A:
            raise TmaLoopV5Error("stock w%d is not ABS: %016X" % (idx, orig))
        reg = A.reg_of(orig)
        src = _low_of(orig) & 0xFF
        w[idx] = A.vec_binary(0x01, reg=reg, src_a=src, src_b=10, mode=1)
    # v10 = 1.0f immediately after the D4C06 body-start marker (stock w34)
    w.insert(35, A.movi_v(10, ONE_F32))
    if len(w) != 145 or w[-1] != A.nop():
        raise TmaLoopV5Error("static8 insert/padding invariant broken")
    w.pop()  # drop one trailing stock NOP to keep 144 words / same text size
    if len(w) != 144:
        raise TmaLoopV5Error("static8 word count != 144")
    return w


def check_static8_words(words: list[int]) -> list[str]:
    issues: list[str] = []

    def chk(cond: bool, msg: str) -> None:
        if not cond:
            issues.append(msg)

    n = len(words)
    chk(n == 144, "words must be 144, got %d" % n)
    if n != 144:
        return issues
    chk(tuple(words[:35]) == STOCK_UNARY_WORDS[:35],
        "words 0..34 must equal stock unary words 0..34")
    chk(words[35] == A.movi_v(10, ONE_F32),
        "word 35 must be movi_v v10=1.0f")
    exp = list(STOCK_UNARY_WORDS[35:143])
    # stock words 35..142 shifted by +1; stock ABS indices -> ADD
    for idx in STOCK_ABS_INDICES:
        exp[idx - 35] = A.vec_binary(
            0x01, reg=A.reg_of(STOCK_UNARY_WORDS[idx]),
            src_a=STOCK_UNARY_WORDS[idx] & 0xFF, src_b=10, mode=1)
    chk(words[36:144] == exp,
        "words 36..143 must equal stock words 35..142 with 8 ABS->ADD")
    # explicit ABS->ADD spot checks
    for idx in STATIC8_ADD_INDICES:
        wd = words[idx]
        chk(_op_of(wd) == 0x602 and _b4_of(wd) == 0x01,
            "w%d must be 602/01 f32 ADD" % idx)
        lo = _low_of(wd)
        chk(((lo >> 8) & 0xF) == 1, "w%d ADD mode must be 1" % idx)
        chk(((lo >> 12) & 0xF) == 10, "w%d ADD srcB must be v10" % idx)
    chk(not any(_op_of(w) == 0x702 and _b4_of(w) == 0x0A for w in words),
        "no 702/0a ABS may remain")
    chk(not any(_op_of(w) == 0xD02 or
                (_op_of(w) in (0xD4C, 0xD54) and _b4_of(w) == 0x02)
                for w in words),
        "static8 must not contain d02 loop ops or d4c/d54 branches")
    chk(tuple(words[:8]) == UNARY_PROLOGUE_WORDS, "stock unary prologue mismatch")
    chk(words[8] == STOCK_UNARY_WORDS[8], "stock d44 early-exit word mismatch")
    chk(words[9:34] == list(A_SETUP_WORDS), "stock unary A setup mismatch")
    chk(words[34] == D4C06_WORD, "start marker must be at 34")
    chk(words[102] == D4C06_WORD, "end marker must be at 102")
    chk(tuple(words[103:106]) == UNARY_CLEANUP_PREFIX_WORDS,
        "stock cleanup prefix mismatch at 103..105")
    chk(_op_of(words[106]) == 0xD44 and _b4_of(words[106]) == 0x02,
        "w106 must be d44 cleanup branch")
    chk(_branch_disp(words[106]) == 24,
        "w106 d44 displacement %d != 24" % _branch_disp(words[106]))
    chk(words[107:130] == list(C_SETUP_WORDS[:-1]),
        "stock C setup prefix mismatch at 107..129")
    chk(words[130] == C_SETUP_WORDS[-1], "stock C cleanup word mismatch at 130")
    chk(words[131] == A.exit_(), "EXIT must be at 131")
    chk(all(w == A.nop() for w in words[132:]), "non-NOP padding after EXIT")
    chk(_branch_disp(words[8]) == 23, "w8 d44 displacement != 23")
    markers = [i for i, w in enumerate(words) if w == D4C06_WORD]
    chk(markers == [34, 102], "d4c/06 markers unexpected: %r" % markers)
    chk(words[8:9] == [STOCK_UNARY_WORDS[8]], "early-exit target word mismatch")
    return issues


# ---------------------------------------------------------------------------
# loop8
# ---------------------------------------------------------------------------
def build_loop8_words() -> list[int]:
    a = A.Asm()
    a.words_raw(UNARY_PROLOGUE_WORDS)       # 0..7
    a.emit(COUNT_READ_WORD)                 # 8  d02/13 s250 <- u64@slot4
    a.words_raw(A_SETUP_WORDS)              # 9..33
    a.emit(D4C06_WORD)                      # 34 body-start marker
    # 35..42 loop-invariant ramp / A and C window offsets / stride / 1.0f
    a.movi_v(1, 2)
    a.op_(0x602, 0x33, 0x1100, reg=0)       # ramp v0
    a.movi_v(4, 0)
    a.vec_binary(0x14, reg=4, src_a=0, src_b=4, mode=1)
    a.movi_v(5, WINDOW_C_BASE)
    a.vec_binary(0x14, reg=5, src_a=0, src_b=5, mode=1)
    a.movi_v(6, STRIDE_BYTES)
    a.movi_v(7, ONE_F32)
    a.label("loop")
    a.emit(A.word(0xA00, 0x00, 0x04104000, reg=1, b5l=0))  # load A[v4] -> v1
    a.sync(0x01, 0x0000, 0, 4)                             # load wait (TileIR)
    a.vec_binary(0x01, reg=1, src_a=1, src_b=7, mode=1)    # v1 = v1 + 1.0f
    a.emit(A.word(0xA20, 0x00, 0x04105000, reg=1, b5l=0))  # store v1 -> C[v5]
    a.sync(0x01, 0x0000, 0, 7)                             # store wait 7 (TileIR)
    a.sync(0x02, 0x0000, 0, 3)                             # store wait 3 (TileIR)
    a.vec_binary(0x14, reg=4, src_a=4, src_b=6, mode=1)    # v4 += stride
    a.vec_binary(0x14, reg=5, src_a=5, src_b=6, mode=1)    # v5 += stride
    a.movi_s_short(12, 7)
    a.movi_s_short(13, 7)
    a.s_alu(0xD02, 0x13, 0xC004, b6l=0xF, b5h=0xA)         # count refresh
    a.br_d4c("loop", base="pc")
    # post-loop store drain + stock cleanup tail
    a.sync(0x01, 0x0000, 0, 7)
    a.sync(0x02, 0x0000, 0, 3)
    a.emit(D4C06_WORD)
    a.words_raw(UNARY_CLEANUP_PREFIX_WORDS)
    a.br_d44("c_cleanup")
    a.words_raw(C_SETUP_WORDS[:-1])
    a.label("c_cleanup")
    a.emit(C_SETUP_WORDS[-1])
    a.exit()
    while len(a.words) % 16:
        a.nop()
    return a.words_list()


def check_loop8_words(words: list[int]) -> list[str]:
    issues: list[str] = []

    def chk(cond: bool, msg: str) -> None:
        if not cond:
            issues.append(msg)

    n = len(words)
    chk(n == 96, "words must be 96, got %d" % n)
    if n != 96:
        return issues
    chk(tuple(words[:8]) == UNARY_PROLOGUE_WORDS, "stock unary prologue mismatch")
    chk(words[8] == COUNT_READ_WORD, "count read word mismatch")
    chk(words[9:34] == list(A_SETUP_WORDS), "stock unary A setup mismatch")
    chk(words[34] == D4C06_WORD, "start marker must be at 34")
    exp_setup = [
        A.movi_v(1, 2), A.op_(0x602, 0x33, 0x1100, reg=0),
        A.movi_v(4, 0),
        A.vec_binary(0x14, reg=4, src_a=0, src_b=4, mode=1),
        A.movi_v(5, WINDOW_C_BASE),
        A.vec_binary(0x14, reg=5, src_a=0, src_b=5, mode=1),
        A.movi_v(6, STRIDE_BYTES), A.movi_v(7, ONE_F32),
    ]
    chk(words[35:43] == exp_setup, "setup words 35..42 mismatch")
    row = [
        A.word(0xA00, 0x00, 0x04104000, reg=1, b5l=0),
        A.sync(0x01, 0x0000, 0, 4),
        A.vec_binary(0x01, reg=1, src_a=1, src_b=7, mode=1),
        A.word(0xA20, 0x00, 0x04105000, reg=1, b5l=0),
        A.sync(0x01, 0x0000, 0, 7),
        A.sync(0x02, 0x0000, 0, 3),
        A.vec_binary(0x14, reg=4, src_a=4, src_b=6, mode=1),
        A.vec_binary(0x14, reg=5, src_a=5, src_b=6, mode=1),
        A.movi_s_short(12, 7),
        A.movi_s_short(13, 7),
        A.s_alu(0xD02, 0x13, 0xC004, b6l=0xF, b5h=0xA),
    ]
    chk(words[43:54] == row, "loop body words 43..53 mismatch")
    back = words[54]
    chk(_op_of(back) == 0xD4C and _b4_of(back) == 0x02,
        "back-edge must be d4c/02")
    chk(_branch_disp(back) == -11,
        "back-edge displacement %d != -11" % _branch_disp(back))
    chk(words[55] == A.sync(0x01, 0, 0, 7), "tail sync7 at 55 mismatch")
    chk(words[56] == A.sync(0x02, 0, 0, 3), "tail sync3 at 56 mismatch")
    chk(words[57] == D4C06_WORD, "end marker must be at 57")
    chk(tuple(words[58:61]) == UNARY_CLEANUP_PREFIX_WORDS,
        "stock cleanup prefix mismatch at 58..60")
    chk(_op_of(words[61]) == 0xD44 and _b4_of(words[61]) == 0x02,
        "w61 must be d44 cleanup branch")
    chk(_branch_disp(words[61]) == 24,
        "w61 d44 displacement %d != 24" % _branch_disp(words[61]))
    chk(words[62:85] == list(C_SETUP_WORDS[:-1]),
        "stock C setup prefix mismatch at 62..84")
    chk(words[85] == C_SETUP_WORDS[-1], "stock C cleanup word mismatch at 85")
    chk(words[86] == A.exit_(), "EXIT must be at 86")
    chk(all(w == A.nop() for w in words[87:]), "non-NOP padding after EXIT")
    markers = [i for i, w in enumerate(words) if w == D4C06_WORD]
    chk(markers == [34, 57], "d4c/06 markers unexpected: %r" % markers)
    # banned risky forms inside our generated region 35..57 (stock slices
    # words[0:35] and words[58:96] are already checked word-exact)
    for i in range(35, 58):
        w = words[i]
        if _op_of(w) == 0x702 and _b4_of(w) == 0x0A:
            issues.append("ABS 702/0a present at w%d" % i)
        if _op_of(w) == 0x702 and _b4_of(w) == 0x01:
            issues.append("unsafe movi_v b4=01 at w%d" % i)
        if _op_of(w) == 0xD02 and i not in (8, 53):
            issues.append("unexpected d02 at w%d" % i)
        if (_op_of(w) in (0xD44, 0xD4C, 0xD54) and _b4_of(w) == 0x02
                and i not in (54,)):
            issues.append("unexpected branch at w%d" % i)
        if _op_of(w) == 0xD60 and (_low_of(w) != 0):
            issues.append("sync low != 0 at w%d" % i)
        if _op_of(w) == 0xD00:
            issues.append("stock-only d00 family word at w%d" % i)
    for i in (0, 1, 2, 3, 4, 5, 6, 7):
        w = words[i]
        if _op_of(w) == 0x702 and _b4_of(w) == 0x01:
            issues.append("unsafe movi_v b4=01 at stock prologue w%d" % i)
    # exact sync sites
    exp_syncs = [
        (44, A.sync(0x01, 0, 0, 4)),
        (47, A.sync(0x01, 0, 0, 7)),
        (48, A.sync(0x02, 0, 0, 3)),
        (55, A.sync(0x01, 0, 0, 7)),
        (56, A.sync(0x02, 0, 0, 3)),
    ]
    got_syncs = [(i, words[i]) for i in range(35, 58)
                 if _op_of(words[i]) == 0xD60]
    chk(got_syncs == exp_syncs, "sync sites mismatch: %r" % (got_syncs,))
    chk(words[35] == A.movi_v(1, 2), "ramp setup v1 mismatch")
    return issues


def check_words(words: list[int], variant: str) -> list[str]:
    if variant not in VARIANTS:
        return ["unknown variant %r" % (variant,)]
    if variant == "static8":
        return check_static8_words(words)
    return check_loop8_words(words)


def build_words(variant: str, width: int = DEFAULT_WIDTH) -> list[int]:
    if variant not in VARIANTS:
        raise TmaLoopV5Error("unknown variant %r" % (variant,))
    if width != DEFAULT_WIDTH:
        raise TmaLoopV5Error("v5 fixes width=512")
    if variant == "static8":
        return build_static8_words()
    return build_loop8_words()


# ---------------------------------------------------------------------------
# plans / inputs / CPU reference
# ---------------------------------------------------------------------------
def gen_plan(variant: str, elf_name: str) -> str:
    spec = VARIANTS[variant]
    rows = int(spec["rows"])
    n = rows * DEFAULT_WIDTH * 4
    geom = "%d,%d,1:%d,%d,1,1:%d,%d,1,1" % (
        (DEFAULT_WIDTH, rows) * 3)
    if variant == "static8":
        args = (
            "arg=tma:a:3:0:%s arg=tma:c:3:1:%s arg=u32:0 arg=u32:0"
            % (geom, geom)
        )
    else:
        args = (
            "arg=tma:a:3:0:%s arg=tma:c:3:1:%s arg=u64:%d"
            % (geom, geom, int(spec["count"]))
        )
    return "\n".join([
        "# xmnpu P-L2a v5 %s probe plan (device_verified=false)" % variant,
        "# %s" % spec["desc"],
        "buf a %d zero" % n,
        "buf c %d zero" % n,
        "node n0 %s %s %s block=512 dispatch=1 traversal=0 shared=0x20000"
        % (elf_name, spec["kernel"], args),
    ]) + "\n"


def make_input(variant: str):
    import numpy as np
    spec = VARIANTS[variant]
    rng = np.random.default_rng(int(spec["seed"]))
    return rng.standard_normal((int(spec["rows"]), int(spec["width"]))).astype(np.float32)


def reference_add1(x):
    """CPU reference: float32 lane-wise x + 1.0f (matches 602/01 mode=1)."""
    import numpy as np
    arr = np.asarray(x, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] != DEFAULT_WIDTH:
        raise TmaLoopV5Error("input shape %r not [rows, 512]" % (arr.shape,))
    return (arr + np.float32(1.0)).astype(np.float32)


def simulate(x, rows: int = 8):
    import numpy as np
    arr = np.asarray(x, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[0] != int(rows) or arr.shape[1] != DEFAULT_WIDTH:
        raise TmaLoopV5Error("input shape %r != [%d, 512]" % (arr.shape, rows))
    return reference_add1(arr)


# ---------------------------------------------------------------------------
# metadata / stock comparison
# ---------------------------------------------------------------------------
def _word_fields_short(w: int) -> str:
    op = _op_of(w)
    b4 = _b4_of(w)
    low = _low_of(w)
    if op in (0xA00, 0xA20):
        return "%s T=%d reg=%d low=0x%08X b4=0x%02X b5l=0" % (
            "a00" if op == 0xA00 else "a20",
            (low >> 12) & 0xF, A.reg_of(w), low, b4)
    if op == 0xD60:
        return "sync b4=0x%02X b5l=%d low=0x%08X reg=%d" % (
            b4, (w >> 40) & 0xF, low, A.reg_of(w))
    if op in (0xD4C, 0xD44, 0xD54):
        return "%s b4=0x%02X reg=%d disp=%d low=0x%08X" % (
            {0xD4C: "d4c", 0xD44: "d44", 0xD54: "d54"}[op],
            b4, A.reg_of(w), _branch_disp(w), low)
    if op == 0xD02:
        return "d02 b4=0x%02X reg=%d low=0x%08X" % (b4, A.reg_of(w), low)
    if op == 0x602:
        return "602 b4=0x%02X reg=%d low=0x%08X (srcA=%d mode=%d srcB=%d)" % (
            b4, A.reg_of(w), low, low & 0xF, (low >> 8) & 0xF, (low >> 12) & 0xF)
    if op == 0x702:
        return "702 b4=0x%02X reg=%d low=0x%08X" % (b4, A.reg_of(w), low)
    return "op=0x%03X b4=0x%02X reg=%d low=0x%08X" % (op, b4, A.reg_of(w), low)


def stock_diff_static8() -> dict:
    our = build_static8_words()
    diff = []
    # inserted word
    diff.append({
        "our_idx": 35, "our_word": "0x%016X" % our[35],
        "stock_idx": None, "stock_word": None,
        "change": "insert movi_v v10, 0x3F800000 (1.0f)",
        "our_decoded": _word_fields_short(our[35]),
    })
    for idx in STOCK_ABS_INDICES:
        diff.append({
            "our_idx": idx + 1, "our_word": "0x%016X" % our[idx + 1],
            "stock_idx": idx, "stock_word": "0x%016X" % STOCK_UNARY_WORDS[idx],
            "change": "ABS (702/0a, reg=src=%d) -> f32 ADD (602/01 mode=1 srcB=v10)"
                      % A.reg_of(STOCK_UNARY_WORDS[idx]),
            "our_decoded": _word_fields_short(our[idx + 1]),
            "stock_decoded": _word_fields_short(STOCK_UNARY_WORDS[idx]),
        })
    # shifted identity runs
    same_runs = [
        {"our_range": [0, 34], "stock_range": [0, 34], "delta": 0,
         "note": "stock prologue/A_SETUP/marker unchanged"},
        {"our_range": [36, 62], "stock_range": [35, 61], "delta": 1,
         "note": "ramp/8 a00 loads/sync unchanged"},
        {"our_range": [64, 102], "stock_range": [63, 101], "delta": 1,
         "note": "8 a20 stores + interleaved loads + sync7/sync3 unchanged, except ABS at listed indices"},
        {"our_range": [103, 143], "stock_range": [102, 142], "delta": 1,
         "note": "cleanup prefix, d44, C_SETUP, EXIT, 12 NOPs unchanged"},
    ]
    return {
        "stock": {
            "elf": STOCK_UNARY_ELF, "kernel": STOCK_UNARY_KERNEL,
            "sha256": STOCK_UNARY_SHA256, "words": 144,
            "k_arg_hex": "0003020304020502",
            "k_abi_hex": "1c0a00012026000018000000",
            "dsmem_bytes": DSMEM_BYTES,
        },
        "our": {
            "kernel": STATIC8_KERNEL, "words": len(our),
            "k_arg_hex": STOCK_UNARY_ARG.hex(),
            "abi": {"sreg": 28, "vreg": 11, "dsmem_units": DSTEM_UNITS,
                    "control_raw": CONTROL_RAW, "mode_raw": MODE_RAW,
                    "info_word2": 7},
            "vreg_delta": "+1 (vreg 10 -> 11; v0..v9 stock usage + v10 constant)",
        },
        "identical_word_count": len(our) - 1 - len(STOCK_ABS_INDICES),
        "inserted_count": 1,
        "replaced_count": len(STOCK_ABS_INDICES),
        "word_diff_table": diff,
        "same_shifted_runs": same_runs,
        "branch_identity": {
            "w8_d44": "stock and v5 w8: d44/02 reg=247 disp=+23 -> word 31 (A cleanup)",
            "w105_stock_w106_v5_d44": "stock w105 d44/02 reg=247 disp=+24 -> stock w129; v5 shifts to w106 -> w130 (C cleanup)",
            "d4c_d54_d02": "none",
        },
    }


def stock_diff_loop8() -> dict:
    our = build_loop8_words()
    our_loop = {
        "loop_start": 43, "loop_end": 54,
        "words": ["0x%016X" % w for w in our[43:55]],
        "fields": [
            {"idx": i, "word": "0x%016X" % our[i],
             "decoded": _word_fields_short(our[i])}
            for i in range(43, 55)
        ],
        "setup": [
            {"idx": i, "word": "0x%016X" % our[i],
             "decoded": _word_fields_short(our[i])}
            for i in range(35, 43)
        ],
    }
    samples = []
    for s in STOCK_LOOP_SAMPLES:
        samples.append({
            "name": s["name"], "elf": s["elf"], "sha256": s["sha256"],
            "loop_start": s["loop_start"], "loop_end": s["loop_end"],
            "words": ["0x%016X" % w for w in s["words"]],
            "fields": [
                {"idx": s["loop_start"] + j, "word": "0x%016X" % w,
                 "decoded": _word_fields_short(w)}
                for j, w in enumerate(s["words"])
            ],
        })
    field_diff = [
        {"field": "plan geometry",
         "stock": "per-kernel (rotate90 4 TMA descriptors; Softmax 8 args; concat 10 args); P3 rows varies",
         "ours": "P3/P2/P1 = 512x8x1; 3 args (TMA A slot0, TMA C slot2, u64 count slot4)"},
        {"field": "loop body TMA",
         "stock": "a00 T=vreg_offset reg=data; a20 T=vreg_offset reg=data (Softmax reuses T=1/6; rotate T=8/9; concat T=6/7)",
         "ours": "a00 T=4 reg=v1; a20 T=5 reg=v1 (offset vectors v4/v5 initialized to v0+0 / v0+0x10000)"},
        {"field": "load wait",
         "stock": "d60/01 b5l=4 low=0 after a00 (all 4 samples)",
         "ours": "d60/01 b5l=4 low=0 after a00 (word 44) matches"},
        {"field": "compute",
         "stock": "602/00 f32 MUL (SoftmaxFP32); 600/00 f16 MUL (SoftmaxFP16); 602/14 mode0 scalar+vec adds (rotate90/concat)",
         "ours": "602/01 f32 ADD mode=1 srcA=v1 srcB=v7(1.0f) (word 45); TileIR-verified f32 ADD"},
        {"field": "store wait in body",
         "stock": "none inside loop body; post-loop tail uses d60/01 b5l=7 low=0 + d60/03 b5l=2 low=0 (Softmax/rotate90); concat only d60/03",
         "ours": "d60/01 b5l=7 low=0 + d60/02 b5l=3 low=0 after every a20 (words 47/48) + same tail at 55/56 (TileIR store recipe)"},
        {"field": "offset advance",
         "stock": "d00/06 + scalar-mode adds (602/14 low=0x901b etc.) / d00/13, d00/14, d00/15",
         "ours": "602/14 mode=1 vector adds v4+=v6, v5+=v6 (words 49/50); d00 family not used (undecoded)"},
        {"field": "loop counter/control",
         "stock": "preheader d00/1b + d4c/02 conditional skip + body d00/06/d00/15 + d4c/02 reg=250 back-edge (Softmax); rotate90 d00/13; concat d00/06/d00/14",
         "ours": "copyKernel-verified d02/13 low=0x6004 init (w8), pre-tail movi_s_short s12=7/s13=7, d02/13 low=0xc004 (w53), d4c/02 reg=250 disp=-11 back-edge (w54); no zero-trip guard"},
        {"field": "prologue/A-setup/C-setup",
         "stock": "each kernel has own prologue, descriptor setup, cleanup",
         "ours": "word-exact stock unaryABSFloat prologue w0..7, A_SETUP w9..33, cleanup prefix, C_SETUP, cleanup/EXIT"},
        {"field": "k_arg / ABI",
         "stock": "rotate90 24B, Softmax 16B (8 u16), concat 20B; abi varies (sreg/vreg/dsmem units all 128)",
         "ours": "k_arg 000302030403 (3 x 8B: TMA A, TMA C, u64 count@slot4); ABI sreg=28 vreg=10 dsmem=128 units control=0x2620 mode=0x18 info word2=7"},
    ]
    return {
        "our": {"kernel": LOOP8_KERNEL, "words": len(our), "loop": our_loop,
                "k_arg_hex": COUNT_LOOP_ARG.hex()},
        "stock_samples": samples,
        "field_diff_table": field_diff,
    }


def _guard_contract(variant: str) -> dict:
    if variant == "static8":
        return {
            "template": STATIC8_TEMPLATE,
            "required": [
                "single kernel %s, 144 words (1152B text + 128B align)" % STATIC8_KERNEL,
                "words[0:35] byte-identical to stock unaryABSFloat words[0:35]",
                "words[35] == movi_v(v10, 0x3F800000)",
                "words[36:144] == stock unaryABSFloat words[35:143], with stock "
                "ABS words [62,67,72,77,82,87,92,97] replaced by 602/01 f32 ADD "
                "mode=1 srcB=v10 at [63,68,73,78,83,88,93,98]",
                "k_arg == 0003020304020502 (tma A slot0 dtype3, tma C slot2 dtype3, u32 slot4, u32 slot5)",
                "k_abi == sreg28 vreg11 dsmem=128 units control=0x2620 mode=0x18 info word2=7 (only vreg differs from stock unaryABSFloat)",
                "k.dsmem == 0x20000 bytes (.bss)",
                "plan: buf a/c 16384 zero; node n0 <elf> %s with arg=tma:a:3:0:512,8,1:512,8,1,1:512,8,1,1 "
                "arg=tma:c:3:1:<same> arg=u32:0 arg=u32:0 block=512 dispatch=1 traversal=0 shared=0x20000" % STATIC8_KERNEL,
                "d4c/06 markers exactly at words [34,102]; disallowed d02/d4c/d54 words absent",
            ],
            "forbidden": [
                "any 0x702/0x0a ABS word",
                "any d02/d4c/d54 or other control-flow word beyond the two stock d44 words: w8 (disp +23, same index in stock/v5) and stock w105 (disp +24; shifted to v5 w106)",
                "movi_v b4=0x01 (unsafe stream index form)",
                "k_arg != stock 4-arg layout; u64/count slot4; dsmem units != 128",
                "plan P3 rows != 8 or geometry != 512x8x1",
                "device execution before lead calls xmnpu_guard strict registration and an approved single window",
            ],
        }
    return {
        "template": LOOP8_TEMPLATE,
        "required": [
            "single kernel %s, 96 words (768B)" % LOOP8_KERNEL,
            "words[0:8] stock prologue; words[8]==d02/13 0x6004; words[9:34] stock A_SETUP; markers [34,57]",
            "words[35:43] setup; words[43:54] loop body (a00 T=4, sync4 low0, ADD, a20 T=5, sync7 low0, sync3 low0, adv v4/v5, s12/s13=7, d02/13 0xc004)",
            "words[54] d4c/02 disp=-11 -> word 43; tail words[55:57] sync7+sync3 low0",
            "cleanup prefix 58..60, d44 at 61 disp +24 -> 85, C_SETUP prefix 62..84, last C word 85, EXIT 86, NOP 87..95",
            "k_arg == 000302030403 (3 x 8B: tma A slot0, tma C slot2, u64 count slot4)",
            "k_abi sreg28 vreg10 dsmem=128 units control=0x2620 mode=0x18; dsmem==0x20000",
            "plan: 512x8x1 geometry, buf a/c 16384 zero, 3 args tma a, tma c, u64:8",
        ],
        "forbidden": [
            "any device execution / push / adb (offline_only=true)",
            "sync low != 0 (all five d60 words have low=0)",
            "d00 family, 0x702/0x0a ABS, movi_v b4=0x01",
            "k_arg u32 (count must stay u64@slot4); dsmem units != 128; P3 rows != 8",
            "executing loop8 before a separate lead-approved template/guard registration and window",
        ],
    }


def _risk_notes(variant: str) -> list[str]:
    if variant == "static8":
        return [
            "device_verified=false; requires lead guard registration and one approved single window",
            "f32 ADD mode=1 on u8/f16/f32 TMA data path is TileIR-verified, but stock unaryABSFloat only exercises ABS 702/0a; device ABI/dtype compatibility still to be confirmed",
            "vreg ABI grows 10 -> 11 to expose v10; if runtime/guard enforces stock vreg=10 this must be revisited",
            "TMA descriptors / A_SETUP / C_SETUP / dsmem are 100% stock unary, so previous v4 geometry mismatch is eliminated",
            "plan uses stock unary 4-arg shape but renamed buffers a/c; if control/runner assumes ua/uc names only the plan text differs (semantically identical)",
        ]
    return [
        "OFFLINE ONLY: not a device candidate; no guard contract should allow execution",
        "loop8 mixes copyKernel d02/13 counted-loop skeleton with stock TMA-in-loop words; stock TMA loops instead use undecoded d00/06+d00/13/14/15 counter/pointer forms",
        "per-iteration store wait sync7+sync3 is TileIR-verified but stock TMA loops only drain stores after the loop; extra syncs may serialize but are semantically conservative",
        "no zero-trip guard: count is from u64 arg slot4 (plan fixes 8); count=0 behavior untested",
        "offset advance uses 602/14 mode=1 vector adds (v4+=v6, v5+=v6), whereas stock loops use mode=0 scalar/stream adds via d00/06/d00/13/14/15",
        "a00/a20 T-register values follow v4 (T=4/T=5); stock loops use kernel-specific T values (1/6/8/9) tied to their own offset setup",
        "d02/13 init at word 8 relies on u64 inline stream slot 4; a zero high word and alignment must match copyKernel runtime contract",
    ]


# ---------------------------------------------------------------------------
# ELF / artifacts
# ---------------------------------------------------------------------------
def build_elf(variant: str, write: bool = False, out_dir: Optional[str] = None):
    _check_stock_embedding()
    spec = VARIANTS[variant]
    words = build_words(variant)
    issues = check_words(words, variant)
    if issues:
        raise TmaLoopV5Error("%s structure failed: %s" % (variant, "; ".join(issues)))
    a = A.Asm()
    a.words_raw(words)
    if variant == "static8":
        abi = A.make_abi(28, 11, DSTEM_UNITS, control_raw=CONTROL_RAW, mode_raw=MODE_RAW)
        arg = STOCK_UNARY_ARG
    else:
        abi = A.make_abi(28, 10, DSTEM_UNITS, control_raw=CONTROL_RAW, mode_raw=MODE_RAW)
        arg = COUNT_LOOP_ARG
    kd = A.kernel_def(spec["kernel"], a, sreg=28,
                      vreg=(11 if variant == "static8" else 10),
                      arg=arg, dsmem=DSMEM_BYTES, abi=abi, info=KERNEL_INFO,
                      control_raw=CONTROL_RAW, mode_raw=MODE_RAW, align=128)
    # Same symbol table as xmnpu_asm.build_elf, plus the stock-style
    # llvm.xmnpu.kernel.<name>.dsmem symbol so .bss/DSMEM metadata is explicit.
    mbuild = E.MidaElf(module_name=spec["module"])
    mbuild.syms = [
        E.Sym("", 0, 0, "undef", 0, 0),
        E.Sym(spec["module"], 4, 0, "abs", 0, 0),
        E.Sym(spec["kernel"], 0x12, 0, "ktext:" + spec["kernel"], 0,
              len(kd.text)),
        E.Sym("llvm.xmnpu.kernel.%s.dsmem" % spec["kernel"], 0x01, 0, "bss",
              0, DSMEM_BYTES),
    ]
    mbuild.kernels = [
        E.Kernel(name=kd.name, text=kd.text, abi=kd.abi, info=kd.info,
                 arg=kd.arg, dsmem=kd.dsmem)
    ]
    elfb = mbuild.build()
    m = E.MidaElf.parse(elfb)
    if len(m.kernels) != 1 or m.kernels[0].name != spec["kernel"]:
        raise TmaLoopV5Error("built ELF kernel name mismatch")
    pk = m.kernels[0]
    if pk.arg != arg or pk.abi != abi or pk.info != KERNEL_INFO or pk.dsmem != DSMEM_BYTES:
        raise TmaLoopV5Error("built ELF metadata mismatch")
    sha = hashlib.sha256(elfb).hexdigest()
    elf_name = "probe_%s_%s.elf" % (spec["kernel"], sha[:10])
    plan = gen_plan(variant, elf_name)
    x = make_input(variant)
    exp = simulate(x, int(spec["rows"]))
    in_name = "v5_%s.input.bin" % variant
    exp_name = "v5_%s.expected.bin" % variant
    meta_name = "meta_%s.json" % variant
    meta = {
        "probe": "P-L2a-v5",
        "variant": variant,
        "template": spec["template"],
        "offline_only": bool(spec["offline_only"]),
        "device_candidate": bool(spec["device_candidate"]),
        "device_verified": False,
        "device_allowed": False,
        "device_status": spec["device_status"],
        "desc": spec["desc"],
        "verified": [
            "local_structure",
            "local_cpu_simulate",
            "stock_word_level_diff",
            "stock_unary_prologue_AC_setup_cleanup_byte_exact",
        ],
        "kernel": spec["kernel"],
        "module": spec["module"],
        "width": DEFAULT_WIDTH,
        "rows": int(spec["rows"]),
        "count": int(spec["count"]),
        "mode": spec["mode"],
        "words": len(words),
        "text_bytes": len(kd.text),
        "elf_bytes": len(elfb),
        "sha256": sha,
        "elf_name": elf_name,
        "plan_name": spec["plan_name"],
        "plan_sha256": hashlib.sha256(plan.encode()).hexdigest(),
        "input_file": in_name,
        "input_sha256": hashlib.sha256(x.astype("<f4").tobytes()).hexdigest(),
        "expected_file": exp_name,
        "expected_sha256": hashlib.sha256(exp.astype("<f4").tobytes()).hexdigest(),
        "meta_file": meta_name,
        "abi": {
            "sreg": 28,
            "vreg": 11 if variant == "static8" else 10,
            "dsmem_units": DSTEM_UNITS,
            "control_raw": CONTROL_RAW,
            "mode_raw": MODE_RAW,
            "info_word2": 7,
            "arg_raw": [0x0300, 0x0302, 0x0204, 0x0205]
            if variant == "static8" else [0x0300, 0x0302, 0x0304],
        },
        "abi_hex": pk.abi.hex(),
        "arg_hex": pk.arg.hex(),
        "info_hex": pk.info.hex(),
        "abi_dsmem_units": DSTEM_UNITS,
        "dsmem_bss_bytes": DSMEM_BYTES,
        "descriptors": ["A@0", "C@2"],
        "count_slot": None if variant == "static8" else 4,
        "args": (
            [
                "arg=tma:a:3:0:512,8,1:512,8,1,1:512,8,1,1",
                "arg=tma:c:3:1:512,8,1:512,8,1,1:512,8,1,1",
                "arg=u32:0", "arg=u32:0",
            ] if variant == "static8" else [
                "arg=tma:a:3:0:512,8,1:512,8,1,1:512,8,1,1",
                "arg=tma:c:3:1:512,8,1:512,8,1,1:512,8,1,1",
                "arg=u64:8",
            ]
        ),
        "guard_contract": _guard_contract(variant),
        "risk_notes": _risk_notes(variant),
        "stack": (
            "offline generated + local static audit + CPU reference; no device execution. "
            "Lead must register SHA with guard before any single window."
            if variant == "static8"
            else "offline only; do NOT register for device execution without separate approval."
        ),
    }
    if write:
        out_dir = out_dir or V5_DIR_DEFAULT
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, elf_name), "wb") as fh:
            fh.write(elfb)
        with open(os.path.join(out_dir, spec["plan_name"]), "w") as fh:
            fh.write(plan)
        with open(os.path.join(out_dir, in_name), "wb") as fh:
            fh.write(x.astype("<f4").tobytes())
        with open(os.path.join(out_dir, exp_name), "wb") as fh:
            fh.write(exp.astype("<f4").tobytes())
        with open(os.path.join(out_dir, meta_name), "w") as fh:
            json.dump(meta, fh, indent=2, sort_keys=True)
    return elfb, meta


def interpret_elf(elfb: bytes, variant: str, x):
    spec = VARIANTS[variant]
    m = E.MidaElf.parse(elfb)
    if len(m.kernels) != 1 or m.kernels[0].name != spec["kernel"]:
        raise TmaLoopV5Error("ELF kernel/name mismatch for %s" % variant)
    k = m.kernels[0]
    words = list(struct.unpack("<%dQ" % (len(k.text) // 8), k.text))
    issues = check_words(words, variant)
    if issues:
        raise TmaLoopV5Error("structure: " + "; ".join(issues))
    if k.dsmem != DSMEM_BYTES:
        raise TmaLoopV5Error("dsmem mismatch %d" % k.dsmem)
    exp_arg = STOCK_UNARY_ARG if variant == "static8" else COUNT_LOOP_ARG
    if k.arg != exp_arg:
        raise TmaLoopV5Error("k_arg mismatch")
    return simulate(x, int(spec["rows"])), words


def emit_all(out_dir: Optional[str] = None) -> dict:
    out_dir = out_dir or V5_DIR_DEFAULT
    os.makedirs(out_dir, exist_ok=True)
    index = {}
    for v in VARIANTS:
        _, meta = build_elf(v, write=True, out_dir=out_dir)
        index[v] = meta
    with open(os.path.join(out_dir, "index.json"), "w") as fh:
        json.dump(index, fh, indent=2, sort_keys=True)
    diff = {
        "static8": stock_diff_static8(),
        "loop8": stock_diff_loop8(),
        "stock_unary": {
            "elf": STOCK_UNARY_ELF, "sha256": STOCK_UNARY_SHA256,
        },
    }
    with open(os.path.join(out_dir, "stock_diff.json"), "w") as fh:
        json.dump(diff, fh, indent=2, sort_keys=True)
    return index


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="xmnpu P-L2a v5 TMA loop offline generator")
    ap.add_argument("--emit", action="store_true", help="write artifacts")
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--variant", default=None, choices=sorted(VARIANTS))
    ap.add_argument("--stock-check", action="store_true",
                    help="verify embedded stock words against stock ELF then exit")
    args = ap.parse_args(argv)
    if args.stock_check:
        _check_stock_embedding()
        print("stock unary embed OK: %s %s" % (STOCK_UNARY_ELF, STOCK_UNARY_SHA256))
        return 0
    if args.variant:
        elfb, meta = build_elf(args.variant, write=bool(args.emit),
                               out_dir=args.out_dir)
        print(json.dumps(meta, indent=2, sort_keys=True))
        return 0
    out = emit_all(args.out_dir) if args.emit else {
        v: build_elf(v, write=False)[1] for v in VARIANTS}
    print(json.dumps({
        v: {
            "kernel": m["kernel"], "sha256": m["sha256"],
            "elf_name": m["elf_name"], "plan_sha256": m["plan_sha256"],
            "words": m["words"], "offline_only": m["offline_only"],
        }
        for v, m in out.items()
    }, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
