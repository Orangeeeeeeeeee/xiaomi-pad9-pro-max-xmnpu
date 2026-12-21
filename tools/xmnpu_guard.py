#!/usr/bin/env python3
"""xmnpu_guard.py -- host-only static verifier for xmnpu .mida ELF + graph plans.

Purpose
-------
P0-GUARD (roadmap P0.5): catch unsafe kernels/graphs *before* anything is
pushed to the Xiaomi Pad 9 Pro Max (Xring O3 / yingtian NPU).  No device,
no adb, no library beyond the Python standard library.

Two entry points (Python API):

    validate_elf(path, strict=True, waiver=True) -> Report
    validate_plan(path, strict=True, waiver=True, elf_root=None) -> Report

Both return a :class:`Report` with graded findings ERROR / WARN / INFO.
``strict=True`` is the default: unverified ISA modes / control flow / sync /
TMA / ABI policy findings are ERROR and the CLI exits non-zero.  In
``strict=False`` ("--lax") the same policy findings are WARN; hard hazards
(truncated ELF, out-of-range branch, fall-off, slot overlap, runner-fatal
plan parse errors, ...) stay ERROR.

Policy + evidence live in ``notes/xmnpu-guard.md``; open ISA/ABI/loader gaps
live in ``notes/xmnpu-isa-gaps.md``.  A baseline exemption mechanism pins the
currently existing artifacts by SHA-256 (see ``notes/xmnpu-guard.md Sec.3``):
only a byte-identical known-good stock file has its policy ERRORs downgraded
to waived WARNs.  Any edit changes the digest and removes the exemption.

Usage
-----
    tools/mlvenv/bin/python tools/xmnpu_guard.py elf  FILE.elf [...]
    tools/mlvenv/bin/python tools/xmnpu_guard.py plan FILE.plan [...]
    tools/mlvenv/bin/python tools/xmnpu_guard.py scan [DIR_OR_FILE ...]
    # --lax --no-waiver --json --summary --show-info --elf-root DIR
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import struct
import sys
import time
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

try:
    import xmnpu_conv_geometry as conv_geometry
except ImportError:  # direct script execution / unusual import path
    _GUARD_DIR = os.path.dirname(os.path.abspath(__file__))
    if _GUARD_DIR not in sys.path:
        sys.path.insert(0, _GUARD_DIR)
    import xmnpu_conv_geometry as conv_geometry

VERSION = "1.0"
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

EM_XRING = 0x120
SHT_NOBITS = 8
SHT_PROGBITS = 1
SHT_K_ABI = 0x70000030
SHT_K_INFO = 0x70000031
SHT_K_ARG = 0x70000032

NOP_WORD = 0xD400000000000000
EXIT_WORD = 0xD400000100000000
TEXT_ALIGN = 128
PAGE_ALIGN = 4096

# ---------------------------------------------------------------------------
# Evidence tables (all values derived from the artifacts/ corpus; see notes)
# ---------------------------------------------------------------------------

# Observed (op, b4) pairs across all 3671 kernels of the 225 valid .mida ELFs
# (artifacts/**/*.elf; see notes/xmnpu-isa-gaps.md and notes/xmnpu-guard.md).
# A new (op,b4) pair not listed here is an unverified encoding -> ISA policy.
KNOWN_OP_B4: Dict[int, Tuple[int, ...]] = {
    0x400: (0x0, 0x1, 0x5),
    0x402: (0x0, 0x1, 0x5),
    0x404: (0x0, 0x1),
    0x442: (0x0, 0x1),
    0x460: (0x0,),
    0x482: (0x0,),
    0x4c2: (0x0, 0x1),
    0x502: (0x0,),
    0x512: (0x0,),
    0x522: (0x0,),
    0x524: (0x0,),
    0x526: (0x0,),
    0x532: (0x0,),
    0x600: (0x0, 0x1, 0x2, 0x3, 0x4, 0x6, 0x7, 0x9, 0x14, 0x1a, 0x24, 0x25, 0x26, 0x27, 0x30, 0x31, 0x33),
    0x602: (0x0, 0x1, 0x2, 0x3, 0x4, 0x5, 0x6, 0x7, 0x8, 0x9, 0xa, 0xc, 0xe, 0x10, 0x11, 0x12, 0x14, 0x15, 0x16, 0x18, 0x1a, 0x1c, 0x1d, 0x1e, 0x1f, 0x20, 0x22, 0x23, 0x24, 0x25, 0x26, 0x27, 0x28, 0x2a, 0x2b, 0x2c, 0x2d, 0x30, 0x31, 0x32, 0x33, 0x34, 0x35),
    0x604: (0x0, 0x1, 0x2, 0x3),
    0x606: (0x20, 0x24, 0x25, 0x26, 0x27),
    0x700: (0xa, 0xb, 0xc, 0xd, 0xe, 0x10, 0x11, 0x12, 0x14, 0x16, 0x17, 0x18, 0x1a, 0x1b),
    0x702: (0x1, 0x2, 0x4, 0x5, 0x9, 0xa, 0xb, 0xc, 0xd, 0xe, 0x11, 0x12, 0x13, 0x14, 0x15, 0x16, 0x17, 0x18, 0x19, 0x1a, 0x1b),
    0x704: (0x1a, 0x1b),
    0x740: (0xa,),
    0x742: (0x2,),
    0x744: (0x0, 0x1, 0x8, 0x9, 0xa, 0xb, 0xc),
    0x750: (0x0, 0xa),
    0x754: (0x0, 0x2, 0x8, 0xc),
    0x756: (0x1, 0x2, 0xc),
    0x758: (0x0, 0x1, 0x2, 0x8, 0x9, 0xa, 0xb),
    0x800: (0x0, 0x8, 0x10, 0x20, 0x30, 0x40, 0x50, 0x60),
    0x820: (0x0, 0x8, 0x30, 0x50),
    0xa00: (0x0, 0x10, 0x20, 0x30, 0x50),
    0xa10: (0x0, 0x10, 0x20),
    0xa20: (0x0, 0x10, 0x30, 0x50),
    0xa30: (0x0, 0x10, 0x20),
    0xc00: (0x0, 0x10, 0x20, 0x30, 0x40, 0x50),
    0xd00: (0x0, 0x2, 0x4, 0x6, 0x7, 0xc, 0xd, 0xf, 0x10, 0x11, 0x12, 0x13, 0x14, 0x15, 0x16, 0x17, 0x1a, 0x1b, 0x20, 0x21, 0x22, 0x23, 0x24, 0x25, 0x26, 0x27, 0x29),
    0xd02: (0x6, 0x7, 0x11, 0x13, 0x14, 0x20, 0x21, 0x23, 0x24),
    0xd20: (0x0, 0x1, 0x2, 0x6),
    0xd22: (0x0,),
    0xd30: (0x4, 0x6),
    0xd32: (0x5, 0x7),
    0xd34: (0x0,),
    0xd36: (0x1,),
    0xd40: (0x0, 0x1),
    0xd44: (0x2, 0x4),
    0xd4c: (0x2, 0x6),
    0xd54: (0x2,),
    0xd60: (0x0, 0x1, 0x2),
    0xe00: (0x0, 0x1),
    0xe40: (0x0, 0x1, 0x3),
    0xe41: (0x0,),
    0xe42: (0x0, 0x1, 0x3),
    0xf00: (0x0,),
    0xf10: (0x0,),
    0xf20: (0x0,),
    0xf30: (0x0,),
}
KNOWN_OPS = frozenset(KNOWN_OP_B4)

# .k_abi w1 (control) values observed in the baseline corpus (30 values).
# The exact bit semantics of these bits are not all decoded (notes/xmnpu-isa-*),
# so only observed values are accepted without a policy finding.
KNOWN_ABI_CONTROL = frozenset({
    0x10,
    0x420,
    0x430,
    0x2210,
    0x2220,
    0x2240,
    0x2610,
    0x2620,
    0x2630,
    0x2640,
    0x2a10,
    0x2e10,
    0x2e20,
    0x2e30,
    0x2e40,
    0x3e10,
    0x3e20,
    0x3e30,
    0x3e40,
    0x3e50,
    0x6220,
    0x6610,
    0x6630,
    0x6640,
    0x6a10,
    0x6e10,
    0x6e20,
    0x6e40,
    0x7a10,
    0x7e10,
})

# .k_abi w2 (mode/raw).  The loader rewrites it to (w2 & 0xfff807ff)|0x3f800
# before use, but only 0x18 = 24 is observed in stock ELFs.  Any other value
# is an unverified mode encoding (notes/xmnpu-loader.md; gaps table).
KNOWN_MODE_RAW = frozenset({0x18})

# .k_info w1 (GridDimEnable) observed values.
KNOWN_GRIDDIM = frozenset({0x0, 0x1, 0x2, 0x3, 0x7})

# .k_info w2 (CacheInfo) observed values; the 0x400 bit is the L2/bypass
# related field, other bits are not decoded.
KNOWN_CACHEINFO = frozenset({0x0, 0x6, 0x7, 0x404, 0x406, 0x407})

# Sync/barrier: only d60/01 with reg=0, low=0, b5l=1 is documented as the
# required verified barrier form (copyKernel 0x90; notes/xmnpu-isa-vmem-alu.md).
VERIFIED_SYNC = frozenset({(0xD60, 0x01, 0, 0, 1)})  # (op, b4, reg, low, b5l)

# Observed d60 sync/barrier variants in artifacts/**/*.elf (3701 kernels,
# 73982 d60 words; full evidence in artifacts/xmnpu/isa_ctrl/corpus_ctrl_sync.json
# and notes/xmnpu-isa-ctrl-sync.md).  Key = (b4, b5l); every observed variant
# has reg=0.  ``lows`` is the exact set of observed low32 payload values.
# Anything outside this table (or with reg!=0 / low outside ``lows``) is an
# unobserved variant -> ISA_SYNC_UNKNOWN_VARIANT (policy), never verified.
SYNC_VARIANT_TABLE: Dict[Tuple[int, int], Dict[str, Any]] = {
    (0x00, 0x03): {"lows": frozenset({0x0}), "observed": 4405},
    (0x00, 0x08): {"lows": frozenset({0x0}), "observed": 108},
    (0x00, 0x0F): {"lows": frozenset({0x0}), "observed": 22},
    (0x01, 0x01): {"lows": frozenset(
        {0, 1, 2, 3, 8, 9, 10, 11, 12, 13, 14, 15}), "observed": 21070},
    (0x01, 0x04): {"lows": frozenset(
        [0x0] + [i * 0x1000 for i in range(1, 16)] + [0x11000]),
        "observed": 13638},
    (0x01, 0x05): {"lows": frozenset({0x0}), "observed": 8},
    (0x01, 0x07): {"lows": frozenset({0x0}), "observed": 8452},
    (0x01, 0x0F): {"lows": frozenset({0x0}), "observed": 532},
    (0x02, 0x01): {"lows": frozenset(range(16)), "observed": 16812},
    (0x02, 0x03): {"lows": frozenset({0x0}), "observed": 8935},
}

# Control-form semantics derived from corpus layout + device probes
# (notes/xmnpu-isa-ctrl-sync.md; notes/xmnpu-isa-vmem-alu.md §4.1):
#   d44/02, d4c/02 : conditional, PC-relative, target = idx + s20(low), unit 8B
#   d54/02         : unconditional (still ISA_CTRL_UNCONFIRMED policy), same base
#   d44/04, d4c/06 : unverified control markers, NOT branches; zero/negative
#                    displacement semantics; guard models both as fallthrough.
# No hardware delay slot is assumed: 57 d4c/02 + 10 d54/02 are immediately
# followed by EXIT and 14 d54/02 are the final raw word (no word in a slot);
# a delay slot would change reachability/termination, so it stays an explicit
# assumption until a device probe confirms it.
CTRL_FORM_SEMANTICS: Dict[Tuple[int, int], Dict[str, Any]] = {
    (0xD44, 0x02): {
        "kind": "conditional_branch", "branch": True, "pc_relative": True,
        "regs": frozenset({0xF7}), "b5l": 0x0F, "delay_slot": False},
    (0xD4C, 0x02): {
        "kind": "conditional_branch", "branch": True, "pc_relative": True,
        "regs": frozenset({0xF6, 0xF7, 0xFA}), "b5l": 0x0F,
        "delay_slot": False},
    (0xD54, 0x02): {
        "kind": "unconditional_branch", "branch": True, "pc_relative": True,
        "regs": frozenset({0x00}), "b5l": 0x0F, "delay_slot": False},
    (0xD44, 0x04): {
        "kind": "control_marker", "branch": False, "pc_relative": False,
        "regs": frozenset({0x64}), "b5l": 0x00, "delay_slot": False},
    (0xD4C, 0x06): {
        "kind": "control_marker", "branch": False, "pc_relative": False,
        "regs": frozenset({0x00}), "b5l": 0x0F, "delay_slot": False,
        "exact_word": 0xD4C00F0600000000},
}
BRANCH_IMM_BITS = 20
BRANCH_UNIT_BYTES = 8

_SYNC_BEFORE_D4C06 = frozenset({
    0xD600070100000000,                  # d60/01 reg=0 low=0 b5l=7
    0xD600030200000000,                  # d60/02 reg=0 low=0 b5l=3
})
_SYNC_D44_04_PREV = (
    0xD6000F0100000000,                  # d60/01 reg=0 low=0 b5l=15
    0xD600030200000000,                  # d60/02 reg=0 low=0 b5l=3
)

# VMEM load/store element encodings verified in notes/xmnpu-isa-vmem-alu.md:
#   b4=0x30,b3=1 -> u8 (1B); b4=0x50,b3=2 -> f16 (2B); b4=0x00,b3=4 -> f32 (4B)
# where b3 = low[31:24].  Everything else in the corpus is unverified here.
VERIFIED_VMEM = frozenset({
    (0x30, 0x01),
    (0x50, 0x02),
    (0x00, 0x04),
})

# Control flow policy.  PC-relative branch base is taken from the newest
# evidence (notes/xmnpu-isa-vmem-alu.md Sec.0/4.1: d44/d4c/d54 = PC + imm*8,
# 20-bit signed imm = low & 0xfffff).  See notes/xmnpu-isa-gaps.md G-01/G-02:
# the older draft / tools/xmnpu_isa.py use next-PC for d44/d54 and must not
# be trusted without re-verification.  d54/2 is treated as an unconditional
# jump (PC base) for CFG soundness but flagged as unconfirmed per task-37.
COND_BRANCH = frozenset({(0xD44, 0x02), (0xD4C, 0x02)})
UNCOND_BRANCH = frozenset({(0xD54, 0x02)})
BRANCH_OPS = frozenset({0xD44, 0xD4C, 0xD54})
EXIT_OP_B4 = (0xD40, 0x01)
NOP_OP_B4 = (0xD40, 0x00)
SYNC_OP = 0xD60
VMEM_OPS = frozenset({0x800, 0x820})

# Plan-side TMA fields (notes/xmnpu-tma.md; artifacts corpus):
TMA_KNOWN_FMT = frozenset({1, 2, 3})
TMA_MAX_GID = 0xFFFF
TMA_P3_STRIDES = frozenset({1, 4})   # P3[2] observed values (1 or 4 bytes?)
TMA_P2_FIELD4 = 1                    # P2[3] == 1 in all stock plans
TMA_P3_FIELD4 = 1                    # P3[3] == 1 in all stock plans

# Task-76: fixed task-74 large f32 pointwise ELF contract (tile_pointwise_f32.elf;
# tools/xmnpu_kernels_vecpoint.py module docstring).  The two fixed kernels are
# reused for every R; R is carried only by the plan's TMA descriptors.
VECPOINT_KERNEL_AFFINE = "tile_6d9f40a85c"
VECPOINT_KERNEL_SCALE = "tile_ed0fe47577"
VECPOINT_KERNELS = frozenset({VECPOINT_KERNEL_AFFINE, VECPOINT_KERNEL_SCALE})
VECPOINT_ELF_SHA256 = (
    "192de77ff9f2509bf8570653a846f87ff57660a6ed2562672e9bbea93ee34cfb")
VECPOINT_WIDTH = 512
VECPOINT_MAX_ROWS = 65535
VECPOINT_SHARED = 0x20000

INIT_TOKENS = frozenset({"zero", "0", "in", "1", "out", "sentinel", "2"})

# Runner plan defaults (tools/npu/src/xmnpu_kgraph_run.cpp NodeDef / parse).
DEFAULT_BLOCK = (128, 1, 1)
DEFAULT_DISPATCH = (1, 1, 1)
DEFAULT_GRID = (1, 1, 1)
DEFAULT_SHARED = 0x20000
DEFAULT_INTERLEAVE = 1
DEFAULT_TRAVERSAL = 1
DEFAULT_SUBGRID = 0
DEFAULT_GRIDID = 0

# Resource quota constants (notes/xmnpu-loader.md, ParamsCheck).
MAX_WARPS_PU1_SREG = 4096
MAX_WARPS_PU1_VREG = 1024
MAX_WARPS_SREG = 8192
MAX_WARPS_VREG = 2048

# Hardware parameter slots: inline sreg/IB slots are 0x10..0x1e in the stock
# corpus (max low observed = 0x0e).  dtype3 inline occupies two consecutive
# words (low, low+1); smaller dtypes occupy one word.
INLINE_SLOT_MAX = 0x0E

# Known-missing ELF basenames referenced by the existing compiler-produced
# plans (convSplitHW kernel ELFs were never saved in artifacts/).  These are
# only waived when the plan itself matches a baseline SHA-256 below.
KNOWN_MISSING_ELF_BASENAMES = frozenset({
    "convSplitHW.elf",
    "elem_4054c048.elf",
    "elem_6f13dfe9.elf",
})

# Known-invalid baseline files (kept only so scan reports a clear INFO waiver;
# with waiver=False or for any byte-changed copy they are validated normally).
KNOWN_INVALID_ELF_SHA256: Dict[str, str] = {
    # 226th ELF in artifacts/mac-analysis/kernels/: truncated/non-.mida
    # (shdr table beyond EOF; notes/xmnpu-toolchain-status.md Sec.16, mac notes).
    "a661eb2fd25e403a77a6c3ff8b9f395f3a4c78b7df0db364988c3139b24d98a1":
        "artifacts/mac-analysis/kernels/xnumd_elf_rel.elf: not a valid .mida ELF "
        "(header/section table out of file bounds); never run on device",
    # Valid ELF with zero kernels (comments/notes say data-only module).
    "a3caa856ed708bdc73cc3cfd7b730cd1077a8e46647b97f7320bdb27cce3a500":
        "artifacts/mac-analysis/kernels/elf00_nokernel.elf: valid ELF with no "
        ".k_text.* kernel sections; not executable as a kernel module",
}

# p_cycle.plan is an intentional negative fixture (midaGraph rejects cycles;
# see notes/xmnpu-kernels.md / notes/xmnpu-toolchain-status.md Sec.16).
KNOWN_NEGATIVE_PLAN_SHA256: Dict[str, str] = {
    "374a59a7a97c89144f5f60b29e4a221fdc8d4c241e1afae848c51b8e5d18f520":
        "artifacts/xmnpu/kgraph/plans/p_cycle.plan: intentional cycle rejection "
        "fixture; cycle is downgraded to waived WARN only for this exact digest",
}

# Post-P0 reviewed additions: exact SHA-256 only, each with documented static
# review evidence (notes/xmnpu-guard.md §9.5 / §9.11 / §9.12).  They get the same
# policy-only waiver as BASELINE_ELF_SHA256; hard hazards are never waived.
# Do not add wildcards, names or directory rules here.
REVIEWED_P1_ELF_SHA256: Dict[str, str] = {
    "5b6e4d8716639b80f82175ed87b7053b02f7722eed84237cf4ba732136d8fa7f":
        "artifacts/xmnpu/kernels/bcast_f16.elf (tools/xmnpu_kernels_bcast.py "
        "rebuilt: stock DemoAdd template + pre_prologue + s6/s7 restore "
        "(movi_s 6,0 / 7,0 + sync) after scalar transfer; 3 kernels; policy-only "
        "ISA_CTRL_UNVERIFIED(d4c/06 x6) + ISA_SYNC_UNVERIFIED x27; supersedes "
        "pre-fix sha 44155f20... (not whitelisted); notes/xmnpu-guard.md §9.11)",
    'cb261fef4f7656591432253a5d52d23422429e2c73e9577730c5fc261b1d8c4a':
        'artifacts/xmnpu/tileir/t_abs_f32.elf (kc-elem task-45 Tile IR v0; tools/test_xmnpu_tileir.py --device 23/23 bit-exact PASS; stock DemoAdd prefix/suffix + generated body; policy-only ISA_CTRL_UNVERIFIED(d4c/06 x2) + ISA_SYNC_UNVERIFIED x10; notes/xmnpu-guard.md §9.12)',
    '2e747e790ff697ddad980e8499b07ba3dc035c6711db41664c183c71adee6be7':
        'artifacts/xmnpu/tileir/t_add_f16_700.elf (kc-elem task-45 Tile IR v0; tools/test_xmnpu_tileir.py --device 23/23 bit-exact PASS; stock DemoAdd prefix/suffix + generated body; policy-only ISA_CTRL_UNVERIFIED(d4c/06 x2) + ISA_SYNC_UNVERIFIED x9; notes/xmnpu-guard.md §9.12)',
    'c0b386aa8d6ad25db3e57092914cdcb43c5529b494b73804a7179200a38eba94':
        'artifacts/xmnpu/tileir/t_add_f32_1000.elf (kc-elem task-45 Tile IR v0; tools/test_xmnpu_tileir.py --device 23/23 bit-exact PASS; stock DemoAdd prefix/suffix + generated body; policy-only ISA_CTRL_UNVERIFIED(d4c/06 x2) + ISA_SYNC_UNVERIFIED x9; notes/xmnpu-guard.md §9.12)',
    'bf2de6355701b544412db8cecb1e1bc02588ddd90f71d07470af63cef93b9bef':
        'artifacts/xmnpu/tileir/t_add_f32_512.elf (kc-elem task-45 Tile IR v0; tools/test_xmnpu_tileir.py --device 23/23 bit-exact PASS; stock DemoAdd prefix/suffix + generated body; policy-only ISA_CTRL_UNVERIFIED(d4c/06 x2) + ISA_SYNC_UNVERIFIED x9; notes/xmnpu-guard.md §9.12)',
    '03c2813c431754258b9fbd0b9866e61a47a6ca7ca6dfc7731c210e62a786e263':
        'artifacts/xmnpu/tileir/t_addc_f16.elf (kc-elem task-45 Tile IR v0; tools/test_xmnpu_tileir.py --device 23/23 bit-exact PASS; stock DemoAdd prefix/suffix + generated body; policy-only ISA_CTRL_UNVERIFIED(d4c/06 x2) + ISA_SYNC_UNVERIFIED x9; notes/xmnpu-guard.md §9.12)',
    '3c11c03af54e6eedbacb1670a2d7af92a3b00373db67c905d6471263b025d414':
        'artifacts/xmnpu/tileir/t_addc_f32.elf (kc-elem task-45 Tile IR v0; tools/test_xmnpu_tileir.py --device 23/23 bit-exact PASS; stock DemoAdd prefix/suffix + generated body; policy-only ISA_CTRL_UNVERIFIED(d4c/06 x2) + ISA_SYNC_UNVERIFIED x9; notes/xmnpu-guard.md §9.12)',
    '2efd104005631d35f61670c7e6918831ad5ab2df059e35ea34e8fbc51c70386a':
        'artifacts/xmnpu/tileir/t_axpy_f16.elf (kc-elem task-45 Tile IR v0; tools/test_xmnpu_tileir.py --device 23/23 bit-exact PASS; stock DemoAdd prefix/suffix + generated body; policy-only ISA_CTRL_UNVERIFIED(d4c/06 x2) + ISA_SYNC_UNVERIFIED x9; notes/xmnpu-guard.md §9.12)',
    '5861ef57ca608a0025b89f83af1cb2077477c2ff6391f0ab836cc99e289c797e':
        'artifacts/xmnpu/tileir/t_clamp_f16.elf (kc-elem task-45 Tile IR v0; tools/test_xmnpu_tileir.py --device 23/23 bit-exact PASS; stock DemoAdd prefix/suffix + generated body; policy-only ISA_CTRL_UNVERIFIED(d4c/06 x2) + ISA_SYNC_UNVERIFIED x9; notes/xmnpu-guard.md §9.12)',
    '333a4e82002184c22a03bdd08f7d36fba60a95db24857f7fa53c0c8765a43ca6':
        'artifacts/xmnpu/tileir/t_clamp_f32.elf (kc-elem task-45 Tile IR v0; tools/test_xmnpu_tileir.py --device 23/23 bit-exact PASS; stock DemoAdd prefix/suffix + generated body; policy-only ISA_CTRL_UNVERIFIED(d4c/06 x2) + ISA_SYNC_UNVERIFIED x9; notes/xmnpu-guard.md §9.12)',
    '7b6ae00cfc6e2dd146a7cb0d606ffdd76402a2282644afab3c403d32ab66a9dd':
        'artifacts/xmnpu/tileir/t_copyb_f32.elf (kc-elem task-45 Tile IR v0; tools/test_xmnpu_tileir.py --device 23/23 bit-exact PASS; stock DemoAdd prefix/suffix + generated body; policy-only ISA_CTRL_UNVERIFIED(d4c/06 x2) + ISA_SYNC_UNVERIFIED x9; notes/xmnpu-guard.md §9.12)',
    '07b9eb25ac9b0929a8805d63cf23e48140626df1c6c3e8858bd153c1b9113d5c':
        'artifacts/xmnpu/tileir/t_lrelu_f32.elf (kc-elem task-45 Tile IR v0; tools/test_xmnpu_tileir.py --device 23/23 bit-exact PASS; stock DemoAdd prefix/suffix + generated body; policy-only ISA_CTRL_UNVERIFIED(d4c/06 x2) + ISA_SYNC_UNVERIFIED x10; notes/xmnpu-guard.md §9.12)',
    '8ffd317d5308487945131a99e3c311e4b00cad6dffdb0c7e6184c0f2b8fd6bc0':
        'artifacts/xmnpu/tileir/t_neg_f32.elf (kc-elem task-45 Tile IR v0; tools/test_xmnpu_tileir.py --device 23/23 bit-exact PASS; stock DemoAdd prefix/suffix + generated body; policy-only ISA_CTRL_UNVERIFIED(d4c/06 x2) + ISA_SYNC_UNVERIFIED x9; notes/xmnpu-guard.md §9.12)',
    '4d4e4874299d1425653545900f4c1c17525712a3e170a6f0a5bbeecc82a2da67':
        'artifacts/xmnpu/tileir/t_reduce_max_f16_1536.elf (kc-elem task-45 Tile IR v0; tools/test_xmnpu_tileir.py --device 23/23 bit-exact PASS; stock DemoAdd prefix/suffix + generated body; policy-only ISA_CTRL_UNVERIFIED(d4c/06 x2) + ISA_SYNC_UNVERIFIED x27; notes/xmnpu-guard.md §9.12)',
    'f3776b3996113fa7e16f4702a5e3bbbf9a603e690803ce1daee0f5b5b926ea7b':
        'artifacts/xmnpu/tileir/t_reduce_max_f32_2048.elf (kc-elem task-45 Tile IR v0; tools/test_xmnpu_tileir.py --device 23/23 bit-exact PASS; stock DemoAdd prefix/suffix + generated body; policy-only ISA_CTRL_UNVERIFIED(d4c/06 x2) + ISA_SYNC_UNVERIFIED x27; notes/xmnpu-guard.md §9.12)',
    '18a53d089352c6bc5aebb09d0499031a5cd7210646e5982d4713164b077ce784':
        'artifacts/xmnpu/tileir/t_reduce_min_f32_512.elf (kc-elem task-45 Tile IR v0; tools/test_xmnpu_tileir.py --device 23/23 bit-exact PASS; stock DemoAdd prefix/suffix + generated body; policy-only ISA_CTRL_UNVERIFIED(d4c/06 x2) + ISA_SYNC_UNVERIFIED x27; notes/xmnpu-guard.md §9.12)',
    'cd0fd4c4d390542c0bd61c225182fa880f9f573bd873562063d74efa06a3da45':
        'artifacts/xmnpu/tileir/t_reduce_sum_f16_1024.elf (kc-elem task-45 Tile IR v0; tools/test_xmnpu_tileir.py --device 23/23 bit-exact PASS; stock DemoAdd prefix/suffix + generated body; policy-only ISA_CTRL_UNVERIFIED(d4c/06 x2) + ISA_SYNC_UNVERIFIED x27; notes/xmnpu-guard.md §9.12)',
    '79ec512835a3267b22269929e2a0ac47c520b96724d7c8d768480e0a73562528':
        'artifacts/xmnpu/tileir/t_reduce_sum_f32_1024.elf (kc-elem task-45 Tile IR v0; tools/test_xmnpu_tileir.py --device 23/23 bit-exact PASS; stock DemoAdd prefix/suffix + generated body; policy-only ISA_CTRL_UNVERIFIED(d4c/06 x2) + ISA_SYNC_UNVERIFIED x27; notes/xmnpu-guard.md §9.12)',
    'b4a9742256a193fdc50d3941b9f2c53917c95ea84c3196a37f58b7ca2c38f9dc':
        'artifacts/xmnpu/tileir/t_reduce_sum_f32_1400.elf (kc-elem task-45 Tile IR v0; tools/test_xmnpu_tileir.py --device 23/23 bit-exact PASS; stock DemoAdd prefix/suffix + generated body; policy-only ISA_CTRL_UNVERIFIED(d4c/06 x2) + ISA_SYNC_UNVERIFIED x27; notes/xmnpu-guard.md §9.12)',
    'e4edee5aca16a7a3502a89c1f0f3245ff77e7a3c8da276fd3a3110400545d4b4':
        'artifacts/xmnpu/tileir/t_reduce_sum_f32_512.elf (kc-elem task-45 Tile IR v0; tools/test_xmnpu_tileir.py --device 23/23 bit-exact PASS; stock DemoAdd prefix/suffix + generated body; policy-only ISA_CTRL_UNVERIFIED(d4c/06 x2) + ISA_SYNC_UNVERIFIED x27; notes/xmnpu-guard.md §9.12)',
    '5de45c7e78715cf5772a33c27694b28c8a1b54ffd43a93d1c07925ba2115a68b':
        'artifacts/xmnpu/tileir/t_relu_f16.elf (kc-elem task-45 Tile IR v0; tools/test_xmnpu_tileir.py --device 23/23 bit-exact PASS; stock DemoAdd prefix/suffix + generated body; policy-only ISA_CTRL_UNVERIFIED(d4c/06 x2) + ISA_SYNC_UNVERIFIED x9; notes/xmnpu-guard.md §9.12)',
    '9f84bed6db028a40bbce4ca303ea6e3e2462b146675a41b84f41bc14526d4a1b':
        'artifacts/xmnpu/tileir/t_relu_f32.elf (kc-elem task-45 Tile IR v0; tools/test_xmnpu_tileir.py --device 23/23 bit-exact PASS; stock DemoAdd prefix/suffix + generated body; policy-only ISA_CTRL_UNVERIFIED(d4c/06 x2) + ISA_SYNC_UNVERIFIED x9; notes/xmnpu-guard.md §9.12)',
    '6ec87edba55e2a3141fb59619f37989f954334a5fe92a52256b5498cfd7b62ec':
        'artifacts/xmnpu/tileir/t_sub_ab_f16.elf (kc-elem task-45 Tile IR v0; tools/test_xmnpu_tileir.py --device 23/23 bit-exact PASS; stock DemoAdd prefix/suffix + generated body; policy-only ISA_CTRL_UNVERIFIED(d4c/06 x2) + ISA_SYNC_UNVERIFIED x9; notes/xmnpu-guard.md §9.12)',
    'c7dc2830591808a4e624df079eb0659e017e159b49da35849e07563beca295ac':
        'artifacts/xmnpu/tileir/t_sub_mul_f32.elf (kc-elem task-45 Tile IR v0; tools/test_xmnpu_tileir.py --device 23/23 bit-exact PASS; stock DemoAdd prefix/suffix + generated body; policy-only ISA_CTRL_UNVERIFIED(d4c/06 x2) + ISA_SYNC_UNVERIFIED x9; notes/xmnpu-guard.md §9.12)',
    '0d5e1b4ceac19742963b7cc09a3c5019027bc7cfa5af62b88e784466f4e12e78':
        'artifacts/xmnpu/tileir/perf_add_f16_1024.elf (kc-elem task-45 perf; tools/test_xmnpu_tileir.py --perf device bit-exact PASS, notes/xmnpu-tileir.md §6; stock DemoAdd prefix/suffix + generated body; policy-only ISA_CTRL_UNVERIFIED(d4c/06 x2) + ISA_SYNC_UNVERIFIED x9; notes/xmnpu-guard.md §9.12)',
    'd16e378aa138f0f65bd91f08183552acd1cd65fa169f0e609dc157eb3d01a04e':
        'artifacts/xmnpu/tileir/perf_add_f32_1024.elf (kc-elem task-45 perf; tools/test_xmnpu_tileir.py --perf device bit-exact PASS, notes/xmnpu-tileir.md §6; stock DemoAdd prefix/suffix + generated body; policy-only ISA_CTRL_UNVERIFIED(d4c/06 x2) + ISA_SYNC_UNVERIFIED x9; notes/xmnpu-guard.md §9.12)',
    '1b5ba1c7d407693c2a25fce8a5fcb501b545065c7fb367803d236e617479ac3e':
        'artifacts/xmnpu/tileir/perf_add_f32_512.elf (kc-elem task-45 perf; tools/test_xmnpu_tileir.py --perf device bit-exact PASS, notes/xmnpu-tileir.md §6; stock DemoAdd prefix/suffix + generated body; policy-only ISA_CTRL_UNVERIFIED(d4c/06 x2) + ISA_SYNC_UNVERIFIED x9; notes/xmnpu-guard.md §9.12)',
    '42f8f78a5e681293877137406c66d63fddd26fd7104338c273f60310a07fcb86':
        'artifacts/xmnpu/tileir/perf_reduce_sum_f32_2048.elf (kc-elem task-45 perf; tools/test_xmnpu_tileir.py --perf device bit-exact PASS, notes/xmnpu-tileir.md §6; stock DemoAdd prefix/suffix + generated body; policy-only ISA_CTRL_UNVERIFIED(d4c/06 x2) + ISA_SYNC_UNVERIFIED x27; notes/xmnpu-guard.md §9.12)',
    # --- task-48 Tile IR v1 (kc-elem; artifacts/xmnpu/tileir/v1/tile_*.elf) ---
    # Each digest was independently re-emitted byte-identically with
    # tools/test_xmnpu_tileir_ops.py --emit-elf and checked with
    # validate_elf(strict=True, waiver=False): policy-only findings
    # ISA_CTRL_UNVERIFIED (stock d4c/06) + ISA_SYNC_UNVERIFIED (stock/TMA
    # recipe syncs), no hard CFG/ELF/ABI errors.  Device evidence reported by
    # kc-elem: test_xmnpu_tileir_ops.py --device-only 15/15 bit-exact PASS
    # (notes/xmnpu-tileir-v1.md; see notes/xmnpu-guard.md §9.14).
    '23243ea869660100f1ef4117dd0e79c27272e8db6c2d55cc838bf8d0dbfadb02':
        'artifacts/xmnpu/tileir/v1/tile_14688a7f55ad.elf (kc-elem task-48 Tile IR v1; size=2472, 1 kernel, text 144 words; re-emitted byte-identical; kc-elem device --device-only 15/15 bit-exact PASS; stock DemoAdd prefix/suffix + v1 body; policy-only ISA_CTRL_UNVERIFIED(d4c/06 x2) + ISA_SYNC_UNVERIFIED x9; notes/xmnpu-guard.md §9.14)',
    'e2fa6f9d48d93946fbb0308ef855c8a2a18a2013bbe46063a421a3992ca80e11':
        'artifacts/xmnpu/tileir/v1/tile_7936500ff93b.elf (kc-elem task-48 Tile IR v1; size=2472, 1 kernel, text 144 words, presave 9; re-emitted byte-identical; kc-elem device --device-only 15/15 bit-exact PASS; stock DemoAdd prefix/suffix + v1 body; policy-only ISA_CTRL_UNVERIFIED(d4c/06 x2) + ISA_SYNC_UNVERIFIED x10; notes/xmnpu-guard.md §9.14)',
    '16c84c6aac20ef572d842daf6bcf4f7c8de23b6b35157b4948d79685722445d9':
        'artifacts/xmnpu/tileir/v1/tile_2e57e5a550da.elf (kc-elem task-48 Tile IR v1; size=2344, 1 kernel, text 128 words; re-emitted byte-identical; kc-elem device --device-only 15/15 bit-exact PASS; stock DemoAdd prefix/suffix + v1 body; policy-only ISA_CTRL_UNVERIFIED(d4c/06 x2) + ISA_SYNC_UNVERIFIED x9; notes/xmnpu-guard.md §9.14)',
    'c18c7dde2d801f3973f881ae22bb14b58498055584e72e1f2ad8a56a50caa590':
        'artifacts/xmnpu/tileir/v1/tile_0ba0348558a9.elf (kc-elem task-48 Tile IR v1; size=2344, 1 kernel, text 128 words; re-emitted byte-identical; kc-elem device --device-only 15/15 bit-exact PASS; stock DemoAdd prefix/suffix + v1 body; policy-only ISA_CTRL_UNVERIFIED(d4c/06 x2) + ISA_SYNC_UNVERIFIED x9; notes/xmnpu-guard.md §9.14)',
    'e909732ba0389670e27cc375e243f43bcb2d2ce2f3ee7ddc22548d604929d524':
        'artifacts/xmnpu/tileir/v1/tile_2601eaa342c4.elf (kc-elem task-48 Tile IR v1; size=2344, 1 kernel, text 128 words; re-emitted byte-identical; kc-elem device --device-only 15/15 bit-exact PASS; stock DemoAdd prefix/suffix + v1 body; policy-only ISA_CTRL_UNVERIFIED(d4c/06 x2) + ISA_SYNC_UNVERIFIED x9; notes/xmnpu-guard.md §9.14)',
    'f872408773f04d97741c5de71479bb9b4bb7df05cdad7dd8e0888b58da4136ad':
        'artifacts/xmnpu/tileir/v1/tile_1eb4d72ee8bf.elf (kc-elem task-48 Tile IR v1; size=2344, 1 kernel, text 128 words; re-emitted byte-identical; kc-elem device --device-only 15/15 bit-exact PASS; stock DemoAdd prefix/suffix + v1 body; policy-only ISA_CTRL_UNVERIFIED(d4c/06 x2) + ISA_SYNC_UNVERIFIED x9; notes/xmnpu-guard.md §9.14)',
    '1f64d1322bc0d83729fae3ee088ea6eff89daa0a8f921121ec46e8cec3131bf3':
        'artifacts/xmnpu/tileir/v1/tile_acec0ae4f874.elf (kc-elem task-48 Tile IR v1; size=2344, 1 kernel, text 128 words; re-emitted byte-identical; kc-elem device --device-only 15/15 bit-exact PASS; stock DemoAdd prefix/suffix + v1 body; policy-only ISA_CTRL_UNVERIFIED(d4c/06 x2) + ISA_SYNC_UNVERIFIED x9; notes/xmnpu-guard.md §9.14)',
    '72dea77910e4e42459c2433be53c52625869f2025ffd9974d57891526aa5302e':
        'artifacts/xmnpu/tileir/v1/tile_c90295371312.elf (kc-elem task-48 Tile IR v1; size=2344, 1 kernel, text 128 words; re-emitted byte-identical; kc-elem device --device-only 15/15 bit-exact PASS; stock DemoAdd prefix/suffix + v1 body; policy-only ISA_CTRL_UNVERIFIED(d4c/06 x2) + ISA_SYNC_UNVERIFIED x9; notes/xmnpu-guard.md §9.14)',
    '4f8decf47ae2c5256c043c9febb0b5a348c766dded7f3962761d4e9bb86700a5':
        'artifacts/xmnpu/tileir/v1/tile_8f1991ec21a9.elf (kc-elem task-48 Tile IR v1; size=2344, 1 kernel, text 128 words; re-emitted byte-identical; kc-elem device --device-only 15/15 bit-exact PASS; stock DemoAdd prefix/suffix + v1 body; policy-only ISA_CTRL_UNVERIFIED(d4c/06 x2) + ISA_SYNC_UNVERIFIED x9; notes/xmnpu-guard.md §9.14)',
    'aba29bfe20ea865c1af2cfe5b30a8c4d31198a70ade2e51b4a20b02c23ff8895':
        'artifacts/xmnpu/tileir/v1/tile_71ad3f04349f.elf (kc-elem task-48 Tile IR v1; size=2344, 1 kernel, text 128 words; re-emitted byte-identical; kc-elem device --device-only 15/15 bit-exact PASS; stock DemoAdd prefix/suffix + v1 body; policy-only ISA_CTRL_UNVERIFIED(d4c/06 x2) + ISA_SYNC_UNVERIFIED x9; notes/xmnpu-guard.md §9.14)',
    '7574c8ad5bd02cb16b7e13368a1526791b0cab09df43170b5c979a37e5d5e4f6':
        'artifacts/xmnpu/tileir/v1/tile_fa062fe6a714.elf (kc-elem task-48 Tile IR v1; size=3928, 2 kernels (tile_70d0c4c944 + tile_7a0dff9cfb), text 128+144 words; re-emitted byte-identical; kc-elem device --device-only 15/15 bit-exact PASS; stock DemoAdd prefix/suffix + v1 bodies; policy-only ISA_CTRL_UNVERIFIED(d4c/06 x4) + ISA_SYNC_UNVERIFIED x19; notes/xmnpu-guard.md §9.14)',
    '6abb58a4c4f5af1a3b5409154b13fecdfe715232f220f7c100ff235c928a14b2':
        'artifacts/xmnpu/tileir/v1/tile_ad98922745e8.elf (kc-elem task-48 Tile IR v1; size=2344, 1 kernel, text 128 words; re-emitted byte-identical; kc-elem device --device-only 15/15 bit-exact PASS; stock DemoAdd prefix/suffix + v1 body; policy-only ISA_CTRL_UNVERIFIED(d4c/06 x2) + ISA_SYNC_UNVERIFIED x9; notes/xmnpu-guard.md §9.14)',
    'cbe86013b8f376525bf01b77c40b9586d136792af7895ba5506b675c26335b36':
        'artifacts/xmnpu/tileir/v1/tile_c29d6f2ab92f.elf (kc-elem task-48 Tile IR v1; size=2344, 1 kernel, text 128 words, presave 7; re-emitted byte-identical; kc-elem device --device-only 15/15 bit-exact PASS; stock DemoAdd prefix/suffix + v1 body; policy-only ISA_CTRL_UNVERIFIED(d4c/06 x2) + ISA_SYNC_UNVERIFIED x8; notes/xmnpu-guard.md §9.14)',
    '2d1f392ab2497a5a96796439e106a731299dcc394eb84c935c27571e4bb777eb':
        'artifacts/xmnpu/tileir/v1/tile_983d5ced2eed.elf (kc-elem task-48 Tile IR v1; size=2344, 1 kernel, text 128 words; re-emitted byte-identical; kc-elem device --device-only 15/15 bit-exact PASS; stock DemoAdd prefix/suffix + v1 body; policy-only ISA_CTRL_UNVERIFIED(d4c/06 x2) + ISA_SYNC_UNVERIFIED x9; notes/xmnpu-guard.md §9.14)',
    '29bbd49ba7dce6c8fa52bd982a063db1b0ec9d156dad42856af48dc041f424eb':
        'artifacts/xmnpu/tileir/v1/tile_4b51c1b4cef1.elf (kc-elem task-48 Tile IR v1; size=2344, 1 kernel, text 128 words; re-emitted byte-identical; kc-elem device --device-only 15/15 bit-exact PASS; stock DemoAdd prefix/suffix + v1 body; policy-only ISA_CTRL_UNVERIFIED(d4c/06 x2) + ISA_SYNC_UNVERIFIED x10; notes/xmnpu-guard.md §9.14)',
    # --- task-56 Tile IR v1 tile_reduce (kc-elem; artifacts/xmnpu/tileir/reduce/tile_*.elf) ---
    # Independently re-emitted byte-identically with
    # tools/test_xmnpu_tileir_reduce.py --emit-elf; guard strict/no-waiver
    # findings are policy-only (d4c/06 + stock/TMA sync recipes).  Device
    # evidence reported by kc-elem: 15/15 bit-exact x3, 80/80 stress PASS
    # after adding SYNC7+SYNC3 after a20 in the fold (RAW vis. race fix).
    '1468a80ccda4bfdb3b7c52d2daa440c29d5aaccc149460f32d337f1f6edd3129':
        'artifacts/xmnpu/tileir/reduce/tile_013d70f52485.elf (kc-elem task-56 tile_reduce; size=3112, 1 kernel; re-emitted byte-identical; kc-elem device --device-only 15/15 bit-exact PASS x3 + stress 80/80 after SYNC7+SYNC3 fix; cases=sum_f32_f32; policy-only ISA_CTRL_UNVERIFIED(d4c/06 x2) + ISA_SYNC_UNVERIFIED x36; notes/xmnpu-guard.md §9.16)',
    'c41bcd7ff917a7567d7c91dbeb712f4892eaa783a52ab8b9b4aa559fb109d3ab':
        'artifacts/xmnpu/tileir/reduce/tile_0badd5dbb0bb.elf (kc-elem task-56 tile_reduce; size=3112, 1 kernel; re-emitted byte-identical; kc-elem device --device-only 15/15 bit-exact PASS x3 + stress 80/80 after SYNC7+SYNC3 fix; cases=rows1_sum_f16; policy-only ISA_CTRL_UNVERIFIED(d4c/06 x2) + ISA_SYNC_UNVERIFIED x36; notes/xmnpu-guard.md §9.16)',
    '7b892e4803c269cdec3a024e1c0a4a7e9c6bdab3037b888715d1c1e68c9f14e9':
        'artifacts/xmnpu/tileir/reduce/tile_1eef3f986e95.elf (kc-elem task-56 tile_reduce; size=3112, 1 kernel; re-emitted byte-identical; kc-elem device --device-only 15/15 bit-exact PASS x3 + stress 80/80 after SYNC7+SYNC3 fix; cases=max_f32_f32; policy-only ISA_CTRL_UNVERIFIED(d4c/06 x2) + ISA_SYNC_UNVERIFIED x36; notes/xmnpu-guard.md §9.16)',
    '544c97cf597a68b6a0a65d84fdc936ef5fe5de64ecac20ce8233d6a59a02bd7d':
        'artifacts/xmnpu/tileir/reduce/tile_1fddd20d68aa.elf (kc-elem task-56 tile_reduce; size=3112, 1 kernel; re-emitted byte-identical; kc-elem device --device-only 15/15 bit-exact PASS x3 + stress 80/80 after SYNC7+SYNC3 fix; cases=sum_f16_f16_f32acc; policy-only ISA_CTRL_UNVERIFIED(d4c/06 x2) + ISA_SYNC_UNVERIFIED x36; notes/xmnpu-guard.md §9.16)',
    'da78b84b840c9d2470f2f5910787d66b3373dd7745cdf411bbfa69e0e1e0f3e2':
        'artifacts/xmnpu/tileir/reduce/tile_31b694dc8eac.elf (kc-elem task-56 tile_reduce; size=2984, 1 kernel; re-emitted byte-identical; kc-elem device --device-only 15/15 bit-exact PASS x3 + stress 80/80 after SYNC7+SYNC3 fix; cases=sum_f16_f16_f16acc; policy-only ISA_CTRL_UNVERIFIED(d4c/06 x2) + ISA_SYNC_UNVERIFIED x36; notes/xmnpu-guard.md §9.16)',
    '7315f436c1ee841e500762088ad9b139685926f39c5f9d325e77915104f1d745':
        'artifacts/xmnpu/tileir/reduce/tile_4a9aa9cc6e2d.elf (kc-elem task-56 tile_reduce; size=3112, 1 kernel; re-emitted byte-identical; kc-elem device --device-only 15/15 bit-exact PASS x3 + stress 80/80 after SYNC7+SYNC3 fix; cases=mean_f32_f32; policy-only ISA_CTRL_UNVERIFIED(d4c/06 x2) + ISA_SYNC_UNVERIFIED x36; notes/xmnpu-guard.md §9.16)',
    '5af1719f53756d798f578b805ce07a75268bf9aa52975d0ea1165ebdc58730c6':
        'artifacts/xmnpu/tileir/reduce/tile_5340d1dbc68f.elf (kc-elem task-56 tile_reduce; size=3112, 1 kernel; re-emitted byte-identical; kc-elem device --device-only 15/15 bit-exact PASS x3 + stress 80/80 after SYNC7+SYNC3 fix; cases=min_f32_f32; policy-only ISA_CTRL_UNVERIFIED(d4c/06 x2) + ISA_SYNC_UNVERIFIED x36; notes/xmnpu-guard.md §9.16)',
    '4133f61914296e95247eea6254154c32c3660cc38b0327ba0b9def0913d79b17':
        'artifacts/xmnpu/tileir/reduce/tile_54eac1a0e5f7.elf (kc-elem task-56 tile_reduce; size=4568, 2 kernels (tile_c05fd7a93a + tile_1fddd20d68); re-emitted byte-identical; kc-elem device --device-only 15/15 bit-exact PASS x3 + stress 80/80 after SYNC7+SYNC3 fix; cases=chain_pw_reduce; policy-only ISA_CTRL_UNVERIFIED(d4c/06 x4) + ISA_SYNC_UNVERIFIED x45; notes/xmnpu-guard.md §9.16)',
    'fb744f2886840e084ae65221d99367019b58c1f1496e634cdceb044fb452cc49':
        'artifacts/xmnpu/tileir/reduce/tile_6113ee152ce2.elf (kc-elem task-56 tile_reduce; size=3112, 1 kernel; re-emitted byte-identical; kc-elem device --device-only 15/15 bit-exact PASS x3 + stress 80/80 after SYNC7+SYNC3 fix; cases=max_f16_f16_f32acc; policy-only ISA_CTRL_UNVERIFIED(d4c/06 x2) + ISA_SYNC_UNVERIFIED x36; notes/xmnpu-guard.md §9.16)',
    '6b811a43f41b73fca949c31a77c6d55c0a766f44a0e731de2e029f08406e98ed':
        'artifacts/xmnpu/tileir/reduce/tile_7c10d29ab7f3.elf (kc-elem task-56 tile_reduce; size=3112, 1 kernel; re-emitted byte-identical; kc-elem device --device-only 15/15 bit-exact PASS x3 + stress 80/80 after SYNC7+SYNC3 fix; cases=stra_sum_f16; policy-only ISA_CTRL_UNVERIFIED(d4c/06 x2) + ISA_SYNC_UNVERIFIED x36; notes/xmnpu-guard.md §9.16)',
    '89538144d0ea744d47aef26bee8383e2d2cc5c2f0d5bfb825ac51333a546f608':
        'artifacts/xmnpu/tileir/reduce/tile_88fe3a8d71a4.elf (kc-elem task-56 tile_reduce; size=3112, 1 kernel; re-emitted byte-identical; kc-elem device --device-only 15/15 bit-exact PASS x3 + stress 80/80 after SYNC7+SYNC3 fix; cases=mean_f16_f16_f32acc; policy-only ISA_CTRL_UNVERIFIED(d4c/06 x2) + ISA_SYNC_UNVERIFIED x36; notes/xmnpu-guard.md §9.16)',
    'dadef57fbbc2f7881c6c94afb0459970f3ff2d23de207f85f253d0bfbcd32513':
        'artifacts/xmnpu/tileir/reduce/tile_8985f3981f56.elf (kc-elem task-56 tile_reduce; size=3112, 1 kernel; re-emitted byte-identical; kc-elem device --device-only 15/15 bit-exact PASS x3 + stress 80/80 after SYNC7+SYNC3 fix; cases=strc_sum_f32; policy-only ISA_CTRL_UNVERIFIED(d4c/06 x2) + ISA_SYNC_UNVERIFIED x36; notes/xmnpu-guard.md §9.16)',
    '1680c5e14b9e8b7479203cb08e071e82b586ad8daa69a48539e7c96a049eb9fe':
        'artifacts/xmnpu/tileir/reduce/tile_a0686b7e87a2.elf (kc-elem task-56 tile_reduce; size=3112, 1 kernel; re-emitted byte-identical; kc-elem device --device-only 15/15 bit-exact PASS x3 + stress 80/80 after SYNC7+SYNC3 fix; cases=min_f16_f16_f32acc; policy-only ISA_CTRL_UNVERIFIED(d4c/06 x2) + ISA_SYNC_UNVERIFIED x36; notes/xmnpu-guard.md §9.16)',
    '7da19d80ff34de0778f801642621f4b2f68450bbc5b8e82f081c81f449bc0ac8':
        'artifacts/xmnpu/tileir/reduce/tile_c06cbf7bf0b1.elf (kc-elem task-56 tile_reduce; size=3112, 1 kernel; re-emitted byte-identical; kc-elem device --device-only 15/15 bit-exact PASS x3 + stress 80/80 after SYNC7+SYNC3 fix; cases=sum_f16_f32out; policy-only ISA_CTRL_UNVERIFIED(d4c/06 x2) + ISA_SYNC_UNVERIFIED x36; notes/xmnpu-guard.md §9.16)',
    # --- task-56 TileIR v2 (kc-elem; artifacts/xmnpu/tileir/v2/tile_*.elf) ---
    # Independently re-emitted byte-identically with
    # tools/test_xmnpu_tileir_ops.py --emit-elf /tmp/... --v2; guard
    # strict/no-waiver findings are policy-only (d4c/06 x2 + stock/TMA sync
    # recipes, same classes as v1/reduce).  Device evidence reported by
    # kc-elem: --device-only 21/21 bit-exact PASS x3 (local --local-only
    # 32/32 PASS).  Local-only guard remains fail-closed without this digest.
    'ebed72d31de727400c1978d08a4b745ddb8b86fd64d55dc7ca81c5f61974c6be':
        'artifacts/xmnpu/tileir/v2/tile_7d8639a40d74.elf (kc-elem task-56 TileIR v2; size=2344, 1 kernel; re-emitted byte-identical; kc-elem device --device-only 21/21 bit-exact PASS x3; cases=c15_rowparam_affine_f32; policy-only ISA_CTRL_UNVERIFIED(d4c/06 x2) + ISA_SYNC_UNVERIFIED x11; notes/xmnpu-guard.md §9.18)',
    '3e98da64288c44a329b5db1b8624dfca276ad0356aedb8724528c7771e922684':
        'artifacts/xmnpu/tileir/v2/tile_bbc427602f07.elf (kc-elem task-56 TileIR v2; size=2344, 1 kernel; re-emitted byte-identical; kc-elem device --device-only 21/21 bit-exact PASS x3; cases=c16_rowparam_only_f32; policy-only ISA_CTRL_UNVERIFIED(d4c/06 x2) + ISA_SYNC_UNVERIFIED x9; notes/xmnpu-guard.md §9.18)',
    'bee919763a12394855c80109b805fd629733d0ea066e3829b0fc30d769743ec3':
        'artifacts/xmnpu/tileir/v2/tile_f780e4860d63.elf (kc-elem task-56 TileIR v2; size=2344, 1 kernel; re-emitted byte-identical; kc-elem device --device-only 21/21 bit-exact PASS x3; cases=c17_f32_to_u8_sat; policy-only ISA_CTRL_UNVERIFIED(d4c/06 x2) + ISA_SYNC_UNVERIFIED x9; notes/xmnpu-guard.md §9.18)',
    '1e093ca333ee4fa4fe2dc0cc52a8671bf42772b3b3a0f3bbe11d005fca7add4c':
        'artifacts/xmnpu/tileir/v2/tile_5340051c83d0.elf (kc-elem task-56 TileIR v2; size=2344, 1 kernel; re-emitted byte-identical; kc-elem device --device-only 21/21 bit-exact PASS x3; cases=c18_f32_to_i8_sat; policy-only ISA_CTRL_UNVERIFIED(d4c/06 x2) + ISA_SYNC_UNVERIFIED x9; notes/xmnpu-guard.md §9.18)',
    '6cb5e7335ade5fcda98ef30d341defad2c1b966184d50c1ae4d3ff51ca2142eb':
        'artifacts/xmnpu/tileir/v2/tile_8c9df4b10957.elf (kc-elem task-56 TileIR v2; size=2472, 1 kernel; re-emitted byte-identical; kc-elem device --device-only 21/21 bit-exact PASS x3; cases=c19_u8_f32_u8; policy-only ISA_CTRL_UNVERIFIED(d4c/06 x2) + ISA_SYNC_UNVERIFIED x9; notes/xmnpu-guard.md §9.18)',
    'd8895a22c11db57eed5cf3240b6e4757b3e056835b8864a8db7209890b5c455a':
        'artifacts/xmnpu/tileir/v2/tile_bea3653ee316.elf (kc-elem task-56 TileIR v2; size=2472, 1 kernel; re-emitted byte-identical; kc-elem device --device-only 21/21 bit-exact PASS x3; cases=c20_rowparam_u8_out; policy-only ISA_CTRL_UNVERIFIED(d4c/06 x2) + ISA_SYNC_UNVERIFIED x11; notes/xmnpu-guard.md §9.18)',
    # --- task-59 TileIR v2b (kc-elem; guard review task-62; artifacts/xmnpu/tileir/v2b/tile_*.elf) ---
    # Offline review task-62: re-emitted 8/8 byte-identically with
    # tools/test_xmnpu_tileir_ops.py --emit-v2b ...; 8/8 SHA/bytes/funcs/cases
    # match manifest.json.  local --local-only 41/41 PASS.  Follow-up device
    # evidence (kc-elem, lead-approved single run 2026-12-21 22:04-22:06):
    # --device-only --include-v2b 8/8 bit-exact PASS under .devlock + timeout/
    # 逐字节对比 GC.interpret；既有 21 case 回归 21/21 PASS；健康检查前后
    # root/boot_id 一致。  The device result was recorded after the original
    # whitelist enrollment (task-62 was offline-only); the whitelist reason
    # and notes/xmnpu-guard.md §9.19 were synced in task-68 per lead m05565.
    # strict/no-waiver findings are policy-only (d4c/06 x2 + stock/TMA sync
    # recipes, same classes as v1/v2/reduce); no unknown op/b4, CFG/ABI/TMA
    # hard errors.  Exact-SHA whitelist only downgrades policy findings.
    'a2656f04fa9f8c00cb132b197bd48e401e11afa7d570476f621c01b20aa42741':
        'artifacts/xmnpu/tileir/v2b/tile_6eead0bf960c.elf (kc-elem task-59 TileIR v2b; guard review task-62; size=2344, 1 kernel; re-emitted byte-identical; local --local-only 41/41 PASS; kc-elem device --device-only --include-v2b 8/8 bit-exact PASS (2026-12-21 22:04-22:06); cases=v2b_c21_f16_to_u8; policy-only ISA_CTRL_UNVERIFIED(d4c/06 x2) + ISA_SYNC_UNVERIFIED x9; notes/xmnpu-guard.md §9.19)',
    '5a10f61304a7517ef93710ad017c8ea3a5c6917335a049ab85ef91f2d58967cf':
        'artifacts/xmnpu/tileir/v2b/tile_e45fe64b0c76.elf (kc-elem task-59 TileIR v2b; guard review task-62; size=2344, 1 kernel; re-emitted byte-identical; local --local-only 41/41 PASS; kc-elem device --device-only --include-v2b 8/8 bit-exact PASS (2026-12-21 22:04-22:06); cases=v2b_c22_f16_to_i8; policy-only ISA_CTRL_UNVERIFIED(d4c/06 x2) + ISA_SYNC_UNVERIFIED x9; notes/xmnpu-guard.md §9.19)',
    '975d9a9353a8697f8552c61de6f0a965afe5c231a6780df9b330134f55eb55f4':
        'artifacts/xmnpu/tileir/v2b/tile_3821ef177868.elf (kc-elem task-59 TileIR v2b; guard review task-62; size=2344, 1 kernel; re-emitted byte-identical; local --local-only 41/41 PASS; kc-elem device --device-only --include-v2b 8/8 bit-exact PASS (2026-12-21 22:04-22:06); cases=v2b_c23_f16_to_f32; policy-only ISA_CTRL_UNVERIFIED(d4c/06 x2) + ISA_SYNC_UNVERIFIED x9; notes/xmnpu-guard.md §9.19)',
    '218c102c38fd685daf563203b2cea2a7b011d6a6aff14ff4a959beb34a3af334':
        'artifacts/xmnpu/tileir/v2b/tile_0f8e967ecae7.elf (kc-elem task-59 TileIR v2b; guard review task-62; size=2472, 1 kernel; re-emitted byte-identical; local --local-only 41/41 PASS; kc-elem device --device-only --include-v2b 8/8 bit-exact PASS (2026-12-21 22:04-22:06); cases=v2b_c24_i8_int_max; policy-only ISA_CTRL_UNVERIFIED(d4c/06 x2) + ISA_SYNC_UNVERIFIED x9; notes/xmnpu-guard.md §9.19)',
    '0eb1c3c94c0b9c1d6edee353cedbd89e3e9dde26537d0ccc9ff3a7325a91e1d5':
        'artifacts/xmnpu/tileir/v2b/tile_e5b82269f5ab.elf (kc-elem task-59 TileIR v2b; guard review task-62; size=2472, 1 kernel; re-emitted byte-identical; local --local-only 41/41 PASS; kc-elem device --device-only --include-v2b 8/8 bit-exact PASS (2026-12-21 22:04-22:06); cases=v2b_c25_i8_min_wrap; policy-only ISA_CTRL_UNVERIFIED(d4c/06 x2) + ISA_SYNC_UNVERIFIED x9; notes/xmnpu-guard.md §9.19)',
    'a8d59d61ea53d7a9beb1f08e6166d554b8b7c681ceb9025360050c4813ef9879':
        'artifacts/xmnpu/tileir/v2b/tile_cf19b38dbbf9.elf (kc-elem task-59 TileIR v2b; guard review task-62; size=2344, 1 kernel; re-emitted byte-identical; local --local-only 41/41 PASS; kc-elem device --device-only --include-v2b 8/8 bit-exact PASS (2026-12-21 22:04-22:06); cases=v2b_c26_i8_int_relu; policy-only ISA_CTRL_UNVERIFIED(d4c/06 x2) + ISA_SYNC_UNVERIFIED x9; notes/xmnpu-guard.md §9.19)',
    '9c5c8a60fc3bd186ef8cba504b4546bf5b996652887c30126870dbded00a8357':
        'artifacts/xmnpu/tileir/v2b/tile_91b958a5e350.elf (kc-elem task-59 TileIR v2b; guard review task-62; size=2472, 1 kernel; re-emitted byte-identical; local --local-only 41/41 PASS; kc-elem device --device-only --include-v2b 8/8 bit-exact PASS (2026-12-21 22:04-22:06); cases=v2b_c27_i8_clamp_neg; policy-only ISA_CTRL_UNVERIFIED(d4c/06 x2) + ISA_SYNC_UNVERIFIED x9; notes/xmnpu-guard.md §9.19)',
    '297ef535d402eac02bb1e6d4182e865ac7216dbbe17db1a58f71f187c0138fa9':
        'artifacts/xmnpu/tileir/v2b/tile_26662edf7169.elf (kc-elem task-59 TileIR v2b; guard review task-62; size=2472, 1 kernel; re-emitted byte-identical; local --local-only 41/41 PASS; kc-elem device --device-only --include-v2b 8/8 bit-exact PASS (2026-12-21 22:04-22:06); cases=v2b_c28_i8_tree; policy-only ISA_CTRL_UNVERIFIED(d4c/06 x2) + ISA_SYNC_UNVERIFIED x10; notes/xmnpu-guard.md §9.19)',
    # --- task-59 TileIR wide row_tiles (column multi-tile + subbuf aliases +
    # TMA tail box; kc-elem; guard review task-68) ---
    # Offline-only review: re-emitted 2/2 byte-identically with
    # tools/test_xmnpu_tileir_ops.py --emit-wide /tmp/...; 2/2 SHA/bytes/funcs/
    # cases match manifest.json; local --local-only 51/51 PASS; device NOT RUN
    # yet (pending lead approval).  strict/no-waiver findings are policy-only
    # (d4c/06 x2 + stock/TMA sync recipes): c30 has 9 sync + 2 ctrl, c31 has
    # 11 sync + 2 ctrl; no unknown op/b4, CFG/ABI/TMA hard errors.  Exact-SHA
    # whitelist only downgrades policy findings; it is NOT device/numeric
    # validation evidence.  c30 also passes --template-policy (waived 11).
    # c31's f16-in + f32-rowparam + u8-out recipe is outside the audited
    # TileIR v1 pointwise template grammar (756/0c CVT, d40/00 NOP pad, mixed
    # load b4 0x50/0x0), so --template-policy still reports TEMPLATE_* for
    # c31; use plain --allow-waiver for c31 after this enrollment, or extend
    # the template contract separately (notes/xmnpu-guard.md §9.23).
    '71256a94120dd74027b562e73681a788f3e5f2e0be1551038e170abb5765d961':
        'artifacts/xmnpu/tileir/wide/tile_dbd4f042642e.elf (kc-elem task-59 TileIR wide; guard review task-68; size=2472, 1 kernel, text 144 words, presave 9; re-emitted byte-identical; local --local-only 51/51 PASS; device NOT RUN (pending lead approval); cases=wide_c30_f32_affine_relu_800; template-policy passes; policy-only ISA_CTRL_UNVERIFIED(d4c/06 x2) + ISA_SYNC_UNVERIFIED x9; notes/xmnpu-guard.md §9.23)',
    '4d0c1f0029ee6a1e8780ac2467fee0287b032d4ff8b8b5f36fce00e0ddfe6969':
        'artifacts/xmnpu/tileir/wide/tile_755d2fda1724.elf (kc-elem task-59 TileIR wide; guard review task-68; size=2472, 1 kernel, text 144 words, presave 0; re-emitted byte-identical; local --local-only 51/51 PASS; device NOT RUN (pending lead approval); cases=wide_c31_rowparam_f16_u8_1100; plain --allow-waiver PASS but --template-policy still TEMPLATE_* (f16-in+f32-rowparam+u8-out recipe outside v1 template grammar; 756/0c, d40/00 NOP, mixed load b4); policy-only ISA_CTRL_UNVERIFIED(d4c/06 x2) + ISA_SYNC_UNVERIFIED x11; notes/xmnpu-guard.md §9.23)',
    # --- task-74 fixed tile_pointwise_f32.elf (kc-asm; guard review task-76) ---
    # Offline review: byte-exact replay by
    # tools/xmnpu_kernels_vecpoint.py build_info() / kc-conv2's
    # /tmp/xmnpu_conv2_work/vecpoint_repro verify script (bytes=3936,
    # sha256=192de77f...cfb, md5=46b967f6..., kernels tiled names);
    # validate_template_elf(contract="tileir_pointwise_v1") and
    # validate_elf(template_policy=True) PASS both kernels with policy-only
    # ISA_CTRL_UNVERIFIED(d4c/06 x4) + ISA_SYNC_UNVERIFIED x18 (waived=22).
    # Plain strict/no-waiver fails only those 2 policy code classes.
    # Device NOT RUN at enrollment (kc-model device recheck pending); this
    # exact-SHA entry only downgrades policy findings, never hard hazards.
    # Plan-level fixed-ELF contract is enforced in validate_plan (task-76;
    # PLAN_VECPOINT_* hard codes): 3 TMA + 3 u32 args, gid/fmt/P1/P2/P3,
    # R 1..65535, block=512/dispatch=R/traversal=0/shared=0x20000,
    # a/out buffers >= R*512*4 bytes.  notes/xmnpu-guard.md §9.27.
    '192de77ff9f2509bf8570653a846f87ff57660a6ed2562672e9bbea93ee34cfb':
        'artifacts/xmnpu/kernels/tile_pointwise_f32.elf (kc-asm task-74 Phase1 fixed TileIR v1 f32 pointwise ELF; guard review task-76; size=3936, 2 kernels tile_6d9f40a85c affine + tile_ed0fe47577 scale, byte-exact xmnpu_kernels_vecpoint replay; template-policy tileir_pointwise_v1 PASS waived=22; policy-only ISA_CTRL_UNVERIFIED(d4c/06 x4) + ISA_SYNC_UNVERIFIED x18; kc-conv2 local densenet plan interpret PASS; device NOT RUN at enrollment; notes/xmnpu-guard.md §9.27)',
    # kc-elem task-75 P-M1-loop: exact-SHA review 2026-12-22.  The ELF passes
    # guard/preflight with zero policy findings
    # (only INFO CFG_SEMANTICS_ASSUMPTION), so this entry is traceability for
    # the device window, not a waiver.  Approved only for the minimal probe
    # plan pm1_alu_loop.xkg (len=8, block=128, dispatch=1).  On 2026-12-22
    # 06:19 the lead-approved device window ran it once and PASSED
    # (out 4096B sha256 ed2e2707...8384e; before/after healthy; evidence
    # artifacts/xmnpu/p2probes/device_pm1.log, notes/xmnpu-p2-probes.md §4.2).
    # No template contract is required because there are no
    # policy-only findings to waive.  P-L1-pack (f339c713...) is NOT approved:
    # it needs the separate multi_tma_pass_v1 structural contract.
    '6502085dd8f78a51cc0e60b8126d295fb33d1b1cd29bd849a52f6763d8a22ba2':
        'artifacts/xmnpu/p2probes/probe_aluLoopProbe_6502085dd8.elf (kc-elem task-75 P-M1-loop aluLoopProbe counter-loop probe; 48 instr/1696B; guard review 2026-12-22: 0 ERROR/0 WARN, only INFO CFG_SEMANTICS_ASSUMPTION; approved probe-only with pm1_alu_loop.xkg len=8 block=128 dispatch=1; device PASS 1x 2026-12-22 06:19, out sha256 ed2e2707...8384e, evidence artifacts/xmnpu/p2probes/device_pm1.log; notes/xmnpu-p2-probes.md §3.1/§4.2)',
    # --- REVOKED 2026-12-21 22:42 (task-66): task-59 TileIR v2c row_tiles ---
    # The three v2c ELFs were briefly reviewed/whitelisted (task-63) for
    # offline-only use, then removed after kc-elem's single device run of
    # c29 failed: rows 0..4 matched but rows 5..7 were not written.  Root
    # cause: the TMA multi-row box semantics cannot express non-overlapping
    # multi-row tiles (box row start advances in blockIdx units; box rows=2
    # overlaps).  row_tiles is withdrawn and the artifacts were deleted.
    # Their SHAs are intentionally NOT in this dict or BASELINE; never
    # re-add without a corrected design and device evidence:
    #   43c70a0ae95be0038f747c7dadf7a0734a6323214c786ab924cbc1cd9b6cb987
    #     artifacts/xmnpu/tileir/v2c/tile_ad6e261e3fdf.elf (v2c_c29)
    #   e58e9ef775bcedba381d4ce52f902bf6b045dbeee82a3189bdf7868267735e14
    #     artifacts/xmnpu/tileir/v2c/tile_1f269c71ea9f.elf (v2c_c30)
    #   9974499486b2746e8d849fc1bdbe789fb2d2b21e87fa643d1df16d0431c57c60
    #     artifacts/xmnpu/tileir/v2c/tile_a1edf812b6a7.elf (v2c_c31)
    # See notes/xmnpu-guard.md §9.20 (revocation record) and
    # test_reviewed_p1_tileir_v2c_elfs_withdrawn.
}

# Baseline digest sets: SHA-256 of every existing .elf / plan artifact at the
# time P0-GUARD was written, plus REVIEWED_P1_ELF_SHA256.  A matching digest
# only downgrades *policy* findings from strict ERROR to waived WARN; hard
# hazards are never waived.  Any modified file has a different digest and is
# checked with no exemption.
BASELINE_ELF_SHA256 = frozenset({
    '00914154dc52d854401062c26c8fb019963cf23a6cdb07d6f55503ea503ec3d1',
    '01edb1662e5f0429b47baea77e18c2e91c14973657ebf08d275d5094eb1e762d',
    '0234d6abb873c48fa8bc6e03d4f6118724d0180b1e5f35f369c60f245ac6fdf9',
    '025b4b3cf42edddb7b3a1496b24d4fc4d15cc5194eef8edce73e4cb5d7bdcc8c',
    '0569d27fba9a120344f65cdc87b6fe21e4d3cc065ef1c487bee769fb2ae4dc50',
    '06526ab0737371796cb39f4e790d4f3f84083070b2a5da5fc01a25500719f839',
    '06f2b9f90e7c09dae07dcf94cb61a083dc500309dd91c69a802dce0ce764e43b',
    '0721c0252474cd3a9faf3086bffee64cf515c57921ca6db71f8e7cf4919f8d98',
    '073fa7b5f9b062d8217349f71d3d4474f8e96700449f7aeb62b4ce277b746c76',
    '074006466198d039002e00744ae7d9c854d521137589f86836be288777af6cfb',
    '090f5e74354fc7e463b9b1d5c3bc4671d0e52b082ac8962030288b83fbd7fda2',
    '096c8909540ad08c1d68c8793c1094eb62caa004343dade5c5d0ada5c63e560e',
    '0a89ef2693c40a960572585b896acaf9f3f36582fa752b9baad2e21fe538162f',
    '0b2d8a0de3e239cb502d874d0191b41233490057ceae4332008f6f930c8ae41d',
    '0c6fb43cc9935564acd29a8a885ea0e51f616185a456b11ad874214e80f639ae',
    '0c96e64cb58857503d38a1951b7ee06ac784ce08119720090a386f1b47cebc70',
    '0d94855f3a29f9e7f45d149ebc787d8008e366334e4019df399671ac547dc5fb',
    '1100a5ae835e2a4c16822fd401b0f1578299e9e235a591bcf3d08fc31a09073e',
    '129db987eff3213fb23f07bc7159667bf88223df57700f062b80db35c2c62658',
    '1392ed7982a4c8cdd984abfa414010121ba1956d308a16227f63c677ca859d7c',
    '140af6a8165192be28b8c80e7d830fa4648f2f82832286ba77e0eea30ac7e880',
    '14496c4c84698039c0ec8a502d69c88f861dd6604b79cdcca99161617bc4ee1f',
    '16ce280dc5ea747fb5f4f0c2b5a94271c542343161c9c7e372642f47c884e1fa',
    '180fe7092c645e600b3e416af3715468a45293a8796c2ce2959bf0b901af7983',
    '1a7f6db2734a7e87596a990f70b5d79e9321f5ada41873c50c62850daf2b91db',
    '1a99e5b9e7f04b5df3590bcf1bb5e8e4c37d03ef69e5f0de1d2e923694b289f6',
    '1bca306c8894fe1b3424a6771e8ddc6907600b858e23daca99226b66c061e2d4',
    '1c11d990910eac79e1b238e7aef3fb4d125feeeb8cb9bcee6782200fafe3a5e8',
    '1d2b080865edce8b48198fb88d787411c1f84d10f979908d4cd15000ba32049d',
    '1d471fe96a0a201885bd5f4560619a439fa7dd5b7e691e5ee36069d87e862946',
    '234529f0744a59ac2e364da699047146f8703ce7f3e76f1148afae8380ea60e8',
    '272ddc1844cc860c3a4f3bdde7f68d060504190b24655c782052b0af304c700c',
    '2754731633cd704f70592baa032172254cf35f96f661364cec135f812a92e96f',
    '28fe7b1a62eba38f0b80c6873e1cf88986660500535e760ca70784e1bacf0cd8',
    '293da0a8152fb330963427acb23df627ed3428e70b2d101bda92f07759129077',
    '29c7812fbdfa0b9a5bf0fe3607351ed5e654534bc19df799f9829b7ec0436532',
    '2a51bb209b1cf12fb684c6a14a54d2cf66147a9dc27ed29aaaa29985af83b770',
    '2aa089fad5636f6cca32ae14e6aa1cea6cfe5aa0672620ff2417b35635a52cd9',
    '2c865bf26bda6b5d8aca9c0deeb0a917aa0bc81604b3345117a651036cdb5323',
    '2d6ea9238347679da8bd3b9612f8d37c24f4c8216e9c52c06109b4742ef529f7',
    '2ec9a9187187f7002dd12688b41ee3e10132afc8370d30700517dc95d51c6b2b',
    '2f96887c5b9dea51ec6861eeac948e30493252decc783792c5d8f72668ac5df1',
    '31a9ec0320a5a191948e852cf622c546155285781e120d5af23256bbfd8f4b52',
    '31c350a51fdb8e8a6ab05cca0433a12c22a17a22b968ee7be2156aa1ceb7c13f',
    '3212933dd42b4f2313db1794a842674276efc60445e787b6eadf6e47811cb79d',
    '32cdf2fcdc15c7143e8e3d384457b35beacf969422c5808d4d840f93a3b373ec',
    '33218a221b7565b54f8b1ebd1b9dc04eaaf2d8742e44431db2257409a691a0c7',
    '332c7093ce0eaf57456b7c8194117a2f261b1350aae88908207e68e64713883a',
    '33e029e7388eff4eca28d40840ffe4d92af43982f10ce9042a22971945cc0a00',
    '3772f418ce755f96b0f0b71006c59dd64f1d9757c7dae08750b9e2617e12d5e7',
    '37959639c8456a32fb1f04b242e08dbd5cf231ff93f08637ac524e01c4f823a6',
    '3877b91b19f1c1b8b03cd35572a60eef78641d3308b60625ca5530c1eecdc6cb',
    '3af57ef3e040655eed9082e7c35c5409099cf05c622f5ddbfe2a40267f55f543',
    '3b0a5c214f52a08860f0c9d16564dbadb2bfc3c1751011d8ef664a132ca631e0',
    '3cca56c1f8431320ceb0d62f7e3cc1e732a38f69c696bf48fe7b76bea0909daf',
    '3e42fcde145404b687ff941f92546f4938f29b68b874dea2db03ae48b5b31f4e',
    '3e8ea76d4302740283acb03b872b8856dcea84f3babbcc1a8df2ff46b6fd990f',
    '3fc6efd6b4c6e6c02bd2b38641f05f2cd7047310e1adfa38827fc3234a536bc5',
    '452f5787a0f959afabb0fffbfc4740f1d1f3e3ea646698e124f3d62739fbfb80',
    '4592ee1786cdbffdc808a010fd2c39e27469a3a9e68d567aecc9d1ad41f1548a',
    '4598ce15ca92657843225f4ef3e9d907699f7d78e4f068cf8eabf245b57241ac',
    '4630b77ec79dcbf89975b2170e322db53153b99d8ab2aa1f2790fbb47c1e7325',
    '464e2454770c1259e7f5a2d9322cbb0803bc5f640791324d2d767770f086d602',
    '4ef22b44b61e6cffbe8acea273810f90a38956974bb6f4e9d93ad12c6d63e6de',
    '518d5b5325183c2567314a1ed4f6fc29f53013754e0f3ff13e0799ff706212f7',
    '525770511e9ef1cd0d4c9e31a75e99012f0a1f1ab6c32c50f6d32883143e227d',
    '56e36f1132f70dadf44150d2b29f38bb1558630bb1bf517eb2c71e0376cb6e71',
    '56f21280ed8000e75eb8c009f3f1053e5d2252a8c69bf2946f3f2f3c426f81a7',
    '57340143bfaa479e5f329b8188f64eb4d11dfb78e21a9f7011851b5ddd0c9375',
    '5853668124c70ca32504c350d350de2f202803a97724d0f9b247d87966f25b7b',
    '5913d2c37967e9463f4c63204f17760e864c8f460c188e53c67d6a807f2877c8',
    '5c5a348cc5067b15109c154e9eb94a6375b2f10dad4749775b6c2f6b5a6bb594',
    '5ca92ef33d7f89b39db71b9a0c70afbe13c3ae222741f669741525da7eba912e',
    '5fbd0c5823dff38d9eb237499df3f35fc3eeeadbe422e64c4c4f51167541c2eb',
    '5ff8213cc556e756bbc4bb84adec053d4a4f35e2f485da34b5bb4031c8639d68',
    '61269f7acb3b137ddbcb68f0ba3fba1b138f86acb429c84c016140118c057345',
    '62cc55bea4f2584507609a06a8ea11b8a97a4f4dcc619f493d77e5848b4bf7b2',
    '64d439d8ac88ec65685a4f2dc5a60c58c046f1461e07dab02ffa704b35251178',
    '673a775506033689a49ff55e19c57e71f176ac90a38af397ef4a90decf499f62',
    '681adae589be8bc7160e59836c297da6e85d13ebe3da93b59b572851e306f5d2',
    '6943788c783235ec064484fecfc71708ee1fcc57223fe1abb93723e3c4c68c74',
    '69f543231dc7a6bfbf5082f95393aef5ea2e60640099165ce6c958080a844e3e',
    '6a3e9689f493fd14005462ba14c6f3a3104a55a9e5bcc5dc909280edd589ad90',
    '6c41ae67720117b960b76933465c7733eb86fb50d71a77b38fccf2d45fa61c85',
    '6d2c43cf64a60a96e8da5cb158a7dd3458811618db066c7ccedd61d937145f62',
    '6f23271567da71a2aedeeab6ccbeb232a9a3e793d24e309ffb92f7fe2ec63f35',
    '6f4109eeed091ba52104475f0b56413b3fea9894f4f7c1b1a7806ff02a8897b5',
    '6fc15a35f14882deac4e15b0c4c805a81f58b0416a4ba69d80262c37fa153652',
    '7277158824abe5f1d9ebdf4fa25d6402e0fffc54156ef2425edd95c59707f9ac',
    '730c9a5183db727c824f46450f04fb9427b3072bd4a2a6bdd06569219216c00b',
    '742a6c4eb352679f490a059f0fc7d746c4212ea79de56e7c76d2032e332a0ebd',
    '7852704bb49fd60009134bad18c41e4282a6f8941955f2b2f2c1ed4ca8851005',
    '79fb48098b69033b63a2d97a15031b278fe3fe067b72b5195a82eae6c3fd29c3',
    '7a170fd38968c7633be7356c8427bab97fbd410b5f7f20b7aa1080b502fb0f8f',
    '7a2850f34e0ca25c656b0def404ca6ff14620b9a25dc87fdd161c8690265e550',
    '7bc08b80ad3788892604ea22c3c7c4acab52bfa8215fc34827af79d84832c98e',
    '80412fba366ee4ebd40b5647f1fcd714e086adc7710edcb2280e9bfe0f6bf7b2',
    '81659c67ff35cd2a690125cd1962624c6b0b3d66a2ca5f423b924a001e0b0898',
    '820dad466e6a6befa9d7bed9b83fa9df15fcf08f976474716754205790f87749',
    '83d7df1c5373379e38eaa1436bafadb331a8378fbdce92e1f3d05eaec67a175a',
    '847e11cb86e37af11ba050539ba94028c2801e67c0337d98580ee52fe9e59628',
    '85a5e871f2876a57bc51f28440413251f388c2d09aa1f0dbabc45ac9eec07d97',
    '8a49ad2d2f31211b888f12ea95c4c5c40efa9e6c25a41ce15084e9adc1b62c62',
    '8c7ea3d0caf454347bcd2a90429443bb6047eed227621e0ea3466226c6f5c3ae',
    '8d8a6784fe3a4819ea064f928e00c92aa8bff4304c1b07a9f4eae20195cbf5c5',
    '8ea3fcb9efcb683e46b42098557b1cda54503837d7d6718b2b5d5624db1c88c0',
    '8fb2b765d8bc8e2a02a6f5fec9242feddec5c7cc5e1d0f7d7e01bcf97f572546',
    '92044b0ae2af7c616601fc7fd71cf7402d47a72402bf588225dc868c42b176d1',
    '92d01969b84fa3f582bf9fc6173e4fc13620e17fa87169581b5eff7e6c97fe83',
    '938660b53fd1ffeb89dddc444c5dc3e3e1a15597ca28f2c968ed328af4d4288e',
    '953ad27fe81e2d57bdab898bb5cfbdd3ae6be1f585ec9021559fa333491fb5ac',
    '96cfafd92e02651ff768a5fa67403fdf8b59cc688da51c56938ca0912ba86d22',
    '9ac825ea960a698184dc5ea51a3364f15be19d646669f4a50543698da2eab31e',
    '9c2db8678723ce56385a8a8cdefd8475262022b8f275e7bc0b32291dfdec549a',
    '9f607f81c71cc776e52e89d6ff791494df3d6505fee2ec06c35d03fec92e5f6c',
    'a29086084bd5775d1c22c8bcd5337aaea721c295691d7dd8c5e59164842ac143',
    'a31b5d4a5182072fa0312568adb7e0aa5d3904513efaecf024d188bdf2828eb3',
    'a3caa856ed708bdc73cc3cfd7b730cd1077a8e46647b97f7320bdb27cce3a500',
    'a4410a73346579292bd38e6708eaa8f266346ad737ec7bd85263e14c8f7392c7',
    'a4de14cdc63461ac0a7b5758aa4fbfda61a44cb79228b94a18fc4d7ea535c075',
    'a661eb2fd25e403a77a6c3ff8b9f395f3a4c78b7df0db364988c3139b24d98a1',
    'a79fae4dd9fefdb222210563d7f583fcd22284d8d50eefae60b6037d0aab812c',
    'a8512507e784b5e56bf0255b13d1725a672e738d0eeafbeabe9e1a01d9d2f006',
    'ab28b6c18e40ad918ae8e8158e034786806fb21ce302ad80c4fa39e4720d482d',
    'ad1e5ed9a88765583f7a2cc89e939b36032f2290e5a63fa4806d77822df71d27',
    'ad6c57c1ff0caf60fb77b7a4b3461f58331462e7ef0247dbc2f27cf47395ab4b',
    'ae7e358c4943a345a6b0b5b71ad8a4604ebb45d95fa6d8ce3ef03fa0b053469d',
    'b01377d7578b730fe19ec20d453eb3a8ddb72a8d4016504f83a1c8188bad5a7a',
    'b02a9fa4db62c04e689fab92070ce2ac580635206f30a47ba1be6232c3e3b3b2',
    'b635c78773c08b631fa6a1c1c572f2570d23614eca54e38a3e73c6de6e9ec449',
    'b7002c5dbcdcd5475e9a75d9d4415f538b54f02817469fff59df9693bc8d3b1c',
    'b71a390197da50f485539c8ad1ad1893aa959e9d271e6793681a5ce9cc17f0b5',
    'b86ab52f2461ad5ad601a5b8f4db46f90d69ec4cdc2b35f0bd66f595a6217862',
    'c0d5eee3761afcc200e3bc07ff022831499cdac1beac9f9d5fe2129fd9cad418',
    'c2d068e99a9005f217a08ab8deba848df59e81af24ce1a72d3dccd4229f6c6be',
    'c330f1f28f7df87958d76835a17d8c1d1858f5fb0503d0c677df14bf3a4e9891',
    'c3c1450c382c4f38b90e4faf754388f447eeb2420c19a5c219348b3a396ba6e1',
    'c67910199a1e6302e40ce5fab899be10c20cda1934a70b8c29e794a9eba02825',
    'c7a6ad765e870f01fe011442cc0cdaaf6f687b1d079dc305509318154b3c99b1',
    'c7f6b1eb2113a389061293eabffdd589dc0372c4ef14197033b9a7fb312bd4bf',
    'cadc0654aa1e7a44be276b224b92b5826882ca8bebba1fcea40228e672e1fe94',
    'cae74b6f52764a0602c83e3e99d2ec5a6cc233eb5b488523903d422d4d926149',
    'cb65f330c38530166f89a3c5e560bd7f9e80df4c1b8e2326dc5e44ad5c8cd304',
    'cb7605b6412967026077920e6ce56a1254f25f809c3b3343adaeb326945a15e8',
    'cf3c3a51321d27d30517e7793e96e8048821b063592135e08481e3e4d327a129',
    'cf6df4a0be7136b0551cb10cbb1edee86dcc20827af382572f4b87f5cc09e58f',
    'cfe94bbb4c9d22dc1c2c4658f16116a6ad3f44e4b9c4243f6942b16d494c5ef6',
    'd0a25637236742dc724bce63e67602a28f2a7a572a64fd10d0fdbd4a4b8f2914',
    'd2667f868be4f7e455bfbe5ca3daf152c99c3f918d127b75d18c898fd0fd16ee',
    'd30843de7413a629bd2bd8a991ef5b83afa4735cf17e1dbf75ca3ebd05e325cf',
    'd453e765b3b0523b20819f14f17c7d57127a8a5c270a21cfbdd4579b69738b2a',
    'd5354d4b2121acfdc3498cfc7464f86e9f273f9821588929ec1625ba2dbec6c2',
    'd65717b42257cdc5ecf2032e5ba24e993f2506a964d2b5a406e0c978f302859d',
    'dd57d5b8068bfbf4fbdb9a568277b1136ffb940184f85563b7a164d6209a469c',
    'df43bbf98b674ec1f3e4153a224f459a73b20df9a34939f59b3da3499ac650fe',
    'dfaabc4fe2d7d343c729510a455b31c4fe02f2c3a22baf919ac2fb5b01f146e9',
    'e1cfc30771b3ea1847bf2919e58225c546d9061fb0c23263e70d71941372ba6a',
    'e21e85fe7ed3d663d0a2f8bf99bcc07de998be56eadf3aaffe9195ebbe83f4f2',
    'e25df615fd5efd50bd1860a5a3c5e4cd351d23b041f232b19c16b7c8d6bb06fc',
    'e307ffce2a4e72ba2d6808432d6befc17773d58945e62f67db689b7a84c1559a',
    'e3a779a402ab5fe333f64202f6e17f8a1aeacbe8fc8604cc9232ddc49ad04cfe',
    'e4ad06aebeff0e27d8e07f0440475ffb6e4cb4f6ae5fe8f93c0022d16661c1a8',
    'e95a57c37b7a6c38c3fef602648223078c80602398663f714b074b830e7d75fc',
    'e98477195185c6c833cef8eb9935a7870ba8bcb6c6cd53612f203fc129a09821',
    'ebe51545d77d26a1de7a97821dd93cead15e1d348678c3c2b228173979858f48',
    'ebe88a8104115f93947dce0c51b4dfa6b845749b0351973dadf301bf653f5e1c',
    'ee93f939d44353d5f413a0fdd503f2899693df183ae2c9df038ddf494f8fae82',
    'ef778fcad0b5e3521eb1e11e21f73212d212ba4a6f4bcba4e5794c57c242f5d5',
    'efb5ffebff15e202bb6a3c0ea0d18c5c17a20430c5f49099a9542a5206674662',
    'f079b5e2bb2cbe5e451e3e9705a31a086bab65c152e7e8c260513c641df39eb7',
    'f18da0870350a939b05327f08125058958a246ed7842257ba2f786c5c8922ea9',
    'f323eff49a9c1b2b9ca9e04c3097dda881c4532be0995d49b080f65e1a658aeb',
    'f341ee43d2be745ef420883e534ef2cd6fab7ef02ee5cfa22ddcabdcfd20fea0',
    'f431136e585ddd2339569638cdc58c1ee57c0ad2b4edb12f7c20fc13710a341b',
    'f7f666cd30dafeb8a717b22f9f03b20494b8871bce9b23e8c9b2bc03ee935510',
    'f9cfb44bac8a780484cd8c180117f97f6d41caa8bf0146b05f1541c23581c871',
    'fadc47796761fcb4b1fe779002ecfc7e07ad4e1bf83df5873046487265cd17be',
    'fb87acd04461599fb6db5fba2902d3645be57d861ecdcab341529a52129d8f84',
    'fbe3653fc781e0811674f351e3029e705cfcd041614e3e0f6208d561140cee43',
    'fc7fea27a52e33278eebad5ee8b3ebeadfc5a0c180be66131b159edacfe6b918',
    'fdb457e0fc75d85d6914e2bc4c1115c1a6f72e1e3a08a214b638260217c6aa84',
}) | frozenset(REVIEWED_P1_ELF_SHA256)

# Exact, evidence-backed ELF token aliases used by the stock dev/runtime
# scripts.  `convSplitHW.elf` is the on-device push name of
# `conv_16x16_c16_oc16_3x3_f16.elf` (same sha256 1c11d990910eac79... as
# artifacts/mac-analysis/kernels/elf18_convSplitHW.elf; see
# tools/xmnpu_e2e_model.py `_static_elf_candidates`, tools/test_xmnpu_conv_graph.py
# and tools/test_xmnpu_fsr402_body.py).  Aliases are *not* applied by default
# for backwards compatibility; xmnpu_preflight passes PINNED aliases explicitly.
# This is a name alias, not a waiver: the resolved file is still validated and
# its sha256 must be in BASELINE_ELF_SHA256 to receive policy waivers.
KNOWN_ELF_ALIASES: Dict[str, str] = {
    "convSplitHW.elf": "artifacts/xmnpu/conv_raw/conv_16x16_c16_oc16_3x3_f16.elf",
}

BASELINE_PLAN_SHA256 = frozenset({
    '00344e81e3bf37c1026f73df6fc8f5625caf929c1f759101a139dc57de729a39',
    '018200bde1de5dae45bd83a8f5bf34e0231ba1dc0cfd476ae14f6b88131d952f',
    '0a66b3e1a1ddb44e2bab7e14cd9de00a6d0f1af84df37da87a2a7fa15a906b41',
    '0c43cd240175e306c5c4060f8519a6e3d3de0ea43490986dd886f8d495870729',
    '176f2c9ea49e790e512636e6a379414a0532f4af8bd506939a947959301e9238',
    '18ea55524ed7d2eaa82d0c60244595d1322b7e06076cdefba90612bc1e776642',
    '19ceb5c180d1d948d70d5333b83abf4701a1db23fa3c56a8c1f97795e4392551',
    '1c335c8b8aa960d83657ed1f6304ca22cc5e440c5cebb91dc8b0442fc907c59f',
    '1d9979a4e42ae63b4ec689cfde5aec7a9d7f7b340adc05c8c4b3ccbae1d43f74',
    '211f9c977d18b3242fe0548779087ff726b6eb8896e2e2491fa86b00d17f8a9d',
    '2307b938154d51fab7745737e74ee39c199ce745422abbff3988bac1a3d851b0',
    '2a29d979e0ecd2f70e4825312c5dc96f9dce2fadd7577c811316d0f8632bf46f',
    '2ae9c339c62def6051bd405b6d20680a25c4dfd717277594b54e90e1e07f1241',
    '2cde1f68591c949147df7ccbf6b749c02009b8820b1fd7e958efb45babc748a4',
    '36fb41f416ea4a53d59f8e36631c16807b9035b989f569593fc07c9b2c766d82',
    '374a59a7a97c89144f5f60b29e4a221fdc8d4c241e1afae848c51b8e5d18f520',
    '3978ad619b16b8a1ae3e56d99e23173b283750b2ea236e15f728fd88281ed418',
    '3d0dc9b4d867ea439e4708cc19135045d36c84f264d0335f69bedc95dafdc59e',
    '4a6af6a91407794eb38c6d376c1cae2c39125e6adb024de68f93ca2f36190b7b',
    '4b2d6ee394f0a7f83d4ec6feac0e3bdd8180d5aa5a04730c67bf63e6ee7fcd23',
    '4b71d8c38fb300c1fc1ccd4d32b6c17b8345b17e651a2cc7a360f40648b3ecb9',
    '4d2e414c5f66a5ac6f9d8405c53735cf010a92cdbd90234211676edc4292c57e',
    '4d9020a121dc1ad12b615f1b26caadbd4744e5ffe3a52858ef84cca9e8cde477',
    '4dd9dd5d7a974ac1982d172b9dd72d85e42c27a55f0044db9538e64e1bfd121e',
    '528e8d0150419ff4f3ff62248d552fe08e868b8cf6fed4aa9cde6b30c6ac4f97',
    '59e9b9f095a36c36cbce3262bd42b36cb57d90fb5a4923088b1386b44750d6ea',
    '5aac7bf35303639aa6b178aefd7cdd679a5a55901cd861aa1063567c5e8dffa8',
    '5bb7e6f25aa467e6afb658c2b77defbdfe6111fc98ec4c53b21648847a4ac0a9',
    '5bcf9afaaefda28031659802e2b67d9d1aba12d931e2c82e7dddec34d94ec814',
    '6439a9e100ff26ba95606bce756dbeb34e3a2641631ef8c2ed01214b59bcb115',
    '6678d2ed0b65d52626e68507ece3b410634c5b87071e43304ac254786ed01b81',
    '676679b666ace07b3a1c3f0fd2e4f2213028303493dcde739cd477165c916ac8',
    '680ef0cea77b1f7ce1e586ac662a82538c56c8b76ed51610cf4c5eee7423183c',
    '6aec1d6902423a5a4e9a4c238657cccfc76486abca4f3fe6f1ff33f38be9a0da',
    '6c19d588bc3fade46a147324ceec70fdae7c8f37b16e44eee881ef8e8dc4aacc',
    '70fe3159eaa87f985182421768033f7e211cd36ae7345a616168261b10d54d2f',
    '71125192520a6df3a1b162e6d4aa2f7ebc21dba17176d371577bd101b9598a6d',
    '8197fca049214b4d757ed8fa4428cb8f9fbf5a1ddcbe66867af8cb70d9227a17',
    '82b9ea70e230458538f65a94a9109be8459abcd7f7d9ae4f4b3b6018608d9bd0',
    '834ab8fcd0f8cb1b3c74f6ba7892798c835a1fd6f2e12a6f33d7ab0c48cf6bf6',
    '863d54e6ae1ccadfcae4636720fbe1f565e669118ab1a184ce55430113ab1e21',
    '8cd298c1054b61da94b7db9de8a76b1a80db7fef63786971175caf60ff5a9143',
    '8e8150cba41fe283faaae56ed1ff726600b9a374cffec3d62ec20897e9484856',
    '919bce0f031debc29bb6d26a89b2b99686f84ff8f0f1eac82c953e213a96b8e1',
    '9222fc4e5569cfa40039786aab016ec687a17ee76e1975a3f81130995ddb7c78',
    '96350b119a784d1cf792b39728fdabd116c20b2f8f7da0957d6d228e91589763',
    '9918b5ffa9329b5e135973190cf282cb721202f34b72d90f45d086af7d6c8b15',
    '9c839f9a752366c859793d990b4a1babb423d44e5e59988b9b095f809488e8e0',
    '9ca7a6a0e5f22f69a2a188eccf945f18e18fe2c3c0fb4a98905abbafca017560',
    '9d3b63f7d59bd1530f54409f2eb6770558081da0686e3a4d4a0f7bd9f28c697c',
    'a0ceac1e35f3ae2ab0d44654c16a0a66017c95e1fa32135e15b7f1c6aad84f12',
    'a19bd5da8c6266442d71ae23c275b3dd44837072b038949c737959087a9e2830',
    'a2a223be56eb27f40ca6df78955292baa196fe932b7ce8d4318cad1d8dd10a7d',
    'a2f8bb0ac8d3a4f05536aa692726ef2c5bd5006589a273ae8f4a248c96abbe9f',
    'a517d7a5db55bb82b586e0763eee55f9ea59cf731f76fa9083977c720761be87',
    'a8192108111040c5cea293e4605805cb1db0f3dd0854c49ffda51e1315a815a3',
    'a84c2e71da51ce3b67616f71f1015f391babccbbe7fb1b79571ed66b30681733',
    'aa5eba7eab6a81c808b9dce68923c597ed5ba3858ca761827511f5532d275f9f',
    'ac60bdd90d3e7b44b8c9a051f282897cd0871a4c5e8a3a9e030b86103e63666e',
    'acbc34f2f42f78bc344a2f13ae8ae3c8da566c12c3dbd41c5922471cf8d06609',
    'af87b201327c8dac38271290fa8d1b96c9585fb11ca0a506075f230abd1cd46f',
    'b06d4392b81fa1f0882917ccf10d1afe5d53f13b94af8ecc9943f0d880847d4a',
    'b104e3bc1d48370960146ccc61b9e2066b24b83a176f0cf345afe6e5712aa4ca',
    'b2903c15924764b786c771c333d94e3cf094757e1409ab11526b7c2db257f2e4',
    'b34ac6c0893c3c8594b809ce80ca159e0ea58cf46a5a3f32393951690c8698f3',
    'b353ebb9906590cc4202a38bdd8c70b52928d80c4a6256664303a61574e633ab',
    'b3b88291bdc61ae6f8e0ef28c03bd4e655474123f462cead4e6e79305d1595dd',
    'baa3a46a22b386185df774a937ab03950b262389e58b90e9b6b194f9626ea3e2',
    'bbc58edf1c6d37950bf6959327605e8dd7866cc8d60013663570d5c34078eaf7',
    'bbf0a7319ac55ed0ba25cd102663e166f9dfadde01d8e3bd12cdd9c723f1dae6',
    'c12b3cb6ed92b9c7bd92eeda89e5956e6106f40fa6225e100aec3b4f8ba12479',
    'c2dd26a96ffe04dcbb5df817fdf0f19fe7002e8d1f1761255a038f4e43ca2f8f',
    'c72f40a8b8d8ebf0a45fd9c56b69bfd6b0930c3428ed4c333563b9ad123064d9',
    'cff770c2cef0424453b89360aff0d55091d7fae4b071e441d0c474d9c14a80e3',
    'd12084a160ebca21b735008bd0171a1ee1cb96e999d578f044727323371e2764',
    'd1a7fa7760ae4a50bccbc865d09b73bdef6195b8295de693083d160d1249548d',
    'd36441aae8687e4e48a73f5703e91766fa2c8a0cad02e267e0353ed6f33b4c59',
    'd3e9750adbb89cbd4d490ec453879d3cf33cc68c2745f38accc402372c047c98',
    'd41926e986695cd2bf9ade2d9bc047b1d10c9f58a291b4d39af61eb14e7fd20d',
    'd6006986b23d9e4cf6462c303000e3ad24747b5649f1bd099e4741db2c88205f',
    'd6b1c88ecb89280f1553ab8fa1a7dcb806f3414eaf67c1985ee9a1fd42f1e3bb',
    'd6bcf9565c5047795f9652cb8a2aa3e7a84efdf5ded417d0c248713618c43661',
    'd9538c4cc2d05c3591bc45f866179c9e524c119f9e47f826151a5d872d54171e',
    'd9a0345d6cb3a8251bb2fab72aeaddb488bd75998971607aabf544b43b777cba',
    'daf724849afb7c892c2aacd476c3cde069eac0a0c7823837c0db2ce4144f1843',
    'dba301b4367107c1ea3920c26245240dfa663bd8e05e286d0ca9f2b81defc4b7',
    'e0a68e433d533e7685b8e9b38e57aa4eb7376231c30490e02890e7a7fee78a5e',
    'e20d83c25693c599d0a7592efdb2864af8dd1b0145bd0c75d3474bd9fefc9947',
    'e439b9b023bcbcd1b89dba41cb9a2bcb3d63463e25102dd6d984dba0bc7446c5',
    'ec10269ec68ceb13e2ff9d292916d065041347f413a0f4cfd5a3aa7b5487c4fd',
    'ec506c9e4dd63bc2ca080de43d011b1be2f08bac19cc9506b0409a18215903c5',
    'f073ad64768363110fca79f0e05de8b8ba93a0f735c3fe39d900b44a1dad112f',
    'f1787e948e17c36834c702c91d4eab511bd19d3857c2b96c3268b16f95fea417',
    'f79ba51cea2cb4256cf9857cef521dd769e9b6a47d0362ff3dc0b2e54671f995',
    'fa16f9cf9298834572d9b7d6547a8022022645b82a07838b4750cf3d3e581ebd',
    'fc009131a947f473f8db2d70415cda06ad563961c356127af54595eec2fa587f',
})

# Hard hazards that are never waived even for a baseline digest.
NONWAIVABLE_CODES = frozenset({
    "GUARD_IO_ERROR",
    "ELF_TRUNCATED_HEADER",
    "ELF_BAD_IDENT",
    "ELF_PHDR_BOUNDS",
    "ELF_SHDR_BOUNDS",
    "ELF_SECTION_BOUNDS",
    "ELF_SECTION_NAME_BOUNDS",
    "ELF_META_TRUNCATED",
    # task-72: dynamic Elem ELF provenance is a hard safety property; a
    # baseline SHA waiver must never hide a forged/tampered/unknown kernel.
    "ELF_ELEM_PROVENANCE_MISMATCH",
    # task-77: dynamic TileIR ELFs (tile_<12hex>.elf) must carry a
    # byte-exact builder recipe/replay provenance plus the structural v1
    # contract.  A baseline SHA waiver must never hide a forged/tampered
    # kernel or a missing recipe.
    "ELF_TILEIR_PROVENANCE_MISMATCH",
    "ABI_DTYPE_UNSUPPORTED",
    "ABI_SLOT_OVERLAP",
    "ABI_PARAM_SIZE",
    "ABI_PARAM_TYPE2",
    "ABI_ARG_COUNT_SHORT",
    "ABI_QUOTA_EXCEEDED",
    "CFG_FALLOFF",
    "CFG_BRANCH_OOB",
    "CFG_SELF_LOOP",
    "PLAN_PARSE",
    "PLAN_NO_BUFFER",
    "PLAN_EDGE",
    "PLAN_DEP",
    "PLAN_DUP_NODE_ID",
    "PLAN_SUBBUF_PARENT",
    "PLAN_SUBBUF_DUP",
    "PLAN_SUBBUF_RANGE",
    "PLAN_BUF_REDECLARED",
    "E_CONV_GEOMETRY",
    # task-71: stock gather*TmaSt kernels are only verified for K<=64 /
    # <=2048 block threads; K>64 (and split-block_y variants) fail on device
    # or can hang the NPU.  A plan/ELF digest waiver must never hide it.
    "E_GATHER_THREADS",
    # task-76: fixed tile_pointwise_f32.elf plan contract (TMA pairing,
    # R<=65535, R*512*4 buffers, launch attrs).  These are layout/safety
    # invariants of the reviewed ELF, never hidden by a plan SHA exemption.
    "PLAN_VECPOINT_ARGS",
    "PLAN_VECPOINT_TMA",
    "PLAN_VECPOINT_ROWS",
    "PLAN_VECPOINT_BUFFER",
    "PLAN_VECPOINT_LAUNCH",
    # task-70: advisory capacity warning, intentionally not waivable so a
    # baseline plan SHA cannot hide the single-instantiate hazard.  Still
    # non-blocking (WARN; only --fail-on-warn fails on it).
    "PLAN_LARGE_INSTANTIATE",
    "HOST_TEXT_RUN_ALIGN",
    "HOST_TEXT_BLOCK_RANGE",
    "HOST_TEXT_EMPTY_KERNEL",
    "HOST_TEXT_NO_KERNEL",
})

# task-70: observed libxnumd single-instantiate limits (notes/xmnpu-fsr402-fast.md
# §9.1, notes/xmnpu-runner.md).  These are advisory boundaries only: large plans
# are legal when the runner splits them (xmnpu_e2e_model.py >4096 auto-adds
# --split-nodes 3000 --no-inspect).
PLAN_LARGE_INSTANTIATE_THRESHOLD = 4096
PLAN_SINGLE_INSTANTIATE_OBSERVED_MAX_NODES = 7081
PLAN_SINGLE_INSTANTIATE_OBSERVED_MAX_ARGBYTES = 1622452

# task-71: observed safe envelope of stock gather*TmaSt kernels
# (notes/xmnpu-mvs-probe.md §2.1, notes/xmnpu-guard.md §9.25).
#   * K=63/64 PASS; K=65/66/80/128 FAIL on device.
#   * K>block_y split variants (k65_by64/k66_by64/k128_by64/k128_by32) also
#     FAIL: the kernel has no loop along K, so changing block_y does not make
#     a larger K safe.
#   * stock launch is block={32,K,1} => 32*K threads; K=64 => 2048 threads.
# The plan checker rejects any gather*TmaSt node outside this envelope:
# block threads > 2048, block_y > 64, or either K u32 slot > 64.  This is
# deliberately fail-closed and never waivable.
GATHER_TMA_MAX_BLOCK_THREADS = 2048
GATHER_TMA_MAX_BLOCK_Y = 64
GATHER_TMA_MAX_K = 64
# xmnpu_graph_compiler.py GATHER_SPEC emits 11 args: 3 descriptor/pointer
# args followed by 8 u32 scalars in the order
#   outer, inner, K, D, inner, K, 1, 1
# K therefore appears at u32 index 2 and 5 (K and inner are swapped relative
# to the intuitive (outer,K,inner,D,...) order).
GATHER_TMA_K_U32_SLOTS = (2, 5)

# Safe codegen template-contract violations (task-51) are always hard: a
# baseline SHA waiver must never hide a broken safe-template structure.
TEMPLATE_NONWAIVABLE_CODES = frozenset({
    "TEMPLATE_CONTRACT_UNKNOWN",
    "TEMPLATE_SHA_UNKNOWN",
    "TEMPLATE_NAME",
    "TEMPLATE_LAYOUT",
    "TEMPLATE_META",
    "TEMPLATE_SKELETON",
    "TEMPLATE_CONTROL",
    "TEMPLATE_BODY",
    "TEMPLATE_SYNC",
    "TEMPLATE_TMA",
    "TEMPLATE_CFG",
    "TEMPLATE_CFG_FALLOFF",
    "TEMPLATE_CFG_OOB",
    "TEMPLATE_CFG_SELF_LOOP",
    "TEMPLATE_CFG_NO_EXIT",
    "TEMPLATE_UNREACHABLE",
    "TEMPLATE_REG",
    "TEMPLATE_OP",
    "TEMPLATE_TARGET",
})
NONWAIVABLE_CODES = NONWAIVABLE_CODES | TEMPLATE_NONWAIVABLE_CODES


def _is_waivable_code(code: str) -> bool:
    return code not in NONWAIVABLE_CODES


# ---------------------------------------------------------------------------
# Report / findings
# ---------------------------------------------------------------------------

@dataclass
class Finding:
    severity: str                 # ERROR | WARN | INFO
    code: str
    message: str
    path: Optional[str] = None
    line: Optional[int] = None
    kernel: Optional[str] = None
    addr: Optional[int] = None
    count: int = 1
    waived: bool = False
    waiver: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        d: Dict[str, Any] = {
            "severity": self.severity,
            "code": self.code,
            "message": self.message,
            "count": self.count,
        }
        if self.path:
            d["path"] = self.path
        if self.line is not None:
            d["line"] = self.line
        if self.kernel:
            d["kernel"] = self.kernel
        if self.addr is not None:
            d["addr"] = hex(self.addr)
        if self.waived:
            d["waived"] = True
            d["waiver"] = self.waiver
        return d


class Report:
    """Validation result for one ELF or one plan."""

    def __init__(self, target: str, kind: str, strict: bool = True):
        self.target = target
        self.kind = kind                 # "elf" | "plan"
        self.strict = bool(strict)
        self.findings: List[Finding] = []
        self._agg: Dict[Tuple[Any, ...], Finding] = {}
        self.waiver_reason: Optional[str] = None
        self.waivers: Dict[str, Dict[str, Any]] = {}
        self.sha256: Optional[str] = None
        self.notes: List[str] = []
        self.elapsed_s: float = 0.0

    # -- baseline exemption ------------------------------------------------
    def set_waiver_reason(self, reason: str) -> None:
        self.waiver_reason = reason

    def note_waiver(self, code: str, count: int, reason: str, source: str = "") -> None:
        ent = self.waivers.setdefault(code, {"count": 0, "reasons": []})
        ent["count"] += max(1, count)
        if source:
            text = "%s [%s]" % (reason, source)
        else:
            text = reason
        if text not in ent["reasons"]:
            ent["reasons"].append(text)

    # -- adding findings ---------------------------------------------------
    def add(self, severity: str, code: str, message: str, *,
            path: Optional[str] = None, line: Optional[int] = None,
            kernel: Optional[str] = None, addr: Optional[int] = None,
            key: Any = None, count: int = 1,
            waived: bool = False, waiver: Optional[str] = None) -> Finding:
        if severity not in ("ERROR", "WARN", "INFO"):
            raise ValueError("bad severity " + severity)
        # Baseline exemption: only policy/non-hard codes, never hard hazards.
        if (self.waiver_reason and not waived and _is_waivable_code(code)
                and severity in ("ERROR", "WARN")):
            if severity == "ERROR":
                severity = "WARN"
            waived = True
            waiver = self.waiver_reason
        if path is None and self.kind in ("elf", "plan", "template"):
            path = self.target
        if key is not None:
            akey = (severity, code, key, waived)
            ent = self._agg.get(akey)
            if ent is not None:
                ent.count += count
                if waived:
                    self.note_waiver(code, count, waiver or "", "")
                return ent
        f = Finding(severity=severity, code=code, message=message, path=path,
                    line=line, kernel=kernel, addr=addr, count=count,
                    waived=waived, waiver=waiver)
        self.findings.append(f)
        if key is not None:
            self._agg[(severity, code, key, waived)] = f
        if waived:
            self.note_waiver(code, count, waiver or "", "")
        return f

    def policy(self, code: str, message: str, *,
               strict_sev: str = "ERROR", lax_sev: str = "WARN", **kw: Any) -> Finding:
        sev = strict_sev if self.strict else lax_sev
        return self.add(sev, code, message, **kw)

    def hard(self, code: str, message: str, **kw: Any) -> Finding:
        return self.add("ERROR", code, message, **kw)

    def info(self, code: str, message: str, **kw: Any) -> Finding:
        return self.add("INFO", code, message, **kw)

    # -- result ------------------------------------------------------------
    @property
    def errors(self) -> List[Finding]:
        return [f for f in self.findings if f.severity == "ERROR"]

    @property
    def warnings(self) -> List[Finding]:
        return [f for f in self.findings if f.severity == "WARN"]

    @property
    def infos(self) -> List[Finding]:
        return [f for f in self.findings if f.severity == "INFO"]

    @property
    def ok(self) -> bool:
        return not self.errors

    @property
    def waived_count(self) -> int:
        return sum(v["count"] for v in self.waivers.values())

    @property
    def waived_finding_count(self) -> int:
        return sum(f.count for f in self.findings if f.waived)

    def has_code(self, code: Optional[str] = None, severity: Optional[str] = None,
                 waived: Optional[bool] = None) -> bool:
        for f in self.findings:
            if code is not None and f.code != code:
                continue
            if severity is not None and f.severity != severity:
                continue
            if waived is not None and f.waived != waived:
                continue
            return True
        return False

    def codes(self, severity: Optional[str] = None) -> Dict[str, int]:
        out: Dict[str, int] = {}
        for f in self.findings:
            if severity is not None and f.severity != severity:
                continue
            out[f.code] = out.get(f.code, 0) + f.count
        return out

    def to_dict(self, show_info: bool = True) -> Dict[str, Any]:
        fs = [f for f in self.findings if show_info or f.severity != "INFO"]
        return {
            "target": self.target,
            "kind": self.kind,
            "strict": self.strict,
            "sha256": self.sha256,
            "ok": self.ok,
            "counts": {
                "errors": sum(f.count for f in self.errors),
                "warnings": sum(f.count for f in self.warnings),
                "infos": sum(f.count for f in self.infos),
                "waived": self.waived_count,
            },
            "findings": [f.to_dict() for f in fs],
            "waivers": self.waivers,
            "elapsed_s": round(self.elapsed_s, 4),
        }

    def text(self, show_info: bool = False, summary: bool = False) -> str:
        lines: List[str] = []
        tag = "PASS" if self.ok else "FAIL"
        lines.append("== %s %s : %s (strict=%s errors=%d warnings=%d infos=%d waived=%d) ==" % (
            self.kind.upper(), self.target, tag, self.strict,
            sum(f.count for f in self.errors),
            sum(f.count for f in self.warnings),
            sum(f.count for f in self.infos),
            self.waived_count))
        if not summary:
            order = {"ERROR": 0, "WARN": 1, "INFO": 2}
            fs = sorted(self.findings, key=lambda f: (order[f.severity], f.code, f.line or 0, f.addr or 0))
            for f in fs:
                if f.severity == "INFO" and not show_info:
                    continue
                loc = ""
                if f.path:
                    loc += f.path
                if f.line is not None:
                    loc += ":%d" % f.line
                if f.kernel:
                    loc += " kernel=%s" % f.kernel
                if f.addr is not None:
                    loc += " @%#x" % f.addr
                n = " (x%d)" % f.count if f.count > 1 else ""
                w = " [WAIVED: %s]" % f.waiver if f.waived else ""
                prefix = ("%s %s" % (f.severity, f.code))
                lines.append("  %s %s%s: %s%s" % (prefix, (" " + loc) if loc else "", n, f.message, w))
        if self.waivers:
            lines.append("  waived summary:")
            for code in sorted(self.waivers):
                ent = self.waivers[code]
                reason = "; ".join(ent["reasons"][:2])
                if len(ent["reasons"]) > 2:
                    reason += "; ..."
                lines.append("    %s x%d: %s" % (code, ent["count"], reason))
        return "\n".join(lines)

    def __str__(self) -> str:
        return self.text()


# ---------------------------------------------------------------------------
# ISA policy tables (helpers)
# ---------------------------------------------------------------------------

def _op_b4_key(op: int, b4: int) -> Tuple[int, int]:
    return (op, b4)


def _b4_known(op: int, b4: int) -> bool:
    return op in KNOWN_OP_B4 and b4 in KNOWN_OP_B4[op]


def _decode_word(w: int) -> Dict[str, int]:
    return {
        "op": (w >> 52) & 0xFFF,      # (b7<<4)|b6h
        "reg": (w >> 44) & 0xFF,      # (b6l<<4)|b5h
        "b5l": (w >> 40) & 0xF,
        "b4": (w >> 32) & 0xFF,
        "low": w & 0xFFFFFFFF,
    }


def _signed20(low: int) -> int:
    v = low & 0xFFFFF
    return v - 0x100000 if (v & 0x80000) else v


def _fmt_word(w: int) -> str:
    f = _decode_word(w)
    return "op=0x%x b4=0x%x low=0x%x reg=0x%x b5l=0x%x" % (
        f["op"], f["b4"], f["low"], f["reg"], f["b5l"])


def classify_sync_word(word: int) -> Dict[str, Any]:
    """Classify a d60 sync/barrier word against the observed corpus table.

    Returns a dict with ``variant_known``, ``fields_ok``, ``verified`` and
    ``status`` in {verified, known_unverified, unknown_fields, unknown_variant}.
    Only the documented (d60/01 b4=1, reg=0, low=0, b5l=1) form is verified;
    every other observed d60 variant stays a waivable policy finding.
    """
    f = _decode_word(word)
    op, b4, reg, low, b5l = f["op"], f["b4"], f["reg"], f["low"], f["b5l"]
    if op != SYNC_OP:
        return {"sy": False, "op": op, "b4": b4, "reg": reg, "low": low,
                "b5l": b5l, "variant_known": False, "fields_ok": False,
                "verified": False, "status": "not_sync"}
    exact = (op, b4, reg, low, b5l) in VERIFIED_SYNC
    ent = SYNC_VARIANT_TABLE.get((b4, b5l))
    variant_known = ent is not None
    fields_ok = bool(variant_known and reg == 0 and low in ent["lows"])
    if exact:
        status = "verified"
    elif variant_known and not fields_ok:
        status = "unknown_fields"
    elif fields_ok and not exact:
        status = "known_unverified"
    else:
        status = "unknown_variant"
    return {"sy": True, "op": op, "b4": b4, "reg": reg, "low": low,
            "b5l": b5l, "variant_known": variant_known,
            "fields_ok": fields_ok, "verified": exact, "status": status}


def classify_control_word(word: int) -> Optional[Dict[str, Any]]:
    """Classify branch/control forms and validate their observed field shape.

    Branch displacement is 20-bit signed in low[19:0] (unit 8 bytes, PC
    relative).  d44/04 and d4c/06 are unverified control markers (not
    branches); d4c/06 must be the exact zero-payload word.  Returns None for
    words that are not a modeled control form.
    """
    f = _decode_word(word)
    op, b4, reg, low, b5l = f["op"], f["b4"], f["reg"], f["low"], f["b5l"]
    spec = CTRL_FORM_SEMANTICS.get((op, b4))
    if spec is None:
        return None
    form_ok = reg in spec["regs"] and b5l == spec["b5l"]
    if spec.get("pc_relative"):
        form_ok = form_ok and (low >> BRANCH_IMM_BITS) == 0
    if "exact_word" in spec:
        form_ok = form_ok and word == spec["exact_word"]
    return {"op": op, "b4": b4, "reg": reg, "low": low, "b5l": b5l,
            "spec": spec, "branch": bool(spec["branch"]),
            "pc_relative": bool(spec["pc_relative"]), "form_ok": form_ok,
            "imm": _signed20(low) if spec["branch"] else None}


def _ctrl_context_ok(op: int, b4: int, i: int, words: List[int]) -> bool:
    """Check observed sync/control neighbourhoods for d44/04 and d4c/06."""
    if op == 0xD44 and b4 == 0x04:
        return (i >= 2 and i + 2 < len(words)
                and words[i - 2] == _SYNC_D44_04_PREV[0]
                and words[i - 1] == _SYNC_D44_04_PREV[1]
                and words[i + 1] == _SYNC_D44_04_PREV[0]
                and words[i + 2] == _SYNC_D44_04_PREV[1])
    if op == 0xD4C and b4 == 0x06:
        return i > 0 and words[i - 1] in _SYNC_BEFORE_D4C06
    return True


# ---------------------------------------------------------------------------
# ELF raw parsing
# ---------------------------------------------------------------------------

class ElfError(Exception):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code
        self.message = message


@dataclass
class Section:
    index: int
    name_off: int
    type: int
    flags: int
    addr: int
    offset: int
    size: int
    link: int
    info: int
    align: int
    entsize: int
    name: str = ""
    data: Optional[bytes] = None


@dataclass
class ProgramHeader:
    index: int
    p_type: int
    p_flags: int
    p_offset: int
    p_vaddr: int
    p_paddr: int
    p_filesz: int
    p_memsz: int
    p_align: int


@dataclass
class RawElf:
    path: str
    data_len: int
    e_type: int
    e_machine: int
    e_version: int
    e_entry: int
    e_phoff: int
    e_shoff: int
    e_flags: int
    e_ehsize: int
    e_phentsize: int
    e_phnum: int
    e_shentsize: int
    e_shnum: int
    e_shstrndx: int
    phdrs: List[ProgramHeader]
    sections: List[Section]
    shstrndx: int
    header_fields: Dict[str, Any] = field(default_factory=dict)


def _parse_elf_raw(data: bytes, path: str) -> RawElf:
    n = len(data)
    if n < 64:
        raise ElfError("ELF_TRUNCATED_HEADER",
                       "file too short for ELF64 header (%d bytes)" % n)
    if data[:4] != b"\x7fELF":
        raise ElfError("ELF_BAD_IDENT", "bad ELF magic %r" % (data[:4],))
    if data[4] != 2:
        raise ElfError("ELF_BAD_IDENT", "not ELFCLASS64 (ei_class=%d)" % data[4])
    if data[5] != 1:
        raise ElfError("ELF_BAD_IDENT", "not little-endian ELF (ei_data=%d)" % data[5])
    try:
        (e_type, e_machine, e_version, e_entry, e_phoff, e_shoff, e_flags,
         e_ehsize, e_phentsize, e_phnum, e_shentsize, e_shnum,
         e_shstrndx) = struct.unpack_from("<HHIQQQIHHHHHH", data, 16)
    except struct.error as exc:
        raise ElfError("ELF_TRUNCATED_HEADER", "ELF header unpack failed: %s" % exc)
    if e_shnum == 0:
        raise ElfError("ELF_SHDR_BOUNDS", "e_shnum=0 (no section header table)")
    if e_shentsize < 64:
        raise ElfError("ELF_SHDR_BOUNDS",
                       "e_shentsize=%d < 64; section headers unreadable" % e_shentsize)
    if e_shoff > n or e_shnum * e_shentsize > n - e_shoff:
        raise ElfError("ELF_SHDR_BOUNDS",
                       "section header table [%#x,+%d*%d) exceeds file size %d"
                       % (e_shoff, e_shnum, e_shentsize, n))
    if e_phnum:
        if e_phentsize < 56:
            raise ElfError("ELF_PHDR_BOUNDS",
                           "e_phentsize=%d < 56; program headers unreadable" % e_phentsize)
        if e_phoff > n or e_phnum * e_phentsize > n - e_phoff:
            raise ElfError("ELF_PHDR_BOUNDS",
                           "program header table [%#x,+%d*%d) exceeds file size %d"
                           % (e_phoff, e_phnum, e_phentsize, n))
    if e_shstrndx >= e_shnum:
        raise ElfError("ELF_SHSTRNDX",
                       "e_shstrndx=%d >= e_shnum=%d" % (e_shstrndx, e_shnum))

    phdrs: List[ProgramHeader] = []
    for i in range(e_phnum):
        off = e_phoff + i * e_phentsize
        try:
            (p_type, p_flags, p_offset, p_vaddr, p_paddr, p_filesz,
             p_memsz, p_align) = struct.unpack_from("<IIQQQQQQ", data, off)
        except struct.error as exc:
            raise ElfError("ELF_PHDR_BOUNDS", "program header %d unpack failed: %s" % (i, exc))
        if p_offset > n or p_filesz > n - p_offset:
            raise ElfError("ELF_PHDR_BOUNDS",
                           "PT #%d file range [%#x,+%#x) exceeds file size %d"
                           % (i, p_offset, p_filesz, n))
        phdrs.append(ProgramHeader(i, p_type, p_flags, p_offset, p_vaddr,
                                   p_paddr, p_filesz, p_memsz, p_align))

    secs: List[Section] = []
    for i in range(e_shnum):
        off = e_shoff + i * e_shentsize
        try:
            (sh_name, sh_type, sh_flags, sh_addr, sh_offset, sh_size,
             sh_link, sh_info, sh_addralign, sh_entsize) = struct.unpack_from(
                "<IIQQQQIIQQ", data, off)
        except struct.error as exc:
            raise ElfError("ELF_SHDR_BOUNDS", "section header %d unpack failed: %s" % (i, exc))
        sdata: Optional[bytes] = None
        if sh_type != SHT_NOBITS:
            if sh_offset > n or sh_size > n - sh_offset:
                raise ElfError("ELF_SECTION_BOUNDS",
                               "section #%d file range [%#x,+%#x) exceeds file size %d"
                               % (i, sh_offset, sh_size, n))
            sdata = data[sh_offset:sh_offset + sh_size]
        secs.append(Section(i, sh_name, sh_type, sh_flags, sh_addr, sh_offset,
                            sh_size, sh_link, sh_info, sh_addralign, sh_entsize,
                            "", sdata))

    shstr = secs[e_shstrndx]
    if shstr.data is None:
        raise ElfError("ELF_SECTION_NAME_BOUNDS",
                       "section name string table is SHT_NOBITS")
    blob = shstr.data
    for s in secs:
        no = s.name_off
        if no > len(blob) or (no == len(blob) and s.index != 0):
            raise ElfError("ELF_SECTION_NAME_BOUNDS",
                           "section #%d sh_name=%#x outside shstrtab (%d bytes)"
                           % (s.index, no, len(blob)))
        if s.index == 0 and no == 0:
            s.name = ""
            continue
        end = blob.find(b"\0", no)
        if end < 0:
            raise ElfError("ELF_SECTION_NAME_BOUNDS",
                           "section #%d sh_name=%#x not NUL-terminated" % (s.index, no))
        s.name = blob[no:end].decode("latin1")

    return RawElf(
        path=path, data_len=n, e_type=e_type, e_machine=e_machine,
        e_version=e_version, e_entry=e_entry, e_phoff=e_phoff, e_shoff=e_shoff,
        e_flags=e_flags, e_ehsize=e_ehsize, e_phentsize=e_phentsize,
        e_phnum=e_phnum, e_shentsize=e_shentsize, e_shnum=e_shnum,
        e_shstrndx=e_shstrndx, phdrs=phdrs, sections=secs,
        shstrndx=e_shstrndx)


_ELF_RAW_CACHE: Dict[Tuple[str, int, int], Tuple[Optional[RawElf], Optional[str], Optional[str]]] = {}


def _parse_elf_raw_cached(path: str) -> Tuple[Optional[RawElf], Optional[str], Optional[str]]:
    ap = os.path.abspath(path)
    try:
        st = os.stat(ap)
    except OSError as exc:
        return None, None, "stat failed: %s" % exc
    key = (ap, st.st_mtime_ns, st.st_size)
    if key in _ELF_RAW_CACHE:
        return _ELF_RAW_CACHE[key]
    try:
        with open(ap, "rb") as fh:
            data = fh.read()
        raw = _parse_elf_raw(data, ap)
        _ELF_RAW_CACHE[key] = (raw, None, None)
    except ElfError as exc:
        _ELF_RAW_CACHE[key] = (None, exc.code, exc.message)
    except OSError as exc:
        _ELF_RAW_CACHE[key] = (None, "GUARD_IO_ERROR", str(exc))
    return _ELF_RAW_CACHE[key]


def _sha256_file(path: str) -> Optional[str]:
    try:
        h = hashlib.sha256()
        with open(path, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest()
    except OSError:
        return None


def _list_kernels(path: str) -> Set[str]:
    raw, err, msg = _parse_elf_raw_cached(path)
    if raw is None:
        return set()
    return {s.name[len(".k_text."):] for s in raw.sections
            if s.name.startswith(".k_text.")}


def _extract_kernel_raws(path: str) -> Dict[str, Dict[str, Any]]:
    raw, err, msg = _parse_elf_raw_cached(path)
    if raw is None:
        return {}
    sections = raw.sections
    ktext: Dict[str, Section] = {}
    meta: Dict[str, Dict[str, Section]] = {"abi": {}, "info": {}, "arg": {}}
    for s in sections:
        nm = s.name
        if nm.startswith(".k_text."):
            suffix = nm[len(".k_text."):]
            if suffix and suffix not in ktext and s.type == SHT_PROGBITS:
                ktext[suffix] = s
        elif nm.startswith(".k_abi."):
            suffix = nm[len(".k_abi."):]
            if suffix and suffix not in meta["abi"] and s.type == SHT_K_ABI:
                meta["abi"][suffix] = s
        elif nm.startswith(".k_info."):
            suffix = nm[len(".k_info."):]
            if suffix and suffix not in meta["info"] and s.type == SHT_K_INFO:
                meta["info"][suffix] = s
        elif nm.startswith(".k_arg."):
            suffix = nm[len(".k_arg."):]
            if suffix and suffix not in meta["arg"] and s.type == SHT_K_ARG:
                meta["arg"][suffix] = s
    out: Dict[str, Dict[str, Any]] = {}
    for name, s in ktext.items():
        out[name] = {
            "name": name,
            "text": s.data if s.data is not None else b"",
            "text_sec": s,
            "abi": (meta["abi"][name].data or b"") if name in meta["abi"] else None,
            "info": (meta["info"][name].data or b"") if name in meta["info"] else None,
            "arg": (meta["arg"][name].data or b"") if name in meta["arg"] else None,
        }
    return out


def _describe_kernel_raws(path: str) -> Set[str]:
    return set(_extract_kernel_raws(path).keys())


# ---------------------------------------------------------------------------
# Elem builder provenance (task-72, notes/xmnpu-guard.md §9.26)
# ---------------------------------------------------------------------------
# Dynamic Elem ELFs (``elem_<8hex>.elf``) are deterministic output of
# ``xmnpu_kernels_elem.build_elf_bytes`` for the kernel configs embedded in
# their stock DemoAdd skeleton (movi_v v3..v5/v3..v7 constants + generated
# ALU/sync body).  Only these two exact filename shapes get provenance
# handling; every other path keeps the pre-existing guard behavior.
ELEM_PROV_CANONICAL_NAME = "elem.elf"
ELEM_PROV_DYNAMIC_PREFIX = "elem_"
ELEM_PROV_DYNAMIC_SUFFIX = ".elf"
ELEM_PROV_DYNAMIC_HEX_LEN = 8


def _elem_elf_filename_kind(basename: str) -> Optional[str]:
    """Return 'canonical' for elem.elf, 'dynamic' for elem_<8hex>.elf, else None."""
    if basename == ELEM_PROV_CANONICAL_NAME:
        return "canonical"
    if not (basename.startswith(ELEM_PROV_DYNAMIC_PREFIX)
            and basename.endswith(ELEM_PROV_DYNAMIC_SUFFIX)):
        return None
    mid = basename[len(ELEM_PROV_DYNAMIC_PREFIX):-len(ELEM_PROV_DYNAMIC_SUFFIX)]
    if (len(mid) == ELEM_PROV_DYNAMIC_HEX_LEN
            and all(c in "0123456789abcdef" for c in mid)):
        return "dynamic"
    return None


def _elem_cfg_from_kernel_text(name: str, text: bytes,
                               KE: Any) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """Recover one Elem kernel config and verify its name/kernel_text replay."""
    if name.startswith(KE.KERNEL_PREFIX):
        mode = "affine"
        keys = ("ka", "kb", "bias", "lo", "hi")
    elif name.startswith(KE.MUL_KERNEL_PREFIX):
        mode = "mul"
        keys = ("bias", "lo", "hi")
    else:
        return None, "kernel name is not %s*/%s*: %r" % (
            KE.KERNEL_PREFIX, KE.MUL_KERNEL_PREFIX, name)
    if len(text) % 8:
        return None, "kernel text length %d is not 8-byte aligned" % len(text)
    nwords = len(text) // 8
    need = 62 + len(keys)
    if nwords < need:
        return None, ("kernel text has %d words; need at least %d for the "
                      "movi_v constants" % (nwords, need))
    words = list(struct.unpack("<%dQ" % nwords, text))
    cfg: Dict[str, Any] = {"mode": mode}
    for j, key in enumerate(keys):
        w = words[62 + j]
        bits = w & 0xFFFFFFFF
        if key in ("lo", "hi") and (bits & 0x7F800000) == 0x7F800000 \
                and (bits & 0x7FFFFF):
            return None, "%s constant is NaN (bits=0x%08x)" % (key, bits)
        if w != KE.A.movi_v(3 + j, bits):
            return None, ("constant %s at word %d is not movi_v(v%d): "
                          "word=0x%016x" % (key, 62 + j, 3 + j, w))
        cfg[key] = bits
    if KE.kernel_name(cfg) != name:
        return None, ("kernel name hash does not bind to embedded config "
                      "(expected %s)" % KE.kernel_name(cfg))
    if KE.kernel_text(cfg) != text:
        return None, ("kernel text is not a byte-exact KE.kernel_text replay "
                      "for %s" % name)
    return cfg, None


def _elem_builder_provenance_from_raw(raw: Any, data: bytes,
                                      basename: str) -> Dict[str, Any]:
    """Check that data is a byte-exact xmnpu_kernels_elem builder ELF.

    Fail-closed: any unknown kernel, duplicate section, malformed constant,
    NaN lo/hi, name/hash mismatch, filename hash mismatch, or non-byte-exact
    ELF replay returns ok=False with a concrete reason.
    """
    kind = _elem_elf_filename_kind(basename)

    def fail(reason: str) -> Dict[str, Any]:
        return {"ok": False, "reason": reason, "filename": basename,
                "kind": kind, "kernels": 0}

    if kind is None:
        return fail("not an Elem ELF name (expected elem.elf or elem_<8hex>.elf)")
    try:
        import xmnpu_kernels_elem as KE  # lazy: guard stays stdlib-only otherwise
    except Exception as exc:
        return fail("cannot import xmnpu_kernels_elem for replay: %r" % (exc,))
    sections: List[Tuple[str, bytes]] = []
    for s in raw.sections:
        if not s.name.startswith(".k_text."):
            continue
        nm = s.name[len(".k_text."):]
        if not nm or s.type != SHT_PROGBITS:
            continue
        sections.append((nm, s.data if s.data is not None else b""))
    if not sections:
        return fail("ELF has no .k_text.<kernel> PROGBITS sections")
    cfgs: Dict[str, Dict[str, Any]] = {}
    order: List[str] = []
    for nm, text in sections:
        if nm in cfgs:
            return fail("duplicate kernel section %s" % nm)
        cfg, err = _elem_cfg_from_kernel_text(nm, text, KE)
        if cfg is None:
            return fail("%s: %s" % (nm, err))
        cfgs[nm] = cfg
        order.append(nm)
    if kind == "canonical":
        if cfgs != KE.CANONICAL_CONFIGS:
            return fail("canonical elem.elf config set differs from "
                        "xmnpu_kernels_elem.CANONICAL_CONFIGS")
        try:
            expected = KE.build_elf_bytes(KE.CANONICAL_CONFIGS)
        except Exception as exc:
            return fail("canonical builder replay failed: %r" % (exc,))
    else:
        want = "elem_%s.elf" % hashlib.md5(
            ",".join(sorted(order)).encode("utf-8")).hexdigest()[:8]
        if basename != want:
            return fail("filename %s does not bind to kernel name set "
                        "(expected %s)" % (basename, want))
        try:
            # ELF section order is the builder's dict insertion order; do NOT
            # sort here (sorted rebuild bytes differ, notes task-72).
            expected = KE.build_elf_bytes({nm: cfgs[nm] for nm in order})
        except Exception as exc:
            return fail("dynamic builder replay failed: %r" % (exc,))
    if len(expected) != len(data):
        return fail("builder replay length %d != file length %d"
                    % (len(expected), len(data)))
    if expected != data:
        return fail("ELF bytes are not a byte-exact KE.build_elf_bytes replay "
                    "(expected sha256=%s)"
                    % hashlib.sha256(expected).hexdigest())
    return {
        "ok": True,
        "reason": "byte-exact KE.build_elf_bytes replay: %d kernel(s), %s order"
                  % (len(order), kind),
        "filename": basename,
        "kind": kind,
        "kernels": len(order),
        "kernel_names": list(order),
        "sha256": hashlib.sha256(data).hexdigest(),
    }


def elem_builder_provenance(path: str) -> Dict[str, Any]:
    """Public host-only provenance check for elem.elf / elem_<8hex>.elf.

    Returns ``{"ok": bool, "reason": str, "filename": ..., "kind": ...,
    "kernels": int, ...}``.  Never touches a device.
    """
    basename = os.path.basename(path)
    try:
        with open(path, "rb") as fh:
            data = fh.read()
    except OSError as exc:
        return {"ok": False, "reason": "cannot read ELF: %s" % exc,
                "filename": basename,
                "kind": _elem_elf_filename_kind(basename), "kernels": 0}
    try:
        raw = _parse_elf_raw(data, os.path.abspath(path))
    except ElfError as exc:
        return {"ok": False, "reason": "ELF parse failed: %s" % exc.message,
                "filename": basename,
                "kind": _elem_elf_filename_kind(basename), "kernels": 0}
    return _elem_builder_provenance_from_raw(raw, data, basename)


# ---------------------------------------------------------------------------
# TileIR builder provenance (task-77, notes/xmnpu-guard.md §9.28)
# ---------------------------------------------------------------------------
# Dynamic TileIR ELFs (``tile_<12hex>.elf``) are deterministic output of
# ``xmnpu_tileir.elf_bytes_for_funcs``.  The ELF body does not encode n /
# width / rows / strides (those only appear in the canonical key hashed into
# the kernel/ELF names and in the plan TMA args), so geometry cannot be
# recovered from the ELF alone.  The compiler therefore drops a sibling
# ``tile_<12hex>.recipe.json`` next to the ELF; the helper in
# ``xmnpu_tileir_provenance`` replays the recipe through the official builder
# and requires a byte-exact match, a matching canonical ELF name, and a
# matching kernel/order set.
#
# Static reviewed TileIR ELFs (``artifacts/xmnpu/tileir/**/tile_<12hex>.elf``)
# are already pinned by exact SHA-256 in REVIEWED_P1_ELF_SHA256 /
# BASELINE_ELF_SHA256; they keep the baseline policy-only waiver and do not
# require a recipe sidecar.  Only *new* dynamic-named ELFs need provenance.
TILEIR_PROV_DYNAMIC_PREFIX = "tile_"
TILEIR_PROV_DYNAMIC_SUFFIX = ".elf"
TILEIR_PROV_DYNAMIC_HEX_LEN = 12
TILEIR_PROV_RECIPE_SUFFIX = ".recipe.json"
TILEIR_PROV_WAIVER_NOTE = "notes/xmnpu-guard.md §9.28"
TILEIR_RECIPE_TOP_FIELDS = (
    "format", "module_name", "elf", "elf_sha256", "functions")


def _tileir_elf_filename_kind(basename: str) -> Optional[str]:
    """Return 'dynamic' for tile_<12 lowercase hex>.elf, else None."""
    if not (basename.startswith(TILEIR_PROV_DYNAMIC_PREFIX)
            and basename.endswith(TILEIR_PROV_DYNAMIC_SUFFIX)):
        return None
    mid = basename[len(TILEIR_PROV_DYNAMIC_PREFIX):-len(TILEIR_PROV_DYNAMIC_SUFFIX)]
    if (len(mid) == TILEIR_PROV_DYNAMIC_HEX_LEN
            and all(c in "0123456789abcdef" for c in mid)):
        return "dynamic"
    return None


def _tileir_recipe_path(path: str) -> str:
    """Sidecar path for tile_<12hex>.elf -> tile_<12hex>.recipe.json."""
    if path.endswith(TILEIR_PROV_DYNAMIC_SUFFIX):
        return path[:-len(TILEIR_PROV_DYNAMIC_SUFFIX)] + TILEIR_PROV_RECIPE_SUFFIX
    return path + TILEIR_PROV_RECIPE_SUFFIX


def _tileir_recipe_cache_key(path: str, sha: str) -> Optional[str]:
    """Cache discriminator for the sidecar recipe (None for static ELFs)."""
    if (_tileir_elf_filename_kind(os.path.basename(path)) != "dynamic"
            or sha in BASELINE_ELF_SHA256):
        return None
    rp = _tileir_recipe_path(path)
    try:
        with open(rp, "rb") as fh:
            return hashlib.sha256(fh.read()).hexdigest()
    except OSError:
        return "<missing>"


def _tileir_recipe_provenance(path: str) -> Dict[str, Any]:
    """Thin fail-closed adapter around xmnpu_tileir_provenance."""
    basename = os.path.basename(path)
    kind = _tileir_elf_filename_kind(basename)
    recipe = _tileir_recipe_path(path)

    def fail(reason: str) -> Dict[str, Any]:
        return {"ok": False, "reason": reason, "filename": basename,
                "kind": kind, "functions": 0, "kernels": [], "recipe": recipe,
                "errors": [reason]}

    if kind != "dynamic":
        return fail("not a dynamic TileIR ELF name (expected tile_<12hex>.elf)")
    # The helper validates the function schema, but tolerates extra top-level
    # keys.  Recipe provenance is fail-closed, so reject any top-level field
    # outside the documented v1 manifest keys here as well.
    if os.path.isfile(recipe):
        try:
            with open(recipe, "r", encoding="utf-8") as fh:
                raw_recipe = json.load(fh)
        except Exception:
            raw_recipe = None  # let the helper report JSON/MISSING errors
        if isinstance(raw_recipe, dict):
            extra = sorted(set(raw_recipe) - set(TILEIR_RECIPE_TOP_FIELDS))
            if extra:
                return fail(
                    "E_TILE_PROV_SCHEMA: recipe has unknown top-level "
                    "field(s): %s" % ", ".join(str(k) for k in extra))
    try:
        import xmnpu_tileir_provenance as TP  # lazy; stdlib-only guard otherwise
    except Exception as exc:
        return fail("cannot import xmnpu_tileir_provenance: %r" % (exc,))
    fn = getattr(TP, "tile_elf_provenance", None)
    if not callable(fn):
        return fail("xmnpu_tileir_provenance.tile_elf_provenance is missing")
    try:
        res = fn(path, strict=False)
    except Exception as exc:
        return fail("%s: %s" % (type(exc).__name__, exc))
    if not isinstance(res, dict):
        return fail("provenance helper returned %s, expected dict"
                    % type(res).__name__)
    errors = res.get("errors")
    if errors is None:
        errors = []
    elif not isinstance(errors, list):
        errors = [errors]

    def fmt_err(e: Any) -> str:
        if isinstance(e, dict):
            code = e.get("code")
            msg = e.get("message", e)
            return ("%s: %s" % (code, msg)) if code else str(msg)
        return str(e)

    ok = bool(res.get("ok", not errors))
    reason = res.get("reason")
    if not reason:
        if errors:
            reason = "; ".join(fmt_err(e) for e in errors)
        elif ok:
            nk = res.get("functions")
            if not isinstance(nk, int):
                nk = len(res.get("kernels") or [])
            reason = ("byte-exact xmnpu_tileir.elf_bytes_for_funcs replay "
                      "(%d kernel(s))" % nk)
        else:
            reason = "provenance failed (no reason supplied)"
    out = dict(res)
    out.update({
        "ok": ok,
        "reason": str(reason),
        "filename": basename,
        "kind": kind,
        "recipe": res.get("recipe") or recipe,
        "errors": [fmt_err(e) for e in errors],
    })
    kernels = res.get("kernels")
    if isinstance(kernels, tuple):
        kernels = list(kernels)
    if not isinstance(kernels, list):
        kernels = []
    out["kernels"] = kernels
    if not isinstance(out.get("functions"), int):
        out["functions"] = len(kernels)
    return out


def _tileir_structural_into(path: str, report: Report) -> List[Finding]:
    """Run the TileIR v1 structural contract on every kernel of one ELF.

    Adds findings directly to ``report`` (TEMPLATE_* codes, hard) and returns
    the newly added ERROR findings.  Dynamic TileIR ELFs are currently
    v1 pointwise only; v0/reduce bodies fail this contract closed.
    """
    before = len(report.findings)
    ap = os.path.abspath(path)
    try:
        raws = _extract_kernel_raws(ap)
    except Exception as exc:
        report.hard("ELF_TILEIR_PROVENANCE_MISMATCH",
                    "cannot extract kernel sections for structural check: %s"
                    % exc, key=("tileir_struct", os.path.basename(path)))
        return report.errors[-1:]
    if not raws:
        report.hard("ELF_TILEIR_PROVENANCE_MISMATCH",
                    "ELF has no .k_text.<kernel> sections for TileIR structural "
                    "check", key=("tileir_struct_empty", os.path.basename(path)))
        return report.errors[-1:]
    for kn in sorted(raws):
        rk = raws[kn] or {}
        text = rk.get("text") or b""
        if len(text) % 8:
            report.hard("TEMPLATE_META",
                        "kernel %s: .k_text length %d is not 8-byte aligned"
                        % (kn, len(text)), kernel=kn)
            continue
        count = len(text) // 8
        if count == 0:
            report.hard("TEMPLATE_META",
                        "kernel %s: empty .k_text in TileIR ELF" % kn,
                        kernel=kn)
            continue
        words = list(struct.unpack("<%dQ" % count, text))
        _tileir_v1_check_kernel(kn, words, rk, report, require_meta=True)
    return [f for f in report.findings[before:] if f.severity == "ERROR"]


def tileir_builder_provenance(path: str) -> Dict[str, Any]:
    """Public host-only provenance check for dynamic tile_<12hex>.elf.

    Combines the sibling recipe + official builder byte-exact replay with the
    independent TileIR v1 structural contract.  Returns a dict with ``ok``,
    ``reason``, ``filename``, ``kind``, ``kernels``, ``recipe``, ``errors``
    (and any helper fields).  Never touches a device.
    """
    res = _tileir_recipe_provenance(path)
    if not res.get("ok"):
        return res
    srep = Report(path, "elf", True)
    errs = _tileir_structural_into(path, srep)
    if errs:
        first = errs[0]
        res["ok"] = False
        res["reason"] = ("recipe replay matched but TileIR v1 structural "
                         "contract failed: %s: %s"
                         % (first.code, first.message))
        res["structural_errors"] = ["%s: %s" % (f.code, f.message)
                                    for f in errs]
        res["errors"] = list(res.get("errors") or []) + res["structural_errors"]
    else:
        res["structural_ok"] = True
    return res


# ---------------------------------------------------------------------------
# ELF validation
# ---------------------------------------------------------------------------

def _check_kernel_isa_and_cfg(name: str, text: bytes, report: Report) -> None:
    """Per-kernel ISA policy + CFG reachability (PC-base, d54 unconditional)."""
    if not text:
        report.policy("ELF_EMPTY_KERNEL_TEXT",
                      "kernel %s: empty .k_text section cannot execute" % name,
                      kernel=name, key=("empty_text", name))
        return
    nwords = len(text) // 8
    if nwords == 0:
        report.policy("ELF_TEXT_SIZE_ALIGN",
                      "kernel %s: .k_text size %d < 8 bytes" % (name, len(text)),
                      kernel=name, key=("text_short", name))
        return
    words = list(struct.unpack("<%dQ" % nwords, text[:nwords * 8]))

    # ---- 1. per-instruction ISA policy ----------------------------------
    for i, w in enumerate(words):
        f = _decode_word(w)
        op, b4, low, reg, b5l = f["op"], f["b4"], f["low"], f["reg"], f["b5l"]
        addr = i * 8
        if op not in KNOWN_OPS:
            report.policy(
                "ISA_UNKNOWN_OP",
                "unknown instruction op=0x%x at %#x (kernel %s): %s"
                % (op, addr, name, _fmt_word(w)),
                kernel=name, addr=addr, key=("unknown_op", op))
            continue
        if not _b4_known(op, b4):
            report.policy(
                "ISA_UNKNOWN_SUBOP",
                "unverified (op,b4)=(0x%x,0x%x) at %#x (kernel %s): %s"
                % (op, b4, addr, name, _fmt_word(w)),
                kernel=name, addr=addr, key=("unknown_subop", op, b4))
        # NOP / EXIT exact-word policy.
        if op == 0xD40 and b4 == 0 and w != NOP_WORD:
            report.policy("ISA_NOP_VARIANT",
                          "d40/00 NOP with non-zero payload at %#x: 0x%016x" % (addr, w),
                          kernel=name, addr=addr, key="nop_variant")
        if op == 0xD40 and b4 == 1 and w != EXIT_WORD:
            report.policy("ISA_EXIT_VARIANT",
                          "d40/01 EXIT with non-zero payload at %#x: 0x%016x" % (addr, w),
                          kernel=name, addr=addr, key="exit_variant")
        # Control flow policy (branch/control semantics: CTRL_FORM_SEMANTICS).
        ctrl = classify_control_word(w)
        if ctrl is not None:
            ilen = len(words)
            if not ctrl["form_ok"]:
                report.policy(
                    "ISA_CTRL_FORM_UNEXPECTED",
                    "control form 0x%x/%#x at %#x (kernel %s) has unexpected "
                    "fields: %s (expected reg in %s, b5l=%#x%s; gaps G-03)"
                    % (op, b4, addr, name, _fmt_word(w),
                       sorted("0x%x" % r for r in ctrl["spec"]["regs"]),
                       ctrl["spec"]["b5l"],
                       ", low[31:20]=0" if ctrl["pc_relative"] else ""),
                    kernel=name, addr=addr,
                    key=("ctrl_form", op, b4, "fields"))
            elif not _ctrl_context_ok(op, b4, i, words):
                report.policy(
                    "ISA_CTRL_FORM_UNEXPECTED",
                    "control form 0x%x/%#x at %#x (kernel %s) is outside its "
                    "observed sync neighbourhood (d44/04 needs d60/01 b5l=15 + "
                    "d60/02 b5l=3 before and after; d4c/06 needs preceding "
                    "d60/01 b5l=7 or d60/02 b5l=3; gaps G-03)"
                    % (op, b4, addr, name),
                    kernel=name, addr=addr,
                    key=("ctrl_form", op, b4, "context"))
            if op == 0xD54 and b4 == 0x02:
                report.policy(
                    "ISA_CTRL_UNCONFIRMED",
                    "d54/02 unconditional jump used at %#x (kernel %s); PC-base "
                    "semantics are from notes/xmnpu-isa-vmem-alu.md but the task "
                    "owner still marks d54 unconfirmed (see gaps G-01); no delay "
                    "slot observed (14/14 shown)" % (addr, name),
                    kernel=name, addr=addr, key="d54_2")
            elif op == 0xD44 and b4 == 0x04:
                report.policy(
                    "ISA_CTRL_UNVERIFIED",
                    "d44/04 control form (reg=%#x) at %#x is not decoded (gaps G-03)" % (reg, addr),
                    kernel=name, addr=addr, key="d44_4")
            elif op == 0xD4C and b4 == 0x06:
                report.policy(
                    "ISA_CTRL_UNVERIFIED",
                    "d4c/06 control form at %#x is not decoded (gaps G-03)" % addr,
                    kernel=name, addr=addr, key="d4c_6")
        # Sync / barrier policy.
        if op == SYNC_OP:
            syn = classify_sync_word(w)
            if not syn["verified"]:
                if syn["status"] == "known_unverified":
                    report.policy(
                        "ISA_SYNC_UNVERIFIED",
                        "unverified sync/barrier pattern at %#x (kernel %s): "
                        "b4=%#x reg=%#x low=%#x b5l=%#x; observed d60 variant but not the "
                        "documented verified d60/01 reg=0 low=0 b5l=1 form (gaps G-04)"
                        % (addr, name, b4, reg, low, b5l),
                        kernel=name, addr=addr, key="sync_unverified")
                else:
                    report.policy(
                        "ISA_SYNC_UNKNOWN_VARIANT",
                        "unobserved sync/barrier variant at %#x (kernel %s): "
                        "b4=%#x reg=%#x low=%#x b5l=%#x; not in 10 observed d60 "
                        "variants / field sets (gaps G-04)"
                        % (addr, name, b4, reg, low, b5l),
                        kernel=name, addr=addr, key="sync_unknown")
        # VMEM policy.
        if op in VMEM_OPS:
            b3 = (low >> 24) & 0xFF
            if (b4, b3) not in VERIFIED_VMEM:
                report.policy(
                    "ISA_VMEM_UNVERIFIED",
                    "unverified VMEM load/store encoding at %#x (kernel %s): "
                    "%s b3=%#x (verified only b4/b3 = 0x30/1 u8, 0x50/2 f16, 0x00/4 f32; "
                    "gaps G-05)" % (addr, name, _fmt_word(w), b3),
                    kernel=name, addr=addr, key="vmem_unverified")

    # ---- 2. CFG reachability (PC-relative; d54 unconditional) ------------
    n = nwords
    while n > 0 and words[n - 1] == NOP_WORD:
        n -= 1
    if n == 0:
        report.policy(
            "CFG_NO_EXIT",
            "kernel %s: text consists only of NOP padding; execution falls off "
            "the end without EXIT (d40/01)" % name,
            kernel=name, key=("no_exit_allnop", name))
        return

    reachable: Set[int] = set()
    stack: List[int] = [0]
    falloff_reported = False
    while stack:
        i = stack.pop()
        if i in reachable:
            continue
        if i < 0 or i >= n:
            if not falloff_reported:
                report.hard(
                    "CFG_FALLOFF",
                    "kernel %s: execution reaches index %d past the last "
                    "non-NOP word (n=%d); would run past .k_text / into padding"
                    % (name, i, n),
                    kernel=name, addr=i * 8, key=("falloff", name))
                falloff_reported = True
            continue
        reachable.add(i)
        w = words[i]
        f = _decode_word(w)
        op, b4, low = f["op"], f["b4"], f["low"]
        addr = i * 8
        if op == 0xD40 and b4 == 1:
            continue                     # EXIT (terminal)
        if (op, b4) in COND_BRANCH or (op, b4) in UNCOND_BRANCH:
            imm = _signed20(low)
            target = i + imm           # (pc + imm*8) / 8
            valid_target = (0 <= target < n)
            if not valid_target:
                report.hard(
                    "CFG_BRANCH_OOB",
                    "kernel %s: branch op=0x%x/%#x at %#x imm=%d targets index %d "
                    "outside non-pad text [0,%d) (raw words %d)"
                    % (name, op, b4, addr, imm, target, n, nwords),
                    kernel=name, addr=addr, key=("branch_oob", name, i))
            if (op, b4) in UNCOND_BRANCH:
                if valid_target:
                    if target == i:
                        report.hard(
                            "CFG_SELF_LOOP",
                            "kernel %s: unconditional d54/02 at %#x targets itself "
                            "(infinite self-loop; cf. probe7/d54self)" % (name, addr),
                            kernel=name, addr=addr, key=("self_loop", name, i))
                    else:
                        stack.append(target)
                # unconditional: no fallthrough
                continue
            # conditional: target + fallthrough
            if valid_target:
                stack.append(target)
            if i + 1 >= n:
                if not falloff_reported:
                    report.hard(
                        "CFG_FALLOFF",
                        "kernel %s: conditional branch at %#x falls through past "
                        "the last non-NOP word (n=%d)" % (name, addr, n),
                        kernel=name, addr=addr, key=("falloff", name))
                    falloff_reported = True
            else:
                stack.append(i + 1)
            continue
        # default: fallthrough
        if i + 1 >= n:
            if not falloff_reported:
                report.hard(
                    "CFG_FALLOFF",
                    "kernel %s: word at %#x (%s) falls off the end of non-NOP "
                    "text (n=%d); no EXIT (d40/01) executes"
                    % (name, addr, _fmt_word(w), n),
                    kernel=name, addr=addr, key=("falloff", name))
                falloff_reported = True
        else:
            stack.append(i + 1)

    unreach = [i for i in range(n) if i not in reachable and words[i] != NOP_WORD]
    if unreach:
        report.policy(
            "CFG_UNREACHABLE",
            "kernel %s: %d non-NOP word(s) unreachable from entry; first at %#x "
            "(%s). Dead code or unmodeled control flow (gaps G-03/G-06)"
            % (name, len(unreach), unreach[0] * 8, _fmt_word(words[unreach[0]])),
            kernel=name, addr=unreach[0] * 8, key=("unreachable", name))
    exits = [i for i in reachable
             if _decode_word(words[i])["op"] == EXIT_OP_B4[0]
             and _decode_word(words[i])["b4"] == EXIT_OP_B4[1]]
    if not exits:
        report.policy(
            "CFG_NO_EXIT",
            "kernel %s: no reachable EXIT (d40/01) from entry 0 (n=%d); kernel "
            "either loops forever or relies on unmodeled termination"
            % (name, n),
            kernel=name, key=("no_exit", name))

    # ---- 3. Statically check unreachable branch words too. -----------------
    # The reachability walk above only validates words it visits.  A branch in
    # unreachable padding/dead code is still executable if control flow is
    # mis-modeled (gaps G-03), so validate target bounds, unconditional
    # self-loops and terminal conditional falloff for every branch word.
    for i in range(n):
        if i in reachable:
            continue
        w = words[i]
        f = _decode_word(w)
        op, b4, low = f["op"], f["b4"], f["low"]
        if (op, b4) not in COND_BRANCH and (op, b4) not in UNCOND_BRANCH:
            continue
        imm = _signed20(low)
        target = i + imm
        addr = i * 8
        if not (0 <= target < n):
            report.hard(
                "CFG_BRANCH_OOB",
                "kernel %s: unreachable branch op=0x%x/%#x at %#x imm=%d targets "
                "index %d outside non-pad text [0,%d)" % (name, op, b4, addr, imm, target, n),
                kernel=name, addr=addr, key=("branch_oob", name, i))
        elif (op, b4) in UNCOND_BRANCH and target == i:
            report.hard(
                "CFG_SELF_LOOP",
                "kernel %s: unreachable unconditional d54/02 at %#x targets itself "
                "(infinite self-loop)" % (name, addr),
                kernel=name, addr=addr, key=("self_loop", name, i))
        elif (op, b4) in COND_BRANCH and i + 1 >= n:
            report.hard(
                "CFG_FALLOFF",
                "kernel %s: unreachable conditional branch at %#x falls through "
                "past the last non-NOP word (n=%d)" % (name, addr, n),
                kernel=name, addr=addr, key=("falloff", name))


def _check_kernel_abi_raw(name: str, raws: Dict[str, Any], report: Report) -> None:
    """ELF-only .k_abi/.k_info/.k_arg checks (mode/dtype/size/slots)."""
    abi = raws.get("abi")
    info = raws.get("info")
    arg = raws.get("arg")

    if abi is None:
        report.policy(
            "ELF_KERNEL_SECTION_MISSING",
            "kernel %s: missing .k_abi.%s section (loader defaults / launch "
            "behaviour unverified)" % (name, name),
            kernel=name, key=("missing_sec", name, "abi"))
    elif len(abi) >= 12:
        w0, w1, w2 = struct.unpack_from("<III", abi, 0)
        if (w0 >> 28) != 0:
            report.policy(
                "ABI_RESOURCE_HIGH_BITS",
                "kernel %s: .k_abi w0=0x%08x has unknown resource bits >=28 set"
                % (name, w0),
                kernel=name, key=("res_high", name))
        if w1 not in KNOWN_ABI_CONTROL:
            report.policy(
                "ABI_CONTROL_UNVERIFIED",
                "kernel %s: .k_abi w1(control)=0x%x not in 30 observed baseline "
                "control values (bit semantics partially undecoded; gaps G-08)"
                % (name, w1),
                kernel=name, key=("control", w1))
        if w2 not in KNOWN_MODE_RAW:
            report.policy(
                "ISA_MODE_UNVERIFIED",
                "kernel %s: .k_abi w2(mode/raw)=0x%x; only 0x18 observed and the "
                "loader rewrites it to (w2&0xfff807ff)|0x3f800 (gaps G-07)"
                % (name, w2),
                kernel=name, key=("mode_raw", w2))
    # note: len<12 already flagged by structural check; don't double-report.

    if info is None:
        report.policy(
            "ELF_KERNEL_SECTION_MISSING",
            "kernel %s: missing .k_info.%s section" % (name, name),
            kernel=name, key=("missing_sec", name, "info"))
    elif len(info) >= 12:
        iw0, iw1, iw2 = struct.unpack_from("<III", info, 0)
        if iw0 % 512 != 0:
            report.policy(
                "ABI_STACK_ALIGN",
                "kernel %s: .k_info w0(stack raw)=0x%x not 512-byte aligned; "
                "loader aligns down silently" % (name, iw0),
                kernel=name, key=("stack_align", name))
        if iw1 not in KNOWN_GRIDDIM:
            report.policy(
                "ABI_GRIDDIM_UNVERIFIED",
                "kernel %s: .k_info w1(GridDimEnable)=0x%x not in observed "
                "{0,1,2,3,7}" % (name, iw1),
                kernel=name, key=("griddim", iw1))
        if iw2 not in KNOWN_CACHEINFO:
            report.policy(
                "ABI_CACHEINFO_UNVERIFIED",
                "kernel %s: .k_info w2(CacheInfo)=0x%x not in observed "
                "{0,6,7,0x404,0x406,0x407}" % (name, iw2),
                kernel=name, key=("cacheinfo", iw2))

    if arg is None:
        report.policy(
            "ELF_KERNEL_SECTION_MISSING",
            "kernel %s: missing .k_arg.%s section (kernel expects 0 arguments)"
            % (name, name),
            kernel=name, key=("missing_sec", name, "arg"))
        return
    if len(arg) % 2:
        report.policy(
            "ELF_ARG_SIZE_ODD",
            "kernel %s: .k_arg size %d is odd; loader uses len//2 entries and "
            "silently drops the final byte" % (name, len(arg)),
            kernel=name, key=("arg_odd", name))
    count = len(arg) // 2
    inline_intervals: List[Tuple[int, int, int]] = []
    modes: Set[int] = set()
    for i in range(count):
        raw = struct.unpack_from("<H", arg, i * 2)[0]
        dtype = (raw >> 8) & 0xF
        mode = raw & 0xF000
        low = raw & 0xFF
        modes.add(mode)
        if dtype > 3:
            report.hard(
                "ABI_DTYPE_UNSUPPORTED",
                "kernel %s arg[%d]=0x%04x dtype=%d not in 0..3; loader "
                "PrepareKernel rejects launch" % (name, i, raw, dtype),
                kernel=name, key=("arg_dtype", name, i))
            continue
        if mode not in (0x0000, 0x1000):
            report.policy(
                "ABI_ARG_MODE",
                "kernel %s arg[%d]=0x%04x has unverified mode nibble 0x%x "
                "(only 0=inline, 0x1000=mem exist)" % (name, i, raw, mode),
                kernel=name, key=("arg_mode", mode))
        if mode == 0x1000 and low != 0:
            report.policy(
                "ABI_MEM_LOW_BYTE",
                "kernel %s arg[%d]=0x%04x mem-mode carries nonzero slot byte "
                "low=0x%x (loader ignores it)" % (name, i, raw, low),
                kernel=name, key=("mem_low", low))
        if mode == 0x0000:
            width = 2 if dtype == 3 else 1
            if low > INLINE_SLOT_MAX:
                report.policy(
                    "ABI_INLINE_SLOT_RANGE",
                    "kernel %s arg[%d]=0x%04x inline slot offset %#x > max "
                    "observed %#x" % (name, i, raw, low, INLINE_SLOT_MAX),
                    kernel=name, key=("slot_range", low))
            if dtype == 3 and (low & 1):
                report.policy(
                    "ABI_INLINE_U64_ALIGN",
                    "kernel %s arg[%d]=0x%04x u64 inline slot offset %#x is odd; "
                    "all stock u64 slots are even" % (name, i, raw, low),
                    kernel=name, key=("u64_align", low))
            inline_intervals.append((low, low + width, i))
    if len(modes) > 1:
        report.policy(
            "ABI_MIXED_MODE",
            "kernel %s mixes inline and memory args; loader sizes the const "
            "buffer from arg[0] mode only (gaps G-09)" % name,
            kernel=name, key=("mixed_mode", name))
    inline_intervals.sort()
    for (a0, a1, ai), (b0, b1, bi) in zip(inline_intervals, inline_intervals[1:]):
        if a1 > b0:
            report.hard(
                "ABI_SLOT_OVERLAP",
                "kernel %s inline args %d and %d overlap slots: [%#x,%#x) vs "
                "[%#x,%#x)" % (name, ai, bi, a0, a1, b0, b1),
                kernel=name, key=("slot_overlap", name, ai, bi))


def _host_elf_layout(raw: RawElf) -> Dict[str, Any]:
    """Simulate ModuleImpl::Load's executable-text layout (notes/xmnpu-loader.md).

    Iterates PROGBITS sections in section-table order exactly like the loader:
    ``.k_text.*`` requires the running offset to be 128B aligned (Load returns
    8 otherwise) and advances by align128(size); ``.text`` advances by raw
    size and only warns when size % 128 != 0, which can break following
    ``.k_text.*`` offsets.  A kernel aligned size > 0x800000 leaves the IB
    blocks field 0.
    """
    entries: List[Dict[str, Any]] = []
    errors: List[Dict[str, Any]] = []
    warnings: List[Dict[str, Any]] = []
    off = 0
    n_kernels = 0
    for s in raw.sections:
        if s.type != SHT_PROGBITS:
            continue
        if s.name.startswith(".k_text."):
            name = s.name[len(".k_text."):]
            raw_size = s.size
            aligned = (raw_size + 127) & ~127
            blocks = aligned >> 7
            n_kernels += 1
            if off & 0x7F:
                errors.append({
                    "code": "HOST_TEXT_RUN_ALIGN", "kernel": name,
                    "message": ("kernel %s: .k_text running offset %#x is not "
                                "128B aligned (.text size before it must be 0 or "
                                "a multiple of 128); ModuleImpl::Load returns 8"
                                % (name, off))})
            if aligned > 0x800000:
                errors.append({
                    "code": "HOST_TEXT_BLOCK_RANGE", "kernel": name,
                    "message": ("kernel %s: align128(.k_text size %#x)=%#x > "
                                "0x800000; loader leaves IB blocks=0 (invalid "
                                "launch)" % (name, raw_size, aligned))})
            if raw_size == 0:
                errors.append({
                    "code": "HOST_TEXT_EMPTY_KERNEL", "kernel": name,
                    "message": ("kernel %s: .k_text size is 0 (blocks=0, no "
                                "entry instruction)" % name)})
            elif raw_size & 0x7F:
                warnings.append({
                    "code": "HOST_TEXT_RAW_UNALIGNED", "kernel": name,
                    "message": ("kernel %s: .k_text raw size %#x not a multiple "
                                "of 128; loader pads to %#x (warn only in "
                                "loader; guard ELF_TEXT_SIZE_ALIGN policy applies)"
                                % (name, raw_size, aligned))})
            entries.append({"kind": "kernel", "name": name,
                            "run_offset": off, "size": raw_size,
                            "aligned_size": aligned, "blocks": blocks})
            off += aligned
        elif s.name.startswith(".text"):
            raw_size = s.size
            if raw_size & 0x7F:
                warnings.append({
                    "code": "HOST_TEXT_COMMON_UNALIGNED", "kernel": None,
                    "message": ("%s size %#x not a multiple of 128; loader "
                                "warns and advances by raw size (may misalign "
                                "following .k_text sections)"
                                % (s.name, raw_size))})
            entries.append({"kind": "common", "name": s.name,
                            "run_offset": off, "size": raw_size,
                            "aligned_size": raw_size, "blocks": 0})
            off += raw_size
    if n_kernels == 0:
        if off == 0:
            msg = ("no PROGBITS .text/.k_text.* text bytes; ModuleImpl::Load "
                   "returns 11 (module no kernel)")
        else:
            msg = ("no PROGBITS .k_text.<kernel> section found (text total "
                   "%#x); loader loads a module with 0 kernels, nothing to "
                   "launch" % off)
        errors.append({
            "code": "HOST_TEXT_NO_KERNEL", "kernel": None,
            "message": msg})
    return {"entries": entries, "total_text": off,
            "errors": errors, "warnings": warnings}


def _validate_elf_uncached(path: str, strict: bool, waiver: bool) -> Report:
    t0 = time.time()
    report = Report(path, "elf", strict)
    if not os.path.isfile(path):
        report.hard("GUARD_IO_ERROR", "ELF file not found: %s" % path)
        report.elapsed_s = time.time() - t0
        return report
    try:
        with open(path, "rb") as fh:
            data = fh.read()
    except OSError as exc:
        report.hard("GUARD_IO_ERROR", "cannot read ELF: %s" % exc)
        report.elapsed_s = time.time() - t0
        return report
    sha = hashlib.sha256(data).hexdigest()
    report.sha256 = sha

    # Known-invalid stock files: explicit INFO waiver (evidence in notes).
    if waiver and sha in KNOWN_INVALID_ELF_SHA256:
        reason = KNOWN_INVALID_ELF_SHA256[sha]
        report.add("INFO", "KNOWN_INVALID_ELF_BASELINE",
                   "skip validation of known non-executable stock file: " + reason,
                   key=("known_invalid", sha), waived=True, waiver=reason)
        report.elapsed_s = time.time() - t0
        return report

    if waiver and sha in BASELINE_ELF_SHA256:
        if sha in REVIEWED_P1_ELF_SHA256:
            match = "reviewed P1 addition: " + REVIEWED_P1_ELF_SHA256[sha]
        else:
            match = "matches existing artifacts corpus"
        report.set_waiver_reason(
            "baseline ELF sha256=%s… %s "
            "(notes/xmnpu-guard.md §3; policy findings downgraded to waived WARN)"
            % (sha[:16], match))

    # Structural parse (fatal errors are hard and never waived).
    try:
        raw = _parse_elf_raw(data, os.path.abspath(path))
    except ElfError as exc:
        report.hard(exc.code, "%s: %s" % (os.path.basename(path), exc.message))
        report.elapsed_s = time.time() - t0
        return report
    # ---- TileIR builder provenance (task-77) -----------------------------
    # New dynamic TileIR ELFs (tile_<12hex>.elf) that are not already pinned
    # by a reviewed baseline digest require: (1) a sibling recipe replayed
    # byte-exactly through xmnpu_tileir.elf_bytes_for_funcs with matching
    # kernel set/order and canonical ELF name, and (2) every kernel passing
    # the independent TileIR v1 structural contract.  Missing recipe or any
    # mismatch is a hard, non-waivable error.  Static reviewed TileIR ELFs
    # (sha in BASELINE_ELF_SHA256) keep the old policy-only waiver.
    tile_base = os.path.basename(path)
    tile_prov_ok = False
    if (_tileir_elf_filename_kind(tile_base) == "dynamic"
            and sha not in BASELINE_ELF_SHA256):
        tile_prov = _tileir_recipe_provenance(path)
        report.notes.append("tileir builder provenance: %s"
                            % tile_prov["reason"])
        if not tile_prov["ok"]:
            report.hard(
                "ELF_TILEIR_PROVENANCE_MISMATCH",
                "ELF %s rejected by TileIR builder provenance: %s"
                % (tile_base, tile_prov["reason"]),
                key=("tileir_provenance", tile_base))
        else:
            struct_errors = _tileir_structural_into(path, report)
            tile_prov_ok = not struct_errors
            if struct_errors:
                report.notes.append(
                    "tileir builder provenance: recipe replay matched but "
                    "TileIR v1 structural contract failed (%d error(s))"
                    % len(struct_errors))
        if tile_prov_ok and waiver and report.waiver_reason is None:
            report.set_waiver_reason(
                "tileir builder provenance: %s; recipe byte-exact builder "
                "replay + TileIR v1 structural contract passed (%s; policy "
                "findings downgraded to waived WARN)"
                % (tile_prov["reason"], TILEIR_PROV_WAIVER_NOTE))
    # ---- Elem builder provenance (task-72) ------------------------------
    # Only elem.elf / elem_<8hex>.elf take this path.  A byte-exact builder
    # replay is required for the provenance waiver; any mismatch is a hard
    # ERROR (ELF_ELEM_PROVENANCE_MISMATCH is in NONWAIVABLE_CODES).
    elem_base = os.path.basename(path)
    if _elem_elf_filename_kind(elem_base) is not None:
        prov = _elem_builder_provenance_from_raw(raw, data, elem_base)
        report.notes.append("elem builder provenance: %s" % prov["reason"])
        if prov["ok"]:
            if waiver and report.waiver_reason is None:
                report.set_waiver_reason(
                    "elem builder provenance: %s; byte-exact "
                    "KE.build_elf_bytes replay (notes/xmnpu-guard.md §9.26; "
                    "stock template policy findings downgraded to waived WARN)"
                    % prov["reason"])
        else:
            report.hard(
                "ELF_ELEM_PROVENANCE_MISMATCH",
                "ELF %s rejected by elem builder provenance: %s"
                % (elem_base, prov["reason"]),
                key=("elem_provenance", elem_base))
    # Host loader text-layout hard rules (notes/xmnpu-loader.md §2.3/§4):
    # running offset of each executable text section is 128B aligned; a
    # non-128-multiple .text before .k_text makes ModuleImpl::Load return 8;
    # per-kernel aligned size > 0x800000 leaves IB blocks=0.
    for hv in _host_elf_layout(raw)["errors"]:
        if hv["code"] in ("HOST_TEXT_RUN_ALIGN", "HOST_TEXT_BLOCK_RANGE"):
            report.hard(hv["code"], hv["message"],
                        kernel=hv.get("kernel"),
                        key=("host_text", hv["code"], hv.get("kernel") or ""))

    # ---- header policy checks -------------------------------------------
    hdr = raw
    if hdr.e_type != 2:
        report.policy("ELF_HEADER_FIELD",
                      "e_type=%d (expected ET_EXEC=2)" % hdr.e_type, key=("hdr", "type"))
    if hdr.e_machine != EM_XRING:
        report.policy("ELF_HEADER_FIELD",
                      "e_machine=0x%x (expected XRing=0x%x)" % (hdr.e_machine, EM_XRING),
                      key=("hdr", "machine"))
    if hdr.e_version != 1:
        report.policy("ELF_HEADER_FIELD", "e_version=%d (expected 1)" % hdr.e_version,
                      key=("hdr", "version"))
    if hdr.e_entry != 0:
        report.policy("ELF_HEADER_FIELD", "e_entry=%#x (expected 0)" % hdr.e_entry,
                      key=("hdr", "entry"))
    if hdr.e_flags != 1:
        report.policy("ELF_HEADER_FIELD", "e_flags=%#x (expected 1)" % hdr.e_flags,
                      key=("hdr", "flags"))
    if hdr.e_ehsize != 64:
        report.policy("ELF_HEADER_FIELD", "e_ehsize=%d (expected 64)" % hdr.e_ehsize,
                      key=("hdr", "ehsize"))
    if hdr.e_phentsize != 56:
        report.policy("ELF_HEADER_FIELD", "e_phentsize=%d (expected 56)" % hdr.e_phentsize,
                      key=("hdr", "phentsize"))
    if hdr.e_shentsize != 64:
        report.policy("ELF_HEADER_FIELD", "e_shentsize=%d (expected 64)" % hdr.e_shentsize,
                      key=("hdr", "shentsize"))
    if hdr.e_phnum == 0:
        report.policy("ELF_HEADER_FIELD", "e_phnum=0 (no program headers)",
                      key=("hdr", "phnum"))
    if hdr.e_shnum == 0:
        report.policy("ELF_HEADER_FIELD", "e_shnum=0 (no sections)",
                      key=("hdr", "shnum"))
    if hdr.e_shstrndx == 0:
        report.policy("ELF_HEADER_FIELD", "e_shstrndx=0 (null shstrtab)",
                      key=("hdr", "shstrndx"))

    # ---- program headers -------------------------------------------------
    load_seen = 0
    for p in hdr.phdrs:
        if p.p_type == 1:
            load_seen += 1
            if p.p_align > 1 and (p.p_align & (p.p_align - 1)) != 0:
                report.policy("ELF_PHDR_ALIGN",
                              "PT_LOAD #%d p_align=%#x not a power of two"
                              % (p.index, p.p_align), key=("phdr", p.index, "align"))
            elif p.p_align > 1 and (p.p_offset % p.p_align) != (p.p_vaddr % p.p_align):
                report.policy("ELF_PHDR_ALIGN",
                              "PT_LOAD #%d p_offset=%#x not congruent to "
                              "p_vaddr=%#x mod p_align=%#x"
                              % (p.index, p.p_offset, p.p_vaddr, p.p_align),
                              key=("phdr", p.index, "align"))
            if p.p_filesz > p.p_memsz:
                report.policy("ELF_PHDR_MEMSZ",
                              "PT_LOAD #%d p_filesz=%#x > p_memsz=%#x"
                              % (p.index, p.p_filesz, p.p_memsz),
                              key=("phdr", p.index, "memsz"))
    if load_seen == 0:
        report.policy("ELF_NO_PT_LOAD", "no PT_LOAD program header found",
                      key="no_pt_load")

    # ---- sections --------------------------------------------------------
    seen_names: Dict[str, int] = {}
    k_text: Dict[str, Section] = {}
    meta: Dict[str, Dict[str, Section]] = {"abi": {}, "info": {}, "arg": {}}
    for s in hdr.sections:
        nm = s.name
        if s.index == 0:
            continue
        if nm in seen_names and nm:
            report.policy("ELF_DUP_SECTION",
                          "duplicate section name %r (#%d and #%d)"
                          % (nm, seen_names[nm], s.index),
                          key=("dup_section", nm))
        else:
            seen_names[nm] = s.index
        if nm == ".text":
            if s.type != SHT_PROGBITS:
                report.policy("ELF_SECTION_TYPE",
                              ".text section type 0x%x != PROGBITS" % s.type,
                              key=("sec_type", ".text"))
            if s.size % TEXT_ALIGN != 0:
                report.policy("ELF_TEXT_SECTION_SIZE",
                              ".text size %#x is not a multiple of %d"
                              % (s.size, TEXT_ALIGN), key=("text_sec_size",))
            continue
        if nm.startswith(".k_text."):
            suffix = nm[len(".k_text."):]
            if not suffix:
                report.policy("ELF_SECTION_NAME",
                              "kernel section %r has empty kernel name" % nm,
                              key=("name", nm))
                continue
            if s.type != SHT_PROGBITS:
                report.policy("ELF_SECTION_TYPE",
                              "%s type=0x%x (expected PROGBITS=1)" % (nm, s.type),
                              key=("sec_type", ".k_text"))
            if s.offset % TEXT_ALIGN != 0:
                report.policy("ELF_TEXT_ALIGN",
                              "%s offset=%#x not %d-byte aligned (loader text "
                              "alignment requirement)" % (nm, s.offset, TEXT_ALIGN),
                              kernel=suffix, key=("text_off_align", suffix))
            if s.size % 8 != 0:
                report.policy("ELF_TEXT_SIZE_ALIGN",
                              "%s size=%#x not a multiple of 8 bytes (instruction "
                              "word)" % (nm, s.size),
                              kernel=suffix, key=("text_size_mod8", suffix))
            if s.size % TEXT_ALIGN != 0:
                report.policy("ELF_TEXT_SIZE_ALIGN",
                              "%s size=%#x not a multiple of %d (block alignment)"
                              % (nm, s.size, TEXT_ALIGN),
                              kernel=suffix, key=("text_size_128", suffix))
            if suffix not in k_text:
                k_text[suffix] = s
            continue
        if nm in (".k_abi", ".k_info", ".k_arg"):
            report.policy("ELF_SECTION_NAME",
                          "kernel metadata section %r has empty kernel name" % nm,
                          key=("name", nm))
            continue
        kind = None
        suffix = ""
        if nm.startswith(".k_abi."):
            kind, suffix = "abi", nm[len(".k_abi."):]
            exp_type = SHT_K_ABI
        elif nm.startswith(".k_info."):
            kind, suffix = "info", nm[len(".k_info."):]
            exp_type = SHT_K_INFO
        elif nm.startswith(".k_arg."):
            kind, suffix = "arg", nm[len(".k_arg."):]
            exp_type = SHT_K_ARG
        if kind is not None:
            if not suffix:
                report.policy("ELF_SECTION_NAME",
                              "kernel metadata section %r has empty kernel name" % nm,
                              key=("name", nm))
                continue
            if s.type != exp_type:
                report.policy("ELF_SECTION_TYPE",
                              "%s type=0x%x (expected 0x%x)" % (nm, s.type, exp_type),
                              kernel=suffix, key=("sec_type", nm[:7]))
            if suffix in meta[kind]:
                report.policy("ELF_DUP_KERNEL_SECTION",
                              "duplicate %s section for kernel %s (#%d and #%d)"
                              % (nm, suffix, meta[kind][suffix].index, s.index),
                              kernel=suffix, key=("dup_ksec", kind, suffix))
            else:
                meta[kind][suffix] = s
            # metadata size checks
            sz = len(s.data) if s.data is not None else 0
            if kind == "abi":
                if sz < 12:
                    report.hard("ELF_META_TRUNCATED",
                                "%s size=%d < 12; loader reads 12 bytes "
                                "regardless of section size (out-of-section read)"
                                % (nm, sz), kernel=suffix,
                                key=("meta_trunc", nm))
                elif sz > 12:
                    report.policy("ELF_META_EXTRA",
                                  "%s size=%d > 12 (extra bytes ignored by loader)"
                                  % (nm, sz), kernel=suffix,
                                  key=("meta_extra", "abi"))
            elif kind == "info":
                if sz < 8:
                    report.hard("ELF_META_TRUNCATED",
                                "%s size=%d < 8; loader reads w0/w1" % (nm, sz),
                                kernel=suffix, key=("meta_trunc", nm))
                elif sz == 8:
                    report.policy("ELF_INFO_SIZE_8",
                                  "%s size=8; loader skips w2(CacheInfo) and "
                                  "defaults it" % nm, kernel=suffix,
                                  key=("info_size", "8"))
                elif 8 < sz < 12:
                    report.hard("ELF_META_TRUNCATED",
                                "%s size=%d in 9..11; loader reads 12 bytes "
                                "regardless of section size" % (nm, sz),
                                kernel=suffix, key=("meta_trunc", nm))
                elif sz > 12:
                    report.policy("ELF_META_EXTRA",
                                  "%s size=%d > 12 (extra bytes ignored by loader)"
                                  % (nm, sz), kernel=suffix,
                                  key=("meta_extra", "info"))
            else:  # arg
                if sz % 2:
                    report.policy("ELF_ARG_SIZE_ODD",
                                  "%s size=%d is odd; loader uses len//2 entries"
                                  % (nm, sz), kernel=suffix,
                                  key=("arg_odd", suffix))
            continue

    # ---- kernel / metadata consistency ----------------------------------
    for name in sorted(k_text):
        for kind in ("abi", "info", "arg"):
            if name not in meta[kind]:
                report.policy(
                    "ELF_KERNEL_SECTION_MISSING",
                    "kernel %s: missing .k_%s.%s section" % (name, kind, name),
                    kernel=name, key=("missing_sec", name, kind))
    for kind in ("abi", "info", "arg"):
        for name in sorted(meta[kind]):
            if name not in k_text:
                report.policy(
                    "ELF_ORPHAN_META",
                    "orphan .k_%s.%s section without .k_text.%s"
                    % (kind, name, name),
                    kernel=name, key=("orphan", kind, name))
    if not k_text:
        report.policy("ELF_NO_KERNEL",
                      "ELF contains no .k_text.<kernel> sections",
                      key="no_kernel")

    # ---- per-kernel checks ----------------------------------------------
    kernel_raws = _extract_kernel_raws(os.path.abspath(path))
    for name in sorted(k_text):
        s = k_text[name]
        text = s.data if s.data is not None else b""
        if s.type == SHT_PROGBITS and text:
            _check_kernel_isa_and_cfg(name, text, report)
        elif not text:
            report.policy("ELF_EMPTY_KERNEL_TEXT",
                          "kernel %s: .k_text section is empty" % name,
                          kernel=name, key=("empty_text", name))
        raws = kernel_raws.get(name)
        if raws is not None:
            _check_kernel_abi_raw(name, raws, report)

    report.info(
        "CFG_SEMANTICS_ASSUMPTION",
        "CFG uses PC-relative target = pc + s20(imm)*8 for d44/2,d4c/2,d54/2; "
        "d44/d4c conditional, d54 unconditional (notes/xmnpu-isa-vmem-alu.md; "
        "contradicts xmnpu_isa.py next-PC; gaps G-01/G-02). "
        "d54 is still flagged ISA_CTRL_UNCONFIRMED by policy.",
        key="cfg_assumption")
    report.elapsed_s = time.time() - t0
    return report


_VALIDATE_ELF_CACHE: Dict[Tuple[str, str, bool, bool, Optional[str]], Report] = {}


def validate_elf(path: str, strict: bool = True, waiver: bool = True,
                 extra_waivers: Optional[Dict[str, str]] = None,
                 template_policy: bool = False) -> Report:
    """Validate one .mida ELF on the host.  Never touches a device.

    ``strict=True`` (default): unverified ISA/mode/CFG/ABI policy findings are
    ERROR; ``strict=False``: they are WARN while hard hazards remain ERROR.
    ``waiver=True`` applies baseline SHA-256 exemptions (Section 3 of notes).
    ``template_policy=True`` additionally applies the opt-in structural
    TileIR v1 pointwise contract (task-55) instead of requiring a per-SHA
    entry; unrelated ELFs keep the default behavior.
    Returns a :class:`Report`; ``report.ok`` is True iff no ERROR remains.
    """
    if template_policy:
        return _validate_elf_with_template_policy(
            path, strict=strict, waiver=waiver, extra_waivers=extra_waivers)
    try:
        with open(path, "rb") as fh:
            h = hashlib.sha256()
            while True:
                chunk = fh.read(1 << 20)
                if not chunk:
                    break
                h.update(chunk)
            sha = h.hexdigest()
    except OSError:
        return _validate_elf_uncached(path, strict, waiver)  # emits IO error
    ap = os.path.abspath(path)
    # Dynamic TileIR ELFs depend on the sibling recipe file; include its
    # digest in the cache key so adding/changing a recipe cannot reuse a
    # stale provenance result.
    key = (ap, sha, bool(strict), bool(waiver),
           _tileir_recipe_cache_key(path, sha))
    rep = _VALIDATE_ELF_CACHE.get(key)
    if rep is None:
        rep = _validate_elf_uncached(path, strict, waiver)
        _VALIDATE_ELF_CACHE[key] = rep
    # Return a shallow clone so callers cannot mutate cached reports.
    clone = Report(rep.target, rep.kind, rep.strict)
    clone.findings = [Finding(**vars(f)) for f in rep.findings]
    clone._agg = {}
    clone.waiver_reason = rep.waiver_reason
    clone.waivers = {k: {"count": v["count"], "reasons": list(v["reasons"])}
                     for k, v in rep.waivers.items()}
    clone.sha256 = rep.sha256
    clone.notes = list(rep.notes)
    clone.elapsed_s = rep.elapsed_s
    return clone


def _validate_elf_with_template_policy(
        path: str, strict: bool = True, waiver: bool = True,
        extra_waivers: Optional[Dict[str, str]] = None) -> Report:
    """Base guard + opt-in TileIR v1 pointwise structural contract policy."""
    base = validate_elf(path, strict=strict, waiver=waiver,
                        extra_waivers=extra_waivers)
    if not os.path.isfile(path):
        return base
    ap = os.path.abspath(path)
    try:
        raws = _extract_kernel_raws(ap)
    except Exception:
        return base
    if not raws:
        return base
    candidates: List[Tuple[str, Dict[str, Any], List[int]]] = []
    for kn in sorted(raws):
        raw = raws[kn] or {}
        text = raw.get("text") or b""
        if len(text) % 8:
            continue
        try:
            count = len(text) // 8
            words = list(struct.unpack("<%dQ" % count, text)) if count else []
        except struct.error:
            continue
        if _tileir_v1_candidate_words(words):
            candidates.append((kn, raw, words))
    if not candidates:
        return base
    pol = Report(path, "elf", strict)
    for kn, raw, words in candidates:
        _tileir_v1_check_kernel(kn, words, raw, pol, require_meta=True)
    base.findings.extend(pol.findings)
    all_candidate = len(candidates) == len(raws)
    policy_ok = not any(f.severity == "ERROR" for f in pol.findings)
    if policy_ok and all_candidate:
        reason = TILEIR_V1_WAIVER_REASON
        waived_any = False
        for f in base.findings:
            if f.code not in ("ISA_SYNC_UNVERIFIED", "ISA_CTRL_UNVERIFIED"):
                continue
            if not f.waived:
                if f.severity == "ERROR":
                    f.severity = "WARN"
                f.waived = True
                base.note_waiver(f.code, f.count, reason)
            f.waiver = reason
            waived_any = True
        if waived_any:
            for code in ("ISA_SYNC_UNVERIFIED", "ISA_CTRL_UNVERIFIED"):
                if code in base.waivers:
                    base.waivers[code]["reasons"] = [reason]
            base.waiver_reason = reason
            base.notes.append(
                "template-policy:tileir_pointwise_v1 structural contract "
                "passed; sync/control-flow policy findings downgraded to "
                "waived WARN without SHA-256 enrollment")
    return base


# ---------------------------------------------------------------------------
# Safe codegen template contracts (task-51, notes/xmnpu-isa-codegen-patterns.md)
# ---------------------------------------------------------------------------
# Host-only structural validation for the two *audited* codegen recipes:
#
#   counted_loop_v1  : stock copyKernel/fillKernel counted-loop skeleton
#                      (verified 32-word layout, runtime length in s4/s5 via
#                      d02/13 path, PC-relative d44 forward guard + d4c loop
#                      back-edge, canonical sync (d60/01 low=0 reg=0 b5l=1)).
#   tma_pointwise_v1 : stock DemoAdd / bcast/TileIR TMA pointwise skeleton
#                      (TMA load -> (d60/01 b5l=4) wait -> compute -> TMA store
#                      -> SYNC7 (b5l=7) + SYNC3 (d60/02 b5l=3), no loop).
#
# These checks are deliberately conservative and independent from SHA waivers:
# violations use TEMPLATE_* codes that are in NONWAIVABLE_CODES.  They do NOT
# invent semantics for unverified scalar ALU/compare/branch-condition forms;
# only the audited skeleton/sequence is accepted.

TEMPLATE_COPY_PREFIX15 = (
    0x70000F1000000008, 0x70201F0200000FFF, 0x6020013000001100,
    0x60200F310000000A, 0x70201F0200000000, 0x60208F2000001100,
    0xD2007F0100000000, 0xD2006F0000000007, 0xD02FAF1300006004,
    0xD200AF01FFFFFFFF, 0xD0006F290000700A, 0xD000602000008006,
    0xD2008F00000000F7, 0xD0006F2000006008, 0xD20F7F0000000006,
)
TEMPLATE_LOOP_TAIL7 = (
    0xD200BF000000000A, 0xD0204F060000A004, 0xD0200F0600006000,
    0xD0202F0600006002, 0xD200CF0000000007, 0xD200DF0000000007,
    0xD02FAF130000C004,
)
TEMPLATE_EPILOGUE_WORD = 0xD00F7F21000080F7
TEMPLATE_EXIT_WORD = 0xD400000100000000
TEMPLATE_NOP_WORD = 0xD400000000000000
TEMPLATE_SYNC_CANON = 0xD600010100000000
TEMPLATE_SYNC7_WORD = 0xD600070100000000
TEMPLATE_SYNC3_WORD = 0xD600030200000000
TEMPLATE_VMEM_B4 = {1: 0x30, 2: 0x50, 4: 0x00}
TEMPLATE_B4_ELEM = {0x30: 1, 0x50: 2, 0x00: 4}

TEMPLATE_COUNTED_ABI = bytes.fromhex("100200002026000018000000")
TEMPLATE_COUNTED_INFO = bytes.fromhex("000000000000000004040000")
TEMPLATE_COUNTED_ARG = bytes.fromhex("000302030403")
TEMPLATE_TMA_ALLOWED_META = frozenset({
    # stock DemoAddKernel (notes/xmnpu-tileir.md; device verified)
    (bytes.fromhex("200300013026000018000000"),
     bytes.fromhex("000000000000000007000000"),
     bytes.fromhex("000302030403060207020802")),
    # bcast_f16 / TileIR v1 resource shape (sreg32, vreg16, dsmem128)
    (bytes.fromhex("201000013026000018000000"),
     bytes.fromhex("000000000000000007000000"),
     bytes.fromhex("000302030403060207020802")),
})
# Sync recipes observed in the device-verified stock DemoAdd / bcast templates.
# (b4,b5l) with reg=0 and low=0.  Only (1,1) is generally verified; the rest
# are accepted *only inside this TMA pointwise template sequence*.
TEMPLATE_TMA_SYNC_RECIPES = frozenset({
    (0x01, 0x01), (0x02, 0x01), (0x00, 0x03),
    (0x02, 0x03), (0x01, 0x07), (0x01, 0x04),
})
TEMPLATE_TMA_SYNC7_PAIR = frozenset({(0x01, 0x07), (0x02, 0x03)})
TEMPLATE_602_VECTOR_B4 = frozenset({
    0x00, 0x01, 0x02, 0x03, 0x0A, 0x0C, 0x0E, 0x0F, 0x10, 0x11, 0x12,
    0x13, 0x14, 0x15, 0x16, 0x17, 0x18, 0x19, 0x1A, 0x1B, 0x30, 0x31, 0x33,
})

TEMPLATE_CONTRACTS = {
    "counted_loop_v1": {
        "description": "stock copy/fill counted loop: 15-word verified prologue, "
                       "d44/02 guard -> epilogue (EXIT), runtime-length loop via "
                       "d02/13 + d4c/02 back-edge to body, canonical sync only",
        "status": "offline-structural (runtime length loop skeleton device-verified "
                  "in stock copyKernel; probe ELFs generated by task-51 not yet "
                  "device-run without lead approval)",
        "evidence": "notes/xmnpu-asm.md; notes/xmnpu-isa-codegen-patterns.md; "
                    "notes/xmnpu-guard.md §9.11 (bcast presave/s6 fix)",
    },
    "tma_pointwise_v1": {
        "description": "stock DemoAdd/bcast TMA pointwise: TMA load -> d60/01 b5l=4 "
                       "wait -> vector compute -> TMA store -> SYNC7+SYNC3; "
                       "allowed TMA sync recipe set; 2x d44/02 forward guards + "
                       "2x d4c/06 marker with SYNC7/SYNC3 context; no loops",
        "status": "offline-structural (stock DemoAdd/bcast bodies device-verified; "
                  "sync recipe scope limited to TMA context)",
        "evidence": "notes/xmnpu-tileir.md; notes/xmnpu-bcast.md; "
                    "notes/xmnpu-isa-ctrl-sync.md; notes/xmnpu-isa-codegen-patterns.md",
    },
    "tileir_pointwise_v1": {
        "description": "TileIR v1 pointwise emitter (task-48/55): metadata exact, "
                       "ps in {0,7,9} stock 55-word prefix with exact presave, "
                       "16-word-aligned stock 44-word suffix (+NOP pad), exact "
                       "movi_v(1,0)+RAMP head, one of 36 offset-setup sequences, "
                       "whitelisted load/CVT/ALU/sync body with exact d60 sync "
                       "context, and sync->movi11->add->a20->SYNC7->SYNC3 tail; "
                       "no control-flow or unknown op in the body; d4c/06 markers "
                       "only at prefix/suffix with SYNC7/SYNC3 neighborhoods",
        "status": "offline-structural policy (task-55; replaces per-SHA TileIR v1 "
                  "exemptions for --template-policy; 15/15 v1 ELFs device-verified "
                  "bit-exact by kc-elem task-48)",
        "evidence": "notes/xmnpu-tileir-v1.md; notes/xmnpu-guard.md; "
                    "notes/xmnpu-isa-codegen-patterns.md; tools/xmnpu_tileir.py",
    },
}

# Exact-SHA opt-in mapping for validate_template_elf(path) auto contract lookup.
# Updated only with evidence in notes/xmnpu-isa-codegen-patterns.md (task-51
# write scope does not include notes/xmnpu-guard.md; no SHA waivers are added).
TEMPLATE_ELF_CONTRACTS: Dict[str, str] = {
    # stock DemoAddKernel (artifacts/mac-analysis/kernels/elf22_DemoAddKernel.elf)
    "fdb457e0fc75d85d6914e2bc4c1115c1a6f72e1e3a08a214b638260217c6aa84": "tma_pointwise_v1",
    # bcast_f16.elf (reviewed P1 sha in REVIEWED_P1_ELF_SHA256)
    "5b6e4d8716639b80f82175ed87b7053b02f7722eed84237cf4ba732136d8fa7f": "tma_pointwise_v1",
    # task-51 generated core-skeleton probes (artifacts/xmnpu/codegen_probe;
    # validated strict without waiver; regenerate via xmnpu_codegen_patterns.py)
    "f69f361ae6b45ac52e5e5d13e1b67591d3ceb0e9c21927f2a99ff3f744925bc6": "counted_loop_v1",
    "0a3dc247beeb42b447798bd86248c01438ac7ac9716e7c5150255fff2310baf3": "counted_loop_v1",
}


def _tp_tma_low_ok(low: int, elem: int) -> bool:
    """Verified TMA descriptor low pattern: high byte=elem bytes, byte2=0x10,
    low16 carries the buffer/block offset (stock A=0, B=0x2000)."""
    return (low >> 24) == elem and ((low >> 16) & 0xFF) == 0x10


def _tp_word(op: int, b4: int = 0, low: int = 0, reg: int = 0,
             b5l: int = 0xF) -> int:
    return (((op & 0xFFF) << 52) | ((reg & 0xFF) << 44)
            | ((b5l & 0xF) << 40) | ((b4 & 0xFF) << 32) | (low & 0xFFFFFFFF))


def _tp_branch_forms(words: Sequence[int]) -> Dict[str, Any]:
    """Collect branch/marker/EXIT/sync counts for template diagnostics."""
    out: Dict[str, Any] = {"d44": [], "d4c2": [], "d54": [], "d4c06": [],
                           "d4404": [], "exit": [], "sync": [], "ctrl_other": []}
    for i, w in enumerate(words):
        f = _decode_word(w)
        op, b4 = f["op"], f["b4"]
        if op == 0xD44 and b4 == 0x02:
            out["d44"].append(i)
        elif op == 0xD4C and b4 == 0x02:
            out["d4c2"].append(i)
        elif op == 0xD54 and b4 == 0x02:
            out["d54"].append(i)
        elif op == 0xD4C and b4 == 0x06:
            out["d4c06"].append(i)
        elif op == 0xD44 and b4 == 0x04:
            out["d4404"].append(i)
        elif op == 0xD40 and b4 == 0x01 and f["low"] == 0:
            out["exit"].append(i)
        elif op == 0xD60:
            out["sync"].append(i)
    return out


def _tp_cfg_check(words: Sequence[int], report: Report, kernel: str) -> None:
    """Template CFG check using PC-relative s20(low) branch targets.

    Hard structural errors use TEMPLATE_CFG_* codes (never waived): branch out
    of range, self-loop, falloff, no reachable EXIT, unreachable non-NOP word.
    Trailing NOP padding after EXIT is allowed.
    """
    n = len(words)
    if n == 0:
        report.add("ERROR", "TEMPLATE_LAYOUT", "kernel %s: empty template text" % kernel,
                   kernel=kernel)
        return
    exits_seen = [i for i, w in enumerate(words)
                  if _decode_word(w)["op"] == 0xD40
                  and _decode_word(w)["b4"] == 0x01
                  and _decode_word(w)["low"] == 0]
    if len(exits_seen) != 1:
        report.add("ERROR", "TEMPLATE_CFG_NO_EXIT",
                   "kernel %s: template must contain exactly one d40/01 EXIT "
                   "(found %d at %s)" % (kernel, len(exits_seen), exits_seen),
                   kernel=kernel)
    reach: Set[int] = set()
    stack = [0]
    reached_exit = False
    while stack:
        i = stack.pop()
        if i in reach:
            continue
        if i < 0 or i >= n:
            report.add("ERROR", "TEMPLATE_CFG_FALLOFF",
                       "kernel %s: template control flow leaves text bounds "
                       "(index %d, n=%d)" % (kernel, i, n),
                       kernel=kernel)
            continue
        reach.add(i)
        f = _decode_word(words[i])
        op, b4, low = f["op"], f["b4"], f["low"]
        if op == 0xD40 and b4 == 0x01 and low == 0:
            reached_exit = True
            continue
        if op == 0xD44 and b4 == 0x02:
            tgt = i + _signed20(low)
            if tgt < 0 or tgt >= n:
                report.add("ERROR", "TEMPLATE_CFG_OOB",
                           "kernel %s: d44/02 at idx %d targets out-of-range "
                           "idx %d (n=%d)" % (kernel, i, tgt, n),
                           kernel=kernel)
            elif tgt == i:
                report.add("ERROR", "TEMPLATE_CFG_SELF_LOOP",
                           "kernel %s: d44/02 at idx %d branches to itself"
                           % (kernel, i), kernel=kernel)
            else:
                stack.append(tgt)
            if i + 1 >= n:
                report.add("ERROR", "TEMPLATE_CFG_FALLOFF",
                           "kernel %s: d44/02 at idx %d fallthrough past end "
                           "of template text" % (kernel, i), kernel=kernel)
            else:
                stack.append(i + 1)
        elif op in (0xD4C, 0xD54) and b4 == 0x02:
            tgt = i + _signed20(low)
            if tgt < 0 or tgt >= n:
                report.add("ERROR", "TEMPLATE_CFG_OOB",
                           "kernel %s: op=%#x b4=2 at idx %d targets out-of-range "
                           "idx %d (n=%d)" % (kernel, op, i, tgt, n),
                           kernel=kernel)
            elif tgt == i:
                report.add("ERROR", "TEMPLATE_CFG_SELF_LOOP",
                           "kernel %s: op=%#x at idx %d branches to itself"
                           % (kernel, op, i), kernel=kernel)
            else:
                stack.append(tgt)
            if op == 0xD4C:
                if i + 1 >= n:
                    report.add("ERROR", "TEMPLATE_CFG_FALLOFF",
                               "kernel %s: d4c/02 at idx %d fallthrough past end"
                               % (kernel, i), kernel=kernel)
                else:
                    stack.append(i + 1)
        else:
            if i + 1 >= n:
                report.add("ERROR", "TEMPLATE_CFG_FALLOFF",
                           "kernel %s: template falls off end at idx %d without EXIT"
                           % (kernel, i), kernel=kernel)
            else:
                stack.append(i + 1)
    if not reached_exit:
        report.add("ERROR", "TEMPLATE_CFG_NO_EXIT",
                   "kernel %s: no reachable EXIT from entry 0" % kernel,
                   kernel=kernel)
    for i, w in enumerate(words):
        if i in reach or w == TEMPLATE_NOP_WORD:
            continue
        report.add("ERROR", "TEMPLATE_UNREACHABLE",
                   "kernel %s: unreachable non-NOP instruction at idx %d (%s)"
                   % (kernel, i, _fmt_word(w)), kernel=kernel)


# ---------------------------------------------------------------------------
# TileIR v1 pointwise structural policy (task-55)
# ---------------------------------------------------------------------------
# Opt-in ``--template-policy``: instead of enrolling every new TileIR v1 ELF by
# SHA-256, validate the emitted structure against the fixed TileIR v1 recipe
# (notes/xmnpu-tileir-v1.md; notes/xmnpu-guard.md).  The two stock prefix/suffix
# regions are copied verbatim by tools/xmnpu_tileir.py, so they are pinned as
# constants here (no runtime dependency on xmnpu_asm/xmnpu_tileir).

TILEIR_V1_STOCK_WORDS = tuple([
    0x70001F100000000C, 0x70200F0200000FFF, 0x6020013000000101,
    0xD2009F010000000C, 0x70202F0100000009, 0x4C201F0009002101,
    0x60201F3100001100, 0x70202F0200000000, 0x60209F2000002101,
    0xD200AF00000000F7, 0xD000B0200000900A, 0xD20F7F000000000B,
    0xD44F7F0200000026, 0xD0006F070040600E, 0xC0010F5000000800,
    0xC0000F2000020800, 0xD2001F0100000010, 0xD001AF2300001006,
    0xD2006F0100000008, 0xD600010200000000, 0xD000BF2300006000,
    0xD200CF01000000FF, 0xD0000F200000C000, 0xD0000F210000B000,
    0xD200BF0100001000, 0x70201F0100000000, 0x70202F0100000016,
    0x50201F000B002101, 0x70218F0400000101, 0xD2019F0000000017,
    0xD201BF0100000000, 0xD201CF000000001B, 0xD201DF000000001B,
    0xD201EF000000001B, 0xF00000000001B010, 0xD0000F070040700E,
    0xC0010F5000000802, 0xC0002F2000020802, 0xD001AF2300001000,
    0xD600010200000000, 0xD0000F2300006002, 0xD0001F200000C002,
    0xD0000F2100000001, 0x70201F0100000000, 0x70202F0100000016,
    0x50201F000B002101, 0x70218F0400000101, 0xD2019F0000000017,
    0xD2000F0100002000, 0xF000000000000010, 0xD00F7F210000A0F7,
    0xD600030000000000, 0xD600030200000000, 0xD600070100000000,
    0xD4C00F0600000000, 0x70201F0200000002, 0x60200F3300001100,
    0xA000100004100000, 0x70202F0200002000, 0x60202F1400002100,
    0xA000200004102000, 0xD600040100000000, 0x60201F0100002101,
    0x70202F0200004000, 0x60200F3100002100, 0xA200100004100000,
    0xD600070100000000, 0xD600030200000000, 0xD4C00F0600000000,
    0xD2000F00000000F7, 0xD0001F2000009000, 0xD20F7F0000000001,
    0xD44F7F0200000018, 0xD0001F070040800E, 0xC0006F5000000804,
    0xC0002F2000020804, 0xD2003F0100000010, 0xD0010F2300003001,
    0xD2001F0100000008, 0xD600010200000000, 0xD0001F2300001002,
    0xD2003F01000000FF, 0xD0002F2000003002, 0xD0001F2100001002,
    0xD2002F0100001000, 0x70200F0100000001, 0x70201F010000000C,
    0x50200F0002001100, 0x7020EF0400000100, 0xD200FF000000000D,
    0xD2011F0100000000, 0xD2012F0000000011, 0xD2013F0000000011,
    0xD2014F0000000011, 0xD2001F0100004000, 0xF100000000001006,
    0xD00F7F21000000F7, 0xD400000100000000, 0xD400000000000000,
    0xD400000000000000, 0xD400000000000000, 0xD400000000000000,
    0xD400000000000000, 0xD400000000000000, 0xD400000000000000,
    0xD400000000000000, 0xD400000000000000, 0xD400000000000000,
    0xD400000000000000, 0xD400000000000000, 0xD400000000000000,
    0xD400000000000000,
])

TILEIR_V1_ABI = bytes.fromhex("201000013026000018000000")
TILEIR_V1_INFO = bytes.fromhex("000000000000000007000000")
TILEIR_V1_ARG = bytes.fromhex("000302030403060207020802")

TILEIR_V1_PREFIX = TILEIR_V1_STOCK_WORDS[:55]
TILEIR_V1_SUFFIX = TILEIR_V1_STOCK_WORDS[68:]
TILEIR_V1_PRESAVE_LEN = (0, 7, 9)

TILEIR_V1_HEAD = (
    0x70201F0200000000,   # movi_v(1, 0)
    0x60200F3300001100,   # RAMP_WORD
)
TILEIR_V1_SYNC_CANON = 0xD600010100000000
TILEIR_V1_SYNC4 = 0xD600040100000000
TILEIR_V1_SYNC7 = 0xD600070100000000
TILEIR_V1_SYNC3 = 0xD600030200000000
TILEIR_V1_SYNC_WORDS = frozenset({
    TILEIR_V1_SYNC_CANON, TILEIR_V1_SYNC4, TILEIR_V1_SYNC7, TILEIR_V1_SYNC3,
})
TILEIR_V1_MOVI11_0 = 0x7020BF0200000000
TILEIR_V1_ADD0_EPILOGUE = 0x60200F140000B10A
TILEIR_V1_CVT_744 = 0x74401F0C00000101
TILEIR_V1_MARKER = 0xD4C00F0600000000
TILEIR_V1_BRANCH_PREFIX = 0xD44F7F0200000026
TILEIR_V1_BRANCH_SUFFIX = 0xD44F7F0200000018
TILEIR_V1_EXIT = 0xD400000100000000
TILEIR_V1_NOP = 0xD400000000000000
TILEIR_V1_BCAST_MOVI_V_1_1 = 0x70201F0200000001
TILEIR_V1_DEMOADD_MOVI_V_1_2 = 0x70201F0200000002

# TMA/data-type byte (b4) -> element size (bytes).  IO_DT in xmnpu_tileir.py.
TILEIR_V1_B4_ELEM = {0x00: 4, 0x50: 2, 0x30: 1}
TILEIR_V1_ELEM_B3 = {4: 4, 2: 2, 1: 1}
# 0x33 is only legal as the fixed RAMP head word (idx 1), never in the
# expression region; keep it out of the expression whitelist.
TILEIR_V1_VEC602_B4 = frozenset({0x00, 0x01, 0x02, 0x03, 0x0E, 0x14, 0x1A})
TILEIR_V1_VEC600_B4 = frozenset({0x00, 0x01, 0x02, 0x03})
TILEIR_V1_CVT758_B4 = frozenset({0x02, 0x08, 0x09})
TILEIR_V1_BODY_OPS = frozenset({
    0x702, 0x602, 0x600, 0xA00, 0xA20, 0x758, 0x744, 0xD60,
})
TILEIR_V1_CTRL_OPS = frozenset({0xD40, 0xD44, 0xD4C, 0xD54})
TILEIR_V1_WAIVER_REASON = (
    "template-policy:tileir_pointwise_v1 structural contract (no SHA-256 "
    "registry; notes/xmnpu-guard.md §9.15)"
)


def _tileir_v1_movi_v(reg: int, low: int = 0) -> int:
    return _tp_word(0x702, 0x02, low, reg=reg, b5l=0xF)


def _tileir_v1_add(reg: int, src_a: int, src_b: int) -> int:
    return _tp_word(0x602, 0x14, (src_b << 12) | (1 << 8) | src_a,
                    reg=reg, b5l=0xF)


def _tileir_v1_sync_ok(word: int) -> bool:
    return word in TILEIR_V1_SYNC_WORDS


def _tileir_v1_presave_candidates(ps: int) -> Tuple[Tuple[int, ...], ...]:
    """Exact presave sequences emitted for each possible leading length."""
    def make(slots: Sequence[int]) -> Tuple[int, ...]:
        out: List[int] = [_tileir_v1_movi_v(15, 0), TILEIR_V1_SYNC_CANON]
        for slot in slots:
            dst = 13 if slot == 6 else 14
            out.append(_tp_word(0x602, 0x14, (15 << 12) | slot,
                                reg=dst, b5l=0xF))
            out.append(TILEIR_V1_SYNC_CANON)
        out.extend([
            _tp_word(0xD20, 0x01, 0, reg=6, b5l=0xF),
            _tp_word(0xD20, 0x01, 0, reg=7, b5l=0xF),
            TILEIR_V1_SYNC_CANON,
        ])
        return tuple(out)
    if ps == 0:
        return ((),)
    if ps == 7:
        return (make((6,)), make((7,)))
    if ps == 9:
        return (make((6, 7)),)
    return ()


def _tileir_v1_scale_words(tgt: int, elem: int) -> List[int]:
    if elem == 1:
        return [_tileir_v1_movi_v(tgt, 0), _tileir_v1_add(tgt, 0, tgt)]
    if elem == 2:
        return [_tileir_v1_add(tgt, 0, 0)]
    if elem == 4:
        return [_tileir_v1_add(tgt, 0, 0), _tileir_v1_add(tgt, tgt, tgt)]
    raise ValueError("bad elem %r" % (elem,))


def _tileir_v1_offset_sequences() -> List[Tuple[Tuple[int, ...], Tuple[bool, bool, int, int]]]:
    """All 36 valid build_offsets() sequences with (uses_a, uses_b, ea, ec)."""
    seqs: List[Tuple[Tuple[int, ...], Tuple[bool, bool, int, int]]] = []
    for uses_a in (False, True):
        for uses_b in (False, True):
            for ea in (1, 2, 4):
                for ec in (1, 2, 4):
                    ws: List[int] = []
                    if uses_a:
                        ws.extend(_tileir_v1_scale_words(8, ea))
                    if uses_b:
                        ws.extend(_tileir_v1_scale_words(9, ea))
                        ws.append(_tileir_v1_movi_v(11, 0x2000))
                        ws.append(_tileir_v1_add(9, 9, 11))
                    ws.extend(_tileir_v1_scale_words(10, ec))
                    ws.append(_tileir_v1_movi_v(11, 0x4000))
                    ws.append(_tileir_v1_add(10, 10, 11))
                    seqs.append((tuple(ws), (uses_a, uses_b, ea, ec)))
    return seqs


def _tileir_v1_candidate_words(words: Sequence[int]) -> bool:
    """Recognize a TileIR v1 pointwise candidate by its fixed skeleton.

    Does not rely on metadata (metadata damage is reported as TEMPLATE_META by
    the checker).  A candidate has the TileIR v1 body head [movi_v(1,0), RAMP]
    at one of the legal prefix positions, or the stock 55-word prefix with a
    head that is neither the stock DemoAdd (movi_v(1,2)) nor bcast
    (movi_v(1,1)) head (so a damaged TileIR head is still diagnosed while the
    unrelated stock templates are not misclassified; all three share the stock
    55-word prefix and 44-word suffix).
    """
    n = len(words)
    for ps in TILEIR_V1_PRESAVE_LEN:
        if n >= ps + 57 and tuple(words[ps + 55:ps + 57]) == TILEIR_V1_HEAD:
            return True
        if n >= ps + 57 and tuple(words[ps:ps + 55]) == TILEIR_V1_PREFIX:
            if words[ps + 55] == TILEIR_V1_HEAD[0]:
                return True
            if (words[ps + 56] == TILEIR_V1_HEAD[1]
                    and words[ps + 55] not in (
                        TILEIR_V1_BCAST_MOVI_V_1_1,
                        TILEIR_V1_DEMOADD_MOVI_V_1_2)):
                return True
    return False


def _tileir_v1_epilogue_tail(out_b4: int) -> List[int]:
    b3 = TILEIR_V1_B4_ELEM[out_b4]
    return [
        TILEIR_V1_SYNC_CANON,
        TILEIR_V1_MOVI11_0,
        TILEIR_V1_ADD0_EPILOGUE,
        _tp_word(0xA20, out_b4, (b3 << 24) | 0x100000, reg=1, b5l=0),
        TILEIR_V1_SYNC7,
        TILEIR_V1_SYNC3,
    ]


def _tileir_v1_check_layout(kernel: str, words: Sequence[int],
                            report: Report) -> Tuple[Optional[int], Optional[int], str]:
    """Locate prefix/presave and suffix; report layout defects.  Returns
    (ps, suf, mode) where mode is 'ok', 'approx' or 'broken'."""
    words = tuple(int(w) & 0xFFFFFFFFFFFFFFFF for w in words)
    n = len(words)
    if n == 0:
        report.hard("TEMPLATE_LAYOUT", "kernel %s: empty TileIR v1 text" % kernel,
                    kernel=kernel)
        return None, None, "broken"
    if n % 16:
        report.hard("TEMPLATE_LAYOUT",
                    "kernel %s: TileIR v1 text length %d words is not a multiple "
                    "of 16 (16-word/128B padding)" % (kernel, n), kernel=kernel)
    ps: Optional[int] = None
    for cand in TILEIR_V1_PRESAVE_LEN:
        if n < cand + 57:
            continue
        if (words[cand:cand + 55] == TILEIR_V1_PREFIX
                and tuple(words[:cand]) in _tileir_v1_presave_candidates(cand)):
            ps = cand
            break
    if ps is None:
        for cand in TILEIR_V1_PRESAVE_LEN:
            if (n >= cand + 57
                    and tuple(words[cand + 55:cand + 57]) == TILEIR_V1_HEAD
                    and tuple(words[:cand]) in _tileir_v1_presave_candidates(cand)):
                ps = cand
                break
    if ps is None:
        for cand in TILEIR_V1_PRESAVE_LEN:
            if n >= cand + 57 and tuple(words[cand + 55:cand + 57]) == TILEIR_V1_HEAD:
                ps = cand
                break
    if ps is None:
        for cand in TILEIR_V1_PRESAVE_LEN:
            if n >= cand + 55 and words[cand:cand + 55] == TILEIR_V1_PREFIX:
                ps = cand
                break
    if ps is None:
        report.hard("TEMPLATE_SKELETON",
                    "kernel %s: cannot locate stock 55-word prefix + TileIR v1 "
                    "body head/presave (ps in %s)" % (kernel, TILEIR_V1_PRESAVE_LEN),
                    kernel=kernel)
        return None, None, "broken"

    if tuple(words[:ps]) not in _tileir_v1_presave_candidates(ps):
        report.hard("TEMPLATE_SKELETON",
                    "kernel %s: presave words (: %d) do not match the expected "
                    "TileIR v1 presave sequence" % (kernel, ps), kernel=kernel)
    if words[ps:ps + 55] != TILEIR_V1_PREFIX:
        diffs = [i for i in range(55)
                 if ps + i < n and words[ps + i] != TILEIR_V1_PREFIX[i]]
        report.hard("TEMPLATE_SKELETON",
                    "kernel %s: stock 55-word prefix mismatch at relative "
                    "indices %s" % (kernel, diffs[:8]), kernel=kernel)
    if n < ps + 57 or tuple(words[ps + 55:ps + 57]) != TILEIR_V1_HEAD:
        report.hard("TEMPLATE_SKELETON",
                    "kernel %s: body head is not movi_v(1,0)+RAMP_WORD"
                    % kernel, kernel=kernel)

    body_start = ps + 55
    suf: Optional[int] = None
    exact_hits = [i for i in range(body_start + 2, n - 43)
                  if words[i:i + 44] == TILEIR_V1_SUFFIX]
    if len(exact_hits) == 1:
        suf = exact_hits[0]
    elif len(exact_hits) > 1:
        report.hard("TEMPLATE_LAYOUT",
                    "kernel %s: stock 44-word suffix occurs multiple times (%s)"
                    % (kernel, exact_hits), kernel=kernel)
        suf = exact_hits[0]
    else:
        # Try to find a suffix damaged at one of the control/padding words by
        # its long stable tail (suffix words 1..43), for diagnostics.
        approx = [i for i in range(body_start + 2, n - 43)
                  if words[i + 1:i + 44] == TILEIR_V1_SUFFIX[1:]]
        if approx:
            suf = approx[0]
            diffs = [j for j in range(44)
                     if suf + j < n and words[suf + j] != TILEIR_V1_SUFFIX[j]]
            report.hard("TEMPLATE_LAYOUT",
                        "kernel %s: stock 44-word suffix mismatch at relative "
                        "indices %s" % (kernel, diffs[:8]), kernel=kernel)
        else:
            # Match any 16-word tail of the suffix (e.g. more damaged).
            for cut in (20, 16, 12, 8):
                for base in range(n - 44 + cut, n - 4):
                    if base < body_start + 2:
                        continue
                    if words[base:base + (44 - cut)] == TILEIR_V1_SUFFIX[cut:]:
                        suf = base - cut
                        break
                if suf is not None:
                    break
            if suf is not None and suf >= body_start + 2:
                report.hard("TEMPLATE_LAYOUT",
                            "kernel %s: stock 44-word suffix damaged (partial "
                            "match at idx %d)" % (kernel, suf), kernel=kernel)
            else:
                report.hard("TEMPLATE_LAYOUT",
                            "kernel %s: stock 44-word suffix not found"
                            % kernel, kernel=kernel)
                return ps, None, "broken"
    if suf < body_start + 2:
        report.hard("TEMPLATE_LAYOUT",
                    "kernel %s: suffix at idx %d overlaps prefix/head"
                    % (kernel, suf), kernel=kernel)
        return ps, suf, "broken"
    if suf + 44 > n:
        report.hard("TEMPLATE_LAYOUT",
                    "kernel %s: suffix at idx %d extends past text end (n=%d)"
                    % (kernel, suf, n), kernel=kernel)
        return ps, suf, "broken"
    for j in range(suf + 44, n):
        if words[j] != TILEIR_V1_NOP:
            report.hard("TEMPLATE_LAYOUT",
                        "kernel %s: trailing word idx %d after suffix is not NOP "
                        "(got %s)" % (kernel, j, _fmt_word(words[j])),
                        kernel=kernel)
            break
    return ps, suf, ("ok" if len(exact_hits) == 1 else "approx")


def _tileir_v1_check_control(kernel: str, words: Sequence[int],
                             ps: Optional[int], suf: Optional[int],
                             report: Report) -> None:
    """Control-flow / d4c marker placement, branch words and CFG reachability."""
    n = len(words)
    for i, w in enumerate(words):
        f = _decode_word(w)
        op, b4, low = f["op"], f["b4"], f["low"]
        if op == 0xD4C and b4 == 0x06:
            allowed = set()
            if ps is not None:
                allowed.add(ps + 54)
            if suf is not None:
                allowed.add(suf)
            if i not in allowed:
                report.hard("TEMPLATE_CONTROL",
                            "kernel %s: d4c/06 marker at idx %d is outside the "
                            "stock prefix/suffix positions %s"
                            % (kernel, i, sorted(allowed)), kernel=kernel)
            elif ps is not None and suf is not None:
                if i == ps + 54:
                    # prefix marker must equal stock word preceded by SYNC7
                    if w != TILEIR_V1_MARKER or i < 1 or words[i - 1] != TILEIR_V1_SYNC7:
                        report.hard("TEMPLATE_CONTROL",
                                    "kernel %s: prefix d4c/06 at idx %d must be "
                                    "stock word 0xD4C00F0600000000 preceded by "
                                    "SYNC7 (d60/01 b5l=7)" % (kernel, i),
                                    kernel=kernel)
                if i == suf:
                    if w != TILEIR_V1_MARKER:
                        report.hard("TEMPLATE_CONTROL",
                                    "kernel %s: suffix d4c/06 at idx %d must be "
                                    "stock word 0xD4C00F0600000000" % (kernel, i),
                                    kernel=kernel)
                    if i < 1 or words[i - 1] != TILEIR_V1_SYNC3:
                        report.hard("TEMPLATE_CONTROL",
                                    "kernel %s: suffix d4c/06 at idx %d must be "
                                    "immediately preceded by body SYNC3 "
                                    "(d60/02 b5l=3)" % (kernel, i), kernel=kernel)
        elif op == 0xD4C and b4 == 0x02:
            report.hard("TEMPLATE_CONTROL",
                        "kernel %s: d4c/02 loop/branch at idx %d is not part of "
                        "the TileIR v1 pointwise recipe" % (kernel, i),
                        kernel=kernel)
        elif op == 0xD54 and b4 == 0x02:
            report.hard("TEMPLATE_CONTROL",
                        "kernel %s: d54/02 control transfer at idx %d is not part "
                        "of the TileIR v1 pointwise recipe" % (kernel, i),
                        kernel=kernel)
        elif op == 0xD44 and b4 == 0x02:
            allowed = set()
            if ps is not None:
                allowed.add(ps + 12)
            if suf is not None:
                allowed.add(suf + 4)
            if i not in allowed:
                report.hard("TEMPLATE_CONTROL",
                            "kernel %s: d44/02 header branch at idx %d is outside "
                            "the stock prefix/suffix positions %s"
                            % (kernel, i, sorted(allowed)), kernel=kernel)
            expected = (TILEIR_V1_BRANCH_PREFIX if ps is not None and i == ps + 12
                        else TILEIR_V1_BRANCH_SUFFIX)
            if w != expected:
                report.hard("TEMPLATE_CONTROL",
                            "kernel %s: d44/02 at idx %d differs from stock word "
                            "%s (got %s)" % (kernel, i, _fmt_word(expected),
                                             _fmt_word(w)), kernel=kernel)
        elif op == 0xD40 and b4 == 0x01 and low == 0:
            if suf is None or i != suf + 29:
                report.hard("TEMPLATE_CONTROL",
                            "kernel %s: d40/01 EXIT at idx %d is outside the "
                            "stock suffix EXIT position" % (kernel, i),
                            kernel=kernel)
    # Internal-unreachable/falloff checks (same code family as other templates).
    if ps is not None and suf is not None:
        _tp_cfg_check(words, report, kernel)
    else:
        _tp_cfg_check(words, report, kernel)


def _tileir_v1_check_offsets(kernel: str, body: Sequence[int],
                             report: Report) -> Tuple[Optional[int],
                                                      Optional[Tuple[bool, bool, int, int]]]:
    """Match build_offsets() sequences after the 2-word head.  Returns
    (expr_start_index, (uses_a, uses_b, ea, ec)) or (None, None)."""
    for seq, cfg in _tileir_v1_offset_sequences():
        if len(body) >= 2 + len(seq) and tuple(body[2:2 + len(seq)]) == seq:
            return 2 + len(seq), cfg
    report.hard("TEMPLATE_BODY",
                "kernel %s: body offset setup does not match any of the 36 "
                "TileIR v1 build_offsets sequences" % kernel, kernel=kernel)
    return None, None


def _tileir_v1_expr_classify(word: int) -> str:
    f = _decode_word(word)
    op, b4 = f["op"], f["b4"]
    if op in TILEIR_V1_CTRL_OPS:
        return "control"
    if op == 0x702 and b4 == 0x02:
        return "movi_v"
    if op == 0x602 and b4 in TILEIR_V1_VEC602_B4:
        return "vec602"
    if op == 0x600 and b4 in TILEIR_V1_VEC600_B4:
        return "vec600"
    if op == 0xA00 and b4 in TILEIR_V1_B4_ELEM:
        return "load"
    if op == 0xA20 and b4 in TILEIR_V1_B4_ELEM:
        return "store"
    if op == 0x758 and b4 in TILEIR_V1_CVT758_B4:
        return "cvt758"
    if op == 0x744 and b4 == 0x0C:
        return "cvt744"
    if op == 0xD60:
        return "sync"
    return "unknown"


def _tileir_v1_check_word_form(kind: str, word: int, kernel: str, idx: int,
                               report: Report, n_vreg: int = 16) -> Optional[Dict[str, int]]:
    """Validate the exact bit-level form of a whitelisted body instruction."""
    f = _decode_word(word)
    op, b4, low, reg, b5l = f["op"], f["b4"], f["low"], f["reg"], f["b5l"]
    bad = False
    if kind == "movi_v":
        bad = (op != 0x702 or b4 != 0x02 or b5l != 0xF or reg >= n_vreg)
    elif kind in ("vec602", "vec600"):
        bad = (b5l != 0xF or reg >= n_vreg)
        if not bad:
            if low & ~0x0040FF0F:
                bad = True
            if ((low >> 8) & 0xF) != 1:
                bad = True
            src_a = low & 0xF
            src_b = (low >> 12) & 0xF
            extra = low & ~0x0000FF0F
            if src_a >= n_vreg or src_b >= n_vreg:
                bad = True
            # For op=600 only b4=01 (f16 add/sub) may carry extra 0x400000;
            # for op=602 only b4=01 (f32 add/sub) may carry it; the integer
            # ALU b4 values (0x0e/0x14/0x1a) and min/max never carry it.
            if extra not in (0, 0x400000):
                bad = True
            if extra == 0x400000 and not (op in (0x602, 0x600) and b4 == 0x01):
                bad = True
            if op == 0x602 and b4 in (0x0E, 0x14, 0x1A) and extra != 0:
                bad = True
    elif kind == "load":
        b3 = TILEIR_V1_B4_ELEM.get(b4, 0)
        t = (low >> 12) & 0xF
        bad = (b5l != 0 or reg >= n_vreg or t not in (8, 9)
               or low != ((b3 << 24) | 0x100000 | (t << 12)))
    elif kind == "store":
        b3 = TILEIR_V1_B4_ELEM.get(b4, 0)
        bad = (b5l != 0 or reg >= n_vreg
               or low != ((b3 << 24) | 0x100000))
    elif kind == "cvt758":
        bad = (b5l != 0xF or reg >= n_vreg or low != (0x100 | reg))
    elif kind == "cvt744":
        bad = (b5l != 0xF or reg >= n_vreg or low != (0x100 | reg))
    elif kind == "sync":
        bad = word not in TILEIR_V1_SYNC_WORDS
    if bad:
        report.hard("TEMPLATE_BODY",
                    "kernel %s: body idx %d invalid/unverified %s encoding (%s; "
                    "expected %s form, vreg<%d)" % (kernel, idx, kind, _fmt_word(word),
                                                    kind, n_vreg),
                    kernel=kernel)
        return None
    return f


def _tileir_v1_check_body(kernel: str, body: Sequence[int], report: Report,
                          n_vreg: int = 16) -> None:
    """Structural grammar + sync/dataflow checks for the v1 pointwise body."""
    n = len(body)
    if n < 8:
        report.hard("TEMPLATE_BODY",
                    "kernel %s: body too short (%d words; need head, offsets, "
                    "expression and epilogue)" % (kernel, n), kernel=kernel)
        return
    if tuple(body[:2]) != TILEIR_V1_HEAD:
        report.hard("TEMPLATE_BODY",
                    "kernel %s: body head != [movi_v(1,0), RAMP_WORD]"
                    % kernel, kernel=kernel)
    # Scan every body word for unverified opcodes / control flow up front.
    for i, w in enumerate(body):
        f = _decode_word(w)
        op = f["op"]
        if op in TILEIR_V1_CTRL_OPS:
            report.hard("TEMPLATE_CONTROL",
                        "kernel %s: control-flow op %#x inside body idx %d "
                        "(TileIR v1 pointwise body must have no branches/loops)"
                        % (kernel, op, i), kernel=kernel)
        elif op not in TILEIR_V1_BODY_OPS:
            report.hard("TEMPLATE_OP",
                        "kernel %s: unverified/unknown opcode in body idx %d (%s)"
                        % (kernel, i, _fmt_word(w)), kernel=kernel)

    expr_start, cfg = _tileir_v1_check_offsets(kernel, body, report)

    # Locate and validate the exact epilogue tail.  The optional f32->f16 CVT
    # (0x744) is always followed by two canonical syncs, so tail_start=n-8.
    if n < 6:
        return
    tail_start = n - 6
    has_744 = False
    if n >= 8 and body[n - 8] == TILEIR_V1_CVT_744:
        has_744 = True
        tail_start = n - 8
    final_a20 = body[n - 3]
    fa20 = _decode_word(final_a20)
    out_b4: Optional[int] = None
    if fa20["op"] == 0xA20 and fa20["b4"] in TILEIR_V1_B4_ELEM:
        out_b4 = fa20["b4"]
        expected_tail = _tileir_v1_epilogue_tail(out_b4)
        if list(body[n - 6:]) != expected_tail:
            diffs = [j for j in range(6)
                     if body[n - 6 + j] != expected_tail[j]]
            report.hard("TEMPLATE_SYNC",
                        "kernel %s: epilogue tail mismatch at tail offsets %s "
                        "(expected sync_canon,movi_v(11,0),add0,a20,SYNC7,SYNC3)"
                        % (kernel, diffs), kernel=kernel)
        if has_744:
            if body[n - 7] != TILEIR_V1_SYNC_CANON or body[n - 6] != TILEIR_V1_SYNC_CANON:
                report.hard("TEMPLATE_SYNC",
                            "kernel %s: 744 f32->f16 CVT must be followed by two "
                            "canonical syncs before movi_v(11,0)" % kernel,
                            kernel=kernel)
        # Any other 744 or any extra A20 in the expression region is illegal.
    else:
        report.hard("TEMPLATE_BODY",
                    "kernel %s: final body word group does not contain the "
                    "expected a20 TMA store at tail idx -3 (got %s)"
                    % (kernel, _fmt_word(final_a20)), kernel=kernel)
        return
    # Reject stray CVT 744 elsewhere, and stray A20 before the epilogue.
    scan_end = tail_start
    for i in range(max(expr_start or 0, 0), max(scan_end, 0)):
        if body[i] == TILEIR_V1_CVT_744:
            report.hard("TEMPLATE_BODY",
                        "kernel %s: unexpected 744 CVT in expression at idx %d"
                        % (kernel, i), kernel=kernel)
        ff = _decode_word(body[i])
        if ff["op"] == 0xA20:
            report.hard("TEMPLATE_BODY",
                        "kernel %s: unexpected a20 store in expression at idx %d"
                        % (kernel, i), kernel=kernel)
    if expr_start is None or cfg is None:
        return
    # ``tail_start`` points at the first fixed epilogue word: the optional
    # 744 CVT when present (preceded by the final expression/ALU word), or
    # the always-present canonical sync before movi_v(11,0) when absent.
    expr_end = tail_start
    if expr_end < expr_start:
        report.hard("TEMPLATE_BODY",
                    "kernel %s: no expression instructions between offsets and "
                    "epilogue" % kernel, kernel=kernel)
        return
    expr = body[expr_start:expr_end]
    uses_a, uses_b, ea, ec = cfg

    # Infer input dtype/T-values and validate TMA loads.
    in_b4s: Set[int] = set()
    t_seen: Set[int] = set()
    cvts758: List[Tuple[int, int]] = []  # (idx, b4)
    vec602_b4s: List[int] = []
    vec600_present = False
    for j, w in enumerate(expr):
        idx = expr_start + j
        kind = _tileir_v1_expr_classify(w)
        f = _tileir_v1_check_word_form(kind, w, kernel, idx, report, n_vreg)
        if kind == "unknown":
            report.hard("TEMPLATE_OP",
                        "kernel %s: unknown/unverified instruction in expression "
                        "idx %d (%s)" % (kernel, idx, _fmt_word(w)), kernel=kernel)
            if _decode_word(w)["op"] in TILEIR_V1_CTRL_OPS:
                report.hard("TEMPLATE_CONTROL",
                            "kernel %s: control-flow inside expression idx %d"
                            % (kernel, idx), kernel=kernel)
            continue
        if f is None:
            continue
        if kind == "load":
            in_b4s.add(f["b4"])
            t_seen.add((f["low"] >> 12) & 0xF)
        elif kind == "cvt758":
            cvts758.append((idx, f["b4"]))
        elif kind == "vec602":
            vec602_b4s.append(f["b4"])
        elif kind == "vec600":
            vec600_present = True
    if len(in_b4s) > 1:
        report.hard("TEMPLATE_BODY",
                    "kernel %s: loads mix input b4 values %s"
                    % (kernel, sorted(hex(x) for x in in_b4s)), kernel=kernel)
    in_b4 = next(iter(in_b4s)) if in_b4s else None
    if in_b4 is not None:
        if ea != TILEIR_V1_B4_ELEM[in_b4]:
            report.hard("TEMPLATE_BODY",
                        "kernel %s: input offset scale ea=%d does not match "
                        "load b4=%#x element size %d"
                        % (kernel, ea, in_b4, TILEIR_V1_B4_ELEM[in_b4]),
                        kernel=kernel)
    if ec != TILEIR_V1_B4_ELEM[out_b4]:
        report.hard("TEMPLATE_BODY",
                    "kernel %s: output offset scale ec=%d does not match a20 "
                    "b4=%#x element size %d"
                    % (kernel, ec, out_b4, TILEIR_V1_B4_ELEM[out_b4]),
                    kernel=kernel)
    if t_seen != (({8} if uses_a else set()) | ({9} if uses_b else set())):
        report.hard("TEMPLATE_BODY",
                    "kernel %s: offset setup uses_a=%s/uses_b=%s disagrees with "
                    "load T set %s" % (kernel, uses_a, uses_b, sorted(t_seen)),
                    kernel=kernel)
    # CVT/dtype consistency (f16/u8/i8 -> f32; f32 -> f16 epilogue).
    if has_744 and out_b4 != 0x50:
        report.hard("TEMPLATE_BODY",
                    "kernel %s: epilogue 744 f32->f16 CVT requires a20 b4=0x50 "
                    "(got %#x)" % (kernel, out_b4), kernel=kernel)
    if in_b4 == 0x00 and cvts758:
        report.hard("TEMPLATE_BODY",
                    "kernel %s: f32 input (a00 b4=0x00) cannot use 758 CVT at %s"
                    % (kernel, [i for i, _ in cvts758]), kernel=kernel)
    cvt_b4s = {b for _, b in cvts758}
    if in_b4 == 0x50 and cvt_b4s - {0x02}:
        report.hard("TEMPLATE_BODY",
                    "kernel %s: f16 input requires 758 b4=0x02 CVT (got %s)"
                    % (kernel, sorted(hex(x) for x in cvt_b4s)), kernel=kernel)
    if in_b4 == 0x30 and (cvt_b4s - {0x08, 0x09} or len(cvt_b4s) > 1):
        report.hard("TEMPLATE_BODY",
                    "kernel %s: integer input CVT must be uniformly 758 b4=08 "
                    "(u8) or 09 (i8); got %s"
                    % (kernel, sorted(hex(x) for x in cvt_b4s)), kernel=kernel)
    vec602_any = bool(vec602_b4s)
    if vec600_present:
        if vec602_any:
            report.hard("TEMPLATE_BODY",
                        "kernel %s: expression mixes f16 ALU (op 0x600) with "
                        "other vector ALU (op 0x602)" % kernel, kernel=kernel)
        if in_b4 is not None and (in_b4 != 0x50 or out_b4 != 0x50):
            report.hard("TEMPLATE_BODY",
                        "kernel %s: f16 ALU (op 0x600) requires f16 input/output "
                        "(a00/a20 b4=0x50, got %s -> %#x)"
                        % (kernel, "none" if in_b4 is None else hex(in_b4),
                           out_b4), kernel=kernel)
    # The v1 emitter converts the input only when compute dtype != input dtype:
    # f16 -> f32 needs 758 b4=02; u8/i8 -> f32 needs 758 b4=08/09 (uniform);
    # pure f16/int compute and f32 input use no 758.  A removed CVT must not
    # silently pass as a "same dtype" kernel.
    need_in_cvt = False
    if in_b4 == 0x50:
        need_in_cvt = vec602_any or has_744 or out_b4 != 0x50
        if need_in_cvt and not cvts758:
            report.hard("TEMPLATE_BODY",
                        "kernel %s: f16 input with f32 compute/output requires "
                        "758 b4=0x02 CVT after sync4" % kernel, kernel=kernel)
        if not need_in_cvt and cvts758:
            report.hard("TEMPLATE_BODY",
                        "kernel %s: f16 compute without an f32 path must not "
                        "emit 758 CVT" % kernel, kernel=kernel)
    elif in_b4 == 0x30:
        need_in_cvt = (out_b4 != 0x30 or has_744
                       or any(b in (0x00, 0x01) for b in vec602_b4s)
                       or bool(cvts758))
        if need_in_cvt and not cvts758:
            report.hard("TEMPLATE_BODY",
                        "kernel %s: integer input with f32 compute/output "
                        "requires 758 b4=08/09 CVT after sync4" % kernel,
                        kernel=kernel)
    # f32 (or any non-f16 path) written to an f16 output needs the trailing
    # 744 f32->f16 CVT, except a pure f16 compute kernel.
    if out_b4 == 0x50:
        needs_744 = (in_b4 is None or in_b4 != 0x50 or vec602_any
                     or bool(cvts758))
        if needs_744 and not has_744:
            report.hard("TEMPLATE_BODY",
                        "kernel %s: a20 b4=0x50 with f32/non-f16 compute "
                        "requires tail 744 b4=0x0c CVT" % kernel, kernel=kernel)
    if has_744 and any(_decode_word(w)["op"] == 0x600 for w in expr):
        report.hard("TEMPLATE_BODY",
                    "kernel %s: epilogue f32->f16 744 CVT conflicts with f16 "
                    "(op 0x600) expression ALU" % kernel, kernel=kernel)

    # Sync protocol / dataflow: an a00 load group must be followed by sync4
    # before any ALU consumes a loaded register; CVTs immediately follow sync4
    # and must be followed by a canonical sync; at expression end no load may
    # remain pending and no CVT may await its canonical sync.
    pending: List[int] = []
    flushed: List[int] = []
    converted: Set[int] = set()
    awaiting_cvt = False
    awaiting_sync_after_cvt = False
    for j, w in enumerate(expr):
        idx = expr_start + j
        kind = _tileir_v1_expr_classify(w)
        f = _decode_word(w)
        if kind == "sync":
            if w == TILEIR_V1_SYNC4:
                if awaiting_sync_after_cvt:
                    report.hard("TEMPLATE_SYNC",
                                "kernel %s: sync4 at body idx %d while a canonical "
                                "sync is required after CVT" % (kernel, idx),
                                kernel=kernel)
                elif not pending:
                    report.hard("TEMPLATE_SYNC",
                                "kernel %s: sync4 at body idx %d with no pending "
                                "a00 load group" % (kernel, idx), kernel=kernel)
                flushed = list(pending)
                pending = []
                converted = set()
                awaiting_cvt = True
                awaiting_sync_after_cvt = False
            elif w == TILEIR_V1_SYNC_CANON:
                if not awaiting_sync_after_cvt:
                    report.hard("TEMPLATE_SYNC",
                                "kernel %s: canonical sync at body idx %d has no "
                                "preceding CVT flush to terminate" % (kernel, idx),
                                kernel=kernel)
                if need_in_cvt and flushed and converted != set(flushed):
                    report.hard("TEMPLATE_SYNC",
                                "kernel %s: flushed load vregs %s lack required "
                                "758 CVT before canonical sync at body idx %d "
                                "(converted=%s)"
                                % (kernel, sorted(flushed), idx,
                                   sorted(converted)), kernel=kernel)
                awaiting_sync_after_cvt = False
                awaiting_cvt = False
                flushed = []
                converted = set()
            else:
                report.hard("TEMPLATE_SYNC",
                            "kernel %s: sync7/sync3 at body idx %d is only allowed "
                            "in the epilogue tail" % (kernel, idx), kernel=kernel)
            continue
        if awaiting_sync_after_cvt and kind != "cvt758":
            report.hard("TEMPLATE_SYNC",
                        "kernel %s: body idx %d follows CVT without the required "
                        "canonical sync (d60/01 b5l=1)" % (kernel, idx),
                        kernel=kernel)
            awaiting_sync_after_cvt = False
        if kind == "cvt758":
            if not awaiting_cvt or not flushed:
                report.hard("TEMPLATE_SYNC",
                            "kernel %s: 758 CVT at body idx %d must immediately "
                            "follow sync4 over a pending load group" % (kernel, idx),
                            kernel=kernel)
            elif f["reg"] not in flushed:
                report.hard("TEMPLATE_SYNC",
                            "kernel %s: 758 CVT at body idx %d targets v%u which is "
                            "not in the flushed load group %s"
                            % (kernel, idx, f["reg"], flushed), kernel=kernel)
            awaiting_sync_after_cvt = True
            awaiting_cvt = True
            converted.add(f["reg"])
            continue
        if awaiting_cvt and kind != "cvt758":
            if need_in_cvt and flushed and converted != set(flushed):
                report.hard("TEMPLATE_SYNC",
                            "kernel %s: flushed load vregs %s lack required "
                            "758 CVT before body idx %d (converted=%s)"
                            % (kernel, sorted(flushed), idx,
                               sorted(converted)), kernel=kernel)
            awaiting_cvt = False
            flushed = []
            converted = set()
        if kind == "load":
            pending.append(f["reg"])
        elif kind in ("vec602", "vec600", "movi_v"):
            if kind == "movi_v":
                dst = f["reg"]
                if dst in pending:
                    report.hard("TEMPLATE_SYNC",
                                "kernel %s: movi_v writes pending-loaded v%u at "
                                "body idx %d before sync4" % (kernel, dst, idx),
                                kernel=kernel)
            else:
                a = f["low"] & 0xF
                b = (f["low"] >> 12) & 0xF
                dst = f["reg"]
                hit = sorted({r for r in (a, b, dst) if r in pending})
                if hit:
                    report.hard("TEMPLATE_SYNC",
                                "kernel %s: ALU at body idx %d touches pending-"
                                "loaded vreg %s before sync4" % (kernel, idx, hit),
                                kernel=kernel)
        elif kind == "cvt744":
            report.hard("TEMPLATE_BODY",
                        "kernel %s: 744 CVT not allowed in expression at idx %d"
                        % (kernel, idx), kernel=kernel)
    if pending:
        report.hard("TEMPLATE_SYNC",
                    "kernel %s: a00 load(s) %s never flushed by sync4/CVT before "
                    "epilogue" % (kernel, pending), kernel=kernel)
    if (awaiting_cvt and need_in_cvt and flushed
            and converted != set(flushed)):
        report.hard("TEMPLATE_SYNC",
                    "kernel %s: flushed load vregs %s lack required 758 CVT "
                    "before epilogue (converted=%s)"
                    % (kernel, sorted(flushed), sorted(converted)), kernel=kernel)
    if awaiting_sync_after_cvt:
        report.hard("TEMPLATE_SYNC",
                    "kernel %s: CVT flush not terminated by canonical sync before "
                    "epilogue" % kernel, kernel=kernel)


def _tileir_v1_check_kernel(kernel: str, words: Sequence[int],
                            raw: Optional[Dict[str, Any]],
                            report: Report, require_meta: bool = True) -> None:
    """Run exact metadata + layout/control/body checks for one kernel."""
    if require_meta:
        if raw is None:
            report.hard("TEMPLATE_META",
                        "kernel %s: missing kernel metadata sections for TileIR v1"
                        % kernel, kernel=kernel)
        else:
            for key, expected, label in (
                    ("abi", TILEIR_V1_ABI, ".k_abi"),
                    ("info", TILEIR_V1_INFO, ".k_info"),
                    ("arg", TILEIR_V1_ARG, ".k_arg")):
                got = raw.get(key) or b""
                if bytes(got) != expected:
                    report.hard("TEMPLATE_META",
                                "kernel %s: %s mismatch (expected %s, got %s)"
                                % (kernel, label, expected.hex(),
                                   bytes(got).hex() or "<missing>"),
                                kernel=kernel)
    ws = [int(w) & 0xFFFFFFFFFFFFFFFF for w in words]
    ps, suf, mode = _tileir_v1_check_layout(kernel, ws, report)
    _tileir_v1_check_control(kernel, ws, ps, suf, report)
    if ps is None or suf is None or mode == "broken":
        return
    body_start = ps + 55
    if suf < body_start:
        return
    body = ws[body_start:suf]
    n_vreg = 16
    # ABI has been checked exact above; in template-word mode derive vreg
    # from metadata if supplied, otherwise keep the documented 16.
    if raw is not None and bytes(raw.get("abi") or b"") == TILEIR_V1_ABI:
        n_vreg = 16
    _tileir_v1_check_body(kernel, body, report, n_vreg=n_vreg)


def validate_template_policy_elf(path: str, strict: bool = True,
                                 waiver: bool = True,
                                 contract: Optional[str] = None,
                                 kernel: Optional[str] = None) -> Report:
    """Alias for the opt-in TileIR structural policy over an ELF."""
    if contract not in (None, "tileir_pointwise_v1"):
        rep = Report(path, "template", strict)
        rep.hard("TEMPLATE_CONTRACT_UNKNOWN",
                 "unknown template-policy contract %r (known: tileir_pointwise_v1)"
                 % (contract,))
        return rep
    if kernel is not None:
        rep = Report(path, "template", strict)
        rep.hard("TEMPLATE_NAME",
                 "per-kernel filtering is not supported by "
                 "validate_template_policy_elf(kernel=%r); the whole ELF is "
                 "validated" % (kernel,), kernel=kernel)
        return rep
    rep = validate_elf(path, strict=strict, waiver=waiver, template_policy=True)
    rep.kind = "template"
    return rep


def _tp_check_vector_regs(words: Sequence[int], n_vreg: Optional[int],
                          report: Report, kernel: str, label: str) -> None:
    if n_vreg is None:
        return
    if n_vreg <= 0:
        report.add("ERROR", "TEMPLATE_REG",
                   "kernel %s (%s): ABI declares vreg=%d (invalid)"
                   % (kernel, label, n_vreg), kernel=kernel)
        return
    for i, w in enumerate(words):
        f = _decode_word(w)
        op, b4, reg = f["op"], f["b4"], f["reg"]
        is_vec = False
        if op in (0x700, 0x800, 0x820, 0xA00, 0xA20, 0x758, 0x744):
            is_vec = True
        elif op == 0x702 and b4 in (0x01, 0x02):
            is_vec = True
        elif op == 0x602 and b4 in TEMPLATE_602_VECTOR_B4:
            is_vec = True
        elif op == 0x600 and b4 in (0x00, 0x01, 0x02, 0x03, 0x14, 0x15):
            is_vec = True
        if is_vec and reg >= n_vreg:
            report.add("ERROR", "TEMPLATE_REG",
                       "kernel %s (%s): idx %d %s uses vector reg %d >= declared "
                       "vreg=%d" % (kernel, label, i, _fmt_word(w), reg, n_vreg),
                       kernel=kernel)


def _tp_parse_tma_meta(raws: Optional[Dict[str, Any]], report: Report,
                       kernel: str, require_meta: bool,
                       counted: bool) -> Optional[int]:
    """Check .k_abi/.k_info/.k_arg; return declared vreg for TMA or None."""
    if not require_meta:
        return None
    if raws is None:
        return None
    abi = raws.get("abi")
    info = raws.get("info")
    arg = raws.get("arg")
    if abi is None or info is None or arg is None:
        report.add("ERROR", "TEMPLATE_META",
                   "kernel %s: missing .k_abi/.k_info/.k_arg metadata "
                   "(abi=%r info=%r arg=%r)"
                   % (kernel, abi is not None, info is not None, arg is not None),
                   kernel=kernel)
        return None
    if counted:
        if (abi, info, arg) != (TEMPLATE_COUNTED_ABI, TEMPLATE_COUNTED_INFO,
                                TEMPLATE_COUNTED_ARG):
            report.add("ERROR", "TEMPLATE_META",
                       "kernel %s: counted_loop_v1 requires stock copy metadata "
                       "abi=%s info=%s arg=%s (got abi=%s info=%s arg=%s)"
                       % (kernel, TEMPLATE_COUNTED_ABI.hex(),
                          TEMPLATE_COUNTED_INFO.hex(), TEMPLATE_COUNTED_ARG.hex(),
                          abi.hex(), info.hex(), arg.hex()),
                       kernel=kernel)
        w0 = struct.unpack_from("<I", abi, 0)[0] if len(abi) >= 4 else 0
        return w0
    if (abi, info, arg) not in TEMPLATE_TMA_ALLOWED_META:
        report.add("ERROR", "TEMPLATE_META",
                   "kernel %s: tma_pointwise_v1 requires verified stock metadata "
                   "(abi/info/arg in allowed set); got abi=%s info=%s arg=%s"
                   % (kernel, abi.hex(), info.hex(), arg.hex()),
                   kernel=kernel)
    w0 = struct.unpack_from("<I", abi, 0)[0] if len(abi) >= 4 else 0
    return (w0 >> 8) & 0x1FF


def _tp_check_counted_loop(kernel: str, words: Sequence[int],
                           raws: Optional[Dict[str, Any]], report: Report,
                           require_meta: bool) -> None:
    n = len(words)
    vreg = None
    if require_meta:
        _tp_parse_tma_meta(raws, report, kernel, True, counted=True)
        vreg = 2
    if n < 32 or n % 16 != 0:
        report.add("ERROR", "TEMPLATE_LAYOUT",
                   "kernel %s: counted_loop_v1 text must be >=32 words and a "
                   "multiple of 16 words (got %d words, %d bytes)"
                   % (kernel, n, n * 8), kernel=kernel)
    if tuple(words[:15]) != TEMPLATE_COPY_PREFIX15:
        report.add("ERROR", "TEMPLATE_SKELETON",
                   "kernel %s: counted_loop_v1 prefix words[0:15] differ from the "
                   "stock verified copyKernel prologue" % kernel, kernel=kernel)
    if n < 22:
        return
    f15 = _decode_word(words[15])
    if not (f15["op"] == 0xD44 and f15["b4"] == 0x02
            and f15["reg"] == 0xF7 and f15["b5l"] == 0xF):
        report.add("ERROR", "TEMPLATE_SKELETON",
                   "kernel %s: word[15] must be d44/02 reg=0xf7 early-exit branch "
                   "to epilogue (got %s)" % (kernel, _fmt_word(words[15])),
                   kernel=kernel)
        return
    ep = 15 + _signed20(f15["low"])
    if ep < 21 or ep + 1 >= n:
        report.add("ERROR", "TEMPLATE_SKELETON",
                   "kernel %s: early-exit branch target epilogue=%d out of range"
                   % (kernel, ep), kernel=kernel)
        return
    if words[ep] != TEMPLATE_EPILOGUE_WORD:
        report.add("ERROR", "TEMPLATE_SKELETON",
                   "kernel %s: idx %d is not the stock epilogue word (%s)"
                   % (kernel, ep, _fmt_word(words[ep])), kernel=kernel)
    if words[ep + 1] != TEMPLATE_EXIT_WORD:
        report.add("ERROR", "TEMPLATE_SKELETON",
                   "kernel %s: idx %d is not EXIT (got %s)"
                   % (kernel, ep + 1, _fmt_word(words[ep + 1])), kernel=kernel)
    for j in range(ep + 2, n):
        if words[j] != TEMPLATE_NOP_WORD:
            report.add("ERROR", "TEMPLATE_LAYOUT",
                       "kernel %s: non-NOP word after EXIT at idx %d (%s)"
                       % (kernel, j, _fmt_word(words[j])), kernel=kernel)
            break
    tail_start = ep - 8
    if tail_start < 17:
        report.add("ERROR", "TEMPLATE_SKELETON",
                   "kernel %s: epilogue %d leaves no room for loop tail"
                   % (kernel, ep), kernel=kernel)
        return
    if tuple(words[tail_start:ep - 1]) != TEMPLATE_LOOP_TAIL7:
        report.add("ERROR", "TEMPLATE_SKELETON",
                   "kernel %s: loop tail words[%d:%d] differ from the verified "
                   "stock advance/loop block" % (kernel, tail_start, ep - 1),
                   kernel=kernel)
    fb = _decode_word(words[ep - 1])
    if not (fb["op"] == 0xD4C and fb["b4"] == 0x02 and fb["reg"] == 0xFA
            and fb["b5l"] == 0xF and (ep - 1 + _signed20(fb["low"])) == 17):
        report.add("ERROR", "TEMPLATE_SKELETON",
                   "kernel %s: word[%d] must be d4c/02 (s250) looping back to "
                   "body idx 17 (got %s target=%s)"
                   % (kernel, ep - 1, _fmt_word(words[ep - 1]),
                      (ep - 1 + _signed20(fb["low"])) if fb["op"] == 0xD4C else "n/a"),
                   kernel=kernel)
    body = list(words[17:tail_start])
    elem: Optional[int] = None
    f16w = _decode_word(words[16])
    if not (f16w["op"] == 0xD20 and f16w["b4"] == 0x01 and f16w["reg"] == 6
            and f16w["b5l"] == 0xF):
        report.add("ERROR", "TEMPLATE_SKELETON",
                   "kernel %s: word[16] must be movi_s(s6, stride) (got %s)"
                   % (kernel, _fmt_word(words[16])), kernel=kernel)

    def _check_vmem(widx: int, w: int, want_op: int,
                    want_low_tail: int, label: str) -> Optional[int]:
        f = _decode_word(w)
        if f["op"] != want_op or f["reg"] != 0 or f["b4"] not in TEMPLATE_B4_ELEM:
            report.add("ERROR", "TEMPLATE_BODY",
                       "kernel %s: %s at idx %d is not a verified VMEM %s form (%s)"
                       % (kernel, label, widx, label, _fmt_word(w)),
                       kernel=kernel)
            return None
        eb = TEMPLATE_B4_ELEM[f["b4"]]
        want_low = (eb << 24) | 0x0800 | want_low_tail
        if f["low"] != want_low:
            report.add("ERROR", "TEMPLATE_BODY",
                       "kernel %s: %s at idx %d low=0x%x expected 0x%x "
                       "(elem=%d, sreg=%d)" % (kernel, label, widx, f["low"],
                                               want_low, eb, want_low_tail),
                       kernel=kernel)
        return eb

    if len(body) == 3:
        elem = _check_vmem(17, body[0], 0x800, 2, "load")
        if body[1] != TEMPLATE_SYNC_CANON:
            report.add("ERROR", "TEMPLATE_SYNC",
                       "kernel %s: copy body idx 18 must be canonical sync "
                       "(0xd600010100000000), got 0x%016x"
                       % (kernel, body[1]), kernel=kernel)
        elem2 = _check_vmem(19, body[2], 0x820, 0, "store")
        if elem is not None and elem2 is not None and elem != elem2:
            report.add("ERROR", "TEMPLATE_BODY",
                       "kernel %s: load elem=%d != store elem=%d"
                       % (kernel, elem, elem2), kernel=kernel)
        if elem is None:
            elem = elem2
    elif len(body) == 5:
        if body[0] != TEMPLATE_NOP_WORD:
            report.add("ERROR", "TEMPLATE_BODY",
                       "kernel %s: fill body idx 17 must be NOP, got %s"
                       % (kernel, _fmt_word(body[0])), kernel=kernel)
        if body[1] != TEMPLATE_SYNC_CANON:
            report.add("ERROR", "TEMPLATE_SYNC",
                       "kernel %s: fill body idx 18 must be canonical sync, got "
                       "0x%016x" % (kernel, body[1]), kernel=kernel)
        fm = _decode_word(body[2])
        if not (fm["op"] == 0x702 and fm["b4"] == 0x02 and fm["reg"] == 0
                and fm["b5l"] == 0xF):
            report.add("ERROR", "TEMPLATE_BODY",
                       "kernel %s: fill body idx 19 must be movi_v(v0, imm) "
                       "(702/02), got %s" % (kernel, _fmt_word(body[2])),
                       kernel=kernel)
        if body[3] != TEMPLATE_SYNC_CANON:
            report.add("ERROR", "TEMPLATE_SYNC",
                       "kernel %s: fill body idx 20 must be canonical sync after "
                       "movi_v, got 0x%016x" % (kernel, body[3]), kernel=kernel)
        elem = _check_vmem(21, body[4], 0x820, 0, "store")
    else:
        report.add("ERROR", "TEMPLATE_BODY",
                   "kernel %s: counted_loop_v1 body must be copy (3 words: load,"
                   "sync,store) or fill (5 words: nop,sync,movi_v,sync,store); "
                   "got %d words" % (kernel, len(body)), kernel=kernel)
    if elem is not None:
        if not (f16w["op"] == 0xD20 and f16w["b4"] == 0x01
                and f16w["reg"] == 6 and f16w["low"] == elem):
            report.add("ERROR", "TEMPLATE_BODY",
                       "kernel %s: stride word[16]=0x%x must equal elem_bytes=%d "
                       "(contiguous typed copy/fill; non-contiguous stride is not "
                       "in counted_loop_v1)" % (kernel, f16w["low"], elem),
                       kernel=kernel)
    # Global sync/control restrictions (exact skeleton should already imply).
    forms = _tp_branch_forms(words)
    for i in forms["sync"]:
        if words[i] != TEMPLATE_SYNC_CANON:
            report.add("ERROR", "TEMPLATE_SYNC",
                       "kernel %s: sync at idx %d=%s is not the canonical "
                       "verified form (d60/01 reg=0 low=0 b5l=1)"
                       % (kernel, i, _fmt_word(words[i])), kernel=kernel)
    allowed_d44 = {15}
    allowed_d4c2 = {ep - 1}
    if set(forms["d44"]) != allowed_d44:
        report.add("ERROR", "TEMPLATE_CONTROL",
                   "kernel %s: counted_loop_v1 allows exactly one d44/02 at idx 15"
                   " (got %s)" % (kernel, forms["d44"]), kernel=kernel)
    if set(forms["d4c2"]) != allowed_d4c2:
        report.add("ERROR", "TEMPLATE_CONTROL",
                   "kernel %s: counted_loop_v1 allows exactly one d4c/02 at idx %d"
                   " (got %s)" % (kernel, ep - 1, forms["d4c2"]), kernel=kernel)
    for key, label in (("d54", "d54/02 unconditional"), ("d4c06", "d4c/06"),
                       ("d4404", "d44/04")):
        if forms[key]:
            report.add("ERROR", "TEMPLATE_CONTROL",
                       "kernel %s: counted_loop_v1 forbids %s (at %s)"
                       % (kernel, label, forms[key]), kernel=kernel)
    # Unknown/unverified op forms must not hide inside a counted loop template.
    for i, w in enumerate(words):
        f = _decode_word(w)
        op, b4 = f["op"], f["b4"]
        if op in (0xD40, 0xD44, 0xD4C, 0xD54, 0xD60):
            continue
        if not _b4_known(op, b4):
            report.add("ERROR", "TEMPLATE_OP",
                       "kernel %s: idx %d unknown/unverified op/b4 %s"
                       % (kernel, i, _fmt_word(w)), kernel=kernel)
    _tp_check_vector_regs(words, vreg, report, kernel, "counted_loop_v1")
    _tp_cfg_check(words, report, kernel)


def _tp_check_tma_pointwise(kernel: str, words: Sequence[int],
                           raws: Optional[Dict[str, Any]], report: Report,
                           require_meta: bool) -> None:
    n = len(words)
    vreg = None
    if require_meta:
        vreg = _tp_parse_tma_meta(raws, report, kernel, True, counted=False)
    if n < 32 or n % 16 != 0:
        report.add("ERROR", "TEMPLATE_LAYOUT",
                   "kernel %s: tma_pointwise_v1 text must be >=32 words and a "
                   "multiple of 16 words (got %d words)" % (kernel, n),
                   kernel=kernel)
    if n > 4096:
        report.add("ERROR", "TEMPLATE_LAYOUT",
                   "kernel %s: tma_pointwise_v1 text too large (%d words; max "
                   "4096)" % (kernel, n), kernel=kernel)
    forms = _tp_branch_forms(words)
    pending: List[Tuple[int, int]] = []
    waited: List[Tuple[int, int]] = []
    n_load = 0
    n_store = 0
    for i, w in enumerate(words):
        f = _decode_word(w)
        op, b4, reg, low = f["op"], f["b4"], f["reg"], f["low"]
        if op == 0xD60:
            if reg != 0 or low != 0 or (b4, f["b5l"]) not in TEMPLATE_TMA_SYNC_RECIPES:
                report.add("ERROR", "TEMPLATE_SYNC",
                           "kernel %s: idx %d sync %s is outside the TMA recipe "
                           "set (reg=0 low=0, (b4,b5l) in %s)"
                           % (kernel, i, _fmt_word(w),
                              sorted(TEMPLATE_TMA_SYNC_RECIPES)),
                           kernel=kernel)
            if (b4, f["b5l"]) == (0x01, 0x04):
                if not pending:
                    report.add("ERROR", "TEMPLATE_SYNC",
                               "kernel %s: idx %d TMA wait (sync b4=1 b5l=4) has "
                               "no pending TMA load" % (kernel, i), kernel=kernel)
                waited.extend(pending)
                pending.clear()
        elif op == 0xD44 and b4 == 0x02:
            if reg != 0xF7 or f["b5l"] != 0xF:
                report.add("ERROR", "TEMPLATE_CONTROL",
                           "kernel %s: idx %d d44/02 has non-stock fields (%s)"
                           % (kernel, i, _fmt_word(w)), kernel=kernel)
            tgt = i + _signed20(low)
            if tgt <= i or tgt >= n:
                report.add("ERROR", "TEMPLATE_CONTROL",
                           "kernel %s: idx %d d44/02 must be a forward branch "
                           "inside text (target=%d, n=%d)"
                           % (kernel, i, tgt, n), kernel=kernel)
        elif op == 0xD4C and b4 == 0x06:
            if w != 0xD4C00F0600000000:
                report.add("ERROR", "TEMPLATE_CONTROL",
                           "kernel %s: idx %d d4c/06 must be exact word "
                           "0xD4C00F0600000000 (got 0x%016x)"
                           % (kernel, i, w), kernel=kernel)
            prev = _decode_word(words[i - 1]) if i > 0 else None
            if (prev is None or prev["op"] != 0xD60 or prev["reg"] != 0
                    or prev["low"] != 0
                    or (prev["b4"], prev["b5l"]) not in TEMPLATE_TMA_SYNC7_PAIR):
                report.add("ERROR", "TEMPLATE_CONTROL",
                           "kernel %s: idx %d d4c/06 must be immediately preceded "
                           "by SYNC7 (b5l=7) or SYNC3 (b4=2,b5l=3)"
                           % (kernel, i), kernel=kernel)
        elif op == 0xD4C and b4 == 0x02:
            report.add("ERROR", "TEMPLATE_CONTROL",
                       "kernel %s: idx %d d4c/02 loop branch is forbidden in "
                       "tma_pointwise_v1 (single-tile points; use counted_loop_v1 "
                       "or host grid)" % (kernel, i), kernel=kernel)
        elif op == 0xD54 and b4 == 0x02:
            report.add("ERROR", "TEMPLATE_CONTROL",
                       "kernel %s: idx %d d54/02 unconditional jump is forbidden "
                       "in tma_pointwise_v1 (gap G-01/G-02)" % (kernel, i),
                       kernel=kernel)
        elif op == 0xD44 and b4 == 0x04:
            report.add("ERROR", "TEMPLATE_CONTROL",
                       "kernel %s: idx %d d44/04 marker is forbidden in "
                       "tma_pointwise_v1" % (kernel, i), kernel=kernel)
        elif op in (0x800, 0x820):
            report.add("ERROR", "TEMPLATE_TMA",
                       "kernel %s: idx %d generic VMEM op %s is not part of the "
                       "TMA pointwise template (use TMA a00/a20)" % (kernel, i, _fmt_word(w)),
                       kernel=kernel)
        elif op == 0xA00:
            n_load += 1
            eb = TEMPLATE_B4_ELEM.get(b4)
            if b4 not in (0x00, 0x50) or eb is None:
                report.add("ERROR", "TEMPLATE_TMA",
                           "kernel %s: idx %d TMA load b4=0x%x not in {0x00(f32),"
                           "0x50(f16)}" % (kernel, i, b4), kernel=kernel)
            elif not _tp_tma_low_ok(low, eb):
                report.add("ERROR", "TEMPLATE_TMA",
                           "kernel %s: idx %d TMA load descriptor low=0x%x does "
                           "not match verified pattern 0x%08x (elem=%d, offset "
                           "in low16)" % (kernel, i, low, (eb << 24) | 0x00100000, eb),
                           kernel=kernel)
            pending.append((i, b4))
        elif op == 0xA20:
            n_store += 1
            eb = TEMPLATE_B4_ELEM.get(b4)
            if b4 not in (0x00, 0x50) or eb is None:
                report.add("ERROR", "TEMPLATE_TMA",
                           "kernel %s: idx %d TMA store b4=0x%x not in {0x00,0x50}"
                           % (kernel, i, b4), kernel=kernel)
            elif not _tp_tma_low_ok(low, eb):
                report.add("ERROR", "TEMPLATE_TMA",
                           "kernel %s: idx %d TMA store descriptor low=0x%x does "
                           "not match verified pattern 0x%08x (elem=%d, offset "
                           "in low16)" % (kernel, i, low, (eb << 24) | 0x00100000, eb),
                           kernel=kernel)
            if not waited:
                report.add("ERROR", "TEMPLATE_TMA",
                           "kernel %s: idx %d TMA store has no waited TMA load "
                           "(missing load -> sync b4=1 b5l=4 -> compute -> store)"
                           % (kernel, i), kernel=kernel)
            elif any(lb != b4 for _, lb in waited):
                report.add("ERROR", "TEMPLATE_TMA",
                           "kernel %s: idx %d TMA store b4=0x%x does not match "
                           "waited load b4 set %s"
                           % (kernel, i, b4, sorted({lb for _, lb in waited})),
                           kernel=kernel)
            if i + 2 >= n or words[i + 1] != TEMPLATE_SYNC7_WORD \
                    or words[i + 2] != TEMPLATE_SYNC3_WORD:
                report.add("ERROR", "TEMPLATE_TMA",
                           "kernel %s: idx %d TMA store must be followed immediately "
                           "by SYNC7 (0xd600070100000000) then SYNC3 "
                           "(0xd600030200000000)" % (kernel, i), kernel=kernel)
            waited.clear()
    if n_load == 0 or n_store == 0:
        report.add("ERROR", "TEMPLATE_TMA",
                   "kernel %s: tma_pointwise_v1 requires at least one TMA load "
                   "(a00) and one TMA store (a20) (loads=%d stores=%d)"
                   % (kernel, n_load, n_store), kernel=kernel)
    if pending:
        report.add("ERROR", "TEMPLATE_TMA",
                   "kernel %s: TMA load(s) at %s were never waited with sync "
                   "(b4=1,b5l=4) before store/end"
                   % (kernel, [i for i, _ in pending]), kernel=kernel)
    if waited:
        report.add("ERROR", "TEMPLATE_TMA",
                   "kernel %s: waited TMA load(s) at %s were never consumed by a "
                   "TMA store" % (kernel, [i for i, _ in waited]), kernel=kernel)
    if len(forms["d44"]) == 0:
        report.add("ERROR", "TEMPLATE_CONTROL",
                   "kernel %s: tma_pointwise_v1 requires at least one d44/02 "
                   "forward conditional branch (stock guards)" % kernel,
                   kernel=kernel)
    if len(forms["d4c06"]) != 2:
        report.add("ERROR", "TEMPLATE_CONTROL",
                   "kernel %s: tma_pointwise_v1 expects exactly 2 d4c/06 markers "
                   "(stock skeleton; found %d at %s)"
                   % (kernel, len(forms["d4c06"]), forms["d4c06"]), kernel=kernel)
    for i, w in enumerate(words):
        f = _decode_word(w)
        op, b4 = f["op"], f["b4"]
        if op in (0xD40, 0xD44, 0xD4C, 0xD54, 0xD60):
            continue
        if not _b4_known(op, b4):
            report.add("ERROR", "TEMPLATE_OP",
                       "kernel %s: idx %d unknown/unverified op/b4 %s"
                       % (kernel, i, _fmt_word(w)), kernel=kernel)
    _tp_check_vector_regs(words, vreg, report, kernel, "tma_pointwise_v1")
    _tp_cfg_check(words, report, kernel)


def _tp_run_contract(contract: str, kernel: str, words: Sequence[int],
                     raws: Optional[Dict[str, Any]], report: Report,
                     require_meta: bool = True) -> None:
    if contract == "counted_loop_v1":
        _tp_check_counted_loop(kernel, words, raws, report, require_meta)
    elif contract == "tma_pointwise_v1":
        _tp_check_tma_pointwise(kernel, words, raws, report, require_meta)
    elif contract == "tileir_pointwise_v1":
        _tileir_v1_check_kernel(kernel, words,
                                raws if require_meta else None,
                                report, require_meta=require_meta)
    else:
        report.add("ERROR", "TEMPLATE_CONTRACT_UNKNOWN",
                   "kernel %s: unknown template contract %r (known: %s)"
                   % (kernel, contract, sorted(TEMPLATE_CONTRACTS)),
                   kernel=kernel)


def validate_template_words(words: Sequence[int], contract: str, *,
                            name: str = "kernel",
                            abi_raw: Optional[bytes] = None,
                            info_raw: Optional[bytes] = None,
                            arg_raw: Optional[bytes] = None) -> Report:
    """Validate instruction words against a safe codegen template contract.

    Host-only, no ELF/device.  ``require_meta`` is enabled when ``abi_raw`` is
    supplied; callers normally pass the kernel's .k_abi/.k_info/.k_arg bytes.
    """
    rep = Report(name, "template", True)
    if contract not in TEMPLATE_CONTRACTS:
        rep.hard("TEMPLATE_CONTRACT_UNKNOWN",
                 "unknown template contract %r (known: %s)"
                 % (contract, sorted(TEMPLATE_CONTRACTS)))
        return rep
    require_meta = abi_raw is not None or info_raw is not None or arg_raw is not None
    raws = None
    if require_meta:
        raws = {"abi": abi_raw, "info": info_raw, "arg": arg_raw}
    ws = [int(w) & 0xFFFFFFFFFFFFFFFF for w in words]
    _tp_run_contract(contract, name, ws, raws, rep, require_meta=require_meta)
    return rep


def validate_template_elf(path: str, contract: Optional[str] = None,
                          kernel: Optional[str] = None,
                          strict: bool = True, waiver: bool = True) -> Report:
    """Validate an ELF with base guard checks + a safe template contract.

    ``contract=None`` looks up the exact ELF sha256 in TEMPLATE_ELF_CONTRACTS.
    Base guard policy findings still follow strict/waiver; template structural
    violations (TEMPLATE_*) are always ERROR and never waived.
    """
    if contract == "tileir_pointwise_v1":
        base = validate_elf(path, strict=strict, waiver=waiver,
                            template_policy=True)
        base.kind = "template"
        if os.path.isfile(path):
            raws = _extract_kernel_raws(os.path.abspath(path))
            if kernel is not None and kernel not in raws:
                base.hard("TEMPLATE_NAME",
                          "kernel %r not found in ELF (have: %s)"
                          % (kernel, sorted(raws)), kernel=kernel)
            selected = ({kernel: raws[kernel]} if kernel is not None
                        and kernel in raws else raws if kernel is None else {})
            for kn in sorted(selected):
                text = (selected[kn] or {}).get("text") or b""
                if len(text) % 8:
                    continue  # policy/base layout already report the length
                count = len(text) // 8
                words = list(struct.unpack("<%dQ" % count, text)) if count else []
                if not _tileir_v1_candidate_words(words):
                    base.hard(
                        "TEMPLATE_SKELETON",
                        "kernel %s: not a TileIR v1 pointwise skeleton "
                        "(need stock 55-word prefix at presave 0/7/9 and "
                        "movi_v(1,0)+RAMP body head)" % kn, kernel=kn)
        return base
    base = validate_elf(path, strict=strict, waiver=waiver)
    base.kind = "template"
    if not os.path.isfile(path):
        return base
    sha = base.sha256 or ""
    if contract is None:
        contract = TEMPLATE_ELF_CONTRACTS.get(sha)
        if contract is None:
            base.hard("TEMPLATE_SHA_UNKNOWN",
                      "no registered template contract for sha256=%s; pass "
                      "contract explicitly (registered shas: %s)"
                      % (sha or "?", ", ".join(sorted(TEMPLATE_ELF_CONTRACTS))))
            return base
    if contract not in TEMPLATE_CONTRACTS:
        base.hard("TEMPLATE_CONTRACT_UNKNOWN",
                  "unknown template contract %r (known: %s)"
                  % (contract, sorted(TEMPLATE_CONTRACTS)))
        return base
    abs_path = os.path.abspath(path)
    raws = _extract_kernel_raws(abs_path)
    if kernel is not None:
        if kernel not in raws:
            base.hard("TEMPLATE_NAME",
                      "kernel %r not found in ELF (have: %s)"
                      % (kernel, sorted(raws)), kernel=kernel)
            return base
        selected = {kernel: raws[kernel]}
    else:
        selected = raws
    if not selected:
        base.hard("TEMPLATE_LAYOUT", "ELF contains no kernel text to validate")
        return base
    for kn in sorted(selected):
        raw = selected[kn] or {}
        text = raw.get("text") or b""
        if len(text) % 8 != 0:
            base.hard("TEMPLATE_LAYOUT",
                      "kernel %s: text length %d is not a multiple of 8 bytes"
                      % (kn, len(text)), kernel=kn)
            continue
        count = len(text) // 8
        words = list(struct.unpack("<%dQ" % count, text)) if count else []
        _tp_run_contract(contract, kn, words, raw, base, require_meta=True)
    return base


# ---------------------------------------------------------------------------
# Plan parsing helpers (C++ runner semantics, tools/npu/src/xmnpu_kgraph_run.cpp)
# ---------------------------------------------------------------------------

def _parse_u64_cpp(s: str) -> Optional[int]:
    """Mimic strtoull(s, &end, 0) with *end==0 and errno==0 (no negation)."""
    if not s:
        return None
    t = s
    base = 10
    if t.startswith("+"):
        t = t[1:]
    if not t:
        return None
    if t[0] == "-":
        return None
    if len(t) >= 2 and t[0] == "0" and t[1] in "xX":
        base = 16
        t = t[2:]
        if not t:
            return None
    elif len(t) > 1 and t[0] == "0":
        base = 8
        t = t[1:]
        if not all(c in "01234567" for c in t):
            return None
        v = int(t, 8)
        return v if v <= 0xFFFFFFFFFFFFFFFF else None
    digits = "0123456789abcdefABCDEF" if base == 16 else "0123456789"
    if not t or not all(c in digits for c in t):
        return None
    v = int(t, base)
    return v if v <= 0xFFFFFFFFFFFFFFFF else None


def _parse_hex_info(s: str) -> Optional[Tuple[int, bool]]:
    """Mimic runner parse_hex: optional 0x prefix, odd -> left-pad 0.

    Returns (byte_len, was_odd_nibble) or None on a bad hex digit.
    Does not allocate the decoded bytes (only validity + length matter).
    """
    h = s
    if len(h) >= 2 and h[0] == "0" and h[1] in "xX":
        h = h[2:]
    was_odd = (len(h) % 2) == 1
    if was_odd:
        h = "0" + h
    for c in h:
        if c not in "0123456789abcdefABCDEF":
            return None
    return (len(h) // 2, was_odd)


@dataclass
class PlanArg:
    spec: str
    prefix: str = ""
    ok: bool = False
    hard_error: Optional[Tuple[str, str]] = None
    issues: List[Tuple[str, str, str]] = field(default_factory=list)
    # (code, message, key) policy issues collected at parse time
    size: int = 0
    ptype: int = 0
    kind: int = -1           # loader xparam kind: 0..7
    name: str = ""           # buffer name for ptr/va/va5/tma
    buf_size: Optional[int] = None
    raw_odd: bool = False
    tma: Optional[Dict[str, Any]] = None


_ARG_PARSE_CACHE: Dict[str, PlanArg] = {}


def _parse_arg_spec(spec: str) -> PlanArg:
    cached = _ARG_PARSE_CACHE.get(spec)
    if cached is not None:
        return cached
    pa = PlanArg(spec=spec)
    parts = spec.split(":")
    pa.prefix = parts[0] if parts else ""
    pre = pa.prefix

    def fail(code: str, msg: str) -> PlanArg:
        pa.ok = False
        pa.hard_error = (code, msg)
        _ARG_PARSE_CACHE[spec] = pa
        return pa

    if pre in ("u32", "u64"):
        if len(parts) < 2:
            return fail("PLAN_PARSE", "%s argument missing value" % pre)
        if len(parts) > 2:
            pa.issues.append(("PLAN_ARG_EXTRA",
                              "%s argument has extra fields: %r" % (pre, spec),
                              ("plan_arg_extra", pre)))
        v = _parse_u64_cpp(parts[1])
        if v is None:
            return fail("PLAN_PARSE", "bad %s value %r" % (pre, parts[1]))
        pa.ok = True
        pa.kind = 1 if pre == "u32" else 2
        pa.size = 4 if pre == "u32" else 8
        pa.ptype = 0
        if pre == "u32" and v > 0xFFFFFFFF:
            pa.issues.append(("PLAN_U32_OVERFLOW",
                              "u32 argument %r > 0xffffffff and is truncated by "
                              "the runner" % parts[1], ("u32_overflow",)))
        return _ARG_PARSE_CACHE.setdefault(spec, pa)

    if pre == "ptr":
        if len(parts) < 2 or parts[1] == "":
            return fail("PLAN_PARSE", "ptr argument missing buffer name")
        pa.name = parts[1]
        has_size = len(parts) >= 3 and parts[2] != ""
        if len(parts) > 4:
            pa.issues.append(("PLAN_ARG_EXTRA",
                              "ptr argument has extra fields: %r" % spec,
                              ("plan_arg_extra", "ptr")))
        if not has_size:
            pa.kind = 0
            pa.size = 8
            pa.ptype = 0
            if len(parts) >= 3 and parts[2] == "" and len(parts) > 3:
                pa.issues.append(("PLAN_ARG_EXTRA",
                                  "ptr argument has empty size token plus extras: %r"
                                  % spec, ("plan_arg_extra", "ptr")))
        else:
            v = _parse_u64_cpp(parts[2])
            if v is None:
                return fail("PLAN_PARSE", "bad ptr size %r" % parts[2])
            pa.kind = 5
            pa.size = 8               # xparam size is always pointer=8
            pa.ptype = 0
            pa.buf_size = v
            if len(parts) >= 4 and parts[3] != "":
                if parts[3] not in INIT_TOKENS:
                    return fail("PLAN_PARSE", "bad ptr init token %r" % parts[3])
            if v > 0xFFFFFFFF:
                pa.issues.append(("PLAN_U32_OVERFLOW",
                                  "ptr size %r > 0xffffffff" % parts[2],
                                  ("ptr_size_overflow",)))
        pa.ok = True
        return _ARG_PARSE_CACHE.setdefault(spec, pa)

    if pre == "va":
        if len(parts) < 2 or parts[1] == "":
            return fail("PLAN_PARSE", "va argument missing buffer name")
        if len(parts) > 2:
            pa.issues.append(("PLAN_ARG_EXTRA",
                              "va argument has extra fields: %r" % spec,
                              ("plan_arg_extra", "va")))
        pa.ok = True
        pa.kind = 3
        pa.size = 8
        pa.ptype = 0
        pa.name = parts[1]
        return _ARG_PARSE_CACHE.setdefault(spec, pa)

    if pre == "raw":
        if len(parts) < 2:
            return fail("PLAN_PARSE", "raw argument missing hex payload")
        if len(parts) > 3:
            pa.issues.append(("PLAN_ARG_EXTRA",
                              "raw argument has extra fields: %r" % spec,
                              ("plan_arg_extra", "raw")))
        hi = _parse_hex_info(parts[1])
        if hi is None:
            return fail("PLAN_PARSE", "bad hex digit in raw payload %r" % parts[1])
        nbytes, odd = hi
        pa.raw_odd = odd
        if odd:
            pa.issues.append(("PLAN_HEX_ODD",
                              "raw hex string has odd nibble count (runner left-"
                              "pads a 0 nibble): %r" % parts[1],
                              ("hex_odd", "raw")))
        pa.ok = True
        pa.kind = 4
        pa.size = nbytes
        ptype = 1 if nbytes > 8 else 0
        if len(parts) >= 3:
            v = _parse_u64_cpp(parts[2])
            if v is None:
                return fail("PLAN_PARSE", "bad raw type %r" % parts[2])
            if v > 0xFFFFFFFF:
                pa.issues.append(("PLAN_U32_OVERFLOW",
                                  "raw type %r > 0xffffffff" % parts[2],
                                  ("raw_type_overflow",)))
            ptype = v & 0xFFFFFFFF
        pa.ptype = ptype
        return _ARG_PARSE_CACHE.setdefault(spec, pa)

    if pre == "va5":
        if len(parts) < 3:
            return fail("PLAN_PARSE", "va5 argument needs hex:buffer")
        if len(parts) > 4:
            pa.issues.append(("PLAN_ARG_EXTRA",
                              "va5 argument has extra fields: %r" % spec,
                              ("plan_arg_extra", "va5")))
        hi = _parse_hex_info(parts[1])
        if hi is None:
            return fail("PLAN_PARSE", "bad hex digit in va5 payload %r" % parts[1])
        nbytes, odd = hi
        if odd:
            pa.issues.append(("PLAN_HEX_ODD",
                              "va5 hex string has odd nibble count: %r" % parts[1],
                              ("hex_odd", "va5")))
        if nbytes < 26:
            return fail("PLAN_PARSE",
                        "va5 payload is %d bytes (<26 required by runner)" % nbytes)
        if parts[2] == "":
            return fail("PLAN_PARSE", "va5 argument missing buffer name")
        pa.name = parts[2]
        pa.ok = True
        pa.kind = 7
        pa.size = nbytes
        pa.ptype = 1
        if len(parts) >= 4:
            v = _parse_u64_cpp(parts[3])
            if v is None:
                return fail("PLAN_PARSE", "bad va5 type %r" % parts[3])
            if v > 0xFFFFFFFF:
                pa.issues.append(("PLAN_U32_OVERFLOW",
                                  "va5 type %r > 0xffffffff" % parts[3],
                                  ("va5_type_overflow",)))
            pa.ptype = v & 0xFFFFFFFF
        return _ARG_PARSE_CACHE.setdefault(spec, pa)

    if pre == "tma":
        if len(parts) not in (5, 7):
            return fail("PLAN_PARSE",
                        "tma argument must have 5 (WxR form) or 7 fields, got %d: %r"
                        % (len(parts), spec))
        if parts[1] == "":
            return fail("PLAN_PARSE", "tma argument missing buffer name")
        pa.name = parts[1]
        fmt = _parse_u64_cpp(parts[2])
        gid = _parse_u64_cpp(parts[3])
        if fmt is None or gid is None:
            return fail("PLAN_PARSE", "bad tma fmt/gid in %r" % spec)
        if fmt > 0xFFFFFFFF:
            pa.issues.append(("PLAN_U32_OVERFLOW", "tma fmt %r > 0xffffffff" % parts[2],
                              ("tma_fmt_overflow",)))
        if gid > 0xFFFFFFFF:
            pa.issues.append(("PLAN_U32_OVERFLOW", "tma gid %r > 0xffffffff" % parts[3],
                              ("tma_gid_overflow",)))
        fmt &= 0xFFFFFFFF
        gid &= 0xFFFFFFFF
        if fmt not in TMA_KNOWN_FMT:
            pa.issues.append(("PLAN_TMA_FMT_UNVERIFIED",
                              "tma fmt=%d not in verified {1,2,3} (gaps G-10)" % fmt,
                              ("tma_fmt", fmt)))
        if gid > TMA_MAX_GID:
            pa.issues.append(("PLAN_TMA_GID_RANGE",
                              "tma gid=%d > 0xffff (descriptor gid is 16-bit; gaps G-10)"
                              % gid, ("tma_gid",)))
        p1: List[int]
        p2: List[int]
        p3: List[int]
        if len(parts) == 5:
            pa.issues.append(("PLAN_TMA_WXR_UNVERIFIED",
                              "tma 5-field WxR shorthand is unverified and occurs "
                              "0 times in the baseline corpus (gaps G-10)",
                              ("tma_wxr",)))
            wr = parts[4]
            pos = wr.find("x")
            if pos < 0:
                pos = wr.find("X")
            if pos <= 0 or pos >= len(wr) - 1:
                return fail("PLAN_PARSE", "bad tma WxR token %r" % wr)
            wv = _parse_u64_cpp(wr[:pos])
            rv = _parse_u64_cpp(wr[pos + 1:])
            if wv is None or rv is None:
                return fail("PLAN_PARSE", "bad tma WxR numbers in %r" % wr)
            p1 = [wv, rv, 1]
            p2 = [wv, rv, 1, 1]
            p3 = [wv, rv, 1, 1]
            if rv != 1:
                pa.issues.append(("PLAN_TMA_WXR_R",
                                  "tma WxR shorthand has R=%d != 1" % rv,
                                  ("tma_wxr_r",)))
        else:
            p1 = _parse_dims_list(parts[4], 3)
            p2 = _parse_dims_list(parts[5], 4)
            p3 = _parse_dims_list(parts[6], 4)
            if p1 is None or p2 is None or p3 is None:
                return fail("PLAN_PARSE",
                            "bad tma P1/P2/P3 (need 3,4,4 comma numbers): %r" % spec)
            if p2[3] != TMA_P2_FIELD4:
                pa.issues.append(("PLAN_TMA_P2_FIELD4",
                                  "tma P2[3]=%d != %d (observed invariant; gaps G-10)"
                                  % (p2[3], TMA_P2_FIELD4), ("tma_p2_4", p2[3])))
            if p3[3] != TMA_P3_FIELD4:
                pa.issues.append(("PLAN_TMA_P3_FIELD4",
                                  "tma P3[3]=%d != %d (observed invariant; gaps G-10)"
                                  % (p3[3], TMA_P3_FIELD4), ("tma_p3_4", p3[3])))
            if p3[2] not in TMA_P3_STRIDES:
                pa.issues.append(("PLAN_TMA_P3_STRIDE",
                                  "tma P3[2]=%d not in verified {1,4} (gaps G-10)"
                                  % p3[2], ("tma_p3_2", p3[2])))
            zeros = [v for v in p1[:2] + p2[:2] + p3[:2] if v == 0]
            if zeros:
                pa.issues.append(("PLAN_TMA_ZERO_DIM",
                                  "tma P1/P2/P3 has zero W/R extent: P1=%r P2=%r P3=%r"
                                  % (p1, p2, p3), ("tma_zero",)))
        rawvals = p1 + p2 + p3
        if any(v > 0xFFFFFFFF for v in rawvals):
            pa.issues.append(("PLAN_U32_OVERFLOW",
                              "tma dimension value > 0xffffffff (truncated by runner)",
                              ("tma_dim_overflow",)))
        pa.ok = True
        pa.kind = 6
        pa.size = 64
        pa.ptype = 1
        pa.tma = {"fmt": fmt, "gid": gid, "p1": p1, "p2": p2, "p3": p3}
        return _ARG_PARSE_CACHE.setdefault(spec, pa)

    return fail("PLAN_PARSE", "unknown argument prefix %r in %r" % (pre, spec))


def _parse_dims_list(s: str, count: int) -> Optional[List[int]]:
    parts = s.split(",")
    if len(parts) != count:
        return None
    out: List[int] = []
    for p in parts:
        v = _parse_u64_cpp(p)
        if v is None:
            return None
        out.append(v)
    return out


def _parse_dims_token(s: str) -> Tuple[Optional[Tuple[int, int, int]], List[Tuple[str, str, str]]]:
    """Mimic parse_dims: defaults 1; up to 3 comma fields; empty keeps default."""
    parts = s.split(",")
    dims = [1, 1, 1]
    issues: List[Tuple[str, str, str]] = []
    if len(parts) > 3:
        issues.append(("PLAN_DIM_EXTRA",
                       "dimension list %r has %d fields (>3 ignored by runner)"
                       % (s, len(parts)), ("dim_extra",)))
    for i in range(min(3, len(parts))):
        p = parts[i]
        if p == "":
            issues.append(("PLAN_DIM_EMPTY",
                           "dimension list %r has empty field %d (runner keeps "
                           "default 1)" % (s, i), ("dim_empty",)))
            continue
        v = _parse_u64_cpp(p)
        if v is None:
            return None, issues
        if v > 0xFFFFFFFF:
            issues.append(("PLAN_DIM_OVERFLOW",
                           "dimension %r > 0xffffffff (runner casts to uint32)"
                           % p, ("dim_overflow",)))
        dims[i] = v & 0xFFFFFFFF
    return (dims[0], dims[1], dims[2]), issues


@dataclass
class PlanNode:
    line: int
    id: str
    elf: str
    kernel: str
    args: List[str]
    defs: Dict[str, Any] = field(default_factory=dict)
    deps: List[str] = field(default_factory=list)

    @property
    def block(self) -> Tuple[int, int, int]:
        return self.defs.get("block", DEFAULT_BLOCK)

    @property
    def dispatch(self) -> Tuple[int, int, int]:
        return self.defs.get("dispatch", DEFAULT_DISPATCH)

    @property
    def grid(self) -> Tuple[int, int, int]:
        return self.defs.get("grid", DEFAULT_GRID)

    @property
    def shared(self) -> int:
        return self.defs.get("shared", DEFAULT_SHARED)

    @property
    def interleave(self) -> int:
        return self.defs.get("interleave", DEFAULT_INTERLEAVE)

    @property
    def traversal(self) -> int:
        return self.defs.get("traversal", DEFAULT_TRAVERSAL)

    @property
    def subgrid(self) -> int:
        return self.defs.get("subgrid", DEFAULT_SUBGRID)

    @property
    def gridid(self) -> int:
        return self.defs.get("gridid", DEFAULT_GRIDID)


# ---------------------------------------------------------------------------
# Plan validation
# ---------------------------------------------------------------------------

def _get_artifact_index(elf_root: Optional[str]) -> Dict[str, List[str]]:
    root = os.path.abspath(elf_root) if elf_root else os.path.join(ROOT, "artifacts")
    idx = _ARTIFACT_INDEX.get(root)
    if idx is not None:
        return idx
    out: Dict[str, List[str]] = {}
    if os.path.isfile(root) and root.endswith(".elf"):
        out.setdefault(os.path.basename(root), []).append(root)
    elif os.path.isdir(root):
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames.sort()
            for fn in sorted(filenames):
                if fn.endswith(".elf"):
                    p = os.path.join(dirpath, fn)
                    out.setdefault(fn, []).append(p)
    _ARTIFACT_INDEX[root] = out
    return out


_ARTIFACT_INDEX: Dict[str, Dict[str, List[str]]] = {}
_RESOLVE_CACHE: Dict[Tuple[Any, ...], Tuple[Optional[str], Optional[str], Optional[str]]] = {}
_SHA_CACHE: Dict[Tuple[str, int, int], Optional[str]] = {}


def _cached_sha(path: str) -> Optional[str]:
    ap = os.path.abspath(path)
    try:
        st = os.stat(ap)
    except OSError:
        return None
    key = (ap, st.st_mtime_ns, st.st_size)
    if key in _SHA_CACHE:
        return _SHA_CACHE[key]
    v = _sha256_file(ap)
    _SHA_CACHE[key] = v
    return v


def _common_prefix_len(a: str, b: str) -> int:
    a = os.path.abspath(a)
    b = os.path.abspath(b)
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n


def _resolve_elf_for_node(elf_tok: str, kernel: str, plan_path: str,
                          elf_root: Optional[str],
                          report: Report,
                          elf_aliases: Optional[Dict[str, str]] = None
                          ) -> Tuple[Optional[str], Optional[str]]:
    """Return (resolved_elf_path, failure) where failure in {None,'not_found','kernel_missing'}."""
    plan_dir = os.path.dirname(os.path.abspath(plan_path))
    key = (elf_tok, kernel, os.path.abspath(plan_dir), elf_root or "",
           tuple(sorted(elf_aliases.items())) if elf_aliases else ())
    if key in _RESOLVE_CACHE:
        path, failure, _msg = _RESOLVE_CACHE[key]
        return path, failure
    direct: Optional[str] = None
    if os.path.isabs(elf_tok) and os.path.isfile(elf_tok):
        direct = elf_tok
    elif "/" in elf_tok:
        cand = os.path.join(plan_dir, elf_tok)
        if os.path.isfile(cand):
            direct = cand
        elif elf_root and os.path.isfile(os.path.join(elf_root, elf_tok)):
            direct = os.path.join(elf_root, elf_tok)
        elif os.path.isfile(elf_tok):
            direct = os.path.abspath(elf_tok)
    elif elf_root and os.path.isfile(os.path.join(elf_root, elf_tok)):
        direct = os.path.join(elf_root, elf_tok)
    idx = _get_artifact_index(elf_root)
    cands: List[str] = []
    if elf_aliases:
        alias_target = elf_aliases.get(elf_tok) or elf_aliases.get(
            os.path.basename(elf_tok))
        if alias_target:
            ap = alias_target if os.path.isabs(alias_target) else os.path.join(
                ROOT, alias_target)
            ap = os.path.abspath(ap)
            if os.path.isfile(ap) and not (direct and os.path.abspath(direct) == ap):
                cands.append(ap)
    if direct:
        cands.append(direct)
    for p in idx.get(os.path.basename(elf_tok), []):
        if direct and os.path.abspath(p) == os.path.abspath(direct):
            continue
        cands.append(p)
    if not cands:
        _RESOLVE_CACHE[key] = (None, "not_found", "ELF not found in index")
        return None, "not_found"
    with_kernel = [p for p in cands if kernel in _list_kernels(p)]
    if not with_kernel:
        _RESOLVE_CACHE[key] = (None, "kernel_missing",
                               "ELF(s) found but kernel %s absent" % kernel)
        return None, "kernel_missing"
    if len(with_kernel) == 1:
        _RESOLVE_CACHE[key] = (with_kernel[0], None, None)
        return with_kernel[0], None
    # Deduplicate by content; identical copies are not ambiguous.
    groups: Dict[str, List[str]] = {}
    for p in with_kernel:
        sha = _cached_sha(p) or p
        groups.setdefault(sha, []).append(p)
    if len(groups) == 1:
        pick = sorted(with_kernel)[0]
        _RESOLVE_CACHE[key] = (pick, None, None)
        return pick, None
    # Pick the copy closest (longest common path prefix) to the plan file;
    # warn only if we cannot distinguish by digest/path.
    def best(paths: List[str]) -> Tuple[int, str]:
        ps = sorted(paths, key=lambda p: (-_common_prefix_len(p, plan_path), p))
        return _common_prefix_len(ps[0], plan_path), ps[0]
    ranked = sorted((best(v) for v in groups.values()),
                    key=lambda t: (-t[0], t[1]))
    if len(ranked) > 1 and ranked[0][0] == ranked[1][0]:
        report.policy(
            "PLAN_ELF_AMBIGUOUS",
            "elf=%s kernel=%s matches %d distinct ELF digests equally close to "
            "the plan (picked %s); pin an explicit path"
            % (elf_tok, kernel, len(groups), ranked[0][1]),
            key=("ambiguous", elf_tok, kernel))
    pick = ranked[0][1]
    _RESOLVE_CACHE[key] = (pick, None, None)
    return pick, None


def _merge_elf_report(plan_report: Report, elf_report: Report, elf_path: str,
                      seen_elfs: Set[str], seen_elf_err_codes: Set[Tuple[str, str]]) -> None:
    base = os.path.basename(elf_path)
    for f in elf_report.findings:
        if f.severity == "INFO":
            continue
        if f.waived:
            plan_report.note_waiver(f.code, f.count, f.waiver or "baseline ELF",
                                    "elf " + base)
            continue
        if f.severity == "ERROR":
            key = ("elf_err", elf_path, f.code)
            if key in seen_elf_err_codes:
                continue
            seen_elf_err_codes.add(key)
            plan_report.add("ERROR", f.code,
                            "[elf %s] %s" % (base, f.message),
                            path=elf_path, kernel=f.kernel, key=key,
                            count=f.count)
        elif f.severity == "WARN":
            key = ("elf_warn", elf_path, f.code)
            plan_report.add("WARN", f.code,
                            "[elf %s] %s" % (base, f.message),
                            path=elf_path, kernel=f.kernel, key=key,
                            count=f.count)


def _vecpoint_plan_node_check(nd: PlanNode,
                              parsed: Sequence[Optional[PlanArg]],
                              bufs: Dict[str, int],
                              report: Report) -> None:
    """Task-76 fixed tile_pointwise_f32.elf plan/TMA/launch/buffer contract.

    Called only after the resolved ELF's SHA-256 matched VECPOINT_ELF_SHA256.
    Every violation is a hard (non-waivable) ERROR: this kernel is a fixed
    template whose loader/TMA layout assumptions are part of its reviewed ABI.
    """
    def fail(code: str, msg: str, key: str) -> None:
        report.hard(
            code,
            "node %s: vecpoint fixed-ELF plan contract: %s" % (nd.id, msg),
            line=nd.line, kernel=nd.kernel, key=(key, nd.id))

    if len(nd.args) != 6:
        fail("PLAN_VECPOINT_ARGS",
             "kernel %s expects exactly 6 args (3 TMA + 3 u32), got %d"
             % (nd.kernel, len(nd.args)), "args")

    tma_problems: List[str] = []
    rows_problems: List[str] = []
    rvals: List[int] = []
    if len(parsed) < 3:
        tma_problems.append("fewer than 3 TMA arguments")
    for i in range(min(3, len(parsed))):
        pa = parsed[i]
        if pa is None:
            tma_problems.append("arg[%d] failed to parse" % i)
            continue
        if pa.kind != 6 or not pa.tma:
            tma_problems.append("arg[%d] %r is not a TMA descriptor (kind=6)"
                                % (i, pa.spec))
            continue
        tm = pa.tma
        if tm.get("fmt") != 3:
            tma_problems.append("arg[%d] TMA fmt=%r != 3 (f32)"
                                % (i, tm.get("fmt")))
        if tm.get("gid") != i:
            tma_problems.append("arg[%d] TMA gid=%r != %d"
                                % (i, tm.get("gid"), i))
        p1, p2, p3 = tm.get("p1"), tm.get("p2"), tm.get("p3")
        if not (isinstance(p1, list) and len(p1) == 3
                and isinstance(p2, list) and len(p2) == 4
                and isinstance(p3, list) and len(p3) == 4):
            tma_problems.append("arg[%d] P1/P2/P3 shape malformed" % i)
            continue
        if p3 != [VECPOINT_WIDTH, 1, 1, 1]:
            tma_problems.append("arg[%d] P3=%r != [512,1,1,1]" % (i, p3))
        if p1[0] != VECPOINT_WIDTH or p1[2] != 1:
            tma_problems.append("arg[%d] P1=%r != [512,R,1]" % (i, p1))
        if p2[0] != VECPOINT_WIDTH or p2[2] != 1 or p2[3] != 1:
            tma_problems.append("arg[%d] P2=%r != [512,R,1,1]" % (i, p2))
        if p1[1] != p2[1]:
            tma_problems.append("arg[%d] P1 R=%d != P2 R=%d"
                                % (i, p1[1], p2[1]))
        rvals.extend((p1[1], p2[1]))

    if (len(parsed) >= 2 and parsed[0] is not None and parsed[1] is not None
            and parsed[0].kind == 6 and parsed[1].kind == 6
            and parsed[0].name and parsed[1].name
            and parsed[0].name != parsed[1].name):
        tma_problems.append(
            "arg[0] buffer %r != arg[1] dummy buffer %r (gid1 must reuse a)"
            % (parsed[0].name, parsed[1].name))
    if tma_problems:
        fail("PLAN_VECPOINT_TMA", "; ".join(tma_problems), "tma")

    rows: Optional[int] = None
    rows_valid = False
    if rvals:
        uniq = sorted(set(rvals))
        if len(uniq) != 1:
            rows_problems.append("TMA descriptors use inconsistent R values %r"
                                 % uniq)
        else:
            rows = uniq[0]
            if rows < 1 or rows > VECPOINT_MAX_ROWS:
                rows_problems.append("R=%d outside 1..%d"
                                     % (rows, VECPOINT_MAX_ROWS))
            else:
                rows_valid = True
    elif not tma_problems:
        rows_problems.append("no TMA R value found")
    if rows_problems:
        fail("PLAN_VECPOINT_ROWS", "; ".join(rows_problems), "rows")

    if rows_valid and rows is not None:
        need = rows * VECPOINT_WIDTH * 4
        refs: List[Tuple[str, str]] = []
        for i in range(min(3, len(parsed))):
            pa = parsed[i]
            if pa is None or pa.kind != 6 or not pa.name:
                continue
            if i == 1 and parsed[0] is not None and \
                    parsed[0].name == pa.name:
                continue
            refs.append(("arg[%d]" % i, pa.name))
        buf_problems: List[str] = []
        for label, name in refs:
            if name not in bufs:
                buf_problems.append(
                    "%s buffer %r is not declared (required %d bytes = "
                    "R*512*4)" % (label, name, need))
            elif bufs[name] < need:
                buf_problems.append(
                    "%s buffer %r size=%d < required %d (=%d*512*4)"
                    % (label, name, bufs[name], need, rows))
        if buf_problems:
            fail("PLAN_VECPOINT_BUFFER", "; ".join(buf_problems), "buffer")

    arg_problems: List[str] = []
    for i in (3, 4, 5):
        if i >= len(parsed):
            continue
        pa = parsed[i]
        if pa is None:
            continue
        if pa.kind != 1 or pa.ptype != 0 or pa.size != 4:
            arg_problems.append("arg[%d] %r is not a u32 arg "
                                "(kind=u32,size=4,ptype=0)"
                                % (i, pa.spec))
    if arg_problems:
        fail("PLAN_VECPOINT_ARGS", "; ".join(arg_problems), "args_u32")

    launch_problems: List[str] = []
    if nd.block != (VECPOINT_WIDTH, 1, 1):
        launch_problems.append("block=%s != [512,1,1]"
                               % (list(nd.block),))
    if nd.traversal != 0:
        launch_problems.append("traversal=%d != 0" % nd.traversal)
    if nd.shared != VECPOINT_SHARED:
        launch_problems.append("shared=%#x != %#x"
                               % (nd.shared, VECPOINT_SHARED))
    if rows_valid and rows is not None and nd.dispatch != (rows, 1, 1):
        launch_problems.append("dispatch=%s != [R,1,1]=[%d,1,1]"
                               % (list(nd.dispatch), rows))
    if launch_problems:
        fail("PLAN_VECPOINT_LAUNCH", "; ".join(launch_problems), "launch")


def _is_gather_tma_kernel(kernel: str) -> bool:
    """True for the stock TMA gather kernel family (gather*TmaSt)."""
    return kernel.startswith("gather") and kernel.endswith("TmaSt")


def _gather_tma_limit_reasons(kernel: str, args: Sequence[str],
                              block: Sequence[int]) -> List[str]:
    """Return fail-closed safety violations for a gather*TmaSt launch.

    task-71.  The stock gather*TmaSt kernels (gatherHalfTmaSt / gatherFloatTmaSt
    / gatherInt8TmaSt / gatherUint8TmaSt) have a runtime hard limit K<=64 and
    block={32,K,1}; K>64 fails on device (notes/xmnpu-mvs-probe.md §2.1), and
    lowering larger K to a smaller block_y still fails because the kernel has
    no K-block loop.  Reject the whole unverified envelope:

    * block threads bx*by*bz > 2048 (stock K>64 gives 32*K > 2048 threads);
    * block_y > 64;
    * either K u32 argument slot (u32 index 2 or 5 of the 8-scalar gather ABI)
      > 64;
    * fewer than 6 u32 args (cannot prove K<=64; malformed launch).
    """
    reasons: List[str] = []
    bx, by, bz = (int(block[0]), int(block[1]), int(block[2]))
    threads = bx * by * bz
    if threads > GATHER_TMA_MAX_BLOCK_THREADS:
        reasons.append("block %d*%d*%d=%d threads > %d"
                       % (bx, by, bz, threads, GATHER_TMA_MAX_BLOCK_THREADS))
    if by > GATHER_TMA_MAX_BLOCK_Y:
        reasons.append("block_y=%d > %d" % (by, GATHER_TMA_MAX_BLOCK_Y))
    u32_vals: List[int] = []
    bad_u32: List[str] = []
    for spec in args:
        if not spec.startswith("u32:"):
            continue
        parts = spec.split(":")
        if len(parts) < 2:
            bad_u32.append(spec)
            continue
        v = _parse_u64_cpp(parts[1])
        if v is None:
            bad_u32.append(spec)
        else:
            u32_vals.append(v & 0xFFFFFFFF)
    if bad_u32:
        reasons.append("cannot parse u32 args %r to prove K<=%d"
                       % (bad_u32[:3], GATHER_TMA_MAX_K))
    elif len(u32_vals) < 6:
        reasons.append("expected 8 u32 scalar args (outer,inner,K,D,inner,K,"
                       "1,1), got %d -> cannot prove K<=%d"
                       % (len(u32_vals), GATHER_TMA_MAX_K))
    else:
        for slot in GATHER_TMA_K_U32_SLOTS:
            if u32_vals[slot] > GATHER_TMA_MAX_K:
                reasons.append("u32 arg[%d] K=%d > %d"
                               % (slot, u32_vals[slot], GATHER_TMA_MAX_K))
    if reasons and not kernel:
        reasons.insert(0, "unknown kernel")
    return reasons


def validate_plan(path: str, strict: bool = True, waiver: bool = True,
                  elf_root: Optional[str] = None,
                  extra_waivers: Optional[Dict[str, str]] = None,
                  elf_aliases: Optional[Dict[str, str]] = None,
                  template_policy: bool = False) -> Report:
    """Validate one xkg/plan graph file plus referenced kernels/ELF ABIs.

    Resolves ELF tokens by path or by basename against ``elf_root`` (default:
    repository ``artifacts/`` tree), validates each referenced ELF once (using
    validate_elf with the same strict/waiver flags), validates plan syntax,
    buffers/subbuffers, node ids/deps/edges/cycles, dims/flags, TMA/TMA-buffer
    rules, parameter pairing (.k_arg vs plan args), and resource quotas.
    ``elf_aliases`` optionally maps an ELF token basename to a repository-
    relative or absolute path (e.g. convSplitHW.elf -> conv_raw image); the
    resolved file is validated like any other ELF (not waived by the alias).
    """
    t0 = time.time()
    report = Report(path, "plan", strict)
    if not os.path.isfile(path):
        report.hard("GUARD_IO_ERROR", "plan file not found: %s" % path)
        report.elapsed_s = time.time() - t0
        return report
    try:
        with open(path, "rb") as fh:
            data = fh.read()
    except OSError as exc:
        report.hard("GUARD_IO_ERROR", "cannot read plan: %s" % exc)
        report.elapsed_s = time.time() - t0
        return report
    sha = hashlib.sha256(data).hexdigest()
    report.sha256 = sha
    if waiver and sha in BASELINE_PLAN_SHA256:
        report.set_waiver_reason(
            "baseline plan sha256=%s… matches existing artifacts corpus "
            "(notes/xmnpu-guard.md §3; policy findings downgraded to waived WARN)"
            % sha[:16])
    if waiver and sha in KNOWN_NEGATIVE_PLAN_SHA256:
        report.notes.append(KNOWN_NEGATIVE_PLAN_SHA256[sha])
        report.info("PLAN_KNOWN_NEGATIVE_FIXTURE",
                    KNOWN_NEGATIVE_PLAN_SHA256[sha], key=("neg_fixture", sha))
    try:
        text = data.decode("utf-8", errors="replace")
    except Exception as exc:
        report.hard("PLAN_PARSE", "cannot decode plan text: %s" % exc)
        report.elapsed_s = time.time() - t0
        return report

    # ---- state -----------------------------------------------------------
    bufs: Dict[str, int] = {}
    nodes: List[PlanNode] = []
    edges: List[Tuple[str, str, int]] = []

    def add_hard(code: str, msg: str, line: Optional[int] = None, **kw: Any) -> None:
        report.hard(code, msg, line=line, **kw)

    # ---- parse lines -----------------------------------------------------
    for ln, rawline in enumerate(text.splitlines(), 1):
        s = rawline.split("#", 1)[0].strip()
        if not s:
            continue
        toks = s.split()
        kw = toks[0]
        if kw == "buf":
            if len(toks) < 3:
                add_hard("PLAN_PARSE", "buf requires: buf NAME SIZE [INIT]", ln)
                continue
            if len(toks) > 4:
                report.policy("PLAN_EXTRA_TOKEN",
                              "buf line has %d tokens (>4 ignored by runner): %s"
                              % (len(toks), s), line=ln, key=("extra", "buf"))
            name = toks[1]
            size = _parse_u64_cpp(toks[2])
            if size is None:
                add_hard("PLAN_PARSE", "buf size is not a valid uint64: %r" % toks[2], ln)
                continue
            init_tok = toks[3] if len(toks) > 3 else "zero"
            if init_tok not in INIT_TOKENS:
                add_hard("PLAN_PARSE", "bad buf init token %r (allowed: %s)"
                         % (init_tok, ",".join(sorted(INIT_TOKENS))), ln)
                continue
            if name in bufs:
                if size > bufs[name]:
                    add_hard("PLAN_BUF_REDECLARED",
                             "buffer %r redeclared with larger size %#x > %#x; "
                             "runner dies" % (name, size, bufs[name]), ln)
                else:
                    report.policy("PLAN_BUF_REDECLARED_SMALLER",
                                  "buffer %r redeclared with size %#x <= %#x; "
                                  "runner silently ignores redeclaration"
                                  % (name, size, bufs[name]),
                                  line=ln, key=("redecl_small", name))
            else:
                bufs[name] = size
            continue
        if kw == "subbuf":
            if len(toks) < 4:
                add_hard("PLAN_PARSE", "subbuf requires: subbuf NAME PARENT OFF [SIZE]", ln)
                continue
            if len(toks) > 5:
                report.policy("PLAN_EXTRA_TOKEN",
                              "subbuf line has %d tokens (>5 ignored by runner)"
                              % len(toks), line=ln, key=("extra", "subbuf"))
            name, parent = toks[1], toks[2]
            off = _parse_u64_cpp(toks[3])
            if off is None:
                add_hard("PLAN_PARSE", "subbuf offset invalid: %r" % toks[3], ln)
                continue
            size_v: Optional[int] = None
            if len(toks) > 4:
                size_v = _parse_u64_cpp(toks[4])
                if size_v is None:
                    add_hard("PLAN_PARSE", "subbuf size invalid: %r" % toks[4], ln)
                    continue
            if parent not in bufs:
                add_hard("PLAN_SUBBUF_PARENT",
                         "subbuf %r references parent %r that is not declared "
                         "earlier in the plan (runner dies at parse)" % (name, parent), ln)
                continue
            psize = bufs[parent]
            if name in bufs:
                add_hard("PLAN_SUBBUF_DUP",
                         "subbuf %r duplicates an existing buffer name" % name, ln)
                continue
            if off > psize:
                add_hard("PLAN_SUBBUF_RANGE",
                         "subbuf %r offset %#x > parent %r size %#x"
                         % (name, off, parent, psize), ln)
                continue
            if size_v is None:
                newsize = psize - off
            else:
                if size_v > psize - off:
                    add_hard("PLAN_SUBBUF_RANGE",
                             "subbuf %r [%#x,+%#x) exceeds parent %r size %#x"
                             % (name, off, size_v, parent, psize), ln)
                    continue
                newsize = size_v
            bufs[name] = newsize
            continue
        if kw == "node":
            if len(toks) < 4:
                add_hard("PLAN_PARSE", "node requires: node ID ELF KERNEL [ARGS...]", ln)
                continue
            nid, elf_tok, kern = toks[1], toks[2], toks[3]
            args: List[str] = []
            defs: Dict[str, Any] = {}
            deps: List[str] = []
            bad = False
            for t in toks[4:]:
                if t.startswith("arg="):
                    args.append(t[4:])
                    continue
                if "=" not in t:
                    add_hard("PLAN_PARSE",
                             "node %s: malformed token %r (expected key=value or "
                             "arg=...)" % (nid, t), ln)
                    bad = True
                    break
                k, v = t.split("=", 1)
                if k in ("dispatch", "block", "grid"):
                    dims, issues = _parse_dims_token(v)
                    for code, msg, key in issues:
                        report.policy(code, "node %s: %s" % (nid, msg),
                                      line=ln, key=key)
                    if dims is None:
                        add_hard("PLAN_PARSE",
                                 "node %s: bad %s value %r" % (nid, k, v), ln)
                        bad = True
                        break
                    if k in defs:
                        report.policy("PLAN_NODE_KEY_DUP",
                                      "node %s: duplicate key %s (last wins)" % (nid, k),
                                      line=ln, key=("key_dup", nid, k))
                    defs[k] = dims
                elif k in ("shared", "interleave", "traversal", "subgrid", "gridid"):
                    val = _parse_u64_cpp(v)
                    if val is None:
                        add_hard("PLAN_PARSE",
                                 "node %s: bad %s value %r" % (nid, k, v), ln)
                        bad = True
                        break
                    if val > 0xFFFFFFFF:
                        report.policy("PLAN_VALUE_OVERFLOW",
                                      "node %s: %s=%r > 0xffffffff (runner casts to "
                                      "uint32)" % (nid, k, v),
                                      line=ln, key=("val_overflow", k))
                        val &= 0xFFFFFFFF
                    if k in defs:
                        report.policy("PLAN_NODE_KEY_DUP",
                                      "node %s: duplicate key %s (last wins)" % (nid, k),
                                      line=ln, key=("key_dup", nid, k))
                    defs[k] = val
                elif k == "deps":
                    deps.extend([d for d in v.split(",") if d != ""] if v else [])
                    if v == "":
                        deps.append("")
                else:
                    add_hard("PLAN_PARSE",
                             "node %s: unknown node key %r (runner dies)" % (nid, k), ln)
                    bad = True
                    break
            if bad:
                continue
            nodes.append(PlanNode(line=ln, id=nid, elf=elf_tok, kernel=kern,
                                  args=args, defs=defs, deps=deps))
            continue
        if kw == "edge":
            if len(toks) < 3:
                add_hard("PLAN_PARSE", "edge requires: edge FROM TO", ln)
                continue
            if len(toks) > 3:
                report.policy("PLAN_EXTRA_TOKEN",
                              "edge line has %d tokens (>3 ignored by runner)" % len(toks),
                              line=ln, key=("extra", "edge"))
            edges.append((toks[1], toks[2], ln))
            continue
        add_hard("PLAN_PARSE", "unknown plan directive %r (runner dies)" % kw, ln)

    # ---- task-70: large-plan capacity advisory (non-blocking) -------------
    # libxnumd's single midaGraphInstantiate has an empirical size limit
    # (~7081 nodes / 1,622,452 arg-bytes observed OK; 7082 / 1,622,560 failed)
    # and xmnpu_e2e_model.py auto-adds --split-nodes 3000 --no-inspect when
    # compiled nodes > 4096.  Large plans remain legal when segmented, so this
    # is a WARN (never a hard error); it is intentionally non-waivable so a
    # baseline SHA cannot hide it.  See notes/xmnpu-fsr402-fast.md §9.1 and
    # notes/xmnpu-guard.md §9.24.1.
    if len(nodes) > PLAN_LARGE_INSTANTIATE_THRESHOLD:
        if len(nodes) > PLAN_SINGLE_INSTANTIATE_OBSERVED_MAX_NODES:
            lim = (
                "exceeds observed libxnumd single-instantiate limit "
                "(max observed OK: %d nodes / %d arg-bytes; %d nodes / "
                "1,622,560 arg-bytes failed) -> a single midaGraphInstantiate "
                "will fail" % (
                    PLAN_SINGLE_INSTANTIATE_OBSERVED_MAX_NODES,
                    PLAN_SINGLE_INSTANTIATE_OBSERVED_MAX_ARGBYTES,
                    PLAN_SINGLE_INSTANTIATE_OBSERVED_MAX_NODES + 1))
        else:
            lim = (
                "above the 4096-node auto-split threshold and near the "
                "libxnumd single-instantiate limit (observed OK: %d nodes / "
                "%d arg-bytes; %d nodes / 1,622,560 arg-bytes failed)" % (
                    PLAN_SINGLE_INSTANTIATE_OBSERVED_MAX_NODES,
                    PLAN_SINGLE_INSTANTIATE_OBSERVED_MAX_ARGBYTES,
                    PLAN_SINGLE_INSTANTIATE_OBSERVED_MAX_NODES + 1))
        report.add(
            "WARN", "PLAN_LARGE_INSTANTIATE",
            "plan has %d kernel nodes > %d: %s; runner must segment it "
            "(xmnpu_e2e_model.py adds --split-nodes 3000 --no-inspect for "
            ">4096 nodes; notes/xmnpu-fsr402-fast.md §9.1). Non-blocking "
            "advisory (only --fail-on-warn fails on WARN)."
            % (len(nodes), PLAN_LARGE_INSTANTIATE_THRESHOLD, lim),
            key=("large_plan", len(nodes)))

    # ---- duplicate node ids ---------------------------------------------
    id2idx: Dict[str, int] = {}
    for i, nd in enumerate(nodes):
        if nd.id in id2idx:
            add_hard("PLAN_DUP_NODE_ID",
                     "duplicate node id %r (line %d and line %d)"
                     % (nd.id, nodes[id2idx[nd.id]].line, nd.line), nd.line,
                     key=("dup_id", nd.id))
        else:
            id2idx[nd.id] = i

    # ---- deps ------------------------------------------------------------
    dep_edges: List[Tuple[int, int]] = []
    for i, nd in enumerate(nodes):
        for d in nd.deps:
            j = id2idx.get(d)
            if j is None:
                add_hard("PLAN_DEP",
                         "node %s: unknown dep id %r (runner dies)" % (nd.id, d),
                         nd.line, key=("dep_unknown", d))
            elif j >= i:
                add_hard("PLAN_DEP",
                         "node %s: dep %r must refer to an earlier node (dep "
                         "index %d >= node index %d; runner dies)"
                         % (nd.id, d, j, i), nd.line, key=("dep_order", nd.id, d))
            else:
                dep_edges.append((j, i))

    # ---- edges -----------------------------------------------------------
    graph_edges: List[Tuple[int, int]] = list(dep_edges)
    for a, b, ln in edges:
        ia, ib = id2idx.get(a), id2idx.get(b)
        if ia is None:
            add_hard("PLAN_EDGE", "edge from unknown node id %r" % a, ln,
                     key=("edge_unknown", a))
        if ib is None:
            add_hard("PLAN_EDGE", "edge to unknown node id %r" % b, ln,
                     key=("edge_unknown", b))
        if ia is not None and ib is not None:
            graph_edges.append((ia, ib))

    # ---- cycle detection (explicit edges + deps) -------------------------
    if nodes:
        adj: List[Set[int]] = [set() for _ in nodes]
        indeg = [0] * len(nodes)
        for a, b in graph_edges:
            if b not in adj[a]:
                adj[a].add(b)
                indeg[b] += 1
        q = [i for i, d in enumerate(indeg) if d == 0]
        seen = 0
        while q:
            i = q.pop()
            seen += 1
            for j in adj[i]:
                indeg[j] -= 1
                if indeg[j] == 0:
                    q.append(j)
        if seen < len(nodes):
            cyc_nodes = [nodes[i].id for i in range(len(nodes)) if indeg[i] > 0]
            report.policy(
                "PLAN_CYCLE",
                "graph has a dependency/edge cycle involving %d node(s): %s"
                % (len(cyc_nodes), ", ".join(cyc_nodes[:8]) +
                   (" ..." if len(cyc_nodes) > 8 else "")),
                key="cycle")
            if sha in KNOWN_NEGATIVE_PLAN_SHA256 and waiver:
                pass  # note already added; baseline waiver downgrades/special-cases

    # ---- node validation -------------------------------------------------
    seen_elfs: Set[str] = set()
    seen_elf_errs: Set[Tuple[str, str]] = set()
    for nd in nodes:
        # ---- task-71: stock gather*TmaSt thread/K hard guard ---------------
        # Runs before ELF resolution so a failing gather node cannot slip
        # through when its ELF alias is missing/waived.  K>64 is an observed
        # device failure/hang (notes/xmnpu-mvs-probe.md §2.1); the ABI is
        # fail-closed when u32 args cannot prove K<=64.
        if _is_gather_tma_kernel(nd.kernel):
            reasons = _gather_tma_limit_reasons(nd.kernel, nd.args, nd.block)
            if reasons:
                report.hard(
                    "E_GATHER_THREADS",
                    "node %s: %s launch outside verified envelope: %s "
                    "(safe: block={32,K,1} with K<=%d, <=%d threads; "
                    "notes/xmnpu-mvs-probe.md §2.1, notes/xmnpu-guard.md §9.25)"
                    % (nd.id, nd.kernel, "; ".join(reasons),
                       GATHER_TMA_MAX_K, GATHER_TMA_MAX_BLOCK_THREADS),
                    line=nd.line, kernel=nd.kernel,
                    key=("gather_threads", nd.id))

        # ---- task-57: stock convSplitHW unsafe-geometry hard guard ------
        # This runs before ELF resolution so a plan referencing the stock
        # convSplitHW kernel cannot slip through just because its ELF alias
        # is missing/waived.  Geometry comes from descriptor bytes s0/s1/s2/
        # s3 and the fifteen u32 scalars p5..p19; malformed or inconsistent
        # args are also rejected (fail closed).
        if nd.kernel == "convSplitHW":
            cg, cgerr = conv_geometry.parse_conv_split_node_args(nd.args)
            if cgerr is not None:
                report.hard(
                    "E_CONV_GEOMETRY",
                    "node %s: cannot safely reconstruct convSplitHW geometry: "
                    "%s (refusing unvalidated stock conv node)"
                    % (nd.id, cgerr),
                    line=nd.line, kernel=nd.kernel,
                    key=("conv_geom_parse", nd.id))
            else:
                assert cg is not None
                safe, reason, suggestion = conv_geometry.check_convsplit_geometry(
                    cg["dtype"], cg["H"], cg["W"], cg["C"], cg["OC"],
                    cg["KH"], cg["KW"], pad=cg["pad"], stride=cg["stride"],
                    dilation=cg.get("dilation", 1),
                    group=cg.get("group", 1))
                if not safe:
                    msg = (
                        "node %s: convSplitHW geometry safety guard: %s; "
                        "shape H=%d W=%d C=%d OC=%d K=%dx%d pad=%d stride=%d "
                        "-> OH=%d OW=%d Hp=%d Wp=%d smem p5+p6+p7=%d (0x%x, "
                        "limit 0x80000)"
                        % (nd.id, reason, cg["H"], cg["W"], cg["C"], cg["OC"],
                           cg["KH"], cg["KW"], cg["pad"], cg["stride"],
                           cg["OH"], cg["OW"], cg["Hp"], cg["Wp"],
                           cg["smem"], cg["smem"]))
                    if suggestion:
                        msg += "; suggestion: " + suggestion
                    report.hard(
                        "E_CONV_GEOMETRY", msg, line=nd.line,
                        kernel=nd.kernel, key=("conv_geom", nd.id))

        resolved, failure = _resolve_elf_for_node(
            nd.elf, nd.kernel, path, elf_root, report, elf_aliases=elf_aliases)
        if failure == "not_found":
            msg = ("node %s: ELF %r for kernel %s not found (basename lookup; "
                   "'missing' ELFs in baseline plans are waived only for baseline "
                   "plan digests)" % (nd.id, nd.elf, nd.kernel))
            report.policy("PLAN_ELF_UNRESOLVED", msg, line=nd.line,
                          key=("unresolved", nd.elf, nd.kernel))
            continue
        if failure == "kernel_missing":
            report.policy(
                "PLAN_KERNEL_MISSING",
                "node %s: kernel %r not found in any ELF named %r"
                % (nd.id, nd.kernel, nd.elf), line=nd.line,
                key=("kernel_missing", nd.elf, nd.kernel))
            continue
        assert resolved is not None
        # Validate each referenced ELF once per plan.
        if resolved not in seen_elfs:
            seen_elfs.add(resolved)
            erep = validate_elf(resolved, strict=strict, waiver=waiver,
                                template_policy=template_policy)
            _merge_elf_report(report, erep, resolved, seen_elfs, seen_elf_errs)
        kraw = _extract_kernel_raws(resolved)
        kr = kraw.get(nd.kernel)
        if kr is None:
            report.policy(
                "PLAN_KERNEL_MISSING",
                "node %s: kernel %r not present in resolved ELF %s"
                % (nd.id, nd.kernel, os.path.basename(resolved)), line=nd.line,
                key=("kernel_missing_resolved", resolved, nd.kernel))
            continue

        # ---- node attribute policy --------------------------------------
        for name, dims in (("block", nd.block), ("dispatch", nd.dispatch),
                           ("grid", nd.grid)):
            if 0 in dims:
                report.policy(
                    "PLAN_DIM_ZERO",
                    "node %s: %s=%s has a zero dimension (unverified/unsafe "
                    "launch configuration)" % (nd.id, name, list(dims)),
                    line=nd.line, key=("dim_zero", name))
        if nd.interleave != DEFAULT_INTERLEAVE:
            report.policy(
                "PLAN_INTERLEAVE_UNVERIFIED",
                "node %s: interleave=%d (only 1 observed in baseline; gaps G-11)"
                % (nd.id, nd.interleave), line=nd.line,
                key=("interleave", nd.interleave))
        if nd.traversal not in (0, 1, 2):
            report.policy(
                "PLAN_TRAVERSAL_UNVERIFIED",
                "node %s: traversal=%d outside observed {0,2} / default 1"
                % (nd.id, nd.traversal), line=nd.line,
                key=("traversal", nd.traversal))
        if nd.subgrid != 0:
            report.policy(
                "PLAN_SUBGRID_UNVERIFIED",
                "node %s: subgrid=%d (only 0 observed in baseline; gaps G-11)"
                % (nd.id, nd.subgrid), line=nd.line,
                key=("subgrid", nd.subgrid))
        if nd.gridid != 0:
            report.policy(
                "PLAN_GRIDID_UNVERIFIED",
                "node %s: gridid=%d (only 0 observed in baseline; gaps G-11)"
                % (nd.id, nd.gridid), line=nd.line,
                key=("gridid", nd.gridid))

        # ---- args: parse + buffer refs + ptype --------------------------
        parsed: List[Optional[PlanArg]] = []
        for spec in nd.args:
            pa = _parse_arg_spec(spec)
            for code, msg, key in pa.issues:
                report.policy(code, "node %s: %s" % (nd.id, msg), line=nd.line,
                              key=key)
            if pa.hard_error is not None:
                hc, hm = pa.hard_error
                add_hard(hc, "node %s: arg %r: %s" % (nd.id, spec, hm), nd.line,
                         key=("arg_parse", spec))
                parsed.append(None)
                continue
            parsed.append(pa)
            if pa.name:
                exists = pa.name in bufs
                if pa.kind in (0, 3):
                    if not exists:
                        add_hard("PLAN_NO_BUFFER",
                                 "node %s: arg %r references undeclared buffer %r "
                                 "(runner dies)" % (nd.id, spec, pa.name),
                                 nd.line, key=("no_buf", pa.name))
                else:  # kind 5/6/7 auto-creates
                    if not exists:
                        report.policy(
                            "PLAN_AUTOCREATE_BUF",
                            "node %s: arg %r references undeclared buffer %r; "
                            "runner auto-creates an implicit buffer (size/init "
                            "defaults are a hazard; gaps G-12)"
                            % (nd.id, spec, pa.name),
                            line=nd.line, key=("autocreate", pa.name))
                    elif pa.kind == 5 and pa.buf_size is not None and pa.buf_size > bufs[pa.name]:
                        report.policy(
                            "PLAN_PTR_SIZE_MISMATCH",
                            "node %s: ptr arg %r requests %#x bytes but declared "
                            "buffer %r is %#x bytes (runner ignores size; "
                            "possible overrun)" % (nd.id, spec, pa.buf_size,
                                                   pa.name, bufs[pa.name]),
                            line=nd.line, key=("ptr_size", pa.name))
            if pa.ptype == 2:
                report.hard("ABI_PARAM_TYPE2",
                            "node %s: arg %r has xparam type=2; loader "
                            "ParamsCheck rejects type 2 unconditionally"
                            % (nd.id, spec), line=nd.line,
                            key=("type2", nd.id, spec))
            elif pa.ptype not in (0, 1):
                report.policy("ABI_PARAM_TYPE_UNKNOWN",
                              "node %s: arg %r has unknown xparam type=%d "
                              "(xparam type field only 0/1 documented)"
                              % (nd.id, spec, pa.ptype),
                              line=nd.line, key=("ptype_unknown", pa.ptype))

        # ---- ABI pairing with .k_arg + resource quota -------------------
        arg_raw = kr.get("arg")
        abi_raw = kr.get("abi")
        rawlist: List[int] = []
        if arg_raw is not None:
            rawlist = [struct.unpack_from("<H", arg_raw, i * 2)[0]
                       for i in range(len(arg_raw) // 2)]
        n_expected = len(rawlist)
        n_got = len(nd.args)
        if n_got < n_expected:
            report.hard(
                "ABI_ARG_COUNT_SHORT",
                "node %s: kernel %s expects %d argument(s) per .k_arg, plan "
                "provides %d (loader reads beyond provided args)"
                % (nd.id, nd.kernel, n_expected, n_got),
                line=nd.line, kernel=nd.kernel,
                key=("arg_short", nd.id))
        elif n_got > n_expected:
            report.policy(
                "ABI_ARG_COUNT_EXTRA",
                "node %s: kernel %s expects %d argument(s), plan provides %d "
                "extras (ignored by kernel / may fault ParamsCheck; gaps G-12)"
                % (nd.id, nd.kernel, n_expected, n_got),
                line=nd.line, kernel=nd.kernel, key=("arg_extra", nd.kernel))

        for i in range(min(n_got, n_expected)):
            pa = parsed[i]
            if pa is None:
                continue
            raw = rawlist[i]
            dtype = (raw >> 8) & 0xF
            mode = raw & 0xF000
            if dtype > 3:
                continue  # ELF validation already reports hard ABI_DTYPE_UNSUPPORTED
            ptype = pa.ptype
            if dtype < 3:
                expect = (1 << dtype)
                if pa.size != expect:
                    report.hard(
                        "ABI_PARAM_SIZE",
                        "node %s arg[%d] %r: size=%d but .k_arg dtype=%d requires "
                        "%d bytes (ParamsCheck rejects launch)"
                        % (nd.id, i, pa.spec, pa.size, dtype, expect),
                        line=nd.line, kernel=nd.kernel,
                        key=("param_size", nd.id, i))
            else:  # dtype3
                if pa.size != 8 and ptype == 0:
                    report.hard(
                        "ABI_PARAM_SIZE",
                        "node %s arg[%d] %r: dtype=3 xparam size=%d,type=0; "
                        "ParamsCheck requires size==8 or type!=0"
                        % (nd.id, i, pa.spec, pa.size),
                        line=nd.line, kernel=nd.kernel,
                        key=("param_size", nd.id, i))
            if ptype == 1 and dtype != 3:
                report.policy(
                    "ABI_STRUCT_DTYPE",
                    "node %s arg[%d] %r: xparam type=1 (mem/struct) paired with "
                    ".k_arg dtype=%d; loader only treats dtype3 as struct "
                    "(size/type mismatch risk)" % (nd.id, i, pa.spec, dtype),
                    line=nd.line, kernel=nd.kernel,
                    key=("struct_dtype", nd.kernel, i))

        if abi_raw is not None and len(abi_raw) >= 12:
            w0 = struct.unpack_from("<I", abi_raw, 0)[0]
            sreg = w0 & 0xFF
            vreg = (w0 >> 8) & 0x1FF
            b = nd.block
            warps = ((b[0] * b[1] * b[2]) & 0xFFFFFFFF) >> 5
            if sreg * warps > MAX_WARPS_SREG or vreg * warps > MAX_WARPS_VREG:
                report.hard(
                    "ABI_QUOTA_EXCEEDED",
                    "node %s: resource quota exceeded unconditionally: "
                    "sreg=%d*warps=%d > %d or vreg=%d*warps=%d > %d "
                    "(block=%s; load fails)"
                    % (nd.id, sreg, warps, MAX_WARPS_SREG, vreg, warps,
                       MAX_WARPS_VREG, list(b)),
                    line=nd.line, kernel=nd.kernel,
                    key=("quota", nd.id))
            elif sreg * warps > MAX_WARPS_PU1_SREG or vreg * warps > MAX_WARPS_PU1_VREG:
                report.policy(
                    "ABI_QUOTA_PU1",
                    "node %s: exceeds PU1 quota (sreg=%d*warps=%d <= %d, "
                    "vreg=%d*warps=%d <= %d) but within general quota; depends "
                    "on device pu mode (block=%s; gaps G-13)"
                    % (nd.id, sreg, warps, MAX_WARPS_SREG, vreg, warps,
                       MAX_WARPS_VREG, list(b)),
                    line=nd.line, kernel=nd.kernel, key=("quota_pu1", nd.kernel))

        # ---- task-76: fixed task-74 vecpoint ELF plan contract -----------
        # Bind to the exact reviewed ELF digest; a tampered/copied ELF with the
        # same kernel names is rejected by validate_elf before this point.
        if (nd.kernel in VECPOINT_KERNELS
                and _cached_sha(resolved) == VECPOINT_ELF_SHA256):
            _vecpoint_plan_node_check(nd, parsed, bufs, report)

    report.elapsed_s = time.time() - t0
    return report


def _host_plan_nodes(path: str) -> Tuple[List[Dict[str, Any]],
                                         List[Dict[str, Any]]]:
    """Extract node dims for host constraints without full plan validation."""
    nodes: List[Dict[str, Any]] = []
    bad: List[Dict[str, Any]] = []
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            text = fh.read()
    except OSError as exc:
        bad.append({"line": 0, "code": "HOST_IO_ERROR",
                    "message": "cannot read plan: %s" % exc})
        return nodes, bad
    for ln, rawline in enumerate(text.splitlines(), 1):
        s = rawline.split("#", 1)[0].strip()
        if not s:
            continue
        toks = s.split()
        if toks[0] != "node":
            continue
        if len(toks) < 4:
            bad.append({"line": ln, "code": "HOST_PLAN_PARSE",
                        "message": "node line requires: node ID ELF KERNEL [ARGS...]"})
            continue
        nid, elf_tok, kern = toks[1], toks[2], toks[3]
        defs: Dict[str, Any] = {}
        args: List[str] = []
        broken = False
        for t in toks[4:]:
            if t.startswith("arg="):
                args.append(t[4:])
                continue
            if "=" not in t:
                continue
            k, v = t.split("=", 1)
            if k in ("block", "dispatch", "grid"):
                dims, _issues = _parse_dims_token(v)
                if dims is None:
                    bad.append({"line": ln, "code": "HOST_PLAN_PARSE",
                                "message": "node %s: bad %s=%r" % (nid, k, v)})
                    broken = True
                    break
                defs[k] = dims
        if broken:
            continue
        nodes.append({"line": ln, "id": nid, "elf": elf_tok,
                      "kernel": kern, "defs": defs, "args": args,
                      "block": defs.get("block", DEFAULT_BLOCK),
                      "dispatch": defs.get("dispatch", DEFAULT_DISPATCH),
                      "grid": defs.get("grid", DEFAULT_GRID)})
    return nodes, bad


def host_constraints(path: str, *, kind: Optional[str] = None,
                     elf_root: Optional[str] = None,
                     elf_aliases: Optional[Dict[str, str]] = None) -> Dict[str, Any]:
    """Host-side launch/layout constraints independent of device policy waivers.

    This is the hard-bounded companion to :func:`validate_elf` /
    :func:`validate_plan`: it never touches a device and reports only
    constraints with static loader/IB evidence (notes/xmnpu-loader.md,
    notes/xmnpu-isa-ctrl-sync.md, notes/xmnpu-guard.md §8):

    * ELF text running layout: each ``.k_text.*`` must start at a 128B-aligned
      running offset (Load rc=8 otherwise), aligned size <= 0x800000 (IB blocks
      field), non-empty kernel, and raw non-128 sizes are warnings;
     * plan node dims: block dims must fit the 12-bit packed IB word10 field
       (1..4095); dispatch/grid must be 1..0xffffffff; zero dims are errors;
       block product not divisible by 32 (loader warps=prod>>5 truncates) or
       <32 (warps=0, quota vacuous) are warnings; product > 32-bit wraps;
     * gather*TmaSt launch envelope (task-71): block threads must be <= 2048,
       block_y <= 64 and the K u32 argument slots <= 64, otherwise a hard
       HOST_GATHER_THREADS violation (same rule as E_GATHER_THREADS in
       ``validate_plan``);
     * resolved ELF/text layout and loader register quota using the node's
      block product: sreg/vreg*warps over general 8192/2048 is an error, and
      over the PU1 thresholds 4096/1024 is a warning (device pu mode unknown);
    * unresolved ELF/kernel references are left to ``validate_plan`` (not
      host-constraint errors), so plans without artifacts still give useful
      dim/layout results.

    Returns a JSON-serializable dict::

        {"tool": "xmnpu_host_constraints", "version": VERSION,
         "path": path, "kind": "elf"|"plan", "ok": bool,
         "violations": [{"line"/"kernel", "code", "message"}],
         "warnings": [...], "text_layout": {...}, "nodes": [...]}

    ``ok`` is True iff ``violations`` is empty.  No policy waivers apply.
    """
    if kind is None:
        kind = _classify_file(path)
    out: Dict[str, Any] = {
        "tool": "xmnpu_host_constraints", "version": VERSION,
        "path": path, "kind": kind, "ok": False,
        "violations": [], "warnings": [],
    }

    def vio(code: str, message: str, **kw: Any) -> None:
        d = {"severity": "ERROR", "code": code, "message": message}
        d.update(kw)
        out["violations"].append(d)

    def warn(code: str, message: str, **kw: Any) -> None:
        d = {"severity": "WARN", "code": code, "message": message}
        d.update(kw)
        out["warnings"].append(d)

    if kind == "elf":
        if not os.path.isfile(path):
            vio("HOST_IO_ERROR", "ELF file not found: %s" % path)
            return out
        try:
            with open(path, "rb") as fh:
                data = fh.read()
        except OSError as exc:
            vio("HOST_IO_ERROR", "cannot read ELF: %s" % exc)
            return out
        out["sha256"] = hashlib.sha256(data).hexdigest()
        try:
            raw = _parse_elf_raw(data, os.path.abspath(path))
        except ElfError as exc:
            vio(exc.code, "%s: %s" % (os.path.basename(path), exc.message))
            return out
        layout = _host_elf_layout(raw)
        out["text_layout"] = {"total_text": layout["total_text"],
                              "entries": layout["entries"]}
        for e in layout["errors"]:
            vio(e["code"], e["message"], kernel=e.get("kernel"))
        for w in layout["warnings"]:
            warn(w["code"], w["message"], kernel=w.get("kernel"))
        out["ok"] = not out["violations"]
        return out

    # ---- plan ----------------------------------------------------------
    nodes, bad = _host_plan_nodes(path)
    for b in bad:
        vio(b["code"], b["message"], line=b["line"])
    out["nodes"] = []
    host_elf_cache: Dict[str, Dict[str, Any]] = {}
    for nd in nodes:
        nid = nd["id"]
        b = nd["block"]
        info: Dict[str, Any] = {"id": nid, "line": nd["line"],
                                "elf": nd["elf"], "kernel": nd["kernel"],
                                "block": list(b), "dispatch": list(nd["dispatch"]),
                                "grid": list(nd["grid"])}
        for label, dims in (("block", b), ("dispatch", nd["dispatch"]),
                            ("grid", nd["grid"])):
            if any(d <= 0 for d in dims):
                vio("HOST_DIM_ZERO",
                    "node %s: %s=%s has a zero dimension"
                    % (nid, label, list(dims)), line=nd["line"], node=nid)
        if any(d > 0xFFF for d in b):
            vio("HOST_BLOCK_DIM_RANGE",
                "node %s: block=%s exceeds 12-bit packed thdblkDim field "
                "(max 4095 per dim; IB word10 packing)"
                % (nid, list(b)), line=nd["line"], node=nid)
        full_prod = b[0] * b[1] * b[2]
        prod = full_prod & 0xFFFFFFFF
        warps = prod >> 5
        info["warps"] = warps
        if full_prod < 32:
            warn("HOST_BLOCK_WARP_ZERO",
                 "node %s: block product %d < 32 => loader warps=0 (quota "
                 "check vacuous; spawn configuration unverified)"
                 % (nid, full_prod), line=nd["line"], node=nid)
        if full_prod & 31:
            warn("HOST_BLOCK_WARP_TRUNC",
                 "node %s: block product %d not a multiple of 32; loader "
                 "warps=%d truncates the remainder"
                 % (nid, full_prod, warps), line=nd["line"], node=nid)
        if full_prod > 0xFFFFFFFF:
            warn("HOST_BLOCK_PRODUCT_WRAP",
                 "node %s: block product %d exceeds 32-bit; loader computes "
                 "warps on the low 32 bits" % (nid, full_prod),
                 line=nd["line"], node=nid)
        if _is_gather_tma_kernel(nd["kernel"]):
            reasons = _gather_tma_limit_reasons(
                nd["kernel"], nd.get("args", []), b)
            if reasons:
                vio("HOST_GATHER_THREADS",
                    "node %s: %s launch outside verified envelope: %s "
                    "(safe: block={32,K,1} with K<=%d, <=%d threads; "
                    "notes/xmnpu-mvs-probe.md §2.1, notes/xmnpu-guard.md §9.25)"
                    % (nid, nd["kernel"], "; ".join(reasons),
                       GATHER_TMA_MAX_K, GATHER_TMA_MAX_BLOCK_THREADS),
                    line=nd["line"], node=nid)

        # Resolve ELF (best effort) for quota + text-layout checks.
        dummy = Report(path, "plan", False)
        rp, failure = _resolve_elf_for_node(
            nd["elf"], nd["kernel"], path, elf_root, dummy,
            elf_aliases=elf_aliases)
        if rp is None:
            info["elf_resolved"] = False
        else:
            info["elf_resolved"] = True
            info["elf_path"] = rp
            if rp not in host_elf_cache:
                try:
                    with open(rp, "rb") as fh:
                        edata = fh.read()
                    eraw = _parse_elf_raw(edata, os.path.abspath(rp))
                    elayout = _host_elf_layout(eraw)
                    ekraw = _extract_kernel_raws(rp)
                except (OSError, ElfError) as exc:
                    elayout = {"errors": [{"code": "HOST_ELF_PARSE",
                                           "message": str(exc), "kernel": None}],
                               "warnings": [], "entries": [], "total_text": 0}
                    ekraw = {}
                host_elf_cache[rp] = {"layout": elayout, "raws": ekraw}
            hc = host_elf_cache[rp]
            for e in hc["layout"]["errors"]:
                vio(e["code"], "node %s: %s" % (nid, e["message"]),
                    line=nd["line"], node=nid, kernel=e.get("kernel"))
            for w in hc["layout"]["warnings"]:
                warn(w["code"], "node %s: %s" % (nid, w["message"]),
                     line=nd["line"], node=nid, kernel=w.get("kernel"))
            kr = hc["raws"].get(nd["kernel"])
            if kr and kr.get("abi") is not None and len(kr["abi"]) >= 12:
                w0 = struct.unpack_from("<I", kr["abi"], 0)[0]
                sreg = w0 & 0xFF
                vreg = (w0 >> 8) & 0x1FF
                info.update({"sreg": sreg, "vreg": vreg,
                             "sreg_warps": sreg * warps,
                             "vreg_warps": vreg * warps})
                if (sreg * warps > MAX_WARPS_SREG
                        or vreg * warps > MAX_WARPS_VREG):
                    vio("HOST_QUOTA_EXCEEDED",
                        "node %s: sreg=%d*warps=%d / vreg=%d*warps=%d exceeds "
                        "loader quota %d/%d unconditionally (block=%s)"
                        % (nid, sreg, sreg * warps, vreg, vreg * warps,
                           MAX_WARPS_SREG, MAX_WARPS_VREG, list(b)),
                        line=nd["line"], node=nid)
                elif (sreg * warps > MAX_WARPS_PU1_SREG
                      or vreg * warps > MAX_WARPS_PU1_VREG):
                    warn("HOST_QUOTA_PU1",
                         "node %s: sreg=%d*warps=%d / vreg=%d*warps=%d exceeds "
                         "PU1 quota %d/%d but within general quota; depends on "
                         "device pu mode (block=%s)"
                         % (nid, sreg, sreg * warps, vreg, vreg * warps,
                            MAX_WARPS_PU1_SREG, MAX_WARPS_PU1_VREG, list(b)),
                         line=nd["line"], node=nid)
        out["nodes"].append(info)
    out["ok"] = not out["violations"]
    return out


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _classify_file(path: str) -> str:
    if path.endswith(".elf"):
        return "elf"
    if path.endswith(".plan") or path.endswith(".xkg"):
        return "plan"
    try:
        with open(path, "rb") as fh:
            head = fh.read(4)
        if head == b"\x7fELF":
            return "elf"
    except OSError:
        pass
    return "plan"


def _collect_scan_files(paths: Sequence[str]) -> List[Tuple[str, str]]:
    roots = list(paths) if paths else [os.path.join(ROOT, "artifacts")]
    out: List[Tuple[str, str]] = []
    for r in roots:
        if os.path.isfile(r):
            out.append((r, _classify_file(r)))
        elif os.path.isdir(r):
            for dirpath, dirnames, filenames in os.walk(r):
                dirnames.sort()
                for fn in sorted(filenames):
                    if fn.endswith((".elf", ".plan", ".xkg")):
                        p = os.path.join(dirpath, fn)
                        out.append((p, _classify_file(p)))
        else:
            out.append((r, _classify_file(r)))
    return out


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="xmnpu_guard.py",
        description="Host-only static verifier for xmnpu .mida ELF + xkg/plan "
                    "files (P0-GUARD). No device access.")
    p.add_argument("--version", action="version", version="xmnpu_guard " + VERSION)
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(sp: argparse.ArgumentParser, multi: bool) -> None:
        sp.add_argument("paths", nargs="+" if multi else "*",
                        help="file(s) / directory(ies)")
        sp.add_argument("--lax", action="store_true",
                        help="non-strict: policy findings become WARN (default strict)")
        sp.add_argument("--no-waiver", action="store_true",
                        help="disable baseline SHA-256 exemptions")
        sp.add_argument("--json", action="store_true", help="emit JSON")
        sp.add_argument("--summary", action="store_true",
                        help="one summary line per target (omit findings)")
        sp.add_argument("--show-info", action="store_true",
                        help="include INFO findings in text output")
        sp.add_argument("--elf-root", default=None,
                        help="directory used to resolve plan ELF basenames "
                             "(default: <repo>/artifacts)")
        sp.add_argument("--template-policy", action="store_true",
                        help="opt-in TileIR v1 pointwise structural contract "
                             "(task-55): validate TileIR v1 ELFs structurally "
                             "instead of relying on per-SHA enrollment; "
                             "other ELFs keep existing policy")

    sp_elf = sub.add_parser("elf", help="validate .mida ELF file(s)")
    common(sp_elf, True)
    sp_plan = sub.add_parser("plan", help="validate plan/xkg file(s)")
    common(sp_plan, True)
    sp_tpl = sub.add_parser(
        "template", help="validate ELF(s) against a safe codegen template "
                         "contract (task-51; stock copy/fill loop or TMA pointwise)")
    common(sp_tpl, True)
    sp_tpl.add_argument("--contract", default=None,
                        choices=sorted(TEMPLATE_CONTRACTS),
                        help="template contract (default: lookup exact ELF sha256 "
                             "in TEMPLATE_ELF_CONTRACTS)")
    sp_tpl.add_argument("--kernel", default=None,
                        help="validate only this kernel name")
    sp_scan = sub.add_parser("scan", help="scan files/dirs (default artifacts/)")
    common(sp_scan, False)
    sp_host = sub.add_parser(
        "host", help="host-side constraints only (ELF text running layout, "
                     "plan block/dispatch/grid dims, loader warp quota); "
                     "no policy waivers")
    sp_host.add_argument("paths", nargs="+", help="ELF / plan file(s)")
    sp_host.add_argument("--kind", choices=("elf", "plan"), default=None,
                         help="override file kind detection")
    sp_host.add_argument("--elf-root", default=None,
                         help="directory used to resolve plan ELF basenames "
                              "(default: <repo>/artifacts)")
    sp_host.add_argument("--json", action="store_true", help="emit JSON")
    sp_host.add_argument("--summary", action="store_true",
                         help="one summary line per target (omit details)")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _build_parser().parse_args(argv)
    if args.cmd == "host":
        targets: List[Tuple[str, Optional[str]]] = []
        for pth in args.paths:
            if os.path.isdir(pth) and args.kind is None:
                targets.extend(_collect_scan_files([pth]))
            else:
                targets.append((pth, args.kind))
        results = [host_constraints(pth, kind=kind,
                                    elf_root=args.elf_root,
                                    elf_aliases=KNOWN_ELF_ALIASES)
                   for pth, kind in targets]
        ok = all(bool(r["ok"]) for r in results)
        if args.json:
            print(json.dumps({
                "tool": "xmnpu_guard", "version": VERSION, "cmd": "host",
                "ok": ok, "n_targets": len(results),
                "n_violations": sum(len(r["violations"]) for r in results),
                "n_warnings": sum(len(r["warnings"]) for r in results),
                "results": results}, indent=2, ensure_ascii=False))
        else:
            for r in results:
                print("HOST %s [%s]: %s (%d violation(s), %d warning(s))" % (
                    r["path"], r["kind"], "PASS" if r["ok"] else "FAIL",
                    len(r["violations"]), len(r["warnings"])))
                if not args.summary:
                    for v in r["violations"]:
                        print("  ERROR [%s]%s %s" % (
                            v["code"],
                            " (line %d)" % v["line"] if "line" in v else "",
                            v["message"]))
                    for w in r["warnings"]:
                        print("  WARN  [%s]%s %s" % (
                            w["code"],
                            " (line %d)" % w["line"] if "line" in w else "",
                            w["message"]))
            if len(results) > 1:
                print("HOST TOTAL: %d targets, %d violation(s), %d warning(s) -> %s" % (
                    len(results),
                    sum(len(r["violations"]) for r in results),
                    sum(len(r["warnings"]) for r in results),
                    "PASS" if ok else "FAIL"))
        return 0 if ok else 1
    strict = not args.lax
    waiver = not args.no_waiver
    reports: List[Report] = []
    if args.cmd in ("elf", "plan", "template"):
        kind = args.cmd
        for pth in args.paths:
            if kind == "elf":
                reports.append(validate_elf(
                    pth, strict=strict, waiver=waiver,
                    template_policy=getattr(args, "template_policy", False)))
            elif kind == "plan":
                reports.append(validate_plan(pth, strict=strict, waiver=waiver,
                                             elf_root=args.elf_root,
                                             template_policy=getattr(
                                                 args, "template_policy", False)))
            else:
                reports.append(validate_template_elf(
                    pth, contract=getattr(args, "contract", None),
                    kernel=getattr(args, "kernel", None),
                    strict=strict, waiver=waiver))
    else:
        files = _collect_scan_files(args.paths)
        for pth, kind in files:
            if kind == "elf":
                reports.append(validate_elf(
                    pth, strict=strict, waiver=waiver,
                    template_policy=getattr(args, "template_policy", False)))
            else:
                reports.append(validate_plan(pth, strict=strict, waiver=waiver,
                                             elf_root=args.elf_root,
                                             template_policy=getattr(
                                                 args, "template_policy", False)))
    ok = all(r.ok for r in reports)
    if args.json:
        obj = {
            "tool": "xmnpu_guard", "version": VERSION,
            "strict": strict, "waiver": waiver, "ok": ok,
            "n_reports": len(reports),
            "n_errors": sum(len(r.errors) for r in reports),
            "n_warnings": sum(len(r.warnings) for r in reports),
            "n_waived": sum(r.waived_count for r in reports),
            "reports": [r.to_dict(show_info=args.show_info) for r in reports],
        }
        print(json.dumps(obj, indent=2, ensure_ascii=False))
    else:
        for r in reports:
            print(r.text(show_info=args.show_info, summary=args.summary))
        if len(reports) > 1:
            print("TOTAL: %d targets, %d ERROR, %d WARN, %d waived -> %s" % (
                len(reports),
                sum(sum(f.count for f in r.errors) for r in reports),
                sum(sum(f.count for f in r.warnings) for r in reports),
                sum(r.waived_count for r in reports),
                "PASS" if ok else "FAIL"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
