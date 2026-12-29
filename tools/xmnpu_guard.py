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
import re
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

# Task-75: P-L1 ProbePackRowF32 multi-pass probe (pl1_desc_pack.xkg,
# notes/xmnpu-p2-probes.md §3.2/§4.1/§4.2b, notes/xmnpu-guard.md §9.30/§9.31).
# BOTH device runs FAILED: v1 on 2026-12-22 07:05 and v2 on 2026-12-22 08:32
# (both produced the same wrong out sha e5c991de…47e; pass1 not applied).
# Both ELFs and both plans are hard, non-waivable rejections
# (DEVICE_FAILED_ELF_SHA256 / DEVICE_FAILED_PLAN_SHA256).  Keep the constants
# and the structural checkers only as forensic references; no
# multi_tma_pass_v1/v2 template contract is accepted any longer.
PL1_KERNEL = "ProbePackRowF32"
PL1_ELF_SHA256 = (
    "f339c7137e58a00b0b27004245f0a764f33bb5a5dbc9571fab15bd4acb5a3481")
# Task-75 rev2: P-L1 ProbePackRowF32V2 (pl1_desc_pack_v2.xkg, device FAILED
# 2026-12-22 08:32; notes/xmnpu-guard.md §9.31).  Distinct kernel name and
# ELF digest retained for forensic tests only.
PL1_V2_KERNEL = "ProbePackRowF32V2"
PL1_V2_ELF_SHA256 = (
    "1cf3a6338f01ae4824c781b3632e00ff2ca549844beacb40e93fb777674f992e")
PL1_PLAN_SHA256 = (
    "88de6223724eb32a35d833c95a1554e1ce878d9fc8fdbdabdafe7fab9173eb8c")
PL1_V2_PLAN_SHA256 = (
    "cdb80be06e3b1d8c69bfd9718e2cb77e5ced929ea5614ee075d8bc4effef9f2e")
# Task-92/P-L2a: tma_loop_v1 probe plan (pl2a_tmaloop.xkg).  Device run
# 2026-12-22 12:15 FAILED (c buffer all zero; runner healthy) and frozen
# 2026-12-22 12:18 (notes/xmnpu-guard.md §9.36).  Retained for the
# device-failure record and forensic tests only.
TMA_LOOP_V1_PLAN_SHA256 = (
    "1630b95a39172dd33333b6029f25c405c43a994679fe6068dd3e500e61ddf5da")
# P-L2a v2a corrected plan (P3=[512,2,1,1]); defined here because
# DEVICE_FAILED_PLAN_SHA256 below references it.  Device FAILED
# 2026-12-22 15:53 (notes §9.38); old plan 3cc7c0dd… was withdrawn before
# any device run (WITHDRAWN_PLAN_SHA256).
TMA_LOOP_V2A_PLAN_SHA256 = (
    "cbfbe116d4230036995bf8abe9a3e0860639563616c228e08fed5f31510887e6")
# P-L2a v3a candidate plan (P3=[512,2,1,1]); defined here because
# DEVICE_FAILED_PLAN_SHA256 below references it.  Device FAILED
# 2026-12-22 21:50 (runner rc=8, LaunchGraphAsync=0 then StreamSync=14 /
# DeviceSync=14 12.070 ms, no output; control stock unary PASS; notes §9.44).
TMA_LOOP_V3A_PLAN_SHA256 = (
    "1355c70ce0bf8815dab7cd6f1e6f3d9bfa72efc6c5fd87bd933a1a1b0ba4f3ad")
# task-105 item3: P-G1 gemm_probe_f32 probe (kc-elem task-103; guard review
# kc-guard2).  The count=1 single device window (2026-12-23 08:14, lead
# approved) FAILED: runner rc=8, LaunchGraphAsync=0 then StreamSync=10 /
# DeviceSync=10 (3806.604 ms), graph-launch failed, no output; device healthy
# (boot_id 26dedf3e unchanged, uptime 447829.41->447833.72, uid=0).  Frozen
# fail-closed at 08:24 (notes/xmnpu-guard.md §9.45).  The same ELF underpins
# the K=2/3 plans (never executed); all three plan digests are frozen too.
# Retained for the device-failure record and forensic tests only.
GEMM_PROBE_ELF_SHA256 = (
    "9b1b771b765ea42900939fb2643bb5b137de45b1f75827343ae8946af7f35e66")
GEMM_PROBE_PLAN_K1_SHA256 = (
    "463ccf1e0cc8551f903a34517395b21604acb68c717266bd8bc5fd49af63957e")
GEMM_PROBE_PLAN_K2_SHA256 = (
    "7749646ab110916ba49db4c3dc8deb1a53119e464022c2dfb048bd1e26ca6bb0")
GEMM_PROBE_PLAN_K3_SHA256 = (
    "29fbb9aea52ea4c7ec17b4898907000740a6091f7821e5c20e116c3a2ea5f51a")
# task-101: unbanded rb2_sum_f32 plan (R=600 large-R single tile_reduce;
# device FAILED 2026-12-22, superseded by banded plan 899e2b8e…; notes
# §9.41).  Also the device-verified tile_reduce limit: R>7 failed on device,
# banded lowering uses per-node rows<=4 / dispatch<=7.
RB2_UNBANDED_PLAN_SHA256 = (
    "d0090cf008dc72d17f64ec071254531e5089493e6acb61e970a5c2a12aebaae4")
TILE_REDUCE_MAX_DISPATCH = 7
PL1_WIDTH = 512
PL1_ROWS = 2
PL1_SHARED = 0x20000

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

# Exact-SHA device-failure records (kc-guard task-75/P-L1, notes §9.30;
# P-L2a tma_loop_v1, notes §9.36).
# An ELF listed here was actually launched on the NPU and produced wrong
# results (or was otherwise proven unsafe).  It is a hard, non-waivable
# rejection: never downgrade it to a policy WARN via REVIEWED_P1_ELF_SHA256,
# --template-policy or --allow-waiver.  Do not reuse a digest for a fixed
# artifact; the fixed builder must produce a new ELF and new SHA.
DEVICE_FAILED_ELF_SHA256: Dict[str, str] = {
    # P-L1-pack v1, 2026-12-22 07:05 single device run (lead window):
    # out[1024] was entirely pass0 f0(x)=1.5x-0.25; pass1 never took effect.
    # Root cause: pass0 ended with sync7;sync3 before pass1 body (stock
    # invariant: sync7+sync3 only before suffix d4c/06).  Multi-pass v2
    # moved sync7/sync3 to the final pass only and was approved for a single
    # 2026-12-22 08:32 window; it FAILED identically (see entry below), so
    # the multi-inline-pass template route itself is now withdrawn.
    # Evidence:
    # artifacts/xmnpu/p2probes/device_pl1_out.bin (sha e5c991de…47e),
    # notes/xmnpu-p2-probes.md §4.2b, notes/xmnpu-guard.md §9.30.
    "f339c7137e58a00b0b27004245f0a764f33bb5a5dbc9571fab15bd4acb5a3481":
        "artifacts/xmnpu/p2probes/probe_ProbePackRowF32_f339c7137e.elf: "
        "P-L1 v1 multi_tma_pass_v1 device FAIL 2026-12-22 07:05 "
        "(pass1 not applied; wrong out sha e5c991de…47e). Retired; "
        "notes/xmnpu-guard.md §9.30",
    # P-L1-pack v2, 2026-12-22 08:32 single device run (lead window):
    # out sha e5c991de…47e identical to v1 (all 1024 elements = pass0
    # formula; pass1 still not applied), rc=0, no reboot, device healthy.
    # The "sync7/sync3 only in the final pass" root-cause hypothesis was
    # falsified; both multi_tma_pass templates are now fail-closed and the
    # fallback is a separate graph node per pass (single TMA + loop).
    # Evidence: artifacts/xmnpu/p2probes/device_pl1_v2.log,
    # device_pl1_v2_out.bin, notes/xmnpu-guard.md §9.31.
    "1cf3a6338f01ae4824c781b3632e00ff2ca549844beacb40e93fb777674f992e":
        "artifacts/xmnpu/p2probes/probe_ProbePackRowF32V2_1cf3a6338f.elf: "
        "P-L1 v2 multi_tma_pass_v2 device FAIL 2026-12-22 08:32 "
        "(pass1 not applied; out sha e5c991de…47e = v1). Retired; "
        "notes/xmnpu-guard.md §9.31",
    # P-L2a tma_loop_v1 probe (kc-asm task-87; guard review kc-guard2
    # task-92), 2026-12-22 12:15 single device run (lead window): the runner
    # was safe (rc=0, StreamSync=0, DeviceSync=0, 1.241 ms, boot_id 26dedf3e
    # unchanged, uptime +0.35 s, root ok, no reboot) but c was 4096 zero
    # bytes (sha ad7facb2…), expected sha 26df46c0….  Frozen fail-closed;
    # kc-asm is analyzing the root cause offline and any fix must be a NEW
    # ELF/SHA.  Evidence: /tmp/kc_asm_p2tmaloop_device_r2/result.json +
    # c.bin, notes/xmnpu-guard.md §9.36.
    "3bc935fea2056d05cdfce92e67db812aa572fcf470f0c3276a093ed4b80500f6":
        "artifacts/xmnpu/p2tmaloop/probe_ProbeTmaLoopF32_3bc935fea2.elf: "
        "P-L2a tma_loop_v1 device FAIL 2026-12-22 12:15 (c buffer all zero "
        "sha ad7facb2…; expected 26df46c0…). Retired; "
        "notes/xmnpu-guard.md §9.36",
    # P-L2a tma_loop_v2a probe (kc-asm task-93; guard review kc-guard2),
    # 2026-12-22 15:53 single device run (lead window): runner completed
    # safely (rc=0, StreamSync=0, DeviceSync=0, 0.999 ms; boot_id 26dedf3e
    # unchanged, uptime 388961.85 -> 388962.25 s, uid=0, no reboot) but c was
    # 4096 zero bytes (sha ad7facb2… = zero[4096]), expected 26df46c0….
    # Frozen fail-closed; kc-asm analyzes the root cause offline and any fix
    # must be a NEW ELF/SHA.  Evidence: kc-asm result.json/c.bin, notes
    # §9.38.
    "3c46ba060427d2ebeee44f8611b449e55668f7cd5e821c25a3aada52a25a49fb":
        "artifacts/xmnpu/p2tmaloop_v2/probe_ProbeTmaLoopV2F32_3c46ba0604.elf: "
        "P-L2a tma_loop_v2a device FAIL 2026-12-22 15:53 (c buffer all zero "
        "sha ad7facb2… = zero[4096]; expected 26df46c0…; runner healthy). "
        "Retired; notes/xmnpu-guard.md §9.38",
    # P-L2a tma_loop_v3a probe (kc-asm task-102; guard audit kc-guard2
    # task-105), 2026-12-22 21:50 single device run (lead window): control
    # stock unaryABSFloat PASS (1.018 ms, out sha 3096eda7… == expected),
    # candidate FAILED: runner rc=8, LaunchGraphAsync=0 then
    # StreamSync=14 DeviceSync=14 (12.070 ms), graph run failed, no output.
    # Device healthy (boot_id 26dedf3e unchanged, uid=0, uptime monotonic);
    # stopped, no retry.  Frozen fail-closed; kc-asm analyzes offline and
    # any fix must be a NEW ELF/SHA.  Evidence:
    # artifacts/xmnpu/p2tmaloop_v3/evidence/result.json, notes
    # §9.44 / notes/xmnpu-p2-tmaloop-v3-audit.md.
    "7d922e373c318bdf05399d9911188f26605c76cfd63dd5acd846740b8e7b14ff":
        "artifacts/xmnpu/p2tmaloop_v3/probe_ProbeTmaLoopV3F32_7d922e373c.elf: "
        "P-L2a tma_loop_v3a device FAIL 2026-12-22 21:50 (rc=8, no output; "
        "StreamSync=14/DeviceSync=14 12.070 ms; control PASS). Retired; "
        "notes/xmnpu-guard.md §9.44",
    # task-105 item3: P-G1 gemm_probe_f32 probe (kc-elem task-103; guard
    # review kc-guard2), 2026-12-23 08:14 single count=1 device window
    # (lead approved count=1 only; count2/3 never run): runner rc=8,
    # LaunchGraphAsync=0 then StreamSync=10 / DeviceSync=10 (3806.604 ms),
    # graph-launch failed, no output generated; device healthy (boot_id
    # 26dedf3e unchanged, uptime 447829.41->447833.72, uid=0).  Frozen
    # fail-closed; all three K=1/2/3 plans share this ELF and are frozen.
    # Evidence: artifacts/xmnpu/p2gemm/evidence/result.json (sha
    # db1facb772b838b920479b564203cfdb997f0dbbcac06ace57f740bf7f34e1e5),
    # notes/xmnpu-p2-gemm-probe.md, notes/xmnpu-guard.md §9.45.
    "9b1b771b765ea42900939fb2643bb5b137de45b1f75827343ae8946af7f35e66":
        "artifacts/xmnpu/p2gemm/probe_ProbeGemmOuterF32_9b1b771b76.elf: "
        "P-G1 gemm_probe_f32 device FAIL 2026-12-23 08:14 (count=1; rc=8, "
        "no output; StreamSync=10/DeviceSync=10 3806.604 ms). Retired; "
        "notes/xmnpu-guard.md §9.45",
    # task-115: P-L2a v4 cleanup2 (lead single window 2026-12-23 10:30,
    # artifacts/xmnpu/p2tmaloop_v4/evidence/result.json): runner rc=8,
    # StreamSync=14/DeviceSync=14 11.020 ms, no output, device healthy
    # (boot_id 26dedf3e unchanged).  .bss=0x20000 (the kc-asm "root cause"
    # fix) did NOT prevent the failure.  All four v4 probes share the same
    # stock unary A/C setup + d60/01 sync/TMA skeleton; cleanup2 is device
    # FAILED and static2/geom8/sync0 are NEVER-RUN siblings frozen with it.
    # 10:46: static2 unfrozen as a single lead diagnostic window to separate
    # the counted loop from the A/TMA setup (geom8/sync0 stay frozen).
    # Retired; notes/xmnpu-p2-tmaloop-v4.md, notes/xmnpu-guard.md §9.46.
    "803393d35ed47bc13a19407ade21f16cba9b6c834a6fedb8c61510b7af41a690":
        "artifacts/xmnpu/p2tmaloop_v4/probe_ProbeTmaLoopV4Cleanup2F32_803393d35e.elf: "
        "P-L2a v4 cleanup2 device FAIL 2026-12-23 10:30 (rc=8, no output; "
        "StreamSync=14/DeviceSync=14 11.020 ms). .bss fix insufficient; "
        "retired; notes/xmnpu-guard.md §9.46",
    "ec965d819b8d1204d61938bc3b2fd7cec3d4b003ee40f754510a42697acfa4b0":
        "artifacts/xmnpu/p2tmaloop_v4/probe_ProbeTmaLoopV4Geom8F32_ec965d819b.elf: "
        "P-L2a v4 geom8 (NOT executed; frozen with the device-FAILED "
        "cleanup2 803393d3… and shared setup/sync skeleton). Retired; "
        "notes/xmnpu-guard.md §9.46",
    "db8853fb1e71a9dc4d385450c82b6fb7f0c152992f990cc116f5bd6722bbf0b7":
        "artifacts/xmnpu/p2tmaloop_v4/probe_ProbeTmaLoopV4Sync0F32_db8853fb1e.elf: "
        "P-L2a v4 sync0 (NOT executed; frozen with the device-FAILED "
        "cleanup2 803393d3… and shared setup/sync skeleton). Retired; "
        "notes/xmnpu-guard.md §9.46",
    # task-115 lead: P-L2a v4 static2 (single diagnostic window 2026-12-23
    # 10:53, artifacts/xmnpu/p2tmaloop_v4/evidence/result.json): runner rc=0
    # but output WRONG (4096 B; got sha fca7197b…, want a4618f45…; row0 all
    # 1.0 except row1[320..447]=2.0 — input had no 1.0).  No stream error, so
    # the loop was not the only failure; A/TMA data-path anomaly remains.
    # Frozen fail-closed; notes/xmnpu-p2-tmaloop-v4.md §7, guard §9.46.
    "9d6c2735c979c43077a1d4c67da744b5443178082ca058aaebadedd26436af98":
        "artifacts/xmnpu/p2tmaloop_v4/probe_ProbeTmaLoopV4Static2F32_9d6c2735c9.elf: "
        "P-L2a v4 static2 device output FAIL 2026-12-23 10:53 (rc=0 but output "
        "mismatch; got sha fca7197b… want a4618f45…). Frozen; "
        "notes/xmnpu-guard.md §9.46",
    # task-101: old unbanded rb2_sum_f32 / R=600 single tile_reduce ELF
    # (kc-elem task-97 candidate; device run 7/8 PASS, rb2_sum_f32 FAILED
    # because R=600 exceeds the verified tile_reduce multi-row fold limit
    # R<=7).  Replaced by banded plan (150 bands x rows=4, 452 nodes); this
    # unbanded ELF is frozen fail-closed and must not be reused.
    # Notes: notes/xmnpu-guard.md §9.41.
    "21a181abb58e30d09e685a3ad150eb3b34af019cf5548932636e596bdbe9fe38":
        "artifacts/xmnpu/p2reduce/device_candidates/tile_69281184bb4f.elf: "
        "reduce_anyd_v1 unbanded rb2_sum_f32 R=600 tile_reduce "
        "(tile_d9d265f3b7) device FAIL 2026-12-22 (7/8 cases PASS; rb2 "
        "large-R fold failed). Superseded by banded tile_1179fe1d8031.elf; "
        "notes/xmnpu-guard.md §9.41",
    # P-G1-S1 gemm static K1 (lead single window 2026-12-23 13:26, evidence
    # artifacts/xmnpu/p2gemm_static/evidence_s1_20261223_132648/): runner
    # rc=0, instantiate 0.306 ms, launch/sync 18.160 ms, no stream error,
    # but output WRONG (2048 B; got sha 53f99e62…, want ecf96604…; 511/512
    # floats differ, got has huge/random magnitudes).  Device healthy,
    # cleanup ok.  K2/K4 share the same skeleton and were frozen unexecuted.
    # Frozen fail-closed; notes/xmnpu-guard.md §9.49.
    "a1d1ffc016dba54758da73963bc216679724ff6a880684dbd7a8188ecb32f663":
        "artifacts/xmnpu/p2gemm_static/s1/probe_ProbeGemmOuterStaticK1F32_a1d1ffc016.elf: "
        "P-G1-S1 static K1 device output FAIL 2026-12-23 13:26 (rc=0, wrong "
        "output sha 53f99e62… want ecf96604…). Frozen; notes/xmnpu-guard.md §9.49",
    "a0b307e57d695bfa009be89986b51082033fd38c3c54808e6c668bbb4852360e":
        "artifacts/xmnpu/p2gemm_static/s2/probe_ProbeGemmOuterStaticK2F32_a0b307e57d.elf: "
        "P-G1-S1 static K2 (NOT executed; frozen with the device-FAILED K1 "
        "a1d1ffc0… and shared skeleton). Retired; notes/xmnpu-guard.md §9.49",
    "111d70b2290cb0734deaee25ac879c45174e1d31a48aca901bf97753945fd4ec":
        "artifacts/xmnpu/p2gemm_static/s2/probe_ProbeGemmOuterStaticK4F32_111d70b229.elf: "
        "P-G1-S1 static K4 (NOT executed; frozen with the device-FAILED K1 "
        "a1d1ffc0… and shared skeleton). Retired; notes/xmnpu-guard.md §9.49",
    # P-G1-S1b geometry-matched static K1 (lead single window 2026-12-23
    # 14:30, evidence artifacts/xmnpu/p2gemm_static/evidence_s1b_20261223_143049/):
    # runner rc=0, instantiate 0.234 ms, launch/sync 38.876 ms, no stream
    # error, but row0 output WRONG (511/512 f32 differ; -inf/NaN/garbage;
    # rows1..7 zero).  Device healthy, cleanup ok.  Frozen fail-closed;
    # notes/xmnpu-guard.md §9.51.
    "b9c8850e5060463022b9866e01b52f06fa2c373b452e4d164a6b6ba8b00cc233":
        "artifacts/xmnpu/p2gemm_static/s1b/probe_ProbeGemmOuterStaticK1bF32_b9c8850e50.elf: "
        "P-G1-S1b static K1 device output FAIL 2026-12-23 14:30 (rc=0, row0 "
        "wrong sha 40014d20… vs 6d7cef74…; -inf/garbage). Frozen; "
        "notes/xmnpu-guard.md §9.51",
    # P-G1-S1c b (lead single window 2026-12-23 16:09, evidence
    # artifacts/xmnpu/p2gemm_static/evidence_s1c_b_20261223_160917/): runner
    # rc=0, instantiate 0 ms reported (1 node), launch/sync 39.750 ms, output
    # WRONG: all 4096 f32 == 1.0 (sha 3035aac5…), expected x+1
    # 06d97fbc…; ~TMA load never applied to A (A stayed zero in the zeroed
    # buffer), word8 count read before setup implicated. Device healthy,
    # cleanup ok. Frozen fail-closed; notes/xmnpu-guard.md §9.54.
    "9991c0f115af268633e47fa2fc22282c0a539fcbe90bf10d68cd1609a31a97e4":
        "artifacts/xmnpu/p2gemm_static/s1c/b/probe_ProbeGemmStaticS1cBCountReadF32_9991c0f115.elf: "
        "P-G1-S1c b (word8 d02/13 count read) device output FAIL 2026-12-23 16:09 "
        "(rc=0, all 1.0, sha 3035aac5… vs 06d97fbc…). Frozen; notes/xmnpu-guard.md §9.54",
    # P-G1-S1c c (lead single window 2026-12-23 16:10, evidence
    # artifacts/xmnpu/p2gemm_static/evidence_s1c_c_20261223_161032/): runner
    # rc=0, launch/sync 1.069 ms, row0 511/512 wrong (6 NaN/55 inf; got
    # sha 1bc8b4d8… vs 6d7cef74…), rows1..7 garbage. Device healthy,
    # cleanup ok. Frozen fail-closed; notes/xmnpu-guard.md §9.55.
    "9a471c35e9b46dec3a2b4f69270741c5c016185806f2edd65aee053c1e8723c8":
        "artifacts/xmnpu/p2gemm_static/s1c/c/probe_ProbeGemmStaticS1cCBodyOnlyF32_9a471c35e9.elf: "
        "P-G1-S1c c (S1b data body in stock skeleton) device output FAIL 2026-12-23 16:10 "
        "(rc=0, row0 sha 1bc8b4d8… vs 6d7cef74…). Frozen; notes/xmnpu-guard.md §9.55",
    # P-G1-S1f (lead single window 2026-12-23 17:58, evidence
    # artifacts/xmnpu/p2gemm_static/evidence_s1f_20261223_175801/): runner
    # rc=0, instantiate 0.292 ms, launch/sync 37.868 ms, output WRONG: all
    # 4096 f32 == 1.0 (sha 3035aac5…), expected 06d97fbc…. Replacing word8
    # d44 with NOP breaks the load path exactly like S1c_b's count read.
    # Device healthy, cleanup ok. Frozen fail-closed; notes §9.57.
    "cecfef5a7fb6e3d8c13322b1f93ef3755cce7e47211558a6b74dfcf31399f777":
        "artifacts/xmnpu/p2gemm_static/s1f/probe_ProbeGemmStaticS1fNoForwardBranchF32_cecfef5a7f.elf: "
        "P-G1-S1f (word8 d44->NOP) device output FAIL 2026-12-23 17:58 "
        "(rc=0, all 1.0, sha 3035aac5… vs 06d97fbc…). Frozen; notes §9.57",
}

# Exact-SHA device-failure records for graph plans (kc-guard2/task-85,
# notes §9.30/§9.31).  Any plan whose whole-file sha256 is listed here is
# rejected fail-closed in validate_plan (PLAN_PL1_DEVICE_FAILED, never
# waivable) regardless of --allow-waiver / --template-policy / baseline
# enrollment, even if its ELF reference is rewritten to another file.
DEVICE_FAILED_PLAN_SHA256: Dict[str, str] = {
    PL1_PLAN_SHA256:
        "artifacts/xmnpu/p2probes/pl1_desc_pack.xkg: P-L1 v1 multi_tma_pass_v1 "
        "probe plan, device FAIL 2026-12-22 07:05 (out sha e5c991de…47e; "
        "pass1 not applied). Retired; notes/xmnpu-guard.md §9.30",
    PL1_V2_PLAN_SHA256:
        "artifacts/xmnpu/p2probes/pl1_desc_pack_v2.xkg: P-L1 v2 "
        "multi_tma_pass_v2 probe plan, device FAIL 2026-12-22 08:32 "
        "(out sha e5c991de…47e = v1; pass1 not applied). Retired; "
        "notes/xmnpu-guard.md §9.31",
    TMA_LOOP_V1_PLAN_SHA256:
        "artifacts/xmnpu/p2tmaloop/pl2a_tmaloop.xkg: P-L2a tma_loop_v1 "
        "probe plan, device FAIL 2026-12-22 12:15 (c buffer all zero sha "
        "ad7facb2…; expected 26df46c0…; runner healthy). Retired; "
        "notes/xmnpu-guard.md §9.36",
    TMA_LOOP_V2A_PLAN_SHA256:
        "artifacts/xmnpu/p2tmaloop_v2/pl2a_tmaloop_v2.xkg: P-L2a "
        "tma_loop_v2a corrected plan (P3=[512,2,1,1]), device FAIL "
        "2026-12-22 15:53 (c buffer all zero sha ad7facb2… = zero[4096]; "
        "expected 26df46c0…; runner healthy). Retired; "
        "notes/xmnpu-guard.md §9.38",
    TMA_LOOP_V3A_PLAN_SHA256:
        "artifacts/xmnpu/p2tmaloop_v3/pl2a_tmaloop_v3.xkg: P-L2a "
        "tma_loop_v3a plan, device FAIL 2026-12-22 21:50 (runner rc=8, "
        "LaunchGraphAsync=0 then StreamSync=14/DeviceSync=14 12.070 ms, no "
        "output; control PASS; device healthy). Retired; "
        "notes/xmnpu-guard.md §9.44",
    GEMM_PROBE_PLAN_K1_SHA256:
        "artifacts/xmnpu/p2gemm/gemm_probe_count1.xkg: P-G1 gemm_probe_f32 "
        "count=1 plan, device FAIL 2026-12-23 08:14 (runner rc=8, no output; "
        "device healthy; count=2/3 never run). Retired; "
        "notes/xmnpu-guard.md §9.45",
    GEMM_PROBE_PLAN_K2_SHA256:
        "artifacts/xmnpu/p2gemm/gemm_probe_count2.xkg: P-G1 gemm_probe_f32 "
        "count=2 plan (NOT executed; frozen with the device-FAILED ELF "
        "9b1b771b… and shared K=1 loop/sync skeleton). Retired; "
        "notes/xmnpu-guard.md §9.45",
    GEMM_PROBE_PLAN_K3_SHA256:
        "artifacts/xmnpu/p2gemm/gemm_probe_count3.xkg: P-G1 gemm_probe_f32 "
        "count=3 plan (NOT executed; frozen with the device-FAILED ELF "
        "9b1b771b… and shared K=1 loop/sync skeleton). Retired; "
        "notes/xmnpu-guard.md §9.45",
    # task-115: P-L2a v4 plans.  cleanup2 executed and failed 2026-12-23
    # 10:30; static2 unfrozen 10:46 as a single diagnostic window;
    # geom8/sync0 never executed (same skeleton, stay frozen).
    "4721dc01ff207d07d5cd23dc191a4cfe43edbf9cc886c44cc8ffa17b43475e02":
        "artifacts/xmnpu/p2tmaloop_v4/pl2a_v4_cleanup2.xkg: P-L2a v4 "
        "cleanup2 plan, device FAIL 2026-12-23 10:30 (runner rc=8, no "
        "output; StreamSync=14/DeviceSync=14 11.020 ms; device healthy). "
        "Retired; notes/xmnpu-guard.md §9.46",
    "9a3ed92fdd8e2795be54a49a30863e22ee33079f300ed2c4952a5021eeea98a6":
        "artifacts/xmnpu/p2tmaloop_v4/pl2a_v4_geom8.xkg: P-L2a v4 geom8 plan "
        "(NOT executed; frozen with the device-FAILED cleanup2 ELF "
        "803393d3…). Retired; notes/xmnpu-guard.md §9.46",
    "37e6b5c42e249b46c7e8ebf80b055f407b421a0e691f6b21dfdf62de73086897":
        "artifacts/xmnpu/p2tmaloop_v4/pl2a_v4_sync0.xkg: P-L2a v4 sync0 plan "
        "(NOT executed; frozen with the device-FAILED cleanup2 ELF "
        "803393d3…). Retired; notes/xmnpu-guard.md §9.46",
    "cc44a9c6fba1e71b75c7cbc125d1c9e2a2b79a3942c9edfd86cdaa2bac5b7216":
        "artifacts/xmnpu/p2tmaloop_v4/pl2a_v4_static2.xkg: P-L2a v4 static2 "
        "plan, device output FAIL 2026-12-23 10:53 (runner rc=0, wrong output "
        "sha fca7197b…; expected a4618f45…). Retired; notes/xmnpu-guard.md §9.46",
    RB2_UNBANDED_PLAN_SHA256:
        "rb2_sum_f32.xkg (unbanded rb2_sum_f32 candidate, 3 nodes, 1015 B, "
        "R=600 single tile_reduce): device FAIL 2026-12-22 in the 8-case "
        "reduce_anyd run (R=600>verified R<=7). Superseded by banded plan "
        "sha256 899e2b8e…; notes/xmnpu-guard.md §9.41",
    # task-116/P-G1-S1: gemm static S1 plan, device output FAIL 2026-12-23
    # 13:26 (runner rc=0, wrong output sha 53f99e62…). K2/K4 frozen with it.
    "7bb675104ba5f723c8167281d2d229f37896240a7876f8337d307a23601a475b":
        "artifacts/xmnpu/p2gemm_static/s1/gemm_static_s1.xkg: P-G1-S1 static "
        "K1 plan, device output FAIL 2026-12-23 13:26 (got sha 53f99e62…, "
        "want ecf96604…). Retired; notes/xmnpu-guard.md §9.49",
    "e990533872bd2d0dfa06d0955e538781e959486ba5285a9533b91e9a931c16ee":
        "artifacts/xmnpu/p2gemm_static/s2/gemm_static_s2.xkg: P-G1-S1 static "
        "K2 plan (NOT executed; frozen with device-FAILED K1 plan). Retired; "
        "notes/xmnpu-guard.md §9.49",
    "a409a7042f2c39c2988e64c5797a48c2211db329698243537228830db36e439a":
        "artifacts/xmnpu/p2gemm_static/s2/gemm_static_s4.xkg: P-G1-S1 static "
        "K4 plan (NOT executed; frozen with device-FAILED K1 plan). Retired; "
        "notes/xmnpu-guard.md §9.49",
    "1d0d0f7d5cf87d85408448dda6b69b6f93ca148db7342bdb60cea831ac476ce3":
        "artifacts/xmnpu/p2gemm_static/s1b/gemm_static_s1b.xkg: P-G1-S1b "
        "static K1 plan, device output FAIL 2026-12-23 14:30 (rc=0, row0 "
        "wrong; -inf/garbage). Retired; notes/xmnpu-guard.md §9.51",
    # P-G1-S1c b plan device output FAIL 2026-12-23 16:09 (all 1.0; count-read
    # word8). Frozen with ELF 9991c0f1…; notes/xmnpu-guard.md §9.54.
    "ec5fbf76642f57546057dd32f34dd5c2697070af9c2108c97a96095dc6d86c1c":
        "artifacts/xmnpu/p2gemm_static/s1c/b/gemm_static_s1c_b.xkg: P-G1-S1c b "
        "plan, device output FAIL 2026-12-23 16:09 (all 1.0, sha 3035aac5…). "
        "Retired; notes/xmnpu-guard.md §9.54",
    # P-G1-S1c c plan device output FAIL 2026-12-23 16:10 (row0 wrong, rows1..7
    # garbage). Frozen with ELF 9a471c35…; notes/xmnpu-guard.md §9.55.
    "be9fe55940517af659cc00bc760a95ea169e5d5233f4d2adf119078b8520e6fd":
        "artifacts/xmnpu/p2gemm_static/s1c/c/gemm_static_s1c_c.xkg: P-G1-S1c c "
        "plan, device output FAIL 2026-12-23 16:10 (row0 sha 1bc8b4d8…). "
        "Retired; notes/xmnpu-guard.md §9.55",
    # P-G1-S1f plan device output FAIL 2026-12-23 17:58 (all 1.0; word8
    # d44->NOP broke the TMA load path). Frozen; notes/xmnpu-guard.md §9.57.
    "4f45f79fbd42ad63354e6230875008bd819c155f73a0ac1fffa47670b979104e":
        "artifacts/xmnpu/p2gemm_static/s1f/gemm_static_s1f.xkg: P-G1-S1f "
        "plan, device output FAIL 2026-12-23 17:58 (all 1.0, sha 3035aac5…). "
        "Retired; notes §9.57",
}

# Plans withdrawn before any device run (never approved, never executed).
# Rejected fail-closed like device failures, with a distinct code so the
# audit trail does not confuse them with executed failures.
WITHDRAWN_PLAN_SHA256: Dict[str, str] = {
    "3cc7c0dde8c280faf5b2f7bcaf983b61bf1277f78fcbb0bd84491f5514a085eb":
        "artifacts/xmnpu/p2tmaloop_v2/pl2a_tmaloop_v2.xkg: P-L2a "
        "tma_loop_v2a plan WITHDRAWN before any device run (kc-asm "
        "2026-12-22 15:41: TMA P3 box height must be [512,count,1,1], not "
        "[512,1,1,1]; old plan loads/stores only 1 row). Superseded by a "
        "corrected plan sha; notes/xmnpu-guard.md §9.38",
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
    # 2026-12-23 20:12 (lead review notes/xmnpu-guard-review-int8-prefix.md;
    # guard §9.59): diagnostic prefix p341 DQ elem ELF.  5 kernels: 4 are
    # byte-identical to pinned elem_87a4f668.elf; the 5th
    # (ElemAffineF32Kernel_0d8ff027) is the same 144-word kernel as pinned
    # ElemAffineF32Kernel_53d999f2 except word 62 low32 = 0x3d4e00fe
    # (341_scale=0.050293915) instead of 0x3d03f030 (347_scale).  Device
    # NOT RUN; one diagnostic prefix window only.
    'c6043b4c76fdcea577684dd09332831869f288b7a07479dc9a5c8fcc9a5edde9':
        'artifacts/xmnpu/int8_prefix/p341/elem_647b1ed0.elf (diagnostic prefix p341 DQ; 5 kernels, 1 new constant variant; review notes/xmnpu-guard-review-int8-prefix.md; guard §9.59; device NOT RUN)',
    # 2026-12-23 20:15 (lead review notes/xmnpu-guard-review-int8-prefix.md;
    # guard §9.59): diagnostic prefix pinput (input QuantizeLinear + DQ)
    # elem ELF.  3 kernels: 1 pinned + 2 constant variants; word 62 low32 =
    # input_scale=0.018658448, word 64 low32 = -input_zp=-114.0.  Device
    # NOT RUN; one diagnostic prefix window only.
    '26cbc0c11319e492bc2db6393de28ad78fb12ee83fc0c44ed71ef25aff29b3cd':
        'artifacts/xmnpu/int8_prefix/pinput/elem_91b30d7b.elf (diagnostic prefix pinput quant+DQ; 3 kernels, 2 new constant variants; review notes/xmnpu-guard-review-int8-prefix.md; guard §9.59; device NOT RUN)',
    # task-115 (lead, 2026-12-23): dsmem/.bss fix enrollment for the static
    # gemm probes only.  All three carry .bss=0x20000 and .k_abi dsmem=128
    # units; policy-only ISA_CTRL_UNVERIFIED (d4c/06) + ISA_SYNC_UNVERIFIED
    # findings.  Device NOT RUN at enrollment (pending single window).  The
    # v4 TMA-loop ELFs were removed from this table after cleanup2 FAILED
    # on device (they are now DEVICE_FAILED/frozen; see above).
    '1868bae392e464efac71ace963fd3ff5bc104cb64792fe89795e4654889368d4':
        'artifacts/xmnpu/p2gemm_static/probe_ProbeGemmStaticK1F32_1868bae392.elf (task-113 lead P-G1-S1 gemm_static K1; .bss=0x20000; test_xmnpu_p2_gemm_static 185/185; device NOT RUN; notes/xmnpu-p2-gemm-probe.md, guard §9.46)',
    'bf523b21449f1d268f3aef2ef4135acd56275805709e4b05a4a313298b74b81b':
        'artifacts/xmnpu/p2gemm_static/probe_ProbeGemmStaticK2F32_bf523b2144.elf (task-113 lead gemm_static K2; .bss=0x20000; 185/185; device NOT RUN; guard §9.46)',
    '4b4d648f7342bd76ca5dea8049b876cb66188aea5c26c6ad6a7ae34194059ddb':
        'artifacts/xmnpu/p2gemm_static/probe_ProbeGemmStaticK3F32_4b4d648f73.elf (task-113 lead gemm_static K3; .bss=0x20000; 185/185; device NOT RUN; guard §9.46)',
    # task-116/new (lead, 2026-12-23 13:15): reviewed TMA-loop v5 static8
    # (kc-guard3 independent review, notes/xmnpu-guard.md §9.48).  Policy-only
    # ISA_CTRL_UNVERIFIED (d4c/06) + ISA_SYNC_UNVERIFIED findings; device PASS
    # 2026-12-23 13:22 (evidence_20261223_132237).  gemm_static S1/S2 were
    # moved to DEVICE_FAILED_* on 13:26 (notes §9.49).  loop8 (940297cf…) is
    # NOT enrolled: offline_only/device_allowed=false.  The earlier task-115
    # K1/K2/K3 entries above are SUPERSEDED and must not be run on device.
    '61bfad37a38e5e5a8c14f56db9a8209d43247045590ced9482f29f7fffcf7cde':
        'artifacts/xmnpu/p2tmaloop_v5/probe_ProbeTmaLoopV5Static8F32_61bfad37a3.elf (P-L2a v5 static8; stock unary + movi_v v10=1.0f + 8x ABS->ADD; .bss=0x20000; device PASS 2026-12-23 13:22 evidence_20261223_132237; guard §9.48)',
    # 2026-12-23 15:00 (kc-guard3 review notes/xmnpu-guard-review-v5safe.md;
    # guard §9.52): P-L2a v5safe static chain ELF, 144 words == device-PASS
    # static8 61bfad37…; device NOT RUN; chain1 window approved first.
    '34c7a8f92a7722c3a7ea77ae100575cf5ffd2c319c4bc4f692aff0b57756c0f8':
        'artifacts/xmnpu/p2tmaloop_v5safe/probe_ProbeTmaLoopV5ChainF32_34c7a8f92a.elf (P-L2a v5safe static chain N=1..8; 144 words == static8; .bss=0x20000; device NOT RUN; review notes/xmnpu-guard-review-v5safe.md; guard §9.52)',
    # 2026-12-23 16:10 (kc-guard3 review notes/xmnpu-guard-review-gemm-s1c.md;
    # guard §9.53): P-G1-S1c minimal contrast a/b/c; policy-only
    # ISA_CTRL_UNVERIFIED(d4c/06 x2)+ISA_SYNC_UNVERIFIED (a/b x16, c x10);
    # a PASS 16:09, b FAIL 16:09 (frozen §9.54), c FAIL 16:10 (frozen §9.55).
    'bd45184a87ca7bec66501e337d0cd9444342bbc2894e5ac32bb5737adffd0d9a':
        'artifacts/xmnpu/p2gemm_static/s1c/a/probe_ProbeGemmStaticS1cAArgsU64F32_bd45184a87.elf (P-G1-S1c a: static8 144 words, 3 args/u64@slot4; review notes/xmnpu-guard-review-gemm-s1c.md; guard §9.53; device PASS 2026-12-23 16:09 evidence_s1c_a_20261223_160906)',
    # 2026-12-23 17:56 (kc-guard3 review notes/xmnpu-guard-review-gemm-s1x.md;
    # guard §9.56): P-G1-S1d–S1g single-variable probes; policy-only
    # ISA_CTRL_UNVERIFIED(d4c/06 x2) + ISA_SYNC_UNVERIFIED (s1d 10, s1e 10,
    # s1f 16, s1g 16); device NOT RUN. s1d/s1e are mutually exclusive windows
    # (only row0 compared); s1f/s1g compare all 8 rows (16384 B).
    '60fba30d6ee38ece3d16eeb4ec7a859c22f3b34453e3c29b3bb0816e50c0fe66':
        'artifacts/xmnpu/p2gemm_static/s1d/probe_ProbeGemmStaticS1dLoadWaitLow0F32_60fba30d6e.elf (P-G1-S1d: static8 word47 low 0x7000->0; device NOT RUN; review notes/xmnpu-guard-review-gemm-s1x.md; guard §9.56)',
    'bfa138b5d28806f4e325a6ec43369d98332972ba6c8e17a3558e5339ab816061':
        'artifacts/xmnpu/p2gemm_static/s1e/probe_ProbeGemmStaticS1eLoadWaitLow0F32_bfa138b5d2.elf (P-G1-S1e: static8 word47 low 0x7000->0x1000; mutually exclusive with s1d; device NOT RUN; review notes/xmnpu-guard-review-gemm-s1x.md; guard §9.56)',
    '517223eddb6fefe1f6e847799cbb20a8b023611e0f838a68b7edf53e27695881':
        'artifacts/xmnpu/p2gemm_static/s1g/probe_ProbeGemmStaticS1gCountReadAfterSetupF32_517223eddb.elf (P-G1-S1g: static8 count read after A_SETUP; all 8 rows compared; device NOT RUN; review notes/xmnpu-guard-review-gemm-s1x.md; guard §9.56)',
    # 2026-12-23 18:40 (lead review notes/xmnpu-guard-review-gemm-s1h.md;
    # guard §9.58): P-G1-S1h full 8-row writeback probe on the S1d skeleton;
    # policy-only ISA_CTRL_UNVERIFIED(d4c/06 x2) + ISA_SYNC_UNVERIFIED x17;
    # device NOT RUN; one window only after lead approval.
    '2197820fd97f47f68450099956bb79bbe4064f7579e8b56f61195235f52a9b42':
        'artifacts/xmnpu/p2gemm_static/s1h/probe_ProbeGemmStaticS1hFull8RowF32_2197820fd9.elf (P-G1-S1h: S1d skeleton + 7 extra a20 row stores; 176 words, all 8 C rows compared 16384 B; device NOT RUN; review notes/xmnpu-guard-review-gemm-s1h.md; guard §9.58)',
    # 2026-12-24 04:40 (lead review notes/xmnpu-guard-review-gemm-s1i.md;
    # guard §9.61): P-G1-S1i fixed independent 8-row probe; 176 words,
    # 4 args (2 TMA + 2 u32:0), word37=0; policy-only
    # ISA_CTRL_UNVERIFIED(d4c/06 x2) + ISA_SYNC_UNVERIFIED x24; device NOT RUN.
    '69dc52d4201420cf186337b54ca09fef45370fbef7127b2971215fd4acd83515':
        'artifacts/xmnpu/p2gemm_static/s1i/probe_ProbeGemmStaticS1i8RowIndependentF32_69dc52d420.elf (P-G1-S1i: fixed independent 8-row probe, 176 words, 8 rows compared 16384 B; device NOT RUN; review notes/xmnpu-guard-review-gemm-s1i.md; guard §9.61)',
    # 2026-12-24 05:13 (kc-guard3 review notes/xmnpu-guard-review-gemm-ab0.md;
    # guard §9.62): P-G1-AB0 true A*B static probe; 144 words, 3 output rows
    # (6144 B compared; C rows 3..7 undefined), 4 args (2 TMA + 2 u32:0);
    # policy-only ISA_CTRL_UNVERIFIED(d4c/06 x2) + ISA_SYNC_UNVERIFIED x17
    # (six d60 forms all already in S1i/S1d/S1h corpus; no unknown variant).
    # device NOT RUN.
    '30b9ed37007321ec4c75e4049c321a0872f89b00ddf5e254e21bc82215897235':
        'artifacts/xmnpu/p2gemm_static/ab0/probe_ProbeGemmAb0M3K2N512F32_30b9ed3700.elf (P-G1-AB0: true A*B M=3 K=2 N=512 f32 pre-packed A, 144 words, rows 0..2 compared 6144 B; device NOT RUN; review notes/xmnpu-guard-review-gemm-ab0.md; guard §9.62)',
    # 2026-12-24 06:35 (kc-guard3 review notes/xmnpu-guard-review-gemm-ab1a.md;
    # guard §9.63): P-G1-AB1a A-window 4-byte uniform broadcast probe; M=8 K=1
    # N=512 f32, 192 words, 4 args (2 TMA + 2 u32:0), 8 output rows compared
    # 16384 B; policy-only ISA_CTRL_UNVERIFIED(d4c/06 x2) + ISA_SYNC_UNVERIFIED
    # x24 (six d60 forms are the already-reviewed S1i corpus; no new variant).
    # device NOT RUN.
    '85a8761e4e7eea9598693b8e630475fe93e6f231a3cf02bbb67a841172258355':
        'artifacts/xmnpu/p2gemm_static/ab1/probe_ProbeGemmAb1aM8K1N512F32_85a8761e4e.elf (P-G1-AB1a: A-window 4-byte uniform offset T=9, M=8 K=1 N=512 f32, 192 words, 8 rows compared 16384 B; device NOT RUN; review notes/xmnpu-guard-review-gemm-ab1a.md; guard §9.63)',
    # 2026-12-24 07:10 (kc-guard3 review notes/xmnpu-guard-review-gemm-ab1b.md;
    # guard §9.64): P-G1-AB1b K=7 static sequential accumulation probe; M=8 K=7
    # N=512 f32, 576 words, 4 args (2 TMA + 2 u32:0), 8 output rows compared
    # 16384 B; policy-only ISA_CTRL_UNVERIFIED(d4c/06 x2) + ISA_SYNC_UNVERIFIED
    # x72 (six d60 forms already in the S1i/AB0/AB1a corpus; no new variant).
    # device NOT RUN.
    '6ee0522ecf93c92ab61fedfb5a4414cadc5d93f2c4ccf9dbeb51d5958f038115':
        'artifacts/xmnpu/p2gemm_static/ab1b/probe_ProbeGemmAb1bM8K7N512F32_6ee0522ecf.elf (P-G1-AB1b: K=7 static sequential accumulate, M=8 K=7 N=512 f32, 576 words, 8 rows compared 16384 B; device NOT RUN; review notes/xmnpu-guard-review-gemm-ab1b.md; guard §9.64)',
    # 2026-12-24 08:10 (kc-guard3 review notes/xmnpu-guard-review-gemm-ab2.md;
    # guard §9.65): P-G1-AB2a 3-descriptor DemoAdd GEMM probe; M=8 K=1 N=512
    # f32, 128 words, 6 args (3 TMA + 3 u32:0), box 512x1, dispatch=8,
    # all 8 C rows compared 16384 B; DemoAdd prefix/suffix + 3-descriptor ABI;
    # d44 at 12/75 are stock forward branches (not the word8 unary gate);
    # no count/loop. Policy-only ISA_CTRL_UNVERIFIED(d4c/06 x2) +
    # ISA_SYNC_UNVERIFIED x9 (five known d60 forms; no new variant).
    # device NOT RUN.
    '7cca64e1d8b31eedfc6fdec9320315866d7d905ffd7709cbc85ccb433ef4f395':
        'artifacts/xmnpu/p2gemm_static/ab2/probe_ProbeGemmAb2aM8K1N512F32_7cca64e1d8.elf (P-G1-AB2a: 3-descriptor DemoAdd M=8 K=1 N=512 f32, 128 words, box 512x1 dispatch=8, 8 rows compared 16384 B; device NOT RUN; review notes/xmnpu-guard-review-gemm-ab2.md; guard §9.65)',
    # 2026-12-28 (kc-elem review notes/xmnpu-p2-ab2b-b8-implementation.md;
    # guard §9.65a): P2-AB2b-B8 3-descriptor DemoAdd probe; B box rows=8
    # (0x4000 B), B window moved 0x2000 -> 0x8000, K=8 static unroll, 192
    # words, 6 args (3 TMA + 3 u32:0), dispatch=1, compare C row0 2048 B.
    # New exact-SHA reviewed P1 addition (required by lead decision B):
    # policy-only ISA_CTRL_UNVERIFIED(d4c/06 x2) +
    # ISA_SYNC_UNVERIFIED x16 (8x sync4 + sync7 + sync3 + six stock suffix
    # syncs) = 18 waived; the +7 over AB2a's 11 are the seven extra sync4
    # occurrences in the 8-round body (same known unverified form, no new
    # variant).  --no-waiver still FAIL 18.  No old waiver/SHA entry or
    # guard logic was changed.  device PASS 20261228_225426.
    '2c789098ea1b94cd174f97aa15aa2fc6bd6bbe73ae1b1461511c4b09fec50018':
        'artifacts/xmnpu/p2gemm_static/ab2b_b8/probe_ProbeAb2bB8M8K8N512F32_2c789098ea.elf (P2-AB2b-B8: 3-descriptor DemoAdd, B box rows=8 / 0x4000 B, B window 0x8000, A/C windows and geometry + f00/f10 unchanged, K=8 static unroll 192 words, dispatch=1, C row0 2048 B; waived=18 policy findings; device PASS 20261228_225426; review notes/xmnpu-p2-ab2b-b8-implementation.md; guard §9.65a)',
    # P2-AB2b-M8N (2026-12-29; device PASS 20261229_004200): 8 dispatch=1 nodes on one
    # ELF, same 192-word kernel body as AB2b-B8, node d binds A/C row
    # subbuffers (a<d>/c<d> at ab+d*2048 / c+d*2048), all share B box8 at
    # ab+16384; all 8 C rows 16384 B compared.  Same 18 policy findings
    # (2x d4c/06 + 16x d60) as B8 -> new exact-SHA reviewed P1 addition;
    # --no-waiver still FAIL 18.  No old waiver/SHA entry changed.
    'fa430f55455a38d7edcec9c1e3f64982593b36ff13f710eeb6b13f945ea5ceda':
        'artifacts/xmnpu/p2gemm_static/ab2b_m8n/probe_ProbeAb2bM8K8N512F32_fa430f5545.elf (P2-AB2b-M8N: 8 dispatch=1 nodes n0..n7 on one ELF, each A/C box 512x1 with tensor rows 8, node d A/C subbuf ab+d*2048 / c+d*2048, shared B box8 at ab+16384 (0x4000 B), B window 0x8000, A/C windows + f00/f10 unchanged, K=8 static unroll 192 words, all 8 C rows 16384 B compared; waived=18 policy findings; device PASS 20261229_004200; review notes/xmnpu-p2-ab2b-m8n.md; guard §9.66)',
    # 2026-12-29 (offline AB2b-W4bLite implementation; new exact-SHA
    # reviewed P1 entry): P2-AB2b-W4bLite dispatch=2 K=2 B box rows=2
    # independent NEW 128-word K=2 ELF (body 24 = 2 rounds, acc init
    # 1.0f, B window 0x8000; C window/f10 and A/C B f00 unchanged).
    # Policy-only findings: ISA_CTRL_UNVERIFIED (d4c/06 x2) +
    # ISA_SYNC_UNVERIFIED x10 (sync4 x2 + sync7 + sync3 + six stock
    # suffix syncs) = 12 waived.  --no-waiver still FAIL 12.  No old
    # waiver/SHA/contract entry was changed.  Device NOT RUN.
    '9bda4e7d3d0dddd23f96795f0eb0af49af82275febf8e1c37f2bf7a0c43f3c40':
        'artifacts/xmnpu/p2gemm_static/ab2b_w4b_lite/probe_ProbeAb2bW4bLiteD2K2N512F32_9bda4e7d3d.elf (P2-AB2b-W4bLite: new independent K=2 ELF, 128 words / body 24 = 2 rounds (acc init 1.0f), 3-descriptor DemoAdd, A/C box1/tensor8, B box2/tensor8 0x1000 B at window [0x8000,0x9000), C window/f10 unchanged, dispatch=2, K=2; waived=12 policy findings; device NOT RUN; review notes/xmnpu-p2-ab2b-w4b-lite.md; guard §9.65e)',
    # 2026-12-29 (offline AB2b-P0A implementation; new exact-SHA reviewed P1
    # entries, ONE per variant): P2-AB2b-P0A V1/V3/V2 single-word f00/f10
    # differential on the exact 192-word B8 ELF.  Each variant differs from
    # B8 by exactly one descriptor word and has its own new ELF SHA +
    # filename + template contract + NEW per-variant plan (Q93: plan node
    # binds the ELF filename/marker/contract, so B8 plan 97540bcb… is NOT
    # reused); geometry/windows/input/expected are identical to B8.  Same 18
    # policy findings as B8 (ISA_CTRL_UNVERIFIED d4c/06 x2 + ISA_SYNC_
    # UNVERIFIED x16) -> waived=18 per variant; --no-waiver still FAIL 18.
    # No old waiver/SHA entry changed.  Device NOT RUN; V2 DEFERRED.
    '71789d7c80abd8c792375f9365d161472fd8b300e9703fd032def86fd7108f4e':
        'artifacts/xmnpu/p2gemm_static/ab2b_p0a_v1/probe_ProbeAb2bB8M8K8N512F32_71789d7c80.elf (P2-AB2b-P0A-V1: B8 192-word ELF with only B f00 word[49] 0xF000000000000010->0xF00000000001B010, B box8 / window 0x8000, K=8, dispatch=1, NEW plan tma_ab2b_p0a_v1_m8k8n512.xkg sha256=20c0c45d…; waived=18 policy findings; device NOT RUN; review notes/xmnpu-p2-ab2b-p0a-p0d.md; guard §9.65f)',
    '1e813f8274ffdd5315de0597b2445cab089e6073e0aa20e3114db4542de39592':
        'artifacts/xmnpu/p2gemm_static/ab2b_p0a_v3/probe_ProbeAb2bB8M8K8N512F32_1e813f8274.elf (P2-AB2b-P0A-V3: B8 192-word ELF with only A f00 word[34] 0xF00000000001B010->0xF000000000000010, B box8 / window 0x8000, K=8, dispatch=1, NEW plan tma_ab2b_p0a_v3_m8k8n512.xkg sha256=13ca7a42…; waived=18 policy findings; device NOT RUN; review notes/xmnpu-p2-ab2b-p0a-p0d.md; guard §9.65f)',
    '5a6cbdfc8e168309505d26bc37665c640a6367c3e2c734a6afd6d1431b8afcb4':
        'artifacts/xmnpu/p2gemm_static/ab2b_p0a_v2/probe_ProbeAb2bB8M8K8N512F32_5a6cbdfc8e.elf (P2-AB2b-P0A-V2: B8 192-word ELF with only C f10 word[154] 0xF100000000001006->0xF10000000000100C (C_SETUP mode 3->6 per Q88; mode 6 may read a 24-word C_SETUP, f10 semantics inferred -> DEFERRED / NOT SCHEDULABLE), B box8 / window 0x8000, K=8, dispatch=1, NEW plan tma_ab2b_p0a_v2_m8k8n512.xkg sha256=141f1609…; waived=18 policy findings; device NOT RUN; review notes/xmnpu-p2-ab2b-p0a-p0d.md; guard §9.65f)',
    # 2026-12-29 (offline AB2b-W2 implementation; new exact-SHA reviewed P1
    # entry): P2-AB2b-W2 single-variable isolation probe.  B box rows=8
    # (0x4000 B), B window 0x8000, K=1 single round, 128 words, 6 args
    # (3 TMA + 3 u32:0), dispatch=2.  Policy-only findings:
    # ISA_CTRL_UNVERIFIED(d4c/06 x2) + ISA_SYNC_UNVERIFIED x9 (sync4 x1 +
    # sync7 + sync3 + six stock suffix syncs) = 11 waived (same count as
    # AB2a: one sync4 only, unlike B8's eight).  --no-waiver still FAIL 11.
    # No old waiver/SHA/contract entry or guard threshold was changed.
    # Device: W2 FAIL 20261229_011000 (row-shift); W3 PASS 20261229_020500
    # (H1 both_shift_plus1); W4a PASS 20261229_031000 (dispatch=8).  Same ELF.
    '1b34824c652308daf280cb72bca5183ac94d4768bf518ed68ccb3b79dd2aa91b':
        'artifacts/xmnpu/p2gemm_static/ab2b_w2/probe_ProbeAb2bW2D2K1N512F32_1b34824c65.elf (P2-AB2b-W2/W3/W4a shared ELF: 3-descriptor DemoAdd, B box rows=8 / 0x4000 B, B window 0x8000, A/C windows and geometry + f00/f10 unchanged, K=1 128 words; W2 dispatch=2 row0+row1 4096 B device FAIL 20261229_011000; W3 dispatch=2 sentinel device PASS 20261229_020500; W4a dispatch=8 all-8-rows 16384 B device PASS 20261229_031000; waived=11 policy findings; review notes/xmnpu-p2-ab2b-w2.md/w3.md/w4a.md; guard §9.65b)',    "5b6e4d8716639b80f82175ed87b7053b02f7722eed84237cf4ba732136d8fa7f":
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
    # policy-only findings to waive.  P-L1-pack (f339c713...) is reviewed
    # NOT here: v1 device-FAILED 07:05 and v2 (1cf3a633...) device-FAILED
    # 08:32, both in DEVICE_FAILED_ELF_SHA256.  The multi_tma_pass_v2
    # template contract was withdrawn; any fallback (e.g. one graph node
    # per pass) needs a new ELF, new SHA and a fresh static review.
    '6502085dd8f78a51cc0e60b8126d295fb33d1b1cd29bd849a52f6763d8a22ba2':
        'artifacts/xmnpu/p2probes/probe_aluLoopProbe_6502085dd8.elf (kc-elem task-75 P-M1-loop aluLoopProbe counter-loop probe; 48 instr/1696B; guard review 2026-12-22: 0 ERROR/0 WARN, only INFO CFG_SEMANTICS_ASSUMPTION; approved probe-only with pm1_alu_loop.xkg len=8 block=128 dispatch=1; device PASS 1x 2026-12-22 06:19, out sha256 ed2e2707...8384e, evidence artifacts/xmnpu/p2probes/device_pm1.log; notes/xmnpu-p2-probes.md §3.1/§4.2)',
    # kc-elem task-75 P-L1-pack v1 (f339c713…): device FAIL 2026-12-22 07:05.
    # Removed from the reviewed whitelist and listed in
    # DEVICE_FAILED_ELF_SHA256 above; it is a hard, non-waivable rejection.
    # --- task-75 row-fallback single-pass ELFs (kc-elem; guard review
    # kc-guard2 2026-12-22, notes/xmnpu-guard.md §9.32/§9.33) ---
    # Emit reproduced by tools/xmnpu_p2_rowfallback.py; preflight PASS (0
    # errors) for both plans with --allow-waiver --template-policy; both
    # combinations then passed ONE device run each (2026-12-22 09:51/09:53,
    # lead-approved window; bit-exact, out sha256 5dd41c78…dd8; evidence
    # artifacts/xmnpu/p2probes/device_rf_scalar_out.bin/.log and
    # device_rf_rowparam_out.bin/.log).
    # row_affine uses the stock TileIR v1 affine body shape (T=8 only);
    # row_param adds T=9 param loads and is bound to the separate exact-SHA
    # contract tileir_pointwise_v1_rowparam (only that SHA auto-selects it).
    # Findings are policy-only: ISA_CTRL_UNVERIFIED(d4c/06 x2) +
    # ISA_SYNC_UNVERIFIED (row_affine x11, row_param x11).
    'd356818794d4d176921dab6b953a794fae00ea3f86348543040986c5e927114c':
        'artifacts/xmnpu/p2probes/row_affine_f32_w256.elf (kc-elem task-75 row fallback scalar; guard review kc-guard2; size=2480, 1 kernel tile_7c787be4d3, 144 words, ps=9/suf=86; plan pl1_row_scalar.xkg sha256 7aaf2bc9…379d; 4 row nodes sharing this ELF; preflight PASS 0 errors, template-policy tileir_pointwise_v1 PASS waived=11; device PASS 1x 2026-12-22 09:51, out sha256 5dd41c78…dd8, 1024/1024 bit-exact; notes/xmnpu-guard.md §9.32)',
    'c25b43fba28c74cd3257524aba5a2b985c1caa09b1a4bd54197408245e78cac9':
        'artifacts/xmnpu/p2probes/row_param_affine_f32_w256.elf (kc-elem task-75 row fallback rowparam; guard review kc-guard2; size=2352, 1 kernel tile_7148b066d6, 128 words, ps=0/suf=79; plan pl1_row_param.xkg sha256 f8531119…6f95 + p.bin sha256 f2341617…fd5e; 4 row nodes with subbuf p__rR; preflight PASS 0 errors after v1_rowparam extension; template-policy tileir_pointwise_v1_rowparam PASS waived=13; device PASS 1x 2026-12-22 09:53, out sha256 5dd41c78…dd8, 1024/1024 bit-exact; notes/xmnpu-guard.md §9.32)',
    # --- GC row_fallback wrappers (kc-elem GC integration; guard review
    # kc-guard2 2026-12-22, notes/xmnpu-guard.md §9.33) ---
    # GC wraps the same row-view TileFuncs with module name tileir.mida (the
    # probe wrappers use row_fallback_p2.mida): .k_text/.k_abi/.k_info/.k_arg
    # are byte-identical to the probe ELFs above; only .strtab length,
    # .symtab st_name offsets and e_shoff differ (ELF 8 B smaller).  For the
    # two device-PASSed combinations this exact-SHA enrollment is the device
    # evidence mapping of identical kernel bytes; the GC wrapper itself was
    # not separately run on device.  The f16→u8 rowparam recipe has NOT run
    # on device and stays outside the template grammar (same boundary as the
    # c31 wide ELF 4d0c1f00…6969).
    '9028b0fa9509f2a37da2389824df9b2e499f8407c3bf16ba9fca87ac198583e7':
        'GC tile_7c787be4d3bf.elf (kc-elem GC row_fallback scalar; guard review kc-guard2; size=2472, 1 kernel tile_7c787be4d3; kernel .k_text 1152 B == device-PASS probe d3568187…114c; plan sha256 7d992626…726b; preflight/template-policy tileir_pointwise_v1 PASS waived=11; device evidence mapping only (GC wrapper NOT RUN); notes §9.33)',
    'c87ec5695e57978c930896f5e5c222276d983aad0ccb76e31184badef60051e9':
        'GC tile_7148b066d648.elf (kc-elem GC row_fallback rowparam; guard review kc-guard2; size=2344, 1 kernel tile_7148b066d6; kernel .k_text 1024 B == device-PASS probe c25b43fb…cac9; plan sha256 84d8f049…db30; preflight/template-policy tileir_pointwise_v1_rowparam PASS waived=13; device evidence mapping only (GC wrapper NOT RUN); notes §9.33)',
    '170d58efa0102dded1311b322d3cd123ae572ca0f683ea38be0234debe3a11b8':
        'GC tile_fc6903def60a.elf (kc-elem GC row_fallback f16-in+f32-rowparam+u8-out; guard review kc-guard2; size=2472, 1 kernel tile_fc6903def6; kernel .k_text 1152 B == reviewed c31 wide tile_755d2fda1724.elf 4d0c1f00…6969; plan sha256 c4757c35…82de; device NOT RUN; plain --allow-waiver PASS but --template-policy still TEMPLATE_* (756/0c, d40/00 NOP, mixed load b4) exactly like c31; policy-only ISA_CTRL x2 + ISA_SYNC x11; notes §9.33)',
    # --- task-98 reduce_anyd_v1 (kc-elem task-97 device-candidate subset;
    # guard review kc-guard2 2026-12-22, notes/xmnpu-guard.md §9.40) ---
    # Eight deterministic GC+TilIR reduce_anyd plans (C=1/2/Rb=2, f16/f32,
    # sum/mean/max/min, tail=0/24/408/511).  Every kernel .k_text was
    # verified against manifest unique_kernels; 3 unique texts (7 of 16
    # kernel names: 55765b18…/15f2b548…/616f0b10…) are byte-identical to the
    # already-enrolled task-56 tile_reduce kernels, the other 8 unique texts
    # (9 names) are the reviewed tile_reduce generator's load/fill/combine/
    # final bodies (no new ISA opcodes; only the known stock d4c/06 and
    # d4c/d60 sync policy variants).  Each ELF's sibling recipe replays
    # byte-exactly through xmnpu_tileir.elf_bytes_for_funcs; a fresh
    # --emit-device-subset re-emit reproduced all 49 files byte-identically
    # (including plans/inputs/expected/recipes).  Exact-SHA enrollment only:
    # plain `--allow-waiver` (template_policy=False) PASS is expected;
    # `--no-waiver` stays fail-closed (policy findings ISA_CTRL_UNVERIFIED
    # d4c/06 + ISA_SYNC_UNVERIFIED); `--template-policy` still FAILs with
    # TEMPLATE_BODY/TEMPLATE_SYNC because tileir_pointwise_v1 does not cover
    # reduce kernels (productization gap, notes/xmnpu-guard.md §9.40 step 4).
    # Any modified ELF has a different digest, so it loses the baseline
    # policy waiver AND still hits the dynamic tile_<12hex>.elf provenance
    # gate.  Plans are NOT separately SHA-pinned (their policy findings
    # inherit the waived ELF report).
    # Device NOT RUN at enrollment (needs lead window); instrumented tail
    # copy2d dst offsets w_last*ea are 1952 B (tail24 f32) / 208 B (min f16
    # tail) — both 16 B aligned, enforced compile-time by kc-elem E_ALIGN.
    '4a0e22feeaa3446e1a5d7d7230411b23a18bfa34b8ad8137d362bef654673afa':
        'artifacts/xmnpu/p2reduce/device_candidates/tile_01030a01da8b.elf (kc-elem task-97 reduce_anyd_v1; case c1_min_f16_tail R=3,D=104,f16,min->f32,tail=408; guard review kc-guard2; size=6016, 3 kernels tile_66684bb135+tile_4f37ccd753+tile_9d0ad85acd; re-emitted byte-identical via test_xmnpu_reduce_anyd.py --emit-device-subset; recipe replay byte-exact; policy-only ISA_CTRL_UNVERIFIED(d4c/06) + ISA_SYNC_UNVERIFIED; device NOT RUN; notes/xmnpu-guard.md §9.40)',
    '2405efb07e5b4f2097065800e4e2e10b0639954263d1af6b46648f389317c0a2':
        'artifacts/xmnpu/p2reduce/device_candidates/tile_63ea5a9f2029.elf (kc-elem task-97 reduce_anyd_v1; case c2_sum_f32 R=4,D=1024,f32,sum->f32,C=2; guard review kc-guard2; size=6016, 3 kernels tile_f1f6acc849+tile_c5a3e68e98+tile_9d0ad85acd; re-emitted byte-identical; recipe replay byte-exact; policy-only ISA_CTRL_UNVERIFIED(d4c/06) + ISA_SYNC_UNVERIFIED; device NOT RUN; notes/xmnpu-guard.md §9.40)',
    '52ee9fdbb8d769bf150a35e8fffbd5bc9687a09a131868b5f53d934c6f82c609':
        'artifacts/xmnpu/p2reduce/device_candidates/tile_75c5e1414e8a.elf (kc-elem task-97 reduce_anyd_v1; case c2_sum_tail_outf16 R=2,D=513,f32,sum->f16,tail=511; guard review kc-guard2; size=6016, 3 kernels tile_013d70f524+tile_c5a3e68e98+tile_6403072d5f; re-emitted byte-identical; recipe replay byte-exact; policy-only ISA_CTRL_UNVERIFIED(d4c/06) + ISA_SYNC_UNVERIFIED; device NOT RUN; notes/xmnpu-guard.md §9.40)',
    '7f994669a3cb8321879af787dc82f80b489a4f0bbb70e4ab8c44e2c8f81613e3':
        'artifacts/xmnpu/p2reduce/device_candidates/tile_9f61fa0300b5.elf (kc-elem task-97 reduce_anyd_v1; case c1_sum_f32 R=1,D=512,f32,sum->f32,C=1; guard review kc-guard2; size=4568, 2 kernels tile_94dc34bd49+tile_9d0ad85acd; re-emitted byte-identical; recipe replay byte-exact; policy-only ISA_CTRL_UNVERIFIED(d4c/06) + ISA_SYNC_UNVERIFIED; device NOT RUN; notes/xmnpu-guard.md §9.40)',
    '8de7d554af8ece6933a15b02c39319800781f05b7bb46aae838909aaaea9e2a7':
        'artifacts/xmnpu/p2reduce/device_candidates/tile_9c3cf5b0eef5.elf (kc-elem task-97 reduce_anyd_v1; case c1_f16in_sum R=4,D=512,f16,sum->f32,C=1; guard review kc-guard2; size=4568, 2 kernels tile_789a7113b1+tile_9d0ad85acd; re-emitted byte-identical; recipe replay byte-exact; policy-only ISA_CTRL_UNVERIFIED(d4c/06) + ISA_SYNC_UNVERIFIED; device NOT RUN; notes/xmnpu-guard.md §9.40)',
    '99b9febe8d9ddc001fe749d37c25402163ee266b2f0e822801d64ed92084a486':
        'artifacts/xmnpu/p2reduce/device_candidates/tile_b95fe694f94b.elf (kc-elem task-97 reduce_anyd_v1; case c2_max_f32_tail24 R=4,D=1000,f32,max->f32,tail=24 + fill/tail copy; guard review kc-guard2; size=7464, 4 kernels tile_a09ba07e00+tile_0506e13125+tile_83815a1259+tile_9d0ad85acd; tail copy2d dst off=1952 B (%16==0); re-emitted byte-identical; recipe replay byte-exact; policy-only ISA_CTRL_UNVERIFIED(d4c/06) + ISA_SYNC_UNVERIFIED; device NOT RUN; notes/xmnpu-guard.md §9.40)',
    'f42c6864c59b44ca776d22589245e094827e4dab9f3d88681df92ac9976b453a':
        'artifacts/xmnpu/p2reduce/device_candidates/tile_fbc672974f9b.elf (kc-elem task-97 reduce_anyd_v1; case c2_mean_f16 R=7,D=1024,f16,mean->f32,C=2; guard review kc-guard2; size=6016, 3 kernels tile_e5baa9bb81+tile_c5a3e68e98+tile_f5959df29c; re-emitted byte-identical; recipe replay byte-exact; policy-only ISA_CTRL_UNVERIFIED(d4c/06) + ISA_SYNC_UNVERIFIED; device NOT RUN; notes/xmnpu-guard.md §9.40)',
    # task-101: old rb2 unbanded ELF 21a181ab… was REMOVED from this table
    # and moved to DEVICE_FAILED_ELF_SHA256 (device FAIL: R=600 tile_reduce
    # body tile_d9d265f3b7, notes §9.41).  Its replacement banded ELF below
    # contains the reviewed rows=4 reduce kernel (text identical to
    # tile_63ea5a9f2029) + the same pointwise final kernel tile_b9deadd777.
    '63c97285577acb46b827ffc2f7cd66e25f09cf77c083796797497a72467b670f':
        'artifacts/xmnpu/p2reduce/device_candidates/tile_1179fe1d8031.elf (kc-elem task-97 reduce_anyd_v1 banded rb2; case rb2_sum_f32 R=600,D=512,f32,sum->f32,Rb=2,band_rows=4,max_r_per_node=7,150 bands; guard review kc-guard2 task-101; size=4568, 2 kernels tile_f1f6acc849 reduce rows=4 + tile_b9deadd777 final pointwise rows=2; recipe replay byte-exact; row-banded replacement for device-FAILED old rb2 ELF 21a181ab…/R=600; policy-only ISA_CTRL_UNVERIFIED(d4c/06) + ISA_SYNC_UNVERIFIED; device NOT RUN; notes/xmnpu-guard.md §9.41)',
    # --- REVOKED 2026-12-23 08:24: the P-G1 gemm_probe_f32 probe ELF
    # 9b1b771b… and K=1/2/3 plans (463ccf1e…/7749646a…/29fbb9ae…) are
    # recorded device failures / frozen companions: the approved count=1
    # single window (2026-12-23 08:14) FAILED (runner rc=8,
    # LaunchGraphAsync=0 then StreamSync=10/DeviceSync=10 3806.604 ms, no
    # output; device healthy); count=2/3 were NOT run but share the same
    # failed ELF and loop/sync skeleton and are frozen too.  They must never
    # be re-enrolled here or in TEMPLATE_ELF_CONTRACTS / TEMPLATE_CONTRACTS;
    # the structural contract/checker is kept only as forensic reference.
    # notes/xmnpu-guard.md §9.45.
    # --- REVOKED 2026-12-22 21:55: the P-L2a v3a tma_loop_v3a probe ELF
    # 7d922e37… and plan 1355c70c… are recorded device failures (runner
    # rc=8, LaunchGraphAsync=0 then StreamSync=14/DeviceSync=14 12.070 ms,
    # no output; control PASS; notes §9.44) and are rejected via
    # DEVICE_FAILED_ELF_SHA256 / DEVICE_FAILED_PLAN_SHA256.  They must never
    # be re-enrolled here or in TEMPLATE_ELF_CONTRACTS / TEMPLATE_CONTRACTS;
    # the structural contract/checker is kept only as forensic reference.
    # --- REVOKED 2026-12-22 15:53: the P-L2a v2a tma_loop_v2a probe ELF
    # 3c46ba06… and corrected plan cbfbe116… are recorded device failures
    # (c buffer all zero; runner healthy; notes §9.38) and are rejected via
    # DEVICE_FAILED_ELF_SHA256 / DEVICE_FAILED_PLAN_SHA256.  They must never
    # be re-enrolled here or in TEMPLATE_ELF_CONTRACTS / TEMPLATE_CONTRACTS;
    # the structural contract/checker is kept only as forensic reference.
    # The old plan 3cc7c0dd… was withdrawn before any device run
    # (WITHDRAWN_PLAN_SHA256).
    # --- REVOKED 2026-12-22 12:18 (task-92 follow-up): the P-L2a
    # tma_loop_v1 probe ELF 3bc935fe… and plan 1630b95a… are recorded device
    # failures (2026-12-22 12:15: c buffer all zero, runner healthy; notes
    # §9.36) and are rejected via DEVICE_FAILED_ELF_SHA256 /
    # DEVICE_FAILED_PLAN_SHA256.  They must never be re-enrolled here or in
    # TEMPLATE_ELF_CONTRACTS / TEMPLATE_CONTRACTS.  The earlier 9f5e68ad…
    # probe was never registered (historical only).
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
    # task-127 (lead, 2026-12-23 17:33): int8 plan token split.  The stock
    # Quant_* kernel lives in quantraw/quant.elf (sha256 72771588…, already in
    # BASELINE_ELF_SHA256); kernels/quant.elf (sha256 cfe94bbb…) keeps the
    # quant_u8/quant_i8 kernel under the bare `quant.elf` token.  Two basenames
    # are required because a flat device ELF dir cannot hold both files under
    # one name.  This is a name alias, not a waiver: the resolved file still
    # goes through sha256/kernel validation.
    "quant_stock.elf": "artifacts/xmnpu/quantraw/quant.elf",
    "int8_quant_dd.elf": "artifacts/xmnpu/kernels/int8_quant_dd.elf",
}

BASELINE_PLAN_SHA256 = frozenset({
    # task-115 (lead, 2026-12-23): NEW-SHA enrollment after the dsmem/.bss
    # root cause.  gemm_static K1/K2/K3 are the static unfolded probes
    # (bss=0x20000 each).  Policy-only ISA_CTRL/SYNC findings are waived via
    # the REVIEWED_P1_ELF_SHA256 entries; no device window has run yet.
    'eae140cac6cac31a43914b49f57eb8cc4cfafcfdf8ee11f9a08760d8c34ed7ec',  # gemm_static K1
    '255b4d5ba874865553a02ad5a30cec70414e529e8924017a55de7622e4a86490',  # gemm_static K2
    '29fa48980bb0f827c9522f33e543c2058e01a43f722a7fd27e2d3aa64460dd6c',  # gemm_static K3
    # task-116/new (lead, 2026-12-23 13:15): reviewed S1/S2/v5-static8 plans.
    # The earlier task-115 K1/K2/K3 plans above are SUPERSEDED (device must not
    # run them).  loop8 plan ce79ab0e… is intentionally NOT enrolled.
    '854c393cacd5b93901aed496df096c21539c5eae9544545c04bad4bf990f39a5',  # tmaloop v5 static8
    # 2026-12-23 15:00 (guard §9.52, review notes/xmnpu-guard-review-v5safe.md):
    # v5safe static chain plans N=1..8; device NOT RUN; chain1 then chain2 only
    # after PASS.  plan-SHA waiver can mask unregistered-ELF policy findings;
    # window scripts must independently pin ELF/plan/input/expected full SHAs.
    '258069f47d6acd71a333565a0704cdc456e028fed8bf2416e64d61470aa25e4d',  # v5safe chain1
    'd93ea5d1070cd4e98b3d0c9625d0490d37e155f6f56e83d34ba6842b74553454',  # v5safe chain2
    'fe9c24337f26e9dab325ba554a87f686b82e9bacb137c1571c5fe581b12600a8',  # v5safe chain3
    '7ac92710ec6936612c3a7742c550f6fb48e2057cfae82a085893100a828d9610',  # v5safe chain4
    '0ff789b53a82a3a3c3ef51ec1cce17d1309bdf4da5db3a46df8b60ecbb0afd46',  # v5safe chain5
    '59f44c66fa0b7fae70a511316be643227d38bc1d9d8da395964c268a02790320',  # v5safe chain6
    '40b4f9b4637316bfff68d3a28822cf7ab748809483600f04cca7e2c5d4eda5e0',  # v5safe chain7
    '1155d3ab0c205ce84f30a3d958cc592aed7a55773dc230a6c0a10abba1b8c27a',  # v5safe chain8
    # 2026-12-23 17:56 (guard §9.56, review notes/xmnpu-guard-review-gemm-s1x.md):
    # P-G1-S1d–S1g single-variable probes; device NOT RUN.  Window scripts
    # independently pin ELF/plan/input/expected full SHAs.
    '59ce896016da9b3475f8ed63b9edf21f2044d07296683d2c180125db935b2c5f',  # s1d
    '68400c3bf967a5e3faf900709caaacd8b7878bd8d536830ad21926bed1f6c775',  # s1e
    '17513d04e29046989618e98070a20d24acf6c99cabc784f894c0b7d5f0ba8a74',  # s1g
    # 2026-12-23 18:40 (guard §9.58, review notes/xmnpu-guard-review-gemm-s1h.md):
    # P-G1-S1h all-8-row writeback plan; device NOT RUN.  Window script pins
    # ELF/plan/input/expected/meta full SHAs independently.
    '4378ad87350f29387e84dfae760317eac8504dcb8dbe0c4e87d672a3bff5047b',  # s1h
    # 2026-12-24 04:40 (guard §9.61, review notes/xmnpu-guard-review-gemm-s1i.md):
    # P-G1-S1i fixed independent 8-row plan; device NOT RUN.  Window script
    # pins ELF/plan/input/expected/meta full SHAs independently.
    'cba8309f90cedbe647b5c1f831f4830308d408f47851e30a9d92cd6e0e1b28aa',  # s1i
    # 2026-12-24 05:13 (guard §9.62, review notes/xmnpu-guard-review-gemm-ab0.md):
    # P-G1-AB0 true A*B plan; device NOT RUN.  Window script must pin
    # ELF/plan/input/expected/meta SHAs independently and compare only
    # out[0:6144] (rows 0..2); C rows 3..7 are undefined.
    '070012066df3340af3100b14c3b7d7604b1b0991787514c34bb3625881f5e226',  # ab0
    # 2026-12-24 06:35 (guard §9.63, review notes/xmnpu-guard-review-gemm-ab1a.md):
    # P-G1-AB1a A-window uniform plan; device NOT RUN.  Window script must
    # pin ELF/plan/input/expected/meta SHAs independently and compare all
    # 8 rows (out[0:16384]); C rows 0..7 are all written.
    'af07251ac636c0af3e2f62cc7d0356cdae748a9b35fc3e14b1462ce4b6cf3e45',  # ab1a
    # 2026-12-24 07:10 (guard §9.64, review notes/xmnpu-guard-review-gemm-ab1b.md):
    # P-G1-AB1b K=7 static accumulation plan; device NOT RUN.  Window script
    # must pin ELF/plan/input/expected/meta SHAs independently and compare all
    # 8 rows (out[0:16384]); all 8 C rows are written.
    '32f90eb3312097e0157f8f7edf4c694cfbb4a89effd08e9c2d2d766d6a7a9135',  # ab1b
    # 2026-12-24 08:10 (guard §9.65, review notes/xmnpu-guard-review-gemm-ab2.md):
    # P-G1-AB2a 3-descriptor DemoAdd plan; device NOT RUN.  Window script must
    # pin ELF/plan/input/expected/meta SHAs independently, verify the
    # pre-packed A/B layout, and compare all 8 rows (out[0:16384]).
    'ac50c5c53aff34feed7c3c5f92c9560b72b9afae11b88ff889c349c3c87814ed',  # ab2a
    # 2026-12-23 16:10 (guard §9.53, review notes/xmnpu-guard-review-gemm-s1c.md):
    # P-G1-S1c a/b/c single-window contrast plans; a PASS, b/c FAIL (frozen
    # §9.54/§9.55); one window each.  Plan-SHA waiver can mask unregistered
    # ELF policy findings; window scripts independently pin all SHAs.
    '64455650786f2ef19c072f68962bfdfd12b2d2b3a83fbbe9b23830c5951db651',  # s1c a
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
    # task-95: Exact-First int8 conv ELF (exactconv_int8.elf) builder
    # provenance.  The fixed filename may hold any model-union spec set, so
    # membership is proven by replaying EO.build_elf_bytes from names; a
    # mismatch must never be hidden by a baseline SHA waiver.
    "ELF_EXACTCONV_PROVENANCE_MISMATCH",
    # task-95: two-kernel int8 chain ELF (int8_kernels.elf: merge s32 +
    # dd_requant u8).  The fixed filename is accepted only when the kernel
    # set/order, byte-exact IK.build_elf_bytes replay and reviewed SHA-256
    # pin all match (notes §9.39).  Any mismatch is never waivable.
    "ELF_INT8_KERNELS_PROVENANCE_MISMATCH",
    # task-105: strict DD quant ELF (int8_quant_dd.elf, kc-conv2
    # xmnpu_int8_quant_dd.py).  The fixed module/kernel/filename, kernel text
    # length, byte-exact QD.build_elf_bytes replay and reviewed SHA-256 pin
    # must all match (notes §9.42); any mismatch is never waivable.
    "ELF_QUANT_DD_PROVENANCE_MISMATCH",
    # task-75/P-L1 (+task-85): an ELF or plan with a recorded device failure
    # (P-L1 v1 f339c713… / v2 1cf3a633…; plans pl1_desc_pack*.xkg) must stay
    # rejected even under --allow-waiver / --template-policy / baseline SHA
    # enrollment.
    "ELF_DEVICE_FAIL_RECORDED",
    "PLAN_PL1_DEVICE_FAILED",
    "PLAN_WITHDRAWN",
    # task-92: tma_loop_v1 (P-L2a) fixed-ELF plan invariants: exactly 2 TMA
    # descriptors (A slot0/C slot2, box<=512, p3 512,1,1,1), u64 count in
    # arg slot4 matching TMA rows 1..4, buffers >= count*512*4, fixed launch
    # attrs.  A plan SHA waiver must never hide them.
    "PLAN_TMA_LOOP_ARGS",
    "PLAN_TMA_LOOP_TMA",
    "PLAN_TMA_LOOP_COUNT",
    "PLAN_TMA_LOOP_BUFFER",
    "PLAN_TMA_LOOP_LAUNCH",
    "PLAN_TMA_LOOP_ELF",
    # task-93: tma_loop_v2a (P-L2a v2a) fixed-ELF plan invariants: exactly
    # 2 TMA descriptors (A gid0/slot0, C gid1/slot2, box 512), u64 count in
    # arg slot4 matching TMA rows 1..8, buffers >= count*512*4, fixed launch
    # attrs.  A plan SHA waiver must never hide them.
    "PLAN_TMA_LOOP_V2A_ARGS",
    "PLAN_TMA_LOOP_V2A_TMA",
    "PLAN_TMA_LOOP_V2A_COUNT",
    "PLAN_TMA_LOOP_V2A_BUFFER",
    "PLAN_TMA_LOOP_V2A_LAUNCH",
    "PLAN_TMA_LOOP_V2A_SHA",
    # task-105: tma_loop_v3a (P-L2a v3a) fixed-ELF plan invariants: exactly
    # 2 TMA descriptors (A gid0/slot0, C gid1/slot2, f32 fmt3, box 512,
    # fixed rows 2, P2/P3=[512,2,1,1]), u64 count=2 in arg slot4, buffers
    # >= 2*512*4, fixed launch attrs, and the exact pinned plan SHA.  A plan
    # SHA waiver must never hide them.
    "PLAN_TMA_LOOP_V3A_ARGS",
    "PLAN_TMA_LOOP_V3A_TMA",
    "PLAN_TMA_LOOP_V3A_COUNT",
    "PLAN_TMA_LOOP_V3A_BUFFER",
    "PLAN_TMA_LOOP_V3A_LAUNCH",
    "PLAN_TMA_LOOP_V3A_SHA",
    # task-105 item3: gemm_probe_f32 (P-G1) fixed-ELF plan invariants (retired
    # after the count=1 device FAIL 2026-12-23 08:14, notes §9.45; kept
    # non-waivable for forensic synthetic-plan checks and any old plan):
    # exactly 3 args (TMA A inp gid0 fmt3 p1=[512,4,1], TMA C out gid1 fmt3
    # p1=[512,1,1], u64 count K in 1..3 matching the SHA-pinned plan count),
    # buffers declared/distinct/inp>=8192/out>=2048, fixed launch attrs, and
    # exactly one of the three pinned plan SHAs.  A plan SHA waiver must
    # never hide them.
    "PLAN_GEMM_PROBE_ARGS",
    "PLAN_GEMM_PROBE_TMA",
    "PLAN_GEMM_PROBE_COUNT",
    "PLAN_GEMM_PROBE_BUFFER",
    "PLAN_GEMM_PROBE_LAUNCH",
    "PLAN_GEMM_PROBE_SHA",
    # kc-guard3 (2026-12-24): P-G1-S1i exact-SHA fixed 8-row independent
    # probe plan invariants (review notes/xmnpu-guard-review-gemm-s1i.md;
    # device NOT RUN).  A plan SHA waiver must never hide them.
    "PLAN_GEMM_STATIC_S1I_ARGS",
    "PLAN_GEMM_STATIC_S1I_TMA",
    "PLAN_GEMM_STATIC_S1I_U32",
    "PLAN_GEMM_STATIC_S1I_BUFFER",
    "PLAN_GEMM_STATIC_S1I_LAUNCH",
    "PLAN_GEMM_STATIC_S1I_SHA",
    # kc-guard3 (2026-12-24): P-G1-AB0 true A*B probe plan invariants
    # (review notes/xmnpu-guard-review-gemm-ab0.md; device NOT RUN).  A plan
    # SHA waiver must never hide the 4-arg/TMA/buffer/launch/SHA contract.
    "PLAN_GEMM_AB0_ARGS",
    "PLAN_GEMM_AB0_TMA",
    "PLAN_GEMM_AB0_U32",
    "PLAN_GEMM_AB0_BUFFER",
    "PLAN_GEMM_AB0_LAUNCH",
    "PLAN_GEMM_AB0_SHA",
    # kc-guard3 (2026-12-24): P-G1-AB1a A-window 4-byte uniform broadcast
    # plan invariants (review notes/xmnpu-guard-review-gemm-ab1a.md; device
    # NOT RUN).  A plan SHA waiver must never hide the 4-arg/TMA/buffer/
    # launch/SHA contract or the 8-row (16384 B) compare scope.
    "PLAN_GEMM_AB1A_ARGS",
    "PLAN_GEMM_AB1A_TMA",
    "PLAN_GEMM_AB1A_U32",
    "PLAN_GEMM_AB1A_BUFFER",
    "PLAN_GEMM_AB1A_LAUNCH",
    "PLAN_GEMM_AB1A_SHA",
    # kc-guard3 (2026-12-24): P-G1-AB1b K=7 static accumulation plan
    # invariants (review notes/xmnpu-guard-review-gemm-ab1b.md; device NOT
    # RUN).  A plan SHA waiver must never hide the 4-arg/TMA/buffer/launch/
    # SHA contract or the 8-row (16384 B) compare scope.
    "PLAN_GEMM_AB1B_ARGS",
    "PLAN_GEMM_AB1B_TMA",
    "PLAN_GEMM_AB1B_U32",
    "PLAN_GEMM_AB1B_BUFFER",
    "PLAN_GEMM_AB1B_LAUNCH",
    "PLAN_GEMM_AB1B_SHA",
    # kc-guard3 (2026-12-24): P-G1-AB2a 3-descriptor DemoAdd plan invariants
    # (review notes/xmnpu-guard-review-gemm-ab2.md; device NOT RUN).  A plan
    # SHA waiver must never hide the 6-arg/3-TMA/subuf-layout/buffer/launch/
    # SHA contract or the 8-row (16384 B) compare scope.
    "PLAN_GEMM_AB2A_ARGS",
    "PLAN_GEMM_AB2A_TMA",
    "PLAN_GEMM_AB2A_U32",
    "PLAN_GEMM_AB2A_BUFFER",
    "PLAN_GEMM_AB2A_LAUNCH",
    "PLAN_GEMM_AB2A_SHA",
    "PLAN_GEMM_AB2A_LAYOUT",
    # kc-guard4 (2026-12-28): P2-TMA-Probe-A candidate A (B box rows=2 on
    # the exact AB2a ELF, single block dispatch=1; review notes/
    # xmnpu-p2-tma-probe-a.md; device NOT RUN).  New exact plan SHA; a plan
    # SHA waiver must never hide the 6-arg/3-TMA/B-box2/A-C-box1/buffer/
    # launch/ELF-SHA contract.
    "PLAN_TMA_PROBE_A_SHA",
    "PLAN_TMA_PROBE_A_ELF_SHA",
    "PLAN_TMA_PROBE_A_ARGS",
    "PLAN_TMA_PROBE_A_TMA",
    "PLAN_TMA_PROBE_A_U32",
    "PLAN_TMA_PROBE_A_BUFFER",
    "PLAN_TMA_PROBE_A_LAUNCH",
    "PLAN_TMA_PROBE_A_LAYOUT",
    # kc-elem (2026-12-28): P2-AB2b-B8 3-descriptor DemoAdd probe (B box
    # rows=8 / 0x4000 B, B window 0x8000, K=8 static unroll; review notes/
    # xmnpu-p2-ab2b-b8-implementation.md; device NOT RUN).  A plan-SHA
    # waiver must never hide the 6-arg/3-TMA/B-box8/B-window/A-C-window/
    # buffer/launch/ELF-SHA/single-block contract.
    "PLAN_AB2B_B8_SHA",
    "PLAN_AB2B_B8_ELF_SHA",
    "PLAN_AB2B_B8_ARGS",
    "PLAN_AB2B_B8_TMA",
    "PLAN_AB2B_B8_U32",
    "PLAN_AB2B_B8_BUFFER",
    "PLAN_AB2B_B8_LAUNCH",
    "PLAN_AB2B_B8_LAYOUT",
    # 2026-12-29: P2-AB2b-P0B C-box2 minimal plan-only probe on the exact
    # B8 ELF (C TMA 512,1,1 -> 512,2,1; ELF/windows/f10 untouched;
    # device NOT RUN).  A plan-SHA waiver must never hide the 6-arg/3-TMA/
    # B-box8/C-box2/A-box1/window/buffer/launch/ELF-SHA/single-block
    # contract.
    "PLAN_AB2B_P0B_SHA",
    "PLAN_AB2B_P0B_ELF_SHA",
    "PLAN_AB2B_P0B_ARGS",
    "PLAN_AB2B_P0B_TMA",
    "PLAN_AB2B_P0B_U32",
    "PLAN_AB2B_P0B_BUFFER",
    "PLAN_AB2B_P0B_LAUNCH",
    "PLAN_AB2B_P0B_LAYOUT",
    # P2-AB2b-M8N: 8-node shared-B exact plan; exact plan/ELF SHA, per-node
    # args/TMA/u32/buffer/launch and full 28-line layout are non-waivable.
    "PLAN_AB2B_M8N_SHA",
    "PLAN_AB2B_M8N_ELF_SHA",
    "PLAN_AB2B_M8N_ARGS",
    "PLAN_AB2B_M8N_TMA",
    "PLAN_AB2B_M8N_U32",
    "PLAN_AB2B_M8N_BUFFER",
    "PLAN_AB2B_M8N_LAUNCH",
    "PLAN_AB2B_M8N_LAYOUT",
    # 2026-12-29: P2-AB2b-W2 single-variable isolation probe (B box rows=8,
    # B window 0x8000, K=1 single round, dispatch=2; device NOT RUN).  A
    # plan-SHA waiver must never hide the 6-arg/3-TMA/B-box8/B-window/A-C-
    # window/buffer/launch/ELF-SHA/single-block contract.
    "PLAN_AB2B_W2_SHA",
    "PLAN_AB2B_W2_ELF_SHA",
    "PLAN_AB2B_W2_ARGS",
    "PLAN_AB2B_W2_TMA",
    "PLAN_AB2B_W2_U32",
    "PLAN_AB2B_W2_BUFFER",
    "PLAN_AB2B_W2_LAUNCH",
    "PLAN_AB2B_W2_LAYOUT",
    # 2026-12-29: P2-AB2b-W3 nonlinear-sentinel probe on the reused W2 ELF
    # (identical geometry/windows/f00/f10/5 semantic lines; dispatch=2, K=1;
    # device NOT RUN).  A plan-SHA waiver must never hide the 6-arg/3-TMA/
    # B-box8/B-window/A-C-window/buffer/launch/ELF-SHA contract.
    "PLAN_AB2B_W3_SHA",
    "PLAN_AB2B_W3_ELF_SHA",
    "PLAN_AB2B_W3_ARGS",
    "PLAN_AB2B_W3_TMA",
    "PLAN_AB2B_W3_U32",
    "PLAN_AB2B_W3_BUFFER",
    "PLAN_AB2B_W3_LAUNCH",
    "PLAN_AB2B_W3_LAYOUT",
    # 2026-12-29: P2-AB2b-W4a dispatch=8 K=1 B-box8 full-8-row probe on the
    # reused W2 ELF (same geometry/windows/f00/f10; only dispatch=8 differs;
    # device NOT RUN).  A plan-SHA waiver must never hide the 6-arg/3-TMA/
    # B-box8/B-window/A-C-window/buffer/launch/ELF-SHA contract.
    "PLAN_AB2B_W4A_SHA",
    "PLAN_AB2B_W4A_ELF_SHA",
    "PLAN_AB2B_W4A_ARGS",
    "PLAN_AB2B_W4A_TMA",
    "PLAN_AB2B_W4A_U32",
    "PLAN_AB2B_W4A_BUFFER",
    "PLAN_AB2B_W4A_LAUNCH",
    "PLAN_AB2B_W4A_LAYOUT",
    # 2026-12-29: P2-AB2b-W4bLite dispatch=2 K=2 B-box2 probe with its
    # own new K=2 ELF (independent SHA; device NOT RUN).  A plan-SHA
    # waiver must never hide the 6-arg/3-TMA/B-box2/B-window/A-C-window/
    # buffer/launch/ELF-SHA/single-node contract.
    "PLAN_AB2B_W4B_SHA",
    "PLAN_AB2B_W4B_ELF_SHA",
    "PLAN_AB2B_W4B_ARGS",
    "PLAN_AB2B_W4B_TMA",
    "PLAN_AB2B_W4B_U32",
    "PLAN_AB2B_W4B_BUFFER",
    "PLAN_AB2B_W4B_LAUNCH",
    "PLAN_AB2B_W4B_LAYOUT",
    # 2026-12-29: P2-AB2b-P0B2 plan-only C box 1->2 on reused W4b ELF
    # (marker P0B2; C box rows=2, buffer out; waived=12).  Non-waivable.
    "PLAN_AB2B_P0B2_SHA",
    "PLAN_AB2B_P0B2_ELF_SHA",
    "PLAN_AB2B_P0B2_ARGS",
    "PLAN_AB2B_P0B2_TMA",
    "PLAN_AB2B_P0B2_U32",
    "PLAN_AB2B_P0B2_BUFFER",
    "PLAN_AB2B_P0B2_LAUNCH",
    "PLAN_AB2B_P0B2_LAYOUT",
    # 2026-12-29: P2-AB2b-Dispatch4 (C box1 + dispatch=4 plan-only on reused
    # W4b ELF; non-waivable; waived=12 inherited).
    "PLAN_AB2B_DISPATCH4_SHA",
    "PLAN_AB2B_DISPATCH4_ELF_SHA",
    "PLAN_AB2B_DISPATCH4_ARGS",
    "PLAN_AB2B_DISPATCH4_TMA",
    "PLAN_AB2B_DISPATCH4_U32",
    "PLAN_AB2B_DISPATCH4_BUFFER",
    "PLAN_AB2B_DISPATCH4_LAUNCH",
    "PLAN_AB2B_DISPATCH4_LAYOUT",
    # 2026-12-29 (Q93): P2-AB2b-P0A V1/V3/V2 single-word f00/f10
    # differential probes on the 192-word B8 ELF (new per-variant ELF
    # filename/plan/marker; geometry/windows/input/expected unchanged;
    # device NOT RUN; V2 deferred).  A plan-SHA waiver must never hide the
    # 6-arg/3-TMA/B-box8/B-window/A-C-window/buffer/launch/ELF-SHA/
    # single-block/new-plan-SHA contract.
    "PLAN_AB2B_P0A_SHA",
    "PLAN_AB2B_P0A_ELF_SHA",
    "PLAN_AB2B_P0A_ARGS",
    "PLAN_AB2B_P0A_TMA",
    "PLAN_AB2B_P0A_U32",
    "PLAN_AB2B_P0A_BUFFER",
    "PLAN_AB2B_P0A_LAUNCH",
    "PLAN_AB2B_P0A_LAYOUT",
    # 2026-12-29: P2-AB2b-P0D-B8 plan-only B box 2 -> 8 safe variant on the
    # exact W4b-lite K=2 ELF (window [0x8000,0xC000); device NOT RUN).  A
    # plan-SHA waiver must never hide the 6-arg/3-TMA/B-box8/B-window/
    # A-C-window/buffer/launch/ELF-SHA/single-node contract.
    "PLAN_AB2B_P0D_B8_SHA",
    "PLAN_AB2B_P0D_B8_ELF_SHA",
    "PLAN_AB2B_P0D_B8_ARGS",
    "PLAN_AB2B_P0D_B8_TMA",
    "PLAN_AB2B_P0D_B8_U32",
    "PLAN_AB2B_P0D_B8_BUFFER",
    "PLAN_AB2B_P0D_B8_LAUNCH",
    "PLAN_AB2B_P0D_B8_LAYOUT",
    # kc-guard3 (2026-12-24): P2 E1 pure-VMEM counted-copy exact plan
    # whitelist/ELF binding; a (future) plan-SHA waiver must never hide a
    # non-whitelisted count/cap/truncated/wrong-order/TMA variant or a
    # same-name ELF substitution.
    "PLAN_E1_VMEM_SHA",
    "PLAN_E1_VMEM_ELF_SHA",
    # task-101: unbanded large-R tile_reduce plans are fail-closed.  Device
    # run showed R=600 single tile_reduce FAILs; R<=7 is the verified limit.
    # A plan SHA waiver must never hide it.
    "PLAN_TILE_REDUCE_DISPATCH",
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
# Exact-First int8 conv builder provenance (task-95, notes/xmnpu-guard.md §9.37)
# ---------------------------------------------------------------------------
# ``exactconv_int8.elf`` is the deterministic union ELF built by
# ``xmnpu_exactconv_ops.build_elf_bytes(specs, module_name=...)`` after
# validate_spec per spec, dedupe by EO.kernel_name, and ascending sort by
# EO.kernel_name (tools/xmnpu_int8_kernels.py).  The fixed filename means a
# SHA whitelist would go stale whenever the model union changes; instead the
# guard recovers each kernel spec from its name, checks the names are exactly
# the allowed u8 x s8 -> f32, 1-phase, base-0, no-bias/no-post-scale forms in
# strictly ascending order, and requires a byte-exact rebuild with the fixed
# module name.  Any mismatch is a hard, non-waivable error.
EXACTCONV_INT8_PROV_FILENAME = "exactconv_int8.elf"
EXACTCONV_INT8_PROV_MODULE_NAME = "exactconv_int8_kernel.mida"
EXACTCONV_INT8_PROV_WAIVER_NOTE = "notes/xmnpu-guard.md §9.37"
EXACTCONV_INT8_PROV_KERNEL_RE = re.compile(
    r"^ExactConv_u8_ws8_p1_c([0-9]+)_o([0-9]+)_f32(_bc)?Kernel$")


def _exactconv_int8_parse_kernel_name(name: str) -> Optional[Dict[str, Any]]:
    """Recover the only allowed int8 exactconv spec fields from a kernel name.

    Only phase=1, phase_base=0, u8 x s8 -> f32, bias=False, post_scale=None
    kernels with optional ``_bc`` (broadcast weights) are accepted.  Numeric
    fields must be canonical decimal (no leading zeros) so every name maps to
    one exact spec.
    """
    m = EXACTCONV_INT8_PROV_KERNEL_RE.fullmatch(name)
    if m is None:
        return None
    cs, os_, bc = m.group(1), m.group(2), m.group(3)
    C, OC = int(cs), int(os_)
    if str(C) != cs or str(OC) != os_:
        return None
    return {"C": C, "OC": OC,
            "weight_mode": "broadcast" if bc else "replicated"}


def _exactconv_int8_provenance_from_raw(raw: Any, data: bytes,
                                        basename: str) -> Dict[str, Any]:
    """Check that data is a byte-exact xmnpu_exactconv_ops int8 union ELF.

    Fail-closed: unknown filename, disallowed kernel name, duplicate or
    unsorted kernel sections, non-canonical numeric fields, spec validation
    failure, kernel text mismatch, wrong module name, or any byte difference
    from the rebuilt ELF returns ok=False with a concrete reason.
    """
    kind = "exactconv_int8"

    def fail(reason: str) -> Dict[str, Any]:
        return {"ok": False, "reason": reason, "filename": basename,
                "kind": kind, "kernels": 0}

    if basename != EXACTCONV_INT8_PROV_FILENAME:
        return fail("not an exactconv int8 ELF name (expected %s)"
                    % EXACTCONV_INT8_PROV_FILENAME)
    try:
        import xmnpu_exactconv_ops as EO  # lazy: guard stays stdlib-only otherwise
    except Exception as exc:
        return fail("cannot import xmnpu_exactconv_ops for replay: %r" % (exc,))
    sections: List[Tuple[str, bytes]] = []
    for s in raw.sections:
        if not s.name.startswith(".k_text."):
            continue
        nm = s.name[len(".k_text."):]
        if not nm or s.type != SHT_PROGBITS:
            return fail("malformed kernel text section %r" % (s.name,))
        sections.append((nm, s.data if s.data is not None else b""))
    if not sections:
        return fail("ELF has no .k_text.<kernel> PROGBITS sections")
    names = [nm for nm, _ in sections]
    seen: Set[str] = set()
    for nm in names:
        if nm in seen:
            return fail("duplicate kernel section %s" % nm)
        seen.add(nm)
    if names != sorted(names):
        return fail("kernel sections are not in ascending EO.kernel_name "
                    "order: %r" % names)
    specs: List[Any] = []
    meta: List[Dict[str, Any]] = []
    for nm, text in sections:
        parsed = _exactconv_int8_parse_kernel_name(nm)
        if parsed is None:
            return fail(
                "kernel name is not an allowed "
                "ExactConv_u8_ws8_p1_c<C>_o<OC>_f32[_bc]Kernel: %r" % nm)
        try:
            spec = EO.ExactConvSpec(
                in_kind="u8", w_kind="s8", out_kind="f32",
                C=parsed["C"], OC=parsed["OC"],
                phases=1, phase_base=0, bias=False, post_scale=None,
                w_scale=1.0, weight_mode=parsed["weight_mode"])
            EO.validate_spec(spec)
            if EO.kernel_name(spec) != nm:
                return fail("kernel name does not round-trip through "
                            "EO.kernel_name: %r -> %r"
                            % (nm, EO.kernel_name(spec)))
            if len(text) % 8:
                return fail("%s: kernel text length %d is not 8-byte aligned"
                            % (nm, len(text)))
            if EO.kernel_text(spec) != text:
                return fail("kernel text is not a byte-exact EO.kernel_text "
                            "replay for %s" % nm)
        except Exception as exc:
            return fail("spec replay failed for %s: %r" % (nm, exc))
        specs.append(spec)
        meta.append({"name": nm, "C": parsed["C"], "OC": parsed["OC"],
                     "weight_mode": parsed["weight_mode"]})
    try:
        expected = EO.build_elf_bytes(
            specs, module_name=EXACTCONV_INT8_PROV_MODULE_NAME)
    except Exception as exc:
        return fail("builder replay failed: %r" % (exc,))
    if len(expected) != len(data):
        return fail("builder replay length %d != file length %d "
                    "(module_name=%s)"
                    % (len(expected), len(data),
                       EXACTCONV_INT8_PROV_MODULE_NAME))
    if expected != data:
        return fail("ELF bytes are not a byte-exact EO.build_elf_bytes replay "
                    "(module_name=%s; expected sha256=%s)"
                    % (EXACTCONV_INT8_PROV_MODULE_NAME,
                       hashlib.sha256(expected).hexdigest()))
    return {
        "ok": True,
        "reason": "byte-exact EO.build_elf_bytes replay: %d kernel(s), "
                  "module_name=%s, ascending EO.kernel_name order"
                  % (len(specs), EXACTCONV_INT8_PROV_MODULE_NAME),
        "filename": basename,
        "kind": kind,
        "module_name": EXACTCONV_INT8_PROV_MODULE_NAME,
        "kernels": len(specs),
        "kernel_names": list(names),
        "kernel_meta": meta,
        "sha256": hashlib.sha256(data).hexdigest(),
    }


def exactconv_int8_builder_provenance(path: str) -> Dict[str, Any]:
    """Public host-only provenance check for exactconv_int8.elf.

    Returns ``{"ok": bool, "reason": str, "filename": ..., "kind": ...,
    "kernels": int, ...}``.  Never touches a device.
    """
    basename = os.path.basename(path)
    try:
        with open(path, "rb") as fh:
            data = fh.read()
    except OSError as exc:
        return {"ok": False, "reason": "cannot read ELF: %s" % exc,
                "filename": basename, "kind": "exactconv_int8", "kernels": 0}
    try:
        raw = _parse_elf_raw(data, os.path.abspath(path))
    except ElfError as exc:
        return {"ok": False, "reason": "ELF parse failed: %s" % exc.message,
                "filename": basename, "kind": "exactconv_int8", "kernels": 0}
    return _exactconv_int8_provenance_from_raw(raw, data, basename)


# ---------------------------------------------------------------------------
# int8 merge/dd kernel pair builder provenance (task-95, notes §9.39)
# ---------------------------------------------------------------------------
# ``int8_kernels.elf`` is the deterministic two-kernel ELF built by
# ``xmnpu_int8_kernels.build_elf_bytes()`` (module_name="int8_kernels.mida"):
# Int8MergeS32Kernel (1024 B text, no presave) and Int8DdRequantU8Kernel
# (2944 B text, stock presave words [6]).  The filename is fixed, so the
# guard checks the exact kernel set/order, requires a byte-exact builder
# replay and the reviewed SHA-256 pin.  Only then may the provenance waiver
# downgrade stock-policy findings (ISA_SYNC/ISA_CTRL variants); any mismatch
# is a hard, non-waivable error.
INT8_KERNELS_PROV_FILENAME = "int8_kernels.elf"
INT8_KERNELS_PROV_MODULE_NAME = "int8_kernels.mida"
INT8_KERNELS_PROV_SHA256 = (
    "1e69227d7b402b272fd4f4a1399737826e2b71edcb22f86e8b64ac3718ec3e71")
INT8_KERNELS_PROV_WAIVER_NOTE = "notes/xmnpu-guard.md §9.39"
INT8_KERNELS_PROV_KERNELS = ("Int8MergeS32Kernel", "Int8DdRequantU8Kernel")
INT8_KERNELS_PROV_TEXT_SIZES = {"Int8MergeS32Kernel": 1024,
                                "Int8DdRequantU8Kernel": 2944}


def _int8_kernels_provenance_from_raw(raw: Any, data: bytes,
                                      basename: str) -> Dict[str, Any]:
    """Check that data is the reviewed byte-exact int8_kernels.elf.

    Fail-closed: wrong filename, missing/extra/duplicate/reordered kernel
    text sections, wrong text length, builder replay failure or byte
    difference, wrong module name, or changed reviewed SHA-256 pin all
    return ok=False with a concrete reason.
    """
    kind = "int8_kernels"

    def fail(reason: str) -> Dict[str, Any]:
        return {"ok": False, "reason": reason, "filename": basename,
                "kind": kind, "kernels": 0}

    if basename != INT8_KERNELS_PROV_FILENAME:
        return fail("not an int8_kernels ELF name (expected %s)"
                    % INT8_KERNELS_PROV_FILENAME)
    try:
        import xmnpu_int8_kernels as IK  # lazy: guard stays stdlib-only
    except Exception as exc:
        return fail("cannot import xmnpu_int8_kernels for replay: %r" % (exc,))
    if getattr(IK, "MODULE_NAME", None) != INT8_KERNELS_PROV_MODULE_NAME:
        return fail("builder module_name %r != reviewed %r"
                    % (getattr(IK, "MODULE_NAME", None),
                       INT8_KERNELS_PROV_MODULE_NAME))
    sections: List[Tuple[str, bytes]] = []
    for s in raw.sections:
        if not s.name.startswith(".k_text."):
            continue
        nm = s.name[len(".k_text."):]
        if not nm or s.type != SHT_PROGBITS:
            return fail("malformed kernel text section %r" % (s.name,))
        sections.append((nm, s.data if s.data is not None else b""))
    if not sections:
        return fail("ELF has no .k_text.<kernel> PROGBITS sections")
    names = tuple(nm for nm, _ in sections)
    if names != INT8_KERNELS_PROV_KERNELS:
        return fail("kernel text sections must be exactly %r in that order, "
                    "got %r" % (list(INT8_KERNELS_PROV_KERNELS), list(names)))
    for nm, text in sections:
        want = INT8_KERNELS_PROV_TEXT_SIZES[nm]
        if len(text) != want:
            return fail("%s: kernel text length %d != reviewed %d"
                        % (nm, len(text), want))
    try:
        expected = IK.build_elf_bytes()
    except Exception as exc:
        return fail("builder replay failed: %r" % (exc,))
    if len(expected) != len(data):
        return fail("builder replay length %d != file length %d "
                    "(module_name=%s)"
                    % (len(expected), len(data),
                       INT8_KERNELS_PROV_MODULE_NAME))
    if expected != data:
        return fail("ELF bytes are not a byte-exact IK.build_elf_bytes replay "
                    "(builder module_name=%s; expected sha256=%s)"
                    % (INT8_KERNELS_PROV_MODULE_NAME,
                       hashlib.sha256(expected).hexdigest()))
    actual_sha = hashlib.sha256(data).hexdigest()
    if actual_sha != INT8_KERNELS_PROV_SHA256:
        return fail("byte-exact replay succeeded but sha256 %s != reviewed "
                    "pin %s" % (actual_sha, INT8_KERNELS_PROV_SHA256))
    return {
        "ok": True,
        "reason": "byte-exact IK.build_elf_bytes replay + reviewed SHA-256 "
                  "pin: %d kernel(s) (%s), module_name=%s"
                  % (len(sections), ", ".join(names),
                     INT8_KERNELS_PROV_MODULE_NAME),
        "filename": basename,
        "kind": kind,
        "module_name": INT8_KERNELS_PROV_MODULE_NAME,
        "kernels": len(sections),
        "kernel_names": list(names),
        "sha256": actual_sha,
    }


def int8_kernels_builder_provenance(path: str) -> Dict[str, Any]:
    """Public host-only provenance check for int8_kernels.elf.

    Returns ``{"ok": bool, "reason": str, "filename": ..., "kind": ...,
    "kernels": int, ...}``.  Never touches a device.
    """
    basename = os.path.basename(path)
    try:
        with open(path, "rb") as fh:
            data = fh.read()
    except OSError as exc:
        return {"ok": False, "reason": "cannot read ELF: %s" % exc,
                "filename": basename, "kind": "int8_kernels", "kernels": 0}
    try:
        raw = _parse_elf_raw(data, os.path.abspath(path))
    except ElfError as exc:
        return {"ok": False, "reason": "ELF parse failed: %s" % exc.message,
                "filename": basename, "kind": "int8_kernels", "kernels": 0}
    return _int8_kernels_provenance_from_raw(raw, data, basename)


# ---------------------------------------------------------------------------
# Strict DD quant standalone ELF builder provenance (task-105, notes §9.42)
# ---------------------------------------------------------------------------
# ``int8_quant_dd.elf`` is the deterministic 290-word single-kernel ELF built
# by ``xmnpu_int8_quant_dd.build_elf_bytes()`` (module_name
# "int8_quant_dd.mida", kernel Int8QuantDdU8Kernel, 2432 B padded text).  The
# filename is fixed, so the guard requires the exact module/kernel/filename,
# exact text size, a byte-exact builder replay and the reviewed SHA-256 pin.
# Only then may the provenance waiver downgrade the two stock-template policy
# findings (ISA_SYNC d60 variant + d4c/06 suffix form); any mismatch is a
# hard, non-waivable error.  Historical int8_quant_dd device probes are
# recorded elsewhere; this host integration did not run device tests and is
# not device-proven; on-device acceptance remains pending.
QUANT_DD_PROV_FILENAME = "int8_quant_dd.elf"
QUANT_DD_PROV_MODULE_NAME = "int8_quant_dd.mida"
QUANT_DD_PROV_KERNEL_NAME = "Int8QuantDdU8Kernel"
QUANT_DD_PROV_TEXT_SIZE = 2432
QUANT_DD_PROV_SHA256 = (
    "35ad9ba5e9e0eb0cdef65abdf7e92e1b1ae4db64b2d3f6bac4d5bb0622fc9073")
QUANT_DD_PROV_WAIVER_NOTE = "notes/xmnpu-guard.md §9.42"


def _quant_dd_provenance_from_raw(raw: Any, data: bytes,
                                  basename: str) -> Dict[str, Any]:
    """Check that data is the reviewed byte-exact int8_quant_dd.elf.

    Fail-closed: wrong filename, missing/extra/duplicate/reordered kernel
    text sections, wrong text length, wrong module/kernel name, builder
    replay failure or byte difference, or changed reviewed SHA-256 pin all
    return ok=False with a concrete reason.
    """
    kind = "int8_quant_dd"

    def fail(reason: str) -> Dict[str, Any]:
        return {"ok": False, "reason": reason, "filename": basename,
                "kind": kind, "kernels": 0}

    if basename != QUANT_DD_PROV_FILENAME:
        return fail("not an int8_quant_dd ELF name (expected %s)"
                    % QUANT_DD_PROV_FILENAME)
    try:
        import xmnpu_int8_quant_dd as QD  # lazy: guard stays stdlib-only
    except Exception as exc:
        return fail("cannot import xmnpu_int8_quant_dd for replay: %r" % (exc,))
    if getattr(QD, "MODULE_NAME", None) != QUANT_DD_PROV_MODULE_NAME:
        return fail("builder module_name %r != reviewed %r"
                    % (getattr(QD, "MODULE_NAME", None),
                       QUANT_DD_PROV_MODULE_NAME))
    if getattr(QD, "KERNEL_NAME", None) != QUANT_DD_PROV_KERNEL_NAME:
        return fail("builder kernel_name %r != reviewed %r"
                    % (getattr(QD, "KERNEL_NAME", None),
                       QUANT_DD_PROV_KERNEL_NAME))
    if getattr(QD, "ELF_NAME", None) not in (None,
                                             QUANT_DD_PROV_FILENAME):
        return fail("builder ELF_NAME %r != reviewed %r"
                    % (getattr(QD, "ELF_NAME", None),
                       QUANT_DD_PROV_FILENAME))
    sections: List[Tuple[str, bytes]] = []
    for s in raw.sections:
        if not s.name.startswith(".k_text."):
            continue
        nm = s.name[len(".k_text."):]
        if not nm or s.type != SHT_PROGBITS:
            return fail("malformed kernel text section %r" % (s.name,))
        sections.append((nm, s.data if s.data is not None else b""))
    if not sections:
        return fail("ELF has no .k_text.<kernel> PROGBITS sections")
    names = tuple(nm for nm, _ in sections)
    if names != (QUANT_DD_PROV_KERNEL_NAME,):
        return fail("kernel text sections must be exactly %r, got %r"
                    % ([QUANT_DD_PROV_KERNEL_NAME], list(names)))
    for nm, text in sections:
        if len(text) != QUANT_DD_PROV_TEXT_SIZE:
            return fail("%s: kernel text length %d != reviewed %d"
                        % (nm, len(text), QUANT_DD_PROV_TEXT_SIZE))
    try:
        expected = QD.build_elf_bytes()
    except Exception as exc:
        return fail("builder replay failed: %r" % (exc,))
    if len(expected) != len(data):
        return fail("builder replay length %d != file length %d "
                    "(module_name=%s)"
                    % (len(expected), len(data),
                       QUANT_DD_PROV_MODULE_NAME))
    if expected != data:
        return fail("ELF bytes are not a byte-exact QD.build_elf_bytes replay "
                    "(builder module_name=%s; expected sha256=%s)"
                    % (QUANT_DD_PROV_MODULE_NAME,
                       hashlib.sha256(expected).hexdigest()))
    actual_sha = hashlib.sha256(data).hexdigest()
    if actual_sha != QUANT_DD_PROV_SHA256:
        return fail("byte-exact replay succeeded but sha256 %s != reviewed "
                    "pin %s" % (actual_sha, QUANT_DD_PROV_SHA256))
    return {
        "ok": True,
        "reason": "byte-exact QD.build_elf_bytes replay + reviewed SHA-256 "
                  "pin: 1 kernel (%s), module_name=%s"
                  % (QUANT_DD_PROV_KERNEL_NAME, QUANT_DD_PROV_MODULE_NAME),
        "filename": basename,
        "kind": kind,
        "module_name": QUANT_DD_PROV_MODULE_NAME,
        "kernels": 1,
        "kernel_names": list(names),
        "sha256": actual_sha,
    }


def quant_dd_builder_provenance(path: str) -> Dict[str, Any]:
    """Public host-only provenance check for int8_quant_dd.elf.

    Returns ``{"ok": bool, "reason": str, "filename": ..., "kind": ...,
    "kernels": int, ...}``.  Never touches a device.
    """
    basename = os.path.basename(path)
    try:
        with open(path, "rb") as fh:
            data = fh.read()
    except OSError as exc:
        return {"ok": False, "reason": "cannot read ELF: %s" % exc,
                "filename": basename, "kind": "int8_quant_dd", "kernels": 0}
    try:
        raw = _parse_elf_raw(data, os.path.abspath(path))
    except ElfError as exc:
        return {"ok": False, "reason": "ELF parse failed: %s" % exc.message,
                "filename": basename, "kind": "int8_quant_dd", "kernels": 0}
    return _quant_dd_provenance_from_raw(raw, data, basename)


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

    # Device-failure records are hard, non-waivable rejections (task-75/P-L1
    # v1).  This is deliberately checked before any registry/waiver handling.
    if sha in DEVICE_FAILED_ELF_SHA256:
        report.hard("ELF_DEVICE_FAIL_RECORDED",
                    "ELF sha256=%s is a recorded device-failure artifact: %s"
                    % (sha, DEVICE_FAILED_ELF_SHA256[sha]),
                    key=("device_failed", sha))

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
    # ---- Exact-First int8 conv builder provenance (task-95) --------------
    # Only exactconv_int8.elf takes this path.  A byte-exact
    # EO.build_elf_bytes replay (module_name fixed) is required for the
    # provenance waiver; any mismatch is a hard ERROR
    # (ELF_EXACTCONV_PROVENANCE_MISMATCH is in NONWAIVABLE_CODES).
    ec_base = os.path.basename(path)
    if ec_base == EXACTCONV_INT8_PROV_FILENAME:
        prov = _exactconv_int8_provenance_from_raw(raw, data, ec_base)
        report.notes.append("exactconv_int8 builder provenance: %s"
                            % prov["reason"])
        if prov["ok"]:
            if waiver and report.waiver_reason is None:
                report.set_waiver_reason(
                    "exactconv_int8 builder provenance: %s; byte-exact "
                    "EO.build_elf_bytes replay (module_name=%s, %s; stock "
                    "unverified ISA/CFG policy findings downgraded to "
                    "waived WARN)"
                    % (prov["reason"], EXACTCONV_INT8_PROV_MODULE_NAME,
                       EXACTCONV_INT8_PROV_WAIVER_NOTE))
        else:
            report.hard(
                "ELF_EXACTCONV_PROVENANCE_MISMATCH",
                "ELF %s rejected by exactconv_int8 builder provenance: %s"
                % (ec_base, prov["reason"]),
                key=("exactconv_int8_provenance", ec_base))
    # ---- int8 merge/dd kernel pair builder provenance (task-95) ----------
    # Only int8_kernels.elf takes this path.  A byte-exact
    # IK.build_elf_bytes replay plus reviewed SHA-256 pin is required for
    # the provenance waiver; any mismatch is a hard ERROR
    # (ELF_INT8_KERNELS_PROVENANCE_MISMATCH is in NONWAIVABLE_CODES).
    ik_base = os.path.basename(path)
    if ik_base == INT8_KERNELS_PROV_FILENAME:
        prov = _int8_kernels_provenance_from_raw(raw, data, ik_base)
        report.notes.append("int8_kernels builder provenance: %s"
                            % prov["reason"])
        if prov["ok"]:
            if waiver and report.waiver_reason is None:
                report.set_waiver_reason(
                    "int8_kernels builder provenance: %s; byte-exact "
                    "IK.build_elf_bytes replay (module_name=%s, %s; stock "
                    "unverified ISA/CFG policy findings downgraded to "
                    "waived WARN)"
                    % (prov["reason"], INT8_KERNELS_PROV_MODULE_NAME,
                       INT8_KERNELS_PROV_WAIVER_NOTE))
        else:
            report.hard(
                "ELF_INT8_KERNELS_PROVENANCE_MISMATCH",
                "ELF %s rejected by int8_kernels builder provenance: %s"
                % (ik_base, prov["reason"]),
                key=("int8_kernels_provenance", ik_base))
    # ---- strict DD quant standalone ELF builder provenance (task-105) -----
    # Only int8_quant_dd.elf takes this path.  A byte-exact
    # QD.build_elf_bytes replay plus reviewed SHA-256 pin is required for the
    # provenance waiver; any mismatch is a hard ERROR
    # (ELF_QUANT_DD_PROVENANCE_MISMATCH is in NONWAIVABLE_CODES).
    qd_base = os.path.basename(path)
    if qd_base == QUANT_DD_PROV_FILENAME:
        prov = _quant_dd_provenance_from_raw(raw, data, qd_base)
        report.notes.append("int8_quant_dd builder provenance: %s"
                            % prov["reason"])
        if prov["ok"]:
            if waiver and report.waiver_reason is None:
                report.set_waiver_reason(
                    "int8_quant_dd builder provenance: %s; byte-exact "
                    "QD.build_elf_bytes replay (module_name=%s, %s; stock "
                    "unverified ISA/CFG policy findings downgraded to "
                    "waived WARN)"
                    % (prov["reason"], QUANT_DD_PROV_MODULE_NAME,
                       QUANT_DD_PROV_WAIVER_NOTE))
        else:
            report.hard(
                "ELF_QUANT_DD_PROVENANCE_MISMATCH",
                "ELF %s rejected by int8_quant_dd builder provenance: %s"
                % (qd_base, prov["reason"]),
                key=("int8_quant_dd_provenance", qd_base))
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
    """Base guard + opt-in TileIR structural contract policy.

    Supports the stock single-pass ``tileir_pointwise_v1`` contract and the
    exact-SHA-bound f32 rowparam extension ``tileir_pointwise_v1_rowparam``
    (only the registered SHA c25b43fb… selects the extension; any other
    rowparam-shaped ELF is checked as plain v1 and rejected).
    Both P-L1 multi-pass templates were device-FAILED (v1 07:05, v2 08:32;
    notes §9.30/§9.31), so ``multi_tma_pass_v2`` is no longer a template
    policy contract: its ELF is rejected as a recorded device failure and its
    structural checker is kept only as a forensic reference.
    The P-L2a ``tma_loop_v1`` probe was also device-FAILED (12:15, c buffer
    all zero; notes §9.36), so that contract is retired too; its checker and
    constants are kept only as forensic references.
    The P-L2a v2a probe (``tma_loop_v2a``, exact SHA 3c46ba06…) was also
    device-FAILED at 15:53 on 2026-12-22 (c buffer all zero; notes §9.38),
    so it is retired too: its ELF/plan digests are hard device-failure
    rejections and the structural checker is kept only as a forensic
    reference.
    The P-L2a v3a probe (``tma_loop_v3a``, exact SHA 7d922e37…) was
    device-FAILED at 21:50 on 2026-12-22 (runner rc=8, StreamSync=14 /
    DeviceSync=14, no output; control PASS; notes §9.44), so it is retired
    too: its ELF/plan digests are hard device-failure rejections and the
    structural checker is kept only as a forensic reference.
    The P-G1 gemm probe (``gemm_probe_f32``, exact SHA 9b1b771b…) was
    device-FAILED on its approved count=1 single window at 08:14 on
    2026-12-23 (runner rc=8, no output; K=2/3 never run but frozen with the
    same ELF; notes §9.45), so it is retired too: its ELF/plan digests are
    hard device-failure rejections and the structural checker is kept only
    as a forensic reference.
    """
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
    file_sha = _sha256_file(ap) or ""
    reg_contract = TEMPLATE_ELF_CONTRACTS.get(file_sha)
    # task-105 item3: gemm_probe_f32 was retired after its device FAILED
    # count=1 run on 2026-12-23 08:14 (notes §9.45).  The ELF is rejected in
    # _validate_elf_uncached via DEVICE_FAILED_ELF_SHA256; no structural
    # waiver branch remains here.
    if reg_contract == TILEIR_V1_ROWPARAM_CONTRACT:
        auto_contract = TILEIR_V1_ROWPARAM_CONTRACT
    else:
        auto_contract = "tileir_pointwise_v1"
    candidates: List[Tuple[str, Dict[str, Any], List[int], str]] = []
    for kn in sorted(raws):
        raw = raws[kn] or {}
        text = raw.get("text") or b""
        # Only TileIR kernels are subject to the TileIR v1 grammar.  Other
        # builders (exactconv/stock, elem, exactconv_int8) share enough of
        # the stock 55-word prefix to trip the word-shape heuristic, but
        # they are not TileIR and must keep the base guard verdict.
        if not kn.startswith("tile_"):
            continue
        if len(text) % 8:
            continue
        try:
            count = len(text) // 8
            words = list(struct.unpack("<%dQ" % count, text)) if count else []
        except struct.error:
            continue
        if not _tileir_v1_candidate_words(words):
            continue
        candidates.append((kn, raw, words, auto_contract))
    if not candidates:
        return base
    pol = Report(path, "elf", strict)
    contracts: Set[str] = set()
    for kn, raw, words, contract in candidates:
        contracts.add(contract)
        _tileir_v1_check_kernel(
            kn, words, raw, pol, require_meta=True,
            rowparam=(contract == TILEIR_V1_ROWPARAM_CONTRACT))
    base.findings.extend(pol.findings)
    all_candidate = len(candidates) == len(raws)
    policy_ok = not any(f.severity == "ERROR" for f in pol.findings)
    if policy_ok and all_candidate:
        if contracts == {TILEIR_V1_ROWPARAM_CONTRACT}:
            reason = TILEIR_V1_ROWPARAM_WAIVER_REASON
        else:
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
            names = ",".join(sorted(contracts))
            base.notes.append(
                "template-policy:%s structural contract passed; "
                "sync/control-flow policy findings downgraded to waived WARN "
                "without SHA-256 enrollment" % names)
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
    "tileir_pointwise_v1_rowparam": {
        "description": "TileIR v1 f32 rowparam extension (task-75 row "
                       "fallback): exact-SHA-bound (c25b43fb…) stock 55-word "
                       "prefix/suffix with ps=0, body offsets uses_a=True/"
                       "uses_b=False ea=ec=4 (f32 load/a20), one T=8 tensor "
                       "load plus rowparam groups "
                       "movi_v(9,0x2000/0x2004) -> a00 f32 T=9 load -> sync4 "
                       "-> f32 vec602 ALU consuming the loaded vreg; v9 is "
                       "reserved for the param address, no other T=9 load or "
                       "v9 write/read; same exact sync/tail/no-CF rules as v1",
        "status": "offline-structural policy, exact SHA binding only "
                  "(unregistered rowparam-shaped ELFs fall back to plain "
                  "tileir_pointwise_v1 and are rejected); device NOT RUN",
        "evidence": "notes/xmnpu-guard.md §9.32; "
                    "artifacts/xmnpu/p2probes/row_fallback_preflight.txt; "
                    "tools/xmnpu_p2_rowfallback.py; tools/xmnpu_tileir.py",
    },
    "gemm_probe_static_s1i_f32": {
        "description": "P-G1-S1i fixed independent 8-row elementwise probe "
                       "(kc-elem; exact SHA binding only): 176 words = stock "
                       "4-arg prefix 0..7 + d44 word8 + stock A_SETUP 9..33 + "
                       "marker 34 + 8-row init 35..44 (word37=0) + row0 "
                       "elementwise body 45..51 + 7 independent row groups "
                       "52..142 + sync7/sync3/marker/d44 cleanup 143..149 + "
                       "stock C_SETUP 150..173 + EXIT 174 + NOP 175; exact "
                       "ABI/info/arg, empty .dsmem; no count read, no loop, "
                       "no d02/13 and no d4c/02",
        "status": "offline-structural policy, exact SHA binding only; "
                  "device NOT RUN; review notes/xmnpu-guard-review-gemm-s1i.md "
                  "and guard §9.61",
        "evidence": "notes/xmnpu-p2-gemm-static.md §18; "
                    "artifacts/xmnpu/p2gemm_static/s1i/; "
                    "tools/xmnpu_p2_gemm_static.py; "
                    "tools/xmnpu_guard.py:9.61",
    },
    "gemm_probe_ab0_f32": {
        "description": "P-G1-AB0 true A*B static probe (kc-elem; exact SHA "
                       "binding only): 144 words = stock 4-arg prefix 0..7 + "
                       "d44 word8 + stock A_SETUP 9..33 + marker 34 + init "
                       "35..44 (word37=0) + 3 row groups 45..107 (each two "
                       "2xa00 T=4/T=5 pairs + MUL/ADD accumulating in v1; "
                       "12 a00 / 6 MUL / 6 ADD / 3 a20 T=8) + sync7/sync3/"
                       "marker 108..110 + stock cleanup 111..114 + stock "
                       "C_SETUP 115..138 + EXIT 139 + 4 NOP 140..143; exact "
                       "ABI/info/arg; no count read/update, no loop, no "
                       "d02/13, no d4c/02; only output rows 0..2 are stored "
                       "(compare 6144 B); C TMA box 8 leaves rows 3..7 "
                       "undefined",
        "status": "offline-structural policy, exact SHA binding only; "
                  "device NOT RUN; review notes/xmnpu-guard-review-gemm-ab0.md "
                  "and guard §9.62",
        "evidence": "notes/xmnpu-p2-gemm-ab.md; "
                    "artifacts/xmnpu/p2gemm_static/ab0/; "
                    "tools/xmnpu_p2_gemm_ab.py; "
                    "tools/xmnpu_guard.py:9.62",
    },
    "gemm_probe_ab1a_f32": {
        "description": "P-G1-AB1a A-window 4-byte uniform broadcast static "
                       "probe (kc-elem; exact SHA binding only): 192 words = "
                       "stock 4-arg prefix 0..7 + d44 word8 + stock A_SETUP "
                       "9..33 + marker 34 + init 35..44 (word37=0) + 8 row "
                       "groups 45..148 (each: 2xa00 T=4 at 0x800*r, 2xa00 "
                       "T=9 at 0x800+4*m, sync low=0, MUL/ADD, a20 C row); "
                       "16 a00 / 8 a20; sync7/sync3/marker 149..151 + stock "
                       "cleanup 152..155 + stock C_SETUP 156..179 + EXIT 180 "
                       "+ 11 NOP 181..191; exact ABI/info/arg; no count "
                       "read/update, no loop, no d02/13, no d4c/02; all 8 C "
                       "rows written (compare 16384 B); T=9 is the new "
                       "A-window 4-byte uniform-offset combination",
        "status": "offline-structural policy, exact SHA binding only; "
                  "device NOT RUN; review notes/xmnpu-guard-review-gemm-ab1a.md "
                  "and guard §9.63",
        "evidence": "notes/xmnpu-p2-gemm-ab1.md; "
                    "artifacts/xmnpu/p2gemm_static/ab1/; "
                    "tools/xmnpu_p2_gemm_ab1.py; "
                    "tools/xmnpu_guard.py:9.63",
    },
    "gemm_probe_ab1b_f32": {
        "description": "P-G1-AB1b K=7 static sequential accumulation probe "
                       "(kc-elem; exact SHA binding only): 576 words = stock "
                       "4-arg prefix 0..34 (word8 d44) + init 35..44 "
                       "(word37=0) + 8 row groups 45..532 (each 61 words: "
                       "7x a00 T=4 reg2 + a00 T=9 reg3 + sync4 low=0 + "
                       "MUL + ADD, then a20 T=8 reg1 + sync4 low=0x7000); "
                       "112 a00 (56 T=4, 56 T=9) / 8 a20 / 72 d60 / 2 d44 "
                       "forward branches / 2 d4c/06 markers; tail sync7/"
                       "sync3/marker 533..535 + stock cleanup 536..539 + "
                       "stock C_SETUP 540..563 + EXIT 564 + 11 NOP 565..575; "
                       "exact ABI/info/arg; no count read/update, no loop, "
                       "no d02/13, no d4c/02; all 8 C rows written (compare "
                       "16384 B); row0..6=B[k,:], row7 A[m,k] k-major at "
                       "0x3800+4*(8*k+m)",
        "status": "offline-structural policy, exact SHA binding only; "
                  "device NOT RUN; review notes/"
                  "xmnpu-guard-review-gemm-ab1b.md and guard §9.64",
        "evidence": "notes/xmnpu-p2-gemm-ab1b.md; "
                    "artifacts/xmnpu/p2gemm_static/ab1b/; "
                    "tools/xmnpu_p2_gemm_ab1b.py; "
                    "tools/xmnpu_guard.py:9.64",
    },
    "gemm_probe_ab2a_3desc_f32": {
        "description": "P-G1-AB2a 3-descriptor DemoAdd GEMM probe "
                       "(kc-elem; exact SHA binding only): M=8 K=1 N=512 "
                       "f32, 112->128 words, 3 TMA descriptors + 3 u32:0 "
                       "args, boxes 512x1 (P2 512x8x1x1 for tensor rows), "
                       "dispatch=8; DemoAdd 3-desc ABI with A row m lane0="
                       "A[m,0], B rows copied, C all 8 rows written "
                       "(compare 16384 B); d44 at 12/75 are stock forward "
                       "branches; no d02/13, no d4c/02, no count/loop",
        "status": "offline-structural policy, exact SHA binding only; "
                  "device NOT RUN; review notes/"
                  "xmnpu-guard-review-gemm-ab2.md and guard §9.65",
        "evidence": "notes/xmnpu-p2-gemm-ab2.md; "
                    "artifacts/xmnpu/p2gemm_static/ab2/; "
                    "tools/xmnpu_p2_gemm_ab2.py; "
                    "tools/xmnpu_guard.py:9.65",
    },
    "tma_probe_ab2b_b8_f32": {
        "description": "P2-AB2b-B8 3-descriptor DemoAdd B-box8 / K=8 probe "
                       "(exact SHA binding only): B TMA box rows=8 "
                       "(0x4000 B), B VMEM window moved 0x2000 -> 0x8000 "
                       "[0x8000,0xC000), A [0x0,0x800) and C [0x4000,0x4800) "
                       "unchanged, A/C geometry and f00/f10 unchanged; "
                       "192 words, body 72 words: 8 unrolled rounds "
                       "(A[0,k] a00 T=9 offset 4*k, B[k,:] a00 T=2 offset "
                       "0x8000+0x800*k, sync4 low=0, MUL, ADD, no FMA), "
                       "C row0 store a20 T=0; single block dispatch=1; "
                       "no d02/13 count, no d4c/02 back-edge, 21 NOP pad",
        "status": "offline-structural policy, exact SHA binding only; "
                  "device NOT RUN; new exact-SHA reviewed P1 waiver covers "
                  "2x d4c/06 + 16x d60 policy findings (waived=18; "
                  "--no-waiver still FAIL 18); review notes/"
                  "xmnpu-p2-ab2b-b8-implementation.md and guard §9.65a",
        "evidence": "notes/xmnpu-p2-ab2b-window-design.md; "
                    "artifacts/xmnpu/p2gemm_static/ab2b_b8/; "
                    "tools/xmnpu_p2_tma_probe_ab2b.py; "
                    "tools/xmnpu_guard.py:9.65a",
    },
    "tma_probe_ab2b_m8k8_f32": {
        "description": "P2-AB2b-M8N conservative 8-node x dispatch=1 probe "
                       "(exact SHA binding only): one M8N ELF (same 192-word "
                       "AB2b-B8 body: B box rows=8 / 0x4000 B at window "
                       "[0x8000,0xC000), A/C box 512x1 / tensor rows 8, f00/"
                       "f10 unchanged, K=8 unroll, C row store a20 T=0, "
                       "21 NOP pad) launched as 8 plan nodes n0..n7 sharing "
                       "the read-only B subbuffer; node d binds A/C row "
                       "subbuffers a<d>/c<d> at ab+d*2048 / c+d*2048 "
                       "(2048 B each) and writes C row d; all 8 C rows "
                       "(16384 B) compared",
        "status": "offline-structural policy, exact SHA binding only; "
                  "device PASS 20261229_004200; new exact-SHA reviewed P1 waiver covers "
                  "2x d4c/06 + 16x d60 policy findings (waived=18; "
                  "--no-waiver still FAIL 18); review notes/"
                  "xmnpu-p2-ab2b-m8n.md and guard §9.66",
        "evidence": "notes/xmnpu-p2-ab2b-m8n.md; "
                    "artifacts/xmnpu/p2gemm_static/ab2b_m8n/; "
                    "tools/xmnpu_p2_tma_probe_m8n.py; "
                    "tools/xmnpu_guard.py:9.66",
    },
    "tma_probe_ab2b_w2_f32": {
        "description": "P2-AB2b-W2 single-variable isolation probe "
                       "(exact SHA binding only): B TMA box rows=8 "
                       "(0x4000 B), B VMEM window [0x8000,0xC000), A "
                       "[0x0,0x800) and C [0x4000,0x4800) unchanged, A/C "
                       "geometry and f00/f10 unchanged; 128 words, body 16 "
                       "words: K=1 single round (A[0,0] a00 T=9 offset 0, "
                       "B[0,:] a00 T=2 offset 0x8000, sync4 low=0, MUL, "
                       "ADD, no FMA), C store a20 T=0; block=512 "
                       "dispatch=2 traversal=0 shared=0x20000; no d02/13 "
                       "count, no d4c/02 back-edge, 13 NOP pad",
        "status": "offline-structural policy, exact SHA binding only; "
                  "device NOT RUN; new exact-SHA reviewed P1 waiver covers "
                  "2x d4c/06 + 9x d60 policy findings (waived=11; "
                  "--no-waiver still FAIL 11); review notes/"
                  "xmnpu-p2-ab2b-w2.md and guard §9.65b",
        "evidence": "notes/xmnpu-p2-ab2b-w2.md; "
                    "artifacts/xmnpu/p2gemm_static/ab2b_w2/; "
                    "tools/xmnpu_p2_tma_probe_w2.py; "
                    "tools/xmnpu_guard.py:9.65b",
    },
    "tma_probe_ab2b_w3_f32": {
        "description": "P2-AB2b-W3 nonlinear-sentinel probe (exact SHA "
                       "binding only): reuses the exact W2 128-word ELF "
                       "byte-for-byte (same A/B/C geometry, windows, "
                       "f00/f10, 5 semantic lines, dispatch=2, K=1); only "
                       "the plan header/marker P2-AB2b-W3 and the input "
                       "sentinel/oracle differ.  Because the ELF SHA is "
                       "shared, the ELF-SHA -> template-contract mapping "
                       "stays uniquely W2; W3 is selected by its exact "
                       "plan SHA (c0cedf23…) + marker, and every W3 "
                       "structural finding is non-waivable PLAN_AB2B_W3_*.",
        "status": "offline-structural policy, exact plan SHA binding only; "
                  "device NOT RUN; the shared W2 ELF's 2x d4c/06 + 9x d60 "
                  "policy findings use the existing W2 exact-SHA reviewed "
                  "P1 waiver (waived=11; --no-waiver still FAIL 11); review "
                  "notes/xmnpu-p2-ab2b-w3.md and guard §9.65c",
        "evidence": "notes/xmnpu-p2-ab2b-w3-design.md; "
                    "notes/xmnpu-p2-ab2b-w3.md; "
                    "artifacts/xmnpu/p2gemm_static/ab2b_w3/; "
                    "tools/xmnpu_p2_tma_probe_w3.py; "
                    "tools/xmnpu_guard.py:9.65c",
    },
    "tma_probe_ab2b_w4a_f32": {
        "description": "P2-AB2b-W4a dispatch=8 full-8-row probe (exact SHA "
                       "binding only): reuses the exact W2 128-word ELF "
                       "byte-for-byte (same A/B/C geometry, windows, "
                       "f00/f10, 5 semantic lines, K=1); only dispatch "
                       "2 -> 8, the plan header/marker P2-AB2b-W4a and the "
                       "8-row expected oracle differ.  Because the ELF SHA "
                       "is shared, the ELF-SHA -> template-contract mapping "
                       "stays uniquely W2; W4a is selected by its exact "
                       "plan SHA (c1a98975…) + marker, and every W4a "
                       "structural finding is non-waivable PLAN_AB2B_W4A_*.",
        "status": "offline-structural policy, exact plan SHA binding only; "
                  "device NOT RUN; the shared W2 ELF's 2x d4c/06 + 9x d60 "
                  "policy findings use the existing W2 exact-SHA reviewed "
                  "P1 waiver (waived=11; --no-waiver still FAIL 11); review "
                  "notes/xmnpu-p2-ab2b-w4a.md and guard §9.65d",
        "evidence": "notes/xmnpu-p2-ab2b-w4a-design.md; "
                    "notes/xmnpu-p2-ab2b-w4a.md; "
                    "artifacts/xmnpu/p2gemm_static/ab2b_w4a/; "
                    "tools/xmnpu_p2_tma_probe_w4a.py; "
                    "tools/xmnpu_guard.py:9.65d",
    },
    "tma_probe_ab2b_p0b_cbox2_f32": {
        "description": "P2-AB2b-P0B C-box2 minimal plan-only probe (exact "
                       "plan SHA binding only): reuses the exact B8 192-word "
                       "ELF byte-for-byte (same kernel, windows, f00/f10, "
                       "C_SETUP word, input, expected row0); only the C TMA "
                       "geometry in the plan changes 512,1,1 -> 512,2,1 "
                       "(P1/P3 C box rows=2, inferred box 0x1000 B ending "
                       "0x5000) with A/B TMA, launch (dispatch=1) and the "
                       "5 semantic lines otherwise identical.  Because the "
                       "ELF SHA is shared, the ELF-SHA -> template-contract "
                       "mapping stays uniquely B8; P0-B is selected by its "
                       "exact plan SHA (610d21f8…) + marker P2-AB2b-P0B, "
                       "and every P0-B structural finding is non-waivable "
                       "PLAN_AB2B_P0B_*.",
        "status": "offline-structural policy, exact plan SHA binding only; "
                  "device NOT RUN; the shared B8 ELF's 2x d4c/06 + 16x d60 "
                  "policy findings keep the existing B8 exact-SHA reviewed "
                  "P1 waiver (waived=18; --no-waiver still FAIL 18); review "
                  "notes/xmnpu-p2-ab2b-p0b-cbox2.md and guard §9.65e",
        "evidence": "notes/xmnpu-p2-ab2b-p0-design-pack.md; "
                    "notes/xmnpu-p2-ab2b-p0b-cbox2.md; "
                    "artifacts/xmnpu/p2gemm_static/ab2b_p0b_cbox2/; "
                    "tools/xmnpu_p2_tma_probe_p0b.py; "
                    "tools/xmnpu_guard.py:9.65e",
    },
    "tma_probe_ab2b_w4b_lite_f32": {
        "description": "P2-AB2b-W4bLite dispatch=2 K=2 B-box2 probe "
                       "(exact SHA binding only): NEW independent 128-word "
                       "K=2 ELF (not the frozen W2/W3/W4a ELF); 55-word "
                       "stock prefix + 24-word body (ramp cfg, acc init "
                       "movi_v(v1,1.0f), two 8-word rounds, 5-word C "
                       "store) + 44-word suffix + 5 NOP; A/C box "
                       "512x1/tensor rows 8 and windows + f00/f10 "
                       "unchanged; B box 512x2 (0x1000 B) at window "
                       "[0x8000,0x9000), B tensor rows 8 "
                       "[0x8000,0xC000); block=512 dispatch=2 "
                       "traversal=0 shared=0x20000; no d02/13 count, no "
                       "d4c/02 back-edge",
        "status": "offline-structural policy, exact SHA binding only; "
                  "device NOT RUN; new exact-SHA reviewed P1 waiver "
                  "covers 2x d4c/06 + 10x d60 policy findings (waived=12; "
                  "--no-waiver still FAIL 12); review notes/"
                  "xmnpu-p2-ab2b-w4b-lite.md and guard §9.65e",
        "evidence": "notes/xmnpu-p2-ab2b-w4b-lite.md; "
                    "artifacts/xmnpu/p2gemm_static/ab2b_w4b_lite/; "
                    "tools/xmnpu_p2_tma_probe_w4b_lite.py; "
                    "tools/xmnpu_guard.py:9.65e",
    },
    "tma_probe_ab2b_p0a_v1_f32": {
        "description": "P2-AB2b-P0A-V1 single-word f00 differential probe "
                       "(exact SHA binding only): exact 192-word B8 ELF "
                       "with only B f00 word[49] 0xF000000000000010 -> "
                       "0xF00000000001B010; geometry/windows/f10/input/"
                       "expected row0 unchanged; NEW per-variant plan "
                       "tma_ab2b_p0a_v1_m8k8n512.xkg (plan SHA 20c0c45d…, "
                       "new ELF filename probe_ProbeAb2bB8M8K8N512F32_"
                       "71789d7c80.elf + marker P2-AB2b-P0A-V1; B8 plan "
                       "97540bcb… NOT reused); B box rows=8 at "
                       "[0x8000,0xC000), C [0x4000,0x4800), A "
                       "[0x0000,0x0800); the new ELF carries its own SHA + "
                       "filename and this template contract; all "
                       "PLAN_AB2B_P0A_* findings are non-waivable.",
        "status": "offline-structural policy, exact SHA binding only; "
                  "device NOT RUN; device schedulable only after separate "
                  "lead + safety approval of one window; new exact-SHA "
                  "reviewed P1 waiver covers the policy findings (count "
                  "recorded in notes/xmnpu-p2-ab2b-p0a-p0d.md; --no-waiver "
                  "still FAIL); review notes/xmnpu-p2-ab2b-p0a-p0d.md",
        "evidence": "notes/xmnpu-p2-ab2b-p0-design-pack.md; "
                    "notes/xmnpu-p2-ab2b-p0a-p0d.md; "
                    "tools/xmnpu_p2_tma_probe_p0a.py; "
                    "tools/xmnpu_guard.py:9.65f",
    },
    "tma_probe_ab2b_p0a_v3_f32": {
        "description": "P2-AB2b-P0A-V3 single-word f00 differential probe "
                       "(exact SHA binding only): exact 192-word B8 ELF "
                       "with only A f00 word[34] 0xF00000000001B010 -> "
                       "0xF000000000000010; geometry/windows/f10/input/"
                       "expected row0 unchanged; NEW per-variant plan "
                       "tma_ab2b_p0a_v3_m8k8n512.xkg (plan SHA 13ca7a42…, "
                       "new ELF filename probe_ProbeAb2bB8M8K8N512F32_"
                       "1e813f8274.elf + marker P2-AB2b-P0A-V3; B8 plan "
                       "97540bcb… NOT reused); B box rows=8 at "
                       "[0x8000,0xC000), C [0x4000,0x4800), A "
                       "[0x0000,0x0800); the new ELF carries its own SHA + "
                       "filename and this template contract; all "
                       "PLAN_AB2B_P0A_* findings are non-waivable.",
        "status": "offline-structural policy, exact SHA binding only; "
                  "device NOT RUN; device schedulable only after separate "
                  "lead + safety approval of one window; new exact-SHA "
                  "reviewed P1 waiver covers the policy findings (count "
                  "recorded in notes/xmnpu-p2-ab2b-p0a-p0d.md; --no-waiver "
                  "still FAIL); review notes/xmnpu-p2-ab2b-p0a-p0d.md",
        "evidence": "notes/xmnpu-p2-ab2b-p0-design-pack.md; "
                    "notes/xmnpu-p2-ab2b-p0a-p0d.md; "
                    "tools/xmnpu_p2_tma_probe_p0a.py; "
                    "tools/xmnpu_guard.py:9.65f",
    },
    "tma_probe_ab2b_p0a_v2_f32": {
        "description": "P2-AB2b-P0A-V2 single-word f10 differential probe "
                       "(offline only; V2 DEFERRED / NOT SCHEDULABLE): "
                       "exact 192-word B8 ELF with only C f10 word[154] "
                       "0xF100000000001006 -> 0xF10000000000100C (bits3:1 "
                       "3 -> 6, C_SETUP mode 3 -> 6 per Q88; mode 6 may "
                       "read a 24-word C_SETUP and f10 semantics are still "
                       "inferred); geometry/windows/f00/input/expected "
                       "row0 unchanged; NEW per-variant plan "
                       "tma_ab2b_p0a_v2_m8k8n512.xkg (plan SHA 141f1609…, "
                       "new ELF filename probe_ProbeAb2bB8M8K8N512F32_"
                       "5a6cbdfc8e.elf + marker P2-AB2b-P0A-V2; B8 plan "
                       "97540bcb… NOT reused); B box rows=8 at "
                       "[0x8000,0xC000), C [0x4000,0x4800), A "
                       "[0x0000,0x0800); the new ELF carries its own SHA + "
                       "filename and this template contract; all "
                       "PLAN_AB2B_P0A_* findings are non-waivable.",
        "status": "DEFERRED - NOT SCHEDULABLE for any device window; "
                  "needs a separate safety review of C_SETUP mode 3 -> 6 "
                  "(23 -> 24 words, f10 semantics inferred). Offline "
                  "structural policy / exact SHA binding only; device NOT "
                  "RUN; new exact-SHA reviewed P1 waiver covers the policy "
                  "findings (count recorded in notes/xmnpu-p2-ab2b-p0a-"
                  "p0d.md; --no-waiver still FAIL); review notes/xmnpu-"
                  "p2-ab2b-p0a-p0d.md",
        "evidence": "notes/xmnpu-p2-ab2b-p0-design-pack.md; "
                    "notes/xmnpu-p2-ab2b-p0a-p0d.md; "
                    "tools/xmnpu_p2_tma_probe_p0a.py; "
                    "tools/xmnpu_guard.py:9.65f",
    },
    # REVOKED 2026-12-23 08:24: the P-G1 gemm_probe_f32 ELF 9b1b771b… and
    # K=1/2/3 plans are recorded device-failure artifacts (K=1 run FAILED
    # 2026-12-23 08:14, rc=8/no output; K=2/3 never run but frozen with the
    # same failed ELF).  No gemm_probe_f32 template contract is accepted;
    # the checker is kept as forensic reference only (notes §9.45).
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
    # task-75 row-fallback single-pass ELFs (kc-elem; guard review kc-guard2
    # 2026-12-22; probes device PASS 09:51/09:53, §9.32; GC wrappers reviewed
    # §9.33 map to the same kernel bytes and are registered here too).
    # row_affine keeps the stock TileIR v1 pointwise shape; row_param adds
    # T=9 param loads and is bound to the separate exact-SHA contract
    # tileir_pointwise_v1_rowparam (only these SHAs auto-select it).
    "d356818794d4d176921dab6b953a794fae00ea3f86348543040986c5e927114c": "tileir_pointwise_v1",
    "c25b43fba28c74cd3257524aba5a2b985c1caa09b1a4bd54197408245e78cac9": "tileir_pointwise_v1_rowparam",
    # GC-emitted wrappers (module tileir.mida, 2472/2344 B; kernel bytes equal
    # the device-PASS probes; GC wrapper itself not separately run; §9.33).
    "9028b0fa9509f2a37da2389824df9b2e499f8407c3bf16ba9fca87ac198583e7": "tileir_pointwise_v1",
    "c87ec5695e57978c930896f5e5c222276d983aad0ccb76e31184badef60051e9": "tileir_pointwise_v1_rowparam",
    # task-105 item3 P-G1 gemm probe 9b1b771b… (plans 463ccf1e…/7749646a…/
    # 29fbb9ae…) device-FAILED on the approved count=1 window 2026-12-23
    # 08:14 (runner rc=8, StreamSync=10/DeviceSync=10 3806.604 ms, no output;
    # device healthy; K=2/3 never run but frozen with the same failed ELF).
    # All digests are in DEVICE_FAILED_* and must never appear here or in
    # TEMPLATE_CONTRACTS; the structural contract/checker is kept only as a
    # forensic reference (notes §9.45).
    # task-105 P-L2a v3a probe 7d922e37… (plan 1355c70c…) device-FAILED
    # 2026-12-22 21:50 (runner rc=8, StreamSync=14/DeviceSync=14, no output;
    # control PASS; notes §9.44).  Both digests are in DEVICE_FAILED_* and
    # must never appear here or in TEMPLATE_CONTRACTS; the structural
    # contract/checker is kept as forensic reference only.
    # task-93 P-L2a v2a probe 3c46ba06… (plan cbfbe116…) device-FAILED
    # 2026-12-22 15:53 (c all zero, runner healthy; notes §9.38).  Both
    # digests are in DEVICE_FAILED_* and must never appear here or in
    # TEMPLATE_CONTRACTS.  Structural contract/checker kept as forensic
    # reference only.
    # task-92 P-L2a tma_loop_v1 probe 3bc935fe… (with plan 1630b95a…)
    # device-FAILED 2026-12-22 12:15 (c buffer all zero, runner healthy;
    # notes §9.36).  Both digests are in DEVICE_FAILED_* and must never
    # appear here or in TEMPLATE_CONTRACTS.  The earlier 9f5e68ad… probe
    # was never registered (historical only).
    # NOTE: the f16→u8 rowparam GC ELF 170d58ef…11b8 is intentionally NOT
    # listed here: its recipe (756/0c CVT + d40/00 NOP + mixed b4 loads) is
    # outside the v1/rowparam template grammar, exactly like c31 wide; it is
    # only in REVIEWED_P1_ELF_SHA256 (policy-only waiver, device NOT RUN).
    # P-L1-pack v1 (f339c713…a3481) device FAILED 2026-12-22 07:05 and v2
    # (1cf3a633…f992e) device FAILED 2026-12-22 08:32: BOTH are in
    # DEVICE_FAILED_ELF_SHA256 and must never appear here or in
    # TEMPLATE_CONTRACTS.  The multi_tma_pass_v1/v2 template contracts are
    # withdrawn (task-85; notes §9.30/§9.31); any fallback design needs a new
    # ELF digest and fresh static review.
    # P-G1-S1i fixed independent 8-row probe (kc-elem; kc-guard3 review
    # 2026-12-24; device NOT RUN): exact-SHA-only template contract.
    "69dc52d4201420cf186337b54ca09fef45370fbef7127b2971215fd4acd83515":
        "gemm_probe_static_s1i_f32",
    # P-G1-AB0 true A*B probe (kc-elem; kc-guard3 review 2026-12-24;
    # device NOT RUN): exact-SHA-only template contract.
    "30b9ed37007321ec4c75e4049c321a0872f89b00ddf5e254e21bc82215897235":
        "gemm_probe_ab0_f32",
    # P-G1-AB1a A-window 4-byte uniform broadcast probe (kc-asm; kc-guard3
    # review 2026-12-24; device NOT RUN): exact-SHA-only template contract.
    "85a8761e4e7eea9598693b8e630475fe93e6f231a3cf02bbb67a841172258355":
        "gemm_probe_ab1a_f32",
    # P-G1-AB1b K=7 static sequential accumulation probe (kc-elem; kc-guard3
    # review 2026-12-24; device NOT RUN): exact-SHA-only template contract.
    "6ee0522ecf93c92ab61fedfb5a4414cadc5d93f2c4ccf9dbeb51d5958f038115":
        "gemm_probe_ab1b_f32",
    # P-G1-AB2a 3-descriptor DemoAdd probe (kc-elem; kc-guard3 review
    # 2026-12-24; device NOT RUN): exact-SHA-only template contract.
    "7cca64e1d8b31eedfc6fdec9320315866d7d905ffd7709cbc85ccb433ef4f395":
        "gemm_probe_ab2a_3desc_f32",
    # P2-AB2b-B8 3-descriptor DemoAdd B-box8 / K=8 probe (2026-12-28;
    # device NOT RUN): exact-SHA-only template contract.
    "2c789098ea1b94cd174f97aa15aa2fc6bd6bbe73ae1b1461511c4b09fec50018":
        "tma_probe_ab2b_b8_f32",
    # P2-AB2b-M8N 8-node shared-B / K=8 probe (2026-12-29; device PASS
    # 20261229_004200, 16384/16384 bit-exact): exact-SHA-only template
    # contract (same 192-word body as B8).
    "fa430f55455a38d7edcec9c1e3f64982593b36ff13f710eeb6b13f945ea5ceda":
        "tma_probe_ab2b_m8k8_f32",
    # P2-AB2b-W2 single-variable isolation probe (2026-12-29; device NOT
    # RUN): exact-SHA-only template contract.
    "1b34824c652308daf280cb72bca5183ac94d4768bf518ed68ccb3b79dd2aa91b":
        "tma_probe_ab2b_w2_f32",
    # P2-AB2b-W4bLite dispatch=2 K=2 B-box2 probe (2026-12-29; device NOT
    # RUN): NEW independent K=2 ELF; exact-SHA-only template contract.
    "9bda4e7d3d0dddd23f96795f0eb0af49af82275febf8e1c37f2bf7a0c43f3c40":
        "tma_probe_ab2b_w4b_lite_f32",
    # P2-AB2b-P0A V1/V3/V2 single-word f00/f10 differential probes on the
    # B8 192-word ELF (2026-12-29; device NOT RUN): each new ELF SHA maps to
    # its own exact-SHA-only template contract and its own NEW per-variant
    # plan (Q93: new ELF filename -> new plan; B8 plan 97540bcb… NOT reused).
    "71789d7c80abd8c792375f9365d161472fd8b300e9703fd032def86fd7108f4e":
        "tma_probe_ab2b_p0a_v1_f32",
    "1e813f8274ffdd5315de0597b2445cab089e6073e0aa20e3114db4542de39592":
        "tma_probe_ab2b_p0a_v3_f32",
    "5a6cbdfc8e168309505d26bc37665c640a6367c3e2c734a6afd6d1431b8afcb4":
        "tma_probe_ab2b_p0a_v2_f32",
    # P2 E1 pure-VMEM counted-copy probe (kc-elem; kc-guard3 review
    # 2026-12-24; device NOT RUN): exact-SHA-only; the 32-word text is
    # byte-identical to stock copyKernel.  No TEMPLATE_CONTRACTS addition:
    # counted_loop_v1 already exists.  Plan SHA whitelist + exact ELF binding
    # are enforced as hard plan checks (notes/xmnpu-guard-review-e1-vmem-loop.md).
    "4d94ea9aeda6c26c030de4683199ddc3aeff88346100c75a3105a6fa921feed1":
        "counted_loop_v1",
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
TILEIR_V1_ROWPARAM_CONTRACT = "tileir_pointwise_v1_rowparam"
TILEIR_V1_ROWPARAM_INDICES = (0, 1)
TILEIR_V1_ROWPARAM_ALU_B4 = frozenset({0x00, 0x01, 0x02, 0x03})
TILEIR_V1_ROWPARAM_WAIVER_REASON = (
    "template-policy:tileir_pointwise_v1_rowparam structural contract "
    "(exact SHA c25b43fb…cac9; f32 rowparam T=9 param loads; "
    "notes/xmnpu-guard.md §9.32)"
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


def _tileir_v1_check_rowparam_expr(kernel: str, expr: Sequence[int],
                                   expr_start: int, report: Report) -> None:
    """Validate f32 rowparam param-load groups inside a v1 expression.

    The audited rowparam extension emits, for rowparam index k in {0, 1}::

        movi_v(9, 0x2000 + 4*k)   # v9 = param window byte offset
        a00 f32 T=9 load -> vreg  # broadcast param[k] from descriptor B
        sync4                     # flush that load
        f32 vec602 ALU            # consumes the loaded vreg

    v9 is reserved for the param address inside a rowparam expression: no
    other instruction may write or read v9, every T=9 load must belong to a
    complete group, and at least one group must be present.
    """
    n = len(expr)
    for j, w in enumerate(expr):
        f = _decode_word(w)
        idx = expr_start + j
        op = f["op"]
        if op == 0x702 and f["reg"] == 9:
            continue  # group leader, validated below
        if op in (0x702, 0xA00, 0xA20, 0x602, 0x600, 0x758, 0x744) and f["reg"] == 9:
            report.hard("TEMPLATE_BODY",
                        "kernel %s: rowparam mode reserves v9 for the param "
                        "address; %s at body idx %d writes v9"
                        % (kernel, _fmt_word(w), idx), kernel=kernel)
        if op in (0x602, 0x600):
            src_a = f["low"] & 0xF
            src_b = (f["low"] >> 12) & 0xF
            if 9 in (src_a, src_b):
                report.hard("TEMPLATE_BODY",
                            "kernel %s: rowparam mode reserves v9 for the param "
                            "address; ALU at body idx %d reads v9"
                            % (kernel, idx), kernel=kernel)
    j = 0
    groups = 0
    while j < n:
        w = expr[j]
        f = _decode_word(w)
        idx = expr_start + j
        if f["op"] == 0x702 and f["b4"] == 0x02 and f["reg"] == 9:
            allowed_lows = tuple(0x2000 + 4 * k for k in TILEIR_V1_ROWPARAM_INDICES)
            if f["low"] not in allowed_lows:
                report.hard("TEMPLATE_BODY",
                            "kernel %s: rowparam movi_v(9,%#x) at body idx %d: "
                            "only %s (rowparam index 0/1) are allowed"
                            % (kernel, f["low"], idx,
                               "/".join("%#x" % v for v in allowed_lows)),
                            kernel=kernel)
                j += 1
                continue
            if j + 3 >= n:
                report.hard("TEMPLATE_BODY",
                            "kernel %s: truncated rowparam group at body idx %d "
                            "(need movi_v(9), a00 T=9 load, sync4, f32 ALU)"
                            % (kernel, idx), kernel=kernel)
                return
            lw = expr[j + 1]
            lf = _decode_word(lw)
            lkind = _tileir_v1_expr_classify(lw)
            if (lkind != "load" or lf["b4"] != 0x00
                    or ((lf["low"] >> 12) & 0xF) != 9
                    or lf["reg"] == 9):
                report.hard("TEMPLATE_BODY",
                            "kernel %s: rowparam movi_v(9,%#x) at body idx %d "
                            "must be followed by an a00 f32 T=9 load to a "
                            "non-v9 vreg (got %s at idx %d)"
                            % (kernel, f["low"], idx, _fmt_word(lw), idx + 1),
                            kernel=kernel)
            elif expr[j + 2] != TILEIR_V1_SYNC4:
                report.hard("TEMPLATE_BODY",
                            "kernel %s: rowparam load at body idx %d must be "
                            "immediately followed by sync4" % (kernel, idx + 1),
                            kernel=kernel)
            else:
                aw = expr[j + 3]
                af = _decode_word(aw)
                akind = _tileir_v1_expr_classify(aw)
                src_a = af["low"] & 0xF
                src_b = (af["low"] >> 12) & 0xF
                if (akind != "vec602"
                        or af["b4"] not in TILEIR_V1_ROWPARAM_ALU_B4
                        or lf["reg"] not in (src_a, src_b)
                        or af["reg"] == 9):
                    report.hard("TEMPLATE_BODY",
                                "kernel %s: rowparam load at body idx %d must "
                                "be immediately followed by an f32 vec602 ALU "
                                "consuming loaded v%u (got %s at idx %d)"
                                % (kernel, idx + 1, lf["reg"], _fmt_word(aw),
                                   idx + 3), kernel=kernel)
            groups += 1
            j += 4
            continue
        if f["op"] == 0xA00 and ((f["low"] >> 12) & 0xF) == 9:
            report.hard("TEMPLATE_BODY",
                        "kernel %s: T=9 load at body idx %d is not part of a "
                        "rowparam group (needs movi_v(9,0x2000/0x2004), sync4, "
                        "f32 ALU)" % (kernel, idx), kernel=kernel)
        j += 1
    if groups == 0:
        report.hard("TEMPLATE_BODY",
                    "kernel %s: rowparam contract requires at least one "
                    "rowparam f32 T=9 load group" % kernel, kernel=kernel)


def _tileir_v1_check_body(kernel: str, body: Sequence[int], report: Report,
                          n_vreg: int = 16,
                          rowparam: bool = False) -> None:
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
    expected_t = (({8} if uses_a else set()) | ({9} if uses_b else set()))
    if rowparam:
        expected_t = expected_t | {9}
        if not (uses_a and not uses_b and ea == 4 and ec == 4):
            report.hard("TEMPLATE_BODY",
                        "kernel %s: rowparam contract requires offset setup "
                        "uses_a=True/uses_b=False/ea=4/ec=4 (got uses_a=%s/"
                        "uses_b=%s ea=%d ec=%d)"
                        % (kernel, uses_a, uses_b, ea, ec), kernel=kernel)
        if in_b4 != 0x00 or out_b4 != 0x00:
            report.hard("TEMPLATE_BODY",
                        "kernel %s: rowparam contract requires f32 load/a20 "
                        "b4=0x00 (got in=%s out=%#x)"
                        % (kernel, "none" if in_b4 is None else hex(in_b4),
                           out_b4), kernel=kernel)
        _tileir_v1_check_rowparam_expr(kernel, expr, expr_start, report)
    if t_seen != expected_t:
        report.hard("TEMPLATE_BODY",
                    "kernel %s: offset setup uses_a=%s/uses_b=%s disagrees with "
                    "load T set %s (expected %s)"
                    % (kernel, uses_a, uses_b, sorted(t_seen),
                       sorted(expected_t)),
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
                            report: Report, require_meta: bool = True,
                            rowparam: bool = False) -> None:
    """Run exact metadata + layout/control/body checks for one kernel.

    ``rowparam=True`` selects the f32 rowparam extension grammar; it must
    only be used for the exact-SHA-bound rowparam ELF.
    """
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
    _tileir_v1_check_body(kernel, body, report, n_vreg=n_vreg,
                          rowparam=rowparam)


# ---------------------------------------------------------------------------
# PtL1 ``multi_tma_pass_v1/v2`` structural checkers — RETIRED FORENSIC ONLY.
# (task-75/P-L1 rev1+rev2, task-85, notes §9.30/§9.31.)
# Both templates were actually run on the NPU and FAILED: v1 at 07:05 and v2
# at 08:32, with byte-identical wrong output (pass1 not applied).  Both ELF
# digests are in DEVICE_FAILED_ELF_SHA256, both plan digests are in
# DEVICE_FAILED_PLAN_SHA256, and neither contract is registered in
# TEMPLATE_CONTRACTS.  The checkers below are kept so tests can prove that
# the recorded v2 artifact still matches the reviewed structure and that
# mutated words are rejected; they must NOT be re-wired into template-policy
# dispatch or the plan hook.
# ---------------------------------------------------------------------------
# v1 FAIL root cause hypothesis (both passes ended sync7;sync3; stock
# invariant seemed to require sync7+sync3 only before the suffix d4c/06) was
# FALSIFIED by v2: moving sync7/sync3 to the final pass only still produced
# the same output.  Fallback: one graph node per pass (single TMA + loop).
# v2 body is 46 words [64,110), suffix [110,154), NOP pad to 160 words.
MULTI_TMA_PASS_V1_CONTRACT = "multi_tma_pass_v1"  # retired: device FAIL
MULTI_TMA_PASS_V2_CONTRACT = "multi_tma_pass_v2"  # retired: device FAIL
MULTI_TMA_PASS_CONTRACT = MULTI_TMA_PASS_V2_CONTRACT
MULTI_TMA_PASS_RAMP = _tp_word(0x602, 0x33, 0x1100, reg=0, b5l=0xF)
MULTI_TMA_PASS_OFFSETS = (
    _tileir_v1_add(8, 0, 0),
    _tileir_v1_add(8, 8, 8),
    _tileir_v1_add(10, 0, 0),
    _tileir_v1_add(10, 10, 10),
    _tileir_v1_movi_v(11, 0x4000),
    _tileir_v1_add(10, 10, 11),
)
MULTI_TMA_PASS_LOAD = _tp_word(0xA00, 0x00, 0x04108000, reg=1, b5l=0)
MULTI_TMA_PASS_STORE = _tp_word(0xA20, 0x00, 0x04100000, reg=1, b5l=0)
MULTI_TMA_PASS_MUL = _tp_word(0x602, 0x00, 0x3101, reg=1, b5l=0xF)
MULTI_TMA_PASS_ADD = _tp_word(0x602, 0x01, 0x3101, reg=1, b5l=0xF)
MULTI_TMA_PASS_BODY_START = 64
MULTI_TMA_PASS_V1_BODY_WORDS = 48
MULTI_TMA_PASS_BODY_WORDS = 46
MULTI_TMA_PASS_V2_SUFFIX_START = 110
MULTI_TMA_PASS_V2_LOGICAL_WORDS = 154
MULTI_TMA_PASS_V2_WORDS = 160
MULTI_TMA_PASS_ALLOWED_OPS = frozenset({0x702, 0x602, 0xA00, 0xA20, 0xD60})


def _multi_tma_pass_v1_candidate_words(words: Sequence[int]) -> bool:
    """Recognize the 2-pass P-L1 skeleton without trusting metadata.

    A full pass/body grammar check is still required; this only selects the
    contract during --template-policy auto detection.
    """
    ws = tuple(int(w) & 0xFFFFFFFFFFFFFFFF for w in words)
    if len(ws) < 156 or len(ws) % 16:
        return False
    if tuple(ws[:9]) != _tileir_v1_presave_candidates(9)[0]:
        return False
    if tuple(ws[9:64]) != TILEIR_V1_PREFIX:
        return False
    return tuple(ws[64:66]) == TILEIR_V1_HEAD


def _multi_tma_pass_v1_parse_pass(kernel: str, words: Sequence[int],
                                  pos: int, pass_no: int,
                                  report: Report) -> Optional[int]:
    """Parse one exact f32 pass at ``pos``; return the next word or None."""
    start = pos

    def expect(word: int, code: str, desc: str) -> bool:
        nonlocal pos
        if pos >= len(words):
            report.hard(code, "kernel %s: pass%d truncated at word idx %d "
                        "while expecting %s" % (kernel, pass_no, pos, desc),
                        kernel=kernel)
            return False
        if words[pos] != word:
            report.hard(code, "kernel %s: pass%d word idx %d expected %s "
                        "(%s), got %s" % (kernel, pass_no, pos, _fmt_word(word),
                                          desc, _fmt_word(words[pos])),
                        kernel=kernel)
            return False
        pos += 1
        return True

    # Pass head: movi_v(1,0) + fixed lane RAMP.
    if not expect(_tileir_v1_movi_v(1, 0), "TEMPLATE_BODY",
                  "pass head movi_v(1,0)"):
        return None
    if not expect(MULTI_TMA_PASS_RAMP, "TEMPLATE_BODY",
                  "pass head RAMP 602/33 low=0x1100"):
        return None
    # Fixed f32 build_offsets (v8/v9/v10 setup; includes C base 0x4000).
    for j, w in enumerate(MULTI_TMA_PASS_OFFSETS):
        if not expect(w, "TEMPLATE_BODY", "offset setup word %d" % j):
            return None
    # Optional base-constant adds: movi_v(11,B) + add reg=v8/v10 + v11.
    # B must be 0 or 1024; base_a and base_c must agree and only v8/v10 may be
    # updated (v9 modification is rejected).
    base_a = 0
    base_c = 0
    while pos + 1 < len(words):
        f0 = _decode_word(words[pos])
        f1 = _decode_word(words[pos + 1])
        if not (f0["op"] == 0x702 and f0["b4"] == 0x02
                and f0["b5l"] == 0xF and f0["reg"] == 11
                and f0["low"] in (0, 1024)):
            break
        reg = None
        for cand in (8, 10):
            if words[pos + 1] == _tileir_v1_add(cand, cand, 11):
                reg = cand
                break
        if reg is None:
            break
        base = f0["low"]
        if reg == 8:
            base_a += base
        else:
            base_c += base
        pos += 2
    if base_a != base_c:
        report.hard("TEMPLATE_BODY",
                    "kernel %s: pass%d base_a=%d != base_c=%d"
                    % (kernel, pass_no, base_a, base_c), kernel=kernel)
        return None
    want_base = 0 if pass_no == 1 else 1024
    if base_a != want_base:
        report.hard("TEMPLATE_BODY",
                    "kernel %s: pass%d base must be %d (got %d)"
                    % (kernel, pass_no, want_base, base_a), kernel=kernel)
        return None
    # Load A exactly once; reject a20-before-a00 explicitly for diagnostics.
    if pos < len(words) and words[pos] == MULTI_TMA_PASS_STORE:
        report.hard("TEMPLATE_BODY",
                    "kernel %s: pass%d a20 store appears before a00 load at "
                    "word idx %d" % (kernel, pass_no, pos), kernel=kernel)
        return None
    if not expect(MULTI_TMA_PASS_LOAD, "TEMPLATE_BODY",
                  "a00 T=8 reg=1 load A (low=0x04108000)"):
        return None
    # Param load + mul + param load + add.  pass0 uses p6 then p7;
    # pass1 swaps to p7 then p6 (the probe's second affine).
    slot_first, slot_second = (13, 14) if pass_no == 1 else (14, 13)
    if not expect(_tileir_v1_movi_v(3, 0), "TEMPLATE_BODY",
                  "movi_v(3,0) before first parameter"):
        return None
    if not expect(_tileir_v1_add(3, slot_first, 3), "TEMPLATE_BODY",
                  "parameter slot v%d add into v3" % slot_first):
        return None
    if not expect(TILEIR_V1_SYNC4, "TEMPLATE_SYNC",
                  "sync(1,0,0,4) after load/parameter"):
        return None
    if not expect(MULTI_TMA_PASS_MUL, "TEMPLATE_BODY",
                  "f32 mul v1=v1*v3 (602/00 low=0x3101)"):
        return None
    if not expect(_tileir_v1_movi_v(3, 0), "TEMPLATE_BODY",
                  "movi_v(3,0) before second parameter"):
        return None
    if not expect(_tileir_v1_add(3, slot_second, 3), "TEMPLATE_BODY",
                  "parameter slot v%d add into v3" % slot_second):
        return None
    if not expect(MULTI_TMA_PASS_ADD, "TEMPLATE_BODY",
                  "f32 add v1=v1+v3 (602/01 low=0x3101)"):
        return None
    if not expect(TILEIR_V1_SYNC_CANON, "TEMPLATE_SYNC",
                  "canonical sync(1,0,0,1) after ALU"):
        return None
    # Store address: v0 = v10 + v11 (v11=0 in the reviewed recipe).
    if not expect(_tileir_v1_movi_v(11, 0), "TEMPLATE_BODY",
                  "movi_v(11,0) before v0=v10+v11"):
        return None
    if not expect(_tileir_v1_add(0, 10, 11), "TEMPLATE_BODY",
                  "v0=v10+v11 add (602/14 low=0xb10a)"):
        return None
    if pos < len(words) and words[pos] == MULTI_TMA_PASS_LOAD:
        report.hard("TEMPLATE_BODY",
                    "kernel %s: pass%d duplicate a00 load at word idx %d"
                    % (kernel, pass_no, pos), kernel=kernel)
        return None
    if not expect(MULTI_TMA_PASS_STORE, "TEMPLATE_BODY",
                  "a20 T=0 reg=1 store C (low=0x04100000)"):
        return None
    if pos < len(words) and words[pos] == MULTI_TMA_PASS_STORE:
        report.hard("TEMPLATE_BODY",
                    "kernel %s: pass%d duplicate a20 store at word idx %d"
                    % (kernel, pass_no, pos), kernel=kernel)
        return None
    if not expect(TILEIR_V1_SYNC7, "TEMPLATE_SYNC",
                  "pass tail sync(1,0,0,7)"):
        return None
    if not expect(TILEIR_V1_SYNC3, "TEMPLATE_SYNC",
                  "pass tail sync(2,0,0,3)"):
        return None
    return pos


def _multi_tma_pass_v1_check_kernel(kernel: str, words: Sequence[int],
                                    raw: Optional[Dict[str, Any]],
                                    report: Report,
                                    require_meta: bool = True) -> None:
    """Validate the exact two-pass P-L1-pack recipe."""
    if require_meta:
        if raw is None:
            report.hard("TEMPLATE_META",
                        "kernel %s: missing kernel metadata sections for "
                        "multi_tma_pass_v1" % kernel, kernel=kernel)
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
    n = len(ws)
    if n < 156 or n % 16:
        report.hard("TEMPLATE_LAYOUT",
                    "kernel %s: multi_tma_pass_v1 requires 128B-aligned text "
                    "with >=156 words (2 passes + stock skeleton); got %d words"
                    % (kernel, n), kernel=kernel)
        return
    presave = _tileir_v1_presave_candidates(9)[0]
    if tuple(ws[:9]) != presave:
        diffs = [i for i in range(9) if ws[i] != presave[i]]
        report.hard("TEMPLATE_SKELETON",
                    "kernel %s: presave words do not match exact "
                    "_presave_words([6,7]) (diffs=%s)" % (kernel, diffs),
                    kernel=kernel)
        return
    if tuple(ws[9:64]) != TILEIR_V1_PREFIX:
        diffs = [i for i in range(55)
                 if ws[9 + i] != TILEIR_V1_PREFIX[i]]
        report.hard("TEMPLATE_SKELETON",
                    "kernel %s: stock 55-word prefix at words 9..63 mismatch "
                    "(diffs=%s)" % (kernel, diffs[:8]), kernel=kernel)
        return
    hits = [i for i in range(64, n - 43)
            if tuple(ws[i:i + 44]) == TILEIR_V1_SUFFIX]
    if len(hits) != 1:
        report.hard("TEMPLATE_LAYOUT",
                    "kernel %s: stock 44-word suffix must occur exactly once "
                    "after the body (found %s)" % (kernel, hits),
                    kernel=kernel)
        return
    suf = hits[0]
    if suf + 44 > n:  # pragma: no cover - hits range guards this
        report.hard("TEMPLATE_LAYOUT",
                    "kernel %s: suffix at idx %d extends past text end"
                    % (kernel, suf), kernel=kernel)
        return
    for j in range(suf + 44, n):
        if ws[j] != TILEIR_V1_NOP:
            report.hard("TEMPLATE_LAYOUT",
                        "kernel %s: trailing word idx %d after suffix is not "
                        "NOP (got %s)" % (kernel, j, _fmt_word(ws[j])),
                        kernel=kernel)
            break
    # Control/marker context and CFG reachability (stock branch/EXIT).
    _tileir_v1_check_control(kernel, ws, 9, suf, report)
    if suf - MULTI_TMA_PASS_BODY_START != MULTI_TMA_PASS_V1_BODY_WORDS:
        report.hard("TEMPLATE_BODY",
                    "kernel %s: multi_tma_pass_v1 requires exactly 2 passes "
                    "(%d body words at words 64..111); got %d body words "
                    "(suffix at idx %d)" % (kernel, MULTI_TMA_PASS_V1_BODY_WORDS,
                                            suf - MULTI_TMA_PASS_BODY_START,
                                            suf), kernel=kernel)
        return
    body_end = suf
    # Up-front opcode audit: body may contain only the whitelisted multi-pass
    # ops (no c00/control/TMA-store ops; RAMP/branches are not allowed).
    for i in range(MULTI_TMA_PASS_BODY_START, body_end):
        op = _decode_word(ws[i])["op"]
        if op in TILEIR_V1_CTRL_OPS:
            report.hard("TEMPLATE_CONTROL",
                        "kernel %s: control-flow op %#x inside pass body idx %d"
                        % (kernel, op, i), kernel=kernel)
        elif op not in MULTI_TMA_PASS_ALLOWED_OPS:
            report.hard("TEMPLATE_OP",
                        "kernel %s: unverified/unknown opcode in pass body idx "
                        "%d (%s)" % (kernel, i, _fmt_word(ws[i])),
                        kernel=kernel)
    pos = MULTI_TMA_PASS_BODY_START
    for pass_no in (1, 2):
        nxt = _multi_tma_pass_v1_parse_pass(kernel, ws, pos, pass_no, report)
        if nxt is None:
            return
        pos = nxt
    if pos != body_end:
        report.hard("TEMPLATE_BODY",
                    "kernel %s: unexpected body words after pass2 at idx %d..%d"
                    % (kernel, pos, body_end - 1), kernel=kernel)


def _multi_tma_pass_v2_candidate_words(words: Sequence[int]) -> bool:
    """Recognize the v2 two-pass skeleton without trusting metadata.

    v2 keeps the stock presave/prefix and starts the body with the same
    movi_v(1,0)+RAMP head, but pass0 ends at a20 (20 words) and pass1 starts at
    word 84; the stock suffix starts at word 110.
    """
    ws = tuple(int(w) & 0xFFFFFFFFFFFFFFFF for w in words)
    if len(ws) < MULTI_TMA_PASS_V2_LOGICAL_WORDS or len(ws) % 16:
        return False
    if tuple(ws[:9]) != _tileir_v1_presave_candidates(9)[0]:
        return False
    if tuple(ws[9:64]) != TILEIR_V1_PREFIX:
        return False
    if tuple(ws[64:66]) != TILEIR_V1_HEAD:
        return False
    # Canonical v2: pass1 begins at 84.  Also accept a mutated pass1 head /
    # suffix if the layout still has the v2 suffix position, so structural
    # diagnostics are produced instead of silently falling through.
    return (ws[84] == _tileir_v1_movi_v(1, 0)
            or tuple(ws[110:154]) == TILEIR_V1_SUFFIX)


def _multi_tma_pass_v2_parse_pass(kernel: str, words: Sequence[int],
                                  pos: int, pass_no: int,
                                  report: Report) -> Optional[int]:
    """Parse one v2 f32 pass at ``pos``; return the next word or None.

    Pass 0 (pass_no=1) MUST end at a20: a sync7/sync3 there is the exact v1
    device-failure pattern and is rejected explicitly.  Pass 1 (pass_no=2)
    must end with a20; sync7; sync3, immediately followed by the stock suffix.
    """
    def expect(word: int, code: str, desc: str) -> bool:
        nonlocal pos
        if pos >= len(words):
            report.hard(code, "kernel %s: pass%d truncated at word idx %d "
                        "while expecting %s" % (kernel, pass_no, pos, desc),
                        kernel=kernel)
            return False
        if words[pos] != word:
            report.hard(code, "kernel %s: pass%d word idx %d expected %s "
                        "(%s), got %s" % (kernel, pass_no, pos, _fmt_word(word),
                                          desc, _fmt_word(words[pos])),
                        kernel=kernel)
            return False
        pos += 1
        return True

    if not expect(_tileir_v1_movi_v(1, 0), "TEMPLATE_BODY",
                  "pass head movi_v(1,0)"):
        return None
    if not expect(MULTI_TMA_PASS_RAMP, "TEMPLATE_BODY",
                  "pass head RAMP 602/33 low=0x1100"):
        return None
    for j, w in enumerate(MULTI_TMA_PASS_OFFSETS):
        if not expect(w, "TEMPLATE_BODY", "offset setup word %d" % j):
            return None
    base_a = 0
    base_c = 0
    while pos + 1 < len(words):
        f0 = _decode_word(words[pos])
        f1 = _decode_word(words[pos + 1])
        if not (f0["op"] == 0x702 and f0["b4"] == 0x02
                and f0["b5l"] == 0xF and f0["reg"] == 11
                and f0["low"] in (0, 1024)):
            break
        reg = None
        for cand in (8, 10):
            if words[pos + 1] == _tileir_v1_add(cand, cand, 11):
                reg = cand
                break
        if reg is None:
            break
        base = f0["low"]
        if reg == 8:
            base_a += base
        else:
            base_c += base
        pos += 2
    if base_a != base_c:
        report.hard("TEMPLATE_BODY",
                    "kernel %s: pass%d base_a=%d != base_c=%d"
                    % (kernel, pass_no, base_a, base_c), kernel=kernel)
        return None
    want_base = 0 if pass_no == 1 else 1024
    if base_a != want_base:
        report.hard("TEMPLATE_BODY",
                    "kernel %s: pass%d base must be %d (got %d)"
                    % (kernel, pass_no, want_base, base_a), kernel=kernel)
        return None
    if pos < len(words) and words[pos] == MULTI_TMA_PASS_STORE:
        report.hard("TEMPLATE_BODY",
                    "kernel %s: pass%d a20 store appears before a00 load at "
                    "word idx %d" % (kernel, pass_no, pos), kernel=kernel)
        return None
    if not expect(MULTI_TMA_PASS_LOAD, "TEMPLATE_BODY",
                  "a00 T=8 reg=1 load A (low=0x04108000)"):
        return None
    slot_first, slot_second = (13, 14) if pass_no == 1 else (14, 13)
    if not expect(_tileir_v1_movi_v(3, 0), "TEMPLATE_BODY",
                  "movi_v(3,0) before first parameter"):
        return None
    if not expect(_tileir_v1_add(3, slot_first, 3), "TEMPLATE_BODY",
                  "parameter slot v%d add into v3" % slot_first):
        return None
    if not expect(TILEIR_V1_SYNC4, "TEMPLATE_SYNC",
                  "sync(1,0,0,4) after load/parameter"):
        return None
    if not expect(MULTI_TMA_PASS_MUL, "TEMPLATE_BODY",
                  "f32 mul v1=v1*v3 (602/00 low=0x3101)"):
        return None
    if not expect(_tileir_v1_movi_v(3, 0), "TEMPLATE_BODY",
                  "movi_v(3,0) before second parameter"):
        return None
    if not expect(_tileir_v1_add(3, slot_second, 3), "TEMPLATE_BODY",
                  "parameter slot v%d add into v3" % slot_second):
        return None
    if not expect(MULTI_TMA_PASS_ADD, "TEMPLATE_BODY",
                  "f32 add v1=v1+v3 (602/01 low=0x3101)"):
        return None
    if not expect(TILEIR_V1_SYNC_CANON, "TEMPLATE_SYNC",
                  "canonical sync(1,0,0,1) after ALU"):
        return None
    if not expect(_tileir_v1_movi_v(11, 0), "TEMPLATE_BODY",
                  "movi_v(11,0) before v0=v10+v11"):
        return None
    if not expect(_tileir_v1_add(0, 10, 11), "TEMPLATE_BODY",
                  "v0=v10+v11 add (602/14 low=0xb10a)"):
        return None
    if pos < len(words) and words[pos] == MULTI_TMA_PASS_LOAD:
        report.hard("TEMPLATE_BODY",
                    "kernel %s: pass%d duplicate a00 load at word idx %d"
                    % (kernel, pass_no, pos), kernel=kernel)
        return None
    if not expect(MULTI_TMA_PASS_STORE, "TEMPLATE_BODY",
                  "a20 T=0 reg=1 store C (low=0x04100000)"):
        return None
    if pos < len(words) and words[pos] == MULTI_TMA_PASS_STORE:
        report.hard("TEMPLATE_BODY",
                    "kernel %s: pass%d duplicate a20 store at word idx %d"
                    % (kernel, pass_no, pos), kernel=kernel)
        return None
    if pass_no == 1:
        # v2 non-final pass must stop at a20.  Reject the retired v1 pattern
        # (and any sync7/sync3) explicitly so the device-FAIL shape cannot
        # pass by accident.
        if pos < len(words) and words[pos] in (TILEIR_V1_SYNC7, TILEIR_V1_SYNC3):
            report.hard("TEMPLATE_SYNC",
                        "kernel %s: multi_tma_pass_v2 pass1 (non-final pass) "
                        "must end at a20; found %s at word idx %d (retired v1 "
                        "mid-body sync7/sync3 pattern)"
                        % (kernel, _fmt_word(words[pos]), pos), kernel=kernel)
            return None
        return pos
    if not expect(TILEIR_V1_SYNC7, "TEMPLATE_SYNC",
                  "final pass sync(1,0,0,7)"):
        return None
    if not expect(TILEIR_V1_SYNC3, "TEMPLATE_SYNC",
                  "final pass sync(2,0,0,3)"):
        return None
    return pos


def _multi_tma_pass_v2_check_kernel(kernel: str, words: Sequence[int],
                                    raw: Optional[Dict[str, Any]],
                                    report: Report,
                                    require_meta: bool = True) -> None:
    """Validate the exact two-pass P-L1 v2 recipe."""
    if require_meta:
        if raw is None:
            report.hard("TEMPLATE_META",
                        "kernel %s: missing kernel metadata sections for "
                        "multi_tma_pass_v2" % kernel, kernel=kernel)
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
    n = len(ws)
    if n != MULTI_TMA_PASS_V2_WORDS:
        report.hard("TEMPLATE_LAYOUT",
                    "kernel %s: multi_tma_pass_v2 requires exactly %d words "
                    "(154 logical + 6 NOP pad, 128B aligned); got %d words"
                    % (kernel, MULTI_TMA_PASS_V2_WORDS, n),
                    kernel=kernel)
        return
    presave = _tileir_v1_presave_candidates(9)[0]
    if tuple(ws[:9]) != presave:
        diffs = [i for i in range(9) if ws[i] != presave[i]]
        report.hard("TEMPLATE_SKELETON",
                    "kernel %s: presave words do not match exact "
                    "_presave_words([6,7]) (diffs=%s)" % (kernel, diffs),
                    kernel=kernel)
        return
    if tuple(ws[9:64]) != TILEIR_V1_PREFIX:
        diffs = [i for i in range(55) if ws[9 + i] != TILEIR_V1_PREFIX[i]]
        report.hard("TEMPLATE_SKELETON",
                    "kernel %s: stock 55-word prefix at words 9..63 mismatch "
                    "(diffs=%s)" % (kernel, diffs[:8]), kernel=kernel)
        return
    hits = [i for i in range(64, n - 43)
            if tuple(ws[i:i + 44]) == TILEIR_V1_SUFFIX]
    if len(hits) != 1:
        report.hard("TEMPLATE_LAYOUT",
                    "kernel %s: stock 44-word suffix must occur exactly once "
                    "after the body (found %s)" % (kernel, hits), kernel=kernel)
        return
    suf = hits[0]
    if suf != MULTI_TMA_PASS_V2_SUFFIX_START:
        report.hard("TEMPLATE_LAYOUT",
                    "kernel %s: multi_tma_pass_v2 requires stock suffix at "
                    "word idx %d (pass0 20w + pass1 26w); got idx %d"
                    % (kernel, MULTI_TMA_PASS_V2_SUFFIX_START, suf),
                    kernel=kernel)
        return
    if suf + 44 > n:
        report.hard("TEMPLATE_LAYOUT",
                    "kernel %s: suffix at idx %d extends past text end"
                    % (kernel, suf), kernel=kernel)
        return
    for j in range(suf + 44, n):
        if ws[j] != TILEIR_V1_NOP:
            report.hard("TEMPLATE_LAYOUT",
                        "kernel %s: trailing word idx %d after suffix is not "
                        "NOP (got %s)" % (kernel, j, _fmt_word(ws[j])),
                        kernel=kernel)
            break
    _tileir_v1_check_control(kernel, ws, 9, suf, report)
    if suf - MULTI_TMA_PASS_BODY_START != MULTI_TMA_PASS_BODY_WORDS:
        report.hard("TEMPLATE_BODY",
                    "kernel %s: multi_tma_pass_v2 requires exactly 46 body "
                    "words at 64..109 (20 pass0 + 26 pass1); got %d body words "
                    "(suffix at idx %d)" % (kernel, suf - MULTI_TMA_PASS_BODY_START,
                                            suf), kernel=kernel)
        return
    body_end = suf
    for i in range(MULTI_TMA_PASS_BODY_START, body_end):
        op = _decode_word(ws[i])["op"]
        if op in TILEIR_V1_CTRL_OPS:
            report.hard("TEMPLATE_CONTROL",
                        "kernel %s: control-flow op %#x inside pass body idx %d"
                        % (kernel, op, i), kernel=kernel)
        elif op not in MULTI_TMA_PASS_ALLOWED_OPS:
            report.hard("TEMPLATE_OP",
                        "kernel %s: unverified/unknown opcode in pass body idx "
                        "%d (%s)" % (kernel, i, _fmt_word(ws[i])), kernel=kernel)
    pos = MULTI_TMA_PASS_BODY_START
    for pass_no in (1, 2):
        nxt = _multi_tma_pass_v2_parse_pass(kernel, ws, pos, pass_no, report)
        if nxt is None:
            return
        pos = nxt
    if pos != body_end:
        report.hard("TEMPLATE_BODY",
                    "kernel %s: unexpected body words after pass2 at idx %d..%d"
                    % (kernel, pos, body_end - 1), kernel=kernel)
    # Explicit adjacency invariant: final sync3 must immediately precede the
    # stock suffix d4c/06 marker.
    if body_end >= 2 and (ws[body_end - 2] != TILEIR_V1_SYNC7
                          or ws[body_end - 1] != TILEIR_V1_SYNC3):
        report.hard("TEMPLATE_SYNC",
                    "kernel %s: final pass must end sync7;sync3 immediately "
                    "before suffix d4c/06 at idx %d" % (kernel, body_end),
                    kernel=kernel)


# ---------------------------------------------------------------------------
# task-92 P-L2a ``tma_loop_v1`` exact-SHA structural contract (kc-asm
# task-87 probe; guard review kc-guard2 2026-12-22; notes §9.35/§9.36).
#
# RETIRED 2026-12-22 12:18 after the 12:15 device FAIL (c buffer all zero,
# runner healthy; notes §9.36).  The ELF (3bc935fe…) and plan (1630b95a…)
# are hard device-failure rejections and no template contract is registered;
# the constants, checker and plan checker below are forensic references only.
# Any fixed probe needs a NEW ELF digest and a fresh static review.
#
# Bound to one probe ELF digest only (PROBE_TMA_LOOP_F32, 2040 B, text 64
# words = 49 logical + 15 NOP pad; final probe per lead decision B
# 2026-12-22 11:57).  device NOT RUN: the two-descriptor
# binding (A slot0 -> window 0x0000, C slot2 -> window 0x2000), the TMA
# load/store inside the counted loop (a00 wait d60/01 b5l=4, a20 after
# b5l=1), the offset advance (v4/v5 += 2048 B per iteration) and the
# post-loop SYNC7+SYNC3 drain are structurally reviewed only.  The first
# device run must be a lead-approved single locked window.
#
# Recipe (all words exact; no free operands):
#   words 0..14   stock copyKernel 15-word prologue, word 15 d44/02 ->
#                 epilogue idx 45 (early exit executes no TMA)
#   words 16..19  exactly 2 TMA descriptors in 2 pairs:
#                   c00/50 reg16 low 0x0800  + c00/20 reg0 low 0x20800 (A)
#                   c00/50 reg16 low 0x0802  + c00/20 reg2 low 0x20802 (C)
#   words 20..27  fixed setup (v1=0, v4=0x100, v5=0x2000, v12=0x800,
#                 v13=1.0f, RAMP 0x1100; unchanged from reviewed probe)
#   word 28       stock d4c/06 body marker (a00 前; fixed, decision B)
#   words 29..40  single counted loop: a00 T=4 load; d60/01 b5l=4 stock
#                 TMA load wait; 602/01 f32 v1 += 1.0; d60/01 b5l=1;
#                 movi_v11=0; 602/14 v0=v5; a20 T=0 store; 602/14 v4+=2048,
#                 v5+=2048; movi_s s12=s13=7; d02/13 0xc004
#   word 41       d4c/02 -> 29 (loop back-edge)
#   words 42..48  SYNC7(1,0,0,7) + SYNC3(2,0,0,3) ONLY here, then stock
#                 d4c/06 body marker at idx44 (SYNC3 后、epilogue 前),
#                 epilogue d00/21 0x80f7, EXIT, 2x NOP; optional word 47 NOP
# Forbidden anywhere in the logical 47 words: d4c/06, f00, d02/06, d54,
# >2 descriptors / extra a00/a20, box>512 (plan side), unknown d00.
# ---------------------------------------------------------------------------
TMA_LOOP_V1_CONTRACT = "tma_loop_v1"
TMA_LOOP_V1_KERNEL = "ProbeTmaLoopF32"
TMA_LOOP_V1_SHA256 = "3bc935fea2056d05cdfce92e67db812aa572fcf470f0c3276a093ed4b80500f6"
TMA_LOOP_V1_ABI = bytes.fromhex("201000013026000018000000")
TMA_LOOP_V1_INFO = bytes.fromhex("000000000000000007000000")
TMA_LOOP_V1_ARG = bytes.fromhex("000302030403")
TMA_LOOP_V1_LOGICAL_WORDS = 49
TMA_LOOP_V1_WORDS = 64
TMA_LOOP_V1_PREFIX_WORDS = 15
TMA_LOOP_V1_BRANCH_IDX = 15
TMA_LOOP_V1_EPILOGUE_IDX = 45
TMA_LOOP_V1_LOOP_HEAD = 29
TMA_LOOP_V1_LOOP_END = 41
TMA_LOOP_V1_MARKER_IDX = (28, 44)
TMA_LOOP_V1_MARKER_WORD = _tp_word(0xD4C, 0x06, 0, reg=0x0)
TMA_LOOP_V1_LOAD_WORD = _tp_word(0xA00, 0x00, 0x04104000, reg=1, b5l=0)
TMA_LOOP_V1_LOAD_WAIT = _tp_word(0xD60, 0x01, 0, reg=0, b5l=4)
TMA_LOOP_V1_STORE_READY = _tp_word(0xD60, 0x01, 0, reg=0, b5l=1)
TMA_LOOP_V1_STORE_WORD = _tp_word(0xA20, 0x00, 0x04100000, reg=1, b5l=0)
TMA_LOOP_V1_DESCRIPTORS = (
    _tp_word(0xC00, 0x50, 0x00000800, reg=0x10, b5l=0xF),
    _tp_word(0xC00, 0x20, 0x00020800, reg=0x0, b5l=0xF),
    _tp_word(0xC00, 0x50, 0x00000802, reg=0x10, b5l=0xF),
    _tp_word(0xC00, 0x20, 0x00020802, reg=0x2, b5l=0xF),
)
TMA_LOOP_V1_SETUP = (
    0x70201F0200000000,  # movi_v(1, 0) ramp head
    0x60200F3300001100,  # RAMP low 0x1100
    0x60204F1400000100,  # v4 = 0x100
    0x60204F1400004104,  # v4 (A block offset setup)
    0x70205F0200002000,  # v5 = 0x2000 (C window)
    0x60205F1400005104,
    0x7020CF0200000800,  # v12 = 0x800 (2048 B stride)
    0x7020DF023F800000,  # v13 = 1.0f
)
TMA_LOOP_V1_LOOP_WORDS = {
    29: TMA_LOOP_V1_LOAD_WORD,
    30: TMA_LOOP_V1_LOAD_WAIT,
    31: 0x60201F010000D101,  # 602/01 f32 v1 += 1.0
    32: TEMPLATE_SYNC_CANON,
    33: 0x7020BF0200000000,  # movi_v(11, 0)
    34: 0x60200F140000B105,  # 602/14 v0 = v5 (+0)
    35: TMA_LOOP_V1_STORE_WORD,
    36: 0x60204F140000C104,  # 602/14 v4 += 0x800
    37: 0x60205F140000C105,  # 602/14 v5 += 0x800
    38: 0xD200CF0000000007,  # movi_s s12 = 7
    39: 0xD200DF0000000007,  # movi_s s13 = 7
    40: 0xD02FAF130000C004,  # d02/13 loop step low 0xc004
}
TMA_LOOP_V1_WAIVER_REASON = (
    "tma_loop_v1 exact-SHA structural contract passed (task-92; "
    "kc-asm probe 3bc935fe…; 2 descriptors A@slot0/C@slot2, u64 count "
    "slot4, a00/d60 b5l=4 wait/d60 b5l=1/a20 counted loop bracketed by "
    "two fixed stock d4c/06 markers at idx28/44, post-loop SYNC7+SYNC3; "
    "device NOT RUN): sync policy findings downgraded "
    "to waived WARN without SHA-256 enrollment")


def _tma_loop_v1_check_kernel(kernel: str, words: Sequence[int],
                              raws: Optional[Dict[str, Any]],
                              report: Report,
                              require_meta: bool = True) -> None:
    """Exact structural check for the kc-asm P-L2a ProbeTmaLoopF32 probe."""
    ws = [int(w) & 0xFFFFFFFFFFFFFFFF for w in words]
    err_count = 0

    def bad(code: str, msg: str, idx: Optional[int] = None,
            key: Any = None) -> None:
        nonlocal err_count
        err_count += 1
        if idx is not None:
            msg = "word idx %d: %s" % (idx, msg)
        report.hard(code, "kernel %s: %s" % (kernel, msg), kernel=kernel,
                    key=key if key is not None else ("tma_loop", code, idx))

    if kernel != TMA_LOOP_V1_KERNEL:
        bad("TEMPLATE_NAME",
            "tma_loop_v1 exact-SHA contract is bound to kernel %r; got %r"
            % (TMA_LOOP_V1_KERNEL, kernel))
    if require_meta:
        if raws is None:
            bad("TEMPLATE_META", "missing kernel metadata (.k_abi/.k_info/.k_arg)")
        else:
            abi = raws.get("abi")
            info = raws.get("info")
            arg = raws.get("arg")
            if abi is None or info is None or arg is None:
                bad("TEMPLATE_META",
                    "missing .k_abi/.k_info/.k_arg (abi=%r info=%r arg=%r)"
                    % (abi is not None, info is not None, arg is not None))
            elif (abi, info, arg) != (TMA_LOOP_V1_ABI, TMA_LOOP_V1_INFO,
                                      TMA_LOOP_V1_ARG):
                bad("TEMPLATE_META",
                    "tma_loop_v1 requires exact metadata abi=%s info=%s arg=%s; "
                    "got abi=%s info=%s arg=%s"
                    % (TMA_LOOP_V1_ABI.hex(), TMA_LOOP_V1_INFO.hex(),
                       TMA_LOOP_V1_ARG.hex(), abi.hex(), info.hex(),
                       arg.hex()))
    n = len(ws)
    if n not in (TMA_LOOP_V1_LOGICAL_WORDS, TMA_LOOP_V1_WORDS):
        bad("TEMPLATE_LAYOUT",
            "requires exactly 49 logical words (64 with a 15-word alignment "
            "NOP pad); got %d words" % n)
        return
    if n == TMA_LOOP_V1_WORDS:
        for i in range(TMA_LOOP_V1_LOGICAL_WORDS, TMA_LOOP_V1_WORDS):
            if ws[i] != TEMPLATE_NOP_WORD:
                bad("TEMPLATE_LAYOUT",
                    "64-word aligned text requires words 49..63 = NOP %s; "
                    "got %s at idx %d"
                    % (_fmt_word(TEMPLATE_NOP_WORD), _fmt_word(ws[i]), i), i)
                break
    logical = ws[:TMA_LOOP_V1_LOGICAL_WORDS]

    # ---- forbidden forms anywhere in the logical 49 words ---------------
    # The ONLY d4c/06 forms allowed are the two fixed stock body markers
    # at idx28 (a00 前) and idx44 (SYNC7+SYNC3 后、epilogue 前), added
    # 2026-12-22 after lead decision B (kc-asm final probe 3bc935fea2);
    # every other d4c/06 remains fail-closed.
    seen_forbid: Set[Tuple[str, int]] = set()
    for i, w in enumerate(logical):
        f = _decode_word(w)
        op, b4 = f["op"], f["b4"]
        if op == 0xD4C and b4 == 0x06:
            if i not in TMA_LOOP_V1_MARKER_IDX or w != TMA_LOOP_V1_MARKER_WORD:
                bad("TEMPLATE_CONTROL",
                    "d4c/06 fixed-segment marker is only allowed as the exact "
                    "stock form %s at idx 28 or 44; got %s"
                    % (_fmt_word(TMA_LOOP_V1_MARKER_WORD), _fmt_word(w)), i)
        elif op == 0xF00:
            bad("TEMPLATE_CONTROL",
                "f00 opcode is forbidden in tma_loop_v1 (%s)" % _fmt_word(w), i)
        elif op == 0xD02 and b4 == 0x06:
            bad("TEMPLATE_CONTROL",
                "d02/06 is forbidden in tma_loop_v1 (only d02/13 count step "
                "at idx 40) (%s)" % _fmt_word(w), i)
        elif op == 0xD54:
            bad("TEMPLATE_CONTROL",
                "d54 form is forbidden in tma_loop_v1 (%s)" % _fmt_word(w), i)
    # ---- 2 descriptors only, exactly 2 pairs (4 words) -------------------
    desc_idx = [i for i, w in enumerate(logical)
                if _decode_word(w)["op"] == 0xC00]
    if len(desc_idx) != 4:
        bad("TEMPLATE_TMA",
            "requires exactly 2 TMA descriptors (4 descriptor words: "
            "A slot0 pair + C slot2 pair); got %d descriptor word(s) at %s"
            % (len(desc_idx), desc_idx),
            key=("tma_loop", "desc_count"))
    # ---- TMA load/store counts: single pass only -------------------------
    loads = [i for i, w in enumerate(logical)
             if _decode_word(w)["op"] == 0xA00]
    stores = [i for i, w in enumerate(logical)
              if _decode_word(w)["op"] == 0xA20]
    if loads != [TMA_LOOP_V1_LOOP_HEAD]:
        bad("TEMPLATE_TMA",
            "requires exactly one a00 TMA load at idx 29 (no multi-pass TMA); "
            "got a00 at %s" % loads, key=("tma_loop", "a00"))
    if stores != [35]:
        bad("TEMPLATE_TMA",
            "requires exactly one a20 TMA store at idx 35 (no multi-pass TMA); "
            "got a20 at %s" % stores, key=("tma_loop", "a20"))
    # ---- sync placement: only load wait, store ready, post-loop SYNC7/3 --
    sync7 = TEMPLATE_SYNC7_WORD
    sync3 = TEMPLATE_SYNC3_WORD
    for i, w in enumerate(logical):
        f = _decode_word(w)
        if f["op"] != 0xD60:
            continue
        if w in (sync7, sync3):
            if i not in (42, 43):
                bad("TEMPLATE_SYNC",
                    "SYNC7/SYNC3 is only allowed post-loop at idx 42/43; "
                    "found %s" % _fmt_word(w), i)
        elif w == TMA_LOOP_V1_LOAD_WAIT:
            if i != 30:
                bad("TEMPLATE_SYNC",
                    "d60/01 b5l=4 stock TMA load wait only allowed at idx 30; "
                    "found %s" % _fmt_word(w), i)
        elif w == TMA_LOOP_V1_STORE_READY:
            if i != 32:
                bad("TEMPLATE_SYNC",
                    "d60/01 b5l=1 store sync only allowed at idx 32; "
                    "found %s" % _fmt_word(w), i)
        else:
            bad("TEMPLATE_SYNC",
                "unverified d60 sync form %s (allowed: b5l=4 idx30, b5l=1 "
                "idx32, SYNC7 idx42, SYNC3 idx43 only)" % _fmt_word(w), i)
    # ---- prologue + early-exit branch ------------------------------------
    if tuple(logical[:TMA_LOOP_V1_PREFIX_WORDS]) != TEMPLATE_COPY_PREFIX15:
        for i in range(TMA_LOOP_V1_PREFIX_WORDS):
            if logical[i] != TEMPLATE_COPY_PREFIX15[i]:
                bad("TEMPLATE_SKELETON",
                    "prologue words 0..14 must equal stock copyKernel prefix; "
                    "got %s (expected %s)"
                    % (_fmt_word(logical[i]), _fmt_word(TEMPLATE_COPY_PREFIX15[i])),
                    i)
                break
    bf = _decode_word(logical[TMA_LOOP_V1_BRANCH_IDX])
    if (bf["op"] != 0xD44 or bf["b4"] != 0x02
            or TMA_LOOP_V1_BRANCH_IDX + _signed20(bf["low"])
            != TMA_LOOP_V1_EPILOGUE_IDX):
        bad("TEMPLATE_CFG",
            "early-exit d44/02 at idx 15 must target epilogue idx 45; got %s"
            % _fmt_word(logical[TMA_LOOP_V1_BRANCH_IDX]), 15)
    # ---- data descriptor bindings (A slot0, C slot2) ---------------------
    for k, exp in enumerate(TMA_LOOP_V1_DESCRIPTORS):
        i = 16 + k
        if logical[i] != exp:
            bad("TEMPLATE_TMA",
                "TMA descriptor word %d must be exactly %s (2 descriptors only: "
                "A slot0 low 0x0800/0x20800 reg16/reg0, C slot2 low "
                "0x0802/0x20802 reg16/reg2); got %s"
                % (i, _fmt_word(exp), _fmt_word(logical[i])), i)
    # ---- setup words 20..27 ---------------------------------------------
    for k, exp in enumerate(TMA_LOOP_V1_SETUP):
        i = 20 + k
        if logical[i] != exp:
            bad("TEMPLATE_BODY",
                "fixed setup word must be %s; got %s"
                % (_fmt_word(exp), _fmt_word(logical[i])), i)
    # ---- loop body words 28..39 -----------------------------------------
    if logical[TMA_LOOP_V1_MARKER_IDX[0]] != TMA_LOOP_V1_MARKER_WORD:
        bad("TEMPLATE_BODY",
            "stock d4c/06 body marker before a00 must be %s; got %s"
            % (_fmt_word(TMA_LOOP_V1_MARKER_WORD),
               _fmt_word(logical[TMA_LOOP_V1_MARKER_IDX[0]])),
            TMA_LOOP_V1_MARKER_IDX[0])
    for i, exp in TMA_LOOP_V1_LOOP_WORDS.items():
        if logical[i] != exp:
            bad("TEMPLATE_BODY",
                "loop body word must be %s; got %s"
                % (_fmt_word(exp), _fmt_word(logical[i])), i)
    # ---- loop back-edge d4c/02 -> 29 -------------------------------------
    lf = _decode_word(logical[TMA_LOOP_V1_LOOP_END])
    if (lf["op"] != 0xD4C or lf["b4"] != 0x02
            or TMA_LOOP_V1_LOOP_END + _signed20(lf["low"])
            != TMA_LOOP_V1_LOOP_HEAD):
        bad("TEMPLATE_CFG",
            "loop back-edge d4c/02 at idx 41 must target loop head idx 29; "
            "got %s" % _fmt_word(logical[TMA_LOOP_V1_LOOP_END]), 41)
    # ---- post-loop sync + stock marker + epilogue + EXIT + NOP -----------
    tail = (
        (42, sync7, "TEMPLATE_SYNC", "post-loop SYNC7(1,0,0,7)"),
        (43, sync3, "TEMPLATE_SYNC", "post-loop SYNC3(2,0,0,3)"),
        (44, TMA_LOOP_V1_MARKER_WORD, "TEMPLATE_BODY",
         "stock d4c/06 body marker after SYNC3"),
        (45, TEMPLATE_EPILOGUE_WORD, "TEMPLATE_BODY", "stock epilogue d00/21 0x80f7"),
        (46, TEMPLATE_EXIT_WORD, "TEMPLATE_BODY", "EXIT"),
        (47, TEMPLATE_NOP_WORD, "TEMPLATE_BODY", "NOP pad"),
        (48, TEMPLATE_NOP_WORD, "TEMPLATE_BODY", "NOP pad"),
    )
    for i, exp, code, label in tail:
        if logical[i] != exp:
            bad(code, "%s must be %s; got %s"
                % (label, _fmt_word(exp), _fmt_word(logical[i])), i)
    # ---- no unverified control-flow op outside the 3 allowed sites ------
    # The stock copyKernel prefix words 0..14 legitimately contain d02/d00
    # operations; they are pinned exactly above, so this scan starts at 15.
    for i in range(TMA_LOOP_V1_PREFIX_WORDS, len(logical)):
        w = logical[i]
        f = _decode_word(w)
        op, b4 = f["op"], f["b4"]
        if op == 0xD44 and i != 15:
            bad("TEMPLATE_CONTROL",
                "d44 branch is only allowed as d44/02@15; got %s"
                % _fmt_word(w), i)
        elif op == 0xD4C:
            if (i == TMA_LOOP_V1_LOOP_END and b4 == 0x02) or (
                    i in TMA_LOOP_V1_MARKER_IDX and b4 == 0x06
                    and w == TMA_LOOP_V1_MARKER_WORD):
                pass
            else:
                bad("TEMPLATE_CONTROL",
                    "d4c is only allowed as d4c/02@41 (loop back-edge) and "
                    "stock d4c/06 markers @28/@44; got %s" % _fmt_word(w), i)
        elif op == 0xD54:
            bad("TEMPLATE_CONTROL",
                "d54 form is forbidden in tma_loop_v1; got %s"
                % _fmt_word(w), i)
        elif op == 0xD00 and i != TMA_LOOP_V1_EPILOGUE_IDX:
            bad("TEMPLATE_CONTROL",
                "d00 epilogue is only allowed at idx 45; got %s" % _fmt_word(w), i)
        elif op == 0xD02 and i != 40:
            bad("TEMPLATE_CONTROL",
                "d02 loop step is only allowed at idx 40; got %s"
                % _fmt_word(w), i)
        elif op == 0xD40 and i not in (46, 47, 48):
            bad("TEMPLATE_CONTROL",
                "d40 EXIT/NOP is only allowed at idx 46..48; got %s"
                % _fmt_word(w), i)


def _tma_loop_v1_check_elf_raws(path: str,
                                raws: Optional[Dict[str, Any]],
                                report: Report,
                                kernel: Optional[str] = None,
                                require_meta: bool = True) -> None:
    """Run the tma_loop_v1 checker over an ELF's extracted kernel raw data."""
    raws = raws or {}
    if kernel is not None:
        if kernel not in raws:
            report.hard("TEMPLATE_NAME",
                        "kernel %r not found in ELF (have: %s)"
                        % (kernel, sorted(raws)), kernel=kernel)
            return
        selected = {kernel: raws[kernel]}
    else:
        selected = raws
    if not selected:
        report.hard("TEMPLATE_LAYOUT",
                    "ELF contains no kernel text to validate")
        return
    for kn in sorted(selected):
        raw = selected[kn] or {}
        text = raw.get("text") or b""
        if len(text) % 8 != 0:
            report.hard("TEMPLATE_LAYOUT",
                        "kernel %s: text length %d is not a multiple of 8 bytes"
                        % (kn, len(text)), kernel=kn)
            continue
        count = len(text) // 8
        words = list(struct.unpack("<%dQ" % count, text)) if count else []
        _tma_loop_v1_check_kernel(kn, words, raw, report,
                                  require_meta=require_meta)


# ---------------------------------------------------------------------------
# task-93 P-L2a v2a ``tma_loop_v2a`` exact-SHA structural contract (kc-asm
# probe; guard review kc-guard2 2026-12-22; notes §9.38).
#
# Bound to one probe ELF digest only (ProbeTmaLoopV2F32, 2568 B, text 96
# words = 89 logical + 7 NOP pad).  device NOT RUN at enrollment: the
# stock unary A/C descriptor setup (A slot0 -> window 0x0000, C slot2 ->
# window 0x10000), the counted copyKernel loop with a00 / d60 b5l=4 (low 0)
# load wait / f32 ALU / a20 / d60 b5l=4 (low 0x7000) / offset advance
# v4/v5 += 2048, the two fixed stock d4c/06 body markers at idx41/63, and
# the post-loop SYNC7+SYNC3 drain are structurally reviewed only.  The
# first device run must be a lead-approved single locked window.
#
# Recipe (all words exact; no free operands):
#   words 0..14   stock copyKernel 15-word prologue; word 15 d44/02 ->
#                 epilogue idx 87 (early exit executes no TMA)
#   words 16..40  stock unary A setup (25 words; 2 TMA descriptor words at
#                 16/17: c00/50 reg16 low 0x0800 + c00/20 reg0 low 0x20800;
#                 includes f00 @36 and stock SYNC7 @40)
#   word 41       stock d4c/06 body marker (fixed, decision B)
#   words 42..49  fixed ramp (v1=2, RAMP 0x1100, v4=0, v5=0x10000,
#                 v6=0x800, v7=1.0f)
#   words 50..60  single counted loop: a00 T=4 load; d60/01 low0 b5l=4
#                 stock TMA load wait; 602/01 f32 v1 += 1.0; a20 T=0 store;
#                 d60/01 low 0x7000 b5l=4 store wait; 602/14 v4+=0x800,
#                 v5+=0x800; movi_s s12=s13=7; d02/13 0xc004; d4c/02 -> 50
#   words 61..63  SYNC7(1,0,0,7) + SYNC3(2,0,0,3) ONLY here, then stock
#                 d4c/06 body marker at idx63
#   words 64..87  stock unary C setup (24 words; 2 TMA descriptor words at
#                 64/65: c00/50 reg16 low 0x0802 + c00/20 reg2 low 0x20802;
#                 includes f10 @85 and cleanup d00/21 low 0xf7 @87)
#   word 88       EXIT; words 89..95 NOP pad
# Forbidden anywhere in the logical 89 words: any d4c/06 other than the two
# fixed markers, f00 outside idx36, f10 outside idx85, d02/06, d54, extra
# descriptors, extra a00/a20, any other d4c/d44/d00 control site.
# ---------------------------------------------------------------------------
TMA_LOOP_V2A_CONTRACT = "tma_loop_v2a"
TMA_LOOP_V2A_KERNEL = "ProbeTmaLoopV2F32"
TMA_LOOP_V2A_SHA256 = (
    "3c46ba060427d2ebeee44f8611b449e55668f7cd5e821c25a3aada52a25a49fb")
TMA_LOOP_V2A_ABI = bytes.fromhex("201000013026000018000000")
TMA_LOOP_V2A_INFO = bytes.fromhex("000000000000000007000000")
TMA_LOOP_V2A_ARG = bytes.fromhex("000302030403")
TMA_LOOP_V2A_LOGICAL_WORDS = 89
TMA_LOOP_V2A_WORDS = 96
TMA_LOOP_V2A_PREFIX_WORDS = 15
TMA_LOOP_V2A_BRANCH_IDX = 15
TMA_LOOP_V2A_EPILOGUE_IDX = 87
TMA_LOOP_V2A_LOOP_HEAD = 50
TMA_LOOP_V2A_LOOP_END = 60
TMA_LOOP_V2A_MARKER_IDX = (41, 63)
TMA_LOOP_V2A_MARKER_WORD = _tp_word(0xD4C, 0x06, 0, reg=0x0)
TMA_LOOP_V2A_EARLY_EXIT_WORD = _tp_word(0xD44, 0x02, 0x48, reg=0xF7,
                                        b5l=0xF)
TMA_LOOP_V2A_LOAD_WORD = _tp_word(0xA00, 0x00, 0x04104000, reg=1, b5l=0)
TMA_LOOP_V2A_LOAD_WAIT = _tp_word(0xD60, 0x01, 0, reg=0, b5l=4)
TMA_LOOP_V2A_STORE_WORD = _tp_word(0xA20, 0x00, 0x04105000, reg=1, b5l=0)
TMA_LOOP_V2A_STORE_WAIT = _tp_word(0xD60, 0x01, 0x7000, reg=0, b5l=4)
TMA_LOOP_V2A_A_SETUP = (
    0xC000CF5000000800, 0xC0000F2000020800, 0xD2001F0100000010,
    0xD0016F230000100A, 0xD2001F0100000008, 0xD600010200000000,
    0xD0001F2300001000, 0xD2006F01000000FF, 0xD0000F2000006000,
    0xD0000F2100001000, 0xD2001F0100001000, 0x70201F0100000000,
    0x70202F0100000012, 0x50201F0001002101, 0x70214F0400000101,
    0xD2015F0000000013, 0xD2017F0100000000, 0xD2018F0000000017,
    0xD2019F0000000017, 0xD201AF0000000017, 0xF00000000001700C,
    0xD600030000000000, 0xD00F7F21000050F7, 0xD600030200000000,
    0xD600070100000000,
)
TMA_LOOP_V2A_C_SETUP = (
    0xC000CF5000000802, 0xC0001F2000020802, 0xD2002F0100000010,
    0xD0016F230000200A, 0xD2002F0100000008, 0xD600010200000000,
    0xD0002F2300002001, 0xD2003F01000000FF, 0xD0001F2000003001,
    0xD0001F2100002001, 0xD2002F0100001000, 0x70200F0100000001,
    0x70201F0100000012, 0x50200F0002001100, 0x70214F0400000100,
    0xD2015F0000000013, 0xD2017F0100000000, 0xD2018F0000000017,
    0xD2019F0000000017, 0xD201AF0000000017, 0xD2001F0100010000,
    0xF10000000000100C, 0xD600030000000000, 0xD00F7F21000000F7,
)
TMA_LOOP_V2A_RAMP = {
    42: 0x70201F0200000002,  # movi_v(1, 2)
    43: 0x60200F3300001100,  # RAMP low 0x1100
    44: 0x70204F0200000000,  # movi_v(4, 0)
    45: 0x60204F1400004100,  # v4 = 0x0 (A window)
    46: 0x70205F0200010000,  # movi_v(5, 0x10000)
    47: 0x60205F1400005100,  # v5 = 0x10000 (C window)
    48: 0x70206F0200000800,  # movi_v(6, 0x800 = 2048 B stride)
    49: 0x70207F023F800000,  # movi_v(7, 1.0f)
}
TMA_LOOP_V2A_LOOP_WORDS = {
    50: TMA_LOOP_V2A_LOAD_WORD,
    51: TMA_LOOP_V2A_LOAD_WAIT,
    52: 0x60201F0100007113 & 0xFFFFFFFFFFFFFFFF,  # placeholder replaced below
    53: TMA_LOOP_V2A_STORE_WORD,
    54: TMA_LOOP_V2A_STORE_WAIT,
    55: 0x60204F1400006104,  # 602/14 v4 += 0x800
    56: 0x60205F1400006105,  # 602/14 v5 += 0x800
    57: 0xD200CF0000000007,  # movi_s s12 = 7
    58: 0xD200DF0000000007,  # movi_s s13 = 7
    59: 0xD02FAF130000C004,  # d02/13 loop step low 0xc004
}
TMA_LOOP_V2A_LOOP_WORDS[52] = 0x60201F0100007101  # 602/01 f32 v1 += 1.0
TMA_LOOP_V2A_BACK_EDGE = 0xD4CFAF02000FFFF6  # d4c/02 -> idx50 (-10)
TMA_LOOP_V2A_LOOP_END_WORDS = {
    60: TMA_LOOP_V2A_BACK_EDGE,
    61: TEMPLATE_SYNC7_WORD,
    62: TEMPLATE_SYNC3_WORD,
}
TMA_LOOP_V2A_EXIT_WORD = TEMPLATE_EXIT_WORD
TMA_LOOP_V2A_WAIVER_REASON = (
    "tma_loop_v2a exact-SHA structural contract passed (task-93; kc-asm "
    "probe 3c46ba06…; 2 descriptors A@slot0/C@slot2 windows 0x0/0x10000, "
    "stock unary A/C setup exact, counted loop a00/d60 b5l=4 low0 wait/"
    "a20/d60 b5l=4 low0x7000/offset advance, two fixed stock d4c/06 "
    "markers at idx41/63, post-loop SYNC7+SYNC3; device NOT RUN): sync "
    "policy findings downgraded to waived WARN without SHA-256 enrollment")


def _tma_loop_v2a_check_kernel(kernel: str, words: Sequence[int],
                               raws: Optional[Dict[str, Any]],
                               report: Report,
                               require_meta: bool = True) -> None:
    """Exact structural check for the P-L2a v2a ProbeTmaLoopV2F32 probe."""
    ws = [int(w) & 0xFFFFFFFFFFFFFFFF for w in words]

    def bad(code: str, msg: str, idx: Optional[int] = None,
            key: Any = None) -> None:
        if idx is not None:
            msg = "word idx %d: %s" % (idx, msg)
        report.hard(code, "kernel %s: %s" % (kernel, msg), kernel=kernel,
                    key=key if key is not None else ("tma_loop_v2a", code, idx))

    if kernel != TMA_LOOP_V2A_KERNEL:
        bad("TEMPLATE_NAME",
            "tma_loop_v2a exact-SHA contract is bound to kernel %r; got %r"
            % (TMA_LOOP_V2A_KERNEL, kernel))
    if require_meta:
        if raws is None:
            bad("TEMPLATE_META", "missing kernel metadata (.k_abi/.k_info/.k_arg)")
        else:
            abi = raws.get("abi")
            info = raws.get("info")
            arg = raws.get("arg")
            if abi is None or info is None or arg is None:
                bad("TEMPLATE_META",
                    "missing .k_abi/.k_info/.k_arg (abi=%r info=%r arg=%r)"
                    % (abi is not None, info is not None, arg is not None))
            elif (abi, info, arg) != (TMA_LOOP_V2A_ABI, TMA_LOOP_V2A_INFO,
                                      TMA_LOOP_V2A_ARG):
                bad("TEMPLATE_META",
                    "tma_loop_v2a requires exact metadata abi=%s info=%s arg=%s; "
                    "got abi=%s info=%s arg=%s"
                    % (TMA_LOOP_V2A_ABI.hex(), TMA_LOOP_V2A_INFO.hex(),
                       TMA_LOOP_V2A_ARG.hex(), abi.hex(), info.hex(),
                       arg.hex()))
    n = len(ws)
    if n != TMA_LOOP_V2A_WORDS:
        bad("TEMPLATE_LAYOUT",
            "requires exactly 96 words (89 logical + 7-word NOP pad); got %d"
            % n, key=("tma_loop_v2a", "words"))
        return
    for i in range(TMA_LOOP_V2A_LOGICAL_WORDS, TMA_LOOP_V2A_WORDS):
        if ws[i] != TEMPLATE_NOP_WORD:
            bad("TEMPLATE_LAYOUT",
                "word 89..95 alignment pad must be NOP %s; got %s"
                % (_fmt_word(TEMPLATE_NOP_WORD), _fmt_word(ws[i])), i)
            break
    logical = ws[:TMA_LOOP_V2A_LOGICAL_WORDS]

    # ---- prologue + early-exit branch ------------------------------------
    if tuple(logical[:TMA_LOOP_V2A_PREFIX_WORDS]) != TEMPLATE_COPY_PREFIX15:
        for i in range(TMA_LOOP_V2A_PREFIX_WORDS):
            if logical[i] != TEMPLATE_COPY_PREFIX15[i]:
                bad("TEMPLATE_SKELETON",
                    "prologue words 0..14 must equal stock copyKernel prefix; "
                    "got %s (expected %s)"
                    % (_fmt_word(logical[i]),
                       _fmt_word(TEMPLATE_COPY_PREFIX15[i])), i)
                break
    bf = _decode_word(logical[TMA_LOOP_V2A_BRANCH_IDX])
    if (bf["op"] != 0xD44 or bf["b4"] != 0x02
            or TMA_LOOP_V2A_BRANCH_IDX + _signed20(bf["low"])
            != TMA_LOOP_V2A_EPILOGUE_IDX):
        bad("TEMPLATE_CFG",
            "early-exit d44/02 at idx 15 must target epilogue idx 87; got %s"
            % _fmt_word(logical[TMA_LOOP_V2A_BRANCH_IDX]), 15)

    # ---- stock fixed d4c/06 body markers ---------------------------------
    for i in TMA_LOOP_V2A_MARKER_IDX:
        if logical[i] != TMA_LOOP_V2A_MARKER_WORD:
            bad("TEMPLATE_CONTROL",
                "stock d4c/06 marker must be exactly %s; got %s"
                % (_fmt_word(TMA_LOOP_V2A_MARKER_WORD),
                   _fmt_word(logical[i])), i)

    # ---- stock unary A setup (16..40) ------------------------------------
    for k, exp in enumerate(TMA_LOOP_V2A_A_SETUP):
        i = 16 + k
        if logical[i] != exp:
            code = "TEMPLATE_TMA" if k < 2 else "TEMPLATE_BODY"
            bad(code, "A setup word (2 descriptors only: A slot0 low "
                "0x0800/0x20800 reg16/reg0) must be %s; got %s"
                % (_fmt_word(exp), _fmt_word(logical[i])), i)

    # ---- fixed ramp (42..49) ---------------------------------------------
    for i, exp in TMA_LOOP_V2A_RAMP.items():
        if logical[i] != exp:
            bad("TEMPLATE_BODY",
                "fixed ramp word must be %s; got %s"
                % (_fmt_word(exp), _fmt_word(logical[i])), i)

    # ---- loop body (50..59) ----------------------------------------------
    for i, exp in TMA_LOOP_V2A_LOOP_WORDS.items():
        if logical[i] != exp:
            code = ("TEMPLATE_TMA" if i in (50, 53)
                    else "TEMPLATE_SYNC" if i in (51, 54)
                    else "TEMPLATE_BODY")
            bad(code, "loop word must be %s; got %s"
                % (_fmt_word(exp), _fmt_word(logical[i])), i)

    # ---- loop back-edge d4c/02 -> 50 -------------------------------------
    lf = _decode_word(logical[TMA_LOOP_V2A_LOOP_END])
    if (lf["op"] != 0xD4C or lf["b4"] != 0x02
            or TMA_LOOP_V2A_LOOP_END + _signed20(lf["low"])
            != TMA_LOOP_V2A_LOOP_HEAD):
        bad("TEMPLATE_CFG",
            "loop back-edge d4c/02 at idx 60 must target loop head idx 50; "
            "got %s" % _fmt_word(logical[TMA_LOOP_V2A_LOOP_END]), 60)

    # ---- post-loop SYNC7+SYNC3 (61/62) + stock d4c/06 (63) ---------------
    for i, exp, code, label in (
            (61, TEMPLATE_SYNC7_WORD, "TEMPLATE_SYNC",
             "post-loop SYNC7(1,0,0,7)"),
            (62, TEMPLATE_SYNC3_WORD, "TEMPLATE_SYNC",
             "post-loop SYNC3(2,0,0,3)"),
            (63, TMA_LOOP_V2A_MARKER_WORD, "TEMPLATE_CONTROL",
             "stock d4c/06 body marker after SYNC3")):
        if logical[i] != exp:
            bad(code, "%s must be %s; got %s"
                % (label, _fmt_word(exp), _fmt_word(logical[i])), i)

    # ---- stock unary C setup (64..87) ------------------------------------
    for k, exp in enumerate(TMA_LOOP_V2A_C_SETUP):
        i = 64 + k
        if logical[i] != exp:
            code = "TEMPLATE_TMA" if k < 2 else "TEMPLATE_BODY"
            bad(code, "C setup word (2 descriptors only: C slot2 low "
                "0x0802/0x20802 reg16/reg2) must be %s; got %s"
                % (_fmt_word(exp), _fmt_word(logical[i])), i)

    # ---- EXIT (88) --------------------------------------------------------
    if logical[88] != TMA_LOOP_V2A_EXIT_WORD:
        bad("TEMPLATE_BODY",
            "EXIT must be %s; got %s"
            % (_fmt_word(TMA_LOOP_V2A_EXIT_WORD), _fmt_word(logical[88])), 88)

    # ---- forbidden forms anywhere in the logical 89 words ----------------
    for i in range(TMA_LOOP_V2A_PREFIX_WORDS, TMA_LOOP_V2A_LOGICAL_WORDS):
        w = logical[i]
        f = _decode_word(w)
        op, b4 = f["op"], f["b4"]
        if op == 0xD4C and b4 == 0x06:
            if i not in TMA_LOOP_V2A_MARKER_IDX or w != TMA_LOOP_V2A_MARKER_WORD:
                bad("TEMPLATE_CONTROL",
                    "d4c/06 fixed-segment marker is only allowed as %s at "
                    "idx 41 or 63; got %s"
                    % (_fmt_word(TMA_LOOP_V2A_MARKER_WORD), _fmt_word(w)), i)
        elif op == 0xD4C:
            if i != TMA_LOOP_V2A_LOOP_END or b4 != 0x02:
                bad("TEMPLATE_CONTROL",
                    "d4c is only allowed as d4c/02@60 (loop back-edge) and "
                    "stock d4c/06 markers @41/@63; got %s" % _fmt_word(w), i)
        elif op == 0xD44 and i != TMA_LOOP_V2A_BRANCH_IDX:
            bad("TEMPLATE_CONTROL",
                "d44 branch is only allowed as d44/02@15; got %s"
                % _fmt_word(w), i)
        elif op == 0xD54:
            bad("TEMPLATE_CONTROL",
                "d54 form is forbidden in tma_loop_v2a (%s)" % _fmt_word(w), i)
        elif op == 0xD02 and b4 == 0x06:
            bad("TEMPLATE_CONTROL",
                "d02/06 is forbidden in tma_loop_v2a (only d02/13 count step "
                "at idx 59) (%s)" % _fmt_word(w), i)
        elif op == 0xF00 and i != 36:
            bad("TEMPLATE_CONTROL",
                "f00 is only allowed as the stock A-setup word at idx 36; "
                "got %s" % _fmt_word(w), i)
        elif op == 0xF10 and i != 85:
            bad("TEMPLATE_CONTROL",
                "f10 is only allowed as the stock C-setup word at idx 85; "
                "got %s" % _fmt_word(w), i)
        elif op == 0xA00 and i != 50:
            bad("TEMPLATE_TMA",
                "a00 TMA load only allowed once at idx 50 (no multi-pass "
                "TMA); got %s" % _fmt_word(w), i)
        elif op == 0xA20 and i != 53:
            bad("TEMPLATE_TMA",
                "a20 TMA store only allowed once at idx 53 (no multi-pass "
                "TMA); got %s" % _fmt_word(w), i)
        elif op == 0xC00 and i not in (16, 17, 64, 65):
            bad("TEMPLATE_TMA",
                "TMA descriptor words only allowed at idx 16/17 (A) and "
                "64/65 (C); got %s" % _fmt_word(w), i)


def _tma_loop_v2a_check_elf_raws(path: str,
                                 raws: Optional[Dict[str, Any]],
                                 report: Report,
                                 kernel: Optional[str] = None,
                                 require_meta: bool = True) -> None:
    """Run the tma_loop_v2a checker over an ELF's extracted kernel raw data."""
    raws = raws or {}
    if kernel is not None:
        if kernel not in raws:
            report.hard("TEMPLATE_NAME",
                        "kernel %r not found in ELF (have: %s)"
                        % (kernel, sorted(raws)), kernel=kernel)
            return
        selected = {kernel: raws[kernel]}
    else:
        selected = raws
    if not selected:
        report.hard("TEMPLATE_LAYOUT",
                    "ELF contains no kernel text to validate")
        return
    for kn in sorted(selected):
        raw = selected[kn] or {}
        text = raw.get("text") or b""
        if len(text) % 8 != 0:
            report.hard("TEMPLATE_LAYOUT",
                        "kernel %s: text length %d is not a multiple of 8 bytes"
                        % (kn, len(text)), kernel=kn)
            continue
        count = len(text) // 8
        words = list(struct.unpack("<%dQ" % count, text)) if count else []
        _tma_loop_v2a_check_kernel(kn, words, raw, report,
                                   require_meta=require_meta)


# ---------------------------------------------------------------------------
# task-105: P-L2a v3a probe (kc-asm; independent guard audit kc-guard2)
# tma_loop_v3a exact-SHA structural contract.
#
# ELF 7d922e37… (ProbeTmaLoopV3F32; 2568 B; text 96 words = 82 logical +
# 14-word NOP pad to 16-word/128 B alignment; module probe_p2tmaloop_v3.mida).
# The v3a change vs v2a: drop the copyKernel-sourced prologue that wrote
# s10=-1; use the stock unaryABSFloat words 0..7, read the runtime count at
# word8, keep the stock unary A/C setup words verbatim, keep exactly one
# a00/a20 pair and the fixed ramp, and use the stock unary store-wait form
# (d60/01 b4=1 b5l=4 low=0x7000) for both loop waits; back-edge d4c/02,
# post-loop SYNC7+SYNC3, stock d4c/06 suffix, EXIT and NOP pad.
#
# Layout (logical words, 0-based):
#   words 0..7    stock unaryABSFloat prologue (verbatim)
#   word 8        count read (fixed d02/13 form, not an early-exit d44)
#   words 9..33   stock unaryABSFloat A setup (25 words; descriptor A at
#                 idx9/10: c00/50 low 0x0800 reg16 + c00/20 low 0x20800
#                 reg0; contains the only f00 at idx29)
#   word 34       fixed stock d4c/06 segment marker
#   words 35..42  fixed ramp (movi_v(1,2); RAMP 0x1100; v4=0; v5=0x10000;
#                 v6=0x800; v7=1.0f)
#   words 43..52  counted loop: a00 T=4 low 0x04104000 reg1 -> d60/01
#                 b4=1 b5l=4 low 0x7000 -> 602/01 f32 v1 += 1.0 -> a20
#                 T=5 low 0x04105000 reg1 -> same d60 wait -> 602/14
#                 v4+=v6 -> 602/14 v5+=v6 -> s12=7 -> s13=7 -> d02/13
#                 low 0xc004
#   word 53       d4c/02 back-edge -> loop head idx43 (-10)
#   words 54..56  post-loop SYNC7(1,0,0,7) + SYNC3(2,0,0,3) + stock d4c/06
#   words 57..80  stock unaryABSFloat C setup (24 words; descriptor C at
#                 idx57/58: c00/50 low 0x0802 reg16 + c00/20 low 0x20802
#                 reg2; contains the only f10 at idx78)
#   word 81       EXIT; words 82..95 NOP pad
#
# Forbidden anywhere in the logical 82 words: any d4c/06 except the fixed
# markers at idx34/56, any d4c other than the d4c/02 back-edge at idx53,
# any d44, d54, d02/06, f00 outside idx29, f10 outside idx78, extra a00/a20
# (multi-pass TMA), descriptors outside idx 9/10/57/58, d60 outside the
# loop waits idx44/47 and post-loop SYNC7/SYNC3 idx54/55.
# ---------------------------------------------------------------------------
TMA_LOOP_V3A_CONTRACT = "tma_loop_v3a"
TMA_LOOP_V3A_KERNEL = "ProbeTmaLoopV3F32"
TMA_LOOP_V3A_SHA256 = (
    "7d922e373c318bdf05399d9911188f26605c76cfd63dd5acd846740b8e7b14ff")
# TMA_LOOP_V3A_PLAN_SHA256 is defined near the top of this module (before
# DEVICE_FAILED_PLAN_SHA256); see the v3a device-FAILED record there.
TMA_LOOP_V3A_ABI = bytes.fromhex("1c0a00012026000018000000")
TMA_LOOP_V3A_INFO = bytes.fromhex("000000000000000007000000")
TMA_LOOP_V3A_ARG = bytes.fromhex("000302030403")
TMA_LOOP_V3A_LOGICAL_WORDS = 82
TMA_LOOP_V3A_WORDS = 96
TMA_LOOP_V3A_PREFIX_WORDS = 9
TMA_LOOP_V3A_STOCK_PREFIX = (
    0x70000F1000000008, 0x70201F0200000FFF, 0x6020013000001100,
    0x70201F0200000000, 0x60204F2000001100, 0xD2005F00000000F7,
    0xD000602000004005, 0xD20F7F0000000006,
)
TMA_LOOP_V3A_COUNT_WORD = 0xD02FAF1300006004
TMA_LOOP_V3A_MARKER_IDX = (34, 56)
TMA_LOOP_V3A_MARKER_WORD = _tp_word(0xD4C, 0x06, 0, reg=0x0)
TMA_LOOP_V3A_LOOP_HEAD = 43
TMA_LOOP_V3A_LOOP_END = 53
TMA_LOOP_V3A_LOAD_WORD = _tp_word(0xA00, 0x00, 0x04104000, reg=1, b5l=0)
TMA_LOOP_V3A_WAIT_WORD = _tp_word(0xD60, 0x01, 0x7000, reg=0, b5l=4)
TMA_LOOP_V3A_STORE_WORD = _tp_word(0xA20, 0x00, 0x04105000, reg=1, b5l=0)
TMA_LOOP_V3A_A_SETUP = (
    0xC000CF5000000800, 0xC0000F2000020800, 0xD2001F0100000010,
    0xD0016F230000100A, 0xD2001F0100000008, 0xD600010200000000,
    0xD0001F2300001000, 0xD2006F01000000FF, 0xD0000F2000006000,
    0xD0000F2100001000, 0xD2001F0100001000, 0x70201F0100000000,
    0x70202F0100000012, 0x50201F0001002101, 0x70214F0400000101,
    0xD2015F0000000013, 0xD2017F0100000000, 0xD2018F0000000017,
    0xD2019F0000000017, 0xD201AF0000000017, 0xF00000000001700C,
    0xD600030000000000, 0xD00F7F21000050F7, 0xD600030200000000,
    0xD600070100000000,
)
TMA_LOOP_V3A_C_SETUP = (
    0xC000CF5000000802, 0xC0001F2000020802, 0xD2002F0100000010,
    0xD0016F230000200A, 0xD2002F0100000008, 0xD600010200000000,
    0xD0002F2300002001, 0xD2003F01000000FF, 0xD0001F2000003001,
    0xD0001F2100002001, 0xD2002F0100001000, 0x70200F0100000001,
    0x70201F0100000012, 0x50200F0002001100, 0x70214F0400000100,
    0xD2015F0000000013, 0xD2017F0100000000, 0xD2018F0000000017,
    0xD2019F0000000017, 0xD201AF0000000017, 0xD2001F0100010000,
    0xF10000000000100C, 0xD600030000000000, 0xD00F7F21000000F7,
)
TMA_LOOP_V3A_RAMP = {
    35: 0x70201F0200000002,  # movi_v(1, 2)
    36: 0x60200F3300001100,  # RAMP low 0x1100
    37: 0x70204F0200000000,  # movi_v(4, 0)
    38: 0x60204F1400004100,  # v4 = 0x0 (A window)
    39: 0x70205F0200010000,  # movi_v(5, 0x10000)
    40: 0x60205F1400005100,  # v5 = 0x10000 (C window)
    41: 0x70206F0200000800,  # movi_v(6, 0x800 = 2048 B stride)
    42: 0x70207F023F800000,  # movi_v(7, 1.0f)
}
TMA_LOOP_V3A_LOOP_WORDS = {
    43: TMA_LOOP_V3A_LOAD_WORD,
    44: TMA_LOOP_V3A_WAIT_WORD,
    45: 0x60201F0100007101,  # 602/01 f32 v1 += 1.0
    46: TMA_LOOP_V3A_STORE_WORD,
    47: TMA_LOOP_V3A_WAIT_WORD,
    48: 0x60204F1400006104,  # 602/14 v4 += 0x800
    49: 0x60205F1400006105,  # 602/14 v5 += 0x800
    50: 0xD200CF0000000007,  # movi_s s12 = 7
    51: 0xD200DF0000000007,  # movi_s s13 = 7
    52: 0xD02FAF130000C004,  # d02/13 loop step low 0xc004
}
TMA_LOOP_V3A_BACK_EDGE = 0xD4CFAF02000FFFF6  # d4c/02 -> idx43 (-10)
TMA_LOOP_V3A_EXIT_WORD = TEMPLATE_EXIT_WORD

# kc-guard3 (2026-12-24): P-G1-S1i fixed independent 8-row elementwise probe.
# Exact-SHA-bound contract; review notes/xmnpu-guard-review-gemm-s1i.md,
# guard §9.61.  Device NOT RUN.  The 176-word layout is:
#   0..7 stock unaryABSFloat prefix, 8 d44, 9..33 stock A_SETUP,
#   34 d4c/06 marker, 35..44 init (word37=0), 45..51 row0 elementwise,
#   52..142 seven independent row groups, 143..149 sync7/sync3/d4c/06/
#   cleanup (stock d44 at 149), 150..173 stock C_SETUP, 174 EXIT, 175 NOP.
S1I_CONTRACT = "gemm_probe_static_s1i_f32"
S1I_KERNEL = "ProbeGemmStaticS1i8RowIndependentF32"
S1I_ELF_SHA256 = (
    "69dc52d4201420cf186337b54ca09fef45370fbef7127b2971215fd4acd83515")
S1I_PLAN_SHA256 = (
    "cba8309f90cedbe647b5c1f831f4830308d408f47851e30a9d92cd6e0e1b28aa")
S1I_ABI = bytes.fromhex("1c0b00012026000018000000")
S1I_INFO = bytes.fromhex("000000000000000007000000")
S1I_ARG = bytes.fromhex("0003020304020502")
S1I_WORDS = 176
S1I_PLAN_BOX = 512
S1I_PLAN_ROWS = 8
S1I_PLAN_BUFFER_BYTES = 16384

# kc-guard3 (2026-12-24): P2 E1 pure-VMEM counted-copy probe (kc-elem).
# Exact-SHA-bound template contract counted_loop_v1; review notes
# notes/xmnpu-guard-review-e1-vmem-loop.md, guard §9.66.  Device NOT RUN.
# The ELF kernel text is byte-identical to the stock copyKernel probe (32
# words); the 3 plans are the ONLY reviewed count values 0/1/2.  There is no
# TMA, no a00/a20, no d44/d4c/control branch and no back-edge in the kernel.
E1_VMEM_LOOP_CONTRACT = "counted_loop_v1"
E1_VMEM_LOOP_KERNEL = "e1VmemLoop"
E1_VMEM_LOOP_ELF_SHA256 = (
    "4d94ea9aeda6c26c030de4683199ddc3aeff88346100c75a3105a6fa921feed1")
E1_VMEM_LOOP_TEXT_SHA256 = (
    "902a0ee8ef76fb0e810482eb905eb1576f26062c3fb8b440f6d27c3b658f04b0")
E1_VMEM_LOOP_PLAN_COUNT_BY_SHA256: Dict[str, int] = {
    "43c4f2c74cb43d41886b72023be7850d038dc0678e80ba33b27217f5eb4be531": 0,
    "d2fd47cb5d61423e7f6fc2eda369bb46c97eb3ed90c1c5c0d79c93b0a2371793": 1,
    "062df55f34400bfe77ece604f12184b3bee27f72e10b7f5a647379da0ddd29f6": 2,
}
E1_VMEM_LOOP_PLAN_SHA256 = frozenset(E1_VMEM_LOOP_PLAN_COUNT_BY_SHA256)
E1_VMEM_LOOP_PLAN_MARKERS = ("xmnpu P2 E1", "e1_vmem_loop", "e1VmemLoop")
E1_VMEM_LOOP_WORDS = 32
E1_VMEM_LOOP_ABI = bytes.fromhex("100200002026000018000000")
E1_VMEM_LOOP_INFO = bytes.fromhex("000000000000000004040000")
E1_VMEM_LOOP_ARG = bytes.fromhex("000302030403")


def _s1i_expected_words() -> Tuple[int, ...]:
    """Build the exact 176-word P-G1-S1i probe (review 2026-12-24)."""
    words: List[int] = []
    words.extend(TMA_LOOP_V3A_STOCK_PREFIX)
    words.append(0xD44F7F0200000017)
    words.extend(TMA_LOOP_V3A_A_SETUP)
    words.append(TMA_LOOP_V3A_MARKER_WORD)
    words.extend((
        0x70201F0200000002,
        0x60200F3300001100,
        0x70204F0200000000,
        0x60204F1400004100,
        0x70205F0200000000,
        0x70208F0200010000,
        0x60208F1400008100,
        0x70206F0200000800,
        0x70207F0200000004,
        0x70201F0200000000,
    ))
    words.extend((
        0xA000200004104000,
        0xA000300004105000,
        0xD600040100000000,
        0x60202F0000003102,
        0x60201F0100002101,
        0xA200100004108000,
        0xD600040100007000,
    ))
    for r in range(1, 8):
        off = 0x800 * r
        words.extend((
            0x70204F0200000000 | off,
            0x60204F1400004100,
            0x70205F0200000000 | off,
            0x70208F0200010000 | off,
            0x60208F1400008100,
            0xA000200004104000,
            0xA000300004105000,
            0xD600040100000000,
            0x70201F0200000000,
            0x60202F0000003102,
            0x60201F0100002101,
            0xA200100004108000,
            0xD600040100007000,
        ))
    words.extend((
        0xD600070100000000,
        0xD600030200000000,
        TMA_LOOP_V3A_MARKER_WORD,
        0xD2000F00000000F7,
        0xD0001F2000004000,
        0xD20F7F0000000001,
        0xD44F7F0200000018,
    ))
    words.extend(TMA_LOOP_V3A_C_SETUP)
    words.extend((0xD400000100000000, 0xD400000000000000))
    assert len(words) == S1I_WORDS, len(words)
    return tuple(words)


def _tp_check_gemm_s1i(kernel: str, words: Sequence[int],
                       raws: Optional[Dict[str, Any]],
                       report: Report,
                       require_meta: bool = True) -> None:
    """Exact 176-word / metadata contract for the P-G1-S1i probe."""
    def bad(code: str, msg: str, idx: Optional[int] = None) -> None:
        report.hard(code, "kernel %s: %s" % (kernel, msg), kernel=kernel,
                    key=(S1I_CONTRACT, code, idx))

    if kernel != S1I_KERNEL:
        bad("TEMPLATE_NAME", "kernel name %r != %r"
            % (kernel, S1I_KERNEL))
    if require_meta:
        if raws is None:
            bad("TEMPLATE_META", "missing kernel metadata")
        else:
            got = (raws.get("abi"), raws.get("info"), raws.get("arg"))
            exp = (S1I_ABI, S1I_INFO, S1I_ARG)
            if got != exp:
                bad("TEMPLATE_META", "ABI/info/arg mismatch: got %r"
                    % (got,))
    ws = [int(w) & 0xFFFFFFFFFFFFFFFF for w in words]
    if len(ws) != S1I_WORDS:
        bad("TEMPLATE_LAYOUT", "word count %d != %d"
            % (len(ws), S1I_WORDS))
        return
    exp_words = _s1i_expected_words()
    if tuple(ws) != exp_words:
        diffs = [i for i, (a, b) in enumerate(zip(ws, exp_words))
                 if a != b]
        i = diffs[0]
        bad("TEMPLATE_BODY",
            "%d word(s) differ; first idx %d: got %s expected %s"
            % (len(diffs), i, _fmt_word(ws[i]), _fmt_word(exp_words[i])),
            i)


AB0_CONTRACT = "gemm_probe_ab0_f32"
AB0_KERNEL = "ProbeGemmAb0M3K2N512F32"
AB0_ELF_SHA256 = (
    "30b9ed37007321ec4c75e4049c321a0872f89b00ddf5e254e21bc82215897235")
AB0_PLAN_SHA256 = (
    "070012066df3340af3100b14c3b7d7604b1b0991787514c34bb3625881f5e226")
AB0_ABI = bytes.fromhex("1c0b00012026000018000000")
AB0_INFO = bytes.fromhex("000000000000000007000000")
AB0_ARG = bytes.fromhex("0003020304020502")
AB0_WORDS = 144
AB0_PLAN_BOX = 512
AB0_PLAN_ROWS = 8
AB0_PLAN_BUFFER_BYTES = 16384
AB0_COMPARE_BYTES = 6144
AB0_A00_POSITIONS = (50, 51, 59, 60, 71, 72, 80, 81, 92, 93, 101, 102)
AB0_A20_POSITIONS = (64, 85, 106)


def _ab0_expected_words() -> Tuple[int, ...]:
    """Build the exact 144-word P2-AB0 true A*B probe (review 2026-12-24)."""
    words: List[int] = []
    words.extend(TMA_LOOP_V3A_STOCK_PREFIX)
    words.append(0xD44F7F0200000017)
    words.extend(TMA_LOOP_V3A_A_SETUP)
    words.append(TMA_LOOP_V3A_MARKER_WORD)
    words.extend((
        0x70201F0200000002,
        0x60200F3300001100,
        0x70204F0200000000,
        0x60204F1400004100,
        0x70205F0200000000,
        0x70208F0200010000,
        0x60208F1400008100,
        0x70206F0200000800,
        0x70207F0200000004,
        0x70201F0200000000,
    ))
    for row in range(3):
        b0 = 0x800 * (2 + 2 * row)
        b1 = 0x800 * (3 + 2 * row)
        out = 0x10000 + 0x800 * row
        words.extend((
            0x70204F0200000000,
            0x60204F1400004100,
            0x70205F0200000000 | b0,
            0x70208F0200010000 | out,
            0x60208F1400008100,
            0xA000200004104000,
            0xA000300004105000,
            0xD600040100000000,
            0x70201F0200000000,
            0x60202F0000003102,
            0x60201F0100002101,
            0x70204F0200000800,
            0x60204F1400004100,
            0x70205F0200000000 | b1,
            0xA000200004104000,
            0xA000300004105000,
            0xD600040100000000,
            0x60202F0000003102,
            0x60201F0100002101,
            0xA200100004108000,
            0xD600040100007000,
        ))
    words.extend((
        0xD600070100000000,
        0xD600030200000000,
        TMA_LOOP_V3A_MARKER_WORD,
        0xD2000F00000000F7,
        0xD0001F2000004000,
        0xD20F7F0000000001,
        0xD44F7F0200000018,
    ))
    words.extend(TMA_LOOP_V3A_C_SETUP)
    words.extend((
        0xD400000100000000,
        0xD400000000000000,
        0xD400000000000000,
        0xD400000000000000,
        0xD400000000000000,
    ))
    assert len(words) == AB0_WORDS, len(words)
    return tuple(words)


def _tp_check_gemm_ab0(kernel: str, words: Sequence[int],
                       raws: Optional[Dict[str, Any]],
                       report: Report,
                       require_meta: bool = True) -> None:
    """Exact 144-word / metadata contract for the P2-AB0 true A*B probe."""
    def bad(code: str, msg: str, idx: Optional[int] = None) -> None:
        report.hard(code, "kernel %s: %s" % (kernel, msg), kernel=kernel,
                    key=(AB0_CONTRACT, code, idx))

    if kernel != AB0_KERNEL:
        bad("TEMPLATE_NAME", "kernel name %r != %r"
            % (kernel, AB0_KERNEL))
    if require_meta:
        if raws is None:
            bad("TEMPLATE_META", "missing kernel metadata")
        else:
            got = (raws.get("abi"), raws.get("info"), raws.get("arg"))
            exp = (AB0_ABI, AB0_INFO, AB0_ARG)
            if got != exp:
                bad("TEMPLATE_META", "ABI/info/arg mismatch: got %r"
                    % (got,))
    ws = [int(w) & 0xFFFFFFFFFFFFFFFF for w in words]
    if len(ws) != AB0_WORDS:
        bad("TEMPLATE_LAYOUT", "word count %d != %d"
            % (len(ws), AB0_WORDS))
        return
    # The exact word table is the primary contract.  These explicit
    # structural assertions document the two reviewed invariants that matter
    # for the device compare scope: the pre-packed A window is addressed by
    # T=4/T=5 offsets, and only three C rows are ever stored (C rows 3..7 are
    # undefined; the device gate compares only out[0:6144]).
    a00 = tuple(i for i, w in enumerate(ws)
                if _decode_word(w)["op"] == 0xA00)
    a20 = tuple(i for i, w in enumerate(ws)
                if _decode_word(w)["op"] == 0xA20)
    if a00 != AB0_A00_POSITIONS:
        bad("TEMPLATE_BODY", "a00 positions %r != %r"
            % (a00, AB0_A00_POSITIONS))
    if a20 != AB0_A20_POSITIONS:
        bad("TEMPLATE_BODY", "a20 positions %r != %r (only rows 0..2 may "
            "be stored; C rows 3..7 are undefined)"
            % (a20, AB0_A20_POSITIONS))
    exp_words = _ab0_expected_words()
    if tuple(ws) != exp_words:
        diffs = [i for i, (a, b) in enumerate(zip(ws, exp_words))
                 if a != b]
        i = diffs[0]
        bad("TEMPLATE_BODY",
            "%d word(s) differ; first idx %d: got %s expected %s"
            % (len(diffs), i, _fmt_word(ws[i]), _fmt_word(exp_words[i])),
            i)


# kc-guard3 (2026-12-24): P-G1-AB1a A-window 4-byte uniform broadcast probe.
# Exact-SHA-bound contract; review notes/xmnpu-guard-review-gemm-ab1a.md,
# guard §9.63.  Device NOT RUN.  The 192-word layout is:
#   0..7 stock prefix, 8 d44, 9..33 stock A_SETUP, 34 marker, 35..44 init
#   (word37=0), 45..148 eight 13-word row groups (T=4 at 0x800*r and T=9 at
#   0x800+4*m, sync low=0, MUL/ADD, C row store), 149..151 sync7/sync3/marker,
#   152..155 stock cleanup, 156..179 stock C_SETUP, 180 EXIT, 181..191 NOP.
AB1A_CONTRACT = "gemm_probe_ab1a_f32"
AB1A_KERNEL = "ProbeGemmAb1aM8K1N512F32"
AB1A_ELF_SHA256 = (
    "85a8761e4e7eea9598693b8e630475fe93e6f231a3cf02bbb67a841172258355")
AB1A_PLAN_SHA256 = (
    "af07251ac636c0af3e2f62cc7d0356cdae748a9b35fc3e14b1462ce4b6cf3e45")
AB1A_ABI = bytes.fromhex("1c0b00012026000018000000")
AB1A_INFO = bytes.fromhex("000000000000000007000000")
AB1A_ARG = bytes.fromhex("0003020304020502")
AB1A_WORDS = 192
AB1A_PLAN_BOX = 512
AB1A_PLAN_ROWS = 8
AB1A_PLAN_BUFFER_BYTES = 16384
AB1A_COMPARE_BYTES = 16384
AB1A_A00_POSITIONS = (50, 51, 63, 64, 76, 77, 89, 90,
                      102, 103, 115, 116, 128, 129, 141, 142)
AB1A_T4_POSITIONS = (50, 63, 76, 89, 102, 115, 128, 141)
AB1A_T9_POSITIONS = (51, 64, 77, 90, 103, 116, 129, 142)
AB1A_A20_POSITIONS = (56, 69, 82, 95, 108, 121, 134, 147)


def _ab1a_expected_words() -> Tuple[int, ...]:
    """Build the exact 192-word P-G1-AB1a probe (review 2026-12-24)."""
    words: List[int] = []
    words.extend(TMA_LOOP_V3A_STOCK_PREFIX)
    words.append(0xD44F7F0200000017)
    words.extend(TMA_LOOP_V3A_A_SETUP)
    words.append(TMA_LOOP_V3A_MARKER_WORD)
    words.extend((
        0x70201F0200000002,
        0x60200F3300001100,
        0x70204F0200000000,
        0x60204F1400004100,
        0x70205F0200000000,
        0x70208F0200010000,
        0x60208F1400008100,
        0x70206F0200000800,
        0x70207F0200000004,
        0x70201F0200000000,
    ))
    for row in range(8):
        words.extend((
            0x70204F0200000000,
            0x60204F1400004100,
            0x70209F0200000000 | (0x800 + 4 * row),
            0x70208F0200000000 | (0x10000 + 0x800 * row),
            0x60208F1400008100,
            0xA000200004104000,
            0xA000300004109000,
            0xD600040100000000,
            0x70201F0200000000,
            0x60202F0000003102,
            0x60201F0100002101,
            0xA200100004108000,
            0xD600040100007000,
        ))
    words.extend((
        0xD600070100000000,
        0xD600030200000000,
        TMA_LOOP_V3A_MARKER_WORD,
        0xD2000F00000000F7,
        0xD0001F2000004000,
        0xD20F7F0000000001,
        0xD44F7F0200000018,
    ))
    words.extend(TMA_LOOP_V3A_C_SETUP)
    words.append(0xD400000100000000)
    words.extend([TEMPLATE_NOP_WORD] * 11)
    assert len(words) == AB1A_WORDS, len(words)
    return tuple(words)


def _tp_check_gemm_ab1a(kernel: str, words: Sequence[int],
                        raws: Optional[Dict[str, Any]],
                        report: Report,
                        require_meta: bool = True) -> None:
    """Exact 192-word / metadata contract for the P-G1-AB1a probe."""
    def bad(code: str, msg: str, idx: Optional[int] = None) -> None:
        report.hard(code, "kernel %s: %s" % (kernel, msg), kernel=kernel,
                    key=(AB1A_CONTRACT, code, idx))

    if kernel != AB1A_KERNEL:
        bad("TEMPLATE_NAME", "kernel name %r != %r"
            % (kernel, AB1A_KERNEL))
    if require_meta:
        if raws is None:
            bad("TEMPLATE_META", "missing kernel metadata")
        else:
            got = (raws.get("abi"), raws.get("info"), raws.get("arg"))
            exp = (AB1A_ABI, AB1A_INFO, AB1A_ARG)
            if got != exp:
                bad("TEMPLATE_META", "ABI/info/arg mismatch: got %r"
                    % (got,))
    ws = [int(w) & 0xFFFFFFFFFFFFFFFF for w in words]
    if len(ws) != AB1A_WORDS:
        bad("TEMPLATE_LAYOUT", "word count %d != %d"
            % (len(ws), AB1A_WORDS))
        return
    # Explicit structural assertions document the newly reviewed combination:
    # eight T=4 row loads and eight T=9 4-byte uniform offset loads, and all
    # eight C rows stored.  The exact word table below remains primary.
    a00 = tuple(i for i, w in enumerate(ws)
                if _decode_word(w)["op"] == 0xA00)
    a20 = tuple(i for i, w in enumerate(ws)
                if _decode_word(w)["op"] == 0xA20)
    if a00 != AB1A_A00_POSITIONS:
        bad("TEMPLATE_BODY", "a00 positions %r != %r"
            % (a00, AB1A_A00_POSITIONS))
    if a20 != AB1A_A20_POSITIONS:
        bad("TEMPLATE_BODY", "a20 positions %r != %r (all 8 rows must be "
            "stored; compare 16384 B)" % (a20, AB1A_A20_POSITIONS))
    t4 = tuple(i for i in a00 if ((ws[i] >> 12) & 0xF) == 4)
    t9 = tuple(i for i in a00 if ((ws[i] >> 12) & 0xF) == 9)
    if t4 != AB1A_T4_POSITIONS:
        bad("TEMPLATE_BODY", "T=4 a00 positions %r != %r"
            % (t4, AB1A_T4_POSITIONS))
    if t9 != AB1A_T9_POSITIONS:
        bad("TEMPLATE_BODY", "T=9 a00 positions %r != %r (A-window 4-byte "
            "uniform offset 0x800+4*m)" % (t9, AB1A_T9_POSITIONS))
    exp_words = _ab1a_expected_words()
    if tuple(ws) != exp_words:
        diffs = [i for i, (a, b) in enumerate(zip(ws, exp_words))
                 if a != b]
        i = diffs[0]
        bad("TEMPLATE_BODY",
            "%d word(s) differ; first idx %d: got %s expected %s"
            % (len(diffs), i, _fmt_word(ws[i]), _fmt_word(exp_words[i])),
            i)


# kc-guard3 (2026-12-24): P-G1-AB1b K=7 static sequential accumulation probe.
# Exact-SHA-bound contract; review notes/xmnpu-guard-review-gemm-ab1b.md,
# guard §9.64.  Device NOT RUN.  The 576-word layout is:
#   0..34 stock 4-arg prefix + A_SETUP (word8 d44 forward early-exit; marker
#   34), 35..44 init (word37=0), 45..532 eight 61-word row groups,
#   533..535 sync7/sync3/marker, 536..539 stock cleanup, 540..563 stock
#   C_SETUP, 564 EXIT, 565..575 NOP.  Each row group has seven K blocks
#   (a00 T=4 at B row 0x800*k, a00 T=9 at A scalar 0x3800+4*(8*k+m),
#   sync4 low=0, MUL, ADD), then a20 T=8 C row store + sync4 low=0x7000.
# All 8 C rows are stored and compared (16384 B).  No count/loop/back-edge.
AB1B_CONTRACT = "gemm_probe_ab1b_f32"
AB1B_KERNEL = "ProbeGemmAb1bM8K7N512F32"
AB1B_ELF_SHA256 = (
    "6ee0522ecf93c92ab61fedfb5a4414cadc5d93f2c4ccf9dbeb51d5958f038115")
AB1B_PLAN_SHA256 = (
    "32f90eb3312097e0157f8f7edf4c694cfbb4a89effd08e9c2d2d766d6a7a9135")
AB1B_ABI = bytes.fromhex("1c0b00012026000018000000")
AB1B_INFO = bytes.fromhex("000000000000000007000000")
AB1B_ARG = bytes.fromhex("0003020304020502")
AB1B_WORDS = 576
AB1B_PLAN_BOX = 512
AB1B_PLAN_ROWS = 8
AB1B_PLAN_BUFFER_BYTES = 16384
AB1B_COMPARE_BYTES = 16384
AB1B_ROW_STARTS = tuple(45 + 61 * m for m in range(8))
AB1B_T4_POSITIONS = tuple(s + 6 + 8 * k
                          for s in AB1B_ROW_STARTS for k in range(7))
AB1B_T9_POSITIONS = tuple(s + 7 + 8 * k
                          for s in AB1B_ROW_STARTS for k in range(7))
AB1B_A00_POSITIONS = tuple(sorted(AB1B_T4_POSITIONS + AB1B_T9_POSITIONS))
AB1B_A20_POSITIONS = tuple(s + 59 for s in AB1B_ROW_STARTS)
AB1B_D44_POSITIONS = (8, 539)
AB1B_MARKER_POSITIONS = (34, 535)
AB1B_D60_COUNT = 72


def _ab1b_expected_words() -> Tuple[int, ...]:
    """Build the exact 576-word P-G1-AB1b probe (review 2026-12-24)."""
    words: List[int] = []
    words.extend(TMA_LOOP_V3A_STOCK_PREFIX)
    words.append(0xD44F7F0200000017)
    words.extend(TMA_LOOP_V3A_A_SETUP)
    words.append(TMA_LOOP_V3A_MARKER_WORD)
    words.extend((
        0x70201F0200000002,
        0x60200F3300001100,
        0x70204F0200000000,
        0x60204F1400004100,
        0x70205F0200000000,
        0x70208F0200010000,
        0x60208F1400008100,
        0x70206F0200000800,
        0x70207F0200000004,
        0x70201F0200000000,
    ))
    for row in range(8):
        words.extend((
            0x70208F0200000000 | (0x10000 + 0x800 * row),
            0x60208F1400008100,
            0x70201F0200000000,
        ))
        for k in range(7):
            words.extend((
                0x70204F0200000000 | (0x800 * k),
                0x60204F1400004100,
                0x70209F0200000000 | (0x3800 + 4 * (8 * k + row)),
                0xA000200004104000,
                0xA000300004109000,
                0xD600040100000000,
                0x60202F0000003102,
                0x60201F0100002101,
            ))
        words.extend((
            0xA200100004108000,
            0xD600040100007000,
        ))
    words.extend((
        0xD600070100000000,
        0xD600030200000000,
        TMA_LOOP_V3A_MARKER_WORD,
        0xD2000F00000000F7,
        0xD0001F2000004000,
        0xD20F7F0000000001,
        0xD44F7F0200000018,
    ))
    words.extend(TMA_LOOP_V3A_C_SETUP)
    words.append(0xD400000100000000)
    words.extend([TEMPLATE_NOP_WORD] * 11)
    assert len(words) == AB1B_WORDS, len(words)
    return tuple(words)


def _tp_check_gemm_ab1b(kernel: str, words: Sequence[int],
                        raws: Optional[Dict[str, Any]],
                        report: Report,
                        require_meta: bool = True) -> None:
    """Exact 576-word / metadata contract for the P-G1-AB1b probe."""
    def bad(code: str, msg: str, idx: Optional[int] = None) -> None:
        report.hard(code, "kernel %s: %s" % (kernel, msg), kernel=kernel,
                    key=(AB1B_CONTRACT, code, idx))

    if kernel != AB1B_KERNEL:
        bad("TEMPLATE_NAME", "kernel name %r != %r"
            % (kernel, AB1B_KERNEL))
    if require_meta:
        if raws is None:
            bad("TEMPLATE_META", "missing kernel metadata")
        else:
            got = (raws.get("abi"), raws.get("info"), raws.get("arg"))
            exp = (AB1B_ABI, AB1B_INFO, AB1B_ARG)
            if got != exp:
                bad("TEMPLATE_META", "ABI/info/arg mismatch: got %r"
                    % (got,))
    ws = [int(w) & 0xFFFFFFFFFFFFFFFF for w in words]
    if len(ws) != AB1B_WORDS:
        bad("TEMPLATE_LAYOUT", "word count %d != %d"
            % (len(ws), AB1B_WORDS))
        return
    # Explicit structural assertions document the reviewed K=7 combination:
    # 56 T=4 B-row loads and 56 T=9 A-scalar 4-byte uniform loads, 8 a20 C
    # row stores, 2 forward d44s, no d02/13 count or d4c/02 back-edge.
    a00 = tuple(i for i, w in enumerate(ws)
                if _decode_word(w)["op"] == 0xA00)
    a20 = tuple(i for i, w in enumerate(ws)
                if _decode_word(w)["op"] == 0xA20)
    if a00 != AB1B_A00_POSITIONS:
        bad("TEMPLATE_BODY", "a00 positions %r != %r"
            % (a00, AB1B_A00_POSITIONS))
    if a20 != AB1B_A20_POSITIONS:
        bad("TEMPLATE_BODY", "a20 positions %r != %r (all 8 rows must be "
            "stored; compare 16384 B)" % (a20, AB1B_A20_POSITIONS))
    t4 = tuple(i for i in a00 if ((ws[i] >> 12) & 0xF) == 4)
    t9 = tuple(i for i in a00 if ((ws[i] >> 12) & 0xF) == 9)
    if t4 != AB1B_T4_POSITIONS:
        bad("TEMPLATE_BODY", "T=4 a00 positions %r != %r"
            % (t4, AB1B_T4_POSITIONS))
    if t9 != AB1B_T9_POSITIONS:
        bad("TEMPLATE_BODY", "T=9 a00 positions %r != %r (A-window 4-byte "
            "uniform offset 0x3800+4*(8*k+m))" % (t9, AB1B_T9_POSITIONS))
    d44 = tuple(i for i, w in enumerate(ws)
                if _decode_word(w)["op"] == 0xD44)
    if d44 != AB1B_D44_POSITIONS:
        bad("TEMPLATE_BODY", "d44 positions %r != %r"
            % (d44, AB1B_D44_POSITIONS))
    markers = tuple(i for i, w in enumerate(ws)
                    if _decode_word(w)["op"] == 0xD4C)
    if markers != AB1B_MARKER_POSITIONS:
        bad("TEMPLATE_BODY", "d4c markers %r != %r"
            % (markers, AB1B_MARKER_POSITIONS))
    if any(_decode_word(w)["op"] == 0xD02 for w in ws):
        bad("TEMPLATE_BODY", "d02/13 count read/update must not appear")
    if sum(1 for w in ws if _decode_word(w)["op"] == 0xD60) != AB1B_D60_COUNT:
        bad("TEMPLATE_BODY", "d60 count must be %d" % AB1B_D60_COUNT)
    exp_words = _ab1b_expected_words()
    if tuple(ws) != exp_words:
        diffs = [i for i, (a, b) in enumerate(zip(ws, exp_words))
                 if a != b]
        i = diffs[0]
        bad("TEMPLATE_BODY",
            "%d word(s) differ; first idx %d: got %s expected %s"
            % (len(diffs), i, _fmt_word(ws[i]), _fmt_word(exp_words[i])),
            i)


# kc-guard3 (2026-12-24): P-G1-AB2a 3-descriptor DemoAdd GEMM probe.
# Exact-SHA-bound contract; review notes/xmnpu-guard-review-gemm-ab2.md,
# guard §9.65.  Device NOT RUN.  The 128-word layout is:
#   0..54 stock DemoAdd 3-desc prefix (word8 is the DemoAdd load config, not
#   the unary d44 gate; d44 forward branches at 12 and 75; markers 54/71),
#   55..70 generated A-window body (T=9 at 0x4109000 + T=2 at 0x4102000,
#   MUL/ADD, a20 at 68), 71..114 stock DemoAdd suffix (+3 shifted), and
#   115..127 NOP pad (stock tail NOPs 101..114 plus 13 new NOPs).
# 128 words, 6 args (3 TMA + 3 u32:0), box 512x1, dispatch=8, 8 C rows.
AB2A_CONTRACT = "gemm_probe_ab2a_3desc_f32"
AB2A_KERNEL = "ProbeGemmAb2aM8K1N512F32"
AB2A_ELF_SHA256 = (
    "7cca64e1d8b31eedfc6fdec9320315866d7d905ffd7709cbc85ccb433ef4f395")
AB2A_PLAN_SHA256 = (
    "ac50c5c53aff34feed7c3c5f92c9560b72b9afae11b88ff889c349c3c87814ed")
AB2A_ABI = bytes.fromhex("201000013026000018000000")
AB2A_INFO = bytes.fromhex("000000000000000007000000")
AB2A_ARG = bytes.fromhex("000302030403060207020802")
AB2A_WORDS = 128
AB2A_PLAN_BOX = 512
AB2A_PLAN_ROWS = 1
AB2A_DISPATCH_ROWS = 8
AB2A_PLAN_BUFFER_BYTES = 16384
AB2A_PARENT_BUFFER_BYTES = 32768
AB2A_COMPARE_BYTES = 16384
AB2A_D44_POSITIONS = (12, 75)
AB2A_MARKER_POSITIONS = (54, 71)
AB2A_A00_POSITIONS = (58, 61)
AB2A_A20_POSITIONS = (68,)
AB2A_T9_POSITIONS = (58,)
AB2A_T2_POSITIONS = (61,)
AB2A_D60_COUNT = 9
AB2A_ELF_TOKEN = "probe_ProbeGemmAb2aM8K1N512F32_7cca64e1d8.elf"
AB2A_ARGS = (
    "arg=tma:a:3:0:512,1,1:512,8,1,1:512,1,1,1",
    "arg=tma:b:3:1:512,1,1:512,8,1,1:512,1,1,1",
    "arg=tma:c:3:2:512,1,1:512,8,1,1:512,1,1,1",
    "arg=u32:0",
    "arg=u32:0",
    "arg=u32:0",
)
AB2A_LAUNCH = "block=512 dispatch=8 traversal=0 shared=0x20000"

# P2-TMA-Probe-A (candidate A, guard §9.65a): the same exact AB2a ELF
# 7cca64e1… (multiply body, 128 words, f00/f10/window words unchanged) with
# one new exact plan: B TMA box/tensor rows=2 (B box bytes 512*2*4 = 0x1000,
# B window [0x2000,0x3000) < C window 0x4000), A/C keep AB2a box1/tensor
# rows 8, single block dispatch=1, block=512, traversal=0, shared=0x20000.
# Device NOT RUN; compare C row0 only (2048 B).
TMA_PROBE_A_CONTRACT = "tma_probe_a_b2_f32_plan"
TMA_PROBE_A_KERNEL = AB2A_KERNEL
TMA_PROBE_A_ELF_SHA256 = AB2A_ELF_SHA256
TMA_PROBE_A_ELF_TOKEN = AB2A_ELF_TOKEN
TMA_PROBE_A_PLAN_SHA256 = (
    "7b4dcc324e657aa61a760b04afe61375c4d9b7c3e5f77ba6b0ce3c481fbe5c53")
TMA_PROBE_A_MARKER = "P2-TMA-Probe-A"
TMA_PROBE_A_WORDS = 128
TMA_PROBE_A_WIDTH = 512
TMA_PROBE_A_B_BOX_ROWS = 2
TMA_PROBE_A_B_TENSOR_ROWS = 2
TMA_PROBE_A_B_BOX_BYTES = 0x1000
TMA_PROBE_A_B_WINDOW_START = 0x2000
TMA_PROBE_A_B_WINDOW_END = 0x3000
TMA_PROBE_A_C_WINDOW_START = 0x4000
TMA_PROBE_A_A_C_ROWS = 8
TMA_PROBE_A_DISPATCH = 1
TMA_PROBE_A_ARGS = (
    "arg=tma:a:3:0:512,1,1:512,8,1,1:512,1,1,1",
    "arg=tma:b:3:1:512,2,1:512,2,1,1:512,2,1,1",
    "arg=tma:c:3:2:512,1,1:512,8,1,1:512,1,1,1",
    "arg=u32:0",
    "arg=u32:0",
    "arg=u32:0",
)
TMA_PROBE_A_LAUNCH = "block=512 dispatch=1 traversal=0 shared=0x20000"

# P2-AB2b-B8 (exact-SHA structural contract, guard §9.65a): 3-descriptor
# DemoAdd template, B TMA box/tensor rows=8 (box 0x4000 B), B VMEM window
# moved 0x2000 -> 0x8000 [0x8000,0xC000), C [0x4000,0x4800), A [0x0000,0x0800);
# A/C geometry and f00/f10 unchanged (A f00=0x1b010, B f00=0x10, C f10=0x1006).
# K=8 static unrolled body: per k, A[0,k] via a00 T=9 (4*k offset), B[k,:] via
# a00 T=2 (0x8000+0x800*k), sync4 low=0, MUL, ADD (no FMA), then C row0 store.
# 72-word body (2 cfg + 1 acc + 8*8 + 5 store) + 44-word suffix + 21 NOP pad =
# 192 words / 1536 B.  Device NOT RUN; single window requires lead approval.
# Policy findings: 2x d4c/06 + 16x d60 (8x sync4 + sync7 + sync3 + 6 stock
# suffix syncs) = 18 waived by a NEW exact-SHA reviewed P1 entry only.
AB2B_B8_CONTRACT = "tma_probe_ab2b_b8_f32"
AB2B_B8_KERNEL = "ProbeAb2bB8M8K8N512F32"
AB2B_B8_ELF_SHA256 = (
    "2c789098ea1b94cd174f97aa15aa2fc6bd6bbe73ae1b1461511c4b09fec50018")
AB2B_B8_ELF_TOKEN = (
    "probe_ProbeAb2bB8M8K8N512F32_2c789098ea.elf")
AB2B_B8_PLAN_CONTRACT = "tma_probe_ab2b_b8_f32_plan"
AB2B_B8_PLAN_SHA256 = (
    "97540bcba0c7f26afab24a744e83b062365fa7d88028f216866a5037f18c84fd")
AB2B_B8_MARKER = "P2-AB2b-B8"
AB2B_B8_WORDS = 192
AB2B_B8_WIDTH = 512
AB2B_B8_K = 8
AB2B_B8_B_BOX_ROWS = 8
AB2B_B8_B_TENSOR_ROWS = 8
AB2B_B8_B_BOX_BYTES = 0x4000
AB2B_B8_B_WINDOW_START = 0x8000
AB2B_B8_B_WINDOW_END = 0xC000
AB2B_B8_A_WINDOW_START = 0x0000
AB2B_B8_A_WINDOW_END = 0x0800
AB2B_B8_C_WINDOW_START = 0x4000
AB2B_B8_C_WINDOW_END = 0x4800
AB2B_B8_A_C_ROWS = 8
AB2B_B8_DISPATCH = 1
AB2B_B8_SHARED = 0x20000
AB2B_B8_BODY_START = 55
AB2B_B8_BODY_WORDS = 72
AB2B_B8_SUFFIX_START = 127
AB2B_B8_PAD_START = 171
AB2B_B8_D44_POSITIONS = (12, 131)
AB2B_B8_D4C_POSITIONS = (54, 127)
AB2B_B8_A00_POSITIONS = tuple(
    p for k in range(AB2B_B8_K) for p in (59 + 8 * k, 62 + 8 * k))
AB2B_B8_A20_POSITIONS = (124,)
AB2B_B8_T9_POSITIONS = tuple(59 + 8 * k for k in range(AB2B_B8_K))
AB2B_B8_T2_POSITIONS = tuple(62 + 8 * k for k in range(AB2B_B8_K))
AB2B_B8_SYNC4_POSITIONS = tuple(63 + 8 * k for k in range(AB2B_B8_K))
AB2B_B8_D60_POSITIONS = (
    19, 39, 51, 52, 53, 125, 126, 138,
) + AB2B_B8_SYNC4_POSITIONS
AB2B_B8_D60_COUNT = 16
AB2B_B8_ARGS = (
    "arg=tma:a:3:0:512,1,1:512,8,1,1:512,1,1,1",
    "arg=tma:b:3:1:512,8,1:512,8,1,1:512,8,1,1",
    "arg=tma:c:3:2:512,1,1:512,8,1,1:512,1,1,1",
    "arg=u32:0",
    "arg=u32:0",
    "arg=u32:0",
)
AB2B_B8_LAUNCH = "block=512 dispatch=1 traversal=0 shared=0x20000"
AB2B_B8_DESC_SLOTS = (0, 2, 4)
AB2B_B8_U32_SLOTS = (6, 7, 8)
AB2B_B8_ARG_HALFWORDS = (
    0x0300, 0x0302, 0x0304, 0x0206, 0x0207, 0x0208)

# ---- P2-AB2b-M8N: 8 dispatch=1 nodes on the byte-identical M8N ELF -------
# Same 192-word kernel body as AB2b-B8 (B box rows=8 / 0x4000 B, B window
# 0x8000, A/C geometry + f00/f10 unchanged); the only change is the kernel
# name/module (new ELF SHA) and the plan: 8 nodes n0..n7, node d binds A/C
# row subbuffers a<d>/c<d> at ab+d*2048 / c+d*2048 (2048 B each) and all
# share one B subbuffer b = ab+16384 (16384 B).  All 8 C rows (16384 B)
# are defined/compared.  Device PASS 20261229_004200 (16384/16384 bit-exact);
# guard is host-only (no device execution).  Policy findings are the same
# 18 (2x d4c/06 + 16x d60) covered by a new exact-SHA reviewed P1 entry;
# --no-waiver still FAIL 18.  New plan/ELF SHA; all PLAN_AB2B_M8N_* hard.
AB2B_M8N_CONTRACT = "tma_probe_ab2b_m8k8_f32"
AB2B_M8N_KERNEL = "ProbeAb2bM8K8N512F32"
AB2B_M8N_ELF_SHA256 = (
    "fa430f55455a38d7edcec9c1e3f64982593b36ff13f710eeb6b13f945ea5ceda")
AB2B_M8N_ELF_TOKEN = (
    "probe_ProbeAb2bM8K8N512F32_fa430f5545.elf")
AB2B_M8N_PLAN_CONTRACT = "tma_probe_ab2b_m8k8_f32_plan"
AB2B_M8N_PLAN_SHA256 = (
    "4293a6750d4421b7ee368d6cf87bf7e2bea829434bb46cbac8461d93f8c41ff5")
AB2B_M8N_MARKER = "P2-AB2b-M8N"
AB2B_M8N_NODE_COUNT = 8
AB2B_M8N_NODE_BYTES = 2048
AB2B_M8N_B_OFFSET_IN_AB = 16384
AB2B_M8N_INPUT_BYTES = 32768
AB2B_M8N_C_BYTES = 16384
AB2B_M8N_EXPECTED_BYTES = 16384
AB2B_M8N_WORDS = AB2B_B8_WORDS
AB2B_M8N_WIDTH = AB2B_B8_WIDTH
AB2B_M8N_K = AB2B_B8_K
AB2B_M8N_B_BOX_ROWS = AB2B_B8_B_BOX_ROWS
AB2B_M8N_B_TENSOR_ROWS = AB2B_B8_B_TENSOR_ROWS
AB2B_M8N_B_BOX_BYTES = AB2B_B8_B_BOX_BYTES
AB2B_M8N_B_WINDOW_START = AB2B_B8_B_WINDOW_START
AB2B_M8N_B_WINDOW_END = AB2B_B8_B_WINDOW_END
AB2B_M8N_A_WINDOW_START = AB2B_B8_A_WINDOW_START
AB2B_M8N_A_WINDOW_END = AB2B_B8_A_WINDOW_END
AB2B_M8N_C_WINDOW_START = AB2B_B8_C_WINDOW_START
AB2B_M8N_C_WINDOW_END = AB2B_B8_C_WINDOW_END
AB2B_M8N_A_C_ROWS = AB2B_B8_A_C_ROWS
AB2B_M8N_DISPATCH = 1
AB2B_M8N_SHARED = AB2B_B8_SHARED
AB2B_M8N_LAUNCH = AB2B_B8_LAUNCH
AB2B_M8N_DESC_SLOTS = AB2B_B8_DESC_SLOTS
AB2B_M8N_U32_SLOTS = AB2B_B8_U32_SLOTS
AB2B_M8N_ARG_HALFWORDS = AB2B_B8_ARG_HALFWORDS


def _ab2b_m8n_plan_args(d: int) -> Tuple[str, ...]:
    return (
        "tma:a%d:3:0:512,1,1:512,8,1,1:512,1,1,1" % d,
        "tma:b:3:1:512,8,1:512,8,1,1:512,8,1,1",
        "tma:c%d:3:2:512,1,1:512,8,1,1:512,1,1,1" % d,
        "u32:0",
        "u32:0",
        "u32:0",
    )


def _ab2b_m8n_expected_plan_lines(elf_token: str) -> List[str]:
    lines = ["buf ab %d zero" % AB2B_M8N_INPUT_BYTES]
    for d in range(AB2B_M8N_NODE_COUNT):
        lines.append("subbuf a%d ab %d %d"
                     % (d, d * AB2B_M8N_NODE_BYTES, AB2B_M8N_NODE_BYTES))
    lines.append("subbuf b ab %d %d"
                 % (AB2B_M8N_B_OFFSET_IN_AB, AB2B_M8N_B_BOX_BYTES))
    lines.append("buf c %d zero" % AB2B_M8N_C_BYTES)
    for d in range(AB2B_M8N_NODE_COUNT):
        lines.append("subbuf c%d c %d %d"
                     % (d, d * AB2B_M8N_NODE_BYTES, AB2B_M8N_NODE_BYTES))
    for d in range(AB2B_M8N_NODE_COUNT):
        args = " ".join("arg=" + a for a in _ab2b_m8n_plan_args(d))
        lines.append("node n%d %s %s %s %s"
                     % (d, elf_token, AB2B_M8N_KERNEL, args,
                        AB2B_M8N_LAUNCH))
    return lines
# ---------------------------------------------------------------------------
# P2-AB2b-W2: B box rows=8 + dispatch=2, K=1 single-round isolation probe.
# Device NOT RUN (offline 2026-12-29; design notes/xmnpu-p2-ab2b-w2-design.md).
# Single variable vs AB2a/AB2b-B8: dispatch=1 -> 2 with an 8-row B box.  All
# geometry, f00/f10 fields and VMEM windows reuse the pinned AB2a/AB2b-B8
# values; 128 words = prefix 55 + body 16 (one K=1 round + C store) + suffix
# 44 + 13 NOP pad.  The B8 192-word SHA is NOT reused.  Policy findings are
# 2x d4c/06 + 9x d60 (sync4+sync7+sync3 in body + 6 stock suffix syncs) = 11
# waived under a NEW exact-SHA reviewed P1 entry only; --no-waiver FAIL 11.
# ---------------------------------------------------------------------------
AB2B_W2_CONTRACT = "tma_probe_ab2b_w2_f32"
AB2B_W2_KERNEL = "ProbeAb2bW2D2K1N512F32"
AB2B_W2_ELF_SHA256 = (
    "1b34824c652308daf280cb72bca5183ac94d4768bf518ed68ccb3b79dd2aa91b")
AB2B_W2_ELF_TOKEN = (
    "probe_ProbeAb2bW2D2K1N512F32_1b34824c65.elf")
AB2B_W2_PLAN_CONTRACT = "tma_probe_ab2b_w2_f32_plan"
AB2B_W2_PLAN_SHA256 = (
    "2b82b539aa21e5373e925104c0682960893a0542646df9cbada1dc2a95f5e61c")
AB2B_W2_MARKER = "P2-AB2b-W2"
AB2B_W2_WORDS = 128
AB2B_W2_WIDTH = 512
AB2B_W2_K = 1
AB2B_W2_B_BOX_ROWS = 8
AB2B_W2_B_TENSOR_ROWS = 8
AB2B_W2_B_BOX_BYTES = 0x4000
AB2B_W2_B_WINDOW_START = 0x8000
AB2B_W2_B_WINDOW_END = 0xC000
AB2B_W2_A_WINDOW_START = 0x0000
AB2B_W2_A_WINDOW_END = 0x0800
AB2B_W2_C_WINDOW_START = 0x4000
AB2B_W2_C_WINDOW_END = 0x4800
AB2B_W2_A_C_ROWS = 8
AB2B_W2_DISPATCH = 2
AB2B_W2_SHARED = 0x20000
AB2B_W2_BODY_START = 55
AB2B_W2_BODY_WORDS = 16
AB2B_W2_SUFFIX_START = 71
AB2B_W2_PAD_START = 115
AB2B_W2_D44_POSITIONS = (12, 75)
AB2B_W2_D4C_POSITIONS = (54, 71)
AB2B_W2_A00_POSITIONS = (59, 62)
AB2B_W2_A20_POSITIONS = (68,)
AB2B_W2_T9_POSITIONS = (59,)
AB2B_W2_T2_POSITIONS = (62,)
AB2B_W2_D60_POSITIONS = (
    19, 39, 51, 52, 53, 63, 69, 70, 82,
)
AB2B_W2_D60_COUNT = 9
AB2B_W2_ARGS = (
    "arg=tma:a:3:0:512,1,1:512,8,1,1:512,1,1,1",
    "arg=tma:b:3:1:512,8,1:512,8,1,1:512,8,1,1",
    "arg=tma:c:3:2:512,1,1:512,8,1,1:512,1,1,1",
    "arg=u32:0",
    "arg=u32:0",
    "arg=u32:0",
)
AB2B_W2_LAUNCH = "block=512 dispatch=2 traversal=0 shared=0x20000"
AB2B_W2_DESC_SLOTS = (0, 2, 4)
AB2B_W2_U32_SLOTS = (6, 7, 8)
AB2B_W2_ARG_HALFWORDS = (
    0x0300, 0x0302, 0x0304, 0x0206, 0x0207, 0x0208)

# ---------------------------------------------------------------------------
# P2-AB2b-W3: nonlinear-sentinel probe reusing the exact W2 ELF.
# Device NOT RUN (offline 2026-12-29; notes/xmnpu-p2-ab2b-w3.md).
# The ELF SHAs are identical to W2 on purpose: the ELF-SHA -> template
# contract mapping stays uniquely W2 (a byte-identical kernel cannot carry
# two ELF contracts).  W3 is a distinct PLAN contract selected by its exact
# plan SHA (c0cedf23…) + marker P2-AB2b-W3; every W3 structural finding is
# hard/non-waivable PLAN_AB2B_W3_*.  Geometry/windows/f00/f10/args/launch
# are byte-identical to W2, so the shared 2x d4c/06 + 9x d60 policy
# findings keep the existing exact-SHA W2 P1 waiver (waived=11).
# ---------------------------------------------------------------------------
AB2B_W3_CONTRACT = "tma_probe_ab2b_w3_f32"
AB2B_W3_KERNEL = AB2B_W2_KERNEL
AB2B_W3_ELF_SHA256 = AB2B_W2_ELF_SHA256
AB2B_W3_ELF_TOKEN = AB2B_W2_ELF_TOKEN
AB2B_W3_PLAN_CONTRACT = "tma_probe_ab2b_w3_f32_plan"
AB2B_W3_PLAN_SHA256 = (
    "c0cedf23a79a9054149d3be2e8feccb5f0f98d65b34873b7df281e5c4a93900e")
AB2B_W3_MARKER = "P2-AB2b-W3"
AB2B_W3_WORDS = AB2B_W2_WORDS
AB2B_W3_WIDTH = AB2B_W2_WIDTH
AB2B_W3_K = AB2B_W2_K
AB2B_W3_B_BOX_ROWS = AB2B_W2_B_BOX_ROWS
AB2B_W3_B_TENSOR_ROWS = AB2B_W2_B_TENSOR_ROWS
AB2B_W3_B_BOX_BYTES = AB2B_W2_B_BOX_BYTES
AB2B_W3_B_WINDOW_START = AB2B_W2_B_WINDOW_START
AB2B_W3_B_WINDOW_END = AB2B_W2_B_WINDOW_END
AB2B_W3_A_WINDOW_START = AB2B_W2_A_WINDOW_START
AB2B_W3_A_WINDOW_END = AB2B_W2_A_WINDOW_END
AB2B_W3_C_WINDOW_START = AB2B_W2_C_WINDOW_START
AB2B_W3_C_WINDOW_END = AB2B_W2_C_WINDOW_END
AB2B_W3_A_C_ROWS = AB2B_W2_A_C_ROWS
AB2B_W3_DISPATCH = AB2B_W2_DISPATCH
AB2B_W3_SHARED = AB2B_W2_SHARED
AB2B_W3_ARGS = AB2B_W2_ARGS
AB2B_W3_LAUNCH = AB2B_W2_LAUNCH

# ---------------------------------------------------------------------------
# P2-AB2b-W4a: dispatch=8 K=1 B box8 full-8-row probe reusing the W2 ELF.
# Device NOT RUN (offline 2026-12-29; notes/xmnpu-p2-ab2b-w4a.md).
# Geometry/windows/f00/f10/args are identical to W2/W3; ONLY dispatch 2 -> 8
# changes (launch line + metadata).  The ELF SHA is shared with W2, so the
# ELF-SHA -> template contract mapping stays uniquely W2; W4a is a distinct
# PLAN contract selected by exact plan SHA (c1a98975…) + marker
# P2-AB2b-W4a; every W4a structural finding is hard/non-waivable
# PLAN_AB2B_W4A_*.  Shared 2x d4c/06 + 9x d60 policy findings keep the
# existing exact-SHA W2 P1 waiver (waived=11; --no-waiver FAIL 11).
# ---------------------------------------------------------------------------
AB2B_W4A_CONTRACT = "tma_probe_ab2b_w4a_f32"
AB2B_W4A_KERNEL = AB2B_W2_KERNEL
AB2B_W4A_ELF_SHA256 = AB2B_W2_ELF_SHA256
AB2B_W4A_ELF_TOKEN = AB2B_W2_ELF_TOKEN
AB2B_W4A_PLAN_CONTRACT = "tma_probe_ab2b_w4a_f32_plan"
AB2B_W4A_PLAN_SHA256 = (
    "c1a9897517c63a294377ad9fcf6ebb851a519d9256f87840a5c61a425f46dfb9")
AB2B_W4A_MARKER = "P2-AB2b-W4a"
AB2B_W4A_WORDS = AB2B_W2_WORDS
AB2B_W4A_WIDTH = AB2B_W2_WIDTH
AB2B_W4A_K = AB2B_W2_K
AB2B_W4A_B_BOX_ROWS = AB2B_W2_B_BOX_ROWS
AB2B_W4A_B_TENSOR_ROWS = AB2B_W2_B_TENSOR_ROWS
AB2B_W4A_B_BOX_BYTES = AB2B_W2_B_BOX_BYTES
AB2B_W4A_B_WINDOW_START = AB2B_W2_B_WINDOW_START
AB2B_W4A_B_WINDOW_END = AB2B_W2_B_WINDOW_END
AB2B_W4A_A_WINDOW_START = AB2B_W2_A_WINDOW_START
AB2B_W4A_A_WINDOW_END = AB2B_W2_A_WINDOW_END
AB2B_W4A_C_WINDOW_START = AB2B_W2_C_WINDOW_START
AB2B_W4A_C_WINDOW_END = AB2B_W2_C_WINDOW_END
AB2B_W4A_A_C_ROWS = AB2B_W2_A_C_ROWS
AB2B_W4A_DISPATCH = 8
AB2B_W4A_SHARED = AB2B_W2_SHARED
AB2B_W4A_ARGS = AB2B_W2_ARGS
AB2B_W4A_LAUNCH = "block=512 dispatch=8 traversal=0 shared=0x20000"

# ---- P2-AB2b-P0B: C box rows=2 minimal plan-only probe on exact B8 ELF ----
# Device NOT RUN (offline 2026-12-29; notes/xmnpu-p2-ab2b-p0b-cbox2.md;
# design notes/xmnpu-p2-ab2b-p0-design-pack.md).  Reuses the exact B8
# 192-word ELF byte-for-byte (same SHA, kernel, windows, f00/f10, C_SETUP
# word); ONLY the plan C TMA geometry changes 512,1,1 -> 512,2,1.  The
# inferred C box is 512*2*4 = 0x1000 B ending at 0x5000, while the unchanged
# ELF C window immediate stays [0x4000,0x4800) and C f10 stays 0x1006: that
# mismatch is the probe variable.  The ELF SHA is shared with B8, so the
# ELF-SHA -> template contract mapping stays uniquely B8; P0-B is a distinct
# PLAN contract selected by exact plan SHA (610d21f8…) + marker
# P2-AB2b-P0B; every P0-B structural finding is hard/non-waivable
# PLAN_AB2B_P0B_*.  Shared 2x d4c/06 + 16x d60 policy findings keep the
# existing exact-SHA B8 P1 waiver (waived=18; --no-waiver FAIL 18).
# ---------------------------------------------------------------------------
AB2B_P0B_CONTRACT = "tma_probe_ab2b_p0b_cbox2_f32"
AB2B_P0B_KERNEL = AB2B_B8_KERNEL
AB2B_P0B_ELF_SHA256 = AB2B_B8_ELF_SHA256
AB2B_P0B_ELF_TOKEN = AB2B_B8_ELF_TOKEN
AB2B_P0B_PLAN_CONTRACT = "tma_probe_ab2b_p0b_cbox2_f32_plan"
AB2B_P0B_PLAN_SHA256 = (
    "610d21f88cbad3f79978d5d6be8f1f9188e136488bdcc361e92e47069826993e")
AB2B_P0B_MARKER = "P2-AB2b-P0B"
AB2B_P0B_WORDS = AB2B_B8_WORDS
AB2B_P0B_WIDTH = AB2B_B8_WIDTH
AB2B_P0B_K = AB2B_B8_K
AB2B_P0B_C_BOX_ROWS = 2
AB2B_P0B_C_BOX_BYTES = 0x1000
AB2B_P0B_C_INFERRED_END = 0x5000
AB2B_P0B_B_BOX_ROWS = AB2B_B8_B_BOX_ROWS
AB2B_P0B_B_TENSOR_ROWS = AB2B_B8_B_TENSOR_ROWS
AB2B_P0B_B_BOX_BYTES = AB2B_B8_B_BOX_BYTES
AB2B_P0B_B_WINDOW_START = AB2B_B8_B_WINDOW_START
AB2B_P0B_B_WINDOW_END = AB2B_B8_B_WINDOW_END
AB2B_P0B_A_WINDOW_START = AB2B_B8_A_WINDOW_START
AB2B_P0B_A_WINDOW_END = AB2B_B8_A_WINDOW_END
AB2B_P0B_C_WINDOW_START = AB2B_B8_C_WINDOW_START
AB2B_P0B_C_WINDOW_END = AB2B_B8_C_WINDOW_END
AB2B_P0B_A_C_ROWS = AB2B_B8_A_C_ROWS
AB2B_P0B_DISPATCH = AB2B_B8_DISPATCH
AB2B_P0B_SHARED = AB2B_B8_SHARED
AB2B_P0B_ARGS = (
    "arg=tma:a:3:0:512,1,1:512,8,1,1:512,1,1,1",
    "arg=tma:b:3:1:512,8,1:512,8,1,1:512,8,1,1",
    "arg=tma:c:3:2:512,2,1:512,8,1,1:512,2,1,1",
    "arg=u32:0",
    "arg=u32:0",
    "arg=u32:0",
)
AB2B_P0B_LAUNCH = AB2B_B8_LAUNCH

# ---------------------------------------------------------------------------
# P2-AB2b-W4bLite: dispatch=2, K=2, B box rows=2, NEW independent K=2 ELF.
# Device NOT RUN (offline 2026-12-29; notes/xmnpu-p2-ab2b-w4b-lite.md).
# New 128-word K=2 ELF (independent of W2/W3/W4a): prefix 55 (B window
# 0x8000) + body 24 (ramp cfg + acc init 1.0f + two 8-word rounds + 5-word
# C store) + suffix 44 + 5 NOP.  B box rows=2 at window [0x8000,0x9000)
# (0x1000 B), B tensor rows=8 [0x8000,0xC000); A/C box1/tensor8 and
# windows/f00/f10 unchanged; dispatch=2, K=2 (block d reads B rows d..d+1;
# max consumed B tensor row = (2-1)+(2-1) = 2 < 8).  The new ELF SHA maps
# uniquely to this template contract and the new plan SHA to the new plan
# contract; every W4b structural finding is hard/non-waivable
# PLAN_AB2B_W4B_*.  New exact-SHA reviewed P1 waiver covers 2x d4c/06 +
# 10x d60 = 12 policy findings; --no-waiver expected FAIL 12.
# ---------------------------------------------------------------------------
AB2B_W4B_CONTRACT = "tma_probe_ab2b_w4b_lite_f32"
AB2B_W4B_KERNEL = "ProbeAb2bW4bLiteD2K2N512F32"
AB2B_W4B_ELF_SHA256 = (
    "9bda4e7d3d0dddd23f96795f0eb0af49af82275febf8e1c37f2bf7a0c43f3c40")
AB2B_W4B_ELF_TOKEN = "probe_ProbeAb2bW4bLiteD2K2N512F32_9bda4e7d3d.elf"
AB2B_W4B_PLAN_CONTRACT = "tma_probe_ab2b_w4b_lite_f32_plan"
AB2B_W4B_PLAN_SHA256 = (
    "258df66f5d141abc98d241785e99d1c2849d85709efa232600d444d93abfd293")
AB2B_W4B_MARKER = "P2-AB2b-W4bLite"
AB2B_W4B_WORDS = 128
AB2B_W4B_WIDTH = 512
AB2B_W4B_K = 2
AB2B_W4B_B_BOX_ROWS = 2
AB2B_W4B_B_TENSOR_ROWS = 8
AB2B_W4B_B_BOX_BYTES = 0x1000
AB2B_W4B_B_WINDOW_START = 0x8000
AB2B_W4B_B_WINDOW_END = 0x9000
AB2B_W4B_A_WINDOW_START = 0x0000
AB2B_W4B_A_WINDOW_END = 0x0800
AB2B_W4B_C_WINDOW_START = 0x4000
AB2B_W4B_C_WINDOW_END = 0x4800
AB2B_W4B_A_C_ROWS = 8
AB2B_W4B_DISPATCH = 2
AB2B_W4B_SHARED = 0x20000
AB2B_W4B_BODY_START = 55
AB2B_W4B_BODY_WORDS = 24
AB2B_W4B_SUFFIX_START = 79
AB2B_W4B_PAD_START = 123
AB2B_W4B_D44_POSITIONS = (12, 83)
AB2B_W4B_D4C_POSITIONS = (54, 79)
AB2B_W4B_A00_POSITIONS = (59, 62, 67, 70)
AB2B_W4B_A20_POSITIONS = (76,)
AB2B_W4B_T9_POSITIONS = (59, 67)
AB2B_W4B_T2_POSITIONS = (62, 70)
AB2B_W4B_D60_POSITIONS = (
    19, 39, 51, 52, 53, 63, 71, 77, 78, 90,
)
AB2B_W4B_D60_COUNT = 10
AB2B_W4B_ARGS = (
    "arg=tma:a:3:0:512,1,1:512,8,1,1:512,1,1,1",
    "arg=tma:b:3:1:512,8,1:512,8,1,1:512,8,1,1",
    "arg=tma:c:3:2:512,1,1:512,8,1,1:512,1,1,1",
    "arg=u32:0",
    "arg=u32:0",
    "arg=u32:0",
)
AB2B_W4B_LAUNCH = "block=512 dispatch=2 traversal=0 shared=0x20000"

# ---------------------------------------------------------------------------
# P2-AB2b-P0B2: plan-only C box 1 -> 2 on reused W4b ELF (K=2, dispatch=2).
# Marker P2-AB2b-P0B2; ELF/input/expected reused from W4b
# (9bda4e7d.../ed132985.../a3521e7e...).  C box rows=2, buffer out (0x55
# sentinel), waived=12.  Device NOT RUN.
# ---------------------------------------------------------------------------
AB2B_P0B2_CONTRACT = "tma_probe_ab2b_p0b2_f32"
AB2B_P0B2_KERNEL = "ProbeAb2bW4bLiteD2K2N512F32"
AB2B_P0B2_ELF_SHA256 = AB2B_W4B_ELF_SHA256
AB2B_P0B2_ELF_TOKEN = AB2B_W4B_ELF_TOKEN
AB2B_P0B2_PLAN_CONTRACT = "tma_probe_ab2b_p0b2_f32_plan"
AB2B_P0B2_PLAN_SHA256 = (
    "fc939bffefeea17c94bd9cab8eafe0d169cfe3010e2ed6eeb6c35edadfec553d")
AB2B_P0B2_MARKER = "P2-AB2b-P0B2"
AB2B_P0B2_WORDS = 128
AB2B_P0B2_WIDTH = 512
AB2B_P0B2_K = 2
AB2B_P0B2_B_BOX_ROWS = 8
AB2B_P0B2_B_TENSOR_ROWS = 8
AB2B_P0B2_B_BOX_BYTES = 0x4000
AB2B_P0B2_B_WINDOW_START = 0x8000
AB2B_P0B2_B_WINDOW_END = 0xC000
AB2B_P0B2_A_WINDOW_START = 0x0000
AB2B_P0B2_A_WINDOW_END = 0x0800
AB2B_P0B2_C_WINDOW_START = 0x4000
AB2B_P0B2_C_WINDOW_END = 0x4800
AB2B_P0B2_C_BOX_END_MAX = 0x8000
AB2B_P0B2_A_C_ROWS = 8
AB2B_P0B2_DISPATCH = 2
AB2B_P0B2_SHARED = 0x20000
AB2B_P0B2_ARGS = (
    "arg=tma:a:3:0:512,1,1:512,8,1,1:512,1,1,1",
    "arg=tma:b:3:1:512,8,1:512,8,1,1:512,8,1,1",
    "arg=tma:c:3:2:512,2,1:512,8,1,1:512,2,1,1",
    "arg=u32:0",
    "arg=u32:0",
    "arg=u32:0",
)
AB2B_P0B2_LAUNCH = "block=512 dispatch=2 traversal=0 shared=0x20000"
AB2B_P0B2_C_WORST_WRITE_END = 0x6000
AB2B_P0B2_C_ALLOC_END = 0x8000
AB2B_P0B2_DECLARED_WINDOW_OVERRUN_BYTES = 0x1800

# ---------------------------------------------------------------------------
# P2-AB2b-Dispatch4: C box1 + dispatch=4 plan-only on reused W4b ELF.
# ---------------------------------------------------------------------------
AB2B_DISPATCH4_MARKER = "P2-AB2b-Dispatch4"
AB2B_DISPATCH4_PLAN_SHA256 = (
    "937eaa3bf29331e164cd645ed6e4c6073a53b3473aaf07a3aec670e990d47343")
AB2B_DISPATCH4_ELF_SHA256 = AB2B_W4B_ELF_SHA256
AB2B_DISPATCH4_ELF_TOKEN = AB2B_W4B_ELF_TOKEN
AB2B_DISPATCH4_KERNEL = "ProbeAb2bW4bLiteD2K2N512F32"

# ---------------------------------------------------------------------------
# P2-AB2b-P0A V1/V3/V2: single-word f00/f10 differential on the B8 ELF.
# Device NOT RUN (offline 2026-12-29; notes/xmnpu-p2-ab2b-p0a-p0d.md;
# design notes/xmnpu-p2-ab2b-p0-design-pack.md; Q93 correction).  Each
# variant changes exactly ONE word of the B8 192-word ELF and therefore has
# a new ELF SHA and a new ELF FILENAME (probe_<kernel>_<sha10>.elf).  The
# plan node binds that filename, kernel and marker, so each variant also
# has its own NEW plan (B8 geometry/windows/input/expected unchanged; B8
# plan 97540bcb… is NOT reused) with its own pinned plan SHA below.  The
# guard selects the variant by the P0-A marker / new ELF SHA and binds the
# exact plan SHA + ELF filename/SHA + template contract.  All P0-A structural
# findings are hard PLAN_AB2B_P0A_*; device NOT RUN.
# V2 (C f10 bits3:1 3 -> 6, C_SETUP mode 3 -> 6) is DEFERRED / NOT
# SCHEDULABLE: mode 6 may read a 24-word C_SETUP and the f10 semantics are
# still inferred; it remains offline-valid but must not be scheduled for a
# device window until a separate safety review.
# ---------------------------------------------------------------------------
AB2B_P0A_KERNEL = AB2B_B8_KERNEL
AB2B_P0A_VARIANT_NAMES = ("V1", "V3", "V2")
AB2B_P0A_DEFERRED = ("V2",)
AB2B_P0A_DEVICE_SCHEDULABLE = {"V1": True, "V3": True, "V2": False}
AB2B_P0A_MARKERS = {
    "V1": "P2-AB2b-P0A-V1",
    "V3": "P2-AB2b-P0A-V3",
    "V2": "P2-AB2b-P0A-V2",
}
AB2B_P0A_CONTRACTS = {
    "V1": "tma_probe_ab2b_p0a_v1_f32",
    "V3": "tma_probe_ab2b_p0a_v3_f32",
    "V2": "tma_probe_ab2b_p0a_v2_f32",
}
AB2B_P0A_PLAN_CONTRACTS = {
    "V1": "tma_probe_ab2b_p0a_v1_f32_plan",
    "V3": "tma_probe_ab2b_p0a_v3_f32_plan",
    "V2": "tma_probe_ab2b_p0a_v2_f32_plan",
}
AB2B_P0A_PLAN_SHA256 = {
    "V1": "20c0c45d74cf8f8f8ffe6fb31579076db6ef3f5f109f5d7e17c5de7ab4024bdd",
    "V3": "13ca7a42b396e6ac1f7cc0f5b13ce38a1ca594bb2b7dc52285dac7b5b7337e26",
    "V2": "141f160943dad4caf6cf735f2799fab1ce94e5cdf8cc9cabc6d0a079db5d2c20",
}
AB2B_P0A_ELF_SHA256 = {
    "V1": "71789d7c80abd8c792375f9365d161472fd8b300e9703fd032def86fd7108f4e",
    "V3": "1e813f8274ffdd5315de0597b2445cab089e6073e0aa20e3114db4542de39592",
    "V2": "5a6cbdfc8e168309505d26bc37665c640a6367c3e2c734a6afd6d1431b8afcb4",
}
AB2B_P0A_ELF_TOKENS = {
    v: "probe_%s_%s.elf" % (AB2B_P0A_KERNEL, sha[:10])
    for v, sha in AB2B_P0A_ELF_SHA256.items()
}
AB2B_P0A_ELF_SHA_TO_VARIANT = {
    v: k for k, v in AB2B_P0A_ELF_SHA256.items()
}
# variant -> (word index, B8 old word, P0-A new word)
AB2B_P0A_WORD_CHANGES = {
    "V1": (49, 0xF000000000000010, 0xF00000000001B010),
    "V3": (34, 0xF00000000001B010, 0xF000000000000010),
    "V2": (154, 0xF100000000001006, 0xF10000000000100C),
}

# ---------------------------------------------------------------------------
# P2-AB2b-P0D-B8: plan-only B box rows 2 -> 8 on the exact W4b-lite ELF.
# Device NOT RUN (offline 2026-12-29; notes/xmnpu-p2-ab2b-p0a-p0d.md;
# design notes/xmnpu-p2-ab2b-p0-design-pack.md, Q90 revision).  The W4b-lite
# ELF word[48] B window base stays 0x8000 and the body B movi immediates are
# unchanged (0x9000 was only the box2-derived window end, never an ELF
# immediate), so the exact W4b-lite 128-word ELF SHA 9bda4e7d… is reused and
# its template contract / reviewed P1 waiver stay unique to W4b-lite.  P0-D
# is selected by its new plan SHA + marker P2-AB2b-P0D-B8; all structural
# findings are hard PLAN_AB2B_P0D_B8_*.
# ---------------------------------------------------------------------------
AB2B_P0D_B8_CONTRACT = "tma_probe_ab2b_p0d_b8_f32"
AB2B_P0D_B8_CONTRACT_NAME = "tma_probe_ab2b_p0d_b8_f32_plan"
AB2B_P0D_B8_TEMPLATE = AB2B_W4B_CONTRACT
AB2B_P0D_B8_KERNEL = AB2B_W4B_KERNEL
AB2B_P0D_B8_ELF_SHA256 = AB2B_W4B_ELF_SHA256
AB2B_P0D_B8_ELF_TOKEN = AB2B_W4B_ELF_TOKEN
AB2B_P0D_B8_PLAN_SHA256 = (
    "b1ac99dee0e07c891909b0a6a1599f97c54684dc89df971118714caeacec3d20")
AB2B_P0D_B8_MARKER = "P2-AB2b-P0D-B8"
AB2B_P0D_B8_WORDS = AB2B_W4B_WORDS
AB2B_P0D_B8_WIDTH = AB2B_W4B_WIDTH
AB2B_P0D_B8_K = AB2B_W4B_K
AB2B_P0D_B8_B_BOX_ROWS = 8
AB2B_P0D_B8_B_TENSOR_ROWS = AB2B_W4B_B_TENSOR_ROWS
AB2B_P0D_B8_B_BOX_BYTES = 0x4000
AB2B_P0D_B8_B_WINDOW_START = 0x8000
AB2B_P0D_B8_B_WINDOW_END = 0xC000
AB2B_P0D_B8_A_WINDOW_START = AB2B_W4B_A_WINDOW_START
AB2B_P0D_B8_A_WINDOW_END = AB2B_W4B_A_WINDOW_END
AB2B_P0D_B8_C_WINDOW_START = AB2B_W4B_C_WINDOW_START
AB2B_P0D_B8_C_WINDOW_END = AB2B_W4B_C_WINDOW_END
AB2B_P0D_B8_A_C_ROWS = AB2B_W4B_A_C_ROWS
AB2B_P0D_B8_DISPATCH = AB2B_W4B_DISPATCH
AB2B_P0D_B8_SHARED = AB2B_W4B_SHARED
AB2B_P0D_B8_ARGS = (
    "arg=tma:a:3:0:512,1,1:512,8,1,1:512,1,1,1",
    "arg=tma:b:3:1:512,8,1:512,8,1,1:512,8,1,1",
    "arg=tma:c:3:2:512,1,1:512,8,1,1:512,1,1,1",
    "arg=u32:0",
    "arg=u32:0",
    "arg=u32:0",
)
AB2B_P0D_B8_LAUNCH = "block=512 dispatch=2 traversal=0 shared=0x20000"


def _ab2a_expected_words() -> Tuple[int, ...]:
    """Exact 128-word P-G1-AB2a probe (review 2026-12-24)."""
    words = (
        0x70001F100000000C, 0x70200F0200000FFF, 0x6020013000000101, 0xD2009F010000000C,
        0x70202F0100000009, 0x4C201F0009002101, 0x60201F3100001100, 0x70202F0200000000,
        0x60209F2000002101, 0xD200AF00000000F7, 0xD000B0200000900A, 0xD20F7F000000000B,
        0xD44F7F0200000026, 0xD0006F070040600E, 0xC0010F5000000800, 0xC0000F2000020800,
        0xD2001F0100000010, 0xD001AF2300001006, 0xD2006F0100000008, 0xD600010200000000,
        0xD000BF2300006000, 0xD200CF01000000FF, 0xD0000F200000C000, 0xD0000F210000B000,
        0xD200BF0100001000, 0x70201F0100000000, 0x70202F0100000016, 0x50201F000B002101,
        0x70218F0400000101, 0xD2019F0000000017, 0xD201BF0100000000, 0xD201CF000000001B,
        0xD201DF000000001B, 0xD201EF000000001B, 0xF00000000001B010, 0xD0000F070040700E,
        0xC0010F5000000802, 0xC0002F2000020802, 0xD001AF2300001000, 0xD600010200000000,
        0xD0000F2300006002, 0xD0001F200000C002, 0xD0000F2100000001, 0x70201F0100000000,
        0x70202F0100000016, 0x50201F000B002101, 0x70218F0400000101, 0xD2019F0000000017,
        0xD2000F0100002000, 0xF000000000000010, 0xD00F7F210000A0F7, 0xD600030000000000,
        0xD600030200000000, 0xD600070100000000, 0xD4C00F0600000000, 0x70201F0200000002,
        0x60200F3300001100, 0x70209F0200000000, 0xA000300004109000, 0x70202F0200002000,
        0x60202F1400002100, 0xA000200004102000, 0xD600040100000000, 0x70201F0200000000,
        0x60202F0000003102, 0x60201F0100002101, 0x70202F0200004000, 0x60200F3100002100,
        0xA200100004100000, 0xD600070100000000, 0xD600030200000000, 0xD4C00F0600000000,
        0xD2000F00000000F7, 0xD0001F2000009000, 0xD20F7F0000000001, 0xD44F7F0200000018,
        0xD0001F070040800E, 0xC0006F5000000804, 0xC0002F2000020804, 0xD2003F0100000010,
        0xD0010F2300003001, 0xD2001F0100000008, 0xD600010200000000, 0xD0001F2300001002,
        0xD2003F01000000FF, 0xD0002F2000003002, 0xD0001F2100001002, 0xD2002F0100001000,
        0x70200F0100000001, 0x70201F010000000C, 0x50200F0002001100, 0x7020EF0400000100,
        0xD200FF000000000D, 0xD2011F0100000000, 0xD2012F0000000011, 0xD2013F0000000011,
        0xD2014F0000000011, 0xD2001F0100004000, 0xF100000000001006, 0xD00F7F21000000F7,
        0xD400000100000000, 0xD400000000000000, 0xD400000000000000, 0xD400000000000000,
        0xD400000000000000, 0xD400000000000000, 0xD400000000000000, 0xD400000000000000,
        0xD400000000000000, 0xD400000000000000, 0xD400000000000000, 0xD400000000000000,
        0xD400000000000000, 0xD400000000000000, 0xD400000000000000, 0xD400000000000000,
        0xD400000000000000, 0xD400000000000000, 0xD400000000000000, 0xD400000000000000,
        0xD400000000000000, 0xD400000000000000, 0xD400000000000000, 0xD400000000000000,
        0xD400000000000000, 0xD400000000000000, 0xD400000000000000, 0xD400000000000000,
    )
    assert len(words) == AB2A_WORDS, len(words)
    return words


def _tp_check_gemm_ab2a(kernel: str, words: Sequence[int],
                        raws: Optional[Dict[str, Any]],
                        report: Report,
                        require_meta: bool = True,
                        extra: Optional[Dict[str, int]] = None) -> None:
    """Exact 128-word / metadata contract for the P-G1-AB2a probe."""
    def bad(code: str, msg: str, idx: Optional[int] = None) -> None:
        report.hard(code, "kernel %s: %s" % (kernel, msg), kernel=kernel,
                    key=(AB2A_CONTRACT, code, idx))

    if kernel != AB2A_KERNEL:
        bad("TEMPLATE_NAME", "kernel name %r != %r"
            % (kernel, AB2A_KERNEL))
    if require_meta:
        if raws is None:
            bad("TEMPLATE_META", "missing kernel metadata")
        else:
            got = (raws.get("abi"), raws.get("info"), raws.get("arg"))
            exp = (AB2A_ABI, AB2A_INFO, AB2A_ARG)
            if got != exp:
                bad("TEMPLATE_META", "ABI/info/arg mismatch: got %r"
                    % (got,))
            # Hardware slots are encoded in the low byte of each 16-bit
            # .k_arg halfword: mem-mode 3 (TMA descriptor) at slots 0/2/4,
            # mem-mode 2 (u32 scalar) at slots 6/7/8.  Keep this explicit
            # rather than relying only on the full ARG equality above.
            arg_raw = raws.get("arg")
            if isinstance(arg_raw, (bytes, bytearray)):
                halves = tuple(
                    int.from_bytes(bytes(arg_raw)[i:i + 2], "little")
                    for i in range(0, len(arg_raw) - 1, 2))
                slots = tuple(h & 0xFF for h in halves)
                modes = tuple((h >> 8) & 0xFF for h in halves)
                if (halves != AB2B_B8_ARG_HALFWORDS
                        or slots != (AB2B_B8_DESC_SLOTS
                                     + AB2B_B8_U32_SLOTS)
                        or modes != (3, 3, 3, 2, 2, 2)):
                    bad("TEMPLATE_META",
                        ".k_arg halfwords %r (slots %r, mem-modes %r) != "
                        "TMA slots 0/2/4 + u32 slots 6/7/8"
                        % (halves, slots, modes))
    ws = [int(w) & 0xFFFFFFFFFFFFFFFF for w in words]
    if len(ws) != AB2A_WORDS:
        bad("TEMPLATE_LAYOUT", "word count %d != %d"
            % (len(ws), AB2A_WORDS))
        return
    # Explicit structural assertions document the reviewed 3-descriptor
    # combination: stock DemoAdd prefix (d44 12/75 forward; word8 is not a
    # unary d44), 2 a00 (T=9 A-window + T=2 B-window), 1 a20 C store, 9 d60,
    # 2 d4c/06 markers, no count/loop.
    d44 = tuple(i for i, w in enumerate(ws)
                if _decode_word(w)["op"] == 0xD44)
    if d44 != AB2A_D44_POSITIONS:
        bad("TEMPLATE_BODY", "d44 positions %r != %r"
            % (d44, AB2A_D44_POSITIONS))
    markers = tuple(i for i, w in enumerate(ws)
                    if _decode_word(w)["op"] == 0xD4C)
    if markers != AB2A_MARKER_POSITIONS:
        bad("TEMPLATE_BODY", "d4c markers %r != %r"
            % (markers, AB2A_MARKER_POSITIONS))
    a00 = tuple(i for i, w in enumerate(ws)
                if _decode_word(w)["op"] == 0xA00)
    if a00 != AB2A_A00_POSITIONS:
        bad("TEMPLATE_BODY", "a00 positions %r != %r"
            % (a00, AB2A_A00_POSITIONS))
    a20 = tuple(i for i, w in enumerate(ws)
                if _decode_word(w)["op"] == 0xA20)
    if a20 != AB2A_A20_POSITIONS:
        bad("TEMPLATE_BODY", "a20 positions %r != %r (C row store)"
            % (a20, AB2A_A20_POSITIONS))
    t9 = tuple(i for i in a00 if ((ws[i] >> 12) & 0xF) == 9)
    t2 = tuple(i for i in a00 if ((ws[i] >> 12) & 0xF) == 2)
    if t9 != AB2A_T9_POSITIONS:
        bad("TEMPLATE_BODY", "T=9 a00 positions %r != %r"
            % (t9, AB2A_T9_POSITIONS))
    if t2 != AB2A_T2_POSITIONS:
        bad("TEMPLATE_BODY", "T=2 a00 positions %r != %r"
            % (t2, AB2A_T2_POSITIONS))
    if any(_decode_word(w)["op"] == 0xD02 for w in ws):
        bad("TEMPLATE_BODY", "d02/13 count read/update must not appear")
    if any(_decode_word(w)["op"] == 0xD54 for w in ws):
        bad("TEMPLATE_BODY", "d54 branch must not appear")
    if sum(1 for w in ws if _decode_word(w)["op"] == 0xD60) != AB2A_D60_COUNT:
        bad("TEMPLATE_BODY", "d60 count must be %d" % AB2A_D60_COUNT)
    exp_words = _ab2a_expected_words()
    if tuple(ws) != exp_words:
        diffs = [i for i, (a, b) in enumerate(zip(ws, exp_words))
                 if a != b]
        i = diffs[0]
        bad("TEMPLATE_BODY",
            "%d word(s) differ; first idx %d: got %s expected %s"
            % (len(diffs), i, _fmt_word(ws[i]), _fmt_word(exp_words[i])),
            i)


def _ab2b_b8_expected_words() -> Tuple[int, ...]:
    """Exact 192-word P2-AB2b-B8 probe (review 2026-12-28).

    Prefix/suffix are the stock 3-descriptor DemoAdd template (same as AB2a);
    only word 48 (B window d200* immediate) moves 0x2000 -> 0x8000.  Body is
    the K=8 static unroll (per k: movi_v(9,4k) + a00 T=9 + movi_v(2,
    0x8000+0x800k) + B cfg + a00 T=2 + sync4 low=0 + MUL + ADD), then the
    C row0 store (movi_v(2,0x4000) + store cfg + a20 T=0 reg1 + sync7 +
    sync3).  21 NOP words pad to 192 words / 1536 B.
    """
    ab2a = _ab2a_expected_words()
    prefix = list(ab2a[:55])
    prefix[48] = 0xD2000F0100008000
    body = [0x70201F0200000002, 0x60200F3300001100, 0x70201F0200000000]
    for k in range(AB2B_B8_K):
        body.extend([
            0x70209F0200000000 | (4 * k),          # movi_v(9, 4*k)
            0xA000300004109000,                     # a00 T=9 reg=3 (A scalar)
            0x70202F0200008000 | (0x800 * k),       # movi_v(2, 0x8000+0x800k)
            0x60202F1400002100,                     # B load cfg
            0xA000200004102000,                     # a00 T=2 reg=2 (B row)
            0xD600040100000000,                     # sync4 low=0
            0x60202F0000003102,                     # MUL v2 = v2 * v3
            0x60201F0100002101,                     # ADD v1 = v1 + v2
        ])
    body.extend([
        0x70202F0200004000,                         # movi_v(2, 0x4000) C window
        0x60200F3100002100,                         # C store cfg
        0xA200100004100000,                         # a20 T=0 reg=1 C store
        0xD600070100000000,                         # sync7
        0xD600030200000000,                         # sync3
    ])
    assert len(body) == AB2B_B8_BODY_WORDS, len(body)
    suffix = list(ab2a[71:115])
    assert len(suffix) == 44, len(suffix)
    words = tuple(prefix + body + suffix
                  + [0xD400000000000000] * 21)
    assert len(words) == AB2B_B8_WORDS, len(words)
    return words


def _tp_check_gemm_ab2b_b8(kernel: str, words: Sequence[int],
                           raws: Optional[Dict[str, Any]],
                           report: Report,
                           require_meta: bool = True,
                           extra: Optional[Dict[str, int]] = None,
                           expected_kernel: Optional[str] = None,
                           contract_name: Optional[str] = None) -> None:
    """Exact 192-word / metadata contract for the P2-AB2b-B8 probe.

    Covers the 3-descriptor ABI/geometry, B rows=8 (box 0x4000 B), B window
    [0x8000,0xC000) with A [0x0,0x800)/C [0x4000,0x4800) unchanged, f00/f10
    unchanged, the 8-round K=8 body (16 a00, 8 sync4, 5 store words), no
    d02/13 count or d4c/02 back-edge, suffix and NOP padding.
    """
    exp_kernel = expected_kernel or AB2B_B8_KERNEL
    contract = contract_name or AB2B_B8_CONTRACT

    def bad(code: str, msg: str, idx: Optional[int] = None) -> None:
        report.hard(code, "kernel %s: %s" % (kernel, msg), kernel=kernel,
                    key=(contract, code, idx))

    if kernel != exp_kernel:
        bad("TEMPLATE_NAME", "kernel name %r != %r"
            % (kernel, exp_kernel))
    if require_meta:
        if raws is None:
            bad("TEMPLATE_META", "missing kernel metadata")
        else:
            got = (raws.get("abi"), raws.get("info"), raws.get("arg"))
            exp = (AB2A_ABI, AB2A_INFO, AB2A_ARG)
            if got != exp:
                bad("TEMPLATE_META", "ABI/info/arg mismatch: got %r"
                    % (got,))
    ws = [int(w) & 0xFFFFFFFFFFFFFFFF for w in words]
    if len(ws) != AB2B_B8_WORDS:
        bad("TEMPLATE_LAYOUT", "word count %d != %d"
            % (len(ws), AB2B_B8_WORDS))
        return

    ops = [_decode_word(w)["op"] for w in ws]
    d44 = tuple(i for i, op in enumerate(ops) if op == 0xD44)
    if d44 != AB2B_B8_D44_POSITIONS:
        bad("TEMPLATE_BODY", "d44 positions %r != %r"
            % (d44, AB2B_B8_D44_POSITIONS))
    d4c = tuple(i for i, op in enumerate(ops) if op == 0xD4C)
    if d4c != AB2B_B8_D4C_POSITIONS:
        bad("TEMPLATE_BODY", "d4c markers %r != %r"
            % (d4c, AB2B_B8_D4C_POSITIONS))
    for i in d4c:
        if _decode_word(ws[i])["b4"] != 0x06:
            bad("TEMPLATE_BODY", "d4c marker b4=%#x != 0x06 (no d4c/02 "
                "back-edge)" % _decode_word(ws[i])["b4"], i)
    if any(op == 0xD02 for op in ops):
        bad("TEMPLATE_BODY", "d02/13 count read/update must not appear")
    if any(op == 0xD54 for op in ops):
        bad("TEMPLATE_BODY", "d54 branch must not appear")
    a00 = tuple(i for i, op in enumerate(ops) if op == 0xA00)
    if a00 != AB2B_B8_A00_POSITIONS:
        bad("TEMPLATE_BODY", "a00 positions %r != %r"
            % (a00, AB2B_B8_A00_POSITIONS))
    a20 = tuple(i for i, op in enumerate(ops) if op == 0xA20)
    if a20 != AB2B_B8_A20_POSITIONS:
        bad("TEMPLATE_BODY", "a20 positions %r != %r"
            % (a20, AB2B_B8_A20_POSITIONS))
    t9 = tuple(i for i in a00 if ((ws[i] >> 12) & 0xF) == 9)
    t2 = tuple(i for i in a00 if ((ws[i] >> 12) & 0xF) == 2)
    if t9 != AB2B_B8_T9_POSITIONS:
        bad("TEMPLATE_BODY", "T=9 a00 positions %r != %r"
            % (t9, AB2B_B8_T9_POSITIONS))
    if t2 != AB2B_B8_T2_POSITIONS:
        bad("TEMPLATE_BODY", "T=2 a00 positions %r != %r"
            % (t2, AB2B_B8_T2_POSITIONS))
    d60 = tuple(i for i, op in enumerate(ops) if op == 0xD60)
    if sorted(d60) != sorted(AB2B_B8_D60_POSITIONS):
        bad("TEMPLATE_BODY", "d60 positions %r != %r"
            % (sorted(d60), sorted(AB2B_B8_D60_POSITIONS)))
    sync4 = tuple(i for i in d60
                  if ws[i] == 0xD600040100000000)
    if sync4 != AB2B_B8_SYNC4_POSITIONS:
        bad("TEMPLATE_BODY", "8x sync4 positions %r != %r"
            % (sync4, AB2B_B8_SYNC4_POSITIONS))
    if ws[125] != 0xD600070100000000 or ws[126] != 0xD600030200000000:
        bad("TEMPLATE_BODY", "tail sync7/sync3 words differ at 125/126")

    # f00/f10 and the B window move 0x2000 -> 0x8000 are pinned on the
    # exact stock words, independent of the final full-tuple comparison.
    if ws[34] != 0xF00000000001B010:
        bad("TEMPLATE_BODY", "A f00 word34=%s != 0xF00000000001B010"
            % _fmt_word(ws[34]), 34)
    if ws[49] != 0xF000000000000010:
        bad("TEMPLATE_BODY", "B f00 word49=%s != 0xF000000000000010"
            % _fmt_word(ws[49]), 49)
    if ws[154] != 0xF100000000001006:
        bad("TEMPLATE_BODY", "C f10 word154=%s != 0xF100000000001006"
            % _fmt_word(ws[154]), 154)
    if ws[48] != 0xD2000F0100008000:
        bad("TEMPLATE_BODY", "B window word48=%s != 0xD2000F0100008000 "
            "(B window must be [0x8000,0xC000), C [0x4000,0x4800), "
            "A [0x0,0x800))" % _fmt_word(ws[48]), 48)
    if ws[153] != 0xD2001F0100004000:
        bad("TEMPLATE_BODY", "C window word153=%s != 0xD2001F0100004000"
            % _fmt_word(ws[153]), 153)
    for k in range(AB2B_B8_K):
        base = 58 + 8 * k
        if (ws[base] != (0x70209F0200000000 | (4 * k))
                or ws[base + 2] != (0x70202F0200008000 | (0x800 * k))):
            bad("TEMPLATE_BODY",
                "round k=%d A/B offset words differ at %d/%d "
                "(A=4*k, B=0x8000+0x800*k)"
                % (k, base, base + 2), base)
        if (ws[base + 1] != 0xA000300004109000
                or ws[base + 3] != 0x60202F1400002100
                or ws[base + 4] != 0xA000200004102000
                or ws[base + 5] != 0xD600040100000000
                or ws[base + 6] != 0x60202F0000003102
                or ws[base + 7] != 0x60201F0100002101):
            bad("TEMPLATE_BODY",
                "round k=%d body sequence differs (a00 T9, B cfg, a00 T2, "
                "sync4, MUL, ADD)" % k, base)
    if (ws[55], ws[56], ws[57]) != (
            0x70201F0200000002, 0x60200F3300001100, 0x70201F0200000000):
        bad("TEMPLATE_BODY", "ramp cfg / acc-zero words 55..57 differ")
    if (ws[122], ws[123], ws[124], ws[125], ws[126]) != (
            0x70202F0200004000, 0x60200F3100002100, 0xA200100004100000,
            0xD600070100000000, 0xD600030200000000):
        bad("TEMPLATE_BODY", "C row0 store words 122..126 differ")

    exp_words = _ab2b_b8_expected_words()
    if tuple(ws) != exp_words:
        diffs = [i for i, (a, b) in enumerate(zip(ws, exp_words))
                 if a != b]
        i = diffs[0]
        bad("TEMPLATE_BODY",
            "%d word(s) differ; first idx %d: got %s expected %s"
            % (len(diffs), i, _fmt_word(ws[i]), _fmt_word(exp_words[i])),
            i)


def _tp_check_gemm_ab2b_m8n(kernel: str, words: Sequence[int],
                            raws: Optional[Dict[str, Any]],
                            report: Report,
                            require_meta: bool = True) -> None:
    """Exact contract for P2-AB2b-M8N (same 192-word body as AB2b-B8).

    Only the kernel name/ELF SHA and plan layout differ from AB2b-B8; the
    word-level structural check is the shared B8 body check with the M8N
    kernel name and contract key.
    """
    _tp_check_gemm_ab2b_b8(
        kernel, words, raws, report, require_meta=require_meta,
        expected_kernel=AB2B_M8N_KERNEL, contract_name=AB2B_M8N_CONTRACT)


def _tp_check_gemm_ab2b_p0a(kernel: str, words: Sequence[int],
                            raws: Optional[Dict[str, Any]],
                            report: Report,
                            variant: str,
                            require_meta: bool = True) -> None:
    """Exact contract for P2-AB2b-P0A V1/V3/V2 (single-word B8 delta).

    The 192-word B8 body is validated with the variant's own target word
    restored to its B8 value (so every other word must equal B8 exactly),
    then the one changed f00/f10 word is pinned to the design value.
    """
    idx, old, new = AB2B_P0A_WORD_CHANGES[variant]
    contract = AB2B_P0A_CONTRACTS[variant]

    def bad(code: str, msg: str, i: Optional[int] = None) -> None:
        report.hard(code, "kernel %s: P0-A %s: %s" % (kernel, variant, msg),
                    kernel=kernel, key=(contract, code, i))

    ws = [int(w) & 0xFFFFFFFFFFFFFFFF for w in words]
    if len(ws) != AB2B_B8_WORDS:
        bad("TEMPLATE_LAYOUT", "word count %d != %d"
            % (len(ws), AB2B_B8_WORDS))
        return
    b8_ws = list(ws)
    b8_ws[idx] = old
    _tp_check_gemm_ab2b_b8(kernel, b8_ws, raws, report,
                           require_meta=require_meta,
                           expected_kernel=AB2B_P0A_KERNEL,
                           contract_name=contract)
    if ws[idx] != new:
        bad("TEMPLATE_BODY", "word[%d]=%s != target %s"
            % (idx, _fmt_word(ws[idx]), _fmt_word(new)), idx)
def _ab2b_w2_expected_words() -> Tuple[int, ...]:
    """Exact 128-word P2-AB2b-W2 probe (offline 2026-12-29; device NOT RUN).

    Prefix/suffix are the pinned stock 3-descriptor DemoAdd template (same as
    AB2a); only word 48 (B window d200* immediate) moves 0x2000 -> 0x8000.
    The K=1 body is 16 words: ramp cfg 3 words, one round 8 words (A scalar
    a00 T=9, B[0,:] a00 T=2, sync4 low=0, MUL, ADD), C store 5 words.  13 NOP
    words pad to 128 words / 1024 B.  No f00/f10/window field is invented.
    """
    ab2a = _ab2a_expected_words()
    prefix = list(ab2a[:55])
    prefix[48] = 0xD2000F0100008000
    body = [
        0x70201F0200000002, 0x60200F3300001100, 0x70201F0200000000,
        0x70209F0200000000, 0xA000300004109000, 0x70202F0200008000,
        0x60202F1400002100, 0xA000200004102000, 0xD600040100000000,
        0x60202F0000003102, 0x60201F0100002101, 0x70202F0200004000,
        0x60200F3100002100, 0xA200100004100000, 0xD600070100000000,
        0xD600030200000000,
    ]
    assert len(body) == AB2B_W2_BODY_WORDS, len(body)
    suffix = list(ab2a[71:115])
    assert len(suffix) == 44, len(suffix)
    words = tuple(prefix + body + suffix
                  + [0xD400000000000000] * 13)
    assert len(words) == AB2B_W2_WORDS, len(words)
    return words


def _tp_check_gemm_ab2b_w2(kernel: str, words: Sequence[int],
                           raws: Optional[Dict[str, Any]],
                           report: Report,
                           require_meta: bool = True,
                           extra: Optional[Dict[str, int]] = None) -> None:
    """Exact 128-word / metadata contract for the P2-AB2b-W2 probe.

    Covers the 3-descriptor ABI/geometry, B rows=8 (box 0x4000 B), B window
    [0x8000,0xC000) with A [0x0,0x800)/C [0x4000,0x4800) unchanged, f00/f10
    unchanged, the K=1 single-round 16-word body (T=9 + T=2 + one sync4 +
    MUL + ADD + 5-word C store), no d02/13 count or d4c/02 back-edge, suffix
    and 13 NOP pad words.  The body is identical in structure to one round
    of AB2b-B8; only the dispatch launch differs (2 instead of 1).
    """
    def bad(code: str, msg: str, idx: Optional[int] = None) -> None:
        report.hard(code, "kernel %s: %s" % (kernel, msg), kernel=kernel,
                    key=(AB2B_W2_CONTRACT, code, idx))

    if kernel != AB2B_W2_KERNEL:
        bad("TEMPLATE_NAME", "kernel name %r != %r"
            % (kernel, AB2B_W2_KERNEL))
    if require_meta:
        if raws is None:
            bad("TEMPLATE_META", "missing kernel metadata")
        else:
            got = (raws.get("abi"), raws.get("info"), raws.get("arg"))
            exp = (AB2A_ABI, AB2A_INFO, AB2A_ARG)
            if got != exp:
                bad("TEMPLATE_META", "ABI/info/arg mismatch: got %r"
                    % (got,))
    ws = [int(w) & 0xFFFFFFFFFFFFFFFF for w in words]
    if len(ws) != AB2B_W2_WORDS:
        bad("TEMPLATE_LAYOUT", "word count %d != %d"
            % (len(ws), AB2B_W2_WORDS))
        return

    ops = [_decode_word(w)["op"] for w in ws]
    d44 = tuple(i for i, op in enumerate(ops) if op == 0xD44)
    if d44 != AB2B_W2_D44_POSITIONS:
        bad("TEMPLATE_BODY", "d44 positions %r != %r"
            % (d44, AB2B_W2_D44_POSITIONS))
    d4c = tuple(i for i, op in enumerate(ops) if op == 0xD4C)
    if d4c != AB2B_W2_D4C_POSITIONS:
        bad("TEMPLATE_BODY", "d4c markers %r != %r"
            % (d4c, AB2B_W2_D4C_POSITIONS))
    for i in d4c:
        if _decode_word(ws[i])["b4"] != 0x06:
            bad("TEMPLATE_BODY", "d4c marker b4=%#x != 0x06 (no d4c/02 "
                "back-edge)" % _decode_word(ws[i])["b4"], i)
    if any(op == 0xD02 for op in ops):
        bad("TEMPLATE_BODY", "d02/13 count read/update must not appear")
    if any(op == 0xD54 for op in ops):
        bad("TEMPLATE_BODY", "d54 branch must not appear")
    a00 = tuple(i for i, op in enumerate(ops) if op == 0xA00)
    if a00 != AB2B_W2_A00_POSITIONS:
        bad("TEMPLATE_BODY", "a00 positions %r != %r"
            % (a00, AB2B_W2_A00_POSITIONS))
    a20 = tuple(i for i, op in enumerate(ops) if op == 0xA20)
    if a20 != AB2B_W2_A20_POSITIONS:
        bad("TEMPLATE_BODY", "a20 positions %r != %r"
            % (a20, AB2B_W2_A20_POSITIONS))
    t9 = tuple(i for i in a00 if ((ws[i] >> 12) & 0xF) == 9)
    t2 = tuple(i for i in a00 if ((ws[i] >> 12) & 0xF) == 2)
    if t9 != AB2B_W2_T9_POSITIONS:
        bad("TEMPLATE_BODY", "T=9 a00 positions %r != %r"
            % (t9, AB2B_W2_T9_POSITIONS))
    if t2 != AB2B_W2_T2_POSITIONS:
        bad("TEMPLATE_BODY", "T=2 a00 positions %r != %r"
            % (t2, AB2B_W2_T2_POSITIONS))
    d60 = tuple(i for i, op in enumerate(ops) if op == 0xD60)
    if sorted(d60) != sorted(AB2B_W2_D60_POSITIONS):
        bad("TEMPLATE_BODY", "d60 positions %r != %r"
            % (sorted(d60), sorted(AB2B_W2_D60_POSITIONS)))
    if len(d60) != AB2B_W2_D60_COUNT:
        bad("TEMPLATE_BODY", "d60 count %d != %d"
            % (len(d60), AB2B_W2_D60_COUNT))

    # f00/f10 and the B window move 0x2000 -> 0x8000 are pinned on the
    # exact stock words, independent of the final full-tuple comparison.
    if ws[34] != 0xF00000000001B010:
        bad("TEMPLATE_BODY", "A f00 word34=%s != 0xF00000000001B010"
            % _fmt_word(ws[34]), 34)
    if ws[49] != 0xF000000000000010:
        bad("TEMPLATE_BODY", "B f00 word49=%s != 0xF000000000000010"
            % _fmt_word(ws[49]), 49)
    if ws[98] != 0xF100000000001006:
        bad("TEMPLATE_BODY", "C f10 word98=%s != 0xF100000000001006"
            % _fmt_word(ws[98]), 98)
    if ws[48] != 0xD2000F0100008000:
        bad("TEMPLATE_BODY", "B window word48=%s != 0xD2000F0100008000 "
            "(B window must be [0x8000,0xC000), C [0x4000,0x4800), "
            "A [0x0,0x800))" % _fmt_word(ws[48]), 48)
    if ws[97] != 0xD2001F0100004000:
        bad("TEMPLATE_BODY", "C window word97=%s != 0xD2001F0100004000"
            % _fmt_word(ws[97]), 97)
    if (ws[55], ws[56], ws[57]) != (
            0x70201F0200000002, 0x60200F3300001100, 0x70201F0200000000):
        bad("TEMPLATE_BODY", "ramp cfg / acc-zero words 55..57 differ")
    if (ws[58], ws[59], ws[60], ws[61], ws[62], ws[63], ws[64], ws[65]) != (
            0x70209F0200000000, 0xA000300004109000, 0x70202F0200008000,
            0x60202F1400002100, 0xA000200004102000, 0xD600040100000000,
            0x60202F0000003102, 0x60201F0100002101):
        bad("TEMPLATE_BODY", "K=1 round words 58..65 differ "
            "(movi_v(9,0) a00 T=9 movi_v(2,0x8000) B cfg a00 T=2 sync4 "
            "MUL ADD)")
    if (ws[66], ws[67], ws[68], ws[69], ws[70]) != (
            0x70202F0200004000, 0x60200F3100002100, 0xA200100004100000,
            0xD600070100000000, 0xD600030200000000):
        bad("TEMPLATE_BODY", "C row0 store words 66..70 differ")
    if ws[100] != 0xD400000100000000:
        bad("TEMPLATE_BODY", "exit word100=%s != 0xD400000100000000"
            % _fmt_word(ws[100]), 100)
    for i in range(AB2B_W2_PAD_START, AB2B_W2_WORDS):
        if ws[i] != 0xD400000000000000:
            bad("TEMPLATE_LAYOUT", "pad word %d=%s is not NOP"
                % (i, _fmt_word(ws[i])), i)

    exp_words = _ab2b_w2_expected_words()
    if tuple(ws) != exp_words:
        diffs = [i for i, (a, b) in enumerate(zip(ws, exp_words))
                 if a != b]
        i = diffs[0]
        bad("TEMPLATE_BODY",
            "%d word(s) differ; first idx %d: got %s expected %s"
            % (len(diffs), i, _fmt_word(ws[i]), _fmt_word(exp_words[i])),
            i)

def _ab2b_w4b_lite_expected_words() -> Tuple[int, ...]:
    """Exact 128-word P2-AB2b-W4bLite K=2 probe (offline 2026-12-29; device
    NOT RUN).

    New independent K=2 ELF.  Prefix/suffix are the pinned stock 3-descriptor
    DemoAdd template (same as AB2a); word 48 (B window d200* immediate) is
    0x8000.  Body is 24 words: ramp cfg 3 words (stock 55/56 + acc init
    movi_v(v1,1.0f)), two 8-word rounds (round k: movi_v(9,4k) a00 T=9 A,
    movi_v(2,0x8000+0x800k) B cfg a00 T=2 sync4 MUL ADD), 5-word C store;
    suffix 44 words (positions 79..122, includes the d44@83 marker and exit
    @108) + 5 NOP words (123..127).  No f00/f10/window field is invented.
    """
    ab2a = _ab2a_expected_words()
    prefix = list(ab2a[:55])
    prefix[48] = 0xD2000F0100008000
    body = [
        0x70201F0200000002, 0x60200F3300001100, 0x70201F023F800000,
        0x70209F0200000000, 0xA000300004109000, 0x70202F0200008000,
        0x60202F1400002100, 0xA000200004102000, 0xD600040100000000,
        0x60202F0000003102, 0x60201F0100002101,
        0x70209F0200000004, 0xA000300004109000, 0x70202F0200008800,
        0x60202F1400002100, 0xA000200004102000, 0xD600040100000000,
        0x60202F0000003102, 0x60201F0100002101,
        0x70202F0200004000, 0x60200F3100002100, 0xA200100004100000,
        0xD600070100000000, 0xD600030200000000,
    ]
    assert len(body) == AB2B_W4B_BODY_WORDS, len(body)
    suffix = list(ab2a[71:115])
    assert len(suffix) == 44, len(suffix)
    words = tuple(prefix + body + suffix
                  + [0xD400000000000000] * 5)
    assert len(words) == AB2B_W4B_WORDS, len(words)
    return words


def _tp_check_gemm_ab2b_w4b_lite(kernel: str, words: Sequence[int],
                                 raws: Optional[Dict[str, Any]],
                                 report: Report,
                                 require_meta: bool = True,
                                 extra: Optional[Dict[str, int]] = None) -> None:
    """Exact 128-word / metadata contract for the P2-AB2b-W4bLite probe.

    Covers the 3-descriptor ABI/geometry, NEW independent K=2 ELF, A/C
    box1/tensor rows 8 and windows + f00/f10 unchanged, B box rows=2 (0x1000
    B) at window [0x8000,0x9000) with tensor rows 8, the K=2 acc-init-1.0f
    24-word body (two rounds of T=9 + T=2 + sync4 + MUL + ADD + 5-word C
    store), no d02/13 count or d4c/02 back-edge, suffix and 5 NOP pad words.
    Two separate rounds (MUL then ADD, no FMA), nonzero init 1.0f, order k0
    then k1; only C rows 0,1 are compared and rows 2..7 are undefined.
    """
    def bad(code: str, msg: str, idx: Optional[int] = None) -> None:
        report.hard(code, "kernel %s: %s" % (kernel, msg), kernel=kernel,
                    key=(AB2B_W4B_CONTRACT, code, idx))

    if kernel != AB2B_W4B_KERNEL:
        bad("TEMPLATE_NAME", "kernel name %r != %r"
            % (kernel, AB2B_W4B_KERNEL))
    if require_meta:
        if raws is None:
            bad("TEMPLATE_META", "missing kernel metadata")
        else:
            got = (raws.get("abi"), raws.get("info"), raws.get("arg"))
            exp = (AB2A_ABI, AB2A_INFO, AB2A_ARG)
            if got != exp:
                bad("TEMPLATE_META", "ABI/info/arg mismatch: got %r"
                    % (got,))
    ws = [int(w) & 0xFFFFFFFFFFFFFFFF for w in words]
    if len(ws) != AB2B_W4B_WORDS:
        bad("TEMPLATE_LAYOUT", "word count %d != %d"
            % (len(ws), AB2B_W4B_WORDS))
        return

    ops = [_decode_word(w)["op"] for w in ws]
    d44 = tuple(i for i, op in enumerate(ops) if op == 0xD44)
    if d44 != AB2B_W4B_D44_POSITIONS:
        bad("TEMPLATE_BODY", "d44 positions %r != %r"
            % (d44, AB2B_W4B_D44_POSITIONS))
    d4c = tuple(i for i, op in enumerate(ops) if op == 0xD4C)
    if d4c != AB2B_W4B_D4C_POSITIONS:
        bad("TEMPLATE_BODY", "d4c markers %r != %r"
            % (d4c, AB2B_W4B_D4C_POSITIONS))
    for i in d4c:
        if _decode_word(ws[i])["b4"] != 0x06:
            bad("TEMPLATE_BODY", "d4c marker b4=%#x != 0x06 (no d4c/02 "
                "back-edge)" % _decode_word(ws[i])["b4"], i)
    if any(op == 0xD02 for op in ops):
        bad("TEMPLATE_BODY", "d02/13 count read/update must not appear")
    if any(op == 0xD54 for op in ops):
        bad("TEMPLATE_BODY", "d54 branch must not appear")
    a00 = tuple(i for i, op in enumerate(ops) if op == 0xA00)
    if a00 != AB2B_W4B_A00_POSITIONS:
        bad("TEMPLATE_BODY", "a00 positions %r != %r"
            % (a00, AB2B_W4B_A00_POSITIONS))
    a20 = tuple(i for i, op in enumerate(ops) if op == 0xA20)
    if a20 != AB2B_W4B_A20_POSITIONS:
        bad("TEMPLATE_BODY", "a20 positions %r != %r"
            % (a20, AB2B_W4B_A20_POSITIONS))
    t9 = tuple(i for i in a00 if ((ws[i] >> 12) & 0xF) == 9)
    t2 = tuple(i for i in a00 if ((ws[i] >> 12) & 0xF) == 2)
    if t9 != AB2B_W4B_T9_POSITIONS:
        bad("TEMPLATE_BODY", "T=9 a00 positions %r != %r"
            % (t9, AB2B_W4B_T9_POSITIONS))
    if t2 != AB2B_W4B_T2_POSITIONS:
        bad("TEMPLATE_BODY", "T=2 a00 positions %r != %r"
            % (t2, AB2B_W4B_T2_POSITIONS))
    d60 = tuple(i for i, op in enumerate(ops) if op == 0xD60)
    if sorted(d60) != sorted(AB2B_W4B_D60_POSITIONS):
        bad("TEMPLATE_BODY", "d60 positions %r != %r"
            % (sorted(d60), sorted(AB2B_W4B_D60_POSITIONS)))
    if len(d60) != AB2B_W4B_D60_COUNT:
        bad("TEMPLATE_BODY", "d60 count %d != %d"
            % (len(d60), AB2B_W4B_D60_COUNT))

    # f00/f10, B window 0x8000, C window/f10 and the K=2 body pinned on the
    # exact stock words, independent of the final full-tuple comparison.
    if ws[34] != 0xF00000000001B010:
        bad("TEMPLATE_BODY", "A f00 word34=%s != 0xF00000000001B010"
            % _fmt_word(ws[34]), 34)
    if ws[49] != 0xF000000000000010:
        bad("TEMPLATE_BODY", "B f00 word49=%s != 0xF000000000000010"
            % _fmt_word(ws[49]), 49)
    if ws[106] != 0xF100000000001006:
        bad("TEMPLATE_BODY", "C f10 word106=%s != 0xF100000000001006"
            % _fmt_word(ws[106]), 106)
    if ws[48] != 0xD2000F0100008000:
        bad("TEMPLATE_BODY", "B window word48=%s != 0xD2000F0100008000 "
            "(B window must be [0x8000,0x9000), C [0x4000,0x4800), "
            "A [0x0,0x800))" % _fmt_word(ws[48]), 48)
    if ws[105] != 0xD2001F0100004000:
        bad("TEMPLATE_BODY", "C window word105=%s != 0xD2001F0100004000"
            % _fmt_word(ws[105]), 105)
    if (ws[55], ws[56], ws[57]) != (
            0x70201F0200000002, 0x60200F3300001100, 0x70201F023F800000):
        bad("TEMPLATE_BODY", "ramp cfg / acc-init-1.0f words 55..57 differ")
    if (ws[58], ws[59], ws[60], ws[61], ws[62], ws[63], ws[64], ws[65]) != (
            0x70209F0200000000, 0xA000300004109000, 0x70202F0200008000,
            0x60202F1400002100, 0xA000200004102000, 0xD600040100000000,
            0x60202F0000003102, 0x60201F0100002101):
        bad("TEMPLATE_BODY", "K=2 round k=0 words 58..65 differ "
            "(movi_v(9,0) a00 T=9 movi_v(2,0x8000) B cfg a00 T=2 sync4 "
            "MUL ADD)")
    if (ws[66], ws[67], ws[68], ws[69], ws[70], ws[71], ws[72], ws[73]) != (
            0x70209F0200000004, 0xA000300004109000, 0x70202F0200008800,
            0x60202F1400002100, 0xA000200004102000, 0xD600040100000000,
            0x60202F0000003102, 0x60201F0100002101):
        bad("TEMPLATE_BODY", "K=2 round k=1 words 66..73 differ "
            "(movi_v(9,4) a00 T=9 movi_v(2,0x8800) B cfg a00 T=2 sync4 "
            "MUL ADD)")
    if (ws[74], ws[75], ws[76], ws[77], ws[78]) != (
            0x70202F0200004000, 0x60200F3100002100, 0xA200100004100000,
            0xD600070100000000, 0xD600030200000000):
        bad("TEMPLATE_BODY", "C store words 74..78 differ")
    if ws[108] != 0xD400000100000000:
        bad("TEMPLATE_BODY", "exit word108=%s != 0xD400000100000000"
            % _fmt_word(ws[108]), 108)
    for i in range(AB2B_W4B_PAD_START, AB2B_W4B_WORDS):
        if ws[i] != 0xD400000000000000:
            bad("TEMPLATE_LAYOUT", "pad word %d=%s is not NOP"
                % (i, _fmt_word(ws[i])), i)

    exp_words = _ab2b_w4b_lite_expected_words()
    if tuple(ws) != exp_words:
        diffs = [i for i, (a, b) in enumerate(zip(ws, exp_words))
                 if a != b]
        i = diffs[0]
        bad("TEMPLATE_BODY",
            "%d word(s) differ; first idx %d: got %s expected %s"
            % (len(diffs), i, _fmt_word(ws[i]), _fmt_word(exp_words[i])),
            i)


TMA_LOOP_V3A_WAIVER_REASON = (
    "tma_loop_v3a exact-SHA structural contract passed (task-105; kc-asm "
    "P-L2a v3a probe 7d922e37…; stock unaryABSFloat prefix 0..7 + count "
    "read, 2 descriptors A@slot0/C@slot2 windows 0x0/0x10000, stock unary "
    "A/C setup exact, counted loop a00 T=4 / d60 b4=1 b5l=4 low0x7000 wait / "
    "602/01 f32 add / a20 T=5 / same wait / 602/14 offset advance / fixed "
    "back-edge, post-loop SYNC7+SYNC3 + stock d4c/06 suffix, 82 logical + "
    "14 NOP pad; device NOT RUN): sync/control policy findings downgraded "
    "to waived WARN without SHA-256 enrollment")


def _tma_loop_v3a_check_kernel(kernel: str, words: Sequence[int],
                               raws: Optional[Dict[str, Any]],
                               report: Report,
                               require_meta: bool = True) -> None:
    """Exact structural check for the P-L2a v3a ProbeTmaLoopV3F32 probe."""
    ws = [int(w) & 0xFFFFFFFFFFFFFFFF for w in words]

    def bad(code: str, msg: str, idx: Optional[int] = None,
            key: Any = None) -> None:
        if idx is not None:
            msg = "word idx %d: %s" % (idx, msg)
        report.hard(code, "kernel %s: %s" % (kernel, msg), kernel=kernel,
                    key=key if key is not None else ("tma_loop_v3a", code, idx))

    if kernel != TMA_LOOP_V3A_KERNEL:
        bad("TEMPLATE_NAME",
            "tma_loop_v3a exact-SHA contract is bound to kernel %r; got %r"
            % (TMA_LOOP_V3A_KERNEL, kernel))
    if require_meta:
        if raws is None:
            bad("TEMPLATE_META", "missing kernel metadata (.k_abi/.k_info/.k_arg)")
        else:
            abi = raws.get("abi")
            info = raws.get("info")
            arg = raws.get("arg")
            if abi is None or info is None or arg is None:
                bad("TEMPLATE_META",
                    "missing .k_abi/.k_info/.k_arg (abi=%r info=%r arg=%r)"
                    % (abi is not None, info is not None, arg is not None))
            elif (abi, info, arg) != (TMA_LOOP_V3A_ABI, TMA_LOOP_V3A_INFO,
                                      TMA_LOOP_V3A_ARG):
                bad("TEMPLATE_META",
                    "tma_loop_v3a requires exact metadata abi=%s info=%s arg=%s; "
                    "got abi=%s info=%s arg=%s"
                    % (TMA_LOOP_V3A_ABI.hex(), TMA_LOOP_V3A_INFO.hex(),
                       TMA_LOOP_V3A_ARG.hex(), abi.hex(), info.hex(),
                       arg.hex()))
    n = len(ws)
    if n != TMA_LOOP_V3A_WORDS:
        bad("TEMPLATE_LAYOUT",
            "requires exactly 96 words (82 logical + 14-word NOP pad); got %d"
            % n, key=("tma_loop_v3a", "words"))
        return
    for i in range(TMA_LOOP_V3A_LOGICAL_WORDS, TMA_LOOP_V3A_WORDS):
        if ws[i] != TEMPLATE_NOP_WORD:
            bad("TEMPLATE_LAYOUT",
                "word 82..95 alignment pad must be NOP %s; got %s"
                % (_fmt_word(TEMPLATE_NOP_WORD), _fmt_word(ws[i])), i)
            break
    logical = ws[:TMA_LOOP_V3A_LOGICAL_WORDS]

    # ---- stock unaryABSFloat prefix words 0..7 + count read word 8 --------
    for i, exp in enumerate(TMA_LOOP_V3A_STOCK_PREFIX):
        if logical[i] != exp:
            bad("TEMPLATE_SKELETON",
                "prologue word 0..7 must equal stock unaryABSFloat prefix; "
                "got %s (expected %s)"
                % (_fmt_word(logical[i]), _fmt_word(exp)), i)
    if logical[8] != TMA_LOOP_V3A_COUNT_WORD:
        bad("TEMPLATE_SKELETON",
            "word 8 must be the fixed count read %s (stock early-exit d44 "
            "removed); got %s"
            % (_fmt_word(TMA_LOOP_V3A_COUNT_WORD), _fmt_word(logical[8])), 8)

    # ---- stock fixed d4c/06 body markers ---------------------------------
    for i in TMA_LOOP_V3A_MARKER_IDX:
        if logical[i] != TMA_LOOP_V3A_MARKER_WORD:
            bad("TEMPLATE_CONTROL",
                "stock d4c/06 marker must be exactly %s; got %s"
                % (_fmt_word(TMA_LOOP_V3A_MARKER_WORD),
                   _fmt_word(logical[i])), i)

    # ---- stock unary A setup (9..33) -------------------------------------
    for k, exp in enumerate(TMA_LOOP_V3A_A_SETUP):
        i = 9 + k
        if logical[i] != exp:
            code = "TEMPLATE_TMA" if k < 2 else "TEMPLATE_BODY"
            bad(code, "A setup word (2 descriptors only: A slot0 low "
                "0x0800/0x20800 reg16/reg0) must be %s; got %s"
                % (_fmt_word(exp), _fmt_word(logical[i])), i)

    # ---- fixed ramp (35..42) ---------------------------------------------
    for i, exp in TMA_LOOP_V3A_RAMP.items():
        if logical[i] != exp:
            bad("TEMPLATE_BODY",
                "fixed ramp word must be %s; got %s"
                % (_fmt_word(exp), _fmt_word(logical[i])), i)

    # ---- loop body (43..52) ----------------------------------------------
    for i, exp in TMA_LOOP_V3A_LOOP_WORDS.items():
        if logical[i] != exp:
            code = ("TEMPLATE_TMA" if i in (43, 46)
                    else "TEMPLATE_SYNC" if i in (44, 47)
                    else "TEMPLATE_BODY")
            bad(code, "loop word must be %s; got %s"
                % (_fmt_word(exp), _fmt_word(logical[i])), i)

    # ---- loop back-edge d4c/02 -> 43 -------------------------------------
    lf = _decode_word(logical[TMA_LOOP_V3A_LOOP_END])
    if (lf["op"] != 0xD4C or lf["b4"] != 0x02
            or TMA_LOOP_V3A_LOOP_END + _signed20(lf["low"])
            != TMA_LOOP_V3A_LOOP_HEAD):
        bad("TEMPLATE_CFG",
            "loop back-edge d4c/02 at idx 53 must target loop head idx 43; "
            "got %s" % _fmt_word(logical[TMA_LOOP_V3A_LOOP_END]), 53)
    else:
        if logical[TMA_LOOP_V3A_LOOP_END] != TMA_LOOP_V3A_BACK_EDGE:
            bad("TEMPLATE_BODY",
                "loop back-edge must be exactly %s (d4c/02 -> 43); got %s"
                % (_fmt_word(TMA_LOOP_V3A_BACK_EDGE),
                   _fmt_word(logical[TMA_LOOP_V3A_LOOP_END])), 53)

    # ---- post-loop SYNC7+SYNC3 (54/55) + stock d4c/06 (56) ----------------
    for i, exp, code, label in (
            (54, TEMPLATE_SYNC7_WORD, "TEMPLATE_SYNC",
             "post-loop SYNC7(1,0,0,7)"),
            (55, TEMPLATE_SYNC3_WORD, "TEMPLATE_SYNC",
             "post-loop SYNC3(2,0,0,3)"),
            (56, TMA_LOOP_V3A_MARKER_WORD, "TEMPLATE_CONTROL",
             "stock d4c/06 body marker after SYNC3")):
        if logical[i] != exp:
            bad(code, "%s must be %s; got %s"
                % (label, _fmt_word(exp), _fmt_word(logical[i])), i)

    # ---- stock unary C setup (57..80) ------------------------------------
    for k, exp in enumerate(TMA_LOOP_V3A_C_SETUP):
        i = 57 + k
        if logical[i] != exp:
            code = "TEMPLATE_TMA" if k < 2 else "TEMPLATE_BODY"
            bad(code, "C setup word (2 descriptors only: C slot2 low "
                "0x0802/0x20802 reg16/reg2) must be %s; got %s"
                % (_fmt_word(exp), _fmt_word(logical[i])), i)

    # ---- EXIT (81) --------------------------------------------------------
    if logical[81] != TMA_LOOP_V3A_EXIT_WORD:
        bad("TEMPLATE_BODY",
            "EXIT must be %s; got %s"
            % (_fmt_word(TMA_LOOP_V3A_EXIT_WORD), _fmt_word(logical[81])), 81)

    # ---- forbidden forms anywhere in the logical 82 words ----------------
    for i in range(TMA_LOOP_V3A_PREFIX_WORDS, TMA_LOOP_V3A_LOGICAL_WORDS):
        # Stock unary A/C setup windows are exact-equality checked above
        # (they legitimately contain stock d60 syncs at 14/30/32/33 and
        # 62/79, plus f00@29 and f10@78), so skip the generic scan there.
        if (9 <= i <= 33) or (57 <= i <= 80):
            continue
        w = logical[i]
        f = _decode_word(w)
        op, b4 = f["op"], f["b4"]
        if op == 0xD4C and b4 == 0x06:
            if i not in TMA_LOOP_V3A_MARKER_IDX or w != TMA_LOOP_V3A_MARKER_WORD:
                bad("TEMPLATE_CONTROL",
                    "d4c/06 fixed-segment marker is only allowed as %s at "
                    "idx 34 or 56; got %s"
                    % (_fmt_word(TMA_LOOP_V3A_MARKER_WORD), _fmt_word(w)), i)
        elif op == 0xD4C:
            if i != TMA_LOOP_V3A_LOOP_END or b4 != 0x02:
                bad("TEMPLATE_CONTROL",
                    "d4c is only allowed as d4c/02@53 (loop back-edge) and "
                    "stock d4c/06 markers @34/@56; got %s" % _fmt_word(w), i)
        elif op == 0xD44:
            bad("TEMPLATE_CONTROL",
                "d44 branches are forbidden in tma_loop_v3a (the probe has "
                "no early-exit path; count read is at word 8); got %s"
                % _fmt_word(w), i)
        elif op == 0xD54:
            bad("TEMPLATE_CONTROL",
                "d54 form is forbidden in tma_loop_v3a (%s)" % _fmt_word(w), i)
        elif op == 0xD02 and b4 == 0x06:
            bad("TEMPLATE_CONTROL",
                "d02/06 is forbidden in tma_loop_v3a (only d02/13 count step "
                "at idx 52) (%s)" % _fmt_word(w), i)
        elif op == 0xD60 and i not in (44, 47, 54, 55):
            bad("TEMPLATE_SYNC",
                "d60 sync is only allowed at loop waits idx44/47 (b4=1 "
                "b5l=4 low=0x7000) and post-loop SYNC7/SYNC3 idx54/55; got %s"
                % _fmt_word(w), i)
        elif op == 0xF00 and i != 29:
            bad("TEMPLATE_CONTROL",
                "f00 is only allowed as the stock A-setup word at idx 29; "
                "got %s" % _fmt_word(w), i)
        elif op == 0xF10 and i != 78:
            bad("TEMPLATE_CONTROL",
                "f10 is only allowed as the stock C-setup word at idx 78; "
                "got %s" % _fmt_word(w), i)
        elif op == 0xA00 and i != 43:
            bad("TEMPLATE_TMA",
                "a00 TMA load only allowed once at idx 43 (no multi-pass "
                "TMA); got %s" % _fmt_word(w), i)
        elif op == 0xA20 and i != 46:
            bad("TEMPLATE_TMA",
                "a20 TMA store only allowed once at idx 46 (no multi-pass "
                "TMA); got %s" % _fmt_word(w), i)
        elif op == 0xC00 and i not in (9, 10, 57, 58):
            bad("TEMPLATE_TMA",
                "TMA descriptor words only allowed at idx 9/10 (A) and "
                "57/58 (C); got %s" % _fmt_word(w), i)


def _tma_loop_v3a_check_elf_raws(path: str,
                                 raws: Optional[Dict[str, Any]],
                                 report: Report,
                                 kernel: Optional[str] = None,
                                 require_meta: bool = True) -> None:
    """Run the tma_loop_v3a checker over an ELF's extracted kernel raw data."""
    raws = raws or {}
    if kernel is not None:
        if kernel not in raws:
            report.hard("TEMPLATE_NAME",
                        "kernel %r not found in ELF (have: %s)"
                        % (kernel, sorted(raws)), kernel=kernel)
            return
        selected = {kernel: raws[kernel]}
    else:
        selected = raws
    if not selected:
        report.hard("TEMPLATE_LAYOUT",
                    "ELF contains no kernel text to validate")
        return
    for kn in sorted(selected):
        raw = selected[kn] or {}
        text = raw.get("text") or b""
        if len(text) % 8 != 0:
            report.hard("TEMPLATE_LAYOUT",
                        "kernel %s: text length %d is not a multiple of 8 bytes"
                        % (kn, len(text)), kernel=kn)
            continue
        count = len(text) // 8
        words = list(struct.unpack("<%dQ" % count, text)) if count else []
        _tma_loop_v3a_check_kernel(kn, words, raw, report,
                                   require_meta=require_meta)


# task-105 item3: P-G1 gemm_probe_f32 (kc-elem, notes/xmnpu-p2-gemm-probe.md;
# guard review kc-guard2, notes/xmnpu-guard.md §9.45).  Exact-SHA-bound
# single-kernel probe ELF:
#   ProbeGemmOuterF32, 96 words (86 logical + 10-word NOP pad), 2560 B.
# Device-FAILED on the approved count=1 single window 2026-12-23 08:14
# (runner rc=8, LaunchGraphAsync=0 then StreamSync=10/DeviceSync=10
# 3806.604 ms, no output; device healthy; K=2/3 never run but share this
# failed ELF).  Frozen fail-closed at 08:24; the constants, checker and plan
# hook are kept only as forensic references and are no longer accepted by
# any template-policy path.
GEMM_PROBE_CONTRACT = "gemm_probe_f32"
GEMM_PROBE_KERNEL = "ProbeGemmOuterF32"
GEMM_PROBE_SHA256 = GEMM_PROBE_ELF_SHA256
GEMM_PROBE_ABI = bytes.fromhex("1c0a00012026000018000000")
GEMM_PROBE_INFO = bytes.fromhex("000000000000000007000000")
GEMM_PROBE_ARG = bytes.fromhex("000302030403")
GEMM_PROBE_LOGICAL_WORDS = 86
GEMM_PROBE_WORDS = 96
GEMM_PROBE_PREFIX_WORDS = 9
GEMM_PROBE_COUNT_WORD = 0xD02FAF1300006004
GEMM_PROBE_MARKER_IDX = (34, 60)
GEMM_PROBE_MARKER_WORD = _tp_word(0xD4C, 0x06, 0, reg=0x0)
GEMM_PROBE_LOOP_HEAD = 45
GEMM_PROBE_LOOP_END = 55
GEMM_PROBE_EXIT_IDX = 85
GEMM_PROBE_A_HEAD = 9
GEMM_PROBE_INIT_HEAD = 35
GEMM_PROBE_POST_HEAD = 56
GEMM_PROBE_C_HEAD = 61
GEMM_PROBE_INIT_WORDS = {
    35: 0x70201F0200000002,  # movi_v(1, 2) - count arriving rows
    36: 0x60200F3300001100,  # RAMP low 0x1100
    37: 0x70204F0200000800,  # movi_v(4, 0x800) - B row base
    38: 0x60204F1400004100,  # v4 = 0x800 (B window)
    39: 0x70205F0200000000,  # movi_v(5, 0)
    40: 0x70208F0200010000,  # movi_v(8, 0x10000) - C window
    41: 0x60208F1400008100,  # v8 = 0x10000
    42: 0x70206F0200000800,  # movi_v(6, 0x800 = 2048 B stride)
    43: 0x70207F0200000004,  # movi_v(7, 4) - f32 offset step
    44: 0x70201F0200000000,  # movi_v(1, 0) - accumulators
}
GEMM_PROBE_LOOP_WORDS = {
    45: 0xA000200004104000,  # a00 T=4 reg=2 low=0x04104000 B row load
    46: 0xA000300004105000,  # a00 T=5 reg=3 low=0x04105000 A broadcast
    47: 0xD600040100007000,  # d60/01 low=0x7000 b5l=4 wait
    48: 0x60202F0000003102,  # 602/00 f32 MUL v2 = v2 * v3
    49: 0x60201F0100002101,  # 602/01 f32 ADD v1 += v2
    50: 0x60204F1400006104,  # 602/14 int v4 += v6 (0x800)
    51: 0x60205F1400007105,  # 602/14 int v5 += v7 (4)
    52: 0xD200CF0000000007,  # movi_s s12 = 7
    53: 0xD200DF0000000007,  # movi_s s13 = 7
    54: 0xD02FAF130000C004,  # d02/13 loop step low 0xc004
}
GEMM_PROBE_POST_WORDS = {
    56: 0xA200100004108000,  # a20 T=8 reg=1 low=0x04108000 C store
    57: 0xD600040100007000,  # d60/01 low=0x7000 b5l=4 wait
    58: TEMPLATE_SYNC7_WORD,  # post-loop SYNC7(1,0,0,7)
    59: TEMPLATE_SYNC3_WORD,  # post-loop SYNC3(2,0,0,3)
    60: _tp_word(0xD4C, 0x06, 0, reg=0x0),  # stock d4c/06 marker
}
GEMM_PROBE_BACK_EDGE = 0xD4CFAF02000FFFF6  # d4c/02 -> idx45 (-10)
GEMM_PROBE_EXIT_WORD = TEMPLATE_EXIT_WORD
GEMM_PROBE_PLAN_SHA256_BY_COUNT = {
    1: GEMM_PROBE_PLAN_K1_SHA256,
    2: GEMM_PROBE_PLAN_K2_SHA256,
    3: GEMM_PROBE_PLAN_K3_SHA256,
}
GEMM_PROBE_PLAN_COUNT_BY_SHA256 = {
    v: k for k, v in GEMM_PROBE_PLAN_SHA256_BY_COUNT.items()}
GEMM_PROBE_PLAN_MIN_COUNT = 1
GEMM_PROBE_PLAN_MAX_COUNT = 3
GEMM_PROBE_PLAN_A_ROWS = 4
GEMM_PROBE_PLAN_BOX = 512
GEMM_PROBE_PLAN_SHARED = 0x20000
GEMM_PROBE_PLAN_IN_BYTES = GEMM_PROBE_PLAN_BOX * GEMM_PROBE_PLAN_A_ROWS * 4
GEMM_PROBE_PLAN_OUT_BYTES = GEMM_PROBE_PLAN_BOX * 4
GEMM_PROBE_WAIVER_REASON = (
    "RETIRED FORENSIC ONLY (task-105 item3; kc-elem P-G1 probe 9b1b771b…; "
    "device FAILED 2026-12-23 08:14 count=1, rc=8/no output; K=2/3 not run "
    "but frozen with the same ELF; notes §9.45).  Kept for reference; the "
    "former exact-SHA structural waiver is no longer grantable.")


def _gemm_probe_check_kernel(kernel: str, words: Sequence[int],
                             raws: Optional[Dict[str, Any]],
                             report: Report,
                             require_meta: bool = True) -> None:
    """Exact structural check for the P-G1 ProbeGemmOuterF32 probe."""
    ws = [int(w) & 0xFFFFFFFFFFFFFFFF for w in words]

    def bad(code: str, msg: str, idx: Optional[int] = None,
            key: Any = None) -> None:
        if idx is not None:
            msg = "word idx %d: %s" % (idx, msg)
        report.hard(code, "kernel %s: %s" % (kernel, msg), kernel=kernel,
                    key=key if key is not None else ("gemm_probe_f32", code, idx))

    if kernel != GEMM_PROBE_KERNEL:
        bad("TEMPLATE_NAME",
            "gemm_probe_f32 exact-SHA contract is bound to kernel %r; got %r"
            % (GEMM_PROBE_KERNEL, kernel))
    if require_meta:
        if raws is None:
            bad("TEMPLATE_META", "missing kernel metadata (.k_abi/.k_info/.k_arg)")
        else:
            abi = raws.get("abi")
            info = raws.get("info")
            arg = raws.get("arg")
            if abi is None or info is None or arg is None:
                bad("TEMPLATE_META",
                    "missing .k_abi/.k_info/.k_arg (abi=%r info=%r arg=%r)"
                    % (abi is not None, info is not None, arg is not None))
            elif (abi, info, arg) != (GEMM_PROBE_ABI, GEMM_PROBE_INFO,
                                      GEMM_PROBE_ARG):
                bad("TEMPLATE_META",
                    "gemm_probe_f32 requires exact metadata abi=%s info=%s "
                    "arg=%s; got abi=%s info=%s arg=%s"
                    % (GEMM_PROBE_ABI.hex(), GEMM_PROBE_INFO.hex(),
                       GEMM_PROBE_ARG.hex(), abi.hex(), info.hex(),
                       arg.hex()))
    n = len(ws)
    if n != GEMM_PROBE_WORDS:
        bad("TEMPLATE_LAYOUT",
            "requires exactly 96 words (86 logical + 10-word NOP pad); got %d"
            % n, key=("gemm_probe_f32", "words"))
        return
    for i in range(GEMM_PROBE_LOGICAL_WORDS, GEMM_PROBE_WORDS):
        if ws[i] != TEMPLATE_NOP_WORD:
            bad("TEMPLATE_LAYOUT",
                "word 86..95 alignment pad must be NOP %s; got %s"
                % (_fmt_word(TEMPLATE_NOP_WORD), _fmt_word(ws[i])), i)
            break
    logical = ws[:GEMM_PROBE_LOGICAL_WORDS]

    # ---- stock unaryABSFloat prefix words 0..7 + count read word 8 --------
    for i, exp in enumerate(TMA_LOOP_V3A_STOCK_PREFIX):
        if logical[i] != exp:
            bad("TEMPLATE_SKELETON",
                "prologue word 0..7 must equal stock unaryABSFloat prefix; "
                "got %s (expected %s)"
                % (_fmt_word(logical[i]), _fmt_word(exp)), i)
    if logical[8] != GEMM_PROBE_COUNT_WORD:
        bad("TEMPLATE_SKELETON",
            "word 8 must be the fixed count read %s (stock early-exit d44 "
            "removed, s10 untouched); got %s"
            % (_fmt_word(GEMM_PROBE_COUNT_WORD), _fmt_word(logical[8])), 8)

    # ---- stock fixed d4c/06 body markers ---------------------------------
    for i in GEMM_PROBE_MARKER_IDX:
        if logical[i] != GEMM_PROBE_MARKER_WORD:
            bad("TEMPLATE_CONTROL",
                "stock d4c/06 marker must be exactly %s; got %s"
                % (_fmt_word(GEMM_PROBE_MARKER_WORD),
                   _fmt_word(logical[i])), i)

    # ---- stock unary A setup (9..33) -------------------------------------
    for k, exp in enumerate(TMA_LOOP_V3A_A_SETUP):
        i = GEMM_PROBE_A_HEAD + k
        if logical[i] != exp:
            code = "TEMPLATE_TMA" if k < 2 else "TEMPLATE_BODY"
            bad(code, "A setup word (2 descriptors only: A slot0 low "
                "0x0800/0x20800 reg16/reg0) must be %s; got %s"
                % (_fmt_word(exp), _fmt_word(logical[i])), i)

    # ---- fixed init (35..44) ---------------------------------------------
    for i, exp in GEMM_PROBE_INIT_WORDS.items():
        if logical[i] != exp:
            bad("TEMPLATE_BODY",
                "fixed init word must be %s; got %s"
                % (_fmt_word(exp), _fmt_word(logical[i])), i)

    # ---- loop body (45..54) + back-edge (55) ------------------------------
    for i, exp in GEMM_PROBE_LOOP_WORDS.items():
        if logical[i] != exp:
            code = ("TEMPLATE_TMA" if i in (45, 46)
                    else "TEMPLATE_SYNC" if i == 47
                    else "TEMPLATE_BODY")
            bad(code, "loop word must be %s; got %s"
                % (_fmt_word(exp), _fmt_word(logical[i])), i)
    lf = _decode_word(logical[GEMM_PROBE_LOOP_END])
    if (lf["op"] != 0xD4C or lf["b4"] != 0x02
            or GEMM_PROBE_LOOP_END + _signed20(lf["low"])
            != GEMM_PROBE_LOOP_HEAD):
        bad("TEMPLATE_CFG",
            "loop back-edge d4c/02 at idx 55 must target loop head idx 45; "
            "got %s" % _fmt_word(logical[GEMM_PROBE_LOOP_END]),
            GEMM_PROBE_LOOP_END)
    elif logical[GEMM_PROBE_LOOP_END] != GEMM_PROBE_BACK_EDGE:
        bad("TEMPLATE_BODY",
            "loop back-edge must be exactly %s (d4c/02 -> 45); got %s"
            % (_fmt_word(GEMM_PROBE_BACK_EDGE),
               _fmt_word(logical[GEMM_PROBE_LOOP_END])),
            GEMM_PROBE_LOOP_END)

    # ---- post-loop a20/wait/SYNC7/SYNC3/marker (56..60) --------------------
    for i, exp in GEMM_PROBE_POST_WORDS.items():
        if logical[i] != exp:
            if i in (58, 59):
                code, label = "TEMPLATE_SYNC", (
                    "post-loop SYNC7(1,0,0,7)" if i == 58
                    else "post-loop SYNC3(2,0,0,3)")
            elif i == 60:
                code, label = "TEMPLATE_CONTROL", (
                    "stock d4c/06 body marker after SYNC3")
            elif i == 56:
                code, label = "TEMPLATE_TMA", (
                    "fixed post-loop a20 store T=8 reg=1 low=0x04108000")
            elif i == 57:
                code, label = "TEMPLATE_SYNC", (
                    "post-loop d60/01 low=0x7000 b5l=4 wait")
            else:
                code, label = "TEMPLATE_BODY", "fixed post-loop word"
            bad(code, "%s must be %s; got %s"
                % (label, _fmt_word(exp), _fmt_word(logical[i])), i)

    # ---- stock unary C setup (61..84) ------------------------------------
    for k, exp in enumerate(TMA_LOOP_V3A_C_SETUP):
        i = GEMM_PROBE_C_HEAD + k
        if logical[i] != exp:
            code = "TEMPLATE_TMA" if k < 2 else "TEMPLATE_BODY"
            bad(code, "C setup word (2 descriptors only: C slot2 low "
                "0x0802/0x20802 reg16/reg2) must be %s; got %s"
                % (_fmt_word(exp), _fmt_word(logical[i])), i)

    # ---- EXIT (85) --------------------------------------------------------
    if logical[GEMM_PROBE_EXIT_IDX] != GEMM_PROBE_EXIT_WORD:
        bad("TEMPLATE_BODY",
            "EXIT must be %s; got %s"
            % (_fmt_word(GEMM_PROBE_EXIT_WORD),
               _fmt_word(logical[GEMM_PROBE_EXIT_IDX])),
            GEMM_PROBE_EXIT_IDX)

    # ---- forbidden forms anywhere in the logical 86 words ----------------
    for i in range(GEMM_PROBE_PREFIX_WORDS, GEMM_PROBE_LOGICAL_WORDS):
        # Stock unary A/C setup windows are exact-equality checked above
        # (they legitimately contain stock d60 syncs and f00/f10), so skip
        # the generic scan there.
        if (9 <= i <= 33) or (61 <= i <= 84):
            continue
        w = logical[i]
        f = _decode_word(w)
        op, b4 = f["op"], f["b4"]
        if op == 0xD4C and b4 == 0x06:
            if i not in GEMM_PROBE_MARKER_IDX or w != GEMM_PROBE_MARKER_WORD:
                bad("TEMPLATE_CONTROL",
                    "d4c/06 fixed-segment marker is only allowed as %s at "
                    "idx 34 or 60; got %s"
                    % (_fmt_word(GEMM_PROBE_MARKER_WORD), _fmt_word(w)), i)
        elif op == 0xD4C:
            if i != GEMM_PROBE_LOOP_END or b4 != 0x02:
                bad("TEMPLATE_CONTROL",
                    "d4c is only allowed as d4c/02@55 (loop back-edge) and "
                    "stock d4c/06 markers @34/@60; got %s"
                    % _fmt_word(w), i)
        elif op == 0xD44:
            bad("TEMPLATE_CONTROL",
                "d44 branches are forbidden in gemm_probe_f32 (the probe has "
                "no early-exit path; count read is at word 8); got %s"
                % _fmt_word(w), i)
        elif op == 0xD54:
            bad("TEMPLATE_CONTROL",
                "d54 form is forbidden in gemm_probe_f32 (%s)"
                % _fmt_word(w), i)
        elif op == 0xD02 and b4 == 0x06:
            bad("TEMPLATE_CONTROL",
                "d02/06 is forbidden in gemm_probe_f32 (only d02/13 count step "
                "at idx 54) (%s)" % _fmt_word(w), i)
        elif op == 0xD60 and i not in (47, 57, 58, 59):
            bad("TEMPLATE_SYNC",
                "d60 sync is only allowed at loop/post waits idx47/57 (b4=1 "
                "b5l=4 low=0x7000) and post-loop SYNC7/SYNC3 idx58/59; got %s"
                % _fmt_word(w), i)
        elif op == 0xF00 and i != 29:
            bad("TEMPLATE_CONTROL",
                "f00 is only allowed as the stock A-setup word at idx 29; "
                "got %s" % _fmt_word(w), i)
        elif op == 0xF10 and i != 82:
            bad("TEMPLATE_CONTROL",
                "f10 is only allowed as the stock C-setup word at idx 82; "
                "got %s" % _fmt_word(w), i)
        elif op == 0xA00 and i not in (45, 46):
            bad("TEMPLATE_TMA",
                "a00 TMA load only allowed at gemm init idx45/46 (no "
                "multi-pass/extra TMA); got %s" % _fmt_word(w), i)
        elif op == 0xA20 and i != 56:
            bad("TEMPLATE_TMA",
                "a20 TMA store only allowed once at idx 56 (no multi-pass "
                "TMA); got %s" % _fmt_word(w), i)
        elif op == 0xC00 and i not in (9, 10, 61, 62):
            bad("TEMPLATE_TMA",
                "TMA descriptor words only allowed at idx 9/10 (A slot0) and "
                "61/62 (C slot2); got %s" % _fmt_word(w), i)


def _gemm_probe_check_elf_raws(path: str,
                               raws: Optional[Dict[str, Any]],
                               report: Report,
                               kernel: Optional[str] = None,
                               require_meta: bool = True) -> None:
    """Run the gemm_probe_f32 checker over an ELF's extracted kernel raw data."""
    raws = raws or {}
    if kernel is not None:
        if kernel not in raws:
            report.hard("TEMPLATE_NAME",
                        "kernel %r not found in ELF (have: %s)"
                        % (kernel, sorted(raws)), kernel=kernel)
            return
        selected = {kernel: raws[kernel]}
    else:
        selected = raws
    if not selected:
        report.hard("TEMPLATE_LAYOUT",
                    "ELF contains no kernel text to validate")
        return
    for kn in sorted(selected):
        raw = selected[kn] or {}
        text = raw.get("text") or b""
        if len(text) % 8 != 0:
            report.hard("TEMPLATE_LAYOUT",
                        "kernel %s: text length %d is not a multiple of 8 bytes"
                        % (kn, len(text)), kernel=kn)
            continue
        count = len(text) // 8
        words = list(struct.unpack("<%dQ" % count, text)) if count else []
        _gemm_probe_check_kernel(kn, words, raw, report,
                                 require_meta=require_meta)


def validate_template_policy_elf(path: str, strict: bool = True,
                                 waiver: bool = True,
                                 contract: Optional[str] = None,
                                 kernel: Optional[str] = None) -> Report:
    """Alias for the opt-in structural policy over an ELF.

    Accepts ``tileir_pointwise_v1`` and the exact-SHA-bound f32 rowparam
    extension ``tileir_pointwise_v1_rowparam``.  The retired
    ``multi_tma_pass_v1/v2``, ``tma_loop_v1``, ``tma_loop_v2a``,
    ``tma_loop_v3a`` and ``gemm_probe_f32`` contracts are rejected as
    TEMPLATE_CONTRACT_UNKNOWN (their ELF/plan digests are hard
    device-failure rejections anyway; notes §9.30/§9.31/§9.36/§9.38/§9.44/
    §9.45).
    """
    if contract not in (None, "tileir_pointwise_v1",
                        TILEIR_V1_ROWPARAM_CONTRACT):
        rep = Report(path, "template", strict)
        rep.hard("TEMPLATE_CONTRACT_UNKNOWN",
                 "unknown template-policy contract %r (known: "
                 "tileir_pointwise_v1, tileir_pointwise_v1_rowparam; "
                 "multi_tma_pass_v1/v2, tma_loop_v1, tma_loop_v2a, "
                 "tma_loop_v3a and gemm_probe_f32 retired after device FAIL)"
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
    if contract is not None and os.path.isfile(path):
        # Explicit contract must also hold structurally; a kernel may match
        # the other contract's skeleton during auto dispatch, so re-run the
        # requested checker and append only new findings.
        raws = _extract_kernel_raws(os.path.abspath(path))
        seen = {(f.code, f.kernel, f.severity) for f in rep.findings}
        for kn in sorted(raws):
            raw = raws[kn] or {}
            text = raw.get("text") or b""
            if len(text) % 8:
                continue
            count = len(text) // 8
            words = list(struct.unpack("<%dQ" % count, text)) if count else []
            tmp = Report(path, "template", strict)
            _tileir_v1_check_kernel(
                kn, words, raw, tmp, require_meta=True,
                rowparam=(contract == TILEIR_V1_ROWPARAM_CONTRACT))
            for f in tmp.findings:
                sig = (f.code, f.kernel, f.severity)
                if sig not in seen:
                    rep.findings.append(f)
                    seen.add(sig)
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
    elif contract == TILEIR_V1_ROWPARAM_CONTRACT:
        _tileir_v1_check_kernel(kernel, words,
                                raws if require_meta else None,
                                report, require_meta=require_meta,
                                rowparam=True)
    elif contract == TMA_LOOP_V2A_CONTRACT:
        _tma_loop_v2a_check_kernel(kernel, words,
                                   raws if require_meta else None,
                                   report, require_meta=require_meta)
    elif contract == S1I_CONTRACT:
        _tp_check_gemm_s1i(kernel, words,
                           raws if require_meta else None,
                           report, require_meta=require_meta)
    elif contract == AB0_CONTRACT:
        _tp_check_gemm_ab0(kernel, words,
                           raws if require_meta else None,
                           report, require_meta=require_meta)
    elif contract == AB1A_CONTRACT:
        _tp_check_gemm_ab1a(kernel, words,
                            raws if require_meta else None,
                            report, require_meta=require_meta)
    elif contract == AB1B_CONTRACT:
        _tp_check_gemm_ab1b(kernel, words,
                            raws if require_meta else None,
                            report, require_meta=require_meta)
    elif contract == AB2A_CONTRACT:
        _tp_check_gemm_ab2a(kernel, words,
                            raws if require_meta else None,
                            report, require_meta=require_meta)
    elif contract == AB2B_B8_CONTRACT:
        _tp_check_gemm_ab2b_b8(kernel, words,
                               raws if require_meta else None,
                               report, require_meta=require_meta)
    elif contract == AB2B_M8N_CONTRACT:
        _tp_check_gemm_ab2b_m8n(kernel, words,
                                raws if require_meta else None,
                                report, require_meta=require_meta)
    elif contract == AB2B_W2_CONTRACT:
        _tp_check_gemm_ab2b_w2(kernel, words,
                               raws if require_meta else None,
                               report, require_meta=require_meta)
    elif contract == AB2B_W3_CONTRACT:
        # P2-AB2b-W3 reuses the exact W2 ELF byte-for-byte; the W3
        # template contract is an alias for the same kernel vocabulary.
        _tp_check_gemm_ab2b_w2(kernel, words,
                               raws if require_meta else None,
                               report, require_meta=require_meta)
    elif contract == AB2B_W4A_CONTRACT:
        # P2-AB2b-W4a reuses the exact W2 ELF byte-for-byte; the W4a
        # template contract is an alias for the same kernel vocabulary
        # (only the plan's dispatch=8 and marker/plan SHA differ).
        _tp_check_gemm_ab2b_w2(kernel, words,
                               raws if require_meta else None,
                               report, require_meta=require_meta)
    elif contract == AB2B_P0B_CONTRACT:
        # P2-AB2b-P0B reuses the exact B8 ELF byte-for-byte; the P0-B
        # template contract is an alias for the same kernel vocabulary
        # (only the plan's C TMA box rows=2 and marker/plan SHA differ).
        _tp_check_gemm_ab2b_b8(kernel, words,
                               raws if require_meta else None,
                               report, require_meta=require_meta)
    elif contract == AB2B_W4B_CONTRACT:
        # P2-AB2b-W4bLite: new independent K=2 ELF (own template contract).
        _tp_check_gemm_ab2b_w4b_lite(kernel, words,
                                     raws if require_meta else None,
                                     report, require_meta=require_meta)
    elif contract in AB2B_P0A_CONTRACTS.values():
        # P2-AB2b-P0A V1/V3/V2: exact B8 ELF with one f00/f10 word changed
        # per variant; each variant has its own ELF SHA and contract.
        _variant = next(v for v, c in AB2B_P0A_CONTRACTS.items()
                        if c == contract)
        _tp_check_gemm_ab2b_p0a(kernel, words,
                                raws if require_meta else None,
                                report, _variant,
                                require_meta=require_meta)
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
    if contract is None and os.path.isfile(path):
        # Resolve registry contracts that have structural policies before the
        # dispatch below, so waiver=False still benefits from the policy
        # downgrade just like an explicit contract argument.
        reg_contract = TEMPLATE_ELF_CONTRACTS.get(_sha256_file(path) or "")
        if reg_contract in ("tileir_pointwise_v1",
                            TILEIR_V1_ROWPARAM_CONTRACT):
            contract = reg_contract
    if contract in ("tileir_pointwise_v1", TILEIR_V1_ROWPARAM_CONTRACT):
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
            seen = {(f.code, f.kernel, f.severity) for f in base.findings}
            for kn in sorted(selected):
                text = (selected[kn] or {}).get("text") or b""
                if len(text) % 8:
                    continue  # policy/base layout already report the length
                count = len(text) // 8
                words = list(struct.unpack("<%dQ" % count, text)) if count else []
                if contract in ("tileir_pointwise_v1",
                                TILEIR_V1_ROWPARAM_CONTRACT):
                    if not _tileir_v1_candidate_words(words):
                        base.hard(
                            "TEMPLATE_SKELETON",
                            "kernel %s: not a TileIR v1 pointwise skeleton "
                            "(need stock 55-word prefix at presave 0/7/9 and "
                            "movi_v(1,0)+RAMP body head)" % kn, kernel=kn)
                # Re-run the requested contract to reject a kernel that
                # auto-selected the other contract; append new findings only.
                tmp = Report(path, "template", strict)
                _tp_run_contract(contract, kn, words, selected[kn], tmp,
                                 require_meta=True)
                for f in tmp.findings:
                    sig = (f.code, f.kernel, f.severity)
                    if sig not in seen:
                        base.findings.append(f)
                        seen.add(sig)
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


def _pl1_plan_node_check(nd: PlanNode,
                         parsed: Sequence[Optional[PlanArg]],
                         bufs: Dict[str, int],
                         report: Report) -> None:
    """Task-75 P-L1 ProbePackRowF32 probe plan/TMA/launch contract (RETIRED).

    Not called from validate_plan any more: v2 was run on 2026-12-22 08:32
    and FAILED (out sha e5c991de…47e, identical to v1).  Both PL1 ELF digests
    and both plan digests are hard, non-waivable rejections, so this
    fixed-ELF contract is kept only as a forensic reference for tests.
    The probe reads two 512-wide f32 rows (in-place, box 512), and the
    two-pass kernel body assumes the three identical TMA descriptors plus
    block=512 / dispatch=2 / traversal=0 / shared=0x20000.  Every violation
    is hard.
    """
    def fail(code: str, msg: str, key: str) -> None:
        report.hard(
            code,
            "node %s: P-L1 fixed-ELF plan contract: %s" % (nd.id, msg),
            line=nd.line, kernel=nd.kernel, key=(key, nd.id))

    if len(nd.args) != 6:
        fail("PLAN_PL1_ARGS",
             "kernel %s expects exactly 6 args (3 TMA + 3 u32), got %d"
             % (nd.kernel, len(nd.args)), "args")

    tma_problems: List[str] = []
    tma_names: List[str] = []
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
        if p1 != [PL1_WIDTH, PL1_ROWS, 1]:
            tma_problems.append("arg[%d] P1=%r != [512,2,1]" % (i, p1))
        if p2 != [PL1_WIDTH, PL1_ROWS, 1, 1]:
            tma_problems.append("arg[%d] P2=%r != [512,2,1,1]" % (i, p2))
        if p3 != [PL1_WIDTH, 1, 1, 1]:
            tma_problems.append("arg[%d] P3=%r != [512,1,1,1]" % (i, p3))
        if pa.name:
            tma_names.append(pa.name)
        else:
            tma_problems.append("arg[%d] TMA buffer name missing" % i)
    if tma_names and len(set(tma_names)) != 1:
        tma_problems.append("TMA descriptors must share one buffer, got %r"
                            % (sorted(set(tma_names)),))
    if tma_problems:
        fail("PLAN_PL1_TMA", "; ".join(tma_problems), "tma")

    if len(set(tma_names)) == 1:
        name = tma_names[0]
        need = PL1_WIDTH * PL1_ROWS * 4
        if name not in bufs:
            fail("PLAN_PL1_BUFFER",
                 "buffer %r is not declared (required %d bytes = 512*2*4)"
                 % (name, need), "buffer")
        elif bufs[name] < need:
            fail("PLAN_PL1_BUFFER",
                 "buffer %r size=%d < required %d (=512*2*4)"
                 % (name, bufs[name], need), "buffer")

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
        fail("PLAN_PL1_ARGS", "; ".join(arg_problems), "args_u32")

    launch_problems: List[str] = []
    if nd.block != (PL1_WIDTH, 1, 1):
        launch_problems.append("block=%s != [512,1,1]"
                               % (list(nd.block),))
    if nd.dispatch != (PL1_ROWS, 1, 1):
        launch_problems.append("dispatch=%s != [2,1,1]"
                               % (list(nd.dispatch),))
    if nd.traversal != 0:
        launch_problems.append("traversal=%d != 0" % nd.traversal)
    if nd.shared != PL1_SHARED:
        launch_problems.append("shared=%#x != %#x"
                               % (nd.shared, PL1_SHARED))
    if launch_problems:
        fail("PLAN_PL1_LAUNCH", "; ".join(launch_problems), "launch")


TMA_LOOP_V1_PLAN_MAX_COUNT = 4
TMA_LOOP_V1_BOX = 512
TMA_LOOP_V1_SHARED = 0x20000

# task-93 P-L2a v2a probe (kc-asm; guard review kc-guard2): generator
# simulates counts 1..8; the 4096 B buffers still bound the concrete probe
# to count<=2 through the buffer-size check below.
TMA_LOOP_V2A_PLAN_MAX_COUNT = 8
TMA_LOOP_V2A_PLAN_BOX = 512
TMA_LOOP_V2A_PLAN_SHARED = 0x20000

# task-105 P-L2a v3a probe: the generator emits a fixed count=2 probe
# (4096 B a/c buffers, 2 rows); every TMA descriptor and the u64 arg must
# encode exactly 2 rows and the plan digest is pinned to the reviewed file.
TMA_LOOP_V3A_PLAN_COUNT = 2
TMA_LOOP_V3A_PLAN_BOX = 512
TMA_LOOP_V3A_PLAN_SHARED = 0x20000


def _tma_loop_plan_node_check(nd: PlanNode,
                              parsed: Sequence[Optional[PlanArg]],
                              bufs: Dict[str, int],
                              report: Report) -> None:
    """Fixed-ELF plan contract for the P-L2a tma_loop_v1 probe (task-92).

    Exactly 3 args: TMA A (gid0) + TMA C (gid1) + u64 count.  Each TMA uses
    f32 fmt=3, p1=[512,count,1], p2=[512,count,1,1], p3=[512,1,1,1] so the
    box is exactly 512 (<=512) and count<=4; the u64 count must match the
    TMA row counts and fit arg slot4 (.k_arg 8-byte slots 0/2/4).  Buffers
    a/c must be declared, distinct, and >= count*512*4 bytes.  Launch is
    fixed: block=[512,1,1], dispatch/grid=[1,1,1], traversal=0,
    shared=0x20000.  Violations are hard (PLAN_TMA_LOOP_* are non-waivable).
    """
    def fail(code: str, msg: str, key: str) -> None:
        report.hard(
            code,
            "node %s: tma_loop_v1 plan contract: %s" % (nd.id, msg),
            line=nd.line, kernel=nd.kernel, key=(key, nd.id))

    if len(nd.args) != 3:
        fail("PLAN_TMA_LOOP_ARGS",
             "kernel %s expects exactly 3 args (2 TMA descriptors + 1 u64 "
             "count), got %d" % (nd.kernel, len(nd.args)), "args")

    tma_problems: List[str] = []
    names: List[str] = []
    counts: List[int] = []
    if len(parsed) < 3:
        tma_problems.append("fewer than 3 parsed args")
    for i in (0, 1):
        pa = parsed[i] if i < len(parsed) else None
        if pa is None:
            tma_problems.append("arg[%d] failed to parse" % i)
            continue
        if pa.kind != 6 or not pa.tma:
            tma_problems.append("arg[%d] %r is not a TMA descriptor (kind=6)"
                                % (i, pa.spec))
            names.append(pa.name if pa.kind == 6 else "")
            continue
        tm = pa.tma
        names.append(pa.name)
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
        if p3 != [TMA_LOOP_V1_BOX, 1, 1, 1]:
            tma_problems.append("arg[%d] P3=%r != [512,1,1,1]" % (i, p3))
        if p1[0] != TMA_LOOP_V1_BOX or p1[2] != 1:
            tma_problems.append("arg[%d] P1=%r != [512,count,1]" % (i, p1))
        if p2[0] != TMA_LOOP_V1_BOX or p2[2] != 1 or p2[3] != 1:
            tma_problems.append("arg[%d] P2=%r != [512,count,1,1]"
                                % (i, p2))
        if p1[1] != p2[1]:
            tma_problems.append("arg[%d] P1 rows=%d != P2 rows=%d"
                                % (i, p1[1], p2[1]))
        if p1[1] < 1 or p1[1] > TMA_LOOP_V1_PLAN_MAX_COUNT:
            tma_problems.append("arg[%d] count/rows=%d outside 1..%d "
                                "(box=512 rows)"
                                % (i, p1[1], TMA_LOOP_V1_PLAN_MAX_COUNT))
        counts.append(p1[1])
        # p1/p2 box is already fixed to 512; guard against any other box
        # encoding (e.g. p1[0]>512) is covered by the equality above.
    if tma_problems:
        fail("PLAN_TMA_LOOP_TMA", "; ".join(tma_problems), "tma")

    count_problems: List[str] = []
    u64_count: Optional[int] = None
    pa2 = parsed[2] if len(parsed) >= 3 else None
    if pa2 is None:
        count_problems.append("arg[2] missing")
    elif pa2.kind != 2 or pa2.ptype != 0 or pa2.size != 8:
        count_problems.append("arg[2] %r is not a u64 scalar "
                              "(kind=u64,size=8,ptype=0)" % (pa2.spec,))
    else:
        parts = pa2.spec.split(":")
        v = _parse_u64_cpp(parts[1]) if len(parts) >= 2 else None
        if v is None:
            count_problems.append("arg[2] %r has invalid u64 value"
                                  % (pa2.spec,))
        else:
            u64_count = v
            if v < 1 or v > TMA_LOOP_V1_PLAN_MAX_COUNT:
                count_problems.append("arg[2] count=%d outside 1..%d"
                                      % (v, TMA_LOOP_V1_PLAN_MAX_COUNT))
    if u64_count is not None and counts and any(c != u64_count for c in counts):
        count_problems.append("arg[2] count=%d != TMA row count(s) %r"
                              % (u64_count, counts))
    if count_problems:
        fail("PLAN_TMA_LOOP_COUNT", "; ".join(count_problems), "count")

    buf_problems: List[str] = []
    if (len(names) == 2 and names[0] and names[1]
            and names[0] == names[1]):
        buf_problems.append("arg[0] buffer %r == arg[1] buffer %r "
                            "(A and C must be distinct buffers)"
                            % (names[0], names[1]))
    count = u64_count if u64_count is not None else (
        counts[0] if counts else None)
    for i, name in enumerate(names):
        if not name:
            continue
        if name not in bufs:
            buf_problems.append("arg[%d] buffer %r is not declared"
                                % (i, name))
        elif count is not None and bufs[name] < count * TMA_LOOP_V1_BOX * 4:
            buf_problems.append("buffer %r size=%d < required %d "
                                "(=%d*512*4)"
                                % (name, bufs[name], count * 512 * 4, count))
    if buf_problems:
        fail("PLAN_TMA_LOOP_BUFFER", "; ".join(buf_problems), "buffer")

    launch_problems: List[str] = []
    if nd.block != (TMA_LOOP_V1_BOX, 1, 1):
        launch_problems.append("block=%s != [512,1,1]"
                               % (list(nd.block),))
    if nd.dispatch != (1, 1, 1):
        launch_problems.append("dispatch=%s != [1,1,1]"
                               % (list(nd.dispatch),))
    if nd.grid != (1, 1, 1):
        launch_problems.append("grid=%s != [1,1,1] (single launch)"
                               % (list(nd.grid),))
    if nd.traversal != 0:
        launch_problems.append("traversal=%d != 0" % nd.traversal)
    if nd.shared != TMA_LOOP_V1_SHARED:
        launch_problems.append("shared=%#x != %#x"
                               % (nd.shared, TMA_LOOP_V1_SHARED))
    if launch_problems:
        fail("PLAN_TMA_LOOP_LAUNCH", "; ".join(launch_problems), "launch")


def _tma_loop_v2a_plan_node_check(nd: PlanNode,
                                  parsed: Sequence[Optional[PlanArg]],
                                  bufs: Dict[str, int],
                                  report: Report) -> None:
    """Fixed-ELF plan contract for the P-L2a tma_loop_v2a probe (task-93).

    Exactly 3 args: TMA A (gid0) + TMA C (gid1) + u64 count.  Each TMA uses
    f32 fmt=3, p1=[512,count,1], p2=[512,count,1,1], p3=[512,count,1,1]
    (stock unary ``512xR`` convention: P3 box height = count rows; kc-asm
    2026-12-22 15:41 fix; old P3=[512,1,1,1] plan 3cc7c0dd… is withdrawn), so
    the box is 512 x count (count<=8) and the u64 count must match the
    TMA row counts and fit arg slot4 (.k_arg 8-byte slots 0/2/4).  Buffers
    a/c must be declared, distinct, and >= count*512*4 bytes (2 rows for
    the 4096 B probe buffers).  Launch is fixed: block=[512,1,1],
    dispatch/grid=[1,1,1], traversal=0, shared=0x20000.  Violations are hard
    (PLAN_TMA_LOOP_V2A_* are non-waivable).
    """
    def fail(code: str, msg: str, key: str) -> None:
        report.hard(
            code,
            "node %s: tma_loop_v2a plan contract: %s" % (nd.id, msg),
            line=nd.line, kernel=nd.kernel, key=(key, nd.id))

    if len(nd.args) != 3:
        fail("PLAN_TMA_LOOP_V2A_ARGS",
             "kernel %s expects exactly 3 args (2 TMA descriptors + 1 u64 "
             "count), got %d" % (nd.kernel, len(nd.args)), "args")

    tma_problems: List[str] = []
    names: List[str] = []
    counts: List[int] = []
    if len(parsed) < 3:
        tma_problems.append("fewer than 3 parsed args")
    for i in (0, 1):
        pa = parsed[i] if i < len(parsed) else None
        if pa is None:
            tma_problems.append("arg[%d] failed to parse" % i)
            continue
        if pa.kind != 6 or not pa.tma:
            tma_problems.append("arg[%d] %r is not a TMA descriptor (kind=6)"
                                % (i, pa.spec))
            names.append(pa.name if pa.kind == 6 else "")
            continue
        tm = pa.tma
        names.append(pa.name)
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
        if p1[0] != TMA_LOOP_V2A_PLAN_BOX or p1[2] != 1:
            tma_problems.append("arg[%d] P1=%r != [512,count,1]" % (i, p1))
        if p2[0] != TMA_LOOP_V2A_PLAN_BOX or p2[2] != 1 or p2[3] != 1:
            tma_problems.append("arg[%d] P2=%r != [512,count,1,1]"
                                % (i, p2))
        if p1[1] != p2[1]:
            tma_problems.append("arg[%d] P1 rows=%d != P2 rows=%d"
                                % (i, p1[1], p2[1]))
        if p3 != [TMA_LOOP_V2A_PLAN_BOX, p1[1], 1, 1]:
            tma_problems.append(
                "arg[%d] P3=%r != [512,%d,1,1] (box height must equal "
                "count rows; old P3=[512,1,1,1] is withdrawn)"
                % (i, p3, p1[1]))
        if p1[1] < 1 or p1[1] > TMA_LOOP_V2A_PLAN_MAX_COUNT:
            tma_problems.append("arg[%d] count/rows=%d outside 1..%d "
                                "(box=512 rows)"
                                % (i, p1[1], TMA_LOOP_V2A_PLAN_MAX_COUNT))
        counts.append(p1[1])
        # p1/p2 box is already fixed to 512; guard against any other box
        # encoding (e.g. p1[0]>512) is covered by the equality above.
    if tma_problems:
        fail("PLAN_TMA_LOOP_V2A_TMA", "; ".join(tma_problems), "tma")

    count_problems: List[str] = []
    u64_count: Optional[int] = None
    pa2 = parsed[2] if len(parsed) >= 3 else None
    if pa2 is None:
        count_problems.append("arg[2] missing")
    elif pa2.kind != 2 or pa2.ptype != 0 or pa2.size != 8:
        count_problems.append("arg[2] %r is not a u64 scalar "
                              "(kind=u64,size=8,ptype=0)" % (pa2.spec,))
    else:
        parts = pa2.spec.split(":")
        v = _parse_u64_cpp(parts[1]) if len(parts) >= 2 else None
        if v is None:
            count_problems.append("arg[2] %r has invalid u64 value"
                                  % (pa2.spec,))
        else:
            u64_count = v
            if v < 1 or v > TMA_LOOP_V2A_PLAN_MAX_COUNT:
                count_problems.append("arg[2] count=%d outside 1..%d"
                                      % (v, TMA_LOOP_V2A_PLAN_MAX_COUNT))
    if u64_count is not None and counts and any(c != u64_count for c in counts):
        count_problems.append("arg[2] count=%d != TMA row count(s) %r"
                              % (u64_count, counts))
    if count_problems:
        fail("PLAN_TMA_LOOP_V2A_COUNT", "; ".join(count_problems), "count")

    buf_problems: List[str] = []
    if (len(names) == 2 and names[0] and names[1]
            and names[0] == names[1]):
        buf_problems.append("arg[0] buffer %r == arg[1] buffer %r "
                            "(A and C must be distinct buffers)"
                            % (names[0], names[1]))
    count = u64_count if u64_count is not None else (
        counts[0] if counts else None)
    for i, name in enumerate(names):
        if not name:
            continue
        if name not in bufs:
            buf_problems.append("arg[%d] buffer %r is not declared"
                                % (i, name))
        elif count is not None and bufs[name] < count * TMA_LOOP_V2A_PLAN_BOX * 4:
            buf_problems.append("buffer %r size=%d < required %d "
                                "(=%d*512*4)"
                                % (name, bufs[name], count * 512 * 4, count))
    if buf_problems:
        fail("PLAN_TMA_LOOP_V2A_BUFFER", "; ".join(buf_problems), "buffer")

    launch_problems: List[str] = []
    if nd.block != (TMA_LOOP_V2A_PLAN_BOX, 1, 1):
        launch_problems.append("block=%s != [512,1,1]"
                               % (list(nd.block),))
    if nd.dispatch != (1, 1, 1):
        launch_problems.append("dispatch=%s != [1,1,1]"
                               % (list(nd.dispatch),))
    if nd.grid != (1, 1, 1):
        launch_problems.append("grid=%s != [1,1,1] (single launch)"
                               % (list(nd.grid),))
    if nd.traversal != 0:
        launch_problems.append("traversal=%d != 0" % nd.traversal)
    if nd.shared != TMA_LOOP_V2A_PLAN_SHARED:
        launch_problems.append("shared=%#x != %#x"
                               % (nd.shared, TMA_LOOP_V2A_PLAN_SHARED))
    if launch_problems:
        fail("PLAN_TMA_LOOP_V2A_LAUNCH", "; ".join(launch_problems), "launch")


def _tma_loop_v3a_plan_node_check(nd: PlanNode,
                                  parsed: Sequence[Optional[PlanArg]],
                                  bufs: Dict[str, int],
                                  report: Report) -> None:
    """Fixed-ELF plan contract for the P-L2a tma_loop_v3a probe (task-105).

    Exactly 3 args: TMA A (gid0/slot0) + TMA C (gid1/slot2) + u64 count
    (slot4).  Each TMA uses f32 fmt=3 and the fixed 2-row probe geometry
    p1=[512,2,1], p2=[512,2,1,1], p3=[512,2,1,1] (box 512x2 <= 512 box
    width).  The u64 count must be exactly 2 and match the TMA row counts;
    buffers a/c must be declared, distinct, and >= 2*512*4 = 4096 bytes.
    Launch is fixed: block=[512,1,1], dispatch/grid=[1,1,1], traversal=0,
    shared=0x20000.  Violations are hard (PLAN_TMA_LOOP_V3A_* non-waivable).
    """
    def fail(code: str, msg: str, key: str) -> None:
        report.hard(
            code,
            "node %s: tma_loop_v3a plan contract: %s" % (nd.id, msg),
            line=nd.line, kernel=nd.kernel, key=(key, nd.id))

    if len(nd.args) != 3:
        fail("PLAN_TMA_LOOP_V3A_ARGS",
             "kernel %s expects exactly 3 args (2 TMA descriptors + 1 u64 "
             "count), got %d" % (nd.kernel, len(nd.args)), "args")

    tma_problems: List[str] = []
    names: List[str] = []
    counts: List[int] = []
    count = TMA_LOOP_V3A_PLAN_COUNT
    if len(parsed) < 3:
        tma_problems.append("fewer than 3 parsed args")
    for i in (0, 1):
        pa = parsed[i] if i < len(parsed) else None
        if pa is None:
            tma_problems.append("arg[%d] failed to parse" % i)
            continue
        if pa.kind != 6 or not pa.tma:
            tma_problems.append("arg[%d] %r is not a TMA descriptor (kind=6)"
                                % (i, pa.spec))
            names.append(pa.name if pa.kind == 6 else "")
            continue
        tm = pa.tma
        names.append(pa.name)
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
        if p1 != [TMA_LOOP_V3A_PLAN_BOX, count, 1]:
            tma_problems.append("arg[%d] P1=%r != [512,2,1]" % (i, p1))
        if p2 != [TMA_LOOP_V3A_PLAN_BOX, count, 1, 1]:
            tma_problems.append("arg[%d] P2=%r != [512,2,1,1]" % (i, p2))
        if p3 != [TMA_LOOP_V3A_PLAN_BOX, count, 1, 1]:
            tma_problems.append(
                "arg[%d] P3=%r != [512,2,1,1] (box height must equal the "
                "fixed 2 probe rows; box width must be 512)" % (i, p3))
        counts.append(p1[1])
    if tma_problems:
        fail("PLAN_TMA_LOOP_V3A_TMA", "; ".join(tma_problems), "tma")

    count_problems: List[str] = []
    u64_count: Optional[int] = None
    pa2 = parsed[2] if len(parsed) >= 3 else None
    if pa2 is None:
        count_problems.append("arg[2] missing")
    elif pa2.kind != 2 or pa2.ptype != 0 or pa2.size != 8:
        count_problems.append("arg[2] %r is not a u64 scalar "
                              "(kind=u64,size=8,ptype=0)" % (pa2.spec,))
    else:
        parts = pa2.spec.split(":")
        v = _parse_u64_cpp(parts[1]) if len(parts) >= 2 else None
        if v is None:
            count_problems.append("arg[2] %r has invalid u64 value"
                                  % (pa2.spec,))
        else:
            u64_count = v
            if v != count:
                count_problems.append("arg[2] count=%d != fixed %d"
                                      % (v, count))
    if u64_count is not None and counts and any(c != u64_count for c in counts):
        count_problems.append("arg[2] count=%d != TMA row count(s) %r"
                              % (u64_count, counts))
    if count_problems:
        fail("PLAN_TMA_LOOP_V3A_COUNT", "; ".join(count_problems), "count")

    buf_problems: List[str] = []
    if (len(names) == 2 and names[0] and names[1]
            and names[0] == names[1]):
        buf_problems.append("arg[0] buffer %r == arg[1] buffer %r "
                            "(A and C must be distinct buffers)"
                            % (names[0], names[1]))
    for i, name in enumerate(names):
        if not name:
            continue
        if name not in bufs:
            buf_problems.append("arg[%d] buffer %r is not declared"
                                % (i, name))
        elif bufs[name] < count * TMA_LOOP_V3A_PLAN_BOX * 4:
            buf_problems.append("buffer %r size=%d < required %d "
                                "(=%d*512*4)"
                                % (name, bufs[name],
                                   count * TMA_LOOP_V3A_PLAN_BOX * 4, count))
    if buf_problems:
        fail("PLAN_TMA_LOOP_V3A_BUFFER", "; ".join(buf_problems), "buffer")

    launch_problems: List[str] = []
    if nd.block != (TMA_LOOP_V3A_PLAN_BOX, 1, 1):
        launch_problems.append("block=%s != [512,1,1]"
                               % (list(nd.block),))
    if nd.dispatch != (1, 1, 1):
        launch_problems.append("dispatch=%s != [1,1,1]"
                               % (list(nd.dispatch),))
    if nd.grid != (1, 1, 1):
        launch_problems.append("grid=%s != [1,1,1] (single launch)"
                               % (list(nd.grid),))
    if nd.traversal != 0:
        launch_problems.append("traversal=%d != 0" % nd.traversal)
    if nd.shared != TMA_LOOP_V3A_PLAN_SHARED:
        launch_problems.append("shared=%#x != %#x"
                               % (nd.shared, TMA_LOOP_V3A_PLAN_SHARED))
    if launch_problems:
        fail("PLAN_TMA_LOOP_V3A_LAUNCH", "; ".join(launch_problems), "launch")


def _gemm_probe_plan_node_check(nd: PlanNode,
                                parsed: Sequence[Optional[PlanArg]],
                                bufs: Dict[str, int],
                                report: Report,
                                expected_count: Optional[int] = None) -> None:
    """Fixed-ELF plan contract for the P-G1 gemm_probe_f32 probe (task-105).

    RETIRED/FORENSIC: the exact reviewed ELF 9b1b771b… was device-FAILED on
    the approved count=1 single window 2026-12-23 08:14 (runner rc=8, no
    output; K=2/3 never run but frozen with the same ELF); its plan digests
    are in DEVICE_FAILED_PLAN_SHA256 and rejected at the top of
    validate_plan (notes §9.45).  Kept only as a forensic reference.

    Exactly 3 args: TMA A/input (gid0/slot0, f32 fmt=3, 4 rows:
    p1=[512,4,1], p2/p3=[512,4,1,1]) + TMA C/output (gid1/slot2, f32 fmt=3,
    1 row: p1=[512,1,1], p2/p3=[512,1,1,1]) + u64 count (slot4, K in 1..3).
    The plan digest must be one of the three pinned GEMM_PROBE_PLAN_SHA256_
    BY_COUNT entries; the hook passes the matching K as ``expected_count``
    so the embedded ``arg=u64:K`` is bound to the plan SHA (the A/C TMA
    geometry is fixed and does not scale with K).  Buffers inp/out must be
    declared, distinct, and >= 8192 / 2048 bytes.  Launch is fixed:
    block=[512,1,1], dispatch/grid=[1,1,1], traversal=0, shared=0x20000.
    Violations are hard (PLAN_GEMM_PROBE_* non-waivable).
    """
    def fail(code: str, msg: str, key: str) -> None:
        report.hard(
            code,
            "node %s: gemm_probe_f32 plan contract: %s" % (nd.id, msg),
            line=nd.line, kernel=nd.kernel, key=(key, nd.id))

    if len(nd.args) != 3:
        fail("PLAN_GEMM_PROBE_ARGS",
             "kernel %s expects exactly 3 args (2 TMA descriptors + 1 u64 "
             "count), got %d" % (nd.kernel, len(nd.args)), "args")

    tma_problems: List[str] = []
    names: List[str] = []
    if len(parsed) < 3:
        tma_problems.append("fewer than 3 parsed args")
    for i in (0, 1):
        pa = parsed[i] if i < len(parsed) else None
        if pa is None:
            tma_problems.append("arg[%d] failed to parse" % i)
            continue
        if pa.kind != 6 or not pa.tma:
            tma_problems.append("arg[%d] %r is not a TMA descriptor (kind=6)"
                                % (i, pa.spec))
            names.append(pa.name if pa.kind == 6 else "")
            continue
        tm = pa.tma
        names.append(pa.name)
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
        if i == 0:
            exp1 = [GEMM_PROBE_PLAN_BOX, GEMM_PROBE_PLAN_A_ROWS, 1]
            exp2 = [GEMM_PROBE_PLAN_BOX, GEMM_PROBE_PLAN_A_ROWS, 1, 1]
            exp3 = [GEMM_PROBE_PLAN_BOX, GEMM_PROBE_PLAN_A_ROWS, 1, 1]
            label = "A/input (fixed 4 rows)"
        else:
            exp1 = [GEMM_PROBE_PLAN_BOX, 1, 1]
            exp2 = [GEMM_PROBE_PLAN_BOX, 1, 1, 1]
            exp3 = [GEMM_PROBE_PLAN_BOX, 1, 1, 1]
            label = "C/output (fixed 1 row)"
        if p1 != exp1:
            tma_problems.append("arg[%d] P1=%r != %r for %s"
                                % (i, p1, exp1, label))
        if p2 != exp2:
            tma_problems.append("arg[%d] P2=%r != %r for %s"
                                % (i, p2, exp2, label))
        if p3 != exp3:
            tma_problems.append("arg[%d] P3=%r != %r for %s (box width 512; "
                                "box height equals the fixed probe rows)"
                                % (i, p3, exp3, label))
    if tma_problems:
        fail("PLAN_GEMM_PROBE_TMA", "; ".join(tma_problems), "tma")

    count_problems: List[str] = []
    u64_count: Optional[int] = None
    pa2 = parsed[2] if len(parsed) >= 3 else None
    if pa2 is None:
        count_problems.append("arg[2] missing")
    elif pa2.kind != 2 or pa2.ptype != 0 or pa2.size != 8:
        count_problems.append("arg[2] %r is not a u64 scalar "
                              "(kind=u64,size=8,ptype=0)" % (pa2.spec,))
    else:
        parts = pa2.spec.split(":")
        v = _parse_u64_cpp(parts[1]) if len(parts) >= 2 else None
        if v is None:
            count_problems.append("arg[2] %r has invalid u64 value"
                                  % (pa2.spec,))
        else:
            u64_count = v
            if not (GEMM_PROBE_PLAN_MIN_COUNT <= v
                    <= GEMM_PROBE_PLAN_MAX_COUNT):
                count_problems.append(
                    "arg[2] count=%d not in allowed 1..3 (each K is bound to "
                    "its own pinned plan SHA)" % v)
            elif expected_count is not None and v != expected_count:
                count_problems.append(
                    "arg[2] count=%d != %d pinned by plan sha"
                    % (v, expected_count))
    if count_problems:
        fail("PLAN_GEMM_PROBE_COUNT", "; ".join(count_problems), "count")

    buf_problems: List[str] = []
    if (len(names) == 2 and names[0] and names[1]
            and names[0] == names[1]):
        buf_problems.append("arg[0] buffer %r == arg[1] buffer %r "
                            "(input and output must be distinct buffers)"
                            % (names[0], names[1]))
    for i, name in enumerate(names):
        if not name:
            continue
        need = (GEMM_PROBE_PLAN_IN_BYTES if i == 0
                else GEMM_PROBE_PLAN_OUT_BYTES)
        if name not in bufs:
            buf_problems.append("arg[%d] buffer %r is not declared"
                                % (i, name))
        elif bufs[name] < need:
            buf_problems.append("buffer %r size=%d < required %d bytes"
                                % (name, bufs[name], need))
    if buf_problems:
        fail("PLAN_GEMM_PROBE_BUFFER", "; ".join(buf_problems), "buffer")

    launch_problems: List[str] = []
    if nd.block != (GEMM_PROBE_PLAN_BOX, 1, 1):
        launch_problems.append("block=%s != [512,1,1]"
                               % (list(nd.block),))
    if nd.dispatch != (1, 1, 1):
        launch_problems.append("dispatch=%s != [1,1,1]"
                               % (list(nd.dispatch),))
    if nd.grid != (1, 1, 1):
        launch_problems.append("grid=%s != [1,1,1] (single launch)"
                               % (list(nd.grid),))
    if nd.traversal != 0:
        launch_problems.append("traversal=%d != 0" % nd.traversal)
    if nd.shared != GEMM_PROBE_PLAN_SHARED:
        launch_problems.append("shared=%#x != %#x"
                               % (nd.shared, GEMM_PROBE_PLAN_SHARED))
    if launch_problems:
        fail("PLAN_GEMM_PROBE_LAUNCH", "; ".join(launch_problems), "launch")


def _s1i_plan_node_check(nd: PlanNode,
                         parsed: Sequence[Optional[PlanArg]],
                         bufs: Dict[str, int],
                         report: Report) -> None:
    """Fixed-ELF plan contract for the P-G1-S1i fixed 8-row probe.

    Exact ELF/plan SHA binding is enforced by the caller.  This structural
    gate survives a plan-SHA waiver: exactly 4 args (2 TMA descriptors and
    2 u32:0 scalars), both TMA descriptors f32/gid 0,1 with fixed 512x8x1
    boxes (P2/P3 512x8x1x1), declared distinct A/C buffers >= 16384 B, and
    launch block=[512,1,1], dispatch/grid=[1,1,1], traversal=0,
    shared=0x20000.  Violations are hard (PLAN_GEMM_STATIC_S1I_*).
    """
    def fail(code: str, msg: str, key: str) -> None:
        report.hard(
            code,
            "node %s: gemm_probe_static_s1i_f32 plan contract: %s"
            % (nd.id, msg),
            line=nd.line, kernel=nd.kernel, key=(key, nd.id))

    if len(nd.args) != 4:
        fail("PLAN_GEMM_STATIC_S1I_ARGS",
             "kernel %s expects exactly 4 args (2 TMA descriptors + 2 u32 "
             "scalars), got %d" % (nd.kernel, len(nd.args)), "args")

    tma_problems: List[str] = []
    names: List[str] = []
    if len(parsed) < 4:
        tma_problems.append("fewer than 4 parsed args")
    for i in (0, 1):
        pa = parsed[i] if i < len(parsed) else None
        if pa is None:
            tma_problems.append("arg[%d] failed to parse" % i)
            names.append("")
            continue
        if pa.kind != 6 or not pa.tma:
            tma_problems.append("arg[%d] %r is not a TMA descriptor (kind=6)"
                                % (i, pa.spec))
            names.append(pa.name if pa.kind == 6 else "")
            continue
        tm = pa.tma
        names.append(pa.name)
        if tm.get("fmt") != 3:
            tma_problems.append("arg[%d] TMA fmt=%r != 3 (f32)"
                                % (i, tm.get("fmt")))
        if tm.get("gid") != i:
            tma_problems.append("arg[%d] TMA gid=%r != %d"
                                % (i, tm.get("gid"), i))
        p1, p2, p3 = tm.get("p1"), tm.get("p2"), tm.get("p3")
        exp1 = [S1I_PLAN_BOX, S1I_PLAN_ROWS, 1]
        exp2 = [S1I_PLAN_BOX, S1I_PLAN_ROWS, 1, 1]
        exp3 = [S1I_PLAN_BOX, S1I_PLAN_ROWS, 1, 1]
        if p1 != exp1:
            tma_problems.append("arg[%d] P1=%r != %r (fixed 8 rows)"
                                % (i, p1, exp1))
        if p2 != exp2:
            tma_problems.append("arg[%d] P2=%r != %r (fixed 8 rows)"
                                % (i, p2, exp2))
        if p3 != exp3:
            tma_problems.append("arg[%d] P3=%r != %r (fixed 8 rows)"
                                % (i, p3, exp3))
    if tma_problems:
        fail("PLAN_GEMM_STATIC_S1I_TMA", "; ".join(tma_problems), "tma")

    u32_problems: List[str] = []
    for i in (2, 3):
        pa = parsed[i] if i < len(parsed) else None
        if pa is None:
            u32_problems.append("arg[%d] missing" % i)
        elif pa.kind != 1 or pa.ptype != 0 or pa.size != 4:
            u32_problems.append("arg[%d] %r is not a u32 scalar "
                                "(kind=u32,size=4,ptype=0)"
                                % (i, pa.spec))
        elif pa.spec != "u32:0":
            u32_problems.append("arg[%d] %r must be the literal u32:0"
                                % (i, pa.spec))
    if u32_problems:
        fail("PLAN_GEMM_STATIC_S1I_U32", "; ".join(u32_problems), "u32")

    buf_problems: List[str] = []
    if (len(names) == 2 and names[0] and names[1]
            and names[0] == names[1]):
        buf_problems.append("arg[0] buffer %r == arg[1] buffer %r "
                            "(A and C must be distinct buffers)"
                            % (names[0], names[1]))
    for i, name in enumerate(names):
        if not name:
            continue
        if name not in bufs:
            buf_problems.append("arg[%d] buffer %r is not declared"
                                % (i, name))
        elif bufs[name] < S1I_PLAN_BUFFER_BYTES:
            buf_problems.append("buffer %r size=%d < required %d"
                                % (name, bufs[name],
                                   S1I_PLAN_BUFFER_BYTES))
    if buf_problems:
        fail("PLAN_GEMM_STATIC_S1I_BUFFER", "; ".join(buf_problems),
             "buffer")

    launch_problems: List[str] = []
    if nd.block != (S1I_PLAN_BOX, 1, 1):
        launch_problems.append("block=%s != [512,1,1]"
                               % (list(nd.block),))
    if nd.dispatch != (1, 1, 1):
        launch_problems.append("dispatch=%s != [1,1,1]"
                               % (list(nd.dispatch),))
    if nd.grid != (1, 1, 1):
        launch_problems.append("grid=%s != [1,1,1] (single launch)"
                               % (list(nd.grid),))
    if nd.traversal != 0:
        launch_problems.append("traversal=%d != 0" % nd.traversal)
    if nd.shared != 0x20000:
        launch_problems.append("shared=%#x != 0x20000"
                               % (nd.shared,))
    if launch_problems:
        fail("PLAN_GEMM_STATIC_S1I_LAUNCH", "; ".join(launch_problems),
             "launch")


def _ab0_plan_node_check(nd: PlanNode,
                         parsed: Sequence[Optional[PlanArg]],
                         bufs: Dict[str, int],
                         report: Report) -> None:
    """Fixed-ELF plan contract for the P-G1-AB0 true A*B probe.

    Exact ELF/plan SHA binding is enforced by the caller.  This structural
    gate survives a plan-SHA waiver: exactly 4 args (2 TMA descriptors and
    2 u32:0 scalars), both TMA descriptors f32/gid 0,1 with fixed 512x8x1
    boxes (P2/P3 512x8x1x1), declared distinct A/C buffers >= 16384 B, and
    launch block=[512,1,1], dispatch/grid=[1,1,1], traversal=0,
    shared=0x20000.  The C TMA box is 8 rows but only rows 0..2 are stored
    by the ELF; the device gate compares only out[0:6144].  Violations are
    hard (PLAN_GEMM_AB0_*); device NOT RUN (2026-12-24 review).
    """
    def fail(code: str, msg: str, key: str) -> None:
        report.hard(
            code,
            "node %s: gemm_probe_ab0_f32 plan contract: %s"
            % (nd.id, msg),
            line=nd.line, kernel=nd.kernel, key=(key, nd.id))

    if len(nd.args) != 4:
        fail("PLAN_GEMM_AB0_ARGS",
             "kernel %s expects exactly 4 args (2 TMA descriptors + 2 u32 "
             "scalars), got %d" % (nd.kernel, len(nd.args)), "args")

    tma_problems: List[str] = []
    names: List[str] = []
    if len(parsed) < 4:
        tma_problems.append("fewer than 4 parsed args")
    for i in (0, 1):
        pa = parsed[i] if i < len(parsed) else None
        if pa is None:
            tma_problems.append("arg[%d] failed to parse" % i)
            names.append("")
            continue
        if pa.kind != 6 or not pa.tma:
            tma_problems.append("arg[%d] %r is not a TMA descriptor (kind=6)"
                                % (i, pa.spec))
            names.append(pa.name if pa.kind == 6 else "")
            continue
        tm = pa.tma
        names.append(pa.name)
        if tm.get("fmt") != 3:
            tma_problems.append("arg[%d] TMA fmt=%r != 3 (f32)"
                                % (i, tm.get("fmt")))
        if tm.get("gid") != i:
            tma_problems.append("arg[%d] TMA gid=%r != %d"
                                % (i, tm.get("gid"), i))
        p1, p2, p3 = tm.get("p1"), tm.get("p2"), tm.get("p3")
        exp1 = [AB0_PLAN_BOX, AB0_PLAN_ROWS, 1]
        exp2 = [AB0_PLAN_BOX, AB0_PLAN_ROWS, 1, 1]
        exp3 = [AB0_PLAN_BOX, AB0_PLAN_ROWS, 1, 1]
        if p1 != exp1:
            tma_problems.append("arg[%d] P1=%r != %r (fixed 8-row C box; "
                                "ELF stores only rows 0..2)" % (i, p1, exp1))
        if p2 != exp2:
            tma_problems.append("arg[%d] P2=%r != %r (fixed 8-row C box; "
                                "ELF stores only rows 0..2)" % (i, p2, exp2))
        if p3 != exp3:
            tma_problems.append("arg[%d] P3=%r != %r (fixed 8-row C box; "
                                "ELF stores only rows 0..2)" % (i, p3, exp3))
    if tma_problems:
        fail("PLAN_GEMM_AB0_TMA", "; ".join(tma_problems), "tma")

    u32_problems: List[str] = []
    for i in (2, 3):
        pa = parsed[i] if i < len(parsed) else None
        if pa is None:
            u32_problems.append("arg[%d] missing" % i)
        elif pa.kind != 1 or pa.ptype != 0 or pa.size != 4:
            u32_problems.append("arg[%d] %r is not a u32 scalar "
                                "(kind=u32,size=4,ptype=0)"
                                % (i, pa.spec))
        elif pa.spec != "u32:0":
            u32_problems.append("arg[%d] %r must be the literal u32:0"
                                % (i, pa.spec))
    if u32_problems:
        fail("PLAN_GEMM_AB0_U32", "; ".join(u32_problems), "u32")

    buf_problems: List[str] = []
    if (len(names) == 2 and names[0] and names[1]
            and names[0] == names[1]):
        buf_problems.append("arg[0] buffer %r == arg[1] buffer %r "
                            "(A and C must be distinct buffers)"
                            % (names[0], names[1]))
    for i, name in enumerate(names):
        if not name:
            continue
        if name not in bufs:
            buf_problems.append("arg[%d] buffer %r is not declared"
                                % (i, name))
        elif bufs[name] < AB0_PLAN_BUFFER_BYTES:
            buf_problems.append("buffer %r size=%d < required %d"
                                % (name, bufs[name],
                                   AB0_PLAN_BUFFER_BYTES))
    if buf_problems:
        fail("PLAN_GEMM_AB0_BUFFER", "; ".join(buf_problems), "buffer")

    launch_problems: List[str] = []
    if nd.block != (AB0_PLAN_BOX, 1, 1):
        launch_problems.append("block=%s != [512,1,1]"
                               % (list(nd.block),))
    if nd.dispatch != (1, 1, 1):
        launch_problems.append("dispatch=%s != [1,1,1]"
                               % (list(nd.dispatch),))
    if nd.grid != (1, 1, 1):
        launch_problems.append("grid=%s != [1,1,1] (single launch)"
                               % (list(nd.grid),))
    if nd.traversal != 0:
        launch_problems.append("traversal=%d != 0" % nd.traversal)
    if nd.shared != 0x20000:
        launch_problems.append("shared=%#x != 0x20000"
                               % (nd.shared,))
    if launch_problems:
        fail("PLAN_GEMM_AB0_LAUNCH", "; ".join(launch_problems), "launch")


def _ab1a_plan_node_check(nd: PlanNode,
                          parsed: Sequence[Optional[PlanArg]],
                          bufs: Dict[str, int],
                          report: Report) -> None:
    """Fixed-ELF plan contract for the P-G1-AB1a A-window uniform probe.

    Exact ELF/plan SHA binding is enforced by the caller.  This structural
    gate survives a plan-SHA waiver: exactly 4 args (2 TMA descriptors and
    2 u32:0 scalars), both TMA descriptors f32/gid 0,1 with fixed 512x8x1
    boxes (P2/P3 512x8x1x1), declared distinct A/C buffers >= 16384 B, and
    launch block=[512,1,1], dispatch/grid=[1,1,1], traversal=0,
    shared=0x20000.  All 8 C rows are stored and compared (16384 B).
    Violations are hard (PLAN_GEMM_AB1A_*); device NOT RUN (2026-12-24).
    """
    def fail(code: str, msg: str, key: str) -> None:
        report.hard(
            code,
            "node %s: gemm_probe_ab1a_f32 plan contract: %s"
            % (nd.id, msg),
            line=nd.line, kernel=nd.kernel, key=(key, nd.id))

    if len(nd.args) != 4:
        fail("PLAN_GEMM_AB1A_ARGS",
             "kernel %s expects exactly 4 args (2 TMA descriptors + 2 u32 "
             "scalars), got %d" % (nd.kernel, len(nd.args)), "args")

    tma_problems: List[str] = []
    names: List[str] = []
    if len(parsed) < 4:
        tma_problems.append("fewer than 4 parsed args")
    for i in (0, 1):
        pa = parsed[i] if i < len(parsed) else None
        if pa is None:
            tma_problems.append("arg[%d] failed to parse" % i)
            names.append("")
            continue
        if pa.kind != 6 or not pa.tma:
            tma_problems.append("arg[%d] %r is not a TMA descriptor (kind=6)"
                                % (i, pa.spec))
            names.append(pa.name if pa.kind == 6 else "")
            continue
        tm = pa.tma
        names.append(pa.name)
        if tm.get("fmt") != 3:
            tma_problems.append("arg[%d] TMA fmt=%r != 3 (f32)"
                                % (i, tm.get("fmt")))
        if tm.get("gid") != i:
            tma_problems.append("arg[%d] TMA gid=%r != %d"
                                % (i, tm.get("gid"), i))
        p1, p2, p3 = tm.get("p1"), tm.get("p2"), tm.get("p3")
        exp1 = [AB1A_PLAN_BOX, AB1A_PLAN_ROWS, 1]
        exp2 = [AB1A_PLAN_BOX, AB1A_PLAN_ROWS, 1, 1]
        exp3 = [AB1A_PLAN_BOX, AB1A_PLAN_ROWS, 1, 1]
        if p1 != exp1:
            tma_problems.append("arg[%d] P1=%r != %r (fixed 8 rows)"
                                % (i, p1, exp1))
        if p2 != exp2:
            tma_problems.append("arg[%d] P2=%r != %r (fixed 8 rows)"
                                % (i, p2, exp2))
        if p3 != exp3:
            tma_problems.append("arg[%d] P3=%r != %r (fixed 8 rows)"
                                % (i, p3, exp3))
    if tma_problems:
        fail("PLAN_GEMM_AB1A_TMA", "; ".join(tma_problems), "tma")

    u32_problems: List[str] = []
    for i in (2, 3):
        pa = parsed[i] if i < len(parsed) else None
        if pa is None:
            u32_problems.append("arg[%d] missing" % i)
        elif pa.kind != 1 or pa.ptype != 0 or pa.size != 4:
            u32_problems.append("arg[%d] %r is not a u32 scalar "
                                "(kind=u32,size=4,ptype=0)"
                                % (i, pa.spec))
        elif pa.spec != "u32:0":
            u32_problems.append("arg[%d] %r must be the literal u32:0"
                                % (i, pa.spec))
    if u32_problems:
        fail("PLAN_GEMM_AB1A_U32", "; ".join(u32_problems), "u32")

    buf_problems: List[str] = []
    if (len(names) == 2 and names[0] and names[1]
            and names[0] == names[1]):
        buf_problems.append("arg[0] buffer %r == arg[1] buffer %r "
                            "(A and C must be distinct buffers)"
                            % (names[0], names[1]))
    for i, name in enumerate(names):
        if not name:
            continue
        if name not in bufs:
            buf_problems.append("arg[%d] buffer %r is not declared"
                                % (i, name))
        elif bufs[name] < AB1A_PLAN_BUFFER_BYTES:
            buf_problems.append("buffer %r size=%d < required %d"
                                % (name, bufs[name],
                                   AB1A_PLAN_BUFFER_BYTES))
    if buf_problems:
        fail("PLAN_GEMM_AB1A_BUFFER", "; ".join(buf_problems), "buffer")

    launch_problems: List[str] = []
    if nd.block != (AB1A_PLAN_BOX, 1, 1):
        launch_problems.append("block=%s != [512,1,1]"
                               % (list(nd.block),))
    if nd.dispatch != (1, 1, 1):
        launch_problems.append("dispatch=%s != [1,1,1]"
                               % (list(nd.dispatch),))
    if nd.grid != (1, 1, 1):
        launch_problems.append("grid=%s != [1,1,1] (single launch)"
                               % (list(nd.grid),))
    if nd.traversal != 0:
        launch_problems.append("traversal=%d != 0" % nd.traversal)
    if nd.shared != 0x20000:
        launch_problems.append("shared=%#x != 0x20000"
                               % (nd.shared,))
    if launch_problems:
        fail("PLAN_GEMM_AB1A_LAUNCH", "; ".join(launch_problems), "launch")


def _ab1b_plan_node_check(nd: PlanNode,
                          parsed: Sequence[Optional[PlanArg]],
                          bufs: Dict[str, int],
                          report: Report) -> None:
    """Fixed-ELF plan contract for the P-G1-AB1b K=7 static probe.

    Exact ELF/plan SHA binding is enforced by the caller.  This structural
    gate survives a plan-SHA waiver: exactly 4 args (2 TMA descriptors and
    2 u32:0 scalars), both TMA descriptors f32/gid 0,1 with fixed 512x8x1
    boxes (P2/P3 512x8x1x1), declared distinct A/C buffers >= 16384 B, and
    launch block=[512,1,1], dispatch/grid=[1,1,1], traversal=0,
    shared=0x20000.  All 8 C rows are stored and compared (16384 B).
    Violations are hard (PLAN_GEMM_AB1B_*); device NOT RUN (2026-12-24).
    """
    def fail(code: str, msg: str, key: str) -> None:
        report.hard(
            code,
            "node %s: gemm_probe_ab1b_f32 plan contract: %s"
            % (nd.id, msg),
            line=nd.line, kernel=nd.kernel, key=(key, nd.id))

    if len(nd.args) != 4:
        fail("PLAN_GEMM_AB1B_ARGS",
             "kernel %s expects exactly 4 args (2 TMA descriptors + 2 u32 "
             "scalars), got %d" % (nd.kernel, len(nd.args)), "args")

    tma_problems: List[str] = []
    names: List[str] = []
    if len(parsed) < 4:
        tma_problems.append("fewer than 4 parsed args")
    for i in (0, 1):
        pa = parsed[i] if i < len(parsed) else None
        if pa is None:
            tma_problems.append("arg[%d] failed to parse" % i)
            names.append("")
            continue
        if pa.kind != 6 or not pa.tma:
            tma_problems.append("arg[%d] %r is not a TMA descriptor (kind=6)"
                                % (i, pa.spec))
            names.append(pa.name if pa.kind == 6 else "")
            continue
        tm = pa.tma
        names.append(pa.name)
        if tm.get("fmt") != 3:
            tma_problems.append("arg[%d] TMA fmt=%r != 3 (f32)"
                                % (i, tm.get("fmt")))
        if tm.get("gid") != i:
            tma_problems.append("arg[%d] TMA gid=%r != %d"
                                % (i, tm.get("gid"), i))
        p1, p2, p3 = tm.get("p1"), tm.get("p2"), tm.get("p3")
        exp1 = [AB1B_PLAN_BOX, AB1B_PLAN_ROWS, 1]
        exp2 = [AB1B_PLAN_BOX, AB1B_PLAN_ROWS, 1, 1]
        exp3 = [AB1B_PLAN_BOX, AB1B_PLAN_ROWS, 1, 1]
        if p1 != exp1:
            tma_problems.append("arg[%d] P1=%r != %r (fixed 8 rows)"
                                % (i, p1, exp1))
        if p2 != exp2:
            tma_problems.append("arg[%d] P2=%r != %r (fixed 8 rows)"
                                % (i, p2, exp2))
        if p3 != exp3:
            tma_problems.append("arg[%d] P3=%r != %r (fixed 8 rows)"
                                % (i, p3, exp3))
    if tma_problems:
        fail("PLAN_GEMM_AB1B_TMA", "; ".join(tma_problems), "tma")

    u32_problems: List[str] = []
    for i in (2, 3):
        pa = parsed[i] if i < len(parsed) else None
        if pa is None:
            u32_problems.append("arg[%d] missing" % i)
        elif pa.kind != 1 or pa.ptype != 0 or pa.size != 4:
            u32_problems.append("arg[%d] %r is not a u32 scalar "
                                "(kind=u32,size=4,ptype=0)"
                                % (i, pa.spec))
        elif pa.spec != "u32:0":
            u32_problems.append("arg[%d] %r must be the literal u32:0"
                                % (i, pa.spec))
    if u32_problems:
        fail("PLAN_GEMM_AB1B_U32", "; ".join(u32_problems), "u32")

    buf_problems: List[str] = []
    if (len(names) == 2 and names[0] and names[1]
            and names[0] == names[1]):
        buf_problems.append("arg[0] buffer %r == arg[1] buffer %r "
                            "(A and C must be distinct buffers)"
                            % (names[0], names[1]))
    for i, name in enumerate(names):
        if not name:
            continue
        if name not in bufs:
            buf_problems.append("arg[%d] buffer %r is not declared"
                                % (i, name))
        elif bufs[name] < AB1B_PLAN_BUFFER_BYTES:
            buf_problems.append("buffer %r size=%d < required %d"
                                % (name, bufs[name],
                                   AB1B_PLAN_BUFFER_BYTES))
    if buf_problems:
        fail("PLAN_GEMM_AB1B_BUFFER", "; ".join(buf_problems), "buffer")

    launch_problems: List[str] = []
    if nd.block != (AB1B_PLAN_BOX, 1, 1):
        launch_problems.append("block=%s != [512,1,1]"
                               % (list(nd.block),))
    if nd.dispatch != (1, 1, 1):
        launch_problems.append("dispatch=%s != [1,1,1]"
                               % (list(nd.dispatch),))
    if nd.grid != (1, 1, 1):
        launch_problems.append("grid=%s != [1,1,1] (single launch)"
                               % (list(nd.grid),))
    if nd.traversal != 0:
        launch_problems.append("traversal=%d != 0" % nd.traversal)
    if nd.shared != 0x20000:
        launch_problems.append("shared=%#x != 0x20000"
                               % (nd.shared,))
    if launch_problems:
        fail("PLAN_GEMM_AB1B_LAUNCH", "; ".join(launch_problems), "launch")


def _ab2a_plan_node_check(nd: PlanNode,
                          parsed: Sequence[Optional[PlanArg]],
                          bufs: Dict[str, int],
                          report: Report,
                          plan_text: str) -> None:
    """Fixed-ELF plan contract for the P-G1-AB2a 3-descriptor DemoAdd probe.

    Exact ELF/plan SHA binding is enforced by the caller.  This structural
    gate survives a plan-SHA waiver: exactly 6 args (3 TMA descriptors and
    3 u32:0 scalars), TMA descriptors gid 0/1/2 with boxes 512x1 and
    tensor rows 8 (P2 512x8x1x1), the exact DemoAdd 3-desc subbuf layout
    (buf ab 32768 zero; subbuf a/b split; buf c 16384 zero), distinct
    buffers >= 16384 B, launch block=[512,1,1], dispatch/grid=[8,1,1],
    traversal=0, shared=0x20000, and exactly the reviewed five semantic
    plan lines.  Violations are hard (PLAN_GEMM_AB2A_*); device NOT RUN
    (2026-12-24).
    """
    def fail(code: str, msg: str, key: str) -> None:
        report.hard(
            code,
            "node %s: gemm_probe_ab2a_3desc_f32 plan contract: %s"
            % (nd.id, msg),
            line=nd.line, kernel=nd.kernel, key=(key, nd.id))

    if len(nd.args) != 6:
        fail("PLAN_GEMM_AB2A_ARGS",
             "kernel %s expects exactly 6 args (3 TMA descriptors + 3 u32 "
             "scalars), got %d" % (nd.kernel, len(nd.args)), "args")

    tma_problems: List[str] = []
    names: List[str] = []
    if len(parsed) < 6:
        tma_problems.append("fewer than 6 parsed args")
    for i in (0, 1, 2):
        pa = parsed[i] if i < len(parsed) else None
        if pa is None:
            tma_problems.append("arg[%d] failed to parse" % i)
            names.append("")
            continue
        if pa.kind != 6 or not pa.tma:
            tma_problems.append("arg[%d] %r is not a TMA descriptor (kind=6)"
                                % (i, pa.spec))
            names.append(pa.name if pa.kind == 6 else "")
            continue
        tm = pa.tma
        names.append(pa.name)
        if tm.get("fmt") != 3:
            tma_problems.append("arg[%d] TMA fmt=%r != 3 (f32)"
                                % (i, tm.get("fmt")))
        if tm.get("gid") != i:
            tma_problems.append("arg[%d] TMA gid=%r != %d"
                                % (i, tm.get("gid"), i))
        p1, p2, p3 = tm.get("p1"), tm.get("p2"), tm.get("p3")
        if p1 != [AB2A_PLAN_BOX, AB2A_PLAN_ROWS, 1]:
            tma_problems.append("arg[%d] P1=%r != [512,1,1]"
                                % (i, p1))
        if p2 != [AB2A_PLAN_BOX, AB2A_DISPATCH_ROWS, 1, 1]:
            tma_problems.append("arg[%d] P2=%r != [512,8,1,1]"
                                % (i, p2))
        if p3 != [AB2A_PLAN_BOX, AB2A_PLAN_ROWS, 1, 1]:
            tma_problems.append("arg[%d] P3=%r != [512,1,1,1]"
                                % (i, p3))
    if names != ["a", "b", "c"]:
        tma_problems.append("TMA buffers %r != ['a','b','c']" % (names,))
    if tma_problems:
        fail("PLAN_GEMM_AB2A_TMA", "; ".join(tma_problems), "tma")

    u32_problems: List[str] = []
    for i in (3, 4, 5):
        pa = parsed[i] if i < len(parsed) else None
        if pa is None:
            u32_problems.append("arg[%d] missing" % i)
        elif pa.kind != 1 or pa.ptype != 0 or pa.size != 4:
            u32_problems.append("arg[%d] %r is not a u32 scalar "
                                "(kind=u32,size=4,ptype=0)"
                                % (i, pa.spec))
        elif pa.spec != "u32:0":
            u32_problems.append("arg[%d] %r must be the literal u32:0"
                                % (i, pa.spec))
    if u32_problems:
        fail("PLAN_GEMM_AB2A_U32", "; ".join(u32_problems), "u32")

    buf_problems: List[str] = []
    if len(names) == 3 and len(set(names)) != 3:
        buf_problems.append("TMA buffers %r must be distinct" % (names,))
    for i, name in enumerate(names):
        if not name:
            continue
        if name not in bufs:
            buf_problems.append("arg[%d] buffer %r is not declared"
                                % (i, name))
        elif bufs[name] < AB2A_PLAN_BUFFER_BYTES:
            buf_problems.append("buffer %r size=%d < required %d"
                                % (name, bufs[name],
                                   AB2A_PLAN_BUFFER_BYTES))
    for name in ("ab", "c"):
        need = (AB2A_PARENT_BUFFER_BYTES if name == "ab"
                else AB2A_PLAN_BUFFER_BYTES)
        if name not in bufs:
            buf_problems.append("buffer %r is not declared" % name)
        elif bufs[name] < need:
            buf_problems.append("buffer %r size=%d < required %d"
                                % (name, bufs[name], need))
    if buf_problems:
        fail("PLAN_GEMM_AB2A_BUFFER", "; ".join(buf_problems), "buffer")

    launch_problems: List[str] = []
    if nd.block != (AB2A_PLAN_BOX, 1, 1):
        launch_problems.append("block=%s != [512,1,1]"
                               % (list(nd.block),))
    if nd.dispatch != (AB2A_DISPATCH_ROWS, 1, 1):
        launch_problems.append("dispatch=%s != [8,1,1]"
                               % (list(nd.dispatch),))
    if nd.grid != (1, 1, 1):
        launch_problems.append("grid=%s != [1,1,1] (single launch)"
                               % (list(nd.grid),))
    if nd.traversal != 0:
        launch_problems.append("traversal=%d != 0" % nd.traversal)
    if nd.shared != 0x20000:
        launch_problems.append("shared=%#x != 0x20000"
                               % (nd.shared,))
    if launch_problems:
        fail("PLAN_GEMM_AB2A_LAUNCH", "; ".join(launch_problems), "launch")

    lines = []
    for raw in plan_text.splitlines():
        s = raw.split("#", 1)[0].strip()
        if s:
            lines.append(s)
    expected_lines = [
        "buf ab %d zero" % AB2A_PARENT_BUFFER_BYTES,
        "subbuf a ab 0 %d" % AB2A_PLAN_BUFFER_BYTES,
        "subbuf b ab %d %d" % (AB2A_PLAN_BUFFER_BYTES,
                               AB2A_PLAN_BUFFER_BYTES),
        "buf c %d zero" % AB2A_PLAN_BUFFER_BYTES,
        "node n0 %s %s %s %s"
        % (AB2A_ELF_TOKEN, AB2A_KERNEL, " ".join(AB2A_ARGS), AB2A_LAUNCH),
    ]
    layout_problems: List[str] = []
    if lines != expected_lines:
        layout_problems.append(
            "plan semantic lines differ from the reviewed 5-line DemoAdd "
            "3-desc layout (got %d lines)" % len(lines))
    if nd.id != "n0":
        layout_problems.append("node id %r != 'n0'" % nd.id)
    if nd.elf != AB2A_ELF_TOKEN:
        layout_problems.append("node ELF token %r != %r"
                               % (nd.elf, AB2A_ELF_TOKEN))
    if nd.deps:
        layout_problems.append("node deps %r must be empty" % nd.deps)
    if layout_problems:
        fail("PLAN_GEMM_AB2A_LAYOUT", "; ".join(layout_problems), "layout")


def _tma_probe_a_plan_node_check(nd: PlanNode,
                                 parsed: Sequence[Optional[PlanArg]],
                                 bufs: Dict[str, int],
                                 report: Report,
                                 plan_text: str) -> None:
    """Exact plan contract for P2-TMA-Probe-A candidate A (B box rows=2).

    Exact ELF/plan SHA binding is enforced by the caller (same exact AB2a ELF
    7cca64e1…, new plan SHA 7b4dcc32…).  This structural gate survives a
    plan-SHA waiver: exactly 6 args (3 TMA descriptors + 3 u32:0 scalars);
    TMA descriptors gid 0/1/2 with A/C boxes 512x1 and tensor rows 8 (AB2a
    unchanged) and B box/tensor rows 2 (P1/P2/P3 = 512,2 / 512,2 / 512,2,
    box bytes 512*2*4 = 0x1000, so B window [0x2000,0x3000) stays strictly
    below C window 0x4000); distinct buffers >= 16384 B (ab >= 32768 B);
    launch block=[512,1,1], dispatch/grid=[1,1,1], traversal=0, shared=0x20000;
    and exactly the five reviewed semantic plan lines.  Violations are hard
    (PLAN_TMA_PROBE_A_*); device NOT RUN (2026-12-28).
    """
    def fail(code: str, msg: str, key: str) -> None:
        report.hard(
            code,
            "node %s: tma_probe_a_b2_f32_plan plan contract: %s"
            % (nd.id, msg),
            line=nd.line, kernel=nd.kernel, key=(key, nd.id))

    if len(nd.args) != 6:
        fail("PLAN_TMA_PROBE_A_ARGS",
             "kernel %s expects exactly 6 args (3 TMA descriptors + 3 u32 "
             "scalars), got %d" % (nd.kernel, len(nd.args)), "args")

    tma_problems: List[str] = []
    names: List[str] = []
    if len(parsed) < 6:
        tma_problems.append("fewer than 6 parsed args")
    for i in (0, 1, 2):
        pa = parsed[i] if i < len(parsed) else None
        if pa is None:
            tma_problems.append("arg[%d] failed to parse" % i)
            names.append("")
            continue
        if pa.kind != 6 or not pa.tma:
            tma_problems.append("arg[%d] %r is not a TMA descriptor (kind=6)"
                                % (i, pa.spec))
            names.append(pa.name if pa.kind == 6 else "")
            continue
        tm = pa.tma
        names.append(pa.name)
        if tm.get("fmt") != 3:
            tma_problems.append("arg[%d] TMA fmt=%r != 3 (f32)"
                                % (i, tm.get("fmt")))
        if tm.get("gid") != i:
            tma_problems.append("arg[%d] TMA gid=%r != %d"
                                % (i, tm.get("gid"), i))
        p1, p2, p3 = tm.get("p1"), tm.get("p2"), tm.get("p3")
        if i == 1:
            if p1 != [TMA_PROBE_A_WIDTH, TMA_PROBE_A_B_TENSOR_ROWS, 1]:
                tma_problems.append("B arg[%d] P1=%r != [512,2,1]"
                                    % (i, p1))
            if p2 != [TMA_PROBE_A_WIDTH, TMA_PROBE_A_B_TENSOR_ROWS, 1, 1]:
                tma_problems.append("B arg[%d] P2=%r != [512,2,1,1]"
                                    % (i, p2))
            if p3 != [TMA_PROBE_A_WIDTH, TMA_PROBE_A_B_BOX_ROWS, 1, 1]:
                tma_problems.append("B arg[%d] P3=%r != [512,2,1,1]"
                                    % (i, p3))
            if isinstance(p3, list) and len(p3) >= 2:
                b_box_bytes = p3[0] * p3[1] * 4
                if b_box_bytes != TMA_PROBE_A_B_BOX_BYTES:
                    tma_problems.append(
                        "B box bytes %d != 512*2*4 = 0x1000"
                        % b_box_bytes)
                if (TMA_PROBE_A_B_WINDOW_START + b_box_bytes
                        >= TMA_PROBE_A_C_WINDOW_START):
                    tma_problems.append(
                        "B window end %#x not < C window start %#x"
                        % (TMA_PROBE_A_B_WINDOW_START + b_box_bytes,
                           TMA_PROBE_A_C_WINDOW_START))
        else:
            if p1 != [TMA_PROBE_A_WIDTH, 1, 1]:
                tma_problems.append("arg[%d] P1=%r != [512,1,1]"
                                    % (i, p1))
            if p2 != [TMA_PROBE_A_WIDTH, TMA_PROBE_A_A_C_ROWS, 1, 1]:
                tma_problems.append("arg[%d] P2=%r != [512,8,1,1]"
                                    % (i, p2))
            if p3 != [TMA_PROBE_A_WIDTH, 1, 1, 1]:
                tma_problems.append("arg[%d] P3=%r != [512,1,1,1]"
                                    % (i, p3))
    if names != ["a", "b", "c"]:
        tma_problems.append("TMA buffers %r != ['a','b','c']" % (names,))
    if tma_problems:
        fail("PLAN_TMA_PROBE_A_TMA", "; ".join(tma_problems), "tma")

    u32_problems: List[str] = []
    for i in (3, 4, 5):
        pa = parsed[i] if i < len(parsed) else None
        if pa is None:
            u32_problems.append("arg[%d] missing" % i)
        elif pa.kind != 1 or pa.ptype != 0 or pa.size != 4:
            u32_problems.append("arg[%d] %r is not a u32 scalar "
                                "(kind=u32,size=4,ptype=0)"
                                % (i, pa.spec))
        elif pa.spec != "u32:0":
            u32_problems.append("arg[%d] %r must be the literal u32:0"
                                % (i, pa.spec))
    if u32_problems:
        fail("PLAN_TMA_PROBE_A_U32", "; ".join(u32_problems), "u32")

    buf_problems: List[str] = []
    if len(names) == 3 and len(set(names)) != 3:
        buf_problems.append("TMA buffers %r must be distinct" % (names,))
    for i, name in enumerate(names):
        if not name:
            continue
        if name not in bufs:
            buf_problems.append("arg[%d] buffer %r is not declared"
                                % (i, name))
        elif bufs[name] < AB2A_PLAN_BUFFER_BYTES:
            buf_problems.append("buffer %r size=%d < required %d"
                                % (name, bufs[name],
                                   AB2A_PLAN_BUFFER_BYTES))
    for name in ("ab", "c"):
        need = (AB2A_PARENT_BUFFER_BYTES if name == "ab"
                else AB2A_PLAN_BUFFER_BYTES)
        if name not in bufs:
            buf_problems.append("buffer %r is not declared" % name)
        elif bufs[name] < need:
            buf_problems.append("buffer %r size=%d < required %d"
                                % (name, bufs[name], need))
    if buf_problems:
        fail("PLAN_TMA_PROBE_A_BUFFER", "; ".join(buf_problems), "buffer")

    launch_problems: List[str] = []
    if nd.block != (TMA_PROBE_A_WIDTH, 1, 1):
        launch_problems.append("block=%s != [512,1,1]"
                               % (list(nd.block),))
    if nd.dispatch != (TMA_PROBE_A_DISPATCH, 1, 1):
        launch_problems.append("dispatch=%s != [1,1,1]"
                               % (list(nd.dispatch),))
    if nd.grid != (1, 1, 1):
        launch_problems.append("grid=%s != [1,1,1] (single launch)"
                               % (list(nd.grid),))
    if nd.traversal != 0:
        launch_problems.append("traversal=%d != 0" % nd.traversal)
    if nd.shared != 0x20000:
        launch_problems.append("shared=%#x != 0x20000"
                               % (nd.shared,))
    if launch_problems:
        fail("PLAN_TMA_PROBE_A_LAUNCH", "; ".join(launch_problems), "launch")

    lines = []
    for raw in plan_text.splitlines():
        s = raw.split("#", 1)[0].strip()
        if s:
            lines.append(s)
    expected_lines = [
        "buf ab %d zero" % AB2A_PARENT_BUFFER_BYTES,
        "subbuf a ab 0 %d" % AB2A_PLAN_BUFFER_BYTES,
        "subbuf b ab %d %d" % (AB2A_PLAN_BUFFER_BYTES,
                               AB2A_PLAN_BUFFER_BYTES),
        "buf c %d zero" % AB2A_PLAN_BUFFER_BYTES,
        "node n0 %s %s %s %s"
        % (TMA_PROBE_A_ELF_TOKEN, TMA_PROBE_A_KERNEL,
           " ".join(TMA_PROBE_A_ARGS), TMA_PROBE_A_LAUNCH),
    ]
    layout_problems: List[str] = []
    if lines != expected_lines:
        layout_problems.append(
            "plan semantic lines differ from the reviewed 5-line candidate-A "
            "layout (B box rows=2, dispatch=1; got %d lines)" % len(lines))
    if nd.id != "n0":
        layout_problems.append("node id %r != 'n0'" % nd.id)
    if nd.elf != TMA_PROBE_A_ELF_TOKEN:
        layout_problems.append("node ELF token %r != %r"
                               % (nd.elf, TMA_PROBE_A_ELF_TOKEN))
    if nd.deps:
        layout_problems.append("node deps %r must be empty" % nd.deps)
    if layout_problems:
        fail("PLAN_TMA_PROBE_A_LAYOUT", "; ".join(layout_problems), "layout")


def _tma_ab2b_p0b_plan_node_check(nd: PlanNode,
                                  parsed: Sequence[Optional[PlanArg]],
                                  bufs: Dict[str, int],
                                  report: Report,
                                  plan_text: str) -> None:
    """Exact plan contract for P2-AB2b-P0B (C box rows=2, B box8/K8).

    Exact ELF/plan SHA binding is enforced by the caller (reused B8 ELF
    2c789098…, plan 610d21f8…).  This structural gate survives any plan-SHA
    waiver: exactly 6 args (3 TMA descriptors + 3 u32:0 scalars); TMA gid
    0/1/2; A box 512x1 with tensor rows 8 (unchanged); B box/tensor rows 8
    (unchanged, 0x4000 B, window [0x8000,0xC000)); C box rows=2 with tensor
    rows 8 (P1/P3 = 512,2,1, box bytes 512*2*4 = 0x1000, inferred C range
    [0x4000,0x5000)), while the declared C window immediates stay
    [0x4000,0x4800) and C f10 stays 0x1006 (ELF byte-identical to B8);
    A [0x0,0x800) unchanged; distinct buffers >= 16384 B (ab >= 32768 B);
    launch block=[512,1,1], dispatch/grid=[1,1,1], traversal=0,
    shared=0x20000; and exactly the five reviewed semantic plan lines
    (only the C TMA arg differs from B8).  Violations are hard
    (PLAN_AB2B_P0B_*); device NOT RUN (2026-12-29).
    """
    def fail(code: str, msg: str, key: str) -> None:
        report.hard(
            code,
            "node %s: tma_probe_ab2b_p0b_cbox2_f32_plan plan contract: %s"
            % (nd.id, msg),
            line=nd.line, kernel=nd.kernel, key=(key, nd.id))

    if len(nd.args) != 6:
        fail("PLAN_AB2B_P0B_ARGS",
             "kernel %s expects exactly 6 args (3 TMA descriptors + 3 u32 "
             "scalars), got %d" % (nd.kernel, len(nd.args)), "args")

    tma_problems: List[str] = []
    names: List[str] = []
    if len(parsed) < 6:
        tma_problems.append("fewer than 6 parsed args")
    for i in (0, 1, 2):
        pa = parsed[i] if i < len(parsed) else None
        if pa is None:
            tma_problems.append("arg[%d] failed to parse" % i)
            names.append("")
            continue
        if pa.kind != 6 or not pa.tma:
            tma_problems.append("arg[%d] %r is not a TMA descriptor (kind=6)"
                                % (i, pa.spec))
            names.append(pa.name if pa.kind == 6 else "")
            continue
        tm = pa.tma
        names.append(pa.name)
        if tm.get("fmt") != 3:
            tma_problems.append("arg[%d] TMA fmt=%r != 3 (f32)"
                                % (i, tm.get("fmt")))
        if tm.get("gid") != i:
            tma_problems.append("arg[%d] TMA gid=%r != %d"
                                % (i, tm.get("gid"), i))
        p1, p2, p3 = tm.get("p1"), tm.get("p2"), tm.get("p3")
        if i == 1:
            if p1 != [AB2B_P0B_WIDTH, AB2B_P0B_B_TENSOR_ROWS, 1]:
                tma_problems.append("B arg[%d] P1=%r != [512,8,1]"
                                    % (i, p1))
            if p2 != [AB2B_P0B_WIDTH, AB2B_P0B_B_TENSOR_ROWS, 1, 1]:
                tma_problems.append("B arg[%d] P2=%r != [512,8,1,1]"
                                    % (i, p2))
            if p3 != [AB2B_P0B_WIDTH, AB2B_P0B_B_BOX_ROWS, 1, 1]:
                tma_problems.append("B arg[%d] P3=%r != [512,8,1,1]"
                                    % (i, p3))
            if isinstance(p3, list) and len(p3) >= 2:
                b_box_bytes = p3[0] * p3[1] * 4
                if b_box_bytes != AB2B_P0B_B_BOX_BYTES:
                    tma_problems.append(
                        "B box bytes %d != 512*8*4 = 0x4000"
                        % b_box_bytes)
                b_end = AB2B_P0B_B_WINDOW_START + b_box_bytes
                if b_end != AB2B_P0B_B_WINDOW_END:
                    tma_problems.append(
                        "B window end %#x != %#x"
                        % (b_end, AB2B_P0B_B_WINDOW_END))
                if (AB2B_P0B_B_WINDOW_START
                        < AB2B_P0B_C_WINDOW_END):
                    tma_problems.append(
                        "B window start %#x overlaps/precedes C window end %#x"
                        % (AB2B_P0B_B_WINDOW_START,
                           AB2B_P0B_C_WINDOW_END))
                if (AB2B_P0B_A_WINDOW_END > AB2B_P0B_C_WINDOW_START
                        or AB2B_P0B_C_WINDOW_END
                        > AB2B_P0B_B_WINDOW_START):
                    tma_problems.append(
                        "window layout must be A [0x0,0x800), C [0x4000,"
                        "0x4800), B [0x8000,0xC000)")
                if b_end > AB2B_P0B_SHARED:
                    tma_problems.append(
                        "B window end %#x exceeds shared %#x"
                        % (b_end, AB2B_P0B_SHARED))
        elif i == 0:
            if p1 != [AB2B_P0B_WIDTH, 1, 1]:
                tma_problems.append("A arg[%d] P1=%r != [512,1,1]"
                                    % (i, p1))
            if p2 != [AB2B_P0B_WIDTH, AB2B_P0B_A_C_ROWS, 1, 1]:
                tma_problems.append("A arg[%d] P2=%r != [512,8,1,1]"
                                    % (i, p2))
            if p3 != [AB2B_P0B_WIDTH, 1, 1, 1]:
                tma_problems.append("A arg[%d] P3=%r != [512,1,1,1]"
                                    % (i, p3))
        else:
            if p1 != [AB2B_P0B_WIDTH, AB2B_P0B_C_BOX_ROWS, 1]:
                tma_problems.append("C arg[%d] P1=%r != [512,2,1]"
                                    % (i, p1))
            if p2 != [AB2B_P0B_WIDTH, AB2B_P0B_A_C_ROWS, 1, 1]:
                tma_problems.append("C arg[%d] P2=%r != [512,8,1,1]"
                                    % (i, p2))
            if p3 != [AB2B_P0B_WIDTH, AB2B_P0B_C_BOX_ROWS, 1, 1]:
                tma_problems.append("C arg[%d] P3=%r != [512,2,1,1]"
                                    % (i, p3))
            if isinstance(p3, list) and len(p3) >= 2:
                c_box_bytes = p3[0] * p3[1] * 4
                if c_box_bytes != AB2B_P0B_C_BOX_BYTES:
                    tma_problems.append(
                        "C box bytes %d != 512*2*4 = 0x1000"
                        % c_box_bytes)
                c_end = AB2B_P0B_C_WINDOW_START + c_box_bytes
                if c_end != AB2B_P0B_C_INFERRED_END:
                    tma_problems.append(
                        "C inferred box end %#x != %#x"
                        % (c_end, AB2B_P0B_C_INFERRED_END))
                if c_end > AB2B_P0B_B_WINDOW_START:
                    tma_problems.append(
                        "C box2 end %#x overlaps B window start %#x"
                        % (c_end, AB2B_P0B_B_WINDOW_START))
                if (AB2B_P0B_C_WINDOW_START, AB2B_P0B_C_WINDOW_END) != (
                        0x4000, 0x4800):
                    tma_problems.append(
                        "C declared ELF window must stay [0x4000,0x4800)")
                if AB2B_P0B_C_WINDOW_END >= c_end:
                    tma_problems.append(
                        "C box2 must extend beyond declared window end %#x"
                        % AB2B_P0B_C_WINDOW_END)
    if names != ["a", "b", "c"]:
        tma_problems.append("TMA buffers %r != ['a','b','c']" % (names,))
    if tma_problems:
        fail("PLAN_AB2B_P0B_TMA", "; ".join(tma_problems), "tma")

    u32_problems: List[str] = []
    for i in (3, 4, 5):
        pa = parsed[i] if i < len(parsed) else None
        if pa is None:
            u32_problems.append("arg[%d] missing" % i)
        elif pa.kind != 1 or pa.ptype != 0 or pa.size != 4:
            u32_problems.append("arg[%d] %r is not a u32 scalar "
                                "(kind=u32,size=4,ptype=0)"
                                % (i, pa.spec))
        elif pa.spec != "u32:0":
            u32_problems.append("arg[%d] %r must be the literal u32:0"
                                % (i, pa.spec))
    if u32_problems:
        fail("PLAN_AB2B_P0B_U32", "; ".join(u32_problems), "u32")

    buf_problems: List[str] = []
    if len(names) == 3 and len(set(names)) != 3:
        buf_problems.append("TMA buffers %r must be distinct" % (names,))
    for i, name in enumerate(names):
        if not name:
            continue
        if name not in bufs:
            buf_problems.append("arg[%d] buffer %r is not declared"
                                % (i, name))
        elif bufs[name] < AB2A_PLAN_BUFFER_BYTES:
            buf_problems.append("buffer %r size=%d < required %d"
                                % (name, bufs[name],
                                   AB2A_PLAN_BUFFER_BYTES))
    for name in ("ab", "c"):
        need = (AB2A_PARENT_BUFFER_BYTES if name == "ab"
                else AB2A_PLAN_BUFFER_BYTES)
        if name not in bufs:
            buf_problems.append("buffer %r is not declared" % name)
        elif bufs[name] < need:
            buf_problems.append("buffer %r size=%d < required %d"
                                % (name, bufs[name], need))
    if buf_problems:
        fail("PLAN_AB2B_P0B_BUFFER", "; ".join(buf_problems), "buffer")

    launch_problems: List[str] = []
    if nd.block != (AB2B_P0B_WIDTH, 1, 1):
        launch_problems.append("block=%s != [512,1,1]"
                               % (list(nd.block),))
    if nd.dispatch != (AB2B_P0B_DISPATCH, 1, 1):
        launch_problems.append("dispatch=%s != [1,1,1]"
                               % (list(nd.dispatch),))
    if nd.grid != (1, 1, 1):
        launch_problems.append("grid=%s != [1,1,1] (single launch)"
                               % (list(nd.grid),))
    if nd.traversal != 0:
        launch_problems.append("traversal=%d != 0" % nd.traversal)
    if nd.shared != AB2B_P0B_SHARED:
        launch_problems.append("shared=%#x != 0x20000"
                               % (nd.shared,))
    if launch_problems:
        fail("PLAN_AB2B_P0B_LAUNCH", "; ".join(launch_problems), "launch")

    lines = []
    for raw in plan_text.splitlines():
        s = raw.split("#", 1)[0].strip()
        if s:
            lines.append(s)
    expected_lines = [
        "buf ab %d zero" % AB2A_PARENT_BUFFER_BYTES,
        "subbuf a ab 0 %d" % AB2A_PLAN_BUFFER_BYTES,
        "subbuf b ab %d %d" % (AB2A_PLAN_BUFFER_BYTES,
                               AB2A_PLAN_BUFFER_BYTES),
        "buf c %d zero" % AB2A_PLAN_BUFFER_BYTES,
        "node n0 %s %s %s %s"
        % (AB2B_P0B_ELF_TOKEN, AB2B_P0B_KERNEL,
           " ".join(AB2B_P0B_ARGS), AB2B_P0B_LAUNCH),
    ]
    layout_problems: List[str] = []
    if lines != expected_lines:
        layout_problems.append(
            "plan semantic lines differ from the reviewed 5-line AB2b-P0B "
            "layout (C box rows=2, B box rows=8, B window 0x8000, "
            "dispatch=1; got %d lines)" % len(lines))
    if nd.id != "n0":
        layout_problems.append("node id %r != 'n0'" % nd.id)
    if nd.elf != AB2B_P0B_ELF_TOKEN:
        layout_problems.append("node ELF token %r != %r"
                               % (nd.elf, AB2B_P0B_ELF_TOKEN))
    if nd.deps:
        layout_problems.append("node deps %r must be empty" % nd.deps)
    if layout_problems:
        fail("PLAN_AB2B_P0B_LAYOUT", "; ".join(layout_problems), "layout")


def _tma_ab2b_b8_plan_node_check(nd: PlanNode,
                                 parsed: Sequence[Optional[PlanArg]],
                                 bufs: Dict[str, int],
                                 report: Report,
                                 plan_text: str) -> None:
    """Exact plan contract for P2-AB2b-B8 (B box rows=8, B window 0x8000).

    Exact ELF/plan SHA binding is enforced by the caller (new B8 ELF
    2c789098…, plan 97540bcb…).  This structural gate survives any plan-SHA
    waiver: exactly 6 args (3 TMA descriptors + 3 u32:0 scalars); TMA gid
    0/1/2; A/C boxes 512x1 with tensor rows 8 (unchanged); B box/tensor rows
    8 (P1/P2/P3 = 512,8 / 512,8 / 512,8, box bytes 512*8*4 = 0x4000), B
    window [0x8000,0xC000) non-overlapping and strictly after C [0x4000,
    0x4800) and below shared 0x20000, A [0x0,0x800) unchanged; distinct
    buffers >= 16384 B (ab >= 32768 B); launch block=[512,1,1],
    dispatch/grid=[1,1,1], traversal=0, shared=0x20000; and exactly the five
    reviewed semantic plan lines.  Violations are hard (PLAN_AB2B_B8_*);
    device NOT RUN (2026-12-28).
    """
    def fail(code: str, msg: str, key: str) -> None:
        report.hard(
            code,
            "node %s: tma_probe_ab2b_b8_f32_plan plan contract: %s"
            % (nd.id, msg),
            line=nd.line, kernel=nd.kernel, key=(key, nd.id))

    if len(nd.args) != 6:
        fail("PLAN_AB2B_B8_ARGS",
             "kernel %s expects exactly 6 args (3 TMA descriptors + 3 u32 "
             "scalars), got %d" % (nd.kernel, len(nd.args)), "args")

    tma_problems: List[str] = []
    names: List[str] = []
    if len(parsed) < 6:
        tma_problems.append("fewer than 6 parsed args")
    for i in (0, 1, 2):
        pa = parsed[i] if i < len(parsed) else None
        if pa is None:
            tma_problems.append("arg[%d] failed to parse" % i)
            names.append("")
            continue
        if pa.kind != 6 or not pa.tma:
            tma_problems.append("arg[%d] %r is not a TMA descriptor (kind=6)"
                                % (i, pa.spec))
            names.append(pa.name if pa.kind == 6 else "")
            continue
        tm = pa.tma
        names.append(pa.name)
        if tm.get("fmt") != 3:
            tma_problems.append("arg[%d] TMA fmt=%r != 3 (f32)"
                                % (i, tm.get("fmt")))
        if tm.get("gid") != i:
            tma_problems.append("arg[%d] TMA gid=%r != %d"
                                % (i, tm.get("gid"), i))
        p1, p2, p3 = tm.get("p1"), tm.get("p2"), tm.get("p3")
        if i == 1:
            if p1 != [AB2B_B8_WIDTH, AB2B_B8_B_TENSOR_ROWS, 1]:
                tma_problems.append("B arg[%d] P1=%r != [512,8,1]"
                                    % (i, p1))
            if p2 != [AB2B_B8_WIDTH, AB2B_B8_B_TENSOR_ROWS, 1, 1]:
                tma_problems.append("B arg[%d] P2=%r != [512,8,1,1]"
                                    % (i, p2))
            if p3 != [AB2B_B8_WIDTH, AB2B_B8_B_BOX_ROWS, 1, 1]:
                tma_problems.append("B arg[%d] P3=%r != [512,8,1,1]"
                                    % (i, p3))
            if isinstance(p3, list) and len(p3) >= 2:
                b_box_bytes = p3[0] * p3[1] * 4
                if b_box_bytes != AB2B_B8_B_BOX_BYTES:
                    tma_problems.append(
                        "B box bytes %d != 512*8*4 = 0x4000"
                        % b_box_bytes)
                b_end = AB2B_B8_B_WINDOW_START + b_box_bytes
                if b_end != AB2B_B8_B_WINDOW_END:
                    tma_problems.append(
                        "B window end %#x != %#x"
                        % (b_end, AB2B_B8_B_WINDOW_END))
                if (AB2B_B8_B_WINDOW_START
                        < AB2B_B8_C_WINDOW_END):
                    tma_problems.append(
                        "B window start %#x overlaps/precedes C window end %#x"
                        % (AB2B_B8_B_WINDOW_START,
                           AB2B_B8_C_WINDOW_END))
                if (AB2B_B8_A_WINDOW_END > AB2B_B8_C_WINDOW_START
                        or AB2B_B8_C_WINDOW_END > AB2B_B8_B_WINDOW_START):
                    tma_problems.append(
                        "window layout must be A [0x0,0x800), C [0x4000,"
                        "0x4800), B [0x8000,0xC000)")
                if b_end > AB2B_B8_SHARED:
                    tma_problems.append(
                        "B window end %#x exceeds shared %#x"
                        % (b_end, AB2B_B8_SHARED))
        else:
            if p1 != [AB2B_B8_WIDTH, 1, 1]:
                tma_problems.append("arg[%d] P1=%r != [512,1,1]"
                                    % (i, p1))
            if p2 != [AB2B_B8_WIDTH, AB2B_B8_A_C_ROWS, 1, 1]:
                tma_problems.append("arg[%d] P2=%r != [512,8,1,1]"
                                    % (i, p2))
            if p3 != [AB2B_B8_WIDTH, 1, 1, 1]:
                tma_problems.append("arg[%d] P3=%r != [512,1,1,1]"
                                    % (i, p3))
    if names != ["a", "b", "c"]:
        tma_problems.append("TMA buffers %r != ['a','b','c']" % (names,))
    if tma_problems:
        fail("PLAN_AB2B_B8_TMA", "; ".join(tma_problems), "tma")

    u32_problems: List[str] = []
    for i in (3, 4, 5):
        pa = parsed[i] if i < len(parsed) else None
        if pa is None:
            u32_problems.append("arg[%d] missing" % i)
        elif pa.kind != 1 or pa.ptype != 0 or pa.size != 4:
            u32_problems.append("arg[%d] %r is not a u32 scalar "
                                "(kind=u32,size=4,ptype=0)"
                                % (i, pa.spec))
        elif pa.spec != "u32:0":
            u32_problems.append("arg[%d] %r must be the literal u32:0"
                                % (i, pa.spec))
    if u32_problems:
        fail("PLAN_AB2B_B8_U32", "; ".join(u32_problems), "u32")

    buf_problems: List[str] = []
    if len(names) == 3 and len(set(names)) != 3:
        buf_problems.append("TMA buffers %r must be distinct" % (names,))
    for i, name in enumerate(names):
        if not name:
            continue
        if name not in bufs:
            buf_problems.append("arg[%d] buffer %r is not declared"
                                % (i, name))
        elif bufs[name] < AB2A_PLAN_BUFFER_BYTES:
            buf_problems.append("buffer %r size=%d < required %d"
                                % (name, bufs[name],
                                   AB2A_PLAN_BUFFER_BYTES))
    for name in ("ab", "c"):
        need = (AB2A_PARENT_BUFFER_BYTES if name == "ab"
                else AB2A_PLAN_BUFFER_BYTES)
        if name not in bufs:
            buf_problems.append("buffer %r is not declared" % name)
        elif bufs[name] < need:
            buf_problems.append("buffer %r size=%d < required %d"
                                % (name, bufs[name], need))
    if buf_problems:
        fail("PLAN_AB2B_B8_BUFFER", "; ".join(buf_problems), "buffer")

    launch_problems: List[str] = []
    if nd.block != (AB2B_B8_WIDTH, 1, 1):
        launch_problems.append("block=%s != [512,1,1]"
                               % (list(nd.block),))
    if nd.dispatch != (AB2B_B8_DISPATCH, 1, 1):
        launch_problems.append("dispatch=%s != [1,1,1]"
                               % (list(nd.dispatch),))
    if nd.grid != (1, 1, 1):
        launch_problems.append("grid=%s != [1,1,1] (single launch)"
                               % (list(nd.grid),))
    if nd.traversal != 0:
        launch_problems.append("traversal=%d != 0" % nd.traversal)
    if nd.shared != AB2B_B8_SHARED:
        launch_problems.append("shared=%#x != 0x20000"
                               % (nd.shared,))
    if launch_problems:
        fail("PLAN_AB2B_B8_LAUNCH", "; ".join(launch_problems), "launch")

    lines = []
    for raw in plan_text.splitlines():
        s = raw.split("#", 1)[0].strip()
        if s:
            lines.append(s)
    expected_lines = [
        "buf ab %d zero" % AB2A_PARENT_BUFFER_BYTES,
        "subbuf a ab 0 %d" % AB2A_PLAN_BUFFER_BYTES,
        "subbuf b ab %d %d" % (AB2A_PLAN_BUFFER_BYTES,
                               AB2A_PLAN_BUFFER_BYTES),
        "buf c %d zero" % AB2A_PLAN_BUFFER_BYTES,
        "node n0 %s %s %s %s"
        % (AB2B_B8_ELF_TOKEN, AB2B_B8_KERNEL,
           " ".join(AB2B_B8_ARGS), AB2B_B8_LAUNCH),
    ]
    layout_problems: List[str] = []
    if lines != expected_lines:
        layout_problems.append(
            "plan semantic lines differ from the reviewed 5-line AB2b-B8 "
            "layout (B box rows=8, B window 0x8000, dispatch=1; got %d "
            "lines)" % len(lines))
    if nd.id != "n0":
        layout_problems.append("node id %r != 'n0'" % nd.id)
    if nd.elf != AB2B_B8_ELF_TOKEN:
        layout_problems.append("node ELF token %r != %r"
                               % (nd.elf, AB2B_B8_ELF_TOKEN))
    if nd.deps:
        layout_problems.append("node deps %r must be empty" % nd.deps)
    if layout_problems:
        fail("PLAN_AB2B_B8_LAYOUT", "; ".join(layout_problems), "layout")


def _tma_ab2b_p0a_plan_node_check(nd: PlanNode,
                                 parsed: Sequence[Optional[PlanArg]],
                                 bufs: Dict[str, int],
                                 report: Report,
                                 plan_text: str, variant: str) -> None:
    """Exact plan contract for P2-AB2b-P0A V1/V3/V2 (new per-variant plans).

    Exact ELF/plan SHA binding is enforced by the caller (per-variant P0-A
    ELF SHA + ELF FILENAME + new per-variant plan SHA; Q93: a new ELF SHA
    changes the plan node's ELF filename, so the B8 plan 97540bcb… is NOT
    reused).  This structural gate survives any plan-SHA waiver: exactly 6
    args (3 TMA descriptors + 3 u32:0 scalars); TMA gid 0/1/2; A/C boxes
    512x1 with tensor rows 8 (unchanged); B box/tensor rows 8 (P1/P2/P3 =
    512,8 / 512,8 / 512,8, box bytes 512*8*4 = 0x4000), B window
    [0x8000,0xC000) non-overlapping and strictly after C [0x4000,0x4800) and
    below shared 0x20000, A [0x0,0x800) unchanged; distinct buffers >=
    16384 B (ab >= 32768 B); launch block=[512,1,1], dispatch/grid=[1,1,1],
    traversal=0, shared=0x20000; and exactly the five reviewed semantic plan
    lines with this variant's new ELF filename.  Violations are hard
    (PLAN_AB2B_P0A_*); device NOT RUN (2026-12-29).  V2 is DEFERRED / NOT
    SCHEDULABLE (separate safety review required).
    """
    def fail(code: str, msg: str, key: str) -> None:
        report.hard(
            code,
            "node %s: tma_probe_ab2b_p0a_%s_f32_plan (variant %s) plan "
            "contract: %s"
            % (nd.id, variant, variant, msg),
            line=nd.line, kernel=nd.kernel, key=(key, nd.id))

    if len(nd.args) != 6:
        fail("PLAN_AB2B_P0A_ARGS",
             "kernel %s expects exactly 6 args (3 TMA descriptors + 3 u32 "
             "scalars), got %d" % (nd.kernel, len(nd.args)), "args")

    tma_problems: List[str] = []
    names: List[str] = []
    if len(parsed) < 6:
        tma_problems.append("fewer than 6 parsed args")
    for i in (0, 1, 2):
        pa = parsed[i] if i < len(parsed) else None
        if pa is None:
            tma_problems.append("arg[%d] failed to parse" % i)
            names.append("")
            continue
        if pa.kind != 6 or not pa.tma:
            tma_problems.append("arg[%d] %r is not a TMA descriptor (kind=6)"
                                % (i, pa.spec))
            names.append(pa.name if pa.kind == 6 else "")
            continue
        tm = pa.tma
        names.append(pa.name)
        if tm.get("fmt") != 3:
            tma_problems.append("arg[%d] TMA fmt=%r != 3 (f32)"
                                % (i, tm.get("fmt")))
        if tm.get("gid") != i:
            tma_problems.append("arg[%d] TMA gid=%r != %d"
                                % (i, tm.get("gid"), i))
        p1, p2, p3 = tm.get("p1"), tm.get("p2"), tm.get("p3")
        if i == 1:
            if p1 != [AB2B_B8_WIDTH, AB2B_B8_B_TENSOR_ROWS, 1]:
                tma_problems.append("B arg[%d] P1=%r != [512,8,1]"
                                    % (i, p1))
            if p2 != [AB2B_B8_WIDTH, AB2B_B8_B_TENSOR_ROWS, 1, 1]:
                tma_problems.append("B arg[%d] P2=%r != [512,8,1,1]"
                                    % (i, p2))
            if p3 != [AB2B_B8_WIDTH, AB2B_B8_B_BOX_ROWS, 1, 1]:
                tma_problems.append("B arg[%d] P3=%r != [512,8,1,1]"
                                    % (i, p3))
            if isinstance(p3, list) and len(p3) >= 2:
                b_box_bytes = p3[0] * p3[1] * 4
                if b_box_bytes != AB2B_B8_B_BOX_BYTES:
                    tma_problems.append(
                        "B box bytes %d != 512*8*4 = 0x4000"
                        % b_box_bytes)
                b_end = AB2B_B8_B_WINDOW_START + b_box_bytes
                if b_end != AB2B_B8_B_WINDOW_END:
                    tma_problems.append(
                        "B window end %#x != %#x"
                        % (b_end, AB2B_B8_B_WINDOW_END))
                if (AB2B_B8_B_WINDOW_START
                        < AB2B_B8_C_WINDOW_END):
                    tma_problems.append(
                        "B window start %#x overlaps/precedes C window end %#x"
                        % (AB2B_B8_B_WINDOW_START,
                           AB2B_B8_C_WINDOW_END))
                if (AB2B_B8_A_WINDOW_END > AB2B_B8_C_WINDOW_START
                        or AB2B_B8_C_WINDOW_END > AB2B_B8_B_WINDOW_START):
                    tma_problems.append(
                        "window layout must be A [0x0,0x800), C [0x4000,"
                        "0x4800), B [0x8000,0xC000)")
                if b_end > AB2B_B8_SHARED:
                    tma_problems.append(
                        "B window end %#x exceeds shared %#x"
                        % (b_end, AB2B_B8_SHARED))
        else:
            if p1 != [AB2B_B8_WIDTH, 1, 1]:
                tma_problems.append("arg[%d] P1=%r != [512,1,1]"
                                    % (i, p1))
            if p2 != [AB2B_B8_WIDTH, AB2B_B8_A_C_ROWS, 1, 1]:
                tma_problems.append("arg[%d] P2=%r != [512,8,1,1]"
                                    % (i, p2))
            if p3 != [AB2B_B8_WIDTH, 1, 1, 1]:
                tma_problems.append("arg[%d] P3=%r != [512,1,1,1]"
                                    % (i, p3))
    if names != ["a", "b", "c"]:
        tma_problems.append("TMA buffers %r != ['a','b','c']" % (names,))
    if tma_problems:
        fail("PLAN_AB2B_P0A_TMA", "; ".join(tma_problems), "tma")

    u32_problems: List[str] = []
    for i in (3, 4, 5):
        pa = parsed[i] if i < len(parsed) else None
        if pa is None:
            u32_problems.append("arg[%d] missing" % i)
        elif pa.kind != 1 or pa.ptype != 0 or pa.size != 4:
            u32_problems.append("arg[%d] %r is not a u32 scalar "
                                "(kind=u32,size=4,ptype=0)"
                                % (i, pa.spec))
        elif pa.spec != "u32:0":
            u32_problems.append("arg[%d] %r must be the literal u32:0"
                                % (i, pa.spec))
    if u32_problems:
        fail("PLAN_AB2B_P0A_U32", "; ".join(u32_problems), "u32")

    buf_problems: List[str] = []
    if len(names) == 3 and len(set(names)) != 3:
        buf_problems.append("TMA buffers %r must be distinct" % (names,))
    for i, name in enumerate(names):
        if not name:
            continue
        if name not in bufs:
            buf_problems.append("arg[%d] buffer %r is not declared"
                                % (i, name))
        elif bufs[name] < AB2A_PLAN_BUFFER_BYTES:
            buf_problems.append("buffer %r size=%d < required %d"
                                % (name, bufs[name],
                                   AB2A_PLAN_BUFFER_BYTES))
    for name in ("ab", "c"):
        need = (AB2A_PARENT_BUFFER_BYTES if name == "ab"
                else AB2A_PLAN_BUFFER_BYTES)
        if name not in bufs:
            buf_problems.append("buffer %r is not declared" % name)
        elif bufs[name] < need:
            buf_problems.append("buffer %r size=%d < required %d"
                                % (name, bufs[name], need))
    if buf_problems:
        fail("PLAN_AB2B_P0A_BUFFER", "; ".join(buf_problems), "buffer")

    launch_problems: List[str] = []
    if nd.block != (AB2B_B8_WIDTH, 1, 1):
        launch_problems.append("block=%s != [512,1,1]"
                               % (list(nd.block),))
    if nd.dispatch != (AB2B_B8_DISPATCH, 1, 1):
        launch_problems.append("dispatch=%s != [1,1,1]"
                               % (list(nd.dispatch),))
    if nd.grid != (1, 1, 1):
        launch_problems.append("grid=%s != [1,1,1] (single launch)"
                               % (list(nd.grid),))
    if nd.traversal != 0:
        launch_problems.append("traversal=%d != 0" % nd.traversal)
    if nd.shared != AB2B_B8_SHARED:
        launch_problems.append("shared=%#x != 0x20000"
                               % (nd.shared,))
    if launch_problems:
        fail("PLAN_AB2B_P0A_LAUNCH", "; ".join(launch_problems), "launch")

    lines = []
    for raw in plan_text.splitlines():
        s = raw.split("#", 1)[0].strip()
        if s:
            lines.append(s)
    p0a_elf_token = AB2B_P0A_ELF_TOKENS[variant]
    expected_lines = [
        "buf ab %d zero" % AB2A_PARENT_BUFFER_BYTES,
        "subbuf a ab 0 %d" % AB2A_PLAN_BUFFER_BYTES,
        "subbuf b ab %d %d" % (AB2A_PLAN_BUFFER_BYTES,
                               AB2A_PLAN_BUFFER_BYTES),
        "buf c %d zero" % AB2A_PLAN_BUFFER_BYTES,
        "node n0 %s %s %s %s"
        % (p0a_elf_token, AB2B_B8_KERNEL,
           " ".join(AB2B_B8_ARGS), AB2B_B8_LAUNCH),
    ]
    layout_problems: List[str] = []
    if lines != expected_lines:
        layout_problems.append(
            "plan semantic lines differ from the reviewed 5-line AB2b-P0A-%s "
            "layout (new plan: new ELF filename %s, B box rows=8, B window "
            "0x8000, dispatch=1; not the B8 plan; got %d lines)"
            % (variant, p0a_elf_token, len(lines)))
    if nd.id != "n0":
        layout_problems.append("node id %r != 'n0'" % nd.id)
    if nd.elf != p0a_elf_token:
        layout_problems.append("node ELF token %r != %r"
                               % (nd.elf, p0a_elf_token))
    if nd.deps:
        layout_problems.append("node deps %r must be empty" % nd.deps)
    if layout_problems:
        fail("PLAN_AB2B_P0A_LAYOUT", "; ".join(layout_problems), "layout")


def _tma_ab2b_p0d_b8_plan_node_check(
        nd: PlanNode,
        parsed: Sequence[Optional[PlanArg]],
        bufs: Dict[str, int],
        report: Report,
        plan_text: str) -> None:
    """Exact plan contract for P2-AB2b-P0D-B8 (dispatch=2, K=2, B box8).

    Exact ELF/plan SHA binding is enforced by the caller (exact W4b-lite
    ELF 9bda4e7d reused, new plan b1ac99de...).  This structural gate survives any
    plan-SHA waiver: exactly 6 args (3 TMA descriptors + 3 u32:0 scalars);
    TMA gid 0/1/2; A/C boxes 512x1 with tensor rows 8 (unchanged); B
    P1/P2 = 512,8,1 / 512,8,1,1 and P3 = 512,8,1,1 (box bytes 512*8*4 =
    0x4000), B window [0x8000,0xC000) non-overlapping after C [0x4000,
    0x4800) and below shared 0x20000, A [0x0,0x800) unchanged; B max
    consumed tensor row under H1 = (dispatch-1)+(K-1) = 2 < 8 (max read
    end 0x9800 <= 0xC000); distinct
    buffers >= 16384 B (ab >= 32768 B); launch block=[512,1,1],
    dispatch=[2,1,1], grid=[1,1,1], traversal=0, shared=0x20000; and exactly
    the five reviewed semantic plan lines.  Violations are hard
    (PLAN_AB2B_P0D_B8_*); device NOT RUN (2026-12-29).
    """
    def fail(code: str, msg: str, key: str) -> None:
        report.hard(
            code,
            "node %s: tma_probe_ab2b_p0d_b8_f32_plan plan contract: %s"
            % (nd.id, msg),
            line=nd.line, kernel=nd.kernel, key=(key, nd.id))

    if len(nd.args) != 6:
        fail("PLAN_AB2B_P0D_B8_ARGS",
             "kernel %s expects exactly 6 args (3 TMA descriptors + 3 u32 "
             "scalars), got %d" % (nd.kernel, len(nd.args)), "args")

    tma_problems: List[str] = []
    names: List[str] = []
    if len(parsed) < 6:
        tma_problems.append("fewer than 6 parsed args")
    for i in (0, 1, 2):
        pa = parsed[i] if i < len(parsed) else None
        if pa is None:
            tma_problems.append("arg[%d] failed to parse" % i)
            names.append("")
            continue
        if pa.kind != 6 or not pa.tma:
            tma_problems.append("arg[%d] %r is not a TMA descriptor (kind=6)"
                                % (i, pa.spec))
            names.append(pa.name if pa.kind == 6 else "")
            continue
        tm = pa.tma
        names.append(pa.name)
        if tm.get("fmt") != 3:
            tma_problems.append("arg[%d] TMA fmt=%r != 3 (f32)"
                                % (i, tm.get("fmt")))
        if tm.get("gid") != i:
            tma_problems.append("arg[%d] TMA gid=%r != %d"
                                % (i, tm.get("gid"), i))
        p1, p2, p3 = tm.get("p1"), tm.get("p2"), tm.get("p3")
        if i == 1:
            if p1 != [AB2B_P0D_B8_WIDTH, AB2B_P0D_B8_B_TENSOR_ROWS, 1]:
                tma_problems.append("B arg[%d] P1=%r != [512,8,1]"
                                    % (i, p1))
            if p2 != [AB2B_P0D_B8_WIDTH, AB2B_P0D_B8_B_TENSOR_ROWS, 1, 1]:
                tma_problems.append("B arg[%d] P2=%r != [512,8,1,1]"
                                    % (i, p2))
            if p3 != [AB2B_P0D_B8_WIDTH, AB2B_P0D_B8_B_BOX_ROWS, 1, 1]:
                tma_problems.append("B arg[%d] P3=%r != [512,8,1,1]"
                                    % (i, p3))
            if isinstance(p3, list) and len(p3) >= 2:
                b_box_bytes = p3[0] * p3[1] * 4
                if b_box_bytes != AB2B_P0D_B8_B_BOX_BYTES:
                    tma_problems.append(
                        "B box bytes %d != 512*8*4 = 0x4000"
                        % b_box_bytes)
                b_end = AB2B_P0D_B8_B_WINDOW_START + b_box_bytes
                if b_end != AB2B_P0D_B8_B_WINDOW_END:
                    tma_problems.append(
                        "B window end %#x != %#x"
                        % (b_end, AB2B_P0D_B8_B_WINDOW_END))
                if (AB2B_P0D_B8_B_WINDOW_START
                        < AB2B_P0D_B8_C_WINDOW_END):
                    tma_problems.append(
                        "B window start %#x overlaps/precedes C window end %#x"
                        % (AB2B_P0D_B8_B_WINDOW_START,
                           AB2B_P0D_B8_C_WINDOW_END))
                if (AB2B_P0D_B8_A_WINDOW_END > AB2B_P0D_B8_C_WINDOW_START
                        or AB2B_P0D_B8_C_WINDOW_END > AB2B_P0D_B8_B_WINDOW_START):
                    tma_problems.append(
                        "window layout must be A [0x0,0x800), C [0x4000,"
                        "0x4800), B [0x8000,0xC000)")
                if b_end > AB2B_P0D_B8_SHARED:
                    tma_problems.append(
                        "B window end %#x exceeds shared %#x"
                        % (b_end, AB2B_P0D_B8_SHARED))
                if (AB2B_P0D_B8_B_WINDOW_START
                        + (AB2B_P0D_B8_B_BOX_ROWS - 1) * AB2B_P0D_B8_WIDTH * 4
                        >= AB2B_P0D_B8_B_WINDOW_START
                        + AB2B_P0D_B8_B_TENSOR_ROWS * AB2B_P0D_B8_WIDTH * 4):
                    tma_problems.append(
                        "B box window exceeds B tensor end")
                h1_end = (AB2B_P0D_B8_B_WINDOW_START
                          + ((AB2B_P0D_B8_DISPATCH - 1)
                             + (AB2B_P0D_B8_K - 1)) * AB2B_P0D_B8_WIDTH * 4
                          + AB2B_P0D_B8_WIDTH * 4)
                if h1_end > AB2B_P0D_B8_B_WINDOW_END:
                    tma_problems.append(
                        "H1 max read end %#x exceeds B window end %#x"
                        % (h1_end, AB2B_P0D_B8_B_WINDOW_END))
                if AB2B_P0D_B8_B_BOX_ROWS != 8:
                    tma_problems.append(
                        "B box rows %d != 8 (P0-D-safe requires box8)"
                        % AB2B_P0D_B8_B_BOX_ROWS)
        else:
            if p1 != [AB2B_P0D_B8_WIDTH, 1, 1]:
                tma_problems.append("arg[%d] P1=%r != [512,1,1]"
                                    % (i, p1))
            if p2 != [AB2B_P0D_B8_WIDTH, AB2B_P0D_B8_A_C_ROWS, 1, 1]:
                tma_problems.append("arg[%d] P2=%r != [512,8,1,1]"
                                    % (i, p2))
            if p3 != [AB2B_P0D_B8_WIDTH, 1, 1, 1]:
                tma_problems.append("arg[%d] P3=%r != [512,1,1,1]"
                                    % (i, p3))
    if names != ["a", "b", "c"]:
        tma_problems.append("TMA buffers %r != ['a','b','c']" % (names,))
    if tma_problems:
        fail("PLAN_AB2B_P0D_B8_TMA", "; ".join(tma_problems), "tma")

    u32_problems: List[str] = []
    for i in (3, 4, 5):
        pa = parsed[i] if i < len(parsed) else None
        if pa is None:
            u32_problems.append("arg[%d] missing" % i)
        elif pa.kind != 1 or pa.ptype != 0 or pa.size != 4:
            u32_problems.append("arg[%d] %r is not a u32 scalar "
                                "(kind=u32,size=4,ptype=0)"
                                % (i, pa.spec))
        elif pa.spec != "u32:0":
            u32_problems.append("arg[%d] %r must be the literal u32:0"
                                % (i, pa.spec))
    if u32_problems:
        fail("PLAN_AB2B_P0D_B8_U32", "; ".join(u32_problems), "u32")

    buf_problems: List[str] = []
    if len(names) == 3 and len(set(names)) != 3:
        buf_problems.append("TMA buffers %r must be distinct" % (names,))
    for i, name in enumerate(names):
        if not name:
            continue
        if name not in bufs:
            buf_problems.append("arg[%d] buffer %r is not declared"
                                % (i, name))
        elif bufs[name] < AB2A_PLAN_BUFFER_BYTES:
            buf_problems.append("buffer %r size=%d < required %d"
                                % (name, bufs[name],
                                   AB2A_PLAN_BUFFER_BYTES))
    for name in ("ab", "c"):
        need = (AB2A_PARENT_BUFFER_BYTES if name == "ab"
                else AB2A_PLAN_BUFFER_BYTES)
        if name not in bufs:
            buf_problems.append("buffer %r is not declared" % name)
        elif bufs[name] < need:
            buf_problems.append("buffer %r size=%d < required %d"
                                % (name, bufs[name], need))
    if buf_problems:
        fail("PLAN_AB2B_P0D_B8_BUFFER", "; ".join(buf_problems), "buffer")

    launch_problems: List[str] = []
    if nd.block != (AB2B_P0D_B8_WIDTH, 1, 1):
        launch_problems.append("block=%s != [512,1,1]"
                               % (list(nd.block),))
    if nd.dispatch != (AB2B_P0D_B8_DISPATCH, 1, 1):
        launch_problems.append("dispatch=%s != [2,1,1]"
                               % (list(nd.dispatch),))
    if nd.grid != (1, 1, 1):
        launch_problems.append("grid=%s != [1,1,1] (single launch)"
                               % (list(nd.grid),))
    if nd.traversal != 0:
        launch_problems.append("traversal=%d != 0" % nd.traversal)
    if nd.shared != AB2B_P0D_B8_SHARED:
        launch_problems.append("shared=%#x != 0x20000"
                               % (nd.shared,))
    if launch_problems:
        fail("PLAN_AB2B_P0D_B8_LAUNCH", "; ".join(launch_problems), "launch")

    lines = []
    for raw in plan_text.splitlines():
        s = raw.split("#", 1)[0].strip()
        if s:
            lines.append(s)
    expected_lines = [
        "buf ab %d zero" % AB2A_PARENT_BUFFER_BYTES,
        "subbuf a ab 0 %d" % AB2A_PLAN_BUFFER_BYTES,
        "subbuf b ab %d %d" % (AB2A_PLAN_BUFFER_BYTES,
                               AB2A_PLAN_BUFFER_BYTES),
        "buf c %d zero" % AB2A_PLAN_BUFFER_BYTES,
        "node n0 %s %s %s %s"
        % (AB2B_P0D_B8_ELF_TOKEN, AB2B_P0D_B8_KERNEL,
           " ".join(AB2B_P0D_B8_ARGS), AB2B_P0D_B8_LAUNCH),
    ]
    layout_problems: List[str] = []
    if lines != expected_lines:
        layout_problems.append(
            "plan semantic lines differ from the reviewed 5-line AB2b-P0D-B8 "
            "layout (B box rows=8, B window 0x8000, K=2, dispatch=2; got %d "
            "lines)" % len(lines))
    if nd.id != "n0":
        layout_problems.append("node id %r != 'n0'" % nd.id)
    if nd.elf != AB2B_P0D_B8_ELF_TOKEN:
        layout_problems.append("node ELF token %r != %r"
                               % (nd.elf, AB2B_P0D_B8_ELF_TOKEN))
    if nd.deps:
        layout_problems.append("node deps %r must be empty" % nd.deps)
    if layout_problems:
        fail("PLAN_AB2B_P0D_B8_LAYOUT", "; ".join(layout_problems), "layout")


def _tma_ab2b_w2_plan_node_check(nd: PlanNode,
                                 parsed: Sequence[Optional[PlanArg]],
                                 bufs: Dict[str, int],
                                 report: Report,
                                 plan_text: str) -> None:
    """Exact plan contract for P2-AB2b-W2 (B box rows=8, dispatch=2, K=1).

    Exact ELF/plan SHA binding is enforced by the caller (new W2 ELF
    1b34824c…, plan 2b82b539…).  This structural gate survives any plan-SHA
    waiver: exactly 6 args (3 TMA descriptors + 3 u32:0 scalars); TMA gid
    0/1/2; A/C boxes 512x1 with tensor rows 8 (unchanged); B box/tensor rows
    8 (P1/P2/P3 = 512,8 / 512,8 / 512,8, box bytes 512*8*4 = 0x4000), B
    window [0x8000,0xC000) non-overlapping and strictly after C [0x4000,
    0x4800) and below shared 0x20000, A [0x0,0x800) unchanged; distinct
    buffers >= 16384 B (ab >= 32768 B); launch block=[512,1,1],
    dispatch=[2,1,1], grid=[1,1,1], traversal=0, shared=0x20000; and exactly
    the five reviewed semantic plan lines.  Violations are hard
    (PLAN_AB2B_W2_*); device NOT RUN (2026-12-29).
    """
    def fail(code: str, msg: str, key: str) -> None:
        report.hard(
            code,
            "node %s: tma_probe_ab2b_w2_f32_plan plan contract: %s"
            % (nd.id, msg),
            line=nd.line, kernel=nd.kernel, key=(key, nd.id))

    if len(nd.args) != 6:
        fail("PLAN_AB2B_W2_ARGS",
             "kernel %s expects exactly 6 args (3 TMA descriptors + 3 u32 "
             "scalars), got %d" % (nd.kernel, len(nd.args)), "args")

    tma_problems: List[str] = []
    names: List[str] = []
    if len(parsed) < 6:
        tma_problems.append("fewer than 6 parsed args")
    for i in (0, 1, 2):
        pa = parsed[i] if i < len(parsed) else None
        if pa is None:
            tma_problems.append("arg[%d] failed to parse" % i)
            names.append("")
            continue
        if pa.kind != 6 or not pa.tma:
            tma_problems.append("arg[%d] %r is not a TMA descriptor (kind=6)"
                                % (i, pa.spec))
            names.append(pa.name if pa.kind == 6 else "")
            continue
        tm = pa.tma
        names.append(pa.name)
        if tm.get("fmt") != 3:
            tma_problems.append("arg[%d] TMA fmt=%r != 3 (f32)"
                                % (i, tm.get("fmt")))
        if tm.get("gid") != i:
            tma_problems.append("arg[%d] TMA gid=%r != %d"
                                % (i, tm.get("gid"), i))
        p1, p2, p3 = tm.get("p1"), tm.get("p2"), tm.get("p3")
        if i == 1:
            if p1 != [AB2B_W2_WIDTH, AB2B_W2_B_TENSOR_ROWS, 1]:
                tma_problems.append("B arg[%d] P1=%r != [512,8,1]"
                                    % (i, p1))
            if p2 != [AB2B_W2_WIDTH, AB2B_W2_B_TENSOR_ROWS, 1, 1]:
                tma_problems.append("B arg[%d] P2=%r != [512,8,1,1]"
                                    % (i, p2))
            if p3 != [AB2B_W2_WIDTH, AB2B_W2_B_BOX_ROWS, 1, 1]:
                tma_problems.append("B arg[%d] P3=%r != [512,8,1,1]"
                                    % (i, p3))
            if isinstance(p3, list) and len(p3) >= 2:
                b_box_bytes = p3[0] * p3[1] * 4
                if b_box_bytes != AB2B_W2_B_BOX_BYTES:
                    tma_problems.append(
                        "B box bytes %d != 512*8*4 = 0x4000"
                        % b_box_bytes)
                b_end = AB2B_W2_B_WINDOW_START + b_box_bytes
                if b_end != AB2B_W2_B_WINDOW_END:
                    tma_problems.append(
                        "B window end %#x != %#x"
                        % (b_end, AB2B_W2_B_WINDOW_END))
                if (AB2B_W2_B_WINDOW_START
                        < AB2B_W2_C_WINDOW_END):
                    tma_problems.append(
                        "B window start %#x overlaps/precedes C window end %#x"
                        % (AB2B_W2_B_WINDOW_START,
                           AB2B_W2_C_WINDOW_END))
                if (AB2B_W2_A_WINDOW_END > AB2B_W2_C_WINDOW_START
                        or AB2B_W2_C_WINDOW_END > AB2B_W2_B_WINDOW_START):
                    tma_problems.append(
                        "window layout must be A [0x0,0x800), C [0x4000,"
                        "0x4800), B [0x8000,0xC000)")
                if b_end > AB2B_W2_SHARED:
                    tma_problems.append(
                        "B window end %#x exceeds shared %#x"
                        % (b_end, AB2B_W2_SHARED))
        else:
            if p1 != [AB2B_W2_WIDTH, 1, 1]:
                tma_problems.append("arg[%d] P1=%r != [512,1,1]"
                                    % (i, p1))
            if p2 != [AB2B_W2_WIDTH, AB2B_W2_A_C_ROWS, 1, 1]:
                tma_problems.append("arg[%d] P2=%r != [512,8,1,1]"
                                    % (i, p2))
            if p3 != [AB2B_W2_WIDTH, 1, 1, 1]:
                tma_problems.append("arg[%d] P3=%r != [512,1,1,1]"
                                    % (i, p3))
    if names != ["a", "b", "c"]:
        tma_problems.append("TMA buffers %r != ['a','b','c']" % (names,))
    if tma_problems:
        fail("PLAN_AB2B_W2_TMA", "; ".join(tma_problems), "tma")

    u32_problems: List[str] = []
    for i in (3, 4, 5):
        pa = parsed[i] if i < len(parsed) else None
        if pa is None:
            u32_problems.append("arg[%d] missing" % i)
        elif pa.kind != 1 or pa.ptype != 0 or pa.size != 4:
            u32_problems.append("arg[%d] %r is not a u32 scalar "
                                "(kind=u32,size=4,ptype=0)"
                                % (i, pa.spec))
        elif pa.spec != "u32:0":
            u32_problems.append("arg[%d] %r must be the literal u32:0"
                                % (i, pa.spec))
    if u32_problems:
        fail("PLAN_AB2B_W2_U32", "; ".join(u32_problems), "u32")

    buf_problems: List[str] = []
    if len(names) == 3 and len(set(names)) != 3:
        buf_problems.append("TMA buffers %r must be distinct" % (names,))
    for i, name in enumerate(names):
        if not name:
            continue
        if name not in bufs:
            buf_problems.append("arg[%d] buffer %r is not declared"
                                % (i, name))
        elif bufs[name] < AB2A_PLAN_BUFFER_BYTES:
            buf_problems.append("buffer %r size=%d < required %d"
                                % (name, bufs[name],
                                   AB2A_PLAN_BUFFER_BYTES))
    for name in ("ab", "c"):
        need = (AB2A_PARENT_BUFFER_BYTES if name == "ab"
                else AB2A_PLAN_BUFFER_BYTES)
        if name not in bufs:
            buf_problems.append("buffer %r is not declared" % name)
        elif bufs[name] < need:
            buf_problems.append("buffer %r size=%d < required %d"
                                % (name, bufs[name], need))
    if buf_problems:
        fail("PLAN_AB2B_W2_BUFFER", "; ".join(buf_problems), "buffer")

    launch_problems: List[str] = []
    if nd.block != (AB2B_W2_WIDTH, 1, 1):
        launch_problems.append("block=%s != [512,1,1]"
                               % (list(nd.block),))
    if nd.dispatch != (AB2B_W2_DISPATCH, 1, 1):
        launch_problems.append("dispatch=%s != [2,1,1]"
                               % (list(nd.dispatch),))
    if nd.grid != (1, 1, 1):
        launch_problems.append("grid=%s != [1,1,1] (single launch)"
                               % (list(nd.grid),))
    if nd.traversal != 0:
        launch_problems.append("traversal=%d != 0" % nd.traversal)
    if nd.shared != AB2B_W2_SHARED:
        launch_problems.append("shared=%#x != 0x20000"
                               % (nd.shared,))
    if launch_problems:
        fail("PLAN_AB2B_W2_LAUNCH", "; ".join(launch_problems), "launch")

    lines = []
    for raw in plan_text.splitlines():
        s = raw.split("#", 1)[0].strip()
        if s:
            lines.append(s)
    expected_lines = [
        "buf ab %d zero" % AB2A_PARENT_BUFFER_BYTES,
        "subbuf a ab 0 %d" % AB2A_PLAN_BUFFER_BYTES,
        "subbuf b ab %d %d" % (AB2A_PLAN_BUFFER_BYTES,
                               AB2A_PLAN_BUFFER_BYTES),
        "buf c %d zero" % AB2A_PLAN_BUFFER_BYTES,
        "node n0 %s %s %s %s"
        % (AB2B_W2_ELF_TOKEN, AB2B_W2_KERNEL,
           " ".join(AB2B_W2_ARGS), AB2B_W2_LAUNCH),
    ]
    layout_problems: List[str] = []
    if lines != expected_lines:
        layout_problems.append(
            "plan semantic lines differ from the reviewed 5-line AB2b-W2 "
            "layout (B box rows=8, B window 0x8000, K=1, dispatch=2; got %d "
            "lines)" % len(lines))
    if nd.id != "n0":
        layout_problems.append("node id %r != 'n0'" % nd.id)
    if nd.elf != AB2B_W2_ELF_TOKEN:
        layout_problems.append("node ELF token %r != %r"
                               % (nd.elf, AB2B_W2_ELF_TOKEN))
    if nd.deps:
        layout_problems.append("node deps %r must be empty" % nd.deps)
    if layout_problems:
        fail("PLAN_AB2B_W2_LAYOUT", "; ".join(layout_problems), "layout")


def _tma_ab2b_w3_plan_node_check(nd: PlanNode,
                                 parsed: Sequence[Optional[PlanArg]],
                                 bufs: Dict[str, int],
                                 report: Report,
                                 plan_text: str) -> None:
    """Exact plan contract for P2-AB2b-W3 (shares the W2 ELF/geometry).

    W3 reuses the exact W2 ELF byte-for-byte and the exact 5 semantic plan
    lines; only the header/marker and plan SHA differ.  Run the reviewed W2
    structural checker into a scratch report and re-emit every finding under
    the W3 non-waivable codes, so a W3 plan can never surface PLAN_AB2B_W2_*
    and a plan-SHA waiver can never hide a W3 structural error.  Exact W3
    plan/ELF binding is enforced by the caller.
    """
    scratch = Report("<w3-plan-node>", "plan", True)
    _tma_ab2b_w2_plan_node_check(nd, parsed, bufs, scratch, plan_text)
    for f in scratch.findings:
        code = f.code.replace("PLAN_AB2B_W2_", "PLAN_AB2B_W3_")
        msg = (f.message.replace("tma_probe_ab2b_w2_f32_plan",
                                 "tma_probe_ab2b_w3_f32_plan")
               .replace("AB2b-W2", "W3"))
        report.hard(code, msg, line=nd.line, kernel=nd.kernel,
                    key=(code, nd.id))


def _tma_ab2b_w4a_plan_node_check(nd: PlanNode,
                                 parsed: Sequence[Optional[PlanArg]],
                                 bufs: Dict[str, int],
                                 report: Report,
                                 plan_text: str) -> None:
    """Exact plan contract for P2-AB2b-W4a (dispatch=8, K=1, B box rows=8).

    W4a reuses the exact W2 ELF byte-for-byte and the exact 5 semantic plan
    lines except dispatch=8 in the launch line.  Exact ELF/plan SHA binding
    is enforced by the caller (shared W2 ELF 1b34824c…, plan c1a98975…).
    This structural gate survives any plan-SHA waiver: exactly 6 args
    (3 TMA descriptors + 3 u32:0 scalars); TMA gid 0/1/2; A/C boxes 512x1
    with tensor rows 8; B box/tensor rows 8 (box bytes 0x4000), B window
    [0x8000,0xC000) non-overlapping and strictly after C [0x4000,0x4800)
    and below shared 0x20000, A [0x0,0x800) unchanged; distinct buffers
    >= 16384 B (ab >= 32768 B); launch block=[512,1,1], dispatch=[8,1,1],
    grid=[1,1,1], traversal=0, shared=0x20000; and exactly the five
    reviewed semantic plan lines.  Violations are hard (PLAN_AB2B_W4A_*);
    device NOT RUN (2026-12-29).
    """
    def fail(code: str, msg: str, key: str) -> None:
        report.hard(
            code,
            "node %s: tma_probe_ab2b_w4a_f32_plan plan contract: %s"
            % (nd.id, msg),
            line=nd.line, kernel=nd.kernel, key=(key, nd.id))

    if len(nd.args) != 6:
        fail("PLAN_AB2B_W4A_ARGS",
             "kernel %s expects exactly 6 args (3 TMA descriptors + 3 u32 "
             "scalars), got %d" % (nd.kernel, len(nd.args)), "args")

    tma_problems: List[str] = []
    names: List[str] = []
    if len(parsed) < 6:
        tma_problems.append("fewer than 6 parsed args")
    for i in (0, 1, 2):
        pa = parsed[i] if i < len(parsed) else None
        if pa is None:
            tma_problems.append("arg[%d] failed to parse" % i)
            names.append("")
            continue
        if pa.kind != 6 or not pa.tma:
            tma_problems.append("arg[%d] %r is not a TMA descriptor (kind=6)"
                                % (i, pa.spec))
            names.append(pa.name if pa.kind == 6 else "")
            continue
        tm = pa.tma
        names.append(pa.name)
        if tm.get("fmt") != 3:
            tma_problems.append("arg[%d] TMA fmt=%r != 3 (f32)"
                                % (i, tm.get("fmt")))
        if tm.get("gid") != i:
            tma_problems.append("arg[%d] TMA gid=%r != %d"
                                % (i, tm.get("gid"), i))
        p1, p2, p3 = tm.get("p1"), tm.get("p2"), tm.get("p3")
        if i == 1:
            if p1 != [AB2B_W4A_WIDTH, AB2B_W4A_B_TENSOR_ROWS, 1]:
                tma_problems.append("B arg[%d] P1=%r != [512,8,1]"
                                    % (i, p1))
            if p2 != [AB2B_W4A_WIDTH, AB2B_W4A_B_TENSOR_ROWS, 1, 1]:
                tma_problems.append("B arg[%d] P2=%r != [512,8,1,1]"
                                    % (i, p2))
            if p3 != [AB2B_W4A_WIDTH, AB2B_W4A_B_BOX_ROWS, 1, 1]:
                tma_problems.append("B arg[%d] P3=%r != [512,8,1,1]"
                                    % (i, p3))
            if isinstance(p3, list) and len(p3) >= 2:
                b_box_bytes = p3[0] * p3[1] * 4
                if b_box_bytes != AB2B_W4A_B_BOX_BYTES:
                    tma_problems.append(
                        "B box bytes %d != 512*8*4 = 0x4000"
                        % b_box_bytes)
                b_end = AB2B_W4A_B_WINDOW_START + b_box_bytes
                if b_end != AB2B_W4A_B_WINDOW_END:
                    tma_problems.append(
                        "B window end %#x != %#x"
                        % (b_end, AB2B_W4A_B_WINDOW_END))
                if (AB2B_W4A_B_WINDOW_START
                        < AB2B_W4A_C_WINDOW_END):
                    tma_problems.append(
                        "B window start %#x overlaps/precedes C window end %#x"
                        % (AB2B_W4A_B_WINDOW_START,
                           AB2B_W4A_C_WINDOW_END))
                if (AB2B_W4A_A_WINDOW_END > AB2B_W4A_C_WINDOW_START
                        or AB2B_W4A_C_WINDOW_END
                        > AB2B_W4A_B_WINDOW_START):
                    tma_problems.append(
                        "window layout must be A [0x0,0x800), C [0x4000,"
                        "0x4800), B [0x8000,0xC000)")
                if b_end > AB2B_W4A_SHARED:
                    tma_problems.append(
                        "B window end %#x exceeds shared %#x"
                        % (b_end, AB2B_W4A_SHARED))
        else:
            if p1 != [AB2B_W4A_WIDTH, 1, 1]:
                tma_problems.append("arg[%d] P1=%r != [512,1,1]"
                                    % (i, p1))
            if p2 != [AB2B_W4A_WIDTH, AB2B_W4A_A_C_ROWS, 1, 1]:
                tma_problems.append("arg[%d] P2=%r != [512,8,1,1]"
                                    % (i, p2))
            if p3 != [AB2B_W4A_WIDTH, 1, 1, 1]:
                tma_problems.append("arg[%d] P3=%r != [512,1,1,1]"
                                    % (i, p3))
    if names != ["a", "b", "c"]:
        tma_problems.append("TMA buffers %r != ['a','b','c']" % (names,))
    if tma_problems:
        fail("PLAN_AB2B_W4A_TMA", "; ".join(tma_problems), "tma")

    u32_problems: List[str] = []
    for i in (3, 4, 5):
        pa = parsed[i] if i < len(parsed) else None
        if pa is None:
            u32_problems.append("arg[%d] missing" % i)
        elif pa.kind != 1 or pa.ptype != 0 or pa.size != 4:
            u32_problems.append("arg[%d] %r is not a u32 scalar "
                                "(kind=u32,size=4,ptype=0)"
                                % (i, pa.spec))
        elif pa.spec != "u32:0":
            u32_problems.append("arg[%d] %r must be the literal u32:0"
                                % (i, pa.spec))
    if u32_problems:
        fail("PLAN_AB2B_W4A_U32", "; ".join(u32_problems), "u32")

    buf_problems: List[str] = []
    if len(names) == 3 and len(set(names)) != 3:
        buf_problems.append("TMA buffers %r must be distinct" % (names,))
    for i, name in enumerate(names):
        if not name:
            continue
        if name not in bufs:
            buf_problems.append("arg[%d] buffer %r is not declared"
                                % (i, name))
        elif bufs[name] < AB2A_PLAN_BUFFER_BYTES:
            buf_problems.append("buffer %r size=%d < required %d"
                                % (name, bufs[name],
                                   AB2A_PLAN_BUFFER_BYTES))
    for name in ("ab", "c"):
        need = (AB2A_PARENT_BUFFER_BYTES if name == "ab"
                else AB2A_PLAN_BUFFER_BYTES)
        if name not in bufs:
            buf_problems.append("buffer %r is not declared" % name)
        elif bufs[name] < need:
            buf_problems.append("buffer %r size=%d < required %d"
                                % (name, bufs[name], need))
    if buf_problems:
        fail("PLAN_AB2B_W4A_BUFFER", "; ".join(buf_problems), "buffer")

    launch_problems: List[str] = []
    if nd.block != (AB2B_W4A_WIDTH, 1, 1):
        launch_problems.append("block=%s != [512,1,1]"
                               % (list(nd.block),))
    if nd.dispatch != (AB2B_W4A_DISPATCH, 1, 1):
        launch_problems.append("dispatch=%s != [8,1,1]"
                               % (list(nd.dispatch),))
    if nd.grid != (1, 1, 1):
        launch_problems.append("grid=%s != [1,1,1] (single launch)"
                               % (list(nd.grid),))
    if nd.traversal != 0:
        launch_problems.append("traversal=%d != 0" % nd.traversal)
    if nd.shared != AB2B_W4A_SHARED:
        launch_problems.append("shared=%#x != 0x20000"
                               % (nd.shared,))
    if launch_problems:
        fail("PLAN_AB2B_W4A_LAUNCH", "; ".join(launch_problems), "launch")

    lines = []
    for raw in plan_text.splitlines():
        s = raw.split("#", 1)[0].strip()
        if s:
            lines.append(s)
    expected_lines = [
        "buf ab %d zero" % AB2A_PARENT_BUFFER_BYTES,
        "subbuf a ab 0 %d" % AB2A_PLAN_BUFFER_BYTES,
        "subbuf b ab %d %d" % (AB2A_PLAN_BUFFER_BYTES,
                               AB2A_PLAN_BUFFER_BYTES),
        "buf c %d zero" % AB2A_PLAN_BUFFER_BYTES,
        "node n0 %s %s %s %s"
        % (AB2B_W4A_ELF_TOKEN, AB2B_W4A_KERNEL,
           " ".join(AB2B_W4A_ARGS), AB2B_W4A_LAUNCH),
    ]
    layout_problems: List[str] = []
    if lines != expected_lines:
        layout_problems.append(
            "plan semantic lines differ from the reviewed 5-line AB2b-W4a "
            "layout (B box rows=8, B window 0x8000, K=1, dispatch=8; got "
            "%d lines)" % len(lines))
    if nd.id != "n0":
        layout_problems.append("node id %r != 'n0'" % nd.id)
    if nd.elf != AB2B_W4A_ELF_TOKEN:
        layout_problems.append("node ELF token %r != %r"
                               % (nd.elf, AB2B_W4A_ELF_TOKEN))
    if nd.deps:
        layout_problems.append("node deps %r must be empty" % nd.deps)
    if layout_problems:
        fail("PLAN_AB2B_W4A_LAYOUT", "; ".join(layout_problems), "layout")


def _tma_ab2b_w4b_lite_plan_node_check(
        nd: PlanNode,
        parsed: Sequence[Optional[PlanArg]],
        bufs: Dict[str, int],
        report: Report,
        plan_text: str) -> None:
    """Exact plan contract for P2-AB2b-W4bLite (dispatch=2, K=2, B box2).

    Exact ELF/plan SHA binding is enforced by the caller (new W4b ELF
    9bda4e7d..., plan 258df66f...).  This structural gate survives any
    plan-SHA waiver: exactly 6 args (3 TMA descriptors + 3 u32:0 scalars);
    TMA gid 0/1/2; A/C boxes 512x1 with tensor rows 8 (unchanged); B
    P1/P2 = 512,8,1 / 512,8,1,1 and P3 = 512,2,1,1 (box bytes 512*2*4 =
    0x1000), B window [0x8000,0x9000) non-overlapping after C [0x4000,
    0x4800) and below shared 0x20000, A [0x0,0x800) unchanged; B max
    consumed tensor row under H1 = (dispatch-1)+(K-1) = 2 < 8; distinct
    buffers >= 16384 B (ab >= 32768 B); launch block=[512,1,1],
    dispatch=[2,1,1], grid=[1,1,1], traversal=0, shared=0x20000; and exactly
    the five reviewed semantic plan lines.  Violations are hard
    (PLAN_AB2B_W4B_*); device NOT RUN (2026-12-29).
    """
    def fail(code: str, msg: str, key: str) -> None:
        report.hard(
            code,
            "node %s: tma_probe_ab2b_w4b_lite_f32_plan plan contract: %s"
            % (nd.id, msg),
            line=nd.line, kernel=nd.kernel, key=(key, nd.id))

    if len(nd.args) != 6:
        fail("PLAN_AB2B_W4B_ARGS",
             "kernel %s expects exactly 6 args (3 TMA descriptors + 3 u32 "
             "scalars), got %d" % (nd.kernel, len(nd.args)), "args")

    tma_problems: List[str] = []
    names: List[str] = []
    if len(parsed) < 6:
        tma_problems.append("fewer than 6 parsed args")
    for i in (0, 1, 2):
        pa = parsed[i] if i < len(parsed) else None
        if pa is None:
            tma_problems.append("arg[%d] failed to parse" % i)
            names.append("")
            continue
        if pa.kind != 6 or not pa.tma:
            tma_problems.append("arg[%d] %r is not a TMA descriptor (kind=6)"
                                % (i, pa.spec))
            names.append(pa.name if pa.kind == 6 else "")
            continue
        tm = pa.tma
        names.append(pa.name)
        if tm.get("fmt") != 3:
            tma_problems.append("arg[%d] TMA fmt=%r != 3 (f32)"
                                % (i, tm.get("fmt")))
        if tm.get("gid") != i:
            tma_problems.append("arg[%d] TMA gid=%r != %d"
                                % (i, tm.get("gid"), i))
        p1, p2, p3 = tm.get("p1"), tm.get("p2"), tm.get("p3")
        if i == 1:
            if p1 != [AB2B_W4B_WIDTH, AB2B_W4B_B_TENSOR_ROWS, 1]:
                tma_problems.append("B arg[%d] P1=%r != [512,8,1]"
                                    % (i, p1))
            if p2 != [AB2B_W4B_WIDTH, AB2B_W4B_B_TENSOR_ROWS, 1, 1]:
                tma_problems.append("B arg[%d] P2=%r != [512,8,1,1]"
                                    % (i, p2))
            if p3 != [AB2B_W4B_WIDTH, AB2B_W4B_B_BOX_ROWS, 1, 1]:
                tma_problems.append("B arg[%d] P3=%r != [512,2,1,1]"
                                    % (i, p3))
            if isinstance(p3, list) and len(p3) >= 2:
                b_box_bytes = p3[0] * p3[1] * 4
                if b_box_bytes != AB2B_W4B_B_BOX_BYTES:
                    tma_problems.append(
                        "B box bytes %d != 512*2*4 = 0x1000"
                        % b_box_bytes)
                b_end = AB2B_W4B_B_WINDOW_START + b_box_bytes
                if b_end != AB2B_W4B_B_WINDOW_END:
                    tma_problems.append(
                        "B window end %#x != %#x"
                        % (b_end, AB2B_W4B_B_WINDOW_END))
                if (AB2B_W4B_B_WINDOW_START
                        < AB2B_W4B_C_WINDOW_END):
                    tma_problems.append(
                        "B window start %#x overlaps/precedes C window end %#x"
                        % (AB2B_W4B_B_WINDOW_START,
                           AB2B_W4B_C_WINDOW_END))
                if (AB2B_W4B_A_WINDOW_END > AB2B_W4B_C_WINDOW_START
                        or AB2B_W4B_C_WINDOW_END > AB2B_W4B_B_WINDOW_START):
                    tma_problems.append(
                        "window layout must be A [0x0,0x800), C [0x4000,"
                        "0x4800), B [0x8000,0x9000)")
                if b_end > AB2B_W4B_SHARED:
                    tma_problems.append(
                        "B window end %#x exceeds shared %#x"
                        % (b_end, AB2B_W4B_SHARED))
                if (AB2B_W4B_B_WINDOW_START
                        + (AB2B_W4B_B_BOX_ROWS - 1) * AB2B_W4B_WIDTH * 4
                        >= AB2B_W4B_B_WINDOW_START
                        + AB2B_W4B_B_TENSOR_ROWS * AB2B_W4B_WIDTH * 4):
                    tma_problems.append(
                        "B box window exceeds B tensor end")
        else:
            if p1 != [AB2B_W4B_WIDTH, 1, 1]:
                tma_problems.append("arg[%d] P1=%r != [512,1,1]"
                                    % (i, p1))
            if p2 != [AB2B_W4B_WIDTH, AB2B_W4B_A_C_ROWS, 1, 1]:
                tma_problems.append("arg[%d] P2=%r != [512,8,1,1]"
                                    % (i, p2))
            if p3 != [AB2B_W4B_WIDTH, 1, 1, 1]:
                tma_problems.append("arg[%d] P3=%r != [512,1,1,1]"
                                    % (i, p3))
    if names != ["a", "b", "c"]:
        tma_problems.append("TMA buffers %r != ['a','b','c']" % (names,))
    if tma_problems:
        fail("PLAN_AB2B_W4B_TMA", "; ".join(tma_problems), "tma")

    u32_problems: List[str] = []
    for i in (3, 4, 5):
        pa = parsed[i] if i < len(parsed) else None
        if pa is None:
            u32_problems.append("arg[%d] missing" % i)
        elif pa.kind != 1 or pa.ptype != 0 or pa.size != 4:
            u32_problems.append("arg[%d] %r is not a u32 scalar "
                                "(kind=u32,size=4,ptype=0)"
                                % (i, pa.spec))
        elif pa.spec != "u32:0":
            u32_problems.append("arg[%d] %r must be the literal u32:0"
                                % (i, pa.spec))
    if u32_problems:
        fail("PLAN_AB2B_W4B_U32", "; ".join(u32_problems), "u32")

    buf_problems: List[str] = []
    if len(names) == 3 and len(set(names)) != 3:
        buf_problems.append("TMA buffers %r must be distinct" % (names,))
    for i, name in enumerate(names):
        if not name:
            continue
        if name not in bufs:
            buf_problems.append("arg[%d] buffer %r is not declared"
                                % (i, name))
        elif bufs[name] < AB2A_PLAN_BUFFER_BYTES:
            buf_problems.append("buffer %r size=%d < required %d"
                                % (name, bufs[name],
                                   AB2A_PLAN_BUFFER_BYTES))
    for name in ("ab", "c"):
        need = (AB2A_PARENT_BUFFER_BYTES if name == "ab"
                else AB2A_PLAN_BUFFER_BYTES)
        if name not in bufs:
            buf_problems.append("buffer %r is not declared" % name)
        elif bufs[name] < need:
            buf_problems.append("buffer %r size=%d < required %d"
                                % (name, bufs[name], need))
    if buf_problems:
        fail("PLAN_AB2B_W4B_BUFFER", "; ".join(buf_problems), "buffer")

    launch_problems: List[str] = []
    if nd.block != (AB2B_W4B_WIDTH, 1, 1):
        launch_problems.append("block=%s != [512,1,1]"
                               % (list(nd.block),))
    if nd.dispatch != (AB2B_W4B_DISPATCH, 1, 1):
        launch_problems.append("dispatch=%s != [2,1,1]"
                               % (list(nd.dispatch),))
    if nd.grid != (1, 1, 1):
        launch_problems.append("grid=%s != [1,1,1] (single launch)"
                               % (list(nd.grid),))
    if nd.traversal != 0:
        launch_problems.append("traversal=%d != 0" % nd.traversal)
    if nd.shared != AB2B_W4B_SHARED:
        launch_problems.append("shared=%#x != 0x20000"
                               % (nd.shared,))
    if launch_problems:
        fail("PLAN_AB2B_W4B_LAUNCH", "; ".join(launch_problems), "launch")

    lines = []
    for raw in plan_text.splitlines():
        s = raw.split("#", 1)[0].strip()
        if s:
            lines.append(s)
    expected_lines = [
        "buf ab %d zero" % AB2A_PARENT_BUFFER_BYTES,
        "subbuf a ab 0 %d" % AB2A_PLAN_BUFFER_BYTES,
        "subbuf b ab %d %d" % (AB2A_PLAN_BUFFER_BYTES,
                               AB2A_PLAN_BUFFER_BYTES),
        "buf c %d zero" % AB2A_PLAN_BUFFER_BYTES,
        "node n0 %s %s %s %s"
        % (AB2B_W4B_ELF_TOKEN, AB2B_W4B_KERNEL,
           " ".join(AB2B_W4B_ARGS), AB2B_W4B_LAUNCH),
    ]
    layout_problems: List[str] = []
    if lines != expected_lines:
        layout_problems.append(
            "plan semantic lines differ from the reviewed 5-line AB2b-W4bLite "
            "layout (B box rows=2, B window 0x8000, K=2, dispatch=2; got %d "
            "lines)" % len(lines))
    if nd.id != "n0":
        layout_problems.append("node id %r != 'n0'" % nd.id)
    if nd.elf != AB2B_W4B_ELF_TOKEN:
        layout_problems.append("node ELF token %r != %r"
                               % (nd.elf, AB2B_W4B_ELF_TOKEN))
    if nd.deps:
        layout_problems.append("node deps %r must be empty" % nd.deps)
    if layout_problems:
        fail("PLAN_AB2B_W4B_LAYOUT", "; ".join(layout_problems), "layout")


def _is_gather_tma_kernel(kernel: str) -> bool:
    """True for the stock TMA gather kernel family (gather*TmaSt)."""
    return kernel.startswith("gather") and kernel.endswith("TmaSt")


def _tma_ab2b_m8n_plan_node_check(nd: PlanNode,
                                  parsed: Sequence[Optional[PlanArg]],
                                  bufs: Dict[str, int],
                                  report: Report,
                                  plan_text: str) -> None:
    """Exact plan contract for P2-AB2b-M8N (8 dispatch=1 nodes, B box rows=8).

    Risk-averse M8N form: exactly 8 plan nodes n0..n7 on one ELF, all using
    the unchanged AB2b-B8 192-word body (A/C box 512x1/tensor rows 8, B box
    rows=8 at window [0x8000,0xC000), dispatch=1, block 512, shared 0x20000,
    traversal=0).  Node d binds A/C row subbuffers a<d>/c<d> at ab+d*2048 /
    c+d*2048 (2048 B each) and all nodes share one B subbuffer b at
    ab+16384 (16384 B).  Exact ELF/plan SHA binding is enforced by the
    caller (M8N ELF fa430f55…, plan 4293a675…).  All violations are hard
    (PLAN_AB2B_M8N_*); device NOT RUN.
    """
    def fail(code: str, msg: str, key: str) -> None:
        report.hard(
            code,
            "node %s: tma_probe_ab2b_m8k8_f32_plan plan contract: %s"
            % (nd.id, msg),
            line=nd.line, kernel=nd.kernel, key=(key, nd.id))

    m = re.match(r"^n([0-9])$", nd.id)
    row = int(m.group(1)) if m and int(m.group(1)) < AB2B_M8N_NODE_COUNT \
        else None
    if row is None:
        fail("PLAN_AB2B_M8N_LAYOUT",
             "node id %r is not one of n0..n7" % nd.id, "row")
        row = 0

    if len(nd.args) != 6:
        fail("PLAN_AB2B_M8N_ARGS",
             "kernel %s expects exactly 6 args (3 TMA descriptors + 3 u32 "
             "scalars), got %d" % (nd.kernel, len(nd.args)), "args")

    tma_problems: List[str] = []
    names: List[str] = []
    if len(parsed) < 6:
        tma_problems.append("fewer than 6 parsed args")
    for i in (0, 1, 2):
        pa = parsed[i] if i < len(parsed) else None
        if pa is None:
            tma_problems.append("arg[%d] failed to parse" % i)
            names.append("")
            continue
        if pa.kind != 6 or not pa.tma:
            tma_problems.append("arg[%d] %r is not a TMA descriptor (kind=6)"
                                % (i, pa.spec))
            names.append(pa.name if pa.kind == 6 else "")
            continue
        tm = pa.tma
        names.append(pa.name)
        if tm.get("fmt") != 3:
            tma_problems.append("arg[%d] TMA fmt=%r != 3 (f32)"
                                % (i, tm.get("fmt")))
        if tm.get("gid") != i:
            tma_problems.append("arg[%d] TMA gid=%r != %d"
                                % (i, tm.get("gid"), i))
        p1, p2, p3 = tm.get("p1"), tm.get("p2"), tm.get("p3")
        if i == 1:
            if p1 != [AB2B_M8N_WIDTH, AB2B_M8N_B_TENSOR_ROWS, 1]:
                tma_problems.append("B arg[%d] P1=%r != [512,8,1]"
                                    % (i, p1))
            if p2 != [AB2B_M8N_WIDTH, AB2B_M8N_B_TENSOR_ROWS, 1, 1]:
                tma_problems.append("B arg[%d] P2=%r != [512,8,1,1]"
                                    % (i, p2))
            if p3 != [AB2B_M8N_WIDTH, AB2B_M8N_B_BOX_ROWS, 1, 1]:
                tma_problems.append("B arg[%d] P3=%r != [512,8,1,1]"
                                    % (i, p3))
            if isinstance(p3, list) and len(p3) >= 2:
                b_box_bytes = p3[0] * p3[1] * 4
                if b_box_bytes != AB2B_M8N_B_BOX_BYTES:
                    tma_problems.append(
                        "B box bytes %d != 512*8*4 = 0x4000"
                        % b_box_bytes)
                b_end = AB2B_M8N_B_WINDOW_START + b_box_bytes
                if b_end != AB2B_M8N_B_WINDOW_END:
                    tma_problems.append(
                        "B window end %#x != %#x"
                        % (b_end, AB2B_M8N_B_WINDOW_END))
                if (AB2B_M8N_B_WINDOW_START
                        < AB2B_M8N_C_WINDOW_END):
                    tma_problems.append(
                        "B window start %#x overlaps/precedes C window end %#x"
                        % (AB2B_M8N_B_WINDOW_START,
                           AB2B_M8N_C_WINDOW_END))
                if (AB2B_M8N_A_WINDOW_END > AB2B_M8N_C_WINDOW_START
                        or AB2B_M8N_C_WINDOW_END
                        > AB2B_M8N_B_WINDOW_START):
                    tma_problems.append(
                        "window layout must be A [0x0,0x800), C [0x4000,"
                        "0x4800), B [0x8000,0xC000)")
                if b_end > AB2B_M8N_SHARED:
                    tma_problems.append(
                        "B window end %#x exceeds shared %#x"
                        % (b_end, AB2B_M8N_SHARED))
        else:
            if p1 != [AB2B_M8N_WIDTH, 1, 1]:
                tma_problems.append("arg[%d] P1=%r != [512,1,1]"
                                    % (i, p1))
            if p2 != [AB2B_M8N_WIDTH, AB2B_M8N_A_C_ROWS, 1, 1]:
                tma_problems.append("arg[%d] P2=%r != [512,8,1,1]"
                                    % (i, p2))
            if p3 != [AB2B_M8N_WIDTH, 1, 1, 1]:
                tma_problems.append("arg[%d] P3=%r != [512,1,1,1]"
                                    % (i, p3))
    expected_names = ["a%d" % row, "b", "c%d" % row]
    if names != expected_names:
        tma_problems.append("node n%d TMA buffers %r != %r"
                            % (row, names, expected_names))
    if tma_problems:
        fail("PLAN_AB2B_M8N_TMA", "; ".join(tma_problems), "tma")

    u32_problems: List[str] = []
    for i in (3, 4, 5):
        pa = parsed[i] if i < len(parsed) else None
        if pa is None:
            u32_problems.append("arg[%d] missing" % i)
        elif pa.kind != 1 or pa.ptype != 0 or pa.size != 4:
            u32_problems.append("arg[%d] %r is not a u32 scalar "
                                "(kind=u32,size=4,ptype=0)"
                                % (i, pa.spec))
        elif pa.spec != "u32:0":
            u32_problems.append("arg[%d] %r must be the literal u32:0"
                                % (i, pa.spec))
    if u32_problems:
        fail("PLAN_AB2B_M8N_U32", "; ".join(u32_problems), "u32")

    buf_problems: List[str] = []
    for i, name in enumerate(expected_names):
        if not name:
            continue
        need = (AB2B_M8N_NODE_BYTES if i in (0, 2)
                else AB2B_M8N_B_BOX_BYTES)
        if name not in bufs:
            buf_problems.append("arg[%d] buffer %r is not declared"
                                % (i, name))
        elif bufs[name] < need:
            buf_problems.append("buffer %r size=%d < required %d"
                                % (name, bufs[name], need))
    for name, need in (("ab", AB2B_M8N_INPUT_BYTES),
                       ("b", AB2B_M8N_B_BOX_BYTES),
                       ("c", AB2B_M8N_C_BYTES)):
        if name not in bufs:
            buf_problems.append("buffer %r is not declared" % name)
        elif bufs[name] < need:
            buf_problems.append("buffer %r size=%d < required %d"
                                % (name, bufs[name], need))
    if buf_problems:
        fail("PLAN_AB2B_M8N_BUFFER", "; ".join(buf_problems), "buffer")

    launch_problems: List[str] = []
    if nd.block != (AB2B_M8N_WIDTH, 1, 1):
        launch_problems.append("block=%s != [512,1,1]"
                               % (list(nd.block),))
    if nd.dispatch != (AB2B_M8N_DISPATCH, 1, 1):
        launch_problems.append("dispatch=%s != [1,1,1]"
                               % (list(nd.dispatch),))
    if nd.grid != (1, 1, 1):
        launch_problems.append("grid=%s != [1,1,1] (single launch)"
                               % (list(nd.grid),))
    if nd.traversal != 0:
        launch_problems.append("traversal=%d != 0" % nd.traversal)
    if nd.shared != AB2B_M8N_SHARED:
        launch_problems.append("shared=%#x != 0x20000" % (nd.shared,))
    if launch_problems:
        fail("PLAN_AB2B_M8N_LAUNCH", "; ".join(launch_problems), "launch")

    lines = []
    for raw in plan_text.splitlines():
        s = raw.split("#", 1)[0].strip()
        if s:
            lines.append(s)
    expected_lines = _ab2b_m8n_expected_plan_lines(AB2B_M8N_ELF_TOKEN)
    layout_problems: List[str] = []
    if lines != expected_lines:
        layout_problems.append(
            "plan semantic lines differ from the reviewed 8-node M8N layout "
            "(28 lines: buf/subbuf rows, shared B at ab+16384, 8 nodes "
            "a<d>/b/c<d>; got %d lines)" % len(lines))
    if row is not None and nd.id != "n%d" % row:
        layout_problems.append("node id %r != 'n%d'" % (nd.id, row))
    if nd.elf != AB2B_M8N_ELF_TOKEN:
        layout_problems.append("node ELF token %r != %r"
                               % (nd.elf, AB2B_M8N_ELF_TOKEN))
    if nd.deps:
        layout_problems.append("node deps %r must be empty" % nd.deps)
    if layout_problems:
        fail("PLAN_AB2B_M8N_LAYOUT", "; ".join(layout_problems), "layout")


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


def _tma_ab2b_p0b2_plan_node_check(
        nd: PlanNode,
        parsed: Sequence[Optional[PlanArg]],
        bufs: Dict[str, int],
        report: Report,
        plan_text: str) -> None:
    """Exact plan contract for P2-AB2b-P0D-B8 (dispatch=2, K=2, B box8).

    Exact ELF/plan SHA binding is enforced by the caller (exact W4b-lite
    ELF 9bda4e7d reused, new plan b1ac99de...).  This structural gate survives any
    plan-SHA waiver: exactly 6 args (3 TMA descriptors + 3 u32:0 scalars);
    TMA gid 0/1/2; A/C boxes 512x1 with tensor rows 8 (unchanged); B
    P1/P2 = 512,8,1 / 512,8,1,1 and P3 = 512,8,1,1 (box bytes 512*8*4 =
    0x4000), B window [0x8000,0xC000) non-overlapping after C [0x4000,
    0x4800) and below shared 0x20000, A [0x0,0x800) unchanged; B max
    consumed tensor row under H1 = (dispatch-1)+(K-1) = 2 < 8 (max read
    end 0x9800 <= 0xC000); distinct
    buffers >= 16384 B (ab >= 32768 B); launch block=[512,1,1],
    dispatch=[2,1,1], grid=[1,1,1], traversal=0, shared=0x20000; and exactly
    the five reviewed semantic plan lines.  Violations are hard
    (PLAN_AB2B_P0B2_*); device NOT RUN (2026-12-29).
    """
    def fail(code: str, msg: str, key: str) -> None:
        report.hard(
            code,
            "node %s: tma_probe_ab2b_p0b2_f32_plan plan contract: %s"
            % (nd.id, msg),
            line=nd.line, kernel=nd.kernel, key=(key, nd.id))

    if len(nd.args) != 6:
        fail("PLAN_AB2B_P0B2_ARGS",
             "kernel %s expects exactly 6 args (3 TMA descriptors + 3 u32 "
             "scalars), got %d" % (nd.kernel, len(nd.args)), "args")

    tma_problems: List[str] = []
    names: List[str] = []
    if len(parsed) < 6:
        tma_problems.append("fewer than 6 parsed args")
    for i in (0, 1, 2):
        pa = parsed[i] if i < len(parsed) else None
        if pa is None:
            tma_problems.append("arg[%d] failed to parse" % i)
            names.append("")
            continue
        if pa.kind != 6 or not pa.tma:
            tma_problems.append("arg[%d] %r is not a TMA descriptor (kind=6)"
                                % (i, pa.spec))
            names.append(pa.name if pa.kind == 6 else "")
            continue
        tm = pa.tma
        names.append(pa.name)
        if tm.get("fmt") != 3:
            tma_problems.append("arg[%d] TMA fmt=%r != 3 (f32)"
                                % (i, tm.get("fmt")))
        if tm.get("gid") != i:
            tma_problems.append("arg[%d] TMA gid=%r != %d"
                                % (i, tm.get("gid"), i))
        p1, p2, p3 = tm.get("p1"), tm.get("p2"), tm.get("p3")
        if i == 1:
            if p1 != [AB2B_P0B2_WIDTH, AB2B_P0B2_B_TENSOR_ROWS, 1]:
                tma_problems.append("B arg[%d] P1=%r != [512,8,1]"
                                    % (i, p1))
            if p2 != [AB2B_P0B2_WIDTH, AB2B_P0B2_B_TENSOR_ROWS, 1, 1]:
                tma_problems.append("B arg[%d] P2=%r != [512,8,1,1]"
                                    % (i, p2))
            if p3 != [AB2B_P0B2_WIDTH, AB2B_P0B2_B_BOX_ROWS, 1, 1]:
                tma_problems.append("B arg[%d] P3=%r != [512,8,1,1]"
                                    % (i, p3))
            if isinstance(p3, list) and len(p3) >= 2:
                b_box_bytes = p3[0] * p3[1] * 4
                if b_box_bytes != AB2B_P0B2_B_BOX_BYTES:
                    tma_problems.append(
                        "B box bytes %d != 512*8*4 = 0x4000"
                        % b_box_bytes)
                b_end = AB2B_P0B2_B_WINDOW_START + b_box_bytes
                if b_end != AB2B_P0B2_B_WINDOW_END:
                    tma_problems.append(
                        "B window end %#x != %#x"
                        % (b_end, AB2B_P0B2_B_WINDOW_END))
                if (AB2B_P0B2_B_WINDOW_START
                        < AB2B_P0B2_C_WINDOW_END):
                    tma_problems.append(
                        "B window start %#x overlaps/precedes C window end %#x"
                        % (AB2B_P0B2_B_WINDOW_START,
                           AB2B_P0B2_C_WINDOW_END))
                if (AB2B_P0B2_A_WINDOW_END > AB2B_P0B2_C_WINDOW_START
                        or AB2B_P0B2_C_WINDOW_END > AB2B_P0B2_B_WINDOW_START):
                    tma_problems.append(
                        "window layout must be A [0x0,0x800), C [0x4000,"
                        "0x4800), B [0x8000,0xC000)")
                if b_end > AB2B_P0B2_SHARED:
                    tma_problems.append(
                        "B window end %#x exceeds shared %#x"
                        % (b_end, AB2B_P0B2_SHARED))
                if (AB2B_P0B2_B_WINDOW_START
                        + (AB2B_P0B2_B_BOX_ROWS - 1) * AB2B_P0B2_WIDTH * 4
                        >= AB2B_P0B2_B_WINDOW_START
                        + AB2B_P0B2_B_TENSOR_ROWS * AB2B_P0B2_WIDTH * 4):
                    tma_problems.append(
                        "B box window exceeds B tensor end")
                h1_end = (AB2B_P0B2_B_WINDOW_START
                          + ((AB2B_P0B2_DISPATCH - 1)
                             + (AB2B_P0B2_K - 1)) * AB2B_P0B2_WIDTH * 4
                          + AB2B_P0B2_WIDTH * 4)
                if h1_end > AB2B_P0B2_B_WINDOW_END:
                    tma_problems.append(
                        "H1 max read end %#x exceeds B window end %#x"
                        % (h1_end, AB2B_P0B2_B_WINDOW_END))
                if AB2B_P0B2_B_BOX_ROWS != 8:
                    tma_problems.append(
                        "B box rows %d != 8 (P0-D-safe requires box8)"
                        % AB2B_P0B2_B_BOX_ROWS)
        else:
            if i == 2:
                if p1 != [AB2B_P0B2_WIDTH, 2, 1]:
                    tma_problems.append("arg[%d] P1=%r != [512,2,1]"
                                        % (i, p1))
                if p2 != [AB2B_P0B2_WIDTH, AB2B_P0B2_A_C_ROWS, 1, 1]:
                    tma_problems.append("arg[%d] P2=%r != [512,8,1,1]"
                                        % (i, p2))
                if p3 != [AB2B_P0B2_WIDTH, 2, 1, 1]:
                    tma_problems.append("arg[%d] P3=%r != [512,2,1,1]"
                                        % (i, p3))
            else:
                if p1 != [AB2B_P0B2_WIDTH, 1, 1]:
                    tma_problems.append("arg[%d] P1=%r != [512,1,1]"
                                        % (i, p1))
                if p2 != [AB2B_P0B2_WIDTH, AB2B_P0B2_A_C_ROWS, 1, 1]:
                    tma_problems.append("arg[%d] P2=%r != [512,8,1,1]"
                                        % (i, p2))
                if p3 != [AB2B_P0B2_WIDTH, 1, 1, 1]:
                    tma_problems.append("arg[%d] P3=%r != [512,1,1,1]"
                                        % (i, p3))
    if names != ["a", "b", "c"]:
        tma_problems.append("TMA buffers %r != ['a','b','c']" % (names,))
    if tma_problems:
        fail("PLAN_AB2B_P0B2_TMA", "; ".join(tma_problems), "tma")

    u32_problems: List[str] = []
    for i in (3, 4, 5):
        pa = parsed[i] if i < len(parsed) else None
        if pa is None:
            u32_problems.append("arg[%d] missing" % i)
        elif pa.kind != 1 or pa.ptype != 0 or pa.size != 4:
            u32_problems.append("arg[%d] %r is not a u32 scalar "
                                "(kind=u32,size=4,ptype=0)"
                                % (i, pa.spec))
        elif pa.spec != "u32:0":
            u32_problems.append("arg[%d] %r must be the literal u32:0"
                                % (i, pa.spec))
    if u32_problems:
        fail("PLAN_AB2B_P0B2_U32", "; ".join(u32_problems), "u32")

    buf_problems: List[str] = []
    if len(names) == 3 and len(set(names)) != 3:
        buf_problems.append("TMA buffers %r must be distinct" % (names,))
    for i, name in enumerate(names):
        if not name:
            continue
        if name not in bufs:
            buf_problems.append("arg[%d] buffer %r is not declared"
                                % (i, name))
        elif bufs[name] < AB2A_PLAN_BUFFER_BYTES:
            buf_problems.append("buffer %r size=%d < required %d"
                                % (name, bufs[name],
                                   AB2A_PLAN_BUFFER_BYTES))
    for name in ("ab", "c"):
        need = (AB2A_PARENT_BUFFER_BYTES if name == "ab"
                else AB2A_PLAN_BUFFER_BYTES)
        if name not in bufs:
            buf_problems.append("buffer %r is not declared" % name)
        elif bufs[name] < need:
            buf_problems.append("buffer %r size=%d < required %d"
                                % (name, bufs[name], need))
    if buf_problems:
        fail("PLAN_AB2B_P0B2_BUFFER", "; ".join(buf_problems), "buffer")

    launch_problems: List[str] = []
    if nd.block != (AB2B_P0B2_WIDTH, 1, 1):
        launch_problems.append("block=%s != [512,1,1]"
                               % (list(nd.block),))
    if nd.dispatch != (AB2B_P0B2_DISPATCH, 1, 1):
        launch_problems.append("dispatch=%s != [2,1,1]"
                               % (list(nd.dispatch),))
    if nd.grid != (1, 1, 1):
        launch_problems.append("grid=%s != [1,1,1] (single launch)"
                               % (list(nd.grid),))
    if nd.traversal != 0:
        launch_problems.append("traversal=%d != 0" % nd.traversal)
    if nd.shared != AB2B_P0B2_SHARED:
        launch_problems.append("shared=%#x != 0x20000"
                               % (nd.shared,))
    if launch_problems:
        fail("PLAN_AB2B_P0B2_LAUNCH", "; ".join(launch_problems), "launch")

    lines = []
    for raw in plan_text.splitlines():
        s = raw.split("#", 1)[0].strip()
        if s:
            lines.append(s)
    expected_lines = [
        "buf ab %d zero" % AB2A_PARENT_BUFFER_BYTES,
        "subbuf a ab 0 %d" % AB2A_PLAN_BUFFER_BYTES,
        "subbuf b ab %d %d" % (AB2A_PLAN_BUFFER_BYTES,
                               AB2A_PLAN_BUFFER_BYTES),
        "buf c %d out" % AB2A_PLAN_BUFFER_BYTES,
        "node n0 %s %s %s %s"
        % (AB2B_P0B2_ELF_TOKEN, AB2B_P0B2_KERNEL,
           " ".join(AB2B_P0B2_ARGS), AB2B_P0B2_LAUNCH),
    ]
    layout_problems: List[str] = []
    if lines != expected_lines:
        layout_problems.append(
            "plan semantic lines differ from the reviewed 5-line AB2b-P0D-B8 "
            "layout (B box rows=8, B window 0x8000, K=2, dispatch=2; got %d "
            "lines)" % len(lines))
    if nd.id != "n0":
        layout_problems.append("node id %r != 'n0'" % nd.id)
    if nd.elf != AB2B_P0B2_ELF_TOKEN:
        layout_problems.append("node ELF token %r != %r"
                               % (nd.elf, AB2B_P0B2_ELF_TOKEN))
    if nd.deps:
        layout_problems.append("node deps %r must be empty" % nd.deps)
    if layout_problems:
        fail("PLAN_AB2B_P0B2_LAYOUT", "; ".join(layout_problems), "layout")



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
    plan_sha = sha
    report.sha256 = sha
    # Recorded device-failure plans are rejected fail-closed before any
    # baseline/waiver/template handling (P-L1 v1 and v2, notes §9.30/§9.31).
    if sha in DEVICE_FAILED_PLAN_SHA256:
        report.hard(
            "PLAN_PL1_DEVICE_FAILED",
            "plan sha256=%s is a recorded device-failure artifact: %s"
            % (sha, DEVICE_FAILED_PLAN_SHA256[sha]),
            key=("plan_device_failed_sha", sha))
    if sha in WITHDRAWN_PLAN_SHA256:
        report.hard(
            "PLAN_WITHDRAWN",
            "plan sha256=%s was withdrawn before any device run: %s"
            % (sha, WITHDRAWN_PLAN_SHA256[sha]),
            key=("plan_withdrawn_sha", sha))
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

    # kc-guard3 (2026-12-24): P2 E1 pure-VMEM counted-copy probe.  The generic
    # plan grammar accepts count9 / truncated / wrong-order / TMA-injected
    # variants; E1 has exactly three reviewed plan bytes.  Any E1-marked plan
    # outside that set is rejected before parsing, so a truncated plan that
    # loses its node line cannot slip through as an empty/valid plan.
    if (any(marker in text for marker in E1_VMEM_LOOP_PLAN_MARKERS)
            and plan_sha not in E1_VMEM_LOOP_PLAN_SHA256):
        report.hard(
            "PLAN_E1_VMEM_SHA",
            "plan mentions the E1 pure-VMEM probe but sha256=%s is not one of "
            "the three exact reviewed plans (%s); count9, out-cap4, truncated, "
            "wrong-order-arg and TMA variants are rejected (device NOT RUN, "
            "review notes/xmnpu-guard-review-e1-vmem-loop.md)"
            % (plan_sha,
               ", ".join("%s(count=%d)" % (k[:8], v) for k, v in
                         sorted(E1_VMEM_LOOP_PLAN_COUNT_BY_SHA256.items()))),
            key=("plan_e1_vmem_sha_marker", plan_sha))

    # kc-guard4 (2026-12-28): P2-TMA-Probe-A candidate A.  Any plan that
    # mentions the Probe-A marker must have exactly the one reviewed plan
    # sha256 (B box rows=2, dispatch=1, exact AB2a ELF); a mutated/truncated
    # probe plan is rejected before parsing.  Device NOT RUN.
    if (TMA_PROBE_A_MARKER in text
            and plan_sha != TMA_PROBE_A_PLAN_SHA256):
        report.hard(
            "PLAN_TMA_PROBE_A_SHA",
            "plan mentions the P2-TMA-Probe-A marker but sha256=%s != pinned "
            "%r (only the exact reviewed candidate-A plan for the exact AB2a "
            "ELF %s… is allowed; B box rows=2, dispatch=1; device NOT RUN)"
            % (plan_sha, TMA_PROBE_A_PLAN_SHA256,
               TMA_PROBE_A_ELF_SHA256[:8]),
            key=("plan_tma_probe_a_sha_marker", plan_sha))

    # kc-elem (2026-12-28): P2-AB2b-B8.  Any plan that mentions the B8
    # marker must have exactly the one reviewed plan sha256 (B box rows=8,
    # B window 0x8000, K=8 static unroll, dispatch=1, exact B8 ELF); a
    # mutated/truncated probe plan is rejected before parsing.  Device NOT
    # RUN; the plan is NOT enrolled in BASELINE_PLAN_SHA256 and all
    # PLAN_AB2B_B8_* codes are non-waivable.
    if (AB2B_B8_MARKER in text
            and plan_sha != AB2B_B8_PLAN_SHA256):
        report.hard(
            "PLAN_AB2B_B8_SHA",
            "plan mentions the P2-AB2b-B8 marker but sha256=%s != pinned %r "
            "(only the exact reviewed AB2b-B8 plan for the exact B8 ELF %s… "
            "is allowed; B box rows=8, B window 0x8000, dispatch=1; device "
            "NOT RUN)"
            % (plan_sha, AB2B_B8_PLAN_SHA256,
               AB2B_B8_ELF_SHA256[:8]),
            key=("plan_ab2b_b8_sha_marker", plan_sha))

    # 2026-12-29: P2-AB2b-P0B.  The C-box2 plan-only probe on the exact B8
    # ELF: marker/exact plan SHA discipline like B8; device NOT RUN.
    if (AB2B_P0B_MARKER in text and AB2B_P0B2_MARKER not in text
            and plan_sha != AB2B_P0B_PLAN_SHA256):
        report.hard(
            "PLAN_AB2B_P0B_SHA",
            "plan mentions the P2-AB2b-P0B marker but sha256=%s != pinned "
            "%r (only the exact reviewed AB2b-P0B plan for the exact B8 ELF "
            "%s… is allowed; C box rows=2, B box rows=8, dispatch=1; "
            "device NOT RUN)"
            % (plan_sha, AB2B_P0B_PLAN_SHA256,
               AB2B_P0B_ELF_SHA256[:8]),
            key=("plan_ab2b_p0b_sha_marker", plan_sha))

    # 2026-12-29: P2-AB2b-P0B2.  Plan-only C box 1 -> 2 on reused W4b ELF.
    if (AB2B_P0B2_MARKER in text
            and plan_sha != AB2B_P0B2_PLAN_SHA256):
        report.hard(
            "PLAN_AB2B_P0B2_SHA",
            "plan mentions the P2-AB2b-P0B2 marker but sha256=%s != pinned "
            "%r (only the exact reviewed AB2b-P0B2 plan for the reused W4b "
            "ELF %s… is allowed; C box rows=2, buffer out, dispatch=2, "
            "K=2; device NOT RUN)"
            % (plan_sha, AB2B_P0B2_PLAN_SHA256,
               AB2B_P0B2_ELF_SHA256[:8]),
            key=("plan_ab2b_p0b2_sha_marker", plan_sha))

    # 2026-12-29: P2-AB2b-Dispatch4.  Plan-only C box1 + dispatch=4 on reused
    # W4b ELF; marker/exact plan SHA discipline like P0B2.
    if (AB2B_DISPATCH4_MARKER in text
            and plan_sha != AB2B_DISPATCH4_PLAN_SHA256):
        report.hard(
            "PLAN_AB2B_DISPATCH4_SHA",
            "plan mentions the P2-AB2b-Dispatch4 marker but sha256=%s != "
            "pinned %r (only the exact reviewed Dispatch4 plan for the reused "
            "W4b ELF %s… is allowed; C box rows=1, dispatch=4, K=2; device "
            "NOT RUN)"
            % (plan_sha, AB2B_DISPATCH4_PLAN_SHA256,
               AB2B_DISPATCH4_ELF_SHA256[:8]),
            key=("plan_ab2b_dispatch4_sha_marker", plan_sha))

    # P2-AB2b-M8N: same marker/exact-SHA discipline as B8.  The 8-node plan
    # (28 semantic lines) and all PLAN_AB2B_M8N_* codes are non-waivable.
    if (AB2B_M8N_MARKER in text
            and plan_sha != AB2B_M8N_PLAN_SHA256):
        report.hard(
            "PLAN_AB2B_M8N_SHA",
            "plan mentions the P2-AB2b-M8N marker but sha256=%s != pinned %r "
            "(only the exact reviewed 8-node M8N plan for the exact M8N ELF "
            "%s… is allowed; B box rows=8, B window 0x8000, dispatch=1 per "
            "node; device NOT RUN)"
            % (plan_sha, AB2B_M8N_PLAN_SHA256,
               AB2B_M8N_ELF_SHA256[:8]),
            key=("plan_ab2b_m8n_sha_marker", plan_sha))
    # kc-elem (2026-12-29): P2-AB2b-W2.  Any plan that mentions the W2
    # marker must have exactly the one reviewed plan sha256 (B box rows=8,
    # B window 0x8000, K=1 single round, dispatch=2, exact W2 ELF); a
    # mutated/truncated probe plan is rejected before parsing.  Device NOT
    # RUN; the plan is NOT enrolled in BASELINE_PLAN_SHA256 and all
    # PLAN_AB2B_W2_* codes are non-waivable.
    if (AB2B_W2_MARKER in text
            and plan_sha != AB2B_W2_PLAN_SHA256):
        report.hard(
            "PLAN_AB2B_W2_SHA",
            "plan mentions the P2-AB2b-W2 marker but sha256=%s != pinned %r "
            "(only the exact reviewed AB2b-W2 plan for the exact W2 ELF %s… "
            "is allowed; B box rows=8, B window 0x8000, K=1, dispatch=2; "
            "device NOT RUN)"
            % (plan_sha, AB2B_W2_PLAN_SHA256,
               AB2B_W2_ELF_SHA256[:8]),
            key=("plan_ab2b_w2_sha_marker", plan_sha))

    # 2026-12-29: P2-AB2b-W3.  Any plan that mentions the W3 marker must
    # have exactly the one reviewed W3 plan sha256.  The ELF is the exact
    # W2 ELF (shared SHA; ELF-SHA mapping stays uniquely W2); W3 is the
    # distinct plan contract, selected here by marker + plan SHA, with all
    # PLAN_AB2B_W3_* codes non-waivable.  Device NOT RUN.
    if (AB2B_W3_MARKER in text
            and plan_sha != AB2B_W3_PLAN_SHA256):
        report.hard(
            "PLAN_AB2B_W3_SHA",
            "plan mentions the P2-AB2b-W3 marker but sha256=%s != pinned %r "
            "(only the exact reviewed AB2b-W3 plan for the shared W2 ELF %s… "
            "is allowed; nonlinear sentinel, dispatch=2, K=1, out[0:4096] "
            "compare; device NOT RUN)"
            % (plan_sha, AB2B_W3_PLAN_SHA256,
               AB2B_W3_ELF_SHA256[:8]),
            key=("plan_ab2b_w3_sha_marker", plan_sha))

    # 2026-12-29: P2-AB2b-W4a.  Any plan that mentions the W4a marker must
    # have exactly the one reviewed W4a plan sha256.  The ELF is the exact
    # W2 ELF (shared SHA; ELF-SHA mapping stays uniquely W2); W4a is a
    # distinct plan contract, selected here by marker + plan SHA, with all
    # PLAN_AB2B_W4A_* codes non-waivable.  Device NOT RUN.
    if (AB2B_W4A_MARKER in text
            and plan_sha != AB2B_W4A_PLAN_SHA256):
        report.hard(
            "PLAN_AB2B_W4A_SHA",
            "plan mentions the P2-AB2b-W4a marker but sha256=%s != pinned %r "
            "(only the exact reviewed AB2b-W4a plan for the shared W2 ELF %s… "
            "is allowed; dispatch=8, K=1, full 8-row out[0:16384] compare; "
            "device NOT RUN)"
            % (plan_sha, AB2B_W4A_PLAN_SHA256,
               AB2B_W4A_ELF_SHA256[:8]),
            key=("plan_ab2b_w4a_sha_marker", plan_sha))

    # 2026-12-29: P2-AB2b-W4bLite.  Any plan that mentions the W4b marker must
    # have exactly the one reviewed W4b plan sha256.  W4b has its own NEW K=2
    # ELF (independent ELF SHA -> template contract mapping); all
    # PLAN_AB2B_W4B_* codes are non-waivable.  Device NOT RUN.
    if (AB2B_W4B_MARKER in text
            and plan_sha != AB2B_W4B_PLAN_SHA256):
        report.hard(
            "PLAN_AB2B_W4B_SHA",
            "plan mentions the P2-AB2b-W4bLite marker but sha256=%s != pinned "
            "%r (only the exact reviewed AB2b-W4bLite plan for the exact W4b "
            "ELF %s… is allowed; B box rows=2, B window 0x8000, K=2, "
            "dispatch=2, out[0:4096] compare; device NOT RUN)"
            % (plan_sha, AB2B_W4B_PLAN_SHA256,
               AB2B_W4B_ELF_SHA256[:8]),
            key=("plan_ab2b_w4b_sha_marker", plan_sha))

    # 2026-12-29 (Q93 correction): each P2-AB2b-P0A variant has its own NEW
    # plan (new ELF filename + P0-A marker + plan contract), so a P0-A
    # marker in the text must match that variant's pinned plan SHA.  A single
    # marker is required (two markers are ambiguous/foreign).  All
    # PLAN_AB2B_P0A_* codes are non-waivable.  Device NOT RUN; V2 DEFERRED.
    p0a_marker_variants = [
        v for v in AB2B_P0A_VARIANT_NAMES
        if AB2B_P0A_MARKERS[v] in text]
    if p0a_marker_variants:
        p0a_expected_shas = {
            v: AB2B_P0A_PLAN_SHA256[v] for v in p0a_marker_variants}
        if (len(p0a_marker_variants) != 1
                or plan_sha != p0a_expected_shas[p0a_marker_variants[0]]):
            report.hard(
                "PLAN_AB2B_P0A_SHA",
                "plan mentions P2-AB2b-P0A marker(s) %s but sha256=%s does "
                "not equal the pinned NEW per-variant plan SHA %r (Q93: new "
                "ELF filename -> new plan; B8 plan 97540bcb… is NOT reused; "
                "device NOT RUN)"
                % (",".join(p0a_marker_variants), plan_sha,
                   p0a_expected_shas),
                key=("plan_ab2b_p0a_sha_marker", plan_sha))

    # 2026-12-29: P2-AB2b-P0D-B8.  Plan-only B box rows 2 -> 8 on the exact
    # W4b-lite ELF: marker/exact plan SHA discipline; all PLAN_AB2B_P0D_B8_*
    # codes are non-waivable.  Device NOT RUN.
    if (AB2B_P0D_B8_MARKER in text
            and plan_sha != AB2B_P0D_B8_PLAN_SHA256):
        report.hard(
            "PLAN_AB2B_P0D_B8_SHA",
            "plan mentions the P2-AB2b-P0D-B8 marker but sha256=%s != pinned "
            "%r (only the exact reviewed P0-D plan for the reused W4b-lite "
            "ELF %s… is allowed; B box rows=8, B window [0x8000,0xC000), "
            "dispatch=2, K=2; device NOT RUN)"
            % (plan_sha, AB2B_P0D_B8_PLAN_SHA256,
               AB2B_P0D_B8_ELF_SHA256[:8]),
            key=("plan_ab2b_p0d_b8_sha_marker", plan_sha))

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
        # A device-FAILED ELF stays rejected in every plan context, regardless
        # of --allow-waiver / --template-policy / kernel metadata.
        sha = _cached_sha(resolved)
        if sha in DEVICE_FAILED_ELF_SHA256:
            report.hard(
                "PLAN_PL1_DEVICE_FAILED",
                "node %s: kernel %s references device-FAILED ELF %s "
                "(sha256=%s): %s"
                % (nd.id, nd.kernel, os.path.basename(resolved), sha,
                   DEVICE_FAILED_ELF_SHA256[sha]),
                line=nd.line, kernel=nd.kernel,
                key=("plan_device_failed", nd.id, sha))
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
        # task-101: unbanded large-R tile_reduce nodes are fail-closed.
        # The 2026-12-22 device run showed R=600 single tile_reduce FAILs
        # (rb2_sum_f32); MAX_R_PER_NODE=7 in xmnpu_reduce_anyd (banded plans
        # use rows<=4 / dispatch<=7).  GC tile ops name nodes
        # n<idx>_tile_reduce; reject under every waiver/template mode.
        if (nd.id == "tile_reduce" or nd.id.endswith("_tile_reduce")) \
                and nd.dispatch[0] > TILE_REDUCE_MAX_DISPATCH:
            report.hard(
                "PLAN_TILE_REDUCE_DISPATCH",
                "node %s: tile_reduce dispatch[0]=%d exceeds device-verified "
                "limit %d (large-R unbanded tile_reduce kernel; use the "
                "banded plan from xmnpu_reduce_anyd.py / row fallback)"
                % (nd.id, nd.dispatch[0], TILE_REDUCE_MAX_DISPATCH),
                line=nd.line, kernel=nd.kernel,
                key=("tile_reduce_dispatch", nd.id))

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

        # ---- task-93: P-L2a v2a tma_loop_v2a probe plan contract --------
        # Pinned to the exact reviewed ELF digest (3c46ba06…); tampered/
        # copied ELFs with the same kernel name fail validate_elf and do not
        # reach this hook.
        if (nd.kernel == TMA_LOOP_V2A_KERNEL
                and _cached_sha(resolved) == TMA_LOOP_V2A_SHA256):
            if (not TMA_LOOP_V2A_PLAN_SHA256
                    or plan_sha != TMA_LOOP_V2A_PLAN_SHA256):
                report.hard(
                    "PLAN_TMA_LOOP_V2A_SHA",
                    "node %s: tma_loop_v2a plan sha256=%s != pinned %r "
                    "(only the corrected exact plan for ELF %s… is allowed; "
                    "old plan 3cc7c0dd… is withdrawn)"
                    % (nd.id, plan_sha, TMA_LOOP_V2A_PLAN_SHA256,
                       TMA_LOOP_V2A_SHA256[:8]),
                    line=nd.line, kernel=nd.kernel,
                    key=("plan_tma_loop_v2a_sha", nd.id))
            _tma_loop_v2a_plan_node_check(nd, parsed, bufs, report)

        # ---- task-105: P-L2a v3a tma_loop_v3a probe plan contract --------
        # RETIRED 2026-12-22 21:50: 7d922e37… (plan 1355c70c…) device-FAILED
        # (runner rc=8, StreamSync=14/DeviceSync=14, no output; control PASS;
        # notes §9.44).  Both digests are rejected via DEVICE_FAILED_*
        # (validate_elf / validate_plan) and the contract is no longer
        # registered.  This hook and _tma_loop_v3a_plan_node_check are kept
        # only as forensic references for synthetic tamper tests.
        if (nd.kernel == TMA_LOOP_V3A_KERNEL
                and _cached_sha(resolved) == TMA_LOOP_V3A_SHA256):
            if (not TMA_LOOP_V3A_PLAN_SHA256
                    or plan_sha != TMA_LOOP_V3A_PLAN_SHA256):
                report.hard(
                    "PLAN_TMA_LOOP_V3A_SHA",
                    "node %s: tma_loop_v3a plan sha256=%s != pinned %r "
                    "(only the exact reviewed plan for ELF %s… is allowed)"
                    % (nd.id, plan_sha, TMA_LOOP_V3A_PLAN_SHA256,
                       TMA_LOOP_V3A_SHA256[:8]),
                    line=nd.line, kernel=nd.kernel,
                    key=("plan_tma_loop_v3a_sha", nd.id))
            _tma_loop_v3a_plan_node_check(nd, parsed, bufs, report)

        # ---- task-105 item3: P-G1 gemm_probe_f32 probe RETIRED ----------
        # 9b1b771b… (plans 463ccf1e…/7749646a…/29fbb9ae…) device-FAILED on
        # the approved count=1 single window 2026-12-23 08:14 (runner rc=8,
        # LaunchGraphAsync=0 then StreamSync=10/DeviceSync=10 3806.604 ms, no
        # output; device healthy; K=2/3 never run but frozen with the same
        # ELF; notes §9.45).  Both digests are rejected via DEVICE_FAILED_*
        # (validate_elf / validate_plan) and the contract is no longer
        # registered.  This hook and _gemm_probe_plan_node_check are kept
        # only as forensic references for synthetic tamper tests.
        if (nd.kernel == GEMM_PROBE_KERNEL
                and _cached_sha(resolved) == GEMM_PROBE_SHA256):
            expected_k = GEMM_PROBE_PLAN_COUNT_BY_SHA256.get(plan_sha)
            if expected_k is None:
                report.hard(
                    "PLAN_GEMM_PROBE_SHA",
                    "node %s: gemm_probe_f32 plan sha256=%s is not one of the "
                    "retired pinned plans (%s; device FAILED 2026-12-23 08:14; "
                    "notes §9.45)"
                    % (nd.id, plan_sha,
                       ", ".join("K=%d:%s…" % (k, v[:8]) for k, v
                                 in sorted(GEMM_PROBE_PLAN_SHA256_BY_COUNT.items()))),
                    line=nd.line, kernel=nd.kernel,
                    key=("plan_gemm_probe_sha", nd.id))
            _gemm_probe_plan_node_check(nd, parsed, bufs, report,
                                        expected_count=expected_k)

        # ---- kc-guard3: P-G1-S1i fixed independent 8-row probe ----------
        # Device NOT RUN (review 2026-12-24; guard §9.61).  Exact-SHA plan
        # binding plus a non-waivable structural check; a plan-SHA waiver
        # must never hide the 4-arg/TMA/buffer/launch contract.
        if (nd.kernel == S1I_KERNEL
                and _cached_sha(resolved) == S1I_ELF_SHA256):
            if plan_sha != S1I_PLAN_SHA256:
                report.hard(
                    "PLAN_GEMM_STATIC_S1I_SHA",
                    "node %s: gemm_probe_static_s1i_f32 plan sha256=%s != "
                    "pinned %r (only the exact reviewed plan for ELF %s… "
                    "is allowed; device NOT RUN)"
                    % (nd.id, plan_sha, S1I_PLAN_SHA256,
                       S1I_ELF_SHA256[:8]),
                    line=nd.line, kernel=nd.kernel,
                    key=("plan_gemm_static_s1i_sha", nd.id))
            _s1i_plan_node_check(nd, parsed, bufs, report)

        # ---- kc-guard3: P-G1-AB0 true A*B static probe ----------
        # Device NOT RUN (review 2026-12-24; guard §9.62).  Exact-SHA plan
        # binding plus a non-waivable structural check; a plan-SHA waiver
        # must never hide the 4-arg/TMA/buffer/launch contract.  Only output
        # rows 0..2 are stored by the ELF; the C TMA box is 8 rows, so
        # out[3*512:8*512] is undefined and must not be compared.
        if (nd.kernel == AB0_KERNEL
                and _cached_sha(resolved) == AB0_ELF_SHA256):
            if plan_sha != AB0_PLAN_SHA256:
                report.hard(
                    "PLAN_GEMM_AB0_SHA",
                    "node %s: gemm_probe_ab0_f32 plan sha256=%s != "
                    "pinned %r (only the exact reviewed plan for ELF %s… "
                    "is allowed; device NOT RUN, compare only out[0:6144])"
                    % (nd.id, plan_sha, AB0_PLAN_SHA256,
                       AB0_ELF_SHA256[:8]),
                    line=nd.line, kernel=nd.kernel,
                    key=("plan_gemm_ab0_sha", nd.id))
            _ab0_plan_node_check(nd, parsed, bufs, report)

        # ---- kc-guard3: P-G1-AB1a A-window 4-byte uniform probe ----------
        # Device NOT RUN (review 2026-12-24; guard §9.63).  Exact-SHA plan
        # binding plus a non-waivable structural check; a plan-SHA waiver
        # must never hide the 4-arg/TMA/buffer/launch contract.  All 8 C rows
        # are stored (compare out[0:16384]); T=4/T=9 and the 0x800+4*m
        # A-window uniform-offset layout are checked on the ELF side.
        if (nd.kernel == AB1A_KERNEL
                and _cached_sha(resolved) == AB1A_ELF_SHA256):
            if plan_sha != AB1A_PLAN_SHA256:
                report.hard(
                    "PLAN_GEMM_AB1A_SHA",
                    "node %s: gemm_probe_ab1a_f32 plan sha256=%s != "
                    "pinned %r (only the exact reviewed plan for ELF %s… "
                    "is allowed; device NOT RUN, compare all 8 rows "
                    "out[0:16384])"
                    % (nd.id, plan_sha, AB1A_PLAN_SHA256,
                       AB1A_ELF_SHA256[:8]),
                    line=nd.line, kernel=nd.kernel,
                    key=("plan_gemm_ab1a_sha", nd.id))
            _ab1a_plan_node_check(nd, parsed, bufs, report)

        # ---- kc-guard3: P-G1-AB1b K=7 static accumulation probe ----------
        # Device NOT RUN (review 2026-12-24; guard §9.64).  Exact-SHA plan
        # binding plus a non-waivable structural check; a plan-SHA waiver
        # must never hide the 4-arg/TMA/buffer/launch contract.  All 8 C rows
        # are stored (compare out[0:16384]); the 56 K-block T=4/T=9 layout
        # and no-count/no-back-edge restrictions are checked on the ELF side.
        if (nd.kernel == AB1B_KERNEL
                and _cached_sha(resolved) == AB1B_ELF_SHA256):
            if plan_sha != AB1B_PLAN_SHA256:
                report.hard(
                    "PLAN_GEMM_AB1B_SHA",
                    "node %s: gemm_probe_ab1b_f32 plan sha256=%s != "
                    "pinned %r (only the exact reviewed plan for ELF %s… "
                    "is allowed; device NOT RUN, compare all 8 rows "
                    "out[0:16384])"
                    % (nd.id, plan_sha, AB1B_PLAN_SHA256,
                       AB1B_ELF_SHA256[:8]),
                    line=nd.line, kernel=nd.kernel,
                    key=("plan_gemm_ab1b_sha", nd.id))
            _ab1b_plan_node_check(nd, parsed, bufs, report)

        # ---- kc-guard3: P-G1-AB2a 3-descriptor DemoAdd probe -----------
        # Device NOT RUN (review 2026-12-24; guard §9.65).  Exact-SHA plan
        # binding plus a non-waivable structural/layout check; a plan-SHA
        # waiver must never hide the 3-descriptor ABI/TMA/subbuf/launch
        # contract or the 8-row (16384 B) compare scope.  The stock DemoAdd
        # prefix/suffix (including word8 and d44@12/75) is checked on the
        # ELF side; word8 is NOT treated as the unary d44 gate.
        # ---- kc-guard4: P2-TMA-Probe-A candidate A (B box rows=2) --------
        # Device NOT RUN (review 2026-12-28; notes/xmnpu-p2-tma-probe-a.md).
        # New exact plan SHA, reusing the exact AB2a ELF byte-for-byte
        # (multiply body, f00/f10/window words unchanged).  B TMA box/tensor
        # rows=2 (box bytes 0x1000; B window [0x2000,0x3000) < C 0x4000),
        # A/C keep AB2a box1/tensor rows 8, single block dispatch=1.
        probe_a_marked = (plan_sha == TMA_PROBE_A_PLAN_SHA256
                          or TMA_PROBE_A_MARKER in text)
        if probe_a_marked:
            probe_a_elf_sha = _cached_sha(resolved)
            if (nd.kernel != TMA_PROBE_A_KERNEL
                    or nd.elf != TMA_PROBE_A_ELF_TOKEN
                    or probe_a_elf_sha != TMA_PROBE_A_ELF_SHA256):
                report.hard(
                    "PLAN_TMA_PROBE_A_ELF_SHA",
                    "node %s: tma_probe_a_b2_f32_plan exact plan requires "
                    "kernel %s + ELF %s sha256=%s, got kernel %s ELF %s "
                    "sha256=%s (device NOT RUN; B box rows=2, dispatch=1)"
                    % (nd.id, TMA_PROBE_A_KERNEL, TMA_PROBE_A_ELF_TOKEN,
                       TMA_PROBE_A_ELF_SHA256, nd.kernel, nd.elf,
                       probe_a_elf_sha),
                    line=nd.line, kernel=nd.kernel,
                    key=("plan_tma_probe_a_elf_sha", nd.id))
            _tma_probe_a_plan_node_check(nd, parsed, bufs, report, text)

        # ---- 2026-12-29: P2-AB2b-P0B (C TMA box rows=2 plan-only probe on
        # the exact B8 ELF; input/expected unchanged) ----------------------
        # The P0-B plan is identified by its exact plan SHA + P2-AB2b-P0B
        # marker only (kernel/ELF/windows/f10 are shared with B8 and the
        # ELF-SHA mapping stays uniquely B8).  P0-B findings are hard
        # PLAN_AB2B_P0B_*; a P0-B-marked node must never enter the B8
        # branch.  Shared B8 ELF policy findings keep the B8 exact-SHA
        # reviewed P1 waiver (waived=18; --no-waiver FAIL 18).
        ab2b_p0b_marked = (plan_sha == AB2B_P0B_PLAN_SHA256
                           or (AB2B_P0B_MARKER in text
                               and AB2B_P0B2_MARKER not in text))
        if ab2b_p0b_marked:
            ab2b_p0b_elf_sha = _cached_sha(resolved)
            if (nd.kernel != AB2B_P0B_KERNEL
                    or nd.elf != AB2B_P0B_ELF_TOKEN
                    or ab2b_p0b_elf_sha != AB2B_P0B_ELF_SHA256):
                report.hard(
                    "PLAN_AB2B_P0B_ELF_SHA",
                    "node %s: tma_probe_ab2b_p0b_cbox2_f32_plan exact plan "
                    "requires kernel %s + ELF %s sha256=%s, got kernel %s "
                    "ELF %s sha256=%s (device NOT RUN; reuses B8 ELF, C box "
                    "rows=2, B box rows=8, dispatch=1)"
                    % (nd.id, AB2B_P0B_KERNEL, AB2B_P0B_ELF_TOKEN,
                       AB2B_P0B_ELF_SHA256, nd.kernel, nd.elf,
                       ab2b_p0b_elf_sha),
                    line=nd.line, kernel=nd.kernel,
                    key=("plan_ab2b_p0b_elf_sha", nd.id))
            _tma_ab2b_p0b_plan_node_check(nd, parsed, bufs, report, text)

        # ---- 2026-12-29: P2-AB2b-P0B2 (C box 1->2 plan-only on W4b ELF) ---
        ab2b_p0b2_marked = (plan_sha == AB2B_P0B2_PLAN_SHA256
                            or AB2B_P0B2_MARKER in text)
        if ab2b_p0b2_marked:
            ab2b_p0b2_elf_sha = _cached_sha(resolved)
            if (nd.kernel != AB2B_P0B2_KERNEL
                    or nd.elf != AB2B_P0B2_ELF_TOKEN
                    or ab2b_p0b2_elf_sha != AB2B_P0B2_ELF_SHA256):
                report.hard(
                    "PLAN_AB2B_P0B2_ELF_SHA",
                    "node %s: tma_probe_ab2b_p0b2_f32_plan exact plan "
                    "requires kernel %s + ELF %s sha256=%s, got kernel %s "
                    "ELF %s sha256=%s (device NOT RUN; reuses W4b ELF, C box "
                    "rows=2, buffer out, dispatch=2)"
                    % (nd.id, AB2B_P0B2_KERNEL, AB2B_P0B2_ELF_TOKEN,
                       AB2B_P0B2_ELF_SHA256, nd.kernel, nd.elf,
                       ab2b_p0b2_elf_sha),
                    line=nd.line, kernel=nd.kernel,
                    key=("plan_ab2b_p0b2_elf_sha", nd.id))
            if (AB2B_P0B2_C_WORST_WRITE_END > AB2B_P0B2_C_ALLOC_END
                    or AB2B_P0B2_C_WORST_WRITE_END > 0x8000):
                report.hard(
                    "PLAN_AB2B_P0B2_C_WORST_WRITE",
                    "node %s: C worst write end 0x%x exceeds alloc/B-start "
                    "0x%x (fail-closed)" % (nd.id,
                                            AB2B_P0B2_C_WORST_WRITE_END,
                                            AB2B_P0B2_C_ALLOC_END),
                    line=nd.line, kernel=nd.kernel,
                    key=("plan_ab2b_p0b2_c_worst_write", nd.id))
            _tma_ab2b_p0b2_plan_node_check(nd, parsed, bufs, report, text)

        # ---- 2026-12-29 (Q93): P2-AB2b-P0A V1/V3/V2 (single-word f00/f10
        # on the exact B8 192-word ELF; geometry/windows/input/expected
        # unchanged, but each variant has a NEW ELF filename and therefore a
        # NEW plan + NEW plan SHA) ------------------------------------------
        # The variant is selected by the P0-A marker / new ELF SHA (each
        # variant has its own SHA + ELF filename + template contract + new
        # plan SHA).  A P0-A-marked node or a P0-A ELF must never enter the
        # B8 branch.  Marker variant, ELF token and ELF SHA content must all
        # agree.  All P0-A findings are hard PLAN_AB2B_P0A_*; the NEW
        # per-variant plan SHA is NOT waived, and each P0-A ELF carries its
        # own reviewed exact-SHA P1 waiver.  V2 is DEFERRED / NOT SCHEDULABLE.
        ab2b_p0a_marker_variant = next(
            (v for v in AB2B_P0A_VARIANT_NAMES
             if AB2B_P0A_MARKERS[v] in text), None)
        ab2b_p0a_elf_sha = _cached_sha(resolved)
        ab2b_p0a_elf_variant = AB2B_P0A_ELF_SHA_TO_VARIANT.get(
            ab2b_p0a_elf_sha)
        ab2b_p0a_variant = (ab2b_p0a_marker_variant
                            or ab2b_p0a_elf_variant)
        ab2b_p0a_marked = (ab2b_p0a_variant is not None
                           and not ab2b_p0b_marked)
        if ab2b_p0a_marked:
            ab2b_p0a_expected_elf_sha = AB2B_P0A_ELF_SHA256[
                ab2b_p0a_variant]
            ab2b_p0a_expected_elf_token = AB2B_P0A_ELF_TOKENS[
                ab2b_p0a_variant]
            ab2b_p0a_expected_plan_sha = AB2B_P0A_PLAN_SHA256[
                ab2b_p0a_variant]
            if (ab2b_p0a_marker_variant is not None
                    and ab2b_p0a_elf_variant is not None
                    and ab2b_p0a_marker_variant != ab2b_p0a_elf_variant):
                report.hard(
                    "PLAN_AB2B_P0A_ELF_SHA",
                    "node %s: P2-AB2b-P0A-%s marker selects variant %s but "
                    "the bound ELF sha256=%s selects variant %s (marker, "
                    "ELF filename/SHA and plan contract must agree; device "
                    "NOT RUN)"
                    % (nd.id, ab2b_p0a_marker_variant,
                       ab2b_p0a_marker_variant, ab2b_p0a_elf_sha,
                       ab2b_p0a_elf_variant),
                    line=nd.line, kernel=nd.kernel,
                    key=("plan_ab2b_p0a_variant_mismatch", nd.id))
            if plan_sha != ab2b_p0a_expected_plan_sha:
                report.hard(
                    "PLAN_AB2B_P0A_SHA",
                    "node %s: P2-AB2b-P0A-%s requires its NEW per-variant "
                    "plan (sha256=%s), got plan sha256=%s (Q93: new ELF "
                    "filename token -> new plan; B8 plan 97540bcb… NOT "
                    "reused; device NOT RUN)"
                    % (nd.id, ab2b_p0a_variant,
                       ab2b_p0a_expected_plan_sha, plan_sha),
                    line=nd.line, kernel=nd.kernel,
                    key=("plan_ab2b_p0a_sha", nd.id))
            if (nd.kernel != AB2B_P0A_KERNEL
                    or nd.elf != ab2b_p0a_expected_elf_token
                    or ab2b_p0a_elf_sha != ab2b_p0a_expected_elf_sha):
                report.hard(
                    "PLAN_AB2B_P0A_ELF_SHA",
                    "node %s: P2-AB2b-P0A-%s requires kernel %s + ELF token "
                    "%s sha256=%s, got kernel %s ELF %s sha256=%s (device "
                    "NOT RUN; new ELF filename binds the new plan)"
                    % (nd.id, ab2b_p0a_variant, AB2B_P0A_KERNEL,
                       ab2b_p0a_expected_elf_token,
                       ab2b_p0a_expected_elf_sha, nd.kernel, nd.elf,
                       ab2b_p0a_elf_sha),
                    line=nd.line, kernel=nd.kernel,
                    key=("plan_ab2b_p0a_elf_sha", nd.id))
            _tma_ab2b_p0a_plan_node_check(
                nd, parsed, bufs, report, text, ab2b_p0a_variant)

        # ---- 2026-12-29: P2-AB2b-P0D-B8 (plan-only B box 2 -> 8 on the
        # exact W4b-lite K=2 ELF; B window [0x8000,0xC000)) ----------------
        # Selected by exact plan SHA + marker P2-AB2b-P0D-B8; the ELF is the
        # exact W4b-lite ELF (word[48]=0x8000 unchanged).  A P0-D-marked
        # node must never enter the W4b/B8 branches.  All P0-D findings are
        # hard PLAN_AB2B_P0D_B8_*; the shared W4b ELF keeps its W4b exact-SHA
        # reviewed P1 waiver.
        ab2b_p0d_marked = (not ab2b_p0b_marked
                           and (plan_sha == AB2B_P0D_B8_PLAN_SHA256
                                or AB2B_P0D_B8_MARKER in text))
        if ab2b_p0d_marked:
            ab2b_p0d_elf_sha = _cached_sha(resolved)
            if plan_sha != AB2B_P0D_B8_PLAN_SHA256:
                report.hard(
                    "PLAN_AB2B_P0D_B8_SHA",
                    "node %s: P2-AB2b-P0D-B8 plan requires sha256=%s, got %s "
                    "(device NOT RUN; plan-only B box rows=8 on the reused "
                    "W4b-lite ELF)"
                    % (nd.id, AB2B_P0D_B8_PLAN_SHA256, plan_sha),
                    line=nd.line, kernel=nd.kernel,
                    key=("plan_ab2b_p0d_b8_sha", nd.id))
            if (nd.kernel != AB2B_P0D_B8_KERNEL
                    or nd.elf != AB2B_P0D_B8_ELF_TOKEN
                    or ab2b_p0d_elf_sha != AB2B_P0D_B8_ELF_SHA256):
                report.hard(
                    "PLAN_AB2B_P0D_B8_ELF_SHA",
                    "node %s: P2-AB2b-P0D-B8 requires kernel %s + ELF %s "
                    "sha256=%s (exact W4b-lite ELF), got kernel %s ELF %s "
                    "sha256=%s (device NOT RUN; B box rows=8, B window "
                    "[0x8000,0xC000), dispatch=2, K=2)"
                    % (nd.id, AB2B_P0D_B8_KERNEL, AB2B_P0D_B8_ELF_TOKEN,
                       AB2B_P0D_B8_ELF_SHA256, nd.kernel, nd.elf,
                       ab2b_p0d_elf_sha),
                    line=nd.line, kernel=nd.kernel,
                    key=("plan_ab2b_p0d_b8_elf_sha", nd.id))
            _tma_ab2b_p0d_b8_plan_node_check(
                nd, parsed, bufs, report, text)

        # ---- kc-elem (2026-12-28): P2-AB2b-B8 (B box rows=8, B window
        # 0x8000, K=8 static unroll) ---------------------------------------
        # Device NOT RUN.  New exact plan SHA and new exact ELF SHA; all
        # invariants are hard (PLAN_AB2B_B8_*), even though the B8 ELF's
        # policy-only sync/control findings are covered by a new exact-SHA
        # reviewed P1 waiver (waived=18; --no-waiver FAIL 18).
        ab2b_b8_marked = (not ab2b_p0b_marked
                          and not ab2b_p0a_marked
                          and not ab2b_p0d_marked
                          and (plan_sha == AB2B_B8_PLAN_SHA256
                          or AB2B_B8_MARKER in text
                          or nd.kernel == AB2B_B8_KERNEL
                          or nd.elf == AB2B_B8_ELF_TOKEN))
        if ab2b_b8_marked:
            ab2b_b8_elf_sha = _cached_sha(resolved)
            if (nd.kernel != AB2B_B8_KERNEL
                    or nd.elf != AB2B_B8_ELF_TOKEN
                    or ab2b_b8_elf_sha != AB2B_B8_ELF_SHA256):
                report.hard(
                    "PLAN_AB2B_B8_ELF_SHA",
                    "node %s: tma_probe_ab2b_b8_f32_plan exact plan requires "
                    "kernel %s + ELF %s sha256=%s, got kernel %s ELF %s "
                    "sha256=%s (device NOT RUN; B box rows=8, B window "
                    "0x8000, dispatch=1)"
                    % (nd.id, AB2B_B8_KERNEL, AB2B_B8_ELF_TOKEN,
                       AB2B_B8_ELF_SHA256, nd.kernel, nd.elf,
                       ab2b_b8_elf_sha),
                    line=nd.line, kernel=nd.kernel,
                    key=("plan_ab2b_b8_elf_sha", nd.id))
            _tma_ab2b_b8_plan_node_check(nd, parsed, bufs, report, text)

        # ---- P2-AB2b-M8N (2026-12-29): 8 dispatch=1 nodes, shared B box8,
        # all 8 C rows (16384 B) ---------------------------------------------
        # Device NOT RUN.  New exact plan SHA and new exact ELF SHA (same
        # 192-word body as B8); all invariants hard (PLAN_AB2B_M8N_*);
        # the ELF's policy-only 18 findings are covered by a new exact-SHA
        # reviewed P1 waiver (waived=18; --no-waiver FAIL 18).
        ab2b_m8n_marked = (plan_sha == AB2B_M8N_PLAN_SHA256
                           or AB2B_M8N_MARKER in text
                           or nd.kernel == AB2B_M8N_KERNEL
                           or nd.elf == AB2B_M8N_ELF_TOKEN)
        if ab2b_m8n_marked:
            ab2b_m8n_elf_sha = _cached_sha(resolved)
            if (nd.kernel != AB2B_M8N_KERNEL
                    or nd.elf != AB2B_M8N_ELF_TOKEN
                    or ab2b_m8n_elf_sha != AB2B_M8N_ELF_SHA256):
                report.hard(
                    "PLAN_AB2B_M8N_ELF_SHA",
                    "node %s: tma_probe_ab2b_m8k8_f32_plan exact plan requires "
                    "kernel %s + ELF %s sha256=%s, got kernel %s ELF %s "
                    "sha256=%s (device NOT RUN; 8 dispatch=1 nodes, B box "
                    "rows=8, B window 0x8000)"
                    % (nd.id, AB2B_M8N_KERNEL, AB2B_M8N_ELF_TOKEN,
                       AB2B_M8N_ELF_SHA256, nd.kernel, nd.elf,
                       ab2b_m8n_elf_sha),
                    line=nd.line, kernel=nd.kernel,
                    key=("plan_ab2b_m8n_elf_sha", nd.id))
            _tma_ab2b_m8n_plan_node_check(nd, parsed, bufs, report, text)
        # ---- kc-elem (2026-12-29): P2-AB2b-W2 (B box rows=8, B window
        # 0x8000, K=1 single round, dispatch=2) ----------------------------
        # Device NOT RUN.  New exact plan SHA and new exact ELF SHA; all
        # invariants are hard (PLAN_AB2B_W2_*), even though the W2 ELF's
        # policy-only sync/control findings are covered by a new exact-SHA
        # reviewed P1 waiver (waived=11; --no-waiver FAIL 11).
        # ---- kc-elem (2026-12-29): P2-AB2b-W3 (reuses the exact W2 ELF;
        # nonlinear sentinel, dispatch=2, K=1) ---------------------------
        # The W3 plan is identified by its exact plan SHA + P2-AB2b-W3
        # marker only (the ELF SHA/geometry/kernel are shared with W2 and
        # the ELF-SHA mapping stays uniquely W2).  W3 findings are hard
        # PLAN_AB2B_W3_*; a W3-marked node must never enter the W2 branch.
        # ---- 2026-12-29: P2-AB2b-W4a (reuses the exact W2 ELF;
        # dispatch=8, K=1, full 8-row compare) -------------------------
        # The W4a plan is identified by its exact plan SHA + P2-AB2b-W4a
        # marker only (shared W2 ELF/geometry/kernel).  W4a findings are
        # hard PLAN_AB2B_W4A_*; a W4a-marked node must never enter the W3
        # or W2 branch.
        # ---- 2026-12-29: P2-AB2b-W4bLite (new independent K=2 ELF;
        # dispatch=2, K=2, B box rows=2) -------------------------------
        # The W4b plan is identified by its exact plan SHA + P2-AB2b-W4bLite
        # marker; it has its own NEW ELF SHA and kernel name.  W4b findings
        # are hard PLAN_AB2B_W4B_*; a W4b-marked node must never enter the
        # W4a/W3/W2/AB2a branches.
        ab2b_w4b_marked = (not ab2b_p0d_marked
                           and (plan_sha == AB2B_W4B_PLAN_SHA256
                           or AB2B_W4B_MARKER in text)
                           )
        if ab2b_w4b_marked:
            ab2b_w4b_elf_sha = _cached_sha(resolved)
            if (nd.kernel != AB2B_W4B_KERNEL
                    or nd.elf != AB2B_W4B_ELF_TOKEN
                    or ab2b_w4b_elf_sha != AB2B_W4B_ELF_SHA256):
                report.hard(
                    "PLAN_AB2B_W4B_ELF_SHA",
                    "node %s: tma_probe_ab2b_w4b_lite_f32_plan exact plan "
                    "requires kernel %s + ELF %s sha256=%s, got kernel %s "
                    "ELF %s sha256=%s (device NOT RUN; new K=2 ELF, B box "
                    "rows=2, B window 0x8000, dispatch=2, K=2)"
                    % (nd.id, AB2B_W4B_KERNEL, AB2B_W4B_ELF_TOKEN,
                       AB2B_W4B_ELF_SHA256, nd.kernel, nd.elf,
                       ab2b_w4b_elf_sha),
                    line=nd.line, kernel=nd.kernel,
                    key=("plan_ab2b_w4b_elf_sha", nd.id))
            _tma_ab2b_w4b_lite_plan_node_check(nd, parsed, bufs, report, text)

        ab2b_w4a_marked = (not ab2b_w4b_marked
                           and (plan_sha == AB2B_W4A_PLAN_SHA256
                           or AB2B_W4A_MARKER in text))
        if ab2b_w4a_marked:
            ab2b_w4a_elf_sha = _cached_sha(resolved)
            if (nd.kernel != AB2B_W4A_KERNEL
                    or nd.elf != AB2B_W4A_ELF_TOKEN
                    or ab2b_w4a_elf_sha != AB2B_W4A_ELF_SHA256):
                report.hard(
                    "PLAN_AB2B_W4A_ELF_SHA",
                    "node %s: tma_probe_ab2b_w4a_f32_plan exact plan requires "
                    "kernel %s + ELF %s sha256=%s, got kernel %s ELF %s "
                    "sha256=%s (device NOT RUN; reuses W2 ELF, B box rows=8, "
                    "B window 0x8000, K=1, dispatch=8)"
                    % (nd.id, AB2B_W4A_KERNEL, AB2B_W4A_ELF_TOKEN,
                       AB2B_W4A_ELF_SHA256, nd.kernel, nd.elf,
                       ab2b_w4a_elf_sha),
                    line=nd.line, kernel=nd.kernel,
                    key=("plan_ab2b_w4a_elf_sha", nd.id))
            _tma_ab2b_w4a_plan_node_check(nd, parsed, bufs, report, text)

        ab2b_w3_marked = (not ab2b_w4a_marked and not ab2b_w4b_marked
                          and (plan_sha == AB2B_W3_PLAN_SHA256
                          or AB2B_W3_MARKER in text)
                         )
        if ab2b_w3_marked:
            ab2b_w3_elf_sha = _cached_sha(resolved)
            if (nd.kernel != AB2B_W3_KERNEL
                    or nd.elf != AB2B_W3_ELF_TOKEN
                    or ab2b_w3_elf_sha != AB2B_W3_ELF_SHA256):
                report.hard(
                    "PLAN_AB2B_W3_ELF_SHA",
                    "node %s: tma_probe_ab2b_w3_f32_plan exact plan requires "
                    "kernel %s + ELF %s sha256=%s, got kernel %s ELF %s "
                    "sha256=%s (device NOT RUN; reuses W2 ELF, B box rows=8, "
                    "B window 0x8000, K=1, dispatch=2)"
                    % (nd.id, AB2B_W3_KERNEL, AB2B_W3_ELF_TOKEN,
                       AB2B_W3_ELF_SHA256, nd.kernel, nd.elf,
                       ab2b_w3_elf_sha),
                    line=nd.line, kernel=nd.kernel,
                    key=("plan_ab2b_w3_elf_sha", nd.id))
            _tma_ab2b_w3_plan_node_check(nd, parsed, bufs, report, text)

        ab2b_w2_marked = (not ab2b_w4a_marked and not ab2b_w3_marked
                          and not ab2b_w4b_marked
                          and (plan_sha == AB2B_W2_PLAN_SHA256
                          or AB2B_W2_MARKER in text
                          or nd.kernel == AB2B_W2_KERNEL
                          or nd.elf == AB2B_W2_ELF_TOKEN))
        if ab2b_w2_marked:
            ab2b_w2_elf_sha = _cached_sha(resolved)
            if (nd.kernel != AB2B_W2_KERNEL
                    or nd.elf != AB2B_W2_ELF_TOKEN
                    or ab2b_w2_elf_sha != AB2B_W2_ELF_SHA256):
                report.hard(
                    "PLAN_AB2B_W2_ELF_SHA",
                    "node %s: tma_probe_ab2b_w2_f32_plan exact plan requires "
                    "kernel %s + ELF %s sha256=%s, got kernel %s ELF %s "
                    "sha256=%s (device NOT RUN; B box rows=8, B window "
                    "0x8000, K=1, dispatch=2)"
                    % (nd.id, AB2B_W2_KERNEL, AB2B_W2_ELF_TOKEN,
                       AB2B_W2_ELF_SHA256, nd.kernel, nd.elf,
                       ab2b_w2_elf_sha),
                    line=nd.line, kernel=nd.kernel,
                    key=("plan_ab2b_w2_elf_sha", nd.id))
            _tma_ab2b_w2_plan_node_check(nd, parsed, bufs, report, text)
        if (nd.kernel == AB2A_KERNEL
                and _cached_sha(resolved) == AB2A_ELF_SHA256
                and not probe_a_marked and not ab2b_b8_marked
                and not ab2b_m8n_marked
                and not ab2b_w2_marked and not ab2b_w3_marked
                and not ab2b_w4a_marked and not ab2b_w4b_marked):
            if plan_sha != AB2A_PLAN_SHA256:
                report.hard(
                    "PLAN_GEMM_AB2A_SHA",
                    "node %s: gemm_probe_ab2a_3desc_f32 plan sha256=%s != "
                    "pinned %r (only the exact reviewed plan for ELF %s… "
                    "is allowed; device NOT RUN, compare all 8 rows "
                    "out[0:16384])"
                    % (nd.id, plan_sha, AB2A_PLAN_SHA256,
                       AB2A_ELF_SHA256[:8]),
                    line=nd.line, kernel=nd.kernel,
                    key=("plan_gemm_ab2a_sha", nd.id))
            _ab2a_plan_node_check(nd, parsed, bufs, report, text)

        # ---- kc-guard3: P2 E1 pure-VMEM counted-copy probe ---------------
        # Device NOT RUN (review 2026-12-24; guard §9.66).  Exact-SHA plan
        # whitelist plus exact ELF binding; all E1 plan mutations are hard and
        # are not covered by a plan-SHA waiver.  The ELF itself is mapped to
        # counted_loop_v1 only by exact SHA in TEMPLATE_ELF_CONTRACTS.
        resolved_sha = _cached_sha(resolved)
        if (resolved_sha == E1_VMEM_LOOP_ELF_SHA256
                and plan_sha not in E1_VMEM_LOOP_PLAN_SHA256):
            report.hard(
                "PLAN_E1_VMEM_SHA",
                "node %s: E1 ELF %s… referenced by non-whitelisted plan "
                "sha256=%s; only the three exact reviewed E1 plans %s are "
                "allowed (device NOT RUN)"
                % (nd.id, E1_VMEM_LOOP_ELF_SHA256[:8], plan_sha,
                   ", ".join("%s(count=%d)" % (k[:8], v) for k, v in
                             sorted(E1_VMEM_LOOP_PLAN_COUNT_BY_SHA256.items()))),
                line=nd.line, kernel=nd.kernel,
                key=("plan_e1_vmem_sha_node", nd.id, plan_sha))
        if (plan_sha in E1_VMEM_LOOP_PLAN_SHA256
                and resolved_sha != E1_VMEM_LOOP_ELF_SHA256):
            report.hard(
                "PLAN_E1_VMEM_ELF_SHA",
                "node %s: an exact E1 plan references ELF %s sha256=%s != "
                "pinned E1 ELF %s (same-name substitution/tamper rejected; "
                "device NOT RUN)"
                % (nd.id, os.path.basename(resolved), resolved_sha,
                   E1_VMEM_LOOP_ELF_SHA256),
                line=nd.line, kernel=nd.kernel,
                key=("plan_e1_vmem_elf_sha", nd.id, resolved_sha))

        # ---- task-92: P-L2a tma_loop_v1 probe is RETIRED ----------
        # 3bc935fe… was device-FAILED 2026-12-22 12:15 (c buffer all zero,
        # runner healthy; notes §9.36).  The ELF is rejected via
        # DEVICE_FAILED_ELF_SHA256 during validate_elf and the probe plan
        # (1630b95a…) via DEVICE_FAILED_PLAN_SHA256 at the top of
        # validate_plan.  _tma_loop_plan_node_check is kept only as a
        # forensic reference.

        # ---- task-75: P-L1 multi-pass probe contract is RETIRED ----------
        # v1 and v2 were device-FAILED (07:05 / 08:32; notes §9.30/§9.31);
        # both ELFs are rejected via DEVICE_FAILED_ELF_SHA256 above and both
        # plans via DEVICE_FAILED_PLAN_SHA256 at the top of validate_plan.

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
                        help="opt-in structural contract policy: "
                             "tileir_pointwise_v1 / rowparam (task-55/75); "
                             "validate structurally instead of relying on "
                             "per-SHA enrollment; other ELFs keep existing "
                             "policy (multi_tma_pass_v1/v2, tma_loop_v1, "
                             "tma_loop_v2a, tma_loop_v3a and gemm_probe_f32 "
                             "retired after device FAIL; notes §9.30/§9.31/"
                             "§9.36/§9.38/§9.44/§9.45)")

    sp_elf = sub.add_parser("elf", help="validate .mida ELF file(s)")
    common(sp_elf, True)
    sp_plan = sub.add_parser("plan", help="validate plan/xkg file(s)")
    common(sp_plan, True)
    sp_tpl = sub.add_parser(
        "template", help="validate ELF(s) against a safe codegen template "
                         "contract (task-51; stock copy/fill loop, TMA pointwise, "
                         "or TileIR v1/rowparam; P-L1 multi-pass, P-L2a "
                         "tma_loop_v1/v2a/v3a and P-G1 gemm_probe_f32 "
                         "contracts retired after device FAIL)")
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
