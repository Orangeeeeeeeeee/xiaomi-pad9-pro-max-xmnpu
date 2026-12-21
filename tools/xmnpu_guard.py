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

# Baseline digest sets: SHA-256 of every existing .elf / plan artifact at the
# time P0-GUARD was written.  A matching digest only downgrades *policy*
# findings from strict ERROR to waived WARN; hard hazards are never waived.
# Any modified file has a different digest and is checked with no exemption.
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
})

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
})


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
        if path is None and self.kind in ("elf", "plan"):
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
        # Control flow policy.
        if op == 0xD54 and b4 == 0x02:
            report.policy(
                "ISA_CTRL_UNCONFIRMED",
                "d54/02 unconditional jump used at %#x (kernel %s); PC-base "
                "semantics are from notes/xmnpu-isa-vmem-alu.md but the task "
                "owner still marks d54 unconfirmed (see gaps G-01)" % (addr, name),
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
            if (op, b4, reg, low, b5l) not in VERIFIED_SYNC:
                report.policy(
                    "ISA_SYNC_UNVERIFIED",
                    "unverified sync/barrier pattern at %#x (kernel %s): "
                    "b4=%#x reg=%#x low=%#x b5l=%#x; only d60/01 reg=0 low=0 b5l=1 is "
                    "documented verified (gaps G-04)" % (addr, name, b4, reg, low, b5l),
                    kernel=name, addr=addr, key="sync_unverified")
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
        report.set_waiver_reason(
            "baseline ELF sha256=%s… matches existing artifacts corpus "
            "(notes/xmnpu-guard.md §3; policy findings downgraded to waived WARN)"
            % sha[:16])

    # Structural parse (fatal errors are hard and never waived).
    try:
        raw = _parse_elf_raw(data, os.path.abspath(path))
    except ElfError as exc:
        report.hard(exc.code, "%s: %s" % (os.path.basename(path), exc.message))
        report.elapsed_s = time.time() - t0
        return report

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


_VALIDATE_ELF_CACHE: Dict[Tuple[str, str, bool, bool], Report] = {}


def validate_elf(path: str, strict: bool = True, waiver: bool = True,
                 extra_waivers: Optional[Dict[str, str]] = None) -> Report:
    """Validate one .mida ELF on the host.  Never touches a device.

    ``strict=True`` (default): unverified ISA/mode/CFG/ABI policy findings are
    ERROR; ``strict=False``: they are WARN while hard hazards remain ERROR.
    ``waiver=True`` applies baseline SHA-256 exemptions (Section 3 of notes).
    Returns a :class:`Report`; ``report.ok`` is True iff no ERROR remains.
    """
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
    key = (ap, sha, bool(strict), bool(waiver))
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
                          report: Report) -> Tuple[Optional[str], Optional[str]]:
    """Return (resolved_elf_path, failure) where failure in {None,'not_found','kernel_missing'}."""
    plan_dir = os.path.dirname(os.path.abspath(plan_path))
    key = (elf_tok, kernel, os.path.abspath(plan_dir), elf_root or "")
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


def validate_plan(path: str, strict: bool = True, waiver: bool = True,
                  elf_root: Optional[str] = None,
                  extra_waivers: Optional[Dict[str, str]] = None) -> Report:
    """Validate one xkg/plan graph file plus referenced kernels/ELF ABIs.

    Resolves ELF tokens by path or by basename against ``elf_root`` (default:
    repository ``artifacts/`` tree), validates each referenced ELF once (using
    validate_elf with the same strict/waiver flags), validates plan syntax,
    buffers/subbuffers, node ids/deps/edges/cycles, dims/flags, TMA/TMA-buffer
    rules, parameter pairing (.k_arg vs plan args), and resource quotas.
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
        resolved, failure = _resolve_elf_for_node(
            nd.elf, nd.kernel, path, elf_root, report)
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
            erep = validate_elf(resolved, strict=strict, waiver=waiver)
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

    report.elapsed_s = time.time() - t0
    return report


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

    sp_elf = sub.add_parser("elf", help="validate .mida ELF file(s)")
    common(sp_elf, True)
    sp_plan = sub.add_parser("plan", help="validate plan/xkg file(s)")
    common(sp_plan, True)
    sp_scan = sub.add_parser("scan", help="scan files/dirs (default artifacts/)")
    common(sp_scan, False)
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _build_parser().parse_args(argv)
    strict = not args.lax
    waiver = not args.no_waiver
    reports: List[Report] = []
    if args.cmd in ("elf", "plan"):
        kind = args.cmd
        for pth in args.paths:
            if kind == "elf":
                reports.append(validate_elf(pth, strict=strict, waiver=waiver))
            else:
                reports.append(validate_plan(pth, strict=strict, waiver=waiver,
                                             elf_root=args.elf_root))
    else:
        files = _collect_scan_files(args.paths)
        for pth, kind in files:
            if kind == "elf":
                reports.append(validate_elf(pth, strict=strict, waiver=waiver))
            else:
                reports.append(validate_plan(pth, strict=strict, waiver=waiver,
                                             elf_root=args.elf_root))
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
