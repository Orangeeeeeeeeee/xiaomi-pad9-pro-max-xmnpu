#!/usr/bin/env python3
"""Offline tests for P2-AB1a (A-window 4-byte uniform broadcast probe).

Run:
    tools/mlvenv/bin/python tools/test_xmnpu_p2_gemm_ab1.py

AB1a is M=8 K=1 N=512 f32.  The A window is pre-packed as row0=B[0,:] and
row1's first eight f32 = A[m] at byte offsets 0x800+4*m.  As in AB0, the
stock word8 d44 and A/C 512x8 TMA setup are retained, with the 4-argument
ABI and no count read/update or d4c/02 back-edge.

The tests cover the fixed 192-word construction, the T=4/T=9 words, the
boundary positions versus stock/S1d/S1i, independent scalar f32 semantics,
ABI/ELF parse, plan validation and negatives, the meta/contract, pinned
artifact SHA-256 values, byte-identical --build replay, --check tamper
rejection, and isolation from the AB0/S1 generators.

Offline only: no adb/device access and no guard modification.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

import xmnpu_asm as A  # noqa: E402
import xmnpu_elf as E  # noqa: E402
import xmnpu_p2_gemm_ab1 as AB1  # noqa: E402
import xmnpu_p2_gemm_static as G  # noqa: E402

AB1_DIR = os.path.join(ROOT, "artifacts", "xmnpu", "p2gemm_static", "ab1")
GEN = os.path.join(HERE, "xmnpu_p2_gemm_ab1.py")

# Pinned current emission (offline).  Any intentional recipe change must
# re-emit, re-pin these values and update notes/xmnpu-p2-gemm-ab1.md.
FROZEN_AB1A = {
    "elf": "85a8761e4e7eea9598693b8e630475fe93e6f231a3cf02bbb67a841172258355",
    "plan": "af07251ac636c0af3e2f62cc7d0356cdae748a9b35fc3e14b1462ce4b6cf3e45",
    "input": "be6462bb1c7ba490ee21b943ccac5a2621c85df49ec7c4496129ab5eeaef1192",
    "expected": "086e88862911a91bb6650878faecc4250eec0807a54f0139bebe98ab0a9f8c9f",
    "meta": "f51619766d1943c2e985250723059ad7c68cc6cb3cccca13b8ea69a950f92638",
    "sha256sums": "2b9b8978a827592d7fb11c559e23dab436810e04d6f400e987b36d61960de7f3",
}
FROZEN_AB0 = {
    "elf": "30b9ed37007321ec4c75e4049c321a0872f89b00ddf5e254e21bc82215897235",
    "plan": "070012066df3340af3100b14c3b7d7604b1b0991787514c34bb3625881f5e226",
    "input": "d9a8b8d80a57e278df8962f12f7b1c101a84bcd57261ee460d79ed6684bbbb33",
    "expected": "c49be9999e9014c81078f25b3885ee892dfa007986fded3c8b02b7e6aa04bd59",
}
FROZEN_S1I = {
    "elf": "69dc52d4201420cf186337b54ca09fef45370fbef7127b2971215fd4acd83515",
    "plan": "cba8309f90cedbe647b5c1f831f4830308d408f47851e30a9d92cd6e0e1b28aa",
    "input": "c2ecafa38dd459103b0d0b10faf29391010c5ccbc32880e83f803eaac3ca81ff",
    "expected": "ff0d658117e6f77e4377a37f4ebd8163ba0325e9ec0b80ae63c9711fc127fb0e",
}

A_VALUES = (1.0, -0.5, 0.0, -0.0, 2.0, 1e-20, -1.5, 3.25)
B_EDGES = (
    (0, -0.0),
    (1, 2.0),
    (2, 1e-10),
    (3, -1e-10),
    (511, 1e20),
)


class _T:
    def __init__(self) -> None:
        self.passed = 0
        self.failed = 0
        self.failures: list[str] = []

    def check(self, name: str, cond: bool, detail: str = "") -> None:
        if cond:
            self.passed += 1
        else:
            self.failed += 1
            self.failures.append(name + (": " + detail if detail else ""))
            print("FAIL  %s%s" % (name, ("  [%s]" % detail) if detail else ""))

    def eq(self, name: str, got, want) -> None:
        self.check(name, got == want, "got %r want %r" % (got, want))


def _reference_scalar(x) -> np.ndarray:
    """Independent f32 scalar loop, no generator helpers, no BLAS/FMA."""
    arr = np.asarray(x, dtype=np.float32)
    a = arr[1, :8].copy()
    b = arr[0, :].copy()
    ref = np.empty((8, 512), dtype=np.float32)
    for m in range(8):
        for i in range(512):
            acc = np.float32(0.0)
            prod = np.float32(np.float32(a[m]) * np.float32(b[i]))
            acc = np.float32(np.float32(acc) + prod)
            ref[m, i] = acc
    return ref


def test_words_and_negatives(t: _T) -> None:
    words = AB1.build_ab1a_words()
    issues = AB1.check_ab1a_words(words)
    t.check("words.check_ab1a_words clean", not issues, "; ".join(issues))
    t.eq("words.length", len(words), 192)
    t.eq("words.text_bytes", len(words) * 8, 1536)

    s1i = G.build_s1c_words("i")
    s1d = G.build_s1c_words("d")
    stock = list(AB1.AB1_STOCK_WORDS)
    t.eq("prefix equals stock/S1i[0:35]", words[0:35], s1i[0:35])
    t.eq("init 35..44 equals S1i", words[35:45], s1i[35:45])
    t.eq("word37 v4=0 (S1i/AB0 form)", words[37], A.movi_v(4, 0))
    t.check("S1d word37 is v4=0x800 (contrast)", s1d[37] == A.movi_v(4, 0x800))
    t.eq("word8 stock d44", words[8], stock[8])
    t.eq("word8 d44 value", words[8], 0xD44F7F0200000017)
    t.eq("word34 marker", words[34], AB1.AB1_D4C06_WORD)
    t.eq("word151 marker", words[151], AB1.AB1_D4C06_WORD)
    t.check("no count read", all(w != G.COUNT_READ_WORD for w in words))
    t.check("no count update",
            all(w != AB1.AB1_COUNT_UPDATE_WORD for w in words))
    t.check("no d02/13 count form",
            not any(((w >> 52) & 0xFFF) == 0xD02
                    and ((w >> 32) & 0xFF) == 0x13 for w in words))
    t.check("no d4c/02 backedge",
            not any(((w >> 52) & 0xFFF) == 0xD4C
                    and ((w >> 32) & 0xFF) == 0x02 for w in words))
    t.check("no a00 T=5 (no S1i-style row-aligned load)",
            not any(((w >> 52) & 0xFFF) == 0xA00
                    and ((w >> 12) & 0xF) == 5 for w in words))
    t.check("T=4 and T=9 instruction words are as pinned",
            AB1.AB1_W_A00_B == 0xA000200004104000
            and AB1.AB1_W_A00_A == 0xA000300004109000)
    t.check("no tma:b in plan emitter",
            "tma:b" not in AB1.gen_ab1a_plan("x.elf"))

    # Eight 13-word row groups, one per output row.
    for row in range(8):
        start = 45 + 13 * row
        g = words[start:start + 13]
        t.eq("row%d group equals emitter" % row, g, AB1.ab1a_row_group(row))
        t.eq("row%d has 2 a00" % row,
             sum(1 for w in g if ((w >> 52) & 0xFFF) == 0xA00), 2)
        t.eq("row%d has 1 load wait" % row,
             g.count(AB1.AB1_W_SYNC_LOW0), 1)
        t.eq("row%d has 1 store wait" % row,
             g.count(AB1.AB1_W_SYNC_WAIT), 1)
        t.eq("row%d has 1 a20" % row,
             sum(1 for w in g if ((w >> 52) & 0xFFF) == 0xA20), 1)
        t.eq("row%d has 1 MUL" % row, g.count(AB1.AB1_W_MUL), 1)
        t.eq("row%d has 1 ADD" % row, g.count(AB1.AB1_W_ADD), 1)
        t.eq("row%d has 1 acc reset" % row,
             g.count(AB1.AB1_W_ACC0), 1)
        t.eq("row%d T=4 word" % row, ((g[5] >> 12) & 0xF, A.reg_of(g[5])),
             (4, 2))
        t.eq("row%d T=9 word" % row, ((g[6] >> 12) & 0xF, A.reg_of(g[6])),
             (9, 3))
        t.eq("row%d a20 T=8 reg=1" % row,
             (((g[11] >> 12) & 0xF), A.reg_of(g[11])), (8, 1))
        t.eq("row%d v9 offset" % row, g[2] & 0xFFFFFFFF, 0x800 + 4 * row)
        t.eq("row%d v8 offset" % row, g[3] & 0xFFFFFFFF,
             0x10000 + 0x800 * row)
        t.eq("row%d v4 base" % row, g[0], A.movi_v(4, 0))
        t.eq("row%d B base" % row, g[1], AB1.AB1_W_BASE_B)
        t.eq("row%d C base" % row, g[4], AB1.AB1_W_BASE_C)
        t.eq("row%d wait at group end" % row, g[12],
             AB1.AB1_W_SYNC_WAIT)

    # Tail and stock-boundary checks.
    t.eq("tail sync7/sync3/marker", words[149:152],
         [AB1.AB1_W_SYNC7, AB1.AB1_W_SYNC3, AB1.AB1_D4C06_WORD])
    t.eq("cleanup 152..155 == stock 102..105", words[152:156], stock[102:106])
    t.eq("C_SETUP 156..179 == stock 106..129", words[156:180],
         stock[106:130])
    t.eq("EXIT word180 == stock 130", words[180], stock[130])
    t.eq("only 11 NOP pad words", words[181:], [A.nop()] * 11)
    t.eq("a00 positions", [i for i, w in enumerate(words)
                          if ((w >> 52) & 0xFFF) == 0xA00],
         list(AB1.AB1_A00_POSITIONS))
    t.eq("a20 positions", [i for i, w in enumerate(words)
                          if ((w >> 52) & 0xFFF) == 0xA20],
         list(AB1.AB1_A20_POSITIONS))
    t.eq("load-wait positions", [i for i, w in enumerate(words)
                                 if w == AB1.AB1_W_SYNC_LOW0],
         list(AB1.AB1_LOAD_WAIT_POSITIONS))
    t.eq("store-wait positions", [i for i, w in enumerate(words)
                                  if w == AB1.AB1_W_SYNC_WAIT],
         list(AB1.AB1_STORE_WAIT_POSITIONS))
    t.eq("d44 positions", [i for i, w in enumerate(words)
                          if ((w >> 52) & 0xFFF) == 0xD44],
         list(AB1.AB1_D44_POSITIONS))
    t.eq("marker positions", [i for i, w in enumerate(words)
                             if w == AB1.AB1_D4C06_WORD],
         list(AB1.AB1_MARKER_POSITIONS))
    t.eq("a00 count", sum(1 for w in words
                          if ((w >> 52) & 0xFFF) == 0xA00), 16)
    t.eq("a20 count", sum(1 for w in words
                          if ((w >> 52) & 0xFFF) == 0xA20), 8)
    t.eq("sync low=0 count", words.count(AB1.AB1_W_SYNC_LOW0), 8)
    t.eq("store wait count", words.count(AB1.AB1_W_SYNC_WAIT), 8)
    t.eq("T=9 count", sum(1 for w in words
                          if ((w >> 52) & 0xFFF) == 0xA00
                          and ((w >> 12) & 0xF) == 9), 8)
    t.eq("T=4 count", sum(1 for w in words
                          if ((w >> 52) & 0xFFF) == 0xA00
                          and ((w >> 12) & 0xF) == 4), 8)

    # Same shared prefix/tail as S1i; row body and length differ.
    t.eq("S1i prefix same", words[0:35], s1i[0:35])
    t.eq("S1i init same", words[35:45], s1i[35:45])
    t.eq("S1i cleanup same", words[152:156], s1i[146:150])
    t.eq("S1i C_SETUP same", words[156:180], s1i[150:174])
    t.eq("S1i EXIT same", words[180], s1i[174])
    t.check("AB1a words differ from S1i", words != s1i)
    t.check("AB1a words differ from S1d", words != s1d)
    t.check("AB1a words differ from AB0 boundaries (192 vs 144)",
            len(words) == 192 and len(s1d) == 144)
    t.check("AB1a row0 body is T=4/T=9 (not S1i/S1d T=4/T=5)",
            s1i[50:52] != words[50:52])
    t.check("AB1a expected is 16384B, not AB0's 6144B",
            AB1.AB1_EXPECTED_BYTES == 16384
            and AB1.AB1_EXPECTED_BYTES != 6144)

    # Negatives: each dangerous mutation must be rejected.
    bad = words.copy()
    bad[8] = G.COUNT_READ_WORD
    t.check("negative: count read at word8", bool(AB1.check_ab1a_words(bad)))
    bad = words.copy()
    bad[8] = AB1.AB1_COUNT_UPDATE_WORD
    t.check("negative: count update at word8",
            bool(AB1.check_ab1a_words(bad)))
    bad = words.copy()
    bad[34] = A.nop()
    t.check("negative: missing marker 34", bool(AB1.check_ab1a_words(bad)))
    bad = words.copy()
    bad[50] = A.nop()
    t.check("negative: missing T=4 a00", bool(AB1.check_ab1a_words(bad)))
    bad = words.copy()
    bad[51] = A.nop()
    t.check("negative: missing T=9 a00", bool(AB1.check_ab1a_words(bad)))
    bad = words.copy()
    bad[52] = A.nop()
    t.check("negative: missing load wait", bool(AB1.check_ab1a_words(bad)))
    bad = words.copy()
    bad[56] = A.nop()
    t.check("negative: missing a20", bool(AB1.check_ab1a_words(bad)))
    bad = words.copy()
    bad[57] = A.nop()
    t.check("negative: missing store wait",
            bool(AB1.check_ab1a_words(bad)))
    bad = words.copy()
    bad[149] = A.nop()
    t.check("negative: missing sync7", bool(AB1.check_ab1a_words(bad)))
    bad = words.copy()
    bad[152] = A.nop()
    t.check("negative: missing cleanup", bool(AB1.check_ab1a_words(bad)))
    bad = words.copy()
    bad[156] = A.nop()
    t.check("negative: missing C_SETUP", bool(AB1.check_ab1a_words(bad)))
    bad = words.copy()
    bad[180] = A.nop()
    t.check("negative: missing EXIT", bool(AB1.check_ab1a_words(bad)))
    bad = words.copy()
    bad[181] = words[34]
    t.check("negative: non-NOP padding", bool(AB1.check_ab1a_words(bad)))
    bad = words.copy()
    bad[181] = A.word(0xD4C, 0x02, 0, reg=0)
    t.check("negative: inserted d4c/02 backedge",
            bool(AB1.check_ab1a_words(bad)))
    bad = words.copy()
    bad[181] = G.COUNT_READ_WORD
    t.check("negative: inserted count read",
            bool(AB1.check_ab1a_words(bad)))
    bad = words.copy()
    bad[37] = A.movi_v(4, 0x800)
    t.check("negative: changed word37", bool(AB1.check_ab1a_words(bad)))
    bad = words.copy()
    bad[45] = A.nop()
    t.check("negative: missing row0 first movi",
            bool(AB1.check_ab1a_words(bad)))
    bad = words.copy()
    bad[51] = A.word(0xA00, 0x00, 0x04100000 | (5 << 12), reg=3, b5l=0)
    t.check("negative: T=9 changed to T=5",
            bool(AB1.check_ab1a_words(bad)))
    bad = words.copy()
    bad[50] = A.word(0xA00, 0x00, 0x04100000 | (5 << 12), reg=2, b5l=0)
    t.check("negative: T=4 changed to T=5",
            bool(AB1.check_ab1a_words(bad)))
    bad = words.copy()
    bad[51] = A.word(0xA00, 0x00, 0x04100000 | (9 << 12), reg=2, b5l=0)
    t.check("negative: T=9 reg changed", bool(AB1.check_ab1a_words(bad)))
    bad = words.copy()
    bad[47] = A.movi_v(9, 0x804)
    t.check("negative: wrong v9 offset", bool(AB1.check_ab1a_words(bad)))
    bad = words.copy()
    bad[136] = A.nop()
    t.check("negative: missing row7 first movi",
            bool(AB1.check_ab1a_words(bad)))
    bad = words.copy()
    bad[148] = A.nop()
    t.check("negative: missing row7 store wait",
            bool(AB1.check_ab1a_words(bad)))
    bad = words.copy()
    bad[8] = stock[8]
    bad[181] = AB1.AB1_W_SYNC7
    t.check("negative: altered word8 and padding",
            bool(AB1.check_ab1a_words(bad)))
    t.check("check_ab1a_words accepts only exact 192 words",
            bool(AB1.check_ab1a_words(words[:-1])))


def test_semantics(t: _T) -> None:
    x = AB1.make_ab1a_input()
    t.eq("input shape", x.shape, (8, 512))
    t.eq("input dtype", str(x.dtype), "float32")
    t.check("input contiguous C", x.flags.c_contiguous)
    t.check("input finite", bool(np.all(np.isfinite(x))))
    t.eq("input bytes", len(x.astype("<f4").tobytes()), 16384)

    # Rebuild independent seed + edge lanes and A literals.
    rng = np.random.default_rng(20261228)
    b = rng.standard_normal(512).astype(np.float32)
    for lane, value in B_EDGES:
        b[lane] = np.float32(value)
    t.check("B row equals independently seeded RNG+edges",
            np.array_equal(x[0].view(np.uint32), b.view(np.uint32)))
    t.eq("B[0,0] is -0.0 bit pattern", x[0, 0].view(np.uint32),
         0x80000000)
    t.eq("B[0,1]", x[0, 1], np.float32(2.0))
    t.eq("B[0,2]", x[0, 2], np.float32(1e-10))
    t.eq("B[0,511]", x[0, 511], np.float32(1e20))
    a_expected = np.asarray(A_VALUES, dtype=np.float32)
    t.check("A scalars at row1 offsets 0x800+4m",
            np.array_equal(x[1, :8].view(np.uint32),
                           a_expected.view(np.uint32)))
    t.check("row1 rest is zero",
            bool(np.all(x[1, 8:].view(np.uint32) == 0)))
    t.check("rows2..7 are zero",
            bool(np.all(x[2:].view(np.uint32) == 0)))
    t.eq("A[1] is -0.0 bits", x[1, 3].view(np.uint32), 0x80000000)

    ref = _reference_scalar(x)
    sim = AB1.simulate_ab1a(x)
    t.eq("simulate shape", sim.shape, (8, 512))
    t.check("simulate == independent scalar loop (bitwise)",
            np.array_equal(ref.view(np.uint32), sim.view(np.uint32)),
            "maxdiff=%r" % (float(np.max(np.abs(ref - sim))),))
    mat = np.matmul(x[1, :8].reshape(8, 1),
                    x[0, :].reshape(1, 512)).astype(np.float32)
    t.check("expected == independent NumPy matmul (bitwise)",
            np.array_equal(mat.view(np.uint32), sim.view(np.uint32)),
            "maxdiff=%r" % (float(np.max(np.abs(mat - sim))),))
    elf_b, xb_b, yb_b, plan_b, meta_b = AB1.build_ab1a_variant()
    t.check("expected bytes == independent scalar loop",
            yb_b == ref.astype("<f4").tobytes())
    t.eq("expected bytes", len(yb_b), 16384)
    t.eq("expected shape",
         np.frombuffer(yb_b, "<f4").reshape(8, 512).shape, (8, 512))
    t.eq("expected hash", hashlib.sha256(yb_b).hexdigest(),
         FROZEN_AB1A["expected"])
    y = np.frombuffer(yb_b, dtype="<f4").reshape(8, 512)
    t.check("expected finite", bool(np.all(np.isfinite(y))))
    t.check("expected not all zero", any(yb_b))
    t.check("rows with nonzero A have nonzero values",
            all(bool(np.any(y[m].view(np.uint32) != 0))
                for m in (0, 1, 4, 5, 6, 7)))
    t.check("A=0 and A=-0 rows are bitwise zero",
            bool(np.all(y[2].view(np.uint32) == 0))
            and bool(np.all(y[3].view(np.uint32) == 0)))
    # The explicit edge columns (A values are 1.0,-0.5,...,3.25).
    for m in range(8):
        t.check("edge row%d lane0 finite" % m,
                bool(np.isfinite(y[m, 0])))
        t.check("edge row%d lane511 finite" % m,
                bool(np.isfinite(y[m, 511])))
    t.eq("row0 lane0", y[0, 0], np.float32(0.0))
    t.eq("row1 lane0 sign/dtype", str(y[1, 0].dtype), "float32")
    t.eq("row2 lane0", y[2, 0], np.float32(0.0))
    t.eq("row4 lane511", y[4, 511], np.float32(2e20))
    t.eq("row7 lane511", y[7, 511], np.float32(3.25e20))
    # Inputs/expected are not copied from AB0 or S1i.
    t.check("input hash differs from S1i and AB0",
            hashlib.sha256(xb_b).hexdigest() not in
            (FROZEN_S1I["input"], FROZEN_AB0["input"]))
    for what, key in (("expected", "expected"), ("input", "input")):
        t.check("%s hash differs from AB0/S1i" % what,
                meta_b["%s_sha256" % key] not in
                (FROZEN_AB0[key], FROZEN_S1I[key]))
    t.eq("compare bytes metadata", meta_b["compare"]["bytes"], 16384)
    t.eq("compare rows metadata", meta_b["compare"]["rows"], list(range(8)))
    t.eq("computeds rows metadata",
         meta_b["geometry"]["computed_output_rows"], list(range(8)))
    t.eq("undefined rows metadata",
         meta_b["geometry"]["undefined_output_rows"], [])
    t.eq("output buffer bytes", meta_b["geometry"]["output_bytes"], 16384)
    t.eq("valid output bytes", meta_b["valid_output_bytes"], 16384)
    t.eq("valid output bytes metadata",
         meta_b["geometry"]["valid_output_bytes"], 16384)
    t.check("semantic formula includes A[m]*B[0,i]",
            "A[m]*B[0,i]" in meta_b["semantics"])
    t.check("semantics states no FMA and T=9",
            "no FMA" in meta_b["semantics"]
            and "T=9" in meta_b["semantics"])
    # 192 words, but only the 192-word construction is expected.
    t.eq("built word count", meta_b["words"], 192)
    t.eq("elf bytes", meta_b["elf_bytes"], len(elf_b))
    t.eq("plan bytes", len(plan_b), 511)
    t.eq("meta input bytes", meta_b["input_bytes"], 16384)
    t.eq("meta expected bytes", meta_b["expected_bytes"], 16384)


def test_abi_elf(t: _T) -> None:
    t.eq("arg bytes", AB1.AB1_KERNEL_ARG.hex(), "0003020304020502")
    t.eq("abi bytes", AB1.AB1_ABI.hex(), "1c0b00012026000018000000")
    t.eq("info bytes", AB1.AB1_KERNEL_INFO.hex(),
         "000000000000000007000000")
    t.eq("kernel arg raw", list(struct.unpack("<4H", AB1.AB1_KERNEL_ARG)),
         [0x300, 0x302, 0x204, 0x205])
    t.check("ABI helper agrees",
            A.make_abi(28, 11, 128, control_raw=0x2620, mode_raw=0x18)
            == AB1.AB1_ABI)
    t.eq("kernel arg length", len(AB1.AB1_KERNEL_ARG), 8)
    t.eq("kernel info length", len(AB1.AB1_KERNEL_INFO), 12)
    t.eq("kernel abi length", len(AB1.AB1_ABI), 12)
    t.eq("dsmem units", AB1.AB1_DSMEM_UNITS, 128)
    t.eq("dsmem bytes", AB1.AB1_DSMEM_BYTES, 0x20000)

    elfb, words = AB1.build_ab1a_elf()
    t.eq("ELF parse length", len(E.MidaElf.parse(elfb).kernels), 1)
    m = E.MidaElf.parse(elfb)
    pk = m.kernels[0]
    t.eq("kernel name", pk.name, AB1.AB1_KERNEL)
    t.eq("kernel text bytes", pk.text,
         b"".join(struct.pack("<Q", w) for w in words))
    t.eq("kernel words", len(pk.text) // 8, 192)
    t.eq("kernel arg", pk.arg, AB1.AB1_KERNEL_ARG)
    t.eq("kernel abi", pk.abi, AB1.AB1_ABI)
    t.eq("kernel info", pk.info, AB1.AB1_KERNEL_INFO)
    t.eq("kernel dsmem", pk.dsmem, 0x20000)
    t.check("ELF has dsmem symbol",
            any(s.name == "llvm.xmnpu.kernel.%s.dsmem" % AB1.AB1_KERNEL
                and s.size == 0x20000 for s in m.syms))
    t.check("ELF has kernel symbol",
            any(s.name == AB1.AB1_KERNEL and s.kind.startswith("ktext:")
                for s in m.syms))
    t.eq("module name", m.module_name, AB1.AB1_MODULE)
    elfb2, _ = AB1.build_ab1a_elf()
    t.check("ELF build deterministic", elfb == elfb2)
    sha = hashlib.sha256(elfb).hexdigest()
    t.eq("ELF hash", sha, FROZEN_AB1A["elf"])
    t.check("ELF hash differs from AB0 and S1i",
            sha not in (FROZEN_AB0["elf"], FROZEN_S1I["elf"]))
    t.eq("prefix [0:35] stock", words[0:35],
         list(AB1.AB1_STOCK_WORDS[0:35]))
    t.eq("word8 d44", words[8], AB1.AB1_STOCK_WORDS[8])


def test_plan_and_negatives(t: _T) -> None:
    elf_name = AB1.build_ab1a_variant()[4]["elf_name"]
    plan = AB1.gen_ab1a_plan(elf_name)
    issues = AB1.check_ab1a_plan(plan, elf_name)
    t.check("plan valid", not issues, "; ".join(issues))
    t.eq("plan hash", hashlib.sha256(plan.encode()).hexdigest(),
         FROZEN_AB1A["plan"])
    lines = [l for l in plan.splitlines() if l.strip()
             and not l.lstrip().startswith("#")]
    t.eq("plan non-comment lines", len(lines), 3)
    t.check("plan has buf a 16384", "buf a 16384 zero" in lines)
    t.check("plan has buf c 16384", "buf c 16384 zero" in lines)
    node = [l for l in lines if l.startswith("node ")][0]
    t.check("plan node has 4 args",
            sum(1 for p in node.split() if p.startswith("arg=")) == 4)
    t.check("plan has no tma:b", "tma:b" not in node)
    t.check("plan has no u64", "u64:" not in node)
    t.eq("plan args equal pin",
         [p[4:] for p in node.split() if p.startswith("arg=")],
         list(AB1.AB1_PLAN_ARGS))
    t.check("plan geometry 512x8 a",
            "arg=tma:a:3:0:512,8,1:512,8,1,1:512,8,1,1" in node)
    t.check("plan geometry 512x8 c",
            "arg=tma:c:3:1:512,8,1:512,8,1,1:512,8,1,1" in node)
    t.check("plan launch", AB1.AB1_LAUNCH in node)
    t.check("plan references elf", (" " + elf_name + " ") in node)
    t.check("plan references kernel", (" " + AB1.AB1_KERNEL + " ") in node)

    # Negatives.
    t.check("negative plan: missing node",
            bool(AB1.check_ab1a_plan(plan.replace("node n0", "# gone"))))
    t.check("negative plan: tma:b argument",
            bool(AB1.check_ab1a_plan(
                plan.replace("arg=tma:c:", "arg=tma:b:"))))
    t.check("negative plan: u64 count",
            bool(AB1.check_ab1a_plan(
                plan.replace("arg=u32:0 arg=u32:0",
                             "arg=u32:0 arg=u64:7"))))
    t.check("negative plan: extra buffer",
            bool(AB1.check_ab1a_plan(plan.replace(
                "buf c 16384 zero",
                "buf c 16384 zero\nbuf b 16384 zero"))))
    t.check("negative plan: wrong A box width",
            bool(AB1.check_ab1a_plan(plan.replace(
                "512,8,1:512,8,1,1:512,8,1,1",
                "256,8,1:512,8,1,1:256,8,1,1"))))
    t.check("negative plan: wrong C box height",
            bool(AB1.check_ab1a_plan(plan.replace(
                "arg=tma:c:3:1:512,8,1", "arg=tma:c:3:1:512,4,1"))))
    t.check("negative plan: wrong shared",
            bool(AB1.check_ab1a_plan(plan.replace("shared=0x20000",
                                                  "shared=0x10000"))))
    t.check("negative plan: wrong kernel",
            bool(AB1.check_ab1a_plan(
                plan.replace(AB1.AB1_KERNEL, "OtherKernel"))))
    t.check("negative plan: tampered args order",
            bool(AB1.check_ab1a_plan(plan.replace(
                "arg=u32:0 arg=u32:0", "arg=u32:1 arg=u32:0"))))
    t.check("negative plan: seven args",
            bool(AB1.check_ab1a_plan(plan.replace(
                "arg=u32:0 arg=u32:0", "arg=u32:0 arg=u32:0 arg=u32:0"))))
    t.check("negative plan: wrong ELF",
            bool(AB1.check_ab1a_plan(plan, "other.elf")))
    t.check("negative plan: original valid", not AB1.check_ab1a_plan(
        plan, elf_name))


def test_meta_contract(t: _T) -> None:
    _, xb, yb, _, meta = AB1.build_ab1a_variant()
    t.check("meta has contract", isinstance(meta.get("contract"), dict))
    c = meta["contract"]
    t.eq("contract kernel", c["kernel"], AB1.AB1_KERNEL)
    t.eq("contract words", c["words"], 192)
    t.eq("contract ABI vreg", meta["abi"]["vreg"], 11)
    t.eq("contract ABI dsmem units", meta["abi"]["dsmem_units"], 128)
    t.eq("contract arg bytes field", meta["abi"]["arg_bytes"],
         "0003020304020502")
    t.check("contract required mentions word8 d44",
            any("word8" in s and "D44" in s.upper()
                for s in c["required"]))
    t.check("contract required mentions T=9 low",
            any("T=9" in s and "0x04109000" in s for s in c["required"]))
    t.check("contract required says no count/d4c02",
            any("no count" in s or "no d4c/02" in s
                for s in c["required"]))
    t.check("contract forbidden mentions backedge/loop",
            any("d4c/02" in s or "loop" in s
                for s in c["forbidden"]))
    t.check("contract forbids tma:b/AB2",
            any("tma:b" in s and "AB2" in s for s in c["forbidden"]))
    t.eq("compare rows", meta["compare"]["rows"], list(range(8)))
    t.eq("compare bytes", meta["compare"]["bytes"], 16384)
    t.eq("computed rows", meta["geometry"]["computed_output_rows"],
         list(range(8)))
    t.eq("compared rows", meta["geometry"]["compared_output_rows"],
         list(range(8)))
    t.eq("undefined rows", meta["geometry"]["undefined_output_rows"], [])
    t.eq("A rows loaded unused",
         meta["geometry"]["kernel_a_rows_loaded_unused"], [2, 3, 4, 5, 6, 7])
    t.eq("A rows used", meta["geometry"]["kernel_a_rows_used"], [0, 1])
    t.eq("tma store rows", meta["geometry"]["tma_store_rows"], 8)
    t.eq("TMA A box", meta["tma"]["A"]["box"], "512x8 f32")
    t.eq("TMA C box", meta["tma"]["C"]["box"], "512x8 f32")
    t.check("no B descriptor in tma metadata",
            "absent" in str(meta["tma"]["B"]))
    t.check("input row0 is B[0,:]",
            "B[0,:]" in meta["input_row_layout"]["row0"]
            and "20261228" in meta["input_row_layout"]["row0"])
    t.check("input row1 holds A[m] at 0x800+4*m",
            "0x800+4*m" in meta["input_row_layout"]["row1"]
            and "A scalars" in meta["input_row_layout"]["row1"])
    for row in range(2, 8):
        t.eq("input row%d unused zero" % row,
             meta["input_row_layout"]["row%d" % row], "unused zero")
    t.eq("input seed", meta["input_seed"], 20261228)
    t.eq("a_values", meta["a_values"], list(A_VALUES))
    t.eq("valid_output_bytes", meta["valid_output_bytes"], 16384)
    t.eq("expected bytes", meta["expected_bytes"], 16384)
    t.eq("expected from meta is 8x512", len(yb), 16384)
    t.check("semantics has sequential no-FMA formula",
            "no FMA" in meta["semantics"]
            and "A[m]*B[0,i]" in meta["semantics"]
            and "T=9" in meta["semantics"])
    t.check("semantics does not say T=5",
            "T=5" not in meta["semantics"])
    t.check("diff vs stock has 144 and 192",
            any("192" in s and "144" in s
                for s in meta["differences_vs_stock"]))
    t.check("diff vs S1d has 144",
            any("144" in s for s in meta["differences_vs_s1d"]))
    t.check("diff vs S1i has 176",
            any("176" in s for s in meta["differences_vs_s1i"]))
    t.check("diff vs AB0 has 144",
            any("144" in s for s in meta["differences_vs_ab0"]))
    t.check("diff vs AB0 has 192",
            any("192" in s for s in meta["differences_vs_ab0"]))
    t.check("diff vs rowparam has 128",
            any("128" in s for s in meta["differences_vs_rowparam"]))
    t.check("risks mention first risk/A window",
            any("first new risk" in s and "A window" in s
                for s in meta["risks"]))
    t.check("contract guard says unregistered window prerequisite",
            "not registered" in c["guard"]
            and "lead-approved" in c["guard"])
    t.eq("contract valid output bytes", c["valid_output_bytes"], 16384)
    t.eq("contract artifact dir", c["artifact_dir"], AB1.AB1_DIR_DEFAULT)
    t.eq("contract artifacts count", len(c["artifacts"]), 6)
    t.check("contract artifact sha includes expected",
            c["sha256"]["expected"] == FROZEN_AB1A["expected"])
    t.eq("meta device_verified", meta["device_verified"], False)
    t.eq("meta probe", meta["probe"], "P2-AB1a")
    t.eq("meta template", meta["template"], "gemm_probe_ab1a_f32")
    t.eq("meta module", meta["module"], "probe_p2_gemm_ab1a.mida")
    t.eq("meta input bytes", meta["input_bytes"], len(xb))
    t.eq("meta expected bytes field", meta["expected_bytes"], len(yb))
    t.eq("meta input sha", meta["input_sha256"], FROZEN_AB1A["input"])
    t.eq("meta expected sha", meta["expected_sha256"],
         FROZEN_AB1A["expected"])
    t.eq("meta plan sha", meta["plan_sha256"], FROZEN_AB1A["plan"])
    t.eq("meta elf sha", meta["sha256"], FROZEN_AB1A["elf"])
    t.check("plan args have no tma:b",
            all(not a.startswith("tma:b:") for a in meta["plan"]["args"]))
    t.check("no u64 in plan args",
            all(not a.startswith("u64:") for a in meta["plan"]["args"]))
    t.eq("4 plan args", len(meta["plan"]["args"]), 4)
    t.eq("meta layout rows", len(meta["layout"]["row_groups"]), 8)
    t.eq("layout first row start", meta["layout"]["row_groups"][0]["start"], 45)
    t.eq("layout last row start", meta["layout"]["row_groups"][-1]["start"], 136)
    t.eq("layout T9 positions",
         meta["layout"]["a00_positions"], list(AB1.AB1_A00_POSITIONS))
    t.eq("layout word8", meta["layout"]["word8"],
         "stock d44 0xD44F7F0200000017")
    t.eq("layout T9 word", meta["layout"]["t9_word"],
         "0xA000300004109000 (reg3, low 0x04109000)")
    t.eq("layout T4 word", meta["layout"]["t4_word"],
         "0xA000200004104000 (reg2, low 0x04104000)")


def test_artifacts_determinism_and_tamper(t: _T) -> None:
    expected_names = {
        "probe_ProbeGemmAb1aM8K1N512F32_85a8761e4e.elf",
        "gemm_ab1a_m8k1n512.xkg",
        "gemm_ab1a_m8k1n512.input.bin",
        "gemm_ab1a_m8k1n512.expected.bin",
        "meta.json",
        "SHA256SUMS",
    }
    t.check("artifact dir exists", os.path.isdir(AB1_DIR), AB1_DIR)
    if not os.path.isdir(AB1_DIR):
        return
    actual = set(os.listdir(AB1_DIR))
    t.eq("artifact file set", actual, expected_names)
    t.eq("artifact file count", len(actual), 6)

    sums_path = os.path.join(AB1_DIR, "SHA256SUMS")
    with open(sums_path, "rb") as fh:
        sums_bytes = fh.read()
    t.eq("SHA256SUMS hash", hashlib.sha256(sums_bytes).hexdigest(),
         FROZEN_AB1A["sha256sums"])
    listed = {}
    for line in sums_bytes.decode().splitlines():
        if not line.strip():
            continue
        digest, name = line.split("  ", 1)
        listed[name] = digest
    t.eq("SHA256SUMS lists 5 files", set(listed),
         expected_names - {"SHA256SUMS"})
    for name, digest in listed.items():
        with open(os.path.join(AB1_DIR, name), "rb") as fh:
            data = fh.read()
        t.check("sha256 %s" % name,
                hashlib.sha256(data).hexdigest() == digest)
    for name, key in (
            ("gemm_ab1a_m8k1n512.expected.bin", "expected"),
            ("gemm_ab1a_m8k1n512.input.bin", "input"),
            ("gemm_ab1a_m8k1n512.xkg", "plan"),
            ("probe_ProbeGemmAb1aM8K1N512F32_85a8761e4e.elf", "elf")):
        t.eq("pinned %s" % key, listed[name], FROZEN_AB1A[key])

    elfb, xb, yb, plan, meta_now = AB1.build_ab1a_variant()
    with open(os.path.join(AB1_DIR, meta_now["elf_name"]), "rb") as fh:
        t.eq("elf file == build", fh.read(), elfb)
    with open(os.path.join(AB1_DIR, meta_now["plan_name"]), "rb") as fh:
        t.eq("plan file == build", fh.read(), plan.encode())
    with open(os.path.join(AB1_DIR, meta_now["input_name"]), "rb") as fh:
        t.eq("input file == build", fh.read(), xb)
    with open(os.path.join(AB1_DIR, meta_now["expected_name"]), "rb") as fh:
        t.eq("expected file == build", fh.read(), yb)
    with open(os.path.join(AB1_DIR, "meta.json"), "rb") as fh:
        meta_bytes = fh.read()
    t.eq("meta.json hash", hashlib.sha256(meta_bytes).hexdigest(),
         FROZEN_AB1A["meta"])
    t.check("meta file == build", json.loads(meta_bytes)
            == json.loads(json.dumps(meta_now)))
    t.check("built artifact checker clean",
            not AB1.check_ab1a_artifacts(AB1_DIR),
            "; ".join(AB1.check_ab1a_artifacts(AB1_DIR)))

    # CLI --build twice into temp directories, then --check.
    with tempfile.TemporaryDirectory() as td1, \
            tempfile.TemporaryDirectory() as td2:
        cp1 = subprocess.run(
            [sys.executable, GEN, "--build", "--out-dir", td1],
            cwd=ROOT, capture_output=True, text=True, timeout=120)
        cp2 = subprocess.run(
            [sys.executable, GEN, "--build", "--out-dir", td2],
            cwd=ROOT, capture_output=True, text=True, timeout=120)
        t.eq("--build rc 1", cp1.returncode, 0)
        t.eq("--build rc 2", cp2.returncode, 0)
        t.check("--build prints summary",
                "AB1a words=192" in cp1.stdout, cp1.stdout + cp1.stderr)
        t.eq("--build stderr empty", cp1.stderr, "")
        t.eq("replay file set", set(os.listdir(td1)), expected_names)
        t.eq("second replay file set", set(os.listdir(td2)), expected_names)
        for name in sorted(expected_names):
            with open(os.path.join(td1, name), "rb") as fh:
                a = fh.read()
            with open(os.path.join(td2, name), "rb") as fh:
                b = fh.read()
            with open(os.path.join(AB1_DIR, name), "rb") as fh:
                c = fh.read()
            t.check("two --build byte-identical %s" % name, a == b)
            t.check("replay == artifact %s" % name, a == c)
        cp3 = subprocess.run(
            [sys.executable, GEN, "--check", "--out-dir", td1],
            cwd=ROOT, capture_output=True, text=True, timeout=120)
        t.eq("--check rc good", cp3.returncode, 0)
        t.check("--check prints OK", "AB1a CHECK: OK" in cp3.stdout,
                cp3.stdout + cp3.stderr)
        # Wrong SHA / changed bytes: --check must fail.
        with tempfile.TemporaryDirectory() as bad:
            bad_dir = os.path.join(bad, "ab1")
            shutil.copytree(td1, bad_dir)
            bad_input = os.path.join(bad_dir, "gemm_ab1a_m8k1n512.input.bin")
            with open(bad_input, "rb") as fh:
                data = bytearray(fh.read())
            data[0] ^= 0x01
            with open(bad_input, "wb") as fh:
                fh.write(data)
            cp4 = subprocess.run(
                [sys.executable, GEN, "--check", "--out-dir", bad_dir],
                cwd=ROOT, capture_output=True, text=True, timeout=120)
            t.eq("--check rc tampered input", cp4.returncode, 1)
            t.check("--check reports FAIL on tampered input",
                    "AB1a CHECK: FAIL" in cp4.stdout
                    and "gemm_ab1a_m8k1n512.input.bin" in cp4.stdout,
                    cp4.stdout + cp4.stderr)
            t.check("in-memory checker rejects tampered input",
                    bool(AB1.check_ab1a_artifacts(bad_dir)))
        # Tampered SHA256SUMS list line.
        with tempfile.TemporaryDirectory() as bad:
            bad_dir = os.path.join(bad, "ab1")
            shutil.copytree(td1, bad_dir)
            sums_file = os.path.join(bad_dir, "SHA256SUMS")
            with open(sums_file, "r") as fh:
                lines = fh.readlines()
            lines[0] = lines[0].replace("  ", "  x", 1)
            with open(sums_file, "w") as fh:
                fh.writelines(lines)
            t.check("in-memory checker rejects malformed SHA256SUMS",
                    bool(AB1.check_ab1a_artifacts(bad_dir)))
        # Missing artifact and wrong meta.
        with tempfile.TemporaryDirectory() as bad:
            bad_dir = os.path.join(bad, "ab1")
            shutil.copytree(td1, bad_dir)
            os.remove(os.path.join(bad_dir, "gemm_ab1a_m8k1n512.xkg"))
            t.check("checker rejects missing plan",
                    any("missing artifact" in s
                        for s in AB1.check_ab1a_artifacts(bad_dir)))
        with tempfile.TemporaryDirectory() as bad:
            bad_dir = os.path.join(bad, "ab1")
            shutil.copytree(td1, bad_dir)
            meta_path = os.path.join(bad_dir, "meta.json")
            with open(meta_path, "w") as fh:
                fh.write("{}\n")
            t.check("checker rejects altered meta",
                    bool(AB1.check_ab1a_artifacts(bad_dir)))


def test_isolation_and_regressions(t: _T) -> None:
    with open(GEN) as fh:
        src = fh.read()
    t.check("generator does not import S1 static generator",
            "import xmnpu_p2_gemm_static" not in src
            and "from xmnpu_p2_gemm_static" not in src)
    t.check("generator does not import AB0 generator",
            "import xmnpu_p2_gemm_ab " not in src
            and "from xmnpu_p2_gemm_ab " not in src
            and "import xmnpu_p2_gemm_ab\n" not in src)
    t.check("generator does not import AB0 device gate",
            "xmnpu_p2_gemm_ab_device" not in src)
    t.check("generator has no subprocess/adb/device code",
            "subprocess" not in src and "adb " not in src
            and "device.py" not in src)
    t.check("generator file is under tools", os.path.dirname(GEN) == HERE)
    t.check("new input/expected names are AB1a-specific",
            "gemm_ab1a" in AB1.AB1_STEM)
    t.check("AB1a names differ from AB0/S1i",
            "gemm_ab0" not in AB1.AB1_STEM
            and "gemm_static_s1i" not in AB1.AB1_STEM)
    t.eq("target row count", AB1.AB1_M, 8)
    t.eq("target K", AB1.AB1_K, 1)
    t.eq("target N", AB1.AB1_N, 512)
    t.eq("input seed", AB1.AB1_INPUT_SEED, 20261228)
    t.eq("expected bytes", AB1.AB1_EXPECTED_BYTES, 16384)
    t.eq("valid output bytes", AB1.AB1_VALID_OUTPUT_BYTES, 16384)
    t.check("no 3-descriptor/B metadata",
            "tma:b" not in AB1.gen_ab1a_plan("x.elf"))
    t.check("AB0 files not imported as source of truth",
            "FROZEN_AB0" not in src and "AB0_" not in src)
    t.check("plan has no tma:b", all(
        not a.startswith("tma:b:") for a in AB1.AB1_PLAN_ARGS))
    t.check("plan has no u64", all(
        not a.startswith("u64:") for a in AB1.AB1_PLAN_ARGS))


def main() -> int:
    t = _T()
    test_words_and_negatives(t)
    test_semantics(t)
    test_abi_elf(t)
    test_plan_and_negatives(t)
    test_meta_contract(t)
    test_artifacts_determinism_and_tamper(t)
    test_isolation_and_regressions(t)
    print("AB1a TEST: passed=%d failed=%d" % (t.passed, t.failed))
    for f in t.failures:
        print("  - " + f)
    return 1 if t.failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
