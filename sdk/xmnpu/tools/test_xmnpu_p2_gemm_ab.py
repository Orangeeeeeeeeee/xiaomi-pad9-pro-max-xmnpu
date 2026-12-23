#!/usr/bin/env python3
"""Offline tests for P2-AB0 (first true static A*B probe, M=3 K=2 N=512 f32).

Run:
    tools/mlvenv/bin/python tools/test_xmnpu_p2_gemm_ab.py

The tests cover: the fixed 144-word construction and its negatives, the
stock/S1d/S1i boundary positions, independent scalar f32 semantics, the
3-row expected layout, ABI/ELF parse and symbols, plan validation and
negatives, meta/contract, byte-identical --emit replay, pinned artifact
SHA-256 values, and isolation from the S1 family generator.

These tests are offline only.  They never touch adb/the device and never
modify the guard.
"""
from __future__ import annotations

import hashlib
import json
import os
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
import xmnpu_p2_gemm_ab as AB  # noqa: E402
import xmnpu_p2_gemm_static as G  # noqa: E402

AB0_DIR = os.path.join(ROOT, "artifacts", "xmnpu", "p2gemm_static", "ab0")
GEN = os.path.join(HERE, "xmnpu_p2_gemm_ab.py")

# Pinned current emission (offline).  Any intentional recipe change must
# re-emit, re-pin these values, and update notes/xmnpu-p2-gemm-ab.md.
FROZEN_AB0 = {
    "elf": "30b9ed37007321ec4c75e4049c321a0872f89b00ddf5e254e21bc82215897235",
    "plan": "070012066df3340af3100b14c3b7d7604b1b0991787514c34bb3625881f5e226",
    "input": "d9a8b8d80a57e278df8962f12f7b1c101a84bcd57261ee460d79ed6684bbbb33",
    "expected": "c49be9999e9014c81078f25b3885ee892dfa007986fded3c8b02b7e6aa04bd59",
    "meta": "3ad4c29ffae83e3e1960aad4a8afe61d55de38c847657d4ecd7b8b4149365b68",
    "sha256sums": "4ba7aa87d5c2d8d559ad4c887450222a21b641c19a2ba0074c7246d40d7ee7a5",
}
FROZEN_S1I = {
    "elf": "69dc52d4201420cf186337b54ca09fef45370fbef7127b2971215fd4acd83515",
    "plan": "cba8309f90cedbe647b5c1f831f4830308d408f47851e30a9d92cd6e0e1b28aa",
    "input": "c2ecafa38dd459103b0d0b10faf29391010c5ccbc32880e83f803eaac3ca81ff",
    "expected": "ff0d658117e6f77e4377a37f4ebd8163ba0325e9ec0b80ae63c9711fc127fb0e",
}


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
    a = np.empty((3, 2), dtype=np.float32)
    for m in range(3):
        for k in range(2):
            a[m, k] = arr[2 + 2 * m + k, 0]
    b = arr[0:2, :].copy()
    ref = np.empty((3, 512), dtype=np.float32)
    for m in range(3):
        for i in range(512):
            acc = np.float32(0.0)
            for k in range(2):
                prod = np.float32(np.float32(a[m, k]) * np.float32(b[k, i]))
                acc = np.float32(np.float32(acc) + prod)
            ref[m, i] = acc
    return ref


def test_words(t: _T) -> None:
    words = AB.build_ab0_words()
    issues = AB.check_ab0_words(words)
    t.check("words.check_ab0_words clean", not issues, "; ".join(issues))
    t.eq("words.length", len(words), 144)
    t.eq("words.text_bytes", len(words) * 8, 1152)

    s1i = G.build_s1c_words("i")
    s1d = G.build_s1c_words("d")
    stock = list(AB.AB0_STOCK_WORDS)
    t.eq("prefix equals S1i[0:35]", words[0:35], s1i[0:35])
    t.eq("init 35..44 equals S1i", words[35:45], s1i[35:45])
    t.eq("word37 v4=0 (S1i form)", words[37], A.movi_v(4, 0))
    t.check("S1d word37 is v4=0x800 (contrast)", s1d[37] == A.movi_v(4, 0x800))
    t.eq("word8 stock d44", words[8], stock[8])
    t.eq("word34 marker", words[34], AB.AB0_D4C06_WORD)
    t.eq("word110 marker", words[110], AB.AB0_D4C06_WORD)
    t.check("no count read", all(w != G.COUNT_READ_WORD for w in words))
    t.check("no count update", all(w != AB.AB0_COUNT_UPDATE_WORD for w in words))
    t.check("no d02/13 count form",
            not any(((w >> 52) & 0xFFF) == 0xD02 and
                    ((w >> 32) & 0xFF) == 0x13 for w in words))
    t.check("no d4c/02 backedge",
            not any(((w >> 52) & 0xFFF) == 0xD4C and
                    ((w >> 32) & 0xFF) == 0x02 for w in words))
    t.check("no tma:b possible in a static emitter (no B desc)",
            "tma:b" not in AB.gen_ab0_plan("x.elf"))

    # Exact row groups and per-group instruction fields.
    for row in range(3):
        g = words[45 + 21 * row:66 + 21 * row]
        t.eq("row%d group equals emitter" % row, g, AB.ab0_row_group(row))
        t.eq("row%d has 2 load waits" % row,
             g.count(AB.AB0_W_SYNC_LOW0), 2)
        t.eq("row%d has 1 store wait" % row,
             g.count(AB.AB0_W_SYNC_WAIT), 1)
        t.eq("row%d has 1 a20" % row,
             sum(1 for w in g if ((w >> 52) & 0xFFF) == 0xA20), 1)
        t.eq("row%d has 4 a00" % row,
             sum(1 for w in g if ((w >> 52) & 0xFFF) == 0xA00), 4)
        for pos in (5, 6, 14, 15):
            w = g[pos]
            t.eq("row%d word%d T" % (row, pos), (w >> 12) & 0xF,
                 4 if pos in (5, 14) else 5)
            t.eq("row%d word%d reg" % (row, pos), A.reg_of(w),
                 2 if pos in (5, 14) else 3)
        t.eq("row%d a20 T=8 reg=1" % row,
             (((g[19] >> 12) & 0xF), A.reg_of(g[19])), (8, 1))
        t.eq("row%d v5 offsets (k=0,k=1)" % row,
             (g[2] & 0xFFFFFFFF, g[13] & 0xFFFFFFFF),
             (0x800 * (2 + 2 * row), 0x800 * (3 + 2 * row)))
        t.eq("row%d v8 C offset" % row, g[3] & 0xFFFFFFFF,
             0x10000 + 0x800 * row)
        t.eq("row%d acc reset before add" % row, g[8], AB.AB0_W_ACC0)

    # Tail and stock-boundary checks.
    t.eq("tail syncs and marker", words[108:111],
         [AB.AB0_W_SYNC7, AB.AB0_W_SYNC3, AB.AB0_D4C06_WORD])
    t.eq("cleanup 111..114", words[111:115], s1i[146:150])
    t.eq("C_SETUP 115..138", words[115:139], s1i[150:174])
    t.eq("EXIT word139", words[139], s1i[174])
    t.eq("only 4 NOP pad words", words[140:], [A.nop()] * 4)
    t.eq("a00 positions", [i for i, w in enumerate(words)
                          if ((w >> 52) & 0xFFF) == 0xA00],
         list(AB.AB0_A00_POSITIONS))
    t.eq("a20 positions", [i for i, w in enumerate(words)
                          if ((w >> 52) & 0xFFF) == 0xA20],
         list(AB.AB0_A20_POSITIONS))
    t.eq("load-wait positions", [i for i, w in enumerate(words)
                                 if w == AB.AB0_W_SYNC_LOW0],
         list(AB.AB0_LOAD_WAIT_POSITIONS))
    t.eq("store-wait positions", [i for i, w in enumerate(words)
                                  if w == AB.AB0_W_SYNC_WAIT],
         list(AB.AB0_STORE_WAIT_POSITIONS))
    t.eq("d44 positions", [i for i, w in enumerate(words)
                          if ((w >> 52) & 0xFFF) == 0xD44],
         list(AB.AB0_D44_POSITIONS))
    t.eq("marker positions", [i for i, w in enumerate(words)
                             if w == AB.AB0_D4C06_WORD],
         list(AB.AB0_MARKER_POSITIONS))

    # Explicit semantic non-reuse / contract comparisons.
    t.eq("AB0 words != S1i (length 176 vs 144)",
         len(AB.build_ab0_words()), 144)
    t.check("AB0 words != S1i words", words != s1i)
    t.check("AB0 contains no 8-row a20 stores",
            sum(1 for w in words if ((w >> 52) & 0xFFF) == 0xA20) == 3)
    t.check("AB0 input/expected differ from all known S1i files",
            all(sha != FROZEN_S1I[what]
                for sha, what in (
                    (AB.build_ab0_variant()[4]["sha256"], "elf"),
                    (AB.build_ab0_variant()[4]["plan_sha256"], "plan"),
                    (AB.build_ab0_variant()[4]["input_sha256"], "input"),
                    (AB.build_ab0_variant()[4]["expected_sha256"],
                     "expected"))))

    # Negatives: each dangerous mutation must be rejected.
    bad = words.copy()
    bad[8] = G.COUNT_READ_WORD
    t.check("negative: count read at word8", bool(AB.check_ab0_words(bad)))
    bad = words.copy()
    bad[8] = AB.AB0_COUNT_UPDATE_WORD
    t.check("negative: count update at word8",
            bool(AB.check_ab0_words(bad)))
    bad = words.copy()
    bad[34] = A.nop()
    t.check("negative: missing marker 34", bool(AB.check_ab0_words(bad)))
    bad = words.copy()
    bad[50] = A.nop()
    t.check("negative: missing a00", bool(AB.check_ab0_words(bad)))
    bad = words.copy()
    bad[52] = A.nop()
    t.check("negative: missing load wait", bool(AB.check_ab0_words(bad)))
    bad = words.copy()
    bad[64] = A.nop()
    t.check("negative: missing a20", bool(AB.check_ab0_words(bad)))
    bad = words.copy()
    bad[65] = A.nop()
    t.check("negative: missing store wait", bool(AB.check_ab0_words(bad)))
    bad = words.copy()
    bad[108] = A.nop()
    t.check("negative: missing sync7", bool(AB.check_ab0_words(bad)))
    bad = words.copy()
    bad[111] = A.nop()
    t.check("negative: missing cleanup", bool(AB.check_ab0_words(bad)))
    bad = words.copy()
    bad[139] = A.nop()
    t.check("negative: missing EXIT", bool(AB.check_ab0_words(bad)))
    bad = words.copy()
    bad[140] = words[34]
    t.check("negative: non-NOP padding", bool(AB.check_ab0_words(bad)))
    bad = words.copy()
    bad[140] = A.word(0xD4C, 0x02, 0, reg=0)
    t.check("negative: inserted d4c/02 backedge",
            bool(AB.check_ab0_words(bad)))
    bad = words.copy()
    bad[37] = A.movi_v(4, 0x800)
    t.check("negative: changed word37",
            bool(AB.check_ab0_words(bad)))
    bad = words.copy()
    bad[45] = A.nop()
    t.check("negative: missing row0 first movi",
            bool(AB.check_ab0_words(bad)))


def test_semantics(t: _T) -> None:
    x = AB.make_ab0_input()
    t.eq("input shape", x.shape, (8, 512))
    t.eq("input dtype", str(x.dtype), "float32")
    t.check("input contiguous C", x.flags.c_contiguous)
    t.check("input finite", bool(np.all(np.isfinite(x))))
    t.eq("input bytes", x.astype("<f4").tobytes().__len__(), 16384)

    # B rows are a fixed seeded RNG, A rows are uniform literals.
    rng = np.random.default_rng(20261227)
    b = rng.standard_normal((2, 512)).astype(np.float32)
    b[0, 0] = np.float32(-0.0)
    b[1, 0] = np.float32(1.0)
    b[0, 1] = np.float32(2.0)
    b[1, 1] = np.float32(-3.0)
    b[0, 2] = np.float32(1e-20)
    b[1, 2] = np.float32(-1e-20)
    b[0, 511] = np.float32(1e20)
    b[1, 511] = np.float32(-1e20)
    t.check("B rows equal independently seeded RNG+edges",
            np.array_equal(x[0:2].view(np.uint32), b.view(np.uint32)))
    t.eq("B[0,0] is -0.0 bit pattern", x[0, 0].view(np.uint32),
         0x80000000)
    a_expected = np.array([[1.0, 2.0], [-3.0, 4.5], [0.25, -0.5]],
                          dtype=np.float32)
    for m in range(3):
        for k in range(2):
            row = 2 + 2 * m + k
            t.check("A row %d is uniform %r" % (row, float(a_expected[m, k])),
                    bool(np.all(x[row] == np.float32(a_expected[m, k]))),
                    "row=%r" % (x[row][:3],))
    t.check("row 0 starts with B0; B0[0] -0.0",
            x[0, 0].view(np.uint32) == 0x80000000)

    ref = _reference_scalar(x)
    sim = AB.simulate_ab0(x)
    t.eq("simulate shape", sim.shape, (3, 512))
    t.check("simulate == independent scalar loop (bitwise)",
            np.array_equal(ref.view(np.uint32), sim.view(np.uint32)),
            "maxdiff=%r" % (float(np.max(np.abs(ref - sim))),))
    elf_b, xb_b, yb_b, plan_b, meta_b = AB.build_ab0_variant()
    t.check("expected bytes == independent scalar loop",
            yb_b == ref.astype("<f4").tobytes())
    t.eq("expected bytes", len(yb_b), 6144)
    t.eq("expected shape", np.frombuffer(yb_b, "<f4").reshape(3, 512).shape,
         (3, 512))
    t.eq("expected hash", hashlib.sha256(yb_b).hexdigest(),
         FROZEN_AB0["expected"])
    # Check the explicit edge columns from the recipe.
    y = np.frombuffer(yb_b, dtype="<f4").reshape(3, 512)
    for m in range(3):
        t.check("output row%d lane0 finite" % m, bool(np.isfinite(y[m, 0])))
        t.check("output row%d lane511 finite" % m,
                bool(np.isfinite(y[m, 511])))
    t.eq("row0 lane0", y[0, 0], np.float32(2.0))
    t.eq("row1 lane0", y[1, 0], np.float32(4.5))
    t.eq("row2 lane0", y[2, 0], np.float32(-0.5))
    t.eq("row0 lane511", y[0, 511], np.float32(-1e20))
    # A window's row count is 8, output rows 3..7 are not in expected.
    t.eq("undefined output rows metadata",
         meta_b["geometry"]["undefined_output_rows"], [3, 4, 5, 6, 7])
    t.eq("compare bytes metadata", meta_b["compare"]["bytes"], 6144)
    t.eq("output buffer bytes", meta_b["geometry"]["output_bytes"], 16384)
    # The input bytes are a packaged tensor rather than any S1 file.
    t.check("input hash differs from S1i",
            hashlib.sha256(xb_b).hexdigest() != FROZEN_S1I["input"])
    t.check("expected hash differs from S1i",
            hashlib.sha256(yb_b).hexdigest() != FROZEN_S1I["expected"])
    t.check("expected not all-zero", any(yb_b))


def test_abi_elf(t: _T) -> None:
    t.eq("arg bytes", AB.AB0_KERNEL_ARG.hex(), "0003020304020502")
    t.eq("abi bytes", AB.AB0_ABI.hex(), "1c0b00012026000018000000")
    t.eq("info bytes", AB.AB0_KERNEL_INFO.hex(),
         "000000000000000007000000")
    t.eq("kernel arg raw", list(struct.unpack("<4H", AB.AB0_KERNEL_ARG)),
         [0x300, 0x302, 0x204, 0x205])
    t.check("ABI helper agrees",
            A.make_abi(28, 11, 128, control_raw=0x2620, mode_raw=0x18)
            == AB.AB0_ABI)
    t.eq("kernel arg length", len(AB.AB0_KERNEL_ARG), 8)
    t.eq("kernel info length", len(AB.AB0_KERNEL_INFO), 12)
    t.eq("kernel abi length", len(AB.AB0_ABI), 12)
    t.eq("dsmem units", AB.AB0_DSMEM_UNITS, 128)
    t.eq("dsmem bytes", AB.AB0_DSMEM_BYTES, 0x20000)

    elfb, words = AB.build_ab0_elf()
    t.eq("ELF parse length", len(E.MidaElf.parse(elfb).kernels), 1)
    m = E.MidaElf.parse(elfb)
    pk = m.kernels[0]
    t.eq("kernel name", pk.name, AB.AB0_KERNEL)
    t.eq("kernel text bytes", pk.text,
         b"".join(struct.pack("<Q", w) for w in words))
    t.eq("kernel words", len(pk.text) // 8, 144)
    t.eq("kernel arg", pk.arg, AB.AB0_KERNEL_ARG)
    t.eq("kernel abi", pk.abi, AB.AB0_ABI)
    t.eq("kernel info", pk.info, AB.AB0_KERNEL_INFO)
    t.eq("kernel dsmem", pk.dsmem, 0x20000)
    t.check("ELF has dsmem symbol",
            any(s.name == "llvm.xmnpu.kernel.%s.dsmem" % AB.AB0_KERNEL
                and s.size == 0x20000 for s in m.syms))
    t.check("ELF has kernel symbol",
            any(s.name == AB.AB0_KERNEL and s.kind.startswith("ktext:")
                for s in m.syms))
    t.check("module name", m.module_name == AB.AB0_MODULE)
    # Deterministic construction and no reuse of old SHAs.
    elfb2, _ = AB.build_ab0_elf()
    t.check("ELF build deterministic", elfb == elfb2)
    sha = hashlib.sha256(elfb).hexdigest()
    t.eq("ELF hash", sha, FROZEN_AB0["elf"])
    t.check("ELF hash differs from S1i", sha != FROZEN_S1I["elf"])
    # Layout claims: a00/a20 and stock boundary.
    t.eq("prefix [0:35] stock", words[0:35],
         list(AB.AB0_STOCK_WORDS[0:35]))
    t.eq("word8 d44", words[8], AB.AB0_STOCK_WORDS[8])


def test_plan(t: _T) -> None:
    elf_name = "probe_test.elf"
    plan = AB.gen_ab0_plan(elf_name)
    t.check("plan valid", not AB.check_ab0_plan(plan, elf_name),
            "; ".join(AB.check_ab0_plan(plan, elf_name)))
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
    t.check("plan geometry 512x8 a", "arg=tma:a:3:0:512,8,1:512,8,1,1:"
            "512,8,1,1" in node)
    t.check("plan geometry 512x8 c", "arg=tma:c:3:1:512,8,1:512,8,1,1:"
            "512,8,1,1" in node)
    t.check("plan launch", AB.AB0_LAUNCH in node)
    t.check("plan references elf", (" " + elf_name + " ") in node)
    t.check("plan references kernel", (" " + AB.AB0_KERNEL + " ") in node)

    # Negatives.
    t.check("negative plan: missing node",
            bool(AB.check_ab0_plan(plan.replace("node n0", "# gone"))))
    t.check("negative plan: tma:b argument",
            bool(AB.check_ab0_plan(
                plan.replace("arg=tma:c:", "arg=tma:b:"))))
    t.check("negative plan: u64 count",
            bool(AB.check_ab0_plan(
                plan.replace("arg=u32:0 arg=u32:0",
                             "arg=u32:0 arg=u64:7"))))
    t.check("negative plan: extra buffer",
            bool(AB.check_ab0_plan(plan.replace(
                "buf c 16384 zero",
                "buf c 16384 zero\nbuf b 16384 zero"))))
    t.check("negative plan: wrong A box width",
            bool(AB.check_ab0_plan(plan.replace(
                "512,8,1:512,8,1,1:512,8,1,1", "256,8,1:512,8,1,1:256,8,1,1"))))
    t.check("negative plan: wrong shared",
            bool(AB.check_ab0_plan(plan.replace("shared=0x20000",
                                                  "shared=0x10000"))))
    t.check("negative plan: wrong kernel",
            bool(AB.check_ab0_plan(plan.replace(AB.AB0_KERNEL, "OtherKernel"))))
    t.check("negative plan: tampered args order",
            bool(AB.check_ab0_plan(plan.replace(
                "arg=u32:0 arg=u32:0", "arg=u32:1 arg=u32:0"))))


def test_meta_contract(t: _T) -> None:
    _, xb, yb, _, meta = AB.build_ab0_variant()
    t.check("meta has contract", isinstance(meta.get("contract"), dict))
    t.eq("contract kernel", meta["contract"]["kernel"], AB.AB0_KERNEL)
    t.eq("contract words", meta["contract"]["words"], 144)
    t.check("contract required mentions d44",
            any("word8" in s and "D44" in s.upper()
                for s in meta["contract"]["required"]))
    t.check("contract forbidden count/backedge",
            any("d4c/02" in s or "loop" in s for s in meta["contract"]["forbidden"]))
    t.check("contract mentions S1i input/expected", "S1i" in meta["probe"] or
            "S1i" in json.dumps(meta))
    t.eq("compare rows", meta["compare"]["rows"], [0, 1, 2])
    t.eq("compare bytes", meta["compare"]["bytes"], 6144)
    t.eq("computed rows", meta["geometry"]["computed_output_rows"],
         [0, 1, 2])
    t.eq("undefined rows", meta["geometry"]["undefined_output_rows"],
         [3, 4, 5, 6, 7])
    t.eq("TMA A box", meta["tma"]["A"]["box"], "512x8 f32")
    t.eq("TMA C box", meta["tma"]["C"]["box"], "512x8 f32")
    t.check("no B descriptor in tma metadata",
            "absent" in meta["tma"]["B"] or "absent" in str(meta["tma"]["B"]))
    t.eq("input rows", meta["input_row_layout"]["row0"],
         "B[k=0,:] (512 f32)")
    t.eq("input row1", meta["input_row_layout"]["row1"],
         "B[k=1,:] (512 f32)")
    t.eq("input row2", meta["input_row_layout"]["row2"],
         "A[m=0,k=0] x 512 uniform (T=5 offset 0x1000)")
    t.eq("input row7", meta["input_row_layout"]["row7"],
         "A[m=2,k=1] x 512 uniform (T=5 offset 0x3800)")
    t.check("diff vs stock has word8 d44",
            any("word8" in s for s in meta["differences_vs_stock"]))
    t.check("diff vs S1d has 144 words",
            any("144" in s for s in meta["differences_vs_s1d"]))
    t.check("diff vs S1i has 176 words",
            any("176" in s for s in meta["differences_vs_s1i"]))
    t.check("semantics has sequential rounds/no FMA",
            "no FMA" in meta["semantics"] and "A[m,0]*B[0,i]" in
            meta["semantics"])
    t.eq("meta sha elf", meta["sha256"], FROZEN_AB0["elf"])
    t.eq("meta sha plan", meta["plan_sha256"], FROZEN_AB0["plan"])
    t.eq("meta sha input", meta["input_sha256"], FROZEN_AB0["input"])
    t.eq("meta sha expected", meta["expected_sha256"],
         FROZEN_AB0["expected"])
    t.eq("meta input bytes field", meta["input_bytes"], len(xb))
    t.eq("meta expected bytes field", meta["expected_bytes"], len(yb))
    t.eq("input bytes", len(xb), 16384)
    t.eq("expected bytes", len(yb), 6144)
    t.eq("ABI vreg field", meta["abi"]["vreg"], 11)
    t.eq("ABI dsmem field", meta["abi"]["dsmem_units"], 128)
    t.eq("ABI arg bytes field", meta["abi"]["arg_bytes"],
         "0003020304020502")
    t.check("contract forbids tma:b",
            any("tma:b" in s for s in meta["contract"]["forbidden"]))
    t.check("plan args have no tma:b",
            all(not a.startswith("tma:b:")
                for a in meta["plan"]["args"]))
    t.check("no u64 in plan args",
            all(not a.startswith("u64:") for a in meta["plan"]["args"]))
    t.eq("4 plan args", len(meta["plan"]["args"]), 4)


def test_artifacts(t: _T) -> None:
    expected_names = {
        "probe_ProbeGemmAb0M3K2N512F32_30b9ed3700.elf",
        "gemm_ab0_m3k2n512.xkg",
        "gemm_ab0_m3k2n512.input.bin",
        "gemm_ab0_m3k2n512.expected.bin",
        "meta.json",
        "SHA256SUMS",
    }
    t.check("artifact dir exists", os.path.isdir(AB0_DIR), AB0_DIR)
    if not os.path.isdir(AB0_DIR):
        return
    actual = set(os.listdir(AB0_DIR))
    t.eq("artifact file set", actual, expected_names)
    t.eq("artifact file count", len(actual), 6)

    # Verify SHA256SUMS itself and every listed file.
    sums_path = os.path.join(AB0_DIR, "SHA256SUMS")
    with open(sums_path, "rb") as fh:
        sums_bytes = fh.read()
    t.eq("SHA256SUMS hash", hashlib.sha256(sums_bytes).hexdigest(),
         FROZEN_AB0["sha256sums"])
    listed = {}
    for line in sums_bytes.decode().splitlines():
        if not line.strip():
            continue
        digest, name = line.split("  ", 1)
        listed[name] = digest
    t.eq("SHA256SUMS lists 5 files", set(listed),
         expected_names - {"SHA256SUMS"})
    for name, digest in listed.items():
        with open(os.path.join(AB0_DIR, name), "rb") as fh:
            data = fh.read()
        t.check("sha256 %s" % name,
                hashlib.sha256(data).hexdigest() == digest)
    for name, key in (("gemm_ab0_m3k2n512.expected.bin", "expected"),
                      ("gemm_ab0_m3k2n512.input.bin", "input"),
                      ("gemm_ab0_m3k2n512.xkg", "plan"),
                      ("probe_ProbeGemmAb0M3K2N512F32_30b9ed3700.elf", "elf")):
        t.eq("pinned %s" % key, listed[name], FROZEN_AB0[key])

    # Committed files must be exactly today's build.
    elfb, xb, yb, plan, meta_now = AB.build_ab0_variant()
    with open(os.path.join(AB0_DIR, meta_now["elf_name"]), "rb") as fh:
        t.eq("elf file == build", fh.read(), elfb)
    with open(os.path.join(AB0_DIR, meta_now["plan_name"]), "rb") as fh:
        t.eq("plan file == build", fh.read(), plan.encode())
    with open(os.path.join(AB0_DIR, meta_now["input_name"]), "rb") as fh:
        t.eq("input file == build", fh.read(), xb)
    with open(os.path.join(AB0_DIR, meta_now["expected_name"]), "rb") as fh:
        t.eq("expected file == build", fh.read(), yb)
    with open(os.path.join(AB0_DIR, "meta.json")) as fh:
        meta_disk = json.load(fh)
    t.check("meta file == build", meta_disk == json.loads(json.dumps(meta_now)))

    # CLI --emit replay into a temp directory must be byte-identical.
    with tempfile.TemporaryDirectory() as td:
        cp = subprocess.run(
            [sys.executable, GEN, "--emit", "--out-dir", td],
            cwd=ROOT, capture_output=True, text=True, timeout=120)
        t.eq("--emit rc", cp.returncode, 0)
        t.check("--emit prints summary", "AB0 words=144" in cp.stdout,
                cp.stdout + cp.stderr)
        if cp.returncode == 0:
            replay = set(os.listdir(td))
            t.eq("replay file set", replay, expected_names)
            for name in sorted(expected_names):
                with open(os.path.join(AB0_DIR, name), "rb") as fh:
                    a = fh.read()
                with open(os.path.join(td, name), "rb") as fh:
                    b = fh.read()
                t.check("replay byte-identical %s" % name, a == b)
        else:
            t.check("--emit stderr empty", False, cp.stderr)


def test_isolation_and_regressions(t: _T) -> None:
    # The new generator must not import or depend on the S1 generator.
    with open(GEN) as fh:
        src = fh.read()
    t.check("generator does not import S1 static generator",
            "import xmnpu_p2_gemm_static" not in src
            and "from xmnpu_p2_gemm_static" not in src)
    t.check("generator does not import S1 device gate",
            "xmnpu_p2_gemm_static_device" not in src)
    t.check("generator file is under tools", os.path.dirname(GEN) == HERE)
    # No references to the old frozen S1i artifacts as source of truth.
    t.check("new input/expected names are AB0-specific",
            "gemm_ab0" in AB.AB0_STEM)
    t.check("AB0 input/expected names differ from S1i",
            "gemm_static_s1i" not in AB.AB0_STEM)
    t.eq("target row count", AB.AB0_M, 3)
    t.eq("target K", AB.AB0_K, 2)
    t.eq("target N", AB.AB0_N, 512)
    t.eq("input seed", AB.AB0_INPUT_SEED, 20261227)


def main() -> int:
    t = _T()
    test_words(t)
    test_semantics(t)
    test_abi_elf(t)
    test_plan(t)
    test_meta_contract(t)
    test_artifacts(t)
    test_isolation_and_regressions(t)
    print("AB0 TEST: passed=%d failed=%d" % (t.passed, t.failed))
    for f in t.failures:
        print("  - " + f)
    return 1 if t.failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
