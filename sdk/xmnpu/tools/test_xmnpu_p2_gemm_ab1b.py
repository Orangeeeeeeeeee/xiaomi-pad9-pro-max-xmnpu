#!/usr/bin/env python3
"""Offline tests for P2-AB1b (M=8 K=7 N=512 f32 static accumulation).

No device access.  The expected output is derived here from independent
numpy code (including edge lanes and signed zeros), not from the AB1b
generator's expected buffer or from the AB0/S1i/AB1a reference artifacts.
The only files read as inputs are the AB1b module and the emitted AB1b
artifact directory.
"""

import hashlib
import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile

import numpy as np

import xmnpu_asm as A
import xmnpu_elf as E
import xmnpu_p2_gemm_ab1b as B

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ART_DIR = os.path.join(ROOT, "artifacts", "xmnpu", "p2gemm_static", "ab1b")

FROZEN = {
    "elf_name": "probe_ProbeGemmAb1bM8K7N512F32_6ee0522ecf.elf",
    "elf_sha": "6ee0522ecf93c92ab61fedfb5a4414cadc5d93f2c4ccf9dbeb51d5958f038115",
    "plan_sha": "32f90eb3312097e0157f8f7edf4c694cfbb4a89effd08e9c2d2d766d6a7a9135",
    "input_sha": "3a373d1556420e57632a246ac4a1bcf205b98f83a1a137e5bb3996d7e50af8de",
    "expected_sha": "2d33285ca8dad5f53beb4c990879bf5eee4283efe792efeb88e9dc4e25d3f565",
    "meta_sha": "7cfb50f16f734320dbcd6ce103e0b285cd19ac4a1f26af53cbc28f90c376efd4",
    "sums_sha": "042d761885d493ca79c5b2676c8cd2b5245a0f4ea57c7d32c8807b6506296834",
    "prefix_sha": "b6a1b741cff6f0e53db290cabf24208e33b2096f0c0fef617fa165bbf7d1d320",
    "cleanup_sha": "9de41d596351e08d121159ad1f1af8238bd32899d38cd205f937d8e5b2418d5a",
    "c_setup_sha": "f5170c7f4203c3b2310d520da46acc617f3e172dbb57759be8ca82ea1093d75c",
}
OLD_SHAS = (
    # S1i
    "69dc52d4201420cf186337b54ca09fef45370fbef7127b2971215fd4acd83515",
    "cba8309f90cedbe647b5c1f831f4830308d408f47851e30a9d92cd6e0e1b28aa",
    "c2ecafa38dd459103b0d0b10faf29391010c5ccbc32880e83f803eaac3ca81ff",
    "ff0d658117e6f77e4377a37f4ebd8163ba0325e9ec0b80ae63c9711fc127fb0e",
    # AB0
    "30b9ed37007321ec4c75e4049c321a0872f89b00ddf5e254e21bc82215897235",
    "070012066df3340af3100b14c3b7d7604b1b0991787514c34bb3625881f5e226",
    "d9a8b8d80a57e278df8962f12f7b1c101a84bcd57261ee460d79ed6684bbbb33",
    "c49be9999e9014c81078f25b3885ee892dfa007986fded3c8b02b7e6aa04bd59",
    # AB1a
    "85a8761e4e7eea9598693b8e630475fe93e6f231a3cf02bbb67a841172258355",
    "af07251ac636c0af3e2f62cc7d0356cdae748a9b35fc3e14b1462ce4b6cf3e45",
    "be6462bb1c7ba490ee21b943ccac5a2621c85df49ec7c4496129ab5eeaef1192",
    "086e88862911a91bb6650878faecc4250eec0807a54f0139bebe98ab0a9f8c9f",
)

A_VALUES = (
    (1.0, -0.5, 0.25, 2.0, -1.5, 0.75, 3.0),
    (0.0, 1.0, -1.0, 3.25, 1e-20, -2.0, 0.5),
    (-1.0, 2.0, 0.5, -0.25, 4.0, -0.0, 0.0),
    (0.125, -0.75, 2.5, -3.0, 0.5, 1.5, -2.25),
    (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    (-0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0),
    (5.0, -4.0, 3.0, -2.0, 1.0, 0.5, -0.5),
    (1e-20, -1e-20, 2.0, 0.5, -0.125, 7.0, 0.25),
)
B_SEED = 20261229
B_EDGES = ((0, -0.0), (1, 2.0), (2, 1e-10), (3, -1e-10))
B_LANE511 = (1e20, 1e20, -1e20, -1e20, -1e20, -1e20, -1e20)

D44_WORD = 0xD44F7F0200000017
MARKER_WORD = 0xD4C00F0600000000
EXIT_WORD = 0xD400000100000000
COUNT_READ_WORD = 0xD02FAF1300006004
COUNT_UPDATE_WORD = 0xD02FAF130000C004
NOP_WORD = A.nop()


class _T:
    def __init__(self):
        self.passed = 0
        self.failed = 0

    def check(self, name, cond, detail=""):
        if cond:
            self.passed += 1
        else:
            self.failed += 1
            print("  FAIL %s%s" % (name, (": " + detail) if detail else ""))

    def eq(self, name, got, want):
        self.check(name, got == want, "got %r want %r" % (got, want))


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _sha_words(words):
    return _sha(b"".join(struct.pack("<Q", w) for w in words))


def _op(w):
    return (w >> 52) & 0xFFF


def _b4(w):
    return (w >> 48) & 0xFF


def _a00(t, reg):
    return A.word(0xA00, 0x00, 0x04100000 | (t << 12), reg=reg, b5l=0)


def _a20(t, reg):
    return A.word(0xA20, 0x00, 0x04100000 | (t << 12), reg=reg, b5l=0)


def _sync(low, b5l=4):
    return A.sync(0x01, low, 0, b5l)


def _base_b():
    return A.vec_binary(0x14, reg=4, src_a=0, src_b=4, mode=1)


def _base_c():
    return A.vec_binary(0x14, reg=8, src_a=0, src_b=8, mode=1)


def _init_expected():
    return [
        A.movi_v(1, 2),
        A.op_(0x602, 0x33, 0x1100, reg=0),
        A.movi_v(4, 0),
        _base_b(),
        A.movi_v(5, 0),
        A.movi_v(8, 0x10000),
        _base_c(),
        A.movi_v(6, 0x800),
        A.movi_v(7, 4),
        A.movi_v(1, 0),
    ]


def _row_group_expected(row):
    out = [
        A.movi_v(8, 0x10000 + 0x800 * row),
        _base_c(),
        A.movi_v(1, 0),
    ]
    for k in range(7):
        out += [
            A.movi_v(4, 0x800 * k),
            _base_b(),
            A.movi_v(9, 0x3800 + 4 * (8 * k + row)),
            _a00(4, 2),
            _a00(9, 3),
            _sync(0),
            A.vec_binary(0x00, reg=2, src_a=2, src_b=3, mode=1),
            A.vec_binary(0x01, reg=1, src_a=1, src_b=2, mode=1),
        ]
    out += [_a20(8, 1), _sync(0x7000)]
    return out


def _ref_input():
    rng = np.random.default_rng(B_SEED)
    b = rng.standard_normal((7, 512)).astype(np.float32)
    for lane, value in B_EDGES:
        b[:, lane] = np.float32(value)
    b[:, 511] = np.asarray(B_LANE511, dtype=np.float32)
    x = np.zeros((8, 512), dtype=np.float32)
    x[:7] = b
    for k in range(7):
        for m in range(8):
            x[7, 8 * k + m] = np.float32(A_VALUES[m][k])
    return x, b


def _ref_expected(x):
    b = x[:7]
    a = x[7, :56].reshape(7, 8).T
    y = np.zeros((8, 512), dtype=np.float32)
    for m in range(8):
        for k in range(7):
            prod = np.multiply(np.float32(a[m, k]), b[k], dtype=np.float32)
            y[m] = np.add(y[m], prod, dtype=np.float32)
    return y


def test_words_and_negatives(t):
    words = B.build_ab1b_words()
    t.eq("word count", len(words), 576)
    t.eq("word count meta", B.AB1B_TOTAL_WORDS, 576)
    t.eq("text bytes", len(words) * 8, 4608)
    t.eq("word count check", B.check_ab1b_words(words), [])

    t.eq("stock prefix length", len(words[0:35]), 35)
    t.eq("stock prefix sha", _sha_words(words[0:35]), FROZEN["prefix_sha"])
    t.eq("stock cleanup sha", _sha_words(words[536:540]),
         FROZEN["cleanup_sha"])
    t.eq("stock C_SETUP sha", _sha_words(words[540:564]),
         FROZEN["c_setup_sha"])
    t.eq("word8 d44", words[8], D44_WORD)
    t.eq("marker word34", words[34], MARKER_WORD)
    t.eq("exit word", words[564], EXIT_WORD)
    t.eq("init words", words[35:45], _init_expected())
    t.eq("word37 v4=0", words[37], A.movi_v(4, 0))
    t.eq("tail sync/marker", words[533:536],
         [A.sync(0x01, 0, 0, 7), A.sync(0x02, 0, 0, 3), MARKER_WORD])
    t.eq("pad NOP count", len(words[565:576]), 11)
    t.eq("all pad NOP", all(w == NOP_WORD for w in words[565:576]), True)

    for row in range(8):
        start = 45 + 61 * row
        t.eq("row%d group length" % row, len(_row_group_expected(row)), 61)
        t.eq("row%d exact words" % row, words[start:start + 61],
             _row_group_expected(row))
    t.eq("body length", len(words[45:533]), 8 * 61)

    a00 = [w for w in words if _op(w) == 0xA00]
    a20 = [w for w in words if _op(w) == 0xA20]
    t.eq("a00 count", len(a00), 112)
    t.eq("a20 count", len(a20), 8)
    t.eq("a00 T4 count", sum(1 for w in a00 if ((w >> 12) & 0xF) == 4), 56)
    t.eq("a00 T9 count", sum(1 for w in a00 if ((w >> 12) & 0xF) == 9), 56)
    t.eq("a00 T5 count", sum(1 for w in a00 if ((w >> 12) & 0xF) == 5), 0)
    t.eq("a00 T4 word", _a00(4, 2), 0xA000200004104000)
    t.eq("a00 T9 word", _a00(9, 3), 0xA000300004109000)
    t.eq("a20 T8reg1 count",
         sum(1 for w in a20
             if ((w >> 12) & 0xF) == 8 and A.reg_of(w) == 1), 8)
    t.eq("load wait count", sum(1 for w in words if w == _sync(0)), 56)
    t.eq("store wait count", sum(1 for w in words if w == _sync(0x7000)), 8)
    t.eq("MUL count", sum(1 for w in words
                          if w == A.vec_binary(0x00, reg=2, src_a=2,
                                               src_b=3, mode=1)), 56)
    t.eq("ADD count", sum(1 for w in words
                          if w == A.vec_binary(0x01, reg=1, src_a=1,
                                               src_b=2, mode=1)), 56)
    t.eq("marker positions", [i for i, w in enumerate(words)
                              if w == MARKER_WORD], [34, 535])
    t.eq("d44 positions", [i for i, w in enumerate(words)
                            if _op(w) == 0xD44], [8, 539])
    t.eq("no count read", sorted({i for i, w in enumerate(words)
                                  if w == COUNT_READ_WORD}), [])
    t.eq("no count update", sorted({i for i, w in enumerate(words)
                                    if w == COUNT_UPDATE_WORD}), [])
    t.eq("no d02/13", any(_op(w) == 0xD02 and _b4(w) == 0x13
                          for w in words), False)
    t.eq("no d4c/02", any(_op(w) == 0xD4C and _b4(w) == 0x02
                          for w in words), False)

    def check_neg(name, mutate, needle=None):
        bad = list(words)
        mutate(bad)
        issues = B.check_ab1b_words(bad)
        t.check("negative: " + name, bool(issues), "no issue reported")
        if needle is not None:
            t.check("negative message: " + name,
                    any(needle in issue for issue in issues),
                    "issues=%r" % (issues[:2],))

    check_neg("short word list", lambda w: w.pop())
    check_neg("long word list", lambda w: w.append(NOP_WORD))
    check_neg("word8 zero", lambda w: w.__setitem__(8, 0))
    check_neg("word8 count read", lambda w: w.__setitem__(8, COUNT_READ_WORD),
              "count read")
    check_neg("count update in body",
              lambda w: w.__setitem__(100, COUNT_UPDATE_WORD), "count update")
    check_neg("d4c/02 back-edge in body",
              lambda w: w.__setitem__(100, A.word(0xD4C, 0x02, 0, reg=0)),
              "d4c/02 back-edge")
    check_neg("T9 changed to T5",
              lambda w: w.__setitem__(52, _a00(5, 3)), "T=5")
    check_neg("T9 reg3 changed",
              lambda w: w.__setitem__(52, _a00(9, 2)))
    check_neg("T4 reg2 changed",
              lambda w: w.__setitem__(51, _a00(4, 1)))
    check_neg("row0 k0 v9 offset",
              lambda w: w.__setitem__(50, A.movi_v(9, 0x3804)))
    check_neg("row0 k0 v4 offset",
              lambda w: w.__setitem__(48, A.movi_v(4, 0x800)))
    check_neg("row0 k0 load wait removed",
              lambda w: w.__setitem__(53, NOP_WORD))
    check_neg("row0 k0 MUL removed",
              lambda w: w.__setitem__(54, NOP_WORD))
    check_neg("row0 k0 MUL/ADD swapped",
              lambda w: (w.__setitem__(54, _a00(9, 3)),
                         w.__setitem__(55, A.vec_binary(
                             0x00, reg=2, src_a=2, src_b=3, mode=1))))
    check_neg("row0 a20 removed",
              lambda w: w.__setitem__(104, NOP_WORD))
    check_neg("row0 a20 T changed",
              lambda w: w.__setitem__(104, _a20(7, 1)))
    check_neg("row0 store wait removed",
              lambda w: w.__setitem__(105, NOP_WORD))
    check_neg("row0 load wait low changed",
              lambda w: w.__setitem__(53, _sync(0x7000)))
    check_neg("row0 store wait low changed",
              lambda w: w.__setitem__(105, _sync(0)))
    check_neg("word37 init v4 nonzero",
              lambda w: w.__setitem__(37, A.movi_v(4, 0x800)))
    check_neg("init word removed", lambda w: w.__setitem__(35, NOP_WORD))
    check_neg("tail sync7 removed", lambda w: w.__setitem__(533, NOP_WORD))
    check_neg("tail sync3 removed", lambda w: w.__setitem__(534, NOP_WORD))
    check_neg("tail marker removed", lambda w: w.__setitem__(535, NOP_WORD))
    check_neg("marker word34 removed", lambda w: w.__setitem__(34, NOP_WORD))
    check_neg("C_SETUP word changed", lambda w: w.__setitem__(540, w[540] ^ 1))
    check_neg("cleanup word changed", lambda w: w.__setitem__(536, w[536] ^ 1))
    check_neg("EXIT changed", lambda w: w.__setitem__(564, w[564] ^ 1))
    check_neg("pad NOP changed", lambda w: w.__setitem__(565, 0))
    check_neg("whole row0 zeroed",
              lambda w: w.__setitem__(slice(45, 106), [NOP_WORD] * 61))
    check_neg("a third a00 T4 injected",
              lambda w: w.__setitem__(106, _a00(4, 2)))


def test_semantics_and_input(t):
    x, b = _ref_input()
    y_ref = _ref_expected(x)
    xg = B.make_ab1b_input()

    t.eq("input shape", xg.shape, (8, 512))
    t.eq("input dtype", xg.dtype, np.dtype(np.float32))
    t.eq("input bytes", xg.nbytes, 16384)
    t.eq("input exact bytes", xg.tobytes(), x.tobytes())
    t.eq("input sha", _sha(xg.tobytes()), FROZEN["input_sha"])
    t.eq("expected sha", _sha(y_ref.tobytes()), FROZEN["expected_sha"])
    t.eq("expected shape", y_ref.shape, (8, 512))
    t.eq("expected bytes", y_ref.nbytes, 16384)

    ux, uy = B.unpack_ab1b(xg)
    t.eq("unpacked A shape", ux.shape, (8, 7))
    t.eq("unpacked B shape", uy.shape, (7, 512))
    t.check("unpacked A exact",
            np.array_equal(ux, np.asarray(A_VALUES, dtype=np.float32)))
    t.check("unpacked B exact", np.array_equal(uy, b))

    for k in range(7):
        for m in range(8):
            t.eq("row7 scalar k%d m%d" % (k, m), xg[7, 8 * k + m],
                 np.float32(A_VALUES[m][k]))
    t.eq("row7 remainder zero", bool(np.all(xg[7, 56:] == 0)), True)
    for lane, value in B_EDGES:
        t.check("edge lane %d" % lane,
                bool(np.all(b[:, lane] == np.float32(value))))
    t.check("lane511 exact",
            np.array_equal(b[:, 511],
                           np.asarray(B_LANE511, dtype=np.float32)))

    yg = B.simulate_ab1b(xg)
    t.eq("generator vs independent scalar bitwise",
         yg.tobytes(), y_ref.tobytes())
    t.check("all expected finite", bool(np.all(np.isfinite(y_ref))))
    t.eq("row4 signed zero bits",
         sorted(set(y_ref[4].view(np.uint32).tolist())), [0])
    t.eq("row5 signed zero bits",
         sorted(set(y_ref[5].view(np.uint32).tolist())), [0])
    for m in (0, 1, 2, 3, 6, 7):
        t.eq("row%d nonzero lanes" % m,
             int(np.count_nonzero(y_ref[m].view(np.uint32))), 511)

    fma = np.empty_like(y_ref)
    rev = np.zeros_like(y_ref)
    for m in range(8):
        for i in range(512):
            acc = np.float32(0.0)
            for k in range(7):
                acc = np.float32(
                    np.float64(acc)
                    + np.float64(A_VALUES[m][k]) * np.float64(b[k, i]))
            fma[m, i] = acc
        acc = np.float32(0.0)
        for k in range(6, -1, -1):
            prod = np.multiply(np.float32(A_VALUES[m][k]), b[k],
                               dtype=np.float32)
            acc = np.float32(acc + prod)
        rev[m] = acc
    t.eq("FMA-proxy differing lanes",
         int(np.count_nonzero(y_ref.view(np.uint32)
                              != fma.view(np.uint32))), 685)
    t.eq("reverse-K differing lanes",
         int(np.count_nonzero(y_ref.view(np.uint32)
                              != rev.view(np.uint32))), 1632)

    elfb, xb, yb, plan, meta = B.build_ab1b_variant()
    t.eq("variant input bytes", xb, x.tobytes())
    t.eq("variant expected bytes", yb, y_ref.tobytes())
    t.eq("variant elf sha", _sha(elfb), FROZEN["elf_sha"])
    t.eq("variant plan sha", _sha(plan.encode()), FROZEN["plan_sha"])
    t.eq("variant meta expected sha", meta["expected_sha256"],
         FROZEN["expected_sha"])


def test_elf_and_plan(t):
    elfb, words = B.build_ab1b_elf()
    t.eq("ELF bytes", len(elfb), 6256)
    t.eq("ELF sha", _sha(elfb), FROZEN["elf_sha"])
    t.eq("returned words", words, B.build_ab1b_words())
    t.eq("ELF magic", elfb[:4], b"\x7fELF")
    m = E.MidaElf.parse(elfb)
    t.eq("ELF kernel count", len(m.kernels), 1)
    k = m.kernels[0]
    t.eq("ELF kernel name", k.name, B.AB1B_KERNEL)
    t.eq("ELF text length", len(k.text), 4608)
    t.eq("ELF module name", m.module_name, "probe_p2_gemm_ab1b.mida")
    t.eq("ELF ABI", k.abi, B.AB1B_ABI)
    t.eq("ELF info", k.info, B.AB1B_KERNEL_INFO)
    t.eq("ELF arg", k.arg, B.AB1B_KERNEL_ARG)
    t.eq("ELF dsmem", k.dsmem, 0x20000)
    t.eq("ELF bss", m.bss_orig_size, 0x20000)

    meta = B.build_ab1b_variant()[4]
    elf_name = meta["elf_name"]
    t.eq("elf name", elf_name, FROZEN["elf_name"])
    plan = B.gen_ab1b_plan(elf_name)
    t.eq("plan sha", _sha(plan.encode()), FROZEN["plan_sha"])
    t.eq("plan positive check", B.check_ab1b_plan(plan, elf_name), [])
    t.eq("plan positive check no name", B.check_ab1b_plan(plan), [])
    non_comment = [line for line in plan.splitlines()
                   if line.strip() and not line.lstrip().startswith("#")]
    t.eq("plan non-comment lines", len(non_comment), 3)
    t.check("plan has A/C buffers",
            "buf a 16384 zero" in non_comment
            and "buf c 16384 zero" in non_comment)
    node = [line for line in non_comment if line.startswith("node ")][0]
    t.check("plan kernel", (" " + B.AB1B_KERNEL + " ") in node)
    t.check("plan launch", (" " + B.AB1B_LAUNCH + " ") in (" " + node + " "))
    for arg in B.AB1B_PLAN_ARGS:
        t.check("plan arg " + arg, (" arg=" + arg) in node)
    t.check("plan no tma:b", "tma:b" not in plan)
    t.check("plan no u64", "u64:" not in plan)


def test_plan_and_negatives(t):
    meta = B.build_ab1b_variant()[4]
    elf_name = meta["elf_name"]
    plan = B.gen_ab1b_plan(elf_name)

    def check_neg(name, bad, elf=elf_name):
        issues = B.check_ab1b_plan(bad, elf)
        t.check("plan negative: " + name, bool(issues),
                "no issue reported")

    check_neg("empty plan", "")
    check_neg("wrong elf name",
              B.gen_ab1b_plan("wrong_probe.elf"), elf_name)
    check_neg("removed node",
              "\n".join(line for line in plan.splitlines()
                        if not line.startswith("node ")))
    check_neg("removed buffer",
              plan.replace("buf a 16384 zero\n", ""))
    check_neg("wrong input buffer size",
              plan.replace("buf a 16384 zero", "buf a 8192 zero"))
    check_neg("wrong output buffer size",
              plan.replace("buf c 16384 zero", "buf c 16383 zero"))
    check_neg("wrong A geometry",
              plan.replace("arg=tma:a:3:0:512,8,1:512,8,1,1:512,8,1,1",
                           "arg=tma:a:3:0:512,7,1:512,8,1,1:512,8,1,1"))
    check_neg("wrong C geometry",
              plan.replace("arg=tma:c:3:1:512,8,1:512,8,1,1:512,8,1,1",
                           "arg=tma:c:3:1:256,8,1:512,8,1,1:512,8,1,1"))
    check_neg("third TMA argument",
              plan.replace("arg=u32:0", "arg=tma:b:3:2:512,8,1:512,8,1,1:"
                                        "512,8,1,1", 1))
    check_neg("u64 count argument",
              plan.replace("arg=u32:0", "arg=u64:0", 1))
    check_neg("wrong kernel name",
              plan.replace(B.AB1B_KERNEL, "ProbeGemmAb1bM8K7N256F32"))
    check_neg("wrong block launch",
              plan.replace("block=512", "block=256"))
    check_neg("wrong dispatch launch",
              plan.replace("dispatch=1", "dispatch=2"))
    check_neg("wrong traversal launch",
              plan.replace("traversal=0", "traversal=1"))
    check_neg("wrong shared launch",
              plan.replace("shared=0x20000", "shared=0x10000"))
    check_neg("two nodes", plan + node_line(meta))
    check_neg("extra tma:b line",
              plan.replace("node ", "tma:b:3:2:512,8,1:512,8,1,1:512,8,1,1\n"
                          "node ", 1))


def node_line(meta):
    return ("node n1 %s %s %s %s\n"
            % (meta["elf_name"], B.AB1B_KERNEL,
               " ".join("arg=" + a for a in B.AB1B_PLAN_ARGS),
               B.AB1B_LAUNCH))


def _read_dir(path):
    out = {}
    for name in sorted(os.listdir(path)):
        with open(os.path.join(path, name), "rb") as fh:
            out[name] = fh.read()
    return out


def test_artifacts_determinism_and_tamper(t):
    t.eq("artifact checker clean", B.check_ab1b_artifacts(ART_DIR), [])
    expected_names = sorted([
        FROZEN["elf_name"], "gemm_ab1b_m8k7n512.xkg",
        "gemm_ab1b_m8k7n512.input.bin",
        "gemm_ab1b_m8k7n512.expected.bin", "meta.json", "SHA256SUMS",
    ])
    t.eq("artifact names", sorted(os.listdir(ART_DIR)), expected_names)
    meta = B.load_ab1b_meta(ART_DIR)
    t.eq("meta elf sha", meta["sha256"], FROZEN["elf_sha"])
    t.eq("meta plan sha", meta["plan_sha256"], FROZEN["plan_sha"])
    t.eq("meta input sha", meta["input_sha256"], FROZEN["input_sha"])
    t.eq("meta expected sha", meta["expected_sha256"], FROZEN["expected_sha"])
    with open(os.path.join(ART_DIR, "meta.json"), "rb") as fh:
        t.eq("meta file sha", _sha(fh.read()), FROZEN["meta_sha"])
    with open(os.path.join(ART_DIR, "SHA256SUMS"), "rb") as fh:
        sums = fh.read()
    t.eq("sums file sha", _sha(sums), FROZEN["sums_sha"])
    sums_lines = [line for line in sums.decode().splitlines() if line]
    t.eq("sums line count", len(sums_lines), 5)
    for line in sums_lines:
        digest, name = line.split("  ", 1)
        with open(os.path.join(ART_DIR, name), "rb") as fh:
            t.eq("sum " + name, _sha(fh.read()), digest)

    with tempfile.TemporaryDirectory() as td:
        d1 = os.path.join(td, "one")
        d2 = os.path.join(td, "two")
        for d in (d1, d2):
            r = subprocess.run(
                [sys.executable, B.__file__, "--build", "--out-dir", d],
                cwd=ROOT, capture_output=True, text=True)
            t.eq("CLI --build rc " + os.path.basename(d), r.returncode, 0)
            t.check("CLI --build output " + os.path.basename(d),
                    "words=576" in r.stdout and "valid_output_bytes=16384"
                    in r.stdout)
        a = _read_dir(d1)
        b = _read_dir(d2)
        t.eq("two builds same names", sorted(a), sorted(b))
        for name in sorted(a):
            t.eq("two builds identical " + name, a[name], b[name])
            with open(os.path.join(ART_DIR, name), "rb") as fh:
                t.eq("repo artifact equals fresh " + name, fh.read(), a[name])
        r = subprocess.run(
            [sys.executable, B.__file__, "--check", "--out-dir", ART_DIR],
            cwd=ROOT, capture_output=True, text=True)
        t.eq("CLI --check rc", r.returncode, 0)
        t.check("CLI --check output", "AB1b CHECK: OK" in r.stdout)

    cases = ("elf", "plan", "input", "expected", "meta", "sums",
             "missing", "extra", "not-a-dir")
    for case in cases:
        with tempfile.TemporaryDirectory() as td:
            d = os.path.join(td, "t")
            if case == "not-a-dir":
                with open(d, "w") as fh:
                    fh.write("x")
            else:
                shutil.copytree(ART_DIR, d)
                if case == "elf":
                    _flip(os.path.join(d, FROZEN["elf_name"]))
                elif case == "plan":
                    _flip(os.path.join(d, "gemm_ab1b_m8k7n512.xkg"))
                elif case == "input":
                    _flip(os.path.join(d, "gemm_ab1b_m8k7n512.input.bin"))
                elif case == "expected":
                    _flip(os.path.join(d, "gemm_ab1b_m8k7n512.expected.bin"))
                elif case == "meta":
                    p = os.path.join(d, "meta.json")
                    with open(p, "r") as fh:
                        m = json.load(fh)
                    m["words"] = 575
                    with open(p, "w") as fh:
                        json.dump(m, fh)
                elif case == "sums":
                    p = os.path.join(d, "SHA256SUMS")
                    with open(p, "r") as fh:
                        text = fh.read()
                    with open(p, "w") as fh:
                        fh.write(text.replace("6ee0522e", "6ee0522f", 1))
                elif case == "missing":
                    os.remove(os.path.join(
                        d, "gemm_ab1b_m8k7n512.expected.bin"))
                elif case == "extra":
                    with open(os.path.join(d, "extra.bin"), "wb") as fh:
                        fh.write(b"x")
            issues = B.check_ab1b_artifacts(d)
            t.check("tamper detected: " + case, bool(issues),
                    "issues empty")


def _flip(path):
    with open(path, "r+b") as fh:
        fh.seek(100)
        old = fh.read(1)
        fh.seek(100)
        fh.write(bytes([old[0] ^ 0x01]))


def test_contract(t):
    meta = B.build_ab1b_variant()[4]
    c = meta["contract"]
    t.eq("probe", meta["probe"], "P2-AB1b")
    t.eq("variant", meta["variant"], "ab1b")
    t.eq("template", meta["template"], "gemm_probe_ab1b_f32")
    t.eq("kernel", meta["kernel"], "ProbeGemmAb1bM8K7N512F32")
    t.eq("module", meta["module"], "probe_p2_gemm_ab1b.mida")
    t.eq("device_verified false", meta["device_verified"], False)
    t.eq("words", meta["words"], 576)
    t.eq("text bytes", meta["text_bytes"], 4608)
    t.eq("elf bytes", meta["elf_bytes"], 6256)
    t.eq("input seed", meta["input_seed"], B_SEED)
    t.eq("input bytes", meta["input_bytes"], 16384)
    t.eq("expected bytes", meta["expected_bytes"], 16384)
    t.eq("valid output bytes", meta["valid_output_bytes"], 16384)
    t.eq("input SHA", meta["input_sha256"], FROZEN["input_sha"])
    t.eq("expected SHA", meta["expected_sha256"], FROZEN["expected_sha"])

    t.eq("ABI arg bytes", meta["abi"]["arg_bytes"], "0003020304020502")
    t.eq("ABI bytes", meta["abi"]["abi_bytes"], "1c0b00012026000018000000")
    t.eq("ABI info bytes", meta["abi"]["info_bytes"],
         "000000000000000007000000")
    t.eq("ABI sreg", meta["abi"]["sreg"], 28)
    t.eq("ABI vreg", meta["abi"]["vreg"], 11)
    t.eq("ABI dsmem units", meta["abi"]["dsmem_units"], 128)
    t.eq("ABI bss bytes", meta["abi"]["bss_bytes"], 0x20000)
    t.eq("ABI control", meta["abi"]["control_raw"], 0x2620)
    t.eq("ABI mode", meta["abi"]["mode_raw"], 0x18)
    t.eq("ABI info word2", meta["abi"]["info_word2"], 7)
    t.eq("ABI arg raw", meta["abi"]["arg_raw"],
         list(struct.unpack("<4H", bytes.fromhex("0003020304020502"))))

    t.eq("A box", meta["tma"]["A"]["box"], "512x8 f32")
    t.eq("C box", meta["tma"]["C"]["box"], "512x8 f32")
    t.check("B descriptor absent", "absent" in meta["tma"]["B"])
    t.eq("plan nodes", meta["plan"]["nodes"], 1)
    t.eq("plan args", meta["plan"]["args"], list(B.AB1B_PLAN_ARGS))
    t.eq("plan buffers", meta["plan"]["buffers"],
         ["a 16384 zero", "c 16384 zero"])
    t.eq("plan launch", meta["plan"]["launch"], B.AB1B_LAUNCH)
    t.eq("compare rows", meta["compare"]["rows"], list(range(8)))
    t.eq("compare bytes", meta["compare"]["bytes"], 16384)
    t.eq("undefined rows", meta["geometry"]["undefined_output_rows"], [])
    t.eq("computed rows", meta["geometry"]["computed_output_rows"],
         list(range(8)))
    t.eq("compared rows", meta["geometry"]["compared_output_rows"],
         list(range(8)))
    t.check("no FMA semantics", "no FMA" in meta["semantics"])
    t.check("two roundings semantics",
            "two f32 roundings" in meta["semantics"])
    t.check("A scalar layout rationale",
            "0x3800+4*(8*k+m)" in meta["a_scalar_layout"]
            and "AB1a" in meta["a_scalar_layout"])
    t.check("row7 k-major description",
            "k-major" in meta["input_row_layout"]["row7"])
    t.eq("contract sha elf", c["sha256"]["elf"], FROZEN["elf_sha"])
    t.eq("contract sha plan", c["sha256"]["plan"], FROZEN["plan_sha"])
    t.eq("contract sha input", c["sha256"]["input"], FROZEN["input_sha"])
    t.eq("contract sha expected", c["sha256"]["expected"],
         FROZEN["expected_sha"])
    t.check("contract guard not registered",
            "not registered" in c["guard"])
    t.eq("contract artifact count", len(c["artifacts"]), 6)
    t.eq("contract valid bytes", c["valid_output_bytes"], 16384)
    t.check("negative test names in contract",
            "test_words_and_negatives" in c["negative_tests"]
            and "test_plan_and_negatives" in c["negative_tests"]
            and "test_artifacts_determinism_and_tamper"
            in c["negative_tests"])

    req = "\n".join(c["required"]).lower()
    forb = "\n".join(c["forbidden"]).lower()
    for phrase in ("no count read", "no d4c/02 back-edge", "t=9",
                   "all 8 rows valid", "0x3800", "no fma"):
        t.check("required mentions " + phrase, phrase in req)
    for phrase in ("tma:b descriptor", "third descriptor",
                   "reusing ab0/s1b/s1d/s1h/s1i/ab1a/rowparam",
                   "comparing fewer than 16384"):
        t.check("forbidden mentions " + phrase, phrase in forb)
    for key in ("differences_vs_stock", "differences_vs_s1d",
                "differences_vs_s1i", "differences_vs_ab0",
                "differences_vs_ab1a", "differences_vs_rowparam"):
        t.check("difference list " + key,
                isinstance(meta.get(key), list) and len(meta[key]) > 0)
    t.check("risks present", len(meta.get("risks", [])) >= 5)

    all_new = {meta["sha256"], meta["plan_sha256"],
               meta["input_sha256"], meta["expected_sha256"]}
    for old in OLD_SHAS:
        t.check("no reused old SHA " + old[:10], old not in all_new)


TESTS = (
    test_words_and_negatives,
    test_semantics_and_input,
    test_elf_and_plan,
    test_plan_and_negatives,
    test_artifacts_determinism_and_tamper,
    test_contract,
)


def main():
    t = _T()
    for fn in TESTS:
        before = (t.passed, t.failed)
        print("==", fn.__name__, "==")
        try:
            fn(t)
        except Exception as e:  # noqa: BLE001
            t.failed += 1
            print("  FAIL %s exception: %s: %s"
                  % (fn.__name__, type(e).__name__, e))
        print("  passed=%d failed=%d" % (t.passed - before[0],
                                        t.failed - before[1]))
    print("AB1b TEST: passed=%d failed=%d" % (t.passed, t.failed))
    return 0 if t.failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
