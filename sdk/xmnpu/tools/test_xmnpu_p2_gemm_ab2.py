#!/usr/bin/env python3
"""Offline tests for P2-AB2a (3-descriptor M=8 K=1 N=512 f32 bridge).

No device access.  The expected output is derived from independent numpy
code below (not from the module's expected buffer and not from any
AB0/S1/AB1a/AB1b reference artifact).  Only the new AB2a module, the
3-descriptor demo-add stock template (as a checked source of the unchanged
setup words), and the emitted AB2a artifact directory are read.
"""

import contextlib
import hashlib
import io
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
import xmnpu_kernels_dense as KD
import xmnpu_p2_gemm_ab2 as B

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ART_DIR = os.path.join(ROOT, "artifacts", "xmnpu", "p2gemm_static", "ab2")

FROZEN = {
    "elf_name": "probe_ProbeGemmAb2aM8K1N512F32_7cca64e1d8.elf",
    "elf_sha": "7cca64e1d8b31eedfc6fdec9320315866d7d905ffd7709cbc85ccb433ef4f395",
    "plan_sha": "ac50c5c53aff34feed7c3c5f92c9560b72b9afae11b88ff889c349c3c87814ed",
    "input_sha": "3efc6fd9a04c5c7987d8a59c2a8a1109b5e6c01c0414cbc8c64dc726a960a5fd",
    "expected_sha": "e751b1614f0e3dd1df206882350a8e7ea1fc938639ceef03b86c369348a081ef",
    "meta_sha": "ca6769d23b9626e276d0f39694d487edc3c8bc90f42d2ea262742b77c5bd49e8",
    "sums_sha": "a91c8cf1d817bc3ead2b7ffbd855d88dff7a0d10b1d043cafb412d85c04ff25a",
}

D44_WORD_12 = 0xD44F7F0200000026
D44_WORD_75 = 0xD44F7F0200000018
MARKER_WORD = 0xD4C00F0600000000
EXIT_WORD = 0xD400000100000000
COUNT_READ_WORD = 0xD02FAF1300006004
COUNT_UPDATE_WORD = 0xD02FAF130000C004
NOP_WORD = A.nop()

# Independent copies of the AB2a input specification.
REF_SEED = 20261230
REF_A_VALUES = (1.0, -0.5, 0.0, -0.0, 2.0, 1e-20, -1.5, 3.25)
REF_B_EDGES = (
    (0, -0.0),
    (1, 2.0),
    (2, 1e-10),
    (3, -1e-10),
    (4, 1e-20),
)
REF_B_LANE511 = 1e20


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
    return (w >> 32) & 0xFF


def _a00(t, reg):
    return A.word(0xA00, 0x00, 0x04100000 | (t << 12), reg=reg, b5l=0)


def _read(name):
    with open(os.path.join(ART_DIR, name), "rb") as fh:
        return fh.read()


def _ref_input():
    """Independent build of the packed A/B input (same specified seed/data)."""
    rng = np.random.default_rng(REF_SEED)
    bvec = rng.standard_normal(512).astype(np.float32)
    for lane, value in REF_B_EDGES:
        bvec[lane] = np.float32(value)
    bvec[511] = np.float32(REF_B_LANE511)
    b = np.tile(bvec[None, :], (8, 1)).astype(np.float32, copy=False)
    a = np.zeros((8, 512), dtype=np.float32)
    a[:, 0] = np.array(REF_A_VALUES, dtype=np.float32)
    return a, b, np.concatenate([a.reshape(-1), b.reshape(-1)]).astype("<f4")


def _ref_expected(a, b):
    """Independent vectorized reference, preserving two f32 roundings."""
    prod = np.multiply(a[:, 0][:, None], b, dtype=np.float32)
    return np.add(np.zeros_like(prod), prod, dtype=np.float32)


def _mut(words, index, value):
    out = list(words)
    out[index] = value
    return out


def test_words_and_negatives(t):
    words = B.build_ab2_words()
    t.eq("word count", len(words), 128)
    t.eq("word count constant", B.AB2_TOTAL_WORDS, 128)
    t.eq("text bytes", len(words) * 8, 1024)
    t.eq("words check clean", B.check_ab2_words(words), [])
    t.eq("prefix = DemoAdd[0:55]", words[:55],
         list(KD.DEMO_ADD_STOCK_WORDS[:55]))
    t.eq("suffix = DemoAdd[68:112]", words[71:115],
         list(KD.DEMO_ADD_STOCK_WORDS[68:]))
    t.eq("suffix start constant", B.AB2_SUFFIX_START, 71)
    t.eq("prefix length", len(words[:55]), 55)
    t.eq("suffix shifted length", len(words[71:115]), 44)
    t.eq("pad NOP count", len(words[101:128]), 27)
    t.eq("pad NOP all", all(w == NOP_WORD for w in words[101:128]), True)

    t.eq("markers at 54/71", [i for i, w in enumerate(words)
                              if w == MARKER_WORD], [54, 71])
    t.eq("d44 positions", [i for i, w in enumerate(words)
                           if _op(w) == 0xD44], [12, 75])
    t.eq("d44 word12", words[12], D44_WORD_12)
    t.eq("d44 word75", words[75], D44_WORD_75)
    t.eq("word8 is DemoAdd load config", words[8],
         KD.DEMO_ADD_STOCK_WORDS[8])
    t.eq("word8 opcode is not d44", _op(words[8]) != 0xD44, True)
    t.eq("word8 exact conflict documented", B.check_ab2_words(words), [])

    t.eq("a00 positions", [i for i, w in enumerate(words)
                           if _op(w) == 0xA00], [58, 61])
    t.eq("a20 positions", [i for i, w in enumerate(words)
                           if _op(w) == 0xA20], [68])
    t.eq("a00 T=9 reg3 word58", words[58],
         A.word(0xA00, 0x00, 0x04100000 | (9 << 12), reg=3, b5l=0))
    t.eq("a00 word58 T field", (words[58] >> 12) & 0xF, 9)
    t.eq("a00 word58 reg", A.reg_of(words[58]), 3)
    t.eq("a00 T=2 reg2 word61", words[61], KD.DEMO_ADD_STOCK_WORDS[60])
    t.eq("a20 T=0 reg1 word68", words[68], KD.DEMO_ADD_STOCK_WORDS[65])
    t.eq("v9=0 word57", words[57], A.movi_v(9, 0))
    t.eq("acc0 word63", words[63], A.movi_v(1, 0))
    t.eq("MUL word64", words[64],
         A.vec_binary(0x00, reg=2, src_a=2, src_b=3, mode=1))
    t.eq("ADD word65", words[65], KD.DEMO_ADD_STOCK_WORDS[62])
    t.eq("sync4 low=0 word62", words[62], KD.DEMO_ADD_STOCK_WORDS[61])
    t.eq("sync7 word69", words[69], KD.DEMO_ADD_STOCK_WORDS[66])
    t.eq("sync3 word70", words[70], KD.DEMO_ADD_STOCK_WORDS[67])
    t.eq("store base word66", words[66], KD.DEMO_ADD_STOCK_WORDS[63])
    t.eq("store cfg word67", words[67], KD.DEMO_ADD_STOCK_WORDS[64])
    t.eq("C_SETUP shifted", words[76:99],
         list(KD.DEMO_ADD_STOCK_WORDS[73:96]))
    t.eq("C tail word99", words[99], KD.DEMO_ADD_STOCK_WORDS[96])
    t.eq("EXIT word100", words[100], EXIT_WORD)
    t.eq("EXIT is DemoAdd shifted", words[100], KD.DEMO_ADD_STOCK_WORDS[97])
    t.eq("body length", len(words[55:71]), 16)
    t.eq("exact body",
         words[55:71],
         [KD.DEMO_ADD_STOCK_WORDS[55], KD.DEMO_ADD_STOCK_WORDS[56],
          A.movi_v(9, 0), _a00(9, 3),
          KD.DEMO_ADD_STOCK_WORDS[58], KD.DEMO_ADD_STOCK_WORDS[59],
          KD.DEMO_ADD_STOCK_WORDS[60], KD.DEMO_ADD_STOCK_WORDS[61],
          A.movi_v(1, 0), A.vec_binary(0x00, reg=2, src_a=2, src_b=3),
          KD.DEMO_ADD_STOCK_WORDS[62], KD.DEMO_ADD_STOCK_WORDS[63],
          KD.DEMO_ADD_STOCK_WORDS[64], KD.DEMO_ADD_STOCK_WORDS[65],
          KD.DEMO_ADD_STOCK_WORDS[66], KD.DEMO_ADD_STOCK_WORDS[67]])
    t.eq("sync positions",
         [i for i, w in enumerate(words) if _op(w) == 0xD60],
         [19, 39, 51, 52, 53, 62, 69, 70, 82])
    t.eq("no d4c/02 back-edge",
         [i for i, w in enumerate(words)
          if _op(w) == 0xD4C and _b4(w) == 0x02], [])
    t.eq("no d02/13 count",
         [i for i, w in enumerate(words)
          if _op(w) == 0xD02 and _b4(w) == 0x13], [])
    t.eq("no count read", COUNT_READ_WORD in words, False)
    t.eq("no count update", COUNT_UPDATE_WORD in words, False)
    t.eq("no d02 at all", any(_op(w) == 0xD02 for w in words), False)
    t.eq("T=4 absent", any(_op(w) == 0xA00 and ((w >> 12) & 0xF) == 4
                           for w in words), False)
    t.eq("T=5 absent", any(_op(w) == 0xA00 and ((w >> 12) & 0xF) == 5
                           for w in words), False)
    t.eq("T=9 count", sum(1 for w in words
                          if _op(w) == 0xA00 and ((w >> 12) & 0xF) == 9), 1)
    t.eq("T=2 count", sum(1 for w in words
                          if _op(w) == 0xA00 and ((w >> 12) & 0xF) == 2), 1)
    t.eq("MUL/ADD counts",
         (sum(1 for w in words
              if _op(w) == 0x602 and _b4(w) == 0x00),
          sum(1 for w in words
              if _op(w) == 0x602 and _b4(w) == 0x01)), (1, 1))

    def must_fail(name, mutant):
        t.check("negative " + name, bool(B.check_ab2_words(mutant)),
                "mutation unexpectedly passed")

    must_fail("d44 12 -> NOP", _mut(words, 12, NOP_WORD))
    must_fail("d44 75 -> NOP", _mut(words, 75, NOP_WORD))
    must_fail("marker 54 -> NOP", _mut(words, 54, NOP_WORD))
    must_fail("marker 71 -> NOP", _mut(words, 71, NOP_WORD))
    must_fail("word8 -> d44", _mut(words, 8, D44_WORD_12))
    must_fail("word58 T=9 -> T=4", _mut(words, 58, _a00(4, 3)))
    must_fail("word58 reg3 -> reg2", _mut(words, 58, _a00(9, 2)))
    must_fail("word61 T=2 -> T=9", _mut(words, 61, _a00(9, 2)))
    must_fail("word57 v9 offset -> 0x800", _mut(words, 57, A.movi_v(9, 0x800)))
    must_fail("word62 sync4 -> low0x7000",
              _mut(words, 62, KD.DEMO_ADD_STOCK_WORDS[61] | 0x7000))
    must_fail("sync4 removed", _mut(words, 62, NOP_WORD))
    must_fail("ACC0 removed", _mut(words, 63, NOP_WORD))
    must_fail("MUL removed", _mut(words, 64, NOP_WORD))
    must_fail("ADD removed", _mut(words, 65, NOP_WORD))
    must_fail("a20 removed", _mut(words, 68, NOP_WORD))
    must_fail("sync7 removed", _mut(words, 69, NOP_WORD))
    must_fail("sync3 removed", _mut(words, 70, NOP_WORD))
    must_fail("d4c/02 inserted",
              _mut(words, 64, 0xD4C02F0600000000))
    must_fail("d02/13 inserted",
              _mut(words, 64, COUNT_UPDATE_WORD))
    must_fail("prefix word9 changed", _mut(words, 9, 0))
    must_fail("C_SETUP changed", _mut(words, 76, 0))
    must_fail("body word deleted", words[:64] + words[65:])
    must_fail("extra NOP appended", words + [NOP_WORD])
    must_fail("store wait changed", _mut(words, 69, 0xD600040100007000))


def test_semantics_and_input(t):
    a_ref, b_ref, x_ref = _ref_input()
    t.eq("seed pin", B.AB2_INPUT_SEED, REF_SEED)
    t.eq("A values pin", tuple(B.AB2_A_VALUES), tuple(REF_A_VALUES))
    t.eq("B edges pin",
         tuple((int(k), float(v)) for k, v in B.AB2_B_EDGES),
         tuple((k, v) for k, v in REF_B_EDGES))
    t.eq("B lane511 pin", float(B.AB2_B_LANE511), REF_B_LANE511)
    xb = B.make_ab2_input()
    t.eq("input length", len(xb), 32768)
    t.eq("input bytes exact", xb, x_ref.astype("<f4").tobytes())
    t.eq("A/B unpack shape", tuple(a_ref.shape), (8, 512))
    a, b = B.unpack_ab2(xb)
    t.eq("A unpack exact", a.view(np.uint32).tobytes(),
         a_ref.view(np.uint32).tobytes())
    t.eq("B unpack exact", b.view(np.uint32).tobytes(),
         b_ref.view(np.uint32).tobytes())
    t.eq("B rows replicated", all(np.array_equal(b[0], b[m])
                                  for m in range(8)), True)
    t.eq("B lane511", float(b[0, 511]), float(np.float32(REF_B_LANE511)))
    t.eq("B edge lanes", [float(b[0, k]) for k, _ in REF_B_EDGES],
         [float(np.float32(v)) for _, v in REF_B_EDGES])
    t.eq("A scalar lanes", [float(a[m, 0]) for m in range(8)],
         [float(np.float32(v)) for v in REF_A_VALUES])
    t.eq("A rows nonzero lane0 only",
         bool(np.all(a[:, 1:] == 0)), True)

    y_ref = _ref_expected(a_ref, b_ref)
    y = B.simulate_ab2(xb)
    t.eq("sim shape", tuple(y.shape), (8, 512))
    t.eq("sim bytes length", y.astype("<f4").tobytes().__len__(), 16384)
    t.eq("sim exact independent numpy",
         y.astype("<f4").tobytes(), y_ref.astype("<f4").tobytes())
    t.eq("sim bitwise expected",
         y.view(np.uint32).tobytes(), y_ref.view(np.uint32).tobytes())
    t.eq("expected bytes", y_ref.astype("<f4").tobytes().__len__(), 16384)
    t.eq("all expected finite", bool(np.isfinite(y_ref).all()), True)
    t.eq("no undefined rows", len(y_ref) == 8, True)
    t.eq("A=0 row all bits zero", bool(np.all(y_ref[2] == 0)), True)
    t.eq("A=-0 row all bits zero", bool(np.all(y_ref[3] == 0)), True)
    nz_rows = [m for m in range(8) if np.any(y_ref[m] != 0)]
    t.eq("data covers >=6 nonzero rows", len(nz_rows) >= 6, True)
    t.eq("row0 lanes nonzero >=510",
         int(np.count_nonzero(y_ref[0])) >= 510, True)
    t.eq("row7 lanes nonzero >=510",
         int(np.count_nonzero(y_ref[7])) >= 510, True)
    t.eq("rows 0/1 differ", bool(np.any(
        y_ref[0].view(np.uint32) != y_ref[1].view(np.uint32))), True)
    t.eq("row 5 finite small/zero", bool(np.isfinite(y_ref[5]).all()), True)
    # Independent check of the K=1 row-wise formula out[m,i]=a[m]*b[m,i].
    t.eq("row formula sample",
         [float(y_ref[m, 0]) for m in range(8)],
         [float(np.float32(np.float32(0.0) + np.float32(
             np.float32(REF_A_VALUES[m]) * np.float32(b_ref[m, 0]))))
          for m in range(8)])
    for bad in (b"", b"x", xb[:-1], xb + b"x"):
        raised = False
        try:
            B.unpack_ab2(bad)
        except B.GemmAb2Error:
            raised = True
        t.check("unpack rejects bad length %d" % len(bad), raised)
    art = _read("gemm_ab2a_m8k1n512.expected.bin")
    t.eq("artifact expected == independent",
         art, y_ref.astype("<f4").tobytes())
    t.eq("artifact expected frozen sha", _sha(art), FROZEN["expected_sha"])
    inp = _read("gemm_ab2a_m8k1n512.input.bin")
    t.eq("artifact input == independent", inp, x_ref.astype("<f4").tobytes())
    t.eq("artifact input frozen sha", _sha(inp), FROZEN["input_sha"])


def test_elf_and_plan(t):
    elfb, words = B.build_ab2_elf()
    t.eq("ELF size", len(elfb), 2672)
    t.eq("ELF sha", _sha(elfb), FROZEN["elf_sha"])
    t.eq("ELF bytes from words",
         elfb, _read(FROZEN["elf_name"]))
    m = E.MidaElf.parse(elfb)
    t.eq("kernel count", len(m.kernels), 1)
    k = m.kernels[0]
    t.eq("kernel name", k.name, "ProbeGemmAb2aM8K1N512F32")
    t.eq("kernel text bytes", len(k.text), 1024)
    t.eq("kernel text equals words", k.text,
         b"".join(struct.pack("<Q", w) for w in words))
    t.eq("kernel arg", k.arg, bytes(KD.ARG))
    t.eq("kernel abi", k.abi, bytes(KD.ABI))
    t.eq("kernel info", k.info, bytes(KD.INFO))
    t.eq("kernel dsmem", k.dsmem, 0x20000)
    t.eq("ABI 6-arg bytes", KD.ABI.hex(), "201000013026000018000000")
    t.eq("ARG 6-halfword bytes", KD.ARG.hex(),
         "000302030403060207020802")
    t.eq("INFO word2", struct.unpack("<III", bytes(KD.INFO))[2], 7)
    t.eq("dsmem 128 KiB", 0x20000, 128 * 1024)
    t.eq("kernel a00 T=9 present",
         sum(1 for w in words if _op(w) == 0xA00
             and ((w >> 12) & 0xF) == 9), 1)
    t.eq("kernel text 128-byte aligned", len(k.text) % 128, 0)
    t.eq("words build check clean", B.check_ab2_words(words), [])

    plan = B.gen_ab2_plan(FROZEN["elf_name"])
    t.eq("plan sha", _sha(plan.encode()), FROZEN["plan_sha"])
    t.eq("plan matches artifact", plan.encode(),
         _read("gemm_ab2a_m8k1n512.xkg"))
    t.eq("plan check clean",
         B.check_ab2_plan(plan, FROZEN["elf_name"]), [])
    t.eq("plan has 5 non-comment lines",
         len([l for l in plan.splitlines()
              if l.strip() and not l.lstrip().startswith("#")]), 5)
    t.eq("plan has 3 TMA args",
         plan.count("arg=tma:"), 3)
    t.eq("plan has 3 u32 args",
         plan.count("arg=u32:0"), 3)
    t.eq("plan geometry count",
         plan.count("512,1,1:512,8,1,1:512,1,1,1"), 3)
    t.eq("plan dispatch=8", "dispatch=8" in plan, True)
    t.eq("plan block=512", "block=512" in plan, True)
    t.eq("plan shared=0x20000", "shared=0x20000" in plan, True)
    t.eq("plan no box8", "512,8,1:512,1,1" not in plan, True)
    t.eq("plan parent ab", "buf ab 32768 zero" in plan, True)
    t.eq("plan A subbuf", "subbuf a ab 0 16384" in plan, True)
    t.eq("plan B subbuf", "subbuf b ab 16384 16384" in plan, True)
    t.eq("plan C buf", "buf c 16384 zero" in plan, True)

    def must_fail_plan(name, bad_plan, elf_name=FROZEN["elf_name"]):
        t.check("plan negative " + name,
                bool(B.check_ab2_plan(bad_plan, elf_name)),
                "mutation unexpectedly passed")

    lines = plan.splitlines()
    must_fail_plan("drop subbuf b", "\n".join(
        [l for l in lines if not l.startswith("subbuf b ")]))
    must_fail_plan("drop A/B parent buf", "\n".join(
        [l for l in lines if not l.startswith("buf ab ")]))
    must_fail_plan("wrong subbuf B offset", plan.replace(
        "subbuf b ab 16384 16384", "subbuf b ab 0 16384"))
    must_fail_plan("extra buffer", plan.replace(
        "node n0", "buf z 16 zero\nnode n0"))
    must_fail_plan("B geometry box8", plan.replace(
        "arg=tma:b:3:1:512,1,1:512,8,1,1:512,1,1,1",
        "arg=tma:b:3:1:512,8,1:512,1,1:512,1,1,1"))
    must_fail_plan("duplicate tma:a as b", plan.replace(
        "arg=tma:b:3:1:", "arg=tma:a:3:1:"))
    must_fail_plan("wrong slot B", plan.replace(
        "arg=tma:b:3:1:", "arg=tma:b:3:2:"))
    must_fail_plan("u64 instead of u32", plan.replace(
        "arg=u32:0", "arg=u64:0", 1))
    must_fail_plan("remove B arg", plan.replace(
        " arg=tma:b:3:1:512,1,1:512,8,1,1:512,1,1,1", "", 1))
    must_fail_plan("wrong node kernel", plan.replace(
        "ProbeGemmAb2aM8K1N512F32", "ProbeWrong", 1))
    must_fail_plan("wrong ELF", plan,
                   elf_name="probe_other.elf")
    must_fail_plan("dispatch=4", plan.replace("dispatch=8", "dispatch=4"))
    must_fail_plan("no traversal", plan.replace(" traversal=0", ""))
    must_fail_plan("shared=0x10000", plan.replace(
        "shared=0x20000", "shared=0x10000"))
    must_fail_plan("no launch", plan.replace(
        " block=512 dispatch=8 traversal=0 shared=0x20000", ""))
    must_fail_plan("second node", plan + "node n1 x y\n")
    must_fail_plan("box8 in A geometry", plan.replace(
        "arg=tma:a:3:0:512,1,1:512,8,1,1:512,1,1,1",
        "arg=tma:a:3:0:512,8,1:512,8,1,1:512,1,1,1"))
    must_fail_plan("reorder args", plan.replace(
        "arg=tma:a:3:0:512,1,1:512,8,1,1:512,1,1,1 "
        "arg=tma:b:3:1:512,1,1:512,8,1,1:512,1,1,1",
        "arg=tma:b:3:1:512,1,1:512,8,1,1:512,1,1,1 "
        "arg=tma:a:3:0:512,1,1:512,8,1,1:512,1,1,1"))
    must_fail_plan("buffer size change", plan.replace(
        "subbuf b ab 16384 16384", "subbuf b ab 16384 8192"))
    must_fail_plan("empty plan", "")


def _write_art(out_dir, name, data):
    with open(os.path.join(out_dir, name), "wb") as fh:
        fh.write(data)


def test_artifacts_determinism_and_tamper(t):
    t.eq("AB2a module check dir clean", B.check_ab2_artifacts(ART_DIR), [])
    t.eq("artifact file set",
         sorted(os.listdir(ART_DIR)),
         sorted([
             FROZEN["elf_name"], "gemm_ab2a_m8k1n512.xkg",
             "gemm_ab2a_m8k1n512.input.bin",
             "gemm_ab2a_m8k1n512.expected.bin", "meta.json", "SHA256SUMS",
         ]))
    for name, key in (
            ("meta.json", "meta_sha"), ("SHA256SUMS", "sums_sha")):
        t.eq("%s sha" % name, _sha(_read(name)), FROZEN[key])
    for name, key in (
            (FROZEN["elf_name"], "elf_sha"),
            ("gemm_ab2a_m8k1n512.xkg", "plan_sha"),
            ("gemm_ab2a_m8k1n512.input.bin", "input_sha"),
            ("gemm_ab2a_m8k1n512.expected.bin", "expected_sha")):
        t.eq("%s sha pin" % name, _sha(_read(name)), FROZEN[key])
    meta = B.load_ab2_meta(ART_DIR)
    t.eq("meta stage", meta["stage"], "AB2a")
    t.eq("meta device_verified", meta["device_verified"], False)
    t.eq("meta far_ab2_implemented", meta["far_ab2_implemented"], False)
    t.eq("meta words", meta["words"], 128)
    t.eq("meta expected bytes", meta["expected_bytes"], 16384)
    t.eq("meta valid bytes", meta["valid_output_bytes"], 16384)
    t.eq("meta compare rows", meta["compare"]["rows"], list(range(8)))
    t.eq("meta compare undefined", meta["compare"]["undefined_rows"], [])
    t.eq("meta guard unregistered", meta["guard"]["status"], "unregistered")
    t.eq("meta sha matches ELF", meta["sha256"], FROZEN["elf_sha"])
    t.eq("meta plan sha", meta["plan_sha256"], FROZEN["plan_sha"])
    t.eq("meta input sha", meta["input_sha256"], FROZEN["input_sha"])
    t.eq("meta expected sha", meta["expected_sha256"], FROZEN["expected_sha"])
    t.eq("meta top-level key count >= 40", len(meta) >= 40, True)
    t.eq("meta contract present", isinstance(meta.get("contract"), dict), True)
    t.eq("contract required strings", isinstance(
        meta["contract"]["required"], list) and len(meta["contract"]["required"]) >= 8,
        True)
    joined = " ".join(meta["contract"]["required"] +
                      meta["contract"]["forbidden"]).lower()
    t.eq("contract mentions 3 TMA", "3 tma descriptor" in joined, True)
    t.eq("contract mentions no FMA", "no fma" in joined, True)
    t.eq("contract mentions unregistered", "not registered" in joined, True)
    t.eq("contract mentions B box8 limit", "b box 8" in joined, True)
    t.eq("contract mentions DemoAdd word8", "word8" in joined, True)
    t.eq("contract re-derivation equals meta", B.ab2_contract(meta),
         meta["contract"])

    with tempfile.TemporaryDirectory() as td:
        d1 = os.path.join(td, "d1")
        d2 = os.path.join(td, "d2")
        os.makedirs(d1)
        os.makedirs(d2)
        with contextlib.redirect_stdout(io.StringIO()):
            rc1 = B.main(["--emit", "--out-dir", d1])
            rc2 = B.main(["--build", "--out-dir", d2])
        t.eq("CLI emit rc", rc1, 0)
        t.eq("CLI build rc", rc2, 0)
        for name in sorted(os.listdir(ART_DIR)):
            with open(os.path.join(d1, name), "rb") as fh:
                b1 = fh.read()
            with open(os.path.join(d2, name), "rb") as fh:
                b2 = fh.read()
            t.eq("two builds identical " + name, b1, b2)
            t.eq("emit matches committed " + name, b1, _read(name))
        t.eq("temp check clean", B.check_ab2_artifacts(d1), [])
        with contextlib.redirect_stdout(io.StringIO()):
            rc = B.main(["--check", "--skip-guard", "--out-dir", d1])
        t.eq("check --skip-guard rc", rc, 0)
        with open(os.path.join(d1, "meta.json")) as fh:
            m1 = json.load(fh)
        t.eq("emit metadata equal", m1, meta)

        # Tamper one payload / metadata / sums / file-set item at a time.
        for name in sorted(os.listdir(ART_DIR)):
            d = os.path.join(td, "tamper_" + name)
            shutil.copytree(ART_DIR, d)
            p = os.path.join(d, name)
            data = bytearray(open(p, "rb").read())
            data[-1] ^= 0x01
            open(p, "wb").write(data)
            t.check("tamper payload %s detected" % name,
                    bool(B.check_ab2_artifacts(d)))
        d = os.path.join(td, "tamper_extra")
        shutil.copytree(ART_DIR, d)
        _write_art(d, "extra.bin", b"x")
        t.check("extra file detected", bool(B.check_ab2_artifacts(d)))
        d = os.path.join(td, "tamper_missing")
        shutil.copytree(ART_DIR, d)
        os.remove(os.path.join(d, "gemm_ab2a_m8k1n512.input.bin"))
        t.check("missing payload detected", bool(B.check_ab2_artifacts(d)))
        d = os.path.join(td, "tamper_sums")
        shutil.copytree(ART_DIR, d)
        p = os.path.join(d, "SHA256SUMS")
        lines = open(p).read().splitlines()
        lines[0] = "0" * 64 + lines[0][64:]
        open(p, "w").write("\n".join(lines) + "\n")
        t.check("bad SHA256SUMS digest detected",
                bool(B.check_ab2_artifacts(d)))
        d = os.path.join(td, "tamper_meta")
        shutil.copytree(ART_DIR, d)
        with open(os.path.join(d, "meta.json")) as fh:
            mm = json.load(fh)
        mm["words"] = 129
        json.dump(mm, open(os.path.join(d, "meta.json"), "w"), indent=2,
                  sort_keys=True)
        t.check("meta payload tamper detected",
                bool(B.check_ab2_artifacts(d)))


def test_contract(t):
    meta = B.load_ab2_meta(ART_DIR)
    c = meta["contract"]
    for key in ("template", "probe", "stage", "kernel", "words", "sha256",
                "required", "forbidden", "abi", "plan", "geometry", "compare",
                "semantics", "input_row_layout", "a_scalar_layout",
                "word_map_vs_demo_add", "differences_vs_demo_add",
                "differences_vs_ab1b", "differences_vs_ab1a",
                "full_ab2_limits", "ab2_bridge", "risks", "negative_tests",
                "artifact_dir", "artifacts", "valid_output_bytes", "guard"):
        t.check("contract key " + key, key in c)
    t.eq("contract stage", c["stage"], "AB2a")
    t.eq("contract probe", c["probe"], "P2-AB2a")
    t.eq("contract words", c["words"], 128)
    t.eq("contract artifacts length", len(c["artifacts"]), 6)
    t.eq("contract valid bytes", c["valid_output_bytes"], 16384)
    t.eq("contract sha matches", c["sha256"]["elf"], FROZEN["elf_sha"])
    t.eq("contract plan sha matches",
         c["sha256"]["plan"], FROZEN["plan_sha"])
    t.eq("contract has AB2a-only scope", "ab2a only" in " ".join(
        c["forbidden"] + c["required"]).lower(), True)
    t.eq("word map length", len(c["word_map_vs_demo_add"]), 16)
    t.eq("word map first", c["word_map_vs_demo_add"][0]['ab2a'], 55)
    t.eq("word map last", c["word_map_vs_demo_add"][-1]['ab2a'], 70)
    t.eq("word map entries have indices", all(
        isinstance(e.get('ab2a'), int) for e in c["word_map_vs_demo_add"]),
        True)
    t.eq("risk mentions T=9 + 3-desc", any(
        "T=9" in r and "3-descriptor" in r for r in meta["risks"]), True)
    t.eq("limit mentions box8", any(
        "box rows=8" in s for s in meta["full_ab2_limits"]), True)
    t.eq("bridge has AB2b", any(
        "AB2b" in s for s in meta["ab2_bridge"]), True)
    t.eq("triage has guard", any(
        "guard" in s for s in meta["failure_triage"]), True)
    t.eq("contract guard status", c["guard"]["status"], "unregistered")
    t.eq("contract elf sha no registration",
         c["guard"]["elf_sha256"], FROZEN["elf_sha"])
    t.eq("contract plan sha no registration",
         c["guard"]["plan_sha256"], FROZEN["plan_sha"])
    t.eq("no waiver key in meta guard", "waiver" in c["guard"], False)


def main():
    t = _T()
    test_words_and_negatives(t)
    test_semantics_and_input(t)
    test_elf_and_plan(t)
    test_artifacts_determinism_and_tamper(t)
    test_contract(t)
    print("AB2a TEST: passed=%d failed=%d" % (t.passed, t.failed))
    return 0 if t.failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
