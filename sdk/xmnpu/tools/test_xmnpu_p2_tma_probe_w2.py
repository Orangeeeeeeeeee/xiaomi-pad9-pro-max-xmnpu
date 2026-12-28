#!/usr/bin/env python3
"""Tests for P2-AB2b-W2 (B box rows=8 + dispatch=2, K=1 single round).

Self-contained: every artifact is generated into a temporary directory with
the pinned sentinel input (no device, no pre-generated fallback).  The CPU
reference in TestProbeW2InputOracle is independent of the generator's numpy
oracle: it uses struct-based scalar f32 rounding for each multiply/add pair
in order (no FMA, no f64 accumulation).
"""

from __future__ import annotations

import hashlib
import json
import os
import struct
import subprocess
import sys
import tempfile
import unittest

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import xmnpu_elf as XELF  # noqa: E402
import xmnpu_guard as G  # noqa: E402
import xmnpu_p2_gemm_ab2 as AB2  # noqa: E402
import xmnpu_p2_tma_probe_a as PA  # noqa: E402
import xmnpu_p2_tma_probe_ab2b as PB8  # noqa: E402
import xmnpu_p2_tma_probe_w2 as PW  # noqa: E402

PROBE_W2_ELF_SHA = (
    "1b34824c652308daf280cb72bca5183ac94d4768bf518ed68ccb3b79dd2aa91b")
PROBE_W2_PLAN_SHA = (
    "2b82b539aa21e5373e925104c0682960893a0542646df9cbada1dc2a95f5e61c")
PROBE_W2_INPUT_SHA = (
    "e7a0f11f84551d2e63ff971d6c01bf3709858e5969f6d220b8c62ff3f6c7668c")
PROBE_W2_EXPECTED_SHA = (
    "ecb216656c6900406b1058fa566f8970e836d2cc0546586450cc8c5d9f53033e")
PROBE_W2_ELF_NAME = "probe_ProbeAb2bW2D2K1N512F32_1b34824c65.elf"
PROBE_W2_PLAN_NAME = "tma_ab2b_w2_d2k1n512.xkg"
PROBE_W2_INPUT_NAME = "tma_ab2b_w2_d2k1n512.input.bin"
PROBE_W2_EXPECTED_NAME = "tma_ab2b_w2_d2k1n512.expected.bin"
PROBE_W2_KERNEL = "ProbeAb2bW2D2K1N512F32"

SENTINEL = (-0.0, 2.0, -2.0, 0.5, -0.5, 1.0, 3.0, -1.0)


def _f32(x: float) -> float:
    return struct.unpack("<f", struct.pack("<f", x))[0]


def _mutate_word(elfb: bytes, index: int, word: int) -> bytes:
    elf = XELF.MidaElf.parse(elfb)
    text = bytearray(elf.kernels[0].text)
    struct.pack_into("<Q", text, index * 8, word)
    elf.kernels[0].text = bytes(text)
    return elf.build()


class _TmpCase(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.mkdtemp(prefix="xmnpu_tma_probe_w2_test_")

    def tearDown(self) -> None:
        import shutil
        shutil.rmtree(self.tmp, ignore_errors=True)

    def write(self, name: str, data, binary: bool = True) -> str:
        path = os.path.join(self.tmp, name)
        mode = "wb" if binary else "w"
        with open(path, mode) as fh:
            fh.write(data)
        return path


class TestProbeW2GeometryAndPlan(_TmpCase):
    def test_geometry_constants(self) -> None:
        self.assertEqual(PW.check_probe_w2_geometry(), [])
        self.assertEqual(PW.W2_WIDTH, 512)
        self.assertEqual(PW.W2_K, 1)
        self.assertEqual(PW.W2_B_TENSOR_ROWS, 8)
        self.assertEqual(PW.W2_B_BOX_ROWS, 8)
        self.assertEqual(PW.W2_B_BOX_BYTES, 0x4000)
        self.assertEqual(PW.W2_B_WINDOW_START, 0x8000)
        self.assertEqual(PW.W2_B_WINDOW_END, 0xC000)
        self.assertEqual(PW.W2_STOCK_B_WINDOW_START, 0x2000)
        self.assertEqual(PW.W2_A_WINDOW_START, 0x0000)
        self.assertEqual(PW.W2_A_WINDOW_END, 0x0800)
        self.assertEqual(PW.W2_C_WINDOW_START, 0x4000)
        self.assertEqual(PW.W2_C_WINDOW_END, 0x4800)
        self.assertEqual(PW.W2_SHARED, 0x20000)
        self.assertEqual(PW.W2_A_BOX_ROWS, 1)
        self.assertEqual(PW.W2_C_BOX_ROWS, 1)
        self.assertEqual(PW.W2_A_TENSOR_ROWS, 8)
        self.assertEqual(PW.W2_C_TENSOR_ROWS, 8)
        self.assertEqual(PW.W2_DISPATCH, 2)
        self.assertEqual(PW.W2_BLOCK, 512)
        self.assertEqual(PW.W2_TRAVERSAL, 0)
        self.assertEqual(PW.W2_INPUT_BYTES, 32768)
        self.assertEqual(PW.W2_EXPECTED_BYTES, 4096)
        self.assertEqual(PW.W2_COMPARE_BYTES, 4096)
        self.assertEqual(PW.W2_VALID_OUTPUT_BYTES, 4096)
        self.assertEqual(PW.W2_OUTPUT_BYTES, 16384)
        self.assertEqual(PW.W2_B_SUBBUF_OFFSET, 0x4000)
        self.assertEqual(PW.W2_ELF_SHA256, PROBE_W2_ELF_SHA)
        self.assertEqual(PW.W2_PLAN_SHA256, PROBE_W2_PLAN_SHA)
        self.assertEqual(PW.elf_name_for_sha(PROBE_W2_ELF_SHA),
                         PROBE_W2_ELF_NAME)
        self.assertEqual(PW.W2_TOTAL_WORDS, 128)
        self.assertEqual(PW.W2_PREFIX_WORDS_COUNT, 55)
        self.assertEqual(PW.W2_BODY_WORDS_COUNT, 16)
        self.assertEqual(PW.W2_SUFFIX_WORDS_COUNT, 44)
        self.assertEqual(PW.W2_PAD_WORDS_COUNT, 13)
        self.assertEqual(PW.W2_BODY_START, 55)
        self.assertEqual(PW.W2_SUFFIX_START, 71)
        self.assertEqual(PW.W2_PAD_START, 115)
        self.assertEqual(PW.W2_EXIT_POSITION, 100)
        # Windows are disjoint: A < C < B < shared.
        self.assertLessEqual(PW.W2_A_WINDOW_END, PW.W2_C_WINDOW_START)
        self.assertLessEqual(PW.W2_C_WINDOW_END, PW.W2_B_WINDOW_START)
        self.assertLess(PW.W2_B_WINDOW_END, PW.W2_SHARED)
        self.assertEqual(512 * 8 * 4, 0x4000)
        self.assertEqual(0x8000 + 0x4000, 0xC000)
        # New SHAs never reuse AB2b-B8's 192-word SHA.
        self.assertNotEqual(PROBE_W2_ELF_SHA, PB8.AB2B_ELF_SHA256)
        self.assertNotEqual(PROBE_W2_PLAN_SHA, PB8.AB2B_PLAN_SHA256)

    def test_plan_exact_fields(self) -> None:
        plan = PW.gen_probe_w2_plan(PROBE_W2_ELF_NAME)
        self.assertEqual(PW.check_probe_w2_plan(plan, PROBE_W2_ELF_NAME), [])
        self.assertEqual(hashlib.sha256(plan.encode()).hexdigest(),
                         PROBE_W2_PLAN_SHA)
        semantic = [l for l in plan.splitlines()
                    if l.strip() and not l.lstrip().startswith("#")]
        self.assertEqual(len(semantic), 5)
        self.assertEqual(semantic[0], "buf ab 32768 zero")
        self.assertEqual(semantic[1], "subbuf a ab 0 16384")
        self.assertEqual(semantic[2], "subbuf b ab 16384 16384")
        self.assertEqual(semantic[3], "buf c 16384 zero")
        node = semantic[4]
        self.assertTrue(node.startswith(
            "node n0 %s %s " % (PROBE_W2_ELF_NAME, PROBE_W2_KERNEL)), node)
        self.assertIn(
            "arg=tma:a:3:0:512,1,1:512,8,1,1:512,1,1,1", node)
        self.assertIn(
            "arg=tma:b:3:1:512,8,1:512,8,1,1:512,8,1,1", node)
        self.assertIn(
            "arg=tma:c:3:2:512,1,1:512,8,1,1:512,1,1,1", node)
        self.assertIn("arg=u32:0 arg=u32:0 arg=u32:0", node)
        self.assertTrue(node.endswith(
            "block=512 dispatch=2 traversal=0 shared=0x20000"), node)
        self.assertNotIn("arg=u64:", node)
        self.assertIn("B box8/tensor8", plan)
        self.assertIn("0x8000", plan)
        self.assertIn("dispatch=2", plan)
        self.assertIn("device NOT RUN", plan)
        self.assertIn("device_verified=false", plan)

    def test_plan_negative_mutations(self) -> None:
        base = PW.gen_probe_w2_plan(PROBE_W2_ELF_NAME)
        b_ok = "arg=tma:b:3:1:512,8,1:512,8,1,1:512,8,1,1"
        a_ok = "arg=tma:a:3:0:512,1,1:512,8,1,1:512,1,1,1"
        c_ok = "arg=tma:c:3:2:512,1,1:512,8,1,1:512,1,1,1"
        launch_ok = "block=512 dispatch=2 traversal=0 shared=0x20000"
        cases = {
            "b_p1_rows_1": base.replace(
                b_ok, "arg=tma:b:3:1:512,1,1:512,8,1,1:512,8,1,1"),
            "b_p2_rows_1": base.replace(
                b_ok, "arg=tma:b:3:1:512,8,1:512,1,1,1:512,8,1,1"),
            "b_p2_rows_4": base.replace(
                b_ok, "arg=tma:b:3:1:512,8,1:512,4,1,1:512,8,1,1"),
            "b_p3_rows_1": base.replace(
                b_ok, "arg=tma:b:3:1:512,8,1:512,8,1,1:512,1,1,1"),
            "b_p3_rows_4": base.replace(
                b_ok, "arg=tma:b:3:1:512,8,1:512,8,1,1:512,4,1,1"),
            "b_width_256": base.replace(
                b_ok, "arg=tma:b:3:1:256,8,1:256,8,1,1:256,8,1,1"),
            "b_gid_2": base.replace(
                b_ok, "arg=tma:b:3:2:512,8,1:512,8,1,1:512,8,1,1"),
            "b_fmt_2": base.replace(
                b_ok, "arg=tma:b:2:1:512,8,1:512,8,1,1:512,8,1,1"),
            "swap_a_b_args": base.replace(a_ok, "@@").replace(
                b_ok, a_ok).replace("@@", b_ok).replace(
                "arg=tma:a:3:0:", "arg=tma:a:3:1:"),
            "a_box_rows_8": base.replace(
                a_ok, "arg=tma:a:3:0:512,8,1:512,8,1,1:512,1,1,1"),
            "a_tensor_rows_4": base.replace(
                a_ok, "arg=tma:a:3:0:512,1,1:512,4,1,1:512,1,1,1"),
            "c_box_rows_2": base.replace(
                c_ok, "arg=tma:c:3:2:512,2,1:512,8,1,1:512,1,1,1"),
            "c_tensor_rows_4": base.replace(
                c_ok, "arg=tma:c:3:2:512,1,1:512,4,1,1:512,1,1,1"),
            "dispatch_1": base.replace(
                launch_ok, "block=512 dispatch=1 traversal=0 shared=0x20000"),
            "dispatch_8": base.replace(
                launch_ok, "block=512 dispatch=8 traversal=0 shared=0x20000"),
            "block_256": base.replace(
                launch_ok, "block=256 dispatch=2 traversal=0 shared=0x20000"),
            "shared_0x10000": base.replace(
                launch_ok,
                "block=512 dispatch=2 traversal=0 shared=0x10000"),
            "traversal_1": base.replace(
                launch_ok, "block=512 dispatch=2 traversal=1 shared=0x20000"),
            "u32_value_1": base.replace("arg=u32:0 arg=u32:0",
                                        "arg=u32:1 arg=u32:0"),
            "u32_to_u64": base.replace("arg=u32:0", "arg=u64:0", 1),
            "missing_u32": base.replace(" arg=u32:0", "", 1),
            "extra_arg": base.replace(
                launch_ok, "arg=u32:0 " + launch_ok),
            "ab_small": base.replace("buf ab 32768 zero",
                                     "buf ab 16384 zero"),
            "b_subbuf_small": base.replace("subbuf b ab 16384 16384",
                                           "subbuf b ab 16384 8192"),
            "c_small": base.replace("buf c 16384 zero", "buf c 8192 zero"),
            "a_subbuf_offset": base.replace("subbuf a ab 0 16384",
                                            "subbuf a ab 1 16384"),
            "extra_buffer": base.replace(
                "node n0 ", "buf d 16 zero\nnode n0 "),
            "node_id": base.replace("node n0 ", "node n1 "),
            "wrong_elf_token": base.replace(
                PROBE_W2_ELF_NAME, "other_" + PROBE_W2_ELF_NAME),
            "wrong_kernel": base.replace(
                PROBE_W2_KERNEL, "DemoAddKernel"),
            "extra_comment": base + "# benign comment\n",
            "edited_comment": base.replace(
                "device_verified=false", "device_verified=true"),
        }
        for label, mutated in cases.items():
            self.assertNotEqual(mutated, base, label)
            self.assertTrue(PW.check_probe_w2_plan(
                mutated, PROBE_W2_ELF_NAME),
                            "%s unexpectedly passed check_probe_w2_plan"
                            % label)
        self.assertTrue(PW.check_probe_w2_plan(base[:-1],
                                               PROBE_W2_ELF_NAME))
        self.assertTrue(PW.check_probe_w2_plan(
            base.replace("\n", "\r\n"), PROBE_W2_ELF_NAME))


class TestProbeW2InputOracle(_TmpCase):
    def test_input_layout_and_determinism(self) -> None:
        x1 = PW.make_probe_w2_input()
        x2 = PW.make_probe_w2_input()
        self.assertEqual(x1, x2)
        self.assertEqual(len(x1), 32768)
        a = np.frombuffer(x1[:16384], dtype="<f4").reshape(8, 512)
        b = np.frombuffer(x1[16384:], dtype="<f4").reshape(8, 512)
        self.assertEqual(float(a[0, 0]), 2.0)
        self.assertEqual(float(a[1, 0]), 3.0)
        rest = a.copy()
        rest[0, 0] = 0.0
        rest[1, 0] = 0.0
        self.assertTrue(np.all(rest == 0.0))
        self.assertFalse(np.any(np.signbit(rest)))
        pat = np.tile(np.array(SENTINEL, dtype=np.float32), 64)
        self.assertEqual(b[0].tobytes(), pat.astype("<f4").tobytes(),
                         "B row0 is not the tiled sentinel vector")
        for r in range(8):
            want = np.multiply(np.float32(r + 1), pat, dtype=np.float32)
            self.assertEqual(b[r].tobytes(), want.astype("<f4").tobytes(),
                             "B row %d not (r+1)*B0" % r)
        # A rows 2..7 are never consumed by the two dispatch blocks.
        y = PW.simulate_probe_w2(x1)
        x2b = bytearray(x1)
        x2b[4096:16384] = b"\x7f" * (16384 - 4096)
        self.assertEqual(y.tobytes(),
                         PW.simulate_probe_w2(bytes(x2b)).tobytes())

    def test_independent_cpu_reference(self) -> None:
        xb = PW.make_probe_w2_input()
        got = PW.simulate_probe_w2(xb).astype("<f4").tobytes()
        expected = PW.build_probe_w2_variant()[2]
        self.assertEqual(expected, got)
        # Independent scalar reference using struct f32 rounding in order:
        # for d in 0,1: acc=+0.0f; prod=rn_f32(A[d,0]*B[0,i]);
        #               acc=rn_f32(acc+prod).
        ref = bytearray()
        for d in range(2):
            a_d0 = struct.unpack_from("<f", xb, 4 * (d * 512))[0]
            for i in range(512):
                b0i = struct.unpack_from("<f", xb, 16384 + 4 * i)[0]
                prod = _f32(a_d0 * b0i)
                acc = _f32(0.0 + prod)
                ref += struct.pack("<f", acc)
        self.assertEqual(bytes(ref), got)
        exp = np.frombuffer(expected, dtype="<f4")
        self.assertEqual(len(expected), 4096)
        self.assertEqual(len(exp), 1024)
        # Row0 = 2*B0, row1 = 3*B0 (no offset): explicit sentinel lanes.
        row0 = exp[:512]
        row1 = exp[512:]
        self.assertEqual(float(row0[1]), 4.0)
        self.assertEqual(float(row0[2]), -4.0)
        self.assertEqual(float(row0[3]), 1.0)
        self.assertEqual(float(row0[4]), -1.0)
        self.assertEqual(float(row0[5]), 2.0)
        self.assertEqual(float(row0[6]), 6.0)
        self.assertEqual(float(row0[7]), -2.0)
        self.assertEqual(float(row1[1]), 6.0)
        self.assertEqual(float(row1[2]), -6.0)
        self.assertEqual(float(row1[3]), 1.5)
        self.assertEqual(float(row1[4]), -1.5)
        self.assertEqual(float(row1[5]), 3.0)
        self.assertEqual(float(row1[6]), 9.0)
        self.assertEqual(float(row1[7]), -3.0)
        # Lane 0: rn_f32(+0.0f + rn_f32(2*-0.0)) = +0.0f (both rows).
        self.assertEqual(row0[0].tobytes(), struct.pack("<f", 0.0))
        self.assertEqual(row1[0].tobytes(), struct.pack("<f", 0.0))
        self.assertFalse(np.signbit(row0[0]))
        self.assertFalse(np.signbit(row1[0]))
        # The oracle is a no-offset expectation: row1 != 3*B7 canary.
        canary7 = PW.simulate_probe_w2_canary_row(xb, 7)
        self.assertNotEqual(row1.tobytes(), canary7.astype("<f4").tobytes())
        self.assertEqual(float(canary7[1]), 48.0)
        # Row1 (3*B0) is not 3*B_r for any r in 1..7.
        for r in range(1, 8):
            canary = PW.simulate_probe_w2_canary_row(xb, r)
            self.assertNotEqual(row1.tobytes(),
                                canary.astype("<f4").tobytes())


class TestProbeW2KernelBinding(_TmpCase):
    def test_exact_elf_words_and_windows(self) -> None:
        elfb, xb, yb, plan, meta = PW.build_probe_w2_variant()
        words = PW.build_probe_w2_words()
        self.assertEqual(len(words), 128)
        self.assertEqual(len(words) * 8, 1024)
        self.assertEqual(hashlib.sha256(elfb).hexdigest(), PROBE_W2_ELF_SHA)
        self.assertEqual(len(elfb), 2656)
        self.assertEqual(len(xb), 32768)
        self.assertEqual(len(yb), 4096)
        self.assertEqual(hashlib.sha256(xb).hexdigest(), PROBE_W2_INPUT_SHA)
        self.assertEqual(hashlib.sha256(yb).hexdigest(),
                         PROBE_W2_EXPECTED_SHA)
        self.assertEqual(hashlib.sha256(plan.encode()).hexdigest(),
                         PROBE_W2_PLAN_SHA)
        self.assertEqual(meta["sha256"], PROBE_W2_ELF_SHA)
        self.assertEqual(meta["plan_sha256"], PROBE_W2_PLAN_SHA)
        self.assertEqual(meta["words"], 128)
        self.assertEqual(meta["word_bytes"], 1024)
        self.assertEqual(meta["kernel"], PROBE_W2_KERNEL)
        self.assertEqual(meta["elf_name"], PROBE_W2_ELF_NAME)
        self.assertFalse(meta["device_verified"])
        self.assertEqual(PW.check_probe_w2_words(words), [])
        # ELF-kernel-body equality: the extracted text is exactly the words.
        elf_path = self.write("w2.elf", elfb)
        raw = G._extract_kernel_raws(elf_path)[PROBE_W2_KERNEL]
        texts = raw["text"]
        extracted = list(struct.unpack("<%dQ" % (len(texts) // 8), texts))
        self.assertEqual(extracted, words)
        # Prefix: stock except B window word 48 (0x2000 -> 0x8000).
        stock = list(AB2.AB2_STOCK_WORDS)
        self.assertEqual(stock[48], 0xD2000F0100002000)
        exp_prefix = list(AB2.AB2_PREFIX_WORDS)
        exp_prefix[48] = PW.W2_W_B_WINDOW
        self.assertEqual(words[:55], exp_prefix)
        self.assertEqual(words[48], 0xD2000F0100008000)
        self.assertEqual(PW.W2_W_B_WINDOW, 0xD2000F0100008000)
        # f00/f10 kept at stock values; C window unchanged; C f10 unchanged.
        self.assertEqual(words[34], 0xF00000000001B010)  # A f00
        self.assertEqual(words[49], 0xF000000000000010)  # B f00
        self.assertEqual(words[97], 0xD2001F0100004000)  # C window
        self.assertEqual(words[98], 0xF100000000001006)  # C f10
        self.assertEqual(words[34], stock[34])
        self.assertEqual(words[49], stock[49])
        self.assertEqual(words[97], stock[94])
        self.assertEqual(words[98], stock[95])
        # d44 at 12 and 75; d4c/06 markers at 54 and 71; exit at 100.
        self.assertEqual(words[12], stock[12])
        self.assertEqual(words[75], stock[72])
        self.assertEqual(words[54], stock[54])
        self.assertEqual(words[71], stock[68])
        self.assertEqual(G._decode_word(words[54])["b4"], 0x06)
        self.assertEqual(G._decode_word(words[71])["b4"], 0x06)
        self.assertEqual(words[100], 0xD400000100000000)
        # Body: ramp 3 + one K=1 round 8 + C store 5 = 16 words.
        self.assertEqual(PW.W2_BODY_WORDS_COUNT, 16)
        self.assertEqual(PW.W2_SUFFIX_START, 71)
        self.assertEqual(words[55], stock[55])
        self.assertEqual(words[56], stock[56])
        self.assertEqual(words[57], AB2.AB2_W_ACC0)
        self.assertEqual(words[58], PW.A.movi_v(9, 0))
        self.assertEqual(words[59], AB2.AB2_W_A00_A)
        self.assertEqual(words[60], PW.A.movi_v(2, 0x8000))
        self.assertEqual(words[61], AB2.AB2_W_B_CFG)
        self.assertEqual(words[62], AB2.AB2_W_A00_B)
        self.assertEqual(words[63], AB2.AB2_W_SYNC4_LOW0)
        self.assertEqual(words[64], AB2.AB2_W_MUL)
        self.assertEqual(words[65], AB2.AB2_W_ADD)
        self.assertEqual(words[66:71], [
            AB2.AB2_W_STORE_BASE, AB2.AB2_W_STORE_CFG,
            AB2.AB2_W_A20, AB2.AB2_W_SYNC7, AB2.AB2_W_SYNC3])
        # Suffix exact from AB2a (44 words: 71..114), then 13 NOPs.
        self.assertEqual(words[71:115], list(AB2.AB2_SUFFIX_WORDS))
        self.assertEqual(words[115:], [PW.W2_W_NOP] * 13)
        # Counts: 2 a00, 1 MUL, 1 ADD, 1 sync4, 9 sync d60 total, no
        # back-edge / d02/13 / d54/02.
        ops = [G._decode_word(w)["op"] for w in words]
        self.assertEqual(ops.count(0xA00), 2)
        self.assertEqual(ops.count(0xD60), 9)
        self.assertEqual(ops.count(0xD4C), 2)
        self.assertEqual(sum(1 for w in words
                             if G._decode_word(w)["op"] == 0xD4C
                             and G._decode_word(w)["b4"] == 0x02), 0)
        self.assertEqual(sum(1 for w in words
                             if G._decode_word(w)["op"] == 0xD02
                             and G._decode_word(w)["b4"] == 0x13), 0)
        self.assertEqual(sum(1 for w in words
                             if G._decode_word(w)["op"] == 0xD54
                             and G._decode_word(w)["b4"] == 0x02), 0)
        # Not the stock 112-word template, not AB2a 128-word, not B8 192-word.
        self.assertNotEqual(tuple(words), AB2.AB2_STOCK_WORDS)
        self.assertNotEqual(words, list(AB2.build_ab2_words()))
        self.assertNotEqual(words, list(PB8.build_probe_ab2b_words()))
        self.assertEqual(PW.check_probe_w2_geometry(), [])

    def test_word_mutations_fail(self) -> None:
        words = PW.build_probe_w2_words()
        nop = PW.W2_W_NOP
        indices = [8, 12, 34, 48, 49, 54, 55, 56, 57, 58, 59, 60, 61,
                   62, 63, 64, 65, 66, 67, 68, 69, 70, 71, 75, 97, 98,
                   100, 115, 127]
        for idx in indices:
            w = list(words)
            w[idx] = nop if w[idx] != nop else AB2.AB2_W_ADD
            self.assertTrue(PW.check_probe_w2_words(w),
                            "word %d mutation passed" % idx)
        # Back-edge d4c/02 and d02/13 are rejected anywhere.
        w = list(words)
        w[63] = 0xD4C00F0200000000
        self.assertTrue(PW.check_probe_w2_words(w))
        w = list(words)
        w[63] = 0xD0200F1300000000
        self.assertTrue(PW.check_probe_w2_words(w))
        # Wrong lengths / extra word rejected.
        self.assertTrue(PW.check_probe_w2_words(words[:127]))
        self.assertTrue(PW.check_probe_w2_words(words + [nop]))
        # Mutating the ELF changes its SHA; extracted words fail check.
        elfb = PW.build_probe_w2_elf()[0]
        mut = _mutate_word(elfb, 48, nop)
        self.assertNotEqual(hashlib.sha256(mut).hexdigest(),
                            PROBE_W2_ELF_SHA)
        mut_path = self.write("mut.elf", mut)
        raw = G._extract_kernel_raws(mut_path)[PROBE_W2_KERNEL]
        mwords = list(struct.unpack("<%dQ" % (len(raw["text"]) // 8),
                                    raw["text"]))
        self.assertTrue(PW.check_probe_w2_words(mwords))


class TestProbeW2Artifacts(_TmpCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tmp_cls = tempfile.mkdtemp(prefix="xmnpu_tma_probe_w2_art_")
        cls.dir1 = os.path.join(cls.tmp_cls, "emit1")
        cls.dir2 = os.path.join(cls.tmp_cls, "emit2")
        cls.meta1 = PW.emit_probe_w2(cls.dir1)
        cls.meta2 = PW.emit_probe_w2(cls.dir2)

    @classmethod
    def tearDownClass(cls) -> None:
        import shutil
        shutil.rmtree(cls.tmp_cls, ignore_errors=True)

    def test_deterministic_replay_byte_identical(self) -> None:
        names1 = sorted(os.listdir(self.dir1))
        names2 = sorted(os.listdir(self.dir2))
        self.assertEqual(names1, names2)
        self.assertEqual(names1, sorted([
            PROBE_W2_ELF_NAME, PROBE_W2_PLAN_NAME, PROBE_W2_INPUT_NAME,
            PROBE_W2_EXPECTED_NAME, "meta.json", "SHA256SUMS"]))
        for name in names1:
            with open(os.path.join(self.dir1, name), "rb") as fh:
                d1 = fh.read()
            with open(os.path.join(self.dir2, name), "rb") as fh:
                d2 = fh.read()
            self.assertEqual(d1, d2, "%s differs across builds" % name)
        self.assertEqual(PW.check_probe_w2_artifacts(self.dir1), [])
        self.assertEqual(PW.check_probe_w2_artifacts(self.dir2), [])
        self.assertEqual(self.meta1, self.meta2)

    def test_meta_contract_and_manifest(self) -> None:
        meta = self.meta1
        with open(os.path.join(self.dir1, "meta.json")) as fh:
            on_disk = json.load(fh)
        self.assertEqual(on_disk, json.loads(json.dumps(meta)))
        self.assertEqual(meta["sha256"], PROBE_W2_ELF_SHA)
        self.assertEqual(meta["plan_sha256"], PROBE_W2_PLAN_SHA)
        self.assertEqual(meta["input_sha256"], PROBE_W2_INPUT_SHA)
        self.assertEqual(meta["expected_sha256"], PROBE_W2_EXPECTED_SHA)
        self.assertEqual(meta["input_bytes"], 32768)
        self.assertEqual(meta["expected_bytes"], 4096)
        self.assertEqual(meta["compare_bytes"], 4096)
        self.assertEqual(meta["valid_output_bytes"], 4096)
        self.assertEqual(meta["output_bytes"], 16384)
        self.assertEqual(meta["device_verified"], False)
        self.assertEqual(meta["probe"], "P2-AB2b-W2")
        self.assertEqual(meta["stage"], "P2-AB2b-W2")
        self.assertEqual(meta["template"], "tma_probe_ab2b_w2_f32")
        self.assertEqual(meta["contract_name"],
                         "tma_probe_ab2b_w2_f32_plan")
        self.assertEqual(meta["guard"]["status"], "registered_exact_plan")
        self.assertEqual(meta["guard"]["contract"],
                         "tma_probe_ab2b_w2_f32_plan")
        self.assertEqual(meta["guard"]["elf_sha256"], PROBE_W2_ELF_SHA)
        self.assertEqual(meta["guard"]["plan_sha256"], PROBE_W2_PLAN_SHA)
        self.assertIn("P2-AB2b-W2", meta["guard"]["marker"])
        self.assertEqual(meta["plan"]["dispatch"], 2)
        self.assertEqual(meta["plan"]["block"], 512)
        self.assertEqual(meta["plan"]["traversal"], 0)
        self.assertEqual(meta["plan"]["shared"], "0x20000")
        self.assertEqual(meta["plan"]["geometry"], {
            "a": "512,1,1:512,8,1,1:512,1,1,1",
            "b": "512,8,1:512,8,1,1:512,8,1,1",
            "c": "512,1,1:512,8,1,1:512,1,1,1",
        })
        self.assertEqual(meta["plan"]["box_rows"],
                         {"a": 1, "b": 8, "c": 1})
        self.assertEqual(meta["plan"]["tensor_rows"],
                         {"a": 8, "b": 8, "c": 8})
        self.assertEqual(meta["geometry"]["B"]["box_bytes"], 0x4000)
        self.assertEqual(meta["geometry"]["B"]["subbuf_offset"], "0x4000")
        self.assertEqual(meta["geometry"]["B"]["window_start"], "0x8000")
        self.assertEqual(meta["geometry"]["B"]["window_end"], "0xc000")
        self.assertEqual(meta["geometry"]["A"]["window_start"], "0x0000")
        self.assertEqual(meta["geometry"]["A"]["window_end"], "0x0800")
        self.assertEqual(meta["geometry"]["C"]["window_start"], "0x4000")
        self.assertEqual(meta["geometry"]["C"]["window_end"], "0x4800")
        assertions = meta["geometry"]["assertions"]
        for key in ("B_box_0x4000", "B_window_0x8000",
                    "B_end_below_shared", "windows_pairwise_disjoint",
                    "A_below_C_below_B", "A_C_windows_unchanged",
                    "K_1_single_round", "dispatch_2"):
            self.assertTrue(assertions[key], key)
        wb = meta["word_binding"]
        self.assertEqual(wb["word_count"], 128)
        self.assertEqual(wb["word_bytes"], 1024)
        self.assertEqual(wb["prefix_words"], 55)
        self.assertEqual(wb["body_words"], 16)
        self.assertEqual(wb["suffix_words"], 44)
        self.assertEqual(wb["pad_words"], 13)
        self.assertTrue(wb["check_probe_w2_words_clean"])
        self.assertFalse(wb["A_window_moved_in_kernel"])
        self.assertTrue(wb["B_window_moved_in_kernel"])
        self.assertTrue(wb["C_window_unchanged_in_kernel"])
        self.assertTrue(wb["C_f10_unchanged_in_kernel"])
        kw = wb["key_words"]
        self.assertEqual(kw["A_f00"]["idx"], 34)
        self.assertEqual(kw["B_window"]["idx"], 48)
        self.assertEqual(kw["B_window"]["value"], "0xd2000f0100008000")
        self.assertEqual(kw["B_f00"]["idx"], 49)
        self.assertEqual(kw["C_window"]["idx"], 97)
        self.assertEqual(kw["C_window"]["value"], "0xd2001f0100004000")
        self.assertEqual(kw["C_f10"]["idx"], 98)
        self.assertEqual(kw["C_f10"]["value"], "0xf100000000001006")
        self.assertTrue(all(v["matches"] for v in kw.values()))
        self.assertIn("MUL", meta["semantics"])
        self.assertIn("ADD", meta["semantics"])
        self.assertIn("no FMA", meta["semantics"])
        self.assertIn("row0", meta["oracle"])
        self.assertIn("row1", meta["oracle"])
        self.assertIsNone(meta["input_seed"])
        self.assertIn("A[0,0]=2.0", meta["input_layout"]["A"])
        self.assertIn("A[1,0]=3.0", meta["input_layout"]["A"])
        self.assertIn("sentinel", meta["input_layout"]["B"])
        self.assertEqual(len(meta["result_matrix"]), 6)
        self.assertEqual(PW.probe_w2_check_contract_meta(meta), [])
        contract = meta["contract"]
        self.assertEqual(contract["name"], "tma_probe_ab2b_w2_f32_plan")
        self.assertEqual(contract["probe"], "P2-AB2b-W2")
        self.assertEqual(contract["word_count"], 128)
        self.assertEqual(contract["word_bytes"], 1024)
        self.assertFalse(contract["device_verified"])
        self.assertEqual(contract["compare_bytes"], 4096)
        self.assertEqual(contract["valid_output_bytes"], 4096)
        self.assertEqual(contract["output_bytes"], 16384)
        for key in ("plan", "input", "expected", "elf", "meta"):
            self.assertEqual(len(contract["sha256"][key]), 64)
        self.assertEqual(contract["sha256"]["elf"], PROBE_W2_ELF_SHA)
        self.assertEqual(contract["sha256"]["plan"], PROBE_W2_PLAN_SHA)
        # Payload hashes match meta.
        with open(os.path.join(self.dir1, PROBE_W2_EXPECTED_NAME),
                  "rb") as fh:
            yb = fh.read()
        self.assertEqual(hashlib.sha256(yb).hexdigest(),
                         meta["expected_sha256"])
        with open(os.path.join(self.dir1, PROBE_W2_INPUT_NAME), "rb") as fh:
            xb = fh.read()
        self.assertEqual(hashlib.sha256(xb).hexdigest(),
                         meta["input_sha256"])
        with open(os.path.join(self.dir1, PROBE_W2_PLAN_NAME)) as fh:
            plan = fh.read()
        self.assertEqual(hashlib.sha256(plan.encode()).hexdigest(),
                         meta["plan_sha256"])
        self.assertEqual(PW.check_probe_w2_plan(plan, PROBE_W2_ELF_NAME), [])
        self.assertEqual(len(meta["deviations_from_design"]), 3)
        joined = " ".join(meta["deviations_from_design"])
        self.assertIn("ramp", joined)
        self.assertIn("dispatch before block", joined)
        self.assertIn("newly authored", joined)
        self.assertGreaterEqual(len(meta["risks"]), 5)
        # SHA256SUMS lists exactly payload files with correct digests.
        with open(os.path.join(self.dir1, "SHA256SUMS")) as fh:
            lines = [l for l in fh.read().splitlines() if l.strip()]
        listed = {}
        for line in lines:
            digest, name = line.split("  ", 1)
            listed[name] = digest
        payloads = [PROBE_W2_ELF_NAME, PROBE_W2_PLAN_NAME,
                    PROBE_W2_INPUT_NAME, PROBE_W2_EXPECTED_NAME,
                    "meta.json"]
        self.assertEqual(sorted(listed), sorted(payloads))
        for name in payloads:
            with open(os.path.join(self.dir1, name), "rb") as fh:
                self.assertEqual(hashlib.sha256(fh.read()).hexdigest(),
                                 listed[name])

    def test_artifact_tamper_detected(self) -> None:
        import shutil
        payloads = [PROBE_W2_ELF_NAME, PROBE_W2_PLAN_NAME,
                    PROBE_W2_INPUT_NAME, PROBE_W2_EXPECTED_NAME,
                    "meta.json"]
        for name in payloads + ["SHA256SUMS"]:
            dst = os.path.join(self.tmp, "tamper_" + name)
            shutil.copytree(self.dir1, dst)
            path = os.path.join(dst, name)
            with open(path, "rb") as fh:
                data = bytearray(fh.read())
            data[-1] ^= 0x01
            with open(path, "wb") as fh:
                fh.write(bytes(data))
            issues = PW.check_probe_w2_artifacts(dst)
            self.assertTrue(issues, "tampered %s not detected" % name)
            shutil.rmtree(dst, ignore_errors=True)
        self.assertTrue(PW.check_probe_w2_artifacts(
            os.path.join(self.tmp, "nope")))
        dst = os.path.join(self.tmp, "extra")
        shutil.copytree(self.dir1, dst)
        with open(os.path.join(dst, "extra.bin"), "wb") as fh:
            fh.write(b"x")
        self.assertTrue(PW.check_probe_w2_artifacts(dst))
        os.remove(os.path.join(dst, "extra.bin"))
        os.remove(os.path.join(dst, "meta.json"))
        self.assertTrue(PW.check_probe_w2_artifacts(dst))

    def test_cli_emit_and_check(self) -> None:
        out = os.path.join(self.tmp, "cli_out")
        env = dict(os.environ)
        env.setdefault("TMPDIR", self.tmp)
        script = os.path.join(HERE, "xmnpu_p2_tma_probe_w2.py")
        cp = subprocess.run(
            [sys.executable, script, "--emit", "--out-dir", out],
            capture_output=True, text=True, env=env)
        self.assertEqual(cp.returncode, 0, cp.stdout + cp.stderr)
        self.assertIn("AB2bW2 words=128", cp.stdout)
        self.assertIn("B_window=[0x8000,0xc000)", cp.stdout)
        self.assertIn("B_box=0x4000", cp.stdout)
        self.assertEqual(PW.check_probe_w2_artifacts(out), [])
        cp = subprocess.run(
            [sys.executable, script, "--check", "--out-dir", out],
            capture_output=True, text=True, env=env)
        self.assertEqual(cp.returncode, 0, cp.stdout + cp.stderr)
        self.assertIn("AB2bW2 CHECK: OK", cp.stdout)
        self.assertIn("AB2bW2 GUARD: PASS", cp.stdout)
        self.assertIn("errors=0", cp.stdout)
        self.assertIn("waived=11", cp.stdout)
        self.assertIn("--no-waiver negative=11 FAIL", cp.stdout)
        # A tampered expected.bin makes --check fail.
        with open(os.path.join(out, PROBE_W2_EXPECTED_NAME), "r+b") as fh:
            b = fh.read()
            fh.seek(0)
            fh.write(b[:-1] + bytes([b[-1] ^ 1]))
        cp = subprocess.run(
            [sys.executable, script, "--check", "--out-dir", out],
            capture_output=True, text=True, env=env)
        self.assertNotEqual(cp.returncode, 0)
        self.assertIn("AB2bW2 CHECK: FAIL", cp.stdout)
        # No --skip-guard bypass option exists in this tool.
        cp = subprocess.run(
            [sys.executable, script, "--skip-guard"],
            capture_output=True, text=True, env=env)
        self.assertNotEqual(cp.returncode, 0)


class TestProbeW2GuardContract(_TmpCase):
    def _write_artifacts(self, root: str, elfb: bytes, plan: str) -> str:
        os.makedirs(root, exist_ok=True)
        with open(os.path.join(root, PROBE_W2_ELF_NAME), "wb") as fh:
            fh.write(elfb)
        path = os.path.join(root, "plan.xkg")
        with open(path, "w") as fh:
            fh.write(plan)
        return path

    def _exact_plan(self) -> str:
        return PW.gen_probe_w2_plan(PROBE_W2_ELF_NAME)

    def test_registration_state(self) -> None:
        self.assertEqual(G.AB2B_W2_CONTRACT, "tma_probe_ab2b_w2_f32")
        self.assertEqual(G.AB2B_W2_PLAN_CONTRACT,
                         "tma_probe_ab2b_w2_f32_plan")
        self.assertEqual(G.AB2B_W2_PLAN_SHA256, PROBE_W2_PLAN_SHA)
        self.assertEqual(G.AB2B_W2_ELF_SHA256, PROBE_W2_ELF_SHA)
        self.assertEqual(G.AB2B_W2_ELF_TOKEN, PROBE_W2_ELF_NAME)
        self.assertEqual(G.AB2B_W2_KERNEL, PROBE_W2_KERNEL)
        self.assertEqual(G.AB2B_W2_DISPATCH, 2)
        self.assertEqual(G.AB2B_W2_WORDS, 128)
        self.assertEqual(G.AB2B_W2_K, 1)
        self.assertEqual(G.AB2B_W2_B_BOX_ROWS, 8)
        self.assertEqual(G.AB2B_W2_B_TENSOR_ROWS, 8)
        self.assertEqual(G.AB2B_W2_B_BOX_BYTES, 0x4000)
        self.assertEqual(G.AB2B_W2_B_WINDOW_START, 0x8000)
        self.assertEqual(G.AB2B_W2_B_WINDOW_END, 0xC000)
        self.assertEqual(G.AB2B_W2_C_WINDOW_START, 0x4000)
        self.assertEqual(G.AB2B_W2_C_WINDOW_END, 0x4800)
        self.assertEqual(G.AB2B_W2_A_WINDOW_START, 0x0000)
        self.assertEqual(G.AB2B_W2_A_WINDOW_END, 0x0800)
        self.assertEqual(G.AB2B_W2_A_C_ROWS, 8)
        self.assertEqual(G.AB2B_W2_SHARED, 0x20000)
        self.assertEqual(G.AB2B_W2_BODY_START, 55)
        self.assertEqual(G.AB2B_W2_BODY_WORDS, 16)
        self.assertEqual(G.AB2B_W2_SUFFIX_START, 71)
        self.assertEqual(G.AB2B_W2_PAD_START, 115)
        self.assertEqual(G.AB2B_W2_DESC_SLOTS, (0, 2, 4))
        self.assertEqual(G.AB2B_W2_U32_SLOTS, (6, 7, 8))
        self.assertEqual(G.AB2B_W2_ARG_HALFWORDS,
                         (0x0300, 0x0302, 0x0304,
                          0x0206, 0x0207, 0x0208))
        self.assertEqual(G.AB2B_W2_D44_POSITIONS, (12, 75))
        self.assertEqual(G.AB2B_W2_D4C_POSITIONS, (54, 71))
        self.assertEqual(G.AB2B_W2_A00_POSITIONS, (59, 62))
        self.assertEqual(G.AB2B_W2_A20_POSITIONS, (68,))
        self.assertEqual(G.AB2B_W2_D60_COUNT, 9)
        self.assertEqual(G.AB2B_W2_D60_POSITIONS,
                         (19, 39, 51, 52, 53, 63, 69, 70, 82))
        self.assertEqual(G.AB2B_W2_T9_POSITIONS, (59,))
        self.assertEqual(G.AB2B_W2_T2_POSITIONS, (62,))
        self.assertEqual(G.AB2B_W2_ARGS, (
            "arg=tma:a:3:0:512,1,1:512,8,1,1:512,1,1,1",
            "arg=tma:b:3:1:512,8,1:512,8,1,1:512,8,1,1",
            "arg=tma:c:3:2:512,1,1:512,8,1,1:512,1,1,1",
            "arg=u32:0", "arg=u32:0", "arg=u32:0"))
        self.assertEqual(G.AB2B_W2_LAUNCH,
                         "block=512 dispatch=2 traversal=0 shared=0x20000")
        self.assertNotIn(PROBE_W2_PLAN_SHA, G.BASELINE_PLAN_SHA256)
        self.assertNotIn(PROBE_W2_PLAN_SHA, G.DEVICE_FAILED_PLAN_SHA256)
        self.assertNotIn(PROBE_W2_PLAN_SHA, G.WITHDRAWN_PLAN_SHA256)
        self.assertNotIn(PROBE_W2_ELF_SHA, G.DEVICE_FAILED_ELF_SHA256)
        self.assertEqual(G.TEMPLATE_ELF_CONTRACTS[PROBE_W2_ELF_SHA],
                         "tma_probe_ab2b_w2_f32")
        self.assertEqual(G.TEMPLATE_ELF_CONTRACTS.get(G.AB2A_ELF_SHA256),
                         G.AB2A_CONTRACT)
        self.assertEqual(
            G.TEMPLATE_ELF_CONTRACTS.get(PB8.AB2B_ELF_SHA256),
            "tma_probe_ab2b_b8_f32")
        self.assertIn(G.AB2B_W2_CONTRACT, G.TEMPLATE_CONTRACTS)
        self.assertTrue(
            G.TEMPLATE_CONTRACTS[G.AB2B_W2_CONTRACT]["status"].startswith(
                "offline-structural policy, exact SHA binding only"))
        # The reviewed waiver entry exists only for the exact new ELF.
        self.assertIn(PROBE_W2_ELF_SHA, G.REVIEWED_P1_ELF_SHA256)
        self.assertIn(PROBE_W2_ELF_SHA, G.BASELINE_ELF_SHA256)
        self.assertNotIn(PROBE_W2_ELF_SHA,
                         (G.AB2A_ELF_SHA256, PB8.AB2B_ELF_SHA256))
        for code in ("PLAN_AB2B_W2_SHA", "PLAN_AB2B_W2_ELF_SHA",
                     "PLAN_AB2B_W2_ARGS", "PLAN_AB2B_W2_TMA",
                     "PLAN_AB2B_W2_U32", "PLAN_AB2B_W2_BUFFER",
                     "PLAN_AB2B_W2_LAUNCH", "PLAN_AB2B_W2_LAYOUT"):
            self.assertIn(code, G.NONWAIVABLE_CODES)
            self.assertFalse(G._is_waivable_code(code))
        for code in ("PLAN_GEMM_AB2A_SHA", "PLAN_TMA_PROBE_A_SHA",
                     "PLAN_AB2B_B8_SHA"):
            self.assertIn(code, G.NONWAIVABLE_CODES)

    def test_exact_plan_pass_strict_waived_11(self) -> None:
        elfb = PW.build_probe_w2_elf()[0]
        root = os.path.join(self.tmp, "exact")
        path = self._write_artifacts(root, elfb, self._exact_plan())
        self.assertEqual(G._sha256_file(path), PROBE_W2_PLAN_SHA)
        r = G.validate_plan(path, strict=True, waiver=True, elf_root=root)
        self.assertTrue(r.ok, r.text())
        self.assertEqual(r.errors, [])
        self.assertFalse(any(f.code.startswith("PLAN_AB2B_W2_")
                             for f in r.findings), r.text())
        self.assertEqual(r.waived_count, 11)
        self.assertEqual(
            sorted((code, ent["count"])
                   for code, ent in r.waivers.items()
                   if code in ("ISA_CTRL_UNVERIFIED",
                               "ISA_SYNC_UNVERIFIED")),
            [("ISA_CTRL_UNVERIFIED", 2), ("ISA_SYNC_UNVERIFIED", 9)])
        r = G.validate_plan(path, strict=True, waiver=False, elf_root=root)
        self.assertFalse(r.ok, r.text())
        self.assertEqual(sum(f.count for f in r.errors), 11)
        self.assertEqual(r.waived_count, 0)
        self.assertFalse(any(f.code.startswith("PLAN_AB2B_W2_")
                             for f in r.findings), r.text())

    def test_plan_mutations_fail_closed(self) -> None:
        elfb = PW.build_probe_w2_elf()[0]
        base = self._exact_plan()
        b_ok = "arg=tma:b:3:1:512,8,1:512,8,1,1:512,8,1,1"
        a_ok = "arg=tma:a:3:0:512,1,1:512,8,1,1:512,1,1,1"
        c_ok = "arg=tma:c:3:2:512,1,1:512,8,1,1:512,1,1,1"
        launch_ok = "block=512 dispatch=2 traversal=0 shared=0x20000"
        cases = [
            ("b_p1_rows_1", "PLAN_AB2B_W2_TMA", base.replace(
                b_ok, "arg=tma:b:3:1:512,1,1:512,8,1,1:512,8,1,1")),
            ("b_p2_rows_1", "PLAN_AB2B_W2_TMA", base.replace(
                b_ok, "arg=tma:b:3:1:512,8,1:512,1,1,1:512,8,1,1")),
            ("b_p3_rows_1", "PLAN_AB2B_W2_TMA", base.replace(
                b_ok, "arg=tma:b:3:1:512,8,1:512,8,1,1:512,1,1,1")),
            ("b_p3_rows_4", "PLAN_AB2B_W2_TMA", base.replace(
                b_ok, "arg=tma:b:3:1:512,8,1:512,8,1,1:512,4,1,1")),
            ("b_width_256", "PLAN_AB2B_W2_TMA", base.replace(
                b_ok, "arg=tma:b:3:1:256,8,1:256,8,1,1:256,8,1,1")),
            ("b_gid_2", "PLAN_AB2B_W2_TMA", base.replace(
                b_ok, "arg=tma:b:3:2:512,8,1:512,8,1,1:512,8,1,1")),
            ("b_fmt_2", "PLAN_AB2B_W2_TMA", base.replace(
                b_ok, "arg=tma:b:2:1:512,8,1:512,8,1,1:512,8,1,1")),
            ("swap_a_b_args", "PLAN_AB2B_W2_TMA", base.replace(
                a_ok, "@@").replace(b_ok, a_ok).replace("@@", b_ok).replace(
                "arg=tma:a:3:0:", "arg=tma:a:3:1:")),
            ("a_box_rows_8", "PLAN_AB2B_W2_TMA", base.replace(
                a_ok, "arg=tma:a:3:0:512,8,1:512,8,1,1:512,1,1,1")),
            ("a_tensor_rows_4", "PLAN_AB2B_W2_TMA", base.replace(
                a_ok, "arg=tma:a:3:0:512,1,1:512,4,1,1:512,1,1,1")),
            ("c_box_rows_2", "PLAN_AB2B_W2_TMA", base.replace(
                c_ok, "arg=tma:c:3:2:512,2,1:512,8,1,1:512,1,1,1")),
            ("c_tensor_rows_4", "PLAN_AB2B_W2_TMA", base.replace(
                c_ok, "arg=tma:c:3:2:512,1,1:512,4,1,1:512,1,1,1")),
            ("dispatch_1", "PLAN_AB2B_W2_LAUNCH", base.replace(
                launch_ok, "block=512 dispatch=1 traversal=0 shared=0x20000")),
            ("dispatch_8", "PLAN_AB2B_W2_LAUNCH", base.replace(
                launch_ok, "block=512 dispatch=8 traversal=0 shared=0x20000")),
            ("block_256", "PLAN_AB2B_W2_LAUNCH", base.replace(
                launch_ok, "block=256 dispatch=2 traversal=0 shared=0x20000")),
            ("shared_0x10000", "PLAN_AB2B_W2_LAUNCH", base.replace(
                launch_ok, "block=512 dispatch=2 traversal=0 shared=0x10000")),
            ("traversal_1", "PLAN_AB2B_W2_LAUNCH", base.replace(
                launch_ok, "block=512 dispatch=2 traversal=1 shared=0x20000")),
            ("u32_value_1", "PLAN_AB2B_W2_U32", base.replace(
                "arg=u32:0 arg=u32:0", "arg=u32:1 arg=u32:0")),
            ("u32_to_u64", "PLAN_AB2B_W2_U32", base.replace(
                "arg=u32:0", "arg=u64:0", 1)),
            ("missing_u32", "PLAN_AB2B_W2_U32", base.replace(
                " arg=u32:0", "", 1)),
            ("extra_arg", "PLAN_AB2B_W2_ARGS", base.replace(
                launch_ok, "arg=u32:0 " + launch_ok)),
            ("ab_small", "PLAN_AB2B_W2_BUFFER", base.replace(
                "buf ab 32768 zero", "buf ab 16384 zero")),
            ("b_subbuf_small", "PLAN_AB2B_W2_BUFFER", base.replace(
                "subbuf b ab 16384 16384", "subbuf b ab 16384 8192")),
            ("c_small", "PLAN_AB2B_W2_BUFFER", base.replace(
                "buf c 16384 zero", "buf c 8192 zero")),
            ("a_subbuf_offset", "PLAN_AB2B_W2_LAYOUT", base.replace(
                "subbuf a ab 0 16384", "subbuf a ab 1 16384")),
            ("extra_buffer", "PLAN_AB2B_W2_LAYOUT", base.replace(
                "node n0 ", "buf d 16 zero\nnode n0 ")),
            ("node_id", "PLAN_AB2B_W2_LAYOUT", base.replace(
                "node n0 ", "node n1 ")),
            ("wrong_elf_token", "PLAN_ELF_UNRESOLVED", base.replace(
                PROBE_W2_ELF_NAME, "other_" + PROBE_W2_ELF_NAME)),
            ("wrong_kernel", "PLAN_ELF_UNRESOLVED", base.replace(
                PROBE_W2_KERNEL, "DemoAddKernel")),
            ("extra_comment", "PLAN_AB2B_W2_SHA", base + "# comment\n"),
            ("edited_comment", "PLAN_AB2B_W2_SHA", base.replace(
                "device_verified=false", "device_verified=true")),
        ]
        for label, expect, plan in cases:
            root = os.path.join(self.tmp, label)
            path = self._write_artifacts(root, elfb, plan)
            self.assertNotEqual(hashlib.sha256(plan.encode()).hexdigest(),
                                PROBE_W2_PLAN_SHA, label)
            r = G.validate_plan(path, strict=True, waiver=True,
                                elf_root=root)
            self.assertFalse(r.ok, "%s passed\n%s" % (label, r.text()))
            self.assertTrue(r.has_code(expect, "ERROR", waived=False),
                            "%s missing %s\n%s" % (label, expect, r.text()))
            self.assertTrue(
                r.has_code("PLAN_AB2B_W2_SHA", "ERROR", waived=False),
                "%s missing plan SHA hard error\n%s" % (label, r.text()))
        # Comment-only edit: SHA hard error, no structural error.
        root = os.path.join(self.tmp, "comment_only")
        path = self._write_artifacts(root, elfb, base + "# benign note\n")
        r = G.validate_plan(path, strict=True, waiver=True, elf_root=root)
        self.assertFalse(r.ok)
        self.assertTrue(r.has_code("PLAN_AB2B_W2_SHA", "ERROR",
                                   waived=False))
        self.assertFalse(any(
            f.code in ("PLAN_AB2B_W2_TMA", "PLAN_AB2B_W2_LAUNCH",
                       "PLAN_AB2B_W2_LAYOUT", "PLAN_AB2B_W2_BUFFER")
            for f in r.findings), r.text())

    def test_elf_substitution_and_word_mutations(self) -> None:
        elfb = PW.build_probe_w2_elf()[0]
        plan = self._exact_plan()
        nop = PW.W2_W_NOP
        words = PW.build_probe_w2_words()
        alt = AB2.AB2_W_ADD
        for idx, label in ((34, "f00_a"), (49, "f00_b"), (98, "f10_c"),
                           (48, "win_b"), (97, "win_c"), (12, "d44_12"),
                           (75, "d44_75"), (54, "marker54"),
                           (71, "marker71"), (59, "t9"), (62, "t2"),
                           (64, "mul"), (65, "add"), (68, "a20"),
                           (100, "exit"), (115, "pad")):
            mut = _mutate_word(
                elfb, idx, nop if words[idx] != nop else alt)
            root = os.path.join(self.tmp, "elf_" + label)
            path = self._write_artifacts(root, mut, plan)
            # Plan bytes are unchanged, so plan SHA matches; the ELF SHA
            # must be caught by the W2 plan-node hard check.
            self.assertEqual(hashlib.sha256(plan.encode()).hexdigest(),
                             PROBE_W2_PLAN_SHA)
            r = G.validate_plan(path, strict=True, waiver=True,
                                elf_root=root)
            self.assertFalse(r.ok, "mutated ELF %s passed" % label)
            self.assertTrue(
                r.has_code("PLAN_AB2B_W2_ELF_SHA", "ERROR", waived=False),
                "%s missing PLAN_AB2B_W2_ELF_SHA\n%s"
                % (label, r.text()))
        # Missing ELF at all.
        root = os.path.join(self.tmp, "empty_root")
        os.makedirs(root, exist_ok=True)
        path = os.path.join(root, "plan.xkg")
        with open(path, "w") as fh:
            fh.write(plan)
        r = G.validate_plan(path, strict=True, waiver=True, elf_root=root)
        self.assertFalse(r.ok)
        self.assertTrue(r.has_code("PLAN_AB2B_W2_ELF_SHA", "ERROR")
                        or r.has_code("PLAN_ELF_UNRESOLVED", "ERROR"),
                        r.text())

    def test_arg_slots_and_modes_checked_in_template_contract(self) -> None:
        words = tuple(PW.build_probe_w2_words())
        good = {"abi": G.AB2A_ABI, "info": G.AB2A_INFO,
                "arg": G.AB2A_ARG}
        r = G.Report("slots", "elf")
        G._tp_check_gemm_ab2b_w2(G.AB2B_W2_KERNEL, words, good, r)
        self.assertFalse(r.has_code("TEMPLATE_META", "ERROR"), r.text())
        # Swap the B descriptor slot 2 -> 4 and the first u32 slot 6 -> 1:
        # the exact-word tuple still passes, only the .k_arg slot contract
        # (TMA 0/2/4 + u32 6/7/8) can catch it.
        for label, idx, half in (("desc_slot", 1, 0x0304),
                                 ("u32_slot", 3, 0x0201)):
            bad_arg = bytearray(G.AB2A_ARG)
            bad_arg[2 * idx:2 * idx + 2] = half.to_bytes(2, "little")
            bad = {"abi": G.AB2A_ABI, "info": G.AB2A_INFO,
                   "arg": bytes(bad_arg)}
            rb = G.Report("slots_" + label, "elf")
            G._tp_check_gemm_ab2b_w2(G.AB2B_W2_KERNEL, words, bad, rb)
            self.assertTrue(rb.has_code("TEMPLATE_META", "ERROR"),
                            label + "\n" + rb.text())

    def test_old_contracts_unchanged(self) -> None:
        # AB2a contract: still the old plan and old waived=11 count.
        ab2_elfb, _ = AB2.build_ab2_elf()
        root = os.path.join(self.tmp, "ab2")
        os.makedirs(root, exist_ok=True)
        ab2_name = "probe_ProbeGemmAb2aM8K1N512F32_7cca64e1d8.elf"
        with open(os.path.join(root, ab2_name), "wb") as fh:
            fh.write(ab2_elfb)
        ab2_plan = AB2.gen_ab2_plan(ab2_name)
        path = os.path.join(root, "plan.xkg")
        with open(path, "w") as fh:
            fh.write(ab2_plan)
        r = G.validate_plan(path, strict=True, waiver=True, elf_root=root)
        self.assertTrue(r.ok, r.text())
        self.assertEqual(r.errors, [])
        self.assertEqual(r.waived_count, 11)
        self.assertFalse(any(f.code.startswith(("PLAN_AB2B_B8_",
                                                "PLAN_AB2B_W2_"))
                             for f in r.findings), r.text())
        mut = ab2_plan.replace(
            "block=512 dispatch=8 traversal=0 shared=0x20000",
            "block=512 dispatch=1 traversal=0 shared=0x20000")
        path2 = os.path.join(root, "mut.xkg")
        with open(path2, "w") as fh:
            fh.write(mut)
        r = G.validate_plan(path2, strict=True, waiver=True, elf_root=root)
        self.assertFalse(r.ok)
        self.assertTrue(r.has_code("PLAN_GEMM_AB2A_SHA", "ERROR",
                                   waived=False), r.text())
        self.assertTrue(r.has_code("PLAN_GEMM_AB2A_LAUNCH", "ERROR",
                                   waived=False), r.text())
        self.assertFalse(any(f.code.startswith(("PLAN_AB2B_B8_",
                                                "PLAN_AB2B_W2_"))
                             for f in r.findings), r.text())
        # Probe-A contract: still registered on the same AB2a ELF, waived=11.
        root_a = os.path.join(self.tmp, "probe_a")
        os.makedirs(root_a, exist_ok=True)
        with open(os.path.join(root_a, PA.PROBE_A_ELF_NAME), "wb") as fh:
            fh.write(ab2_elfb)
        pa_plan = PA.gen_probe_a_plan(PA.PROBE_A_ELF_NAME)
        path_a = os.path.join(root_a, "plan.xkg")
        with open(path_a, "w") as fh:
            fh.write(pa_plan)
        r = G.validate_plan(path_a, strict=True, waiver=True,
                            elf_root=root_a)
        self.assertTrue(r.ok, r.text())
        self.assertEqual(r.waived_count, 11)
        self.assertFalse(any(f.code.startswith(("PLAN_AB2B_B8_",
                                                "PLAN_AB2B_W2_"))
                             for f in r.findings), r.text())
        # AB2b-B8 contract: still registered with its old SHA and waived=18.
        b8_elfb, _ = PB8.build_probe_ab2b_elf()
        root_b8 = os.path.join(self.tmp, "b8")
        os.makedirs(root_b8, exist_ok=True)
        b8_name = PB8.elf_name_for_sha(PB8.AB2B_ELF_SHA256)
        with open(os.path.join(root_b8, b8_name), "wb") as fh:
            fh.write(b8_elfb)
        b8_plan = PB8.gen_probe_ab2b_plan(b8_name)
        path_b8 = os.path.join(root_b8, "plan.xkg")
        with open(path_b8, "w") as fh:
            fh.write(b8_plan)
        self.assertEqual(hashlib.sha256(b8_plan.encode()).hexdigest(),
                         PB8.AB2B_PLAN_SHA256)
        r = G.validate_plan(path_b8, strict=True, waiver=True,
                            elf_root=root_b8)
        self.assertTrue(r.ok, r.text())
        self.assertEqual(r.errors, [])
        self.assertEqual(r.waived_count, 18)
        self.assertFalse(any(f.code.startswith(("PLAN_AB2B_B8_",
                                                "PLAN_AB2B_W2_"))
                             for f in r.findings), r.text())
        r = G.validate_plan(path_b8, strict=True, waiver=False,
                            elf_root=root_b8)
        self.assertFalse(r.ok, r.text())
        self.assertFalse(any(f.code.startswith("PLAN_AB2B_W2_")
                             for f in r.findings), r.text())


class TestProbeW2RunnerPreflight(_TmpCase):
    def test_runner_check_and_dry_run_no_adb(self) -> None:
        import xmnpu_p2_tma_probe_w2_run as PR
        out = os.path.join(self.tmp, "art")
        env = dict(os.environ)
        env.setdefault("TMPDIR", self.tmp)
        script = os.path.join(HERE, "xmnpu_p2_tma_probe_w2.py")
        cp = subprocess.run(
            [sys.executable, script, "--emit", "--out-dir", out],
            capture_output=True, text=True, env=env)
        self.assertEqual(cp.returncode, 0, cp.stdout + cp.stderr)
        runner = os.path.join(HERE, "xmnpu_p2_tma_probe_w2_run.py")
        cp = subprocess.run(
            [sys.executable, runner, "--check", "--art-dir", out],
            capture_output=True, text=True, env=env)
        self.assertEqual(cp.returncode, 0, cp.stdout + cp.stderr)
        self.assertIn("TMA PROBE-AB2b-W2 RUN PRECHECK: PASS", cp.stdout)
        cp = subprocess.run(
            [sys.executable, runner, "--dry-run", "--art-dir", out,
             "--evidence-parent", os.path.join(self.tmp, "ev")],
            capture_output=True, text=True, env=env)
        self.assertEqual(cp.returncode, 0, cp.stdout + cp.stderr)
        self.assertIn("AB2b-W2 DRY-RUN (NO ADB COMMAND IS EXECUTED)",
                      cp.stdout)
        self.assertIn("out[0:4096]", cp.stdout)
        # --run without --confirm-window is refused before any adb call.
        cp = subprocess.run(
            [sys.executable, runner, "--run", "--art-dir", out],
            capture_output=True, text=True, env=env)
        self.assertNotEqual(cp.returncode, 0)
        self.assertIn("--run requires --confirm-window", cp.stderr)
        # Diagnostic matrix on synthetic outputs.
        art = os.path.join(self.tmp, "artifact_for_diag")
        meta = PW.emit_probe_w2(art)
        with open(os.path.join(art, PROBE_W2_EXPECTED_NAME), "rb") as fh:
            expected = fh.read()
        with open(os.path.join(art, PROBE_W2_INPUT_NAME), "rb") as fh:
            xb = fh.read()
        one = b"\x00" * 2048
        d = PR._diagnose_row1(one + expected[2048:] + b"\x00" * 12288,
                              expected, art)
        self.assertEqual(d["classification"], "expected_no_offset")
        canary7 = PW.simulate_probe_w2_canary_row(xb, 7).astype(
            "<f4").tobytes()
        d = PR._diagnose_row1(one + canary7 + b"\x00" * 12288,
                              expected, art)
        self.assertEqual(d["classification"], "canary_b7_offset_clamp")
        d = PR._diagnose_row1(one + b"\x00" * 2048 + b"\x00" * 12288,
                              expected, art)
        self.assertEqual(d["classification"], "zero")
        nan = np.full(512, np.nan, dtype="<f4").tobytes()
        d = PR._diagnose_row1(one + nan + b"\x00" * 12288,
                              expected, art)
        self.assertEqual(d["classification"], "nan")
        d = PR._diagnose_row1(b"\x00" * 10, expected, art)
        self.assertEqual(d["classification"], "short-output")
        self.assertEqual(meta["result_matrix"][0]["observation"],
                         "row0 = 2*B0 and row1 = 3*B0, no anomaly")


if __name__ == "__main__":
    unittest.main(verbosity=2)
