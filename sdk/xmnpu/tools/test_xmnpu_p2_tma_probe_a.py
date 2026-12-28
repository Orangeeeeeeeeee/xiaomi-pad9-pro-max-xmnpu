#!/usr/bin/env python3
"""Tests for P2-TMA-Probe-A candidate A (B box rows=2, exact AB2a ELF).

Self-contained: every artifact used here is generated with the fixed seed
into a temporary directory (no device, no main-repo artifacts, no big
fixtures).  The independent CPU reference below does not call the
generator's oracle; it recomputes f32 multiply/add with struct/numpy.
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
import xmnpu_p2_tma_probe_a as P  # noqa: E402

PROBE_A_ELF_SHA = (
    "7cca64e1d8b31eedfc6fdec9320315866d7d905ffd7709cbc85ccb433ef4f395")
PROBE_A_PLAN_SHA = (
    "7b4dcc324e657aa61a760b04afe61375c4d9b7c3e5f77ba6b0ce3c481fbe5c53")
PROBE_A_ELF_NAME = "probe_ProbeGemmAb2aM8K1N512F32_7cca64e1d8.elf"


def _f32_bytes(vals) -> bytes:
    return struct.pack("<%df" % len(vals), *vals)


def _mutate_word(elfb: bytes, index: int, word: int) -> bytes:
    elf = XELF.MidaElf.parse(elfb)
    text = bytearray(elf.kernels[0].text)
    struct.pack_into("<Q", text, index * 8, word)
    elf.kernels[0].text = bytes(text)
    return elf.build()


class _TmpCase(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.mkdtemp(prefix="xmnpu_tma_probe_a_test_")

    def tearDown(self) -> None:
        import shutil
        shutil.rmtree(self.tmp, ignore_errors=True)

    def write(self, name: str, data, binary: bool = True) -> str:
        path = os.path.join(self.tmp, name)
        mode = "wb" if binary else "w"
        with open(path, mode) as fh:
            fh.write(data)
        return path


class TestProbeAGeometryAndPlan(_TmpCase):
    def test_geometry_constants(self) -> None:
        self.assertEqual(P.check_probe_a_geometry(), [])
        self.assertEqual(P.PROBE_A_WIDTH, 512)
        self.assertEqual(P.PROBE_A_B_BOX_ROWS, 2)
        self.assertEqual(P.PROBE_A_B_TENSOR_ROWS, 2)
        self.assertEqual(P.PROBE_A_B_BOX_BYTES, 0x1000)
        self.assertEqual(P.PROBE_A_B_WINDOW_START, 0x2000)
        self.assertEqual(P.PROBE_A_B_WINDOW_END, 0x3000)
        self.assertLess(P.PROBE_A_B_WINDOW_END, P.PROBE_A_C_WINDOW_START)
        self.assertEqual(P.PROBE_A_C_WINDOW_START, 0x4000)
        self.assertEqual(P.PROBE_A_A_BOX_ROWS, 1)
        self.assertEqual(P.PROBE_A_C_BOX_ROWS, 1)
        self.assertEqual(P.PROBE_A_A_TENSOR_ROWS, 8)
        self.assertEqual(P.PROBE_A_C_TENSOR_ROWS, 8)
        self.assertEqual(P.PROBE_A_DISPATCH, 1)
        self.assertEqual(P.PROBE_A_BLOCK, 512)
        self.assertEqual(P.PROBE_A_SHARED, 0x20000)
        self.assertEqual(P.PROBE_A_INPUT_BYTES, 32768)
        self.assertEqual(P.PROBE_A_EXPECTED_BYTES, 2048)
        self.assertEqual(P.PROBE_A_COMPARE_BYTES, 2048)
        self.assertEqual(P.PROBE_A_ELF_NAME, PROBE_A_ELF_NAME)
        self.assertEqual(P.PROBE_A_ELF_SHA256, PROBE_A_ELF_SHA)
        self.assertEqual(P.PROBE_A_PLAN_SHA256, PROBE_A_PLAN_SHA)
        # 512 * 2 * 4 = 0x1000, and 0x2000 + 0x1000 = 0x3000 < 0x4000.
        rows, cols = 512, 2
        self.assertEqual(rows * cols * 4, 0x1000)
        self.assertLess(0x2000 + 0x1000, 0x4000)

    def test_plan_exact_fields(self) -> None:
        plan = P.gen_probe_a_plan()
        self.assertEqual(P.check_probe_a_plan(plan), [])
        self.assertEqual(hashlib.sha256(plan.encode()).hexdigest(),
                         PROBE_A_PLAN_SHA)
        semantic = [l for l in plan.splitlines()
                    if l.strip() and not l.lstrip().startswith("#")]
        self.assertEqual(len(semantic), 5)
        self.assertEqual(semantic[0], "buf ab 32768 zero")
        self.assertEqual(semantic[1], "subbuf a ab 0 16384")
        self.assertEqual(semantic[2], "subbuf b ab 16384 16384")
        self.assertEqual(semantic[3], "buf c 16384 zero")
        node = semantic[4]
        self.assertTrue(node.startswith(
            "node n0 %s ProbeGemmAb2aM8K1N512F32 " % PROBE_A_ELF_NAME), node)
        self.assertIn(
            "arg=tma:a:3:0:512,1,1:512,8,1,1:512,1,1,1", node)
        self.assertIn(
            "arg=tma:b:3:1:512,2,1:512,2,1,1:512,2,1,1", node)
        self.assertIn(
            "arg=tma:c:3:2:512,1,1:512,8,1,1:512,1,1,1", node)
        self.assertIn("arg=u32:0 arg=u32:0 arg=u32:0", node)
        self.assertTrue(node.endswith(
            "block=512 dispatch=1 traversal=0 shared=0x20000"), node)
        self.assertNotIn("arg=u64:", node)
        # B TMA p1/p2/p3 rows are all 2; A/C stay box 1, tensor rows 8.
        b = P._parse_tma_geometry("512,2,1:512,2,1,1:512,2,1,1")
        self.assertEqual(b["p1"], [512, 2, 1])
        self.assertEqual(b["p2"], [512, 2, 1, 1])
        self.assertEqual(b["p3"], [512, 2, 1, 1])
        a = P._parse_tma_geometry("512,1,1:512,8,1,1:512,1,1,1")
        self.assertEqual(a["p1"], [512, 1, 1])
        self.assertEqual(a["p2"], [512, 8, 1, 1])
        self.assertEqual(a["p3"], [512, 1, 1, 1])

    def test_plan_negative_mutations(self) -> None:
        base = P.gen_probe_a_plan()
        b_ok = "arg=tma:b:3:1:512,2,1:512,2,1,1:512,2,1,1"
        a_ok = "arg=tma:a:3:0:512,1,1:512,8,1,1:512,1,1,1"
        c_ok = "arg=tma:c:3:2:512,1,1:512,8,1,1:512,1,1,1"
        launch_ok = "block=512 dispatch=1 traversal=0 shared=0x20000"
        cases = {
            "b_p1_rows_1": base.replace(
                b_ok, "arg=tma:b:3:1:512,1,1:512,2,1,1:512,2,1,1"),
            "b_p2_rows_1": base.replace(
                b_ok, "arg=tma:b:3:1:512,2,1:512,1,1,1:512,2,1,1"),
            "b_p2_rows_8": base.replace(
                b_ok, "arg=tma:b:3:1:512,2,1:512,8,1,1:512,2,1,1"),
            "b_p3_rows_1": base.replace(
                b_ok, "arg=tma:b:3:1:512,2,1:512,2,1,1:512,1,1,1"),
            "b_p3_rows_8": base.replace(
                b_ok, "arg=tma:b:3:1:512,2,1:512,2,1,1:512,8,1,1"),
            "b_width_256": base.replace(
                b_ok, "arg=tma:b:3:1:256,2,1:256,2,1,1:256,2,1,1"),
            "b_gid_2": base.replace(
                b_ok, "arg=tma:b:3:2:512,2,1:512,2,1,1:512,2,1,1"),
            "b_fmt_2": base.replace(
                b_ok, "arg=tma:b:2:1:512,2,1:512,2,1,1:512,2,1,1"),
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
            "dispatch_8": base.replace(
                launch_ok, "block=512 dispatch=8 traversal=0 shared=0x20000"),
            "dispatch_2": base.replace(
                launch_ok, "block=512 dispatch=2 traversal=0 shared=0x20000"),
            "block_256": base.replace(
                launch_ok, "block=256 dispatch=1 traversal=0 shared=0x20000"),
            "shared_0x10000": base.replace(
                launch_ok,
                "block=512 dispatch=1 traversal=0 shared=0x10000"),
            "traversal_1": base.replace(
                launch_ok, "block=512 dispatch=1 traversal=1 shared=0x20000"),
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
                PROBE_A_ELF_NAME, "other_" + PROBE_A_ELF_NAME),
            "wrong_kernel": base.replace(
                "ProbeGemmAb2aM8K1N512F32", "DemoAddKernel"),
            "extra_comment": base + "# benign comment\n",
            "edited_comment": base.replace(
                "device_verified=false", "device_verified=true"),
        }
        for label, mutated in cases.items():
            self.assertNotEqual(mutated, base, label)
            self.assertTrue(P.check_probe_a_plan(mutated),
                            "%s unexpectedly passed check_probe_a_plan"
                            % label)
        self.assertTrue(P.check_probe_a_plan(base[:-1]))
        self.assertTrue(P.check_probe_a_plan(base.replace("\n", "\r\n")))


class TestProbeAInputOracle(_TmpCase):
    def test_input_layout_and_determinism(self) -> None:
        x1 = P.make_probe_a_input()
        x2 = P.make_probe_a_input()
        self.assertEqual(x1, x2)
        self.assertEqual(len(x1), 32768)
        ab2 = AB2.make_ab2_input()
        self.assertEqual(x1[:16384], ab2[:16384], "A region must reuse AB2a")
        b0 = x1[16384:18432]
        self.assertEqual(b0, ab2[16384:18432], "B row0 must reuse AB2a B row0")
        # B row1 = -2.0 * row0 (f32); rows 2..7 are +0.
        b0f = np.frombuffer(b0, dtype="<f4")
        want1 = (np.float32(-2.0) * b0f).astype("<f4").tobytes()
        self.assertEqual(x1[18432:20480], want1)
        self.assertEqual(x1[20480:], bytes(32768 - 20480))
        # A: byte-identical to AB2a (row0 lane0=1.0, rest of row0 +0.0;
        # other A rows keep AB2a's edge values but are not loaded/used).
        a = np.frombuffer(x1[:16384], dtype="<f4")
        self.assertEqual(float(a[0]), 1.0)
        self.assertTrue(np.all(a[1:512] == 0.0))
        self.assertFalse(np.any(np.signbit(a[1:512])))
        self.assertEqual(x1[:16384], ab2[:16384])

    def test_independent_cpu_reference(self) -> None:
        xb = P.make_probe_a_input()
        # Independent scalar reference: rn(+0.0f + rn(A[0,0] * B[0,i])).
        a00 = struct.unpack_from("<f", xb, 0)[0]
        self.assertEqual(a00, 1.0)
        ref = bytearray()
        for i in range(512):
            b = struct.unpack_from("<f", xb, 16384 + 4 * i)[0]
            prod = struct.unpack("<f", struct.pack("<f", a00 * b))[0]
            out = struct.unpack("<f", struct.pack("<f", 0.0 + prod))[0]
            ref += struct.pack("<f", out)
        got = P.simulate_probe_a(xb).astype("<f4").tobytes()
        self.assertEqual(got, bytes(ref))
        expected = P.build_probe_a_variant()[2]
        self.assertEqual(expected, bytes(ref))
        exp = np.frombuffer(expected, dtype="<f4")
        raw0 = xb[16384:18432]
        lanes = {}
        for val in (2.0, -0.0, 1e20, 1e-20, 1e-10, -1e-10):
            pos = raw0.find(struct.pack("<f", val))
            self.assertGreaterEqual(pos, 0, "edge lane %r missing" % val)
            self.assertEqual(pos % 4, 0)
            lanes[val] = pos // 4
        # Multiply semantics (not stock DemoAdd A+B): lane with B=2 -> 2,
        # lane with B=-0.0 -> +0.0, lane 511 (1e20) -> 1e20, B=1e-20 kept.
        self.assertEqual(raw0[511 * 4:512 * 4], struct.pack("<f", 1e20))
        idx = lanes[2.0]
        self.assertEqual(float(exp[idx]), 2.0)
        self.assertNotEqual(float(exp[idx]), 1.0 + 2.0)  # not A+B
        idx = lanes[-0.0]
        self.assertEqual(exp[idx].tobytes(), struct.pack("<f", 0.0))
        self.assertTrue(np.signbit(exp[idx]) == 0)
        self.assertNotEqual(exp[idx], 1.0)               # not A+B
        self.assertEqual(float(exp[511]), float(np.float32(1e20)))
        self.assertEqual(float(exp[lanes[1e-20]]),
                         float(np.float32(1e-20)))
        # Every lane equals B row0 because A[0,0] = 1.0 and +0.0, except
        # that +0.0 + (-0.0) normalizes the -0.0 lane to +0.0.
        want = bytearray(raw0)
        lo = lanes[-0.0] * 4
        want[lo:lo + 4] = struct.pack("<f", 0.0)
        self.assertEqual(exp.tobytes(), bytes(want))

    def test_row1_is_not_consumed(self) -> None:
        xb = P.make_probe_a_input()
        y0 = P.simulate_probe_a(xb)
        x2 = bytearray(xb)
        row1 = np.full(512, 123.5, dtype="<f4").tobytes()
        x2[18432:20480] = row1
        y1 = P.simulate_probe_a(bytes(x2))
        self.assertEqual(y0.tobytes(), y1.tobytes())
        # B rows 2..7 are outside the declared tensor; not consumed either.
        x3 = bytearray(xb)
        x3[20480:] = b"\x7f" * (32768 - 20480)
        self.assertEqual(y0.tobytes(),
                         P.simulate_probe_a(bytes(x3)).tobytes())
        self.assertEqual(len(y0) * 4, 2048)


class TestProbeAKernelBinding(_TmpCase):
    def test_exact_ab2a_elf_and_words(self) -> None:
        elfb, xb, yb, plan, meta = P.build_probe_a_variant()
        ab2_elf, ab2_words = AB2.build_ab2_elf()
        self.assertEqual(elfb, ab2_elf)  # byte-for-byte reuse
        self.assertEqual(hashlib.sha256(elfb).hexdigest(), PROBE_A_ELF_SHA)
        self.assertEqual(meta["sha256"], PROBE_A_ELF_SHA)
        self.assertEqual(meta["elf_sha256"], PROBE_A_ELF_SHA)
        self.assertEqual(meta["plan_sha256"], PROBE_A_PLAN_SHA)
        self.assertEqual(meta["words"], 128)
        self.assertEqual(meta["kernel"], "ProbeGemmAb2aM8K1N512F32")
        self.assertFalse(meta["device_verified"])
        self.assertIn("multiply", meta["kernel_semantics"])
        self.assertNotIn("+", meta["kernel_semantics"])
        elf_path = self.write("ab2a.elf", elfb)
        raw = G._extract_kernel_raws(elf_path)["ProbeGemmAb2aM8K1N512F32"]
        texts = raw["text"]
        words = list(struct.unpack("<%dQ" % (len(texts) // 8), texts))
        self.assertEqual(len(words), 128)
        self.assertEqual(words, ab2_words)
        self.assertEqual(P.check_probe_a_words(words), [])
        # Unchanged f00/f10/window/d44/marker/T9/T2/MUL/ADD/a20 words.
        key = {name: (idx, word) for name, idx, word, _ in P.PROBE_A_KEY_WORDS}
        self.assertEqual(key["A_f00"], (34, 0xF00000000001B010))
        self.assertEqual(key["B_f00"], (49, 0xF000000000000010))
        self.assertEqual(key["C_f10"], (98, 0xF100000000001006))
        self.assertEqual(key["B_window"], (48, 0xD2000F0100002000))
        self.assertEqual(key["C_window"], (97, 0xD2001F0100004000))
        self.assertEqual(key["d44_12"], (12, 0xD44F7F0200000026))
        self.assertEqual(key["d44_75"], (75, 0xD44F7F0200000018))
        self.assertEqual(key["marker_54"], (54, 0xD4C00F0600000000))
        self.assertEqual(key["marker_71"], (71, 0xD4C00F0600000000))
        self.assertEqual(key["a00_t9"], (58, 0xA000300004109000))
        self.assertEqual(key["a00_t2"], (61, 0xA000200004102000))
        self.assertEqual(key["mul"], (64, 0x60202F0000003102))
        self.assertEqual(key["add"], (65, 0x60201F0100002101))
        self.assertEqual(key["a20"], (68, 0xA200100004100000))
        self.assertEqual(words[8], 0x60209F2000002101)
        self.assertNotEqual(G._decode_word(words[8])["op"], 0xD44)
        # Kernel body is the AB2a multiply body, not stock DemoAdd A+B.
        self.assertNotEqual(AB2.AB2_STOCK_WORDS, tuple(words))
        self.assertIn(0x60202F0000003102, words)   # MUL
        self.assertIn(0x60201F0100002101, words)   # ADD

    def test_word_mutations_fail(self) -> None:
        _, _, _, _, meta = P.build_probe_a_variant()
        elfb = AB2.build_ab2_elf()[0]
        words = AB2.build_ab2_words()
        nop = 0xD400000000000000
        indices = [8, 12, 34, 48, 49, 54, 58, 61, 64, 65, 68, 71, 75, 97,
                   98, 99, 100]
        for idx in indices:
            w = list(words)
            w[idx] = nop if w[idx] != nop else 0x60201F0100002101
            self.assertTrue(P.check_probe_a_words(w),
                            "word %d mutation passed" % idx)
        w = list(words)
        w[12] = 0xD4C00F0200000000  # d4c/02 back-edge
        self.assertTrue(P.check_probe_a_words(w))
        self.assertTrue(P.check_probe_a_words(words[:127]))
        self.assertTrue(P.check_probe_a_words(words + [nop]))
        # ELF with a mutated f00 word is a different ELF SHA.
        mut = _mutate_word(elfb, 34, nop)
        self.assertNotEqual(hashlib.sha256(mut).hexdigest(), PROBE_A_ELF_SHA)
        mut_path = self.write("mut.elf", mut)
        raw = G._extract_kernel_raws(mut_path)["ProbeGemmAb2aM8K1N512F32"]
        mwords = list(struct.unpack("<%dQ" % (len(raw["text"]) // 8),
                                    raw["text"]))
        self.assertTrue(P.check_probe_a_words(mwords))
        self.assertEqual(meta["sha256"], PROBE_A_ELF_SHA)


class TestProbeAArtifacts(_TmpCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tmp_cls = tempfile.mkdtemp(prefix="xmnpu_tma_probe_a_art_")
        cls.dir1 = os.path.join(cls.tmp_cls, "emit1")
        cls.dir2 = os.path.join(cls.tmp_cls, "emit2")
        cls.meta1 = P.emit_probe_a(cls.dir1)
        cls.meta2 = P.emit_probe_a(cls.dir2)

    @classmethod
    def tearDownClass(cls) -> None:
        import shutil
        shutil.rmtree(cls.tmp_cls, ignore_errors=True)

    def test_deterministic_replay_byte_identical(self) -> None:
        names1 = sorted(os.listdir(self.dir1))
        names2 = sorted(os.listdir(self.dir2))
        self.assertEqual(names1, names2)
        self.assertEqual(names1, sorted([
            PROBE_A_ELF_NAME, "tma_probe_a_b2_f32.xkg",
            "tma_probe_a_b2_f32.input.bin",
            "tma_probe_a_b2_f32.expected.bin", "meta.json", "SHA256SUMS",
        ]))
        for name in names1:
            with open(os.path.join(self.dir1, name), "rb") as fh:
                d1 = fh.read()
            with open(os.path.join(self.dir2, name), "rb") as fh:
                d2 = fh.read()
            self.assertEqual(d1, d2, "%s differs across builds" % name)
        self.assertEqual(P.check_probe_a_artifacts(self.dir1), [])
        self.assertEqual(P.check_probe_a_artifacts(self.dir2), [])
        self.assertEqual(self.meta1, self.meta2)

    def test_meta_contract_and_manifest(self) -> None:
        meta = self.meta1
        with open(os.path.join(self.dir1, "meta.json")) as fh:
            on_disk = json.load(fh)
        self.assertEqual(on_disk, json.loads(json.dumps(meta)))
        self.assertEqual(meta["sha256"], PROBE_A_ELF_SHA)
        self.assertEqual(meta["plan_sha256"], PROBE_A_PLAN_SHA)
        self.assertEqual(meta["input_bytes"], 32768)
        self.assertEqual(meta["expected_bytes"], 2048)
        self.assertEqual(meta["compare_bytes"], 2048)
        self.assertEqual(meta["valid_output_bytes"], 2048)
        self.assertEqual(meta["device_verified"], False)
        self.assertEqual(meta["probe"], "P2-TMA-Probe-A")
        self.assertEqual(meta["contract_name"], "tma_probe_a_b2_f32_plan")
        self.assertEqual(meta["guard"]["status"], "registered_exact_plan")
        self.assertIn("P2-TMA-Probe-A", meta["guard"]["marker"])
        self.assertEqual(meta["plan"]["dispatch"], 1)
        self.assertEqual(meta["plan"]["block"], 512)
        self.assertEqual(meta["plan"]["shared"], "0x20000")
        self.assertEqual(meta["plan"]["geometry"], {
            "a": "512,1,1:512,8,1,1:512,1,1,1",
            "b": "512,2,1:512,2,1,1:512,2,1,1",
            "c": "512,1,1:512,8,1,1:512,1,1,1",
        })
        self.assertEqual(meta["plan"]["box_rows"], {"a": 1, "b": 2, "c": 1})
        self.assertEqual(meta["plan"]["tensor_rows"],
                         {"a": 8, "b": 2, "c": 8})
        self.assertEqual(meta["geometry"]["B"]["box_bytes"], 0x1000)
        self.assertEqual(meta["geometry"]["B"]["window_start"], "0x2000")
        self.assertEqual(meta["geometry"]["B"]["window_end"], "0x3000")
        self.assertTrue(meta["geometry"]["assertions"]
                        ["B_window_below_C"])
        self.assertTrue(meta["geometry"]["assertions"]
                        ["geometry_check_clean"])
        self.assertEqual(meta["word_binding"]["word_count"], 128)
        self.assertTrue(meta["word_binding"]["ab2a_words_equal"])
        self.assertTrue(meta["word_binding"]["probe_a_check_clean"])
        self.assertTrue(meta["word_binding"]["ab2a_parser_check_clean"])
        self.assertIn("MUL", meta["semantics"])
        self.assertIn("ADD", meta["semantics"])
        self.assertIn("multiply", meta["kernel_semantics"])
        self.assertNotIn("A+B", meta["oracle"])
        self.assertEqual(meta["input_seed"], AB2.AB2_INPUT_SEED)
        self.assertEqual(meta["b_row1_scale"], -2.0)
        self.assertEqual(P.probe_a_check_contract_meta(meta), [])
        for key in ("plan", "input", "expected", "elf"):
            self.assertEqual(len(meta["contract"]["sha256"][key]), 64)
        self.assertEqual(meta["contract"]["valid_output_bytes"], 2048)
        self.assertEqual(meta["contract"]["compare_bytes"], 2048)
        # meta expected sha / input sha / plan sha match payloads.
        with open(os.path.join(self.dir1, "tma_probe_a_b2_f32.expected.bin"),
                  "rb") as fh:
            yb = fh.read()
        self.assertEqual(hashlib.sha256(yb).hexdigest(),
                         meta["expected_sha256"])
        with open(os.path.join(self.dir1, "tma_probe_a_b2_f32.input.bin"),
                  "rb") as fh:
            xb = fh.read()
        self.assertEqual(hashlib.sha256(xb).hexdigest(),
                         meta["input_sha256"])
        with open(os.path.join(self.dir1, "tma_probe_a_b2_f32.xkg")) as fh:
            plan = fh.read()
        self.assertEqual(hashlib.sha256(plan.encode()).hexdigest(),
                         meta["plan_sha256"])
        self.assertEqual(P.check_probe_a_plan(plan), [])
        # SHA256SUMS lists exactly the payload files with correct digests.
        with open(os.path.join(self.dir1, "SHA256SUMS")) as fh:
            lines = [l for l in fh.read().splitlines() if l.strip()]
        listed = {}
        for line in lines:
            digest, name = line.split("  ", 1)
            listed[name] = digest
        payloads = [PROBE_A_ELF_NAME, "tma_probe_a_b2_f32.xkg",
                    "tma_probe_a_b2_f32.input.bin",
                    "tma_probe_a_b2_f32.expected.bin", "meta.json"]
        self.assertEqual(sorted(listed), sorted(payloads))
        for name in payloads:
            with open(os.path.join(self.dir1, name), "rb") as fh:
                self.assertEqual(hashlib.sha256(fh.read()).hexdigest(),
                                 listed[name])

    def test_artifact_tamper_detected(self) -> None:
        import shutil
        payloads = [PROBE_A_ELF_NAME, "tma_probe_a_b2_f32.xkg",
                    "tma_probe_a_b2_f32.input.bin",
                    "tma_probe_a_b2_f32.expected.bin", "meta.json"]
        for name in payloads + ["SHA256SUMS"]:
            dst = os.path.join(self.tmp, "tamper_" + name.replace("/", "_"))
            shutil.copytree(self.dir1, dst)
            path = os.path.join(dst, name)
            with open(path, "rb") as fh:
                data = bytearray(fh.read())
            data[-1] ^= 0x01
            with open(path, "wb") as fh:
                fh.write(bytes(data))
            issues = P.check_probe_a_artifacts(dst)
            self.assertTrue(issues, "tampered %s not detected" % name)
            shutil.rmtree(dst, ignore_errors=True)
        # Missing directory / extra file / missing file.
        self.assertTrue(P.check_probe_a_artifacts(
            os.path.join(self.tmp, "nope")))
        dst = os.path.join(self.tmp, "extra")
        shutil.copytree(self.dir1, dst)
        with open(os.path.join(dst, "extra.bin"), "wb") as fh:
            fh.write(b"x")
        self.assertTrue(P.check_probe_a_artifacts(dst))
        os.remove(os.path.join(dst, "extra.bin"))
        os.remove(os.path.join(dst, "meta.json"))
        self.assertTrue(P.check_probe_a_artifacts(dst))

    def test_cli_emit_and_check(self) -> None:
        out = os.path.join(self.tmp, "cli_out")
        env = dict(os.environ)
        env.setdefault("TMPDIR", self.tmp)
        cp = subprocess.run(
            [sys.executable,
             os.path.join(HERE, "xmnpu_p2_tma_probe_a.py"),
             "--emit", "--out-dir", out],
            capture_output=True, text=True, env=env)
        self.assertEqual(cp.returncode, 0, cp.stdout + cp.stderr)
        self.assertIn("ProbeA words=128", cp.stdout)
        self.assertEqual(P.check_probe_a_artifacts(out), [])
        cp = subprocess.run(
            [sys.executable,
             os.path.join(HERE, "xmnpu_p2_tma_probe_a.py"),
             "--check", "--out-dir", out],
            capture_output=True, text=True, env=env)
        self.assertEqual(cp.returncode, 0, cp.stdout + cp.stderr)
        self.assertIn("ProbeA CHECK: OK", cp.stdout)
        self.assertIn("ProbeA GUARD: PASS", cp.stdout)
        self.assertIn("errors=0", cp.stdout)
        # A tampered artifact makes --check fail.
        with open(os.path.join(out, "tma_probe_a_b2_f32.expected.bin"),
                  "r+b") as fh:
            b = fh.read()
            fh.seek(0)
            fh.write(b[:-1] + bytes([b[-1] ^ 1]))
        cp = subprocess.run(
            [sys.executable,
             os.path.join(HERE, "xmnpu_p2_tma_probe_a.py"),
             "--check", "--out-dir", out],
            capture_output=True, text=True, env=env)
        self.assertNotEqual(cp.returncode, 0)
        self.assertIn("ProbeA CHECK: FAIL", cp.stdout)
        # No --skip-guard bypass option exists in this tool.
        cp = subprocess.run(
            [sys.executable,
             os.path.join(HERE, "xmnpu_p2_tma_probe_a.py"),
             "--skip-guard"],
            capture_output=True, text=True, env=env)
        self.assertNotEqual(cp.returncode, 0)


class TestProbeAGuardContract(_TmpCase):
    def _write_artifacts(self, root: str, elfb: bytes, plan: str) -> str:
        os.makedirs(root, exist_ok=True)
        with open(os.path.join(root, PROBE_A_ELF_NAME), "wb") as fh:
            fh.write(elfb)
        path = os.path.join(root, "plan.xkg")
        with open(path, "w") as fh:
            fh.write(plan)
        return path

    def _exact_plan(self) -> str:
        return P.gen_probe_a_plan(PROBE_A_ELF_NAME)

    def test_registration_state(self) -> None:
        self.assertEqual(G.TMA_PROBE_A_PLAN_SHA256, PROBE_A_PLAN_SHA)
        self.assertEqual(G.TMA_PROBE_A_ELF_SHA256, PROBE_A_ELF_SHA)
        self.assertEqual(G.TMA_PROBE_A_ELF_SHA256, G.AB2A_ELF_SHA256)
        self.assertEqual(G.TMA_PROBE_A_KERNEL, G.AB2A_KERNEL)
        self.assertEqual(G.TMA_PROBE_A_CONTRACT, "tma_probe_a_b2_f32_plan")
        self.assertNotEqual(G.TMA_PROBE_A_CONTRACT, G.AB2A_CONTRACT)
        self.assertEqual(G.TMA_PROBE_A_DISPATCH, 1)
        self.assertEqual(G.TMA_PROBE_A_B_BOX_ROWS, 2)
        self.assertEqual(G.TMA_PROBE_A_B_BOX_BYTES, 0x1000)
        self.assertEqual(G.TMA_PROBE_A_B_WINDOW_END, 0x3000)
        self.assertLess(G.TMA_PROBE_A_B_WINDOW_END,
                        G.TMA_PROBE_A_C_WINDOW_START)
        self.assertNotIn(PROBE_A_PLAN_SHA, G.BASELINE_PLAN_SHA256)
        self.assertNotIn(PROBE_A_PLAN_SHA, G.DEVICE_FAILED_PLAN_SHA256)
        self.assertNotIn(PROBE_A_PLAN_SHA, G.WITHDRAWN_PLAN_SHA256)
        self.assertNotIn(PROBE_A_ELF_SHA, G.DEVICE_FAILED_ELF_SHA256)
        # The AB2a ELF contract itself is unchanged.
        self.assertEqual(G.TEMPLATE_ELF_CONTRACTS.get(PROBE_A_ELF_SHA),
                         G.AB2A_CONTRACT)
        for code in ("PLAN_TMA_PROBE_A_SHA", "PLAN_TMA_PROBE_A_ELF_SHA",
                     "PLAN_TMA_PROBE_A_ARGS", "PLAN_TMA_PROBE_A_TMA",
                     "PLAN_TMA_PROBE_A_U32", "PLAN_TMA_PROBE_A_BUFFER",
                     "PLAN_TMA_PROBE_A_LAUNCH", "PLAN_TMA_PROBE_A_LAYOUT"):
            self.assertIn(code, G.NONWAIVABLE_CODES)
            self.assertFalse(G._is_waivable_code(code))
        for code in ("PLAN_GEMM_AB2A_SHA", "PLAN_GEMM_AB2A_LAYOUT"):
            self.assertIn(code, G.NONWAIVABLE_CODES)
        self.assertNotIn("AB2A", G.TMA_PROBE_A_CONTRACT.upper())

    def test_exact_plan_pass_strict(self) -> None:
        elfb = AB2.build_ab2_elf()[0]
        root = os.path.join(self.tmp, "exact")
        path = self._write_artifacts(root, elfb, self._exact_plan())
        self.assertEqual(G._sha256_file(path), PROBE_A_PLAN_SHA)
        r = G.validate_plan(path, strict=True, waiver=True, elf_root=root)
        self.assertTrue(r.ok, r.text())
        self.assertEqual(r.errors, [])
        self.assertFalse(any(f.code.startswith("PLAN_TMA_PROBE_A_")
                             for f in r.findings), r.text())
        self.assertEqual(r.waived_count, 11)  # existing ELF review waiver
        r = G.validate_plan(path, strict=True, waiver=False, elf_root=root)
        self.assertFalse(r.ok, r.text())
        self.assertEqual(sum(f.count for f in r.errors), 11)
        self.assertFalse(any(f.code.startswith("PLAN_TMA_PROBE_A_")
                             for f in r.findings), r.text())

    def test_plan_mutations_fail_closed(self) -> None:
        elfb = AB2.build_ab2_elf()[0]
        base = self._exact_plan()
        b_ok = "arg=tma:b:3:1:512,2,1:512,2,1,1:512,2,1,1"
        a_ok = "arg=tma:a:3:0:512,1,1:512,8,1,1:512,1,1,1"
        c_ok = "arg=tma:c:3:2:512,1,1:512,8,1,1:512,1,1,1"
        launch_ok = "block=512 dispatch=1 traversal=0 shared=0x20000"
        cases = [
            ("b_p1_rows_1", "PLAN_TMA_PROBE_A_TMA", base.replace(
                b_ok, "arg=tma:b:3:1:512,1,1:512,2,1,1:512,2,1,1")),
            ("b_p2_rows_1", "PLAN_TMA_PROBE_A_TMA", base.replace(
                b_ok, "arg=tma:b:3:1:512,2,1:512,1,1,1:512,2,1,1")),
            ("b_p3_rows_1", "PLAN_TMA_PROBE_A_TMA", base.replace(
                b_ok, "arg=tma:b:3:1:512,2,1:512,2,1,1:512,1,1,1")),
            ("b_p3_rows_8", "PLAN_TMA_PROBE_A_TMA", base.replace(
                b_ok, "arg=tma:b:3:1:512,2,1:512,2,1,1:512,8,1,1")),
            ("b_width_256", "PLAN_TMA_PROBE_A_TMA", base.replace(
                b_ok, "arg=tma:b:3:1:256,2,1:256,2,1,1:256,2,1,1")),
            ("b_gid_2", "PLAN_TMA_PROBE_A_TMA", base.replace(
                b_ok, "arg=tma:b:3:2:512,2,1:512,2,1,1:512,2,1,1")),
            ("a_box_rows_8", "PLAN_TMA_PROBE_A_TMA", base.replace(
                a_ok, "arg=tma:a:3:0:512,8,1:512,8,1,1:512,1,1,1")),
            ("a_tensor_rows_4", "PLAN_TMA_PROBE_A_TMA", base.replace(
                a_ok, "arg=tma:a:3:0:512,1,1:512,4,1,1:512,1,1,1")),
            ("c_box_rows_2", "PLAN_TMA_PROBE_A_TMA", base.replace(
                c_ok, "arg=tma:c:3:2:512,2,1:512,8,1,1:512,1,1,1")),
            ("c_tensor_rows_4", "PLAN_TMA_PROBE_A_TMA", base.replace(
                c_ok, "arg=tma:c:3:2:512,1,1:512,4,1,1:512,1,1,1")),
            ("dispatch_8", "PLAN_TMA_PROBE_A_LAUNCH", base.replace(
                launch_ok, "block=512 dispatch=8 traversal=0 shared=0x20000")),
            ("block_256", "PLAN_TMA_PROBE_A_LAUNCH", base.replace(
                launch_ok, "block=256 dispatch=1 traversal=0 shared=0x20000")),
            ("shared_0x10000", "PLAN_TMA_PROBE_A_LAUNCH", base.replace(
                launch_ok, "block=512 dispatch=1 traversal=0 shared=0x10000")),
            ("traversal_1", "PLAN_TMA_PROBE_A_LAUNCH", base.replace(
                launch_ok, "block=512 dispatch=1 traversal=1 shared=0x20000")),
            ("u32_value_1", "PLAN_TMA_PROBE_A_U32", base.replace(
                "arg=u32:0 arg=u32:0", "arg=u32:1 arg=u32:0")),
            ("u32_to_u64", "PLAN_TMA_PROBE_A_U32", base.replace(
                "arg=u32:0", "arg=u64:0", 1)),
            ("missing_u32", "PLAN_TMA_PROBE_A_U32", base.replace(
                " arg=u32:0", "", 1)),
            ("extra_arg", "PLAN_TMA_PROBE_A_ARGS", base.replace(
                launch_ok, "arg=u32:0 " + launch_ok)),
            ("ab_small", "PLAN_TMA_PROBE_A_BUFFER", base.replace(
                "buf ab 32768 zero", "buf ab 16384 zero")),
            ("b_subbuf_small", "PLAN_TMA_PROBE_A_BUFFER", base.replace(
                "subbuf b ab 16384 16384", "subbuf b ab 16384 8192")),
            ("c_small", "PLAN_TMA_PROBE_A_BUFFER", base.replace(
                "buf c 16384 zero", "buf c 8192 zero")),
            ("a_subbuf_offset", "PLAN_TMA_PROBE_A_LAYOUT", base.replace(
                "subbuf a ab 0 16384", "subbuf a ab 1 16384")),
            ("extra_buffer", "PLAN_TMA_PROBE_A_LAYOUT", base.replace(
                "node n0 ", "buf d 16 zero\nnode n0 ")),
            ("node_id", "PLAN_TMA_PROBE_A_LAYOUT", base.replace(
                "node n0 ", "node n1 ")),
            ("kernel_name", "PLAN_KERNEL_MISSING", base.replace(
                " %s ProbeGemmAb2aM8K1N512F32 " % PROBE_A_ELF_NAME,
                " %s DemoAddKernel " % PROBE_A_ELF_NAME)),
            ("extra_comment", "PLAN_TMA_PROBE_A_SHA", base + "# comment\n"),
        ]
        for label, expect, plan in cases:
            root = os.path.join(self.tmp, label)
            path = self._write_artifacts(root, elfb, plan)
            self.assertNotEqual(hashlib.sha256(plan.encode()).hexdigest(),
                                PROBE_A_PLAN_SHA, label)
            r = G.validate_plan(path, strict=True, waiver=True,
                                elf_root=root)
            self.assertFalse(r.ok, "%s passed\n%s" % (label, r.text()))
            self.assertTrue(
                r.has_code(expect, "ERROR", waived=False),
                "%s missing %s\n%s" % (label, expect, r.text()))
            self.assertTrue(
                r.has_code("PLAN_TMA_PROBE_A_SHA", "ERROR", waived=False),
                "%s missing probe-A SHA hard error\n%s"
                % (label, r.text()))
        # A comment-only edit (semantics intact) fails SHA only.
        root = os.path.join(self.tmp, "comment")
        path = self._write_artifacts(
            root, AB2.build_ab2_elf()[0], base + "# benign note\n")
        r = G.validate_plan(path, strict=True, waiver=True, elf_root=root)
        self.assertFalse(r.ok)
        self.assertTrue(r.has_code("PLAN_TMA_PROBE_A_SHA", "ERROR"))
        self.assertFalse(any(
            f.code in ("PLAN_TMA_PROBE_A_TMA", "PLAN_TMA_PROBE_A_LAUNCH",
                       "PLAN_TMA_PROBE_A_LAYOUT")
            for f in r.findings), r.text())

    def test_elf_substitution_and_word_mutations(self) -> None:
        elfb = AB2.build_ab2_elf()[0]
        plan = self._exact_plan()
        # Exact plan bytes + same-name ELF with a mutated word must fail.
        nop = 0xD400000000000000
        for idx, label in ((34, "f00_a"), (49, "f00_b"), (98, "f10_c"),
                           (48, "win_b"), (97, "win_c"), (12, "d44_12"),
                           (75, "d44_75"), (54, "marker54"),
                           (71, "marker71"), (58, "t9"), (61, "t2"),
                           (64, "mul"), (65, "add"), (68, "a20"),
                           (100, "exit"), (8, "demo_load_config")):
            mut = _mutate_word(elfb, idx, nop)
            root = os.path.join(self.tmp, "elf_" + label)
            path = self._write_artifacts(root, mut, plan)
            # Plan bytes are unchanged, so the plan SHA matches; the ELF
            # SHA must be caught by the probe-A ELF hard check.
            self.assertEqual(hashlib.sha256(plan.encode()).hexdigest(),
                             PROBE_A_PLAN_SHA)
            r = G.validate_plan(path, strict=True, waiver=True,
                                elf_root=root)
            self.assertFalse(r.ok, "mutated ELF %s passed" % label)
            self.assertTrue(
                r.has_code("PLAN_TMA_PROBE_A_ELF_SHA", "ERROR",
                           waived=False),
                "%s missing PLAN_TMA_PROBE_A_ELF_SHA\n%s"
                % (label, r.text()))
            self.assertGreaterEqual(
                len(r.errors), 2,
                "%s only got one error (expected ELF_SHA plus other "
                "errors)\n%s" % (label, r.text()))
        # Same-name ELF with a different valid ELF (no AB2a kernel)?
        # Missing ELF at all.
        root = os.path.join(self.tmp, "empty_root")
        os.makedirs(root, exist_ok=True)
        path = os.path.join(root, "plan.xkg")
        with open(path, "w") as fh:
            fh.write(plan)
        r = G.validate_plan(path, strict=True, waiver=True, elf_root=root)
        self.assertFalse(r.ok)
        self.assertTrue(r.has_code("PLAN_TMA_PROBE_A_ELF_SHA", "ERROR")
                        or r.has_code("PLAN_ELF_UNRESOLVED", "ERROR"),
                        r.text())

    def test_old_ab2a_contract_unchanged(self) -> None:
        ab2_elfb, _ = AB2.build_ab2_elf()
        ab2_name = "probe_ProbeGemmAb2aM8K1N512F32_7cca64e1d8.elf"
        ab2_plan = AB2.gen_ab2_plan(ab2_name)
        root = os.path.join(self.tmp, "ab2")
        os.makedirs(root, exist_ok=True)
        with open(os.path.join(root, ab2_name), "wb") as fh:
            fh.write(ab2_elfb)
        path = os.path.join(root, "plan.xkg")
        with open(path, "w") as fh:
            fh.write(ab2_plan)
        self.assertEqual(G._sha256_file(path), G.AB2A_PLAN_SHA256)
        r = G.validate_plan(path, strict=True, waiver=True, elf_root=root)
        self.assertTrue(r.ok, r.text())
        self.assertEqual(r.errors, [])
        self.assertFalse(any(f.code.startswith("PLAN_TMA_PROBE_A_")
                             for f in r.findings), r.text())
        # The old contract must still reject dispatch=1 under the AB2a ELF.
        mut = ab2_plan.replace(
            "block=512 dispatch=8 traversal=0 shared=0x20000",
            "block=512 dispatch=1 traversal=0 shared=0x20000")
        self.assertNotEqual(mut, ab2_plan)
        path2 = os.path.join(root, "mut.xkg")
        with open(path2, "w") as fh:
            fh.write(mut)
        r = G.validate_plan(path2, strict=True, waiver=True, elf_root=root)
        self.assertFalse(r.ok)
        self.assertTrue(r.has_code("PLAN_GEMM_AB2A_SHA", "ERROR",
                                   waived=False), r.text())
        self.assertTrue(r.has_code("PLAN_GEMM_AB2A_LAUNCH", "ERROR",
                                   waived=False), r.text())
        self.assertFalse(any(f.code.startswith("PLAN_TMA_PROBE_A_")
                             for f in r.findings), r.text())


if __name__ == "__main__":
    unittest.main(verbosity=2)
