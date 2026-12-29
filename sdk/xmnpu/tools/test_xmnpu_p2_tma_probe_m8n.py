#!/usr/bin/env python3
"""Offline tests for P2-AB2b-M8N (8 dispatch=1 nodes sharing one B box8).

Covers the 8-node plan layout, all-row input/oracle, kernel word binding
(same 192-word body as AB2b-B8), guard exact-SHA contract (strict PASS
waived=18; --no-waiver FAIL 18; PLAN_AB2B_M8N_* non-waivable), artifact
determinism/tamper detection and runner host-only --check/--dry-run.
No device access.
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
import unittest

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import xmnpu_elf as XELF  # noqa: E402
import xmnpu_guard as G  # noqa: E402
import xmnpu_p2_gemm_ab2 as AB2  # noqa: E402
import xmnpu_p2_tma_probe_ab2b as B8  # noqa: E402
import xmnpu_p2_tma_probe_m8n as P8  # noqa: E402
import xmnpu_p2_tma_probe_m8n_run as M8R  # noqa: E402

PROBE_ELF_SHA = (
    "fa430f55455a38d7edcec9c1e3f64982593b36ff13f710eeb6b13f945ea5ceda")
PROBE_PLAN_SHA = (
    "4293a6750d4421b7ee368d6cf87bf7e2bea829434bb46cbac8461d93f8c41ff5")
PROBE_INPUT_SHA = (
    "b762a11cd095b10cbd441e01152cf7637fc858eedb95291306d4f2d5f5212a3b")
PROBE_EXPECTED_SHA = (
    "6a421aa867a253e59a2b82d7ad8e97a5f8501a5304f6d1ab547049703e382b19")
PROBE_ELF_NAME = "probe_ProbeAb2bM8K8N512F32_fa430f5545.elf"
PROBE_PLAN_NAME = "tma_ab2b_m8n_m8k8n512.xkg"
PROBE_INPUT_NAME = "tma_ab2b_m8n_m8k8n512.input.bin"
PROBE_EXPECTED_NAME = "tma_ab2b_m8n_m8k8n512.expected.bin"
PROBE_KERNEL = "ProbeAb2bM8K8N512F32"
PY = sys.executable


def _mutate_word(elfb: bytes, index: int, word: int) -> bytes:
    elf = XELF.MidaElf.parse(elfb)
    text = bytearray(elf.kernels[0].text)
    struct.pack_into("<Q", text, index * 8, word)
    elf.kernels[0].text = bytes(text)
    return elf.build()


class _TmpCase(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.mkdtemp(prefix="xmnpu_tma_probe_m8n_test_")

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def write(self, name: str, data, binary: bool = True) -> str:
        path = os.path.join(self.tmp, name)
        mode = "wb" if binary else "w"
        with open(path, mode) as fh:
            fh.write(data)
        return path


class TestProbeM8nGeometryAndPlan(_TmpCase):
    def test_geometry_constants(self) -> None:
        self.assertEqual(P8.AB2B_M_ROWS, 8)
        self.assertEqual(P8.AB2B_NODE_COUNT, 8)
        self.assertEqual(P8.AB2B_NODE_BYTES, 2048)
        self.assertEqual(P8.AB2B_B_OFFSET_IN_AB, 16384)
        self.assertEqual(P8.AB2B_WIDTH, 512)
        self.assertEqual(P8.AB2B_K, 8)
        self.assertEqual(P8.AB2B_B_BOX_BYTES, 0x4000)
        self.assertEqual(P8.AB2B_B_WINDOW_START, 0x8000)
        self.assertEqual(P8.AB2B_B_WINDOW_END, 0xC000)
        self.assertEqual(P8.AB2B_C_WINDOW_START, 0x4000)
        self.assertEqual(P8.AB2B_C_WINDOW_END, 0x4800)
        self.assertEqual(P8.AB2B_A_WINDOW_START, 0x0000)
        self.assertEqual(P8.AB2B_A_WINDOW_END, 0x0800)
        self.assertEqual(P8.AB2B_SHARED, 0x20000)
        self.assertEqual(P8.AB2B_A_BOX_ROWS, 1)
        self.assertEqual(P8.AB2B_C_BOX_ROWS, 1)
        self.assertEqual(P8.AB2B_A_TENSOR_ROWS, 8)
        self.assertEqual(P8.AB2B_C_TENSOR_ROWS, 8)
        self.assertEqual(P8.AB2B_DISPATCH, 1)
        self.assertEqual(P8.AB2B_BLOCK, 512)
        self.assertEqual(P8.AB2B_A_BYTES + P8.AB2B_B_BYTES, 32768)
        self.assertEqual(P8.AB2B_INPUT_BYTES, 32768)
        self.assertEqual(P8.AB2B_EXPECTED_BYTES, 16384)
        self.assertEqual(P8.AB2B_COMPARE_BYTES, 16384)
        self.assertEqual(P8.AB2B_VALID_OUTPUT_BYTES, 16384)
        self.assertEqual(P8.AB2B_ELF_SHA256, PROBE_ELF_SHA)
        self.assertEqual(P8.AB2B_PLAN_SHA256, PROBE_PLAN_SHA)
        self.assertEqual(P8.AB2B_KERNEL, PROBE_KERNEL)
        self.assertEqual(P8.AB2B_CONTRACT_NAME,
                         "tma_probe_ab2b_m8k8_f32_plan")
        self.assertEqual(P8.AB2B_TEMPLATE, "tma_probe_ab2b_m8k8_f32")
        self.assertEqual(P8.check_probe_ab2b_geometry(), [])

    def test_plan_exact_fields(self) -> None:
        plan = P8.gen_probe_ab2b_plan(PROBE_ELF_NAME)
        self.assertEqual(P8.check_probe_ab2b_plan(plan, PROBE_ELF_NAME), [])
        self.assertEqual(hashlib.sha256(plan.encode()).hexdigest(),
                         PROBE_PLAN_SHA)
        semantic = [l for l in plan.splitlines()
                    if l.strip() and not l.lstrip().startswith("#")]
        self.assertEqual(len(semantic), 27)
        self.assertEqual(semantic[0], "buf ab 32768 zero")
        self.assertEqual(semantic[1], "subbuf a0 ab 0 2048")
        self.assertEqual(semantic[8], "subbuf a7 ab 14336 2048")
        self.assertEqual(semantic[9], "subbuf b ab 16384 16384")
        self.assertEqual(semantic[10], "buf c 16384 zero")
        self.assertEqual(semantic[11], "subbuf c0 c 0 2048")
        self.assertEqual(semantic[18], "subbuf c7 c 14336 2048")
        self.assertEqual(len(semantic[19:]), 8)
        for d in range(8):
            node = semantic[19 + d]
            self.assertTrue(node.startswith(
                "node n%d %s %s " % (d, PROBE_ELF_NAME, PROBE_KERNEL)),
                node)
            self.assertIn(
                "arg=tma:a%d:3:0:512,1,1:512,8,1,1:512,1,1,1" % d, node)
            self.assertIn(
                "arg=tma:b:3:1:512,8,1:512,8,1,1:512,8,1,1", node)
            self.assertIn(
                "arg=tma:c%d:3:2:512,1,1:512,8,1,1:512,1,1,1" % d, node)
            self.assertIn("arg=u32:0 arg=u32:0 arg=u32:0", node)
            self.assertTrue(node.endswith(
                "block=512 dispatch=1 traversal=0 shared=0x20000"), node)
        self.assertNotIn("dispatch=8", plan)
        self.assertIn("8 dispatch=1 nodes", plan)
        self.assertIn("ab+16384", plan)
        self.assertIn("device_verified=false", plan)

    def test_plan_negative_mutations(self) -> None:
        base = P8.gen_probe_ab2b_plan(PROBE_ELF_NAME)
        cases = {
            "a_row_subbuf_swap": base.replace(
                "subbuf a3 ab 6144 2048", "subbuf a3 ab 4096 2048"),
            "c_row_offset": base.replace(
                "subbuf c5 c 10240 2048", "subbuf c5 c 8192 2048"),
            "b_offset": base.replace("subbuf b ab 16384 16384",
                                     "subbuf b ab 16384 8192"),
            "b_not_shared": base.replace(
                "subbuf b ab 16384 16384",
                "subbuf b ab 16384 16384\nsubbuf b2 ab 0 16384"),
            "b_inside_a_rows": base.replace(
                "subbuf b ab 16384 16384", "subbuf b ab 14336 16384"),
            "missing_node7": base.rsplit("node n7 ", 1)[0],
            "extra_node8": base + "node n8 %s %s" % (PROBE_ELF_NAME,
                                                     PROBE_KERNEL),
            "node_id_swap": base.replace("node n1 ", "node nX ", 1),
            "dispatch_8": base.replace("dispatch=1", "dispatch=8"),
            "wrong_elf": base.replace(PROBE_ELF_NAME,
                                      "other_" + PROBE_ELF_NAME),
            "wrong_kernel": base.replace(PROBE_KERNEL, "DemoAddKernel"),
            "launch_shared": base.replace("shared=0x20000",
                                          "shared=0x10000"),
            "node_row_mismatch": base.replace(
                "arg=tma:a2:3:0:", "arg=tma:a1:3:0:"),
            "c_row_mismatch": base.replace(
                "arg=tma:c6:3:2:", "arg=tma:c5:3:2:"),
            "missing_u32": base.replace(" arg=u32:0", "", 1),
            "extra_arg": base.replace("block=512", "arg=u32:0 block=512"),
            "edited_comment": base.replace(
                "device_verified=false", "device_verified=true"),
        }
        for label, mutated in cases.items():
            self.assertNotEqual(mutated, base, label)
            self.assertTrue(
                P8.check_probe_ab2b_plan(mutated, PROBE_ELF_NAME),
                "%s unexpectedly passed check_probe_ab2b_plan" % label)
        self.assertTrue(P8.check_probe_ab2b_plan(base[:-1],
                                                 PROBE_ELF_NAME))


class TestProbeM8nInputOracle(_TmpCase):
    def test_input_layout_and_determinism(self) -> None:
        raw = P8.make_probe_ab2b_input()
        self.assertEqual(len(raw), 32768)
        self.assertEqual(hashlib.sha256(raw).hexdigest(), PROBE_INPUT_SHA)
        self.assertEqual(raw, P8.make_probe_ab2b_input())
        a, b = P8.unpack_probe_ab2b(raw)
        self.assertEqual(a.shape, (8, 512))
        self.assertEqual(b.shape, (8, 512))
        for d in range(8):
            for k in range(8):
                self.assertEqual(float(a[d, k]), float(2 ** (d + k)),
                                 "A[%d,%d]" % (d, k))
            self.assertTrue(np.all(a[d, 8:] == 0.0),
                            "A row %d tail must be +0.0" % d)
            # every row is distinct
            if d:
                self.assertFalse(np.array_equal(a[d], a[d - 1]))
        # B edges and lane511, exact f32 (k+1)*B0
        rng = np.random.default_rng(AB2.AB2_INPUT_SEED)
        b0 = rng.standard_normal(512).astype(np.float32)
        for lane, value in AB2.AB2_B_EDGES:
            b0[lane] = np.float32(value)
        b0[511] = np.float32(AB2.AB2_B_LANE511)
        for k in range(8):
            exp = np.multiply(np.float32(k + 1), b0, dtype=np.float32)
            self.assertTrue(np.array_equal(b[k], exp), "B row %d" % k)
        self.assertEqual(b[0, 511], np.float32(1e20))

    def test_independent_cpu_reference_all_rows(self) -> None:
        raw = P8.make_probe_ab2b_input()
        a, b = P8.unpack_probe_ab2b(raw)
        got = P8.simulate_probe_ab2b(raw)
        self.assertEqual(got.shape, (8, 512))
        self.assertEqual(got.dtype, np.float32)
        yb = got.astype("<f4").tobytes()
        self.assertEqual(len(yb), 16384)
        self.assertEqual(hashlib.sha256(yb).hexdigest(), PROBE_EXPECTED_SHA)
        # Independent scalar reference: f32 mul then f32 add, k=0..7.
        for d in range(8):
            for i in (0, 1, 2, 3, 4, 511):
                acc = np.float32(0.0)
                for k in range(8):
                    prod = np.float32(a[d, k] * b[k, i])
                    acc = np.float32(acc + prod)
                self.assertEqual(
                    np.float32(got[d, i]), acc,
                    "oracle mismatch d=%d i=%d" % (d, i))
        # Row d oracle equals per-row simulation with A row d.
        for d in range(8):
            acc = np.zeros(512, dtype=np.float32)
            for k in range(8):
                prod = np.multiply(np.float32(a[d, k]), b[k],
                                   dtype=np.float32)
                acc = np.add(acc, prod, dtype=np.float32)
            self.assertTrue(np.array_equal(got[d], acc), "row %d" % d)
        # Rows must be pairwise distinct (row permutation is detectable).
        for d in range(1, 8):
            self.assertFalse(np.array_equal(got[d], got[d - 1]))
        # Sequential two-rounding f32 differs from a single f64 rounding on
        # at least one lane (proves the oracle pins the rounding semantics).
        f64 = a[:, :8].astype(np.float64) @ b.astype(np.float64)
        single = f64.astype(np.float32)
        self.assertFalse(np.array_equal(got, single))
        # Fixed accumulation order: reversing k changes some lanes.
        rev = np.zeros_like(got)
        for k in range(7, -1, -1):
            for d in range(8):
                prod = np.multiply(np.float32(a[d, k]), b[k],
                                   dtype=np.float32)
                rev[d] = np.add(rev[d], prod, dtype=np.float32)
        self.assertFalse(np.array_equal(got, rev))


class TestProbeM8nKernelBinding(_TmpCase):
    def test_exact_elf_words_and_names(self) -> None:
        elfb, words = P8.build_probe_ab2b_elf()
        self.assertEqual(len(elfb), 3160)
        self.assertEqual(hashlib.sha256(elfb).hexdigest(), PROBE_ELF_SHA)
        self.assertEqual(len(words), 192)
        # The 192-word body is byte-identical to AB2b-B8; only the kernel
        # name/module differ, hence the new ELF SHA.
        b8elf, b8words = B8.build_probe_ab2b_elf()
        self.assertEqual(words, b8words)
        self.assertNotEqual(hashlib.sha256(elfb).hexdigest(),
                            hashlib.sha256(b8elf).hexdigest())
        self.assertEqual(B8.build_probe_ab2b_words(), words)
        m = XELF.MidaElf.parse(elfb)
        self.assertEqual(len(m.kernels), 1)
        self.assertEqual(m.kernels[0].name, PROBE_KERNEL)
        self.assertEqual(m.kernels[0].arg, AB2.AB2_KERNEL_ARG)
        self.assertEqual(m.kernels[0].dsmem, AB2.AB2_DSMEM_BYTES)
        self.assertNotIn(b"ProbeAb2bB8", elfb)
        self.assertEqual(P8.elf_name_for_sha(PROBE_ELF_SHA),
                         PROBE_ELF_NAME)

    def test_word_mutations_fail(self) -> None:
        elfb, words = P8.build_probe_ab2b_elf()
        muts = [
            (12, words[12] ^ 1),
            (48, 0xD2000F0100002000),
            (34, 0xF00000000001B010 ^ 1),
            (49, 0xF000000000000010 ^ 1),
            (154, 0xF100000000001006 ^ 1),
            (59, words[59] ^ 1),
            (63, words[63] ^ 1),
            (124, words[124] ^ 1),
            (191, words[191] ^ 1),
        ]
        for idx, w in muts:
            bad = _mutate_word(elfb, idx, w)
            self.assertNotEqual(
                hashlib.sha256(bad).hexdigest(), PROBE_ELF_SHA)
            bad_words = list(struct.unpack(
                "<192Q", XELF.MidaElf.parse(bad).kernels[0].text))
            r = G.Report("m8n_words", "template")
            G._tp_check_gemm_ab2b_m8n(
                PROBE_KERNEL, bad_words, None, r, require_meta=False)
            self.assertTrue(r.errors,
                            "mutation at word %d was not rejected" % idx)
        self.assertEqual(
            G._ab2b_b8_expected_words(),
            tuple(P8.build_probe_ab2b_words()))


class TestProbeM8nGuardContract(_TmpCase):
    def _write_artifacts(self, root: str, elfb: bytes, plan: str) -> str:
        os.makedirs(root, exist_ok=True)
        with open(os.path.join(root, PROBE_ELF_NAME), "wb") as fh:
            fh.write(elfb)
        path = os.path.join(root, "plan.xkg")
        with open(path, "w") as fh:
            fh.write(plan)
        return path

    def _exact_plan(self) -> str:
        return P8.gen_probe_ab2b_plan(PROBE_ELF_NAME)

    def test_registration_state(self) -> None:
        self.assertEqual(G.AB2B_M8N_CONTRACT, "tma_probe_ab2b_m8k8_f32")
        self.assertEqual(G.AB2B_M8N_PLAN_CONTRACT,
                         "tma_probe_ab2b_m8k8_f32_plan")
        self.assertEqual(G.AB2B_M8N_PLAN_SHA256, PROBE_PLAN_SHA)
        self.assertEqual(G.AB2B_M8N_ELF_SHA256, PROBE_ELF_SHA)
        self.assertEqual(G.AB2B_M8N_ELF_TOKEN, PROBE_ELF_NAME)
        self.assertEqual(G.AB2B_M8N_KERNEL, PROBE_KERNEL)
        self.assertEqual(G.AB2B_M8N_NODE_COUNT, 8)
        self.assertEqual(G.AB2B_M8N_NODE_BYTES, 2048)
        self.assertEqual(G.AB2B_M8N_B_OFFSET_IN_AB, 16384)
        self.assertEqual(G.AB2B_M8N_EXPECTED_BYTES, 16384)
        self.assertEqual(G.AB2B_M8N_B_BOX_BYTES, 0x4000)
        self.assertEqual(G.AB2B_M8N_B_WINDOW_START, 0x8000)
        self.assertEqual(G.AB2B_M8N_B_WINDOW_END, 0xC000)
        self.assertEqual(G.AB2B_M8N_DISPATCH, 1)
        self.assertEqual(G.AB2B_M8N_SHARED, 0x20000)
        self.assertNotIn(PROBE_PLAN_SHA, G.BASELINE_PLAN_SHA256)
        self.assertNotIn(PROBE_PLAN_SHA, G.DEVICE_FAILED_PLAN_SHA256)
        self.assertNotIn(PROBE_PLAN_SHA, G.WITHDRAWN_PLAN_SHA256)
        self.assertNotIn(PROBE_ELF_SHA, G.DEVICE_FAILED_ELF_SHA256)
        self.assertEqual(G.TEMPLATE_ELF_CONTRACTS[PROBE_ELF_SHA],
                         "tma_probe_ab2b_m8k8_f32")
        self.assertIn(G.AB2B_M8N_CONTRACT, G.TEMPLATE_CONTRACTS)
        self.assertTrue(
            G.TEMPLATE_CONTRACTS[G.AB2B_M8N_CONTRACT]["status"].startswith(
                "offline-structural policy, exact SHA binding only"))
        self.assertIn(PROBE_ELF_SHA, G.REVIEWED_P1_ELF_SHA256)
        self.assertIn(PROBE_ELF_SHA, G.BASELINE_ELF_SHA256)
        for code in ("PLAN_AB2B_M8N_SHA", "PLAN_AB2B_M8N_ELF_SHA",
                     "PLAN_AB2B_M8N_ARGS", "PLAN_AB2B_M8N_TMA",
                     "PLAN_AB2B_M8N_U32", "PLAN_AB2B_M8N_BUFFER",
                     "PLAN_AB2B_M8N_LAUNCH", "PLAN_AB2B_M8N_LAYOUT"):
            self.assertIn(code, G.NONWAIVABLE_CODES)
            self.assertFalse(G._is_waivable_code(code))
        # Old contracts/SHAs/waivers are unchanged.
        self.assertEqual(
            G.AB2B_B8_PLAN_SHA256,
            "97540bcba0c7f26afab24a744e83b062365fa7d88028f216866a5037f18c84fd")
        self.assertEqual(
            G.AB2B_B8_ELF_SHA256,
            "2c789098ea1b94cd174f97aa15aa2fc6bd6bbe73ae1b1461511c4b09fec50018")
        self.assertEqual(
            G.AB2A_PLAN_SHA256,
            "ac50c5c53aff34feed7c3c5f92c9560b72b9afae11b88ff889c349c3c87814ed")
        self.assertEqual(
            G.TEMPLATE_ELF_CONTRACTS[G.AB2A_ELF_SHA256], G.AB2A_CONTRACT)
        self.assertEqual(G.AB2B_B8_MARKER, "P2-AB2b-B8")
        self.assertEqual(G.AB2B_M8N_MARKER, "P2-AB2b-M8N")

    def test_exact_plan_pass_strict_waived_18(self) -> None:
        elfb = P8.build_probe_ab2b_elf()[0]
        root = os.path.join(self.tmp, "exact")
        path = self._write_artifacts(root, elfb, self._exact_plan())
        self.assertEqual(G._sha256_file(path), PROBE_PLAN_SHA)
        r = G.validate_plan(path, strict=True, waiver=True, elf_root=root)
        self.assertTrue(r.ok, r.text())
        self.assertEqual(r.errors, [])
        self.assertFalse(any(f.code.startswith("PLAN_AB2B_M8N_")
                             for f in r.findings), r.text())
        self.assertEqual(r.waived_count, 18)
        self.assertEqual(
            sorted((code, ent["count"])
                   for code, ent in r.waivers.items()
                   if code in ("ISA_CTRL_UNVERIFIED",
                               "ISA_SYNC_UNVERIFIED")),
            [("ISA_CTRL_UNVERIFIED", 2), ("ISA_SYNC_UNVERIFIED", 16)])
        r = G.validate_plan(path, strict=True, waiver=False, elf_root=root)
        self.assertFalse(r.ok, r.text())
        self.assertEqual(sum(f.count for f in r.errors), 18)
        self.assertFalse(any(f.code.startswith("PLAN_AB2B_M8N_")
                             for f in r.findings), r.text())

    def test_plan_mutations_fail_closed(self) -> None:
        elfb = P8.build_probe_ab2b_elf()[0]
        base = self._exact_plan()
        cases = [
            ("dispatch_8", "PLAN_AB2B_M8N_LAUNCH",
             base.replace("dispatch=1", "dispatch=8")),
            ("a_row_wrong", "PLAN_AB2B_M8N_LAYOUT",
             base.replace("subbuf a3 ab 6144 2048",
                          "subbuf a3 ab 4096 2048")),
            ("c_row_wrong", "PLAN_AB2B_M8N_LAYOUT",
             base.replace("subbuf c5 c 10240 2048",
                          "subbuf c5 c 8192 2048")),
            ("b_wrong_size", "PLAN_AB2B_M8N_BUFFER",
             base.replace("subbuf b ab 16384 16384",
                          "subbuf b ab 16384 2048")),
            ("missing_node7", "PLAN_AB2B_M8N_LAYOUT",
             base.rsplit("node n7 ", 1)[0]),
            ("dup_node_id", "PLAN_AB2B_M8N_LAYOUT",
             base.replace("node n1 ", "node n2 ", 1)),
            ("tma_a_rows", "PLAN_AB2B_M8N_TMA",
             base.replace("arg=tma:a0:3:0:512,1,1",
                          "arg=tma:a0:3:0:512,8,1")),
            ("tma_b_box_rows", "PLAN_AB2B_M8N_TMA",
             base.replace("arg=tma:b:3:1:512,8,1:512,8,1,1:512,8,1,1",
                          "arg=tma:b:3:1:512,8,1:512,8,1,1:512,1,1,1")),
            ("tma_a_p3_box_rows", "PLAN_AB2B_M8N_TMA",
             base.replace("arg=tma:a0:3:0:512,1,1:512,8,1,1:512,1,1,1",
                          "arg=tma:a0:3:0:512,1,1:512,8,1,1:512,8,1,1", 1)),
            ("tma_c_p3_box_rows", "PLAN_AB2B_M8N_TMA",
             base.replace("arg=tma:c0:3:2:512,1,1:512,8,1,1:512,1,1,1",
                          "arg=tma:c0:3:2:512,1,1:512,8,1,1:512,2,1,1", 1)),
            ("u32_1", "PLAN_AB2B_M8N_U32",
             base.replace("arg=u32:0", "arg=u32:1", 1)),
            ("missing_arg", "PLAN_AB2B_M8N_ARGS",
             base.replace(" arg=u32:0", "", 1)),
            ("node_swap_rows", "PLAN_AB2B_M8N_LAYOUT",
             base.replace("node n2 ", "node nT ", 1).replace(
                 "node n3 ", "node n2 ", 1).replace(
                 "node nT ", "node n3 ", 1)),
            ("comment_edit", "PLAN_AB2B_M8N_SHA",
             base.replace("K=8 static unroll", "K=8 static  unroll")),
        ]
        for label, code, mutated in cases:
            self.assertNotEqual(mutated, base, label)
            root = os.path.join(self.tmp, "mut_" + label)
            path = self._write_artifacts(root, elfb, mutated)
            r = G.validate_plan(path, strict=True, waiver=True,
                                elf_root=root)
            codes = {f.code for f in r.findings if not f.waived}
            self.assertFalse(r.ok, "%s unexpectedly passed" % label)
            self.assertIn(code, codes, "%s: %r" % (label, sorted(codes)))

    def test_elf_substitution_fails(self) -> None:
        elfb = P8.build_probe_ab2b_elf()[0]
        # Keep the M8N kernel present but mutate one NOP word (wrong SHA).
        bad_elf = _mutate_word(elfb, 191, 0xD400000000000001)
        root = os.path.join(self.tmp, "elf_sub")
        path = self._write_artifacts(root, bad_elf, self._exact_plan())
        r = G.validate_plan(path, strict=True, waiver=True, elf_root=root)
        self.assertFalse(r.ok)
        codes = {f.code for f in r.findings if not f.waived}
        self.assertIn("PLAN_AB2B_M8N_ELF_SHA", codes)


class TestProbeM8nArtifacts(_TmpCase):
    def test_deterministic_emit_and_check(self) -> None:
        d1 = os.path.join(self.tmp, "a")
        d2 = os.path.join(self.tmp, "b")
        P8.emit_probe_ab2b(d1)
        P8.emit_probe_ab2b(d2)
        n1 = sorted(os.listdir(d1))
        self.assertEqual(n1, sorted(os.listdir(d2)))
        self.assertEqual(
            n1,
            sorted([PROBE_ELF_NAME, PROBE_PLAN_NAME, PROBE_INPUT_NAME,
                    PROBE_EXPECTED_NAME, "meta.json", "SHA256SUMS"]))
        for name in n1:
            with open(os.path.join(d1, name), "rb") as f1, \
                    open(os.path.join(d2, name), "rb") as f2:
                self.assertEqual(f1.read(), f2.read(), name)
        self.assertEqual(P8.check_probe_ab2b_artifacts(d1), [])
        with open(os.path.join(d1, PROBE_ELF_NAME), "rb") as fh:
            self.assertEqual(hashlib.sha256(fh.read()).hexdigest(),
                             PROBE_ELF_SHA)
        with open(os.path.join(d1, PROBE_INPUT_NAME), "rb") as fh:
            self.assertEqual(hashlib.sha256(fh.read()).hexdigest(),
                             PROBE_INPUT_SHA)
        with open(os.path.join(d1, PROBE_EXPECTED_NAME), "rb") as fh:
            self.assertEqual(hashlib.sha256(fh.read()).hexdigest(),
                             PROBE_EXPECTED_SHA)
        meta = P8.load_probe_ab2b_meta(d1)
        self.assertEqual(meta["plan"]["node_count"], 8)
        self.assertEqual(meta["plan"]["node_ids"],
                         ["n%d" % d for d in range(8)])
        self.assertEqual(meta["plan"]["dispatch"], 1)
        self.assertEqual(meta["expected_bytes"], 16384)
        self.assertEqual(meta["compare_bytes"], 16384)
        self.assertIs(meta["device_verified"], False)
        self.assertEqual(meta["guard"]["contract"],
                         "tma_probe_ab2b_m8k8_f32_plan")
        self.assertEqual(P8.probe_ab2b_check_contract_meta(meta), [])

    def test_artifact_tamper_detected(self) -> None:
        out = os.path.join(self.tmp, "tamper")
        P8.emit_probe_ab2b(out)
        p = os.path.join(out, PROBE_EXPECTED_NAME)
        with open(p, "r+b") as fh:
            fh.seek(0)
            b = fh.read(1)
            fh.seek(0)
            fh.write(bytes([b[0] ^ 1]))
        issues = P8.check_probe_ab2b_artifacts(out)
        self.assertTrue(issues)

    def test_cli_emit_and_check(self) -> None:
        out = os.path.join(self.tmp, "cli")
        cp = subprocess.run(
            [PY, os.path.join(HERE, "xmnpu_p2_tma_probe_m8n.py"),
             "--emit", "--out-dir", out],
            capture_output=True, text=True)
        self.assertEqual(cp.returncode, 0, cp.stdout + cp.stderr)
        cp = subprocess.run(
            [PY, os.path.join(HERE, "xmnpu_p2_tma_probe_m8n.py"),
             "--check", "--out-dir", out],
            capture_output=True, text=True)
        self.assertEqual(cp.returncode, 0, cp.stdout + cp.stderr)
        self.assertIn("AB2bM8N CHECK: OK", cp.stdout)
        self.assertIn("PASS (strict=True errors=0", cp.stdout)
        self.assertIn("waived=18", cp.stdout)
        self.assertIn("--no-waiver FAIL 18 as designed", cp.stdout)


class TestProbeM8nRunnerHostOnly(_TmpCase):
    def test_result_metadata_marks_all_rows_defined(self) -> None:
        self.assertEqual(M8R.UNDEFINED_ROWS, [])

    def test_runner_check_and_dry_run(self) -> None:
        out = os.path.join(self.tmp, "art")
        P8.emit_probe_ab2b(out)
        runner = os.path.join(HERE, "xmnpu_p2_tma_probe_m8n_run.py")
        cp = subprocess.run(
            [PY, runner, "--check", "--art-dir", out],
            capture_output=True, text=True)
        self.assertEqual(cp.returncode, 0, cp.stdout + cp.stderr)
        self.assertIn("PRECHECK: PASS", cp.stdout)
        cp = subprocess.run(
            [PY, runner, "--dry-run", "--art-dir", out,
             "--timestamp", "20261229_010000"],
            capture_output=True, text=True)
        self.assertEqual(cp.returncode, 0, cp.stdout + cp.stderr)
        self.assertIn("AB2b-M8N DRY-RUN", cp.stdout)
        self.assertIn("no adb/su invoked", cp.stdout)
        self.assertIn("out[0:16384]", cp.stdout)
        self.assertIn("p2gemm_tma_probe_ab2b_m8n_20261229_010000",
                      cp.stdout)
        # A tampered artifact is rejected by the runner preflight.
        with open(os.path.join(out, PROBE_EXPECTED_NAME), "r+b") as fh:
            fh.seek(0)
            b0 = fh.read(1)
            fh.seek(0)
            fh.write(bytes([b0[0] ^ 1]))
        cp = subprocess.run(
            [PY, runner, "--check", "--art-dir", out],
            capture_output=True, text=True)
        self.assertNotEqual(cp.returncode, 0)
        self.assertIn("FAIL", cp.stdout + cp.stderr)


if __name__ == "__main__":
    unittest.main()
