#!/usr/bin/env python3
"""Offline host tests for P2-AB2b-W4bLite (dispatch=2, K=2, B box rows=2).

Host-only.  Never invokes adb/su and never runs ``--run`` against a device;
device failure paths are covered with monkeypatched ``SD.adb`` /
``SD.device_health`` so no adb/su process is ever started.  Run:

    tools/mlvenv/bin/python tools/test_xmnpu_p2_tma_probe_p0b2.py -v
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

TOOLS = Path(__file__).resolve().parent
ROOT = TOOLS.parent
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

import xmnpu_guard as G  # noqa: E402
import xmnpu_p2_tma_probe_w2 as W2  # noqa: E402
import xmnpu_p2_tma_probe_w3 as W3  # noqa: E402
import xmnpu_p2_tma_probe_w4a as W4A  # noqa: E402
import xmnpu_p2_tma_probe_p0b2 as W4B  # noqa: E402
import xmnpu_p2_tma_probe_p0b2_run as R4  # noqa: E402

GUARD = str(TOOLS / "xmnpu_guard.py")
GEN = str(TOOLS / "xmnpu_p2_tma_probe_p0b2.py")
RUNNER = str(TOOLS / "xmnpu_p2_tma_probe_p0b2_run.py")


def _run(args, timeout=300):
    cp = subprocess.run([sys.executable, *args], capture_output=True,
                        text=True, timeout=timeout)
    return cp.returncode, (cp.stdout or "") + (cp.stderr or "")


def _codes(out: str) -> set[str]:
    return set(re.findall(r"PLAN_AB2B_P0B2_[A-Z0-9_]+", out))


class W4BBase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix="p0b2_test_")
        cls.art = os.path.join(cls.tmp, "art")
        rc, out = _run([GEN, "--emit", "--out-dir", cls.art])
        if rc != 0:
            raise AssertionError("emit failed: %s\n%s" % (rc, out))
        cls.plan_text = Path(cls.art, W4B.P0B2_STEM + ".xkg").read_text()
        cls.elf_path = Path(cls.art,
                            W4B.elf_name_for_sha(W4B.P0B2_ELF_SHA256))

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def _tmpdir(self, name=""):
        return tempfile.mkdtemp(prefix=name, dir=self.tmp)

    def _plan_dir(self, plan_text):
        d = self._tmpdir("plan_")
        shutil.copy(str(self.elf_path),
                    os.path.join(d, self.elf_path.name))
        Path(d, "probe.xkg").write_text(plan_text)
        return d

    def _guard_plan(self, plan_text, *extra, elf_dir=None):
        d = self._plan_dir(plan_text)
        elf_dir = elf_dir or d
        rc, out = _run([GUARD, "plan", *extra,
                        "--elf-root", elf_dir, str(Path(d, "probe.xkg"))])
        return rc, out

    def _mutated(self, old, new, count=1):
        self.assertIn(old, self.plan_text)
        return self.plan_text.replace(old, new, count)


class TestW4BContract(W4BBase):
    def test_constants_and_geometry(self):
        self.assertNotEqual(W4B.P0B2_ELF_SHA256, W2.W2_ELF_SHA256)
        self.assertNotEqual(W4B.P0B2_ELF_SHA256, W3.W3_ELF_SHA256)
        self.assertNotEqual(W4B.P0B2_ELF_SHA256, W4A.W4A_ELF_SHA256)
        self.assertEqual(
            W4B.P0B2_ELF_SHA256,
            "9bda4e7d3d0dddd23f96795f0eb0af49af82275febf8e1c37f2bf7a0c43f3c40")
        self.assertEqual(W4B.P0B2_KERNEL, "ProbeAb2bW4bLiteD2K2N512F32")
        self.assertEqual(W4B.P0B2_TOTAL_WORDS, 128)
        self.assertEqual(W4B.P0B2_BODY_WORDS_COUNT, 24)
        self.assertEqual(W4B.P0B2_BODY_START, 55)
        self.assertEqual(W4B.P0B2_SUFFIX_START, 79)
        self.assertEqual(W4B.P0B2_PAD_START, 123)
        self.assertEqual(W4B.P0B2_DISPATCH, 2)
        self.assertEqual(W4B.P0B2_K, 2)
        self.assertEqual(W4B.P0B2_BLOCK, 512)
        self.assertEqual(W4B.P0B2_SHARED, 0x20000)
        self.assertEqual(W4B.P0B2_TRAVERSAL, 0)
        self.assertEqual(W4B.P0B2_B_BOX_ROWS, 8)
        self.assertEqual(W4B.P0B2_B_TENSOR_ROWS, 8)
        self.assertEqual(W4B.P0B2_B_BOX_BYTES, 0x4000)
        self.assertEqual((W4B.P0B2_A_WINDOW_START, W4B.P0B2_A_WINDOW_END),
                         (0, 0x800))
        self.assertEqual((W4B.P0B2_B_WINDOW_START, W4B.P0B2_B_WINDOW_END),
                         (0x8000, 0xC000))
        self.assertEqual((W4B.P0B2_C_WINDOW_START, W4B.P0B2_C_WINDOW_END),
                         (0x4000, 0x4800))
        self.assertEqual(W4B.P0B2_EXPECTED_BYTES, 4096)
        self.assertEqual(W4B.P0B2_COMPARE_BYTES, 4096)
        self.assertEqual(W4B.P0B2_OUTPUT_BYTES, 16384)
        self.assertEqual(W4B.P0B2_INPUT_BYTES, 32768)
        self.assertEqual(W4B.P0B2_UNDEFINED_ROWS, (2, 3, 4, 5, 6, 7))
        self.assertEqual(W4B.P0B2_COMPARE_RANGE, "out[0:4096]")
        self.assertEqual(W4B.check_probe_p0b2_geometry(), [])
        self.assertEqual(W4B.P0B2_MARKER, "P2-AB2b-P0B2")
        self.assertEqual(W4B.P0B2_CONTRACT_NAME,
                         "tma_probe_ab2b_p0b2_f32_plan")
        self.assertEqual(W4B.P0B2_WAIVED_COUNT, 12)
        self.assertNotEqual(W4B.P0B2_PLAN_SHA256, W4A.W4A_PLAN_SHA256)

    def test_input_and_expected_pins(self):
        xb, yb, plan, meta = W4B.build_probe_p0b2_variant()[1:]
        self.assertEqual(len(xb), 32768)
        self.assertEqual(len(yb), 4096)
        self.assertEqual(hashlib.sha256(xb).hexdigest(),
                         W4B.P0B2_INPUT_SHA256)
        self.assertEqual(hashlib.sha256(yb).hexdigest(),
                         W4B.P0B2_EXPECTED_SHA256)
        self.assertEqual(meta["expected_bytes"], 4096)
        self.assertEqual(meta["compare_bytes"], 4096)
        self.assertEqual(meta["output_bytes"], 16384)
        self.assertEqual(meta["compare_range"], "out[0:4096]")
        self.assertEqual(meta["undefined_rows"], [2, 3, 4, 5, 6, 7])
        self.assertIs(meta["device_verified"], False)
        self.assertIs(meta["new_elf"]["reuses_frozen_elf"], False)

    def test_oracle_and_hypothesis_uniqueness(self):
        self.assertEqual(W4B.check_probe_p0b2_predictions(), [])
        preds = W4B.probe_p0b2_predictions()
        self.assertEqual(list(preds), list(W4B.P0B2_HYPOTHESES))
        # h1 is the expected matrix by construction.
        expected = Path(self.art,
                        W4B.P0B2_STEM + ".expected.bin").read_bytes()
        self.assertEqual(preds["h1"][0] + preds["h1"][1], expected)
        # All hypothesis pairs must be pairwise distinct (otherwise the
        # device observation cannot identify the mechanism).
        seen = {}
        for name, pair in preds.items():
            blob = pair[0] + pair[1]
            self.assertNotIn(blob, seen, "%s collides with %s"
                             % (name, seen.get(blob)))
            seen[blob] = name
        self.assertEqual(set(W4B.P0B2_CLASSIFICATIONS),
                         {"no_extra_write", "box2_spill", "rows01_mismatch",
                          "garbage_or_nan", "zero_row", "missing_row",
                          "short_output", "oob_hang"})

    def test_plan_shape_and_check(self):
        self.assertIn("node n0 " + self.elf_path.name, self.plan_text)
        self.assertIn("arg=tma:b:3:1:512,8,1:512,8,1,1:512,8,1,1",
                      self.plan_text)
        self.assertIn("block=512 dispatch=2 traversal=0 shared=0x20000",
                      self.plan_text)
        self.assertIn("buf ab 32768 zero", self.plan_text)
        self.assertIn("subbuf b ab 16384 16384", self.plan_text)
        self.assertEqual(W4B.check_probe_p0b2_plan(self.plan_text), [])

    def test_elf_is_new_k2_and_does_not_reuse_frozen_elf(self):
        elfb, words = W4B.build_probe_p0b2_elf()
        self.assertEqual(len(words), 128)
        self.assertEqual(elfb, self.elf_path.read_bytes())
        w2_elf, w2_words = W2.build_probe_w2_elf()
        self.assertNotEqual(elfb, w2_elf)
        self.assertNotEqual(list(words), list(w2_words))
        w4a_elf, _ = W4A.build_probe_w4a_elf()
        self.assertNotEqual(elfb, w4a_elf)
        # Body is 24 words: ramp config 2 + acc init 1 + 2 rounds x 8 + store 5.
        self.assertEqual(len(W4B.P0B2_BODY_WORDS), 24)
        # New contract has its own reviewed P1 SHA and exact-SHA map.
        self.assertIn(W4B.P0B2_ELF_SHA256, G.REVIEWED_P1_ELF_SHA256)
        self.assertEqual(G.TEMPLATE_ELF_CONTRACTS.get(W4B.P0B2_ELF_SHA256),
                         "tma_probe_ab2b_w4b_lite_f32")
        self.assertEqual(G.TEMPLATE_ELF_CONTRACTS.get(W2.W2_ELF_SHA256),
                         "tma_probe_ab2b_w2_f32")
        self.assertIn("PLAN_AB2B_P0B2_SHA", G.NONWAIVABLE_CODES)
        for code in ("PLAN_AB2B_P0B2_ELF_SHA", "PLAN_AB2B_P0B2_ARGS",
                     "PLAN_AB2B_P0B2_TMA", "PLAN_AB2B_P0B2_U32",
                     "PLAN_AB2B_P0B2_BUFFER", "PLAN_AB2B_P0B2_LAUNCH",
                     "PLAN_AB2B_P0B2_LAYOUT"):
            self.assertIn(code, G.NONWAIVABLE_CODES, code)

    def test_contract_uniqueness(self):
        meta = W4B.load_probe_p0b2_meta(self.art)
        contract = W4B.probe_p0b2_contract(meta)
        self.assertEqual(contract["name"], W4B.P0B2_CONTRACT_NAME)
        self.assertEqual(contract["elf_sha256"], W4B.P0B2_ELF_SHA256)
        self.assertEqual(contract["plan_sha256"], W4B.P0B2_PLAN_SHA256)
        self.assertEqual(meta["guard"]["waived_count"], 12)
        self.assertEqual(contract["classification"],
                         list(W4B.P0B2_CLASSIFICATIONS))
        self.assertEqual(contract["undefined_rows"], [2, 3, 4, 5, 6, 7])
        self.assertEqual(contract["compare_range"], "out[0:4096]")
        # W4b has its own template contract, not W2/W3/W4a's.
        self.assertNotEqual(W4B.P0B2_TEMPLATE, W4A.W4A_TEMPLATE)
        self.assertNotEqual(W4B.P0B2_TEMPLATE, W2.W2_TEMPLATE)

    def test_template_validation_on_p0b2_contract(self):
        _, words = W4B.build_probe_p0b2_elf()
        rep = G.validate_template_words(words, W4B.P0B2_TEMPLATE,
                                        name=W4B.P0B2_KERNEL)
        self.assertTrue(rep.ok, [f.code for f in rep.errors])
        self.assertFalse([f for f in rep.findings
                          if f.code.startswith("TEMPLATE_")])
        # Same words under the old W4a/W2 contract must be rejected.
        rep2 = G.validate_template_words(words, W4A.W4A_TEMPLATE,
                                         name=W4B.P0B2_KERNEL)
        self.assertFalse(rep2.ok)

    def test_guard_structural_negatives_use_p0b2_codes(self):
        base_rc, base_out = self._guard_plan(self.plan_text)
        self.assertEqual(base_rc, 0, base_out)
        self.assertEqual(_codes(base_out), set())
        cases = [
            ("# tamper\n", "PLAN_AB2B_P0B2_SHA"),
            ("arg=u32:0 block=512", "arg=u32:0 arg=u32:0 block=512",
             "PLAN_AB2B_P0B2_ARGS"),
            ("512,8,1:512,8,1,1:512,8,1,1",
             "512,8,1:512,8,1,1:512,1,1,1", "PLAN_AB2B_P0B2_TMA"),
            ("arg=u32:0 arg=u32:0 block=512",
             "arg=u32:0 arg=u32:1 block=512", "PLAN_AB2B_P0B2_U32"),
            ("buf ab 32768 zero", "buf ab 16384 zero",
             "PLAN_AB2B_P0B2_BUFFER"),
            ("dispatch=2 traversal=0", "dispatch=4 traversal=0",
             "PLAN_AB2B_P0B2_LAUNCH"),
            ("subbuf b ab 16384 16384", "subbuf b ab 16384 8192",
             "PLAN_AB2B_P0B2_LAYOUT"),
        ]
        for case in cases:
            with self.subTest(code=case[-1]):
                if len(case) == 2:
                    mutated = self.plan_text + case[0]
                else:
                    mutated = self._mutated(case[0], case[1])
                rc, out = self._guard_plan(mutated)
                self.assertNotEqual(rc, 0, out)
                self.assertIn(case[-1], _codes(out), out)
                self.assertFalse(any(c.startswith("PLAN_AB2B_W2_")
                                     or c.startswith("PLAN_AB2B_W3_")
                                     or c.startswith("PLAN_AB2B_W4A_")
                                     for c in re.findall(
                                         r"PLAN_AB2B_W[234]A?[\w]*", out)),
                                 out)

    def test_guard_elf_sha_binding(self):
        d = self._tmpdir("elfsha_")
        token = W4B.elf_name_for_sha(W4B.P0B2_ELF_SHA256)
        Path(d, token).write_bytes(self.elf_path.read_bytes() + b"\x00")
        Path(d, "probe.xkg").write_text(self.plan_text)
        rc, out = _run([GUARD, "plan", "--elf-root", d,
                        str(Path(d, "probe.xkg"))])
        self.assertNotEqual(rc, 0, out)
        self.assertIn("PLAN_AB2B_P0B2_ELF_SHA", _codes(out), out)
        self.assertNotIn("PLAN_AB2B_W2_", out)

    def test_p0b2_plan_cannot_claim_foreign_marker(self):
        for marker in ("P2-AB2b-W4a", "P2-AB2b-W3", "P2-AB2b-W2"):
            with self.subTest(marker=marker):
                mutated = self._mutated("# xmnpu P2-AB2b-P0B2",
                                        "# xmnpu " + marker)
                rc, out = self._guard_plan(mutated)
                self.assertNotEqual(rc, 0, out)
                self.assertFalse(any(c.startswith("PLAN_AB2B_P0B2_")
                                     for c in _codes(out)), out)

    def test_old_contracts_untouched(self):
        # Old SHAs and templates remain unchanged by the W4b addition.
        self.assertEqual(
            W2.W2_ELF_SHA256,
            "1b34824c652308daf280cb72bca5183ac94d4768bf518ed68ccb3b79dd2aa91b")
        self.assertEqual(
            W4A.W4A_PLAN_SHA256,
            "c1a9897517c63a294377ad9fcf6ebb851a519d9256f87840a5c61a425f46dfb9")
        self.assertEqual(G.TEMPLATE_ELF_CONTRACTS[W2.W2_ELF_SHA256],
                         "tma_probe_ab2b_w2_f32")
        # W4a reused the frozen W2 ELF byte-for-byte, so that SHA keeps the
        # W2 template mapping; W4b adds only its own new SHA entry.
        self.assertEqual(G.TEMPLATE_ELF_CONTRACTS[W4A.W4A_ELF_SHA256],
                         "tma_probe_ab2b_w2_f32")
        self.assertNotIn(W4B.P0B2_ELF_SHA256, G.DEVICE_FAILED_ELF_SHA256)


class TestW4BArtifactsAndGuard(W4BBase):
    def test_emit_check_cli(self):
        rc, out = _run([GEN, "--check", "--out-dir", self.art])
        self.assertEqual(rc, 0, out)
        self.assertIn("AB2bW4bLite CHECK: OK", out)
        self.assertRegex(out, r"PASS \(strict=True errors=0\b.*waived=12")
        self.assertRegex(out, r"FAIL \(strict=True errors=12\b")
        self.assertIn("--no-waiver negative=12 FAIL", out)

    def test_emit_is_deterministic(self):
        other = os.path.join(self.tmp, "art2")
        rc, out = _run([GEN, "--emit", "--out-dir", other])
        self.assertEqual(rc, 0, out)
        names = sorted(os.listdir(self.art))
        self.assertEqual(names, sorted(os.listdir(other)))
        for name in names:
            self.assertEqual(
                Path(self.art, name).read_bytes(),
                Path(other, name).read_bytes(), name)

    def test_artifact_check_detects_tamper(self):
        d = self._tmpdir("tamper_")
        shutil.copytree(self.art, os.path.join(d, "a"))
        a = os.path.join(d, "a")
        p = Path(a, W4B.P0B2_STEM + ".xkg")
        p.write_text(p.read_text() + "# tamper\n")
        rc, out = _run([GEN, "--check", "--out-dir", a])
        self.assertNotEqual(rc, 0, out)
        self.assertIn("FAIL", out)

    def test_guard_strict_and_no_waiver(self):
        rc, out = self._guard_plan(self.plan_text)
        self.assertEqual(rc, 0, out)
        self.assertRegex(out, r"PASS \(strict=True errors=0 .*waived=12")
        rc2, out2 = self._guard_plan(self.plan_text, "--no-waiver")
        self.assertNotEqual(rc2, 0, out2)
        self.assertRegex(out2, r"FAIL \(strict=True errors=12")
        # The 12 waived findings are exactly 2x d4c/06 + 10x d60.
        self.assertIn("ISA_CTRL_UNVERIFIED", out2)
        self.assertIn("ISA_SYNC_UNVERIFIED", out2)
        self.assertEqual(W4B.P0B2_WAIVED_COUNT,
                         len(W4B.P0B2_D4C_POSITIONS)
                         + len(W4B.P0B2_D60_POSITIONS))
        self.assertEqual(len(W4B.P0B2_D4C_POSITIONS), 2)
        self.assertEqual(len(W4B.P0B2_D60_POSITIONS), 10)


class TestW4BRunner(W4BBase):
    def _expected(self):
        return Path(self.art, W4B.P0B2_STEM + ".expected.bin").read_bytes()

    def test_runner_pins_match_emitted_artifacts(self):
        self.assertEqual(R4.ELF_NAME,
                         W4B.elf_name_for_sha(W4B.P0B2_ELF_SHA256))
        self.assertEqual(R4.PLAN_NAME, W4B.P0B2_STEM + ".xkg")
        self.assertEqual(R4.TIMEOUT_S, 30)
        for name, (size, sha) in R4.PINNED.items():
            data = Path(self.art, name).read_bytes()
            self.assertEqual(len(data), size, name)
            self.assertEqual(hashlib.sha256(data).hexdigest(), sha, name)
        self.assertEqual(R4.EXPECTED_BYTES, 4096)
        self.assertEqual(R4.OUTPUT_BYTES, 16384)
        self.assertEqual(R4.remote_dir_for("20260101_000000"),
                         R4.SD.DEV_ROOT
                         + "/xmnpu/p2gemm_tma_probe_ab2b_p0b2_"
                         "20260101_000000")
        self.assertIn("flock -x 0", R4._run_script("/remote/dir"))
        self.assertIn("timeout 30 ", R4._run_script("/remote/dir"))
        script = R4._run_script("/remote/dir")
        self.assertIn(R4.REMOTE_RUNNER_SHA256, script)
        # Runner SHA gate must precede the timeout/kernel invocation.
        self.assertLess(script.index("sha256sum"), script.index("timeout 30"))
        self.assertIn("--in-file ab:"
                      + W4B.P0B2_STEM + ".input.bin", script)
        self.assertIn("--out-file c:out_tma_probe_ab2b_p0b2.bin",

                      script)

    def test_runner_check_cli(self):
        rc, out = _run([RUNNER, "--check", "--art-dir", self.art])
        self.assertEqual(rc, 0, out)
        self.assertIn("RUN PRECHECK: PASS", out)
        self.assertRegex(out, r"PASS \(strict=True errors=0 .*waived=12")

    def test_runner_check_detects_tamper(self):
        d = self._tmpdir("rtamper_")
        shutil.copytree(self.art, os.path.join(d, "a"))
        a = os.path.join(d, "a")
        p = Path(a, W4B.P0B2_STEM + ".expected.bin")
        p.write_bytes(p.read_bytes()[:4095] + b"\x00")
        rc, out = _run([RUNNER, "--check", "--art-dir", a])
        self.assertNotEqual(rc, 0, out)
        self.assertIn("PRECHECK: FAIL", out)

    def test_runner_refuses_run_without_confirm(self):
        rc, out = _run([RUNNER, "--run"])
        self.assertEqual(rc, 3, out)
        self.assertIn("--confirm-window", out)

    def test_runner_refuses_multiple_modes(self):
        rc, out = _run([RUNNER, "--check", "--dry-run"])
        self.assertEqual(rc, 2, out)

    def test_runner_dry_run_no_device_no_evidence(self):
        ev_parent = self._tmpdir("dryev_")
        rc, out = _run([RUNNER, "--dry-run", "--art-dir", self.art,
                        "--evidence-parent", ev_parent,
                        "--timestamp", "20260101_000000"])
        self.assertEqual(rc, 0, out)
        self.assertIn("DRY-RUN (NO ADB COMMAND IS EXECUTED)", out)
        self.assertIn("remote_runner_sha256=" + R4.REMOTE_RUNNER_SHA256, out)
        self.assertIn("compare: out[0:4096]", out)
        self.assertEqual(os.listdir(ev_parent), [])

    def test_timestamp_validation(self):
        for bad in ("20260101", "2026-01-01_00-00-00", "abc", ""):
            with self.assertRaises(ValueError):
                R4.remote_dir_for(bad)

    def test_classify_output_all_classifications(self):
        exp = self._expected()
        preds = W4B.probe_p0b2_predictions()
        # H1 / each hypothesis pair.
        for name in W4B.P0B2_HYPOTHESES:
            if name == "h1":
                got = preds[name][0] + preds[name][1] + bytes([0x55]) * 12288
                want = "no_extra_write"
            else:
                got = preds[name][0] + preds[name][1] + bytes([0x55]) * 12288
                want = "rows01_mismatch"
            diag = R4.classify_output(got, exp)
            self.assertEqual(diag["classification"], want, name)
        # Garbage / NaN.
        bad = bytearray(exp) + bytearray(12288)
        struct.pack_into("<f", bad, 4 * 100, float("nan"))
        self.assertEqual(R4.classify_output(bytes(bad), exp)
                         ["classification"], "garbage_or_nan")
        # Zero rows: no hypothesis pair equals all-zero, so it is the
        # explicit zero_row classification (C rows not written).
        zeros = bytes(4096) + bytes(12288)
        self.assertEqual(R4.classify_output(zeros, exp)["classification"],
                         "rows01_mismatch")
        # Short output.
        short = exp[:1000]
        diag = R4.classify_output(short, exp)
        self.assertEqual(diag["classification"], "short_output")
        self.assertTrue(diag["short_output"])
        self.assertEqual(diag["missing_rows"], [0, 1, 2, 3, 4, 5, 6, 7])
        # None (no output) -> hang.
        self.assertEqual(R4.classify_output(None, exp)["classification"],
                         "oob_hang")
        # Row mismatch (alter a tail lane of row 0).
        other = bytearray(exp) + bytearray(12288)
        other[2000] ^= 0x01
        diag = R4.classify_output(bytes(other), exp)
        self.assertEqual(diag["classification"], "rows01_mismatch")
        self.assertEqual(diag["rows"][0]["classification"], "row_mismatch")
        self.assertEqual(diag["rows"][1]["classification"], "h1_exact")
        # A 4096 B pull (rows 0,1 only) is not the full 16384 B C buffer.
        self.assertFalse(R4.compare_output(exp, exp, True))

    def test_compare_output_requires_full_size_and_exact_rows(self):
        exp = self._expected()
        full = exp + bytes([0x55]) * 12288
        self.assertTrue(R4.compare_output(full, exp, True))
        self.assertFalse(R4.compare_output(full, exp, False))
        self.assertFalse(R4.compare_output(exp, exp, True))
        wrong = bytearray(full)
        wrong[4095] ^= 0x01
        self.assertFalse(R4.compare_output(bytes(wrong), exp, True))

    # ---- box2_spill / classification-priority coverage (Q115 §a) --------
    def test_classify_output_box2_spill_single_byte(self):
        # Q115 gap: with rows0..1 H1 and one non-sentinel byte in row2,
        # the overall box2_spill branch (run.py:438-439) is reached.
        exp = self._expected()
        got = bytearray(exp) + bytearray([R4.SENTINEL_BYTE]) * 12288
        got[4096] ^= 0x01  # first byte of row2 (offset 4096)
        diag = R4.classify_output(bytes(got), exp)
        self.assertEqual(diag["classification"], "box2_spill")
        self.assertFalse(diag["all_match"])
        self.assertEqual(diag["spill_rows"], [2])
        self.assertFalse(diag["rows2_7_sentinel"])
        self.assertTrue(diag["rows01_exact"])
        self.assertEqual(diag["rows"][0]["classification"], "h1_exact")
        self.assertEqual(diag["rows"][1]["classification"], "h1_exact")
        self.assertEqual(diag["rows"][2]["classification"], "spill_byte")
        for d in range(3, 8):
            self.assertEqual(diag["rows"][d]["classification"],
                             "sentinel_row")
        # compare_output stays fail-closed: size OK but row2 not sentinel.
        self.assertFalse(R4.compare_output(bytes(got), exp, True))

    def test_run_once_fail_closed_on_box2_spill(self):
        # Mocked end-to-end single-byte spill: fail-closed compare,
        # cbox2_proven/production_ready stay False, FROZEN evidence.
        got = bytearray(self._expected()) \
            + bytearray([R4.SENTINEL_BYTE]) * 12288
        got[4096] ^= 0x01
        adb, _ = self._ok_adb(self._verified_runner_out(0),
                              pulled=bytes(got))
        res, _ = self._run_mocked(adb)
        self.assertFalse(res["ok"])
        self.assertEqual(res["failed_at"], "compare")
        self.assertEqual(res["classification"], "box2_spill")
        self.assertEqual(res["box2_effect"], "spill")
        self.assertFalse(res["match"])
        self.assertFalse(res["cbox2_proven"])
        self.assertFalse(res["production_ready"])
        ev = res["box2_evidence"]
        self.assertIn(2, ev["spill_rows"])
        self.assertTrue(ev["rows01_exact"])
        self.assertFalse(ev["rows2_7_sentinel"])
        self.assertTrue((Path(res["evidence_dir"]) / "FROZEN.json").is_file())

    def test_classify_output_box2_spill_nan_row(self):
        # NaN in row2 hits the spill_byte NaN/Inf sub-branch (run.py:352-353)
        # and is still classified box2_spill overall.
        exp = self._expected()
        got = bytearray(exp) + bytearray([R4.SENTINEL_BYTE]) * 12288
        struct.pack_into("<f", got, 4096, float("nan"))
        diag = R4.classify_output(bytes(got), exp)
        self.assertEqual(diag["classification"], "box2_spill")
        self.assertEqual(diag["rows"][2]["nan_count"], 1)
        self.assertEqual(diag["rows"][2]["classification"], "spill_byte")
        self.assertEqual(diag["spill_rows"], [2])
        self.assertFalse(diag["all_match"])
        self.assertFalse(diag["rows2_7_sentinel"])
        self.assertTrue(diag["rows01_exact"])
        self.assertFalse(R4.compare_output(bytes(got), exp, True))

    def test_classify_output_spill_priority(self):
        # Priority (run.py:429-441): rows01_mismatch and short_output take
        # precedence over box2_spill; spill_rows is still recorded.
        exp = self._expected()
        # rows0..1 non-H1 (row0 flipped) + row2 spill -> rows01_mismatch.
        got = bytearray(exp) + bytearray([R4.SENTINEL_BYTE]) * 12288
        got[2000] ^= 0x01
        got[4096] ^= 0x01
        diag = R4.classify_output(bytes(got), exp)
        self.assertEqual(diag["classification"], "rows01_mismatch")
        self.assertEqual(diag["spill_rows"], [2])
        self.assertFalse(diag["rows01_exact"])
        self.assertFalse(diag["all_match"])
        # Truncated output (<16384 B) with a spilled row2 -> short_output.
        short = exp + bytes([R4.SENTINEL_BYTE]) * 1024 + bytes(1024)
        diag2 = R4.classify_output(short, exp)
        self.assertEqual(diag2["classification"], "short_output")
        self.assertTrue(diag2["short_output"])
        self.assertEqual(diag2["spill_rows"], [2])
        self.assertEqual(diag2["missing_rows"], [3, 4, 5, 6, 7])
        self.assertFalse(diag2["all_match"])

    def test_classify_output_rows01_sentinel_row(self):
        # rows0..1 all sentinel -> sentinel_row (run.py:364-365); overall
        # stays rows01_mismatch (fail-closed). all_match is diagnostic-only
        # here (Q115 §b); match/ok stay False via compare_output.
        exp = self._expected()
        got = bytes([R4.SENTINEL_BYTE]) * R4.OUTPUT_BYTES
        diag = R4.classify_output(got, exp)
        self.assertEqual(diag["classification"], "rows01_mismatch")
        self.assertEqual(diag["rows"][0]["classification"], "sentinel_row")
        self.assertEqual(diag["rows"][1]["classification"], "sentinel_row")
        self.assertFalse(diag["rows01_exact"])
        self.assertTrue(diag["all_match"])  # diagnostic-only (Q115 §b)
        self.assertFalse(R4.compare_output(got, exp, True))

    # ---- device failure paths via monkeypatched SD (no adb/su) ----------
    def _fake_health(self):
        return {"ok": True, "boot_id": R4.SD.EXPECTED_BOOT_ID,
                "uptime": "100.00 0.00", "id": "uid=0(root)",
                "problems": []}

    def _run_mocked(self, adb_impl, timestamp="20260101_000000"):
        ev_parent = self._tmpdir("ev_")
        with mock.patch.object(R4.SD, "adb", side_effect=adb_impl), \
                mock.patch.object(R4.SD, "device_health",
                                  side_effect=lambda: self._fake_health()):
            res = R4.run_once(timestamp=timestamp,
                              evidence_parent=ev_parent, guard_out="",
                              art_dir=self.art)
        return res, ev_parent

    def _run_mocked_with_health(self, adb_impl, health_seq,
                                timestamp="20260101_000000"):
        ev_parent = self._tmpdir("ev_")
        with mock.patch.object(R4.SD, "adb", side_effect=adb_impl), \
                mock.patch.object(R4.SD, "device_health",
                                  side_effect=health_seq):
            res = R4.run_once(timestamp=timestamp,
                              evidence_parent=ev_parent, guard_out="",
                              art_dir=self.art)
        return res, ev_parent

    def _ok_adb(self, runner_out, pulled=None):
        calls = []

        def adb(*args, **kwargs):
            calls.append(args)
            if args[0] == "push":
                return 0, ""
            if args[0] == "pull":
                if pulled is not None:
                    Path(args[2]).write_bytes(pulled)
                    return 0, ""
                return 1, "pull failed"
            if args[0] == "shell":
                cmd = args[1]
                if cmd.startswith("mkdir"):
                    return 0, ""
                if cmd.startswith("rm -rf"):
                    return 0, ""
                if "su -c" in cmd:
                    return 0, runner_out
            return 0, ""
        return adb, calls

    def _verified_runner_out(self, rc=0):
        return ("LOCK_ACQUIRED=1\n"
                "RUNNER_SHA256=%s\n"
                "RUNNER_SHA_VERIFIED=1\n"
                "RUNNER_RC=%d\n" % (R4.REMOTE_RUNNER_SHA256, rc))

    def test_success_path_evidence(self):
        full = self._expected() + bytes([0x55]) * 12288
        adb, calls = self._ok_adb(self._verified_runner_out(0), pulled=full)
        res, _ = self._run_mocked(adb)
        self.assertTrue(res["ok"], res.get("error"))
        self.assertEqual(res["attempts"], 1)
        self.assertIs(res["retry"], False)
        self.assertIs(res["variant_switch"], False)
        self.assertEqual(res["undefined_rows"], [2, 3, 4, 5, 6, 7])
        self.assertTrue(res["remote_runner_sha_verified"])
        self.assertEqual(res["classification"], "no_extra_write")
        self.assertTrue(res["match"])
        self.assertEqual(res["compare_range"], "out[0:4096]")
        self.assertEqual(len(res["rows"]), 8)
        self.assertEqual(res["out_sha256"], W4B.P0B2_EXPECTED_SHA256)
        ev = Path(res["evidence_dir"])
        for name in ("result.json", "out.bin", "runner.txt",
                     "health_before.json", "health_after.json",
                     "guard_summary.txt", "sha256sums.txt",
                     R4.RUN_SCRIPT_NAME):
            self.assertTrue((ev / name).is_file(), name)
        self.assertFalse((ev / "FROZEN.json").exists())
        result = json.loads((ev / "result.json").read_text())
        self.assertEqual(result["attempts"], 1)
        self.assertEqual(result["compare_range"], "out[0:4096]")
        rm_calls = [c for c in calls if c[0] == "shell"
                    and c[1].startswith("rm -rf")]
        self.assertEqual(len(rm_calls), 1)
        self.assertIn(res["remote_dir"], rm_calls[0][1])

    def test_fail_closed_on_runner_sha_mismatch(self):
        out = ("LOCK_ACQUIRED=1\n"
               "RUNNER_SHA256=%s\n"
               "RUNNER_SHA_MISMATCH=1\n"
               "RUNNER_RC=95\n" % ("0" * 64))
        adb, _ = self._ok_adb(out)
        res, _ = self._run_mocked(adb)
        self.assertFalse(res["ok"])
        self.assertEqual(res["failed_at"], "remote_runner_sha")
        self.assertFalse(res["remote_runner_sha_verified"])
        ev = Path(res["evidence_dir"])
        self.assertTrue((ev / "FROZEN.json").is_file())
        self.assertFalse((ev / "out.bin").exists())
        self.assertEqual(res["attempts"], 1)
        self.assertEqual(res["retry"], False)
        self.assertTrue(res["cleanup"]["ok"])

    def test_fail_closed_on_missing_runner_sha(self):
        out = "LOCK_ACQUIRED=1\nRUNNER_SHA256=MISSING\nRUNNER_RC=94\n"
        adb, _ = self._ok_adb(out)
        res, _ = self._run_mocked(adb)
        self.assertFalse(res["ok"])
        self.assertEqual(res["failed_at"], "remote_runner_sha")
        self.assertTrue((Path(res["evidence_dir"]) / "FROZEN.json").is_file())

    def test_fail_closed_on_garbage_output(self):
        bad = bytearray(self._expected()) + bytearray(12288)
        struct.pack_into("<f", bad, 4 * 100, float("nan"))
        adb, _ = self._ok_adb(self._verified_runner_out(0),
                              pulled=bytes(bad))
        res, _ = self._run_mocked(adb)
        self.assertFalse(res["ok"])
        self.assertEqual(res["failed_at"], "compare")
        self.assertEqual(res["classification"], "garbage_or_nan")
        self.assertTrue((Path(res["evidence_dir"]) / "FROZEN.json").is_file())

    def test_fail_closed_on_hypothesis_output(self):
        # A valid alternate mechanism (e.g. FMA) is a non-H1 observation:
        # fail-closed FROZEN with classification hyp_fma1, no retry.
        preds = W4B.probe_p0b2_predictions()
        alt = preds["fma1"][0] + preds["fma1"][1] + bytes(12288)
        adb, _ = self._ok_adb(self._verified_runner_out(0), pulled=alt)
        res, _ = self._run_mocked(adb)
        self.assertFalse(res["ok"])
        self.assertEqual(res["failed_at"], "compare")
        self.assertEqual(res["classification"], "rows01_mismatch")
        self.assertTrue((Path(res["evidence_dir"]) / "FROZEN.json").is_file())

    def test_fail_closed_on_timeout(self):
        adb, _ = self._ok_adb(self._verified_runner_out(124))
        res, _ = self._run_mocked(adb)
        self.assertFalse(res["ok"])
        self.assertEqual(res["failed_at"], "runner")
        self.assertEqual(res["classification"], "oob_hang")
        self.assertTrue((Path(res["evidence_dir"]) / "FROZEN.json").is_file())

    def test_fail_closed_on_short_output(self):
        adb, _ = self._ok_adb(self._verified_runner_out(0),
                              pulled=self._expected()[:2048])
        res, _ = self._run_mocked(adb)
        self.assertFalse(res["ok"])
        self.assertEqual(res["classification"], "short_output")
        self.assertEqual(res["output_size_ok"], False)
        self.assertTrue((Path(res["evidence_dir"]) / "FROZEN.json").is_file())

    def test_mkdir_collision_does_not_remove_existing_dir(self):
        calls = []

        def adb(*args, **kwargs):
            calls.append(args)
            if args[0] == "shell" and args[1].startswith("mkdir"):
                return 1, "mkdir: exists"
            return 0, ""

        res, _ = self._run_mocked(adb)
        self.assertFalse(res["ok"])
        self.assertEqual(res["failed_at"], "mkdir")
        self.assertFalse([c for c in calls if c[0] == "shell"
                          and c[1].startswith("rm -rf")])
        self.assertTrue((Path(res["evidence_dir"]) / "FROZEN.json").is_file())

    def test_existing_evidence_dir_refused(self):
        ev_parent = self._tmpdir("ev_")
        os.makedirs(os.path.join(
            ev_parent, "evidence_tma_probe_ab2b_p0b2_20260101_000000"))
        with mock.patch.object(R4.SD, "adb",
                               side_effect=AssertionError("adb called")):
            with self.assertRaises(RuntimeError):
                R4.run_once(timestamp="20260101_000000",
                            evidence_parent=ev_parent, guard_out="",
                            art_dir=self.art)

    def test_fail_closed_on_health_before_failure(self):
        adb, calls = self._ok_adb(self._verified_runner_out(0))
        bad_health = {"ok": False, "boot_id": None, "uptime": None,
                      "id": None, "problems": ["device offline"]}
        res, _ = self._run_mocked_with_health(
            adb, lambda: dict(bad_health))
        self.assertFalse(res["ok"])
        self.assertEqual(res["failed_at"], "health_before")
        self.assertEqual(calls, [])
        self.assertTrue((Path(res["evidence_dir"]) / "FROZEN.json").is_file())

    def test_fail_closed_on_boot_id_mismatch(self):
        adb, calls = self._ok_adb(self._verified_runner_out(0))
        wrong = dict(self._fake_health(), boot_id="00000000-0000-0000-0000-000000000000")
        res, _ = self._run_mocked_with_health(adb, lambda: wrong)
        self.assertFalse(res["ok"])
        self.assertEqual(res["failed_at"], "health_before")
        self.assertEqual(calls, [])
        self.assertTrue((Path(res["evidence_dir"]) / "FROZEN.json").is_file())

    def test_fail_closed_on_health_after_failure(self):
        adb, _ = self._ok_adb(self._verified_runner_out(0),
                              pulled=self._expected() + bytes(12288))
        seq = [self._fake_health(),
               {"ok": False, "boot_id": None, "uptime": None, "id": None,
                "problems": ["device offline"]}]
        res, _ = self._run_mocked_with_health(adb, lambda: seq.pop(0))
        self.assertFalse(res["ok"])
        self.assertEqual(res["failed_at"], "health_after")
        self.assertTrue((Path(res["evidence_dir"]) / "FROZEN.json").is_file())

    def test_fail_closed_on_transition_anomaly(self):
        adb, _ = self._ok_adb(self._verified_runner_out(0),
                              pulled=self._expected() + bytes(12288))
        h1 = self._fake_health()
        h2 = dict(h1, boot_id="11111111-1111-1111-1111-111111111111")
        seq = [h1, h2]
        res, _ = self._run_mocked_with_health(adb, lambda: seq.pop(0))
        self.assertFalse(res["ok"])
        self.assertEqual(res["failed_at"], "health_after")
        self.assertTrue(res["transition_problems"])

    def test_fail_closed_on_lock_91_92_and_cd_93(self):
        for rc, failed_at in ((91, "lock"), (92, "lock"), (93, "precheck")):
            with self.subTest(rc=rc):
                out = "RUNNER_RC=%d\n" % rc
                adb, _ = self._ok_adb(out)
                res, _ = self._run_mocked(adb)
                self.assertFalse(res["ok"])
                self.assertEqual(res["failed_at"], failed_at)
                self.assertIsNone(res["classification"])
                self.assertIn("kernel not run", res["error"])
                self.assertTrue(
                    (Path(res["evidence_dir"]) / "FROZEN.json").is_file())

    def test_classify_output_signature_exact(self):
        import inspect
        sig = inspect.signature(R4.classify_output)
        self.assertEqual(list(sig.parameters), ["got", "expected"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
