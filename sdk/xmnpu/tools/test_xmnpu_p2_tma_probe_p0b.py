#!/usr/bin/env python3
"""Offline tests for P2-AB2b-P0B (C TMA box rows=2, plan-only probe).

Host-only.  Never invokes adb/su and never runs ``--run`` against a device;
device failure paths are covered with monkeypatched ``SD.adb`` /
``SD.device_health`` so no adb/su process is ever started.  Run:

    tools/mlvenv/bin/python tools/test_xmnpu_p2_tma_probe_p0b.py -v

Why rows1..7 are expected zero/unwritten even though the plan asks C box2:
C_SETUP/f10 (0x1006) and the C window immediate (0x4000/0x4800) are carried
by the unchanged B8 ELF; only the plan C TMA P1/P3 box rows change 1 -> 2.
If C_SETUP still behaves as box1, only row0 is written and rows1..7 remain
zero.  If rows1..7 become nonzero, the probe has evidence that box2 (or a
write outside the declared window) is honored, and the contract must be
revised before reuse.  Row0 must stay exact because A/B/K/launch, C_SETUP,
f10 and the window base are unchanged.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shlex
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
import xmnpu_p2_tma_probe_ab2b as B8  # noqa: E402
import xmnpu_p2_tma_probe_p0b as P0B  # noqa: E402
import xmnpu_p2_tma_probe_p0b_run as R0  # noqa: E402

GUARD = str(TOOLS / "xmnpu_guard.py")
GEN = str(TOOLS / "xmnpu_p2_tma_probe_p0b.py")
RUNNER = str(TOOLS / "xmnpu_p2_tma_probe_p0b_run.py")
ROW_BYTES = 2048
OUTPUT_BYTES = 16384


def _run(args, timeout=300):
    cp = subprocess.run([sys.executable, *args], capture_output=True,
                        text=True, timeout=timeout)
    return cp.returncode, (cp.stdout or "") + (cp.stderr or "")


def _codes(out: str) -> set[str]:
    return set(re.findall(r"PLAN_AB2B_P0B_[A-Z0-9_]+", out))


def _sem_lines(plan: str) -> list[str]:
    return [ln for ln in plan.splitlines()
            if ln.strip() and not ln.lstrip().startswith("#")]


class P0BBase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix="p0b_test_")
        cls.art = os.path.join(cls.tmp, "art")
        rc, out = _run([GEN, "--emit", "--out-dir", cls.art])
        if rc != 0:
            raise AssertionError("emit failed: %s\n%s" % (rc, out))
        cls.plan_text = Path(cls.art, P0B.P0B_STEM + ".xkg").read_text()
        cls.b8_plan_text = B8.gen_probe_ab2b_plan(
            B8.elf_name_for_sha(B8.AB2B_ELF_SHA256))
        cls.elf_bytes = B8.build_probe_ab2b_elf()[0]
        cls.input_bytes = B8.make_probe_ab2b_input()
        cls.expected_bytes = P0B.build_probe_p0b_variant()[2]

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def _tmpdir(self, name=""):
        return tempfile.mkdtemp(prefix=name, dir=self.tmp)

    def _plan_dir(self, plan_text, elf_bytes=None):
        d = self._tmpdir("plan_")
        Path(d, P0B.P0B_ELF_TOKEN).write_bytes(
            self.elf_bytes if elf_bytes is None else elf_bytes)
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


class TestP0BContract(P0BBase):
    def test_constants_and_geometry(self):
        self.assertEqual(P0B.P0B_ELF_SHA256, B8.AB2B_ELF_SHA256)
        self.assertEqual(
            P0B.P0B_ELF_SHA256,
            "2c789098ea1b94cd174f97aa15aa2fc6bd6bbe73ae1b1461511c4b09fec50018")
        self.assertEqual(P0B.P0B_KERNEL, "ProbeAb2bB8M8K8N512F32")
        self.assertEqual(P0B.P0B_WORDS, 192)
        self.assertEqual(P0B.P0B_DISPATCH, 1)
        self.assertEqual(P0B.P0B_K, 8)
        self.assertEqual(P0B.P0B_C_BOX_ROWS, 2)
        self.assertEqual(P0B.P0B_C_BOX_BYTES, 0x1000)
        self.assertEqual(P0B.P0B_C_BOX_END, 0x5000)
        self.assertEqual(P0B.P0B_C_WINDOW_START, 0x4000)
        self.assertEqual(P0B.P0B_C_WINDOW_END, 0x4800)
        self.assertEqual(P0B.P0B_C_F10, 0x1006)
        self.assertEqual(P0B.P0B_B_WINDOW_START, 0x8000)
        self.assertEqual(P0B.P0B_B_WINDOW_END, 0xC000)
        self.assertEqual((P0B.P0B_A_WINDOW_START, P0B.P0B_A_WINDOW_END),
                         (0, 0x800))
        self.assertEqual(P0B.P0B_INPUT_BYTES, 32768)
        self.assertEqual(P0B.P0B_EXPECTED_BYTES, 2048)
        self.assertEqual(P0B.P0B_COMPARE_BYTES, 2048)
        self.assertEqual(P0B.P0B_OUTPUT_BYTES, 16384)
        self.assertEqual(P0B.P0B_CONTRACT_ROWS, (0,))
        self.assertEqual(P0B.P0B_UNDEFINED_ROWS, (1, 2, 3, 4, 5, 6, 7))
        self.assertEqual(P0B.P0B_EXPECTED_ZERO_ROWS, (1, 2, 3, 4, 5, 6, 7))
        self.assertEqual(P0B.check_probe_p0b_geometry(), [])
        self.assertEqual(P0B.P0B_MARKER, "P2-AB2b-P0B")
        self.assertNotEqual(P0B.P0B_PLAN_SHA256, B8.AB2B_PLAN_SHA256)
        self.assertEqual(
            P0B.P0B_PLAN_SHA256,
            "610d21f88cbad3f79978d5d6be8f1f9188e136488bdcc361e92e47069826993e")

    def test_plan_diff_is_only_c_tma_arg(self):
        self.assertEqual(self.plan_text,
                         P0B.gen_probe_p0b_plan(P0B.P0B_ELF_TOKEN))
        self.assertEqual(P0B.derive_probe_p0b_plan(self.b8_plan_text),
                         self.plan_text)
        self.assertEqual(hashlib.sha256(
            self.plan_text.encode()).hexdigest(), P0B.P0B_PLAN_SHA256)
        self.assertEqual(P0B.check_probe_p0b_plan(self.plan_text), [])
        self.assertIn("P2-AB2b-P0B", self.plan_text)
        self.assertNotIn("P2-AB2b-B8", self.plan_text)
        self.assertEqual(len(self.plan_text.splitlines()), 11)
        b8_sem = _sem_lines(self.b8_plan_text)
        p0_sem = _sem_lines(self.plan_text)
        self.assertEqual(len(p0_sem), 5)
        diff = [(a, b) for a, b in zip(b8_sem, p0_sem) if a != b]
        self.assertEqual(len(diff), 1, diff)
        old, new = diff[0]
        self.assertIn(
            "arg=tma:c:3:2:512,1,1:512,8,1,1:512,1,1,1", old)
        self.assertIn(
            "arg=tma:c:3:2:512,2,1:512,8,1,1:512,2,1,1", new)
        self.assertIn("arg=tma:a:3:0:512,1,1:512,8,1,1:512,1,1,1", new)
        self.assertIn("arg=tma:b:3:1:512,8,1:512,8,1,1:512,8,1,1", new)
        self.assertIn("dispatch=1 traversal=0 shared=0x20000", new)

    def test_elf_input_expected_reused_byte_for_byte(self):
        elfb, xb, yb, plan, _ = P0B.build_probe_p0b_variant()
        b8_elfb, b8_xb, b8_yb, _, _ = B8.build_probe_ab2b_variant()
        self.assertEqual(elfb, b8_elfb)
        self.assertEqual(xb, b8_xb)
        self.assertEqual(yb, b8_yb)
        self.assertEqual(len(elfb), 3168)
        self.assertEqual(hashlib.sha256(elfb).hexdigest(),
                         P0B.P0B_ELF_SHA256)
        self.assertEqual(len(xb), 32768)
        self.assertEqual(hashlib.sha256(xb).hexdigest(),
                         P0B.P0B_INPUT_SHA256)
        self.assertEqual(len(yb), 2048)
        self.assertEqual(hashlib.sha256(yb).hexdigest(),
                         P0B.P0B_EXPECTED_SHA256)
        self.assertEqual(
            P0B.P0B_INPUT_SHA256,
            "b1e6cee6d7284a089a82b41896b34fd351e2f2af513752c9bf73343051d613b0")
        self.assertEqual(
            P0B.P0B_EXPECTED_SHA256,
            "0f858de63d1e6c7cd0c4294899d6afb66ebd4ce7bfd36e3b058c5d39871173f2")
        self.assertEqual(Path(self.art, P0B.P0B_ELF_TOKEN).read_bytes(), elfb)
        self.assertEqual(Path(self.art, P0B.P0B_STEM + ".xkg").read_text(),
                         plan)
        self.assertEqual(Path(self.art, P0B.P0B_STEM + ".input.bin")
                         .read_bytes(), xb)
        self.assertEqual(Path(self.art, P0B.P0B_STEM + ".expected.bin")
                         .read_bytes(), yb)

    def test_row0_only_contract_and_expected_oracle(self):
        x = self.input_bytes
        row0 = B8.simulate_probe_ab2b(x).astype("<f4").tobytes()
        self.assertEqual(len(row0), ROW_BYTES)
        self.assertEqual(row0, self.expected_bytes)
        self.assertEqual(self.expected_bytes, self.expected_bytes[:2048])
        # rows1..7 are not in the expected file: contract compares row0 only.
        self.assertEqual(P0B.P0B_CONTRACT_ROWS, (0,))
        self.assertEqual(P0B.P0B_UNDEFINED_ROWS, (1, 2, 3, 4, 5, 6, 7))
        self.assertEqual(P0B.P0B_COMPARE_BYTES, 2048)
        self.assertEqual(P0B.P0B_OUTPUT_BYTES, 16384)
        # B8's own expected row0 has the same SHA (same ELF/input/plan A/B).
        self.assertEqual(
            hashlib.sha256(self.expected_bytes).hexdigest(),
            "0f858de63d1e6c7cd0c4294899d6afb66ebd4ce7bfd36e3b058c5d39871173f2")

    def test_contract_uniqueness_and_guard_binding(self):
        self.assertEqual(G.TEMPLATE_ELF_CONTRACTS.get(P0B.P0B_ELF_SHA256),
                         B8.AB2B_TEMPLATE)
        self.assertNotEqual(P0B.P0B_TEMPLATE, B8.AB2B_TEMPLATE)
        self.assertNotEqual(P0B.P0B_CONTRACT_NAME, B8.AB2B_CONTRACT_NAME)
        self.assertIn(P0B.P0B_TEMPLATE, G.TEMPLATE_CONTRACTS)
        self.assertEqual(G.AB2B_P0B_PLAN_SHA256, P0B.P0B_PLAN_SHA256)
        self.assertEqual(G.AB2B_P0B_MARKER, "P2-AB2b-P0B")
        self.assertEqual(G.AB2B_P0B_C_BOX_ROWS, 2)
        self.assertEqual(G.AB2B_P0B_ELF_SHA256, B8.AB2B_ELF_SHA256)
        self.assertIn("PLAN_AB2B_P0B_SHA", G.NONWAIVABLE_CODES)
        self.assertIn("PLAN_AB2B_P0B_LAYOUT", G.NONWAIVABLE_CODES)
        for code in ("SHA", "ELF_SHA", "ARGS", "TMA", "U32", "BUFFER",
                     "LAUNCH", "LAYOUT"):
            self.assertIn("PLAN_AB2B_P0B_" + code, G.NONWAIVABLE_CODES)
        meta = json.loads(Path(self.art, "meta.json").read_text())
        self.assertEqual(P0B.probe_p0b_check_contract_meta(meta), [])
        self.assertIs(meta.get("device_verified"), False)
        contract = P0B.probe_p0b_contract(meta)
        self.assertEqual(contract["name"], P0B.P0B_CONTRACT_NAME)
        self.assertEqual(contract["template"], P0B.P0B_TEMPLATE)
        self.assertEqual(contract["elf_sha256"], P0B.P0B_ELF_SHA256)
        self.assertEqual(contract["plan_sha256"], P0B.P0B_PLAN_SHA256)
        self.assertEqual(contract["marker"], P0B.P0B_MARKER)
        self.assertEqual(contract["compare_bytes"], 2048)
        self.assertEqual(contract["contract_rows"], [0])
        self.assertEqual(contract["undefined_rows"], [1, 2, 3, 4, 5, 6, 7])
        self.assertEqual(contract["expected_zero_rows"],
                         [1, 2, 3, 4, 5, 6, 7])
        self.assertTrue(contract["sha256"]["elf"])

    def test_guard_structural_negatives_use_p0b_codes(self):
        base_rc, base_out = self._guard_plan(self.plan_text)
        self.assertEqual(base_rc, 0, base_out)
        self.assertEqual(_codes(base_out), set())
        cases = [
            ("# tamper\n", "PLAN_AB2B_P0B_SHA", None),
            ("arg=u32:0 block=512", "PLAN_AB2B_P0B_ARGS",
             "arg=u32:0 arg=u32:0 block=512"),
            ("arg=tma:c:3:2:512,2,1:512,8,1,1:512,2,1,1",
             "PLAN_AB2B_P0B_TMA",
             "arg=tma:c:3:2:512,4,1:512,8,1,1:512,4,1,1"),
            ("arg=u32:0 arg=u32:0 arg=u32:0 block=512",
             "PLAN_AB2B_P0B_U32",
             "arg=u32:1 arg=u32:0 arg=u32:0 block=512"),
            ("buf ab 32768 zero", "PLAN_AB2B_P0B_BUFFER",
             "buf ab 16384 zero"),
            ("dispatch=1 traversal=0", "PLAN_AB2B_P0B_LAUNCH",
             "dispatch=2 traversal=0"),
            ("subbuf b ab 16384 16384", "PLAN_AB2B_P0B_LAYOUT",
             "subbuf b ab 16384 8192"),
            ("buf c 16384 zero", "PLAN_AB2B_P0B_LAYOUT",
             "buf c 2048 zero"),
        ]
        for token, code, replacement in cases:
            with self.subTest(code=code):
                if token.startswith("#"):
                    mutated = self.plan_text + token
                else:
                    mutated = self._mutated(token, replacement)
                rc, out = self._guard_plan(mutated)
                self.assertNotEqual(rc, 0, out)
                self.assertIn(code, _codes(out), out)
                self.assertFalse(any(c.startswith("PLAN_AB2B_B8_")
                                     for c in re.findall(
                                         r"PLAN_AB2B_B8_[A-Z0-9_]+", out)),
                                 out)

    def test_guard_elf_tamper_rejected(self):
        # Same plan/name, but the ELF bytes no longer hash to the pinned SHA.
        bad_elf = self.elf_bytes + b"\x00"
        rc, out = self._guard_plan(self.plan_text, elf_dir=self._plan_dir(
            self.plan_text, bad_elf))
        self.assertNotEqual(rc, 0, out)
        self.assertIn("PLAN_AB2B_P0B_ELF_SHA", _codes(out), out)
        # A foreign ELF name in the plan is also rejected.
        foreign = self.plan_text.replace(
            P0B.P0B_ELF_TOKEN, "probe_ProbeAb2bB8M8K8N512F32_deadbeef00.elf")
        rc2, out2 = self._guard_plan(foreign)
        self.assertNotEqual(rc2, 0, out2)
        self.assertTrue("PLAN_AB2B_P0B_SHA" in _codes(out2)
                        or "PLAN_AB2B_P0B_ELF_SHA" in _codes(out2), out2)

    def test_p0b_marker_requires_exact_sha(self):
        mutated = self._mutated("P2-AB2b-P0B", "P2-AB2b-P0B!x")
        rc, out = self._guard_plan(mutated)
        self.assertNotEqual(rc, 0, out)
        # Marker is gone -> plan SHA changed but no P0-B marker; the shared
        # B8 ELF branch still rejects the C box2 geometry.
        self.assertNotEqual(rc, 0)
        self.assertTrue(_codes(out), out)


class TestP0BArtifactsAndGuard(P0BBase):
    def test_emit_check_cli(self):
        rc, out = _run([GEN, "--check", "--out-dir", self.art])
        self.assertEqual(rc, 0, out)
        self.assertIn("AB2bP0B CHECK: OK", out)
        self.assertRegex(out, r"PASS \(strict=True errors=0\b.*waived=18")
        self.assertRegex(out, r"FAIL \(strict=True errors=18\b")
        self.assertIn("--no-waiver negative=18 FAIL", out)

    def test_emit_is_deterministic(self):
        other = os.path.join(self.tmp, "art2")
        rc, out = _run([GEN, "--emit", "--out-dir", other])
        self.assertEqual(rc, 0, out)
        names = sorted(os.listdir(self.art))
        self.assertEqual(names, sorted(os.listdir(other)))
        for n in names:
            self.assertEqual(Path(self.art, n).read_bytes(),
                             Path(other, n).read_bytes(), n)
        meta = json.loads(Path(self.art, "meta.json").read_text())
        self.assertIs(meta.get("device_verified"), False)
        self.assertEqual(meta["sha256"], P0B.P0B_ELF_SHA256)
        self.assertEqual(meta["plan_sha256"], P0B.P0B_PLAN_SHA256)
        self.assertEqual(meta["compare_bytes"], 2048)
        self.assertEqual(meta["contract_rows"], [0])
        self.assertEqual(meta["undefined_rows"], [1, 2, 3, 4, 5, 6, 7])
        self.assertEqual(meta["plan"]["dispatch"], 1)
        self.assertEqual(meta["plan"]["geometry"]["c"],
                         "512,2,1:512,8,1,1:512,2,1,1")
        sums = Path(self.art, "SHA256SUMS").read_text()
        for ln in sums.splitlines():
            if not ln.strip():
                continue
            digest, name = ln.split(None, 1)
            name = name.strip()
            self.assertEqual(hashlib.sha256(
                Path(self.art, name).read_bytes()).hexdigest(), digest, name)

    def test_artifact_check_detects_tamper(self):
        self.assertEqual(P0B.check_probe_p0b_artifacts(self.art), [])
        bad = os.path.join(self.tmp, "art_bad")
        shutil.copytree(self.art, bad)
        plan_path = Path(bad, P0B.P0B_STEM + ".xkg")
        plan_path.write_text(plan_path.read_text() + "# tamper\n")
        self.assertTrue(P0B.check_probe_p0b_artifacts(bad))
        bad2 = os.path.join(self.tmp, "art_bad2")
        shutil.copytree(self.art, bad2)
        elf_path = Path(bad2, P0B.P0B_ELF_TOKEN)
        elf_path.write_bytes(elf_path.read_bytes() + b"\x00")
        self.assertTrue(P0B.check_probe_p0b_artifacts(bad2))
        meta = json.loads(Path(self.art, "meta.json").read_text())
        self.assertEqual(P0B.probe_p0b_check_contract_meta(meta), [])
        meta2 = dict(meta)
        meta2["plan_sha256"] = "0" * 64
        self.assertTrue(P0B.probe_p0b_check_contract_meta(meta2))

    def test_guard_strict_and_no_waiver(self):
        plan_path = os.path.join(self.art, P0B.P0B_STEM + ".xkg")
        rc, out = _run([GUARD, "plan", "--summary", "--elf-root",
                        self.art, plan_path])
        self.assertEqual(rc, 0, out)
        self.assertRegex(out, r"PASS \(strict=True errors=0\b.*waived=18")
        self.assertNotIn("PLAN_AB2B_P0B_", out)
        rc2, out2 = _run([GUARD, "plan", "--summary", "--no-waiver",
                          "--elf-root", self.art, plan_path])
        self.assertNotEqual(rc2, 0)
        self.assertRegex(out2, r"FAIL \(strict=True errors=18\b")
        self.assertEqual(_codes(out2), set())

    def test_guard_reports_waiver_codes_2_and_16(self):
        rep = G.validate_plan(
            os.path.join(self.art, P0B.P0B_STEM + ".xkg"),
            elf_root=self.art)
        self.assertEqual(rep.waivers["ISA_CTRL_UNVERIFIED"]["count"], 2)
        self.assertEqual(rep.waivers["ISA_SYNC_UNVERIFIED"]["count"], 16)
        self.assertEqual(rep.waived_count, 18)
        self.assertTrue(rep.ok, [f.code for f in rep.errors])
        self.assertEqual([f.code for f in rep.errors
                          if f.code.startswith("PLAN_AB2B_P0B_")], [])

    def test_b8_contract_regression(self):
        d = os.path.join(self.tmp, "b8")
        rc, out = _run([str(TOOLS / "xmnpu_p2_tma_probe_ab2b.py"),
                        "--emit", "--out-dir", d])
        self.assertEqual(rc, 0, out)
        plan = os.path.join(d, "tma_ab2b_b8_m8k8n512.xkg")
        rc, out = _run([GUARD, "plan", "--summary", "--elf-root", d, plan])
        self.assertEqual(rc, 0, out)
        self.assertRegex(out, r"PASS \(strict=True errors=0\b.*waived=18")
        rc, out = _run([GUARD, "plan", "--summary", "--no-waiver",
                        "--elf-root", d, plan])
        self.assertNotEqual(rc, 0)
        self.assertRegex(out, r"FAIL \(strict=True errors=18\b")
        self.assertEqual(_codes(out), set())

    def test_w4a_contract_regression(self):
        d = os.path.join(self.tmp, "w4a")
        rc, out = _run([str(TOOLS / "xmnpu_p2_tma_probe_w4a.py"),
                        "--emit", "--out-dir", d])
        self.assertEqual(rc, 0, out)
        plan = os.path.join(d, "tma_ab2b_w4a_d8k1n512.xkg")
        rc, out = _run([GUARD, "plan", "--summary", "--elf-root", d, plan])
        self.assertEqual(rc, 0, out)
        self.assertRegex(out, r"PASS \(strict=True errors=0\b.*waived=11")
        self.assertEqual(_codes(out), set())

    def test_m8n_contract_regression(self):
        d = os.path.join(self.tmp, "m8n")
        rc, out = _run([str(TOOLS / "xmnpu_p2_tma_probe_m8n.py"),
                        "--emit", "--out-dir", d])
        self.assertEqual(rc, 0, out)
        plan = os.path.join(d, "tma_ab2b_m8n_m8k8n512.xkg")
        rc, out = _run([GUARD, "plan", "--summary", "--elf-root", d, plan])
        self.assertEqual(rc, 0, out)
        self.assertRegex(out, r"PASS \(strict=True errors=0\b.*waived=18")
        self.assertEqual(_codes(out), set())


class TestP0BRunner(P0BBase):
    def test_runner_pins_match_emitted_artifacts(self):
        for name, (size, sha) in R0.PINNED.items():
            data = Path(self.art, name).read_bytes()
            self.assertEqual(len(data), size, name)
            self.assertEqual(hashlib.sha256(data).hexdigest(), sha, name)
        self.assertEqual(R0.check_artifacts(self.art), [])
        problems, guard_out = R0.preflight_problems(self.art)
        self.assertEqual(problems, [], guard_out)

    def test_runner_check_cli(self):
        rc, out = _run([RUNNER, "--check", "--art-dir", self.art])
        self.assertEqual(rc, 0, out)
        self.assertIn("TMA PROBE-AB2b-P0B RUN PRECHECK: PASS", out)
        self.assertRegex(out, r"PASS \(strict=True errors=0\b.*waived=18")

    def test_runner_check_detects_tamper(self):
        bad = os.path.join(self.tmp, "run_bad")
        shutil.copytree(self.art, bad)
        inp = Path(bad, R0.INPUT_NAME)
        data = bytearray(inp.read_bytes())
        data[0] ^= 0x01
        inp.write_bytes(bytes(data))
        self.assertTrue(R0.check_artifacts(bad))
        self.assertTrue(R0.preflight_problems(bad))
        bad2 = os.path.join(self.tmp, "run_bad2")
        shutil.copytree(self.art, bad2)
        plan = Path(bad2, R0.PLAN_NAME)
        plan.write_text(plan.read_text() + "# tamper\n")
        self.assertTrue(R0.check_artifacts(bad2))

    def test_runner_refuses_run_without_confirm(self):
        rc, out = _run([RUNNER, "--run", "--art-dir", self.art])
        self.assertEqual(rc, 3, out)
        self.assertIn("confirm-window", out)
        self.assertFalse(list(Path(self.tmp).glob(
            "evidence_tma_probe_ab2b_p0b_*")))

    def test_runner_refuses_multiple_modes(self):
        rc, out = _run([RUNNER, "--check", "--dry-run",
                        "--art-dir", self.art])
        self.assertEqual(rc, 2, out)

    def test_runner_dry_run_no_device_no_evidence(self):
        ev_parent = os.path.join(self.tmp, "dry_ev")
        rc, out = _run([RUNNER, "--dry-run", "--art-dir", self.art,
                        "--evidence-parent", ev_parent,
                        "--timestamp", "20260101_000000"])
        self.assertEqual(rc, 0, out)
        self.assertIn("AB2b-P0B DRY-RUN (NO ADB COMMAND IS EXECUTED)", out)
        self.assertIn("rows1..7 expected zero/unwritten", out)
        self.assertIn("remote_runner_sha256=", out)
        self.assertIn("verified INSIDE lock", out)
        self.assertNotIn("recorded only", out)
        self.assertIn("out[0:2048]", out)
        self.assertIn("row0", out)
        self.assertFalse(os.path.exists(ev_parent))

    def test_run_script_shape(self):
        remote = R0.remote_dir_for("20260101_000000")
        script = R0._run_script(remote)
        self.assertIn("command exec 0< /data/local/tmp/fsr4_npu/.devlock || "
                      "{ echo RUNNER_RC=91; exit 91; }", script)
        self.assertIn("flock -x 0 || { echo RUNNER_RC=92; exit 92; }",
                      script)
        self.assertIn("RUNNER_SHA256=MISSING", script)
        self.assertIn(R0.REMOTE_RUNNER_SHA256, script)
        self.assertIn("RUNNER_SHA_MISMATCH=1", script)
        self.assertIn("timeout 30 ../xmnpu_kgraph_run", script)
        self.assertIn("--plan %s" % R0.PLAN_NAME, script)
        self.assertIn("--in-file ab:%s" % R0.INPUT_NAME, script)
        self.assertIn("--out-file c:%s" % R0.OUT_NAME, script)
        self.assertNotIn("retry", script.lower())
        self.assertLess(script.index("flock -x 0"),
                        script.index("sha256sum"))
        self.assertLess(script.index("sha256sum"),
                        script.index("timeout 30"))
        d = self._tmpdir("script_")
        path = os.path.join(d, "run.sh")
        Path(path).write_text(script)
        cp = subprocess.run(["sh", "-n", path], capture_output=True,
                            text=True, timeout=10)
        self.assertEqual(cp.returncode, 0, cp.stderr)

    def test_timestamp_validation(self):
        R0.validate_timestamp("20260101_000000")
        for bad_t in ("", "2026-01-01", "20260101_00000", "../x"):
            with self.assertRaises(ValueError):
                R0.validate_timestamp(bad_t)

    def _expected_out(self):
        return self.expected_bytes + b"\x00" * (7 * ROW_BYTES)

    def test_classify_output_rows0_7(self):
        exp = self._expected_out()
        diag = R0.classify_output(exp, self.expected_bytes)
        self.assertEqual(diag["classification"],
                         "row0_exact_rows1_7_zero")
        self.assertTrue(diag["contract_ok"])
        self.assertTrue(diag["row0_exact"])
        self.assertTrue(diag["rows1_7_zero"])
        self.assertEqual(len(diag["rows"]), 8)
        self.assertEqual(diag["rows"][0]["classification"], "row0_exact")
        for d in range(1, 8):
            self.assertEqual(diag["rows"][d]["classification"], "zero_row")
        # Row0 mismatch is contract-breaking even if rows1..7 are zero.
        bad = bytearray(exp)
        bad[3] ^= 0x01
        d = R0.classify_output(bytes(bad), self.expected_bytes)
        self.assertEqual(d["classification"], "row0_mismatch")
        self.assertFalse(d["contract_ok"])
        # A nonzero row1..7 is not silently ignored: it fails the probe.
        bad = bytearray(exp)
        struct.pack_into("<f", bad, ROW_BYTES, 1.0)
        d = R0.classify_output(bytes(bad), self.expected_bytes)
        self.assertEqual(d["classification"], "nonzero_rows1_7")
        self.assertEqual(d["nonzero_rows"], [1])
        self.assertFalse(d["contract_ok"])
        # NaN row -> garbage_or_nan.
        bad = bytearray(exp)
        struct.pack_into("<f", bad, 5 * ROW_BYTES, float("nan"))
        self.assertEqual(R0.classify_output(bytes(bad),
                                            self.expected_bytes)
                         ["classification"], "garbage_or_nan")
        # 2048-byte output (row0 only) is short: rows1..7 missing.
        d = R0.classify_output(self.expected_bytes, self.expected_bytes)
        self.assertEqual(d["classification"], "short_output")
        self.assertEqual(d["missing_rows"], [1, 2, 3, 4, 5, 6, 7])
        # None (no pull) -> oob_hang.
        self.assertEqual(R0.classify_output(None, self.expected_bytes)
                         ["classification"], "oob_hang")

    def test_compare_output_requires_row0_and_zero_rows1_7(self):
        exp = self._expected_out()
        diag = R0.classify_output(exp, self.expected_bytes)
        self.assertTrue(R0.compare_output(exp, self.expected_bytes, True,
                                          diag))
        self.assertFalse(R0.compare_output(exp, self.expected_bytes, False,
                                           diag))
        self.assertFalse(R0.compare_output(self.expected_bytes,
                                           self.expected_bytes, True,
                                           diag))
        bad = bytearray(exp)
        bad[ROW_BYTES] = 1
        diag_bad = R0.classify_output(bytes(bad), self.expected_bytes)
        self.assertFalse(R0.compare_output(bytes(bad), self.expected_bytes,
                                           True, diag_bad))

    # ---- device failure paths via monkeypatched SD (no adb/su) ----------
    def _fake_health(self):
        return {"ok": True, "boot_id": R0.SD.EXPECTED_BOOT_ID,
                "uptime": "100.00 0.00", "id": "uid=0(root)",
                "problems": []}

    def _run_mocked(self, adb_impl, timestamp="20260101_000000"):
        ev_parent = self._tmpdir("ev_")
        with mock.patch.object(R0.SD, "adb", side_effect=adb_impl), \
                mock.patch.object(R0.SD, "device_health",
                                  side_effect=lambda: self._fake_health()):
            res = R0.run_once(timestamp=timestamp,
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
                "RUNNER_RC=%d\n" % (R0.REMOTE_RUNNER_SHA256, rc))

    def test_success_path_evidence(self):
        adb, calls = self._ok_adb(self._verified_runner_out(0),
                                  pulled=self._expected_out())
        res, _ = self._run_mocked(adb)
        self.assertTrue(res["ok"], res.get("error"))
        self.assertEqual(res["attempts"], 1)
        self.assertIs(res["retry"], False)
        self.assertIs(res["variant_switch"], False)
        self.assertTrue(res["remote_runner_sha_verified"])
        self.assertEqual(res["classification"],
                         "row0_exact_rows1_7_zero")
        self.assertTrue(res["match"])
        self.assertTrue(res["contract_row0_exact"])
        self.assertTrue(res["rows1_7_zero"])
        ev = Path(res["evidence_dir"])
        for name in ("result.json", "out.bin", "runner.txt",
                     "health_before.json", "health_after.json",
                     "guard_summary.txt", "sha256sums.txt",
                     R0.RUN_SCRIPT_NAME):
            self.assertTrue((ev / name).is_file(), name)
        self.assertFalse((ev / "FROZEN.json").exists())
        result = json.loads((ev / "result.json").read_text())
        self.assertEqual(result["attempts"], 1)
        self.assertEqual(result["compare_range"], "out[0:2048]")
        self.assertEqual(result["undefined_rows"], [1, 2, 3, 4, 5, 6, 7])
        self.assertEqual(len(result["rows"]), 8)
        rm_calls = [c for c in calls if c[0] == "shell"
                    and c[1].startswith("rm -rf")]
        self.assertEqual(len(rm_calls), 1)
        self.assertIn(res["remote_dir"], rm_calls[0][1])

    def test_fail_closed_on_nonzero_rows1_7(self):
        out = bytearray(self._expected_out())
        struct.pack_into("<f", out, ROW_BYTES, 1.0)
        adb, _ = self._ok_adb(self._verified_runner_out(0), pulled=bytes(out))
        res, _ = self._run_mocked(adb)
        self.assertFalse(res["ok"])
        self.assertEqual(res["failed_at"], "compare")
        self.assertEqual(res["classification"], "nonzero_rows1_7")
        self.assertTrue(res["contract_row0_exact"])
        self.assertFalse(res["rows1_7_zero"])
        self.assertTrue((Path(res["evidence_dir"]) / "FROZEN.json").is_file())

    def test_fail_closed_on_row0_mismatch(self):
        out = bytearray(self._expected_out())
        out[3] ^= 0x01
        adb, _ = self._ok_adb(self._verified_runner_out(0), pulled=bytes(out))
        res, _ = self._run_mocked(adb)
        self.assertFalse(res["ok"])
        self.assertEqual(res["failed_at"], "compare")
        self.assertEqual(res["classification"], "row0_mismatch")
        self.assertTrue((Path(res["evidence_dir"]) / "FROZEN.json").is_file())

    def test_fail_closed_on_garbage_output(self):
        out = bytearray(self._expected_out())
        struct.pack_into("<f", out, 5 * ROW_BYTES, float("nan"))
        adb, _ = self._ok_adb(self._verified_runner_out(0), pulled=bytes(out))
        res, _ = self._run_mocked(adb)
        self.assertFalse(res["ok"])
        self.assertEqual(res["failed_at"], "compare")
        self.assertEqual(res["classification"], "garbage_or_nan")
        self.assertTrue((Path(res["evidence_dir"]) / "FROZEN.json").is_file())

    def test_fail_closed_on_short_output(self):
        adb, _ = self._ok_adb(self._verified_runner_out(0),
                              pulled=self.expected_bytes)
        res, _ = self._run_mocked(adb)
        self.assertFalse(res["ok"])
        self.assertEqual(res["failed_at"], "compare")
        self.assertEqual(res["classification"], "short_output")
        self.assertFalse(res["output_size_ok"])
        self.assertTrue((Path(res["evidence_dir"]) / "FROZEN.json").is_file())

    def test_fail_closed_on_timeout(self):
        adb, _ = self._ok_adb(self._verified_runner_out(124))
        res, _ = self._run_mocked(adb)
        self.assertFalse(res["ok"])
        self.assertEqual(res["failed_at"], "runner")
        self.assertEqual(res["classification"], "oob_hang")
        self.assertTrue((Path(res["evidence_dir"]) / "FROZEN.json").is_file())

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
        self.assertTrue((Path(res["evidence_dir"]) / "FROZEN.json").is_file())
        self.assertFalse((Path(res["evidence_dir"]) / "out.bin").exists())
        self.assertEqual(res["attempts"], 1)

    def test_fail_closed_on_lock_precondition(self):
        # Lock failure (rc=92) happens before the kernel run; it must not be
        # mislabeled as oob_hang/runner SHA.
        out = "RUNNER_RC=92\n"
        adb, _ = self._ok_adb(out)
        res, _ = self._run_mocked(adb)
        self.assertFalse(res["ok"])
        self.assertEqual(res["failed_at"], "lock")
        self.assertIsNone(res["classification"])
        self.assertIsNone(res["rows"])

    def test_fail_closed_on_health_before_failure(self):
        bad = {"ok": False, "boot_id": R0.SD.EXPECTED_BOOT_ID,
               "uptime": "100.00 0.00", "id": "uid=0(root)",
               "problems": ["adb devices did not list device"]}
        adb_mock = mock.Mock(return_value=(0, ""))
        ev_parent = self._tmpdir("ev_")
        with mock.patch.object(R0.SD, "adb", adb_mock), \
                mock.patch.object(R0.SD, "device_health", return_value=bad):
            res = R0.run_once(timestamp="20260101_000000",
                              evidence_parent=ev_parent, guard_out="",
                              art_dir=self.art)
        self.assertFalse(res["ok"])
        self.assertEqual(res["failed_at"], "health_before")
        self.assertIsNone(res["classification"])
        self.assertEqual(res["attempts"], 0)
        self.assertTrue(res["cleanup"]["skipped"])
        self.assertEqual(adb_mock.call_count, 0)

    def test_fail_closed_on_boot_id_mismatch(self):
        bad = self._fake_health()
        bad["boot_id"] = "00000000-0000-0000-0000-000000000000"
        adb_mock = mock.Mock(return_value=(0, ""))
        ev_parent = self._tmpdir("ev_")
        with mock.patch.object(R0.SD, "adb", adb_mock), \
                mock.patch.object(R0.SD, "device_health", return_value=bad):
            res = R0.run_once(timestamp="20260101_000000",
                              evidence_parent=ev_parent, guard_out="",
                              art_dir=self.art)
        self.assertFalse(res["ok"])
        self.assertEqual(res["failed_at"], "health_before")
        self.assertEqual(adb_mock.call_count, 0)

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
        ev_parent = self._tmpdir("evdup_")
        ts = "20260101_000000"
        os.makedirs(os.path.join(
            ev_parent, "evidence_tma_probe_ab2b_p0b_" + ts))
        with self.assertRaises(RuntimeError):
            R0.run_once(timestamp=ts, evidence_parent=ev_parent,
                        guard_out="", art_dir=self.art)


if __name__ == "__main__":
    unittest.main(verbosity=2)
