#!/usr/bin/env python3
"""Offline host tests for P2-AB2b-Dispatch4 (C box1 + dispatch=4, plan-only)."""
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

TOOLS = Path(__file__).resolve().parent
ROOT = TOOLS.parent
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

import xmnpu_guard as G
import xmnpu_p2_tma_probe_w2 as W2
import xmnpu_p2_tma_probe_w4a as W4A
import xmnpu_p2_tma_probe_dispatch4 as D4

GUARD = str(TOOLS / "xmnpu_guard.py")
GEN = str(TOOLS / "xmnpu_p2_tma_probe_dispatch4.py")

def _run(args, timeout=300):
    cp = subprocess.run([sys.executable, *args], capture_output=True,
                        text=True, timeout=timeout)
    return cp.returncode, (cp.stdout or "") + (cp.stderr or "")

class D4Base(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix="dispatch4_test_")
        cls.art = os.path.join(cls.tmp, "art")
        rc, out = _run([GEN, "--emit", "--out-dir", cls.art])
        if rc != 0:
            raise AssertionError("emit failed: %s\n%s" % (rc, out))
        cls.plan_text = Path(cls.art, D4.D4_STEM + ".xkg").read_text()
        cls.elf_path = Path(cls.art, D4.elf_name_for_sha(D4.D4_ELF_SHA256))

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def _tmpdir(self, name=""):
        return tempfile.mkdtemp(prefix=name, dir=self.tmp)

    def _plan_dir(self, plan_text):
        d = self._tmpdir("plan_")
        shutil.copy(str(self.elf_path), os.path.join(d, self.elf_path.name))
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


class TestD4Contract(D4Base):
    def test_constants_and_geometry(self):
        self.assertEqual(D4.D4_ELF_SHA256,
                         "9bda4e7d3d0dddd23f96795f0eb0af49af82275febf8e1c37f2bf7a0c43f3c40")
        self.assertEqual(D4.D4_KERNEL, "ProbeAb2bW4bLiteD2K2N512F32")
        self.assertEqual(D4.D4_TOTAL_WORDS, 128)
        self.assertEqual(D4.D4_BODY_WORDS_COUNT, 24)
        self.assertEqual(D4.D4_DISPATCH, 4)
        self.assertEqual(D4.D4_K, 2)
        self.assertEqual(D4.D4_BLOCK, 512)
        self.assertEqual(D4.D4_SHARED, 0x20000)
        self.assertEqual(D4.D4_TRAVERSAL, 0)
        self.assertEqual(D4.D4_B_BOX_ROWS, 8)
        self.assertEqual(D4.D4_B_BOX_BYTES, 0x4000)
        self.assertEqual(D4.D4_A_BOX_ROWS, 1)
        self.assertEqual(D4.D4_C_BOX_ROWS, 1)
        self.assertEqual((D4.D4_A_WINDOW_START, D4.D4_A_WINDOW_END), (0, 0x800))
        self.assertEqual((D4.D4_B_WINDOW_START, D4.D4_B_WINDOW_END), (0x8000, 0xC000))
        self.assertEqual((D4.D4_C_WINDOW_START, D4.D4_C_WINDOW_END), (0x4000, 0x4800))
        self.assertEqual(D4.D4_EXPECTED_BYTES, 8192)
        self.assertEqual(D4.D4_COMPARE_BYTES, 8192)
        self.assertEqual(D4.D4_OUTPUT_BYTES, 16384)
        self.assertEqual(D4.D4_INPUT_BYTES, 32768)
        self.assertEqual(D4.D4_UNDEFINED_ROWS, (4, 5, 6, 7))
        self.assertEqual(D4.D4_COMPARE_RANGE, "out[0:8192]")
        self.assertEqual(D4.check_probe_d4_geometry(), [])
        self.assertEqual(D4.D4_MARKER, "P2-AB2b-Dispatch4")
        self.assertEqual(D4.D4_CONTRACT_NAME, "tma_probe_ab2b_dispatch4_f32_plan")
        self.assertEqual(D4.D4_WAIVED_COUNT, 12)
        self.assertEqual(D4.D4_PLAN_SHA256,
                         "937eaa3bf29331e164cd645ed6e4c6073a53b3473aaf07a3aec670e990d47343")
        # max consumed B row
        self.assertEqual((D4.D4_DISPATCH - 1) + (D4.D4_K - 1), 4)

    def test_input_and_expected_pins(self):
        xb, yb, plan, meta = D4.build_probe_d4_variant()[1:]
        self.assertEqual(len(xb), 32768)
        self.assertEqual(len(yb), 8192)
        self.assertEqual(hashlib.sha256(xb).hexdigest(), D4.D4_INPUT_SHA256)
        self.assertEqual(hashlib.sha256(yb).hexdigest(), D4.D4_EXPECTED_SHA256)
        self.assertEqual(meta["expected_bytes"], 8192)
        self.assertEqual(meta["compare_bytes"], 8192)
        self.assertEqual(meta["output_bytes"], 16384)
        self.assertEqual(meta["compare_range"], "out[0:8192]")
        self.assertEqual(meta["undefined_rows"], [4, 5, 6, 7])
        self.assertIs(meta["device_verified"], False)
        self.assertIs(meta["new_elf"]["reuses_frozen_elf"], False)

    def test_oracle_rows01_match_pinned(self):
        self.assertEqual(D4.check_probe_d4_predictions(), [])
        preds = D4.probe_d4_predictions()
        # first 4096 must equal pinned W4b expected
        self.assertEqual(preds["h1"][0] + preds["h1"][1],
                         Path(self.art, D4.D4_STEM + ".expected.bin").read_bytes()[:4096])

    def test_plan_shape_and_check(self):
        self.assertIn("node n0 " + self.elf_path.name, self.plan_text)
        self.assertIn("arg=tma:b:3:1:512,8,1:512,8,1,1:512,8,1,1",
                      self.plan_text)
        self.assertIn("block=512 dispatch=4 traversal=0 shared=0x20000",
                      self.plan_text)
        self.assertIn("buf ab 32768 zero", self.plan_text)
        self.assertIn("subbuf b ab 16384 16384", self.plan_text)
        self.assertIn("buf c 16384 out", self.plan_text)
        self.assertEqual(D4.check_probe_d4_plan(self.plan_text), [])

    def test_elf_reuses_w4b(self):
        elfb, words = D4.build_probe_d4_elf()
        self.assertEqual(len(words), 128)
        self.assertEqual(elfb, self.elf_path.read_bytes())
        self.assertEqual(hashlib.sha256(elfb).hexdigest(), D4.D4_ELF_SHA256)

    def test_old_contracts_untouched(self):
        self.assertEqual(W2.W2_ELF_SHA256,
                         "1b34824c652308daf280cb72bca5183ac94d4768bf518ed68ccb3b79dd2aa91b")
        self.assertEqual(W4A.W4A_PLAN_SHA256,
                         "c1a9897517c63a294377ad9fcf6ebb851a519d9256f87840a5c61a425f46dfb9")
        self.assertNotEqual(D4.D4_MARKER, "P2-AB2b-P0B2")
        self.assertNotEqual(D4.D4_CONTRACT_NAME, "tma_probe_ab2b_p0b2_f32_plan")

    def test_guard_strict_and_no_waiver(self):
        rc, out = self._guard_plan(self.plan_text)
        self.assertEqual(rc, 0, out)
        rc2, out2 = self._guard_plan(self.plan_text, "--no-waiver")
        self.assertNotEqual(rc2, 0, out2)

    def test_emit_check_cli(self):
        rc, out = _run([GEN, "--check", "--out-dir", self.art])
        self.assertEqual(rc, 0, out)
        self.assertIn("AB2bW4bLite CHECK: OK", out)
        self.assertRegex(out, r"PASS \(strict=True errors=0\b.*waived=12")
        self.assertRegex(out, r"FAIL \(strict=True errors=12\b")


class TestD4Determinism(D4Base):
    def test_emit_deterministic(self):
        other = os.path.join(self.tmp, "art2")
        rc, out = _run([GEN, "--emit", "--out-dir", other])
        self.assertEqual(rc, 0, out)
        names = sorted(os.listdir(self.art))
        self.assertEqual(names, sorted(os.listdir(other)))
        for name in names:
            self.assertEqual(Path(self.art, name).read_bytes(),
                             Path(other, name).read_bytes(), name)

    def test_artifact_check_detects_tamper(self):
        d = self._tmpdir("tamper_")
        shutil.copytree(self.art, os.path.join(d, "a"))
        a = os.path.join(d, "a")
        p = Path(a, D4.D4_STEM + ".xkg")
        p.write_text(p.read_text() + "# tamper\n")
        rc, out = _run([GEN, "--check", "--out-dir", a])
        self.assertNotEqual(rc, 0, out)
        self.assertIn("FAIL", out)




class TestD4Classification(D4Base):
    def test_classify_branches(self):
        exp = Path(self.art, D4.D4_STEM + ".expected.bin").read_bytes()
        # dispatch_rows_ok
        got = exp + bytes([0x55]) * (16384 - 8192)
        d = D4.classify_output(got, exp)
        self.assertEqual(d["classification"], "dispatch_rows_ok")
        self.assertTrue(d["all_match"])
        self.assertTrue(d["rows47_all_sentinel"])
        # no_extra_rows
        got2 = exp[:4096] + bytes([0x55]) * 4096 + bytes([0x55]) * 8192
        d2 = D4.classify_output(got2, exp)
        self.assertEqual(d2["classification"], "no_extra_rows")
        self.assertTrue(d2["rows23_all_sentinel"])
        # rows23_mismatch
        got3 = bytearray(exp) + bytes([0x55]) * 8192
        got3[4096] ^= 0x01
        d3 = D4.classify_output(bytes(got3), exp)
        self.assertEqual(d3["classification"], "rows23_mismatch")
        self.assertFalse(d3["rows23_exact"])
        # sentinel_mismatch
        got4 = exp + bytes([0x55]) * 4096 + bytes([0x00]) * 4096
        d4 = D4.classify_output(got4, exp)
        self.assertEqual(d4["classification"], "sentinel_mismatch")
        # rows01 mismatch fail-closed
        got5 = bytearray(exp) + bytes([0x55]) * 8192
        got5[100] ^= 0x01
        d5 = D4.classify_output(bytes(got5), exp)
        self.assertEqual(d5["classification"], "rows01_mismatch")
        # garbage nan
        got6 = bytearray(exp) + bytes([0x55]) * 8192
        struct.pack_into("<f", got6, 4, float("nan"))
        d6 = D4.classify_output(bytes(got6), exp)
        self.assertEqual(d6["classification"], "garbage_or_nan")
        # short
        d7 = D4.classify_output(exp[:1000], exp)
        self.assertEqual(d7["classification"], "short_output")
        # none
        d8 = D4.classify_output(None, exp)
        self.assertEqual(d8["classification"], "oob_hang")

    def test_classify_rows23_records_row(self):
        exp = Path(self.art, D4.D4_STEM + ".expected.bin").read_bytes()
        got = bytearray(exp) + bytes([0x55]) * 8192
        got[4096 + 10] ^= 0x01
        d = D4.classify_output(bytes(got), exp)
        self.assertEqual(d["classification"], "rows23_mismatch")
        self.assertEqual(d["rows"][2]["classification"], "row_mismatch")

if __name__ == "__main__":
    unittest.main(verbosity=2)
