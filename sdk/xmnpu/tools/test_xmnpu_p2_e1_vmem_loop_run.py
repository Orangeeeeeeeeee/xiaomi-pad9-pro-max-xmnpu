#!/usr/bin/env python3
"""Offline tests for the P2-E1 pure-VMEM counted-copy device runner (no adb)."""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

import xmnpu_p2_e1_vmem_loop as E1  # noqa: E402
import xmnpu_p2_e1_vmem_loop_run as R  # noqa: E402
import xmnpu_p2_gemm_static_device as SD  # noqa: E402


class RunnerPureTest(unittest.TestCase):
    def test_selected_artifacts_match_pins_for_all_counts(self):
        for count in R.COUNTS:
            self.assertEqual(R.check_case_artifacts(count), [])
            names = R._case_names(count)
            self.assertIn("e1_count%d" % count, names["plan"])
            self.assertIn("e1_count%d" % count, names["input"])
            self.assertIn("e1_count%d" % count, names["expected"])
            self.assertIn("e1_count%d" % count, names["meta"])
            self.assertIn("e1_count%d" % count, names["out"])
            for name in R._pinned_for_count(count):
                self.assertIn(name, R.PINNED)

    def test_pins_match_actual_sizes_and_hashes(self):
        for name, (size, sha) in R.PINNED.items():
            path = os.path.join(R.ART_DIR, name)
            with open(path, "rb") as fh:
                data = fh.read()
            self.assertEqual(len(data), size, name)
            self.assertEqual(hashlib.sha256(data).hexdigest(), sha, name)
        self.assertEqual(len(R.PINNED), 1 + 4 * len(R.COUNTS))

    def test_count_validation(self):
        for count in R.COUNTS:
            self.assertEqual(R._require_count(count), count)
        for bad in (3, -1, 9, True, False, 1.0, "1", None):
            with self.assertRaises(ValueError):
                R._require_count(bad)

    def test_remote_dir_and_names_reject_bad_timestamp(self):
        for bad in ("", "20261224", "2026-12-24", "20261224_0000x0",
                    "20261324_000000", "20261224_250000", "a" * 15):
            with self.assertRaises(ValueError):
                R.remote_dir_for(bad, 1)
        self.assertEqual(
            R.remote_dir_for("20261224_000000", 1),
            "/data/local/tmp/fsr4_npu/xmnpu/p2e1_count1_20261224_000000")
        self.assertEqual(
            R.remote_dir_for("20261224_000000", 2),
            "/data/local/tmp/fsr4_npu/xmnpu/p2e1_count2_20261224_000000")
        self.assertEqual(
            R._case_names(0)["evidence"] % "20261224_000000",
            "evidence_e1_count0_20261224_000000")

    def test_script_uses_selected_plan_buffers_lock_and_timeout(self):
        for count in R.COUNTS:
            names = R._case_names(count)
            script = R._run_script("/data/local/tmp/x/y", count)
            self.assertIn("flock -x 0", script)
            self.assertIn("timeout 30", script)
            self.assertIn("exec 0< %s" % SD.DEV_LOCK, script)
            self.assertIn("--plan %s" % names["plan"], script)
            self.assertIn("--in-file in:%s" % names["input"], script)
            self.assertIn("--out-file out:%s" % names["out"], script)
            self.assertIn("--elf-dir .", script)
            self.assertIn("RUNNER_RC=$rc", script)
            self.assertNotIn("--reuse", script)
            self.assertNotIn("--reuse-stream", script)
            self.assertNotIn("--reuse-subgraph", script)
            self.assertNotIn("--count", script)

    def test_compare_output_requires_exact_8_bytes(self):
        for count in R.COUNTS:
            with open(os.path.join(R.ART_DIR, R._case_names(count)["expected"]),
                      "rb") as fh:
                exp = fh.read()
            self.assertEqual(len(exp), 8)
            self.assertTrue(R.compare_output(exp, exp, True, count))
            self.assertFalse(R.compare_output(exp[:-1], exp, True, count))
            self.assertFalse(R.compare_output(exp, exp, False, count))
            self.assertFalse(R.compare_output(exp + b"\0", exp, True, count))
            self.assertFalse(R.compare_output(b"\xff" * 8, exp, True, count))
            wrong = bytes([exp[0] ^ 0xFF]) + exp[1:]
            self.assertFalse(R.compare_output(exp, wrong, True, count))

    def test_guard_parser_requires_strict_zero_errors(self):
        good = "== TEMPLATE e1 : PASS (strict=True errors=0 warnings=0 infos=0 waived=0) ==\n"
        self.assertTrue(R._guard_ok(good, 0))
        self.assertFalse(R._guard_ok(good, 1))
        self.assertFalse(R._guard_ok(
            "== TEMPLATE e1 : FAIL (strict=True errors=1) ==\n", 0))
        self.assertFalse(R._guard_ok(
            "== TEMPLATE e1 : PASS (strict=False errors=0) ==\n", 0))
        self.assertFalse(R._guard_ok(
            "== TEMPLATE e1 : WARN (strict=True errors=0) ==\n", 0))

    def test_preflight_reports_guard_failure(self):
        with mock.patch.object(R, "check_case_artifacts", return_value=[]), \
             mock.patch.object(R, "run_guard", return_value=(False, "guard denied")):
            problems, log = R.preflight_problems((0,))
        self.assertTrue(any("guard strict preflight" in p for p in problems))
        self.assertIn("guard denied", log)

    def test_missing_artifact_is_reported(self):
        with self.assertRaises(ValueError):
            R._require_count(3)
        # ART_DIR is a module constant; a missing path for an unpinned
        # artifact cannot occur for COUNTS, so exercise the pin table.
        original = R.PINNED["e1_count1.plan"]
        R.PINNED["e1_count1.plan"] = (original[0], "0" * 64)
        try:
            problems = R.check_case_artifacts(1)
        finally:
            R.PINNED["e1_count1.plan"] = original
        self.assertTrue(any("sha256 mismatch" in p for p in problems))


class RunnerDeviceMockTest(unittest.TestCase):
    def _mock_run(self, td, got, count=1, runner_rc=0, timestamp="20261224_000001"):
        health = {"ok": True, "boot_id": "26dedf3e-08ea-45fa-84f7-a615a0c1101a",
                  "uptime": "100.0 1.0", "id": "uid=0(root)", "problems": []}
        calls = []

        def fake_adb(*args, timeout=30):
            calls.append(args)
            if args[0] == "shell" and args[1].startswith("mkdir"):
                return 0, ""
            if args[0] == "push":
                return 0, ""
            if args[0] == "shell" and "su -c" in args[1]:
                return 0, "RUNNER_RC=%d\n" % runner_rc
            if args[0] == "pull":
                with open(args[2], "wb") as fh:
                    fh.write(got)
                return 0, ""
            if args[0] == "shell" and args[1].startswith("rm -rf"):
                return 0, ""
            raise AssertionError("unexpected adb call: %r" % (args,))

        with mock.patch.object(SD, "device_health", return_value=health), \
             mock.patch.object(SD, "adb", side_effect=fake_adb), \
             mock.patch.object(SD, "_check_transition", return_value=[]):
            res = R.run_once(count, timestamp=timestamp,
                             evidence_parent=td, guard_out="GUARD")
        return res, calls

    def test_mock_run_pass_writes_evidence_and_no_freeze(self):
        with open(os.path.join(R.ART_DIR, "e1_count1.expected.bin"),
                  "rb") as fh:
            expected = fh.read()
        with tempfile.TemporaryDirectory() as td:
            res, calls = self._mock_run(td, expected, count=1)
            self.assertTrue(res["ok"], res)
            self.assertTrue(res["match"])
            self.assertEqual(res["count"], 1)
            self.assertEqual(res["variant"], "e1_vmem_count1")
            self.assertEqual(res["attempts"], 1)
            self.assertFalse(res["retry"])
            self.assertFalse(res["count_switch"])
            self.assertEqual(res["out_bytes"], 8)
            self.assertTrue(res["output_size_ok"])
            self.assertEqual(res["out_sha256"], R.PINNED["e1_count1.expected.bin"][1])
            self.assertEqual(res["compare_bytes"], 8)
            with open(os.path.join(res["evidence_dir"], "result.json")) as fh:
                j = json.load(fh)
            self.assertTrue(j["ok"])
            self.assertFalse(os.path.exists(
                os.path.join(res["evidence_dir"], "FROZEN.json")))
            self.assertTrue(os.path.isfile(
                os.path.join(res["evidence_dir"], "guard_summary.txt")))
            self.assertTrue(os.path.isfile(
                os.path.join(res["evidence_dir"], "sha256sums.txt")))
            self.assertTrue(any(c[0] == "push" for c in calls))
            self.assertTrue(any(c[0] == "pull" for c in calls))
            self.assertTrue(any(c[0] == "shell" and "rm -rf" in c[1]
                                for c in calls))
            self.assertTrue(any(c[0] == "push" and
                                c[1].endswith("e1_count1.input.bin")
                                for c in calls))

    def test_mock_run_mismatch_freezes_and_cleans(self):
        with tempfile.TemporaryDirectory() as td:
            res, calls = self._mock_run(td, b"\xff" * 8, count=2)
            self.assertFalse(res["ok"])
            self.assertFalse(res["match"])
            self.assertEqual(res["failed_at"], "compare")
            self.assertTrue(res["cleanup"]["ok"])
            self.assertTrue(os.path.isfile(
                os.path.join(res["evidence_dir"], "FROZEN.json")))
            self.assertTrue(any(c[0] == "shell" and c[1].startswith("rm -rf")
                                for c in calls))

    def test_mock_run_wrong_output_length_fails(self):
        with tempfile.TemporaryDirectory() as td:
            res, _ = self._mock_run(td, b"\x00" * 7, count=0)
            self.assertFalse(res["ok"])
            self.assertEqual(res["failed_at"], "compare")
            self.assertFalse(res["output_size_ok"])
            self.assertFalse(res["match"])

    def test_mock_run_runner_failure_freezes_without_pull(self):
        with tempfile.TemporaryDirectory() as td:
            res, calls = self._mock_run(td, b"", count=0, runner_rc=1)
            self.assertFalse(res["ok"])
            self.assertEqual(res["failed_at"], "runner")
            self.assertTrue(res["pull"].get("skipped"))
            self.assertFalse(any(c[0] == "pull" for c in calls))
            self.assertTrue(os.path.isfile(
                os.path.join(res["evidence_dir"], "FROZEN.json")))

    def test_mock_run_health_transition_fails_after_execution(self):
        with open(os.path.join(R.ART_DIR, "e1_count0.expected.bin"),
                  "rb") as fh:
            expected = fh.read()
        health = {"ok": True, "boot_id": "26dedf3e-08ea-45fa-84f7-a615a0c1101a",
                  "uptime": "100.0 1.0", "id": "uid=0(root)", "problems": []}

        def fake_adb(*args, timeout=30):
            if args[0] == "pull":
                with open(args[2], "wb") as fh:
                    fh.write(expected)
            return 0, ""

        with tempfile.TemporaryDirectory() as td, \
             mock.patch.object(SD, "device_health", return_value=health), \
             mock.patch.object(SD, "adb", side_effect=fake_adb), \
             mock.patch.object(SD, "_check_transition", return_value=["boot changed"]):
            res = R.run_once(0, timestamp="20261224_000002",
                             evidence_parent=td, guard_out="GUARD")
        self.assertFalse(res["ok"])
        self.assertEqual(res["failed_at"], "health_after")
        self.assertEqual(res["transition_problems"], ["boot changed"])


class RunnerCliTest(unittest.TestCase):
    def _cli(self, *args, timeout=150):
        return subprocess.run(
            [sys.executable, os.path.join(HERE, "xmnpu_p2_e1_vmem_loop_run.py")] +
            list(args), cwd=ROOT, capture_output=True, text=True, timeout=timeout)

    def test_run_requires_confirm_and_count(self):
        cp = self._cli("--run", "--count", "1")
        self.assertEqual(cp.returncode, 3)
        self.assertIn("--confirm-window", cp.stderr)
        cp = self._cli("--run", "--confirm-window")
        self.assertEqual(cp.returncode, 3)
        self.assertIn("--count", cp.stderr)
        cp = self._cli("--run", "--confirm-window", "--count", "9")
        self.assertNotEqual(cp.returncode, 0)
        self.assertNotIn("SINGLE-WINDOW", cp.stdout)

    def test_check_rejects_bad_count_without_adb(self):
        cp = self._cli("--check", "--count", "9", timeout=30)
        self.assertEqual(cp.returncode, 2)
        self.assertNotIn("PRECHECK: PASS", cp.stdout)

    def test_check_mock_preflight_pass(self):
        with mock.patch.object(R, "preflight_problems", return_value=([], "")):
            self.assertEqual(R.main(["--check"]), 0)


if __name__ == "__main__":
    unittest.main()
