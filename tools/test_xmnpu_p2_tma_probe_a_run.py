#!/usr/bin/env python3
"""Offline tests for the P2-TMA-Probe-A single-window runner (no adb/device)."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

import xmnpu_p2_tma_probe_a as PA  # noqa: E402
import xmnpu_p2_tma_probe_a_run as R  # noqa: E402
import xmnpu_p2_gemm_static_device as SD  # noqa: E402


class RunTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.art = tempfile.mkdtemp(prefix="probe_a_art_")
        PA.emit_probe_a(cls.art)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.art, ignore_errors=True)

    def test_check_host_only_passes(self):
        cp = subprocess.run(
            [sys.executable, os.path.join(HERE, "xmnpu_p2_tma_probe_a_run.py"),
             "--check", "--art-dir", self.art],
            cwd=ROOT, capture_output=True, text=True, timeout=150)
        self.assertEqual(cp.returncode, 0, cp.stdout + cp.stderr)
        self.assertIn("TMA PROBE-A RUN PRECHECK: PASS", cp.stdout)
        self.assertIn("PASS (strict=True errors=0", cp.stdout)

    def test_cli_refuses_run_without_confirm(self):
        cp = subprocess.run(
            [sys.executable, os.path.join(HERE, "xmnpu_p2_tma_probe_a_run.py"),
             "--run"], cwd=ROOT, capture_output=True, text=True, timeout=30)
        self.assertEqual(cp.returncode, 3)
        self.assertIn("--confirm-window", cp.stderr)

    def test_run_refuses_bad_artifacts_without_adb(self):
        bad = tempfile.mkdtemp(prefix="probe_a_bad_")
        try:
            for name in os.listdir(self.art):
                shutil.copy2(os.path.join(self.art, name),
                             os.path.join(bad, name))
            plan = os.path.join(bad, R.PLAN_NAME)
            with open(plan, "rb") as fh:
                data = fh.read()
            with open(plan, "wb") as fh:
                fh.write(data.replace(b"dispatch=1", b"dispatch=8"))
            cp = subprocess.run(
                [sys.executable,
                 os.path.join(HERE, "xmnpu_p2_tma_probe_a_run.py"),
                 "--run", "--confirm-window", "--art-dir", bad],
                cwd=ROOT, capture_output=True, text=True, timeout=150)
            self.assertEqual(cp.returncode, 1, cp.stdout + cp.stderr)
            self.assertIn("REFUSED: --run not executed", cp.stdout)
        finally:
            shutil.rmtree(bad, ignore_errors=True)

    def test_run_script_has_lock_timeout_and_buffers(self):
        s = R._run_script("/data/local/tmp/fsr4_npu/xmnpu/p2gemm_tma_probe_a_123")
        self.assertIn("flock -x 0", s)
        self.assertIn("timeout 30", s)
        self.assertIn("--plan %s" % R.PLAN_NAME, s)
        self.assertIn("--in-file ab:%s" % R.INPUT_NAME, s)
        self.assertIn("--out-file c:%s" % R.OUT_NAME, s)
        self.assertIn("../xmnpu_kgraph_run", s)
        self.assertNotIn("--reuse-subgraph", s)
        self.assertNotIn("--out-file ab:", s)

    def test_remote_dir_rejects_bad_timestamp(self):
        for bad in ("", "20261228", "2026-12-28", "20261228_0000x0"):
            with self.assertRaises(ValueError):
                R.remote_dir_for(bad)
        self.assertEqual(
            R.remote_dir_for("20261228_000000"),
            "/data/local/tmp/fsr4_npu/xmnpu/p2gemm_tma_probe_a_20261228_000000")

    def test_compare_output_requires_2048_prefix_and_16384_full(self):
        with open(os.path.join(self.art, R.EXPECTED_NAME), "rb") as fh:
            exp = fh.read()
        self.assertEqual(len(exp), 2048)
        full = exp + b"\x00" * (16384 - 2048)
        self.assertEqual(len(full), 16384)
        self.assertTrue(R.compare_output(full, exp, True))
        self.assertFalse(R.compare_output(exp, exp, True))          # short
        self.assertFalse(R.compare_output(full, exp, False))        # size flag
        self.assertFalse(R.compare_output(b"\xff" * 2048
                                          + full[2048:], exp, True))
        # C rows 1..7 are uncompared: tail bytes do not affect match
        self.assertTrue(R.compare_output(exp + b"\x7f" * (16384 - 2048),
                                         exp, True))

    def test_pins_match_artifacts_and_plan(self):
        for name, (size, sha) in R.PINNED.items():
            path = os.path.join(self.art, name)
            with open(path, "rb") as fh:
                data = fh.read()
            self.assertEqual(len(data), size, name)
            self.assertEqual(R._sha256_bytes(data), sha, name)
        meta = PA.load_probe_a_meta(self.art)
        self.assertEqual(meta["plan"]["dispatch"], 1)
        self.assertEqual(int(meta["plan"]["shared"], 0), 0x20000)
        self.assertEqual(meta["plan"]["box_rows"], {"a": 1, "b": 2, "c": 1})
        self.assertEqual(meta["plan"]["tensor_rows"], {"a": 8, "b": 2, "c": 8})
        self.assertEqual(meta["compare_bytes"], 2048)
        self.assertEqual(R.EXPECTED_BYTES, 2048)
        self.assertEqual(R.OUTPUT_BYTES, 16384)
        self.assertEqual(R.IN_BUF, "ab")
        self.assertEqual(R.OUT_BUF, "c")

    def _mock_run(self, td, got, full_len=16384, runner_rc=0,
                  health_ok=True):
        health = {"ok": health_ok,
                  "boot_id": "26dedf3e-08ea-45fa-84f7-a615a0c1101a",
                  "uptime": "100.0 1.0", "id": "uid=0(root)",
                  "problems": [] if health_ok else ["bad"]}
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
                    fh.write(got + b"\0" * (full_len - len(got)))
                return 0, ""
            if args[0] == "shell" and args[1].startswith("rm -rf"):
                return 0, ""
            raise AssertionError("unexpected adb call: %r" % (args,))

        with mock.patch.object(SD, "device_health", return_value=health), \
             mock.patch.object(SD, "adb", side_effect=fake_adb), \
             mock.patch.object(SD, "_check_transition", return_value=[]):
            res = R.run_once(timestamp="20261228_000001",
                             evidence_parent=td, guard_out="GUARD",
                             art_dir=self.art)
        return res, calls

    def test_mock_run_pass_writes_evidence(self):
        with open(os.path.join(self.art, R.EXPECTED_NAME), "rb") as fh:
            expected = fh.read()
        with tempfile.TemporaryDirectory() as td:
            res, calls = self._mock_run(td, expected)
            self.assertTrue(res["ok"], res)
            self.assertTrue(res["match"])
            self.assertEqual(res["attempts"], 1)
            self.assertFalse(res["retry"])
            self.assertFalse(res["variant_switch"])
            self.assertEqual(res["out_bytes"], 16384)
            self.assertTrue(res["output_size_ok"])
            self.assertEqual(res["out_sha256"], R.PINNED[R.EXPECTED_NAME][1])
            self.assertEqual(res["compare_bytes"], 2048)
            self.assertEqual(res["undefined_rows"],
                             ["1", "2", "3", "4", "5", "6", "7"])
            with open(os.path.join(res["evidence_dir"], "result.json")) as fh:
                j = json.load(fh)
            self.assertTrue(j["ok"])
            self.assertFalse(os.path.exists(
                os.path.join(res["evidence_dir"], "FROZEN.json")))
            self.assertTrue(any(c[0] == "push" for c in calls))
            self.assertTrue(any(c[0] == "pull" for c in calls))
            self.assertTrue(any(c[0] == "shell" and "rm -rf" in c[1]
                                for c in calls))

    def test_mock_run_mismatch_fails_freezes_and_cleans_up(self):
        with tempfile.TemporaryDirectory() as td:
            res, calls = self._mock_run(td, b"\xff" * 2048)
            self.assertFalse(res["ok"])
            self.assertFalse(res["match"])
            self.assertEqual(res["failed_at"], "compare")
            self.assertTrue(any(c[0] == "shell" and c[1].startswith("rm -rf")
                                for c in calls))
            self.assertTrue(res["cleanup"]["ok"])
            self.assertTrue(os.path.isfile(
                os.path.join(res["evidence_dir"], "FROZEN.json")))

    def test_mock_run_short_output_fails(self):
        with open(os.path.join(self.art, R.EXPECTED_NAME), "rb") as fh:
            expected = fh.read()
        with tempfile.TemporaryDirectory() as td:
            res, _ = self._mock_run(td, expected, full_len=2048)
            self.assertFalse(res["ok"])
            self.assertEqual(res["failed_at"], "compare")
            self.assertFalse(res["output_size_ok"])

    def test_mock_run_runner_failure_skips_pull(self):
        with tempfile.TemporaryDirectory() as td:
            res, calls = self._mock_run(td, b"", runner_rc=1)
            self.assertFalse(res["ok"])
            self.assertEqual(res["failed_at"], "runner")
            self.assertFalse(any(c[0] == "pull" for c in calls))
            self.assertTrue(os.path.isfile(
                os.path.join(res["evidence_dir"], "FROZEN.json")))

    def test_mock_run_health_before_failure_touches_no_adb(self):
        with tempfile.TemporaryDirectory() as td:
            res, calls = self._mock_run(td, b"", health_ok=False)
            self.assertFalse(res["ok"])
            self.assertEqual(res["failed_at"], "health_before")
            self.assertEqual(calls, [])
            self.assertTrue(os.path.isfile(
                os.path.join(res["evidence_dir"], "FROZEN.json")))


if __name__ == "__main__":
    unittest.main()
