#!/usr/bin/env python3
"""Offline tests for the P2-AB0 single-window runner (no adb/device)."""
from __future__ import annotations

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

import xmnpu_p2_gemm_ab_device as GD  # noqa: E402
import xmnpu_p2_gemm_ab_run as R  # noqa: E402
import xmnpu_p2_gemm_static_device as SD  # noqa: E402


class RunTest(unittest.TestCase):
    def test_cli_refuses_run_without_confirm(self):
        cp = subprocess.run(
            [sys.executable, os.path.join(HERE, "xmnpu_p2_gemm_ab_run.py"),
             "--run"], cwd=ROOT, capture_output=True, text=True, timeout=30)
        self.assertEqual(cp.returncode, 3)
        self.assertIn("--confirm-window", cp.stderr)

    def test_run_script_has_lock_timeout_and_ab0_buffers(self):
        s = R._run_script("/data/local/tmp/fsr4_npu/xmnpu/p2gemm_ab0_123")
        self.assertIn("flock -x 0", s)
        self.assertIn("timeout 30", s)
        self.assertIn("--in-file a:gemm_ab0_m3k2n512.input.bin", s)
        self.assertIn("--out-file c:out_ab0.bin", s)
        self.assertIn("../xmnpu_kgraph_run", s)
        self.assertNotIn("--reuse-subgraph", s)

    def test_remote_dir_rejects_bad_timestamp(self):
        for bad in ("", "20261224", "2026-12-24", "20261224_0000x0"):
            with self.assertRaises(ValueError):
                R.remote_dir_for(bad)
        self.assertEqual(R.remote_dir_for("20261224_000000"),
                         "/data/local/tmp/fsr4_npu/xmnpu/p2gemm_ab0_20261224_000000")

    def test_compare_output_requires_compare_bytes(self):
        self.assertTrue(R.compare_output(b"\0" * R.EXPECTED_BYTES, True))
        self.assertFalse(R.compare_output(b"\0" * (R.EXPECTED_BYTES - 1), True))
        self.assertFalse(R.compare_output(b"\0" * R.EXPECTED_BYTES, False))

    def _mock_run(self, td, got_cmp, full_len=16384, runner_rc=0):
        with open(os.path.join(R.ART_DIR, R.EXPECTED_NAME), "rb") as fh:
            expected = fh.read()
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
                    fh.write(got_cmp + b"\0" * (full_len - len(got_cmp)))
                return 0, ""
            if args[0] == "shell" and args[1].startswith("rm -rf"):
                return 0, ""
            raise AssertionError("unexpected adb call: %r" % (args,))

        with mock.patch.object(SD, "device_health", return_value=health), \
             mock.patch.object(SD, "adb", side_effect=fake_adb), \
             mock.patch.object(SD, "_check_transition", return_value=[]):
            res = R.run_once(timestamp="20261224_000001",
                             evidence_parent=td, guard_out="GUARD")
        return res, calls, expected

    def test_mock_run_pass_writes_evidence(self):
        with tempfile.TemporaryDirectory() as td, \
                open(os.path.join(R.ART_DIR, R.EXPECTED_NAME), "rb") as fh:
            expected = fh.read()
        with tempfile.TemporaryDirectory() as td:
            res, calls, _ = self._mock_run(td, expected)
            self.assertTrue(res["ok"], res)
            self.assertTrue(res["match"])
            self.assertEqual(res["attempts"], 1)
            self.assertFalse(res["retry"])
            self.assertFalse(res["variant_switch"])
            self.assertEqual(res["out_bytes"], 16384)
            self.assertTrue(res["output_size_ok"])
            self.assertEqual(res["out_sha256"], GD.PINNED["expected"])
            self.assertTrue(os.path.isfile(
                os.path.join(res["evidence_dir"], "result.json")))
            with open(os.path.join(res["evidence_dir"], "result.json")) as fh:
                j = json.load(fh)
            self.assertTrue(j["ok"])
            self.assertTrue(any(c[0] == "push" for c in calls))
            self.assertTrue(any(c[0] == "pull" for c in calls))
            self.assertTrue(any("flock" in c[1] for c in calls
                                if c[0] == "shell" and c[1].startswith("su"))
                            or any(c[0] == "shell" and "su -c" in c[1]
                                   for c in calls))

    def test_mock_run_mismatch_fails_and_cleans_up(self):
        with tempfile.TemporaryDirectory() as td:
            res, calls, expected = self._mock_run(
                td, b"\xff" * R.EXPECTED_BYTES)
            self.assertFalse(res["ok"])
            self.assertFalse(res["match"])
            self.assertEqual(res["failed_at"], "compare")
            self.assertTrue(any(c[0] == "shell" and c[1].startswith("rm -rf")
                                for c in calls))
            self.assertTrue(res["cleanup"]["ok"])


if __name__ == "__main__":
    unittest.main()
