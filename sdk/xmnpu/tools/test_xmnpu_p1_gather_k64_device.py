#!/usr/bin/env python3
"""Host-only tests for the P1 Gather K>64 single-window device runner.

No adb/device access.  The runner's adb layer is replaced by an in-process
fake for the single-window state-machine tests.  Artifact reproduction and
the strict guard preflight run locally.
"""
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

import xmnpu_p1_gather_k64_device as D


def good_output():
    expected = open(os.path.join(D.ART_DIR, D.EXPECTED_NAME), "rb").read()
    return expected + b"\x00" * (D.OUTPUT_BYTES - len(expected))


class FakeAdb:
    """Minimal stateless adb shell/push/pull emulator for run_once."""

    def __init__(self, runner_rc=0, adb_rc=0, out=None, pull_ok=True):
        self.runner_rc = runner_rc
        self.adb_rc = adb_rc
        self.out = good_output() if out is None else out
        self.pull_ok = pull_ok
        self.calls = []
        self.runs = 0

    def __call__(self, *args, timeout=30):
        self.calls.append((args, timeout))
        a0 = args[0]
        if a0 == "devices":
            return 0, "List of devices attached\n%s\tdevice\n" % D.DEVICE
        if a0 == "shell":
            cmd = args[1]
            if cmd == "cat /proc/sys/kernel/random/boot_id":
                return 0, "boot-test-1\n"
            if cmd == "cat /proc/uptime":
                return 0, "1200.50 900.00\n"
            if cmd == "su -c id":
                return 0, "uid=0(root) gid=0(root)\n"
            if cmd.startswith("mkdir -p "):
                return 0, ""
            if cmd.startswith('su -c "sh '):
                self.runs += 1
                return self.adb_rc, "RUNNER_RC=%d\n" % self.runner_rc
            if cmd.startswith("rm -rf "):
                return 0, ""
        if a0 == "push":
            if not os.path.isfile(args[1]):
                return 1, "missing local file"
            if not args[2].startswith(D.DEV_ROOT + "/"):
                return 1, "remote path escapes DEV_ROOT"
            return 0, ""
        if a0 == "pull":
            if not self.pull_ok:
                return 1, "pull failed"
            with open(args[2], "wb") as fh:
                fh.write(self.out)
            return 0, ""
        raise AssertionError("unexpected adb call: %r" % (args,))

    def pushes(self):
        return [c[0][2] for c in self.calls if c[0][0] == "push"]


class ArtifactTests(unittest.TestCase):
    def test_frozen_artifacts_present_and_pinned(self):
        self.assertEqual(D.check_artifacts(), [])
        self.assertEqual(set(os.listdir(D.ART_DIR)), set(D.PINNED))

    def test_reproduction_matches_frozen_bytes(self):
        with tempfile.TemporaryDirectory() as td:
            out = os.path.join(td, "repro")
            D.generate_artifacts(out)
            self.assertEqual(sorted(os.listdir(out)), sorted(D.PINNED))
            for name in D.PINNED:
                a = open(os.path.join(out, name), "rb").read()
                b = open(os.path.join(D.ART_DIR, name), "rb").read()
                self.assertEqual(a, b, name)

    def test_generate_refuses_nonempty_target(self):
        with tempfile.TemporaryDirectory() as td:
            with open(os.path.join(td, "keep"), "w") as fh:
                fh.write("x")
            with self.assertRaises(RuntimeError):
                D.generate_artifacts(td)

    def test_detects_tampered_sha(self):
        with tempfile.TemporaryDirectory() as td:
            dst = os.path.join(td, "a")
            shutil.copytree(D.ART_DIR, dst)
            p = os.path.join(dst, D.EXPECTED_NAME)
            data = bytearray(open(p, "rb").read())
            data[0] ^= 1
            open(p, "wb").write(data)
            problems = D.check_artifacts(dst)
            self.assertTrue(any("sha256 mismatch" in x for x in problems))

    def test_detects_unexpected_and_missing(self):
        with tempfile.TemporaryDirectory() as td:
            dst = os.path.join(td, "a")
            shutil.copytree(D.ART_DIR, dst)
            open(os.path.join(dst, "junk"), "w").write("x")
            problems = D.check_artifacts(dst)
            self.assertTrue(any("unexpected artifact files" in x
                                for x in problems))
            os.remove(os.path.join(dst, "junk"))
            os.remove(os.path.join(dst, "expected.bin"))
            problems = D.check_artifacts(dst)
            self.assertTrue(any("missing artifact files" in x
                                for x in problems))


class GuardTests(unittest.TestCase):
    def test_summary_predicate(self):
        good = ("== PLAN /x : PASS (strict=True errors=0 warnings=0 "
                "infos=0 waived=163) ==\n")
        self.assertTrue(D.guard_summary_ok(good, 0))
        self.assertFalse(D.guard_summary_ok(good, 1))
        self.assertFalse(D.guard_summary_ok(
            good.replace("errors=0", "errors=1"), 0))
        self.assertFalse(D.guard_summary_ok(
            good.replace("warnings=0", "warnings=1"), 0))
        self.assertFalse(D.guard_summary_ok("PASS (strict=True errors=0)\n", 0))

    def test_real_guard_preflight_strict(self):
        problems, out = D.preflight_problems()
        self.assertEqual(problems, [])
        self.assertTrue(D.guard_summary_ok(out, 0))
        self.assertIn("strict=True errors=0", out)


class ScriptAndCompareTests(unittest.TestCase):
    def test_compare_output(self):
        expected = open(os.path.join(D.ART_DIR, D.EXPECTED_NAME), "rb").read()
        good = good_output()
        self.assertTrue(D.compare_output(good, expected))
        self.assertFalse(D.compare_output(good[:140], expected))
        self.assertFalse(D.compare_output(good + b"\x00", expected))
        bad_tail = bytearray(good)
        bad_tail[-1] = 1
        self.assertFalse(D.compare_output(bytes(bad_tail), expected))
        bad_head = bytearray(good)
        bad_head[0] ^= 1
        self.assertFalse(D.compare_output(bytes(bad_head), expected))
        self.assertFalse(D.compare_output(good, expected[:-1]))

    def test_run_script_contract(self):
        script = D._run_script("/data/local/tmp/fsr4_npu/xmnpu/p1gather_k64_20261224_120000")
        self.assertIn("exec 0< /data/local/tmp/fsr4_npu/.devlock", script)
        self.assertIn("flock -x 0", script)
        self.assertIn("timeout 30 ../xmnpu_kgraph_run", script)
        for name, fname in D.INPUTS:
            self.assertIn("--in-file %s:%s" % (name, fname), script)
        self.assertIn("--out-file Y:out_Y.bin", script)
        self.assertIn("echo RUNNER_RC=$rc", script)
        with tempfile.TemporaryDirectory() as td:
            p = os.path.join(td, "run.sh")
            open(p, "w").write(script)
            cp = subprocess.run(["sh", "-n", p], capture_output=True,
                                text=True, timeout=10)
            self.assertEqual(cp.returncode, 0, cp.stderr)

    def test_timestamp_and_remote_path(self):
        D.validate_timestamp("20261224_120000")
        for bad in ("", "x", "20261224_1200", "20261224_1200000",
                    "../20261224_120000"):
            with self.assertRaises(ValueError):
                D.validate_timestamp(bad)
        self.assertEqual(
            D.remote_dir_for("20261224_120000"),
            "/data/local/tmp/fsr4_npu/xmnpu/p1gather_k64_20261224_120000")


class TransitionTests(unittest.TestCase):
    def h(self, boot="b1", uptime="100.0 50.0", uid="uid=0(root)"):
        return {"ok": True, "boot_id": boot, "uptime": uptime, "id": uid,
                "problems": []}

    def test_ok(self):
        self.assertEqual(D._check_transition(self.h(), self.h(uptime="101.0 50.0")), [])

    def test_boot_change(self):
        p = D._check_transition(self.h(), self.h(boot="b2"))
        self.assertTrue(any("boot_id changed" in x for x in p))

    def test_uptime_regression_and_parse(self):
        p = D._check_transition(self.h(), self.h(uptime="99.0 50.0"))
        self.assertTrue(any("uptime not monotonic" in x for x in p))
        p = D._check_transition(self.h(), self.h(uptime="garbage"))
        self.assertTrue(any("uptime not parseable" in x for x in p))

    def test_root_lost(self):
        p = D._check_transition(self.h(), self.h(uid="uid=2000(shell)"))
        self.assertTrue(any("root lost" in x for x in p))


class RunOnceTests(unittest.TestCase):
    def setUp(self):
        self.td = tempfile.TemporaryDirectory()
        self.addCleanup(self.td.cleanup)

    def run_with(self, fake, ts="20261224_120000", guard_out=""):
        with mock.patch.object(D, "adb", fake):
            return D.run_once(timestamp=ts, evidence_parent=self.td.name,
                              guard_out=guard_out)

    def test_success_single_window(self):
        fake = FakeAdb()
        guard_line = ("== PLAN /x : PASS (strict=True errors=0 warnings=0 "
                      "infos=0 waived=163) ==\n")
        res = self.run_with(fake, guard_out=guard_line)
        self.assertTrue(res["ok"], res)
        self.assertEqual(res["attempts"], 1)
        self.assertFalse(res["retry"])
        self.assertFalse(res["variant_switch"])
        self.assertTrue(res["match"])
        self.assertTrue(res["output_size_ok"])
        self.assertEqual(res["out_bytes"], D.OUTPUT_BYTES)
        self.assertEqual(res["out_sha256"], D.PINNED[D.EXPECTED_NAME][1])
        self.assertEqual(res["out_full_sha256"],
                         D._sha256_bytes(good_output()))
        self.assertEqual(res["health_before"]["boot_id"], "boot-test-1")
        self.assertEqual(res["transition_problems"], [])
        self.assertTrue(res["cleanup"]["ok"])
        self.assertEqual(fake.runs, 1)
        self.assertEqual(len(fake.pushes()),
                         len(D.ELF_NAMES) + 1 + len(D.INPUTS) + 1)
        pushes = fake.pushes()
        self.assertTrue(any(p.endswith("/elf30_gatherFloat.elf") for p in pushes))
        self.assertTrue(any(p.endswith("/demo_add_f16_copy.elf") for p in pushes))
        self.assertTrue(any(p.endswith("/plan.xkg") for p in pushes))
        for _, fname in D.INPUTS:
            self.assertTrue(any(p.endswith("/" + fname) for p in pushes))
        ev = res["evidence_dir"]
        self.assertTrue(os.path.isfile(os.path.join(ev, "result.json")))
        self.assertFalse(os.path.exists(os.path.join(ev, "FROZEN.json")))
        self.assertTrue(os.path.isfile(os.path.join(ev, "sha256sums.txt")))
        self.assertEqual(open(os.path.join(ev, "guard_summary.txt")).read(),
                         guard_line)
        runner_txt = open(os.path.join(ev, "runner.txt")).read()
        self.assertIn("RUNNER_RC=0", runner_txt)
        script = open(os.path.join(ev, "run_gather_k64.sh")).read()
        self.assertIn("flock -x 0", script)
        with open(os.path.join(ev, "result.json")) as fh:
            saved = json.load(fh)
        self.assertTrue(saved["ok"])
        # Cleanup removed only the remote evidence temp directory.
        rm = [c[0] for c in fake.calls
              if c[0][0] == "shell" and c[0][1].startswith("rm -rf ")]
        self.assertEqual(len(rm), 1)
        self.assertIn("p1gather_k64_20261224_120000", rm[0][1])

    def test_runner_failure_freezes_no_retry(self):
        fake = FakeAdb(runner_rc=1)
        res = self.run_with(fake)
        self.assertFalse(res["ok"])
        self.assertEqual(res["failed_at"], "runner")
        self.assertEqual(res["attempts"], 1)
        self.assertEqual(fake.runs, 1)
        self.assertTrue(res["pull"].get("skipped"))
        self.assertTrue(os.path.isfile(
            os.path.join(res["evidence_dir"], "FROZEN.json")))
        self.assertTrue(res["cleanup"]["ok"])

    def test_mismatch_freezes(self):
        fake = FakeAdb(out=b"\x00" * D.OUTPUT_BYTES)
        res = self.run_with(fake)
        self.assertFalse(res["ok"])
        self.assertEqual(res["failed_at"], "compare")
        self.assertFalse(res["match"])
        self.assertTrue(res["output_size_ok"])
        self.assertTrue(os.path.isfile(
            os.path.join(res["evidence_dir"], "FROZEN.json")))
        self.assertTrue(res["cleanup"]["ok"])

    def test_short_or_bad_tail_output_fails_compare(self):
        for i, out in enumerate(
                (good_output()[:140], good_output()[:-1] + b"\x01")):
            with self.subTest(len=len(out)):
                ts = "20261224_12000%d" % (i + 1)
                res = self.run_with(FakeAdb(out=out), ts=ts)
                self.assertFalse(res["ok"])
                self.assertEqual(res["failed_at"], "compare")

    def test_health_before_failure_never_touches_adb(self):
        bad = {"ok": False, "boot_id": "", "uptime": "",
               "id": "", "problems": ["adb unavailable"]}
        with mock.patch.object(D, "device_health", return_value=bad), \
                mock.patch.object(D, "adb", side_effect=AssertionError) as adbm:
            res = D.run_once(timestamp="20261224_120002",
                             evidence_parent=self.td.name)
        self.assertFalse(res["ok"])
        self.assertEqual(res["failed_at"], "health_before")
        self.assertEqual(adbm.call_count, 0)
        self.assertTrue(res["cleanup"]["skipped"])
        self.assertTrue(os.path.isfile(
            os.path.join(res["evidence_dir"], "FROZEN.json")))

    def test_transition_failure_marks_window_failed(self):
        fake = FakeAdb()
        h0 = {"ok": True, "boot_id": "b1", "uptime": "100.0 1.0",
              "id": "uid=0(root)", "problems": []}
        h1 = {"ok": True, "boot_id": "b2", "uptime": "101.0 1.0",
              "id": "uid=0(root)", "problems": []}
        with mock.patch.object(D, "device_health", side_effect=[h0, h1]):
            res = self.run_with(fake)
        self.assertFalse(res["ok"])
        self.assertEqual(res["failed_at"], "health_after")
        self.assertTrue(any("boot_id changed" in x
                            for x in res["transition_problems"]))
        self.assertTrue(res["cleanup"]["ok"])
        self.assertTrue(os.path.isfile(
            os.path.join(res["evidence_dir"], "FROZEN.json")))

    def test_existing_evidence_refused_before_adb(self):
        ts = "20261224_120003"
        os.makedirs(os.path.join(
            self.td.name, "evidence_gather_k64_" + ts))
        with mock.patch.object(D, "adb", side_effect=AssertionError) as adbm:
            with self.assertRaises(RuntimeError):
                D.run_once(timestamp=ts, evidence_parent=self.td.name)
        self.assertEqual(adbm.call_count, 0)

    def test_health_after_request_failure(self):
        fake = FakeAdb(runner_rc=0)
        # First check passes via fake adb, then make device_health report a
        # failed post-run check while keeping transition empty (root loss).
        bad_after = {"ok": False, "boot_id": "boot-test-1",
                     "uptime": "1201.0 900.0", "id": "uid=2000(shell)",
                     "problems": ["root uid=0 missing"]}
        with mock.patch.object(D, "device_health",
                               side_effect=[{
                                   "ok": True, "boot_id": "boot-test-1",
                                   "uptime": "1200.5 900.0",
                                   "id": "uid=0(root)", "problems": []},
                                   bad_after]):
            res = self.run_with(fake)
        self.assertFalse(res["ok"])
        self.assertEqual(res["failed_at"], "health_after")
        self.assertTrue(res["cleanup"]["ok"])


class CliTests(unittest.TestCase):
    def test_check_cli_pass_host_only(self):
        cp = subprocess.run(
            [sys.executable, os.path.join(HERE, "xmnpu_p1_gather_k64_device.py"),
             "--check"],
            cwd=ROOT, capture_output=True, text=True, timeout=120)
        self.assertEqual(cp.returncode, 0, cp.stderr + cp.stdout)
        self.assertIn("GATHER K>64 CHECK: PASS", cp.stdout)
        self.assertIn("host-only", cp.stdout)

    def test_run_requires_confirm_and_never_reaches_adb(self):
        with mock.patch.object(D, "adb", side_effect=AssertionError) as adbm:
            self.assertEqual(D.main(["--run"]), 2)
        self.assertEqual(adbm.call_count, 0)

    def test_no_mode_refused(self):
        self.assertEqual(D.main([]), 2)


if __name__ == "__main__":
    unittest.main()
