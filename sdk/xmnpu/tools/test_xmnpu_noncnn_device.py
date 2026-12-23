#!/usr/bin/env python3
"""Offline/mocked tests for tools/xmnpu_noncnn_device.py.

No adb, no device, no repository artifacts are touched: the one real prepare
fixture runs into a TemporaryDirectory and every device path uses mocks.

Run:
  tools/mlvenv/bin/python tools/test_xmnpu_noncnn_device.py
"""
from __future__ import annotations

import contextlib
import glob
import io
import json
import os
import shutil
import sys
import tempfile
import unittest
import warnings
from unittest import mock

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import xmnpu_e2e_model as E  # noqa: E402
import xmnpu_noncnn_device as N  # noqa: E402

MID = "wide_deep_rec"


class NonCNNGateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(prefix="xmnpu_noncnn_gate_test_")
        cls.root = cls.tmp.name
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            cls.summary = N.prepare_models([MID], root=cls.root, quiet=True)
        if not os.path.isfile(os.path.join(cls.root, MID, "evidence.json")):
            raise AssertionError("prepare fixture did not create evidence: %r" % cls.summary)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def _ev(self):
        return N.load_evidence(MID, self.root)

    def test_prepare_ready_and_evidence(self):
        self.assertEqual(self.summary.get("ready"), [MID])
        self.assertEqual(self.summary.get("blocked"), [])
        ev = self._ev()
        self.assertTrue(ev["device"]["ready"])
        self.assertEqual(ev["device"]["blocked_reasons"], [])
        self.assertTrue(ev["compile"]["ok"])
        self.assertEqual(ev["compile"]["lowering"], "p1")
        self.assertTrue(ev["interpret"]["ok"])
        self.assertEqual(ev["compile"]["plan"]["sha256"],
                         N.P4_MATRIX_PLAN_SHA256[MID])
        self.assertEqual(ev["guard"]["formal"]["counts"]["errors"], 0)
        self.assertEqual(ev["guard"]["no_waiver"]["plan_error_count"], 0)
        self.assertTrue(ev["guard"]["pin_audit"]["all_elfs_in_baseline"])
        self.assertEqual(ev["guard"]["required_new_elf_pins"], [])
        for rel in ("plan.xkg", "device/manifest.json", "device/contract.json",
                    "guard/preflight.json", "guard/no_waiver.json"):
            self.assertTrue(os.path.isfile(os.path.join(self.root, MID, rel)), rel)

    def test_verify_evidence_ok_and_tamper(self):
        ev = self._ev()
        vi = N.verify_evidence(MID, self.root, ev)
        self.assertTrue(vi["ok"], vi["errors"])
        with tempfile.TemporaryDirectory(prefix="xmnpu_noncnn_tamper_") as other:
            dst = os.path.join(other, MID)
            shutil.copytree(os.path.join(self.root, MID), dst)
            with open(os.path.join(dst, "plan.xkg"), "ab") as fh:
                fh.write(b"\x00")
            with open(os.path.join(dst, "device", "plan.xkg"), "ab") as fh:
                fh.write(b"\x00")
            bad = N.verify_evidence(MID, other, ev)
            self.assertFalse(bad["ok"])
            self.assertTrue(any(e.startswith("plan.sha256") for e in bad["errors"]),
                            bad["errors"])
            self.assertTrue(any(e.startswith("staging.plan.file.sha256")
                                for e in bad["errors"]), bad["errors"])

    def test_prepare_refuses_frozen_evidence(self):
        with tempfile.TemporaryDirectory(prefix="xmnpu_noncnn_frozen_prep_") as root:
            md = os.path.join(root, MID)
            os.makedirs(md)
            frozen = os.path.join(md, "device_FROZEN.json")
            with open(frozen, "w", encoding="utf-8") as fh:
                json.dump({"schema": N.FROZEN_SCHEMA, "reason": "test"}, fh)
            summary = N.prepare_models([MID], root=root, quiet=True)
            self.assertEqual(summary["blocked"], [MID])
            self.assertFalse(summary["models"][MID]["device_ready"])
            self.assertTrue(os.path.isfile(frozen))
            self.assertFalse(os.path.isfile(os.path.join(md, "evidence.json")))

    def test_device_dry_run_never_uses_adb(self):
        with mock.patch.object(E, "_adb_run", side_effect=AssertionError("adb called")), \
                mock.patch.object(E, "probe_device", side_effect=AssertionError("probe called")):
            out = N.device_dry_run(MID, evidence_root=self.root)
        self.assertFalse(out["adb_used"])
        self.assertTrue(out["ready"], out.get("blocked_reasons"))
        self.assertTrue(out["verify_ok"])
        self.assertIn("flock -x 0", out["command_preview"])
        self.assertIn("timeout 60", out["command_preview"])
        self.assertIn("--in-file", out["command_preview"])
        self.assertEqual(out["command_preview"].count("flock -x 0"), 1)

    def test_health_parsers_and_transition(self):
        self.assertEqual(N._parse_boot_id("abc-123\n"), "abc-123")
        self.assertEqual(N._parse_uptime("12.5 99.0\n"), 12.5)
        self.assertIsNone(N._parse_uptime("bad"))
        self.assertEqual(N._parse_available_kb(
            "Filesystem 1K-blocks Used Available Use% Mounted on\n"
            "/dev 100000 1000 99000 1% /data\n"), 99000)
        self.assertIsNone(N._parse_available_kb("nonsense"))
        b = {"ok": True, "boot_id": "b1", "uptime_s": 10.0, "errors": []}
        a = {"ok": True, "boot_id": "b1", "uptime_s": 11.0, "errors": []}
        self.assertTrue(N.health_transition(b, a)["ok"])
        self.assertFalse(N.health_transition(b, {**a, "boot_id": "b2"})["ok"])
        self.assertFalse(N.health_transition(b, {**a, "uptime_s": 9.0})["ok"])
        self.assertFalse(N.health_transition(b, {"ok": False, "errors": ["root"]})["ok"])

    def test_device_health_ok_and_failures(self):
        responses = {
            "cat /proc/sys/kernel/random/boot_id": {"rc": 0, "stdout": "boot-1\n", "stderr": ""},
            "cat /proc/uptime": {"rc": 0, "stdout": "42.5 0.0\n", "stderr": ""},
            "getprop sys.boot_completed": {"rc": 0, "stdout": "1\n", "stderr": ""},
            "df -k /data/local/tmp": {"rc": 0, "stdout":
                "Filesystem 1K-blocks Used Available Use% Mounted on\n"
                "/dev 100000 1000 99000 1% /data\n", "stderr": ""},
            "test -e %s && echo yes || echo no" % E.DEVICE_LOCK:
                {"rc": 0, "stdout": "yes\n", "stderr": ""},
            'su -c "{ flock -n 0; } 0< %s && echo free || echo busy"' % E.DEVICE_LOCK:
                {"rc": 0, "stdout": "free\n", "stderr": ""},
        }
        calls = []

        def fake_adb(adb, serial, args, timeout=60.0):
            calls.append(list(args))
            return dict(responses.get(args[-1], {"rc": 1, "stdout": "", "stderr": "unknown"}))

        with mock.patch.object(E, "probe_device", return_value={"ok": True, "serial": "s"}):
            with mock.patch.object(E, "_adb_run", side_effect=fake_adb):
                h = N.device_health("adb", "s", timeout=5.0)
        self.assertTrue(h["ok"], h["errors"])
        self.assertEqual(h["boot_id"], "boot-1")
        self.assertEqual(h["uptime_s"], 42.5)
        self.assertEqual(h["data_available_kb"], 99000)
        self.assertTrue(h["devlock_present"])
        self.assertTrue(h["device_lock_free"])
        self.assertEqual(len(calls), 6)

        busy = dict(responses)
        busy['su -c "{ flock -n 0; } 0< %s && echo free || echo busy"' % E.DEVICE_LOCK] = {
            "rc": 0, "stdout": "busy\n", "stderr": ""}
        with mock.patch.object(E, "probe_device", return_value={"ok": True}):
            with mock.patch.object(E, "_adb_run",
                                   side_effect=lambda adb, serial, args, timeout=60.0:
                                   dict(busy.get(args[-1], {"rc": 1, "stdout": "", "stderr": ""}))):
                h2 = N.device_health("adb", "s", timeout=5.0)
        self.assertFalse(h2["ok"])
        self.assertFalse(h2["device_lock_free"])

        with mock.patch.object(E, "probe_device",
                               return_value={"ok": False, "reason": "root missing"}), \
                mock.patch.object(E, "_adb_run", side_effect=AssertionError("should not run")):
            h3 = N.device_health("adb", "s", timeout=5.0)
        self.assertFalse(h3["ok"])
        self.assertTrue(any("root missing" in e for e in h3["errors"]))

    def test_cleanup_remote_only_touches_its_own_paths(self):
        calls = []

        def fake_adb(adb, serial, args, timeout=60.0):
            calls.append(list(args))
            return {"rc": 0, "stdout": "", "stderr": ""}

        with mock.patch.object(E, "_adb_run", side_effect=fake_adb):
            r = N.cleanup_remote("adb", "s", N.DEFAULT_REMOTE_ROOT, MID)
        self.assertTrue(r["ok"], r["errors"])
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[0][-1],
                         "rm -rf -- %s/%s" % (N.DEFAULT_REMOTE_ROOT, MID))
        self.assertEqual(calls[1][-1],
                         "rm -f -- %s/xmnpu_kgraph_run" % N.DEFAULT_REMOTE_ROOT)
        with mock.patch.object(E, "_adb_run", side_effect=AssertionError("should not run")):
            bad = N.cleanup_remote("adb", "s", "/tmp/not-allowed", MID)
            bad2 = N.cleanup_remote("adb", "s", N.DEFAULT_REMOTE_ROOT, "not-a-model")
        self.assertFalse(bad["ok"])
        self.assertFalse(bad2["ok"])

    def test_command_args_and_output_compare(self):
        cmd = E.build_device_command("/data/local/tmp/fsr4_npu/xmnpu/p4/wide_deep_rec",
                                     "/data/local/tmp/fsr4_npu/xmnpu/p4/xmnpu_kgraph_run",
                                     ["--in-file", "b:inputs/in_0.bin",
                                      "--out-file", "o:outputs/out_0.bin"], 60)
        self.assertIn("su -c", cmd)
        self.assertIn("flock -x 0", cmd)
        self.assertIn("timeout 60", cmd)
        self.assertIn("--in-file b:inputs/in_0.bin", cmd)
        self.assertIn("--out-file o:outputs/out_0.bin", cmd)
        policy = E.make_tolerance_policy("f16")
        ref = {"logits": np.linspace(-1, 1, 16, dtype=np.float32)}
        ok = E.compare_outputs_policy(ref, dict(ref), policy)
        self.assertTrue(ok["pass"], ok)
        bad = {"logits": ref["logits"] + np.float32(0.1)}
        self.assertFalse(E.compare_outputs_policy(ref, bad, policy)["pass"])

    def test_run_gate_requires_window_and_valid_timeout(self):
        out = N.run_device_gate(MID, window_approved=False, adb="adb", serial="s")
        self.assertTrue(out["blocked"])
        self.assertIn("E_WINDOW_NOT_APPROVED", out["blocked_reason"])
        self.assertFalse(out["ran"])
        out2 = N.run_device_gate(MID, window_approved=True, adb="adb", serial="s", timeout=0)
        self.assertTrue(out2["blocked"])
        self.assertIn("E_TIMEOUT_RANGE", out2["blocked_reason"])

    def _fake_gate_env(self, health_before, health_after, run_result, ok=True):
        calls = {"run": [], "health": 0, "cleanup": [], "verify": 0, "guard": 0, "load": 0}

        def load(mid, root):
            calls["load"] += 1
            return {"schema": N.SCHEMA, "model": {"id": mid},
                    "compile": {"plan": {"sha256": "abc"}},
                    "device": {"ready": True, "runner": {"path": None}}}

        def verify(mid, root, ev):
            calls["verify"] += 1
            return {"ok": ok, "errors": [] if ok else ["E_VERIFY"]}

        def guard(ev, model_dir):
            calls["guard"] += 1
            return {"ok": ok, "error": None if ok else "guard failed"}

        def context(mid, model_dir, ev):
            return ({}, {}, {}, {"outputs": {"y": np.zeros(1, dtype=np.float32)}})

        def health(adb, serial, timeout):
            calls["health"] += 1
            return health_before if calls["health"] == 1 else health_after

        def run(mid, **kwargs):
            calls["run"].append(kwargs)
            return run_result

        def cleanup(adb, serial, remote_root, mid):
            calls["cleanup"].append((adb, serial, remote_root, mid))
            return {"ok": True, "errors": []}

        return calls, dict(load_fn=load, verify_fn=verify, guard_fn=guard, context_fn=context,
                           health_fn=health, run_device_fn=run, cleanup_fn=cleanup,
                           evidence_root=self.root)

    def test_run_gate_success_mocked(self):
        before = {"ok": True, "boot_id": "b1", "uptime_s": 10.0, "errors": []}
        after = {"ok": True, "boot_id": "b1", "uptime_s": 11.0, "errors": []}
        calls, kw = self._fake_gate_env(
            before, after, {"ran": True, "ok": True, "max_abs": 1e-5, "max_ulp": 1.0,
                            "outputs": {"y": {"pass": True}}})
        with mock.patch.object(E, "_adb_run", side_effect=AssertionError("adb should be mocked")):
            out = N.run_device_gate(MID, window_approved=True, adb="adb", serial="s",
                                    timeout=45, remote_root=N.DEFAULT_REMOTE_ROOT, **kw)
        self.assertTrue(out["ok"], out.get("blocked_reason"))
        self.assertTrue(out["ran"])
        self.assertEqual(calls["run"].__len__(), 1)
        self.assertEqual(calls["run"][0]["timeout"], 45)
        self.assertEqual(calls["run"][0]["adb"], "adb")
        self.assertEqual(calls["run"][0]["serial"], "s")
        self.assertEqual(calls["run"][0]["remote_root"], N.DEFAULT_REMOTE_ROOT)
        self.assertIsInstance(calls["run"][0]["golden_outputs"], dict)
        self.assertEqual(calls["health"], 2)
        self.assertEqual(len(calls["cleanup"]), 1)
        self.assertTrue(glob.glob(os.path.join(self.root, MID, "device_result_*.json")))
        self.assertFalse(os.path.exists(os.path.join(self.root, MID, "device_FROZEN.json")))

    def test_run_gate_failure_freezes_and_blocks_rerun(self):
        with tempfile.TemporaryDirectory(prefix="xmnpu_noncnn_freeze_") as root:
            # root has to contain the model dir; use the temp root itself
            mid = MID
            os.makedirs(os.path.join(root, mid), exist_ok=True)
            good = {"ok": True, "boot_id": "b1", "uptime_s": 10.0, "errors": []}
            good2 = {"ok": True, "boot_id": "b1", "uptime_s": 11.0, "errors": []}
            calls, kw = self._fake_gate_env(good, good2,
                                            {"ran": True, "ok": False, "error": "output mismatch"})
            kw["evidence_root"] = root
            out = N.run_device_gate(mid, window_approved=True, adb="adb", serial="s", **kw)
            self.assertFalse(out["ok"])
            self.assertTrue(out.get("frozen"))
            self.assertTrue(os.path.isfile(os.path.join(root, mid, "device_FROZEN.json")))
            self.assertTrue(glob.glob(os.path.join(root, mid, "device_result_*.json")))
            # second attempt must be refused before load/verify/health/run
            calls2, kw2 = self._fake_gate_env(good, good2, {"ran": True, "ok": True})
            kw2["evidence_root"] = root
            out2 = N.run_device_gate(mid, window_approved=True, adb="adb", serial="s", **kw2)
            self.assertTrue(out2["blocked"])
            self.assertIn("E_FROZEN", out2["blocked_reason"])
            self.assertEqual(calls2["load"], 0)
            self.assertEqual(len(calls2["run"]), 0)

    def test_run_gate_health_before_blocks_without_runner(self):
        with tempfile.TemporaryDirectory(prefix="xmnpu_noncnn_health_") as root:
            os.makedirs(os.path.join(root, MID), exist_ok=True)
            bad = {"ok": False, "errors": ["root lost"]}
            calls, kw = self._fake_gate_env(bad, bad, {"ran": True, "ok": True})
            kw["evidence_root"] = root
            out = N.run_device_gate(MID, window_approved=True, adb="adb", serial="s", **kw)
            self.assertTrue(out["blocked"])
            self.assertIn("E_HEALTH_BEFORE", out["blocked_reason"])
            self.assertEqual(len(calls["run"]), 0)
            self.assertEqual(len(calls["cleanup"]), 0)
            self.assertFalse(os.path.exists(os.path.join(root, MID, "device_FROZEN.json")))

    def test_cli_refuses_run_device_without_window_flag(self):
        err = io.StringIO()
        with contextlib.redirect_stderr(err), contextlib.redirect_stdout(io.StringIO()):
            rc = N.main(["--run-device", "--model", MID])
        self.assertEqual(rc, 2)
        self.assertIn("REFUSED", err.getvalue())


if __name__ == "__main__":
    unittest.main(verbosity=2)
