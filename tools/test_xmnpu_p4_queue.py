#!/usr/bin/env python3
"""Local-only tests for xmnpu_p4_queue (no adb, no device, no real E2E compile)."""
from __future__ import annotations

import contextlib
import hashlib
import io
import json
import os
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import xmnpu_p4_queue as Q  # noqa: E402


def _write(path: str, obj) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def _m1_report(mid: str, *, sha=None, nbytes=None, tb=None, mode="device") -> dict:
    reg = Q.PLAN_REGISTRY[mid]
    sha = reg["sha256"] if sha is None else sha
    nbytes = reg["bytes"] if nbytes is None else nbytes
    tb = reg["tile_backend"] if tb is None else tb
    return {
        "id": mid, "mode": mode, "status": "pass", "ok": True,
        "precision": "f16", "tile_backend": tb,
        "golden": {"path": "models/golden/%s.npz" % mid},
        "summary": {"plan_sha256": sha, "plan_bytes": nbytes, "tile_backend": tb},
        "checks": {
            "compile": {"elapsed_ms": 1.0,
                        "plan": {"sha256": sha, "bytes": nbytes}},
            "local": {"ok": True, "interpret_ms": 1.0, "max_abs": 0.0,
                      "max_ulp": 0, "fail_count": 0},
            "guard": {"ok": True, "errors_total": 0, "warnings_total": 0,
                      "counts": {}, "elapsed_s": 0.0},
            "staging": {"ok": True, "plan_node_count": 100, "split_nodes": None,
                        "in_file_count": 1, "in_arg_bytes": 64, "in_list": False},
            "device": ({"ok": True, "ran": True, "rc": 0,
                        "max_abs": 0.0, "fail_count": 0, "steps": []}
                       if mode == "device" else {"ok": None, "ran": False}),
        },
        "blockers": [],
    }


def _int8_report(mid: str, *, ref=True, sha=None, nbytes=None) -> dict:
    """Minimal report accepted by check_int8_ready (local PASS, f32 route)."""
    sha = (sha or ("a" * 64)) if sha is None else sha
    nbytes = 123456 if nbytes is None else nbytes
    gp = "models/golden/%s.ref.npz" % mid if ref else "models/golden/%s.ort.npz" % mid
    gs = ("onnx.reference.ReferenceEvaluator/int32"
          if ref else "onnxruntime.CPUExecutionProvider 1.32.0")
    return {
        "id": mid, "mode": "local", "status": "pass", "ok": True,
        "precision": "f32", "precision_requested": "f16",
        "tile_backend": "off",
        "tolerance": {"quantized": True, "precision": "exact",
                      "gate": "bitwise_exact", "atol": 0.0, "rtol": 0.0},
        "golden": {"path": gp, "meta": {"golden_source": gs}},
        "summary": {"plan_sha256": sha, "plan_bytes": nbytes,
                    "tile_backend": "off"},
        "checks": {
            "compile": {"elapsed_ms": 1.0,
                        "plan": {"sha256": sha, "bytes": nbytes}},
            "local": {"ok": True, "max_abs": 0.1, "fail_count": 0},
            "guard": {"ok": True, "errors_total": 0, "warnings_total": 0},
            "staging": {"ok": True, "plan_node_count": 100},
            "golden": {"ok": True, "path": gp, "golden_source": gs},
            "device": {"ok": None, "ran": False},
        },
        "blockers": [],
    }


def _make_reports(root: str) -> None:
    for mid in Q.MODEL_IDS:
        _write(os.path.join(root, "m1_%s.json" % mid), _m1_report(mid))


def _health(ok=True, boot="boot-A", root=True, mem=200000):
    return {"ok": ok, "boot_id": boot, "root_uid_0": root, "reason": None if ok else "bad",
            "checked_at": "2026-12-22T00:00:00Z", "uptime_s": 10.0,
            "mem_avail_kb": mem, "fsr4_npu_rc": 0}


def _argval(argv, flag, default=None):
    try:
        return argv[argv.index(flag) + 1]
    except (ValueError, IndexError):
        return default


def _read(path: str) -> bytes:
    with open(path, "rb") as f:
        return f.read()


class FakeRunner:
    """Writes E2E reports without spawning anything; records every invocation."""

    def __init__(self, *, fail_on=None, timeout_on=None, mutate=None):
        self.calls = []
        self.fail_on = fail_on
        self.timeout_on = timeout_on
        self.mutate = mutate

    def __call__(self, argv, timeout, env):
        self.calls.append(list(argv))
        if argv and argv[0] == "echo":
            return {"rc": 0, "timeout": False, "elapsed_s": 0.001,
                    "stdout": " ".join(argv[1:]) + "\n", "stderr": ""}
        assert argv[0] == Q.sys.executable or argv[0], argv
        is_local = "--local-only" in argv
        is_device = not is_local
        assert "--device" not in argv, argv
        mid = _argval(argv, "--models")
        rdir = _argval(argv, "--report-dir")
        tb = _argval(argv, "--tile-backend", "off")
        reg = Q.PLAN_REGISTRY[mid]
        rp = os.path.join(rdir, "m1_%s.json" % mid)
        if is_local:
            rep = _m1_report(mid, sha=reg["sha256"], nbytes=reg["bytes"],
                             tb=tb, mode="local")
        elif mid in Q.PENDING_INT8:
            info = Q.check_int8_ready(_argval(argv, "--report-dir"), mid)
            rep = _m1_report(mid, sha=reg["sha256"], nbytes=reg["bytes"],
                             tb="off", mode="device")
            rep["precision"] = "f32"
            rep["golden"] = {"path": "models/golden/%s.ref.npz" % mid}
        else:
            rep = _m1_report(mid, sha=reg["sha256"], nbytes=reg["bytes"],
                             tb=tb, mode="device")
        _write(rp, rep)
        if self.mutate:
            self.mutate(mid, is_device)
        if is_device and self.fail_on == mid:
            return {"rc": 8, "timeout": False, "elapsed_s": 1.0, "stdout": "",
                    "stderr": "fake device fail"}
        if is_device and self.timeout_on == mid:
            return {"rc": -9, "timeout": True, "elapsed_s": 2.0, "stdout": "",
                    "stderr": "fake timeout"}
        return {"rc": 0, "timeout": False, "elapsed_s": 0.01, "stdout": "ok",
                "stderr": ""}


class P4QueueTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="p4q_test_")
        self.root = self.tmp.name
        self.reports = os.path.join(self.root, "reports")
        os.makedirs(self.reports)
        _make_reports(self.reports)
        self.out = os.path.join(self.root, "out")
        self.devrep = os.path.join(self.root, "device_reports")
        os.makedirs(self.devrep)

    def tearDown(self):
        self.tmp.cleanup()

    def _plan(self, **kw):
        return Q.build_queue(reports_dir=self.reports, out_dir=self.out,
                             device_report_dir=self.devrep, run_ts="20261222_000001",
                             **kw)

    def test_dry_run_registry_and_command_shape(self):
        p = self._plan()
        self.assertTrue(p["summary"]["ready"])
        self.assertFalse(p["device_access"])
        self.assertFalse(p["executed"])
        self.assertEqual(p["summary"]["planned_models"], 15)
        self.assertEqual(len(p["models"]), 15)
        for m in p["models"]:
            self.assertTrue(m["ready"], m)
            self.assertIn("--local-only", m["preflight_argv"])
            self.assertNotIn("--device", m["preflight_argv"])
            self.assertNotIn("--device", m["device_argv"])
            self.assertNotIn("--local-only", m["device_argv"])
            self.assertEqual(_argval(m["device_argv"], "--models"), m["id"])
            self.assertEqual(_argval(m["device_argv"], "--tile-backend"),
                             m["tile_backend"])
            self.assertEqual(m["plan_sha256"], Q.PLAN_REGISTRY[m["id"]]["sha256"])
        self.assertEqual(_argval(p["models"][6]["device_argv"], "--tile-backend"),
                         "off")  # emotion_ferplus
        self.assertEqual(p["models"][5]["tile_backend"], "tileir")  # densenet
        self.assertEqual(p["models"][8]["tile_backend"], "tileir")  # googlenet

    def test_m1_report_mismatch_blocks(self):
        bad = _m1_report("mnist", sha="0" * 64)
        _write(os.path.join(self.reports, "m1_mnist.json"), bad)
        p = self._plan(ids=["mnist"])
        self.assertFalse(p["summary"]["ready"])
        codes = [b["code"] for b in p["summary"]["blockers"]]
        self.assertIn("E_PLAN_SHA_MISMATCH", codes)
        self.assertFalse(p["models"][0]["ready"])

    def test_int8_readiness_and_include(self):
        # Not ready initially: missing report blocks only when include_int8.
        p0 = self._plan()
        self.assertTrue(p0["summary"]["ready"])
        self.assertEqual(p0["int8_readiness"]["mobilenetv2_int8"]["ready"], False)
        p1 = self._plan(include_int8=True)
        self.assertFalse(p1["summary"]["ready"])
        self.assertEqual([m["kind"] for m in p1["models"][-2:]],
                         ["int8_model", "int8_model"])
        _write(os.path.join(self.reports, "m1_mobilenetv2_int8.json"),
               _int8_report("mobilenetv2_int8"))
        _write(os.path.join(self.reports, "m1_shufflenetv2_int8.json"),
               _int8_report("shufflenetv2_int8"))
        p2 = self._plan(include_int8=True)
        self.assertTrue(p2["summary"]["ready"])
        self.assertEqual(p2["summary"]["planned_models"], 17)
        for m in p2["models"][-2:]:
            self.assertTrue(m["ready"])
            self.assertEqual(m["tile_backend"], "off")
        # stale ORT golden must not pass
        _write(os.path.join(self.reports, "m1_mobilenetv2_int8.json"),
               _int8_report("mobilenetv2_int8", ref=False))
        p3 = self._plan(include_int8=True)
        self.assertFalse(p3["summary"]["ready"])
        self.assertIn("E_INT8_GOLDEN_NOT_REFERENCE",
                      [b["code"] for b in p3["summary"]["blockers"]])
        # exact-bitwise tolerance policy and requested f16 are enforced too
        bad_tol = _int8_report("mobilenetv2_int8")
        bad_tol["tolerance"]["gate"] = "atol_rtol"
        bad_tol["precision_requested"] = "f32"
        _write(os.path.join(self.reports, "m1_mobilenetv2_int8.json"), bad_tol)
        p4 = self._plan(include_int8=True)
        codes = [b["code"] for b in p4["summary"]["blockers"]]
        self.assertFalse(p4["summary"]["ready"])
        self.assertIn("E_INT8_TOLERANCE_NOT_EXACT", codes)
        self.assertIn("E_INT8_PRECISION_REQUESTED", codes)

    def test_pl1_probe_modes(self):
        p = self._plan(include_pl1=True)
        self.assertTrue(p["summary"]["ready"])
        self.assertEqual(p["summary"]["probe_status"], "pending_template")
        self.assertFalse(p["probe"]["ready"])
        q = self._plan(include_pl1=True,
                       pl1_command="echo probe --flag x")
        self.assertTrue(q["summary"]["ready"])
        self.assertEqual(q["probe"]["status"], "ready_external_command")
        self.assertEqual(q["probe"]["argv"], ["echo", "probe", "--flag", "x"])
        r = self._plan(include_pl1=True, pl1_command="")
        self.assertFalse(r["summary"]["ready"])
        self.assertIn("E_PL1_COMMAND_EMPTY",
                      [b["code"] for b in r["summary"]["blockers"]])

    def test_invalid_ids_and_snapshot(self):
        with self.assertRaises(ValueError):
            self._plan(ids=["mnist", "mnist"])
        with self.assertRaises(ValueError):
            self._plan(ids=["not-a-model"])
        snap_root = os.path.join(self.root, "snaproot")
        os.makedirs(snap_root)
        f = os.path.join(snap_root, "a.py")
        with open(f, "w") as fh:
            fh.write("x")
        h = hashlib.sha256(b"x").hexdigest()
        snap = os.path.join(self.root, "snap.json")
        _write(snap, {"files": {"a.py": h}})
        p = self._plan(ids=["mnist"], snapshot_file=snap, snapshot_root=snap_root)
        self.assertTrue(p["summary"]["ready"])
        self.assertEqual(p["snapshot"]["files"], 1)
        self.assertTrue(p["snapshot"]["ok"])
        with open(f, "w") as fh:
            fh.write("y")
        p2 = self._plan(ids=["mnist"], snapshot_file=snap, snapshot_root=snap_root)
        self.assertFalse(p2["summary"]["ready"])
        self.assertIn("E_SNAPSHOT_MISMATCH",
                      [b["code"] for b in p2["summary"]["blockers"]])

    def test_fake_queue_pass_writes_device_artifacts_only(self):
        plan = self._plan(ids=["mnist", "resnet18_v2", "densenet121"])
        before_main = _read(os.path.join(self.reports, "m1_mnist.json"))
        runner = FakeRunner()
        result = Q.run_queue(plan, health_fn=lambda *a, **k: _health(),
                             command_runner=runner, write_bench=False)
        self.assertEqual(result["status"], "pass", result.get("blockers"))
        self.assertTrue(result["ok"])
        self.assertEqual(result["summary"]["passed_ids"],
                         ["mnist", "resnet18_v2", "densenet121"])
        self.assertEqual(len(result["steps"]), 3)
        self.assertEqual(len(runner.calls), 6)  # preflight + device each
        for i in range(0, 6, 2):
            self.assertIn("--local-only", runner.calls[i])
            self.assertNotIn("--local-only", runner.calls[i + 1])
            self.assertNotIn("--device", runner.calls[i + 1])
        self.assertEqual(_read(os.path.join(self.reports, "m1_mnist.json")),
                         before_main)
        dp = result.get("device_report_path")
        self.assertTrue(dp and os.path.isfile(dp))
        self.assertTrue(dp.startswith(self.devrep))
        # health entries: before_queue, (before_model,before_device,after_device)x3, after_queue
        labels = [h["label"] for h in result["health"]]
        self.assertEqual(labels[0], "before_queue")
        self.assertEqual(labels[-1], "after_queue")
        self.assertEqual(len(result["health"]), 1 + 3 * 3 + 1)
        with open(dp, encoding="utf-8") as fh:
            saved = json.load(fh)
        self.assertEqual(saved["status"], "pass")
        # output report from queue must not shadow main reports
        self.assertFalse(os.path.exists(os.path.join(self.reports,
                                                     "p4_device_20261222_000001.json")))

    def test_fake_queue_device_failure_stops_queue(self):
        plan = self._plan(ids=["mnist", "resnet18_v2", "densenet121"])
        runner = FakeRunner(fail_on="resnet18_v2")
        result = Q.run_queue(plan, health_fn=lambda *a, **k: _health(),
                             command_runner=runner, write_bench=False)
        self.assertEqual(result["status"], "fail")
        self.assertEqual(result["summary"]["passed_ids"], ["mnist"])
        self.assertEqual(result["summary"]["failed_ids"], ["resnet18_v2"])
        self.assertEqual(result["summary"]["remaining_models"], ["densenet121"])
        self.assertTrue(any(b["code"] == "E_DEVICE_STEP_FAILED"
                            for b in result["blockers"]))
        # mnist pre+dev, resnet pre+dev; densenet never run
        self.assertEqual(len(runner.calls), 4)
        self.assertEqual([_argval(c, "--models") for c in runner.calls],
                         ["mnist", "mnist", "resnet18_v2", "resnet18_v2"])
        self.assertIn("device_report_path", result)
        self.assertTrue(os.path.isfile(result["device_report_path"]))

    def test_fake_queue_preflight_failure_stops_before_device(self):
        plan = self._plan(ids=["mnist", "densenet121"])

        class BadLocal(FakeRunner):
            def __call__(self, argv, timeout, env):
                res = super().__call__(argv, timeout, env)
                if "--local-only" in argv:
                    mid = _argval(argv, "--models")
                    rdir = _argval(argv, "--report-dir")
                    rep = _m1_report(mid, mode="local")
                    rep["status"] = "fail"
                    rep["ok"] = False
                    rep["checks"]["local"]["ok"] = False
                    _write(os.path.join(rdir, "m1_%s.json" % mid), rep)
                return res

        runner = BadLocal()
        result = Q.run_queue(plan, health_fn=lambda *a, **k: _health(),
                             command_runner=runner, write_bench=False)
        self.assertEqual(result["status"], "fail")
        self.assertEqual(result["steps"][0]["status"], "fail")
        self.assertEqual(result["steps"][0]["failed_stage"], "local_preflight")
        self.assertEqual(result["summary"]["remaining_models"], ["densenet121"])
        self.assertEqual(len(runner.calls), 1)
        self.assertIn("--local-only", runner.calls[0])

    def test_health_before_model_failure_no_device_command(self):
        plan = self._plan(ids=["mnist", "resnet18_v2"])
        state = {"n": 0}

        def health(adb, serial, timeout=15.0):
            state["n"] += 1
            # 1: before_queue; 2: before_model(mnist); make it fail
            return _health(ok=(state["n"] != 2), boot="boot-A")

        runner = FakeRunner()
        result = Q.run_queue(plan, health_fn=health, command_runner=runner,
                             write_bench=False)
        self.assertEqual(result["status"], "fail")
        self.assertEqual(len(runner.calls), 0)
        self.assertIn("E_HEALTH_BEFORE_MODEL",
                      [b["code"] for b in result["blockers"]])
        self.assertEqual(result["summary"]["remaining_models"], ["resnet18_v2"])
        self.assertEqual(result["summary"]["attempted_models"], 1)
        # post-queue health still recorded (evidence)
        self.assertEqual([h["label"] for h in result["health"]][-1], "after_queue")

    def test_health_before_queue_and_reboot_mid_queue(self):
        plan = self._plan(ids=["mnist", "resnet18_v2"])
        r1 = Q.run_queue(plan, health_fn=lambda *a, **k: _health(ok=False),
                         command_runner=FakeRunner(), write_bench=False)
        self.assertEqual(r1["status"], "fail")
        self.assertIn("E_HEALTH_BEFORE_QUEUE",
                      [b["code"] for b in r1["blockers"]])
        self.assertFalse(os.path.exists(os.path.join(
            self.devrep, "p4_device_20261222_000001.json")))
        # reboot between before_model and before_device: boot id changes
        state = {"n": 0}

        def health(adb, serial, timeout=15.0):
            state["n"] += 1
            return _health(boot=("boot-B" if state["n"] >= 3 else "boot-A"))

        r2 = Q.run_queue(plan, health_fn=health, command_runner=FakeRunner(),
                         write_bench=False)
        self.assertEqual(r2["status"], "fail")
        self.assertTrue(any("boot" in b["message"] or "boot" in b["code"]
                            for b in r2["blockers"]))
        self.assertEqual(r2["summary"]["passed_ids"], [])

    def test_snapshot_mismatch_after_device_and_probe(self):
        snap_root = os.path.join(self.root, "snaproot")
        os.makedirs(snap_root)
        f = os.path.join(snap_root, "a.py")
        with open(f, "w") as fh:
            fh.write("x")
        snap = os.path.join(self.root, "snap.json")
        _write(snap, {"files": {"a.py": hashlib.sha256(b"x").hexdigest()}})
        plan = self._plan(ids=["mnist"], snapshot_file=snap,
                          snapshot_root=snap_root, include_pl1=True,
                          pl1_command="echo probe")

        def mutate(mid, is_dev):
            if is_dev:
                with open(f, "w") as fh:
                    fh.write("changed")

        runner = FakeRunner(mutate=mutate)
        result = Q.run_queue(plan, health_fn=lambda *a, **k: _health(),
                             command_runner=runner, snapshot_root=snap_root,
                             write_bench=False)
        self.assertEqual(result["status"], "fail")
        self.assertTrue(any(b["code"] == "E_DEVICE_STEP_FAILED" and
                            "snapshot" in b["message"] for b in result["blockers"]))
        self.assertEqual(result["summary"]["passed_ids"], [])
        self.assertNotIn("pl1_probe", [s.get("kind") for s in result["steps"]])

    def test_probe_pending_and_ready_after_models(self):
        plan = self._plan(ids=["mnist"], include_pl1=True)
        res = Q.run_queue(plan, health_fn=lambda *a, **k: _health(),
                          command_runner=FakeRunner(), write_bench=False)
        self.assertEqual(res["status"], "pass")
        self.assertEqual(res["probe"]["status"], "skipped_pending")
        plan2 = self._plan(ids=["mnist"], include_pl1=True,
                           pl1_command="echo probe-ok")
        runner = FakeRunner()
        res2 = Q.run_queue(plan2, health_fn=lambda *a, **k: _health(),
                           command_runner=runner, write_bench=False)
        self.assertEqual(res2["status"], "pass", res2.get("blockers"))
        self.assertEqual(res2["probe"]["status"], "pass")
        self.assertEqual(len(runner.calls), 3)
        self.assertEqual(runner.calls[-1], ["echo", "probe-ok"])
        self.assertTrue(any(s.get("kind") == "pl1_probe" for s in res2["steps"]))

    def test_cli_dry_run_and_blocked_refusal(self):
        out = os.path.join(self.root, "cli_plan.json")
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = Q.main(["--dry-run", "--models", "mnist,densenet121", "--json",
                         "--reports-dir", self.reports, "--out", out,
                         "--out-dir", os.path.join(self.root, "cli_out")])
        self.assertEqual(rc, 0)
        with open(out, encoding="utf-8") as fh:
            plan = json.load(fh)
        self.assertEqual([m["id"] for m in plan["models"]],
                         ["mnist", "densenet121"])
        self.assertIn("--local-only", plan["models"][0]["preflight_argv"])
        # device mode with unready plan must refuse before any health_fn/run
        bad = _m1_report("mnist", sha="f" * 64)
        _write(os.path.join(self.reports, "m1_mnist.json"), bad)
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            rc2 = Q.main(["--device", "--models", "mnist", "--json",
                          "--reports-dir", self.reports,
                          "--out-dir", os.path.join(self.root, "cli_out2")])
        self.assertEqual(rc2, 2)
        self.assertIn("refusing device execution", err.getvalue())


if __name__ == "__main__":
    unittest.main(verbosity=2)
