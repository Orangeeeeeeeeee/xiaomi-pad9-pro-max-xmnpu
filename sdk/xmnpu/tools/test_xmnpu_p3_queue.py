#!/usr/bin/env python3
"""Offline unit tests for xmnpu_p3_queue (no compiler, no adb, no device).

Run: tools/mlvenv/bin/python tools/test_xmnpu_p3_queue.py
"""
from __future__ import annotations

import contextlib
import hashlib
import io
import json
import os
import sys
import tempfile
import types
import unittest
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import xmnpu_p3_queue as Q  # noqa: E402


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def _write_json(path: str, obj) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f)


def _mode(sha: str, nbytes: int, nodes: int, *, tb: str = "off",
          bitwise: str = "bitwise", split: int = 0) -> dict:
    rargs = ["--split-nodes", "3000", "--no-inspect"] if split else []
    return {
        "status": "ok", "plan_sha256": sha, "plan_bytes": nbytes,
        "plan_nodes": nodes, "plan_buf_bytes": nbytes + 4096,
        "tile_backend": tb, "bitwise_expectation": bitwise,
        "runner_args": rargs,
        "segmentation": {"triggered": bool(split), "split_nodes": split or None},
    }


class Fixture:
    """Temp workspace: synthetic manifest + models + snapshot + fake P4 report."""

    def __init__(self, tmp: str, with_densenet: bool = True):
        self.tmp = tmp
        self.root = os.path.join(tmp, "root")
        self.tools = os.path.join(self.root, "tools")
        self.models_dir = os.path.join(self.root, "models", "prepared")
        self.reports = os.path.join(self.tmp, "reports")
        self.out = os.path.join(self.tmp, "out")
        for d in (self.tools, self.models_dir,
                  os.path.join(self.root, "models", "golden"), self.reports):
            os.makedirs(d, exist_ok=True)
        for rel, text in (
            ("tools/xmnpu_dummy_core.py", "# dummy core\n"),
            ("tools/xmnpu_p3_queue.py", "# dummy p3 queue copy for snapshot\n"),
            ("models/models.json", '{"schema":"test"}\n'),
            ("models/prepared/mnist.onnx", "mnist-onnx"),
            ("models/golden/mnist.npz", "mnist-golden"),
            ("models/prepared/mobilenetv2.onnx", "mobile-onnx"),
            ("models/golden/mobilenetv2.npz", "mobile-golden"),
            ("models/prepared/densenet121.onnx", "dense-onnx"),
            ("models/golden/densenet121.npz", "dense-golden"),
        ):
            p = os.path.join(self.root, rel)
            os.makedirs(os.path.dirname(p), exist_ok=True)
            with open(p, "w", encoding="utf-8") as f:
                f.write(text)

        self.entries = {}
        models = {}
        mnist_modes = {}
        for name, flags in (
            ("base", "mnist-base"), ("opt", "mnist-opt"),
            ("memplan", "mnist-memplan"), ("affine", "mnist-affine"),
        ):
            e = _mode(_sha(flags), 20000 + len(name), 49)
            mnist_modes[name] = e
            self.entries[("mnist", name)] = e
        models["mnist"] = {"tile_backend": "off", "modes": mnist_modes}

        mobile_modes = {}
        for name, flags in (
            ("base", "mobile-base"), ("opt", "mobile-opt"),
            ("memplan", "mobile-memplan"), ("affine", "mobile-affine"),
        ):
            e = _mode(_sha(flags), 6000000 + len(name), 11380, split=3000)
            mobile_modes[name] = e
            self.entries[("mobilenetv2", name)] = e
        models["mobilenetv2"] = {"tile_backend": "off", "modes": mobile_modes}

        self.p4_device_sha = _sha("p4-densenet-device-output")
        self.p4_local_sha = _sha("p4-densenet-local-output")
        if with_densenet:
            dense_modes = {}
            base_sha = _sha("dense-base")
            for name, sha, bitwise in (
                ("base", base_sha, "bitwise"),
                ("opt", base_sha, "bitwise"),
                ("memplan", _sha("dense-memplan"), "bitwise"),
                ("affine", _sha("dense-affine"), "non_bitwise_allowed"),
            ):
                e = _mode(sha, 4300000 + len(name), 8042, tb="tileir",
                          bitwise=bitwise, split=3000)
                dense_modes[name] = e
                self.entries[("densenet121", name)] = e
            models["densenet121"] = {"tile_backend": "tileir", "modes": dense_modes}
            base = dense_modes["base"]
            _write_json(os.path.join(self.reports, "m1_densenet121.json"), {
                "mode": "device", "status": "pass", "ok": True,
                "tile_backend": "tileir", "generated_at": "2026-12-22T01:01:00Z",
                "tolerance": {"precision": "f16"},
                "checks": {
                    "compile": {"ok": True, "tile_backend": "tileir",
                                "plan": {"sha256": base["plan_sha256"],
                                         "bytes": base["plan_bytes"]}},
                    "staging": {"ok": True, "plan_node_count": base["plan_nodes"],
                                "split_nodes": 3000,
                                "runner_args": list(base["runner_args"]),
                                "plan": {"sha256": base["plan_sha256"],
                                         "bytes": base["plan_bytes"]}},
                    "local": {"ok": True, "outputs": [
                        {"name": "out0", "sha256": self.p4_local_sha}]},
                    "device": {"ran": True, "ok": True, "rc": 0,
                               "outputs": [
                                   {"name": "out0", "sha256": self.p4_device_sha}]},
                    "guard": {"ok": True, "errors_total": 0},
                },
                "summary": {"plan_sha256": base["plan_sha256"],
                            "plan_bytes": base["plan_bytes"],
                            "tile_backend": "tileir"},
            })
        self.manifest = os.path.join(self.tmp, "manifest.json")
        _write_json(self.manifest, {
            "schema": Q.MANIFEST_SCHEMA, "generated_at": "2026-12-22T02:55:03Z",
            "models": models,
        })
        self.snapshot = os.path.join(self.tmp, "snapshot.json")
        Q.make_selective_snapshot(self.snapshot, models=["mnist", "mobilenetv2", "densenet121"],
                                  root=self.root)

    def plan(self, **kw):
        args = dict(
            manifest_path=self.manifest, models=None, modes=None,
            reports_dir=self.reports, models_dir=self.models_dir,
            out_dir=self.out, run_ts="testpass",
            snapshot_path=self.snapshot, snapshot_root=self.root,
            timeout=150, local_timeout=600, host_grace=240,
        )
        args.update(kw)
        return Q.build_plan(**args)


def _fake_report(entry: dict, kind: str, out_sha: str, *,
                 fail: bool = False, rc: int = 0,
                 plan_sha: str | None = None,
                 plan_bytes: int | None = None,
                 plan_nodes: int | None = None,
                 split_nodes: int | None = None,
                 runner_args: list | None = None,
                 tile_backend: str | None = None) -> dict:
    mode = "local" if kind == "preflight" else "device"
    sha = plan_sha if plan_sha is not None else entry["plan_sha256"]
    nbytes = plan_bytes if plan_bytes is not None else entry["plan_bytes"]
    nodes = plan_nodes if plan_nodes is not None else entry["plan_nodes"]
    rargs = list(runner_args if runner_args is not None else entry["runner_args"])
    exp_split = Q._split_nodes_from_args(rargs)
    split = split_nodes if split_nodes is not None else exp_split
    tb = tile_backend if tile_backend is not None else entry["tile_backend"]
    checks = {
        "compile": {"ok": True, "plan": {"sha256": sha, "bytes": nbytes},
                    "tile_backend": tb},
        "local": {"ok": not fail, "fail_count": 1 if fail else 0,
                  "outputs": [{"name": "out0", "sha256": out_sha}],
                  "nan_mismatch": 0, "inf_mismatch": 0,
                  "nonfinite_mismatch": 0,
                  "max_abs": 0.1 if fail else 0.001},
        "guard": {"ok": True, "errors_total": 0, "missing_count": 0,
                  "warnings_total": 0, "counts": {"waived": 0}},
        "staging": {"ok": True, "plan_node_count": nodes,
                    "split_nodes": split, "runner_args": rargs,
                    "missing_elfs": [],
                    "plan": {"sha256": sha, "bytes": nbytes}},
    }
    if kind == "device":
        checks["device"] = {
            "ran": True, "ok": not fail, "rc": (1 if fail else rc),
            "timeout": False,
            "compare": {"pass": not fail, "fail_count": 1 if fail else 0,
                        "nan_mismatch": 0, "inf_mismatch": 0,
                        "nonfinite_mismatch": 0},
            "outputs": [{"name": "out0", "sha256": out_sha}],
        }
    return {
        "mode": mode, "status": "fail" if fail else "pass", "ok": not fail,
        "tile_backend": tb, "tile_elf": {"name": "tile_x.elf"} if tb == "tileir" else None,
        "tolerance": {"schema": "test", "model": "x", "precision": "f16",
                      "gate": "atol_rtol", "atol": 0.02, "rtol": 0.02,
                      "declared": True, "quantized": False},
        "checks": checks,
        "blockers": [{"stage": "device", "code": "E_FAKE_FAIL",
                      "message": "fake failure"}] if fail else [],
    }


class FakeRunner:
    """Write synthetic child reports; never executes anything or touches adb."""

    def __init__(self, fixture: Fixture, *,
                 fail_cfg=None, local_outputs=None, device_outputs=None):
        self.fx = fixture
        self.calls = []
        self.fail_cfg = dict(fail_cfg or {})
        self.local_outputs = dict(local_outputs or {})
        self.device_outputs = dict(device_outputs or {})

    def _out_sha(self, mid: str, mode: str, kind: str) -> str:
        key = (mid, mode, kind)
        if kind == "preflight":
            if key in self.local_outputs:
                return self.local_outputs[key]
            if (mid, mode) in self.local_outputs:
                return self.local_outputs[(mid, mode)]
            return _sha("%s:local" % mid)
        if key in self.device_outputs:
            return self.device_outputs[key]
        if (mid, mode) in self.device_outputs:
            return self.device_outputs[(mid, mode)]
        if mid == "densenet121":
            return self.fx.p4_device_sha
        return _sha("%s:device" % mid)

    def __call__(self, argv, timeout, env):
        argv = list(argv)
        self.calls.append(argv)
        def _get(flag, default=None):
            try:
                return argv[argv.index(flag) + 1]
            except Exception:
                return default
        mid = _get("--_model")
        mode = _get("--_mode")
        step_kind = _get("--_step-kind")  # "local" | "device" (child CLI contract)
        kind = "preflight" if step_kind == "local" else "device"
        work_dir = _get("--_work-dir")
        os.makedirs(work_dir, exist_ok=True)
        entry = self.fx.entries[(mid, mode)]
        fail = bool(self.fail_cfg.get((mid, mode, kind))
                    or self.fail_cfg.get((mid, mode)))
        out_sha = self._out_sha(mid, mode, kind)
        rep = _fake_report(entry, kind, out_sha, fail=fail)
        _write_json(os.path.join(work_dir, "report.json"), rep)
        _write_json(os.path.join(work_dir, "p3_child_meta.json"), {
            "model": mid, "mode": mode, "step_kind": step_kind,
            "report_status": rep["status"]})
        return {"rc": 0, "timeout": False, "elapsed_s": 0.01,
                "stdout": "fake child\n", "stderr": ""}


class FakeHealth:
    def __init__(self, *, ok: bool = True, boot: str = "boot-A",
                 root: bool = True, on_call=None):
        self.calls = 0
        self.ok = ok
        self.boot = boot
        self.root = root
        self.on_call = on_call

    def __call__(self, adb, serial, timeout=15.0):
        self.calls += 1
        vals = {"ok": self.ok, "boot_id": self.boot, "root_uid_0": self.root}
        if self.on_call is not None:
            upd = self.on_call(self.calls)
            if upd:
                vals.update(upd)
        vals.update({
            "reason": None if vals["ok"] else "fake unhealthy",
            "checked_at": "2026-12-22T00:00:00Z",
            "uptime_s": 1000.0, "mem_avail_kb": 8000000,
            "fsr4_npu_rc": 0,
        })
        return vals


class TestP3Queue(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.tmp = self._td.name
        self.fx = Fixture(self.tmp)

    def tearDown(self):
        self._td.cleanup()

    def test_mode_compile_kwargs_all_modes(self):
        self.assertEqual(Q.mode_compile_kwargs("base"), {})
        self.assertEqual(Q.mode_compile_kwargs("opt"), {"optimize": True})
        self.assertEqual(Q.mode_compile_kwargs("memplan"), {"memplan": True})
        aff = Q.mode_compile_kwargs("affine")
        self.assertEqual(aff.get("optimize"), True)
        self.assertEqual(aff.get("passes"), ["fold", "simplify", "identity",
                                             "conv_affine", "fuse", "dce"])
        both = Q.mode_compile_kwargs("opt_memplan")
        self.assertEqual(both, {"optimize": True, "memplan": True})
        afm = Q.mode_compile_kwargs("affine_memplan")
        self.assertEqual(afm.get("optimize"), True)
        self.assertEqual(afm.get("memplan"), True)
        self.assertEqual(afm.get("passes"), aff.get("passes"))
        self.assertEqual(Q.mode_compile_kwargs("autosplit"), {})
        with self.assertRaises(Exception):
            Q.mode_compile_kwargs("bogus")

    def test_selectors_and_runner_args(self):
        self.assertEqual(Q.parse_selected_models("mnist,mobilenetv2"),
                         ["mnist", "mobilenetv2"])
        with self.assertRaises(ValueError):
            Q.parse_selected_models(["mnist", "mnist"])
        self.assertEqual(Q.parse_selected_modes("affine,base"), ["base", "affine"])
        with self.assertRaises(ValueError):
            Q.parse_selected_modes(["bogus"])
        self.assertEqual(Q._split_nodes_from_args([]), 0)
        self.assertEqual(Q._split_nodes_from_args(
            ["--split-nodes", "3000", "--no-inspect"]), 3000)
        self.assertEqual(Q._split_nodes_from_args(["--split-nodes", "x"]), -1)
        self.assertTrue(Q._runner_args_valid([])[0])
        self.assertTrue(Q._runner_args_valid(
            ["--split-nodes", "3000", "--no-inspect"])[0])
        self.assertFalse(Q._runner_args_valid(["--split-nodes", "3000"])[0])
        self.assertFalse(Q._runner_args_valid(["--foo"])[0])

    def test_selective_snapshot_excludes_non_core(self):
        root = os.path.join(self.tmp, "selroot")
        os.makedirs(os.path.join(root, "tools"), exist_ok=True)
        os.makedirs(os.path.join(root, "models", "prepared"), exist_ok=True)
        os.makedirs(os.path.join(root, "models", "golden"), exist_ok=True)
        for rel in (
            "tools/xmnpu_compile.py", "tools/xmnpu_e2e_model.py",
            "tools/xmnpu_p3_compare.py", "tools/xmnpu_p3_queue.py",
            "tools/xmnpu_fsr402_full.py", "tools/xmnpu_onnx_int8.py",
            "tools/xmnpu_p2_probes.py", "tools/xmnpu_kernels_p2probe.py",
            "tools/test_xmnpu_p3_queue.py", "models/models.json",
            "models/prepared/mnist.onnx", "models/prepared/densenet121.onnx",
            "models/golden/mnist.npz",
        ):
            p = os.path.join(root, rel)
            os.makedirs(os.path.dirname(p), exist_ok=True)
            with open(p, "w") as f:
                f.write(rel)
        snap = os.path.join(self.tmp, "sel_snap.json")
        info = Q.make_selective_snapshot(snap, models=["mnist"], root=root)
        with open(snap) as f:
            files = json.load(f)["files"]
        self.assertIn("tools/xmnpu_compile.py", files)
        self.assertIn("tools/xmnpu_p3_queue.py", files)
        self.assertIn("models/prepared/mnist.onnx", files)
        self.assertIn("models/models.json", files)
        self.assertNotIn("models/prepared/densenet121.onnx", files)
        self.assertNotIn("models/golden/densenet121.npz", files)
        for excluded in ("xmnpu_fsr402_full.py", "xmnpu_onnx_int8.py",
                         "xmnpu_p2_probes.py", "xmnpu_kernels_p2probe.py"):
            self.assertFalse(any(excluded in p for p in files), excluded)
        self.assertFalse(any(p.startswith("tools/test_") for p in files))
        self.assertGreaterEqual(info["files_count"], 6)

    def test_dry_run_plan_and_blockers(self):
        plan = self.fx.plan()
        self.assertTrue(plan["summary"]["ready"], plan["summary"]["blockers"])
        steps = [(m["id"], me["mode"]) for m in plan["models"] for me in m["modes"]]
        self.assertEqual(len(steps), 12)
        self.assertEqual(plan["summary"]["planned_device_runs"], 11)
        self.assertEqual(plan["summary"]["skipped_device_runs"], 1)
        skip = [(m["id"], me["mode"]) for m in plan["models"] for me in m["modes"]
                if me["device_skip"]]
        self.assertEqual(skip, [("densenet121", "base")])
        d_aff = [me for m in plan["models"] for me in m["modes"]
                 if m["id"] == "densenet121" and me["mode"] == "affine"][0]
        self.assertEqual(d_aff["bitwise_expectation"], "non_bitwise_allowed")
        self.assertIn("optimize", d_aff["compile_kwargs"])
        # selecting a bitwise non-base mode without base is refused
        plan2 = self.fx.plan(models=["mnist"], modes=["opt"])
        self.assertFalse(plan2["summary"]["ready"])
        self.assertIn("E_BITWISE_BASE_REQUIRED",
                      [b["code"] for b in plan2["summary"]["blockers"]])
        # densenet affine (non-bitwise) without base is allowed
        plan3 = self.fx.plan(models=["densenet121"], modes=["affine"])
        self.assertTrue(plan3["summary"]["ready"], plan3["summary"]["blockers"])
        # unknown model / missing prepared model blocks
        plan4 = self.fx.plan(models=["unknown_model"])
        self.assertFalse(plan4["summary"]["ready"])
        self.assertIn("E_MODEL_MISSING",
                      [b["code"] for b in plan4["summary"]["blockers"]])

    def test_dry_run_snapshot_missing_or_mismatch(self):
        plan = self.fx.plan(require_snapshot=True, snapshot_path=None)
        self.assertFalse(plan["summary"]["ready"])
        self.assertIn("E_SNAPSHOT_REQUIRED",
                      [b["code"] for b in plan["summary"]["blockers"]])
        plan2 = self.fx.plan(snapshot_path=os.path.join(self.tmp, "nope.json"))
        self.assertFalse(plan2["summary"]["ready"])
        self.assertIn("E_SNAPSHOT_BAD",
                      [b["code"] for b in plan2["summary"]["blockers"]])
        # a changed file at build time makes the plan not ready
        p = os.path.join(self.fx.root, "tools", "xmnpu_dummy_core.py")
        with open(p, "a") as f:
            f.write("# changed\n")
        plan3 = self.fx.plan()
        self.assertFalse(plan3["summary"]["ready"])
        self.assertIn("E_SNAPSHOT_MISMATCH",
                      [b["code"] for b in plan3["summary"]["blockers"]])

    def test_p4_base_reference_validation(self):
        plan = self.fx.plan()
        dbase = [me for m in plan["models"] for me in m["modes"]
                 if m["id"] == "densenet121" and me["mode"] == "base"][0]
        self.assertTrue(dbase["device_skip"])
        self.assertEqual(dbase["device_skip_reason"], "p4_tileir_base_verified")
        self.assertEqual(dbase["p4_reference"]["plan_sha256"],
                         dbase["plan_sha256"])
        # wrong P4 plan sha => skip not allowed, warning + device run remains
        p4 = os.path.join(self.fx.reports, "m1_densenet121.json")
        with open(p4) as f:
            rep = json.load(f)
        rep["checks"]["compile"]["plan"]["sha256"] = _sha("other")
        rep["checks"]["staging"]["plan"]["sha256"] = _sha("other")
        _write_json(p4, rep)
        plan2 = self.fx.plan()
        dbase2 = [me for m in plan2["models"] for me in m["modes"]
                  if m["id"] == "densenet121" and me["mode"] == "base"][0]
        self.assertFalse(dbase2["device_skip"])
        self.assertEqual(plan2["summary"]["skipped_device_runs"], 0)
        self.assertIn("P4_BASE_REFERENCE_UNAVAILABLE",
                      [w["code"] for w in plan2["summary"]["warnings"]])
        # --no-skip-p4-base via build_plan arg
        plan3 = self.fx.plan(skip_p4_tileir_base=False)
        dbase3 = [me for m in plan3["models"] for me in m["modes"]
                  if m["id"] == "densenet121" and me["mode"] == "base"][0]
        self.assertFalse(dbase3["device_skip"])

    def test_validate_report_rejects_contract_mismatches(self):
        entry = self.fx.entries[("mnist", "base")]
        good = _fake_report(entry, "preflight", _sha("out"))
        issues, info = Q.validate_mode_report(good, entry, "preflight")
        self.assertEqual(issues, [])
        self.assertEqual(info["plan_sha256"], entry["plan_sha256"])
        self.assertEqual(info["local_outputs"], {"out0": _sha("out")})
        bad_sha = _fake_report(entry, "preflight", _sha("out"),
                               plan_sha=_sha("wrong"))
        issues, _ = Q.validate_mode_report(bad_sha, entry, "preflight")
        self.assertIn("E_PLAN_SHA_MISMATCH", [i["code"] for i in issues])
        entry_split = self.fx.entries[("mobilenetv2", "base")]
        bad_split = _fake_report(entry_split, "preflight", _sha("out"),
                                 split_nodes=0,
                                 runner_args=["--split-nodes", "3000", "--no-inspect"])
        issues, _ = Q.validate_mode_report(bad_split, entry_split, "preflight")
        self.assertIn("E_SPLIT_NODES_MISMATCH", [i["code"] for i in issues])
        bad_rargs = _fake_report(entry_split, "preflight", _sha("out"),
                                 runner_args=["--split-nodes", "3000", "--no-inspect"],
                                 split_nodes=3000)
        bad_rargs["checks"]["staging"]["runner_args"] = ["--split-nodes", "3000"]
        issues, _ = Q.validate_mode_report(bad_rargs, entry_split, "preflight")
        self.assertIn("E_RUNNER_ARGS_MISMATCH", [i["code"] for i in issues])
        bad_phase = _fake_report(entry, "preflight", _sha("out"))
        bad_phase["checks"]["guard"]["ok"] = False
        bad_phase["checks"]["guard"]["errors_total"] = 2
        issues, _ = Q.validate_mode_report(bad_phase, entry, "preflight")
        codes = [i["code"] for i in issues]
        self.assertIn("E_PHASE_NOT_OK", codes)
        self.assertIn("E_GUARD_ERRORS", codes)
        bad_outputs = _fake_report(entry, "preflight", _sha("out"))
        bad_outputs["checks"]["local"]["outputs"] = []
        issues, _ = Q.validate_mode_report(bad_outputs, entry, "preflight")
        self.assertIn("E_LOCAL_OUTPUTS_MISSING", [i["code"] for i in issues])
        bad_dev = _fake_report(entry, "device", _sha("out"), fail=True)
        issues, _ = Q.validate_mode_report(bad_dev, entry, "device")
        self.assertIn("E_REPORT_NOT_PASS", [i["code"] for i in issues])
        self.assertIn("E_DEVICE_COMPARE_NOT_PASS", [i["code"] for i in issues])

    def test_full_queue_pass_with_p4_base_skip(self):
        plan = self.fx.plan()
        self.assertTrue(plan["summary"]["ready"])
        m1_path = os.path.join(self.fx.reports, "m1_densenet121.json")
        m1_before = open(m1_path, "rb").read()
        health = FakeHealth()
        runner = FakeRunner(self.fx)
        res = Q.run_queue(plan, health_fn=health, command_runner=runner,
                          snapshot_root=self.fx.root)
        self.assertEqual(res["status"], "pass", res.get("blockers"))
        self.assertTrue(res["ok"])
        self.assertEqual(res["summary"]["passed_steps"], 12)
        self.assertEqual(res["summary"]["attempted_steps"], 12)
        self.assertEqual(res["summary"]["device_runs_passed"], 11)
        self.assertEqual(res["summary"]["device_runs_skipped"], 1)
        self.assertEqual(res["summary"]["bitwise"]["local_checks"], 8)
        self.assertEqual(res["summary"]["bitwise"]["local_mismatches"], 0)
        self.assertEqual(res["summary"]["bitwise"]["device_checks"], 8)
        self.assertEqual(res["summary"]["bitwise"]["device_mismatches"], 0)
        # 12 preflights + 11 device child calls; never a base device call for densenet
        self.assertEqual(len(runner.calls), 23)
        dbase_dev = [c for c in runner.calls
                     if c[c.index("--_model") + 1] == "densenet121"
                     and c[c.index("--_mode") + 1] == "base"
                     and c[c.index("--_step-kind") + 1] == "device"]
        self.assertEqual(dbase_dev, [])
        # report path is p3_device_* and m1 report was not touched
        rp = res["report_path"]
        self.assertTrue(os.path.basename(rp).startswith("p3_device_"))
        self.assertTrue(os.path.isfile(rp))
        self.assertEqual(open(m1_path, "rb").read(), m1_before)
        saved = json.load(open(rp))
        self.assertEqual(saved["status"], "pass")
        self.assertEqual(saved["summary"]["passed_steps"], 12)
        self.assertGreaterEqual(health.calls, 12)
        # snapshot checks include before/after queue and per-step
        labels = [c.get("label") for c in res["snapshot_checks"]]
        self.assertIn("before_queue", labels)
        self.assertIn("after_queue", labels)
        labels_h = [h.get("label") for h in res["health"]]
        self.assertIn("before_queue", labels_h)
        self.assertIn("after_queue", labels_h)

    def test_preflight_failure_stops_before_device(self):
        plan = self.fx.plan()
        runner = FakeRunner(self.fx, fail_cfg={("mnist", "opt", "preflight"): True})
        res = Q.run_queue(plan, health_fn=FakeHealth(), command_runner=runner,
                          snapshot_root=self.fx.root)
        self.assertEqual(res["status"], "fail")
        self.assertFalse(res["ok"])
        self.assertEqual(res["summary"]["failed"], ["mnist/opt"])
        self.assertEqual(res["steps"][-1]["failed_stage"], "preflight")
        self.assertIn("E_PREFLIGHT_FAILED",
                      [b["code"] for b in res["blockers"]])
        # mnist/base local+device, then mnist/opt local => 3 calls; no later step
        calls = [(c[c.index("--_model") + 1], c[c.index("--_mode") + 1],
                  c[c.index("--_step-kind") + 1]) for c in runner.calls]
        self.assertEqual(calls, [
            ("mnist", "base", "local"), ("mnist", "base", "device"),
            ("mnist", "opt", "local")])
        self.assertNotIn("after_device_fail_mnist_opt",
                         [h["label"] for h in res["health"]])
        self.assertTrue(os.path.isfile(res["report_path"]))

    def test_device_failure_stops_remaining_and_writes_report(self):
        plan = self.fx.plan()
        runner = FakeRunner(self.fx, fail_cfg={("mobilenetv2", "memplan", "device"): True})
        res = Q.run_queue(plan, health_fn=FakeHealth(), command_runner=runner,
                          snapshot_root=self.fx.root)
        self.assertEqual(res["status"], "fail")
        failed = [s for s in res["steps"] if s["status"] == "fail"]
        self.assertEqual(len(failed), 1)
        self.assertEqual((failed[0]["model"], failed[0]["mode"]), ("mobilenetv2", "memplan"))
        self.assertEqual(failed[0]["failed_stage"], "device")
        self.assertIn("E_DEVICE_FAILED", [b["code"] for b in res["blockers"]])
        # no later steps ran: mnist(4)+mobile base(1)+mobile opt(1)+mobile memplan local(1)
        self.assertEqual(len(res["steps"]), 4 + 1 + 1 + 1)
        self.assertEqual(res["summary"]["remaining"],
                         ["mobilenetv2/affine", "densenet121/base",
                          "densenet121/opt", "densenet121/memplan",
                          "densenet121/affine"])
        self.assertTrue(os.path.isfile(res["report_path"]))
        saved = json.load(open(res["report_path"]))
        self.assertEqual(saved["status"], "fail")
        self.assertEqual(saved["summary"]["failed"], ["mobilenetv2/memplan"])

    def test_local_bitwise_mismatch_fails_before_device(self):
        plan = self.fx.plan()
        runner = FakeRunner(self.fx, local_outputs={
            ("mnist", "opt", "preflight"): _sha("different-local")})
        res = Q.run_queue(plan, health_fn=FakeHealth(), command_runner=runner,
                          snapshot_root=self.fx.root)
        self.assertEqual(res["status"], "fail")
        failed = [s for s in res["steps"] if s["status"] == "fail"]
        self.assertEqual([(s["model"], s["mode"], s["failed_stage"]) for s in failed],
                         [("mnist", "opt", "bitwise_local")])
        self.assertIn("E_LOCAL_BITWISE_MISMATCH",
                      [b["code"] for b in res["blockers"]])
        self.assertEqual(res["summary"]["bitwise"]["local_mismatches"], 1)
        calls = [(c[c.index("--_model") + 1], c[c.index("--_mode") + 1],
                  c[c.index("--_step-kind") + 1]) for c in runner.calls]
        self.assertEqual(calls, [
            ("mnist", "base", "local"), ("mnist", "base", "device"),
            ("mnist", "opt", "local")])

    def test_device_bitwise_mismatch_fails(self):
        plan = self.fx.plan(models=["mnist"], modes=["base", "opt", "affine"])
        runner = FakeRunner(self.fx, device_outputs={
            ("mnist", "opt", "device"): _sha("different-device")})
        res = Q.run_queue(plan, health_fn=FakeHealth(), command_runner=runner,
                          snapshot_root=self.fx.root)
        self.assertEqual(res["status"], "fail")
        failed = [s for s in res["steps"] if s["status"] == "fail"]
        self.assertEqual([(s["model"], s["mode"], s["failed_stage"]) for s in failed],
                         [("mnist", "opt", "bitwise_device")])
        self.assertIn("E_DEVICE_BITWISE_MISMATCH",
                      [b["code"] for b in res["blockers"]])
        self.assertEqual(res["summary"]["bitwise"]["device_mismatches"], 1)
        self.assertEqual(res["summary"]["remaining"], ["mnist/affine"])

    def test_non_bitwise_allowed_affine_is_not_bitwise_gated(self):
        plan = self.fx.plan(models=["densenet121"], modes=["base", "affine"])
        self.assertTrue(plan["summary"]["ready"])
        runner = FakeRunner(self.fx, device_outputs={
            ("densenet121", "affine", "device"): _sha("affine-device-different")})
        res = Q.run_queue(plan, health_fn=FakeHealth(), command_runner=runner,
                          snapshot_root=self.fx.root)
        self.assertEqual(res["status"], "pass", res.get("blockers"))
        self.assertEqual(res["summary"]["bitwise"]["device_checks"], 0)
        self.assertEqual(res["summary"]["device_runs_passed"], 1)
        self.assertEqual(res["summary"]["device_runs_skipped"], 1)

    def test_snapshot_mismatch_before_queue_blocks_without_health(self):
        plan = self.fx.plan()
        with open(os.path.join(self.fx.root, "tools", "xmnpu_dummy_core.py"), "a") as f:
            f.write("# tampered after plan\n")
        health = FakeHealth()
        runner = FakeRunner(self.fx)
        res = Q.run_queue(plan, health_fn=health, command_runner=runner,
                          snapshot_root=self.fx.root)
        self.assertEqual(res["status"], "fail")
        self.assertIn("E_SNAPSHOT_MISMATCH", [b["code"] for b in res["blockers"]])
        self.assertEqual(health.calls, 0)
        self.assertEqual(runner.calls, [])
        self.assertTrue(os.path.isfile(res["report_path"]))

    def test_baseline_health_failure_blocks_before_steps(self):
        plan = self.fx.plan()
        health = FakeHealth(ok=False)
        runner = FakeRunner(self.fx)
        res = Q.run_queue(plan, health_fn=health, command_runner=runner,
                          snapshot_root=self.fx.root)
        self.assertEqual(res["status"], "fail")
        self.assertIn("E_HEALTH_BEFORE_QUEUE", [b["code"] for b in res["blockers"]])
        self.assertEqual(runner.calls, [])
        self.assertEqual(health.calls, 1)
        self.assertEqual(res["steps"], [])

    def test_reboot_detected_before_device_stops(self):
        plan = self.fx.plan(models=["mnist"], modes=["base"])
        runner = FakeRunner(self.fx)

        def _on_call(n):
            # baseline + before-step happen before the first child call;
            # the health check after the local preflight sees new boot_id.
            return {"boot_id": "boot-B"} if runner.calls else None

        health = FakeHealth(on_call=_on_call)
        res = Q.run_queue(plan, health_fn=health, command_runner=runner,
                          snapshot_root=self.fx.root)
        self.assertEqual(res["status"], "fail")
        self.assertIn("E_HEALTH_BEFORE_DEVICE", [b["code"] for b in res["blockers"]])
        calls = [(c[c.index("--_mode") + 1], c[c.index("--_step-kind") + 1])
                 for c in runner.calls]
        self.assertEqual(calls, [("base", "local")])
        issues = res["health"][-1].get("issues") or []
        self.assertTrue(any("boot_id changed" in s for s in issues), issues)

    def test_report_path_naming_and_existing_report_not_overwritten(self):
        plan = self.fx.plan(run_ts="passA")
        # an existing p3_device_passA.json gets a suffix, never overwritten
        existing = os.path.join(self.fx.reports, "p3_device_passA.json")
        _write_json(existing, {"old": True})
        res = Q.run_queue(plan, health_fn=FakeHealth(),
                          command_runner=FakeRunner(self.fx),
                          snapshot_root=self.fx.root)
        self.assertEqual(res["status"], "pass")
        self.assertEqual(os.path.basename(res["report_path"]), "p3_device_passA_2.json")
        self.assertEqual(json.load(open(existing)), {"old": True})
        with self.assertRaises(ValueError):
            Q._select_report_path(plan, os.path.join(self.fx.reports, "m1_mnist.json"))

    def test_cli_freeze_dry_run_and_device_refusal(self):
        snap = os.path.join(self.tmp, "cli_snap.json")
        with contextlib.redirect_stdout(io.StringIO()):
            rc = Q.main(["--freeze-snapshot", snap, "--snapshot-root", self.fx.root,
                         "--models", "mnist", "mobilenetv2", "densenet121"])
        self.assertEqual(rc, 0)
        self.assertTrue(os.path.isfile(snap))
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            rc = Q.main([
                "--dry-run", "--manifest", self.fx.manifest,
                "--models", "mnist,mobilenetv2,densenet121",
                "--modes", "base", "opt", "memplan", "affine",
                "--reports-dir", self.fx.reports,
                "--models-dir", self.fx.models_dir,
                "--snapshot", snap, "--snapshot-root", self.fx.root,
                "--out-dir", os.path.join(self.tmp, "cli_out"), "--json",
            ])
        self.assertEqual(rc, 0, out.getvalue())
        self.assertIn("ready=True", out.getvalue())
        self.assertIn("planned steps=12", out.getvalue())
        plan_path = os.path.join(self.tmp, "cli_out", "plan.json")
        self.assertTrue(os.path.isfile(plan_path))
        # --device without snapshot fails inside build_plan; never runs health/adb
        err = io.StringIO()
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(err):
            rc2 = Q.main([
                "--device", "--manifest", self.fx.manifest,
                "--models", "mnist", "--modes", "base",
                "--reports-dir", self.fx.reports,
                "--models-dir", self.fx.models_dir,
                "--out-dir", os.path.join(self.tmp, "cli_out2"),
            ])
        self.assertEqual(rc2, 2)
        # unknown mode / model validation is CLI rc2
        with contextlib.redirect_stderr(io.StringIO()):
            rc3 = Q.main(["--dry-run", "--models", "mnist", "--modes", "bogus",
                          "--manifest", self.fx.manifest,
                          "--reports-dir", self.fx.reports,
                          "--models-dir", self.fx.models_dir,
                          "--out-dir", os.path.join(self.tmp, "cli_out3")])
        self.assertEqual(rc3, 2)

    def test_child_device_opts_into_extended_model_guard(self):
        """The P3 queue's reviewed device window must opt in for extended models."""
        import argparse
        captured = []
        fake_xc = types.ModuleType("xmnpu_compile")
        fake_xc.compile_model = lambda *a, **k: None
        fake_em = types.ModuleType("xmnpu_e2e_model")
        fake_em.DEFAULT_REMOTE_ROOT = "/data/local/tmp/fsr4_npu"
        fake_em.DEFAULT_RUNNER = "/data/local/tmp/fsr4_npu/xmnpu_kgraph_run"
        fake_em.default_case = lambda mid: {"id": mid}
        fake_em.run_case = lambda case, **kw: (
            captured.append(kw) or {"status": "pass", "ok": True})
        for kind, expect in (("device", True), ("local", False)):
            work = os.path.join(self.tmp, "child_" + kind)
            args = argparse.Namespace(
                _child_run=True, _model="densenet121", _mode="opt",
                _step_kind=kind, _work_dir=work, _tile_backend="tileir",
                _timeout=150, _adb=None, _serial=None, _runner=None,
                _remote_root=None,
            )
            old_compile = sys.modules.get("xmnpu_compile")
            old_e2e = sys.modules.get("xmnpu_e2e_model")
            try:
                sys.modules["xmnpu_compile"] = fake_xc
                sys.modules["xmnpu_e2e_model"] = fake_em
                rc = Q._child_main(args)
            finally:
                if old_compile is not None:
                    sys.modules["xmnpu_compile"] = old_compile
                else:
                    sys.modules.pop("xmnpu_compile", None)
                if old_e2e is not None:
                    sys.modules["xmnpu_e2e_model"] = old_e2e
                else:
                    sys.modules.pop("xmnpu_e2e_model", None)
            self.assertEqual(rc, 0)
            self.assertEqual(captured[-1].get("allow_extended_device"), expect)
            self.assertEqual(captured[-1].get("mode"), kind)
            self.assertEqual(captured[-1].get("tile_backend"), "tileir")
            self.assertTrue(os.path.isfile(os.path.join(work, "p3_child_meta.json")))


if __name__ == "__main__":
    unittest.main(verbosity=2)
