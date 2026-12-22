#!/usr/bin/env python3
"""Unit/subprocess tests for tools/xmnpu_bench.py (P4 offline benchmark)."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import xmnpu_bench as B


def _make_report(reports: str, mid: str, plan: str, log: str, *, tile: str = "off",
                 max_abs: float = 0.001, status: str = "pass", mode: str = "device") -> str:
    rep = {
        "id": mid, "suite": "M1", "category": "classification",
        "mode": mode, "status": status, "precision": "f16",
        "model": {"path": f"models/prepared/{mid}.onnx", "sha256": "m" * 64},
        "generated_at": "2026-12-22T00:00:00Z",
        "checks": {
            "compile": {"elapsed_ms": 100.0, "plan": {"path": plan, "bytes": 1000, "sha256": "p" * 64}},
            "local": {"ok": True, "interpret_ms": 50.0, "max_abs": 0.0005, "max_ulp": 3.0,
                       "max_ulp_all": 3.0, "fail_count": 0, "compare": {"ulp_target": 2}},
            "guard": {"ok": True, "elapsed_s": 0.25, "errors_total": 0, "warnings_total": 0},
            "staging": {
                "plan": {"path": plan, "bytes": 1000, "sha256": "p" * 64},
                "plan_node_count": 100, "split_nodes": 0,
                "in_file_count": 3, "in_arg_bytes": 120, "runner_args": ["--plan", "plan.xkg"],
                "in_list": None, "unbound_in_buffers": 0,
            },
            "elfs": {"resolved": ["a.elf", "b.elf"]},
            "device": {
                "ran": True, "ok": True, "rc": 0, "timeout": False,
                "device_log": log,
                "steps": [
                    {"step": "push", "elapsed_s": 0.4, "rc": 0, "timeout": False},
                    {"step": "run", "elapsed_s": 2.5, "rc": 0, "timeout": False},
                ],
                "max_abs": max_abs, "max_ulp": 5.0, "max_ulp_all": 5.0,
                "fail_count": 0, "finite_count": 100, "nonfinite_count": 0,
                "compare": {"pass": True, "ulp_target": 2, "atol": 0.02, "rtol": 0.02},
            },
        },
        "summary": {
            "status": status, "ok": True, "mode": mode, "local_pass": True,
            "device_pass": True, "plan_sha256": "p" * 64, "max_abs": max_abs,
        },
    }
    if tile != "off":
        rep["tile_backend"] = tile
    path = os.path.join(reports, f"m1_{mid}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(rep, f)
    return path


def _make_log(path: str, segments: int = 2, nodes: int = 100) -> None:
    lines = ["xmnpu runner test"]
    for i in range(segments):
        lines.append(f"midaGraphInstantiate -> 0 exec=0x1234 ({10.0 + i:.3f} ms)")
        lines.append(f"LaunchGraphAsync=0 StreamSync=0 DeviceSync=0 ({20.0 + i:.3f} ms)")
    lines.append(f"graph-launch nodes={nodes} iters=1 avg={20.0 * segments:.3f} ms")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


class BenchTests(unittest.TestCase):
    def test_parse_device_log_multi_segment(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            log = os.path.join(td, "device.log")
            _make_log(log, 2, 100)
            t = B.parse_device_log(log)
            self.assertTrue(t["parse_ok"])
            self.assertEqual(t["segments_from_timings"], 2)
            self.assertAlmostEqual(t["instantiate_ms_sum"], 21.0)
            self.assertAlmostEqual(t["sync_ms_sum"], 41.0)
            self.assertAlmostEqual(t["graph_launch_avg_ms"], 40.0)
            self.assertEqual(t["graph_launch_nodes"], 100)
            self.assertTrue(t["sync_rc_ok"])

    def test_parse_device_log_missing_and_failed(self) -> None:
        self.assertFalse(B.parse_device_log("/nonexistent/device.log")["exists"])
        with tempfile.TemporaryDirectory() as td:
            log = os.path.join(td, "device.log")
            with open(log, "w") as f:
                f.write("midaGraphInstantiate -> 0 exec=0x1 (1.000 ms)\n")
                f.write("LaunchGraphAsync=0 StreamSync=10 DeviceSync=10 (3000.000 ms)\n")
                f.write("graph-launch nodes=7 iters=1 avg=3000.000 ms FAILED\n")
            t = B.parse_device_log(log)
            self.assertFalse(t["sync_rc_ok"])
            self.assertTrue(t["graph_launch_failed"])

    def test_bench_model_and_aggregate(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            repdir = os.path.join(td, "reports")
            os.makedirs(repdir)
            for mid in ("mnist", "super_resolution"):
                plan = os.path.join(td, f"{mid}.plan")
                with open(plan, "w") as f:
                    f.write("buf a 1000 in\nbuf b 3000 out\nbuf c 500 zero\n")
                log = os.path.join(td, f"{mid}.device.log")
                _make_log(log, 2, 100)
                _make_report(repdir, mid, plan, log, tile="tileir" if mid == "mnist" else "off")
            obj = B.build_bench(repdir, ["mnist", "super_resolution"])
            self.assertEqual(obj["schema"], "xmnpu.p4_bench.v1")
            self.assertFalse(obj["device_access"])
            self.assertEqual(obj["summary"]["models_ok"], 2)
            self.assertEqual(obj["summary"]["status_counts"]["device_pass"], 2)
            self.assertEqual(obj["summary"]["m1_five"]["mnist"], True)
            r = obj["models"][0]
            self.assertEqual(r["memory"]["buffer_bytes_sum"], 4500)
            self.assertEqual(r["memory"]["buffer_count"], 3)
            self.assertEqual(r["device_timing"]["instantiate_ms_sum"], 21.0)
            self.assertEqual(r["device_timing"]["graph_launch_avg_ms"], 40.0)
            self.assertEqual(r["device_timing"]["run_step_elapsed_s"], 2.5)
            self.assertAlmostEqual(r["device_timing"]["all_steps_elapsed_s"], 2.9)
            self.assertEqual(r["tile_backend"], "tileir")

    def test_missing_report_is_error_not_traceback(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            obj = B.build_bench(td, ["missing_model"])
            self.assertEqual(obj["summary"]["models_ok"], 0)
            self.assertEqual(obj["summary"]["models_missing_or_bad"], ["missing_model"])
            out = subprocess.run(
                [sys.executable, os.path.join(HERE, "xmnpu_bench.py"),
                 "--reports-dir", td, "--models", "missing_model", "--no-write", "--json"],
                cwd=ROOT, capture_output=True, text=True,
            )
            self.assertEqual(out.returncode, 1)
            self.assertNotIn("Traceback (most recent call last)", out.stderr + out.stdout)
            self.assertIn("missing_model", out.stdout)

    def test_device_plan_only_and_never_runs(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            repdir = os.path.join(td, "reports")
            os.makedirs(repdir)
            plan = os.path.join(td, "p.plan")
            with open(plan, "w") as f:
                f.write("buf a 10 in\n")
            log = os.path.join(td, "d.log")
            _make_log(log, 1)
            _make_report(repdir, "densenet121", plan, log, tile="tileir")
            p = B.build_device_plan(repdir, ["densenet121"], work_root=td, timeout=150)
            self.assertFalse(p["executed"])
            self.assertFalse(p["device_access"])
            argv = p["commands"][0]["argv"]
            # E2E selects device mode by default (only --dry-run/--local-only exist).
            self.assertNotIn("--device", argv)
            self.assertNotIn("--local-only", argv)
            self.assertIn("--allow-extended-device", argv)
            self.assertIn("tileir", argv)
            self.assertIn("150", argv)
            # CLI --device-plan prints JSON and must not create the work dir.
            out = subprocess.run(
                [sys.executable, os.path.join(HERE, "xmnpu_bench.py"), "--device-plan",
                 "--reports-dir", repdir, "--models", "densenet121", "--work-root",
                 os.path.join(td, "not_created")],
                cwd=ROOT, capture_output=True, text=True,
            )
            self.assertEqual(out.returncode, 0)
            j = json.loads(out.stdout)
            self.assertFalse(j["executed"])
            self.assertFalse(os.path.exists(os.path.join(td, "not_created")))

    def test_cli_writes_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            repdir = os.path.join(td, "reports")
            os.makedirs(repdir)
            plan = os.path.join(td, "p.plan")
            with open(plan, "w") as f:
                f.write("buf a 10 in\n")
            log = os.path.join(td, "d.log")
            _make_log(log, 1)
            _make_report(repdir, "mnist", plan, log)
            outp = os.path.join(td, "out", "p4_bench.json")
            r = subprocess.run(
                [sys.executable, os.path.join(HERE, "xmnpu_bench.py"),
                 "--reports-dir", repdir, "--models", "mnist", "--out", outp],
                cwd=ROOT, capture_output=True, text=True,
            )
            self.assertEqual(r.returncode, 0)
            with open(outp) as f:
                j = json.load(f)
            self.assertEqual(j["schema"], "xmnpu.p4_bench.v1")
            self.assertEqual(j["summary"]["models_ok"], 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
