#!/usr/bin/env python3
"""Host-only tests for tools/xmnpu_perf_ab.py（合成 fixture，不触设备）。

Run: tools/mlvenv/bin/python tools/test_xmnpu_perf_ab.py
"""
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
import xmnpu_perf_ab as P  # noqa: E402

PY = os.path.join(ROOT, "tools", "mlvenv", "bin", "python")
if not os.path.isfile(PY):
    PY = sys.executable


def _timing_line(label: str = "base", job: int = 0, total_ms: float = 100.0,
                 launch_sync_ms: float = 30.0, sync_ms: float = 20.0,
                 instantiate_ms: float = 12.5, launch_ms: float = 10.0) -> str:
    """构造一条与 runner 输出同构的 TIMING 行（多阶段 phases + counters）。"""
    obj = {
        "schema": "xmnpu.runner.timing.v1",
        "label": label, "job": job, "rc": 0, "quiet": True, "fnv_skipped": False,
        "total_ms": total_ms, "upload_ms": 0.0,
        "launch_sync_ms": launch_sync_ms, "sync_ms": sync_ms, "teardown_ms": 5.0,
        "phases": {
            "plan_parse": {"ms": 1.0, "calls": 1, "bytes": 100},
            "alloc": {"ms": 2.0, "calls": 1, "bytes": 1000},
            "alloc_init": {"ms": 0.5, "calls": 1, "bytes": 0},
            "input_load": {"ms": 3.0, "calls": 1, "bytes": 500},
            "module_load": {"ms": 4.0, "calls": 2, "bytes": 2000},
            "build": {"ms": 1.0, "calls": 1, "bytes": 0},
            "inspect": {"ms": 0.5, "calls": 1, "bytes": 0},
            "instantiate": {"ms": instantiate_ms, "calls": 3, "bytes": 0},
            "launch": {"ms": launch_ms, "calls": 3, "bytes": 0},
            "stream_sync": {"ms": 12.0, "calls": 3, "bytes": 0},
            "device_sync": {"ms": 8.0, "calls": 3, "bytes": 0},
            "post_fnv": {"ms": 1.0, "calls": 1, "bytes": 100},
            "dump": {"ms": 0.0, "calls": 0, "bytes": 0},
            "write": {"ms": 1.0, "calls": 1, "bytes": 100},
            "graph_destroy": {"ms": 2.0, "calls": 1, "bytes": 0},
            "buffer_free": {"ms": 1.0, "calls": 1, "bytes": 0},
            "mod_unload": {"ms": 2.0, "calls": 2, "bytes": 0},
        },
        "counters": {
            "plan_lines": 10, "plan_bytes": 1000, "nodes": 5, "edges": 4,
            "bufs": 8, "segments": 3, "inst_calls": 3, "launch_calls": 3,
            "graph_nodes": 5, "graph_deps": 4, "mod_loads": 2, "elf_bytes": 2000,
            "alloc_calls": 3, "alloc_req_bytes": 1000, "alloc_bytes": 1000,
            "input_files": 2, "input_unique_files": 2, "input_read_bytes": 500,
            "input_write_bytes": 500, "fnv_buffers": 3, "fnv_bytes": 300,
            "fnv_skipped": 0, "out_files": 1, "out_bytes": 100,
            "dump_calls": 0, "dump_bytes": 0,
        },
        "note": "upload is host adb push; runner measures input_load",
    }
    return "TIMING " + json.dumps(obj, ensure_ascii=False)


DEVICE_LOG = """midaGraphInstantiate -> 1 exec=ok (10.0 ms)
midaGraphInstantiate -> 2 exec=ok (12.5 ms)
LaunchGraphAsync=0 StreamSync=0 DeviceSync=0 (8.0 ms)
LaunchGraphAsync=0 StreamSync=0 DeviceSync=0 (9.0 ms)
graph-launch nodes=5 iters=2 avg=2.5 ms
"""

DEVICE_LOG_OPT = """midaGraphInstantiate -> 1 exec=ok (8.0 ms)
midaGraphInstantiate -> 2 exec=ok (9.0 ms)
LaunchGraphAsync=0 StreamSync=0 DeviceSync=0 (6.0 ms)
LaunchGraphAsync=0 StreamSync=0 DeviceSync=0 (7.0 ms)
graph-launch nodes=5 iters=2 avg=2.0 ms
"""


class TestParseRunnerTiming(unittest.TestCase):
    def test_multi_line_multi_phase(self):
        text = "\n".join([
            _timing_line("base", job=0, total_ms=100.0),
            "some unrelated log line",
            _timing_line("base", job=1, total_ms=90.0),
        ])
        out = P.parse_runner_timing(text)
        self.assertEqual(out["line_count"], 2)
        self.assertEqual(len(out["records"]), 2)
        self.assertEqual(out["warnings"], [])
        r0 = out["records"][0]
        self.assertEqual(r0["schema"], "xmnpu.runner.timing.v1")
        self.assertEqual(r0["label"], "base")
        self.assertEqual(r0["job"], 0)
        self.assertEqual(r0["rc"], 0)
        self.assertAlmostEqual(r0["total_ms"], 100.0)
        self.assertEqual(len(r0["phases"]), 17)
        self.assertAlmostEqual(r0["phases"]["instantiate"]["ms"], 12.5)
        self.assertEqual(r0["counters"]["nodes"], 5)
        self.assertIn("raw", r0)

    def test_bad_lines_warn_and_skip(self):
        text = "\n".join([
            "TIMING not-json",
            "TIMING {\"schema\":\"other.schema\",\"total_ms\":1,\"phases\":{}}",
            "TIMING {\"schema\":\"xmnpu.runner.timing.v1\"}",  # 缺 total_ms/phases
            "TIMING [1,2,3]",  # 非对象
            _timing_line("ok"),
            "FRAME_TIMING {\"schema\":\"xmnpu.runner.frame_timing.v1\"}",  # 不应误匹配
        ])
        out = P.parse_runner_timing(text)
        self.assertEqual(len(out["records"]), 1)
        self.assertEqual(out["records"][0]["label"], "ok")
        self.assertGreaterEqual(len(out["warnings"]), 4)
        self.assertEqual(out["line_count"], 5)  # FRAME_TIMING 行不计入

    def test_empty_and_none(self):
        for text in ("", None, "   \n  "):
            out = P.parse_runner_timing(text)
            self.assertEqual(out["records"], [])
            self.assertTrue(out["warnings"])

    def test_device_log_text(self):
        dev = P.parse_device_log_text(DEVICE_LOG)
        self.assertTrue(dev["parse_ok"])
        self.assertAlmostEqual(dev["instantiate_ms_sum"], 22.5)
        self.assertAlmostEqual(dev["sync_ms_sum"], 17.0)
        self.assertAlmostEqual(dev["graph_launch_avg_ms"], 2.5)
        self.assertTrue(dev["sync_rc_ok"])


class TestArmAndComparison(unittest.TestCase):
    def _arms(self):
        base = P.build_arm("base", "base", _timing_line("base"), DEVICE_LOG,
                           metadata={"precision": "f16", "plan_sha256": "a" * 64})
        opt = P.build_arm("opt", "opt", _timing_line("opt", total_ms=80.0,
                           instantiate_ms=9.0, launch_ms=7.0), DEVICE_LOG_OPT,
                          metadata={"precision": "f16", "plan_sha256": "b" * 64})
        return base, opt

    def test_arm_summary_fields(self):
        base, opt = self._arms()
        for arm in (base, opt):
            self.assertIn(arm["timing"]["record_count"], (1, None))
            self.assertEqual(arm["timing"]["record_count"], 1)
            self.assertIn("instantiate", arm["timing"]["primary_phases_ms"])
            self.assertIsNotNone(arm["device"]["instantiate_ms_sum"])
            self.assertEqual(arm["metadata"]["precision"], "f16")
        self.assertAlmostEqual(base["device"]["instantiate_ms_sum"], 22.5)
        self.assertAlmostEqual(opt["device"]["instantiate_ms_sum"], 17.0)

    def test_delta_and_speedup(self):
        base, opt = self._arms()
        comp = P.build_comparison(base, opt)
        m = comp["device.instantiate_ms_sum"]
        self.assertAlmostEqual(m["base"], 22.5)
        self.assertAlmostEqual(m["opt"], 17.0)
        self.assertAlmostEqual(m["delta"], -5.5)
        self.assertAlmostEqual(m["delta_pct"], -5.5 / 22.5 * 100.0)
        self.assertAlmostEqual(m["speedup"], 22.5 / 17.0)
        rm = comp["runner.total_ms"]
        self.assertAlmostEqual(rm["base"], 100.0)
        self.assertAlmostEqual(rm["opt"], 80.0)

    def test_missing_metric_is_null(self):
        base = P.build_arm("base", "base", "", "")
        opt = P.build_arm("opt", "opt", _timing_line("opt"), DEVICE_LOG_OPT)
        comp = P.build_comparison(base, opt)
        self.assertIsNone(comp["device.instantiate_ms_sum"]["base"])
        self.assertIsNone(comp["device.instantiate_ms_sum"]["delta"])
        self.assertIsNone(comp["device.instantiate_ms_sum"]["speedup"])

    def test_default_verdict_not_evaluated(self):
        base, opt = self._arms()
        comp = P.build_comparison(base, opt)
        v = P.evaluate_verdict(comp)
        self.assertEqual(v["status"], "not_evaluated")
        self.assertFalse(v["gate_evaluated"])
        self.assertIsNone(v["thresholds"]["source"])

    def test_explicit_threshold_pass(self):
        base, opt = self._arms()
        comp = P.build_comparison(base, opt)
        v = P.evaluate_verdict(comp, max_regression_pct=10.0)
        self.assertEqual(v["status"], "pass")
        self.assertTrue(v["gate_evaluated"])
        self.assertEqual(v["thresholds"]["source"], "caller_supplied")

    def test_explicit_threshold_fail(self):
        base = P.build_arm("base", "base", _timing_line("base"), DEVICE_LOG)
        slow = DEVICE_LOG.replace("(10.0 ms)", "(30.0 ms)").replace(
            "(12.5 ms)", "(35.0 ms)").replace("avg=2.5 ms", "avg=6.0 ms")
        opt = P.build_arm("opt", "opt", _timing_line("opt", total_ms=200.0), slow)
        comp = P.build_comparison(base, opt)
        v = P.evaluate_verdict(comp, max_regression_pct=10.0)
        self.assertEqual(v["status"], "fail")
        self.assertTrue(v["gate_evaluated"])
        self.assertIn("delta_pct", v["reason"])

    def test_min_speedup_fail(self):
        base, opt = self._arms()
        comp = P.build_comparison(base, opt)
        v = P.evaluate_verdict(comp, min_speedup=2.0)
        self.assertEqual(v["status"], "fail")  # speedup≈1.32 < 2.0

    def test_report_schema_fields(self):
        base, opt = self._arms()
        rep = P.build_report(base, opt, warnings=["w1"])
        self.assertEqual(rep["schema"], "xmnpu.perf_ab.v1")
        self.assertEqual(rep["protocol_version"], "1.0")
        self.assertFalse(rep["executed"])
        self.assertFalse(rep["device_access"])
        self.assertIn("generated_at", rep)
        self.assertEqual(len(rep["arms"]), 2)
        self.assertIn("comparison", rep)
        self.assertIn("verdict", rep)
        self.assertEqual(rep["warnings"], ["w1"])
        self.assertTrue(rep["limitations"])


class TestCli(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="xmnpu_perf_ab_test_")

    def _write(self, name, text):
        path = os.path.join(self.tmp, name)
        with open(path, "w", encoding="utf-8") as f:
            f.write(text)
        return path

    def _run(self, *extra):
        bt = self._write("base_timing.log", _timing_line("base") + "\n")
        bd = self._write("base_device.log", DEVICE_LOG)
        ot = self._write("opt_timing.log", _timing_line("opt", total_ms=80.0) + "\n")
        od = self._write("opt_device.log", DEVICE_LOG_OPT)
        cmd = [PY, os.path.join(HERE, "xmnpu_perf_ab.py"),
               "--base-timing", bt, "--base-device-log", bd,
               "--opt-timing", ot, "--opt-device-log", od] + list(extra)
        return subprocess.run(cmd, capture_output=True, text=True, timeout=60)

    def test_end_to_end_report(self):
        out = os.path.join(self.tmp, "report.json")
        r = self._run("--out", out)
        self.assertEqual(r.returncode, 0, r.stderr)
        with open(out, encoding="utf-8") as f:
            rep = json.load(f)
        self.assertEqual(rep["schema"], "xmnpu.perf_ab.v1")
        self.assertFalse(rep["executed"])
        self.assertFalse(rep["device_access"])
        self.assertEqual(rep["verdict"]["status"], "not_evaluated")
        self.assertEqual(len(rep["arms"]), 2)
        self.assertAlmostEqual(
            rep["comparison"]["device.instantiate_ms_sum"]["speedup"], 22.5 / 17.0)

    def test_explicit_gate_cli(self):
        out = os.path.join(self.tmp, "report_gate.json")
        r = self._run("--out", out, "--max-regression-pct", "10.0")
        self.assertEqual(r.returncode, 0, r.stderr)
        with open(out, encoding="utf-8") as f:
            rep = json.load(f)
        self.assertEqual(rep["verdict"]["status"], "pass")
        self.assertTrue(rep["verdict"]["gate_evaluated"])

    def test_missing_file_nonzero(self):
        r = self._run("--base-timing", os.path.join(self.tmp, "nope.log"))
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("错误", r.stderr)

    def test_empty_timing_nonzero(self):
        bt = self._write("empty_timing.log", "no timing here\n")
        bd = self._write("base_device.log", DEVICE_LOG)
        ot = self._write("opt_timing.log", _timing_line("opt") + "\n")
        od = self._write("opt_device.log", DEVICE_LOG_OPT)
        cmd = [PY, os.path.join(HERE, "xmnpu_perf_ab.py"),
               "--base-timing", bt, "--base-device-log", bd,
               "--opt-timing", ot, "--opt-device-log", od]
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("无有效 TIMING 记录", r.stderr)

    def test_bad_timing_lines_still_report_with_warnings(self):
        bt = self._write("bad_timing.log",
                         "TIMING garbage\n"
                         "TIMING {not json\n"
                         + _timing_line("base") + "\n")
        bd = self._write("base_device.log", DEVICE_LOG)
        ot = self._write("opt_timing.log", _timing_line("opt") + "\n")
        od = self._write("opt_device.log", DEVICE_LOG_OPT)
        out = os.path.join(self.tmp, "rep_warn.json")
        cmd = [PY, os.path.join(HERE, "xmnpu_perf_ab.py"),
               "--base-timing", bt, "--base-device-log", bd,
               "--opt-timing", ot, "--opt-device-log", od, "--out", out]
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        self.assertEqual(r.returncode, 0, r.stderr)
        with open(out, encoding="utf-8") as f:
            rep = json.load(f)
        ws = rep["warnings"]
        self.assertTrue(any("TIMING 后无 JSON" in w for w in ws))
        self.assertTrue(any("JSON 解析失败" in w for w in ws))


if __name__ == "__main__":
    unittest.main(verbosity=2)