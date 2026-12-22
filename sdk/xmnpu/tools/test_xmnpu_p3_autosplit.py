#!/usr/bin/env python3
"""Host-only tests for P3 automatic large-plan segmentation (xmnpu_compile.py).

Run with:
    tools/mlvenv/bin/python tools/test_xmnpu_p3_autosplit.py

纯主机测试：仅调用 compile_model / compute_plan_segmentation / guard / 本地
bundle preflight（interpret 路径），不触设备、不联网、不调用 adb。
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / "tools"
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

import xmnpu_compile as XC  # noqa: E402

MODELS = ROOT / "models" / "prepared"
MNIST_SHA = "5c650c473905b449a04e03c9f709d9602274241a0437d5c2beac8123142393f4"
MOBILENET_SHA = "04a6102f86d88a1ba46113869675ca8d97157a1582e2c5566e4bd79f43185ce6"

_CACHE: Dict[str, Any] = {}


def make_plan(n: int, node_args: Optional[List[str]] = None,
              extra_lines: Optional[List[str]] = None) -> str:
    """Synthetic plan text with n nodes in deterministic order."""
    lines = ["buf b1 4096 in", "buf b2 8192 out", "subbuf s1 b1 0 2048"]
    if extra_lines:
        lines.extend(extra_lines)
    for i in range(n):
        if node_args:
            args = node_args[i % len(node_args)]
        else:
            args = "arg=ptr:b1 arg=u32:%d" % (i % 1000)
        lines.append("node n%d k.elf zeroKernel %s" % (i, args))
    lines.append("edge n0 n1")
    return "\n".join(lines) + "\n"


def _get_mobile() -> Dict[str, Any]:
    """Compile mobilenetv2 once (default f16, P1 lowering) for reuse."""
    if "mobile" not in _CACHE:
        import xmnpu_compile as XC
        tmp = tempfile.mkdtemp(prefix="xmnpu_p3_autosplit_mobile_")
        res = XC.compile_model(
            str(MODELS / "mobilenetv2.onnx"), precision="f16", default_batch=1,
            out_dir=os.path.join(tmp, "out"), emit_plan=True, emit_ir=True)
        assert res.status == "ok", res.status
        _CACHE["mobile"] = {"res": res, "tmp": tmp,
                            "plan_path": res.plan_path,
                            "plan_text": res.compiled["plan"]}
    return _CACHE["mobile"]


class SegmentationUnitTests(unittest.TestCase):
    def test_summarize_plan_and_argbytes(self) -> None:
        node = ("node n0 k.elf zeroKernel arg=ptr:in arg=u32:7 arg=u64:9 "
                "arg=raw:00112233 arg=tma:b:2:0:16x8 "
                "arg=va5:00112233445566778899aabbccddeeff0011223344:b "
                "arg=va:x dispatch=1,1,1 block=128,1,1 # comment")
        plan = ("# header comment\n\nbuf in 4096 in\nbuf out 4096 out\n"
                "subbuf s in 0 1024\n" + node + "\nnode n1 k.elf zeroKernel arg=u32:1\n"
                "edge n0 n1\n")
        info = XC.summarize_plan_for_segmentation(plan)
        self.assertEqual(info["plan_nodes"], 2)
        self.assertEqual(info["plan_bufs"], 2)
        self.assertEqual(info["plan_subbufs"], 1)
        self.assertEqual(info["plan_edges"], 1)
        self.assertEqual(info["plan_buf_bytes"], 8192)
        # ptr=16+8, u32=16+4, u64=16+8, raw(4B)=16+4, tma=16+64, va5(21B)=16+21, va=16+8
        self.assertEqual(info["node_arg_bytes"][0], 24 + 20 + 24 + 20 + 80 + 37 + 24)
        self.assertEqual(info["node_arg_bytes"][1], 20)
        self.assertEqual(info["max_node_arg_bytes_est"], 229)
        self.assertEqual(info["plan_arg_bytes_est"], 249)

    def test_small_plan_not_triggered(self) -> None:
        r = XC.compute_plan_segmentation(make_plan(100))
        self.assertFalse(r["triggered"])
        self.assertEqual(r["schema"], XC.PLAN_SEGMENTATION_SCHEMA)
        self.assertEqual(r["plan_nodes"], 100)
        self.assertEqual(r["split_nodes"], 0)
        self.assertEqual(r["runner_args"], [])
        self.assertEqual(r["segment_count"], 1)
        self.assertEqual(r["segments"], [])
        self.assertTrue(r["ok"])
        self.assertNotIn("--split-nodes", r["runner_command"])

    def test_threshold_boundary_4096_4097(self) -> None:
        p4096 = make_plan(4096)
        r = XC.compute_plan_segmentation(p4096)
        self.assertFalse(r["triggered"], r["reason"])
        self.assertEqual(r["runner_args"], [])
        r2 = XC.compute_plan_segmentation(make_plan(4097))
        self.assertTrue(r2["triggered"])
        self.assertEqual(r2["split_nodes"], 3000)
        self.assertEqual(r2["segment_count"], 2)
        self.assertEqual([s["nodes"] for s in r2["segments"]], [3000, 1097])
        self.assertEqual(r2["runner_args"], ["--split-nodes", "3000", "--no-inspect"])
        self.assertIn("--split-nodes 3000 --no-inspect", r2["runner_command"])
        self.assertTrue(r2["ok"])
        self.assertEqual(r2["max_segment_nodes"], 3000)

    def test_large_plan_segments_and_safe_budget(self) -> None:
        r = XC.compute_plan_segmentation(make_plan(7082))
        self.assertTrue(r["triggered"])
        self.assertEqual(r["split_nodes"], 3000)
        self.assertEqual(r["segment_count"], 3)
        self.assertEqual([s["nodes"] for s in r["segments"]], [3000, 3000, 1082])
        self.assertTrue(r["ok"])
        self.assertLessEqual(r["max_segment_arg_bytes_est"], XC.PLAN_SEGMENT_SAFE_ARGBYTES)

    def test_arg_bytes_trigger_and_segment_cap(self) -> None:
        # 30 nodes x (16 + 60000) bytes = 1,800,480 arg-bytes > observed 1,622,452 limit
        big = "arg=raw:" + "00" * 60000
        r = XC.compute_plan_segmentation(make_plan(30, node_args=[big]))
        self.assertTrue(r["triggered"])
        self.assertIn("arg-byte", r["reason"])
        self.assertTrue(r["clamped"])
        self.assertLess(r["split_nodes"], 30)
        self.assertLessEqual(r["max_segment_arg_bytes_est"], XC.PLAN_SEGMENT_SAFE_ARGBYTES)
        self.assertTrue(r["ok"], r["issues"])
        self.assertTrue(r["notes"])

    def test_single_node_over_limit_reported(self) -> None:
        big = "arg=raw:" + "00" * 1700000  # 1.7 MB raw > 1,622,452 arg-bytes
        r = XC.compute_plan_segmentation(make_plan(1, node_args=[big]))
        self.assertTrue(r["triggered"])
        self.assertFalse(r["ok"])
        self.assertEqual(r["split_nodes"], 1)
        self.assertTrue(any("single node" in s for s in r["issues"]), r["issues"])

    def test_explicit_split_nodes_force_and_clamp(self) -> None:
        r = XC.compute_plan_segmentation(make_plan(10), split_nodes=4)
        self.assertTrue(r["triggered"])
        self.assertEqual(r["reason"], "explicit split_nodes=4")
        self.assertEqual(r["split_nodes"], 4)
        self.assertEqual([s["nodes"] for s in r["segments"]], [4, 4, 2])
        self.assertTrue(r["ok"])
        r2 = XC.compute_plan_segmentation(make_plan(10), split_nodes=10000)
        self.assertTrue(r2["triggered"])
        self.assertTrue(r2["clamped"])
        self.assertLessEqual(r2["split_nodes"], XC.PLAN_SINGLE_INSTANTIATE_MAX_NODES)
        self.assertEqual(r2["split_nodes"], 10)  # never larger than the plan
        self.assertEqual(len(r2["segments"]), 1)
        self.assertTrue(r2["ok"])
        self.assertTrue(r2["notes"])

    def test_explicit_split_nodes_zero_disables(self) -> None:
        r = XC.compute_plan_segmentation(make_plan(5000), split_nodes=0)
        self.assertFalse(r["triggered"])
        self.assertTrue(r["disabled"])
        self.assertEqual(r["runner_args"], [])
        self.assertFalse(r["ok"])
        self.assertTrue(r["issues"])
        # small plan with split_nodes=0 stays silent/ok
        r2 = XC.compute_plan_segmentation(make_plan(20), split_nodes=0)
        self.assertFalse(r2["triggered"])
        self.assertTrue(r2["ok"])
        self.assertEqual(r2["issues"], [])

    def test_invalid_arguments(self) -> None:
        for bad in (-1, True, "4", 2.5):
            with self.assertRaises(Exception) as cm:
                XC.compute_plan_segmentation(make_plan(5), split_nodes=bad)  # type: ignore[arg-type]
            self.assertEqual(getattr(cm.exception, "code", None), "E_ATTR_VALUE", bad)
        with self.assertRaises(Exception) as cm:
            XC.compute_plan_segmentation(123)  # type: ignore[arg-type]
        self.assertEqual(getattr(cm.exception, "code", None), "E_INPUT")
        with self.assertRaises(Exception) as cm:
            XC.compute_plan_segmentation(make_plan(5), node_threshold=0)
        self.assertEqual(getattr(cm.exception, "code", None), "E_ATTR_VALUE")

    def test_accepts_compiled_dict(self) -> None:
        plan = make_plan(4097)
        r = XC.compute_plan_segmentation({"plan": plan})
        self.assertTrue(r["triggered"])
        self.assertEqual(r["plan_nodes"], 4097)


class CompileIntegrationTests(unittest.TestCase):
    def test_compile_default_no_segmentation_and_plan_sha(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            base = XC.compile_model(str(MODELS / "mnist.onnx"), precision="f16",
                                    default_batch=1, out_dir=os.path.join(td, "out"))
            plan = base.compiled["plan"]
            self.assertEqual(hashlib.sha256(plan.encode("utf-8")).hexdigest(), MNIST_SHA)
            self.assertNotIn("segmentation", base.report)
            self.assertIsNotNone(base.segmentation)
            self.assertFalse(base.segmentation["triggered"])
            self.assertEqual(base.segmentation["plan_nodes"], 49)
            self.assertFalse(os.path.exists(os.path.join(td, "out", "segmentation.json")))
            self.assertNotIn("optimization", base.report)
            self.assertNotIn("memplan", base.report)

    def test_compile_explicit_split_and_report(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out = os.path.join(td, "out")
            rep_path = os.path.join(td, "seg_report.json")
            res = XC.compile_model(str(MODELS / "mnist.onnx"), precision="f16",
                                   default_batch=1, out_dir=out,
                                   split_nodes=4, segment_report=rep_path)
            plan = res.compiled["plan"]
            # segmentation metadata never rewrites the plan text
            self.assertEqual(hashlib.sha256(plan.encode("utf-8")).hexdigest(), MNIST_SHA)
            s = res.report["segmentation"]
            self.assertEqual(s["plan_nodes"], 49)
            self.assertEqual(s["segment_count"], 13)
            self.assertEqual(s["split_nodes"], 4)
            self.assertEqual([x["nodes"] for x in s["segments"][:12]], [4] * 12)
            self.assertEqual(s["segments"][-1]["nodes"], 1)
            self.assertEqual(s["runner_args"], ["--split-nodes", "4", "--no-inspect"])
            self.assertTrue(s["ok"])
            self.assertTrue(os.path.isfile(rep_path))
            disk = json.load(open(rep_path, encoding="utf-8"))
            self.assertEqual(disk["schema"], XC.PLAN_SEGMENTATION_SCHEMA)
            self.assertEqual(disk["split_nodes"], 4)
            self.assertTrue(os.path.isfile(os.path.join(out, "segmentation.json")))
            self.assertEqual(res.report["segmentation"].get("file"),
                             os.path.join(out, "segmentation.json"))

    def test_compile_segment_report_only_small_model(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            rep_path = os.path.join(td, "seg_report.json")
            res = XC.compile_model(str(MODELS / "mnist.onnx"), precision="f16",
                                   default_batch=1, emit_ir=False, emit_plan=False,
                                   segment_report=rep_path)
            self.assertIn("segmentation", res.report)
            s = res.report["segmentation"]
            self.assertFalse(s["triggered"])
            self.assertFalse(s["ok"] is False)
            self.assertEqual(s["runner_args"], [])
            self.assertTrue(os.path.isfile(rep_path))
            self.assertEqual(json.load(open(rep_path, encoding="utf-8"))["plan_nodes"], 49)

    def test_compile_invalid_split_nodes(self) -> None:
        with self.assertRaises(Exception) as cm:
            XC.compile_model(str(MODELS / "mnist.onnx"), precision="f16",
                             default_batch=1, split_nodes=-3)
        self.assertEqual(getattr(cm.exception, "code", None), "E_ATTR_VALUE")

    def test_cli_split_nodes_and_segment_report(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out = os.path.join(td, "out")
            rep_path = os.path.join(td, "rep.json")
            proc = subprocess.run(
                [sys.executable, str(TOOLS / "xmnpu_compile.py"),
                 str(MODELS / "mnist.onnx"), "--precision", "f16",
                 "--default-batch", "1", "--split-nodes", "0",
                 "--segment-report", rep_path, "--json", "--out", out],
                cwd=str(ROOT), capture_output=True, text=True, timeout=120)
            self.assertEqual(proc.returncode, 0, proc.stderr[-500:])
            rep = json.loads(proc.stdout)
            s = rep["segmentation"]
            self.assertFalse(s["triggered"])
            self.assertTrue(s["disabled"])
            self.assertTrue(os.path.isfile(rep_path))
            sha = hashlib.sha256(open(os.path.join(out, "plan.xkg"), "rb").read()).hexdigest()
            self.assertEqual(sha, MNIST_SHA)
            # invalid negative split-nodes -> E_ATTR_VALUE exit 2
            proc2 = subprocess.run(
                [sys.executable, str(TOOLS / "xmnpu_compile.py"),
                 str(MODELS / "mnist.onnx"), "--precision", "f16",
                 "--default-batch", "1", "--split-nodes", "-1", "--json"],
                cwd=str(ROOT), capture_output=True, text=True, timeout=120)
            self.assertEqual(proc2.returncode, 2, proc2.stderr[-400:])
            err = json.loads(proc2.stdout) if proc2.stdout.strip().startswith("{") else {
                "error": {"code": "E_ATTR_VALUE"}}
            self.assertEqual(err["error"]["code"], "E_ATTR_VALUE")

    def test_mobilenetv2_auto_split_guard_preflight(self) -> None:
        if not (MODELS / "mobilenetv2.onnx").exists():
            self.skipTest("mobilenetv2.onnx missing")
        d = _get_mobile()
        res = d["res"]
        s = res.segmentation
        self.assertTrue(s["triggered"])
        self.assertEqual(s["plan_nodes"], 11380)
        self.assertEqual(s["split_nodes"], 3000)
        self.assertEqual(s["segment_count"], 4)
        self.assertEqual([x["nodes"] for x in s["segments"]], [3000, 3000, 3000, 2380])
        self.assertEqual(s["runner_args"], ["--split-nodes", "3000", "--no-inspect"])
        self.assertLessEqual(s["max_segment_arg_bytes_est"],
                             XC.PLAN_SEGMENT_SAFE_ARGBYTES)
        self.assertTrue(s["ok"], s["issues"])
        # default plan sha unchanged by auto-segmentation metadata
        sha = hashlib.sha256(d["plan_text"].encode("utf-8")).hexdigest()
        self.assertEqual(sha, MOBILENET_SHA)
        self.assertEqual(res.report["segmentation"]["split_nodes"], 3000)
        self.assertTrue(os.path.isfile(os.path.join(d["tmp"], "out", "segmentation.json")))
        # opt-out and forced clamp on the real large plan
        off = XC.compute_plan_segmentation(d["plan_text"], split_nodes=0)
        self.assertFalse(off["triggered"])
        self.assertTrue(off["disabled"])
        self.assertFalse(off["ok"])
        forced = XC.compute_plan_segmentation(d["plan_text"], split_nodes=7000)
        self.assertTrue(forced["triggered"])
        self.assertTrue(forced["clamped"], forced["notes"])
        self.assertLess(forced["split_nodes"], 7000)
        self.assertLessEqual(forced["max_segment_arg_bytes_est"],
                             XC.PLAN_SINGLE_INSTANTIATE_MAX_ARGBYTES)
        self.assertTrue(forced["ok"], forced["issues"])
        # local guard + bundle preflight (host-only, no device)
        import xmnpu_guard as G
        from xmnpu_kgraph_bundle import export_runtime_bundle
        bundle_dir = os.path.join(d["tmp"], "bundle")
        if not _CACHE.get("bundle_checked"):
            manifest = export_runtime_bundle(res, bundle_dir, preflight=True, strict=True)
            self.assertTrue(manifest.get("ok"))
            self.assertTrue(manifest["guard"]["ok"])
            self.assertEqual(manifest["guard"]["errors_total"], 0)
            pre = json.load(open(os.path.join(bundle_dir, "preflight.json"),
                                 encoding="utf-8"))
            self.assertTrue(pre.get("ok"))
            self.assertEqual(pre.get("error_codes"), {})
            self.assertIn("PLAN_LARGE_INSTANTIATE", pre.get("warning_codes", {}))
            _CACHE["bundle_checked"] = True
        bundle_plan = os.path.join(bundle_dir, "plan.xkg")
        self.assertTrue(os.path.isfile(bundle_plan))
        rep = G.validate_plan(bundle_plan, strict=True, waiver=True,
                              elf_root=os.path.join(bundle_dir, "elfs"))
        self.assertTrue(rep.ok, rep.text()[:500])
        self.assertTrue(rep.has_code("PLAN_LARGE_INSTANTIATE", "WARN"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
