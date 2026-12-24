#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Offline tests for tools/xmnpu_ort_baseline.py (host-only, no device/adb).

The unit tests use an injected fake InferenceSession for deterministic structure
and failure-class behavior.  A small number of CLI integration tests run the real
ONNX Runtime CPU session on the fixed repository golden inputs; the full 23-model
integration run uses warmup=0 and iterations=1 to stay well under 60 seconds.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from typing import Any, Dict, List, Optional

TOOLS_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(TOOLS_DIR)
for _p in (TOOLS_DIR, ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np

import xmnpu_e2e_model as E
import xmnpu_model_lib as ML
import xmnpu_ort_baseline as B

_ORT_TYPE_BY_DTYPE = {
    "float32": "tensor(float)",
    "float16": "tensor(float16)",
    "float64": "tensor(double)",
    "int8": "tensor(int8)",
    "uint8": "tensor(uint8)",
    "int16": "tensor(int16)",
    "int32": "tensor(int32)",
    "int64": "tensor(int64)",
    "bool": "tensor(bool)",
}

_REF_CACHE: Dict[str, Any] = {}


def reference_for(model_id: str):
    """Load (files, spec, golden, ginfo) for an actual registered model."""
    if model_id not in _REF_CACHE:
        files = B.resolve_model_files(model_id)
        spec = E.get_model_spec(model_id)
        if spec is None:
            raise AssertionError("registry has no spec for %r" % (model_id,))
        case = E.Case(id=model_id, model_path=files["model_abs"],
                      golden_path=files["golden_abs"], spec=spec)
        golden, ginfo = E.load_golden_checked(case)
        _REF_CACHE[model_id] = (files, spec, golden, ginfo)
    return _REF_CACHE[model_id]


class FakeSession:
    """Minimal InferenceSession stand-in with controllable metadata/run."""

    def __init__(self, inputs: List[Dict[str, Any]], outputs: List[Dict[str, Any]],
                 *, providers: Optional[List[str]] = None,
                 run_result: Optional[List[np.ndarray]] = None,
                 run_error: Optional[BaseException] = None):
        self._inputs = list(inputs)
        self._outputs = list(outputs)
        self._providers = list(providers) if providers is not None else [B.EXECUTION_PROVIDER]
        self._run_result = run_result
        self._run_error = run_error
        self.run_calls = 0
        self.run_feeds: List[Dict[str, np.ndarray]] = []
        self.run_output_names: List[Any] = []

    def get_inputs(self):
        return list(self._inputs)

    def get_outputs(self):
        return list(self._outputs)

    def get_providers(self):
        return list(self._providers)

    def run(self, output_names, feeds):
        self.run_calls += 1
        self.run_output_names.append(output_names)
        self.run_feeds.append({str(k): np.asarray(v).copy() for k, v in dict(feeds).items()})
        if self._run_error is not None:
            raise self._run_error
        if self._run_result is None:
            raise AssertionError("FakeSession.run called without a configured result")
        return [np.asarray(arr).copy() for arr in self._run_result]


def _io_metadata(items: List[Dict[str, Any]],
                 name_overrides: Optional[Dict[str, str]] = None) -> List[Dict[str, Any]]:
    overrides = name_overrides or {}
    out = []
    for item in items:
        dtype = str(item.get("dtype", "float32"))
        out.append({
            "name": overrides.get(str(item["name"]), str(item["name"])),
            "shape": list(item.get("shape") or []),
            "type": _ORT_TYPE_BY_DTYPE.get(dtype, "tensor(float)"),
        })
    return out


def fake_factory_for(model_id: str, *, input_names: Optional[Dict[str, str]] = None,
                     output_names: Optional[Dict[str, str]] = None,
                     providers: Optional[List[str]] = None,
                     delta: float = 0.0,
                     run_error: Optional[BaseException] = None,
                     session_error: Optional[BaseException] = None,
                     create_ms: float = 0.25):
    """Return (session_factory, sessions_list) using actual golden values."""
    files, spec, golden, _ginfo = reference_for(model_id)
    input_meta = _io_metadata(list(spec.get("inputs") or []), input_names)
    output_meta = _io_metadata(list(spec.get("outputs") or []), output_names)
    result = [np.asarray(golden["outputs"][str(item["name"])], dtype=np.float32) + delta
              for item in list(spec.get("outputs") or [])]
    sessions: List[FakeSession] = []

    def factory(model_path: str, config: Dict[str, Any]):
        if session_error is not None:
            raise session_error
        sess = FakeSession(input_meta, output_meta, providers=providers,
                           run_result=result, run_error=run_error)
        sessions.append(sess)
        return sess, create_ms

    return factory, sessions


class OrtBaselineUnitTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory(prefix="xmnpu_ort_baseline_test_")
        cls.tmp = cls._tmp.name
        cls.wide_files, cls.wide_spec, cls.wide_golden, cls.wide_ginfo = reference_for("wide_deep_rec")

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def config(self, **kw):
        defaults = dict(iterations=2, warmup=1, threads=1,
                        selected_models=["wide_deep_rec"])
        defaults.update(kw)
        return B.make_config(**defaults)

    # ---- golden parsing / input mapping -------------------------------------
    def test_parse_golden_inputs_npz_prefix_and_mapping(self):
        path = os.path.join(self.tmp, "sample_golden.npz")
        np.savez(path,
                 **{"in::features": np.ones((1, 4), dtype=np.float32),
                    "in::token": np.ones((1, 2), dtype=np.int64),
                    "out::probs": np.zeros((1, 3), dtype=np.float32),
                    "__meta__": np.array("{}")})
        inputs = B.parse_golden_inputs(path)
        self.assertEqual(set(inputs), {"features", "token"})
        self.assertEqual(inputs["features"].dtype, np.float32)
        self.assertEqual(inputs["token"].dtype, np.int64)
        mapped = B.parse_golden_inputs({"in::a": np.zeros(2), "in::b": np.ones(3),
                                        "out::c": np.zeros(1), "__meta__": "{}"})
        self.assertEqual(set(mapped), {"a", "b"})
        with self.assertRaises(ValueError):
            B.parse_golden_inputs({"out::only": np.zeros(1)})
        with self.assertRaises(ValueError):
            B.parse_golden_inputs(os.path.join(self.tmp, "missing.npz"))

    def test_parse_golden_inputs_matches_actual_registry_golden(self):
        actual = B.parse_golden_inputs(self.wide_files["golden_abs"])
        self.assertEqual(set(actual), set(self.wide_golden["inputs"]))
        for name, arr in actual.items():
            np.testing.assert_array_equal(arr, self.wide_golden["inputs"][name])

    def test_build_feeds_exact_only_and_mismatch_categories(self):
        meta = [{"name": "features", "shape": [1, 4], "type": "tensor(float)"}]
        golden = {"features": np.arange(4, dtype=np.float32).reshape(1, 4)}
        feeds, report = B.build_feeds(golden, meta)
        self.assertTrue(report["ok"])
        self.assertEqual(report["feed_order"], ["features"])
        self.assertEqual(len(report["comparisons"]), 1)
        comp = report["comparisons"][0]
        self.assertEqual(comp["name"], "features")
        self.assertTrue(comp["golden_present"])
        self.assertTrue(comp["shape_ok"])
        self.assertTrue(comp["dtype_ok"])
        self.assertEqual(comp["model_shape"], [1, 4])
        self.assertEqual(comp["golden_shape"], [1, 4])
        self.assertEqual(comp["golden_dtype"], "float32")
        self.assertIsNotNone(feeds)
        np.testing.assert_array_equal(feeds["features"], golden["features"])

        _, report = B.build_feeds({"other": np.zeros((1, 4), dtype=np.float32)}, meta)
        self.assertFalse(report["ok"])
        self.assertIn("features", report["missing_golden_inputs"])
        self.assertIn("other", report["extra_golden_inputs"])

        _, report = B.build_feeds({"features": np.zeros((2, 4), dtype=np.float32)}, meta)
        self.assertFalse(report["ok"])
        self.assertEqual(report["shape_mismatches"][0]["reason"], "dim_mismatch")

        _, report = B.build_feeds({"features": np.zeros((4,), dtype=np.float32)}, meta)
        self.assertFalse(report["ok"])
        self.assertEqual(report["shape_mismatches"][0]["reason"], "rank_mismatch")

        _, report = B.build_feeds({"features": np.zeros((1, 4), dtype=np.float64)}, meta)
        self.assertFalse(report["ok"])
        self.assertEqual(report["dtype_mismatches"][0]["model_dtype"], "float32")

        _, report = B.build_feeds({"features": np.zeros((1, 4), dtype=np.float32)},
                                  [{"name": "features", "shape": ["batch", 4], "type": "tensor(float)"}])
        self.assertTrue(report["ok"], "dynamic dim markers must not be treated as static mismatches")

    def test_check_output_names_exact(self):
        golden = {"a": np.zeros(1), "b": np.zeros(2)}
        ok = B.check_output_names(["a", "b"], golden)
        self.assertTrue(ok["ok"])
        missing = B.check_output_names(["a"], golden)
        self.assertFalse(missing["ok"])
        self.assertEqual(missing["golden_outputs_missing_from_model"], ["b"])
        extra = B.check_output_names(["a", "b", "z"], golden)
        self.assertFalse(extra["ok"])
        self.assertEqual(extra["model_outputs_missing_from_golden"], ["z"])

    # ---- comparator ----------------------------------------------------------
    def test_compare_outputs_match_and_deterministic_metrics(self):
        out = {"probs": np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)}
        res = B.compare_outputs(out, out)
        self.assertEqual(res["status"], "match")
        self.assertIsNone(res["failure_class"])
        self.assertTrue(res["all_close"])
        self.assertTrue(res["structural_ok"])
        self.assertTrue(res["numeric_ok"])
        self.assertEqual(res["max_abs"], 0.0)
        item = res["outputs"]["probs"]
        self.assertTrue(item["shape_equal"])
        self.assertTrue(item["dtype_equal"])
        self.assertTrue(item["finite"])
        self.assertEqual(item["n_elements"], 4)

    def test_compare_outputs_empty_output_is_finite_and_close(self):
        out = {"boxes": np.zeros((1, 0, 3), dtype=np.int32)}
        res = B.compare_outputs(out, out)
        self.assertEqual(res["status"], "match")
        self.assertIn("boxes", res["outputs"])
        self.assertTrue(res["outputs"]["boxes"]["close"])
        self.assertTrue(res["outputs"]["boxes"]["finite"])
        self.assertIsNone(res["max_abs"])

    def test_compare_outputs_numeric_mismatch_and_reference_golden(self):
        ref = {"probs": np.zeros((1, 3), dtype=np.float32)}
        bad = {"probs": np.ones((1, 3), dtype=np.float32)}
        res = B.compare_outputs(bad, ref)
        self.assertEqual(res["status"], "mismatch")
        self.assertEqual(res["failure_class"], "golden_mismatch")
        self.assertFalse(res["numeric_ok"])
        self.assertAlmostEqual(res["max_abs"], 1.0, places=6)

        res_ref = B.compare_outputs(bad, ref, reference_golden=True,
                                    golden_source="numpy.reference")
        self.assertEqual(res_ref["status"], "reference_golden_diff")
        self.assertIsNone(res_ref["failure_class"])
        self.assertFalse(res_ref["numeric_ok"])
        self.assertTrue(res_ref["reference_golden"])
        self.assertEqual(res_ref["golden_source"], "numpy.reference")

    def test_compare_outputs_structural_mismatches(self):
        ref = {"a": np.ones((2, 2), dtype=np.float32)}
        shape = B.compare_outputs({"a": np.ones((4,), dtype=np.float32)}, ref)
        self.assertEqual(shape["status"], "structure_mismatch")
        self.assertEqual(shape["failure_class"], "golden_mismatch")
        self.assertFalse(shape["shape_match"])

        missing = B.compare_outputs({}, ref)
        self.assertEqual(missing["status"], "structure_mismatch")
        self.assertEqual(missing["missing_outputs"], ["a"])

        extra = B.compare_outputs({"a": np.ones((2, 2), dtype=np.float32),
                                   "extra": np.zeros(1)}, ref)
        self.assertEqual(extra["status"], "structure_mismatch")
        self.assertEqual(extra["extra_outputs"], ["extra"])

        nonfinite = B.compare_outputs({"a": np.array([[np.nan, 1.0], [1.0, 1.0]],
                                                     dtype=np.float32)}, ref)
        self.assertEqual(nonfinite["status"], "structure_mismatch")
        self.assertFalse(nonfinite["outputs"]["a"]["finite"])

        dtype = B.compare_outputs({"a": np.ones((2, 2), dtype=np.float64)}, ref)
        self.assertEqual(dtype["status"], "structure_mismatch")
        self.assertFalse(dtype["outputs"]["a"]["dtype_equal"])

    # ---- statistics / selection ---------------------------------------------
    def test_summarize_times_ms(self):
        s = B.summarize_times_ms([1.0, 2.0, 3.0, 4.0, 100.0])
        self.assertEqual(s["count"], 5)
        self.assertEqual(s["min"], 1.0)
        self.assertEqual(s["median"], 3.0)
        self.assertEqual(s["mean"], 22.0)
        self.assertAlmostEqual(s["p90"], 61.6, places=6)
        self.assertEqual(s["max"], 100.0)
        empty = B.summarize_times_ms([])
        self.assertEqual(empty["count"], 0)
        self.assertIsNone(empty["median"])

    def test_select_models(self):
        self.assertEqual(len(B.select_models(None)), 23)
        self.assertEqual(len(B.select_models("all")), 23)
        self.assertEqual(B.select_models("mnist, wide_deep_rec, mnist"),
                         ["mnist", "wide_deep_rec"])
        self.assertEqual(B.select_models("all, mnist"), list(E.ALL_MODELS))
        with self.assertRaises(ValueError):
            B.select_models("not-a-model")
        self.assertEqual(B.select_models("mnist", all_ids=["mnist", "other"]), ["mnist"])

    def test_missing_model_and_golden_are_recorded_not_silently_skipped(self):
        base = B.resolve_model_files("wide_deep_rec")
        missing_model = dict(base)
        missing_model["model_abs"] = os.path.join(self.tmp, "does_not_exist.onnx")
        missing_model["model_rel"] = "does_not_exist.onnx"
        missing_model["model_exists"] = False
        rec = B.benchmark_model(
            "wide_deep_rec", self.config(),
            path_resolver=lambda _mid: dict(missing_model),
            session_factory=lambda *_a: self.fail("session must not be created"))
        self.assertEqual(rec["status"], "failed")
        self.assertEqual(rec["failure_class"], "model_missing")
        self.assertIn("does_not_exist.onnx", rec["error"])

        missing_golden = dict(base)
        missing_golden["golden_abs"] = os.path.join(self.tmp, "does_not_exist.npz")
        missing_golden["golden_rel"] = "does_not_exist.npz"
        missing_golden["golden_exists"] = False
        rec = B.benchmark_model(
            "wide_deep_rec", self.config(),
            path_resolver=lambda _mid: dict(missing_golden),
            session_factory=lambda *_a: self.fail("session must not be created"))
        self.assertEqual(rec["status"], "failed")
        self.assertEqual(rec["failure_class"], "golden_missing")
        self.assertIn("does_not_exist.npz", rec["error"])

    def test_unknown_model_raises_value_error(self):
        with self.assertRaises(ValueError):
            B.benchmark_model("not_a_registered_model", self.config())

    # ---- fake-session behavior ----------------------------------------------
    def test_fake_session_benchmark_success_uses_golden_feeds(self):
        factory, sessions = fake_factory_for("wide_deep_rec")
        cfg = self.config(iterations=3, warmup=2)
        rec = B.benchmark_model("wide_deep_rec", cfg, session_factory=factory)
        self.assertEqual(rec["status"], "ok")
        self.assertIsNone(rec["failure_class"])
        self.assertEqual(len(sessions), 1)
        sess = sessions[0]
        self.assertEqual(sess.run_calls, 5)
        for feed in sess.run_feeds:
            np.testing.assert_array_equal(feed["user_features"],
                                          self.wide_golden["inputs"]["user_features"])
        timing = rec["timing"]
        self.assertTrue(timing["completed"])
        self.assertEqual(timing["warmup_iterations_requested"], 2)
        self.assertEqual(timing["warmup_iterations_completed"], 2)
        self.assertEqual(timing["timed_iterations_requested"], 3)
        self.assertEqual(timing["timed_iterations_completed"], 3)
        self.assertEqual(timing["stats"]["count"], 3)
        self.assertIsNotNone(timing["first_run_ms"])
        self.assertEqual(timing["session_create_ms"], 0.25)
        self.assertEqual(rec["session"]["providers"], [B.EXECUTION_PROVIDER])
        self.assertTrue(rec["session"]["cpu_only"])
        self.assertTrue(rec["input_mapping"]["ok"])
        self.assertTrue(rec["output_mapping"]["ok"])
        in_cmp = rec["input_mapping"]["comparisons"][0]
        self.assertEqual(in_cmp["name"], "user_features")
        self.assertTrue(in_cmp["shape_ok"])
        self.assertTrue(in_cmp["dtype_ok"])
        self.assertEqual(in_cmp["golden_shape"], [1, 48])
        out_cmp = rec["output_mapping"]["comparisons"][0]
        self.assertEqual(out_cmp["name"], "logits")
        self.assertTrue(out_cmp["shape_ok"])
        self.assertTrue(out_cmp["dtype_ok"])
        self.assertEqual(rec["golden"]["input_spec"]["user_features"]["shape"], [1, 48])
        self.assertEqual(rec["golden"]["output_spec"]["logits"]["dtype"], "float32")
        self.assertEqual(rec["accuracy"]["status"], "match")
        self.assertIsNone(rec["accuracy"]["failure_class"])
        self.assertEqual(rec["golden"]["golden_source"], "onnxruntime")
        self.assertTrue(rec["registry"]["tolerance"])

    def test_fake_session_check_mode_does_not_run_inference(self):
        factory, sessions = fake_factory_for("wide_deep_rec")
        rec = B.check_model("wide_deep_rec", self.config(), session_factory=factory)
        self.assertEqual(rec["status"], "ok")
        self.assertEqual(rec["check"], {"mode": "check", "ready": True,
                                        "inference_run": False})
        self.assertIsNone(rec["accuracy"])
        self.assertEqual(len(sessions), 1)
        self.assertEqual(sessions[0].run_calls, 0)
        self.assertEqual(rec["session"]["session_create_ms"], 0.25)

    def test_fake_session_run_error_is_run_error_and_partial_timing(self):
        factory, _sessions = fake_factory_for(
            "wide_deep_rec", run_error=RuntimeError("injected run failure"))
        rec = B.benchmark_model("wide_deep_rec", self.config(iterations=2, warmup=1),
                                session_factory=factory)
        self.assertEqual(rec["status"], "failed")
        self.assertEqual(rec["failure_class"], "run_error")
        self.assertIn("injected run failure", rec["error"])
        self.assertFalse(rec["timing"]["completed"])
        self.assertEqual(rec["timing"]["warmup_iterations_completed"], 0)
        self.assertEqual(rec["timing"]["timed_iterations_completed"], 0)

    def test_fake_session_input_name_mismatch_blocks_run(self):
        factory, sessions = fake_factory_for(
            "wide_deep_rec", input_names={"user_features": "wrong_input"})
        rec = B.benchmark_model("wide_deep_rec", self.config(), session_factory=factory)
        self.assertEqual(rec["status"], "failed")
        self.assertEqual(rec["failure_class"], "input_mismatch")
        self.assertFalse(rec["input_mapping"]["ok"])
        self.assertIn("wrong_input", rec["input_mapping"]["missing_golden_inputs"])
        self.assertIn("user_features", rec["input_mapping"]["extra_golden_inputs"])
        self.assertEqual(len(sessions), 1)
        self.assertEqual(sessions[0].run_calls, 0)

    def test_fake_session_output_name_mismatch_is_golden_mismatch(self):
        factory, sessions = fake_factory_for(
            "wide_deep_rec", output_names={"logits": "wrong_output"})
        rec = B.benchmark_model("wide_deep_rec", self.config(), session_factory=factory)
        self.assertEqual(rec["status"], "failed")
        self.assertEqual(rec["failure_class"], "golden_mismatch")
        self.assertFalse(rec["output_mapping"]["ok"])
        self.assertEqual(len(sessions), 1)
        self.assertEqual(sessions[0].run_calls, 0)

    def test_fake_session_non_cpu_provider_is_unsupported(self):
        factory, _sessions = fake_factory_for(
            "wide_deep_rec", providers=["CUDAExecutionProvider"])
        rec = B.benchmark_model("wide_deep_rec", self.config(), session_factory=factory)
        self.assertEqual(rec["status"], "failed")
        self.assertEqual(rec["failure_class"], "unsupported")
        self.assertIn("CUDAExecutionProvider", rec["error"])
        self.assertFalse(rec["session"]["cpu_only"])

    def test_fake_session_session_load_error(self):
        factory, _sessions = fake_factory_for(
            "wide_deep_rec", session_error=RuntimeError("injected session load failure"))
        rec = B.benchmark_model("wide_deep_rec", self.config(), session_factory=factory)
        self.assertEqual(rec["status"], "failed")
        self.assertEqual(rec["failure_class"], "load_error")
        self.assertIn("injected session load failure", rec["error"])

    def test_fake_session_nonquant_numeric_mismatch_fails(self):
        factory, sessions = fake_factory_for("wide_deep_rec", delta=1.0)
        rec = B.benchmark_model("wide_deep_rec", self.config(iterations=1, warmup=0),
                                session_factory=factory)
        self.assertEqual(rec["status"], "failed")
        self.assertEqual(rec["failure_class"], "golden_mismatch")
        self.assertEqual(rec["accuracy"]["status"], "mismatch")
        self.assertEqual(rec["accuracy"]["failure_class"], "golden_mismatch")
        self.assertGreater(rec["accuracy"]["max_abs"], 0.5)
        self.assertEqual(len(sessions), 1)

    def test_fake_session_quant_reference_diff_does_not_fail(self):
        factory, sessions = fake_factory_for("mobilenetv2_int8", delta=0.5)
        rec = B.benchmark_model("mobilenetv2_int8", self.config(iterations=1, warmup=0),
                                session_factory=factory)
        self.assertEqual(rec["status"], "ok")
        self.assertIsNone(rec["failure_class"])
        self.assertEqual(rec["accuracy"]["status"], "reference_golden_diff")
        self.assertIsNone(rec["accuracy"]["failure_class"])
        self.assertTrue(rec["accuracy"]["reference_golden"])
        self.assertTrue(rec["accuracy"]["golden_source"])
        self.assertGreater(rec["accuracy"]["max_abs"], 0.02)
        self.assertEqual(len(sessions), 1)

    # ---- CLI -----------------------------------------------------------------
    def _run_cli(self, *args, timeout=45):
        return subprocess.run(
            [sys.executable, os.path.join(TOOLS_DIR, "xmnpu_ort_baseline.py"), *args],
            cwd=ROOT, text=True, capture_output=True, timeout=timeout)

    def test_cli_list_models(self):
        proc = self._run_cli("--list-models")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        payload = json.loads(proc.stdout)
        self.assertEqual(payload["schema"], B.LIST_SCHEMA)
        self.assertEqual(payload["count"], 23)
        self.assertEqual(len(payload["models"]), 23)
        ids = [row["id"] for row in payload["models"]]
        self.assertEqual(ids, list(E.ALL_MODELS))
        for model_id in ("mnist", "mobilenetv2_int8", "wide_deep_rec",
                         "mlp_tabular", "embedding_lookup"):
            self.assertIn(model_id, ids)

    def test_cli_help_and_argument_errors_exit_1(self):
        proc = self._run_cli("--help")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("ONNX Runtime CPU", proc.stdout)

        proc = self._run_cli("--models", "not-a-model", "--iterations", "1")
        self.assertEqual(proc.returncode, 1, proc.stderr)
        self.assertIn("unknown model", proc.stderr)

        proc = self._run_cli("--models", "mnist", "--iterations", "0")
        self.assertEqual(proc.returncode, 1, proc.stderr)
        self.assertIn("iterations must be >= 1", proc.stderr)

        proc = self._run_cli("--models", "mnist", "--warmup", "-1")
        self.assertEqual(proc.returncode, 1, proc.stderr)
        self.assertIn("warmup must be >= 0", proc.stderr)

        proc = self._run_cli("--models", "mnist", "--threads", "0")
        self.assertEqual(proc.returncode, 1, proc.stderr)
        self.assertIn("threads must be >= 1", proc.stderr)

    def test_cli_check_and_dry_run_alias_actual_ort(self):
        for flag in ("--check", "--dry-run"):
            proc = self._run_cli(flag, "--models", "mnist")
            self.assertEqual(proc.returncode, 0, proc.stderr)
            payload = json.loads(proc.stdout)
            self.assertEqual(payload["schema"], B.CHECK_SCHEMA)
            self.assertEqual(payload["mode"], "check")
            self.assertEqual(payload["summary"]["total"], 1)
            self.assertEqual(payload["summary"]["ok"], 1)
            rec = payload["models"][0]
            self.assertEqual(rec["id"], "mnist")
            self.assertEqual(rec["status"], "ok")
            self.assertEqual(rec["check"], {"mode": "check", "ready": True,
                                            "inference_run": False})
            self.assertIsNone(rec["accuracy"])
            self.assertFalse(payload["device_access"])

    def test_cli_single_model_report_actual_ort(self):
        out = os.path.join(self.tmp, "single_report.json")
        proc = self._run_cli("--models", "mnist", "--iterations", "2",
                             "--warmup", "1", "--threads", "1",
                             "--json-out", out)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        with open(out, "r", encoding="utf-8") as fh:
            report = json.load(fh)
        self.assertEqual(report["schema"], B.SCHEMA)
        self.assertEqual(report["selected_models"], ["mnist"])
        self.assertEqual(report["summary"]["total"], 1)
        self.assertEqual(report["summary"]["ok"], 1)
        self.assertEqual(report["summary"]["failed"], 0)
        self.assertEqual(report["summary"]["failure_classes"], {})
        self.assertEqual(report["summary"]["exit_code"], 0)
        self.assertFalse(report["device_access"])
        self.assertFalse(report["network_access"])
        rec = report["models"][0]
        self.assertEqual(rec["id"], "mnist")
        self.assertEqual(rec["status"], "ok")
        timing = rec["timing"]
        self.assertTrue(timing["completed"])
        self.assertEqual(timing["warmup_iterations_completed"], 1)
        self.assertEqual(timing["timed_iterations_completed"], 2)
        self.assertEqual(timing["stats"]["count"], 2)
        self.assertEqual(timing["unit"], "ms")
        self.assertEqual(report["config"]["threads"], 1)
        self.assertEqual(report["config"]["intra_op_num_threads"], 1)
        self.assertEqual(report["config"]["inter_op_num_threads"], 1)
        self.assertEqual(report["ort"]["version"], "1.32.0")
        self.assertEqual(report["ort"]["execution_provider"], "CPUExecutionProvider")
        self.assertEqual(report["ort"]["providers_used"], ["CPUExecutionProvider"])
        self.assertIn("p4_bench", " ".join(report["limits"]))
        self.assertTrue(report["host"]["cpu_model"])

    def test_cli_full_registry_actual_ort(self):
        out = os.path.join(self.tmp, "all_23_report.json")
        proc = self._run_cli("--models", "all", "--iterations", "1",
                             "--warmup", "0", "--threads", "1",
                             "--json-out", out, timeout=50)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        with open(out, "r", encoding="utf-8") as fh:
            report = json.load(fh)
        self.assertEqual(report["selected_models"], list(E.ALL_MODELS))
        self.assertEqual(len(report["models"]), 23)
        self.assertEqual(report["summary"]["total"], 23)
        self.assertEqual(report["summary"]["failed"], 0, [
            (r["id"], r["failure_class"], r["error"]) for r in report["models"]])
        self.assertEqual(report["summary"]["ok"], 23)
        self.assertEqual(report["summary"]["failure_classes"], {})
        self.assertEqual(report["summary"]["exit_code"], 0)
        self.assertEqual([r["id"] for r in report["models"]], list(E.ALL_MODELS))
        for rec in report["models"]:
            self.assertEqual(rec["status"], "ok", rec["id"])
            self.assertIsNone(rec["failure_class"], rec["id"])
            self.assertEqual(rec["timing"]["stats"]["count"], 1, rec["id"])
            self.assertEqual(rec["timing"]["warmup_iterations_completed"], 0, rec["id"])
            self.assertTrue(rec["session"]["cpu_only"], rec["id"])
            self.assertTrue(rec["accuracy"]["finite"], rec["id"])
            self.assertTrue(rec["accuracy"]["shape_match"], rec["id"])
        self.assertLessEqual(set(report["summary"]["reference_golden_diff_models"]),
                             {"mobilenetv2_int8", "shufflenetv2_int8"})


if __name__ == "__main__":
    unittest.main(verbosity=2)
