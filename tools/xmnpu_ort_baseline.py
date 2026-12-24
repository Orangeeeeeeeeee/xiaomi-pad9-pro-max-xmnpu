#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""xmnpu_ort_baseline.py - ONNX Runtime CPU performance baseline (host only).

Scope (task-15 / P4 acceptance):
  * Benchmark every registered model in tools/xmnpu_e2e_model.py (ALL_MODELS, 23)
    with ONNX Runtime CPUExecutionProvider on fixed golden inputs.
  * This is a *host CPU f32* reference baseline.  It is NOT an NPU/device
    measurement and must not be compared directly with models/reports/p4_bench.json
    (device p4_bench uses f16-compiled xmnpu plans and a different execution path).
  * No adb/su/device access and no network access.

Exit codes:
  0  every selected model ran successfully
  2  partial failure (report still contains every selected model)
  1  invalid arguments / fatal error (e.g. cannot write report)

Timing scope:
  session_create_ms: only InferenceSession construction (ORT graph load/opt).
  first_run_ms/warmup_ms/runs_ms: only InferenceSession.run() calls.
  Model/golden loading, numpy input construction, output comparison and JSON
  writing are outside the timed regions.  gc.collect() is called before
  measurement.  Defaults: intra=inter=1 thread, warmup=2, timed iterations=5.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import platform
import re
import socket
import statistics
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

TOOLS_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(TOOLS_DIR)
for _p in (TOOLS_DIR, ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np
import onnxruntime as ort

import xmnpu_e2e_model as E
import xmnpu_model_lib as ML

try:  # optional; needed only for host memory reporting
    import psutil  # type: ignore
except Exception:  # pragma: no cover - psutil is present in the repo venv
    psutil = None

SCHEMA = "xmnpu.ort_cpu_baseline.v1"
LIST_SCHEMA = "xmnpu.ort_cpu_baseline.list.v1"
CHECK_SCHEMA = "xmnpu.ort_cpu_baseline.check.v1"
TOOL_REL = "tools/xmnpu_ort_baseline.py"
DEFAULT_JSON_OUT = os.path.join(ROOT, "models", "reports", "ort_cpu_baseline.json")
DEFAULT_ITERATIONS = 5
DEFAULT_WARMUP = 2
DEFAULT_THREADS = 1
DEFAULT_ATOL = 0.02
DEFAULT_RTOL = 0.02
GRAPH_OPT_LEVEL = "ORT_ENABLE_ALL"
EXECUTION_PROVIDER = "CPUExecutionProvider"

TIMING_SCOPE = (
    "session_create_ms measures only InferenceSession construction; first_run_ms/"
    "warmup_ms/runs_ms measure only InferenceSession.run(). Golden/model loading, "
    "numpy input construction, output comparison and JSON writing are excluded. "
    "gc.collect() runs before timed regions."
)

LIMITS = [
    "Host ONNX Runtime CPU (CPUExecutionProvider) baseline only; no adb/su/device or network access.",
    "CPU f32 prepared ONNX/golden inputs vs device p4_bench f16 compiled plans: precision, IO layout, graph transformations and runtime are different; do NOT compute acceleration ratios between them.",
    "Session creation is inlet/graph-optimization heavy (ORT_ENABLE_ALL) and measured separately from InferenceSession.run; do not treat session_create_ms as model inference latency.",
    "Timing excludes model/golden loading, input construction, correctness checks and JSON writing; it uses fixed golden inputs, not randomized inputs.",
    "Latency depends on CPU model/load, ORT build and thread count; default intra=inter=1 is used for reproducible ordering, not maximum CPU throughput.",
    "Golden comparison is diagnostic only (atol=rtol=0.02). Quantized models use ReferenceEvaluator reference goldens; ORT CPU numerical differences are recorded as reference_golden_diff and are not failures/exit codes.",
    "Device baseline lives in models/reports/p4_bench.json / notes/xmnpu-p4-bench.md; this report is a separate CPU-only reference and does not replace it.",
]

FAILURE_CLASSES = (
    "model_missing",
    "golden_missing",
    "golden_load_error",
    "load_error",
    "input_mismatch",
    "run_error",
    "unsupported",
    "golden_mismatch",
    "unexpected_error",
)

_E2E_CODE_MAP = {
    "E_MODEL_MISSING": "model_missing",
    "E_GOLDEN_MISSING": "golden_missing",
    "E_GOLDEN_LOAD": "golden_load_error",
    "E_GOLDEN_ID_MISMATCH": "golden_mismatch",
    "E_GOLDEN_MODEL_MISMATCH": "golden_mismatch",
    "E_GOLDEN_SPEC_MISMATCH": "golden_mismatch",
    "E_CASE_FILES_MISSING": "model_missing",
}

_ORT_DTYPE_MAP = {
    "tensor(float)": "float32",
    "tensor(float16)": "float16",
    "tensor(double)": "float64",
    "tensor(int8)": "int8",
    "tensor(uint8)": "uint8",
    "tensor(int16)": "int16",
    "tensor(uint16)": "uint16",
    "tensor(int32)": "int32",
    "tensor(uint32)": "uint32",
    "tensor(int64)": "int64",
    "tensor(uint64)": "uint64",
    "tensor(bool)": "bool",
    "tensor(string)": "string",
}


class BaselineError(Exception):
    """Fatal tool error (not a per-model run failure)."""


class _Parser(argparse.ArgumentParser):
    """ArgumentParser with the unified CLI exit code: parameter errors -> 1."""

    def error(self, message: str) -> None:  # type: ignore[override]
        self.print_usage(sys.stderr)
        self.exit(1, "%s: error: %s\n" % (self.prog, message))


def _now_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _rel(path: str) -> str:
    try:
        rel = os.path.relpath(os.path.abspath(path), ROOT)
        if not rel.startswith(".." + os.sep) and rel != "..":
            return rel.replace(os.sep, "/")
    except Exception:
        pass
    return os.path.abspath(path)


def _ms(ns: int) -> float:
    return float(ns) / 1e6


def _round_ms(value: Any) -> Optional[float]:
    if value is None:
        return None
    try:
        return round(float(value), 6)
    except Exception:
        return None


def _file_info(path: str) -> Dict[str, Any]:
    exists = os.path.isfile(path)
    out: Dict[str, Any] = {"path": _rel(path), "exists": bool(exists),
                           "sha256": None, "bytes": None}
    if exists:
        try:
            out["sha256"] = ML.sha256_file(path)
            out["bytes"] = int(os.path.getsize(path))
        except Exception as exc:  # pragma: no cover - defensive
            out["read_error"] = "%s: %s" % (type(exc).__name__, exc)
    return out


def _array_specs(arrays: Mapping[str, Any]) -> Dict[str, Dict[str, Any]]:
    """JSON-safe {name: {shape, dtype}} for golden input/output tensors."""
    out: Dict[str, Dict[str, Any]] = {}
    for name, value in arrays.items():
        arr = np.asarray(value)
        out[str(name)] = {
            "shape": [int(x) for x in arr.shape],
            "dtype": str(arr.dtype),
        }
    return out


def _shape_compatible(model_shape: Sequence[Any], golden_shape: Sequence[int]) -> bool:
    """Compare static dims only; non-int ORT dims (symbolic) are not mismatches."""
    if model_shape is None or len(model_shape) != len(golden_shape):
        return False
    for dim, gdim in zip(model_shape, golden_shape):
        if isinstance(dim, int) and not isinstance(dim, bool) and dim != int(gdim):
            return False
    return True


def _norm_shape(shape: Any) -> List[Any]:
    if shape is None:
        return []
    try:
        vals = list(shape)
    except TypeError:
        return []
    out: List[Any] = []
    for d in vals:
        if isinstance(d, (int, np.integer)) and not isinstance(d, bool):
            out.append(int(d))
        elif d is None:
            out.append(None)
        else:
            out.append(str(d))
    return out


def _dtype_from_ort_type(ort_type: Any) -> Optional[str]:
    return _ORT_DTYPE_MAP.get(str(ort_type or ""))


def _norm_io_item(item: Any) -> Dict[str, Any]:
    """Normalize an ORT input/output description or dict to JSON-safe metadata."""
    if isinstance(item, Mapping):
        name = item.get("name")
        shape = item.get("shape")
        typ = item.get("type", item.get("ort_type"))
        dtype = item.get("dtype") or _dtype_from_ort_type(typ)
    else:
        name = getattr(item, "name", None)
        shape = getattr(item, "shape", None)
        typ = getattr(item, "type", None)
        dtype = _dtype_from_ort_type(typ)
    if name is None:
        raise ValueError("ORT input/output metadata has no name: %r" % (item,))
    return {"name": str(name), "shape": _norm_shape(shape),
            "ort_type": str(typ) if typ is not None else None,
            "dtype": str(dtype) if dtype is not None else None}


def _session_io(session: Any, kind: str) -> List[Dict[str, Any]]:
    fn = getattr(session, "get_inputs" if kind == "inputs" else "get_outputs")
    items = fn()
    return [_norm_io_item(x) for x in list(items or [])]


def select_models(spec: Optional[str], all_ids: Optional[Sequence[str]] = None) -> List[str]:
    """Resolve --models tokens: all (default) or comma/space separated ids."""
    ids = list(all_ids if all_ids is not None else E.ALL_MODELS)
    valid = set(ids)
    if spec is None:
        return ids
    text = str(spec).strip()
    if not text or text.lower() == "all":
        return ids
    tokens = [t for t in re.split(r"[,\s]+", text) if t]
    if any(t.lower() == "all" for t in tokens):
        return ids
    unknown = [t for t in tokens if t not in valid]
    if unknown:
        raise ValueError("unknown model(s): %s; valid models: %s" % (
            ", ".join(unknown), ", ".join(ids)))
    out: List[str] = []
    for t in tokens:
        if t not in out:
            out.append(t)
    return out


def resolve_model_files(model_id: str) -> Dict[str, Any]:
    """Resolve prepared ONNX + preferred golden from the e2e registry (read-only)."""
    if model_id not in E.ALL_MODELS:
        raise ValueError("unknown registered model %r" % (model_id,))
    spec = E.get_model_spec(model_id) or {}
    model_abs = os.path.join(ML.MODELS_DIR, str(spec.get("model_rel") or (
        "prepared/" + model_id + ".onnx")))
    ref = os.path.join(ML.GOLDEN_DIR, model_id + ".ref.npz")
    alias = os.path.join(ML.GOLDEN_DIR, model_id + ".npz")
    # Same preference as E.default_case: reference golden (quant) first, then alias.
    golden_abs = ref if os.path.isfile(ref) else alias
    return {
        "model_abs": model_abs,
        "golden_abs": golden_abs,
        "model_rel": _rel(model_abs),
        "golden_rel": _rel(golden_abs),
        "model_exists": os.path.isfile(model_abs),
        "golden_exists": os.path.isfile(golden_abs),
        "golden_ref_candidate": _rel(ref),
        "golden_alias_candidate": _rel(alias),
        "spec": spec,
    }


def parse_golden_inputs(source: Any) -> Dict[str, np.ndarray]:
    """Parse golden inputs from an npz path / mapping, resolving the 'in::' prefix.

    Only keys starting with 'in::' are inputs.  'out::' and '__meta__' are ignored.
    Raises ValueError when no input keys exist (missing inputs must not be silent).
    """
    inputs: Dict[str, np.ndarray] = {}
    if isinstance(source, (str, os.PathLike)):
        path = os.fspath(source)
        try:
            with np.load(path, allow_pickle=False) as z:
                for key in z.files:
                    if key.startswith("in::"):
                        inputs[key[4:]] = np.array(z[key])
        except (OSError, ValueError) as exc:
            raise ValueError("cannot load golden npz %r: %s: %s" % (
                path, type(exc).__name__, exc)) from exc
    elif hasattr(source, "files"):  # npz file handle
        for key in list(source.files):
            if key.startswith("in::"):
                inputs[key[4:]] = np.array(source[key])
    elif isinstance(source, Mapping):
        for key, val in source.items():
            if str(key).startswith("in::"):
                inputs[str(key)[4:]] = np.asarray(val)
    else:
        raise ValueError("unsupported golden input source type: %r" % (type(source).__name__,))
    if not inputs:
        raise ValueError("golden contains no 'in::' input tensors")
    return inputs


def build_feeds(golden_inputs: Mapping[str, np.ndarray],
                session_inputs: Sequence[Any]) -> Tuple[Optional[Dict[str, np.ndarray]], Dict[str, Any]]:
    """Map golden inputs to ORT model inputs by name (never random inputs)."""
    meta = [_norm_io_item(x) for x in session_inputs]
    names = [m["name"] for m in meta]
    missing = [n for n in names if n not in golden_inputs]
    extra = sorted(str(k) for k in golden_inputs.keys() if str(k) not in names)
    shape_mismatches: List[Dict[str, Any]] = []
    dtype_mismatches: List[Dict[str, Any]] = []
    for m in meta:
        name = m["name"]
        if name not in golden_inputs:
            continue
        arr = np.asarray(golden_inputs[name])
        if m.get("shape") is not None:
            want = m["shape"]
            if len(want) != arr.ndim:
                shape_mismatches.append({
                    "name": name, "model_shape": want,
                    "golden_shape": [int(x) for x in arr.shape],
                    "reason": "rank_mismatch"})
            else:
                bad = []
                for axis, dim in enumerate(want):
                    if isinstance(dim, int) and not isinstance(dim, bool) and dim != int(arr.shape[axis]):
                        bad.append({"axis": axis, "model_dim": dim,
                                    "golden_dim": int(arr.shape[axis])})
                if bad:
                    shape_mismatches.append({
                        "name": name, "model_shape": want,
                        "golden_shape": [int(x) for x in arr.shape],
                        "reason": "dim_mismatch", "dims": bad})
        expected_dtype = m.get("dtype")
        if expected_dtype and str(arr.dtype) != str(expected_dtype):
            dtype_mismatches.append({
                "name": name, "model_dtype": str(expected_dtype),
                "golden_dtype": str(arr.dtype)})
    ok = not missing and not extra and not shape_mismatches and not dtype_mismatches
    shape_bad = {x["name"] for x in shape_mismatches}
    dtype_bad = {x["name"] for x in dtype_mismatches}
    comparisons: List[Dict[str, Any]] = []
    for m in meta:
        name = m["name"]
        arr = golden_inputs.get(name)  # type: ignore[arg-type]
        if arr is None:
            golden_shape = None
            golden_dtype = None
        else:
            ga = np.asarray(arr)
            golden_shape = [int(x) for x in ga.shape]
            golden_dtype = str(ga.dtype)
        comparisons.append({
            "name": name,
            "model_shape": m["shape"],
            "model_dtype": m.get("dtype"),
            "golden_present": arr is not None,
            "golden_shape": golden_shape,
            "golden_dtype": golden_dtype,
            "shape_ok": bool(arr is not None and name not in shape_bad),
            "dtype_ok": bool(arr is not None and name not in dtype_bad),
        })
    report = {
        "ok": bool(ok),
        "model_input_names": names,
        "golden_input_names": [str(k) for k in golden_inputs.keys()],
        "missing_golden_inputs": missing,
        "extra_golden_inputs": extra,
        "shape_mismatches": shape_mismatches,
        "dtype_mismatches": dtype_mismatches,
        "comparisons": comparisons,
        "feed_order": names if ok else [],
    }
    feeds: Optional[Dict[str, np.ndarray]] = None
    if ok:
        feeds = {n: np.asarray(golden_inputs[n]) for n in names}
    return feeds, report


def check_output_names(ort_output_names: Sequence[str],
                       golden_outputs: Mapping[str, np.ndarray]) -> Dict[str, Any]:
    names = [str(n) for n in ort_output_names]
    golden = [str(n) for n in golden_outputs.keys()]
    missing_in_golden = [n for n in names if n not in golden_outputs]
    missing_in_model = [n for n in golden if n not in names]
    return {
        "ok": not missing_in_golden and not missing_in_model,
        "ort_output_names": names,
        "golden_output_names": golden,
        "model_outputs_missing_from_golden": missing_in_golden,
        "golden_outputs_missing_from_model": missing_in_model,
    }


def output_comparisons(session_outputs: Sequence[Any],
                       golden_outputs: Mapping[str, np.ndarray]) -> List[Dict[str, Any]]:
    """Per-output model-vs-golden dtype/shape comparison metadata."""
    comparisons: List[Dict[str, Any]] = []
    for raw in session_outputs:
        m = _norm_io_item(raw)
        name = m["name"]
        arr = golden_outputs.get(name)  # type: ignore[arg-type]
        if arr is None:
            comparisons.append({
                "name": name,
                "model_shape": m["shape"],
                "model_dtype": m.get("dtype"),
                "golden_present": False,
                "golden_shape": None,
                "golden_dtype": None,
                "shape_ok": False,
                "dtype_ok": False,
            })
            continue
        ga = np.asarray(arr)
        golden_shape = [int(x) for x in ga.shape]
        expected_dtype = m.get("dtype")
        comparisons.append({
            "name": name,
            "model_shape": m["shape"],
            "model_dtype": expected_dtype,
            "golden_present": True,
            "golden_shape": golden_shape,
            "golden_dtype": str(ga.dtype),
            "shape_ok": bool(_shape_compatible(m["shape"], ga.shape)),
            "dtype_ok": bool(expected_dtype is None or str(ga.dtype) == str(expected_dtype)),
        })
    return comparisons


def _percentile(sorted_vals: Sequence[float], q: float) -> Optional[float]:
    n = len(sorted_vals)
    if n == 0:
        return None
    if n == 1:
        return float(sorted_vals[0])
    pos = (n - 1) * (float(q) / 100.0)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(sorted_vals[lo])
    frac = pos - lo
    return float(sorted_vals[lo]) * (1.0 - frac) + float(sorted_vals[hi]) * frac


def summarize_times_ms(values: Iterable[float]) -> Dict[str, Any]:
    """min/median/mean/p90/max of latency samples (ms); deterministic p90 linear."""
    vals = [float(v) for v in values]
    if not vals:
        return {"count": 0, "min": None, "median": None, "mean": None,
                "p90": None, "max": None}
    ordered = sorted(vals)
    return {
        "count": len(vals),
        "min": min(ordered),
        "median": statistics.median(ordered),
        "mean": sum(ordered) / len(ordered),
        "p90": _percentile(ordered, 90.0),
        "max": max(ordered),
    }


def _finite_array(arr: np.ndarray) -> bool:
    if arr.size == 0:
        return True
    if arr.dtype.kind in "fc":
        return bool(np.isfinite(arr).all())
    return True


def compare_outputs(ort_outputs: Mapping[str, Any],
                    golden_outputs: Mapping[str, Any], *,
                    atol: float = DEFAULT_ATOL,
                    rtol: float = DEFAULT_RTOL,
                    reference_golden: bool = False,
                    golden_source: Optional[str] = None) -> Dict[str, Any]:
    """Diagnostic comparison of ORT outputs vs golden outputs by output name.

    Numeric mismatches on reference goldens (quantized models) are marked
    'reference_golden_diff' and do NOT carry a failure_class.  Structural issues
    (missing/extra output, shape/dtype mismatch, non-finite) always fail.
    """
    if not isinstance(ort_outputs, Mapping):
        raise TypeError("ort_outputs must be a mapping name -> numpy array")
    if not isinstance(golden_outputs, Mapping):
        raise TypeError("golden_outputs must be a mapping name -> numpy array")
    golden_names = [str(k) for k in golden_outputs.keys()]
    ort_names = [str(k) for k in ort_outputs.keys()]
    missing = [n for n in golden_names if n not in ort_outputs]
    extra = sorted(n for n in ort_names if n not in golden_outputs)
    outputs: Dict[str, Dict[str, Any]] = {}
    structural_ok = True
    numeric_ok = True
    max_abs_all: Optional[float] = None
    for name in golden_names:
        if name not in ort_outputs:
            structural_ok = False
            numeric_ok = False
            continue
        a = np.asarray(ort_outputs[name])
        r = np.asarray(golden_outputs[name])
        shape_equal = tuple(a.shape) == tuple(r.shape)
        dtype_equal = a.dtype == r.dtype
        ort_finite = _finite_array(a)
        golden_finite = _finite_array(r)
        finite = bool(ort_finite and golden_finite)
        item: Dict[str, Any] = {
            "present": True,
            "shape": [int(x) for x in a.shape],
            "golden_shape": [int(x) for x in r.shape],
            "shape_equal": bool(shape_equal),
            "dtype": str(a.dtype),
            "golden_dtype": str(r.dtype),
            "dtype_equal": bool(dtype_equal),
            "ort_finite": bool(ort_finite),
            "golden_finite": bool(golden_finite),
            "finite": finite,
            "n_elements": int(a.size),
            "max_abs": None,
            "mean_abs": None,
            "max_rel": None,
            "close": False,
        }
        if shape_equal:
            if a.size and finite:
                try:
                    af = a.astype(np.float64)
                    rf = r.astype(np.float64)
                    diff = np.abs(af - rf)
                    item["max_abs"] = float(np.max(diff))
                    item["mean_abs"] = float(np.mean(diff))
                    with np.errstate(divide="ignore", invalid="ignore"):
                        denom = np.abs(rf)
                        rel = np.where(denom > 0, diff / denom, diff)
                    item["max_rel"] = float(np.max(rel))
                except Exception as exc:  # pragma: no cover - non-numeric outputs
                    item["compare_error"] = "%s: %s" % (type(exc).__name__, exc)
                    finite = False
            try:
                close = bool(np.allclose(a, r, atol=atol, rtol=rtol, equal_nan=False))
            except Exception:
                close = False
            if not finite:
                close = False
            item["close"] = close
            if item["max_abs"] is not None:
                max_abs_all = item["max_abs"] if max_abs_all is None else max(max_abs_all, item["max_abs"])
        else:
            structural_ok = False
        if not shape_equal or not dtype_equal or not finite:
            structural_ok = False
        if not item["close"]:
            numeric_ok = False
        outputs[name] = item
    structural_ok = structural_ok and not missing and not extra
    if structural_ok and numeric_ok:
        status = "match"
        failure_class = None
        failure_message = None
    elif not structural_ok:
        status = "structure_mismatch"
        failure_class = "golden_mismatch"
        failure_message = (
            "golden structure mismatch: missing=%r extra=%r shape/dtype/finite mismatch"
            % (missing, extra))
    elif reference_golden:
        status = "reference_golden_diff"
        failure_class = None
        failure_message = None
    else:
        status = "mismatch"
        failure_class = "golden_mismatch"
        failure_message = (
            "golden numeric mismatch under atol=%g rtol=%g (max_abs=%r)"
            % (float(atol), float(rtol), max_abs_all))
    return {
        "diagnostic_only": True,
        "reference_golden": bool(reference_golden),
        "golden_source": golden_source,
        "atol": float(atol),
        "rtol": float(rtol),
        "status": status,
        "failure_class": failure_class,
        "failure_message": failure_message,
        "structural_ok": bool(structural_ok),
        "numeric_ok": bool(numeric_ok),
        "all_close": bool(structural_ok and numeric_ok),
        "finite": all(o.get("finite", False) for o in outputs.values()),
        "shape_match": all(o.get("shape_equal", False) for o in outputs.values()) and not missing,
        "dtype_match": all(o.get("dtype_equal", False) for o in outputs.values()) and not missing,
        "max_abs": max_abs_all,
        "outputs": outputs,
        "missing_outputs": missing,
        "extra_outputs": extra,
    }


def classify_failure(exc: BaseException, phase: str = "load") -> str:
    """Map an exception to a stable per-model failure_class."""
    text = ("%s: %s" % (type(exc).__name__, exc)).lower()
    if ("not implemented" in text or "no op registered" in text
            or "could not find an implementation" in text
            or "unsupported" in text or "not supported" in text):
        return "unsupported"
    if phase in ("golden", "golden_load"):
        return "golden_load_error"
    if phase in ("load", "session", "model_load"):
        return "load_error"
    if phase == "run":
        return "run_error"
    return "unexpected_error"


def e2e_failure_class(code: Any) -> str:
    return _E2E_CODE_MAP.get(str(code or ""), "load_error")


def host_info() -> Dict[str, Any]:
    cpu_model = ""
    try:
        with open("/proc/cpuinfo", "r", encoding="utf-8") as fh:
            for line in fh:
                low = line.lower()
                if low.startswith("model name") or low.startswith("hardware"):
                    if ":" in line:
                        cpu_model = line.split(":", 1)[1].strip()
                        break
    except OSError:
        pass
    if not cpu_model:
        cpu_model = platform.processor() or platform.machine()
    mem_total = mem_avail = None
    if psutil is not None:
        try:
            vm = psutil.virtual_memory()
            mem_total = int(vm.total)
            mem_avail = int(vm.available)
        except Exception:
            pass
    affinity = None
    try:
        affinity = len(os.sched_getaffinity(0))
    except Exception:
        pass
    return {
        "hostname": socket.gethostname(),
        "platform": platform.platform(),
        "system": platform.system(),
        "machine": platform.machine(),
        "python": platform.python_version(),
        "cpu_model": cpu_model,
        "nproc": os.cpu_count(),
        "cpu_affinity_count": affinity,
        "memory_total_bytes": mem_total,
        "memory_available_bytes": mem_avail,
        "psutil_version": getattr(psutil, "__version__", None),
    }


def ort_info() -> Dict[str, Any]:
    build_info = None
    try:
        if hasattr(ort, "get_build_info"):
            build_info = ort.get_build_info()
    except Exception:
        build_info = None
    providers = []
    try:
        providers = list(ort.get_available_providers())
    except Exception:
        pass
    return {
        "version": getattr(ort, "__version__", None),
        "build_info": build_info,
        "available_providers": providers,
        "execution_provider": EXECUTION_PROVIDER,
        "providers_used": [EXECUTION_PROVIDER],
        "graph_optimization_level": GRAPH_OPT_LEVEL,
    }


def make_config(*, iterations: int = DEFAULT_ITERATIONS,
                warmup: int = DEFAULT_WARMUP,
                threads: int = DEFAULT_THREADS,
                selected_models: Optional[Sequence[str]] = None,
                models_requested: Optional[str] = None) -> Dict[str, Any]:
    if int(iterations) < 1:
        raise ValueError("iterations must be >= 1")
    if int(warmup) < 0:
        raise ValueError("warmup must be >= 0")
    if int(threads) < 1:
        raise ValueError("threads must be >= 1")
    n = int(threads)
    return {
        "models_requested": models_requested if models_requested is not None else "all",
        "selected_models": list(selected_models or []),
        "model_count": len(list(selected_models or [])),
        "iterations": int(iterations),
        "timed_iterations": int(iterations),
        "warmup": int(warmup),
        "warmup_iterations": int(warmup),
        "threads": n,
        "intra_op_num_threads": n,
        "inter_op_num_threads": n,
        "execution_provider": EXECUTION_PROVIDER,
        "graph_optimization_level": GRAPH_OPT_LEVEL,
        "timing_scope": TIMING_SCOPE,
        "golden_inputs": "fixed golden inputs from preferred golden (read-only); no random inputs",
        "correctness_policy": "diagnostic only; atol=rtol=0.02; reference-golden quant diffs are not failures",
    }


def create_ort_session(model_path: str, config: Mapping[str, Any]) -> Tuple[Any, float]:
    """Create a CPU-only ORT session and time only session construction (ms)."""
    so = ort.SessionOptions()
    so.intra_op_num_threads = int(config.get("intra_op_num_threads", DEFAULT_THREADS))
    so.inter_op_num_threads = int(config.get("inter_op_num_threads", DEFAULT_THREADS))
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    t0 = time.perf_counter_ns()
    session = ort.InferenceSession(model_path, sess_options=so,
                                   providers=[EXECUTION_PROVIDER])
    elapsed_ms = _ms(time.perf_counter_ns() - t0)
    return session, elapsed_ms


def _registry_basics(spec: Mapping[str, Any]) -> Dict[str, Any]:
    tol = spec.get("tolerance") or {}
    return {
        "source": "tools/xmnpu_e2e_model.py:ALL_MODELS/MODEL_SPECS",
        "suite": spec.get("suite"),
        "category": spec.get("category"),
        "precision_route": spec.get("precision_route"),
        "quantized": bool(spec.get("quantized", False)),
        "golden_input_rule": spec.get("golden_input_rule"),
        "tolerance": {k: tol.get(k) for k in (
            "precision", "gate", "atol", "rtol", "basis", "declared",
            "provisional", "quantized", "source") if k in tol},
        "declared_inputs": list(spec.get("inputs") or []),
        "declared_outputs": list(spec.get("outputs") or []),
    }


def _new_record(model_id: str, spec: Mapping[str, Any]) -> Dict[str, Any]:
    return {
        "id": model_id,
        "suite": spec.get("suite"),
        "category": spec.get("category"),
        "status": None,
        "failure_class": None,
        "error": None,
        "registry": _registry_basics(spec),
        "files": None,
        "golden": None,
        "session": None,
        "input_mapping": None,
        "output_mapping": None,
        "diagnostic_comparison": None,
        "timing": None,
        "accuracy": None,
    }


def _fail(rec: Dict[str, Any], failure_class: str, message: Any) -> Tuple[Dict[str, Any], None]:
    rec["status"] = "failed"
    rec["failure_class"] = failure_class
    rec["error"] = str(message)
    return rec, None


def _input_mismatch_message(report: Mapping[str, Any]) -> str:
    parts = []
    if report.get("missing_golden_inputs"):
        parts.append("missing golden inputs %r" % (report["missing_golden_inputs"],))
    if report.get("extra_golden_inputs"):
        parts.append("extra golden inputs %r" % (report["extra_golden_inputs"],))
    if report.get("shape_mismatches"):
        parts.append("shape mismatches %r" % (report["shape_mismatches"],))
    if report.get("dtype_mismatches"):
        parts.append("dtype mismatches %r" % (report["dtype_mismatches"],))
    return "; ".join(parts) or "input mapping mismatch"


def _prepare_model(model_id: str, config: Mapping[str, Any], *,
                   path_resolver: Optional[Callable[[str], Dict[str, Any]]] = None,
                   session_factory: Optional[Callable[[str, Mapping[str, Any]], Tuple[Any, float]]] = None
                   ) -> Tuple[Dict[str, Any], Optional[Dict[str, Any]]]:
    spec = E.get_model_spec(model_id)
    if spec is None:
        raise ValueError("unknown registered model %r" % (model_id,))
    rec = _new_record(model_id, spec)
    try:
        files = (path_resolver or resolve_model_files)(model_id)
    except Exception as exc:
        return _fail(rec, "model_missing",
                     "cannot resolve model files: %s: %s" % (type(exc).__name__, exc))
    rec["files"] = {
        "model": _file_info(files.get("model_abs", "")),
        "golden": _file_info(files.get("golden_abs", "")),
    }
    if not files.get("model_exists"):
        return _fail(rec, "model_missing",
                     "prepared model not found: %s" % (files.get("model_rel") or files.get("model_abs")))
    if not files.get("golden_exists"):
        return _fail(rec, "golden_missing",
                     "golden not found: %s" % (files.get("golden_rel") or files.get("golden_abs")))
    # Load golden through the shared registry-aware checker (validates ids/spec).
    try:
        case = E.Case(id=model_id, model_path=files["model_abs"],
                      golden_path=files["golden_abs"], spec=spec)
        golden, ginfo = E.load_golden_checked(case)
    except E.ModelE2EError as exc:
        code = getattr(exc, "code", None)
        msg = "%s: %s" % (code or "E_MODEL_E2E", getattr(exc, "message", str(exc)))
        return _fail(rec, e2e_failure_class(code), msg)
    except Exception as exc:
        return _fail(rec, classify_failure(exc, "golden"),
                     "%s: %s" % (type(exc).__name__, exc))
    rec["golden"] = {
        "path": files.get("golden_rel"),
        "sha256": ginfo.get("sha256"),
        "bytes": os.path.getsize(files["golden_abs"]),
        "golden_source": ginfo.get("golden_source", "onnxruntime"),
        "meta": ginfo.get("meta") or {},
        "input_names": list(golden["inputs"].keys()),
        "output_names": list(golden["outputs"].keys()),
        "input_spec": _array_specs(golden["inputs"]),
        "output_spec": _array_specs(golden["outputs"]),
        "input_key_prefix": "in::",
        "sha_match": ginfo.get("sha_match"),
        "checked_by": "tools/xmnpu_e2e_model.py:load_golden_checked",
    }
    # Registry-derived f32 tolerance; CPU-vs-reference-golden numeric mismatches
    # still use the task's diagnostic 0.02 band.
    diag_atol, diag_rtol = DEFAULT_ATOL, DEFAULT_RTOL
    note = "diagnostic comparison uses fixed atol=rtol=0.02 (not a gate)"
    try:
        pol = E.make_tolerance_policy("f32", model_id=model_id)
        rec["registry"]["f32_tolerance_policy"] = {
            k: pol.get(k) for k in ("precision", "basis", "gate", "atol",
                                    "rtol", "strict_ulp", "provisional")
        }
        if str(pol.get("precision", "")).lower() != "exact":
            diag_atol = float(pol.get("atol", DEFAULT_ATOL))
            diag_rtol = float(pol.get("rtol", DEFAULT_RTOL))
            note = "diagnostic comparison atol/rtol read from registry f32 tolerance policy"
        else:
            note = ("registry f32 policy is bitwise_exact; CPU-vs-reference-golden "
                    "diagnostic uses atol=rtol=0.02 and is not a failure")
    except Exception as exc:  # defensive: policy lookup must not abort benchmark
        rec["registry"]["f32_tolerance_policy"] = {
            "error": "%s: %s" % (type(exc).__name__, exc)}
    rec["diagnostic_comparison"] = {
        "atol": diag_atol,
        "rtol": diag_rtol,
        "diagnostic_only": True,
        "note": note,
    }
    # Session creation (timed only around InferenceSession construction).
    gc.collect()
    try:
        session, create_ms = (session_factory or create_ort_session)(files["model_abs"], config)
    except Exception as exc:
        return _fail(rec, classify_failure(exc, "load"),
                     "%s: %s" % (type(exc).__name__, exc))
    try:
        providers = [str(p) for p in list(session.get_providers())]
    except Exception as exc:
        return _fail(rec, classify_failure(exc, "load"),
                     "cannot read session providers: %s: %s" % (type(exc).__name__, exc))
    rec["session"] = {
        "session_create_ms": _round_ms(create_ms),
        "providers": providers,
        "requested_providers": [EXECUTION_PROVIDER],
        "cpu_only": providers == [EXECUTION_PROVIDER],
        "inputs": None,
        "outputs": None,
    }
    if providers != [EXECUTION_PROVIDER]:
        return _fail(rec, "unsupported",
                     "session providers %r != [%r]" % (providers, EXECUTION_PROVIDER))
    try:
        session_inputs = _session_io(session, "inputs")
        session_outputs = _session_io(session, "outputs")
    except Exception as exc:
        return _fail(rec, classify_failure(exc, "load"),
                     "cannot read session IO metadata: %s: %s" % (type(exc).__name__, exc))
    rec["session"]["inputs"] = session_inputs
    rec["session"]["outputs"] = session_outputs
    # Golden -> model input name mapping; exact golden tensors only.
    feeds, input_report = build_feeds(golden["inputs"], session_inputs)
    rec["input_mapping"] = input_report
    if feeds is None:
        return _fail(rec, "input_mismatch", _input_mismatch_message(input_report))
    out_names = [x["name"] for x in session_outputs]
    out_report = check_output_names(out_names, golden["outputs"])
    out_report["comparisons"] = output_comparisons(session_outputs, golden["outputs"])
    rec["output_mapping"] = out_report
    if not out_report["ok"]:
        return _fail(rec, "golden_mismatch",
                     "output names mismatch: model outputs missing from golden=%r, "
                     "golden outputs missing from model=%r" % (
                         out_report["model_outputs_missing_from_golden"],
                         out_report["golden_outputs_missing_from_model"]))
    ctx = {
        "golden": golden,
        "ginfo": ginfo,
        "session": session,
        "session_inputs": session_inputs,
        "session_outputs": session_outputs,
        "feeds": feeds,
        "files": files,
        "spec": spec,
        "golden_atol": diag_atol,
        "golden_rtol": diag_rtol,
    }
    return rec, ctx


def _timing_record(create_ms: Optional[float], warmup_ms: Sequence[float],
                   runs_ms: Sequence[float], first_run_ms: Optional[float],
                   warmup_target: int, iterations_target: int,
                   completed: bool) -> Dict[str, Any]:
    return {
        "unit": "ms",
        "clock": "time.perf_counter_ns",
        "scope": TIMING_SCOPE,
        "session_create_ms": _round_ms(create_ms),
        "warmup_iterations_requested": int(warmup_target),
        "warmup_iterations_completed": len(warmup_ms),
        "warmup_ms": [round(float(x), 6) for x in warmup_ms],
        "timed_iterations_requested": int(iterations_target),
        "timed_iterations_completed": len(runs_ms),
        "runs_ms": [round(float(x), 6) for x in runs_ms],
        "first_run_ms": _round_ms(first_run_ms),
        "stats": summarize_times_ms(runs_ms),
        "completed": bool(completed),
        "measurement_includes": [
            "InferenceSession construction (session_create_ms)",
            "InferenceSession.run() only (warmup_ms, first_run_ms, runs_ms)",
        ],
        "measurement_excludes": [
            "prepared ONNX/golden file loading",
            "numpy input construction",
            "output correctness comparison",
            "JSON/report writing",
        ],
        "gc_collect_before_measurement": True,
    }


def check_model(model_id: str, config: Mapping[str, Any], *,
                path_resolver: Optional[Callable[[str], Dict[str, Any]]] = None,
                session_factory: Optional[Callable[[str, Mapping[str, Any]], Tuple[Any, float]]] = None
                ) -> Dict[str, Any]:
    """Static/runtime-ready preflight (session + IO mapping) without inference."""
    rec, ctx = _prepare_model(model_id, config, path_resolver=path_resolver,
                              session_factory=session_factory)
    if rec["status"] == "failed":
        return rec
    rec["status"] = "ok"
    rec["failure_class"] = None
    rec["error"] = None
    rec["check"] = {"mode": "check", "ready": True, "inference_run": False}
    rec["timing"] = _timing_record(
        (rec.get("session") or {}).get("session_create_ms"), [], [], None,
        int(config.get("warmup_iterations", config.get("warmup", 0))),
        int(config.get("timed_iterations", config.get("iterations", 0))), False)
    return rec


def benchmark_model(model_id: str, config: Mapping[str, Any], *,
                    path_resolver: Optional[Callable[[str], Dict[str, Any]]] = None,
                    session_factory: Optional[Callable[[str, Mapping[str, Any]], Tuple[Any, float]]] = None
                    ) -> Dict[str, Any]:
    """Run one model's warmup + timed iterations; never raises for model failures."""
    if int(config.get("iterations", DEFAULT_ITERATIONS)) < 1:
        raise ValueError("iterations must be >= 1")
    if int(config.get("warmup", DEFAULT_WARMUP)) < 0:
        raise ValueError("warmup must be >= 0")
    if int(config.get("threads", DEFAULT_THREADS)) < 1:
        raise ValueError("threads must be >= 1")
    rec, ctx = _prepare_model(model_id, config, path_resolver=path_resolver,
                              session_factory=session_factory)
    if rec["status"] == "failed" or ctx is None:
        return rec
    session = ctx["session"]
    feeds = ctx["feeds"]
    out_names = [x["name"] for x in ctx["session_outputs"]]
    warmup = int(config.get("warmup", DEFAULT_WARMUP))
    iterations = int(config.get("iterations", DEFAULT_ITERATIONS))
    create_ms = (rec.get("session") or {}).get("session_create_ms")
    warmup_ms: List[float] = []
    runs_ms: List[float] = []
    first_run_ms: Optional[float] = None
    last_raw: Any = None
    gc.collect()
    try:
        for idx in range(warmup):
            t0 = time.perf_counter_ns()
            last_raw = session.run(None, feeds)
            dt = _ms(time.perf_counter_ns() - t0)
            warmup_ms.append(dt)
            if first_run_ms is None:
                first_run_ms = dt
        gc.collect()
        for idx in range(iterations):
            t0 = time.perf_counter_ns()
            last_raw = session.run(None, feeds)
            dt = _ms(time.perf_counter_ns() - t0)
            runs_ms.append(dt)
            if first_run_ms is None:
                first_run_ms = dt
    except Exception as exc:
        rec["timing"] = _timing_record(create_ms, warmup_ms, runs_ms, first_run_ms,
                                       warmup, iterations, False)
        rec, _ = _fail(rec, classify_failure(exc, "run"),
                       "%s: %s" % (type(exc).__name__, exc))
        return rec
    try:
        if isinstance(last_raw, Mapping):
            ort_outputs = {str(k): np.asarray(v) for k, v in last_raw.items()}
        else:
            seq = list(last_raw)
            if len(seq) != len(out_names):
                raise ValueError("session.run returned %d outputs, expected %d" % (
                    len(seq), len(out_names)))
            ort_outputs = {name: np.asarray(arr) for name, arr in zip(out_names, seq)}
    except Exception as exc:
        rec["timing"] = _timing_record(create_ms, warmup_ms, runs_ms, first_run_ms,
                                       warmup, iterations, True)
        rec, _ = _fail(rec, "run_error",
                       "cannot map session.run outputs: %s: %s" % (type(exc).__name__, exc))
        return rec
    rec["timing"] = _timing_record(create_ms, warmup_ms, runs_ms, first_run_ms,
                                   warmup, iterations, True)
    accuracy = compare_outputs(
        ort_outputs, ctx["golden"]["outputs"],
        atol=float(ctx.get("golden_atol", DEFAULT_ATOL)),
        rtol=float(ctx.get("golden_rtol", DEFAULT_RTOL)),
        reference_golden=bool(ctx["spec"].get("quantized", False)),
        golden_source=ctx["ginfo"].get("golden_source", "onnxruntime"))
    rec["accuracy"] = accuracy
    if accuracy.get("failure_class"):
        rec, _ = _fail(rec, str(accuracy["failure_class"]),
                       accuracy.get("failure_message") or "golden comparison failed")
        return rec
    rec["status"] = "ok"
    rec["failure_class"] = None
    rec["error"] = None
    return rec


def check_models(model_ids: Sequence[str], config: Mapping[str, Any], *,
                 path_resolver: Optional[Callable[[str], Dict[str, Any]]] = None,
                 session_factory: Optional[Callable[[str, Mapping[str, Any]], Tuple[Any, float]]] = None
                 ) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    records = [check_model(mid, config, path_resolver=path_resolver,
                           session_factory=session_factory) for mid in model_ids]
    return records, summarize_records(records)


def benchmark_models(model_ids: Sequence[str], config: Mapping[str, Any], *,
                     path_resolver: Optional[Callable[[str], Dict[str, Any]]] = None,
                     session_factory: Optional[Callable[[str, Mapping[str, Any]], Tuple[Any, float]]] = None,
                     progress: Optional[Callable[[int, int, Dict[str, Any]], None]] = None
                     ) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    total = len(model_ids)
    for idx, mid in enumerate(model_ids, 1):
        rec = benchmark_model(mid, config, path_resolver=path_resolver,
                              session_factory=session_factory)
        records.append(rec)
        if progress is not None:
            progress(idx, total, rec)
    return records, summarize_records(records)


def summarize_records(records: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    ok = sum(1 for r in records if r.get("status") == "ok")
    failed = sum(1 for r in records if r.get("status") == "failed")
    counts = Counter(str(r.get("failure_class")) for r in records if r.get("failure_class"))
    diag_counts: Counter = Counter()
    ref_diff: List[str] = []
    for r in records:
        acc = r.get("accuracy") or {}
        status = acc.get("status")
        if status:
            diag_counts[str(status)] += 1
            if status == "reference_golden_diff":
                ref_diff.append(str(r.get("id")))
    return {
        "total": len(records),
        "ok": int(ok),
        "failed": int(failed),
        "failure_classes": dict(sorted(counts.items())),
        "golden_diagnostics": dict(sorted(diag_counts.items())),
        "reference_golden_diff_models": sorted(ref_diff),
        "all_runnable": bool(failed == 0 and len(records) > 0),
        "exit_code": 0 if failed == 0 else 2,
    }


def build_report(model_ids: Sequence[str], records: Sequence[Mapping[str, Any]],
                 config: Mapping[str, Any], *, models_requested: Optional[str] = None) -> Dict[str, Any]:
    summary = summarize_records(records)
    return {
        "schema": SCHEMA,
        "tool": TOOL_REL,
        "generated_at": _now_utc(),
        "run_mode": "host_onnxruntime_cpu_baseline",
        "device_access": False,
        "network_access": False,
        "host": host_info(),
        "ort": ort_info(),
        "config": dict(config),
        "selected_models": list(model_ids),
        "limits": list(LIMITS),
        "models": list(records),
        "summary": summary,
    }


def build_check_report(model_ids: Sequence[str], records: Sequence[Mapping[str, Any]],
                       config: Mapping[str, Any]) -> Dict[str, Any]:
    summary = summarize_records(records)
    return {
        "schema": CHECK_SCHEMA,
        "tool": TOOL_REL,
        "mode": "check",
        "generated_at": _now_utc(),
        "run_mode": "host_onnxruntime_cpu_check",
        "device_access": False,
        "network_access": False,
        "host": host_info(),
        "ort": ort_info(),
        "config": dict(config),
        "selected_models": list(model_ids),
        "limits": list(LIMITS),
        "models": list(records),
        "summary": summary,
    }


def write_json(path: str, payload: Mapping[str, Any]) -> None:
    text = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
    if path == "-":
        sys.stdout.write(text)
        sys.stdout.flush()
        return
    directory = os.path.dirname(os.path.abspath(path))
    if directory:
        os.makedirs(directory, exist_ok=True)
    tmp = "%s.tmp.%d" % (path, os.getpid())
    try:
        with open(tmp, "w", encoding="utf-8") as fh:
            fh.write(text)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            try:
                os.remove(tmp)
            except OSError:
                pass


def list_models_payload() -> Dict[str, Any]:
    rows = E.registry_rows()
    return {
        "schema": LIST_SCHEMA,
        "tool": TOOL_REL,
        "count": len(rows),
        "models": rows,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = _Parser(
        prog="xmnpu_ort_baseline.py",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description=("Host ONNX Runtime CPU performance baseline for the xmnpu v1.0 "
                     "23-model registry (fixed golden inputs, CPUExecutionProvider only)."),
        epilog=("Exit codes: 0 all selected models ran; 2 partial failure "
                "(partial report is still written); 1 invalid args/fatal error.\n"
                "This tool never accesses adb/su/device or network. ORT CPU f32 timings "
                "must not be compared directly with device p4_bench f16 timings."))
    parser.add_argument("--models", default=None, metavar="all|id,id",
                        help="model selection: all (default) or comma-separated registry ids")
    parser.add_argument("--list-models", action="store_true",
                        help="print registry model list as JSON and exit")
    parser.add_argument("--iterations", type=int, default=DEFAULT_ITERATIONS,
                        help="timed InferenceSession.run iterations per model (default %d)" % DEFAULT_ITERATIONS)
    parser.add_argument("--warmup", type=int, default=DEFAULT_WARMUP,
                        help="warmup InferenceSession.run iterations per model (default %d)" % DEFAULT_WARMUP)
    parser.add_argument("--threads", type=int, default=DEFAULT_THREADS,
                        help="intra_op and inter_op thread count (default %d each)" % DEFAULT_THREADS)
    parser.add_argument("--json-out", default=DEFAULT_JSON_OUT, metavar="PATH",
                        help="JSON report path (default %s; '-' writes stdout)" % DEFAULT_JSON_OUT)
    parser.add_argument("--check", "--dry-run", dest="check", action="store_true",
                        help="preflight only: session + golden/input/output-name mapping, no inference, "
                             "no report file; prints JSON and exits 0/2")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        ids = select_models(args.models)
    except ValueError as exc:
        parser.error(str(exc))
    if args.list_models:
        try:
            write_json("-", list_models_payload())
        except Exception as exc:  # pragma: no cover
            print("error: cannot render model list: %s" % exc, file=sys.stderr)
            return 1
        return 0
    try:
        config = make_config(iterations=args.iterations, warmup=args.warmup,
                             threads=args.threads, selected_models=ids,
                             models_requested=args.models)
    except ValueError as exc:
        parser.error(str(exc))
    try:
        providers = list(ort.get_available_providers())
    except Exception:
        providers = []
    if EXECUTION_PROVIDER not in providers:
        print("error: %s is not available in this onnxruntime build (providers=%r)" % (
            EXECUTION_PROVIDER, providers), file=sys.stderr)
        return 1
    if args.check:
        records, summary = check_models(ids, config)
        report = build_check_report(ids, records, config)
        write_json("-", report)
        return int(summary["exit_code"])
    def _progress(idx: int, total: int, rec: Mapping[str, Any]) -> None:
        if rec.get("status") == "ok":
            stats = ((rec.get("timing") or {}).get("stats") or {})
            detail = "median_ms=%s" % stats.get("median")
        else:
            detail = "%s: %s" % (rec.get("failure_class"), rec.get("error"))
        print("[%d/%d] %s %s %s" % (idx, total, rec.get("id"),
                                    rec.get("status"), detail), file=sys.stderr)
    records, _summary = benchmark_models(ids, config, progress=_progress)
    report = build_report(ids, records, config, models_requested=args.models)
    try:
        write_json(args.json_out, report)
    except Exception as exc:
        print("error: cannot write JSON report %r: %s" % (args.json_out, exc), file=sys.stderr)
        return 1
    summary = report["summary"]
    print("ORT_CPU_BASELINE total=%d ok=%d failed=%d exit=%d report=%s" % (
        summary["total"], summary["ok"], summary["failed"], summary["exit_code"],
        args.json_out if args.json_out != "-" else "stdout"), file=sys.stderr)
    return int(summary["exit_code"])


if __name__ == "__main__":
    sys.exit(main())
