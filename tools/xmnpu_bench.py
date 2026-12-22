#!/usr/bin/env python3
"""P4 offline performance/memory baseline for the 15 M1 device-PASS models.

Reads the existing ``models/reports/m1_<id>.json`` reports + their device
logs/plan.xkg files and writes ``models/reports/p4_bench.json``.  It never
talks to a device: the optional ``--device-plan`` only prints the uniform
E2E commands to be run later under a lead-approved frozen/guarded window.

Clock domains (kept separate; see notes/xmnpu-p4-bench.md):
  * host compile_ms / local_interpret_ms / guard_s: from the report;
  * device log: midaGraphInstantiate, LaunchGraphAsync/StreamSync/DeviceSync,
    graph-launch avg (sum across split segments);
  * device steps: the E2E "run" adb step elapsed_s (wall, includes adb shell
    overhead) and the sum of preceding push steps;
  * memory: plan buffer sizes from plan.xkg; the current P1 runner does
    per-buffer midaMemoryAlloc (no GC.pack_arena), so the sum is an upper
    bound, not a packed-arena live-set number.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import stat
import sys
from datetime import datetime, timezone
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if HERE not in sys.path:
    sys.path.insert(0, HERE)

TOOL = "xmnpu_bench"
VERSION = "1.0"
DEFAULT_REPORTS = os.path.join(ROOT, "models", "reports")
DEFAULT_OUT = os.path.join(DEFAULT_REPORTS, "p4_bench.json")
DEFAULT_WORK_ROOT = "/tmp/xmnpu_p4_bench"

# The 15 M1 models whose main report is currently mode=device / status=pass
# (M1 five + 10 extended).  tinyyolov3 / int8 models are intentionally out.
BENCH_MODELS: List[str] = [
    "mnist",
    "super_resolution",
    "mobilenetv2",
    "squeezenet11",
    "resnet18_v2",
    "densenet121",
    "emotion_ferplus",
    "tinyyolov2",
    "googlenet",
    "inceptionv1",
    "ultraface_rfb320",
    "candy",
    "mosaic",
    "shufflenetv2",
    "efficientnet_lite4",
]
M1_FIVE = ["mnist", "super_resolution", "mobilenetv2", "squeezenet11", "resnet18_v2"]

try:
    from xmnpu_kgraph_bundle import parse_plan as _bundle_parse_plan  # type: ignore
except Exception:  # pragma: no cover - fallback only when import path differs
    _bundle_parse_plan = None

_RE_INST = re.compile(r"midaGraphInstantiate\s*->\s*(\d+)\s+exec=\S+\s*\(([0-9.]+)\s*ms\)")
_RE_SYNC = re.compile(
    r"LaunchGraphAsync=(\d+)\s+StreamSync=(\d+)\s+DeviceSync=(\d+)\s*\(([0-9.]+)\s*ms\)"
)
_RE_GL = re.compile(r"graph-launch\s+nodes=(\d+)\s+iters=(\d+)\s+avg=([0-9.]+)\s*ms")


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _dget(obj: Any, *keys: str, default: Any = None) -> Any:
    cur = obj
    for k in keys:
        if not isinstance(cur, dict) or k not in cur:
            return default
        cur = cur[k]
    return cur


def _as_float(v: Any) -> Optional[float]:
    if v is None or isinstance(v, bool):
        return None
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def _as_int(v: Any) -> Optional[int]:
    if v is None or isinstance(v, bool):
        return None
    try:
        return int(v)
    except (TypeError, ValueError):
        return None


def _stats(values: Iterable[Optional[float]]) -> Dict[str, Any]:
    xs = sorted(float(v) for v in values if v is not None)
    if not xs:
        return {"count": 0, "sum": None, "min": None, "median": None, "max": None}
    n = len(xs)
    mid = xs[n // 2] if n % 2 else (xs[n // 2 - 1] + xs[n // 2]) / 2.0
    return {
        "count": n,
        "sum": sum(xs),
        "min": xs[0],
        "median": mid,
        "max": xs[-1],
    }


def parse_device_log(path: Optional[str]) -> Dict[str, Any]:
    """Parse runtime timings from an xmnpu_kgraph_run device.log."""
    out: Dict[str, Any] = {
        "path": path,
        "exists": bool(path and os.path.isfile(path)),
        "lines": 0,
        "parse_ok": False,
        "instantiate_ms": [],
        "instantiate_ms_sum": None,
        "instantiate_ms_max": None,
        "sync_ms": [],
        "sync_ms_sum": None,
        "sync_ms_max": None,
        "sync_rc_ok": None,
        "graph_launch_nodes": None,
        "graph_launch_iters": None,
        "graph_launch_avg_ms": None,
        "graph_launch_lines": 0,
        "graph_launch_failed": None,
        "segments_from_timings": 0,
    }
    if not out["exists"]:
        return out
    inst: List[float] = []
    syncs: List[float] = []
    sync_rcs: List[Tuple[int, int, int]] = []
    gl: List[Tuple[int, int, float, bool]] = []
    lines = 0
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            lines += 1
            m = _RE_INST.search(line)
            if m:
                inst.append(float(m.group(2)))
            m = _RE_SYNC.search(line)
            if m:
                sync_rcs.append((int(m.group(1)), int(m.group(2)), int(m.group(3))))
                syncs.append(float(m.group(4)))
            m = _RE_GL.search(line)
            if m:
                gl.append(
                    (
                        int(m.group(1)),
                        int(m.group(2)),
                        float(m.group(3)),
                        "FAILED" in line or "FAIL" in line,
                    )
                )
    out["lines"] = lines
    out["instantiate_ms"] = inst
    out["instantiate_ms_sum"] = sum(inst) if inst else None
    out["instantiate_ms_max"] = max(inst) if inst else None
    out["sync_ms"] = syncs
    out["sync_ms_sum"] = sum(syncs) if syncs else None
    out["sync_ms_max"] = max(syncs) if syncs else None
    out["sync_rc_ok"] = all(rc == (0, 0, 0) for rc in sync_rcs) if sync_rcs else None
    out["graph_launch_lines"] = len(gl)
    if gl:
        out["graph_launch_nodes"] = gl[-1][0]
        out["graph_launch_iters"] = gl[-1][1]
        out["graph_launch_avg_ms"] = gl[-1][2]
        out["graph_launch_failed"] = bool(gl[-1][3])
    out["segments_from_timings"] = max(len(inst), len(syncs))
    out["parse_ok"] = bool(inst and syncs and gl)
    return out


def plan_memory(path: Optional[str]) -> Dict[str, Any]:
    """Sum/count plan buffer sizes; with parse_plan for the per-buffer table."""
    out: Dict[str, Any] = {
        "plan_path": path,
        "exists": bool(path and os.path.isfile(path)),
        "parse_ok": False,
        "buffer_count": None,
        "buffer_bytes_sum": None,
        "buffer_bytes_max": None,
        "buffer_bytes_min": None,
        "buffer_bytes_mean": None,
        "allocator": "per-buffer midaMemoryAlloc (no pack_arena in P1 e2e)",
        "arena_packed_bytes": None,
        "note": (
            "buffer_bytes_sum is the sum of plan.xkg buffer sizes (upper bound of "
            "allocated bytes; current runner allocates each buffer separately, "
            "no liveness reuse/arena packing)"
        ),
    }
    if not out["exists"]:
        return out
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            text = f.read()
        if _bundle_parse_plan is not None:
            pp = _bundle_parse_plan(text)
            bufs = pp.get("buffers", {}) if isinstance(pp, dict) else {}
            sizes = [int(b["size"]) for b in bufs.values() if isinstance(b, dict) and "size" in b]
        else:
            sizes = [int(m.group(2)) for m in re.finditer(r"^buf\s+(\S+)\s+(\d+)", text, re.M)]
        if sizes:
            out.update(
                parse_ok=True,
                buffer_count=len(sizes),
                buffer_bytes_sum=sum(sizes),
                buffer_bytes_max=max(sizes),
                buffer_bytes_min=min(sizes),
                buffer_bytes_mean=sum(sizes) / len(sizes),
            )
    except Exception as exc:
        out["error"] = f"{type(exc).__name__}: {exc}"
    return out


def _collect_steps(device: Dict[str, Any]) -> Dict[str, Any]:
    steps = device.get("steps")
    steps = steps if isinstance(steps, list) else []
    run_steps = [s for s in steps if isinstance(s, dict) and s.get("step") == "run"]
    push_steps = [s for s in steps if isinstance(s, dict) and s.get("step") != "run"]
    run = run_steps[-1] if run_steps else {}
    return {
        "steps_count": len(steps),
        "run_steps_count": len(run_steps),
        "run_step_elapsed_s": _as_float(run.get("elapsed_s")),
        "run_step_rc": _as_int(run.get("rc")),
        "run_step_timeout": run.get("timeout"),
        "push_steps_count": len(push_steps),
        "push_steps_elapsed_s": sum(
            float(s.get("elapsed_s") or 0.0) for s in push_steps if isinstance(s, dict)
        ),
        "all_steps_elapsed_s": sum(
            float(s.get("elapsed_s") or 0.0) for s in steps if isinstance(s, dict)
        ),
        "max_step_elapsed_s": max(
            (float(s.get("elapsed_s") or 0.0) for s in steps if isinstance(s, dict)),
            default=None,
        ),
    }


def _accuracy(block: Dict[str, Any]) -> Dict[str, Any]:
    cmp_ = block.get("compare") if isinstance(block.get("compare"), dict) else {}
    out: Dict[str, Any] = {
        "ok": block.get("ok"),
        "pass": cmp_.get("pass") if isinstance(cmp_, dict) else None,
        "max_abs": block.get("max_abs"),
        "max_ulp": block.get("max_ulp"),
        "max_ulp_all": block.get("max_ulp_all"),
        "max_ulp_nonzero": block.get("max_ulp_nonzero"),
        "fail_count": block.get("fail_count"),
        "finite_count": block.get("finite_count"),
        "nonfinite_count": block.get("nonfinite_count"),
        "nan_ref": block.get("nan_ref"),
        "nan_test": block.get("nan_test"),
        "inf_ref": block.get("inf_ref"),
        "inf_test": block.get("inf_test"),
        "nan_mismatch": block.get("nan_mismatch"),
        "inf_mismatch": block.get("inf_mismatch"),
        "nonfinite_mismatch": block.get("nonfinite_mismatch"),
        "ulp_target": cmp_.get("ulp_target") if isinstance(cmp_, dict) else None,
        "ulp_all": cmp_.get("ulp_all") if isinstance(cmp_, dict) else None,
        "atol": cmp_.get("atol") if isinstance(cmp_, dict) else block.get("tolerance"),
        "rtol": cmp_.get("rtol") if isinstance(cmp_, dict) else None,
    }
    # Keep only basic fields at top level for compact JSON consumers.
    return out


def bench_model(model_id: str, reports_dir: str) -> Dict[str, Any]:
    rp = os.path.join(reports_dir, f"m1_{model_id}.json")
    if not os.path.isfile(rp):
        return {"id": model_id, "ok": False, "error": f"missing report {rp}", "report_path": rp}
    try:
        with open(rp, "r", encoding="utf-8") as f:
            r = json.load(f)
    except Exception as exc:
        return {"id": model_id, "ok": False, "error": f"bad report JSON: {exc}", "report_path": rp}

    checks = r.get("checks") if isinstance(r.get("checks"), dict) else {}
    compile_ = checks.get("compile") if isinstance(checks.get("compile"), dict) else {}
    local = checks.get("local") if isinstance(checks.get("local"), dict) else {}
    device = checks.get("device") if isinstance(checks.get("device"), dict) else {}
    guard = checks.get("guard") if isinstance(checks.get("guard"), dict) else {}
    staging = checks.get("staging") if isinstance(checks.get("staging"), dict) else {}
    summary = r.get("summary") if isinstance(r.get("summary"), dict) else {}
    plan_ = staging.get("plan") if isinstance(staging.get("plan"), dict) else compile_.get("plan", {})
    if not isinstance(plan_, dict):
        plan_ = {}
    plan_path = plan_.get("path")
    dev_log = device.get("device_log") or _dget(device, "log")
    timing = parse_device_log(dev_log)
    mem = plan_memory(plan_path)
    steps = _collect_steps(device)

    instantiate_sum = timing["instantiate_ms_sum"]
    sync_sum = timing["sync_ms_sum"]
    gl_avg = timing["graph_launch_avg_ms"]
    core_ms = (
        (instantiate_sum or 0.0) + (sync_sum or 0.0)
        if instantiate_sum is not None or sync_sum is not None
        else None
    )
    nodes = _as_int(staging.get("plan_node_count")) or _as_int(timing.get("graph_launch_nodes"))
    in_list = staging.get("in_list")
    if not isinstance(in_list, dict):
        in_list = {}
    elfs_obj = checks.get("elfs")
    if isinstance(elfs_obj, dict):
        elfs_count = len(elfs_obj.get("resolved") or elfs_obj.get("missing") or []) or None
    elif isinstance(staging.get("elfs"), list):
        elfs_count = len(staging["elfs"])
    else:
        elfs_count = None
    tile_backend = r.get("tile_backend") or summary.get("tile_backend")
    generated = r.get("generated_at")
    record: Dict[str, Any] = {
        "id": model_id,
        "ok": True,
        "report_path": os.path.abspath(rp),
        "report_mtime": datetime.fromtimestamp(os.path.getmtime(rp), timezone.utc).strftime(
            "%Y-%m-%dT%H:%M:%SZ"
        ),
        "generated_at": generated,
        "status": r.get("status") or summary.get("status"),
        "mode": r.get("mode") or summary.get("mode"),
        "suite": r.get("suite"),
        "category": r.get("category"),
        "model_sha256": _dget(r, "model", "sha256") or _dget(checks, "golden", "model_sha256"),
        "model_path": _dget(r, "model", "path"),
        "precision": r.get("precision") or summary.get("precision"),
        "tile_backend": tile_backend,
        "tile_backend_inferred": "off" if tile_backend is None else None,
        "plan_sha256": plan_.get("sha256") or summary.get("plan_sha256"),
        "plan_bytes": _as_int(plan_.get("bytes")) or _as_int(_dget(compile_, "lowering", "plan_bytes")),
        "plan_node_count": nodes,
        "split_nodes": _as_int(staging.get("split_nodes")),
        "staging": {
            "in_files": _as_int(staging.get("in_file_count")),
            "in_arg_bytes": _as_int(staging.get("in_arg_bytes")),
            "in_list": {
                "used": bool(in_list),
                "lines": _as_int(in_list.get("lines") or in_list.get("line_count")),
                "bytes": _as_int(in_list.get("bytes") or in_list.get("size")),
                "sha256": in_list.get("sha256"),
            },
            "elf_count": elfs_count,
            "runner_args_count": len(staging.get("runner_args") or []),
            "unbound_in_buffers": _as_int(staging.get("unbound_in_buffers")),
        },
        "host": {
            "compile_ms": _as_float(compile_.get("elapsed_ms"))
            or (1000.0 * (_as_float(compile_.get("compile_elapsed_s")) or 0.0) or None),
            "compile_elapsed_s": _as_float(compile_.get("compile_elapsed_s")),
            "local_interpret_ms": _as_float(local.get("interpret_ms")),
            "guard_s": _as_float(guard.get("elapsed_s")),
            "guard_ok": guard.get("ok"),
            "guard_errors": _as_int(guard.get("errors_total")),
            "guard_warnings": _as_int(guard.get("warnings_total")),
        },
        "memory": mem,
        "device_timing": {
            "device_log": dev_log,
            "log_parse_ok": timing["parse_ok"],
            "segments_from_log": timing["segments_from_timings"],
            "instantiate_ms": timing["instantiate_ms"],
            "instantiate_ms_sum": instantiate_sum,
            "instantiate_ms_max": timing["instantiate_ms_max"],
            "sync_ms": timing["sync_ms"],
            "sync_ms_sum": sync_sum,
            "sync_ms_max": timing["sync_ms_max"],
            "sync_rc_ok": timing["sync_rc_ok"],
            "graph_launch_nodes": timing["graph_launch_nodes"],
            "graph_launch_iters": timing["graph_launch_iters"],
            "graph_launch_avg_ms": gl_avg,
            "graph_launch_lines": timing["graph_launch_lines"],
            "graph_launch_failed": timing["graph_launch_failed"],
            "graph_core_ms": core_ms,
            "device_total_ms": gl_avg if gl_avg is not None else sync_sum,
            "ms_per_node_launch": (
                (gl_avg / nodes) if (gl_avg is not None and nodes) else None
            ),
            "steps_count": steps["steps_count"],
            "run_step_elapsed_s": steps["run_step_elapsed_s"],
            "run_step_rc": steps["run_step_rc"],
            "run_step_timeout": steps["run_step_timeout"],
            "push_steps_elapsed_s": steps["push_steps_elapsed_s"],
            "all_steps_elapsed_s": steps["all_steps_elapsed_s"],
            "device_rc": _as_int(device.get("rc")),
            "device_timeout": device.get("timeout"),
            "device_ok": device.get("ok"),
        },
        "accuracy": {
            "local": _accuracy(local),
            "device": _accuracy(device),
            "tolerance": device.get("tolerance") or summary.get("tolerance"),
            "local_pass": summary.get("local_pass", local.get("ok")),
            "device_pass": summary.get("device_pass", device.get("ok")),
        },
        "diagnostics": {
            "blockers": r.get("blockers") or [],
            "guard_error_codes": guard.get("error_codes") or [],
            "guard_warning_codes": guard.get("warning_codes") or [],
        },
    }
    record["derived"] = {
        "host_plus_core_ms": (
            (record["host"]["compile_ms"] or 0.0) + (core_ms or 0.0)
            if record["host"]["compile_ms"] is not None or core_ms is not None
            else None
        ),
        "plan_kb_per_node": (
            (record["plan_bytes"] / 1024.0 / nodes)
            if (record["plan_bytes"] is not None and nodes)
            else None
        ),
        "buffer_sum_kb_per_node": (
            (mem["buffer_bytes_sum"] / 1024.0 / nodes)
            if (mem["buffer_bytes_sum"] is not None and nodes)
            else None
        ),
    }
    record["performance"] = {
        "compile_ms": record["host"]["compile_ms"],
        "local_interpret_ms": record["host"]["local_interpret_ms"],
        "guard_ms": (
            (record["host"]["guard_s"] * 1000.0)
            if record["host"]["guard_s"] is not None
            else None
        ),
        "plan_bytes": record["plan_bytes"],
        "plan_node_count": record["plan_node_count"],
        "buffer_count": mem.get("buffer_count"),
        "buffer_bytes_sum": mem.get("buffer_bytes_sum"),
        "buffer_bytes_max": mem.get("buffer_bytes_max"),
        "arena_packed_bytes": mem.get("arena_packed_bytes"),
        "instantiate_ms": instantiate_sum,
        "launch_ms": sync_sum,
        "device_total_ms": record["device_timing"]["device_total_ms"],
        "device_core_ms": core_ms,
        "graph_launch_nodes": record["device_timing"]["graph_launch_nodes"],
        "segments_from_log": record["device_timing"]["segments_from_log"],
        "wall_run_s": steps["run_step_elapsed_s"],
        "wall_all_steps_s": steps["all_steps_elapsed_s"],
        "push_steps_s": steps["push_steps_elapsed_s"],
    }
    # Remove non-finite floats and keep JSON strictly standard.
    return _sanitize(record)


def _sanitize(obj: Any) -> Any:
    import math

    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: _sanitize(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize(v) for v in obj]
    return obj


def _top(records: List[Dict[str, Any]], getter, n: int = 5) -> List[Dict[str, Any]]:
    items = []
    for r in records:
        try:
            v = getter(r)
        except Exception:
            v = None
        if v is not None:
            items.append({"id": r.get("id"), "value": v})
    items.sort(key=lambda x: x["value"], reverse=True)
    return items[:n]


def aggregate(records: List[Dict[str, Any]], reports_dir: str, ids: Sequence[str]) -> Dict[str, Any]:
    ok_records = [r for r in records if r.get("ok")]
    fields = {
        "plan_bytes": lambda r: r.get("plan_bytes"),
        "plan_node_count": lambda r: r.get("plan_node_count"),
        "buffer_count": lambda r: _dget(r, "memory", "buffer_count"),
        "buffer_bytes_sum": lambda r: _dget(r, "memory", "buffer_bytes_sum"),
        "compile_ms": lambda r: _dget(r, "host", "compile_ms"),
        "local_interpret_ms": lambda r: _dget(r, "host", "local_interpret_ms"),
        "instantiate_ms_sum": lambda r: _dget(r, "device_timing", "instantiate_ms_sum"),
        "sync_ms_sum": lambda r: _dget(r, "device_timing", "sync_ms_sum"),
        "graph_launch_avg_ms": lambda r: _dget(r, "device_timing", "graph_launch_avg_ms"),
        "graph_core_ms": lambda r: _dget(r, "device_timing", "graph_core_ms"),
        "run_step_elapsed_s": lambda r: _dget(r, "device_timing", "run_step_elapsed_s"),
        "all_steps_elapsed_s": lambda r: _dget(r, "device_timing", "all_steps_elapsed_s"),
        "push_steps_elapsed_s": lambda r: _dget(r, "device_timing", "push_steps_elapsed_s"),
        "in_arg_bytes": lambda r: _dget(r, "staging", "in_arg_bytes"),
        "device_max_abs": lambda r: _dget(r, "accuracy", "device", "max_abs"),
        "device_max_ulp": lambda r: _dget(r, "accuracy", "device", "max_ulp"),
    }
    stats = {k: _stats(getter(r) for r in ok_records) for k, getter in fields.items()}
    top = {
        "plan_bytes": _top(ok_records, fields["plan_bytes"]),
        "buffer_bytes_sum": _top(ok_records, fields["buffer_bytes_sum"]),
        "device_core_ms": _top(
            ok_records,
            lambda r: (
                (_dget(r, "device_timing", "instantiate_ms_sum") or 0.0)
                + (_dget(r, "device_timing", "sync_ms_sum") or 0.0)
            )
            if _dget(r, "device_timing", "instantiate_ms_sum") is not None
            else None,
        ),
        "graph_launch_avg_ms": _top(ok_records, fields["graph_launch_avg_ms"]),
        "run_step_elapsed_s": _top(ok_records, fields["run_step_elapsed_s"]),
        "all_steps_elapsed_s": _top(ok_records, fields["all_steps_elapsed_s"]),
    }
    return {
        "models_requested": list(ids),
        "models_loaded": len(records),
        "models_ok": len(ok_records),
        "models_missing_or_bad": [r.get("id") for r in records if not r.get("ok")],
        "status_counts": {
            "device_pass": sum(1 for r in ok_records if _dget(r, "accuracy", "device_pass")),
            "local_pass": sum(1 for r in ok_records if _dget(r, "accuracy", "local_pass")),
            "mode_device": sum(1 for r in ok_records if r.get("mode") == "device"),
            "tile_backend_reported": sum(
                1 for r in ok_records if r.get("tile_backend") is not None
            ),
        },
        "m1_five": {
            mid: _dget(
                next((r for r in ok_records if r.get("id") == mid), {}),
                "accuracy",
                "device_pass",
            )
            for mid in M1_FIVE
        },
        "stats": stats,
        "top": top,
    }


def build_bench(reports_dir: str = DEFAULT_REPORTS, ids: Sequence[str] = BENCH_MODELS) -> Dict[str, Any]:
    records = [bench_model(mid, reports_dir) for mid in ids]
    obj: Dict[str, Any] = {
        "schema": "xmnpu.p4_bench.v1",
        "tool": TOOL,
        "version": VERSION,
        "generated_at": _utc_now(),
        "kind": "offline_aggregate_of_existing_device_reports",
        "device_access": False,
        "reports_dir": os.path.abspath(reports_dir),
        "clock_domains": {
            "host_compile_ms": "checks.compile.elapsed_ms (fresh compile in E2E)",
            "local_interpret_ms": "checks.local.interpret_ms (GC.interpret CPU)",
            "guard_s": "checks.guard.elapsed_s (preflight strict validator)",
            "instantiate_ms_sum": "sum of midaGraphInstantiate ms across device.log segments",
            "sync_ms_sum": "sum of LaunchGraphAsync/StreamSync/DeviceSync ms across segments",
            "graph_launch_avg_ms": "last graph-launch avg (ms) in device.log; equals total device graph execution time across segments",
            "run_step_elapsed_s": "E2E run adb step elapsed_s (wall, adb+shell+runner)",
            "all_steps_elapsed_s": "sum of all E2E device steps (push/probe/run/pull); excludes local compile/precheck",
            "graph_core_ms": "instantiate_ms_sum + sync_ms_sum (device log only)",
        },
        "memory_method": {
            "runner_allocator": "per-buffer midaMemoryAlloc",
            "arena_pack_used": False,
            "buffer_bytes_sum_definition": "sum of plan.xkg buffer sizes (upper bound); not a liveness/arena-packed number",
            "note": "No arena field is invented; arena_packed_bytes=null on purpose.",
        },
        "limits": [
            "Offline aggregation only; no new device runs were performed by this tool.",
            "15 models are the current M1 PASS set (main report mode=device/status=pass).",
            "densenet121 and googlenet main plans are tileir (per-graph tile ELF); other 13 are off.",
            "Timings are single-run baseline snapshots, not repeated measurements.",
            "Device report lacks a top-level timing key; device_timing is parsed from the saved device.log and E2E steps.",
            "FSR4 chain numbers in notes are different graph/IO shapes and only an order-of-magnitude plan/buffer reference.",
        ],
        "models": records,
        "summary": aggregate(records, reports_dir, ids),
    }
    return _sanitize(obj)


def build_device_plan(
    reports_dir: str = DEFAULT_REPORTS,
    ids: Sequence[str] = BENCH_MODELS,
    work_root: str = DEFAULT_WORK_ROOT,
    report_dir: Optional[str] = None,
    timeout: int = 150,
    py: Optional[str] = None,
) -> Dict[str, Any]:
    """Return uniform E2E commands for a future, lead-approved device window.

    This function *never executes* anything.  Plan tile_backend values are taken
    from the current main reports (tileir for densenet121/googlenet) so the
    uniform benchmark reproduces the existing 15-model matrix.
    """
    py = py or sys.executable
    report_dir = report_dir or os.path.join(work_root, "reports")
    e2e = os.path.join(HERE, "xmnpu_e2e_model.py")
    cmds: List[Dict[str, Any]] = []
    for mid in ids:
        tb = "off"
        rp = os.path.join(reports_dir, f"m1_{mid}.json")
        try:
            with open(rp, "r", encoding="utf-8") as f:
                r = json.load(f)
            tb = r.get("tile_backend") or _dget(r, "summary", "tile_backend") or "off"
        except Exception:
            pass
        argv = [
            py,
            e2e,
            "--models",
            mid,
            "--allow-extended-device",
            "--tile-backend",
            tb,
            "--work-root",
            work_root,
            "--report-dir",
            report_dir,
            "--timeout",
            str(timeout),
        ]
        cmds.append({"id": mid, "tile_backend": tb, "argv": argv})
    return {
        "device_access": False,
        "executed": False,
        "note": (
            "Prepared only. Run later only after lead approval and through the approved "
            "frozen-snapshot/guard/health wrapper; --device here does not contact adb."
        ),
        "work_root": work_root,
        "report_dir": report_dir,
        "timeout_s": timeout,
        "commands": cmds,
    }


def _fmt_num(v: Any, nd: int = 3) -> str:
    if v is None:
        return "-"
    if isinstance(v, float):
        return f"{v:.{nd}f}"
    return str(v)


def print_table(obj: Dict[str, Any]) -> None:
    print(
        f"{'id':18s} {'plan_B':>10s} {'nodes':>6s} {'bufs':>5s} {'buf_MB':>8s} "
        f"{'inst_ms':>8s} {'sync_ms':>8s} {'gl_ms':>7s} {'run_s':>6s} {'all_s':>6s} {'abs':>10s}"
    )
    for r in obj.get("models", []):
        if not r.get("ok"):
            print(f"{r.get('id','?'):18s} ERROR {r.get('error')}")
            continue
        dt = r.get("device_timing", {})
        mem = r.get("memory", {})
        acc = _dget(r, "accuracy", "device") or {}
        print(
            f"{r['id']:18s} {_fmt_num(r.get('plan_bytes'),0):>10s} "
            f"{_fmt_num(r.get('plan_node_count'),0):>6s} {_fmt_num(mem.get('buffer_count'),0):>5s} "
            f"{_fmt_num((mem.get('buffer_bytes_sum') or 0)/1e6,2):>8s} "
            f"{_fmt_num(dt.get('instantiate_ms_sum'),2):>8s} {_fmt_num(dt.get('sync_ms_sum'),2):>8s} "
            f"{_fmt_num(dt.get('graph_launch_avg_ms'),2):>7s} "
            f"{_fmt_num(dt.get('run_step_elapsed_s'),2):>6s} {_fmt_num(dt.get('all_steps_elapsed_s'),2):>6s} "
            f"{_fmt_num(acc.get('max_abs'),6):>10s}"
        )
    st = obj.get("summary", {})
    print(f"models_ok={st.get('models_ok')}/{st.get('models_loaded')} status_counts={st.get('status_counts')}")


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description=(
            "P4 offline aggregate benchmark over existing M1 device-PASS reports; "
            "optional --device-plan only prints prepared commands (no device access)."
        )
    )
    ap.add_argument("--version", action="version", version=f"%(prog)s {VERSION}")
    ap.add_argument("--reports-dir", default=DEFAULT_REPORTS, help="report directory (default models/reports)")
    ap.add_argument(
        "--models",
        default=",".join(BENCH_MODELS),
        help="comma-separated model ids (default: 15 M1 device-PASS models)",
    )
    ap.add_argument("--out", default=DEFAULT_OUT, help="output JSON (default models/reports/p4_bench.json)")
    ap.add_argument("--no-write", action="store_true", help="do not write --out (print only)")
    ap.add_argument("--print-table", action="store_true", help="also print a compact text table")
    ap.add_argument("--json", action="store_true", help="print the full p4_bench JSON to stdout")
    ap.add_argument("--device-plan", action="store_true", help="print prepared uniform device commands; never runs device")
    ap.add_argument("--work-root", default=DEFAULT_WORK_ROOT, help="work root for --device-plan only")
    ap.add_argument("--report-dir", default=None, help="report dir for --device-plan only")
    ap.add_argument("--timeout", type=int, default=150, help="per-model timeout for --device-plan")
    args = ap.parse_args(argv)

    ids = [x.strip() for x in args.models.split(",") if x.strip()]
    if not ids:
        print("xmnpu_bench: empty --models", file=sys.stderr)
        return 2
    if args.device_plan:
        plan = build_device_plan(
            reports_dir=args.reports_dir,
            ids=ids,
            work_root=args.work_root,
            report_dir=args.report_dir,
            timeout=args.timeout,
        )
        print(json.dumps(plan, ensure_ascii=False, indent=2))
        return 0
    try:
        obj = build_bench(args.reports_dir, ids)
    except Exception as exc:
        print(f"xmnpu_bench: failed to aggregate: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    if not args.no_write:
        out_abs = os.path.abspath(args.out)
        try:
            os.makedirs(os.path.dirname(out_abs), exist_ok=True)
            tmp = out_abs + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(obj, f, ensure_ascii=False, indent=2)
                f.write("\n")
            os.replace(tmp, out_abs)
        except Exception as exc:
            print(f"xmnpu_bench: cannot write {args.out}: {exc}", file=sys.stderr)
            return 2
        obj["written_to"] = out_abs
    if args.json:
        print(json.dumps(obj, ensure_ascii=False, indent=2))
    elif args.print_table:
        print_table(obj)
    else:
        st = obj["summary"]
        print(
            f"xmnpu_bench: {st['models_ok']}/{st['models_loaded']} models loaded; "
            f"output={'(not written)' if args.no_write else os.path.abspath(args.out)}"
        )
        if not args.json:
            print_table(obj)
    return 0 if obj["summary"]["models_ok"] == len(ids) else 1


if __name__ == "__main__":
    raise SystemExit(main())
