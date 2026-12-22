#!/usr/bin/env python3
"""xmnpu_p3_queue — prepare and execute the P3 optimization device queue.

Lead decision (2026-12-22): the device queue is a small, explicitly-approved
subset of the P3 compile-mode comparison:

* default models: ``mnist``, ``mobilenetv2``, ``densenet121``;
* default modes: ``base``, ``opt``, ``memplan``, ``affine``
  (``opt_memplan``/``affine_memplan``/``autosplit`` are accepted only when
  explicitly selected; ``autosplit`` shares base's compile flags and its
  split parameters are already exercised by the base plan's runner_args);
* every selected (model, mode) is compiled with the same flags as
  ``xmnpu_p3_compare.compile_mode``, checked against the frozen
  ``models/reports/p3_plan_manifest.json`` plan sha256/bytes/nodes,
  local-golden checked, guard/staging checked, and only then (in ``--device``
  mode, inside a lead-approved window) run once on the device;
* ``densenet121`` base is a tileir plan already device-PASSed in P4
  (``models/reports/m1_densenet121.json``, plan 74a6edaf...): by default its
  base preflight is still run and verified, but the duplicate base device run
  is skipped and the P4 report is kept as evidence.  ``--no-skip-p4-base``
  forces the repeat;
* reports go to a fresh ``models/reports/p3_device_<run_ts>.json``; the M1/P4
  reports are never overwritten.  Dry-run (default) never invokes adb or a
  compiler and never writes under models/reports;
* device execution is guarded by a selective 375+-style snapshot, baseline /
  before-step / after-device / after-queue health checks (root, boot_id,
  uptime, memory, fsr4_npu), local preflight before every device run,
  ``flock``/timeout via the E2E runner path, hard host timeouts, and
  stop-on-first-failure with no retry.

Usage (dry-run; safe, read-only):
  tools/mlvenv/bin/python tools/xmnpu_p3_queue.py --dry-run \
      --manifest models/reports/p3_plan_manifest.json \
      --models mnist mobilenetv2 densenet121 \
      --modes base opt memplan affine --snapshot /tmp/p3_selective_snapshot.json

  tools/mlvenv/bin/python tools/xmnpu_p3_queue.py --freeze-snapshot \
      /tmp/p3_selective_snapshot.json

Device execution (ONLY after lead approval + valid frozen snapshot):
  tools/mlvenv/bin/python tools/xmnpu_p3_queue.py --device \
      --snapshot /tmp/p3_selective_snapshot.json --timeout 150
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from datetime import datetime, timezone
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import xmnpu_p4_queue as Q4  # read-only reuse of snapshot/health/adb helpers

TOOL = "xmnpu_p3_queue"
VERSION = "1.0"
SCHEMA = "xmnpu.p3_device_queue.v1"
MANIFEST_SCHEMA = "xmnpu.p3.plan_manifest.v1"

DEFAULT_MANIFEST = os.path.join(ROOT, "models", "reports", "p3_plan_manifest.json")
DEFAULT_REPORTS_DIR = os.path.join(ROOT, "models", "reports")
DEFAULT_MODELS_DIR = os.path.join(ROOT, "models", "prepared")
DEFAULT_OUT_ROOT = "/tmp/xmnpu_p3_queue"

DEFAULT_MODELS = ["mnist", "mobilenetv2", "densenet121"]
DEFAULT_MODES = ["base", "opt", "memplan", "affine"]
KNOWN_MODES = (
    "base", "opt", "memplan", "affine",
    "opt_memplan", "affine_memplan", "autosplit",
)
DEFAULT_TIMEOUT = 150
DEFAULT_LOCAL_TIMEOUT = 600
DEFAULT_HOST_GRACE = 240
DEFAULT_SNAPSHOT_EXCLUDES = (
    "fsr402",        # kc-p3 will edit these while the device queue runs
    "onnx_int8",     # int8 compile path (P1 phase 2, not part of this queue)
    "int8_ops",
    "p2_probes",     # kc-elem probe scripts
    "kernels_p2probe",
    "p2_tmaloop",    # kc-ir P2 offline loop probes (not P3 compile deps)
    "tileir_loop",   # kc-ir P2 Tile IR loop interface/loopgen (not P3 compile deps)
)
SAFE_SHA_RE = __import__("re").compile(r"^[0-9a-f]{64}$")


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _sha256_file(path: str) -> str:
    return Q4._sha256_file(path)


def _read_json(path: str) -> Any:
    return Q4._read_json(path)


def _write_json(path: str, obj: Any) -> None:
    Q4._write_json_atomic(path, obj)


def _is_sha256_hex(v: Any) -> bool:
    return isinstance(v, str) and bool(SAFE_SHA_RE.match(v))


def _blocker(code: str, message: str, stage: str,
             model: Optional[str] = None, mode: Optional[str] = None) -> Dict[str, Any]:
    b: Dict[str, Any] = {"code": code, "message": message, "stage": stage}
    if model:
        b["model"] = model
    if mode:
        b["mode"] = mode
    return b


def _split_nodes_from_args(args: Any) -> int:
    """Return the --split-nodes value from a runner argument list (0 if absent)."""
    if not isinstance(args, (list, tuple)):
        return 0
    for i, tok in enumerate(args):
        if tok == "--split-nodes":
            try:
                return int(args[i + 1])
            except Exception:
                return -1
    return 0


def _runner_args_valid(args: Any) -> Tuple[bool, str]:
    if not isinstance(args, list) or not all(isinstance(x, str) for x in args):
        return False, "runner_args must be a list of strings"
    if "--split-nodes" in args:
        i = args.index("--split-nodes")
        if i + 1 >= len(args):
            return False, "--split-nodes has no value"
        try:
            n = int(args[i + 1])
        except Exception:
            return False, "--split-nodes value is not an integer"
        if n <= 0:
            return False, "--split-nodes must be positive"
        if "--no-inspect" not in args:
            return False, "--split-nodes without --no-inspect"
    elif args:
        # Unknown extra tokens are allowed only if they are explicit known
        # runner flags.  Current P3 manifests use [] or the split pair.
        return False, "unexpected runner_args without --split-nodes: %r" % (args,)
    return True, ""


def mode_compile_kwargs(mode: str) -> Dict[str, Any]:
    """Compile flags equivalent to ``xmnpu_p3_compare.compile_mode``."""
    import xmnpu_p3_compare as C
    spec = C.resolve_mode(mode)
    if spec.get("name") != mode:
        raise ValueError("mode %r did not resolve to itself" % (mode,))
    kw: Dict[str, Any] = {}
    if spec.get("optimize"):
        kw["optimize"] = True
    passes = spec.get("passes")
    if passes == "AFFINE":
        import xmnpu_passes as P
        kw["passes"] = list(P.AFFINE_PASSES)
    elif passes not in (None, "DEFAULT"):
        raise ValueError("unsupported passes spec %r for mode %r" % (passes, mode))
    if spec.get("memplan"):
        kw["memplan"] = True
    return kw


def parse_selected_models(text: Any = None) -> List[str]:
    if text is None:
        return list(DEFAULT_MODELS)
    toks: List[str] = []
    if isinstance(text, str):
        raw: Sequence[str] = [text]
    else:
        raw = list(text)
    for x in raw:
        for part in str(x).replace(",", " ").split():
            if part:
                toks.append(part)
    if not toks or toks == ["default"]:
        return list(DEFAULT_MODELS)
    if len(set(toks)) != len(toks):
        raise ValueError("duplicate model ids: %r" % (toks,))
    return toks


def parse_selected_modes(text: Any = None) -> List[str]:
    toks: List[str] = []
    if text is None:
        toks = list(DEFAULT_MODES)
    else:
        raw: Sequence[str] = [text] if isinstance(text, str) else list(text)
        for x in raw:
            for part in str(x).replace(",", " ").split():
                if part:
                    toks.append(part)
        if not toks or toks == ["default"]:
            toks = list(DEFAULT_MODES)
    bad = [t for t in toks if t not in KNOWN_MODES]
    if bad:
        raise ValueError("unknown P3 modes %r (valid: %s)" % (bad, ", ".join(KNOWN_MODES)))
    if len(set(toks)) != len(toks):
        raise ValueError("duplicate P3 modes: %r" % (toks,))
    wanted = set(toks)
    return [m for m in KNOWN_MODES if m in wanted]


# ---------------------------------------------------------------------------
# Selective snapshot (freeze only the compile/guard/E2E core + selected models)
# ---------------------------------------------------------------------------

def selective_snapshot_paths(models: Optional[Sequence[str]] = None,
                             root: str = ROOT,
                             extra: Iterable[str] = ()) -> List[str]:
    root = os.path.abspath(root)
    model_ids = list(models or DEFAULT_MODELS)
    rels: List[str] = []
    tools_dir = os.path.join(root, "tools")
    if os.path.isdir(tools_dir):
        for fn in sorted(os.listdir(tools_dir)):
            if not (fn.startswith("xmnpu_") and fn.endswith(".py")):
                continue
            low = fn.lower()
            if any(ex in low for ex in DEFAULT_SNAPSHOT_EXCLUDES):
                continue
            rel = "tools/" + fn
            if os.path.isfile(os.path.join(root, rel)):
                rels.append(rel)
    for rel in ("models/models.json",):
        if os.path.isfile(os.path.join(root, rel)):
            rels.append(rel)
    for mid in model_ids:
        for rel in ("models/prepared/%s.onnx" % mid,
                    "models/golden/%s.npz" % mid):
            if os.path.isfile(os.path.join(root, rel)):
                rels.append(rel)
    for item in extra:
        rel = item
        if os.path.isabs(rel):
            try:
                rel = os.path.relpath(rel, root)
            except Exception:
                continue
        if os.path.isfile(os.path.join(root, rel)):
            rels.append(rel)
    return sorted(set(rels))


def make_selective_snapshot(path: str, models: Optional[Sequence[str]] = None,
                            root: str = ROOT,
                            extra: Iterable[str] = ()) -> Dict[str, Any]:
    root = os.path.abspath(root)
    model_ids = list(models or DEFAULT_MODELS)
    rels = selective_snapshot_paths(model_ids, root, extra)
    files: Dict[str, Any] = {}
    for rel in rels:
        p = os.path.join(root, rel)
        files[rel] = {"sha256": _sha256_file(p), "size": os.path.getsize(p)}
    obj = {
        "schema": "xmnpu.p3.selective_snapshot.v1",
        "tool": TOOL,
        "version": VERSION,
        "created_at": _utc_now(),
        "models": model_ids,
        "excluded_substrings": list(DEFAULT_SNAPSHOT_EXCLUDES),
        "files": files,
    }
    _write_json(path, obj)
    return {
        "path": os.path.abspath(path),
        "sha256": _sha256_file(path),
        "files_count": len(files),
        "files": sorted(files),
    }


# ---------------------------------------------------------------------------
# Report / manifest helpers
# ---------------------------------------------------------------------------

def _report_plan_fields(report: Dict[str, Any]) -> Dict[str, Any]:
    checks = report.get("checks") if isinstance(report.get("checks"), dict) else {}
    comp = checks.get("compile") if isinstance(checks.get("compile"), dict) else {}
    staging = checks.get("staging") if isinstance(checks.get("staging"), dict) else {}
    summary = report.get("summary") if isinstance(report.get("summary"), dict) else {}
    st_plan = staging.get("plan") if isinstance(staging.get("plan"), dict) else {}
    c_plan = comp.get("plan") if isinstance(comp.get("plan"), dict) else {}
    plan = st_plan or c_plan
    sha = plan.get("sha256") or summary.get("plan_sha256")
    nbytes = plan.get("bytes")
    if nbytes is None:
        nbytes = c_plan.get("bytes")
    tb = report.get("tile_backend") or comp.get("tile_backend") or summary.get("tile_backend") or "off"
    return {
        "plan_sha256": sha,
        "plan_bytes": nbytes,
        "plan_nodes": staging.get("plan_node_count"),
        "tile_backend": str(tb),
        "split_nodes": staging.get("split_nodes"),
        "runner_args": staging.get("runner_args"),
    }


def _output_signatures(report: Dict[str, Any], phase: str) -> Optional[Dict[str, str]]:
    checks = report.get("checks") if isinstance(report.get("checks"), dict) else {}
    blk = checks.get(phase) if isinstance(checks.get(phase), dict) else {}
    outs = blk.get("outputs")
    if not isinstance(outs, list):
        return None
    sig: Dict[str, str] = {}
    for o in outs:
        if not isinstance(o, dict):
            return None
        name = o.get("name") or o.get("buffer")
        sha = o.get("sha256")
        if not name or not _is_sha256_hex(sha):
            return None
        sig[str(name)] = str(sha)
    return sig or None


def _outputs_diff(base: Dict[str, str], other: Dict[str, str]) -> List[Dict[str, str]]:
    diffs: List[Dict[str, str]] = []
    for name in sorted(set(base) | set(other)):
        if base.get(name) != other.get(name):
            diffs.append({"name": name, "base": str(base.get(name)),
                          "other": str(other.get(name))})
    return diffs


def _compact_mode_metric(blk: Dict[str, Any]) -> Dict[str, Any]:
    keys = (
        "ok", "fail_count", "max_abs", "max_rel", "max_ulp", "max_ulp_all",
        "max_ulp_nonzero", "finite_count", "nonfinite_count", "nan_ref",
        "nan_test", "inf_ref", "inf_test", "nan_mismatch", "inf_mismatch",
        "nonfinite_mismatch",
    )
    out = {k: blk.get(k) for k in keys if k in blk}
    tol = blk.get("tolerance")
    if isinstance(tol, dict):
        out["tolerance"] = {k: tol.get(k) for k in (
            "model", "precision", "gate", "atol", "rtol", "declared", "quantized")}
    return out


def validate_mode_report(report: Any, entry: Dict[str, Any], kind: str) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Validate one child E2E report against the frozen manifest entry.

    kind: "preflight" (E2E mode=local) or "device" (E2E mode=device).
    Returns (issues, info).  An empty issue list means the plan, phases,
    split parameters, local tolerance gate and (for device) device gate all
    match the frozen contract.
    """
    issues: List[Dict[str, Any]] = []
    info: Dict[str, Any] = {"kind": kind}
    if not isinstance(report, dict):
        return [{"code": "E_REPORT_BAD", "message": "child report is not a JSON object"}], info
    exp_mode = "local" if kind == "preflight" else "device"
    if report.get("mode") != exp_mode:
        issues.append({"code": "E_REPORT_MODE",
                       "message": "expected mode=%s got %r" % (exp_mode, report.get("mode"))})
    if report.get("status") != "pass" or report.get("ok") is not True:
        bcs = [b.get("code") for b in (report.get("blockers") or []) if isinstance(b, dict)]
        issues.append({"code": "E_REPORT_NOT_PASS",
                       "message": "status=%r ok=%r blockers=%s" % (
                           report.get("status"), report.get("ok"), bcs)})
    checks = report.get("checks") if isinstance(report.get("checks"), dict) else {}
    pf = _report_plan_fields(report)
    info["plan_sha256"] = pf.get("plan_sha256")
    info["plan_bytes"] = pf.get("plan_bytes")
    info["plan_nodes"] = pf.get("plan_nodes")
    info["tile_backend"] = pf.get("tile_backend")
    info["split_nodes"] = pf.get("split_nodes")
    info["runner_args"] = pf.get("runner_args")
    if pf.get("plan_sha256") != entry.get("plan_sha256"):
        issues.append({"code": "E_PLAN_SHA_MISMATCH",
                       "message": "got %r expected %r" % (
                           pf.get("plan_sha256"), entry.get("plan_sha256"))})
    if pf.get("plan_bytes") != entry.get("plan_bytes"):
        issues.append({"code": "E_PLAN_BYTES_MISMATCH",
                       "message": "got %r expected %r" % (
                           pf.get("plan_bytes"), entry.get("plan_bytes"))})
    if pf.get("plan_nodes") != entry.get("plan_nodes"):
        issues.append({"code": "E_PLAN_NODES_MISMATCH",
                       "message": "got %r expected %r" % (
                           pf.get("plan_nodes"), entry.get("plan_nodes"))})
    if pf.get("tile_backend") != entry.get("tile_backend"):
        issues.append({"code": "E_TILE_BACKEND_MISMATCH",
                       "message": "got %r expected %r" % (
                           pf.get("tile_backend"), entry.get("tile_backend"))})
    exp_split = _split_nodes_from_args(entry.get("runner_args"))
    got_split = int(pf.get("split_nodes") or 0)
    if got_split != exp_split:
        issues.append({"code": "E_SPLIT_NODES_MISMATCH",
                       "message": "got %r expected %r" % (got_split, exp_split)})
    rargs = pf.get("runner_args") if isinstance(pf.get("runner_args"), list) else []
    if exp_split > 0:
        if "--split-nodes" not in rargs or str(exp_split) not in rargs or "--no-inspect" not in rargs:
            issues.append({"code": "E_RUNNER_ARGS_MISMATCH",
                           "message": "expected split=%d/--no-inspect in runner_args=%r" % (
                               exp_split, rargs)})
    elif "--split-nodes" in rargs:
        issues.append({"code": "E_RUNNER_ARGS_MISMATCH",
                       "message": "unexpected --split-nodes in runner_args=%r" % (rargs,)})
    for phase in ("compile", "local", "guard", "staging"):
        blk = checks.get(phase)
        if not isinstance(blk, dict) or blk.get("ok") is not True:
            issues.append({"code": "E_PHASE_NOT_OK",
                           "message": "%s.ok is not True" % phase})
    if kind == "device":
        blk = checks.get("device")
        if not isinstance(blk, dict) or blk.get("ok") is not True or blk.get("ran") is not True:
            issues.append({"code": "E_DEVICE_NOT_OK",
                           "message": "checks.device ran=%r ok=%r" % (
                               (blk or {}).get("ran"), (blk or {}).get("ok"))})
    else:
        dev = checks.get("device") if isinstance(checks.get("device"), dict) else {}
        if dev.get("ran") is True:
            issues.append({"code": "E_PREFLIGHT_RA_DEVICE",
                           "message": "local preflight unexpectedly ran device"})
    local = checks.get("local") if isinstance(checks.get("local"), dict) else {}
    guard = checks.get("guard") if isinstance(checks.get("guard"), dict) else {}
    staging = checks.get("staging") if isinstance(checks.get("staging"), dict) else {}
    comp = checks.get("compile") if isinstance(checks.get("compile"), dict) else {}
    dev = checks.get("device") if isinstance(checks.get("device"), dict) else {}
    if local.get("fail_count") != 0:
        issues.append({"code": "E_LOCAL_FAIL_COUNT",
                       "message": "local fail_count=%r != 0" % (local.get("fail_count"),)})
    for k in ("nan_mismatch", "inf_mismatch", "nonfinite_mismatch"):
        if local.get(k, 0) not in (0, None):
            issues.append({"code": "E_LOCAL_NONFINITE",
                           "message": "local %s=%r" % (k, local.get(k))})
    if guard.get("errors_total", 0) not in (0, None):
        issues.append({"code": "E_GUARD_ERRORS",
                       "message": "guard errors_total=%r" % (guard.get("errors_total"),)})
    if guard.get("missing_count", 0) not in (0, None):
        issues.append({"code": "E_GUARD_MISSING",
                       "message": "guard missing_count=%r" % (guard.get("missing_count"),)})
    if staging.get("missing_elfs"):
        issues.append({"code": "E_STAGING_MISSING_ELFS",
                       "message": "staging missing_elfs=%r" % (staging.get("missing_elfs"),)})
    if kind == "device":
        if dev.get("rc") != 0:
            issues.append({"code": "E_DEVICE_RC", "message": "device rc=%r" % (dev.get("rc"),)})
        if dev.get("timeout") is True:
            issues.append({"code": "E_DEVICE_TIMEOUT", "message": "device timeout=True"})
        devcmp = dev.get("compare") if isinstance(dev.get("compare"), dict) else {}
        if devcmp:
            if devcmp.get("pass") is not True:
                issues.append({"code": "E_DEVICE_COMPARE_NOT_PASS",
                               "message": "device compare.pass=%r" % (devcmp.get("pass"),)})
            if devcmp.get("fail_count") != 0:
                issues.append({"code": "E_DEVICE_FAIL_COUNT",
                               "message": "device fail_count=%r" % (devcmp.get("fail_count"),)})
            for k in ("nan_mismatch", "inf_mismatch", "nonfinite_mismatch"):
                if devcmp.get(k, 0) not in (0, None):
                    issues.append({"code": "E_DEVICE_NONFINITE",
                                   "message": "device %s=%r" % (k, devcmp.get(k))})
        else:
            if dev.get("fail_count") not in (None, 0):
                issues.append({"code": "E_DEVICE_FAIL_COUNT",
                               "message": "device fail_count=%r" % (dev.get("fail_count"),)})
    local_sig = _output_signatures(report, "local")
    device_sig = _output_signatures(report, "device") if kind == "device" else None
    if local_sig is None:
        issues.append({"code": "E_LOCAL_OUTPUTS_MISSING",
                       "message": "checks.local.outputs missing/incomplete"})
    if kind == "device" and device_sig is None:
        issues.append({"code": "E_DEVICE_OUTPUTS_MISSING",
                       "message": "checks.device.outputs missing/incomplete"})
    tol = report.get("tolerance") if isinstance(report.get("tolerance"), dict) else {}
    info["tolerance"] = {k: tol.get(k) for k in (
        "schema", "model", "precision", "gate", "atol", "rtol", "declared", "quantized")}
    info["local_outputs"] = local_sig or {}
    info["device_outputs"] = device_sig or {}
    info["local"] = _compact_mode_metric(local)
    if kind == "device":
        info["device"] = _compact_mode_metric(dev)
        if isinstance(dev.get("compare"), dict):
            info["device"]["compare"] = _compact_mode_metric(dev["compare"])
    info["guard"] = {
        "ok": guard.get("ok"), "errors_total": guard.get("errors_total"),
        "warnings_total": guard.get("warnings_total"),
        "waived": ((guard.get("counts") or {}).get("waived")
                   if isinstance(guard.get("counts"), dict) else None),
    }
    info["compile_ms"] = comp.get("elapsed_ms")
    info["tile_elf"] = report.get("tile_elf") or comp.get("tile_elf")
    info["blockers"] = [
        {"stage": b.get("stage"), "code": b.get("code"), "message": Q4._tail(b.get("message"), 400)}
        for b in (report.get("blockers") or []) if isinstance(b, dict)
    ]
    return issues, info


def _p4_base_reference(model_id: str, entry: Dict[str, Any], reports_dir: str) -> Dict[str, Any]:
    """Read the P4 M1 device PASS report and verify it matches this plan."""
    path = os.path.join(os.path.abspath(reports_dir), "m1_%s.json" % model_id)
    out: Dict[str, Any] = {"valid": False, "report_path": path, "reason": None}
    if not os.path.isfile(path):
        out["reason"] = "missing"
        return out
    try:
        rep = _read_json(path)
        rsha = _sha256_file(path)
    except Exception as exc:
        out["reason"] = "%s: %s" % (type(exc).__name__, exc)
        return out
    if not isinstance(rep, dict):
        out["reason"] = "not a JSON object"
        return out
    if rep.get("mode") != "device" or rep.get("status") != "pass" or rep.get("ok") is not True:
        out["reason"] = "not a device PASS report (mode=%r status=%r ok=%r)" % (
            rep.get("mode"), rep.get("status"), rep.get("ok"))
        return out
    pf = _report_plan_fields(rep)
    if pf.get("plan_sha256") != entry.get("plan_sha256"):
        out["reason"] = "plan sha mismatch (report=%r entry=%r)" % (
            pf.get("plan_sha256"), entry.get("plan_sha256"))
        return out
    if pf.get("plan_bytes") != entry.get("plan_bytes"):
        out["reason"] = "plan bytes mismatch (report=%r entry=%r)" % (
            pf.get("plan_bytes"), entry.get("plan_bytes"))
        return out
    if pf.get("tile_backend") != entry.get("tile_backend"):
        out["reason"] = "tile_backend mismatch (report=%r entry=%r)" % (
            pf.get("tile_backend"), entry.get("tile_backend"))
        return out
    checks = rep.get("checks") if isinstance(rep.get("checks"), dict) else {}
    dev = checks.get("device") if isinstance(checks.get("device"), dict) else {}
    if dev.get("ran") is not True or dev.get("ok") is not True:
        out["reason"] = "P4 checks.device not ok"
        return out
    out.update({
        "valid": True,
        "report_sha256": rsha,
        "plan_sha256": pf.get("plan_sha256"),
        "plan_bytes": pf.get("plan_bytes"),
        "tile_backend": pf.get("tile_backend"),
        "generated_at": rep.get("generated_at"),
        "device_outputs": _output_signatures(rep, "device") or {},
        "local_outputs": _output_signatures(rep, "local") or {},
        "device_rc": dev.get("rc"),
        "device_elapsed_s": dev.get("elapsed_s"),
    })
    return out


# ---------------------------------------------------------------------------
# Plan construction (safe/read-only; never invokes adb or a compiler)
# ---------------------------------------------------------------------------

def build_plan(*, manifest_path: str = DEFAULT_MANIFEST,
               models: Any = None, modes: Any = None,
               reports_dir: str = DEFAULT_REPORTS_DIR,
               models_dir: str = DEFAULT_MODELS_DIR,
               out_dir: Optional[str] = None, run_ts: Optional[str] = None,
               snapshot_path: Optional[str] = None, snapshot_root: str = ROOT,
               timeout: int = DEFAULT_TIMEOUT,
               local_timeout: int = DEFAULT_LOCAL_TIMEOUT,
               host_grace: int = DEFAULT_HOST_GRACE,
               adb: Optional[str] = None, serial: Optional[str] = None,
               runner: Optional[str] = None, remote_root: Optional[str] = None,
               py: Optional[str] = None,
               skip_p4_tileir_base: bool = True,
               require_snapshot: bool = False) -> Dict[str, Any]:
    ts = run_ts or datetime.now().strftime("%Y%m%d_%H%M%S")
    out_abs = os.path.abspath(out_dir or ("/tmp/xmnpu_p3_queue_%s" % ts))
    reports_abs = os.path.abspath(reports_dir)
    models_abs = os.path.abspath(models_dir)
    blockers: List[Dict[str, Any]] = []
    warnings: List[Dict[str, Any]] = []

    try:
        sel_models = parse_selected_models(models)
    except Exception as exc:
        sel_models = list(DEFAULT_MODELS)
        blockers.append(_blocker("E_MODEL_SELECTION", str(exc), "selection"))
    try:
        sel_modes = parse_selected_modes(modes)
    except Exception as exc:
        sel_modes = list(DEFAULT_MODES)
        blockers.append(_blocker("E_MODE_SELECTION", str(exc), "selection"))

    manifest: Dict[str, Any] = {}
    manifest_issues: List[Dict[str, Any]] = []
    manifest_sha: Optional[str] = None
    manifest_abs = os.path.abspath(manifest_path)
    try:
        manifest_sha = _sha256_file(manifest_abs)
        raw = _read_json(manifest_abs)
        if not isinstance(raw, dict):
            manifest_issues.append(_blocker(
                "E_MANIFEST_BAD", "manifest is not a JSON object", "manifest"))
        else:
            manifest = raw
    except Exception as exc:
        manifest_issues.append(_blocker(
            "E_MANIFEST_READ", "%s: %s" % (type(exc).__name__, exc), "manifest"))
    blockers.extend(manifest_issues)
    if manifest and manifest.get("schema") != MANIFEST_SCHEMA:
        blockers.append(_blocker(
            "E_MANIFEST_SCHEMA", "expected %r got %r" % (
                MANIFEST_SCHEMA, manifest.get("schema")), "manifest"))
    if manifest and not isinstance(manifest.get("models"), dict):
        blockers.append(_blocker(
            "E_MANIFEST_MODELS", "manifest.models is not an object", "manifest"))

    # Snapshot verification (dry-run may omit; device mode requires it).
    snapshot_info: Optional[Dict[str, Any]] = None
    if snapshot_path:
        try:
            sfiles = Q4.load_snapshot(snapshot_path, snapshot_root)
            sv = Q4.verify_snapshot(sfiles, snapshot_root)
            snapshot_info = {
                "file": os.path.abspath(snapshot_path),
                "sha256": _sha256_file(snapshot_path),
                "files_count": len(sfiles),
                "verify": sv,
                "ok": bool(sv.get("ok")),
            }
            if not sv.get("ok"):
                blockers.append(_blocker(
                    "E_SNAPSHOT_MISMATCH",
                    "snapshot mismatch at plan time: missing=%s changed=%s" % (
                        sv.get("missing_count"), sv.get("changed_count")),
                    "snapshot"))
        except Exception as exc:
            snapshot_info = {
                "file": os.path.abspath(snapshot_path),
                "sha256": None, "files_count": 0, "verify": {},
                "ok": False, "error": "%s: %s" % (type(exc).__name__, exc),
            }
            blockers.append(_blocker(
                "E_SNAPSHOT_BAD", "%s: %s" % (type(exc).__name__, exc), "snapshot"))
    elif require_snapshot:
        blockers.append(_blocker(
            "E_SNAPSHOT_REQUIRED", "device execution requires --snapshot", "snapshot"))
    else:
        warnings.append({
            "code": "SNAPSHOT_NOT_PROVIDED",
            "message": "dry-run without --snapshot; no frozen files verified",
        })

    if manifest and isinstance(manifest.get("models"), dict):
        bitwise_without_base = [
            m for m in sel_models
            if m in manifest["models"]
            and any(
                isinstance(manifest["models"][m].get("modes"), dict)
                and isinstance((manifest["models"][m]["modes"].get(mode) or {}).get("bitwise_expectation"), str)
                and (manifest["models"][m]["modes"].get(mode) or {}).get("bitwise_expectation") == "bitwise"
                for mode in sel_modes if mode != "base")
        ]
        if "base" not in sel_modes and bitwise_without_base:
            blockers.append(_blocker(
                "E_BITWISE_BASE_REQUIRED",
                "selected bitwise modes require base in --modes (models: %s)" % (
                    ",".join(bitwise_without_base)),
                "selection"))

    plan_models: List[Dict[str, Any]] = []
    m_tables = manifest.get("models") if isinstance(manifest.get("models"), dict) else {}
    for mi, mid in enumerate(sel_models):
        mpath = os.path.join(models_abs, "%s.onnx" % mid)
        m_entry: Dict[str, Any] = {
            "id": mid, "order": mi, "model_path": mpath,
            "model_sha256": None, "tile_backend": None, "modes": [],
        }
        if not os.path.isfile(mpath):
            blockers.append(_blocker(
                "E_MODEL_MISSING", "prepared model missing: %s" % mpath,
                "model", model=mid))
        else:
            m_entry["model_sha256"] = _sha256_file(mpath)
        mm = m_tables.get(mid)
        if not isinstance(mm, dict):
            blockers.append(_blocker(
                "E_MANIFEST_MODEL_MISSING", "model %r absent from manifest" % mid,
                "manifest", model=mid))
            plan_models.append(m_entry)
            continue
        mtop_tb = mm.get("tile_backend") or manifest.get("tile_backend") or "auto"
        m_entry["tile_backend"] = mtop_tb
        modes_map = mm.get("modes") if isinstance(mm.get("modes"), dict) else {}
        for mode in sel_modes:
            e = modes_map.get(mode)
            if not isinstance(e, dict):
                blockers.append(_blocker(
                    "E_MANIFEST_MODE_MISSING", "mode %s/%s absent from manifest" % (mid, mode),
                    "manifest", model=mid, mode=mode))
                continue
            me: Dict[str, Any] = {
                "model": mid, "mode": mode,
                "plan_sha256": e.get("plan_sha256"),
                "plan_bytes": e.get("plan_bytes"),
                "plan_nodes": e.get("plan_nodes"),
                "plan_buf_bytes": e.get("plan_buf_bytes"),
                "runner_args": list(e.get("runner_args") or []) if isinstance(e.get("runner_args"), list) else e.get("runner_args"),
                "tile_backend": e.get("tile_backend") or mtop_tb,
                "bitwise_expectation": e.get("bitwise_expectation"),
                "compile_kwargs": None,
                "device_skip": False,
                "device_skip_reason": None,
                "p4_reference": None,
                "preflight_timeout_s": int(local_timeout),
                "runner_timeout_s": int(timeout),
                "host_timeout_s": int(timeout) + int(host_grace),
            }
            if e.get("status") not in ("ok", "pass"):
                blockers.append(_blocker(
                    "E_MANIFEST_MODE_STATUS", "mode %s/%s status=%r" % (
                        mid, mode, e.get("status")), "manifest", model=mid, mode=mode))
            if not _is_sha256_hex(me.get("plan_sha256")):
                blockers.append(_blocker(
                    "E_MANIFEST_PLAN_SHA", "mode %s/%s plan_sha256 invalid" % (mid, mode),
                    "manifest", model=mid, mode=mode))
            if not isinstance(me.get("plan_bytes"), int) or me["plan_bytes"] <= 0:
                blockers.append(_blocker(
                    "E_MANIFEST_PLAN_BYTES", "mode %s/%s plan_bytes invalid" % (mid, mode),
                    "manifest", model=mid, mode=mode))
            if not isinstance(me.get("plan_nodes"), int) or me["plan_nodes"] <= 0:
                blockers.append(_blocker(
                    "E_MANIFEST_PLAN_NODES", "mode %s/%s plan_nodes invalid" % (mid, mode),
                    "manifest", model=mid, mode=mode))
            if me.get("tile_backend") not in ("off", "tileir"):
                blockers.append(_blocker(
                    "E_MANIFEST_TILE_BACKEND", "mode %s/%s tile_backend=%r" % (
                        mid, mode, me.get("tile_backend")),
                    "manifest", model=mid, mode=mode))
            bwe = me.get("bitwise_expectation")
            if bwe not in ("bitwise", "non_bitwise_allowed"):
                blockers.append(_blocker(
                    "E_MANIFEST_BITWISE_EXPECTATION",
                    "mode %s/%s bitwise_expectation=%r" % (mid, mode, bwe),
                    "manifest", model=mid, mode=mode))
            if mode == "base" and bwe not in (None, "bitwise"):
                blockers.append(_blocker(
                    "E_MANIFEST_BASE_BITWISE",
                    "base mode %s must be bitwise, got %r" % (mid, bwe),
                    "manifest", model=mid, mode=mode))
            ra_ok, ra_why = _runner_args_valid(me.get("runner_args"))
            if not ra_ok:
                blockers.append(_blocker(
                    "E_MANIFEST_RUNNER_ARGS", "mode %s/%s: %s" % (mid, mode, ra_why),
                    "manifest", model=mid, mode=mode))
            me["split_nodes"] = _split_nodes_from_args(me.get("runner_args"))
            try:
                me["compile_kwargs"] = mode_compile_kwargs(mode)
            except Exception as exc:
                blockers.append(_blocker(
                    "E_MODE_COMPILE_SPEC", "mode %s/%s compile flags: %s" % (
                        mid, mode, exc), "manifest", model=mid, mode=mode))
            if (skip_p4_tileir_base and mode == "base" and me["tile_backend"] == "tileir"):
                ref = _p4_base_reference(mid, me, reports_abs)
                if ref.get("valid"):
                    me["device_skip"] = True
                    me["device_skip_reason"] = "p4_tileir_base_verified"
                    me["p4_reference"] = ref
                else:
                    warnings.append({
                        "code": "P4_BASE_REFERENCE_UNAVAILABLE",
                        "message": "tileir base %s will run on device: %s" % (
                            mid, ref.get("reason")),
                        "model": mid, "mode": mode,
                    })
            elif skip_p4_tileir_base and mode == "base" and me["tile_backend"] != "tileir":
                # Document why the base is intentionally repeated for off plans.
                warnings.append({
                    "code": "P4_BASE_REPEAT",
                    "message": "off base %s is included in the P3 queue (tileir base is the only P4-skip case)" % mid,
                    "model": mid, "mode": mode,
                })
            m_entry["modes"].append(me)
        plan_models.append(m_entry)

    skipped = [
        {"model": m["id"], "mode": me["mode"], "reason": me["device_skip_reason"]}
        for m in plan_models for me in m["modes"] if me.get("device_skip")
    ]
    p4_refs = [
        {"model": m["id"], "mode": me["mode"],
         "report_path": (me.get("p4_reference") or {}).get("report_path"),
         "plan_sha256": (me.get("p4_reference") or {}).get("plan_sha256"),
         "tile_backend": (me.get("p4_reference") or {}).get("tile_backend")}
        for m in plan_models for me in m["modes"] if me.get("device_skip")
    ]
    planned_steps = sum(len(m["modes"]) for m in plan_models)
    planned_devices = sum(1 for m in plan_models for me in m["modes"] if not me.get("device_skip"))
    summary = {
        "ready": not blockers,
        "models": sel_models,
        "modes": sel_modes,
        "planned_models": len(plan_models),
        "planned_steps": planned_steps,
        "planned_preflights": planned_steps,
        "planned_device_runs": planned_devices,
        "skipped_device_runs": len(skipped),
        "skipped": skipped,
        "p4_base_references": p4_refs,
        "blockers": blockers,
        "warnings": warnings,
    }
    return {
        "schema": SCHEMA, "tool": TOOL, "version": VERSION,
        "kind": "plan", "generated_at": _utc_now(),
        "run_ts": ts, "out_dir": out_abs,
        "manifest": {
            "path": manifest_abs, "sha256": manifest_sha,
            "schema": manifest.get("schema") if isinstance(manifest, dict) else None,
            "generated_at": manifest.get("generated_at") if isinstance(manifest, dict) else None,
            "file_sha256": _sha256_file(manifest_abs) if os.path.isfile(manifest_abs) else None,
        },
        "reports_dir": reports_abs, "models_dir": models_abs,
        "snapshot": snapshot_info, "snapshot_root": os.path.abspath(snapshot_root),
        "timeout_s": int(timeout), "local_timeout_s": int(local_timeout),
        "host_grace_s": int(host_grace),
        "adb": adb or Q4.DEFAULT_ADB, "serial": serial or Q4.DEFAULT_SERIAL,
        "runner": runner, "remote_root": remote_root, "py": py or sys.executable,
        "models": plan_models, "summary": summary,
    }


# ---------------------------------------------------------------------------
# Child execution (fresh process; reuses E2E compile/local/guard/staging/device)
# ---------------------------------------------------------------------------

def _child_argv(plan: Dict[str, Any], mid: str, entry: Dict[str, Any],
                kind: str, work_dir: str) -> List[str]:
    argv = [
        str(plan.get("py") or sys.executable),
        os.path.abspath(__file__),
        "--_child-run",
        "--_model", mid,
        "--_mode", entry["mode"],
        "--_step-kind", kind,
        "--_work-dir", os.path.abspath(work_dir),
        "--_tile-backend", entry["tile_backend"],
        "--_timeout", str(int(entry.get("runner_timeout_s") or plan.get("timeout_s") or DEFAULT_TIMEOUT)),
    ]
    if plan.get("adb"):
        argv += ["--_adb", str(plan["adb"])]
    if plan.get("serial"):
        argv += ["--_serial", str(plan["serial"])]
    if plan.get("runner"):
        argv += ["--_runner", str(plan["runner"])]
    if plan.get("remote_root"):
        argv += ["--_remote-root", str(plan["remote_root"])]
    return argv


def _child_main(args: argparse.Namespace) -> int:
    import xmnpu_compile as XC
    import xmnpu_e2e_model as EM
    mode = str(args._mode)
    kind = str(args._step_kind)
    if kind not in ("local", "device"):
        raise SystemExit("bad --_step-kind %r" % (kind,))
    kwargs = mode_compile_kwargs(mode)
    orig = XC.compile_model

    def _patched_compile(model_path: str, **kw: Any) -> Any:
        kw.update(kwargs)
        kw["tile_backend"] = str(args._tile_backend)
        return orig(model_path, **kw)

    XC.compile_model = _patched_compile
    work_dir = os.path.abspath(args._work_dir)
    os.makedirs(work_dir, exist_ok=True)
    case = EM.default_case(str(args._model))
    report = EM.run_case(
        case,
        mode=("device" if kind == "device" else "local"),
        precision=None,
        strict_ulp=False,
        work_dir=work_dir,
        report_dir=None,
        write_report=False,
        adb=args._adb,
        serial=args._serial,
        timeout=int(args._timeout),
        remote_root=args._remote_root or EM.DEFAULT_REMOTE_ROOT,
        runner=args._runner or EM.DEFAULT_RUNNER,
        tile_backend=str(args._tile_backend),
        # The P3 queue selects extended models (e.g. densenet121) explicitly
        # in its reviewed manifest and lead-approved device window; E2E keeps
        # its default local-only guard, so the parent queue must opt in for
        # the device child only.
        allow_extended_device=(kind == "device"),
    )
    meta = {
        "tool": TOOL, "version": VERSION, "model": args._model,
        "mode": mode, "step_kind": kind, "tile_backend": args._tile_backend,
        "compile_kwargs": kwargs,
        "allow_extended_device": bool(kind == "device"),
        "report_status": report.get("status"),
        "report_ok": report.get("ok"), "generated_at": _utc_now(),
    }
    _write_json(os.path.join(work_dir, "p3_child_meta.json"), meta)
    return 0 if (report.get("status") == "pass" and report.get("ok") is True) else 1


# ---------------------------------------------------------------------------
# Guarded device execution
# ---------------------------------------------------------------------------

def _new_result(plan: Dict[str, Any]) -> Dict[str, Any]:
    out_dir = os.path.abspath(plan.get("out_dir") or "/tmp/xmnpu_p3_queue_unknown")
    return {
        "schema": SCHEMA, "tool": TOOL, "version": VERSION,
        "kind": "device", "mode": "device", "device_access": True,
        "executed": False, "status": "running", "ok": False,
        "generated_at": _utc_now(), "started_at": _utc_now(), "finished_at": None,
        "run_ts": plan.get("run_ts"), "out_dir": out_dir,
        "plan_summary": plan.get("summary"),
        "manifest": plan.get("manifest"),
        "reports_dir": plan.get("reports_dir"),
        "snapshot": plan.get("snapshot"),
        "adb": plan.get("adb"), "serial": plan.get("serial"),
        "runner": plan.get("runner"), "remote_root": plan.get("remote_root"),
        "health": [], "snapshot_checks": [], "steps": [],
        "bitwise_stats": {"local_checks": 0, "local_mismatches": 0,
                          "device_checks": 0, "device_mismatches": 0},
        "blockers": [], "warnings": list((plan.get("summary") or {}).get("warnings") or []),
        "summary": {}, "report_path": None, "results_path": None,
    }


def _health_entry(label: str, h: Dict[str, Any],
                  issues: Optional[List[str]] = None) -> Dict[str, Any]:
    entry = {
        "label": label, "ok": bool(h.get("ok")), "reason": h.get("reason"),
        "checked_at": h.get("checked_at"), "boot_id": h.get("boot_id"),
        "root_uid_0": h.get("root_uid_0"), "uptime_s": h.get("uptime_s"),
        "mem_avail_kb": h.get("mem_avail_kb"),
        "fsr4_npu_rc": h.get("fsr4_npu_rc"),
    }
    if issues is not None:
        entry["issues"] = list(issues)
    return entry


def _summarize(plan: Dict[str, Any], result: Dict[str, Any]) -> Dict[str, Any]:
    steps = result.get("steps") or []
    attempted = [s for s in steps if s.get("status") in ("pass", "fail")]
    passed = [s for s in attempted if s.get("status") == "pass"]
    failed = [s for s in attempted if s.get("status") == "fail"]
    planned_keys = []
    for m in plan.get("models", []):
        for me in m.get("modes", []):
            planned_keys.append("%s/%s" % (m.get("id"), me.get("mode")))
    attempted_keys = {"%s/%s" % (s.get("model"), s.get("mode")) for s in attempted}
    remaining = [k for k in planned_keys if k not in attempted_keys]
    dev_runs = [
        s for s in attempted
        if isinstance(s.get("device"), dict) and s["device"].get("skipped") is not True
    ]
    skipped = [
        s for s in attempted
        if isinstance(s.get("device"), dict) and s["device"].get("skipped") is True
    ]
    return {
        "planned_steps": len(planned_keys),
        "attempted_steps": len(attempted),
        "passed_steps": len(passed),
        "failed_steps": len(failed),
        "passed": ["%s/%s" % (s.get("model"), s.get("mode")) for s in passed],
        "failed": ["%s/%s" % (s.get("model"), s.get("mode")) for s in failed],
        "remaining": remaining,
        "device_runs_attempted": len(dev_runs),
        "device_runs_passed": sum(1 for s in dev_runs if s.get("status") == "pass"),
        "device_runs_skipped": len(skipped),
        "bitwise": dict(result.get("bitwise_stats") or {}),
        "status": result.get("status"),
    }


def _select_report_path(plan: Dict[str, Any], report_path: Optional[str]) -> str:
    if report_path:
        p = os.path.abspath(report_path)
        if not os.path.basename(p).startswith("p3_device_"):
            raise ValueError("refusing report path not named p3_device_*: %s" % p)
        return p
    rdir = os.path.abspath(plan.get("reports_dir") or DEFAULT_REPORTS_DIR)
    base = os.path.join(rdir, "p3_device_%s.json" % (plan.get("run_ts") or "unknown"))
    p = base
    n = 2
    while os.path.exists(p):
        p = base[:-5] + "_%d.json" % n
        n += 1
    return p


def _finalize_result(plan: Dict[str, Any], result: Dict[str, Any],
                     out_dir: str, write_report: bool,
                     report_path: Optional[str]) -> Dict[str, Any]:
    result["finished_at"] = _utc_now()
    if result.get("status") not in ("pass", "blocked"):
        result["status"] = "fail"
    result["ok"] = result.get("status") == "pass"
    result["summary"] = _summarize(plan, result)
    result["results_path"] = os.path.join(out_dir, "results.json")
    _write_json(result["results_path"], result)
    if write_report and result.get("executed"):
        try:
            rp = _select_report_path(plan, report_path)
            result["report_path"] = rp
            _write_json(rp, result)
            _write_json(result["results_path"], result)
        except Exception as exc:
            result["warnings"].append({
                "code": "REPORT_WRITE_FAILED",
                "message": "%s: %s" % (type(exc).__name__, exc)})
            result["status"] = "fail"
            result["ok"] = False
            result["summary"] = _summarize(plan, result)
            _write_json(result["results_path"], result)
    return result


def run_queue(plan: Dict[str, Any], *, health_fn=None, command_runner=None,
              snapshot_root: Optional[str] = None, write_report: bool = True,
              report_path: Optional[str] = None) -> Dict[str, Any]:
    """Execute a ready v3 plan once; never retries, stops on first failure."""
    health_fn = health_fn or Q4.health_check
    command_runner = command_runner or Q4._run_cmd
    snap_root = snapshot_root or plan.get("snapshot_root") or ROOT
    out_dir = os.path.abspath(plan.get("out_dir") or "/tmp/xmnpu_p3_queue_unknown")
    os.makedirs(out_dir, exist_ok=True)
    result = _new_result(plan)
    if not (plan.get("summary") or {}).get("ready"):
        result["status"] = "blocked"
        result["ok"] = False
        result["blockers"] = list((plan.get("summary") or {}).get("blockers") or [])
        result["executed"] = False
        return _finalize_result(plan, result, out_dir, False, None)

    adb = plan.get("adb") or Q4.DEFAULT_ADB
    serial = plan.get("serial") or Q4.DEFAULT_SERIAL
    env = os.environ.copy()
    env["PYTHONHASHSEED"] = "0"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    os.makedirs(os.path.join(out_dir, "logs"), exist_ok=True)
    os.makedirs(os.path.join(out_dir, "work"), exist_ok=True)

    def _v(code: str, message: str) -> Dict[str, Any]:
        return {"code": code, "message": message}

    def _invoke_health() -> Dict[str, Any]:
        try:
            try:
                h = health_fn(adb, serial, timeout=15.0)
            except TypeError:
                h = health_fn(adb, serial)
            if not isinstance(h, dict):
                return {"ok": False, "reason": "health_fn returned non-dict",
                        "boot_id": None, "root_uid_0": False}
            return h
        except Exception as exc:
            return {"ok": False, "reason": "health_fn failed: %s: %s" % (
                type(exc).__name__, exc), "boot_id": None, "root_uid_0": False}

    # ---- frozen snapshot (checked before any adb call) ---------------------
    snap_file = (plan.get("snapshot") or {}).get("file")
    snap_map: Optional[Dict[str, str]] = None
    result["executed"] = True
    if not snap_file:
        result["blockers"].append(_blocker(
            "E_SNAPSHOT_REQUIRED", "no frozen snapshot in device plan", "snapshot"))
        result["status"] = "fail"
        return _finalize_result(plan, result, out_dir, write_report, report_path)
    try:
        snap_map = Q4.load_snapshot(snap_file, snap_root)
    except Exception as exc:
        result["blockers"].append(_blocker(
            "E_SNAPSHOT_BAD", "%s: %s" % (type(exc).__name__, exc), "snapshot"))
        result["status"] = "fail"
        return _finalize_result(plan, result, out_dir, write_report, report_path)

    def _check_snapshot(label: str) -> List[str]:
        v = Q4.verify_snapshot(snap_map or {}, snap_root)
        v["label"] = label
        result["snapshot_checks"].append(v)
        if not v.get("ok"):
            return ["snapshot mismatch (%s): missing=%s changed=%s" % (
                label, v.get("missing_count"), v.get("changed_count"))]
        return []

    s_issues = _check_snapshot("before_queue")
    if s_issues:
        result["blockers"].append(_blocker(
            "E_SNAPSHOT_MISMATCH", "; ".join(s_issues), "snapshot_before_queue"))
        result["status"] = "fail"
        return _finalize_result(plan, result, out_dir, write_report, report_path)

    # ---- baseline health ---------------------------------------------------
    h0 = _invoke_health()
    h0_issues: List[str] = []
    if h0.get("ok") is not True:
        h0_issues.append("health not ok: %s" % (h0.get("reason") or "unknown"))
    if not h0.get("boot_id"):
        h0_issues.append("boot_id missing")
    if h0.get("root_uid_0") is not True:
        h0_issues.append("root uid=0 missing")
    result["health"].append(_health_entry("before_queue", h0, h0_issues or None))
    if h0_issues:
        result["blockers"].append(_blocker(
            "E_HEALTH_BEFORE_QUEUE", "; ".join(h0_issues), "health_before_queue"))
        result["status"] = "fail"
        return _finalize_result(plan, result, out_dir, write_report, report_path)
    baseline_boot = h0.get("boot_id")

    def _check_health(label: str) -> List[str]:
        h = _invoke_health()
        issues = Q4.health_issues(h0, h, baseline_boot)
        result["health"].append(_health_entry(label, h, issues or None))
        return issues

    def _run_child(mid: str, mode: str, entry: Dict[str, Any], kind: str,
                   work_dir: str) -> Dict[str, Any]:
        os.makedirs(work_dir, exist_ok=True)
        Q4._safe_unlink(os.path.join(work_dir, "report.json"))
        Q4._safe_unlink(os.path.join(work_dir, "p3_child_meta.json"))
        argv = _child_argv(plan, mid, entry, kind, work_dir)
        timeout = float(entry.get("preflight_timeout_s") if kind == "local"
                        else entry.get("host_timeout_s", int(plan.get("timeout_s") or DEFAULT_TIMEOUT) + DEFAULT_HOST_GRACE))
        res = Q4._call_runner(command_runner, argv, timeout, env)
        log_path = os.path.join(out_dir, "logs", "%s.%s.%s.log" % (mid, mode, kind))
        Q4._write_log(log_path, argv, res)
        rpath = os.path.join(work_dir, "report.json")
        report = None
        rerr = None
        if os.path.isfile(rpath):
            try:
                report = _read_json(rpath)
            except Exception as exc:
                rerr = "%s: %s" % (type(exc).__name__, exc)
        meta = None
        mpath = os.path.join(work_dir, "p3_child_meta.json")
        if os.path.isfile(mpath):
            try:
                meta = _read_json(mpath)
            except Exception:
                meta = None
        return {"argv": argv, "host": res, "log_path": log_path,
                "work_dir": work_dir, "report_path": rpath,
                "report": report, "report_error": rerr, "meta": meta,
                "timeout_s": timeout}

    failed = False
    for model in plan.get("models", []):
        mid = str(model.get("id"))
        ctx: Dict[str, Any] = {
            "local_base": None, "device_base": None, "device_base_source": None,
        }
        for entry in model.get("modes", []):
            mode = str(entry.get("mode"))
            rec: Dict[str, Any] = {
                "model": mid, "mode": mode,
                "tile_backend": entry.get("tile_backend"),
                "compile_kwargs": entry.get("compile_kwargs"),
                "expected": {
                    "plan_sha256": entry.get("plan_sha256"),
                    "plan_bytes": entry.get("plan_bytes"),
                    "plan_nodes": entry.get("plan_nodes"),
                    "runner_args": entry.get("runner_args"),
                    "split_nodes": entry.get("split_nodes"),
                    "bitwise_expectation": entry.get("bitwise_expectation"),
                },
                "status": "running", "device_skipped": bool(entry.get("device_skip")),
            }
            result["steps"].append(rec)

            def _step_fail(code: str, message: str, stage: str,
                           issues: Optional[List[Dict[str, Any]]] = None) -> None:
                nonlocal failed
                failed = True
                rec["status"] = "fail"
                rec["failed_stage"] = stage
                rec["error"] = {"code": code, "message": message}
                if issues:
                    rec["issues"] = issues
                result["status"] = "fail"
                result["blockers"].append(_blocker(
                    code, message, stage, model=mid, mode=mode))
                try:
                    _write_json(os.path.join(out_dir, "results.json"), result)
                except Exception:
                    pass

            s_issues = _check_snapshot("before_%s_%s" % (mid, mode))
            rec["snapshot_before"] = result["snapshot_checks"][-1]
            if s_issues:
                _step_fail("E_SNAPSHOT_MISMATCH", "; ".join(s_issues), "snapshot_before_step")
                break
            h_issues = _check_health("before_%s_%s" % (mid, mode))
            rec["health_before"] = result["health"][-1]
            if h_issues:
                _step_fail("E_HEALTH_BEFORE_STEP", "; ".join(h_issues), "health_before_step")
                break

            # ---- fresh local preflight (compile + local + guard + staging) ----
            wl = os.path.join(out_dir, "work", mid, mode + "_local")
            lr = _run_child(mid, mode, entry, "local", wl)
            rec["preflight_log"] = lr["log_path"]
            rec["preflight_report_path"] = lr["report_path"]
            rec["preflight_work_dir"] = wl
            rec["preflight_host"] = {
                "rc": (lr["host"] or {}).get("rc"),
                "timeout": (lr["host"] or {}).get("timeout"),
                "elapsed_s": (lr["host"] or {}).get("elapsed_s"),
                "stderr_tail": Q4._tail((lr["host"] or {}).get("stderr"), 800),
                "log_path": lr["log_path"],
            }
            if lr.get("meta"):
                rec["child_meta_local"] = lr["meta"]
            loc_issues, loc_info = validate_mode_report(lr.get("report"), entry, "preflight")
            host = lr.get("host") or {}
            if host.get("rc") != 0 or host.get("timeout"):
                loc_issues.append(_v(
                    "E_PREFLIGHT_HOST",
                    "preflight host rc=%r timeout=%r stderr=%r" % (
                        host.get("rc"), host.get("timeout"),
                        Q4._tail(host.get("stderr"), 500))))
            if lr.get("report_error"):
                loc_issues.append(_v("E_PREFLIGHT_REPORT_READ", str(lr["report_error"])))
            rec["preflight"] = loc_info
            if loc_issues:
                _step_fail("E_PREFLIGHT_FAILED",
                           "preflight failed for %s/%s: %s" % (
                               mid, mode, [i["code"] for i in loc_issues]),
                           "preflight", loc_issues)
                break

            # ---- local bitwise contract vs base local output ----------------
            loc_sig = loc_info.get("local_outputs") or {}
            bwe = entry.get("bitwise_expectation")
            bw_rec: Dict[str, Any] = {"expectation": bwe}
            if mode == "base":
                ctx["local_base"] = loc_sig
                bw_rec["local"] = {"role": "base", "outputs": loc_sig}
            elif bwe == "bitwise":
                result["bitwise_stats"]["local_checks"] += 1
                base_sig = ctx.get("local_base")
                if not base_sig:
                    ow = _v("E_LOCAL_BITWISE_BASE_MISSING",
                            "base local outputs unavailable for bitwise comparison")
                    _step_fail(ow["code"], ow["message"], "bitwise_local")
                    break
                diffs = _outputs_diff(base_sig, loc_sig)
                if diffs:
                    result["bitwise_stats"]["local_mismatches"] += 1
                    bw_rec["local"] = {"ok": False, "diffs": diffs}
                    rec["bitwise"] = bw_rec
                    _step_fail("E_LOCAL_BITWISE_MISMATCH",
                               "local outputs not bitwise equal to base for %s/%s" % (
                                   mid, mode), "bitwise_local",
                               [{"code": "E_LOCAL_BITWISE_MISMATCH",
                                 "message": "diffs=%r" % (diffs,)}])
                    break
                bw_rec["local"] = {"ok": True, "outputs": loc_sig}
            else:
                bw_rec["local"] = {
                    "ok": None, "note": "non_bitwise_allowed; local golden tolerance gate passed",
                    "outputs": loc_sig,
                }
            rec["bitwise"] = bw_rec

            # ---- already P4-verified base: keep evidence, skip repeated device run
            if entry.get("device_skip"):
                ref = entry.get("p4_reference") or {}
                rec["device"] = {
                    "skipped": True,
                    "skip_reason": entry.get("device_skip_reason"),
                    "p4_reference": {
                        "report_path": ref.get("report_path"),
                        "report_sha256": ref.get("report_sha256"),
                        "plan_sha256": ref.get("plan_sha256"),
                        "plan_bytes": ref.get("plan_bytes"),
                        "tile_backend": ref.get("tile_backend"),
                        "generated_at": ref.get("generated_at"),
                        "device_rc": ref.get("device_rc"),
                        "device_elapsed_s": ref.get("device_elapsed_s"),
                        "device_outputs": ref.get("device_outputs") or {},
                    },
                }
                if mode == "base":
                    if ref.get("device_outputs"):
                        ctx["device_base"] = ref.get("device_outputs")
                        ctx["device_base_source"] = "p4_main_report"
                    else:
                        result["warnings"].append({
                            "code": "P4_BASE_OUTPUTS_MISSING",
                            "message": "P4 report for %s has no device outputs; bitwise device comparison unavailable" % mid,
                        })
                rec["status"] = "pass"
                rec["passed_stages"] = ["preflight", "device_skipped_p4_verified"]
                try:
                    _write_json(os.path.join(out_dir, "results.json"), result)
                except Exception:
                    pass
                continue

            # ---- device run: snapshot/health before, run once, validate, health after
            s_issues = _check_snapshot("before_device_%s_%s" % (mid, mode))
            rec["snapshot_before_device"] = result["snapshot_checks"][-1]
            if s_issues:
                _step_fail("E_SNAPSHOT_MISMATCH", "; ".join(s_issues), "snapshot_before_device")
                break
            h_issues = _check_health("before_device_%s_%s" % (mid, mode))
            rec["health_before_device"] = result["health"][-1]
            if h_issues:
                _step_fail("E_HEALTH_BEFORE_DEVICE", "; ".join(h_issues), "health_before_device")
                break
            wd = os.path.join(out_dir, "work", mid, mode + "_device")
            dr = _run_child(mid, mode, entry, "device", wd)
            rec["device_log"] = dr["log_path"]
            rec["device_report_path"] = dr["report_path"]
            rec["device_work_dir"] = wd
            rec["device_host"] = {
                "rc": (dr["host"] or {}).get("rc"),
                "timeout": (dr["host"] or {}).get("timeout"),
                "elapsed_s": (dr["host"] or {}).get("elapsed_s"),
                "stderr_tail": Q4._tail((dr["host"] or {}).get("stderr"), 800),
                "log_path": dr["log_path"],
            }
            if dr.get("meta"):
                rec["child_meta_device"] = dr["meta"]
            dev_issues, dev_info = validate_mode_report(dr.get("report"), entry, "device")
            host = dr.get("host") or {}
            if host.get("rc") != 0 or host.get("timeout"):
                dev_issues.append(_v(
                    "E_DEVICE_HOST",
                    "device host rc=%r timeout=%r stderr=%r" % (
                        host.get("rc"), host.get("timeout"),
                        Q4._tail(host.get("stderr"), 500))))
            if dr.get("report_error"):
                dev_issues.append(_v("E_DEVICE_REPORT_READ", str(dr["report_error"])))
            rec["device"] = dev_info
            if dev_issues:
                # Health after even a failed attempt if a device process ran.
                _check_health("after_device_fail_%s_%s" % (mid, mode))
                _step_fail("E_DEVICE_FAILED",
                           "device failed for %s/%s: %s" % (
                               mid, mode, [i["code"] for i in dev_issues]),
                           "device", dev_issues)
                break

            # ---- device bitwise contract vs base device output ----------------
            dev_sig = dev_info.get("device_outputs") or {}
            if mode == "base":
                ctx["device_base"] = dev_sig
                ctx["device_base_source"] = "p3_device"
                bw_rec["device"] = {"role": "base", "outputs": dev_sig}
            elif bwe == "bitwise":
                result["bitwise_stats"]["device_checks"] += 1
                base_sig = ctx.get("device_base")
                if not base_sig:
                    result["warnings"].append({
                        "code": "P3_DEVICE_BITWISE_BASE_MISSING",
                        "message": "base device outputs unavailable for %s/%s bitwise comparison" % (mid, mode),
                    })
                    bw_rec["device"] = {"ok": None, "note": "base device outputs unavailable"}
                else:
                    diffs = _outputs_diff(base_sig, dev_sig)
                    if diffs:
                        result["bitwise_stats"]["device_mismatches"] += 1
                        bw_rec["device"] = {"ok": False, "diffs": diffs,
                                            "base_source": ctx.get("device_base_source")}
                        rec["status"] = "fail"
                        failed = True
                        result["blockers"].append(_blocker(
                            "E_DEVICE_BITWISE_MISMATCH",
                            "device outputs not bitwise equal to base for %s/%s" % (mid, mode),
                            "bitwise_device", model=mid, mode=mode))
                        rec["failed_stage"] = "bitwise_device"
                        rec["error"] = {"code": "E_DEVICE_BITWISE_MISMATCH",
                                        "message": "diffs=%r" % (diffs,)}
                        break
                    bw_rec["device"] = {"ok": True, "outputs": dev_sig,
                                        "base_source": ctx.get("device_base_source")}
            else:
                bw_rec["device"] = {
                    "ok": None, "note": "non_bitwise_allowed; device golden tolerance gate passed",
                    "outputs": dev_sig,
                }
            rec["bitwise"] = bw_rec

            # ---- health/snapshot after a successful device run ---------------
            h_issues = _check_health("after_device_%s_%s" % (mid, mode))
            rec["health_after_device"] = result["health"][-1]
            if h_issues:
                _step_fail("E_HEALTH_AFTER_DEVICE", "; ".join(h_issues), "health_after_device")
                break
            s_issues = _check_snapshot("after_device_%s_%s" % (mid, mode))
            rec["snapshot_after_device"] = result["snapshot_checks"][-1]
            if s_issues:
                _step_fail("E_SNAPSHOT_MISMATCH", "; ".join(s_issues), "snapshot_after_device")
                break
            rec["status"] = "pass"
            rec["passed_stages"] = ["preflight", "device"]
            try:
                _write_json(os.path.join(out_dir, "results.json"), result)
            except Exception:
                pass
        if failed:
            break

    # ---- health/snapshot after queue (even after a failed step) --------------
    if not failed:
        h_issues = _check_health("after_queue")
        if h_issues:
            failed = True
            result["blockers"].append(_blocker(
                "E_HEALTH_AFTER_QUEUE", "; ".join(h_issues), "health_after_queue"))
    s_issues = _check_snapshot("after_queue")
    if s_issues:
        failed = True
        result["blockers"].append(_blocker(
            "E_SNAPSHOT_MISMATCH", "; ".join(s_issues), "snapshot_after_queue"))
    result["status"] = "fail" if failed else "pass"
    return _finalize_result(plan, result, out_dir, write_report, report_path)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="P3 optimization device queue (base/opt/memplan/affine) — "
                    "dry-run by default; --device only inside a lead-approved window.")
    ap.add_argument("--manifest", default=DEFAULT_MANIFEST)
    ap.add_argument("--models", nargs="+", default=None,
                    help="model ids (default: %s; also accepts comma-separated)" % ",".join(DEFAULT_MODELS))
    ap.add_argument("--modes", nargs="+", default=None,
                    help="modes (default: %s; known: %s)" % (
                        ",".join(DEFAULT_MODES), ",".join(KNOWN_MODES)))
    ap.add_argument("--reports-dir", default=DEFAULT_REPORTS_DIR)
    ap.add_argument("--models-dir", default=DEFAULT_MODELS_DIR)
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--run-ts", default=None)
    ap.add_argument("--snapshot", default=None,
                    help="frozen selective snapshot JSON (required for --device)")
    ap.add_argument("--snapshot-root", default=ROOT)
    ap.add_argument("--timeout", type=int, default=DEFAULT_TIMEOUT,
                    help="device runner timeout seconds (default %d)" % DEFAULT_TIMEOUT)
    ap.add_argument("--local-timeout", type=int, default=DEFAULT_LOCAL_TIMEOUT)
    ap.add_argument("--adb", default=None)
    ap.add_argument("--serial", default=None)
    ap.add_argument("--runner", default=None)
    ap.add_argument("--remote-root", default=None)
    ap.add_argument("--py", default=None)
    ap.add_argument("--no-skip-p4-base", action="store_true",
                    help="do not skip a tileir base already device-PASSed in P4")
    ap.add_argument("--dry-run", action="store_true",
                    help="validate manifest/selection/snapshot and write plan (default; no compiler/adb)")
    ap.add_argument("--device", action="store_true",
                    help="execute the ready queue once (requires --snapshot and lead approval)")
    ap.add_argument("--freeze-snapshot", metavar="PATH", default=None,
                    help="write a selective snapshot to PATH and exit")
    ap.add_argument("--json", action="store_true", help="print plan/result JSON summary")
    # hidden child entry
    ap.add_argument("--_child-run", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--_model", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--_mode", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--_step-kind", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--_work-dir", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--_tile-backend", default="off", help=argparse.SUPPRESS)
    ap.add_argument("--_timeout", type=int, default=DEFAULT_TIMEOUT, help=argparse.SUPPRESS)
    ap.add_argument("--_adb", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--_serial", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--_runner", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--_remote-root", default=None, help=argparse.SUPPRESS)
    return ap


def _print_plan(plan: Dict[str, Any]) -> None:
    s = plan["summary"]
    print("[p3-queue] manifest sha=%s" % (str((plan.get("manifest") or {}).get("sha256"))[:16]))
    print("[p3-queue] models=%s modes=%s ready=%s" % (
        ",".join(s.get("models") or []), ",".join(s.get("modes") or []), s.get("ready")))
    print("[p3-queue] planned steps=%d (preflight=%d, device=%d, skipped=%d)" % (
        s.get("planned_steps", 0), s.get("planned_preflights", 0),
        s.get("planned_device_runs", 0), s.get("skipped_device_runs", 0)))
    si = plan.get("snapshot")
    if si:
        print("[p3-queue] snapshot=%s files=%s ok=%s sha=%s" % (
            si.get("file"), si.get("files_count"), si.get("ok"),
            str(si.get("sha256"))[:16]))
    else:
        print("[p3-queue] snapshot=(none)")
    for m in plan.get("models", []):
        for me in m.get("modes", []):
            print("  %-14s %-8s tb=%-6s sha=%s bytes=%s nodes=%s split=%s flags=%s%s" % (
                m.get("id"), me.get("mode"), me.get("tile_backend"),
                str(me.get("plan_sha256"))[:12], me.get("plan_bytes"),
                me.get("plan_nodes"), me.get("split_nodes"),
                me.get("compile_kwargs"),
                " SKIP_DEVICE(%s)" % me.get("device_skip_reason") if me.get("device_skip") else ""))
    for w in s.get("warnings") or []:
        print("  warning %s: %s" % (w.get("code"), w.get("message")))
    for b in s.get("blockers") or []:
        print("  BLOCKER %s: %s" % (b.get("code"), b.get("message")))


def _print_result(res: Dict[str, Any]) -> None:
    s = res.get("summary") or {}
    print("[p3-queue] result status=%s ok=%s steps=%s/%s device_runs=%s/%s skipped=%s" % (
        res.get("status"), res.get("ok"), s.get("passed_steps", 0),
        s.get("attempted_steps", 0), s.get("device_runs_passed", 0),
        s.get("device_runs_attempted", 0), s.get("device_runs_skipped", 0)))
    if res.get("report_path"):
        print("[p3-queue] report=%s" % res.get("report_path"))
    print("[p3-queue] results=%s" % res.get("results_path"))
    for st in res.get("steps") or []:
        dev = st.get("device") if isinstance(st.get("device"), dict) else {}
        tag = "SKIP" if dev.get("skipped") else "DEV"
        print("  %-14s %-8s %-4s %s%s" % (
            st.get("model"), st.get("mode"), st.get("status"), tag,
            (" failed_stage=%s code=%s" % (
                st.get("failed_stage"), (st.get("error") or {}).get("code")))
            if st.get("status") == "fail" else ""))
    for b in res.get("blockers") or []:
        print("  BLOCKER %s: %s" % (b.get("code"), b.get("message")))


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = _build_parser()
    args = ap.parse_args(argv)
    if args._child_run:
        return _child_main(args)
    try:
        models = parse_selected_models(args.models)
        modes = parse_selected_modes(args.modes)
    except Exception as exc:
        print("[p3-queue] error: %s" % exc, file=sys.stderr)
        return 2
    if args.freeze_snapshot:
        info = make_selective_snapshot(args.freeze_snapshot, models=models,
                                       root=args.snapshot_root)
        print(json.dumps(info, ensure_ascii=False, indent=2))
        return 0
    if args.dry_run and args.device:
        print("[p3-queue] --dry-run and --device are mutually exclusive", file=sys.stderr)
        return 2
    if args.device:
        plan = build_plan(
            manifest_path=args.manifest, models=models, modes=modes,
            reports_dir=args.reports_dir, models_dir=args.models_dir,
            out_dir=args.out_dir, run_ts=args.run_ts, snapshot_path=args.snapshot,
            snapshot_root=args.snapshot_root, timeout=args.timeout,
            local_timeout=args.local_timeout, adb=args.adb, serial=args.serial,
            runner=args.runner, remote_root=args.remote_root, py=args.py,
            skip_p4_tileir_base=not args.no_skip_p4_base, require_snapshot=True)
        _write_json(os.path.join(plan["out_dir"], "plan.json"), plan)
        if not plan["summary"]["ready"]:
            _print_plan(plan)
            return 2
        res = run_queue(plan)
        _print_result(res)
        if args.json:
            print(json.dumps({"status": res.get("status"), "summary": res.get("summary"),
                              "report_path": res.get("report_path")}, ensure_ascii=False, indent=2))
        return 0 if res.get("ok") else 2
    plan = build_plan(
        manifest_path=args.manifest, models=models, modes=modes,
        reports_dir=args.reports_dir, models_dir=args.models_dir,
        out_dir=args.out_dir, run_ts=args.run_ts, snapshot_path=args.snapshot,
        snapshot_root=args.snapshot_root, timeout=args.timeout,
        local_timeout=args.local_timeout, adb=args.adb, serial=args.serial,
        runner=args.runner, remote_root=args.remote_root, py=args.py,
        skip_p4_tileir_base=not args.no_skip_p4_base, require_snapshot=False)
    _write_json(os.path.join(plan["out_dir"], "plan.json"), plan)
    _print_plan(plan)
    if args.json:
        print(json.dumps({"ready": plan["summary"]["ready"],
                          "summary": plan["summary"]}, ensure_ascii=False, indent=2))
    return 0 if plan["summary"]["ready"] else 2


if __name__ == "__main__":
    sys.exit(main())
