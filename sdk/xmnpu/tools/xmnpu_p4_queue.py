#!/usr/bin/env python3
"""P4 real-device queue preparation and guarded execution wrapper.

This module prepares (``--dry-run``) and can later execute (``--device``,
only inside a lead-approved frozen window) the P4 device matrix:

* the 15 M1 device-PASS models, with their current plan sha256/bytes and
  tile backend frozen in :data:`PLAN_REGISTRY`;
* optionally the 2 int8 models (only when their main report is a fresh local
  PASS using the ReferenceEvaluator golden and f32 quantized route);
* optionally the P-L1-pack-v2 single probe (only when an explicit command is
  supplied; without one the probe is listed as ``pending_template``).

Safety contract for ``--device``:

* adb get-state/root/boot_id/uptime/meminfo/fsr4_npu directory are checked
  before the queue, before each device run, after each device run and after
  the queue; any lost root, reboot (boot_id change), low memory, adb failure,
  timeout, snapshot mismatch, non-zero rc or failed report stops the queue
  immediately and never retries;
* the remote runner is executed by ``xmnpu_e2e_model.py`` which embeds
  ``flock -x 0 ... 0< /data/local/tmp/fsr4_npu/.devlock`` and timeout around
  the graph launch; the queue wraps the host commands with its own hard
  timeout and kills the whole process group on expiry;
* each model first runs a fresh ``--local-only`` preflight in a separate
  work/report directory and asserts the frozen plan sha/bytes and strict
  guard PASS before a single device command is launched; the device run then
  compiles/guards/stages again and its report is checked against the same
  frozen plan;
* queue reports are written under the queue out dir and
  ``models/reports/p4_device_<ts>.json`` (+ optional bench JSON); the main
  ``models/reports/m1_<id>.json`` files are never overwritten by this queue.

The dry-run path never invokes adb, E2E compile or any device command; it
only reads existing reports and calls ``xmnpu_bench.build_device_plan`` to
reuse the P4 uniform command construction.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shlex
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Sequence, Tuple

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import xmnpu_bench as B  # read-only reuse of the P4 bench collector

TOOL = "xmnpu_p4_queue"
VERSION = "1.0"
SCHEMA = "xmnpu.p4_device_queue.v1"
DEFAULT_REPORTS = B.DEFAULT_REPORTS
DEFAULT_DEVICE_REPORT_DIR = os.path.join(ROOT, "models", "reports")
DEFAULT_ADB = os.environ.get("ADB") or "adb"
DEFAULT_SERIAL = os.environ.get("SERIAL") or "192.168.233.158:5555"
DEFAULT_REMOTE_ROOT = "/data/local/tmp/fsr4_npu/xmnpu/m1_e2e"
REMOTE_FSR4 = "/data/local/tmp/fsr4_npu"
DEVICE_LOCK = "/data/local/tmp/fsr4_npu/.devlock"
DEFAULT_MODEL_TIMEOUT = 150
DEFAULT_PREFLIGHT_GRACE = 120
DEFAULT_DEVICE_GRACE = 240
DEFAULT_PL1_TIMEOUT = 60
HEALTH_TIMEOUT_S = 15.0
MIN_MEM_AVAIL_KB = 102400

# Frozen 2026-12-22 P4 baseline: the 15 M1 models whose main report is
# mode=device/status=pass.  Changing this table is a lead/tool-freeze event.
PLAN_REGISTRY: Dict[str, Dict[str, Any]] = {
    "mnist": {
        "sha256": "5c650c473905b449a04e03c9f709d9602274241a0437d5c2beac8123142393f4",
        "bytes": 26354, "tile_backend": "off"},
    "super_resolution": {
        "sha256": "baa804278ab745daf6bb05ad5639dc6e78329d2bfe17a2c6637f6e9b428d673d",
        "bytes": 3240726, "tile_backend": "off"},
    "mobilenetv2": {
        "sha256": "04a6102f86d88a1ba46113869675ca8d97157a1582e2c5566e4bd79f43185ce6",
        "bytes": 6862858, "tile_backend": "off"},
    "squeezenet11": {
        "sha256": "8629fa11a0993d732b19704990a037c3a0ddcbaf73be25ac4ce7f2f68d63bcde",
        "bytes": 1357014, "tile_backend": "off"},
    "resnet18_v2": {
        "sha256": "1c7db427d8212f93be8e46e668f99a00db20cd23fa41183b938d4ff4eac5d680",
        "bytes": 2197441, "tile_backend": "off"},
    "densenet121": {
        "sha256": "74a6edaf405d79e080bca6569218669994bbc42fbafd5ea69339f7dc183c7833",
        "bytes": 4357751, "tile_backend": "tileir"},
    "emotion_ferplus": {
        "sha256": "feb347374a09e0f019387d03ac68b58f3d333289bf5201e502dee691c2300872",
        "bytes": 615429, "tile_backend": "off"},
    "tinyyolov2": {
        "sha256": "ba3db60e8170eb07d95cf0f6d91624f2a514dee5cfd4019cc2876041b0c0d2d3",
        "bytes": 7086632, "tile_backend": "off"},
    "googlenet": {
        "sha256": "b89729e8766096dccc236d3f0dc7e982d0e9fb7b9f28a377b00245c4c950a995",
        "bytes": 3071933, "tile_backend": "tileir"},
    "inceptionv1": {
        "sha256": "9238118531d402093a2556efa156716c17d762b75636aa2bc08416a2a5da4f53",
        "bytes": 2899232, "tile_backend": "off"},
    "ultraface_rfb320": {
        "sha256": "cfb7fb4fdb1ca544c34f0210ea440df71381e596948456314b13acc00f61f938",
        "bytes": 979993, "tile_backend": "off"},
    "candy": {
        "sha256": "b17438ef52bb16b0f80fee2b3308ffd479300ea82c94cb954fcc60ce6c27677c",
        "bytes": 10912269, "tile_backend": "off"},
    "mosaic": {
        "sha256": "d47526afd83c8be951322ad2720f5a2ad669e73e6d9ccf749ba74a97441c7105",
        "bytes": 10912269, "tile_backend": "off"},
    "shufflenetv2": {
        "sha256": "dca6d03becca49a4c9782c2e5c63b1a458fcd038b0f0a98ecb0229171add17d9",
        "bytes": 2896267, "tile_backend": "off"},
    "efficientnet_lite4": {
        "sha256": "38d3cee17c5f8ba95eb675a513847599924f72d5cdf82571b526442d67559005",
        "bytes": 30676268, "tile_backend": "off"},
}

MODEL_IDS: List[str] = list(PLAN_REGISTRY)
PENDING_INT8: List[str] = ["mobilenetv2_int8", "shufflenetv2_int8"]
_SAFE_SHA_RE = re.compile(r"^[0-9a-f]{64}$")


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def _read_json(path: str) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _write_json_atomic(path: str, obj: Any) -> None:
    path = os.path.abspath(path)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = "%s.tmp.%d" % (path, os.getpid())
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
        f.write("\n")
    os.replace(tmp, path)


def _tail(text: Optional[str], limit: int = 2000) -> str:
    s = str(text or "")
    return s if len(s) <= limit else s[-limit:]


def _is_sha256_hex(v: Any) -> bool:
    return isinstance(v, str) and bool(_SAFE_SHA_RE.match(v))


def _run_cmd(argv: Sequence[str], timeout: float, env: Optional[Dict[str, str]] = None) -> Dict[str, Any]:
    """Run one host command without a shell; kill its process group on timeout."""
    t0 = time.perf_counter()
    proc = None
    try:
        proc = subprocess.Popen(
            list(argv), stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, env=env, start_new_session=True,
        )
        try:
            out, err = proc.communicate(timeout=timeout)
            timed_out = False
            rc = proc.returncode
        except subprocess.TimeoutExpired:
            timed_out = True
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
            out, err = proc.communicate()
            rc = 124
        return {
            "argv": list(argv), "rc": rc, "timeout": timed_out,
            "elapsed_s": round(time.perf_counter() - t0, 3),
            "stdout": out or "", "stderr": err or "",
        }
    except FileNotFoundError as exc:
        return {
            "argv": list(argv), "rc": 127, "timeout": False,
            "elapsed_s": round(time.perf_counter() - t0, 3),
            "stdout": "", "stderr": "executable not found: %s" % exc,
        }
    except Exception as exc:
        if proc is not None:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except Exception:
                pass
        return {
            "argv": list(argv), "rc": 125, "timeout": False,
            "elapsed_s": round(time.perf_counter() - t0, 3),
            "stdout": "", "stderr": "%s: %s" % (type(exc).__name__, exc),
        }


# ---------------------------------------------------------------------------
# Frozen snapshot verification (same 560-file style snapshot used by the
# guarded M1 queue; only relative/absolute regular files listed are hashed).
# ---------------------------------------------------------------------------

def load_snapshot(path: str, root: str = ROOT) -> Dict[str, str]:
    data = _read_json(path)
    files = data.get("files") if isinstance(data, dict) else None
    if files is None and isinstance(data, dict):
        files = data
    if not isinstance(files, dict) or not files:
        raise ValueError("snapshot %r has no non-empty 'files' mapping" % (path,))
    out: Dict[str, str] = {}
    for rel, val in files.items():
        if not isinstance(rel, str) or not rel:
            raise ValueError("bad snapshot path %r" % (rel,))
        if rel.startswith("/") or ".." in rel.split("/"):
            raise ValueError("snapshot path must be workspace-relative: %r" % (rel,))
        if isinstance(val, dict):
            sha = val.get("sha256") or val.get("sha")
        else:
            sha = val
        if not _is_sha256_hex(sha):
            raise ValueError("bad snapshot sha for %r" % (rel,))
        out[rel] = sha
    return out


def verify_snapshot(files: Dict[str, str], root: str = ROOT) -> Dict[str, Any]:
    missing: List[str] = []
    changed: List[str] = []
    for rel, exp in sorted(files.items()):
        p = rel if os.path.isabs(rel) else os.path.join(root, rel)
        if not os.path.isfile(p):
            missing.append(rel)
            continue
        try:
            got = _sha256_file(p)
        except Exception:
            changed.append(rel)
            continue
        if got != exp:
            changed.append(rel)
    return {
        "ok": not missing and not changed,
        "checked": len(files),
        "missing": missing[:50],
        "changed": changed[:50],
        "missing_count": len(missing),
        "changed_count": len(changed),
    }


# ---------------------------------------------------------------------------
# Device health checks (read-only adb calls; no device writes).
# ---------------------------------------------------------------------------

def _health_cmd(adb: str, serial: str, args: Sequence[str], timeout: float) -> Dict[str, Any]:
    r = _run_cmd([adb, "-s", serial] + list(args), timeout)
    return {
        "rc": r.get("rc"), "timeout": r.get("timeout"),
        "elapsed_s": r.get("elapsed_s"), "stdout": r.get("stdout", ""),
        "stderr": r.get("stderr", ""),
    }


def health_check(adb: str = DEFAULT_ADB, serial: str = DEFAULT_SERIAL,
                 timeout: float = HEALTH_TIMEOUT_S) -> Dict[str, Any]:
    info: Dict[str, Any] = {
        "ok": False, "adb": adb, "serial": serial, "checked_at": _utc_now(),
        "get_state": None, "root_uid_0": False, "root": None,
        "boot_id": None, "boot": None, "uptime_s": None, "uptime": None,
        "mem_avail_kb": None, "mem": None,
        "fsr4_npu_rc": None, "fsr4_npu_ls": None, "reason": None,
    }
    reasons: List[str] = []
    gs = _health_cmd(adb, serial, ["get-state"], timeout)
    info["get_state"] = {
        "rc": gs["rc"], "timeout": gs["timeout"], "elapsed_s": gs["elapsed_s"],
        "stdout": _tail(gs["stdout"].strip(), 120), "stderr": _tail(gs["stderr"], 200),
    }
    if gs["rc"] != 0 or gs["stdout"].strip() != "device":
        info["reason"] = "E_DEVICE_UNAVAILABLE: adb get-state rc=%s out=%r err=%r" % (
            gs["rc"], _tail(gs["stdout"].strip(), 80), _tail(gs["stderr"], 120))
        return info

    rt = _health_cmd(adb, serial, ["shell", "su -c id"], timeout)
    root_out = (rt["stdout"] + "\n" + rt["stderr"]).strip()
    info["root"] = {
        "rc": rt["rc"], "timeout": rt["timeout"], "elapsed_s": rt["elapsed_s"],
        "stdout": _tail(root_out, 240),
    }
    if rt["rc"] != 0 or rt["timeout"] or "uid=0" not in root_out:
        reasons.append("root uid=0 missing (rc=%s out=%r)" % (rt["rc"], _tail(root_out, 120)))
    else:
        info["root_uid_0"] = True

    bt = _health_cmd(adb, serial, ["shell", "cat /proc/sys/kernel/random/boot_id"], timeout)
    boot_id = bt["stdout"].strip().splitlines()[-1].strip() if bt["stdout"].strip() else ""
    info["boot"] = {"rc": bt["rc"], "timeout": bt["timeout"], "elapsed_s": bt["elapsed_s"],
                    "stdout": _tail(boot_id, 120), "stderr": _tail(bt["stderr"], 120)}
    if bt["rc"] != 0 or bt["timeout"] or not boot_id:
        reasons.append("boot_id unavailable (rc=%s)" % bt["rc"])
    else:
        info["boot_id"] = boot_id

    up = _health_cmd(adb, serial, ["shell", "cat /proc/uptime"], timeout)
    up_txt = up["stdout"].strip()
    info["uptime"] = {"rc": up["rc"], "timeout": up["timeout"], "elapsed_s": up["elapsed_s"],
                      "stdout": _tail(up_txt, 80), "stderr": _tail(up["stderr"], 120)}
    try:
        info["uptime_s"] = float(up_txt.split()[0])
        if up["rc"] != 0 or up["timeout"]:
            raise ValueError("rc")
    except Exception:
        reasons.append("uptime unavailable (rc=%s out=%r)" % (up["rc"], _tail(up_txt, 60)))

    mm = _health_cmd(adb, serial, ["shell", "cat /proc/meminfo"], timeout)
    m = re.search(r"MemAvailable:\s+(\d+)\s+kB", mm["stdout"] or "")
    info["mem"] = {"rc": mm["rc"], "timeout": mm["timeout"], "elapsed_s": mm["elapsed_s"],
                   "stdout_tail": _tail((mm["stdout"] or "").strip(), 200),
                   "stderr": _tail(mm["stderr"], 120)}
    if mm["rc"] != 0 or mm["timeout"] or not m:
        reasons.append("MemAvailable unavailable (rc=%s)" % mm["rc"])
    else:
        info["mem_avail_kb"] = int(m.group(1))
        if info["mem_avail_kb"] < MIN_MEM_AVAIL_KB:
            reasons.append("low memory MemAvailable=%dkB < %dkB" % (
                info["mem_avail_kb"], MIN_MEM_AVAIL_KB))

    fs = _health_cmd(adb, serial, ["shell", "ls -ld %s" % REMOTE_FSR4], timeout)
    info["fsr4_npu_rc"] = fs["rc"]
    info["fsr4_npu_ls"] = _tail((fs["stdout"] + fs["stderr"]).strip(), 200)
    if fs["rc"] != 0 or fs["timeout"] or REMOTE_FSR4 not in (fs["stdout"] or ""):
        reasons.append("remote dir %s unavailable (rc=%s)" % (REMOTE_FSR4, fs["rc"]))

    info["ok"] = not reasons
    info["reason"] = "; ".join(reasons) if reasons else None
    return info


def health_issues(before: Optional[Dict[str, Any]], after: Optional[Dict[str, Any]],
                  baseline_boot_id: Optional[str] = None) -> List[str]:
    """Return issues comparing two health snapshots against a boot baseline."""
    issues: List[str] = []
    if not isinstance(before, dict):
        issues.append("before health snapshot missing")
        before = {}
    if not isinstance(after, dict):
        issues.append("after health snapshot missing")
        after = {}
    if not before.get("ok"):
        issues.append("before health not ok: %s" % (before.get("reason") or "unknown"))
    if not after.get("ok"):
        issues.append("after health not ok: %s" % (after.get("reason") or "unknown"))
    b_boot = before.get("boot_id")
    a_boot = after.get("boot_id")
    if not b_boot:
        issues.append("before boot_id missing")
    if not a_boot:
        issues.append("after boot_id missing")
    if b_boot and a_boot and b_boot != a_boot:
        issues.append("boot_id changed (%s -> %s): reboot detected" % (b_boot[:12], a_boot[:12]))
    if baseline_boot_id is not None and a_boot and a_boot != baseline_boot_id:
        issues.append("boot_id %s differs from queue baseline %s" % (a_boot[:12], baseline_boot_id[:12]))
    if not after.get("root_uid_0"):
        issues.append("root uid=0 missing after check")
    return issues


# ---------------------------------------------------------------------------
# Report validation / readiness.
# ---------------------------------------------------------------------------

def _report_plan_fields(report: Dict[str, Any]) -> Tuple[Any, Any, str]:
    checks = report.get("checks") if isinstance(report.get("checks"), dict) else {}
    comp = checks.get("compile") if isinstance(checks.get("compile"), dict) else {}
    staging = checks.get("staging") if isinstance(checks.get("staging"), dict) else {}
    summary = report.get("summary") if isinstance(report.get("summary"), dict) else {}
    plan = comp.get("plan") if isinstance(comp.get("plan"), dict) else {}
    st_plan = staging.get("plan") if isinstance(staging.get("plan"), dict) else {}
    sha = plan.get("sha256") or st_plan.get("sha256") or summary.get("plan_sha256")
    nbytes = plan.get("bytes")
    if nbytes is None:
        nbytes = st_plan.get("bytes")
    tb = report.get("tile_backend") or summary.get("tile_backend") or "off"
    return sha, nbytes, "off" if tb is None else str(tb)


def _check_phases(checks: Dict[str, Any], phases: Sequence[str]) -> List[str]:
    out: List[str] = []
    for phase in phases:
        blk = checks.get(phase)
        if not isinstance(blk, dict) or blk.get("ok") is not True:
            out.append("%s.ok is not True" % phase)
    return out


def validate_frozen_report(reports_dir: str, model_id: str) -> Dict[str, Any]:
    """Validate one M1 main report against the frozen 15-model registry."""
    reg = PLAN_REGISTRY.get(model_id)
    path = os.path.join(os.path.abspath(reports_dir), "m1_%s.json" % model_id)
    out: Dict[str, Any] = {
        "id": model_id, "report_path": path, "ok": False, "issues": [],
        "plan_sha256": None, "plan_bytes": None, "tile_backend": None,
    }
    if reg is None:
        out["issues"].append("E_MODEL_NOT_FROZEN: %s not in frozen 15-model registry" % model_id)
        return out
    try:
        report = _read_json(path)
    except Exception as exc:
        out["issues"].append("E_REPORT_MISSING: cannot read %s: %s: %s" % (
            path, type(exc).__name__, exc))
        return out
    if not isinstance(report, dict):
        out["issues"].append("E_REPORT_BAD: report is not a JSON object")
        return out
    if report.get("mode") != "device":
        out["issues"].append("E_REPORT_MODE: expected mode=device, got %r" % (report.get("mode"),))
    if report.get("status") != "pass" or report.get("ok") is not True:
        out["issues"].append("E_REPORT_NOT_PASS: status=%r ok=%r" % (
            report.get("status"), report.get("ok")))
    sha, nbytes, tb = _report_plan_fields(report)
    out["plan_sha256"], out["plan_bytes"], out["tile_backend"] = sha, nbytes, tb
    if sha != reg["sha256"]:
        out["issues"].append("E_PLAN_SHA_MISMATCH: disk=%r expected=%r" % (sha, reg["sha256"]))
    if nbytes != reg["bytes"]:
        out["issues"].append("E_PLAN_BYTES_MISMATCH: disk=%r expected=%r" % (nbytes, reg["bytes"]))
    if tb != reg["tile_backend"]:
        out["issues"].append("E_TILE_BACKEND_MISMATCH: disk=%r expected=%r" % (
            tb, reg["tile_backend"]))
    checks = report.get("checks") if isinstance(report.get("checks"), dict) else {}
    out["issues"].extend(_check_phases(checks, ("local", "guard", "staging", "device")))
    out["ok"] = not out["issues"]
    return out


def check_int8_ready(reports_dir: str, model_id: str) -> Dict[str, Any]:
    """Check whether one int8 model's main report is ready for the queue.

    Requirements (deliberately conservative): local or device PASS, effective
    precision f32 (quantized route), plan sha/bytes present, local+guard+
    staging PASS, and the ReferenceEvaluator golden (.ref.npz).
    """
    path = os.path.join(os.path.abspath(reports_dir), "m1_%s.json" % model_id)
    out: Dict[str, Any] = {
        "id": model_id, "report_path": path, "ready": False, "issues": [],
        "plan_sha256": None, "plan_bytes": None, "tile_backend": "off",
        "mode": None, "status": None, "precision": None,
        "precision_requested": None,
    }
    try:
        report = _read_json(path)
    except Exception as exc:
        out["issues"].append("E_INT8_REPORT_MISSING: %s: %s" % (type(exc).__name__, exc))
        return out
    if not isinstance(report, dict):
        out["issues"].append("E_INT8_REPORT_BAD: report is not a JSON object")
        return out
    out["mode"] = report.get("mode")
    out["status"] = report.get("status")
    out["precision"] = report.get("precision")
    out["precision_requested"] = report.get("precision_requested")
    if report.get("mode") not in ("local", "device"):
        out["issues"].append("E_INT8_NOT_RUN: mode=%r" % (report.get("mode"),))
    if report.get("status") != "pass" or report.get("ok") is not True:
        out["issues"].append("E_INT8_NOT_PASS: status=%r ok=%r" % (
            report.get("status"), report.get("ok")))
    if report.get("precision") != "f32":
        out["issues"].append("E_INT8_NOT_F32_ROUTE: precision=%r (expected f32)" % (
            report.get("precision"),))
    if str(report.get("precision_requested") or "").lower() != "f16":
        out["issues"].append(
            "E_INT8_PRECISION_REQUESTED: precision_requested=%r (expected f16)" % (
                report.get("precision_requested"),))
    # Quantized int8/u8 reports must declare the bitwise-exact gate; a numeric
    # atol/rtol tolerance is not an acceptable substitute for ReferenceEvaluator
    # golden equality.
    tol = report.get("tolerance") if isinstance(report.get("tolerance"), dict) else {}
    if not tol:
        out["issues"].append("E_INT8_TOLERANCE_MISSING: tolerance policy missing")
    else:
        tol_ok = (
            tol.get("quantized") is True
            and str(tol.get("precision") or "").lower() == "exact"
            and tol.get("gate") == "bitwise_exact"
            and float(tol.get("atol", 1.0)) == 0.0
            and float(tol.get("rtol", 1.0)) == 0.0
        )
        if not tol_ok:
            out["issues"].append(
                "E_INT8_TOLERANCE_NOT_EXACT: quantized=%r precision=%r gate=%r "
                "atol=%r rtol=%r" % (
                    tol.get("quantized"), tol.get("precision"), tol.get("gate"),
                    tol.get("atol"), tol.get("rtol")))
    sha, nbytes, tb = _report_plan_fields(report)
    out["plan_sha256"], out["plan_bytes"], out["tile_backend"] = sha, nbytes, tb
    if not _is_sha256_hex(sha):
        out["issues"].append("E_INT8_PLAN_MISSING: plan sha256 missing/invalid")
    if not isinstance(nbytes, int) or nbytes <= 0:
        out["issues"].append("E_INT8_PLAN_MISSING: plan bytes missing/invalid")
    checks = report.get("checks") if isinstance(report.get("checks"), dict) else {}
    phases = ["local", "guard", "staging"]
    if report.get("mode") == "device":
        phases.append("device")
    out["issues"].extend(_check_phases(checks, phases))
    # Require the ReferenceEvaluator golden; old ORT golden is not acceptable.
    golden = report.get("golden") if isinstance(report.get("golden"), dict) else {}
    gchk = checks.get("golden") if isinstance(checks.get("golden"), dict) else {}
    gp = str(golden.get("path") or gchk.get("path") or "")
    meta = golden.get("meta") if isinstance(golden.get("meta"), dict) else {}
    gsource = str(golden.get("golden_source") or gchk.get("golden_source")
                  or meta.get("golden_source") or "")
    if not (gp.endswith(".ref.npz") and "ReferenceEvaluator" in gsource):
        out["issues"].append(
            "E_INT8_GOLDEN_NOT_REFERENCE: golden path=%r source=%r (need *.ref.npz "
            "ReferenceEvaluator/int32)" % (gp, gsource))
    if gchk.get("ok") is not True:
        out["issues"].append("E_INT8_GOLDEN_CHECK: checks.golden.ok is not True")
    out["ready"] = not out["issues"]
    out["golden_path"] = gp
    out["golden_source"] = gsource
    return out


# ---------------------------------------------------------------------------
# Queue plan construction (dry-run; no device/subprocess side effects).
# ---------------------------------------------------------------------------

def _derive_preflight_argv(device_argv: Sequence[str], pre_work_root: str,
                           pre_report_dir: str) -> List[str]:
    argv = list(device_argv)
    if "--device" in argv or "--local-only" in argv:
        raise ValueError("E2E argv must omit --device/--local-only (device is default; "
                         "preflight adds --local-only)")
    if len(argv) < 2:
        raise ValueError("E2E argv too short")
    # Current E2E CLI has no --device flag: device mode is the default when
    # neither --dry-run nor --local-only is supplied.
    argv = argv[:2] + ["--local-only"] + argv[2:]
    for flag, value in (("--work-root", pre_work_root), ("--report-dir", pre_report_dir)):
        try:
            i = argv.index(flag)
        except ValueError as exc:
            raise ValueError("device argv missing %s" % flag) from exc
        argv[i + 1] = value
    return argv


def _parse_model_ids(ids: Optional[Sequence[str]]) -> List[str]:
    if ids is None:
        return list(MODEL_IDS)
    if isinstance(ids, str):
        ids = ids.split(",")
    out = [str(x).strip() for x in ids if str(x).strip()]
    if not out:
        raise ValueError("empty model list")
    if len(set(out)) != len(out):
        raise ValueError("duplicate model ids")
    bad = [x for x in out if x not in PLAN_REGISTRY]
    if bad:
        raise ValueError("unknown M1 model ids: %s (valid: %s)" % (
            ", ".join(bad), ", ".join(MODEL_IDS)))
    return out


def _blocker(code: str, message: str, model: Optional[str] = None) -> Dict[str, Any]:
    b: Dict[str, Any] = {"code": code, "message": message}
    if model:
        b["model"] = model
    return b


def build_queue(
    *,
    reports_dir: str = DEFAULT_REPORTS,
    ids: Optional[Sequence[str]] = None,
    include_int8: bool = False,
    include_pl1: bool = False,
    pl1_command: Optional[str] = None,
    pl1_timeout: int = DEFAULT_PL1_TIMEOUT,
    out_dir: Optional[str] = None,
    run_ts: Optional[str] = None,
    device_report_dir: str = DEFAULT_DEVICE_REPORT_DIR,
    model_timeout: int = DEFAULT_MODEL_TIMEOUT,
    snapshot_file: Optional[str] = None,
    py: Optional[str] = None,
    adb: Optional[str] = None,
    serial: Optional[str] = None,
    runner: Optional[str] = None,
    remote_root: Optional[str] = None,
    preflight_grace: int = DEFAULT_PREFLIGHT_GRACE,
    device_grace: int = DEFAULT_DEVICE_GRACE,
    snapshot_root: str = ROOT,
) -> Dict[str, Any]:
    """Build a read-only queue plan.  Never touches adb or writes files."""
    selected = _parse_model_ids(ids)
    ts = run_ts or datetime.now().strftime("%Y%m%d_%H%M%S")
    out_abs = os.path.abspath(out_dir or ("/tmp/xmnpu_p4_queue_%s" % ts))
    reports_abs = os.path.abspath(reports_dir)
    devrep_abs = os.path.abspath(device_report_dir)
    py_exe = py or sys.executable
    adb_exe = adb or DEFAULT_ADB
    serial_val = serial or DEFAULT_SERIAL
    rr = remote_root or DEFAULT_REMOTE_ROOT
    blockers: List[Dict[str, Any]] = []
    warnings: List[Dict[str, Any]] = []

    # Validate the frozen 15-model registry against existing main reports.
    m1_validation = {mid: validate_frozen_report(reports_abs, mid) for mid in selected}
    for mid, val in m1_validation.items():
        for issue in val["issues"]:
            blockers.append(_blocker(issue.split(":", 1)[0], issue, mid))

    # int8 readiness is always reported; it only blocks when requested.
    int8_info = {mid: check_int8_ready(reports_abs, mid) for mid in PENDING_INT8}
    int8_selected = list(PENDING_INT8) if include_int8 else []
    if include_int8:
        for mid in PENDING_INT8:
            for issue in int8_info[mid]["issues"]:
                blockers.append(_blocker(issue.split(":", 1)[0], issue, mid))

    snapshot_info: Optional[Dict[str, Any]] = None
    snap_files: Optional[Dict[str, str]] = None
    if snapshot_file:
        try:
            snap_files = load_snapshot(snapshot_file, snapshot_root)
            ver = verify_snapshot(snap_files, snapshot_root)
            snapshot_info = {
                "file": os.path.abspath(snapshot_file), "files": len(snap_files),
                "verified": ver, "ok": ver["ok"],
            }
            if not ver["ok"]:
                blockers.append(_blocker(
                    "E_SNAPSHOT_MISMATCH",
                    "snapshot mismatch: missing=%d changed=%d" % (
                        ver["missing_count"], ver["changed_count"])))
        except Exception as exc:
            snapshot_info = {"file": os.path.abspath(snapshot_file), "ok": False,
                             "error": "%s: %s" % (type(exc).__name__, exc)}
            blockers.append(_blocker("E_SNAPSHOT_BAD", snapshot_info["error"]))

    all_ids = selected + int8_selected
    # Reuse xmnpu_bench.build_device_plan for the uniform E2E device argv.
    base = B.build_device_plan(
        reports_dir=reports_abs, ids=all_ids,
        work_root=os.path.join(out_abs, "work"),
        report_dir=os.path.join(out_abs, "reports"),
        timeout=model_timeout, py=py_exe,
    )
    base_by_id = {c["id"]: c for c in base.get("commands", [])}
    pre_work = os.path.join(out_abs, "preflight")
    pre_reports = os.path.join(out_abs, "preflight_reports")

    def _augment(argv: Sequence[str]) -> List[str]:
        out = list(argv)
        out.extend(["--adb", adb_exe, "--serial", serial_val])
        if runner:
            out.extend(["--runner", runner])
        if rr:
            out.extend(["--remote-root", rr])
        return out

    models: List[Dict[str, Any]] = []
    for idx, mid in enumerate(all_ids, 1):
        is_int8 = mid in PENDING_INT8
        if is_int8:
            info = int8_info[mid]
            tb = info["tile_backend"] or "off"
            psha = info["plan_sha256"] if info["ready"] else None
            pbytes = info["plan_bytes"] if info["ready"] else None
            entry_blockers = [
                _blocker(issue.split(":", 1)[0], issue, mid) for issue in info["issues"]
            ]
        else:
            reg = PLAN_REGISTRY[mid]
            tb = reg["tile_backend"]
            psha = reg["sha256"]
            pbytes = reg["bytes"]
            entry_blockers = [
                _blocker(issue.split(":", 1)[0], issue, mid)
                for issue in m1_validation[mid]["issues"]
            ]
        bcmd = base_by_id.get(mid)
        if bcmd is None:
            blockers.append(_blocker("E_PLAN_COMMAND_MISSING",
                                     "xmnpu_bench.build_device_plan omitted %s" % mid, mid))
            entry_blockers.append(_blocker("E_PLAN_COMMAND_MISSING",
                                           "device command missing", mid))
            dev_argv: List[str] = []
            pre_argv: List[str] = []
        else:
            if str(bcmd.get("tile_backend") or "off") != tb:
                msg = "bench plan tile_backend=%r != expected %r" % (
                    bcmd.get("tile_backend"), tb)
                blockers.append(_blocker("E_TILE_BACKEND_MISMATCH", msg, mid))
                entry_blockers.append(_blocker("E_TILE_BACKEND_MISMATCH", msg, mid))
            dev_argv = _augment(bcmd["argv"])
            pre_argv = _derive_preflight_argv(dev_argv, pre_work, pre_reports)
        ready = not entry_blockers
        models.append({
            "kind": "int8_model" if is_int8 else "m1_model",
            "id": mid,
            "order": idx,
            "ready": ready,
            "plan_sha256": psha,
            "plan_bytes": pbytes,
            "tile_backend": tb,
            "timeout_s": int(model_timeout),
            "preflight_timeout_s": int(model_timeout) + int(preflight_grace),
            "device_timeout_s": int(model_timeout) + int(device_grace),
            "preflight_argv": pre_argv,
            "device_argv": dev_argv,
            "preflight_report": os.path.join(pre_reports, "m1_%s.json" % mid),
            "device_report": os.path.join(out_abs, "reports", "m1_%s.json" % mid),
            "main_report_path": os.path.join(reports_abs, "m1_%s.json" % mid),
            "blockers": entry_blockers,
        })

    probe: Optional[Dict[str, Any]] = None
    if include_pl1:
        if pl1_command is not None:
            try:
                argv = shlex.split(pl1_command) if isinstance(pl1_command, str) else list(pl1_command)
            except Exception as exc:
                argv = []
                warnings.append({"code": "E_PL1_COMMAND_PARSE",
                                 "message": "%s: %s" % (type(exc).__name__, exc)})
            if not argv:
                blockers.append(_blocker("E_PL1_COMMAND_EMPTY",
                                         "--include-pl1 needs a non-empty --pl1-command"))
                probe = {"kind": "pl1_probe", "id": "P-L1-pack-v2", "ready": False,
                         "argv": [], "timeout_s": int(pl1_timeout),
                         "status": "blocked", "blocks_queue": True,
                         "note": "empty/invalid --pl1-command"}
            else:
                probe = {
                    "kind": "pl1_probe", "id": "P-L1-pack-v2", "ready": True,
                    "argv": argv, "timeout_s": int(pl1_timeout),
                    "status": "ready_external_command", "blocks_queue": False,
                    "lock_note": ("probe command must acquire %s itself (flock) and "
                                  "obey the lead-approved device window; the queue only "
                                  "adds health/timeout/stop wrapper checks" % DEVICE_LOCK),
                    "health_before_after": True,
                    "snapshot_before_after": bool(snapshot_file),
                }
        else:
            probe = {
                "kind": "pl1_probe", "id": "P-L1-pack-v2", "ready": False,
                "argv": None, "timeout_s": int(pl1_timeout),
                "status": "pending_template", "blocks_queue": False,
                "note": ("multi_tma_pass_v2 template / kc-guard review not landed; "
                         "listed as pending, not executed (pass --pl1-command to enable)"),
            }
            warnings.append({"code": "E_PL1_TEMPLATE_PENDING",
                             "message": probe["note"]})

    summary = {
        "ready": not blockers,
        "planned_models": len(models),
        "ready_models": sum(1 for m in models if m["ready"]),
        "blockers": blockers,
        "warnings": warnings,
        "probe_requested": bool(include_pl1),
        "probe_ready": bool(probe and probe.get("ready")),
        "probe_status": probe.get("status") if probe else None,
    }
    health_contract = {
        "adb": adb_exe, "serial": serial_val, "remote_root": rr,
        "remote_dir": REMOTE_FSR4, "device_lock": DEVICE_LOCK,
        "timeout_s": HEALTH_TIMEOUT_S,
        "min_mem_avail_kb": MIN_MEM_AVAIL_KB,
        "read_only_checks": [
            "adb -s %s get-state == device" % serial_val,
            "adb -s %s shell 'su -c id' contains uid=0" % serial_val,
            "adb -s %s shell 'cat /proc/sys/kernel/random/boot_id'" % serial_val,
            "adb -s %s shell 'cat /proc/uptime'" % serial_val,
            "adb -s %s shell 'cat /proc/meminfo' MemAvailable>=%d kB" % (
                serial_val, MIN_MEM_AVAIL_KB),
            "adb -s %s shell 'ls -ld %s'" % (serial_val, REMOTE_FSR4),
        ],
        "fail_policy": ("any adb/root/reboot/low-memory/fsr4 dir failure, timeout, "
                        "snapshot mismatch or non-zero command rc stops the queue; no retries"),
        "boot_id_rule": "must be non-empty and identical to queue baseline at every check",
        "per_model": ["before_first_model", "before_device", "after_device"],
        "queue_level": ["before_queue", "after_queue"],
    }
    return {
        "schema": SCHEMA, "tool": TOOL, "version": VERSION, "mode": "dry_run",
        "generated_at": _utc_now(), "run_ts": ts,
        "device_access": False, "executed": False,
        "out_dir": out_abs, "reports_dir": reports_abs,
        "device_report_dir": devrep_abs, "py": py_exe,
        "adb": adb_exe, "serial": serial_val, "remote_root": rr, "runner": runner,
        "model_timeout_s": int(model_timeout),
        "preflight_grace_s": int(preflight_grace), "device_grace_s": int(device_grace),
        "registry": {"frozen_count": len(PLAN_REGISTRY), "frozen_ids": list(MODEL_IDS),
                     "selected_ids": selected, "m1_validation": m1_validation},
        "int8_readiness": int8_info,
        "snapshot": snapshot_info,
        "health_contract": health_contract,
        "models": models, "probe": probe,
        "summary": summary,
        "reuse": {"device_plan": "xmnpu_bench.build_device_plan",
                  "e2e": os.path.join(HERE, "xmnpu_e2e_model.py")},
        "notes": [
            "dry-run: no adb/device/e2e compile was executed",
            "device execution requires lead freeze approval and --device (never automatic)",
            "preflight runs --local-only in a separate work/report dir and asserts frozen plan sha/bytes + strict guard before device",
            "main models/reports/m1_<id>.json are never overwritten by this queue",
        ],
    }


# ---------------------------------------------------------------------------
# Report summarization and real execution.
# ---------------------------------------------------------------------------

def _compare_fields(block: Dict[str, Any]) -> Dict[str, Any]:
    names = ("max_abs", "max_ulp", "max_ulp_all", "max_ulp_nonzero",
             "fail_count", "finite_count", "nan_ref", "nan_test", "inf_ref",
             "inf_test", "nan_mismatch", "inf_mismatch", "nonfinite_mismatch")
    out: Dict[str, Any] = {}
    for n in names:
        if n in block:
            out[n] = block.get(n)
    return out


def _validate_local_report(report: Any, step: Dict[str, Any]) -> Tuple[List[str], Dict[str, Any]]:
    issues: List[str] = []
    info: Dict[str, Any] = {}
    if not isinstance(report, dict):
        return ["E_PREFLIGHT_REPORT_BAD: not a JSON object"], info
    checks = report.get("checks") if isinstance(report.get("checks"), dict) else {}
    if report.get("mode") != "local":
        issues.append("E_PREFLIGHT_MODE: expected local, got %r" % (report.get("mode"),))
    if report.get("status") != "pass" or report.get("ok") is not True:
        issues.append("E_PREFLIGHT_NOT_PASS: status=%r ok=%r blockers=%s" % (
            report.get("status"), report.get("ok"),
            [b.get("code") for b in (report.get("blockers") or []) if isinstance(b, dict)]))
    sha, nbytes, tb = _report_plan_fields(report)
    info.update({"plan_sha256": sha, "plan_bytes": nbytes, "tile_backend": tb})
    if sha != step.get("plan_sha256"):
        issues.append("E_PREFLIGHT_PLAN_SHA: got %r expected %r" % (
            sha, step.get("plan_sha256")))
    if nbytes != step.get("plan_bytes"):
        issues.append("E_PREFLIGHT_PLAN_BYTES: got %r expected %r" % (
            nbytes, step.get("plan_bytes")))
    if tb != step.get("tile_backend"):
        issues.append("E_PREFLIGHT_TILE_BACKEND: got %r expected %r" % (
            tb, step.get("tile_backend")))
    issues.extend(_check_phases(checks, ("local", "guard", "staging")))
    dev = checks.get("device") if isinstance(checks.get("device"), dict) else {}
    if dev.get("ran") is True:
        issues.append("E_PREFLIGHT_DEVICE_RAN: local-only preflight unexpectedly ran device")
    local = checks.get("local") if isinstance(checks.get("local"), dict) else {}
    guard = checks.get("guard") if isinstance(checks.get("guard"), dict) else {}
    staging = checks.get("staging") if isinstance(checks.get("staging"), dict) else {}
    comp = checks.get("compile") if isinstance(checks.get("compile"), dict) else {}
    info["local"] = _compare_fields(local)
    info["guard"] = {
        "ok": guard.get("ok"), "errors_total": guard.get("errors_total"),
        "warnings_total": guard.get("warnings_total"),
        "counts": guard.get("counts"), "elapsed_s": guard.get("elapsed_s"),
    }
    info["staging"] = {
        "plan_node_count": staging.get("plan_node_count"),
        "split_nodes": staging.get("split_nodes"),
        "in_file_count": staging.get("in_file_count"),
        "in_arg_bytes": staging.get("in_arg_bytes"),
        "in_list": staging.get("in_list"),
        "runner_args_tail": (staging.get("runner_args") or [])[-12:],
    }
    info["compile_ms"] = comp.get("elapsed_ms")
    info["golden_path"] = (report.get("golden") or {}).get("path") if isinstance(
        report.get("golden"), dict) else None
    im = local.get("interpret_ms")
    info["interpret_ms"] = im
    info["blockers"] = [
        {"stage": b.get("stage"), "code": b.get("code"), "message": _tail(b.get("message"), 500)}
        for b in (report.get("blockers") or []) if isinstance(b, dict)
    ]
    return issues, info


def _validate_device_report(report: Any, step: Dict[str, Any]) -> Tuple[List[str], Dict[str, Any]]:
    issues: List[str] = []
    info: Dict[str, Any] = {}
    if not isinstance(report, dict):
        return ["E_DEVICE_REPORT_BAD: not a JSON object"], info
    checks = report.get("checks") if isinstance(report.get("checks"), dict) else {}
    if report.get("mode") != "device":
        issues.append("E_DEVICE_MODE: expected device, got %r" % (report.get("mode"),))
    if report.get("status") != "pass" or report.get("ok") is not True:
        issues.append("E_DEVICE_NOT_PASS: status=%r ok=%r blockers=%s" % (
            report.get("status"), report.get("ok"),
            [b.get("code") for b in (report.get("blockers") or []) if isinstance(b, dict)]))
    sha, nbytes, tb = _report_plan_fields(report)
    info.update({"plan_sha256": sha, "plan_bytes": nbytes, "tile_backend": tb})
    if sha != step.get("plan_sha256"):
        issues.append("E_DEVICE_PLAN_SHA: got %r expected %r" % (sha, step.get("plan_sha256")))
    if nbytes != step.get("plan_bytes"):
        issues.append("E_DEVICE_PLAN_BYTES: got %r expected %r" % (nbytes, step.get("plan_bytes")))
    if tb != step.get("tile_backend"):
        issues.append("E_DEVICE_TILE_BACKEND: got %r expected %r" % (
            tb, step.get("tile_backend")))
    issues.extend(_check_phases(checks, ("local", "guard", "staging", "device")))
    if step.get("kind") == "int8_model" and report.get("precision") != "f32":
        issues.append("E_DEVICE_INT8_PRECISION: precision=%r expected f32" % (
            report.get("precision"),))
    dev = checks.get("device") if isinstance(checks.get("device"), dict) else {}
    local = checks.get("local") if isinstance(checks.get("local"), dict) else {}
    guard = checks.get("guard") if isinstance(checks.get("guard"), dict) else {}
    staging = checks.get("staging") if isinstance(checks.get("staging"), dict) else {}
    comp = checks.get("compile") if isinstance(checks.get("compile"), dict) else {}
    info["precision"] = report.get("precision")
    info["local"] = _compare_fields(local)
    info["device_compare"] = _compare_fields(dev)
    info["guard"] = {
        "ok": guard.get("ok"), "errors_total": guard.get("errors_total"),
        "warnings_total": guard.get("warnings_total"),
        "counts": guard.get("counts"), "elapsed_s": guard.get("elapsed_s"),
    }
    info["staging"] = {
        "plan_node_count": staging.get("plan_node_count"),
        "split_nodes": staging.get("split_nodes"),
        "in_file_count": staging.get("in_file_count"),
        "in_arg_bytes": staging.get("in_arg_bytes"),
        "in_list": staging.get("in_list"),
        "runner_args_tail": (staging.get("runner_args") or [])[-12:],
    }
    info["compile_ms"] = comp.get("elapsed_ms")
    info["device"] = {
        "rc": dev.get("rc"), "timeout": dev.get("timeout"),
        "elapsed_s": dev.get("elapsed_s"), "device_log": dev.get("device_log"),
        "probe": dev.get("probe"),
        "steps_tail": [
            {k: s.get(k) for k in ("step", "rc", "timeout", "elapsed_s")}
            for s in (dev.get("steps") or [])[-8:] if isinstance(s, dict)
        ],
    }
    info["golden_path"] = (report.get("golden") or {}).get("path") if isinstance(
        report.get("golden"), dict) else None
    info["report_generated_at"] = report.get("generated_at")
    info["report_precision_requested"] = report.get("precision_requested")
    info["blockers"] = [
        {"stage": b.get("stage"), "code": b.get("code"), "message": _tail(b.get("message"), 500)}
        for b in (report.get("blockers") or []) if isinstance(b, dict)
    ]
    return issues, info


def _safe_unlink(path: str) -> None:
    """Remove a stale report produced only by this queue (must be a file)."""
    if not path:
        return
    try:
        if os.path.isfile(path) or os.path.islink(path):
            os.unlink(path)
    except OSError:
        pass


def _env_for_e2e() -> Dict[str, str]:
    env = os.environ.copy()
    env["PYTHONHASHSEED"] = "0"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return env


def _write_log(path: str, argv: Sequence[str], res: Dict[str, Any]) -> None:
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            f.write("argv=%r\nrc=%r timeout=%r elapsed_s=%r\n" % (
                list(argv), res.get("rc"), res.get("timeout"), res.get("elapsed_s")))
            f.write("--- stdout ---\n")
            f.write(res.get("stdout") or "")
            f.write("\n--- stderr ---\n")
            f.write(res.get("stderr") or "")
            f.write("\n")
    except Exception:
        pass


def _call_health(health_fn, adb: str, serial: str) -> Dict[str, Any]:
    try:
        return health_fn(adb, serial, timeout=HEALTH_TIMEOUT_S)
    except TypeError:
        try:
            return health_fn(adb, serial)
        except Exception as exc:
            return {"ok": False, "reason": "health_fn failed: %s: %s" % (
                type(exc).__name__, exc), "boot_id": None, "root_uid_0": False}
    except Exception as exc:
        return {"ok": False, "reason": "health_fn failed: %s: %s" % (
            type(exc).__name__, exc), "boot_id": None, "root_uid_0": False}


def _call_runner(runner_fn, argv: Sequence[str], timeout: float,
                 env: Dict[str, str]) -> Dict[str, Any]:
    try:
        r = runner_fn(list(argv), timeout, env)
        if not isinstance(r, dict):
            return {"rc": 125, "timeout": False, "elapsed_s": 0.0, "stdout": "",
                    "stderr": "runner returned non-dict"}
        r.setdefault("rc", 125)
        r.setdefault("timeout", False)
        r.setdefault("elapsed_s", 0.0)
        r.setdefault("stdout", "")
        r.setdefault("stderr", "")
        return r
    except Exception as exc:
        return {"rc": 125, "timeout": False, "elapsed_s": 0.0, "stdout": "",
                "stderr": "%s: %s" % (type(exc).__name__, exc)}


def _new_queue_result(plan: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "schema": SCHEMA, "tool": TOOL, "version": VERSION, "mode": "device",
        "device_access": True, "executed": False, "status": "running", "ok": False,
        "generated_at": _utc_now(), "started_at": _utc_now(), "finished_at": None,
        "run_ts": plan.get("run_ts"),
        "out_dir": plan.get("out_dir"),
        "reports_dir": plan.get("reports_dir"),
        "device_report_dir": plan.get("device_report_dir"),
        "adb": plan.get("adb"), "serial": plan.get("serial"),
        "remote_root": plan.get("remote_root"), "runner": plan.get("runner"),
        "device_lock": DEVICE_LOCK,
        "plan_summary": plan.get("summary"),
        "health": [],
        "snapshot": plan.get("snapshot"),
        "snapshot_checks": [],
        "steps": [], "probe": None,
        "bench": None, "summary": {},
        "blockers": [],
    }


def _save_running(out_dir: str, result: Dict[str, Any]) -> None:
    try:
        _write_json_atomic(os.path.join(out_dir, "results.json"), result)
    except Exception:
        pass


def _finish_result(plan: Dict[str, Any], result: Dict[str, Any], out_dir: str,
                   health_fn, command_runner, status_override: Optional[str] = None) -> Dict[str, Any]:
    """Write final artifacts and return the result dict.  Never raises for write errors."""
    result["finished_at"] = _utc_now()
    if status_override:
        result["status"] = status_override
    result["ok"] = result.get("status") == "pass"
    _save_running(out_dir, result)
    ts = plan.get("run_ts") or datetime.now().strftime("%Y%m%d_%H%M%S")
    devdir = plan.get("device_report_dir") or DEFAULT_DEVICE_REPORT_DIR
    if result.get("executed"):
        try:
            dev_path = os.path.join(devdir, "p4_device_%s.json" % ts)
            _write_json_atomic(dev_path, result)
            result["device_report_path"] = dev_path
            # Include queue path for readers who loaded the in-memory dict before write.
            _write_json_atomic(os.path.join(out_dir, "results.json"), result)
        except Exception as exc:
            result.setdefault("summary", {})["artifact_write_error"] = "%s: %s" % (
                type(exc).__name__, exc)
    return result


def run_queue(plan: Dict[str, Any], *,
              health_fn=health_check,
              command_runner=_run_cmd,
              snapshot_root: str = ROOT,
              write_bench: bool = True) -> Dict[str, Any]:
    """Execute a ready plan (``--device`` mode).  Stops on first failure."""
    out_dir = os.path.abspath(plan.get("out_dir") or "/tmp/xmnpu_p4_queue_unknown")
    result = _new_queue_result(plan)
    if not plan.get("summary", {}).get("ready"):
        result["status"] = "blocked"
        result["ok"] = False
        result["blockers"] = list(plan.get("summary", {}).get("blockers") or [])
        result["executed"] = False
        _finish_result(plan, result, out_dir, health_fn, command_runner)
        # Do not write blocked plan into models/reports; only results.json already written.
        return result

    env = _env_for_e2e()
    adb = plan.get("adb") or DEFAULT_ADB
    serial = plan.get("serial") or DEFAULT_SERIAL
    reports_dir = os.path.abspath(plan.get("reports_dir") or DEFAULT_REPORTS)
    os.makedirs(os.path.join(out_dir, "logs"), exist_ok=True)
    os.makedirs(os.path.join(out_dir, "preflight_reports"), exist_ok=True)
    os.makedirs(os.path.join(out_dir, "reports"), exist_ok=True)
    _save_running(out_dir, result)

    snap_map: Optional[Dict[str, str]] = None
    if plan.get("snapshot") and plan["snapshot"].get("file"):
        try:
            snap_map = load_snapshot(plan["snapshot"]["file"], snapshot_root)
        except Exception as exc:
            result["blockers"].append({
                "code": "E_SNAPSHOT_BAD",
                "message": "%s: %s" % (type(exc).__name__, exc)})
            result["summary"] = {"planned_models": len(plan.get("models", [])),
                                 "attempted_models": 0, "passed_models": 0,
                                 "status": "fail", "remaining_models": [
                                     m.get("id") for m in plan.get("models", [])]}
            result["status"] = "fail"
            result["executed"] = True
            return _finish_result(plan, result, out_dir, health_fn, command_runner)

    def _snap(label: str) -> Dict[str, Any]:
        if snap_map is None:
            return {"ok": True, "checked": 0, "label": label}
        v = verify_snapshot(snap_map, snapshot_root)
        v["label"] = label
        return v

    def _fail(code: str, message: str, stage: str, **extra: Any) -> Dict[str, Any]:
        result["blockers"].append({"code": code, "message": message, "stage": stage, **extra})
        result["status"] = "fail"
        return _finalize()

    def _health_entry(label: str, h: Dict[str, Any], issues: Optional[List[str]] = None) -> Dict[str, Any]:
        entry = {
            "label": label, "ok": bool(h.get("ok")), "reason": h.get("reason"),
            "checked_at": h.get("checked_at"), "boot_id": h.get("boot_id"),
            "root_uid_0": h.get("root_uid_0"), "uptime_s": h.get("uptime_s"),
            "mem_avail_kb": h.get("mem_avail_kb"),
            "fsr4_npu_rc": h.get("fsr4_npu_rc"),
        }
        if issues is not None:
            entry["issues"] = list(issues)
        result["health"].append(entry)
        return entry

    finalize_called = False

    def _finalize() -> Dict[str, Any]:
        nonlocal finalize_called
        if finalize_called:
            return result
        finalize_called = True
        # Fill remaining model ids and final summary; final health/snapshot
        # are handled by the caller before this is invoked except early fails.
        attempts = [s for s in result["steps"] if s.get("kind") != "pl1_probe"]
        passed = [s["id"] for s in attempts if s.get("status") == "pass"]
        failed = [s["id"] for s in attempts if s.get("status") == "fail"]
        attempted = [s["id"] for s in attempts]
        remaining = [m["id"] for m in plan.get("models", []) if m["id"] not in attempted]
        result["summary"] = {
            "planned_models": len(plan.get("models", [])),
            "attempted_models": len(attempted),
            "passed_models": len(passed),
            "passed_ids": passed,
            "failed_ids": failed,
            "remaining_models": remaining,
            "status": result.get("status"),
            "probe_status": (result.get("probe") or {}).get("status"),
            "bench_written": result.get("bench_path"),
        }
        # Device summary artifact is written only for a real attempted run,
        # except early precondition failures (status blocked) are /tmp-only.
        return _finish_result(plan, result, out_dir, health_fn, command_runner)

    # ---- baseline health + snapshot ----------------------------------------
    h0 = _call_health(health_fn, adb, serial)
    _health_entry("before_queue", h0)
    if not h0.get("ok"):
        return _fail("E_HEALTH_BEFORE_QUEUE",
                     "queue aborted before any device run: health not ok: %s" % (
                         h0.get("reason") or "unknown"), "health_before_queue")
    baseline_boot = h0.get("boot_id")
    s0 = _snap("before_queue")
    result["snapshot_checks"].append(s0)
    if not s0.get("ok"):
        return _fail("E_SNAPSHOT_MISMATCH",
                     "snapshot mismatch before queue: missing=%s changed=%s" % (
                         s0.get("missing_count"), s0.get("changed_count")),
                     "snapshot_before_queue")
    result["executed"] = True

    def _validate_step_report(step: Dict[str, Any], kind: str) -> Tuple[List[str], Dict[str, Any], Optional[dict]]:
        rpath = step["preflight_report"] if kind == "preflight" else step["device_report"]
        try:
            rep = _read_json(rpath)
        except Exception as exc:
            return (["E_%s_REPORT_MISSING: %s: %s" % (
                kind.upper(), rpath, exc)], {}, None)
        if kind == "preflight":
            issues, info = _validate_local_report(rep, step)
        else:
            issues, info = _validate_device_report(rep, step)
        return issues, info, rep

    def _run_model(step: Dict[str, Any]) -> bool:
        mid = str(step["id"])
        rec: Dict[str, Any] = {
            "kind": step.get("kind"), "id": mid, "status": "running",
            "plan_sha256_expected": step.get("plan_sha256"),
            "plan_bytes_expected": step.get("plan_bytes"),
            "tile_backend_expected": step.get("tile_backend"),
            "timeout_s": step.get("timeout_s"),
            "logs": {},
        }
        result["steps"].append(rec)

        def _record_fail(code: str, message: str, stage: str) -> bool:
            rec["status"] = "fail"
            rec["failed_stage"] = stage
            rec["error"] = {"code": code, "message": message}
            result["status"] = "fail"
            result["blockers"].append({
                "code": code, "message": message, "stage": stage, "model": mid})
            _save_running(out_dir, result)
            return False

        # snapshot before step
        s_before = _snap("before_%s" % mid)
        result["snapshot_checks"].append(s_before)
        rec["snapshot_before"] = s_before
        if not s_before.get("ok"):
            return _record_fail(
                "E_SNAPSHOT_MISMATCH",
                "snapshot mismatch before model %s: missing=%s changed=%s" % (
                    mid, s_before.get("missing_count"), s_before.get("changed_count")),
                "snapshot_before_model")

        # health before local preflight
        hb = _call_health(health_fn, adb, serial)
        hbi = health_issues(hb, hb, baseline_boot)
        _health_entry("before_model_%s" % mid, hb, hbi)
        rec["health_before_model"] = {
            "ok": hb.get("ok"), "boot_id": hb.get("boot_id"),
            "issues": hbi, "mem_avail_kb": hb.get("mem_avail_kb")}
        if hbi:
            return _record_fail("E_HEALTH_BEFORE_MODEL",
                                "health check before model %s failed: %s" % (
                                    mid, "; ".join(hbi)), "health_before_model")

        # fresh local preflight in a separate dir/report; stale reports removed
        _safe_unlink(step["preflight_report"])
        _safe_unlink(step["device_report"])
        pre_log = os.path.join(out_dir, "logs", "%s.preflight.log" % mid)
        pre_res = _call_runner(
            command_runner, step["preflight_argv"],
            float(step.get("preflight_timeout_s") or (
                int(step.get("timeout_s") or 150) + DEFAULT_PREFLIGHT_GRACE)), env)
        _write_log(pre_log, step["preflight_argv"], pre_res)
        rec["logs"]["preflight"] = pre_log
        pre_host = {
            "rc": pre_res.get("rc"), "timeout": pre_res.get("timeout"),
            "elapsed_s": pre_res.get("elapsed_s"),
            "stderr_tail": _tail(pre_res.get("stderr"), 1200),
        }
        rec["host_preflight"] = pre_host
        pre_issues, pre_info, pre_rep = _validate_step_report(step, "preflight")
        rec["preflight"] = pre_info
        if pre_res.get("rc") != 0 or pre_res.get("timeout") or pre_issues:
            msg = "preflight failed: host rc=%s timeout=%s issues=%s" % (
                pre_res.get("rc"), pre_res.get("timeout"), pre_issues)
            if pre_res.get("stderr"):
                msg += " stderr=%r" % _tail(pre_res.get("stderr"), 400)
            return _record_fail("E_PREFLIGHT_FAILED", msg, "local_preflight")

        # health immediately before device invocation
        hbd = _call_health(health_fn, adb, serial)
        hbdi = health_issues(hb, hbd, baseline_boot)
        _health_entry("before_device_%s" % mid, hbd, hbdi)
        rec["health_before_device"] = {
            "ok": hbd.get("ok"), "boot_id": hbd.get("boot_id"),
            "issues": hbdi, "mem_avail_kb": hbd.get("mem_avail_kb")}
        if hbdi:
            return _record_fail("E_HEALTH_BEFORE_DEVICE",
                                "health check before device %s failed: %s" % (
                                    mid, "; ".join(hbdi)), "health_before_device")

        dev_log = os.path.join(out_dir, "logs", "%s.device.log" % mid)
        dev_res = _call_runner(
            command_runner, step["device_argv"],
            float(step.get("device_timeout_s") or (
                int(step.get("timeout_s") or 150) + DEFAULT_DEVICE_GRACE)), env)
        _write_log(dev_log, step["device_argv"], dev_res)
        rec["logs"]["device"] = dev_log
        rec["host_device"] = {
            "rc": dev_res.get("rc"), "timeout": dev_res.get("timeout"),
            "elapsed_s": dev_res.get("elapsed_s"),
            "stderr_tail": _tail(dev_res.get("stderr"), 1200),
        }

        # health after device ALWAYS (even if host command timed out/failed)
        hda = _call_health(health_fn, adb, serial)
        hdai = health_issues(hbd, hda, baseline_boot)
        _health_entry("after_device_%s" % mid, hda, hdai)
        rec["health_after_device"] = {
            "ok": hda.get("ok"), "boot_id": hda.get("boot_id"),
            "issues": hdai, "mem_avail_kb": hda.get("mem_avail_kb")}

        s_after = _snap("after_%s" % mid)
        result["snapshot_checks"].append(s_after)
        rec["snapshot_after"] = s_after

        dev_issues, dev_info, _dev_rep = _validate_step_report(step, "device")
        rec["device"] = dev_info
        errs: List[str] = []
        if dev_res.get("rc") != 0:
            errs.append("host device command rc=%s" % dev_res.get("rc"))
        if dev_res.get("timeout"):
            errs.append("host device command timeout (killed process group)")
        if hdai:
            errs.extend("health: %s" % x for x in hdai)
        if not s_after.get("ok"):
            errs.append("snapshot mismatch after device")
        if dev_issues:
            errs.extend(dev_issues)

        # collect bench_model performance from queue device report (offline read)
        if not errs:
            try:
                perf = B.bench_model(mid, os.path.join(out_dir, "reports"))
                rec["performance"] = {
                    k: perf.get(k) for k in (
                        "id", "ok", "plan_sha256", "plan_bytes", "plan_node_count",
                        "split_nodes", "staging", "host", "device_timing", "memory",
                        "accuracy", "performance", "error")
                }
            except Exception as exc:
                rec["performance"] = {"ok": False,
                                      "error": "%s: %s" % (type(exc).__name__, exc)}
            rec["status"] = "pass"
            _save_running(out_dir, result)
            return True

        msg = "; ".join(errs)
        return _record_fail("E_DEVICE_STEP_FAILED", msg, "device_or_postcheck")

    # ---- models -------------------------------------------------------------
    for step in plan.get("models", []):
        if not step.get("ready"):
            result["status"] = "fail"
            result["blockers"].append({
                "code": "E_STEP_NOT_READY",
                "message": "plan model %s is not ready" % step.get("id"),
                "model": step.get("id")})
            break
        try:
            ok = _run_model(step)
        except Exception as exc:
            msg = "internal error in model %s: %s: %s" % (
                step.get("id"), type(exc).__name__, exc)
            if result["steps"] and result["steps"][-1].get("id") == step.get("id"):
                result["steps"][-1]["status"] = "fail"
                result["steps"][-1]["error"] = {"code": "E_QUEUE_INTERNAL", "message": msg}
            result["status"] = "fail"
            result["blockers"].append({
                "code": "E_QUEUE_INTERNAL", "message": msg, "stage": "model",
                "model": step.get("id")})
            break
        if not ok:
            break
    if result["status"] == "running":
        all_models_attempted = len(result["steps"]) == len(plan.get("models", []))
        if all_models_attempted and all(s.get("status") == "pass" for s in result["steps"]):
            # optional probe
            probe = plan.get("probe")
            if probe:
                if not probe.get("ready"):
                    result["probe"] = {
                        "id": probe.get("id"), "status": "skipped_pending",
                        "ready": False, "note": probe.get("note"),
                    }
                else:
                    result["probe"] = {"id": probe.get("id"), "status": "running"}
                    pblk = {"id": probe.get("id"), "status": "running",
                            "argv": probe.get("argv")}
                    result["steps"].append({"kind": "pl1_probe", **pblk})
                    prec = result["steps"][-1]
                    s_before = _snap("before_pl1_probe")
                    result["snapshot_checks"].append(s_before)
                    hb = _call_health(health_fn, adb, serial)
                    hbi = health_issues(hb, hb, baseline_boot)
                    _health_entry("before_pl1_probe", hb, hbi)
                    probe_errs: List[str] = []
                    if hbi:
                        probe_errs.extend("health before probe: %s" % x for x in hbi)
                    if not s_before.get("ok"):
                        probe_errs.append("snapshot mismatch before probe")
                    pres: Dict[str, Any] = {"rc": 125, "timeout": False, "elapsed_s": 0.0}
                    probe_ran = not probe_errs
                    if probe_ran:
                        logp = os.path.join(out_dir, "logs", "pl1_probe.log")
                        pres = _call_runner(
                            command_runner, probe["argv"],
                            float(probe.get("timeout_s") or DEFAULT_PL1_TIMEOUT), env)
                        _write_log(logp, probe["argv"], pres)
                        prec["log"] = logp
                    hda = _call_health(health_fn, adb, serial)
                    hdai = health_issues(hb, hda, baseline_boot)
                    _health_entry("after_pl1_probe", hda, hdai)
                    s_after = _snap("after_pl1_probe")
                    result["snapshot_checks"].append(s_after)
                    if hdai:
                        probe_errs.extend("health after probe: %s" % x for x in hdai)
                    if not s_after.get("ok"):
                        probe_errs.append("snapshot mismatch after probe")
                    if probe_ran and pres.get("rc") != 0:
                        probe_errs.append("probe rc=%s" % pres.get("rc"))
                    if probe_ran and pres.get("timeout"):
                        probe_errs.append("probe timeout")
                    prec.update({
                        "host": {"rc": pres.get("rc"), "timeout": pres.get("timeout"),
                                 "elapsed_s": pres.get("elapsed_s"),
                                 "stderr_tail": _tail(pres.get("stderr"), 1200)},
                        "health_before": {"ok": hb.get("ok"), "boot_id": hb.get("boot_id")},
                        "health_after": {"ok": hda.get("ok"), "boot_id": hda.get("boot_id")},
                        "snapshot_before": s_before, "snapshot_after": s_after,
                    })
                    if probe_errs:
                        prec["status"] = "fail"
                        prec["errors"] = probe_errs
                        result["probe"].update({"status": "fail", "errors": probe_errs})
                        result["status"] = "fail"
                        result["blockers"].append({
                            "code": "E_PL1_PROBE_FAILED",
                            "message": "; ".join(probe_errs), "stage": "pl1_probe"})
                    else:
                        prec["status"] = "pass"
                        result["probe"].update({"status": "pass"})
            if result["status"] == "running":
                result["status"] = "pass"

    # ---- queue-level post checks -------------------------------------------
    # Always check health after the queue (even on failure) to preserve evidence.
    ha = _call_health(health_fn, adb, serial)
    hai = health_issues({"ok": True, "boot_id": baseline_boot, "root_uid_0": True},
                        ha, baseline_boot)
    _health_entry("after_queue", ha, hai)
    if hai:
        result["blockers"].append({
            "code": "E_HEALTH_AFTER_QUEUE",
            "message": "; ".join(hai), "stage": "health_after_queue"})
        if result["status"] == "pass":
            result["status"] = "fail"
    s_end = _snap("after_queue")
    result["snapshot_checks"].append(s_end)
    if not s_end.get("ok"):
        result["blockers"].append({
            "code": "E_SNAPSHOT_MISMATCH",
            "message": "snapshot mismatch after queue: missing=%s changed=%s" % (
                s_end.get("missing_count"), s_end.get("changed_count")),
            "stage": "snapshot_after_queue"})
        if result["status"] == "pass":
            result["status"] = "fail"

    # Ensure every planned model is accounted for; if not attempted -> fail.
    attempted = [s for s in result["steps"] if s.get("kind") != "pl1_probe"]
    if result["status"] == "pass" and len(attempted) != len(plan.get("models", [])):
        result["status"] = "fail"
        result["blockers"].append({
            "code": "E_QUEUE_INCOMPLETE",
            "message": "not all planned models were attempted"})
    if result["status"] == "running":
        result["status"] = "fail"
        result["blockers"].append({"code": "E_QUEUE_INTERNAL",
                                   "message": "queue ended in running state"})

    # Build optional bench aggregate from the queue's own device reports.
    passed_ids = [s["id"] for s in attempted if s.get("status") == "pass"]
    if write_bench and passed_ids:
        try:
            bench_obj = B.build_bench(os.path.join(out_dir, "reports"), passed_ids)
            bench_path = os.path.join(
                os.path.abspath(plan.get("device_report_dir") or DEFAULT_DEVICE_REPORT_DIR),
                "p4_device_bench_%s.json" % (plan.get("run_ts") or "unknown"))
            _write_json_atomic(bench_path, bench_obj)
            result["bench"] = {
                "path": bench_path,
                "summary": bench_obj.get("summary"),
                "models_ok": (bench_obj.get("summary") or {}).get("models_ok"),
            }
            result["bench_path"] = bench_path
        except Exception as exc:
            result["bench"] = {"error": "%s: %s" % (type(exc).__name__, exc)}
    return _finalize()


# ---------------------------------------------------------------------------
# CLI.
# ---------------------------------------------------------------------------

def _build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description=(
            "P4 device queue prep/execution for the 15 M1 models (+ optional int8 / "
            "P-L1 v2 probe). --dry-run never touches adb; --device is only for a "
            "lead-approved frozen window and stops on first failure."
        )
    )
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true",
                      help="print the queue plan; never invokes adb/E2E/device")
    mode.add_argument("--device", action="store_true",
                      help="execute the guarded queue (lead-approved frozen window only)")
    ap.add_argument("--version", action="version", version="%(prog)s " + VERSION)
    ap.add_argument("--models", default=",".join(MODEL_IDS),
                    help="comma-separated subset of the 15 frozen M1 models")
    ap.add_argument("--include-int8", action="store_true",
                    help="append mobilenetv2_int8 + shufflenetv2_int8 when their reports are ready")
    ap.add_argument("--include-pl1", action="store_true",
                    help="append the optional P-L1-pack-v2 probe step")
    ap.add_argument("--pl1-command", default=None,
                    help="explicit host command for the P-L1 v2 probe (no shell; split with shlex)")
    ap.add_argument("--pl1-timeout", type=int, default=DEFAULT_PL1_TIMEOUT)
    ap.add_argument("--reports-dir", default=DEFAULT_REPORTS)
    ap.add_argument("--device-report-dir", default=DEFAULT_DEVICE_REPORT_DIR,
                    help="where p4_device_*.json summaries are written (not m1_*.json)")
    ap.add_argument("--work-root", default=None,
                    help="planned queue work root (default /tmp/xmnpu_p4_queue_<ts>)")
    ap.add_argument("--out-dir", default=None,
                    help="queue out dir (default /tmp/xmnpu_p4_queue_<ts>)")
    ap.add_argument("--timeout", type=int, default=DEFAULT_MODEL_TIMEOUT,
                    help="per-model device timeout seconds (default 150)")
    ap.add_argument("--preflight-grace", type=int, default=DEFAULT_PREFLIGHT_GRACE)
    ap.add_argument("--device-grace", type=int, default=DEFAULT_DEVICE_GRACE)
    ap.add_argument("--adb", default=None)
    ap.add_argument("--serial", default=None)
    ap.add_argument("--runner", default=None)
    ap.add_argument("--remote-root", default=None)
    ap.add_argument("--snapshot-file", default=None,
                    help="optional frozen snapshot JSON to verify before/after every step")
    ap.add_argument("--json", action="store_true", help="with --device print full result JSON")
    ap.add_argument("--out", default=None,
                    help="with --dry-run only: also write plan JSON to this path")
    return ap


def _format_device_summary(result: Dict[str, Any]) -> str:
    lines: List[str] = []
    lines.append("xmnpu_p4_queue: status=%s ok=%s executed=%s out=%s" % (
        result.get("status"), result.get("ok"), result.get("executed"), result.get("out_dir")))
    for s in result.get("steps", []):
        if s.get("kind") == "pl1_probe":
            continue
        dev = (s.get("device") or {}).get("device_compare") or {}
        lines.append("  %-20s status=%-5s plan=%s max_abs=%s fail=%s" % (
            s.get("id"), s.get("status"),
            str(s.get("plan_sha256_expected") or "")[:12],
            dev.get("max_abs"), dev.get("fail_count")))
    if result.get("probe"):
        lines.append("  probe: %s" % result["probe"].get("status"))
    if result.get("blockers"):
        for b in result["blockers"][:8]:
            lines.append("  BLOCKER %s: %s" % (b.get("code"), _tail(b.get("message"), 300)))
    if result.get("device_report_path"):
        lines.append("  device_report: %s" % result["device_report_path"])
    if result.get("bench_path"):
        lines.append("  bench: %s" % result["bench_path"])
    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = _build_parser()
    args = ap.parse_args(argv)
    ids = [x.strip() for x in str(args.models).split(",") if x.strip()]
    try:
        plan = build_queue(
            reports_dir=args.reports_dir,
            ids=ids,
            include_int8=args.include_int8,
            include_pl1=args.include_pl1,
            pl1_command=args.pl1_command,
            pl1_timeout=args.pl1_timeout,
            out_dir=args.out_dir or args.work_root,
            device_report_dir=args.device_report_dir,
            model_timeout=args.timeout,
            snapshot_file=args.snapshot_file,
            adb=args.adb, serial=args.serial, runner=args.runner,
            remote_root=args.remote_root,
            preflight_grace=args.preflight_grace,
            device_grace=args.device_grace,
        )
    except Exception as exc:
        print("xmnpu_p4_queue: plan error: %s: %s" % (type(exc).__name__, exc),
              file=sys.stderr)
        return 2
    if args.dry_run:
        if args.out:
            try:
                _write_json_atomic(args.out, plan)
            except Exception as exc:
                print("xmnpu_p4_queue: cannot write %s: %s" % (args.out, exc),
                      file=sys.stderr)
                return 2
        print(json.dumps(plan, ensure_ascii=False, indent=2))
        return 0 if plan["summary"]["ready"] else 1

    # --device: execute only a fully ready plan.
    if not plan["summary"]["ready"]:
        print(json.dumps(plan, ensure_ascii=False, indent=2), file=sys.stderr)
        print("xmnpu_p4_queue: refusing device execution: plan not ready", file=sys.stderr)
        return 2
    result = run_queue(plan)
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        print(_format_device_summary(result))
    return 0 if result.get("status") == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
