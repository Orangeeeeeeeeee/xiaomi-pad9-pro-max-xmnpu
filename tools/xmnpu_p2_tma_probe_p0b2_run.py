#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""P2-AB2b-W4bLite single-window device runner (dispatch=2, K=2, B box rows=2).

Offline phase 2026-12-29: this file is implemented and unit-tested on the
host; NO device window has been executed.  The only allowed device path is
one lead-approved ``--run --confirm-window`` window, which:
  * first runs the host guard strict preflight (and the --no-waiver negative
    check, which must still FAIL with 12 policy findings);
  * checks the pinned boot_id through health_before/health_after/transition;
  * pushes the NEW K=2 W4b ELF, the W4b plan, the 32 KiB sentinel input and
    a timestamped run script into one remote timestamp directory;
  * inside that script acquires the device lock (flock .devlock) and verifies
    the remote xmnpu_kgraph_run SHA256 *inside the lock* against the pinned
    6cccfb7a… (Q45 G1 gate; missing/mismatch is fail-closed, never recorded
    only);
  * runs xmnpu_kgraph_run under ``timeout 30`` exactly once (attempts=1,
    retry=false, variant_switch=false);
  * pulls out.bin and compares out[0:4096] (C rows 0 and 1) byte-for-byte
    with the H1 expected matrix, classifying the pair against every
    hypothesis (FMA/two-step rounding, init, order, A/B/C offset, TMA-vs-VMEM
    row offset);
  * treats NaN/inf/garbage/zero row/missing row/short output/hang/timeout/
    runner failure as fail-closed FROZEN (no retry);
  * writes result.json/out.bin/runner.txt/health_*.json/guard_summary.txt/
    sha256sums.txt/run script, plus FROZEN.json on any failure;
  * removes only this round's remote timestamp directory.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shlex
import struct
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

import xmnpu_p2_gemm_static_device as SD  # noqa: E402
import xmnpu_p2_tma_probe_p0b2 as P8  # noqa: E402

ART_DIR = os.path.join(ROOT, "artifacts", "xmnpu", "p2gemm_static",
                       "ab2b_p0b2")
GUARD = os.path.join(HERE, "xmnpu_guard.py")
EVIDENCE_PARENT = os.path.join(ROOT, "artifacts", "xmnpu", "p2gemm_static")

ELF_NAME = P8.elf_name_for_sha(P8.P0B2_ELF_SHA256)
PLAN_NAME = P8.P0B2_STEM + ".xkg"
INPUT_NAME = P8.P0B2_STEM + ".input.bin"
EXPECTED_NAME = P8.P0B2_STEM + ".expected.bin"
OUT_NAME = "out_tma_probe_ab2b_p0b2.bin"
RUN_SCRIPT_NAME = "run_tma_probe_ab2b_p0b2.sh"
TIMEOUT_S = 30
IN_BUF = "ab"
OUT_BUF = "c"
EXPECTED_BYTES = 4096          # C rows 0,1 H1; rows 2..7 sentinel
EXPECTED_ROWS = 8
SENTINEL_BYTE = 0x55
ROW_BYTES = 2048
OUTPUT_BYTES = 16384           # full C buffer; rows 2..7 must stay 0x55
REMOTE_RUNNER_PATH = SD.DEV_ROOT + "/xmnpu/xmnpu_kgraph_run"
REMOTE_RUNNER_REL = "../xmnpu_kgraph_run"

# Q45 G1 gate: the remote runner SHA256 is computed and enforced inside the
# device lock; mismatch or missing file is fail-closed (it does NOT merely
# get recorded in evidence).
REMOTE_RUNNER_SHA256 = (
    "6cccfb7a793bb13130bb0d677662bb0c5d35f2ced6a30366e5c13cfad6713986")

RESULT_MATRIX = tuple(
    {"observation": m["observation"],
     "classification": m["classification"],
     "interpretation": m["interpretation"],
     "next_step": m["next"]}
    for m in P8.P0B2_RESULT_MATRIX
)

PINNED = {
    ELF_NAME: (2696,
               "9bda4e7d3d0dddd23f96795f0eb0af49af82275febf8e1c37f2bf7a0c43f3c40"),
    PLAN_NAME: (1024,
                "fc939bffefeea17c94bd9cab8eafe0d169cfe3010e2ed6eeb6c35edadfec553d"),
    INPUT_NAME: (32768,
                 "ed13298534e49ca7734f94bb4524255bf89ac5a9f4cebc79cdd3e341119fcb4f"),
    EXPECTED_NAME: (4096,
                    "a3521e7ec334ef541c0ed2d1ea6f4105fe817cc8273d1eae5b7bf2de4f553eba"),
    "meta.json": (26776,
                  "f79096e7c169939276bc897ed664db85616a4c5b3cfff79b7bb603e1002ecb4e"),
    "SHA256SUMS": (485,
                   "398f3522fbd8973d658cd460cfe61e02fac0ca57d938d72d3a7c1fd7aada9ccb"),
}
GUARD_PASS_RE = re.compile(r": PASS \(strict=True errors=0\b")
GUARD_NOWAIVER_FAIL = "FAIL (strict=True errors=12"


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: str) -> str:
    with open(path, "rb") as fh:
        return _sha256_bytes(fh.read())


def _write_json(path: str, obj) -> None:
    with open(path, "w") as fh:
        json.dump(obj, fh, ensure_ascii=False, indent=2)


def check_artifacts(art_dir: str = ART_DIR) -> list[str]:
    problems: list[str] = []
    if not os.path.isdir(art_dir):
        return ["artifact directory missing: %s" % art_dir]
    present = set(os.listdir(art_dir))
    expected = set(PINNED)
    if present - expected:
        problems.append("unexpected artifact files: %s"
                        % ", ".join(sorted(present - expected)))
    if expected - present:
        problems.append("missing artifact files: %s"
                        % ", ".join(sorted(expected - present)))
    for name, (size, sha) in PINNED.items():
        path = os.path.join(art_dir, name)
        if not os.path.isfile(path):
            continue
        with open(path, "rb") as fh:
            data = fh.read()
        if size and len(data) != size:
            problems.append("%s size %d != %d" % (name, len(data), size))
        if sha and _sha256_bytes(data) != sha:
            problems.append("%s sha256 mismatch" % name)
    if not problems:
        issues = P8.check_probe_p0b2_artifacts(art_dir)
        problems.extend("generator check: %s" % x for x in issues)
        try:
            meta = P8.load_probe_p0b2_meta(art_dir)
            if int(meta.get("compare_bytes", 0)) != EXPECTED_BYTES:
                problems.append("meta compare_bytes != %d" % EXPECTED_BYTES)
            if meta.get("compare_range") != "out[0:4096]":
                problems.append("meta compare_range != out[0:4096]")
            if int(meta.get("expected_bytes", 0)) != EXPECTED_BYTES:
                problems.append("meta expected_bytes != %d" % EXPECTED_BYTES)
            if int(meta.get("input_bytes", 0)) != 32768:
                problems.append("meta input_bytes != 32768")
            if int(meta.get("output_bytes", 0)) != OUTPUT_BYTES:
                problems.append("meta output_bytes != %d" % OUTPUT_BYTES)
            if meta.get("elf_name") != ELF_NAME:
                problems.append("meta elf_name mismatch")
            if meta.get("plan_name") != PLAN_NAME:
                problems.append("meta plan_name mismatch")
            if meta.get("sha256") != P8.P0B2_ELF_SHA256:
                problems.append("meta ELF sha mismatch")
            if meta.get("plan_sha256") != P8.P0B2_PLAN_SHA256:
                problems.append("meta plan sha mismatch")
            if int(meta.get("plan", {}).get("dispatch", 0)) != 2:
                problems.append("meta plan dispatch != 2")
            if int(meta.get("plan", {}).get("K", 0)) != 2:
                problems.append("meta plan K != 2")
            if meta.get("device_verified") is not False:
                problems.append("meta device_verified must be false")
            if meta.get("guard", {}).get("contract") != P8.P0B2_CONTRACT_NAME:
                problems.append("meta guard contract mismatch")
            if meta.get("undefined_rows") != list(P8.P0B2_UNDEFINED_ROWS):
                problems.append("meta undefined_rows mismatch")
            if meta.get("classification") != list(P8.P0B2_CLASSIFICATIONS):
                problems.append("meta classification list mismatch")
            if meta.get("new_elf", {}).get("reuses_frozen_elf") is not False:
                problems.append("meta new_elf must not reuse a frozen ELF")
        except Exception as e:  # noqa: BLE001
            problems.append("meta parse failed: %s" % e)
    return problems


def guard_summary_ok(output: str, rc: int) -> bool:
    if rc != 0:
        return False
    return any(GUARD_PASS_RE.search(line) for line in output.splitlines())


def run_guard(art_dir: str = ART_DIR,
              no_waiver: bool = False) -> tuple[bool, str, int]:
    plan_path = os.path.join(art_dir, PLAN_NAME)
    cmd = [sys.executable, GUARD, "plan", "--summary"]
    if no_waiver:
        cmd.append("--no-waiver")
    cmd += ["--elf-root", art_dir, plan_path]
    try:
        cp = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True,
                            timeout=120, check=False)
    except Exception as e:  # noqa: BLE001
        return False, "guard invocation failed: %s" % e, -1
    output = (cp.stdout or "") + (cp.stderr or "")
    if guard_summary_ok(output, cp.returncode):
        return True, output, cp.returncode
    try:
        cp2 = subprocess.run(
            [sys.executable, GUARD, "plan", "--elf-root", art_dir, plan_path],
            cwd=ROOT, capture_output=True, text=True, timeout=120, check=False)
        detail = (cp2.stdout or "") + (cp2.stderr or "")
        if detail:
            output += "\n" + detail
    except Exception as e:  # noqa: BLE001
        output += "\nguard detail invocation failed: %s" % e
    return False, output, cp.returncode


def preflight_problems(art_dir: str = ART_DIR) -> tuple[list[str], str]:
    """Host-only preflight: pins/recipe + guard strict PASS + no-waiver FAIL 12.

    Runs before any adb/su call and is repeated at the top of run_once.
    """
    problems = check_artifacts(art_dir)
    guard_ok, guard_out, _rc = run_guard(art_dir)
    if not guard_ok:
        problems.append("guard strict precheck did not report PASS")
    # Negative: --no-waiver must still FAIL with exactly the 12 policy
    # findings.  A waiver must never hide a structural error.
    neg_ok, neg_out, neg_rc = run_guard(art_dir, no_waiver=True)
    if (neg_ok or neg_rc == 0
            or GUARD_NOWAIVER_FAIL not in neg_out):
        problems.append("guard --no-waiver negative check != 12 FAIL")
    guard_out = guard_out + "\n" + neg_out if neg_out else guard_out
    return problems, guard_out


def _run_script(remote_dir: str) -> str:
    return (
        "#!/system/bin/sh\n"
        "# P2-AB2b-W4bLite single-window run script (dispatch=2, K=2)\n"
        "# Acquires the device lock BEFORE verifying the remote runner SHA.\n"
        "# Precondition failures echo RUNNER_RC so they are never mislabeled\n"
        "# as a kernel hang or remote runner SHA failure.\n"
        # ``command exec`` prevents a POSIX special-builtin redirection
        # error from exiting before we can echo RUNNER_RC=91.
        "command exec 0< %s || { echo RUNNER_RC=91; exit 91; }\n"
        "flock -x 0 || { echo RUNNER_RC=92; exit 92; }\n"
        "echo LOCK_ACQUIRED=1\n"
        "cd %s || { echo RUNNER_RC=93; exit 93; }\n"
        "RUNNER=%s\n"
        "if [ ! -f \"$RUNNER\" ]; then\n"
        "  echo RUNNER_SHA256=MISSING\n"
        "  echo RUNNER_RC=94\n"
        "  exit 94\n"
        "fi\n"
        "RSHA=$(sha256sum \"$RUNNER\" 2>/dev/null | awk '{print $1}')\n"
        "echo RUNNER_SHA256=$RSHA\n"
        "if [ \"$RSHA\" != \"%s\" ]; then\n"
        "  echo RUNNER_SHA_MISMATCH=1\n"
        "  echo RUNNER_RC=95\n"
        "  exit 95\n"
        "fi\n"
        "echo RUNNER_SHA_VERIFIED=1\n"
        "export LD_LIBRARY_PATH=%s\n"
        "timeout %d %s --plan %s --elf-dir . "
        "--in-file %s:%s --out-file %s:%s\n"
        "rc=$?\n"
        "echo RUNNER_RC=$rc\n"
        "exit $rc\n"
    ) % (
        shlex.quote(SD.DEV_LOCK), shlex.quote(remote_dir),
        shlex.quote(REMOTE_RUNNER_REL), REMOTE_RUNNER_SHA256,
        shlex.quote(SD.LIB_PATH), TIMEOUT_S, shlex.quote(REMOTE_RUNNER_REL),
        shlex.quote(PLAN_NAME), IN_BUF, shlex.quote(INPUT_NAME),
        OUT_BUF, shlex.quote(OUT_NAME),
    )


def validate_timestamp(timestamp: str) -> None:
    if not re.fullmatch(r"\d{8}_\d{6}", timestamp or ""):
        raise ValueError("timestamp must be YYYYMMDD_HHMMSS")


def remote_dir_for(timestamp: str) -> str:
    validate_timestamp(timestamp)
    return SD.DEV_ROOT + "/xmnpu/p2gemm_tma_probe_ab2b_p0b2_" + timestamp


def evidence_dir_for(timestamp: str,
                     evidence_parent: str | None = None) -> str:
    validate_timestamp(timestamp)
    parent = evidence_parent or EVIDENCE_PARENT
    return os.path.join(parent,
                        "evidence_tma_probe_ab2b_p0b2_%s" % timestamp)


def _lane_pair(row: bytes) -> tuple[float, float]:
    a, b = struct.unpack("<2f", row[:8])
    return float(a), float(b)


def _row_flags(row: bytes) -> dict:
    vals = struct.unpack("<512f", row)
    return {
        "all_zero": all(v == 0.0 for v in vals),
        "nan_count": sum(1 for v in vals if math.isnan(v)),
        "inf_count": sum(1 for v in vals if math.isinf(v)),
        "nonzero_count": sum(1 for v in vals if v != 0.0),
    }


def _hyp_pair(got_rows: bytes) -> str | None:
    """Return the hypothesis name whose (row0,row1) pair equals ``got_rows``."""
    if len(got_rows) != EXPECTED_BYTES:
        return None
    preds = P8.probe_p0b2_predictions()
    for name in P8.P0B2_HYPOTHESES:
        if preds[name][0] + preds[name][1] == got_rows:
            return name
    return None


def _classify_row(d: int, row: bytes, expected_row: bytes) -> dict:
    """Classify one C row d against H1 and every hypothesis row d."""
    r_x, r_y = _lane_pair(row)
    ratio = (r_y / r_x if r_x != 0.0 and math.isfinite(r_y / r_x)
             else None)
    flags = _row_flags(row)
    preds = P8.probe_p0b2_predictions()
    row_hits = []
    if d < 2:
        row_hits = [name for name in P8.P0B2_HYPOTHESES
                    if d < len(preds.get(name, ())) and preds[name][d] == row]
    out = {
        "row": d,
        "lane0": r_x,
        "lane1": r_y,
        "L": r_x,
        "R": ratio,
        "pair": [r_x, ratio if ratio is not None else r_y],
        "row_hypotheses": row_hits,
        "all_zero": flags["all_zero"],
        "nan_count": flags["nan_count"],
        "inf_count": flags["inf_count"],
        "nonzero_count": flags["nonzero_count"],
        "sha256": _sha256_bytes(row),
        "match_expected": bool(row == expected_row),
        "classification": "row_mismatch",
    }
    sentinel_row = (bytes([SENTINEL_BYTE]) * ROW_BYTES)
    if d >= 2:
        if row == sentinel_row:
            out["classification"] = "sentinel_row"
        elif flags["nan_count"] or flags["inf_count"]:
            out["classification"] = "spill_byte"
        else:
            out["classification"] = "spill_byte"
    else:
        if flags["nan_count"] or flags["inf_count"]:
            out["classification"] = "garbage_or_nan"
        elif row == expected_row:
            out["classification"] = "h1_exact"
        elif flags["all_zero"]:
            out["classification"] = "zero_row"
    # sentinel_row detection for rows0..1 not expected
    if d < 2 and row == sentinel_row:
        out["classification"] = "sentinel_row"
    return out


def _missing_row(d: int) -> dict:
    return {
        "row": d, "lane0": None, "lane1": None, "L": None, "R": None,
        "pair": None, "row_hypotheses": [], "all_zero": None,
        "nan_count": None, "inf_count": None, "nonzero_count": None,
        "sha256": None, "match_expected": False,
        "classification": "missing_row",
    }


def classify_output(got: bytes | None, expected: bytes) -> dict:
    """Classify C rows 0,1; fail-closed on any non-H1 output.

    The full 4096 B pair is matched against every hypothesis pair first
    (h1_exact / hyp_<name>; c_off0/c_off2 are pair-level observations).
    Returns {"rows": [...2...], "classification": overall, "all_match": bool,
    "short_output": bool, "pair_hypothesis": str|None, ...}.
    """
    if got is None:
        rows = [_missing_row(d) for d in range(EXPECTED_ROWS)]
        return {
            "rows": rows,
            "classification": "oob_hang",
            "all_match": False,
            "short_output": False,
            "pair_hypothesis": None,
            "missing_rows": list(range(EXPECTED_ROWS)),
            "garbage_rows": [],
        }
    rows: list[dict] = []
    short = len(got) < OUTPUT_BYTES
    for d in range(EXPECTED_ROWS):
        start = d * ROW_BYTES
        end = start + ROW_BYTES
        if len(got) < end:
            rows.append(_missing_row(d))
        else:
            if d < 2:
                exp_row = expected[start:end] if start + ROW_BYTES <= len(expected) else b""
            else:
                exp_row = bytes([SENTINEL_BYTE]) * ROW_BYTES
            rows.append(_classify_row(d, got[start:end], exp_row))
    mismatches = [r["row"] for r in rows
                  if r["classification"] == "row_mismatch"]
    garbage = [r["row"] for r in rows
               if r["classification"] == "garbage_or_nan"]
    zero = [r["row"] for r in rows if r["classification"] == "zero_row"]
    missing = [r["row"] for r in rows
               if r["classification"] == "missing_row"]
    pair_hyp = None
    if not short:
        pair_hyp = _hyp_pair(got[:EXPECTED_BYTES])
    sentinel_rows = [r["row"] for r in rows
                    if r.get("classification") == "sentinel_row"]
    spill_rows = [r["row"] for r in rows
                  if r.get("classification") == "spill_byte"]
    all_match = bool(not short and not mismatches and not garbage
                     and not zero and not missing and not spill_rows)
    rows01_exact = all(rows[d]["classification"] == "h1_exact"
                       for d in (0, 1) if d < len(rows))
    if garbage and any(rows[d]["classification"] == "garbage_or_nan"
                      for d in (0, 1) if d < len(rows)):
        overall = "garbage_or_nan"
    elif short:
        overall = "short_output"
    elif not rows01_exact:
        overall = "rows01_mismatch"
    elif missing:
        overall = "missing_row"
    elif spill_rows:
        overall = "box2_spill"
    else:
        overall = "no_extra_write"
    return {
        "rows": rows,
        "classification": overall,
        "all_match": all_match,
        "short_output": short,
        "pair_hypothesis": pair_hyp,
        "missing_rows": missing,
        "garbage_rows": garbage,
        "spill_rows": spill_rows,
        "rows01_exact": rows01_exact,
        "rows2_7_sentinel": bool(not spill_rows and not short and not missing
                                 and not garbage),
    }


def compare_output(got: bytes, expected: bytes, size_ok: bool) -> bool:
    sentinel = bytes([SENTINEL_BYTE]) * ROW_BYTES
    return (size_ok and len(got) == OUTPUT_BYTES
            and got[:EXPECTED_BYTES] == expected
            and _sha256_bytes(got[:EXPECTED_BYTES])
            == PINNED[EXPECTED_NAME][1]
            and all(got[d * ROW_BYTES:(d + 1) * ROW_BYTES] == sentinel
                    for d in range(2, 8)))


def _write_sha256sums(evidence_dir: str, art_dir: str = ART_DIR) -> None:
    lines = []
    for name in sorted(PINNED):
        path = os.path.join(art_dir, name)
        if os.path.isfile(path):
            lines.append("%s  %s" % (_sha256_file(path), name))
    for name in sorted(os.listdir(evidence_dir)):
        if name == "sha256sums.txt":
            continue
        path = os.path.join(evidence_dir, name)
        if os.path.isfile(path):
            lines.append("%s  %s" % (_sha256_file(path), name))
    with open(os.path.join(evidence_dir, "sha256sums.txt"), "w") as fh:
        fh.write("\n".join(lines) + "\n")


def _now_stamp() -> str:
    return time.strftime("%Y%m%d_%H%M%S")


def _parse_runner_output(runner_out: str) -> dict:
    m_rc = re.search(r"RUNNER_RC=(\d+)", runner_out)
    m_sha = re.search(r"RUNNER_SHA256=([0-9a-f]{64}|MISSING|)\s*$",
                      runner_out, re.M)
    m_mismatch = re.search(r"RUNNER_SHA_MISMATCH=1", runner_out)
    m_verified = re.search(r"RUNNER_SHA_VERIFIED=1", runner_out)
    m_lock = re.search(r"LOCK_ACQUIRED=1", runner_out)
    runner_sha = m_sha.group(1) if m_sha else None
    return {
        "runner_rc": int(m_rc.group(1)) if m_rc else None,
        "runner_sha256": runner_sha if runner_sha not in ("", "MISSING")
        else None,
        "runner_sha_missing": bool(m_sha and runner_sha == "MISSING"),
        "runner_sha_mismatch": bool(m_mismatch),
        "runner_sha_verified": bool(m_verified),
        "runner_sha_ok": bool(
            (not m_mismatch) and m_verified
            and runner_sha == REMOTE_RUNNER_SHA256),
        "lock_acquired": bool(m_lock),
    }


def run_once(timestamp: str | None = None, evidence_parent: str | None = None,
             guard_out: str = "", art_dir: str = ART_DIR) -> dict:
    """Execute exactly one W4b window; no retry / variant switch."""
    ts = timestamp or _now_stamp()
    validate_timestamp(ts)
    remote_dir = remote_dir_for(ts)
    evidence_dir = evidence_dir_for(ts, evidence_parent)
    if os.path.exists(evidence_dir):
        raise RuntimeError("evidence directory already exists: " + evidence_dir)
    os.makedirs(evidence_dir)
    result = {
        "ok": False,
        "variant": "tma_probe_ab2b_p0b2",
        "timestamp": ts,
        "remote_dir": remote_dir,
        "evidence_dir": evidence_dir,
        "attempts": 0,
        "retry": False,
        "variant_switch": False,
        "guard_strict_required": True,
        "approved_boot_id": SD.EXPECTED_BOOT_ID,
        "remote_runner_path": REMOTE_RUNNER_PATH,
        "remote_runner_sha256": REMOTE_RUNNER_SHA256,
        "remote_runner_sha_verified": None,
        "remote_runner_sha_recorded_only": False,
        "pins": {name: sha for name, (_, sha) in PINNED.items()},
        "output_bytes": OUTPUT_BYTES,
        "compare_bytes": EXPECTED_BYTES,
        "compare_range": "out[0:4096]",
        "undefined_rows": list(P8.P0B2_UNDEFINED_ROWS),
        "rows": None,
        "classification": None,
        "result_matrix": list(RESULT_MATRIX),
        "expected_sha256": PINNED[EXPECTED_NAME][1],
        "out_sha256": None,
        "out_full_sha256": None,
        "out_bytes": None,
        "output_size_ok": None,
        "match": False,
        "box2_effect": None,
        "cbox2_proven": False,
        "declared_window_overrun_bytes": P8.P0B2_DECLARED_WINDOW_OVERRUN_BYTES,
        "box2_evidence": None,
        "production_ready": False,
        "started": time.strftime("%Y-%m-%d %H:%M:%S"),
        "finished": None,
        "health_before": None,
        "health_after": None,
        "transition_problems": [],
        "runner": None,
        "pull": None,
        "cleanup": {"skipped": True, "ok": None, "rc": None},
        "failed_at": None,
        "error": None,
    }
    if guard_out:
        with open(os.path.join(evidence_dir, "guard_summary.txt"), "w") as fh:
            fh.write(guard_out)
    cleanup_needed = False
    stage = "init"
    try:
        stage = "preflight"
        pre_problems, pre_guard = preflight_problems(art_dir)
        if pre_guard and not guard_out:
            with open(os.path.join(evidence_dir, "guard_summary.txt"),
                      "w") as fh:
                fh.write(pre_guard)
        if pre_problems:
            result["failed_at"] = "preflight"
            result["error"] = ("host preflight failed: "
                               + "; ".join(pre_problems))
            return result
        stage = "health_before"
        health_before = SD.device_health()
        result["health_before"] = health_before
        _write_json(os.path.join(evidence_dir, "health_before.json"),
                    health_before)
        if not health_before["ok"]:
            result["failed_at"] = "health_before"
            result["error"] = ("health_before failed: "
                               + "; ".join(health_before["problems"]))
            return result
        if health_before.get("boot_id") != SD.EXPECTED_BOOT_ID:
            result["failed_at"] = "health_before"
            result["error"] = ("boot_id %r != pinned %r"
                               % (health_before.get("boot_id"),
                                  SD.EXPECTED_BOOT_ID))
            return result
        stage = "mkdir"
        # Deliberately NOT mkdir -p: the timestamp directory must be unique.
        # cleanup_needed is set only AFTER mkdir succeeds, so an already
        # existing directory from another run can never be rm -rf'd.
        rc, out = SD.adb("shell", "mkdir " + shlex.quote(remote_dir))
        if rc != 0:
            raise RuntimeError("mkdir failed (timestamp exists?) rc=%d: %s"
                               % (rc, out.strip()))
        cleanup_needed = True
        result["cleanup"] = {"skipped": False, "ok": None, "rc": None}
        stage = "push"
        script_local = os.path.join(evidence_dir, RUN_SCRIPT_NAME)
        with open(script_local, "w") as fh:
            fh.write(_run_script(remote_dir))
        chk = subprocess.run(["sh", "-n", script_local],
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                             text=True, timeout=10)
        if chk.returncode != 0:
            raise RuntimeError("sh -n failed: " + chk.stdout.strip())
        for name, local in (
            (ELF_NAME, os.path.join(art_dir, ELF_NAME)),
            (PLAN_NAME, os.path.join(art_dir, PLAN_NAME)),
            (INPUT_NAME, os.path.join(art_dir, INPUT_NAME)),
            (RUN_SCRIPT_NAME, script_local),
        ):
            rc, out = SD.adb("push", local, remote_dir + "/" + name,
                             timeout=60)
            if rc != 0:
                raise RuntimeError("push %s failed rc=%d: %s"
                                   % (name, rc, out.strip()))
        stage = "runner"
        t0 = time.time()
        result["attempts"] = 1
        adb_rc, runner_out = SD.adb(
            "shell", 'su -c "sh %s"'
            % (remote_dir + "/" + RUN_SCRIPT_NAME),
            timeout=TIMEOUT_S + 20)
        elapsed = round(time.time() - t0, 3)
        with open(os.path.join(evidence_dir, "runner.txt"), "w") as fh:
            fh.write(runner_out)
        parsed = _parse_runner_output(runner_out)
        runner_rc = parsed["runner_rc"]
        result["remote_runner_sha_verified"] = parsed["runner_sha_ok"]
        result["runner"] = {
            "adb_rc": adb_rc,
            "rc": runner_rc,
            "elapsed_s": elapsed,
            "lock_acquired": parsed["lock_acquired"],
            "remote_runner_sha256": parsed["runner_sha256"],
            "remote_runner_sha_ok": parsed["runner_sha_ok"],
            "remote_runner_sha_mismatch": parsed["runner_sha_mismatch"],
            "remote_runner_sha_missing": parsed["runner_sha_missing"],
            "output": runner_out,
        }
        sha_gate_ok = parsed["runner_sha_ok"] and parsed["lock_acquired"]
        runner_ok = (adb_rc == 0 and runner_rc == 0 and sha_gate_ok)
        result["runner"]["ok"] = runner_ok
        stage = "pull"
        pull_ok = False
        got = None
        if runner_ok:
            out_local = os.path.join(evidence_dir, "out.bin")
            prc, pout = SD.adb("pull", remote_dir + "/" + OUT_NAME,
                               out_local, timeout=60)
            if prc == 0 and os.path.exists(out_local):
                with open(out_local, "rb") as fh:
                    got = fh.read()
                pull_ok = True
                result["out_bytes"] = len(got)
                result["out_full_sha256"] = _sha256_bytes(got)
                result["pull"] = {"rc": prc, "ok": True, "bytes": len(got),
                                  "sha256": result["out_full_sha256"]}
            else:
                result["pull"] = {"rc": prc, "ok": False,
                                  "error": pout.strip()}
        else:
            result["pull"] = {"ok": False, "skipped": True}
        stage = "compare"
        with open(os.path.join(art_dir, EXPECTED_NAME), "rb") as fh:
            expected = fh.read()
        size_ok = (len(got) == OUTPUT_BYTES if got is not None else False)
        if got is not None:
            result["out_sha256"] = _sha256_bytes(got[:EXPECTED_BYTES])
            result["output_size_ok"] = size_ok
        diag = classify_output(got, expected)
        result["rows"] = diag["rows"]
        result["classification"] = diag["classification"]
        result["box2_effect"] = (
            "none_observed" if diag["classification"] == "no_extra_write"
            else "spill" if diag["classification"] == "box2_spill"
            else diag["classification"])
        result["box2_evidence"] = {
            "spill_rows": diag.get("spill_rows", []),
            "rows01_exact": diag.get("rows01_exact", False),
            "rows2_7_sentinel": diag.get("rows2_7_sentinel", False),
        }
        result["production_ready"] = False
        result["cbox2_proven"] = False
        result["declared_window_overrun_bytes"] = P8.P0B2_DECLARED_WINDOW_OVERRUN_BYTES
        if (runner_rc == 124
                or (not runner_ok and (runner_rc is None or adb_rc != 0))):
            result["classification"] = "oob_hang"
        match = (got is not None and compare_output(got, expected, size_ok))
        result["match"] = bool(match)
        stage = "health_after"
        health_after = SD.device_health()
        result["health_after"] = health_after
        _write_json(os.path.join(evidence_dir, "health_after.json"),
                    health_after)
        transition = SD._check_transition(health_before, health_after)
        result["transition_problems"] = transition
        health_after_ok = bool(health_after["ok"]) and not transition
        if not health_after_ok:
            result["failed_at"] = "health_after"
            result["error"] = ("health_after failed: "
                               + "; ".join(health_after["problems"] + transition))
        elif not parsed["lock_acquired"] or runner_rc in (91, 92, 93):
            # Device lock / cd precondition failed before any kernel run.
            # Clear the output classification so this is not mislabeled as
            # oob_hang (kernel hang) or remote_runner_sha.
            result["classification"] = None
            result["rows"] = None
            if runner_rc == 91:
                result["failed_at"] = "lock"
                result["error"] = (
                    "lock precondition failed: RUNNER_RC=91 (open .devlock "
                    "failed); kernel not run; fail-closed, no retry")
            elif runner_rc == 92:
                result["failed_at"] = "lock"
                result["error"] = (
                    "lock precondition failed: RUNNER_RC=92 (flock .devlock "
                    "failed); kernel not run; fail-closed, no retry")
            elif runner_rc == 93:
                result["failed_at"] = "precheck"
                result["error"] = (
                    "precheck failed: RUNNER_RC=93 (cd remote timestamp dir "
                    "failed); kernel not run; fail-closed, no retry")
            else:
                result["failed_at"] = "lock"
                result["error"] = (
                    "lock precondition failed: RUNNER_RC=%r with "
                    "LOCK_ACQUIRED absent (script stopped before/at lock "
                    "acquisition); kernel not run; fail-closed, no retry"
                    % (runner_rc,))
        elif not sha_gate_ok:
            result["classification"] = None
            result["rows"] = None
            result["failed_at"] = "remote_runner_sha"
            result["error"] = (
                "remote runner SHA gate failed: RUNNER_RC=%r sha256=%r "
                "(missing=%r mismatch=%r) != pinned %s; kernel not run; "
                "fail-closed, no retry"
                % (runner_rc, parsed["runner_sha256"],
                   parsed["runner_sha_missing"], parsed["runner_sha_mismatch"],
                   REMOTE_RUNNER_SHA256))
        elif not runner_ok:
            result["failed_at"] = "runner"
            result["error"] = ("runner failed: adb_rc=%r runner_rc=%r "
                               "classification=%r"
                               % (adb_rc, runner_rc,
                                  result["classification"]))
        elif not pull_ok:
            result["failed_at"] = "pull"
            result["error"] = ("pull failed: "
                               + str((result["pull"] or {}).get("error", "")))
        elif not match:
            result["failed_at"] = "compare"
            result["error"] = (
                "output mismatch: got out[0:4096] sha %s (%s B), want %s; "
                "full C buffer %d B (output_size_ok=%r); rows 0,1 compared; "
                "rows 2..7 undefined; classification=%r"
                % (result["out_sha256"], result["out_bytes"],
                   PINNED[EXPECTED_NAME][1], OUTPUT_BYTES,
                   result["output_size_ok"], result["classification"]))
        else:
            result["ok"] = True
    except Exception as e:  # noqa: BLE001
        if result["failed_at"] is None:
            result["failed_at"] = stage
            result["error"] = "%s: %s" % (stage, e)
        if stage == "runner" and result["classification"] is None:
            result["classification"] = "oob_hang"
    finally:
        if cleanup_needed:
            try:
                if not remote_dir.startswith(
                        SD.DEV_ROOT + "/xmnpu/p2gemm_tma_probe_ab2b_p0b2_"):
                    raise RuntimeError("refusing to clean unexpected path: %r"
                                       % remote_dir)
                crc, cout = SD.adb(
                    "shell", "rm -rf " + shlex.quote(remote_dir), timeout=60)
                result["cleanup"] = {"skipped": False, "ok": crc == 0,
                                     "rc": crc, "output": cout.strip()}
                if crc != 0:
                    if result["ok"]:
                        result["ok"] = False
                        result["failed_at"] = "cleanup"
                    result["cleanup"]["error"] = (
                        "cleanup failed rc=%d: %s" % (crc, cout.strip()))
            except Exception as e:  # noqa: BLE001
                result["cleanup"] = {"skipped": False, "ok": False,
                                     "error": str(e)}
                if result["ok"]:
                    result["ok"] = False
                    result["failed_at"] = "cleanup"
                    result["error"] = "cleanup failed: %s" % e
        result["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
        _write_json(os.path.join(evidence_dir, "result.json"), result)
        if not result["ok"]:
            _write_json(os.path.join(evidence_dir, "FROZEN.json"), {
                "variant": "tma_probe_ab2b_p0b2", "timestamp": ts,
                "failed_at": result["failed_at"],
                "error": result["error"],
                "classification": result.get("classification"),
                "rows": result.get("rows"),
                "pins": {n: s for n, (_, s) in PINNED.items()},
                "note": "AB2b-W4bLite window failed; no retry; fail-closed "
                        "FROZEN; triage offline before any new window.",
            })
        _write_sha256sums(evidence_dir, art_dir)
    return result


def _dry_run(timestamp: str, art_dir: str, evidence_parent: str) -> int:
    problems, guard_out = preflight_problems(art_dir)
    for guard_line in guard_out.splitlines():
        if "PASS (strict=True errors=0" in guard_line:
            print("GUARD:", guard_line.strip())
    if problems:
        print("AB2b-W4bLite DRY-RUN: REFUSED: host preflight failed (no adb)")
        for p in problems:
            print(" -", p)
        return 1
    ts = timestamp or _now_stamp()
    try:
        remote_dir = remote_dir_for(ts)
        evidence_dir = evidence_dir_for(ts, evidence_parent)
    except ValueError as e:
        print("DRY-RUN: REFUSED: %s" % e)
        return 2
    print("AB2b-W4bLite DRY-RUN (NO ADB COMMAND IS EXECUTED)")
    print("art_dir=%s" % art_dir)
    print("timestamp=%s" % ts)
    print("remote_dir=%s" % remote_dir)
    print("evidence_dir=%s" % evidence_dir)
    print("device=%s lock=%s" % (SD.DEVICE, SD.DEV_LOCK))
    print("approved_boot_id=%s" % SD.EXPECTED_BOOT_ID)
    print("remote_runner=%s" % REMOTE_RUNNER_PATH)
    print("remote_runner_sha256=%s (verified INSIDE lock; mismatch/missing "
          "fail-closed)" % REMOTE_RUNNER_SHA256)
    print("pins:")
    for name, (size, sha) in PINNED.items():
        print("  %s  %s  sha256=%s"
              % (name, ("%d B" % size) if size else "(frozen at emit)",
                 sha or "(frozen at emit)"))
    print("classification: %s" % ", ".join(P8.P0B2_CLASSIFICATIONS))
    print("compare: out[0:%d] rows 0,1 byte-for-byte; rows 2..7 undefined"
          % EXPECTED_BYTES)
    print("future device command:")
    print("  %s %s --run --confirm-window"
          % (sys.executable, os.path.abspath(__file__)))
    print("planned steps: preflight -> health_before -> mkdir %s -> push "
          "[ELF, plan, input, run script] -> su -c sh %s "
          "(flock .devlock + runner SHA256 gate, timeout %d) -> pull out.bin "
          "(%d B, compare out[0:%d]) -> health_after/boot_id/root/transition "
          "-> rm -rf remote dir -> evidence files"
          % (remote_dir, remote_dir + "/" + RUN_SCRIPT_NAME,
             TIMEOUT_S, OUTPUT_BYTES, EXPECTED_BYTES))
    print("remote run script:")
    for line in _run_script(remote_dir).splitlines():
        print("  " + line)
    print("evidence files: result.json runner.txt guard_summary.txt "
          "health_before.json health_after.json out.bin sha256sums.txt %s "
          "(%s)"
          % (RUN_SCRIPT_NAME, "FROZEN.json on failure"))
    print("DRY-RUN: no adb/su invoked; requires separate lead approval and "
          "--run --confirm-window")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description="P2-AB2b-W4bLite single-window runner "
                    "(offline phase: --dry-run only)")
    ap.add_argument("--check", action="store_true",
                    help="host-only pins/recipe/guard preflight (no adb)")
    ap.add_argument("--dry-run", action="store_true",
                    help="print the exact planned window (no adb/su)")
    ap.add_argument("--run", action="store_true",
                    help="execute the single window (lead approval required)")
    ap.add_argument("--confirm-window", action="store_true",
                    help="confirm lead-approved window (required for --run)")
    ap.add_argument("--evidence-parent", default=EVIDENCE_PARENT)
    ap.add_argument("--timestamp", default=None)
    ap.add_argument("--art-dir", default=ART_DIR)
    args = ap.parse_args(argv)
    modes = sum(1 for x in (args.check, args.dry_run, args.run) if x)
    if modes > 1:
        print("REFUSED: choose one of --check/--dry-run/--run",
              file=sys.stderr)
        return 2
    if args.run and not args.confirm_window:
        print("REFUSED: --run requires --confirm-window", file=sys.stderr)
        return 3
    if not (args.check or args.dry_run or args.run):
        ap.print_help()
        return 2
    if args.dry_run:
        return _dry_run(args.timestamp, args.art_dir, args.evidence_parent)
    problems, guard_out = preflight_problems(args.art_dir)
    if args.check:
        for guard_line in guard_out.splitlines():
            if "PASS (strict=True errors=0" in guard_line:
                print("GUARD:", guard_line.strip())
        for p in problems:
            print("ISSUE:", p)
        if problems:
            print("TMA PROBE-AB2b-W4bLite RUN PRECHECK: FAIL")
            return 1
        print("TMA PROBE-AB2b-W4bLite RUN PRECHECK: PASS")
        return 0
    if problems:
        print("REFUSED: --run not executed; preflight failed; no adb touched")
        for p in problems:
            print(" -", p)
        return 1
    try:
        res = run_once(timestamp=args.timestamp,
                       evidence_parent=args.evidence_parent,
                       guard_out=guard_out, art_dir=args.art_dir)
    except Exception as e:  # noqa: BLE001
        print("RUN REFUSED/ERROR: %s" % e, file=sys.stderr)
        return 2
    print("SINGLE-WINDOW TMA PROBE-AB2b-W4bLite: %s remote=%s evidence=%s"
          % ("PASS" if res["ok"] else "FAIL",
             res.get("remote_dir"), res.get("evidence_dir")))
    if not res["ok"]:
        print(json.dumps({k: v for k, v in res.items()
                          if k not in ("runner", "health_before",
                                       "health_after", "rows")},
                         ensure_ascii=False, indent=2))
    return 0 if res["ok"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
