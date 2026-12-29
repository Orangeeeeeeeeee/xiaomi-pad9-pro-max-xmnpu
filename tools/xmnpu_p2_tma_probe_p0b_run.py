#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""P2-AB2b-P0B single-window device runner (C TMA box rows=2 plan-only).

Offline phase 2026-12-29: implemented and unit-tested on the host; NO device
window has been executed.  The only allowed device path is one lead-approved
``--run --confirm-window`` window:
  * first runs the host guard strict preflight (PASS errors=0 waived=18) and
    the ``--no-waiver`` negative check (must still FAIL with 18 findings);
  * checks the pinned boot_id through health_before/health_after/transition;
  * pushes the shared B8 ELF (reused byte-for-byte), the P0-B plan, the
    B8-identical 32 KiB input and a timestamped run script into one remote
    timestamp directory;
  * inside that script acquires the device lock (flock .devlock) and verifies
    the remote xmnpu_kgraph_run SHA256 *inside the lock* against the pinned
    6cccfb7a… (Q45 G1 gate; missing/mismatch is fail-closed);
  * runs xmnpu_kgraph_run under ``timeout 30`` exactly once (attempts=1,
    retry=false, variant_switch=false);
  * pulls out.bin (full 16 KiB C buffer) and compares row0 (2048 B) with the
    B8 expected row0 byte-for-byte; rows1..7 are outside the contract compare
    range but are expected zero/unwritten and are checked as probe evidence;
  * C_SETUP/f10 and the C window immediates are NOT touched by this probe;
  * treats NaN/inf/garbage/nonzero rows1..7/short output/hang/timeout/runner
    failure as fail-closed FROZEN (no retry);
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
import xmnpu_p2_tma_probe_p0b as P0B  # noqa: E402

ART_DIR = os.path.join(ROOT, "artifacts", "xmnpu", "p2gemm_static",
                       "ab2b_p0b_cbox2")
GUARD = os.path.join(HERE, "xmnpu_guard.py")
EVIDENCE_PARENT = os.path.join(ROOT, "artifacts", "xmnpu", "p2gemm_static")

ELF_NAME = P0B.P0B_ELF_TOKEN
PLAN_NAME = P0B.P0B_STEM + ".xkg"
INPUT_NAME = P0B.P0B_STEM + ".input.bin"
EXPECTED_NAME = P0B.P0B_STEM + ".expected.bin"
OUT_NAME = "out_tma_probe_ab2b_p0b_cbox2.bin"
RUN_SCRIPT_NAME = "run_tma_probe_ab2b_p0b_cbox2.sh"
TIMEOUT_S = 30
IN_BUF = "ab"
OUT_BUF = "c"
EXPECTED_BYTES = P0B.P0B_EXPECTED_BYTES            # 2048
ROW_BYTES = P0B.P0B_ROW_BYTES                      # 2048
OUTPUT_BYTES = P0B.P0B_OUTPUT_BYTES                # 16384
CONTRACT_ROWS = P0B.P0B_CONTRACT_ROWS              # (0,)
ZERO_ROWS = P0B.P0B_EXPECTED_ZERO_ROWS             # (1..7)
REMOTE_RUNNER_PATH = SD.DEV_ROOT + "/xmnpu/xmnpu_kgraph_run"
REMOTE_RUNNER_REL = "../xmnpu_kgraph_run"

# Q45 G1 gate: the remote runner SHA256 is computed and enforced inside the
# device lock; mismatch or missing file is fail-closed (never recorded only).
REMOTE_RUNNER_SHA256 = (
    "6cccfb7a793bb13130bb0d677662bb0c5d35f2ced6a30366e5c13cfad6713986")

RESULT_MATRIX = (
    {
        "observation": "row0_exact_rows1_7_zero",
        "interpretation":
            "C_SETUP/f10/C window unchanged: row0 stays bit-exact and C "
            "rows1..7 remain zero/unwritten, i.e. C_SETUP still behaves as "
            "box1; C box2 is NOT confirmed by this plan-only probe",
        "next_step":
            "stop; offline analyze C_SETUP/f10 (Q88/Q89); do not change "
            "C_SETUP/f10 blindly; no retry",
    },
    {
        "observation": "row0_mismatch",
        "interpretation":
            "row0 differs from the B8 expected row0 (C_SETUP/f10/window/plan "
            "inconsistency or box2 affects row0)",
        "next_step":
            "stop; no retry; offline analyze plan/ELF/f10; contract review",
    },
    {
        "observation": "nonzero_rows1_7",
        "interpretation":
            "C rows1..7 are nonzero (C box2 may be honored and writes beyond "
            "the declared C window or the expected zero rows)",
        "next_step":
            "stop; no retry; preserve evidence; offline analyze whether "
            "C_SETUP supports box2; contract revision required before reuse",
    },
    {
        "observation": "garbage_or_nan",
        "interpretation": "NaN/Inf/garbage in C output (kernel failure)",
        "next_step": "stop; no retry; offline analyze; device health check",
    },
    {
        "observation": "short_output",
        "interpretation":
            "out.bin shorter than the full 16 KiB C buffer; rows1..7 missing "
            "or output truncated",
        "next_step": "stop; fail-closed; no retry; offline analyze",
    },
    {
        "observation": "oob_hang",
        "interpretation":
            "runner rc!=0/timeout/no output: C_SETUP box2 unsupported, "
            "window illegal, or kernel hang",
        "next_step": "stop; no retry; offline analyze; device health check",
    },
)

CLASSIFICATIONS = (
    "row0_exact_rows1_7_zero",
    "row0_mismatch",
    "nonzero_rows1_7",
    "garbage_or_nan",
    "short_output",
    "missing_row",
    "oob_hang",
)

PINNED = {
    ELF_NAME: (3168,
               "2c789098ea1b94cd174f97aa15aa2fc6bd6bbe73ae1b1461511c4b09fec50018"),
    PLAN_NAME: (1072,
                "610d21f88cbad3f79978d5d6be8f1f9188e136488bdcc361e92e47069826993e"),
    INPUT_NAME: (32768,
                 "b1e6cee6d7284a089a82b41896b34fd351e2f2af513752c9bf73343051d613b0"),
    EXPECTED_NAME: (2048,
                    "0f858de63d1e6c7cd0c4294899d6afb66ebd4ce7bfd36e3b058c5d39871173f2"),
    "meta.json": (15584,
                  "f91d5410d7d3987f8711172663131e0107e42d0a5b29a26fe210c3100a27ce8b"),
    "SHA256SUMS": (495,
                   "140d2855c5a8c98f1dfdf2c846317fe84ea8b5bdd0ae9c43b18d7df8e6f35b57"),
}
GUARD_PASS_RE = re.compile(r": PASS \(strict=True errors=0\b")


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
        problems.extend("generator check: %s" % x
                        for x in P0B.check_probe_p0b_artifacts(art_dir))
        try:
            meta = P0B.load_probe_p0b_meta(art_dir)
            if int(meta.get("compare_bytes", 0)) != EXPECTED_BYTES:
                problems.append("meta compare_bytes != 2048")
            if meta.get("compare_range") != "out[0:2048]":
                problems.append("meta compare_range != out[0:2048]")
            if meta.get("contract_rows") != list(CONTRACT_ROWS):
                problems.append("meta contract_rows != [0]")
            if meta.get("undefined_rows") != list(ZERO_ROWS):
                problems.append("meta undefined_rows != rows1..7")
            if meta.get("expected_zero_rows") != list(ZERO_ROWS):
                problems.append("meta expected_zero_rows != rows1..7")
            if int(meta.get("input_bytes", 0)) != 32768:
                problems.append("meta input_bytes != 32768")
            if int(meta.get("output_bytes", 0)) != OUTPUT_BYTES:
                problems.append("meta output_bytes != %d" % OUTPUT_BYTES)
            if meta.get("elf_name") != ELF_NAME:
                problems.append("meta elf_name mismatch")
            if meta.get("plan_name") != PLAN_NAME:
                problems.append("meta plan_name mismatch")
            if meta.get("sha256") != P0B.P0B_ELF_SHA256:
                problems.append("meta ELF sha mismatch")
            if meta.get("plan_sha256") != P0B.P0B_PLAN_SHA256:
                problems.append("meta plan sha mismatch")
            if int(meta.get("plan", {}).get("dispatch", 0)) != 1:
                problems.append("meta plan dispatch != 1")
            if meta.get("device_verified") is not False:
                problems.append("meta device_verified must be false")
            if meta.get("guard", {}).get("contract") != P0B.P0B_CONTRACT_NAME:
                problems.append("meta guard contract mismatch")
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
    """Host-only preflight: pins/recipe + guard strict PASS + no-waiver FAIL 18.

    Runs before any adb/su call and is repeated at the top of run_once.
    """
    problems = check_artifacts(art_dir)
    guard_ok, guard_out, _rc = run_guard(art_dir)
    if not guard_ok:
        problems.append("guard strict precheck did not report PASS")
    # Negative: --no-waiver must still FAIL with exactly the 18 policy
    # findings.  A waiver must never hide a structural error.
    neg_ok, neg_out, neg_rc = run_guard(art_dir, no_waiver=True)
    if (neg_ok or neg_rc == 0
            or "FAIL (strict=True errors=18" not in neg_out):
        problems.append("guard --no-waiver negative check != 18 FAIL")
    guard_out = guard_out + "\n" + neg_out if neg_out else guard_out
    return problems, guard_out


def _run_script(remote_dir: str) -> str:
    return (
        "#!/system/bin/sh\n"
        "# P2-AB2b-P0B single-window run script (C TMA box rows=2, plan-only)\n"
        "# Acquires the device lock BEFORE verifying the remote runner SHA.\n"
        "# Precondition failures echo RUNNER_RC so they are never mislabeled\n"
        "# as a kernel hang or remote runner SHA failure.\n"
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
    return SD.DEV_ROOT + "/xmnpu/p2gemm_tma_probe_ab2b_p0b_" + timestamp


def evidence_dir_for(timestamp: str, evidence_parent: str | None = None) -> str:
    validate_timestamp(timestamp)
    parent = evidence_parent or EVIDENCE_PARENT
    return os.path.join(parent,
                        "evidence_tma_probe_ab2b_p0b_%s" % timestamp)


def _row_flags(row: bytes) -> dict:
    vals = struct.unpack("<512f", row)
    return {
        "all_zero": all(v == 0.0 for v in vals),
        "nan_count": sum(1 for v in vals if math.isnan(v)),
        "inf_count": sum(1 for v in vals if math.isinf(v)),
        "nonzero_count": sum(1 for v in vals if v != 0.0),
    }


def _classify_row(d: int, row: bytes, expected_row: bytes) -> dict:
    flags = _row_flags(row)
    nan_or_inf = bool(flags["nan_count"] or flags["inf_count"])
    out = {
        "row": d,
        "all_zero": flags["all_zero"],
        "nan_count": flags["nan_count"],
        "inf_count": flags["inf_count"],
        "nonzero_count": flags["nonzero_count"],
        "sha256": _sha256_bytes(row),
        "match_expected": bool(row == expected_row),
        "classification": "garbage_or_nan",
    }
    if nan_or_inf:
        out["classification"] = "garbage_or_nan"
    elif d == 0:
        out["classification"] = ("row0_exact" if row == expected_row
                                 else "row0_mismatch")
    elif flags["all_zero"]:
        out["classification"] = "zero_row"
    else:
        out["classification"] = "nonzero_row"
    return out


def _missing_row(d: int) -> dict:
    return {
        "row": d, "all_zero": None, "nan_count": None, "inf_count": None,
        "nonzero_count": None, "sha256": None, "match_expected": False,
        "classification": "missing_row",
    }


def classify_output(got: bytes | None, expected: bytes) -> dict:
    """Classify all 8 C rows; row0 is contract, rows1..7 expected zero.

    Returns {"rows": [...8...], "classification": overall,
    "contract_ok": bool, "row0_exact": bool, "rows1_7_zero": bool,
    "short_output": bool, "missing_rows": [...], "garbage_rows": [...]}.
    """
    zero_row = b"\x00" * ROW_BYTES
    if got is None:
        return {
            "rows": [_missing_row(d) for d in range(8)],
            "classification": "oob_hang",
            "contract_ok": False,
            "row0_exact": False,
            "rows1_7_zero": False,
            "short_output": False,
            "missing_rows": list(range(8)),
            "garbage_rows": [],
            "nonzero_rows": [],
        }
    short = len(got) < OUTPUT_BYTES
    rows: list[dict] = []
    for d in range(8):
        start = d * ROW_BYTES
        end = start + ROW_BYTES
        if len(got) < end:
            rows.append(_missing_row(d))
        else:
            want = expected if d == 0 else zero_row
            rows.append(_classify_row(d, got[start:end], want))
    garbage = [r["row"] for r in rows
               if r["classification"] == "garbage_or_nan"]
    missing = [r["row"] for r in rows
               if r["classification"] == "missing_row"]
    nonzero = [r["row"] for r in rows
               if r["classification"] == "nonzero_row"]
    row0_exact = bool(rows and rows[0]["classification"] == "row0_exact")
    rows1_7_zero = all(rows[d]["classification"] == "zero_row"
                       for d in range(1, 8))
    contract_ok = bool(not short and row0_exact and rows1_7_zero)
    if garbage:
        overall = "garbage_or_nan"
    elif missing:
        overall = "short_output" if short else "missing_row"
    elif not row0_exact:
        overall = "row0_mismatch"
    elif nonzero:
        overall = "nonzero_rows1_7"
    else:
        overall = "row0_exact_rows1_7_zero"
    return {
        "rows": rows,
        "classification": overall,
        "contract_ok": contract_ok,
        "row0_exact": row0_exact,
        "rows1_7_zero": bool(rows1_7_zero),
        "short_output": short,
        "missing_rows": missing,
        "garbage_rows": garbage,
        "nonzero_rows": nonzero,
    }


def compare_output(got: bytes, expected: bytes, size_ok: bool,
                   diag: dict) -> bool:
    return (size_ok and len(got) == OUTPUT_BYTES
            and len(got[:EXPECTED_BYTES]) == EXPECTED_BYTES
            and got[:EXPECTED_BYTES] == expected
            and _sha256_bytes(got[:EXPECTED_BYTES])
            == PINNED[EXPECTED_NAME][1]
            and bool(diag.get("contract_ok")))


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
    """Execute exactly one P0-B window; no retry / variant switch."""
    ts = timestamp or _now_stamp()
    validate_timestamp(ts)
    remote_dir = remote_dir_for(ts)
    evidence_dir = evidence_dir_for(ts, evidence_parent)
    if os.path.exists(evidence_dir):
        raise RuntimeError("evidence directory already exists: " + evidence_dir)
    os.makedirs(evidence_dir)
    result = {
        "ok": False,
        "variant": "tma_probe_ab2b_p0b_cbox2",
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
        "compare_range": "out[0:2048]",
        "contract_rows": list(CONTRACT_ROWS),
        "undefined_rows": list(ZERO_ROWS),
        "expected_zero_rows": list(ZERO_ROWS),
        "rows": None,
        "classification": None,
        "result_matrix": list(RESULT_MATRIX),
        "expected_sha256": PINNED[EXPECTED_NAME][1],
        "out_sha256": None,
        "out_full_sha256": None,
        "out_bytes": None,
        "output_size_ok": None,
        "contract_row0_exact": None,
        "rows1_7_zero": None,
        "match": False,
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
        result["contract_row0_exact"] = diag["row0_exact"]
        result["rows1_7_zero"] = diag["rows1_7_zero"]
        if (runner_rc == 124
                or (not runner_ok and (runner_rc is None or adb_rc != 0))):
            result["classification"] = "oob_hang"
        match = (got is not None
                 and compare_output(got, expected, size_ok, diag))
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
                "output mismatch: row0 out[0:2048] sha %s (%s B), want %s; "
                "full C buffer %s B (output_size_ok=%r); rows1..7 expected "
                "zero/unwritten (rows1_7_zero=%r); classification=%r; "
                "C_SETUP/f10 untouched"
                % (result["out_sha256"], result["out_bytes"],
                   PINNED[EXPECTED_NAME][1], result["out_bytes"],
                   result["output_size_ok"], result["rows1_7_zero"],
                   result["classification"]))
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
                        SD.DEV_ROOT + "/xmnpu/p2gemm_tma_probe_ab2b_p0b_"):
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
                "variant": "tma_probe_ab2b_p0b_cbox2", "timestamp": ts,
                "failed_at": result["failed_at"],
                "error": result["error"],
                "classification": result.get("classification"),
                "rows": result.get("rows"),
                "pins": {n: s for n, (_, s) in PINNED.items()},
                "note": "AB2b-P0B window failed; no retry; fail-closed "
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
        print("AB2b-P0B DRY-RUN: REFUSED: host preflight failed (no adb)")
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
    print("AB2b-P0B DRY-RUN (NO ADB COMMAND IS EXECUTED)")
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
    print("classification: %s" % ", ".join(CLASSIFICATIONS))
    print("compare: row0 out[0:2048] byte-for-byte vs B8 expected; rows1..7 "
          "expected zero/unwritten (contract_rows=[0], undefined_rows=1..7)")
    print("future device command:")
    print("  %s %s --run --confirm-window"
          % (sys.executable, os.path.abspath(__file__)))
    print("planned steps: preflight -> health_before -> mkdir %s -> push "
          "[ELF, plan, input, run script] -> su -c sh %s "
          "(flock .devlock + runner SHA256 gate, timeout %d) -> pull out.bin "
          "(%d B, compare row0 2048 B + rows1..7 zero) -> "
          "health_after/boot_id/root/transition -> rm -rf remote dir -> "
          "evidence files"
          % (remote_dir, remote_dir + "/" + RUN_SCRIPT_NAME,
             TIMEOUT_S, OUTPUT_BYTES))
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
        description="P2-AB2b-P0B single-window runner "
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
            print("TMA PROBE-AB2b-P0B RUN PRECHECK: FAIL")
            return 1
        print("TMA PROBE-AB2b-P0B RUN PRECHECK: PASS")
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
    print("SINGLE-WINDOW TMA PROBE-AB2b-P0B: %s remote=%s evidence=%s"
          % ("PASS" if res["ok"] else "FAIL",
             res.get("remote_dir"), res.get("evidence_dir")))
    if not res["ok"]:
        print(json.dumps({k: v for k, v in res.items()
                          if k not in ("runner", "health_before",
                                       "health_after")},
                         ensure_ascii=False, indent=2))
        return 1
    print("classification=%s attempts=%s retry=%s"
          % (res.get("classification"), res.get("attempts"),
             res.get("retry")))
    return 0


if __name__ == "__main__":
    sys.exit(main())
