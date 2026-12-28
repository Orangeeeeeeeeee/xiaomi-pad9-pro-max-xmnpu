#!/usr/bin/env python3
"""P2-AB2b-W2 single-window device runner (offline phase: --dry-run only).

The kernel and plan are pinned by SHA-256:
  * ELF 1b34824c652308daf280cb72bca5183ac94d4768bf518ed68ccb3b79dd2aa91b
    (ProbeAb2bW2D2K1N512F32, 128 words / 1024 B, B box rows=8, B window
    [0x8000,0xC000), A [0x0,0x800), C [0x4000,0x4800), K=1, dispatch=2)
  * plan 2b82b539aa21e5373e925104c0682960893a0542646df9cbada1dc2a95f5e61c
  * input 32768 B, expected C row0+row1 4096 B (rows 2..7 undefined).

  --check    host-only pin/recipe/guard preflight (never touches adb)
  --dry-run  print the exact future window command/script/evidence layout,
             after the same host-only preflight; NEVER calls adb (this is
             the only mode permitted before lead approval of the window)
  --run --confirm-window
             the one device window, only after separate lead approval:
             health before -> push pinned files to a fresh remote dir ->
             run under .devlock flock + timeout 30 -> pull out.bin ->
             require 16384 B and exact out[0:4096] == expected -> health
             after / transition check -> cleanup remote dir -> evidence.
             Exactly one attempt, no retry and no variant switch; any
             nonzero/timeout/mismatch/health anomaly writes FROZEN.json and
             stops.

This runner does not modify xmnpu_guard.py, old contracts, or any waiver.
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
import xmnpu_p2_tma_probe_w2 as P8  # noqa: E402

ART_DIR = os.path.join(ROOT, "artifacts", "xmnpu", "p2gemm_static",
                       "ab2b_w2")
GUARD = os.path.join(HERE, "xmnpu_guard.py")
EVIDENCE_PARENT = os.path.join(ROOT, "artifacts", "xmnpu", "p2gemm_static")

ELF_NAME = P8.elf_name_for_sha(P8.W2_ELF_SHA256)
PLAN_NAME = P8.W2_STEM + ".xkg"
INPUT_NAME = P8.W2_STEM + ".input.bin"
EXPECTED_NAME = P8.W2_STEM + ".expected.bin"
OUT_NAME = "out_tma_probe_ab2b_w2.bin"
RUN_SCRIPT_NAME = "run_tma_probe_ab2b_w2.sh"
TIMEOUT_S = 30
IN_BUF = "ab"
OUT_BUF = "c"
EXPECTED_BYTES = 4096
ROW_BYTES = 2048
OUTPUT_BYTES = 16384

# Design result-interpretation matrix (notes/xmnpu-p2-ab2b-w2.md §8):
# row1 is C[1,:] = A[d=1,0] * B-row-read-by-block1; with A[1,0]=3.0.
RESULT_MATRIX = (
    {"row1_observation": "row1 == 3.0*B0 (expected, exact)",
     "interpretation": "dispatch does not offset B across the 8-row tensor "
                       "(at least for this geometry); row1 also not wrapped",
     "next_step": "may proceed to dispatch=8 x B box8 or M8K8"},
    {"row1_observation": "row1 == 3.0*B7 (canary last tensor row)",
     "interpretation": "dispatch offsets B by 8 rows and clamps to last row",
     "next_step": "B needs stride/row selection or per-row nodes"},
    {"row1_observation": "row1 == 3.0*B0 but cannot rule out wrap",
     "interpretation": "no offset OR hardware wrap to row0; residual ambiguity",
     "next_step": "needs 16-row W2' or memory canary to distinguish"},
    {"row1_observation": "row1 is 0 / NaN / garbage (not expected/canary)",
     "interpretation": "dispatch offsets B and OOB reads non-B0 data",
     "next_step": "do not use dispatch with B offset; stop and triage offline"},
    {"row1_observation": "runner error / timeout / hang / health anomaly",
     "interpretation": "dispatch offset caused illegal read or unhealthy run",
     "next_step": "stop device work, triage offline, consider per-row nodes"},
)

PINNED = {
    ELF_NAME: (2656, "1b34824c652308daf280cb72bca5183ac94d4768bf518ed68ccb3b79dd2aa91b"),
    PLAN_NAME: (888, "2b82b539aa21e5373e925104c0682960893a0542646df9cbada1dc2a95f5e61c"),
    INPUT_NAME: (32768, "e7a0f11f84551d2e63ff971d6c01bf3709858e5969f6d220b8c62ff3f6c7668c"),
    EXPECTED_NAME: (4096, "ecb216656c6900406b1058fa566f8970e836d2cc0546586450cc8c5d9f53033e"),
    "meta.json": (12531, "302730844572cfe081695fbed8bc7b90d3d8000410c802435baad0bc67372dc2"),
    "SHA256SUMS": (474, "cf793a1ebece12f1020eaf0d3175c34b1498aa22fa4d9c5435fad557bf303c75"),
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
        if len(data) != size:
            problems.append("%s size %d != %d" % (name, len(data), size))
        if _sha256_bytes(data) != sha:
            problems.append("%s sha256 mismatch" % name)
    if not problems:
        issues = P8.check_probe_w2_artifacts(art_dir)
        problems.extend("generator check: %s" % x for x in issues)
        try:
            meta = P8.load_probe_w2_meta(art_dir)
            if int(meta.get("compare_bytes", 0)) != EXPECTED_BYTES:
                problems.append("meta compare_bytes != %d" % EXPECTED_BYTES)
            if int(meta.get("input_bytes", 0)) != 32768:
                problems.append("meta input_bytes != 32768")
            if meta.get("elf_name") != ELF_NAME:
                problems.append("meta elf_name mismatch")
            if meta.get("plan_name") != PLAN_NAME:
                problems.append("meta plan_name mismatch")
            if int(meta.get("plan", {}).get("dispatch", 0)) != 2:
                problems.append("meta plan dispatch != 2")
            if meta.get("device_verified") is not False:
                problems.append("meta device_verified must be false")
            if meta.get("guard", {}).get("contract") != P8.W2_CONTRACT_NAME:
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
    problems = check_artifacts(art_dir)
    guard_ok, guard_out, _rc = run_guard(art_dir)
    if not guard_ok:
        problems.append("guard strict precheck did not report PASS")
    # Negative: --no-waiver must still FAIL with exactly the 11 policy
    # findings.  A waiver must never hide a structural error.
    neg_ok, neg_out, neg_rc = run_guard(art_dir, no_waiver=True)
    if (neg_ok or neg_rc == 0
            or "FAIL (strict=True errors=11" not in neg_out):
        problems.append("guard --no-waiver negative check != 11 FAIL")
    guard_out = guard_out + "\n" + neg_out if neg_out else guard_out
    return problems, guard_out


def _run_script(remote_dir: str) -> str:
    return (
        "#!/system/bin/sh\n"
        "exec 0< %s || exit 91\n"
        "flock -x 0 || exit 92\n"
        "cd %s || exit 93\n"
        "export LD_LIBRARY_PATH=%s\n"
        "timeout %d ../xmnpu_kgraph_run --plan %s --elf-dir . "
        "--in-file %s:%s --out-file %s:%s\n"
        "rc=$?\n"
        "echo RUNNER_RC=$rc\n"
        "exit $rc\n"
    ) % (
        shlex.quote(SD.DEV_LOCK), shlex.quote(remote_dir),
        shlex.quote(SD.LIB_PATH), TIMEOUT_S, shlex.quote(PLAN_NAME),
        IN_BUF, shlex.quote(INPUT_NAME), OUT_BUF, shlex.quote(OUT_NAME),
    )


def validate_timestamp(timestamp: str) -> None:
    if not re.fullmatch(r"\d{8}_\d{6}", timestamp or ""):
        raise ValueError("timestamp must be YYYYMMDD_HHMMSS")


def remote_dir_for(timestamp: str) -> str:
    validate_timestamp(timestamp)
    return SD.DEV_ROOT + "/xmnpu/p2gemm_tma_probe_ab2b_w2_" + timestamp


def _f32(x: float) -> float:
    return struct.unpack("<f", struct.pack("<f", x))[0]


def _diagnose_row1(got: bytes, expected: bytes, art_dir: str) -> dict:
    """Classify C row1 for the design result matrix (never affects match)."""
    out = {"row1_sha256": None, "row1_match_expected": False,
           "row1_all_zero": False, "row1_nan_count": None,
           "row1_match_canary_b7": False, "classification": "short-output"}
    if len(got) < 2 * ROW_BYTES:
        return out
    r1 = got[ROW_BYTES:2 * ROW_BYTES]
    e1 = expected[ROW_BYTES:2 * ROW_BYTES]
    vals = struct.unpack("<512f", r1)
    out["row1_sha256"] = _sha256_bytes(r1)
    out["row1_match_expected"] = (r1 == e1)
    out["row1_all_zero"] = all(v == 0.0 for v in vals)
    out["row1_nan_count"] = sum(1 for v in vals if math.isnan(v))
    try:
        with open(os.path.join(art_dir, INPUT_NAME), "rb") as fh:
            xb = fh.read()
        b_off = 16384 + 7 * ROW_BYTES
        if len(xb) >= b_off + ROW_BYTES:
            b7 = struct.unpack("<512f", xb[b_off:b_off + ROW_BYTES])
            # Same two-rounding order as the oracle: prod = rn(3*B7),
            # acc = rn(+0.0f + prod) (so 3*-0.0 becomes +0.0).
            canary = struct.pack(
                "<512f", *[_f32(_f32(0.0) + _f32(_f32(3.0) * v))
                           for v in b7])
            out["row1_match_canary_b7"] = (r1 == canary)
    except OSError:
        pass
    if out["row1_match_expected"]:
        out["classification"] = "expected_no_offset"
    elif out["row1_match_canary_b7"]:
        out["classification"] = "canary_b7_offset_clamp"
    elif out["row1_nan_count"]:
        out["classification"] = "nan"
    elif out["row1_all_zero"]:
        out["classification"] = "zero"
    else:
        out["classification"] = "garbage_or_other"
    return out


def compare_output(got: bytes, expected: bytes, size_ok: bool) -> bool:
    return (size_ok and len(got) == OUTPUT_BYTES
            and len(got[:EXPECTED_BYTES]) == EXPECTED_BYTES
            and got[:EXPECTED_BYTES] == expected
            and _sha256_bytes(got[:EXPECTED_BYTES])
            == PINNED[EXPECTED_NAME][1])


def _write_sha256sums(evidence_dir: str, art_dir: str = ART_DIR) -> None:
    lines = []
    for name in PINNED:
        lines.append("%s  %s" % (_sha256_file(os.path.join(art_dir, name)),
                                 name))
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


def run_once(timestamp: str | None = None, evidence_parent: str | None = None,
             guard_out: str = "", art_dir: str = ART_DIR) -> dict:
    """Execute exactly one W2 window; no retry / variant switch."""
    ts = timestamp or _now_stamp()
    remote_dir = remote_dir_for(ts)
    parent = evidence_parent or EVIDENCE_PARENT
    evidence_dir = os.path.join(parent,
                                "evidence_tma_probe_ab2b_w2_%s" % ts)
    if os.path.exists(evidence_dir):
        raise RuntimeError("evidence directory already exists: " + evidence_dir)
    os.makedirs(evidence_dir)
    result = {
        "ok": False,
        "variant": "tma_probe_ab2b_w2",
        "timestamp": ts,
        "remote_dir": remote_dir,
        "evidence_dir": evidence_dir,
        "attempts": 0,
        "retry": False,
        "variant_switch": False,
        "guard_strict_required": True,
        "pins": {name: sha for name, (_, sha) in PINNED.items()},
        "output_bytes": OUTPUT_BYTES,
        "compare_bytes": EXPECTED_BYTES,
        "compare_range": "out[0:4096]",
        "undefined_rows": ["2", "3", "4", "5", "6", "7"],
        "row1_diagnostic": None,
        "result_matrix": list(RESULT_MATRIX),
        "expected_sha256": PINNED[EXPECTED_NAME][1],
        "out_sha256": None,
        "out_full_sha256": None,
        "out_bytes": None,
        "output_size_ok": None,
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
        cleanup_needed = True
        result["cleanup"] = {"skipped": False, "ok": None, "rc": None}
        stage = "mkdir"
        rc, out = SD.adb("shell", "mkdir -p " + shlex.quote(remote_dir))
        if rc != 0:
            raise RuntimeError("mkdir failed rc=%d: %s" % (rc, out.strip()))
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
        m = re.search(r"RUNNER_RC=(\d+)", runner_out)
        runner_rc = int(m.group(1)) if m else None
        runner_ok = (adb_rc == 0 and runner_rc == 0)
        result["runner"] = {
            "adb_rc": adb_rc,
            "rc": runner_rc,
            "elapsed_s": elapsed,
            "ok": runner_ok,
            "output": runner_out,
        }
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
        size_ok = len(got) == OUTPUT_BYTES if got is not None else False
        if got is not None:
            result["out_sha256"] = _sha256_bytes(got[:EXPECTED_BYTES])
            result["output_size_ok"] = size_ok
            result["row1_diagnostic"] = _diagnose_row1(got, expected,
                                                       art_dir)
        match = got is not None and compare_output(got, expected, size_ok)
        result["match"] = match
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
        elif not runner_ok:
            result["failed_at"] = "runner"
            result["error"] = ("runner failed: adb_rc=%r runner_rc=%r"
                               % (adb_rc, runner_rc))
        elif not pull_ok:
            result["failed_at"] = "pull"
            result["error"] = ("pull failed: "
                               + str((result["pull"] or {}).get("error", "")))
        elif not match:
            result["failed_at"] = "compare"
            result["error"] = (
                "output mismatch: got out[0:4096] sha %s (%s B), want %s; "
                "full C buffer %d B (output_size_ok=%r); C rows 2..7 "
                "uncompared"
                % (result["out_sha256"], result["out_bytes"],
                   PINNED[EXPECTED_NAME][1], OUTPUT_BYTES,
                   result["output_size_ok"]))
        else:
            result["ok"] = True
    except Exception as e:  # noqa: BLE001
        if result["failed_at"] is None:
            result["failed_at"] = stage
            result["error"] = "%s: %s" % (stage, e)
    finally:
        if cleanup_needed:
            try:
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
                "variant": "tma_probe_ab2b_w2", "timestamp": ts,
                "failed_at": result["failed_at"],
                "error": result["error"],
                "pins": {n: s for n, (_, s) in PINNED.items()},
                "note": "AB2b-W2 window failed; no retry; triage offline and "
                        "decide guard freeze before any new window.",
            })
        _write_sha256sums(evidence_dir, art_dir)
    return result


def _dry_run(timestamp: str, art_dir: str, evidence_parent: str) -> int:
    problems, guard_out = preflight_problems(art_dir)
    for guard_line in guard_out.splitlines():
        if "PASS (strict=True errors=0" in guard_line:
            print("GUARD:", guard_line.strip())
    if problems:
        print("AB2b-W2 DRY-RUN: REFUSED: host preflight failed (no adb)")
        for p in problems:
            print(" -", p)
        return 1
    ts = timestamp or _now_stamp()
    try:
        remote_dir = remote_dir_for(ts)
    except ValueError as e:
        print("DRY-RUN: REFUSED: %s" % e)
        return 2
    evidence_dir = os.path.join(
        evidence_parent, "evidence_tma_probe_ab2b_w2_%s" % ts)
    print("AB2b-W2 DRY-RUN (NO ADB COMMAND IS EXECUTED)")
    print("art_dir=%s" % art_dir)
    print("timestamp=%s" % ts)
    print("remote_dir=%s" % remote_dir)
    print("evidence_dir=%s" % evidence_dir)
    print("device=%s lock=%s" % (SD.DEVICE, SD.DEV_LOCK))
    print("approved_boot_id=%s" % SD.EXPECTED_BOOT_ID)
    print("pins:")
    for name, (size, sha) in PINNED.items():
        print("  %s  %d B  sha256=%s" % (name, size, sha))
    print("future device command:")
    print("  %s %s --run --confirm-window"
          % (sys.executable, os.path.abspath(__file__)))
    print("planned steps: health_before -> mkdir %s -> push "
          "[ELF, plan, input, run script] -> su -c sh %s "
          "(flock .devlock, timeout %d) -> pull out.bin (%d B, compare "
          "out[0:%d]) -> health_after/boot_id/root/transition -> rm -rf "
          "remote dir -> evidence files"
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
        description="P2-AB2b-W2 single-window runner "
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
            print("TMA PROBE-AB2b-W2 RUN PRECHECK: FAIL")
            return 1
        print("TMA PROBE-AB2b-W2 RUN PRECHECK: PASS")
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
    print("SINGLE-WINDOW TMA PROBE-AB2b-W2: %s remote=%s evidence=%s"
          % ("PASS" if res["ok"] else "FAIL",
             res.get("remote_dir"), res.get("evidence_dir")))
    if not res["ok"]:
        print(json.dumps({k: v for k, v in res.items()
                          if k not in ("runner", "health_before",
                                       "health_after")},
                         ensure_ascii=False, indent=2))
    return 0 if res["ok"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
