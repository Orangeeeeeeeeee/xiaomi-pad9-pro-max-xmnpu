#!/usr/bin/env python3
"""P2-TMA-Probe-A single-window device runner (lead/user-approved window only).

Candidate A reuses the exact AB2a ELF byte-for-byte (multiply body,
``ProbeGemmAb2aM8K1N512F32``, 128 words, f00/f10/window words unchanged) with
one new plan: B TMA box/tensor rows=2 (B box bytes 512*2*4 = 0x1000, B window
[0x2000,0x3000) < C window 0x4000), A/C keep AB2a box1/tensor rows 8, single
block dispatch=1, block=512, shared=0x20000.  The output buffer ``c`` is 16384
B (8 rows) but only C row0 (first 2048 B) is compared; C rows 1..7 are
uncompared/undefined.

  --check: host-only strict pin/artifact/guard preflight (no adb).
  --run --confirm-window: execute exactly ONE device window:
    health before -> push pinned ELF/plan/input -> run under device flock
    with timeout 30 -> pull out.bin -> require 16384 B and exact equality of
    out[0:2048] with expected -> health after / transition check -> cleanup ->
    evidence.  No retry and no variant switching.  Failure stops immediately
    and writes FROZEN.json; triage offline before any new window decision.

This module is a pinned copy of the reviewed AB2a runner pattern; it does not
modify AB2a artifacts/contracts or any guard waiver.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shlex
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

import xmnpu_p2_tma_probe_a as PA  # noqa: E402
import xmnpu_p2_gemm_static_device as SD  # noqa: E402

ART_DIR = os.path.join(ROOT, "artifacts", "xmnpu", "p2gemm_static",
                       "tma_probe_a")
GUARD = os.path.join(HERE, "xmnpu_guard.py")
EVIDENCE_PARENT = os.path.join(ROOT, "artifacts", "xmnpu", "p2gemm_static")

ELF_NAME = PA.PROBE_A_ELF_NAME
PLAN_NAME = PA.PROBE_A_STEM + ".xkg"
INPUT_NAME = PA.PROBE_A_STEM + ".input.bin"
EXPECTED_NAME = PA.PROBE_A_STEM + ".expected.bin"
OUT_NAME = "out_tma_probe_a.bin"
TIMEOUT_S = 30
IN_BUF = "ab"
OUT_BUF = "c"
EXPECTED_BYTES = 2048
OUTPUT_BYTES = 16384

PINNED = {
    ELF_NAME: (2672, "7cca64e1d8b31eedfc6fdec9320315866d7d905ffd7709cbc85ccb433ef4f395"),
    PLAN_NAME: (997, "7b4dcc324e657aa61a760b04afe61375c4d9b7c3e5f77ba6b0ce3c481fbe5c53"),
    INPUT_NAME: (32768, "f01b6e9e9ec580360cbe188bcb22db3fe4d4de9af5dd227387eb747f2c1c75e5"),
    EXPECTED_NAME: (2048, "7dcc5f80ef94abfd9e20a92be101aca0b2babfc7b9f97b8f0ae469026e856265"),
    "meta.json": (18068, "74a3d44c81aec426ab0b4aaefe399ce3709f6f2bff6018cda7b7944e4845adae"),
    "SHA256SUMS": (470, "8e18a55b21fa3cfaab0713e9a98f655abf739cebabb35b0a0e610a935f9c53ee"),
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
        issues = PA.check_probe_a_artifacts(art_dir)
        problems.extend("generator check: %s" % x for x in issues)
        try:
            meta = PA.load_probe_a_meta(art_dir)
            if int(meta.get("compare_bytes", 0)) != EXPECTED_BYTES:
                problems.append("meta compare_bytes != %d" % EXPECTED_BYTES)
            if int(meta.get("input_bytes", 0)) != 32768:
                problems.append("meta input_bytes != 32768")
            if meta.get("elf_name") != ELF_NAME or meta.get("plan_name") != PLAN_NAME:
                problems.append("meta artifact names mismatch")
            if int(meta.get("plan", {}).get("dispatch", 0)) != 1:
                problems.append("meta plan dispatch != 1")
        except Exception as e:  # noqa: BLE001
            problems.append("meta parse failed: %s" % e)
    return problems


def guard_summary_ok(output: str, rc: int) -> bool:
    if rc != 0:
        return False
    return any(GUARD_PASS_RE.search(line) for line in output.splitlines())


def run_guard(art_dir: str = ART_DIR) -> tuple[bool, str]:
    plan_path = os.path.join(art_dir, PLAN_NAME)
    cmd = [sys.executable, GUARD, "plan", "--summary", "--elf-root",
           art_dir, plan_path]
    try:
        cp = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True,
                            timeout=120, check=False)
    except Exception as e:  # noqa: BLE001
        return False, "guard invocation failed: %s" % e
    output = (cp.stdout or "") + (cp.stderr or "")
    if guard_summary_ok(output, cp.returncode):
        return True, output
    try:
        cp2 = subprocess.run(
            [sys.executable, GUARD, "plan", "--elf-root", art_dir, plan_path],
            cwd=ROOT, capture_output=True, text=True, timeout=120, check=False)
        detail = (cp2.stdout or "") + (cp2.stderr or "")
        if detail:
            output += "\n" + detail
    except Exception as e:  # noqa: BLE001
        output += "\nguard detail invocation failed: %s" % e
    return False, output


def preflight_problems(art_dir: str = ART_DIR) -> tuple[list[str], str]:
    problems = check_artifacts(art_dir)
    guard_ok, guard_out = run_guard(art_dir)
    if not guard_ok:
        problems.append("guard strict precheck did not report PASS")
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
    return SD.DEV_ROOT + "/xmnpu/p2gemm_tma_probe_a_" + timestamp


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
    """Execute exactly one candidate-A window; no retry / variant switch."""
    ts = timestamp or _now_stamp()
    remote_dir = remote_dir_for(ts)
    parent = evidence_parent or EVIDENCE_PARENT
    evidence_dir = os.path.join(parent, "evidence_tma_probe_a_%s" % ts)
    if os.path.exists(evidence_dir):
        raise RuntimeError("evidence directory already exists: " + evidence_dir)
    os.makedirs(evidence_dir)
    result = {
        "ok": False,
        "variant": "tma_probe_a",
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
        "compare_range": "out[0:2048]",
        "undefined_rows": ["1", "2", "3", "4", "5", "6", "7"],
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
        script_local = os.path.join(evidence_dir, "run_tma_probe_a.sh")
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
            ("run_tma_probe_a.sh", script_local),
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
            "shell", 'su -c "sh %s"' % (remote_dir + "/run_tma_probe_a.sh"),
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
                "output mismatch: got out[0:2048] sha %s (%s B), want %s; "
                "full C buffer %d B (output_size_ok=%r); C rows 1..7 "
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
                "variant": "tma_probe_a", "timestamp": ts,
                "failed_at": result["failed_at"],
                "error": result["error"],
                "pins": {n: s for n, (_, s) in PINNED.items()},
                "note": "TMA Probe-A candidate A window failed; no retry; "
                        "triage offline and decide guard freeze before any "
                        "new window.",
            })
        _write_sha256sums(evidence_dir, art_dir)
    return result


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description="P2-TMA-Probe-A single-window runner "
                    "(default --check host-only)")
    ap.add_argument("--check", action="store_true",
                    help="host-only pins/recipe/guard preflight (no adb)")
    ap.add_argument("--run", action="store_true",
                    help="execute exactly one candidate-A window")
    ap.add_argument("--confirm-window", action="store_true",
                    help="confirm lead/user-approved window (required for "
                         "--run)")
    ap.add_argument("--evidence-parent", default=EVIDENCE_PARENT)
    ap.add_argument("--timestamp", default=None)
    ap.add_argument("--art-dir", default=ART_DIR)
    args = ap.parse_args(argv)
    if args.check and args.run:
        print("REFUSED: --check and --run are mutually exclusive",
              file=sys.stderr)
        return 2
    if args.run and not args.confirm_window:
        print("REFUSED: --run requires --confirm-window", file=sys.stderr)
        return 3
    problems, guard_out = preflight_problems(args.art_dir)
    if args.check:
        for guard_line in guard_out.splitlines():
            if "PASS (strict=True errors=0" in guard_line:
                print("GUARD:", guard_line.strip())
        for p in problems:
            print("ISSUE:", p)
        if problems:
            print("TMA PROBE-A RUN PRECHECK: FAIL")
            return 1
        print("TMA PROBE-A RUN PRECHECK: PASS")
        return 0
    if not args.run:
        ap.print_help()
        return 2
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
    print("SINGLE-WINDOW TMA PROBE-A: %s remote=%s evidence=%s"
          % ("PASS" if res["ok"] else "FAIL",
             res.get("remote_dir"), res.get("evidence_dir")))
    if not res["ok"]:
        print(json.dumps({k: v for k, v in res.items()
                          if k not in ("runner", "health_before", "health_after")},
                         ensure_ascii=False, indent=2))
    return 0 if res["ok"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
