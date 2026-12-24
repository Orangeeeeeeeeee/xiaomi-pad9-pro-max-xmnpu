#!/usr/bin/env python3
"""P2-AB2a single-window device runner (lead-approved window only).

AB2a is M=8,K=1,N=512 f32 with three TMA descriptors (A/B/C, slots
0/2/4) and three u32 args (slots 6/7/8): A tensor has A[m,0] in lane 0
of each of 8 rows (T=9, uniform offset 0); B tensor repeats B[0,:] in
all 8 rows (box 512x1, dispatch=8); C writes all 8 rows (16384 B).
The kernel computes one f32 multiply plus one add (+0.0) per row
without FMA; the runner requires the full 16384 B output to match and
binds the parent input buffer "ab".

  --check: host-only strict pin/artifact/guard preflight (no adb).
  --run --confirm-window: execute exactly ONE device window:
    health before -> push frozen ELF/plan/input -> run under device flock
    with timeout 30 -> pull out.bin -> require 16384 B and exact equality
    with expected -> health after / transition check -> cleanup -> evidence.
  No retry and no variant switching.  Failure must be triaged offline and
  the ELF/plan SHAs frozen in guard before any separate window decision.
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

import xmnpu_p2_gemm_ab2 as AB2  # noqa: E402
import xmnpu_p2_gemm_static_device as SD  # noqa: E402

ART_DIR = os.path.join(ROOT, "artifacts", "xmnpu", "p2gemm_static", "ab2")
GUARD = os.path.join(HERE, "xmnpu_guard.py")
EVIDENCE_PARENT = os.path.join(ROOT, "artifacts", "xmnpu", "p2gemm_static")

ELF_NAME = "probe_ProbeGemmAb2aM8K1N512F32_7cca64e1d8.elf"
PLAN_NAME = "gemm_ab2a_m8k1n512.xkg"
INPUT_NAME = "gemm_ab2a_m8k1n512.input.bin"
EXPECTED_NAME = "gemm_ab2a_m8k1n512.expected.bin"
OUT_NAME = "out_ab2a.bin"
TIMEOUT_S = 30
IN_BUF = "ab"
OUT_BUF = "c"
EXPECTED_BYTES = 16384
OUTPUT_BYTES = 16384

PINNED = {
    ELF_NAME: (2672, "7cca64e1d8b31eedfc6fdec9320315866d7d905ffd7709cbc85ccb433ef4f395"),
    PLAN_NAME: (757, "ac50c5c53aff34feed7c3c5f92c9560b72b9afae11b88ff889c349c3c87814ed"),
    INPUT_NAME: (32768, "3efc6fd9a04c5c7987d8a59c2a8a1109b5e6c01c0414cbc8c64dc726a960a5fd"),
    EXPECTED_NAME: (16384, "e751b1614f0e3dd1df206882350a8e7ea1fc938639ceef03b86c369348a081ef"),
    "meta.json": (30030, "ca6769d23b9626e276d0f39694d487edc3c8bc90f42d2ea262742b77c5bd49e8"),
    "SHA256SUMS": (470, "a91c8cf1d817bc3ead2b7ffbd855d88dff7a0d10b1d043cafb412d85c04ff25a"),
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
        issues = AB2.check_ab2_artifacts(art_dir)
        problems.extend("generator check: %s" % x for x in issues)
        try:
            meta = AB2.load_ab2_meta(art_dir)
            if int(meta.get("valid_output_bytes", 0)) != EXPECTED_BYTES:
                problems.append("meta valid_output_bytes != %d" % EXPECTED_BYTES)
            if int(meta.get("expected_bytes", 0)) != EXPECTED_BYTES:
                problems.append("meta expected_bytes != %d" % EXPECTED_BYTES)
            if meta.get("elf_name") != ELF_NAME or meta.get("plan_name") != PLAN_NAME:
                problems.append("meta artifact names mismatch")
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
    return SD.DEV_ROOT + "/xmnpu/p2gemm_ab2a_" + timestamp


def compare_output(got: bytes, expected: bytes, size_ok: bool) -> bool:
    return (size_ok and len(got) == EXPECTED_BYTES
            and got == expected and _sha256_bytes(got) == PINNED[EXPECTED_NAME][1])


def _write_sha256sums(evidence_dir: str) -> None:
    lines = []
    for name in PINNED:
        lines.append("%s  %s" % (_sha256_file(os.path.join(ART_DIR, name)), name))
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
             guard_out: str = "") -> dict:
    """Execute exactly one AB2a window; no retry and no variant switch."""
    ts = timestamp or _now_stamp()
    remote_dir = remote_dir_for(ts)
    parent = evidence_parent or EVIDENCE_PARENT
    evidence_dir = os.path.join(parent, "evidence_ab2a_%s" % ts)
    if os.path.exists(evidence_dir):
        raise RuntimeError("evidence directory already exists: " + evidence_dir)
    os.makedirs(evidence_dir)
    result = {
        "ok": False,
        "variant": "ab2a",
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
        "compare_range": "out[0:16384]",
        "undefined_rows": [],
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
        script_local = os.path.join(evidence_dir, "run_ab2a.sh")
        with open(script_local, "w") as fh:
            fh.write(_run_script(remote_dir))
        chk = subprocess.run(["sh", "-n", script_local],
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                             text=True, timeout=10)
        if chk.returncode != 0:
            raise RuntimeError("sh -n failed: " + chk.stdout.strip())
        for name, local in (
            (ELF_NAME, os.path.join(ART_DIR, ELF_NAME)),
            (PLAN_NAME, os.path.join(ART_DIR, PLAN_NAME)),
            (INPUT_NAME, os.path.join(ART_DIR, INPUT_NAME)),
            ("run_ab2a.sh", script_local),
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
            "shell", 'su -c "sh %s"' % (remote_dir + "/run_ab2a.sh"),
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
        with open(os.path.join(ART_DIR, EXPECTED_NAME), "rb") as fh:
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
                "output mismatch: got sha %s (%s B), want %s; full 16384 B "
                "compared (output_size_ok=%r)"
                % (result["out_sha256"], result["out_bytes"],
                   PINNED[EXPECTED_NAME][1], result["output_size_ok"]))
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
                "variant": "ab2a", "timestamp": ts,
                "failed_at": result["failed_at"],
                "error": result["error"],
                "pins": {n: s for n, (_, s) in PINNED.items()},
                "note": "AB2a window failed; no retry; triage offline and "
                        "decide guard freeze before any new window.",
            })
        _write_sha256sums(evidence_dir)
    return result


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description="P2-AB2a single-window runner (default --check host-only)")
    ap.add_argument("--check", action="store_true",
                    help="host-only pins/recipe/guard preflight (no adb)")
    ap.add_argument("--run", action="store_true",
                    help="execute exactly one AB2a window")
    ap.add_argument("--confirm-window", action="store_true",
                    help="confirm lead-approved window (required for --run)")
    ap.add_argument("--evidence-parent", default=EVIDENCE_PARENT)
    ap.add_argument("--timestamp", default=None)
    args = ap.parse_args(argv)
    if args.check and args.run:
        print("REFUSED: --check and --run are mutually exclusive",
              file=sys.stderr)
        return 2
    if args.run and not args.confirm_window:
        print("REFUSED: --run requires --confirm-window", file=sys.stderr)
        return 3
    problems, guard_out = preflight_problems()
    if args.check:
        for guard_line in guard_out.splitlines():
            if "PASS (strict=True errors=0" in guard_line:
                print("GUARD:", guard_line.strip())
        for p in problems:
            print("ISSUE:", p)
        if problems:
            print("AB2a RUN PRECHECK: FAIL")
            return 1
        print("AB2a RUN PRECHECK: PASS")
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
                       guard_out=guard_out)
    except Exception as e:  # noqa: BLE001
        print("RUN REFUSED/ERROR: %s" % e, file=sys.stderr)
        return 2
    print("SINGLE-WINDOW AB2a: %s remote=%s evidence=%s"
          % ("PASS" if res["ok"] else "FAIL",
             res.get("remote_dir"), res.get("evidence_dir")))
    if not res["ok"]:
        print(json.dumps({k: v for k, v in res.items()
                          if k not in ("runner", "health_before", "health_after")},
                         ensure_ascii=False, indent=2))
    return 0 if res["ok"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
