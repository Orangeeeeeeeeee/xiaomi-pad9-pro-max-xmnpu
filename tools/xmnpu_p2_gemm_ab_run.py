#!/usr/bin/env python3
"""P2-AB0 single-window device runner (lead-approved window only).

The check-only gate lives in ``xmnpu_p2_gemm_ab_device.py``.  This module
adds the one-shot device path for AB0 (M=3,K=2,N=512 f32, 144-word ELF):

  * ``--check``: host-only.  Re-runs the exact pin/recipe/guard-strict gate
    and exits without touching adb.
  * ``--run --confirm-window``: executes **one** AB0 window:
      - host preflight (pins + guard strict PASS) required;
      - device health before (adb devices, approved boot_id, uptime, uid=0);
      - push frozen ELF/plan/input and a shell script to an independent
        remote dir under /data/local/tmp/fsr4_npu/xmnpu/;
      - run once under ``flock`` on the device lock with ``timeout 30``:
          ../xmnpu_kgraph_run --plan <plan> --elf-dir . \
              --in-file a:<input> --out-file c:out_ab0.bin
      - pull out_ab0.bin, require 16384 B, compare only out[0:6144] with
        expected (rows 3..7 are undefined by design);
      - health after + boot/uptime/root transition checks;
      - remove remote dir; write evidence under
        artifacts/xmnpu/p2gemm_static/evidence_ab0_<timestamp>/;
      - never retries and never switches variant.

The production guard pins and AB0 gate contract stay in ``xmnpu_guard.py``
and ``xmnpu_p2_gemm_ab_device.py``; this runner only consumes them.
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
import xmnpu_p2_gemm_ab_device as GD  # noqa: E402
import xmnpu_p2_gemm_static_device as SD  # noqa: E402

ART_DIR = GD.ART_DIR_DEFAULT
EVIDENCE_PARENT = os.path.join(ROOT, "artifacts", "xmnpu", "p2gemm_static")
ELF_NAME = "probe_ProbeGemmAb0M3K2N512F32_30b9ed3700.elf"
PLAN_NAME = "gemm_ab0_m3k2n512.xkg"
INPUT_NAME = "gemm_ab0_m3k2n512.input.bin"
EXPECTED_NAME = "gemm_ab0_m3k2n512.expected.bin"
EXPECTED_BYTES = 6144
OUTPUT_BYTES = 16384
OUT_NAME = "out_ab0.bin"
TIMEOUT_S = 30
IN_BUF = "a"
OUT_BUF = "c"


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: str) -> str:
    with open(path, "rb") as fh:
        return _sha256_bytes(fh.read())


def _write_json(path: str, obj) -> None:
    with open(path, "w") as fh:
        json.dump(obj, fh, ensure_ascii=False, indent=2)


def preflight_problems() -> tuple[list[str], str]:
    """Host-only AB0 gate: exact pins/recipe + guard strict PASS."""
    issues, _ = GD.check_artifacts(ART_DIR)
    problems = list(issues)
    guard_ok, guard_out = GD.run_guard(ART_DIR, PLAN_NAME)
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
    return SD.DEV_ROOT + "/xmnpu/p2gemm_ab0_" + timestamp


def compare_output(got: bytes, length_ok: bool) -> bool:
    return bool(length_ok) and len(got) >= EXPECTED_BYTES


def _write_sha256sums(evidence_dir: str) -> None:
    lines = []
    for name in (ELF_NAME, PLAN_NAME, INPUT_NAME, EXPECTED_NAME, "meta.json"):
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
    """Execute exactly one AB0 window.  No retry and no variant switch."""
    ts = timestamp or _now_stamp()
    remote_dir = remote_dir_for(ts)
    parent = evidence_parent or EVIDENCE_PARENT
    evidence_dir = os.path.join(parent, "evidence_ab0_%s" % ts)
    if os.path.exists(evidence_dir):
        raise RuntimeError("evidence directory already exists: " + evidence_dir)
    os.makedirs(evidence_dir)
    result = {
        "ok": False,
        "variant": "ab0",
        "timestamp": ts,
        "remote_dir": remote_dir,
        "evidence_dir": evidence_dir,
        "attempts": 0,
        "retry": False,
        "variant_switch": False,
        "guard_strict_required": True,
        "pins": dict(GD.PINNED),
        "output_bytes": OUTPUT_BYTES,
        "compare_bytes": EXPECTED_BYTES,
        "compare_range": "out[0:6144]",
        "undefined_rows": [3, 4, 5, 6, 7],
        "expected_sha256": GD.PINNED["expected"],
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
    health_before = None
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
        script_local = os.path.join(evidence_dir, "run_ab0.sh")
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
            ("run_ab0.sh", script_local),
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
            "shell",
            'su -c "sh %s"' % (remote_dir + "/run_ab0.sh"),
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
        match = False
        if got is not None:
            got_cmp = got[:EXPECTED_BYTES]
            result["out_sha256"] = _sha256_bytes(got_cmp)
            result["output_size_ok"] = (len(got) == OUTPUT_BYTES)
            match = (result["output_size_ok"]
                     and compare_output(got_cmp, True)
                     and got_cmp == expected
                     and _sha256_bytes(got_cmp) == GD.PINNED["expected"])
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
                "output mismatch: got sha %s (%s B), want %s; compared first "
                "%d B of output %d B (output_size_ok=%r)"
                % (result["out_sha256"], result["out_bytes"],
                   GD.PINNED["expected"], EXPECTED_BYTES, OUTPUT_BYTES,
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
        _write_sha256sums(evidence_dir)
    return result


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description="P2-AB0 single-window runner (default --check host-only)")
    ap.add_argument("--check", action="store_true",
                    help="host-only pins/recipe/guard preflight (no adb)")
    ap.add_argument("--run", action="store_true",
                    help="execute exactly one AB0 window")
    ap.add_argument("--confirm-window", action="store_true",
                    help="confirm lead-approved window (required for --run)")
    ap.add_argument("--evidence-parent", default=EVIDENCE_PARENT,
                    help="evidence parent dir (default artifacts/xmnpu/p2gemm_static)")
    ap.add_argument("--timestamp", default=None,
                    help="test-only YYYYMMDD_HHMMSS override")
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
            print("AB0 RUN PRECHECK: FAIL")
            return 1
        print("AB0 RUN PRECHECK: PASS")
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
    print("SINGLE-WINDOW AB0: %s remote=%s evidence=%s"
          % ("PASS" if res["ok"] else "FAIL",
             res.get("remote_dir"), res.get("evidence_dir")))
    print(json.dumps({k: v for k, v in res.items()
                      if k not in ("runner", "health_before", "health_after")},
                     ensure_ascii=False, indent=2))
    return 0 if res["ok"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
