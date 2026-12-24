#!/usr/bin/env python3
"""P2-E1 pure-VMEM counted-copy single-window device runner (lead-approved only).

E1 tests the stock 32-word ``copyKernel`` skeleton (u8 cells, count = u64 at
inline arg slot 4, only count in {0,1,2}) against an 8-byte 0x55-canary
output buffer.  The candidate ELF differs from stock only by equal-length
kernel/module names; no TMA/descriptor/a00/a20/f00/f10/C_SETUP/new d00 word.

  --check [--count N]: host-only pins + generator + guard strict preflight
      (no adb).  Without --count all three counts are checked.
  --run --count N --confirm-window: execute exactly ONE device window for
      one count: health before -> push frozen ELF/plan/input -> run once
      under device flock with timeout 30 -> pull out.bin -> require exactly
      8 B and byte equality with expected -> health after / transition
      check -> cleanup -> evidence.  No retry, no variant/count switch.
      Each count is a separate window; a failure must be triaged offline
      and the frozen pins must not be edited.

The guard preflight requires both the exact-template contract
``counted_loop_v1`` and the per-count strict plan check (exact plan SHA
whitelist added by the guard reviewer).  In particular count=9, out cap=4,
truncated plans and misordered args are rejected by guard, not just by this
runner.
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

import xmnpu_p2_e1_vmem_loop as E1  # noqa: E402
import xmnpu_p2_gemm_static_device as SD  # noqa: E402

ART_DIR = E1.ARTIFACT_DIR
GUARD = os.path.join(HERE, "xmnpu_guard.py")
EVIDENCE_PARENT = os.path.join(ROOT, "artifacts", "xmnpu", "p2e1_device")
CONTRACT = "counted_loop_v1"
TIMEOUT_S = 30
IN_BUF = "in"
OUT_BUF = "out"
EXPECTED_BYTES = 8
OUTPUT_BYTES = 8
COUNTS = (0, 1, 2)

PINNED = {
    "e1_vmem_loop.elf": (
        1560, "4d94ea9aeda6c26c030de4683199ddc3aeff88346100c75a3105a6fa921feed1"),
    "e1_count0.plan": (
        232, "43c4f2c74cb43d41886b72023be7850d038dc0678e80ba33b27217f5eb4be531"),
    "e1_count0.input.bin": (
        8, "55c53f5d490297900cefa825d0c8e8e9532ee8a118abe7d8570762cd38be9818"),
    "e1_count0.expected.bin": (
        8, "e0b5711a5b1bed6b8669816f9b4d9e2a92805ef2ec987fc98e6dcf9b93de1b5e"),
    "e1_count0.meta.json": (
        2242, "bf36889eadfb46f4871ef9d6e034f5cda20dd6dbeb7f7b23b3b8fa229eaff461"),
    "e1_count1.plan": (
        232, "d2fd47cb5d61423e7f6fc2eda369bb46c97eb3ed90c1c5c0d79c93b0a2371793"),
    "e1_count1.input.bin": (
        8, "55c53f5d490297900cefa825d0c8e8e9532ee8a118abe7d8570762cd38be9818"),
    "e1_count1.expected.bin": (
        8, "f47c4f46949a1cedf6babeec56b68ab7a87886af399d03ffe7ae7b6a51b77cb4"),
    "e1_count1.meta.json": (
        2242, "a502e9842ac64038294bde5416993645bbbc9cc96e509122d5744a529335f28c"),
    "e1_count2.plan": (
        232, "062df55f34400bfe77ece604f12184b3bee27f72e10b7f5a647379da0ddd29f6"),
    "e1_count2.input.bin": (
        8, "55c53f5d490297900cefa825d0c8e8e9532ee8a118abe7d8570762cd38be9818"),
    "e1_count2.expected.bin": (
        8, "b063082908d4a06797726fc3ae49ff56b6c4433cdda3175eb4f11cfa170a02d0"),
    "e1_count2.meta.json": (
        2242, "bf4ec43c5316c68976946850a88062bbee2d55001779ec0e5f2267ce3e39b4b6"),
}
GUARD_PASS_RE = re.compile(r": PASS \(strict=True errors=0\b")


def _require_count(count):
    if isinstance(count, bool) or not isinstance(count, int) or count not in COUNTS:
        raise ValueError("count must be one of %r" % (COUNTS,))
    return int(count)


def _sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path):
    with open(path, "rb") as fh:
        return _sha256_bytes(fh.read())


def _write_json(path, obj):
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, ensure_ascii=False, indent=2)


def _case_names(count):
    n = _require_count(count)
    return {
        "plan": "e1_count%d.plan" % n,
        "input": "e1_count%d.input.bin" % n,
        "expected": "e1_count%d.expected.bin" % n,
        "meta": "e1_count%d.meta.json" % n,
        "out": "e1_count%d.out.bin" % n,
        "script": "run_e1_count%d.sh" % n,
        "evidence": "evidence_e1_count%d_%%s" % n,
        "remote": "p2e1_count%d_%%s" % n,
    }


def _pinned_for_count(count):
    names = _case_names(count)
    return ["e1_vmem_loop.elf", names["plan"], names["input"],
            names["expected"], names["meta"]]


def check_case_artifacts(count):
    """Return artifact problems for one count (deterministic rebuild + pins)."""
    problems = []
    count = _require_count(count)
    gen_issues = E1.check_artifacts(ART_DIR)
    problems.extend("generator: %s" % x for x in gen_issues)
    for name in _pinned_for_count(count):
        if name not in PINNED:
            problems.append("no pin for selected artifact: %s" % name)
            continue
        size, sha = PINNED[name]
        path = os.path.join(ART_DIR, name)
        if not os.path.isfile(path):
            problems.append("missing selected artifact: %s" % name)
            continue
        with open(path, "rb") as fh:
            data = fh.read()
        if len(data) != size:
            problems.append("%s size %d != %d" % (name, len(data), size))
        if _sha256_bytes(data) != sha:
            problems.append("%s sha256 mismatch" % name)
    return problems


def _guard_ok(output, rc):
    if rc != 0:
        return False
    return any(GUARD_PASS_RE.search(line) for line in output.splitlines())


def _run_guard_cmd(args):
    try:
        cp = subprocess.run([sys.executable, GUARD] + args, cwd=ROOT,
                            capture_output=True, text=True, timeout=120,
                            check=False)
        return cp.returncode, (cp.stdout or "") + (cp.stderr or "")
    except Exception as exc:  # noqa: BLE001
        return 1, "guard invocation failed: %s" % exc


def run_guard(count):
    """Require template + selected plan strict guard PASS.  Returns (ok, log)."""
    names = _case_names(count)
    elf = os.path.join(ART_DIR, "e1_vmem_loop.elf")
    plan = os.path.join(ART_DIR, names["plan"])
    checks = [
        ("template", ["template", "--summary", "--contract", CONTRACT,
                      "--kernel", E1.KERNEL_NAME, elf],
         ["template", "--contract", CONTRACT, "--kernel", E1.KERNEL_NAME, elf]),
        ("plan", ["plan", "--summary", "--elf-root", ART_DIR, plan],
         ["plan", "--elf-root", ART_DIR, plan]),
    ]
    log = []
    ok = True
    for label, cmd, detail_cmd in checks:
        rc, out = _run_guard_cmd(cmd)
        log.append("== %s count=%d rc=%d ==\n%s" % (label, count, rc, out))
        if not _guard_ok(out, rc):
            ok = False
            drc, dout = _run_guard_cmd(detail_cmd)
            log.append("-- detail %s rc=%d --\n%s" % (label, drc, dout))
    return ok, "\n".join(log)


def preflight_problems(counts=(0, 1, 2)):
    problems = []
    logs = []
    for count in counts:
        problems.extend("count %d: %s" % (count, p)
                        for p in check_case_artifacts(count))
        ok, log = run_guard(count)
        logs.append("== guard preflight count=%d ==\n%s" % (count, log))
        if not ok:
            problems.append(
                "count %d: guard strict preflight did not report PASS" % count)
    return problems, "\n".join(logs)


def _run_script(remote_dir, count):
    names = _case_names(count)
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
        shlex.quote(SD.LIB_PATH), TIMEOUT_S, shlex.quote(names["plan"]),
        IN_BUF, shlex.quote(names["input"]), OUT_BUF, shlex.quote(names["out"]),
    )


def validate_timestamp(timestamp):
    if not timestamp or not re.fullmatch(r"\d{8}_\d{6}", timestamp):
        raise ValueError("timestamp must be YYYYMMDD_HHMMSS")
    try:
        parsed = time.strptime(timestamp, "%Y%m%d_%H%M%S")
    except ValueError:
        raise ValueError("timestamp must be YYYYMMDD_HHMMSS") from None
    if time.strftime("%Y%m%d_%H%M%S", parsed) != timestamp:
        raise ValueError("timestamp must be YYYYMMDD_HHMMSS")


def remote_dir_for(timestamp, count):
    validate_timestamp(timestamp)
    return SD.DEV_ROOT + "/xmnpu/" + (_case_names(count)["remote"] % timestamp)


def compare_output(got, expected, size_ok, count):
    n = _require_count(count)
    want_sha = PINNED[_case_names(n)["expected"]][1]
    return (bool(size_ok) and len(got) == EXPECTED_BYTES
            and got == expected and _sha256_bytes(got) == want_sha)


def _write_sha256sums(evidence_dir, count):
    names = _case_names(count)
    lines = []
    for name in list(_pinned_for_count(count)) + ["index.json"]:
        lines.append("%s  %s" % (_sha256_file(os.path.join(ART_DIR, name)),
                                 name))
    for name in sorted(os.listdir(evidence_dir)):
        if name == "sha256sums.txt":
            continue
        path = os.path.join(evidence_dir, name)
        if os.path.isfile(path):
            lines.append("%s  %s" % (_sha256_file(path), name))
    with open(os.path.join(evidence_dir, "sha256sums.txt"), "w",
              encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")


def _now_stamp():
    return time.strftime("%Y%m%d_%H%M%S")


def run_once(count, timestamp=None, evidence_parent=None, guard_out=""):
    """Execute exactly one E1 count window; no retry/count change."""
    count = _require_count(count)
    names = _case_names(count)
    ts = timestamp or _now_stamp()
    remote_dir = remote_dir_for(ts, count)
    parent = evidence_parent or EVIDENCE_PARENT
    evidence_dir = os.path.join(parent, names["evidence"] % ts)
    if os.path.exists(evidence_dir):
        raise RuntimeError("evidence directory already exists: " + evidence_dir)
    os.makedirs(evidence_dir)
    result = {
        "ok": False,
        "variant": "e1_vmem_count%d" % count,
        "count": count,
        "contract": CONTRACT,
        "timestamp": ts,
        "remote_dir": remote_dir,
        "evidence_dir": evidence_dir,
        "attempts": 0,
        "retry": False,
        "variant_switch": False,
        "count_switch": False,
        "guard_strict_required": True,
        "pins": {name: PINNED[name][1] for name in _pinned_for_count(count)},
        "input_sha256": PINNED[names["input"]][1],
        "expected_sha256": PINNED[names["expected"]][1],
        "output_bytes": OUTPUT_BYTES,
        "compare_bytes": EXPECTED_BYTES,
        "compare_range": "out[0:8]",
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
        with open(os.path.join(evidence_dir, "guard_summary.txt"), "w",
                  encoding="utf-8") as fh:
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
        script_local = os.path.join(evidence_dir, names["script"])
        with open(script_local, "w", encoding="utf-8") as fh:
            fh.write(_run_script(remote_dir, count))
        chk = subprocess.run(["sh", "-n", script_local],
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                             text=True, timeout=10)
        if chk.returncode != 0:
            raise RuntimeError("sh -n failed: " + chk.stdout.strip())
        for name, local in (
            ("e1_vmem_loop.elf", os.path.join(ART_DIR, "e1_vmem_loop.elf")),
            (names["plan"], os.path.join(ART_DIR, names["plan"])),
            (names["input"], os.path.join(ART_DIR, names["input"])),
            (names["script"], script_local),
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
            "shell", 'su -c "sh %s"' % (remote_dir + "/" + names["script"]),
            timeout=TIMEOUT_S + 20)
        elapsed = round(time.time() - t0, 3)
        with open(os.path.join(evidence_dir, "runner.txt"), "w",
                  encoding="utf-8") as fh:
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
            prc, pout = SD.adb("pull", remote_dir + "/" + names["out"],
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
        with open(os.path.join(ART_DIR, names["expected"]), "rb") as fh:
            expected = fh.read()
        size_ok = len(got) == OUTPUT_BYTES if got is not None else False
        if got is not None:
            result["out_sha256"] = _sha256_bytes(got[:EXPECTED_BYTES])
            result["output_size_ok"] = size_ok
        match = bool(got is not None
                     and compare_output(got, expected, size_ok, count))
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
                "output mismatch: got sha %s (%s B), want %s; full 8 B "
                "out[0:8] compared (output_size_ok=%r)"
                % (result["out_sha256"], result["out_bytes"],
                   PINNED[names["expected"]][1], result["output_size_ok"]))
        else:
            result["ok"] = True
    except Exception as exc:  # noqa: BLE001
        if result["failed_at"] is None:
            result["failed_at"] = stage
            result["error"] = "%s: %s" % (stage, exc)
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
            except Exception as exc:  # noqa: BLE001
                result["cleanup"] = {"skipped": False, "ok": False,
                                     "error": str(exc)}
                if result["ok"]:
                    result["ok"] = False
                    result["failed_at"] = "cleanup"
                    result["error"] = "cleanup failed: %s" % exc
        result["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
        _write_json(os.path.join(evidence_dir, "result.json"), result)
        if not result["ok"]:
            _write_json(os.path.join(evidence_dir, "FROZEN.json"), {
                "variant": "e1_vmem_count%d" % count,
                "count": count,
                "timestamp": ts,
                "failed_at": result["failed_at"],
                "error": result["error"],
                "pins": {name: PINNED[name][1]
                         for name in _pinned_for_count(count)},
                "note": "E1 count window failed; no retry; triage offline; "
                        "do not edit frozen pins before a new guard decision.",
            })
        _write_sha256sums(evidence_dir, count)
    return result


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="P2-E1 VMEM counted-copy single-window runner "
                    "(default --check host-only)")
    ap.add_argument("--check", action="store_true",
                    help="host-only pins/generator/guard preflight (no adb)")
    ap.add_argument("--run", action="store_true",
                    help="execute exactly one count window")
    ap.add_argument("--count", type=int, choices=COUNTS, default=None)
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
    if args.run and args.count is None:
        print("REFUSED: --run requires --count {0,1,2}", file=sys.stderr)
        return 3
    check_counts = (args.count,) if args.count is not None else COUNTS
    problems, guard_out = preflight_problems(check_counts)
    if args.check:
        for line in guard_out.splitlines():
            if "PASS (strict=True errors=0" in line:
                print("GUARD:", line.strip())
        for p in problems:
            print("ISSUE:", p)
        if problems:
            print("E1 RUN PRECHECK: FAIL")
            return 1
        print("E1 RUN PRECHECK: PASS")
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
        res = run_once(count=args.count, timestamp=args.timestamp,
                       evidence_parent=args.evidence_parent,
                       guard_out=guard_out)
    except Exception as exc:  # noqa: BLE001
        print("RUN REFUSED/ERROR: %s" % exc, file=sys.stderr)
        return 2
    print("SINGLE-WINDOW E1 count=%d: %s remote=%s evidence=%s"
          % (args.count, "PASS" if res["ok"] else "FAIL",
             res.get("remote_dir"), res.get("evidence_dir")))
    if not res["ok"]:
        print(json.dumps({k: v for k, v in res.items()
                          if k not in ("runner", "health_before", "health_after")},
                         ensure_ascii=False, indent=2))
    return 0 if res["ok"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
