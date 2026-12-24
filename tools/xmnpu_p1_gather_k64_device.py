#!/usr/bin/env python3
"""P1 Gather K>64 single-window device probe (lead-approved window only).

Covers one frozen frontend case: K=70, f16, shape [1,1,1,16], axis=3
(the last physical axis), output [1,1,1,70].  The frontend emits two stock
Gather chunks (64 + 6) and merges them through layout_channel_concat
(two stock DemoAdd copy2d nodes).  This path is host-interpret and guard
verified; it exercises the multi-node K>64 route, not layout_transpose,
rank>4, runtime indices, or K>65535.  Other shapes stay host-only.

  --check: host-only frozen-pin + plan structure + strict guard preflight
           (never invokes adb).
  --run --confirm-window: execute exactly ONE device window on the single
           frozen case:
    health before -> push frozen ELFs/plan/3 inputs -> run under device flock
    with timeout 30 -> pull out_Y.bin -> require 4096 B with
    out[0:140] == expected and out[140:4096] == zero -> health after and
    transition check -> remove the remote temp dir -> evidence JSON.
  No retry and no variant switching.  A failed window writes FROZEN.json;
  triage must stay offline before any separate lead decision.

  --generate-artifacts DIR: reproduce the frozen artifact set from the
           tracked frontend test on a fresh/empty directory (host-only).

Device policy: kernel execution happens under /data/local/tmp/fsr4_npu/.devlock
in the remote shell; only files under /data/local/tmp/fsr4_npu and /tmp are
written.  No system partition, boot, or property changes are made.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

# Keep the device constants local: unlike older runners this probe does not
# pin a historical boot_id.  It requires root and an unchanged boot_id across
# the one execution; a reboot would break the transition/root checks.
DEVICE = "192.168.233.158:5555"
DEV_ROOT = "/data/local/tmp/fsr4_npu"
DEV_LOCK = DEV_ROOT + "/.devlock"
LIB_PATH = DEV_ROOT + ":/vendor/lib64:/system/lib64"
RUNNER_TIMEOUT_S = 30

ART_DIR = os.path.join(
    ROOT, "artifacts", "xmnpu", "p1_gather_k64", "k70_f16_rank4_lastaxis")
EVIDENCE_PARENT = os.path.join(ROOT, "artifacts", "xmnpu", "p1_gather_k64")

CASE = "k70_f16_rank4_1x1x1_outer_inner1"
PLAN_NAME = "plan.xkg"
ELF_NAMES = ("elf30_gatherFloat.elf", "demo_add_f16_copy.elf")
INPUTS = (
    ("X", "in__X.bin"),
    ("Y__gk64_g0__idx", "in__Y__gk64_g0__idx.bin"),
    ("Y__gk64_g1__idx", "in__Y__gk64_g1__idx.bin"),
)
EXPECTED_NAME = "expected.bin"
EXPECTED_BYTES = 140
OUT_BUF = "Y"
OUT_FILE = "out_Y.bin"
OUTPUT_BYTES = 4096

# SHA-256 pins of every frozen artifact file (including the stock ELFs).
PINNED = {
    "plan.xkg": (1419, "8a4afa6fb2cb7fa63f3d28f7903dfb0b1d0fb8b64f698886077a2b348407a0da"),
    "in__X.bin": (8224, "93357bcf4976d8050e51750fbe34310b5c02aa3d17f0b0a0ba4f0913b532acb2"),
    "in__Y__gk64_g0__idx.bin": (4352, "b48219671e1f80311e23f1313e9629f24a1b635bb41fea6e9ee689e087b0075b"),
    "in__Y__gk64_g1__idx.bin": (4120, "b34456f30be3fb9e6eefcf3ba6e1c40a3376aa20b03ec72ca4881a58c49324e5"),
    "expected.bin": (140, "289cbc11ba01006bacd6ad6a1391930c147dff5798a21adf69f8f93ad19e541f"),
    "elf30_gatherFloat.elf": (23832, "9f607f81c71cc776e52e89d6ff791494df3d6505fee2ec06c35d03fec92e5f6c"),
    "demo_add_f16_copy.elf": (2600, "0721c0252474cd3a9faf3086bffee64cf515c57921ca6db71f8e7cf4919f8d98"),
    "meta.json": (1358, "57735cda2194bbf5b5f45e2ec88429fba956fc435f71148087034386668ab5d7"),
}

GUARD_PASS_RE = re.compile(
    r": PASS \(strict=True errors=0 warnings=0 infos=0\b")
_TIMESTAMP_RE = re.compile(r"\d{8}_\d{6}")


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: str) -> str:
    with open(path, "rb") as fh:
        return _sha256_bytes(fh.read())


def _write_json(path: str, obj) -> None:
    with open(path, "w") as fh:
        json.dump(obj, fh, ensure_ascii=False, indent=2)


def _now_stamp() -> str:
    return time.strftime("%Y%m%d_%H%M%S")


def validate_timestamp(timestamp: str) -> None:
    if not _TIMESTAMP_RE.fullmatch(timestamp or ""):
        raise ValueError("timestamp must be YYYYMMDD_HHMMSS")


def remote_dir_for(timestamp: str) -> str:
    validate_timestamp(timestamp)
    return "%s/xmnpu/p1gather_k64_%s" % (DEV_ROOT, timestamp)


def generate_artifacts(out_dir: str) -> None:
    """Reproduce the frozen artifact set from the tracked frontend tests.

    Host-only.  Refuses a missing or non-empty target so a frozen directory
    cannot be silently rewritten.  The default ELF sources are the local
    artifacts corpus; their copied bytes are pinned by callers.
    """
    import xmnpu_onnx_min as OM
    import xmnpu_graph_compiler as GC
    import test_xmnpu_onnx_gather_k64 as TK

    if os.path.exists(out_dir) and os.listdir(out_dir):
        raise RuntimeError("artifact target is not empty: %s" % out_dir)
    os.makedirs(out_dir, exist_ok=True)
    cases = {c["name"]: c for c in TK.make_cases()}
    if CASE not in cases:
        raise RuntimeError("frontend test case missing: %s" % CASE)
    c = cases[CASE]
    g = OM.parse_model(c["model"])
    ir = OM.Frontend(g, c["in_n"], c["in_hex"]).run()
    comp = GC.compile_graph(ir)
    plan = comp["plan"]
    with open(os.path.join(out_dir, PLAN_NAME), "w") as fh:
        fh.write(plan)
    input_meta = []
    for name, filename in INPUTS:
        b = comp["bufs"].get(name)
        if b is None or ("buf %s %d in" % (name, b["size"])) not in plan:
            raise RuntimeError("compiled plan lacks input buffer %s" % name)
        init = b.get("init")
        if not isinstance(init, str) or not init.startswith("hex:"):
            raise RuntimeError("input buffer %s has no hex init" % name)
        raw = bytes.fromhex(init[4:])
        size = b["size"]
        if len(raw) > size:
            raise RuntimeError("input init too large for %s" % name)
        data = raw + b"\x00" * (size - len(raw))
        with open(os.path.join(out_dir, filename), "wb") as fh:
            fh.write(data)
        input_meta.append({
            "name": name, "file": filename, "bytes": size,
            "sha256": _sha256_bytes(data),
        })
    expected = c["expected"]
    with open(os.path.join(out_dir, EXPECTED_NAME), "wb") as fh:
        fh.write(expected)
    srcs = (
        os.path.join(ROOT, "artifacts", "mac-analysis", "kernels",
                     "elf30_gatherFloat.elf"),
        os.path.join(ROOT, "artifacts", "xmnpu", "tile", "elfs",
                     "demo_add_f16_copy.elf"),
    )
    for src, name in zip(srcs, ELF_NAMES):
        if not os.path.isfile(src):
            raise RuntimeError("ELF source missing: %s" % src)
        shutil.copyfile(src, os.path.join(out_dir, name))
    out_size = int(comp["bufs"][OUT_BUF]["size"])
    meta = {
        "case": CASE,
        "dims": c["dims"],
        "axis": 3,
        "K": 70,
        "dtype": "f16",
        "expected_bytes": len(expected),
        "plan_name": PLAN_NAME,
        "elfs": list(ELF_NAMES),
        "inputs": input_meta,
        "expected_file": EXPECTED_NAME,
        "expected_sha256": _sha256_bytes(expected),
        "ir_nodes": [[n["op"], n.get("K")] for n in ir["nodes"]],
        "output": {
            "name": OUT_BUF,
            "file": OUT_FILE,
            "declared_bytes": out_size,
            "valid_bytes": len(expected),
            "compare": "out[0:140]==expected and out[140:4096]==zero",
        },
        "guard_note": (
            "stock ELF only; generated plan - lead strict guard before device"
        ),
    }
    with open(os.path.join(out_dir, "meta.json"), "w") as fh:
        json.dump(meta, fh, ensure_ascii=False, indent=2)
        fh.write("\n")


def check_artifacts(art_dir: str = ART_DIR) -> list[str]:
    """Verify frozen pins, metadata and the small structural plan contract."""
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
        data = open(path, "rb").read()
        if len(data) != size:
            problems.append("%s size %d != %d" % (name, len(data), size))
        if _sha256_bytes(data) != sha:
            problems.append("%s sha256 mismatch" % name)
    if problems:
        return problems
    try:
        meta = json.load(open(os.path.join(art_dir, "meta.json")))
    except Exception as exc:  # noqa: BLE001
        return ["meta.json parse failed: %s" % exc]
    want_meta = {
        "case": CASE, "axis": 3, "K": 70, "dtype": "f16",
        "expected_bytes": EXPECTED_BYTES, "plan_name": PLAN_NAME,
    }
    for key, want in want_meta.items():
        if meta.get(key) != want:
            problems.append("meta.%s %r != %r" % (key, meta.get(key), want))
    if meta.get("dims") != [1, 1, 1, 70] or meta.get("ir_nodes") != [
            ["gather", 64], ["gather", 6], ["layout_channel_concat", None]]:
        problems.append("meta dims/ir_nodes mismatch")
    if meta.get("elfs") != list(ELF_NAMES):
        problems.append("meta elfs mismatch")
    if meta.get("expected_file") != EXPECTED_NAME:
        problems.append("meta expected_file mismatch")
    if meta.get("expected_sha256") != PINNED[EXPECTED_NAME][1]:
        problems.append("meta expected_sha256 mismatch")
    want_inputs = [
        {"name": name, "file": fname, "bytes": PINNED[fname][0],
         "sha256": PINNED[fname][1]}
        for name, fname in INPUTS
    ]
    if meta.get("inputs") != want_inputs:
        problems.append("meta inputs differ from frozen input contract")
    out = meta.get("output") or {}
    if (out.get("name") != OUT_BUF or out.get("file") != OUT_FILE
            or out.get("declared_bytes") != OUTPUT_BYTES
            or out.get("valid_bytes") != EXPECTED_BYTES
            or out.get("compare") !=
            "out[0:140]==expected and out[140:4096]==zero"):
        problems.append("meta output contract mismatch")
    plan = open(os.path.join(art_dir, PLAN_NAME), "r").read()
    if not plan.startswith("# xmnpu graph plan"):
        problems.append("plan header mismatch")
    if "buf %s %d zero" % (OUT_BUF, OUTPUT_BYTES) not in plan:
        problems.append("plan output buffer declaration missing")
    for name, fname in INPUTS:
        line = "buf %s %d in" % (name, PINNED[fname][0])
        if line not in plan:
            problems.append("plan input declaration missing: %s" % name)
    if plan.count("\nnode ") != 4 or plan.count("\nedge ") != 3:
        problems.append("plan node/edge count is not 4/3")
    if plan.count("elf30_gatherFloat.elf") != 2:
        problems.append("plan must use the gather ELF twice")
    if plan.count("demo_add_f16_copy.elf") != 2:
        problems.append("plan must use the copy2d ELF twice")
    return problems


def guard_summary_ok(output: str, rc: int) -> bool:
    if rc != 0:
        return False
    return any(GUARD_PASS_RE.search(line) for line in output.splitlines())


def run_guard(art_dir: str = ART_DIR) -> tuple[bool, str]:
    plan_path = os.path.join(art_dir, PLAN_NAME)
    cmd = [sys.executable, os.path.join(HERE, "xmnpu_guard.py"),
           "plan", "--summary", "--elf-root", art_dir, plan_path]
    try:
        cp = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True,
                            timeout=120, check=False)
    except Exception as exc:  # noqa: BLE001
        return False, "guard invocation failed: %s" % exc
    output = (cp.stdout or "") + (cp.stderr or "")
    if guard_summary_ok(output, cp.returncode):
        return True, output
    try:
        cp2 = subprocess.run(
            [sys.executable, os.path.join(HERE, "xmnpu_guard.py"),
             "plan", "--elf-root", art_dir, plan_path],
            cwd=ROOT, capture_output=True, text=True, timeout=120, check=False)
        detail = (cp2.stdout or "") + (cp2.stderr or "")
        if detail:
            output += "\n" + detail
    except Exception as exc:  # noqa: BLE001
        output += "\nguard detail invocation failed: %s" % exc
    return False, output


def preflight_problems(art_dir: str = ART_DIR) -> tuple[list[str], str]:
    problems = check_artifacts(art_dir)
    ok, output = run_guard(art_dir)
    if not ok:
        problems.append("guard strict precheck did not report PASS")
    return problems, output


def _run_script(remote_dir: str) -> str:
    infiles = " ".join(
        "--in-file %s:%s" % (name, shlex.quote(fname))
        for name, fname in INPUTS
    )
    return (
        "#!/system/bin/sh\n"
        "exec 0< %s || exit 91\n"
        "flock -x 0 || exit 92\n"
        "cd %s || exit 93\n"
        "export LD_LIBRARY_PATH=%s\n"
        "timeout %d ../xmnpu_kgraph_run --plan %s --elf-dir . %s "
        "--out-file %s:%s\n"
        "rc=$?\n"
        "echo RUNNER_RC=$rc\n"
        "exit $rc\n"
    ) % (
        shlex.quote(DEV_LOCK), shlex.quote(remote_dir),
        shlex.quote(LIB_PATH), RUNNER_TIMEOUT_S, shlex.quote(PLAN_NAME),
        infiles, OUT_BUF, shlex.quote(OUT_FILE),
    )


def _run(cmd, timeout=30):
    try:
        cp = subprocess.run(cmd, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True,
                            timeout=timeout)
        return cp.returncode, cp.stdout
    except subprocess.TimeoutExpired as exc:
        out = exc.stdout or ""
        if isinstance(out, bytes):
            out = out.decode("utf-8", "replace")
        return 124, "TIMEOUT: %s\n%s" % (cmd, out)


def adb(*args, timeout=30):
    return _run(["adb", "-s", DEVICE] + list(args), timeout=timeout)


def _uptime_seconds(text: str):
    try:
        return float(text.split()[0])
    except Exception:  # noqa: BLE001
        return None


def device_health() -> dict:
    """Read device listing, boot id, uptime and root.  Never raises."""
    problems: list[str] = []
    rc, devs = adb("devices")
    lines = [ln.split() for ln in devs.splitlines() if ln.strip()]
    listed = any(len(p) >= 2 and p[0] == DEVICE and p[1] == "device"
                 for p in lines)
    if rc != 0 or not listed:
        problems.append("adb devices did not list %s as device: %r"
                        % (DEVICE, devs.strip()))
    rc1, boot = adb("shell", "cat /proc/sys/kernel/random/boot_id")
    rc2, up = adb("shell", "cat /proc/uptime")
    rc3, root = adb("shell", "su -c id")
    b = boot.strip().splitlines()[-1].strip() if boot.strip() else ""
    if rc1 != 0 or not b:
        problems.append("boot_id read failed rc=%d" % rc1)
    if rc2 != 0 or _uptime_seconds(up) is None:
        problems.append("uptime read/parse failed: %r" % up)
    if rc3 != 0 or "uid=0" not in root:
        problems.append("root uid=0 missing: %r" % root)
    return {"ok": not problems, "boot_id": b, "uptime": up.strip(),
            "id": root.strip(), "problems": problems}


def _check_transition(h0: dict, h1: dict) -> list[str]:
    problems: list[str] = []
    if h0.get("boot_id") != h1.get("boot_id"):
        problems.append("boot_id changed: %r -> %r"
                        % (h0.get("boot_id"), h1.get("boot_id")))
    u0 = _uptime_seconds(h0.get("uptime", ""))
    u1 = _uptime_seconds(h1.get("uptime", ""))
    if u0 is None or u1 is None:
        problems.append("uptime not parseable: %r -> %r"
                        % (h0.get("uptime"), h1.get("uptime")))
    elif u1 < u0:
        problems.append("uptime not monotonic: %r -> %r"
                        % (h0.get("uptime"), h1.get("uptime")))
    if "uid=0" not in h1.get("id", ""):
        problems.append("root lost after run: id=%r" % h1.get("id"))
    return problems


def compare_output(got: bytes, expected: bytes) -> bool:
    if len(expected) != EXPECTED_BYTES or len(got) != OUTPUT_BYTES:
        return False
    return got[:EXPECTED_BYTES] == expected and got[EXPECTED_BYTES:] == b"\x00" * (
        OUTPUT_BYTES - EXPECTED_BYTES)


def _write_sha256sums(evidence_dir: str, art_dir: str = ART_DIR) -> None:
    lines = []
    for name in PINNED:
        lines.append("%s  %s" % (_sha256_file(os.path.join(art_dir, name)), name))
    for name in sorted(os.listdir(evidence_dir)):
        if name == "sha256sums.txt":
            continue
        path = os.path.join(evidence_dir, name)
        if os.path.isfile(path):
            lines.append("%s  %s" % (_sha256_file(path), name))
    with open(os.path.join(evidence_dir, "sha256sums.txt"), "w") as fh:
        fh.write("\n".join(lines) + "\n")


def run_once(timestamp: str | None = None, evidence_parent: str | None = None,
             guard_out: str = "", art_dir: str = ART_DIR) -> dict:
    """Execute exactly one frozen-case window; no retry or variant change."""
    ts = timestamp or _now_stamp()
    validate_timestamp(ts)
    problems = check_artifacts(art_dir)
    if problems:
        raise RuntimeError("frozen artifact check failed: " + "; ".join(problems))
    remote_dir = remote_dir_for(ts)
    parent = evidence_parent or EVIDENCE_PARENT
    evidence_dir = os.path.join(parent, "evidence_gather_k64_%s" % ts)
    if os.path.exists(evidence_dir):
        raise RuntimeError("evidence directory already exists: " + evidence_dir)
    os.makedirs(evidence_dir)
    result = {
        "ok": False,
        "case": CASE,
        "timestamp": ts,
        "remote_dir": remote_dir,
        "evidence_dir": evidence_dir,
        "attempts": 0,
        "retry": False,
        "variant_switch": False,
        "guard_strict_required": True,
        "pins": {name: sha for name, (_, sha) in PINNED.items()},
        "output_bytes": OUTPUT_BYTES,
        "output_declared_bytes": OUTPUT_BYTES,
        "expected_bytes": EXPECTED_BYTES,
        "compare_range": "out[0:140]==expected and out[140:4096]==zero",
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
        for src, dst in (
            (PLAN_NAME, "frozen_plan.xkg"),
            (EXPECTED_NAME, "frozen_expected.bin"),
            ("meta.json", "frozen_meta.json"),
        ):
            shutil.copyfile(os.path.join(art_dir, src),
                            os.path.join(evidence_dir, dst))
        stage = "health_before"
        health_before = device_health()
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
        rc, out = adb("shell", "mkdir -p " + shlex.quote(remote_dir))
        if rc != 0:
            raise RuntimeError("mkdir failed rc=%d: %s" % (rc, out.strip()))
        stage = "push"
        script_local = os.path.join(evidence_dir, "run_gather_k64.sh")
        with open(script_local, "w") as fh:
            fh.write(_run_script(remote_dir))
        chk = subprocess.run(["sh", "-n", script_local],
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                             text=True, timeout=10)
        if chk.returncode != 0:
            raise RuntimeError("sh -n failed: " + chk.stdout.strip())
        pushes = [(name, os.path.join(art_dir, name)) for name in ELF_NAMES]
        pushes.append((PLAN_NAME, os.path.join(art_dir, PLAN_NAME)))
        for _, fname in INPUTS:
            pushes.append((fname, os.path.join(art_dir, fname)))
        pushes.append(("run_gather_k64.sh", script_local))
        for remote_name, local in pushes:
            rc, out = adb("push", local, remote_dir + "/" + remote_name,
                          timeout=60)
            if rc != 0:
                raise RuntimeError("push %s failed rc=%d: %s"
                                   % (remote_name, rc, out.strip()))
        stage = "runner"
        t0 = time.time()
        result["attempts"] = 1
        adb_rc, runner_out = adb(
            "shell", 'su -c "sh %s"' % (remote_dir + "/run_gather_k64.sh"),
            timeout=RUNNER_TIMEOUT_S + 20)
        elapsed = round(time.time() - t0, 3)
        with open(os.path.join(evidence_dir, "runner.txt"), "w") as fh:
            fh.write(runner_out)
        m = re.search(r"RUNNER_RC=(\d+)", runner_out)
        runner_rc = int(m.group(1)) if m else None
        runner_ok = (adb_rc == 0 and runner_rc == 0)
        result["runner"] = {
            "adb_rc": adb_rc, "rc": runner_rc, "elapsed_s": elapsed,
            "ok": runner_ok, "output": runner_out,
        }
        stage = "pull"
        pull_ok = False
        got = None
        if runner_ok:
            out_local = os.path.join(evidence_dir, OUT_FILE)
            prc, pout = adb("pull", remote_dir + "/" + OUT_FILE,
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
        expected = open(os.path.join(art_dir, EXPECTED_NAME), "rb").read()
        size_ok = len(got) == OUTPUT_BYTES if got is not None else False
        if got is not None:
            result["out_sha256"] = _sha256_bytes(got[:EXPECTED_BYTES])
            result["output_size_ok"] = size_ok
        match = got is not None and compare_output(got, expected)
        result["match"] = match
        stage = "health_after"
        health_after = device_health()
        result["health_after"] = health_after
        _write_json(os.path.join(evidence_dir, "health_after.json"),
                    health_after)
        transition = _check_transition(health_before, health_after)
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
                "output mismatch: got sha %s (%s B), want %s; compared "
                "out[0:140]==expected and out[140:4096]==zero "
                "(output_size_ok=%r)"
                % (result["out_sha256"], result["out_bytes"],
                   PINNED[EXPECTED_NAME][1], result["output_size_ok"]))
        else:
            result["ok"] = True
    except Exception as exc:  # noqa: BLE001
        if result["failed_at"] is None:
            result["failed_at"] = stage
            result["error"] = "%s: %s" % (stage, exc)
    finally:
        if cleanup_needed:
            try:
                crc, cout = adb(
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
                "case": CASE, "timestamp": ts,
                "failed_at": result["failed_at"],
                "error": result["error"],
                "pins": {n: s for n, (_, s) in PINNED.items()},
                "note": ("Gather K>64 window failed; no retry; triage "
                         "offline and obtain a separate lead window decision."),
            })
        _write_sha256sums(evidence_dir, art_dir)
    return result


def _print_guard_line(output: str) -> None:
    for line in output.splitlines():
        if GUARD_PASS_RE.search(line):
            print("GUARD:", line.strip())
            return


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description="P1 Gather K>64 frozen single-window device probe")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true",
                      help="host-only pin/plan/guard preflight (no adb)")
    mode.add_argument("--run", action="store_true",
                      help="run the single frozen case; requires --confirm-window")
    mode.add_argument("--generate-artifacts", metavar="DIR", default=None,
                      help="reproduce frozen artifacts into a fresh directory")
    ap.add_argument("--confirm-window", action="store_true",
                    help="explicit approval for exactly one device window")
    ap.add_argument("--timestamp", default=None,
                    help="device/evidence timestamp (YYYYMMDD_HHMMSS)")
    ap.add_argument("--evidence-parent", default=None,
                    help="override the evidence parent directory")
    a = ap.parse_args(argv)

    if a.generate_artifacts:
        try:
            generate_artifacts(a.generate_artifacts)
        except Exception as exc:  # noqa: BLE001
            print("GENERATE FAIL: %s" % exc, file=sys.stderr)
            return 1
        print("ARTIFACTS GENERATED:", a.generate_artifacts)
        return 0
    if not a.check and not a.run:
        ap.print_usage(sys.stderr)
        print("REFUSED: choose --check, --run or --generate-artifacts",
              file=sys.stderr)
        return 2
    if a.run and not a.confirm_window:
        print("REFUSED: --run requires --confirm-window", file=sys.stderr)
        return 2
    if a.timestamp is not None:
        try:
            validate_timestamp(a.timestamp)
        except ValueError as exc:
            print("REFUSED: %s" % exc, file=sys.stderr)
            return 2

    problems, guard_out = preflight_problems()
    if a.check:
        if problems:
            print("GATHER K>64 CHECK: FAIL")
            for p in problems:
                print(" -", p)
            if guard_out:
                print(guard_out[-1200:])
            return 1
        _print_guard_line(guard_out)
        print("GATHER K>64 CHECK: PASS (host-only, no device access; "
              "pins+plan+strict guard errors=0)")
        return 0
    if problems:
        print("REFUSED: preflight failed; no device access", file=sys.stderr)
        for p in problems:
            print(" -", p, file=sys.stderr)
        return 2
    try:
        result = run_once(timestamp=a.timestamp,
                          evidence_parent=a.evidence_parent,
                          guard_out=guard_out)
    except Exception as exc:  # noqa: BLE001
        print("REFUSED/ERROR: %s" % exc, file=sys.stderr)
        return 2
    if result["ok"]:
        print("SINGLE-WINDOW GATHER K>64: PASS remote=%s evidence=%s"
              % (result["remote_dir"], result["evidence_dir"]))
        return 0
    print("SINGLE-WINDOW GATHER K>64: FAIL at=%s error=%s evidence=%s"
          % (result["failed_at"], result["error"], result["evidence_dir"]))
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
