#!/usr/bin/env python3
"""P-G1 gemm outer-product probe device runner (default --check is host-only).

Gates (task-103):
  * --check (default) never touches adb: verifies artifact SHA-256, structure,
    numpy simulation (count=1,2,3), plan==generator, guard strict and
    xmnpu_preflight --allow-waiver on the candidate artifacts.
  * --run requires --confirm-window (kc-guard2 new-SHA enrollment + lead single
    device window).
  * Device dir /data/local/tmp/fsr4_npu/xmnpu/p2gemm is separate from v3.
  * All runs happen under .devlock flock with `timeout 30`, health before/after
    each run (boot_id/uptime/root); counts 1 -> 2 -> 3 sequentially; stop at the
    first mismatch/timeout/health anomaly.
  * Candidate output (2048B f32) must equal expected_<count>.bin bitwise.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shlex
import struct
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import numpy as np  # noqa: E402
import xmnpu_p2_gemm_probe as G  # noqa: E402

DEVICE = "192.168.233.158:5555"
DEV_ROOT = "/data/local/tmp/fsr4_npu"
DEV_DIR = DEV_ROOT + "/xmnpu/p2gemm"
DEV_LOCK = DEV_ROOT + "/.devlock"
LIB_PATH = DEV_ROOT + ":/vendor/lib64:/system/lib64"
DEV_TIME_DIR = "/tmp/kc_elem_p2gemm_device"
ART = os.path.join(ROOT, "artifacts", "xmnpu", "p2gemm")
EVIDENCE_DIR = os.path.join(ART, "evidence")
TIMEOUT_S = 30
EXPECTED_BOOT_ID = "26dedf3e-08ea-45fa-84f7-a615a0c1101a"
COUNTS = (1, 2, 3)

ELF_NAME = "probe_ProbeGemmOuterF32_9b1b771b76.elf"
ELF_SHA256 = "9b1b771b765ea42900939fb2643bb5b137de45b1f75827343ae8946af7f35e66"
INPUT_NAME = "gemm_probe.input.bin"
INPUT_SHA256 = "ff2f8304bf966831b1330f5fa030d98edcae5bc7eb22aa183b6dd3f6a00d2a5d"
PLAN_NAMES = {k: "gemm_probe_count%d.xkg" % k for k in COUNTS}
PLAN_SHA256 = {
    1: "463ccf1e0cc8551f903a34517395b21604acb68c717266bd8bc5fd49af63957e",
    2: "7749646ab110916ba49db4c3dc8deb1a53119e464022c2dfb048bd1e26ca6bb0",
    3: "29fbb9aea52ea4c7ec17b4898907000740a6091f7821e5c20e116c3a2ea5f51a",
}
EXPECTED_NAMES = {k: "gemm_probe_count%d.expected.bin" % k for k in COUNTS}
EXPECTED_SHA256 = {
    1: "ecf96604bf3b26f17668581564f3b578be78744fd537601fbbdccd0bb96d1456",
    2: "65a308335c41f1347902bf27ec910d58cbf7a23aeacef66589f3a57dbf95a281",
    3: "4aee5fdee14c5c66a17f6d99f23f2d1d94615b81da438aad4386d100e36bd6e3",
}


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _run(cmd, timeout=30):
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                       text=True, timeout=timeout)
    return p.returncode, p.stdout


def adb(*args, timeout=30):
    return _run(["adb", "-s", DEVICE] + list(args), timeout=timeout)


def _sha_check(problems, label, path, want):
    if not os.path.exists(path):
        problems.append("missing %s: %s" % (label, path))
        return None
    data = open(path, "rb").read()
    got = _sha256_bytes(data)
    if got != want:
        problems.append("%s sha256 changed: %s != %s" % (label, got, want))
    return data


def _guard_strict(plan_path):
    guard = os.path.join(HERE, "xmnpu_guard.py")
    rc, out = _run([sys.executable, guard, "plan", "--summary", "--elf-root", ART,
                    plan_path], timeout=180)
    return rc == 0 and "PASS" in out, out.strip()


def _preflight_all():
    pre = os.path.join(HERE, "xmnpu_preflight.py")
    targets = [os.path.join(ART, ELF_NAME)]
    targets += [os.path.join(ART, PLAN_NAMES[k]) for k in COUNTS]
    rc, out = _run([sys.executable, pre, "--allow-waiver", "--summary"] + targets,
                   timeout=180)
    return rc == 0, out.strip()


def local_preflight():
    problems = []
    # generator + artifacts
    elf_b = _sha_check(problems, "candidate ELF", os.path.join(ART, ELF_NAME), ELF_SHA256)
    inp_b = _sha_check(problems, "candidate input", os.path.join(ART, INPUT_NAME), INPUT_SHA256)
    plan_b = {}
    exp_b = {}
    for k in COUNTS:
        plan_b[k] = _sha_check(problems, "plan count%d" % k,
                               os.path.join(ART, PLAN_NAMES[k]), PLAN_SHA256[k])
        exp_b[k] = _sha_check(problems, "expected count%d" % k,
                              os.path.join(ART, EXPECTED_NAMES[k]), EXPECTED_SHA256[k])
    if problems:
        return problems
    # fresh generator reproduce
    fresh_elf, fresh_meta = G.build_elf(write=False)
    if fresh_elf != elf_b:
        problems.append("artifact ELF != fresh generator build")
    if fresh_meta["sha256"] != ELF_SHA256:
        problems.append("generator ELF sha changed")
    if inp_b != G.make_input().astype("<f4").tobytes():
        problems.append("artifact input != generator make_input")
    if len(elf_b) != fresh_meta["elf_bytes"] or len(inp_b) != G.INPUT_BYTES:
        problems.append("ELF/input size mismatch")
    try:
        words = G.parse_and_check_elf(elf_b)
    except Exception as e:
        problems.append("ELF structure: %s" % e)
        words = []
    if words and len(words) != 96:
        problems.append("words %d != 96" % len(words))
    x = np.frombuffer(inp_b, dtype="<f4").reshape(G.ROWS_IN, G.WIDTH)
    for k in COUNTS:
        if plan_b[k].decode() != G.gen_plan(ELF_NAME, k):
            problems.append("plan count%d != generator gen_plan" % k)
        want = G.simulate(x, k).astype("<f4").tobytes()
        if want != exp_b[k]:
            problems.append("expected count%d != simulate" % k)
        if len(exp_b[k]) != G.OUTPUT_BYTES:
            problems.append("expected count%d size != %d" % (k, G.OUTPUT_BYTES))
        ok, out = _guard_strict(os.path.join(ART, PLAN_NAMES[k]))
        if not ok:
            problems.append("guard strict plan count%d FAIL: %s" % (k, out))
    if not problems:
        okp, outp = _preflight_all()
        if not okp:
            problems.append("preflight FAIL: " + outp)
    return problems


def device_health():
    rc, devs = adb("devices")
    if rc != 0 or DEVICE not in devs:
        raise RuntimeError("device not available:\n" + devs)
    rc, boot = adb("shell", "cat /proc/sys/kernel/random/boot_id")
    boot = boot.strip().splitlines()[-1] if boot.strip() else ""
    rc2, up = adb("shell", "cat /proc/uptime")
    rc3, root = adb("shell", "su -c id")
    if rc != 0 or rc2 != 0 or rc3 != 0 or "uid=0" not in root or not boot:
        raise RuntimeError("health failed: boot=%r uptime=%r root=%r" % (boot, up, root))
    return {"boot_id": boot, "uptime": up.strip(), "id": root.strip()}


def _uptime_seconds(s):
    try:
        return float(s.split()[0])
    except Exception:
        return None


def _check_transition(h0, h1, label):
    if h0["boot_id"] != h1["boot_id"]:
        raise RuntimeError("%s: boot_id changed! device rebooted" % label)
    u0 = _uptime_seconds(h0.get("uptime", ""))
    u1 = _uptime_seconds(h1.get("uptime", ""))
    if u0 is None or u1 is None or u1 < u0:
        raise RuntimeError("%s: uptime not monotonic (%r -> %r)"
                           % (label, h0.get("uptime"), h1.get("uptime")))
    if "uid=0" not in h1.get("id", ""):
        raise RuntimeError("%s: root lost after run" % label)


def _run_script(count, push_sh=False):
    return (
        "#!/system/bin/sh\n"
        "exec 0< %s || exit 91\n"
        "flock -x 0 || exit 92\n"
        "cd %s || exit 93\n"
        "export LD_LIBRARY_PATH=%s\n"
        "timeout %d ../xmnpu_kgraph_run --plan %s --elf-dir . "
        "--in-file inp:%s --out-file out:%s\n"
        "rc=$?\n"
        "echo RUNNER_RC=$rc\n"
        "exit $rc\n"
    ) % (shlex.quote(DEV_LOCK), shlex.quote(DEV_DIR), shlex.quote(LIB_PATH),
         TIMEOUT_S, shlex.quote(PLAN_NAMES[count]), shlex.quote(INPUT_NAME),
         shlex.quote("out_count%d.bin" % count))


def run_device(out_dir=DEV_TIME_DIR, evidence_dir=EVIDENCE_DIR):
    problems = local_preflight()
    if problems:
        raise RuntimeError("local preflight failed: " + "; ".join(problems))
    os.makedirs(out_dir, exist_ok=True)
    result = {"ok": False, "started": time.strftime("%Y-%m-%d %H:%M:%S"),
              "counts": list(COUNTS), "steps": []}
    log = []
    try:
        rc, out = adb("shell", "mkdir -p " + shlex.quote(DEV_DIR))
        if rc != 0:
            raise RuntimeError("mkdir failed: " + out.strip())
        h_init = device_health()
        result["health_initial"] = h_init
        if h_init["boot_id"] != EXPECTED_BOOT_ID:
            raise RuntimeError("boot_id %r != expected window boot_id %r"
                               % (h_init["boot_id"], EXPECTED_BOOT_ID))
        # push shared files + one script per count
        pushes = [(os.path.join(ART, ELF_NAME), ELF_NAME),
                  (os.path.join(ART, INPUT_NAME), INPUT_NAME)]
        for k in COUNTS:
            pushes.append((os.path.join(ART, PLAN_NAMES[k]), PLAN_NAMES[k]))
            sh_local = os.path.join(out_dir, "run_count%d.sh" % k)
            with open(sh_local, "w") as fh:
                fh.write(_run_script(k))
            rc_chk = subprocess.run(["sh", "-n", sh_local], stdout=subprocess.PIPE,
                                    stderr=subprocess.STDOUT, text=True, timeout=10)
            if rc_chk.returncode != 0:
                raise RuntimeError("sh -n failed: " + rc_chk.stdout.strip())
            pushes.append((sh_local, "run_count%d.sh" % k))
        for src, name in pushes:
            rc, out = adb("push", src, DEV_DIR + "/" + name, timeout=60)
            if rc != 0:
                raise RuntimeError("push %s failed: %s" % (name, out.strip()))
        for k in COUNTS:
            hb = device_health()
            t0 = time.time()
            rc, out = adb("shell", 'su -c "sh %s"' % (DEV_DIR + "/run_count%d.sh" % k),
                          timeout=TIMEOUT_S + 15)
            elapsed = round(time.time() - t0, 3)
            ha = device_health()
            _check_transition(hb, ha, "count%d" % k)
            step = {"count": k, "runner_rc": rc, "elapsed_s": elapsed,
                    "runner_out": out.strip(), "health_before": hb,
                    "health_after": ha}
            if rc != 0 or "RUNNER_RC=0" not in out:
                result["steps"].append(step)
                raise RuntimeError("count%d runner failed rc=%d out=%s"
                                   % (k, rc, out.strip()))
            got_local = os.path.join(out_dir, "out_count%d.bin" % k)
            if os.path.exists(got_local):
                os.remove(got_local)
            rc, outp = adb("pull", DEV_DIR + "/out_count%d.bin" % k, got_local,
                           timeout=60)
            if rc != 0 or not os.path.exists(got_local):
                result["steps"].append(step)
                raise RuntimeError("pull count%d failed: %s" % (k, outp.strip()))
            got = open(got_local, "rb").read()
            want = open(os.path.join(ART, EXPECTED_NAMES[k]), "rb").read()
            step["out_sha256"] = _sha256_bytes(got)
            step["out_bytes"] = len(got)
            step["expected_sha256"] = _sha256_bytes(want)
            step["match"] = got == want
            result["steps"].append(step)
            if got != want:
                raise RuntimeError("count%d output != expected (%d bytes, got sha %s want %s)"
                                   % (k, len(got), _sha256_bytes(got), _sha256_bytes(want)))
            # archive evidence
            os.makedirs(evidence_dir, exist_ok=True)
            with open(os.path.join(evidence_dir, "out_count%d.bin" % k), "wb") as fh:
                fh.write(got)
            with open(os.path.join(evidence_dir, "run_count%d.sh" % k), "w") as fh:
                fh.write(_run_script(k))
            with open(os.path.join(evidence_dir, "count%d_runner.txt" % k), "w") as fh:
                fh.write(out)
            log.append("count%d PASS %s" % (k, json.dumps(step)))
        result["health_after"] = device_health()
        result["ok"] = True
    except Exception as e:
        result["error"] = str(e)
        log.append("ERROR: " + str(e))
    finally:
        result["log"] = "\n".join(log)
        os.makedirs(evidence_dir, exist_ok=True)
        for d in (out_dir, evidence_dir):
            with open(os.path.join(d, "result.json"), "w") as fh:
                json.dump(result, fh, ensure_ascii=False, indent=2)
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="host-only preflight (default)")
    ap.add_argument("--dry-run", action="store_true", help="print device commands, no adb")
    ap.add_argument("--run", action="store_true", help="run counts 1..3 on device")
    ap.add_argument("--confirm-window", action="store_true",
                    help="confirm guard2 enrollment + lead single device window")
    ap.add_argument("--out-dir", default=DEV_TIME_DIR)
    a = ap.parse_args()
    if a.dry_run:
        print("DRY RUN (no adb):")
        print(" DEV_DIR =", DEV_DIR)
        print(" push:", [ELF_NAME, INPUT_NAME] + [PLAN_NAMES[k] for k in COUNTS]
              + ["run_count%d.sh" % k for k in COUNTS])
        for k in COUNTS:
            print(" --- count%d ---" % k)
            print(_run_script(k))
        return 0
    problems = local_preflight()
    if problems:
        print("LOCAL PREFLIGHT FAIL:")
        for x in problems:
            print(" -", x)
        return 1
    print("LOCAL PREFLIGHT PASS (sha/structure/sim/plan/guard strict/preflight)")
    if not a.run:
        print("dry-run only; pass --run --confirm-window after guard enrollment + lead window")
        return 0
    if not a.confirm_window:
        print("REFUSED: --run requires --confirm-window", file=sys.stderr)
        return 3
    res = run_device(a.out_dir)
    print(json.dumps({k: v for k, v in res.items() if k != "log"},
                     ensure_ascii=False, indent=2))
    return 0 if res.get("ok") else 2


if __name__ == "__main__":
    sys.exit(main())
