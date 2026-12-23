#!/usr/bin/env python3
"""P-L2a v3a single-run device probe (default --check is host-only).

Gates (task-102 / lead 20:16+):
  * --check (default) never touches adb: verifies ELF/plan/input sha256, structure,
    numpy simulation, plan==generator, guard strict for candidate and optional control.
  * --run is permanently REFUSED for v3a (device FAIL 21:50; frozen as DEVICE_FAILED).
  * Device dir /data/local/tmp/fsr4_npu/xmnpu/p2tmaloop_v3 is separate from v1/v2.
  * Runs under .devlock flock with `timeout 30`; health before/after (boot_id/root/uptime).
  * Candidate: 4096B output must equal input float32 + 1.0 bitwise and expected.bin.
  * By default the byte-identical stock unaryABSFloat control (512x8 f32, output
    must equal abs(input)) runs first, then the candidate; each has its own
    pre/post health check under the same lock window.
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
DEVICE = "192.168.233.158:5555"
DEV_ROOT = "/data/local/tmp/fsr4_npu"
DEV_DIR = DEV_ROOT + "/xmnpu/p2tmaloop_v3"
DEV_LOCK = DEV_ROOT + "/.devlock"
LIB_PATH = DEV_ROOT + ":/vendor/lib64:/system/lib64"
DEV_TIME_DIR = "/tmp/kc_asm_p2tmaloop_v3_device"
ART = os.path.join(ROOT, "artifacts/xmnpu/p2tmaloop_v3")

ELF_NAME = "probe_ProbeTmaLoopV3F32_7d922e373c.elf"
PLAN_NAME = "pl2a_tmaloop_v3.xkg"
ELF = os.path.join(ART, ELF_NAME)
PLAN = os.path.join(ART, PLAN_NAME)
INP = os.path.join(ART, "pl2a_tmaloop_v3.input.bin")
EXP = os.path.join(ART, "pl2a_tmaloop_v3.expected.bin")
ELF_SHA256 = "7d922e373c318bdf05399d9911188f26605c76cfd63dd5acd846740b8e7b14ff"
PLAN_SHA256 = "1355c70ce0bf8815dab7cd6f1e6f3d9bfa72efc6c5fd87bd933a1a1b0ba4f3ad"
INP_SHA256 = "e4a2e576b991b39dcfc242532f3ce487920daf9e0bf4d7559d8b111ca9932615"
EXP_SHA256 = "26df46c0075df645cd5d6c566b8901072e2b95dbe632f57b9c54e4d8c277eff0"

CTL_ELF_NAME = "control_unaryABSFloat.elf"
CTL_PLAN_NAME = "pl2a_control_unary.xkg"
CTL_ELF = os.path.join(ART, CTL_ELF_NAME)
CTL_PLAN = os.path.join(ART, CTL_PLAN_NAME)
CTL_INP = os.path.join(ART, "pl2a_unary.input.bin")
CTL_EXP = os.path.join(ART, "pl2a_unary.expected.bin")
CTL_ELF_SHA256 = "9c2db8678723ce56385a8a8cdefd8475262022b8f275e7bc0b32291dfdec549a"
CTL_PLAN_SHA256 = "701174712cf14a4d2d3b364f2e801d51677a47e1b505722403c2c63db2806fab"
CTL_INP_SHA256 = "70309863d23ff168c82a454edfee68a1f73ecc531c30c84b5f82bc242bda7e36"
CTL_EXP_SHA256 = "3096eda7b0ea58d1f23e9f0e5feea1426145ec151152a4eb6eef965ce84a2fa6"
EVIDENCE_DIR = os.path.join(ART, "evidence")

COUNT = 2
WIDTH = 512
TIMEOUT_S = 30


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


def local_preflight(with_control=True):
    import numpy as np
    import xmnpu_p2_tmaloop_v3 as V3
    problems = []
    elf_b = _sha_check(problems, "candidate ELF", ELF, ELF_SHA256)
    plan_b = _sha_check(problems, "candidate plan", PLAN, PLAN_SHA256)
    inp_b = _sha_check(problems, "candidate input", INP, INP_SHA256)
    exp_b = _sha_check(problems, "candidate expected", EXP, EXP_SHA256)
    if problems:
        return problems
    if plan_b.decode() != V3.gen_plan(ELF_NAME, COUNT):
        problems.append("candidate plan text != generator gen_plan")
    if len(inp_b) != 4096 or len(exp_b) != 4096:
        problems.append("candidate input/expected must be 4096B")
    m = V3.E.MidaElf.parse(elf_b)
    if len(m.kernels) != 1 or m.kernels[0].name != V3.KERNEL_NAME:
        problems.append("candidate ELF kernel table mismatch")
    else:
        words = list(struct.unpack("<%dQ" % (len(m.kernels[0].text) // 8),
                                   m.kernels[0].text))
        issues = V3.check_words(words)
        if issues:
            problems.append("structure: " + "; ".join(issues))
        if len(words) != 96 or len(elf_b) != 2568:
            problems.append("candidate word/size mismatch")
    x = np.frombuffer(inp_b, dtype="<f4").reshape(COUNT, WIDTH)
    want = np.asarray(V3.simulate(x, COUNT), dtype="<f4").tobytes()
    if want != (x + np.float32(1.0)).astype("<f4").tobytes():
        problems.append("simulate != input+1.0")
    if want != exp_b:
        problems.append("simulate != expected.bin")
    ok, out = _guard_strict(PLAN)
    # After the 2026-12-22 21:50 failure kc-guard2 froze candidate ELF/plan as
    # DEVICE_FAILED: strict guard MUST reject this retired artifact and this
    # script must never run it on the device again.
    if ok:
        problems.append("FROZEN v3a plan unexpectedly passed strict guard; refusing")
    elif "DEVICE_FAILED" not in out and "ELF_DEVICE_FAIL_RECORDED" not in out:
        # --summary hides details; verify the freeze explicitly with full report.
        rc2, out2 = _run([sys.executable, os.path.join(HERE, "xmnpu_guard.py"),
                          "plan", "--elf-root", ART, PLAN], timeout=180)
        if rc2 == 0 or ("ELF_DEVICE_FAIL_RECORDED" not in out2 and
                       "DEVICE_FAILED" not in out2):
            problems.append("guard strict candidate plan is not a recorded freeze: " + out)
    # Control is always checked locally so it is usable in the same window.
    celf = _sha_check(problems, "control ELF", CTL_ELF, CTL_ELF_SHA256)
    cplan = _sha_check(problems, "control plan", CTL_PLAN, CTL_PLAN_SHA256)
    cinp = _sha_check(problems, "control input", CTL_INP, CTL_INP_SHA256)
    cexp = _sha_check(problems, "control expected", CTL_EXP, CTL_EXP_SHA256)
    if celf is not None:
        with open(os.path.join(ROOT, "artifacts/mac-analysis/kernels/elf56_unaryABSFloat.elf"), "rb") as fh:
            if celf != fh.read():
                problems.append("control ELF is not byte-identical to stock unaryABSFloat")
    if cplan is not None and cplan.decode() != V3.gen_control_plan(CTL_ELF_NAME):
        problems.append("control plan text != generator gen_control_plan")
    if cinp is not None and cexp is not None:
        ci = np.frombuffer(cinp, dtype="<f4").reshape(8, WIDTH)
        ce = np.frombuffer(cexp, dtype="<f4").reshape(8, WIDTH)
        if not np.array_equal(ce, np.abs(ci)):
            problems.append("control expected != abs(input)")
    okc, outc = _guard_strict(CTL_PLAN)
    if not okc:
        problems.append("guard strict control plan FAIL: " + outc)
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
        raise RuntimeError("%s: uptime not monotonic (%r -> %r)" % (label, h0.get("uptime"), h1.get("uptime")))
    if "uid=0" not in h1.get("id", ""):
        raise RuntimeError("%s: root lost after run" % label)


def _push_and_run(tag, elf_local, elf_name, plan_name, inp_local, inp_name,
                  out_name, exp_bytes, timeout_s, out_dir, evidence_dir,
                  in_buf="a", out_buf="c"):
    pushes = ((elf_local, elf_name), (os.path.join(ART, plan_name), plan_name),
              (inp_local, inp_name))
    for src, name in pushes:
        rc, out = adb("push", src, DEV_DIR + "/" + name, timeout=60)
        if rc != 0:
            raise RuntimeError("push %s failed: %s" % (name, out.strip()))
    run_sh = (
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
    ) % (shlex.quote(DEV_LOCK), shlex.quote(DEV_DIR), shlex.quote(LIB_PATH),
         timeout_s, shlex.quote(plan_name), shlex.quote(in_buf),
         shlex.quote(inp_name), shlex.quote(out_buf), shlex.quote(out_name))
    sh_local = os.path.join(out_dir, "run_%s.sh" % tag)
    with open(sh_local, "w") as fh:
        fh.write(run_sh)
    rc_chk = subprocess.run(["sh", "-n", sh_local], stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True, timeout=10)
    if rc_chk.returncode != 0:
        raise RuntimeError("sh -n failed: " + rc_chk.stdout.strip())
    rc, out = adb("push", sh_local, DEV_DIR + "/run_%s.sh" % tag, timeout=60)
    if rc != 0:
        raise RuntimeError("push run script failed: " + out.strip())
    t0 = time.time()
    rc, out = adb("shell", 'su -c "sh %s"' % (DEV_DIR + "/run_%s.sh" % tag),
                  timeout=timeout_s + 15)
    elapsed = round(time.time() - t0, 3)
    if rc != 0 or "RUNNER_RC=0" not in out:
        raise RuntimeError("runner failed rc=%d out=%s" % (rc, out.strip()))
    out_local = os.path.join(out_dir, "%s.bin" % tag)
    if os.path.exists(out_local):
        os.remove(out_local)
    rc, outp = adb("pull", DEV_DIR + "/" + out_name, out_local, timeout=60)
    if rc != 0 or not os.path.exists(out_local):
        raise RuntimeError("pull %s failed: %s" % (out_name, outp.strip()))
    got = open(out_local, "rb").read()
    if got != exp_bytes:
        raise RuntimeError("%s output != expected (%d bytes, got sha %s want %s)"
                           % (tag, len(got), _sha256_bytes(got), _sha256_bytes(exp_bytes)))
    # Archive evidence locally (never modify repo until a real run).
    os.makedirs(evidence_dir, exist_ok=True)
    with open(os.path.join(evidence_dir, "%s_out.bin" % tag), "wb") as fh:
        fh.write(got)
    with open(os.path.join(evidence_dir, "%s_run.sh" % tag), "w") as fh:
        fh.write(run_sh)
    with open(os.path.join(evidence_dir, "%s_runner.txt" % tag), "w") as fh:
        fh.write(out)
    return {"rc": rc, "elapsed_s": elapsed, "out_sha256": _sha256_bytes(got),
            "out_bytes": len(got), "runner_out": out.strip()}


def run_once(out_dir=DEV_TIME_DIR, with_control=True, evidence_dir=EVIDENCE_DIR):
    problems = local_preflight(with_control=with_control)
    if problems:
        raise RuntimeError("local preflight failed: " + "; ".join(problems))
    os.makedirs(out_dir, exist_ok=True)
    result = {"ok": False, "started": time.strftime("%Y-%m-%d %H:%M:%S"),
              "with_control": with_control, "steps": []}
    log = []
    try:
        rc, out = adb("shell", "mkdir -p " + shlex.quote(DEV_DIR))
        if rc != 0:
            raise RuntimeError("mkdir failed: " + out.strip())
        # Each run has its own pre/post health check; control first if enabled.
        h_init = device_health()
        result["health_initial"] = h_init
        result["health_before"] = h_init
        result["expected_boot_id"] = "26dedf3e-08ea-45fa-84f7-a615a0c1101a"
        if h_init["boot_id"] != result["expected_boot_id"]:
            raise RuntimeError("boot_id %r != expected window boot_id" % h_init["boot_id"])
        if with_control:
            hb = device_health()
            u = _push_and_run("ctrl", CTL_ELF, CTL_ELF_NAME, CTL_PLAN_NAME, CTL_INP,
                              "ua.bin", "uc.bin", open(CTL_EXP, "rb").read(),
                              TIMEOUT_S, out_dir, evidence_dir,
                              in_buf="ua", out_buf="uc")
            ha = device_health()
            _check_transition(hb, ha, "control")
            result["steps"].append({"name": "control_unaryABSFloat",
                                    "health_before": hb, "health_after": ha, **u})
            result["health_after_control"] = ha
            log.append("control: " + json.dumps(u))
        hb = device_health()
        c = _push_and_run("cand", ELF, ELF_NAME, PLAN_NAME, INP, "a.bin", "c.bin",
                          open(EXP, "rb").read(), TIMEOUT_S, out_dir, evidence_dir,
                          in_buf="a", out_buf="c")
        ha = device_health()
        _check_transition(hb, ha, "candidate")
        result["steps"].append({"name": "candidate",
                                "health_before": hb, "health_after": ha, **c})
        result["health_after"] = ha
        log.append("candidate: " + json.dumps(c))
        result["ok"] = True
    except Exception as e:
        result["error"] = str(e)
        log.append("ERROR: " + str(e))
    finally:
        result["log"] = "\n".join(log)
        os.makedirs(evidence_dir, exist_ok=True)
        with open(os.path.join(out_dir, "result.json"), "w") as fh:
            json.dump(result, fh, ensure_ascii=False, indent=2)
        with open(os.path.join(evidence_dir, "result.json"), "w") as fh:
            json.dump(result, fh, ensure_ascii=False, indent=2)
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="host-only preflight (default)")
    ap.add_argument("--run", action="store_true", help="run once on device")
    ap.add_argument("--confirm-window", action="store_true",
                    help="confirm guard2 enrollment + lead single device window")
    ap.add_argument("--without-control", action="store_true",
                    help="skip stock unaryABSFloat control (default: control first, then candidate)")
    ap.add_argument("--out-dir", default=DEV_TIME_DIR)
    a = ap.parse_args()
    with_control = not a.without_control
    problems = local_preflight(with_control=with_control)
    if problems:
        print("LOCAL PREFLIGHT FAIL:")
        for x in problems:
            print(" -", x)
        return 1
    print("LOCAL PREFLIGHT PASS (sha/structure/sim/plan/guard strict%s)"
          % (", control included" if with_control else ""))
    if not a.run:
        print("dry-run only; pass --run --confirm-window after guard enrollment + lead window")
        return 0
    if not a.confirm_window:
        print("REFUSED: --run requires --confirm-window", file=sys.stderr)
        return 3
    print("REFUSED: v3a candidate FAILED on device 2026-12-22 21:50 (rc=8, "
          "StreamSync=14) and is frozen by kc-guard2 as DEVICE_FAILED; "
          "this retired probe must not run again (see notes/xmnpu-p2-tmaloop-v3.md §8).",
          file=sys.stderr)
    return 4
    print(json.dumps({k: v for k, v in res.items() if k != "log"},
                     ensure_ascii=False, indent=2))
    return 0 if res.get("ok") else 2


if __name__ == "__main__":
    sys.exit(main())
