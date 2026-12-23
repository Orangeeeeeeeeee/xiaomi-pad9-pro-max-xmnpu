#!/usr/bin/env python3
"""P-L2a v4 single-window device probe (default --check is host-only).

Run only after:
  * kc-guard2 has registered the exact v4 ELF/plan SHA-256 pairs (task-115), and
  * lead has approved one device window for the listed variants.

Design (task-102):
  * Default `--check` never touches adb: verifies pinned SHA256, ELF structure,
    numpy simulation, plan==generator, and reports guard strict state.
  * `--run --confirm-window` re-checks everything with guard strict REQUIRED,
    then runs each selected variant once, in `--all` order
    cleanup2 -> static2 -> geom8 -> sync0, or in explicit `--variants` order.
  * Each probe acquires `/data/local/tmp/fsr4_npu/.devlock` with flock -x, runs
    under `timeout 30`, and has its own pre/post health check (adb boot_id,
    uptime monotonic, `su -c id` uid=0, expected boot_id).
  * Any non-zero rc, missing RUNNER_RC=0, output mismatch, or health anomaly
    aborts immediately, records evidence, keeps the device directory intact,
    and does NOT retry or continue to later variants.
  * Separate device directory: /data/local/tmp/fsr4_npu/xmnpu/p2tmaloop_v4.
  * `--with-control` optionally runs the byte-identical stock unaryABSFloat
    control first (requires the control files under p2tmaloop_v3 and strict
    guard pass); default off so a single-variant window stays minimal.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shlex
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
DEVICE = "192.168.233.158:5555"
DEV_ROOT = "/data/local/tmp/fsr4_npu"
DEV_DIR = DEV_ROOT + "/xmnpu/p2tmaloop_v4"
DEV_LOCK = DEV_ROOT + "/.devlock"
LIB_PATH = DEV_ROOT + ":/vendor/lib64:/system/lib64"
DEV_TIME_DIR = "/tmp/kc_asm_p2tmaloop_v4_device"
ART = os.path.join(ROOT, "artifacts/xmnpu/p2tmaloop_v4")
EVIDENCE_DIR = os.path.join(ART, "evidence")
ART_V3 = os.path.join(ROOT, "artifacts/xmnpu/p2tmaloop_v3")

EXPECTED_BOOT_ID = "26dedf3e-08ea-45fa-84f7-a615a0c1101a"
TIMEOUT_S = 30
ORDER = ("cleanup2", "static2", "geom8", "sync0")

# Pinned artifacts (emitted after the .bss=0x20000 dsmem fix).  Do not replace
# these with directory scans: a guard-registered SHA must match byte-for-byte.
VARIANTS = {
    "cleanup2": {
        "elf": "probe_ProbeTmaLoopV4Cleanup2F32_803393d35e.elf",
        "plan": "pl2a_v4_cleanup2.xkg",
        "input": "v4_cleanup2.input.bin",
        "expected": "v4_cleanup2.expected.bin",
        "elf_sha": "803393d35ed47bc13a19407ade21f16cba9b6c834a6fedb8c61510b7af41a690",
        "plan_sha": "4721dc01ff207d07d5cd23dc191a4cfe43edbf9cc886c44cc8ffa17b43475e02",
        "input_sha": "dc2a20e4de198bb5d95809747e271d2641d5fa52a2b453d729eb8516f1ddf730",
        "expected_sha": "a4618f45b3d4bd93b2f5dd0fdcaccc017772251e720b40996b22544db9e8ab8d",
        "count": 2,
        "kernel": "ProbeTmaLoopV4Cleanup2F32",
        "buf_bytes": 4096,
    },
    "static2": {
        "elf": "probe_ProbeTmaLoopV4Static2F32_9d6c2735c9.elf",
        "plan": "pl2a_v4_static2.xkg",
        "input": "v4_static2.input.bin",
        "expected": "v4_static2.expected.bin",
        "elf_sha": "9d6c2735c979c43077a1d4c67da744b5443178082ca058aaebadedd26436af98",
        "plan_sha": "cc44a9c6fba1e71b75c7cbc125d1c9e2a2b79a3942c9edfd86cdaa2bac5b7216",
        "input_sha": "dc2a20e4de198bb5d95809747e271d2641d5fa52a2b453d729eb8516f1ddf730",
        "expected_sha": "a4618f45b3d4bd93b2f5dd0fdcaccc017772251e720b40996b22544db9e8ab8d",
        "count": 2,
        "kernel": "ProbeTmaLoopV4Static2F32",
        "buf_bytes": 4096,
    },
    "geom8": {
        "elf": "probe_ProbeTmaLoopV4Geom8F32_ec965d819b.elf",
        "plan": "pl2a_v4_geom8.xkg",
        "input": "v4_geom8.input.bin",
        "expected": "v4_geom8.expected.bin",
        "elf_sha": "ec965d819b8d1204d61938bc3b2fd7cec3d4b003ee40f754510a42697acfa4b0",
        "plan_sha": "9a3ed92fdd8e2795be54a49a30863e22ee33079f300ed2c4952a5021eeea98a6",
        "input_sha": "927d0b929015dad769ea360c3e09b6ec0e1d1be35d5aa2559b3538c8b0474c3c",
        "expected_sha": "06d97fbc5c9698c9995feab6fb49f7679391a8285510e8a67efad92f5f44df2f",
        "count": 8,
        "kernel": "ProbeTmaLoopV4Geom8F32",
        "buf_bytes": 16384,
    },
    "sync0": {
        "elf": "probe_ProbeTmaLoopV4Sync0F32_db8853fb1e.elf",
        "plan": "pl2a_v4_sync0.xkg",
        "input": "v4_sync0.input.bin",
        "expected": "v4_sync0.expected.bin",
        "elf_sha": "db8853fb1e71a9dc4d385450c82b6fb7f0c152992f990cc116f5bd6722bbf0b7",
        "plan_sha": "37e6b5c42e249b46c7e8ebf80b055f407b421a0e691f6b21dfdf62de73086897",
        "input_sha": "dc2a20e4de198bb5d95809747e271d2641d5fa52a2b453d729eb8516f1ddf730",
        "expected_sha": "a4618f45b3d4bd93b2f5dd0fdcaccc017772251e720b40996b22544db9e8ab8d",
        "count": 2,
        "kernel": "ProbeTmaLoopV4Sync0F32",
        "buf_bytes": 4096,
    },
}

# Optional stock control, identical to the 2026-12-22 21:50 control that ran
# cleanly (rc=0, output sha 3096eda7...).  Requires p2tmaloop_v3 artifacts.
CTL = {
    "elf": os.path.join(ART_V3, "control_unaryABSFloat.elf"),
    "plan": os.path.join(ART_V3, "pl2a_control_unary.xkg"),
    "input": os.path.join(ART_V3, "pl2a_unary.input.bin"),
    "expected": os.path.join(ART_V3, "pl2a_unary.expected.bin"),
    "elf_sha": "9c2db8678723ce56385a8a8cdefd8475262022b8f275e7bc0b32291dfdec549a",
    "plan_sha": "701174712cf14a4d2d3b364f2e801d51677a47e1b505722403c2c63db2806fab",
    "input_sha": "70309863d23ff168c82a454edfee68a1f73ecc531c30c84b5f82bc242bda7e36",
    "expected_sha": "3096eda7b0ea58d1f23e9f0e5feea1426145ec151152a4eb6eef965ce84a2fa6",
}


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _run(cmd, timeout=30):
    try:
        p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                           text=True, timeout=timeout)
        return p.returncode, p.stdout
    except subprocess.TimeoutExpired as e:
        return 124, "TIMEOUT: %s\n%s" % (cmd, (e.stdout or ""))


def adb(*args, timeout=30):
    return _run(["adb", "-s", DEVICE] + list(args), timeout=timeout)


def _sha_check(problems, label, path, want):
    if not os.path.exists(path):
        problems.append("missing %s: %s" % (label, path))
        return None
    data = open(path, "rb").read()
    got = _sha256_bytes(data)
    if got != want:
        problems.append("%s sha256 mismatch: %s != %s" % (label, got, want))
    return data


def _guard_plan_strict(plan_path):
    guard = os.path.join(HERE, "xmnpu_guard.py")
    # Plan's ELF is resolved relative to its own directory (v4 probes in ART;
    # optional control lives in p2tmaloop_v3).
    rc, out = _run([sys.executable, guard, "plan", "--summary", "--elf-root",
                    os.path.dirname(os.path.abspath(plan_path)), plan_path],
                   timeout=180)
    return rc == 0 and "PASS" in out, out.strip()


def local_preflight(variants, with_control=False, require_guard_strict=False):
    """Return (problems, guard_report). Never touches adb."""
    import numpy as np
    import xmnpu_p2_tmaloop_v4 as V4
    problems = []
    guard_report = {}
    for v in variants:
        spec = VARIANTS[v]
        elf_path = os.path.join(ART, spec["elf"])
        plan_path = os.path.join(ART, spec["plan"])
        in_path = os.path.join(ART, spec["input"])
        exp_path = os.path.join(ART, spec["expected"])
        eb = _sha_check(problems, v + " ELF", elf_path, spec["elf_sha"])
        pb = _sha_check(problems, v + " plan", plan_path, spec["plan_sha"])
        ib = _sha_check(problems, v + " input", in_path, spec["input_sha"])
        xb = _sha_check(problems, v + " expected", exp_path, spec["expected_sha"])
        if pb is not None:
            # plan must be exactly the generator output for this pinned ELF name
            if pb.decode() != V4.gen_plan(v, spec["elf"]):
                problems.append("%s plan text != V4.gen_plan" % v)
        if ib is not None and xb is not None:
            n = spec["buf_bytes"]
            if len(ib) != n or len(xb) != n:
                problems.append("%s input/expected size != %d" % (v, n))
            else:
                x = np.frombuffer(ib, dtype="<f4").reshape(spec["count"], 512)
                want = (x + np.float32(1.0)).astype("<f4").tobytes()
                if want != xb:
                    problems.append("%s expected != input+1.0 bitwise" % v)
        if eb is not None:
            m = V4.E.MidaElf.parse(eb)
            if len(m.kernels) != 1 or m.kernels[0].name != spec["kernel"]:
                problems.append("%s ELF kernel table mismatch" % v)
            else:
                words = list(__import__("struct").unpack(
                    "<%dQ" % (len(m.kernels[0].text) // 8), m.kernels[0].text))
                issues = V4.check_words(words, v)
                if issues:
                    problems.append("%s structure: %s" % (v, "; ".join(issues)))
                if len(words) != 96:
                    problems.append("%s words=%d != 96" % (v, len(words)))
                # dsmem fix regression check: .k_abi resource dsmem units == 128
                # and ELF PT_LOAD RW memsz == 0x20000.
                abi = m.kernels[0].abi
                if len(abi) < 4:
                    problems.append("%s k_abi too short" % v)
                else:
                    import struct
                    res = struct.unpack("<I", abi[:4])[0]
                    if ((res >> 17) & 0x7FF) != 128:
                        problems.append("%s k_abi dsmem units %d != 128"
                                        % (v, (res >> 17) & 0x7FF))
                rc, desc = _run(["readelf", "-lW", elf_path], timeout=20)
                if rc != 0 or "0x020000 RW" not in desc:
                    problems.append("%s ELF .bss memsz != 0x20000" % v)
        ok, out = _guard_plan_strict(plan_path)
        guard_report[v] = {"strict_ok": ok, "summary": out.splitlines()[-1] if out else ""}
        if require_guard_strict and not ok:
            problems.append("%s guard strict not PASS: %s" % (v, out))
    if with_control:
        c_elf = _sha_check(problems, "control ELF", CTL["elf"], CTL["elf_sha"])
        c_plan = _sha_check(problems, "control plan", CTL["plan"], CTL["plan_sha"])
        c_in = _sha_check(problems, "control input", CTL["input"], CTL["input_sha"])
        c_exp = _sha_check(problems, "control expected", CTL["expected"], CTL["expected_sha"])
        try:
            with open(os.path.join(ROOT, "artifacts/mac-analysis/kernels/elf56_unaryABSFloat.elf"), "rb") as fh:
                stock = fh.read()
            if c_elf is not None and c_elf != stock:
                problems.append("control ELF != stock unaryABSFloat")
        except OSError as e:
            problems.append("missing stock unaryABSFloat: %s" % e)
        if c_in is not None and c_exp is not None:
            ci = np.frombuffer(c_in, dtype="<f4").reshape(8, 512)
            if np.abs(ci).astype("<f4").tobytes() != c_exp:
                problems.append("control expected != abs(input)")
        ok, out = _guard_plan_strict(CTL["plan"])
        guard_report["control"] = {"strict_ok": ok, "summary": out.splitlines()[-1] if out else ""}
        if require_guard_strict and not ok:
            problems.append("control guard strict not PASS: %s" % out)
    return problems, guard_report


def device_health():
    rc, devs = adb("devices")
    if rc != 0 or DEVICE not in devs:
        raise RuntimeError("device not available:\n" + devs)
    rc1, boot = adb("shell", "cat /proc/sys/kernel/random/boot_id")
    rc2, up = adb("shell", "cat /proc/uptime")
    rc3, root = adb("shell", "su -c id")
    if rc1 != 0 or rc2 != 0 or rc3 != 0 or "uid=0" not in root or not boot.strip():
        raise RuntimeError("health failed: boot=%r uptime=%r root=%r" % (boot, up, root))
    b = boot.strip().splitlines()[-1]
    if b != EXPECTED_BOOT_ID:
        raise RuntimeError("boot_id %r != approved window boot_id %r" % (b, EXPECTED_BOOT_ID))
    return {"boot_id": b, "uptime": up.strip(), "id": root.strip()}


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


def _push_and_run(tag, elf_local, elf_name, plan_local, plan_name, inp_local,
                  in_name, out_name, exp_bytes, timeout_s, out_dir, evidence_dir,
                  in_buf, out_buf, remote_tag):
    pushes = ((elf_local, elf_name), (plan_local, plan_name), (inp_local, in_name))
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
         shlex.quote(in_name), shlex.quote(out_buf), shlex.quote(out_name))
    sh_local = os.path.join(out_dir, "run_%s.sh" % tag)
    with open(sh_local, "w") as fh:
        fh.write(run_sh)
    chk = subprocess.run(["sh", "-n", sh_local], stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, text=True, timeout=10)
    if chk.returncode != 0:
        raise RuntimeError("sh -n failed: " + chk.stdout.strip())
    rc, out = adb("push", sh_local, DEV_DIR + "/run_%s.sh" % remote_tag, timeout=60)
    if rc != 0:
        raise RuntimeError("push run script failed: " + out.strip())
    t0 = time.time()
    rc, out = adb("shell", 'su -c "sh %s"' % (DEV_DIR + "/run_%s.sh" % remote_tag),
                  timeout=timeout_s + 20)
    elapsed = round(time.time() - t0, 3)
    # Save runner transcript before interpreting rc, even on failure.
    os.makedirs(evidence_dir, exist_ok=True)
    with open(os.path.join(evidence_dir, "%s_runner.txt" % tag), "w") as fh:
        fh.write(out)
    with open(os.path.join(out_dir, "runner_%s.txt" % tag), "w") as fh:
        fh.write(out)
    if rc != 0 or "RUNNER_RC=0" not in out:
        raise RuntimeError("runner failed rc=%d out=%s" % (rc, out.strip()))
    out_local = os.path.join(out_dir, "%s.bin" % tag)
    if os.path.exists(out_local):
        os.remove(out_local)
    rc, outp = adb("pull", DEV_DIR + "/" + out_name, out_local, timeout=60)
    if rc != 0 or not os.path.exists(out_local):
        raise RuntimeError("pull %s failed: %s" % (out_name, outp.strip()))
    got = open(out_local, "rb").read()
    with open(os.path.join(evidence_dir, "%s_out.bin" % tag), "wb") as fh:
        fh.write(got)
    if got != exp_bytes:
        raise RuntimeError("%s output != expected (%d bytes, got sha %s, want %s)"
                           % (tag, len(got), _sha256_bytes(got), _sha256_bytes(exp_bytes)))
    with open(os.path.join(evidence_dir, "%s_run.sh" % tag), "w") as fh:
        fh.write(run_sh)
    return {"rc": rc, "elapsed_s": elapsed, "out_sha256": _sha256_bytes(got),
            "out_bytes": len(got), "runner_out": out.strip()}


def run_once(variants, out_dir=DEV_TIME_DIR, with_control=False,
             evidence_dir=EVIDENCE_DIR):
    problems, guard_report = local_preflight(variants, with_control=with_control,
                                             require_guard_strict=True)
    if problems:
        raise RuntimeError("preflight failed: " + "; ".join(problems))
    os.makedirs(out_dir, exist_ok=True)
    result = {"ok": False, "started": time.strftime("%Y-%m-%d %H:%M:%S"),
              "variants": list(variants), "with_control": bool(with_control),
              "guard_report": guard_report, "steps": [], "retry": False}
    log = []
    current = "init"
    try:
        rc, out = adb("shell", "mkdir -p " + shlex.quote(DEV_DIR))
        if rc != 0:
            raise RuntimeError("mkdir failed: " + out.strip())
        h = device_health()
        result["health_initial"] = h
        if with_control:
            current = "control_unaryABSFloat"
            hb = device_health()
            c = _push_and_run("control", CTL["elf"], "control_unaryABSFloat.elf",
                              CTL["plan"], "pl2a_control_unary.xkg",
                              CTL["input"], "ctrl_in.bin", "ctrl_out.bin",
                              open(CTL["expected"], "rb").read(), TIMEOUT_S,
                              out_dir, evidence_dir, "ua", "uc", "control")
            ha = device_health()
            _check_transition(hb, ha, current)
            result["steps"].append({"name": current, "health_before": hb,
                                    "health_after": ha, **c})
            log.append("control: " + json.dumps(c))
        for v in variants:
            current = v
            spec = VARIANTS[v]
            hb = device_health()
            slot = v
            in_name = slot + "_in.bin"
            out_name = slot + "_out.bin"
            r = _push_and_run(v, os.path.join(ART, spec["elf"]), spec["elf"],
                              os.path.join(ART, spec["plan"]), spec["plan"],
                              os.path.join(ART, spec["input"]), in_name, out_name,
                              open(os.path.join(ART, spec["expected"]), "rb").read(),
                              TIMEOUT_S, out_dir, evidence_dir, "a", "c", slot)
            ha = device_health()
            _check_transition(hb, ha, current)
            result["steps"].append({"name": current, "health_before": hb,
                                    "health_after": ha, **r})
            result["health_after"] = ha
            log.append("%s: %s" % (v, json.dumps(r)))
        result["ok"] = True
    except Exception as e:
        result["error"] = str(e)
        result["failed_at"] = current
        log.append("ERROR[%s]: %s" % (current, e))
    finally:
        result["log"] = "\n".join(log)
        result["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
        os.makedirs(evidence_dir, exist_ok=True)
        with open(os.path.join(out_dir, "result.json"), "w") as fh:
            json.dump(result, fh, ensure_ascii=False, indent=2)
        with open(os.path.join(evidence_dir, "result.json"), "w") as fh:
            json.dump(result, fh, ensure_ascii=False, indent=2)
    return result


def _parse_variants(arg, all_flag):
    if all_flag:
        if arg:
            raise ValueError("--all and --variants are mutually exclusive")
        return list(ORDER)
    if not arg:
        return ["cleanup2"]
    out = [x.strip() for x in arg.split(",") if x.strip()]
    bad = [x for x in out if x not in VARIANTS]
    if bad:
        raise ValueError("unknown variant(s): %s" % ", ".join(bad))
    if len(set(out)) != len(out):
        raise ValueError("duplicate variant in --variants")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="host-only preflight (default)")
    ap.add_argument("--run", action="store_true", help="run selected variants once on device")
    ap.add_argument("--confirm-window", action="store_true",
                    help="confirm kc-guard2 registration + lead-approved device window")
    ap.add_argument("--all", action="store_true",
                    help="run cleanup2,static2,geom8,sync0 in that order")
    ap.add_argument("--variants", default="",
                    help="comma-separated subset of cleanup2,static2,geom8,sync0 (default cleanup2)")
    ap.add_argument("--with-control", action="store_true",
                    help="also run the stock unaryABSFloat control first")
    ap.add_argument("--strict-check", action="store_true",
                    help="with --check, require guard strict PASS too")
    ap.add_argument("--out-dir", default=DEV_TIME_DIR)
    a = ap.parse_args()
    try:
        variants = _parse_variants(a.variants, a.all)
    except ValueError as e:
        print("ARG ERROR:", e, file=sys.stderr)
        return 4
    require_guard = a.strict_check or a.run
    problems, guard_report = local_preflight(variants, with_control=a.with_control,
                                             require_guard_strict=require_guard)
    for v, r in guard_report.items():
        print("GUARD STRICT %-8s %s | %s" % (v, "PASS" if r["strict_ok"] else "FAIL/PENDING",
                                             r["summary"]))
    if problems:
        print("LOCAL PREFLIGHT FAIL:")
        for x in problems:
            print(" -", x)
        return 1
    print("LOCAL PREFLIGHT PASS (sha/structure/sim/plan%s; variants=%s%s)"
          % (", guard strict" if require_guard else ", guard strict NOT required",
             ",".join(variants), ", control" if a.with_control else ""))
    if not a.run:
        pending = [v for v, r in guard_report.items() if not r["strict_ok"]]
        if pending:
            print("NOTE: guard strict pending/failing for %s; --check is host-only and "
                  "--run will refuse until guard registration passes." % ",".join(pending))
        print("dry-run only; use --run --confirm-window after guard2 registration + lead window")
        return 0
    if not a.confirm_window:
        print("REFUSED: --run requires --confirm-window", file=sys.stderr)
        return 3
    res = run_once(variants, out_dir=a.out_dir, with_control=a.with_control)
    print(json.dumps({k: v for k, v in res.items() if k not in ("log", "guard_report")},
                     ensure_ascii=False, indent=2))
    return 0 if res.get("ok") else 2


if __name__ == "__main__":
    sys.exit(main())
