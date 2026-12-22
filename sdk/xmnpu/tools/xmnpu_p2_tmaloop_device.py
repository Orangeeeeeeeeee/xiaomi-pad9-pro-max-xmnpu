#!/usr/bin/env python3
"""P-L2a tma_loop_v1 单次真机探针（默认只做本地预检，不触设备）。

安全门：
- 只有显式 `--run` 才会连接设备；默认 `--check` 仅跑本地结构/仿真/guard 预检。
- `--run` 前必须 `xmnpu_guard.py plan` strict PASS；
- 单次执行、设备 flock `.devlock`、timeout 15、前后 boot_id/uptime/root 检查；
- 任何异常（超时、非零退出、健康变化、boot_id 变化）立即停并保留日志，不自动重试。
"""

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
DEVICE = "192.168.233.158:5555"
DEV_ROOT = "/data/local/tmp/fsr4_npu"
DEV_DIR = DEV_ROOT + "/xmnpu/p2tmaloop"
DEV_LOCK = DEV_ROOT + "/.devlock"
LIB_PATH = DEV_ROOT + ":/vendor/lib64:/system/lib64"

ART = os.path.join(ROOT, "artifacts/xmnpu/p2tmaloop")
PLAN = os.path.join(ART, "pl2a_tmaloop.xkg")
ELF = os.path.join(ART, "probe_ProbeTmaLoopF32_3bc935fea2.elf")
INP = os.path.join(ART, "pl2a_tmaloop.input.bin")
EXP = os.path.join(ART, "pl2a_tmaloop.expected.bin")


def _run(cmd, timeout=30):
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                       text=True, timeout=timeout)
    return p.returncode, p.stdout


def adb(*args, timeout=30):
    return _run(["adb", "-s", DEVICE] + list(args), timeout=timeout)


def local_preflight():
    import xmnpu_p2_tmaloop as P
    problems = []
    for p in (PLAN, ELF, INP, EXP):
        if not os.path.exists(p):
            problems.append("missing " + p)
    if problems:
        return problems
    elf_bytes = open(ELF, "rb").read()
    sha = hashlib.sha256(elf_bytes).hexdigest()
    if sha != "3bc935fea2056d05cdfce92e67db812aa572fcf470f0c3276a093ed4b80500f6":
        problems.append("ELF sha256 changed: " + sha)
    m = P.E.MidaElf.parse(elf_bytes)
    k = m.kernels[0]
    words = [int.from_bytes(k.text[i:i + 8], "little")
             for i in range(0, len(k.text), 8)]
    iss = P.check_words(words)
    if iss:
        problems.append("check_words: " + "; ".join(iss))
    src = open(INP, "rb").read()
    exp = open(EXP, "rb").read()
    import numpy as np
    x = np.frombuffer(src, dtype=np.float32).reshape(2, P.DEFAULT_WIDTH)
    sim = np.asarray(P.simulate(x, count=2), dtype=np.float32).tobytes()
    if sim != exp:
        problems.append("numpy simulation != expected.bin")
    rc, out = _run([sys.executable, os.path.join(HERE, "xmnpu_guard.py"),
                    "plan", PLAN], timeout=120)
    if rc != 0:
        problems.append("guard strict preflight FAIL: " + out.strip())
    return problems


def device_health():
    rc, devs = adb("devices")
    if rc != 0 or DEVICE not in devs:
        raise RuntimeError("device not available:\n" + devs)
    rc, boot = adb("shell", "cat /proc/sys/kernel/random/boot_id")
    boot = boot.strip().splitlines()[-1] if boot.strip() else ""
    rc2, up = adb("shell", "cat /proc/uptime")
    up = up.strip()
    rc3, root = adb("shell", "su -c id")
    if rc != 0 or rc2 != 0 or rc3 != 0 or "uid=0" not in root:
        raise RuntimeError("health check failed: %r %r %r" % (boot, up, root))
    return {"boot_id": boot, "uptime": up, "id": root.strip()}


def run_once(out_dir="/tmp/kc_asm_p2tmaloop_device"):
    os.makedirs(out_dir, exist_ok=True)
    log = []
    result = {"ok": False, "started": time.strftime("%Y-%m-%d %H:%M:%S")}
    try:
        h0 = device_health()
        result["health_before"] = h0
        adb("shell", "mkdir -p " + shlex.quote(DEV_DIR))
        for src, name in ((ELF, os.path.basename(ELF)),
                          (PLAN, "pl2a_tmaloop.xkg"),
                          (INP, "a.bin")):
            rc, out = adb("push", src, DEV_DIR + "/" + name, timeout=60)
            log.append("push %s rc=%d %s" % (name, rc, out.strip()))
            if rc != 0:
                raise RuntimeError("push failed: " + name)
        # Write the lock+runner wrapper as a script on the device instead of
        # nesting su -c '{ ... } 0< ...' quoting (device sh rejected that with
        # "syntax error: unmatched '{'" before the runner was ever started).
        run_sh = (
            "#!/system/bin/sh\n"
            "exec 0< %s || exit 91\n"
            "flock -x 0 || exit 92\n"
            "cd %s || exit 93\n"
            "export LD_LIBRARY_PATH=%s\n"
            "timeout 15 ../xmnpu_kgraph_run --plan pl2a_tmaloop.xkg "
            "--elf-dir . --in-file a:a.bin --out-file c:c.bin\n"
            "rc=$?\n"
            "echo RUNNER_RC=$rc\n"
            "exit $rc\n"
        ) % (shlex.quote(DEV_LOCK), shlex.quote(DEV_DIR),
             shlex.quote(LIB_PATH))
        run_sh_local = os.path.join(out_dir, "run_p2tmaloop.sh")
        with open(run_sh_local, "w") as fh:
            fh.write(run_sh)
        rc_chk = subprocess.run(["sh", "-n", run_sh_local],
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, timeout=10)
        if rc_chk.returncode != 0:
            raise RuntimeError("local sh -n failed for run script: " +
                               rc_chk.stdout.strip())
        run_sh_dev = DEV_DIR + "/run_p2tmaloop.sh"
        rc, out = adb("push", run_sh_local, run_sh_dev, timeout=60)
        log.append("push run_p2tmaloop.sh rc=%d %s" % (rc, out.strip()))
        if rc != 0:
            raise RuntimeError("push run_p2tmaloop.sh failed")
        remote = 'su -c "sh %s"' % run_sh_dev
        result["remote_command"] = remote
        t0 = time.time()
        rc, out = adb("shell", remote, timeout=40)
        elapsed = time.time() - t0
        result["elapsed_s"] = round(elapsed, 3)
        result["rc"] = rc
        log.append(out)
        print(out)
        h1 = device_health()
        result["health_after"] = h1
        if rc != 0 or "RUNNER_RC=0" not in out:
            raise RuntimeError("runner failed rc=%d" % rc)
        if h0["boot_id"] != h1["boot_id"]:
            raise RuntimeError("boot_id changed!")
        out_local = os.path.join(out_dir, "c.bin")
        rc, outp = adb("pull", DEV_DIR + "/c.bin", out_local, timeout=60)
        if rc != 0 or not os.path.exists(out_local):
            raise RuntimeError("pull c.bin failed")
        got = open(out_local, "rb").read()
        exp = open(EXP, "rb").read()
        if got != exp:
            result["got_sha256"] = hashlib.sha256(got).hexdigest()
            result["exp_sha256"] = hashlib.sha256(exp).hexdigest()
            raise RuntimeError("output mismatch got=%d exp=%d" %
                               (len(got), len(exp)))
        result["output_sha256"] = hashlib.sha256(got).hexdigest()
        result["ok"] = True
    except Exception as e:
        result["error"] = str(e)
        log.append("ERROR: " + str(e))
    finally:
        result["log"] = "\n".join(log)
        with open(os.path.join(out_dir, "result.json"), "w") as fh:
            json.dump(result, fh, ensure_ascii=False, indent=2)
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true",
                    help="只做本地预检（默认，不触设备）")
    ap.add_argument("--run", action="store_true", help="执行单次真机探针")
    ap.add_argument("--out-dir", default="/tmp/kc_asm_p2tmaloop_device")
    a = ap.parse_args()
    problems = local_preflight()
    if problems:
        print("LOCAL PREFLIGHT FAIL:")
        for x in problems:
            print(" -", x)
        return 1
    print("LOCAL PREFLIGHT PASS (structure/sim/guard strict)")
    if not a.run:
        print("dry-run only; pass --run only after lead device window")
        return 0
    res = run_once(a.out_dir)
    print(json.dumps({k: v for k, v in res.items() if k != "log"},
                     ensure_ascii=False, indent=2))
    return 0 if res.get("ok") else 2


if __name__ == "__main__":
    sys.exit(main())
