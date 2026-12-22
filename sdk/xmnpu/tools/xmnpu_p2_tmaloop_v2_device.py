#!/usr/bin/env python3
"""P-L2a v2a tma_loop_v2a 单次真机探针（默认 --check 只做本地预检，不触设备）。

安全门（task-93 / lead 13:57 方案 v2a）：
- 只有显式 `--run --confirm-window` 才会连接设备；`--check` 仅做本地结构/仿真/sha/guard strict 预检。
- `--run` 前本地必须：ELF sha256 / plan sha256 匹配新候选、check_words 通过、numpy 仿真 == expected、
  `xmnpu_guard.py plan ...` strict PASS；任何一项失败都在本机停止，不执行 adb。
- 设备目录与 v1 冻结探针目录分开：`/data/local/tmp/fsr4_npu/xmnpu/p2tmaloop_v2`；不改 v1 目录/产物。
- 单次执行：设备 `.devlock` flock 互斥、`timeout 30`；真机 runner 在 `su -c` 下经 wrapper 脚本运行。
- 前后健康检查：adb device、boot_id、uptime、`su -c id` (uid=0)；boot_id 变化/root 丢失/非零退出/超时/
  输出不等即失败停止，不自动重试、不继续其他设备操作。
- 输出验收：4096B output 必须逐字节 == 输入 4096B 每个 float32 加 1.0（并 == expected.bin）。
"""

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
DEVICE = "192.168.233.158:5555"
DEV_ROOT = "/data/local/tmp/fsr4_npu"
DEV_DIR = DEV_ROOT + "/xmnpu/p2tmaloop_v2"
DEV_LOCK = DEV_ROOT + "/.devlock"
LIB_PATH = DEV_ROOT + ":/vendor/lib64:/system/lib64"
DEV_TIME_DIR = "/tmp/kc_asm_p2tmaloop_v2_device"

ART = os.path.join(ROOT, "artifacts/xmnpu/p2tmaloop_v2")
ELF_NAME = "probe_ProbeTmaLoopV2F32_3c46ba0604.elf"
PLAN_NAME = "pl2a_tmaloop_v2.xkg"
ELF = os.path.join(ART, ELF_NAME)
PLAN = os.path.join(ART, PLAN_NAME)
INP = os.path.join(ART, "pl2a_tmaloop_v2.input.bin")
EXP = os.path.join(ART, "pl2a_tmaloop_v2.expected.bin")
ELF_SHA256 = "3c46ba060427d2ebeee44f8611b449e55668f7cd5e821c25a3aada52a25a49fb"
PLAN_SHA256 = "cbfbe116d4230036995bf8abe9a3e0860639563616c228e08fed5f31510887e6"
INP_SHA256 = "e4a2e576b991b39dcfc242532f3ce487920daf9e0bf4d7559d8b111ca9932615"
EXP_SHA256 = "26df46c0075df645cd5d6c566b8901072e2b95dbe632f57b9c54e4d8c277eff0"
COUNT = 2
WIDTH = 512
TIMEOUT_S = 30


def _sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def _run(cmd, timeout=30):
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                       text=True, timeout=timeout)
    return p.returncode, p.stdout


def adb(*args, timeout=30):
    return _run(["adb", "-s", DEVICE] + list(args), timeout=timeout)


def _expected_from_input(inp_bytes):
    import numpy as np
    x = np.frombuffer(inp_bytes, dtype="<f4")
    if x.size != COUNT * WIDTH:
        raise ValueError("input f32 count %d != %d" % (x.size, COUNT * WIDTH))
    y = (x + np.float32(1.0)).astype("<f4")
    return y.tobytes()


def local_preflight(require_guard=True):
    import numpy as np
    import xmnpu_p2_tmaloop_v2 as P
    import xmnpu_guard
    problems = []
    for label, p in (("ELF", ELF), ("plan", PLAN), ("input", INP), ("expected", EXP)):
        if not os.path.exists(p):
            problems.append("missing %s: %s" % (label, p))
    if problems:
        return problems
    elf_b = open(ELF, "rb").read()
    plan_b = open(PLAN, "rb").read()
    inp_b = open(INP, "rb").read()
    exp_b = open(EXP, "rb").read()
    if _sha256_bytes(elf_b) != ELF_SHA256:
        problems.append("ELF sha256 changed: " + _sha256_bytes(elf_b))
    if _sha256_bytes(plan_b) != PLAN_SHA256:
        problems.append("plan sha256 changed: " + _sha256_bytes(plan_b))
    # 独立于 guard：plan 必须逐字等于生成器当前输出（P3 box 高度=count）
    if plan_b.decode("utf-8", "replace") != P.gen_plan(ELF_NAME, COUNT):
        problems.append("plan text != generator gen_plan (P3 height/count drift)")
    if _sha256_bytes(inp_b) != INP_SHA256:
        problems.append("input sha256 changed: " + _sha256_bytes(inp_b))
    if _sha256_bytes(exp_b) != EXP_SHA256:
        problems.append("expected sha256 changed: " + _sha256_bytes(exp_b))
    if len(elf_b) != 2568:
        problems.append("ELF size %d != 2568" % len(elf_b))
    if len(inp_b) != 4096 or len(exp_b) != 4096:
        problems.append("input/expected size must be 4096")
    m = P.E.MidaElf.parse(elf_b)
    if len(m.kernels) != 1 or m.kernels[0].name != P.KERNEL_NAME:
        problems.append("unexpected kernel table")
    else:
        words = list(struct.unpack("<%dQ" % (len(m.kernels[0].text) // 8),
                                   m.kernels[0].text))
        iss = P.check_words(words)
        if iss:
            problems.append("check_words: " + "; ".join(iss))
        if len(words) != 96:
            problems.append("word count %d != 96" % len(words))
    # 仿真：count=2 的 out == in + 1（逐位 f32），并与 expected.bin 一致
    try:
        x = np.frombuffer(inp_b, dtype="<f4").reshape(COUNT, WIDTH)
        sim = np.asarray(P.simulate(x, COUNT), dtype="<f4").tobytes()
        if sim != _expected_from_input(inp_b):
            problems.append("numpy simulate != in + 1.0")
        if sim != exp_b:
            problems.append("numpy simulate != expected.bin")
    except Exception as e:
        problems.append("simulation error: %s" % e)
    # guard strict（给 kc-guard2 登记的新 sha；未登记前这里会失败，禁止 --run）
    guard_report = None
    try:
        guard_report = xmnpu_guard.check_plan(PLAN, strict=True)
    except Exception:
        # 兼容只提供 CLI 的 guard 版本
        rc, out = _run([sys.executable, os.path.join(HERE, "xmnpu_guard.py"),
                        "plan", PLAN], timeout=120)
        guard_report = {"rc": rc, "out": out.strip()}
    if require_guard:
        ok = False
        if isinstance(guard_report, dict):
            if "rc" in guard_report:
                ok = guard_report["rc"] == 0
            elif "ok" in guard_report:
                ok = bool(guard_report["ok"])
        if not ok:
            detail = ""
            if isinstance(guard_report, dict):
                if "out" in guard_report:
                    detail = guard_report["out"]
                else:
                    errs = []
                    if isinstance(guard_report.get("errors"), list):
                        errs = guard_report["errors"]
                    elif isinstance(guard_report.get("issues"), list):
                        errs = guard_report["issues"]
                    detail = json.dumps(errs, ensure_ascii=False)[:1200]
            problems.append("guard strict preflight FAIL: " + detail)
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
    if rc != 0 or rc2 != 0 or rc3 != 0 or "uid=0" not in root or not boot:
        raise RuntimeError("health check failed: boot=%r uptime=%r root=%r" %
                           (boot, up, root))
    return {"boot_id": boot, "uptime": up, "id": root.strip()}


def _uptime_seconds(s):
    try:
        return float(s.split()[0])
    except Exception:
        return None


def run_once(out_dir=DEV_TIME_DIR):
    # 最后一道门：guard strict 再次本地检查，失败不触设备
    problems = local_preflight(require_guard=True)
    if problems:
        raise RuntimeError("local preflight failed: " + "; ".join(problems))
    os.makedirs(out_dir, exist_ok=True)
    log = []
    result = {"ok": False, "started": time.strftime("%Y-%m-%d %H:%M:%S")}
    try:
        h0 = device_health()
        result["health_before"] = h0
        rc, out = adb("shell", "mkdir -p " + shlex.quote(DEV_DIR))
        log.append("mkdir rc=%d %s" % (rc, out.strip()))
        if rc != 0:
            raise RuntimeError("mkdir device dir failed")
        pushes = (
            (ELF, ELF_NAME),
            (PLAN, "pl2a_tmaloop_v2.xkg"),
            (INP, "a.bin"),
        )
        for src, name in pushes:
            rc, out = adb("push", src, DEV_DIR + "/" + name, timeout=60)
            log.append("push %s rc=%d %s" % (name, rc, out.strip()))
            if rc != 0:
                raise RuntimeError("push failed: " + name)
        # 设备端 wrapper：flock 持锁、timeout 30、只运行一次 runner
        run_sh = (
            "#!/system/bin/sh\n"
            "exec 0< %s || exit 91\n"
            "flock -x 0 || exit 92\n"
            "cd %s || exit 93\n"
            "export LD_LIBRARY_PATH=%s\n"
            "timeout %d ../xmnpu_kgraph_run --plan pl2a_tmaloop_v2.xkg "
            "--elf-dir . --in-file a:a.bin --out-file c:c.bin\n"
            "rc=$?\n"
            "echo RUNNER_RC=$rc\n"
            "exit $rc\n"
        ) % (shlex.quote(DEV_LOCK), shlex.quote(DEV_DIR),
             shlex.quote(LIB_PATH), TIMEOUT_S)
        run_sh_local = os.path.join(out_dir, "run_p2tmaloop_v2.sh")
        with open(run_sh_local, "w") as fh:
            fh.write(run_sh)
        rc_chk = subprocess.run(["sh", "-n", run_sh_local],
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, timeout=10)
        if rc_chk.returncode != 0:
            raise RuntimeError("local sh -n failed for run script: " +
                               rc_chk.stdout.strip())
        run_sh_dev = DEV_DIR + "/run_p2tmaloop_v2.sh"
        rc, out = adb("push", run_sh_local, run_sh_dev, timeout=60)
        log.append("push run_p2tmaloop_v2.sh rc=%d %s" % (rc, out.strip()))
        if rc != 0:
            raise RuntimeError("push run_p2tmaloop_v2.sh failed")
        remote = 'su -c "sh %s"' % run_sh_dev
        result["remote_command"] = remote
        t0 = time.time()
        rc, out = adb("shell", remote, timeout=TIMEOUT_S + 15)
        elapsed = time.time() - t0
        result["elapsed_s"] = round(elapsed, 3)
        result["rc"] = rc
        log.append(out)
        print(out)
        h1 = device_health()
        result["health_after"] = h1
        if h0["boot_id"] != h1["boot_id"]:
            raise RuntimeError("boot_id changed! device rebooted")
        u0 = _uptime_seconds(h0.get("uptime", ""))
        u1 = _uptime_seconds(h1.get("uptime", ""))
        if u0 is not None and u1 is not None and u1 < u0:
            raise RuntimeError("device uptime went backwards")
        if rc != 0 or "RUNNER_RC=0" not in out:
            raise RuntimeError("runner failed rc=%d" % rc)
        out_local = os.path.join(out_dir, "c.bin")
        if os.path.exists(out_local):
            os.remove(out_local)
        rc, outp = adb("pull", DEV_DIR + "/c.bin", out_local, timeout=60)
        if rc != 0 or not os.path.exists(out_local):
            raise RuntimeError("pull c.bin failed")
        got = open(out_local, "rb").read()
        inp = open(INP, "rb").read()
        exp = open(EXP, "rb").read()
        want = _expected_from_input(inp)
        if len(got) != 4096:
            raise RuntimeError("output size %d != 4096" % len(got))
        result["got_sha256"] = _sha256_bytes(got)
        result["expected_sha256"] = _sha256_bytes(exp)
        if got != want:
            raise RuntimeError("output != input+1.0 (4096B bitwise compare failed)")
        if got != exp:
            raise RuntimeError("output != expected.bin")
        # 具体证据：打印首/末几个元素比较值（float32）
        import numpy as np
        g = np.frombuffer(got, dtype="<f4")
        x = np.frombuffer(inp, dtype="<f4")
        result["sample"] = {
            "in_first": [float(v) for v in x[:3]],
            "out_first": [float(v) for v in g[:3]],
            "in_last": [float(v) for v in x[-2:]],
            "out_last": [float(v) for v in g[-2:]],
        }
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
    ap.add_argument("--check", action="store_true", help="只做本地预检（默认，不触设备）")
    ap.add_argument("--run", action="store_true", help="执行单次真机探针")
    ap.add_argument("--confirm-window", action="store_true",
                    help="确认 lead 已放行单次真机窗口且 kc-guard2 已登记（--run 必需）")
    ap.add_argument("--out-dir", default=DEV_TIME_DIR)
    a = ap.parse_args()
    problems = local_preflight(require_guard=True)
    if problems:
        print("LOCAL PREFLIGHT FAIL:")
        for x in problems:
            print(" -", x)
        return 1
    print("LOCAL PREFLIGHT PASS (elf/plan/input sha, structure, sim, guard strict)")
    if not a.run:
        print("dry-run only; pass --run --confirm-window only after guard registration + lead device window")
        return 0
    if not a.confirm_window:
        print("REFUSED: --run requires --confirm-window (guard registration + lead window confirmation)",
              file=sys.stderr)
        return 3
    res = run_once(a.out_dir)
    print(json.dumps({k: v for k, v in res.items() if k != "log"},
                     ensure_ascii=False, indent=2))
    return 0 if res.get("ok") else 2


if __name__ == "__main__":
    sys.exit(main())
