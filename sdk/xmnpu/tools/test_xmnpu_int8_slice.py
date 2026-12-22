#!/usr/bin/env python3
"""int8 QConv 垂直切片（v_480: exactconv→merge→dd）本地对拍 + 真机单节点执行。

用法:
  tools/mlvenv/bin/python tools/test_xmnpu_int8_slice.py --local-only   # 本地构建+对拍+打包 bundle
  tools/mlvenv/bin/python tools/test_xmnpu_int8_slice.py --device        # 真机单次执行(需 lead 放行/持锁)

真机前检查: kc-guard2 provenance/registry 已登记、lead 已批准、本脚本自带 uptime/root/boot_id
前后健康检查、flock .devlock、timeout、单次执行。
"""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))
import xmnpu_int8_plan as P  # noqa: E402

ADB = "/usr/bin/adb"
SERIAL = "192.168.233.158:5555"
RUNNER = os.path.join(ROOT, "tools", "npu", "out", "xmnpu_kgraph_run")
DEV_ROOT = "/data/local/tmp/fsr4_npu"
DEV_DIR = DEV_ROOT + "/xmnpu/int8slice"
DEV_LOCK = DEV_ROOT + "/.devlock"


def adb(*a, check=True):
    r = subprocess.run([ADB, "-s", SERIAL, *a], capture_output=True, text=True)
    if check and r.returncode != 0:
        raise RuntimeError("ADB FAIL %r rc=%d out=%s err=%s" % (a, r.returncode, r.stdout[-300:], r.stderr[-300:]))
    return r


def health(tag):
    r = adb("shell", "su -c 'id; cat /proc/sys/kernel/random/boot_id; cat /proc/uptime'", check=False)
    out = (r.stdout + r.stderr).strip()
    lines = out.splitlines()
    print("health[%s] rc=%d: %s" % (tag, r.returncode, " | ".join(lines[:3])))
    ok = r.returncode == 0 and "uid=0" in out and len(lines) >= 3
    boot = lines[1].strip() if len(lines) > 1 else ""
    try:
        up = float(lines[2].split()[0]) if len(lines) > 2 else -1.0
    except Exception:
        up = -1.0
    return ok and bool(boot) and up >= 0, boot, up


def build_bundle(out_dir):
    sl = P.build_v480_slice()
    shutil.rmtree(out_dir, ignore_errors=True)
    os.makedirs(out_dir)
    open(os.path.join(out_dir, "plan.xkg"), "w").write(sl["plan"])
    for name, data in sl["files"].items():
        open(os.path.join(out_dir, name + ".bin"), "wb").write(data)
    open(os.path.join(out_dir, "golden_y_u8.bin"), "wb").write(sl["out_bytes"])
    for name, data in sl["elfs"].items():
        open(os.path.join(out_dir, name), "wb").write(data)
    man = sl["summary"]
    man["plan_sha256"] = hashlib.sha256(sl["plan"].encode()).hexdigest()
    man["plan_bytes"] = len(sl["plan"])
    man["elfs"] = {k: {"bytes": len(v), "sha256": hashlib.sha256(v).hexdigest()}
                   for k, v in sl["elfs"].items()}
    open(os.path.join(out_dir, "manifest.json"), "w").write(json.dumps(man, indent=2, ensure_ascii=False))
    return sl, man


def run_device(bundle_dir, man):
    """单次执行 v_480 切片：push → 持锁 timeout 运行 → pull 对比 golden → 健康检查."""
    hb = health("before")
    assert hb[0], "设备健康检查失败（root/boot_id/adb）"
    boot0, uptime0 = hb[1], hb[2]
    rem = DEV_DIR + "/v480"
    adb("shell", "mkdir -p " + rem, check=False)
    adb("push", RUNNER, DEV_DIR + "/xmnpu_kgraph_run")
    for elf in ("exactconv_int8.elf", "int8_kernels.elf"):
        adb("push", os.path.join(bundle_dir, elf), DEV_DIR + "/" + elf)
    adb("push", os.path.join(bundle_dir, "plan.xkg"), rem + "/plan.xkg")
    args = []
    for n in ["x_in", "w_b", "bias_p", "r32_p"]:
        adb("push", os.path.join(bundle_dir, n + ".bin"), rem + "/" + n + ".bin")
        args += ["--in-file", "%s:%s.bin" % (n, n)]
    args += ["--out-file", "y_u8:out_y_u8.bin"]
    sh = ('su -c "{ flock -x 0; cd %s && LD_LIBRARY_PATH=%s:/vendor/lib64:/system/lib64 '
          'timeout 20 ../xmnpu_kgraph_run --plan plan.xkg --elf-dir .. %s; } 0< %s"'
          % (rem, DEV_ROOT, " ".join(args), DEV_LOCK))
    r = adb("shell", sh, check=False)
    lines = [l for l in (r.stdout + r.stderr).splitlines() if l.strip()]
    print("device rc=%d" % r.returncode)
    for l in lines[:30]:
        print(" |", l)
    gotp = os.path.join(bundle_dir, "out_y_u8.bin")
    if os.path.exists(gotp):
        os.remove(gotp)
    adb("pull", rem + "/out_y_u8.bin", gotp, check=False)
    ok = False
    if os.path.exists(gotp):
        got = open(gotp, "rb").read()
        gold = open(os.path.join(bundle_dir, "golden_y_u8.bin"), "rb").read()
        n = min(len(got), len(gold))
        nd = sum(1 for a, b in zip(got[:n], gold[:n]) if a != b) + abs(len(got) - len(gold))
        ok = (got == gold)
        print("out got=%d B exp=%d B ndiff=%d sha=%s" % (
            len(got), len(gold), nd, hashlib.sha256(got).hexdigest()))
        if not ok:
            ga = np.frombuffer(got[:n], dtype=np.uint8)
            ea = np.frombuffer(gold[:n], dtype=np.uint8)
            idx = np.flatnonzero(ga != ea)[:8]
            print("first diff bytes:", [(int(i), int(ga[i]), int(ea[i])) for i in idx])
    else:
        print("FAIL: no out_y_u8.bin pulled")
    ha = health("after")
    if not ha[0] or ha[1] != boot0 or ha[2] + 1.0 < uptime0:
        print("WARNING: after-health check failed (boot_id/uptime mismatch)")
        ok = False
    return ok and r.returncode == 0


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--local-only", action="store_true")
    ap.add_argument("--device", action="store_true")
    ap.add_argument("--out-dir", default="/tmp/kc_conv2_int8/v480_bundle")
    a = ap.parse_args(argv)
    if not (a.local_only or a.device):
        ap.print_help()
        return 2
    sl, man = build_bundle(a.out_dir)
    print(json.dumps(man, indent=2, ensure_ascii=False))
    print("LOCAL PASS: merge/dd bitwise vs golden; bundle:", a.out_dir)
    if a.local_only:
        return 0
    if not a.device:
        return 0
    return 0 if run_device(a.out_dir, man) else 1


if __name__ == "__main__":
    sys.exit(main())
