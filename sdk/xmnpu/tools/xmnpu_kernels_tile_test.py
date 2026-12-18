#!/usr/bin/env python3
"""真机自测：tools/xmnpu_kernels_tile.py 生成的自建 tile 内核（f32/f16/u8 × add/sub/mul/min/max/copy）.

用法:
    python3 tools/xmnpu_kernels_tile_test.py --serial 192.168.233.158:5555
    python3 tools/xmnpu_kernels_tile_test.py --serial ... --bench      # 加测 iters=20 时间
    python3 tools/xmnpu_kernels_tile_test.py --serial ... --only f16   # 只跑某 dtype
    python3 tools/xmnpu_kernels_tile_test.py --no-device               # 仅生成 ELF/数据

严格持锁：每次执行都在设备端 `flock -x 0 ... 0< $DEVICE_LOCK` 内，内核 timeout 12。
失败/非法指令会以 StreamSync=14 在 ~3-4s 返回（不重启设备）；脚本遇到 !=0 记录为 FAIL 继续。
"""
from __future__ import annotations

import argparse
import json
import os
import shlex
import struct
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import xmnpu_kernels_tile as KT  # noqa: E402

DEVICE = "192.168.233.158:5555"
REMOTE = "/data/local/tmp/fsr4_npu/tile"
RUNNER = "/data/local/tmp/fsr4_npu/xmnpu/xmnpu_elf_run"
LD = "/data/local/tmp/fsr4_npu:/vendor/lib64:/system/lib64"
LOCK = "/data/local/tmp/fsr4_npu/.devlock"
ELFS = os.path.join(REPO, "artifacts", "xmnpu", "tile", "elfs")
RES = os.path.join(REPO, "artifacts", "xmnpu", "tile", "results")

N = 512  # 每 tile 元素数


def adb(serial, args, timeout=90, input_data=None):
    return subprocess.run(["adb", "-s", serial] + args, capture_output=True,
                          timeout=timeout, input=input_data)


def adb_push(serial, local, remote):
    r = adb(serial, ["push", local, remote], timeout=60)
    if r.returncode != 0:
        raise RuntimeError("adb push failed: " + r.stderr.decode(errors="replace"))


def adb_pull_cat(serial, remote, local, timeout=60):
    """用 su cat 读取设备 out 文件（out 文件在 /data 下）。"""
    r = adb(serial, ["exec-out", "su", "-c", "cat " + shlex.quote(remote)], timeout=timeout)
    if r.returncode != 0 or not r.stdout:
        raise RuntimeError("pull failed: " + r.stderr.decode(errors="replace")[:200])
    with open(local, "wb") as f:
        f.write(r.stdout)
    return local


def run_elf(serial, elf, kernel_args, remote_name=None, timeout=25):
    remote_name = remote_name or os.path.basename(elf)
    remote_elf = REMOTE + "/" + remote_name
    adb_push(serial, elf, remote_elf)
    inner = (
        "({ flock -x 0; cd %s; export LD_LIBRARY_PATH=%s; "
        "timeout 12 %s --elf %s %s; } 0< %s)"
        % (REMOTE, LD, RUNNER, remote_elf, " ".join(kernel_args), LOCK)
    )
    r = adb(serial, ["shell", 'su -c "%s"' % inner.replace('"', '\\"')],
            timeout=timeout + 15)
    out = r.stdout.decode(errors="replace")
    err = r.stderr.decode(errors="replace")
    return out + ("\n[stderr]\n" + err if err.strip() else ""), r.returncode


# ---------------------------------------------------------------------------
# 测试数据 + 期望
# ---------------------------------------------------------------------------
def make_case(dtype):
    if dtype == "f32":
        a = [float((i % 31) - 15) for i in range(N)]
        b = [float((i % 17) - 8) for i in range(N)]
        ab = struct.pack("<%df" % N, *a)
        bb = struct.pack("<%df" % N, *b)
        exp = {
            "add": struct.pack("<%df" % N, *[x + y for x, y in zip(a, b)]),
            "sub": struct.pack("<%df" % N, *[x - y for x, y in zip(a, b)]),
            "mul": struct.pack("<%df" % N, *[x * y for x, y in zip(a, b)]),
            "min": struct.pack("<%df" % N, *[min(x, y) for x, y in zip(a, b)]),
            "max": struct.pack("<%df" % N, *[max(x, y) for x, y in zip(a, b)]),
            "copy": ab,
        }
        tile = 2048
    elif dtype == "f16":
        a = [float((i % 11) - 5) for i in range(N)]
        b = [float((i % 7) - 3) for i in range(N)]
        ab = struct.pack("<%de" % N, *a)
        bb = struct.pack("<%de" % N, *b)
        exp = {
            "add": struct.pack("<%de" % N, *[x + y for x, y in zip(a, b)]),
            "sub": struct.pack("<%de" % N, *[x - y for x, y in zip(a, b)]),
            "mul": struct.pack("<%de" % N, *[x * y for x, y in zip(a, b)]),
            "min": struct.pack("<%de" % N, *[min(x, y) for x, y in zip(a, b)]),
            "max": struct.pack("<%de" % N, *[max(x, y) for x, y in zip(a, b)]),
            "copy": ab,
        }
        tile = 1024
    elif dtype == "u8":
        aa = [i % 256 for i in range(N)]
        bb = [(i * 37 + 11) % 256 for i in range(N)]
        ab = bytes(aa)
        bb = bytes(bb)
        exp = {
            "add": bytes((x + y) & 0xFF for x, y in zip(aa, bb)),
            "sub": bytes((x - y) & 0xFF for x, y in zip(aa, bb)),
            "mul": bytes((x * y) & 0xFF for x, y in zip(aa, bb)),
            "min": bytes(min(x, y) for x, y in zip(aa, bb)),
            "max": bytes(max(x, y) for x, y in zip(aa, bb)),
            "copy": ab,
        }
        tile = 512
    else:
        raise ValueError(dtype)
    return ab, bb, exp, tile


def verify(dtype, op, got):
    """按 dtype 逐元素比较（等长 bytes 对比；f32/f16 按字节精确，fixture 保证无舍入误差）."""
    ab, bb, exp, tile = CASE_CACHE[dtype]
    e = exp.get(op)
    if e is None:
        return None, None, tile
    m = sum(1 for i in range(tile) if got[i] == e[i])
    if dtype in ("f32", "f16"):
        fmt = "<%d%s" % (tile // (4 if dtype == "f32" else 2), "f" if dtype == "f32" else "e")
        try:
            g = struct.unpack(fmt, got[:tile])
        except Exception:
            g = ()
        # 容差比较（理论上精确）
        exact = len(g) == len(struct.unpack(fmt, e)) and all(
            abs(x - y) <= 1e-6 for x, y in zip(g, struct.unpack(fmt, e)))
    else:
        exact = got[:tile] == e
    return m, exact, tile


CASE_CACHE = {}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--serial", default=DEVICE)
    ap.add_argument("--only", choices=("f32", "f16", "u8"), default=None)
    ap.add_argument("--no-device", action="store_true")
    ap.add_argument("--bench", action="store_true")
    a = ap.parse_args(argv)

    os.makedirs(RES, exist_ok=True)
    built = KT.build_all(ELFS)
    dt_list = [a.only] if a.only else ["f32", "f16", "u8"]
    for dt in dt_list:
        CASE_CACHE[dt] = make_case(dt)
    data_tmp = tempfile.mkdtemp(prefix="tile_data_")
    results = {}
    if a.no_device:
        print("no-device mode: built", len(built), "ELFs in", ELFS)
        return 0

    for dt in dt_list:
        ab, bb, exp, tile = CASE_CACHE[dt]
        fa = os.path.join(data_tmp, "a.bin")
        fb = os.path.join(data_tmp, "b.bin")
        open(fa, "wb").write(ab)
        open(fb, "wb").write(bb)
        adb_push(a.serial, fa, REMOTE + "/a.bin")
        adb_push(a.serial, fb, REMOTE + "/b.bin")
        for op in KT.OPS:
            elf = os.path.join(ELFS, f"demo_add_{dt}_{op}.elf")
            args = KT.demo_add_args(dt).split()
            out, rc = run_elf(a.serial, elf, args,
                              remote_name=f"selftest_{dt}_{op}.elf")
            ok_sync = ("StreamSync=0" in out and "DeviceSync=0" in out)
            time.sleep(0.05)
            got = b""
            try:
                gl = os.path.join(data_tmp, "c.bin")
                adb_pull_cat(a.serial, REMOTE + "/c.bin", gl)
                got = open(gl, "rb").read()
            except Exception as e:  # noqa: BLE001
                out += f"\n[pull error {e}]"
            m, exact, _ = verify(dt, op, got)
            launch = [l.strip() for l in out.splitlines() if "Launch" in l or "StreamSync" in l]
            res = {"ok": bool(ok_sync and exact), "launch": launch[:1],
                   "match_bytes": m, "tile_bytes": tile, "exact": bool(exact),
                   "rc": rc}
            results[f"{dt}_{op}"] = res
            print(f"{dt}_{op:4s} {'PASS' if res['ok'] else 'FAIL'}  "
                  f"bytes={m}/{tile} exact={exact}  {launch[0][-60:] if launch else out.strip()[-80:]}")
            time.sleep(0.05)
        if a.bench:
            elf = os.path.join(ELFS, f"demo_add_{dt}_add.elf")
            args = KT.demo_add_args(dt).split() + ["--iters", "20"]
            out, rc = run_elf(a.serial, elf, args, remote_name=f"bench_{dt}.elf")
            ms = [float(x) for x in __import__("re").findall(r"\(([0-9.]+) ms\)", out)]
            tail = ms[3:] if len(ms) > 3 else ms
            stats = {"iters": len(ms), "ms_all_first5": ms[:5],
                     "ms_tail_avg": (sum(tail) / len(tail)) if tail else None}
            results[f"bench_{dt}_add"] = stats
            print(f"bench {dt} add: n={len(ms)} first={ms[:5]} tail_avg={stats['ms_tail_avg']}")

    open(os.path.join(RES, "selftest.json"), "w").write(json.dumps(results, indent=1))
    npass = sum(1 for v in results.values() if isinstance(v, dict) and v.get("ok"))
    ntot = sum(1 for v in results.values() if isinstance(v, dict) and "ok" in v)
    print(f"== {npass}/{ntot} PASS ==  results -> {os.path.join(RES, 'selftest.json')}")
    return 0 if npass == ntot else 1


if __name__ == "__main__":
    sys.exit(main())
