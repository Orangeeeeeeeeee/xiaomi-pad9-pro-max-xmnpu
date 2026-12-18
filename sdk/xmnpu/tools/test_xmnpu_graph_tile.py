#!/usr/bin/env python3
"""Device test: compile a mixed-dtype tile graph with xmnpu_graph_compiler.py,
run it on the Xiaomi Pad 9 Pro Max (xmnpu) with xmnpu_kgraph_run_tma and check
all output fnv64 against the numpy interpreter.

Usage: tools/test_xmnpu_graph_tile.py [--serial 192.168.233.158:5555]
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile

WS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ADB = os.environ.get("ADB", "/usr/bin/adb")
PY = os.path.join(WS, "tools/mlvenv/bin/python")
if not os.path.exists(PY):
    PY = sys.executable


def fnv64(data: bytes) -> str:
    h = 1469598103934665603
    for b in data:
        h = ((h ^ b) * 0x100000001b3) & 0xFFFFFFFFFFFFFFFF
    return "%016x" % h


IR = {
    "inputs": [
        {"name": "a", "bytes": 65536, "init": "in"},
        {"name": "b", "bytes": 65536, "init": "in"},
    ],
    "nodes": [
        {"op": "tile_add_f32", "in": ["a", "b"], "out": "t", "len": 16384},
        {"op": "tile_mul_f32", "in": ["t", "b"], "out": "y", "len": 16384},
        {"op": "tile_max_f32", "in": ["y", "a"], "out": "z", "len": 16384},
        {"op": "tile_add_u8", "in": ["a", "b"], "out": "u", "len": 16384},
        {"op": "tile_copy_f16", "in": ["a"], "out": "v", "len": 16384},
    ],
    "outputs": ["y", "z", "u", "v"],
}
ELFS = [
    "demo_add_f32_add.elf",
    "demo_add_f32_mul.elf",
    "demo_add_f32_max.elf",
    "demo_add_u8_add.elf",
    "demo_add_f16_copy.elf",
]


def adb(serial, *args, **kw):
    return subprocess.run([ADB, "-s", serial, *args], capture_output=True, **kw)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--serial", default="192.168.233.158:5555")
    ap.add_argument("--dir", default="/data/local/tmp/fsr4_npu/xmnpu")
    args = ap.parse_args()
    tmp = tempfile.mkdtemp(prefix="xmnpu_tile_graph_")
    irp = os.path.join(tmp, "ir.json")
    plan = os.path.join(tmp, "plan.xkg")
    exp = os.path.join(tmp, "exp.json")
    json.dump(IR, open(irp, "w"))
    subprocess.run([PY, os.path.join(WS, "tools/xmnpu_graph_compiler.py"), irp,
                    "--plan", plan, "--expected", exp], check=True)
    expected = json.load(open(exp))
    dev = args.dir
    adb(args.serial, "shell", "mkdir -p " + dev, check=True)
    runner = os.path.join(WS, "tools/npu/out/xmnpu_kgraph_run_tma")
    adb(args.serial, "push", runner, dev + "/xmnpu_kgraph_run_tma", check=True)
    for e in ELFS:
        src = os.path.join(WS, "artifacts/xmnpu/tile/elfs", e)
        adb(args.serial, "push", src, dev + "/" + e, check=True)
    adb(args.serial, "push", plan, dev + "/tile_graph_test.xkg", check=True)
    outs = " ".join("--out-file %s:%s/%s.bin" % (n, dev, n) for n in IR["outputs"])
    cmd = ("flock -x 0; cd %s && LD_LIBRARY_PATH=%s:/vendor/lib64:/system/lib64 "
           "timeout 20 ./xmnpu_kgraph_run_tma --plan tile_graph_test.xkg "
           "--elf-dir %s %s" % (dev, "/data/local/tmp/fsr4_npu", dev, outs))
    r = adb(args.serial, "shell",
            "su -c '%s' 0< %s/../.devlock" % (cmd, dev),
            text=True)
    ok = True
    for n in IR["outputs"]:
        p = os.path.join(tmp, n + ".bin")
        adb(args.serial, "pull", "%s/%s.bin" % (dev, n), p, check=True)
        got = fnv64(open(p, "rb").read())
        e = expected[n]["fnv64"]
        good = got == e
        ok = ok and good
        print("%s: %s (expected %s)" % (n, got, e), "OK" if good else "MISMATCH")
    if "graph-launch" in r.stdout:
        print([l for l in r.stdout.splitlines() if l.startswith("graph-launch")][0])
    if not ok:
        print(r.stdout[-2000:])
        print(r.stderr[-1000:])
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
