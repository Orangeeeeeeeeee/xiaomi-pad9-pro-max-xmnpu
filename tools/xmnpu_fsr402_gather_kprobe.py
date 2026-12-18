#!/usr/bin/env python3
"""Gather K limit / threadblock override probe (stock gather*TmaSt raw node).

Tests exact K boundary (63/64/65/66), and whether a smaller block_y with
K>block_y or larger dispatch_y can cover K>64.
"""
import argparse, os, subprocess, sys, struct
import numpy as np

WS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(WS, "tools"))
import xmnpu_graph_compiler as GC  # noqa

ADB = os.environ.get("ADB", "/usr/bin/adb")
SERIAL = os.environ.get("SERIAL", "192.168.233.158:5555")
RUNNER = os.path.join(WS, "tools/npu/out/xmnpu_kgraph_run")
ELF = os.path.join(WS, "artifacts/mac-analysis/kernels/elf30_gatherFloat.elf")
DEV_ROOT = "/data/local/tmp/fsr4_npu/xmnpu"
DEV_LOCK = "/data/local/tmp/fsr4_npu/.devlock"
CASE_DIR = os.path.join(WS, "artifacts/xmnpu/fsr402_gather_kprobe")


def adb(*args, check=False):
    r = subprocess.run([ADB, "-s", SERIAL, *args], capture_output=True, text=True)
    if check and r.returncode != 0:
        print("ADB FAIL", args, r.stdout[-300:], r.stderr[-300:])
    return r


def run_case(name, K, D=None, inner=16, dtype="i8", block_y=None, dispatch_y=1):
    D = K if D is None else D
    rng = np.random.default_rng(1000 + K)
    data = rng.integers(-128, 128, size=(D, inner), dtype=np.int8)
    idx = rng.permutation(D)[:K].astype("<i4")
    ref = data[idx]                    # [K, inner]
    fmt = {"i8": 1, "u8": 1, "f16": 2}[dtype]
    bpp = 2 if dtype == "f16" else 1
    kname = {"i8": "gatherInt8TmaSt", "u8": "gatherUint8TmaSt", "f16": "gatherHalfTmaSt"}[dtype]
    by = K if block_y is None else block_y
    d = os.path.join(CASE_DIR, name)
    os.makedirs(d, exist_ok=True)
    lines = ["# gather kprobe %s K=%d block_y=%d dispatch_y=%d" % (name, K, by, dispatch_y),
             "buf d %d in" % (D * inner * bpp + 4096),
             "buf o %d out" % (K * inner * bpp + 4096),
             "buf idx %d in" % (4 * K + 4096)]
    desc = "arg=tma:o:%d:0:%d,%d,1:%d,%d,%d,1:%d,%d,1,1" % (fmt, inner, K, inner, K, 1, inner, K)
    args = [desc, "arg=va:d", "arg=va:idx"] + ["arg=u32:%d" % v for v in
            (1, inner, K, D, inner, K, 1, 1)]
    extra = "block=32,%d,1 dispatch=1,%d,1 grid=1,%d,1 shared=0x20000 interleave=1 traversal=0" % (by, dispatch_y, dispatch_y)
    lines.append("node n0 elf30_gatherFloat.elf %s %s %s" % (kname, " ".join(args), extra))
    plan = "\n".join(lines) + "\n"
    open(os.path.join(d, "plan.xkg"), "w").write(plan)
    open(os.path.join(d, "d.bin"), "wb").write(data.tobytes() + b"\x00" * 4096)
    open(os.path.join(d, "idx.bin"), "wb").write(idx.tobytes() + b"\x00" * 4096)
    rem = DEV_ROOT + "/gather_kprobe"
    adb("shell", "mkdir -p " + rem)
    adb("push", RUNNER, rem + "/xmnpu_kgraph_run")
    adb("push", ELF, DEV_ROOT + "/elf30_gatherFloat.elf")
    adb("push", os.path.join(d, "plan.xkg"), rem + "/plan.xkg")
    adb("push", os.path.join(d, "d.bin"), rem + "/d.bin")
    adb("push", os.path.join(d, "idx.bin"), rem + "/idx.bin")
    sh = ('su -c "{ flock -x 0; cd %s && LD_LIBRARY_PATH=/data/local/tmp/fsr4_npu:/vendor/lib64:/system/lib64 '
          'timeout 20 ../xmnpu_kgraph_run --plan plan.xkg --elf-dir .. --in-file d:d.bin --in-file idx:idx.bin --out-file o:out_o.bin; } 0< %s"'
          % (rem, DEV_LOCK))
    r = adb("shell", sh)
    outp = os.path.join(d, "out_o.bin")
    if os.path.exists(outp): os.remove(outp)
    adb("pull", rem + "/out_o.bin", outp)
    if not os.path.exists(outp):
        log = (r.stdout + r.stderr).strip().splitlines()[-3:]
        print("%-24s K=%3d by=%3d dy=%3d : NO OUTPUT (rc=%s) %s" % (name, K, by, dispatch_y, r.returncode, " | ".join(log)))
        return
    raw = open(outp, "rb").read()
    if len(raw) < K * inner * bpp:
        print("%-24s K=%3d by=%3d dy=%3d : short out %d" % (name, K, by, dispatch_y, len(raw)))
        return
    got = np.frombuffer(raw, dtype=np.int8, count=K * inner).reshape(K, inner)
    nd = int(np.count_nonzero(got != ref))
    print("%-24s K=%3d by=%3d dy=%3d : exact=%s ndiff=%d/%d" % (name, K, by, dispatch_y, nd == 0, nd, K * inner))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", action="store_true")
    a = ap.parse_args()
    cases = [
        ("k63", 63, 63, None, 1), ("k64", 64, 64, None, 1),
        ("k65", 65, 65, None, 1), ("k66", 66, 66, None, 1),
        ("k65_by64", 65, 65, 64, 1), ("k66_by64", 66, 66, 64, 1),
        ("k128_by64", 128, 128, 64, 1), ("k128_by32", 128, 128, 32, 1),
        ("k128_by64_dy2", 128, 128, 64, 2), ("k80_by64", 80, 80, 64, 1),
    ]
    for n, K, D, by, dy in cases:
        if a.device:
            run_case(n, K, D, block_y=by, dispatch_y=dy)
        else:
            print("case", n, K, by, dy, "(need --device)")


if __name__ == "__main__":
    main()
