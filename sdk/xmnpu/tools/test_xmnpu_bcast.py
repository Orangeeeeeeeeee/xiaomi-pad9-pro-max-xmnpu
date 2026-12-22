#!/usr/bin/env python3
"""CPU/device tests for f16 scalar broadcast/clip kernels (task-44, kc-asm).

Nodes (xmnpu_graph_compiler.py):
  tile_clip_f16      {op,in:[x],out,len,lo?,hi?}
  tile_add_bcast_f16 {op,in:[a],out,len,scalar}
  tile_mul_bcast_f16 {op,in:[a],out,len,scalar}
ELF: artifacts/xmnpu/kernels/bcast_f16.elf (TileClipF16Kernel,
TileAddBcastF16Kernel, TileMulBcastF16Kernel).

Checks:
  1. GC.compile_graph produces bcast_f16.elf nodes with expected args and
     whitelisted-only kernels; no bcast op leaks into the plan.
  2. GC.interpret == numpy f16 reference (single op and chained clip->add->mul),
     including tails (len not multiple of 512), -0.0, +/-inf, subnormals.
  3. per-channel b/C is rejected with a clear error (unsupported natively).
  4. strict preflight passes (once kc-guard pins bcast_f16.elf SHA-256).
  5. `--verify --only SUBSTR` runs device tests under .devlock + timeout and
     compares output bytes with interpret + md5/fnv64.

Usage:
  tools/mlvenv/bin/python tools/test_xmnpu_bcast.py --local-only
  tools/mlvenv/bin/python tools/test_xmnpu_bcast.py --verify [--only SUBSTR]
"""
import argparse
import hashlib
import os
import shutil
import subprocess
import sys
import time

import numpy as np

WS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(WS, "tools"))
import xmnpu_graph_compiler as GC
import xmnpu_kernels_bcast as BC

ADB = os.environ.get("ADB", "/usr/bin/adb")
SERIAL = os.environ.get("SERIAL", "192.168.233.158:5555")
RUNNER = os.path.join(WS, "tools/npu/out/xmnpu_kgraph_run")
DEV_DIR = "/data/local/tmp/fsr4_npu/xmnpu/bcast"
DEV_LOCK = "/data/local/tmp/fsr4_npu/.devlock"
TMP = "/tmp/xmnpu_bcast_test"
PREFLIGHT = os.path.join(WS, "tools/xmnpu_preflight.py")
ELF_PATH = os.path.join(WS, "artifacts/xmnpu/kernels/bcast_f16.elf")

ALLOWED_ELFS = {BC.ELF_NAME}
ALLOWED_KERNELS = set(BC.KERNEL_ORDER)


def fnv64(data):
    h = 0xcbf29ce484222325
    for b in data:
        h ^= b
        h = (h * 0x100000001b3) & 0xffffffffffffffff
    return "%016x" % h


def _base_array(n, seed, with_specials=False):
    rng = np.random.default_rng(seed)
    x = (rng.standard_normal(n) * 4.0).astype(np.float16)
    if with_specials and n >= 16:
        sp = np.array([-np.inf, np.inf, -0.0, 0.0, 6.0, 9.0, -2.0, 0.5,
                       np.float16(6e-8), np.float16(-6e-8), np.float16(65504.0),
                       np.float16(-65504.0), np.float16(0.1), np.float16(-0.1),
                       np.float16(1.0 / 49.0), np.float16(448.0)], dtype=np.float16)
        x[:len(sp)] = sp
    return x


def make_cases():
    cs = []
    x0 = _base_array(1024, 1, True)
    cs.append(dict(name="clip_0_6", op="tile_clip_f16", len=1024, lo=0.0, hi=6.0,
                   x=x0, device=True))
    x1 = _base_array(513, 2, True)
    cs.append(dict(name="clip_relu_lo0", op="tile_clip_f16", len=513, lo=0.0,
                   x=x1, device=True))
    x2 = _base_array(128, 3, True)
    cs.append(dict(name="clip_hi6", op="tile_clip_f16", len=128, hi=6.0, x=x2,
                   device=True))
    x3 = _base_array(7, 4, True)
    cs.append(dict(name="clip_identity", op="tile_clip_f16", len=7, x=x3,
                   device=True))
    # bounds whose f16->f32 bit patterns have nonzero low16 (regression for
    # slot6/slot7 handling); both slots non-trivial + negative band
    x3b = _base_array(1024, 41, True)
    cs.append(dict(name="clip_mixed_0p1_6p1", op="tile_clip_f16", len=1024,
                   lo=0.1, hi=6.1, x=x3b, device=True))
    x3c = _base_array(513, 42, True)
    cs.append(dict(name="clip_neg_band", op="tile_clip_f16", len=513,
                   lo=-2.5, hi=-0.25, x=x3c, device=True))
    x4 = _base_array(1024, 5, True)
    cs.append(dict(name="add_scalar_0p5", op="tile_add_bcast_f16", len=1024,
                   scalar=0.5, x=x4, device=True))
    x5 = _base_array(513, 6, True)
    cs.append(dict(name="add_scalar_0p1", op="tile_add_bcast_f16", len=513,
                   scalar=0.1, x=x5, device=True))
    x6 = _base_array(1024, 7, True)
    cs.append(dict(name="mul_scalar_inv49", op="tile_mul_bcast_f16", len=1024,
                   scalar=1.0 / 49.0, x=x6, device=True))
    x7 = _base_array(513, 8, True)
    cs.append(dict(name="mul_scalar_neg", op="tile_mul_bcast_f16", len=513,
                   scalar=-0.01, x=x7, device=True))
    # tail / chunk edge lengths
    for i, L in enumerate((1, 33, 511, 512, 1023)):
        xs = _base_array(L, 20 + i, False)
        cs.append(dict(name="tail_len%d" % L, op="tile_clip_f16", len=L,
                       lo=0.0, hi=6.0, x=xs, device=(L == 33)))
    x8 = _base_array(1000, 30, True)
    cs.append(dict(name="chain_clip_add_mul", op="chain", len=1000,
                   lo=0.0, hi=6.0, scalar_add=0.25, scalar_mul=1.0 / 49.0,
                   x=x8, device=True))
    return cs


def _case_ir(c):
    raw = np.ascontiguousarray(c["x"]).astype("<f2").tobytes()
    inputs = [{"name": "x", "bytes": len(raw), "init": "hex:" + raw.hex()}]
    L = c["len"]
    if c["op"] == "chain":
        nodes = [
            {"op": "tile_clip_f16", "in": ["x"], "out": "mid1", "len": L,
             "lo": c["lo"], "hi": c["hi"]},
            {"op": "tile_add_bcast_f16", "in": ["mid1"], "out": "mid2", "len": L,
             "scalar": c["scalar_add"]},
            {"op": "tile_mul_bcast_f16", "in": ["mid2"], "out": "y", "len": L,
             "scalar": c["scalar_mul"]},
        ]
        out_name = "y"
    else:
        nd = {"op": c["op"], "in": ["x"], "out": "y", "len": L}
        for k in ("lo", "hi", "scalar"):
            if k in c:
                nd[k] = c[k]
        nodes = [nd]
        out_name = "y"
    return {"inputs": inputs, "nodes": nodes, "outputs": [out_name]}, raw, out_name


def preflight_plan(plan_path, verbose=True):
    r = subprocess.run([sys.executable, PREFLIGHT, plan_path, "--allow-waiver", "--summary"],
                       capture_output=True, text=True)
    if verbose:
        for l in (r.stdout.strip().splitlines() + r.stderr.strip().splitlines()):
            print("    preflight:", l)
    return r.returncode == 0


def adb(*a, check=True, timeout=120):
    try:
        r = subprocess.run([ADB, "-s", SERIAL, *a], capture_output=True,
                           text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return subprocess.CompletedProcess([ADB, *a], 124, "", "adb timeout")
    if check and r.returncode != 0:
        print("ADB FAIL", a, r.stdout[-400:], r.stderr[-400:])
    return r


def emit_in_files(comp, d):
    written = []
    for name, b in comp["bufs"].items():
        init = b["init"]
        if not init.startswith("hex:"):
            continue
        raw = bytes.fromhex(init[4:])
        size = b["size"]
        if len(raw) > size:
            raise SystemExit("hex buffer %s raw %d > size %d" % (name, len(raw), size))
        p = os.path.join(d, name + ".bin")
        with open(p, "wb") as f:
            f.write(raw + b"\x00" * (size - len(raw)))
        written.append((name, p))
    return written


def run_local_case(c, verbose=True):
    ir, raw, out_name = _case_ir(c)
    comp = GC.compile_graph(ir)
    env = GC.interpret(ir, comp)
    L = c["len"]
    out = np.frombuffer(bytes(env[out_name])[:L * 2], dtype="<f2")
    x = np.frombuffer(raw, dtype="<f2")
    # independent numpy expectation per op (f16 constants, f32 op, f16 round)
    if c["op"] == "chain":
        xa = x.astype(np.float32)
        lo = np.float32(np.float16(c["lo"])); hi = np.float32(np.float16(c["hi"]))
        y1 = np.minimum(np.maximum(xa, lo), hi).astype(np.float16)
        y2 = (y1.astype(np.float32) + np.float32(np.float16(c["scalar_add"]))).astype(np.float16)
        y3 = (y2.astype(np.float32) * np.float32(np.float16(c["scalar_mul"]))).astype(np.float16)
        exp = y3
    else:
        if c["op"] == "tile_clip_f16":
            xa = x.astype(np.float32)
            if "lo" in c:
                xa = np.maximum(xa, np.float32(np.float16(c["lo"])))
            if "hi" in c:
                xa = np.minimum(xa, np.float32(np.float16(c["hi"])))
            exp = xa.astype(np.float16)
        elif c["op"] == "tile_add_bcast_f16":
            exp = (x.astype(np.float32) + np.float32(np.float16(c["scalar"]))).astype(np.float16)
        else:
            exp = (x.astype(np.float32) * np.float32(np.float16(c["scalar"]))).astype(np.float16)
    ok = (out.tobytes() == exp.tobytes())
    # plan sanitation
    node_lines = [l for l in comp["plan"].splitlines() if l.startswith("node ")]
    for line in node_lines:
        f = line.split()
        if f[2] not in ALLOWED_ELFS or f[3] not in ALLOWED_KERNELS:
            raise AssertionError(("unexpected node in plan", line))
        if f[2] != BC.ELF_NAME:
            raise AssertionError(("bcast should only use bcast_f16.elf", line))
    if verbose:
        print("  local %-20s %-22s len=%-5d R=%d nodes=%d out_bytes=%d ref=%s md5=%s fnv64=%s" % (
            c["name"], c["op"], L, comp["nodes"][-1].get("R"), len(node_lines),
            L * 2, "OK" if ok else "FAIL",
            hashlib.md5(out.tobytes()).hexdigest()[:8], fnv64(out.tobytes())))
    if not ok:
        neq = np.flatnonzero(out != exp)[:8]
        print("    first mismatches:", [(int(i), float(out[i]), float(exp[i])) for i in neq])
    return dict(name=c["name"], op=c["op"], ok=ok, comp=comp, ir=ir,
                raw=raw, exp=exp.tobytes(), Lout=L, out_bytes=out.tobytes())


def verify_rejections():
    """per-channel b/C must be rejected clearly (not silently wrong)."""
    cases = [
        {"op": "tile_add_bcast_f16", "in": ["x"], "out": "y", "len": 512,
         "b": "bias", "C": 16},
        {"op": "tile_mul_bcast_f16", "in": ["x"], "out": "y", "len": 512,
         "b": "bias", "C": 16},
    ]
    for nd in cases:
        ir = {"inputs": [{"name": "x", "bytes": 1024, "init": "in"},
                         {"name": "bias", "bytes": 32, "init": "in"}],
              "nodes": [nd], "outputs": ["y"]}
        try:
            GC.compile_graph(ir)
        except SystemExit as e:
            if "per-channel" not in str(e):
                raise AssertionError(("unexpected diagnostic", str(e)))
        else:
            raise AssertionError("per-channel %s was not rejected" % nd["op"])
    print("  local per-channel rejection: OK (clear SystemExit)")


def ensure_device_dir():
    r = adb("get-state", check=False)
    if r.stdout.strip() != "device":
        print("device not available:", r.stdout.strip(), r.stderr.strip())
        return False
    adb("shell", "mkdir -p " + DEV_DIR, check=False)
    adb("push", RUNNER, DEV_DIR + "/xmnpu_kgraph_run", check=False)
    if not os.path.exists(ELF_PATH):
        BC.write_elf(ELF_PATH)
    adb("push", ELF_PATH, DEV_DIR + "/" + BC.ELF_NAME, check=False)
    return True


def run_device_case(c, res, tmp):
    name = c["name"]
    d = os.path.join(tmp, name)
    os.makedirs(d, exist_ok=True)
    comp = res["comp"]
    plan_path = os.path.join(d, "plan.xkg")
    open(plan_path, "w").write(comp["plan"])
    if not preflight_plan(plan_path):
        print("  [%s] PREFLIGHT FAIL — not running on device" % name)
        return False
    infiles = emit_in_files(comp, d)
    rem = DEV_DIR + "/" + name
    adb("shell", "rm -rf " + rem + " && mkdir -p " + rem, check=False)
    adb("push", d + "/.", rem + "/", check=False)
    out_name = "y"
    args = ["--plan", "plan.xkg", "--elf-dir", ".."]
    for n, _ in infiles:
        args += ["--in-file", "%s:%s.bin" % (n, n)]
    args += ["--out-file", "%s:out_%s.bin" % (out_name, out_name)]
    sh = ('su -c "{ flock -x 0; cd %s && LD_LIBRARY_PATH=/data/local/tmp/fsr4_npu:/vendor/lib64:/system/lib64 '
          'timeout 45 ../xmnpu_kgraph_run %s; } 0< %s"' % (rem, " ".join(args), DEV_LOCK))
    t0 = time.monotonic()
    r = adb("shell", sh, check=False, timeout=90)
    dt = time.monotonic() - t0
    gotp = os.path.join(d, "out_%s.bin" % out_name)
    if os.path.exists(gotp):
        os.remove(gotp)
    adb("pull", rem + "/out_%s.bin" % out_name, gotp, check=False)
    if not os.path.exists(gotp):
        print("  [%s] FAIL no output (rc=%s, %.1fs)" % (name, r.returncode, dt))
        for l in (r.stdout + r.stderr).splitlines()[:20]:
            print("   |", l)
        return False
    got = open(gotp, "rb").read()
    L = res["Lout"] * 2
    g = got[:L]
    exp = res["exp"]
    ok = (g == exp)
    print("  [%s] DEVICE %s bytes=%d time=%.2fs md5=%s fnv64=%s" % (
        name, "PASS" if ok else "FAIL", L, dt,
        hashlib.md5(g).hexdigest(), fnv64(g)))
    if not ok:
        ga = np.frombuffer(g, dtype=np.uint8)
        ea = np.frombuffer(exp, dtype=np.uint8)
        idx = np.flatnonzero(ga != ea)[:8]
        print("    ndiff=%d/%d first=%s" % (int(np.count_nonzero(ga != ea)), len(ga),
                                          [(int(i), int(ga[i]), int(ea[i])) for i in idx]))
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--local-only", action="store_true")
    ap.add_argument("--verify", action="store_true", help="device tests (flock+timeout)")
    ap.add_argument("--only", default=None)
    ap.add_argument("--skip-preflight", action="store_true", help="only for local debug")
    args = ap.parse_args()
    cases = make_cases()
    if args.only:
        cases = [c for c in cases if args.only in c["name"]]
    results = {}
    all_ok = True
    print("== local bcast tests (%d cases) ==" % len(cases))
    for c in cases:
        r = run_local_case(c)
        results[c["name"]] = r
        all_ok = all_ok and r["ok"]
    verify_rejections()
    if args.local_only or not args.verify:
        print("LOCAL %s (%d cases)" % ("PASS" if all_ok else "FAIL", len(cases)))
        return 0 if all_ok else 1
    dev_cases = [c for c in cases if c.get("device")]
    if not dev_cases:
        print("no device cases selected")
        return 1
    if not ensure_device_dir():
        return 2
    shutil.rmtree(TMP, ignore_errors=True)
    os.makedirs(TMP)
    print("== device bcast tests (%d cases) ==" % len(dev_cases))
    dev_ok = 0
    for c in dev_cases:
        if run_device_case(c, results[c["name"]], TMP):
            dev_ok += 1
        else:
            all_ok = False
    print("DEVICE %d/%d PASS" % (dev_ok, len(dev_cases)))
    return 0 if all_ok and dev_ok == len(dev_cases) else 1


if __name__ == "__main__":
    sys.exit(main())
