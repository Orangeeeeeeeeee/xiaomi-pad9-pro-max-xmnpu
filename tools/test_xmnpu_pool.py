#!/usr/bin/env python3
"""CPU/device tests for f16 spatial pooling (task-39, notes/xmnpu-pooling.md).

Covers M1 model pooling shapes:
  * MNIST MaxPool 2x2 s2 p0 [1,8,28,28] -> [1,8,14,14]
  * MNIST MaxPool 3x3 s3 p0 [1,16,14,14] -> [1,16,4,4]
  * SqueezeNet11 MaxPool 3x3 s2 p0 (111->55, 55->27, 27->13) and
    AveragePool 13x13 s13 p0 [1,1000,13,13] -> [1,1000,1,1]
  * ResNet18-v2 MaxPool 3x3 s2 p1 [1,64,112,112] -> [1,64,56,56] and
    GlobalAveragePool [1,512,7,7] -> [1,512,1,1]
  * MobileNetV2 GlobalAveragePool [1,1280,7,7] -> [1,1280,1,1]
  * small extra shapes: batch N=2, odd sizes, 1x1 pool / GAP.

Checks:
  1. GC.compile_graph expands each pool node to existing verified primitives;
     plan contains no pool op and only whitelisted ELF/kernel names.
  2. GC.interpret output == xmnpu_kernels_pool.pool_ref (f16 bytes).
  3. Logical NCHW f16 result vs ONNX importer `_fold_pool` reference
     (MaxPool exact; AveragePool f32 accumulate + f16 cast, report any
     1-ULP difference caused by hardware multiply-by-1/count vs division).
  4. Strict preflight (tools/xmnpu_preflight.py --allow-waiver) passes.
  5. `--verify` runs a subset on device under flock+timeout and compares
     bytes (first N*OH*OW*Cp*2 bytes) + md5/fnv + elapsed.

Usage:
  tools/mlvenv/bin/python tools/test_xmnpu_pool.py --local-only
  tools/mlvenv/bin/python tools/test_xmnpu_pool.py --verify [--only SUBSTR]
"""
import argparse
import warnings

warnings.filterwarnings("ignore", message="overflow encountered in cast", category=RuntimeWarning)
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time

import numpy as np

WS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(WS, "tools"))
import xmnpu_graph_compiler as GC
import xmnpu_kernels_pool as PL

ADB = os.environ.get("ADB", "/usr/bin/adb")
SERIAL = os.environ.get("SERIAL", "192.168.233.158:5555")
RUNNER = os.path.join(WS, "tools/npu/out/xmnpu_kgraph_run")
DEV_DIR = "/data/local/tmp/fsr4_npu/xmnpu/pool"
DEV_LOCK = "/data/local/tmp/fsr4_npu/.devlock"
TMP = "/tmp/xmnpu_pool_test"
PREFLIGHT = os.path.join(WS, "tools/xmnpu_preflight.py")

# Existing device-verified ELFs used by the expansion (kc-guard baseline).
ELFS = [
    os.path.join(WS, "artifacts/xmnpu/tile/elfs/demo_add_f16_max.elf"),
    os.path.join(WS, "artifacts/xmnpu/tile/elfs/demo_add_f32_add.elf"),
    os.path.join(WS, "artifacts/xmnpu/kernels/dense_cvt.elf"),
    os.path.join(WS, "artifacts/xmnpu/kernels/asm_param.elf"),
    os.path.join(WS, "artifacts/mac-analysis/kernels/elf30_gatherFloat.elf"),
]
ALLOWED_KERNELS = {"gatherHalfTmaSt", "gatherFloatTmaSt", "DemoAddKernel", "DenseF16ToF32Kernel",
                   "DenseF32ToF16Kernel", "scaleF32U64Kernel"}
ALLOWED_ELFS = {os.path.basename(p) for p in ELFS}


def _case(name, op, N, H, W, C, Cp, KH, KW, sh, sw, pads=(0, 0, 0, 0),
          cip=0, device=False, seed=None):
    pt, pl, pb, pr = pads
    nd = {"op": op, "in": ["x"], "out": "y", "dtype": "f16",
          "N": N, "H": H, "W": W, "C": C, "Cp": Cp,
          "KH": KH, "KW": KW, "sh": sh, "sw": sw,
          "pt": pt, "pl": pl, "pb": pb, "pr": pr,
          "count_include_pad": cip}
    if op == "gap_f16":
        nd.pop("KH"); nd.pop("KW"); nd.pop("sh"); nd.pop("sw")
        nd.pop("pt"); nd.pop("pl"); nd.pop("pb"); nd.pop("pr"); nd.pop("count_include_pad")
    OH = (H + pt + pb - KH) // sh + 1
    OW = (W + pl + pr - KW) // sw + 1
    return dict(name=name, nd=nd, N=N, H=H, W=W, C=C, Cp=Cp, OH=OH, OW=OW,
                device=device, seed=(seed if seed is not None else abs(hash(name)) % 100000))


def make_cases():
    cs = [
        _case("mnist_max2", "maxpool_f16", 1, 28, 28, 8, 16, 2, 2, 2, 2, device=True, seed=1),
        _case("mnist_max3", "maxpool_f16", 1, 14, 14, 16, 16, 3, 3, 3, 3, device=True, seed=2),
        _case("squeeze_max1", "maxpool_f16", 1, 111, 111, 64, 64, 3, 3, 2, 2, seed=3),
        _case("squeeze_max2", "maxpool_f16", 1, 55, 55, 128, 128, 3, 3, 2, 2, seed=4),
        _case("squeeze_max3", "maxpool_f16", 1, 27, 27, 256, 256, 3, 3, 2, 2, seed=5),
        _case("squeeze_avg13", "avgpool_f16", 1, 13, 13, 1000, 1008, 13, 13, 13, 13, device=True, seed=6),
        _case("resnet_max3s2p1", "maxpool_f16", 1, 112, 112, 64, 64, 3, 3, 2, 2,
              pads=(1, 1, 1, 1), device=True, seed=7),
        _case("resnet_gap", "gap_f16", 1, 7, 7, 512, 512, 7, 7, 1, 1, seed=8),
        _case("mobilenet_gap", "gap_f16", 1, 7, 7, 1280, 1280, 7, 7, 1, 1, device=True, seed=9),
        # non-M1 edge shapes
        _case("edge_batch2_max3p1", "maxpool_f16", 2, 9, 11, 24, 32, 3, 3, 2, 2,
              pads=(1, 1, 1, 1), seed=10),
        _case("edge_avg5x3", "avgpool_f16", 2, 10, 9, 8, 16, 5, 3, 5, 3, seed=11),
        _case("edge_gap_1x1", "gap_f16", 1, 1, 1, 8, 16, 1, 1, 1, 1, seed=12),
        _case("edge_pool_1x1", "maxpool_f16", 1, 4, 6, 8, 16, 1, 1, 1, 1, seed=13),
    ]
    return cs


def _naive_importer_ref(nd, raw_in, N, H, W, C, Cp, OH, OW):
    """Run tools/xmnpu_onnx_importer._fold_pool on the logical NCHW view."""
    from xmnpu_onnx_importer import _fold_pool
    x = np.frombuffer(raw_in, dtype="<f2").reshape(N, H, W, Cp)[:, :, :, :C].astype(np.float16)
    a = np.ascontiguousarray(x.transpose(0, 3, 1, 2))
    pt, pl, pb, pr = nd.get("pt", 0), nd.get("pl", 0), nd.get("pb", 0), nd.get("pr", 0)
    if nd["op"] == "gap_f16":
        op = "AveragePool"; KH, KW, sh, sw = H, W, 1, 1
        pads = [0, 0, 0, 0]; cip = 0
    else:
        op = "MaxPool" if nd["op"] == "maxpool_f16" else "AveragePool"
        KH, KW, sh, sw = nd["KH"], nd["KW"], nd["sh"], nd["sw"]
        pads = [pt, pl, pb, pr]; cip = int(nd.get("count_include_pad", 0))
    out = _fold_pool(a, [KH, KW], [sh, sw], pads, [1, 1], op, 0, cip, (OH, OW))
    return out  # NCHW float16


def _logical_from_raw(raw, N, OH, OW, C, Cp):
    y = np.frombuffer(raw, dtype="<f2").reshape(N, OH, OW, Cp)[:, :, :, :C]
    return y.transpose(0, 3, 1, 2)


def fnv64(data):
    h = 0xcbf29ce484222325
    for b in data:
        h ^= b
        h = (h * 0x100000001b3) & 0xffffffffffffffff
    return "%016x" % h


def run_local_case(c, verbose=True):
    N, H, W, C, Cp, OH, OW = (c[k] for k in ("N", "H", "W", "C", "Cp", "OH", "OW"))
    rng = np.random.default_rng(c["seed"])
    # mix of negatives / positives / fractional values; f16 exact input
    x = (rng.standard_normal((N, H, W, Cp)) * 3.0).astype(np.float16)
    raw = x.tobytes()
    nd = dict(c["nd"])
    ir = {"inputs": [{"name": "x", "bytes": len(raw), "init": "hex:" + raw.hex()}],
          "nodes": [nd], "outputs": ["y"]}
    comp = GC.compile_graph(ir)
    env = GC.interpret(ir, comp)
    Lout = N * OH * OW * Cp
    got = bytes(env["y"])[:Lout * 2]
    ref = PL.pool_ref(nd, raw)
    assert len(ref) == Lout * 2
    ok_ref = (got == ref)

    # plan sanitation
    for line in comp["plan"].splitlines():
        if line.startswith("node "):
            f = line.split()
            assert f[2] in ALLOWED_ELFS, ("unexpected elf", f[2])
            assert f[3] in ALLOWED_KERNELS, ("unexpected kernel", f[3])
    assert all(l.split()[0] != "node" or "pool" not in l.split()[2] for l in comp["plan"].splitlines())

    # ONNX importer reference on logical channels
    exp = _naive_importer_ref(nd, raw, N, H, W, C, Cp, OH, OW)
    got_log = _logical_from_raw(got, N, OH, OW, C, Cp)
    exp_f16 = np.ascontiguousarray(exp)
    gm = np.ascontiguousarray(got_log)
    diff = (gm != exp_f16)
    nmis = int(np.count_nonzero(diff))
    max_ulp = 0
    if nmis:
        # f16 ULP distance for mismatched values
        gi = gm.view(np.int16).astype(np.int32)
        ei = exp_f16.view(np.int16).astype(np.int32)
        # map sign-magnitude to ordered ints for ULP
        def ordered(a):
            return np.where(a < 0, -32768 - a, a)
        max_ulp = int(np.max(np.abs(ordered(gi) - ordered(ei))))
    if verbose:
        print("  local %-20s %-11s N=%d H=%d W=%d C=%d -> OH=%d OW=%d Cp=%d nodes=%d bytes=%d "
              "pool_ref=%s importer_mism=%d max_ulp=%d md5=%s" % (
                  c["name"], nd["op"], N, H, W, C, OH, OW, Cp, len(comp["nodes"]),
                  Lout * 2, "OK" if ok_ref else "FAIL", nmis, max_ulp,
                  hashlib.md5(got).hexdigest()[:8]))
    return dict(name=c["name"], op=nd["op"], nodes=len(comp["nodes"]),
                nbytes=Lout * 2, pool_ref=ok_ref, importer_mism=nmis,
                max_ulp=max_ulp, md5=hashlib.md5(got).hexdigest(),
                fnv=fnv64(got), comp=comp, ref=ref, raw=raw, Lout=Lout)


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


def preflight_plan(plan_path, verbose=True):
    r = subprocess.run([sys.executable, PREFLIGHT, plan_path, "--allow-waiver", "--summary"],
                       capture_output=True, text=True)
    if verbose:
        for l in (r.stdout.strip().splitlines() + r.stderr.strip().splitlines()):
            print("    preflight:", l)
    return r.returncode == 0


def ensure_device_dir():
    r = adb("get-state", check=False)
    if r.stdout.strip() != "device":
        print("device not available:", r.stdout.strip(), r.stderr.strip())
        return False
    adb("shell", "mkdir -p " + DEV_DIR, check=False)
    adb("push", RUNNER, DEV_DIR + "/xmnpu_kgraph_run", check=False)
    for p in ELFS:
        adb("push", p, DEV_DIR + "/" + os.path.basename(p), check=False)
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
    # push directory contents (plan + all input bins) in one adb command
    adb("push", d + "/.", rem + "/", check=False)
    args = ["--plan", "plan.xkg", "--elf-dir", ".."]
    for n, _ in infiles:
        args += ["--in-file", "%s:%s.bin" % (n, n)]
    out_name = "y"
    args += ["--out-file", "%s:out_%s.bin" % (out_name, out_name)]
    sh = ('su -c "{ flock -x 0; cd %s && LD_LIBRARY_PATH=/data/local/tmp/fsr4_npu:/vendor/lib64:/system/lib64 '
          'timeout 90 ../xmnpu_kgraph_run %s; } 0< %s"' % (rem, " ".join(args), DEV_LOCK))
    t0 = time.monotonic()
    r = adb("shell", sh, check=False, timeout=150)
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
    exp = res["ref"]
    g = got[:L]
    ok = (g == exp)
    md5 = hashlib.md5(g).hexdigest()
    fv = fnv64(g)
    print("  [%s] DEVICE %s bytes=%d time=%.2fs md5=%s fnv64=%s" % (
        name, "PASS" if ok else "FAIL", L, dt, md5, fv))
    if not ok:
        ng = min(len(g), len(exp))
        nd = sum(1 for a, b in zip(g[:ng], exp[:ng]) if a != b)
        print("    ndiff=%d/%d gotlen=%d explen=%d" % (nd, ng, len(g), len(exp)))
        ga = np.frombuffer(g, dtype=np.uint8)
        ea = np.frombuffer(exp, dtype=np.uint8)
        idx = np.flatnonzero(ga[:ng] != ea[:ng])[:8]
        print("    first diff:", [(int(i), int(ga[i]), int(ea[i])) for i in idx])
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--local-only", action="store_true")
    ap.add_argument("--verify", action="store_true", help="device tests (flock+timeout)")
    ap.add_argument("--only", default=None)
    args = ap.parse_args()
    cases = make_cases()
    if args.only:
        cases = [c for c in cases if args.only in c["name"]]
    results = {}
    all_ok = True
    print("== local pool tests (%d cases) ==" % len(cases))
    for c in cases:
        r = run_local_case(c)
        results[c["name"]] = r
        if not r["pool_ref"]:
            all_ok = False
    if args.local_only or not args.verify:
        print("LOCAL %s (%d cases)" % ("PASS" if all_ok else "FAIL", len(cases)))
        return 0 if all_ok else 1
    dev_cases = [c for c in cases if c["device"]]
    if not dev_cases:
        print("no device cases selected")
        return 1
    if not ensure_device_dir():
        return 2
    shutil.rmtree(TMP, ignore_errors=True)
    os.makedirs(TMP)
    print("== device pool tests (%d cases) ==" % len(dev_cases))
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
