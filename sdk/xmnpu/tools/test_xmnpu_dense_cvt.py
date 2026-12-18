#!/usr/bin/env python3
"""Device/CPU test for dense CVT tile kernels (kc-dense-cvt).

Covers:
  * tools/xmnpu_kernels_dense.py selftest (ELF contains 5 kernels)
  * tools/xmnpu_dense.py pure-python reference vs numpy
  * graph compiler dense_* nodes (compile_graph + interpret) local checks
  * device byte-exact compare via tools/npu/out/xmnpu_kgraph_run
    (flock /data/local/tmp/fsr4_npu/.devlock, adb serial from env)

Usage:
  tools/mlvenv/bin/python tools/test_xmnpu_dense_cvt.py --selftest
  tools/mlvenv/bin/python tools/test_xmnpu_dense_cvt.py --local-only
  tools/mlvenv/bin/python tools/test_xmnpu_dense_cvt.py [--verify] [--only SUBSTR]
  tools/mlvenv/bin/python tools/test_xmnpu_dense_cvt.py --build
"""
import argparse
import hashlib
import os
import shutil
import subprocess
import sys

import numpy as np

WS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(WS, "tools"))
import xmnpu_kernels_dense as KD
import xmnpu_dense as DN
import xmnpu_graph_compiler as GC
import xmnpu_quant_stock_ops as SQ

ADB = os.environ.get("ADB", "/usr/bin/adb")
SERIAL = os.environ.get("SERIAL", "192.168.233.158:5555")
RUNNER = os.path.join(WS, "tools/npu/out/xmnpu_kgraph_run")
DEV_DIR = "/data/local/tmp/fsr4_npu/xmnpu/densecvt"
DEV_LOCK = "/data/local/tmp/fsr4_npu/.devlock"
TMP = "/tmp/xmnpu_dense_cvt"


def ensure_elf():
    path, data = KD.write_elf()
    return path, data


def numpy_ref(op, raw, n_elems):
    spec = DN.DENSE_CVT_OPS[op]
    need = n_elems * spec["in_elem"]
    raw = (raw + b"\x00" * need)[:need]
    if spec["in_kind"] == "f16":
        a = np.frombuffer(raw, dtype="<f2").astype(np.float32)
    elif spec["in_kind"] == "f32":
        a = np.frombuffer(raw, dtype="<f4")
    elif spec["in_kind"] == "i8":
        a = np.frombuffer(raw, dtype=np.int8).astype(np.float32)
    else:
        a = np.frombuffer(raw, dtype=np.uint8).astype(np.float32)
    if spec["out_kind"] == "f16":
        with np.errstate(over="ignore"):
            return a.astype("<f2").tobytes()
    if spec["out_kind"] == "f32":
        return a.astype("<f4").tobytes()
    return a.astype("<f2").tobytes()


def numpy_chain(ir):
    env = {}
    for it in ir["inputs"]:
        env[it["name"]] = bytes.fromhex(it["init"][4:])
    for nd in ir["nodes"]:
        op = nd["op"]
        if op in GC.STOCK_QUANT_OPS:
            q = GC._stock_quant_spec(nd)
            raw = env[nd["in"][0]]
            n = q["n"]
            x = np.frombuffer(raw[:n * GC._Q_SZ[q["in_dt"]]],
                              dtype="<f2" if q["in_dt"] == "f16" else "<f4")
            y = SQ.quant_ref(x, float(nd.get("scale", 1.0)), int(nd.get("zp", 0)),
                             q["out_dt"], q["in_dt"], q["scale_dt"])
            env[nd["out"]] = y.tobytes()
            continue
        spec = DN.DENSE_CVT_OPS[op]
        L = int(nd.get("len", DN.DENSE_TILE))
        R = max(1, (L + DN.DENSE_TILE - 1) // DN.DENSE_TILE)
        N = R * DN.DENSE_TILE
        raw = env[nd["in"][0]]
        env[nd["out"]] = numpy_ref(op, raw, N)
    return env


def make_f16_bytes(vals):
    return np.asarray(vals, dtype="<f2").tobytes()


def make_cases():
    rng = np.random.default_rng(20261218)
    specials = np.array([0.0, -0.0, 1.0, -1.0, np.inf, -np.inf, 65504.0, -65504.0,
                         5.960464477539063e-08, -5.960464477539063e-08, 0.1, -0.1,
                         0.00048828125, -0.00048828125], dtype=np.float16)

    def f16_data(n):
        if n <= len(specials):
            return make_f16_bytes(specials[:n])
        r = rng.uniform(-4.0, 4.0, size=n - len(specials)).astype(np.float16)
        return make_f16_bytes(np.concatenate([specials, r]))

    def u8_data(n):
        base = (np.arange(n) * 37 + 11) & 0xFF
        return base.astype(np.uint8).tobytes()

    def i8_data(n):
        v = (np.arange(n) * 53 + 7) % 256
        v = np.where(v > 127, v - 256, v).astype(np.int8)
        v[:4] = np.array([-128, 127, 0, -1], dtype=np.int8)
        return v.tobytes()

    cases = []

    def add_single(name, op, raw, length=None):
        spec = DN.DENSE_CVT_OPS[op]
        if length is None:
            n = len(raw) // spec["in_elem"]
        else:
            n = length
        ir = {"inputs": [{"name": "x", "bytes": len(raw), "init": "hex:" + raw.hex()}],
              "nodes": [{"op": op, "in": ["x"], "out": "y", "len": n}],
              "outputs": ["y"]}
        cases.append((name, ir))

    add_single("f16_f32_512", "dense_f16_f32", f16_data(512))
    add_single("f16_f32_300", "dense_f16_f32", f16_data(300), length=300)
    add_single("f16_f32_1024", "dense_f16_f32", f16_data(1024))
    add_single("s8_f32_512", "dense_s8_f32", i8_data(512))
    add_single("i8_f32_alias_512", "dense_i8_f32", i8_data(512))
    add_single("s8_f32_300", "dense_i8_f32", i8_data(300), length=300)
    add_single("u8_f32_512", "dense_u8_f32", u8_data(512))
    add_single("s8_f16_512", "dense_s8_f16", i8_data(512))
    add_single("u8_f16_512", "dense_u8_f16", u8_data(512))
    add_single("u8_f16_1024", "dense_u8_f16", u8_data(1024))
    add_single("u8_f32_2048", "dense_u8_f32", u8_data(2048))
    add_single("s8_f32_sha", "dense_s8_f32", hashlib.sha512(b"xmnpu-dense").digest() * 8)

    # chain: u8 -> f16 -> f32 (two kernels from dense_cvt.elf in one plan)
    raw = u8_data(1024)
    ir = {"inputs": [{"name": "x", "bytes": len(raw), "init": "hex:" + raw.hex()}],
          "nodes": [
              {"op": "dense_u8_f16", "in": ["x"], "out": "mid", "len": 1024},
              {"op": "dense_f16_f32", "in": ["mid"], "out": "y", "len": 1024},
          ],
          "outputs": ["mid", "y"]}
    cases.append(("chain_u8_f16_f32", ir))

    # chain with alias & short len: s8 -> f16 (256) -> f32 (256)
    raw = i8_data(256)
    ir = {"inputs": [{"name": "x", "bytes": len(raw), "init": "hex:" + raw.hex()}],
          "nodes": [
              {"op": "dense_cvt_i8_f16", "in": ["x"], "out": "mid", "len": 256},
              {"op": "dense_s8_f32", "in": ["mid"], "out": "y", "len": 256},
          ],
          "outputs": ["mid", "y"]}
    cases.append(("chain_s8_f16_f32_256", ir))

    # stock dense quant nodes (kc-conv Quant_*_Gen kernels, quant.elf):
    def add_sq(name, in_dt, out_dt, raw, **kw):
        n = len(raw) // (2 if in_dt == "f16" else 4)
        node = {"op": "stock_quant_%s_%s" % (in_dt, out_dt),
                "in": ["x"], "out": "y"}
        node.update(kw)
        node.setdefault("len", n)
        ir = {"inputs": [{"name": "x", "bytes": len(raw), "init": "hex:" + raw.hex()}],
              "nodes": [node], "outputs": ["y"]}
        cases.append((name, ir))

    def f32_data(n):
        return rng.uniform(-4.0, 4.0, size=n).astype("<f4").tobytes()

    # dense f32 -> f16 (task kc-dense-f16; RNE conversion, overflow -> inf)
    add_single("f32_f16_512", "dense_f32_f16", f32_data(512))
    add_single("f32_f16_300", "dense_f32_f16", f32_data(300), length=300)
    add_single("f32_f16_1024", "dense_f32_f16", f32_data(1024))
    add_single("f32_f16_sha", "dense_f32_f16",
               hashlib.sha512(b"xmnpu-dense-f32-f16").digest() * 4)
    v = np.array([0.0, -0.0, 1.0, -1.0, np.inf, -np.inf, 65504.0, -65504.0,
                  65519.0, 65520.0, 70000.0, -70000.0,
                  5.960464477539063e-08, -5.960464477539063e-08,
                  1e-40, -1e-40, 0.1, -0.1, np.nan], dtype=np.float32)
    v = np.concatenate([v, rng.uniform(-70000, 70000, 512 - len(v)).astype(np.float32)])
    add_single("f32_f16_specials", "dense_f32_f16", v.astype("<f4").tobytes())

    # chain: f32 -> f16 -> f32 (two kernels from dense_cvt.elf in one plan)
    raw = f32_data(1024)
    ir = {"inputs": [{"name": "x", "bytes": len(raw), "init": "hex:" + raw.hex()}],
          "nodes": [
              {"op": "dense_f32_f16", "in": ["x"], "out": "mid", "len": 1024},
              {"op": "dense_f16_f32", "in": ["mid"], "out": "y", "len": 1024},
          ],
          "outputs": ["mid", "y"]}
    cases.append(("chain_f32_f16_f32", ir))

    def f16_finite(n):
        # stock quant reference (kc-conv quant_ref) saturates finite values;
        # +-inf would map through numpy int64 cast differently on host/device.
        a = np.frombuffer(f16_data(n), dtype="<f2").copy()
        a[np.isposinf(a)] = np.float16(2.5)
        a[np.isneginf(a)] = np.float16(-2.5)
        return a.tobytes()

    add_sq("sq_f16_i8_512", "f16", "i8", f16_finite(512), scale=0.5, zp=0)
    add_sq("sq_f16_i8_W8R4", "f16", "i8", f16_finite(32), W=8, R=4, len=32,
           scale=0.37, zp=-5)
    add_sq("sq_f16_u8_300", "f16", "u8", f16_finite(300), len=300,
           scale=0.3333, zp=128)
    add_sq("sq_f16_i16_W8R8", "f16", "i16", f16_finite(64), W=8, R=8,
           scale=0.01, zp=-1000)
    add_sq("sq_f16_u8_f32scale_256", "f16", "u8", f16_finite(256), len=256,
           scale_dtype="f32", scale=0.3, zp=7)
    add_sq("sq_f32_i8_512", "f32", "i8", f32_data(512), scale=0.25, zp=3)
    add_sq("sq_f32_u16_W16R2", "f32", "u16", f32_data(32), W=16, R=2,
           scale=0.5, zp=1000)
    add_sq("sq_f16_i8_sha", "f16", "i8",
           hashlib.sha512(b"xmnpu-sq").digest() * 16, scale=0.0625, zp=12)

    # chains: stock_quant f16->i8 -> dense_s8_f32 (512 elems)
    raw = f16_finite(512)
    ir = {"inputs": [{"name": "x", "bytes": len(raw), "init": "hex:" + raw.hex()}],
          "nodes": [
              {"op": "stock_quant_f16_i8", "in": ["x"], "out": "mid",
               "len": 512, "scale": 0.5, "zp": 0},
              {"op": "dense_s8_f32", "in": ["mid"], "out": "y", "len": 512},
          ],
          "outputs": ["mid", "y"]}
    cases.append(("chain_sq_f16_i8_dense_f32", ir))

    # chain: dense_f16_f32 -> stock_quant_f32_i8
    raw = f16_data(512)
    ir = {"inputs": [{"name": "x", "bytes": len(raw), "init": "hex:" + raw.hex()}],
          "nodes": [
              {"op": "dense_f16_f32", "in": ["x"], "out": "mid", "len": 512},
              {"op": "stock_quant_f32_i8", "in": ["mid"], "out": "y",
               "len": 512, "scale": 0.25, "zp": 3},
          ],
          "outputs": ["mid", "y"]}
    cases.append(("chain_dense_f32_sq_i8", ir))
    return cases


def selftest_cpu(cases):
    # 1) module selftests
    KD._selftest()
    # pure python ref vs numpy for all ops on random bytes
    rng = np.random.default_rng(7)
    a8 = rng.integers(0, 256, size=512, dtype=np.uint8).tobytes()
    a16 = rng.uniform(-10, 10, size=512).astype(np.float16).tobytes()
    for op in DN.DENSE_CANONICAL:
        spec = DN.DENSE_CVT_OPS[op]
        src = a16 if spec["in_kind"] == "f16" else a8
        got = DN.dense_ref(op, src, 512)
        exp = numpy_ref(op, src, 512)
        assert got == exp, "dense_ref vs numpy mismatch op=%s" % op
    print("dense_ref vs numpy: OK (%d canonical ops)" % len(DN.DENSE_CANONICAL))

    # 2) compile_graph / interpret local checks
    for name, ir in cases:
        c = GC.compile_graph(ir)
        env = GC.interpret(ir, c)
        nenv = numpy_chain(ir)
        for on in ir["outputs"]:
            got = bytes(env[on])
            # numpy_chain outputs may be shorter than compiled buffer (tail 0x55)
            size = c["bufs"][on]["size"]
            exp = nenv[on] + b"\x55" * (size - len(nenv[on]))
            assert len(got) == size, (name, on, len(got), size)
            assert got == exp, "%s/%s: interpret != numpy_ref" % (name, on)
        # plan sanity
        assert ("node " in c["plan"]) and ("tma:x:" in c["plan"] or "tma:" in c["plan"])
        print("  local %-22s OK (bufs=%d nodes=%d) outputs=%s" % (
            name, len(c["bufs"]), len(c["nodes"]),
            {o: c["bufs"][o]["size"] for o in ir["outputs"]}))


def adb(*a, check=True):
    r = subprocess.run([ADB, "-s", SERIAL, *a], capture_output=True, text=True)
    if check and r.returncode != 0:
        print("ADB FAIL", a, r.stdout[-400:], r.stderr[-400:])
    return r


def emit_in_files(c, d):
    written = []
    for name, b in c["bufs"].items():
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


def run_case(name, ir, tmp, dev=True):
    d = os.path.join(tmp, name)
    os.makedirs(d, exist_ok=True)
    c = GC.compile_graph(ir)
    env = GC.interpret(ir, c)
    exp = {n: bytes(env[n]) for n in ir["outputs"]}
    open(os.path.join(d, "plan.xkg"), "w").write(c["plan"])
    infiles = emit_in_files(c, d)
    if not dev:
        return True
    rem = DEV_DIR + "/" + name
    adb("shell", "mkdir -p " + rem, check=False)
    adb("push", os.path.join(d, "plan.xkg"), rem + "/plan.xkg")
    args = []
    for n, p in infiles:
        adb("push", p, rem + "/" + n + ".bin")
        args += ["--in-file", "%s:%s.bin" % (n, n)]
    for n in ir["outputs"]:
        args += ["--out-file", "%s:out_%s.bin" % (n, n)]
    sh = ('su -c "{ flock -x 0; cd %s && LD_LIBRARY_PATH=/data/local/tmp/fsr4_npu:/vendor/lib64:/system/lib64 '
          'timeout 20 ../xmnpu_kgraph_run --plan plan.xkg --elf-dir .. %s; } 0< %s"'
          % (rem, " ".join(args), DEV_LOCK))
    r = adb("shell", sh, check=False)
    lines = [l for l in (r.stdout + r.stderr).splitlines() if l.strip()]
    ok = True
    for n in ir["outputs"]:
        gotp = os.path.join(d, "out_%s.bin" % n)
        if os.path.exists(gotp):
            os.remove(gotp)
        adb("pull", rem + "/out_%s.bin" % n, gotp, check=False)
        if not os.path.exists(gotp):
            print("  [%s] %s FAIL no out_%s.bin" % (name, n, n))
            ok = False
            continue
        got = open(gotp, "rb").read()
        e = exp[n]
        if got == e:
            print("  [%s] %s PASS (%d B)" % (name, n, len(got)))
        else:
            ok = False
            ng = min(len(got), len(e))
            nd = sum(1 for a, b in zip(got[:ng], e[:ng]) if a != b)
            print("  [%s] %s FAIL len got=%d exp=%d ndiff=%d/%d" % (
                name, n, len(got), len(e), nd, ng))
            ga = np.frombuffer(got, dtype=np.uint8)
            ea = np.frombuffer(e, dtype=np.uint8)
            idx = np.flatnonzero(ga[:ng] != ea[:ng])[:8]
            print("    first diff:", [(int(i), int(ga[i]), int(ea[i])) for i in idx])
            print("    got head:", got[:32].hex())
            print("    exp head:", e[:32].hex())
    if not ok:
        print("  device rc=%d" % r.returncode)
        for l in lines[:25]:
            print("   |", l)
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true", help="CPU-only tests")
    ap.add_argument("--local-only", action="store_true")
    ap.add_argument("--verify", action="store_true", help="device byte-exact tests")
    ap.add_argument("--build", action="store_true", help="build dense_cvt.elf only")
    ap.add_argument("--only", default=None)
    a = ap.parse_args()
    path, data = ensure_elf()
    print("ELF %s (%d B md5 %s)" % (path, len(data), hashlib.md5(data).hexdigest()))
    if a.build:
        return 0
    cases = make_cases()
    if a.only:
        cases = [c for c in cases if a.only in c[0]]
    selftest_cpu(cases)
    if a.selftest or a.local_only:
        return 0
    # default / --verify: device
    shutil.rmtree(TMP, ignore_errors=True)
    os.makedirs(TMP)
    adb("shell", "mkdir -p " + DEV_DIR, check=False)
    adb("push", RUNNER, DEV_DIR + "/xmnpu_kgraph_run")
    adb("push", path, DEV_DIR + "/" + DN.DENSE_ELF)
    qelf = os.path.join(WS, "artifacts/xmnpu/quantraw/quant.elf")
    if any(nd["op"] in GC.STOCK_QUANT_OPS for _, ir in cases for nd in ir["nodes"]):
        if not os.path.exists(qelf):
            print("missing stock quant ELF:", qelf)
            return 1
        adb("push", qelf, DEV_DIR + "/quant.elf")
    ok = 0
    for name, ir in cases:
        if run_case(name, ir, TMP, dev=True):
            ok += 1
    print("RESULT %d/%d" % (ok, len(cases)))
    return 0 if ok == len(cases) else 1


if __name__ == "__main__":
    sys.exit(main())
