#!/usr/bin/env python3
"""Graph-level test for elem_affine_f32 / elem_mul_f32 nodes (kc-elem, task-11).

Covers:
  * xmnpu_graph_compiler.py elem node registration: compile_graph + interpret
  * independent numpy reference (f32 RNE per-op, no KE/GC reference reuse)
  * ELF convention: canonical configs -> prebuilt elem.elf; any other config ->
    per-graph elem_<md5[:8]>.elf (elem_elf_bytes / write_elem_elf)
  * i8 residual add + ReLU + requant (C=16, 64x40: R=2560, W=16, len=40960)
  * per-channel "two halves" grouped quant: y = (af+bf) * mvec[c], quant(scale=1)
  * unary default-b (b omitted -> zero buffer), canonical configs
  * direct f32 affine+mul, non-canonical configs, tail len not multiple of 512
  * device byte-exact via tools/npu/out/xmnpu_kgraph_run (flock .devlock)

Usage:
  tools/mlvenv/bin/python tools/test_xmnpu_elem_graph.py --selftest
  tools/mlvenv/bin/python tools/test_xmnpu_elem_graph.py --local-only
  tools/mlvenv/bin/python tools/test_xmnpu_elem_graph.py                    # 默认仅本地
  tools/mlvenv/bin/python tools/test_xmnpu_elem_graph.py --verify|--device [--only SUBSTR]  # 真机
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
import xmnpu_kernels_elem as KE
import xmnpu_dense as DN
import xmnpu_graph_compiler as GC
import xmnpu_quant_stock_ops as SQ

ADB = os.environ.get("ADB", "/usr/bin/adb")
SERIAL = os.environ.get("SERIAL", "192.168.233.158:5555")
RUNNER = os.path.join(WS, "tools/npu/out/xmnpu_kgraph_run")
DEV_DIR = "/data/local/tmp/fsr4_npu/xmnpu/elemgraph"
DEV_LOCK = "/data/local/tmp/fsr4_npu/.devlock"
TMP = "/tmp/xmnpu_elem_graph"
TILE = 512


# ---------------------------------------------------------------------------
# Independent numpy reference (does NOT call GC.elem_ref / KE.norm_cfg)
# ---------------------------------------------------------------------------
def ref_elem(nd, raw_a, raw_b):
    op = nd["op"]
    L = int(nd.get("len", TILE))
    R = max(1, (L + TILE - 1) // TILE)
    N = R * TILE
    a = np.frombuffer(bytes(raw_a)[:N * 4].ljust(N * 4, b"\x00"), dtype="<f4")
    if raw_b is None:
        b = np.zeros(N, dtype=np.float32)
    else:
        b = np.frombuffer(bytes(raw_b)[:N * 4].ljust(N * 4, b"\x00"), dtype="<f4")
    bias = np.float32(nd.get("bias", 0.0))
    if op == "elem_mul_f32":
        s = (a * b).astype(np.float32) + bias
    else:
        ka = np.float32(nd.get("ka", 1.0))
        kb = np.float32(nd.get("kb", 0.0))
        t1 = (a * ka).astype(np.float32)
        t2 = (b * kb).astype(np.float32)
        s = (t1 + t2).astype(np.float32) + bias
    lo = np.float32(nd.get("lo", float("-inf")))
    hi = np.float32(nd.get("hi", float("inf")))
    y = np.minimum(np.maximum(s, lo), hi).astype("<f4")
    return y.tobytes()


def ref_dense(nd, raw_in):
    spec = DN.DENSE_CVT_OPS[nd["op"]]
    L = int(nd.get("len", TILE))
    R = max(1, (L + TILE - 1) // TILE)
    N = R * TILE
    need = N * spec["in_elem"]
    raw = bytes(raw_in)[:need].ljust(need, b"\x00")
    if spec["in_kind"] == "f16":
        x = np.frombuffer(raw, dtype="<f2").astype(np.float32)
    elif spec["in_kind"] == "i8":
        x = np.frombuffer(raw, dtype=np.int8).astype(np.float32)
    else:
        x = np.frombuffer(raw, dtype=np.uint8).astype(np.float32)
    if spec["out_kind"] == "f32":
        return x.astype("<f4").tobytes()
    return x.astype("<f2").tobytes()


def ref_stock_quant(nd, raw_in):
    q = GC._stock_quant_spec(nd)
    n = q["n"]
    in_elem = 2 if q["in_dt"] == "f16" else 4
    raw = bytes(raw_in)[:n * in_elem].ljust(n * in_elem, b"\x00")
    x = np.frombuffer(raw, dtype="<f2" if q["in_dt"] == "f16" else "<f4")
    y = SQ.quant_ref(x, float(nd.get("scale", 1.0)), int(nd.get("zp", 0)),
                     q["out_dt"], q["in_dt"], q["scale_dt"])
    return y.tobytes()


def ref_chain(ir):
    """Independent expected logical bytes per produced buffer (no gcompiler path)."""
    env = {}

    def get(name, need):
        raw = env.get(name)
        if raw is None:
            raise SystemExit("ref_chain: unknown buffer %r" % name)
        return bytes(raw)[:need].ljust(need, b"\x00")

    for it in ir["inputs"]:
        init = it.get("init", "in")
        if not init.startswith("hex:"):
            raise SystemExit("ref_chain: input %s needs hex init" % it["name"])
        env[it["name"]] = bytes.fromhex(init[4:])
    for nd in ir["nodes"]:
        op = nd["op"]
        if op in ("elem_affine_f32", "elem_mul_f32"):
            L = int(nd.get("len", TILE))
            N = max(1, (L + TILE - 1) // TILE) * TILE
            a = nd.get("a") or nd["in"][0]
            b = nd.get("b")
            if b is None and len(nd.get("in", [])) > 1:
                b = nd["in"][1]
            raw_a = get(a, N * 4)
            raw_b = None if b is None else get(b, N * 4)
            env[nd["out"]] = ref_elem(nd, raw_a, raw_b)
        elif op in DN.DENSE_CVT_OPS:
            env[nd["out"]] = ref_dense(nd, get(nd["in"][0], int(nd.get("len", TILE)) * 4))
        elif op in GC.STOCK_QUANT_OPS:
            env[nd["out"]] = ref_stock_quant(nd, get(nd["in"][0], int(nd.get("len", 1)) * 4))
        else:
            raise SystemExit("ref_chain: unsupported op %r" % op)
    return env


# ---------------------------------------------------------------------------
# Cases
# ---------------------------------------------------------------------------
def make_i8(rng, n, seed_off=0):
    v = rng.integers(-128, 128, size=n, dtype=np.int16).astype(np.int8)
    sp = np.array([-128, 127, 0, -1, 1, 64, -64, 127], dtype=np.int8)
    v[:len(sp)] = sp
    v = np.roll(v, seed_off)
    return v.tobytes()


def make_f32(rng, n, lo=-6.0, hi=6.0):
    v = rng.uniform(lo, hi, size=n).astype(np.float32)
    sp = np.array([0.0, -0.0, 1.0, -1.0, 0.5, -0.5, 3.5, -3.5], dtype=np.float32)
    v[:len(sp)] = sp[:min(len(sp), n)]
    return v.astype("<f4").tobytes()


def make_cases():
    rng = np.random.default_rng(20261218)
    cases = []

    # 1. C=16 i8 residual add + ReLU + requant, 64x40 (R=2560, W=16, len=40960)
    #    ka=1,kb=1,bias=0,lo=0,hi=inf -> NOT canonical -> elem_<hash>.elf
    n = 40960
    a8 = make_i8(rng, n, 0)
    b8 = make_i8(rng, n, 17)
    cases.append(("resadd_relu_C16_64x40", {
        "inputs": [
            {"name": "a8", "bytes": n, "init": "hex:" + a8.hex()},
            {"name": "b8", "bytes": n, "init": "hex:" + b8.hex()},
        ],
        "nodes": [
            {"op": "dense_s8_f32", "in": ["a8"], "out": "af", "len": n},
            {"op": "dense_s8_f32", "in": ["b8"], "out": "bf", "len": n},
            {"op": "elem_affine_f32", "a": "af", "b": "bf", "out": "y", "len": n,
             "ka": 1.0, "kb": 1.0, "bias": 0.0, "lo": 0.0, "hi": float("inf")},
            {"op": "stock_quant_f32_i8", "in": ["y"], "out": "q", "len": n,
             "W": 16, "R": 2560, "scale": 0.05, "zp": 0},
        ],
        "outputs": ["y", "q"],
    }))

    # 2. per-channel two halves (C=16, 64x40): mvec[c] = 1/scale, scale0=0.04
    #    (channels 0..7), scale1=0.09 (channels 8..15), layout channel-last;
    #    canonical add + canonical mul -> prebuilt elem.elf; quant scale=1, zp=0
    mvec = np.empty(n, dtype=np.float32)
    for i in range(n):
        c = i % 16
        mvec[i] = np.float32(1.0) / np.float32(0.04 if c < 8 else 0.09)
    mv = mvec.astype("<f4").tobytes()
    cases.append(("pc_twohalf_C16_64x40", {
        "inputs": [
            {"name": "a8", "bytes": n, "init": "hex:" + a8.hex()},
            {"name": "b8", "bytes": n, "init": "hex:" + b8.hex()},
            {"name": "mvec", "bytes": len(mv), "init": "hex:" + mv.hex()},
        ],
        "nodes": [
            {"op": "dense_s8_f32", "in": ["a8"], "out": "af", "len": n},
            {"op": "dense_s8_f32", "in": ["b8"], "out": "bf", "len": n},
            {"op": "elem_affine_f32", "a": "af", "b": "bf", "out": "y", "len": n,
             "ka": 1.0, "kb": 1.0, "bias": 0.0, "lo": float("-inf"), "hi": float("inf")},
            {"op": "elem_mul_f32", "a": "y", "b": "mvec", "out": "ym", "len": n,
             "bias": 0.0, "lo": float("-inf"), "hi": float("inf")},
            {"op": "stock_quant_f32_i8", "in": ["ym"], "out": "q", "len": n,
             "W": 16, "R": 2560, "scale": 1.0, "zp": 0},
        ],
        "outputs": ["ym", "q"],
    }))

    # 3. unary default b (b omitted -> zero buffer), canonical relu; 10240 f32
    n3 = 10240
    a3 = make_i8(rng, n3, 5)
    cases.append(("unary_relu_default_b", {
        "inputs": [{"name": "a8", "bytes": n3, "init": "hex:" + a3.hex()}],
        "nodes": [
            {"op": "dense_s8_f32", "in": ["a8"], "out": "af", "len": n3},
            {"op": "elem_affine_f32", "a": "af", "out": "y", "len": n3,
             "ka": 1.0, "kb": 0.0, "bias": 0.0, "lo": 0.0, "hi": float("inf")},
            {"op": "stock_quant_f32_i8", "in": ["y"], "out": "q", "len": n3,
             "W": 16, "R": 640, "scale": 1.0, "zp": 0},
        ],
        "outputs": ["y", "q"],
    }))

    # 4. direct f32: non-canonical affine -> non-canonical mul (two kernels in
    #    one per-graph ELF); 2048 elements (R=4)
    n4 = 2048
    a4 = make_f32(rng, n4, -6.0, 6.0)
    b4 = make_f32(rng, n4, -4.0, 4.0)
    cases.append(("affine_mul_direct_f32", {
        "inputs": [
            {"name": "af", "bytes": len(a4), "init": "hex:" + a4.hex()},
            {"name": "bf", "bytes": len(b4), "init": "hex:" + b4.hex()},
        ],
        "nodes": [
            {"op": "elem_affine_f32", "a": "af", "b": "bf", "out": "y", "len": n4,
             "ka": 0.37, "kb": -1.25, "bias": 2.5, "lo": -3.0, "hi": 7.0},
            {"op": "elem_mul_f32", "a": "y", "b": "bf", "out": "z", "len": n4,
             "bias": 0.5, "lo": -2.0, "hi": 2.0},
        ],
        "outputs": ["y", "z"],
    }))

    # 5. canonical clamp_relu6 (ka=1,kb=0,bias=0,lo=0,hi=6) on f32, 1536 elems
    n5 = 1536
    a5 = make_f32(rng, n5, -2.0, 10.0)
    cases.append(("clamp_relu6_f32", {
        "inputs": [{"name": "af", "bytes": len(a5), "init": "hex:" + a5.hex()}],
        "nodes": [
            {"op": "elem_affine_f32", "a": "af", "out": "y", "len": n5,
             "ka": 1.0, "kb": 0.0, "bias": 0.0, "lo": 0.0, "hi": 6.0},
        ],
        "outputs": ["y"],
    }))

    # 6. tail: len=1000 (N=1024, padded zeros) non-canonical affine, f32 in/out
    n6 = 1000
    a6 = make_f32(rng, n6, -2.0, 3.0)
    b6 = make_f32(rng, n6, -2.0, 3.0)
    cases.append(("tail_len1000", {
        "inputs": [
            {"name": "af", "bytes": len(a6), "init": "hex:" + a6.hex()},
            {"name": "bf", "bytes": len(b6), "init": "hex:" + b6.hex()},
        ],
        "nodes": [
            {"op": "elem_affine_f32", "a": "af", "b": "bf", "out": "y", "len": n6,
             "ka": 0.5, "kb": 0.25, "bias": 0.75, "lo": -1.0, "hi": 2.0},
        ],
        "outputs": ["y"],
    }))

    # 7. two nodes with the same non-canonical config (graph ELF dedupe)
    n7 = 1024
    a7 = make_f32(rng, n7, -3.0, 3.0)
    cases.append(("same_cfg_twice", {
        "inputs": [{"name": "af", "bytes": len(a7), "init": "hex:" + a7.hex()}],
        "nodes": [
            {"op": "elem_affine_f32", "a": "af", "out": "t", "len": n7,
             "ka": 0.5, "kb": -0.5, "bias": 1.0, "lo": -2.0, "hi": 2.0},
            {"op": "elem_affine_f32", "a": "t", "out": "z", "len": n7,
             "ka": 0.5, "kb": -0.5, "bias": 1.0, "lo": -2.0, "hi": 2.0},
        ],
        "outputs": ["z"],
    }))
    return cases


def expected_full(ir, c):
    raw = ref_chain(ir)
    exp = {}
    for n in ir["outputs"]:
        size = c["bufs"][n]["size"]
        if len(raw[n]) > size:
            raise SystemExit("ref %s len %d > buffer size %d" % (n, len(raw[n]), size))
        exp[n] = raw[n] + b"\x55" * (size - len(raw[n]))
    return exp


# ---------------------------------------------------------------------------
# CPU selftest
# ---------------------------------------------------------------------------
def ensure_canonical_elf():
    data = KE.build_elf_bytes()
    if not (os.path.exists(KE.ELF_PATH) and open(KE.ELF_PATH, "rb").read() == data):
        KE.write_elf(KE.ELF_PATH, KE.CANONICAL_CONFIGS)
        data = open(KE.ELF_PATH, "rb").read()
    return KE.ELF_PATH, data


def expected_elf_name(c):
    names = set(c["elem_configs"])
    if not names:
        return None
    if names <= set(KE.CANONICAL_CONFIGS):
        return "elem.elf"
    h = hashlib.md5(",".join(sorted(names)).encode()).hexdigest()[:8]
    return "elem_%s.elf" % h


def selftest_cpu(cases):
    for name, ir in cases:
        c = GC.compile_graph(ir)
        env = GC.interpret(ir, c)
        exp = expected_full(ir, c)
        for n in ir["outputs"]:
            got = env[n].tobytes()
            assert got == exp[n], "%s/%s: interpret != independent ref (ndiff %d)" % (
                name, n, sum(1 for a, b in zip(got, exp[n]) if a != b))
        # elem_configs / ELF convention
        elem_nodes = [nd for nd in ir["nodes"] if nd["op"] in GC.ELEM_OPS]
        cfgs = {}
        for nd in elem_nodes:
            cfg = GC._elem_cfg_of(nd)
            cfgs[KE.kernel_name(cfg)] = cfg
        assert set(c["elem_configs"]) == set(cfgs), (name, c["elem_configs"], cfgs)
        ename = expected_elf_name(c)
        assert c["elem_elf"] == ename, (name, c["elem_elf"], ename)
        data = GC.elem_elf_bytes(c)
        if ename is None:
            assert data is None and GC.write_elem_elf(c, "/tmp/never") is None
        else:
            assert data is not None and data[:4] == b"\x7fELF"
            for kn in cfgs:
                assert kn.encode() in data, "%s: kernel %s missing from ELF" % (name, kn)
            # plan sanity: node line uses elem elf + kernel
            plan = c["plan"]
            for nd in elem_nodes:
                kn = KE.kernel_name(GC._elem_cfg_of(nd))
                assert kn in plan and ename in plan
                assert ("node n%d_%s %s %s" % (
                    ir["nodes"].index(nd), nd["op"], ename, kn)) in plan
        canonical_cases = ("pc_twohalf_C16_64x40", "unary_relu_default_b", "clamp_relu6_f32")
        if name in canonical_cases:
            assert ename == "elem.elf", (name, ename)
        else:
            assert ename is not None and ename.startswith("elem_") and ename != "elem.elf", name
        if name == "tail_len1000":
            y = np.frombuffer(exp["y"], dtype="<f4")
            assert np.all(y[1000:] == np.float32(0.75)), "tail pad mismatch"
        if name == "pc_twohalf_C16_64x40":
            # verify the two-half scale structure of the reference itself
            q = np.frombuffer(exp["q"], dtype=np.int8)
            assert q.min() <= -100 and q.max() >= 100, "two-half quant expected to saturate"
        print("  local %-24s OK (bufs=%d nodes=%d elem_elf=%s)" % (
            name, len(c["bufs"]), len(c["nodes"]), ename))


# ---------------------------------------------------------------------------
# Device
# ---------------------------------------------------------------------------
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


def run_case_device(name, ir, tmp):
    d = os.path.join(tmp, name)
    os.makedirs(d, exist_ok=True)
    c = GC.compile_graph(ir)
    exp = expected_full(ir, c)
    with open(os.path.join(d, "plan.xkg"), "w") as f:
        f.write(c["plan"])
    infiles = emit_in_files(c, d)
    # local ELF written for this graph (canonical: elem.elf; else elem_<hash>.elf)
    r = GC.write_elem_elf(c, d)
    ename = c["elem_elf"]
    if r is not None and ename != "elem.elf":
        adb("push", r[0], DEV_DIR + "/" + ename)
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
    ap.add_argument("--device", action="store_true", help="alias of --verify")
    ap.add_argument("--only", default=None)
    a = ap.parse_args()
    path, data = ensure_canonical_elf()
    print("ELF %s (%d B md5 %s)" % (path, len(data), hashlib.md5(data).hexdigest()))
    cases = make_cases()
    if a.only:
        cases = [c for c in cases if a.only in c[0]]
    if not cases:
        print("no cases matched")
        return 1
    selftest_cpu(cases)
    if a.selftest or a.local_only or not (a.verify or a.device):
        print("LOCAL OK %d/%d" % (len(cases), len(cases)))
        return 0
    # --verify / --device: 显式真机
    shutil.rmtree(TMP, ignore_errors=True)
    os.makedirs(TMP)
    adb("shell", "mkdir -p " + DEV_DIR, check=False)
    adb("push", RUNNER, DEV_DIR + "/xmnpu_kgraph_run")
    adb("shell", "chmod 755 " + DEV_DIR + "/xmnpu_kgraph_run", check=False)
    adb("push", path, DEV_DIR + "/" + KE.ELF_NAME)
    if any(nd["op"] in DN.DENSE_CVT_OPS for _, ir in cases for nd in ir["nodes"]):
        adb("push", os.path.join(WS, "artifacts/xmnpu/kernels/dense_cvt.elf"),
            DEV_DIR + "/dense_cvt.elf")
    if any(nd["op"] in GC.STOCK_QUANT_OPS for _, ir in cases for nd in ir["nodes"]):
        qelf = os.path.join(WS, "artifacts/xmnpu/quantraw/quant.elf")
        if not os.path.exists(qelf):
            print("missing stock quant ELF:", qelf)
            return 1
        adb("push", qelf, DEV_DIR + "/quant.elf")
    ok = 0
    for name, ir in cases:
        if run_case_device(name, ir, TMP):
            ok += 1
    print("RESULT %d/%d" % (ok, len(cases)))
    return 0 if ok == len(cases) else 1


if __name__ == "__main__":
    sys.exit(main())
