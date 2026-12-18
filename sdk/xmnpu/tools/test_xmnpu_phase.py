#!/usr/bin/env python3
"""Device/CPU test for 2x2 phase deinterleave/interleave tile kernels (kc-phase-io).

Covers:
  * tools/xmnpu_kernels_phase.py + tools/xmnpu_phase.py selftests (sim==ref)
  * graph compiler phase_deint_f16 / phase_int_f16 nodes (compile_graph +
    interpret) local checks against numpy reference
  * device byte-exact compare via tools/npu/out/xmnpu_kgraph_run
    (flock /data/local/tmp/fsr4_npu/.devlock, adb serial from env)

Usage:
  tools/mlvenv/bin/python tools/test_xmnpu_phase.py --selftest
  tools/mlvenv/bin/python tools/test_xmnpu_phase.py --local-only
  tools/mlvenv/bin/python tools/test_xmnpu_phase.py [--verify] [--only SUBSTR]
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
import xmnpu_kernels_phase as KB
import xmnpu_phase as PH
import xmnpu_graph_compiler as GC
import xmnpu_elf

ADB = os.environ.get("ADB", "/usr/bin/adb")
SERIAL = os.environ.get("SERIAL", "192.168.233.158:5555")
RUNNER = os.path.join(WS, "tools/npu/out/xmnpu_kgraph_run")
DEV_DIR = "/data/local/tmp/fsr4_npu/xmnpu/phase"
DEV_LOCK = "/data/local/tmp/fsr4_npu/.devlock"
TMP = "/tmp/xmnpu_phase_test"


def numpy_chain(ir):
    """numpy reference following phase nodes (mirrors GC.interpret usages)."""
    env = {}
    for it in ir["inputs"]:
        env[it["name"]] = bytes.fromhex(it["init"][4:])
    for nd in ir["nodes"]:
        op = nd["op"]
        if op not in PH.PHASE_OPS:
            raise SystemExit("numpy_chain: unsupported op %r" % op)
        ps = PH.phase_parse(op, nd)
        src = env[ps["in_name"]]
        raw = (src + b"\x00" * ps["nbytes"])[:ps["nbytes"]]
        env[ps["out"]] = PH.phase_ref(op, raw, ps["H"], ps["W"], ps["C"])
    return env


def make_cases():
    rng = np.random.default_rng(20261218)
    cases = []

    def raw_bytes(n):
        # 任意 16-bit 位型（含 NaN/Inf 位型）：phase 内核只做数据搬运，bit-exact
        return rng.integers(0, 65536, size=n, dtype=np.uint16).astype("<u2").tobytes()

    def add_single(name, op, H, W, C):
        raw = raw_bytes(H * W * C)
        ir = {"inputs": [{"name": "x", "bytes": len(raw), "init": "hex:" + raw.hex()}],
              "nodes": [{"op": op, "in": ["x"], "out": "y", "H": H, "W": W, "C": C}],
              "outputs": ["y"]}
        cases.append((name, ir))

    # deinterleave: 小形状 / 非 2 次幂 C / Rrow=512 / Rrow<512 部分 lane 掩码 /
    # Rrow>512 两 chunk (W*C=2048 上限)
    add_single("deint_2x4x1", "phase_deint_f16", 2, 4, 1)
    add_single("deint_4x8x4", "phase_deint_f16", 4, 8, 4)
    add_single("deint_6x12x5", "phase_deint_f16", 6, 12, 5)
    add_single("deint_8x16x8", "phase_deint_f16", 8, 16, 8)
    add_single("deint_4x64x16", "phase_deint_f16", 4, 64, 16)     # Rrow=512 整
    add_single("deint_2x126x8", "phase_deint_f16", 2, 126, 8)     # Rrow=504 掩码
    add_single("deint_6x100x5", "phase_deint_f16", 6, 100, 5)     # Rrow=250 掩码
    add_single("deint_8x100x3", "phase_deint_f16", 8, 100, 3)     # Rrow=150 掩码
    add_single("deint_2x128x4", "phase_deint_f16", 2, 128, 4)
    add_single("deint_2x1024x2", "phase_deint_f16", 2, 1024, 2)   # Rrow=1024 两 chunk
    add_single("deint_4x512x4", "phase_deint_f16", 4, 512, 4)     # 上限 W*C=2048
    add_single("deint_2x2x1000", "phase_deint_f16", 2, 2, 1000)   # 无效 lane pattern 越界 -> A mask
    add_single("deint_6x100x14", "phase_deint_f16", 6, 100, 14)   # Rrow=700 两 chunk
    add_single("deint_alias_phase_extract", "phase_extract_f16", 4, 8, 4)
    add_single("deint_alias_dense", "dense_phase_deint_f16", 4, 16, 8)
    add_single("deint_alias_2x2", "deinterleave_2x2_f16", 6, 12, 5)
    # interleave
    add_single("int_2x4x1", "phase_int_f16", 2, 4, 1)
    add_single("int_4x8x4", "phase_int_f16", 4, 8, 4)
    add_single("int_6x12x5", "phase_int_f16", 6, 12, 5)
    add_single("int_4x64x16", "phase_int_f16", 4, 64, 16)
    add_single("int_2x126x8", "phase_int_f16", 2, 126, 8)
    add_single("int_6x100x5", "phase_int_f16", 6, 100, 5)
    add_single("int_2x128x4", "phase_int_f16", 2, 128, 4)
    add_single("int_2x1024x2", "phase_int_f16", 2, 1024, 2)
    add_single("int_4x512x4", "phase_int_f16", 4, 512, 4)
    add_single("int_2x2x1000", "phase_int_f16", 2, 2, 1000)
    add_single("int_6x100x14", "phase_int_f16", 6, 100, 14)
    add_single("int_alias", "interleave_2x2_f16", 4, 8, 4)
    add_single("int_alias_dense", "dense_phase_int_f16", 4, 16, 8)

    # chain: deint -> int (roundtrip; both kernels in one per-graph ELF)
    for (H, W, C) in [(4, 8, 4), (6, 12, 5), (4, 64, 16), (2, 1024, 2), (2, 100, 7),
                      (6, 100, 14), (2, 2, 1000)]:
        raw = raw_bytes(H * W * C)
        ir = {"inputs": [{"name": "x", "bytes": len(raw), "init": "hex:" + raw.hex()}],
              "nodes": [
                  {"op": "phase_deint_f16", "in": ["x"], "out": "ph", "H": H, "W": W, "C": C},
                  {"op": "phase_int_f16", "in": ["ph"], "out": "y", "H": H, "W": W, "C": C},
              ],
              "outputs": ["ph", "y"]}
        cases.append(("chain_roundtrip_%dx%dx%d" % (H, W, C), ir))

    # chain: int -> deint (inverse order; per-graph ELF includes both dirs anyway)
    H, W, C = 8, 24, 6
    raw = raw_bytes(H * W * C)
    ir = {"inputs": [{"name": "x", "bytes": len(raw), "init": "hex:" + raw.hex()}],
          "nodes": [
              {"op": "phase_int_f16", "in": ["x"], "out": "im", "H": H, "W": W, "C": C},
              {"op": "phase_deint_f16", "in": ["im"], "out": "y", "H": H, "W": W, "C": C},
          ],
          "outputs": ["im", "y"]}
    cases.append(("chain_int_deint_%dx%dx%d" % (H, W, C), ir))
    return cases


def selftest_cpu(cases):
    KB._selftest()
    PH._selftest()
    # per-graph ELF checks
    checked = set()
    for name, ir in cases:
        c = GC.compile_graph(ir)
        env = GC.interpret(ir, c)
        nenv = numpy_chain(ir)
        for on in ir["outputs"]:
            got = bytes(env[on])
            size = c["bufs"][on]["size"]
            exp = nenv[on] + b"\x55" * (size - len(nenv[on]))
            assert len(got) == size, (name, on, len(got), size)
            assert got == exp, "%s/%s: interpret != numpy_ref" % (name, on)
        # roundtrip outputs must equal input raw
        if name.startswith("chain_roundtrip"):
            raw = bytes.fromhex(ir["inputs"][0]["init"][4:])
            assert bytes(env["y"])[:len(raw)] == raw, "%s roundtrip != input" % name
        # plan / kernel naming / per-graph ELF
        assert c["phase_elf"] and c["phase_elf"].startswith("phase_") and c["phase_elf"].endswith(".elf")
        for nd in ir["nodes"]:
            ps = PH.phase_parse(nd["op"], nd)
            assert ps["kernel"] in c["plan"], (name, ps["kernel"])
            assert "phase_deint_f16" not in c["plan"] or "PhaseDeintF16" in c["plan"]
        if c["phase_elf"] not in checked:
            data = PH.phase_elf_bytes(c)
            m = xmnpu_elf.MidaElf.parse(data)
            want = sorted(kernel_name_of(c, on) for on in ir["outputs"] if False)
            names = [k.name for k in m.kernels]
            for nd in ir["nodes"]:
                kn = PH.phase_parse(nd["op"], nd)["kernel"]
                assert kn in names, (name, kn, names)
            checked.add(c["phase_elf"])
        print("  local %-28s OK (elf=%s bufs=%d nodes=%d)" % (
            name, c["phase_elf"], len(c["bufs"]), len(c["nodes"])))
    print("phase graph compiler local cases: OK (%d cases, %d per-graph ELFs)" % (
        len(cases), len(checked)))


def kernel_name_of(c, x):
    return x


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
    ph_elf = c["phase_elf"]
    elf_path = None
    if dev:
        r = PH.write_phase_elf(c, d)
        elf_path = r[0] if r else None
    if not dev:
        return True
    rem = DEV_DIR + "/" + name
    adb("shell", "mkdir -p " + rem, check=False)
    adb("push", os.path.join(d, "plan.xkg"), rem + "/plan.xkg")
    adb("push", elf_path, DEV_DIR + "/" + ph_elf)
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
    ap.add_argument("--only", default=None)
    a = ap.parse_args()
    cases = make_cases()
    if a.only:
        cases = [c for c in cases if a.only in c[0]]
    selftest_cpu(cases)
    if a.selftest or a.local_only:
        return 0
    shutil.rmtree(TMP, ignore_errors=True)
    os.makedirs(TMP)
    adb("shell", "mkdir -p " + DEV_DIR, check=False)
    adb("push", RUNNER, DEV_DIR + "/xmnpu_kgraph_run")
    ok = 0
    for name, ir in cases:
        if run_case(name, ir, TMP, dev=True):
            ok += 1
    print("RESULT %d/%d" % (ok, len(cases)))
    return 0 if ok == len(cases) else 1


if __name__ == "__main__":
    sys.exit(main())
