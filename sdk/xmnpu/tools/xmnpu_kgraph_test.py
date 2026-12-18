#!/usr/bin/env python3
"""xmnpu_kgraph_test.py - on-device validation of xmnpu_kgraph_run.

Pushes tools/npu/out/xmnpu_kgraph_run + kernel ELFs to the tablet, runs the
built-in selftest and a set of multi-node graph plan tests under the shared
device lock, and verifies buffer fnv64/changed counts + timing.

Usage:
  python3 tools/xmnpu_kgraph_test.py [--build] [--serial 192.168.233.158:5555]
                                     [--skip-selftest] [--only NAME]
Safe: only runs verified copyKernel/zeroKernel/fillKernelAB/fillKernelA5.
"""
import argparse
import os
import re
import shutil
import subprocess
import sys

WS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BIN = os.path.join(WS, "tools/npu/out/xmnpu_kgraph_run")
SRC = os.path.join(WS, "tools/npu/src/xmnpu_kgraph_run.cpp")
KERNELS = os.path.join(WS, "artifacts/xmnpu/kernels")
OUTDIR = os.path.join(WS, "artifacts/xmnpu/kgraph")
PLANDIR = os.path.join(OUTDIR, "plans")
LOGDIR = os.path.join(OUTDIR, "logs")
DEV = "/data/local/tmp/fsr4_npu/xmnpu"
DEV_LOCK = "/data/local/tmp/fsr4_npu/.devlock"
SERIAL = "192.168.233.158:5555"

FNV = {
    "copy": "daa42181fdb068bb",
    "fillAB": "69cba90516ad7dfb",
    "fillA5": "210a35793c9fc6e3",
    "zero": "5dc22e7e8f4065cf",
}


def build():
    ndk = os.path.join(WS, "tools/android-ndk-r27c")
    cxx = os.path.join(ndk, "toolchains/llvm/prebuilt/linux-x86_64/bin/aarch64-linux-android35-clang++")
    cmd = [cxx, "-std=c++17", "-O2", "-Wall", "-Wextra", "-fPIE", "-pie",
           "-Wl,--dynamic-linker=/system/bin/linker64", "-Wl,--allow-shlib-undefined",
           "-Wl,-rpath,/vendor/lib64:/system/lib64", SRC, "-ldl", "-o", BIN]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        print(r.stdout, r.stderr)
        sys.exit("build failed")
    print(f"built {BIN} ({os.path.getsize(BIN)} bytes)")


def adb(args, serial=SERIAL, check=True, timeout=60):
    r = subprocess.run(["adb", "-s", serial] + args, capture_output=True, text=True, timeout=timeout)
    if check and r.returncode != 0:
        print(r.stdout, r.stderr)
        raise RuntimeError(f"adb {' '.join(args)} failed")
    return r.stdout + r.stderr


def push(local, remote, serial=SERIAL):
    adb(["push", local, remote], serial=serial)


def run_dev(cmdline, serial=SERIAL, timeout=25):
    inner = (f"{{ flock -x 0; cd {DEV}; "
             f"export LD_LIBRARY_PATH=/data/local/tmp/fsr4_npu:/vendor/lib64:/system/lib64; "
             f"timeout 15 {cmdline}; echo RC=\\$?; }} 0< {DEV_LOCK}")
    full = f'su -c "{inner}"'
    r = subprocess.run(["adb", "-s", serial, "shell", full], capture_output=True, text=True,
                       timeout=timeout)
    out = r.stdout + r.stderr
    m = re.search(r"^RC=(\d+)\s*$", out, re.M)
    rc = int(m.group(1)) if m else -1
    return out, rc


def parse_bufs(text):
    bufs = {}
    for m in re.finditer(r"^buf (\S+)\s+va=(\S+) size=(\d+) fnv64=([0-9a-f]{16}) changed_vs_0x55=(\d+)",
                         text, re.M):
        bufs[m.group(1)] = {"va": m.group(2), "size": int(m.group(3)),
                            "fnv": m.group(4), "changed": int(m.group(5))}
    return bufs


def parse_launch_stats(text):
    avg = re.search(r"graph-launch nodes=(\d+) iters=(\d+) avg=([0-9.]+) ms", text)
    inst = re.search(r"midaGraphInstantiate -> (-?\d+) exec=(\S+) \(([0-9.]+) ms\)", text)
    return {
        "avg_ms": float(avg.group(3)) if avg else None,
        "inst_ms": float(inst.group(3)) if inst else None,
        "inst_rc": int(inst.group(1)) if inst else None,
    }


PLANS = {
    "p_copy_single": """\
buf in 4096 in
buf out 4096 out
node n1 asm_copyKernel.elf copyKernel arg=ptr:out arg=ptr:in arg=u64:300
""",
    "p_fill_single": """\
buf in 4096 in
buf out 4096 out
node n1 asm_kernels.elf fillKernelAB arg=ptr:out arg=ptr:in arg=u64:300
""",
    "p_chain3_nodeps": """\
buf in 4096 in
buf tmp 4096 out
buf out 4096 out
buf out2 4096 out
node n1 asm_copyKernel.elf copyKernel arg=ptr:tmp arg=ptr:in arg=u64:300
node n2 asm_kernels.elf fillKernelAB arg=ptr:out2 arg=ptr:in arg=u64:300
node n3 asm_copyKernel.elf copyKernel arg=ptr:out arg=ptr:tmp arg=u64:300
""",
    "p_chain3_edges": """\
buf in 4096 in
buf tmp 4096 out
buf out 4096 out
buf out2 4096 out
node n1 asm_copyKernel.elf copyKernel arg=ptr:tmp arg=ptr:in arg=u64:300
node n2 asm_kernels.elf fillKernelAB arg=ptr:out2 arg=ptr:in arg=u64:300
node n3 asm_copyKernel.elf copyKernel arg=ptr:out arg=ptr:tmp arg=u64:300
edge n1 n2
edge n2 n3
""",
    "p_chain3_chainflag": """\
buf in 4096 in
buf tmp 4096 out
buf out 4096 out
buf out2 4096 out
node n1 asm_copyKernel.elf copyKernel arg=ptr:tmp arg=ptr:in arg=u64:300
node n2 asm_kernels.elf fillKernelAB arg=ptr:out2 arg=ptr:in arg=u64:300
node n3 asm_copyKernel.elf copyKernel arg=ptr:out arg=ptr:tmp arg=u64:300
""",
    "p_hazard_nodeps": """\
buf in 4096 in
buf hsh 4096 out
buf hout 4096 out
node w1 asm_kernels.elf fillKernelAB arg=ptr:hsh arg=ptr:in arg=u64:300
node w2 asm_kernels.elf fillKernelA5 arg=ptr:hsh arg=ptr:in arg=u64:300
node w3 asm_copyKernel.elf copyKernel arg=ptr:hout arg=ptr:hsh arg=u64:300
""",
    "p_hazard_rev": """\
buf in 4096 in
buf hsh 4096 out
buf hout 4096 out
node w1 asm_kernels.elf fillKernelA5 arg=ptr:hsh arg=ptr:in arg=u64:300
node w2 asm_kernels.elf fillKernelAB arg=ptr:hsh arg=ptr:in arg=u64:300
node w3 asm_copyKernel.elf copyKernel arg=ptr:hout arg=ptr:hsh arg=u64:300
""",
    "p_hazard_edges": """\
buf in 4096 in
buf hsh 4096 out
buf hout 4096 out
node w1 asm_kernels.elf fillKernelAB arg=ptr:hsh arg=ptr:in arg=u64:300
node w2 asm_kernels.elf fillKernelA5 arg=ptr:hsh arg=ptr:in arg=u64:300
node w3 asm_copyKernel.elf copyKernel arg=ptr:hout arg=ptr:hsh arg=u64:300
edge w1 w2
edge w2 w3
""",
    "p_zero_a5": """\
buf in 4096 in
buf zout 4096 out
node z1 asm_kernels.elf zeroKernel arg=ptr:zout arg=ptr:in arg=u64:300
node z2 asm_kernels.elf fillKernelA5 arg=ptr:zout arg=ptr:in arg=u64:300
edge z1 z2
""",
    "p_topo_probe": """\
buf in 4096 in
buf o1 4096 out
buf o2 4096 out
node n1 asm_kernels.elf fillKernelAB arg=ptr:o1 arg=ptr:in arg=u64:300
node n2 asm_kernels.elf fillKernelA5 arg=ptr:o1 arg=ptr:in arg=u64:300
node n3 asm_copyKernel.elf copyKernel arg=ptr:o2 arg=ptr:o1 arg=u64:300
edge n1 n3
""",
    "p_cycle": """\
buf in 4096 in
buf tmp 4096 out
buf out 4096 out
node c1 asm_copyKernel.elf copyKernel arg=ptr:tmp arg=ptr:in arg=u64:300
node c2 asm_copyKernel.elf copyKernel arg=ptr:out arg=ptr:tmp arg=u64:300
edge c1 c2
edge c2 c1
""",
}

# expected (fnv, changed) per plan; missing buffers not checked
EXPECT = {
    "p_copy_single": {"out": (FNV["copy"], 298)},
    "p_fill_single": {"out": (FNV["fillAB"], 300)},
    "p_chain3_nodeps": {"tmp": (FNV["copy"], 298), "out": (FNV["copy"], 298),
                        "out2": (FNV["fillAB"], 300)},
    "p_chain3_edges": {"tmp": (FNV["copy"], 298), "out": (FNV["copy"], 298),
                       "out2": (FNV["fillAB"], 300)},
    "p_chain3_chainflag": {"tmp": (FNV["copy"], 298), "out": (FNV["copy"], 298),
                           "out2": (FNV["fillAB"], 300)},
    "p_hazard_nodeps": {"hsh": (FNV["fillA5"], 300), "hout": (FNV["fillA5"], 300)},
    "p_hazard_rev": {"hsh": (FNV["fillAB"], 300), "hout": (FNV["fillAB"], 300)},
    "p_hazard_edges": {"hsh": (FNV["fillA5"], 300), "hout": (FNV["fillA5"], 300)},
    "p_zero_a5": {"zout": (FNV["fillA5"], 300)},
    "p_topo_probe": {"o1": (FNV["fillA5"], 300), "o2": (FNV["fillAB"], 300)},
}


def verify(name, text, rc, expect_inst_fail=False):
    bufs = parse_bufs(text)
    ok = True
    msgs = []
    if expect_inst_fail:
        if rc == 0:
            ok = False
            msgs.append(f"rc={rc} expected nonzero (cycle reject)")
        else:
            msgs.append(f"cycle rejected rc={rc}")
        if bufs:
            ok = False
            msgs.append("unexpected buf dump on failure")
        return ok, "; ".join(msgs)
    if rc != 0:
        ok = False
        msgs.append(f"rc={rc}")
    for bn, (fnv, ch) in EXPECT.get(name, {}).items():
        b = bufs.get(bn)
        if not b:
            ok = False
            msgs.append(f"{bn}: missing")
            continue
        if b["fnv"] != fnv or b["changed"] != ch:
            ok = False
            msgs.append(f"{bn}: {b['fnv']}/{b['changed']} != {fnv}/{ch}")
        else:
            msgs.append(f"{bn}={b['fnv']}/{b['changed']} ok")
    return ok, "; ".join(msgs)


def main():
    global SERIAL
    ap = argparse.ArgumentParser()
    ap.add_argument("--serial", default=SERIAL)
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--skip-selftest", action="store_true")
    ap.add_argument("--only", default=None)
    ap.add_argument("--iters", type=int, default=10)
    args = ap.parse_args()
    SERIAL = args.serial
    os.makedirs(PLANDIR, exist_ok=True)
    os.makedirs(LOGDIR, exist_ok=True)
    if args.build or not os.path.exists(BIN):
        build()
    # push binary + kernels
    push(BIN, f"{DEV}/xmnpu_kgraph_run")
    adb(["shell", f"chmod 755 {DEV}/xmnpu_kgraph_run"])
    for kf in ["asm_copyKernel.elf", "asm_kernels.elf"]:
        push(os.path.join(KERNELS, kf), f"{DEV}/{kf}")
    # write + push plans
    for name, body in PLANS.items():
        lp = os.path.join(PLANDIR, name + ".plan")
        with open(lp, "w") as f:
            f.write(body)
        push(lp, f"{DEV}/{name}.plan")

    results = []
    if not args.skip_selftest and (args.only is None or args.only == "selftest"):
        out, rc = run_dev(f"./xmnpu_kgraph_run --selftest --elf-dir {DEV} --iters 1")
        with open(os.path.join(LOGDIR, "selftest.log"), "w") as f:
            f.write(out)
        passed = re.search(r"selftest: (\d+)/(\d+) passed", out)
        ok = rc == 0 and passed and passed.group(1) == passed.group(2)
        detail = f"rc={rc} " + (f"{passed.group(1)}/{passed.group(2)}" if passed else "no summary")
        if not ok:
            for ln in out.splitlines():
                if "FAIL" in ln or "error" in ln.lower():
                    detail += " | " + ln
        results.append(("selftest", ok, detail))
        print(f"[{'PASS' if ok else 'FAIL'}] selftest: {detail}")

    for name in PLANS:
        if args.only and args.only != name:
            continue
        extra = ""
        if name == "p_cycle":
            extra = ""  # expect nonzero rc
        elif name == "p_chain3_chainflag":
            extra = " --chain"
        cmd = f"./xmnpu_kgraph_run --elf-dir {DEV} --plan {name}.plan{extra}"
        out, rc = run_dev(cmd)
        with open(os.path.join(LOGDIR, name + ".log"), "w") as f:
            f.write(out)
        ok, detail = verify(name, out, rc, expect_inst_fail=(name == "p_cycle"))
        results.append((name, ok, detail))
        print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")

    # timing: single-node vs 2/3-node chain (iters launches each)
    if args.only is None or args.only == "timing":
        tim = {}
        for name, n in [("p_copy_single", 1), ("p_fill_single", 1),
                        ("p_chain3_nodeps", 3), ("p_chain3_edges", 3)]:
            cmd = f"./xmnpu_kgraph_run --elf-dir {DEV} --plan {name}.plan --iters {args.iters}"
            out, rc = run_dev(cmd)
            with open(os.path.join(LOGDIR, f"timing_{name}.log"), "w") as f:
                f.write(out)
            st = parse_launch_stats(out)
            tim[name] = st
            print(f"[INFO] timing {name} nodes={n}: avg={st['avg_ms']} ms "
                  f"inst={st['inst_ms']} ms inst_rc={st['inst_rc']} rc={rc}")
        s = tim["p_copy_single"]["avg_ms"]
        f3 = tim["p_chain3_nodeps"]["avg_ms"]
        fe = tim["p_chain3_edges"]["avg_ms"]
        if s and f3 and fe:
            ok = f3 < s * 2.0 and fe < s * 2.0
            detail = f"1node={s:.3f}ms 3node_nodeps={f3:.3f}ms 3node_edges={fe:.3f}ms"
            results.append(("timing", ok, detail))
            print(f"[{'PASS' if ok else 'FAIL'}] timing: {detail}")

    nfail = sum(1 for _, ok, _ in results if not ok)
    print(f"SUMMARY: {len(results) - nfail}/{len(results)} passed")
    return 1 if nfail else 0


if __name__ == "__main__":
    sys.exit(main())
