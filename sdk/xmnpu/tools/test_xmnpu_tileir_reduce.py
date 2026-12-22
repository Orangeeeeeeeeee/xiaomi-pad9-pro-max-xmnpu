#!/usr/bin/env python3
"""Tile IR v1 reduce / GC `tile_reduce` 节点测试（kc-elem task-56）.

用法：
  tools/mlvenv/bin/python tools/test_xmnpu_tileir_reduce.py --local-only   # 仅本地（默认）
  tools/mlvenv/bin/python tools/test_xmnpu_tileir_reduce.py                # 默认仅本地
  tools/mlvenv/bin/python tools/test_xmnpu_tileir_reduce.py --device       # 本地 + 真机
  tools/mlvenv/bin/python tools/test_xmnpu_tileir_reduce.py --device-only  # 仅真机
  tools/mlvenv/bin/python tools/test_xmnpu_tileir_reduce.py --emit-elf DIR # 写确定性 ELF + manifest

节点 `tile_reduce`：512-lane 行内归约（sum/max/min/mean）→ 每行 1 个标量输出。
in/out dtype f32/f16 任意组合，compute=f16/f32（mean 强制 f32，乘 f32 p6），
2D stride（stride_a>=512 输入行跨度，stride_c 输出行跨度，默认 1=紧凑 [R]）。
真机：GC compile_graph → plan + 确定性 tile_<hash>.elf → 持锁/20s 超时单次执行，
结果与 GC.interpret（独立 numpy 参考）逐字节对比。
"""
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile

import numpy as np

WS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(WS, "tools"))
import xmnpu_graph_compiler as GC
import xmnpu_tileir as T
import xmnpu_tileir_ops as TO

ADB = os.environ.get("ADB", "adb")
SERIAL = os.environ.get("ANDROID_SERIAL", "192.168.233.158:5555")
DEV_ROOT = "/data/local/tmp/fsr4_npu/tilereduce"
DEV_LOCK = "/data/local/tmp/fsr4_npu/.devlock"
RUNNER = "/data/local/tmp/fsr4_npu/xmnpu/xmnpu_kgraph_run"
LD_PATH = "/data/local/tmp/fsr4_npu:/vendor/lib64:/system/lib64"

A, M, L, C, P = T.add, T.mul, T.ld, T.c, T.param
DEFAULT_ELF_DIR = os.path.join(WS, "artifacts", "xmnpu", "tileir", "reduce")


def inp(name, raw):
    return {"name": name, "bytes": len(raw), "init": "hex:" + raw.hex()}


def f32(n, seed):
    return np.random.default_rng(seed).normal(size=n).astype(np.float32)


def f16(n, seed):
    return np.random.default_rng(seed).normal(size=n).astype(np.float16)


def fold_ref(rows, kind, comp, p6=None):
    """独立 numpy 参考：按内核树形 fold 次序（shift=1,2,...,256）。"""
    rows = np.asarray(rows)
    a = rows.astype(np.float32)
    if comp == "f16":
        a = a.astype(np.float16).astype(np.float32)
    if kind in ("sum", "mean"):
        while a.shape[1] > 1:
            s = a[:, 0::2] + a[:, 1::2]
            if comp == "f16":
                s = s.astype(np.float16).astype(np.float32)
            a = s
        v = a.reshape(-1).astype(np.float32)
    elif kind == "max":
        v = rows.max(axis=1).astype(np.float32)
    else:
        v = rows.min(axis=1).astype(np.float32)
    if kind == "mean":
        v = (v * np.float32(p6)).astype(np.float32)
    return v


def pack_out(vals, out_dt, R, sc):
    """按 stride_c 把 R 个标量放到输出缓冲（有效区，其余由 GC out=0x55 补齐）."""
    ec = 4 if out_dt == "f32" else 2
    npdt = np.float32 if out_dt == "f32" else np.float16
    buf = np.full(((R - 1) * sc + 1) * ec, 0x55, dtype=np.uint8)
    vb = np.asarray(vals, dtype=npdt).tobytes()
    for r in range(R):
        off = r * sc * ec
        buf[off:off + ec] = np.frombuffer(vb[r * ec:(r + 1) * ec], dtype=np.uint8)
    return buf.tobytes()


def red(name, x, in_dt, out_dt, kind, rows, **kw):
    nd = {"op": "tile_reduce", "in": ["x"], "out": "y",
          "in_dtype": in_dt, "out_dtype": out_dt, "kind": kind, "rows": rows}
    nd.update(kw)
    return name, {"inputs": [inp("x", x.tobytes())], "nodes": [nd], "outputs": ["y"]}


def build_cases():
    """返回 [(name, ir, expected_valid_bytes_fn, desc)]；exp_fn(ir) -> {out: bytes}."""
    cases = []

    def add_simple(name, x, in_dt, out_dt, kind, rows, comp, stride_a=None, stride_c=1, p6=None):
        kw = {"compute": comp}
        if stride_a is not None:
            kw["stride_a"] = stride_a
        if stride_c != 1:
            kw["stride_c"] = stride_c
        if p6 is not None:
            kw["p6"] = p6
        cname, ir = red(name, x, in_dt, out_dt, kind, rows, **kw)
        sa = 512 if stride_a is None else stride_a
        total = (rows - 1) * sa + 512
        arr = np.zeros(total, dtype=x.dtype)
        n = min(total, len(x))
        arr[:n] = x[:n]
        rrows = np.stack([arr[r * sa:r * sa + 512] for r in range(rows)])
        vals = fold_ref(rrows, kind, comp, p6)
        exp = pack_out(vals, out_dt, rows, stride_c)
        cases.append((cname, ir, exp, "%s %s->%s %s rows=%d comp=%s sa=%d sc=%d%s"
                      % (name, in_dt, out_dt, kind, rows, comp, sa, stride_c,
                         "" if p6 is None else " p6=%.9g" % p6)))

    add_simple("sum_f16_f16_f32acc", f16(1024, 11), "f16", "f16", "sum", 2, "f32")
    add_simple("sum_f16_f16_f16acc", f16(1024, 12), "f16", "f16", "sum", 2, "f16")
    add_simple("sum_f32_f32", f32(1024, 13), "f32", "f32", "sum", 2, "f32")
    add_simple("max_f16_f16_f32acc", f16(1024, 14), "f16", "f16", "max", 2, "f32")
    add_simple("min_f16_f16_f32acc", f16(512, 15), "f16", "f16", "min", 1, "f32")
    add_simple("max_f32_f32", f32(1024, 16), "f32", "f32", "max", 2, "f32")
    add_simple("min_f32_f32", f32(512, 17), "f32", "f32", "min", 1, "f32")
    add_simple("mean_f16_f16_f32acc", f16(1024, 18), "f16", "f16", "mean", 2, "f32",
               p6=1.0 / 512)
    add_simple("mean_f32_f32", f32(1024, 19), "f32", "f32", "mean", 2, "f32",
               p6=1.0 / 512)
    add_simple("sum_f16_f32out", f16(1024, 20), "f16", "f32", "sum", 2, "f32")
    add_simple("stra_sum_f16", f16(1200, 21), "f16", "f16", "sum", 2, "f32",
               stride_a=600)
    add_simple("strc_sum_f32", f32(1024, 22), "f32", "f32", "sum", 2, "f32",
               stride_c=3)
    add_simple("rows1_sum_f16", f16(512, 23), "f16", "f16", "sum", 1, "f32")
    add_simple("mean_f16_p6_round", f16(1024, 24), "f16", "f16", "mean", 2, "f32",
               p6=0.001)

    # 链：tile_pointwise(f16 clamp) -> tile_reduce(f16 sum, f32 acc)
    x = f16(1024, 25)
    expr = T.clamp(A(M(L("a"), C(1.5)), C(0.25)), -4.0, 4.0)
    ir_chain = {
        "inputs": [inp("x", x.tobytes())],
        "nodes": [
            {"op": "tile_pointwise", "in": ["x"], "out": "t",
             "in_dtype": "f16", "out_dtype": "f16", "compute": "f32",
             "rows": 2, "expr": expr},
            {"op": "tile_reduce", "in": ["t"], "out": "y",
             "in_dtype": "f16", "out_dtype": "f16", "compute": "f32",
             "kind": "sum", "rows": 2},
        ],
        "outputs": ["y"],
    }
    t = np.clip((x.astype(np.float32) * np.float32(1.5) + np.float32(0.25)), -4.0, 4.0)
    t = t.astype(np.float16).astype(np.float32).reshape(2, 512)
    exp_chain = pack_out(fold_ref(t, "sum", "f32"), "f16", 2, 1)
    cases.append(("chain_pw_reduce", ir_chain, exp_chain,
                  "pointwise clamp f16 -> reduce sum f16->f16 f32acc rows=2"))
    return cases


def local_checks():
    cases = build_cases()
    ok, n = 0, 0
    for name, ir, exp, desc in cases:
        n += 1
        try:
            c = GC.compile_graph(ir)
            env = GC.interpret(ir, c)
            got = bytes(env[ir["outputs"][0]])
            # exp 为有效区（含 stride_c 空隙）；其后 GC out 初始化为 0x55
            if got[:len(exp)] == exp and all(b == 0x55 for b in got[len(exp):]):
                ok += 1
                print("  [local] %-24s PASS (%s)" % (name, desc[:70]))
            else:
                ng = min(len(got), len(exp))
                nd = sum(1 for a, b in zip(got[:ng], exp[:ng]) if a != b)
                print("  [local] %-24s FAIL ndiff=%d/%d got=%s exp=%s"
                      % (name, nd, ng, got[:16].hex(), exp[:16].hex()))
        except Exception as e:
            print("  [local] %-24s EXC %s: %s" % (name, type(e).__name__, e))

    reject = [
        ("bad_n", {"op": "tile_reduce", "in": ["x"], "out": "y", "in_dtype": "f32",
                   "out_dtype": "f32", "kind": "sum", "n": 1000}),
        ("bad_width", {"op": "tile_reduce", "in": ["x"], "out": "y", "in_dtype": "f32",
                       "out_dtype": "f32", "kind": "sum", "rows": 1, "width": 256}),
        ("mean_no_p6", {"op": "tile_reduce", "in": ["x"], "out": "y", "in_dtype": "f32",
                        "out_dtype": "f32", "kind": "mean", "rows": 1}),
        ("bad_indt", {"op": "tile_reduce", "in": ["x"], "out": "y", "in_dtype": "u8",
                      "out_dtype": "u8", "kind": "sum", "rows": 1}),
        ("bad_stra", {"op": "tile_reduce", "in": ["x"], "out": "y", "in_dtype": "f32",
                      "out_dtype": "f32", "kind": "sum", "rows": 1, "stride_a": 256}),
        ("two_in", {"op": "tile_reduce", "in": ["x", "z"], "out": "y", "in_dtype": "f32",
                    "out_dtype": "f32", "kind": "sum", "rows": 1}),
        ("expr_bad", {"op": "tile_reduce", "in": ["x"], "out": "y", "in_dtype": "f32",
                      "out_dtype": "f32", "kind": "sum", "rows": 1, "expr": L("a")}),
        ("bad_f16acc", {"op": "tile_reduce", "in": ["x"], "out": "y", "in_dtype": "f32",
                        "out_dtype": "f32", "kind": "sum", "rows": 1, "compute": "f16"}),
        ("bad_kind", {"op": "tile_reduce", "in": ["x"], "out": "y", "in_dtype": "f32",
                      "out_dtype": "f32", "kind": "prod", "rows": 1}),
    ]
    for name, nd in reject:
        ir = {"inputs": [inp("x", bytes(4096))], "nodes": [nd], "outputs": ["y"]}
        try:
            GC.compile_graph(ir)
            print("  [reject] %-22s FAIL (no error)" % name)
            ok -= 1
        except (TO.TileOpError, T.TileIRError) as e:
            print("  [reject] %-22s PASS (%s)" % (name, str(e)[:70]))
        except Exception as e:
            print("  [reject] %-22s FAIL wrong error %s: %s" % (name, type(e).__name__, e))
            ok -= 1
    return ok == n, n


def adb(*a, check=True, timeout=90):
    r = subprocess.run([ADB, "-s", SERIAL, *a], capture_output=True, text=True,
                       timeout=timeout)
    if check and r.returncode != 0:
        print("ADB FAIL", a, r.stdout[-300:], r.stderr[-300:])
    return r


def emit_in_files(c, d):
    out = []
    for name, b in c["bufs"].items():
        init = b["init"]
        if not init.startswith("hex:"):
            continue
        raw = bytes.fromhex(init[4:])
        p = os.path.join(d, name + ".bin")
        with open(p, "wb") as f:
            f.write(raw + b"\x00" * max(0, b["size"] - len(raw)))
        out.append((name, p))
    return out


def run_device_case(name, ir, exp_valid, tmp):
    d = os.path.join(tmp, name)
    os.makedirs(d, exist_ok=True)
    c = GC.compile_graph(ir)
    env = GC.interpret(ir, c)
    outn = ir["outputs"][0]
    exp = bytes(env[outn])
    assert exp[:len(exp_valid)] == exp_valid, "local interpret != independent ref for %s" % name
    open(os.path.join(d, "plan.xkg"), "w").write(c["plan"])
    infiles = emit_in_files(c, d)
    elf = TO.write_tile_elf(c, d)
    rem = DEV_ROOT + "/" + name
    adb("shell", "rm -rf %s && mkdir -p %s" % (rem, rem), check=False)
    adb("push", os.path.join(d, "plan.xkg"), rem + "/plan.xkg")
    adb("push", elf[0], rem + "/" + os.path.basename(elf[0]))
    args = []
    for n, p in infiles:
        adb("push", p, rem + "/" + n + ".bin")
        args += ["--in-file", "%s:%s.bin" % (n, n)]
    for n in ir["outputs"]:
        args += ["--out-file", "%s:out_%s.bin" % (n, n)]
    sh = ('su -c "{ flock -x 0; cd %s && LD_LIBRARY_PATH=%s timeout 20 %s '
          '--plan plan.xkg --elf-dir . %s; } 0< %s"'
          % (rem, LD_PATH, RUNNER, " ".join(args), DEV_LOCK))
    r = adb("shell", sh, check=False, timeout=90)
    lines = [l for l in (r.stdout + r.stderr).splitlines() if l.strip()]
    dev_ok = any("DeviceSync=0" in l for l in lines)
    ok = dev_ok
    gotp = os.path.join(d, "out_%s.bin" % outn)
    if os.path.exists(gotp):
        os.remove(gotp)
    adb("pull", rem + "/out_%s.bin" % outn, gotp, check=False)
    if not os.path.exists(gotp):
        print("  [%s] FAIL no out file" % name)
        return False
    got = open(gotp, "rb").read()
    if got == exp:
        print("  [dev] %-24s PASS (%d B, R valid bytes %d)" % (name, len(got), len(exp_valid)))
    else:
        ok = False
        ng = min(len(got), len(exp))
        nd = sum(1 for x, y in zip(got[:ng], exp[:ng]) if x != y)
        idx = np.flatnonzero(np.frombuffer(got, np.uint8)[:ng]
                             != np.frombuffer(exp, np.uint8)[:ng])[:8]
        print("  [dev] %-24s FAIL len got=%d exp=%d ndiff=%d/%d first=%s"
              % (name, len(got), len(exp), nd, ng, idx.tolist()))
        print("    got head:", got[:32].hex())
        print("    exp head:", exp[:32].hex())
    if not ok or not dev_ok:
        print("  device rc=%d" % r.returncode)
        for l in lines[:20]:
            print("   |", l)
    return ok


def device_checks(only=None):
    cases = build_cases()
    if only:
        cases = [c for c in cases if c[0] in only]
    tmp = tempfile.mkdtemp(prefix="tilered_")
    ok = True
    n = 0
    for name, ir, exp, desc in cases:
        try:
            if run_device_case(name, ir, exp, tmp):
                n += 1
            else:
                ok = False
        except Exception as e:
            print("  [%s] EXC %s: %s" % (name, type(e).__name__, e))
            ok = False
    shutil.rmtree(tmp, ignore_errors=True)
    return ok, n


def emit_artifacts(out_dir):
    """写出确定性 ELF 与 manifest（task-56 交付/guard 复核用）。"""
    os.makedirs(out_dir, exist_ok=True)
    cases = build_cases()
    items = []
    seen = {}
    for name, ir, _exp, desc in cases:
        c = GC.compile_graph(ir)
        funcs = c["tile_funcs"]
        data = TO.elf_bytes(funcs)
        fn = c["tile_elf"]
        path = os.path.join(out_dir, fn)
        with open(path, "wb") as f:
            f.write(data)
        sha = hashlib.sha256(data).hexdigest()
        if fn not in seen:
            seen[fn] = {"elf": fn, "sha256": sha, "bytes": len(data),
                        "funcs": sorted(funcs.keys()), "cases": []}
        seen[fn]["cases"].append(name)
    items = list(seen.values())
    for it in items:
        data = open(os.path.join(out_dir, it["elf"]), "rb").read()
        assert hashlib.sha256(data).hexdigest() == it["sha256"]
    mf = {"task": "task-56 Tile IR v1 reduce (tile_reduce)", "count": len(items),
          "elfs": items,
          "checks": {"local": "cases+rejects", "device": "bit-exact vs GC.interpret"}}
    with open(os.path.join(out_dir, "manifest.json"), "w") as f:
        json.dump(mf, f, indent=2, sort_keys=True)
    return items


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--local-only", action="store_true")
    ap.add_argument("--device", action="store_true",
                    help="本地 + 真机（默认仅本地）")
    ap.add_argument("--device-only", action="store_true")
    ap.add_argument("--only", default=None, help="逗号分隔用例名（真机子集）")
    ap.add_argument("--emit-elf", default=None)
    a = ap.parse_args(argv)
    if a.emit_elf:
        items = emit_artifacts(a.emit_elf)
        for it in items:
            print("ELF %s sha=%s bytes=%d cases=%s"
                  % (it["elf"], it["sha256"], it["bytes"], it["cases"]))
        print("wrote %d ELF(s) -> %s" % (len(items), a.emit_elf))
        return 0
    if a.device and a.device_only:
        ap.error("--device and --device-only are mutually exclusive")
    if a.device_only:
        run_local = False
        run_device = True
    elif a.device:
        run_local = True
        run_device = True
    else:
        # 默认仅本地：真机必须显式 --device / --device-only（防误触设备）。
        run_local = True
        run_device = False
    ok = True
    if run_local:
        res, n = local_checks()
        print("local checks: %s (%d cases)" % ("PASS" if res else "FAIL", n))
        ok = ok and res
    if run_device:
        only = [x for x in a.only.split(",") if x] if a.only else None
        res, n = device_checks(only)
        print("device checks: %s (%d cases)" % ("PASS" if res else "FAIL", n))
        ok = ok and res
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
