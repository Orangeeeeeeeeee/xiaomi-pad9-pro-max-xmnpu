#!/usr/bin/env python3
"""kc-elem task-45: Tile IR 测试（离线参考 + 真机 bitexact 验证）.

用法:
    python3 tools/test_xmnpu_tileir.py --local       # 仅离线（解释器 vs numpy + 编码自检）
    python3 tools/test_xmnpu_tileir.py --device      # 离线 + 真机最小验证（持锁、timeout 12）
    python3 tools/test_xmnpu_tileir.py --device --only reduce
    python3 tools/test_xmnpu_tileir.py --device --serial 192.168.233.158:5555

真机流程：对每个用例编译 ELF → push 到 /data/local/tmp/fsr4_npu/tile → 持锁 flock 执行
`xmnpu_elf_run --elf ... --kernel ... --buf ... --in-file ... --arg tma:...`
→ 拉回输出，与 numpy 参考逐 bit 对比。
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import shutil
import struct
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import xmnpu_tileir as T  # noqa: E402

DEVICE = "192.168.233.158:5555"
REMOTE = "/data/local/tmp/fsr4_npu/tile"
RUNNER = "/data/local/tmp/fsr4_npu/xmnpu/xmnpu_elf_run"
LD = "/data/local/tmp/fsr4_npu:/vendor/lib64:/system/lib64"
LOCK = "/data/local/tmp/fsr4_npu/.devlock"
OUT_DIR = os.path.join(REPO, "artifacts", "xmnpu", "tileir")


# ---------------------------------------------------------------------------
# 用例
# ---------------------------------------------------------------------------
def _seed_f32(n, seed=1, lo=-20.0, hi=20.0):
    rng = np.random.default_rng(seed)
    return rng.uniform(lo, hi, size=n).astype(np.float32)


def _seed_f16(n, seed=1, lo=-8.0, hi=8.0):
    rng = np.random.default_rng(seed)
    return rng.uniform(lo, hi, size=n).astype(np.float16)


def build_cases(only=None):
    """返回 [(name, func, inputs, np_ref, judge)]."""
    cases = []

    def add_pointwise(name, dtype, n, expr, width=512, a=None, b=None):
        f = T.pointwise(name, dtype, n, expr, width=width)
        cases.append(("pointwise", f, a, b))

    # f32 逐点
    add_pointwise("t_add_f32_512", "f32", 512, T.add(T.ld("a"), T.ld("b")), 512)
    add_pointwise("t_add_f32_1000", "f32", 1000, T.add(T.ld("a"), T.ld("b")), 256)
    add_pointwise("t_sub_mul_f32", "f32", 700, T.sub(T.mul(T.ld("a"), T.ld("b")), T.c(1.5)), 128)
    add_pointwise("t_addc_f32", "f32", 300, T.add(T.ld("a"), T.c(2.0)), 64)
    add_pointwise("t_relu_f32", "f32", 333, T.relu(T.ld("a")), 128)
    add_pointwise("t_clamp_f32", "f32", 200, T.clamp(T.ld("a"), -1.5, 2.25), 64)
    add_pointwise("t_neg_f32", "f32", 128, T.neg(T.ld("a")), 64)
    add_pointwise("t_abs_f32", "f32", 128, T.abs_(T.ld("a")), 64)
    add_pointwise("t_copyb_f32", "f32", 128, T.ld("b"), 64)
    add_pointwise("t_lrelu_f32", "f32", 257, T.max_(T.ld("a"), T.mul(T.ld("a"), T.c(0.25))), 128)
    # f16 逐点
    add_pointwise("t_add_f16_700", "f16", 700, T.add(T.ld("a"), T.ld("b")), 256)
    add_pointwise("t_addc_f16", "f16", 300, T.add(T.ld("a"), T.c(1.5)), 128)
    add_pointwise("t_relu_f16", "f16", 512, T.relu(T.ld("a")), 512)
    add_pointwise("t_clamp_f16", "f16", 100, T.clamp(T.ld("a"), -2.0, 2.0), 64)
    add_pointwise("t_axpy_f16", "f16", 1024, T.add(T.mul(T.ld("a"), T.ld("b")), T.c(0.5)), 512)
    add_pointwise("t_sub_ab_f16", "f16", 256, T.sub(T.ld("a"), T.ld("b")), 128)
    # 归约
    cases.append(("reduce", T.reduce_fn("t_reduce_sum_f32_1024", "f32", "sum", 1024), None, None))
    cases.append(("reduce", T.reduce_fn("t_reduce_sum_f32_512", "f32", "sum", 512), None, None))
    cases.append(("reduce", T.reduce_fn("t_reduce_sum_f32_1400", "f32", "sum", 1400), None, None))
    cases.append(("reduce", T.reduce_fn("t_reduce_max_f32_2048", "f32", "max", 2048), None, None))
    cases.append(("reduce", T.reduce_fn("t_reduce_min_f32_512", "f32", "min", 512), None, None))
    cases.append(("reduce", T.reduce_fn("t_reduce_sum_f16_1024", "f16", "sum", 1024), None, None))
    cases.append(("reduce", T.reduce_fn("t_reduce_max_f16_1536", "f16", "max", 1536), None, None))
    if only:
        cases = [c for c in cases if only in c[1].name]
    return cases


def make_inputs(kind, func, tmpdir, serial_no=0):
    """写出输入文件（a.bin/b.bin 或 x.bin），返回 (meta, input_paths, np_out)."""
    dt = func.dtype
    npdt = T.DT[dt]["npdt"]
    elem = T.DT[dt]["elem"]
    base = os.path.join(tmpdir, func.name)
    os.makedirs(base, exist_ok=True)
    if kind == "pointwise":
        n = func.n
        na = npdt(0.5) if dt == "f16" else npdt(0.5)
        if dt == "f32":
            a = _seed_f32(n, seed=100 + serial_no)
            b = _seed_f32(n, seed=200 + serial_no)
        else:
            a = _seed_f16(n, seed=100 + serial_no)
            b = _seed_f16(n, seed=200 + serial_no)
        # 局部特殊值：0, -0, inf? 保持有限，覆盖 relu/clamp 边界
        if n >= 8:
            a[0] = npdt(0.0)
            a[1] = npdt(-1.25)
            a[2] = npdt(1.25)
            b[0] = npdt(-2.0)
            b[1] = npdt(3.0)
        pa = os.path.join(base, "a.bin")
        pb = os.path.join(base, "b.bin")
        a.astype(npdt).tofile(pa)
        b.astype(npdt).tofile(pb)
        ref = T.interpret_func(func, {"a": a, "b": b})["out"]
        return {"func": func.name, "kind": "pointwise", "dtype": dt, "n": n,
                "a_path": pa, "b_path": pb,
                "W": func.width, "R": (n + func.width - 1) // func.width}, ref
    # reduce: 输入行尾部用 identity 填充（设备端要求）；有效长度 = n
    W = 512
    R = (func.n + W - 1) // W
    ident = {"sum": 0.0, "max": float("-inf"), "min": float("inf")}[func.reduce_kind]
    if dt == "f32":
        x = _seed_f32(func.n, seed=300 + serial_no, lo=-10, hi=10)
    else:
        x = _seed_f16(func.n, seed=300 + serial_no, lo=-4, hi=4)
    if R * W > func.n:
        x = np.concatenate([x, np.full(R * W - func.n, npdt(ident), dtype=npdt)])
    px = os.path.join(base, "x.bin")
    x.astype(npdt).tofile(px)
    ref = T.interpret_func(func, {"x": x})["out"]
    return {"func": func.name, "kind": "reduce", "dtype": dt, "n": func.n,
            "x_path": px, "W": W, "R": R}, ref


# ---------------------------------------------------------------------------
# 离线：解释器 vs numpy 参考
# ---------------------------------------------------------------------------
def ref_pointwise(func, a, b):
    npdt = T.DT[func.dtype]["npdt"]
    f = T.DT[func.dtype]
    a = np.asarray(a, dtype=npdt)
    b = np.asarray(b, dtype=npdt)

    def fbin(op, x, y):
        x32 = x.astype(np.float32)
        y32 = y.astype(np.float32)
        if op == "add":
            r = x32 + y32
        elif op == "sub":
            r = x32 - y32
        elif op == "mul":
            r = x32 * y32
        elif op == "min":
            r = np.minimum(x32, y32)
        elif op == "max":
            r = np.maximum(x32, y32)
        else:
            raise ValueError(op)
        return r.astype(npdt)

    def ev(node):
        op = node["op"]
        if op == "const":
            return npdt(T.const_bits(func.dtype, node["value"])[1])
        if op == "load":
            return a if node["tensor"] == "a" else b
        if op == "relu":
            return fbin("max", ev(node["a"]), npdt(0.0))
        if op == "clamp":
            lo = npdt(T.const_bits(func.dtype, node["lo"])[1])
            hi = npdt(T.const_bits(func.dtype, node["hi"])[1])
            return fbin("min", fbin("max", ev(node["a"]), lo), hi)
        if op == "neg":
            return fbin("sub", npdt(0.0), ev(node["a"]))
        if op == "abs":
            x = ev(node["a"])
            return fbin("max", x, fbin("sub", npdt(0.0), x))
        if op in T.ALU_OPS:
            return fbin(op, ev(node["a"]), ev(node["b"]))
        raise ValueError(op)

    return ev(func.expr).reshape(-1)


def offline_tests():
    print("== offline: selftest + interpreter vs numpy ==")
    T.selftest()
    cases = build_cases()
    tmp = tempfile.mkdtemp(prefix="tileir_offline_")
    ok = True
    for kind, f, _a, _b in cases:
        meta, ref = make_inputs(kind, f, tmp)
        if kind == "pointwise":
            npdt = T.DT[f.dtype]["npdt"]
            a = np.fromfile(meta["a_path"], dtype=npdt)
            b = np.fromfile(meta["b_path"], dtype=npdt)
            got = T.interpret_func(f, {"a": a, "b": b})["out"]
            ref2 = ref_pointwise(f, a, b)
            if not np.array_equal(got, ref2):
                print("FAIL interp != ref:", f.name)
                ok = False
            # 期望结果必须与 numpy 计算一致（f32 逐元素运算逐 bit；f16 以 f32 计算后舍入）
            if not np.array_equal(got, ref):
                print("FAIL interp != build ref:", f.name)
                ok = False
            print("ok  %-22s %-5s n=%d W=%d R=%d" % (f.name, f.dtype, f.n, f.width, meta["R"]))
        else:
            npdt = T.DT[f.dtype]["npdt"]
            x = np.fromfile(meta["x_path"], dtype=npdt)
            r = T.interpret_func(f, {"x": x})
            gotv = r["out"][r["valid_positions"]]
            if not np.array_equal(gotv, ref[r["valid_positions"]]):
                print("FAIL reduce interp:", f.name)
                ok = False
            # 与 numpy 逐行参考对比（sum 用 f64 近似允许 2e-5 相对误差）
            W = 512
            R = meta["R"]
            rows = x.reshape(R, W)
            for r in range(R):
                if f.reduce_kind == "sum":
                    npref = npdt(np.sum(rows[r].astype(np.float64)))
                    rel = abs(float(gotv[r]) - float(npref)) / max(1.0, abs(float(npref)))
                    tol = 2e-5 if f.dtype == "f32" else 5e-2
                    if rel > tol:
                        print("FAIL reduce numpy:", f.name, "row", r, rel)
                        ok = False
                else:
                    fn = np.max if f.reduce_kind == "max" else np.min
                    npref = npdt(fn(rows[r]))
                    if not np.array_equal(np.array([gotv[r]]).view(np.uint8),
                                          np.array([npref]).view(np.uint8)):
                        print("FAIL reduce numpy:", f.name, "row", r, gotv[r], npref)
                        ok = False
            print("ok  %-22s %-5s n=%d R=%d reduce=%s" % (f.name, f.dtype, f.n, meta["R"], f.reduce_kind))
    shutil.rmtree(tmp, ignore_errors=True)
    print("offline:", "PASS" if ok else "FAIL")
    return ok


# ---------------------------------------------------------------------------
# 真机
# ---------------------------------------------------------------------------
def _adb(serial, args, timeout=90, input_data=None):
    return subprocess.run(["adb", "-s", serial] + args, capture_output=True,
                          timeout=timeout, input=input_data)


def _adb_push(serial, local, remote):
    r = _adb(serial, ["push", local, remote], timeout=60)
    if r.returncode != 0:
        raise RuntimeError("adb push failed: " + r.stderr.decode(errors="replace")[:200])


def _run_elf(serial, elf, kernel_args, timeout=25):
    remote_elf = REMOTE + "/" + os.path.basename(elf)
    _adb_push(serial, elf, remote_elf)
    inner = (
        "({ flock -x 0; cd %s; export LD_LIBRARY_PATH=%s; "
        "timeout 12 %s --elf %s %s; } 0< %s)"
        % (REMOTE, LD, RUNNER, remote_elf, " ".join(kernel_args), LOCK)
    )
    r = _adb(serial, ["shell", 'su -c "%s"' % inner.replace('"', '\\"')], timeout=timeout + 15)
    out = r.stdout.decode(errors="replace")
    err = r.stderr.decode(errors="replace")
    return out + ("\n[stderr]\n" + err if err.strip() else ""), r.returncode


def _pull(serial, remote, local, timeout=60):
    r = _adb(serial, ["exec-out", "su", "-c", "cat " + shlex.quote(remote)], timeout=timeout)
    if r.returncode != 0 or not r.stdout:
        raise RuntimeError("pull failed: " + r.stderr.decode(errors="replace")[:200])
    with open(local, "wb") as f:
        f.write(r.stdout)
    return local


def device_tests(serial, only=None, stop_on_fail=True):
    print("== device:", serial, "==")
    tmp = tempfile.mkdtemp(prefix="tileir_dev_")
    cases = build_cases(only)
    results = []
    for i, (kind, f, _a, _b) in enumerate(cases):
        meta, ref = make_inputs(kind, f, tmp, i)
        m = T.compile_func(f, out_dir=OUT_DIR, write=True)
        elf = m["elf_path"]
        # 推送输入文件到 REMOTE（basename 唯一化）
        tag = "kc_elem_" + f.name
        in_a = meta.get("a_path")
        in_b = meta.get("b_path")
        xp = meta.get("x_path")
        if kind == "reduce":
            in_a = xp
            in_b = None
        args = T.runner_args(m, in_a=in_a, in_b=in_b or in_a,
                             out_c=os.path.join(tmp, f.name, "c.bin"))
        argv = shlex.split(args)
        # runner_args 里 in_a/in_b/out_c 是本地路径；设备需远程路径，替换为 $REMOTE/<tag>_x.bin
        rem_a = REMOTE + "/" + tag + "_a.bin"
        rem_b = REMOTE + "/" + tag + "_b.bin"
        rem_c = REMOTE + "/" + tag + "_c.bin"
        def _remap(argv, in_a, in_b, rem_a, rem_b):
            out = []
            for a in argv:
                if a == in_a:
                    out.append(rem_a)
                elif in_b and a == in_b:
                    out.append(rem_b)
                elif a.endswith(":" + in_a):
                    out.append(a[:-len(in_a)] + rem_a)
                elif in_b and a.endswith(":" + in_b):
                    out.append(a[:-len(in_b)] + rem_b)
                else:
                    out.append(a)
            return out

        if kind == "pointwise":
            _adb_push(serial, in_a, rem_a)
            _adb_push(serial, in_b, rem_b)
            argv = _remap(argv, in_a, in_b, rem_a, rem_b)
        else:
            _adb_push(serial, xp, rem_a)
            # reduce runner_args: '--in-file X:<in_a>' 和 '--out-file X:<out_c>'
            argv = _remap(argv, in_a, in_b or "", rem_a, rem_b)
        # --out-file 参数值替换为远程 c.bin
        out_idx = argv.index("--out-file")
        argv[out_idx + 1] = argv[out_idx + 1].split(":")[0] + ":" + rem_c
        out, rc = _run_elf(serial, elf, argv)
        stream_sync = "StreamSync=0" in out and "DeviceSync=0" in out
        if not stream_sync:
            print("FAIL device %-22s rc=%d out=%s" % (f.name, rc, out.strip()[:400]))
            results.append((f.name, False, "streamsync/error"))
            if stop_on_fail:
                break
            continue
        local_c = os.path.join(tmp, f.name, "c_dev.bin")
        _pull(serial, rem_c, local_c)
        npdt = T.DT[f.dtype]["npdt"]
        got = np.fromfile(local_c, dtype=npdt)
        if kind == "pointwise":
            n = f.n
            exp = ref[:n]
            if len(got) < n:
                print("FAIL device %-22s short output %d < %d" % (f.name, len(got), n))
                results.append((f.name, False, "short"))
                continue
            got = got[:n]
            eq = np.array_equal(got.view(np.uint8), exp.view(np.uint8))
            if not eq:
                diff = np.flatnonzero(got.view(np.uint8) != exp.view(np.uint8))
                print("FAIL device %-22s mismatch bytes=%d first_idx=%s" %
                      (f.name, len(diff), diff[:4].tolist()))
                results.append((f.name, False, "mismatch"))
                if stop_on_fail:
                    break
            else:
                print("PASS device %-22s (%d elems bit-exact)" % (f.name, n))
                results.append((f.name, True, "bitexact"))
        else:
            W = 512
            R = meta["R"]
            pos = [r * W for r in range(R)]
            gotv = got[pos]
            refv = ref[pos]
            if np.array_equal(gotv.view(np.uint8), refv.view(np.uint8)):
                print("PASS device %-22s reduce(%s) R=%d bit-exact" % (f.name, f.reduce_kind, R))
                results.append((f.name, True, "bitexact"))
            else:
                print("FAIL device %-22s got=%s ref=%s" %
                      (f.name, gotv.tolist()[:4], refv.tolist()[:4]))
                results.append((f.name, False, "mismatch"))
                if stop_on_fail:
                    break
    shutil.rmtree(tmp, ignore_errors=True)
    npass = sum(1 for r in results if r[1])
    print("device: %d/%d PASS" % (npass, len(results)))
    return npass == len(results), results


# ---------------------------------------------------------------------------
# 性能/代码质量对比（tileir vs 手写 tile_kernels demo_add）
# ---------------------------------------------------------------------------
def perf_tests(serial, iters=20):
    """同形状对比 tileir 生成内核与手写 tile_kernels(demo_add) 的指令数/ELF 大小/耗时."""
    import xmnpu_kernels_tile as KT
    print("== perf vs hand-written tile_kernels ==")
    tmp = tempfile.mkdtemp(prefix="tileir_perf_")
    out = {}
    ok = True
    cases = [("f16", 1024, 512, 2), ("f32", 512, 512, 1), ("f32", 1024, 512, 2)]
    for dtype, n, W, R in cases:
        npdt = T.DT[dtype]["npdt"]
        base = os.path.join(tmp, "%s_%d" % (dtype, n))
        os.makedirs(base, exist_ok=True)
        a = _seed_f16(n, seed=1) if dtype == "f16" else _seed_f32(n, seed=1)
        b = _seed_f16(n, seed=2) if dtype == "f16" else _seed_f32(n, seed=2)
        a = a.astype(npdt); b = b.astype(npdt)
        pa = os.path.join(base, "a.bin"); pb = os.path.join(base, "b.bin")
        a.tofile(pa); b.tofile(pb)
        ref = T.interpret_func(T.pointwise("ref", dtype, n, T.add(T.ld("a"), T.ld("b")), width=W),
                               {"a": a, "b": b})["out"][:n]
        tag = "%s_%d" % (dtype, n)
        rem_a = REMOTE + "/perf_%s_a.bin" % tag
        rem_b = REMOTE + "/perf_%s_b.bin" % tag
        rem_c = REMOTE + "/perf_%s_c.bin" % tag
        _adb_push(serial, pa, rem_a)
        _adb_push(serial, pb, rem_b)
        result = {}
        # --- tileir ---
        f = T.pointwise("perf_add_%s_%d" % (dtype, n), dtype, n,
                        T.add(T.ld("a"), T.ld("b")), width=W)
        m = T.compile_func(f, out_dir=OUT_DIR, write=True)
        words_t, meta_t = T.kernel_words(f)
        t_args = shlex.split(T.runner_args(m, in_a=rem_a, in_b=rem_b, out_c=rem_c))
        t_out, _ = _run_elf(serial, m["elf_path"], t_args + ["--iters", str(iters)])
        ms_t = [float(x) for x in re.findall(r"\(([0-9.]+) ms\)", t_out)]
        # --- 手写 demo_add ---
        demo_elf = os.path.join(REPO, "artifacts", "xmnpu", "tile", "elfs",
                                "demo_add_%s_add.elf" % dtype)
        d_args = shlex.split(KT.demo_add_args(dtype, rows=R, width=512))
        d_args = [x.replace(":a.bin", ":" + rem_a).replace(":b.bin", ":" + rem_b)
                  if x.endswith("a.bin") or x.endswith("b.bin") else x for x in d_args]
        oi = d_args.index("--out-file")
        d_args[oi + 1] = d_args[oi + 1].split(":")[0] + ":" + rem_c
        d_out, _ = _run_elf(serial, demo_elf, d_args + ["--iters", str(iters)])
        ms_d = [float(x) for x in re.findall(r"\(([0-9.]+) ms\)", d_out)]
        # 校验 tileir 输出 bit-exact
        local_c = os.path.join(base, "tileir_c.bin")
        good = False
        try:
            _pull(serial, rem_c, local_c)
            got = np.fromfile(local_c, dtype=npdt)[:n]
            good = np.array_equal(got.view(np.uint8), ref.view(np.uint8))
        except Exception as e:  # noqa: BLE001
            t_out += "\n[pull error] %r" % (e,)
        result["tileir"] = {"elf": os.path.basename(m["elf_path"]),
                            "words": len(words_t), "elf_bytes": os.path.getsize(m["elf_path"]),
                            "ms": ms_t, "ms_tail_avg": (sum(ms_t[3:]) / len(ms_t[3:])) if len(ms_t) > 3 else None,
                            "ok": "StreamSync=0" in t_out and "DeviceSync=0" in t_out, "bitexact": good}
        # 校验手写输出 bit-exact
        local_dc = os.path.join(base, "demo_c.bin")
        good_d = False
        try:
            _pull(serial, rem_c, local_dc)
            gotd = np.fromfile(local_dc, dtype=npdt)[:n]
            good_d = np.array_equal(gotd.view(np.uint8), ref.view(np.uint8))
        except Exception as e:  # noqa: BLE001
            d_out += "\n[pull error] %r" % (e,)
        result["demo_add"] = {"elf": os.path.basename(demo_elf), "words": 112,
                              "elf_bytes": os.path.getsize(demo_elf),
                              "ms": ms_d, "ms_tail_avg": (sum(ms_d[3:]) / len(ms_d[3:])) if len(ms_d) > 3 else None,
                              "ok": "StreamSync=0" in d_out and "DeviceSync=0" in d_out, "bitexact": good_d}
        out[tag] = result
        ok = ok and result["tileir"]["ok"] and result["tileir"]["bitexact"] and result["demo_add"]["bitexact"]
        print("%-10s tileir: words=%3d elf=%dB tail_avg=%s ms | demo_add: words=112 elf=%dB tail_avg=%s ms | bitexact tileir=%s demo=%s"
              % (tag, result["tileir"]["words"], result["tileir"]["elf_bytes"],
                 "%.2f" % result["tileir"]["ms_tail_avg"] if result["tileir"]["ms_tail_avg"] else "?",
                 result["demo_add"]["elf_bytes"],
                 "%.2f" % result["demo_add"]["ms_tail_avg"] if result["demo_add"]["ms_tail_avg"] else "?",
                 good, good_d))
    # reduce（无手写等价内核，记录指令数与单次 launch 耗时供对比）
    rf = T.reduce_fn("perf_reduce_sum_f32_2048", "f32", "sum", 2048)
    rm = T.compile_func(rf, out_dir=OUT_DIR, write=True)
    rw, _ = T.kernel_words(rf)
    rn = 2048
    rx = _seed_f32(rn, seed=7)
    rpx = os.path.join(tmp, "reduce_x.bin")
    rx.tofile(rpx)
    rem_x = REMOTE + "/perf_reduce_x.bin"
    _adb_push(serial, rpx, rem_x)
    r_args = shlex.split(T.runner_args(rm, in_a=rem_x, in_b=rem_x,
                                       out_c=REMOTE + "/perf_reduce_c.bin"))
    r_out, _ = _run_elf(serial, rm["elf_path"], r_args + ["--iters", str(iters)])
    ms_r = [float(x) for x in re.findall(r"\(([0-9.]+) ms\)", r_out)]
    out["reduce_sum_f32_2048"] = {
        "elf": os.path.basename(rm["elf_path"]), "words": len(rw),
        "elf_bytes": os.path.getsize(rm["elf_path"]), "ms": ms_r,
        "ms_tail_avg": (sum(ms_r[3:]) / len(ms_r[3:])) if len(ms_r) > 3 else None,
        "ok": "StreamSync=0" in r_out and "DeviceSync=0" in r_out}
    print("%-10s tileir reduce: words=%d elf=%dB tail_avg=%s ms (no hand-written reduce baseline)"
          % ("f32_2048", len(rw), out["reduce_sum_f32_2048"]["elf_bytes"],
             "%.2f" % out["reduce_sum_f32_2048"]["ms_tail_avg"] if out["reduce_sum_f32_2048"]["ms_tail_avg"] else "?"))
    ok = ok and out["reduce_sum_f32_2048"]["ok"]
    shutil.rmtree(tmp, ignore_errors=True)
    jp = os.path.join(OUT_DIR, "perf.json")
    with open(jp, "w") as f:
        json.dump(out, f, indent=1)
    print("perf:", "PASS" if ok else "FAIL", "->", jp)
    return ok, out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--local", action="store_true")
    ap.add_argument("--device", action="store_true")
    ap.add_argument("--perf", action="store_true",
                    help="与手写 tile_kernels (demo_add_<dt>_add.elf) 对比指令数/耗时")
    ap.add_argument("--serial", default=DEVICE)
    ap.add_argument("--only", default=None)
    ap.add_argument("--keep-going", action="store_true")
    a = ap.parse_args(argv)
    if not a.local and not a.device and not a.perf:
        a.local = True
    ok = True
    if a.local:
        ok = offline_tests() and ok
    if a.device:
        dok, _ = device_tests(a.serial, a.only, stop_on_fail=not a.keep_going)
        ok = dok and ok
    if a.perf:
        pok, _ = perf_tests(a.serial)
        ok = pok and ok
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
