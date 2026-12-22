#!/usr/bin/env python3
"""本地测试：`tools/xmnpu_reduce_anyd.py`（P2 N0 reduce_anyd_v1，离线）。

覆盖：
 1. validate 诊断码/边界（R、D、dtype、kind、out_dtype、stride/TMA u16、
    尾恒等元子缓冲 16B 对齐 E_ALIGN）；
 2. 参考语义手算校验（块内 9 级配对树、块间平衡树、mean 末乘 1/D、尾恒等元）；
 3. 本地闭环 GC.compile_graph → GC.interpret vs 独立 numpy 参考逐字节 bit-exact
    （f16/f32、sum/mean/max/min、同/混合 out_dtype、C=1..512、尾 0/1/24/511、
    Rb=1/2、stride_a>D 视图、R=1 大 D 到 262144；max/min 的尾宽均满足 16B 对齐）；
 3b. R>7 行带安全切分（test_banding）：每生成内核 dispatch<=7、stock copy 仅作
     块搬运、subbuf 16B 对齐、Rb>7 row_fallback 展开、R=8/17/600/4096 本地对拍；
 4. plan 结构：buf/subbuf/node/edge 依赖（fill→tailcopy、valid→tailcopy、
    copy→reduce、reduce→combine、combine→final 全部可达；同 buffer 多写者串行）；
 5. ELF 确定性/共享/区分（同 R/尾宽共享；不同 R/dtype/out/kind 区分）；
 6. emit() 产物（plan/ELF/input/expected/meta；plan 无 hex；尺寸/sha 一致）；
 7. x 输入形式（ndarray (R,D)/(R,stride)、bytes、padding 垃圾/NaN 不影响结果）、
    非有限拒绝、错误形状/长度；
 7b. 真机最小抽样 8 例（emit_device_subset）：plan/ELF/input/expected/manifest
     + 唯一 ELF/内核规格（离线生成，不触设备）；
 8. CLI 一次子进程烟雾。

真机（显式）：`--device-dry-run` 打印命令；`--device-run` 需先 preflight PASS，
逐例持锁/flock/timeout 运行并写 device_results/summary.json（默认不执行）。

运行：`tools/mlvenv/bin/python tools/test_xmnpu_reduce_anyd.py [--local-only]`
（本任务 N0 仅本地，不触设备；--local-only 兼容仓库惯例，等同默认。）
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import xmnpu_reduce_anyd as RA  # noqa: E402
import xmnpu_elf as E            # noqa: E402

PASS = 0
FAIL = 0
FAILS = []


def check(cond, name, detail=""):
    global PASS, FAIL
    if cond:
        PASS += 1
        print("PASS", name)
    else:
        FAIL += 1
        FAILS.append((name, detail))
        print("FAIL", name, detail)


def make_x(R, D, dtype, seed=0, mode="rand", stride_a=None):
    rng = np.random.default_rng(seed)
    if mode == "max_neg":
        vals = -(np.abs(rng.standard_normal((R, D))) + 2.0)
    elif mode == "min_pos":
        vals = np.abs(rng.standard_normal((R, D))) + 2.0
    elif mode == "ones":
        vals = np.ones((R, D))
    elif mode == "ramp":
        vals = np.arange(R * D, dtype=np.float64).reshape(R, D) / 100.0
    else:
        vals = rng.standard_normal((R, D)) * (3.0 if dtype == "f16" else 1.0)
    if stride_a is None or stride_a == D:
        return vals.astype(RA.DT[dtype])
    full = np.full((R, stride_a), np.nan, dtype=RA.DT[dtype])
    full[:, :D] = vals.astype(RA.DT[dtype])
    return full


def expect_error(fn, code, name):
    try:
        fn()
    except RA.ReduceAnydError as exc:
        msg = str(exc)
        check(code in msg and "reduce_anyd[" in msg, name, "msg=%r" % msg)
    except Exception as exc:  # noqa: BLE001
        check(False, name, "wrong exception %s: %s" % (type(exc).__name__, exc))
    else:
        check(False, name, "no exception raised")


# ---------------------------------------------------------------------------
# 1. validate 诊断/边界
# ---------------------------------------------------------------------------
def test_validate():
    expect_error(lambda: RA.validate(0, 10), "E_R", "validate R=0 -> E_R")
    expect_error(lambda: RA.validate(65536, 10), "E_R", "validate R=65536 -> E_R")
    expect_error(lambda: RA.validate(True, 10), "E_R", "validate R=True -> E_R")
    expect_error(lambda: RA.validate(1, 0), "E_D", "validate D=0 -> E_D")
    expect_error(lambda: RA.validate(1, 262145), "E_D", "validate D=262145 -> E_D")
    expect_error(lambda: RA.validate(1, 10, dtype="i8"), "E_DTYPE",
                 "validate dtype=i8 -> E_DTYPE")
    expect_error(lambda: RA.validate(1, 10, kind="prod"), "E_KIND",
                 "validate kind=prod -> E_KIND")
    expect_error(lambda: RA.validate(1, 10, out_dtype="u8"), "E_OUT",
                 "validate out_dtype=u8 -> E_OUT")
    expect_error(lambda: RA.validate(2, 20, stride_a=19), "E_STRIDE",
                 "validate stride_a<D -> E_STRIDE")
    # TMA u16 行跨度限制（R>1）
    expect_error(lambda: RA.validate(2, 70000, stride_a=70000), "E_STRIDE_U16",
                 "validate R>1 D>65535 -> E_STRIDE_U16")
    expect_error(lambda: RA.validate(2, 100, stride_a=65536), "E_STRIDE_U16",
                 "validate R>1 stride_a=65536 -> E_STRIDE_U16")
    # 边界允许
    g = RA.validate(1, 262144, dtype="f16", kind="mean")
    check(g["C"] == 512 and g["tail"] == 0 and g["copy_mode"] == "single_row",
          "validate R=1 D=262144 allowed (C=512)", repr(g))
    g = RA.validate(65535, 65535, dtype="f32", kind="sum", stride_a=65535)
    check(g["C"] == 128 and g["tail"] == 1 and g["copy_mode"] == "row_strided",
          "validate R=2..65535 D=stride=65535 allowed", repr(g))
    g = RA.validate(3, 100, kind="max", dtype="f32")
    check(g["tail"] == 412
          and g["ident"] == -3.4028234663852886e38,
          "validate ident f32 max = -FLT_MAX", repr(g["ident"]))
    g = RA.validate(3, 104, kind="min", dtype="f16")
    check(g["ident"] == 65504.0 and g["tail_dst_off_bytes"] == 208
          and g["tail_dst_aligned"] is True,
          "validate ident f16 min = +65504 (D=104 aligned)", repr(g["ident"]))
    check(RA.validate(3, 512, kind="max")["ident"] is None,
          "validate no ident when D%512==0")
    check(RA.validate(3, 100, kind="sum")["ident"] is None,
          "validate no ident for sum/mean tail")


# ---------------------------------------------------------------------------
# 1b. 尾恒等元子缓冲 16B 对齐（E_ALIGN）
# ---------------------------------------------------------------------------
def test_tail_align():
    # 非对齐：max/min 且 tail>0 且 (w_last*ea)%16 != 0 → validate/make_ir/run_local 拒绝
    cases_bad = [
        (1, 1, "f32", "max", 4),       # w_last=1, 1*4=4
        (4, 513, "f32", "max", 4),     # w_last=1
        (4, 513, "f32", "min", 4),
        (2, 700, "f16", "min", 2),     # w_last=188, 188*2=376 %16=8
        (3, 100, "f16", "min", 2),     # w_last=100, 100*2=200 %16=8
        (1, 3, "f32", "max", 4),       # w_last=3, 12 %16=12
        (7, 510, "f32", "min", 4),     # w_last=510, 2040 %16=8
        (7, 514, "f16", "max", 2),     # w_last=2, 4 %16=4
    ]
    for (R, D, dt, kind, ea) in cases_bad:
        try:
            RA.validate(R, D, dtype=dt, kind=kind)
        except RA.ReduceAnydError as exc:
            msg = str(exc)
            C = (D + 511) // 512
            wl = D - (C - 1) * 512
            ok = ("E_ALIGN" in msg and ("w_last=%d" % wl) in msg
                  and ("%d*%d=%d" % (wl, ea, wl * ea)) in msg
                  and "mod 16" not in msg and (("%d %% 16 = %d" % (wl * ea, (wl * ea) % 16)) in msg))
            check(ok, "E_ALIGN message detail R=%d D=%d %s %s (w_last=%d off=%d)"
                  % (R, D, dt, kind, wl, wl * ea), msg)
        else:
            check(False, "E_ALIGN reject R=%d D=%d %s %s" % (R, D, dt, kind), "no error")
        x = make_x(R, D, dt, seed=81)
        expect_error(lambda R=R, D=D, dt=dt, kind=kind, x=x:
                     RA.run_local(R, D, x, dtype=dt, kind=kind),
                     "E_ALIGN", "run_local E_ALIGN R=%d D=%d %s %s" % (R, D, dt, kind))
        # reference 纯数学不受对齐限制：可算且有限
        ref = RA.reference(x, R, D, dtype=dt, kind=kind)
        check(ref.shape == (R,) and np.all(np.isfinite(ref)),
              "reference bypasses E_ALIGN R=%d D=%d %s %s" % (R, D, dt, kind))
        expect_error(lambda R=R, D=D, dt=dt, kind=kind, x=x:
                     RA.make_ir(R, D, dtype=dt, kind=kind, x=x),
                     "E_ALIGN", "make_ir E_ALIGN R=%d D=%d %s %s" % (R, D, dt, kind))
        # geo 字段在 check_tail_align=False 下仍如实标注
        g = RA.validate(R, D, dtype=dt, kind=kind, check_tail_align=False)
        check(g["has_ident"] is True and g["tail_dst_aligned"] is False
              and g["tail_dst_off_bytes"] == wl * ea,
              "geo marks unaligned R=%d D=%d %s %s" % (R, D, dt, kind), repr(
                  (g["tail_dst_off_bytes"], g["tail_dst_aligned"])))
    # 对齐：w_last*ea % 16 == 0 允许
    cases_ok = [
        (4, 516, "f32", "max"),   # w_last=4 -> 16
        (3, 100, "f32", "max"),   # w_last=100 -> 400
        (7, 1000, "f16", "max"),  # w_last=488 -> 976
        (2, 704, "f16", "min"),   # w_last=192 -> 384
        (1, 4, "f32", "max"),     # w_last=4 -> 16
        (1, 8, "f16", "min"),     # w_last=8 -> 16
        (4, 1024, "f32", "min"),  # D%512==0 无 tail（无 ident）
        (3, 104, "f16", "min"),   # w_last=104 -> 208
    ]
    for (R, D, dt, kind) in cases_ok:
        g = RA.validate(R, D, dtype=dt, kind=kind)
        check(g["tail_dst_aligned"] is True, "aligned allowed R=%d D=%d %s %s"
              % (R, D, dt, kind), repr(g["tail_dst_off_bytes"]))
        x = make_x(R, D, dt, seed=82)
        r = RA.run_local(R, D, x, dtype=dt, kind=kind)
        check(r["match"], "aligned local match R=%d D=%d %s %s" % (R, D, dt, kind))
    # sum/mean 不受对齐限制（不建 tail copy；尾零靠 buffer init=zero）
    for (R, D, dt, kind) in [(1, 1, "f32", "sum"), (4, 513, "f32", "sum"),
                             (4, 513, "f32", "mean"), (2, 700, "f16", "mean")]:
        g = RA.validate(R, D, dtype=dt, kind=kind)
        check(g["has_ident"] is False and g["tail_dst_off_bytes"] is None
              and g["tail_dst_aligned"] is True,
              "sum/mean no tail-align restriction R=%d D=%d %s %s"
              % (R, D, dt, kind))
        x = make_x(R, D, dt, seed=83)
        r = RA.run_local(R, D, x, dtype=dt, kind=kind)
        check(r["match"], "sum/mean local match R=%d D=%d %s %s" % (R, D, dt, kind))


# ---------------------------------------------------------------------------
# 2. 参考语义手算（独立实现，不复用模块内部函数）
# ---------------------------------------------------------------------------
def _manual_reduce(x32, kind, out_dtype="f32", dtype="f32"):
    R, D = x32.shape
    C = (D + 511) // 512
    mx = float(np.finfo(RA.DT[dtype]).max)
    ident = 0.0 if kind in ("sum", "mean") else (-mx if kind == "max" else mx)
    partials = [[] for _ in range(R)]
    for c in range(C):
        for r in range(R):
            vals = []
            for j in range(512):
                k = c * 512 + j
                if k < D:
                    vals.append(np.float32(x32[r, k]))
                else:
                    vals.append(np.float32(ident))
            w = 512
            while w > 1:
                nxt = []
                for j in range(0, w, 2):
                    a, b = vals[j], vals[j + 1]
                    if kind in ("sum", "mean"):
                        nxt.append(np.float32(a + b))
                    elif kind == "max":
                        nxt.append(a if a >= b else b)
                    else:
                        nxt.append(a if a <= b else b)
                vals = nxt
                w //= 2
            partials[r].append(np.float32(vals[0]))
    res = []
    for r in range(R):
        cur = partials[r]
        while len(cur) > 1:
            nxt = []
            for i in range(0, len(cur), 2):
                if i + 1 == len(cur):
                    nxt.append(cur[i])
                else:
                    a, b = cur[i], cur[i + 1]
                    if kind in ("sum", "mean"):
                        nxt.append(np.float32(a + b))
                    elif kind == "max":
                        nxt.append(a if a >= b else b)
                    else:
                        nxt.append(a if a <= b else b)
            cur = nxt
        v = np.float32(cur[0])
        if kind == "mean":
            v = np.float32(v * np.float32(1.0 / D))
        res.append(v)
    return np.array(res, dtype=np.float32).astype(RA.DT[out_dtype])


def test_reference_manual():
    # 尾恒等元所有负/正数
    x = np.full((3, 100), -5.0, dtype=np.float32)
    ref = RA.reference(x, 3, 100, dtype="f32", kind="max", out_dtype="f32")
    check(np.array_equal(ref, np.full(3, -5.0, np.float32)),
          "reference max all-negative tail keeps -5 (identity -FLT_MAX)",
          repr(ref))
    x = np.full((3, 100), 7.0, dtype=np.float32)
    ref = RA.reference(x, 3, 100, dtype="f32", kind="min", out_dtype="f32")
    check(np.array_equal(ref, np.full(3, 7.0, np.float32)),
          "reference min all-positive tail keeps +7 (identity +FLT_MAX)",
          repr(ref))
    # 手动逐标量参考对拍（D=513, mean, f32 输出；覆盖 tail=511 + 块间合并）
    rng = np.random.default_rng(11)
    x = rng.standard_normal((2, 513)).astype(np.float32)
    got = RA.reference(x, 2, 513, dtype="f32", kind="mean", out_dtype="f32")
    want = _manual_reduce(x, "mean", "f32", "f32")
    check(got.tobytes() == want.tobytes(), "reference mean D=513 f32 matches scalar manual",
          "%r vs %r" % (got, want))
    # 手动对拍 max/min/sum，f16 输入/输出
    x16 = rng.standard_normal((2, 700)).astype(np.float16)
    for kind in ("sum", "max", "min"):
        for odt in ("f32", "f16"):
            got = RA.reference(x16, 2, 700, dtype="f16", kind=kind, out_dtype=odt)
            want = _manual_reduce(x16.astype(np.float32), kind, odt, "f16")
            check(got.tobytes() == want.tobytes(),
                  "reference %s f16->%s D=700 matches scalar manual" % (kind, odt),
                  "%r vs %r" % (got, want))


# ---------------------------------------------------------------------------
# 3. 本地 bit-exact 矩阵
# ---------------------------------------------------------------------------
CASES = [
    # (R, D, dtype, kind, out_dtype, stride_a, mode, seed)
    (1, 1, "f32", "sum", "f32", None, "rand", 1001),
    (1, 1, "f16", "mean", "f16", None, "rand", 1002),
    (1, 4, "f32", "max", "f32", None, "max_neg", 1003),
    (1, 8, "f16", "min", "f16", None, "min_pos", 1004),
    (2, 4, "f32", "max", "f32", None, "max_neg", 1005),
    (2, 8, "f16", "min", "f16", None, "min_pos", 1006),
    (3, 7, "f16", "mean", "f32", None, "rand", 1007),
    (5, 300, "f32", "sum", "f16", 333, "rand", 1008),
    (5, 300, "f16", "mean", "f16", 344, "rand", 1009),
    (4, 512, "f32", "sum", "f32", None, "rand", 1010),
    (4, 512, "f16", "mean", "f16", None, "rand", 1011),
    (4, 516, "f32", "max", "f32", None, "max_neg", 1012),
    (4, 516, "f32", "min", "f32", None, "min_pos", 1013),
    (4, 513, "f16", "sum", "f32", None, "rand", 1014),
    (4, 513, "f32", "sum", "f32", None, "ones", 1015),
    (4, 1025, "f32", "mean", "f32", None, "rand", 1016),
    (7, 1000, "f32", "sum", "f16", None, "rand", 1017),
    (7, 1000, "f16", "max", "f16", None, "max_neg", 1018),
    (2, 704, "f16", "min", "f32", None, "min_pos", 1019),
    (513, 600, "f32", "max", "f32", None, "max_neg", 1020),
    (513, 600, "f16", "mean", "f32", None, "rand", 1021),
    (600, 512, "f32", "sum", "f32", None, "rand", 1022),
    (2, 65535, "f32", "sum", "f32", None, "rand", 1023),
    (1, 65540, "f32", "max", "f32", None, "max_neg", 1024),
    (1, 262144, "f32", "sum", "f32", None, "rand", 1025),
    (1, 262144, "f16", "mean", "f32", None, "rand", 1026),
    (3, 100, "f32", "max", "f32", None, "max_neg", 1027),
    (3, 104, "f16", "min", "f16", None, "min_pos", 1028),
    (4, 1024, "f16", "min", "f32", None, "min_pos", 1029),
    (2, 4096, "f32", "mean", "f32", None, "ramp", 1030),
]


def test_local_matrix():
    total = time.time()
    for (R, D, dtype, kind, out_dtype, stride_a, mode, seed) in CASES:
        x = make_x(R, D, dtype, seed=seed, mode=mode, stride_a=stride_a)
        t0 = time.time()
        r = RA.run_local(R, D, x, dtype=dtype, kind=kind, out_dtype=out_dtype,
                         stride_a=stride_a)
        dt = time.time() - t0
        tag = "R%d D%d %s %s->%s%s" % (
            R, D, dtype, kind, out_dtype,
            "" if stride_a is None else " s%d" % stride_a)
        info = r["info"]
        C = (D + 511) // 512
        tail = C * 512 - D
        Rb = (R + 511) // 512
        has_ident = tail > 0 and kind in ("max", "min")
        banded = R > RA.MAX_R_PER_NODE
        if banded:
            nb = (R + RA.BAND_ROWS - 1) // RA.BAND_ROWS
            exp_nodes = C + nb * (3 * C + (2 if has_ident else 0)) \
                + max(0, C - 1) + 1
        else:
            nb = 0
            exp_nodes = 3 * C + (2 if has_ident else 0)
        check(r["match"], "local bit-exact %s" % tag,
              "out=%r ref=%r" % (r["out"][:4], r["ref"][:4]))
        check(info["C"] == C and info["tail"] == tail and info["Rb"] == Rb
              and info["num_nodes"] == exp_nodes and info["banded"] == banded
              and info["num_bands"] == nb,
              "geometry %s" % tag,
              "C=%d tail=%d Rb=%d nodes=%d banded=%s nb=%d (exp C=%d tail=%d Rb=%d nodes=%d banded=%s nb=%d)"
              % (info["C"], info["tail"], info["Rb"], info["num_nodes"],
                 info["banded"], info["num_bands"], C, tail, Rb, exp_nodes,
                 banded, nb))
        check(info["num_combine_nodes"] == max(0, C - 1)
              and info["has_ident"] == has_ident,
              "combine/ident meta %s" % tag, repr(
                  (info["num_combine_nodes"], info["has_ident"])))
        check(len(r["out_bytes"]) == R * RA.EA[out_dtype]
              and r["out"].dtype == RA.DT[out_dtype]
              and r["out_bytes"] == r["ref_bytes"],
              "output bytes/dtype %s" % tag)
        # 唯一生成内核：reduce + (ident fill) 的每个不同 band 行数各 1 个，
        # 外加 final 1 个、C>1 时 combine 1 个（legacy 路径只有 1 种行数 R）
        n_rg = ((1 + (1 if R % RA.BAND_ROWS else 0)) if banded else 1)
        exp_kernels = n_rg * (1 + (1 if has_ident else 0)) + 1 \
            + (1 if C > 1 else 0)
        check(len(info["elf_kernels"]) == exp_kernels
              and len(set(info["elf_kernels"])) == exp_kernels,
              "elf kernel dedup count %s" % tag,
              "kernels=%r exp=%d" % (info["elf_kernels"], exp_kernels))
        check(info["elf_name"] and info["elf_name"].startswith("tile_")
              and info["elf_name"].endswith(".elf") and info["elf_bytes"] > 0,
              "elf metadata %s" % tag, repr(info["elf_name"]))
        _check_plan_order(r["plan"], "plan edges %s" % tag)
        if dt > 2.0:
            print("  (slow case %.2fs)" % dt)
    print("matrix cases=%d total %.2fs" % (len(CASES), time.time() - total))


# ---------------------------------------------------------------------------
# 4. plan 解析与依赖检查
# ---------------------------------------------------------------------------
def _parse_plan(plan):
    buffers = {}
    aliases = {}
    nodes = []
    edges = []
    for line in plan.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        tok = line.split()
        if tok[0] == "buf":
            buffers[tok[1]] = {"size": int(tok[2]), "init": tok[3]}
        elif tok[0] == "subbuf":
            aliases[tok[1]] = tok[2]
        elif tok[0] == "edge":
            edges.append((tok[1], tok[2]))
        elif tok[0] == "node":
            nid = tok[1]
            ins = set()
            outs = set()
            for t in tok:
                if t.startswith("arg=tma:"):
                    parts = t.split(":")
                    name = parts[1]
                    gid = int(parts[3])
                    if gid == 2:
                        outs.add(name)
                    else:
                        ins.add(name)
            nodes.append({"id": nid, "in": ins, "out": outs})
    def root(name):
        seen = set()
        while name in aliases and name not in seen:
            seen.add(name)
            name = aliases[name]
        return name
    for nd in nodes:
        nd["in"] = {root(n) for n in nd["in"]}
        nd["out"] = {root(n) for n in nd["out"]}
    return {"buffers": buffers, "aliases": aliases, "nodes": nodes,
            "edges": edges, "root": root}


def _check_plan_order(plan, name):
    p = _parse_plan(plan)
    nodes = p["nodes"]
    ids = [nd["id"] for nd in nodes]
    idx = {nid: i for i, nid in enumerate(ids)}
    adj = {nid: set() for nid in ids}
    for a, b in p["edges"]:
        if a in adj and b in adj:
            adj[a].add(b)
    # 闭包（图小，DFS per pair 足够；大 C 图仅对所需 pair 做缓存）
    cache = {}

    def reach(a, b):
        key = (a, b)
        if key in cache:
            return cache[key]
        stack = [a]
        seen = {a}
        ok = False
        while stack:
            cur = stack.pop()
            if cur == b:
                ok = True
                break
            for nxt in adj.get(cur, ()):
                if nxt not in seen:
                    seen.add(nxt)
                    stack.append(nxt)
        cache[key] = ok
        return ok

    writers = {}
    for nd in nodes:
        for b in nd["out"]:
            writers.setdefault(b, []).append(nd["id"])
    errors = []
    for nd in nodes:
        for b in nd["in"]:
            for w in writers.get(b, []):
                if w != nd["id"] and not reach(w, nd["id"]):
                    errors.append("input %s written by %s not ordered before %s"
                                  % (b, w, nd["id"]))
        for b in nd["out"]:
            for w in writers.get(b, ()):
                if w != nd["id"] and w in idx and nd["id"] in idx \
                        and idx[w] < idx[nd["id"]] and not reach(w, nd["id"]):
                    errors.append("write-write %s: earlier %s does not reach %s"
                                  % (b, w, nd["id"]))
    check(not errors, name, "; ".join(errors[:4]))


def test_plan_structure():
    # C=2 + tail + identity + combine：检查边存在且串行化
    rng = np.random.default_rng(31)
    x = rng.standard_normal((4, 1000)).astype(np.float32)
    r = RA.run_local(4, 1000, x, dtype="f32", kind="max")
    p = _parse_plan(r["plan"])
    ids = [nd["id"] for nd in p["nodes"]]
    check(len(ids) == 8, "plan nodes count R4 D1000 max = 8", repr(ids))
    edges = set(p["edges"])
    # n0 fill, n1/n2 valid copies, n3 tail copy, n4/n5 reduce, n6 combine, n7 final
    check(("n0_tile_pointwise", "n3_copy2d") in edges,
          "edge fill -> tail copy present", repr(sorted(edges)))
    check(("n2_copy2d", "n3_copy2d") in edges,
          "edge valid copy(last chunk) -> tail copy present (copy_last)", repr(sorted(edges)))
    check(("n3_copy2d", "n5_tile_reduce") in edges
          and ("n1_copy2d", "n4_tile_reduce") in edges,
          "edges copies -> reduces present", repr(sorted(edges)))
    check(("n4_tile_reduce", "n6_tile_pointwise") in edges
          and ("n5_tile_reduce", "n6_tile_pointwise") in edges,
          "edges reduces -> combine present", repr(sorted(edges)))
    check(("n6_tile_pointwise", "n7_tile_pointwise") in edges,
          "edge combine -> final present", repr(sorted(edges)))
    # subbuf 别名：tail copy 的 src（父 x）与 dst（父 x__c1，dst_off=w_last>0）
    al = p["aliases"]
    check(len(al) == 2, "two tail subbuf aliases (src+dst)", repr(al))
    src_al = [k for k, v in al.items() if v == "x"]
    dst_al = [k for k, v in al.items() if v == "x__c1"]
    check(len(src_al) == 1 and src_al[0].startswith("x__c1__")
          and len(dst_al) == 1 and dst_al[0].startswith("x__c1__"),
          "tail copy aliases parent x (src) and x__c1 (dst)", repr(al))
    # plan buf inits/尺寸
    b = p["buffers"]
    check(b["x"]["init"] == "in", "plan input buffer init downgraded to in", repr(b["x"]))
    check(b["x__c0"]["init"] == "zero" and b["x__c1"]["init"] == "zero",
          "chunk buffers init zero", repr((b["x__c0"], b["x__c1"])))
    check(b["x__c0"]["size"] == 4 * 512 * 4 and b["x__c1"]["size"] == 4 * 512 * 4,
          "chunk buffer size R*512*ea", repr((b["x__c0"], b["x__c1"])))
    check(b["y"]["init"] == "out" and b["y"]["size"] == max(4096, 512 * 4),
          "output buffer init out / capacity", repr(b["y"]))
    check(b["y__p0"]["init"] == "out" and b["y__p1"]["init"] == "out",
          "partial buffers init out", repr((b["y__p0"], b["y__p1"])))
    # 所有节点都有 tma args；tile 节点 3 desc；extra 正确
    check(all(len([t for t in line.split() if t.startswith("arg=")]) == 6
              for line in r["plan"].splitlines() if line.startswith("node ")),
          "all nodes have 6 args (3 TMA + 3 u32)")
    # R>512 多 Rb、C>2 的树结构由 _check_plan_order 在矩阵中逐例覆盖

    # C=1 sum：无 fill、无 tail、无 combine 边
    x = np.arange(12, dtype=np.float32).reshape(3, 4)
    r = RA.run_local(3, 4, x, dtype="f32", kind="sum")
    p = _parse_plan(r["plan"])
    check(len(p["nodes"]) == 3 and len(p["edges"]) == 2 and not p["aliases"],
          "C=1 sum plan: copy -> reduce -> final, no alias",
          repr((p["nodes"], p["edges"], p["aliases"])))


# ---------------------------------------------------------------------------
# 5. 确定性 / ELF 共享 / 区分
# ---------------------------------------------------------------------------

def _plan_node_rows(plan):
    """解析 plan node 行 -> [(id, elf, kernel, dispatch)]."""
    out = []
    for line in plan.splitlines():
        if not line.startswith("node "):
            continue
        toks = line.split()
        m = re.search(r"\bdispatch=(\d+)", line)
        out.append((toks[1], toks[2], toks[3],
                    int(m.group(1)) if m else -1))
    return out


def test_banding():
    """R>7 行带安全切分：本地 bit-exact + 节点行数/dispatch/对齐约束.

    覆盖 lead 要求的 R=8/17/600 与 tail/ident/stride，以及 Rb>7 的
    combine/final row_fallback 路径（R=4096）.
    """
    check(RA.MAX_R_PER_NODE == 7 and RA.BAND_ROWS == 4
          and RA.BAND_ROWS <= RA.MAX_R_PER_NODE,
          "banding constants: MAX_R_PER_NODE=7, BAND_ROWS=4",
          repr((RA.MAX_R_PER_NODE, RA.BAND_ROWS)))
    # 边界：R=7 走旧路径、R=8 进行带
    x7 = make_x(7, 512, "f32", seed=71)
    r7 = RA.run_local(7, 512, x7, dtype="f32", kind="sum")
    x8 = make_x(8, 512, "f32", seed=72)
    r8 = RA.run_local(8, 512, x8, dtype="f32", kind="sum")
    check(r7["match"] and r8["match"]
          and not r7["info"]["banded"] and r8["info"]["banded"]
          and r7["info"]["num_nodes"] == 3 and r8["info"]["num_nodes"] == 8
          and "x__b0_c0" not in r7["plan"] and "x__b0_c0" in r8["plan"],
          "banding boundary: R=7 legacy, R=8 banded",
          repr((r7["info"]["num_nodes"], r8["info"]["num_nodes"],
                r7["info"]["banded"], r8["info"]["banded"])))
    cases = [
        ("R8_sum", 8, 512, "f32", "sum", "f32", None, False),
        ("R17_min_f16_tail", 17, 104, "f16", "min", "f32", None, True),
        ("R17_max_tail24", 17, 1000, "f32", "max", "f32", None, True),
        ("R600_sum", 600, 512, "f32", "sum", "f32", None, False),
        ("R600_mean_tail_outf16", 600, 1000, "f32", "mean", "f16", None, False),
        ("R600_stride", 600, 300, "f32", "mean", "f32", 311, False),
        ("R8_mean_c2_f16", 8, 1024, "f16", "mean", "f16", None, False),
        ("R4096_rowfallback", 4096, 16, "f32", "sum", "f32", None, False),
    ]
    for (tag, R, D, dt, kind, od, sa, want_ident) in cases:
        x = make_x(R, D, dt, seed=80 + R + D, stride_a=sa)
        r = RA.run_local(R, D, x, dtype=dt, kind=kind, out_dtype=od,
                         stride_a=sa)
        check(r["match"], "banded local bit-exact %s" % tag,
              "out=%r ref=%r" % (r["out"][:4], r["ref"][:4]))
        info = r["info"]
        C = (D + 511) // 512
        Rb = (R + 511) // 512
        nb = (R + RA.BAND_ROWS - 1) // RA.BAND_ROWS
        has_ident = (C * 512 - D) > 0 and kind in ("max", "min")
        exp_nodes = C + nb * (3 * C + (2 if has_ident else 0)) \
            + max(0, C - 1) + 1
        exp_plan_nodes = exp_nodes + (C * (Rb - 1)
                                      if Rb > RA.MAX_R_PER_NODE else 0)
        check(info["banded"] and info["num_bands"] == nb
              and info["band_rows"] == RA.BAND_ROWS
              and info["num_nodes"] == exp_nodes
              and info["num_plan_nodes"] == exp_plan_nodes
              and info["has_ident"] == want_ident == has_ident
              and info["stage1_rows_per_node"] == RA.BAND_ROWS
              and info["combine_final_rows"] == Rb
              and info["combine_final_row_fallback"] == (Rb > RA.MAX_R_PER_NODE)
              and info["stock_copy_dispatch"] == R,
              "banded meta %s" % tag,
              "banded=%r nb=%d nodes=%d exp=%d Rb=%d rf=%r"
              % (info["banded"], info["num_bands"], info["num_nodes"],
                 exp_nodes, Rb, info["combine_final_row_fallback"]))
        pnodes = _plan_node_rows(r["plan"])
        check(len(pnodes) == info["num_plan_nodes"] == exp_plan_nodes,
              "banded plan node count %s" % tag,
              "%d vs %d (exp %d)" % (len(pnodes), info["num_plan_nodes"],
                                     exp_plan_nodes))
        # dispatch<=7 约束：只允许 stock DemoAddKernel 的块拷贝节点 dispatch>7
        big = [(i, k, d) for (i, _e, k, d) in pnodes if d > RA.MAX_R_PER_NODE]
        big_ok = all(k == "DemoAddKernel" for (_i, k, _d) in big) \
            and len(big) == C
        gen_dispatches = [d for (_i, _e, k, d) in pnodes
                          if k != "DemoAddKernel"]
        check(big_ok and gen_dispatches
              and max(gen_dispatches) <= RA.MAX_R_PER_NODE
              and min(gen_dispatches) >= 1,
              "banded dispatch<=7 for generated kernels %s" % tag,
              "big=%r gen=%r" % (big[:4], sorted(set(gen_dispatches))))
        # 所有 subbuf 基址字节偏移 16B 对齐
        offs = []
        for line in r["plan"].splitlines():
            if line.startswith("subbuf "):
                offs.append(int(line.split()[3]))
        check(all(o % 16 == 0 for o in offs),
              "banded subbuf offsets 16B aligned %s" % tag,
              "bad=%r" % [o for o in offs if o % 16 != 0][:8])
        if Rb > RA.MAX_R_PER_NODE:
            rf_nodes = [i for (i, _e, _k, _d) in pnodes if "__r" in i]
            check(len(rf_nodes) == Rb and info["combine_final_row_fallback"],
                  "row_fallback expands final %s (%d rows)" % (tag, Rb),
                  repr(rf_nodes[:4]))
        if tag == "R600_sum":
            p = _parse_plan(r["plan"])
            check(len(p["nodes"]) == 452 and len(p["aliases"]) == 298
                  and p["buffers"]["x__c0"]["size"] == 600 * 512 * 4
                  and p["buffers"]["y__p0"]["init"] == "zero"
                  and p["buffers"]["y__p0"]["size"] == 2 * 512 * 4,
                  "R600 banded plan structure (452 nodes/298 aliases/P zero)",
                  repr((len(p["nodes"]), len(p["aliases"]),
                        p["buffers"].get("y__p0"))))


def test_determinism_and_elf():
    rng = np.random.default_rng(41)
    x = rng.standard_normal((7, 1000)).astype(np.float16)
    r1 = RA.run_local(7, 1000, x, dtype="f16", kind="mean", out_dtype="f32")
    r2 = RA.run_local(7, 1000, x, dtype="f16", kind="mean", out_dtype="f32")
    check(r1["info"]["plan_sha256"] == r2["info"]["plan_sha256"]
          and r1["info"]["elf_sha256"] == r2["info"]["elf_sha256"]
          and r1["info"]["elf_name"] == r2["info"]["elf_name"],
          "deterministic plan/elf across builds")
    # 同 R 不同 D 但同尾宽共享 ELF：D=513 与 D=1025 尾宽均 511
    xa = make_x(4, 513, "f32", seed=51)
    xb = make_x(4, 1025, "f32", seed=52)
    ra = RA.run_local(4, 513, xa, dtype="f32", kind="sum")
    rb = RA.run_local(4, 1025, xb, dtype="f32", kind="sum")
    check(ra["match"] and rb["match"], "D=513/1025 local match")
    check(ra["info"]["tail"] == rb["info"]["tail"] == 511,
          "D=513/1025 same tail=511")
    check(ra["info"]["elf_sha256"] == rb["info"]["elf_sha256"],
          "same R/tail/dtype/kind share tile ELF", "%s vs %s"
          % (ra["info"]["elf_sha256"], rb["info"]["elf_sha256"]))
    check(ra["info"]["plan_sha256"] != rb["info"]["plan_sha256"]
          and ra["info"]["num_nodes"] != rb["info"]["num_nodes"],
          "different D produce different plans/node counts",
          "%d vs %d" % (ra["info"]["num_nodes"], rb["info"]["num_nodes"]))
    # D=1024 与 D=2048 无尾、同 R：共享 ELF
    rc = RA.run_local(4, 1024, make_x(4, 1024, "f32", seed=53),
                      dtype="f32", kind="sum")
    rd = RA.run_local(4, 2048, make_x(4, 2048, "f32", seed=54),
                      dtype="f32", kind="sum")
    check(rc["info"]["elf_sha256"] == rd["info"]["elf_sha256"],
          "D=1024/2048 (no tail) share tile ELF")
    check(rc["info"]["plan_sha256"] != rd["info"]["plan_sha256"],
          "D=1024/2048 plans differ")
    # R 变 → ELF 变
    re_ = RA.run_local(5, 513, make_x(5, 513, "f32", seed=55),
                       dtype="f32", kind="sum")
    check(re_["info"]["elf_sha256"] != ra["info"]["elf_sha256"],
          "different R changes tile ELF (reduce rows/combine rows)")
    # dtype/out/kind 变 → ELF 变
    rf = RA.run_local(4, 513, xa.astype(np.float16), dtype="f16", kind="sum")
    rg = RA.run_local(4, 513, xa, dtype="f32", kind="sum", out_dtype="f16")
    rh = RA.run_local(4, 516, make_x(4, 516, "f32", seed=56),
                      dtype="f32", kind="max")
    ri = RA.run_local(4, 513, xa, dtype="f32", kind="mean")
    shas = {ra["info"]["elf_sha256"], rf["info"]["elf_sha256"],
            rg["info"]["elf_sha256"], rh["info"]["elf_sha256"],
            ri["info"]["elf_sha256"]}
    check(len(shas) == 5, "dtype/out/kind all produce distinct tile ELFs",
          "%d distinct" % len(shas))
    # f16 输出与 f32 输出 ELF 不同（final cast 不同），但前三个 stage 共享函数名？
    check(set(ra["info"]["elf_kernels"]) != set(rh["info"]["elf_kernels"]),
          "max vs sum ELF kernel sets differ",
          "%r vs %r" % (ra["info"]["elf_kernels"], rh["info"]["elf_kernels"]))


# ---------------------------------------------------------------------------
# 6. emit()
# ---------------------------------------------------------------------------
def test_emit():
    tmp = tempfile.mkdtemp(prefix="reduce_anyd_emit_")
    try:
        rng = np.random.default_rng(61)
        x = rng.standard_normal((7, 1000)).astype(np.float32)
        r = RA.emit(7, 1000, tmp, x=x, dtype="f32", kind="max", out_dtype="f16")
        m = r["meta"]
        for key in ("plan", "elf", "input_bin", "expected_bin", "meta_json"):
            p = r[key]
            check(os.path.isfile(p) and os.path.getsize(p) > 0,
                  "emit file exists %s" % key, p)
        plan_txt = open(r["plan"]).read()
        check("buf x " in plan_txt and " hex:" not in plan_txt
              and " in\n" in plan_txt, "emitted plan has no hex init")
        elf_data = open(r["elf"], "rb").read()
        check(m["elf_sha256"] == __import__("hashlib").sha256(elf_data).hexdigest()
              and os.path.basename(r["elf"]) == m["elf"]
              and r["elf"].endswith(".elf"), "emitted ELF sha/name matches meta")
        from xmnpu_reduce_anyd import x_to_buffer
        geo = RA.validate(7, 1000, dtype="f32", kind="max", out_dtype="f16")
        xbuf, _ = x_to_buffer(x, geo)
        in_bytes = open(r["input_bin"], "rb").read()
        check(in_bytes[:len(xbuf)] == xbuf and len(in_bytes) >= len(xbuf),
              "emitted input bin prefix equals x buffer",
              "%d vs %d" % (len(in_bytes), len(xbuf)))
        exp = open(r["expected_bin"], "rb").read()
        ref = RA.reference(x, 7, 1000, dtype="f32", kind="max", out_dtype="f16")
        check(exp == ref.tobytes() and len(exp) == 7 * 2,
              "emitted expected bin equals reference bytes")
        meta = json.load(open(r["meta_json"]))
        check(meta["match"] is True and meta["R"] == 7 and meta["D"] == 1000
              and meta["kind"] == "max" and meta["dtype"] == "f32"
              and meta["out_dtype"] == "f16", "meta json fields")
        rl = RA.run_local(7, 1000, x, dtype="f32", kind="max", out_dtype="f16")
        check(plan_txt == rl["plan"] and m["plan_sha256"] == rl["info"]["plan_sha256"],
              "emitted plan identical to run_local plan")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# ---------------------------------------------------------------------------
# 7. x 输入形式 / 错误
# ---------------------------------------------------------------------------
def test_input_forms():
    R, D, sa = 3, 100, 128
    dtype = "f32"
    rng = np.random.default_rng(71)
    valid = rng.standard_normal((R, D)).astype(np.float32)
    full = np.full((R, sa), np.nan, dtype=np.float32)  # 填充列 NaN（应被忽略）
    full[:, :D] = valid
    r1 = RA.run_local(R, D, valid, dtype=dtype, kind="mean")
    r2 = RA.run_local(R, D, full, dtype=dtype, kind="mean", stride_a=sa)
    check(r2["match"] and r1["out_bytes"] == r2["out_bytes"],
          "ndarray (R,stride_a) with NaN padding matches contiguous")
    raw = full.tobytes()
    # bytes 前缀形式：row r 的 D 个有效值位于 r*sa
    prefix = full.reshape(-1)[:((R - 1) * sa + D)].tobytes()
    r3 = RA.run_local(R, D, prefix, dtype=dtype, kind="mean", stride_a=sa)
    check(r3["match"] and r3["out_bytes"] == r1["out_bytes"],
          "bytes prefix input with NaN padding matches")
    r4 = RA.run_local(R, D, prefix + b"\xde\xad\xbe\xef", dtype=dtype,
                      kind="mean", stride_a=sa)
    check(r4["match"] and r4["out_bytes"] == r1["out_bytes"],
          "bytes longer than needed trimmed/ignored")
    # (R,D) ndarray allowed even when stride_a>D（按 padded 构造）
    r5 = RA.run_local(R, D, valid, dtype=dtype, kind="mean", stride_a=sa)
    check(r5["match"] and r5["out_bytes"] == r1["out_bytes"],
          "ndarray (R,D) accepted with stride_a>D")
    # 错误路径
    expect_error(lambda: RA.run_local(R, D, np.zeros((D, R), np.float32),
                                      dtype=dtype, kind="sum"),
                 "E_XSHAPE", "wrong ndarray shape -> E_XSHAPE")
    expect_error(lambda: RA.run_local(R, D, b"\x00" * 10, dtype=dtype, kind="sum"),
                 "E_XBYTES", "short bytes -> E_XBYTES")
    bad = valid.copy()
    bad[1, 3] = np.nan
    expect_error(lambda: RA.run_local(R, D, bad, dtype=dtype, kind="sum"),
                 "E_NONFINITE", "NaN input -> E_NONFINITE")
    bad2 = valid.copy()
    bad2[0, 0] = np.inf
    expect_error(lambda: RA.run_local(R, D, bad2, dtype=dtype, kind="sum"),
                 "E_NONFINITE", "Inf input -> E_NONFINITE")
    expect_error(lambda: RA.run_local(R, D, 123, dtype=dtype, kind="sum"),
                 "E_XTYPE", "bad x type -> E_XTYPE")
    # 非法 buffer 名
    expect_error(lambda: RA.make_ir(2, 10, input_name="x-y"),
                 "E_NAME", "bad input_name -> E_NAME")
    expect_error(lambda: RA.make_ir(2, 10, input_name="z", output_name="z"),
                 "E_NAME", "same input/output name -> E_NAME")
    # make_ir(x=None) 不带 hex（plan-only 构造）；sum C=1: copy->reduce->final
    ir, info = RA.make_ir(2, 10, x=None)
    check(ir["inputs"][0]["init"] == "in" and info["num_nodes"] == 3,
          "make_ir x=None builds IR with init=in", repr(info["num_nodes"]))
    # max D=12 (w_last=12 → 48B 对齐，tail=500) 才有 fill+copy+tail+reduce+final=5
    ir2, info2 = RA.make_ir(2, 12, kind="max", x=None)
    check(info2["num_nodes"] == 5 and info2["has_ident"],
          "make_ir x=None max D=12 tail=500: fill+copy+tail+reduce+final=5",
          repr(info2["num_nodes"]))
    expect_error(lambda: RA.make_ir(2, 10, kind="max", x=None),
                 "E_ALIGN", "make_ir x=None max D=10 -> E_ALIGN (w_last*4=40B)")
    # stride padding 巨大有限值不影响
    full2 = full.copy()
    full2[:, D:] = 1e30
    r6 = RA.run_local(R, D, full2, dtype=dtype, kind="max", stride_a=sa)
    check(r6["match"], "huge finite padding columns do not affect result")


# ---------------------------------------------------------------------------
# 7b. 真机最小抽样清单（8 例；manifest + 规格；只产出文件，不触设备）
# ---------------------------------------------------------------------------
# (tag, R, D, dtype, kind, out_dtype, seed, 覆盖点)
DEV_SUBSET = [
    ("c1_sum_f32", 1, 512, "f32", "sum", "f32", 41,
     "最小 C=1 无尾 2 内核；R=1 single_row copy；基线"),
    ("c1_f16in_sum", 4, 512, "f16", "sum", "f32", 42,
     "C=1 f16 输入 + 混合 out_dtype f32（CVT 路径）"),
    ("c2_sum_f32", 4, 1024, "f32", "sum", "f32", 43,
     "C=2 无尾 3 内核；combine+final"),
    ("c2_sum_tail_outf16", 2, 513, "f32", "sum", "f16", 44,
     "C=2 尾=511（sum 不建 tail copy；不依赖对齐）；混合 out f16"),
    ("c2_max_f32_tail24", 4, 1000, "f32", "max", "f32", 45,
     "C=2 尾=24，w_last*4=96B 对齐；max 恒等元 fill+tail copy 4 内核"),
    ("c1_min_f16_tail", 3, 104, "f16", "min", "f32", 46,
     "C=1 尾=408，w_last*2=208B 对齐；f16 min 恒等元 + 混合 out f32"),
    ("c2_mean_f16", 7, 1024, "f16", "mean", "f32", 47,
     "C=2 无尾 mean；最终 mul(1/D) 与 f16→f32 转换"),
    ("rb2_sum_f32", 600, 512, "f32", "sum", "f32", 48,
     "C=1，Rb=2（R=600>512）；partial/combine 跨 2 行，只前 R 输出有效"),
]


def _elf_kernel_specs(elf_data):
    m = E.MidaElf.parse(elf_data)
    out = []
    for k in m.kernels:
        out.append({
            "name": k.name,
            "text_bytes": len(k.text),
            "words": len(k.text) // 4,
            "text_sha256": hashlib.sha256(k.text).hexdigest(),
            "abi": k.abi.hex(),
            "info": k.info.hex(),
            "arg_bytes": len(k.arg),
            "dsmem": k.dsmem,
        })
    return out


def _func_spec(tf):
    keys = ("name", "kind", "dtype", "n", "width", "rows", "stride_a", "stride_b",
            "stride_c", "in_dtype", "out_dtype", "compute", "reduce_kind", "expr",
            "params", "row_tiles")
    return {k: getattr(tf, k) for k in keys}


def emit_device_subset(out_dir, verbose=True):
    """生成 8 例最小真机抽样 plan/ELF/input/expected + manifest.json + 规格.

    只做本地生成与逐字节校验，不访问设备；guard/kcd2 入册与 lead 真机窗口由后续流程。
    """
    os.makedirs(out_dir, exist_ok=True)
    cases = []
    elfs = {}
    kernels = {}
    for (tag, R, D, dt, kind, od, seed, why) in DEV_SUBSET:
        x = make_x(R, D, dt, seed=seed)
        em = RA.emit(R, D, out_dir, x=x, dtype=dt, kind=kind, out_dtype=od, tag=tag)
        meta = em["meta"]
        rl = RA.run_local(R, D, x=x, dtype=dt, kind=kind, out_dtype=od)
        if not (em["match"] and rl["match"]
                and rl["info"]["plan_sha256"] == meta["plan_sha256"]):
            raise AssertionError("device subset emit/local mismatch: %s" % tag)
        plan_text = open(em["plan"]).read()
        if "hex:" in plan_text:
            raise AssertionError("plan embeds hex: %s" % tag)
        elf_data = open(em["elf"], "rb").read()
        elf_sha = hashlib.sha256(elf_data).hexdigest()
        if elf_sha != meta["elf_sha256"]:
            raise AssertionError("elf sha mismatch: %s" % tag)
        kspecs = _elf_kernel_specs(elf_data)
        base_elf = os.path.basename(em["elf"])
        funcs = rl["compiled"].get("tile_funcs") or {}
        if sorted(k["name"] for k in kspecs) != sorted(meta["elf_kernels"]):
            raise AssertionError("kernel names mismatch: %s" % tag)
        in_data = open(em["input_bin"], "rb").read()
        exp_data = open(em["expected_bin"], "rb").read()
        if len(exp_data) != R * RA.EA[meta["out_dtype"]]:
            raise AssertionError("expected bytes mismatch: %s" % tag)
        if hashlib.sha256(exp_data).hexdigest() != meta["expected_sha256"]:
            raise AssertionError("expected sha mismatch: %s" % tag)
        if len(in_data) != meta["input_bin_bytes"]:
            raise AssertionError("input file size mismatch: %s" % tag)
        # 唯一 ELF 聚合
        if base_elf in elfs and elfs[base_elf]["sha256"] != elf_sha:
            raise AssertionError("elf name collision: %s" % base_elf)
        ent = elfs.setdefault(base_elf, {
            "sha256": elf_sha, "bytes": len(elf_data),
            "kernels": [k["name"] for k in kspecs],
            "kernel_text_words": {k["name"]: k["words"] for k in kspecs},
            "kernel_text_sha256": {k["name"]: k["text_sha256"] for k in kspecs},
            "case_tags": [],
        })
        ent["case_tags"].append(tag)
        for k in kspecs:
            kent = kernels.setdefault(k["name"], {
                "elf": base_elf, "text_bytes": k["text_bytes"],
                "words": k["words"], "text_sha256": k["text_sha256"],
                "abi": k["abi"], "info": k["info"],
                "arg_bytes": k["arg_bytes"], "dsmem": k["dsmem"],
                "tir": _func_spec(funcs[k["name"]]) if k["name"] in funcs else None,
                "case_tags": [],
            })
            if k["name"] not in kernels or kent["text_sha256"] != k["text_sha256"]:
                raise AssertionError("kernel text mismatch: %s" % k["name"])
            kent["case_tags"].append(tag)
        cases.append({
            "tag": tag, "why": why, "R": R, "D": D, "dtype": dt,
            "out_dtype": od, "kind": kind, "seed": seed,
            "C": meta["C"], "tail": meta["tail"], "w_last": meta["w_last"],
            "Rb": meta["Rb"], "has_ident": meta["has_ident"],
            "tail_dst_off_bytes": meta["tail_dst_off_bytes"],
            "tail_dst_aligned": meta["tail_dst_aligned"],
            "num_nodes": meta["num_nodes"], "stride_a": meta["stride_a"],
            # R>7 行带安全切分元数据（rb2 真机大 R FAIL 后的保守 lowering）
            "banded": meta["banded"], "num_bands": meta["num_bands"],
            "band_rows": meta["band_rows"],
            "max_r_per_node": meta["max_r_per_node"],
            "stage1_rows_per_node": meta["stage1_rows_per_node"],
            "combine_final_rows": meta["combine_final_rows"],
            "combine_final_row_fallback": meta["combine_final_row_fallback"],
            "stock_copy_dispatch": meta["stock_copy_dispatch"],
            "match": em["match"] and rl["match"],
            "plan": {"file": os.path.basename(em["plan"]),
                     "bytes": len(plan_text),
                     "sha256": hashlib.sha256(plan_text.encode()).hexdigest(),
                     "nodes": len([l for l in plan_text.splitlines()
                                   if l.startswith("node ")]),
                     "subbufs": len([l for l in plan_text.splitlines()
                                     if l.startswith("subbuf ")])},
            "elf": {"file": base_elf, "bytes": len(elf_data), "sha256": elf_sha,
                    "kernels": sorted(meta["elf_kernels"]),
                    "kernel_specs": kspecs},
            "input": {"file": os.path.basename(em["input_bin"]),
                      "bytes": len(in_data),
                      "file_sha256": hashlib.sha256(in_data).hexdigest(),
                      "xbuf_sha256": meta["input_sha256"],
                      "buffer_size": rl["compiled"]["bufs"]["x"]["size"]},
            "expected": {"file": os.path.basename(em["expected_bin"]),
                         "bytes": len(exp_data),
                         "sha256": hashlib.sha256(exp_data).hexdigest(),
                         "out_buffer_size": rl["compiled"]["bufs"]["y"]["size"],
                         "values_hex": exp_data[:64].hex()},
        })
        if verbose:
            print("DEV %-22s R=%d D=%d %s %s->%s C=%d tail=%d nodes=%d ELF %s (%d B, %d k) plan %d B"
                  % (tag, R, D, dt, kind, od, meta["C"], meta["tail"],
                     meta["num_nodes"], base_elf, len(elf_data),
                     len(meta["elf_kernels"]), len(plan_text)))
    module_sha = {}
    for fname in ("xmnpu_reduce_anyd.py", "test_xmnpu_reduce_anyd.py"):
        fp = os.path.join(_HERE, fname)
        module_sha[fname] = hashlib.sha256(open(fp, "rb").read()).hexdigest()
    manifest = {
        "version": "reduce_anyd_device_subset_v1",
        "generated_by": "tools/test_xmnpu_reduce_anyd.py "
                        "--emit-device-subset DIR (offline; no device access)",
        "module_sha256": module_sha,
        "counts": {"cases": len(cases), "unique_elfs": len(elfs),
                   "unique_kernels": len(kernels)},
        "run_contract": {
            "compare": "out_y.bin 前 len(expected.bin) 字节逐字节等于 expected.bin；"
                       "其后为未使用 lane（不保证）",
            "input": "x 缓冲用 --in-file x:<tag>.in.bin（已按 buf size 零填充）；"
                     "expected 为 y 前 R*eo 字节",
            "elf_dir": "把唯一 ELF 放在 runner 同目录/--elf-dir 可解析处",
            "device_note": "真机需 kc-guard2 入册 + preflight PASS + lead 窗口 + "
                           ".devlock/flock/timeout/su -c；本次生成未触设备",
            "banding": "R>MAX_R_PER_NODE(7) 时：stock copy2d 块搬运保持单节点"
                       "（未改动的 DemoAddKernel，rb2 n0 R=600 真机逐字节正确）；"
                       "所有生成内核（tile_reduce/tile_pointwise）每节点 rows<=4"
                       "（band_rows=4<=7）且 dispatch<=7；combine/final 默认 "
                       "rows=Rb（<=7），Rb>7 时 row_fallback=True 展开单行 "
                       "dispatch=1；所有 subbuf 偏移 16B 对齐",
        },
        "cases": cases,
        "unique_elfs": {k: elfs[k] for k in sorted(elfs)},
        "unique_kernels": {k: kernels[k] for k in sorted(kernels)},
    }
    mpath = os.path.join(out_dir, "manifest.json")
    with open(mpath, "w") as fp:
        json.dump(manifest, fp, indent=1, sort_keys=True)
    if verbose:
        print("DEV_SUBSET cases=%d unique_elfs=%d unique_kernels=%d -> %s"
              % (len(cases), len(elfs), len(kernels), mpath))
    return manifest


def test_device_subset():
    tmp = tempfile.mkdtemp(prefix="ra_devsub_")
    try:
        man = emit_device_subset(tmp, verbose=False)
        # 8 例；rb2 R=600 改行带后其 reduce(rows=4,f32,sum) 与 c2_sum_f32 共享，
        # 唯一核 16 -> 15（原 rows=600 reduce 核不再存在），唯一 ELF 仍 8 个
        check(man["counts"] == {"cases": 8, "unique_elfs": 8, "unique_kernels": 15},
              "device subset: 8 cases, 8 unique ELFs, 15 unique kernels",
              repr(man["counts"]))
        rb2 = [c for c in man["cases"] if c["tag"] == "rb2_sum_f32"][0]
        check(rb2["banded"] and rb2["num_bands"] == 150 and rb2["band_rows"] == 4
              and rb2["max_r_per_node"] == 7 and rb2["num_nodes"] == 452
              and rb2["combine_final_rows"] == 2
              and not rb2["combine_final_row_fallback"]
              and rb2["stock_copy_dispatch"] == 600
              and rb2["plan"]["nodes"] == 452 and rb2["plan"]["subbufs"] == 298,
              "device subset: rb2 R=600 banded 452 nodes / 150 bands / 298 aligned subbufs",
              repr({k: rb2[k] for k in ("banded", "num_bands", "band_rows",
                                        "num_nodes", "combine_final_rows",
                                        "stock_copy_dispatch")}) + " plan="
              + repr(rb2["plan"]))
        check(len(rb2["elf"]["kernels"]) == 2
              and all(c["banded"] == (c["R"] > 7) for c in man["cases"]),
              "device subset: rb2 ELF 2 kernels; only R>7 cases banded",
              repr((rb2["elf"]["kernels"], [(c["tag"], c["R"], c["banded"])
                                            for c in man["cases"]])))
        all_ok = True
        for c in man["cases"]:
            all_ok = all_ok and c["match"] and c["plan"]["sha256"]
            pl = os.path.join(tmp, c["plan"]["file"])
            el = os.path.join(tmp, c["elf"]["file"])
            inp = os.path.join(tmp, c["input"]["file"])
            exp = os.path.join(tmp, c["expected"]["file"])
            all_ok = all_ok and os.path.exists(pl) and os.path.exists(el) \
                and os.path.exists(inp) and os.path.exists(exp)
            all_ok = all_ok and hashlib.sha256(open(el, "rb").read()).hexdigest() \
                == c["elf"]["sha256"]
            all_ok = all_ok and hashlib.sha256(open(inp, "rb").read()).hexdigest() \
                == c["input"]["file_sha256"]
            all_ok = all_ok and hashlib.sha256(open(exp, "rb").read()).hexdigest() \
                == c["expected"]["sha256"]
            all_ok = all_ok and ("hex:" not in open(pl).read())
        check(all_ok, "device subset: all files/sha/plan-no-hex/matches self-consistent")
        # 覆盖检查：C=1/2、有/无 tail、has_ident、Rb=1/2、dtype 组合
        cov = set((c["C"], c["tail"] > 0, c["has_ident"], c["Rb"]) for c in man["cases"])
        check((1, False, False, 1) in cov and (2, False, False, 1) in cov
              and (2, True, False, 1) in cov and (2, True, True, 1) in cov
              and (1, True, True, 1) in cov and (1, False, False, 2) in cov,
              "device subset covers C1/2 x tail x ident x Rb2", repr(cov))
        # manifest 重新读回一致
        man2 = json.load(open(os.path.join(tmp, "manifest.json")))
        check(man2["cases"] == man["cases"] and man2["unique_elfs"] == man["unique_elfs"],
              "device subset manifest roundtrip")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# ---------------------------------------------------------------------------
# 7c. 真机 8 例执行（默认关闭；必须显式 --device-run；先跑 preflight 要求 PASS）
# ---------------------------------------------------------------------------
DEV_SERIAL_DEFAULT = "192.168.233.158:5555"
DEV_DIR_DEFAULT = "/data/local/tmp/fsr4_npu/xmnpu/p2reduce"
DEV_RUNNER_DEFAULT = "/data/local/tmp/fsr4_npu/xmnpu/xmnpu_kgraph_run"
DEV_LOCK_DEFAULT = "/data/local/tmp/fsr4_npu/.devlock"
DEV_LD_PATH = "/data/local/tmp/fsr4_npu:/vendor/lib64:/system/lib64"


def device_command_plan(cand_dir, serial=None, dev_dir=DEV_DIR_DEFAULT,
                        runner_remote=DEV_RUNNER_DEFAULT, timeout_s=30):
    """Return (manifest, ensure_cmd, pushes, exec_by_tag, adb, serial) offline.

    push_steps: (src, remote) pairs (ELF deps first, then plans/inputs).
    exec_by_tag: tag -> (remote_case_dir, shell_cmd, case).
    """
    serial = serial or os.environ.get("SERIAL") or DEV_SERIAL_DEFAULT
    adb = os.environ.get("ADB") or shutil.which("adb") or "/usr/bin/adb"
    cand_dir = os.path.abspath(cand_dir)
    man = json.load(open(os.path.join(cand_dir, "manifest.json")))
    if man.get("version") != "reduce_anyd_device_subset_v1":
        raise RuntimeError("bad manifest version: %r" % (man.get("version"),))
    ensure = [adb, "-s", serial, "shell",
              "test -x %s && echo RUNNER_OK" % runner_remote]
    pushes = []
    for elf in sorted(man["unique_elfs"]):
        pushes.append((os.path.join(cand_dir, elf), dev_dir + "/" + elf))
    for stock in ("demo_add_f32_copy.elf", "demo_add_f16_copy.elf"):
        src = os.path.join(_HERE, "..", "artifacts", "xmnpu", "tile", "elfs", stock)
        pushes.append((os.path.normpath(src), dev_dir + "/" + stock))
    exec_by_tag = {}
    for c in man["cases"]:
        tag = c["tag"]
        if not re.match(r"^[A-Za-z0-9_]+$", tag):
            raise RuntimeError("bad tag: %r" % tag)
        rem = dev_dir + "/" + tag
        plan = os.path.join(cand_dir, c["plan"]["file"])
        inp = os.path.join(cand_dir, c["input"]["file"])
        pushes.append((plan, rem + "/" + c["plan"]["file"]))
        pushes.append((inp, rem + "/" + c["input"]["file"]))
        args = ["--plan", c["plan"]["file"], "--elf-dir", "..",
                "--in-file", "x:" + c["input"]["file"],
                "--out-file", "y:out_y.bin"]
        sh = ('su -c "{ flock -x 0; cd %s && LD_LIBRARY_PATH=%s '
              'timeout %d ../../xmnpu_kgraph_run %s; } 0< %s"'
              % (rem, DEV_LD_PATH, int(timeout_s), " ".join(args),
                 DEV_LOCK_DEFAULT))
        exec_by_tag[tag] = (rem, sh, c)
    return man, ensure, pushes, exec_by_tag, adb, serial


def print_device_plan(cand_dir, serial=None, dev_dir=DEV_DIR_DEFAULT):
    man, ensure, pushes, exec_by_tag, adb, serial = device_command_plan(
        cand_dir, serial=serial, dev_dir=dev_dir)
    print("# device subset dry-run: %d cases, %d pushes; adb=%s serial=%s dev_dir=%s"
          % (len(exec_by_tag), len(pushes), adb, serial, dev_dir))
    print("# ensure runner: %s" % " ".join(ensure))
    print("# mkdir: %s -s %s shell mkdir -p %s" % (adb, serial, dev_dir))
    for src, dst in pushes:
        print("%s -s %s push %s %s" % (adb, serial, src, dst))
    for tag, (rem, sh, c) in exec_by_tag.items():
        print("%s -s %s shell mkdir -p %s" % (adb, serial, rem))
        print("%s -s %s shell '%s'" % (adb, serial, sh))
        print("%s -s %s pull %s/out_y.bin <outdir>/%s.out_y.bin"
              % (adb, serial, rem, tag))
        print("# compare prefix %d B (expected sha256=%s)"
              % (c["expected"]["bytes"], c["expected"]["sha256"]))
    return 0


def run_device_subset(cand_dir, out_dir, serial=None, dev_dir=DEV_DIR_DEFAULT,
                      runner_remote=DEV_RUNNER_DEFAULT, timeout_s=30,
                      skip_preflight=False, log=print):
    """Execute the 8-case minimal subset on the device under .devlock.

    Requires a passing `xmnpu_preflight.py --allow-waiver` on cand_dir unless
    skip_preflight.  Never runs implicitly; only via --device-run.
    """
    cand_dir = os.path.abspath(cand_dir)
    out_dir = os.path.abspath(out_dir)
    os.makedirs(out_dir, exist_ok=True)
    if not skip_preflight:
        pf = os.path.join(_HERE, "xmnpu_preflight.py")
        r = subprocess.run([sys.executable, pf, "--allow-waiver", "--summary",
                            cand_dir], capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError("preflight FAIL on %s (rc=%d); refusing device run\n%s"
                               % (cand_dir, r.returncode, r.stdout[-2000:]))
    man, ensure, pushes, exec_by_tag, adb, serial = device_command_plan(
        cand_dir, serial=serial, dev_dir=dev_dir, runner_remote=runner_remote,
        timeout_s=timeout_s)

    def run(cmd, check=True, timeout=120):
        rr = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        if check and rr.returncode != 0:
            raise RuntimeError("cmd failed rc=%d: %s\n%s%s"
                               % (rr.returncode, " ".join(cmd), rr.stdout,
                                  rr.stderr))
        return rr

    r = run([adb, "-s", serial, "shell", "echo DEV_OK"], check=False, timeout=30)
    if "DEV_OK" not in (r.stdout + r.stderr):
        raise RuntimeError("device not healthy: %s" % (r.stdout + r.stderr)[:500])
    r = run(ensure, check=False, timeout=30)
    if "RUNNER_OK" not in (r.stdout + r.stderr):
        raise RuntimeError("remote runner missing/not executable: %s"
                           % runner_remote)
    run([adb, "-s", serial, "shell", "mkdir -p %s" % dev_dir])
    for src, dst in pushes:
        if not os.path.exists(src):
            raise RuntimeError("missing local file: %s" % src)
        r = run([adb, "-s", serial, "push", src, dst], check=False, timeout=120)
        if r.returncode != 0:
            raise RuntimeError("push failed %s -> %s: %s%s"
                               % (src, dst, r.stdout, r.stderr))
    results = []
    ok = 0
    for tag, (rem, sh, c) in exec_by_tag.items():
        log_dir = os.path.join(out_dir, tag)
        os.makedirs(log_dir, exist_ok=True)
        r = run([adb, "-s", serial, "shell", sh], check=False, timeout=90)
        run_log = r.stdout + r.stderr
        with open(os.path.join(log_dir, "runner.log"), "w") as fp:
            fp.write(run_log)
        out_local = os.path.join(log_dir, "out_y.bin")
        if os.path.exists(out_local):
            os.remove(out_local)
        run([adb, "-s", serial, "pull", rem + "/out_y.bin", out_local],
            check=False, timeout=60)
        exp_path = os.path.join(cand_dir, c["expected"]["file"])
        exp = open(exp_path, "rb").read()
        n = len(exp)
        got = open(out_local, "rb").read() if os.path.exists(out_local) else b""
        prefix_ok = len(got) >= n and got[:n] == exp
        if prefix_ok:
            ok += 1
        sha_got = hashlib.sha256(got).hexdigest() if got else ""
        results.append({
            "tag": tag, "pass": prefix_ok, "rc": r.returncode,
            "expected_bytes": n, "out_bytes": len(got),
            "expected_sha256": c["expected"]["sha256"],
            "out_sha256": sha_got,
            "prefix_sha256": hashlib.sha256(got[:n]).hexdigest()
            if len(got) >= n else "",
            "runner_log_tail": "\n".join(run_log.splitlines()[-8:]),
        })
        log("DEV %-22s %s out=%d B %s" % (tag, "PASS" if prefix_ok else "FAIL",
                                          len(got), sha_got[:16]))
        if not prefix_ok:
            log("  log tail: %s" % " | ".join(run_log.splitlines()[-4:]))
    summary = {
        "version": "reduce_anyd_device_results_v1",
        "cand_dir": cand_dir, "serial": serial, "dev_dir": dev_dir,
        "runner_remote": runner_remote,
        "passed": ok, "total": len(exec_by_tag),
        "results": results,
    }
    with open(os.path.join(out_dir, "summary.json"), "w") as fp:
        json.dump(summary, fp, indent=1, sort_keys=True)
    log("DEVICE RESULT %d/%d -> %s" % (ok, len(exec_by_tag),
                                       os.path.join(out_dir, "summary.json")))
    return 0 if ok == len(exec_by_tag) else 1


def test_device_command_plan():
    tmp = tempfile.mkdtemp(prefix="ra_devplan_")
    try:
        emit_device_subset(tmp, verbose=False)
        man, ensure, pushes, exec_by_tag, adb, serial = device_command_plan(
            tmp, serial="SERIAL_TEST", dev_dir="/d/p2")
        check(len(exec_by_tag) == 8 and len(pushes) == 10 + 16,
              "device plan: 8 exec, 26 pushes (8 ELF + 2 stock + 8 plans + 8 inputs)",
              (len(exec_by_tag), len(pushes)))
        check(serial == "SERIAL_TEST" and ensure[-1].endswith("echo RUNNER_OK"),
              "device plan: ensure command carries runner check")
        ok = True
        for tag, (rem, sh, c) in exec_by_tag.items():
            ok = ok and rem == "/d/p2/" + re.sub(r"[^A-Za-z0-9_]", "", tag)
            ok = ok and "flock -x 0" in sh and "timeout 30" in sh
            ok = ok and "../../xmnpu_kgraph_run --plan" in sh
            ok = ok and "--elf-dir .." in sh
            ok = ok and ("--in-file x:%s" % c["input"]["file"]) in sh
            ok = ok and "--out-file y:out_y.bin" in sh
            ok = ok and ("0< " + DEV_LOCK_DEFAULT) in sh
        check(ok, "device plan: every exec uses flock/timeout/elf-dir/runner/lock")
        pf = os.path.join(_HERE, "xmnpu_preflight.py")
        r = subprocess.run([sys.executable, pf, "--allow-waiver", "--summary", tmp],
                           capture_output=True, text=True)
        if r.returncode != 0:
            raised = False
            try:
                run_device_subset(tmp, os.path.join(tmp, "res"))
            except RuntimeError as exc:
                raised = "preflight FAIL" in str(exc)
            check(raised, "device run refuses when preflight FAIL (unregistered)")
        else:
            check(True, "device run preflight PASS (already registered)")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# ---------------------------------------------------------------------------
# 8. CLI 子进程烟雾
# ---------------------------------------------------------------------------
def test_cli_smoke():
    cmd = [sys.executable, os.path.join(_HERE, "xmnpu_reduce_anyd.py"),
           "--R", "3", "--D", "700", "--dtype", "f16", "--kind", "mean",
           "--out-dtype", "f32", "--seed", "7"]
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    out = p.stdout
    check(p.returncode == 0 and "match: True" in out
          and '"tail": 324' in out and '"C": 2' in out,
          "CLI local run smoke", "rc=%d stderr=%s out=%s"
          % (p.returncode, p.stderr[-200:], out[-200:]))


_GENERATED_FILE_RE = re.compile(
    r"^(tile_[0-9a-f]{12}\.(elf|recipe\.json)"
    r"|[A-Za-z0-9_]+\.(xkg|in\.bin|expected\.bin|meta\.json)"
    r"|manifest\.json)$")


def clean_generated_dir(out_dir):
    """只删除本工具生成的文件（old ELF/plan/inputs/meta/manifest）."""
    removed = []
    if os.path.isdir(out_dir):
        for fn in sorted(os.listdir(out_dir)):
            if _GENERATED_FILE_RE.match(fn):
                p = os.path.join(out_dir, fn)
                if os.path.isfile(p):
                    os.remove(p)
                    removed.append(fn)
    return removed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--local-only", action="store_true",
                    help="compat flag (N0 is offline/local only)")
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--emit-device-subset", metavar="DIR", nargs="?", default=None,
                    const=os.path.join(_HERE, "..", "artifacts", "xmnpu",
                                       "p2reduce", "device_candidates"),
                    help="offline: emit 8-case minimal device subset + manifest.json "
                         "into DIR (no device access, no tests)")
    ap.add_argument("--device-run", action="store_true",
                    help="run the 8-case subset on device (needs preflight PASS, "
                         "seldev .devlock/flock/timeout; explicit only)")
    ap.add_argument("--device-dir", default=os.path.join(
        _HERE, "..", "artifacts", "xmnpu", "p2reduce", "device_candidates"))
    ap.add_argument("--device-out", default=os.path.join(
        _HERE, "..", "artifacts", "xmnpu", "p2reduce", "device_results"))
    ap.add_argument("--device-dry-run", action="store_true",
                    help="print device commands for the 8-case subset; no adb")
    ap.add_argument("--device-skip-preflight", action="store_true",
                    help="debug only: skip preflight gate before device run")
    args = ap.parse_args()
    if args.emit_device_subset is not None:
        removed = clean_generated_dir(args.emit_device_subset)
        if removed:
            print("removed %d stale generated files from %s"
                  % (len(removed), args.emit_device_subset))
        man = emit_device_subset(args.emit_device_subset, verbose=True)
        print("emitted %d cases -> %s" % (man["counts"]["cases"],
                                          args.emit_device_subset))
        return
    if args.device_dry_run:
        return print_device_plan(args.device_dir)
    if args.device_run:
        sys.exit(run_device_subset(args.device_dir, args.device_out,
                                   skip_preflight=args.device_skip_preflight))
    del args
    t0 = time.time()
    test_validate()
    test_tail_align()
    test_reference_manual()
    test_local_matrix()
    test_plan_structure()
    test_banding()
    test_determinism_and_elf()
    test_emit()
    test_device_subset()
    test_device_command_plan()
    test_input_forms()
    test_cli_smoke()
    total = PASS + FAIL
    print("=" * 60)
    print("reduce_anyd tests: %d/%d PASS, %d FAIL (%.2fs)"
          % (PASS, total, FAIL, time.time() - t0))
    if FAILS:
        for name, detail in FAILS:
            print("  FAIL:", name, detail)
        sys.exit(1)


if __name__ == "__main__":
    main()
