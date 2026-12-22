#!/usr/bin/env python3
"""GC TILE 分支 `row_fallback` 逐行展开测试（kc-elem task-75 集成）.

- 默认路径（无 `row_fallback` 字段）逐字节不变：rows>1 仍单节点 dispatch=R，
  rows==1/宽行仍原样（含列向 tile+subbuf）。
- `row_fallback: True`（显式 opt-in，tile_pointwise v1，rows=R∈[2,512], width<=512,
  紧凑行 stride_*=width）：单行视图 ELF + R 个单行单 pass 节点
  `n<idx>_tile_pointwise__r{r}`；r>=1 的 A/B/P/C 经 plan `subbuf` 别名切片
  （含显式第 4 元 size）；producer→r0、r→r+1 串行边；TMA P1/P2/P3 用 R=1；
  interpret 仍按原始 rows=R 节点（与逐行展开等价的 numpy 参考）。
- 负例：rows==1 / rows 缺省 / rows>512 / width>512 / stride!=width /
  n!=rows*width / row_tiles / row_params / 非 tile_pointwise / node_nodes/node_node。

用法：
  tools/mlvenv/bin/python tools/test_xmnpu_tileir_rowfallback.py   # 本地 selftest（无设备操作）
"""
import hashlib
import os
import sys

import numpy as np

WS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(WS, "tools"))
import xmnpu_graph_compiler as GC
import xmnpu_tileir as T
import xmnpu_tileir_ops as TO

A, M, L, P, RP, C = T.add, T.mul, T.ld, T.param, T.rowparam, T.c

# 默认无字段路径 + row_fallback 新 ELF/plan 的冻结指纹（GC TILE row_fallback 集成时记录；
# 默认路径指纹须与集成前完全一致，row_fallback 指纹为本次新增基线）。
GOLDEN = {
    # 默认 rows=4 scalar f32（单节点 dispatch=4）
    "default_rows4_scalar": {
        "plan_sha256": "61b75168e1df9f77ab36a5b92e2a0f08970fbbd1eaf14bab02bcee71f831e0f7",
        "elf_sha256": "850c3700430daeccacd083e793812a511e42d2d816a83011e57ae14cbdd1533e",
        "elf_name": "tile_a268a0f1ac25.elf",
        "kernel": "tile_a268a0f1ac",
    },
    # 默认 rows=4 rowparam f32（c15 同类，单节点 dispatch=4）
    "default_rows4_rowparam": {
        "plan_sha256": "a3ea39abeed7d781a7bdb4be8f35102f477c01f454085df4b951105bbb0dc644",
        "elf_sha256": "6d676a94472269502bcc6c6ff7a1d4154f54641f150b57da851aea06968cd60e",
        "elf_name": "tile_b32fe94487d1.elf",
        "kernel": "tile_b32fe94487",
    },
    # 默认 rows=1 scalar f32 单节点（c02 同类）
    "default_rows1_scalar": {
        "plan_sha256": "b1e1e33dc76e5a6304369672d4f6a0502c70d76726c5b45724f24fa10ffce70d",
        "elf_sha256": "9028b0fa9509f2a37da2389824df9b2e499f8407c3bf16ba9fca87ac198583e7",
        "elf_name": "tile_7c787be4d3bf.elf",
        "kernel": "tile_7c787be4d3",
    },
    # row_fallback scalar f32 rows=4 width=256
    "fb_scalar": {
        "plan_sha256": "7d992626ae5b853e62ddfed60a1bfda94034312ba981c5b978cc882e97f9726b",
        "elf_sha256": "9028b0fa9509f2a37da2389824df9b2e499f8407c3bf16ba9fca87ac198583e7",
        "elf_name": "tile_7c787be4d3bf.elf",
        "kernel": "tile_7c787be4d3",
    },
    # row_fallback rowparam f32 rows=4 width=256 kW=2
    "fb_rowparam": {
        "plan_sha256": "84d8f0491d95714534308c2b2ac2b3049a991045d4f3a759b56aed3ae4c1db30",
        "elf_sha256": "c87ec5695e57978c930896f5e5c222276d983aad0ccb76e31184badef60051e9",
        "elf_name": "tile_7148b066d648.elf",
        "kernel": "tile_7148b066d6",
    },
    # row_fallback f16->u8 rowparam rows=3 width=128 kW=2
    "fb_f16u8": {
        "plan_sha256": "c4757c358984e6fc7843f29cea6385816f9cedbdd9234d17703e626dc6fb82de",
        "elf_sha256": "170d58efa0102dded1311b322d3cd123ae572ca0f683ea38be0234debe3a11b8",
        "elf_name": "tile_fc6903def60a.elf",
        "kernel": "tile_fc6903def6",
    },
}


def inp(name, raw):
    return {"name": name, "bytes": len(raw), "init": "hex:" + raw.hex()}


def out_bytes(env, name, nbytes):
    return bytes(env[name][:nbytes])


def elf_sha(comp):
    funcs = comp["tile_funcs"]
    return hashlib.sha256(T.elf_bytes_for_funcs(list(funcs.values()))).hexdigest()


def plan_sha(comp):
    return hashlib.sha256(comp["plan"].encode("utf-8")).hexdigest()


def plan_lines(comp):
    return [ln for ln in comp["plan"].splitlines() if ln.strip()]


def make_scalar_ir(rows=4, width=256, row_fallback=False, seed=11):
    x = np.random.default_rng(seed).normal(size=rows * width).astype("<f4")
    nd = {"op": "tile_pointwise", "in": ["x"], "out": "y",
          "in_dtype": "f32", "out_dtype": "f32", "width": width, "rows": rows,
          "expr": A(M(L("a"), P(6)), P(7)), "p6": 1.5, "p7": -0.25}
    if row_fallback:
        nd["row_fallback"] = True
    ir = {"inputs": [inp("x", x.tobytes())], "nodes": [nd], "outputs": ["y"]}
    exp = (x.reshape(rows, width) * np.float32(1.5) + np.float32(-0.25)).astype("<f4").tobytes()
    return ir, nd, x, exp


def make_rowparam_ir(rows=4, width=256, kw=2, row_fallback=False, seed=12):
    x = np.random.default_rng(seed).normal(size=rows * width).astype("<f4")
    if kw == 2:
        p = np.random.default_rng(seed + 1).normal(size=(rows, kw)).astype("<f4")
        expr = A(M(L("a"), RP(0)), RP(1))
        exp = (x.reshape(rows, width) * p[:, 0:1] + p[:, 1:2]).astype("<f4")
    else:
        p = np.random.default_rng(seed + 1).normal(size=(rows, kw)).astype("<f4")
        expr = A(L("a"), RP(0))
        exp = (x.reshape(rows, width) + p[:, 0:1]).astype("<f4")
    nd = {"op": "tile_pointwise", "in": ["x", "p"], "out": "y",
          "in_dtype": "f32", "out_dtype": "f32", "width": width, "rows": rows,
          "expr": expr}
    if row_fallback:
        nd["row_fallback"] = True
    ir = {"inputs": [inp("x", x.tobytes()), inp("p", p.tobytes())],
          "nodes": [nd], "outputs": ["y"]}
    return ir, nd, x, p, exp.astype("<f4").tobytes()


def make_f16u8_ir(rows=3, width=128, row_fallback=True, seed=13):
    x = np.random.default_rng(seed).normal(size=rows * width).astype("<f2")
    p = np.random.default_rng(seed + 1).uniform(0.5, 1.5, size=(rows, 2)).astype("<f4")
    nd = {"op": "tile_pointwise", "in": ["x", "p"], "out": "y",
          "in_dtype": "f16", "out_dtype": "u8", "width": width, "rows": rows,
          "expr": A(M(L("a"), RP(0)), RP(1))}
    if row_fallback:
        nd["row_fallback"] = True
    ir = {"inputs": [inp("x", x.tobytes()), inp("p", p.tobytes())],
          "nodes": [nd], "outputs": ["y"]}
    return ir, nd, x, p


def node_entries(comp):
    return [ln for ln in plan_lines(comp) if ln.startswith("node ")]


def subbufs(comp):
    return [ln for ln in plan_lines(comp) if ln.startswith("subbuf ")]


def edges(comp):
    return [ln for ln in plan_lines(comp) if ln.startswith("edge ")]


def field(tok, key):
    pref = key + "="
    for t in tok.split():
        if t.startswith(pref):
            return t[len(pref):]
    return None


def node_token(line):
    # node ID ELF KERNEL ...
    return line.split()[1:4]


def check_freeze(key, comp, fails):
    """核对冻结指纹（首次运行打印实测值；不一致报失败）."""
    g = GOLDEN[key]
    vals = {
        "plan_sha256": plan_sha(comp),
        "elf_sha256": elf_sha(comp),
        "elf_name": comp["tile_elf"],
        "kernel": list(comp["tile_funcs"].keys())[0] if comp["tile_funcs"] else None,
    }
    for k, v in vals.items():
        if g.get(k) is None:
            g[k] = v
        elif g[k] != v:
            fails.append("%s: %s changed %s -> %s" % (key, k, g[k], v))


def run_tests():
    fails = []
    steps = []

    def step(name, fn):
        n0 = len(fails)
        try:
            fn()
        except Exception as e:
            fails.append("%s: EXC %s: %s" % (name, type(e).__name__, e))
        steps.append((name, len(fails) == n0))

    def assert_eq(a, b, msg=""):
        if a != b:
            raise AssertionError("%s: %r != %r" % (msg, a, b))

    # ---------------- 默认路径：无 row_fallback 字段（逐字节不变） ----------------
    def t_default_rows4_scalar():
        ir, nd, x, exp = make_scalar_ir(rows=4, width=256, row_fallback=False)
        comp = GC.compile_graph(ir)
        lines = plan_lines(comp)
        nl = node_entries(comp)
        assert_eq(len(nl), 1, "default rows=4 must stay single node")
        assert_eq(subbufs(comp), [], "default rows=4 must have no subbuf")
        assert_eq(edges(comp), [], "default rows=4 must have no edges")
        nid, elf, kern = node_token(nl[0])
        assert_eq(nid, "n0_tile_pointwise", "node id")
        assert_eq(field(nl[0], "dispatch"), "4", "default rows=4 dispatch=R")
        # block/dispatch 等 extra 字段在 node 行
        assert "block=512" in nl[0] and "traversal=0" in nl[0], "extra"
        # TMA: P1=(stride,R,1) 即 256,4,1；P2=256,4,1,1；P3=256,1,1,1
        for gid in (0, 1):
            assert ("arg=tma:x:3:%d:256,4,1:256,4,1,1:256,1,1,1" % gid) in nl[0]
        args = nl[0].split()
        assert ("arg=tma:y:3:2:256,4,1:256,4,1,1:256,1,1,1") in nl[0]
        assert ("arg=u32:%d" % T.param_bits(1.5)) in args
        assert ("arg=u32:%d" % T.param_bits(-0.25)) in args
        env = GC.interpret(ir, comp)
        assert_eq(out_bytes(env, "y", 4096), exp, "default rows4 scalar output")
        # 默认 ELF == 原始 node_func 的 ELF（row-view/collect_funcs 未介入）
        f_orig = TO.node_func(nd)
        assert_eq(elf, T.elf_name_for_funcs([f_orig]), "default elf name")
        assert_eq(kern, T.func_kernel_name(f_orig), "default kernel")
        assert_eq(elf_sha(comp), hashlib.sha256(T.elf_bytes_for_funcs([f_orig])).hexdigest(),
                  "default elf bytes")
        check_freeze("default_rows4_scalar", comp, fails)

    def t_default_rows4_rowparam():
        ir, nd, x, p, exp = make_rowparam_ir(rows=4, width=256, kw=2, row_fallback=False)
        comp = GC.compile_graph(ir)
        nl = node_entries(comp)
        assert_eq(len(nl), 1, "default rowparam rows=4 single node")
        assert_eq(subbufs(comp), [], "default rowparam no subbuf")
        assert_eq(edges(comp), [], "default rowparam no edge")
        nid, elf, kern = node_token(nl[0])
        assert_eq(nid, "n0_tile_pointwise", "id")
        # desc1 P (rowparam) = (kw,R,1)=(2,4,1)
        assert ("arg=tma:p:3:1:2,4,1:2,4,1,1:2,1,1,1") in nl[0]
        f_orig = TO.node_func(nd)
        assert_eq(elf, T.elf_name_for_funcs([f_orig]), "rowparam elf name")
        assert_eq(kern, T.func_kernel_name(f_orig), "rowparam kernel")
        env = GC.interpret(ir, comp)
        assert_eq(out_bytes(env, "y", 4096), exp, "default rowparam output")
        check_freeze("default_rows4_rowparam", comp, fails)

    def t_default_rows1_scalar():
        ir, nd, x, exp = make_scalar_ir(rows=1, width=256, row_fallback=False)
        comp = GC.compile_graph(ir)
        nl = node_entries(comp)
        assert_eq(len(nl), 1, "rows=1 single node")
        assert "256,1,1:256,1,1,1:256,1,1,1" in nl[0]
        env = GC.interpret(ir, comp)
        assert_eq(out_bytes(env, "y", 1024), exp, "rows1 output")
        check_freeze("default_rows1_scalar", comp, fails)

    def t_node_rows_default_equals_node_nodes():
        # 无字段：node_rows == node_nodes（含 rows>1 与宽行列向 tile）
        for rows, width in ((4, 256), (1, 256), (2, 1024), (3, 1100)):
            ir, nd, x, exp = make_scalar_ir(rows=rows, width=width, row_fallback=False)
            tns_rows = TO.node_rows(nd, "n0_tile_pointwise", "tile_x.elf")
            tns_nodes = TO.node_nodes(nd, "n0_tile_pointwise", "tile_x.elf")
            assert_eq(tns_rows, tns_nodes, "node_rows default == node_nodes (rows=%d w=%d)" % (rows, width))
            if width > 512:
                assert len(tns_rows) == (width + 511) // 512
                assert any("aliases" in t and len(t["aliases"]) for t in tns_rows[1:])
            else:
                assert len(tns_rows) == 1

    # ---------------- row_fallback：逐行展开 ----------------
    def t_fb_scalar():
        ir, nd, x, exp = make_scalar_ir(rows=4, width=256, row_fallback=True)
        comp = GC.compile_graph(ir)
        nl = node_entries(comp)
        assert_eq(len(nl), 4, "4 row nodes")
        ids = [node_token(ln)[0] for ln in nl]
        assert_eq(ids, ["n0_tile_pointwise__r%d" % r for r in range(4)], "row ids")
        elfs = {node_token(ln)[1] for ln in nl}
        kerns = {node_token(ln)[2] for ln in nl}
        assert_eq(len(elfs), 1, "single row-view ELF")
        assert_eq(len(kerns), 1, "single row-view kernel")
        elf = comp["tile_elf"]
        assert_eq(elfs, {elf}, "GC ELF name")
        # row-view func ELF == GC ELF；kernel 名与 TO.node_rows 一致
        row_nd = dict(nd)
        row_nd.pop("row_fallback")
        row_nd.pop("n", None)
        row_nd["rows"] = 1
        row_nd["stride_a"] = 256
        row_nd["stride_c"] = 256
        f_row = TO.node_func(row_nd)
        assert_eq(kerns, {T.func_kernel_name(f_row)}, "row-view kernel")
        assert_eq(elf_sha(comp), hashlib.sha256(T.elf_bytes_for_funcs([f_row])).hexdigest(),
                  "row-view ELF bytes")
        # subbuf：r1..r3 各 a/c（单行 1024B），无 b/p
        sb = subbufs(comp)
        exp_sb = []
        for r in (1, 2, 3):
            exp_sb.append("subbuf n0_tile_pointwise__r%d_a x %d 1024" % (r, r * 1024))
            exp_sb.append("subbuf n0_tile_pointwise__r%d_c y %d 1024" % (r, r * 1024))
        assert_eq(sorted(sb), sorted(exp_sb), "subbuf lines")
        # 节点行 TMA R=1、dispatch=1；r>0 用别名
        for r, ln in enumerate(nl):
            xa = "x" if r == 0 else "n0_tile_pointwise__r%d_a" % r
            yc = "y" if r == 0 else "n0_tile_pointwise__r%d_c" % r
            assert ("arg=tma:%s:3:0:256,1,1:256,1,1,1:256,1,1,1" % xa) in ln, "desc0 row %d" % r
            assert ("arg=tma:%s:3:1:256,1,1:256,1,1,1:256,1,1,1" % xa) in ln, "desc1 row %d" % r
            assert ("arg=tma:%s:3:2:256,1,1:256,1,1,1:256,1,1,1" % yc) in ln, "desc2 row %d" % r
            assert "block=512 dispatch=1 traversal=0 shared=0x20000" in ln, "extra row %d" % r
            assert ("arg=u32:%d" % T.param_bits(1.5)) in ln and ("arg=u32:%d" % T.param_bits(-0.25)) in ln
            assert "arg=u32:0" in ln.split() and ln.count("arg=u32:") == 3, "3rd u32 zero"
        assert_eq(edges(comp), [
            "edge n0_tile_pointwise__r0 n0_tile_pointwise__r1",
            "edge n0_tile_pointwise__r1 n0_tile_pointwise__r2",
            "edge n0_tile_pointwise__r2 n0_tile_pointwise__r3",
        ], "serial edges")
        env = GC.interpret(ir, comp)
        assert_eq(out_bytes(env, "y", 4096), exp, "row_fallback scalar output")
        # 与原始 rows=R 节点的 node_ref 逐字节一致
        comp0 = GC.compile_graph({**ir, "nodes": [{k: v for k, v in nd.items() if k != "row_fallback"}]})
        env0 = GC.interpret({**ir, "nodes": [{k: v for k, v in nd.items() if k != "row_fallback"}]}, comp0)
        assert_eq(out_bytes(env, "y", 4096), out_bytes(env0, "y", 4096), "scalar vs rows=R ref")
        check_freeze("fb_scalar", comp, fails)

    def t_fb_rowparam():
        ir, nd, x, p, exp = make_rowparam_ir(rows=4, width=256, kw=2, row_fallback=True)
        comp = GC.compile_graph(ir)
        nl = node_entries(comp)
        assert_eq(len(nl), 4, "4 row nodes")
        sb = subbufs(comp)
        exp_sb = []
        for r in (1, 2, 3):
            exp_sb.append("subbuf n0_tile_pointwise__r%d_a x %d 1024" % (r, r * 1024))
            exp_sb.append("subbuf n0_tile_pointwise__r%d_p p %d 8" % (r, r * 8))
            exp_sb.append("subbuf n0_tile_pointwise__r%d_c y %d 1024" % (r, r * 1024))
        assert_eq(sorted(sb), sorted(exp_sb), "rowparam subbufs")
        for r, ln in enumerate(nl):
            xa = "x" if r == 0 else "n0_tile_pointwise__r%d_a" % r
            pa = "p" if r == 0 else "n0_tile_pointwise__r%d_p" % r
            yc = "y" if r == 0 else "n0_tile_pointwise__r%d_c" % r
            assert ("arg=tma:%s:3:0:256,1,1:256,1,1,1:256,1,1,1" % xa) in ln
            assert ("arg=tma:%s:3:1:2,1,1:2,1,1,1:2,1,1,1" % pa) in ln, "rowparam desc1 row %d" % r
            assert ("arg=tma:%s:3:2:256,1,1:256,1,1,1:256,1,1,1" % yc) in ln
            assert "arg=u32:0" in ln.split() and ln.count("arg=u32:") == 3
        assert_eq(len(edges(comp)), 3, "3 serial edges")
        env = GC.interpret(ir, comp)
        assert_eq(out_bytes(env, "y", 4096), exp, "rowparam output")
        check_freeze("fb_rowparam", comp, fails)

    def t_fb_f16u8():
        ir, nd, x, p = make_f16u8_ir(rows=3, width=128, row_fallback=True)
        comp = GC.compile_graph(ir)
        nl = node_entries(comp)
        assert_eq(len(nl), 3, "3 row nodes")
        sb = subbufs(comp)
        exp_sb = []
        for r in (1, 2):
            exp_sb.append("subbuf n0_tile_pointwise__r%d_a x %d 256" % (r, r * 256))
            exp_sb.append("subbuf n0_tile_pointwise__r%d_p p %d 8" % (r, r * 8))
            exp_sb.append("subbuf n0_tile_pointwise__r%d_c y %d 128" % (r, r * 128))
        assert_eq(sorted(sb), sorted(exp_sb), "f16u8 subbufs")
        for r, ln in enumerate(nl):
            xa = "x" if r == 0 else "n0_tile_pointwise__r%d_a" % r
            pa = "p" if r == 0 else "n0_tile_pointwise__r%d_p" % r
            yc = "y" if r == 0 else "n0_tile_pointwise__r%d_c" % r
            assert ("arg=tma:%s:2:0:128,1,1:128,1,1,1:128,1,1,1" % xa) in ln, "f16 desc0"
            assert ("arg=tma:%s:3:1:2,1,1:2,1,1,1:2,1,1,1" % pa) in ln
            assert ("arg=tma:%s:1:2:128,1,1:128,1,1,1:128,1,1,1" % yc) in ln, "u8 desc2"
        # 与原始 rows=3 节点（v2 rowparam 语义）的 node_ref 等价
        comp0 = GC.compile_graph({**ir, "nodes": [{k: v for k, v in nd.items() if k != "row_fallback"}]})
        env0 = GC.interpret({**ir, "nodes": [{k: v for k, v in nd.items() if k != "row_fallback"}]}, comp0)
        env = GC.interpret(ir, comp)
        assert_eq(out_bytes(env, "y", 384), out_bytes(env0, "y", 384), "f16u8 vs rows=3 ref")
        check_freeze("fb_f16u8", comp, fails)

    def t_fb_binary_b_input():
        rows, width = 2, 64
        rng = np.random.default_rng(21)
        a = rng.normal(size=rows * width).astype("<f4")
        b = rng.normal(size=rows * width).astype("<f4")
        nd = {"op": "tile_pointwise", "in": ["a", "b"], "out": "y",
              "in_dtype": "f32", "out_dtype": "f32", "width": width, "rows": rows,
              "expr": A(L("a"), L("b")), "row_fallback": True}
        ir = {"inputs": [inp("a", a.tobytes()), inp("b", b.tobytes())],
              "nodes": [nd], "outputs": ["y"]}
        comp = GC.compile_graph(ir)
        sb = subbufs(comp)
        exp_sb = []
        for r in (1,):
            exp_sb.append("subbuf n0_tile_pointwise__r%d_a a %d 256" % (r, r * 256))
            exp_sb.append("subbuf n0_tile_pointwise__r%d_b b %d 256" % (r, r * 256))
            exp_sb.append("subbuf n0_tile_pointwise__r%d_c y %d 256" % (r, r * 256))
        assert_eq(sorted(sb), sorted(exp_sb), "a/b/c aliases")
        nl = node_entries(comp)
        assert_eq(len(nl), 2)
        # 无 rowparam: 3 desc 为 A,B,C
        assert "arg=tma:a:3:0:64,1,1:64,1,1,1:64,1,1,1" in nl[0]
        assert "arg=tma:b:3:1:64,1,1:64,1,1,1:64,1,1,1" in nl[0]
        assert "arg=tma:y:3:2:64,1,1:64,1,1,1:64,1,1,1" in nl[0]
        assert "arg=tma:n0_tile_pointwise__r1_a:3:0:64,1,1:64,1,1,1:64,1,1,1" in nl[1]
        assert "arg=tma:n0_tile_pointwise__r1_b:3:1:64,1,1:64,1,1,1:64,1,1,1" in nl[1]
        env = GC.interpret(ir, comp)
        mask = np.zeros(len(env["a"]), dtype=np.uint8)
        assert_eq(out_bytes(env, "y", rows * width * 4),
                  (a + b).astype("<f4").tobytes(), "a+b output")
        assert_eq(edges(comp), ["edge n0_tile_pointwise__r0 n0_tile_pointwise__r1"])

    def t_fb_rowparam_kw1_edges():
        rows, width = 2, 32
        x = np.random.default_rng(31).normal(size=rows * width).astype("<f4")
        p = np.random.default_rng(32).normal(size=(rows, 1)).astype("<f4")
        nd = {"op": "tile_pointwise", "in": ["x", "p"], "out": "y",
              "in_dtype": "f32", "out_dtype": "f32", "width": width, "rows": rows,
              "expr": A(L("a"), RP(0)), "row_fallback": True}
        ir = {"inputs": [inp("x", x.tobytes()), inp("p", p.tobytes())],
              "nodes": [nd], "outputs": ["y"]}
        comp = GC.compile_graph(ir)
        sb = subbufs(comp)
        assert "subbuf n0_tile_pointwise__r1_p p 4 4" in sb
        assert "subbuf n0_tile_pointwise__r1_a x 128 128" in sb
        assert "subbuf n0_tile_pointwise__r1_c y 128 128" in sb
        nl = node_entries(comp)
        assert "arg=tma:n0_tile_pointwise__r1_p:3:1:1,1,1:1,1,1,1:1,1,1,1" in nl[1]
        env = GC.interpret(ir, comp)
        exp = (x.reshape(rows, width) + p[:, 0:1]).astype("<f4").tobytes()
        assert_eq(out_bytes(env, "y", rows * width * 4), exp, "kw=1 output")

    def t_fb_dedup_elf_two_nodes():
        ir1, nd1, x1, exp1 = make_scalar_ir(rows=2, width=64, row_fallback=True, seed=41)
        ir2, nd2, x2, exp2 = make_scalar_ir(rows=3, width=64, row_fallback=True, seed=42)
        ir = {"inputs": [inp("x", x1.tobytes())],
              "nodes": [
                  {**nd1, "in": ["x"], "out": "y1"},
                  {**nd2, "in": ["x"], "out": "y2"},
              ],
              "outputs": ["y1", "y2"]}
        comp = GC.compile_graph(ir)
        nl = node_entries(comp)
        assert_eq([node_token(ln)[0] for ln in nl],
                  ["n0_tile_pointwise__r0", "n0_tile_pointwise__r1",
                   "n1_tile_pointwise__r0", "n1_tile_pointwise__r1", "n1_tile_pointwise__r2"])
        assert_eq(len({node_token(ln)[2] for ln in nl}), 1, "dedup single kernel/ELF")
        assert_eq(len(comp["tile_funcs"]), 1, "single compiled ELF")
        # 无字段的 cols > 512 仍然列向 tile（不受 row_fallback 影响）
        ir_w, nd_w, _, _ = make_scalar_ir(rows=1, width=1024, row_fallback=False)
        comp_w = GC.compile_graph(ir_w)
        assert_eq(len(node_entries(comp_w)), 2, "width 1024 column tiles preserved")
        assert_eq(len(subbufs(comp_w)), 2, "wide column tile aliases (a, c)")

    def t_fb_explicit_opt_in_only():
        # 行为契约：无字段 rows>1 单节点；有字段展开 R 节点
        ir, nd, x, exp = make_scalar_ir(rows=3, width=64, row_fallback=False)
        c0 = GC.compile_graph(ir)
        assert_eq(len(node_entries(c0)), 1)
        ir2, nd2, x2, exp2 = make_scalar_ir(rows=3, width=64, row_fallback=True)
        c1 = GC.compile_graph(ir2)
        assert_eq(len(node_entries(c1)), 3)
        assert_eq(out_bytes(GC.interpret(ir2, c1), "y", 768), exp2)

    # ---------------- 负例 ----------------
    def expect_err(fn, needle):
        try:
            fn()
        except (TO.TileOpError, T.TileIRError, ValueError) as e:
            if needle not in str(e):
                raise AssertionError("expected %r in error, got %r" % (needle, str(e)))
            return
        raise AssertionError("expected error containing %r" % needle)

    def neg_base(**kw):
        nd = {"op": "tile_pointwise", "in": ["x"], "out": "y",
              "in_dtype": "f32", "out_dtype": "f32", "width": 256, "rows": 4,
              "expr": A(M(L("a"), P(6)), P(7)), "p6": 1.5, "p7": -0.25,
              "row_fallback": True}
        nd.update(kw)
        return nd

    def t_neg_rows():
        expect_err(lambda: TO.node_rows(neg_base(rows=1), "n0_tile_pointwise", "t.elf"),
                   "requires rows>=2")
        nd = neg_base()
        nd.pop("rows")
        expect_err(lambda: TO.node_rows(nd, "n0_tile_pointwise", "t.elf"),
                   "explicit 'rows' is required")
        expect_err(lambda: TO.node_rows(neg_base(rows=513), "n0_tile_pointwise", "t.elf"),
                   "exceeds limit 512")
        expect_err(lambda: TO.node_rows(neg_base(rows=True), "n0_tile_pointwise", "t.elf"),
                   "bad rows")
        expect_err(lambda: TO.node_rows(neg_base(rows="x"), "n0_tile_pointwise", "t.elf"),
                   "bad rows")

    def t_neg_width_and_stride():
        expect_err(lambda: TO.node_rows(neg_base(width=1024, rows=2), "n0_tile_pointwise", "t.elf"),
                   "1..512")
        expect_err(lambda: TO.node_rows(neg_base(width=0, rows=2), "n0_tile_pointwise", "t.elf"),
                   "1..512")
        expect_err(lambda: TO.node_rows(neg_base(rows=2, width=64, stride_a=65), "n0_tile_pointwise", "t.elf"),
                   "must equal width")
        expect_err(lambda: TO.node_rows(neg_base(rows=2, width=64, stride_c=32), "n0_tile_pointwise", "t.elf"),
                   "stride_c")
        expect_err(lambda: TO.node_rows(neg_base(rows=2, width=64, stride_c=128), "n0_tile_pointwise", "t.elf"),
                   "must equal width")
        expect_err(lambda: TO.node_rows(neg_base(rows=2, width=64, n=129), "n0_tile_pointwise", "t.elf"),
                   "n=129 must equal rows*width=128")

    def t_neg_row_align():
        # E_ROW_ALIGN: a/c 行别名偏移必须 16B 对齐（p 行参别名不在硬拒之列）
        expect_err(lambda: TO.node_rows(neg_base(width=7, rows=2), "n0_tile_pointwise", "t.elf"),
                   "E_ROW_ALIGN")
        expect_err(lambda: TO.node_rows(neg_base(width=7, rows=2), "n0_tile_pointwise", "t.elf"),
                   "input row-alias offset 28 bytes")
        expect_err(lambda: TO.node_rows(neg_base(width=1, rows=2), "n0_tile_pointwise", "t.elf"),
                   "E_ROW_ALIGN")
        # f16 行 7*2=14B 非对齐
        expect_err(lambda: TO.node_rows(neg_base(width=7, rows=2, in_dtype="f16",
                                                 out_dtype="f16"),
                                        "n0_tile_pointwise", "t.elf"),
                   "input row-alias offset 14 bytes")
        # 输入 W=4 f32=16B 对齐，但输出 u8 行 4B 非对齐 → 输出侧报错
        nd = {"op": "tile_pointwise", "in": ["x"], "out": "y",
              "in_dtype": "f32", "out_dtype": "u8", "width": 4, "rows": 2,
              "expr": A(L("a"), C(1.0)), "row_fallback": True}
        expect_err(lambda: TO.node_rows(nd, "n0_tile_pointwise", "t.elf"),
                   "E_ROW_ALIGN")
        expect_err(lambda: TO.node_rows(nd, "n0_tile_pointwise", "t.elf"),
                   "output row-alias offset 4 bytes")
        # GC compile 路径同样 fail-closed（collect_funcs 走 _row_view_nd）
        ir, nd_s, x, exp = make_scalar_ir(rows=2, width=16, row_fallback=True)
        nd_s["width"] = 7
        nd_s["stride_a"] = nd_s["stride_c"] = None
        expect_err(lambda: GC.compile_graph(ir), "E_ROW_ALIGN")
        # 正例：W=64 f32(256B) 与 W=128 f16->u8 仍可通过
        ok1 = neg_base(width=64, rows=2)
        r1 = TO.node_rows(ok1, "n0_tile_pointwise", "t.elf")
        assert len(r1) == 2 and r1[1]["aliases"][0][2] == 256
        _, _, _, _ = (None, None, None, None)

    def t_neg_fields():
        expect_err(lambda: TO.node_rows(neg_base(row_tiles=2), "n0_tile_pointwise", "t.elf"),
                   "row_tiles")
        expect_err(lambda: TO.node_rows(neg_base(row_params=[1.0] * 4), "n0_tile_pointwise", "t.elf"),
                   "row_params")
        expect_err(lambda: TO.node_rows(neg_base(op="tile_reduce", reduce="sum"), "n0_tile_pointwise", "t.elf"),
                   "only tile_pointwise")
        # node_nodes/node_node 拒绝直接处理 row_fallback
        expect_err(lambda: TO.node_nodes(neg_base(), "n0_tile_pointwise", "t.elf"),
                   "use node_rows")
        expect_err(lambda: TO.node_node(neg_base(), "n0_tile_pointwise", "t.elf"),
                   "use node_rows")
        # collect_funcs（GC 编译时）同样拒绝非法 row_fallback
        ir, nd, x, exp = make_scalar_ir(rows=1, width=256, row_fallback=True)
        expect_err(lambda: GC.compile_graph(ir), "requires rows>=2")
        ir, nd, x, exp = make_scalar_ir(rows=4, width=256, row_fallback=True)
        nd["width"] = 600
        expect_err(lambda: GC.compile_graph(ir), "1..512")

    def t_neg_node_layout_default_rows1_ok():
        # row_fallback 缺省时 rows=1 正常（c02 语义）
        ir, nd, x, exp = make_scalar_ir(rows=1, width=256, row_fallback=False)
        comp = GC.compile_graph(ir)
        assert_eq(len(node_entries(comp)), 1)

    for name, fn in [
        ("default_rows4_scalar", t_default_rows4_scalar),
        ("default_rows4_rowparam", t_default_rows4_rowparam),
        ("default_rows1_scalar", t_default_rows1_scalar),
        ("node_rows_default_equals_node_nodes", t_node_rows_default_equals_node_nodes),
        ("fb_scalar", t_fb_scalar),
        ("fb_rowparam", t_fb_rowparam),
        ("fb_f16u8", t_fb_f16u8),
        ("fb_binary_b_input", t_fb_binary_b_input),
        ("fb_rowparam_kw1_edges", t_fb_rowparam_kw1_edges),
        ("fb_dedup_elf_two_nodes", t_fb_dedup_elf_two_nodes),
        ("fb_explicit_opt_in_only", t_fb_explicit_opt_in_only),
        ("neg_rows", t_neg_rows),
        ("neg_row_align", t_neg_row_align),
        ("neg_width_and_stride", t_neg_width_and_stride),
        ("neg_fields", t_neg_fields),
        ("neg_node_layout_default_rows1_ok", t_neg_node_layout_default_rows1_ok),
    ]:
        step(name, fn)

    for name, ok in steps:
        print("%s %s" % ("PASS" if ok else "FAIL", name))
    if fails:
        print("\n%d FAILURES:" % len(fails))
        for f in fails:
            print("  -", f)
    print("\n%d/%d PASS" % (len(steps) - len([1 for _, ok in steps if not ok]), len(steps)))
    return 0 if not fails else 1


def print_golden():
    print("GOLDEN = {")
    for k, v in GOLDEN.items():
        print("    %r: %r," % (k, v))
    print("}")


def main():
    rc = run_tests()
    if any(v.get("plan_sha256") is None for v in GOLDEN.values()):
        print("\n[golden 未固定] 实测：")
        print_golden()
    return rc


if __name__ == "__main__":
    sys.exit(main())
