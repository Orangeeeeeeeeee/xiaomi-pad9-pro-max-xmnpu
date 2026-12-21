#!/usr/bin/env python3
"""xmnpu_tilegen.py 沙箱测试（P2.0/P2.1，kc-ir）.

用法：
  tools/mlvenv/bin/python tools/test_xmnpu_tilegen.py

覆盖（本地、纯内存/临时目录，不触设备）：
  1. pointwise add f32：TileProgram interpret == NumPy == GC 旧 tile_add_f32 路径逐位；
  2. tile_exp_f16（2 个编译期循环展开为 14 个 tile_pointwise 节点）：与旧
     `xmnpu_ops._expand_tile_exp` 25 节点序列逐位一致（含 ±0/±18/±12/±65504 边界），
     GC.compile_graph/interpret 两条路径一致，ELF magic/确定性；
  3. relu f16：与旧 `tile_max_f16(a, 0)` 比对；记录 -0.0 符号零差异（值相等）；
  4. affine+clamp f16（p6/p7）：与旧 dense_f16_f32→fma_f32→tile_max_f32→
     tile_min_f32→dense_f32_f16 逐位一致；
  5. reduce mean f32：emit 节点 == 直接手工 tile_reduce 节点（GC interpret）逐位；
  6. 编译期循环元数据：count/start/step/unroll/var/kind/depth 与展开顺序、步长语义；
  7. 诊断：未定义输入/重复输出/缺输出/复合右操作数/alu_kernel 拒绝/未知 loops_mode/
     plan_tiling 超限/空 build 等 → TileGenError；
  8. to_ir/infer_input_specs 与 GC.compile_graph 集成（plan tile_elf == emit.elf_name）；
  9. CLI --selftest / --summary（子进程）；
 10. P2 集成 hook：Lowerer(tile_backend="tileir") 逐位对拍旧 P1 lowering（Relu/Add/Exp/Clip，
     含 n 非 512 倍数尾块与有限边界值）、默认 off 旧 plan 不变、坏 backend 平滑回退、
     非法 tile_backend 诊断、probe_lowering 与 xmnpu_compile API/CLI/Report 字段。
"""
import copy
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import warnings

import numpy as np

WS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import xmnpu_tilegen as TG          # noqa: E402
import xmnpu_tileir as T            # noqa: E402
import xmnpu_tileir_ops as TO       # noqa: E402
import xmnpu_graph_compiler as GC   # noqa: E402
import xmnpu_ops as XOPS            # noqa: E402

warnings.filterwarnings("ignore", category=RuntimeWarning)

PASS = [0]
FAIL = []


def check(cond, msg):
    if cond:
        PASS[0] += 1
    else:
        FAIL.append(msg)
        print("  FAIL:", msg)


def eq(a, b, msg):
    check(a == b, msg + (" (a=%r b=%r)" % (a, b) if a != b else ""))


def bits(arr):
    return arr.tobytes()


def gc_run(ir, **kw):
    c = GC.compile_graph(dict(ir))
    env = GC.interpret(ir, c, **kw)
    return c, env


def hx(raw: bytes) -> str:
    return "hex:" + raw.hex()


def f16_edge(rng, n):
    x = rng.standard_normal(n).astype("<f2")
    edges = np.array([0.0, -0.0, 1e-7, -1e-7, 6e-8, -6e-8, 1.0, -1.0, 10.0, -10.0,
                      12.0, -18.0, 19.0, -19.0, 65504.0, -65504.0, 0.5, 2.0, 3.0],
                     dtype="<f2")
    x[:len(edges)] = edges
    return x


# ---------------------------------------------------------------------------
def test_add_f32():
    print("== add f32 ==")
    rng = np.random.default_rng(11)
    rows, width = 4, 512
    n = rows * width
    a = rng.standard_normal(n).astype("<f4")
    b = rng.standard_normal(n).astype("<f4")
    ref = (a + b).astype("<f4")
    prog = TG.demo_add_f32(rows, width)
    emit = TG.compile_tile_program(prog)
    got = TG.interpret_tile(emit, {"a": a, "b": b})["y"]
    eq(got, bits(ref), "add: interpret_tile == numpy")
    eq(len(emit.nodes), 1, "add: one node")
    eq(emit.nodes[0]["op"], "tile_pointwise", "add: node op")
    # old GC tile_add_f32 path
    old_ir = {"inputs": [{"name": "a", "bytes": n * 4, "init": hx(a.tobytes())},
                         {"name": "b", "bytes": n * 4, "init": hx(b.tobytes())}],
              "nodes": [{"op": "tile_add_f32", "in": ["a", "b"], "out": "y", "len": n}],
              "outputs": ["y"]}
    _, env = gc_run(old_ir)
    eq(bits(env["y"][:n * 4]), got, "add: interpret_tile == old GC tile_add_f32")
    # new emit through GC
    specs = [{"name": "a", "bytes": n * 4, "init": hx(a.tobytes())},
             {"name": "b", "bytes": n * 4, "init": hx(b.tobytes())}]
    c, env2 = gc_run(emit.to_ir(specs))
    eq(c.get("tile_elf"), emit.elf_name, "add: GC tile_elf == emit.elf_name")
    eq(bits(env2["y"][:n * 4]), got, "add: GC.interpret(emit.to_ir) == interpret_tile")
    check(emit.elf_bytes[:4] == b"\x7fELF", "add: ELF magic")
    eq(emit.elf_name, "tile_aabca7b8a9a3.elf", "add: deterministic elf name")
    infer = emit.infer_input_specs()
    eq(sorted((s["name"], s["bytes"]) for s in infer),
       [("a", n * 4), ("b", n * 4)], "add: infer_input_specs sizes")


def test_exp_f16():
    print("== exp f16 (compile-time loops, 2 loops) ==")
    rng = np.random.default_rng(12)
    n = 4096
    x = f16_edge(rng, n)
    prog = TG.demo_exp_f16(n)
    emit = TG.compile_tile_program(prog)
    eq(len(emit.nodes), 14, "exp: 14 nodes (clamp 3 + horner 6 + square 5)")
    eq(len(emit.loops), 2, "exp: 2 loop specs")
    eq([(l.var, l.count, l.start, l.step, l.unroll, l.kind, l.depth) for l in emit.loops],
       [("k", 6, 0, 1, 1, "serial", 0), ("j", 5, 0, 1, 1, "serial", 0)],
       "exp: loop metadata")
    check(all(nd["op"] == "tile_pointwise" for nd in emit.nodes), "exp: all nodes tile_pointwise")
    # old primitive expansion via GC/XOPS
    old_ir = {"inputs": [{"name": "x", "bytes": n * 2, "init": hx(x.tobytes())}],
              "nodes": [{"op": "tile_exp_f16", "in": ["x"], "out": "y", "len": n}],
              "outputs": ["y"]}
    old_c, old_env = gc_run(old_ir)
    old_out = bits(old_env["y"][:n * 2])
    check(len(old_c["nodes"]) == 25, "exp: old expansion is 25 nodes (got %d)" % len(old_c["nodes"]))
    # TileProgram interpret
    new_out = TG.interpret_tile(emit, {"x": x.tobytes()})["y"]
    eq(new_out, old_out, "exp: interpret_tile == old tile_exp_f16 (bitwise, %d elems)" % n)
    # numpy float16 exp sanity (poly accuracy is loose, just no blowup)
    got = np.frombuffer(new_out, dtype="<f2")
    ref = np.exp(x.astype(np.float32)).astype("<f2")
    finite = np.isfinite(x) & (x <= 11.0) & (x >= -17.0)
    check(np.max(np.abs(got[finite].astype(np.float32) - ref[finite].astype(np.float32))) < 0.02,
          "exp: finite-domain within 0.02 of numpy exp")
    # emit through GC
    specs = [{"name": "x", "bytes": n * 2, "init": hx(x.tobytes())}]
    c2, env2 = gc_run(emit.to_ir(specs))
    eq(c2.get("tile_elf"), emit.elf_name, "exp: GC tile_elf")
    eq(bits(env2["y"][:n * 2]), old_out, "exp: GC.interpret(emit.to_ir) == old path")
    eq(len(c2.get("tile_funcs", {})), len(emit.funcs), "exp: GC tile_funcs count == emit.funcs")
    # determinism
    emit_b = TG.compile_tile_program(TG.demo_exp_f16(n))
    eq(emit_b.elf_name, emit.elf_name, "exp: deterministic elf name")
    eq(hashlib.sha256(emit_b.elf_bytes).hexdigest(), hashlib.sha256(emit.elf_bytes).hexdigest(),
       "exp: deterministic ELF bytes")
    eq(json.dumps(emit_b.nodes, sort_keys=True), json.dumps(emit.nodes, sort_keys=True),
       "exp: deterministic node list")
    check(emit.elf_bytes[:4] == b"\x7fELF" and len(emit.elf_bytes) > 1000, "exp: ELF magic/size")
    # constants used by the demo match XOPS (_EXP_C)
    eq(tuple(TG.EXP_C), tuple(XOPS._EXP_C), "exp: EXP_C == xmnpu_ops._EXP_C")
    # input size inference (x: f16 input, 4096*2 bytes; clamp node reads f16 W=512 rows=8 -> 8192)
    infer = emit.infer_input_specs()
    eq(infer, [{"name": "x", "bytes": n * 2, "init": "in"}], "exp: infer_input_specs")


def test_relu_f16():
    print("== relu f16 ==")
    rng = np.random.default_rng(13)
    n = 2048
    x = f16_edge(rng, n)
    emit = TG.compile_tile_program(TG.demo_relu_f16(n))
    new_out = TG.interpret_tile(emit, {"x": x.tobytes()})["y"]
    z = np.zeros(n, dtype="<f2")
    old_ir = {"inputs": [{"name": "x", "bytes": n * 2, "init": hx(x.tobytes())},
                         {"name": "z", "bytes": n * 2, "init": hx(z.tobytes())}],
              "nodes": [{"op": "tile_max_f16", "in": ["x", "z"], "out": "y", "len": n}],
              "outputs": ["y"]}
    _, env = gc_run(old_ir)
    old_out = bits(env["y"][:n * 2])
    old_a = np.frombuffer(old_out, dtype="<f2")
    new_a = np.frombuffer(new_out, dtype="<f2")
    # -0.0 signed-zero semantic difference: old f16 max(-0,+0) = -0, TileIR f16 compute = +0
    neg0 = (x == 0) & np.signbit(x.astype(np.float32))
    same_rest = (bits(old_a[~neg0]) == bits(new_a[~neg0]))
    check(same_rest, "relu: bitwise equal on all inputs except -0.0")
    check(np.array_equal(old_a[neg0].astype(np.float32), new_a[neg0].astype(np.float32)),
          "relu: -0.0 values numerically equal")
    check((old_a[neg0] == 0).all() and (new_a[neg0] == 0).all(),
          "relu: -0.0 inputs map to zero in both")
    # documented signed-zero contract
    idx = int(np.nonzero(neg0)[0][0])
    eq(old_a[idx].view("<u2"), np.uint16(0x8000), "relu: old tile_max_f16 preserves -0.0 bits")
    eq(new_a[idx].view("<u2"), np.uint16(0x0000), "relu: TileIR relu returns +0.0 for -0.0")
    # GC integration
    c, env2 = gc_run(emit.to_ir([{"name": "x", "bytes": n * 2, "init": hx(x.tobytes())}]))
    eq(c.get("tile_elf"), emit.elf_name, "relu: GC tile_elf")
    eq(bits(env2["y"][:n * 2]), new_out, "relu: GC.interpret == interpret_tile")
    # finite inputs: compare to numpy relu value-wise
    ref = np.maximum(x.astype(np.float32), np.float32(0.0)).astype("<f2")
    check(np.array_equal(new_a.astype(np.float32), ref.astype(np.float32)),
          "relu: value-wise equals numpy max(x, +0)")


def test_affine_clamp_f16():
    print("== affine + clamp f16 (p6/p7) ==")
    rng = np.random.default_rng(14)
    n = 4096
    x = f16_edge(rng, n)
    sc = 0.75
    bi = -0.125
    lo, hi = -1.0, 1.0
    emit = TG.compile_tile_program(TG.demo_affine_f16(n, scale=sc, bias=bi, lo=lo, hi=hi))
    eq(len(emit.nodes), 1, "affine: one node")
    nd = emit.nodes[0]
    eq((nd.get("p6"), nd.get("p7")), (sc, bi), "affine: p6/p7 set on node")
    got = TG.interpret_tile(emit, {"x": x.tobytes()})["y"]
    # old path: dense_f16_f32 -> fma_f32 -> tile_max_f32 -> tile_min_f32 -> dense_f32_f16
    lo4 = np.full(n, lo, dtype="<f4").tobytes()
    hi4 = np.full(n, hi, dtype="<f4").tobytes()
    old_ir = {"inputs": [{"name": "x", "bytes": n * 2, "init": hx(x.tobytes())},
                         {"name": "lo4", "bytes": n * 4, "init": hx(lo4)},
                         {"name": "hi4", "bytes": n * 4, "init": hx(hi4)}],
              "nodes": [{"op": "dense_f16_f32", "in": ["x"], "out": "x32", "len": n},
                        {"op": "fma_f32", "in": ["x32"], "out": "a32", "len": n,
                         "scale": float(np.float32(sc)), "bias": float(np.float32(bi))},
                        {"op": "tile_max_f32", "in": ["a32", "lo4"], "out": "m32", "len": n},
                        {"op": "tile_min_f32", "in": ["m32", "hi4"], "out": "c32", "len": n},
                        {"op": "dense_f32_f16", "in": ["c32"], "out": "y", "len": n}],
              "outputs": ["y"]}
    _, env = gc_run(old_ir)
    eq(got, bits(env["y"][:n * 2]), "affine+clamp: interpret_tile == old primitive path (bitwise)")
    # no-clamp variant
    emit2 = TG.compile_tile_program(TG.demo_affine_f16(n, scale=sc, bias=bi))
    got2 = TG.interpret_tile(emit2, {"x": x.tobytes()})["y"]
    old2 = {"inputs": [{"name": "x", "bytes": n * 2, "init": hx(x.tobytes())}],
            "nodes": [{"op": "dense_f16_f32", "in": ["x"], "out": "x32", "len": n},
                      {"op": "fma_f32", "in": ["x32"], "out": "a32", "len": n,
                       "scale": float(np.float32(sc)), "bias": float(np.float32(bi))},
                      {"op": "dense_f32_f16", "in": ["a32"], "out": "y", "len": n}],
            "outputs": ["y"]}
    _, env2 = gc_run(old2)
    eq(got2, bits(env2["y"][:n * 2]), "affine: interpret_tile == old dense+fma path (no clamp)")
    # GC integration
    c, env3 = gc_run(emit.to_ir([{"name": "x", "bytes": n * 2, "init": hx(x.tobytes())}]))
    eq(c.get("tile_elf"), emit.elf_name, "affine: GC tile_elf")
    eq(bits(env3["y"][:n * 2]), got, "affine: GC.interpret == interpret_tile")


def test_reduce_mean():
    print("== reduce mean f32 ==")
    rng = np.random.default_rng(15)
    rows = 8
    x = rng.standard_normal((rows, 512)).astype("<f4")
    emit = TG.compile_tile_program(TG.demo_reduce_mean_f32(rows))
    eq(len(emit.nodes), 1, "reduce: one node")
    eq(emit.nodes[0]["op"], "tile_reduce", "reduce: op")
    got = TG.interpret_tile(emit, {"x": x.tobytes()})["y"]
    old_ir = {"inputs": [{"name": "x", "bytes": rows * 512 * 4, "init": hx(x.tobytes())}],
              "nodes": [{"op": "tile_reduce", "in": ["x"], "out": "y", "kind": "mean",
                         "rows": rows, "p6": 1.0 / 512.0, "in_dtype": "f32",
                         "out_dtype": "f32", "compute": "f32"}],
              "outputs": ["y"]}
    _, env = gc_run(old_ir)
    eq(got, bits(env["y"][:rows * 4]), "reduce: interpret_tile == manual tile_reduce node")
    eq(len(got), rows * 4, "reduce: output bytes")
    c, env2 = gc_run(emit.to_ir([{"name": "x", "bytes": rows * 512 * 4, "init": hx(x.tobytes())}]))
    eq(c.get("tile_elf"), emit.elf_name, "reduce: GC tile_elf")
    eq(bits(env2["y"][:rows * 4]), got, "reduce: GC.interpret == interpret_tile")
    # sum variant via builder-equivalent constructor
    prog_sum = TG.TileProgram.reduce("tile_reduce_sum_f32", ["x"], "y", "sum", dtype="f32",
                                     rows=rows)
    em_s = TG.compile_tile_program(prog_sum)
    got_s = TG.interpret_tile(em_s, {"x": x.tobytes()})["y"]
    ref_s = x.astype(np.float64).sum(axis=1).astype(np.float32)
    got_sa = np.frombuffer(got_s, dtype="<f4")
    check(np.allclose(got_sa, ref_s, rtol=1e-5, atol=1e-4), "reduce: sum close to float64 sum")


def test_loops():
    print("== compile-time loops: metadata / order / step ==")
    n = 512
    x = np.random.default_rng(16).standard_normal(n).astype("<f4")

    def build(ctx):
        state = {"prev": "x"}

        def body(idx):
            last = idx == 8
            out = "y" if last else "s_%d" % idx
            state["prev"] = ctx.pointwise(out, T.add(T.ld("a"), T.c(float(idx))),
                                          [state["prev"]], in_dtype="f32", out_dtype="f32",
                                          compute="f32", rows=1, width=512)
        ctx.serial(3, body, var="i", start=2, step=3, unroll=2)

    prog = TG.TileProgram.program("loop_step", build, ["x"], ["y"], dtype="f32")
    emit = TG.compile_tile_program(prog)
    eq(len(emit.nodes), 3, "loop: 3 expanded nodes")
    eq([nd["out"] for nd in emit.nodes], ["s_2", "s_5", "y"], "loop: node order/naming from start/step")
    eq([(l.var, l.count, l.start, l.step, l.unroll, l.depth) for l in emit.loops],
       [("i", 3, 2, 3, 2, 0)], "loop: metadata recorded (unroll=2 is metadata in expand mode)")
    got = np.frombuffer(TG.interpret_tile(emit, {"x": x.tobytes()})["y"], dtype="<f4")
    ref = ((x + np.float32(2.0)) + np.float32(5.0)) + np.float32(8.0)
    check(np.array_equal(got, ref), "loop: step values (2,5,8 applied in order)")

    # nested loops: depth 0/1 and deterministic order
    def build_nested(ctx):
        outs = []

        def inner(i, j):
            nm = "n_%d_%d" % (i, j)
            prev = outs[-1] if outs else "x"
            outs.append(ctx.pointwise(nm, T.add(T.ld("a"), T.c(1.0)), [prev],
                                      in_dtype="f32", out_dtype="f32", compute="f32",
                                      rows=1, width=512))
        ctx.serial(2, lambda i: ctx.serial(2, lambda j: inner(i, j), var="j"), var="i")

    # outputs: last node must be named 'y'; use wrapper build with final rename
    def build_nested2(ctx):
        prev = ["x"]

        def body(i, j):
            nm = "y" if (i == 1 and j == 1) else "n_%d_%d" % (i, j)
            prev[0] = ctx.pointwise(nm, T.add(T.ld("a"), T.c(1.0)), [prev[0]],
                                    in_dtype="f32", out_dtype="f32", compute="f32",
                                    rows=1, width=512)

        ctx.serial(2, lambda i: ctx.serial(2, lambda j: body(i, j), var="j"), var="i")

    emit2 = TG.compile_tile_program(TG.TileProgram.program("loop_nested", build_nested2,
                                                           ["x"], ["y"], dtype="f32"))
    eq([nd["out"] for nd in emit2.nodes], ["n_0_0", "n_0_1", "n_1_0", "y"],
       "loop: nested order row-major")
    eq([(l.var, l.count, l.depth, l.kind) for l in emit2.loops],
       [("i", 2, 0, "serial"), ("j", 2, 1, "serial"), ("j", 2, 1, "serial")],
       "loop: nested metadata depth")
    got2 = np.frombuffer(TG.interpret_tile(emit2, {"x": x.tobytes()})["y"], dtype="<f4")
    ref2 = x.copy()
    for _ in range(4):
        ref2 = ref2 + np.float32(1.0)
    check(np.array_equal(got2, ref2), "loop: nested 4 chained adds")

    # zero-count loop is allowed if other nodes produce outputs
    def build_zero(ctx):
        ctx.serial(0, lambda k: None, var="z")
        ctx.pointwise("y", T.add(T.ld("a"), T.c(1.0)), ["x"], in_dtype="f32",
                      out_dtype="f32", compute="f32", rows=1, width=512)

    e3 = TG.compile_tile_program(TG.TileProgram.program("loop_zero", build_zero, ["x"], ["y"]))
    eq(len(e3.nodes), 1, "loop: zero-count serial allowed")
    eq(e3.loops[0].count, 0, "loop: zero-count metadata")


def test_compound_expr():
    print("== compound expressions (TileIR v1 current capability) ==")
    rng = np.random.default_rng(17)
    n = 1024
    a = rng.standard_normal(n).astype("<f4")
    b = rng.standard_normal(n).astype("<f4")
    expr = T.add(T.add(T.ld("a"), T.ld("a")), T.add(T.ld("b"), T.ld("b")))
    prog = TG.TileProgram.pointwise("cmp", ["a", "b"], "y", expr, dtype="f32",
                                    rows=2, width=512)
    emit = TG.compile_tile_program(prog)
    got = TG.interpret_tile(emit, {"a": a.tobytes(), "b": b.tobytes()})["y"]
    exp = (a + a) + (b + b)
    eq(got, bits(exp), "compound: interpret_tile == numpy ((a+a)+(b+b))")
    c, env = gc_run(emit.to_ir([{"name": "a", "bytes": n * 4, "init": hx(a.tobytes())},
                                {"name": "b", "bytes": n * 4, "init": hx(b.tobytes())}]))
    eq(bits(env["y"][:n * 4]), got, "compound: GC.interpret == interpret_tile")
    check(emit.elf_bytes[:4] == b"\x7fELF", "compound: ELF magic")


def test_interface_fields():
    print("== TileEmit interface fields (canonical_key / sha / guard) ==")
    emit = TG.compile_tile_program(TG.demo_exp_f16(2048))
    keys = "\n".join(sorted(T.canonical_func_key(f) for f in emit.funcs.values()))
    eq(emit.canonical_key, keys, "interface: expand canonical_key == expanded funcs keys")
    eq(emit.elf_sha256, hashlib.sha256(emit.elf_bytes).hexdigest(), "interface: elf_sha256")
    check(emit.need_guard_review is False, "interface: expand mode needs no new guard contract")
    check("tileir_pointwise_v1" in emit.guard_review_reason, "interface: guard reason mentions template")
    add = TG.compile_tile_program(TG.demo_add_f32(2))
    eq(add.canonical_key, T.canonical_func_key(next(iter(add.funcs.values()))),
       "interface: single-node canonical_key is func key")
    check(add.elf_sha256 and len(add.elf_sha256) == 64, "interface: sha256 length")


def test_errors():
    print("== diagnostics ==")

    def expect(fn, substr, msg):
        try:
            fn()
        except TG.TileGenError as e:
            s = str(e)
            check(substr in s, msg + " (msg=%r)" % s)
            return
        except Exception as e:  # pragma: no cover
            check(False, msg + " (wrong exception %r: %s)" % (type(e), e))
            return
        check(False, msg + " (no exception raised)")

    # undefined input: node reads buffer not defined before it
    def undef(ctx):
        ctx.pointwise("y", T.add(T.ld("b"), T.c(1.0)), ["b"], in_dtype="f32",
                      out_dtype="f32", compute="f32", rows=1, width=512)
    expect(lambda: TG.compile_tile_program(TG.TileProgram.program("u", undef, ["a"], ["y"])),
           "before it is defined", "err: undefined input")

    # expr loads a tensor that is not in the node's declared input list
    def badload(ctx):
        ctx.pointwise("y", T.add(T.ld("b"), T.c(1.0)), ["a"], in_dtype="f32",
                      out_dtype="f32", compute="f32", rows=1, width=512)
    expect(lambda: TG.compile_tile_program(TG.TileProgram.program("bl", badload, ["a"], ["y"])),
           "not in node inputs", "err: expr tensor not in node inputs")

    # duplicate output / recalculated output
    def dup(ctx):
        ctx.pointwise("t", T.add(T.ld("a"), T.c(1.0)), ["x"], in_dtype="f32",
                      out_dtype="f32", compute="f32", rows=1, width=512)
        ctx.pointwise("t", T.add(T.ld("a"), T.c(2.0)), ["x"], in_dtype="f32",
                      out_dtype="f32", compute="f32", rows=1, width=512)
    expect(lambda: TG.compile_tile_program(TG.TileProgram.program("d", dup, ["x"], ["y"])),
           "already defined", "err: duplicate out")

    # missing declared output
    def miss(ctx):
        ctx.pointwise("t", T.add(T.ld("a"), T.c(1.0)), ["x"], in_dtype="f32",
                      out_dtype="f32", compute="f32", rows=1, width=512)
    expect(lambda: TG.compile_tile_program(TG.TileProgram.program("m", miss, ["x"], ["y"])),
           "did not produce", "err: missing output")

    # unknown expr op (surfaces as TileIRError -> TileGenError)
    expr = {"op": "pow", "a": T.ld("a"), "b": T.c(2.0)}
    p2 = TG.TileProgram.pointwise("c", ["a"], "y", expr, dtype="f32", rows=1, width=512)
    expect(lambda: TG.compile_tile_program(p2), "unknown expr op", "err: unknown expr op")

    # invalid reduce kind
    expect(lambda: TG.compile_tile_program(TG.TileProgram.reduce(
        "rk", ["x"], "y", "prod", dtype="f32", rows=1)), "kind must be one of",
        "err: invalid reduce kind")

    # alu_kernel refused in sandbox
    p3 = TG.demo_add_f32(1)
    expect(lambda: TG.compile_tile_program(p3, loops_mode="alu_kernel"),
           "alu_kernel", "err: alu_kernel refused")
    expect(lambda: TG.compile_tile_program(p3, loops_mode="alu_kernel"), "P2.2",
           "err: alu_kernel message mentions P2.2")

    # unknown loops mode
    expect(lambda: TG.compile_tile_program(p3, loops_mode="bogus"), "known loops_mode",
           "err: unknown loops mode")

    # override loops_mode on program that requests alu_kernel
    p4 = TG.demo_add_f32(1)
    p4.loops_mode = "alu_kernel"
    expect(lambda: TG.compile_tile_program(p4), "alu_kernel", "err: program loops_mode checked")
    # explicit expand override allowed
    e = TG.compile_tile_program(p4, loops_mode="expand")
    eq(e.loops_mode, "expand", "err: explicit expand overrides program request")

    # overwrite input buffer
    def overw(ctx):
        ctx.pointwise("x", T.add(T.ld("a"), T.c(1.0)), ["x"], in_dtype="f32",
                      out_dtype="f32", compute="f32", rows=1, width=512)
    expect(lambda: TG.compile_tile_program(TG.TileProgram.program("o", overw, ["x"], ["x"])),
           "overwrite program input", "err: overwrite input")

    # no declared outputs
    def no_out(ctx):
        ctx.pointwise("t", T.add(T.ld("a"), T.c(1.0)), ["x"], in_dtype="f32",
                      out_dtype="f32", compute="f32", rows=1, width=512)
    expect(lambda: TG.compile_tile_program(TG.TileProgram.program("noout", no_out, ["x"], [])),
           "has no outputs", "err: program without outputs")

    # bad program name
    pin = TG.TileProgram.pointwise("", ["a"], "y", T.ld("a"), dtype="f32", rows=1)
    expect(lambda: TG.compile_tile_program(pin), "name", "err: empty program name")

    # duplicate inputs
    pin2 = TG.TileProgram.pointwise("dupin", ["a", "a"], "y", T.add(T.ld("a"), T.ld("b")),
                                    dtype="f32", rows=1)
    expect(lambda: TG.compile_tile_program(pin2), "duplicate input", "err: duplicate inputs")

    # empty build -> no nodes
    expect(lambda: TG.compile_tile_program(TG.TileProgram.program(
        "empty", lambda ctx: None, ["x"], ["y"])), "did not produce", "err: empty program")

    # serial validation
    expect(lambda: TG.TileBuilder(TG.demo_add_f32(1)).serial(-1, lambda k: None),
           "non-negative", "err: serial negative count")
    expect(lambda: TG.TileBuilder(TG.demo_add_f32(1)).serial(1, lambda k: None, step=0),
           "positive", "err: serial zero step")

    # plan_tiling limits
    eq(TG.plan_tiling("pointwise", rows=4, width=1024)["tiles"], 2, "tiling: 2 tiles for 1024")
    eq(TG.plan_tiling("pointwise", rows=4, width=512)["tiles"], 1, "tiling: 1 tile for 512")
    expect(lambda: TG.plan_tiling("pointwise", rows=65536), "65535", "tiling: rows over limit")
    expect(lambda: TG.plan_tiling("pointwise", width=65536), "65535", "tiling: width over limit")
    expect(lambda: TG.plan_tiling("pointwise", rows=0), "positive", "tiling: rows zero")
    expect(lambda: TG.plan_tiling("pointwise", width=-1), "positive", "tiling: width negative")

    # pointwise >2 inputs rejected at builder
    def b3(ctx):
        ctx.pointwise("y", T.add(T.ld("a"), T.ld("b")), ["a", "b", "c"], in_dtype="f32",
                      out_dtype="f32", compute="f32", rows=1, width=512)
    expect(lambda: TG.compile_tile_program(TG.TileProgram.program("p3i", b3, ["a", "b", "c"], ["y"])),
           "at most 2", "err: >2 pointwise inputs")

    # wrong reduce inputs
    expect(lambda: TG.compile_tile_program(TG.TileProgram.reduce(
        "rbad", ["a", "b"], "y", "sum", dtype="f32", rows=1)), "one input", "err: reduce inputs")


def test_backend_hook():
    print("== P2 backend hook (Lowerer/compile integration) ==")
    import onnx
    from onnx import helper, TensorProto, numpy_helper
    from xmnpu_ir import XmnpuError
    import xmnpu_onnx_importer as IMP
    import xmnpu_lowering as L
    import xmnpu_compile as XC

    check(hasattr(TG, "TileBackend"), "hook: TileBackend exported")
    be = TG.TileBackend()
    # direct backend ops vs roughly-equivalent modern tile ops via GC interpret
    n = 1000  # not a multiple of 512: exercises the R*512 tail layout
    rng = np.random.default_rng(11)
    x = rng.standard_normal(n).astype("<f2")
    x[:8] = np.array([0.0, -0.0, 1.0, -1.0, 18.0, -18.0, 12.0, -12.0], dtype="<f2")
    y = rng.standard_normal(n).astype("<f2")
    xb = x.tobytes(); yb = y.tobytes()
    for op, nm in (("add", "add"), ("sub", "sub"), ("mul", "mul"), ("max", "max"), ("min", "min")):
        for dt, cast in (("f16", "<f2"), ("f32", "<f4")):
            a = x.astype(cast).tobytes(); b = y.astype(cast).tobytes()
            nodes = be.lower_binary(op, "a", "b", "o", n, dt)
            check(isinstance(nodes, list) and len(nodes) == 1 and nodes[0]["op"] == "tile_pointwise",
                  "hook: lower_binary %s/%s single tile_pointwise" % (op, dt))
            ir = {"inputs": [{"name": "a", "bytes": len(a), "init": hx(a)},
                             {"name": "b", "bytes": len(b), "init": hx(b)}],
                  "nodes": nodes, "outputs": ["o"]}
            c, env = gc_run(ir)
            got = np.frombuffer(env["o"], dtype=cast)[:n]
            aa = np.frombuffer(a, dtype=cast); bb = np.frombuffer(b, dtype=cast)
            ref = {"add": aa + bb, "sub": aa - bb, "mul": aa * bb,
                   "max": np.maximum(aa, bb), "min": np.minimum(aa, bb)}[nm]
            eq(bits(got), bits(ref), "hook: backend %s/%s == numpy" % (op, dt))
    # unsupported op -> None
    check(be.lower_binary("div", "a", "b", "o", 512, "f16") is None, "hook: backend div -> None")
    check(be.lower_relu("x", "o", 0, "f16") is None, "hook: backend n=0 -> None")

    # end-to-end synthetic model: Relu -> Add(const) -> Exp -> Clip(min/max tensors)
    def build_model(tmp):
        xin = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4, 8, 11])
        yout = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4, 8, 11])
        c = numpy_helper.from_array(np.array(0.5, dtype=np.float32), name="c")
        lo = numpy_helper.from_array(np.array(-4.0, dtype=np.float32), name="lo")
        hi = numpy_helper.from_array(np.array(4.0, dtype=np.float32), name="hi")
        nodes = [
            helper.make_node("Relu", ["x"], ["r"]),
            helper.make_node("Add", ["r", "c"], ["a"]),
            helper.make_node("Exp", ["a"], ["e"]),
            helper.make_node("Clip", ["e", "lo", "hi"], ["y"]),
        ]
        g = helper.make_graph(nodes, "hook", [xin], [yout], [c, lo, hi])
        m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 13)])
        m.ir_version = 8
        onnx.checker.check_model(m)
        path = os.path.join(tmp, "hook.onnx")
        onnx.save(m, path)
        return path

    def run(path, backend):
        g = IMP.import_onnx(path, verify=True)
        res = L.lower_graph(g, precision="f16", tile_backend=backend)
        ir = copy.deepcopy(res.legacy_ir)
        ent = res.io_layout["inputs"]["x"]
        flat = np.zeros(4 * 8 * 11, dtype=np.float32)
        flat[:24] = np.array([0.0, -0.0, 1.0, -1.0, 5.0, -5.0, 12.0, -12.0,
                              14.0, -14.0, 20.0, -20.0, 0.5, -0.5, 2.0, -2.0,
                              0.25, -0.25, 3.0, -3.0, 4.0, -4.0, 6.0, -6.0], dtype=np.float32)
        flat[24:] = (np.random.default_rng(13).standard_normal(4 * 8 * 11 - 24) * 3.0).astype(np.float32)
        arr = flat.reshape(1, 4, 8, 11)
        raw = L.pack_input(ent, arr).tobytes()
        for it in ir["inputs"]:
            if it["name"] == ent["buffer"]:
                it["init"] = "hex:" + raw.hex(); it["bytes"] = len(raw)
        comp = GC.compile_graph(ir)
        env = GC.interpret(ir, comp)
        e = res.io_layout["outputs"]["y"]
        out = L.unpack_output(e, env[e["buffer"]])
        return res, comp, out

    with tempfile.TemporaryDirectory() as tmp:
        mp = build_model(tmp)
        r0, c0, o0 = run(mp, None)
        r0b, c0b, o0b = run(mp, "off")
        r1, c1, o1 = run(mp, "tileir")
        eq(bits(o1), bits(o0), "hook: tileir output bitwise == legacy (tail n, finite edges)")
        eq(c0["plan"], c0b["plan"], "hook: backend None == 'off' legacy plan identical")
        eq(json.dumps(r0.legacy_ir, sort_keys=True), json.dumps(r0b.legacy_ir, sort_keys=True),
           "hook: backend None == 'off' legacy IR identical")
        check("tile_backend" not in r0.to_dict(), "hook: default to_dict omits tile_backend")
        eq(r1.to_dict().get("tile_backend"), "tileir", "hook: to_dict tile_backend == tileir")
        eq(r1.stats.get("tileir_ops"), 4, "hook: 4 ops lowered by TileIR")
        eq(r1.stats.get("tileir_fallback"), 0, "hook: no TileIR fallbacks")
        check(r1.stats.get("tileir_nodes", 0) >= 17, "hook: TileIR nodes >= 17 (exp chain)")
        eq(r1.stats.get("tile_ops"), 4, "hook: tile_ops counts lowered ops")
        check("tile_pointwise" in c1["plan"] and "tile_exp_f16" not in c1["plan"],
              "hook: tileir plan uses tile_pointwise, no legacy exp node")

        # probe_lowering
        g = IMP.import_onnx(mp, verify=True)
        p0 = L.probe_lowering(g)
        p1 = L.probe_lowering(g, tile_backend="tileir")
        check(p0.get("supported") and p1.get("supported"), "hook: probe supported both")
        eq(p0["stats"].get("tileir_ops"), 0, "hook: probe off tileir_ops 0")
        eq(p1["stats"].get("tileir_ops"), 4, "hook: probe tileir tileir_ops 4")

        # invalid backend spec -> E_LOWERING; bad backend object falls back
        try:
            L.lower_graph(g, tile_backend="bogus")
            check(False, "hook: invalid tile_backend should raise")
        except XmnpuError as exc:
            eq(getattr(exc, "code", None), "E_LOWERING", "hook: invalid tile_backend E_LOWERING")

        class BadBackend:
            name = "bad"

            def lower_binary(self, *a, **k):
                return None

            def lower_relu(self, *a, **k):
                raise RuntimeError("boom")

            def lower_clip(self, *a, **k):
                return []

        rb, cb, ob = run(mp, BadBackend())
        eq(bits(ob), bits(o0), "hook: fallback output == legacy")
        eq(rb.stats.get("tileir_ops"), 0, "hook: fallback tileir_ops 0")
        check(rb.stats.get("tileir_fallback", 0) >= 4, "hook: fallback counter counts all 4 ops")
        check(any("tileir fallback" in n for n in rb.notes), "hook: fallback notes recorded")
        eq(cb["plan"], c0["plan"], "hook: fallback plan == legacy plan")
        check("tile_pointwise" not in cb["plan"], "hook: fallback plan has no tile_pointwise")

        # compile_model integration: default off, tileir, error without P1
        res_off = XC.compile_model(mp, precision="f16", lowering="p1", out_dir=os.path.join(tmp, "off"),
                                   emit_ir=False)
        check(res_off.status == "ok", "hook: compile_model off ok")
        eq(res_off.report.get("tile_backend"), "off", "hook: compile report tile_backend off")
        eq(res_off.report["lowering"].get("tile_backend"), "off", "hook: report.lowering tile_backend off")
        eq(hashlib.sha256(res_off.compiled["plan"].encode()).hexdigest(),
           hashlib.sha256(c0["plan"].encode()).hexdigest(), "hook: compile off plan == lower_graph legacy")
        res_tir = XC.compile_model(mp, precision="f16", lowering="p1", tile_backend="tileir",
                                   out_dir=os.path.join(tmp, "tir"), emit_ir=False)
        eq(res_tir.report.get("tile_backend"), "tileir", "hook: compile report tile_backend tileir")
        eq(res_tir.report["lowering"]["stats"].get("tileir_ops"), 4, "hook: compile tileir stats")
        eq(res_tir.lowering_stats.get("tileir_nodes"), r1.stats["tileir_nodes"], "hook: compile tileir nodes")
        try:
            XC.compile_model(mp, tile_backend="tileir", analyze_only=True)
            check(False, "hook: tileir without P1 should raise")
        except XmnpuError as exc:
            eq(getattr(exc, "code", None), "E_LOWERING", "hook: tileir requires P1 E_LOWERING")

        # CLI + Report JSON
        outp = os.path.join(tmp, "cli")
        r = subprocess.run([sys.executable, os.path.join(HERE, "xmnpu_compile.py"), mp,
                            "--precision", "f16", "--tile-backend", "tileir", "--out", outp,
                            "--json"], capture_output=True, text=True, timeout=180)
        check(r.returncode == 0, "hook: cli tileir rc 0 (stderr=%s)" % r.stderr[-200:])
        try:
            rep = json.loads(r.stdout)
        except Exception:
            rep = {}
        eq(rep.get("tile_backend"), "tileir", "hook: cli report tile_backend")
        eq(rep.get("lowering", {}).get("stats", {}).get("tileir_ops"), 4, "hook: cli report tileir_ops")


def test_cli():
    print("== CLI ==")
    r = subprocess.run([sys.executable, os.path.join(HERE, "xmnpu_tilegen.py"), "--selftest"],
                       capture_output=True, text=True, timeout=120)
    check(r.returncode == 0, "cli: --selftest rc 0 (rc=%d stderr=%s)" % (r.returncode, r.stderr[-200:]))
    check("selftest OK" in r.stdout and "6 checks" in r.stdout, "cli: --selftest output")
    r2 = subprocess.run([sys.executable, os.path.join(HERE, "xmnpu_tilegen.py"), "--summary"],
                        capture_output=True, text=True, timeout=120)
    check(r2.returncode == 0, "cli: --summary rc 0")
    lines = [ln for ln in r2.stdout.splitlines() if ln.strip()]
    eq(len(lines), 5, "cli: 5 summary lines")
    try:
        summaries = [json.loads(ln) for ln in lines]
        check(all("elf" in s and "nodes" in s for s in summaries), "cli: summary JSON shape")
    except Exception as e:  # pragma: no cover
        check(False, "cli: summary JSON parse: %s" % e)


def test_recipe_provenance():
    print("== recipe provenance (task-77) ==")
    import xmnpu_tileir_provenance as TP

    def build(b):
        b.pointwise("y", T.relu(T.ld("a")), ["a"], in_dtype="f16",
                    out_dtype="f16", compute="f16", n=1000, width=512)
        b.pointwise("z", T.add(T.ld("a"), T.ld("b")), ["a", "b"],
                    in_dtype="f16", out_dtype="f16", compute="f16",
                    n=1000, width=512)

    prog = TG.TileProgram.program("prov", build, ["a", "b"], ["y", "z"], dtype="f16")
    em = TG.compile_tile_program(prog)
    check(len(em.funcs) == 2, "prov: 2 kernels in ELF")
    compiled = {"tile_funcs": em.funcs, "tile_elf": em.elf_name}
    with tempfile.TemporaryDirectory() as td1, tempfile.TemporaryDirectory() as td2, \
            tempfile.TemporaryDirectory() as td3:
        path, data = TO.write_tile_elf(compiled, td1)
        eq(os.path.basename(path), em.elf_name, "prov: write_tile_elf path")
        rpath = path[:-4] + ".recipe.json"
        check(os.path.isfile(rpath), "prov: write_tile_elf writes <stem>.recipe.json")
        recipe = json.load(open(rpath, encoding="utf-8"))
        eq(recipe.get("format"), TP.RECIPE_FORMAT, "prov: recipe format")
        eq(recipe.get("module_name"), "tileir.mida", "prov: recipe module_name")
        eq(recipe.get("elf"), em.elf_name, "prov: recipe elf field")
        eq(recipe.get("elf_sha256"), hashlib.sha256(data).hexdigest(), "prov: recipe sha")
        eq(len(recipe.get("functions", [])), 2, "prov: recipe functions count")
        # order must be builder emission order (dict order), never sorted-by-key silently
        eq([f["expr"] for f in recipe["functions"]],
           [f.to_dict()["expr"] for f in em.funcs.values()],
           "prov: recipe functions preserve builder order")
        rec = TP.tile_elf_provenance(path)
        check(rec.get("ok") is True, "prov: valid replay ok")
        eq(rec.get("module_sha256"), hashlib.sha256(data).hexdigest(), "prov: replay sha")
        eq(rec.get("kernels"), [T.func_kernel_name(f) for f in em.funcs.values()],
           "prov: kernels reported in recipe order")
        check(TP.tile_elf_provenance(path, strict=False).get("ok") is True,
              "prov: strict=False ok shape")

        def code_of(elf_path, expect, msg):
            try:
                TP.tile_elf_provenance(elf_path)
                check(False, msg + " (no error raised)")
            except TP.TileProvenanceError as exc:
                eq(exc.code, expect, msg)
            bad = TP.tile_elf_provenance(elf_path, strict=False)
            check(bad.get("ok") is False and bad.get("errors", [{}])[0].get("code") == expect,
                  msg + " (strict=False errors[0].code)")

        def rewrite(recipe_obj, target=rpath):
            with open(target, "w", encoding="utf-8") as fp:
                json.dump(recipe_obj, fp)

        # bad file name
        badname = os.path.join(td1, "not_a_tile.elf")
        with open(badname, "wb") as fp:
            fp.write(data)
        code_of(badname, "E_TILE_PROV_PATH", "prov: bad basename rejected")

        # missing recipe
        norecipe = os.path.join(td2, em.elf_name)
        with open(norecipe, "wb") as fp:
            fp.write(data)
        code_of(norecipe, "E_TILE_PROV_MISSING", "prov: missing recipe rejected")

        # recipe format / field tampering
        for mutate, expect, label in (
            (lambda r: r.__setitem__("format", "xmnpu-other"), "E_TILE_PROV_FORMAT",
             "prov: bad format"),
            (lambda r: r.__setitem__("elf", "tile_000000000000.elf"), "E_TILE_PROV_NAME",
             "prov: recipe elf field mismatch"),
            (lambda r: r.__setitem__("elf_sha256", "0" * 64), "E_TILE_PROV_SHA",
             "prov: elf_sha256 mismatch"),
            (lambda r: r.pop("module_name"), "E_TILE_PROV_SCHEMA",
             "prov: missing module_name"),
            (lambda r: r["functions"][0].pop("n"), "E_TILE_PROV_SCHEMA",
             "prov: function missing field"),
        ):
            r2 = json.loads(json.dumps(recipe))
            mutate(r2)
            rewrite(r2)
            code_of(path, expect, label)
        # functions sorted by canonical key instead of emission order -> bytes differ
        r2 = json.loads(json.dumps(recipe))
        r2["functions"] = sorted(r2["functions"],
                                 key=lambda d: T.canonical_func_key(T.TileFunc.from_dict(d)))
        # ensure a genuinely different order for this pair
        if [d["expr"] for d in r2["functions"]] == [d["expr"] for d in recipe["functions"]]:
            r2["functions"] = list(reversed(r2["functions"]))
        rewrite(r2)
        code_of(path, "E_TILE_PROV_REPLAY", "prov: reordered functions replay mismatch")
        # tampered function -> name mismatch (valid but different recipe)
        r2 = json.loads(json.dumps(recipe))
        r2["functions"][0]["n"] = 1001
        rewrite(r2)
        code_of(path, "E_TILE_PROV_NAME", "prov: tampered function changes kernel name")
        # duplicate kernel
        r2 = json.loads(json.dumps(recipe))
        r2["functions"].append(json.loads(json.dumps(r2["functions"][0])))
        rewrite(r2)
        code_of(path, "E_TILE_PROV_DUP", "prov: duplicate kernel rejected")
        rewrite(recipe)

        # invalid JSON
        with open(rpath, "w", encoding="utf-8") as fp:
            fp.write("{not json")
        code_of(path, "E_TILE_PROV_JSON", "prov: invalid JSON rejected")
        # tampered no-recipe write path: helper itself refuses wrong bytes/name
        try:
            TP.write_tile_recipe_for_compiled(compiled, td2, b"not-the-elf")
            check(False, "prov: write helper rejects wrong data")
        except TP.TileProvenanceError as exc:
            eq(exc.code, "E_TILE_PROV_REPLAY", "prov: write helper rejects wrong data")
        bad_c = {"tile_funcs": em.funcs, "tile_elf": "tile_" + "0" * 12 + ".elf"}
        try:
            TO.write_tile_elf(bad_c, td3)
            check(False, "prov: write_tile_elf rejects mismatched elf name")
        except TP.TileProvenanceError as exc:
            eq(exc.code, "E_TILE_PROV_NAME", "prov: write_tile_elf rejects mismatched elf name")
        check(not os.path.exists(os.path.join(td3, bad_c["tile_elf"])),
              "prov: failed write leaves no half-written ELF")
        # build helper preserves order and computes name
        b_r = TP.build_tile_recipe(em.funcs)
        eq(b_r["elf"], em.elf_name, "prov: build_tile_recipe elf name")
        eq([d["expr"] for d in b_r["functions"]],
           [f.to_dict()["expr"] for f in em.funcs.values()],
           "prov: build_tile_recipe preserves order")
        check(isinstance(TP.recipe_path_for_elf(path), str), "prov: recipe_path_for_elf")


def main():
    print("xmnpu_tilegen tests (version %s)" % TG.TILEGEN_VERSION)
    test_add_f32()
    test_exp_f16()
    test_relu_f16()
    test_affine_clamp_f16()
    test_reduce_mean()
    test_loops()
    test_compound_expr()
    test_interface_fields()
    test_errors()
    test_backend_hook()
    test_recipe_provenance()
    test_cli()
    print("\nTOTAL %d checks: %s" % (PASS[0], "PASS" if not FAIL else "FAIL (%d)" % len(FAIL)))
    if FAIL:
        for f in FAIL:
            print("  -", f)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
