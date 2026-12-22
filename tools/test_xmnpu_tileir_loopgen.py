#!/usr/bin/env python3
"""xmnpu TileIR LoopGen tests (task-91, S2, offline).

Run:
  tools/mlvenv/bin/python tools/test_xmnpu_tileir_loopgen.py
  tools/mlvenv/bin/python tools/test_xmnpu_tileir_loopgen.py --full
  tools/mlvenv/bin/python tools/test_xmnpu_tileir_loopgen.py --emit-elf DIR

Coverage (all offline; never touches the device, guard registration or GC):
  1. P-M1-isomorphic default ELF: sha256/size/48 words/byte equality with the
     `xmnpu_kernels_p2probe.build_pm1_alu_loop` reconstruction; plan args order
     (out, in, u64 count); interpret == ref_pm1_alu_loop_out.
  2. Reference interpreter: sequential f32 accumulation, boundary lengths,
     zero tail, buffer/count diagnostics.
  3. Plan args / count / buffer limits (slot4 only, 1..1024 default 8).
  4. supports()/fail-closed matrix: tma_loop_v1 supports False and raises
     E_TMA_LOOP_UNVERIFIED (spec, dict, node, candidate ABI); unknown template.
  5. compile-time expand delegation to xmnpu_tilegen.compile_tile_program:
     identical TileEmit/ELF/canonical key; demo_add and loop_step frozen ELF
     digests unchanged; GC has no loopgen import (default plans untouched).
  6. Alignment parity with row_fallback E_ROW_ALIGN + node-field mutual
     exclusion (loop vs row_fallback); tiling/rows/dtype/advance/predication.
  7. Static validator: non-default immediate recipes (only words 0/1 may
     differ) and mutation corpus mirroring kc-guard2's §9.34 negative list
     (count slot8/u32, d4c/d44 targets, sync7/3/4, TMA ops, load/store,
     NOP padding, text length, arg/abi/info/kernel/module).
  8. CLI (--selftest/--summary/--emit-elf to temp dir); `--full` additionally
     checks the 15 frozen model plans against the P4 device expectation
     (default off path + tileir for densenet121/googletest... see FROZEN_PLANS).
"""
import argparse
import copy
import hashlib
import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile

import numpy as np

WS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import xmnpu_asm as A                    # noqa: E402
import xmnpu_elf as E                    # noqa: E402
import xmnpu_graph_compiler as GC        # noqa: E402
import xmnpu_kernels_p2probe as P2       # noqa: E402
import xmnpu_tilegen as TG               # noqa: E402
import xmnpu_tileir as T                 # noqa: E402
import xmnpu_tileir_loop as TL           # noqa: E402
import xmnpu_tileir_loopgen as LG        # noqa: E402

PASS = [0]
FAIL = []

ELF_DIR = None
FULL = False


def check(cond, msg):
    if cond:
        PASS[0] += 1
    else:
        FAIL.append(msg)
        print("  FAIL:", msg)


def eq(a, b, msg):
    check(a == b, msg + ("" if a == b else " (a=%r b=%r)" % (a, b)))


def expect(exc_cls, fn, msg, code=None):
    try:
        fn()
    except exc_cls as e:
        got = getattr(e, "code", None)
        if code is not None and got != code:
            check(False, "%s: expected code %s got %s (%s)" % (msg, code, got, e))
        else:
            PASS[0] += 1
        return e
    except Exception as e:  # noqa: BLE001
        check(False, "%s: expected %s got %s: %s"
              % (msg, exc_cls.__name__, type(e).__name__, e))
        return e
    check(False, "%s: expected %s, nothing raised" % (msg, exc_cls.__name__))
    return None


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def baseline_words():
    return LG.baseline_loop_words()


def make_elf_from_words(words, *, kname=LG.ALU_LOOP_BASELINE_KERNEL,
                        mname=LG.ALU_LOOP_BASELINE_MODULE,
                        arg=None, abi=None, info=None, sreg=16, vreg=16):
    text = b"".join(int(w & 0xFFFFFFFFFFFFFFFF).to_bytes(8, "little")
                    for w in words)
    kd = A.kernel_def(kname, text, sreg=sreg, vreg=vreg,
                      arg=arg if arg is not None else A.make_arg([0, 2, 4], dtype=3),
                      abi=abi, info=info)
    return A.build_elf([kd], module_name=mname)


def check_words_mutation(name, idx, newword, code):
    ws = baseline_words()
    ws[idx] = newword
    expect(LG.LoopGenError, lambda: LG.validate_alu_loop_words(ws),
           "words mutation %s (idx=%d)" % (name, idx), code=code)
    elf = make_elf_from_words(ws)
    expect(LG.LoopGenError, lambda: LG.validate_alu_loop_elf(elf),
           "elf mutation %s (idx=%d)" % (name, idx), code=code)


def check_elf_mutation(name, mutator, code):
    base = LG.emit_alu_loop().elf_bytes
    m = E.MidaElf.parse(base)
    k = m.kernels[0]
    words = [int.from_bytes(k.text[i:i + 8], "little")
             for i in range(0, len(k.text), 8)]
    kw = dict(kname=k.name, mname=m.module_name, arg=k.arg, abi=k.abi,
              info=k.info)
    mutator(kw, words)
    if kw.get("text") is not None:
        # align=0: keep the deliberately truncated text length (no NOP pad)
        kd = A.kernel_def(kw["kname"], kw["text"], sreg=16, vreg=16,
                          arg=kw["arg"], abi=kw["abi"], info=kw["info"],
                          align=0)
        elf = A.build_elf([kd], module_name=kw["mname"])
    else:
        elf = make_elf_from_words(words, kname=kw["kname"], mname=kw["mname"],
                                  arg=kw["arg"], abi=kw["abi"], info=kw["info"])
    expect(LG.LoopGenError, lambda: LG.validate_alu_loop_elf(elf),
           "elf mutation %s" % name, code=code)


# ---------------------------------------------------------------------------
# 1. default identity with P-M1
# ---------------------------------------------------------------------------
def test_default_identity():
    print("== default P-M1-isomorphic ELF ==")
    em = LG.emit_alu_loop()
    eq(em.template, "alu_loop_v1", "template")
    eq(em.abi, LG.ALU_LOOP_ABI, "abi")
    eq(em.loops_mode, "alu_kernel", "loops_mode")
    eq(em.elf_sha256, LG.ALU_LOOP_BASELINE_SHA256, "baseline sha")
    eq(len(em.elf_bytes), LG.ALU_LOOP_ELF_BYTES, "baseline ELF bytes")
    eq(em.kernel_name, "aluLoopProbe", "kernel name")
    eq(em.module_name, "kc.alu.loop.mida", "module name")
    eq(em.k_arg, A.make_arg([0, 2, 4], dtype=3), "k_arg slots 0/2/4")
    eq(em.k_arg.hex(), "000302030403", "k_arg hex")
    eq(em.elf_name, "loop_alu_%s.elf" % LG.ALU_LOOP_BASELINE_SHA256[:12],
       "elf name")
    eq(em.plan_args(), ["arg=ptr:out", "arg=ptr:in", "arg=u64:8"],
       "plan args default order")
    eq(em.extra, {"block": (128, 1, 1), "dispatch": (1, 1, 1),
                  "traversal": 1, "shared": 0x20000}, "launch extra")
    eq(list(em.spec.tiling.__dict__.items()),
       [("rows", 1), ("width", 8), ("elem_bytes", 4), ("in_dtype", "f32"),
        ("out_dtype", "f32"), ("row_stride_bytes", None)], "default tiling")

    # byte equality with the independently-built P-M1 probe module
    meta = P2.build_pm1_alu_loop(write=False)
    eq(meta["sha256"], em.elf_sha256, "p2probe sha matches")
    eq(meta["words"], 48, "p2probe 48 words")
    # compare bytes against the archived P-M1 device-verified probe ELF
    with open(os.path.join(WS, "artifacts/xmnpu/p2probes",
                           "probe_aluLoopProbe_%s.elf"
                           % LG.ALU_LOOP_BASELINE_SHA256[:10]), "rb") as f:
        ref_bytes = f.read()
    eq(em.elf_bytes, ref_bytes, "ELF bytes equal artifacts probe")
    eq(hashlib.sha256(ref_bytes).hexdigest(), em.elf_sha256, "probe file sha")

    # k_text 48 words / 384B; only word0/1 are immediates
    v = LG.validate_alu_loop_elf(em.elf_bytes)
    eq((v["words"], v["text_bytes"]), (48, 384), "text 48w/384B")
    eq((v["early_exit_target"], v["backedge_target"]), (34, 20),
       "branch targets 34/20")
    eq(v["is_pm1_default"], True, "validator reports default")
    eq(v["elf_name"], em.elf_name, "validator elf name")
    w = baseline_words()
    eq(len(w), 48, "48 words with padding")
    check(all(x == A.NOP_WORD for x in w[36:]), "words 36..47 stock NOP")
    eq(w[0], A.movi_v(4, 0), "word0 movi_v(4,0)")
    eq(w[1], A.movi_v(12, 0x3F800000), "word1 movi_v(12,1.0)")
    eq(w[2], A.sync(), "word2 sync")
    eq((w[11] >> 52, (w[11] >> 32) & 0xFF, w[11] & 0xFFFFF),
       (0xD02, 0x13, 0x6004), "word11 count load slot4")
    eq((w[32] >> 52, (w[32] >> 32) & 0xFF, w[32] & 0xFFFFF),
       (0xD02, 0x13, 0xC004), "word32 count update slot4")
    eq(w[20] >> 52, 0x800, "word20 load op 0x800")
    eq(w[21], A.vec_binary(0x01, reg=4, src_a=4, src_b=12), "word21 ALU hook")
    eq(w[23], A.vec_move_512(reg=0, src=4), "word23 move hook")
    eq(w[25] >> 52, 0x820, "word25 store op 0x820")
    eq(w[18] >> 52, 0xD44, "word18 d44 early-exit")
    eq(w[33] >> 52, 0xD4C, "word33 d4c back-edge")
    eq((w[34] >> 52, (w[34] >> 32) & 0xFF), (0xD00, 0x21),
       "word34 d00/21 epilogue")
    eq(w[34] & 0xFFFFFFFF, 0x80F7, "word34 epilogue low 0x80f7")
    eq(w[35] >> 52, 0xD40, "word35 EXIT")

    # interpret vs P2 reference
    ref = P2.ref_pm1_alu_loop_out(8).tobytes()
    eq(em.interpret(8), ref, "interpret(8) == ref_pm1_alu_loop_out(8)")
    eq(struct.unpack("<8f", ref[:32]), (1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0),
       "reference values 1..8")
    eq(ref[32:], b"\x00" * (4096 - 32), "tail bytes zero")
    eq(em.interpret(3)[:12], ref[:12], "prefix property (first 3 values)")
    eq(em.interpret(3)[12:], b"\x00" * (4096 - 12), "prefix tail zero")

    # LoopEmit helpers
    s = em.summary()
    eq(s["elf_sha256"], em.elf_sha256, "summary sha")
    eq(s["plan_args"], em.plan_args(), "summary plan args")
    eq(s["spec"]["template"], "alu_loop_v1", "summary spec template")
    eq(s["spec"]["alu"], {"init_bits": 0, "step_bits": 0x3F800000},
       "summary alu bits")


# ---------------------------------------------------------------------------
# 2. interpreter
# ---------------------------------------------------------------------------
def test_interpret():
    print("== reference interpreter ==")
    eqs = LG.emit_alu_loop().interpret(1024)
    want = np.zeros(1024, dtype="<f4")
    acc = np.float32(0.0)
    step = np.float32(1.0)
    for i in range(1024):
        acc = np.float32(acc + step)
        want[i] = acc
    eq(eqs, want.tobytes(), "length 1024 == sequential f32 adds")
    for n in (1, 2, 5, 8, 17, 257, 511, 512, 513):
        got = LG.interpret_alu_loop(count=n)
        eq(struct.unpack("<%df" % n, got[:4 * n]), tuple(float(i + 1) for i in range(n)),
           "length %d values" % n)
        eq(got[4 * n:], b"\x00" * (4096 - 4 * n), "length %d tail zero" % n)

    # non-default init/step: sequential f32 accumulation (not init + k*step)
    spec = {"alu": {"init_f32": -2.0, "step_f32": 0.25}}
    got = LG.interpret_alu_loop(spec, count=4)
    eq(struct.unpack("<4f", got[:16]), (-1.75, -1.5, -1.25, -1.0),
       "init/step values")
    spec2 = {"alu": {"init_f32": 1.0, "step_f32": 1e8}}
    got2 = LG.interpret_alu_loop(spec2, count=3)
    # 1.0 + 1e8 = 1e8 (f32), then 1e8 + 1e8 = 2e8, then 3e8
    eq(struct.unpack("<3f", got2[:12]), (1e8, 2e8, 3e8),
       "sequential accumulation precision (vs init+k*step)")

    expect(LG.LoopGenError, lambda: LG.interpret_alu_loop(count=0),
           "count=0 rejected", code="E_LOOP_COUNT_VALUE")
    expect(LG.LoopGenError, lambda: LG.interpret_alu_loop(count=1025),
           "count=1025 rejected", code="E_LOOP_COUNT_VALUE")
    expect(LG.LoopGenError, lambda: LG.interpret_alu_loop(count=8, buf_bytes=16),
           "buf too small rejected", code="E_LOOP_TILING")
    expect(LG.LoopGenError, lambda: LG.interpret_alu_loop(count=8, buf_bytes=4097),
           "buf not multiple of 4 rejected", code="E_LOOP_TILING")
    expect(LG.LoopGenError, lambda: LG.interpret_alu_loop(count=8, buf_bytes=0),
           "buf=0 rejected", code="E_LOOP_TILING")
    ok_buf = LG.interpret_alu_loop(count=8, buf_bytes=64)
    eq(len(ok_buf), 64, "custom buffer size 64")


# ---------------------------------------------------------------------------
# 3. plan args / limits
# ---------------------------------------------------------------------------
def test_plan_args():
    print("== plan args / count limits ==")
    eq(LG.alu_loop_plan_args(8), ["arg=ptr:out", "arg=ptr:in", "arg=u64:8"],
       "plan args 8")
    eq(LG.alu_loop_plan_args(1), ["arg=ptr:out", "arg=ptr:in", "arg=u64:1"],
       "plan args 1")
    eq(LG.alu_loop_plan_args(1024),
       ["arg=ptr:out", "arg=ptr:in", "arg=u64:1024"], "plan args 1024")
    eq(LG.alu_loop_plan_args(None), ["arg=ptr:out", "arg=ptr:in", "arg=u64:8"],
       "plan args default len 8")
    eq(LG.alu_loop_plan_args(5, out_name="o", in_name="i"),
       ["arg=ptr:o", "arg=ptr:i", "arg=u64:5"], "plan args custom names")
    for bad, code in ((0, "E_LOOP_COUNT_VALUE"), (1025, "E_LOOP_COUNT_VALUE"),
                      (-1, "E_LOOP_COUNT_VALUE"), (True, "E_LOOP_COUNT_VALUE"),
                      ("8", "E_LOOP_COUNT_VALUE"), (8.0, "E_LOOP_COUNT_VALUE")):
        expect(LG.LoopGenError, lambda b=bad: LG.alu_loop_plan_args(b),
               "plan count %r rejected" % (bad,), code=code)
    em = LG.emit_alu_loop({"count": {"kind": "u64_argv4", "slot": 4, "value": 32}})
    eq(em.plan_args(), ["arg=ptr:out", "arg=ptr:in", "arg=u64:32"],
       "spec count value in plan args")
    eq(em.plan_args(7), ["arg=ptr:out", "arg=ptr:in", "arg=u64:7"],
       "override count in plan args")
    # ELF independent of plan count value
    eq(em.elf_sha256, LG.ALU_LOOP_BASELINE_SHA256, "count value does not change ELF")
    expect(LG.LoopGenError,
           lambda: LG.validate_loop_spec({"count": {"value": 1025}}),
           "spec count out of range", code="E_LOOP_COUNT_VALUE")
    expect(LG.LoopGenError,
           lambda: LG.validate_loop_spec({"count": {"slot": 8}}),
           "slot8 count rejected", code="E_LOOP_COUNT_SLOT")
    expect(LG.LoopGenError,
           lambda: LG.validate_loop_spec({"count": {"kind": "u32_argv4"}}),
           "u32 count rejected", code="E_LOOP_COUNT_SLOT")
    # plan count out of range but ELF still valid: plan_args raises only
    em2 = LG.emit_alu_loop()
    expect(LG.LoopGenError, lambda: em2.plan_args(0), "emit plan_args(0) rejected",
           code="E_LOOP_COUNT_VALUE")


# ---------------------------------------------------------------------------
# 4. supports / fail-closed
# ---------------------------------------------------------------------------
def test_supports_fail_closed():
    print("== supports / tma_loop_v1 fail-closed ==")
    be = LG.LoopBackend()
    eq(be.name, "loopgen", "backend name")
    eq(be.version, LG.LOOPGEN_VERSION, "backend version")
    eq(be.supports("alu_loop_v1"), True, "supports alu string")
    eq(be.supports("tma_loop_v1"), False, "supports tma string False")
    eq(be.supports("bogus"), False, "supports bogus False")
    eq(be.supports(LG.LoopSpec()), True, "supports default LoopSpec")
    eq(be.supports(LG.LoopSpec(template="tma_loop_v1")), False,
       "supports tma LoopSpec False")
    eq(be.supports({"template": "tma_loop_v1"}), False,
       "supports tma dict False")
    eq(be.supports(TG.demo_add_f32(1, 512)), True, "supports TileProgram expand")
    eq(be.supports(TG.demo_add_f32(1, 512), loops_mode="expand"), True,
       "supports TileProgram expand explicit")
    eq(be.supports(TG.demo_add_f32(1, 512), loops_mode="alu_kernel"), False,
       "supports TileProgram alu_kernel False")
    st = be.status()
    eq(st["supported_templates"], ["alu_loop_v1"], "status supported")
    eq(st["blocked_templates"], ["tma_loop_v1"], "status blocked")
    eq(st["tma_loop_v1"]["verified"], False, "status tma verified False")
    eq(st["tma_loop_v1"]["supported"], False, "status tma supported False")
    eq(len(st["tma_loop_v1"]["blockers"]), 2, "status tma 2 blockers")
    eq(st["alu_loop_v1_baseline_sha256"], LG.ALU_LOOP_BASELINE_SHA256,
       "status baseline sha")
    eq(LG.tma_loop_status()["verified"], False, "tma_loop_status verified")
    eq(LG.TMA_LOOP_VERIFIED, False, "module TMA_LOOP_VERIFIED False")
    eq(LG.SUPPORTED_TEMPLATES, ("alu_loop_v1",), "SUPPORTED_TEMPLATES")

    # tma_loop_v1 rejected everywhere (spec / dict / node / candidate ABI / compile)
    for spec in ({"template": "tma_loop_v1"},
                 LG.LoopSpec(template="tma_loop_v1"),
                 {"template": "alu_loop_v1", "abi": LG.TMA_LOOP_ABI_CANDIDATE}):
        expect(LG.LoopGenError, lambda s=spec: LG.validate_loop_spec(s),
               "validate tma/candidate %r" % (type(spec).__name__,),
               code="E_TMA_LOOP_UNVERIFIED")
        expect(LG.LoopGenError, lambda s=spec: LG.emit_alu_loop(s),
               "emit tma/candidate %r" % (type(spec).__name__,),
               code="E_TMA_LOOP_UNVERIFIED")
        expect(LG.LoopGenError, lambda s=spec: LG.compile_loop(s),
               "compile tma/candidate %r" % (type(spec).__name__,),
               code="E_TMA_LOOP_UNVERIFIED")
    expect(LG.LoopGenError,
           lambda: LG.validate_node_loop({"id": "n0", "loop": {"template": "tma_loop_v1"}}),
           "node tma loop rejected", code="E_TMA_LOOP_UNVERIFIED")
    expect(LG.LoopGenError,
           lambda: LG.validate_loop_spec({"template": "mystery"}),
           "unknown template rejected", code="E_LOOP_TEMPLATE")
    expect(LG.LoopGenError,
           lambda: LG.emit_alu_loop({"abi": "something_else"}),
           "wrong abi rejected", code="E_LOOP_ABI")


# ---------------------------------------------------------------------------
# 5. compile-time expand delegation / frozen defaults
# ---------------------------------------------------------------------------
FROZEN_DEMO_ADD_SHA = "dc44b5373e3d46020c8b8e9133596f24dbbb9e03001ef35b0dc9b33cc353a226"
FROZEN_LOOP_STEP_SHA = "913cb912f00dc1c2c22f97f4f21b6416c8b6f78c97f31881fa722052dc69f7c0"


def _loop_step_program():
    def build(ctx):
        state = {"prev": "x"}

        def body(idx):
            last = idx == 8
            out = "y" if last else "s_%d" % idx
            state["prev"] = ctx.pointwise(
                out, T.add(T.ld("a"), T.c(float(idx))), [state["prev"]],
                in_dtype="f32", out_dtype="f32", compute="f32", rows=1,
                width=512)
        ctx.serial(3, body, var="i", start=2, step=3, unroll=2)
    return TG.TileProgram.program("loop_step", build, ["x"], ["y"], dtype="f32")


def test_expand_delegation():
    print("== compile-time expand delegation / default plans ==")
    prog = TG.demo_add_f32(3, 512)
    d = LG.compile_loop(prog)
    ref = TG.compile_tile_program(prog, loops_mode="expand")
    eq(d.elf_bytes, ref.elf_bytes, "demo_add ELF bytes identical")
    eq(d.elf_sha256, ref.elf_sha256, "demo_add ELF sha identical")
    eq(d.elf_name, ref.elf_name, "demo_add elf name identical")
    eq(d.canonical_key, ref.canonical_key, "demo_add canonical key identical")
    eq(d.nodes, ref.nodes, "demo_add nodes identical")
    eq(d.loops, ref.loops, "demo_add loops identical")
    eq(d.elf_sha256, FROZEN_DEMO_ADD_SHA, "demo_add frozen sha unchanged")
    eq(d.elf_name, "tile_7577f26ec6e3.elf", "demo_add frozen elf name")

    lp = _loop_step_program()
    dl = LG.compile_loop(lp)
    rl = TG.compile_tile_program(lp, loops_mode="expand")
    eq(dl.elf_sha256, rl.elf_sha256, "loop_step ELF sha identical")
    eq(len(dl.nodes), 3, "loop_step 3 expanded nodes")
    eq([n["out"] for n in dl.nodes], ["s_2", "s_5", "y"], "loop_step node order")
    eq(dl.elf_sha256, FROZEN_LOOP_STEP_SHA, "loop_step frozen sha unchanged")
    eq(dl.elf_name, "tile_d8284998ef27.elf", "loop_step frozen elf name")
    eq([(l.var, l.count, l.start, l.step, l.depth) for l in dl.loops],
       [("i", 3, 2, 3, 0)], "loop_step loop metadata")

    # mode diagnostics
    expect(LG.LoopGenError,
           lambda: LG.compile_loop(prog, loops_mode="alu_kernel"),
           "TileProgram alu_kernel rejected", code="E_LOOP_MODE")
    expect(LG.LoopGenError,
           lambda: LG.compile_loop({"template": "alu_loop_v1"}, loops_mode="expand"),
           "LoopSpec expand rejected", code="E_LOOP_MODE")
    expect(LG.LoopGenError, lambda: LG.compile_loop(12345),
           "bad program rejected", code="E_LOOP_PROGRAM")
    expect(LG.LoopGenError, lambda: LG.compile_loop(None),
           "None program rejected", code="E_LOOP_PROGRAM")
    # backend compile dispatch
    em = LG.LoopBackend().compile({"template": "alu_loop_v1"})
    eq(isinstance(em, LG.LoopEmit), True, "backend returns LoopEmit")
    eq(em.elf_sha256, LG.ALU_LOOP_BASELINE_SHA256, "backend alu ELF sha")

    # GC must not import loopgen (default plans untouched by this module)
    with open(os.path.join(HERE, "xmnpu_graph_compiler.py"), encoding="utf-8") as f:
        gc_src = f.read()
    check("loopgen" not in gc_src, "GC source has no loopgen import/hook")
    with open(os.path.join(HERE, "xmnpu_tilegen.py"), encoding="utf-8") as f:
        tg_src = f.read()
    check("tileir_loopgen" not in tg_src, "tilegen source unchanged by loopgen")


# ---------------------------------------------------------------------------
# 6. alignment parity & row_fallback mutual exclusion
# ---------------------------------------------------------------------------
def test_alignment_conflict():
    print("== alignment / tiling / row_fallback conflict ==")
    for w in (4, 8, 12, 16, 64):
        LG.validate_alignment(w, 4)
        PASS[0] += 1
    for w in (1, 2, 3, 5, 6, 7, 9, 15):
        expect(LG.LoopGenError, lambda w=w: LG.validate_alignment(w, 4),
               "W=%d f32 alignment" % w, code="E_ROW_ALIGN")
        expect(LG.LoopGenError,
               lambda w=w: LG.validate_loop_spec({"tiling": {"width": w}}),
               "spec W=%d rejected" % w, code="E_ROW_ALIGN")
    LG.validate_alignment(8, 4)  # P-M1 P default
    LG.validate_alignment(4, 4, row_stride_bytes=16)  # aligned contiguous
    expect(LG.LoopGenError, lambda: LG.validate_alignment(8, 4, row_stride_bytes=64),
           "non-contiguous stride rejected", code="E_LOOP_TILING")
    expect(LG.LoopGenError, lambda: LG.validate_alignment(0, 4),
           "W=0 rejected", code="E_LOOP_TILING")
    expect(LG.LoopGenError, lambda: LG.validate_alignment(8, 0),
           "elem_bytes=0 rejected", code="E_LOOP_TILING")

    # P-M1-valid tiling variants
    for t in ({"width": 8, "rows": 1}, {"width": 4, "rows": 1},
              {"width": 16, "rows": 64}, {"width": 1024, "rows": 1},
              {"width": 8, "rows": 128}):
        s = LG.validate_loop_spec({"tiling": t})
        eq((s.tiling.width, s.tiling.rows), (t["width"], t["rows"]),
           "tiling %r accepted" % (t,))
    expect(LG.LoopGenError,
           lambda: LG.validate_loop_spec({"tiling": {"width": 8, "rows": 129}}),
           "rows*width > 1024 rejected", code="E_LOOP_TILING")
    expect(LG.LoopGenError,
           lambda: LG.validate_loop_spec({"tiling": {"width": 8, "rows": 0}}),
           "rows=0 rejected", code="E_LOOP_TILING")
    for t in ({"elem_bytes": 2}, {"in_dtype": "f16"}, {"out_dtype": "i8"},
              {"out_dtype": "u8"}):
        expect(LG.LoopGenError, lambda t=t: LG.validate_loop_spec({"tiling": t}),
               "non-f32 tiling %r rejected" % (t,), code="E_LOOP_DTYPE")
    expect(LG.LoopGenError,
           lambda: LG.validate_loop_spec({"advance": {"kind": "delta_bytes", "delta": 4}}),
           "advance rejected", code="E_LOOP_ADVANCE")
    expect(LG.LoopGenError,
           lambda: LG.validate_loop_spec({"predication": {"kind": "tail_box"}}),
           "predication rejected", code="E_LOOP_PREDICATION")
    expect(LG.LoopGenError,
           lambda: LG.validate_loop_spec({"loop_var": "j"}),
           "loop_var rejected", code="E_LOOP_TILING")
    expect(LG.LoopGenError,
           lambda: LG.validate_loop_spec({"depth": 1}),
           "nested depth rejected", code="E_LOOP_TILING")
    expect(LG.LoopGenError,
           lambda: LG.validate_loop_spec({"row_fallback": True}),
           "LoopSpec row_fallback rejected", code="E_LOOP_ROW_FALLBACK_CONFLICT")
    for spec in ({"alu": {"init_bits": -1}}, {"alu": {"step_bits": 1 << 32}},
                 {"alu": {"init_bits": "0"}}, {"alu": {"init_bits": True}}):
        expect(LG.LoopGenError, lambda s=spec: LG.validate_loop_spec(s),
               "bad alu bits %r rejected" % (spec,), code="E_LOOP_ALU_BITS")

    # node-level mutual exclusion / validation
    expect(LG.LoopGenError,
           lambda: LG.validate_node_loop({"id": "n0", "row_fallback": True,
                                          "loop": {"template": "alu_loop_v1"}}),
           "loop+row_fallback conflict", code="E_LOOP_ROW_FALLBACK_CONFLICT")
    expect(LG.LoopGenError,
           lambda: LG.check_row_fallback_conflict(
               {"id": "n0", "cfg": {"row_fallback": True},
                "tile_loop": "alu_loop_v1"}),
           "cfg row_fallback + tile_loop conflict",
           code="E_LOOP_ROW_FALLBACK_CONFLICT")
    expect(LG.LoopGenError,
           lambda: LG.validate_node_loop({"id": "n0", "row_fallback": True}),
           "row_fallback-only node has no loop", code="E_LOOP_PROGRAM")
    s = LG.validate_node_loop({"id": "n0", "loop": {"template": "alu_loop_v1"}})
    eq(s.template, "alu_loop_v1", "valid alu loop node")
    s2 = LG.validate_node_loop({"id": "n0", "loop": "alu_loop_v1"})
    eq(s2.template, "alu_loop_v1", "loop string shorthand accepted")
    LG.check_row_fallback_conflict({"id": "n0", "row_fallback": True})
    PASS[0] += 1
    LG.check_row_fallback_conflict({"id": "n0", "loop": "alu_loop_v1"})
    PASS[0] += 1


# ---------------------------------------------------------------------------
# 7. non-default recipes + validator mutations
# ---------------------------------------------------------------------------
def test_validator_and_mutations():
    print("== static validator / negative corpus ==")
    em = LG.emit_alu_loop()
    v = LG.validate_alu_loop_elf(em.elf_bytes)
    eq(v["sha256"], em.elf_sha256, "validator default sha")
    eq(v["kernel_name"], "aluLoopProbe", "validator kernel")
    eq(v["module_name"], "kc.alu.loop.mida", "validator module")
    eq(v["k_arg"], "000302030403", "validator k_arg")

    # non-default immediate recipe: only words 0/1 differ, same size/names
    em2 = LG.emit_alu_loop({"alu": {"init_f32": 1.0, "step_f32": 0.5}})
    eq(len(em2.elf_bytes), LG.ALU_LOOP_ELF_BYTES, "nondefault ELF size 1696")
    eq(em2.kernel_name, "aluLoopProbe", "nondefault same kernel name")
    eq(em2.module_name, "kc.alu.loop.mida", "nondefault same module")
    eq(em2.elf_sha256 != em.elf_sha256, True, "nondefault sha differs")
    eq(em2.elf_name, "loop_alu_%s.elf" % em2.elf_sha256[:12],
       "nondefault elf name by sha")
    v2 = LG.validate_alu_loop_elf(em2.elf_bytes)
    eq((v2["init_bits"], v2["step_bits"]),
       (LG.f32_bits(1.0), LG.f32_bits(0.5)), "validator nondefault bits")
    eq(v2["is_pm1_default"], False, "validator nondefault flag")
    w1 = baseline_words()
    w2 = [int.from_bytes(LG.A.kernel_def(
        LG.ALU_LOOP_BASELINE_KERNEL,
        LG._build_asm(LG.f32_bits(1.0), LG.f32_bits(0.5)), sreg=16, vreg=16,
        arg=LG._kernel_arg()).text[i:i + 8], "little") for i in range(0, 384, 8)]
    eq([i for i, (a, b) in enumerate(zip(w1, w2)) if a != b], [0, 1],
       "nondefault differs only at words 0/1")
    # deterministic & bits/f32 equivalence
    eq(em2.elf_sha256, LG.emit_alu_loop(
        {"alu": {"init_bits": LG.f32_bits(1.0), "step_bits": LG.f32_bits(0.5)}})
       .elf_sha256, "nondefault bits/f32 deterministic")
    # special bit patterns accepted (u32 immediates only)
    for init_bits, step_bits in ((0x80000000, 0x3F800000),  # -0.0 / 1.0
                                 (0x00000000, 0xBF800000),  # 0 / -1.0
                                 (0x7FC00000, 0x7F800000)):  # NaN / Inf
        e = LG.emit_alu_loop({"alu": {"init_bits": init_bits,
                                      "step_bits": step_bits}})
        vv = LG.validate_alu_loop_elf(e.elf_bytes)
        eq((vv["init_bits"], vv["step_bits"]), (init_bits, step_bits),
           "special bits 0x%08x/0x%08x roundtrip" % (init_bits, step_bits))

    # --- word-level mutation corpus -------------------------------------
    check_words_mutation("count slot8 (word11)", 11,
                         A.word(0xD02, 0x13, 0x6008, reg=0), "E_LOOP_COUNT_SLOT")
    check_words_mutation("count update slot8 (word32)", 32,
                         A.word(0xD02, 0x13, 0xC008, reg=0), "E_LOOP_COUNT_SLOT")
    # u32 count style: change matching slot? simulate by changing word11 to 0x6000
    check_words_mutation("count slot0 (word11)", 11,
                         A.word(0xD02, 0x13, 0x6000, reg=0), "E_LOOP_COUNT_SLOT")
    # d4c back-edge target 19 / 21 (P-M1 delta -13 => 0xffff3)
    b4c = baseline_words()[33]
    for target, delta in ((19, -14), (21, -12)):
        w = (b4c & ~0xFFFFF) | (delta & 0xFFFFF)
        check_words_mutation("d4c target %d" % target, 33, w, "E_LOOP_BRANCH")
    # d44 early-exit target 33 / 35 (P-M1 low 0x10 => +16 -> 34)
    b44 = baseline_words()[18]
    for target, delta in ((33, 15), (35, 17)):
        w = (b44 & ~0xFFFFF) | (delta & 0xFFFFF)
        check_words_mutation("d44 target %d" % target, 18, w, "E_LOOP_BRANCH")
    # body sync7/3/4 (words 2, 22, 24)
    for idx in (2, 22, 24):
        check_words_mutation("sync7 at word%d" % idx, idx,
                             A.sync(1, 0, 0, 7), "E_LOOP_SYNC")
    check_words_mutation("sync3 at word22", 22, A.sync(2, 0, 0, 3), "E_LOOP_SYNC")
    check_words_mutation("sync4 at word24", 24, A.sync(1, 0, 0, 4), "E_LOOP_SYNC")
    # TMA ops in ALU hooks / body (a00 load, a20 store, c00 bind)
    for idx in (21, 23):
        for nm, op in (("a00", 0x800), ("a20", 0x820), ("c00", 0xC00)):
            check_words_mutation("%s TMA op at hook word%d" % (nm, idx), idx,
                                 A.word(op, 0x00, 0x04100000, reg=0, b5l=0),
                                 "E_LOOP_TMA_IN_ALU")
    # load/store altered (reg / low / b4)
    bw = baseline_words()
    check_words_mutation("load reg changed", 20, bw[20] ^ (1 << 44), "E_LOOP_BODY")
    check_words_mutation("load low changed", 20, bw[20] ^ 0x10000, "E_LOOP_BODY")
    check_words_mutation("store reg changed", 25, bw[25] ^ (0xF << 44), "E_LOOP_BODY")
    check_words_mutation("store b4 changed", 25, bw[25] ^ (1 << 32), "E_LOOP_BODY")
    # ALU hook changes
    check_words_mutation("alu hook sub instead of add", 21,
                         A.vec_binary(0x1A, reg=4, src_a=4, src_b=12), "E_LOOP_BODY")
    check_words_mutation("move hook hi16 changed", 23,
                         A.vec_move_512(reg=0, src=4, hi16=1), "E_LOOP_BODY")
    # NOP padding non-zero
    check_words_mutation("padding word38 non-NOP", 38, 0xD2007F0100000000,
                         "E_LOOP_PADDING")
    check_words_mutation("padding word47 non-NOP", 47, 0x1, "E_LOOP_PADDING")
    # word0/word1 non-movi shape
    check_words_mutation("word0 sync", 0, A.sync(), "E_LOOP_ALU_BITS")
    check_words_mutation("word1 wrong reg", 1, A.movi_v(13, 0x3F800000),
                         "E_LOOP_ALU_BITS")
    # stock branch words replaced by non-d44/d4c ops
    check_words_mutation("word18 NOP", 18, A.NOP_WORD, "E_LOOP_BRANCH")
    check_words_mutation("word33 NOP", 33, A.NOP_WORD, "E_LOOP_BRANCH")
    # count/epilogue word changed to other op
    check_words_mutation("word34 wrong epilogue", 34,
                         A.word(0xD00, 0x20, 0x80F7, reg=0, b5l=0), "E_LOOP_TEMPLATE")

    # wrong word count (shorter / longer)
    ws = baseline_words()
    expect(LG.LoopGenError, lambda: LG.validate_alu_loop_words(ws[:47]),
           "47 words rejected", code="E_LOOP_TEMPLATE")
    expect(LG.LoopGenError, lambda: LG.validate_alu_loop_words(ws + [A.NOP_WORD]),
           "49 words rejected", code="E_LOOP_TEMPLATE")
    expect(LG.LoopGenError, lambda: LG.validate_alu_loop_words([]),
           "0 words rejected", code="E_LOOP_TEMPLATE")

    # --- ELF-level mutations --------------------------------------------
    check_elf_mutation("k_arg slot6", lambda kw, w: kw.update(
        arg=A.make_arg([0, 2, 6], dtype=3)), "E_LOOP_ARG")
    check_elf_mutation("k_arg slots 0/2/4/6", lambda kw, w: kw.update(
        arg=A.make_arg([0, 2, 4, 6], dtype=3)), "E_LOOP_ARG")
    check_elf_mutation("k_arg dtype", lambda kw, w: kw.update(
        arg=A.make_arg([0, 2, 4], dtype=2)), "E_LOOP_ARG")
    check_elf_mutation("k_abi control 0x2630", lambda kw, w: kw.update(
        abi=A.make_abi(16, 16, 0, control_raw=0x2630, mode_raw=0x18)),
        "E_LOOP_ABI")
    check_elf_mutation("k_abi sreg 32", lambda kw, w: kw.update(
        abi=A.make_abi(32, 16, 0, control_raw=0x2620, mode_raw=0x18)),
        "E_LOOP_ABI")
    base_info = A.kernel_def("x", LG._build_asm(0, 0x3F800000), sreg=16,
                             vreg=16).info
    check_elf_mutation("k_info changed", lambda kw, w: kw.update(
        info=bytes([base_info[0] ^ 1]) + base_info[1:]), "E_LOOP_TEMPLATE")
    check_elf_mutation("kernel name", lambda kw, w: kw.update(
        kname="aluLoopProbeX"), "E_LOOP_TEMPLATE")
    check_elf_mutation("module name", lambda kw, w: kw.update(
        mname="kc.alu.loop2.mida"), "E_LOOP_TEMPLATE")
    # shortened text (38 words -> not 48)
    short = baseline_words()[:38]
    check_elf_mutation("text 38 words", lambda kw, w: kw.update(
        text=b"".join(int(x).to_bytes(8, "little") for x in short)),
        "E_LOOP_TEMPLATE")
    # non-ELF garbage
    expect(LG.LoopGenError, lambda: LG.validate_alu_loop_elf(b"not an elf"),
           "garbage ELF rejected", code="E_LOOP_TEMPLATE")
    # zero/multi-kernel ELF
    kd = A.kernel_def("aluLoopProbe", LG._build_asm(0, 0x3F800000), sreg=16,
                      vreg=16, arg=A.make_arg([0, 2, 4], dtype=3))
    two = A.build_elf([kd, kd], module_name="kc.alu.loop.mida")
    expect(LG.LoopGenError, lambda: LG.validate_alu_loop_elf(two),
           "2-kernel ELF rejected", code="E_LOOP_TEMPLATE")
    # ELF word mutation through ELF path also rejected (count slot8 at ELF level)
    ws2 = baseline_words()
    ws2[11] = A.word(0xD02, 0x13, 0x6008, reg=0)
    bad_elf = make_elf_from_words(ws2)
    expect(LG.LoopGenError, lambda: LG.validate_alu_loop_elf(bad_elf),
           "ELF count slot8 rejected", code="E_LOOP_COUNT_SLOT")


# ---------------------------------------------------------------------------
# 8. CLI
# ---------------------------------------------------------------------------
def test_cli():
    print("== CLI ==")
    py = sys.executable
    tool = os.path.join(HERE, "xmnpu_tileir_loopgen.py")
    r = subprocess.run([py, tool, "--selftest"], capture_output=True, text=True)
    eq(r.returncode, 0, "CLI --selftest rc (stderr=%s)" % r.stderr.strip()[-200:])
    check("selftest" in r.stdout and "PASS" in r.stdout, "CLI --selftest output")
    r2 = subprocess.run([py, tool, "--summary"], capture_output=True, text=True)
    eq(r2.returncode, 0, "CLI --summary rc")
    sj = json.loads(r2.stdout)
    eq(sj["elf_sha256"], LG.ALU_LOOP_BASELINE_SHA256, "CLI summary sha")
    with tempfile.TemporaryDirectory() as td:
        r3 = subprocess.run([py, tool, "--emit-elf", td], capture_output=True,
                            text=True)
        eq(r3.returncode, 0, "CLI --emit-elf rc")
        fn = os.path.join(td, "loop_alu_%s.elf" % LG.ALU_LOOP_BASELINE_SHA256[:12])
        check(os.path.isfile(fn), "CLI emitted ELF file")
        with open(fn, "rb") as f:
            eb = f.read()
        eq(hashlib.sha256(eb).hexdigest(), LG.ALU_LOOP_BASELINE_SHA256,
           "CLI emitted ELF sha")
        r4 = subprocess.run([py, tool, "--emit-elf", td, "--init-f32", "1.0",
                             "--step-f32", "0.5"], capture_output=True, text=True)
        eq(r4.returncode, 0, "CLI --emit-elf nondefault rc")
        em2 = LG.emit_alu_loop({"alu": {"init_f32": 1.0, "step_f32": 0.5}})
        fn2 = os.path.join(td, em2.elf_name)
        check(os.path.isfile(fn2), "CLI emitted nondefault ELF")
        with open(fn2, "rb") as f:
            eq(hashlib.sha256(f.read()).hexdigest(), em2.elf_sha256,
               "CLI nondefault ELF sha")


# ---------------------------------------------------------------------------
# 9. --full: 15 frozen model plans vs P4 device expectation
# ---------------------------------------------------------------------------
FROZEN_PLANS = {
    "mnist": ("off", "5c650c473905b449a04e03c9f709d9602274241a0437d5c2beac8123142393f4"),
    "super_resolution": ("off", "baa804278ab745daf6bb05ad5639dc6e78329d2bfe17a2c6637f6e9b428d673d"),
    "candy": ("off", "b17438ef52bb16b0f80fee2b3308ffd479300ea82c94cb954fcc60ce6c27677c"),
    "mosaic": ("off", "d47526afd83c8be951322ad2720f5a2ad669e73e6d9ccf749ba74a97441c7105"),
    "ultraface_rfb320": ("off", "cfb7fb4fdb1ca544c34f0210ea440df71381e596948456314b13acc00f61f938"),
    "mobilenetv2": ("off", "04a6102f86d88a1ba46113869675ca8d97157a1582e2c5566e4bd79f43185ce6"),
    "squeezenet11": ("off", "8629fa11a0993d732b19704990a037c3a0ddcbaf73be25ac4ce7f2f68d63bcde"),
    "shufflenetv2": ("off", "dca6d03becca49a4c9782c2e5c63b1a458fcd038b0f0a98ecb0229171add17d9"),
    "inceptionv1": ("off", "9238118531d402093a2556efa156716c17d762b75636aa2bc08416a2a5da4f53"),
    "emotion_ferplus": ("off", "feb347374a09e0f019387d03ac68b58f3d333289bf5201e502dee691c2300872"),
    "tinyyolov2": ("off", "ba3db60e8170eb07d95cf0f6d91624f2a514dee5cfd4019cc2876041b0c0d2d3"),
    "efficientnet_lite4": ("off", "38d3cee17c5f8ba95eb675a513847599924f72d5cdf82571b526442d67559005"),
    "resnet18_v2": ("off", "1c7db427d8212f93be8e46e668f99a00db20cd23fa41183b938d4ff4eac5d680"),
    "densenet121": ("tileir", "74a6edaf405d79e080bca6569218669994bbc42fbafd5ea69339f7dc183c7833"),
    "googlenet": ("tileir", "b89729e8766096dccc236d3f0dc7e982d0e9fb7b9f28a377b00245c4c950a995"),
}


def test_frozen_plans():
    print("== --full: 15 frozen model plans vs P4 expectation ==")
    py = sys.executable
    e2e = os.path.join(HERE, "xmnpu_e2e_model.py")
    off_models = [m for m, (tb, _) in FROZEN_PLANS.items() if tb == "off"]
    tile_models = [m for m, (tb, _) in FROZEN_PLANS.items() if tb == "tileir"]
    results = {}
    import tempfile
    tmp_root = tempfile.mkdtemp(prefix="loopgen_full_")
    reports_dir = os.path.join(HERE, "..", "models", "reports")
    reports_dir = os.path.normpath(reports_dir)

    def _reports_snapshot():
        if not os.path.isdir(reports_dir):
            return []
        snap = []
        for fn in sorted(os.listdir(reports_dir)):
            p = os.path.join(reports_dir, fn)
            if os.path.isfile(p):
                st = os.stat(p)
                snap.append((fn, st.st_size, st.st_mtime_ns))
        return snap

    snap_before = _reports_snapshot()
    try:
        for tb, models in (("off", off_models), ("tileir", tile_models)):
            cmd = [py, e2e, "--dry-run", "--json", "--no-report",
                   "--report-dir", os.path.join(tmp_root, "reports"),
                   "--work-root", os.path.join(tmp_root, "work"),
                   "--tile-backend", tb, "--models"] + models
            r = subprocess.run(cmd, capture_output=True, text=True)
            if r.returncode != 0:
                check(False, "e2e dry-run %s rc=%d stderr=%s"
                      % (tb, r.returncode, r.stderr.strip()[-300:]))
                continue
            for row in json.loads(r.stdout):
                results[row["id"]] = row["plan_sha256"]
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)
    snap_after = _reports_snapshot()
    eq(snap_after, snap_before,
       "--full e2e dry-run leaves models/reports untouched")
    eq(sorted(results), sorted(FROZEN_PLANS), "all 15 models compiled")
    for m, (tb, sha) in sorted(FROZEN_PLANS.items()):
        eq(results.get(m), sha, "frozen plan sha %s (%s)" % (m, tb))


# ---------------------------------------------------------------------------
def test_kcir_interop():
    print("== kc-ir task-90 interop (read-only, no kc-ir writes) ==")
    if TL is None:
        check(True, "kc-ir loop module unavailable (skipped)")
        return
    ex = TL.example_loop()
    prog = TL.parse_loop(ex)
    check(LG.is_kcir_loop(prog), "is_kcir_loop(LoopProgram)")
    check(LG.is_kcir_loop(ex), "is_kcir_loop(canonical dict)")
    eq(LG.supports(prog), False, "supports(kcir LoopProgram) False")
    eq(LG.supports(ex), False, "supports(kcir dict) False")
    eq(LG.supports(TL.parse_loop(TL.example_loop())), False,
       "supports(parsed example) False")
    if hasattr(ex, "to_dict"):
        ex = ex.to_dict()
    for fn, label in ((lambda: LG.validate_loop_spec(prog),
                       "validate_loop_spec(prog)"),
                      (lambda: LG.validate_loop_spec(ex),
                       "validate_loop_spec(dict)"),
                      (lambda: LG.compile_loop(prog), "compile_loop(prog)")):
        try:
            fn()
            check(False, label + " must raise E_TMA_LOOP_UNVERIFIED")
        except LG.LoopGenError as e:
            eq(e.code, "E_TMA_LOOP_UNVERIFIED", label + " code")
            check("blocked" in str(e) or "P-L2a" in str(e),
                  label + " detail carries blockers")
    # malformed kc-ir loop: mapped to E_LOOP_INVALID (never a bare ValueError)
    bad = copy.deepcopy(ex)
    bad["count"] = {"kind": "argv_u64", "slot": 8}
    try:
        LG.validate_loop_spec(bad)
        check(False, "malformed kc-ir loop must raise")
    except LG.LoopGenError as e:
        eq(e.code, "E_LOOP_INVALID", "malformed kc-ir -> E_LOOP_INVALID")
        check("E_LOOP_SCHEMA" in str(e) or "E_LOOP" in str(e),
              "kc-ir diagnostics preserved")
    # non-kcir malformed dicts: LoopGenError (no raw ValueError from dict())
    try:
        LG.validate_loop_spec({"template": "tma_loop_v1",
                               "advance": ["row_off"]})
        check(False, "bad advance list must raise")
    except LG.LoopGenError as e:
        check(e.code in ("E_LOOP_PROGRAM", "E_TMA_LOOP_UNVERIFIED"),
              "bad advance -> LoopGenError (%s)" % e.code)
    except ValueError as e:
        check(False, "bad advance must not leak ValueError: %s" % e)
    try:
        LG.validate_loop_spec({"row_fallback": True})
        check(False, "row_fallback spec must raise")
    except LG.LoopGenError as e:
        eq(e.code, "E_LOOP_ROW_FALLBACK_CONFLICT", "row_fallback conflict")
    except ValueError as e:
        check(False, "row_fallback must not leak ValueError: %s" % e)
    try:
        LG.check_row_fallback_conflict(
            {"id": "n0", "row_fallback": True, "loop": {"template": "alu_loop_v1"}})
        check(False, "node conflict must raise")
    except LG.LoopGenError as e:
        eq(e.code, "E_LOOP_ROW_FALLBACK_CONFLICT", "node conflict code")
    # read-only kc-ir status / cross-module contract; flags untouched
    st = LG.kcir_loop_status(prog)
    for k in ("template", "kernel_key", "kernel_name", "elf_name",
              "canonical_hash", "generation_ready", "blockers",
              "pending_features"):
        check(k in st, "kcir_loop_status key " + k)
    eq(st["template"], "tma_loop_v1", "kcir status template")
    eq(st["generation_ready"], False, "kc-ir generation_ready False")
    check(st["blockers"], "kc-ir blockers non-empty")
    check(st["kernel_key"].startswith("loop:tma_loop_v1:"),
          "kc-ir kernel_key namespace")
    cm = LG.cross_module_contract()
    eq(cm["kc_ir_available"], True, "cross module kc-ir available")
    eq(cm["interop"]["supports_kcir_example"], False,
       "cross module supports tma_loop_v1 False")
    check(cm["interop"]["example_kernel_key"].startswith("loop:tma_loop_v1:"),
          "cross module example kernel_key")
    eq(bool(getattr(TL, "TMA_LOOP_V1_DEVICE_VERIFIED", False)), False,
       "kc-ir TMA device flag untouched")
    eq(bool(getattr(TL, "TMA_LOOP_V1_GUARD_REGISTERED", False)), False,
       "kc-ir TMA guard flag untouched")
    # LoopEmit canonical / plan_args_dict / guard_contract (kc-ir shape)
    e = LG.emit_alu_loop()
    ck = e.canonical_key()
    check(ck == "loop:alu_loop_v1:" + e.kernel_hash(),
          "canonical key = loop:<template>:<kernel_hash>")
    check(ck.startswith("loop:alu_loop_v1:"), "canonical key namespace")
    pad = e.plan_args_dict()
    eq(pad["schema"], LG.ALU_LOOP_SCHEMA, "plan_args_dict schema")
    check(pad["schema"] != LG.IRC_SCHEMA, "alu schema independent of kc-ir")
    eq(pad["source"], "xmnpu_tileir_loopgen", "plan_args_dict source")
    eq(pad["kernel_key"], ck, "plan_args_dict kernel_key == canonical_key")
    eq(pad["canonical_key"], ck, "plan_args_dict canonical_key alias")
    eq(pad["kernel_hash"], e.kernel_hash(), "plan_args_dict kernel_hash")
    eq(pad["elf_name"], e.elf_name, "plan_args_dict elf_name")
    eq(pad["k_arg"], e.k_arg.hex(), "plan_args_dict k_arg")
    eq(pad["args"], e.plan_args(), "plan_args_dict args")
    eq(pad["device_verified"], True, "plan_args_dict default device_verified")
    eq(pad["guard_registered"], False, "plan_args_dict guard_registered False")
    eq(pad["generation_ready"], True, "plan_args_dict generation_ready")
    check(pad["blockers"], "plan_args_dict blockers pending guard")
    check("parse_loop" in pad["note"], "plan_args_dict note mentions scope")
    eq(pad["count"]["kernel_key_includes_value"], False, "count not in key")
    gc_ = e.guard_contract()
    eq(gc_["schema"], LG.ALU_LOOP_SCHEMA, "guard contract schema")
    eq(gc_["source"], "xmnpu_tileir_loopgen", "guard contract source")
    eq(gc_["template"], "alu_loop_v1", "guard contract template")
    eq(gc_["abi"], LG.ALU_LOOP_ABI, "guard contract abi")
    eq(gc_["guard_registered"], False, "guard contract guard_registered")
    eq(gc_["device_verified"], True, "guard contract default device_verified")
    eq(gc_["kernel_key"], ck, "guard contract kernel_key")
    eq(gc_["elf_sha256"], e.elf_sha256, "guard contract elf sha")
    eq(gc_["expected"]["default_sha256"], LG.ALU_LOOP_BASELINE_SHA256,
       "guard contract expected default sha")
    check(isinstance(gc_["static_checks"], list) and gc_["static_checks"],
          "guard contract static_checks")
    check(isinstance(gc_["negative_tests"], list) and gc_["negative_tests"],
          "guard contract negative_tests")
    for k in ("abi_contract", "tiling_contract", "template_recipe",
              "sha_policy", "pending_evidence"):
        check(k in gc_, "guard contract key " + k)
    # canonical key: count value ignored, tiling width/init/step included
    e_len = LG.emit_alu_loop({"count": {"value": 32}})
    eq(e_len.kernel_hash(), e.kernel_hash(),
       "count value excluded from canonical key")
    eq(e_len.elf_sha256, e.elf_sha256, "count value does not change ELF")
    e_w = LG.emit_alu_loop({"tiling": {"width": 16}})
    check(e_w.kernel_hash() != e.kernel_hash(),
          "tiling width included in canonical key")
    eq(e_w.elf_sha256, e.elf_sha256, "tiling width does not change ELF")
    e_h = LG.emit_alu_loop({"alu": {"init_f32": 1.0}})
    check(e_h.kernel_hash() != e.kernel_hash(),
          "alu init included in canonical key")
    check(e_h.elf_sha256 != e.elf_sha256, "alu init changes ELF")
    eq(e_h.guard_contract()["device_verified"], False,
       "non-default recipe device_verified False")
    # loopgen-owned schema must not be mis-parsed by kc-ir parse_loop
    try:
        TL.parse_loop({"schema": LG.ALU_LOOP_SCHEMA,
                       "template": "alu_loop_v1"})
        check(False, "kc-ir parse_loop must reject alu schema")
    except TL.LoopIRError:
        check(True, "kc-ir parse_loop rejects loopgen alu schema")


# ---------------------------------------------------------------------------
# 9b. tma_loop_v1 offline draft generator (P-L2a frozen bytes; fail-closed)
# ---------------------------------------------------------------------------
def test_tma_loop_draft():
    print("== tma_loop_v1 draft generator (offline / fail-closed) ==")
    # -- blocked by default despite the draft generator being present --
    eq(LG.TMA_LOOP_VERIFIED, False, "tma draft: TMA_LOOP_VERIFIED False")
    eq(LG.supports("tma_loop_v1"), False, "tma draft: supports False")
    eq(LG.supports(LG.TmaLoopSpec()), False, "tma draft: supports spec False")
    expect(LG.LoopGenError, lambda: LG.emit_tma_loop(),
           "tma draft: emit_tma_loop default blocked",
           code="E_TMA_LOOP_UNVERIFIED")
    expect(LG.LoopGenError,
           lambda: LG.emit_tma_loop({"template": "tma_loop_v1"}),
           "tma draft: emit dict blocked", code="E_TMA_LOOP_UNVERIFIED")
    expect(LG.LoopGenError,
           lambda: LG.compile_loop({"template": "tma_loop_v1"}),
           "tma draft: compile_loop blocked", code="E_TMA_LOOP_UNVERIFIED")
    st = LG.tma_loop_status()
    eq(st["verified"], False, "tma draft: status verified False")
    eq(st["supported"], False, "tma draft: status supported False")
    eq(st["draft_generator_ready"], True, "tma draft: draft generator ready")
    eq(st["baseline_sha256"], LG.TMA_LOOP_BASELINE_SHA256,
       "tma draft: status baseline sha")
    eq(st["device_status"], "FAILED_ZERO_OUTPUT_PENDING_FIX",
       "tma draft: device status failed")
    eq(len(st["blockers"]), 2, "tma draft: two blockers")

    # -- offline draft (allow_unverified) == frozen P-L2a bytes --
    e = LG.emit_tma_loop(allow_unverified=True)
    eq(e.elf_sha256, LG.TMA_LOOP_BASELINE_SHA256,
       "tma draft: default ELF sha == frozen P-L2a")
    eq(len(e.elf_bytes), LG.TMA_LOOP_ELF_BYTES, "tma draft: ELF 2040 bytes")
    eq(e.elf_name, "probe_ProbeTmaLoopF32_3bc935fea2.elf",
       "tma draft: ELF name matches P-L2a artifact")
    eq(e.kernel_name, "ProbeTmaLoopF32", "tma draft: kernel name")
    eq(e.module_name, "probe_p2_tmaloop.mida", "tma draft: module name")
    eq(e.k_arg, LG.TMA_LOOP_K_ARG, "tma draft: k_arg")
    eq(e.k_arg.hex(), "000302030403", "tma draft: k_arg raw")
    eq(e.device_verified, False, "tma draft: emit device_verified False")
    eq(e.template, "tma_loop_v1", "tma draft: template")
    eq(e.abi, LG.TMA_LOOP_DRAFT_ABI, "tma draft: draft abi")
    eq(e.loops_mode, "tma_kernel", "tma draft: loops_mode")
    eq(e.extra, {"block": "512", "dispatch": "1", "traversal": 0,
                 "shared": 0x20000}, "tma draft: extra")
    info = LG.validate_tma_loop_elf(e.elf_bytes)
    check(info["ok"], "tma draft: ELF validates")
    eq(info["words"], 49, "tma draft: 49 source words")
    eq(info["padded_words"], 64, "tma draft: 64 padded words")
    eq(info["d4c06_indexes"], [28, 44], "tma draft: two d4c/06 markers")
    eq(info["early_exit_target"], 45, "tma draft: d44 early exit target")
    eq(info["backedge_target"], 29, "tma draft: d4c/02 backedge target")
    eq(info["device_verified"], False, "tma draft: validate not verified")
    eq(info["kernel_name"], "ProbeTmaLoopF32", "tma draft: info kernel")
    eq(info["module_name"], "probe_p2_tmaloop.mida", "tma draft: info module")
    eq(info["sha256"], LG.TMA_LOOP_BASELINE_SHA256,
       "tma draft: validate sha")

    # -- plan text / args == frozen P-L2a plan --
    args = e.plan_args(2)
    eq(args, [
        "arg=tma:a:3:0:512,2,1:512,2,1,1:512,1,1,1",
        "arg=tma:c:3:1:512,2,1:512,2,1,1:512,1,1,1",
        "arg=u64:2",
    ], "tma draft: plan args exact")
    plan = e.plan(2)
    psha = hashlib.sha256(plan.encode("utf-8")).hexdigest()
    eq(psha, LG.TMA_LOOP_BASELINE_PLAN_SHA256,
       "tma draft: plan sha == frozen P-L2a plan")
    check(plan.startswith("# xmnpu P-L2a tma_loop_v1 probe plan (task-87, "
                          "local-only / device_verified=false)\n"),
          "tma draft: plan header")
    check("buf a 4096 zero\n" in plan, "tma draft: plan buf a size")
    check("block=512 dispatch=1 traversal=0 shared=0x20000" in plan,
          "tma draft: plan launch attrs")
    _art = os.path.join(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__))), "artifacts", "xmnpu", "p2tmaloop")
    _plan_path = os.path.join(_art, "pl2a_tmaloop.xkg")
    if os.path.exists(_plan_path):
        with open(_plan_path, "rb") as _fh:
            eq(plan.encode("utf-8"), _fh.read(),
               "tma draft: plan bytes == on-disk P-L2a plan")
    _elf_path = os.path.join(_art, "probe_ProbeTmaLoopF32_3bc935fea2.elf")
    if os.path.exists(_elf_path):
        with open(_elf_path, "rb") as _fh:
            eq(e.elf_bytes, _fh.read(),
               "tma draft: ELF bytes == on-disk P-L2a ELF")

    # -- count / window bounds --
    for bad in (0, 5, -1, True, "2"):
        expect(LG.LoopGenError,
               lambda b=bad: e.plan_args(b),
               "tma draft: bad count %r rejected" % (bad,),
               code="E_LOOP_COUNT_VALUE")
    # stride 4096 -> max 2 rows inside 8KiB windows
    e_s = LG.emit_tma_loop({"stride_bytes": 4096}, allow_unverified=True)
    check(e_s.elf_sha256 != LG.TMA_LOOP_BASELINE_SHA256,
          "tma draft: stride changes ELF sha")
    check(e_s.canonical_key() != e.canonical_key(),
          "tma draft: stride changes canonical key")
    info_s = LG.validate_tma_loop_elf(e_s.elf_bytes, {"stride_bytes": 4096})
    check(info_s["ok"], "tma draft: stride-4096 ELF validates")
    eq(info_s["default"], False, "tma draft: stride-4096 not default")
    e_s.plan_args(2)
    expect(LG.LoopGenError, lambda: e_s.plan_args(3),
           "tma draft: stride 4096 count 3 rejected",
           code="E_LOOP_COUNT_VALUE")

    # -- interpret reference (f32 add, deterministic, count 1..4) --
    import numpy as _np
    x = _np.arange(2 * 512, dtype="<f4").reshape(2, 512) * _np.float32(0.125)
    y = e.interpret(2, x)
    y_ref = (x + _np.float32(1.0)).astype("<f4").tobytes()
    eq(y, y_ref, "tma draft: interpret count=2 == x+1.0 f32")
    eq(e.interpret(2), LG.interpret_tma_loop(count=2),
       "tma draft: interpret deterministic default input")
    y1 = e.interpret(1, x[:1])
    eq(y1, (x[:1] + _np.float32(1.0)).astype("<f4").tobytes(),
       "tma draft: interpret count=1")
    expect(LG.LoopGenError, lambda: e.interpret(5),
           "tma draft: interpret count 5 rejected",
           code="E_LOOP_COUNT_VALUE")
    expect(LG.LoopGenError, lambda: e.interpret(2, x[:1]),
           "tma draft: interpret wrong shape rejected",
           code="E_LOOP_TILING")

    # -- non-default addend (offline draft only) --
    e2 = LG.emit_tma_loop({"addend_bits": 0x40000000},
                          allow_unverified=True)
    check(e2.elf_sha256 != e.elf_sha256,
          "tma draft: addend changes ELF")
    check(e2.canonical_key() != e.canonical_key(),
          "tma draft: addend changes canonical key")
    y2 = e2.interpret(2, x)
    eq(y2, (x + _np.float32(2.0)).astype("<f4").tobytes(),
       "tma draft: addend=2.0 interpret")

    # -- kernel dict / guard contract (pending, never verified) --
    kd = e.kernel_dict()
    eq(kd["schema"], LG.TMA_LOOP_SCHEMA, "tma draft: kernel schema")
    eq(kd["template"], "tma_loop_v1", "tma draft: kernel template")
    eq(kd["abi"]["desc_slots"], {"A": 0, "C": 2},
       "tma draft: desc slots")
    eq(kd["count"]["slot"], 4, "tma draft: count slot 4")
    eq(kd["markers"]["d4c06_indexes"], [28, 44],
       "tma draft: markers in kernel dict")
    check(e.canonical_key() == "loop:tma_loop_v1:" + e.kernel_hash(),
          "tma draft: canonical key namespace")
    gc_ = e.guard_contract()
    eq(gc_["template"], "tma_loop_v1", "tma draft: guard contract template")
    eq(gc_["device_verified"], False, "tma draft: guard device_verified False")
    eq(gc_["guard_registered"], False,
       "tma draft: guard_registered False")
    eq(gc_["status"], "draft_pending_probe_fix_and_guard_registration",
       "tma draft: guard status")
    check(gc_["blockers"], "tma draft: guard blockers")
    eq(gc_["expected"]["default_sha256"], LG.TMA_LOOP_BASELINE_SHA256,
       "tma draft: guard expected sha")
    eq(gc_["expected"]["default_plan_sha256"],
       LG.TMA_LOOP_BASELINE_PLAN_SHA256, "tma draft: guard expected plan sha")
    check("d4c06_indexes" in gc_["template_recipe"],
          "tma draft: guard recipe markers")

    # -- spec validation (narrow draft surface) --
    expect(LG.LoopGenError,
           lambda: LG.emit_tma_loop({"template": "tma_loop_v1", "body": []},
                                    allow_unverified=True),
           "tma draft: runtime body rejected", code="E_LOOP_PROGRAM")
    expect(LG.LoopGenError,
           lambda: LG.emit_tma_loop({"count": 2}, allow_unverified=True),
           "tma draft: compile-time count field rejected",
           code="E_LOOP_PROGRAM")
    expect(LG.LoopGenError,
           lambda: LG.emit_tma_loop({"row_fallback": True},
                                    allow_unverified=True),
           "tma draft: row_fallback conflict",
           code="E_LOOP_ROW_FALLBACK_CONFLICT")
    expect(LG.LoopGenError,
           lambda: LG.emit_tma_loop({"width": 256}, allow_unverified=True),
           "tma draft: width 256 rejected", code="E_LOOP_TILING")
    expect(LG.LoopGenError,
           lambda: LG.emit_tma_loop({"stride_bytes": 2049},
                                    allow_unverified=True),
           "tma draft: unaligned stride rejected", code="E_LOOP_TILING")
    expect(LG.LoopGenError,
           lambda: LG.emit_tma_loop({"stride_bytes": 1024},
                                    allow_unverified=True),
           "tma draft: stride < row bytes rejected", code="E_LOOP_TILING")
    expect(LG.LoopGenError,
           lambda: LG.emit_tma_loop({"stride_bytes": 12288},
                                    allow_unverified=True),
           "tma draft: stride > window rejected", code="E_LOOP_TILING")
    expect(LG.LoopGenError,
           lambda: LG.emit_tma_loop({"addend_bits": -1},
                                    allow_unverified=True),
           "tma draft: bad addend rejected", code="E_LOOP_ALU_BITS")
    expect(LG.LoopGenError,
           lambda: LG.emit_tma_loop({"template": "alu_loop_v1"},
                                    allow_unverified=True),
           "tma draft: wrong template rejected", code="E_LOOP_TEMPLATE")
    expect(LG.LoopGenError,
           lambda: LG.emit_tma_loop({"abi": "bogus"}, allow_unverified=True),
           "tma draft: wrong abi rejected", code="E_LOOP_ABI")
    expect(LG.LoopGenError,
           lambda: LG.emit_tma_loop("tma_loop_v1", allow_unverified=True),
           "tma draft: wrong spec type rejected", code="E_LOOP_PROGRAM")
    expect(LG.LoopGenError, lambda: LG.validate_tma_loop_elf(b"not an elf"),
           "tma draft: non-ELF rejected", code="E_LOOP_TEMPLATE")

    # -- static word-mutation negatives --
    base = LG.build_tma_loop_words()
    eq(len(base), 49, "tma draft: 49-word source")
    eq(base[28], LG.TMA_LOOP_D4C06_WORD, "tma draft: word28 d4c/06")
    eq(base[44], LG.TMA_LOOP_D4C06_WORD, "tma draft: word44 d4c/06")
    eq(LG.validate_tma_loop_words(base)["ok"], True,
       "tma draft: raw 49-word source validates")

    def _mut(idx, word):
        w = list(base)
        w[idx] = word
        return LG.validate_tma_loop_words(w)

    def _has(info, needle):
        return any(needle in x for x in info["issues"])

    m = _mut(28, 0)  # drop first marker
    check(not m["ok"] and _has(m, "d4c/06"), "tma draft: missing d4c/06 caught")
    m = _mut(33, LG.TMA_LOOP_D4C06_WORD)  # extra marker
    check(not m["ok"] and _has(m, "d4c/06"),
          "tma draft: extra d4c/06 caught")
    # build forbidden-op words via the assembler helper
    import xmnpu_asm as _A
    for label, bad in (
        ("f00", _A.word(0xF00, 0x00, 0)),
        ("d54", _A.word(0xD54, 0x02, 0)),
        ("d44/04", _A.word(0xD44, 0x04, 0)),
        ("d02/06", _A.word(0xD02, 0x06, 0)),
    ):
        m = _mut(33, bad)
        check(not m["ok"], "tma draft: forbidden %s caught" % label)
    m = _mut(29, base[29] ^ 0x1000)  # a00 not at idx29 / differs
    check(not m["ok"], "tma draft: mutated a00 caught")
    m = _mut(35, base[35] ^ 0x1)  # mutated a20
    check(not m["ok"], "tma draft: mutated a20 caught")
    m = _mut(15, _A.word(0xD44, 0x02, 0x1F))  # d44 target 46 != 45
    check(not m["ok"] and _has(m, "early exit target"),
          "tma draft: bad d44 target caught")
    m = _mut(41, _A.word(0xD4C, 0x02, 0xFFFF3))  # backedge -13 -> 28
    check(not m["ok"] and _has(m, "backedge target"),
          "tma draft: bad d4c/02 target caught")
    m = _mut(31, base[31] ^ 0x200)  # ALU hook mutation
    check(not m["ok"] and _has(m, "word 31"), "tma draft: ALU hook caught")
    m = _mut(8, (_A.word(0xD02, 0x13, 0x6008)))  # count slot8
    check(not m["ok"] and _has(m, "word 8"),
          "tma draft: count slot8 caught")
    m = _mut(38, base[38] ^ 0x1)  # movi_s_short mutated
    check(not m["ok"], "tma draft: counter setup mutation caught")
    info_pad = LG.validate_tma_loop_words(base + [0xD400000000000000] * 15)
    check(info_pad["ok"], "tma draft: padded 64 words validate")
    bad_pad = base + [0] * 15
    info_bad = LG.validate_tma_loop_words(bad_pad)
    check(not info_bad["ok"] and _has(info_bad, "padding"),
          "tma draft: non-NOP padding caught")
    # forbidden sync in body (e.g., replace a00 with sync)
    m = _mut(33, _A.word(0xD60, 0x01, 0x0))
    check(not m["ok"] and _has(m, "unexpected sync"),
          "tma draft: extra sync in body caught")


# ---------------------------------------------------------------------------
def selfcheck():
    print("== loopgen self-test module ==")
    r = LG.selftest(verbose=False)
    check(r >= 40, "module selftest checks (%d)" % r)


def main(argv=None):
    global ELF_DIR, FULL
    ap = argparse.ArgumentParser()
    ap.add_argument("--emit-elf", metavar="DIR", default=None)
    ap.add_argument("--full", action="store_true",
                    help="also verify 15 frozen model plans (slow ~30s)")
    ap.add_argument("--selftest-only", action="store_true")
    args = ap.parse_args(argv)
    ELF_DIR = args.emit_elf
    FULL = args.full
    test_default_identity()
    test_interpret()
    test_plan_args()
    test_supports_fail_closed()
    test_expand_delegation()
    test_alignment_conflict()
    test_validator_and_mutations()
    test_cli()
    test_kcir_interop()
    test_tma_loop_draft()
    selfcheck()
    if FULL:
        test_frozen_plans()
    if ELF_DIR:
        em = LG.emit_alu_loop()
        os.makedirs(ELF_DIR, exist_ok=True)
        with open(os.path.join(ELF_DIR, em.elf_name), "wb") as f:
            f.write(em.elf_bytes)
        print("wrote %s" % os.path.join(ELF_DIR, em.elf_name))
    print("loopgen tests: %d PASS, %d FAIL" % (PASS[0], len(FAIL)))
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
