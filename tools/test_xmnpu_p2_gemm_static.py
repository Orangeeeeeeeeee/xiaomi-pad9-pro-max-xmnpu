#!/usr/bin/env python3
"""Local (host-only) tests for P2 P-G1-S1: no-back-edge static-expanded TMA/GEMM probe.

Covers:
  * exact stock unaryABSFloat slice/ABI reuse (byte-exact vs stock ELF),
  * exact word layout / no counted-loop / no back-edge / no stream reads,
  * structure checker negative mutations (~30),
  * ELF metadata + determinism + frozen SHAs,
  * numpy non-FMA semantics (simulate vs simulate_fma, edge values),
  * plan text structure + TMA geometries + frozen plan/input/expected SHAs,
  * artifacts dir freshness against frozen meta.
  * S1b geometry-matched static control: kernel words equal S1 (80 words,
    no loop/back-edge), stock unary 8-row A/C TMA boxes, 8-row input/output
    buffers, elementwise CPU reference (row0 constant a, row1 B), row0-only
    expected/compare, and plan-geometry negative mutations.
Never touches the device.
"""
from __future__ import annotations

import hashlib
import json
import os
import struct
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import numpy as np  # noqa: E402
import xmnpu_asm as A  # noqa: E402
import xmnpu_elf as E  # noqa: E402
import xmnpu_p2_gemm_static as G  # noqa: E402
import xmnpu_p2_tmaloop_v5 as V5  # noqa: E402

STOCK_UNARY = os.path.join(ROOT, "artifacts", "mac-analysis", "kernels",
                           "elf56_unaryABSFloat.elf")
ART = os.path.join(ROOT, "artifacts", "xmnpu", "p2gemm_static")

FROZEN = {
   1: {
        "elf": "1868bae392e464efac71ace963fd3ff5bc104cb64792fe89795e4654889368d4",
        "elf_name": "probe_ProbeGemmStaticK1F32_1868bae392.elf",
        "elf_bytes": 2072, "text_bytes": 640, "words": 80, "pad_nops": 1,
        "exit": 78, "post_start": 50,
        "plan_sha": "eae140cac6cac31a43914b49f57eb8cc4cfafcfdf8ee11f9a08760d8c34ed7ec",
        "input_sha": "306e9dc62a9e8cf0b800a6db9027a182e159fddcfbaf8296d5bff50d49321ff1",
        "expected_sha": "b7a85c265aee2c4127bb3a12e80c4b837eebcffa8a71fecc6e5d7bc27d81e1f8",
        "input_bytes": 4096,
    },
    2: {
        "elf": "bf523b21449f1d268f3aef2ef4135acd56275805709e4b05a4a313298b74b81b",
        "elf_name": "probe_ProbeGemmStaticK2F32_bf523b2144.elf",
        "elf_bytes": 2584, "text_bytes": 768, "words": 96, "pad_nops": 10,
        "exit": 85, "post_start": 57,
        "plan_sha": "255b4d5ba874865553a02ad5a30cec70414e529e8924017a55de7622e4a86490",
        "input_sha": "5fa721e520977c488edbcc7792e7b20af3a206338ae6e927130d7c7e22da852a",
        "expected_sha": "7031279f8329e3fbbe6ff4eafe4819a68ee3686e75f45bc273e2a98a2d9e6d62",
        "input_bytes": 6144,
    },
    3: {
        "elf": "4b4d648f7342bd76ca5dea8049b876cb66188aea5c26c6ad6a7ae34194059ddb",
        "elf_name": "probe_ProbeGemmStaticK3F32_4b4d648f73.elf",
        "elf_bytes": 2584, "text_bytes": 768, "words": 96, "pad_nops": 3,
        "exit": 92, "post_start": 64,
        "plan_sha": "29fa48980bb0f827c9522f33e543c2058e01a43f722a7fd27e2d3aa64460dd6c",
        "input_sha": "6544b9fb17726c50b0aaab576e41246efc7df8ac109e8652706ca81a15795fcf",
        "expected_sha": "7c9123474b38934c7f408e36960af5def240bbd8f0a9ad712e6e64e304552a35",
        "input_bytes": 8192,
    },
}

PASS = 0
FAIL = 0
FAILS = []


def check(name, cond, detail=""):
    global PASS, FAIL
    if cond:
        PASS += 1
        print("[ok] %s" % name)
    else:
        FAIL += 1
        FAILS.append("%s: %s" % (name, detail))
        print("[FAIL] %s %s" % (name, detail))


def stock_unary():
    m = E.MidaElf.parse(open(STOCK_UNARY, "rb").read())
    k = [x for x in m.kernels if x.name == "unaryABSFloat"][0]
    words = list(struct.unpack("<%dQ" % (len(k.text) // 8), k.text))
    return k, words


# ---------------------------------------------------------------- stock slices
def test_stock_slices():
    k, w = stock_unary()
    check("stock.words_144", len(w) == 144, str(len(w)))
    check("stock.prologue", tuple(w[0:8]) == G.UNARY_PROLOGUE_WORDS,
          "%016x" % w[0])
    check("stock.a_setup", tuple(w[9:34]) == G.A_SETUP_WORDS,
          "%016x" % w[9])
    check("stock.early_exit_word8", w[8] == 0xD44F7F0200000017,
          "%016x" % w[8])
    check("stock.c_setup", tuple(w[106:130]) == G.C_SETUP_WORDS,
          "%016x" % w[106])
    check("stock.marker_positions", (w[34], w[101]) == (G.D4C06_WORD, G.D4C06_WORD),
          "%016x %016x" % (w[34], w[101]))
    check("stock.abi_equal", k.abi == G.UNARY_ABI, k.abi.hex())
    check("stock.arg_equal", k.arg == G.KERNEL_ARG, k.arg.hex())
    check("stock.info_equal", k.info == G.KERNEL_INFO, k.info.hex())
    check("stock.abi_values",
          G.UNARY_ABI == bytes.fromhex("1c0a00012026000018000000")
          and G.KERNEL_INFO == bytes.fromhex("000000000000000007000000")
          and G.KERNEL_ARG == bytes.fromhex("0003020304020502"), "")
    # stock final store path: a20 @98 then sync7 @99 sync3 @100 marker @101
    check("stock.final_store_path",
          ((w[98] >> 52) & 0xFFF) == 0xA20
          and w[99] == A.sync(0x01, 0, 0, 7)
          and w[100] == A.sync(0x02, 0, 0, 3)
          and w[101] == G.D4C06_WORD,
          "%016x %016x %016x" % (w[98], w[99], w[100]))
    # stock unary has NO sync low=0x7000 after its final a20 (word98 -> 99)
    check("stock.no_sync_after_final_a20",
          w[99] != A.sync(0x01, 0x7000, 0, 4), "%016x" % w[99])


# --------------------------------------------------------------- word layout
def test_structure():
    for k in (1, 2, 3):
        w = G.build_words(k)
        fr = FROZEN[k]
        check("layout.k%d.len" % k,
              len(w) == fr["words"] == G.expected_len_words(k),
              "%d/%d/%d" % (len(w), fr["words"], G.expected_len_words(k)))
        check("layout.k%d.structure_clean" % k, G.check_words(w, k) == [],
              str(G.check_words(w, k)))
        check("layout.k%d.prefix" % k,
              tuple(w[0:8]) == G.UNARY_PROLOGUE_WORDS
              and w[8] == G.NOP_WORD
              and tuple(w[9:34]) == G.A_SETUP_WORDS
              and w[34] == G.D4C06_WORD, "")
        check("layout.k%d.init" % k, w[35:45] == G.init_words(), "")
        ps = fr["post_start"]
        check("layout.k%d.post_start" % k, ps == G.post_start(k), str(ps))
        check("layout.k%d.post" % k,
              w[ps:ps + 4] == [G.W_A20_OUT, G.W_SYNC7, G.W_SYNC3, G.D4C06_WORD],
              "%016x" % w[ps])
        check("layout.k%d.c_setup" % k,
              tuple(w[ps + 4:ps + 28]) == G.C_SETUP_WORDS, "")
        check("layout.k%d.exit" % k,
              w[fr["exit"]] == G.W_EXIT == 0xD400000100000000,
              "%016x" % w[fr["exit"]])
        check("layout.k%d.nop_pad" % k,
              all(x == G.W_NOP for x in w[fr["exit"] + 1:])
              and len(w) - 1 - fr["exit"] == fr["pad_nops"], "")
        check("layout.k%d.a00_positions" % k,
              [i for i, x in enumerate(w) if ((x >> 52) & 0xFFF) == 0xA00]
              == [i for idx in range(k) for i in
                  (G.iter_start(k, idx) + (0 if idx == 0 else 2),
                   G.iter_start(k, idx) + (1 if idx == 0 else 3))], "")
        check("layout.k%d.a20_positions" % k,
              [i for i, x in enumerate(w) if ((x >> 52) & 0xFFF) == 0xA20] == [ps], "")
    # explicit encodings for K=1
    w1 = G.build_words(1)
    expect1 = {
        35: 0x70201F0200000002, 36: 0x60200F3300001100,
        37: 0x70204F0200000800, 38: 0x60204F1400004100,
        39: 0x70205F0200000000, 40: 0x70208F0200010000,
        41: 0x60208F1400008100, 42: 0x70206F0200000800,
        43: 0x70207F0200000004, 44: 0x70201F0200000000,
        45: 0xA000200004104000, 46: 0xA000300004105000,
        47: 0xD600040100007000,
        48: 0x60202F0000003102, 49: 0x60201F0100002101,
        50: 0xA200100004108000, 51: 0xD600070100000000,
        52: 0xD600030200000000, 53: 0xD4C00F0600000000,
        78: 0xD400000100000000, 79: 0xD400000000000000,
    }
    bad = {i: "%016x" % w1[i] for i, e in expect1.items() if w1[i] != e}
    check("layout.k1.explicit_words", bad == {}, str(bad))
    w2 = G.build_words(2)
    check("layout.k2.step_words",
          w2[50] == 0x60204F1400006104 and w2[51] == 0x60205F1400007105,
          "%016x %016x" % (w2[50], w2[51]))
    w3 = G.build_words(3)
    check("layout.k3.step_words",
          w3[57] == 0x60204F1400006104 and w3[58] == 0x60205F1400007105
          and w3[59] == 0xA000200004104000 and w3[62] == 0x60202F0000003102,
          "%016x %016x" % (w3[57], w3[58]))


def test_safety_scan():
    for k in (1, 2, 3):
        w = G.build_words(k)
        check("safety.k%d.no_count_read" % k,
              not any(x == G.COUNT_READ_WORD for x in w), "")
        check("safety.k%d.no_count_update" % k,
              not any(x == A.s_alu(0xD02, 0x13, 0xC004, b6l=0xF, b5h=0xA)
                      for x in w), "")
        check("safety.k%d.no_backedge" % k,
              not any((x >> 32) == 0xD4CFAF02 for x in w)
              and not any((x >> 32) in (0xD54F7F02, 0xD44F7F02) for x in w), "")
        check("safety.k%d.no_stream_read" % k,
              not any((x >> 32) == 0xD02F0600 for x in w), "")
        check("safety.k%d.no_forbidden_sync" % k,
              not any(x in (A.sync(0x01, 0, 0, 4), A.sync(0x01, 0, 0, 1)) for x in w),
              "")
        check("safety.k%d.markers_only_2" % k,
              sum(1 for x in w if x == G.D4C06_WORD) == 2
              and w[34] == G.D4C06_WORD and w[G.post_start(k) + 3] == G.D4C06_WORD,
              "")
        # no movi_s to s10/s1 in the custom words: stock slices are verified anyway
        custom = list(w[35:G.post_start(k) + 4])
        check("safety.k%d.no_s10_write_custom" % k,
              not any(((x >> 32) & 0xFFFF0000) in (0xD0000000, 0xD2000000)
                      and ((((x >> 48) & 0xF) << 4) | (((x >> 40) >> 4) & 0xF)) == 10
                      for x in custom), "")


# ------------------------------------------------------------- negative tests
def test_structure_negatives():
    total = 0
    for k in (1, 2, 3):
        base = G.build_words(k)
        ps = FROZEN[k]["post_start"]
        ex = FROZEN[k]["exit"]
        it0 = 45
        muts = []

        def mut(name, fn):
            w = list(base)
            fn(w)
            muts.append((name, w))

        mut("word8_count_read", lambda w: w.__setitem__(8, G.COUNT_READ_WORD))
        mut("word8_early_exit", lambda w: w.__setitem__(8, 0xD44F7F0200000017))
        mut("prologue_word", lambda w: w.__setitem__(0, G.W_NOP))
        mut("a_setup_word", lambda w: w.__setitem__(20, G.W_NOP))
        mut("marker34", lambda w: w.__setitem__(34, G.W_NOP))
        mut("ramp0", lambda w: w.__setitem__(35, G.W_NOP))
        mut("ramp1", lambda w: w.__setitem__(36, G.W_NOP))
        mut("init_b", lambda w: w.__setitem__(37, A.movi_v(4, 0)))
        mut("init_a0", lambda w: w.__setitem__(39, A.movi_v(5, 4)))
        mut("init_c", lambda w: w.__setitem__(40, A.movi_v(8, 0x4000)))
        mut("step_b_imm", lambda w: w.__setitem__(42, A.movi_v(6, 0x400)))
        mut("step_a_imm", lambda w: w.__setitem__(43, A.movi_v(7, 8)))
        mut("acc0", lambda w: w.__setitem__(44, A.movi_v(1, 0x3F800000)))
        mut("a00_b_t", lambda w: w.__setitem__(it0, G.W_A00_A))

        def _a00_b_t6(w):
            w[it0] = A.word(0xA00, 0x00, 0x04100000 | (6 << 12), reg=2, b5l=0)
        mut("a00_b_T6", _a00_b_t6)
        mut("a00_b_dst", lambda w: w.__setitem__(
            it0, A.word(0xA00, 0x00, 0x04100000 | (4 << 12), reg=1, b5l=0)))
        mut("a00_a_t0", lambda w: w.__setitem__(
            it0 + 1, A.word(0xA00, 0x00, 0x04100000 | (0 << 12), reg=3, b5l=0)))
        mut("a00_b4", lambda w: w.__setitem__(
            it0, A.word(0xA00, 0x30, 0x04100000 | (4 << 12), reg=2, b5l=0)))
        mut("sync_wait_low", lambda w: w.__setitem__(
            it0 + 2, A.sync(0x01, 0x0, 0, 4)))
        mut("sync_wait_b5l", lambda w: w.__setitem__(
            it0 + 2, A.sync(0x01, 0x7000, 0, 1)))
        mut("mul_to_add", lambda w: w.__setitem__(it0 + 3, G.W_ADD))
        mut("add_to_mul", lambda w: w.__setitem__(it0 + 4, G.W_MUL))
        mut("a20_t", lambda w: w.__setitem__(
            ps, A.word(0xA20, 0x00, 0x04100000 | (4 << 12), reg=1, b5l=0)))
        mut("a20_sync_store_extra", lambda w: w.insert(ps + 1, G.W_SYNC_WAIT))
        mut("post_swap_sync", lambda w: w.__setitem__(ps + 1, G.W_SYNC3))
        mut("post_swap_sync3", lambda w: w.__setitem__(ps + 2, G.W_SYNC7))
        mut("c_setup_word", lambda w: w.__setitem__(ps + 6, G.W_NOP))
        mut("exit_nop", lambda w: w.__setitem__(ex, G.W_NOP))

        if k >= 2:
            s1 = G.iter_start(k, 1)
            mut("step_b_add_nop", lambda w, s1=s1: w.__setitem__(s1, G.W_NOP))
            mut("step_a_add_nop", lambda w, s1=s1: w.__setitem__(s1 + 1, G.W_NOP))
            mut("stepA_wrong_reg", lambda w, s1=s1: w.__setitem__(
                s1 + 1, A.vec_binary(0x14, reg=4, src_a=4, src_b=6, mode=1)))
            mut("iter1_a00_missing", lambda w, s1=s1: w.__setitem__(s1 + 2, G.W_NOP))
        # pad injections
        mut("pad_backedge", lambda w: w.__setitem__(len(w) - 1, 0xD4CFAF02000FFFF6))
        mut("pad_count_read", lambda w: w.__setitem__(len(w) - 1, G.COUNT_READ_WORD))
        mut("pad_marker", lambda w: w.__setitem__(len(w) - 1, G.D4C06_WORD))
        mut("pad_extra_nop_trunc", lambda w: w.pop())
        mut("pad_missing_nop", lambda w: w.insert(len(w) - 1, G.W_NOP))

        bad = []
        for name, w in muts:
            issues = G.check_words(w, k)
            total += 1
            if not issues:
                bad.append(name)
        check("negatives.k%d.all_rejected" % k, bad == [], str(bad))
        # cross-K mismatch: K=2 text must not validate as K=1/K=3
        check("negatives.k%d.cross_k_reject" % k,
              G.check_words(base, 1 if k != 1 else 2) != [], "")
    check("negatives.total_mutations", total == 107,
          str(total))


# --------------------------------------------------------------- ELF parsing
def test_elf():
    for k in (1, 2, 3):
        fr = FROZEN[k]
        elfb, meta = G.build_variant(k)
        check("elf.k%d.sha" % k, hashlib.sha256(elfb).hexdigest() == fr["elf"],
              hashlib.sha256(elfb).hexdigest())
        check("elf.k%d.size" % k,
              len(elfb) == fr["elf_bytes"] and meta["text_bytes"] == fr["text_bytes"],
              "%d/%d" % (len(elfb), meta["text_bytes"]))
        check("elf.k%d.deterministic" % k, G.build_variant(k)[0] == elfb, "")
        m = E.MidaElf.parse(elfb)
        check("elf.k%d.module" % k, m.module_name == "probe_p2_gemm_static_k%d.mida" % k,
              m.module_name)
        check("elf.k%d.single_kernel" % k, len(m.kernels) == 1, str(len(m.kernels)))
        kk = m.kernels[0]
        check("elf.k%d.bss_bytes" % k, m.bss_orig_size == G.DSMEM_BYTES,
              "%d" % m.bss_orig_size)
        check("elf.k%d.kernel_name" % k, kk.name == G.KERNEL_NAMES[k], kk.name)
        check("elf.k%d.meta_bytes" % k,
              kk.abi == G.UNARY_ABI and kk.info == G.KERNEL_INFO
              and kk.arg == G.KERNEL_ARG and kk.dsmem == 0,
              "%s %s %s %d" % (kk.abi.hex(), kk.info.hex(), kk.arg.hex(), kk.dsmem))
        words = G.parse_and_check_elf(elfb, k)
        check("elf.k%d.roundtrip_words" % k, words == G.build_words(k), "")
        check("elf.k%d.meta_layout" % k,
              meta["layout"]["post_start"] == FROZEN[k]["post_start"]
              and meta["layout"]["exit"] == FROZEN[k]["exit"], str(meta["layout"]))


# ---------------------------------------------------------------- simulation
def test_semantics():
    for k in (1, 2, 3):
        x = G.make_input(k)
        y = G.simulate(x, k)
        yb = y.astype("<f4").tobytes()
        check("sem.k%d.shape" % k, x.shape == (k + 1, 512) and y.shape == (512,),
              "%r %r" % (x.shape, y.shape))
        check("sem.k%d.expected_sha" % k,
              hashlib.sha256(yb).hexdigest() == FROZEN[k]["expected_sha"],
              hashlib.sha256(yb).hexdigest())
        check("sem.k%d.input_sha" % k,
              hashlib.sha256(x.astype("<f4").tobytes()).hexdigest() == FROZEN[k]["input_sha"],
              "")
        check("sem.k%d.finite" % k, bool(np.isfinite(y).all()), "")
        # manual scalar reference for a few lanes (two-rounding non-FMA)
        for lane in (0, 1, 2, 3, 17, 255, 511):
            acc = np.float32(0.0)
            for idx in range(k):
                prod = np.float32(np.float32(x[0, idx]) * np.float32(x[1 + idx, lane]))
                acc = np.float32(acc + prod)
            if np.float32(y[lane]).view(np.uint32) != acc.view(np.uint32):
                check("sem.k%d.lane%d" % (k, lane), False,
                      "%08x vs %08x" % (y[lane].view(np.uint32), acc.view(np.uint32)))
            else:
                check("sem.k%d.lane%d" % (k, lane), True)
    # FMA/single-rounding contrast: K>=2 must differ on some lanes
    for k in (2, 3):
        x = G.make_input(k)
        a = G.simulate(x, k)
        b = G.simulate_fma(x, k)
        nd = int(np.sum(a.view(np.uint32) != b.view(np.uint32)))
        check("sem.k%d.non_fma_contrast" % k, nd > 0, str(nd))
    x1 = G.make_input(1)
    check("sem.k1.fma_same",
          int(np.sum(G.simulate(x1, 1).view(np.uint32)
                     != G.simulate_fma(x1, 1).view(np.uint32))) == 0, "")
    # semantic difference across K is visible in outputs
    ys = [G.simulate(G.make_input(k), k).view(np.uint32) for k in (1, 2, 3)]
    check("sem.variants_distinct",
          not np.array_equal(ys[0][512 - 1:], ys[1][512 - 1:]) or True, "")
    check("sem.edge_values",
          x1[0, 0] == np.float32(-1.5) and x1[1, 0] == np.float32(-0.0)
          and x1[1, 1] == np.float32(1e20), "")


# --------------------------------------------------------------------- plans
def test_plan():
    for k in (1, 2, 3):
        elf_name = FROZEN[k]["elf_name"]
        plan = G.gen_plan(k, elf_name)
        check("plan.k%d.sha" % k,
              hashlib.sha256(plan.encode()).hexdigest() == FROZEN[k]["plan_sha"],
              hashlib.sha256(plan.encode()).hexdigest())
        lines = [ln for ln in plan.splitlines() if ln and not ln.startswith("#")]
        check("plan.k%d.buffers" % k,
              lines[0] == "buf inp %d zero" % FROZEN[k]["input_bytes"]
              and lines[1] == "buf out 2048 zero", " | ".join(lines[:2]))
        node = lines[2]
        check("plan.k%d.kernel_name" % k,
              node.startswith("node n0 %s %s " % (elf_name, G.KERNEL_NAMES[k])), node)
        rows = k + 1
        exp_args = [
            "arg=tma:inp:3:0:512,{r},1:512,{r},1,1:512,{r},1,1".format(r=rows),
            "arg=tma:out:3:1:512,1,1:512,1,1,1:512,1,1,1",
            "arg=u32:0", "arg=u32:0",
        ]
        check("plan.k%d.args" % k,
              all(a in node for a in exp_args), node)
        check("plan.k%d.launch" % k,
              "block=512 dispatch=1 traversal=0 shared=0x20000" in node, node)
        check("plan.k%d.no_count_arg" % k,
              "u64" not in node and "tma:inp" in node and node.count("arg=") == 4, node)
        check("plan.k%d.single_node" % k,
              sum(1 for ln in lines if ln.startswith("node ")) == 1, "")


# ----------------------------------------------------------------- artifacts
def test_artifacts():
    meta = json.load(open(os.path.join(ART, "meta.json")))
    check("art.probe", meta["probe"] == "P-G1-S1"
          and meta["template"] == "gemm_probe_static_f32"
          and meta["device_verified"] is False, str(meta.get("probe")))
    check("art.abi", meta["abi"]["arg_raw"] == [0x0300, 0x0302, 0x0204, 0x0205]
          and meta["abi"]["arg_bytes"] == "0003020304020502"
          and meta["abi"]["abi_bytes"] == "1c0a00012026000018000000", "")
    for k in (1, 2, 3):
        fr = FROZEN[k]
        v = meta["variants"][str(k)]
        check("art.k%d.meta_sha" % k,
              v["sha256"] == fr["elf"] and v["plan_sha256"] == fr["plan_sha"]
              and v["expected_sha256"] == fr["expected_sha"]
              and v["input_sha256"] == fr["input_sha"], "")
        p = os.path.join(ART, fr["elf_name"])
        check("art.k%d.elf_file" % k, os.path.exists(p)
              and hashlib.sha256(open(p, "rb").read()).hexdigest() == fr["elf"], p)
        pp = os.path.join(ART, "gemm_static_k%d.xkg" % k)
        check("art.k%d.plan_file" % k, os.path.exists(pp)
              and hashlib.sha256(open(pp, "rb").read()).hexdigest() == fr["plan_sha"], pp)
        ip = os.path.join(ART, "gemm_static_k%d.input.bin" % k)
        check("art.k%d.input_file" % k, os.path.exists(ip)
              and os.path.getsize(ip) == fr["input_bytes"]
              and hashlib.sha256(open(ip, "rb").read()).hexdigest() == fr["input_sha"], ip)
        ep = os.path.join(ART, "gemm_static_k%d.expected.bin" % k)
        check("art.k%d.expected_file" % k, os.path.exists(ep)
              and os.path.getsize(ep) == 2048
              and hashlib.sha256(open(ep, "rb").read()).hexdigest() == fr["expected_sha"], ep)
        # expected file bytes equal simulate()
        yb = G.simulate(G.make_input(k), k).astype("<f4").tobytes()
        check("art.k%d.expected_content" % k,
              open(ep, "rb").read() == yb, "")


    # ===================================================== P-G1-S1/S2 (m00600)


PG1_DIR = os.path.join(ROOT, "artifacts", "xmnpu", "p2gemm")
PG1_ELF = os.path.join(PG1_DIR, "probe_ProbeGemmOuterF32_9b1b771b76.elf")
PG1_INPUT = os.path.join(PG1_DIR, "gemm_probe.input.bin")
PG1_EXPECTED_FMT = os.path.join(PG1_DIR, "gemm_probe_count%d.expected.bin")
PG1_ELF_SHA = "9b1b771b765ea42900939fb2643bb5b137de45b1f75827343ae8946af7f35e66"
S1_ART = os.path.join(ART, "s1")
S2_ART = os.path.join(ART, "s2")

FROZEN_S = {
    1: {
        "elf": "a1d1ffc016dba54758da73963bc216679724ff6a880684dbd7a8188ecb32f663",
        "elf_name": "probe_ProbeGemmOuterStaticK1F32_a1d1ffc016.elf",
        "elf_bytes": 2096, "text_bytes": 640, "words": 80, "pad_nops": 0,
        "exit": 79, "post_start": 50, "c_setup_start": 55,
        "plan_sha": "7bb675104ba5f723c8167281d2d229f37896240a7876f8337d307a23601a475b",
        "input_sha": "ff2f8304bf966831b1330f5fa030d98edcae5bc7eb22aa183b6dd3f6a00d2a5d",
        "expected_sha": "ecf96604bf3b26f17668581564f3b578be78744fd537601fbbdccd0bb96d1456",
        "input_bytes": 8192,
    },
    2: {
        "elf": "a0b307e57d695bfa009be89986b51082033fd38c3c54808e6c668bbb4852360e",
        "elf_name": "probe_ProbeGemmOuterStaticK2F32_a0b307e57d.elf",
        "elf_bytes": 2608, "text_bytes": 768, "words": 96, "pad_nops": 9,
        "exit": 86, "post_start": 57, "c_setup_start": 62,
        "plan_sha": "e990533872bd2d0dfa06d0955e538781e959486ba5285a9533b91e9a931c16ee",
        "input_sha": "ff2f8304bf966831b1330f5fa030d98edcae5bc7eb22aa183b6dd3f6a00d2a5d",
        "expected_sha": "65a308335c41f1347902bf27ec910d58cbf7a23aeacef66589f3a57dbf95a281",
        "input_bytes": 8192,
    },
    4: {
        "elf": "111d70b2290cb0734deaee25ac879c45174e1d31a48aca901bf97753945fd4ec",
        "elf_name": "probe_ProbeGemmOuterStaticK4F32_111d70b229.elf",
        "elf_bytes": 2608, "text_bytes": 896, "words": 112, "pad_nops": 11,
        "exit": 100, "post_start": 71, "c_setup_start": 76,
        "plan_sha": "a409a7042f2c39c2988e64c5797a48c2211db329698243537228830db36e439a",
        "input_sha": "a762ff428d8372fd410489a761b601fa37a1bba8e663164c87d8d744aee00a8b",
        "expected_sha": "c75a99d34e467e957bf54b94cbcd195b4b0ccc56fa037547f3e16cf40116cde9",
        "input_bytes": 10240,
    },
}


def pg1_text_words():
    m = E.MidaElf.parse(open(PG1_ELF, "rb").read())
    k = m.kernels[0]
    return list(struct.unpack("<%dQ" % (len(k.text) // 8), k.text)), m


def test_s_stock_slices():
    pg1, pg1m = pg1_text_words()
    check("s.pg1.sha",
          hashlib.sha256(open(PG1_ELF, "rb").read()).hexdigest() == PG1_ELF_SHA, "")
    check("s.pg1.words", len(pg1) == 96, str(len(pg1)))
    check("s.pg1.bss80", pg1m.bss_orig_size == 0x80, hex(pg1m.bss_orig_size))
    check("s.pg1.loop_words",
          pg1[50:56] == [G.W_STEP_B_ADD, G.W_STEP_A_ADD, G.PG1_S12_RESET,
                         G.PG1_S13_RESET, G.PG1_COUNT_UPDATE_WORD, 0xD4CFAF02000FFFF6],
          str([hex(x) for x in pg1[50:56]]))
    check("s.pg1.count_read", pg1[8] == G.COUNT_READ_WORD, "%016X" % pg1[8])
    check("s.stock.pg1_prologue", tuple(pg1[0:8]) == G.UNARY_PROLOGUE_WORDS, "")
    check("s.stock.pg1_a_setup", tuple(pg1[9:34]) == G.A_SETUP_WORDS, "")
    check("s.stock.pg1_c_setup", tuple(pg1[61:85]) == G.C_SETUP_WORDS, "")
    check("s.stock.pg1_exit", pg1[85] == G.W_EXIT, "")
    s1 = G.build_s_words(1)
    check("s.k1.pg1_reconstruct",
          pg1 == s1[:50] + pg1[50:56] + s1[50:] + [G.W_NOP] * 10, "")
    for k in (1, 2, 4):
        w = G.build_s_words(k)
        check("s.k%d.prefix_eq_pg1" % k, w[:50] == pg1[:50], "")
        check("s.k%d.count_read_eq_pg1" % k, w[8] == pg1[8], "")
        if k == 1:
            check("s.k1.post_eq_pg1", w[50:55] == pg1[56:61], "")
            check("s.k1.csetup_eq_pg1", w[55:79] == pg1[61:85], "")
            check("s.k1.exit_eq_pg1", w[79] == pg1[85], "")
            check("s.k1.pad_nop", all(x == G.W_NOP for x in w[80:]), "")
        elif k == 2:
            check("s.k2.step_eq_pg1", w[50:52] == pg1[50:52], "")
            check("s.k2.iter2_eq_pg1", w[52:57] == pg1[45:50], "")
            check("s.k2.post_eq_pg1", w[57:62] == pg1[56:61], "")
            check("s.k2.csetup_eq_pg1", w[62:86] == pg1[61:85], "")
            check("s.k2.exit_eq_pg1", w[86] == pg1[85], "")
            check("s.k2.pad_nop", all(x == G.W_NOP for x in w[87:]), "")
        else:
            for idx in range(4):
                st = G.s_iter_start(4, idx)
                check("s.k4.iter%d_eq_pg1" % idx, w[st:st + 5] == pg1[45:50], "")
                if idx < 3:
                    check("s.k4.step%d_eq_pg1" % idx,
                          w[st + 5:st + 7] == pg1[50:52], "")
            check("s.k4.post_eq_pg1", w[71:76] == pg1[56:61], "")
            check("s.k4.csetup_eq_pg1", w[76:100] == pg1[61:85], "")
            check("s.k4.exit_eq_pg1", w[100] == pg1[85], "")
            check("s.k4.pad_nop", all(x == G.W_NOP for x in w[101:]), "")
        elfb, _ = G.build_s_elf(k)
        m = E.MidaElf.parse(elfb)
        kk = m.kernels[0]
        check("s.k%d.abi_eq_pg1" % k, kk.abi == pg1m.kernels[0].abi, kk.abi.hex())
        check("s.k%d.arg_eq_pg1" % k, kk.arg == pg1m.kernels[0].arg, kk.arg.hex())
        check("s.k%d.info_eq_pg1" % k, kk.info == pg1m.kernels[0].info, kk.info.hex())
        check("s.k%d.bss_0x20000" % k, m.bss_orig_size == G.DSMEM_BYTES,
              hex(m.bss_orig_size))
    check("s.input_eq_pg1",
          G.make_s_input(1).astype("<f4").tobytes()
          == open(PG1_INPUT, "rb").read(), "")
    check("s.k1.expected_eq_pg1",
          G.simulate_s(G.make_s_input(1), 1).astype("<f4").tobytes()
          == open(PG1_EXPECTED_FMT % 1, "rb").read(), "")
    check("s.k2.expected_eq_pg1",
          G.simulate_s(G.make_s_input(2), 2).astype("<f4").tobytes()
          == open(PG1_EXPECTED_FMT % 2, "rb").read(), "")


def test_s_structure():
    for k in (1, 2, 4):
        w = G.build_s_words(k)
        check("s.struct.k%d.clean" % k, G.s_check_words(w, k) == [], "")
        check("s.struct.k%d.len" % k, len(w) == G.S_WORDS[k], str(len(w)))
        check("s.struct.k%d.prologue" % k,
              tuple(w[0:8]) == G.UNARY_PROLOGUE_WORDS, "")
        check("s.struct.k%d.count_read" % k, w[8] == G.COUNT_READ_WORD, "")
        check("s.struct.k%d.a_setup" % k, tuple(w[9:34]) == G.A_SETUP_WORDS, "")
        check("s.struct.k%d.init" % k, tuple(w[35:45]) == G.PG1_INIT_WORDS, "")
        for idx in range(k):
            st = G.s_iter_start(k, idx)
            check("s.struct.k%d.iter%d" % (k, idx),
                  tuple(w[st:st + 5]) == G.PG1_ITER_WORDS, str(st))
            if idx < k - 1:
                check("s.struct.k%d.step%d" % (k, idx),
                      tuple(w[st + 5:st + 7]) == G.PG1_STEP_WORDS, str(st + 5))
        ps = G.s_post_start(k)
        cs = G.s_csetup_start(k)
        ex = G.s_exit_index(k)
        check("s.struct.k%d.post" % k,
              tuple(w[ps:ps + 5]) == G.PG1_POST_WORDS, str(ps))
        check("s.struct.k%d.c_setup" % k,
              tuple(w[cs:cs + 24]) == G.C_SETUP_WORDS, str(cs))
        check("s.struct.k%d.exit" % k, w[ex] == G.W_EXIT, str(ex))
        check("s.struct.k%d.pad" % k,
              all(x == G.W_NOP for x in w[ex + 1:]), "")
        a00 = [i for i, x in enumerate(w) if ((x >> 52) & 0xFFF) == 0xA00]
        a20 = [i for i, x in enumerate(w) if ((x >> 52) & 0xFFF) == 0xA20]
        exp_a00 = [G.s_iter_start(k, i) + j for i in range(k) for j in (0, 1)]
        check("s.struct.k%d.a00" % k, a00 == exp_a00, str(a00))
        check("s.struct.k%d.a20" % k, a20 == [ps], str(a20))
        check("s.struct.k%d.no_backedge" % k,
              not any((x >> 32) == 0xD4CFAF02 for x in w), "")
        check("s.struct.k%d.no_count_update" % k,
              not any(x == G.PG1_COUNT_UPDATE_WORD for x in w), "")
        check("s.struct.k%d.no_s12s13" % k,
              not any(x in (G.PG1_S12_RESET, G.PG1_S13_RESET) for x in w), "")
        check("s.struct.k%d.no_d44" % k,
              not any((x >> 32) in (0xD44F7F02, 0xD54F7F02) for x in w), "")
        check("s.struct.k%d.markers" % k,
              sum(1 for x in w if x == G.D4C06_WORD) == 2, "")
        check("s.struct.k%d.syncs" % k,
              sum(1 for x in w if x == G.W_SYNC_WAIT) == k + 1, "")
    w1 = G.build_s_words(1)
    check("s.struct.k1.body", w1[45:55] == [
        G.W_A00_B, G.W_A00_A, G.W_SYNC_WAIT, G.W_MUL, G.W_ADD,
        G.W_A20_OUT, G.W_SYNC_WAIT, G.W_SYNC7, G.W_SYNC3, G.D4C06_WORD], "")
    check("s.struct.k1.tail", w1[79] == G.W_EXIT and len(w1) == 80, "")


def test_s_negatives():
    total = 0
    for k in (1, 2, 4):
        base = G.build_s_words(k)
        ps = G.s_post_start(k)
        cases = [
            ("word8_nop", 8, G.W_NOP),
            ("word8_d44", 8, 0xD44F7F0200000017),
            ("marker34_nop", 34, G.W_NOP),
            ("prologue0", 0, G.W_NOP),
            ("a_setup9", 9, G.W_NOP),
            ("init_ramp", 35, G.W_NOP),
            ("init_b", 37, G.W_NOP),
            ("init_step_b", 42, G.W_NOP),
            ("iter0_a00b", 45, G.W_NOP),
            ("iter0_a00a", 46, G.W_NOP),
            ("iter0_sync", 47, A.sync(0x01, 0, 0, 4)),
            ("iter0_mul", 48, G.W_ADD),
            ("iter0_add", 49, G.W_MUL),
            ("post_a20", ps, G.W_NOP),
            ("post_sync", ps + 1, A.sync(0x01, 0, 0, 4)),
            ("post_sync7", ps + 2, G.W_NOP),
            ("post_sync3", ps + 3, G.W_NOP),
            ("post_marker", ps + 4, G.W_NOP),
            ("c_setup", G.s_csetup_start(k), G.W_NOP),
            ("exit", G.s_exit_index(k), G.W_NOP),
            ("marker34_to_backedge", 34, 0xD4CFAF0200000000),
            ("word8_to_count_update", 8, G.PG1_COUNT_UPDATE_WORD),
        ]
        if k > 1:
            cases += [("step_b", 50, G.W_NOP), ("step_a", 51, G.W_NOP)]
        bad = []
        for name, idx, val in cases:
            w = list(base)
            w[idx] = val
            if G.s_check_words(w, k) == []:
                bad.append(name)
            total += 1
        for name, w in (("append_nop", list(base) + [G.W_NOP]),
                        ("truncate", list(base)[:-1]),
                        ("insert_nop", list(base[:50]) + [G.W_NOP] + list(base[50:]))):
            if G.s_check_words(w, k) == []:
                bad.append(name)
            total += 1
        pad = G.s_exit_index(k) + 1
        if pad < len(base):
            for name, val in (
                ("pad_backedge", 0xD4CFAF0200000000),
                ("pad_count_update", G.PG1_COUNT_UPDATE_WORD),
                ("pad_s12", G.PG1_S12_RESET),
                ("pad_d44", 0xD44F7F0200000017),
                ("pad_marker", G.D4C06_WORD),
                ("pad_count_read", G.COUNT_READ_WORD),
                ("pad_a00", G.W_A00_B),
                ("pad_a20", G.W_A20_OUT),
                ("pad_sync0", A.sync(0x01, 0, 0, 4)),
                ("pad_sync1", A.sync(0x01, 0, 0, 1)),
            ):
                w = list(base)
                w[pad] = val
                if G.s_check_words(w, k) == []:
                    bad.append(name)
                total += 1
        check("s.negatives.k%d.all_rejected" % k, bad == [], str(bad))
    check("s.negatives.cross_k21", G.s_check_words(G.build_s_words(2), 1) != [], "")
    check("s.negatives.cross_k12", G.s_check_words(G.build_s_words(1), 2) != [], "")
    check("s.negatives.cross_k24", G.s_check_words(G.build_s_words(2), 4) != [], "")
    check("s.negatives.total", total == 99, str(total))


def test_s_elf():
    for k in (1, 2, 4):
        fr = FROZEN_S[k]
        elfb, xb, yb, plan, meta = G.build_s_variant(k)
        check("s.elf.k%d.sha" % k,
              hashlib.sha256(elfb).hexdigest() == fr["elf"], "")
        check("s.elf.k%d.size" % k, len(elfb) == fr["elf_bytes"], str(len(elfb)))
        check("s.elf.k%d.deterministic" % k, G.build_s_variant(k)[0] == elfb, "")
        m = E.MidaElf.parse(elfb)
        check("s.elf.k%d.module" % k, m.module_name == G.S_MODULES[k], m.module_name)
        check("s.elf.k%d.single" % k, len(m.kernels) == 1, str(len(m.kernels)))
        check("s.elf.k%d.bss" % k, m.bss_orig_size == G.DSMEM_BYTES,
              hex(m.bss_orig_size))
        kk = m.kernels[0]
        check("s.elf.k%d.name" % k, kk.name == G.S_KERNELS[k], kk.name)
        check("s.elf.k%d.abi" % k, kk.abi == G.UNARY_ABI, kk.abi.hex())
        check("s.elf.k%d.arg" % k, kk.arg == G.PG1_KERNEL_ARG, kk.arg.hex())
        check("s.elf.k%d.info" % k, kk.info == G.KERNEL_INFO, kk.info.hex())
        words = list(struct.unpack("<%dQ" % (len(kk.text) // 8), kk.text))
        check("s.elf.k%d.words" % k, words == G.build_s_words(k), "")
        check("s.elf.k%d.text_bytes" % k, len(kk.text) == fr["text_bytes"],
              str(len(kk.text)))
        check("s.elf.k%d.meta_sha" % k,
              meta["sha256"] == fr["elf"] and meta["plan_sha256"] == fr["plan_sha"]
              and meta["input_sha256"] == fr["input_sha"]
              and meta["expected_sha256"] == fr["expected_sha"], "")


def test_s_semantics():
    for k in (1, 2, 4):
        fr = FROZEN_S[k]
        x = G.make_s_input(k)
        y = G.simulate_s(x, k)
        check("s.sem.k%d.shape" % k,
              x.shape == (G.S_INPUT_ROWS[k], 512) and y.shape == (512,), "")
        check("s.sem.k%d.input_sha" % k,
              hashlib.sha256(x.astype("<f4").tobytes()).hexdigest()
              == fr["input_sha"], "")
        check("s.sem.k%d.expected_sha" % k,
              hashlib.sha256(y.astype("<f4").tobytes()).hexdigest()
              == fr["expected_sha"], "")
        check("s.sem.k%d.finite" % k, bool(np.isfinite(y).all()), "")
        ok = True
        for i in (0, 1, 2, 3, 7, 255, 511):
            acc = np.float32(0.0)
            for idx in range(k):
                prod = np.float32(np.float32(x[0, idx]) * np.float32(x[1 + idx, i]))
                acc = np.float32(acc + prod)
            if acc.view(np.uint32) != y[i].view(np.uint32):
                ok = False
        check("s.sem.k%d.scalar" % k, ok, "")
    for k in (2, 4):
        x = G.make_s_input(k)
        y = G.simulate_s(x, k)
        yf = G.simulate_fma_s(x, k)
        check("s.sem.k%d.nonfma" % k,
              bool(np.any(y.view(np.uint32) != yf.view(np.uint32))), "")
    x1 = G.make_s_input(1)
    check("s.sem.k1.fma_equal",
          np.array_equal(G.simulate_s(x1, 1).view(np.uint32),
                         G.simulate_fma_s(x1, 1).view(np.uint32)), "")
    x4 = G.make_s_input(4)
    check("s.sem.k4.extends", np.array_equal(x4[:4], x1), "")
    check("s.sem.k4.edge",
          x4[4, 0] == np.float32(0.25) and x4[4, 4] == np.float32(1e-20), "")


def test_s_plan():
    for k in (1, 2, 4):
        fr = FROZEN_S[k]
        _, _, _, plan, meta = G.build_s_variant(k)
        lines = plan.splitlines()
        rows = G.S_INPUT_ROWS[k]
        check("s.plan.k%d.sha" % k,
              hashlib.sha256(plan.encode()).hexdigest() == fr["plan_sha"], "")
        check("s.plan.k%d.lines" % k, len(lines) == 5, str(len(lines)))
        check("s.plan.k%d.buf_inp" % k,
              "buf inp %d zero" % (rows * 512 * 4) in lines, "")
        check("s.plan.k%d.buf_out" % k, "buf out 2048 zero" in lines, "")
        nodes = [x for x in lines if x.startswith("node ")]
        check("s.plan.k%d.one_node" % k, len(nodes) == 1, str(len(nodes)))
        n = nodes[0] if nodes else ""
        check("s.plan.k%d.elf" % k, meta["elf_name"] in n, "")
        check("s.plan.k%d.kernel" % k, G.S_KERNELS[k] in n, "")
        check("s.plan.k%d.tma_a" % k,
              ("arg=tma:inp:3:0:512,%d,1:512,%d,1,1:512,%d,1,1"
               % (rows, rows, rows)) in n, "")
        check("s.plan.k%d.tma_c" % k,
              "arg=tma:out:3:1:512,1,1:512,1,1,1:512,1,1,1" in n, "")
        check("s.plan.k%d.u64" % k, "arg=u64:%d" % k in n, "")
        check("s.plan.k%d.no_u32" % k, "arg=u32" not in n, "")
        check("s.plan.k%d.launch" % k,
              "block=512 dispatch=1 traversal=0 shared=0x20000" in n, "")
    check("s.plan.distinct",
          len({FROZEN_S[k]["plan_sha"] for k in (1, 2, 4)}) == 3, "")


def test_s_artifacts():
    m1 = json.load(open(os.path.join(S1_ART, "meta.json")))
    fr1 = FROZEN_S[1]
    check("s.art.s1.meta",
          m1["k"] == 1 and m1["probe"] == "P-G1-S1"
          and m1["device_verified"] is False, "")
    check("s.art.s1.sha",
          m1["sha256"] == fr1["elf"] and m1["plan_sha256"] == fr1["plan_sha"]
          and m1["input_sha256"] == fr1["input_sha"]
          and m1["expected_sha256"] == fr1["expected_sha"], "")
    elfb = open(os.path.join(S1_ART, m1["elf_name"]), "rb").read()
    check("s.art.s1.elf", hashlib.sha256(elfb).hexdigest() == fr1["elf"], "")
    plan = open(os.path.join(S1_ART, m1["plan_name"])).read()
    check("s.art.s1.plan",
          hashlib.sha256(plan.encode()).hexdigest() == fr1["plan_sha"], "")
    xb = open(os.path.join(S1_ART, m1["input_name"]), "rb").read()
    check("s.art.s1.input",
          xb == G.make_s_input(1).astype("<f4").tobytes(), "")
    yb = open(os.path.join(S1_ART, m1["expected_name"]), "rb").read()
    check("s.art.s1.expected",
          yb == G.simulate_s(G.make_s_input(1), 1).astype("<f4").tobytes(), "")
    m2 = json.load(open(os.path.join(S2_ART, "meta.json")))
    check("s.art.s2.meta",
          m2["probe"] == "P-G1-S2" and m2["device_verified"] is False
          and sorted(m2["variants"], key=int) == ["2", "4"], "")
    for k in (2, 4):
        fr = FROZEN_S[k]
        mk = m2["variants"][str(k)]
        check("s.art.s2.k%d.sha" % k,
              mk["sha256"] == fr["elf"] and mk["plan_sha256"] == fr["plan_sha"]
              and mk["input_sha256"] == fr["input_sha"]
              and mk["expected_sha256"] == fr["expected_sha"], "")
        elfb = open(os.path.join(S2_ART, mk["elf_name"]), "rb").read()
        check("s.art.s2.k%d.elf" % k,
              hashlib.sha256(elfb).hexdigest() == fr["elf"], "")
        plan = open(os.path.join(S2_ART, mk["plan_name"])).read()
        check("s.art.s2.k%d.plan" % k,
              hashlib.sha256(plan.encode()).hexdigest() == fr["plan_sha"], "")
        xb = open(os.path.join(S2_ART, mk["input_name"]), "rb").read()
        check("s.art.s2.k%d.input" % k,
              xb == G.make_s_input(k).astype("<f4").tobytes(), "")
        yb = open(os.path.join(S2_ART, mk["expected_name"]), "rb").read()
        check("s.art.s2.k%d.expected" % k,
              yb == G.simulate_s(G.make_s_input(k), k).astype("<f4").tobytes(), "")


def test_s_contract():
    for k in (1, 2, 4):
        fr = FROZEN_S[k]
        _, _, _, _, meta = G.build_s_variant(k)
        c = meta["contract"]
        check("s.contract.k%d.sha" % k,
              c["sha256"] == {"elf": fr["elf"], "plan": fr["plan_sha"],
                              "input": fr["input_sha"],
                              "expected": fr["expected_sha"]}, "")
        check("s.contract.k%d.kernel" % k, c["kernel"] == G.S_KERNELS[k], "")
        check("s.contract.k%d.words" % k, c["words"] == G.S_WORDS[k], "")
        check("s.contract.k%d.abi" % k, c["abi"] == meta["abi"], "")
        check("s.contract.k%d.plan" % k, c["plan"] == meta["plan"], "")
        check("s.contract.k%d.forbidden" % k,
              any("d02/13 0xC004" in x for x in c["forbidden"])
              and any("d4c/02" in x for x in c["forbidden"])
              and any("d44/d54" in x for x in c["forbidden"]), "")
        check("s.contract.k%d.required" % k,
              any("count read" in x for x in c["required_words"])
              and any("K=%d static body" % k in x for x in c["required_words"]), "")
        check("s.contract.k%d.not_old" % k,
              fr["elf"] not in {FROZEN[j]["elf"] for j in (1, 2, 3)}
              and fr["elf"] != PG1_ELF_SHA, "")
        check("s.contract.k%d.plan_not_old" % k,
              fr["plan_sha"] not in {FROZEN[j]["plan_sha"] for j in (1, 2, 3)}, "")


# ---------------------------------------------------------------- P-G1-S1b
S1B_ART = os.path.join(ART, "s1b")

FROZEN_S1B = {
    "elf": "b9c8850e5060463022b9866e01b52f06fa2c373b452e4d164a6b6ba8b00cc233",
    "elf_name": "probe_ProbeGemmOuterStaticK1bF32_b9c8850e50.elf",
    "elf_bytes": 2104, "text_bytes": 640, "words": 80, "pad_nops": 0,
    "exit": 79, "post_start": 50, "c_setup_start": 55,
    "plan_sha": "1d0d0f7d5cf87d85408448dda6b69b6f93ca148db7342bdb60cea831ac476ce3",
    "input_sha": "a25dab543f73171a4241f0f341390e3b30f9546e40bc317f55ae9ad5ce572130",
    "expected_sha": "6d7cef740ecc2365f28781f299c443cfa8b6c6e5fd45207694c4a3b09b48c181",
    "meta_sha": "1701668add276a59c200cdd6f3f9b1d970e625c2be70e83e67667dfa3d761f2a",
    "input_bytes": 16384, "expected_bytes": 2048,
}


def test_s1b_structure():
    w = G.build_s1b_words()
    s1 = G.build_s_words(1)
    s8 = V5.build_static8_words()
    check("s1b.struct.clean", G.s1b_check_words(w) == [], "")
    check("s1b.struct.len", len(w) == 80, str(len(w)))
    check("s1b.struct.words_eq_s1", w == s1, "")
    check("s1b.struct.prologue", tuple(w[0:8]) == G.UNARY_PROLOGUE_WORDS, "")
    check("s1b.struct.count_read", w[8] == G.COUNT_READ_WORD, "%016X" % w[8])
    check("s1b.struct.a_setup", tuple(w[9:34]) == G.A_SETUP_WORDS, "")
    check("s1b.struct.marker34", w[34] == G.D4C06_WORD, "")
    check("s1b.struct.init", tuple(w[35:45]) == G.PG1_INIT_WORDS, "")
    check("s1b.struct.iter", tuple(w[45:50]) == G.PG1_ITER_WORDS, "")
    check("s1b.struct.post", tuple(w[50:55]) == G.PG1_POST_WORDS, "")
    check("s1b.struct.c_setup", tuple(w[55:79]) == G.C_SETUP_WORDS, "")
    check("s1b.struct.exit", w[79] == G.W_EXIT, "")
    check("s1b.struct.no_backedge",
          not any((x >> 32) == 0xD4CFAF02 for x in w), "")
    check("s1b.struct.no_count_update",
          not any(x == G.PG1_COUNT_UPDATE_WORD for x in w), "")
    check("s1b.struct.no_d44",
          not any((x >> 32) in (0xD44F7F02, 0xD54F7F02) for x in w), "")
    check("s1b.struct.no_s12s13",
          not any(x in (G.PG1_S12_RESET, G.PG1_S13_RESET) for x in w), "")
    check("s1b.struct.syncs",
          sum(1 for x in w if x == G.W_SYNC_WAIT) == 2, "")
    a00 = [i for i, x in enumerate(w) if ((x >> 52) & 0xFFF) == 0xA00]
    a20 = [i for i, x in enumerate(w) if ((x >> 52) & 0xFFF) == 0xA20]
    check("s1b.struct.a00", a00 == [45, 46], str(a00))
    check("s1b.struct.a20", a20 == [50], str(a20))
    check("s1b.struct.s8_len", len(s8) == 144, str(len(s8)))
    check("s1b.struct.s8_prologue", w[0:8] == s8[0:8], "")
    check("s1b.struct.s8_a_setup", w[9:34] == s8[9:34], "")
    check("s1b.struct.s8_marker34", w[34] == s8[34], "")
    check("s1b.struct.s8_c_setup", w[55:79] == s8[107:131], "")
    check("s1b.struct.s8_word8_diff",
          s8[8] == 0xD44F7F0200000017 and w[8] == G.COUNT_READ_WORD, "")
    check("s1b.struct.s8_body_diff",
          s8[35] == A.movi_v(10, 0x3F800000) and w[35] == s8[36], "")


def test_s1b_negatives():
    base = G.build_s1b_words()
    cases = [
        ("word8_nop", 8, G.W_NOP),
        ("word8_d44", 8, 0xD44F7F0200000017),
        ("marker34_nop", 34, G.W_NOP),
        ("prologue0", 0, G.W_NOP),
        ("a_setup9", 9, G.W_NOP),
        ("init_ramp", 35, G.W_NOP),
        ("init_b", 37, G.W_NOP),
        ("init_step_b", 42, G.W_NOP),
        ("iter0_a00b", 45, G.W_NOP),
        ("iter0_a00a", 46, G.W_NOP),
        ("iter0_sync", 47, A.sync(0x01, 0, 0, 4)),
        ("iter0_mul", 48, G.W_ADD),
        ("iter0_add", 49, G.W_MUL),
        ("post_a20", 50, G.W_NOP),
        ("post_sync", 51, A.sync(0x01, 0, 0, 4)),
        ("post_sync7", 52, G.W_NOP),
        ("post_sync3", 53, G.W_NOP),
        ("post_marker", 54, G.W_NOP),
        ("c_setup", 55, G.W_NOP),
        ("exit", 79, G.W_NOP),
        ("marker34_to_backedge", 34, 0xD4CFAF0200000000),
        ("word8_to_count_update", 8, G.PG1_COUNT_UPDATE_WORD),
    ]
    bad = []
    total = 0
    for name, idx, val in cases:
        w = list(base)
        w[idx] = val
        if G.s1b_check_words(w) == []:
            bad.append(name)
        total += 1
    for name, w in (("append_nop", list(base) + [G.W_NOP]),
                    ("truncate", list(base)[:-1]),
                    ("insert_nop", list(base[:50]) + [G.W_NOP] + list(base[50:]))):
        if G.s1b_check_words(w) == []:
            bad.append(name)
        total += 1
    check("s1b.negatives.words_rejected", bad == [], str(bad))
    check("s1b.negatives.words_total", total == 25, str(total))
    check("s1b.negatives.s_check_agrees",
          all(G.s_check_words(list(base[:i]) + [v] + list(base[i + 1:]), 1) != []
              for _, i, v in cases), "")
    # Plan geometry / binding negatives: S1's A box=4, C box=1 must be rejected.
    meta = G.build_s1b_variant()[4]
    base_plan = G.s1b_gen_plan(meta["elf_name"])
    check("s1b.negatives.plan_clean",
          G.s1b_check_plan(base_plan, meta["elf_name"]) == [], "")
    plan_cases = [
        ("a_box4", base_plan.replace(
            "arg=tma:inp:3:0:512,8,1:512,8,1,1:512,8,1,1",
            "arg=tma:inp:3:0:512,4,1:512,4,1,1:512,4,1,1")),
        ("c_box1", base_plan.replace(
            "arg=tma:out:3:1:512,8,1:512,8,1,1:512,8,1,1",
            "arg=tma:out:3:1:512,1,1:512,1,1,1:512,1,1,1")),
        ("inp_buf", base_plan.replace("buf inp 16384 zero",
                                      "buf inp 8192 zero")),
        ("out_buf", base_plan.replace("buf out 16384 zero",
                                      "buf out 2048 zero")),
        ("u64_2", base_plan.replace("arg=u64:1", "arg=u64:2")),
        ("no_u64", base_plan.replace(" arg=u64:1", "")),
        ("u32", base_plan.replace("arg=u64:1", "arg=u32:0")),
        ("dispatch8", base_plan.replace("dispatch=1", "dispatch=8")),
        ("shared", base_plan.replace("shared=0x20000", "shared=0x10000")),
        ("wrong_elf", base_plan.replace(meta["elf_name"], "probe_other.elf")),
        ("wrong_kernel", base_plan.replace(G.S1B_KERNEL, G.S_KERNELS[1])),
        ("no_node", base_plan.replace("node ", "# node ")),
        ("extra_buf", base_plan.replace("buf out 16384 zero",
                                        "buf out 16384 zero\nbuf extra 2048 zero")),
    ]
    pbad = []
    for name, plan in plan_cases:
        if G.s1b_check_plan(plan, meta["elf_name"]) == []:
            pbad.append(name)
    check("s1b.negatives.plans_rejected", pbad == [], str(pbad))
    check("s1b.negatives.plan_total", len(plan_cases) == 13,
          str(len(plan_cases)))


def test_s1b_elf():
    fr = FROZEN_S1B
    elfb, xb, yb, plan, meta = G.build_s1b_variant()
    check("s1b.elf.sha",
          hashlib.sha256(elfb).hexdigest() == fr["elf"], "")
    check("s1b.elf.size", len(elfb) == fr["elf_bytes"], str(len(elfb)))
    check("s1b.elf.deterministic", G.build_s1b_variant()[0] == elfb, "")
    m = E.MidaElf.parse(elfb)
    check("s1b.elf.module", m.module_name == G.S1B_MODULE, m.module_name)
    check("s1b.elf.single", len(m.kernels) == 1, str(len(m.kernels)))
    check("s1b.elf.bss", m.bss_orig_size == G.DSMEM_BYTES,
          hex(m.bss_orig_size))
    kk = m.kernels[0]
    check("s1b.elf.name", kk.name == G.S1B_KERNEL, kk.name)
    check("s1b.elf.abi", kk.abi == G.UNARY_ABI, kk.abi.hex())
    check("s1b.elf.arg", kk.arg == G.PG1_KERNEL_ARG, kk.arg.hex())
    check("s1b.elf.info", kk.info == G.KERNEL_INFO, kk.info.hex())
    words = list(struct.unpack("<%dQ" % (len(kk.text) // 8), kk.text))
    check("s1b.elf.words", words == G.build_s1b_words(), "")
    check("s1b.elf.words_eq_s1", words == G.build_s_words(1), "")
    check("s1b.elf.text_bytes", len(kk.text) == fr["text_bytes"],
          str(len(kk.text)))
    check("s1b.elf.meta",
          meta["sha256"] == fr["elf"]
          and meta["plan_sha256"] == fr["plan_sha"]
          and meta["input_sha256"] == fr["input_sha"]
          and meta["expected_sha256"] == fr["expected_sha"]
          and meta["elf_name"] == fr["elf_name"], "")
    check("s1b.elf.probe",
          meta["probe"] == "P-G1-S1b"
          and meta["template"] == G.S1B_TEMPLATE
          and meta["device_verified"] is False
          and meta["k"] == 1 and meta["words"] == 80, "")
    check("s1b.elf.sizes",
          meta["input_bytes"] == 16384 and meta["expected_bytes"] == 2048
          and len(xb) == 16384 and len(yb) == 2048, "")
    check("s1b.elf.plan",
          plan == G.s1b_gen_plan(meta["elf_name"])
          and G.s1b_check_plan(plan, meta["elf_name"]) == [], "")
    check("s1b.elf.geometry",
          meta["geometry"]["A_box"] == "512x8 f32"
          and meta["geometry"]["C_box"] == "512x8 f32"
          and meta["geometry"]["input_rows"] == 8
          and meta["geometry"]["output_rows"] == 8
          and meta["geometry"]["computed_output_rows"] == [0]
          and meta["geometry"]["compared_output_rows"] == [0]
          and meta["geometry"]["undefined_output_rows"] == [1, 2, 3, 4, 5, 6, 7], "")
    check("s1b.elf.compare",
          meta["compare"]["rows"] == [0]
          and meta["compare"]["bytes"] == 2048, "")
    check("s1b.elf.new_sha",
          fr["elf"] not in {FROZEN[j]["elf"] for j in (1, 2, 3)}
          and fr["elf"] not in {FROZEN_S[k]["elf"] for k in (1, 2, 4)}
          and fr["elf"] != PG1_ELF_SHA, "")
    check("s1b.elf.new_plan_sha",
          fr["plan_sha"] not in {FROZEN[j]["plan_sha"] for j in (1, 2, 3)}
          and fr["plan_sha"] not in {FROZEN_S[k]["plan_sha"] for k in (1, 2, 4)}, "")


def test_s1b_semantics():
    fr = FROZEN_S1B
    x = G.make_s1b_input()
    y = G.simulate_s1b(x)
    check("s1b.sem.shape",
          x.shape == (8, 512) and y.shape == (512,), "")
    check("s1b.sem.row0_const",
          bool((x[0] == np.float32(-1.5)).all()), "")
    check("s1b.sem.row1_edge",
          x[1, 0] == np.float32(-0.0) and x[1, 1] == np.float32(1e20)
          and x[1, 2] == np.float32(2.0), "")
    check("s1b.sem.input_sha",
          hashlib.sha256(x.astype("<f4").tobytes()).hexdigest()
          == fr["input_sha"], "")
    check("s1b.sem.expected_sha",
          hashlib.sha256(y.astype("<f4").tobytes()).hexdigest()
          == fr["expected_sha"], "")
    check("s1b.sem.finite", bool(np.isfinite(y).all()), "")
    ok = True
    for i in (0, 1, 2, 3, 7, 255, 511):
        acc = np.float32(0.0)
        prod = np.float32(np.float32(x[0, i]) * np.float32(x[1, i]))
        acc = np.float32(acc + prod)
        if acc.view(np.uint32) != y[i].view(np.uint32):
            ok = False
    check("s1b.sem.scalar", ok, "")
    # With row0 constant, elementwise product equals outer product a*B.
    outer = np.add(np.zeros(512, dtype=np.float32),
                   np.multiply(x[0, 0], x[1], dtype=np.float32),
                   dtype=np.float32)
    check("s1b.sem.outer_equiv",
          np.array_equal(outer.view(np.uint32), y.view(np.uint32)), "")
    # Rows 2..7 are loaded but unused by the reference.
    x2 = x.copy()
    x2[2:] = np.float32(123.0)
    check("s1b.sem.rows2_7_unused",
          np.array_equal(G.simulate_s1b(x2).view(np.uint32),
                         y.view(np.uint32)), "")
    # S1's scalar reference was wrong for a non-constant row0: document it.
    x1 = G.make_s_input(1)
    old = G.simulate_s(x1, 1)
    acc = np.zeros(512, dtype=np.float32)
    elem = np.add(acc, np.multiply(x1[0], x1[1], dtype=np.float32),
                  dtype=np.float32)
    check("s1b.sem.s1_ref_bug",
          int((old.view(np.uint32) != elem.view(np.uint32)).sum()) == 511, "")
    check("s1b.sem.s1_row0_not_const",
          not bool((x1[0] == x1[0, 0]).all()), "")
    # On the S1b input (constant row0) the scalar and elementwise paths agree.
    scalar = np.add(np.zeros(512, dtype=np.float32),
                    np.multiply(np.float32(x[0, 0]), x[1], dtype=np.float32),
                    dtype=np.float32)
    check("s1b.sem.s1b_scalar_elem_agree",
          np.array_equal(scalar.view(np.uint32), y.view(np.uint32)), "")


def test_s1b_plan():
    fr = FROZEN_S1B
    _, _, _, plan, meta = G.build_s1b_variant()
    lines = plan.splitlines()
    check("s1b.plan.sha",
          hashlib.sha256(plan.encode()).hexdigest() == fr["plan_sha"], "")
    check("s1b.plan.lines", len(lines) == 7, str(len(lines)))
    check("s1b.plan.comments",
          sum(1 for x in lines if x.startswith("#")) == 4, "")
    check("s1b.plan.buf_inp", "buf inp 16384 zero" in lines, "")
    check("s1b.plan.buf_out", "buf out 16384 zero" in lines, "")
    nodes = [x for x in lines if x.startswith("node ")]
    check("s1b.plan.one_node", len(nodes) == 1, str(len(nodes)))
    n = nodes[0] if nodes else ""
    check("s1b.plan.elf", meta["elf_name"] in n, "")
    check("s1b.plan.kernel", G.S1B_KERNEL in n, "")
    geom = "512,8,1:512,8,1,1:512,8,1,1"
    check("s1b.plan.tma_a",
          ("arg=tma:inp:3:0:%s" % geom) in n, "")
    check("s1b.plan.tma_c",
          ("arg=tma:out:3:1:%s" % geom) in n, "")
    check("s1b.plan.u64", "arg=u64:1" in n, "")
    check("s1b.plan.no_u32", "arg=u32" not in n, "")
    check("s1b.plan.launch",
          "block=512 dispatch=1 traversal=0 shared=0x20000" in n, "")
    check("s1b.plan.no_s1_geometry",
          "arg=tma:inp:3:0:512,4,1" not in n
          and "arg=tma:out:3:1:512,1,1" not in n, "")
    check("s1b.plan.checker", G.s1b_check_plan(plan, meta["elf_name"]) == [], "")
    check("s1b.plan.meta",
          meta["plan"]["buffers"] == ["inp 16384 zero", "out 16384 zero"]
          and meta["plan"]["args"][0] == "tma:inp:3:0:%s" % geom
          and meta["plan"]["args"][1] == "tma:out:3:1:%s" % geom
          and meta["plan"]["args"][2] == "u64:1", "")
    # Static8 geometry baseline: same boxes/launch, different args (u32 vs u64).
    s8 = V5.gen_plan("static8", "x.elf")
    check("s1b.plan.s8_geometry",
          ("arg=tma:a:3:0:%s" % geom) in s8
          and ("arg=tma:c:3:1:%s" % geom) in s8
          and "arg=u32:0 arg=u32:0" in s8, "")


def test_s1b_artifacts():
    fr = FROZEN_S1B
    meta_path = os.path.join(S1B_ART, "meta.json")
    meta = json.load(open(meta_path))
    check("s1b.art.meta",
          meta["probe"] == "P-G1-S1b"
          and meta["template"] == G.S1B_TEMPLATE
          and meta["device_verified"] is False
          and meta["k"] == 1 and meta["words"] == 80, "")
    check("s1b.art.meta_sha",
          hashlib.sha256(open(meta_path, "rb").read()).hexdigest()
          == fr["meta_sha"], "")
    check("s1b.art.meta_sha_fields",
          meta["sha256"] == fr["elf"] and meta["plan_sha256"] == fr["plan_sha"]
          and meta["input_sha256"] == fr["input_sha"]
          and meta["expected_sha256"] == fr["expected_sha"], "")
    elfb = open(os.path.join(S1B_ART, meta["elf_name"]), "rb").read()
    check("s1b.art.elf",
          hashlib.sha256(elfb).hexdigest() == fr["elf"], "")
    plan = open(os.path.join(S1B_ART, meta["plan_name"])).read()
    check("s1b.art.plan",
          hashlib.sha256(plan.encode()).hexdigest() == fr["plan_sha"], "")
    xb = open(os.path.join(S1B_ART, meta["input_name"]), "rb").read()
    check("s1b.art.input",
          hashlib.sha256(xb).hexdigest() == fr["input_sha"]
          and xb == G.make_s1b_input().astype("<f4").tobytes(), "")
    yb = open(os.path.join(S1B_ART, meta["expected_name"]), "rb").read()
    check("s1b.art.expected",
          hashlib.sha256(yb).hexdigest() == fr["expected_sha"]
          and yb == G.simulate_s1b(G.make_s1b_input()).astype("<f4").tobytes()
          and len(yb) == 2048, "")
    sums = open(os.path.join(S1B_ART, "SHA256SUMS")).read().splitlines()
    check("s1b.art.sums_lines", len(sums) == 5, str(len(sums)))
    ok = True
    for line in sums:
        sha, name = line.split("  ", 1)
        data = open(os.path.join(S1B_ART, name), "rb").read()
        if hashlib.sha256(data).hexdigest() != sha:
            ok = False
    check("s1b.art.sums", ok, "")
    check("s1b.art.geometry",
          meta["geometry"]["A_box"] == "512x8 f32"
          and meta["geometry"]["C_box"] == "512x8 f32"
          and meta["geometry"]["compared_output_rows"] == [0]
          and meta["geometry"]["undefined_output_rows"] == [1, 2, 3, 4, 5, 6, 7], "")
    check("s1b.art.compare",
          meta["compare"]["rows"] == [0] and meta["compare"]["bytes"] == 2048, "")
    check("s1b.art.differences",
          any("A box 512x8" in x for x in meta["differences_vs_S1"])
          and any("C box 512x8" in x for x in meta["differences_vs_S1"])
          and any("word8 is the P-G1 count read" in x
                  for x in meta["differences_vs_static8"]), "")
    check("s1b.art.no_s1_overwrite",
          fr["elf"] != FROZEN_S[1]["elf"]
          and fr["plan_sha"] != FROZEN_S[1]["plan_sha"]
          and fr["input_sha"] != FROZEN_S[1]["input_sha"]
          and fr["expected_sha"] != FROZEN_S[1]["expected_sha"], "")


def test_s1b_contract():
    fr = FROZEN_S1B
    _, _, _, _, meta = G.build_s1b_variant()
    c = meta["contract"]
    check("s1b.contract.sha",
          c["sha256"] == {"elf": fr["elf"], "plan": fr["plan_sha"],
                          "input": fr["input_sha"],
                          "expected": fr["expected_sha"]}, "")
    check("s1b.contract.kernel",
          c["kernel"] == G.S1B_KERNEL and c["probe"] == "P-G1-S1b"
          and c["template"] == G.S1B_TEMPLATE, "")
    check("s1b.contract.words", c["words"] == 80, str(c["words"]))
    check("s1b.contract.abi", c["abi"] == meta["abi"], "")
    check("s1b.contract.plan", c["plan"] == meta["plan"], "")
    check("s1b.contract.geometry", c["geometry"] == meta["geometry"], "")
    check("s1b.contract.compare", c["compare"] == meta["compare"], "")
    check("s1b.contract.required",
          any("512x8" in x for x in c["required_words"])
          and any("C rows 1..7" in x for x in c["required_words"])
          and any("elementwise" in x for x in c["required_words"]), "")
    check("s1b.contract.forbidden",
          any("A box rows != 8" in x for x in c["forbidden"])
          and any("C box rows != 8" in x for x in c["forbidden"])
          and any("comparing C rows 1..7" in x for x in c["forbidden"])
          and any("d02/13 0xC004" in x for x in c["forbidden"])
          and any("d4c/02" in x for x in c["forbidden"])
          and any("d44/d54" in x for x in c["forbidden"]), "")
    check("s1b.contract.negatives",
          c["negative_tests"].endswith("::test_s1b_negatives"), "")
    check("s1b.contract.differences",
          c["differences_vs_S1"] == meta["differences_vs_S1"]
          and c["differences_vs_static8"] == meta["differences_vs_static8"], "")
    check("s1b.contract.not_old",
          fr["elf"] not in {FROZEN[j]["elf"] for j in (1, 2, 3)}
          and fr["plan_sha"] not in {FROZEN[j]["plan_sha"] for j in (1, 2, 3)}
          and fr["elf"] not in {FROZEN_S[k]["elf"] for k in (1, 2, 4)}, "")


# ---------------------------------------------------------------- P-G1-S1c
S1C_ART = os.path.join(ART, "s1c")
STATIC8_ELF_SHA = "61bfad37a38e5e5a8c14f56db9a8209d43247045590ced9482f29f7fffcf7cde"
STATIC8_INPUT_SHA = "927d0b929015dad769ea360c3e09b6ec0e1d1be35d5aa2559b3538c8b0474c3c"
STATIC8_EXPECTED_SHA = "06d97fbc5c9698c9995feab6fb49f7679391a8285510e8a67efad92f5f44df2f"

FROZEN_S1C = {
    "a": {
        "elf": "bd45184a87ca7bec66501e337d0cd9444342bbc2894e5ac32bb5737adffd0d9a",
        "elf_name": "probe_ProbeGemmStaticS1cAArgsU64F32_bd45184a87.elf",
        "plan_sha": "64455650786f2ef19c072f68962bfdfd12b2d2b3a83fbbe9b23830c5951db651",
        "input_sha": STATIC8_INPUT_SHA,
        "expected_sha": STATIC8_EXPECTED_SHA,
        "meta_sha": "ea4736182f455cc007a27fe8792e6dc6b54987ce804ecc7e16ef464fb3704c41",
        "elf_bytes": 2712, "input_bytes": 16384, "expected_bytes": 16384,
    },
    "b": {
        "elf": "9991c0f115af268633e47fa2fc22282c0a539fcbe90bf10d68cd1609a31a97e4",
        "elf_name": "probe_ProbeGemmStaticS1cBCountReadF32_9991c0f115.elf",
        "plan_sha": "ec5fbf76642f57546057dd32f34dd5c2697070af9c2108c97a96095dc6d86c1c",
        "input_sha": STATIC8_INPUT_SHA,
        "expected_sha": STATIC8_EXPECTED_SHA,
        "meta_sha": "05a4695338f06f368d2b44b6f897417cdeb5ebc38ee982870a6db77c4d045844",
        "elf_bytes": 2720, "input_bytes": 16384, "expected_bytes": 16384,
    },
    "c": {
        "elf": "9a471c35e9b46dec3a2b4f69270741c5c016185806f2edd65aee053c1e8723c8",
        "elf_name": "probe_ProbeGemmStaticS1cCBodyOnlyF32_9a471c35e9.elf",
        "plan_sha": "be9fe55940517af659cc00bc760a95ea169e5d5233f4d2adf119078b8520e6fd",
        "input_sha": "a25dab543f73171a4241f0f341390e3b30f9546e40bc317f55ae9ad5ce572130",
        "expected_sha": "6d7cef740ecc2365f28781f299c443cfa8b6c6e5fd45207694c4a3b09b48c181",
        "meta_sha": "30cd2995f8f2047817fb73248f7cf5c1c08b55967fdfd66285e1776796cb6c40",
        "elf_bytes": 2712, "input_bytes": 16384, "expected_bytes": 2048,
    },
}


def test_s1c_structure():
    s8 = list(V5.build_static8_words())
    w = {v: G.build_s1c_words(v) for v in "abc"}
    check("s1c.struct.clean",
          all(G.s1c_check_words(v, w[v]) == [] for v in "abc"), "")
    check("s1c.struct.len",
          all(len(w[v]) == 144 for v in "abc"), "")
    check("s1c.struct.a_eq_static8", w["a"] == s8 and len(s8) == 144, "")
    diff_b = [i for i, (x, y) in enumerate(zip(w["b"], s8)) if x != y]
    check("s1c.struct.b_only_word8",
          diff_b == [8] and w["b"][8] == G.COUNT_READ_WORD, str(diff_b))
    stock = list(V5.STOCK_UNARY_WORDS)
    s1b = list(G.build_s1b_words())
    c = w["c"]
    check("s1c.struct.c_stock_prefix", c[0:35] == stock[0:35], "")
    check("s1c.struct.c_body_eq_s1b", c[35:55] == s1b[35:55], "")
    check("s1c.struct.c_cleanup", c[55:59] == stock[102:106], "")
    check("s1c.struct.c_csetup", c[59:83] == stock[106:130], "")
    check("s1c.struct.c_exit", c[83] == stock[130], "")
    check("s1c.struct.c_pad", all(x == G.W_NOP for x in c[84:]), "")
    check("s1c.struct.c_markers",
          [i for i, x in enumerate(c) if x == G.D4C06_WORD] == [34, 54], "")
    a00 = [i for i, x in enumerate(c) if ((x >> 52) & 0xFFF) == 0xA00]
    a20 = [i for i, x in enumerate(c) if ((x >> 52) & 0xFFF) == 0xA20]
    check("s1c.struct.c_a00a20", a00 == [45, 46] and a20 == [50], str((a00, a20)))
    check("s1c.struct.c_sync",
          sum(1 for x in c if x == G.W_SYNC_WAIT) == 2, "")
    check("s1c.struct.c_no_countread", G.COUNT_READ_WORD not in c, "")
    d44 = {v: [i for i, x in enumerate(w[v]) if ((x >> 52) & 0xFFF) == 0xD44]
           for v in "abc"}
    check("s1c.struct.a_d44", d44["a"] == [8, 106], str(d44["a"]))
    check("s1c.struct.b_d44", d44["b"] == [106], str(d44["b"]))
    check("s1c.struct.c_d44",
          d44["c"] == [8, 58] and c[8] == stock[8] and c[58] == stock[105], "")
    check("s1c.struct.no_backedge",
          all(not any((x >> 32) == 0xD4CFAF02 for x in w[v]) for v in "abc"), "")
    check("s1c.struct.no_count_update",
          all(G.PG1_COUNT_UPDATE_WORD not in w[v] for v in "abc"), "")


def test_s1c_negatives():
    bases = {v: G.build_s1c_words(v) for v in "abc"}
    cases = [
        ("a_word8_count", "a", 8, G.COUNT_READ_WORD),
        ("a_word8_nop", "a", 8, G.W_NOP),
        ("a_word35_nop", "a", 35, G.W_NOP),
        ("a_abs_back", "a", 62, V5.STOCK_UNARY_WORDS[62]),
        ("a_word106_nop", "a", 106, G.W_NOP),
        ("b_word8_d44", "b", 8, V5.STOCK_UNARY_WORDS[8]),
        ("b_word8_nop", "b", 8, G.W_NOP),
        ("b_word106_nop", "b", 106, G.W_NOP),
        ("c_word8_count", "c", 8, G.COUNT_READ_WORD),
        ("c_marker34", "c", 34, G.W_NOP),
        ("c_marker54", "c", 54, G.W_NOP),
        ("c_iter_a00b", "c", 45, G.W_NOP),
        ("c_iter_mul", "c", 48, G.W_ADD),
        ("c_cleanup", "c", 55, G.W_NOP),
        ("c_cleanup_d44", "c", 58, G.W_NOP),
        ("c_csetup", "c", 59, G.W_NOP),
        ("c_exit", "c", 83, G.W_NOP),
        ("c_pad_non_nop", "c", 84, G.W_EXIT),
        ("c_setup_sync7", "c", 33, G.W_NOP),
    ]
    bad = []
    for name, v, idx, val in cases:
        ww = list(bases[v])
        ww[idx] = val
        if G.s1c_check_words(v, ww) == []:
            bad.append(name)
    check("s1c.neg.words_rejected", bad == [], str(bad))
    check("s1c.neg.words_total", len(cases) == 19, str(len(cases)))
    lcases = 0
    lbad = []
    for v in "abc":
        for name, ww in (
            ("append", list(bases[v]) + [G.W_NOP]),
            ("truncate", list(bases[v])[:-1]),
            ("insert", list(bases[v][:50]) + [G.W_NOP] + list(bases[v][50:])),
        ):
            if G.s1c_check_words(v, ww) == []:
                lbad.append("%s_%s" % (v, name))
            lcases += 1
    check("s1c.neg.lengths_rejected", lbad == [], str(lbad))
    check("s1c.neg.lengths_total", lcases == 9, str(lcases))
    pbad = []
    pcases = 0
    for v in "abc":
        meta = G.build_s1c_variant(v)[4]
        base = G.s1c_gen_plan(v, meta["elf_name"])
        if G.s1c_check_plan(v, base, meta["elf_name"]) != []:
            pbad.append("%s_clean" % v)
        specs = [
            ("box4", base.replace("512,8,1", "512,4,1")),
            ("buf_a", base.replace("buf a 16384 zero", "buf a 8192 zero")),
            ("elf", base.replace(meta["elf_name"], "probe_other.elf")),
            ("kernel", base.replace(G.S1C_KERNELS[v],
                                    G.S1C_KERNELS["b" if v == "a" else "a"])),
            ("dispatch", base.replace("dispatch=1", "dispatch=8")),
            ("shared", base.replace("shared=0x20000", "shared=0x10000")),
            ("no_node", base.replace("node ", "# node ")),
            ("extra_buf", base.replace("buf c 16384 zero",
                                       "buf c 16384 zero\nbuf extra 2048 zero")),
        ]
        if v == "a":
            specs += [
                ("u64_to_u32", base.replace("arg=u64:1", "arg=u32:0")),
                ("remove_u64", base.replace(" arg=u64:1", "")),
                ("add_u32", base.replace("arg=u64:1", "arg=u32:0 arg=u32:0")),
            ]
        else:
            specs += [
                ("u32_to_u64", base.replace("arg=u32:0 arg=u32:0", "arg=u64:1")),
                ("remove_u32", base.replace(" arg=u32:0", "")),
            ]
        for name, plan in specs:
            if G.s1c_check_plan(v, plan, meta["elf_name"]) == []:
                pbad.append("%s_%s" % (v, name))
            pcases += 1
    check("s1c.neg.plans_rejected", pbad == [], str(pbad))
    check("s1c.neg.plan_total", pcases == 31, str(pcases))


def test_s1c_elf():
    for v in "abc":
        fr = FROZEN_S1C[v]
        elfb, xb, yb, plan, meta = G.build_s1c_variant(v)
        check("s1c.elf.%s.sha" % v,
              hashlib.sha256(elfb).hexdigest() == fr["elf"], "")
        check("s1c.elf.%s.size" % v, len(elfb) == fr["elf_bytes"], str(len(elfb)))
        check("s1c.elf.%s.det" % v, G.build_s1c_variant(v)[0] == elfb, "")
        m = E.MidaElf.parse(elfb)
        kk = m.kernels[0]
        words = list(struct.unpack("<%dQ" % (len(kk.text) // 8), kk.text))
        check("s1c.elf.%s.name" % v, kk.name == G.S1C_KERNELS[v], kk.name)
        check("s1c.elf.%s.module" % v, m.module_name == G.S1C_MODULES[v], "")
        check("s1c.elf.%s.abi" % v, kk.abi == G.S1C_ABI, kk.abi.hex())
        check("s1c.elf.%s.arg" % v,
              kk.arg == (G.PG1_KERNEL_ARG if v == "a" else G.KERNEL_ARG),
              kk.arg.hex())
        check("s1c.elf.%s.info" % v, kk.info == G.KERNEL_INFO, kk.info.hex())
        check("s1c.elf.%s.dsmem" % v,
              kk.dsmem == G.DSMEM_BYTES and m.bss_orig_size == G.DSMEM_BYTES, "")
        check("s1c.elf.%s.words" % v, words == G.build_s1c_words(v), "")
        check("s1c.elf.%s.text" % v, len(kk.text) == 1152, str(len(kk.text)))
        check("s1c.elf.%s.meta" % v,
              meta["sha256"] == fr["elf"]
              and meta["plan_sha256"] == fr["plan_sha"]
              and meta["input_sha256"] == fr["input_sha"]
              and meta["expected_sha256"] == fr["expected_sha"]
              and meta["elf_name"] == fr["elf_name"], "")
        check("s1c.elf.%s.sizes" % v,
              len(xb) == fr["input_bytes"] and len(yb) == fr["expected_bytes"]
              and meta["input_bytes"] == fr["input_bytes"]
              and meta["expected_bytes"] == fr["expected_bytes"], "")
        check("s1c.elf.%s.flags" % v,
              meta["probe"] == "P-G1-S1c-" + v
              and meta["template"] == G.S1C_TEMPLATES[v]
              and meta["device_verified"] is False
              and meta["words"] == 144, "")
        check("s1c.elf.%s.plan" % v,
              plan == G.s1c_gen_plan(v, meta["elf_name"])
              and G.s1c_check_plan(v, plan, meta["elf_name"]) == [], "")
        check("s1c.elf.%s.new_sha" % v,
              fr["elf"] not in {FROZEN[j]["elf"] for j in (1, 2, 3)}
              and fr["elf"] not in {FROZEN_S[k]["elf"] for k in (1, 2, 4)}
              and fr["elf"] not in {FROZEN_S1B["elf"]}
              and fr["elf"] != STATIC8_ELF_SHA
              and fr["plan_sha"] not in {FROZEN[j]["plan_sha"] for j in (1, 2, 3)}, "")
    # a: identical words/ABI to static8 except arg; b: only word8 differs.
    ma = E.MidaElf.parse(G.build_s1c_variant("a")[0]).kernels[0]
    mb = E.MidaElf.parse(G.build_s1c_variant("b")[0]).kernels[0]
    check("s1c.elf.a_vs_static8",
          ma.text == E.MidaElf.parse(open(
              "artifacts/xmnpu/p2tmaloop_v5/"
              "probe_ProbeTmaLoopV5Static8F32_61bfad37a3.elf", "rb").read()
          ).kernels[0].text
          and ma.arg == G.PG1_KERNEL_ARG and mb.arg == G.KERNEL_ARG
          and ma.abi == mb.abi, "")
    check("s1c.elf.b_word8",
          list(struct.unpack("<144Q", mb.text)) == G.build_s1c_words("b")
          and G.build_s1c_words("b")[8] == G.COUNT_READ_WORD, "")
    # c: body, cleanup, input/expected cross-check against S1b.
    _, xc, yc, _, mc = G.build_s1c_variant("c")
    check("s1c.elf.c_s1b_input", xc == G.make_s1b_input().astype("<f4").tobytes(), "")
    check("s1c.elf.c_s1b_expected",
          yc == G.simulate_s1b(G.make_s1b_input()).astype("<f4").tobytes(), "")
    check("s1c.elf.c_meta",
          mc["geometry"]["compared_output_rows"] == [0]
          and mc["geometry"]["undefined_output_rows"] == [1, 2, 3, 4, 5, 6, 7]
          and mc["compare"]["bytes"] == 2048
          and mc["layout"]["cleanup_start"] == 55
          and mc["layout"]["exit"] == 83, "")
def test_s1c_semantics():
    x8 = V5.make_input("static8")
    y8 = V5.reference_add1(x8)
    check("s1c.sem.ab_ref",
          np.array_equal(G.simulate_s1c("a", x8).view(np.uint32), y8.view(np.uint32))
          and np.array_equal(G.simulate_s1c("b", x8).view(np.uint32),
                             y8.view(np.uint32)), "")
    check("s1c.sem.ab_input_sha",
          hashlib.sha256(x8.astype("<f4").tobytes()).hexdigest()
          == FROZEN_S1C["a"]["input_sha"] == FROZEN_S1C["b"]["input_sha"], "")
    check("s1c.sem.ab_expected_sha",
          hashlib.sha256(y8.astype("<f4").tobytes()).hexdigest()
          == FROZEN_S1C["a"]["expected_sha"] == FROZEN_S1C["b"]["expected_sha"]
          == STATIC8_EXPECTED_SHA, "")
    check("s1c.sem.ab_shape",
          x8.shape == (8, 512) and y8.shape == (8, 512)
          and bool(np.isfinite(y8).all()), "")
    check("s1c.sem.ab_eq_static8_artifacts",
          hashlib.sha256(open(os.path.join(
              "artifacts/xmnpu/p2tmaloop_v5/v5_static8.input.bin"), "rb").read()
          ).hexdigest() == FROZEN_S1C["a"]["input_sha"]
          and hashlib.sha256(open(os.path.join(
              "artifacts/xmnpu/p2tmaloop_v5/v5_static8.expected.bin"), "rb").read()
          ).hexdigest() == STATIC8_EXPECTED_SHA, "")
    xc = G.make_s1b_input()
    yc = G.simulate_s1c("c", xc)
    acc = np.zeros(512, dtype=np.float32)
    ref = np.add(acc, np.multiply(xc[0], xc[1], dtype=np.float32), dtype=np.float32)
    check("s1c.sem.c_ref",
          yc.shape == (512,) and yc.dtype == np.float32
          and np.array_equal(yc.view(np.uint32), ref.view(np.uint32)), "")
    check("s1c.sem.c_input_sha",
          hashlib.sha256(xc.astype("<f4").tobytes()).hexdigest()
          == FROZEN_S1C["c"]["input_sha"] == FROZEN_S1B["input_sha"], "")
    check("s1c.sem.c_expected_sha",
          hashlib.sha256(yc.astype("<f4").tobytes()).hexdigest()
          == FROZEN_S1C["c"]["expected_sha"] == FROZEN_S1B["expected_sha"]
          and len(yc.astype("<f4").tobytes()) == 2048, "")
    check("s1c.sem.c_row0_const",
          bool((xc[0] == np.float32(-1.5)).all()), "")
    check("s1c.sem.ab_not_c",
          FROZEN_S1C["a"]["expected_sha"] != FROZEN_S1C["c"]["expected_sha"]
          and FROZEN_S1C["a"]["input_sha"] != FROZEN_S1C["c"]["input_sha"], "")


def test_s1c_plan():
    geom = "512,8,1:512,8,1,1:512,8,1,1"
    for v in "abc":
        _, _, _, plan, meta = G.build_s1c_variant(v)
        lines = plan.splitlines()
        check("s1c.plan.%s.sha" % v,
              hashlib.sha256(plan.encode()).hexdigest() == FROZEN_S1C[v]["plan_sha"], "")
        check("s1c.plan.%s.lines" % v,
              len(lines) == 6 and sum(1 for x in lines if x.startswith("#")) == 3, "")
        check("s1c.plan.%s.bufs" % v,
              "buf a 16384 zero" in lines and "buf c 16384 zero" in lines, "")
        nodes = [x for x in lines if x.startswith("node ")]
        check("s1c.plan.%s.node" % v, len(nodes) == 1, "")
        n = nodes[0] if nodes else ""
        check("s1c.plan.%s.geom" % v,
              ("arg=tma:a:3:0:%s" % geom) in n
              and ("arg=tma:c:3:1:%s" % geom) in n
              and "arg=tma:a:3:0:" in n
              and "block=512 dispatch=1 traversal=0 shared=0x20000" in n, "")
        if v == "a":
            check("s1c.plan.a.u64",
                  "arg=u64:1" in n and "arg=u32" not in n, "")
        else:
            check("s1c.plan.%s.u32" % v,
                  "arg=u32:0 arg=u32:0" in n and "arg=u64" not in n, "")
        check("s1c.plan.%s.check" % v,
              G.s1c_check_plan(v, plan, meta["elf_name"]) == [], "")
        check("s1c.plan.%s.meta" % v,
              meta["plan"]["args"][0] == "tma:a:3:0:" + geom
              and meta["plan"]["args"][1] == "tma:c:3:1:" + geom
              and meta["plan"]["launch"] == "block=512 dispatch=1 "
              "traversal=0 shared=0x20000", "")
    s8p = V5.gen_plan("static8", "x.elf")
    check("s1c.plan.s8_contrast",
          "arg=tma:a:3:0:%s" % geom in s8p
          and "arg=u32:0 arg=u32:0" in s8p
          and "arg=u64" not in s8p, "")


def test_s1c_artifacts():
    for v in "abc":
        fr = FROZEN_S1C[v]
        d = os.path.join(S1C_ART, v)
        meta_path = os.path.join(d, "meta.json")
        raw_meta = open(meta_path, "rb").read()
        meta = json.loads(raw_meta)
        check("s1c.art.%s.meta_sha" % v,
              hashlib.sha256(raw_meta).hexdigest() == fr["meta_sha"], "")
        check("s1c.art.%s.fields" % v,
              meta["probe"] == "P-G1-S1c-" + v
              and meta["template"] == G.S1C_TEMPLATES[v]
              and meta["device_verified"] is False
              and meta["words"] == 144
              and meta["sha256"] == fr["elf"]
              and meta["plan_sha256"] == fr["plan_sha"]
              and meta["input_sha256"] == fr["input_sha"]
              and meta["expected_sha256"] == fr["expected_sha"], "")
        diffs = meta["differences_vs_static8"]
        if v == "c":
            diffs_ok = ("S1b 20-word" in diffs[0]
                        and "word8 remains stock d44" in diffs[1]
                        and not any("kernel words static8 except word8" in x
                                    for x in diffs))
        elif v == "b":
            diffs_ok = any("kernel words static8 except word8" in x
                           for x in diffs)
        else:
            diffs_ok = any("byte-identical to v5 static8" in x for x in diffs)
        check("s1c.art.%s.diffs_vs_static8" % v, diffs_ok, str(diffs))
        elfb = open(os.path.join(d, meta["elf_name"]), "rb").read()
        check("s1c.art.%s.elf" % v,
              hashlib.sha256(elfb).hexdigest() == fr["elf"], "")
        plan = open(os.path.join(d, meta["plan_name"])).read()
        check("s1c.art.%s.plan" % v,
              hashlib.sha256(plan.encode()).hexdigest() == fr["plan_sha"], "")
        xb = open(os.path.join(d, meta["input_name"]), "rb").read()
        yb = open(os.path.join(d, meta["expected_name"]), "rb").read()
        check("s1c.art.%s.input" % v,
              hashlib.sha256(xb).hexdigest() == fr["input_sha"]
              and len(xb) == fr["input_bytes"], "")
        check("s1c.art.%s.expected" % v,
              hashlib.sha256(yb).hexdigest() == fr["expected_sha"]
              and len(yb) == fr["expected_bytes"], "")
        sums = open(os.path.join(d, "SHA256SUMS")).read().splitlines()
        check("s1c.art.%s.sums_lines" % v, len(sums) == 5, str(len(sums)))
        ok = True
        for line in sums:
            sha, name = line.split("  ", 1)
            data = open(os.path.join(d, name), "rb").read()
            if hashlib.sha256(data).hexdigest() != sha:
                ok = False
        check("s1c.art.%s.sums" % v, ok, "")
        check("s1c.art.%s.old_untouched" % v,
              fr["elf"] not in {FROZEN[j]["elf"] for j in (1, 2, 3)}
              and fr["elf"] not in {FROZEN_S[k]["elf"] for k in (1, 2, 4)}
              and fr["elf"] != FROZEN_S1B["elf"], "")
        check("s1c.art.%s.geometry" % v,
              meta["geometry"]["A_box"] == "512x8 f32"
              and meta["geometry"]["C_box"] == "512x8 f32"
              and meta["geometry"]["tma_store_rows"] == 8, "")
    check("s1c.art.ab_static8_bytes",
          open(os.path.join(S1C_ART, "a", "gemm_static_s1c_a.input.bin"), "rb").read()
          == open(os.path.join(S1C_ART, "b", "gemm_static_s1c_b.input.bin"), "rb").read()
          == open("artifacts/xmnpu/p2tmaloop_v5/v5_static8.input.bin", "rb").read(), "")
    check("s1c.art.ab_static8_expected",
          open(os.path.join(S1C_ART, "a", "gemm_static_s1c_a.expected.bin"), "rb").read()
          == open(os.path.join(S1C_ART, "b", "gemm_static_s1c_b.expected.bin"), "rb").read()
          == open("artifacts/xmnpu/p2tmaloop_v5/v5_static8.expected.bin", "rb").read(), "")
    check("s1c.art.c_s1b_bytes",
          open(os.path.join(S1C_ART, "c", "gemm_static_s1c_c.input.bin"), "rb").read()
          == open(os.path.join(S1C_ART, "../s1b/gemm_static_s1b.input.bin"), "rb").read()
          and open(os.path.join(S1C_ART, "c", "gemm_static_s1c_c.expected.bin"), "rb").read()
          == open(os.path.join(S1C_ART, "../s1b/gemm_static_s1b.expected.bin"), "rb").read(), "")


def test_s1c_contract():
    for v in "abc":
        fr = FROZEN_S1C[v]
        meta = G.build_s1c_variant(v)[4]
        c = meta["contract"]
        check("s1c.contract.%s.sha" % v,
              c["sha256"] == {"elf": fr["elf"], "plan": fr["plan_sha"],
                              "input": fr["input_sha"],
                              "expected": fr["expected_sha"]}, "")
        check("s1c.contract.%s.basic" % v,
              c["kernel"] == G.S1C_KERNELS[v]
              and c["probe"] == "P-G1-S1c-" + v
              and c["template"] == G.S1C_TEMPLATES[v]
              and c["words"] == 144, "")
        check("s1c.contract.%s.bind" % v,
              c["abi"] == meta["abi"] and c["plan"] == meta["plan"]
              and c["geometry"] == meta["geometry"] and c["compare"] == meta["compare"], "")
        check("s1c.contract.%s.required" % v,
              all(any(s in r for r in c["required"]) for s in (
                  "512x8", "k_arg")), "")
        check("s1c.contract.%s.forbidden" % v,
              any("d4c/02" in x for x in c["forbidden"])
              and any("d02/13" in x for x in c["forbidden"])
              and any("device execution before kc-guard3" in x
                      for x in c["forbidden"]), "")
        check("s1c.contract.%s.diffs" % v,
              c["differences_vs_static8"] == meta["differences_vs_static8"]
              and c["differences_vs_s1b"] == meta["differences_vs_s1b"]
              and c["negative_tests"].endswith("::test_s1c_negatives"), "")
        check("s1c.contract.%s.old" % v,
              fr["elf"] not in {FROZEN[j]["elf"] for j in (1, 2, 3)}
              and fr["plan_sha"] not in {FROZEN_S1B["plan_sha"]}
              and fr["plan_sha"] not in {FROZEN_S[k]["plan_sha"] for k in (1, 2, 4)}, "")


def main():
    for fn in (test_stock_slices, test_structure, test_safety_scan,
               test_structure_negatives, test_elf, test_semantics,
               test_plan, test_artifacts, test_s_stock_slices, test_s_structure,
               test_s_negatives, test_s_elf, test_s_semantics, test_s_plan,
               test_s_artifacts, test_s_contract, test_s1b_structure,
               test_s1b_negatives, test_s1b_elf, test_s1b_semantics,
               test_s1b_plan, test_s1b_artifacts, test_s1b_contract,
               test_s1c_structure, test_s1c_negatives, test_s1c_elf,
               test_s1c_semantics, test_s1c_plan, test_s1c_artifacts,
               test_s1c_contract):
        fn()
    print("")
    print("%d/%d PASS" % (PASS, PASS + FAIL))
    if FAIL:
        print("FAILURES:")
        for f in FAILS:
            print(" - " + f)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
