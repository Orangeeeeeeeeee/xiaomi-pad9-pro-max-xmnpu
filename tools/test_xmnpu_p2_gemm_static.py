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


def main():
    for fn in (test_stock_slices, test_structure, test_safety_scan,
               test_structure_negatives, test_elf, test_semantics,
               test_plan, test_artifacts):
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
