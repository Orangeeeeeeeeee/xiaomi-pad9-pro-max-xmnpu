#!/usr/bin/env python3
"""Local (host-only) tests for the P2 P-G1 gemm outer-product probe."""
from __future__ import annotations

import hashlib
import json
import os
import struct
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import numpy as np  # noqa: E402
import xmnpu_asm as A  # noqa: E402
import xmnpu_elf as E  # noqa: E402
import xmnpu_p2_gemm_probe as G  # noqa: E402
A_SETUP_WORDS = G.A_SETUP_WORDS  # noqa: E402  (frozen in generator; verified vs stock ELF)
C_SETUP_WORDS = G.C_SETUP_WORDS  # noqa: E402
D4C06_WORD = G.D4C06_WORD  # noqa: E402
COUNT_READ_WORD = G.COUNT_READ_WORD  # noqa: E402
UNARY_PROLOGUE_WORDS = G.UNARY_PROLOGUE_WORDS  # noqa: E402

STOCK_UNARY = os.path.join(ROOT, "artifacts", "mac-analysis", "kernels",
                           "elf56_unaryABSFloat.elf")
ART = os.path.join(ROOT, "artifacts", "xmnpu", "p2gemm")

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


def words_count(w):
    return len(w)


def test_structure():
    w = G.build_words()
    check("structure.clean", G.check_words(w) == [] and len(w) == 96,
          str(G.check_words(w)))
    # key explicit words (encodings)
    check("structure.count_read", w[8] == 0xD02FAF1300006004, "%x" % w[8])
    check("structure.marker34", w[34] == D4C06_WORD, "%x" % w[34])
    check("structure.a00_words",
          w[45] == 0xA000200004104000 and w[46] == 0xA000300004105000,
          "%x %x" % (w[45], w[46]))
    check("structure.mul_add",
          w[48] == 0x60202F0000003102 and w[49] == 0x60201F0100002101,
          "%x %x" % (w[48], w[49]))
    check("structure.back_edge", (w[55] >> 32) == 0xD4CFAF02 and
          (w[55] & 0xFFFFF) == ((46 - 56) & 0xFFFFF),
          "%016x" % w[55])
    check("structure.a20_word", w[56] == 0xA200100004108000, "%x" % w[56])
    check("structure.exit85", w[85] == A.exit_(), "%x" % w[85])
    check("structure.padding", all(x == A.nop() for x in w[86:]), "padding")
    # every word is 64-bit
    check("structure.word_width", all(0 <= x < (1 << 64) for x in w), "")


def test_structure_negatives():
    base = G.build_words()
    muts = []

    def add(name, fn):
        w = list(base)
        fn(w)
        muts.append((name, w))

    add("prologue", lambda w: w.__setitem__(0, 0))
    add("count_read", lambda w: w.__setitem__(8, 0xD44F7F0200000017))
    add("a_setup", lambda w: w.__setitem__(12, w[12] ^ 1))
    add("marker34", lambda w: w.__setitem__(34, A.nop()))
    add("ramp", lambda w: w.__setitem__(36, 0))
    add("a00_b", lambda w: w.__setitem__(45, w[45] ^ 0x1000))
    add("a00_a", lambda w: w.__setitem__(46, w[46] ^ 0x1000))
    add("sync_low", lambda w: w.__setitem__(47, A.sync(0x01, 0, 0, 4)))
    add("mul_to_add", lambda w: w.__setitem__(48, G.W_ADD))
    add("add_to_mul", lambda w: w.__setitem__(49, G.W_MUL))
    add("step_b", lambda w: w.__setitem__(50, 0))
    add("step_a", lambda w: w.__setitem__(51, 0))
    add("count_upd", lambda w: w.__setitem__(54, G.W_CNT_S12))
    add("backedge", lambda w: w.__setitem__(55, w[55] + 1))
    add("a20", lambda w: w.__setitem__(56, G.W_A00_B))
    add("sync_store", lambda w: w.__setitem__(57, G.W_SYNC7))
    add("sync7", lambda w: w.__setitem__(58, G.W_SYNC3))
    add("sync3", lambda w: w.__setitem__(59, G.W_SYNC7))
    add("suffix_marker", lambda w: w.__setitem__(60, A.nop()))
    add("c_setup", lambda w: w.__setitem__(62, 0))
    add("exit", lambda w: w.__setitem__(85, A.nop()))
    add("padding", lambda w: w.__setitem__(95, A.exit_()))
    add("extra_d44", lambda w: w.__setitem__(44, 0xD44F7F0200000017))
    add("extra_a20", lambda w: w.__setitem__(44, G.W_A20_OUT))
    add("sync_b5l1", lambda w: w.__setitem__(47, A.sync(0x01, 0, 0, 1)))
    bad = []
    for name, w in muts:
        if not G.check_words(w):
            bad.append(name)
    check("structure.negatives", bad == [], "undetected: %r" % (bad,))


def test_stock_reuse():
    m = E.MidaElf.parse(open(STOCK_UNARY, "rb").read())
    sk = [k for k in m.kernels if k.name == "unaryABSFloat"]
    check("stock.unary_kernel_present", len(sk) == 1,
          "kernels=%d matches=%d" % (len(m.kernels), len(sk)))
    sw = list(struct.unpack("<%dQ" % (len(sk[0].text) // 8), sk[0].text))
    w = G.build_words()
    check("stock.prologue_bytes", w[0:8] == sw[0:8], "")
    check("stock.replaced_d44", sw[8] == 0xD44F7F0200000017 and
          w[8] == COUNT_READ_WORD, "%x" % sw[8])
    check("stock.a_setup_bytes", tuple(w[9:34]) == A_SETUP_WORDS and
          tuple(sw[9:34]) == A_SETUP_WORDS, "")
    check("stock.c_setup_bytes", tuple(w[61:85]) == C_SETUP_WORDS and
          tuple(sw[106:130]) == C_SETUP_WORDS, "")
    check("stock.ramp_recipe", sw[35] == G.W_RAMP0 and sw[36] == G.W_RAMP1, "")
    check("stock.a_window_rows",
          sw[37] == 0xA000100004100000 and sw[40] == 0xA000200004102000 and
          sw[43] == 0xA000300004103000 and sw[46] == 0xA000400004104000,
          "stock A row a00 pattern")
    check("stock.c_window_base", sw[59] == A.movi_v(9, 0x10000) and
          sw[63] == 0xA200100004109000, "%x %x" % (sw[59], sw[63]))
    check("stock.body_min_words", len(sw) == 144, str(len(sw)))


def test_elf():
    e1, meta1 = G.build_elf(write=False)
    e2, meta2 = G.build_elf(write=False)
    check("elf.deterministic", e1 == e2 and meta1 == meta2, "")
    check("elf.sha_meta", hashlib.sha256(e1).hexdigest() == meta1["sha256"], "")
    check("elf.size", len(e1) == meta1["elf_bytes"] == 2560, str(len(e1)))
    words = G.parse_and_check_elf(e1)
    check("elf.words96", len(words) == 96 and words == G.build_words(), "")
    m = E.MidaElf.parse(e1)
    k = m.kernels[0]
    check("elf.kernel_name", k.name == G.KERNEL_NAME, k.name)
    check("elf.kernel_arg",
          k.arg == A.make_arg_raw([0x0300, 0x0302, 0x0304]) and
          k.arg == G.KERNEL_ARG, k.arg.hex())
    check("elf.kernel_abi",
          k.abi == A.make_abi(28, 10, 128, control_raw=0x2620, mode_raw=0x18) and
          k.info == A.make_info(7), "%s %s" % (k.abi.hex(), k.info.hex()))
    # corrupt text without changing length must fail check
    bad = bytearray(e1)
    # find text bytes of count word and flip a bit
    off = e1.find(struct.pack("<Q", COUNT_READ_WORD))
    check("elf.corrupt_detectable", off >= 0, "count word not found")
    if off >= 0:
        bad[off] ^= 0x01
        try:
            G.parse_and_check_elf(bytes(bad))
            detected = False
        except G.GemmProbeError:
            detected = True
        except Exception:
            detected = True
        check("elf.corrupt_detectable", detected, "corrupted ELF not rejected")


def test_semantics():
    x = G.make_input()
    check("input.shape_dtype", x.shape == (4, 512) and x.dtype == np.float32, "")
    check("input.bytes", x.astype("<f4").tobytes().__len__() == G.INPUT_BYTES, "")
    check("input.deterministic",
          np.array_equal(x, G.make_input()), "")
    check("input.edge_values",
          x[0, 0] == np.float32(-1.5) and x[0, 1] == np.float32(0.75) and
          x[0, 2] == np.float32(2.0) and
          np.signbit(x[1, 0]) and x[1, 0] == 0.0 and
          x[1, 1] == np.float32(1e20) and x[2, 2] == np.float32(-2.5) and
          x[3, 3] == np.float32(1e-30), "edge overrides")
    ys = {k: G.simulate(x, k) for k in (1, 2, 3)}
    for k, y in ys.items():
        check("sim.count%d.shape" % k, y.shape == (512,) and y.dtype == np.float32, "")
        ref = np.zeros(512, dtype=np.float32)
        for j in range(k):
            ref = np.add(ref, np.multiply(x[0, j], x[1 + j], dtype=np.float32),
                         dtype=np.float32)
        check("sim.count%d.two_step" % k, np.array_equal(y, ref), "ref mismatch")
        if k == 1:
            # count=1 is rn(+0.0 + rn(a*b)) == rn(a*b) == rn(0 + a*b): no FMA divergence
            check("sim.count%d.vs_fma" % k,
                  np.array_equal(y, G.simulate_fma(x, k)),
                  "count=1 must equal FMA reference")
        else:
            check("sim.count%d.vs_fma" % k,
                  not np.array_equal(y, G.simulate_fma(x, k)),
                  "FMA and non-FMA unexpectedly equal (test not discriminating)")
    check("sim.counts_differ",
          not np.array_equal(ys[1], ys[2]) and
          not np.array_equal(ys[2], ys[3]) and
          not np.array_equal(ys[1], ys[3]), "")
    # explicit lane-0 scalar checks (float32 round-trip)
    for k in (1, 2, 3):
        acc = np.float32(0.0)
        for j in range(k):
            acc = np.float32(acc + np.float32(x[0, j] * x[1 + j, 0]))
        check("sim.count%d.lane0" % k,
              ys[k][0].tobytes() == acc.tobytes(),
              "%r != %r" % (ys[k][0], acc))
    # +0.0 accumulator with negative-zero product must yield +0.0
    z = np.zeros((4, 512), dtype=np.float32)
    z[0, 0] = np.float32(-0.0)
    z[1, 0] = np.float32(1.0)
    y0 = G.simulate(z, 1)
    check("sim.pos_zero_init", y0[0].tobytes() == np.float32(0.0).tobytes(),
          "%r %s" % (y0[0], y0[0].tobytes().hex()))
    # signed product -0.0: 0.0 * -1.0
    z2 = np.zeros((4, 512), dtype=np.float32)
    z2[0, 0] = np.float32(0.0)
    z2[1, 0] = np.float32(-1.0)
    check("sim.signed_zero_product",
          G.simulate(z2, 1)[0].tobytes() == np.float32(0.0).tobytes(), "")
    # unusual: count=1 with huge finite products stays finite if chosen so
    z3 = np.zeros((4, 512), dtype=np.float32)
    z3[0, 0] = np.float32(-1.5)
    z3[1, 0] = np.float32(1e20)
    z3[2, 0] = np.float32(0.0)
    check("sim.large_finite",
          np.isfinite(G.simulate(z3, 2)[0]), "")
    # validation
    bad = 0
    for k in (0, 4, -1):
        try:
            G.simulate(x, k)
        except G.GemmProbeError:
            bad += 1
    check("sim.count_range_errors", bad == 3, str(bad))
    try:
        G.simulate(np.zeros((5, 512), dtype=np.float32), 1)
        ok = False
    except G.GemmProbeError:
        ok = True
    check("sim.shape_error", ok, "")


def test_plan():
    for k in (1, 2, 3):
        p = G.gen_plan("probe_x.elf", k)
        lines = p.splitlines()
        check("plan.count%d.lines" % k,
              len(lines) == 5 and lines[0].startswith("#") and
              lines[2] == "buf inp 8192 zero" and
              lines[3] == "buf out 2048 zero", "\n".join(lines[:4]))
        node = lines[4]
        check("plan.count%d.node" % k,
              node.startswith("node n0 probe_x.elf %s " % G.KERNEL_NAME) and
              "arg=tma:inp:3:0:512,4,1:512,4,1,1:512,4,1,1" in node and
              "arg=tma:out:3:1:512,1,1:512,1,1,1:512,1,1,1" in node and
              ("arg=u64:%d" % k) in node and
              "block=512 dispatch=1 traversal=0 shared=0x20000" in node,
              node)
    bad = 0
    for k in (0, 4, -2):
        try:
            G.gen_plan("x.elf", k)
        except G.GemmProbeError:
            bad += 1
    check("plan.count_range_errors", bad == 3, str(bad))


def test_emit():
    with tempfile.TemporaryDirectory() as td:
        elf, meta = G.build_elf(write=True, out_dir=td)
        names = sorted(os.listdir(td))
        expect = sorted(["meta.json", "gemm_probe.input.bin",
                         "gemm_probe_count1.xkg", "gemm_probe_count2.xkg",
                         "gemm_probe_count3.xkg",
                         "gemm_probe_count1.expected.bin",
                         "gemm_probe_count2.expected.bin",
                         "gemm_probe_count3.expected.bin", meta["elf_name"]])
        check("emit.files", names == expect, "%r" % names)
        mj = json.load(open(os.path.join(td, "meta.json")))
        check("emit.meta_sha", mj["sha256"] == hashlib.sha256(elf).hexdigest(), "")
        check("emit.meta_input_sha",
              mj["input_sha256"] ==
              hashlib.sha256(open(os.path.join(td, "gemm_probe.input.bin"), "rb").read()).hexdigest(),
              "")
        x = G.make_input()
        for k in (1, 2, 3):
            pn = "gemm_probe_count%d.xkg" % k
            en = "gemm_probe_count%d.expected.bin" % k
            check("emit.plan%d" % k,
                  open(os.path.join(td, pn)).read() == G.gen_plan(meta["elf_name"], k),
                  pn)
            eb = open(os.path.join(td, en), "rb").read()
            check("emit.expected%d" % k,
                  eb == G.simulate(x, k).astype("<f4").tobytes(), en)
            check("emit.meta%d" % k,
                  mj["plans"][str(k)]["plan_sha256"] ==
                  hashlib.sha256(open(os.path.join(td, pn), "rb").read()).hexdigest() and
                  mj["plans"][str(k)]["expected_sha256"] ==
                  hashlib.sha256(eb).hexdigest(), "meta[%d]" % k)


def test_artifacts():
    if not os.path.isdir(ART):
        check("artifacts.present", False, "missing %s" % ART)
        return
    with tempfile.TemporaryDirectory() as td:
        elf, meta = G.build_elf(write=True, out_dir=td)
    mj = json.load(open(os.path.join(ART, "meta.json")))
    check("artifacts.meta_matches_build", mj == meta, "meta.json stale")
    check("artifacts.elf_bytes_and_sha",
          open(os.path.join(ART, meta["elf_name"]), "rb").read() == elf, "")
    check("artifacts.input_sha",
          hashlib.sha256(open(os.path.join(ART, "gemm_probe.input.bin"), "rb").read()).hexdigest()
          == meta["input_sha256"], "")
    for k in (1, 2, 3):
        pn = "gemm_probe_count%d.xkg" % k
        en = "gemm_probe_count%d.expected.bin" % k
        check("artifacts.plan%d" % k,
              open(os.path.join(ART, pn)).read() == G.gen_plan(meta["elf_name"], k), pn)
        eb = open(os.path.join(ART, en), "rb").read()
        check("artifacts.expected%d" % k,
              hashlib.sha256(eb).hexdigest() == meta["plans"][str(k)]["expected_sha256"]
              and len(eb) == G.OUTPUT_BYTES, en)


def test_plan_count_binding():
    """Exact plan-SHA -> embedded u64 count -> expected-SHA binding (for guard allowlist)."""
    mj = json.load(open(os.path.join(ART, "meta.json")))
    elf_b = open(os.path.join(ART, mj["elf_name"]), "rb").read()
    inp_b = open(os.path.join(ART, "gemm_probe.input.bin"), "rb").read()
    check("binding.elf_sha", hashlib.sha256(elf_b).hexdigest() == G.ELF_SHA256 == mj["sha256"],
          "")
    check("binding.input_sha", hashlib.sha256(inp_b).hexdigest() == G.INPUT_SHA256 ==
          mj["input_sha256"], "")
    x = G.make_input()
    plan_shas = {}
    exp_shas = {}
    for k in (1, 2, 3):
        pb = open(os.path.join(ART, "gemm_probe_count%d.xkg" % k), "rb").read()
        eb = open(os.path.join(ART, "gemm_probe_count%d.expected.bin" % k), "rb").read()
        psha = hashlib.sha256(pb).hexdigest()
        esha = hashlib.sha256(eb).hexdigest()
        plan_shas[k] = psha
        exp_shas[k] = esha
        check("binding.plan%d.sha" % k,
              psha == G.PLAN_SHA256[k] == mj["plans"][str(k)]["plan_sha256"], psha)
        check("binding.plan%d.filename" % k,
              mj["plans"][str(k)]["plan_name"] == "gemm_probe_count%d.xkg" % k,
              mj["plans"][str(k)].get("plan_name"))
        check("binding.expected%d.sha" % k,
              esha == G.EXPECTED_SHA256[k] == mj["plans"][str(k)]["expected_sha256"], esha)
        check("binding.plan%d.text_only_count" % k,
              ("arg=u64:%d" % k).encode() in pb and
              all(("arg=u64:%d" % j).encode() not in pb for j in (1, 2, 3) if j != k) and
              pb == G.gen_plan(mj["elf_name"], k).encode(), "")
        check("binding.expected%d.sunny" % k,
              len(eb) == 2048 == G.OUTPUT_BYTES and
              eb == G.simulate(x, k).astype("<f4").tobytes(), "")
    check("binding.three_plans_distinct", len(set(plan_shas.values())) == 3, str(plan_shas))
    check("binding.three_expected_distinct", len(set(exp_shas.values())) == 3, str(exp_shas))
    check("binding.three_outputs_distinct",
          len({open(os.path.join(ART, "gemm_probe_count%d.expected.bin" % k), "rb").read()
               for k in (1, 2, 3)}) == 3, "")
    c = G.GEMM_PROBE_CONTRACT
    check("binding.contract_sha",
          c["sha256"]["elf"] == G.ELF_SHA256 and
          c["sha256"]["input"] == G.INPUT_SHA256 and
          c["sha256"]["plan_by_count"] == G.PLAN_SHA256 and
          c["sha256"]["expected_by_count"] == G.EXPECTED_SHA256, "")
    check("binding.frozen_constants_match_original",
          G.UNARY_PROLOGUE_WORDS == UNARY_PROLOGUE_WORDS and
          G.A_SETUP_WORDS == A_SETUP_WORDS and G.C_SETUP_WORDS == C_SETUP_WORDS and
          G.KERNEL_ARG == bytes.fromhex("000302030403") and
          G.KERNEL_INFO == bytes.fromhex("000000000000000007000000") and
          G.V3_ABI == bytes.fromhex("1c0a00012026000018000000"), "")
    # device script constants agree with the binding (no adb calls at import)
    import xmnpu_p2_gemm_probe_device as D
    check("binding.device_constants",
          D.ELF_SHA256 == G.ELF_SHA256 and D.INPUT_SHA256 == G.INPUT_SHA256 and
          D.PLAN_SHA256 == G.PLAN_SHA256 and D.EXPECTED_SHA256 == G.EXPECTED_SHA256 and
          D.COUNTS == (1, 2, 3) and D.TIMEOUT_S == 30 and
          D.EXPECTED_BOOT_ID == "26dedf3e-08ea-45fa-84f7-a615a0c1101a", "")


def test_edge_semantics():
    """Additional synthetic edge cases for the two-rounding f32 outer-product semantics."""
    with np.errstate(over="ignore", under="ignore", invalid="ignore", divide="ignore"):
        # exact cancellation: 1e20*1 + (-1e20)*1 = +0.0
        z = np.zeros((4, 512), dtype=np.float32)
        z[0, 0], z[0, 1] = np.float32(1e20), np.float32(-1e20)
        z[1, 0], z[2, 0] = np.float32(1.0), np.float32(1.0)
        y = G.simulate(z, 2)[0]
        check("edge.cancellation", y == 0.0 and not np.signbit(y), "%r" % y)
        # sequential rounding: (1e8 + 1) + 1 == 1e8 in f32 (each +1 rounds away)
        z2 = np.zeros((4, 512), dtype=np.float32)
        z2[0, 0], z2[0, 1], z2[0, 2] = np.float32(1e8), np.float32(1.0), np.float32(1.0)
        z2[1, 0], z2[2, 0], z2[3, 0] = np.float32(1.0), np.float32(1.0), np.float32(1.0)
        y2 = G.simulate(z2, 3)[0]
        check("edge.sequential_rounding", float(y2) == 100000000.0 and
              float(y2) != 100000002.0, "%r" % y2)
        # underflow to zero / subnormal survives
        z3 = np.zeros((4, 512), dtype=np.float32)
        z3[0, 0], z3[1, 0] = np.float32(1e-30), np.float32(1e-30)
        z3[0, 1], z3[2, 0] = np.float32(1e-20), np.float32(1e-25)
        y3 = G.simulate(z3, 2)
        # lane0: 1e-30*1e-30 -> 0, then + 1e-20*1e-25 -> smallest f32 subnormal (nonzero)
        # lane1: B rows are all zero -> underflow to +0.0
        check("edge.underflow_zero_and_subnormal",
              y3[0] != 0.0 and np.isfinite(y3[0]) and y3[0] < np.float32(1e-44) and
              y3[1] == 0.0 and not np.signbit(y3[1]), "%r %r" % (y3[0], y3[1]))
        # overflow to inf, then inf + finite stays inf
        z4 = np.zeros((4, 512), dtype=np.float32)
        z4[0, 0], z4[1, 0] = np.float32(1e30), np.float32(1e30)
        z4[0, 1], z4[2, 0] = np.float32(1.0), np.float32(1.0)
        check("edge.overflow_inf", np.isinf(G.simulate(z4, 1)[0]) and
              np.isinf(G.simulate(z4, 2)[0]), "")
        # -0.0 + -0.0 product accumulates into +0.0 (positive)
        z5 = np.zeros((4, 512), dtype=np.float32)
        z5[0, 0], z5[1, 0] = np.float32(-0.0), np.float32(1.0)
        z5[0, 1], z5[2, 0] = np.float32(-0.0), np.float32(1.0)
        check("edge.neg_zero_sum_positive",
              G.simulate(z5, 2)[0].tobytes() == np.float32(0.0).tobytes(), "")
        # inf * 0 -> NaN propagates
        z6 = np.zeros((4, 512), dtype=np.float32)
        z6[0, 0], z6[1, 0] = np.float32(np.inf), np.float32(0.0)
        check("edge.nan_inf_times_zero", np.isnan(G.simulate(z6, 1)[0]), "")
        # f64-exact order check against true-FMA for a random synthetic matrix (k=2)
        rng = np.random.default_rng(424242)
        xs = rng.standard_normal((4, 512)).astype(np.float32)
        check("edge.synthetic_vs_fma_differs_k2",
              np.array_equal(G.simulate(xs, 2), np.add(
                  np.add(np.zeros(512, np.float32),
                         np.multiply(xs[0, 0], xs[1], dtype=np.float32), dtype=np.float32),
                  np.multiply(xs[0, 1], xs[2], dtype=np.float32), dtype=np.float32)) and
              not np.array_equal(G.simulate(xs, 2), G.simulate_fma(xs, 2)), "")
        # bad shapes rejected
        bad = 0
        for shape in ((3, 512), (4, 511), (4, 513), (512, 4)):
            try:
                G.simulate(np.zeros(shape, dtype=np.float32), 1)
            except G.GemmProbeError:
                bad += 1
        check("edge.shape_errors", bad == 4, str(bad))


def test_device_script_static():
    import xmnpu_p2_gemm_probe_device as D
    check("device.constants",
          D.DEV_DIR == "/data/local/tmp/fsr4_npu/xmnpu/p2gemm" and
          D.DEV_LOCK == "/data/local/tmp/fsr4_npu/.devlock" and
          D.EVIDENCE_DIR == os.path.join(ART, "evidence") and
          D.TIMEOUT_S == 30 and D.COUNTS == (1, 2, 3) and
          D.EXPECTED_BOOT_ID == "26dedf3e-08ea-45fa-84f7-a615a0c1101a", "")
    for k in (1, 2, 3):
        sh = D._run_script(k)
        check("device.script%d.gates" % k,
              "exec 0< /data/local/tmp/fsr4_npu/.devlock || exit 91" in sh and
              "flock -x 0 || exit 92" in sh and "timeout 30 ../xmnpu_kgraph_run" in sh and
              ("--plan gemm_probe_count%d.xkg --elf-dir . " % k) in sh and
              "--in-file inp:gemm_probe.input.bin" in sh and
              ("--out-file out:out_count%d.bin" % k) in sh and
              "LD_LIBRARY_PATH=/data/local/tmp/fsr4_npu:/vendor/lib64:/system/lib64" in sh and
              "echo RUNNER_RC=$rc" in sh, sh)
    # Mock guard/preflight pass to confirm --check will pass after enrollment,
    # and that a failing static gate blocks local_preflight.
    orig_g, orig_p = D._guard_strict, D._preflight_all
    try:
        D._guard_strict = lambda p: (True, "mock PASS")
        D._preflight_all = lambda: (True, "mock PASS")
        probs = D.local_preflight()
        check("device.check_pass_path_mock", probs == [], "problems: %r" % (probs,))
        D._guard_strict = lambda p: (False, "mock FAIL")
        probs = D.local_preflight()
        check("device.check_blocks_bad_guard",
              any("guard strict" in p for p in probs), str(probs))
        D._guard_strict = lambda p: (True, "mock PASS")
        D._preflight_all = lambda: (False, "mock preflight FAIL")
        probs = D.local_preflight()
        check("device.check_blocks_bad_preflight",
              any("preflight FAIL" in p for p in probs), str(probs))
    finally:
        D._guard_strict, D._preflight_all = orig_g, orig_p
    # actual current static status: only guard/preflight (registration) pending;
    # everything else must be clean (so no hidden problems beyond enrollment).
    probs = D.local_preflight()
    other = [p for p in probs if not p.startswith("guard strict plan count")
             and not p.startswith("preflight FAIL")]
    check("device.only_enrollment_pending", other == [], repr(other))
    check("device.main_requires_confirm_window",
          "--confirm-window" in open(os.path.join(HERE, "xmnpu_p2_gemm_probe_device.py")).read()
          and "REFUSED: --run requires --confirm-window" in
          open(os.path.join(HERE, "xmnpu_p2_gemm_probe_device.py")).read(), "")


def main():
    for fn in (test_structure, test_structure_negatives, test_stock_reuse,
               test_elf, test_semantics, test_edge_semantics, test_plan, test_emit,
               test_artifacts, test_plan_count_binding, test_device_script_static):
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
