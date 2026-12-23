#!/usr/bin/env python3
"""Local tests for xmnpu P-L2a v5 offline TMA loop probes.

Covers:
  - stock unaryABSFloat embedding + byte-exact diff of static8
  - static8 structure / ELF metadata / CPU reference byte-exact comparison
  - loop8 offline-only structure (96 words, counted-loop skeleton + TileIR sync)
  - negative mutation detection for both structure checkers
  - plan text contracts, artifact reproducibility, guard --lax PASS
  - no device/adb/ssh access is performed anywhere (offline only)

Run with: tools/mlvenv/bin/python tools/test_xmnpu_p2_tmaloop_v5.py
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import tempfile

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import numpy as np

import xmnpu_asm as A
import xmnpu_elf as E
import xmnpu_p2_tmaloop_v5 as V

V5_DIR = os.path.join(_ROOT, "artifacts", "xmnpu", "p2tmaloop_v5")
STOCK_ELF = os.path.join(_ROOT, V.STOCK_UNARY_ELF)

_passed = 0
_failed = 0


def check(cond: bool, msg: str) -> None:
    global _passed, _failed
    if cond:
        _passed += 1
    else:
        _failed += 1
        print("FAIL: %s" % msg)


def sha256_file(path: str) -> str:
    with open(path, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


def read_words_from_elf(elf_bytes: bytes, kernel_name: str) -> list[int]:
    m = E.MidaElf.parse(elf_bytes)
    for k in m.kernels:
        if k.name == kernel_name:
            return list(np.frombuffer(k.text, dtype="<u8").tolist())
    raise KeyError(kernel_name)


def test_stock_embedding() -> None:
    print("[1] stock unaryABSFloat embedding")
    try:
        V._check_stock_embedding()
        check(True, "embedded stock words verify")
    except Exception as e:  # noqa: BLE001
        check(False, "stock embedding raised %r" % (e,))
    check(os.path.isfile(STOCK_ELF), "stock ELF exists: %s" % V.STOCK_UNARY_ELF)
    check(sha256_file(STOCK_ELF) == V.STOCK_UNARY_SHA256, "stock ELF sha256")
    check(len(V.STOCK_UNARY_WORDS) == 144, "stock words == 144")
    data = open(STOCK_ELF, "rb").read()
    sw = read_words_from_elf(data, V.STOCK_UNARY_KERNEL)
    check(tuple(sw) == V.STOCK_UNARY_WORDS, "embedded words == stock ELF words")
    m = E.MidaElf.parse(data)
    k = [x for x in m.kernels if x.name == V.STOCK_UNARY_KERNEL][0]
    check(k.arg.hex() == "0003020304020502", "stock k_arg hex")
    check(k.abi.hex() == "1c0a00012026000018000000", "stock k_abi hex")
    check(k.dsmem == V.DSMEM_BYTES, "stock dsmem 131072")


def test_static8_structure() -> None:
    print("[2] static8 structure and stock word diff")
    w = V.build_static8_words()
    issues = V.check_static8_words(w)
    check(not issues, "static8 check_static8_words issues: %r" % (issues,))
    check(len(w) == 144, "static8 word count 144")
    check(w[:35] == list(V.STOCK_UNARY_WORDS[:35]),
          "static8 words[0:35] byte-identical to stock")
    check(w[35] == A.movi_v(10, V.ONE_F32),
          "w35 == movi_v v10 1.0f (%016X)" % w[35])
    check(w[35] == 0x7020AF023F800000, "w35 exact encoding")
    # uniform shift by +1 for stock 35..142 except replaced ABS indices
    identical = 0
    for i in range(144):
        if i == 35:
            continue
        if i < 35:
            so = V.STOCK_UNARY_WORDS[i]
        else:
            so = V.STOCK_UNARY_WORDS[i - 1]
        if i in V.STATIC8_ADD_INDICES:
            continue
        if w[i] == so:
            identical += 1
    check(identical == 135, "135 shifted stock words identical, got %d" % identical)
    for idx, s_idx in zip(V.STATIC8_ADD_INDICES, V.STOCK_ABS_INDICES):
        wd = w[idx]
        swd = V.STOCK_UNARY_WORDS[s_idx]
        check((wd >> 56) == 0x60, "w%d op 602" % idx)
        check(((wd >> 32) & 0xFF) == 0x01, "w%d b4=01 f32 ADD" % idx)
        low = V._low_of(wd)
        check((low & 0xF) == (V._low_of(swd) & 0xFF),
              "w%d ADD srcA == stock ABS src" % idx)
        check(A.reg_of(wd) == A.reg_of(swd),
              "w%d ADD dest == stock ABS dest" % idx)
        check(((low >> 8) & 0xF) == 1, "w%d ADD mode=1" % idx)
        check(((low >> 12) & 0xF) == 10, "w%d ADD srcB=v10" % idx)
    check(not any(V._op_of(x) == 0x702 and V._b4_of(x) == 0x0A for x in w),
          "no ABS 702/0a remains in static8")
    # branches: stock early exit + cleanup only; no loop / d02 / d00
    check(V._op_of(w[8]) == 0xD44 and V._branch_disp(w[8]) == 23
          and 8 + 23 == 31, "w8 stock d44 early-exit -> w31")
    check(V._op_of(w[106]) == 0xD44 and V._branch_disp(w[106]) == 24
          and 106 + 24 == 130, "w106 d44 cleanup -> w130")
    check([i for i, x in enumerate(w) if x == V.D4C06_WORD] == [34, 102],
          "markers at [34,102]")
    check(V._op_of(w[102]) == 0xD4C and V._b4_of(w[102]) == 0x06,
          "w102 marker is d4c/06 not branch")
    check(w[131] == A.exit_(), "EXIT at 131")
    check(all(x == A.nop() for x in w[132:144]), "words 132..143 NOP")
    check(w[9:34] == list(V.A_SETUP_WORDS), "A_SETUP at 9..33")
    check(w[107:130] == list(V.C_SETUP_WORDS[:-1]), "C_SETUP prefix at 107..129")
    check(w[130] == V.C_SETUP_WORDS[-1], "C cleanup word at 130")
    d = V.stock_diff_static8()
    check(d["identical_word_count"] == 135, "diff identical_word_count 135")
    check(d["inserted_count"] == 1, "diff inserted_count 1")
    check(d["replaced_count"] == 8, "diff replaced_count 8")
    check(len(d["word_diff_table"]) == 9, "diff table has 9 rows")
    check(d["our"]["vreg_delta"].startswith("+1"), "vreg delta +1")
    check("none" in d["branch_identity"]["d4c_d54_d02"],
          "branch identity reports no loop branches")
    c_branch = d["branch_identity"].get("w105_stock_w106_v5_d44", "")
    check("w105" in c_branch and "w106" in c_branch
          and "w129" in c_branch and "w130" in c_branch,
          "branch identity distinguishes stock w105/w129 from v5 w106/w130")


def test_loop8_structure() -> None:
    print("[3] loop8 offline structure")
    w = V.build_loop8_words()
    issues = V.check_loop8_words(w)
    check(not issues, "loop8 check_loop8_words issues: %r" % (issues,))
    check(len(w) == 96, "loop8 word count 96 (768B)")
    check(w[:8] == list(V.UNARY_PROLOGUE_WORDS), "loop8 stock unary prologue 0..7")
    check(w[8] == V.COUNT_READ_WORD == 0xD02FAF1300006004,
          "w8 d02/13 count read low=0x6004")
    check(w[9:34] == list(V.A_SETUP_WORDS), "loop8 stock A_SETUP 9..33")
    check(w[34] == V.D4C06_WORD, "loop8 start marker at 34")
    # setup words 35..42
    exp_setup = [
        A.movi_v(1, 2), A.op_(0x602, 0x33, 0x1100, reg=0),
        A.movi_v(4, 0),
        A.vec_binary(0x14, reg=4, src_a=0, src_b=4, mode=1),
        A.movi_v(5, V.WINDOW_C_BASE),
        A.vec_binary(0x14, reg=5, src_a=0, src_b=5, mode=1),
        A.movi_v(6, V.STRIDE_BYTES), A.movi_v(7, V.ONE_F32),
    ]
    check(w[35:43] == exp_setup, "loop8 setup words 35..42")
    # loop body 43..54
    check(V._op_of(w[43]) == 0xA00 and ((w[43] & 0xFFFFFFFF) >> 12) & 0xF == 4
          and A.reg_of(w[43]) == 1, "w43 a00 T=4 reg=1")
    check(w[44] == A.sync(0x01, 0, 0, 4), "w44 sync4 low=0")
    check(V._op_of(w[45]) == 0x602 and V._b4_of(w[45]) == 0x01
          and (w[45] & 0xF) == 1 and ((w[45] & 0xFFFFFFFF) >> 12) & 0xF == 7
          and ((w[45] & 0xFFFFFFFF) >> 8) & 0xF == 1,
          "w45 f32 ADD v1=v1+v7 mode=1")
    check(V._op_of(w[46]) == 0xA20 and ((w[46] & 0xFFFFFFFF) >> 12) & 0xF == 5
          and A.reg_of(w[46]) == 1, "w46 a20 T=5 reg=1")
    check(w[47] == A.sync(0x01, 0, 0, 7), "w47 sync7 low=0")
    check(w[48] == A.sync(0x02, 0, 0, 3), "w48 sync3 low=0")
    check(V._op_of(w[49]) == 0x602 and V._b4_of(w[49]) == 0x14
          and (w[49] & 0xF) == 4 and ((w[49] & 0xFFFFFFFF) >> 12) & 0xF == 6
          and A.reg_of(w[49]) == 4, "w49 v4 += v6 int ADD mode=1")
    check(V._op_of(w[50]) == 0x602 and V._b4_of(w[50]) == 0x14
          and (w[50] & 0xF) == 5 and ((w[50] & 0xFFFFFFFF) >> 12) & 0xF == 6
          and A.reg_of(w[50]) == 5, "w50 v5 += v6 int ADD mode=1")
    check(w[51] == A.movi_s_short(12, 7), "w51 s12=7")
    check(w[52] == A.movi_s_short(13, 7), "w52 s13=7")
    check(w[53] == V.COUNT_UPDATE_WORD == 0xD02FAF130000C004,
          "w53 d02/13 count update low=0xc004")
    check(w[54] == 0xD4CFAF02000FFFF5, "w54 d4c/02 backedge exact word")
    check(V._op_of(w[54]) == 0xD4C and V._b4_of(w[54]) == 0x02
          and A.reg_of(w[54]) == 250 and V._branch_disp(w[54]) == -11
          and 54 - 11 == 43, "w54 backedge target w43")
    check(w[55] == A.sync(0x01, 0, 0, 7), "w55 tail sync7 low=0")
    check(w[56] == A.sync(0x02, 0, 0, 3), "w56 tail sync3 low=0")
    check(w[57] == V.D4C06_WORD, "loop8 end marker at 57")
    check(V._op_of(w[61]) == 0xD44 and V._b4_of(w[61]) == 0x02
          and V._branch_disp(w[61]) == 24 and 61 + 24 == 85,
          "w61 d44 cleanup -> w85")
    check(w[62:85] == list(V.C_SETUP_WORDS[:-1]), "C_SETUP prefix 62..84")
    check(w[85] == V.C_SETUP_WORDS[-1], "C cleanup word 85")
    check(w[86] == A.exit_(), "EXIT at 86")
    check(all(x == A.nop() for x in w[87:96]), "words 87..95 NOP")
    syncs = [(i, w[i]) for i in range(35, 58) if V._op_of(w[i]) == 0xD60]
    check(syncs == [(44, A.sync(0x01, 0, 0, 4)),
                    (47, A.sync(0x01, 0, 0, 7)),
                    (48, A.sync(0x02, 0, 0, 3)),
                    (55, A.sync(0x01, 0, 0, 7)),
                    (56, A.sync(0x02, 0, 0, 3))], "loop8 sync sites exact")
    check(all(V._low_of(x) == 0 for i, x in syncs),
          "all loop8 sync low=0")
    check(not any(V._op_of(x) == 0xD00 for x in w[35:58]),
          "no d00 family words in generated loop region")
    check(not any(V._op_of(x) == 0x702 and V._b4_of(x) == 0x0A for x in w),
          "no ABS words")
    d = V.stock_diff_loop8()
    check(len(d["stock_samples"]) == 4, "4 stock loop samples documented")
    names = [s["name"] for s in d["stock_samples"]]
    check("SoftmaxFP32" in names and "SoftmaxFP16" in names
          and "concatFloat_TMA_thread" in names
          and "rotate90KernelFloat" in names, "stock sample names")
    for s in d["stock_samples"]:
        check(len(s["words"]) >= 7, "sample %s loop words" % s["name"])
        check(any(f["decoded"].startswith("a00") for f in s["fields"]),
              "sample %s contains a00" % s["name"])


def test_negative_mutations() -> None:
    print("[4] negative mutations")
    base_s = V.build_static8_words()
    base_l = V.build_loop8_words()

    def mut_static(idx: int, new: int) -> list[str]:
        w = list(base_s)
        w[idx] = new
        return V.check_static8_words(w)

    # revert one ADD to stock ABS
    w = list(base_s)
    w[63] = V.STOCK_UNARY_WORDS[62]
    check(bool(V.check_static8_words(w)), "static8 catches ABS revert at w63")
    check(bool(mut_static(35, A.nop())), "static8 catches missing movi_v w35")
    check(bool(mut_static(34, A.nop())), "static8 catches missing marker w34")
    check(bool(mut_static(102, A.nop())), "static8 catches missing marker w102")
    w = list(base_s)
    w[8] = (w[8] & ~0xFFFFF) | 24
    check(bool(V.check_static8_words(w)), "static8 catches wrong w8 d44 disp")
    w = list(base_s)
    w[106] = (w[106] & ~0xFFFFF) | 23
    check(bool(V.check_static8_words(w)), "static8 catches wrong w106 d44 disp")
    check(bool(mut_static(132, 0xD4CFAF02000FFFF5)),
          "static8 catches inserted d4c branch")
    check(bool(mut_static(132, V.COUNT_READ_WORD)),
          "static8 catches inserted d02 word")
    w = list(base_s)
    w[63] = (w[63] & ~0xF000) | (9 << 12)
    check(bool(V.check_static8_words(w)), "static8 catches wrong ADD srcB")
    check(bool(mut_static(131, A.nop())), "static8 catches missing EXIT")
    w = list(base_s)
    w[100] = 0x70201F0A00000101  # ABS inserted before EXIT region
    check(bool(V.check_static8_words(w)), "static8 catches inserted 702/0a ABS")
    w = list(base_s)
    w[103] = V.COUNT_READ_WORD
    check(bool(V.check_static8_words(w)), "static8 catches d02 in cleanup")
    check(len(base_s) > 0 and bool(V.check_static8_words(list(base_s[:-1]))),
          "static8 catches wrong word count")

    def mut_loop(idx: int, new: int) -> list[str]:
        w = list(base_l)
        w[idx] = new
        return V.check_loop8_words(w)

    w = list(base_l)
    w[44] = A.sync(0x01, 0x0001, 0, 4)
    check(bool(V.check_loop8_words(w)), "loop8 catches nonzero sync low w44")
    check(bool(mut_loop(47, A.sync(0x01, 0, 0, 4))),
          "loop8 catches wrong store sync b5l at w47")
    check(bool(mut_loop(54, A.nop())), "loop8 catches missing backedge")
    w = list(base_l)
    w[54] = (w[54] & ~0xFFFFF) | 0xFFFF4
    check(bool(V.check_loop8_words(w)), "loop8 catches wrong backedge disp -12")
    check(bool(mut_loop(45, 0x70201F0A00000101)),
          "loop8 catches ABS in body")
    check(bool(mut_loop(45, 0xD00F7F21000080F7)),
          "loop8 catches d00 word in body")
    check(bool(mut_loop(55, A.sync(0x01, 0, 0, 4))),
          "loop8 catches wrong tail sync")
    check(bool(mut_loop(86, A.nop())), "loop8 catches missing EXIT")
    check(bool(mut_loop(8, V.COUNT_UPDATE_WORD)),
          "loop8 catches wrong count init")
    check(bool(mut_loop(70, 0xD00F7F21000080F7)),
          "loop8 catches d00 word replacing C_SETUP word")
    check(bool(V.check_loop8_words(list(base_l[:-1]))),
          "loop8 catches wrong word count")


def test_elfs_and_cpu() -> None:
    print("[5] ELF metadata, static diff, CPU reference")
    stock_bytes = open(STOCK_ELF, "rb").read()
    stock_w = read_words_from_elf(stock_bytes, V.STOCK_UNARY_KERNEL)
    sm = E.MidaElf.parse(stock_bytes)
    sk = [x for x in sm.kernels if x.name == V.STOCK_UNARY_KERNEL][0]

    elf_s, meta_s = V.build_elf("static8")
    elf_l, meta_l = V.build_elf("loop8")
    m_s = E.MidaElf.parse(elf_s)
    k_s = m_s.kernels[0]
    check(len(m_s.kernels) == 1 and k_s.name == V.STATIC8_KERNEL,
          "static8 kernel name")
    check(len(k_s.text) == 144 * 8, "static8 text 1152 bytes")
    check(k_s.arg.hex() == "0003020304020502", "static8 k_arg == stock")
    check(k_s.abi.hex() == "1c0b00012026000018000000", "static8 k_abi hex")
    check(k_s.abi[1] == sk.abi[1] + 1 and k_s.abi[:1] == sk.abi[:1]
          and k_s.abi[2:] == sk.abi[2:], "static8 ABI differs only vreg 10->11")
    check(k_s.info == sk.info, "static8 k_info == stock")
    check(k_s.dsmem == V.DSMEM_BYTES == sk.dsmem, "static8 dsmem == stock")
    check(m_s.bss_orig_size == V.DSMEM_BYTES, "static8 .bss size 0x20000")
    sw = read_words_from_elf(elf_s, V.STATIC8_KERNEL)
    check(sw == V.build_static8_words(), "static8 ELF text == build_words")
    check(sw != stock_w, "static8 text differs from stock")
    check(meta_s["sha256"] == hashlib.sha256(elf_s).hexdigest(),
          "static8 meta sha matches bytes")
    m_l = E.MidaElf.parse(elf_l)
    k_l = m_l.kernels[0]
    check(len(m_l.kernels) == 1 and k_l.name == V.LOOP8_KERNEL,
          "loop8 kernel name")
    check(len(k_l.text) == 96 * 8, "loop8 text 768 bytes")
    check(k_l.arg.hex() == "000302030403", "loop8 k_arg hex (3 x 8B inline: TMA A slot0, TMA C slot2, u64 slot4)")
    check(k_l.abi.hex() == "1c0a00012026000018000000", "loop8 k_abi hex")
    check(k_l.info == sk.info, "loop8 k_info == stock")
    check(k_l.dsmem == V.DSMEM_BYTES, "loop8 dsmem 131072")
    check(m_l.bss_orig_size == V.DSMEM_BYTES, "loop8 .bss size 0x20000")
    lw = read_words_from_elf(elf_l, V.LOOP8_KERNEL)
    check(lw == V.build_loop8_words(), "loop8 ELF text == build_words")
    check(meta_l["sha256"] == hashlib.sha256(elf_l).hexdigest(),
          "loop8 meta sha matches bytes")

    # CPU reference: x + 1.0f exact bytes
    for variant, elf_bytes, meta in (("static8", elf_s, meta_s),
                                      ("loop8", elf_l, meta_l)):
        x = V.make_input(variant)
        check(x.shape == (8, 512) and x.dtype == np.float32,
              "%s input shape/dtype" % variant)
        exp = V.reference_add1(x)
        exp_bytes = exp.astype("<f4").tobytes()
        check(len(exp_bytes) == 16384, "%s expected 16384 bytes" % variant)
        check(np.array_equal(exp, (x + np.float32(1.0)).astype(np.float32)),
              "%s CPU ref == x + 1.0f" % variant)
        check(np.any(exp != np.abs(x)), "%s output distinguishable from ABS" % variant)
        out, words = V.interpret_elf(elf_bytes, variant, x)
        check(words == (sw if variant == "static8" else lw),
              "%s interpret_elf words" % variant)
        check(np.array_equal(out, exp), "%s interpret output == CPU ref" % variant)
        check(out.astype("<f4").tobytes() == exp_bytes,
              "%s interpret output bytes == CPU ref bytes" % variant)
        check(meta["input_sha256"] == hashlib.sha256(
            x.astype("<f4").tobytes()).hexdigest(), "%s input sha" % variant)
        check(meta["expected_sha256"] == hashlib.sha256(exp_bytes).hexdigest(),
              "%s expected sha" % variant)
        check(meta["rows"] == 8 and meta["width"] == 512, "%s shape meta" % variant)
        check(meta["words"] == (144 if variant == "static8" else 96),
              "%s meta words" % variant)
        check(meta["text_bytes"] == (1152 if variant == "static8" else 768),
              "%s meta text bytes" % variant)

    # stock unary ELF must be rejected by interpret (kernel name/text check)
    try:
        V.interpret_elf(stock_bytes, "static8", V.make_input("static8"))
        check(False, "interpret_elf must reject stock unary ELF")
    except V.TmaLoopV5Error:
        check(True, "interpret_elf rejects stock unary ELF")
    # bad input shape/shorter ELF
    try:
        V.interpret_elf(elf_s[:-8], "static8", V.make_input("static8"))
        check(False, "interpret_elf must reject truncated ELF")
    except Exception:
        check(True, "interpret_elf rejects truncated ELF")

    # status flags
    check(meta_s["offline_only"] is False and meta_s["device_candidate"] is True
          and meta_s["device_allowed"] is False
          and meta_s["device_verified"] is False,
          "static8 meta device flags (unverified, blocked on guard)")
    check(meta_s["device_status"] ==
          "pending_lead_guard_registration_and_single_window",
          "static8 pending status")
    check(meta_l["offline_only"] is True and meta_l["device_candidate"] is False
          and meta_l["device_allowed"] is False
          and meta_l["device_verified"] is False,
          "loop8 meta offline flags")
    check(any("OFFLINE ONLY" in r for r in meta_l["risk_notes"]),
          "loop8 risk notes say OFFLINE ONLY")
    check(meta_s["guard_contract"]["template"] == V.STATIC8_TEMPLATE,
          "static8 guard contract template")
    check(meta_l["guard_contract"]["template"] == V.LOOP8_TEMPLATE,
          "loop8 guard contract template")
    check(any("pending" in r.lower() or "requires lead guard" in r.lower()
              for r in meta_s["risk_notes"]),
          "static8 risk notes mention guard registration")
    check(any("u64" in r or "slot" in r for r in meta_l["risk_notes"]),
          "loop8 risk notes mention u64/count slot")

    # unknown variants
    for fn in (V.build_words, V.build_elf, V.gen_plan):
        try:
            fn("nope")
            check(False, "%s must reject unknown variant" % fn.__name__)
        except Exception:
            check(True, "%s rejects unknown variant" % fn.__name__)


def test_plans_and_artifacts() -> None:
    print("[6] plans, artifacts, guard --lax, reproducibility")
    idx_path = os.path.join(V5_DIR, "index.json")
    check(os.path.isfile(idx_path), "index.json exists")
    index = json.load(open(idx_path))
    check(set(index) == {"static8", "loop8"}, "index has static8/loop8")
    for v in ("static8", "loop8"):
        meta = index[v]
        p_elf = os.path.join(V5_DIR, meta["elf_name"])
        p_plan = os.path.join(V5_DIR, meta["plan_name"])
        p_in = os.path.join(V5_DIR, meta["input_file"])
        p_exp = os.path.join(V5_DIR, meta["expected_file"])
        p_meta = os.path.join(V5_DIR, meta["meta_file"])
        for p in (p_elf, p_plan, p_in, p_exp, p_meta):
            check(os.path.isfile(p), "artifact exists: %s" % os.path.relpath(p, _ROOT))
        check(sha256_file(p_elf) == meta["sha256"], "%s elf sha in index" % v)
        check(sha256_file(p_plan) == meta["plan_sha256"],
              "%s plan sha in index" % v)
        check(sha256_file(p_in) == meta["input_sha256"],
              "%s input sha in index" % v)
        check(sha256_file(p_exp) == meta["expected_sha256"],
              "%s expected sha in index" % v)
        check(json.load(open(p_meta)) == meta, "%s meta file == index" % v)
        plan = open(p_plan).read()
        check(plan == V.gen_plan(v, meta["elf_name"]), "%s plan deterministic" % v)
        check("# xmnpu P-L2a v5 %s probe plan (device_verified=false)" % v in plan,
              "%s plan header no device_verified" % v)
        check("device_verified=true" not in plan, "%s plan not marked verified" % v)
        check(plan.count("buf a 16384 zero") == 1 and
              plan.count("buf c 16384 zero") == 1, "%s plan buffers 16384" % v)
        geom = "512,8,1:512,8,1,1:512,8,1,1"
        check(plan.count(geom) == 2, "%s plan 512x8x1 geometry x2" % v)
        check("node n0 %s %s" % (meta["elf_name"], meta["kernel"]) in plan,
              "%s plan node references ELF/kernel" % v)
        check("block=512 dispatch=1 traversal=0 shared=0x20000" in plan,
              "%s plan block/dispatch/shared" % v)
        if v == "static8":
            check("arg=tma:a:3:0:%s" % geom in plan, "static8 plan tma a")
            check("arg=tma:c:3:1:%s" % geom in plan, "static8 plan tma c")
            check("arg=u32:0 arg=u32:0" in plan, "static8 plan u32 args")
            check("u64:" not in plan, "static8 plan has no u64 arg")
        else:
            check("arg=tma:a:3:0:%s" % geom in plan, "loop8 plan tma a")
            check("arg=tma:c:3:1:%s" % geom in plan, "loop8 plan tma c")
            check("arg=u64:8" in plan, "loop8 plan u64 count=8")
            check("arg=u32" not in plan, "loop8 plan has no u32 args")
        # guard --lax
        g = subprocess.run(
            [sys.executable, os.path.join(_HERE, "xmnpu_guard.py"), "elf",
             "--lax", "--summary", p_elf],
            capture_output=True, text=True, cwd=_ROOT)
        check(g.returncode == 0 and "PASS" in g.stdout,
              "%s guard elf --lax rc=%d out=%r err=%r" % (
                  v, g.returncode, g.stdout[-200:], g.stderr[-200:]))
        g = subprocess.run(
            [sys.executable, os.path.join(_HERE, "xmnpu_guard.py"), "plan",
             "--lax", "--summary", p_plan],
            capture_output=True, text=True, cwd=_ROOT)
        check(g.returncode == 0 and "PASS" in g.stdout,
              "%s guard plan --lax rc=%d out=%r err=%r" % (
                  v, g.returncode, g.stdout[-200:], g.stderr[-200:]))

    # stock_diff.json
    sd_path = os.path.join(V5_DIR, "stock_diff.json")
    check(os.path.isfile(sd_path), "stock_diff.json exists")
    sd = json.load(open(sd_path))
    check(set(sd) == {"static8", "loop8", "stock_unary"}, "stock_diff keys")
    check(sd["static8"]["identical_word_count"] == 135, "stock_diff static8 identical 135")
    check(sd["static8"]["inserted_count"] == 1, "stock_diff static8 inserted 1")
    check(sd["static8"]["replaced_count"] == 8, "stock_diff static8 replaced 8")
    check(len(sd["loop8"]["stock_samples"]) == 4, "stock_diff 4 loop samples")
    check(sd["stock_unary"]["sha256"] == V.STOCK_UNARY_SHA256,
          "stock_diff stock sha")

    # unknowns: generated ELF sha must match index
    elf_s, _ = V.build_elf("static8")
    elf_l, _ = V.build_elf("loop8")
    check(hashlib.sha256(elf_s).hexdigest() == index["static8"]["sha256"],
          "rebuilt static8 sha equals index sha")
    check(hashlib.sha256(elf_l).hexdigest() == index["loop8"]["sha256"],
          "rebuilt loop8 sha equals index sha")

    # full emit reproducibility into temp dir
    with tempfile.TemporaryDirectory() as td:
        V.emit_all(td)
        got = set(os.listdir(td))
        exp_files = {
            "index.json", "stock_diff.json",
            index["static8"]["elf_name"], index["static8"]["plan_name"],
            index["static8"]["input_file"], index["static8"]["expected_file"],
            index["static8"]["meta_file"],
            index["loop8"]["elf_name"], index["loop8"]["plan_name"],
            index["loop8"]["input_file"], index["loop8"]["expected_file"],
            index["loop8"]["meta_file"],
        }
        check(got == exp_files, "emitted file set matches expected: %r" % (sorted(got),))
        for fn in exp_files:
            a = open(os.path.join(td, fn), "rb").read()
            b = open(os.path.join(V5_DIR, fn), "rb").read()
            check(a == b, "re-emitted %s byte-identical to artifacts" % fn)
        # determinism across two emits
        with tempfile.TemporaryDirectory() as td2:
            V.emit_all(td2)
            ok = all(open(os.path.join(td, fn), "rb").read() ==
                     open(os.path.join(td2, fn), "rb").read() for fn in exp_files)
            check(ok, "emit_all deterministic across two runs")

    # emitted expected files == CPU reference of emitted inputs
    for v in ("static8", "loop8"):
        inp = np.frombuffer(open(os.path.join(V5_DIR, index[v]["input_file"]), "rb")
                            .read(), dtype="<f4").reshape(8, 512)
        expb = open(os.path.join(V5_DIR, index[v]["expected_file"]), "rb").read()
        check(expb == V.reference_add1(inp).astype("<f4").tobytes(),
              "%s artifact expected.bin == CPU ref" % v)


def test_offline_hygiene() -> None:
    print("[7] offline hygiene")
    import ast
    src = open(os.path.join(_HERE, "xmnpu_p2_tmaloop_v5.py")).read()
    tree = ast.parse(src)
    banned = {"subprocess", "socket", "paramiko", "requests", "urllib",
              "http", "telnetlib", "ftplib"}
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(a.name.split(".")[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    check(not (imported & banned),
          "v5 generator imports no device/network modules (got %r)" %
          (sorted(imported & banned),))
    calls = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if isinstance(node.func.value, ast.Name) and node.func.value.id == "os":
                calls.append(node.func.attr)
    check(not (set(calls) & {"system", "popen", "spawnv", "execv", "execvp"}),
          "v5 generator calls no os shell/exec (got %r)" % (calls,))
    # generator main emits only with --emit; default run is dry/read-only
    rc = subprocess.run([sys.executable, os.path.join(_HERE, "xmnpu_p2_tmaloop_v5.py"),
                         "--stock-check"], capture_output=True, text=True, cwd=_ROOT)
    check(rc.returncode == 0 and "stock unary embed OK" in rc.stdout,
          "--stock-check CLI rc=%d" % rc.returncode)


def main() -> int:
    test_stock_embedding()
    test_static8_structure()
    test_loop8_structure()
    test_negative_mutations()
    test_elfs_and_cpu()
    test_plans_and_artifacts()
    test_offline_hygiene()
    print("P-L2a v5 local tests: %d passed, %d failed" % (_passed, _failed))
    return 1 if _failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
