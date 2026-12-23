#!/usr/bin/env python3
"""Local-only tests for P-L2a v3a (stock unary prologue + unary A/C setup + count loop)."""
from __future__ import annotations

import hashlib
import os
import struct
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402

import xmnpu_asm as A  # noqa: E402
import xmnpu_elf as E  # noqa: E402
import xmnpu_p2_tmaloop_v3 as V3  # noqa: E402
from xmnpu_p2_tmaloop_v2 import A_SETUP_WORDS, C_SETUP_WORDS, D4C06_WORD  # noqa: E402


PASS = 0
FAIL = 0


def check(cond: bool, name: str):
    global PASS, FAIL
    if cond:
        PASS += 1
        print("  OK  ", name)
    else:
        FAIL += 1
        print("  FAIL", name)


def test_constants():
    print("[constants/words]")
    w = V3.build_words()
    check(len(w) == 96, "96 words (768 B, 128 B aligned)")
    check(V3.check_words(w) == [], "structure checker clean")
    check(tuple(w[0:8]) == V3.UNARY_PROLOGUE_WORDS, "words0..7 == stock unary prologue")
    check(not any(wv == 0xD200AF01FFFFFFFF for wv in w[:16]),
          "no copyKernel s10=-1 write in prologue")
    check(w[8] == V3.COUNT_READ_WORD, "word8 count read 0x6004")
    check(w[9:34] == list(A_SETUP_WORDS), "words9..33 == stock unary A setup")
    check(w[34] == D4C06_WORD, "start marker at 34")
    check(w[35] == A.movi_v(1, 2) and w[36] == A.word(0x602, 0x33, 0x1100, reg=0),
          "ramp setup")
    check(w[43] == A.word(0xA00, 0, 0x04104000, reg=1, b5l=0), "a00 at 43 (offset v4, reg1)")
    check(w[44] == 0xD600040100007000, "load wait sync low=0x7000")
    check(w[45] == A.word(0x602, 0x01, 0x7101, reg=1, b5l=0xF), "f32 add +1.0")
    check(w[46] == A.word(0xA20, 0, 0x04105000, reg=1, b5l=0), "a20 at 46 (offset v5, reg1)")
    check(w[47] == 0xD600040100007000, "store sync low=0x7000")
    check(w[48] == A.word(0x602, 0x14, 0x6104, reg=4, b5l=0xF), "v4 advance")
    check(w[49] == A.word(0x602, 0x14, 0x6105, reg=5, b5l=0xF), "v5 advance")
    check(w[52] == A.s_alu(0xD02, 0x13, 0xC004, b6l=0xF, b5h=0xA), "count update d02/13 0xc004")
    check(w[53] >> 32 == 0xD4CFAF02 and (w[53] & 0xFFFFF) == (1 << 20) - 10,
          "d4c back-edge -10")
    check(w[54] == 0xD600070100000000 and w[55] == 0xD600030200000000, "sync7+sync3")
    check(w[56] == D4C06_WORD, "end marker at 56")
    check(w[57:81] == list(C_SETUP_WORDS), "C setup byte-exact after body")
    check(w[81] == A.exit_(), "EXIT at 81")
    check(all(x == A.nop() for x in w[82:]), "NOP padding after EXIT")
    check(not any(x == 0xD600040100000000 for x in w), "no low=0 wait sync")
    check(not any(x == 0xD600010100000000 for x in w), "no sync b5l=1")
    check(sum(1 for x in w if x == D4C06_WORD) == 2, "exactly 2 d4c/06 markers")
    check(not any((x >> 32) in (0xD44F7F02, 0xD54F7F02) for x in w), "no d44/d54")


def test_mutations():
    print("[negative mutations]")
    w = V3.build_words()
    cases = []
    for idx, name in [(0, "prologue w0"), (5, "prologue s5=0xf7"), (8, "count read"),
                      (9, "A bind"), (29, "f00"), (34, "start marker"), (43, "a00"),
                      (44, "load sync"), (46, "a20"), (52, "count tail"),
                      (53, "back-edge"), (56, "end marker"), (57, "C bind"), (81, "EXIT")]:
        bad = list(w)
        bad[idx] ^= 1
        cases.append((name, bad))
    bad = list(w)
    bad[45] = A.nop()
    cases.append(("loop add removed", bad))
    bad = list(w)
    bad[48] = A.nop()
    cases.append(("v4 advance removed", bad))
    bad = list(w)
    bad[54] = 0xD600040100000000
    cases.append(("sync7 replaced low=0", bad))
    bad = list(w)
    bad.insert(49, D4C06_WORD)
    bad = bad[:96]
    cases.append(("marker inside loop", bad))
    bad = list(w)
    bad.insert(47, A.sync(0x01, 0, 0, 4))
    bad = bad[:96]
    cases.append(("low=0 wait injected", bad))
    bad = list(w)
    bad[0:8] = A.COPY_KERNEL_WORDS[0:8]
    bad[8] = A.COPY_KERNEL_WORDS[8]
    cases.append(("copyKernel prologue", bad))
    bad = list(w)
    bad[9] = 0
    cases.append(("A setup zeroed", bad))
    for name, bad in cases:
        check(V3.check_words(bad) != [], "reject: " + name)


def test_sim_and_elf():
    print("[simulate / ELF / metadata]")
    for count in (1, 2, 3, 4, 8):
        x = V3.make_input(count) if count <= 2 else np.random.default_rng(count).standard_normal((count, 512)).astype(np.float32)
        y = V3.simulate(x, count)
        check(y.shape == x.shape and np.array_equal(y, (x + np.float32(1.0)).astype(np.float32)),
              "simulate count=%d bit-exact" % count)
        check(np.array_equal(y, (x.astype(np.float64) + 1.0).astype(np.float32)),
              "simulate count=%d matches +1.0" % count)
    elfb, meta = V3.build_elf()
    check(meta["sha256"] == hashlib.sha256(elfb).hexdigest(), "sha256 metadata")
    m = E.MidaElf.parse(elfb)
    check(len(m.kernels) == 1 and m.kernels[0].name == V3.KERNEL_NAME, "single kernel name")
    k = m.kernels[0]
    check(k.abi.hex() == "1c0a00012026000018000000", "ABI exact stock unary 28/10/0x2620/0x18")
    check(k.info.hex() == "000000000000000007000000", "info word2=7")
    check(k.arg.hex() == "000302030403", "arg raw TMA A@0, C@2, u64@4")
    check(len(k.text) == 768 and len(elfb) == meta["elf_bytes"], "text/ELF sizes")
    x = V3.make_input(2)
    y, words = V3.interpret_elf(elfb, 2, x)
    check(np.array_equal(y, V3.simulate(x, 2)), "interpret_elf output equals simulation")
    check(len(words) == 96 and words == V3.build_words(), "ELF words equal generator")
    # deterministic bytes
    elfb2, _ = V3.build_elf()
    check(elfb2 == elfb, "deterministic ELF bytes")


def test_plan_and_emit():
    print("[plan / emit / control]")
    plan = V3.gen_plan("probe.elf", count=2)
    check("arg=tma:a:3:0:512,2,1:512,2,1,1:512,2,1,1" in plan, "A plan P3=[512,2,1,1]")
    check("arg=tma:c:3:1:512,2,1:512,2,1,1:512,2,1,1" in plan, "C plan P3=[512,2,1,1]")
    check("arg=u64:2" in plan, "u64 count arg")
    check("block=512 dispatch=1 traversal=0 shared=0x20000" in plan, "launch params")
    check("buf a 4096 zero" in plan and "buf c 4096 zero" in plan, "4KB buffers")
    check("ProbeTmaLoopV3F32" in plan and "probe.elf" in plan, "kernel/ELF refs")
    try:
        V3.gen_plan("x.elf", count=0)
        check(False, "count=0 rejected")
    except V3.TmaLoopV3Error:
        check(True, "count=0 rejected")
    try:
        V3.gen_plan("x.elf", count=9)
        check(False, "count=9 rejected")
    except V3.TmaLoopV3Error:
        check(True, "count=9 rejected")
    cp = V3.gen_control_plan("control_unaryABSFloat.elf")
    check("unaryABSFloat" in cp and "arg=u32:0 arg=u32:0" in cp, "control uses stock unary ABI 4 args")
    check("arg=tma:ua:3:0:512,8,1:512,8,1,1:512,8,1,1" in cp, "control TMA 512x8")
    with tempfile.TemporaryDirectory() as td:
        elfb, meta = V3.build_elf(write=True, out_dir=td)
        files = sorted(os.listdir(td))
        for fn in ("meta.json", "pl2a_tmaloop_v3.xkg", "pl2a_control_unary.xkg",
                   "pl2a_tmaloop_v3.input.bin", "pl2a_tmaloop_v3.expected.bin",
                   "pl2a_unary.input.bin", "pl2a_unary.expected.bin",
                   "control_unaryABSFloat.elf"):
            check(fn in files, "emitted " + fn)
        check(meta["elf_name"] in files, "emitted candidate ELF name")
        with open(os.path.join(td, "control_unaryABSFloat.elf"), "rb") as fh:
            ctl = fh.read()
        with open(V3.STOCK_UNARY_ELF, "rb") as fh:
            orig = fh.read()
        check(ctl == orig, "control ELF byte-identical to stock unary")
        check(meta["control_elf_sha256"] == hashlib.sha256(orig).hexdigest(),
              "control ELF sha256")
        got = open(os.path.join(td, "pl2a_tmaloop_v3.expected.bin"), "rb").read()
        x = V3.make_input(2)
        check(got == V3.simulate(x, 2).astype("<f4").tobytes(), "emitted expected bytes")
        ctl_in = np.frombuffer(open(os.path.join(td, "pl2a_unary.input.bin"), "rb").read(),
                               dtype="<f4").reshape(8, 512)
        ctl_exp = np.frombuffer(open(os.path.join(td, "pl2a_unary.expected.bin"), "rb").read(),
                                dtype="<f4").reshape(8, 512)
        check(np.array_equal(ctl_exp, np.abs(ctl_in)), "control expected = abs(input)")
        check(not np.array_equal(ctl_in, ctl_exp), "control input has negative values")
        zero = np.frombuffer(open(os.path.join(td, "pl2a_tmaloop_v3.expected.bin"), "rb").read(),
                             dtype="<f4")
        check(np.all(zero != 0), "expected output nonzero")
        check(hashlib.sha256(open(os.path.join(td, "pl2a_tmaloop_v3.input.bin"), "rb").read()).hexdigest()
              == meta["input_sha256"], "input sha metadata")


def test_guard():
    print("[guard static]")
    import subprocess
    guard = os.path.join(os.path.dirname(os.path.abspath(__file__)), "xmnpu_guard.py")
    if not os.path.exists(guard):
        check(False, "xmnpu_guard.py missing")
        return
    elfb, meta = V3.build_elf()
    with tempfile.TemporaryDirectory() as td:
        path = os.path.join(td, meta["elf_name"])
        with open(path, "wb") as fh:
            fh.write(elfb)
        # guard2 froze v3a after the 21:50 device failure (task-105):
        # both --lax and strict must fail-closed for the retired ELF/plan.
        r = subprocess.run([sys.executable, guard, "elf", "--lax", path],
                           capture_output=True, text=True)
        check(r.returncode != 0 and "ELF_DEVICE_FAIL_RECORDED" in r.stdout,
              "guard --lax rejects retired v3a ELF (DEVICE_FAILED freeze)")
        rs = subprocess.run([sys.executable, guard, "elf", path],
                            capture_output=True, text=True)
        check(rs.returncode != 0 and "ELF_DEVICE_FAIL_RECORDED" in rs.stdout,
              "strict guard rejects retired v3a ELF (guard2 task-105 freeze)")
    # stock control is baseline-waived and must pass strict plan checks
    r = subprocess.run([sys.executable, guard, "plan", "--summary", "--elf-root",
                        os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                     "artifacts", "xmnpu", "p2tmaloop_v3"),
                        os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                     "artifacts", "xmnpu", "p2tmaloop_v3", "pl2a_control_unary.xkg")],
                       capture_output=True, text=True)
    check(r.returncode == 0 and "PASS" in r.stdout, "stock unary control plan passes strict guard")


def main():
    test_constants()
    test_mutations()
    test_sim_and_elf()
    test_plan_and_emit()
    test_guard()
    print("xmnpu_p2_tmaloop_v3 tests: %d PASS, %d FAIL" % (PASS, FAIL))
    print("NOTE: v3a FAILED on device 21:50 (rc=8 StreamSync=14); retired/frozen by guard2; device NOT RUN and script refuses.")
    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
