#!/usr/bin/env python3
"""Local checks for P-L2a v2a (2-desc stock unary A/C setup + counted loop)."""
from __future__ import annotations
import hashlib, json, os, struct, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import xmnpu_asm as A
import xmnpu_elf as E
import xmnpu_p2_tmaloop_v2 as M

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ART = os.path.join(ROOT, "artifacts/xmnpu/p2tmaloop_v2")

passed = 0
failed = 0
def ck(cond, msg):
    global passed, failed
    if cond:
        passed += 1
    else:
        failed += 1
        print("FAIL:", msg)

def main():
    w = M.build_words()
    ck(len(w) == 96, "96 words (16-aligned)")
    ck(M.check_words(w) == [], "base structure clean: %r" % (M.check_words(w),))
    # exact key indices
    ck(w[:15] == A.COPY_KERNEL_WORDS[:15], "copyKernel prologue")
    ck((w[15] >> 32) == 0xD44F7F02 and (w[15] & 0xFFFFF) == 72, "d44 early exit disp=72")
    ck(w[16:41] == list(M.A_SETUP_WORDS), "stock unary A setup at 16..40")
    ck(w[41] == M.D4C06_WORD, "start marker 41")
    ck(15 + (w[15] & 0xFFFFF) == 87, "early exit -> cleanup idx87")
    ck(w[87] == M.C_SETUP_WORDS[-1] == 0xD00F7F21000000F7, "cleanup word")
    ck(w[88] == A.exit_(), "EXIT word 88")
    ck(all(x == A.nop() for x in w[89:]), "NOP padding 89..95")
    ck(w[64:88] == list(M.C_SETUP_WORDS), "stock unary C setup at 64..87")
    # loop indices and branch
    ck(w[50] == A.word(0xA00, 0x00, 0x04104000, reg=1, b5l=0), "a00 at 50 T=4")
    ck(w[51] == 0xD600040100000000, "load wait sync")
    ck(w[52] == A.word(0x602, 0x01, 0x7101, reg=1, b5l=0xF), "f32 add 1.0")
    ck(w[53] == A.word(0xA20, 0x00, 0x04105000, reg=1, b5l=0), "a20 at 53 T=5")
    ck(w[54] == 0xD600040100007000, "store sync")
    ck(w[55] == A.vec_binary(0x14, 4, 4, 6), "A offset advance")
    ck(w[56] == A.vec_binary(0x14, 5, 5, 6), "C offset advance")
    ck(w[57] == A.movi_s_short(12, 7) and w[58] == A.movi_s_short(13, 7), "counter presave")
    ck(w[59] == A.s_alu(0xD02, 0x13, 0xC004, b6l=0xF, b5h=0xA), "d02/13 update")
    ck((w[60] >> 32) & 0xFFFFFFFF == 0xD4CFAF02, "d4c encoding")
    low = w[60] & 0xFFFFF
    s20 = low - (1 << 20) if low & (1 << 19) else low
    ck(s20 == -10 and 60 + s20 == 50, "d4c back edge to a00")
    ck(w[61] == 0xD600070100000000 and w[62] == 0xD600030200000000, "drain sync7+sync3")
    ck(w[63] == M.D4C06_WORD, "end marker 63")
    # f00/f10 exact locations
    ck(w.count(M.A_SETUP_WORDS[20]) == 1 and w[36] == M.A_SETUP_WORDS[20], "f00 once in setup")
    ck(w.count(M.C_SETUP_WORDS[21]) == 1 and w[85] == M.C_SETUP_WORDS[21], "f10 once in suffix")
    # negative structure checks
    for name, mutate, needle in [
        ("bad_a00_T", lambda x: x.__setitem__(50, A.word(0xA00, 0, 0x04106000, reg=1, b5l=0)), "a00"),
        ("bad_a20_T", lambda x: x.__setitem__(53, A.word(0xA20, 0, 0x04107000, reg=1, b5l=0)), "a20"),
        ("extra_marker", lambda x: x.__setitem__(42, M.D4C06_WORD), "marker"),
        ("f00_broken", lambda x: x.__setitem__(36, A.nop()), "A setup"),
        ("f10_broken", lambda x: x.__setitem__(85, A.nop()), "C setup"),
        ("bad_loop_branch", lambda x: x.__setitem__(60, A.word(0xD4C, 0x02, 0xFFFF5, b6l=0xF, b5h=0xA, b5l=0xF)), "loop d4c"),
        ("bad_early", lambda x: x.__setitem__(15, A.word(0xD44, 0x02, 72 - 1, b6l=0xF, b5h=7)), "early"),
        ("forbidden_sync1", lambda x: x.__setitem__(51, 0xD600010100000000), "sync"),
        ("no_exit", lambda x: x.__setitem__(88, A.nop()), "EXIT"),
    ]:
        t = list(w)
        mutate(t)
        iss = M.check_words(t)
        ck(bool(iss), "negative accepted: " + name)
        ck(any(needle.lower() in i.lower() or name.split('_')[0] in i.lower() for i in iss),
           "negative reason: %s -> %r" % (name, iss))
    # ELF/ABI/arg/info
    elfb, meta = M.build_elf()
    m = E.MidaElf.parse(elfb)
    ck(len(m.kernels) == 1, "one kernel")
    k = m.kernels[0]
    ck(k.name == "ProbeTmaLoopV2F32", "kernel name")
    ck(k.abi == M.V1_ABI and len(k.abi) == 12, "abi")
    ck(k.info == M.KERNEL_INFO and len(k.info) == 12, "info")
    ck(k.arg == M.KERNEL_ARG and len(k.arg) == 6, "arg")
    ck(len(k.text) == 96 * 8 == 768, "text 768B")
    ck(len(elfb) == 2568, "elf bytes 2568")
    ck(meta["sha256"] == hashlib.sha256(elfb).hexdigest(), "sha")
    # interpret roundtrip
    for count in (1, 2, 3, 4, 8):
        x = M.make_input(count)
        y, ws = M.interpret_elf(elfb, count, x)
        ck(np.array_equal(y, (x + np.float32(1.0)).astype(np.float32)), "sim count=%d" % count)
        ck(ws == w, "words match count=%d" % count)
    try:
        M.interpret_elf(elfb, 9, M.make_input(9))
        ck(False, "count>8 should fail")
    except M.TmaLoopV2Error:
        ck(True, "count>8 rejected")
    # tampered ELF fails
    data = bytearray(elfb)
    off = data.find(struct.pack("<Q", w[50]))
    ck(off > 0, "find a00 bytes")
    data[off:off+8] = struct.pack("<Q", A.word(0xA00, 0, 0x04106000, reg=1, b5l=0))
    try:
        M.interpret_elf(bytes(data), 2, M.make_input(2))
        ck(False, "tampered ELF should fail")
    except M.TmaLoopV2Error:
        ck(True, "tampered ELF rejected")
    # plan
    plan = M.gen_plan("probe_ProbeTmaLoopV2F32_3c46ba0604.elf", 2)
    ck("node n0 probe_ProbeTmaLoopV2F32_3c46ba0604.elf ProbeTmaLoopV2F32 " in plan, "plan node")
    ck(plan.count("arg=tma:") == 2, "plan 2 TMA args")
    ck("arg=u64:2" in plan and "block=512" in plan and "dispatch=1" in plan, "plan args")
    ck("512,2,1:512,2,1,1:512,2,1,1" in plan, "plan TMA box/layout")
    ck("512,1,1,1" not in plan, "plan P3 box height must equal count (not 1)")
    for _c in (1, 3):
        _p = M.gen_plan("probe_ProbeTmaLoopV2F32_3c46ba0604.elf", _c)
        ck(("512,%d,1:512,%d,1,1:512,%d,1,1" % (_c, _c, _c)) in _p,
           "plan P3 height=count for count=%d" % _c)
    # artifacts (if emitted)
    if os.path.isdir(ART):
        fn = meta["elf_name"]
        p = os.path.join(ART, fn)
        ck(os.path.isfile(p), "artifact ELF exists")
        if os.path.isfile(p):
            on = open(p, "rb").read()
            ck(on == elfb and hashlib.sha256(on).hexdigest() == meta["sha256"], "artifact ELF matches build")
        pp = os.path.join(ART, "pl2a_tmaloop_v2.xkg")
        ck(os.path.isfile(pp) and open(pp).read() == plan, "artifact plan matches generator")
        ck(os.path.isfile(os.path.join(ART, "pl2a_tmaloop_v2.input.bin")), "input bin exists")
        ck(os.path.isfile(os.path.join(ART, "pl2a_tmaloop_v2.expected.bin")), "expected bin exists")
    print("test_xmnpu_p2_tmaloop_v2: passed=%d failed=%d" % (passed, failed))
    return failed == 0

if __name__ == "__main__":
    sys.exit(0 if main() else 1)
