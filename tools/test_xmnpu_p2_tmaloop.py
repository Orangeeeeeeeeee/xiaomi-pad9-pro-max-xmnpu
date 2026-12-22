#!/usr/bin/env python3
"""P-L2a `tma_loop_v1` 候选探针本地测试（task-87；不触设备）.

覆盖：
  * ELF 结构/ABI/描述符绑定/计数尾/两处固定 d4c/06 体标记等静态 recipe；
  * 候选语义 numpy 仿真（f32 x + 1.0 per row；count=2/3；窗口边界拒绝）；
  * plan 文本与 TMA box<=512 / 2 描述符 / count@slot4；
  * guard 静态检查（--lax）仅余已评审的 3 类 candidate findings（d4c/06 x2 +
    d60/01 b5l=4 sync）；strict 已由 kc-guard2 按 3bc935fe… baseline 登记 waiver
    PASS（device_verified=false，未触设备）。
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

import xmnpu_elf as E  # noqa: E402
import xmnpu_p2_tmaloop as P  # noqa: E402

EXPECTED_SHA = "3bc935fea2056d05cdfce92e67db812aa572fcf470f0c3276a093ed4b80500f6"


class Checker:
    def __init__(self):
        self.passed = 0
        self.failed = []

    def ok(self, cond, msg):
        if cond:
            self.passed += 1
        else:
            self.failed.append(msg)
            print("  FAIL:", msg)

    def eq(self, a, b, msg):
        self.ok(a == b, "%s: %r != %r" % (msg, a, b))


def op_of(x):
    return ((x >> 56) << 4) | ((x >> 52) & 0xF)


def b4_of(x):
    return (x >> 32) & 0xFF


def low_of(x):
    return x & 0xFFFFFFFF


def test_structure(c):
    elfb, meta = P.build_elf()
    c.eq(meta["sha256"], EXPECTED_SHA, "elf sha drift")
    c.eq(meta["kernel"], "ProbeTmaLoopF32", "kernel name")
    c.eq(meta["template"], "tma_loop_v1", "template")
    c.eq(meta["device_verified"], False, "device_verified must be false")
    c.eq(meta["words"], 49, "pre-padding words")
    m = E.MidaElf.parse(elfb)
    c.eq(len(m.kernels), 1, "one kernel")
    k = m.kernels[0]
    c.eq(k.name, "ProbeTmaLoopF32", "ELF kernel name")
    c.eq(k.abi, P.V1_ABI, "ABI bytes")
    c.eq(k.info, P.KERNEL_INFO, "info bytes")
    c.eq(k.arg, P.KERNEL_ARG, "k_arg bytes")
    c.eq(k.arg, bytes.fromhex("000302030403"), "arg slots 0,2,4 as 8B")
    ws = [int.from_bytes(k.text[i:i + 8], "little")
          for i in range(0, len(k.text), 8)]
    c.eq(len(ws), 64, "padded text 128B = 64 words")
    c.eq(P.check_words(ws), [], "check_words issues")

    # prologue exact copyKernel 0:15 (word15 branch is label-resolved)
    c.eq(ws[:15], P.A.COPY_KERNEL_WORDS[:15], "prologue 0:15")
    c.eq(op_of(ws[15]), 0xD44, "word15 d44")
    c.eq(b4_of(ws[15]), 0x02, "word15 d44/02")
    c.eq(low_of(ws[15]) & 0xFFFFFF, 0x1E, "d44 early_exit displacement +30")
    # bindings A slot0, C slot2
    c.eq(ws[16], P.A.word(0xC00, 0x50, low=0x800, reg=16), "A c00/50")
    c.eq(ws[17], P.A.word(0xC00, 0x20, low=0x20800, reg=0), "A c00/20")
    c.eq(ws[18], P.A.word(0xC00, 0x50, low=0x802, reg=16), "C c00/50")
    c.eq(ws[19], P.A.word(0xC00, 0x20, low=0x20802, reg=2), "C c00/20")
    # TMA body start marker + loop words
    c.eq(ws[28], P.D4C06_WORD, "d4c/06 body-start marker idx28")
    c.eq(op_of(ws[29]), 0xA00, "a00 idx29")
    c.eq(b4_of(ws[29]), 0x00, "a00 f32 b4")
    c.eq(low_of(ws[29]), 0x04104000, "a00 low (T=4 offset v4)")
    c.eq(P.A.reg_of(ws[29]), 0x01, "a00 data reg v1")
    c.eq(op_of(ws[30]), 0xD60, "load sync d60")
    c.eq(b4_of(ws[30]), 0x01, "load sync b4=1")
    c.eq((ws[30] >> 40) & 0xF, 4, "load sync b5l=4")
    c.eq(ws[32], P.A.sync(), "ALU->store sync d60/01 b5l=1")
    c.eq(op_of(ws[33]), 0x702, "movi_v v11=0")
    c.eq(op_of(ws[34]), 0x602, "v0=C offset ALU")
    c.eq(low_of(ws[34]), 0x0000B105, "v0=v5+v11")
    c.eq(op_of(ws[35]), 0xA20, "a20 idx35")
    c.eq(low_of(ws[35]), 0x04100000, "a20 low C offset v0")
    c.eq(P.A.reg_of(ws[35]), 0x01, "a20 data reg v1")
    c.eq(op_of(ws[36]), 0x602, "advance A")
    c.eq(low_of(ws[36]), 0x0000C104, "v4=v4+v12")
    c.eq(op_of(ws[37]), 0x602, "advance C")
    c.eq(low_of(ws[37]), 0x0000C105, "v5=v5+v12")
    c.eq(op_of(ws[38]), 0xD20, "tail movi_s_short s12")
    c.eq(op_of(ws[39]), 0xD20, "tail movi_s_short s13")
    c.eq(op_of(ws[40]), 0xD02, "d02/13 update")
    c.eq(b4_of(ws[40]), 0x13, "d02/13 b4")
    c.eq(low_of(ws[40]), 0xC004, "d02/13 0xc004")
    c.eq(op_of(ws[41]), 0xD4C, "d4c backedge")
    c.eq(b4_of(ws[41]), 0x02, "d4c/02")
    c.eq(low_of(ws[41]) & 0xFFFFF, 0xFFFF4, "backedge -12 -> idx29")
    # post-loop sync7/sync3 + epilogue exit
    c.eq((ws[42], op_of(ws[42]), (ws[42] >> 40) & 0xF), (P.A.sync(1, 0, 0, 7), 0xD60, 7),
         "SYNC7")
    c.eq((ws[43], op_of(ws[43]), b4_of(ws[43])), (P.A.sync(2, 0, 0, 3), 0xD60, 0x02),
         "SYNC3")
    c.eq(ws[44], P.D4C06_WORD, "d4c/06 body-end marker idx44")
    c.eq(ws[45], P.A.s_alu(0xD00, 0x21, 0x80F7, b6l=0xF, b5h=7), "d00/21 epilogue")
    c.eq(ws[46], P.A.EXIT_WORD, "EXIT")
    c.eq(ws[47:], [P.A.NOP_WORD] * 17, "padding NOP")
    # forbidden forms absent
    for i, w in enumerate(ws):
        c.ok(op_of(w) != 0xF00, "no f00 @%d" % i)
        c.ok(not (op_of(w) == 0xD02 and b4_of(w) == 0x06), "no d02/06 @%d" % i)
    c.eq(sum(1 for w in ws if w == P.D4C06_WORD), 2, "exactly two d4c/06 markers")
    # exactly 1 a00, 1 a20; exactly 2 c00/50 and 2 c00/20
    ops = [op_of(w) for w in ws]
    c.eq(ops.count(0xA00), 1, "single a00")
    c.eq(ops.count(0xA20), 1, "single a20")
    c.eq((ops.count(0xC00), sum(1 for w in ws if op_of(w) == 0xC00 and b4_of(w) == 0x50)),
         (4, 2), "two c00 binding pairs")
    return ws


def test_semantics(c):
    elfb, meta = P.build_elf()
    for count in (2, 3):
        x = P.make_input(count=count)
        y, ws = P.interpret_elf(elfb, count, x)
        ref = (x + np.float32(1.0)).astype(np.float32)
        c.eq(y.dtype, np.float32, "sim dtype count=%d" % count)
        c.ok(np.array_equal(y, ref), "bit-exact x+1 count=%d" % count)
        c.ok(np.array_equal(y, P.simulate(x, count)), "simulate same count=%d" % count)
        c.eq(y.shape, (count, P.DEFAULT_WIDTH), "shape count=%d" % count)
    # determinism of make_input
    c.ok(np.array_equal(P.make_input(2), P.make_input(2)), "make_input deterministic")
    # window overflow is rejected by model (A fails at r=4 for stride 2048)
    try:
        P.simulate(P.make_input(5), 5)
        c.ok(False, "count=5 should overflow window")
    except P.TmaLoopError:
        c.ok(True, "count=5 window overflow rejected")
    # tampered ELF/words rejected
    ws = P.build_words()
    bad = list(ws)
    bad[29] = P.A.word(0xA00, 0x30, 0x01106000, reg=1)  # wrong dtype/low
    c.ok(any("a00" in x for x in P.check_words(bad)), "tampered a00 rejected")
    bad = list(ws)
    bad[46] = P.A.NOP_WORD
    c.ok(any("EXIT" in x for x in P.check_words(bad)), "removed EXIT rejected")
    bad = list(ws)
    bad[15] = P.A.word(0xD44, 0x02, low=0, reg=0xF7)
    c.ok(any("d44" in x for x in P.check_words(bad)), "bad early branch rejected")
    # e.g. injecting d4c/06 rejected
    bad = list(ws)
    bad.insert(43, P.A.word(0xD4C, 0x06, low=0))
    c.ok(any("d4c/06" in x for x in P.check_words(bad)), "d4c/06 rejected")


def test_plan(c):
    plan = P.gen_plan("probe_ProbeTmaLoopF32_9f5e68adb1.elf", count=2)
    c.ok("buf a 4096 zero" in plan and "buf c 4096 zero" in plan, "plan buffers")
    c.ok("node n0 probe_ProbeTmaLoopF32_9f5e68adb1.elf ProbeTmaLoopF32 " in plan, "plan node")
    c.ok("arg=tma:a:3:0:512,2,1:512,2,1,1:512,1,1,1" in plan, "TMA A args")
    c.ok("arg=tma:c:3:1:512,2,1:512,2,1,1:512,1,1,1" in plan, "TMA C args")
    c.ok("arg=u64:2" in plan, "u64 count arg")
    c.ok("block=512 dispatch=1 traversal=0 shared=0x20000" in plan, "launch args")
    c.ok("box=512" not in plan and ",1,1,1" in plan, "box<=512")
    for count in (1, 3, 4):
        p = P.gen_plan("x.elf", count=count)
        c.ok(("512,%d,1" % count) in p and ("arg=u64:%d" % count) in p, "count=%d plan" % count)
    try:
        P.gen_plan("x.elf", count=5)
        c.ok(False, "count=5 plan should be rejected")
    except P.TmaLoopError:
        c.ok(True, "count=5 plan rejected")
    contract = P.TMA_LOOP_CONTRACT
    c.eq(contract["template"], "tma_loop_v1", "contract template")
    c.eq(contract["device_verified"], False, "contract device_verified false")
    c.ok(any("d4c/06" in s for s in contract["forbidden"]), "contract restricts extra d4c/06")
    c.eq(len(contract["tma"]["markers"]), 2, "contract declares two d4c/06 markers")
    c.ok(any("d00/13" not in s for s in contract["forbidden"]), "forbidden list sanity")
    c.ok(not any(s.startswith("#") for s in contract["forbidden"]),
         "forbidden entries are opcodes/directives, not comments")
    c.eq(contract["tma"]["box_max"], 512, "contract box_max 512")
    c.eq(P.WINDOW_C_BASE, 0x2000, "candidate C window 0x2000")
    c.eq(P.DEFAULT_WIDTH, 512, "width 512")


def test_artifacts(c):
    td = tempfile.mkdtemp(prefix="xmnpu_p2tmaloop_")
    try:
        meta = P.write_artifacts(out_dir=td, count=2)
        names = sorted(os.listdir(td))
        c.ok(meta["linux_elf_name"] in names, "elf written")
        c.ok("pl2a_tmaloop.xkg" in names, "plan written")
        c.ok("pl2a_tmaloop.input.bin" in names and "pl2a_tmaloop.expected.bin" in names,
             "io bin written")
        c.eq(os.path.getsize(os.path.join(td, meta["input_file"])), 4096, "input bytes")
        c.eq(os.path.getsize(os.path.join(td, meta["expected_file"])), 4096, "expected bytes")
        xb = open(os.path.join(td, meta["input_file"]), "rb").read()
        yb = open(os.path.join(td, meta["expected_file"]), "rb").read()
        x = np.frombuffer(xb, dtype="<f4").reshape(2, 512)
        y = np.frombuffer(yb, dtype="<f4").reshape(2, 512)
        c.ok(np.array_equal(y, (x + np.float32(1.0)).astype(np.float32)), "artifact io ref")
        elfb = open(os.path.join(td, meta["linux_elf_name"]), "rb").read()
        c.eq(hashlib.sha256(elfb).hexdigest(), EXPECTED_SHA, "artifact sha")
        # deterministic rebuild -> identical bytes
        meta2 = P.write_artifacts(out_dir=td + "_2", count=2)
        c.eq(open(os.path.join(td, "pl2a_tmaloop.xkg")).read(),
             open(os.path.join(td + "_2", "pl2a_tmaloop.xkg")).read(), "deterministic plan")
        m1 = {k: v for k, v in meta.items() if k != "out_dir"}
        m2 = {k: v for k, v in meta2.items() if k != "out_dir"}
        c.eq(m1, m2, "deterministic meta")
        # 2026-12-22 12:18 lead ruling: tma_loop_v1 is frozen fail-closed
        # after the P-L2a device FAIL (C all zero).  The guard now records
        # sha 3bc935fe... in DEVICE_FAILED_ELF_SHA256 and rejects it in
        # every mode; the three known structural findings remain as
        # candidates but are never waived.
        g = os.path.join(HERE, "xmnpu_guard.py")
        if os.path.exists(g):
            rr = subprocess.run([sys.executable, g, "elf", "--lax", "--json",
                                 os.path.join(td, meta["linux_elf_name"])],
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, timeout=60)
            j = json.loads(rr.stdout)
            rep = j["reports"][0]
            c.ok(j["ok"] is False and j["n_errors"] == 1,
                 "guard lax rejects recorded device fail")
            c.eq(j["n_waived"], 0, "guard lax has no waiver")
            codes = [f["code"] for f in rep["findings"]]
            c.eq(sorted(codes), sorted(["ELF_DEVICE_FAIL_RECORDED",
                                        "ISA_CTRL_FORM_UNEXPECTED",
                                        "ISA_CTRL_UNVERIFIED", "ISA_SYNC_UNVERIFIED"]),
                 "guard lax reports device fail plus d4c/06+sync findings")
            msgs = " ".join(f["message"] for f in rep["findings"])
            c.ok("b5l=0x4" in msgs and "0xf0" in msgs,
                 "guard findings identify d60/01 b5l=4")
            c.ok("3bc935fe" in msgs and "device-failure" in msgs,
                 "guard records 3bc935fe as device failure")
            rr2 = subprocess.run([sys.executable, g, "elf", "--json",
                                  os.path.join(td, meta["linux_elf_name"])],
                                 stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                 text=True, timeout=60)
            j2 = json.loads(rr2.stdout)
            c.ok(j2["ok"] is False and j2["n_errors"] == 4,
                 "strict preflight rejects frozen device-fail ELF")
            c.eq(j2["n_waived"], 0, "strict has no reviewed waivers")
            c.eq(sorted(f["code"] for f in j2["reports"][0]["findings"]),
                 sorted(["ELF_DEVICE_FAIL_RECORDED",
                         "ISA_CTRL_FORM_UNEXPECTED", "ISA_CTRL_UNVERIFIED",
                         "ISA_SYNC_UNVERIFIED"]),
                 "strict reports device fail plus all candidate findings")
        return td
    finally:
        shutil.rmtree(td, ignore_errors=True)
        shutil.rmtree(td + "_2", ignore_errors=True)


def main():
    c = Checker()
    print("== P-L2a tma_loop_v1 local checks ==")
    test_structure(c)
    test_semantics(c)
    test_plan(c)
    test_artifacts(c)
    print("passed=%d failed=%d" % (c.passed, len(c.failed)))
    if c.failed:
        for f in c.failed:
            print("FAIL:", f)
        return 1
    print("OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
