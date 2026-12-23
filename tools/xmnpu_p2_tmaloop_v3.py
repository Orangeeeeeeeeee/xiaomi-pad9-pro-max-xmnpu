#!/usr/bin/env python3
"""P-L2a v3a: 2-descriptor A@0/C@2 TMA counted loop using the STOCK unary prologue.

Why v3 (root-cause driven, see notes/xmnpu-p2-tmaloop-v3.md):
  v2a mixed the copyKernel prologue (which writes s10 = -1 for its branch
  chain) with the stock unary A/C descriptor setup (d00/23 ... 0x100a/0x200a,
  which read s10).  v3 keeps the stock unary prologue words 0..7 untouched
  (s10 remains at the hardware default that stock unary relies on), replaces
  the unary early-exit d44 (word 8) with the counted-loop initial count read
  `d02/13 s250,[0x6004]` (word4/5 must still be the u64 count), and reuses
  the byte-exact stock unary A/C setups.  A/C sync uses the stock unary
  low=0x7000 form around a00/a20.
"""
from __future__ import annotations

import hashlib
import json
import os
import struct
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import xmnpu_asm as A  # noqa: E402
import xmnpu_elf as E  # noqa: E402
from xmnpu_p2_tmaloop_v2 import (  # noqa: E402
    A_SETUP_WORDS, C_SETUP_WORDS, D4C06_WORD, DEFAULT_WIDTH, STRIDE_BYTES,
    WINDOW_A_BASE, WINDOW_C_BASE, WINDOW_ROWS, WINDOW_A_BYTES, WINDOW_C_BYTES,
)


class TmaLoopV3Error(Exception):
    pass


KERNEL_NAME = "ProbeTmaLoopV3F32"
MODULE_NAME = "probe_p2_tmaloop_v3.mida"
KERNEL_ARG = A.make_arg_raw([0x0300, 0x0302, 0x0304])
V3_ABI = A.make_abi(28, 10, 128, control_raw=0x2620, mode_raw=0x18)
KERNEL_INFO = A.make_info(7)

# exact stock unaryABSFloat prologue words 0..7 (w8 was the d44 early exit)
UNARY_PROLOGUE_WORDS = (
    0x70000F1000000008, 0x70201F0200000FFF,
    0x6020013000001100, 0x70201F0200000000,
    0x60204F2000001100, 0xD2005F00000000F7,
    0xD000602000004005, 0xD20F7F0000000006,
)
# copyKernel word8: d02/13 s250,[0x6004] initial u64 count read
COUNT_READ_WORD = 0xD02FAF1300006004

STOCK_UNARY_ELF = os.path.join("artifacts", "mac-analysis", "kernels",
                               "elf56_unaryABSFloat.elf")


def build_words(width: int = DEFAULT_WIDTH) -> list[int]:
    if width != DEFAULT_WIDTH:
        raise TmaLoopV3Error("P-L2a v3a 固定 width=512")
    a = A.Asm()
    a.words_raw(UNARY_PROLOGUE_WORDS)       # 0..7 stock unary prologue (no s10 write)
    a.emit(COUNT_READ_WORD)                 # 8 count read (replaces unary d44)
    a.words_raw(A_SETUP_WORDS)              # 9..33 stock unary A setup
    a.emit(D4C06_WORD)                      # 34 body start

    a.movi_v(1, 2)                          # 35 ramp init
    a.op_(0x602, 0x33, 0x1100, reg=0)       # 36 v0 = 4*i
    a.movi_v(4, 0)
    a.vec_binary(0x14, reg=4, src_a=0, src_b=4, mode=1)   # 38 v4 = 4*i A offset
    a.movi_v(5, WINDOW_C_BASE)
    a.vec_binary(0x14, reg=5, src_a=0, src_b=5, mode=1)   # 40 v5 = 0x10000+4*i C offset
    a.movi_v(6, STRIDE_BYTES)               # 41 v6 = 0x800
    a.movi_v(7, 0x3F800000)                 # 42 v7 = 1.0f

    a.label("loop")                         # 43
    a.emit(A.word(0xA00, 0x00, 0x04104000, reg=1, b5l=0))
    a.sync(0x01, 0x7000, 0, 4)             # stock unary low=0x7000 wait
    a.vec_binary(0x01, reg=1, src_a=1, src_b=7, mode=1)
    a.emit(A.word(0xA20, 0x00, 0x04105000, reg=1, b5l=0))
    a.sync(0x01, 0x7000, 0, 4)             # stock unary store sync low=0x7000
    a.vec_binary(0x14, reg=4, src_a=4, src_b=6, mode=1)
    a.vec_binary(0x14, reg=5, src_a=5, src_b=6, mode=1)
    a.movi_s_short(12, 7)
    a.movi_s_short(13, 7)
    a.s_alu(0xD02, 0x13, 0xC004, b6l=0xF, b5h=0xA)
    a.br_d4c("loop", base="pc")

    a.sync(0x01, 0x0000, 0, 7)
    a.sync(0x02, 0x0000, 0, 3)
    a.emit(D4C06_WORD)
    a.words_raw(C_SETUP_WORDS)
    a.exit()
    while len(a.words) % 16:
        a.nop()
    return a.words_list()


def check_words(words: list[int]) -> list[str]:
    issues: list[str] = []

    def chk(cond: bool, msg: str):
        if not cond:
            issues.append(msg)

    n = len(words)
    chk(n % 16 == 0, "text words not 16-aligned: %d" % n)
    if n < 60:
        return issues + ["too short"]
    chk(tuple(words[:8]) == UNARY_PROLOGUE_WORDS, "stock unary prologue mismatch")
    chk(words[8] == COUNT_READ_WORD, "count read word mismatch")
    chk(words[9:34] == list(A_SETUP_WORDS), "stock unary A setup mismatch")
    chk(words[34] == D4C06_WORD, "body-start marker not at 34")
    chk(words[35] == A.movi_v(1, 2), "ramp movi_v")
    chk(words[36] == A.word(0x602, 0x33, 0x1100, reg=0), "ramp shift word")
    a00 = A.word(0xA00, 0x00, 0x04104000, reg=1, b5l=0)
    a20 = A.word(0xA20, 0x00, 0x04105000, reg=1, b5l=0)
    ia = [i for i, w in enumerate(words) if w == a00]
    ib = [i for i, w in enumerate(words) if w == a20]
    chk(len(ia) == 1 and len(ib) == 1, "a00/a20 counts != 1")
    markers = [i for i, w in enumerate(words) if w == D4C06_WORD]
    chk(len(markers) == 2 and markers[0] == 34, "markers must be 2 with start at 34")
    sync4 = [i for i, w in enumerate(words) if w == 0xD600040100007000]
    chk(not any(w == 0xD600040100000000 for w in words), "forbidden low=0 wait sync present")
    chk(not any(w == 0xD600010100000000 for w in words), "forbidden sync b5l=1 present")
    if ia and ib:
        chk(ia[0] == 43, "a00 index %d != 43" % ia[0])
        chk(ib[0] == 46, "a20 index %d != 46" % ib[0])
        chk(n > 53, "loop body truncated")
        if n > 53:
            chk(words[45] == 0x60201F0100007101, "loop f32 add word")
            chk(words[48] == 0x60204F1400006104, "loop v4 advance word")
            chk(words[49] == 0x60205F1400006105, "loop v5 advance word")
            chk(words[50] == 0xD200CF0000000007 and words[51] == 0xD200DF0000000007,
                "loop s12/s13 reset words")
        chk(len(sync4) >= 2, "expected low=0x7000 syncs around a00/a20")
        if len(sync4) >= 2:
            chk(ia[0] + 1 == sync4[0], "load wait sync position")
            chk(ib[0] + 1 == sync4[1], "store wait sync position")
    # loop back edge
    d02 = A.s_alu(0xD02, 0x13, 0xC004, b6l=0xF, b5h=0xA)
    upd = [i for i, w in enumerate(words) if w == d02]
    chk(len(upd) == 1, "expected one loop count update")
    if upd:
        j = upd[0] + 1
        if j < n:
            lo = words[j] & 0xFFFFF
            disp = lo - (1 << 20) if lo & (1 << 19) else lo
            chk((words[j] >> 32) == 0xD4CFAF02 and j + disp == 43,
                "loop d4c target/encoding")
    # markers/sync tail/C setup/EXIT
    if len(markers) == 2:
        m0, m1 = markers
        chk(words[m0 - 1] == 0xD600070100000000, "start marker not preceded by sync7")
        chk(words[m1 - 1] == 0xD600030200000000, "end marker not preceded by sync3")
        tail = words[m1 + 1:]
        chk(len(tail) >= 25 and tail[:24] == list(C_SETUP_WORDS), "stock C setup mismatch")
        exits = [i for i, w in enumerate(words) if w == A.exit_()]
        chk(exits == [m1 + 1 + 24], "EXIT wrong")
        if exits:
            chk(all(w == A.nop() for w in words[exits[0] + 1:]), "non-NOP after EXIT")
            chk(words[exits[0] - 1] == C_SETUP_WORDS[-1], "cleanup before EXIT missing")
    # no unary early-exit d44 or any other d44/d54
    chk(not any((w >> 32) in (0xD44F7F02, 0xD54F7F02) for w in words), "unexpected d44/d54")
    return issues


def build_elf(width: int = DEFAULT_WIDTH, write: bool = False,
              out_dir: str | None = None) -> tuple[bytes, dict]:
    words = build_words(width)
    issues = check_words(words)
    if issues:
        raise TmaLoopV3Error("structure check failed: " + "; ".join(issues))
    a = A.Asm()
    a.words_raw(words)
    kd = A.kernel_def(KERNEL_NAME, a, sreg=28, vreg=10, arg=KERNEL_ARG,
                      dsmem=128, abi=V3_ABI, info=KERNEL_INFO,
                      control_raw=0x2620, mode_raw=0x18, align=128)
    elfb = A.build_elf([kd], module_name=MODULE_NAME)
    sha = hashlib.sha256(elfb).hexdigest()
    meta = {
        "probe": "P-L2a-v3a",
        "template": "tma_loop_v3a",
        "device_verified": False,
        "verified": ["local_structure", "local_simulate", "stock_unary_prologue_AC_setup_byte_exact"],
        "kernel": KERNEL_NAME, "width": width, "stride_bytes": STRIDE_BYTES,
        "count_slot": 4, "descriptors": ["A@0", "C@2"],
        "words": len(words), "text_bytes": len(kd.text), "elf_bytes": len(elfb),
        "sha256": sha,
        "elf_name": "probe_%s_%s.elf" % (KERNEL_NAME, sha[:10]),
        "plan_name": "pl2a_tmaloop_v3.xkg",
        "control_plan_name": "pl2a_control_unary.xkg",
        "abi": {"sreg": 28, "vreg": 10, "dsmem": 128, "control_raw": 0x2620,
                "mode_raw": 0x18, "info_word2": 7,
                "arg_raw": [0x0300, 0x0302, 0x0304]},
        "args": ["arg=tma:a:3:0:512,2,1:512,2,1,1:512,2,1,1",
                 "arg=tma:c:3:1:512,2,1:512,2,1,1:512,2,1,1", "arg=u64:2"],
    }
    if write:
        out_dir = out_dir or os.path.join("artifacts", "xmnpu", "p2tmaloop_v3")
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, meta["elf_name"]), "wb") as fh:
            fh.write(elfb)
        plan = gen_plan(meta["elf_name"], count=2)
        with open(os.path.join(out_dir, meta["plan_name"]), "w") as fh:
            fh.write(plan)
        # stock unary control copied byte-for-byte (never modified)
        with open(STOCK_UNARY_ELF, "rb") as fh:
            ctl = fh.read()
        ctl_name = "control_unaryABSFloat.elf"
        with open(os.path.join(out_dir, ctl_name), "wb") as fh:
            fh.write(ctl)
        cplan = gen_control_plan(ctl_name)
        with open(os.path.join(out_dir, meta["control_plan_name"]), "w") as fh:
            fh.write(cplan)
        # inputs/expected
        import numpy as np
        x = make_input(2)
        with open(os.path.join(out_dir, "pl2a_tmaloop_v3.input.bin"), "wb") as fh:
            fh.write(x.astype("<f4").tobytes())
        with open(os.path.join(out_dir, "pl2a_tmaloop_v3.expected.bin"), "wb") as fh:
            fh.write(simulate(x, 2).astype("<f4").tobytes())
        cx = make_control_input(8)
        with open(os.path.join(out_dir, "pl2a_unary.input.bin"), "wb") as fh:
            fh.write(cx.astype("<f4").tobytes())
        with open(os.path.join(out_dir, "pl2a_unary.expected.bin"), "wb") as fh:
            fh.write(np.abs(cx).astype("<f4").tobytes())
        meta.update({
            "control_elf": ctl_name,
            "control_elf_sha256": hashlib.sha256(ctl).hexdigest(),
            "plan_sha256": hashlib.sha256(plan.encode()).hexdigest(),
            "control_plan_sha256": hashlib.sha256(cplan.encode()).hexdigest(),
            "input_sha256": hashlib.sha256(x.astype("<f4").tobytes()).hexdigest(),
            "expected_sha256": hashlib.sha256(simulate(x, 2).astype("<f4").tobytes()).hexdigest(),
        })
        with open(os.path.join(out_dir, "meta.json"), "w") as fh:
            json.dump(meta, fh, indent=2, sort_keys=True)
    return elfb, meta


def gen_plan(elf_name: str, count: int = 2) -> str:
    if not (1 <= int(count) <= WINDOW_ROWS):
        raise TmaLoopV3Error("count must be 1..%d" % WINDOW_ROWS)
    count = int(count)
    n = count * DEFAULT_WIDTH * 4
    p1 = "%d,%d,1" % (DEFAULT_WIDTH, count)
    p2 = "%d,%d,1,1" % (DEFAULT_WIDTH, count)
    p3 = "%d,%d,1,1" % (DEFAULT_WIDTH, count)
    return "\n".join([
        "# xmnpu P-L2a v3a tma_loop_v3a probe plan (device_verified=false)",
        "# stock unaryABSFloat prologue0..7 + count@slot4 loop + stock A/C setup (s10 untouched)",
        "buf a %d zero" % n,
        "buf c %d zero" % n,
        "node n0 %s %s arg=tma:a:3:0:%s:%s:%s arg=tma:c:3:1:%s:%s:%s arg=u64:%d "
        "block=512 dispatch=1 traversal=0 shared=0x20000"
        % (elf_name, KERNEL_NAME, p1, p2, p3, p1, p2, p3, count),
    ]) + "\n"


def gen_control_plan(elf_name: str) -> str:
    n = 8 * DEFAULT_WIDTH * 4
    p1 = "%d,8,1" % DEFAULT_WIDTH
    p2 = "%d,8,1,1" % DEFAULT_WIDTH
    p3 = "%d,8,1,1" % DEFAULT_WIDTH
    return "\n".join([
        "# stock unaryABSFloat control (byte-identical stock ELF, 512x8 f32)",
        "buf ua %d zero" % n,
        "buf uc %d zero" % n,
        "node u0 %s unaryABSFloat arg=tma:ua:3:0:%s:%s:%s arg=tma:uc:3:1:%s:%s:%s "
        "arg=u32:0 arg=u32:0 block=512 dispatch=1 traversal=0 shared=0x20000"
        % (elf_name, p1, p2, p3, p1, p2, p3),
    ]) + "\n"


def make_input(count: int = 2, width: int = DEFAULT_WIDTH):
    import numpy as np
    rng = np.random.default_rng(20261222)
    return rng.standard_normal((int(count), int(width))).astype(np.float32)


def make_control_input(rows: int = 8, width: int = DEFAULT_WIDTH):
    import numpy as np
    rng = np.random.default_rng(20261223)
    x = rng.standard_normal((int(rows), int(width))).astype(np.float32)
    x[:, :64] = -x[:, :64]
    return x


def simulate(x, count: int):
    import numpy as np
    x = np.asarray(x, dtype=np.float32)
    if x.ndim != 2 or x.shape[0] != int(count) or x.shape[1] != DEFAULT_WIDTH:
        raise TmaLoopV3Error("input shape %r != [count=%d, width=512]" % (x.shape, count))
    if not (1 <= int(count) <= WINDOW_ROWS):
        raise TmaLoopV3Error("count out of window range")
    return (x + np.float32(1.0)).astype(np.float32)


def interpret_elf(elfb: bytes, count: int, x):
    m = E.MidaElf.parse(elfb)
    if len(m.kernels) != 1:
        raise TmaLoopV3Error("ELF kernel count != 1")
    k = m.kernels[0]
    if k.name != KERNEL_NAME:
        raise TmaLoopV3Error("unexpected kernel name %r" % k.name)
    words = list(struct.unpack("<%dQ" % (len(k.text) // 8), k.text))
    issues = check_words(words)
    if issues:
        raise TmaLoopV3Error("structure: " + "; ".join(issues))
    return simulate(x, count), words


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--emit", action="store_true")
    ap.add_argument("--out-dir", default=None)
    args = ap.parse_args(argv)
    elfb, meta = build_elf(write=bool(args.emit), out_dir=args.out_dir)
    keys = ["kernel", "words", "elf_bytes", "sha256", "elf_name", "plan_name"]
    if args.emit:
        keys += ["plan_sha256", "control_elf_sha256", "control_plan_sha256"]
    print(json.dumps({k: meta[k] for k in keys}, indent=2))


if __name__ == "__main__":
    main()
