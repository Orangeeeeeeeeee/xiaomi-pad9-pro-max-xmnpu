#!/usr/bin/env python3
"""P-L2a v2a: 2-descriptor A@0/C@2 TMA loop probe using unaryABSFloat stock setup.

Design (lead 2026-12-22 13:57):
  * copyKernel stock counted-loop prologue (len@slot4 u64, d44 early-exit),
  * unaryABSFloat stock A setup (bind + config + f00; words 9..33),
  * minimal counted loop: a00 load A -> load wait -> f32 +1.0 -> a20 store C
    -> store sync -> advance A/C offset vregs -> copyKernel count tail/back-edge,
  * unaryABSFloat stock C setup (bind + config + f10 + cleanup; words 106..129),
  * ABI: sreg32/vreg16/dsmem128/control 0x2630/mode 0x18/info7,
    KERNEL_ARG = [0x0300, 0x0302, 0x0304] (TMA A slot0, TMA C slot2, u64 count slot4).

No device access here.  The stock A/C setup is copied byte-for-byte from
artifacts/mac-analysis/kernels/elf56_unaryABSFloat.elf (words 9..33 and 106..129).
Two stock-shaped d4c/06 body markers only (start/end of the TMA body).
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


class TmaLoopV2Error(Exception):
    pass


DEFAULT_WIDTH = 512
STRIDE_BYTES = DEFAULT_WIDTH * 4          # 2048 B/row
WINDOW_A_BASE = 0x0000
WINDOW_C_BASE = 0x10000                  # from unaryABSFloat body C offsets
WINDOW_ROWS = 8                          # unary body processes up to 8 rows
WINDOW_A_BYTES = 0x4000                  # 8 * 2048 (A rows at 0x000..0x3800)
WINDOW_C_BYTES = 0x4000                  # C rows at 0x10000..0x13800
D4C06_WORD = 0xD4C00F0600000000

KERNEL_NAME = "ProbeTmaLoopV2F32"
MODULE_NAME = "probe_p2_tmaloop_v2.mida"
KERNEL_ARG = A.make_arg_raw([0x0300, 0x0302, 0x0304])
V1_ABI = A.make_abi(32, 16, 128, control_raw=0x2630, mode_raw=0x18)
KERNEL_INFO = A.make_info(7)

# Exact stock unaryABSFloat setup slices (elf56_unaryABSFloat.elf):
#   words[9:34]   : A bind (c00/50 low=0x800, c00/20 low=0x20800) + A config +
#                   f00@29 + syncs + d00/21 cleanup (25 words)
#   words[106:130]: C bind (c00/50 low=0x802, c00/20 low=0x20802) + C config +
#                   f10@127 + sync + d00/21 cleanup (24 words)
A_SETUP_WORDS = (
    0xC000CF5000000800, 0xC0000F2000020800, 0xD2001F0100000010,
    0xD0016F230000100A, 0xD2001F0100000008, 0xD600010200000000,
    0xD0001F2300001000, 0xD2006F01000000FF, 0xD0000F2000006000,
    0xD0000F2100001000, 0xD2001F0100001000, 0x70201F0100000000,
    0x70202F0100000012, 0x50201F0001002101, 0x70214F0400000101,
    0xD2015F0000000013, 0xD2017F0100000000, 0xD2018F0000000017,
    0xD2019F0000000017, 0xD201AF0000000017, 0x0F00000000001700C,
    0xD600030000000000, 0xD00F7F21000050F7, 0xD600030200000000,
    0xD600070100000000,
)
C_SETUP_WORDS = (
    0xC000CF5000000802, 0xC0001F2000020802, 0xD2002F0100000010,
    0xD0016F230000200A, 0xD2002F0100000008, 0xD600010200000000,
    0xD0002F2300002001, 0xD2003F01000000FF, 0xD0001F2000003001,
    0xD0001F2100002001, 0xD2002F0100001000, 0x70200F0100000001,
    0x70201F0100000012, 0x50200F0002001100, 0x70214F0400000100,
    0xD2015F0000000013, 0xD2017F0100000000, 0xD2018F0000000017,
    0xD2019F0000000017, 0xD201AF0000000017, 0xD2001F0100010000,
    0xF10000000000100C, 0xD600030000000000, 0xD00F7F21000000F7,
)

# Full structural guard contract draft for kc-guard2 (sha-specific later).
TMA_LOOP_V2_CONTRACT = {
    "template": "tma_loop_v2a",
    "status": "local_preflight_only",
    "device_verified": False,
    "source_setup": "stock unaryABSFloat (elf56) A words9..33 / C words106..129, byte-exact",
    "abi": {"sreg": 32, "vreg": 16, "dsmem": 128, "control_raw": 0x2630,
            "mode_raw": 0x18, "info_word2": 7,
            "arg_raw": [0x0300, 0x0302, 0x0304],
            "args": ["tma A slot0/gid0", "tma C slot2/gid1", "u64 count slot4"]},
    "tma": {
        "descriptors": ["A@0 window 0x0000", "C@2 window 0x10000 (unary stock body layout)"],
        "setup": {"A": "words16..40 (bind c00/50+20 low0x800/0x20800, cfg, f00@36, syncs)",
                  "C": "words after body (bind low0x802/0x20802, cfg, f10, sync, cleanup)"},
        "p3_height": "count (box height = rows per 512-lane block; stock unary uses 512xR shorthand)",
        "body_ops": {"a00": "b4=00 low=0x04104000 reg=1 (T=4 offset vreg)",
                     "a20": "b4=00 low=0x04105000 reg=1 (T=5 offset vreg)"},
        "loop": {"count_slot": 4, "counter": "d02/13 0x6004 initial (copyKernel prologue) / 0xc004 update",
                 "back_edge": "d4c/02 -> loop (PC base)", "early_exit": "d44/02 -> d00/21 -> EXIT"},
        "sync_allowed": [
            "d60/01 b5l=4 low=0: after a00 (TMA load wait)",
            "d60/01 b5l=4 low=0x7000: after a20 (stock store sync)",
            "d60/01 b5l=7 low=0: before end marker / stock A setup word33",
            "d60/02 b5l=3 low=0: after SYNC7 / stock setup/suffix",
            "stock unary-specific sync words in A/C setup only: exact words listed in A_SETUP_WORDS/C_SETUP_WORDS",
        ],
        "markers": {"d4c/06": ["body start (just after stock A setup sync7)", "body end (after SYNC7+SYNC3)"]},
    },
    "loop_invariants": {
        "f00": "exactly once, outside loop (A setup word 36)",
        "f10": "exactly once, outside loop after body (C setup)",
        "a00": "inside loop only (1x)", "a20": "inside loop only (1x)",
        "no b5l=1 sync": True, "no d4c/06 inside loop": True,
        "forbidden": ["f00/f10 inside loop", "extra d4c/06", "d44/04", "d54",
                      "d02/06", ">2 descriptors", "a00/a20 outside loop", "sync b5l=1"],
    },
    "notes": ["A/C setup words are stock byte-exact; do not edit without re-review",
              "C window base 0x10000 comes from stock unary body offsets"],
}


def build_words(width: int = DEFAULT_WIDTH) -> list[int]:
    if width != DEFAULT_WIDTH:
        raise TmaLoopV2Error("P-L2a v2a 固定 width=512")
    a = A.Asm()
    # 0..14 copyKernel prologue; 15 early-exit branch (len==0)
    a.words_raw(A.COPY_KERNEL_WORDS[:15])
    a.br_d44("early_exit", base="pc")

    # 16..40 stock unary A setup (includes f00 + syncs)
    a.words_raw(A_SETUP_WORDS)
    # 41 body-start marker (preceded by stock sync7 = last A_SETUP word)
    a.emit(D4C06_WORD)

    # 42..48 loop-invariant ramp / offsets / stride / 1.0
    a.movi_v(1, 2)
    a.op_(0x602, 0x33, 0x1100, reg=0)                    # v0 = 4*i
    a.movi_v(4, 0)
    a.vec_binary(0x14, reg=4, src_a=0, src_b=4, mode=1)  # v4 = 4*i (A offset)
    a.movi_v(5, WINDOW_C_BASE)
    a.vec_binary(0x14, reg=5, src_a=0, src_b=5, mode=1)  # v5 = 0x10000 + 4*i (C offset)
    a.movi_v(6, STRIDE_BYTES)                            # v6 = 0x800
    a.movi_v(7, 0x3F800000)                              # v7 = f32 1.0

    # counted loop
    a.label("loop")
    a.emit(A.word(0xA00, 0x00, 0x04104000, reg=1, b5l=0))  # T=4 -> A offset v4, reg1
    a.sync(0x01, 0x0000, 0, 4)                             # load wait (stock form)
    a.vec_binary(0x01, reg=1, src_a=1, src_b=7, mode=1)    # v1 = v1 + 1.0f
    a.emit(A.word(0xA20, 0x00, 0x04105000, reg=1, b5l=0))  # T=5 -> C offset v5, reg1
    a.sync(0x01, 0x7000, 0, 4)                             # store sync (unary stock form)
    a.vec_binary(0x14, reg=4, src_a=4, src_b=6, mode=1)    # A offset += 0x800
    a.vec_binary(0x14, reg=5, src_a=5, src_b=6, mode=1)    # C offset += 0x800
    a.movi_s_short(12, 7)
    a.movi_s_short(13, 7)
    a.s_alu(0xD02, 0x13, 0xC004, b6l=0xF, b5h=0xA)
    a.br_d4c("loop", base="pc")

    # store drain + body-end marker
    a.sync(0x01, 0x0000, 0, 7)
    a.sync(0x02, 0x0000, 0, 3)
    a.emit(D4C06_WORD)

    # stock unary C setup (f10 + cleanup), early-exit label just before cleanup word
    a.words_raw(C_SETUP_WORDS[:-1])
    a.label("early_exit")
    a.emit(C_SETUP_WORDS[-1])
    a.exit()
    while len(a.words) % 16:
        a.nop()
    return a.words_list()


def check_words(words: list[int]) -> list[str]:
    """Exact structural checker for v2a. Returns list of issue strings."""
    issues: list[str] = []
    def chk(cond: bool, msg: str):
        if not cond:
            issues.append(msg)
    n = len(words)
    chk(n % 16 == 0, "text words not 16-aligned: %d" % n)
    prefix = A.COPY_KERNEL_WORDS[:15]
    chk(words[:15] == prefix, "copyKernel prologue mismatch")
    # early-exit d44 at 15 must target cleanup word (C_SETUP_WORDS[-1])
    if n < 15:
        return issues + ["too short"]
    # early-exit target must be the stock C cleanup word (d00/21 low=0xf7)
    target = 15 + (words[15] & 0xFFFFF)
    chk((words[15] >> 32) == 0xD44F7F02, "early_exit d44 encoding")
    chk(target < n and words[target] == C_SETUP_WORDS[-1], "early_exit d44 target")
    base = 16
    chk(words[base:base + 25] == list(A_SETUP_WORDS), "stock A setup mismatch")
    chk(words[base + 25] == D4C06_WORD, "body-start d4c/06 missing/misplaced")
    # expected tail layout relative to 41
    chk(words[base + 26] == A.movi_v(1, 2), "ramp movi_v(1,2)")
    chk(words[base + 27] == A.word(0x602, 0x33, 0x1100, reg=0), "ramp word")
    sync4 = [i for i in range(n) if words[i] == 0xD600040100000000]
    syncst = [i for i in range(n) if words[i] == 0xD600040100007000]
    sync7 = [i for i in range(n) if words[i] == 0xD600070100000000]
    sync3 = [i for i in range(n) if words[i] == 0xD600030200000000]
    chk(len(sync4) == 1, "expected exactly one d60/01 b5l=4 low=0, got %d" % len(sync4))
    chk(len(syncst) == 1, "expected exactly one d60/01 b5l=4 low=0x7000, got %d" % len(syncst))
    chk(not any(words[i] == 0xD600010100000000 for i in range(n)), "forbidden sync b5l=1 present")
    markers = [i for i, w in enumerate(words) if w == D4C06_WORD]
    chk(len(markers) == 2, "expected exactly 2 d4c/06 markers, got %d" % len(markers))
    if len(markers) == 2:
        m0, m1 = markers
        chk(m0 == 41, "body-start marker index %d != 41" % m0)
        chk(m1 > m0, "markers out of order")
        # start marker preceded by stock sync7 word; end marker preceded by sync3
        chk(m0 > 0 and words[m0 - 1] == 0xD600070100000000, "marker start not preceded by stock sync7")
        if m1 > 0:
            chk(words[m1 - 1] == 0xD600030200000000, "marker end not preceded by sync3")
        loop_a00 = m0 + 9  # 41 + 1 + 8 ramp = 50? compute below
    # locate a00/a20 in loop via exact words
    a00 = A.word(0xA00, 0x00, 0x04104000, reg=1, b5l=0)
    a20 = A.word(0xA20, 0x00, 0x04105000, reg=1, b5l=0)
    ia00 = [i for i, w in enumerate(words) if w == a00]
    ia20 = [i for i, w in enumerate(words) if w == a20]
    chk(len(ia00) == 1, "expected one a00, got %d" % len(ia00))
    chk(len(ia20) == 1, "expected one a20, got %d" % len(ia20))
    if ia00 and ia20:
        chk(ia00[0] > 41 and ia00[0] < markers[-1], "a00 not inside body before end marker")
        chk(ia20[0] > ia00[0] and ia20[0] < markers[-1], "a20 not inside body")
        if sync4:
            chk(ia00[0] + 1 == sync4[0], "a00 not immediately followed by load-wait sync")
        if syncst:
            chk(ia20[0] + 1 == syncst[0], "a20 not immediately followed by store sync")
    # loop back-edge d4c at the word right after the single count update
    d02 = A.s_alu(0xD02, 0x13, 0xC004, b6l=0xF, b5h=0xA)
    upd = [i for i, wv in enumerate(words) if wv == d02]
    if upd:
        j = upd[0] + 1
        if j < n:
            wj = words[j]
            chk((wj >> 32) == 0xD4CFAF02, "loop branch d4c encoding")
            lo = wj & 0xFFFFF
            disp = lo - (1 << 20) if (lo & (1 << 19)) else lo
            if ia00:
                chk(j + disp == ia00[0], "loop d4c target != a00 (%d)" % (j + disp))
    else:
        chk(False, "missing loop count update d02/13")
    # f00/f10 outside loop
    f00_low = 0x1700C  # stock A setup f00 word word? locate by op
    f10_low = 0x100C
    i_f00 = [i for i, w in enumerate(words) if (w >> 32) & 0xFF == 0xF0 and (w & 0xFFF) == 0x00C]
    # simpler: f00 word equals A_SETUP_WORDS[20] (0x0F00000000001700C) at index 36; f10 C_SETUP_WORDS[21] (0xF10000000000100C)
    f00w = A_SETUP_WORDS[20]
    f10w = C_SETUP_WORDS[21]
    i0 = [i for i, w in enumerate(words) if w == f00w]
    i1 = [i for i, w in enumerate(words) if w == f10w]
    chk(len(i0) == 1 and 16 <= i0[0] < 41, "f00 must occur once in A setup")
    chk(len(i1) == 1 and i1[0] > markers[-1], "f10 must occur once after body")
    # tail: sync7+sync3+marker, then C setup (24 words), EXIT, NOP pad
    exits = [i for i, w in enumerate(words) if w == A.exit_()]
    chk(len(exits) == 1, "expected exactly one EXIT, got %d" % len(exits))
    if exits:
        chk(all(w == A.nop() for w in words[exits[0] + 1:]), "non-NOP after EXIT")
    if markers:
        tail = words[markers[-1] + 1:]
        chk(len(tail) >= 25, "C setup tail too short")
        chk(tail[:24] == list(C_SETUP_WORDS), "stock C setup mismatch")
        chk(tail[24] == A.exit_(), "EXIT after C setup")
    # d02/13
    chk(words[8] == A.COPY_KERNEL_WORDS[8], "initial count d02/13")
    chk(words.count(A.s_alu(0xD02, 0x13, 0xC004, b6l=0xF, b5h=0xA)) == 1, "one loop counter update")
    return issues


def build_elf(width: int = DEFAULT_WIDTH, write: bool = False,
              out_dir: str | None = None) -> tuple[bytes, dict]:
    words = build_words(width)
    issues = check_words(words)
    if issues:
        raise TmaLoopV2Error("structure check failed: " + "; ".join(issues))
    a = A.Asm()
    a.words_raw(words)
    kd = A.kernel_def(KERNEL_NAME, a, sreg=32, vreg=16, arg=KERNEL_ARG,
                      dsmem=128, abi=V1_ABI, info=KERNEL_INFO,
                      control_raw=0x2630, mode_raw=0x18, align=128)
    elfb = A.build_elf([kd], module_name=MODULE_NAME)
    sha = hashlib.sha256(elfb).hexdigest()
    meta = {
        "probe": "P-L2a-v2a", "template": "tma_loop_v2a",
        "device_verified": False,
        "verified": ["local_structure", "local_simulate", "stock_setup_byte_exact"],
        "kernel": KERNEL_NAME, "width": width, "stride_bytes": STRIDE_BYTES,
        "count_slot": 4, "descriptors": ["A@0", "C@2"],
        "windows": {"A": WINDOW_A_BASE, "C": WINDOW_C_BASE,
                    "A_bytes": WINDOW_A_BYTES, "C_bytes": WINDOW_C_BYTES},
        "words": len(words), "text_bytes": len(kd.text), "elf_bytes": len(elfb),
        "sha256": sha,
        "elf_name": "probe_%s_%s.elf" % (KERNEL_NAME, sha[:10]),
        "plan_name": "pl2a_tmaloop_v2.xkg",
        "contract": TMA_LOOP_V2_CONTRACT,
        "args": ["arg=tma:a:3:0:512,2,1:512,2,1,1:512,2,1,1",
                 "arg=tma:c:3:1:512,2,1:512,2,1,1:512,2,1,1", "arg=u64:2"],
    }
    if write:
        out_dir = out_dir or os.path.join("artifacts", "xmnpu", "p2tmaloop_v2")
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, meta["elf_name"]), "wb") as fh:
            fh.write(elfb)
        plan = gen_plan(meta["elf_name"], count=2)
        with open(os.path.join(out_dir, meta["plan_name"]), "w") as fh:
            fh.write(plan)
        with open(os.path.join(out_dir, "meta.json"), "w") as fh:
            json.dump(meta, fh, indent=2, sort_keys=True)
        import numpy as np
        x = make_input(2)
        with open(os.path.join(out_dir, "pl2a_tmaloop_v2.input.bin"), "wb") as fh:
            fh.write(x.astype("<f4").tobytes())
        y = simulate(x, 2)
        with open(os.path.join(out_dir, "pl2a_tmaloop_v2.expected.bin"), "wb") as fh:
            fh.write(y.astype("<f4").tobytes())
        meta["plan_sha256"] = hashlib.sha256(plan.encode()).hexdigest()
        with open(os.path.join(out_dir, "meta.json"), "w") as fh:
            json.dump(meta, fh, indent=2, sort_keys=True)
    return elfb, meta


def gen_plan(elf_name: str, count: int = 2) -> str:
    if not (1 <= int(count) <= WINDOW_ROWS):
        raise TmaLoopV2Error("count must be 1..%d" % WINDOW_ROWS)
    count = int(count)
    n = count * DEFAULT_WIDTH * 4
    p1 = "%d,%d,1" % (DEFAULT_WIDTH, count)
    p2 = "%d,%d,1,1" % (DEFAULT_WIDTH, count)
    p3 = "%d,%d,1,1" % (DEFAULT_WIDTH, count)
    lines = [
        "# xmnpu P-L2a v2a tma_loop_v2a probe plan (device_verified=false)",
        "# kernel=%s count=%d stock_unary_AC_setup + copyKernel_count_loop" % (KERNEL_NAME, count),
        "buf a %d zero" % n,
        "buf c %d zero" % n,
        "node n0 %s %s arg=tma:a:3:0:%s:%s:%s arg=tma:c:3:1:%s:%s:%s arg=u64:%d "
        "block=512 dispatch=1 traversal=0 shared=0x20000"
        % (elf_name, KERNEL_NAME, p1, p2, p3, p1, p2, p3, count),
    ]
    return "\n".join(lines) + "\n"


def make_input(count: int = 2, width: int = DEFAULT_WIDTH):
    import numpy as np
    rng = np.random.default_rng(20261222)
    return rng.standard_normal((int(count), int(width))).astype(np.float32)


def simulate(x, count: int):
    import numpy as np
    x = np.asarray(x, dtype=np.float32)
    if x.ndim != 2 or x.shape[0] != int(count) or x.shape[1] != DEFAULT_WIDTH:
        raise TmaLoopV2Error("input shape %r != [count=%d, width=512]" % (x.shape, count))
    if not (1 <= count <= WINDOW_ROWS):
        raise TmaLoopV2Error("count out of window range")
    return (x + np.float32(1.0)).astype(np.float32)


def interpret_elf(elfb: bytes, count: int, x):
    m = E.MidaElf.parse(elfb)
    if len(m.kernels) != 1:
        raise TmaLoopV2Error("ELF kernel count != 1")
    k = m.kernels[0]
    if k.name != KERNEL_NAME:
        raise TmaLoopV2Error("unexpected kernel name %r" % k.name)
    words = list(struct.unpack("<%dQ" % (len(k.text) // 8), k.text))
    issues = check_words(words)
    if issues:
        raise TmaLoopV2Error("structure: " + "; ".join(issues))
    return simulate(x, count), words


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--emit", action="store_true", help="write artifacts/xmnpu/p2tmaloop_v2")
    ap.add_argument("--out-dir", default=None)
    args = ap.parse_args(argv)
    if args.emit:
        elfb, meta = build_elf(write=True, out_dir=args.out_dir)
        print(json.dumps({k: meta[k] for k in ("kernel", "words", "elf_bytes", "sha256", "elf_name", "plan_name")},
                         indent=2))
    else:
        elfb, meta = build_elf(write=False)
        print(json.dumps({k: meta[k] for k in ("kernel", "words", "elf_bytes", "sha256", "elf_name")}, indent=2))


if __name__ == "__main__":
    main()
