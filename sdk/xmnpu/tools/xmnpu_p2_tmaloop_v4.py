#!/usr/bin/env python3
"""P-L2a v4: root-cause isolating TMA counted-loop probes (OFFLINE ONLY).

Motivation (task-102; notes/xmnpu-p2-tmaloop-v3.md §8, v3 audit):
  v3a (stock unary prologue + count loop + unary A/C setup, P3 rows=2)
  failed on device with StreamSync=14 / DeviceSync=14 (12.070 ms, no output),
  while the stock unaryABSFloat control (512x8, args A/C + u32 + u32) PASSED.
  v2a (copyKernel prologue s10=-1 + same loop geometry) returned rc0 but wrote
  only zeros.  v3a differs from stock in at least three unverified ways:
    (1) it omits the stock post-body cleanup words before the C setup
        (stock unary words 102..105 = s0=0xf7, s1=0x4000, s247=1, d44->C_cleanup);
    (2) it uses P3 rows=2/count=2 while the copied unary setup came from an
        eight-row stock kernel;
    (3) its loop uses two `d60/01 b5l=4 low=0x7000` syncs per iteration whereas
        stock a00/a20 loops predominantly use `low=0` syncs.

Four new, independently SHA-bound probes (never reuse v3a ELF/SHA):
  cleanup2 : v3a body/geometry + stock post-body cleanup prefix + d44 to C cleanup.
  static2  : cleanup2 with the counted loop replaced by two static unrolled
             iterations (no d02/13 step / no d4c back-edge); isolates loop control.
  geom8    : cleanup2 with stock unary 8-row geometry (P3 rows=8, count=8,
             16384-byte buffers); isolates the P3/setup geometry match.
  sync0    : cleanup2 with both per-iteration syncs changed from low=0x7000 to
             low=0 (stock loop sync form); isolates the sync variant.

All are f32, width=512, semantics out[r,i] = f32(in[r,i] + 1.0f).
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
    WINDOW_C_BASE,
)

V4_DIR_DEFAULT = os.path.join("artifacts", "xmnpu", "p2tmaloop_v4")

# stock unaryABSFloat words 0..7 (verbatim; s10 untouched)
UNARY_PROLOGUE_WORDS = (
    0x70000F1000000008, 0x70201F0200000FFF,
    0x6020013000001100, 0x70201F0200000000,
    0x60204F2000001100, 0xD2005F00000000F7,
    0xD000602000004005, 0xD20F7F0000000006,
)
# copyKernel word8: d02/13 s250,[0x6004] initial u64 count read
COUNT_READ_WORD = 0xD02FAF1300006004
# stock unaryABSFloat words 102..104 (cleanup prefix before C setup)
UNARY_CLEANUP_PREFIX_WORDS = (
    0xD2000F00000000F7, 0xD0001F2000004000, 0xD20F7F0000000001,
)

KERNEL_ARG = A.make_arg_raw([0x0300, 0x0302, 0x0304])
# IMPORTANT: xmnpu_asm.make_abi() encodes dsmem in 1 KiB units (128 == 128 KiB,
# matching stock unaryABSFloat / DemoAdd .k_abi resource 0x01000a1c / 0x01000320),
# while xmnpu_elf.build() takes the actual .bss byte size.  v1/v2a/v3a passed
# 128 to kernel_def(), producing a 128-byte .bss instead of stock's 0x20000
# bytes; the stock TMA A/C setup binds dsmem windows 0x800/0x20000, so the
# 128-byte BSS is a primary root-cause suspect for the v3a StreamSync=14.
DSMEM_UNITS = 128       # .k_abi resource bits[27:17] (1 KiB units)
DSMEM_BYTES = 131072    # 0x20000 .bss bytes (matches stock DemoAdd/single unary)
V4_ABI = A.make_abi(28, 10, DSMEM_UNITS, control_raw=0x2620, mode_raw=0x18)
KERNEL_INFO = A.make_info(7)

# variant name -> metadata
VARIANTS = {
    "cleanup2": {
        "kernel": "ProbeTmaLoopV4Cleanup2F32",
        "module": "probe_p2_tmaloop_v4_cleanup2.mida",
        "plan_name": "pl2a_v4_cleanup2.xkg",
        "mode": "loop", "count": 2, "sync_low": 0x7000,
        "seed": 20261223,
        "desc": "v3a loop + stock cleanup prefix; P3 rows=2, count=2, low0x7000 syncs",
    },
    "static2": {
        "kernel": "ProbeTmaLoopV4Static2F32",
        "module": "probe_p2_tmaloop_v4_static2.mida",
        "plan_name": "pl2a_v4_static2.xkg",
        "mode": "static", "count": 2, "sync_low": 0x7000,
        "seed": 20261223,
        "desc": "cleanup2 with two static unrolled iterations; no d02/13/d4c loop",
    },
    "geom8": {
        "kernel": "ProbeTmaLoopV4Geom8F32",
        "module": "probe_p2_tmaloop_v4_geom8.mida",
        "plan_name": "pl2a_v4_geom8.xkg",
        "mode": "loop", "count": 8, "sync_low": 0x7000,
        "seed": 20261223,
        "desc": "cleanup2 with stock unary 8-row geometry: P3 rows=8, count=8, 16384B",
    },
    "sync0": {
        "kernel": "ProbeTmaLoopV4Sync0F32",
        "module": "probe_p2_tmaloop_v4_sync0.mida",
        "plan_name": "pl2a_v4_sync0.xkg",
        "mode": "loop", "count": 2, "sync_low": 0x0000,
        "seed": 20261223,
        "desc": "cleanup2 with loop sync low=0 (stock loop sync form)",
    },
}

V4_TEMPLATE = "tma_loop_v4_probe"


class TmaLoopV4Error(Exception):
    pass


def _check_cleanup_layout(a: A.Asm, words: list[int]) -> None:
    """Shared post-body: sync7, sync3, end marker, cleanup prefix, d44, C setup, EXIT."""
    a.sync(0x01, 0x0000, 0, 7)
    a.sync(0x02, 0x0000, 0, 3)
    a.emit(D4C06_WORD)
    a.words_raw(UNARY_CLEANUP_PREFIX_WORDS)
    a.br_d44("c_cleanup")                # d44 reg=s247, target = final C cleanup word
    a.words_raw(C_SETUP_WORDS[:-1])
    a.label("c_cleanup")
    a.emit(C_SETUP_WORDS[-1])
    a.exit()


def build_words(variant: str, width: int = DEFAULT_WIDTH) -> list[int]:
    if variant not in VARIANTS:
        raise TmaLoopV4Error("unknown variant %r" % (variant,))
    if width != DEFAULT_WIDTH:
        raise TmaLoopV4Error("v4 fixed width=512")
    spec = VARIANTS[variant]
    a = A.Asm()
    # shared stock prologue + count read + A setup (identical to v3a / stock unary)
    a.words_raw(UNARY_PROLOGUE_WORDS)          # 0..7
    a.emit(COUNT_READ_WORD)                    # 8
    a.words_raw(A_SETUP_WORDS)                 # 9..33
    a.emit(D4C06_WORD)                         # 34 body-start marker

    # 35..42 loop-invariant ramp / A and C windows / stride / 1.0f
    a.movi_v(1, 2)
    a.op_(0x602, 0x33, 0x1100, reg=0)
    a.movi_v(4, 0)
    a.vec_binary(0x14, reg=4, src_a=0, src_b=4, mode=1)
    a.movi_v(5, WINDOW_C_BASE)
    a.vec_binary(0x14, reg=5, src_a=0, src_b=5, mode=1)
    a.movi_v(6, STRIDE_BYTES)
    a.movi_v(7, 0x3F800000)

    a00 = A.word(0xA00, 0x00, 0x04104000, reg=1, b5l=0)
    a20 = A.word(0xA20, 0x00, 0x04105000, reg=1, b5l=0)
    sync_low = int(spec["sync_low"])

    def emit_row() -> None:
        a.emit(a00)
        a.sync(0x01, sync_low, 0, 4)
        a.vec_binary(0x01, reg=1, src_a=1, src_b=7, mode=1)
        a.emit(a20)
        a.sync(0x01, sync_low, 0, 4)
        a.vec_binary(0x14, reg=4, src_a=4, src_b=6, mode=1)
        a.vec_binary(0x14, reg=5, src_a=5, src_b=6, mode=1)

    if spec["mode"] == "static":
        # two statically unrolled iterations; no counter step, no back-edge
        emit_row()
        emit_row()
    else:
        a.label("loop")
        emit_row()
        a.movi_s_short(12, 7)
        a.movi_s_short(13, 7)
        a.s_alu(0xD02, 0x13, 0xC004, b6l=0xF, b5h=0xA)
        a.br_d4c("loop", base="pc")

    _check_cleanup_layout(a, a.words)
    while len(a.words) % 16:
        a.nop()
    return a.words_list()


def check_words(words: list[int], variant: str) -> list[str]:
    issues: list[str] = []

    def chk(cond: bool, msg: str):
        if not cond:
            issues.append(msg)

    spec = VARIANTS[variant]
    n = len(words)
    chk(n == 96, "words must be 96, got %d" % n)
    if n < 90:
        return issues + ["too short"]
    chk(tuple(words[:8]) == UNARY_PROLOGUE_WORDS, "stock unary prologue mismatch")
    chk(words[8] == COUNT_READ_WORD, "count read word mismatch")
    chk(words[9:34] == list(A_SETUP_WORDS), "stock unary A setup mismatch")
    chk(words[34] == D4C06_WORD, "start marker not at 34")
    # fixed setup 35..42
    exp_setup = [
        A.movi_v(1, 2), A.op_(0x602, 0x33, 0x1100, reg=0),
        A.movi_v(4, 0),
        A.vec_binary(0x14, reg=4, src_a=0, src_b=4, mode=1),
        A.movi_v(5, WINDOW_C_BASE),
        A.vec_binary(0x14, reg=5, src_a=0, src_b=5, mode=1),
        A.movi_v(6, STRIDE_BYTES), A.movi_v(7, 0x3F800000),
    ]
    chk(words[35:43] == exp_setup, "setup words 35..42 mismatch")

    sync_low = int(spec["sync_low"])
    a00 = A.word(0xA00, 0x00, 0x04104000, reg=1, b5l=0)
    a20 = A.word(0xA20, 0x00, 0x04105000, reg=1, b5l=0)
    syncw = A.sync(0x01, sync_low, 0, 4)
    addw = A.vec_binary(0x01, reg=1, src_a=1, src_b=7, mode=1)
    adva = A.vec_binary(0x14, reg=4, src_a=4, src_b=6, mode=1)
    advc = A.vec_binary(0x14, reg=5, src_a=5, src_b=6, mode=1)
    row = [a00, syncw, addw, a20, syncw, adva, advc]
    if spec["mode"] == "static":
        chk(words[43:57] == row + row, "static2 body mismatch")
        body_end = 57
    else:
        chk(words[43:50] == row, "loop body row mismatch")
        chk(words[50] == A.movi_s_short(12, 7), "s12 reset mismatch")
        chk(words[51] == A.movi_s_short(13, 7), "s13 reset mismatch")
        chk(words[52] == A.s_alu(0xD02, 0x13, 0xC004, b6l=0xF, b5h=0xA),
            "count update mismatch")
        back = words[53]
        chk((back >> 32) == 0xD4CFAF02, "back-edge opcode mismatch")
        lo = back & 0xFFFFF
        disp = lo - (1 << 20) if lo & (1 << 19) else lo
        chk(disp == -10, "back-edge displacement %d != -10" % disp)
        body_end = 54
    # post-body: sync7, sync3, marker, cleanup prefix, d44, C setup, EXIT
    chk(words[body_end] == A.sync(0x01, 0, 0, 7), "sync7 position")
    chk(words[body_end + 1] == A.sync(0x02, 0, 0, 3), "sync3 position")
    chk(words[body_end + 2] == D4C06_WORD, "end marker position")
    chk(tuple(words[body_end + 3:body_end + 6]) == UNARY_CLEANUP_PREFIX_WORDS,
        "stock cleanup prefix mismatch")
    d44_idx = body_end + 6
    chk((words[d44_idx] >> 32) == 0xD44F7F02, "cleanup d44 encoding")
    lo = words[d44_idx] & 0xFFFFF
    disp = lo - (1 << 20) if lo & (1 << 19) else lo
    cstart = d44_idx + 1
    chk(disp == 24, "cleanup d44 displacement %d != 24" % disp)
    chk(words[cstart:cstart + 23] == list(C_SETUP_WORDS[:-1]),
        "stock C setup prefix mismatch")
    chk(words[cstart + 23] == C_SETUP_WORDS[-1], "stock C cleanup mismatch")
    exit_idx = cstart + 24
    chk(words[exit_idx] == A.exit_(), "EXIT position")
    chk(all(w == A.nop() for w in words[exit_idx + 1:]), "non-NOP pad")
    markers = [i for i, w in enumerate(words) if w == D4C06_WORD]
    chk(markers == [34, body_end + 2], "d4c/06 markers unexpected: %r" % markers)
    return issues


def gen_plan(variant: str, elf_name: str) -> str:
    spec = VARIANTS[variant]
    count = int(spec["count"])
    n = count * DEFAULT_WIDTH * 4
    p1 = "%d,%d,1" % (DEFAULT_WIDTH, count)
    p2 = "%d,%d,1,1" % (DEFAULT_WIDTH, count)
    p3 = "%d,%d,1,1" % (DEFAULT_WIDTH, count)
    return "\n".join([
        "# xmnpu P-L2a v4 %s probe plan (device_verified=false)" % variant,
        "# %s" % spec["desc"],
        "buf a %d zero" % n,
        "buf c %d zero" % n,
        "node n0 %s %s arg=tma:a:3:0:%s:%s:%s arg=tma:c:3:1:%s:%s:%s arg=u64:%d "
        "block=512 dispatch=1 traversal=0 shared=0x20000"
        % (elf_name, spec["kernel"], p1, p2, p3, p1, p2, p3, count),
    ]) + "\n"


def make_input(variant: str):
    import numpy as np
    spec = VARIANTS[variant]
    rng = np.random.default_rng(int(spec["seed"]))
    return rng.standard_normal((int(spec["count"]), DEFAULT_WIDTH)).astype(np.float32)


def simulate(x, count: int):
    import numpy as np
    x = np.asarray(x, dtype=np.float32)
    if x.ndim != 2 or x.shape[0] != int(count) or x.shape[1] != DEFAULT_WIDTH:
        raise TmaLoopV4Error("input shape %r != [count=%d, width=512]" % (x.shape, count))
    return (x + np.float32(1.0)).astype(np.float32)


def build_elf(variant: str, write: bool = False, out_dir: str | None = None):
    spec = VARIANTS[variant]
    words = build_words(variant)
    issues = check_words(words, variant)
    if issues:
        raise TmaLoopV4Error("%s structure failed: %s" % (variant, "; ".join(issues)))
    a = A.Asm()
    a.words_raw(words)
    kd = A.kernel_def(spec["kernel"], a, sreg=28, vreg=10, arg=KERNEL_ARG,
                      dsmem=DSMEM_BYTES, abi=V4_ABI, info=KERNEL_INFO,
                      control_raw=0x2620, mode_raw=0x18, align=128)
    elfb = A.build_elf([kd], module_name=spec["module"])
    sha = hashlib.sha256(elfb).hexdigest()
    elf_name = "probe_%s_%s.elf" % (spec["kernel"], sha[:10])
    plan = gen_plan(variant, elf_name)
    x = make_input(variant)
    exp = simulate(x, spec["count"])
    meta = {
        "probe": "P-L2a-v4",
        "variant": variant,
        "template": V4_TEMPLATE,
        "device_verified": False,
        "verified": ["local_structure", "local_simulate", "stock_unary_prologue_AC_setup_byte_exact",
                     "stock_post_body_cleanup_prefix"],
        "desc": spec["desc"],
        "kernel": spec["kernel"], "module": spec["module"],
        "width": DEFAULT_WIDTH, "count": int(spec["count"]),
        "mode": spec["mode"], "sync_low": int(spec["sync_low"]),
        "descriptors": ["A@0", "C@2"], "count_slot": 4,
        "words": len(words), "text_bytes": len(kd.text),
        "elf_bytes": len(elfb), "sha256": sha,
        "elf_name": elf_name, "plan_name": spec["plan_name"],
        "plan_sha256": hashlib.sha256(plan.encode()).hexdigest(),
        "input_sha256": hashlib.sha256(x.astype("<f4").tobytes()).hexdigest(),
        "expected_sha256": hashlib.sha256(exp.astype("<f4").tobytes()).hexdigest(),
        "abi": {"sreg": 28, "vreg": 10, "dsmem": 128, "control_raw": 0x2620,
                "mode_raw": 0x18, "info_word2": 7,
                "arg_raw": [0x0300, 0x0302, 0x0304]},
        "abi_dsmem_units": DSMEM_UNITS,
        "dsmem_bss_bytes": DSMEM_BYTES,
        "stack": "no device execution; requires lead-approved window and kc-guard2 SHA registration",
        "args": ["arg=tma:a:3:0:%d,%d,1:%d,%d,1,1:%d,%d,1,1"
                 % ((DEFAULT_WIDTH, int(spec["count"])) * 3),
                 "arg=tma:c:3:1:%d,%d,1:%d,%d,1,1:%d,%d,1,1"
                 % ((DEFAULT_WIDTH, int(spec["count"])) * 3),
                 "arg=u64:%d" % int(spec["count"])],
    }
    if write:
        out_dir = out_dir or V4_DIR_DEFAULT
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, elf_name), "wb") as fh:
            fh.write(elfb)
        with open(os.path.join(out_dir, spec["plan_name"]), "w") as fh:
            fh.write(plan)
        with open(os.path.join(out_dir, "v4_%s.input.bin" % variant), "wb") as fh:
            fh.write(x.astype("<f4").tobytes())
        with open(os.path.join(out_dir, "v4_%s.expected.bin" % variant), "wb") as fh:
            fh.write(exp.astype("<f4").tobytes())
        with open(os.path.join(out_dir, "meta_%s.json" % variant), "w") as fh:
            json.dump(meta, fh, indent=2, sort_keys=True)
    return elfb, meta


def interpret_elf(elfb: bytes, variant: str, x):
    spec = VARIANTS[variant]
    m = E.MidaElf.parse(elfb)
    if len(m.kernels) != 1 or m.kernels[0].name != spec["kernel"]:
        raise TmaLoopV4Error("ELF kernel/name mismatch for %s" % variant)
    words = list(struct.unpack("<%dQ" % (len(m.kernels[0].text) // 8),
                               m.kernels[0].text))
    issues = check_words(words, variant)
    if issues:
        raise TmaLoopV4Error("structure: " + "; ".join(issues))
    return simulate(x, int(spec["count"])), words


def emit_all(out_dir: str | None = None) -> dict:
    out = {}
    for v in VARIANTS:
        _, meta = build_elf(v, write=True, out_dir=out_dir)
        out[v] = meta
    out_dir = out_dir or V4_DIR_DEFAULT
    with open(os.path.join(out_dir, "index.json"), "w") as fh:
        json.dump(out, fh, indent=2, sort_keys=True)
    return out


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--emit", action="store_true")
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--variant", default=None)
    args = ap.parse_args(argv)
    if args.variant:
        elfb, meta = build_elf(args.variant, write=bool(args.emit), out_dir=args.out_dir)
        print(json.dumps(meta, indent=2, sort_keys=True))
    else:
        out = emit_all(args.out_dir) if args.emit else {
            v: build_elf(v, write=False)[1] for v in VARIANTS}
        print(json.dumps({v: {k: m[k] for k in ("kernel", "sha256", "elf_name",
                                                "plan_sha256", "count")}
                          for v, m in out.items()}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
