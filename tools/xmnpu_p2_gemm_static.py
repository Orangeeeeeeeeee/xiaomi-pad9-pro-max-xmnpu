#!/usr/bin/env python3
"""P2 P-G1-S1: no-back-edge static-expanded TMA/GEMM control probe (offline only).

Background: P-L2a v2a/v3a and P-G1 all failed on device (all share the stock
unary prologue + TMA A/C setup + d4c/06 markers + counted loop / backedge).
The stock unaryABSFloat control ELF itself PASSED (byte-identical stock, static
8-row unrolled body).  S1 isolates "shared stock-unary + TMA skeleton" from the
counted loop:

  * prefix: stock unaryABSFloat prologue words 0..7, then word8 = NOP (the
    stock early-exit d44 and P-G1's u64 count read are both removed), then the
    exact stock A_SETUP words 9..33 and d4c/06 marker at word 34.
  * ABI: exact stock unary arg bytes 0003020304020502 = TMA A@slot0/gid0,
    TMA C@slot2/gid1, two dummy u32 params @slots 4/5 (same as the verified
    stock unary control plan); no u64 count argument, no d02/13 count
    read/update, no d4c/02 back-edge, no d44/d54 early-exit.
  * body: straight-line static expansion for K in {1,2,3}; for each k the
    offsets v4/v5 are advanced by static INT_ADD (not a loop), then two fixed
    offset a00 loads (B row k via T=4, broadcast a[k] via T=5), one
    sync(0x01,0x7000,0,4) (stock unary load wait form), f32 MUL, f32 ADD
    (non-FMA: acc = rn(acc + rn(a[k] * B[k,i]))); after K iterations:
    a20 T=8 store into C window, then sync7, sync3, d4c/06 marker (exact
    stock-unary final-store path: no sync low=0x7000 after the final a20),
    exact stock C_SETUP words, EXIT, NOP padding to 16 words.
  * input/geometry for K: input [K+1, 512] f32; A TMA box 512 x (K+1)
    (row0 = a[0..K-1], rows 1..K = B[0..K-1]); C TMA box 512 x 1.
    Semantics: acc=+0.0f; for k in range(K): acc=rn(acc+rn(x[0,k]*x[1+k,i]));
    out[i]=acc.  K=1 ELF = 80 words (no NOP pad); K=2/3 = 96 words.

DSMEM fix (2026-12-23): `.k_abi` resource dsmem is in 1 KiB units while
`kernel_def(dsmem=...)` is in bytes.  The original K=1/2/3 ELFs (aee6aa44… /
362958e9… / 55a25327…) had `.bss=0x80` against ABI dsmem=128 units (128 KiB);
they are frozen as evidence (DEVICE_FAILED / never run) and replaced by the
current emission with `.bss=0x20000` (128 units = 131072 bytes).

This file never touches the device and does not modify the frozen P-G1/v2/v3
modules or ELFs.  New ELF/plan/input/expected SHAs are pinned below after
emission and must be registered by kc-guard2 before any device run.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import struct
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import xmnpu_asm as A  # noqa: E402
import xmnpu_elf as E  # noqa: E402

# Stock unaryABSFloat slices (independently frozen copies; local tests verify
# them byte-exact against artifacts/mac-analysis/kernels/elf56_unaryABSFloat.elf).
UNARY_PROLOGUE_WORDS = (
    0x70000F1000000008, 0x70201F0200000FFF, 0x6020013000001100, 0x70201F0200000000,
    0x60204F2000001100, 0xD2005F00000000F7, 0xD000602000004005, 0xD20F7F0000000006,
)
A_SETUP_WORDS = (
    0xC000CF5000000800, 0xC0000F2000020800, 0xD2001F0100000010, 0xD0016F230000100A,
    0xD2001F0100000008, 0xD600010200000000, 0xD0001F2300001000, 0xD2006F01000000FF,
    0xD0000F2000006000, 0xD0000F2100001000, 0xD2001F0100001000, 0x70201F0100000000,
    0x70202F0100000012, 0x50201F0001002101, 0x70214F0400000101, 0xD2015F0000000013,
    0xD2017F0100000000, 0xD2018F0000000017, 0xD2019F0000000017, 0xD201AF0000000017,
    0xF00000000001700C, 0xD600030000000000, 0xD00F7F21000050F7, 0xD600030200000000,
    0xD600070100000000,
)
C_SETUP_WORDS = (
    0xC000CF5000000802, 0xC0001F2000020802, 0xD2002F0100000010, 0xD0016F230000200A,
    0xD2002F0100000008, 0xD600010200000000, 0xD0002F2300002001, 0xD2003F01000000FF,
    0xD0001F2000003001, 0xD0001F2100002001, 0xD2002F0100001000, 0x70200F0100000001,
    0x70201F0100000012, 0x50200F0002001100, 0x70214F0400000100, 0xD2015F0000000013,
    0xD2017F0100000000, 0xD2018F0000000017, 0xD2019F0000000017, 0xD201AF0000000017,
    0xD2001F0100010000, 0xF10000000000100C, 0xD600030000000000, 0xD00F7F21000000F7,
)
D4C06_WORD = 0xD4C00F0600000000
NOP_WORD = A.nop()
WINDOW_C_BASE = 0x10000
COUNT_READ_WORD = 0xD02FAF1300006004
DSMEM_UNITS = 128           # .k_abi resource bits[27:17] (1 KiB units)
DSMEM_BYTES = DSMEM_UNITS * 1024  # 0x20000 .bss bytes (matches stock unary)

# Exact stock unaryABSFloat ABI (control ELF verified on device 2026-12-22 21:50):
# A@slot0, C@slot2, u32@slot4, u32@slot5.
KERNEL_ARG = bytes.fromhex("0003020304020502")
KERNEL_INFO = bytes.fromhex("000000000000000007000000")
UNARY_ABI = bytes.fromhex("1c0a00012026000018000000")  # sreg28/vreg10/dsmem128 ctrl0x2620 mode0x18

WIDTH = 512
OUTPUT_BYTES = WIDTH * 4  # 2048
K_VARIANTS = (1, 2, 3)
KERNEL_NAMES = {
    1: "ProbeGemmStaticK1F32",
    2: "ProbeGemmStaticK2F32",
    3: "ProbeGemmStaticK3F32",
}
MODULE_BASE = "probe_p2_gemm_static"
ELFS_DIR_DEFAULT = os.path.join("artifacts", "xmnpu", "p2gemm_static")

# exact word encodings (identical to P-G1's verified stock-slice/instruction words)
W_RAMP0 = A.movi_v(1, 2)
W_RAMP1 = A.op_(0x602, 0x33, 0x1100, reg=0)
W_INIT_B = A.movi_v(4, 0x800)
W_BASE_B = A.vec_binary(0x14, reg=4, src_a=0, src_b=4, mode=1)
W_INIT_A0 = A.movi_v(5, 0)
W_INIT_C = A.movi_v(8, WINDOW_C_BASE)
W_BASE_C = A.vec_binary(0x14, reg=8, src_a=0, src_b=8, mode=1)
W_STEP_B_IMM = A.movi_v(6, 0x800)
W_STEP_A_IMM = A.movi_v(7, 4)
W_ACC0 = A.movi_v(1, 0)
W_A00_B = A.word(0xA00, 0x00, 0x04100000 | (4 << 12), reg=2, b5l=0)
W_A00_A = A.word(0xA00, 0x00, 0x04100000 | (5 << 12), reg=3, b5l=0)
W_SYNC_WAIT = A.sync(0x01, 0x7000, 0, 4)
W_MUL = A.vec_binary(0x00, reg=2, src_a=2, src_b=3, mode=1)
W_ADD = A.vec_binary(0x01, reg=1, src_a=1, src_b=2, mode=1)
W_STEP_B_ADD = A.vec_binary(0x14, reg=4, src_a=4, src_b=6, mode=1)
W_STEP_A_ADD = A.vec_binary(0x14, reg=5, src_a=5, src_b=7, mode=1)
W_A20_OUT = A.word(0xA20, 0x00, 0x04100000 | (8 << 12), reg=1, b5l=0)
W_SYNC7 = A.sync(0x01, 0x0000, 0, 7)
W_SYNC3 = A.sync(0x02, 0x0000, 0, 3)
W_EXIT = A.exit_()
W_NOP = A.nop()


class GemmStaticError(Exception):
    pass


def _require_k(k: int) -> int:
    if k not in K_VARIANTS:
        raise GemmStaticError("K must be one of %r" % (K_VARIANTS,))
    return int(k)


def init_words() -> list[int]:
    return [W_RAMP0, W_RAMP1, W_INIT_B, W_BASE_B, W_INIT_A0, W_INIT_C,
            W_BASE_C, W_STEP_B_IMM, W_STEP_A_IMM, W_ACC0]


def expected_len_words(k: int) -> int:
    _require_k(k)
    base = 72 + 7 * k  # prefix35 + init10 + iter(5+7*(k-1)) + post4 + C_SETUP24 + EXIT1
    return base if base % 16 == 0 else base + (16 - base % 16)


def iter_start(k: int, idx: int) -> int:
    """Word index where iteration idx (0-based) starts."""
    _require_k(k)
    if not (0 <= idx < k):
        raise GemmStaticError("iteration index out of range")
    return 45 if idx == 0 else 50 + 7 * (idx - 1)


def post_start(k: int) -> int:
    _require_k(k)
    return 45 + 5 + 7 * (k - 1)


def build_words(k: int) -> list[int]:
    """Return the exact static-expanded word text for K."""
    k = _require_k(k)
    a = A.Asm()
    a.words_raw(UNARY_PROLOGUE_WORDS)   # 0..7
    a.emit(NOP_WORD)                    # 8: no early-exit, no count read
    a.words_raw(A_SETUP_WORDS)          # 9..33
    a.emit(D4C06_WORD)                  # 34
    for w in init_words():              # 35..44
        a.emit(w)
    for idx in range(k):
        if idx > 0:
            a.emit(W_STEP_B_ADD)        # v4 += 0x800 (static, not loop)
            a.emit(W_STEP_A_ADD)        # v5 += 4 (static, not loop)
        a.emit(W_A00_B)                 # a00 T=4 reg=2: B row idx
        a.emit(W_A00_A)                 # a00 T=5 reg=3: broadcast a[idx]
        a.emit(W_SYNC_WAIT)             # stock unary wait form
        a.emit(W_MUL)                   # rn(v2*v3)
        a.emit(W_ADD)                   # rn(v1+v2)
    a.emit(W_A20_OUT)                   # store acc row to C window
    a.emit(W_SYNC7)
    a.emit(W_SYNC3)
    a.emit(D4C06_WORD)
    a.words_raw(C_SETUP_WORDS)          # stock C setup + f10
    a.emit(W_EXIT)
    while len(a.words) % 16:
        a.emit(W_NOP)
    return a.words_list()


def check_words(words, k: int) -> list[str]:
    """Return [] if words exactly equal the static-expansion contract for K."""
    issues: list[str] = []

    def chk(cond: bool, msg: str):
        if not cond:
            issues.append(msg)

    k = _require_k(k)
    w = list(words)
    exp_len = expected_len_words(k)
    chk(len(w) == exp_len, "text words %d != %d for K=%d" % (len(w), exp_len, k))
    if len(w) != exp_len:
        return issues
    chk(tuple(w[0:8]) == UNARY_PROLOGUE_WORDS, "stock unary prologue mismatch")
    chk(w[8] == W_NOP, "word8 must be NOP (no d44 early-exit / no count read)")
    chk(tuple(w[9:34]) == A_SETUP_WORDS, "stock A setup slice mismatch")
    chk(w[34] == D4C06_WORD, "body marker not at 34")
    chk(w[35:45] == init_words(), "init words 35..44 mismatch")
    for idx in range(k):
        s = iter_start(k, idx)
        if idx == 0:
            chk(w[s:s + 5] == [W_A00_B, W_A00_A, W_SYNC_WAIT, W_MUL, W_ADD],
                "iteration 0 words %d..%d mismatch" % (s, s + 5))
        else:
            chk(w[s:s + 7] == [W_STEP_B_ADD, W_STEP_A_ADD, W_A00_B, W_A00_A,
                               W_SYNC_WAIT, W_MUL, W_ADD],
                "iteration %d words %d..%d mismatch" % (idx, s, s + 7))
    ps = post_start(k)
    post = [W_A20_OUT, W_SYNC7, W_SYNC3, D4C06_WORD]
    chk(w[ps:ps + 4] == post, "post words %d..%d mismatch" % (ps, ps + 4))
    cs = ps + 4
    chk(tuple(w[cs:cs + 24]) == C_SETUP_WORDS, "stock C setup slice mismatch")
    ex = cs + 24
    chk(w[ex] == W_EXIT, "EXIT not at %d" % ex)
    chk(all(x == W_NOP for x in w[ex + 1:]), "non-NOP padding after EXIT")
    # no counted-loop / backedge / early-exit / forbidden sync forms anywhere
    chk(sum(1 for x in w if x == D4C06_WORD) == 2, "marker count != 2")
    chk(not any((x >> 32) == 0xD4CFAF02 for x in w), "unexpected d4c/02 back-edge")
    chk(not any((x >> 32) in (0xD44F7F02, 0xD54F7F02) for x in w),
        "unexpected d44/d54 early-exit")
    chk(not any(x == COUNT_READ_WORD for x in w), "unexpected count read")
    chk(not any(x == A.s_alu(0xD02, 0x13, 0xC004, b6l=0xF, b5h=0xA) for x in w),
        "unexpected count update d02/13 0xC004")
    chk(not any(x == A.sync(0x01, 0, 0, 4) for x in w),
        "unexpected v1-style sync(0x01,0,0,4)")
    chk(not any(x == A.sync(0x01, 0, 0, 1) for x in w),
        "unexpected sync(0x01,0,0,1)")
    a00s = [i for i, x in enumerate(w) if ((x >> 52) & 0xFFF) == 0xA00]
    a20s = [i for i, x in enumerate(w) if ((x >> 52) & 0xFFF) == 0xA20]
    exp_a00 = []
    for idx in range(k):
        s = iter_start(k, idx)
        off = 0 if idx == 0 else 2
        exp_a00 += [s + off, s + off + 1]
    chk(a00s == exp_a00, "a00 positions %r != %r" % (a00s, exp_a00))
    chk(a20s == [ps], "a20 positions %r != [%d]" % (a20s, ps))
    return issues


def make_input(k: int):
    import numpy as np
    k = _require_k(k)
    rng = np.random.default_rng(20261223)
    x = rng.standard_normal((4, WIDTH)).astype(np.float32)
    # deterministic edge values shared across K variants
    x[0, 0] = np.float32(-1.5)
    x[0, 1] = np.float32(0.75)
    x[0, 2] = np.float32(2.0)
    x[1, 0] = np.float32(-0.0)
    x[1, 1] = np.float32(1e20)
    x[2, 2] = np.float32(-2.5)
    x[3, 3] = np.float32(1e-30)
    return np.ascontiguousarray(x[:k + 1].copy(), dtype=np.float32)


def input_bytes(k: int) -> int:
    return (k + 1) * WIDTH * 4


def simulate(x, k: int):
    import numpy as np
    k = _require_k(k)
    x = np.asarray(x, dtype=np.float32)
    if x.shape != (k + 1, WIDTH):
        raise GemmStaticError("input shape %r != [%d,%d]" % (x.shape, k + 1, WIDTH))
    acc = np.zeros(WIDTH, dtype=np.float32)
    for idx in range(k):
        prod = np.multiply(x[0, idx], x[1 + idx], dtype=np.float32)
        acc = np.add(acc, prod, dtype=np.float32)
    return np.asarray(acc, dtype=np.float32)


def simulate_fma(x, k: int):
    """Contrast reference with one rounding per iteration (not our kernel)."""
    import numpy as np
    k = _require_k(k)
    x = np.asarray(x, dtype=np.float32)
    acc = np.zeros(WIDTH, dtype=np.float32)
    for idx in range(k):
        # single-rounding contrast via float64 (not what the two-op kernel does)
        acc = (np.float64(x[0, idx]) * x[1 + idx].astype(np.float64)
               + acc.astype(np.float64)).astype(np.float32)
    return np.asarray(acc, dtype=np.float32)


def gen_plan(k: int, elf_name: str) -> str:
    k = _require_k(k)
    rows = k + 1
    p1a = "%d,%d,1" % (WIDTH, rows)
    p2a = "%d,%d,1,1" % (WIDTH, rows)
    p3a = "%d,%d,1,1" % (WIDTH, rows)
    p1c = "%d,1,1" % WIDTH
    p2c = "%d,1,1,1" % WIDTH
    p3c = "%d,1,1,1" % WIDTH
    return "\n".join([
        "# xmnpu P-G1-S1 static-expanded gemm outer-product plan (K=%d; device_verified=false)" % k,
        "# stock unary skeleton: no counted loop, no backedge, no count arg; u32 params @slots 4/5",
        "buf inp %d zero" % input_bytes(k),
        "buf out %d zero" % OUTPUT_BYTES,
        "node n0 %s %s arg=tma:inp:3:0:%s:%s:%s arg=tma:out:3:1:%s:%s:%s "
        "arg=u32:0 arg=u32:0 block=512 dispatch=1 traversal=0 shared=0x20000"
        % (elf_name, KERNEL_NAMES[k], p1a, p2a, p3a, p1c, p2c, p3c),
    ]) + "\n"


def build_variant(k: int) -> tuple[bytes, dict]:
    k = _require_k(k)
    words = build_words(k)
    issues = check_words(words, k)
    if issues:
        raise GemmStaticError("structure check failed for K=%d: %s" % (k, "; ".join(issues)))
    a = A.Asm()
    a.words_raw(words)
    if A.make_abi(28, 10, DSMEM_UNITS, control_raw=0x2620, mode_raw=0x18) != UNARY_ABI:
        raise GemmStaticError("UNARY_ABI does not encode dsmem=%d units" % DSMEM_UNITS)
    kd = A.kernel_def(KERNEL_NAMES[k], a, sreg=28, vreg=10, arg=KERNEL_ARG,
                      dsmem=DSMEM_BYTES, abi=UNARY_ABI, info=KERNEL_INFO,
                      control_raw=0x2620, mode_raw=0x18, align=128)
    elfb = A.build_elf([kd], module_name="%s_k%d.mida" % (MODULE_BASE, k))
    sha = hashlib.sha256(elfb).hexdigest()
    x = make_input(k)
    xb = x.astype("<f4").tobytes()
    yb = simulate(x, k).astype("<f4").tobytes()
    meta = {
        "k": k,
        "kernel": KERNEL_NAMES[k],
        "elf_name": "probe_%s_%s.elf" % (KERNEL_NAMES[k], sha[:10]),
        "sha256": sha,
        "elf_bytes": len(elfb),
        "text_bytes": len(kd.text),
        "words": len(words),
        "input_name": "gemm_static_k%d.input.bin" % k,
        "input_bytes": len(xb),
        "input_sha256": hashlib.sha256(xb).hexdigest(),
        "expected_name": "gemm_static_k%d.expected.bin" % k,
        "expected_bytes": len(yb),
        "expected_sha256": hashlib.sha256(yb).hexdigest(),
        "plan_name": "gemm_static_k%d.xkg" % k,
        "tma_a": {"slot": 0, "gid": 0, "format": 3,
                  "geometry": "512x%d f32 (row0=a[0..K-1], rows1..K=B[0..K-1])" % (k + 1)},
        "tma_c": {"slot": 2, "gid": 1, "format": 3, "geometry": "512x1 f32"},
        "semantics": "acc=+0.0f; for k in range(%d): acc=rn(acc+rn(x[0,k]*x[1+k,i])); out[i]=acc" % k,
        "layout": {
            "iter_starts": [iter_start(k, i) for i in range(k)],
            "post_start": post_start(k),
            "exit": post_start(k) + 28,
        },
    }
    plan = gen_plan(k, meta["elf_name"])
    meta["plan_sha256"] = hashlib.sha256(plan.encode()).hexdigest()
    return elfb, meta


def parse_and_check_elf(elfb: bytes, k: int) -> list[int]:
    k = _require_k(k)
    m = E.MidaElf.parse(elfb)
    if len(m.kernels) != 1:
        raise GemmStaticError("ELF kernel count %d != 1" % len(m.kernels))
    kk = m.kernels[0]
    if kk.name != KERNEL_NAMES[k]:
        raise GemmStaticError("unexpected kernel name %r" % kk.name)
    words = list(struct.unpack("<%dQ" % (len(kk.text) // 8), kk.text))
    issues = check_words(words, k)
    if issues:
        raise GemmStaticError("structure: " + "; ".join(issues))
    return words


def emit_all(out_dir: str | None = None) -> dict:
    out_dir = out_dir or ELFS_DIR_DEFAULT
    os.makedirs(out_dir, exist_ok=True)
    variants = {}
    for k in K_VARIANTS:
        elfb, vmeta = build_variant(k)
        with open(os.path.join(out_dir, vmeta["elf_name"]), "wb") as fh:
            fh.write(elfb)
        x = make_input(k)
        with open(os.path.join(out_dir, vmeta["input_name"]), "wb") as fh:
            fh.write(x.astype("<f4").tobytes())
        with open(os.path.join(out_dir, vmeta["expected_name"]), "wb") as fh:
            fh.write(simulate(x, k).astype("<f4").tobytes())
        with open(os.path.join(out_dir, vmeta["plan_name"]), "w") as fh:
            fh.write(gen_plan(k, vmeta["elf_name"]))
        variants[str(k)] = vmeta
    meta = {
        "probe": "P-G1-S1",
        "template": "gemm_probe_static_f32",
        "device_verified": False,
        "status": "offline; pending kc-guard2 exact-SHA registration; no device window requested",
        "variants": variants,
        "abi": {
            "sreg": 28, "vreg": 10, "dsmem_units": DSMEM_UNITS,
            "dsmem_bss_bytes": DSMEM_BYTES, "control_raw": 0x2620,
            "mode_raw": 0x18, "info_word2": 7,
            "arg_raw": [0x0300, 0x0302, 0x0204, 0x0205],
            "arg_bytes": KERNEL_ARG.hex(),
            "abi_bytes": UNARY_ABI.hex(),
            "info_bytes": KERNEL_INFO.hex(),
            "args": ["tma A slot0 gid0 512x(K+1) f32",
                     "tma C slot2 gid1 512x1 f32",
                     "u32 dummy @slot4 (0)", "u32 dummy @slot5 (0)"],
        },
        "skeleton": {
            "prefix": "words[0:8]=stock unary prologue; word8=NOP (no early-exit/count-read); "
                      "words[9:34]=stock A_SETUP; word34=d4c/06 marker",
            "init": "words[35:45]=[ramp, B offset 0x800+4i, A broadcast offset 0, "
                    "C offset 0x10000+4i, step imm 0x800/4, acc=+0.0f]",
            "static_body": "per K: optional static INT_ADD steps + fixed-offset a00 T=4(B) "
                           "+ a00 T=5(A) + sync(0x01,0x7000,0,4) + f32 MUL + f32 ADD",
            "post": "a20 T=8 store + sync7 + sync3 + d4c/06 marker (stock-unary final-store "
                    "path; no sync7000 after final a20) + stock C_SETUP + EXIT + NOP to 16 words",
            "removed_vs_P_G1": ["u64 count arg", "word8 count read d02/13 0x6004",
                                "loop-tail s12/s13 resets", "d02/13 0xC004 update",
                                "d4c/02 back-edge"],
        },
        "negative_mutations": "tools/test_xmnpu_p2_gemm_static.py::test_structure_negatives",
    }
    with open(os.path.join(out_dir, "meta.json"), "w") as fh:
        json.dump(meta, fh, indent=2, sort_keys=True)
    return meta


def load_meta(out_dir: str | None = None) -> dict:
    out_dir = out_dir or ELFS_DIR_DEFAULT
    with open(os.path.join(out_dir, "meta.json")) as fh:
        return json.load(fh)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--emit", action="store_true")
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args(argv)
    if args.emit:
        meta = emit_all(args.out_dir)
    else:
        meta = load_meta(args.out_dir)
    for key in sorted(meta["variants"], key=int):
        m = meta["variants"][key]
        print("K=%s words=%d elf=%s sha256=%s plan=%s plan_sha256=%s expected_sha256=%s"
              % (key, m["words"], m["elf_name"], m["sha256"],
                 m["plan_name"], m["plan_sha256"], m["expected_sha256"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
