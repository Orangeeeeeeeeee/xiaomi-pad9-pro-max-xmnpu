#!/usr/bin/env python3
"""P2 P-G1-S1/S2: no-back-edge static-expanded TMA/GEMM control probes (offline only).

Background: P-L2a v2a/v3a and P-G1 all failed on device (all share the stock
unary prologue + TMA A/C setup + d4c/06 markers + counted loop / backedge).
The stock unaryABSFloat control ELF itself PASSED (byte-identical stock, static
8-row unrolled body).  The P-G1-S1/S2 probes isolate "shared stock-unary + TMA
skeleton" from the counted loop by deleting the loop/back-edge while keeping
every other word of the frozen P-G1 skeleton (lead m00600, notes §9).

Two families live in this file:

1. Registered legacy family `gemm_static` K1-K3 (task-113) in
   artifacts/xmnpu/p2gemm_static/*.elf|*.xkg: word8 = NOP, stock unary arg
   0003020304020502 (two dummy u32 params), K in {1,2,3}.  These artifacts are
   frozen and guard-registered; this file only reproduces them byte-exact.

2. P-G1-S1/S2 family (primary deliverable) in artifacts/xmnpu/p2gemm_static/s1/
   (K=1) and .../s2/ (K=2,4):
   * prefix: stock unaryABSFloat prologue words 0..7, word8 = P-G1 count read
     d02/13 0x6004 (kept!), stock A_SETUP words 9..33, d4c/06 marker at 34;
   * ABI: P-G1 arg bytes 000302030403 (TMA A@slot0/gid0, TMA C@slot2/gid1,
     u64 count@slot4) and info word2=7; .bss=0x20000 (128 KiB, matches stock
     unary; the frozen P-G1 ELF had .bss=0x80 and is retired);
   * body: straight-line static expansion for K in {1,2,4}; P-G1 init 10
     words (35..44), K times [a00 T=4 B row, a00 T=5 broadcast a, sync
     low=0x7000, f32 MUL, f32 ADD], 2-word offset step (int add v4+=v6,
     v5+=v7) only between iterations, then the P-G1 post words [a20 T=8 store,
     sync low=0x7000, sync7, sync3, d4c/06 marker], stock C_SETUP words, EXIT,
     NOP padding to 16 words.  The only difference vs the frozen P-G1 ELF is
     removal of P-G1 words 50..55 (two int adds, two s12/s13 movi, d02/13
     0xC004 count update, d4c/02 back-edge) and the resulting length; all
     registers/syncs are word-for-word from P-G1/stock unary.  The u64 count
     argument is kept and pinned to K by the plan; no instruction consumes it
     after the read.
   * input/geometry for K: input [rows, 512] f32 with rows=4 for K=1/2 and
     rows=5 for K=4; A TMA box 512 x rows; C TMA box 512 x 1.
     Semantics: acc=+0.0f; for k in range(K): acc=rn(acc+rn(x[0,k]*x[1+k,i]));
     out[i]=acc.  K=1 ELF = 80 words (no NOP pad); K=2 = 96; K=4 = 112.
   * CPU expected: K=1 expected bytes == P-G1 count=1 expected; K=2 expected
     bytes == P-G1 count=2 expected; K=1 input bytes == P-G1 input bytes.
    * The alternative TileIR R=8/dispatch=8 pointwise probe (verified v1 recipe)
      was considered as a secondary control; it is not emitted here because it
      cannot isolate the stock-unary skeleton.

3. P-G1-S1b family (geometry-matched static K=1 control) in
   artifacts/xmnpu/p2gemm_static/s1b/:
   * kernel words are identical to S1 K=1 (80 words: stock unary prologue
     0..7, count read word8, stock A_SETUP 9..33, marker 34, P-G1 init 35..44,
     one outer product 45..49, post 50..54, stock C_SETUP 55..78, EXIT 79);
     no loop / no back-edge.
   * geometry: plan A/C TMA boxes are 512x8 (matching the stock unary
     A_SETUP f00=0x1700c / C_SETUP f10=0x100c 8-row setup); input is
     8x512 f32 (16384B), output buffer is 8x512 f32 (16384B); block=512
     dispatch=1 traversal=0 shared=0x20000; args tma:inp, tma:out, u64:1.
   * kernel datapath: a00 T=4 loads A row1 (B), a00 T=5 loads A row0 (a);
     602/00 MUL mode=1 is vreg/vreg elementwise, NOT a scalar broadcast.
     S1/S2's simulate_s incorrectly treated it as scalar a*B.  S1b makes A
     row0 a constant vector (all 512 lanes = a), so the elementwise product
     equals the intended outer product a*B.  Independent numpy reference:
     acc=+0.0f; prod=rn(x[0,i]*x[1,i]); out[0,i]=rn(acc+prod).
   * the kernel computes/stores only C row0; the C box=8 TMA store also
     writes rows 1..7 from uncomputed SMEM (undefined).  expected is row0
     only (2048B); comparison is out[0:2048] only.  rows 1..7 of output are
     not compared and must not be used.
   * S1's plan used A box=4 / C box=1 against the stock 8-row setup; S1b
     changes only plan geometry, buffers and input data (plus the kernel
     name/module so the ELF has a new SHA).  Kernel words, ABI, arg and
     C_SETUP stay word-for-word S1/stock.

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
import xmnpu_p2_tmaloop_v5 as V5  # noqa: E402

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


# ===========================================================================
# P-G1-S1 / S2 (lead m00600, 2026-12-23): the stock-unary skeleton with the
# count read kept, but the loop back-edge/count-update removed.  K=1 is S1;
# K=2/4 are the static-expanded S2 follow-ups.  Every word except the removed
# loop mechanics is copied verbatim from the frozen P-G1 ELF 9b1b771b...
# (which itself reuses stock unaryABSFloat prologue/A/C setup byte-exact).
# ===========================================================================
PG1_KERNEL_ARG = bytes.fromhex("000302030403")  # A@slot0, C@slot2, u64 count@slot4
PG1_INIT_WORDS = (
    W_RAMP0, W_RAMP1, W_INIT_B, W_BASE_B, W_INIT_A0, W_INIT_C, W_BASE_C,
    W_STEP_B_IMM, W_STEP_A_IMM, W_ACC0,
)
PG1_ITER_WORDS = (W_A00_B, W_A00_A, W_SYNC_WAIT, W_MUL, W_ADD)
PG1_STEP_WORDS = (W_STEP_B_ADD, W_STEP_A_ADD)
PG1_POST_WORDS = (W_A20_OUT, W_SYNC_WAIT, W_SYNC7, W_SYNC3, D4C06_WORD)
PG1_COUNT_UPDATE_WORD = 0xD02FAF130000C004
PG1_S12_RESET = 0xD200CF0000000007
PG1_S13_RESET = 0xD200DF0000000007

S_VARIANTS = (1, 2, 4)
S_INPUT_ROWS = {1: 4, 2: 4, 4: 5}
S_WORDS = {1: 80, 2: 96, 4: 112}
S_KERNELS = {
    1: "ProbeGemmOuterStaticK1F32",
    2: "ProbeGemmOuterStaticK2F32",
    4: "ProbeGemmOuterStaticK4F32",
}
S_MODULES = {
    1: "probe_p2_gemm_static_s1.mida",
    2: "probe_p2_gemm_static_s2_k2.mida",
    4: "probe_p2_gemm_static_s2_k4.mida",
}
S1_DIR_DEFAULT = os.path.join(ELFS_DIR_DEFAULT, "s1")
S2_DIR_DEFAULT = os.path.join(ELFS_DIR_DEFAULT, "s2")


def _s_require(k: int) -> int:
    if k not in S_VARIANTS:
        raise GemmStaticError("S k must be one of %r" % (S_VARIANTS,))
    return k


def make_s_input(k: int):
    """P-G1 input (seed 20261222, 4x512) for K=1/2; 5x512 for K=4."""
    import numpy as np
    k = _s_require(k)
    rng = np.random.default_rng(20261222)
    x = rng.standard_normal((4, WIDTH)).astype(np.float32)
    x[0, 0] = np.float32(-1.5)
    x[0, 1] = np.float32(0.75)
    x[0, 2] = np.float32(2.0)
    x[1, 0] = np.float32(-0.0)
    x[1, 1] = np.float32(1e20)
    x[2, 2] = np.float32(-2.5)
    x[3, 3] = np.float32(1e-30)
    if S_INPUT_ROWS[k] == 4:
        return np.ascontiguousarray(x.copy(), dtype=np.float32)
    rng2 = np.random.default_rng(20261224)
    row4 = rng2.standard_normal(WIDTH).astype(np.float32)
    row4[0] = np.float32(0.25)
    row4[4] = np.float32(1e-20)
    return np.ascontiguousarray(np.vstack([x, row4]), dtype=np.float32)


def s_input_bytes(k: int) -> int:
    return S_INPUT_ROWS[_s_require(k)] * WIDTH * 4


def simulate_s(x, k: int):
    import numpy as np
    k = _s_require(k)
    x = np.asarray(x, dtype=np.float32)
    if x.shape != (S_INPUT_ROWS[k], WIDTH):
        raise GemmStaticError("input shape %r != [%d,%d]"
                              % (x.shape, S_INPUT_ROWS[k], WIDTH))
    acc = np.zeros(WIDTH, dtype=np.float32)
    for idx in range(k):
        prod = np.multiply(x[0, idx], x[1 + idx], dtype=np.float32)
        acc = np.add(acc, prod, dtype=np.float32)
    return np.asarray(acc, dtype=np.float32)


def simulate_fma_s(x, k: int):
    """Single-rounding contrast reference (not the kernel semantics)."""
    import numpy as np
    k = _s_require(k)
    x = np.asarray(x, dtype=np.float32)
    acc = np.zeros(WIDTH, dtype=np.float32)
    for idx in range(k):
        acc = np.asarray(
            np.float32(np.float64(x[0, idx]) * x[1 + idx].astype(np.float64)
                       + acc.astype(np.float64)), dtype=np.float32)
    return acc


def s_iter_start(k: int, idx: int) -> int:
    return 45 + 7 * idx


def s_post_start(k: int) -> int:
    return 50 + 7 * (k - 1)


def s_csetup_start(k: int) -> int:
    return s_post_start(k) + 5


def s_exit_index(k: int) -> int:
    return s_csetup_start(k) + 24


def build_s_words(k: int) -> list[int]:
    k = _s_require(k)
    words: list[int] = []
    words += list(UNARY_PROLOGUE_WORDS)      # 0..7
    words.append(COUNT_READ_WORD)            # 8
    words += list(A_SETUP_WORDS)             # 9..33
    words.append(D4C06_WORD)                 # 34
    words += list(PG1_INIT_WORDS)            # 35..44
    for idx in range(k):
        words += list(PG1_ITER_WORDS)        # 5 words per outer product
        if idx < k - 1:
            words += list(PG1_STEP_WORDS)    # 2 words between iterations
    words += list(PG1_POST_WORDS)            # a20, sync, sync7, sync3, marker
    words += list(C_SETUP_WORDS)
    words.append(W_EXIT)
    while len(words) % 16:
        words.append(W_NOP)
    return words


def s_check_words(words, k: int) -> list[str]:
    issues: list[str] = []

    def chk(cond: bool, msg: str):
        if not cond:
            issues.append(msg)

    k = _s_require(k)
    n = len(words)
    chk(n == S_WORDS[k], "text words %d != %d" % (n, S_WORDS[k]))
    if n != S_WORDS[k]:
        return issues
    chk(tuple(words[0:8]) == UNARY_PROLOGUE_WORDS, "stock unary prologue mismatch")
    chk(words[8] == COUNT_READ_WORD, "count read word (u64@slot4) mismatch")
    chk(tuple(words[9:34]) == A_SETUP_WORDS, "stock A setup slice mismatch")
    chk(words[34] == D4C06_WORD, "body marker not at 34")
    chk(tuple(words[35:45]) == PG1_INIT_WORDS, "init words 35..44 mismatch")
    for idx in range(k):
        st = s_iter_start(k, idx)
        chk(tuple(words[st:st + 5]) == PG1_ITER_WORDS,
            "iteration %d words mismatch at %d" % (idx, st))
        if idx < k - 1:
            chk(tuple(words[st + 5:st + 7]) == PG1_STEP_WORDS,
                "step %d words mismatch at %d" % (idx, st + 5))
    ps = s_post_start(k)
    chk(tuple(words[ps:ps + 5]) == PG1_POST_WORDS,
        "post words mismatch at %d" % ps)
    cs = s_csetup_start(k)
    chk(tuple(words[cs:cs + 24]) == C_SETUP_WORDS, "stock C setup slice mismatch")
    ex = s_exit_index(k)
    chk(words[ex] == W_EXIT, "EXIT not at %d" % ex)
    chk(all(w == W_NOP for w in words[ex + 1:]), "non-NOP padding after EXIT")
    chk(sum(1 for w in words if w == D4C06_WORD) == 2, "marker count != 2")
    a00s = [i for i, w in enumerate(words) if ((w >> 52) & 0xFFF) == 0xA00]
    a20s = [i for i, w in enumerate(words) if ((w >> 52) & 0xFFF) == 0xA20]
    exp_a00: list[int] = []
    for idx in range(k):
        st = s_iter_start(k, idx)
        exp_a00 += [st, st + 1]
    chk(a00s == exp_a00, "a00 positions %r != %r" % (a00s, exp_a00))
    chk(a20s == [ps], "a20 positions %r != [%d]" % (a20s, ps))
    chk(sum(1 for w in words if w == COUNT_READ_WORD) == 1,
        "count read count != 1")
    chk(not any((w >> 32) in (0xD44F7F02, 0xD54F7F02) for w in words),
        "unexpected d44/d54 early-exit")
    chk(not any(w == PG1_COUNT_UPDATE_WORD for w in words),
        "count update d02/13 0xC004 present")
    chk(not any((w >> 32) == 0xD4CFAF02 for w in words), "d4c/02 back-edge present")
    chk(not any(w in (PG1_S12_RESET, PG1_S13_RESET) for w in words),
        "s12/s13 count resets present")
    chk(not any(w == A.sync(0x01, 0, 0, 4) for w in words),
        "unexpected v1-style sync b5l=4 low=0")
    chk(not any(w == A.sync(0x01, 0, 0, 1) for w in words),
        "forbidden sync b5l=1 low=0")
    chk(sum(1 for w in words if w == W_SYNC_WAIT) == k + 1,
        "sync low=0x7000 count != k+1")
    return issues


def build_s_elf(k: int) -> tuple[bytes, list[int]]:
    k = _s_require(k)
    words = build_s_words(k)
    issues = s_check_words(words, k)
    if issues:
        raise GemmStaticError("S structure check failed for K=%d: %s"
                              % (k, "; ".join(issues)))
    a = A.Asm()
    a.words_raw(words)
    if A.make_abi(28, 10, DSMEM_UNITS, control_raw=0x2620, mode_raw=0x18) != UNARY_ABI:
        raise GemmStaticError("UNARY_ABI does not encode dsmem=%d units" % DSMEM_UNITS)
    kd = A.kernel_def(S_KERNELS[k], a, sreg=28, vreg=10, arg=PG1_KERNEL_ARG,
                      dsmem=DSMEM_BYTES, abi=UNARY_ABI, info=KERNEL_INFO,
                      control_raw=0x2620, mode_raw=0x18, align=128)
    elfb = A.build_elf([kd], module_name=S_MODULES[k])
    return elfb, words


def s_gen_plan(k: int, elf_name: str) -> str:
    k = _s_require(k)
    rows = S_INPUT_ROWS[k]
    p1a = "%d,%d,1" % (WIDTH, rows)
    p2a = "%d,%d,1,1" % (WIDTH, rows)
    p3a = "%d,%d,1,1" % (WIDTH, rows)
    p1c = "%d,1,1" % WIDTH
    p2c = "%d,1,1,1" % WIDTH
    p3c = "%d,1,1,1" % WIDTH
    return "\n".join([
        "# xmnpu P-G1-%s static-expanded gemm outer-product plan (K=%d; device_verified=false)"
        % ("S1" if k == 1 else "S2", k),
        "# stock unary prologue0..7 + count@slot4 read + stock A/C setup; no loop/back-edge",
        "buf inp %d zero" % s_input_bytes(k),
        "buf out %d zero" % OUTPUT_BYTES,
        "node n0 %s %s arg=tma:inp:3:0:%s:%s:%s arg=tma:out:3:1:%s:%s:%s arg=u64:%d "
        "block=512 dispatch=1 traversal=0 shared=0x20000"
        % (elf_name, S_KERNELS[k], p1a, p2a, p3a, p1c, p2c, p3c, k),
    ]) + "\n"


def s_contract(meta: dict) -> dict:
    k = meta["k"]
    ps = s_post_start(k)
    cs = s_csetup_start(k)
    ex = s_exit_index(k)
    rows = S_INPUT_ROWS[k]
    return {
        "template": meta["template"],
        "probe": meta["probe"],
        "kernel": meta["kernel"],
        "words": meta["words"],
        "sha256": {
            "elf": meta["sha256"],
            "plan": meta["plan_sha256"],
            "input": meta["input_sha256"],
            "expected": meta["expected_sha256"],
        },
        "required_words": [
            "words[0:8] == UNARY_PROLOGUE_WORDS (stock unary words0..7)",
            "word8 == 0xD02FAF1300006004 (d02/13 s250,[0x6004] u64 count read)",
            "words[9:34] == A_SETUP_WORDS (stock unary words9..33)",
            "word34 == 0xD4C00F0600000000 body marker",
            "words[35:45] == PG1 init 10 words (v0=4i, v4=0x800+4i, v5=0, "
            "v8=0x10000+4i, v6=0x800, v7=4, v1=0)",
            "K=%d static body: %d iterations of 5 words [a00 T=4 reg=2 low=0x04104000, "
            "a00 T=5 reg=3 low=0x04105000, sync(0x01,0x7000,0,4), f32 MUL v2=v2*v3, "
            "f32 ADD v1=v1+v2], with 2-word step [int add v4+=v6, int add v5+=v7] "
            "only between iterations" % (k, k),
            "post at word %d: a20 T=8 reg=1 low=0x04108000, sync(0x01,0x7000,0,4), "
            "sync7 0xD600070100000000, sync3 0xD600030200000000, marker 0xD4C00F0600000000"
            % ps,
            "words[%d:%d] == C_SETUP_WORDS (stock unary C setup)" % (cs, cs + 24),
            "word %d == EXIT; all following words NOP to 16-word alignment" % ex,
        ],
        "forbidden": [
            "d02/13 0xC004 count update (loop back-edge update)",
            "d4c/02 back-edge",
            "d44/d54 early-exit",
            "s12/s13 resets 0xD200CF0000000007 / 0xD200DF0000000007",
            "sync(0x01,0,0,1) b5l=1 low=0",
            "v1-style sync(0x01,0,0,4) low=0",
            "extra a00/a20/markers/count reads",
        ],
        "abi": meta["abi"],
        "plan": meta["plan"],
        "semantics": meta["semantics"],
        "negative_tests": "tools/test_xmnpu_p2_gemm_static.py::test_s_negatives",
    }


def build_s_variant(k: int) -> tuple[bytes, bytes, bytes, str, dict]:
    k = _s_require(k)
    elfb, words = build_s_elf(k)
    sha = hashlib.sha256(elfb).hexdigest()
    x = make_s_input(k)
    xb = x.astype("<f4").tobytes()
    yb = simulate_s(x, k).astype("<f4").tobytes()
    rows = S_INPUT_ROWS[k]
    ps = s_post_start(k)
    meta = {
        "k": k,
        "probe": "P-G1-S1" if k == 1 else "P-G1-S2",
        "template": "gemm_probe_static_f32",
        "device_verified": False,
        "kernel": S_KERNELS[k],
        "module": S_MODULES[k],
        "words": len(words),
        "elf_name": "probe_%s_%s.elf" % (S_KERNELS[k], sha[:10]),
        "sha256": sha,
        "elf_bytes": len(elfb),
        "text_bytes": len(words) * 8,
        "input_name": "gemm_static_s%d.input.bin" % k,
        "input_bytes": len(xb),
        "input_sha256": hashlib.sha256(xb).hexdigest(),
        "expected_name": "gemm_static_s%d.expected.bin" % k,
        "expected_bytes": len(yb),
        "expected_sha256": hashlib.sha256(yb).hexdigest(),
        "plan_name": "gemm_static_s%d.xkg" % k,
        "abi": {
            "sreg": 28, "vreg": 10, "dsmem_units": DSMEM_UNITS,
            "bss_bytes": DSMEM_BYTES, "control_raw": 0x2620, "mode_raw": 0x18,
            "info_word2": 7, "arg_raw": [0x0300, 0x0302, 0x0304],
            "abi_bytes": UNARY_ABI.hex(), "info_bytes": KERNEL_INFO.hex(),
            "arg_bytes": PG1_KERNEL_ARG.hex(),
        },
        "tma": {
            "A": {"slot": 0, "gid": 0, "box": "512x%d f32" % rows,
                  "p1": "512,%d,1" % rows, "p2": "512,%d,1,1" % rows,
                  "p3": "512,%d,1,1" % rows,
                  "window": "0x0000 (row0 @0x0000, B rows @0x0800+0x0800*k)"},
            "C": {"slot": 2, "gid": 1, "box": "512x1 f32",
                  "p1": "512,1,1", "p2": "512,1,1,1", "p3": "512,1,1,1",
                  "window": "0x10000"},
        },
        "semantics": ("acc=+0.0f; for k in range(%d): acc=rn(acc+rn(x[0,k]*x[1+k,i])); "
                      "out[i]=acc" % k),
        "layout": {
            "iter_starts": [s_iter_start(k, i) for i in range(k)],
            "post_start": ps,
            "c_setup_start": s_csetup_start(k),
            "exit": s_exit_index(k),
            "pad_nops": S_WORDS[k] - 1 - s_exit_index(k),
        },
        "plan": {
            "buffers": ["inp %d zero" % len(xb), "out %d zero" % len(yb)],
            "nodes": 1,
            "args": [
                "tma:inp:3:0:512,%d,1:512,%d,1,1:512,%d,1,1" % (rows, rows, rows),
                "tma:out:3:1:512,1,1:512,1,1,1:512,1,1,1",
                "u64:%d" % k,
            ],
            "launch": "block=512 dispatch=1 traversal=0 shared=0x20000",
        },
        "differences_vs_P_G1": [
            "removed P-G1 words 50..55 (int add v4+=v6, int add v5+=v7, "
            "movi_s_short(12,7), movi_s_short(13,7), d02/13 0xC004 count update, "
            "d4c/02 back-edge); the 5-word iteration repeats K times with the "
            "2-word step only between iterations",
            "kept word8 count read 0xD02FAF1300006004 and arg u64@slot4 fixed to K",
            "kept stock unary prologue0..7, A_SETUP, C_SETUP, markers, EXIT, "
            "ABI 1c0a00012026000018000000, arg 000302030403, info word2=7",
            ".bss=0x20000 (matches stock unary and guard-registered old S1 K1-K3; "
            "the frozen P-G1 ELF had .bss=0x80 against ABI dsmem=128 units)",
            "new kernel/module names and new ELF/plan SHAs; guard registration pending",
        ],
    }
    plan = s_gen_plan(k, meta["elf_name"])
    meta["plan_sha256"] = hashlib.sha256(plan.encode()).hexdigest()
    meta["contract"] = s_contract(meta)
    return elfb, xb, yb, plan, meta


def _write_s_files(out_dir: str, meta: dict, elfb: bytes, xb: bytes,
                   yb: bytes, plan: str) -> None:
    with open(os.path.join(out_dir, meta["elf_name"]), "wb") as fh:
        fh.write(elfb)
    with open(os.path.join(out_dir, meta["input_name"]), "wb") as fh:
        fh.write(xb)
    with open(os.path.join(out_dir, meta["expected_name"]), "wb") as fh:
        fh.write(yb)
    with open(os.path.join(out_dir, meta["plan_name"]), "w") as fh:
        fh.write(plan)


def emit_s1(out_dir: str | None = None) -> dict:
    out_dir = out_dir or S1_DIR_DEFAULT
    os.makedirs(out_dir, exist_ok=True)
    elfb, xb, yb, plan, meta = build_s_variant(1)
    _write_s_files(out_dir, meta, elfb, xb, yb, plan)
    with open(os.path.join(out_dir, "meta.json"), "w") as fh:
        json.dump(meta, fh, indent=2, sort_keys=True)
    return meta


def emit_s2(out_dir: str | None = None) -> dict:
    out_dir = out_dir or S2_DIR_DEFAULT
    os.makedirs(out_dir, exist_ok=True)
    variants = {}
    for k in (2, 4):
        elfb, xb, yb, plan, meta = build_s_variant(k)
        _write_s_files(out_dir, meta, elfb, xb, yb, plan)
        variants[str(k)] = meta
    out = {
        "probe": "P-G1-S2",
        "template": "gemm_probe_static_f32",
        "device_verified": False,
        "variants": variants,
    }
    with open(os.path.join(out_dir, "meta.json"), "w") as fh:
        json.dump(out, fh, indent=2, sort_keys=True)
    return out


def load_s_meta(k: int, out_dir: str | None = None) -> dict:
    k = _s_require(k)
    out_dir = out_dir or (S1_DIR_DEFAULT if k == 1 else S2_DIR_DEFAULT)
    with open(os.path.join(out_dir, "meta.json")) as fh:
        meta = json.load(fh)
    return meta if k == 1 else meta["variants"][str(k)]


# ---------------------------------------------------------------------------
# P-G1-S1b: geometry-matched static K=1 control.
#
# S1 used A box 512x4 / C box 512x1 against the stock unary A_SETUP/C_SETUP
# (f00=0x1700c / f10=0x100c, both 8-row geometry).  S1b keeps the S1 kernel
# words exactly (80 words, no loop/back-edge, count read at word 8) but sets
# A and C TMA boxes to 8 rows and gives the buffers 8-row storage.  The kernel
# datapath is elementwise (602/00 MUL mode=1 is vreg/vreg, not a broadcast),
# so input row0 is a constant vector a; row1 is B.  The reference is the real
# elementwise path: acc=+0.0f; prod=rn(x[0]*x[1]); out=rn(acc+prod).
#
# The kernel computes C row0 only.  The 8-row C TMA store copies rows 1..7
# from uncomputed SMEM; those rows are undefined and are not compared.
# ---------------------------------------------------------------------------

S1B_DIR_DEFAULT = os.path.join(ELFS_DIR_DEFAULT, "s1b")
S1B_KERNEL = "ProbeGemmOuterStaticK1bF32"
S1B_MODULE = "probe_p2_gemm_static_s1b.mida"
S1B_TEMPLATE = "gemm_probe_static_s1b_f32"
S1B_ROWS = 8
S1B_INPUT_SEED = 20261225
S1B_INPUT_BYTES = S1B_ROWS * WIDTH * 4
S1B_OUTPUT_BYTES = S1B_ROWS * WIDTH * 4
S1B_EXPECTED_BYTES = WIDTH * 4


def make_s1b_input():
    """8x512 f32 input: row0 = constant a (all lanes), row1 = B.

    Rows 2..7 are deterministic padding; the kernel's TMA A box loads them
    into the A window but the body only consumes row0 (T=5) and row1 (T=4).
    """
    import numpy as np

    rng = np.random.default_rng(S1B_INPUT_SEED)
    x = rng.standard_normal((S1B_ROWS, WIDTH)).astype(np.float32)
    x[0, :] = np.float32(-1.5)
    x[1, 0] = np.float32(-0.0)
    x[1, 1] = np.float32(1e20)
    x[1, 2] = np.float32(2.0)
    x[2, 2] = np.float32(-2.5)
    x[3, 3] = np.float32(1e-30)
    x[4, 4] = np.float32(0.25)
    x[5, 5] = np.float32(1e-20)
    return np.ascontiguousarray(x, dtype=np.float32)


def simulate_s1b(x):
    """Independent numpy reference for the real kernel datapath.

    The kernel does elementwise MUL(v2, v3) then ADD(v1, v2) with v1=+0.0,
    where v2=A row1 (B) and v3=A row0 (a).  With row0 constant this equals the
    outer product a*B, but the reference intentionally does NOT assume a
    broadcast: it multiplies the two 512-lane rows elementwise.
    """
    import numpy as np

    x = np.asarray(x, dtype=np.float32)
    if x.shape != (S1B_ROWS, WIDTH):
        raise GemmStaticError("S1b input must be (%d, %d), got %r"
                              % (S1B_ROWS, WIDTH, x.shape))
    acc = np.zeros(WIDTH, dtype=np.float32)
    prod = np.multiply(x[0], x[1], dtype=np.float32)
    return np.asarray(np.add(acc, prod, dtype=np.float32), dtype=np.float32)


def build_s1b_words() -> list[int]:
    words = list(build_s_words(1))
    if len(words) != 80:
        raise GemmStaticError("S1b expected 80 words, got %d" % len(words))
    return words


def s1b_check_words(words) -> list[str]:
    issues = list(s_check_words(words, 1))
    if len(words) == 80:
        if words[8] != COUNT_READ_WORD:
            issues.append("S1b word8 is not the P-G1 count read")
        if words[34] != D4C06_WORD:
            issues.append("S1b word34 is not the body marker")
        if words[79] != W_EXIT:
            issues.append("S1b word79 is not EXIT")
    return issues


def build_s1b_elf() -> tuple[bytes, list[int]]:
    words = build_s1b_words()
    issues = s1b_check_words(words)
    if issues:
        raise GemmStaticError("S1b structure check failed: %s"
                              % "; ".join(issues))
    a = A.Asm()
    a.words_raw(words)
    if A.make_abi(28, 10, DSMEM_UNITS, control_raw=0x2620, mode_raw=0x18) != UNARY_ABI:
        raise GemmStaticError("UNARY_ABI does not encode dsmem=%d units" % DSMEM_UNITS)
    kd = A.kernel_def(S1B_KERNEL, a, sreg=28, vreg=10, arg=PG1_KERNEL_ARG,
                      dsmem=DSMEM_BYTES, abi=UNARY_ABI, info=KERNEL_INFO,
                      control_raw=0x2620, mode_raw=0x18, align=128)
    elfb = A.build_elf([kd], module_name=S1B_MODULE)
    return elfb, words


def s1b_gen_plan(elf_name: str) -> str:
    rows = S1B_ROWS
    p1a = "%d,%d,1" % (WIDTH, rows)
    p2a = "%d,%d,1,1" % (WIDTH, rows)
    p3a = "%d,%d,1,1" % (WIDTH, rows)
    return "\n".join([
        "# xmnpu P-G1-S1b geometry-matched static gemm control (K=1; device_verified=false)",
        "# stock unary prologue0..7 + count@slot4 read + stock A/C setup; no loop/back-edge",
        "# A/C TMA boxes are 512x8 (stock unary f00=0x1700c / f10=0x100c geometry);",
        "# kernel computes C row0 only; C rows 1..7 are undefined and not compared",
        "buf inp %d zero" % S1B_INPUT_BYTES,
        "buf out %d zero" % S1B_OUTPUT_BYTES,
        "node n0 %s %s arg=tma:inp:3:0:%s:%s:%s arg=tma:out:3:1:%s:%s:%s arg=u64:1 "
        "block=512 dispatch=1 traversal=0 shared=0x20000"
        % (elf_name, S1B_KERNEL, p1a, p2a, p3a, p1a, p2a, p3a),
    ]) + "\n"


def s1b_check_plan(plan: str, elf_name: str | None = None) -> list[str]:
    issues: list[str] = []
    lines = [l.strip() for l in plan.splitlines()
             if l.strip() and not l.lstrip().startswith("#")]
    if len(lines) != 3:
        issues.append("plan must have 3 non-comment lines (2 buf + 1 node), got %d"
                      % len(lines))
        return issues
    if "buf inp %d zero" % S1B_INPUT_BYTES not in lines:
        issues.append("plan input buffer is not inp %d zero" % S1B_INPUT_BYTES)
    if "buf out %d zero" % S1B_OUTPUT_BYTES not in lines:
        issues.append("plan output buffer is not out %d zero" % S1B_OUTPUT_BYTES)
    nodes = [l for l in lines if l.startswith("node ")]
    if len(nodes) != 1:
        issues.append("plan must have exactly one node, got %d" % len(nodes))
        return issues
    node = nodes[0]
    if elf_name and (" " + elf_name + " ") not in node:
        issues.append("plan node does not reference ELF %s" % elf_name)
    if (" " + S1B_KERNEL + " ") not in node:
        issues.append("plan node does not reference kernel %s" % S1B_KERNEL)
    tma_args = [a for a in node.split() if a.startswith("arg=tma:")]
    if len(tma_args) != 2:
        issues.append("plan must have 2 TMA args, got %d" % len(tma_args))
    seen = set()
    for arg in tma_args:
        parts = arg.split(":")
        if len(parts) != 7:
            issues.append("malformed TMA arg %r" % arg)
            continue
        name, gid = parts[1], parts[3]
        seen.add(name)
        if name not in ("inp", "out"):
            issues.append("unexpected TMA buffer %r" % name)
        for geom in parts[4:7]:
            dims = geom.split(",")
            if len(dims) < 2 or dims[0] != str(WIDTH) or dims[1] != str(S1B_ROWS):
                issues.append("TMA %s geometry %r is not %dx%d"
                              % (name, geom, WIDTH, S1B_ROWS))
    if seen != {"inp", "out"}:
        issues.append("TMA buffers are %r, expected inp+out" % sorted(seen))
    if "arg=u64:1 " not in node:
        issues.append("plan must bind arg=u64:1")
    if "arg=u32:" in node:
        issues.append("plan must not use arg=u32")
    if "block=512 dispatch=1 traversal=0 shared=0x20000" not in node:
        issues.append("plan launch line is not block=512 dispatch=1 traversal=0 shared=0x20000")
    return issues


def s1b_contract(meta: dict) -> dict:
    c = s_contract(meta)
    c["negative_tests"] = "tools/test_xmnpu_p2_gemm_static.py::test_s1b_negatives"
    c["required_words"] += [
        "plan A/C TMA boxes are 512x8 (stock unary A_SETUP f00=0x1700c / "
        "C_SETUP f10=0x100c 8-row geometry)",
        "input buffer 16384B (8 rows), output buffer 16384B (8 rows), "
        "expected 2048B row0 only, compare out[0:2048]",
        "A row0 is constant a on all 512 lanes, A row1 is B, A rows 2..7 are "
        "loaded unused; C rows 1..7 are stored undefined and not compared",
        "CPU reference is elementwise: acc=+0.0f; prod=rn(x[0]*x[1]); out=rn(acc+prod)",
    ]
    c["forbidden"] += [
        "plan A box rows != 8 or C box rows != 8",
        "input buffer != 16384B or output buffer != 16384B",
        "comparing C rows 1..7 (undefined)",
    ]
    c["geometry"] = meta["geometry"]
    c["compare"] = meta["compare"]
    c["differences_vs_S1"] = meta["differences_vs_S1"]
    c["differences_vs_static8"] = meta["differences_vs_static8"]
    return c


def build_s1b_variant() -> tuple[bytes, bytes, bytes, str, dict]:
    elfb, words = build_s1b_elf()
    sha = hashlib.sha256(elfb).hexdigest()
    x = make_s1b_input()
    xb = x.astype("<f4").tobytes()
    yb = simulate_s1b(x).astype("<f4").tobytes()
    meta = {
        "k": 1,
        "probe": "P-G1-S1b",
        "template": S1B_TEMPLATE,
        "device_verified": False,
        "kernel": S1B_KERNEL,
        "module": S1B_MODULE,
        "words": len(words),
        "elf_name": "probe_%s_%s.elf" % (S1B_KERNEL, sha[:10]),
        "sha256": sha,
        "elf_bytes": len(elfb),
        "text_bytes": len(words) * 8,
        "input_name": "gemm_static_s1b.input.bin",
        "input_bytes": len(xb),
        "input_sha256": hashlib.sha256(xb).hexdigest(),
        "expected_name": "gemm_static_s1b.expected.bin",
        "expected_bytes": len(yb),
        "expected_sha256": hashlib.sha256(yb).hexdigest(),
        "plan_name": "gemm_static_s1b.xkg",
        "abi": {
            "sreg": 28, "vreg": 10, "dsmem_units": DSMEM_UNITS,
            "bss_bytes": DSMEM_BYTES, "control_raw": 0x2620, "mode_raw": 0x18,
            "info_word2": 7, "arg_raw": [0x0300, 0x0302, 0x0304],
            "abi_bytes": UNARY_ABI.hex(), "info_bytes": KERNEL_INFO.hex(),
            "arg_bytes": PG1_KERNEL_ARG.hex(),
        },
        "tma": {
            "A": {"slot": 0, "gid": 0, "box": "512x8 f32",
                  "p1": "512,8,1", "p2": "512,8,1,1", "p3": "512,8,1,1",
                  "window": "0x0000 (row0 @0x0000 constant a, row1 @0x0800 B, "
                            "rows 2..7 loaded unused)"},
            "C": {"slot": 2, "gid": 1, "box": "512x8 f32",
                  "p1": "512,8,1", "p2": "512,8,1,1", "p3": "512,8,1,1",
                  "window": "0x10000 (row0 @0x10000 computed, rows 1..7 stored undefined)"},
        },
        "semantics": ("acc=+0.0f; prod=rn(x[0,i]*x[1,i]); out[0,i]=rn(acc+prod); "
                      "x[0,:] is constant a on all 512 lanes; 602/00 MUL mode=1 is "
                      "elementwise vreg/vreg (not scalar broadcast); C rows 1..7 undefined"),
        "layout": {
            "iter_starts": [45],
            "post_start": 50,
            "c_setup_start": 55,
            "exit": 79,
            "pad_nops": 0,
        },
        "plan": {
            "buffers": ["inp %d zero" % len(xb), "out %d zero" % S1B_OUTPUT_BYTES],
            "nodes": 1,
            "args": [
                "tma:inp:3:0:512,8,1:512,8,1,1:512,8,1,1",
                "tma:out:3:1:512,8,1:512,8,1,1:512,8,1,1",
                "u64:1",
            ],
            "launch": "block=512 dispatch=1 traversal=0 shared=0x20000",
        },
        "geometry": {
            "A_box": "512x8 f32",
            "C_box": "512x8 f32",
            "input_rows": S1B_ROWS,
            "output_rows": S1B_ROWS,
            "input_bytes": S1B_INPUT_BYTES,
            "output_bytes": S1B_OUTPUT_BYTES,
            "expected_bytes": S1B_EXPECTED_BYTES,
            "computed_output_rows": [0],
            "compared_output_rows": [0],
            "undefined_output_rows": [1, 2, 3, 4, 5, 6, 7],
            "kernel_a_rows_used": [0, 1],
            "kernel_a_rows_loaded_unused": [2, 3, 4, 5, 6, 7],
            "tma_store_rows": 8,
            "note": "the 8-row C TMA store copies rows 0..7 from SMEM; only "
                    "row0 was computed; rows 1..7 are undefined and not compared",
        },
        "compare": {
            "rows": [0],
            "bytes": S1B_EXPECTED_BYTES,
            "note": "compare out[0:2048] with expected; rows 1..7 not compared",
        },
        "input_row_layout": {
            "row0": "constant a=-1.5 on all 512 lanes",
            "row1": "B vector; edge values at lanes 0..2: -0.0, 1e20, 2.0",
            "rows2..7": "TMA-loaded into the A window but unused by the kernel; "
                        "deterministic padding with edge values at (2,2),(3,3),(4,4),(5,5)",
            "seed": S1B_INPUT_SEED,
        },
        "differences_vs_S1": [
            "kernel words identical (80 words); kernel/module names changed so "
            "the ELF has a new SHA",
            "plan A box 512x8 (S1: 512x4); C box 512x8 (S1: 512x1)",
            "input buffer 16384B (S1: 8192B); output buffer 16384B (S1: 2048B)",
            "input row0 constant a on all 512 lanes (S1: random); seed 20261225 "
            "(S1: 20261222)",
            "CPU reference is elementwise row0*row1 (S1: scalar a*B); expected "
            "is row0 only 2048B",
            "only out[0:2048] is compared; output rows 1..7 are undefined",
        ],
        "differences_vs_static8": [
            "prologue 0..7, A_SETUP 9..33, marker 34, C_SETUP (24 words) are "
            "word-for-word stock unary / static8",
            "word8 is the P-G1 count read 0xD02FAF1300006004 (kept, not used for "
            "control); static8/stock has d44 early-exit at word8",
            "body is one outer product MUL+ADD (80 words total); static8 is 144 "
            "words with 8 ABS->ADD",
            "ABI vreg=10 and 3-arg 000302030403; static8 ABI vreg=11 and 4-arg "
            "0003020304020502",
            "plan A/C box 512x8, buffers 16384/16384, launch block=512 dispatch=1 "
            "traversal=0 shared=0x20000 match static8 (buffer names inp/out vs a/c)",
            "static8 writes all 8 C rows; S1b computes C row0 only, rows 1..7 undefined",
        ],
    }
    plan = s1b_gen_plan(meta["elf_name"])
    issues = s1b_check_plan(plan, meta["elf_name"])
    if issues:
        raise GemmStaticError("S1b plan check failed: %s" % "; ".join(issues))
    meta["plan_sha256"] = hashlib.sha256(plan.encode()).hexdigest()
    meta["contract"] = s1b_contract(meta)
    return elfb, xb, yb, plan, meta


def emit_s1b(out_dir: str | None = None) -> dict:
    out_dir = out_dir or S1B_DIR_DEFAULT
    os.makedirs(out_dir, exist_ok=True)
    elfb, xb, yb, plan, meta = build_s1b_variant()
    _write_s_files(out_dir, meta, elfb, xb, yb, plan)
    with open(os.path.join(out_dir, "meta.json"), "w") as fh:
        json.dump(meta, fh, indent=2, sort_keys=True)
    names = sorted([meta["elf_name"], meta["plan_name"], meta["input_name"],
                    meta["expected_name"], "meta.json"])
    lines = []
    for name in names:
        with open(os.path.join(out_dir, name), "rb") as fh:
            data = fh.read()
        lines.append("%s  %s" % (hashlib.sha256(data).hexdigest(), name))
    with open(os.path.join(out_dir, "SHA256SUMS"), "w") as fh:
        fh.write("\n".join(lines) + "\n")
    return meta


def load_s1b_meta(out_dir: str | None = None) -> dict:
    out_dir = out_dir or S1B_DIR_DEFAULT
    with open(os.path.join(out_dir, "meta.json")) as fh:
        return json.load(fh)


# ---------------------------------------------------------------------------
# P-G1-S1c: three single-variable controls against the device-PASS v5 static8.
#
#   a: static8 144 words byte-identical, only the k_arg layout changes
#      (4 args -> 3 args: A@slot0, C@slot2, u64 count@slot4) and plan args
#      change u32:0 u32:0 -> u64:1.  Isolates the 3-arg/u64 argument layout.
#   b: 4 args/k_arg/plan unchanged; only word8 changes from the stock d44
#      early-exit to the P-G1 count read d02/13 0x6004.  Isolates word8.
#   c: stock static8 skeleton (4 args, word8 d44, stock cleanup d44 restored)
#      with S1b's 20-word body and stock cleanup; geometry 512x8, A row0
#      constant a, row1 B; elementwise row0*row1; compare row0 only.
#      Isolates the data path from the count-read/3-arg skeleton.
#
# All three use the static8 ABI (vreg 11, dsmem 128 units, .dsmem symbol) and
# 8-row TMA boxes.  New kernel/module/plan names give each control a new SHA.
# No device execution, no guard registration here.
# ---------------------------------------------------------------------------
S1C_DIR_DEFAULT = os.path.join(ELFS_DIR_DEFAULT, "s1c")
S1C_VARIANTS = ("a", "b", "c")
S1C_ROWS = 8
S1C_ABI = bytes.fromhex("1c0b00012026000018000000")  # sreg28/vreg11/dsmem128
S1C_KERNELS = {
    "a": "ProbeGemmStaticS1cAArgsU64F32",
    "b": "ProbeGemmStaticS1cBCountReadF32",
    "c": "ProbeGemmStaticS1cCBodyOnlyF32",
}
S1C_MODULES = {
    "a": "probe_p2_gemm_static_s1c_a.mida",
    "b": "probe_p2_gemm_static_s1c_b.mida",
    "c": "probe_p2_gemm_static_s1c_c.mida",
}
S1C_TEMPLATES = {
    "a": "gemm_probe_static_s1c_a_f32",
    "b": "gemm_probe_static_s1c_b_f32",
    "c": "gemm_probe_static_s1c_c_f32",
}
S1C_GEOMETRY = "512,8,1:512,8,1,1:512,8,1,1"
S1C_S1B_BODY = slice(35, 55)


def _s1c_require(variant: str) -> str:
    if variant not in S1C_VARIANTS:
        raise GemmStaticError("S1c variant must be one of %r" % (S1C_VARIANTS,))
    return variant


def s1c_arg_bytes(variant: str) -> bytes:
    variant = _s1c_require(variant)
    return PG1_KERNEL_ARG if variant == "a" else KERNEL_ARG


def make_s1c_input(variant: str):
    variant = _s1c_require(variant)
    if variant in ("a", "b"):
        # exact static8 device-PASS input (seed 20261223, 8x512 standard normal)
        return V5.make_input("static8")
    return make_s1b_input()


def simulate_s1c(variant: str, x):
    variant = _s1c_require(variant)
    if variant in ("a", "b"):
        return V5.reference_add1(x)
    return simulate_s1b(x)


def build_s1c_words(variant: str) -> list[int]:
    variant = _s1c_require(variant)
    if variant in ("a", "b"):
        words = list(V5.build_static8_words())
        if variant == "b":
            words[8] = COUNT_READ_WORD
        return words
    stock = list(V5.STOCK_UNARY_WORDS)
    body = list(build_s1b_words())[S1C_S1B_BODY]
    words = (
        stock[0:35] + body + stock[102:106] + stock[106:130] + [stock[130]]
    )
    if len(words) != 84:
        raise GemmStaticError("S1c-c base length %d != 84" % len(words))
    while len(words) < 144:
        words.append(W_NOP)
    return words


def s1c_check_words(variant: str, words) -> list[str]:
    issues: list[str] = []

    def chk(cond: bool, msg: str):
        if not cond:
            issues.append(msg)

    variant = _s1c_require(variant)
    static8 = list(V5.build_static8_words())
    stock = list(V5.STOCK_UNARY_WORDS)
    n = len(words)
    chk(n == 144, "text words %d != 144" % n)
    if n != 144:
        return issues
    if variant == "a":
        chk(words == static8,
            "S1c-a words must be byte-identical to v5 static8 words")
        chk(sum(1 for w in words if w == COUNT_READ_WORD) == 0,
            "S1c-a must not contain the count read")
        chk(words[8] == stock[8] and words[106] == stock[105],
            "S1c-a d44 slots must stay static8/stock")
    elif variant == "b":
        exp = list(static8)
        exp[8] = COUNT_READ_WORD
        chk(words == exp,
            "S1c-b must be static8 with only word8 replaced by the count read")
        chk(sum(1 for w in words if w == COUNT_READ_WORD) == 1,
            "S1c-b count read count != 1")
        chk(words[106] == stock[105], "S1c-b cleanup d44 must stay stock")
    else:
        chk(tuple(words[0:35]) == tuple(stock[0:35]),
            "S1c-c words[0:35] must equal stock unary words[0:35]")
        s1b = list(build_s1b_words())
        chk(words[35:55] == s1b[35:55],
            "S1c-c body 35..54 must equal the S1b body")
        chk(words[55:59] == stock[102:106],
            "S1c-c cleanup 55..58 must be the stock cleanup words")
        chk(words[59:83] == stock[106:130],
            "S1c-c C_SETUP 59..82 must be the stock C setup")
        chk(words[83] == stock[130], "S1c-c EXIT must be at word83")
        chk(all(w == W_NOP for w in words[84:]),
            "S1c-c words after EXIT must be NOP padding")
        chk(words[8] == stock[8], "S1c-c word8 must be stock d44")
        chk(words[58] == stock[105], "S1c-c cleanup d44 must be stock word105")
        chk(sum(1 for w in words if w == COUNT_READ_WORD) == 0,
            "S1c-c must not contain the count read")
        chk(sum(1 for w in words if w == D4C06_WORD) == 2,
            "S1c-c marker count != 2")
        a00s = [i for i, w in enumerate(words) if ((w >> 52) & 0xFFF) == 0xA00]
        a20s = [i for i, w in enumerate(words) if ((w >> 52) & 0xFFF) == 0xA20]
        chk(a00s == [45, 46], "S1c-c a00 positions %r != [45, 46]" % a00s)
        chk(a20s == [50], "S1c-c a20 positions %r != [50]" % a20s)
        chk(sum(1 for w in words if w == W_SYNC_WAIT) == 2,
            "S1c-c sync low=0x7000 count != 2")
    chk(not any((w >> 32) == 0xD4CFAF02 for w in words),
        "unexpected d4c/02 back-edge")
    chk(not any(w == A.sync(0x01, 0, 0, 4) for w in words),
        "unexpected v1-style sync b5l=4 low=0")
    chk(not any(w == A.sync(0x01, 0, 0, 1) for w in words),
        "unexpected sync b5l=1 low=0")
    if variant in ("a", "b"):
        chk(not any(w == PG1_COUNT_UPDATE_WORD for w in words),
            "count update word present")
        chk(not any((w >> 32) == 0xD54F7F02 for w in words),
            "unexpected d54")
    return issues


def s1c_gen_plan(variant: str, elf_name: str) -> str:
    variant = _s1c_require(variant)
    if variant == "a":
        desc = ("# S1c-a: static8 144 words unchanged; 3-arg/u64@slot4 layout only")
        args = ("arg=tma:a:3:0:%s arg=tma:c:3:1:%s arg=u64:1"
                % (S1C_GEOMETRY, S1C_GEOMETRY))
    elif variant == "b":
        desc = ("# S1c-b: static8 4-arg/plan unchanged; word8 d44 -> count read")
        args = ("arg=tma:a:3:0:%s arg=tma:c:3:1:%s arg=u32:0 arg=u32:0"
                % (S1C_GEOMETRY, S1C_GEOMETRY))
    else:
        desc = ("# S1c-c: stock static8 skeleton + cleanup with S1b one-product body")
        args = ("arg=tma:a:3:0:%s arg=tma:c:3:1:%s arg=u32:0 arg=u32:0"
                % (S1C_GEOMETRY, S1C_GEOMETRY))
    return "\n".join([
        "# xmnpu P-G1-S1c-%s single-variable static control (device_verified=false)"
        % variant,
        desc,
        "# A/C boxes 512x8 (stock unary f00=0x1700c / f10=0x100c geometry)",
        "buf a %d zero" % (S1C_ROWS * WIDTH * 4),
        "buf c %d zero" % (S1C_ROWS * WIDTH * 4),
        "node n0 %s %s %s block=512 dispatch=1 traversal=0 shared=0x20000"
        % (elf_name, S1C_KERNELS[variant], args),
    ]) + "\n"


def s1c_check_plan(variant: str, plan: str, elf_name: str | None = None) -> list[str]:
    issues: list[str] = []
    variant = _s1c_require(variant)
    lines = [l.strip() for l in plan.splitlines()
             if l.strip() and not l.lstrip().startswith("#")]
    if len(lines) != 3:
        issues.append("plan must have 3 non-comment lines (2 buf + 1 node), got %d"
                      % len(lines))
        return issues
    if "buf a %d zero" % (S1C_ROWS * WIDTH * 4) not in lines:
        issues.append("plan input buffer is not a 16384 zero")
    if "buf c %d zero" % (S1C_ROWS * WIDTH * 4) not in lines:
        issues.append("plan output buffer is not c 16384 zero")
    nodes = [l for l in lines if l.startswith("node ")]
    if len(nodes) != 1:
        issues.append("plan must have exactly one node, got %d" % len(nodes))
        return issues
    node = nodes[0]
    if elf_name and (" " + elf_name + " ") not in node:
        issues.append("plan node does not reference ELF %s" % elf_name)
    if (" " + S1C_KERNELS[variant] + " ") not in node:
        issues.append("plan node does not reference kernel %s" % S1C_KERNELS[variant])
    tma_args = [a for a in node.split() if a.startswith("arg=tma:")]
    if len(tma_args) != 2:
        issues.append("plan must have 2 TMA args, got %d" % len(tma_args))
    seen = set()
    for arg in tma_args:
        parts = arg.split(":")
        if len(parts) != 7:
            issues.append("malformed TMA arg %r" % arg)
            continue
        name, gid = parts[1], parts[3]
        seen.add((name, gid))
        for geom in parts[4:7]:
            dims = geom.split(",")
            if len(dims) < 2 or dims[0] != str(WIDTH) or dims[1] != str(S1C_ROWS):
                issues.append("TMA %s geometry %r is not %dx%d"
                              % (name, geom, WIDTH, S1C_ROWS))
    if seen != {("a", "0"), ("c", "1")}:
        issues.append("TMA buffers/gids %r, expected a:0+c:1" % sorted(seen))
    if variant == "a":
        if "arg=u64:1 " not in node:
            issues.append("plan must bind arg=u64:1")
        if "arg=u32:" in node:
            issues.append("plan must not use arg=u32")
    else:
        if "arg=u32:0 arg=u32:0" not in node:
            issues.append("plan must bind two arg=u32:0 slots")
        if "arg=u64:" in node:
            issues.append("plan must not use arg=u64")
    if "block=512 dispatch=1 traversal=0 shared=0x20000" not in node:
        issues.append("plan launch line is not block=512 dispatch=1 traversal=0 shared=0x20000")
    return issues


def build_s1c_elf(variant: str) -> tuple[bytes, list[int]]:
    variant = _s1c_require(variant)
    words = build_s1c_words(variant)
    issues = s1c_check_words(variant, words)
    if issues:
        raise GemmStaticError("S1c-%s structure check failed: %s"
                              % (variant, "; ".join(issues)))
    if A.make_abi(28, 11, DSMEM_UNITS, control_raw=0x2620, mode_raw=0x18) != S1C_ABI:
        raise GemmStaticError("S1C_ABI does not encode sreg28/vreg11/dsmem%d"
                              % DSMEM_UNITS)
    a = A.Asm()
    a.words_raw(words)
    kd = A.kernel_def(S1C_KERNELS[variant], a, sreg=28, vreg=11,
                      arg=s1c_arg_bytes(variant), dsmem=DSMEM_BYTES,
                      abi=S1C_ABI, info=KERNEL_INFO, control_raw=0x2620,
                      mode_raw=0x18, align=128)
    mbuild = E.MidaElf(module_name=S1C_MODULES[variant])
    mbuild.syms = [
        E.Sym("", 0, 0, "undef", 0, 0),
        E.Sym(S1C_MODULES[variant], 4, 0, "abs", 0, 0),
        E.Sym(S1C_KERNELS[variant], 0x12, 0,
              "ktext:" + S1C_KERNELS[variant], 0, len(kd.text)),
        E.Sym("llvm.xmnpu.kernel.%s.dsmem" % S1C_KERNELS[variant], 0x01, 0,
              "bss", 0, DSMEM_BYTES),
    ]
    mbuild.kernels = [
        E.Kernel(name=kd.name, text=kd.text, abi=kd.abi, info=kd.info,
                 arg=kd.arg, dsmem=kd.dsmem)
    ]
    elfb = mbuild.build()
    m = E.MidaElf.parse(elfb)
    if len(m.kernels) != 1 or m.kernels[0].name != S1C_KERNELS[variant]:
        raise GemmStaticError("S1c-%s ELF kernel name mismatch" % variant)
    pk = m.kernels[0]
    if (pk.arg != s1c_arg_bytes(variant) or pk.abi != S1C_ABI
            or pk.info != KERNEL_INFO or pk.dsmem != DSMEM_BYTES):
        raise GemmStaticError("S1c-%s ELF metadata mismatch" % variant)
    return elfb, words


def s1c_contract(meta: dict) -> dict:
    v = meta["variant"]
    required = [x for x in [
        "single kernel %s, %d words (%dB text + 128B align)"
        % (meta["kernel"], meta["words"], meta["text_bytes"]),
        "k_arg = %s; k_abi = %s; info = %s; .bss = 0x20000 with "
        "llvm.xmnpu.kernel.%s.dsmem symbol"
        % (meta["abi"]["arg_bytes"], meta["abi"]["abi_bytes"],
           meta["abi"]["info_bytes"], meta["kernel"]),
        "plan: buf a/c 16384 zero; args %s; block=512 dispatch=1 traversal=0 "
        "shared=0x20000; A/C boxes 512x8"
        % (" + ".join(meta["plan"]["args"])),
    ]]
    if v == "a":
        required += [
            "words[0:144] byte-identical to v5 static8 (device PASS) words",
            "no count read, no d02; only stock d44 at words 8 and 106",
            "only difference vs static8: k_arg 4-arg -> 3-arg 000302030403 "
            "(A@0, C@2, u64@4) and plan args u32:0 u32:0 -> u64:1",
            "input/expected identical to static8: y = x + 1.0f on all 8 rows "
            "(16384B each)",
        ]
    elif v == "b":
        required += [
            "words = v5 static8 words except word8 = 0xD02FAF1300006004 "
            "(count read u64@slot4)",
            "k_arg stays 4-arg 0003020304020502; plan args stay u32:0 u32:0; "
            "count read value is 0 from slots 4+5 and s250 is unused",
            "input/expected identical to static8: y = x + 1.0f on all 8 rows "
            "(16384B each)",
        ]
    else:
        required += [
            "words[0:35] stock unary (prologue, word8 d44, A_SETUP, marker34)",
            "words[35:55] == S1b body (init 35..44 + one outer product 45..49 + "
            "post 50..54)",
            "words[55:59] stock cleanup (incl. d44 word58 -> last C_SETUP word); "
            "words[59:83] stock C_SETUP; word83 EXIT; words[84:144] NOP",
            "4-arg layout k_arg 0003020304020502, marker count 2 (34, 54), "
            "a00 at 45/46, a20 at 50, sync low=0x7000 at 47/51",
            "input = S1b 8x512 (row0 constant a=-1.5, row1 B); expected = "
            "elementwise row0*row1 row0 only (2048B); compare out[0:2048]",
        ]
    forbidden = [
        "d4c/02 back-edge or any loop",
        "d02/13 0xC004 count update",
        "sync b5l=4 low=0 or b5l=1 low=0",
        "plan A/C box rows != 8, buffers other than a/c 16384, or launch "
        "block/dispatch/traversal/shared != 512/1/0/0x20000",
        "any k_arg/k_abi/info/dsmem other than the values pinned in sha256/meta",
        "device execution before kc-guard3 exact registration and a lead-approved "
        "single window",
    ]
    if v == "a":
        forbidden += ["any word difference from static8", "u32 arg slots or u64 absent"]
    elif v == "b":
        forbidden += ["count read anywhere except word8", "any other word difference from static8"]
    else:
        forbidden += [
            "any count read, any static8 ABS/ADD row body, or missing stock cleanup",
            "comparing output rows 1..7",
        ]
    return {
        "template": meta["template"],
        "probe": meta["probe"],
        "variant": v,
        "kernel": meta["kernel"],
        "words": meta["words"],
        "sha256": {
            "elf": meta["sha256"],
            "plan": meta["plan_sha256"],
            "input": meta["input_sha256"],
            "expected": meta["expected_sha256"],
        },
        "required": required,
        "forbidden": forbidden,
        "abi": meta["abi"],
        "plan": meta["plan"],
        "geometry": meta["geometry"],
        "compare": meta["compare"],
        "semantics": meta["semantics"],
        "differences_vs_static8": meta["differences_vs_static8"],
        "differences_vs_s1b": meta["differences_vs_s1b"],
        "negative_tests": "tools/test_xmnpu_p2_gemm_static.py::test_s1c_negatives",
        "artifact_dir": os.path.join(S1C_DIR_DEFAULT, v),
    }


def build_s1c_variant(variant: str) -> tuple[bytes, bytes, bytes, str, dict]:
    variant = _s1c_require(variant)
    elfb, words = build_s1c_elf(variant)
    sha = hashlib.sha256(elfb).hexdigest()
    x = make_s1c_input(variant)
    xb = x.astype("<f4").tobytes()
    yb = simulate_s1c(variant, x).astype("<f4").tobytes()
    full_rows = variant in ("a", "b")
    rows = list(range(S1C_ROWS))
    compared = rows if full_rows else [0]
    undefined = [] if full_rows else rows[1:]
    meta = {
        "variant": variant,
        "probe": "P-G1-S1c-" + variant,
        "template": S1C_TEMPLATES[variant],
        "device_verified": False,
        "kernel": S1C_KERNELS[variant],
        "module": S1C_MODULES[variant],
        "words": len(words),
        "elf_name": "probe_%s_%s.elf" % (S1C_KERNELS[variant], sha[:10]),
        "sha256": sha,
        "elf_bytes": len(elfb),
        "text_bytes": len(words) * 8,
        "input_name": "gemm_static_s1c_%s.input.bin" % variant,
        "input_bytes": len(xb),
        "input_sha256": hashlib.sha256(xb).hexdigest(),
        "expected_name": "gemm_static_s1c_%s.expected.bin" % variant,
        "expected_bytes": len(yb),
        "expected_sha256": hashlib.sha256(yb).hexdigest(),
        "plan_name": "gemm_static_s1c_%s.xkg" % variant,
        "abi": {
            "sreg": 28, "vreg": 11, "dsmem_units": DSMEM_UNITS,
            "bss_bytes": DSMEM_BYTES, "control_raw": 0x2620, "mode_raw": 0x18,
            "info_word2": 7,
            "arg_raw": (
                [0x0300, 0x0302, 0x0304] if variant == "a"
                else [0x0300, 0x0302, 0x0204, 0x0205]
            ),
            "abi_bytes": S1C_ABI.hex(), "info_bytes": KERNEL_INFO.hex(),
            "arg_bytes": s1c_arg_bytes(variant).hex(),
            "dsmem_symbol": "llvm.xmnpu.kernel.%s.dsmem" % S1C_KERNELS[variant],
        },
        "tma": {
            "A": {"slot": 0, "gid": 0, "box": "512x8 f32",
                  "p1": "512,8,1", "p2": "512,8,1,1", "p3": "512,8,1,1",
                  "window": "0x0000"},
            "C": {"slot": 2, "gid": 1, "box": "512x8 f32",
                  "p1": "512,8,1", "p2": "512,8,1,1", "p3": "512,8,1,1",
                  "window": "0x10000"},
        },
        "semantics": (
            "y[r,i]=rn(x[r,i]+1.0f) on all rows 0..7 (602/01 ADD mode=1 srcB=v10)"
            if full_rows else
            "acc=+0.0f; prod=rn(x[0,i]*x[1,i]); out[0,i]=rn(acc+prod); "
            "x[0,:] is constant a=-1.5 on all 512 lanes; 602/00 MUL mode=1 is "
            "elementwise vreg/vreg (not scalar broadcast); C rows 1..7 undefined"
        ),
        "geometry": {
            "A_box": "512x8 f32",
            "C_box": "512x8 f32",
            "input_rows": S1C_ROWS,
            "output_rows": S1C_ROWS,
            "input_bytes": len(xb),
            "output_bytes": S1C_ROWS * WIDTH * 4,
            "expected_bytes": len(yb),
            "computed_output_rows": compared,
            "compared_output_rows": compared,
            "undefined_output_rows": undefined,
            "kernel_a_rows_used": rows if full_rows else [0, 1],
            "kernel_a_rows_loaded_unused": [] if full_rows else rows[2:],
            "tma_store_rows": 8,
            "note": ("all 8 rows are computed and stored" if full_rows else
                     "the 8-row C TMA store copies rows 0..7 from SMEM; only "
                     "row0 was computed; rows 1..7 are undefined and not compared"),
        },
        "compare": {
            "rows": compared,
            "bytes": len(yb),
            "note": ("compare the full 16384B output with expected"
                     if full_rows else
                     "compare out[0:2048] with expected; rows 1..7 not compared"),
        },
        "input_row_layout": (
            {
                "rows0..7": "standard normal f32, seed 20261223 (static8 "
                            "device-PASS input, byte-identical)",
            } if full_rows else {
                "row0": "constant a=-1.5 on all 512 lanes",
                "row1": "B vector; edge values at lanes 0..2: -0.0, 1e20, 2.0",
                "rows2..7": "deterministic padding, loaded but unused by the kernel",
                "seed": S1B_INPUT_SEED,
            }
        ),
        "differences_vs_static8": (
            [
                "kernel words 0..143 byte-identical to v5 static8 (same .bss, "
                "ABI vreg11, .dsmem symbol, A/C setup, cleanup, NOP padding)",
                "k_arg changed 4-arg 0003020304020502 -> 3-arg 000302030403 "
                "(A@0, C@2, u64 count@4); count not read by the code",
                "plan args changed arg=u32:0 arg=u32:0 -> arg=u64:1; buffers "
                "a/c, 512x8 boxes and launch identical",
                "kernel/module renamed; input/expected bytes identical to static8",
            ] if variant == "a" else ([
                "kernel words static8 except word8 d44F7F0200000017 -> "
                "0xD02FAF1300006004 (count read u64@slot4)",
                "k_arg 4-arg 0003020304020502 and plan args u32:0 u32:0 unchanged",
                "kernel/module renamed; ABI/boxes/input/expected identical to static8",
            ] if variant == "b" else [
                "data body replaced by the S1b 20-word 2xa00/MUL/ADD body at "
                "35..54; stock cleanup, C_SETUP and EXIT shifted to 55/59/83; "
                "not static8's 8-row ABS-ADD body",
                "word8 remains stock d44; k_arg 4-arg 0003020304020502 and "
                "plan args u32:0 u32:0 unchanged; ABI vreg11/boxes 512x8 same",
                "kernel/module renamed; input/expected bytes equal S1b's "
                "(2048B row0), not static8's 16384B y=x+1",
            ])
        ),
        "differences_vs_s1b": (
            [
                "S1c-a uses the static8 144-word 8-row body (8x ADD +1.0), "
                "not S1b's 80-word single outer product",
                "word8 is stock d44, not the count read; S1c-a has stock "
                "cleanup and 144 words vs S1b's 80 words without cleanup",
                "ABI vreg11 vs S1b vreg10; plan buffers a/c vs inp/out; both "
                "use 3-arg u64 count@slot4",
                "semantics y=x+1 on all 8 rows (expected 16384B) vs S1b row0 "
                "elementwise row0*row1 (expected 2048B); input seed 20261223 "
                "vs 20261225",
            ] if variant == "a" else [
                "S1c-b keeps static8 4-arg u32:0/u32:0 layout and 144-word "
                "8-row body; S1b is 3-arg u64@slot4 and 80-word one-product body",
                "both have the count read at word8; S1c-b has stock cleanup "
                "and no loop, S1b omits the stock cleanup",
                "ABI vreg11 vs S1b vreg10; buffers a/c vs inp/out",
                "semantics y=x+1 on all 8 rows vs S1b row0 elementwise row0*row1",
            ] if variant == "b" else [
                "same 20-word S1b body at 35..54 and same input/expected "
                "row0 elementwise row0*row1 (2048B); out[0:2048] compared",
                "S1c-c restores stock cleanup 55..58, 4-arg layout, word8 d44, "
                "C_SETUP/EXIT relocated to 59../83 and NOP padding to 144 words; "
                "S1b is 3-arg with word8 count read and no cleanup, 80 words",
                "ABI vreg11 vs S1b vreg10; plan buffers a/c vs inp/out; boxes "
                "512x8 identical",
                "input/expected bytes equal S1b's (same seed 20261225)",
            ]
        ),
            "layout": (
            {"body_start": 35, "body_end": 102,
             "word8": ("count read 0xD02FAF1300006004" if variant == "b"
                       else "stock d44 0xD44F7F0200000017"),
             "cleanup": [103, 104, 105, 106],
             "c_setup_start": 107, "exit": 131, "pad_nops": 12}
            if variant in ("a", "b") else
            {"body_start": 35, "body_end": 54, "body_equals_s1b": True,
             "cleanup_start": 55, "cleanup": [55, 56, 57, 58],
             "c_setup_start": 59, "exit": 83, "pad_nops": 60}
        ),
    }
    plan = s1c_gen_plan(variant, meta["elf_name"])
    issues = s1c_check_plan(variant, plan, meta["elf_name"])
    if issues:
        raise GemmStaticError("S1c-%s plan check failed: %s"
                              % (variant, "; ".join(issues)))
    meta["plan"] = {
        "buffers": ["a %d zero" % (S1C_ROWS * WIDTH * 4),
                    "c %d zero" % (S1C_ROWS * WIDTH * 4)],
        "nodes": 1,
        "args": (
            ["tma:a:3:0:%s" % S1C_GEOMETRY,
             "tma:c:3:1:%s" % S1C_GEOMETRY, "u64:1"]
            if variant == "a" else
            ["tma:a:3:0:%s" % S1C_GEOMETRY,
             "tma:c:3:1:%s" % S1C_GEOMETRY, "u32:0", "u32:0"]
        ),
        "launch": "block=512 dispatch=1 traversal=0 shared=0x20000",
    }
    meta["plan_sha256"] = hashlib.sha256(plan.encode()).hexdigest()
    meta["contract"] = s1c_contract(meta)
    return elfb, xb, yb, plan, meta


def emit_s1c(out_dir: str | None = None) -> dict:
    out_dir = out_dir or S1C_DIR_DEFAULT
    result = {}
    for variant in S1C_VARIANTS:
        vdir = os.path.join(out_dir, variant)
        os.makedirs(vdir, exist_ok=True)
        elfb, xb, yb, plan, meta = build_s1c_variant(variant)
        _write_s_files(vdir, meta, elfb, xb, yb, plan)
        with open(os.path.join(vdir, "meta.json"), "w") as fh:
            json.dump(meta, fh, indent=2, sort_keys=True)
        names = sorted([meta["elf_name"], meta["plan_name"], meta["input_name"],
                        meta["expected_name"], "meta.json"])
        lines = []
        for name in names:
            with open(os.path.join(vdir, name), "rb") as fh:
                data = fh.read()
            lines.append("%s  %s" % (hashlib.sha256(data).hexdigest(), name))
        with open(os.path.join(vdir, "SHA256SUMS"), "w") as fh:
            fh.write("\n".join(lines) + "\n")
        result[variant] = meta
    return result


def load_s1c_meta(variant: str, out_dir: str | None = None) -> dict:
    variant = _s1c_require(variant)
    out_dir = out_dir or S1C_DIR_DEFAULT
    with open(os.path.join(out_dir, variant, "meta.json")) as fh:
        return json.load(fh)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--emit", action="store_true")
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--emit-s1", action="store_true")
    ap.add_argument("--emit-s2", action="store_true")
    ap.add_argument("--emit-s1b", action="store_true")
    ap.add_argument("--emit-s1c", action="store_true")
    ap.add_argument("--s1-out-dir", default=None)
    ap.add_argument("--s2-out-dir", default=None)
    ap.add_argument("--s1b-out-dir", default=None)
    ap.add_argument("--s1c-out-dir", default=None)
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--list-s1", action="store_true")
    ap.add_argument("--list-s2", action="store_true")
    ap.add_argument("--list-s1b", action="store_true")
    ap.add_argument("--list-s1c", action="store_true")
    args = ap.parse_args(argv)
    if args.emit_s1:
        emit_s1(args.s1_out_dir)
    if args.emit_s2:
        emit_s2(args.s2_out_dir)
    if args.emit_s1b:
        emit_s1b(args.s1b_out_dir)
    if args.emit_s1c:
        emit_s1c(args.s1c_out_dir)
    if args.emit or args.list or (not (args.emit_s1 or args.emit_s2 or args.emit_s1b
                                       or args.emit_s1c or args.list_s1 or args.list_s2
                                       or args.list_s1b or args.list_s1c)):
        meta = emit_all(args.out_dir) if args.emit else load_meta(args.out_dir)
        for key in sorted(meta["variants"], key=int):
            m = meta["variants"][key]
            print("K=%s words=%d elf=%s sha256=%s plan=%s plan_sha256=%s expected_sha256=%s"
                  % (key, m["words"], m["elf_name"], m["sha256"],
                     m["plan_name"], m["plan_sha256"], m["expected_sha256"]))
    if args.list_s1 or args.emit_s1:
        m = load_s_meta(1, args.s1_out_dir)
        print("S1 K=1 words=%d elf=%s sha256=%s plan=%s plan_sha256=%s expected_sha256=%s"
              % (m["words"], m["elf_name"], m["sha256"], m["plan_name"],
                 m["plan_sha256"], m["expected_sha256"]))
    if args.list_s2 or args.emit_s2:
        for k in (2, 4):
            m = load_s_meta(k, args.s2_out_dir)
            print("S2 K=%d words=%d elf=%s sha256=%s plan=%s plan_sha256=%s expected_sha256=%s"
                  % (k, m["words"], m["elf_name"], m["sha256"], m["plan_name"],
                     m["plan_sha256"], m["expected_sha256"]))
    if args.list_s1b or args.emit_s1b:
        m = load_s1b_meta(args.s1b_out_dir)
        print("S1b K=1 words=%d elf=%s sha256=%s plan=%s plan_sha256=%s "
              "input_sha256=%s expected_sha256=%s"
              % (m["words"], m["elf_name"], m["sha256"], m["plan_name"],
                 m["plan_sha256"], m["input_sha256"], m["expected_sha256"]))
    if args.list_s1c or args.emit_s1c:
        for variant in S1C_VARIANTS:
            m = load_s1c_meta(variant, args.s1c_out_dir)
            print("S1c-%s words=%d elf=%s sha256=%s plan=%s plan_sha256=%s "
                  "input_sha256=%s expected_sha256=%s"
                  % (variant, m["words"], m["elf_name"], m["sha256"],
                     m["plan_name"], m["plan_sha256"], m["input_sha256"],
                     m["expected_sha256"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
