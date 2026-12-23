#!/usr/bin/env python3
"""P2 P-G1: aluLoop-skeleton SMEM dynamic-offset / outer-product probe (gemm_v1 scout).

Question: can a counted-TMA-loop kernel keep the 512-lane tile state in SMEM
window A, pick a row via a *uniform* offset vreg (broadcast a[k]) and a
per-lane row offset (B row k), compute f32 outer-product accumulation in a
counted loop, and store the accumulator row to window C?

Design (task-103; single node, single kernel, no GC/guard edits):
  * Reuses the stock unaryABSFloat prologue words 0..7 (s10 untouched),
    replaces word8 with the counted-loop count read d02/13 s250,[0x6004]
    (u64 count at arg slot 4), and copies the stock A/C setup slices
    byte-exact (A_SETUP_WORDS 9..33, C_SETUP_WORDS suffix).
  * ABI: arg_raw [0x0300, 0x0302, 0x0304] = TMA A@slot0/gid0, TMA C@slot2/gid1,
    u64 count@slot4 (same ABI as P-L2a v3a).
  * TMA geometry: A box 512x4 f32 (4 rows: row0 = a[0..2] broadcast source,
    rows1..3 = B[0..2]); C box 512x1 f32 (one output row).
  * Loop body (count iterations): a00 T=4 -> v2 (B row k: offset v4=0x800+4i
    +0x800*k), a00 T=5 -> v3 (broadcast a[k]: offset v5=4k), sync low=0x7000,
    v2 = v2*v3 (f32 MUL), v1 = v1+v2 (f32 ADD), v4 += 0x800, v5 += 4,
    count tail + d4c back-edge.  After the loop: a20 T=8 -> C offset v8 =
    0x10000+4i, sync low=0x7000, sync7, sync3, C setup, EXIT.
  * Semantics (non-FMA, two roundings):
        acc = +0.0f
        for k in range(count):
            acc = rn(acc + rn(a[k] * B[k, i]))      # a[k] = x[0, k]
        out[i] = acc
    count in 1..3.  Input [4,512] f32 (8192B), output [512] f32 (2048B).

Local checks: exact word structure, pure numpy semantics simulation (count
1/2/3, non-FMA vs FMA difference), ELF/plan SHA, guard/preflight static
checks (new SHA must be registered by kc-guard2 before any device run).
"""
from __future__ import annotations

import hashlib
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import xmnpu_asm as A  # noqa: E402
import xmnpu_elf as E  # noqa: E402
# Frozen copies of the verified stock unaryABSFloat slices / ABI bytes (decoupled
# from kc-asm's v2/v3 modules so this probe's contract SHA is immutable).  Local
# tests re-verify them byte-exact against artifacts/mac-analysis/kernels/
# elf56_unaryABSFloat.elf and the v1/v3 public ABI documents.
WINDOW_C_BASE = 0x10000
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
COUNT_READ_WORD = 0xD02FAF1300006004
KERNEL_ARG = bytes.fromhex("000302030403")     # A@slot0, C@slot2, u64 count@slot4
KERNEL_INFO = bytes.fromhex("000000000000000007000000")
V3_ABI = bytes.fromhex("1c0a00012026000018000000")  # sreg28/vreg10/dsmem128, ctrl 0x2620, mode 0x18


class GemmProbeError(Exception):
    pass


KERNEL_NAME = "ProbeGemmOuterF32"
MODULE_NAME = "probe_p2_gemm.mida"
WIDTH = 512
ROWS_IN = 4                 # row0 = a[0..2], rows1..3 = B[0..2]
MAX_COUNT = 3
WIDTH_BYTES = WIDTH * 4     # 2048 B/row
INPUT_BYTES = ROWS_IN * WIDTH_BYTES   # 8192
OUTPUT_BYTES = WIDTH_BYTES            # 2048
B_ROW0_BASE = 0x800         # A window: row0 @0x0000, rows1..3 @0x800/0x1000/0x1800
C_ROW0_BASE = WINDOW_C_BASE # stock unary C window @0x10000
STEP_B = 0x800
STEP_A = 4

# exact word encodings
W_RAMP0 = A.movi_v(1, 2)
W_RAMP1 = A.op_(0x602, 0x33, 0x1100, reg=0)
W_INIT_B = A.movi_v(4, B_ROW0_BASE)
W_BASE_B = A.vec_binary(0x14, reg=4, src_a=0, src_b=4, mode=1)
W_INIT_A0 = A.movi_v(5, 0)
W_INIT_C = A.movi_v(8, C_ROW0_BASE)
W_BASE_C = A.vec_binary(0x14, reg=8, src_a=0, src_b=8, mode=1)
W_STEP_B = A.movi_v(6, STEP_B)
W_STEP_A = A.movi_v(7, STEP_A)
W_ACC0 = A.movi_v(1, 0)
W_A00_B = A.word(0xA00, 0x00, 0x04100000 | (4 << 12), reg=2, b5l=0)
W_A00_A = A.word(0xA00, 0x00, 0x04100000 | (5 << 12), reg=3, b5l=0)
W_SYNC_WAIT = A.sync(0x01, 0x7000, 0, 4)
W_MUL = A.vec_binary(0x00, reg=2, src_a=2, src_b=3, mode=1)
W_ADD = A.vec_binary(0x01, reg=1, src_a=1, src_b=2, mode=1)
W_STEP_B_ADD = A.vec_binary(0x14, reg=4, src_a=4, src_b=6, mode=1)
W_STEP_A_ADD = A.vec_binary(0x14, reg=5, src_a=5, src_b=7, mode=1)
W_CNT_S12 = A.movi_s_short(12, 7)
W_CNT_S13 = A.movi_s_short(13, 7)
W_CNT_UPD = A.s_alu(0xD02, 0x13, 0xC004, b6l=0xF, b5h=0xA)
W_A20_OUT = A.word(0xA20, 0x00, 0x04100000 | (8 << 12), reg=1, b5l=0)
W_SYNC7 = A.sync(0x01, 0x0000, 0, 7)
W_SYNC3 = A.sync(0x02, 0x0000, 0, 3)
W_SYNC_STORE = A.sync(0x01, 0x7000, 0, 4)
W_EXIT = A.exit_()
W_NOP = A.nop()


def build_words() -> list[int]:
    """Return the exact 96-word text (see checker for the stable layout)."""
    a = A.Asm()
    a.words_raw(UNARY_PROLOGUE_WORDS)        # 0..7 stock unary prologue (s10 untouched)
    a.emit(COUNT_READ_WORD)                  # 8 d02/13 s250,[0x6004] count read
    a.words_raw(A_SETUP_WORDS)               # 9..33 stock A setup (A@slot0, box 512x4)
    a.emit(D4C06_WORD)                       # 34 body marker

    a.movi_v(1, 2)                           # 35 ramp init (stock unary pattern)
    a.op_(0x602, 0x33, 0x1100, reg=0)        # 36 v0 = 4*i
    a.movi_v(4, B_ROW0_BASE)                 # 37 v4 = 0x800
    a.vec_binary(0x14, reg=4, src_a=0, src_b=4, mode=1)   # 38 v4 = 0x800+4*i
    a.movi_v(5, 0)                           # 39 v5 = 0 (uniform broadcast offset)
    a.movi_v(8, C_ROW0_BASE)                 # 40 v8 = 0x10000
    a.vec_binary(0x14, reg=8, src_a=0, src_b=8, mode=1)   # 41 v8 = 0x10000+4*i
    a.movi_v(6, STEP_B)                      # 42 v6 = 0x800 row stride
    a.movi_v(7, STEP_A)                      # 43 v7 = 4 broadcast byte step
    a.movi_v(1, 0)                           # 44 v1 = +0.0f accumulator

    a.label("loop")                          # 45
    a.emit(W_A00_B)                          # 45 a00 T=4 reg=2 B row k
    a.emit(W_A00_A)                          # 47 a00 T=5 reg=3 broadcast a[k]
    a.emit(W_SYNC_WAIT)                      # 48 sync low=0x7000
    a.emit(W_MUL)                            # 49 v2 = v2 * v3
    a.emit(W_ADD)                            # 50 v1 = v1 + v2
    a.emit(W_STEP_B_ADD)                     # 51 v4 += 0x800
    a.emit(W_STEP_A_ADD)                     # 52 v5 += 4
    a.emit(W_CNT_S12)                        # 53
    a.emit(W_CNT_S13)                        # 54
    a.emit(W_CNT_UPD)                        # 55 d02/13 s250,[0xC004]
    a.br_d4c("loop", base="pc")              # 56 back edge -> 46

    a.emit(W_A20_OUT)                        # 57 a20 T=8 reg=1 store acc row
    a.emit(W_SYNC_STORE)                     # 58 sync low=0x7000
    a.emit(W_SYNC7)                          # 59
    a.emit(W_SYNC3)                          # 60
    a.emit(D4C06_WORD)                       # 61 suffix marker
    a.words_raw(C_SETUP_WORDS)               # 62..85 stock C setup (C@slot2, f10 trigger)
    a.exit()                                 # 86 EXIT
    while len(a.words) % 16:
        a.nop()
    return a.words_list()


def check_words(words: list[int]) -> list[str]:
    issues: list[str] = []

    def chk(cond: bool, msg: str):
        if not cond:
            issues.append(msg)

    n = len(words)
    chk(n == 96, "text words %d != 96" % n)
    if n < 96:
        return issues
    chk(tuple(words[0:8]) == UNARY_PROLOGUE_WORDS, "stock unary prologue mismatch")
    chk(words[8] == COUNT_READ_WORD, "count read word (u64@slot4) mismatch")
    chk(tuple(words[9:34]) == A_SETUP_WORDS, "stock A setup slice mismatch")
    chk(words[34] == D4C06_WORD, "body marker not at 34")
    exp_init = [W_RAMP0, W_RAMP1, W_INIT_B, W_BASE_B, W_INIT_A0, W_INIT_C,
                W_BASE_C, W_STEP_B, W_STEP_A, W_ACC0]
    chk(words[35:45] == exp_init, "init words 35..44 mismatch")
    chk(words[45] == W_A00_B, "a00 T=4 reg=2 word mismatch")
    chk(words[46] == W_A00_A, "a00 T=5 reg=3 word mismatch")
    chk(words[47] == W_SYNC_WAIT, "load-wait sync low=0x7000 missing")
    chk(words[48] == W_MUL, "f32 MUL v2=v2*v3 mismatch")
    chk(words[49] == W_ADD, "f32 ADD v1=v1+v2 mismatch")
    chk(words[50] == W_STEP_B_ADD, "v4 += 0x800 word mismatch")
    chk(words[51] == W_STEP_A_ADD, "v5 += 4 word mismatch")
    chk(words[52] == W_CNT_S12 and words[53] == W_CNT_S13, "count reset s12/s13 mismatch")
    chk(words[54] == W_CNT_UPD, "count update d02/13 0xC004 mismatch")
    lo = words[55] & 0xFFFFF
    disp = lo - (1 << 20) if lo & (1 << 19) else lo
    chk((words[55] >> 32) == 0xD4CFAF02 and 55 + disp == 45,
        "loop d4c back-edge target/encoding mismatch")
    chk(words[56] == W_A20_OUT, "a20 T=8 reg=1 store word mismatch")
    chk(words[57] == W_SYNC_STORE, "store-wait sync low=0x7000 missing")
    chk(words[58] == W_SYNC7 and words[59] == W_SYNC3, "tail sync7/sync3 mismatch")
    chk(words[60] == D4C06_WORD, "suffix marker not at 60")
    chk(tuple(words[61:85]) == C_SETUP_WORDS, "stock C setup slice mismatch")
    chk(words[85] == W_EXIT, "EXIT not at 85")
    chk(all(w == W_NOP for w in words[86:]), "non-NOP padding after EXIT")
    # no extra markers / a00 / a20 / branches and no forbidden sync forms
    chk(sum(1 for w in words if w == D4C06_WORD) == 2, "marker count != 2")
    a00s = [i for i, w in enumerate(words)
            if (w >> 32) == 0xA0000000 or (w >> 52) == 0xA00]
    # detect by op family nibble: top 12 bits op; a00=0xa00, a20=0xa20
    a00s = [i for i, w in enumerate(words) if ((w >> 52) & 0xFFF) == 0xA00]
    a20s = [i for i, w in enumerate(words) if ((w >> 52) & 0xFFF) == 0xA20]
    chk(a00s == [45, 46], "a00 positions %r != [45,46]" % (a00s,))
    chk(a20s == [56], "a20 positions %r != [56]" % (a20s,))
    chk(not any((w >> 32) in (0xD44F7F02, 0xD54F7F02) for w in words),
        "unexpected d44/d54 early-exit")
    chk(not any(w == A.sync(0x01, 0, 0, 4) for w in words),
        "unexpected v1-style sync b5l=4 low=0")
    chk(not any(w == A.sync(0x01, 0, 0, 1) for w in words),
        "forbidden sync b5l=1 low=0")
    # scalar ops in loop tail must be exactly 2 marker resets + count update + branch
    chk(words[52:56] == [W_CNT_S12, W_CNT_S13, W_CNT_UPD, words[55]],
        "loop tail words mismatch")
    return issues


def build_elf(write: bool = False, out_dir: str | None = None) -> tuple[bytes, dict]:
    words = build_words()
    issues = check_words(words)
    if issues:
        raise GemmProbeError("structure check failed: " + "; ".join(issues))
    a = A.Asm()
    a.words_raw(words)
    kd = A.kernel_def(KERNEL_NAME, a, sreg=28, vreg=10, arg=KERNEL_ARG,
                      dsmem=128, abi=V3_ABI, info=KERNEL_INFO,
                      control_raw=0x2620, mode_raw=0x18, align=128)
    elfb = A.build_elf([kd], module_name=MODULE_NAME)
    sha = hashlib.sha256(elfb).hexdigest()
    meta = {
        "probe": "P-G1",
        "template": "gemm_probe_f32",
        "device_verified": False,
        "verified": ["local_structure", "local_simulate_count_1_2_3",
                     "stock_unary_prologue_AC_setup_byte_exact"],
        "kernel": KERNEL_NAME,
        "width": WIDTH,
        "rows_in": ROWS_IN,
        "max_count": MAX_COUNT,
        "count_slot": 4,
        "descriptors": ["A@0 gid0 (512x4 f32, 8192B)", "C@2 gid1 (512x1 f32, 2048B)"],
        "semantics": "out[i] = +0.0f; for k in 0..count-1: out[i] = rn(out[i] + rn(a[k]*B[k,i])); a[k]=x[0,k], B[k]=x[1+k]",
        "words": len(words),
        "text_bytes": len(kd.text),
        "elf_bytes": len(elfb),
        "sha256": sha,
        "elf_name": "probe_%s_%s.elf" % (KERNEL_NAME, sha[:10]),
        "abi": {"sreg": 28, "vreg": 10, "dsmem": 128, "control_raw": 0x2620,
                "mode_raw": 0x18, "info_word2": 7,
                "arg_raw": [0x0300, 0x0302, 0x0304]},
        "tma": {
            "A": {"slot": 0, "gid": 0, "p1": "512,4,1", "p2": "512,4,1,1", "p3": "512,4,1,1"},
            "C": {"slot": 2, "gid": 1, "p1": "512,1,1", "p2": "512,1,1,1", "p3": "512,1,1,1"},
            "windows": {"A": "0x0000 (row0 @0x0000, B rows @0x800/0x1000/0x1800)",
                        "C": "0x10000"},
        },
    }
    if write:
        out_dir = out_dir or os.path.join("artifacts", "xmnpu", "p2gemm")
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, meta["elf_name"]), "wb") as fh:
            fh.write(elfb)
        import numpy as np
        x = make_input()
        xb = x.astype("<f4").tobytes()
        with open(os.path.join(out_dir, "gemm_probe.input.bin"), "wb") as fh:
            fh.write(xb)
        plans = {}
        for cnt in (1, 2, 3):
            plan = gen_plan(meta["elf_name"], cnt)
            pname = "gemm_probe_count%d.xkg" % cnt
            with open(os.path.join(out_dir, pname), "w") as fh:
                fh.write(plan)
            yb = simulate(x, cnt).astype("<f4").tobytes()
            with open(os.path.join(out_dir, "gemm_probe_count%d.expected.bin" % cnt), "wb") as fh:
                fh.write(yb)
            plans[str(cnt)] = {"plan_name": pname,
                               "plan_sha256": hashlib.sha256(plan.encode()).hexdigest(),
                               "expected_sha256": hashlib.sha256(yb).hexdigest()}
        meta.update({
            "input_name": "gemm_probe.input.bin",
            "input_sha256": hashlib.sha256(xb).hexdigest(),
            "plans": plans,
        })
        with open(os.path.join(out_dir, "meta.json"), "w") as fh:
            json.dump(meta, fh, indent=2, sort_keys=True)
    return elfb, meta


def gen_plan(elf_name: str, count: int) -> str:
    if not (1 <= int(count) <= MAX_COUNT):
        raise GemmProbeError("count must be 1..%d" % MAX_COUNT)
    count = int(count)
    p1a = "%d,%d,1" % (WIDTH, ROWS_IN)
    p2a = "%d,%d,1,1" % (WIDTH, ROWS_IN)
    p3a = "%d,%d,1,1" % (WIDTH, ROWS_IN)
    p1c = "%d,1,1" % WIDTH
    p2c = "%d,1,1,1" % WIDTH
    p3c = "%d,1,1,1" % WIDTH
    return "\n".join([
        "# xmnpu P-G1 gemm_probe_f32 plan (device_verified=false)",
        "# stock unary prologue0..7 + count@slot4 loop + stock A/C setup (s10 untouched)",
        "buf inp %d zero" % INPUT_BYTES,
        "buf out %d zero" % OUTPUT_BYTES,
        "node n0 %s %s arg=tma:inp:3:0:%s:%s:%s arg=tma:out:3:1:%s:%s:%s arg=u64:%d "
        "block=512 dispatch=1 traversal=0 shared=0x20000"
        % (elf_name, KERNEL_NAME, p1a, p2a, p3a, p1c, p2c, p3c, count),
    ]) + "\n"


ELF_SHA256 = "9b1b771b765ea42900939fb2643bb5b137de45b1f75827343ae8946af7f35e66"
INPUT_SHA256 = "ff2f8304bf966831b1330f5fa030d98edcae5bc7eb22aa183b6dd3f6a00d2a5d"
PLAN_SHA256 = {
    1: "463ccf1e0cc8551f903a34517395b21604acb68c717266bd8bc5fd49af63957e",
    2: "7749646ab110916ba49db4c3dc8deb1a53119e464022c2dfb048bd1e26ca6bb0",
    3: "29fbb9aea52ea4c7ec17b4898907000740a6091f7821e5c20e116c3a2ea5f51a",
}
EXPECTED_SHA256 = {
    1: "ecf96604bf3b26f17668581564f3b578be78744fd537601fbbdccd0bb96d1456",
    2: "65a308335c41f1347902bf27ec910d58cbf7a23aeacef66589f3a57dbf95a281",
    3: "4aee5fdee14c5c66a17f6d99f23f2d1d94615b81da438aad4386d100e36bd6e3",
}

GEMM_PROBE_CONTRACT = {
    "template": "gemm_probe_f32",
    "probe": "P-G1",
    "kernel": KERNEL_NAME,
    "words": 96,
    "sha256": {
        "elf": ELF_SHA256,
        "input": INPUT_SHA256,
        "plan_by_count": dict(PLAN_SHA256),
        "expected_by_count": dict(EXPECTED_SHA256),
        "count_binding": "exact-SHA plan allowlist must bind plan_sha256[K] <-> embedded "
                         "arg=u64:K (K=1,2,3) <-> ELF_SHA256; any cross-count plan or "
                         "re-generated text is rejected",
    },
    "required_words": ["count_read at 8 == 0xD02FAF1300006004",
                       "markers == (34, 60) only",
                       "EXIT at 85, words 86..95 all NOP"],
    "stock_slices": {
        "prologue": "words[0:8] == UNARY_PROLOGUE_WORDS (stock unaryABSFloat words0..7)",
        "a_setup": "words[9:34] == A_SETUP_WORDS (stock unary words9..33)",
        "c_setup": "words[61:85] == C_SETUP_WORDS (stock unary words106..129)",
    },
    "init_words": "words[35:45] == [movi_v(1,2), 0x602/33 0x1100 reg0, movi_v(4,0x800), "
                  "int_add v4=v0+v4, movi_v(5,0), movi_v(8,0x10000), int_add v8=v0+v8, "
                  "movi_v(6,0x800), movi_v(7,4), movi_v(1,0)]",
    "loop_words": "words[45:56] == [a00 T=4 reg=2 low=0x04104000, a00 T=5 reg=3 low=0x04105000, "
                  "sync(0x01,0x7000,0,4), f32 mul v2=v2*v3 (0x602/00), f32 add v1=v1+v2 (0x602/01), "
                  "int add v4+=v6 (0x602/14), int add v5+=v7 (0x602/14), movi_s_short(12,7), "
                  "movi_s_short(13,7), d02/13 0xC004 s250, d4c/02 back-edge -> 45]",
    "post_words": "words[56:61] == [a20 T=8 reg=1 low=0x04108000, sync(0x01,0x7000,0,4), "
                  "sync7 d60/01 low=0, sync3 d60/02 low=0, marker 0xD4C00F0600000000]",
    "forbidden": ["any d44/d54 early-exit", "sync(0x01,0,0,1) b5l=1 low=0",
                  "sync low=0 b5l=4 v1-style wait", "extra a00/a20/markers",
                  "any word change vs exact 96-word text"],
    "abi": {"sreg": 28, "vreg": 10, "dsmem": 128, "control_raw": 0x2620,
            "mode_raw": 0x18, "info_word2": 7,
            "arg_raw": [0x0300, 0x0302, 0x0304],
            "abi_bytes": "1c0a00012026000018000000",
            "info_bytes": "000000000000000007000000",
            "arg_bytes": "000302030403",
            "args": ["tma A slot0 gid0 512x4 f32 (512,4,1 / 512,4,1,1 / 512,4,1,1)",
                     "tma C slot2 gid1 512x1 f32 (512,1,1 / 512,1,1,1 / 512,1,1,1)",
                     "u64 count slot4 (1..3)"]},
    "plan": {
        "buffers": ["inp 8192 zero", "out 2048 zero"],
        "nodes": 1,
        "args": ["arg=tma:inp:3:0:512,4,1:512,4,1,1:512,4,1,1",
                 "arg=tma:out:3:1:512,1,1:512,1,1,1:512,1,1,1",
                 "arg=u64:<count 1..3>"],
        "launch": "block=512 dispatch=1 traversal=0 shared=0x20000",
        "plan_names": ["gemm_probe_count1.xkg", "gemm_probe_count2.xkg",
                       "gemm_probe_count3.xkg"],
        "count_binding": "plan sha -> u64 count -> expected sha; 3 plans are distinct",
        "single_node_args_order": ["tma A gid0", "tma C gid1", "u64 count"],
        "output_contract": "each plan writes out 2048B = 512xf32; byte-exact equal to "
                           "expected_by_count[K] and to simulate(x,K).astype('<f4').tobytes()",
    },
    "semantics": "acc=+0.0f; for k in 0..count-1: acc=rn(acc+rn(x[0,k]*x[1+k,i])); out[i]=acc",
    "negative_tests": "tools/test_xmnpu_p2_gemm_probe.py test_structure_negatives (25 mutations)",
}


def make_input():
    import numpy as np
    rng = np.random.default_rng(20261222)
    x = rng.standard_normal((ROWS_IN, WIDTH)).astype(np.float32)
    # deterministic edge values: negative, large dynamic range, -0.0, tiny
    x[0, 0] = np.float32(-1.5)
    x[0, 1] = np.float32(0.75)
    x[0, 2] = np.float32(2.0)
    x[1, 0] = np.float32(-0.0)
    x[1, 1] = np.float32(1e20)
    x[2, 2] = np.float32(-2.5)
    x[3, 3] = np.float32(1e-30)
    return x


def simulate(x, count: int):
    import numpy as np
    x = np.asarray(x, dtype=np.float32)
    count = int(count)
    if x.shape != (ROWS_IN, WIDTH):
        raise GemmProbeError("input shape %r != [%d,%d]" % (x.shape, ROWS_IN, WIDTH))
    if not (1 <= count <= MAX_COUNT):
        raise GemmProbeError("count must be 1..%d" % MAX_COUNT)
    ax = x[0]
    acc = np.zeros(WIDTH, dtype=np.float32)   # +0.0f
    for k in range(count):
        prod = np.multiply(ax[k], x[1 + k], dtype=np.float32)  # rn(a[k]*B[k])
        acc = np.add(acc, prod, dtype=np.float32)               # rn(acc + prod)
    return np.asarray(acc, dtype=np.float32)


def simulate_fma(x, count: int):
    """True-FMA reference (single rounding per iteration); only for contrast tests."""
    import numpy as np
    x = np.asarray(x, dtype=np.float32)
    count = int(count)
    acc = np.zeros(WIDTH, dtype=np.float32)
    ax = x[0]
    for k in range(count):
        acc = np.asarray(
            np.float32(ax.astype(np.float64)[k] * x[1 + k].astype(np.float64)
                       + acc.astype(np.float64)), dtype=np.float32)
    return acc


def parse_and_check_elf(elfb: bytes) -> list[int]:
    import struct
    m = E.MidaElf.parse(elfb)
    if len(m.kernels) != 1:
        raise GemmProbeError("ELF kernel count %d != 1" % len(m.kernels))
    k = m.kernels[0]
    if k.name != KERNEL_NAME:
        raise GemmProbeError("unexpected kernel name %r" % k.name)
    words = list(struct.unpack("<%dQ" % (len(k.text) // 8), k.text))
    issues = check_words(words)
    if issues:
        raise GemmProbeError("structure: " + "; ".join(issues))
    return words


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--emit", action="store_true")
    ap.add_argument("--out-dir", default=None)
    args = ap.parse_args(argv)
    elfb, meta = build_elf(write=bool(args.emit), out_dir=args.out_dir)
    keys = ["kernel", "words", "text_bytes", "elf_bytes", "sha256", "elf_name"]
    if args.emit:
        keys += ["input_sha256", "plans"]
    print(json.dumps({k: meta[k] for k in keys}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
