#!/usr/bin/env python3
"""int8 Exact-First 自定义原语内核（hand-written asm on stock DemoAdd template）.

两个内核：
  Int8MergeS32Kernel   : A=f32(partial raw int) x B=i32(bias pattern) -> C=s32 wrap add
                          C = s32_rne(A) + B (int32 wrap, 同 golden int32 cast)
  Int8DdRequantU8Kernel: A=s32(totals) x B=f32(r32 pattern), yzp 经 u32 槽 6 f32 位型
                          -> C=u8  compact, DD requant 近似 f64 golden
                          out = round_even(clip(s64_to_f64(tot32)*f64(r32)+yzp, 0, 255))

锁定纪律（本文件为新增模块，不改任何共享文件）：
  - 内核帧复用 stock DemoAdd 模板 STOCK[:55] + body + STOCK[68:]（已验证）。
  - TMA: A/B 均 4B fmt=3 raw；C fmt=3(s32) 或 fmt=1(u8 compact 1B/lane)。
  - 内核 inline 参数槽 6 f32 位型 (yzp) 由 plan 经 arg=u32:<bits> 传入；
    dd kernel 打头插入 stock presave（v13=slot6, v15=0, 复位 s6/s7）。
  - ALU 依赖链每步插 sync；store 前 sync,nop,sync；a20 后 SYNC7+SYNC3。

注意：本模块只提供内核文字/ELF 字节和 numpy 指令级仿真；GC/plan 接线在
xmnpu_int8_plan.py（另行交付）。
"""
import hashlib
import os
import struct
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import xmnpu_asm as A
import xmnpu_kernels_dense as KD
import xmnpu_kernels_elem as KE
import xmnpu_tileir as TI

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ELF_DIR = os.path.join(ROOT, "artifacts", "xmnpu", "kernels")
ELF_NAME = "int8_kernels.elf"

MODULE_NAME = "int8_kernels.mida"
STOCK = KD.DEMO_ADD_STOCK_WORDS
BODY_START = KE._BODY_START       # 55
BODY_END = KE._BODY_END           # 68
RAMP_WORD = 0x60200F3300001100    # stock ramp (602/33)
ABI = A.make_abi(32, 16, 128, control_raw=0x2630, mode_raw=0x18)
INFO = struct.pack("<III", 0, 0, 7)
ARG = A.make_arg_raw([0x300, 0x302, 0x304, 0x206, 0x207, 0x208])

# verified 602/602 subops (xmnpu_asm / notes/xmnpu-isa*)
F32 = {"f32_mul": 0x00, "f32_add": 0x01, "f32_min": 0x02, "f32_max": 0x03}
INT = {"add": 0x14, "sub": 0x1a, "mul": 0x0e, "umin": 0x1c, "smin": 0x1d,
       "umax": 0x1e, "smax": 0x1f, "or": 0x31}
CVT_S32_F32 = (0x758, 0x0B)
CVT_F32_S32 = (0x756, 0x0C)


def f32_bits(v) -> int:
    return struct.unpack("<I", struct.pack("<f", float(v)))[0]


def bits_f32(b: int) -> float:
    return struct.unpack("<f", struct.pack("<I", int(b) & 0xFFFFFFFF))[0]


def _s32_round(x):
    """numpy f32 -> int32 RNE saturate (模拟 756/0c)."""
    x = np.asarray(x, dtype=np.float32)
    r = np.rint(x.astype(np.float64))
    r = np.clip(r, -2147483648.0, 2147483647.0)
    return r.astype(np.int64).astype(np.int32)


class Prog:
    """内核程序构造器：同时产出 asm words 与数据流微操作（用于 numpy 级仿真）."""

    def __init__(self):
        self.w = []      # body words (55..)
        self.ops = []    # data ops for simulation

    # -- raw emission helpers ------------------------------------------------
    def sync(self, b4=0x01, low=0, reg=0, b5l=1):
        self.w.append(A.sync(b4, low, reg, b5l))

    def nop(self):
        self.w.append(A.nop())

    def movi_v(self, reg, bits, sync=True):
        self.w.append(A.movi_v(reg, int(bits) & 0xFFFFFFFF))
        if sync:
            self.w.append(A.sync())

    def movi_f(self, reg, x):
        self.movi_v(reg, f32_bits(x))
        self.ops.append(("movi_f", reg, np.float32(x)))

    def movi_i(self, reg, x):
        self.movi_v(reg, int(x) & 0xFFFFFFFF)
        self.ops.append(("movi_i", reg, np.int32(np.uint32(int(x) & 0xFFFFFFFF).view(np.int32))))

    def fop(self, op, dst, a, b, sync=True):
        if isinstance(op, str):
            op = F32[op]
        self.w.append(A.vec_binary(op, reg=dst, src_a=a, src_b=b, mode=1))
        if sync:
            self.w.append(A.sync())
        self.ops.append(("f2", op, dst, a, b))

    def iop(self, op, dst, a, b, sync=True):
        if isinstance(op, str):
            op = INT[op]
        self.w.append(A.vec_binary(op, reg=dst, src_a=a, src_b=b, mode=1))
        if sync:
            self.w.append(A.sync())
        self.ops.append(("i2", op, dst, a, b))

    def cvt(self, kind, dst, src, sync=True):
        op, b4 = CVT_S32_F32 if kind == "s32_f32" else CVT_F32_S32
        self.w.append(A.word(op, b4, 0x100 | src, reg=dst))
        if sync:
            self.w.append(A.sync())
        self.ops.append(("cvt", kind, dst, src))

    def unary(self, b4, dst, src, sync=True):
        self.w.append(A.vec_unary(b4, reg=dst, src=src))
        if sync:
            self.w.append(A.sync())
        self.ops.append(("unary", b4, dst, src))

    # -- TMA bodies ----------------------------------------------------------
    def load4(self, dst, off_reg):
        """a00 4B (f32/s32 raw) from A/B window at offset vreg off_reg."""
        low = (4 << 24) | 0x100000 | ((off_reg & 0xF) << 12)
        self.w.append(A.word(0xA00, 0x00, low, reg=dst, b5l=0))

    def store4(self, src, off_reg=0):
        low = (4 << 24) | 0x100000 | ((off_reg & 0xF) << 12)
        self.w.append(A.word(0xA20, 0x00, low, reg=src, b5l=0))

    def store_u8(self, src, off_reg=0):
        low = (1 << 24) | 0x100000 | ((off_reg & 0xF) << 12)
        self.w.append(A.word(0xA20, 0x30, low, reg=src, b5l=0))

    def tma_sync(self):
        self.w.append(A.sync(0x01, 0, 0, 4))

    def store_tail(self):
        self.w.append(A.sync(0x01, 0, 0, 7))
        self.w.append(A.sync(0x02, 0, 0, 3))

    def finish(self, presave=False):
        pre = TI._presave_words([6]) if presave else []
        return pre + list(STOCK[:BODY_START]) + self.w + list(STOCK[BODY_END:])


# ---------------------------------------------------------------------------
# 仿真器（只在数据寄存器 v0..v15 上逐 op 执行；地址/TMA 不动）
# ---------------------------------------------------------------------------
def simulate(prog, a_bits, b_bits, yzp_f32=None):
    """a_bits/b_bits: uint32 (N,512) 原始位型寄存器输入；返回 dict regs(bit patterns).

    TMA load A/B 约定：A 载入 v1、B 载入 v2；yzp 经 presave 载入 v13 f32 位型；
    v15=0；v0= lane 索引 i（字节位型 int32）；其余零。
    """
    a_bits = np.asarray(a_bits, dtype=np.uint32)
    b_bits = np.asarray(b_bits, dtype=np.uint32)
    regs = np.zeros((16,) + a_bits.shape, dtype=np.uint32)
    lanes = np.arange(512, dtype=np.int32)
    regs[0] = np.broadcast_to(lanes.astype(np.uint32), a_bits.shape)
    regs[1] = a_bits
    regs[2] = b_bits
    regs[15] = 0
    if yzp_f32 is not None:
        regs[13] = np.broadcast_to(np.uint32(f32_bits(yzp_f32)), a_bits.shape)
    for op in prog.ops:
        k = op[0]
        if k == "movi_f":
            regs[op[1]] = np.uint32(f32_bits(op[2]))
        elif k == "movi_i":
            regs[op[1]] = np.uint32(op[2].view(np.uint32) if hasattr(op[2], "view") else int(op[2]) & 0xFFFFFFFF)
        elif k == "f2":
            _, b4, dst, a, b = op
            fa = regs[a].view(np.float32)
            fb = regs[b].view(np.float32)
            if b4 == 0x00:
                o = (fa * fb).astype(np.float32)
            elif b4 == 0x01:
                o = (fa + fb).astype(np.float32)
            elif b4 == 0x02:
                o = np.minimum(fa, fb).astype(np.float32)
            elif b4 == 0x03:
                o = np.maximum(fa, fb).astype(np.float32)
            else:
                raise ValueError("f2 b4 %#x" % b4)
            regs[dst] = o.view(np.uint32)
        elif k == "i2":
            _, b4, dst, a, b = op
            ia = regs[a].view(np.int32)
            ib = regs[b].view(np.int32)
            if b4 == 0x14:
                o = (ia.astype(np.int64) + ib.astype(np.int64)).astype(np.int64)
            elif b4 == 0x1a:
                o = (ia.astype(np.int64) - ib.astype(np.int64)).astype(np.int64)
            elif b4 == 0x0e:
                o = (ia.astype(np.int64) * ib.astype(np.int64)).astype(np.int64)
            elif b4 == 0x1d:
                o = np.minimum(ia, ib).astype(np.int64)
            elif b4 == 0x1f:
                o = np.maximum(ia, ib).astype(np.int64)
            elif b4 == 0x1c:
                ua = regs[a]; ub = regs[b]
                o = np.minimum(ua, ub).astype(np.int64)
            elif b4 == 0x1e:
                ua = regs[a]; ub = regs[b]
                o = np.maximum(ua, ub).astype(np.int64)
            elif b4 == 0x31:
                o = (regs[a] | regs[b]).astype(np.int64)
            else:
                raise ValueError("i2 b4 %#x" % b4)
            regs[dst] = (o & 0xFFFFFFFF).astype(np.uint32)
        elif k == "cvt":
            _, kind, dst, src = op
            if kind == "s32_f32":
                o = regs[src].view(np.int32).astype(np.float32)
                regs[dst] = o.view(np.uint32)
            elif kind == "f32_s32":
                o = _s32_round(regs[src].view(np.float32))
                regs[dst] = o.view(np.uint32)
            else:
                raise ValueError(kind)
        elif k == "unary":
            _, b4, dst, src = op
            if b4 == 0x0A:
                o = regs[src] & np.uint32(0x7FFFFFFF)
            elif b4 == 0x05:
                o = ~regs[src]
            else:
                raise ValueError("unary %#x" % b4)
            regs[dst] = o.astype(np.uint32)
        else:
            raise ValueError(k)
    return regs


# ---------------------------------------------------------------------------
# Kernel 1: merge s32
# ---------------------------------------------------------------------------
def merge_prog():
    """A=f32(partial), B=i32(bias); C=s32 = s32_rne(A) + B (int32 wrap)."""
    p = Prog()
    # head: ramp lane index i (code 0 => i)
    p.movi_v(1, 0, sync=False)
    p.w.append(RAMP_WORD)
    # v8 = 4*i
    p.w.append(A.vec_binary(INT["add"], reg=8, src_a=0, src_b=0, mode=1)); p.sync()
    p.w.append(A.vec_binary(INT["add"], reg=8, src_a=8, src_b=8, mode=1)); p.sync()
    # v9 = 4*i + 0x2000
    p.movi_v(2, 0x2000)
    p.w.append(A.vec_binary(INT["add"], reg=9, src_a=8, src_b=2, mode=1)); p.sync()
    # load A -> v1 (f32 partial), B -> v2 (i32 bias)
    p.load4(1, 8)
    p.load4(2, 9)
    p.tma_sync()
    p.sync()
    # s32 = s32_rne(partial)
    p.cvt("f32_s32", 1, 1)
    p.ops[-1] = ("cvt", "f32_s32", 1, 1)
    # v1 = v1 + v2 (int32 wrap)
    p.iop("add", 1, 1, 2)
    p.sync(); p.nop(); p.sync()
    # store offset v0 = 4*i | 0x4000
    p.movi_v(3, 0x4000)
    p.w.append(A.vec_binary(INT["or"], reg=0, src_a=8, src_b=3, mode=1)); p.sync()
    p.store4(1, 0)
    p.store_tail()
    return p


def merge_words():
    return merge_prog().finish(presave=False)


MERGE_NAME = "Int8MergeS32Kernel"
DD_NAME = "Int8DdRequantU8Kernel"


# ---------------------------------------------------------------------------
# Kernel 2: DD requant u8
# ---------------------------------------------------------------------------
FF = np.float32
DD_MAGIC = 12582912.0            # 1.5 * 2^23 (0x4B400000)
DD_SPLIT = 4097.0                # 2^12 + 1 (Dekker)
DD_FLAG_T = 2147483520.0         # float32(2^31 - 256): a_hi > this => 2^31 saturated


def _fadd(p, dst, a, b):
    p.fop("f32_add", dst, a, b)


def _fmul(p, dst, a, b):
    p.fop("f32_mul", dst, a, b)


def _fmin(p, dst, a, b):
    p.fop("f32_min", dst, a, b)


def _fmax(p, dst, a, b):
    p.fop("f32_max", dst, a, b)


def _imul(p, dst, a, b):
    p.iop("mul", dst, a, b)


def _isub(p, dst, a, b):
    p.iop("sub", dst, a, b)


def _iadd(p, dst, a, b):
    p.iop("add", dst, a, b)


def dd_requant_prog():
    """A=s32(total), B=f32(r32 pattern), yzp in v13 (presave slot 6 f32 bits).

    C=u8 compact = round_even(clip(f64_golden(...))).  Uses only f32
    add/mul/min/max + s32<->f32 cvt + s32 add/sub/mul/max/min/or.
    Register map:
      v0=i (lane), v1=acc -> a_lo, v2=r, v3=a_hi,
      v4..v12,v14 working, v13=yzp (presave), v15=0 (presave).
    """
    p = Prog()
    # head: ramp lane index i (code 0 => i) and A/B offsets
    p.movi_v(1, 0, sync=False)
    p.w.append(RAMP_WORD)
    p.w.append(A.vec_binary(INT["add"], reg=8, src_a=0, src_b=0, mode=1)); p.sync()
    p.w.append(A.vec_binary(INT["add"], reg=8, src_a=8, src_b=8, mode=1)); p.sync()
    p.movi_v(2, 0x2000)
    p.w.append(A.vec_binary(INT["add"], reg=9, src_a=8, src_b=2, mode=1)); p.sync()
    p.load4(1, 8)
    p.load4(2, 9)
    p.tma_sync()
    p.sync()
    # ---- stage 1: split acc -> a_hi (f32), a_lo (f32) ----
    p.cvt("s32_f32", 3, 1)              # v3 = a_hi
    p.cvt("f32_s32", 4, 3)              # v4 = hi_i
    p.movi_f(5, -DD_FLAG_T)
    _fadd(p, 5, 3, 5)                   # d = a_hi - T
    p.movi_f(6, 0.0)
    _fmax(p, 5, 5, 6)
    p.movi_f(6, 1.0)
    _fmin(p, 5, 5, 6)                   # flag_f in {0,1}
    p.cvt("f32_s32", 5, 5)              # flag_i
    _isub(p, 1, 1, 4)                   # acc - hi_i
    _isub(p, 1, 1, 5)                   # - flag
    p.cvt("s32_f32", 1, 1)              # v1 = a_lo
    # ---- stage 2a: two_prod(a_hi=v3, r=v2) -> P1=v4, E1=v5 ----
    _fmul(p, 4, 3, 2)                   # P1 = a_hi * r
    p.movi_f(10, DD_SPLIT)
    _fmul(p, 6, 10, 3)                  # t = SPLIT*a_hi
    p.movi_f(10, -1.0)
    _fmul(p, 7, 10, 3)                  # -a_hi
    _fadd(p, 7, 6, 7)                   # u = t - a_hi
    _fmul(p, 7, 10, 7)                  # -u
    _fadd(p, 6, 6, 7)                   # ah
    _fmul(p, 7, 10, 6)                  # -ah
    _fadd(p, 7, 3, 7)                   # al
    p.movi_f(10, DD_SPLIT)
    _fmul(p, 8, 10, 2)                  # t = SPLIT*r
    p.movi_f(10, -1.0)
    _fmul(p, 9, 10, 2)                  # -r
    _fadd(p, 9, 8, 9)                   # u
    _fmul(p, 9, 10, 9)                  # -u
    _fadd(p, 8, 8, 9)                   # bh
    _fmul(p, 9, 10, 8)                  # -bh
    _fadd(p, 9, 2, 9)                   # bl
    _fmul(p, 11, 10, 4)                 # -P1
    _fmul(p, 12, 6, 8)                  # ah*bh
    _fadd(p, 5, 12, 11)                 # ah*bh - P1
    _fmul(p, 12, 6, 9)
    _fadd(p, 5, 5, 12)
    _fmul(p, 12, 7, 8)
    _fadd(p, 5, 5, 12)
    _fmul(p, 12, 7, 9)
    _fadd(p, 5, 5, 12)                  # E1
    # ---- stage 2b: two_prod(a_lo=v1, r=v2) -> P2=v6, E2=v7 ----
    _fmul(p, 6, 1, 2)                   # P2
    p.movi_f(12, DD_SPLIT)
    _fmul(p, 8, 12, 1)                  # t
    p.movi_f(12, -1.0)
    _fmul(p, 9, 12, 1)                  # -a_lo
    _fadd(p, 9, 8, 9)
    _fmul(p, 9, 12, 9)
    _fadd(p, 8, 8, 9)                   # ah
    _fmul(p, 9, 12, 8)
    _fadd(p, 9, 1, 9)                   # al
    p.movi_f(12, DD_SPLIT)
    _fmul(p, 10, 12, 2)
    p.movi_f(12, -1.0)
    _fmul(p, 11, 12, 2)
    _fadd(p, 11, 10, 11)
    _fmul(p, 11, 12, 11)
    _fadd(p, 10, 10, 11)                # bh
    _fmul(p, 11, 12, 10)
    _fadd(p, 11, 2, 11)                 # bl
    _fmul(p, 14, 12, 6)                 # -P2
    _fmul(p, 3, 8, 10)
    _fadd(p, 7, 3, 14)
    _fmul(p, 3, 8, 11)
    _fadd(p, 7, 7, 3)
    _fmul(p, 3, 9, 10)
    _fadd(p, 7, 7, 3)
    _fmul(p, 3, 9, 11)
    _fadd(p, 7, 7, 3)                   # E2
    # ---- stage 3: h,l = two_sum(P1=v4, P2=v6); lo=(l+E1)+E2 ----
    _fadd(p, 8, 4, 6)                   # s = P1 + P2
    p.movi_f(12, -1.0)
    _fmul(p, 9, 12, 4)                  # -P1
    _fadd(p, 9, 8, 9)                   # bb = s - P1
    _fmul(p, 10, 12, 9)                 # -bb
    _fadd(p, 10, 8, 10)                 # s - bb
    _fmul(p, 10, 12, 10)                # -(s - bb)
    _fadd(p, 11, 4, 10)                 # P1 - (s - bb)
    _fmul(p, 9, 12, 9)                  # -bb
    _fadd(p, 9, 6, 9)                   # P2 - bb
    _fadd(p, 9, 11, 9)                  # l
    _fadd(p, 9, 9, 5)                   # l + E1
    _fadd(p, 9, 9, 7)                   # lo
    # add yzp (v13): s=h+y, v=s-h, e=(h-(s-v))+(y-v), lo+=e
    _fadd(p, 10, 8, 13)                 # s
    _fmul(p, 11, 12, 8)                 # -h
    _fadd(p, 11, 10, 11)                # v = s - h
    _fmul(p, 14, 12, 11)                # -v
    _fadd(p, 14, 10, 14)                # s - v
    _fmul(p, 14, 12, 14)                # -(s - v)
    _fadd(p, 14, 8, 14)                 # h - (s - v)
    _fmul(p, 11, 12, 11)                # -v
    _fadd(p, 11, 13, 11)                # y - v
    _fadd(p, 14, 14, 11)                # e
    _fadd(p, 9, 9, 14)                  # lo += e
    # ---- stage 4: clamp hi [-1024,1024], magic round, cvt, clamp [0,255] ----
    p.movi_f(11, -1024.0)
    _fmax(p, 10, 10, 11)
    p.movi_f(11, 1024.0)
    _fmin(p, 10, 10, 11)                # hi_c
    p.movi_f(11, DD_MAGIC)
    _fadd(p, 12, 10, 11)                # h + MAGIC
    p.movi_f(11, -DD_MAGIC)
    _fadd(p, 12, 12, 11)                # q0
    p.movi_f(11, -1.0)
    _fmul(p, 11, 11, 12)                # -q0
    _fadd(p, 10, 10, 11)                # hi_c - q0
    _fadd(p, 10, 10, 9)                 # rem = (hi_c-q0)+lo
    p.movi_f(11, DD_MAGIC)
    _fadd(p, 10, 10, 11)
    p.movi_f(11, -DD_MAGIC)
    _fadd(p, 10, 10, 11)                # d
    _fadd(p, 10, 10, 12)                # q = q0 + d
    p.cvt("f32_s32", 10, 10)
    p.movi_i(11, 0)
    p.iop("smax", 10, 10, 11)
    p.movi_i(11, 255)
    p.iop("smin", 10, 10, 11)
    p.sync(); p.nop(); p.sync()
    # store offset v0 = i | 0x4000 (v0 currently holds lane i)
    p.movi_i(11, 0x4000)
    p.w.append(A.vec_binary(INT["or"], reg=0, src_a=0, src_b=11, mode=1)); p.sync()
    p.store_u8(10, 0)
    p.store_tail()
    return p


def dd_requant_words():
    return dd_requant_prog().finish(presave=True)


def build_elf_bytes():
    def _text(words):
        raw = b"".join(struct.pack("<Q", w) for w in words)
        if len(raw) % 128:
            raw += struct.pack("<Q", A.NOP_WORD) * ((128 - len(raw) % 128) // 8)
        return raw
    defs = [A.KernelDef(name=MERGE_NAME, text=_text(merge_words()),
                        abi=ABI, info=INFO, arg=ARG)]
    defs.append(A.KernelDef(name=DD_NAME, text=_text(dd_requant_words()),
                            abi=ABI, info=INFO, arg=ARG))
    return A.build_elf(defs, module_name=MODULE_NAME)


if __name__ == "__main__":
    w = merge_words()
    wd = dd_requant_words()
    data = build_elf_bytes()
    print("merge words:", len(w), "dd words:", len(wd), "ELF:", len(data),
          "sha256:", hashlib.sha256(data).hexdigest())
    # merge self test
    rng = np.random.default_rng(1)
    n = 4
    a = rng.integers(-4_000_000, 4_000_001, size=(n, 512)).astype(np.float32)
    b = rng.integers(-2**31, 2**31, size=(n, 512)).astype(np.int32)
    regs = simulate(merge_prog(), a.view(np.uint32), b.view(np.uint32))
    got = regs[1].view(np.int32)
    ref = (np.rint(a.astype(np.float64)).astype(np.int64).astype(np.int32).astype(np.int64) + b.astype(np.int64))
    ref = (ref & 0xFFFFFFFF).astype(np.uint32).view(np.int32)
    print("merge sim mismatch:", int((got != ref).sum()), "/", got.size)
    # dd simulation: random per-chunk OC patterns
    import xmnpu_int8_device as D
    for oc in (8, 16, 32, 64, 128, 256, 512):
        R = 512 // oc
        nb = 8
        acc = rng.integers(-2**31, 2**31 - 1, size=(nb * R, oc)).astype(np.int64).astype(np.int32)
        r32 = (rng.integers(-500, 501, size=oc).astype(np.float64) / (R + 3.0) / 1000.0).astype(np.float32)
        yzp = int(rng.integers(0, 256))
        rr = np.tile(r32, R)
        regs = simulate(dd_requant_prog(), acc.reshape(nb, 512).view(np.uint32),
                        np.broadcast_to(rr.view(np.uint32), (nb, 512)), yzp_f32=float(yzp))
        got8 = (regs[10] & 0xFF).astype(np.uint8).ravel()
        ref64, _ = D.exact64_requant(acc, r32, yzp, "u8")
        bad = int((got8 != ref64.reshape(-1)).sum())
        print("dd sim oc=%d mismatch: %d / %d" % (oc, bad, got8.size))
    # v_480 layer golden check (single OC=16 chunk)
    ir, feed, _ = D.load_model_ir("mobile")
    consts = D.const_env_from_ir(ir)
    metas = ir["buffers"]
    nd = next(n for n in ir["nodes"] if n.get("out") == "v_480_quantized")
    plan = D.build_plan(nd, consts, metas)
    g = plan.geom
    env = D.golden_forward(ir, feed)
    x, xs, xzp, wname, ws, wzp, ys, yzp, b = nd["in"]
    A0 = D.build_A_reference(g, env[x], plan.xzp)
    ww = np.asarray(consts[wname], dtype=np.int8).reshape(g.OC, g.Cg, g.KH, g.KW)
    Wmat, _ = D.build_weight_matrices(g, ww, consts[wzp])
    tot = A0.astype(np.int64) @ Wmat.astype(np.int64).T + plan.B_i32.astype(np.int64).reshape(1, -1)
    tot32 = D.i32_wrap(tot)
    OCp = len(plan.r32)
    n_pix = g.N * g.OH * g.OW
    rows = tot32.reshape(n_pix, OCp).astype(np.int32)
    nb = rows.size // 512
    R = 512 // OCp
    rr = np.tile(plan.r32[:OCp], R).astype(np.float32)
    regs = simulate(dd_requant_prog(), rows.reshape(nb, 512).view(np.uint32),
                    np.broadcast_to(rr.view(np.uint32), (nb, 512)), yzp_f32=float(plan.yzp))
    got8 = (regs[10] & 0xFF).astype(np.uint8).reshape(n_pix, OCp)[:, :g.OC]
    gold = np.asarray(env[nd["out"]], dtype=np.uint8).reshape(n_pix, g.OC)
    print("v_480 dd sim vs golden mismatch:", int((got8 != gold).sum()), "/", gold.size)
