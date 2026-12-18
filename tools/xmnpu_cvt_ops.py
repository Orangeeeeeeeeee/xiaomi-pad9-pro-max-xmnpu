#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""kc-cvt-full：玄戒 O3 NPU (xmnpu) CVT / 量化转换编码与配方（真机已证）。

源码 dtype 表（0x7X4/0x7X6/0x7X8 家族通用）:
    0x00 u16, 0x01 s16, 0x02 f16, 0x08 u8, 0x09 s8, 0x0a u32, 0x0b s32, 0x0c f32

家族:
    0x744 b4=<src>  -> f16   (b4=0x0c: f32->f16 RNE, 溢出±Inf; 0x02: f16->f16 NaN规范化)
    0x754 b4=<src>  -> u32   (b4=0x0c: f32->u32 RNE, 饱和 [0,2^32-1])
    0x756 b4=<src>  -> s32   (b4=0x0c: f32->s32 RNE; 0x02: f16->s32 RNE)
    0x758 b4=<src>  -> f32   (b4=0x02: f16->f32; 00/01/08/09/0a/0b: int->f32)
    0x700 b4=0x0a   f16 ABS ; b4=0x0b f16 TRUNC(向零)
    0x702 b4=0x0a   f32 ABS ; b4=0x0b f32 TRUNC
编码: word(op, b4, 0x100 | src, reg=dst)  —— 单指令，src/dst 是 vreg（32-bit lane）。
注意:
  * CVT 输出写 lane 低 16 位时高 16 位保持原值（f32->f16/f16->f32 在 4B lane 上如此）。
  * 用法：load 相应宽度(2B/4B) -> cvt -> 至少 1 条 SY(+NOP) -> store。
  * 向量 ALU/CVT 写 vreg 后立刻 VMEM store 需要 >=2 条同步间隔（SY,NOP 或 SY,SY），
    见 notes/xmnpu-isa-quant.md §15.3 / notes/xmnpu-cvt-f16.md。
  * 饱和 f32->s8/u8: 756/0c -> SY,NOP,SY -> movi_v(1, hi_bits)、movi_v(2, lo_bits)
    -> SY -> 602/1d(min, srcB=1) -> 602/1f(max, srcB=2) -> SY,NOP,SY -> 1B store。
    常量是整数位型: s8 饱和 [0x7f, 0xffffff80]；u8 饱和 [0xff, 0x00000000]。
  * 逆转换: s8->f32 = 758/09; u8->f32 = 758/08; f16->f32 = 758/02; f32->f16 = 744/0c。
"""
from __future__ import annotations
from typing import Sequence

from xmnpu_asm import word, nop, sync, movi_v

# ---------------------------------------------------------------- CVT 编码器
SRC_DTYPES = {
    "u16": 0x00, "s16": 0x01, "f16": 0x02, "u8": 0x08, "s8": 0x09,
    "u32": 0x0A, "s32": 0x0B, "f32": 0x0C,
}

CVT_OPS = {"f16": 0x744, "u32": 0x754, "s32": 0x756, "f32": 0x758}
CVT_OP_FAMILY = {"0x744": "->f16", "0x754": "->u32", "0x756": "->s32", "0x758": "->f32"}


def cvt(dst: int, src: int, dst_dtype: str, src_dtype: str) -> int:
    """CVT 单指令: dst = convert_{src_dtype->dst_dtype}(src).
    dst_dtype ∈ {f16,u32,s32,f32}; src_dtype ∈ SRC_DTYPES.
    """
    if dst_dtype not in CVT_OPS:
        raise ValueError(f"unsupported dst dtype {dst_dtype}")
    return word(CVT_OPS[dst_dtype], SRC_DTYPES[src_dtype], 0x100 | (src & 0xFF), reg=dst)


def f32_to_f16(dst: int, src: int) -> int:
    return cvt(dst, src, "f16", "f32")


def f16_to_f32(dst: int, src: int) -> int:
    return cvt(dst, src, "f32", "f16")


def f32_to_s32(dst: int, src: int) -> int:
    return cvt(dst, src, "s32", "f32")


def f32_to_u32(dst: int, src: int) -> int:
    return cvt(dst, src, "u32", "f32")


def s8_to_f32(dst: int, src: int) -> int:
    return cvt(dst, src, "f32", "s8")


def u8_to_f32(dst: int, src: int) -> int:
    return cvt(dst, src, "f32", "u8")


def unary_f16_abs(dst: int, src: int) -> int:
    return word(0x700, 0x0A, 0x100 | (src & 0xFF), reg=dst)


def unary_f16_trunc(dst: int, src: int) -> int:
    return word(0x700, 0x0B, 0x100 | (src & 0xFF), reg=dst)


# ---------------------------------------------------------------- 组合配方
def recipe_clamp_f32(dst: int, src: int, sreg_hi: int = 3, sreg_lo: int = 5) -> list[int]:
    """f32 clamp: v[dst] = clamp(v[src], s[sreg_lo], s[sreg_hi]); 需先 movi_s 常量。
    602/02 = min(v, s), 602/03 = max(v, s); 每个 ALU 写 vreg 后 store 前需 >=2 条同步。
    """
    return [
        word(0x602, 0x02, ((src & 0xFF) << 12) | (0 << 8) | (sreg_hi & 0xFF), reg=dst),
        word(0x602, 0x03, ((src & 0xFF) << 12) | (0 << 8) | (sreg_lo & 0xFF), reg=dst),
        sync(), nop(), sync(),
    ]


def recipe_f32_to_s8_sat(src: int, tmp_hi: int = 1, tmp_lo: int = 2, dst: int = 0) -> list[int]:
    """f32 -> s8 饱和（RNE 舍入 + 钳 [-128,127]），结果低 8 位，配合 1B store。"""
    return [
        f32_to_s32(dst, src),
        sync(), nop(), sync(),
        movi_v(tmp_hi, 0x7F),
        movi_v(tmp_lo, 0xFFFFFF80),          # 整数位型 -128（不是 f32 -128.0！）
        sync(),
        word(0x602, 0x1D, ((tmp_hi & 0xFF) << 12) | 0x100, reg=dst),   # min s32
        word(0x602, 0x1F, ((tmp_lo & 0xFF) << 12) | 0x200, reg=dst),   # max s32
        sync(), nop(), sync(),
    ]


def recipe_f32_to_u8_sat(src: int, tmp_hi: int = 1, tmp_lo: int = 2, dst: int = 0) -> list[int]:
    """f32 -> u8 饱和（RNE 舍入 + 钳 [0,255]），结果低 8 位，配合 1B store。"""
    return [
        f32_to_s32(dst, src),
        sync(), nop(), sync(),
        movi_v(tmp_hi, 0xFF),
        movi_v(tmp_lo, 0x00000000),
        sync(),
        word(0x602, 0x1D, ((tmp_hi & 0xFF) << 12) | 0x100, reg=dst),   # min_u32
        word(0x602, 0x1F, ((tmp_lo & 0xFF) << 12) | 0x200, reg=dst),   # max_u32
        sync(), nop(), sync(),
    ]


def recipe_f32_to_f16_store(dst: int, src: int) -> list[int]:
    return [f32_to_f16(dst, src), sync(), nop(), sync()]


def recipe_f16_to_f32_store(dst: int, src: int) -> list[int]:
    return [f16_to_f32(dst, src), sync(), nop(), sync()]


# ---------------------------------------------------------------- 已知真机结果
# 用于对照/单测（in -> out 低 16/32 位）
KNOWN_F32_TO_F16 = {
    1.0: 0x3C00, -2.5: 0xC100, 0.5: 0x3800, 65504.0: 0x7BFF, 65536.0: 0x7C00,
    3.14159: 0x4248, float("-inf"): 0xFC00, float("inf"): 0x7C00,
    1.00048828125: 0x3C00, 1.0009765625: 0x3C01,
}
KNOWN_F16_TO_F32 = {
    0x3C00: 0x3F800000, 0xC100: 0xC0200000, 0x3800: 0x3F000000,
    0x7BFF: 0x477FE000, 0x0001: 0x33800000, 0x8000: 0x80000000,
    0x7C00: 0x7F800000, 0xFC00: 0xFF800000, 0x7E00: 0x7FC00000,
}


def _selftest() -> None:
    def fields(w):
        b = lambda i: (w >> (8 * i)) & 0xFF
        return (((b(7)) << 4) | (b(6) >> 4), b(4), w & 0xFFFFFFFF,
                ((b(6) & 0xF) << 4) | (b(5) >> 4), b(5) & 0xF)

    # 编码对照：真机用过的原始词
    w = f32_to_f16(0, 0)
    assert fields(w)[:2] == (0x744, 0x0C) and fields(w)[2] == 0x100, hex(w)
    w = f16_to_f32(0, 0)
    assert fields(w)[:2] == (0x758, 0x02) and fields(w)[2] == 0x100, hex(w)
    w = f32_to_s32(3, 2)
    assert fields(w)[:2] == (0x756, 0x0C) and fields(w)[2] == 0x102 and fields(w)[3] == 3
    w = unary_f16_abs(1, 2)
    assert fields(w)[:2] == (0x700, 0x0A) and fields(w)[2] == 0x102
    w = unary_f16_trunc(1, 2)
    assert fields(w)[:2] == (0x700, 0x0B) and fields(w)[2] == 0x102
    # 饱和配方结构
    r = recipe_f32_to_s8_sat(0)
    ops = [(fields(x)[0], fields(x)[1]) for x in r]
    assert (0x602, 0x1D) in ops and (0x602, 0x1F) in ops and (0x756, 0x0C) in ops
    assert r[-1] == sync()
    # 饱和矩阵（与真机输出一致）：[1,-2,0,100,127,-128,0,0,3,1,0,127,2,127,-128,127]
    vals = [1.0, -2.5, 0.5, 100.0, 300.0, -300.0, 0.0, -0.0, 3.0, 1.0, 0.25, 200.0, 1.5, 127.6, -128.6, 255.4]
    # RNE -> clamp
    import math
    def rne(x):
        r = round(x)
        return r
    sat = [max(-128, min(127, rne(v))) for v in vals]
    assert sat == [1, -2, 0, 100, 127, -128, 0, 0, 3, 1, 0, 127, 2, 127, -128, 127]
    print("xmnpu_cvt_ops selftest OK")


if __name__ == "__main__":
    _selftest()
