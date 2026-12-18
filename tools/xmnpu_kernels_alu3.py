#!/usr/bin/env python3
"""xmnpu 0x600/0x602/0x700/0x702/0x512/0x524 向量 ALU 参考与自写内核配方.

来源：kc-isa2 在 2026-12-17 的真机探针（p28/p30a–p30e），
详见 notes/xmnpu-isa-vmem-alu.md §9、§10。

本模块是"编码器 + 对照表"，不直接跑设备；内核拼装可配合
tools/xmnpu_asm.py（Asm/word/movi_v/...）或 /tmp/kc-isa2/p5/mk.py。

核心字段约定（真机确认）：
  0x602（f32/int32 二元/夹取）与 0x600（f16 二元/夹取）：
      word(op, b4, low, reg=dst_vreg, b5l=0xF)
      low = (srcB << 12) | (mode << 8) | srcA
      mode=1: v[dst] = op( v[srcA], v[srcB] )        # 两个 vreg 操作数
      mode=0: v[dst] = op( s[srcA], v[srcB] )        # srcA 是 sreg 索引(取 32-bit sreg 值)
      （mode=2 实测与 mode=0 结果一致；未深挖。）
  0x702（f32 一元）与 0x700（f16 一元）：
      low = 0x100 | src_vreg（b4=子操作，如 0x0a=ABS）
  0x512：v[dst] = v[low[15:12]]（搬运，其它低位字段忽略）
  0x524：v[dst] = v[low[7:0]]  （搬运；low[11:8]=2 时结果 0）
  0x512/0x524 的 low[31:24]=0x13 会 StreamSync=14。

真机验证过的子操作（"f32" 指 0x602；"f16" 指 0x600）：
  00=MUL(f32/f16)，01=ADD(f32/f16)，02=MIN，03=MAX，0b=MIN，
  0e..11=int MUL，14..19=int ADD（位型），1a=int SUB（602 为 int32，
  600 为 int16），1b..1d=int MIN，1e/1f=int MAX，
  602/0a=f32->f16x2 pack（低16=f16(srcA)，高16=f16(srcB)），
  602/0c/0d=(srcB[15:0]<<16)|srcA[15:0]，30=返回 srcA，31=返回 srcB。
  f32 SUB 不存在；用 602/14 翻符号 + 602/01 加（配方见下）。
  RELU/CLAMP：d20/01 sX=imm32（MOVI sreg, imm32）后接
  602/03(mode=0, srcA=X) 做 max(.,sX) 或 602/02(mode=0, srcA=X) 做 min(.,sX)；
  600 同理用于 f16。
"""
from __future__ import annotations

import os
import struct
import sys

_THIS = os.path.dirname(os.path.abspath(__file__))
if _THIS not in sys.path:
    sys.path.insert(0, _THIS)

import xmnpu_asm as A  # noqa: E402

# ---------------------------------------------------------------------------
# 对照表（真机验证）
# ---------------------------------------------------------------------------
OP602_NAMES = {
    0x00: "f32 MUL", 0x01: "f32 ADD", 0x02: "f32 MIN", 0x03: "f32 MAX",
    0x0A: "f32->f16x2 pack (lo=f16(srcA), hi=f16(srcB))",
    0x0B: "f32 MIN", 0x0C: "u16 pack (hi=srcB[15:0], lo=srcA[15:0])",
    0x0D: "u16 pack (同 0x0c)",
    0x0E: "int MUL", 0x0F: "int MUL", 0x10: "int MUL", 0x11: "int MUL",
    0x14: "int ADD(raw bits)", 0x15: "int ADD", 0x16: "int ADD",
    0x17: "int ADD", 0x18: "int ADD", 0x19: "int ADD",
    0x1A: "int32 SUB(raw bits)",
    0x1B: "int MIN", 0x1C: "int MIN", 0x1D: "int MIN",
    0x1E: "int MAX", 0x1F: "int MAX",
    0x2F: "返回 srcA(推测)", 0x30: "返回 srcA", 0x31: "返回 srcB",
    0x32: "疑 >>8 (未定)", 0x36: "返回 srcA(推测)",
}
OP600_NAMES = {
    0x00: "f16 MUL", 0x01: "f16 ADD", 0x02: "f16 MIN", 0x03: "f16 MAX",
    0x0A: "未解(f16 输入给 0xd002)",
    0x0B: "f16 MIN",
    0x0C: "低16打包(同 602/0c)", 0x0D: "低16打包(同 602/0c)",
    0x0E: "int MUL(16?)", 0x11: "int MUL(16?)",
    0x14: "int16 ADD(推断)", 0x1A: "int16 SUB",
    0x1B: "int MIN(16)", 0x1E: "int MAX(16)", 0x1F: "int MAX(16)",
    0x30: "返回 srcA", 0x31: "返回 srcB",
}
VEC_UNARY_700_702 = {
    0x0A: "ABS（702=f32 / 700=f16）",
    0x05: "NOT（f32，kc-asm 已证）",
}
# 602/600 的 MIN/MAX 子操作码（用于 clamp）
SUB_MIN = 0x02
SUB_MAX = 0x03

# d20/01 只能写普通 sreg；0xf0+ 走 d20/00。不要用 s1/s6/s7/s10/s12/s14 当地址，
# 也不要 movi_s(1,x!=0)/movi_s(7,x!=0)（会令经 s0/s6 的 store 静默失效，见 §9.5）。


# ---------------------------------------------------------------------------
# 编码器
# ---------------------------------------------------------------------------
def alu(op_family: int, subop: int, dst: int = 0, src_a: int = 1,
        src_b: int = 2, mode: int = 1, b5l: int = 0xF) -> int:
    """0x602 / 0x600 二元/夹取指令。

    mode=1: v[dst] = op(v[src_a], v[src_b])
    mode=0: v[dst] = op(s[src_a], v[src_b])   # src_a 是 sreg 索引
    """
    assert op_family in (0x600, 0x602)
    assert 0 <= src_b < 16, "srcB 4-bit"
    if mode == 1:
        assert 0 <= src_a < 16, "mode=1 时 srcA 为 4-bit vreg 号"
    else:
        assert 0 <= src_a <= 0xFF, "mode=0 时 srcA 为 sreg 索引(8-bit)"
    low = ((src_b & 0xF) << 12) | ((mode & 0xF) << 8) | (src_a & 0xFF)
    return A.word(op_family, subop, low, reg=dst, b5l=b5l)


def alu_v(op_family: int, subop: int, dst: int, src_a: int, src_b: int = 0) -> int:
    """mode=1 便捷封装：v[dst] = op(v[src_a], v[src_b])。"""
    return alu(op_family, subop, dst, src_a, src_b, mode=1)


def alu_s(op_family: int, subop: int, dst: int, sreg: int, src_b: int) -> int:
    """mode=0 便捷封装：v[dst] = op(s[sreg], v[src_b])。sreg 需先 d20/01 赋值。"""
    return alu(op_family, subop, dst, sreg, src_b, mode=0)


def unary_f32(subop: int, dst: int, src: int, b5l: int = 0xF) -> int:
    """0x702 一元（f32）：v[dst] = op(v[src])，low=0x100|src。"""
    return A.word(0x702, subop, 0x100 | (src & 0xFF), reg=dst, b5l=b5l)


def unary_f16(subop: int, dst: int, src: int, b5l: int = 0xF) -> int:
    """0x700 一元（f16）：v[dst] = op(v[src])，low=0x100|src。"""
    return A.word(0x700, subop, 0x100 | (src & 0xFF), reg=dst, b5l=b5l)


def vmov_512(dst: int, src: int, b4: int = 0x00) -> int:
    """0x512/00：v[dst] = v[src]（src 在 low[15:12]）。"""
    return A.word(0x512, b4, (src & 0xF) << 12, reg=dst)


def vmov_524(dst: int, src: int, b4: int = 0x00, mode: int = 0) -> int:
    """0x524/00：v[dst] = v[src]（src 在 low[7:0]；mode 位 low[11:8]，0/1 正常、2 给 0）。"""
    return A.word(0x524, b4, ((mode & 0xF) << 8) | (src & 0xFF), reg=dst)


# ---------------------------------------------------------------------------
# 已验证配方（p30d/p30e）
# ---------------------------------------------------------------------------
def recipe_f32_add(dst: int, a: int, b: int) -> list[int]:
    """v[dst] = v[a] + v[b] (f32)。"""
    return [A.sync(), alu_v(0x602, 0x01, dst, a, b), A.sync()]


def recipe_f32_sub(dst: int, a: int, b: int, tmp: int = 6) -> list[int]:
    """v[dst] = v[a] - v[b] (f32)。p30d SUB_A/SUB_B：2.0-3.0=-1.0 ✓。

    原理：602/14 是 int32 位型加法；srcB_bits + 0x80000000 = 翻符号位。
    要求 tmp 先 movi_v(tmp, 0x80000000)，且 tmp 不与 a/b/dst 冲突。
    """
    return [
        A.movi_v(tmp, 0x80000000), A.sync(),
        alu_v(0x602, 0x14, tmp, tmp, b), A.sync(),   # tmp = bits(b) + 0x80000000
        alu_v(0x602, 0x01, dst, a, tmp), A.sync(),   # f32 add
    ]


def recipe_f32_mul(dst: int, a: int, b: int) -> list[int]:
    return [A.sync(), alu_v(0x602, 0x00, dst, a, b), A.sync()]


def recipe_f32_minmax(dst: int, a: int, b: int, is_max: bool = True) -> list[int]:
    return [A.sync(), alu_v(0x602, SUB_MAX if is_max else SUB_MIN, dst, a, b), A.sync()]


def recipe_clamp(dst: int, src: int, sreg: int, lo_bound: bool = True) -> list[int]:
    """clamp 单边：sreg 先 movi_s(sreg, imm32_bits)，然后 max(src,sreg) 或 min(src,sreg)。

    lo_bound=True  -> v[dst] = max(v[src], s[sreg])（RELU = max(x,0)：sreg=0）
    lo_bound=False -> v[dst] = min(v[src], s[sreg])（RELU6 上限）
    """
    return [
        A.sync(),
        alu_s(0x602, SUB_MAX if lo_bound else SUB_MIN, dst, sreg, src),
        A.sync(),
    ]


def recipe_relu6_f32(dst: int, src: int, sreg_zero: int = 3, sreg_six: int = 5) -> list[int]:
    """RELU6(f32)：max(x, s[sreg_zero]=0) 后 min(., s[sreg_six]=6.0f)。

    注意 sreg 不要用 s1/s6/s7/s10/s12/s14；ABI sreg 需覆盖用到的 sreg。
    """
    return [
        A.movi_s(sreg_zero, 0x00000000),
        A.movi_s(sreg_six, 0x40C00000),  # 6.0f
        A.sync(),
        alu_s(0x602, SUB_MAX, dst, sreg_zero, src),
        A.sync(),
        alu_s(0x602, SUB_MIN, dst, sreg_six, dst),
        A.sync(),
    ]


def recipe_abs_f32(dst: int, src: int) -> list[int]:
    return [A.sync(), unary_f32(0x0A, dst, src), A.sync()]


def recipe_abs_f16(dst: int, src: int) -> list[int]:
    return [A.sync(), unary_f16(0x0A, dst, src), A.sync()]


def recipe_f16_add(dst: int, a: int, b: int) -> list[int]:
    return [A.sync(), alu_v(0x600, 0x01, dst, a, b), A.sync()]


def recipe_f16_mul(dst: int, a: int, b: int) -> list[int]:
    return [A.sync(), alu_v(0x600, 0x00, dst, a, b), A.sync()]


def recipe_f16_minmax(dst: int, a: int, b: int, is_max: bool = True) -> list[int]:
    return [A.sync(), alu_v(0x600, SUB_MAX if is_max else SUB_MIN, dst, a, b), A.sync()]


def f16_bits(x: float) -> int:
    """python float -> f16 16-bit 位型（用于 movi_v/movi_s 的 f16 常量）。"""
    import numpy as np
    return int(np.array([x], dtype=np.float16).view(np.uint16)[0])


# ---------------------------------------------------------------------------
# selftest：核对编码字与 §10 表格
# ---------------------------------------------------------------------------
def _selftest() -> None:
    assert alu_v(0x602, 0x01, 0, 1, 2) == A.word(0x602, 0x01, 0x2101, reg=0, b5l=0xF)
    assert alu_s(0x602, 0x03, 0, 0x17, 1) == A.word(0x602, 0x03, 0x1017, reg=0, b5l=0xF)
    assert alu_v(0x600, 0x02, 0, 1, 2) == A.word(0x600, 0x02, 0x2101, reg=0, b5l=0xF)
    assert unary_f16(0x0A, 1, 1) == A.word(0x700, 0x0A, 0x101, reg=1, b5l=0xF)
    assert unary_f32(0x0A, 1, 1) == A.word(0x702, 0x0A, 0x101, reg=1, b5l=0xF)
    assert vmov_512(0, 1) == A.word(0x512, 0x00, 0x1000, reg=0)
    assert vmov_524(0, 2) == A.word(0x524, 0x00, 0x0002, reg=0)
    # 配方编码核对：copyKernel stock RELU 序列
    assert recipe_clamp(1, 1, 0x17, True)[1] == A.word(0x602, 0x03, 0x1017, reg=1, b5l=0xF)
    assert recipe_f32_sub(5, 1, 2, tmp=4)[2] == A.word(0x602, 0x14, (2 << 12) | (1 << 8) | 4, reg=4, b5l=0xF)
    print("OP602 sub-ops:", ", ".join("%02x:%s" % (k, v) for k, v in sorted(OP602_NAMES.items())))
    print("OP600 sub-ops:", ", ".join("%02x:%s" % (k, v) for k, v in sorted(OP600_NAMES.items())))
    print("selftest passed: 8 encodings")


if __name__ == "__main__":
    _selftest()
