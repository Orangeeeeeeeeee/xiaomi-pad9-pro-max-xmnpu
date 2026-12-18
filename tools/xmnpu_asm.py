#!/usr/bin/env python3
"""xmnpu (玄戒 O3 NPU) 汇编器 DSL / 内核构建器.

目标:
  * 用可读的 Python DSL 从零拼出 xmnpu kernel 指令流 (8B word, 小端)
  * 支持标签 + 分支位移自动回填 (s20, 单位 1 条指令 = 8B)
  * 自动 NOP 填充到 128B cache line 对齐 (.k_text 长度恒为 128 的倍数)
  * 配合 tools/xmnpu_elf.py 生成新 .mida ELF (可传 kernel 名 / .k_abi / .k_info / .k_arg)
  * 已用 copyKernel 真机验证的编码序列见 tools/xmnpu_kernels.py 与 notes/xmnpu-asm.md

指令字格式 (见 notes/xmnpu-isa-draft.md §2):
   63    56 55    52 51    48 47    44 43    40 39    32 31           0
  +--------+--------+--------+--------+--------+--------+--------------+
  |   b7   |  b6h   |  b6l   |  b5h   |  b5l   |   b4   |    low32     |
  +--------+--------+--------+--------+--------+--------+--------------+
   op = (b7<<4) | b6h   (12-bit family)
   reg = (b6l<<4) | b5h  (8-bit register index; sreg or vreg depends on family/b4)
   b5l 默认 0xf ("无辅助字段"); 分支/控制类 b6l=0xf 等不使用 reg 字段.

真机已验证 (notes/xmnpu-phase0-runtime-validation.md):
  * 0xd4000000_00000000 = NOP / 填充; 0xd4000001_00000000 = EXIT
  * 0xd20 b4=01 = MOVI sreg, imm32        (copyKernel@0x80 s6=1, stride 实验)
  * 0xd4c b4=02 b5h=0xa = 分支, PC 基址 target = pc + s20(imm)*8 (copyKernel@0xd8)
  * 0xd44 b4=02 b5h=7   = 分支, 动态实验倾向 PC 基址 (静态回归 next-PC), 本 DSL 默认 next
                           (仅在用标签时需要显式 base=), 也支持直接给 imm
  * 0x800/0x820 = VMEM load/store (0x88/0x98 被证明是数据搬运; 语义见 notes/xmnpu-asm.md)
  * 0xd60 = sync (0x90 被证明必需)
  * 0xd00/0xd02/0x602/0x702 = 标量/向量 ALU (copyKernel 逐字节复刻用)
"""
from __future__ import annotations

import os
import struct
import sys
from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Union

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import xmnpu_elf  # noqa: E402

MASK64 = (1 << 64) - 1

NOP_WORD = 0xD400000000000000
EXIT_WORD = 0xD400000100000000


# ---------------------------------------------------------------------------
# 低层编码
# ---------------------------------------------------------------------------
def word(op: int, b4: int = 0, low: int = 0, reg: Optional[int] = None,
         b5l: int = 0xF, b6l: Optional[int] = None,
         b5h: Optional[int] = None) -> int:
    """通用指令字编码.

    op  : 12-bit 家族号 (如 0xd20 / 0x702 / 0x800)
    b4  : 子操作码字节
    low : 低 32 位 (立即数/位移/打包字段)
    reg : 8-bit 寄存器号, 等价于 b6l=reg>>4, b5h=reg&0xf
    其余: 需要非标准 b6l/b5h 时显式给 (如分支 d4c: b6l=0xf, b5h=0xa)
    """
    assert 0 <= op < 0x1000
    b7 = (op >> 4) & 0xFF
    b6h = op & 0xF
    if reg is not None:
        assert b6l is None and b5h is None, "reg 与 b6l/b5h 不能同时指定"
        b6l, b5h = (reg >> 4) & 0xF, reg & 0xF
    b6l = 0 if b6l is None else b6l & 0xF
    b5h = 0 if b5h is None else b5h & 0xF
    b6 = (b6h << 4) | b6l
    b5 = (b5h << 4) | (b5l & 0xF)
    return ((b7 << 56) | (b6 << 48) | (b5 << 40) |
            ((b4 & 0xFF) << 32) | (low & 0xFFFFFFFF))


def reg_of(w: int) -> int:
    b6 = (w >> 48) & 0xFF
    b5 = (w >> 40) & 0xFF
    return ((b6 & 0xF) << 4) | ((b5 >> 4) & 0xF)


# ---------------------------------------------------------------------------
# 已确认 / 在用的指令构造器 (返回 64-bit word; Asm 类提供同名发射方法)
# ---------------------------------------------------------------------------
def nop() -> int:
    return NOP_WORD


def exit_() -> int:
    return EXIT_WORD


def movi_s(reg: int, imm: int) -> int:
    """MOVI sreg, imm32  (0xd20 b4=01; 真机已验证).

    只能写普通 sreg (语料 reg <= 0x2e); 0xf0+ 特殊 sreg (0xf7/0xfa/0xfb/...)
    必须用 movi_s_short (d20/00); 用 d20/01 写特殊 sreg 无效 (kc-isa2 probe6).
    """
    return word(0xD20, 0x01, imm, reg=reg)


def movi_s_short(reg: int, imm: int) -> int:
    """MOVI sreg, imm8 (0xd20 b4=00, low 恒 <= 0xf8 见于语料; 可写特殊 sreg).

    语料中 0xf7/0xfa/0xfb/0xf6/0x64/0x68 等特殊/控制 sreg 都由此形式写;
    copyKernel 0x30/0x60/0x70/0xa0/0xc0/0xc8 即此形式.
    """
    return word(0xD20, 0x00, imm, reg=reg)


def movi_v(reg: int, imm: int, b4: int = 0x02) -> int:
    """向量寄存器立即数 (0x702 b4=02; 真机已验证: vreg <- imm32 每 lane 广播).

    注意: b4=01 不是 MOVI (low=0 实测为元素索引, low=0xab 会 StreamSync=14).
    写入 vreg 后到 VMEM store 之前还需要再插一条 sync(), 否则 store 看不到新值.
    """
    assert b4 != 0x01, "0x702 b4=01 不是安全的 MOVI (真机实测会读索引/报错)"
    return word(0x702, b4, imm, reg=reg)


def sync(b4: int = 0x01, low: int = 0, reg: int = 0, b5l: int = 1) -> int:
    """0xd60 同步/屏障 (b5l=1; copyKernel@0x90 sync 必需, 真机验证)"""
    return word(0xD60, b4, low, reg=reg, b5l=b5l)


# 0x702 b4 = 向量一元运算, low=0x100|src_vreg; 真机已验证 (f32 lane):
#   0x0a = ABS (清 32-bit lane 符号位; fnv 2a3229433f730fa3)
#   0x05 = 按位 NOT (~lane; fnv cc85c8b0deca8ea3)
#   0x0b = 未解 (对极小/大值归零/1ULP 变化, 不是 EXP)
VEC_UNARY_VERIFIED = {
    0x05: "NOT (~32-bit lane, bitwise)",
    0x0A: "ABS (clear sign bit of 32-bit lane)",
}


def vec_unary(b4: int, reg: int = 0, src: int = 0, b5l: int = 0xF) -> int:
    """0x702 向量一元运算: vreg[reg] <- op(vreg[src]).

    真机已验证 b4: 0x05=NOT, 0x0a=ABS (均按 32-bit lane 操作; 在 u8/f16/f32
    memory 模式下都可直接作用在 VMEM load 进 vreg 的值上)。操作后到 store
    前需再插一条 sync()。
    """
    assert 0 <= src <= 0xFF, "src vreg 必须 8-bit"
    return word(0x702, b4, 0x100 | src, reg=reg, b5l=b5l)


# 0x602 b4 = 二元向量运算, low=(srcB<<12)|(mode<<8)|srcA; 真机 p28 (kc-isa2):
#   f32: 0x00 MUL, 0x01 ADD, 0x02 MIN, 0x03 MAX
#   int: 0x0e..0x11 MUL, 0x14..0x19 ADD, 0x1a SUB,
#        0x1c U32 MIN, 0x1d S32 MIN, 0x1e U32 MAX, 0x1f S32 MAX
#        (kc-asm probe3/4 修正: 0x1b 恒返回 srcA, 不是 MIN)
# mode=1 为正常计算; srcA/srcB 均为 vreg 号 (4-bit). 结果写入 reg (vreg).
# mode=0: vreg[reg] <- op(sreg[srcA 的 32-bit 值], vreg[srcB]) (kc-isa2 §10.1)
VEC_BINARY_602_VERIFIED = {
    0x00: "f32 MUL", 0x01: "f32 ADD", 0x02: "f32 MIN", 0x03: "f32 MAX",
    0x0E: "int MUL", 0x14: "int ADD", 0x1A: "int SUB",
}


def vec_binary(b4: int, reg: int = 0, src_a: int = 0, src_b: int = 1,
               mode: int = 1, b5l: int = 0xF) -> int:
    """0x602 向量二元运算: vreg[reg] <- op(vreg[src_a], vreg[src_b]).

    字段: low[7:0]=srcA, low[11:8]=mode (1=正常), low[15:12]=srcB.
    操作数/结果都是 vreg; 运行前需用 movi_v 等把 srcB 填好, 且 vector 写之后
    到本指令、本指令到 store 之间都要 sync() (见 kc-isa2 p28 探针).
    真机已验证 sub-op: 0x14 int32 ADD, 0x1a int32 SUB, 0x01 f32 ADD, 0x00 f32 MUL
    (如 addU8Kernel: v1=1; v0=v0+v1; store 低字节 -> out[i]=(in[i]+1)&0xff).
    """
    assert 0 <= src_a < 16 and 0 <= src_b < 16, "srcA/srcB 为 4-bit vreg 号"
    assert 0 <= reg <= 0xFF
    low = ((src_b & 0xF) << 12) | ((mode & 0xF) << 8) | (src_a & 0xF)
    return word(0x602, b4, low, reg=reg, b5l=b5l)


def vec_binary_600(b4: int, reg: int = 0, src_a: int = 0, src_b: int = 1,
                   mode: int = 1, b5l: int = 0xF) -> int:
    """0x600 向量二元运算: f16 对应 0x602 家族 (字段布局相同: srcA/mode/srcB)."""
    low = ((src_b & 0xF) << 12) | ((mode & 0xF) << 8) | (src_a & 0xF)
    return word(0x600, b4, low, reg=reg, b5l=b5l)


def vec_unary_f16(b4: int, reg: int = 0, src: int = 0, b5l: int = 0xF) -> int:
    """0x700 f16 向量一元运算: vreg[reg] <- op(vreg[src]); 真机 b4=0x0a ABS
    (kc-isa2 §10.1; 与 0x702 f32 一元对应). low = 0x100|src.
    """
    assert 0 <= src <= 0xFF and 0 <= reg <= 0xFF
    return word(0x700, b4, 0x100 | src, reg=reg, b5l=b5l)


def vec_binary_s(b4: int, reg: int = 0, sreg: int = 0, src_b: int = 1,
                 b5l: int = 0xF, op: int = 0x602) -> int:
    """0x602/0x600 mode=0: vreg[reg] <- op(sreg[low8] 的 32-bit 值, vreg[src_b]).

    真机 kc-isa2 §10.1: low[7:0]=sreg 号 (可 >15, 8-bit), low[11:8]=0 (mode=0),
    low[15:12]=srcB vreg, dst=reg。注意 sreg 号必须 < 内核 ABI sreg 数 (默认 16),
    且避开 s1/s6/s7/s10/s12/s14 (kc-isa2 §9.5); 常用 s3/s4/s5。
    """
    assert 0 <= sreg <= 0xFF and 0 <= src_b < 16 and 0 <= reg <= 0xFF
    low = ((src_b & 0xF) << 12) | (sreg & 0xFF)
    return word(op, b4, low, reg=reg, b5l=b5l)


def vec_move_512(reg: int = 0, src: int = 0, hi16: int = 0, b5l: int = 0xF) -> int:
    """0x512/00 vreg 搬运: vreg[reg] <- vreg[src] (源 = low[15:12]).

    真机 p28 (kc-isa2 §9.3): low[31:16] 作用未测, 默认 0.
    """
    assert 0 <= src < 16 and 0 <= reg <= 0xFF
    return word(0x512, 0x00, ((hi16 & 0xFFFF) << 16) | (src << 12), reg=reg, b5l=b5l)


def vec_move_524(reg: int = 0, src: int = 0, hi16: int = 0, b5l: int = 0xF) -> int:
    """0x524/00 vreg 搬运: vreg[reg] <- vreg[src] (源 = low[7:0]).

    真机 p28 (kc-isa2 §9.3): low[31:16] 作用未测, 默认 0.
    """
    assert 0 <= src < 16 and 0 <= reg <= 0xFF
    return word(0x524, 0x00, ((hi16 & 0xFFFF) << 16) | (src & 0xF), reg=reg, b5l=b5l)


VMEM_B4_BYTES = {0x30: 1, 0x40: 1, 0x50: 2, 0x60: 2, 0x00: 4, 0x08: 4,
                 0x10: 8, 0x20: 16}
VMEM_BYTES_B4 = {1: 0x30, 2: 0x50, 4: 0x00}


def vmem_addr(sreg: int, b4: int = 0x30) -> int:
    """VMEM 地址字段: low[7:0] = 地址 sreg 号 (该 sreg 的值是访存 VA).

    b4 决定元素宽度, 且与 low>>24 (b3=元素字节数) 严格配对 (真机 probe8/9):
      b4=0x30 1B (b3=0x01), b4=0x50 2B (b3=0x02), b4=0x00 4B (b3=0x04);
    low[15:8] (b1) 恒为 0x08 (b1=0x09 真机 StreamSync=14), b2=0, b5l=0xF.
    """
    assert 0 <= sreg <= 0xFF, "sreg 必须 8-bit (0x00..0xff)"
    assert b4 in VMEM_B4_BYTES, "未验证的 VMEM b4: 0x%02x" % b4
    n = VMEM_B4_BYTES[b4]
    return (n << 24) | (0x08 << 8) | (sreg & 0xFF)


def vmem_load(reg: int = 0, low: Optional[int] = None, b4: int = 0x30,
              b5l: int = 0xF, sreg: Optional[int] = None) -> int:
    """0x800 VMEM load: vreg(reg) <- [sreg].

    low[7:0] = 地址 sreg 号 (不是 arg slot!). 默认 copyKernel@0x88:
    reg=v0, b4=0x30 (1B), low=0x01000802 (地址取 s2).
    sreg 参数给出时等价于 low=vmem_addr(sreg, ...) —— 推荐.
    真机已验证配方 (s6 = 参数指针流字节步长 = 元素字节数 x 每轮元素数):
      u8 : b4=0x30 low=0x01000802(load)/0x01000800(store), s6=1, len=N -> N 字节
      f16: b4=0x50 low=0x02000802/0x02000800,            s6=2, len=N -> N*2 字节
      f32: b4=0x00 low=0x04000802/0x04000800,            s6=4, len=N -> N*4 字节
    """
    if sreg is not None:
        assert low is None, "sreg 与 low 不能同时指定"
        low = vmem_addr(sreg, b4)
    if low is None:
        low = vmem_addr(2, b4)
    return word(0x800, b4, low, reg=reg, b5l=b5l)


def vmem_store(reg: int = 0, low: Optional[int] = None, b4: int = 0x30,
               b5l: int = 0xF, sreg: Optional[int] = None) -> int:
    """0x820 VMEM store: [sreg] <- vreg(reg).

    low[7:0] = 地址 sreg 号 (不是 arg slot!). 默认 copyKernel@0x98:
    reg=v0, b4=0x30 (1B), low=0x01000800 (地址取 s0).
    单条 VMEM 只搬 1 个元素且不自动递增地址; 与 load 之间必须有 sync().
    f16/f32 配方同 vmem_load 文档; b4 与 low>>24 (b3) 必须配对, b1=0x08, b5l=0xF.
    """
    if sreg is not None:
        assert low is None, "sreg 与 low 不能同时指定"
        low = vmem_addr(sreg, b4)
    if low is None:
        low = vmem_addr(0, b4)
    return word(0x820, b4, low, reg=reg, b5l=b5l)


def s_alu(op: int, b4: int, low: int, reg: Optional[int] = None,
          b5l: int = 0xF, b6l: Optional[int] = None,
          b5h: Optional[int] = None) -> int:
    """标量 ALU (0xd00/0xd02/0xd22/...); 字段语义见 notes/xmnpu-asm.md"""
    return word(op, b4, low, reg=reg, b5l=b5l, b6l=b6l, b5h=b5h)


def op_(op: int, b4: int, low: int = 0, reg: Optional[int] = None,
        b5l: int = 0xF, b6l: Optional[int] = None,
        b5h: Optional[int] = None) -> int:
    """任意 op 家族通用构造 (0x702/0x602/0x512/0x700/...)"""
    return word(op, b4, low, reg=reg, b5l=b5l, b6l=b6l, b5h=b5h)


def _branch_word(op: int, imm: int, b6l: int, b5h: int, b5l: int = 0xF) -> int:
    assert -(1 << 19) <= imm < (1 << 19), "branch imm 超出 s20: %r" % (imm,)
    return word(op, 0x02, imm & 0xFFFFF, b6l=b6l, b5h=b5h, b5l=b5l)


def branch_d44_imm(imm: int, b5h: int = 7) -> int:
    """0xd44 b4=02 条件分支 (reg 固定 0xf7=s247; copyKernel@0x78 b5h=7, imm=13).

    基址 = PC (真机确认, kc-isa2 probe7): target = pc_idx + imm.
    copyKernel len==0 时 0x78 imm=13 -> idx28 epilogue -> idx29 EXIT.
    """
    return _branch_word(0xD44, imm, 0xF, b5h)


def branch_d4c_imm(imm: int, b5h: int = 0xA) -> int:
    """0xd4c b4=02 循环条件分支 (reg 固定 0xfa=s250; copyKernel@0xd8 b5h=0xa, imm=-10).

    基址 = PC (真机确认): target = pc_idx + imm.
    """
    return _branch_word(0xD4C, imm, 0xF, b5h)


def branch_d54_imm(imm: int, b5h: int = 0) -> int:
    """0xd54 b4=02 无条件跳转 (basic-block layout/back-edge; reg=0).

    基址 = PC (真机确认, kc-isa2 probe5/probe7): target = pc_idx + imm.
    注意语料中 d54 结尾的 kernel 全都有更早的 d40/01 EXIT, 它不是退出.
    """
    return _branch_word(0xD54, imm, 0x0, b5h)


def control_exit(b4: int = 0x01) -> int:
    return word(0xD40, b4, 0)


# ---------------------------------------------------------------------------
# 汇编器 (标签 / 分支回填 / 对齐)
# ---------------------------------------------------------------------------
class Asm:
    def __init__(self) -> None:
        self.words: List[int] = []
        self.labels: dict[str, int] = {}
        # (index, kind, target_label, base)  base: 'pc' | 'next'
        self._fixups: List[tuple] = []
        self._resolved = False

    # -- 基础 --------------------------------------------------------------
    def emit(self, w: int) -> int:
        self._resolved = False
        self.words.append(w & MASK64)
        return len(self.words) - 1

    def raw(self, w: int) -> int:
        return self.emit(w)

    def words_raw(self, ws: Sequence[int]) -> None:
        for w in ws:
            self.emit(w)

    def label(self, name: str) -> int:
        if name in self.labels:
            raise ValueError("duplicate label %r" % name)
        self.labels[name] = len(self.words)
        return len(self.words)

    def here(self) -> int:
        return len(self.words)

    # -- 常用指令发射 ------------------------------------------------------
    def nop(self) -> int:
        return self.emit(nop())

    def exit(self) -> int:
        return self.emit(exit_())

    def movi_s(self, reg: int, imm: int) -> int:
        return self.emit(movi_s(reg, imm))

    def movi_s_short(self, reg: int, imm: int) -> int:
        return self.emit(movi_s_short(reg, imm))

    def movi_v(self, reg: int, imm: int, b4: int = 0x02) -> int:
        return self.emit(movi_v(reg, imm, b4))

    def vec_unary(self, b4: int, reg: int = 0, src: int = 0, b5l: int = 0xF) -> int:
        return self.emit(vec_unary(b4, reg, src, b5l))

    def vec_binary(self, b4: int, reg: int = 0, src_a: int = 0, src_b: int = 1,
                   mode: int = 1, b5l: int = 0xF) -> int:
        return self.emit(vec_binary(b4, reg, src_a, src_b, mode, b5l))

    def vec_binary_600(self, b4: int, reg: int = 0, src_a: int = 0, src_b: int = 1,
                       mode: int = 1, b5l: int = 0xF) -> int:
        return self.emit(vec_binary_600(b4, reg, src_a, src_b, mode, b5l))

    def vec_unary_f16(self, b4: int, reg: int = 0, src: int = 0, b5l: int = 0xF) -> int:
        return self.emit(vec_unary_f16(b4, reg, src, b5l))

    def vec_binary_s(self, b4: int, reg: int = 0, sreg: int = 0, src_b: int = 1,
                     b5l: int = 0xF, op: int = 0x602) -> int:
        return self.emit(vec_binary_s(b4, reg, sreg, src_b, b5l, op))

    def vec_move_512(self, reg: int = 0, src: int = 0, hi16: int = 0, b5l: int = 0xF) -> int:
        return self.emit(vec_move_512(reg, src, hi16, b5l))

    def vec_move_524(self, reg: int = 0, src: int = 0, hi16: int = 0, b5l: int = 0xF) -> int:
        return self.emit(vec_move_524(reg, src, hi16, b5l))

    def sync(self, b4: int = 0x01, low: int = 0, reg: int = 0, b5l: int = 1) -> int:
        return self.emit(sync(b4, low, reg, b5l))

    def vmem_load(self, reg: int = 0, low: Optional[int] = None, b4: int = 0x30,
                  b5l: int = 0xF, sreg: Optional[int] = None) -> int:
        return self.emit(vmem_load(reg, low, b4, b5l, sreg=sreg))

    def vmem_store(self, reg: int = 0, low: Optional[int] = None, b4: int = 0x30,
                   b5l: int = 0xF, sreg: Optional[int] = None) -> int:
        return self.emit(vmem_store(reg, low, b4, b5l, sreg=sreg))

    def s_alu(self, op: int, b4: int, low: int, reg: Optional[int] = None,
              b5l: int = 0xF, b6l: Optional[int] = None,
              b5h: Optional[int] = None) -> int:
        return self.emit(s_alu(op, b4, low, reg=reg, b5l=b5l, b6l=b6l, b5h=b5h))

    def op_(self, op: int, b4: int, low: int = 0, reg: Optional[int] = None,
            b5l: int = 0xF, b6l: Optional[int] = None,
            b5h: Optional[int] = None) -> int:
        return self.emit(op_(op, b4, low, reg=reg, b5l=b5l, b6l=b6l, b5h=b5h))

    # -- 分支 (标签回填) ----------------------------------------------------
    def _branch(self, op: int, b6l: int, b5h: int, b5l: int,
                target: Union[str, int], base: str = "pc",
                imm: Optional[int] = None) -> int:
        if imm is not None:
            return self.emit(_branch_word(op, imm, b6l, b5h, b5l))
        if isinstance(target, int):
            raise ValueError("branches need label or imm=; got int target %r" % (target,))
        if base not in ("pc", "next"):
            raise ValueError("base must be 'pc' or 'next'")
        idx = self.emit(_branch_word(op, 0, b6l, b5h, b5l))
        self._fixups.append((idx, op, target, base, b6l, b5h, b5l))
        return idx

    def br_d44(self, target: Union[str, int] = "", base: str = "pc",
               b5h: int = 7, imm: Optional[int] = None,
               b5l: int = 0xF) -> int:
        """0xd44 条件分支 (reg=f7). 基址 = PC (真机确认); 默认 base='pc'. 或直接 imm="""
        return self._branch(0xD44, 0xF, b5h, b5l, target, base, imm)

    def br_d4c(self, target: Union[str, int] = "", base: str = "pc",
               b5h: int = 0xA, imm: Optional[int] = None,
               b5l: int = 0xF) -> int:
        """0xd4c 分支 (PC 基址, 真机确认). 默认 base='pc'."""
        return self._branch(0xD4C, 0xF, b5h, b5l, target, base, imm)

    def br_d54(self, target: Union[str, int] = "", base: str = "pc",
               b5h: int = 0, imm: Optional[int] = None,
               b5l: int = 0xF) -> int:
        """0xd54 无条件跳转. 基址 = PC (真机确认); 默认 base='pc'."""
        return self._branch(0xD54, 0x0, b5h, b5l, target, base, imm)

    # -- 解析 / 输出 --------------------------------------------------------
    def resolve(self) -> List[int]:
        for (idx, op, target, base, b6l, b5h, b5l) in self._fixups:
            if target not in self.labels:
                raise KeyError("undefined label %r" % target)
            tgt = self.labels[target]
            base_idx = idx if base == "pc" else idx + 1
            imm = tgt - base_idx
            self.words[idx] = _branch_word(op, imm, b6l, b5h, b5l)
        self._fixups = []
        self._resolved = True
        return list(self.words)

    def words_list(self) -> List[int]:
        return self.resolve()

    def bytes(self, align: int = 128, pad_word: int = NOP_WORD) -> bytes:
        """解析分支后打包为小端字节流, 并用 NOP 填充到 align 的倍数."""
        ws = self.resolve()
        out = bytearray()
        for w in ws:
            out += struct.pack("<Q", w)
        if align and len(out) % align:
            pad = align - (len(out) % align)
            assert pad % 8 == 0
            out += struct.pack("<Q", pad_word) * (pad // 8)
        return bytes(out)

    def __len__(self) -> int:
        return len(self.words)


# ---------------------------------------------------------------------------
# ELF 构建 (配合 tools/xmnpu_elf.py)
# ---------------------------------------------------------------------------
def make_abi(sreg: int, vreg: int, dsmem: int = 0,
             control_raw: int = 0x2620, mode_raw: int = 0x18) -> bytes:
    """12B .k_abi = resource(u32) + control(u32) + mode(u32).

    resource: sreg=bits0-7, vreg=bits8-16, dsmem=bits17-27
    (copyKernel: sreg=16, vreg=2 -> 0x00000210, control=0x2620, mode=0x18)
    """
    resource = (sreg & 0xFF) | ((vreg & 0x1FF) << 8) | ((dsmem & 0x7FF) << 17)
    return struct.pack("<III", resource, control_raw & 0xFFFFFFFF,
                       mode_raw & 0xFFFFFFFF)


def make_info(word2: int = 0x404) -> bytes:
    """12B .k_info (copyKernel: [0, 0, 0x0404])"""
    return struct.pack("<III", 0, 0, word2 & 0xFFFFFFFF)


def make_arg(slots: Sequence[int], dtype: int = 3, mode: int = 0) -> bytes:
    """构造 .k_arg (u16 * N): raw = slot | (dtype<<8) | (mode<<12).

    slot: inline 模式为 32-bit 字槽位; dtype: 0=1B,1=2B,2=4B,3=8B;
    mode: 0=inline, 1=mem.  copyKernel = make_arg([0,2,4], dtype=3).
    """
    out = bytearray()
    for s in slots:
        out += struct.pack("<H", (s & 0xFF) | ((dtype & 0xF) << 8) | ((mode & 0xF) << 12))
    return bytes(out)


def make_arg_raw(raws: Sequence[int]) -> bytes:
    out = bytearray()
    for r in raws:
        out += struct.pack("<H", r & 0xFFFF)
    return bytes(out)


@dataclass
class KernelDef:
    name: str
    text: bytes
    abi: bytes
    info: bytes = field(default_factory=make_info)
    arg: bytes = b""
    dsmem: int = 0


def kernel_def(name: str, asm_or_text: Union[Asm, bytes], sreg: int, vreg: int,
               arg: bytes = b"", dsmem: int = 0, abi: Optional[bytes] = None,
               info: Optional[bytes] = None, control_raw: int = 0x2620,
               mode_raw: int = 0x18, align: int = 128) -> KernelDef:
    """从 Asm (或 bytes) 生成一个 KernelDef; abi 可按 sreg/vreg/dsmem 自动生成."""
    if isinstance(asm_or_text, Asm):
        text = asm_or_text.bytes(align=align)
    else:
        text = asm_or_text
        if align and len(text) % align:
            text = text + struct.pack("<Q", NOP_WORD) * ((align - len(text) % align) // 8)
    if abi is None:
        abi = make_abi(sreg, vreg, dsmem, control_raw=control_raw, mode_raw=mode_raw)
    if info is None:
        info = make_info()
    return KernelDef(name=name, text=text, abi=abi, info=info, arg=arg, dsmem=dsmem)


def build_elf(kernels: Sequence[KernelDef], module_name: str = "kernel.mida",
              comment: bytes = b"Linker: LLD 16.0.6\x00") -> bytes:
    """生成完整 .mida ELF (符号表含 null/FILE/全局 ktext 符号, 128B 对齐)."""
    if not kernels:
        raise ValueError("至少一个 kernel")
    m = xmnpu_elf.MidaElf(module_name=module_name, comment=comment)
    m.syms = [
        xmnpu_elf.Sym("", 0, 0, "undef", 0, 0),
        xmnpu_elf.Sym(module_name, 4, 0, "abs", 0, 0),
    ]
    ks = []
    for kd in kernels:
        if len(kd.text) % 8:
            raise ValueError("%s text 不是 8 字节倍数" % kd.name)
        if len(kd.abi) != 12 or len(kd.info) != 12:
            raise ValueError("%s abi/info 必须 12 字节" % kd.name)
        m.syms.append(xmnpu_elf.Sym(kd.name, 0x12, 0, "ktext:" + kd.name, 0,
                                    len(kd.text)))
        ks.append(xmnpu_elf.Kernel(name=kd.name, text=kd.text, abi=kd.abi,
                                   info=kd.info, arg=kd.arg, dsmem=kd.dsmem))
    m.kernels = ks
    return m.build()


def write_elf(path: str, kernels: Sequence[KernelDef],
              module_name: str = "kernel.mida") -> str:
    data = build_elf(kernels, module_name=module_name)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "wb") as f:
        f.write(data)
    return path


# ---------------------------------------------------------------------------
# 自检: 逐字节复刻 copyKernel
# ---------------------------------------------------------------------------
COPY_KERNEL_WORDS = [
    0x70000F1000000008, 0x70201F0200000FFF, 0x6020013000001100, 0x60200F310000000A,
    0x70201F0200000000, 0x60208F2000001100, 0xD2007F0100000000, 0xD2006F0000000007,
    0xD02FAF1300006004, 0xD200AF01FFFFFFFF, 0xD0006F290000700A, 0xD000602000008006,
    0xD2008F00000000F7, 0xD0006F2000006008, 0xD20F7F0000000006, 0xD44F7F020000000D,
    0xD2006F0100000001, 0x80000F3001000802, 0xD600010100000000, 0x82000F3001000800,
    0xD200BF000000000A, 0xD0204F060000A004, 0xD0200F0600006000, 0xD0202F0600006002,
    0xD200CF0000000007, 0xD200DF0000000007, 0xD02FAF130000C004, 0xD4CFAF02000FFFF6,
    0xD00F7F21000080F7, 0xD400000100000000, 0xD400000000000000, 0xD400000000000000,
]


def copykernel_asm(pre_store: Sequence[int] = (),
                   replace_load: Optional[int] = None,
                   post_sync: Sequence[int] = (),
                   pre_prologue: Sequence[int] = (),
                   stride: Optional[int] = None,
                   elem_bytes: int = 1,
                   load_sreg: int = 2,
                   store_sreg: int = 0,
                   load_slot: Optional[int] = None,
                   store_slot: Optional[int] = None,
                   branch_test: bool = False) -> Asm:
    """从零用 DSL 拼出原版 copyKernel (与 elf07 逐 word 等价).

    pre_prologue: 插在整个 prologue 之前、**循环外只执行一次**的 word 序列
        (默认空; 例: 在内核开头把硬件预载进 sreg 的标量参数转存到 vreg,
        再让 prologue 覆盖 s6/s7 等). 不会影响原版 32-word 等价性.
    pre_store: 在 load 之后 / sync 之前插入的额外 word 序列 (实验钩子, 默认空).
    replace_load: 若非 None 则用该 word 替换原 VMEM load 指令 (实验钩子).
    post_sync: 在 sync 之后 / store 之前插入的额外 word 序列 (实验钩子, 默认空).
    stride: s6 的值 = 参数指针流的**字节**步长 (原版 1); 默认 = elem_bytes.
        u8 时 s6=2/3 即跳采 (只处理下标为 2/3 倍数的字节); f32 连续拷贝须 s6=4,
        f16 连续拷贝须 s6=2 (s6 不对会 StreamSync=14, kc-isa2 probe8/9).
    elem_bytes: 元素字节数 1/2/4 -> VMEM b4=0x30/0x50/0x00, 且 low b3=字节数.
    load_sreg/store_sreg: VMEM low byte0 = 地址 sreg 号 (真机确认: s0=out VA,
        s2=in VA, 由 d02/06 从 0x6000/0x6002 参数流载入; 不是 arg slot).
    load_slot/store_slot: 旧参数名, 作为 load_sreg/store_sreg 的兼容别名.
    branch_test: 若 True, 0x78 的 d44 改为标签回填 (目标 epilogue, 基址 pc),
        并在 sync 后插入 `d54 -> store` 跳过一条 NOP, 用于真机验证标签/PC 基址;
        默认 False 时与原版 copyKernel 32 words 完全一致.
    """
    if load_slot is not None:
        load_sreg = load_slot
    if store_slot is not None:
        store_sreg = store_slot
    if stride is None:
        stride = elem_bytes
    assert elem_bytes in VMEM_BYTES_B4, "elem_bytes 仅支持 1/2/4"
    b4 = VMEM_BYTES_B4[elem_bytes]
    a = Asm()
    for w in pre_prologue:
        a.emit(w)
    # prologue (0x00..0x78) -- 原样保留已验证序列, 语义见 notes/xmnpu-asm.md
    a.op_(0x700, 0x10, 0x8, reg=0)
    a.op_(0x702, 0x02, 0xFFF, reg=1)
    a.op_(0x602, 0x30, 0x1100, reg=0, b5l=1)
    a.op_(0x602, 0x31, 0xA, reg=0)
    a.op_(0x702, 0x02, 0, reg=1)
    a.op_(0x602, 0x20, 0x1100, reg=8)
    a.movi_s(7, 0)
    a.movi_s_short(6, 7)
    a.s_alu(0xD02, 0x13, 0x6004, b6l=0xF, b5h=0xA)
    a.movi_s(10, 0xFFFFFFFF)
    a.s_alu(0xD00, 0x29, 0x700A, reg=6)
    a.s_alu(0xD00, 0x20, 0x8006, reg=6, b5l=0)
    a.movi_s_short(8, 0xF7)
    a.s_alu(0xD00, 0x20, 0x6008, reg=6)
    a.emit(word(0xD20, 0x00, 0x6, b6l=0xF, b5h=7))  # b6l=0xf 变体 (非 reg 编码)
    # 0x78: 早退分支 -> epilogue (PC 基址, 标签回填). 原版 epilogue 在 idx28,
    # imm=28-15=13 与 elf07 逐字一致; 插入额外 word 时目标自动顺移
    # (否则 len==0 会落到错误下标 -> 死循环/超时, 已由 verify_kernels len0 捕获).
    a.br_d44("epilogue", base="pc")
    # loop
    a.label("loop")
    a.movi_s(6, stride)                  # 0x80: 循环步长
    a.label("body")
    if replace_load is None:
        a.vmem_load(0, sreg=load_sreg, b4=b4)   # 0x88: load v0 <- [s2] (in)
    else:
        a.emit(replace_load)
    for w in pre_store:
        a.emit(w)
    a.sync()                             # 0x90
    for w in post_sync:
        a.emit(w)
    if branch_test:
        a.br_d54("store", base="pc")     # 无条件跳到 store, 跳过下面一条 NOP
        a.nop()
        a.label("store")
    a.vmem_store(0, sreg=store_sreg, b4=b4)    # 0x98: store [s0] <- v0
    a.movi_s_short(11, 0xA)
    a.s_alu(0xD02, 0x06, 0xA004, reg=4)
    a.s_alu(0xD02, 0x06, 0x6000, reg=0)
    a.s_alu(0xD02, 0x06, 0x6002, reg=2)
    a.movi_s_short(12, 7)
    a.movi_s_short(13, 7)
    a.s_alu(0xD02, 0x13, 0xC004, b6l=0xF, b5h=0xA)
    a.br_d4c("body", base="pc")          # 0xd8: imm=-10 -> 0x88
    a.label("epilogue")
    a.s_alu(0xD00, 0x21, 0x80F7, b6l=0xF, b5h=7)  # 0xe0 epilogue
    a.label("exit")
    a.exit()
    a.nop()
    a.nop()
    return a


def _selftest() -> None:
    a = copykernel_asm()
    ws = a.resolve()
    assert ws == COPY_KERNEL_WORDS, "copyKernel 复刻不一致:\n" + "\n".join(
        "%02d %016x vs %016x" % (i, x, y)
        for i, (x, y) in enumerate(zip(ws, COPY_KERNEL_WORDS)) if x != y)
    # 标签 / 对齐 / 回填自检
    b = Asm()
    b.label("top")
    b.nop()
    b.br_d4c("top", base="pc")
    t = b.bytes(align=128)
    assert len(t) == 128
    assert struct.unpack_from("<Q", t, 8)[0] == branch_d4c_imm(-1)
    # d44 / d54 标签默认 PC 基址 (真机确认): target = pc_idx + imm
    c = Asm()
    c.label("top")
    c.nop()
    c.br_d44("top")
    c.br_d54("top")
    cw = c.resolve()
    assert cw[1] == branch_d44_imm(-1) and cw[2] == branch_d54_imm(-2)
    # branch_test 变体: d44 -> epilogue, d54 -> store 跳过 NOP
    bt = copykernel_asm(branch_test=True)
    bw = bt.resolve()
    assert bw[15] == branch_d44_imm(bt.labels["epilogue"] - 15)
    assert bw[19] == branch_d54_imm(bt.labels["store"] - 19) == branch_d54_imm(2)
    # 类型化拷贝编码 (kc-isa2 probe8/9 真机验证配方): s6=字节步长, b4 与 low b3 配对
    f32 = copykernel_asm(elem_bytes=4).resolve()
    assert f32[16] == movi_s(6, 4)
    assert f32[17] == word(0x800, 0x00, 0x04000802, reg=0, b5l=0xF)
    assert f32[19] == word(0x820, 0x00, 0x04000800, reg=0, b5l=0xF)
    f16 = copykernel_asm(elem_bytes=2).resolve()
    assert f16[16] == movi_s(6, 2)
    assert f16[17] == word(0x800, 0x50, 0x02000802, reg=0, b5l=0xF)
    assert f16[19] == word(0x820, 0x50, 0x02000800, reg=0, b5l=0xF)
    # 与原始 ELF 对比
    orig = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                        "artifacts/mac-analysis/kernels/elf07_copyKernel.elf")
    if os.path.exists(orig):
        e = xmnpu_elf.MidaElf.load(orig)
        k = [k for k in e.kernels if k.name == "copyKernel"][0]
        assert k.text == a.bytes(align=128), "copyKernel text bytes 与 elf07 不一致"
    print("xmnpu_asm selftest: OK (copyKernel 32 words byte-exact; labels/align OK)")


if __name__ == "__main__":
    _selftest()
