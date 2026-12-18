#!/usr/bin/env python3
"""E4M3FN 量化/解码 512-lane TMA 内核（task-30）。

两个内核共享 DemoAdd 模板（与 dense_cvt 相同 ABI/INFO/ARG）：
  - Fp8QuantF32Kernel  : A = f32[N]  TMA (fmt=3) -> C = u8 E4M3FN[N] (fmt=1)
  - Fp8DequantF16Kernel: A = u8 E4M3FN[N] (fmt=1) -> C = f16 网格值[N] (fmt=2)

量化语义（OCP E4M3FN，RNE + 饱和到 ±448）由纯 f32/int32/位运算实现：
  a = min(|x|, 448.0)
  E = 1 + sum_{j=-5..8} [a >= 2^j]          # 偏置指数 1..15 (1 对应 subnormal 区间)
  inv = 512 * prod_j (1 - 0.5*[a >= 2^j])
  r = rint(a * inv)                         # 0..8
  code = 8*(E-1) + r ; code |= 0x80 if sign(x)   # 注意 a=448: E=15,r=8 -> 0x78
解码逆映射：
  m = b & 0x7f ; sign = b & 0x80
  e = floor(m/8) ; r = m - 8e
  e==0: val = r * 2^-9
  e>=1: val = (8+r) * 2^(e-10)
  符号由 sign 位取负；m==0x7f -> 0x7e00/0xfe00 (f16 NaN)。
"""
import os
import struct
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import xmnpu_asm as A
import xmnpu_kernels_dense as KD

NAME_QUANT = "Fp8QuantF32Kernel"
NAME_DEQUANT = "Fp8DequantF16Kernel"
SYNC_TMA, SYNC7, SYNC3 = KD.SYNC_TMA, KD.SYNC7, KD.SYNC3

# 模板（ABI/INFO/ARG）直接复用 dense_cvt 的同款设置
ABI = KD.ABI
INFO = KD.INFO
ARG = KD.ARG


def _f32(v):
    return struct.unpack("<I", struct.pack("<f", float(v)))[0]


def _mv(dst, imm):
    return A.movi_v(dst, imm & 0xFFFFFFFF)


def _v(b4, dst, sa, sb):
    """602 向量二元/混合运算：low=(srcB<<12)|0x100|srcA。"""
    return A.word(0x602, b4, ((sb & 0xF) << 12) | 0x100 | (sa & 0xF), reg=dst)


def _cvt(op, b4, dst, src):
    """CVT：low=0x100|src，reg=dst。"""
    return A.word(op, b4, 0x100 | (src & 0xF), reg=dst)


def encode_body():
    """f32(x) -> u8 E4M3FN。寄存器持久常量：v13=1.0, v14=-0.5, v15=0x80000000,
    v11=-1, v10=1, v12=i；工作寄存器 v0..v9。"""
    w = []
    # v12 = i (v0 初始化为 lane index)
    w += [_mv(12, 0), _v(0x31, 12, 0, 12)]
    # v0 = 4*i (code=2) 并加载 f32 A
    w += [_mv(1, 2), A.word(0x602, 0x33, 0x1100, reg=0)]
    w += [A.word(0xA00, 0x00, 0x04100000, reg=1, b5l=0), SYNC_TMA]
    # 符号标志 v9 = sign(x) ? 1 : 0
    w += [_mv(15, 0x80000000), _mv(5, 0xFFFFFFFF)]
    w += [_v(0x30, 9, 1, 15), _v(0x1F, 9, 9, 5), _v(0x0E, 9, 9, 5)]
    # a = min(|x|, 448)
    w += [_mv(14, 0x7FFFFFFF), _v(0x30, 2, 1, 14)]
    w += [_mv(5, _f32(448.0)), _v(0x02, 2, 2, 5)]
    # 常量
    w += [_mv(3, 1), _mv(6, _f32(512.0)), _mv(13, _f32(1.0)),
          _mv(14, _f32(-0.5)), _mv(10, 1), _mv(11, 0xFFFFFFFF)]
    # 14 个阈值：j = -5..8
    for j in range(-5, 9):
        t = 2.0 ** j
        w += [_mv(5, _f32(-t)), _v(0x01, 5, 2, 5)]        # d = a - t
        w += [_v(0x30, 4, 5, 15), _v(0x1F, 4, 4, 11), _v(0x14, 4, 4, 10)]  # flag
        w += [_v(0x14, 3, 3, 4)]                          # E += flag
        w += [_cvt(0x758, 0x0B, 7, 4)]                    # flag -> f32
        w += [_v(0x00, 7, 7, 14), _v(0x01, 7, 13, 7)]     # 1 - 0.5*flag
        w += [_v(0x00, 6, 6, 7)]                          # inv *= factor
    # r = rint(a * inv)
    w += [_v(0x00, 7, 2, 6), _cvt(0x756, 0x0C, 8, 7)]
    # code = 8*(E-1) + r
    w += [_mv(5, 8), _v(0x0E, 3, 3, 5)]
    w += [_v(0x14, 3, 3, 8), _mv(5, 0xFFFFFFF8), _v(0x14, 3, 3, 5)]
    # code |= sign*128
    w += [_mv(5, 128), _v(0x0E, 9, 9, 5), _v(0x14, 3, 3, 9)]
    # 输出偏移 v0 = i + 0x4000
    w += [_mv(0, 0), _v(0x31, 0, 0, 12), _mv(5, 0x4000), _v(0x14, 0, 0, 5)]
    w += [A.sync(), A.word(0xA20, 0x30, 0x01100000, reg=3, b5l=0), SYNC7, SYNC3]
    return w


def decode_body():
    """u8 E4M3FN -> f16 网格值。持久：v13=signbit(0/128), v14=-1, v15=0x80000000,
    v11=1, v3=1.0(f32 循环内), v12=i。"""
    w = []
    w += [_mv(12, 0), _v(0x31, 12, 0, 12)]
    # 加载 u8（code=0，offset=i）
    w += [A.word(0xA00, 0x30, 0x01100000, reg=1, b5l=0), SYNC_TMA]
    w += [_mv(6, 0xFF), _v(0x30, 1, 1, 6)]          # b
    w += [_mv(6, 0x80), _v(0x30, 13, 1, 6)]          # signbit
    w += [_mv(6, 0x7F), _v(0x30, 1, 1, 6)]           # m
    # e = rint(m*0.125 - 0.5 + 2^-19)  (floor(m/8))
    w += [_cvt(0x758, 0x0B, 3, 1)]                   # m_f
    w += [_mv(6, _f32(0.125)), _v(0x00, 4, 3, 6)]
    w += [_mv(6, _f32(-0.5 + 2.0 ** -19)), _v(0x01, 4, 4, 6)]
    w += [_cvt(0x756, 0x0C, 5, 4)]                   # e
    # r = m - 8e -> f32
    w += [_mv(6, 8), _v(0x0E, 4, 5, 6), _v(0x1A, 4, 1, 4), _cvt(0x758, 0x0B, 7, 4)]
    # 2^e 通过 15 次比较累乘
    w += [_mv(8, _f32(1.0)), _mv(11, 1), _mv(14, 0xFFFFFFFF), _mv(15, 0x80000000),
          _mv(3, _f32(1.0))]
    for j in range(1, 16):
        w += [_mv(6, (-j) & 0xFFFFFFFF), _v(0x14, 9, 5, 6)]     # d = e - j
        w += [_v(0x30, 9, 9, 15), _v(0x1F, 9, 9, 14), _v(0x14, 9, 9, 11)]  # flag
        w += [_cvt(0x758, 0x0B, 9, 9), _v(0x01, 9, 9, 3), _v(0x00, 8, 8, 9)]
    # scale = 2^e * 2^-10
    w += [_mv(6, _f32(2.0 ** -10)), _v(0x00, 8, 8, 6)]
    # norm = (8 + r) * scale ; sub = r * 2^-9
    w += [_mv(6, _f32(8.0)), _v(0x01, 9, 7, 6), _v(0x00, 9, 9, 8)]
    w += [_mv(6, _f32(2.0 ** -9)), _v(0x00, 10, 7, 6)]
    # flag_norm = (e >= 1)
    w += [_mv(6, 0xFFFFFFFF), _v(0x14, 4, 5, 6), _v(0x30, 4, 4, 15),
          _v(0x1F, 4, 4, 14), _v(0x14, 4, 4, 11), _cvt(0x758, 0x0B, 4, 4)]
    # diff = norm - sub（整数 +0x80000000 翻转符号位）
    w += [_v(0x14, 6, 10, 15), _v(0x01, 6, 9, 6)]
    w += [_v(0x00, 6, 6, 4), _v(0x01, 10, 10, 6)]    # value = sub + flag*diff
    # sign: f = min(signbit,1); mult = 1 - 2f; value *= mult
    w += [_v(0x1D, 4, 13, 11), _cvt(0x758, 0x0B, 4, 4)]
    w += [_mv(6, _f32(-2.0)), _v(0x00, 4, 4, 6)]
    w += [_mv(6, _f32(1.0)), _v(0x01, 4, 4, 6), _v(0x00, 10, 10, 4)]
    # NaN 处理：flag_nan = (m >= 127)
    w += [_mv(6, (-127) & 0xFFFFFFFF), _v(0x14, 4, 1, 6),
          _v(0x30, 4, 4, 15), _v(0x1F, 4, 4, 14), _v(0x14, 4, 4, 11)]
    w += [_cvt(0x744, 0x0C, 10, 10)]                 # 正常路径 f16 bits
    w += [_mv(6, 256), _v(0x0E, 13, 13, 6)]          # signbit -> 0/0x8000
    w += [_mv(6, 0x7E00), _v(0x14, 13, 13, 6)]       # nan bits
    w += [_v(0x0E, 4, 4, 14)]                        # mask = -flag_nan (0/-1)
    w += [_v(0x1A, 6, 14, 4)]                        # ~mask = -1 - mask
    w += [_v(0x30, 10, 10, 6), _v(0x30, 4, 13, 4), _v(0x31, 10, 10, 4)]
    # 输出偏移 v0 = 2*i + 0x4000
    w += [_v(0x14, 0, 0, 0), _mv(6, 0x4000), _v(0x14, 0, 0, 6)]
    w += [A.sync(), A.word(0xA20, 0x50, 0x02100000, reg=10, b5l=0), SYNC7, SYNC3]
    return w


BODIES = {NAME_QUANT: encode_body(), NAME_DEQUANT: decode_body()}


def kernel_words(name):
    return KD.DEMO_ADD_STOCK_WORDS[:KD.BODY_START] + BODIES[name] + KD.DEMO_ADD_STOCK_WORDS[KD.BODY_END:]


def build_elf_bytes():
    """两个内核打包进一个 ELF。"""
    defs = []
    for name in (NAME_QUANT, NAME_DEQUANT):
        ws = kernel_words(name)
        while len(ws) % 16:
            ws.append(A.NOP_WORD)
        text = b"".join(struct.pack("<Q", w) for w in ws)
        defs.append(A.KernelDef(name=name, text=text, abi=ABI, info=INFO, arg=ARG))
    return A.build_elf(defs, module_name="fp8_quant_kernel.mida")


def write_elf(path=None):
    if path is None:
        path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                            "artifacts", "xmnpu", "fp8", "fp8_quant.elf")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    data = build_elf_bytes()
    with open(path, "wb") as f:
        f.write(data)
    return path, data


if __name__ == "__main__":
    p, d = write_elf()
    import hashlib
    print("wrote", p, len(d), hashlib.md5(d).hexdigest())
    for n in (NAME_QUANT, NAME_DEQUANT):
        b = BODIES[n]
        print(n, "body_words", len(b), "kernel_words", len(kernel_words(n)))
