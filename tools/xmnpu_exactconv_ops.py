#!/usr/bin/env python3
"""xmnpu 精确相位卷积内核生成器 + 指令级仿真 (kc-fsr402-exactconv, 2026-12-18).

纯离线模块：不依赖设备；用已验证的 DemoAddKernel 模板（112 word）替换 body
(word 55..67) 生成 "512-lane tile 1x1 相位卷积 f32 精确累加" 内核，并附带
按已验证指令语义实现的指令级仿真器，用于与 f32sum 参考逐位对拍。

数学对象（单相位 1x1 conv，2x2 stride2 的相位分解）：
  输入相位平面 [4][n_pix, C]（4 个相位按 p=ky*2+kx 排列，线性像素×通道）
  每相位权重 [C, OC] + 可选 bias [OC] (f16)
  一个 block 计算 512 个输出元素：lane l = r*OC + o
      r = l // OC （像素，R = 512 // OC 个/块）
      o = l % OC
  对每个输出 (r,o)，单一 f32 累加器按相位顺序 (phase_base+k) 累加：
      每相位内按通道成对: pair = fl32(x[c]*w[c]) + fl32(x[c+1]*w[c+1])
                          acc  = fl32(acc + pair)
  该顺序与 fsr4_ref.run_p0 (conv2d_fp32_sequential) 的 ky/kx -> 成对 c 顺序
  逐位一致（f16 乘积/和不可重排）；对 s8/u8 权重，整数积与和在 f32 中精确
  (< 2^24)，与 int32 全相位累加逐位一致（顺序无关）。
  epilogue（仅 phases==4 且 phase_base==0）严格按参考顺序:
      s8/u8 权重: acc = fl32(acc * f32(w_scale))   # 真反量化在累加之后
      post_scale: acc = fl32(acc * f32(post_scale)) # 如 in_scale, 分开第二次乘
      bias:       acc = fl32(acc + f32(f16(bias)))
  部分相位内核 (phases<4 或 phase_base>0) 输出原始累加值, 不乘 w_scale/bias/
  post_scale；host 在部分和相加后应用 w_scale (p6: ((p01+p23)*ws)*isc + b)。
  输出 out_kind="f32"（原样 f32）或 "f16"（744/0c RNE）。

TMA 窗口（每 arg 8KB，与已验证的模板/4D 探针一致）：
  向量化描述符字段（offset = pitch*(i1 + d1*(i2 + d2*i3))，blockIdx→dim1 起始+1）：
    A (arg0, gid0)：P1={R*C, n_blocks, 1}
                     P2={R*C, n_blocks, 4, 1}
                     P3={R*C, 1, 4, 1}
       窗口布局（基址 0x0000）：[phase][R*C 元素]；偏移 = in_elem*(p*R*C + r*C + c)
    B (arg1, gid1)：每 block 行 = P 个权重矩阵（每个 [C,OC] 行主序，元素宽 w_elem）
                      + 若 bias 则追加 f16 bias[OC]（共 2*OC 字节）
       行字节 = w_elem*P*C*OC + (2*OC if bias else 0)，行元素 = 行字节 // w_elem
       weight_mode="replicated": P1={row_elems, n_blocks, 1}, 全局 buffer 重复 n_blocks 份
       weight_mode="broadcast" : P1={0, n_blocks, 1}（pitch=0 广播；**未真机验证**）
       P2={row_elems, n_blocks, 1, 1}, P3={row_elems, 1, 1, 1}
       窗口偏移 = 0x2000 + w_elem*(p*C*OC + c*OC + o)
       bias 偏移 = 0x2000 + w_elem*P*C*OC + 2*o（a00 b4=0x50 f16 load）
    C (arg2, gid2)：P1={R*OC, n_blocks, 1}, P2={R*OC, n_blocks, 1, 1},
                     P3={R*OC, 1, 1, 1}
       窗口偏移（store）= 0x4000 + out_elem*l

指令编码（全部沿用 notes/xmnpu-dense-cvt.md / xmnpu-isa-vmem-alu.md §10 已验证语义）：
  702/02 movi_v；602/33 ramp(code in v1)；602/14 int add；602/1a int sub(a-b)；
  602/00 f32 mul；602/01 f32 add；602/0e int mul；602/1d/1f s32 min/max；602/31 OR；
  758/02 f16→f32, 758/09 s8→f32, 758/08 u8→f32, 758/0b s32→f32, 744/0c f32→f16,
  756/0c f32→s32(RNE)；a00/a20 的 T=low[15:12] 选择存 DSMEM 字节地址的 vreg；
  SYNC_TMA=d60/01 b5l=4, SYNC7=d60/01 b5l=7, SYNC3=d60/02 b5l=3。

寄存器分配（vreg=16）：
  v0 输出偏移(out_elem*l+0x4000)   v1 常量临时     v2..v5 相位累加器 acc0..3
  v6 x0 数据/转 f32                v7 w0 数据/转 f32
  v8 pair 乘积/和                  v9 x 偏移向量    v10 w 偏移向量
  v11 o = l%OC（保留）             v12 未用
  v13 x1 数据/转 f32               v14 w1 数据/转 f32   v15 pair 第二乘积/临时
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import struct
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

import xmnpu_asm as A
import xmnpu_kernels_dense as KD

TILE = 512
TEMPLATE_WORDS = KD.DEMO_ADD_STOCK_WORDS
BODY_START = KD.BODY_START
BODY_END = KD.BODY_END

SYNC_TMA = KD.SYNC_TMA
SYNC7 = KD.SYNC7
SYNC3 = KD.SYNC3

ABI = KD.ABI
INFO = KD.INFO
ARG = KD.ARG

ELEM = {"f16": 2, "s8": 1, "i8": 1, "u8": 1, "f32": 4}
FMT = {"f16": 2, "s8": 1, "i8": 1, "u8": 1, "f32": 3}
KIND_NORM = {"i8": "s8"}


def _f32_bits(v: float) -> int:
    return struct.unpack("<I", struct.pack("<f", np.float32(v)))[0]


def _f32_of_bits(u: int) -> float:
    return struct.unpack("<f", struct.pack("<I", u & 0xFFFFFFFF))[0]


@dataclass(frozen=True)
class ExactConvSpec:
    in_kind: str = "f16"       # f16 | s8 | u8
    w_kind: str = "f16"        # f16 | s8 | u8 | f32
    out_kind: str = "f32"      # f32 | f16
    C: int = 16
    OC: int = 16
    phases: int = 4            # 1 | 2 | 4
    phase_base: int = 0        # 第一个包含的相位 (0..3)
    bias: bool = False         # phases==4, phase_base==0 才允许
    post_scale: Optional[float] = None   # f32 常量乘 (仅完整 4 相位)
    w_scale: Optional[float] = None      # w_kind in s8/u8: f32 常量乘 (反量化)
    weight_mode: str = "replicated"      # replicated | broadcast

    def norm(self) -> "ExactConvSpec":
        ik = KIND_NORM.get(self.in_kind, self.in_kind)
        wk = KIND_NORM.get(self.w_kind, self.w_kind)
        s = replace(self, in_kind=ik, w_kind=wk)
        validate_spec(s)
        return s


def validate_spec(s: ExactConvSpec) -> None:
    if s.in_kind not in ("f16", "s8", "u8"):
        raise ValueError("in_kind must be f16/s8/u8, got %r" % (s.in_kind,))
    if s.w_kind not in ("f16", "s8", "u8", "f32"):
        raise ValueError("w_kind must be f16/s8/u8/f32, got %r" % (s.w_kind,))
    if s.out_kind not in ("f32", "f16"):
        raise ValueError("out_kind must be f32/f16, got %r" % (s.out_kind,))
    if s.OC not in (8, 16, 32, 64, 128, 256, 512) or TILE % s.OC:
        raise ValueError("OC must divide 512 (8..512), got %d" % s.OC)
    if s.C < 1 or s.C > 1024:
        raise ValueError("bad C %d" % s.C)
    if s.phases not in (1, 2, 4):
        raise ValueError("phases must be 1/2/4")
    if s.phase_base < 0 or s.phase_base + s.phases > 4:
        raise ValueError("phase_base/phases out of range: base=%d phases=%d" % (s.phase_base, s.phases))
    if s.weight_mode not in ("replicated", "broadcast"):
        raise ValueError("weight_mode must be replicated/broadcast")
    if (s.bias or s.post_scale is not None) and not (s.phases == 4 and s.phase_base == 0):
        raise ValueError("bias/post_scale only allowed for full 4-phase kernel (phase_base=0)")
    if s.w_kind in ("s8", "u8"):
        if s.w_scale is None:
            raise ValueError("w_kind=%s requires w_scale (f32 dequant constant)" % s.w_kind)
    else:
        if s.w_scale is not None and np.float32(s.w_scale) != np.float32(1.0):
            raise ValueError("w_scale only valid for w_kind in s8/u8")
    R = TILE // s.OC
    in_elem, w_elem, out_elem = ELEM[s.in_kind], ELEM[s.w_kind], ELEM[s.out_kind]
    # TMA 窗口上限 (每 arg 8KB); phases==1 且 phase_base==0 使用单相位 A 描述符
    n_a_planes = 1 if (s.phases == 1 and s.phase_base == 0) else 4
    if n_a_planes * R * s.C * in_elem > 8192:
        raise ValueError("A window %d bytes > 8192" % (n_a_planes * R * s.C * in_elem))
    row_bytes = w_elem * s.phases * s.C * s.OC + (2 * s.OC if s.bias else 0)
    if row_bytes > 8192:
        raise ValueError("B row %d bytes > 8192" % row_bytes)
    if row_bytes % w_elem:
        raise ValueError("B row bytes %d not divisible by w_elem %d" % (row_bytes, w_elem))
    if TILE * out_elem > 8192:
        raise ValueError("C window %d bytes > 8192" % (TILE * out_elem))


def kernel_name(spec: ExactConvSpec) -> str:
    s = spec.norm()
    parts = ["ExactConv", s.in_kind, "w" + s.w_kind, "p%d" % s.phases]
    if s.phase_base:
        parts.append("b%d" % s.phase_base)
    parts += ["c%d" % s.C, "o%d" % s.OC, s.out_kind]
    if s.bias:
        parts.append("bias")
    if s.post_scale is not None:
        parts.append("scale")
    if s.weight_mode == "broadcast":
        parts.append("bc")
    return "_".join(parts) + "Kernel"


# ---------------------------------------------------------------------------
# 指令构造
# ---------------------------------------------------------------------------
def _v(op: int, b4: int, reg: int, sa: int, sb: int) -> int:
    """602/702 类向量二元指令: low=(srcB<<12)|(mode=1<<8)|srcA."""
    low = ((sb & 0xF) << 12) | 0x100 | (sa & 0xF)
    return A.word(op, b4, low, reg=reg)


def _vadv(reg: int, delta: int) -> List[int]:
    """向量加常量 (int32): v[reg] += delta (v1 临时)."""
    return [A.movi_v(1, delta), _v(0x602, 0x14, reg, reg, 1)]


def _ramp(dst: int, code: int) -> List[int]:
    """v[dst] = lane_indices << code (code 由 v1 提供，602/33)."""
    return [A.movi_v(1, code), A.word(0x602, 0x33, 0x1100, reg=dst)]


def _cvt(kind: str, reg: int) -> List[int]:
    """把 v[reg] 转为 f32 (in-place); f32 无需转换."""
    if kind == "f16":
        return [A.word(0x758, 0x02, 0x100 | reg, reg=reg)]
    if kind == "s8":
        return [A.word(0x758, 0x09, 0x100 | reg, reg=reg)]
    if kind == "u8":
        return [A.word(0x758, 0x08, 0x100 | reg, reg=reg)]
    if kind == "f32":
        return []
    raise AssertionError(kind)


def _load(kind: str, off_reg: int, dst: int) -> int:
    T = off_reg & 0xF
    if kind == "f16":
        return A.word(0xA00, 0x50, 0x02100000 | (T << 12), reg=dst, b5l=0)
    if kind in ("s8", "u8"):
        return A.word(0xA00, 0x30, 0x01100000 | (T << 12), reg=dst, b5l=0)
    if kind == "f32":
        return A.word(0xA00, 0x00, 0x04100000 | (T << 12), reg=dst, b5l=0)
    raise AssertionError(kind)


def _w_to_f32(spec: ExactConvSpec, reg: int) -> List[int]:
    """整数权重 (s8/u8) 仅转为 f32 原始整数值 (不乘 w_scale).

    真 exact (fsr4_ref) 语义: i8*i8 整数积与和在 f32 中精确 (< 2^24),
    先按整数累加得到 acc, epilogue 再按 `(acc * ws) * isc + bias` 做两次
    分开的 f32 乘法. 若在乘前把每个权重乘 w_scale 会引入额外舍入 (旧的
    f32sum 近似), 与真 exact 有 1-LSB 差异.
    """
    return _cvt(spec.w_kind, reg)


def body_words(spec: ExactConvSpec) -> List[int]:
    s = spec.norm()
    R = TILE // s.OC
    in_elem = ELEM[s.in_kind]
    w_elem = ELEM[s.w_kind]
    out_elem = ELEM[s.out_kind]
    ws: List[int] = []

    # --- 启动: l ramp -> r=floor(l/OC), o=l-r*OC, 偏移向量 v9/v10/v0 ---
    ws += _ramp(13, 0)                                        # v13 = l
    ws += [A.word(0x758, 0x0B, 0x100 | 13, reg=14)]           # v14 = f32(l)
    ws += [A.movi_v(1, _f32_bits(1.0 / s.OC)),
           _v(0x602, 0x00, 14, 14, 1)]                        # v14 = l/OC
    ws += [A.movi_v(1, _f32_bits(-0.5 + 0.25 / s.OC)),
           _v(0x602, 0x01, 14, 14, 1)]                        # v14 += -0.5+eps
    ws += [A.word(0x756, 0x0C, 0x100 | 14, reg=14)]           # v14 = s32(RNE) = r
    ws += [A.movi_v(1, s.OC), _v(0x602, 0x0E, 15, 14, 1)]     # v15 = r*OC
    ws += [_v(0x602, 0x1A, 11, 13, 15)]                       # v11 = l - r*OC = o
    # v9 = x base offset = in_elem*(phase_base*R*C + r*C)
    ws += [A.movi_v(1, s.C * in_elem), _v(0x602, 0x0E, 9, 14, 1)]
    if s.phase_base:
        ws += _vadv(9, in_elem * s.phase_base * R * s.C)
    # v10 = w base offset = 0x2000 + w_elem*o
    ws += [A.movi_v(1, w_elem), _v(0x602, 0x0E, 10, 11, 1)]
    ws += _vadv(10, 0x2000)
    # v0 = out store offset = out_elem*l + 0x4000
    out_code = 2 if out_elem == 4 else 1
    ws += _ramp(0, out_code)
    ws += _vadv(0, 0x4000)
    # 单一累加器 v2: 按相位顺序 (phase_base+k), 每相位内按通道成对累加.
    # 这与 fsr4_ref.run_p0 (conv2d_fp32_sequential) 的 ky/kx -> 成对 c 顺序
    # 完全一致 (f16 乘积/和不可重排); 对 i8 整数积, 和精确可交换.
    ws.append(A.movi_v(2, 0))

    adv_x_c = in_elem
    adv_w_c = w_elem * s.OC
    for k in range(s.phases):
        c = 0
        while c < s.C:
            # 通道 c: load x, load w (每次 2 个 load 后 1 个 SYNC_TMA，与已真机
            # 验证的 DemoAdd 模式一致)，随后转 f32 并乘
            ws.append(_load(s.in_kind, 9, 6))
            ws.append(_load(s.w_kind, 10, 7))
            ws += _vadv(9, adv_x_c)
            ws += _vadv(10, adv_w_c)
            ws.append(SYNC_TMA)
            ws += _cvt(s.in_kind, 6)
            ws += _w_to_f32(s, 7)
            if c + 1 < s.C:
                ws.append(_v(0x602, 0x00, 8, 6, 7))        # v8 = x0*w0 (pair)
                ws.append(_load(s.in_kind, 9, 13))
                ws.append(_load(s.w_kind, 10, 14))
                ws += _vadv(9, adv_x_c)
                ws += _vadv(10, adv_w_c)
                ws.append(SYNC_TMA)
                ws += _cvt(s.in_kind, 13)
                ws += _w_to_f32(s, 14)
                ws.append(_v(0x602, 0x00, 15, 13, 14))     # v15 = x1*w1
                ws.append(_v(0x602, 0x01, 8, 8, 15))       # v8 = pair
                ws.append(_v(0x602, 0x01, 2, 2, 8))        # acc += pair
                c += 2
            else:
                ws.append(_v(0x602, 0x00, 8, 6, 7))
                ws.append(_v(0x602, 0x01, 2, 2, 8))
                c += 1
        if k + 1 < s.phases:
            # 相位平面间距: 下一相位首通道地址 = 当前 + in_elem*(R*C - C)
            ws += _vadv(9, (R * s.C - s.C) * in_elem)

    # --- epilogue (仅完整 4 相位且 phase_base=0 时允许 post_scale/bias) ---
    # 严格顺序: (acc * w_scale) -> (* post_scale) -> (+ f16 bias, 转 f32)
    # 与 fsr4_ref.run_fusedconv 的 (acc*ws)*isc + b 逐位一致.
    if s.phases == 4 and s.phase_base == 0:
        if s.w_kind in ("s8", "u8") and s.w_scale is not None:
            ws += [A.movi_v(1, _f32_bits(s.w_scale)),
                   _v(0x602, 0x00, 2, 2, 1)]
        if s.post_scale is not None:
            ws += [A.movi_v(1, _f32_bits(s.post_scale)),
                   _v(0x602, 0x00, 2, 2, 1)]
        if s.bias:
            ws += [A.movi_v(1, 2), _v(0x602, 0x0E, 9, 11, 1)]           # v9 = 2*o
            ws += _vadv(9, 0x2000 + w_elem * s.phases * s.C * s.OC)     # bias base
            ws.append(_load("f16", 9, 15))
            ws.append(SYNC_TMA)
            ws += _cvt("f16", 15)
            ws.append(_v(0x602, 0x01, 2, 2, 15))                        # v2 += bias
    # 部分相位内核 (phases<4 或 phase_base>0): 输出原始累加值; w_scale 由 host
    # 在部分和相加之后应用 (p6: ((p01+p23)*ws)*isc + bias), 与 int32 全相位和一致.
    if s.out_kind == "f16":
        ws.append(A.word(0x744, 0x0C, 0x100 | 2, reg=2))
    ws.append(A.sync())
    if s.out_kind == "f32":
        ws.append(A.word(0xA20, 0x00, 0x04100000, reg=2, b5l=0))
    else:
        ws.append(A.word(0xA20, 0x50, 0x02100000, reg=2, b5l=0))
    ws.append(SYNC7)
    ws.append(SYNC3)
    return ws


def kernel_words(spec: ExactConvSpec) -> List[int]:
    body = body_words(spec)
    ws = list(TEMPLATE_WORDS[:BODY_START]) + body + list(TEMPLATE_WORDS[BODY_END:])
    while len(ws) % 16:
        ws.append(A.nop())
    return ws


def kernel_text(spec: ExactConvSpec) -> bytes:
    return b"".join(struct.pack("<Q", w) for w in kernel_words(spec))


# ---------------------------------------------------------------------------
# 几何 / TMA 描述符 / buffer 打包
# ---------------------------------------------------------------------------
def geometry(spec: ExactConvSpec, n_pix: int) -> Dict:
    s = spec.norm()
    R = TILE // s.OC
    if n_pix % R:
        raise ValueError("n_pix=%d not divisible by R=%d (OC=%d)" % (n_pix, R, s.OC))
    n_blocks = n_pix // R
    in_elem, w_elem, out_elem = ELEM[s.in_kind], ELEM[s.w_kind], ELEM[s.out_kind]
    row_bytes = w_elem * s.phases * s.C * s.OC + (2 * s.OC if s.bias else 0)
    row_elems = row_bytes // w_elem
    bc = s.weight_mode == "broadcast"
    pitch_b = 0 if bc else row_elems
    if s.phases == 1 and s.phase_base == 0:
        # 单相位内核 (如 exact CT2D): A 只有一个相位平面, 窗口更小, 不读越界.
        a = dict(fmt=FMT[s.in_kind], gid=0, p1=(R * s.C, n_blocks, 1),
                 p2=(R * s.C, n_blocks, 1, 1), p3=(R * s.C, 1, 1, 1),
                 buf_bytes=n_pix * s.C * in_elem)
    else:
        a = dict(fmt=FMT[s.in_kind], gid=0, p1=(R * s.C, n_blocks, 1),
                 p2=(R * s.C, n_blocks, 4, 1), p3=(R * s.C, 1, 4, 1),
                 buf_bytes=4 * n_pix * s.C * in_elem)
    b = dict(fmt=FMT[s.w_kind], gid=1, p1=(pitch_b, n_blocks, 1),
             p2=(row_elems, n_blocks, 1, 1), p3=(row_elems, 1, 1, 1),
             buf_bytes=row_bytes * (1 if bc else n_blocks))
    c = dict(fmt=FMT[s.out_kind], gid=2, p1=(R * s.OC, n_blocks, 1),
             p2=(R * s.OC, n_blocks, 1, 1), p3=(R * s.OC, 1, 1, 1),
             buf_bytes=n_blocks * R * s.OC * out_elem)
    return dict(R=R, n_blocks=n_blocks, n_pix=n_pix, row_bytes=row_bytes,
                row_elems=row_elems, in_elem=in_elem, w_elem=w_elem,
                out_elem=out_elem, A=a, B=b, C=c, max_blocks=n_blocks)


def _tri(v: Sequence[int]) -> str:
    return ",".join(str(int(x)) for x in v)


def tma_arg_strings(spec: ExactConvSpec, n_pix: int) -> List[str]:
    """返回 3 个 runner --arg tma 字符串 (A/B/C)."""
    g = geometry(spec, n_pix)
    out = []
    for name, key in (("A", "A"), ("B", "B"), ("C", "C")):
        d = g[key]
        out.append("tma:%s:%d:%d:%s:%s:%s" % (
            name, d["fmt"], d["gid"], _tri(d["p1"]), _tri(d["p2"]), _tri(d["p3"])))
    return out


def buf_bytes(spec: ExactConvSpec, n_pix: int) -> Dict[str, int]:
    g = geometry(spec, n_pix)
    return {"A": g["A"]["buf_bytes"], "B": g["B"]["buf_bytes"], "C": g["C"]["buf_bytes"]}


def _np_dtype(kind: str):
    return {"f16": np.float16, "s8": np.int8, "u8": np.uint8, "f32": np.float32}[kind]


def pack_a(spec: ExactConvSpec, x_planes: np.ndarray) -> bytes:
    """x_planes: (4, n_pix, C) 数值数组 (f16/float 或 int8/uint8); 返回 A buffer bytes.

    单相位内核 (phases==1, phase_base==0) 的 A 描述符是单平面: 接受 (4,n_pix,C)
    (取相位 0) 或 (1,n_pix,C), 只打包该平面.
    """
    s = spec.norm()
    arr = np.asarray(x_planes)
    single = (s.phases == 1 and s.phase_base == 0)
    if single:
        if arr.ndim != 3 or arr.shape[2] != s.C or arr.shape[0] not in (1, 4):
            raise ValueError("single-phase x_planes shape must be (1|4,n_pix,%d), got %r" % (s.C, arr.shape))
        arr = arr[0]
    else:
        if arr.ndim != 3 or arr.shape[0] != 4 or arr.shape[2] != s.C:
            raise ValueError("x_planes shape must be (4,n_pix,%d), got %r" % (s.C, arr.shape))
    arr = arr.astype(_np_dtype(s.in_kind), copy=False)
    return np.ascontiguousarray(arr).tobytes()


def pack_b(spec: ExactConvSpec, w_phases: Sequence[np.ndarray],
           bias: Optional[np.ndarray], n_blocks: int) -> bytes:
    """w_phases: P 个 (C,OC) 数组 (dtype 符合 w_kind); bias: (OC,) f16/float 或 None.

    返回 B buffer bytes（replicated: n_blocks 份；broadcast: 1 份）。
    """
    s = spec.norm()
    if len(w_phases) != s.phases:
        raise ValueError("need %d weight matrices, got %d" % (s.phases, len(w_phases)))
    wdtype = _np_dtype(s.w_kind)
    rows = []
    for k, wm in enumerate(w_phases):
        wm = np.asarray(wm)
        if wm.shape != (s.C, s.OC):
            raise ValueError("weight[%d] shape must be (%d,%d), got %r" %
                             (k, s.C, s.OC, wm.shape))
        rows.append(np.ascontiguousarray(wm.astype(wdtype, copy=False)).tobytes())
    if s.bias:
        if bias is None:
            raise ValueError("spec has bias=True but bias is None")
        b = np.asarray(bias).astype(np.float16, copy=False)
        if b.shape != (s.OC,):
            raise ValueError("bias shape must be (%d,), got %r" % (s.OC, b.shape))
        rows.append(np.ascontiguousarray(b).tobytes())
    row = b"".join(rows)
    g = geometry(s, n_blocks * (TILE // s.OC))
    if len(row) != g["row_bytes"]:
        raise AssertionError("B row len %d != %d" % (len(row), g["row_bytes"]))
    return row * (1 if s.weight_mode == "broadcast" else n_blocks)


def unpack_b(spec: ExactConvSpec, raw: bytes, n_blocks: Optional[int] = None):
    """pack_b 的逆: B buffer bytes -> (w_phases, bias or None).

    只解析第一份 row (replicated 模式下各 block 行相同; broadcast 仅 1 份).
    """
    s = spec.norm()
    g = geometry(s, (n_blocks if n_blocks else 1) * (TILE // s.OC))
    row_bytes = g["row_bytes"]
    if len(raw) < row_bytes:
        raise ValueError("B buffer too short: %d < %d" % (len(raw), row_bytes))
    row = bytes(raw[:row_bytes])
    wdtype = _np_dtype(s.w_kind)
    off = 0
    w_phases = []
    for _ in range(s.phases):
        n = s.C * s.OC * ELEM[s.w_kind]
        w_phases.append(np.frombuffer(row[off:off + n], dtype=wdtype).reshape(s.C, s.OC).copy())
        off += n
    bias = None
    if s.bias:
        bias = np.frombuffer(row[off:off + 2 * s.OC], dtype="<f2").astype(np.float16).copy()
        off += 2 * s.OC
    return w_phases, bias


# ---------------------------------------------------------------------------
# 参考实现 (真 exact 语义, numpy f32 逐次舍入)
# ---------------------------------------------------------------------------
def reference_exact(spec: ExactConvSpec, x_planes: np.ndarray,
                    w_phases: Sequence[np.ndarray],
                    bias: Optional[np.ndarray] = None) -> np.ndarray:
    """纯 numpy 参考 (与内核一致, 真 exact 语义); 返回 (n_pix, OC), dtype=out_kind.

    语义 (2026-12-18 修正为 fsr4_ref 真 exact):
      - 输入: f16→f32; s8/u8 原始整数值→f32 (整数在 f32 内精确)
      - 权重: f16→f32; s8/u8 原始整数→f32 (不预乘 w_scale!); f32 原样
      - 累加: 单一 f32 累加器, 相位顺序 (phase_base..+phases), 每相位通道成对
          prod = x[c0]*w[c0] (+ x[c0+1]*w[c0+1]); acc = acc + prod
        与 fsr4_ref.run_p0 的 y/x 相位顺序+成对通道顺序逐位一致; i8 整数积和
        ≤ ~2.1e6 < 2^24, f32 累加与 int32 累加逐位一致 (顺序无关).
      - epilogue (仅 phases==4 且 phase_base==0):
          s8/u8: acc = (acc * f32(w_scale))
          post_scale: acc = (acc * f32(post_scale))
          bias: acc = (acc + f32(f16(bias)))
        严格两次分开的乘法 (匹配 run_fusedconv: (acc*ws)*isc + b).
      - 部分相位内核 (phases<4 或 phase_base>0): 返回原始累加值, 不乘 w_scale;
        host 在部分和相加后按 (sum * ws) 处理.
      - out_kind=="f16": 最后 RNE 转 f16.
    """
    s = spec.norm()
    x = np.asarray(x_planes)
    n_pix = x.shape[1]
    if s.in_kind == "f16":
        x32 = x.astype(np.float16).astype(np.float32)
    else:
        x32 = x.astype(np.float32)
    x32 = np.ascontiguousarray(x32, dtype=np.float32)
    w32 = []
    for wm in w_phases:
        wm = np.asarray(wm)
        if s.w_kind == "f16":
            w = wm.astype(np.float16).astype(np.float32)
        elif s.w_kind in ("s8", "u8"):
            w = wm.astype(np.int8 if s.w_kind == "s8" else np.uint8).astype(np.float32)
        else:
            w = wm.astype(np.float32)
        w32.append(np.ascontiguousarray(w, dtype=np.float32))
    acc = np.zeros((n_pix, s.OC), dtype=np.float32)
    for k in range(s.phases):
        p = s.phase_base + k
        xp = x32[p]
        wp = w32[k]
        c = 0
        while c < s.C:
            prod = (xp[:, c:c + 1] * wp[c:c + 1, :]).astype(np.float32)
            if c + 1 < s.C:
                prod2 = (xp[:, c + 1:c + 2] * wp[c + 1:c + 2, :]).astype(np.float32)
                prod = (prod + prod2).astype(np.float32)
                c += 2
            else:
                c += 1
            acc = (acc + prod).astype(np.float32)
    if s.phases == 4 and s.phase_base == 0:
        if s.w_kind in ("s8", "u8") and s.w_scale is not None:
            acc = (acc * np.float32(s.w_scale)).astype(np.float32)
        if s.post_scale is not None:
            acc = (acc * np.float32(s.post_scale)).astype(np.float32)
        if s.bias:
            b32 = np.asarray(bias).astype(np.float16).astype(np.float32)
            acc = (acc + b32[None, :]).astype(np.float32)
    if s.out_kind == "f16":
        return acc.astype(np.float16)
    return acc.astype(np.float32)


# ---------------------------------------------------------------------------
# 指令级仿真器
# ---------------------------------------------------------------------------
def _decode(w: int):
    b7 = (w >> 56) & 0xFF
    b6h = (w >> 52) & 0xF
    op = (b7 << 4) | b6h
    b4 = (w >> 32) & 0xFF
    low = w & 0xFFFFFFFF
    b6l = (w >> 48) & 0xF
    b5h = (w >> 44) & 0xF
    reg = (b6l << 4) | b5h
    return op, b4, low, reg


def validate_body(spec: ExactConvSpec, body: Sequence[int]) -> None:
    """静态检查: sync 结构与收尾."""
    pending = 0
    for w in body:
        op, b4, low, reg = _decode(w)
        if op == 0xA00:
            pending += 1
            if pending > 4:
                raise AssertionError("more than 4 loads without SYNC_TMA")
        elif op == 0xD60:
            if b4 == 0x01 and (w >> 40) & 0xF == 4:  # SYNC_TMA (b5l=4)
                if pending not in (1, 2, 4):
                    raise AssertionError("SYNC_TMA with pending=%d" % pending)
                pending = 0
    if pending:
        raise AssertionError("body ends with %d unsynced loads" % pending)
    if len(body) < 3 or body[-2] != SYNC7 or body[-1] != SYNC3:
        raise AssertionError("body must end with SYNC7,SYNC3")


def _f32v(a: np.ndarray) -> np.ndarray:
    return a.view(np.float32)


def _u32v(f: np.ndarray) -> np.ndarray:
    return np.asarray(f, dtype=np.float32).view(np.uint32)


def _sim_block(spec: ExactConvSpec, body: Sequence[int], ds: bytearray,
               ds_np: np.ndarray, a_bytes: bytes, b_row: bytes) -> np.ndarray:
    """执行一个 block 的 body; 返回 (R, OC) 输出 (float32/float16)."""
    s = spec.norm()
    in_elem = ELEM[s.in_kind]
    w_elem = ELEM[s.w_kind]
    out_elem = ELEM[s.out_kind]
    R = TILE // s.OC
    # 填充 A 窗口 (0x0000) 与 B 窗口 (0x2000)
    ds[0:len(a_bytes)] = a_bytes
    ds[0x2000:0x2000 + len(b_row)] = b_row
    ds[0x4000:0x6000] = bytes(0x2000)
    v = [np.zeros(TILE, dtype=np.uint32) for _ in range(16)]
    for w in body:
        op, b4, low, reg = _decode(w)
        if op in (0xD60, 0xD40):
            continue
        if op == 0x702 and b4 == 0x02:
            v[reg][:] = np.uint32(low & 0xFFFFFFFF)
        elif op == 0x602:
            sa = low & 0xF
            sb = (low >> 12) & 0xF
            if b4 == 0x33:
                code = int(v[sb][0])
                assert code in (0, 1, 2), "ramp code %d" % code
                ar = np.arange(TILE, dtype=np.uint32)
                v[reg] = (ar << np.uint32(code)).astype(np.uint32)
            elif b4 == 0x14:
                v[reg] = (v[sa] + v[sb]).astype(np.uint32)
            elif b4 == 0x00:
                fa = _f32v(v[sa]); fb = _f32v(v[sb])
                v[reg] = _u32v((fa * fb).astype(np.float32))
            elif b4 == 0x01:
                fa = _f32v(v[sa]); fb = _f32v(v[sb])
                v[reg] = _u32v((fa + fb).astype(np.float32))
            elif b4 == 0x0E:
                v[reg] = ((v[sa].astype(np.uint64) * v[sb].astype(np.uint64)) & 0xFFFFFFFF).astype(np.uint32)
            elif b4 == 0x1A:
                v[reg] = (v[sa] - v[sb]).astype(np.uint32)
            elif b4 == 0x1D:
                v[reg] = np.minimum(v[sa].view(np.int32), v[sb].view(np.int32)).view(np.uint32)
            elif b4 == 0x1F:
                v[reg] = np.maximum(v[sa].view(np.int32), v[sb].view(np.int32)).view(np.uint32)
            elif b4 == 0x31:
                v[reg] = (v[sa] | v[sb]).astype(np.uint32)
            elif b4 == 0x30:
                v[reg] = (v[sa] & v[sb]).astype(np.uint32)
            else:
                raise AssertionError("sim: unhandled 602/%02x" % b4)
        elif op == 0x758:
            src = low & 0xF
            if b4 == 0x02:
                lo = (v[src] & 0xFFFF).astype(np.uint16)
                v[reg] = lo.view(np.float16).astype(np.float32).view(np.uint32)
            elif b4 == 0x09:
                lo = (v[src] & 0xFF).astype(np.uint8)
                v[reg] = lo.view(np.int8).astype(np.float32).view(np.uint32)
            elif b4 == 0x08:
                lo = (v[src] & 0xFF).astype(np.uint8)
                v[reg] = lo.astype(np.float32).view(np.uint32)
            elif b4 == 0x0B:
                v[reg] = v[src].view(np.int32).astype(np.float32).view(np.uint32)
            else:
                raise AssertionError("sim: unhandled 758/%02x" % b4)
        elif op == 0x744 and b4 == 0x0C:
            src = low & 0xF
            fa = _f32v(v[src])
            with np.errstate(over="ignore", invalid="ignore"):
                h = fa.astype(np.float16)
            v[reg] = h.view(np.uint16).astype(np.uint32)
        elif op == 0x756 and b4 == 0x0C:
            src = low & 0xF
            fa = _f32v(v[src])
            r = np.rint(fa)
            v[reg] = r.astype(np.int32).view(np.uint32)
        elif op == 0xA00:
            T = (low >> 12) & 0xF
            offs = v[T].astype(np.int64)
            if b4 == 0x50:
                w = 2
            elif b4 == 0x30:
                w = 1
            elif b4 == 0x00:
                w = 4
            else:
                raise AssertionError("sim: unhandled A00 b4=0x%02x" % b4)
            # 窗口边界检查: 任一 load 都必须在 DSMEM 合法范围 (0..0x6000) 内，
            # 且不得越出所属窗口 (A: 0x0000..0x2000, B: 0x2000..0x4000)。
            assert offs.min() >= 0 and offs.max() + w <= 0x4000, \
                "load OOB %d..%d" % (offs.min(), offs.max())
            if T == 9:
                assert offs.max() + w <= 0x4000
            res = np.zeros(TILE, dtype=np.uint32)
            for j in range(w):
                res |= (ds_np[offs + j].astype(np.uint32) << (8 * j))
            v[reg] = res
        elif op == 0xA20:
            T = (low >> 12) & 0xF
            offs = v[T].astype(np.int64)
            assert T == 0, "store T must be 0"
            assert offs.min() >= 0x4000 and offs.max() < 0x6000, "C store OOB"
            if b4 == 0x00:
                w = 4
            elif b4 == 0x50:
                w = 2
            elif b4 == 0x30:
                w = 1
            else:
                raise AssertionError("sim: unhandled A20 b4=0x%02x" % b4)
            val = v[reg]
            for j in range(w):
                ds_np[offs + j] = ((val >> (8 * j)) & 0xFF).astype(np.uint8)
        else:
            raise AssertionError("sim: unhandled op 0x%x b4=0x%x low=0x%x" % (op, b4, low))
    # 提取 C 窗口
    cb = bytes(ds[0x4000:0x4000 + TILE * out_elem])
    if out_elem == 4:
        arr = np.frombuffer(cb, dtype="<f4").astype(np.float32)
    else:
        arr = np.frombuffer(cb, dtype="<f2").astype(np.float16)
    return arr.reshape(R, s.OC)


def simulate_kernel(spec: ExactConvSpec, x_planes: np.ndarray,
                    w_phases: Sequence[np.ndarray],
                    bias: Optional[np.ndarray] = None,
                    n_blocks: Optional[int] = None) -> np.ndarray:
    """完整张量的指令级仿真；返回 (n_pix, OC), dtype=out_kind."""
    s = spec.norm()
    body = body_words(s)
    validate_body(s, body)
    x_planes = np.asarray(x_planes)
    n_pix = x_planes.shape[1]
    g = geometry(s, n_pix)
    R = g["R"]
    nb = g["n_blocks"]
    if n_blocks is not None:
        nb = min(nb, n_blocks)
    # B row bytes (每 block 一份)
    bfull = pack_b(s, w_phases, bias if s.bias else None, nb)
    row_bytes = g["row_bytes"]
    if s.weight_mode == "broadcast":
        bfull = bfull * nb
    in_dtype = _np_dtype(s.in_kind)
    xa = np.asarray(x_planes).astype(in_dtype, copy=False)
    a_full = np.ascontiguousarray(xa).tobytes()
    out_dtype = np.float32 if s.out_kind == "f32" else np.float16
    out = np.zeros((n_pix, s.OC), dtype=out_dtype if out_dtype == np.float32 else np.float16)
    plane_bytes = R * s.C * g["in_elem"]
    for b in range(nb):
        ds = bytearray(0x6000)
        ds_np = np.frombuffer(ds, dtype=np.uint8)
        # A 窗口: 单相位内核 1 个平面; 否则 4 相位
        a_bytes = bytearray()
        if s.phases == 1 and s.phase_base == 0:
            off = (b * R * s.C) * g["in_elem"]
            a_bytes += a_full[off:off + plane_bytes]
        else:
            for p in range(4):
                off = ((p * n_pix + b * R) * s.C) * g["in_elem"]
                a_bytes += a_full[off:off + plane_bytes]
        b_row = bfull[b * row_bytes:(b + 1) * row_bytes]
        ob = _sim_block(s, body, ds, ds_np, bytes(a_bytes), b_row)
        out[b * R:(b + 1) * R, :] = ob
    return out


# ---------------------------------------------------------------------------
# ELF 构建
# ---------------------------------------------------------------------------
def make_kernel_defs(specs: Sequence[ExactConvSpec]):
    defs = []
    for sp in specs:
        s = sp.norm()
        defs.append(A.KernelDef(name=kernel_name(s), text=kernel_text(s),
                                abi=ABI, info=INFO, arg=ARG))
    return defs


def build_elf_bytes(specs: Sequence[ExactConvSpec], module_name="exactconv_kernel.mida") -> bytes:
    return A.build_elf(make_kernel_defs(specs), module_name=module_name)


# canonical 测试内核 (pass p0/p3/p6 + 最小单相位)
CANONICAL_SPECS = [
    ExactConvSpec(in_kind="f16", w_kind="f16", out_kind="f32", C=16, OC=16,
                  phases=4, phase_base=0, bias=True),                        # p0 相位卷积
    ExactConvSpec(in_kind="s8", w_kind="s8", out_kind="f32", C=16, OC=32,
                  phases=4, phase_base=0, bias=True,
                  post_scale=0.021448098123073578,
                  w_scale=0.0033439691178500652),                            # p3 相位卷积
    ExactConvSpec(in_kind="s8", w_kind="s8", out_kind="f32", C=32, OC=64,
                  phases=2, phase_base=0,
                  w_scale=0.003348411526530981),                             # p6 相位 0,1
    ExactConvSpec(in_kind="s8", w_kind="s8", out_kind="f32", C=32, OC=64,
                  phases=2, phase_base=2,
                  w_scale=0.003348411526530981),                             # p6 相位 2,3
    ExactConvSpec(in_kind="f16", w_kind="f16", out_kind="f32", C=16, OC=16,
                  phases=1, phase_base=0),                                   # 最小单相位
    ExactConvSpec(in_kind="f16", w_kind="f16", out_kind="f16", C=16, OC=16,
                  phases=4, phase_base=0, bias=True),                        # f16 输出变体
]


def _selftest() -> None:
    rng = np.random.default_rng(12345)
    for spec in CANONICAL_SPECS:
        s = spec.norm()
        name = kernel_name(s)
        body = body_words(s)
        validate_body(s, body)
        ws = kernel_words(s)
        assert len(ws) % 16 == 0, (name, len(ws))
        # 用一个小尺寸仿真: n_pix = R * n_blocks
        R = TILE // s.OC
        n_blocks = 3 if s.OC != 64 else 2
        n_pix = R * n_blocks
        if s.in_kind == "f16":
            x = (rng.standard_normal((4, n_pix, s.C)) * 0.5).astype(np.float16)
        else:
            x = rng.integers(-120, 120, size=(4, n_pix, s.C), dtype=np.int16).astype(np.int8)
        if s.w_kind == "f16":
            w = [(rng.standard_normal((s.C, s.OC)) * 0.2).astype(np.float16)
                 for _ in range(s.phases)]
        elif s.w_kind == "s8":
            w = [rng.integers(-60, 60, size=(s.C, s.OC), dtype=np.int16).astype(np.int8)
                 for _ in range(s.phases)]
        elif s.w_kind == "u8":
            w = [rng.integers(0, 120, size=(s.C, s.OC), dtype=np.uint16).astype(np.uint8)
                 for _ in range(s.phases)]
        else:
            w = [(rng.standard_normal((s.C, s.OC)) * 0.2).astype(np.float32)
                 for _ in range(s.phases)]
        bias = ((rng.standard_normal(s.OC) * 0.1).astype(np.float16)
                if s.bias else None)
        ref = reference_exact(s, x, w, bias)
        sim = simulate_kernel(s, x, w, bias)
        if s.out_kind == "f32":
            ok = np.array_equal(ref.view(np.uint32), sim.astype(np.float32).view(np.uint32))
            maxdiff = float(np.max(np.abs(ref - sim))) if not ok else 0.0
        else:
            ok = np.array_equal(ref.view(np.uint16), sim.view(np.uint16))
            maxdiff = float(np.max(np.abs(ref.astype(np.float32) - sim.astype(np.float32)))) if not ok else 0.0
        if not ok:
            bad = np.argwhere(ref != sim)
            raise AssertionError("%s: sim/ref mismatch, first=%r ref=%r sim=%r maxdiff=%g (%d bad)" %
                                 (name, bad[0], ref[tuple(bad[0])], sim[tuple(bad[0])],
                                  maxdiff, len(bad)))
        g = geometry(s, n_pix)
        assert g["n_blocks"] == n_blocks
        args = tma_arg_strings(s, n_pix)
        assert len(args) == 3 and args[0].startswith("tma:A:")
    # 整数精确累加: P=2(pb0)+P=2(pb2) 原始和 == P=4 (无 bias/post_scale)
    sp4 = ExactConvSpec(in_kind="s8", w_kind="s8", out_kind="f32", C=16, OC=16,
                        phases=4, phase_base=0, w_scale=0.003)
    sp2a = replace(sp4, phases=2, phase_base=0)
    sp2b = replace(sp4, phases=2, phase_base=2)
    n_pix = 3 * 32
    rng = np.random.default_rng(7)
    x = rng.integers(-120, 121, size=(4, n_pix, 16), dtype=np.int16).astype(np.int8)
    w = [rng.integers(-60, 61, size=(16, 16), dtype=np.int16).astype(np.int8) for _ in range(4)]
    full = simulate_kernel(sp4, x, w)
    a = simulate_kernel(sp2a, x, w[:2])
    b = simulate_kernel(sp2b, x, w[2:])
    comb = ((a.astype(np.float32) + b.astype(np.float32)).astype(np.float32)
            * np.float32(0.003)).astype(np.float32)
    assert np.array_equal(comb.view(np.uint32), full.view(np.uint32)), "integer partial-sum mismatch"
    data = build_elf_bytes(CANONICAL_SPECS)
    import xmnpu_elf
    m = xmnpu_elf.MidaElf.parse(data)
    want = [kernel_name(sp) for sp in CANONICAL_SPECS]
    assert [k.name for k in m.kernels] == want
    for k in m.kernels:
        assert k.abi == ABI and k.info == INFO and k.arg == ARG
        assert len(k.text) % 128 == 0
    print("xmnpu_exactconv_ops selftest: OK (%d kernels sim==ref bitwise; ELF %d B)" %
          (len(CANONICAL_SPECS), len(data)))


if __name__ == "__main__":
    _selftest()
