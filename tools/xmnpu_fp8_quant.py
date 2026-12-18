#!/usr/bin/env python3
"""E4M3FN 量化/解码参考与 512-lane 内核模拟器（task-30）。

参考函数：
  encode_e4m3fn(values) -> uint8 (RNE, 饱和 ±448, NaN->0x7f, 支持 ±0)
  decode_e4m3fn(codes)  -> float32 (NaN 保留)
  encode_e4m3fn_hw(values) / decode_e4m3fn_hw(codes)  # 内核同款唯一运算顺序
  simulate_kernel(name, inp_bytes) -> bytes  # 本地 512-lane 指令级模拟（含 TMA load/store）

ELF 生成在 tools/xmnpu_kernels_fp8.py；真机测试见 tools/test_xmnpu_fp8_quant.py。
"""
import os
import struct
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import xmnpu_kernels_fp8 as KF

LANES = 512
F32 = np.float32


def _f32b(x):
    return np.asarray(x, dtype=np.float32).view(np.uint32)


def _bits_f32(b):
    return np.asarray(b, dtype=np.uint32).view(np.float32)


# ---------------------------------------------------------------------------
# 纯 Python 参考表（与 tools/xmnpu_fp8_decode.py 一致）
# ---------------------------------------------------------------------------
def decode_one(code):
    m = code & 0x7F
    if m == 0x7F:
        return F32(np.nan)
    if m == 0:
        v = F32(0.0)
    else:
        e = m >> 3
        r = m & 7
        if e == 0:
            v = F32(r * (2.0 ** -9))
        else:
            v = F32((8 + r) * (2.0 ** (e - 10)))
    if (code & 0x80) and not (m == 0):
        v = -v
    elif code & 0x80:
        v = F32(-0.0)
    return v


def decode_e4m3fn(codes):
    b = np.asarray(codes, dtype=np.uint8).reshape(-1)
    return np.array([decode_one(int(x)) for x in b], dtype=np.float32)


def _encode_pos_scalar(a):
    """非负 f32 -> 7-bit E4M3FN 幅值码（RNE+饱和 448）。"""
    a = float(F32(a))
    if np.isnan(a):
        return 0x7F
    if a >= 448.0:
        return 0x7E  # 饱和到 ±448
    # 找指数 E (1..15)，满足 a < 2^(E-4) 边界
    E = 1
    for j in range(-5, 9):
        if F32(a) >= F32(2.0 ** j):
            E += 1
    # a 落在 [2^(E-6), 2^(E-5)) 或 subnormal 区间；r = round(a * 2^(10-E))
    scale = F32(2.0 ** (10 - E))
    r = int(np.rint(F32(F32(a) * scale)))
    code = 8 * (E - 1) + r
    return min(code, 0x7E)


def encode_e4m3fn(values):
    x = np.asarray(values, dtype=np.float32).reshape(-1)
    out = np.empty(len(x), dtype=np.uint8)
    for i, v in enumerate(x):
        fv = float(v)
        if np.isnan(fv):
            out[i] = 0x7F
            continue
        sign = 0x80 if (fv < 0 or (fv == 0 and np.signbit(fv))) else 0
        if np.isinf(fv):
            out[i] = sign | 0x7E
            continue
        a = abs(fv)
        mag = _encode_pos_scalar(a)
        out[i] = sign | mag
    return out


# ---------------------------------------------------------------------------
# 内核同款算术（按顺序 f32 运算 + E4M3FN）
# ---------------------------------------------------------------------------
_THRESH = [F32(2.0 ** j) for j in range(-5, 9)]


def encode_e4m3fn_hw(values):
    x = np.asarray(values, dtype=np.float32).reshape(-1)
    sign = (x.view(np.uint32) >> 31) & 1
    a = np.minimum(np.abs(x), F32(448.0))
    E = np.ones(len(x), dtype=np.int32)
    inv = np.full(len(x), F32(512.0), dtype=np.float32)
    for t in _THRESH:
        d = (a - t).astype(np.float32)
        flag = (d.view(np.uint32) & 0x80000000) == 0
        E += flag.astype(np.int32)
        f = flag.astype(np.float32)
        factor = (F32(1.0) + (f * F32(-0.5))).astype(np.float32)
        inv = (inv * factor).astype(np.float32)
    r = np.rint((a * inv).astype(np.float32)).astype(np.int32)
    code = 8 * (E - 1) + r
    code = code | (sign.astype(np.int32) * 128)
    return code.astype(np.uint8)


def decode_e4m3fn_hw(codes):
    b = np.asarray(codes, dtype=np.uint8).reshape(-1).astype(np.int32)
    signbit = b & 0x80
    m = b & 0x7F
    mf = m.astype(np.float32)
    y = (mf * F32(0.125)).astype(np.float32)
    eps = F32(-0.5 + 2.0 ** -19)
    e = np.rint((y + eps).astype(np.float32)).astype(np.int32)
    rf = (m - 8 * e).astype(np.float32)
    scale2 = np.ones(len(b), dtype=np.float32)
    for j in range(1, 16):
        flag = (e - j) >= 0
        f = flag.astype(np.float32)
        scale2 = (scale2 * (f + F32(1.0))).astype(np.float32)
    scale = (scale2 * F32(2.0 ** -10)).astype(np.float32)
    norm = ((rf + F32(8.0)).astype(np.float32) * scale).astype(np.float32)
    sub = (rf * F32(2.0 ** -9)).astype(np.float32)
    fn = (e >= 1).astype(np.float32)
    value = (sub + fn * (norm - sub).astype(np.float32)).astype(np.float32)
    sm = np.minimum(signbit, 1).astype(np.float32)
    mult = (F32(1.0) + sm * F32(-2.0)).astype(np.float32)
    value = (value * mult).astype(np.float32)
    # NaN 特殊处理
    flag_nan = (m >= 127).astype(bool)
    bits = value.view(np.uint32).astype(np.uint64)
    # f16 RNE via numpy
    f16bits = value.astype(np.float16).view(np.uint16).astype(np.uint32)
    nanbits = np.where(signbit != 0, 0xFE00, 0x7E00).astype(np.uint32)
    out = np.where(flag_nan, nanbits, f16bits)
    return out.astype(np.uint16).view(np.float16).astype(np.float32)


# ---------------------------------------------------------------------------
# 指令级模拟器（覆盖本内核用到的指令）
# ---------------------------------------------------------------------------
def _s32(x):
    x = np.asarray(x, dtype=np.uint32)
    return x.astype(np.int32)


def _smin(a, b):
    return np.minimum(_s32(a), _s32(b)).astype(np.uint32)


def _smax(a, b):
    return np.maximum(_s32(a), _s32(b)).astype(np.uint32)


def _f16_to_f32_bits(low16):
    h = (low16 & 0xFFFF).astype(np.uint16)
    return h.view(np.float16).astype(np.float32).view(np.uint32)


def simulate_body(body, window_bytes, out_off=0x4000, out_len=2048):
    """输入 window 内存（含 A 区）；返回输出区 [out_off:out_off+out_len] 字节。"""
    mem = bytearray(0x4000 + out_len + 64)
    mem[:len(window_bytes)] = window_bytes
    regs = {i: np.zeros(LANES, dtype=np.uint32) for i in range(16)}
    regs[0] = np.arange(LANES, dtype=np.uint32)  # 模板 prologue 后的 lane index
    for w in body:
        b7 = (w >> 56) & 0xFF
        b6 = (w >> 48) & 0xFF
        b5 = (w >> 40) & 0xFF
        b4 = (w >> 32) & 0xFF
        low = w & 0xFFFFFFFF
        op = (b7 << 4) | ((b6 >> 4) & 0xF)
        reg = ((b6 & 0xF) << 4) | ((b5 >> 4) & 0xF)
        if op == 0x702 and b4 == 0x02:  # movi_v
            regs[reg] = np.full(LANES, low, dtype=np.uint32)
        elif op == 0x702 and b4 == 0x05:  # NOT vreg
            src = low & 0xF
            regs[reg] = ~regs[src]
        elif op == 0x602:
            sa = low & 0xF
            sb = (low >> 12) & 0xF
            va, vb = regs[sa], regs[sb]
            if b4 == 0x00:
                out = (_bits_f32(va) * _bits_f32(vb)).astype(np.float32).view(np.uint32)
            elif b4 == 0x01:
                out = (_bits_f32(va) + _bits_f32(vb)).astype(np.float32).view(np.uint32)
            elif b4 == 0x02:
                out = np.minimum(_bits_f32(va), _bits_f32(vb)).astype(np.float32).view(np.uint32)
            elif b4 == 0x03:
                out = np.maximum(_bits_f32(va), _bits_f32(vb)).astype(np.float32).view(np.uint32)
            elif b4 == 0x0E:
                out = (va * vb).astype(np.uint32)
            elif b4 == 0x14:
                out = (va + vb).astype(np.uint32)
            elif b4 == 0x1A:
                out = (va - vb).astype(np.uint32)
            elif b4 == 0x1C:
                out = np.minimum(va, vb).astype(np.uint32)
            elif b4 == 0x1D:
                out = _smin(va, vb)
            elif b4 == 0x1E:
                out = np.maximum(va, vb).astype(np.uint32)
            elif b4 == 0x1F:
                out = _smax(va, vb)
            elif b4 == 0x30:
                out = (va & vb).astype(np.uint32)
            elif b4 == 0x31:
                out = (va | vb).astype(np.uint32)
            elif b4 == 0x33:
                out = (va << (vb & 31)).astype(np.uint32)
            else:
                raise NotImplementedError("602 b4=%#x" % b4)
            regs[reg] = out.astype(np.uint32)
        elif op in (0x756, 0x758, 0x744, 0x754):
            src = low & 0xF
            x = regs[src]
            if op == 0x758 and b4 == 0x02:
                out = _f16_to_f32_bits(x)
            elif op == 0x758 and b4 == 0x08:
                out = (x & 0xFF).astype(np.float32).view(np.uint32)
            elif op == 0x758 and b4 == 0x09:
                s8 = (x & 0xFF).astype(np.uint8).view(np.int8).astype(np.float32)
                out = s8.view(np.uint32)
            elif op == 0x758 and b4 == 0x0B:
                out = x.astype(np.int32).astype(np.float32).view(np.uint32)
            elif op == 0x756 and b4 == 0x0C:
                out = np.rint(_bits_f32(x)).astype(np.int32).astype(np.uint32)
            elif op == 0x744 and b4 == 0x0C:
                out = _bits_f32(x).astype(np.float16).view(np.uint16).astype(np.uint32)
            elif op == 0x754 and b4 == 0x0C:
                out = np.rint(_bits_f32(x)).astype(np.uint32)
            else:
                raise NotImplementedError("CVT %#x/%#x" % (op, b4))
            regs[reg] = out.astype(np.uint32)
        elif op == 0xA00:
            T = (low >> 12) & 0xF
            idx = regs[T].astype(np.int64)
            widths = {0x00: 4, 0x30: 1, 0x50: 2}
            width = widths[b4]
            arr = np.zeros(LANES, dtype=np.uint32)
            for l in range(LANES):
                o = int(idx[l])
                if o < 0 or o + width > len(mem):
                    raise IndexError("load out of range off=%d" % o)
                arr[l] = int.from_bytes(mem[o:o + width], "little")
            regs[reg] = arr
        elif op == 0xA20:
            T = (low >> 12) & 0xF
            idx = regs[T].astype(np.int64)
            widths = {0x00: 4, 0x30: 1, 0x50: 2}
            width = widths[b4]
            val = regs[reg]
            for l in range(LANES):
                o = int(idx[l])
                if o < 0 or o + width > len(mem):
                    raise IndexError("store out of range off=%d" % o)
                mem[o:o + width] = int(val[l]).to_bytes(width, "little")
        elif op == 0xD60:
            pass
        elif op == 0xD40 and b4 == 0:
            pass
        else:
            raise NotImplementedError("op %#x b4=%#x low=%#x" % (op, b4, low))
    return bytes(mem[out_off:out_off + out_len])


def simulate_kernel(name, inp_bytes, out_len):
    body = KF.BODIES[name]
    if name == KF.NAME_QUANT:
        data = inp_bytes
        assert len(data) == LANES * 4
        win = bytearray(0x4000)
        win[:len(data)] = data
        out = simulate_body(body, bytes(win), out_off=0x4000, out_len=out_len)
        return out[:LANES]  # u8 输出在 0x4000..0x4000+512
    elif name == KF.NAME_DEQUANT:
        data = inp_bytes
        assert len(data) == LANES
        win = bytearray(0x4000)
        win[:len(data)] = data
        out = simulate_body(body, bytes(win), out_off=0x4000, out_len=out_len)
        return out[:LANES * 2]
    raise KeyError(name)


def selftest():
    # 参考表 roundtrip（全部 256 码）
    codes = np.arange(256, dtype=np.uint8)
    dec = decode_e4m3fn(codes)
    enc = encode_e4m3fn(dec)
    # NaN 码（0x7f,0xff）不参与
    mask = ~np.isnan(dec)
    ok_ref = np.array_equal(enc[mask], codes[mask])
    # 内核同款算术 vs 参考表
    enc_hw = encode_e4m3fn_hw(dec[mask])
    dec_hw = decode_e4m3fn_hw(codes)
    ok_hw_enc = np.array_equal(enc_hw, codes[mask])
    ok_hw_dec = np.array_equal(dec_hw[mask].view(np.uint32), dec[mask].view(np.uint32))
    # 随机/边界值编码
    rng = np.random.default_rng(0)
    vals = np.concatenate([
        np.array([0.0, -0.0, 2.0 ** -9, 2.0 ** -10, 2.0 ** -6, 1.0, 448.0, -448.0,
                  -1.5, 1.999, 2.0, 15.9, 16.0, 0.001, 1e-9], dtype=np.float32),
        (rng.standard_normal(3000) * 10.0).astype(np.float32),
        rng.uniform(-500, 500, 3000).astype(np.float32),
    ])
    e_ref = encode_e4m3fn(vals)
    e_hw = encode_e4m3fn_hw(vals)
    ok_enc = np.array_equal(e_ref, e_hw)
    bad = np.where(e_ref != e_hw)[0][:5]
    return {
        "ref_roundtrip": bool(ok_ref),
        "hw_encode_vs_ref": bool(ok_enc),
        "hw_decode_vs_ref": bool(ok_hw_dec),
        "encode_bad": bad.tolist(),
        "sample_enc": e_ref[:15].tolist(),
    }


if __name__ == "__main__":
    import json
    print(json.dumps(selftest(), indent=1))
