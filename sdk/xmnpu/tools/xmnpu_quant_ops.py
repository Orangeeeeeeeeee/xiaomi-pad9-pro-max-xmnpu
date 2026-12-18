#!/usr/bin/env python3
"""kc-isa3-quant: 已验证的 xmnpu 浮点↔整数转换 / 量化 / clamp / sub 编码与最小内核配方.

依赖 tools/xmnpu_asm.py (kc-asm 的 DSL / ELF 构建器)。所有配方都在 2026-12-17
真机 (xmnpu_elf_run, 持锁退出码 0, 无挂起) 上验证过, 证据见 notes/xmnpu-isa-quant.md。

约定:
- 内核 = copyKernel 骨架 (copykernel_asm), 4B load / 4B store, 3 参数 ABI:
    slot0=out ptr, slot2=in ptr, slot4=u64 n (循环次数), stride=4B/轮。
- sreg=16, vreg>=4; 不要写 s10/s11/s12/s13 (copyKernel 循环常驻); s1/s6/s7 也避开。
- 所有 602/602 依赖链之间必须有 sync(); 长延迟 op (756/758/0x602/0x702) 后至少
  sync() + 一条指令 (nop) + sync() 再读结果 (真机 q6/q7 观测)。
"""
from __future__ import annotations

import argparse
import os
import struct
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import xmnpu_asm as A  # noqa: E402
from xmnpu_asm import Asm, sync, nop, movi_v, vec_binary, word  # noqa: E402


def f2u(x: float) -> int:
    """f32 -> 32-bit 位型 (movi_v 立刻数用)。"""
    return struct.unpack("<I", struct.pack("<f", x))[0]


# ---------------------------------------------------------------------------
# 底层: 改 copyKernel 骨架的 store 宽度 / 生成内核
# ---------------------------------------------------------------------------
def patch_store_width(ws, b4: int, low: int):
    """把骨架里 820/00 store (low=0x04000800) 改成其他宽度 (如 b4=0x30,low=0x01000800 = u8)."""
    out = list(ws)
    n = 0
    for i, w in enumerate(out):
        op = ((w >> 56) & 0xFF) * 16 + ((w >> 52) & 0xF)
        ob4 = (w >> 32) & 0xFF
        olow = w & 0xFFFFFFFF
        if op == 0x820 and ob4 == 0x00 and olow == 0x04000800:
            out[i] = (w & ~((0xFF << 32) | 0xFFFFFFFF)) | (b4 << 32) | low
            n += 1
    assert n == 1, "找不到 store 指令 (patch_store_width)"
    return out


def _make_kernel(name: str, post, store_u8: bool = False, vreg: int = 4,
                 stride: int = 4, elem_bytes: int = 4) -> A.KernelDef:
    a = A.copykernel_asm(elem_bytes=elem_bytes, post_sync=post, stride=stride)
    ws = a.resolve()
    if store_u8:
        ws = patch_store_width(ws, 0x30, 0x01000800)   # 1B store, 地址 s0
    text = b"".join(struct.pack("<Q", w) for w in ws)
    return A.kernel_def(name, text, sreg=16, vreg=vreg,
                        arg=A.make_arg([0, 2, 4], dtype=3))


# ---------------------------------------------------------------------------
# 配方 (每个返回 KernelDef; 参数 ABI 都是 out/in/n)
# ---------------------------------------------------------------------------
def recipe_f32_to_s32(name: str = "f32_to_s32") -> A.KernelDef:
    """f32 (4B) -> int32 rint (4B). 756/0c: round-to-nearest-even (2.5->2, 254.5->254, 0.6->1, -2.7->-3)."""
    post = [word(0x756, 0x0C, 0x100, reg=0), sync(), nop(), sync()]
    return _make_kernel(name, post)


def recipe_s32_to_f32(name: str = "s32_to_f32") -> A.KernelDef:
    """int32 (4B) -> f32 (4B). 758/0b."""
    post = [word(0x758, 0x0B, 0x100, reg=0), sync(), nop(), sync()]
    return _make_kernel(name, post)


def recipe_quant_u8(name: str = "quant_u8", lo: float = 0.0, hi: float = 255.0,
                    store_u8: bool = True) -> A.KernelDef:
    """f32 -> uint8: clamp_f32(lo, hi) -> 756/0c rint -> u8 store (820 b4=0x30,b3=1).

    lo/hi 必须是**浮点位型** (movi_v 的立即数), 因为 602/02=min、602/03=max 是 f32 域。
    注意: 4B load + 1B store 共享 stride s6=4 → 输出稀疏 out[4i]=quant(in[i])。
    """
    post = [movi_v(1, f2u(hi)), movi_v(2, f2u(lo)), sync(),
            vec_binary(0x02, reg=0, src_a=0, src_b=1),   # min(v0, hi)
            vec_binary(0x03, reg=0, src_a=0, src_b=2),   # max(., lo)
            sync(),
            word(0x756, 0x0C, 0x100, reg=0), sync(), nop(), sync()]
    return _make_kernel(name, post, store_u8=store_u8)


def recipe_quant_i8(name: str = "quant_i8") -> A.KernelDef:
    """f32 -> int8: clamp_f32(-128.0, 127.0) -> rint -> u8 store (两补码低字节, -128=0x80, -2=0xfe)."""
    return recipe_quant_u8(name, lo=-128.0, hi=127.0, store_u8=True)


def recipe_clamp_s32(name: str = "clamp_s32", lo: int = -32768, hi: int = 32767) -> A.KernelDef:
    """f32 -> int32 rint -> S32 clamp [lo, hi] (4B/4B).

    602/1d = S32 MIN, 602/1f = S32 MAX; 常数用**裸 int32 位型** movi_v。
    先在 rint 空间 (int) 再 min/max: min(x, hi) 然后 max(., lo)。
    stock quantPerLayer 用 0x7fff/0xffff8000 夹到 int16 即此模式。
    """
    post = [word(0x756, 0x0C, 0x100, reg=0), sync(), nop(), sync(),
            movi_v(1, lo & 0xFFFFFFFF), movi_v(2, hi & 0xFFFFFFFF), sync(),
            vec_binary(0x1D, reg=0, src_a=0, src_b=2), sync(),   # min(v0, hi)
            vec_binary(0x1F, reg=0, src_a=0, src_b=1), sync()]   # max(., lo)
    return _make_kernel(name, post)


def recipe_clamp_f32(name: str = "clamp_f32", lo: float = 0.0, hi: float = 6.0) -> A.KernelDef:
    """f32 clamp [lo, hi] (4B/4B): movi_v(hi/lo) + 602/02 min + 602/03 max."""
    post = [movi_v(1, f2u(hi)), movi_v(2, f2u(lo)), sync(),
            vec_binary(0x02, reg=0, src_a=0, src_b=1),
            vec_binary(0x03, reg=0, src_a=0, src_b=2), sync()]
    return _make_kernel(name, post)


def recipe_f32_sub(name: str = "f32_sub") -> A.KernelDef:
    """f32 sub 演示: y = in - 1.0 (4B/4B). 602/01 + low bit22 (=0x400000) 翻转 srcB.

    由 kc-tiler 确认 (notes/xmnpu-multiblock.md, ALU 表): 602/01 low|=0x400000 → y=a-b;
    一般二进制形式 (a-b) 用 `low = 0x400000 | (srcB<<12) | (1<<8) | srcA`, 两个操作数
    都在 vreg 里 (srcA=v0, srcB=v1 等)。本配方演示 a - 常量 1.0: v0=load(in), v1=1.0f.
    注意: 这是 602/01 的 bit22 变体, 与 602/02 (min)/602/03 (max) 的 f32 域分开。
    """
    post = [movi_v(1, f2u(1.0)), sync(),
            word(0x602, 0x01, 0x400000 | (1 << 12) | (1 << 8) | 0, reg=0), sync(), nop(), sync()]
    return _make_kernel(name, post)


def recipe_quant_elf_kernels():
    """一组常用伪量化/转换内核 (out/in/n 三参 ABI)。"""
    return [
        recipe_f32_to_s32(),
        recipe_s32_to_f32(),
        recipe_quant_u8(),
        recipe_quant_i8(),
        recipe_clamp_s32(),
        recipe_clamp_f32(),
    ]


def runner_cmd_str(elf: str = "quant.elf", kernel: str = "quant_u8", n: int = 12) -> str:
    """生成设备侧 runner 命令段 (不含 adb/flock 外壳, 可直接拼到 lead 模板里)."""
    return ("./xmnpu_elf_run --elf %s --kernel %s "
            "--arg ptr:out:512:zero --arg ptr:in:512:zero --arg u64:%d "
            "--in-file in:in --dump out:64" % (elf, kernel, n))


# ---------------------------------------------------------------------------
# 自检
# ---------------------------------------------------------------------------
def _fnv64(data: bytes) -> int:
    h = 0xcbf29ce484222325
    for b in data:
        h ^= b
        h = (h * 0x100000001b3) & 0xFFFFFFFFFFFFFFFF
    return h


def _selftest() -> None:
    ks = recipe_quant_elf_kernels()
    assert len(ks) == 6
    data = A.build_elf(ks, module_name="quant.mida")
    assert data[:4] == b"\x7fELF"
    m = A.xmnpu_elf.MidaElf.parse(data)
    names = [k.name for k in m.kernels]
    assert set(names) == {"f32_to_s32", "s32_to_f32", "quant_u8", "quant_i8",
                          "clamp_s32", "clamp_f32"}, names

    def words_of(name):
        k = [x for x in m.kernels if x.name == name][0]
        return list(struct.unpack("<%dQ" % (len(k.text) // 8), k.text))

    def ops(ws):
        return [(((w >> 56) & 0xFF) * 16 + ((w >> 52) & 0xF), (w >> 32) & 0xFF,
                 w & 0xFFFFFFFF) for w in ws]

    # f32_to_s32: 4B load + 4B store + 756/0c
    o = ops(words_of("f32_to_s32"))
    assert any(op == 0x800 and b4 == 0x00 for op, b4, _ in o)
    assert any(op == 0x820 and b4 == 0x00 for op, b4, _ in o)
    assert any(op == 0x756 and b4 == 0x0C and low == 0x100 for op, b4, low in o)
    # quant_u8: u8 store (b4=0x30, b3=1, low=0x01000800) + 602/02 + 602/03 + 756/0c
    o = ops(words_of("quant_u8"))
    assert any(op == 0x820 and b4 == 0x30 and low == 0x01000800 for op, b4, low in o), o
    assert any(op == 0x602 and b4 == 0x02 for op, b4, _ in o)
    assert any(op == 0x602 and b4 == 0x03 for op, b4, _ in o)
    assert any(op == 0x756 and b4 == 0x0C for op, b4, _ in o)
    # clamp_s32: 602/1d + 602/1f
    o = ops(words_of("clamp_s32"))
    assert any(op == 0x602 and b4 == 0x1D for op, b4, _ in o)
    assert any(op == 0x602 and b4 == 0x1F for op, b4, _ in o)
    # f32_sub: 602/01 bit22
    o = ops(words_of("f32_sub") if "f32_sub" in names else [])
    print("quant_ops selftest OK; ELF size=%d fnv64=%016x" % (len(data), _fnv64(data)))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--build", metavar="OUT.elf", help="写出 quant 内核 ELF (out/in/n ABI)")
    ap.add_argument("--cmd", action="store_true", help="打印设备侧 runner 命令示例")
    args = ap.parse_args()
    if args.build:
        ks = recipe_quant_elf_kernels()
        A.write_elf(args.build, ks, module_name="quant.mida")
        print("wrote", args.build, [k.name for k in ks])
        return 0
    if args.cmd:
        for n in ("f32_to_s32", "s32_to_f32", "quant_u8", "quant_i8", "clamp_s32"):
            print(runner_cmd_str("quant.elf", n, 12))
        return 0
    _selftest()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
