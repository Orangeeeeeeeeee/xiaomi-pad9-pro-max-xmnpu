#!/usr/bin/env python3
"""xmnpu 2x2 phase 抽取/交错写回 tile 内核 (kc-phase-io, 2026-12-18).

以 stock `DemoAddKernel` 模板 (见 tools/xmnpu_kernels_dense.py) 为底，替换
body (word 55..67)，按 (方向, W, C) 编译期特化生成 512-lane 稠密 f16 内核：

  * deinterleave / phase-extract (NHWC [H,W,C] -> 4 个相位平面 [4][H/2][W/2][C]):
        PhaseDeintF16_W{W}_C{C}Kernel
  * interleave (4 相位 -> [H,W,C]):
        PhaseIntF16_W{W}_C{C}Kernel

块 (block) 对应"行对" y2 = y/2 (H2=H/2 个 block，dispatch=H2)；每个 block 的
TMA 窗口搬运整个行对 (box dim0 = 2*W*C 个 f16 <= 2048 元素 = 8KB 窗口上限，
因此要求 W*C <= 2048；H 任意偶数，仅通过 dispatch/描述符给出，内核 body 与 H 无关)。
当 Rrow = (W/2)*C > 512 时每个相位分 ceil(Rrow/512) 个 chunk (最多 2 个)。

核心映射 (详见 notes/xmnpu-phase-kernels.md):
  相位 p = py*2 + px (py∈{0,1} 行对内行号, px∈{0,1} 列奇偶)
  base_p = py*W*C + px*C
  对相位内元素 t = x2*C + c (x2∈[0,W/2), c∈[0,C)):
      pattern(t) = t + C*floor(t/C)      (t 标记的像素内列号 c -> 2*C*x2 + c)
      行对内输入/输出线性索引 = base_p + pattern(t)
  * deint: A窗口(行对线性, 基址0x0000) 偏移 = 2*pattern(t)；
           C窗口(相位平面 [p][t] 线性, 基址0x4000) 偏移 = 0x4000 + 2*(p*Rrow + t)
  * int  : A窗口(相位平面 [p][t], 基址0x0000) 偏移 = 2*(p*Rrow + t)；
           C窗口(行对线性, 基址0x4000) 偏移 = 0x4000 + 2*(base_p + pattern(t))
  floor(t/C) 用 f32 RNE 技巧: q = RNE(t*(1/C) - 0.5 + eps), eps=0.25/C；
  指令序列: 602/33(ramp) -> 602/14(+t0) -> 758/0b(int->f32) -> 602/00(*invC)
            -> 602/01(+const) -> 756/0c(f32->s32 RNE) -> 602/0e(*C)
            -> 602/14(v0=t+C*q) -> 602/14(v0*=2) -> 602/14(+byte base)
  TMA load/store 用 a00/a20 b4=0x50 b3=02 low=0x02100000 (f16, T=0 即偏移向量 v0,
  数据 v2)；load 后 / store 前用 SYNC_TMA (0xd60/01 b5l=4，实测)，结尾 SYNC7/SYNC3。

ABI (与 DemoAdd/dense 相同):
  sreg=32 (实际只用 s0), vreg=16, dsmem=128; control=0x2630 mode=0x18; info=[0,0,7]
  .k_arg: 6 个 inline 参数 = 3 TMA 描述符 (A=in gid0, B=dummy gid1, C=out gid2) + 3 u32=0
  (注意 602/33 的 dtype 码寄存器固定用 v1=0 -> 1 字节 ramp；v2=数据；v3=1/C；v4=-0.5+eps；
   v5=C；v8/v9 计算中间；v7=t0 常量；v10/v11 字节基址常量。)

用法:
  python3 tools/xmnpu_kernels_phase.py --selftest
  python3 tools/xmnpu_kernels_phase.py --dump int:64,16
"""
import argparse
import hashlib
import os
import struct
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import xmnpu_asm as A  # noqa: E402
import xmnpu_kernels_dense as KD  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ELF_DIR = os.path.join(ROOT, "artifacts", "xmnpu", "kernels")

TEMPLATE_WORDS = KD.DEMO_ADD_STOCK_WORDS
BODY_START = KD.BODY_START   # 55
BODY_END = KD.BODY_END       # 68
TILE = 512

ABI = KD.ABI
INFO = KD.INFO
ARG = KD.ARG

SYNC_TMA = KD.SYNC_TMA
SYNC7 = KD.SYNC7
SYNC3 = KD.SYNC3

LOAD_F16 = A.word(0xA00, 0x50, 0x02100000, reg=2, b5l=0)
STORE_F16 = A.word(0xA20, 0x50, 0x02100000, reg=2, b5l=0)

# 2026-12-18: 真机发现 602/33 的 ramp 生成在 body 里**只有第一次调用有效**
# (后续调用不重写 v0; probe60/61/62 已多次复现)。因此本内核在 body 开头只调用
# 一次 602/33 (v0 = ramp l), 立刻 OR 复制到 v12 保存; 之后所有需要 ramp 的地方
# 都用 602/31 (per-lane OR) 自复制 v12->dst / 或 602/14 自加来派生。
RAMP_REG = 12


def ramp_copy(reg):
    """v[reg] = v12 (保存的 l ramp) via 602/31 OR(v12, v12)."""
    return A.word(0x602, 0x31, (RAMP_REG << 12) | 0x100 | RAMP_REG, reg=reg)


def ramp_save():
    """v12 = v0 (首次 602/33 生成的 ramp) via 602/31 OR(v0, v0)."""
    return A.word(0x602, 0x31, 0x0100, reg=RAMP_REG)


def _f32_bits(v):
    return struct.unpack("<I", struct.pack("<f", v))[0]


def kernel_name(dirn, W, C):
    tag = "Deint" if dirn == "deint" else "Int"
    return "Phase%sF16_W%d_C%dKernel" % (tag, W, C)


def check_shape(dirn, W, C):
    if dirn not in ("deint", "int"):
        raise ValueError("bad phase dir %r" % dirn)
    if W < 2 or W % 2 or C < 1:
        raise ValueError("phase %s: require even W>=2 and C>=1, got W=%d C=%d" % (dirn, W, C))
    if W * C > 2048:
        raise ValueError("phase %s: W*C=%d > 2048 (row-pair box 2*W*C f16 exceeds 8KB TMA window)" % (dirn, W * C))
    Rrow = (W // 2) * C
    return Rrow


def pattern_words(t0, byte_base):
    """v0 = 2*pattern(l+t0) + byte_base (逐 lane)."""
    ws = [ramp_copy(0)]                              # v0 = l (保存 ramp)
    if t0:
        ws.append(A.word(0x602, 0x14, 0x7100, reg=0))  # v0 = l + t0 (v7=t0)
    ws += [
        A.word(0x758, 0x0B, 0x0100, reg=8),            # v8 = f32(v0)
        A.word(0x602, 0x00, 0x3108, reg=8),            # v8 = v8 * v3 (1/C)
        A.word(0x602, 0x01, 0x4108, reg=8),            # v8 = v8 + v4 (-0.5+eps)
        A.word(0x756, 0x0C, 0x0108, reg=9),            # v9 = s32(RNE(v8)) = floor(t/C)
        A.word(0x602, 0x0E, 0x5109, reg=9),            # v9 = q * v5 (C)
        A.word(0x602, 0x14, 0x9100, reg=0),            # v0 = t + C*q = pattern
        A.word(0x602, 0x14, 0x0100, reg=0),            # v0 = 2*pattern (f16 bytes)
    ]
    if byte_base:
        ws += [A.movi_v(10, byte_base),
               A.word(0x602, 0x14, 0xA100, reg=0)]     # v0 += byte_base
    return ws


def linear_words(t0, byte_base):
    """v0 = 2*(l+t0) + byte_base (逐 lane)."""
    ws = [ramp_copy(0)]                              # v0 = l (保存 ramp)
    if t0:
        ws.append(A.word(0x602, 0x14, 0x7100, reg=0))  # v0 = l + t0
    ws.append(A.word(0x602, 0x14, 0x0100, reg=0))      # v0 = 2*l (or 2*(l+t0))
    if byte_base:
        ws += [A.movi_v(11, byte_base),
               A.word(0x602, 0x14, 0xB100, reg=0)]     # v0 += byte_base
    return ws


def mask_words(r, scratch, window_end):
    """把无效 lane (l >= r) 的窗口偏移 v0 重定向到 scratch 区.

    r = 本次 chunk 的有效 lane 数 (1..511), m = 512 - r 个无效 lane.
    有效 lane: mask=0 -> v0 不变; 无效 lane: v0 = scratch + 2*(l - r).
    要求 scratch + 2*m <= window_end (不越出该 arg 的 8KB TMA 窗口).
    用途:
      * C 侧 (int 的 C 行对 / deint 的 C 相位平面): scratch = 0x4000 + 8*Rrow,
        window_end = 0x6000 (box 拷贝区之外, 不污染输出).
      * deint A 侧: 无效 lane 的 pattern(l) 可能使 A 偏移 > 8KB 窗口,
        用 scratch = 0x2000 - 2*m, window_end = 0x2000 (box 之外的窗口尾部).
    使用 f32 RNE 生成 mask (v14): l<r -> 0, l>=r -> 1;
    602/1a int sub 取 srcA-srcB (kc-isa2 §10 int SUB 10-20=-10, 已真机确认).
    """
    m = 512 - r
    assert 1 <= m < 512
    assert scratch >= 0 and scratch + 2 * m <= window_end, (r, scratch, m, window_end)
    c_mask = _f32_bits(-float(r) + 0.5 + 1e-3)
    off_const = scratch - 2 * r
    assert off_const >= 0
    return [
        # v14 = mask 0/1: RNE(f32(l) + (-r + 0.5 + eps)) clamped [0,1]
        ramp_copy(14),                                 # v14 = l
        A.word(0x758, 0x0B, 0x010E, reg=14),          # v14 = f32(l)
        A.movi_v(15, c_mask),                          # v15 = -r+0.5+eps (f32)
        A.word(0x602, 0x01, 0xF10E, reg=14),          # v14 = f32 add
        A.word(0x756, 0x0C, 0x010E, reg=14),          # v14 = s32 RNE
        A.movi_v(15, 1),
        A.word(0x602, 0x1D, 0xF10E, reg=14),          # s32 min(v14, 1)
        A.movi_v(15, 0),
        A.word(0x602, 0x1F, 0xF10E, reg=14),          # s32 max(v14, 0) -> m
        # v13 = target = 2*l + (scratch - 2*r)
        ramp_copy(13),                                 # v13 = l
        A.word(0x602, 0x14, 0xD10D, reg=13),          # v13 = 2*l
        A.movi_v(15, off_const),
        A.word(0x602, 0x14, 0xF10D, reg=13),          # v13 = 2*l + off_const
        # v15 = m*target; v14 = m*v0; v15 = v15 - v14; v0 = v0 + v15
        A.word(0x602, 0x0E, 0xD10E, reg=15),          # v15 = v14 * v13
        A.word(0x602, 0x0E, 0x010E, reg=14),          # v14 = v14 * v0
        A.word(0x602, 0x1A, 0xE10F, reg=15),          # v15 = v15 - v14
        A.word(0x602, 0x14, 0xF100, reg=0),           # v0 = v0 + v15
    ]


def body_words(dirn, W, C):
    """生成该 (dirn,W,C) 的内核 body (插入原 word 55..67 位置)."""
    Rrow = check_shape(dirn, W, C)
    out = [
        A.movi_v(1, 0),                                      # 602/33 dtype 码 0 -> ramp1 (1B)
        A.word(0x602, 0x33, 0x1100, reg=0),                  # v0 = l (全内核唯一一次 ramp 生成)
        A.sync(),                                            # 等 ramp 写回
        ramp_save(),                                         # v12 = ramp (供后续各 phase/chunk 复用)
        A.movi_v(3, _f32_bits(1.0 / C)),                     # v3 = 1/C
        A.movi_v(4, _f32_bits(-0.5 + 0.25 / C)),             # v4 = -0.5 + eps
        A.movi_v(5, C),                                      # v5 = C
    ]
    chunks = list(range(0, Rrow, TILE))
    for p in range(4):
        base_p = (p // 2) * W * C + (p % 2) * C
        for ci, t0 in enumerate(chunks):
            if t0:
                out.append(A.movi_v(7, t0))                  # v7 = t0 (窗口内偏移)
            r = min(TILE, Rrow - t0)
            m = TILE - r
            if dirn == "deint":
                out += pattern_words(t0, 2 * base_p)          # A 窗口: 行对内索引
                if m:
                    # 无效 lane 的 pattern 可能越出 8KB A 窗口 -> 重定向到窗口尾
                    out += mask_words(r, 0x2000 - 2 * m, 0x2000)
                out += [LOAD_F16, SYNC_TMA]
                out += linear_words(t0, 0x4000 + 2 * (p * Rrow))  # C 窗口: [p][t] (t0 已在 linear_words 内加)
            else:
                out += linear_words(t0, 2 * (p * Rrow))  # A 窗口: [p][t] (t0 已在 linear_words 内加)
                out += [LOAD_F16, SYNC_TMA]
                out += pattern_words(t0, 0x4000 + 2 * base_p)  # C 窗口: 行对内索引
            if m:
                out += mask_words(r, 0x4000 + 8 * Rrow, 0x6000)  # 无效 lane -> C 窗口 scratch
            out += [A.nop(), STORE_F16]
            if not (p == 3 and ci == len(chunks) - 1):
                out.append(A.sync())                         # store 后屏障, 再复用 v0/v2
    out += [SYNC7, SYNC3]
    return out


def kernel_words(dirn, W, C):
    body = body_words(dirn, W, C)
    ws = list(TEMPLATE_WORDS[:BODY_START]) + body + list(TEMPLATE_WORDS[BODY_END:])
    while len(ws) % 16:
        ws.append(A.nop())
    return ws


def kernel_text(dirn, W, C):
    return b"".join(struct.pack("<Q", w) for w in kernel_words(dirn, W, C))


def make_kernel_defs(cfgs):
    """cfgs: iterable of dict(dir=..., W=..., C=...) (可重复, 自动去重)."""
    seen = {}
    for c in cfgs:
        key = (c["dir"], int(c["W"]), int(c["C"]))
        seen[key] = c
    defs = []
    for (dirn, W, C) in sorted(seen):
        defs.append(A.KernelDef(name=kernel_name(dirn, W, C),
                                text=kernel_text(dirn, W, C), abi=ABI, info=INFO, arg=ARG))
    return defs


def build_elf_bytes(cfgs, module_name="phase_kernel.mida"):
    defs = make_kernel_defs(cfgs)
    if not defs:
        raise ValueError("no phase configs")
    return A.build_elf(defs, module_name=module_name)


def _selftest():
    import xmnpu_elf
    assert len(TEMPLATE_WORDS) == 112
    for cfgs in ([dict(dir="deint", W=64, C=16)],
                 [dict(dir="int", W=64, C=16), dict(dir="deint", W=24, C=5),
                  dict(dir="int", W=2, C=1024), dict(dir="deint", W=4, C=512)]):
        data = build_elf_bytes(cfgs)
        m = xmnpu_elf.MidaElf.parse(data)
        want = [kernel_name(*t) for t in sorted((c["dir"], c["W"], c["C"]) for c in cfgs)]
        assert [k.name for k in m.kernels] == want, ([k.name for k in m.kernels], want)
        for c, k in zip(sorted(cfgs, key=lambda c: (c["W"], c["C"], c["dir"])), m.kernels):
            pass
        byname = {kernel_name(c["dir"], c["W"], c["C"]): c for c in cfgs}
        for k in m.kernels:
            assert k.info == INFO and k.arg == ARG and k.abi == ABI
            c = byname[k.name]
            body = body_words(c["dir"], c["W"], c["C"])
            ws = struct.unpack("<%dQ" % (len(k.text) // 8), k.text)
            assert len(ws) % 16 == 0
            assert list(ws[:BODY_START]) == list(TEMPLATE_WORDS[:BODY_START])
            epi = list(TEMPLATE_WORDS[BODY_END:])
            tail = list(ws[BODY_START + len(body):BODY_START + len(body) + len(epi)])
            assert tail == epi, k.name
            rest = ws[BODY_START + len(body) + len(epi):]
            assert all(w == A.nop() for w in rest), k.name
    print("xmnpu_kernels_phase selftest: OK (%d template words, body chunks ok)" % len(TEMPLATE_WORDS))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--dump", help="dir:W,C  e.g. int:64,16")
    ap.add_argument("--build", help="dir:W,C[,dir:W,C...] -> ELF path")
    a = ap.parse_args()
    if a.selftest or (not a.dump and not a.build):
        _selftest()
    if a.dump:
        dirn, dims = a.dump.split(":")
        W, C = [int(x) for x in dims.split(",")]
        for i, w in enumerate(kernel_words(dirn, W, C)):
            print("%3d 0x%016X" % (i, w))
    if a.build:
        # 形式: --build int:W:C,deint:W:C
        cfgs = []
        for item in a.build.split(","):
            if not item:
                continue
            p = item.split(":")
            if len(p) != 3:
                raise SystemExit("bad --build spec %r (want dir:W:C,...)" % item)
            cfgs.append(dict(dir=p[0], W=int(p[1]), C=int(p[2])))
        data = build_elf_bytes(cfgs)
        os.makedirs(ELF_DIR, exist_ok=True)
        hp = hashlib.md5(repr(sorted((c["dir"], c["W"], c["C"]) for c in cfgs)).encode()).hexdigest()[:8]
        path = os.path.join(ELF_DIR, "phase_%s.elf" % hp)
        open(path, "wb").write(data)
        print("wrote %s (%d B, md5 %s)" % (path, len(data), hashlib.md5(data).hexdigest()))


if __name__ == "__main__":
    main()
