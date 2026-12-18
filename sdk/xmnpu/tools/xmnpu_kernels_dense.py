#!/usr/bin/env python3
"""xmnpu 稠密 tile 转换内核（kc-dense-cvt；2026-12-18）.

以 stock `DemoAddKernel`（`artifacts/mac-analysis/kernels/elf22_DemoAddKernel.elf`，
112 个 8B word）为模板，仅替换循环体 word 55..67（原 13 word），生成 6 个
512-lane TMA tile 稠密转换内核；同时把 `.k_abi.vreg` 提到 16（原 3），以便
转换指令使用 v0..v2 工作寄存器（真机 probe56 t2 已验证 vreg=16 兼容）：

    DenseF16ToF32Kernel  f16 -> f32   (758/02)
    DenseS8ToF32Kernel   s8  -> f32   (758/09)
    DenseU8ToF32Kernel   u8  -> f32   (758/08)
    DenseS8ToF16Kernel   s8  -> f16   (758/09 -> 744/0c)
    DenseU8ToF16Kernel   u8  -> f16   (758/08 -> 744/0c)
    DenseF32ToF16Kernel  f32 -> f16   (744/0c)

ELF 固定 6 个 inline 参数（与 DemoAddKernel 相同）：
    slot 0,2,4 : 3 个 TMA 描述符（A=输入, B=未用的同宽 dummy, C=输出）
    slot 6,7,8 : 3 个 u32（不使用，传 0）
输出/输入 buffer 大小 = R*512*元素字节（R=ceil(len/512)，block=512, dispatch=R,
shared=0x20000, traversal=0）；多行走 DemoAdd 的 TMA p1={512,1,1},
p2={512,R,1,1}, p3={512,1,1,1} 约定。

指令配方（全部真机逐字节验证；详见 notes/xmnpu-dense-cvt.md）:
  * 窗口偏移生成: 602/33 dst=v0 srcA=0 mode=1 srcB=vK，vK=MOVI_V(dtype 码):
        dtype 码 f32=2, f16=1, u8=0; 生成 per-lane 字节偏移 ramp
        code0 -> [0,1,2,...] (1B), code1 -> [0,2,4,...] (2B), code2 -> [0,4,8,...] (4B)
  * a00 T=0 从 TMA tile 载入: b4=width 类 (50=2B, 30=1B), b3=elem bytes
        f16: 0xa00 b4=50 b3=02 low=0x02100000
        s8/u8: 0xa00 b4=30 b3=01 low=0x01100000
  * CVT: 758 b4=02 f16->f32 / 09 s8->f32 / 08 u8->f32; 744 b4=0c f32->f16
  * 输出偏移: low=T(窗口 vreg) 的 a20 存到 TMA C；需 v0 偏移匹配输出元素宽度
        f32: [0,4,8...]+0x4000 (0x4000 = f32 tile 512 元素字节数 2048?)
        实际 0x4000 是 f32 tile 的 DSMEM 窗口基址偏移；f16/s8/u8 通过
        602/14(v0 += v0) 倍增偏移得到对应输出宽度 (+0x4000)
  * 结尾同步: SYNC7 (d60/01 b5l=7) + SYNC3 (d60/02 b5l=3)；load 后 SYNC_TMA
    (d60/01 b5l=4)。注意 body 内不能用 A.sync() 代替 SYNC_TMA（b5l=1 不触发
    TMA 完成语义，probe55/56 的坑）。

用法:
  python3 tools/xmnpu_kernels_dense.py --selftest
  python3 tools/xmnpu_kernels_dense.py --build
"""
import argparse
import os
import struct
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import xmnpu_asm as A

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ELF_DIR = os.path.join(ROOT, "artifacts", "xmnpu", "kernels")
ELF_NAME = "dense_cvt.elf"
ELF_PATH = os.path.join(ELF_DIR, ELF_NAME)

BODY_START = 55
BODY_END = 68
TEMPLATE_WORDS = 112

DEMO_ADD_STOCK_WORDS = [
    0x70001F100000000C,  # 0
    0x70200F0200000FFF,
    0x6020013000000101,
    0xD2009F010000000C,
    0x70202F0100000009,
    0x4C201F0009002101,
    0x60201F3100001100,
    0x70202F0200000000,
    0x60209F2000002101,  # 8
    0xD200AF00000000F7,
    0xD000B0200000900A,
    0xD20F7F000000000B,
    0xD44F7F0200000026,
    0xD0006F070040600E,
    0xC0010F5000000800,
    0xC0000F2000020800,
    0xD2001F0100000010,  # 16
    0xD001AF2300001006,
    0xD2006F0100000008,
    0xD600010200000000,
    0xD000BF2300006000,
    0xD200CF01000000FF,
    0xD0000F200000C000,
    0xD0000F210000B000,
    0xD200BF0100001000,  # 24
    0x70201F0100000000,
    0x70202F0100000016,
    0x50201F000B002101,
    0x70218F0400000101,
    0xD2019F0000000017,
    0xD201BF0100000000,
    0xD201CF000000001B,
    0xD201DF000000001B,  # 32
    0xD201EF000000001B,
    0xF00000000001B010,
    0xD0000F070040700E,
    0xC0010F5000000802,
    0xC0002F2000020802,
    0xD001AF2300001000,
    0xD600010200000000,
    0xD0000F2300006002,  # 40
    0xD0001F200000C002,
    0xD0000F2100000001,
    0x70201F0100000000,
    0x70202F0100000016,
    0x50201F000B002101,
    0x70218F0400000101,
    0xD2019F0000000017,
    0xD2000F0100002000,  # 48
    0xF000000000000010,
    0xD00F7F210000A0F7,
    0xD600030000000000,
    0xD600030200000000,
    0xD600070100000000,
    0xD4C00F0600000000,
    0x70201F0200000002,
    0x60200F3300001100,  # 56
    0xA000100004100000,
    0x70202F0200002000,
    0x60202F1400002100,
    0xA000200004102000,
    0xD600040100000000,
    0x60201F0100002101,
    0x70202F0200004000,
    0x60200F3100002100,  # 64
    0xA200100004100000,
    0xD600070100000000,
    0xD600030200000000,
    0xD4C00F0600000000,
    0xD2000F00000000F7,
    0xD0001F2000009000,
    0xD20F7F0000000001,
    0xD44F7F0200000018,  # 72
    0xD0001F070040800E,
    0xC0006F5000000804,
    0xC0002F2000020804,
    0xD2003F0100000010,
    0xD0010F2300003001,
    0xD2001F0100000008,
    0xD600010200000000,
    0xD0001F2300001002,  # 80
    0xD2003F01000000FF,
    0xD0002F2000003002,
    0xD0001F2100001002,
    0xD2002F0100001000,
    0x70200F0100000001,
    0x70201F010000000C,
    0x50200F0002001100,
    0x7020EF0400000100,  # 88
    0xD200FF000000000D,
    0xD2011F0100000000,
    0xD2012F0000000011,
    0xD2013F0000000011,
    0xD2014F0000000011,
    0xD2001F0100004000,
    0xF100000000001006,
    0xD00F7F21000000F7,  # 96
    0xD400000100000000,
    0xD400000000000000,
    0xD400000000000000,
    0xD400000000000000,
    0xD400000000000000,
    0xD400000000000000,
    0xD400000000000000,
    0xD400000000000000,  # 104
    0xD400000000000000,
    0xD400000000000000,
    0xD400000000000000,
    0xD400000000000000,
    0xD400000000000000,
    0xD400000000000000,
    0xD400000000000000,
]

# TMA body 同步（真机 probe57/64 验证；不要换成 A.sync()=b5l=1）
SYNC_TMA = A.word(0xD60, 0x01, 0, reg=0, b5l=4)
SYNC7 = A.word(0xD60, 0x01, 0, reg=0, b5l=7)
SYNC3 = A.word(0xD60, 0x02, 0, reg=0, b5l=3)

# DemoAddKernel 元数据（vreg 提到 16）
ABI = A.make_abi(32, 16, 128, control_raw=0x2630, mode_raw=0x18)
INFO = struct.pack("<III", 0, 0, 7)
ARG = A.make_arg_raw([0x300, 0x302, 0x304, 0x206, 0x207, 0x208])


def _body_f16_f32():
    """f16 tile -> f32 tile (probe52 t52d 配方 + 先清 v2=0)."""
    return [
        A.movi_v(1, 1),                                   # v1 = dtype 码 1 (f16)
        A.word(0x602, 0x33, 0x1100, reg=0),               # v0 = ramp2 [0,2,4..]
        A.word(0xA00, 0x50, 0x02100000, reg=1, b5l=0),    # T=0 load A(f16) -> v1
        SYNC_TMA,
        A.movi_v(2, 0),                                   # v2 = 0 (供 OR 拷贝)
        A.word(0x602, 0x31, 0x1102, reg=2),               # v2 = v2 | v1
        A.word(0x602, 0x14, 0x0100, reg=0),               # v0 = 2i + 2i = 4i
        A.word(0x758, 0x02, 0x0102, reg=2),               # v2 = f32(f16) 逐 lane
        A.movi_v(1, 0x4000),                              # v1 = 0x4000 (基址)
        A.word(0x602, 0x14, 0x1100, reg=0),               # v0 = 4i + 0x4000
        A.nop(),
        A.word(0xA20, 0x00, 0x04100000, reg=2, b5l=0),    # T=0 store C(f32) <- v2
        SYNC7,
        SYNC3,
    ]


def _body_i8_to_f32(cvt_b4):
    """s8/u8 tile -> f32 tile (probe64 s8_f32_double2 配方)."""
    return [
        A.movi_v(1, 0),                                   # v1 = dtype 码 0 (1B)
        A.word(0x602, 0x33, 0x1100, reg=0),               # v0 = ramp1 [0,1,2..]
        A.word(0xA00, 0x30, 0x01100000, reg=1, b5l=0),    # T=0 load A(1B) -> v1
        SYNC_TMA,
        A.word(0x758, cvt_b4, 0x0101, reg=1),             # v1 = f32(i8/u8)
        A.sync(),                                         # CVT 后同步
        A.word(0x602, 0x14, 0x0100, reg=0),               # v0 = i + i = 2i
        A.word(0x602, 0x14, 0x0100, reg=0),               # v0 = 4i
        A.movi_v(2, 0x4000),
        A.word(0x602, 0x14, 0x2100, reg=0),               # v0 = 4i + 0x4000
        A.word(0xA20, 0x00, 0x04100000, reg=1, b5l=0),    # T=0 store C(f32) <- v1
        SYNC7,
        SYNC3,
    ]


def _body_i8_to_f16(cvt_b4):
    """s8/u8 tile -> f16 tile (probe64 i8_f16 配方: CVT->f32 再 744/0c->f16)."""
    return [
        A.movi_v(1, 0),
        A.word(0x602, 0x33, 0x1100, reg=0),               # v0 = ramp1
        A.word(0xA00, 0x30, 0x01100000, reg=1, b5l=0),    # load A(1B) -> v1
        SYNC_TMA,
        A.word(0x758, cvt_b4, 0x0101, reg=1),             # i8/u8 -> f32 (in place)
        A.word(0x744, 0x0C, 0x0101, reg=1),               # f32 -> f16 low16
        A.sync(),
        A.word(0x602, 0x14, 0x0100, reg=0),               # v0 = 2i
        A.movi_v(2, 0x4000),
        A.word(0x602, 0x14, 0x2100, reg=0),               # v0 = 2i + 0x4000
        A.word(0xA20, 0x50, 0x02100000, reg=1, b5l=0),    # store C(f16) <- v1
        SYNC7,
        SYNC3,
    ]


def _body_f32_to_f16():
    """f32 tile -> f16 tile (dense f32 lane -> 744/0c -> f16 store).

    602/33 is a per-lane left shift of v0 by the dtype code in v1:
    v0 starts as i (prologue) -> code 1 => 2i (f16 store ramp); shift once more
    => 4i (f32 load ramp).  The store ramp 2i is saved in v3 before the second
    shift (v0 <<= 1), then restored into v0 after the CVT.
    """
    return [
        A.movi_v(1, 1),                                   # v1 = dtype 码 1 (f16)
        A.word(0x602, 0x33, 0x1100, reg=0),               # v0 = 2i (store ramp)
        A.movi_v(3, 0),                                   # v3 = 0
        A.sync(),
        A.word(0x602, 0x31, 0x0103, reg=3),               # v3 = v0 = 2i (save ramp)
        A.movi_v(1, 1),                                   # v1 = dtype 码 1
        A.sync(),
        A.word(0x602, 0x33, 0x1100, reg=0),               # v0 = 4i (shift again)
        A.word(0xA00, 0x00, 0x04100000, reg=1, b5l=0),    # T=0 load A(f32) -> v1
        SYNC_TMA,
        A.word(0x744, 0x0C, 0x0101, reg=1),               # v1 = f16(f32) low16 (RNE)
        A.sync(),
        A.movi_v(2, 0),                                   # v2 = 0
        A.sync(),
        A.word(0x602, 0x30, 0x2100, reg=0),               # v0 = v0 & 0 = 0
        A.word(0x602, 0x31, 0x3100, reg=0),               # v0 = 0 | v3 = 2i
        A.movi_v(2, 0x4000),                              # v2 = store 基址
        A.sync(),
        A.word(0x602, 0x14, 0x2100, reg=0),               # v0 = 2i + 0x4000
        A.word(0xA20, 0x50, 0x02100000, reg=1, b5l=0),    # T=0 store C(f16) <- v1
        SYNC7,
        SYNC3,
    ]


KERNELS = {
    "DenseF16ToF32Kernel": dict(body=_body_f16_f32, in_kind="f16", out_kind="f32",
                                in_elem=2, out_elem=4, in_fmt=2, out_fmt=3),
    "DenseS8ToF32Kernel": dict(body=lambda: _body_i8_to_f32(0x09), in_kind="i8",
                               out_kind="f32", in_elem=1, out_elem=4, in_fmt=1, out_fmt=3),
    "DenseU8ToF32Kernel": dict(body=lambda: _body_i8_to_f32(0x08), in_kind="u8",
                               out_kind="f32", in_elem=1, out_elem=4, in_fmt=1, out_fmt=3),
    "DenseS8ToF16Kernel": dict(body=lambda: _body_i8_to_f16(0x09), in_kind="i8",
                               out_kind="f16", in_elem=1, out_elem=2, in_fmt=1, out_fmt=2),
    "DenseU8ToF16Kernel": dict(body=lambda: _body_i8_to_f16(0x08), in_kind="u8",
                               out_kind="f16", in_elem=1, out_elem=2, in_fmt=1, out_fmt=2),
    "DenseF32ToF16Kernel": dict(body=_body_f32_to_f16, in_kind="f32", out_kind="f16",
                                in_elem=4, out_elem=2, in_fmt=3, out_fmt=2),
}
KERNEL_ORDER = ["DenseF16ToF32Kernel", "DenseS8ToF32Kernel", "DenseU8ToF32Kernel",
                "DenseS8ToF16Kernel", "DenseU8ToF16Kernel", "DenseF32ToF16Kernel"]


def kernel_words(name):
    """返回该内核的 64-bit word 列表（128B 对齐填充 NOP）."""
    k = KERNELS[name]
    body = k["body"]()
    ws = list(DEMO_ADD_STOCK_WORDS[:BODY_START]) + body + list(DEMO_ADD_STOCK_WORDS[BODY_END:])
    while len(ws) % 16:
        ws.append(A.nop())
    return ws


def kernel_text(name):
    return b"".join(struct.pack("<Q", w) for w in kernel_words(name))


def make_kernel_defs():
    return [A.KernelDef(name=n, text=kernel_text(n), abi=ABI, info=INFO, arg=ARG)
            for n in KERNEL_ORDER]


def build_elf_bytes():
    return A.build_elf(make_kernel_defs(), module_name="dense_cvt_kernel.mida")


def write_elf(path=None):
    path = path or ELF_PATH
    data = build_elf_bytes()
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "wb") as f:
        f.write(data)
    return path, data


def _selftest():
    import xmnpu_elf
    assert len(DEMO_ADD_STOCK_WORDS) == TEMPLATE_WORDS
    for name in KERNEL_ORDER:
        ws = kernel_words(name)
        assert len(ws) * 8 % 128 == 0, name
        assert 112 <= len(ws) <= 128, (name, len(ws))
    data = build_elf_bytes()
    m = xmnpu_elf.MidaElf.parse(data)
    names = [k.name for k in m.kernels]
    assert names == KERNEL_ORDER, names
    for k in m.kernels:
        assert k.info == INFO and k.arg == ARG and k.abi == ABI, k.name
        assert len(k.text) in (896, 1024), (k.name, len(k.text))
        ws = struct.unpack("<%dQ" % (len(k.text) // 8), k.text)
        assert list(ws[:BODY_START]) == list(DEMO_ADD_STOCK_WORDS[:BODY_START])
    print("xmnpu_kernels_dense selftest: OK (%d kernels, ELF %d B, md5 %s)" % (
        len(KERNEL_ORDER), len(data),
        __import__("hashlib").md5(data).hexdigest()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--dump", help="dump kernel words by name")
    a = ap.parse_args()
    if a.list:
        for n in KERNEL_ORDER:
            k = KERNELS[n]
            print("%-22s %s -> %s  (%d words)" % (n, k["in_kind"], k["out_kind"], len(kernel_words(n))))
    if a.dump:
        for i, w in enumerate(kernel_words(a.dump)):
            print("%3d 0x%016X" % (i, w))
    if a.selftest or (not a.build and not a.list and not a.dump):
        _selftest()
    if a.build:
        path, data = write_elf()
        import hashlib
        print("wrote %s (%d B, md5 %s)" % (path, len(data), hashlib.md5(data).hexdigest()))


if __name__ == "__main__":
    main()
