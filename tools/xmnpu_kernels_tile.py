#!/usr/bin/env python3
"""xmnpu 向量/tile 内核构建器（kc-tiler；2026-12-17 更新：多 block + sub/mul 修正）.

做法：以 stock `DemoAddKernel`（`artifacts/mac-analysis/kernels/elf22_DemoAddKernel.elf`，
`.k_text.DemoAddKernel` 共 112 个 8B word）为模板，**仅改 .k_text 中少数 word** 生成新内核；
ELF 长度/分段/`.k_abi`/`.k_info`/`.k_arg` 不变，元数据与 stock 完全一致：

    sreg=32  vreg=3  dsmem=128KB (0x20000)  ctrl=0x2620  mode=0x18
    .k_info word2 = 7 (tma_ld_en|tma_st_en|ld_cache)
    .k_arg = 6 个 inline 参数（mode 0）:
             slot 0,2,4 : 8B（3 个 TMA 描述符：输入 A、输入 B、输出 C）
             slot 6,7,8 : 4B（u32，DemoAdd 用 0）

指令级语义（真机差分 + 语料交叉，详见 notes/xmnpu-isa-tile-smem.md 与
notes/xmnpu-multiblock.md）:
  * word 55  702/02 r1 low=<dtype 码>   元素宽度码: f32=2, f16=1, u8=0
  * word 57  `a00/00` r1 = 从 desc0 (A) TMA-load 一个 tile 到向量寄存器 v1
  * word 58  702/02 r2 low=0x2000       (tile 配置槽, 三 dtype 均保持 0x2000 有效)
  * word 60  `a00/00` r2 = 从 desc1 (B) TMA-load tile 到 v2
  * word 61  d60/01 b5l=4               load 完成同步
  * word 62  `602/01` r1 low=0x2101     v1 = v1 <ALU> v2  (512 lanes 一条指令)
             ALU 子操作 b4 见下表；把 word 62 换成 NOP(0xd400000000000000) 则是纯 tile 拷贝
  * word 65  `a20/00` r1 = 把 v1 TMA-store 到 desc2 (C)
  * word 66/67/68  store 后同步 + 循环尾

dtype 编码（a00/a20 的 b4=字节宽度类，b3=low>>24=元素字节数）:
    f32: b4=0x00, b3=0x04, low[23:0] 保持 0x100000/0x102000
    f16: b4=0x50, b3=0x02, low[23:0] 保持 0x100000/0x102000
    u8 : b4=0x30, b3=0x01, low[23:0] 保持 0x100000/0x102000

ALU 编码（word 62 的 family/b4/low；low 默认 0x2101 = srcA=v1, srcB=v2）:
    f32 (family 0x602) / f16 (family 0x600):
        add: b4=0x01 low=0x2101
        sub: b4=0x01 low=0x00402101   （low bit22 = negate srcB → A-B）
        mul: b4=0x00 low=0x2101
        min: b4=0x02 low=0x2101
        max: b4=0x03 low=0x2101
    u8 (family 0x602):
        add: b4=0x01 low=0x2101       （模 256 回绕，无饱和）
        sub: b4=0x1a low=0x2101       （A-B 模 256；low bit22 时 b4=0x01 → |A-B|）
        mul: b4=0x0e low=0x2101       （模 256 回绕；f32 的 0x0e 是 int32 mul）
        min: b4=0x02 / max: b4=0x03

多 block（2026-12-17 突破，详见 notes/xmnpu-multiblock.md）:
  单 block 上限仍是一 tile（f32 512 元素/2KB）。要覆盖多 tile：
  1) 描述符字段必须显式给：P1={W,R,1}  P2={W,R,1,1}  P3={W,1,1,1}
     （runner 的简写 `tma:A:fmt:0:WxR` 会把 P3[1] 也设成 R → R>=4 乱；
      P3[1]=1 是 "每 dispatch 单元搬运的 tile 行数=1"）
  2) dispatch 必须 == R（dispatchDim[0]=R，每 block 处理一行；dispatch>R 时多出的
     block 会把越界行写成 0）。grid/interleave/traversal 对 GridDimEn=0 的 DemoAdd 无效。
  3) 每行是独立 tile：A/B/C 行步长 = W*elem（连续内存，行 r 位于偏移 r*W*elem）。
  实测 R=16..8192（32KB..16MB）逐字节正确，R=4096 8MB 稳态约 1.54 ms。

命令行:
    python3 tools/xmnpu_kernels_tile.py build [--out DIR] [--prefix PRE]
    python3 tools/xmnpu_kernels_tile.py list
"""
from __future__ import annotations

import argparse
import os
import struct
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STOCK_DEMO_ADD = os.path.join(REPO, "artifacts", "mac-analysis", "kernels",
                              "elf22_DemoAddKernel.elf")
KERNEL = "DemoAddKernel"
NOP = 0xD400000000000000
EXIT = 0xD400000100000000

# DemoAddKernel word 索引
W_DTYPE = 55      # 702/02 r1 low=dtype 码
W_A00_A = 57      # a00 r1 <- desc A
W_A00_B = 60      # a00 r2 <- desc B
W_ALU = 62        # 602/01 r1 low=0x2101 = v1 op v2
W_A20_C = 65      # a20 r1 -> desc C

# word 62 原始值（f32 add, family 0x602, low=0x2101）
W_ALU_BASE = 0x60201F0100002101
W_ALU_LOW = 0x00002101
W_ALU_STUB = 0x60201F0100002101
SUB_BIT22 = 0x00400000        # low bit22：f32/f16 add 变 A-B；u8 add 变 |A-B|
W_A00_BASE = 0xA000100004100000   # b4=00(f32), b3=04, low=0x04100000
W_A00B_BASE = 0xA000200004102000  # b4=00(f32), b3=04, low=0x04102000
W_A20_BASE = 0xA200100004100000

# ALU 子操作表（low 只在需要时覆盖；None = 保留 0x2101）
ALU_OPS = {
    "f32": {
        "add": (0x01, None), "sub": (0x01, SUB_BIT22),
        "mul": (0x00, None), "min": (0x02, None), "max": (0x03, None),
    },
    "f16": {
        "add": (0x01, None), "sub": (0x01, SUB_BIT22),
        "mul": (0x00, None), "min": (0x02, None), "max": (0x03, None),
    },
    "u8": {
        "add": (0x01, None), "sub": (0x1A, None),
        "mul": (0x0E, None), "min": (0x02, None), "max": (0x03, None),
    },
}
OP_B4 = {"mul": 0x00, "add": 0x01, "min": 0x02, "max": 0x03}  # 仅 f32/f16 兼容别名

# dtype 表: (a00/a20 b4, b3 元素字节, r1 码, ALU 家族, 每 tile 字节, 每 tile 元素数)
DTYPES = {
    "f32": dict(b4=0x00, b3=0x04, r1=2, family=0x602, tile_bytes=2048, lanes=512,
                elem=4, tma_fmt=3, verified=("add", "sub", "mul", "min", "max", "copy")),
    "f16": dict(b4=0x50, b3=0x02, r1=1, family=0x600, tile_bytes=1024, lanes=512,
                elem=2, tma_fmt=2, verified=("add", "sub", "mul", "min", "max", "copy")),
    "u8":  dict(b4=0x30, b3=0x01, r1=0, family=0x602, tile_bytes=512, lanes=512,
                elem=1, tma_fmt=1, verified=("add", "sub", "mul", "min", "max", "copy")),
}
OPS = ("add", "sub", "mul", "min", "max", "copy")


# ---------------------------------------------------------------------------
# ELF 低层：按 .k_text.<kernel> 段偏移改 word（长度不变）
# ---------------------------------------------------------------------------
def _section_offset(data: bytes, name: str):
    (e_shoff, _e_flags, _ehsize, _phentsize, _phnum, e_shentsize, e_shnum,
     e_shstrndx) = struct.unpack_from("<QIHHHHHH", data, 0x28)
    shdrs = []
    for i in range(e_shnum):
        sh = struct.unpack_from("<IIQQQQIIQQ", data, e_shoff + i * e_shentsize)
        shdrs.append(sh)
    str_off = shdrs[e_shstrndx][4]
    str_size = shdrs[e_shstrndx][5]
    shstr = data[str_off:str_off + str_size]
    for sh in shdrs:
        o = sh[0]
        e = shstr.find(b"\0", o)
        if shstr[o:e].decode() == name:
            return sh[4], sh[5]        # 文件偏移, 大小
    raise KeyError(name)


def patch_words(src: str, dst: str, kernel: str, edits: dict) -> str:
    """以 src 为模板，把 kernel 的 .k_text 中 edits={word_index: new_word} 写入 dst."""
    data = bytearray(open(src, "rb").read())
    off, size = _section_offset(data, ".k_text." + kernel)
    n = size // 8
    for idx, w in edits.items():
        if not 0 <= idx < n:
            raise IndexError(f"word {idx} out of range for {kernel} ({n} words)")
        struct.pack_into("<Q", data, off + idx * 8, w & 0xFFFFFFFFFFFFFFFF)
    os.makedirs(os.path.dirname(os.path.abspath(dst)), exist_ok=True)
    with open(dst, "wb") as f:
        f.write(data)
    return dst


# ---------------------------------------------------------------------------
# word 字段编码（格式见 notes/xmnpu-asm.md：b7|b6h|b6l|b5h|b5l|b4|low32）
# ---------------------------------------------------------------------------
def set_b4(w: int, b4: int) -> int:
    return (w & ~(0xFF << 32)) | ((b4 & 0xFF) << 32)


def set_b3(w: int, b3: int) -> int:
    return (w & ~(0xFF << 24)) | ((b3 & 0xFF) << 24)


def set_low(w: int, low: int) -> int:
    return (w & ~0xFFFFFFFF) | (low & 0xFFFFFFFF)


def set_op(w: int, op: int) -> int:
    w &= ~((0xFF << 56) | (0xF0 << 48))
    return w | (((op >> 4) & 0xFF) << 56) | ((op & 0xF) << 52)


def set_reg(w: int, reg: int) -> int:
    """reg = (b6l<<4)|b5h; 写入 b6l 与 b5h."""
    w &= ~((0xF << 44) | (0xF << 48))
    return w | ((reg & 0xF) << 44) | (((reg >> 4) & 0xF) << 48)


def decode_fields(w: int) -> dict:
    b7 = (w >> 56) & 0xFF
    b6 = (w >> 48) & 0xFF
    b5 = (w >> 40) & 0xFF
    b4 = (w >> 32) & 0xFF
    return dict(op=(b7 << 4) | (b6 >> 4), b4=b4, reg=((b6 & 0xF) << 4) | (b5 >> 4),
                b5=b5, b6=b6, low=w & 0xFFFFFFFF)


# ---------------------------------------------------------------------------
# DemoAdd 变体内核构建
# ---------------------------------------------------------------------------
def demo_add_edits(op: str = "add", dtype: str = "f32") -> dict:
    """返回 DemoAddKernel 的 word 修改表."""
    if dtype not in DTYPES:
        raise ValueError(f"dtype must be one of {list(DTYPES)}")
    if op not in OPS:
        raise ValueError(f"op must be one of {OPS}")
    dt = DTYPES[dtype]
    edits = {}
    # dtype 字段：b4 / b3 / r1 码；a00/a20 的 low[23:0] 不变
    edits[W_DTYPE] = set_low(0x70201F0200000002, dt["r1"])
    b4, b3 = dt["b4"], dt["b3"]
    edits[W_A00_A] = set_b4(set_b3(W_A00_BASE, b3), b4)
    edits[W_A00_B] = set_b4(set_b3(W_A00B_BASE, b3), b4)
    edits[W_A20_C] = set_b4(set_b3(W_A20_BASE, b3), b4)
    # ALU：copy=NOP；否则换家族并设 b4/low
    if op == "copy":
        edits[W_ALU] = NOP
    else:
        sub_b4, low_bits = ALU_OPS[dtype][op]
        w = set_op(W_ALU_BASE, dt["family"])
        w = set_b4(w, sub_b4)
        low = W_ALU_LOW | (low_bits or 0)
        w = set_low(w, low)
        edits[W_ALU] = w
    return edits


def build_demo_add(dst: str, op: str = "add", dtype: str = "f32",
                   src: str = STOCK_DEMO_ADD) -> str:
    """生成自建 tile 内核（f32/f16/u8 × add/sub/mul/min/max/copy）到 dst，返回路径."""
    edits = demo_add_edits(op, dtype)
    return patch_words(src, dst, KERNEL, edits)


def block_bytes(dtype: str, rows: int = 1, width: int = 512) -> int:
    """rows 行 × width 元素的字节数（一个 block 的 tile 是 width 元素）."""
    return rows * width * DTYPES[dtype]["elem"]


def demo_add_args(dtype: str = "f32", block: int = 512, dispatch=None,
                  shared: int = 0x20000, traversal: int = 0,
                  buf_bytes: int | None = None, rows: int = 1,
                  width: int = 512, box_rows: int = 1) -> str:
    """生成 xmnpu_elf_run 参数串（自建 DemoAdd 变体内核）.

    单 tile（rows=1）：buf_bytes 默认 2048。
    多 block（rows=R>1）：buf_bytes 默认 R*width*elem；dispatch 默认 = R；
    描述符用显式字段 P1={W,R,1} P2={W,R,1,1} P3={W,box_rows,1,1}（box_rows 必须 1）。
    """
    dt = DTYPES[dtype]
    if width != 512:
        raise ValueError("DemoAdd tile 固定为 512 元素/行（width 仅支持 512）")
    if rows < 1 or box_rows < 1:
        raise ValueError("rows/box_rows must be >= 1")
    if box_rows != 1:
        raise ValueError("P3[1] 必须为 1：box_rows>1 时多行 tile 输出错误（见 notes/xmnpu-multiblock.md）")
    fmt = dt["tma_fmt"]
    if dispatch is None:
        dispatch = rows
    if buf_bytes is None:
        buf_bytes = max(dt["tile_bytes"], block_bytes(dtype, rows, width))
    n = max(buf_bytes, block_bytes(dtype, rows, width))
    p1 = f"{width},{rows},1"
    p2 = f"{width},{rows},1,1"
    p3 = f"{width},{box_rows},1,1"
    return (
        f"--kernel {KERNEL} "
        f"--buf A:{n}:zero --buf B:{n}:zero --buf C:{n}:out "
        f"--in-file A:a.bin --in-file B:b.bin "
        f"--arg tma:A:{fmt}:0:{p1}:{p2}:{p3} "
        f"--arg tma:B:{fmt}:1:{p1}:{p2}:{p3} "
        f"--arg tma:C:{fmt}:2:{p1}:{p2}:{p3} "
        f"--arg u32:0 --arg u32:0 --arg u32:0 "
        f"--shared {shared} --dispatch {dispatch} --block {block} --traversal {traversal} "
        f"--out-file C:c.bin"
    )


def build_all(out_dir: str, prefix: str = "demo_add"):
    """生成所有组合（f32/f16/u8 × add/sub/mul/min/max/copy），返回 [(name, path, op, dtype)]."""
    built = []
    for dtype in ("f32", "f16", "u8"):
        for op in OPS:
            name = f"{prefix}_{dtype}_{op}.elf"
            path = build_demo_add(os.path.join(out_dir, name), op, dtype)
            built.append((name, path, op, dtype))
    return built


def main(argv=None):
    ap = argparse.ArgumentParser(description="xmnpu tile/vector kernel builder (kc-tiler)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="生成自建 tile 变体内核")
    b.add_argument("--out", default=os.path.join(REPO, "artifacts", "xmnpu", "tile", "elfs"))
    b.add_argument("--src", default=STOCK_DEMO_ADD)
    b.add_argument("--prefix", default="demo_add")
    sub.add_parser("list", help="打印 dtype/op 表与 word 索引")
    a = ap.parse_args(argv)
    if a.cmd == "build":
        if not os.path.exists(a.src):
            ap.error(f"stock ELF not found: {a.src}")
        built = build_all(a.out, a.prefix)
        for name, path, op, dtype in built:
            print(f"{name:28s} op={op:5s} dtype={dtype:3s}  {path}")
        print(f"built {len(built)} ELFs -> {a.out}")
    elif a.cmd == "list":
        print("DemoAddKernel word indices:", dict(
            W_DTYPE=W_DTYPE, W_A00_A=W_A00_A, W_A00_B=W_A00_B,
            W_ALU=W_ALU, W_A20_C=W_A20_C))
        for k, v in DTYPES.items():
            print(f"  {k}: b4={v['b4']:#04x} b3={v['b3']:#04x} r1={v['r1']} "
                  f"alu_family={v['family']:#05x} tile={v['tile_bytes']}B "
                  f"tma_fmt={v['tma_fmt']} verified={v['verified']}")
        for k, ops in ALU_OPS.items():
            print(f"  alu[{k}]: " + " ".join(f"{o}=b4:{b4:#04x}"
                                            + (f"+low:{lo:#x}" if lo else "")
                                            for o, (b4, lo) in ops.items()))
        print("  copy: NOP word62; 多 block: P1={{W,R,1}} P2={{W,R,1,1}} P3={{W,1,1,1}} dispatch=R")
        print("  ALU word62 base:", hex(W_ALU_BASE), "-> fields:", decode_fields(W_ALU_BASE))


if __name__ == "__main__":
    sys.exit(main())
