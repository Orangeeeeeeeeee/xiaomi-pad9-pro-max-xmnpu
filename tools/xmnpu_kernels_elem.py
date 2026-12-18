#!/usr/bin/env python3
"""xmnpu f32 仿射+激活稠密 tile 内核（kc-elem；2026-12-18）.

以 stock `DemoAddKernel` 模板（`xmnpu_kernels_dense.DEMO_ADD_STOCK_WORDS`，112 个
8B word）为骨架：保留 prefix word 55..61（f32 512-lane ramp + TMA load A→v1 /
load B→v2 + SYNC_TMA）与 store 段原 word 63..67（偏移累加 + a20 store C←v1 +
SYNC7/SYNC3），仅替换中段，生成 **f32 稠密按元素仿射+clamp** 内核：

    y = clamp(a * ka + b * kb + bias, lo, hi)

其中 `ka/kb/bias/lo/hi` 是 **编译期 f32 常量**（每个常量组合一个独立内核
`ElemAffineF32Kernel_<8hex>`）。3 个 TMA 描述符：A=a、B=b、C=out，全部 f32
（fmt=3）；512 lane/行，R=ceil(len/512) 行；buffer 大小 = R*512*4 字节，尾部
输入自动视为 0。语义（全部 f32 舍入，RNE；与 `xmnpu_elem_ops` 参考一致）：

    t1 = f32(a * ka); t2 = f32(b * kb); s = f32(t1 + t2); s = f32(s + bias)
    y  = min(max(s, lo), hi)

指令配方（所有用到的原语均真机验证）：
  * prefix (stock 55..61): movi_v(1,2) dtype 码 f32；602/33 ramp v0=[0,4,8..]；
    a00 load A→v1；movi_v(2,0x2000)；602/14 v2=v0+v2（整数加，B 偏移）；
    a00 T=2 load B→v2；SYNC_TMA。
  * ALU: movi_v(3..7, {ka,kb,bias,lo,hi}) 广播 f32 常量；602 序号：
      0x00 = f32 MUL, 0x01 = f32 ADD, 0x02 = f32 MIN (hi), 0x03 = f32 MAX (lo)
      （`xmnpu_kernels_alu` 的 Fma/Clamp 已真机验证同样 b4 与参数顺序：
       v = max(v, lo); v = min(v, hi)）。
    每步 vector 写后插 `A.sync()`（d60/01 b5l=1），与 kernel_alu/param 配方一致。
  * store (stock 63..67): movi_v(2,0x4000)；602/31 v0 = v0 | 0x4000
    （对齐值 OR==ADD，结果 store 偏移 = ramp + 0x6000，与 stock DemoAdd 完全相同）；
    a20 C←v1 (T=0)；SYNC7；SYNC3。

ELF 固定 6 个 inline 参数（同 DemoAdd）：slot 0/2/4 = 3 TMA (A/B/C)，
slot 6/7/8 = 3 个 u32（传 0）。ABI/INFO/ARG 复用 dense 内核的已验证值。

用法:
  python3 tools/xmnpu_kernels_elem.py --selftest     # CPU 自检 + 构建 elem.elf
  python3 tools/xmnpu_kernels_elem.py --build        # 构建 canonical elem.elf
  python3 tools/xmnpu_kernels_elem.py --dump --ka 1 --kb 0 --bias 0 --lo 0 --hi inf
"""
import argparse
import hashlib
import os
import struct
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import xmnpu_asm as A
import xmnpu_kernels_dense as KD

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ELF_DIR = os.path.join(ROOT, "artifacts", "xmnpu", "kernels")
ELF_NAME = "elem.elf"
ELF_PATH = os.path.join(ELF_DIR, ELF_NAME)
MODULE_NAME = "elem_kernel.mida"

KERNEL_PREFIX = "ElemAffineF32Kernel_"
MUL_KERNEL_PREFIX = "ElemMulF32Kernel_"
TILE = 512

_BODY_START = KD.BODY_START  # 55
_BODY_END = KD.BODY_END      # 68 (exclusive)
STOCK = KD.DEMO_ADD_STOCK_WORDS
PREFIX_WORDS = list(STOCK[_BODY_START:62])   # words 55..61 (ramp + load A/B + SYNC_TMA)
STORE_WORDS = list(STOCK[63:_BODY_END])      # words 63..67 (offset + a20 + SYNC7/3)

# ABI/INFO/ARG: 与 dense_cvt 内核相同的已验证值（vreg=16 足够 v0..v7）
ABI = A.make_abi(32, 16, 128, control_raw=0x2630, mode_raw=0x18)
INFO = struct.pack("<III", 0, 0, 7)
ARG = A.make_arg_raw([0x300, 0x302, 0x304, 0x206, 0x207, 0x208])

F32_OPS = {"mul": 0x00, "add": 0x01, "min": 0x02, "max": 0x03}


# ---------------------------------------------------------------------------
# 常量/配置
# ---------------------------------------------------------------------------
def f32_bits(v) -> int:
    """把 v 规范化为 IEEE-754 f32 比特（float -> float32，RNE）。"""
    return struct.unpack("<I", struct.pack("<f", float(v)))[0]


def bits_f32(b: int) -> float:
    return struct.unpack("<f", struct.pack("<I", b & 0xFFFFFFFF))[0]


def norm_cfg(ka=1.0, kb=0.0, bias=0.0, lo=float("-inf"), hi=float("inf"),
             mode="affine") -> dict:
    """规范化常量配置（全部以 f32 比特表示）；mode ∈ {"affine","mul"}."""
    if mode not in ("affine", "mul"):
        raise ValueError("mode must be affine|mul, got %r" % (mode,))
    names = ("ka", "kb", "bias", "lo", "hi") if mode == "affine" else ("bias", "lo", "hi")
    vals = (ka, kb, bias, lo, hi) if mode == "affine" else (bias, lo, hi)
    bits = {"mode": mode}
    for n, v in zip(names, vals):
        if isinstance(v, str):
            v = {"inf": float("inf"), "+inf": float("inf"),
                 "-inf": float("-inf")}.get(v.lower(), v)
        b = f32_bits(v)
        if n in ("lo", "hi") and ((b & 0x7F800000) == 0x7F800000 and (b & 0x7FFFFF)):
            raise ValueError("%s 不能是 NaN" % n)
        bits[n] = b
    return bits


def cfg_key(cfg: dict) -> str:
    names = ("ka", "kb", "bias", "lo", "hi") if cfg.get("mode", "affine") == "affine" \
        else ("bias", "lo", "hi")
    return "".join("%08x" % cfg[n] for n in names)


def kernel_name(cfg: dict) -> str:
    mode = cfg.get("mode", "affine")
    if mode == "affine":
        words = [cfg[n] for n in ("ka", "kb", "bias", "lo", "hi")]
        tag = b"A"
        prefix = KERNEL_PREFIX
    else:
        words = [cfg[n] for n in ("bias", "lo", "hi")]
        tag = b"M"
        prefix = MUL_KERNEL_PREFIX
    h = hashlib.md5(tag + struct.pack("<%dI" % len(words), *words)).hexdigest()
    return prefix + h[:8]


def cfg_from_name(name: str) -> dict:
    """从内核名反查配置（只支持本模块 canonical 集合外的名字会 KeyError）。"""
    for cfg in ALL_CONFIGS.values():
        if kernel_name(cfg) == name:
            return cfg
    raise KeyError(name)


ALL_CONFIGS = {}


def register_cfg(cfg: dict) -> str:
    name = kernel_name(cfg)
    ALL_CONFIGS[name] = dict(cfg)
    return name


def make_cfg(ka=1.0, kb=0.0, bias=0.0, lo=float("-inf"), hi=float("inf"),
             mode="affine"):
    """返回 (name, cfg)。"""
    cfg = norm_cfg(ka, kb, bias, lo, hi, mode=mode)
    name = register_cfg(cfg)
    return name, cfg


# ---------------------------------------------------------------------------
# 内核编码
# ---------------------------------------------------------------------------
def body_words(cfg: dict) -> list:
    """仿射/乘法+clamp 循环体（替换 stock word 55..67）.

    affine: y = clamp(a*ka + b*kb + bias, lo, hi)
    mul   : y = clamp(a*b + bias, lo, hi)   （per-lane 逐元素乘：b 可为常量向量）
    """
    w = list(PREFIX_WORDS)  # 7 words: ramp v0, load A->v1, v2 offset, load B->v2, SYNC_TMA
    mode = cfg.get("mode", "affine")
    if mode == "affine":
        # 常量广播: v3=ka, v4=kb, v5=bias, v6=lo, v7=hi
        w.append(A.movi_v(3, cfg["ka"]))
        w.append(A.movi_v(4, cfg["kb"]))
        w.append(A.movi_v(5, cfg["bias"]))
        w.append(A.movi_v(6, cfg["lo"]))
        w.append(A.movi_v(7, cfg["hi"]))
        w.append(A.sync())
        ops = [
            (F32_OPS["mul"], 1, 1, 3),  # v1 = a * ka
            (F32_OPS["mul"], 2, 2, 4),  # v2 = b * kb
            (F32_OPS["add"], 1, 1, 2),  # v1 = t1 + t2
            (F32_OPS["add"], 1, 1, 5),  # v1 = sum + bias
            (F32_OPS["max"], 1, 1, 6),  # v1 = max(v1, lo)
            (F32_OPS["min"], 1, 1, 7),  # v1 = min(v1, hi)
        ]
    else:
        # 常量广播: v3=bias, v4=lo, v5=hi
        w.append(A.movi_v(3, cfg["bias"]))
        w.append(A.movi_v(4, cfg["lo"]))
        w.append(A.movi_v(5, cfg["hi"]))
        w.append(A.sync())
        ops = [
            (F32_OPS["mul"], 1, 1, 2),  # v1 = a * b (逐 lane)
            (F32_OPS["add"], 1, 1, 3),  # v1 = prod + bias
            (F32_OPS["max"], 1, 1, 4),  # v1 = max(v1, lo)
            (F32_OPS["min"], 1, 1, 5),  # v1 = min(v1, hi)
        ]
    for b4, dst, sa, sb in ops:
        w.append(A.vec_binary(b4, reg=dst, src_a=sa, src_b=sb))
        w.append(A.sync())
    w.extend(STORE_WORDS)  # 5 words: movi_v(2,0x4000), 602/31, a20 C<-v1, SYNC7, SYNC3
    return w


def kernel_words(cfg: dict) -> list:
    """完整内核 word 列表（按 stock 模板切片 + 16-word/128B 对齐 NOP 填充）."""
    body = body_words(cfg)
    ws = (list(STOCK[:_BODY_START]) + body + list(STOCK[_BODY_END:]))
    while len(ws) % 16:
        ws.append(A.nop())
    return ws


def kernel_text(cfg: dict) -> bytes:
    return b"".join(struct.pack("<Q", w) for w in kernel_words(cfg))


def make_kernel_def(name: str, cfg: dict):
    return A.KernelDef(name=name, text=kernel_text(cfg), abi=ABI, info=INFO, arg=ARG)


def build_elf_bytes(configs=None) -> bytes:
    if configs is None:
        configs = CANONICAL_CONFIGS
    if isinstance(configs, dict):
        items = list(configs.items())
    else:
        items = []
        for c in configs:
            if isinstance(c, dict) and "name" in c:
                items.append((c["name"], c))
            else:
                nm = register_cfg(c)
                items.append((nm, c))
    defs = [make_kernel_def(nm, cfg) for nm, cfg in items]
    return A.build_elf(defs, module_name=MODULE_NAME)


def write_elf(path=None, configs=None):
    path = path or ELF_PATH
    data = build_elf_bytes(configs)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "wb") as f:
        f.write(data)
    return path, data


# canonical 配置（artifacts/xmnpu/kernels/elem.elf 默认内容）
CANONICAL_CONFIGS = {}
for _nm, _cfg in [
    ("relu", norm_cfg(1.0, 0.0, 0.0, 0.0, float("inf"))),
    ("identity", norm_cfg(1.0, 0.0, 0.0, float("-inf"), float("inf"))),
    ("add", norm_cfg(1.0, 1.0, 0.0, float("-inf"), float("inf"))),
    ("clamp_relu6", norm_cfg(1.0, 0.0, 0.0, 0.0, 6.0)),
    ("mul", norm_cfg(0.0, 0.0, 0.0, float("-inf"), float("inf"), mode="mul")),
]:
    register_cfg(_cfg)
    CANONICAL_CONFIGS[kernel_name(_cfg)] = _cfg


# ---------------------------------------------------------------------------
# 检查/自检
# ---------------------------------------------------------------------------
def _selftest():
    import xmnpu_elf
    # 1) stock 片段一致性：prefix 必须逐字等于 stock[55:62]（已真机验证的 load 结构）
    assert PREFIX_WORDS == STOCK[55:62], "PREFIX_WORDS mismatch"
    assert STORE_WORDS == STOCK[63:68], "STORE_WORDS mismatch"
    # 2) body 编码：ALU 之后到 store 之前，常量与操作数顺序如注释
    name, cfg = make_cfg(2.5, -0.25, 1.0, 0.0, 6.0)
    ws = kernel_words(cfg)
    assert len(ws) * 8 % 128 == 0 and len(ws) % 16 == 0
    body = ws[_BODY_START:_BODY_START + 30]
    assert body[:7] == PREFIX_WORDS
    assert body[7] == A.movi_v(3, f32_bits(2.5))
    assert body[8] == A.movi_v(4, f32_bits(-0.25))
    assert body[9] == A.movi_v(5, f32_bits(1.0))
    assert body[10] == A.movi_v(6, f32_bits(0.0))
    assert body[11] == A.movi_v(7, f32_bits(6.0))
    assert body[12] == A.sync()
    alu = body[13:25]
    exp = [
        A.vec_binary(0x00, reg=1, src_a=1, src_b=3), A.sync(),
        A.vec_binary(0x00, reg=2, src_a=2, src_b=4), A.sync(),
        A.vec_binary(0x01, reg=1, src_a=1, src_b=2), A.sync(),
        A.vec_binary(0x01, reg=1, src_a=1, src_b=5), A.sync(),
        A.vec_binary(0x03, reg=1, src_a=1, src_b=6), A.sync(),
        A.vec_binary(0x02, reg=1, src_a=1, src_b=7), A.sync(),
    ]
    assert alu == exp
    assert body[25:] == STORE_WORDS
    # mul 模式: v3=bias, v4=lo, v5=hi; ops v1=v1*v2, +bias, max lo, min hi
    mname, mcfg = make_cfg(0.0, 0.0, 0.5, -1.0, 1.0, mode="mul")
    assert mname.startswith(MUL_KERNEL_PREFIX)
    mws = kernel_words(mcfg)
    mbody = mws[_BODY_START:_BODY_START + 24]
    assert mbody[:7] == PREFIX_WORDS
    assert mbody[7] == A.movi_v(3, f32_bits(0.5))
    assert mbody[8] == A.movi_v(4, f32_bits(-1.0))
    assert mbody[9] == A.movi_v(5, f32_bits(1.0))
    assert mbody[10] == A.sync()
    assert mbody[11:19] == [
        A.vec_binary(0x00, reg=1, src_a=1, src_b=2), A.sync(),
        A.vec_binary(0x01, reg=1, src_a=1, src_b=3), A.sync(),
        A.vec_binary(0x03, reg=1, src_a=1, src_b=4), A.sync(),
        A.vec_binary(0x02, reg=1, src_a=1, src_b=5), A.sync(),
    ]
    assert mbody[19:] == STORE_WORDS
    # 3) 所有 canonical 内核文本一致前缀/后缀，长度合法
    data = build_elf_bytes()
    m = xmnpu_elf.MidaElf.parse(data)
    names = [k.name for k in m.kernels]
    assert names == list(CANONICAL_CONFIGS.keys()), names
    for k in m.kernels:
        assert k.abi == ABI and k.info == INFO and k.arg == ARG
        assert len(k.text) % 128 == 0
        w = struct.unpack("<%dQ" % (len(k.text) // 8), k.text)
        cfg_k = CANONICAL_CONFIGS[k.name]
        blen = len(body_words(cfg_k))
        assert list(w[:55]) == list(STOCK[:55])
        assert list(w[55:62]) == list(STOCK[55:62])
        assert list(w[55 + blen - 5:55 + blen]) == list(STOCK[63:68])
        suf = list(w[55 + blen:])
        assert suf == list(STOCK[68:]) + [A.nop()] * (len(suf) - len(STOCK[68:]))
    print("xmnpu_kernels_elem selftest: OK (%d canonical kernels, ELF %d B, md5 %s)" % (
        len(names), len(data), hashlib.md5(data).hexdigest()))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--dump", action="store_true")
    ap.add_argument("--ka", type=float, default=1.0)
    ap.add_argument("--kb", type=float, default=0.0)
    ap.add_argument("--bias", type=float, default=0.0)
    ap.add_argument("--lo", type=float, default=0.0)
    ap.add_argument("--hi", type=float, default=float("inf"))
    a = ap.parse_args(argv)
    if a.selftest:
        _selftest()
        path, data = write_elf()
        print("wrote %s (%d B md5 %s)" % (path, len(data), hashlib.md5(data).hexdigest()))
        return 0
    if a.build:
        path, data = write_elf()
        print("wrote %s (%d B md5 %s)" % (path, len(data), hashlib.md5(data).hexdigest()))
        return 0
    if a.dump:
        name, cfg = make_cfg(a.ka, a.kb, a.bias, a.lo, a.hi)
        print("kernel", name, "cfg", cfg)
        for i, w in enumerate(kernel_words(cfg)):
            print("%3d %016x" % (i, w))
        return 0
    ap.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
