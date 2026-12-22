#!/usr/bin/env python3
"""xmnpu 512-lane f16 标量广播逐点内核（task-44 / kc-asm）.

固定 `bcast_f16.elf`（3 个内核，共用 DemoAddKernel 模板与 ABI）:
  TileClipF16Kernel     y[i] = clamp(x[i], lo, hi)      (f16 in/out)
  TileAddBcastF16Kernel y[i] = x[i] + scalar            (f16 in/out)
  TileMulBcastF16Kernel y[i] = x[i] * scalar            (f16 in/out)

节点语义（GC 字段，kc-ir m12540 确认）:
  tile_clip_f16      {op, in:[x], out, len, lo?, hi?}   lo/hi 为 f16 标量常量
  tile_add_bcast_f16 {op, in:[a], out, len, scalar}     标量广播（per-channel 见下）
  tile_mul_bcast_f16 {op, in:[a], out, len, scalar}

参数/接口:
  * 模板：stock DemoAddKernel 112 words（body word 55..67，替换为逐点循环体），
    3 TMA 描述符（slot0/2/4）+ 3 个 u32（slot6/7/8，硬件预载 s6/s7）；
    block=512 dispatch=R=ceil(len/512) shared=0x20000 traversal=0。
  * 运行期标量经 pre_prologue（放在模板全部 112 word 之前，仅执行一次）从
    s6/s7 转入 v13/v14（`movi_v(15,0); sync; 602/14 mode=0; sync`），
    故一个固定 ELF 可服务任意 lo/hi/scalar（无需 per-graph ELF）。
    slot6 = lo / scalar（f32 位模式，按 f16 常量舍入后）；slot7 = hi（clip）或 0。
  * 计算路径：TMA load f16 -> 758/02 f16->f32 -> f32 602 ALU
    (02 MIN / 03 MAX / 01 ADD / 00 MUL) -> 744/0c f32->f16 (RNE) ->TMA store。
  * 限制：无 per-channel 广播（固定 ELF 内无跨 lane shuffle；TMA stride=0 未验证，
    guard PLAN_TMA_ZERO_DIM 禁止）。per-channel 由上层 fallback 物化缓冲。

用法:
  tools/mlvenv/bin/python tools/xmnpu_kernels_bcast.py --selftest
  tools/mlvenv/bin/python tools/xmnpu_kernels_bcast.py --build
"""
import argparse
import hashlib
import os
import struct
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import xmnpu_asm as A
import xmnpu_kernels_dense as DN

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ELF_DIR = os.path.join(ROOT, "artifacts", "xmnpu", "kernels")
ELF_NAME = "bcast_f16.elf"
ELF_PATH = os.path.join(ELF_DIR, ELF_NAME)

BODY_START = DN.BODY_START       # 55
BODY_END = DN.BODY_END           # 68
TEMPLATE_WORDS = DN.TEMPLATE_WORDS

ABI = A.make_abi(32, 16, 128, control_raw=0x2630, mode_raw=0x18)
INFO = struct.pack("<III", 0, 0, 7)
ARG = A.make_arg_raw([0x300, 0x302, 0x304, 0x206, 0x207, 0x208])

SYNC_TMA = DN.SYNC_TMA
SYNC7 = DN.SYNC7
SYNC3 = DN.SYNC3

KERNEL_ORDER = ["TileClipF16Kernel", "TileAddBcastF16Kernel", "TileMulBcastF16Kernel"]


def f16_u32(v):
    """f16 舍入后的常量 -> 其 f32 位模式 u32（供 pre_prologue slot 使用）."""
    return int(np.float32(np.float16(v)).view(np.uint32))


def _presave(slots):
    """把预载在 sreg 的标量参数转入 vreg（v15=0, 602/14 mode=0）.

    模板 prefix 在 word18 前会消费 s6（stock 计划恒传 slot6=0）；因此保存后
    必须把 s6 恢复为 0，否则运行期标量（低16 非0）会破坏 prefix 的 TMA/流设置，
    导致 TMA load 读到 0。slot7 不受 prefix 影响（clip hi 非0 实测正常），
    这里也一并清零以完全复现 stock 的 s0..s7 状态。
    """
    pre = [A.movi_v(15, 0), A.sync()]
    for dst, slot in slots:
        pre.append(A.vec_binary(0x14, reg=dst, src_a=slot, src_b=15, mode=0))
        pre.append(A.sync())
    pre.append(A.movi_s(6, 0))
    pre.append(A.movi_s(7, 0))
    pre.append(A.sync())
    return pre


def _load_f16_to_f32():
    """公共前缀: ramp2 -> TMA load f16 -> SYNC_TMA -> 758/02 -> f32 in v1."""
    return [
        A.movi_v(1, 1),                                  # dtype 码 f16
        A.word(0x602, 0x33, 0x1100, reg=0),              # v0 = 2i (f16 字节偏移)
        A.word(0xA00, 0x50, 0x02100000, reg=1, b5l=0),   # TMA load A(f16) -> v1
        SYNC_TMA,
        A.word(0x758, 0x02, 0x0101, reg=1),              # v1 = f32(v1) 逐 lane
        A.sync(),
    ]


def _store_f16_from_v1():
    """v1(f32/f16 low16) -> TMA store C(f16)，偏移 v0=2i+0x4000."""
    return [
        A.word(0x744, 0x0C, 0x0101, reg=1),              # v1 = f16(v1) low16 (RNE)
        A.sync(),
        A.movi_v(2, 0x4000),
        A.sync(),
        A.word(0x602, 0x14, 0x2100, reg=0),              # v0 = 2i + 0x4000
        A.sync(),
        A.word(0xA20, 0x50, 0x02100000, reg=1, b5l=0),   # TMA store C(f16) <- v1
        SYNC7,
        SYNC3,
    ]


def _body_clip():
    return _load_f16_to_f32() + [
        A.vec_binary(0x03, reg=1, src_a=1, src_b=13),    # v1 = max(v1, lo)
        A.sync(),
        A.vec_binary(0x02, reg=1, src_a=1, src_b=14),    # v1 = min(v1, hi)
        A.sync(),
    ] + _store_f16_from_v1()


def _body_add_bcast():
    return _load_f16_to_f32() + [
        A.vec_binary(0x01, reg=1, src_a=1, src_b=13),    # v1 = v1 + scalar
        A.sync(),
    ] + _store_f16_from_v1()


def _body_mul_bcast():
    return _load_f16_to_f32() + [
        A.vec_binary(0x00, reg=1, src_a=1, src_b=13),    # v1 = v1 * scalar
        A.sync(),
    ] + _store_f16_from_v1()


KERNELS = {
    "TileClipF16Kernel": dict(body=_body_clip, pre=lambda: _presave([(13, 6), (14, 7)])),
    "TileAddBcastF16Kernel": dict(body=_body_add_bcast, pre=lambda: _presave([(13, 6)])),
    "TileMulBcastF16Kernel": dict(body=_body_mul_bcast, pre=lambda: _presave([(13, 6)])),
}


def kernel_words(name):
    k = KERNELS[name]
    body = k["body"]()
    pre = k["pre"]()
    ws = list(pre) + list(DN.DEMO_ADD_STOCK_WORDS[:BODY_START]) + body + \
         list(DN.DEMO_ADD_STOCK_WORDS[BODY_END:])
    while len(ws) % 16:     # 128B 对齐
        ws.append(A.nop())
    return ws


def kernel_text(name):
    return b"".join(struct.pack("<Q", w) for w in kernel_words(name))


def make_kernel_defs():
    return [A.KernelDef(name=n, text=kernel_text(n), abi=ABI, info=INFO, arg=ARG)
            for n in KERNEL_ORDER]


def build_elf_bytes():
    return A.build_elf(make_kernel_defs(), module_name="bcast_f16_kernel.mida")


def write_elf(path=None):
    path = path or ELF_PATH
    data = build_elf_bytes()
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "wb") as f:
        f.write(data)
    return path, data


def _layout(nd):
    L = int(nd.get("len", 512))
    if L < 1:
        raise SystemExit("bcast node: len must be >= 1")
    R = max(1, (L + 511) // 512)
    return L, R, R * 512


def _scalar_f16(v):
    return np.float16(v)


def clip_ref(nd, raw_a):
    """numpy f16 参考: clamp(x, lo, hi)，先 max(lo) 再 min(hi)（f32 比较/转换）."""
    L, R, N = _layout(nd)
    raw_a = bytes(raw_a)[:N * 2].ljust(N * 2, b"\x00")
    x = np.frombuffer(raw_a, dtype="<f2").astype(np.float32)
    lo = nd.get("lo", None)
    hi = nd.get("hi", None)
    lo16 = np.float16(-np.inf) if lo is None else _scalar_f16(lo)
    hi16 = np.float16(np.inf) if hi is None else _scalar_f16(hi)
    if lo is not None:
        x = np.maximum(x, np.float32(lo16))
    if hi is not None:
        x = np.minimum(x, np.float32(hi16))
    return x.astype("<f2").tobytes()


def add_bcast_ref(nd, raw_a):
    """numpy f16 参考: y = f16(f32(x) + f32(f16(scalar)))."""
    L, R, N = _layout(nd)
    raw_a = bytes(raw_a)[:N * 2].ljust(N * 2, b"\x00")
    x = np.frombuffer(raw_a, dtype="<f2").astype(np.float32)
    s = np.float32(_scalar_f16(nd.get("scalar", 0.0)))
    return (x + s).astype("<f2").tobytes()


def mul_bcast_ref(nd, raw_a):
    """numpy f16 参考: y = f16(f32(x) * f32(f16(scalar)))."""
    L, R, N = _layout(nd)
    raw_a = bytes(raw_a)[:N * 2].ljust(N * 2, b"\x00")
    x = np.frombuffer(raw_a, dtype="<f2").astype(np.float32)
    s = np.float32(_scalar_f16(nd.get("scalar", 1.0)))
    return (x * s).astype("<f2").tobytes()


def _selftest():
    assert len(DN.DEMO_ADD_STOCK_WORDS) == TEMPLATE_WORDS
    for name in KERNEL_ORDER:
        ws = kernel_words(name)
        assert len(ws) * 8 % 128 == 0, name
        assert len(ws) >= 112, (name, len(ws))
        # pre_prologue 在模板之前，模板 word 0..54 紧随其后
        pre = KERNELS[name]["pre"]()
        assert ws[:len(pre)] == pre
        assert ws[len(pre):len(pre) + BODY_START] == DN.DEMO_ADD_STOCK_WORDS[:BODY_START]
        raw = len(pre) + BODY_START + len(KERNELS[name]["body"]()) + (TEMPLATE_WORDS - BODY_END)
        pad = (-raw) % 16
        assert len(ws) == raw + pad
        assert ws[len(ws) - pad:] == [A.nop()] * pad if pad else True
    data = build_elf_bytes()
    import xmnpu_elf
    m = xmnpu_elf.MidaElf.parse(data)
    assert [k.name for k in m.kernels] == KERNEL_ORDER
    for k in m.kernels:
        assert k.info == INFO and k.arg == ARG and k.abi == ABI, k.name
        assert len(k.text) % 128 == 0
    # 参考实现自检
    a = np.array([-1.0, 0.0, 0.5, 2.0, 6.0, 9.0], dtype=np.float16).tobytes()
    y = np.frombuffer(clip_ref({"len": 6, "lo": 0, "hi": 6}, a), dtype="<f2")[:6]
    assert y.tolist() == [0.0, 0.0, 0.5, 2.0, 6.0, 6.0], y
    y = np.frombuffer(clip_ref({"len": 6, "lo": 0}, a), dtype="<f2")[:6]
    assert y.tolist() == [0.0, 0.0, 0.5, 2.0, 6.0, 9.0], y
    y = np.frombuffer(clip_ref({"len": 6, "hi": 6}, a), dtype="<f2")[:6]
    assert y.tolist() == [-1.0, 0.0, 0.5, 2.0, 6.0, 6.0], y
    y = np.frombuffer(add_bcast_ref({"len": 6, "scalar": 0.1}, a), dtype="<f2")[:6]
    assert y.tobytes() == (np.frombuffer(a, dtype="<f2").astype(np.float32) +
                           np.float32(np.float16(0.1))).astype("<f2").tobytes()
    y = np.frombuffer(mul_bcast_ref({"len": 6, "scalar": 1.0 / 49.0}, a), dtype="<f2")[:6]
    assert y.tobytes() == (np.frombuffer(a, dtype="<f2").astype(np.float32) *
                           np.float32(np.float16(1.0 / 49.0))).astype("<f2").tobytes()
    print("xmnpu_kernels_bcast selftest: OK (%d kernels, ELF %d B, md5 %s, sha256 %s)" % (
        len(KERNEL_ORDER), len(data), hashlib.md5(data).hexdigest(),
        hashlib.sha256(data).hexdigest()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--dump", help="dump kernel words by name")
    a = ap.parse_args()
    if a.list:
        for n in KERNEL_ORDER:
            print("%-24s %d words" % (n, len(kernel_words(n))))
    if a.dump:
        for i, w in enumerate(kernel_words(a.dump)):
            print("%3d 0x%016X" % (i, w))
    if a.selftest or (not a.build and not a.list and not a.dump):
        _selftest()
    if a.build:
        path, data = write_elf()
        print("wrote %s (%d B, md5 %s, sha256 %s)" % (
            path, len(data), hashlib.md5(data).hexdigest(), hashlib.sha256(data).hexdigest()))


if __name__ == "__main__":
    main()
