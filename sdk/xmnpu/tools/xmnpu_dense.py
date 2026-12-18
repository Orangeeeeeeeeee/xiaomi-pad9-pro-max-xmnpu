#!/usr/bin/env python3
"""xmnpu 稠密转换算子（dense CVT ops）定义与参考实现（kc-dense-cvt）.

与 `tools/xmnpu_kernels_dense.py`（dense_cvt.elf 6 个 tile 内核）及
`tools/xmnpu_graph_compiler.py` 配套：

    op 名（canonical / 别名）     输入 -> 输出        kernel
    dense_f16_f32                  f16  -> f32        DenseF16ToF32Kernel
    dense_i8_f32 / dense_s8_f32    i8   -> f32        DenseS8ToF32Kernel
    dense_u8_f32                   u8   -> f32        DenseU8ToF32Kernel
    dense_i8_f16 / dense_s8_f16    i8   -> f16        DenseS8ToF16Kernel
    dense_u8_f16                   u8   -> f16        DenseU8ToF16Kernel
    dense_f32_f16                  f32  -> f16        DenseF32ToF16Kernel
    （另接受 dense_cvt_<name> 前缀别名，如 dense_cvt_f16_f32）

IR 节点格式（与 tile_* 节点相同）：

    {"op": "dense_f16_f32", "in": ["x"], "out": "y", "len": 512}

语义：`len` 为元素个数；内核以 512 元素为 tile 处理，R=ceil(len/512) 行
（`length = R*512`，最后一行 buffer 超出 len 的部分按 0 输入处理，输出完整
R*512 个元素）。buffer 大小：输入 N*in_elem，输出 N*out_elem，N=R*512。
TMA 描述符与 DemoAdd tile 相同：p1={512,1,1}, p2={512,R,1,1}, p3={512,1,1,1}；
block=512, dispatch=R, shared=0x20000, traversal=0。

设备 ELF 名：`dense_cvt.elf`（`artifacts/xmnpu/kernels/dense_cvt.elf`）。
"""
import os
import struct
import sys

WS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DENSE_ELF = "dense_cvt.elf"
DENSE_ELF_PATH = os.path.join(WS, "artifacts", "xmnpu", "kernels", DENSE_ELF)
DENSE_MODULE = "dense_cvt_kernel.mida"

# canonical spec（in_fmt/out_fmt 为 TMA fmt: 1=1B, 2=2B, 3=4B）
DENSE_CANONICAL = {
    "dense_f16_f32": dict(kernel="DenseF16ToF32Kernel", in_kind="f16", out_kind="f32",
                          in_elem=2, out_elem=4, in_fmt=2, out_fmt=3),
    "dense_i8_f32": dict(kernel="DenseS8ToF32Kernel", in_kind="i8", out_kind="f32",
                         in_elem=1, out_elem=4, in_fmt=1, out_fmt=3),
    "dense_u8_f32": dict(kernel="DenseU8ToF32Kernel", in_kind="u8", out_kind="f32",
                         in_elem=1, out_elem=4, in_fmt=1, out_fmt=3),
    "dense_i8_f16": dict(kernel="DenseS8ToF16Kernel", in_kind="i8", out_kind="f16",
                         in_elem=1, out_elem=2, in_fmt=1, out_fmt=2),
    "dense_u8_f16": dict(kernel="DenseU8ToF16Kernel", in_kind="u8", out_kind="f16",
                         in_elem=1, out_elem=2, in_fmt=1, out_fmt=2),
    "dense_f32_f16": dict(kernel="DenseF32ToF16Kernel", in_kind="f32", out_kind="f16",
                          in_elem=4, out_elem=2, in_fmt=3, out_fmt=2),
}

DENSE_CVT_OPS = {}
for _name, _spec in DENSE_CANONICAL.items():
    DENSE_CVT_OPS[_name] = dict(_spec)
    # dense_cvt_<rest> 前缀别名 + i8/s8 别名
    _rest = _name[len("dense_"):]
    DENSE_CVT_OPS["dense_cvt_" + _rest] = dict(_spec)
    if _rest.startswith("i8_"):
        _s = "s8_" + _rest[3:]
        DENSE_CVT_OPS["dense_" + _s] = dict(_spec)
        DENSE_CVT_OPS["dense_cvt_" + _s] = dict(_spec)

DENSE_TILE = 512


def dense_parse(op, nd):
    """校验并解析 dense_cvt 节点; 返回 dict(in_name, out, L, R, N, in_n, out_n, spec)."""
    if op not in DENSE_CVT_OPS:
        raise SystemExit("unsupported dense cvt op %r" % op)
    spec = DENSE_CVT_OPS[op]
    ins = nd.get("in")
    if ins is None and "input" in nd:
        ins = [nd["input"]]
    if not ins:
        raise SystemExit("dense node %r: missing in=[x]" % op)
    in_name = ins[0]
    out = nd.get("out")
    if not out:
        raise SystemExit("dense node %r: missing out" % op)
    L = int(nd.get("len", DENSE_TILE))
    if L < 1:
        raise SystemExit("dense node %r: len must be >= 1, got %d" % (op, L))
    R = max(1, (L + DENSE_TILE - 1) // DENSE_TILE)
    N = R * DENSE_TILE
    return dict(in_name=in_name, out=out, L=L, R=R, N=N,
                in_n=N * spec["in_elem"], out_n=N * spec["out_elem"], spec=spec)


def dense_tma_extra(R):
    return "512,1,1:512,%d,1,1:512,1,1,1" % R


def dense_extra(R):
    return "block=512 dispatch=%d traversal=0 shared=0x20000" % R


def dense_args(in_name, b_name, out, spec, R):
    """DemoAdd ABI 的 6 个 inline 参数: 3 TMA (A/B/C) + 3 u32."""
    te = dense_tma_extra(R)
    return ["arg=tma:%s:%d:0:%s" % (in_name, spec["in_fmt"], te),
            "arg=tma:%s:%d:1:%s" % (b_name, spec["in_fmt"], te),
            "arg=tma:%s:%d:2:%s" % (out, spec["out_fmt"], te),
            "arg=u32:0", "arg=u32:0", "arg=u32:0"]


def dense_ref(op, raw_in, n_elems):
    """纯 python 参考: 把 raw_in 前 n_elems 个元素转换为目标 dtype 的字节.

    输入不足自动补 0；输出长度 = n_elems * out_elem。
    f16 用 struct '<e' 解析（subnormal/±0/±Inf 精确），NaN 归一化为 f32 标准 NaN。
    """
    spec = DENSE_CVT_OPS[op]
    ik, ok = spec["in_kind"], spec["out_kind"]
    need = n_elems * spec["in_elem"]
    raw = raw_in[:need]
    if len(raw) < need:
        raw = raw + b"\x00" * (need - len(raw))
    out = bytearray()
    if ik == "f16":
        vals = struct.unpack("<%de" % n_elems, raw)
        if ok == "f32":
            out += struct.pack("<%df" % n_elems, *vals)
        else:
            raise SystemExit("dense_ref: unsupported %s -> %s" % (ik, ok))
    elif ik == "f32":
        if ok == "f16":
            try:
                import numpy as np
                out += np.frombuffer(raw, dtype="<f4").astype("<f2").tobytes()
            except ImportError:
                vals = struct.unpack("<%df" % n_elems, raw)
                # struct '<e' raises OverflowError for finite > 65504; IEEE RNE
                # maps magnitudes >= 65520 to inf (ties-to-even at the boundary).
                packed = []
                for v in vals:
                    if v == float("inf") or v == float("-inf") or v != v:
                        packed.append(v)
                    elif abs(v) >= 65520.0:
                        packed.append(float("inf") if v > 0 else float("-inf"))
                    else:
                        packed.append(v)
                out += struct.pack("<%de" % n_elems, *packed)
        else:
            raise SystemExit("dense_ref: unsupported %s -> %s" % (ik, ok))
    elif ik in ("i8", "u8"):
        ch = "b" if ik == "i8" else "B"
        vals = struct.unpack("<%d%s" % (n_elems, ch), raw)
        if ok == "f32":
            out += struct.pack("<%df" % n_elems, *[float(v) for v in vals])
        elif ok == "f16":
            out += struct.pack("<%de" % n_elems, *[float(v) for v in vals])
        else:
            raise SystemExit("dense_ref: unsupported %s -> %s" % (ik, ok))
    else:
        raise SystemExit("dense_ref: unsupported input kind %r" % ik)
    return bytes(out)


def dense_listing():
    """打印 canonical op / kernel / 宽度/格式表."""
    for name, spec in DENSE_CANONICAL.items():
        print("%-14s -> %-22s %s(%dB,fmt%d) -> %s(%dB,fmt%d)" % (
            name, spec["kernel"], spec["in_kind"], spec["in_elem"], spec["in_fmt"],
            spec["out_kind"], spec["out_elem"], spec["out_fmt"]))


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--selftest":
        # 与 numpy 逐字节对拍（若 numpy 可用）
        import random
        rnd = random.Random(1234)
        a8 = bytes(rnd.randrange(256) for _ in range(512))
        a16 = struct.pack("<512e", *[float((i * 37 % 200) - 100) * 0.25 for i in range(512)])
        for op in DENSE_CANONICAL:
            spec = DENSE_CANONICAL[op]
            n = 512
            if spec["in_kind"] == "f16":
                src = a16
            elif spec["in_kind"] == "f32":
                src = struct.pack("<512f", *[float((i * 37 % 200) - 100) * 0.25 for i in range(512)])
            else:
                src = a8
            got = dense_ref(op, src, n)
            assert len(got) == n * spec["out_elem"], (op, len(got))
        try:
            import numpy as np
            f16v = np.frombuffer(a16, dtype=np.float16)
            assert np.frombuffer(dense_ref("dense_f16_f32", a16, 512), dtype=np.float32).tobytes() == f16v.astype(np.float32).tobytes()
            s8v = np.frombuffer(a8, dtype=np.int8).astype(np.float32)
            assert np.frombuffer(dense_ref("dense_i8_f32", a8, 512), dtype=np.float32).tobytes() == s8v.tobytes()
            u8v = np.frombuffer(a8, dtype=np.uint8).astype(np.float32)
            assert np.frombuffer(dense_ref("dense_u8_f32", a8, 512), dtype=np.float32).tobytes() == u8v.tobytes()
            s8h = np.frombuffer(a8, dtype=np.int8).astype(np.float16)
            assert np.frombuffer(dense_ref("dense_i8_f16", a8, 512), dtype=np.float16).tobytes() == s8h.tobytes()
            u8h = np.frombuffer(a8, dtype=np.uint8).astype(np.float16)
            assert np.frombuffer(dense_ref("dense_u8_f16", a8, 512), dtype=np.float16).tobytes() == u8h.tobytes()
            f32v = np.linspace(-70000, 70000, 512, dtype=np.float32)
            assert np.frombuffer(dense_ref("dense_f32_f16", f32v.tobytes(), 512), dtype=np.float16).tobytes() == f32v.astype(np.float16).tobytes()
        except ImportError:
            print("numpy not available; skipped numpy cross-check")
        print("xmnpu_dense selftest: OK (%d names, %d canonical)" % (len(DENSE_CVT_OPS), len(DENSE_CANONICAL)))
    else:
        dense_listing()
