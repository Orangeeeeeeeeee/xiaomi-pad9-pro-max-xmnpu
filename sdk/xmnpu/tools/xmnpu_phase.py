#!/usr/bin/env python3
"""xmnpu 2x2 phase 抽取/交错写回算子定义、参考实现与内核仿真 (kc-phase-io).

与 tools/xmnpu_kernels_phase.py（按 dir/W/C 特化的 512-lane f16 tile 内核）及
tools/xmnpu_graph_compiler.py 配套：

    op 名 (canonical / 别名)                 方向            内核
    phase_deint_f16 / phase_extract_f16      NHWC -> 4 相位  PhaseDeintF16_W{W}_C{C}Kernel
    phase_int_f16                           4 相位 -> NHWC  PhaseIntF16_W{W}_C{C}Kernel

    (别名: dense_phase_deint_f16 / deinterleave_2x2_f16 / dense_phase_int_f16 /
           interleave_2x2_f16 / phase_deinterleave_f16)

语义（H、W 必须为偶数，C>=1，W*C <= 2048；H 任意偶数）：
  * deint: 输入 [H,W,C] f16 (NHWC, 连续) -> 输出 [4][H/2][W/2][C] f16，
      相位 p = py*2 + px 对应行 y=2*y2+py、列 x=2*x2+px 的像素，4 个相位平面
      按 p=0..3 连续存放（每平面 [H/2,W/2,C] 连续）。
  * int  : 输入 [4][H/2][W/2][C] f16 -> 输出 [H,W,C] f16，把 4 相位按 2x2 交织写回。
  * 两个方向互为逆运算（偶 H/W，任意 C，含非 2 次幂 C；全宽，无 gather K 限制）。

IR 节点格式：
    {"op": "phase_deint_f16", "in": ["x"], "out": "y", "H": 32, "W": 64, "C": 16}
    {"op": "phase_int_f16",  "in": ["ph"], "out": "y", "H": 32, "W": 64, "C": 16}
缓冲字节数 = H*W*C*2；块 (block) = 行对 y2∈[0,H/2)，dispatch = H/2，
H2 不进入内核 body（同一 ELF 可用于任意偶 H，只要 H>=2）。
内核要求所有块的 TMA 描述符:
  deint: A(rowpair)  P1={2WC,H2,1} P2={2WC,H2,1,1} P3={2WC,1,1,1}  gid0
         C(phases)   P1={Rrow,H2,4} P2={Rrow,H2,4,1} P3={Rrow,1,4,1} gid2
  int  : A(phases)   P1={Rrow,H2,4} P2={Rrow,H2,4,1} P3={Rrow,1,4,1} gid0
         C(rowpair)  P1={2WC,H2,1} P2={2WC,H2,1,1} P3={2WC,1,1,1}   gid2
  B(dummy, gid1) = rowpair 形状；extra: block=512 dispatch=H2 traversal=0 shared=0x20000
  (Rrow = (W/2)*C)
设备 ELF: 每图按用到的 (dir,W,C) 集合生成 `phase_<md5[:8]>.elf`（无固定预编译）。

自测:
  python3 tools/xmnpu_phase.py --selftest
  python3 tools/xmnpu_phase.py --sim H:W:C[:dir]   # kfn 指令级仿真 vs numpy ref
"""
import argparse
import hashlib
import os
import struct
import sys

import numpy as np

WS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

PHASE_CANONICAL = {
    "phase_deint_f16": dict(dir="deint", in_elem=2, out_elem=2, fmt=2),
    "phase_int_f16": dict(dir="int", in_elem=2, out_elem=2, fmt=2),
}
PHASE_OPS = {}
for _n, _s in PHASE_CANONICAL.items():
    PHASE_OPS[_n] = dict(_s, canonical=_n)
    PHASE_OPS["dense_" + _n] = dict(_s, canonical=_n)
PHASE_OPS["phase_extract_f16"] = dict(PHASE_CANONICAL["phase_deint_f16"], canonical="phase_deint_f16")
PHASE_OPS["phase_deinterleave_f16"] = dict(PHASE_CANONICAL["phase_deint_f16"], canonical="phase_deint_f16")
PHASE_OPS["deinterleave_2x2_f16"] = dict(PHASE_CANONICAL["phase_deint_f16"], canonical="phase_deint_f16")
PHASE_OPS["interleave_2x2_f16"] = dict(PHASE_CANONICAL["phase_int_f16"], canonical="phase_int_f16")


def kernel_name(dirn, W, C):
    import xmnpu_kernels_phase as KB
    return KB.kernel_name(dirn, W, C)


def phase_parse(op, nd):
    """校验并解析 phase 节点; 返回 dict(in_name,out,dir,H,W,C,H2,Rrow,nbytes,kernel)."""
    if op not in PHASE_OPS:
        raise SystemExit("unsupported phase op %r" % op)
    spec = PHASE_OPS[op]
    dirn = spec["dir"]
    ins = nd.get("in")
    if ins is None and "input" in nd:
        ins = [nd["input"]]
    if not ins:
        raise SystemExit("phase node %r: missing in=[x]" % op)
    in_name = ins[0]
    out = nd.get("out")
    if not out:
        raise SystemExit("phase node %r: missing out" % op)
    try:
        H, W, C = int(nd["H"]), int(nd["W"]), int(nd["C"])
    except KeyError as e:
        raise SystemExit("phase node %r: missing %s" % (op, e))
    if H < 2 or H % 2:
        raise SystemExit("phase %r: H=%d must be even >=2" % (op, H))
    if W < 2 or W % 2:
        raise SystemExit("phase %r: W=%d must be even >=2" % (op, W))
    if C < 1:
        raise SystemExit("phase %r: C=%d must be >=1" % (op, C))
    if W * C > 2048:
        raise SystemExit("phase %r: W*C=%d > 2048 (row-pair box 2*W*C f16 exceeds 8KB TMA window)" % (op, W * C))
    H2 = H // 2
    Rrow = (W // 2) * C
    nbytes = H * W * C * 2
    return dict(in_name=in_name, out=out, dir=dirn, H=H, W=W, C=C, H2=H2,
                Rrow=Rrow, nbytes=nbytes, canonical=spec["canonical"],
                kernel=import_kernel_name(dirn, W, C))


def import_kernel_name(dirn, W, C):
    import xmnpu_kernels_phase as KB
    return KB.kernel_name(dirn, W, C)


def shape_nbytes(H, W, C):
    return H * W * C * 2


def _tma_rowpair(W, C, H2):
    e = 2 * W * C
    return "%d,%d,1:%d,%d,1,1:%d,1,1,1" % (e, H2, e, H2, e)


def _tma_phases(W, C, H2):
    r = (W // 2) * C
    return "%d,%d,4:%d,%d,4,1:%d,1,4,1" % (r, H2, r, H2, r)


def phase_args(ps, in_name, b_name, out):
    """6 个 inline 参数: A TMA gid0, B(dummy) TMA gid1, C TMA gid2, 3x u32=0."""
    W, C, H2, dirn = ps["W"], ps["C"], ps["H2"], ps["dir"]
    row = _tma_rowpair(W, C, H2)
    ph = _tma_phases(W, C, H2)
    if dirn == "deint":
        a_te, c_te = row, ph
    else:
        a_te, c_te = ph, row
    return ["arg=tma:%s:2:0:%s" % (in_name, a_te),
            "arg=tma:%s:2:1:%s" % (b_name, row),
            "arg=tma:%s:2:2:%s" % (out, c_te),
            "arg=u32:0", "arg=u32:0", "arg=u32:0"]


def phase_extra(H2):
    return "block=512 dispatch=%d traversal=0 shared=0x20000" % H2


def phase_ref(op, raw_in, H, W, C):
    """numpy 参考: 返回输出 f16 字节 (H*W*C*2)."""
    spec = PHASE_OPS[op]
    dirn = spec["dir"]
    n = H * W * C
    raw = bytes(raw_in)[:n * 2].ljust(n * 2, b"\x00")
    a = np.frombuffer(raw, dtype="<f2")
    if dirn == "deint":
        x = a.reshape(H, W, C)
        parts = []
        for p in range(4):
            py, px = p // 2, p % 2
            parts.append(x[py::2, px::2, :].reshape(-1))
        out = np.concatenate(parts)
    else:
        ph = a.reshape(4, H // 2, W // 2, C)
        x = np.empty((H, W, C), dtype="<f2")
        for p in range(4):
            py, px = p // 2, p % 2
            x[py::2, px::2, :] = ph[p]
        out = x.reshape(-1)
    return out.astype("<f2").tobytes()


# ---------------------------------------------------------------------------
# 指令级仿真 (验证 body 指令序列 + 偏移公式; 不需设备)
# ---------------------------------------------------------------------------
def _decode_word(w):
    b7 = (w >> 56) & 0xFF
    b6h = (w >> 52) & 0xF
    op = (b7 << 4) | b6h
    b4 = (w >> 32) & 0xFF
    low = w & 0xFFFFFFFF
    b6l = (w >> 48) & 0xF
    b5h = (w >> 44) & 0xF
    reg = (b6l << 4) | b5h
    return op, b4, low, reg


def _f32_view(u32):
    return u32.view(np.float32)


def _u32_of_f32(f):
    return np.asarray(f, dtype=np.float32).view(np.uint32)


def simulate_kernel(dirn, W, C, raw_in, H):
    """指令级仿真完整张量 (逐 block); 返回输出字节 (与 phase_ref 可比)."""
    import xmnpu_kernels_phase as KB
    raw_in = bytes(raw_in)
    H2 = H // 2
    body = KB.body_words(dirn, W, C)
    Rrow = (W // 2) * C
    WC = W * C
    boxC = 8 * Rrow
    out = bytearray(H * W * C * 2)
    for b in range(H2):
        # 每个 block 独立仿真 (ds_np 视图在循环内创建)
        ob = _sim_block2(dirn, W, C, body, raw_in, H, H2, b)
        if dirn == "deint":
            for p in range(4):
                dst = ((p * H2 + b) * Rrow) * 2
                src = p * Rrow * 2
                out[dst:dst + Rrow * 2] = ob[src:src + Rrow * 2]
        else:
            dst = (2 * b * WC) * 2
            out[dst:dst + 2 * WC * 2] = ob[:2 * WC * 2]
    return bytes(out)


def _sim_block2(dirn, W, C, body_words, raw_in, H, H2, b):
    Rrow = (W // 2) * C
    WC = W * C
    ds = bytearray(0x20000)
    ds_np = np.frombuffer(ds, dtype=np.uint8)
    x = np.frombuffer(raw_in, dtype=np.uint8)
    if dirn == "deint":
        off0 = 2 * b * WC * 2
        n = 2 * WC * 2
        ds_np[0:n] = x[off0:off0 + n]
    else:
        for p in range(4):
            src = ((p * H2 + b) * Rrow) * 2
            dst = p * Rrow * 2
            ds_np[dst:dst + Rrow * 2] = x[src:src + Rrow * 2]
    ds_np[0x4000:0x4000 + 0x2000] = 0
    v = [np.zeros(512, dtype=np.uint32) for _ in range(16)]
    for w in body_words:
        op, b4, low, reg = _decode_word(w)
        if op in (0xD60, 0xD40):
            continue
        if op == 0x702 and b4 == 0x02:
            v[reg][:] = np.uint32(low)
        elif op == 0x602:
            sa = low & 0xF
            sb = (low >> 12) & 0xF
            if b4 == 0x33:
                code = int(v[sb][0])
                ar = np.arange(512, dtype=np.uint32)
                v[reg] = (ar * np.uint32(1 << code)).astype(np.uint32)
            elif b4 == 0x14:
                v[reg] = (v[sa] + v[sb]).astype(np.uint32)
            elif b4 == 0x00:
                fa = np.frombuffer(v[sa].tobytes(), dtype="<f4")
                fb = np.frombuffer(v[sb].tobytes(), dtype="<f4")
                v[reg] = (fa * fb).astype("<f4").view(np.uint32).copy()
            elif b4 == 0x01:
                fa = np.frombuffer(v[sa].tobytes(), dtype="<f4")
                fb = np.frombuffer(v[sb].tobytes(), dtype="<f4")
                v[reg] = (fa + fb).astype("<f4").view(np.uint32).copy()
            elif b4 == 0x0E:
                v[reg] = ((v[sa].astype(np.uint64) * v[sb].astype(np.uint64)) & 0xFFFFFFFF).astype(np.uint32)
            elif b4 == 0x1A:
                v[reg] = (v[sa] - v[sb]).astype(np.uint32)
            elif b4 == 0x1D:
                v[reg] = np.minimum(v[sa].astype(np.int32), v[sb].astype(np.int32)).astype(np.uint32)
            elif b4 == 0x1F:
                v[reg] = np.maximum(v[sa].astype(np.int32), v[sb].astype(np.int32)).astype(np.uint32)
            elif b4 == 0x31:
                v[reg] = v[sb].copy()
            else:
                raise AssertionError("sim: unhandled 602/%02x" % b4)
        elif op == 0x758 and b4 == 0x0B:
            src = low & 0xF
            v[reg] = v[src].astype(np.int32).astype("<f4").view(np.uint32).copy()
        elif op == 0x756 and b4 == 0x0C:
            src = low & 0xF
            fa = np.frombuffer(v[src].tobytes(), dtype="<f4")
            v[reg] = np.rint(fa).astype(np.int32).astype(np.uint32)
        elif op == 0xA00:
            T = (low >> 12) & 0xF
            offs = v[T].astype(np.int64)
            b0 = ds_np[offs]; b1 = ds_np[offs + 1]
            v[reg] = (b0.astype(np.uint32) | (b1.astype(np.uint32) << 8))
        elif op == 0xA20:
            T = (low >> 12) & 0xF
            offs = v[T].astype(np.int64)
            lo = (v[reg] & 0xFFFF).astype(np.uint16)
            ds_np[offs] = (lo & 0xFF).astype(np.uint8)
            ds_np[offs + 1] = (lo >> 8).astype(np.uint8)
        else:
            raise AssertionError("sim: unhandled op 0x%x b4=0x%x low=0x%x" % (op, b4, low))
    return bytes(ds[0x4000:0x4000 + 8 * Rrow])


# ---------------------------------------------------------------------------
# 图编译器接口 (elem ELF 同样模式)
# ---------------------------------------------------------------------------
def collect_cfgs(nodes):
    cfgs = {}
    for nd in nodes:
        if nd.get("op") in PHASE_OPS:
            ps = phase_parse(nd["op"], nd)
            cfgs[(ps["dir"], ps["W"], ps["C"])] = dict(dir=ps["dir"], W=ps["W"], C=ps["C"])
    return cfgs


def elf_name(cfgs):
    if not cfgs:
        return None
    keys = sorted(cfgs.keys())
    h = hashlib.md5(repr(keys).encode()).hexdigest()[:8]
    return "phase_%s.elf" % h


def phase_elf_name(ir):
    cfgs = collect_cfgs(ir.get("nodes", []))
    return elf_name(cfgs)


def phase_elf_bytes(compiled):
    cfgs = compiled.get("phase_configs") or {}
    if not cfgs:
        return None
    import xmnpu_kernels_phase as KB
    return KB.build_elf_bytes([cfgs[k] for k in sorted(cfgs)])


def write_phase_elf(compiled, out_dir):
    data = phase_elf_bytes(compiled)
    if data is None:
        return None
    os.makedirs(out_dir, exist_ok=True)
    name = compiled["phase_elf"]
    p = os.path.join(out_dir, name)
    if not (os.path.exists(p) and open(p, "rb").read() == data):
        with open(p, "wb") as f:
            f.write(data)
    return p, data


def _selftest():
    rng = np.random.default_rng(20261218)
    import xmnpu_kernels_phase as KB
    shapes = [(2, 4, 1), (4, 6, 3), (6, 12, 5), (8, 16, 8), (4, 64, 16),
              (2, 128, 4), (4, 128, 8), (2, 2, 1024), (4, 4, 512),
              (2, 126, 8), (6, 100, 5), (2, 2, 1000), (6, 100, 14)]
    for (H, W, C) in shapes:
        n = H * W * C
        raw = rng.integers(0, 65536, size=n, dtype=np.uint16).astype("<u2").tobytes()
        for op, dirn in (("phase_deint_f16", "deint"), ("phase_int_f16", "int")):
            if dirn == "int":
                # interleave 输入须是 deint 形状的相位平面数据 (同长度随机即可)
                pass
            ref = phase_ref(op, raw, H, W, C)
            got = simulate_kernel(dirn, W, C, raw, H)
            assert got == ref, "sim mismatch %s H=%d W=%d C=%d" % (dirn, H, W, C)
    # 互逆性 + 别名
    for (H, W, C) in [(4, 16, 8), (6, 12, 5), (2, 2, 1024), (8, 100, 3)]:
        n = H * W * C
        raw = rng.integers(0, 65536, size=n, dtype=np.uint16).astype("<u2").tobytes()
        d = phase_ref("phase_deint_f16", raw, H, W, C)
        b = phase_ref("phase_int_f16", d, H, W, C)
        assert b == raw, "inverse fail H=%d W=%d C=%d" % (H, W, C)
        assert phase_ref("dense_phase_deint_f16", raw, H, W, C) == d
        assert phase_ref("interleave_2x2_f16", d, H, W, C) == b
    # parse / args sanity
    ps = phase_parse("phase_int_f16", {"op": "phase_int_f16", "in": ["x"], "out": "y",
                                        "H": 4, "W": 64, "C": 16})
    assert ps["H2"] == 2 and ps["Rrow"] == 512 and ps["nbytes"] == 4 * 64 * 16 * 2
    args = phase_args(ps, "x", "xb", "y")
    assert len(args) == 6 and "tma:x:2:0:" in args[0] and "tma:y:2:2:" in args[2]
    assert "512,2,4:" in args[0] and "2048,2,1:" in args[2], args
    # ELF
    data = KB.build_elf_bytes([dict(dir="int", W=64, C=16), dict(dir="deint", W=64, C=16)])
    import xmnpu_elf
    m = xmnpu_elf.MidaElf.parse(data)
    assert [k.name for k in m.kernels] == ["PhaseDeintF16_W64_C16Kernel", "PhaseIntF16_W64_C16Kernel"], [k.name for k in m.kernels]
    print("xmnpu_phase selftest: OK (sim==ref on %d shapes, inverse+alias+ELF ok)" % (len(shapes) * 2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--sim", help="H:W:C[:dir] 指令级仿真自检")
    a = ap.parse_args()
    if a.sim:
        parts = a.sim.split(":")
        H, W, C = [int(x) for x in parts[:3]]
        dirn = parts[3] if len(parts) > 3 else "deint"
        rng = np.random.default_rng(1)
        raw = rng.integers(0, 65536, size=H * W * C, dtype=np.uint16).astype("<u2").tobytes()
        got = simulate_kernel(dirn, W, C, raw, H)
        ref = phase_ref("phase_%s_f16" % dirn, raw, H, W, C)
        print("sim %s H=%d W=%d C=%d: %s" % (dirn, H, W, C, "PASS" if got == ref else "FAIL"))
        return 0 if got == ref else 1
    if a.selftest:
        _selftest()
    return 0


if __name__ == "__main__":
    sys.exit(main())
