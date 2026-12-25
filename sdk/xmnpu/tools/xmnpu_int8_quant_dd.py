#!/usr/bin/env python3
"""Int8QuantDdU8Kernel: strict DD quantize f32 -> u8 (独立 ELF int8_quant_dd.elf).

语义（与 xmnpu_onnx_int8 / ReferenceEvaluator golden 对齐，逐位安全域见 notes）：
    q = rint_even(clamp(f32(x / scale), -1024, 1024))
    y = clip(s32(q) + zp, 0, 255)
其中 x/scale 用 Dekker DD 乘法 x*(ih+il) 约 48-bit 精度（~2^-47 相对；并非
~106 bit），再舍入到 f32，使 q 匹配 numpy/golden 的 `np.rint(f32(x/scale))`
（真实 19 节点/near-half ±256ulp/随机 7.66M + kc-ir 独立 3.1M 例 0 mismatch；
属经验验证，非形式证明）。

内核 ABI（TMA）：
  A = x f32（512 elems/block，fmt=3, gid 0），B = zp 常数 f32 行（512 elems/block,
  replicated R 行，fmt=3, gid 1），C = u8 dense（512 B/block，fmt=1, gid 2）。
  inline u32 槽 6 = ih bits（f32(1/scale)），槽 7 = il bits（f32(1/scale-ih)）。
  block=512, dispatch=R=n_blocks, traversal=0, shared=0x20000。

本模块只做离线内核生成 + numpy 指令级仿真，不改共享文件；ELF 登记/guard
需 kc-guard2 按 §9.37/§9.39 流程处理（独立 ELF，不扩展 int8_kernels.elf）。
"""
import hashlib
import os
import struct
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import xmnpu_asm as A
import xmnpu_kernels_dense as KD
import xmnpu_kernels_elem as KE
import xmnpu_tileir as TI
from xmnpu_int8_kernels import (ARG, ABI, INFO, STOCK, BODY_START, BODY_END,
                                RAMP_WORD, F32, INT, f32_bits, bits_f32, _s32_round)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ELF_DIR = os.path.join(ROOT, "artifacts", "xmnpu", "kernels")
ELF_NAME = "int8_quant_dd.elf"
MODULE_NAME = "int8_quant_dd.mida"
KERNEL_NAME = "Int8QuantDdU8Kernel"

MAGIC = 12582912.0
SPLIT = 4097.0
SCALE_CLAMP = 1024.0


def inv2(scale):
    """DD 两项倒数：ih=f32(1/s), il=f32(1/s - ih)（s 为 f32 标量）.

    边界（scale=0/inf/nan）下不抛异常：按 IEEE 语义产生 inf/nan，
    由内核的 clamp/cvt 路径给出确定结果（与 simulate_quant 一致）。
    """
    s = np.float32(scale)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        try:
            ih = np.float32(np.float32(1.0) / s)
        except Exception:
            ih = np.float32(np.nan)
        try:
            il = np.float32((1.0 / float(s)) - float(ih))
        except Exception:
            il = np.float32(0.0)
    if not np.isfinite(ih):
        il = np.float32(0.0)
    return ih, il


def quant_dd_recipe(x, scale, zp):
    """numpy 指令级配方模拟（与内核逐指令同序；意图与 candA+clamp 一致）."""
    F = np.float32
    x = np.asarray(x, dtype=F)
    ih, il = inv2(scale)

    def mul(a, b):
        return F(F(a) * F(b))

    def add(a, b):
        return F(F(a) + F(b))

    def neg(a):
        return F(F(a) * F(-1.0))

    def sub(a, b):
        return add(a, neg(b))

    def split(a):
        c = mul(SPLIT, a)
        u = sub(c, a)
        ah = sub(c, u)
        al = sub(a, ah)
        return ah, al

    def two_prod(a, b, ah, al, bh, bl):
        p = mul(a, b)
        d = sub(mul(ah, bh), p)
        d = add(d, mul(ah, bl))
        d = add(d, mul(al, bh))
        d = add(d, mul(al, bl))
        return p, d

    def two_sum(a, b):
        s = add(a, b)
        bb = sub(s, a)
        e = add(sub(a, sub(s, bb)), sub(b, bb))
        return s, e

    def dd_add(ah, al, bh, bl):
        s, e = two_sum(ah, bh)
        e = add(e, add(al, bl))
        return two_sum(s, e)

    xh, xl = split(x)
    ihh, ihl = split(ih)
    p1, e1 = two_prod(x, ih, xh, xl, ihh, ihl)
    ilh, ill = split(il)
    p2, e2 = two_prod(x, il, xh, xl, ilh, ill)
    qh, ql = dd_add(p1, e1, p2, e2)
    qf = add(qh, ql)
    qf = F(np.minimum(np.maximum(qf, F(-SCALE_CLAMP)), F(SCALE_CLAMP)))
    q0 = sub(add(qf, F(MAGIC)), F(MAGIC))
    yf = add(q0, F(np.float32(zp)))
    # f32 -> s32 RNE 饱和（756/0c）
    r = np.rint(yf.astype(np.float64))
    r = np.clip(r, -2147483648.0, 2147483647.0).astype(np.int64)
    return np.clip(r, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------------------
# kernel emitter
# ---------------------------------------------------------------------------
class _KB:
    def __init__(self, p):
        self.p = p
        # v0 ramp, v11=-1.0, v12=zp, v13=ih, v14=il, v15=0
        self.free = list(range(2, 11))

    def alloc(self):
        if not self.free:
            raise RuntimeError("vreg exhausted")
        return self.free.pop()

    def rel(self, *rs):
        for r in rs:
            if r is not None and r not in self.free:
                self.free.append(r)
        # keep deterministic ordering: prefer high regs? pop last; sort ascending
        self.free.sort(reverse=True)

    def _emit(self, b4, dst, a, b):
        self.p.w.append(A.vec_binary(b4, reg=dst, src_a=a, src_b=b, mode=1))
        self.p.w.append(A.sync())
        self.p.ops.append(("f2", b4, dst, a, b))

    def mul(self, a, b):
        d = self.alloc()
        self._emit(F32["f32_mul"], d, a, b)
        return d

    def add(self, a, b):
        d = self.alloc()
        self._emit(F32["f32_add"], d, a, b)
        return d

    def add_inplace(self, a, b):
        """a <- a + b (in place)."""
        self._emit(F32["f32_add"], a, a, b)
        return a

    def mul_add_inplace(self, acc, a, b):
        t = self.mul(a, b)
        self.add_inplace(acc, t)
        self.rel(t)
        return acc

    def fmin(self, a, b):
        d = self.alloc()
        self._emit(F32["f32_min"], d, a, b)
        return d

    def fmax(self, a, b):
        d = self.alloc()
        self._emit(F32["f32_max"], d, a, b)
        return d

    def const(self, val):
        d = self.alloc()
        self.p.movi_f(d, val)
        return d

    def sub(self, a, b):
        nb = self.mul(11, b)
        d = self.add(a, nb)
        self.rel(nb)
        return d

    def sub_inplace(self, a, b):
        """a <- a - b (in place)."""
        nb = self.mul(11, b)
        self.add_inplace(a, nb)
        self.rel(nb)
        return a

    def split(self, a, split_reg):
        c = self.mul(split_reg, a)
        u = self.sub(c, a)
        ah = self.sub(c, u)
        self.rel(c, u)
        al = self.sub(a, ah)
        return ah, al

    def two_prod(self, a, b, ah, al, bh, bl):
        p = self.mul(a, b)
        e = self.mul(ah, bh)
        self.sub_inplace(e, p)
        self.mul_add_inplace(e, ah, bl)
        self.mul_add_inplace(e, al, bh)
        self.mul_add_inplace(e, al, bl)
        return p, e

    def two_sum(self, a, b):
        """Returns (s,e); consumes (frees) a and b."""
        s = self.add(a, b)
        bb = self.sub(s, a)
        t1 = self.sub(s, bb)
        # t1 <- a - t1 (in place)
        nb = self.mul(11, t1)
        self._emit(F32["f32_add"], t1, a, nb)
        self.rel(nb)
        t3 = self.sub(b, bb)
        e = self.add(t1, t3)
        self.rel(bb, t1, t3, a, b)
        return s, e

    def dd_add(self, a, b, c, d):
        """DD add (ah,al)+(bh,bl); consumes all 4 inputs."""
        s, e = self.two_sum(a, c)
        bd = self.add(b, d)
        self.rel(b, d)
        e2 = self.add(e, bd)
        self.rel(e, bd)
        out = self.two_sum(s, e2)
        return out


def quant_dd_prog():
    p = KE.Prog() if hasattr(KE, "Prog") else None
    # reuse int8_kernels.Prog (same class)
    from xmnpu_int8_kernels import Prog
    p = Prog()
    # prologue: ramp i, offsets, TMA loads
    p.movi_v(1, 0, sync=False)
    p.w.append(RAMP_WORD)                     # v0 = i (lane)
    # v8 = 4i
    p.w.append(A.vec_binary(INT["add"], reg=8, src_a=0, src_b=0, mode=1)); p.sync()
    p.w.append(A.vec_binary(INT["add"], reg=8, src_a=8, src_b=8, mode=1)); p.sync()
    # v9 = 4i + 0x2000
    p.movi_v(2, 0x2000)
    p.w.append(A.vec_binary(INT["add"], reg=9, src_a=8, src_b=2, mode=1)); p.sync()
    # load A=x -> v1, B=zp f32 row -> v12
    p.load4(1, 8)
    p.load4(12, 9)
    p.tma_sync()
    p.sync()
    # v11 = -1.0; v13=ih, v14=il, v15=0 from presave
    p.movi_f(11, -1.0)
    kb = _KB(p)
    # SPLIT constant reg (keep across both splits? use one holder without allocator)
    split_reg = kb.alloc()
    p.movi_f(split_reg, SPLIT)
    # splits
    xh, xl = kb.split(1, split_reg)
    ihh, ihl = kb.split(13, split_reg)
    p1, e1 = kb.two_prod(1, 13, xh, xl, ihh, ihl)
    kb.rel(ihh, ihl)
    ilh, ill = kb.split(14, split_reg)
    kb.rel(split_reg)
    p2, e2 = kb.two_prod(1, 14, xh, xl, ilh, ill)
    kb.rel(ilh, ill, xh, xl, 1)
    qh, ql = kb.dd_add(p1, e1, p2, e2)
    qf = kb.add(qh, ql)
    kb.rel(qh, ql)
    # clamp [-1024, 1024]
    cneg = kb.const(-SCALE_CLAMP)
    q1 = kb.fmax(qf, cneg)
    kb.rel(qf, cneg)
    cpos = kb.const(SCALE_CLAMP)
    q2 = kb.fmin(q1, cpos)
    kb.rel(q1, cpos)
    # magic round: (q + MAGIC) - MAGIC
    mag = kb.const(MAGIC)
    t = kb.add(q2, mag)
    kb.rel(q2)
    nmag = kb.const(-MAGIC)
    q0 = kb.add(t, nmag)
    kb.rel(t, mag, nmag)
    # + zp (f32)
    yf = kb.add(q0, 12)
    kb.rel(q0)
    # cvt f32->s32 (dest may reuse same reg; Prog.cvt appends op)
    p.cvt("f32_s32", yf, yf)
    # clamp [0,255] s32
    p.iop("smax", yf, yf, 15)     # v15 = 0
    z255 = kb.alloc()
    p.movi_i(z255, 255)
    p.iop("smin", yf, yf, z255)
    kb.rel(z255)
    # sync nop sync
    p.sync(); p.nop(); p.sync()
    # store offset v0 = i | 0x4000
    p.movi_i(2, 0x4000)
    p.w.append(A.vec_binary(INT["or"], reg=0, src_a=0, src_b=2, mode=1)); p.sync()
    p.store_u8(yf, 0)
    p.store_tail()
    return p


def quant_dd_words():
    p = quant_dd_prog()
    pre = TI._presave_words([6, 7])
    return list(pre) + list(STOCK[:BODY_START]) + list(p.w) + list(STOCK[BODY_END:])


def build_elf_bytes():
    def _text(words):
        raw = b"".join(struct.pack("<Q", w) for w in words)
        if len(raw) % 128:
            raw += struct.pack("<Q", A.NOP_WORD) * ((128 - len(raw) % 128) // 8)
        return raw

    defs = [A.KernelDef(name=KERNEL_NAME, text=_text(quant_dd_words()),
                        abi=ABI, info=INFO, arg=ARG)]
    return A.build_elf(defs, module_name=MODULE_NAME)


# ---------------------------------------------------------------------------
# instruction-level simulation
# ---------------------------------------------------------------------------
def simulate(prog_or_words, x_bits, zp_bits, ih_bits, il_bits):
    """按 Prog.ops 逐指令仿真；输入 (R,512) uint32 位型。返回寄存器字典."""
    from xmnpu_int8_kernels import Prog
    if isinstance(prog_or_words, (list, tuple)):
        # rebuild ops not available from words; use fresh recipe via quant_dd_prog
        prog = quant_dd_prog()
    else:
        prog = prog_or_words
    x_bits = np.asarray(x_bits, dtype=np.uint32)
    shape = x_bits.shape
    regs = np.zeros((16,) + shape, dtype=np.uint32)
    lanes = np.arange(512, dtype=np.int32)
    regs[0] = np.broadcast_to(lanes.astype(np.uint32), shape)
    regs[1] = x_bits
    regs[12] = np.broadcast_to(np.uint32(zp_bits), shape)
    regs[13] = np.broadcast_to(np.uint32(ih_bits), shape)
    regs[14] = np.broadcast_to(np.uint32(il_bits), shape)
    regs[15] = 0
    for op in prog.ops:
        k = op[0]
        if k == "movi_f":
            regs[op[1]] = np.uint32(f32_bits(op[2]))
        elif k == "movi_i":
            v = int(op[2]) & 0xFFFFFFFF
            regs[op[1]] = np.uint32(v)
        elif k == "f2":
            _, b4, dst, a, b = op
            fa = regs[a].view(np.float32)
            fb = regs[b].view(np.float32)
            if b4 == 0x00:
                o = (fa * fb).astype(np.float32)
            elif b4 == 0x01:
                o = (fa + fb).astype(np.float32)
            elif b4 == 0x02:
                o = np.minimum(fa, fb).astype(np.float32)
            elif b4 == 0x03:
                o = np.maximum(fa, fb).astype(np.float32)
            else:
                raise ValueError("f2 b4 %#x" % b4)
            regs[dst] = o.view(np.uint32)
        elif k == "i2":
            _, b4, dst, a, b = op
            ia = regs[a].view(np.int32)
            ib = regs[b].view(np.int32)
            if b4 == 0x14:
                o = (ia.astype(np.int64) + ib.astype(np.int64)).astype(np.int64)
            elif b4 == 0x1a:
                o = (ia.astype(np.int64) - ib.astype(np.int64)).astype(np.int64)
            elif b4 == 0x0e:
                o = (ia.astype(np.int64) * ib.astype(np.int64)).astype(np.int64)
            elif b4 == 0x1d:
                o = np.minimum(ia, ib).astype(np.int64)
            elif b4 == 0x1f:
                o = np.maximum(ia, ib).astype(np.int64)
            elif b4 == 0x31:
                o = (regs[a] | regs[b]).astype(np.int64)
            else:
                raise ValueError("i2 b4 %#x" % b4)
            regs[dst] = (o & 0xFFFFFFFF).astype(np.uint32)
        elif k == "cvt":
            _, kind, dst, src = op
            if kind == "f32_s32":
                o = _s32_round(regs[src].view(np.float32))
                regs[dst] = o.view(np.uint32)
            elif kind == "s32_f32":
                o = regs[src].view(np.int32).astype(np.float32)
                regs[dst] = o.view(np.uint32)
            else:
                raise ValueError(kind)
        else:
            raise ValueError(k)
    return regs


def yf_reg(prog):
    """提取最后一个 s32 结果寄存器编号（cvt f32_s32 的 dst）."""
    for op in reversed(prog.ops):
        if op[0] == "cvt" and op[1] == "f32_s32":
            return op[2]
    raise RuntimeError("no cvt")


def simulate_quant(x, scale, zp):
    """高层仿真入口: x 任意 shape f32，按 512/block 仿真并返回 u8 数组（与输入同 shape）."""
    F = np.float32
    x = np.asarray(x, dtype=F).ravel()
    n = x.shape[0]
    nb = (n + 511) // 512
    pad = np.zeros(nb * 512, dtype=F)
    pad[:n] = x
    ih, il = inv2(scale)
    prog = quant_dd_prog()
    regs = simulate(prog, pad.reshape(nb, 512).view(np.uint32),
                    f32_bits(np.float32(zp)), f32_bits(ih), f32_bits(il))
    reg = yf_reg(prog)
    out = (regs[reg] & 0xFF).astype(np.uint8).reshape(nb * 512)[:n]
    return out


def gold_quant(x, scale, zp):
    """golden: xmnpu_onnx_int8 quant 语义 (f32 除法 + rint + zp + clip[0,255])."""
    F = np.float32
    x = np.asarray(x, dtype=F)
    s = F(scale)
    with np.errstate(all="ignore"):
        q = F(x / s)
        r = np.rint(q.astype(np.float64))
        r = np.clip(r, -2147483648.0, 2147483647.0).astype(np.int64)
    return np.clip(r + int(zp), 0, 255).astype(np.uint8)


def _tma_1d(name, fmt, n_blocks, gid):
    return "arg=tma:%s:%d:%d:512,1,1:512,%d,1,1:512,1,1,1" % (
        name, fmt, gid, n_blocks)



def make_gc_node(x_name, zp_name, out_name, scale, zp, n,
                 ih_bits=None, il_bits=None):
    """Build a GC node dict for the strict DD quant kernel.

    Returns a node compatible with ``xmnpu_graph_compiler.compile_graph`` plus
    the padded element count ``N``.  The caller is responsible for creating the
    replicated zp buffer and the trim ``copy2d`` nodes.
    """
    if ih_bits is None or il_bits is None:
        ih_calc, il_calc = inv2(scale)
        if ih_bits is None:
            ih_bits = f32_bits(ih_calc)
        if il_bits is None:
            il_bits = f32_bits(il_calc)
    N = ((int(n) + 511) // 512) * 512
    return {
        "op": "quant_dd_u8",
        "in": [str(x_name), str(zp_name)],
        "out": str(out_name),
        "len": int(N),
        "scale": float(scale),
        "zp": int(zp),
        "ih_bits": int(ih_bits),
        "il_bits": int(il_bits),
    }, int(N)



def build_slice(tag="mobile", out="v_input_quantized"):
    """单层量化切片 plan（1 个 quant_dd 节点，输出 padded u8，宿主侧截断）."""
    import xmnpu_int8_qdq as Q
    import xmnpu_int8_device as D
    mods = Q.load_qdq_models()
    nodes = Q.collect_nodes(mods)
    r = next(r for r in nodes if r["op"] == "quant_u8_f32"
             and r["tag"] == tag and r["out"] == out)
    ir, feed, _ = D.load_model_ir(tag)
    env = D.golden_forward(ir, feed)
    x = np.asarray(env[r["in_name"]], dtype=np.float32).ravel()
    n = x.size
    n_blocks = (n + 511) // 512
    n_pad = n_blocks * 512
    sc, zp = r["scale"], r["zp"]
    ih, il = inv2(sc)
    x_pad = np.zeros(n_pad, dtype=np.float32)
    x_pad[:n] = x
    zp_row = np.full(n_blocks * 512, np.float32(zp), dtype=np.float32)
    args = " ".join([
        _tma_1d("x_in", 3, n_blocks, 0),
        _tma_1d("zp_b", 3, n_blocks, 1),
        _tma_1d("y_pad", 1, n_blocks, 2),
        "arg=u32:%d" % f32_bits(ih),
        "arg=u32:%d" % f32_bits(il),
        "arg=u32:0",
    ])
    extra = "block=512 dispatch=%d traversal=0 shared=0x20000" % n_blocks
    lines = [
        "# xmnpu int8 quant_dd single-layer slice (%s %s)" % (tag, out),
        "buf x_in %d in" % (n_blocks * 512 * 4),
        "buf zp_b %d in" % (n_blocks * 512 * 4),
        "buf y_pad %d out" % (n_blocks * 512),
        "node n0_quant_dd %s %s %s %s" % (ELF_NAME, KERNEL_NAME, args, extra),
    ]
    plan = "\n".join(lines) + "\n"
    got_pad = simulate_quant(x, sc, zp)
    got = got_pad[:n]
    gold = np.asarray(env[r["out"]], dtype=np.uint8).ravel()
    bad = int((got != gold).sum())
    files = {
        "x_in": x_pad.astype("<f4").tobytes(),
        "zp_b": zp_row.astype("<f4").tobytes(),
    }
    return dict(tag=tag, out=out, plan=plan, files=files, n=n, n_blocks=n_blocks,
                scale=float(sc), zp=int(zp), ih_bits=f32_bits(ih),
                il_bits=f32_bits(il), gold=gold, got=got, bad=bad,
                gold_sha=hashlib.sha256(gold.tobytes()).hexdigest())


if __name__ == "__main__":
    w = quant_dd_words()
    data = build_elf_bytes()
    print("quant_dd words:", len(w), "ELF:", len(data),
          "sha256:", hashlib.sha256(data).hexdigest())
    rng = np.random.default_rng(3)
    # instruction-level simulation vs numpy recipe vs golden
    scales = [0.0235294122248888, 0.004386071115732193, 1.0 / 88.0, 0.5, 1.5, 2.0]
    total_bad_k = total_bad_g = total = 0
    for sc in scales:
        for zp in (0, 10, 119, 255):
            x = rng.normal(0, 30, 512 * 4).astype(np.float32)
            x[0] = 0.0; x[1] = -0.0; x[2] = 1e-30; x[3] = 1e30
            got = simulate_quant(x, sc, zp)
            rec = quant_dd_recipe(x, sc, zp)
            gld = gold_quant(x, sc, zp)
            total_bad_k += int((got != rec).sum())
            total_bad_g += int((got != gld).sum())
            total += x.size
    print("sim vs recipe bad:", total_bad_k, "sim vs gold bad:", total_bad_g, "/", total)
    # ties
    for sc, xs in [(1.5, [2.25, 4.5, -2.25]), (2.0, [1.0, 3.0, 5.0]),
                   (0.5, [0.75, 1.25]), (1.0, [0.5, 1.5, 2.5, 3.5])]:
        arr = np.array(xs, dtype=np.float32)
        got = simulate_quant(arr, sc, 0)
        print("ties", sc, got.tolist(), "gold", gold_quant(arr, sc, 0).tolist())
