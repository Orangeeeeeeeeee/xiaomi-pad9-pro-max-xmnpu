#!/usr/bin/env python3
"""xnnlc_fg2.py - single-subgraph full-graph NPU compiler for XRing O3 (xnnl).

Compiles the whole FSR 4.1.2 Lite graph (15 convs + 3 relu + 7 add_shift +
3 concat + 1 depth_to_space2) into ONE xnnl/mida subgraph using only verified
device primitives:

  conv      xnnlConvCreateGraph (int8, or int8->HALF cast, or int8 add-mix)
  relu      identity conv int8->HALF + Quantize(HALF->UINT8 scale=1 zp=0)
            + INT8 alias view (bit-equal to max(x,0); no Activation node)
  concat    Gather(axis=0) over a contiguous pair view [a|b] with flat
            interleave indices [t, N+t] -> NHWC [N, 2C]
  add_shift Gather pair view [a|b] -> 1x1 conv with weights 2^ea (first C
            channels) and 2^eb (second C channels), shift=eo
  d2s       Gather(axis=0) rows [4*N1, 16] -> [N0, 16]
  zero pad  (only when H1 % 4 != 0) per level-1 3x3 input:
            int8 -> HALF identity conv -> Gather valid H1 rows ->
            Quantize(HALF->INT8 scale 1 zp 0) into a pre-zeroed zero_* buffer
            (only the first H1 rows are written; no Pad node)

All intermediates live in device buffers; host only stages the zero-padded
input rows (Hp0 x W0) and crops the valid (H x W) output rows.

Plan format (little endian, magic "XNNLFG2\\0"):
  header: 8s magic, 11 u32  ver=2,H,W,Hp1,Wp1,n_bufs,n_tensors,n_convs,n_ops,
                            input_id,output_id,  u64 blob_size
  buffers[n]: u32 id, u64 bytes, u32 name_len, name bytes (pad to 4)
  tensors[n]: u32 id, cls(0=NHWC view,1=flat view,2=const), dtype,
              u32 C,H,W, u32 buf_id, u64 off, u64 bytes,
              u32 name_len, name bytes (pad to 4)
      cls 0: shape [1,H,W,C] (runtime validates conv/act/quant/pad shapes)
      cls 1: flat data view at buf+off with explicit bytes
      cls 2: const in blob at off (buf_id=0), bytes=blob len
  convs[n]: u32 ic,oc,kh,kw,stride,pad,shift,out_dtype,w_off,w_len,b_off,b_len,
            in_t,out_t, u32 name_len, name bytes (pad to 4)
  ops[n]: 12 u32 kind,a,b,out,p0..p7
      kind 1 CONV   a=conv_idx
           2 ACT    a=in_t out=out_t p0=unary(4=RELU)  [runtime supports, compiler unused]
           3 QUANT  a=in_t out=out_t p0=scale_t p1=zp_t p2=axis p3=group p4=precision
           5 GATHER a=data_t out=out_t p0=idx_t p1=crow_bytes p2=axis(0)
           6 PAD    a=in_t out=out_t p0=pad_high (int64 pads=[0,p0], axes=[1])  [runtime supports, compiler unused]
  blob: weights/biases/indices/scales (const offsets are blob offsets)
"""
import argparse
import json
import os
import struct
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import xnnlc  # read_litew1

MAGIC = b"XNNLFG2\x00"
DT_FLOAT, DT_HALF, DT_INT8, DT_UINT8, DT_INT16, DT_UINT16, DT_INT32 = 0, 1, 4, 5, 6, 7, 8
DATASIZE = {DT_FLOAT: 4, DT_HALF: 2, DT_INT8: 1, DT_UINT8: 1, DT_INT16: 2,
            DT_UINT16: 2, DT_INT32: 4}
CLS_NHWC, CLS_FLAT, CLS_CONST = 0, 1, 2
OP_CONV, OP_ACT, OP_QUANT, OP_GATHER, OP_PAD = 1, 2, 3, 5, 6
OP_NAMES = {1: "CONV", 2: "ACT", 3: "QUANT", 5: "GATHER", 6: "PAD"}


def align(x, a):
    return (x + a - 1) // a * a


class Plan:
    def __init__(self, H, W, name="fsr412_lite_fg2"):
        assert H % 2 == 0 and W % 2 == 0, "H,W must be even"
        self.name = name
        self.H, self.W = H, W
        self.H1, self.W1 = H // 2, W // 2
        self.Hp1 = align(self.H1, 4)
        self.Wp1 = self.W1
        self.Hp0, self.Wp0 = 2 * self.Hp1, 2 * self.Wp1
        self.Hpad = self.Hp1 - self.H1
        self.N0 = self.Hp0 * self.Wp0
        self.N1 = self.Hp1 * self.Wp1
        self.blob = bytearray()
        self.buffers = []          # dict(id,name,bytes)
        self.tensors = []          # dict(id,cls,dtype,C,H,W,buf,off,bytes,name)
        self.convs = []
        self.ops = []
        self.input_id = None
        self.output_id = None

    # ---- buffers / blob ----
    def new_buf(self, name, nbytes):
        assert nbytes > 0
        bid = len(self.buffers) + 1  # buffer 0 is the const blob
        self.buffers.append(dict(id=bid, name=name, bytes=int(nbytes)))
        return bid

    def buf_bytes(self, bid):
        return self.buffers[bid - 1]["bytes"]

    def blob_add(self, data, alignment=4):
        pad = (-len(self.blob)) % alignment
        self.blob += b"\x00" * pad
        off = len(self.blob)
        self.blob += bytes(data)
        return off, len(data)

    # ---- tensors ----
    def view(self, name, buf, off, H, W, C, dtype):
        nbytes = H * W * C * DATASIZE[dtype]
        assert off >= 0 and off + nbytes <= self.buf_bytes(buf), \
            (name, off, nbytes, buf, self.buf_bytes(buf))
        assert off % 64 == 0, (name, "view offset not 64B aligned", off)
        tid = len(self.tensors)
        self.tensors.append(dict(id=tid, cls=CLS_NHWC, dtype=dtype, C=C, H=H, W=W,
                                 buf=buf, off=off, bytes=nbytes, name=name))
        return tid

    def flat(self, name, buf, off, nbytes, dtype, align64=True):
        assert off >= 0 and off + nbytes <= self.buf_bytes(buf), \
            (name, off, nbytes, buf, self.buf_bytes(buf))
        if align64:
            assert off % 64 == 0, (name, "flat offset not 64B aligned", off)
        tid = len(self.tensors)
        self.tensors.append(dict(id=tid, cls=CLS_FLAT, dtype=dtype, C=0, H=0, W=0,
                                 buf=buf, off=off, bytes=nbytes, name=name))
        return tid

    def const(self, name, dtype, data):
        data = bytes(data)
        assert len(data) % DATASIZE[dtype] == 0
        off, ln = self.blob_add(data, 4096)
        tid = len(self.tensors)
        self.tensors.append(dict(id=tid, cls=CLS_CONST, dtype=dtype, C=0, H=0, W=0,
                                 buf=0, off=off, bytes=ln, name=name))
        return tid

    def const_i32(self, name, arr):
        arr = np.ascontiguousarray(arr, dtype="<i4")
        return self.const(name, DT_INT32, arr.tobytes())

    # ---- ops ----
    def op(self, kind, **kw):
        fields = [kind, kw.get("a", 0), kw.get("b", 0), kw.get("out", 0),
                  kw.get("p0", 0), kw.get("p1", 0), kw.get("p2", 0), kw.get("p3", 0),
                  kw.get("p4", 0), kw.get("p5", 0), kw.get("p6", 0), kw.get("p7", 0)]
        assert len(fields) == 12
        self.ops.append(tuple(int(v) for v in fields))

    def add_conv(self, name, in_t, out_t, ic, oc, kh, kw, stride, pad, shift,
                 w, bias, out_dtype=DT_INT8):
        w = np.ascontiguousarray(w, dtype=np.int8).reshape(-1)
        b = np.ascontiguousarray(bias, dtype="<i4").reshape(-1)
        assert w.size == oc * kh * kw * ic, (name, w.size, oc, kh, kw, ic)
        assert b.size == oc, (name, b.size, oc)
        ti, to = self.tensors[in_t], self.tensors[out_t]
        assert ti["C"] == ic and to["C"] == oc, (name, ti["C"], ic, to["C"], oc)
        woff, wlen = self.blob_add(w.tobytes(), 4)
        boff, blen = self.blob_add(b.tobytes(), 4)
        ci = len(self.convs)
        self.convs.append(dict(name=name, ic=ic, oc=oc, kh=kh, kw=kw, stride=stride,
                               pad=pad, shift=shift, out_dtype=out_dtype,
                               w_off=woff, w_len=wlen, b_off=boff, b_len=blen,
                               in_t=in_t, out_t=out_t))
        self.op(OP_CONV, a=ci, out=out_t)
        return out_t

    def add_act(self, in_t, out_t, unary=4):
        self.op(OP_ACT, a=in_t, out=out_t, p0=unary)

    def add_quant(self, in_t, out_t, scale_t, zp_t, axis=3, group=1, precision=0):
        self.op(OP_QUANT, a=in_t, out=out_t, p0=scale_t, p1=zp_t,
                p2=axis, p3=group, p4=precision)

    def add_gather(self, data_t, idx_t, out_t, crow, axis=0):
        self.op(OP_GATHER, a=data_t, out=out_t, p0=idx_t, p1=crow, p2=axis)

    def add_pad(self, in_t, out_t, pad_high):
        self.op(OP_PAD, a=in_t, out=out_t, p0=pad_high)


class Builder:
    def __init__(self, H, W, weights_path):
        self.p = Plan(H, W)
        p = self.p
        self.Wt = xnnlc.read_litew1(weights_path)
        self._pair_idx = {}
        self._q_consts = None
        Hp0, W0, Hp1, W1 = p.Hp0, p.Wp0, p.Hp1, p.Wp1
        N0, N1 = p.N0, p.N1
        # ---- buffers ----
        self.b = {}
        b = self.b
        b["br"] = p.new_buf("br", 2 * N0 * 16)            # [f1 | x0]
        b["bout"] = p.new_buf("bout", 2 * N0 * 16)        # [r | d2s]
        b["h1"] = p.new_buf("h1", N0 * 16)
        b["m1_raw"] = p.new_buf("m1_raw", N0 * 32)
        b["m1_h"] = p.new_buf("m1_h", N0 * 32 * 2)
        b["m1_r"] = p.new_buf("m1_r", N0 * 32 * 2)
        b["m1_i"] = p.new_buf("m1_i", N0 * 32)
        b["r_in"] = p.new_buf("r_in", 2 * N0 * 16)
        b["out_in"] = p.new_buf("out_in", 2 * N0 * 16)
        b["out"] = p.new_buf("out", N0 * 16)
        b["b_e0lo"] = p.new_buf("b_e0lo", 2 * N1 * 16)     # [f2_lo | d0_lo]
        b["b_c2e0hi"] = p.new_buf("b_c2e0hi", 3 * N1 * 16)  # [h2 | d0_hi | f2_hi]
        b["b_z3lo"] = p.new_buf("b_z3lo", 2 * N1 * 16)     # [e0_lo | f3_lo]
        b["b_c3z3hi"] = p.new_buf("b_c3z3hi", 3 * N1 * 16)  # [h3 | e0_hi | f3_hi]
        b["b_up"] = p.new_buf("b_up", 2 * N1 * 64)         # [up_lo | up_hi]
        b["e0lo_in"] = p.new_buf("e0lo_in", 2 * N1 * 16)
        b["c2_in"] = p.new_buf("c2_in", 2 * N1 * 16)
        b["e0hi_in"] = p.new_buf("e0hi_in", 2 * N1 * 16)
        b["c3_in"] = p.new_buf("c3_in", 2 * N1 * 16)
        b["z3lo_in"] = p.new_buf("z3lo_in", 2 * N1 * 16)
        b["z3hi_in"] = p.new_buf("z3hi_in", 2 * N1 * 16)
        b["up_in"] = p.new_buf("up_in", 2 * N1 * 64)
        b["up_sum"] = p.new_buf("up_sum", N1 * 64)
        b["m2_raw"] = p.new_buf("m2_raw", N1 * 64)
        b["m2_h"] = p.new_buf("m2_h", N1 * 64 * 2)
        b["m2_r"] = p.new_buf("m2_r", N1 * 64 * 2)
        b["m2_i"] = p.new_buf("m2_i", N1 * 64)
        b["m3_raw"] = p.new_buf("m3_raw", N1 * 64)
        b["m3_h"] = p.new_buf("m3_h", N1 * 64 * 2)
        b["m3_r"] = p.new_buf("m3_r", N1 * 64 * 2)
        b["m3_i"] = p.new_buf("m3_i", N1 * 64)
        b["z3_lo"] = p.new_buf("z3_lo", N1 * 16)
        b["z3_hi"] = p.new_buf("z3_hi", N1 * 16)
        if p.Hpad > 0:
            for ch in ("p1", "p2"):
                b[ch + "_hf"] = p.new_buf(ch + "_hf", Hp1 * W1 * 16 * 2)
                b[ch + "_hv"] = p.new_buf(ch + "_hv", p.H1 * W1 * 16 * 2)
                b[ch + "_hp"] = p.new_buf(ch + "_hp", Hp1 * W1 * 16 * 2)
                b[ch + "_q"] = p.new_buf("zero_" + ch + "_q", Hp1 * W1 * 16)
        self.Hp0, self.W0, self.Hp1, self.W1 = Hp0, W0, Hp1, W1

    # ---- graph helpers ----
    def pair_idx(self, level):
        """flat interleave indices [t, N+t] for 2N rows (gather output rows 2t,2t+1)."""
        if level not in self._pair_idx:
            N = self.p.N0 if level == 0 else self.p.N1
            t = np.arange(N, dtype=np.int64)
            d = np.empty(2 * N, dtype=np.int64)
            d[0::2] = t
            d[1::2] = N + t
            self._pair_idx[level] = self.p.const_i32("idx_pair_L%d" % level, d)
        return self._pair_idx[level]

    def q_consts(self):
        if self._q_consts is None:
            sc = self.p.const("q_scale_1.0", DT_HALF, struct.pack("<H", 0x3C00))
            zp = self.p.const("q_zp_0", DT_INT8, b"\x00")
            self._q_consts = (sc, zp)
        return self._q_consts

    def std_conv(self, cname, in_t, out_t):
        c = self.Wt[cname]
        return self.p.add_conv(cname, in_t, out_t, c["ic"], c["oc"], c["kh"], c["kw"],
                               c["stride"], c["pad"], c["shift"], c["w"], c["bias"], DT_INT8)

    def relu_block(self, raw_t, label, level):
        """int8 raw -> identity cast HALF -> Quantize UINT8(scale 1,zp 0) == max(x,0).
        UINT8 clamps to [0,255]; input x is integral in [-128,127], so result bytes
        are 0..127 and bit-identical to int8 relu_q. Returns an INT8 alias view."""
        p = self.p
        C = p.tensors[raw_t]["C"]
        assert p.tensors[raw_t]["H"] in (self.Hp0, self.Hp1)
        H, W = p.tensors[raw_t]["H"], p.tensors[raw_t]["W"]
        ident = np.zeros((C, 1, 1, C), dtype=np.int8)
        for o in range(C):
            ident[o, 0, 0, o] = 1
        z = np.zeros(C, dtype="<i4")
        h = p.view(label + "_h", self.b["%s_h" % label], 0, H, W, C, DT_HALF)
        qu = p.view(label + "_u", self.b["%s_i" % label], 0, H, W, C, DT_UINT8)
        qi = p.view(label + "_i", self.b["%s_i" % label], 0, H, W, C, DT_INT8)
        p.add_conv("cast_" + label, raw_t, h, C, C, 1, 1, 1, 0, 0, ident, z, DT_HALF)
        s = p.const(label + "_u_scale", DT_HALF, struct.pack("<H", 0x3C00))
        zz = p.const(label + "_u_zp", DT_UINT8, b"\x00")
        p.add_quant(h, qu, s, zz, axis=3, group=1, precision=0)
        return qi

    def add_shift(self, name, a, ea, b, eb, out, eo, level):
        """Gather pair view (data_a at offset, data_b=+C) -> 1x1 conv add."""
        p = self.p
        C = p.tensors[a]["C"]
        assert p.tensors[b]["C"] == C
        H, W = p.tensors[a]["H"], p.tensors[a]["W"]
        assert p.tensors[b]["H"] == H and p.tensors[b]["W"] == W
        assert p.tensors[out]["H"] == H and p.tensors[out]["W"] == W and p.tensors[out]["C"] == C
        N = H * W
        crow = C
        # infer data view buffer from the two tensor views: they must share a buffer
        ba, oa = p.tensors[a]["buf"], p.tensors[a]["off"]
        bb, ob = p.tensors[b]["buf"], p.tensors[b]["off"]
        assert bb == ba, (name, "pair tensors must share buffer")
        data = p.flat(name + "_pair", ba, oa, 2 * N * crow, DT_INT8)
        idx = self.pair_idx(level)
        tin = p.view(name + "_in", self.b[name + "_in"], 0, H, W, 2 * C, DT_INT8)
        p.add_gather(data, idx, tin, crow)
        w = np.zeros((C, 1, 1, 2 * C), dtype=np.int8)
        for o in range(C):
            w[o, 0, 0, o] = 1 << ea
            w[o, 0, 0, C + o] = 1 << eb
        p.add_conv("add_" + name, tin, out, 2 * C, C, 1, 1, 1, 0, eo, w,
                   np.zeros(C, dtype="<i4"), DT_INT8)
        return out

    def concat_pair(self, name, a, b, out, level):
        """Gather contiguous pair view [a|b] -> NHWC [N,2C]."""
        p = self.p
        C = p.tensors[a]["C"]
        assert p.tensors[b]["C"] == C and p.tensors[b]["buf"] == p.tensors[a]["buf"]
        assert p.tensors[b]["off"] == p.tensors[a]["off"] + p.tensors[a]["bytes"]
        H, W = p.tensors[a]["H"], p.tensors[a]["W"]
        assert p.tensors[b]["H"] == H and p.tensors[b]["W"] == W
        N = H * W
        data = p.flat(name + "_pair", p.tensors[a]["buf"], p.tensors[a]["off"],
                      2 * N * C, DT_INT8)
        idx = self.pair_idx(level)
        p.add_gather(data, idx, out, C)
        return out

    def relu_pad_chain(self, in_t, label):
        """in_t int8 [Hp1,W1,16] -> int8 view [Hp1,W1,16] with bottom Hpad rows zero.

        cast(int8->HALF) -> Gather valid H1*W1 rows -> Quantize(first H1 rows) into a
        zero-initialized buffer (name prefix zero_, cleared at alloc by the runtime).
        """
        p = self.p
        C = p.tensors[in_t]["C"]
        assert C == 16 and p.Hpad > 0
        H1, W1, Hp1 = p.H1, self.W1, self.Hp1
        b = self.b
        hf = p.view(label + "_hf", b[label + "_hf"], 0, Hp1, W1, C, DT_HALF)
        hv = p.view(label + "_hv", b[label + "_hv"], 0, H1, W1, C, DT_HALF)
        qv = p.view(label + "_qv", b[label + "_q"], 0, H1, W1, C, DT_INT8)
        qp = p.view(label + "_qi", b[label + "_q"], 0, Hp1, W1, C, DT_INT8)
        ident = np.zeros((C, 1, 1, C), dtype=np.int8)
        for o in range(C):
            ident[o, 0, 0, o] = 1
        p.add_conv("cast_" + label, in_t, hf, C, C, 1, 1, 1, 0, 0, ident,
                   np.zeros(C, dtype="<i4"), DT_HALF)
        # Gather valid rows [H1*W1, 16] HALF from flat [Hp1*W1, 16]
        K = H1 * W1
        idx = p.const_i32("idx_" + label + "_rows", np.arange(K, dtype=np.int64))
        dfull = p.flat(label + "_dfull", b[label + "_hf"], 0, Hp1 * W1 * C * 2, DT_HALF)
        p.add_gather(dfull, idx, hv, C * 2)
        # Quantize HALF -> INT8 scale=1 zp=0, writes only the valid H1 rows
        s = p.const(label + "_scale", DT_HALF, struct.pack("<H", 0x3C00))
        z = p.const(label + "_zp", DT_INT8, b"\x00")
        p.add_quant(hv, qv, s, z, axis=3, group=1, precision=0)
        return qp


def compile_lite(weights_path, H, W):
    B = Builder(H, W, weights_path)
    p = B.p
    b = B.b

    def v(name, buf, off, C, level, dtype=DT_INT8):
        HH, WW = (p.Hp0, p.Wp0) if level == 0 else (p.Hp1, p.Wp1)
        return p.view(name, b[buf], off, HH, WW, C, dtype)

    # ---- level-0 views ----
    x0 = v("x0", "br", p.N0 * 16, 16, 0)
    f1 = v("f1", "br", 0, 16, 0)
    r = v("r", "bout", 0, 16, 0)
    d2s = v("d2s", "bout", p.N0 * 16, 16, 0)
    out_t = v("out", "out", 0, 16, 0)
    h1 = v("h1", "h1", 0, 16, 0)
    m1_raw = v("m1_raw", "m1_raw", 0, 32, 0)
    # ---- level-1 views ----
    f2_lo = v("f2_lo", "b_e0lo", 0, 16, 1)
    d0_lo = v("d0_lo", "b_e0lo", p.N1 * 16, 16, 1)
    h2 = v("h2", "b_c2e0hi", 0, 16, 1)
    d0_hi = v("d0_hi", "b_c2e0hi", p.N1 * 16, 16, 1)
    f2_hi = v("f2_hi", "b_c2e0hi", 2 * p.N1 * 16, 16, 1)
    e0_lo = v("e0_lo", "b_z3lo", 0, 16, 1)
    f3_lo = v("f3_lo", "b_z3lo", p.N1 * 16, 16, 1)
    h3 = v("h3", "b_c3z3hi", 0, 16, 1)
    e0_hi = v("e0_hi", "b_c3z3hi", p.N1 * 16, 16, 1)
    f3_hi = v("f3_hi", "b_c3z3hi", 2 * p.N1 * 16, 16, 1)
    up_lo = v("up_lo", "b_up", 0, 64, 1)
    up_hi = v("up_hi", "b_up", p.N1 * 64, 64, 1)
    z3_lo = v("z3_lo", "z3_lo", 0, 16, 1)
    z3_hi = v("z3_hi", "z3_hi", 0, 16, 1)
    m2_raw = v("m2_raw", "m2_raw", 0, 64, 1)
    m3_raw = v("m3_raw", "m3_raw", 0, 64, 1)
    up_sum = v("up_sum", "up_sum", 0, 64, 1)
    c2 = v("c2", "c2_in", 0, 32, 1)
    c3 = v("c3", "c3_in", 0, 32, 1)

    p.input_id = x0
    p.output_id = out_t

    # ---- level 0 ----
    B.std_conv("l1_c3", x0, h1)
    B.std_conv("l1_e", h1, m1_raw)
    m1 = B.relu_block(m1_raw, "m1", 0)
    B.std_conv("l1_f", m1, f1)
    B.add_shift("r", f1, 1, x0, 0, r, 1, 0)
    B.std_conv("l1_d_lo", r, d0_lo)
    B.std_conv("l1_d_hi", r, d0_hi)

    # ---- level 1 ----
    if p.Hpad > 0:
        d0_lo_c3 = B.relu_pad_chain(d0_lo, "p1")
    else:
        d0_lo_c3 = d0_lo
    B.std_conv("l2_c3", d0_lo_c3, h2)
    B.concat_pair("c2", h2, d0_hi, c2, 1)
    B.std_conv("l2_e", c2, m2_raw)
    m2 = B.relu_block(m2_raw, "m2", 1)
    B.std_conv("l2_f_lo", m2, f2_lo)
    B.std_conv("l2_f_hi", m2, f2_hi)
    B.add_shift("e0lo", f2_lo, 1, d0_lo, 0, e0_lo, 1, 1)
    B.add_shift("e0hi", d0_hi, 0, f2_hi, 1, e0_hi, 1, 1)
    if p.Hpad > 0:
        e0_lo_c3 = B.relu_pad_chain(e0_lo, "p2")
    else:
        e0_lo_c3 = e0_lo
    B.std_conv("l3_c3", e0_lo_c3, h3)
    B.concat_pair("c3", h3, e0_hi, c3, 1)
    B.std_conv("l3_e", c3, m3_raw)
    m3 = B.relu_block(m3_raw, "m3", 1)
    B.std_conv("l3_f_lo", m3, f3_lo)
    B.std_conv("l3_f_hi", m3, f3_hi)
    B.add_shift("z3lo", e0_lo, 1, f3_lo, 1, z3_lo, 1, 1)
    B.add_shift("z3hi", e0_hi, 1, f3_hi, 0, z3_hi, 0, 1)
    B.std_conv("l3_up_lo", z3_lo, up_lo)
    B.std_conv("l3_up_hi", z3_hi, up_hi)
    B.add_shift("up", up_lo, 1, up_hi, 1, up_sum, 1, 1)

    # ---- d2s gather [4*N1,16] -> [N0,16] ----
    up_sum_flat = p.flat("up_sum_flat", b["up_sum"], 0, p.N1 * 64, DT_INT8)
    idx = np.zeros(p.N0, dtype=np.int64)
    for h in range(p.Hp0):
        for w in range(p.Wp0):
            q = h * p.Wp0 + w
            if h < p.H and w < p.W:
                idx[q] = ((h // 2) * p.Wp1 + (w // 2)) * 4 + ((h % 2) * 2 + (w % 2))
            else:
                idx[q] = 0
    it = p.const_i32("idx_d2s", idx)
    p.add_gather(up_sum_flat, it, d2s, 16, axis=0)

    # ---- final add: pair [r | d2s] at bout off0 ----
    B.add_shift("out", r, 1, d2s, 1, out_t, 1, 0)

    validate(p)
    return p


def validate(p):
    assert p.input_id is not None and p.output_id is not None
    nt = len(p.tensors)
    for i, t in enumerate(p.tensors):
        assert t["id"] == i
        if t["cls"] == CLS_CONST:
            assert t["buf"] == 0 and t["off"] + t["bytes"] <= len(p.blob)
        elif t["cls"] == CLS_NHWC:
            assert 1 <= t["buf"] <= len(p.buffers)
            assert t["C"] > 0 and t["H"] > 0 and t["W"] > 0
            assert t["off"] + t["bytes"] <= p.buffers[t["buf"] - 1]["bytes"]
        else:
            assert 1 <= t["buf"] <= len(p.buffers)
            assert t["off"] + t["bytes"] <= p.buffers[t["buf"] - 1]["bytes"]
    for ci, c in enumerate(p.convs):
        assert c["in_t"] < nt and c["out_t"] < nt
        assert c["w_off"] + c["w_len"] <= len(p.blob)
        assert c["b_off"] + c["b_len"] <= len(p.blob)
        ti, to = p.tensors[c["in_t"]], p.tensors[c["out_t"]]
        assert ti["dtype"] == DT_INT8, (c["name"], ti["dtype"])
        assert to["dtype"] == c["out_dtype"], (c["name"], to["dtype"], c["out_dtype"])
    cnt = Counter()
    for op in p.ops:
        kind = op[0]
        cnt[OP_NAMES[kind]] += 1
        if kind == OP_CONV:
            assert op[1] < len(p.convs)
        elif kind == OP_ACT:
            assert p.tensors[op[1]]["dtype"] == DT_HALF and p.tensors[op[3]]["dtype"] == DT_HALF
        elif kind == OP_QUANT:
            assert p.tensors[op[1]]["dtype"] == DT_HALF
            assert p.tensors[op[3]]["dtype"] in (DT_INT8, DT_UINT8)
            assert p.tensors[op[4]]["cls"] == CLS_CONST and p.tensors[op[5]]["cls"] == CLS_CONST
            assert p.tensors[op[5]]["dtype"] == p.tensors[op[3]]["dtype"]
        elif kind == OP_GATHER:
            a, out, idx, crow = op[1], op[3], op[4], op[5]
            td, to, ti = p.tensors[a], p.tensors[out], p.tensors[idx]
            assert ti["cls"] == CLS_CONST and ti["dtype"] == DT_INT32 and ti["bytes"] % 4 == 0
            esz = DATASIZE[td["dtype"]]
            assert crow > 0 and crow % esz == 0
            assert td["bytes"] % crow == 0
            K = ti["bytes"] // 4
            assert to["bytes"] == K * crow, (a, out, to["bytes"], K, crow)
            assert td["dtype"] == to["dtype"]
        elif kind == OP_PAD:
            ti, to = p.tensors[op[1]], p.tensors[op[3]]
            assert ti["dtype"] == DT_HALF and to["dtype"] == DT_HALF
            assert ti["H"] + op[4] == to["H"] and ti["W"] == to["W"] and ti["C"] == to["C"]
        else:
            raise AssertionError("bad op kind %d" % kind)
    return cnt


def write_plan(p, out_path):
    cnt = validate(p)
    out = bytearray()
    out += MAGIC
    bufs = [dict(id=0, name="const", bytes=len(p.blob))] + p.buffers
    out += struct.pack("<11IQ", 2, p.H, p.W, p.Hp1, p.Wp1, len(bufs),
                       len(p.tensors), len(p.convs), len(p.ops),
                       p.input_id, p.output_id, len(p.blob))
    for buf in bufs:
        nb = buf["name"].encode()
        out += struct.pack("<IQI", buf["id"], buf["bytes"], len(nb)) + nb
        while len(out) % 4:
            out += b"\x00"
    for t in p.tensors:
        nb = t["name"].encode()
        out += struct.pack("<IIIIIIIQQI", t["id"], t["cls"], t["dtype"], t["C"], t["H"],
                           t["W"], t["buf"], t["off"], t["bytes"], len(nb)) + nb
        while len(out) % 4:
            out += b"\x00"
    for c in p.convs:
        nb = c["name"].encode()
        out += struct.pack("<14I", c["ic"], c["oc"], c["kh"], c["kw"], c["stride"], c["pad"],
                           c["shift"], c["out_dtype"], c["w_off"], c["w_len"], c["b_off"],
                           c["b_len"], c["in_t"], c["out_t"])
        out += struct.pack("<I", len(nb)) + nb
        while len(out) % 4:
            out += b"\x00"
    for op in p.ops:
        out += struct.pack("<12I", *op)
    out += p.blob
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_bytes(out)
    return len(out), cnt


def emit_json(p, path, cnt=None):
    d = dict(name=p.name, H=p.H, W=p.W, H1=p.H1, W1=p.W1, Hp1=p.Hp1, Wp1=p.Wp1,
             Hp0=p.Hp0, Wp0=p.Wp0, Hpad=p.Hpad, N0=p.N0, N1=p.N1,
             input_id=p.input_id, output_id=p.output_id,
             buffers=p.buffers, tensors=p.tensors, convs=p.convs,
             ops=[dict(kind=OP_NAMES[o[0]], a=o[1], b=o[2], out=o[3],
                       p=list(o[4:])) for o in p.ops],
             op_counts=dict(cnt) if cnt else None)
    Path(path).write_text(json.dumps(d, indent=1))


def main():
    ap = argparse.ArgumentParser(description="xnnlc_fg2: single-subgraph full-graph NPU compiler")
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("compile", help="compile FSR4.1.2 Lite for HxW")
    c.add_argument("--weights", required=True)
    c.add_argument("--h", type=int, required=True)
    c.add_argument("--w", type=int, required=True)
    c.add_argument("-o", "--output", required=True)
    c.add_argument("--emit-json")
    a = ap.parse_args()
    p = compile_lite(a.weights, a.h, a.w)
    n, cnt = write_plan(p, a.output)
    print("xnnlc_fg2: H=%d W=%d -> L0 %dx%d, L1 %dx%d (Hpad=%d); %d bufs, %d tensors, "
          "%d convs, %d ops, %d B plan, blob %d B" % (
              p.H, p.W, p.Hp0, p.Wp0, p.Hp1, p.Wp1, p.Hpad, len(p.buffers),
              len(p.tensors), len(p.convs), len(p.ops), n, len(p.blob)))
    print("  ops:", ", ".join("%s=%d" % kv for kv in sorted(cnt.items())))
    tot = sum(b["bytes"] for b in p.buffers) + len(p.blob)
    print("  data buffer bytes: %.1f MB (+blob %.2f MB)" % (
        sum(b["bytes"] for b in p.buffers) / 1e6, len(p.blob) / 1e6))
    if a.emit_json:
        emit_json(p, a.emit_json, cnt)


if __name__ == "__main__":
    main()
