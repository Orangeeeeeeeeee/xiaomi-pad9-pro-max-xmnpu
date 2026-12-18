#!/usr/bin/env python3
"""xnnlc_fg3.py - fused 36-op single-subgraph full-graph NPU compiler (XRing O3/xnnl).

V3 fuses the FSR 4.1.2 Lite graph to minimize NPU node count while keeping the
output bit-exact with tools/npu/lite_ref.py:run_lite:

  * l1_d_lo/l1_d_hi merged: 2x2 s2 IC16->OC32 shift7 (lo weights/bias x2)
  * c2/c3 no longer unpack d0/e0: concat 3-way inputs (16 + 32 -> 48ch) with
    weights remapped into IC48 1x1 convs (middle 16 columns zero)
  * e0 merged: concat [d0_pack(32) | f2_lo(16) | f2_hi(16)] -> IC64->OC32 1x1
    shift1 conv computing both e0_lo = RNE((2 f2_lo + d0_lo)/2) and
    e0_hi = RNE((2 f2_hi + d0_hi)/2)
  * l3_f_lo/l3_f_hi merged: OC32 IC64 1x1 shift6 (same shifts)
  * z3 merged: concat [e0_pack(32) | f3_pack(32)] -> IC64->OC32 shift0 conv
    (lo = e0_lo + f3_lo, hi = 2*e0_hi + f3_hi)
  * l3_up_lo/l3_up_hi merged: IC32->OC128 1x1 shift8 block-diagonal (output
    layout [up_lo(64) | up_hi(64)]); up_sum folded: IC128->OC64 shift0 all-ones
  * r / out add: planar concat (FLOAT raw-byte views) + 1x1 IC32->OC16 conv
  * Hpad padding: concat valid H1 rows with zero rows (FLOAT view, axis=1)
  * depth_to_space2: Gather with 32-byte rows (2 output pixels per row),
    split into <=65536-row chunks (K = Hp0 * Wp1)

All concat ops are encoded as op kind 7 (CONCAT) and executed by the runtime
with xnnlConcatCreateGraph on FLOAT32 raw-byte views; since every int8 channel
count is a multiple of 4 this is byte-identical to int8 concat along NHWC
axis=1 (H) / axis=3 (C).

Plan format is identical to XNNLFG2 (magic "XNNLFG2\\0", ver=2) with the added
op kind 7.  Weight/bias math and per-op proof: notes/o3-npu-perf-profile.md.
"""
import argparse
import json
import struct
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import xnnlc
import xnnlc_fg2 as f2

MAGIC = f2.MAGIC
(DT_FLOAT, DT_HALF, DT_INT8, DT_UINT8, DT_INT16, DT_UINT16, DT_INT32) = (
    0, 1, 4, 5, 6, 7, 8)
DATASIZE = f2.DATASIZE
CLS_NHWC, CLS_FLAT, CLS_CONST = f2.CLS_NHWC, f2.CLS_FLAT, f2.CLS_CONST
OP_CONV, OP_ACT, OP_QUANT, OP_GATHER, OP_PAD = 1, 2, 3, 5, 6
OP_CONCAT = 7
OP_NAMES = {1: "CONV", 2: "ACT", 3: "QUANT", 5: "GATHER", 6: "PAD", 7: "CONCAT"}


class Plan3(f2.Plan):
    def add_concat(self, a, b, out, axis, c=None):
        """Concat 2 or 3 inputs along NHWC semantic axis (1=H, 3=C).

        p1 holds the optional third input tensor id (0xFFFFFFFF = none)."""
        assert axis in (1, 3), axis
        self.op(OP_CONCAT, a=a, b=b, out=out, p0=axis,
                p1=(0xFFFFFFFF if c is None else c))


def _whio(oihw):
    w = np.ascontiguousarray(np.asarray(oihw).astype(np.int16).transpose(0, 2, 3, 1))
    assert w.min() >= -128 and w.max() <= 127, ("weight overflow", w.min(), w.max())
    return w.astype(np.int8).reshape(-1)


def _oihw(Wt, name):
    c = Wt[name]
    return np.ascontiguousarray(
        c["w"].reshape(c["oc"], c["kh"], c["kw"], c["ic"]).transpose(0, 3, 1, 2))


class Builder3:
    def __init__(self, H, W, weights_path):
        p = Plan3(H, W, name="fsr412_lite_fg3")
        self.p = p
        self.Wt = xnnlc.read_litew1(weights_path)
        Hp0, W0, Hp1, W1 = p.Hp0, p.Wp0, p.Hp1, p.Wp1
        N0, N1 = p.N0, p.N1
        b = {}
        self.b = b

        def nb(name, nbytes):
            b[name] = p.new_buf(name, nbytes)
            return b[name]

        # ---- level-0 buffers ----
        nb("br", 2 * N0 * 16)          # [f1 plane | x0 plane]
        nb("pair0", 2 * N0 * 16)       # NHWC [f1 | x0] 32ch
        nb("bout", 2 * N0 * 16)        # [r plane | d2s plane]
        nb("out_pair", 2 * N0 * 16)    # NHWC [r | d2s] 32ch
        nb("out", N0 * 16)
        nb("h1", N0 * 16)
        nb("m1_raw", N0 * 32)
        nb("m1_h", N0 * 32 * 2)
        nb("m1_i", N0 * 32)
        # ---- level-1 buffers ----
        nb("d0", N1 * 32)
        nb("h2", N1 * 16)
        nb("c2_in", N1 * 48)
        nb("m2_raw", N1 * 64)
        nb("m2_h", N1 * 64 * 2)
        nb("m2_i", N1 * 64)
        nb("f2_lo", N1 * 16)
        nb("f2_hi", N1 * 16)
        nb("e0_in", N1 * 64)
        nb("e0", N1 * 32)
        nb("h3", N1 * 16)
        nb("c3_in", N1 * 48)
        nb("m3_raw", N1 * 64)
        nb("m3_h", N1 * 64 * 2)
        nb("m3_i", N1 * 64)
        nb("f3", N1 * 32)
        nb("z3_in", N1 * 64)
        nb("z3", N1 * 32)
        nb("up", N1 * 128)
        nb("up_sum", N1 * 64)
        if p.Hpad > 0:
            nb("zero_pad_rows", p.Hpad * W1 * 32)
        b["d0p"] = b["e0p"] = 0
        if p.Hpad > 0:
            nb("d0p", N1 * 32)
            nb("e0p", N1 * 32)

    # ---- helpers ----
    def mk_views(self):
        p, b = self.p, self.b
        Hp0, W0, Hp1, W1 = p.Hp0, p.Wp0, p.Hp1, p.Wp1
        N0, N1 = p.N0, p.N1
        t = {}
        self.t = t

        def v(name, buf, off, H, W, C, dtype=DT_INT8):
            t[name] = p.view(name, buf, off, H, W, C, dtype)
            return t[name]

        # level 0
        v("f1", b["br"], 0, Hp0, W0, 16)
        v("x0", b["br"], N0 * 16, Hp0, W0, 16)
        v("pair0", b["pair0"], 0, Hp0, W0, 32)
        v("r", b["bout"], 0, Hp0, W0, 16)
        v("d2s", b["bout"], N0 * 16, Hp0, W0, 16)
        v("out_pair", b["out_pair"], 0, Hp0, W0, 32)
        v("out", b["out"], 0, Hp0, W0, 16)
        v("h1", b["h1"], 0, Hp0, W0, 16)
        v("m1_raw", b["m1_raw"], 0, Hp0, W0, 32)
        v("m1_h", b["m1_h"], 0, Hp0, W0, 32, DT_HALF)
        v("m1_u", b["m1_i"], 0, Hp0, W0, 32, DT_UINT8)
        v("m1_i", b["m1_i"], 0, Hp0, W0, 32)
        # level 1
        v("d0", b["d0"], 0, Hp1, W1, 32)
        v("h2", b["h2"], 0, Hp1, W1, 16)
        v("f2_lo", b["f2_lo"], 0, Hp1, W1, 16)
        v("f2_hi", b["f2_hi"], 0, Hp1, W1, 16)
        v("m2_raw", b["m2_raw"], 0, Hp1, W1, 64)
        v("m2_h", b["m2_h"], 0, Hp1, W1, 64, DT_HALF)
        v("m2_u", b["m2_i"], 0, Hp1, W1, 64, DT_UINT8)
        v("m2_i", b["m2_i"], 0, Hp1, W1, 64)
        v("c2", b["c2_in"], 0, Hp1, W1, 48)
        v("e0_in", b["e0_in"], 0, Hp1, W1, 64)
        v("e0", b["e0"], 0, Hp1, W1, 32)
        v("h3", b["h3"], 0, Hp1, W1, 16)
        v("c3", b["c3_in"], 0, Hp1, W1, 48)
        v("m3_raw", b["m3_raw"], 0, Hp1, W1, 64)
        v("m3_h", b["m3_h"], 0, Hp1, W1, 64, DT_HALF)
        v("m3_u", b["m3_i"], 0, Hp1, W1, 64, DT_UINT8)
        v("m3_i", b["m3_i"], 0, Hp1, W1, 64)
        v("f3", b["f3"], 0, Hp1, W1, 32)
        v("z3_in", b["z3_in"], 0, Hp1, W1, 64)
        v("z3", b["z3"], 0, Hp1, W1, 32)
        v("up", b["up"], 0, Hp1, W1, 128)
        v("up_sum", b["up_sum"], 0, Hp1, W1, 64)
        if p.Hpad > 0:
            v("d0_rows", b["d0"], 0, p.H1, W1, 32)
            v("e0_rows", b["e0"], 0, p.H1, W1, 32)
            v("zero_rows", b["zero_pad_rows"], 0, p.Hpad, W1, 32)
            v("d0p", b["d0p"], 0, Hp1, W1, 32)
            v("e0p", b["e0p"], 0, Hp1, W1, 32)
        p.input_id = t["x0"]
        p.output_id = t["out"]
        return t

    def relu_block(self, raw_t, label, C, H, W):
        """int8 clamp -> identity conv int8->HALF -> Quantize UINT8(scale1,zp0)
        = max(x,0); returns INT8 alias view of the UINT8 output buffer."""
        p, t = self.p, self.t
        hname, uname, iname = label + "_h", label + "_u", label + "_i"
        ident = np.zeros((C, C, 1, 1), dtype=np.int8)
        for o in range(C):
            ident[o, o, 0, 0] = 1
        p.add_conv("cast_" + label, raw_t, t[hname], C, C, 1, 1, 1, 0, 0,
                   _whio(ident), np.zeros(C, dtype="<i4"), DT_HALF)
        s = p.const(label + "_u_scale", DT_HALF, struct.pack("<H", 0x3C00))
        zz = p.const(label + "_u_zp", DT_UINT8, b"\x00")
        p.add_quant(t[hname], t[uname], s, zz, axis=3, group=1, precision=0)
        return t[iname]

    def conv(self, name, in_t, out_t, w_oihw, bias, shift, out_dtype=DT_INT8,
             stride=1, pad=0):
        w = np.asarray(w_oihw)
        oc, ic, kh, kw = w.shape
        return self.p.add_conv(name, in_t, out_t, ic, oc, kh, kw, stride, pad, shift,
                               _whio(w), np.asarray(bias, dtype="<i4"), out_dtype)


def compile_lite_v3(weights_path, H, W):
    B = Builder3(H, W, weights_path)
    p, t, Wt = B.p, None, B.Wt
    t = B.mk_views()
    Hp0, W0, Hp1, W1 = p.Hp0, p.Wp0, p.Hp1, p.Wp1
    N0, N1, Hpad = p.N0, p.N1, p.Hpad

    # ---------------- level 0 ----------------
    # h1 = conv3x3(l1_c3) on padded x0
    c = Wt["l1_c3"]
    B.conv("l1_c3", t["x0"], t["h1"], _oihw(Wt, "l1_c3"), c["bias"], 7, stride=1, pad=1)
    # m1_raw = conv1x1(l1_e), relu -> m1_i
    c = Wt["l1_e"]
    B.conv("l1_e", t["h1"], t["m1_raw"], _oihw(Wt, "l1_e"), c["bias"], 9)
    m1 = B.relu_block(t["m1_raw"], "m1", 32, Hp0, W0)
    # f1 = conv1x1(l1_f)
    c = Wt["l1_f"]
    B.conv("l1_f", m1, t["f1"], _oihw(Wt, "l1_f"), c["bias"], 6)
    # pair [f1 | x0] -> r = RNE((2*f1 + x0)/2)
    p.add_concat(t["f1"], t["x0"], t["pair0"], 3)
    w_r = np.zeros((16, 32, 1, 1), dtype=np.int16)
    for o in range(16):
        w_r[o, o, 0, 0] = 2      # f1 channel o
        w_r[o, 16 + o, 0, 0] = 1  # x0 channel o
    B.conv("add_r", t["pair0"], t["r"], w_r, np.zeros(16, dtype="<i4"), 1)
    # l1_d merged: conv2x2 s2 IC16 -> OC32 shift7; lo weights/bias x2
    wd_lo = _oihw(Wt, "l1_d_lo")
    wd_hi = _oihw(Wt, "l1_d_hi")
    bd_lo = Wt["l1_d_lo"]["bias"]
    bd_hi = Wt["l1_d_hi"]["bias"]
    w_dm = np.zeros((32, 16, 2, 2), dtype=np.int16)
    w_dm[:16] = wd_lo.astype(np.int16) * 2
    w_dm[16:] = wd_hi.astype(np.int16)
    b_dm = np.zeros(32, dtype=np.int64)
    b_dm[:16] = bd_lo.astype(np.int64) * 2
    b_dm[16:] = bd_hi.astype(np.int64)
    B.conv("l1_d_merge", t["r"], t["d0"], w_dm, b_dm, 7, stride=2, pad=0)

    # ---------------- level 1 ----------------
    if Hpad > 0:
        p.add_concat(t["d0_rows"], t["zero_rows"], t["d0p"], 1)
        d0_c3 = t["d0p"]
    else:
        d0_c3 = t["d0"]
    # h2 = conv3x3(l2_c3) on d0_lo (IC32: cols 0..15 = d0_lo, cols 16..31 = d0_hi -> 0)
    wc = _oihw(Wt, "l2_c3")
    w32 = np.zeros((16, 32, 3, 3), dtype=np.int16)
    w32[:, :16] = wc
    B.conv("l2_c3", d0_c3, t["h2"], w32, Wt["l2_c3"]["bias"], 8, stride=1, pad=1)
    # c2_48 = concat(h2(16) | d0_pack(32)); l2_e IC48 remap
    p.add_concat(t["h2"], t["d0"], t["c2"], 3)
    we = _oihw(Wt, "l2_e")
    w48 = np.zeros((64, 48, 1, 1), dtype=np.int16)
    w48[:, 0:16] = we[:, 0:16]
    w48[:, 32:48] = we[:, 16:32]   # c2=[h2|d0_lo|d0_hi]; l2_e reads d0_hi
    B.conv("l2_e", t["c2"], t["m2_raw"], w48, Wt["l2_e"]["bias"], 8)
    m2 = B.relu_block(t["m2_raw"], "m2", 64, Hp1, W1)
    # l2_f_lo (shift6) / l2_f_hi (shift7) separate
    B.conv("l2_f_lo", m2, t["f2_lo"], _oihw(Wt, "l2_f_lo"), Wt["l2_f_lo"]["bias"], 6)
    B.conv("l2_f_hi", m2, t["f2_hi"], _oihw(Wt, "l2_f_hi"), Wt["l2_f_hi"]["bias"], 7)
    # e0 = [e0_lo | e0_hi], 3-way concat d0_pack(32) + f2_lo(16) + f2_hi(16)
    # (single n=3 rank2 concat node verified byte-exact by ops-graph probe)
    p.add_concat(t["d0"], t["f2_lo"], t["e0_in"], 3, c=t["f2_hi"])
    w_e0 = np.zeros((32, 64, 1, 1), dtype=np.int16)
    for o in range(16):
        w_e0[o, o, 0, 0] = 1            # d0_lo
        w_e0[o, 32 + o, 0, 0] = 2       # f2_lo
        w_e0[16 + o, 16 + o, 0, 0] = 1  # d0_hi
        w_e0[16 + o, 48 + o, 0, 0] = 2  # f2_hi
    B.conv("e0_merge", t["e0_in"], t["e0"], w_e0, np.zeros(32, dtype="<i4"), 1)
    if Hpad > 0:
        p.add_concat(t["e0_rows"], t["zero_rows"], t["e0p"], 1)
        e0_c3 = t["e0p"]
    else:
        e0_c3 = t["e0"]
    # h3 = conv3x3(l3_c3) on e0_lo (IC32 weights: lo cols, hi zero)
    wc = _oihw(Wt, "l3_c3")
    w32 = np.zeros((16, 32, 3, 3), dtype=np.int16)
    w32[:, :16] = wc
    B.conv("l3_c3", e0_c3, t["h3"], w32, Wt["l3_c3"]["bias"], 8, stride=1, pad=1)
    # c3_48 = concat(h3(16) | e0_pack(32)); l3_e IC48 remap
    p.add_concat(t["h3"], t["e0"], t["c3"], 3)
    we = _oihw(Wt, "l3_e")
    w48 = np.zeros((64, 48, 1, 1), dtype=np.int16)
    w48[:, 0:16] = we[:, 0:16]
    w48[:, 32:48] = we[:, 16:32]   # c3=[h3|e0_lo|e0_hi]; l3_e reads e0_hi
    B.conv("l3_e", t["c3"], t["m3_raw"], w48, Wt["l3_e"]["bias"], 7)
    m3 = B.relu_block(t["m3_raw"], "m3", 64, Hp1, W1)
    # l3_f merged OC32 IC64 shift6 (rows = [lo16 | hi16])
    wf3 = np.concatenate([_oihw(Wt, "l3_f_lo"), _oihw(Wt, "l3_f_hi")], axis=0)
    bf3 = np.concatenate([Wt["l3_f_lo"]["bias"], Wt["l3_f_hi"]["bias"]])
    B.conv("l3_f_merge", m3, t["f3"], wf3, bf3, 6)
    # z3_in = concat(e0_pack(32) | f3_pack(32)); z3 merged shift0
    p.add_concat(t["e0"], t["f3"], t["z3_in"], 3)
    w_z3 = np.zeros((32, 64, 1, 1), dtype=np.int16)
    for o in range(16):
        w_z3[o, o, 0, 0] = 1            # e0_lo
        w_z3[o, 32 + o, 0, 0] = 1       # f3_lo
        w_z3[16 + o, 16 + o, 0, 0] = 2  # e0_hi * 2
        w_z3[16 + o, 48 + o, 0, 0] = 1  # f3_hi
    B.conv("z3_merge", t["z3_in"], t["z3"], w_z3, np.zeros(32, dtype="<i4"), 0)
    # l3_up merged: IC32 -> OC128, block diagonal, shift8
    wu_lo = _oihw(Wt, "l3_up_lo")
    wu_hi = _oihw(Wt, "l3_up_hi")
    bu_lo = Wt["l3_up_lo"]["bias"]
    bu_hi = Wt["l3_up_hi"]["bias"]
    w_up = np.zeros((128, 32, 1, 1), dtype=np.int16)
    w_up[:64, :16] = wu_lo
    w_up[64:, 16:32] = wu_hi
    b_up = np.zeros(128, dtype=np.int64)
    b_up[:64] = bu_lo
    b_up[64:] = bu_hi
    B.conv("l3_up_merge", t["z3"], t["up"], w_up, b_up, 8)
    # up_sum = RNE((up_lo + up_hi)/1) = clamp(up_lo + up_hi)
    w_sum = np.zeros((64, 128, 1, 1), dtype=np.int16)
    for o in range(64):
        w_sum[o, o, 0, 0] = 1
        w_sum[o, 64 + o, 0, 0] = 1
    B.conv("up_sum", t["up"], t["up_sum"], w_sum, np.zeros(64, dtype="<i4"), 0)

    # ---------------- depth_to_space2 via 32B-row Gather ----------------
    # source: up_sum flat, crow=32 -> D = 2*N1 rows of 32B (two 16B up_sum rows)
    K = Hp0 * W1
    idx = np.zeros(K, dtype=np.int64)
    for k in range(K):
        h, j = divmod(k, W1)
        if h < H:
            idx[k] = ((h // 2) * W1 + j) * 2 + (h % 2)
    data = p.flat("up_sum_flat", B.b["up_sum"], 0, N1 * 64, DT_INT8)
    CHUNK = 65536
    crow = 32
    d2s_off = N0 * 16
    chunks = []
    for k0 in range(0, K, CHUNK):
        kc = min(CHUNK, K - k0)
        chunks.append((k0, kc))
    if len(chunks) == 1:
        k0, kc = chunks[0]
        it = p.const_i32("idx_d2s", idx)
        p.add_gather(data, it, t["d2s"], crow, axis=0)
    else:
        for ci, (k0, kc) in enumerate(chunks):
            it = p.const_i32("idx_d2s_%d" % ci, idx[k0:k0 + kc])
            oc = p.flat("d2s_chunk%d" % ci, B.b["bout"], d2s_off + k0 * crow,
                        kc * crow, DT_INT8)
            p.add_gather(data, it, oc, crow, axis=0)

    # ---------------- final add out = clamp(r + d2s) ----------------
    p.add_concat(t["r"], t["d2s"], t["out_pair"], 3)
    w_out = np.zeros((16, 32, 1, 1), dtype=np.int16)
    for o in range(16):
        w_out[o, o, 0, 0] = 1
        w_out[o, 16 + o, 0, 0] = 1
    B.conv("add_out", t["out_pair"], t["out"], w_out, np.zeros(16, dtype="<i4"), 0)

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
        assert c["ic"] % 16 == 0 and c["oc"] % 16 == 0, (c["name"], c["ic"], c["oc"])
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
        elif kind == OP_CONCAT:
            axis = op[4]
            ta, tb, tout = p.tensors[op[1]], p.tensors[op[2]], p.tensors[op[3]]
            tc = p.tensors[op[5]] if op[5] != 0xFFFFFFFF else None
            ins = [ta, tb] + ([tc] if tc is not None else [])
            assert axis in (1, 3), axis
            for tt in ins + [tout]:
                assert tt["dtype"] == DT_INT8, tt["name"]
                assert tt["cls"] == CLS_NHWC and tt["C"] % 4 == 0, tt["name"]
                assert tt["W"] == tout["W"], (tt["name"], tout["name"])
            if axis == 1:
                assert all(tt["C"] == tout["C"] for tt in ins)
                assert sum(tt["H"] for tt in ins) == tout["H"]
            else:
                assert all(tt["H"] == tout["H"] for tt in ins)
                assert sum(tt["C"] for tt in ins) == tout["C"]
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
    ap = argparse.ArgumentParser(description="xnnlc_fg3: fused full-graph NPU compiler")
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("compile", help="compile FSR4.1.2 Lite for HxW (V3 fused)")
    c.add_argument("--weights", required=True)
    c.add_argument("--h", type=int, required=True)
    c.add_argument("--w", type=int, required=True)
    c.add_argument("-o", "--output", required=True)
    c.add_argument("--emit-json")
    a = ap.parse_args()
    p = compile_lite_v3(a.weights, a.h, a.w)
    n, cnt = write_plan(p, a.output)
    print("xnnlc_fg3: H=%d W=%d -> L0 %dx%d, L1 %dx%d (Hpad=%d); %d bufs, %d tensors, "
          "%d convs, %d ops, %d B plan, blob %d B" % (
              p.H, p.W, p.Hp0, p.Wp0, p.Hp1, p.Wp1, p.Hpad, len(p.buffers),
              len(p.tensors), len(p.convs), len(p.ops), n, len(p.blob)))
    print("  ops:", ", ".join("%s=%d" % kv for kv in sorted(cnt.items())))
    tot = sum(b["bytes"] for b in p.buffers) + len(p.blob)
    print("  data buffer bytes: %.1f MB (+blob %.2f MB, total %.1f MB)" % (
        sum(b["bytes"] for b in p.buffers) / 1e6, len(p.blob) / 1e6, tot / 1e6))
    if a.emit_json:
        emit_json(p, a.emit_json, cnt)


if __name__ == "__main__":
    main()
