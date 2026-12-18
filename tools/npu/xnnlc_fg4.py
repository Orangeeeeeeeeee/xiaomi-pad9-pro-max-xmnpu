#!/usr/bin/env python3
"""xnnlc_fg4.py - V4 full-graph NPU compiler (XFG4) for XRing O3 / xnnl.

Builds on xnnlc_fg3.py with three bit-exact structural improvements:

  A. L2F merge (per-output-channel shift): l2_f_lo(shift 6) + l2_f_hi(shift 7)
     become ONE 1x1 conv IC64->OC32 (rows [lo16 | hi16], shifts [6]*16+[7]*16).
     e0_in becomes a 2-input concat [d0(32) | f2(32)].  20 -> 19 convs.
  B. Arena single buffer: all intermediate/IO tensors are liveness-packed into
     ONE 64B-aligned arena buffer.  A permanently zero region at the end of the
     arena (zero_off/zero_bytes) supplies the zero pad rows.  For H % 8 == 4
     (e.g. 540x960: H1=270, Hp1=272, Hpad=2) level-0 runs at H0=H=540 (i.e.
     align4(H)) so l1_d_merge naturally outputs exactly H1=270 rows and the
     2 zero rows right after it are the permanent zero region: d0p is a pure
     view [Hp1,W1,32] starting at d0 -> the d0p CONCAT node is removed.
  C. D2S row Gather (only when the 32B-row gather needs >1 chunk, e.g. 540x960
     where K = H0*W1 = 259200 > 65536): up_sum is split into two convs
     up_sum0/up_sum1 writing two PLANAR [Hp1,W1,32] planes into one buffer
     (plane0 = up_sum ch 0..31 = dy=0, plane1 = ch 32..63 = dy=1).  Then one
     output row (W1*32 bytes = Wp0*16 bytes) is a contiguous source row, so the
     whole D2S is a SINGLE Gather of K=H0 rows (crow = W1*32), replacing 4
     chunked Gathers.  Net 4 -> 1 gather nodes at 540x960 (+1 conv).

H0 = align4(H) (level-0 height), W0 = W, Hp1 = align4(H/2), W1 = W/2.
Input/output tensors are NHWC [H0, W, 16] int8; host stages x0 rows 0..H-1 at
rows 0..H-1 and zeroes rows H..H0-1; host reads back rows 0..H-1.

Binary format XFG4 (all little endian), spec in out/xfg4/spec.md:
  header 96 bytes:
    char[8] magic "XNNLFG4\\0"; u32 version=4; u32 H,W,Hp1,Wp1;
    u32 nbufs,ntensors,nconvs,nops; u32 input_id,output_id;
    u32 nshift; u32 flags (bit0 = ARENA_LAYOUT); u32 reserved=0;
    u64 blob_size; u64 arena_bytes; u64 zero_off; u64 zero_bytes
  buffers[nbufs]: u32 id, u64 bytes, u32 name_len, name (pad to 4)
  tensors[ntensors]: u32 id,cls,dtype,C,H,W, u32 buf, u64 off, u64 bytes,
                     u32 name_len, name (pad to 4)
  convs[nconvs]: 16*u32 (ic,oc,kh,kw,stride,pad,shift,out_dtype,
                 w_off,w_len,b_off,b_len,in_t,out_t,shift_off,shift_len),
                 u32 name_len, name (pad to 4)
  ops[nops]: 12*u32 (kind,a,b,out,p0..p7)
  shifts[nshift]: u16 LE, then pad file to 8B boundary
  blob[blob_size]

Usage:
  python3 xnnlc_fg4.py compile --weights out/lite_weights.bin --h H --w W \
      -o out/xfg4/fg4_HxW.xfg4 --emit-json out/xfg4/fg4_HxW.json
  python3 xnnlc_fg4.py compile5 --weights out/lite_weights.bin --dir out/xfg4
  python3 xnnlc_fg4.py verify --dir out/xfg4
"""
import argparse
import copy
import json
import struct
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import xnnlc
import xnnlc_fg2 as f2
import xnnlc_fg3 as f3

MAGIC4 = b"XNNLFG4\x00"
VERSION = 4
DT_FLOAT, DT_HALF, DT_INT8, DT_UINT8, DT_INT16, DT_UINT16, DT_INT32 = (
    0, 1, 4, 5, 6, 7, 8)
DATASIZE = f2.DATASIZE
CLS_NHWC, CLS_FLAT, CLS_CONST = f2.CLS_NHWC, f2.CLS_FLAT, f2.CLS_CONST
OP_CONV, OP_ACT, OP_QUANT, OP_GATHER, OP_PAD = 1, 2, 3, 5, 6
OP_CONCAT = 7
OP_NAMES = {1: "CONV", 2: "ACT", 3: "QUANT", 5: "GATHER", 6: "PAD", 7: "CONCAT"}
ARENA_BUF = 1
ALIGN = 64
FLAG_ARENA = 1
SHAPES = [(8, 12), (16, 16), (64, 40), (270, 480), (540, 960)]
BOUNDARY = [(8, 10), (14, 18), (18, 10), (34, 34), (130, 130),
            (12, 12), (4, 8), (12, 8), (20, 12)]


def align(x, a=ALIGN):
    return (x + a - 1) // a * a


# ---------------------------------------------------------------------------
# Plan4
# ---------------------------------------------------------------------------
class Plan4(f2.Plan):
    def __init__(self, H, W, name="fsr412_lite_fg4"):
        assert H % 2 == 0 and W % 2 == 0 and H >= 4 and W >= 4, (H, W)
        self.name = name
        self.H, self.W = H, W
        self.H1, self.W1 = H // 2, W // 2
        self.Hp1 = f2.align(self.H1, 4)
        self.Wp1 = self.W1
        self.H0 = f2.align(H, 4)          # level-0 height (>= H)
        self.W0 = W
        # compatibility names used by fullgraph_model.run_xfg2_plan:
        self.Hp0, self.Wp0 = self.H0, self.W0
        self.Hpad = self.Hp1 - self.H1
        self.N0 = self.H0 * self.W0
        self.N1 = self.Hp1 * self.Wp1
        self.blob = bytearray()
        self.buffers = []
        self.tensors = []
        self.convs = []
        self.ops = []
        self.input_id = None
        self.output_id = None
        self.flags = FLAG_ARENA
        self.arena_bytes = 0
        self.zero_off = 0
        self.zero_bytes = 0
        self.shift_table = []
        self.arena_info = None

    def raw_view(self, name, buf, off, H, W, C, dtype=DT_INT8):
        """NHWC view without buffer-bounds check (used for d0p spanning the
        permanent zero tail); final bounds are validated after arena packing."""
        nbytes = H * W * C * DATASIZE[dtype]
        tid = len(self.tensors)
        self.tensors.append(dict(id=tid, cls=CLS_NHWC, dtype=dtype, C=C, H=H, W=W,
                                 buf=buf, off=off, bytes=nbytes, name=name))
        return tid

    def add_conv(self, name, in_t, out_t, ic, oc, kh, kw, stride, pad, shift,
                 w, bias, out_dtype=DT_INT8, shifts=None):
        w = np.ascontiguousarray(w, dtype=np.int8).reshape(-1)
        b = np.ascontiguousarray(bias, dtype="<i4").reshape(-1)
        assert w.size == oc * kh * kw * ic, (name, w.size, oc, kh, kw, ic)
        assert b.size == oc, (name, b.size, oc)
        ti, to = self.tensors[in_t], self.tensors[out_t]
        assert ti["C"] == ic and to["C"] == oc, (name, ti["C"], ic, to["C"], oc)
        woff, wlen = self.blob_add(w.tobytes(), 64)
        boff, blen = self.blob_add(b.tobytes(), 64)
        c = dict(name=name, ic=ic, oc=oc, kh=kh, kw=kw, stride=stride,
                 pad=pad, shift=int(shift), out_dtype=out_dtype,
                 w_off=woff, w_len=wlen, b_off=boff, b_len=blen,
                 in_t=in_t, out_t=out_t)
        if shifts is not None:
            assert len(shifts) == oc, (name, len(shifts), oc)
            c["shifts"] = [int(s) for s in shifts]
        ci = len(self.convs)
        self.convs.append(c)
        self.op(OP_CONV, a=ci, out=out_t)
        return out_t

    def add_concat(self, a, b, out, axis, c=None):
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


# ---------------------------------------------------------------------------
# Builder
# ---------------------------------------------------------------------------
class Builder4:
    def __init__(self, H, W, weights_path, opts=None):
        self.opts = dict(opts or {})
        p = Plan4(H, W)
        self.p = p
        self.Wt = xnnlc.read_litew1(weights_path)
        self.Hp1, self.W1 = p.Hp1, p.Wp1
        self.H0, self.W0 = p.H0, p.W0
        self.N0, self.N1 = p.N0, p.N1
        self.Hpad = p.Hpad
        self.H1 = p.H1
        H0, W0, Hp1, W1, N0, N1, Hpad = (
            self.H0, self.W0, self.Hp1, self.W1, self.N0, self.N1, self.Hpad)
        b = {}
        self.b = b

        def nb(name, nbytes):
            assert nbytes > 0, name
            b[name] = p.new_buf(name, align(int(nbytes), ALIGN))
            return b[name]

        # ---- level 0: [H0, W0] ----
        nb("x0", N0 * 16)
        nb("f1", N0 * 16)
        nb("pair0", 2 * N0 * 16)       # NHWC [f1 | x0] 32ch
        nb("r", N0 * 16)
        nb("d2s", N0 * 16)
        nb("out_pair", 2 * N0 * 16)    # NHWC [r | d2s] 32ch
        nb("out", N0 * 16)
        nb("h1", N0 * 16)
        nb("m1_raw", N0 * 32)
        nb("m1_h", N0 * 32 * 2)
        nb("m1_i", N0 * 32)
        # ---- level 1: [Hp1, W1] ----
        d0_H = H0 // 2                 # output rows of l1_d_merge
        self.d0_H = d0_H
        self.static_tail = bool(self.opts.get("static_tail", H % 8 == 4))
        # sanity: static tail requires H % 8 == 4 (H0 == H, d0 rows == H1)
        if self.static_tail:
            assert H % 8 == 4 and self.Hpad == 2 and H0 == H and d0_H == self.H1, \
                (H, self.Hpad, H0, d0_H, self.H1)
        nb("d0", (self.H1 if self.static_tail else d0_H) * W1 * 32)
        if Hpad > 0 and not self.static_tail:
            nb("d0p_buf", Hp1 * W1 * 32)
        nb("h2", Hp1 * W1 * 16)
        nb("c2_in", Hp1 * W1 * 48)
        nb("m2_raw", Hp1 * W1 * 64)
        nb("m2_h", Hp1 * W1 * 64 * 2)
        nb("m2_i", Hp1 * W1 * 64)
        nb("f2", Hp1 * W1 * 32)
        nb("e0_in", Hp1 * W1 * 64)
        nb("e0", Hp1 * W1 * 32)
        nb("h3", Hp1 * W1 * 16)
        nb("c3_in", Hp1 * W1 * 48)
        nb("m3_raw", Hp1 * W1 * 64)
        nb("m3_h", Hp1 * W1 * 64 * 2)
        nb("m3_i", Hp1 * W1 * 64)
        nb("f3", Hp1 * W1 * 32)
        nb("z3_in", Hp1 * W1 * 64)
        nb("z3", Hp1 * W1 * 32)
        nb("up", Hp1 * W1 * 128)
        nb("upsum", Hp1 * W1 * 64)
        if Hpad > 0:
            nb("ztail", Hpad * W1 * 32)   # permanent zero region (appended)
            nb("e0p_buf", Hp1 * W1 * 32)

    # ---- tensor views ----
    def mk_views(self):
        p, b = self.p, self.b
        H0, W0, Hp1, W1, N0, N1, Hpad = (
            self.H0, self.W0, self.Hp1, self.W1, self.N0, self.N1, self.Hpad)
        t = {}
        self.t = t

        def v(name, buf, off, H, W, C, dtype=DT_INT8):
            t[name] = p.view(name, b[buf], off, H, W, C, dtype)
            return t[name]

        # level 0
        v("f1", "f1", 0, H0, W0, 16)
        v("x0", "x0", 0, H0, W0, 16)
        v("pair0", "pair0", 0, H0, W0, 32)
        v("r", "r", 0, H0, W0, 16)
        v("d2s", "d2s", 0, H0, W0, 16)
        v("out_pair", "out_pair", 0, H0, W0, 32)
        v("out", "out", 0, H0, W0, 16)
        v("h1", "h1", 0, H0, W0, 16)
        v("m1_raw", "m1_raw", 0, H0, W0, 32)
        v("m1_h", "m1_h", 0, H0, W0, 32, DT_HALF)
        v("m1_u", "m1_i", 0, H0, W0, 32, DT_UINT8)
        v("m1_i", "m1_i", 0, H0, W0, 32)
        # level 1
        v("d0", "d0", 0, self.d0_H, W1, 32)
        v("h2", "h2", 0, Hp1, W1, 16)
        v("c2", "c2_in", 0, Hp1, W1, 48)
        v("f2", "f2", 0, Hp1, W1, 32)
        v("m2_raw", "m2_raw", 0, Hp1, W1, 64)
        v("m2_h", "m2_h", 0, Hp1, W1, 64, DT_HALF)
        v("m2_u", "m2_i", 0, Hp1, W1, 64, DT_UINT8)
        v("m2_i", "m2_i", 0, Hp1, W1, 64)
        v("e0_in", "e0_in", 0, Hp1, W1, 64)
        v("e0", "e0", 0, Hp1, W1, 32)
        v("h3", "h3", 0, Hp1, W1, 16)
        v("c3", "c3_in", 0, Hp1, W1, 48)
        v("m3_raw", "m3_raw", 0, Hp1, W1, 64)
        v("m3_h", "m3_h", 0, Hp1, W1, 64, DT_HALF)
        v("m3_u", "m3_i", 0, Hp1, W1, 64, DT_UINT8)
        v("m3_i", "m3_i", 0, Hp1, W1, 64)
        v("f3", "f3", 0, Hp1, W1, 32)
        v("z3_in", "z3_in", 0, Hp1, W1, 64)
        v("z3", "z3", 0, Hp1, W1, 32)
        v("up", "up", 0, Hp1, W1, 128)
        v("up_sum", "upsum", 0, Hp1, W1, 64)
        v("up_sum0", "upsum", 0, Hp1, W1, 32)
        v("up_sum1", "upsum", Hp1 * W1 * 32, Hp1, W1, 32)
        if Hpad > 0:
            v("d0_rows", "d0", 0, self.H1, W1, 32)
            v("e0_rows", "e0", 0, self.H1, W1, 32)
            v("zero_rows", "ztail", 0, Hpad, W1, 32)
            v("e0p", "e0p_buf", 0, Hp1, W1, 32)
            if self.static_tail:
                # d0p spans d0 (H1 rows, written) + permanent zero tail (Hpad rows)
                t["d0p"] = p.raw_view("d0p", b["d0"], 0, Hp1, W1, 32)
            else:
                v("d0p", "d0p_buf", 0, Hp1, W1, 32)
        p.input_id = t["x0"]
        p.output_id = t["out"]
        return t

    def relu_block(self, raw_t, label, C, H, W):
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
             stride=1, pad=0, shifts=None):
        w = np.asarray(w_oihw)
        oc, ic, kh, kw = w.shape
        return self.p.add_conv(name, in_t, out_t, ic, oc, kh, kw, stride, pad,
                               shift, _whio(w), np.asarray(bias, dtype="<i4"),
                               out_dtype, shifts=shifts)


def compile_lite_v4(weights_path, H, W, opts=None):
    B = Builder4(H, W, weights_path, opts)
    p, Wt = B.p, B.Wt
    t = B.mk_views()
    H0, W0, Hp1, W1, Hpad = B.H0, B.W0, B.Hp1, B.W1, B.Hpad
    N0, N1, H1, d0_H = B.N0, B.N1, B.H1, B.d0_H
    p.name = "fsr412_lite_fg4"
    # ---------------- level 0 (H0 = align4(H)) ----------------
    c = Wt["l1_c3"]
    B.conv("l1_c3", t["x0"], t["h1"], _oihw(Wt, "l1_c3"), c["bias"], 7, stride=1, pad=1)
    c = Wt["l1_e"]
    B.conv("l1_e", t["h1"], t["m1_raw"], _oihw(Wt, "l1_e"), c["bias"], 9)
    m1 = B.relu_block(t["m1_raw"], "m1", 32, H0, W0)
    c = Wt["l1_f"]
    B.conv("l1_f", m1, t["f1"], _oihw(Wt, "l1_f"), c["bias"], 6)
    p.add_concat(t["f1"], t["x0"], t["pair0"], 3)
    w_r = np.zeros((16, 32, 1, 1), dtype=np.int16)
    for o in range(16):
        w_r[o, o, 0, 0] = 2
        w_r[o, 16 + o, 0, 0] = 1
    B.conv("add_r", t["pair0"], t["r"], w_r, np.zeros(16, dtype="<i4"), 1)
    # l1_d merged: 2x2 s2 IC16 -> OC32 shift7 (lo weights/bias x2).  Input H0:
    # H0 % 4 == 0 so valid; output OH = H0/2 rows.  For H % 8 == 4, H0 = H and
    # OH = H1 exactly.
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
        if B.static_tail:
            # d0p is a view: d0 [H1] + permanent zero tail [Hpad]; no node
            d0_p = t["d0p"]
        else:
            p.add_concat(t["d0_rows"], t["zero_rows"], t["d0p"], 1)
            d0_p = t["d0p"]
    else:
        d0_p = t["d0"]
    # h2 = 3x3 conv on d0_lo (ic32 weights, hi cols zero)
    wc = _oihw(Wt, "l2_c3")
    w32 = np.zeros((16, 32, 3, 3), dtype=np.int16)
    w32[:, :16] = wc
    B.conv("l2_c3", d0_p, t["h2"], w32, Wt["l2_c3"]["bias"], 8, stride=1, pad=1)
    # c2 = concat(h2(16) | d0p(32)); l2_e IC48 remap
    p.add_concat(t["h2"], d0_p, t["c2"], 3)
    we = _oihw(Wt, "l2_e")
    w48 = np.zeros((64, 48, 1, 1), dtype=np.int16)
    w48[:, 0:16] = we[:, 0:16]
    w48[:, 32:48] = we[:, 16:32]
    B.conv("l2_e", t["c2"], t["m2_raw"], w48, Wt["l2_e"]["bias"], 8)
    m2 = B.relu_block(t["m2_raw"], "m2", 64, Hp1, W1)
    # l2_f merged: OC32 IC64 1x1, per-output-channel shift [6]*16 + [7]*16
    wf2 = np.concatenate([_oihw(Wt, "l2_f_lo"), _oihw(Wt, "l2_f_hi")], axis=0)
    bf2 = np.concatenate([Wt["l2_f_lo"]["bias"], Wt["l2_f_hi"]["bias"]])
    sh2 = [6] * 16 + [7] * 16
    B.conv("l2_f_merge", m2, t["f2"], wf2, bf2, 6, shifts=sh2)
    # e0_in = concat(d0p(32) | f2(32)); e0 merged IC64 -> OC32 shift1
    p.add_concat(d0_p, t["f2"], t["e0_in"], 3)
    w_e0 = np.zeros((32, 64, 1, 1), dtype=np.int16)
    for o in range(16):
        w_e0[o, o, 0, 0] = 1            # d0_lo
        w_e0[o, 32 + o, 0, 0] = 2       # f2_lo
        w_e0[16 + o, 16 + o, 0, 0] = 1  # d0_hi
        w_e0[16 + o, 48 + o, 0, 0] = 2  # f2_hi
    B.conv("e0_merge", t["e0_in"], t["e0"], w_e0, np.zeros(32, dtype="<i4"), 1)
    if Hpad > 0:
        p.add_concat(t["e0_rows"], t["zero_rows"], t["e0p"], 1)
        e0_p = t["e0p"]
    else:
        e0_p = t["e0"]
    # h3 = 3x3 conv on e0_lo
    wc = _oihw(Wt, "l3_c3")
    w32 = np.zeros((16, 32, 3, 3), dtype=np.int16)
    w32[:, :16] = wc
    B.conv("l3_c3", e0_p, t["h3"], w32, Wt["l3_c3"]["bias"], 8, stride=1, pad=1)
    # c3 = concat(h3(16) | e0(32)); l3_e IC48 remap
    p.add_concat(t["h3"], t["e0"], t["c3"], 3)
    we = _oihw(Wt, "l3_e")
    w48 = np.zeros((64, 48, 1, 1), dtype=np.int16)
    w48[:, 0:16] = we[:, 0:16]
    w48[:, 32:48] = we[:, 16:32]
    B.conv("l3_e", t["c3"], t["m3_raw"], w48, Wt["l3_e"]["bias"], 7)
    m3 = B.relu_block(t["m3_raw"], "m3", 64, Hp1, W1)
    # l3_f merged OC32 IC64 shift6
    wf3 = np.concatenate([_oihw(Wt, "l3_f_lo"), _oihw(Wt, "l3_f_hi")], axis=0)
    bf3 = np.concatenate([Wt["l3_f_lo"]["bias"], Wt["l3_f_hi"]["bias"]])
    B.conv("l3_f_merge", m3, t["f3"], wf3, bf3, 6)
    # z3_in = concat(e0(32) | f3(32)); z3 merged shift0
    p.add_concat(t["e0"], t["f3"], t["z3_in"], 3)
    w_z3 = np.zeros((32, 64, 1, 1), dtype=np.int16)
    for o in range(16):
        w_z3[o, o, 0, 0] = 1
        w_z3[o, 32 + o, 0, 0] = 1
        w_z3[16 + o, 16 + o, 0, 0] = 2
        w_z3[16 + o, 48 + o, 0, 0] = 1
    B.conv("z3_merge", t["z3_in"], t["z3"], w_z3, np.zeros(32, dtype="<i4"), 0)
    # l3_up merged: IC32 -> OC128 block diagonal shift8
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

    # D2S: 32B-row gather needs K = H0*W1 rows; if > 65536 use planar split +
    # single row Gather (crow = W1*32, K = H0 rows).
    K32 = H0 * W1
    row_gather = bool(B.opts.get("row_gather", K32 > 65536))
    if row_gather:
        # up_sum0 (ch 0..31 = dy0 plane) / up_sum1 (ch 32..63 = dy1 plane)
        w0 = np.zeros((32, 128, 1, 1), dtype=np.int16)
        w1 = np.zeros((32, 128, 1, 1), dtype=np.int16)
        for o in range(32):
            w0[o, o, 0, 0] = 1
            w0[o, 64 + o, 0, 0] = 1
            w1[o, 32 + o, 0, 0] = 1
            w1[o, 96 + o, 0, 0] = 1
        B.conv("up_sum0", t["up"], t["up_sum0"], w0, np.zeros(32, dtype="<i4"), 0)
        B.conv("up_sum1", t["up"], t["up_sum1"], w1, np.zeros(32, dtype="<i4"), 0)
        crow = W1 * 32
        data = p.flat("up_sum_planes", B.b["upsum"], 0, 2 * Hp1 * W1 * 32, DT_INT8)
        idx = np.zeros(H0, dtype=np.int64)
        for h in range(H0):
            idx[h] = (h % 2) * Hp1 + (h // 2)
        it = p.const_i32("idx_d2s", idx)
        p.add_gather(data, it, t["d2s"], crow, axis=0)
    else:
        w_sum = np.zeros((64, 128, 1, 1), dtype=np.int16)
        for o in range(64):
            w_sum[o, o, 0, 0] = 1
            w_sum[o, 64 + o, 0, 0] = 1
        B.conv("up_sum", t["up"], t["up_sum"], w_sum, np.zeros(64, dtype="<i4"), 0)
        K = K32
        idx = np.zeros(K, dtype=np.int64)
        for h in range(H0):
            for j in range(W1):
                idx[h * W1 + j] = ((h // 2) * W1 + j) * 2 + (h % 2)
        data = p.flat("up_sum_flat", B.b["upsum"], 0, Hp1 * W1 * 64, DT_INT8)
        it = p.const_i32("idx_d2s", idx)
        p.add_gather(data, it, t["d2s"], 32, axis=0)

    # final add out = clamp(r + d2s)
    p.add_concat(t["r"], t["d2s"], t["out_pair"], 3)
    w_out = np.zeros((16, 32, 1, 1), dtype=np.int16)
    for o in range(16):
        w_out[o, o, 0, 0] = 1
        w_out[o, 16 + o, 0, 0] = 1
    B.conv("add_out", t["out_pair"], t["out"], w_out, np.zeros(16, dtype="<i4"), 0)

    p.row_gather = row_gather
    p.static_tail = B.static_tail
    pack_arena(p, t)
    validate(p)
    return p


# ---------------------------------------------------------------------------
# arena liveness packing (64B-aligned, single buffer id 1)
# ---------------------------------------------------------------------------
def _op_io(p, op):
    k = op[0]
    if k == OP_CONV:
        c = p.convs[op[1]]
        return [c["in_t"]], [c["out_t"]]
    if k == OP_QUANT:
        return [op[1], op[4], op[5]], [op[3]]
    if k == OP_GATHER:
        return [op[1], op[4]], [op[3]]
    if k == OP_CONCAT:
        ins = [op[1], op[2]] + ([op[5]] if op[5] != 0xFFFFFFFF else [])
        return ins, [op[3]]
    if k in (OP_PAD, OP_ACT):
        return [op[1]], [op[3]]
    raise ValueError(k)


def _pack(p, pool, key):
    placed = []
    for c in sorted(pool, key=key):
        sz, off = c["size"], 0
        while True:
            bad = None
            for q in placed:
                if q["birth"] <= c["death"] and c["birth"] <= q["death"]:
                    if off < q["arena_off"] + q["size"] and off + sz > q["arena_off"]:
                        bad = max(bad or 0, q["arena_off"] + q["size"])
            if bad is None:
                break
            off = align(bad)
        c["arena_off"] = off
        placed.append(c)
    return max((c["arena_off"] + c["size"] for c in placed), default=0), placed


def _conflict(c, q):
    return c["birth"] <= q["death"] and q["birth"] <= c["death"]


def _pack_fixed(objs, fixed, key, limit=None):
    placed = [dict(q) for q in fixed]
    placed.sort(key=lambda q: q["arena_off"])
    for c in sorted(objs, key=key):
        sz, off = c["size"], 0
        while True:
            bad = None
            for q in placed:
                if _conflict(c, q):
                    if off < q["arena_off"] + q["size"] and off + sz > q["arena_off"]:
                        bad = max(bad or 0, q["arena_off"] + q["size"])
            if bad is None:
                break
            off = align(bad)
            if limit is not None and off + sz > limit:
                return None, None
        c["arena_off"] = off
        placed.append(c)
    peak = max((q["arena_off"] + q["size"] for q in placed), default=0)
    if limit is not None and peak > limit:
        return None, None
    return peak, placed


def pack_arena(p, t):
    """Single 64B-aligned arena (buffer id=1).  All dynamic buffers are
    liveness-packed; disjoint-lifetime objects may share bytes.  If Hpad>0:
      * static_tail (H % 8 == 4): d0 data [H1 rows] is pinned so that the
        permanent zero tail [Hpad rows] immediately follows it at the top of
        the arena -> d0p view spans both; zero_off/zero_bytes in header tell
        runtime to zero that tail once at alloc.  Buffer id1 only.
      * otherwise: zero rows live in a separate buffer id2 "zero_pad_rows"
        (runtime auto-zeroes "zero_*" buffers).
    """
    n = len(p.ops)
    bufname = {b["id"]: b["name"] for b in p.buffers}
    bufbytes = {b["id"]: b["bytes"] for b in p.buffers}
    reads, writes = defaultdict(list), defaultdict(list)
    for i, op in enumerate(p.ops):
        ins, outs = _op_io(p, op)
        for x in ins:
            reads[x].append(i)
        for x in outs:
            writes[x].append(i)
    objs = {}
    for tt in p.tensors:
        if tt["cls"] == CLS_CONST or tt["buf"] == 0:
            continue
        nm = bufname[tt["buf"]]
        e = objs.setdefault(nm, dict(name=nm, bytes=bufbytes[tt["buf"]],
                                     write_idx=[], read_idx=[], tids=[]))
        e["tids"].append(tt["id"])
        e["write_idx"] += writes.get(tt["id"], [])
        e["read_idx"] += reads.get(tt["id"], [])
    for nm, e in objs.items():
        for tid in e["tids"]:
            if tid == p.input_id:
                e["write_idx"].append(-1)
            if tid == p.output_id:
                e["read_idx"].append(n)
        e["birth"] = min(e["write_idx"]) if e["write_idx"] else -1
        e["death"] = max(e["read_idx"]) if e["read_idx"] else n
        e["size"] = align(e["bytes"])
    Hpad = p.Hpad
    static_tail = getattr(p, "static_tail", False)
    zbytes = Hpad * p.W1 * 32 if Hpad > 0 else 0
    pool = [e for nm, e in objs.items() if nm != "ztail"]
    if static_tail:
        d0 = next(e for e in pool if e["name"] == "d0")
        others = [e for e in pool if e["name"] != "d0"]
        keys = [lambda c: (-c["size"], c["birth"]),
                lambda c: (c["birth"], -c["size"]),
                lambda c: (-c["size"], -c["death"]),
                lambda c: (c["death"], -c["size"])]
        # lower bound: max live sum (excluding tail), including d0 only when live
        times = sorted(set([-1, n] + [c["birth"] for c in pool] + [c["death"] for c in pool]))
        lb = 0
        for tt in range(-1, n + 1):
            s = sum(c["size"] for c in pool if c["birth"] <= tt <= c["death"])
            lb = max(lb, s)
        best = None
        P = align(lb)
        for _ in range(400):
            fixed = [dict(name="__tail__", size=zbytes, birth=-10**9, death=10**9,
                          arena_off=P - zbytes),
                     dict(name="d0", size=d0["size"], birth=d0["birth"], death=d0["death"],
                          arena_off=P - zbytes - d0["size"])]
            for ki, key in enumerate(keys):
                ps = [dict(c) for c in others]
                pk, placed = _pack_fixed(ps, fixed, key, limit=P)
                if placed is not None:
                    if best is None or pk < best[0]:
                        best = (pk, ki, placed, P)
                    break
            if best is not None:
                break
            P = align(P + 4096)
        assert best is not None, "no arena packing"
        pk, ki, placed, P = best
        base = {c["name"]: c["arena_off"] for c in placed}
        zero_off, zero_bytes = P - zbytes, zbytes
        arena_bytes = P
        placed = [c for c in placed if c["name"] != "__tail__"]
        placed.append(dict(name="d0", size=d0["size"], arena_off=base["d0"],
                           birth=d0["birth"], death=d0["death"], bytes=d0["bytes"],
                           pinned=True))
        extra_bufs = []
    else:
        keys = [lambda c: (-c["size"], c["birth"]),
                lambda c: (c["birth"], -c["size"]),
                lambda c: (-c["size"], -c["death"]),
                lambda c: (c["death"], -c["size"])]
        best = None
        for ki, key in enumerate(keys):
            ps = [dict(c) for c in pool]
            pk, placed = _pack_fixed(ps, [], key)
            if best is None or pk < best[0]:
                best = (pk, ki, placed)
        pk, ki, placed = best
        base = {c["name"]: c["arena_off"] for c in placed}
        arena_bytes = align(pk)
        zero_off, zero_bytes = 0, 0
        extra_bufs = []
        if zbytes:
            base["ztail"] = 0
            extra_bufs.append(dict(id=2, name="zero_pad_rows",
                                   bytes=align(zbytes, ALIGN)))
    # rewrite tensors
    for tt in p.tensors:
        if tt["cls"] == CLS_CONST or tt["buf"] == 0:
            continue
        nm = bufname[tt["buf"]]
        if nm == "ztail":
            if static_tail:
                tt["buf"] = ARENA_BUF
                tt["off"] = zero_off + tt["off"]
            else:
                tt["buf"] = 2
                tt["off"] = 0
        else:
            tt["off"] = base[nm] + tt["off"]
            tt["buf"] = ARENA_BUF
    p.buffers = [dict(id=ARENA_BUF, name="arena", bytes=int(arena_bytes))] + extra_bufs
    p.arena_bytes = int(arena_bytes)
    p.zero_off = int(zero_off)
    p.zero_bytes = int(zero_bytes)
    p.arena_info = dict(peak=pk, heuristic=ki,
                        objects=sorted(placed, key=lambda c: c["arena_off"]),
                        zero_off=zero_off, zero_bytes=zero_bytes,
                        static_tail=static_tail, row_gather=getattr(p, "row_gather", False))


# ---------------------------------------------------------------------------
# validation
# ---------------------------------------------------------------------------
def validate(p):
    assert p.input_id is not None and p.output_id is not None
    nt = len(p.tensors)
    ab = p.arena_bytes
    bufmap = {b["id"]: b for b in p.buffers}
    for i, t in enumerate(p.tensors):
        assert t["id"] == i
        if t["cls"] == CLS_CONST:
            assert t["buf"] == 0 and t["off"] + t["bytes"] <= len(p.blob)
        elif t["buf"] == ARENA_BUF:
            assert t["off"] >= 0 and t["off"] + t["bytes"] <= ab, (
                t["name"], t["off"], t["bytes"], ab)
            if t["cls"] == CLS_NHWC:
                assert t["C"] > 0 and t["H"] > 0 and t["W"] > 0
        else:
            b = bufmap.get(t["buf"])
            assert b is not None and b["name"].startswith("zero_"), (t["name"], t["buf"])
            assert t["off"] >= 0 and t["off"] + t["bytes"] <= b["bytes"]
    assert p.zero_bytes == 0 or (p.zero_off + p.zero_bytes <= ab and p.zero_off % 64 == 0)
    for c in p.convs:
        assert c["in_t"] < nt and c["out_t"] < nt
        assert c["w_off"] + c["w_len"] <= len(p.blob)
        assert c["b_off"] + c["b_len"] <= len(p.blob)
        ti, to = p.tensors[c["in_t"]], p.tensors[c["out_t"]]
        assert ti["dtype"] == DT_INT8 and ti["cls"] == CLS_NHWC, (c["name"], ti["dtype"])
        assert to["dtype"] == c["out_dtype"], (c["name"], to["dtype"], c["out_dtype"])
        assert c["ic"] % 16 == 0 and c["oc"] % 16 == 0, (c["name"], c["ic"], c["oc"])
        if "shifts" in c:
            assert len(c["shifts"]) == c["oc"]
            assert all(0 <= s <= 30 for s in c["shifts"]), c["name"]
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


# ---------------------------------------------------------------------------
# plan dict / binary XFG4
# ---------------------------------------------------------------------------
def _collect_shifts(p, convs):
    table = []
    out = []
    for c in convs:
        cc = dict(c)
        if "shifts" in cc:
            sh = [int(s) for s in cc["shifts"]]
            cc["shift_off"] = len(table)
            cc["shift_len"] = len(sh)
            table += sh
        else:
            cc["shift_off"] = 0
            cc["shift_len"] = 0
        out.append(cc)
    return out, table


def plan_to_dict(p):
    convs, table = _collect_shifts(p, p.convs)
    bufs = [dict(id=0, name="const", bytes=len(p.blob))] + \
           [dict(b) for b in p.buffers]
    d = dict(name=p.name, H=p.H, W=p.W, H1=p.H1, W1=p.W1,
             Hp1=p.Hp1, Wp1=p.Wp1, Hp0=p.Hp0, Wp0=p.Wp0,
             H0=p.H0, W0=p.W0, Hpad=p.Hpad, N0=p.N0, N1=p.N1,
             input_id=p.input_id, output_id=p.output_id,
             flags=p.flags, arena_bytes=p.arena_bytes,
             zero_off=p.zero_off, zero_bytes=p.zero_bytes,
             nshift=len(table), shift_table=table,
             buffers=bufs,
             tensors=[dict(t) for t in p.tensors],
             convs=convs,
             ops=[dict(kind=OP_NAMES[o[0]], a=o[1], b=o[2], out=o[3],
                       p=list(o[4:])) for o in p.ops])
    return d, bytes(p.blob)


def write_plan4(p, out_path):
    cnt = validate(p)
    d, blob = plan_to_dict(p)
    bufs = d["buffers"]
    convs, table = d["convs"], d["shift_table"]
    out = bytearray()
    out += MAGIC4
    out += struct.pack("<14I", VERSION, p.H, p.W, p.Hp1, p.Wp1,
                       len(bufs), len(p.tensors), len(convs), len(p.ops),
                       p.input_id, p.output_id, len(table), p.flags, 0)
    out += struct.pack("<4Q", len(blob), p.arena_bytes, p.zero_off, p.zero_bytes)
    assert len(out) == 96, len(out)
    for buf in bufs:
        nb = buf["name"].encode()
        out += struct.pack("<IQI", buf["id"], buf["bytes"], len(nb)) + nb
        while len(out) % 4:
            out += b"\x00"
    for t in d["tensors"]:
        nb = t["name"].encode()
        out += struct.pack("<IIIIIIIQQI", t["id"], t["cls"], t["dtype"], t["C"], t["H"],
                           t["W"], t["buf"], t["off"], t["bytes"], len(nb)) + nb
        while len(out) % 4:
            out += b"\x00"
    for c in convs:
        nb = c["name"].encode()
        out += struct.pack("<16I", c["ic"], c["oc"], c["kh"], c["kw"], c["stride"],
                           c["pad"], c["shift"], c["out_dtype"], c["w_off"], c["w_len"],
                           c["b_off"], c["b_len"], c["in_t"], c["out_t"],
                           c["shift_off"], c["shift_len"])
        out += struct.pack("<I", len(nb)) + nb
        while len(out) % 4:
            out += b"\x00"
    for o in p.ops:
        out += struct.pack("<12I", *o)
    for s in table:
        out += struct.pack("<H", s)
    while len(out) % 8:
        out += b"\x00"
    out += blob
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_bytes(out)
    return len(out), cnt


def load_xfg4(path):
    raw = Path(path).read_bytes()
    assert raw[:8] == MAGIC4, "bad XNNLFG4 magic"
    off = 8
    (ver, H, W, Hp1, Wp1, nbufs, nt, nconv, nops, inp, outp,
     nshift, flags, reserved) = struct.unpack_from("<14I", raw, off)
    off += 56
    blob_sz, arena_bytes, zero_off, zero_bytes = struct.unpack_from("<4Q", raw, off)
    off += 32
    assert ver == VERSION, ver
    assert off == 96, off

    def pad4(o):
        return (o + 3) & ~3

    buffers = []
    for _ in range(nbufs):
        bid, nbytes, nl = struct.unpack_from("<IQI", raw, off)
        off += 16
        nm = raw[off:off + nl].decode()
        off = pad4(off + nl)
        buffers.append(dict(id=bid, name=nm, bytes=nbytes))
    tensors = []
    for _ in range(nt):
        tid, cls, dt, C, h, w, buf, toff, bytes_, nl = struct.unpack_from(
            "<IIIIIIIQQI", raw, off)
        off += struct.calcsize("<IIIIIIIQQI")
        nm = raw[off:off + nl].decode()
        off = pad4(off + nl)
        tensors.append(dict(id=tid, cls=cls, dtype=dt, C=C, H=h, W=w, buf=buf,
                            off=toff, bytes=bytes_, name=nm))
    convs = []
    for _ in range(nconv):
        (ic, oc, kh, kw, stride, pad, shift, odt, woff, wlen, boff, blen,
         it, ot, shoff, shlen) = struct.unpack_from("<16I", raw, off)
        off += 64
        nl, = struct.unpack_from("<I", raw, off)
        off += 4
        nm = raw[off:off + nl].decode()
        off = pad4(off + nl)
        c = dict(name=nm, ic=ic, oc=oc, kh=kh, kw=kw, stride=stride, pad=pad,
                 shift=shift, out_dtype=odt, w_off=woff, w_len=wlen, b_off=boff,
                 b_len=blen, in_t=it, out_t=ot, shift_off=shoff, shift_len=shlen)
        convs.append(c)
    ops = []
    for _ in range(nops):
        v = struct.unpack_from("<12I", raw, off)
        off += 48
        ops.append(dict(kind=OP_NAMES[v[0]], a=v[1], b=v[2], out=v[3],
                        p=list(v[4:12])))
    table = list(struct.unpack_from("<%dH" % nshift, raw, off)) if nshift else []
    off += 2 * nshift
    while off % 8:
        off += 1
    blob = raw[off:off + blob_sz]
    assert len(blob) == blob_sz and off + blob_sz == len(raw), (off, blob_sz, len(raw))
    for c in convs:
        if c["shift_len"]:
            assert c["shift_len"] == c["oc"]
            assert c["shift_off"] + c["shift_len"] <= len(table)
            c["shifts"] = table[c["shift_off"]:c["shift_off"] + c["shift_len"]]
    H1, W1 = H // 2, W // 2
    Hp0, Wp0 = f2.align(H, 4), W
    H0 = Hp0
    plan = dict(name="xfg4", H=H, W=W, H1=H1, W1=W1, Hp1=Hp1, Wp1=Wp1,
                Hp0=Hp0, Wp0=Wp0, H0=H0, W0=W, Hpad=Hp1 - H1,
                N0=H0 * W, N1=Hp1 * W1, input_id=inp, output_id=outp,
                flags=flags, arena_bytes=arena_bytes, zero_off=zero_off,
                zero_bytes=zero_bytes, nshift=nshift, shift_table=table,
                buffers=buffers, tensors=tensors, convs=convs, ops=ops)
    return plan, blob


def emit_json(p, path, cnt=None):
    d, blob = plan_to_dict(p)
    d["op_counts"] = dict(cnt) if cnt else None
    d["arena"] = dict(bytes=p.arena_bytes, zero_off=p.zero_off,
                      zero_bytes=p.zero_bytes,
                      peak=getattr(p, "arena_info", {}).get("peak"),
                      static_tail=getattr(p, "static_tail", False),
                      row_gather=getattr(p, "row_gather", False))
    d["notes"] = ("XFG4: input/output tensors are NHWC [align4(H), W, 16] int8; "
                  "arena buffer id=1; zero region [zero_off, zero_off+zero_bytes) "
                  "must be zeroed once at alloc; conv shift_len>0 uses u16 "
                  "shift_table[shift_off:shift_off+shift_len] per output channel.")
    Path(path).write_text(json.dumps(d, indent=1))


# ---------------------------------------------------------------------------
# verification (simulator: fullgraph_model.run_xfg2_plan on loaded xfg4 plan)
# ---------------------------------------------------------------------------
def _md5(a):
    import hashlib
    return hashlib.md5(np.ascontiguousarray(a).tobytes()).hexdigest()


def _sim_plan(plan, blob, x0):
    import fullgraph_model as fm
    return fm.run_xfg2_plan(x0, plan, blob)


def cmd_compile(args):
    p = compile_lite_v4(args.weights, args.h, args.w,
                        opts=dict(static_tail=not args.no_static_tail,
                                  row_gather=not args.no_row_gather))
    n, cnt = write_plan4(p, args.output)
    print("xnnlc_fg4: H=%d W=%d -> L0 %dx%d, L1 %dx%d (Hpad=%d, static_tail=%s, "
          "row_gather=%s); 1 arena %.2f MB, zero %d B @%d, %d tensors, %d convs, "
          "%d ops, plan %d B, blob %d B" % (
              p.H, p.W, p.H0, p.W0, p.Hp1, p.Wp1, p.Hpad, p.static_tail,
              p.row_gather, p.arena_bytes / 1e6, p.zero_bytes, p.zero_off,
              len(p.tensors), len(p.convs), len(p.ops), n, len(p.blob)))
    print("  ops:", ", ".join("%s=%d" % kv for kv in sorted(cnt.items())))
    if args.emit_json:
        emit_json(p, args.emit_json, cnt)
    return p


def cmd_compile5(args):
    outdir = Path(args.dir)
    outdir.mkdir(parents=True, exist_ok=True)
    for H, W in SHAPES:
        p = compile_lite_v4(args.weights, H, W)
        base = outdir / ("fg4_%dx%d" % (H, W))
        n, cnt = write_plan4(p, str(base) + ".xfg4")
        emit_json(p, str(base) + ".json", cnt)
        print("%4dx%-4d ops=%d %s arena=%.2fMB zero=%dB@%d plan=%dB md5(arena-free sim)=" %
              (H, W, len(p.ops), dict(cnt), p.arena_bytes / 1e6, p.zero_bytes,
               p.zero_off, n))


def cmd_verify(args):
    import lite_ref as ref
    d = Path(args.dir)
    shapes = SHAPES + (BOUNDARY if args.boundary else [])
    ok = True
    for H, W in shapes:
        plan, blob = load_xfg4(str(d / ("fg4_%dx%d.xfg4" % (H, W)))) if \
            (d / ("fg4_%dx%d.xfg4" % (H, W))).exists() else \
            (compile_lite_v4(args.weights, H, W), None)
        if blob is None:
            p = plan
            _, blob = plan_to_dict(p)[0], bytes(p.blob)
            plan = load_xfg4_from_plan(p)
        amp = 24 if (H, W) == (540, 960) else args.amp
        x0 = ref.make_input(H, W, seed=0, amp=amp)
        gold = ref.run_lite(x0, ref.load_weights(), checks=False)
        out = _sim_plan(plan, blob, x0)
        nd = int((out.astype(np.int16) != gold.astype(np.int16)).sum())
        ok &= nd == 0
        print("  %4dx%-4d %s Hpad=%d zero=%dB ops=%d(%s) gold=%s out=%s ndiff=%d %s" % (
            H, W, "ok" if nd == 0 else "FAIL", plan["Hpad"], plan["zero_bytes"],
            len(plan["ops"]),
            ",".join("%s%d" % (k[:4], v) for k, v in sorted(
                Counter(o["kind"] for o in plan["ops"]).items())),
            _md5(gold), _md5(out), nd, "" if nd == 0 else "!!!"))
    if args.stress:
        print("== stress: boundary shapes x seeds 0..3 x amp {8,48,127} ==")
        Wt = ref.load_weights()
        fails = cases = 0
        for H, W in BOUNDARY:
            p = compile_lite_v4(args.weights, H, W)
            pl = load_xfg4_from_plan(p)
            bl = bytes(p.blob)
            for seed in range(4):
                for amp in (8, 48, 127):
                    x0 = ref.make_input(H, W, seed=seed, amp=amp)
                    gold = ref.run_lite(x0, Wt, checks=False)
                    out = _sim_plan(pl, bl, x0)
                    cases += 1
                    if _md5(out) != _md5(gold):
                        fails += 1
                        print("  FAIL", H, W, seed, amp)
        print("  stress cases=%d fails=%d" % (cases, fails))
        ok &= fails == 0
    print("VERIFY", "OK" if ok else "FAILED")
    return ok


def load_xfg4_from_plan(p):
    """Return a simulator-compatible plan dict from a Plan4 (by re-reading via
    an in-memory round-trip of write_plan4/load_xfg4)."""
    import tempfile
    import os
    fd, tmp = tempfile.mkstemp(suffix=".xfg4")
    os.close(fd)
    try:
        write_plan4(p, tmp)
        plan, blob = load_xfg4(tmp)
    finally:
        os.unlink(tmp)
    return plan


def main():
    ap = argparse.ArgumentParser(description="xnnlc_fg4: V4 XFG4 full-graph compiler")
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("compile")
    c.add_argument("--weights", required=True)
    c.add_argument("--h", type=int, required=True)
    c.add_argument("--w", type=int, required=True)
    c.add_argument("-o", "--output", required=True)
    c.add_argument("--emit-json")
    c.add_argument("--no-static-tail", action="store_true")
    c.add_argument("--no-row-gather", action="store_true")
    c = sub.add_parser("compile5")
    c.add_argument("--weights", required=True)
    c.add_argument("--dir", required=True)
    c = sub.add_parser("verify")
    c.add_argument("--dir", default=str(HERE / "out" / "xfg4"))
    c.add_argument("--weights", default=str(HERE / "out" / "lite_weights.bin"))
    c.add_argument("--amp", type=int, default=48)
    c.add_argument("--boundary", action="store_true")
    c.add_argument("--stress", action="store_true")
    a = ap.parse_args()
    if a.cmd == "compile":
        cmd_compile(a)
    elif a.cmd == "compile5":
        cmd_compile5(a)
    else:
        ok = cmd_verify(a)
        sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
