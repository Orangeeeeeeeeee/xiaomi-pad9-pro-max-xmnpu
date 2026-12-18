#!/usr/bin/env python3
"""xnnlc_fg5.py - V5 full-graph NPU compiler (XFG4 binary format, V5 topology).

Bit-exact node reductions on top of V4 (xnnlc_fg4.py):

  A. Copy-channel fused 3x3 convs (removes 2 CONCAT nodes, unchanged maths):
       l2_c3 : 3x3 IC32 -> OC48 on d0p, rows 0..15 = l2_c3 (shift 8),
               rows 16..31 = center identity copy of d0_lo, rows 32..47 =
               center identity copy of d0_hi (shift 0).  Output c2 is directly
               [h2 | d0_lo | d0_hi] (the old 48ch c2 layout with dead cols
               16..31 removed); l2_e weights unchanged.
       l3_c3 : 3x3 IC32 -> OC48 on e0p, rows 0..15 = l3_c3 (shift 8),
               rows 16..31 = copy e0_lo, rows 32..47 = copy e0_hi (shift 0).
               Output c3 = [h3 | e0_lo | e0_hi]; l3_e weights unchanged.
  B. Prefix-zero layouts (removes Hpad>0 padding CONCAT nodes):
       d0block = [L zero prefix rows | d0 output OH rows],  d0p = view at 0.
       e0block = [e0 output P rows | L zero tail rows],     e0p = view at L.
       L = Hp1 - H1 = Hpad.  Rows 0..L-1 of d0block and rows P..P+L-1 of
       e0block are never written; a one-time arena zero at setup (XFG4
       zero_off=0, zero_bytes=arena_bytes) makes them permanent zeros.
       Level-1 branch 1 (l2_c3..e0_merge) runs on frame S = [L..P-1] (old row
       r = S row L+r); level-1 branch 2 (l3_c3..D2S) runs on the old frame
       via e0p (rows 0..R-1 valid, R..P-1 zero pad).
       Only used when Hpad>0 and W1 even (row bytes W1*32 multiple of 64 so
       d0/e0p offsets are 64B aligned); otherwise Hpad>0 odd-width boundary
       shapes fall back to the V4 concat(d0_rows, zero_rows) layout using a
       separate "zero_pad_rows" buffer (id 2).
  C. row_gather (K32=H0*W1 > 65536, e.g. 540x960): same planar up_sum0/1
     split as V4 (1 gather node instead of 4 chunks).

Op counts: Hpad=0 / Hpad>0 non-row-gather: 27 ops = 19 CONV + 3 QUANT +
4 CONCAT (pair0, e0_in, z3_in, out_pair) + 1 GATHER.
row_gather (540x960): 28 ops = 20 CONV + 3 QUANT + 4 CONCAT + 1 GATHER.
(V4 was 29/31/31.)

XFG4 binary format is unchanged (magic XNNLFG4, version 4, per-oc shift
table, arena buffer id 1, zero range).  V5 plans run on xnnl_fg4_rt.cpp
without runtime changes; note zero_bytes=arena_bytes for prefix layout
(runtime zeroes the whole arena once in setup).

Usage:
  python3 xnnlc_fg5.py compile --weights out/lite_weights.bin --h H --w W \
      -o out/xfg5/fg5_HxW.xfg4 --emit-json out/xfg5/fg5_HxW.json
  python3 xnnlc_fg5.py compile5 --weights out/lite_weights.bin --dir out/xfg5
  python3 xnnlc_fg5.py verify --dir out/xfg5 [--boundary] [--stress]
"""
import argparse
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
import xnnlc_fg4 as f4
from xnnlc_fg4 import (ALIGN, ARENA_BUF, BOUNDARY, CLS_CONST, CLS_FLAT,
                       CLS_NHWC, DT_FLOAT, DT_HALF, DT_INT8, DT_INT16,
                       DT_INT32, DT_UINT16, DT_UINT8, FLAG_ARENA, MAGIC4,
                       OP_ACT, OP_CONCAT, OP_CONV, OP_GATHER, OP_NAMES, OP_PAD,
                       OP_QUANT, Plan4, SHAPES, VERSION, _oihw, _op_io,
                       _whio, align, emit_json, load_xfg4, plan_to_dict,
                       validate, write_plan4)

MODE_PREFIX = "prefix"
MODE_CONCAT = "concat"
MODE_NONE = "none"


def _pack_fixed(objs, fixed, key, limit=None):
    return f4._pack_fixed(objs, fixed, key, limit)


class Builder5:
    def __init__(self, H, W, weights_path, opts=None):
        self.opts = dict(opts or {})
        p = Plan4(H, W, name="fsr412_lite_fg5")
        self.p = p
        self.Wt = xnnlc.read_litew1(weights_path)
        self.Hp1, self.W1 = p.Hp1, p.Wp1
        self.H0, self.W0 = p.H0, p.W0
        self.N0, self.N1 = p.N0, p.N1
        self.Hpad = p.Hpad
        self.H1 = p.H1
        H0, W0, Hp1, W1, N0, N1, Hpad = (
            self.H0, self.W0, self.Hp1, self.W1, self.N0, self.N1, self.Hpad)
        self.L = Hp1 - self.H1           # zero prefix / tail rows
        self.OH = H0 // 2                # output rows of l1_d_merge
        self.d0_H = self.OH
        if Hpad > 0:
            if W1 % 2 == 0 and not self.opts.get("force_concat", False):
                self.hpad_mode = MODE_PREFIX
            else:
                self.hpad_mode = MODE_CONCAT
        else:
            self.hpad_mode = MODE_NONE
        b = {}
        self.b = b

        def nb(name, nbytes):
            assert nbytes > 0, name
            b[name] = p.new_buf(name, align(int(nbytes), ALIGN))
            return b[name]

        # ---- level 0: [H0, W0] ----
        nb("x0", N0 * 16)
        nb("f1", N0 * 16)
        nb("pair0", 2 * N0 * 16)
        nb("r", N0 * 16)
        nb("d2s", N0 * 16)
        nb("out_pair", 2 * N0 * 16)
        nb("out", N0 * 16)
        nb("h1", N0 * 16)
        nb("m1_raw", N0 * 32)
        nb("m1_h", N0 * 32 * 2)
        nb("m1_i", N0 * 32)
        # ---- level 1: [Hp1, W1] ----
        if self.hpad_mode == MODE_PREFIX:
            # [L zero prefix rows][P scratch rows][L zero tail rows]
            # d0 tensor rows 0..OH-1 at row L; e0 tensor rows 0..P-1 at row L;
            # d0p view rows 0..P-1 (offset 0); e0p view rows 0..P-1 (offset 2L rows).
            nb("d0block", (Hp1 + 2 * self.L) * W1 * 32)
        elif self.hpad_mode == MODE_CONCAT:
            nb("d0base", self.OH * W1 * 32)
            nb("d0p_buf", Hp1 * W1 * 32)
            nb("e0", Hp1 * W1 * 32)
            nb("e0p_buf", Hp1 * W1 * 32)
            nb("ztail", Hpad * W1 * 32)
        else:
            nb("d0base", self.OH * W1 * 32)
            nb("e0", Hp1 * W1 * 32)
        nb("c2_in", Hp1 * W1 * 48)
        nb("m2_raw", Hp1 * W1 * 64)
        nb("m2_h", Hp1 * W1 * 64 * 2)
        nb("m2_i", Hp1 * W1 * 64)
        nb("f2", Hp1 * W1 * 32)
        nb("e0_in", Hp1 * W1 * 64)
        nb("c3_in", Hp1 * W1 * 48)
        nb("m3_raw", Hp1 * W1 * 64)
        nb("m3_h", Hp1 * W1 * 64 * 2)
        nb("m3_i", Hp1 * W1 * 64)
        nb("f3", Hp1 * W1 * 32)
        nb("z3_in", Hp1 * W1 * 64)
        nb("z3", Hp1 * W1 * 32)
        nb("up", Hp1 * W1 * 128)
        nb("upsum", Hp1 * W1 * 64)

    def mk_views(self):
        p, b = self.p, self.b
        H0, W0, Hp1, W1, N0 = self.H0, self.W0, self.Hp1, self.W1, self.N0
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
        L = self.L
        if self.hpad_mode == MODE_PREFIX:
            v("d0", "d0block", L * W1 * 32, self.OH, W1, 32)
            v("d0p", "d0block", 0, Hp1, W1, 32)
            v("e0", "d0block", L * W1 * 32, Hp1, W1, 32)
            v("e0p", "d0block", 2 * L * W1 * 32, Hp1, W1, 32)
        elif self.hpad_mode == MODE_CONCAT:
            v("d0", "d0base", 0, self.OH, W1, 32)
            v("d0_rows", "d0base", 0, self.H1, W1, 32)
            v("d0p", "d0p_buf", 0, Hp1, W1, 32)
            v("e0", "e0", 0, Hp1, W1, 32)
            v("e0_rows", "e0", 0, self.H1, W1, 32)
            v("e0p", "e0p_buf", 0, Hp1, W1, 32)
            v("zero_rows", "ztail", 0, self.Hpad, W1, 32)
        else:
            v("d0", "d0base", 0, self.OH, W1, 32)
            v("e0", "e0", 0, Hp1, W1, 32)
            t["d0p"] = t["d0"]
            t["e0p"] = t["e0"]
        v("c2", "c2_in", 0, Hp1, W1, 48)
        v("f2", "f2", 0, Hp1, W1, 32)
        v("m2_raw", "m2_raw", 0, Hp1, W1, 64)
        v("m2_h", "m2_h", 0, Hp1, W1, 64, DT_HALF)
        v("m2_u", "m2_i", 0, Hp1, W1, 64, DT_UINT8)
        v("m2_i", "m2_i", 0, Hp1, W1, 64)
        v("e0_in", "e0_in", 0, Hp1, W1, 64)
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


def compile_lite_v5(weights_path, H, W, opts=None):
    B = Builder5(H, W, weights_path, opts)
    p, Wt = B.p, B.Wt
    t = B.mk_views()
    H0, W0, Hp1, W1, Hpad = B.H0, B.W0, B.Hp1, B.W1, B.Hpad
    H1, OH, mode = B.H1, B.OH, B.hpad_mode
    # ---------------- level 0 ----------------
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
    if mode == MODE_CONCAT:
        p.add_concat(t["d0_rows"], t["zero_rows"], t["d0p"], 1)
    d0_p = t["d0p"]
    # l2_c3 fused: 3x3 on d0_lo (rows 0..15, shift 8) + copy d0_lo (16..31)
    # + copy d0_hi (32..47), shift 0 for copy rows.
    wc = _oihw(Wt, "l2_c3")
    w = np.zeros((48, 32, 3, 3), dtype=np.int16)
    w[0:16, 0:16] = wc
    for o in range(16):
        w[16 + o, o, 1, 1] = 1
        w[32 + o, 16 + o, 1, 1] = 1
    b = np.zeros(48, dtype="<i4")
    b[:16] = Wt["l2_c3"]["bias"]
    B.conv("l2_c3", d0_p, t["c2"], w, b, 8, stride=1, pad=1,
           shifts=[8] * 16 + [0] * 32)
    we = _oihw(Wt, "l2_e")
    w48 = np.zeros((64, 48, 1, 1), dtype=np.int16)
    w48[:, 0:16] = we[:, 0:16]
    w48[:, 32:48] = we[:, 16:32]
    B.conv("l2_e", t["c2"], t["m2_raw"], w48, Wt["l2_e"]["bias"], 8)
    m2 = B.relu_block(t["m2_raw"], "m2", 64, Hp1, W1)
    wf2 = np.concatenate([_oihw(Wt, "l2_f_lo"), _oihw(Wt, "l2_f_hi")], axis=0)
    bf2 = np.concatenate([Wt["l2_f_lo"]["bias"], Wt["l2_f_hi"]["bias"]])
    B.conv("l2_f_merge", m2, t["f2"], wf2, bf2, 6, shifts=[6] * 16 + [7] * 16)
    p.add_concat(t["d0p"], t["f2"], t["e0_in"], 3)
    w_e0 = np.zeros((32, 64, 1, 1), dtype=np.int16)
    for o in range(16):
        w_e0[o, o, 0, 0] = 1
        w_e0[o, 32 + o, 0, 0] = 2
        w_e0[16 + o, 16 + o, 0, 0] = 1
        w_e0[16 + o, 48 + o, 0, 0] = 2
    B.conv("e0_merge", t["e0_in"], t["e0"], w_e0, np.zeros(32, dtype="<i4"), 1)
    if mode == MODE_CONCAT:
        p.add_concat(t["e0_rows"], t["zero_rows"], t["e0p"], 1)
    e0_p = t["e0p"]
    # l3_c3 fused: 3x3 on e0_lo (rows 0..15, shift 8) + copy e0_lo (16..31)
    # + copy e0_hi (32..47), shift 0 for copy rows.
    wc = _oihw(Wt, "l3_c3")
    w = np.zeros((48, 32, 3, 3), dtype=np.int16)
    w[0:16, 0:16] = wc
    for o in range(16):
        w[16 + o, o, 1, 1] = 1
        w[32 + o, 16 + o, 1, 1] = 1
    b = np.zeros(48, dtype="<i4")
    b[:16] = Wt["l3_c3"]["bias"]
    B.conv("l3_c3", e0_p, t["c3"], w, b, 8, stride=1, pad=1,
           shifts=[8] * 16 + [0] * 32)
    we = _oihw(Wt, "l3_e")
    w48 = np.zeros((64, 48, 1, 1), dtype=np.int16)
    w48[:, 0:16] = we[:, 0:16]
    w48[:, 32:48] = we[:, 16:32]
    B.conv("l3_e", t["c3"], t["m3_raw"], w48, Wt["l3_e"]["bias"], 7)
    m3 = B.relu_block(t["m3_raw"], "m3", 64, Hp1, W1)
    wf3 = np.concatenate([_oihw(Wt, "l3_f_lo"), _oihw(Wt, "l3_f_hi")], axis=0)
    bf3 = np.concatenate([Wt["l3_f_lo"]["bias"], Wt["l3_f_hi"]["bias"]])
    B.conv("l3_f_merge", m3, t["f3"], wf3, bf3, 6)
    p.add_concat(e0_p, t["f3"], t["z3_in"], 3)
    w_z3 = np.zeros((32, 64, 1, 1), dtype=np.int16)
    for o in range(16):
        w_z3[o, o, 0, 0] = 1
        w_z3[o, 32 + o, 0, 0] = 1
        w_z3[16 + o, 16 + o, 0, 0] = 2
        w_z3[16 + o, 48 + o, 0, 0] = 1
    B.conv("z3_merge", t["z3_in"], t["z3"], w_z3, np.zeros(32, dtype="<i4"), 0)
    wu_lo = _oihw(Wt, "l3_up_lo")
    wu_hi = _oihw(Wt, "l3_up_hi")
    w_up = np.zeros((128, 32, 1, 1), dtype=np.int16)
    w_up[:64, :16] = wu_lo
    w_up[64:, 16:32] = wu_hi
    b_up = np.zeros(128, dtype=np.int64)
    b_up[:64] = Wt["l3_up_lo"]["bias"]
    b_up[64:] = Wt["l3_up_hi"]["bias"]
    B.conv("l3_up_merge", t["z3"], t["up"], w_up, b_up, 8)

    K32 = H0 * W1
    row_gather = bool(B.opts.get("row_gather", K32 > 65536))
    if row_gather:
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

    p.add_concat(t["r"], t["d2s"], t["out_pair"], 3)
    w_out = np.zeros((16, 32, 1, 1), dtype=np.int16)
    for o in range(16):
        w_out[o, o, 0, 0] = 1
        w_out[o, 16 + o, 0, 0] = 1
    B.conv("add_out", t["out_pair"], t["out"], w_out, np.zeros(16, dtype="<i4"), 0)

    p.row_gather = row_gather
    p.static_tail = False
    p.hpad_mode = mode
    p.prefix_mode = (mode == MODE_PREFIX)
    pack_arena5(p, t)
    validate(p)
    return p


compile_lite_v4 = compile_lite_v5   # compatibility alias


def pack_arena5(p, t):
    """Liveness-pack all dynamic buffers into ONE 64B-aligned arena (id 1).

    hpad_mode == prefix: no extra buffers; zero_off=0 zero_bytes=arena_bytes
      (whole arena zeroed once at setup; d0block zero-prefix and e0block zero
      tail rows are never written).
    hpad_mode == concat (odd W1): zero rows live in separate buffer id 2
      "zero_pad_rows" (runtime auto-zeroes "zero_*"); zero_off/zero_bytes=0.
    hpad_mode == none: no zero rows, no zero region.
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
    mode = p.hpad_mode
    zbytes = p.Hpad * p.W1 * 32 if mode == MODE_CONCAT else 0
    keys = [lambda c: (-c["size"], c["birth"]),
            lambda c: (c["birth"], -c["size"]),
            lambda c: (-c["size"], -c["death"]),
            lambda c: (c["death"], -c["size"])]
    extra_bufs = []
    if mode == MODE_PREFIX:
        # The zero-frame block [L zero | P scratch | L zero] is permanent:
        # its prefix/tail rows must never be written by any object in any
        # frame.  Pin the whole block at 0 or at the top of the arena.
        blk = objs["d0block"]
        bsize = align(blk["bytes"])
        others = [e for nm, e in objs.items() if nm != "d0block"]
        best = None
        perm0 = [dict(name="__blk__", size=bsize, birth=-10**9, death=10**9,
                      arena_off=0)]
        for ki, key in enumerate(keys):
            ps = [dict(c) for c in others]
            pk, placed = _pack_fixed(ps, perm0, key)
            if best is None or pk < best[0]:
                best = (align(pk), ki, placed, 0)
        # option B: others packed below block placed at top
        times = [c["birth"] for c in others] + [c["death"] for c in others]
        lb = 0
        for tt in range(-1, n + 1):
            lb = max(lb, sum(c["size"] for c in others
                             if c["birth"] <= tt <= c["death"]))
        X = align(lb)
        foundB = False
        for _ in range(200):
            for ki, key in enumerate(keys):
                ps = [dict(c) for c in others]
                perm = [dict(name="__blk__", size=bsize, birth=-10**9,
                             death=10**9, arena_off=X)]
                pk, placed = _pack_fixed(ps, perm, key, limit=X + bsize)
                if placed is not None:
                    foundB = True
                    if align(X + bsize) < best[0]:
                        best = (align(X + bsize), ki, placed, X)
                    break
            if foundB:
                break
            X = align(X + 4096)
            if X > 1 << 32:
                break
        arena_bytes, ki, placed_others, blk_off = best
        placed = [dict(c) for c in placed_others if c["name"] != "__blk__"]
        placed.append(dict(blk, arena_off=blk_off, pinned=True))
        pk = int(arena_bytes)
    else:
        pool = [e for nm, e in objs.items() if nm != "ztail"]
        bestp = None
        for ki, key in enumerate(keys):
            ps = [dict(c) for c in pool]
            pk0, placed0 = _pack_fixed(ps, [], key)
            if bestp is None or pk0 < bestp[0]:
                bestp = (pk0, ki, placed0)
        pk, ki, placed = bestp
        arena_bytes = align(pk)
        blk_off = 0
    base = {c["name"]: c["arena_off"] for c in placed}
    if mode == MODE_PREFIX:
        base["d0block"] = blk_off
        zero_off, zero_bytes = 0, int(arena_bytes)
    else:
        zero_off, zero_bytes = 0, 0
        if zbytes:
            base["ztail"] = 0
            extra_bufs.append(dict(id=2, name="zero_pad_rows",
                                   bytes=align(zbytes, ALIGN)))
    for tt in p.tensors:
        if tt["cls"] == CLS_CONST or tt["buf"] == 0:
            continue
        nm = bufname[tt["buf"]]
        if nm == "ztail":
            assert mode == MODE_CONCAT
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
                        static_tail=False, hpad_mode=mode,
                        row_gather=getattr(p, "row_gather", False))


# ---------------------------------------------------------------------------
# JSON / verify / CLI
# ---------------------------------------------------------------------------
def emit_json5(p, path, cnt=None):
    d, _blob = plan_to_dict(p)
    d["op_counts"] = dict(cnt) if cnt else None
    d["arena"] = dict(bytes=p.arena_bytes, zero_off=p.zero_off,
                      zero_bytes=p.zero_bytes,
                      peak=getattr(p, "arena_info", {}).get("peak"),
                      hpad_mode=getattr(p, "hpad_mode", None),
                      row_gather=getattr(p, "row_gather", False))
    d["notes"] = (
        "V5 XFG4-compatible plan (xnnlc_fg5.py): magic XNNLFG4, version 4. "
        "hpad_mode=prefix: zero_off=0 zero_bytes=arena_bytes must be zeroed "
        "once at setup; d0p/e0p are NHWC views with prefix/tail rows. "
        "hpad_mode=concat: buffer id2 zero_pad_rows holds zero pad rows. "
        "Per-output-channel shift table used by l2_c3/l3_c3/l2_f_merge.")
    Path(path).write_text(json.dumps(d, indent=1))


def _md5(a):
    import hashlib
    return hashlib.md5(np.ascontiguousarray(a).tobytes()).hexdigest()


def _sim_plan(plan, blob, x0):
    import fullgraph_model as fm
    return fm.run_xfg2_plan(x0, plan, blob)


def load_plan5(path):
    return load_xfg4(path)


def _plan_of_compiled(p):
    """Round-trip a Plan4 through write_plan4/load_xfg4 in memory."""
    import os
    import tempfile
    fd, tmp = tempfile.mkstemp(suffix=".xfg4")
    os.close(fd)
    try:
        write_plan4(p, tmp)
        plan, blob = load_xfg4(tmp)
    finally:
        os.unlink(tmp)
    return plan, blob


def cmd_compile(args):
    p = compile_lite_v5(args.weights, args.h, args.w,
                        opts=dict(row_gather=not args.no_row_gather,
                                  force_concat=args.force_concat))
    n, cnt = write_plan4(p, args.output)
    print("xnnlc_fg5: H=%d W=%d -> L0 %dx%d, L1 %dx%d (Hpad=%d, mode=%s, "
          "row_gather=%s); 1 arena %.2f MB, zero %d B @%d, %d tensors, "
          "%d convs, %d ops, plan %d B, blob %d B" % (
              p.H, p.W, p.H0, p.W0, p.Hp1, p.Wp1, p.Hpad, p.hpad_mode,
              p.row_gather, p.arena_bytes / 1e6, p.zero_bytes, p.zero_off,
              len(p.tensors), len(p.convs), len(p.ops), n, len(p.blob)))
    print("  ops:", ", ".join("%s=%d" % kv for kv in sorted(cnt.items())))
    if args.emit_json:
        emit_json5(p, args.emit_json, cnt)
    return p


def cmd_compile5(args):
    outdir = Path(args.dir)
    outdir.mkdir(parents=True, exist_ok=True)
    shapes = list(SHAPES) + (list(BOUNDARY) if args.boundary else [])
    for H, W in shapes:
        p = compile_lite_v5(args.weights, H, W)
        base = outdir / ("fg5_%dx%d" % (H, W))
        n, cnt = write_plan4(p, str(base) + ".xfg4")
        emit_json5(p, str(base) + ".json", cnt)
        print("%4dx%-4d mode=%-6s ops=%d %s arena=%.3fMB zero=%dB@%d plan=%dB" % (
            H, W, p.hpad_mode, len(p.ops), dict(cnt),
            p.arena_bytes / 1e6, p.zero_bytes, p.zero_off, n))


def cmd_verify(args):
    import lite_ref as ref
    d = Path(args.dir)
    shapes = SHAPES + (BOUNDARY if args.boundary else [])
    ok = True
    for H, W in shapes:
        fp = d / ("fg5_%dx%d.xfg4" % (H, W))
        if fp.exists():
            plan, blob = load_xfg4(str(fp))
        else:
            p = compile_lite_v5(args.weights, H, W)
            plan, blob = _plan_of_compiled(p)
        amp = 24 if (H, W) == (540, 960) else args.amp
        x0 = ref.make_input(H, W, seed=0, amp=amp)
        gold = ref.run_lite(x0, ref.load_weights(), checks=False)
        out = _sim_plan(plan, blob, x0)
        nd = int((out.astype(np.int16) != gold.astype(np.int16)).sum())
        ok &= nd == 0
        cnt = Counter(o["kind"] for o in plan["ops"])
        print("  %4dx%-4d %s zero=%dB ops=%d(%s) gold=%s out=%s ndiff=%d %s" % (
            H, W, "ok" if nd == 0 else "FAIL", plan["zero_bytes"],
            len(plan["ops"]),
            ",".join("%s%d" % (k[:4], v) for k, v in sorted(cnt.items())),
            _md5(gold), _md5(out), nd, "" if nd == 0 else "!!!"))
    if args.stress:
        print("== stress: boundary shapes x seeds 0..3 x amp {8,48,127} ==")
        Wt = ref.load_weights()
        fails = cases = 0
        for H, W in BOUNDARY:
            p = compile_lite_v5(args.weights, H, W)
            pl, bl = _plan_of_compiled(p)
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


def main():
    ap = argparse.ArgumentParser(description="xnnlc_fg5: V5 XFG4-compatible full-graph compiler")
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("compile")
    c.add_argument("--weights", required=True)
    c.add_argument("--h", type=int, required=True)
    c.add_argument("--w", type=int, required=True)
    c.add_argument("-o", "--output", required=True)
    c.add_argument("--emit-json")
    c.add_argument("--no-row-gather", action="store_true")
    c.add_argument("--force-concat", action="store_true")
    c = sub.add_parser("compile5")
    c.add_argument("--weights", required=True)
    c.add_argument("--dir", required=True)
    c.add_argument("--boundary", action="store_true")
    c = sub.add_parser("verify")
    c.add_argument("--dir", default=str(HERE / "out" / "xfg5"))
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
