#!/usr/bin/env python3
"""xnnlc_fg.py - full-graph NPU compiler for XRing O3 (xnnl) graph plans.

Compiles FSR 4.1.2 Lite (15 int8 convs + 3 relu + 6 add_shift + 2 concat +
1 d2s_add) into a single-graph NPU plan (XNNLFG1) executed by
tools/npu/src/xnnl_fg_rt.cpp.  Every op runs on the NPU; the only host work is
staging the input (zero-padded to [Hp0,Wp0,16]) and cropping the output valid
region [H,W,16].

Shape alignment (global, no CPU glue):
  H1 = H/2, W1 = W/2 (H,W even)
  Hp1 = align4(H1), Wp1 = align4(W1)
  Hp0 = 2*Hp1, Wp0 = 2*Wp1
  x0 = [Hp0,Wp0,16] (valid rows/cols top-left copied, rest zero)
  level-0 tensors: [Hp0,Wp0,C]; level-1 tensors: [Hp1,Wp1,C]
  padded level-1 pixels (h>=H1 or w>=W1) are zero-filled before each 3x3 conv
  (l2_c3, l3_c3); D2S reads only valid level-1 pixels -> no contamination.

Op mappings (all verified NPU primitives):
  conv            : xnnlConvCreateGraph (int8 weights OIHW [oc][kh][kw][ic])
  relu(int8)      : identity 1x1 conv -> HALF, Activation(RELU, HALF),
                    Quantize(HALF->INT8, scale=1, zp=0)
  add_shift a,b   : concat_flat(a,b) then 1x1 conv with weights
                    2^ea at [oc, oc] and 2^eb at [oc, Crow+oc], shift=eo
  concat_flat     : 2x ScatterNd on flat rows [2N,C] (even rows=A, odd rows=B,
                    which is exactly NHWC [N_pix, 2C] memory); the result tensor
                    is consumed as [1,H,W,2C]
  d2s             : Gather(axis=0) from up_sum flat rows [4*Hp1*Wp1,16]

Plan format (little endian, magic "XNNLFG1\\0"):
  header: u32 ver(=1), H, W, Hp1, Wp1, n_tensors, n_convs, n_ops,
          input_id, output_id, blob_size
  tensors[n]: u32 id, cls(0=L0,1=L1,2=const,3=scratch), dtype, C,
              blob_off, blob_len
  convs[n]:   u32 ic,oc,kh,kw,stride,pad,shift,out_dtype,
              w_off,w_len,b_off,b_len,in_t,out_t,
              u32 name_len, name bytes (padded to 4)
  ops[n]:     u32 kind, a, b, out, p0..p7
  blob:       weights/biases/const tensors (4-byte aligned)
"""
import argparse
import json
import os
import struct
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import xnnlc  # read_litew1  # noqa: E402

MAGIC = b"XNNLFG1\x00"
DT_FLOAT, DT_HALF, DT_INT8, DT_UINT8, DT_INT16, DT_INT32 = 0, 1, 4, 5, 6, 8

OP_CONV, OP_ACT, OP_QUANT, OP_SCATTER, OP_GATHER = 1, 2, 3, 4, 5
OP_NAMES = {1: "CONV", 2: "ACT", 3: "QUANT", 4: "SCATTER", 5: "GATHER"}


def align4(x):
    return (x + 3) & ~3


class FProgram:
    def __init__(self, H, W, name="fsr412_lite_fg"):
        assert H % 2 == 0 and W % 2 == 0, "H,W must be even"
        self.name = name
        self.H, self.W = H, W
        self.H1, self.W1 = H // 2, W // 2
        ah = int(os.environ.get("XNNLFG_ALIGN_H", "4"))
        aw = int(os.environ.get("XNNLFG_ALIGN_W", "4"))
        al = lambda x, a: ((x + a - 1) // a) * a if a > 1 else x
        self.Hp1, self.Wp1 = al(self.H1, ah), al(self.W1, aw)
        self.Hp0, self.Wp0 = 2 * self.Hp1, 2 * self.Wp1
        self.N0 = self.Hp0 * self.Wp0
        self.N1 = self.Hp1 * self.Wp1
        self.Kpad1 = self.N1 - self.H1 * self.W1
        self.tensors = []      # dicts: cls,dtype,C,blob(bytes|None),desc
        self.convs = []
        self.ops = []
        self.blob = bytearray()
        self._idx_cache = {}
        self._scratch_cache = {}
        self.zero_updates16 = None
        self.idx_pad = None
        self.q_scale = None
        self.q_zp = None

    # ---- tensors / blob -------------------------------------------------
    def _blob_add(self, data):
        while len(self.blob) % 4:
            self.blob += b"\x00"
        off = len(self.blob)
        self.blob += data
        return off, len(data)

    def new_tensor(self, C, level, dtype=DT_INT8):
        tid = len(self.tensors)
        desc = "t%d %s C%d %s" % (tid, "L0" if level == 0 else "L1", C,
                                  {DT_INT8: "i8", DT_HALF: "f16"}.get(dtype, str(dtype)))
        self.tensors.append(dict(cls=level, dtype=dtype, C=C, blob=None, desc=desc))
        return tid

    def new_const(self, dtype, data, desc="const"):
        off, ln = self._blob_add(bytes(data))
        tid = len(self.tensors)
        self.tensors.append(dict(cls=2, dtype=dtype, C=0, blob=None,
                                 blob_off=off, blob_len=ln, desc=desc))
        return tid

    def new_scratch(self, nbytes):
        tid = len(self.tensors)
        self.tensors.append(dict(cls=3, dtype=DT_INT8, C=0, blob=None,
                                 blob_len=nbytes, desc="scratch %dB" % nbytes))
        return tid

    def _get_idx(self, level):
        if level not in self._idx_cache:
            N = self.N0 if level == 0 else self.N1
            p = np.arange(N, dtype=np.int32)
            even = self.new_const(DT_INT32, (2 * p).astype("<i4").tobytes(), "idx_even_L%d" % level)
            odd = self.new_const(DT_INT32, (2 * p + 1).astype("<i4").tobytes(), "idx_odd_L%d" % level)
            self._idx_cache[level] = (even, odd)
        return self._idx_cache[level]

    def _get_scratch(self, level, Crow):
        key = (level, Crow)
        if key not in self._scratch_cache:
            N = self.N0 if level == 0 else self.N1
            self._scratch_cache[key] = self.new_scratch(2 * N * Crow)
        return self._scratch_cache[key]

    def _get_quant_consts(self):
        if self.q_scale is None:
            self.q_scale = self.new_const(DT_HALF, struct.pack("<H", 0x3C00), "q_scale_1.0")
            self.q_zp = self.new_const(DT_INT8, b"\x00", "q_zp_0")
        return self.q_scale, self.q_zp

    # ---- ops ------------------------------------------------------------
    def add_conv(self, name, in_t, out_t, ic, oc, kh, kw, stride, pad, shift,
                 w, bias, out_dtype=DT_INT8):
        w = np.ascontiguousarray(w, dtype=np.int8).reshape(-1)
        bias = np.ascontiguousarray(bias, dtype="<i4").reshape(-1)
        assert w.size == oc * kh * kw * ic, (name, w.size, oc, kh, kw, ic)
        assert bias.size == oc, (name, bias.size, oc)
        assert self.tensors[in_t]["C"] == ic, (name, "in C", self.tensors[in_t]["C"], ic)
        assert self.tensors[out_t]["C"] == oc, (name, "out C", self.tensors[out_t]["C"], oc)
        woff, wlen = self._blob_add(w.tobytes())
        boff, blen = self._blob_add(bias.tobytes())
        ci = len(self.convs)
        self.convs.append(dict(name=name, ic=ic, oc=oc, kh=kh, kw=kw, stride=stride, pad=pad,
                               shift=shift, out_dtype=out_dtype, w_off=woff, w_len=wlen,
                               b_off=boff, b_len=blen, in_t=in_t, out_t=out_t))
        self.ops.append((OP_CONV, ci, 0, out_t, 0, 0, 0, 0, 0, 0, 0, 0))
        return out_t

    def add_act(self, tid, unary=4):
        self.ops.append((OP_ACT, tid, 0, tid, unary, 0, 0, 0, 0, 0, 0, 0))

    def add_quant(self, in_t, out_t, axis=3, group=1, precision=0):
        s, z = self._get_quant_consts()
        self.ops.append((OP_QUANT, in_t, 0, out_t, s, z, axis, group, precision, 0, 0, 0))

    def add_scatter(self, in_t, upd_t, idx_t, out_t, crow):
        self.ops.append((OP_SCATTER, in_t, upd_t, out_t, idx_t, crow, 0, 0, 0, 0, 0, 0))

    def add_gather(self, data_t, idx_t, out_t, crow, axis=0):
        self.ops.append((OP_GATHER, data_t, 0, out_t, idx_t, crow, axis, 0, 0, 0, 0, 0))

    # ---- graph helpers --------------------------------------------------
    def concat_flat(self, a, b, label, level):
        C = self.tensors[a]["C"]
        assert self.tensors[b]["C"] == C
        N = self.N0 if level == 0 else self.N1
        idx_even, idx_odd = self._get_idx(level)
        scratch = self._get_scratch(level, C)
        tmp = self.new_tensor(2 * C, level, DT_INT8)
        out = self.new_tensor(2 * C, level, DT_INT8)
        self.add_scatter(scratch, a, idx_even, tmp, C)
        self.add_scatter(tmp, b, idx_odd, out, C)
        return out

    def add_shift(self, a, ea, b, eb, eo, label, level):
        C = self.tensors[a]["C"]
        assert self.tensors[b]["C"] == C, (label, self.tensors[a]["C"], self.tensors[b]["C"])
        cat = self.concat_flat(a, b, label, level)
        oc, ic = C, 2 * C
        w = np.zeros((oc, 1, 1, ic), dtype=np.int8)
        for o in range(oc):
            w[o, 0, 0, o] = 1 << ea
            w[o, 0, 0, C + o] = 1 << eb
        bias = np.zeros(oc, dtype="<i4")
        out = self.new_tensor(C, level, DT_INT8)
        self.add_conv("add_" + label, cat, out, ic, oc, 1, 1, 1, 0, eo, w, bias, DT_INT8)
        return out

    def relu_block(self, in_t, label, level):
        C = self.tensors[in_t]["C"]
        h = self.new_tensor(C, level, DT_HALF)
        ident = np.zeros((C, 1, 1, C), dtype=np.int8)
        for o in range(C):
            ident[o, 0, 0, o] = 1
        self.add_conv("cast_" + label, in_t, h, C, C, 1, 1, 1, 0, 0, ident,
                      np.zeros(C, dtype="<i4"), DT_HALF)
        self.add_act(h, unary=4)
        r = self.new_tensor(C, level, DT_HALF)
        # activation is in-place capable? use separate in/out tensor to be safe
        # rewrite last op out -> r
        kind, a, b, out, p0, p1, p2, p3, p4, p5, p6, p7 = self.ops[-1]
        self.ops[-1] = (OP_ACT, a, b, r, p0, p1, p2, p3, p4, p5, p6, p7)
        q = self.new_tensor(C, level, DT_INT8)
        self.add_quant(r, q)
        return q

    def add_zerofill(self, in_t, label):
        C = self.tensors[in_t]["C"]
        assert self.Kpad1 > 0
        pad_pix = []
        for h in range(self.Hp1):
            for w in range(self.Wp1):
                if h >= self.H1 or w >= self.W1:
                    pad_pix.append(h * self.Wp1 + w)
        assert len(pad_pix) == self.Kpad1
        idx = self.new_const(DT_INT32, np.asarray(pad_pix, dtype="<i4").tobytes(),
                             "idx_pad_" + label)
        zeros = self.new_const(DT_INT8, bytes(self.Kpad1 * C), "zeros_pad_" + label)
        out = self.new_tensor(C, 1, DT_INT8)
        self.add_scatter(in_t, zeros, idx, out, C)
        return out

    def add_d2s_gather(self, up_t, label):
        C = self.tensors[up_t]["C"]
        assert C % 4 == 0
        Crow = C // 4
        idx = np.zeros(self.N0, dtype="<i4")
        for h in range(self.Hp0):
            for w in range(self.Wp0):
                q = h * self.Wp0 + w
                if h < self.H and w < self.W:
                    idx[q] = ((h // 2) * self.Wp1 + (w // 2)) * 4 + ((h % 2) * 2 + (w % 2))
                else:
                    idx[q] = 0
        it = self.new_const(DT_INT32, idx.tobytes(), "idx_d2s_" + label)
        out = self.new_tensor(Crow, 0, DT_INT8)
        self.add_gather(up_t, it, out, Crow, axis=0)
        return out


def compile_lite(weights_path, H, W):
    Wt = xnnlc.read_litew1(weights_path)
    expected = ["l1_c3", "l1_e", "l1_f", "l1_d_lo", "l1_d_hi", "l2_c3", "l2_e",
                "l2_f_lo", "l2_f_hi", "l3_c3", "l3_e", "l3_f_lo", "l3_f_hi",
                "l3_up_lo", "l3_up_hi"]
    missing = [n for n in expected if n not in Wt]
    if missing:
        raise SystemExit("weights missing convs: %s" % missing)
    p = FProgram(H, W)

    def conv(name, in_t, out_t):
        c = Wt[name]
        p.add_conv(name, in_t, out_t, c["ic"], c["oc"], c["kh"], c["kw"],
                   c["stride"], c["pad"], c["shift"], c["w"], c["bias"], DT_INT8)
        return out_t

    x0 = p.new_tensor(16, 0, DT_INT8)
    p.input_id = x0

    def ct(C, level):
        return p.new_tensor(C, level, DT_INT8)

    h1 = conv("l1_c3", x0, ct(16, 0))
    m1 = conv("l1_e", h1, ct(32, 0))
    m1 = p.relu_block(m1, "m1", 0)
    f1 = conv("l1_f", m1, ct(16, 0))
    r = p.add_shift(f1, 1, x0, 0, 1, "r", 0)

    d0_lo = conv("l1_d_lo", r, ct(16, 1))
    d0_hi = conv("l1_d_hi", r, ct(16, 1))
    d0_lo_in = p.add_zerofill(d0_lo, "d0_lo") if p.Kpad1 > 0 else d0_lo
    h2 = conv("l2_c3", d0_lo_in, ct(16, 1))
    c2 = p.concat_flat(h2, d0_hi, "c2", 1)
    m2 = conv("l2_e", c2, ct(64, 1))
    m2 = p.relu_block(m2, "m2", 1)
    f2_lo = conv("l2_f_lo", m2, ct(16, 1))
    f2_hi = conv("l2_f_hi", m2, ct(16, 1))
    e0_lo = p.add_shift(f2_lo, 1, d0_lo, 0, 1, "e0_lo", 1)
    e0_hi = p.add_shift(f2_hi, 1, d0_hi, 0, 1, "e0_hi", 1)

    e0_lo_in = p.add_zerofill(e0_lo, "e0_lo") if p.Kpad1 > 0 else e0_lo
    h3 = conv("l3_c3", e0_lo_in, ct(16, 1))
    c3 = p.concat_flat(h3, e0_hi, "c3", 1)
    m3 = conv("l3_e", c3, ct(64, 1))
    m3 = p.relu_block(m3, "m3", 1)
    f3_lo = conv("l3_f_lo", m3, ct(16, 1))
    f3_hi = conv("l3_f_hi", m3, ct(16, 1))
    z3_lo = p.add_shift(f3_lo, 1, e0_lo, 1, 1, "z3_lo", 1)
    z3_hi = p.add_shift(f3_hi, 0, e0_hi, 1, 0, "z3_hi", 1)
    up_lo = conv("l3_up_lo", z3_lo, ct(64, 1))
    up_hi = conv("l3_up_hi", z3_hi, ct(64, 1))
    up_sum = p.add_shift(up_lo, 1, up_hi, 1, 1, "up_sum", 1)
    d2s = p.add_d2s_gather(up_sum, "out")
    out = p.add_shift(d2s, 1, r, 1, 1, "out", 0)
    p.output_id = out
    validate(p)
    return p


def validate(p):
    assert p.input_id is not None and p.output_id is not None
    # tensor sizes / op references
    for i, t in enumerate(p.tensors):
        assert t["cls"] in (0, 1, 2, 3), (i, t)
        if t["cls"] in (0, 1):
            assert t["C"] > 0 and t["dtype"] in (DT_INT8, DT_HALF)
    for ci, c in enumerate(p.convs):
        assert c["w_len"] == c["oc"] * c["kh"] * c["kw"] * c["ic"]
        assert c["b_len"] == c["oc"] * 4
    for op in p.ops:
        kind = op[0]
        assert kind in OP_NAMES
        for t in (op[1], op[2], op[3]):
            if t:
                assert 0 <= t < len(p.tensors), (op, t)
        if kind == OP_CONV:
            assert op[1] < len(p.convs)
        elif kind == OP_SCATTER:
            a, b, out, idx, crow = op[1], op[2], op[3], op[4], op[5]
            assert p.tensors[idx]["blob_len"] % 4 == 0
            assert p.tensors[a]["dtype"] == DT_INT8
            assert p.tensors[b]["dtype"] == DT_INT8
            assert p.tensors[out]["dtype"] == DT_INT8
        elif kind == OP_GATHER:
            a, out, idx, crow = op[1], op[3], op[4], op[5]
            assert p.tensors[a]["dtype"] == DT_INT8 and p.tensors[out]["dtype"] == DT_INT8
            assert p.tensors[idx]["blob_len"] % 4 == 0
        elif kind == OP_ACT:
            assert p.tensors[op[1]]["dtype"] == DT_HALF and p.tensors[op[3]]["dtype"] == DT_HALF
        elif kind == OP_QUANT:
            assert p.tensors[op[1]]["dtype"] == DT_HALF and p.tensors[op[3]]["dtype"] == DT_INT8


def write_plan(p, out_path):
    validate(p)
    H, W = p.H, p.W
    out = bytearray()
    out += MAGIC
    out += struct.pack("<11I", 1, H, W, p.Hp1, p.Wp1, len(p.tensors), len(p.convs),
                       len(p.ops), p.input_id, p.output_id, len(p.blob))
    for i, t in enumerate(p.tensors):
        if t["cls"] in (2, 3):
            out += struct.pack("<6I", i, t["cls"], t["dtype"], t["C"],
                               t.get("blob_off", 0), t["blob_len"])
        else:
            out += struct.pack("<6I", i, t["cls"], t["dtype"], t["C"], 0, 0)
    for c in p.convs:
        out += struct.pack("<14I", c["ic"], c["oc"], c["kh"], c["kw"], c["stride"], c["pad"],
                           c["shift"], c["out_dtype"], c["w_off"], c["w_len"], c["b_off"],
                           c["b_len"], c["in_t"], c["out_t"])
        nb = c["name"].encode()
        out += struct.pack("<I", len(nb)) + nb
        while len(out) % 4:
            out += b"\x00"
    for op in p.ops:
        out += struct.pack("<12I", *op)
    out += p.blob
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_bytes(out)
    return len(out)


def emit_json(p, path):
    d = dict(name=p.name, H=p.H, W=p.W, Hp1=p.Hp1, Wp1=p.Wp1, Hp0=p.Hp0, Wp0=p.Wp0,
             Kpad1=p.Kpad1, input_id=p.input_id, output_id=p.output_id,
             tensors=[dict(id=i, **{k: v for k, v in t.items() if k != "blob"})
                      for i, t in enumerate(p.tensors)],
             convs=p.convs,
             ops=[dict(kind=OP_NAMES[o[0]], a=o[1], b=o[2], out=o[3],
                       p=[o[4], o[5], o[6], o[7], o[8], o[9], o[10], o[11]]) for o in p.ops])
    Path(path).write_text(json.dumps(d, indent=1))


def main():
    ap = argparse.ArgumentParser(description="xnnlc_fg: full-graph NPU compiler (XRing O3 xnnl)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("compile", help="compile lite model for shape HxW")
    c.add_argument("--weights", required=True, help="LITEW1 weights file")
    c.add_argument("--h", type=int, required=True)
    c.add_argument("--w", type=int, required=True)
    c.add_argument("-o", "--output", required=True, help="output .xfg plan")
    c.add_argument("--emit-json", help="also write plan summary JSON")
    args = ap.parse_args()
    p = compile_lite(args.weights, args.h, args.w)
    n = write_plan(p, args.output)
    print("xnnlc_fg: H=%d W=%d -> level0 %dx%d, level1 %dx%d, Kpad1=%d; %d tensors, "
          "%d convs, %d ops, %d B plan, blob %d B" % (
              p.H, p.W, p.Hp0, p.Wp0, p.Hp1, p.Wp1, p.Kpad1,
              len(p.tensors), len(p.convs), len(p.ops), n, len(p.blob)))
    from collections import Counter
    cnt = Counter(OP_NAMES[o[0]] for o in p.ops)
    print("  ops:", ", ".join("%s=%d" % kv for kv in sorted(cnt.items())))
    if args.emit_json:
        emit_json(p, args.emit_json)


if __name__ == "__main__":
    main()
