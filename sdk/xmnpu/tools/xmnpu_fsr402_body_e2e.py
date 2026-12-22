#!/usr/bin/env python3
"""FSR4 4.0.2 exact "body" passes on stock xmnpu primitives (kc-elem, task-13).

Offline (no device / no root required).  Builds one xmnpu_graph_compiler IR per
body pass {1,2,4,5,7,8,10,12} out of stock primitive nodes only:

    conv (dtype f16)       -- exact integer convolution via digit/bit-plane split
    dense_f16_f32          -- integer conv / digit output -> f32
    dense_s8_f32           -- int8 tensor -> f32
    dense_i8_f16           -- int8 digit -> f16 (no f32->f16 dense kernel exists)
    elem_affine_f32        -- t1=round(a*ka); t2=round(b*kb); y=clamp(round(t1+t2)+bias)
    elem_mul_f32           -- y=clamp(round(a*b)+bias)
    stock_quant_f32_i8     -- rint(x * 1/scale) + zp, clip [-128,127] (scale=1)
    gather (i8)            -- channel slice for grouped partial conv / concat split

Design (full derivation in notes/xmnpu-fsr402-body-e2e.md):

* Every int8 conv is evaluated exactly with f16 conv kernels:
    - x (int8) is split in base 16: x = d0 + 16*h, d0,h in [-8,8], using
      h = rint(x/16) via stock_quant scale=16 (1/16 exact) and
      d0 = x - 16*h via elem_affine(ka=1, kb=-16), then re-quantized to i8
      (scale=1) and widened to f16 with dense_i8_f16.
    - weights are split according to T = KH*KW*Cin, keeping
      T * Bx * Bw <= 2048 (all integers <= 2048 are exact in f16):
        T <= 32 : balanced base 16, 2 digits (Bw=8)
        T <= 64 : balanced base 8, 3 digits (Bw=4)
        else    : 8 bit-planes incl. sign (Bw=1, T <= 144)
    - each digit pair (xd, wd) is one f16 conv -> dense_f16_f32; partial
      results are combined in f32 with elem_affine(ka=1, kb=place); every
      partial sum is an exact integer with |.| <= 2048*... < 2^24.
* All f32 epilogue steps reproduce the fsr4_ref (HLSL) rounding order
  operation by operation:
    v = round(round(acc*ws)*isc + b), residual adds, grouped quant split,
    out quant multiply; i8 output is stock_quant scale=1.0 around an
    elem/clamp, so rint/clip semantics are exactly rint_s8()/rint_u7().

Usage:
  tools/mlvenv/bin/python tools/xmnpu_fsr402_body_e2e.py --selftest [--pass N]
  tools/mlvenv/bin/python tools/xmnpu_fsr402_body_e2e.py --emit-dir DIR [--pass N]
  tools/mlvenv/bin/python tools/test_xmnpu_fsr402_body.py --selftest
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time

import numpy as np

WS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOOLS = os.path.join(WS, "tools")
FSR4_DIR = os.path.join(TOOLS, "fsr4")
if TOOLS not in sys.path:
    sys.path.insert(0, TOOLS)
if FSR4_DIR not in sys.path:
    sys.path.insert(0, FSR4_DIR)

import xmnpu_graph_compiler as GC  # noqa: E402
import fsr4_ref as R  # noqa: E402

MODEL_PATH = os.path.join(FSR4_DIR, "model.json")
DEFAULT_NPZ = os.path.join(FSR4_DIR, "tests", "fsr4_ref_64x40_seed0.npz")
BODY_PASSES = (1, 2, 4, 5, 7, 8, 10, 12)
BASE = FSR4_DIR

# device verification defaults (task-18)
ADB = os.environ.get("ADB", "adb")
SERIAL = os.environ.get("SERIAL", "192.168.233.158:5555")
RUNNER = os.path.join(WS, "tools/npu/out/xmnpu_kgraph_run")
DEV_DIR = "/data/local/tmp/fsr4_npu/xmnpu/fsr402_body"
DEV_LOCK = "/data/local/tmp/fsr4_npu/.devlock"
ART_DIR = os.path.join(WS, "artifacts/xmnpu/fsr402_body_e2e")
TMP_DEV = "/tmp/xmnpu_fsr402_body_e2e"
SHAPES = {
    "64x40": DEFAULT_NPZ,
    "320x240": os.path.join(FSR4_DIR, "tests", "fsr4_ref_320x240_seed7.npz"),
}
ELFS = [
    ("xmnpu_kgraph_run", RUNNER),
    ("convSplitHW.elf", os.path.join(WS, "artifacts/xmnpu/conv_raw/conv_16x16_c16_oc16_3x3_f16.elf")),
    ("elf30_gatherFloat.elf", os.path.join(WS, "artifacts/mac-analysis/kernels/elf30_gatherFloat.elf")),
    ("dense_cvt.elf", os.path.join(WS, "artifacts/xmnpu/kernels/dense_cvt.elf")),
    ("quant.elf", os.path.join(WS, "artifacts/xmnpu/quantraw/quant.elf")),
]

# f16 exact integer limit: 2^11 = 2048 (11-bit significand, all integers <= 2048 exact)
F16_EXACT_MAX = 2048
# f32 exact integer limit for partial-sum accumulation
F32_EXACT_MAX = 1 << 24
X_PLACES = (1, 16)  # base-16 two digits, [-8, 8]


# ---------------------------------------------------------------------------
# Decomposition helpers (pure numpy, no graph)
# ---------------------------------------------------------------------------
def _bal16_digits(w):
    """Balanced base-16, 2 digits: w = e0 + 16*e1, e0,e1 in [-8,8] (all int8)."""
    w = np.asarray(w, dtype=np.int64)
    e1 = np.rint(w / 16.0).astype(np.int64)
    e0 = w - 16 * e1
    return [e0, e1], [1, 16]


def _bal8_digits(w):
    """Balanced base-8, 3 digits: w = e0 + 8*e1 + 64*e2, digits in [-4,4],[-4,4],[-2,2]."""
    w = np.asarray(w, dtype=np.int64)
    q1 = np.rint(w / 8.0).astype(np.int64)
    e0 = w - 8 * q1
    e2 = np.rint(q1 / 8.0).astype(np.int64)
    e1 = q1 - 8 * e2
    return [e0, e1, e2], [1, 8, 64]


def _bitplane_digits(w):
    """8 bit-planes incl. sign: w = sum_{b=0..6} ((w>>b)&1)*2^b - (w<0)*128."""
    w = np.asarray(w, dtype=np.int64)
    digs = [((w >> b) & 1) for b in range(7)]
    digs.append(-(w < 0).astype(np.int64))
    return digs, [1 << b for b in range(7)] + [128]


def weight_decomp(w, terms):
    """Choose weight digit decomposition for T = KH*KW*Cin terms.

    Returns (digits: list[int arrays], places: list[int]).
    Guarantees T * Bx * Bw <= 2048 with Bx = 8 (x base-16 digits).
    """
    T = int(terms)
    if T <= 0:
        raise ValueError("weight_decomp: terms must be > 0")
    if T <= 32:
        digs, places = _bal16_digits(w)
        bw = 8
    elif T <= 64:
        digs, places = _bal8_digits(w)
        bw = 4
    elif T <= 144:
        digs, places = _bitplane_digits(w)
        bw = 1
    else:
        raise ValueError("weight_decomp: terms=%d too large (max 144 for the 3 schemes)" % T)
    bound = T * 8 * bw
    if bound > F16_EXACT_MAX:
        raise AssertionError("weight_decomp: T=%d bound=%d exceeds f16 exact max" % (T, bound))
    return digs, places


def recon_digits(digs, places):
    acc = None
    for e, p in zip(digs, places):
        t = np.asarray(e, dtype=np.int64) * int(p)
        acc = t if acc is None else acc + t
    return acc


def weight_decomp_bound(terms):
    T = int(terms)
    if T <= 32:
        return T * 8 * 8
    if T <= 64:
        return T * 8 * 4
    if T <= 144:
        return T * 8 * 1
    raise ValueError("terms too large: %d" % T)


def f32(x):
    return np.float32(x)


def tile_vec(vec, h, w):
    """Tile channel vector (C,) over HWC flat row-major (channel = idx % C)."""
    v = np.asarray(vec, dtype=np.float32)
    if v.ndim != 1:
        raise ValueError("tile_vec: expected 1-D channel vector")
    return np.tile(v, int(h) * int(w)).astype(np.float32)


# ---------------------------------------------------------------------------
# IR builder
# ---------------------------------------------------------------------------
def validate_unique_ir_names(ir, allow_multi_out=(), what="IR"):
    """Static uniqueness check for IR names; raises ValueError on duplicates.

    Node output buffers written by several nodes are allowed only when every
    producer op is in allow_multi_out (e.g. copy2d combining disjoint slices,
    gather writing disjoint row bands of one buffer).
    """
    allow = set(allow_multi_out or ())
    seen_in = set()
    for it in ir.get("inputs", []):
        nm = it.get("name")
        if nm in seen_in:
            raise ValueError("%s: duplicate input name %r" % (what, nm))
        seen_in.add(nm)
    producers = {}
    for i, nd in enumerate(ir.get("nodes", [])):
        out = nd.get("out")
        if out is None:
            continue
        op = nd.get("op")
        if out in seen_in:
            raise ValueError("%s: node %d (%s) writes input name %r" % (what, i, op, out))
        if out in producers:
            pi, pop = producers[out]
            if op not in allow or pop not in allow:
                raise ValueError(
                    "%s: duplicate output name %r produced by node %d (%s) "
                    "and node %d (%s)" % (what, out, pi, pop, i, op))
        else:
            producers[out] = (i, op)
    return True


class GraphBuilder:
    def __init__(self, tag, used_names=None, unique_suffix=None):
        self.tag = str(tag)
        self.inputs = []
        self.nodes = []
        self.outputs = []
        self.counter = 0
        self._names = set()
        # Optional cross-builder registry: chunked builders share one set so
        # tag/counter string collisions (e.g. p01c5+105 vs p01c510+5) are
        # detected and disambiguated deterministically.
        self._used = used_names if used_names is not None else set()
        self._unique_suffix = unique_suffix
        self._generated = set()

    def _register(self, nm):
        self._names.add(nm)
        self._used.add(nm)

    def new_name(self, prefix):
        self.counter += 1
        base = "%s_%s%d" % (prefix, self.tag, self.counter)
        nm = base
        if nm in self._names or nm in self._used:
            if not self._unique_suffix:
                raise ValueError("duplicate IR name %r (no unique suffix)" % nm)
            nm = base + self._unique_suffix
            k = 1
            while nm in self._names or nm in self._used:
                k += 1
                nm = "%s_%s_%d" % (base, self._unique_suffix, k)
        self._register(nm)
        self._generated.add(nm)
        return nm

    def add_input_bytes(self, name, raw):
        if (name in self._names or name in self._used) and name not in self._generated:
            raise ValueError("duplicate IR input name %r" % name)
        self._register(name)
        self.inputs.append({"name": name, "bytes": len(raw), "init": "hex:" + bytes(raw).hex()})
        return name

    def const_f32(self, prefix, arr):
        a = np.asarray(arr, dtype="<f4")
        if a.ndim != 1:
            raise ValueError("const_f32 expects 1-D")
        nm = self.new_name(prefix)
        return self.add_input_bytes(nm, a.tobytes())

    def node(self, nd):
        nd = dict(nd)
        out = nd.get("out")
        if out is None:
            out = self.new_name("n")
            nd["out"] = out
        else:
            if (out in self._names or out in self._used) and out not in self._generated:
                raise ValueError("duplicate IR output name %r" % out)
            self._register(out)
        self.nodes.append(nd)
        return out

    # -- stock primitive helpers ------------------------------------------
    def dense(self, op, src, length):
        if op not in GC.DN.DENSE_CVT_OPS:
            raise ValueError("dense op not registered: %r" % op)
        return self.node({"op": op, "in": [src], "len": int(length)})

    def elem(self, a, b=None, length=512, ka=1.0, kb=0.0, bias=0.0, lo=float("-inf"),
             hi=float("inf"), mul=False):
        nd = {
            "op": "elem_mul_f32" if mul else "elem_affine_f32",
            "a": a,
            "out": self.new_name("m" if mul else "e"),
            "len": int(length),
            "bias": float(bias),
            "lo": float(lo),
            "hi": float(hi),
        }
        if b is not None:
            nd["b"] = b
        if not mul:
            nd["ka"] = float(ka)
            nd["kb"] = float(kb)
        return self.node(nd)

    def quant(self, src, length, scale, zp=0, W=16):
        n = int(length)
        if n % W != 0:
            raise ValueError("stock_quant: len=%d not divisible by W=%d" % (n, W))
        Rr = n // W
        return self.node({
            "op": "stock_quant_f32_i8",
            "in": [src],
            "out": self.new_name("q"),
            "len": n,
            "W": int(W),
            "R": int(Rr),
            "scale": float(scale),
            "zp": int(zp),
        })

    def gather_channels(self, src, dims, axis, idxs):
        idxs = [int(v) for v in idxs]
        idx = np.asarray(idxs, dtype="<i4").tobytes()
        return self.node({
            "op": "gather",
            "dtype": "i8",
            "in": [src],
            "out": self.new_name("g"),
            "dims": [int(v) for v in dims],
            "axis": int(axis),
            "K": len(idxs),
            "idx_hex": idx.hex(),
        })

    def conv(self, h, w, c, oc, kh, kw, pad, x_f16, w_int):
        wgt = np.asarray(w_int, dtype=np.int32)
        if wgt.shape != (oc, kh, kw, c):
            raise ValueError("conv weight shape %r != (%d,%d,%d,%d)" % (wgt.shape, oc, kh, kw, c))
        if not np.all((wgt >= -128) & (wgt <= 127)):
            raise ValueError("conv weight out of int8 range")
        wf16 = wgt.astype("<f2").tobytes()
        return self.node({
            "op": "conv",
            "dtype": "f16",
            "H": int(h), "W": int(w), "C": int(c), "OC": int(oc),
            "KH": int(kh), "KW": int(kw), "pad": int(pad),
            "in": [x_f16],
            "w_hex": wf16.hex(),
            "out": self.new_name("c"),
        })

    # -- composite building blocks ----------------------------------------
    def digitize(self, x_i8, h, w, c):
        """Split int8 tensor x into base-16 digits (f16) + f32 copy.

        Nodes: xf=dense_s8_f32; h_i8=quant(xf, scale=16); h_f32=dense_s8_f32;
        d0_f32=elem(xf, h_f32, ka=1, kb=-16); d0_i8=quant(d0_f32, scale=1);
        d0_f16=dense_i8_f16; h_f16=dense_i8_f16.  x = d0 + 16*h exactly.
        """
        n = int(h) * int(w) * int(c)
        xf = self.dense("dense_s8_f32", x_i8, n)
        h_i8 = self.quant(xf, n, 16.0)
        h_f32 = self.dense("dense_s8_f32", h_i8, n)
        d0_f32 = self.elem(xf, h_f32, n, ka=1.0, kb=-16.0)
        d0_i8 = self.quant(d0_f32, n, 1.0)
        d0_f16 = self.dense("dense_i8_f16", d0_i8, n)
        h_f16 = self.dense("dense_i8_f16", h_i8, n)
        return {"xf": xf, "h_i8": h_i8, "d0_i8": d0_i8,
                "digits_f16": [d0_f16, h_f16]}

    def conv_digitized(self, h, w, c, oc, kh, kw, pad, x_digits_f16, x_places, w_int):
        """Exact int32 conv of int8 weights with base-16 digitized f16 input.

        Returns f32 buffer holding the exact integer convolution result.
        """
        wgt = np.asarray(w_int, dtype=np.int32)
        if wgt.shape != (oc, kh, kw, c):
            raise ValueError("conv_digitized weight shape %r != (%d,%d,%d,%d)" % (
                wgt.shape, oc, kh, kw, c))
        wdigs, wplaces = weight_decomp(wgt, kh * kw * c)
        # verify reconstruction of the integer weights from digits (like kernel)
        wrec = recon_digits(wdigs, wplaces)
        if not np.array_equal(wrec, wgt.astype(np.int64)):
            raise AssertionError("weight digit decomposition does not reconstruct")
        n = int(h) * int(w) * int(oc)
        # bound on |acc| and on partial-sum accumulation
        conv_bound = int(kh) * int(kw) * int(c) * 8 * max(8, max(int(np.abs(d).max()) if d.size else 0 for d in wdigs))
        partial_total = conv_bound * len(x_digits_f16) * len(wdigs)
        if partial_total > F32_EXACT_MAX:
            raise AssertionError("partial sum bound %d exceeds f32 exact range" % partial_total)
        acc = None
        for i, xd in enumerate(x_digits_f16):
            for j, wd in enumerate(wdigs):
                cname = self.conv(h, w, c, oc, kh, kw, pad, xd, wd)
                cf = self.dense("dense_f16_f32", cname, n)
                place = int(x_places[i]) * int(wplaces[j])
                if acc is None:
                    acc = cf if place == 1 else self.elem(cf, None, n, ka=float(place))
                else:
                    acc = self.elem(acc, cf, n, ka=1.0, kb=float(place))
        return acc

    def ir(self):
        if not self.outputs:
            raise ValueError("graph has no outputs")
        return {"inputs": self.inputs, "nodes": self.nodes, "outputs": list(self.outputs)}


# ---------------------------------------------------------------------------
# Common epilogue helpers (mirror fsr4_ref rounding order)
# ---------------------------------------------------------------------------
def _bias_buf(g, layer, h, w, oc, prefix):
    b = R.load_bias(layer, BASE)
    if b is None:
        b = np.zeros(oc, dtype=np.float32)
    b = np.asarray(b, dtype=np.float32)
    if b.shape != (oc,):
        raise ValueError("bias shape %r != (%d,)" % (b.shape, oc))
    return g.const_f32(prefix, tile_vec(b, h, w))


def _layer_affine(g, acc, layer, h, w, oc, prefix):
    """v = (acc*ws)*isc + b  with f32 rounding after each op.

    ref: v = (acc * ws) * isc + b -> round(round(acc*ws)*isc + b)
    elem_affine(a=acc, ka=ws) -> t1=round(acc*ws)
    elem_affine(a=t1, b=b, ka=isc, kb=1.0) -> round(round(t1*isc)+b)
    """
    n = int(h) * int(w) * int(oc)
    ws = np.float32(layer["weights"]["scale"])
    isc = np.float32(layer["in_scale"])
    t1 = g.elem(acc, None, n, ka=float(ws))
    bbuf = _bias_buf(g, layer, h, w, oc, prefix + "_b")
    return g.elem(t1, bbuf, n, ka=float(isc), kb=1.0)


def _requant(g, v, layer, h, w, oc, relu):
    """out = rint_s8/rint_u7(v * inv) where inv = f32(1.0 / out_scale) in f64.

    relu: clamp(v*inv, 0, 127) then quant(scale=1.0) == rint_u7 (clip after
    rint is identical since rint is monotone and 0/127 are integral).
    """
    n = int(h) * int(w) * int(oc)
    inv = np.float32(1.0 / float(layer["out_scale"]))
    if relu:
        wq = g.elem(v, None, n, ka=float(inv), lo=0.0, hi=127.0)
    else:
        wq = g.elem(v, None, n, ka=float(inv))
    return g.quant(wq, n, 1.0)


def _residual_add(g, v, layer, x_f32, h, w, oc):
    """v += x * sc per channel range, f32 order: round(v + round(x*sc)).

    Uses elem_affine(v, x_f32, ka=1, kb=sc) when a single scalar covers all
    channels; otherwise elem_mul(x_f32, scvec) then elem_affine(v, r, 1, 1).
    """
    n = int(h) * int(w) * int(oc)
    res = layer.get("residual")
    if not res:
        return v
    ranges = res.get("channel_ranges", [])
    if not ranges:
        return v
    scvec = np.zeros(oc, dtype=np.float32)
    covered = 0
    for r in ranges:
        c0, c1 = int(r["channels"][0]), int(r["channels"][1])
        if c0 < 0 or c1 > oc or c1 <= c0:
            raise ValueError("bad residual range %r for C=%d" % (r["channels"], oc))
        scvec[c0:c1] = np.float32(r["scale"])
        covered = max(covered, c1)
    if np.all(scvec == scvec[0]):
        return g.elem(v, x_f32, n, ka=1.0, kb=float(scvec[0]))
    sc_buf = g.const_f32("sc", tile_vec(scvec, h, w))
    r = g.elem(x_f32, sc_buf, n, mul=True)
    return g.elem(v, r, n, ka=1.0, kb=1.0)


# ---------------------------------------------------------------------------
# Body pass builders
# ---------------------------------------------------------------------------
def build_cnb_ir(model, pass_idx, x):
    """Build IR for a convnext_block (passes 1, 2, 12).  x: int8 (H,W,C)."""
    x = np.ascontiguousarray(x, dtype=np.int8)
    if x.ndim != 3:
        raise ValueError("x must be HWC")
    h, w, c = x.shape
    p = model["passes"][pass_idx]
    if p["op"] != "convnext_block":
        raise ValueError("pass %d op=%r not convnext_block" % (pass_idx, p["op"]))
    l0, l1, l2 = p["layers"]
    g = GraphBuilder("p%02d" % pass_idx)
    g.add_input_bytes("x", x.tobytes())
    n_in = h * w * c
    dx = g.digitize("x", h, w, c)

    # ---- L0: 3x3 conv, C -> OC0, no activation --------------------------
    w0 = R.load_conv_weight(l0["weights"], BASE)
    oc0, kh0, kw0, cin0 = w0.shape
    if (kh0, kw0, cin0) != (3, 3, c):
        raise ValueError("L0 weight shape %r vs x C=%d" % (w0.shape, c))
    pad0 = int(l0["padding"][0])
    if int(l0["stride"][0]) != 1:
        raise ValueError("L0 stride != 1")
    acc0 = g.conv_digitized(h, w, c, oc0, kh0, kw0, pad0, dx["digits_f16"], X_PLACES, w0)
    v0 = _layer_affine(g, acc0, l0, h, w, oc0, "l0")
    q1 = _requant(g, v0, l0, h, w, oc0, relu=False)

    # ---- L1: 1x1 conv, OC0 -> OC1, ReLU ---------------------------------
    d1 = g.digitize(q1, h, w, oc0)
    w1 = R.load_conv_weight(l1["weights"], BASE)
    oc1, kh1, kw1, cin1 = w1.shape
    if (kh1, kw1, cin1) != (1, 1, oc0):
        raise ValueError("L1 weight shape %r vs C=%d" % (w1.shape, oc0))
    if int(l1["stride"][0]) != 1:
        raise ValueError("L1 stride != 1")
    acc1 = g.conv_digitized(h, w, oc0, oc1, kh1, kw1, 0, d1["digits_f16"], X_PLACES, w1)
    v1 = _layer_affine(g, acc1, l1, h, w, oc1, "l1")
    q2 = _requant(g, v1, l1, h, w, oc1, relu=True)

    # ---- L2: 1x1 conv, OC1 -> OC2, residual with original input x --------
    d2 = g.digitize(q2, h, w, oc1)
    w2 = R.load_conv_weight(l2["weights"], BASE)
    oc2, kh2, kw2, cin2 = w2.shape
    if (kh2, kw2, cin2) != (1, 1, oc1):
        raise ValueError("L2 weight shape %r vs C=%d" % (w2.shape, oc1))
    if int(l2["stride"][0]) != 1:
        raise ValueError("L2 stride != 1")
    acc2 = g.conv_digitized(h, w, oc1, oc2, kh2, kw2, 0, d2["digits_f16"], X_PLACES, w2)
    v2 = _layer_affine(g, acc2, l2, h, w, oc2, "l2")
    vr = _residual_add(g, v2, l2, dx["xf"], h, w, oc2)
    q3 = _requant(g, vr, l2, h, w, oc2, relu=False)

    g.outputs = [q3]
    return g.ir(), (h, w, oc2)


def build_fnb_ir(model, pass_idx, x):
    """Build IR for a fasternet_block (passes 4, 5, 7, 8, 10).  x: int8 (H,W,C)."""
    x = np.ascontiguousarray(x, dtype=np.int8)
    if x.ndim != 3:
        raise ValueError("x must be HWC")
    h, w, c = x.shape
    p = model["passes"][pass_idx]
    if p["op"] != "fasternet_block":
        raise ValueError("pass %d op=%r not fasternet_block" % (pass_idx, p["op"]))
    l0, l1, l2 = p["layers"]
    scal = p["scalars"]
    g = GraphBuilder("p%02d" % pass_idx)
    g.add_input_bytes("x", x.tobytes())
    n_in = h * w * c
    dx = g.digitize("x", h, w, c)

    # ---- L0: grouped partial 3x3 conv (first half channels) --------------
    w0 = R.load_conv_weight(l0["weights"], BASE)
    b0 = R.load_bias(l0, BASE)
    if b0 is None:
        b0 = np.zeros(int(l0["out_channels"]), dtype=np.float32)
    b0 = np.asarray(b0, dtype=np.float32)
    ng = int(l0["groups"])
    out_ch = int(l0["out_channels"])
    out_per = out_ch // ng
    gins = l0["group_input_channels"]
    kh0, kw0 = w0.shape[1], w0.shape[2]
    cin_g = w0.shape[3]
    pad0 = int(l0["padding"][0])
    if int(l0["stride"][0]) != 1:
        raise ValueError("L0 stride != 1")
    if out_per * ng != out_ch:
        raise ValueError("L0 out_channels %d not divisible by groups %d" % (out_ch, ng))
    if w0.shape[0] != out_ch:
        raise ValueError("L0 weight shape %r vs out_channels %d" % (w0.shape, out_ch))
    q0 = np.float32(scal["quantScale0"])
    s0 = np.float32(q0 * np.float32(l0["weights"]["scale"]))
    inv0 = np.float32(1.0 / float(l0["out_scale"]))
    w0r = w0.reshape(ng, out_per, kh0, kw0, cin_g)
    half = out_ch
    qps = []
    for gg in range(ng):
        c0, c1 = int(gins[gg][0]), int(gins[gg][1])
        if c1 - c0 != cin_g:
            raise ValueError("group %d channels %d..%d vs cin_group %d" % (gg, c0, c1, cin_g))
        if c0 == 0 and c1 == c:
            xs = "x"
            gxf = None
        else:
            xs = g.gather_channels("x", [h, w, c], 2, list(range(c0, c1)))
            gxf = xs
        dg = g.digitize(xs, h, w, cin_g)
        acc = g.conv_digitized(h, w, cin_g, out_per, kh0, kw0, pad0,
                               dg["digits_f16"], X_PLACES, w0r[gg])
        n_g = h * w * out_per
        bbuf = g.const_f32("b0g%d" % gg, tile_vec(b0[gg * out_per:(gg + 1) * out_per], h, w))
        v = g.elem(acc, bbuf, n_g, ka=float(s0), kb=1.0)
        wq = g.elem(v, None, n_g, ka=float(inv0))
        qp = g.quant(wq, n_g, 1.0)
        qps.append(qp)

    # ---- L1: 1x1 expand, input = [qp (half channels) | x[:,:,copy]] ------
    nf = int(l1["in_channels"])
    if half != nf // 2:
        raise ValueError("FNB layout: half=%d vs nf//2=%d" % (half, nf // 2))
    w1 = R.load_conv_weight(l1["weights"], BASE)
    oc1, kh1, kw1, cin1 = w1.shape
    if (kh1, kw1) != (1, 1) or cin1 != nf:
        raise ValueError("L1 weight shape %r vs nf=%d" % (w1.shape, nf))
    if int(l1["stride"][0]) != 1:
        raise ValueError("L1 stride != 1")
    cc0, cc1 = [int(v) for v in l0["copy_input_channels"]]
    ccopy = cc1 - cc0
    if ccopy <= 0 or cc1 > c:
        raise ValueError("bad copy_input_channels %r" % (l0["copy_input_channels"],))
    if half + ccopy != nf:
        raise ValueError("FNB L1 input: half=%d + copy=%d != nf=%d" % (half, ccopy, nf))
    # (i8 buffer name, channel count, weight slice along input channels)
    parts = []
    for gg in range(ng):
        cslice = slice(gg * out_per, (gg + 1) * out_per)
        parts.append((qps[gg], out_per, w1[:, :, :, cslice]))
    if cc0 == 0 and cc1 == c:
        xcopy = "x"
    else:
        xcopy = g.gather_channels("x", [h, w, c], 2, list(range(cc0, cc1)))
    parts.append((xcopy, ccopy, w1[:, :, :, half:half + ccopy]))
    n1 = h * w * oc1
    # Stock f16 conv (convSplitHW) miscomputes outputs when OC > 64 for many
    # widths; the trigger is not simply W%16==8 (device probes 480x360: W=60,
    # H=23, C=16, OC=128 1x1 corrupt; W=40/60 OC=80..128 corrupt; OC<=64
    # always passed for C=16/32/64, 1x1/3x3, various H/W).  Split the L1
    # expand along output channels (<=64) and fuse L2 over the chunks.
    l1_split = (oc1 > 64)
    q2_parts = None
    if l1_split:
        chunk = 64 if oc1 % 64 == 0 else (32 if oc1 % 32 == 0 else (16 if oc1 % 16 == 0 else 0))
        if chunk == 0 or oc1 % chunk != 0:
            raise ValueError("L1 OC1=%d not splittable into <=64 chunks" % oc1)
        b1 = R.load_bias(l1, BASE)
        if b1 is None:
            b1 = np.zeros(oc1, dtype=np.float32)
        b1 = np.asarray(b1, dtype=np.float32)
        ws1 = np.float32(l1["weights"]["scale"])
        isc1 = np.float32(l1["in_scale"])
        inv1 = np.float32(1.0 / float(l1["out_scale"]))
        q2_parts = []
        for o0 in range(0, oc1, chunk):
            o1 = min(o0 + chunk, oc1)
            ocp = o1 - o0
            np_ = h * w * ocp
            acc1 = None
            for src, cp, wsl in parts:
                dp = g.digitize(src, h, w, cp)
                pc = g.conv_digitized(h, w, cp, ocp, 1, 1, 0, dp["digits_f16"],
                                      X_PLACES, wsl[o0:o1])
                if acc1 is None:
                    acc1 = pc
                else:
                    acc1 = g.elem(acc1, pc, np_, ka=1.0, kb=1.0)
            t1 = g.elem(acc1, None, np_, ka=float(ws1))
            bbuf = g.const_f32("l1_b%d" % o0, tile_vec(b1[o0:o1], h, w))
            v1 = g.elem(t1, bbuf, np_, ka=float(isc1), kb=1.0)
            wq = g.elem(v1, None, np_, ka=float(inv1), lo=0.0, hi=127.0)
            q2_parts.append((g.quant(wq, np_, 1.0), ocp))
    else:
        acc1 = None
        for src, cp, wsl in parts:
            dp = g.digitize(src, h, w, cp)
            pc = g.conv_digitized(h, w, cp, oc1, 1, 1, 0, dp["digits_f16"], X_PLACES, wsl)
            if acc1 is None:
                acc1 = pc
            else:
                acc1 = g.elem(acc1, pc, n1, ka=1.0, kb=1.0)
        v1 = _layer_affine(g, acc1, l1, h, w, oc1, "l1")
        q2 = _requant(g, v1, l1, h, w, oc1, relu=True)

    # ---- L2: 1x1 contract + residual (grouped scale per channel) ---------
    w2 = R.load_conv_weight(l2["weights"], BASE)
    oc2, kh2, kw2, cin2 = w2.shape
    if (kh2, kw2) != (1, 1) or cin2 != oc1:
        raise ValueError("L2 weight shape %r vs OC1=%d" % (w2.shape, oc1))
    if int(l2["stride"][0]) != 1:
        raise ValueError("L2 stride != 1")
    n2 = h * w * oc2
    if l1_split:
        # L1 was split into chunk-sized channel groups; L2 consumes them in order
        q_sources = list(q2_parts)
    else:
        # split q2 into <=64-channel chunks so each conv has T <= 64 (base-8 weights)
        chunk = 64 if oc1 % 64 == 0 else (32 if oc1 % 32 == 0 else (16 if oc1 % 16 == 0 else 0))
        if chunk == 0 or chunk > 64:
            raise ValueError("L2 input channels %d not splittable into <=64 chunks" % oc1)
        q_sources = []
        for c0 in range(0, oc1, chunk):
            c1 = min(c0 + chunk, oc1)
            cp = c1 - c0
            if c0 == 0 and c1 == oc1:
                src = q2
            else:
                src = g.gather_channels(q2, [h, w, oc1], 2, list(range(c0, c1)))
            q_sources.append((src, cp))
    acc2 = None
    c0 = 0
    for src, cp in q_sources:
        c1 = c0 + cp
        dk = g.digitize(src, h, w, cp)
        pk = g.conv_digitized(h, w, cp, oc2, 1, 1, 0, dk["digits_f16"], X_PLACES,
                              w2[:, :, :, c0:c1])
        if acc2 is None:
            acc2 = pk
        else:
            acc2 = g.elem(acc2, pk, n2, ka=1.0, kb=1.0)
        c0 = c1
    v2 = _layer_affine(g, acc2, l2, h, w, oc2, "l2")
    vr = _residual_add(g, v2, l2, dx["xf"], h, w, oc2)

    # ---- output quant: single out_scale or grouped two-half --------------
    osc = l2.get("out_scale")
    if osc is not None:
        inv = np.float32(1.0 / float(osc))
        wq = g.elem(vr, None, n2, ka=float(inv))
    else:
        s0q = scal["quantOutputScale0"]  # Python float from JSON -> f64 divide
        s1q = scal["quantOutputScale1"]
        inv0q = np.float32(1.0 / s0q)
        inv1q = np.float32(1.0 / s1q)
        half_out = nf // 2
        if half_out * 2 != oc2:
            raise ValueError("grouped out quant: OC2=%d vs nf//2=%d" % (oc2, half_out))
        invvec = np.empty(oc2, dtype=np.float32)
        invvec[:half_out] = inv0q
        invvec[half_out:] = inv1q
        invbuf = g.const_f32("inv", tile_vec(invvec, h, w))
        wq = g.elem(vr, invbuf, n2, mul=True)
    q3 = g.quant(wq, n2, 1.0)

    g.outputs = [q3]
    return g.ir(), (h, w, oc2)


def _conv_sum_f16(H, W, C, OC, KH, KW, pad):
    """GC _conv_mem_check formula: stock convSplitHW f16 p5+p6 bytes."""
    Hp = H + 2 * pad
    Wp = W + 2 * pad
    OH = Hp - KH + 1
    OW = Wp - KW + 1
    p5 = Hp * C * ((Wp + 15) // 16 * 16) * 2
    p6 = OH * ((OW * OC * 2 + 511) // 512 * 512)
    return p5 + p6


def _cnb_conv_sums(model, pass_idx, h, w, c):
    l0, l1, l2 = model["passes"][pass_idx]["layers"]
    w0 = R.load_conv_weight(l0["weights"], BASE)
    w1 = R.load_conv_weight(l1["weights"], BASE)
    w2 = R.load_conv_weight(l2["weights"], BASE)
    oc0, kh0, kw0 = w0.shape[0], w0.shape[1], w0.shape[2]
    oc1 = w1.shape[0]
    oc2 = w2.shape[0]
    return [
        _conv_sum_f16(h + 2, w + 2, c, oc0, kh0, kw0, 0),   # L0 3x3 on manually padded xp
        _conv_sum_f16(h, w, oc0, oc1, 1, 1, 0),
        _conv_sum_f16(h, w, oc1, oc2, 1, 1, 0),
    ]


def cnb_row_chunks(model, pass_idx, h, w, c):
    """Largest row chunk height keeping every CNB conv f16 p5+p6 < 0x80000."""
    for hc in range(h, 0, -1):
        sums = _cnb_conv_sums(model, pass_idx, hc, w, c)
        if max(sums) < 0x80000:
            hcmax = hc
            break
    else:
        raise ValueError("CNB pass %d W=%d C=%d: no row chunk fits" % (pass_idx, w, c))
    n = (h + hcmax - 1) // hcmax
    base, rem = divmod(h, n)
    chunks = []
    r = 0
    for i in range(n):
        sz = base + (1 if i < rem else 0)
        chunks.append((r, r + sz))
        r += sz
    if max(r1 - r0 for r0, r1 in chunks) > hcmax:
        raise AssertionError("chunk height overflow")
    return chunks


def build_cnb_chunk_ir(model, pass_idx, x, r0, r1, used_names=None):
    """IR for CNB output rows [r0, r1) with a zero-padded spatial halo.

    L0 3x3 conv is built over a manually zero-padded input xp ([hc+2, W+2, C],
    pad=0) so the single-graph conv fits the stock 512 KiB boundary; L1/L2 are
    1x1.  The residual uses the unpadded center rows xc = x[r0:r1].
    """
    x = np.ascontiguousarray(x, dtype=np.int8)
    h, w, c = x.shape
    hc = r1 - r0
    p = model["passes"][pass_idx]
    l0, l1, l2 = p["layers"]
    if int(l0["padding"][0]) != 1:
        raise ValueError("CNB chunking assumes L0 pad=1")
    xp = np.zeros((hc + 2, w + 2, c), dtype=np.int8)
    g0 = max(0, r0 - 1)
    g1 = min(h, r1 + 1)
    xp[g0 - (r0 - 1):g1 - (r0 - 1), 1:w + 1, :] = x[g0:g1]
    xc = x[r0:r1]
    g = GraphBuilder("p%02dc%d" % (pass_idx, r0), used_names=used_names,
                     unique_suffix="_r%d" % r0)
    xpn = g.add_input_bytes("xp%d" % r0, xp.tobytes())
    xcn = g.add_input_bytes("xc%d" % r0, xc.tobytes())

    w0 = R.load_conv_weight(l0["weights"], BASE)
    oc0, kh0, kw0, cin0 = w0.shape
    if (kh0, kw0, cin0) != (3, 3, c):
        raise ValueError("L0 weight shape %r vs x C=%d" % (w0.shape, c))
    if int(l0["stride"][0]) != 1:
        raise ValueError("L0 stride != 1")
    dxp = g.digitize(xpn, hc + 2, w + 2, c)
    acc0 = g.conv_digitized(hc + 2, w + 2, c, oc0, kh0, kw0, 0, dxp["digits_f16"], X_PLACES, w0)
    v0 = _layer_affine(g, acc0, l0, hc, w, oc0, "l0")
    q1 = _requant(g, v0, l0, hc, w, oc0, relu=False)

    d1 = g.digitize(q1, hc, w, oc0)
    w1 = R.load_conv_weight(l1["weights"], BASE)
    oc1, kh1, kw1, cin1 = w1.shape
    if (kh1, kw1, cin1) != (1, 1, oc0):
        raise ValueError("L1 weight shape %r vs C=%d" % (w1.shape, oc0))
    if int(l1["stride"][0]) != 1:
        raise ValueError("L1 stride != 1")
    acc1 = g.conv_digitized(hc, w, oc0, oc1, kh1, kw1, 0, d1["digits_f16"], X_PLACES, w1)
    v1 = _layer_affine(g, acc1, l1, hc, w, oc1, "l1")
    q2 = _requant(g, v1, l1, hc, w, oc1, relu=True)

    d2 = g.digitize(q2, hc, w, oc1)
    w2 = R.load_conv_weight(l2["weights"], BASE)
    oc2, kh2, kw2, cin2 = w2.shape
    if (kh2, kw2, cin2) != (1, 1, oc1):
        raise ValueError("L2 weight shape %r vs C=%d" % (w2.shape, oc1))
    if int(l2["stride"][0]) != 1:
        raise ValueError("L2 stride != 1")
    acc2 = g.conv_digitized(hc, w, oc1, oc2, kh2, kw2, 0, d2["digits_f16"], X_PLACES, w2)
    v2 = _layer_affine(g, acc2, l2, hc, w, oc2, "l2")
    dxc = g.digitize(xcn, hc, w, c)
    if oc2 != c:
        raise ValueError("CNB residual channel mismatch OC2=%d != C=%d" % (oc2, c))
    vr = _residual_add(g, v2, l2, dxc["xf"], hc, w, oc2)
    q3 = _requant(g, vr, l2, hc, w, oc2, relu=False)
    g.outputs = [q3]
    return g.ir(), (hc, w, oc2)


def build_cnb_chunked_ir(model, pass_idx, x, chunks=None):
    """Merge per-row-chunk CNB subgraphs into one multi-output IR."""
    x = np.ascontiguousarray(x, dtype=np.int8)
    h, w, c = x.shape
    if chunks is None:
        chunks = cnb_row_chunks(model, pass_idx, h, w, c)
    ir = {"inputs": [], "nodes": [], "outputs": []}
    oshape = None
    used = set()
    for r0, r1 in chunks:
        ir_c, osh = build_cnb_chunk_ir(model, pass_idx, x, r0, r1, used_names=used)
        oshape = (h, w, osh[2])
        ir["inputs"] += ir_c["inputs"]
        ir["nodes"] += ir_c["nodes"]
        ir["outputs"] += ir_c["outputs"]
    validate_unique_ir_names(ir, what="CNB chunked IR pass %d" % pass_idx)
    return ir, oshape, chunks


def _plan_balanced_chunks(h, hcmax, what):
    n = (h + hcmax - 1) // hcmax
    base, rem = divmod(h, n)
    chunks = []
    r = 0
    for i in range(n):
        sz = base + (1 if i < rem else 0)
        chunks.append((r, r + sz))
        r += sz
    if max(r1 - r0 for r0, r1 in chunks) > hcmax:
        raise AssertionError("chunk height overflow")
    return chunks


def _fnb_plan_shapes(model, pass_idx, w, c):
    """L1 OC split rule and L2 input chunks used by build_fnb_ir (and chunks)."""
    l0, l1, l2 = model["passes"][pass_idx]["layers"]
    w0 = R.load_conv_weight(l0["weights"], BASE)
    w1 = R.load_conv_weight(l1["weights"], BASE)
    w2 = R.load_conv_weight(l2["weights"], BASE)
    ng = int(l0["groups"])
    out_per = w0.shape[0] // ng
    oc1 = w1.shape[0]
    oc2 = w2.shape[0]
    l1_split = (oc1 > 64)
    if l1_split:
        chunk_l1 = 64 if oc1 % 64 == 0 else (32 if oc1 % 32 == 0 else (16 if oc1 % 16 == 0 else 0))
        if chunk_l1 == 0 or oc1 % chunk_l1 != 0:
            raise ValueError("L1 OC1=%d not splittable into <=64 chunks" % oc1)
        l1_oc_chunks = [chunk_l1] * (oc1 // chunk_l1)
        l2_chunks = [chunk_l1] * (oc1 // chunk_l1)
    else:
        l1_oc_chunks = [oc1]
        chunk = 64 if oc1 % 64 == 0 else (32 if oc1 % 32 == 0 else (16 if oc1 % 16 == 0 else 0))
        if chunk == 0 or chunk > 64:
            raise ValueError("L2 input channels %d not splittable into <=64 chunks" % oc1)
        l2_chunks = []
        for c0 in range(0, oc1, chunk):
            l2_chunks.append(min(c0 + chunk, oc1) - c0)
    cc0, cc1 = [int(v) for v in l0["copy_input_channels"]]
    return {
        "ng": ng, "out_per": out_per, "cin_g": w0.shape[3],
        "kh0": w0.shape[1], "kw0": w0.shape[2],
        "ccopy": cc1 - cc0, "nf": int(l1["in_channels"]),
        "oc1": oc1, "oc2": oc2, "l1_split": l1_split,
        "l1_oc_chunks": l1_oc_chunks, "l2_chunks": l2_chunks,
    }


def _fnb_conv_sums(model, pass_idx, hc, w, c):
    info = _fnb_plan_shapes(model, pass_idx, w, c)
    sums = []
    for _gg in range(info["ng"]):
        sums.append(_conv_sum_f16(hc + 2, w + 2, info["cin_g"], info["out_per"],
                                  info["kh0"], info["kw0"], 0))
    part_cs = [info["out_per"]] * info["ng"] + [info["ccopy"]]
    for oc_ch in info["l1_oc_chunks"]:
        for cp in part_cs:
            sums.append(_conv_sum_f16(hc, w, cp, oc_ch, 1, 1, 0))
    for cp in info["l2_chunks"]:
        sums.append(_conv_sum_f16(hc, w, cp, info["oc2"], 1, 1, 0))
    return sums


def fnb_row_chunks(model, pass_idx, h, w, c):
    """Largest row chunk height keeping every FNB conv f16 p5+p6 < 0x80000."""
    for hc in range(h, 0, -1):
        if max(_fnb_conv_sums(model, pass_idx, hc, w, c)) < 0x80000:
            hcmax = hc
            break
    else:
        raise ValueError("FNB pass %d W=%d C=%d: no row chunk fits" % (pass_idx, w, c))
    return _plan_balanced_chunks(h, hcmax, "FNB")


def build_fnb_chunk_ir(model, pass_idx, x, r0, r1, used_names=None):
    """IR for FNB output rows [r0, r1) with a zero-padded spatial halo.

    L0 grouped partial 3x3 conv is built over manually padded input xp
    ([hc+2, W+2, C], pad=0); copy channels and the residual use xc = x[r0:r1].
    """
    x = np.ascontiguousarray(x, dtype=np.int8)
    h, w, c = x.shape
    hc = r1 - r0
    p = model["passes"][pass_idx]
    l0, l1, l2 = p["layers"]
    scal = p["scalars"]
    if int(l0["padding"][0]) != 1:
        raise ValueError("FNB chunking assumes L0 pad=1")
    xp = np.zeros((hc + 2, w + 2, c), dtype=np.int8)
    g0 = max(0, r0 - 1)
    g1 = min(h, r1 + 1)
    xp[g0 - (r0 - 1):g1 - (r0 - 1), 1:w + 1, :] = x[g0:g1]
    xc = x[r0:r1]
    g = GraphBuilder("p%02dc%d" % (pass_idx, r0), used_names=used_names,
                     unique_suffix="_r%d" % r0)
    xpn = g.add_input_bytes("xp%d" % r0, xp.tobytes())
    xcn = g.add_input_bytes("xc%d" % r0, xc.tobytes())

    # ---- L0: grouped partial 3x3 conv on padded input -------------------
    w0 = R.load_conv_weight(l0["weights"], BASE)
    b0 = R.load_bias(l0, BASE)
    if b0 is None:
        b0 = np.zeros(int(l0["out_channels"]), dtype=np.float32)
    b0 = np.asarray(b0, dtype=np.float32)
    ng = int(l0["groups"])
    out_ch = int(l0["out_channels"])
    out_per = out_ch // ng
    gins = l0["group_input_channels"]
    kh0, kw0 = w0.shape[1], w0.shape[2]
    cin_g = w0.shape[3]
    if (kh0, kw0) != (3, 3):
        raise ValueError("L0 kernel must be 3x3, got %dx%d" % (kh0, kw0))
    if int(l0["stride"][0]) != 1:
        raise ValueError("L0 stride != 1")
    if w0.shape[0] != out_ch:
        raise ValueError("L0 weight shape %r vs out_channels %d" % (w0.shape, out_ch))
    q0 = np.float32(scal["quantScale0"])
    s0 = np.float32(q0 * np.float32(l0["weights"]["scale"]))
    inv0 = np.float32(1.0 / float(l0["out_scale"]))
    w0r = w0.reshape(ng, out_per, kh0, kw0, cin_g)
    half = out_ch
    qps = []
    for gg in range(ng):
        c0, c1 = int(gins[gg][0]), int(gins[gg][1])
        if c1 - c0 != cin_g:
            raise ValueError("group %d channels %d..%d vs cin_group %d" % (gg, c0, c1, cin_g))
        if c0 == 0 and c1 == c:
            if c != cin_g:
                raise ValueError("L0 group covers all channels but C=%d != cin_g=%d" % (c, cin_g))
            xs = xpn
        else:
            xs = g.gather_channels(xpn, [hc + 2, w + 2, c], 2, list(range(c0, c1)))
        dg = g.digitize(xs, hc + 2, w + 2, cin_g)
        acc = g.conv_digitized(hc + 2, w + 2, cin_g, out_per, kh0, kw0, 0,
                               dg["digits_f16"], X_PLACES, w0r[gg])
        n_g = hc * w * out_per
        bbuf = g.const_f32("b0g%d" % gg, tile_vec(b0[gg * out_per:(gg + 1) * out_per], hc, w))
        v = g.elem(acc, bbuf, n_g, ka=float(s0), kb=1.0)
        wq = g.elem(v, None, n_g, ka=float(inv0))
        qps.append(g.quant(wq, n_g, 1.0))

    # ---- L1: 1x1 expand over [partial_conv(chunk) | copy(chunk)] ---------
    nf = int(l1["in_channels"])
    if half != nf // 2:
        raise ValueError("FNB layout: half=%d vs nf//2=%d" % (half, nf // 2))
    w1 = R.load_conv_weight(l1["weights"], BASE)
    oc1, kh1, kw1, cin1 = w1.shape
    if (kh1, kw1) != (1, 1) or cin1 != nf:
        raise ValueError("L1 weight shape %r vs nf=%d" % (w1.shape, nf))
    if int(l1["stride"][0]) != 1:
        raise ValueError("L1 stride != 1")
    cc0, cc1 = [int(v) for v in l0["copy_input_channels"]]
    ccopy = cc1 - cc0
    if ccopy <= 0 or cc1 > c:
        raise ValueError("bad copy_input_channels %r" % (l0["copy_input_channels"],))
    if half + ccopy != nf:
        raise ValueError("FNB L1 input: half=%d + copy=%d != nf=%d" % (half, ccopy, nf))
    parts = []
    for gg in range(ng):
        cslice = slice(gg * out_per, (gg + 1) * out_per)
        parts.append((qps[gg], out_per, w1[:, :, :, cslice]))
    if cc0 == 0 and cc1 == c:
        xcopy = xcn
    else:
        xcopy = g.gather_channels(xcn, [hc, w, c], 2, list(range(cc0, cc1)))
    parts.append((xcopy, ccopy, w1[:, :, :, half:half + ccopy]))
    n1 = hc * w * oc1
    l1_split = (oc1 > 64)
    q2_parts = None
    if l1_split:
        chunk = 64 if oc1 % 64 == 0 else (32 if oc1 % 32 == 0 else (16 if oc1 % 16 == 0 else 0))
        if chunk == 0 or oc1 % chunk != 0:
            raise ValueError("L1 OC1=%d not splittable into <=64 chunks" % oc1)
        b1 = R.load_bias(l1, BASE)
        if b1 is None:
            b1 = np.zeros(oc1, dtype=np.float32)
        b1 = np.asarray(b1, dtype=np.float32)
        ws1 = np.float32(l1["weights"]["scale"])
        isc1 = np.float32(l1["in_scale"])
        inv1 = np.float32(1.0 / float(l1["out_scale"]))
        q2_parts = []
        for o0 in range(0, oc1, chunk):
            o1 = min(o0 + chunk, oc1)
            ocp = o1 - o0
            np_ = hc * w * ocp
            acc1 = None
            for src, cp, wsl in parts:
                dp = g.digitize(src, hc, w, cp)
                pc = g.conv_digitized(hc, w, cp, ocp, 1, 1, 0, dp["digits_f16"],
                                      X_PLACES, wsl[o0:o1])
                if acc1 is None:
                    acc1 = pc
                else:
                    acc1 = g.elem(acc1, pc, np_, ka=1.0, kb=1.0)
            t1 = g.elem(acc1, None, np_, ka=float(ws1))
            bbuf = g.const_f32("l1_b%d" % o0, tile_vec(b1[o0:o1], hc, w))
            v1 = g.elem(t1, bbuf, np_, ka=float(isc1), kb=1.0)
            wq = g.elem(v1, None, np_, ka=float(inv1), lo=0.0, hi=127.0)
            q2_parts.append((g.quant(wq, np_, 1.0), ocp))
    else:
        acc1 = None
        for src, cp, wsl in parts:
            dp = g.digitize(src, hc, w, cp)
            pc = g.conv_digitized(hc, w, cp, oc1, 1, 1, 0, dp["digits_f16"], X_PLACES, wsl)
            if acc1 is None:
                acc1 = pc
            else:
                acc1 = g.elem(acc1, pc, n1, ka=1.0, kb=1.0)
        v1 = _layer_affine(g, acc1, l1, hc, w, oc1, "l1")
        q2 = _requant(g, v1, l1, hc, w, oc1, relu=True)

    # ---- L2: 1x1 contract + residual -------------------------------------
    w2 = R.load_conv_weight(l2["weights"], BASE)
    oc2, kh2, kw2, cin2 = w2.shape
    if (kh2, kw2) != (1, 1) or cin2 != oc1:
        raise ValueError("L2 weight shape %r vs OC1=%d" % (w2.shape, oc1))
    if int(l2["stride"][0]) != 1:
        raise ValueError("L2 stride != 1")
    n2 = hc * w * oc2
    if l1_split:
        q_sources = list(q2_parts)
    else:
        chunk = 64 if oc1 % 64 == 0 else (32 if oc1 % 32 == 0 else (16 if oc1 % 16 == 0 else 0))
        if chunk == 0 or chunk > 64:
            raise ValueError("L2 input channels %d not splittable into <=64 chunks" % oc1)
        q_sources = []
        for c0 in range(0, oc1, chunk):
            c1 = min(c0 + chunk, oc1)
            cp = c1 - c0
            if c0 == 0 and c1 == oc1:
                src = q2
            else:
                src = g.gather_channels(q2, [hc, w, oc1], 2, list(range(c0, c1)))
            q_sources.append((src, cp))
    acc2 = None
    c0 = 0
    for src, cp in q_sources:
        c1 = c0 + cp
        dk = g.digitize(src, hc, w, cp)
        pk = g.conv_digitized(hc, w, cp, oc2, 1, 1, 0, dk["digits_f16"], X_PLACES,
                              w2[:, :, :, c0:c1])
        if acc2 is None:
            acc2 = pk
        else:
            acc2 = g.elem(acc2, pk, n2, ka=1.0, kb=1.0)
        c0 = c1
    v2 = _layer_affine(g, acc2, l2, hc, w, oc2, "l2")
    dxc = g.digitize(xcn, hc, w, c)
    if oc2 != c:
        raise ValueError("FNB residual channel mismatch OC2=%d != C=%d" % (oc2, c))
    vr = _residual_add(g, v2, l2, dxc["xf"], hc, w, oc2)

    # ---- output quant: single out_scale or grouped two-half --------------
    osc = l2.get("out_scale")
    if osc is not None:
        inv = np.float32(1.0 / float(osc))
        wq = g.elem(vr, None, n2, ka=float(inv))
    else:
        s0q = scal["quantOutputScale0"]
        s1q = scal["quantOutputScale1"]
        inv0q = np.float32(1.0 / s0q)
        inv1q = np.float32(1.0 / s1q)
        half_out = nf // 2
        if half_out * 2 != oc2:
            raise ValueError("grouped out quant: OC2=%d vs nf//2=%d" % (oc2, half_out))
        invvec = np.empty(oc2, dtype=np.float32)
        invvec[:half_out] = inv0q
        invvec[half_out:] = inv1q
        invbuf = g.const_f32("inv", tile_vec(invvec, hc, w))
        wq = g.elem(vr, invbuf, n2, mul=True)
    q3 = g.quant(wq, n2, 1.0)
    g.outputs = [q3]
    return g.ir(), (hc, w, oc2)


def build_fnb_chunked_ir(model, pass_idx, x, chunks=None):
    """Merge per-row-chunk FNB subgraphs into one multi-output IR."""
    x = np.ascontiguousarray(x, dtype=np.int8)
    h, w, c = x.shape
    if chunks is None:
        chunks = fnb_row_chunks(model, pass_idx, h, w, c)
    ir = {"inputs": [], "nodes": [], "outputs": []}
    oshape = None
    used = set()
    for r0, r1 in chunks:
        ir_c, osh = build_fnb_chunk_ir(model, pass_idx, x, r0, r1, used_names=used)
        oshape = (h, w, osh[2])
        ir["inputs"] += ir_c["inputs"]
        ir["nodes"] += ir_c["nodes"]
        ir["outputs"] += ir_c["outputs"]
    validate_unique_ir_names(ir, what="FNB chunked IR pass %d" % pass_idx)
    return ir, oshape, chunks


def build_body_ir(model, pass_idx, x):
    """Dispatch on pass op; returns (ir, out_shape)."""
    p = model["passes"][pass_idx]
    if p["op"] == "convnext_block":
        return build_cnb_ir(model, pass_idx, x)
    if p["op"] == "fasternet_block":
        return build_fnb_ir(model, pass_idx, x)
    raise ValueError("pass %d op=%r is not a body pass" % (pass_idx, p["op"]))


def load_model(path=MODEL_PATH):
    with open(path) as f:
        return json.load(f)


def load_npz(path=DEFAULT_NPZ):
    z = np.load(path)
    return {k: z[k] for k in z.files}


# ---------------------------------------------------------------------------
# Spec helpers used by tests / integration
# ---------------------------------------------------------------------------
def spec_for_pass(model, pass_idx, x_shape=None, npz=None):
    """Return small metadata dict describing the graph for one body pass."""
    p = model["passes"][pass_idx]
    meta = {"pass": pass_idx, "op": p["op"], "kind": "cnb" if p["op"] == "convnext_block" else "fnb"}
    if p["op"] == "convnext_block":
        l0, l1, l2 = p["layers"]
        meta["layers"] = [
            {"conv": [3, 3, "C", l0["weights"]["raw_shape"][3]], "pad": l0["padding"][0], "relu": False,
             "residual": bool(l0.get("residual"))},
            {"conv": [1, 1, l0["weights"]["raw_shape"][3], l1["weights"]["raw_shape"][3]], "pad": 0, "relu": True,
             "residual": bool(l1.get("residual"))},
            {"conv": [1, 1, l1["weights"]["raw_shape"][3], l2["weights"]["raw_shape"][3]], "pad": 0, "relu": False,
             "residual": bool(l2.get("residual"))},
        ]
    else:
        l0, l1, l2 = p["layers"]
        meta["layers"] = [
            {"grouped_conv": [l0["groups"], l0["out_channels"], l0["group_input_channels"]],
             "copy_input_channels": l0["copy_input_channels"]},
            {"conv": [1, 1, l1["in_channels"], l1["weights"]["raw_shape"][3]], "relu": True},
            {"conv": [1, 1, l2["in_channels"], l2["weights"]["raw_shape"][3]],
             "out_scale": l2.get("out_scale")},
        ]
        meta["scalars"] = p.get("scalars")
    if x_shape is not None:
        meta["input_shape"] = list(x_shape)
    return meta


def graph_summary(ir, compiled=None):
    """Node/buffer statistics for an IR (uses GC.compile_graph if not given)."""
    if compiled is None:
        compiled = GC.compile_graph(ir)
    by_op = {}
    for nd in ir["nodes"]:
        op = nd["op"]
        if op == "conv":
            key = "conv_%s" % nd.get("dtype", "f16")
        else:
            key = op
        by_op[key] = by_op.get(key, 0) + 1
    bufs = compiled["bufs"]
    in_files = [b["name"] for b in bufs.values() if b["init"].startswith("hex:")]
    return {
        "n_inputs": len(ir.get("inputs", [])),
        "n_nodes": len(ir["nodes"]),
        "n_bufs": len(bufs),
        "nodes_by_op": by_op,
        "buf_bytes": sum(int(b["size"]) for b in bufs.values()),
        "hex_in_bufs": len(in_files),
        "elem_elf": compiled.get("elem_elf"),
        "phase_elf": compiled.get("phase_elf"),
    }


# ---------------------------------------------------------------------------
# Selftest (module CLI)
# ---------------------------------------------------------------------------
def run_selftest(model, npz, passes):
    ok = True
    print("%-5s %-6s %-16s %7s %7s %9s %8s %s" % (
        "pass", "op", "in_shape", "nodes", "bufs", "buf_KB", "ms", "result"))
    total = 0
    t0 = time.time()
    for pi in passes:
        p = model["passes"][pi]
        prev = pi - 1
        x = np.ascontiguousarray(npz["pass%02d" % prev], dtype=np.int8)
        exp_npz = np.ascontiguousarray(npz["pass%02d" % pi], dtype=np.int8)
        t1 = time.time()
        ir, oshape = build_body_ir(model, pi, x)
        t_build = time.time() - t1
        t2 = time.time()
        compiled = GC.compile_graph(ir)
        env = GC.interpret(ir, compiled)
        t_run = time.time() - t2
        out_name = ir["outputs"][0]
        got = np.frombuffer(env[out_name][:oshape[0] * oshape[1] * oshape[2]].tobytes(),
                            dtype=np.int8).reshape(oshape)
        # independent live reference from the same input
        t3 = time.time()
        if p["op"] == "convnext_block":
            ref = R.run_cnb(x, p["layers"], BASE)
        else:
            ref = R.run_fnb(x, p["layers"], p["scalars"], BASE)[0]
        t_ref = time.time() - t3
        g = graph_summary(ir, compiled)
        same_npz = np.array_equal(got, exp_npz)
        same_ref = np.array_equal(got, ref)
        res = "PASS" if (same_npz and same_ref) else "FAIL"
        if res == "FAIL":
            ok = False
            nd = int((got != exp_npz).sum())
            ndr = int((got != ref).sum())
            print("  detail: vs_npz_diff=%d vs_ref_diff=%d npz==ref:%s" % (
                nd, ndr, np.array_equal(exp_npz, ref)))
        print("%-5d %-6s %-16s %7d %7d %9.1f %8.0f %s  (build %.1fs, gc+interp %.1fs, ref %.2fs)" % (
            pi, p["op"][:12], "%dx%dx%d" % x.shape, g["n_nodes"], g["n_bufs"],
            g["buf_bytes"] / 1024.0, (t_build + t_run + t_ref) * 1000.0, res,
            t_build, t_run, t_ref))
        total += 1
    print("TOTAL %d passes in %.2fs: %s" % (total, time.time() - t0, "PASS" if ok else "FAIL"))
    return 0 if ok else 1


def emit_dir(out_dir, model, npz, passes):
    """Write per-pass IR JSON, kgraph plan text, expected fnv64 JSON."""
    os.makedirs(out_dir, exist_ok=True)
    summary = []
    for pi in passes:
        x = np.ascontiguousarray(npz["pass%02d" % (pi - 1)], dtype=np.int8)
        ir, oshape = build_body_ir(model, pi, x)
        compiled = GC.compile_graph(ir)
        env = GC.interpret(ir, compiled)
        base = os.path.join(out_dir, "p%02d" % pi)
        with open(base + ".ir.json", "w") as f:
            json.dump(ir, f)
        with open(base + ".xkg", "w") as f:
            f.write(compiled["plan"])
        out_name = ir["outputs"][0]
        data = env[out_name][:oshape[0] * oshape[1] * oshape[2]].tobytes()
        exp = {out_name: {"size": len(data), "fnv64": GC.fnv64(data),
                          "hex64": data[:64].hex()}}
        with open(base + ".expected.json", "w") as f:
            json.dump(exp, f, indent=1)
        g = graph_summary(ir, compiled)
        g.update({"pass": pi, "op": model["passes"][pi]["op"],
                  "in_shape": list(x.shape), "out_shape": list(oshape),
                  "out_name": out_name, "out_fnv64": exp[out_name]["fnv64"]})
        summary.append(g)
        print("p%02d %-16s nodes=%-4d bufs=%-4d out=%s %dx%dx%d fnv64=%s" % (
            pi, model["passes"][pi]["op"], g["n_nodes"], g["n_bufs"], out_name,
            oshape[0], oshape[1], oshape[2], exp[out_name]["fnv64"]))
    with open(os.path.join(out_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=1)
    print("wrote", os.path.join(out_dir, "summary.json"))


# ---------------------------------------------------------------------------
# Device verification (task-18): run the exact body graphs on the tablet
# ---------------------------------------------------------------------------
def _adb(*args, check=True, timeout=180):
    r = subprocess.run([ADB, "-s", SERIAL, *args], capture_output=True,
                       text=True, timeout=timeout)
    if check and r.returncode != 0:
        print("ADB FAIL", args, r.stdout[-400:], r.stderr[-400:])
    return r


def _emit_in_files(compiled, out_dir):
    """Write raw+zero-padded files for every hex-init buffer (GC inputs)."""
    out = []
    for name, b in compiled["bufs"].items():
        if not str(b.get("init", "")).startswith("hex:"):
            continue
        raw = bytes.fromhex(b["init"][4:])
        if len(raw) > int(b["size"]):
            raise SystemExit("hex buffer %s raw %d > size %d" % (name, len(raw), int(b["size"])))
        p = os.path.join(out_dir, name + ".bin")
        with open(p, "wb") as f:
            f.write(raw + b"\x00" * (int(b["size"]) - len(raw)))
        out.append((name, p))
    return out


def push_elfs(device_dir=DEV_DIR):
    _adb("shell", "mkdir -p " + device_dir, check=False)
    for name, path in ELFS:
        if not os.path.exists(path):
            raise SystemExit("missing ELF/runner: %s" % path)
        _adb("push", path, device_dir + "/" + name)
    print("[push] %s (runner + %d ELFs)" % (device_dir, len(ELFS) - 1))


def _timings(log):
    """Extract (sync_ms, avg_ms) from xmnpu_kgraph_run output."""
    sync_ms = None
    avg_ms = None
    m = re.search(r"DeviceSync=\d+ \(([0-9.]+) ms\)", log)
    if m:
        sync_ms = float(m.group(1))
    m = re.search(r"graph-launch nodes=\d+ iters=(\d+) avg=([0-9.]+) ms", log)
    if m:
        avg_ms = float(m.group(2))
    return sync_ms, avg_ms


def verify_pass_device(model, npz, pi, shape_name, iters=3, device_dir=DEV_DIR,
                       art_dir=ART_DIR, keep_tmp=False, local_only=False):
    """Build one body pass graph, run it on device, compare bit-exact i8.

    CNB passes whose single-graph f16 conv would reach the stock 512 KiB
    p5+p6 boundary are built as row-chunked multi-output graphs (halo rows
    supplied in a manually zero-padded input, pad=0 L0 conv).
    """
    p = model["passes"][pi]
    x = np.ascontiguousarray(npz["pass%02d" % (pi - 1)], dtype=np.int8)
    golden = np.ascontiguousarray(npz["pass%02d" % pi], dtype=np.int8)
    chunks = None
    h, w, c = x.shape
    if p["op"] == "convnext_block" and max(_cnb_conv_sums(model, pi, h, w, c)) >= 0x80000:
        chunks = cnb_row_chunks(model, pi, h, w, c)
        ir, oshape, chunks = build_cnb_chunked_ir(model, pi, x, chunks)
    elif p["op"] == "fasternet_block" and max(_fnb_conv_sums(model, pi, h, w, c)) >= 0x80000:
        chunks = fnb_row_chunks(model, pi, h, w, c)
        ir, oshape, chunks = build_fnb_chunked_ir(model, pi, x, chunks)
    else:
        ir, oshape = build_body_ir(model, pi, x)
    comp = GC.compile_graph(ir)
    env = GC.interpret(ir, comp)
    out_names = list(ir["outputs"])
    out_name = out_names[0]
    n = int(np.prod(oshape))
    seg = []
    parts = []
    if chunks is None:
        host = env[out_name][:n].tobytes()
        seg = [(out_name, n)]
    else:
        for (r0, r1), nm in zip(chunks, out_names):
            nb = int((r1 - r0) * oshape[1] * oshape[2])
            parts.append(env[nm][:nb].tobytes())
            seg.append((nm, nb))
        host = b"".join(parts)
        if len(host) != n:
            raise AssertionError("chunked host output %d != %d" % (len(host), n))
    ref = (R.run_cnb(x, p["layers"], BASE) if p["op"] == "convnext_block"
           else R.run_fnb(x, p["layers"], p["scalars"], BASE)[0])
    ref_b = np.ascontiguousarray(ref, dtype=np.int8).tobytes()
    gold_b = golden.tobytes()
    row = {
        "pass": pi, "op": p["op"], "shape": shape_name,
        "nodes": len(ir["nodes"]), "bufs": len(comp["bufs"]),
        "in_shape": list(x.shape), "out_shape": list(oshape),
        "out_name": out_name, "out_bytes": n,
        "fnv64_host": GC.fnv64(host), "fnv64_ref": GC.fnv64(ref_b),
        "fnv64_npz": GC.fnv64(gold_b),
        "local_host_vs_ref": int(sum(a != b for a, b in zip(host, ref_b))),
        "local_host_vs_npz": int(sum(a != b for a, b in zip(host, gold_b))),
        "iters": iters,
    }
    if chunks is not None:
        row["chunks"] = [{"rows": [r0, r1], "out": nm, "bytes": nb}
                         for (r0, r1), (nm, nb) in zip(chunks, seg)]
    if local_only:
        return row
    d = os.path.join(TMP_DEV, "%s_p%02d" % (shape_name, pi))
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "plan.xkg"), "w") as f:
        f.write(comp["plan"])
    infiles = _emit_in_files(comp, d)
    elem_elf = comp.get("elem_elf")
    if elem_elf:
        GC.write_elem_elf(comp, d)
        ep = os.path.join(d, elem_elf)
        if not os.path.exists(ep):
            raise SystemExit("elem ELF not written: %s" % ep)
        _adb("push", ep, device_dir + "/" + elem_elf)
        row["elem_elf"] = elem_elf
    rem = device_dir + "/%s_p%02d" % (shape_name, pi)
    _adb("shell", "mkdir -p " + rem, check=False)
    _adb("push", os.path.join(d, "plan.xkg"), rem + "/plan.xkg")
    args = []
    for name, fp in infiles:
        _adb("push", fp, rem + "/" + name + ".bin")
        args += ["--in-file", "%s:%s.bin" % (name, name)]
    for nm, nb in seg:
        args += ["--out-file", "%s:out_%s.bin" % (nm, nm)]
    sh = ('su -c "{ flock -x 0; cd %s && LD_LIBRARY_PATH=/data/local/tmp/fsr4_npu:/vendor/lib64:/system/lib64 '
          'timeout 300 ../xmnpu_kgraph_run --plan plan.xkg --elf-dir .. --iters %d %s; } 0< %s"'
          % (rem, iters, " ".join(args), DEV_LOCK))
    r = _adb("shell", sh, check=False, timeout=360)
    log = (r.stdout or "") + (r.stderr or "")
    log_path = os.path.join(d, "device.log")
    with open(log_path, "w") as f:
        f.write(log)
    sync_ms, avg_ms = _timings(log)
    dev_parts = []
    missing = []
    for nm, nb in seg:
        out_local = os.path.join(d, "out_%s.bin" % nm)
        if os.path.exists(out_local):
            os.remove(out_local)
        _adb("pull", rem + "/out_%s.bin" % nm, out_local, check=False)
        if not os.path.exists(out_local):
            missing.append(nm)
            continue
        raw = open(out_local, "rb").read()
        if len(raw) < nb:
            missing.append("%s short %d<%d" % (nm, len(raw), nb))
            continue
        dev_parts.append(raw[:nb])
    row.update({"device_dir": rem, "device_log": log_path,
                "sync_ms": sync_ms, "avg_ms": avg_ms, "adb_rc": r.returncode})
    if missing:
        row.update({"device_ok": False, "error": "device output missing: " + ", ".join(missing),
                    "log_tail": log[-2000:]})
        return row
    dev = b"".join(dev_parts)
    row["device_buf_bytes"] = len(dev)
    row.update({
        "fnv64_device": GC.fnv64(dev),
        "device_vs_host": int(sum(a != b for a, b in zip(dev, host))),
        "device_vs_ref": int(sum(a != b for a, b in zip(dev, ref_b))),
        "device_vs_npz": int(sum(a != b for a, b in zip(dev, gold_b))),
    })
    row["bit_exact"] = bool(row["device_vs_npz"] == 0 and row["device_vs_ref"] == 0)
    row["device_ok"] = row["bit_exact"]
    return row


def verify_device(model, shape_name, passes, iters=3, device_dir=DEV_DIR,
                  art_dir=ART_DIR, push=True, local_only=False):
    """Run selected body passes on device for one shape; merge results.json."""
    npz = load_npz(SHAPES[shape_name])
    os.makedirs(art_dir, exist_ok=True)
    res_path = os.path.join(art_dir, "results.json")
    all_res = {}
    if os.path.exists(res_path):
        try:
            all_res = json.load(open(res_path))
        except Exception:
            all_res = {}
    rec = all_res.setdefault(shape_name, {"shape": shape_name, "passes": {}})
    if not local_only and push:
        # check root via su
        r = _adb("shell", "su -c 'id -u'", check=False)
        if (r.stdout or "").strip() != "0":
            raise SystemExit("device root unavailable via su: %r %r" % (r.stdout, r.stderr))
        push_elfs(device_dir)
    for pi in passes:
        row = verify_pass_device(model, npz, pi, shape_name, iters=iters,
                                 device_dir=device_dir, art_dir=art_dir,
                                 local_only=local_only)
        rec["passes"]["p%02d" % pi] = row
        with open(res_path, "w") as f:
            json.dump(all_res, f, indent=1)
        if local_only:
            print("p%02d %-16s nodes=%-4d out=%dx%dx%d local host/ref=%d host/npz=%d"
                  % (pi, row["op"], row["nodes"], *row["out_shape"],
                     row["local_host_vs_ref"], row["local_host_vs_npz"]))
        else:
            print("p%02d %-16s nodes=%-4d out=%dx%dx%d ms=%s iters=%d "
                  "dev/npz=%s dev/ref=%s dev/host=%s %s"
                  % (pi, row["op"], row["nodes"], *row["out_shape"],
                     ("%.3f" % row["avg_ms"]) if row.get("avg_ms") is not None else "-",
                     iters, row.get("device_vs_npz", "-"), row.get("device_vs_ref", "-"),
                     row.get("device_vs_host", "-"),
                     "PASS" if row.get("bit_exact") else "FAIL"))
            if not row.get("device_ok"):
                print("  error: %s\n  log tail:\n%s" % (row.get("error"), row.get("log_tail", "")[-1200:]))
    return rec


def main():
    ap = argparse.ArgumentParser(description="FSR4 4.0.2 exact body passes on stock xmnpu primitives")
    ap.add_argument("--selftest", action="store_true", help="build+interpret all body passes vs fsr4_ref/npz")
    ap.add_argument("--pass", dest="passes", default=None,
                    help="comma separated pass indices (default all body passes)")
    ap.add_argument("--emit-dir", metavar="DIR", help="write pNN.ir.json / pNN.xkg / pNN.expected.json")
    ap.add_argument("--verify", action="store_true",
                    help="run body graphs on the tablet and compare bit-exact (64x40/320x240)")
    ap.add_argument("--shape", default="64x40", choices=("64x40", "320x240", "both"))
    ap.add_argument("--iters", type=int, default=3, help="runner --iters for --verify timing")
    ap.add_argument("--local-only", action="store_true",
                    help="with --verify: build+interpret only, do not touch device")
    ap.add_argument("--no-push", action="store_true",
                    help="with --verify: skip pushing runner/ELF (assume present)")
    ap.add_argument("--npz", default=DEFAULT_NPZ)
    ap.add_argument("--model", default=MODEL_PATH)
    a = ap.parse_args()
    model = load_model(a.model)
    passes = BODY_PASSES if not a.passes else tuple(int(s) for s in a.passes.split(",") if s.strip())
    for pi in passes:
        if pi not in BODY_PASSES:
            raise SystemExit("pass %d not in body passes %r" % (pi, BODY_PASSES))
    if a.verify:
        shapes = ["64x40", "320x240"] if a.shape == "both" else [a.shape]
        for sn in shapes:
            print("== verify %s ==" % sn)
            verify_device(model, sn, passes, iters=a.iters, push=not a.no_push,
                          local_only=a.local_only)
        return 0
    npz = load_npz(a.npz)
    if a.emit_dir:
        emit_dir(a.emit_dir, model, npz, passes)
        return 0
    if a.selftest or not a.passes:
        return run_selftest(model, npz, passes)
    return run_selftest(model, npz, passes)


if __name__ == "__main__":
    sys.exit(main())
