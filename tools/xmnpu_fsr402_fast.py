#!/usr/bin/env python3
"""FSR4 4.0.2 fast (approximate) 14-pass chain prototype (task-25, kc-elem).

Pipeline:
  p0            : xmnpu_fsr402_p0_e2e  (primary route: gather pad -> 4x 1x1 f16
                  conv -> tile_add_f16 -> dense_f16_f32 -> elem_affine(inv) ->
                  stock_quant_f32_i8)
  p3/p6         : xmnpu_fsr402_p36_e2e (digitized 4x/2x phase convs + f32 epilogue)
  body passes   : xmnpu_fsr402_body_e2e (bit-exact int8 body: digitized convs)
  p9/p11/p13    : xmnpu_fsr402_ct2d_e2e (approximate CT2D: stock f16 1x1 conv
                  over 4 phases stacked in channels + f32 epilogue)
  (all 14 passes chained in ONE kgraph plan; chunk outputs stitched with the
   `copy2d` node primitive landed by kc-conv task-22 using subbuf aliases)

The report-only artifact for this module is notes/xmnpu-fsr402-fast.md.
This file does NOT modify any shared module; imports are read-only.

Usage:
  tools/mlvenv/bin/python tools/xmnpu_fsr402_fast.py --local-only --shapes 64x40
  tools/mlvenv/bin/python tools/xmnpu_fsr402_fast.py --shapes 64x40,320x240,480x360
  tools/mlvenv/bin/python tools/xmnpu_fsr402_fast.py --estimate 1080p
  tools/mlvenv/bin/python tools/xmnpu_fsr402_fast.py --verify --shapes 64x40
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import subprocess
import sys
import tarfile
import time
from collections import Counter

import numpy as np

WS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (os.path.join(WS, "tools"), os.path.join(WS, "tools", "fsr4")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
FSR4 = os.path.join(WS, "tools", "fsr4")

import fsr4_ref as R  # noqa: E402
import xmnpu_graph_compiler as GC  # noqa: E402
import xmnpu_fsr402_approx as AP  # noqa: E402
import xmnpu_fsr402_p0_e2e as P0E  # noqa: E402
import xmnpu_fsr402_p36_e2e as P36E  # noqa: E402
import xmnpu_fsr402_body_e2e as BE  # noqa: E402
import xmnpu_fsr402_ct2d_e2e as CTE  # noqa: E402

MODEL_PATH = os.path.join(FSR4, "model.json")
ADB = os.environ.get("ADB", "adb")
SERIAL = os.environ.get("ANDROID_SERIAL", "192.168.233.158:5555")
RUNNER = os.path.join(WS, "tools", "npu", "out", "xmnpu_kgraph_run")
DEV_DIR = "/data/local/tmp/fsr4_npu/xmnpu/fsr402_fast"
DEV_LOCK = "/data/local/tmp/fsr4_npu/.devlock"
ART_DIR = os.path.join(WS, "artifacts", "xmnpu", "fsr402_fast")
TMP = os.path.join(ART_DIR, "tmp")

PASSES = list(range(14))
BODY_PASSES = (1, 2, 4, 5, 7, 8, 10, 12)
CT_PASSES = (9, 11, 13)
FAST_SPECIAL = (0, 3, 6, 9, 11, 13)
MAX_CONV_SUM = 0x80000
MAX_OUTER = 60000

SHAPES = {
    "64x40": dict(w=64, h=40,
                  npz=os.path.join(WS, "tools", "fsr4", "tests", "fsr4_ref_64x40_seed0.npz")),
    "320x240": dict(w=320, h=240,
                    npz=os.path.join(WS, "tools", "fsr4", "tests", "fsr4_ref_320x240_seed7.npz")),
    "480x360": dict(w=480, h=360,
                    npz=os.path.join(WS, "artifacts", "xmnpu", "fsr402_scale", "ref_480x360_seed0.npz")),
    "640x480": dict(w=640, h=480,
                    npz=os.path.join(WS, "artifacts", "xmnpu", "fsr402_scale", "ref_640x480_seed0.npz")),
    "960x544": dict(w=960, h=544,
                    npz=os.path.join(WS, "artifacts", "xmnpu", "fsr402_scale", "ref_960x544_seed0.npz")),
}

MODEL = json.load(open(MODEL_PATH))


# ---------------------------------------------------------------------------
# small utilities
# ---------------------------------------------------------------------------
def _align(v, a):
    return (int(v) + a - 1) // a * a


def _copy2d(src, out, dtype, src_off=0, dst_off=0, rows=1, copy=1,
            src_row=None, dst_row=None, out_bytes=None):
    nd = {"op": "copy2d", "in": [src], "out": out, "dtype": dtype,
          "src_off": int(src_off), "dst_off": int(dst_off),
          "rows": int(rows), "copy": int(copy),
          "src_row": int(copy if src_row is None else src_row),
          "dst_row": int(copy if dst_row is None else dst_row)}
    if out_bytes is not None:
        nd["out_bytes"] = int(out_bytes)
    return nd


def _rewire(ir, old, new):
    for nd in ir["nodes"]:
        if isinstance(nd.get("in"), list):
            nd["in"] = [new if v == old else v for v in nd["in"]]
        for k in ("a", "b", "input"):
            if nd.get(k) == old:
                nd[k] = new
    ir["inputs"] = [it for it in ir.get("inputs", []) if it["name"] != old]
    return ir


def _prefixed_ir(ir_local, prefix, drop_inputs=(), external=()):
    """Deep-copy ir_local; prefix all bound names; drop selected input decls.

    external names (e.g. upstream cur/skip buffers) are neither renamed nor
    kept as input declarations; node references to them stay unchanged.
    """
    ir_local = copy.deepcopy(ir_local)
    external = set(external)
    drop_inputs = set(drop_inputs)
    bound = set()
    for it in ir_local.get("inputs", []):
        if it["name"] not in external:
            bound.add(it["name"])
    for nd in ir_local["nodes"]:
        if nd.get("out") is not None and nd["out"] not in external:
            bound.add(nd["out"])
    mp = {n: "%s_%s" % (prefix, n) for n in bound}

    def ren(v):
        return mp.get(v, v) if isinstance(v, str) else v

    for nd in ir_local["nodes"]:
        if nd.get("out") is not None:
            nd["out"] = ren(nd["out"])
        if isinstance(nd.get("in"), list):
            nd["in"] = [ren(v) for v in nd["in"]]
        for k in ("a", "b", "input"):
            if isinstance(nd.get(k), str):
                nd[k] = ren(nd[k])
    new_inputs = []
    for it in ir_local.get("inputs", []):
        old = it["name"]
        if old in drop_inputs or old in external:
            continue
        it["name"] = ren(old)
        new_inputs.append(it)
    ir_local["inputs"] = new_inputs
    ir_local["outputs"] = [ren(v) for v in ir_local.get("outputs", [])]
    return ir_local, mp


def _row_chunk_input_nodes(mp, row_chunks, cur, h, w, c):
    """copy2d nodes producing xp{r0} (zero halo) and xc{r0} for BE row chunks."""
    nodes = []
    for r0, r1 in row_chunks:
        hc = r1 - r0
        xp_old, xc_old = "xp%d" % r0, "xc%d" % r0
        if xp_old not in mp or xc_old not in mp:
            raise ValueError("row chunk (%d,%d): missing %s/%s in IR inputs"
                             % (r0, r1, xp_old, xc_old))
        g0 = max(0, r0 - 1)
        g1 = min(h, r1 + 1)
        nodes.append(_copy2d(
            cur, mp[xp_old], "u8",
            src_off=g0 * w * c,
            dst_off=((g0 - (r0 - 1)) * (w + 2) + 1) * c,
            rows=g1 - g0, copy=w * c, src_row=w * c, dst_row=(w + 2) * c,
            out_bytes=(hc + 2) * (w + 2) * c + 4096))
        nodes.append(_copy2d(
            cur, mp[xc_old], "u8",
            src_off=r0 * w * c, dst_off=0,
            rows=hc, copy=w * c, src_row=w * c, dst_row=w * c,
            out_bytes=hc * w * c + 4096))
    return nodes


def _balanced_chunks(H, ok):
    """Minimum-count balanced row chunks (sizes differ by <=1) all ok(size)."""
    if ok(H):
        return [(0, H)]
    for n in range(2, H + 1):
        q = H // n
        if q < 1:
            break
        rem = H % n
        sizes = [q + (1 if i < rem else 0) for i in range(n)]
        if all(ok(s) for s in sizes):
            out = []
            r0 = 0
            for s in sizes:
                out.append((r0, r0 + s))
                r0 += s
            return out
    raise SystemExit("_balanced_chunks: no safe split for H=%d" % H)


def pass_shapes(H, W):
    return {
        0: (H // 2, W // 2, 16), 1: (H // 2, W // 2, 16), 2: (H // 2, W // 2, 16),
        3: (H // 4, W // 4, 32), 4: (H // 4, W // 4, 32), 5: (H // 4, W // 4, 32),
        6: (H // 8, W // 8, 64), 7: (H // 8, W // 8, 64), 8: (H // 8, W // 8, 64),
        9: (H // 4, W // 4, 32), 10: (H // 4, W // 4, 32),
        11: (H // 2, W // 2, 16), 12: (H // 2, W // 2, 16),
        13: (H, W, 8),
    }


# ---------------------------------------------------------------------------
# chunk planning (geometry only; no arrays needed)
# ---------------------------------------------------------------------------
def _ct2d_col_chunks(W2, max_col=32):
    if W2 <= max_col:
        return [(0, W2)]
    return CTE._col_chunks(W2, max_col)


def _ct2d_max_col(OC):
    """Column chunk width for the CT2D 1x1 f16 conv.

    stock convSplitHW (f16) is broken for OC>64 when the column block is not a
    multiple of 16 (and W>=16): e.g. W=20/24/28/36/40... fail, W=16/32 ok.
    p09 has OC=4*cout=128, so use 16-column chunks (all 16 or <16; width 12 is
    only safe for H<=45, guarded in ct2d_plan).  See notes section 9.
    """
    return 16 if OC > 64 else 32


def ct2d_plan(pidx, H2, W2, C, model=None):
    """Geometry plan for the approximate CT2D pass (row chunks + col chunks)."""
    model = model or MODEL
    p = model["passes"][pidx]
    info = CTE._ct2d_info(p, FSR4)
    cout = info["cout"]
    OC = 4 * cout
    cols = _ct2d_col_chunks(W2, _ct2d_max_col(OC))

    def ok(hc):
        if hc <= 0:
            return False
        if hc * 2 * 2 * W2 > 65535 * 512:  # sanity
            return False
        for x0, x1 in cols:
            Wc = x1 - x0
            if Wc % 16 and hc > 45:
                # non-multiple-of-16 f16 conv width is only safe for small H
                return False
            p5 = hc * C * _align(Wc, 16) * 2
            p6 = hc * _align(Wc * OC * 2, 512)
            if p5 + p6 >= MAX_CONV_SUM:
                return False
            if (2 * hc * 2 * Wc * cout) % 512:
                return False
        return True

    rows = _balanced_chunks(H2, ok)
    return dict(rows=rows, cols=cols, cout=cout, OC=OC, n=len(rows) * len(cols))


def body_model_for(model, pidx):
    """Return (model_view, op) with a CT2D pass viewed as its FNB/CNB body."""
    p = model["passes"][pidx]
    op = p["op"]
    if op in ("fasternet_block", "convnext_block"):
        return model, op
    if op == "fasternet_block_ct2d_add":
        newop = "fasternet_block"
    elif op == "convnext_block_ct2d":
        newop = "convnext_block"
    else:
        raise ValueError("pass %d op=%r has no body" % (pidx, op))
    m = dict(model)
    ps = list(model["passes"])
    p2 = dict(p)
    p2["op"] = newop
    p2["layers"] = p["layers"][:3]
    ps[pidx] = p2
    m["passes"] = ps
    return m, newop


def body_chunks(pidx, h, w, c, model=None):
    model = model or MODEL
    m2, op = body_model_for(model, pidx)
    if op == "convnext_block":
        return BE.cnb_row_chunks(m2, pidx, h, w, c)
    if op == "fasternet_block":
        return BE.fnb_row_chunks(m2, pidx, h, w, c)
    raise ValueError("pass %d op=%r not body" % (pidx, op))


def _p36_ok(rows, W, C, OC):
    if rows < 2 or rows % 2:
        return False
    OH, OW = rows // 2, W // 2
    if OH * OW > MAX_OUTER:
        return False
    p5 = OH * C * _align(OW, 16) * 2
    p6 = OH * _align(OW * OC * 2, 512)
    if p5 + p6 >= MAX_CONV_SUM:
        return False
    if (OH * OW * OC) % 512:
        return False
    return True


def p36_plan(pidx, H, W, C, OC):
    """Row-chunk plan for p3/p6; pads H when L % 512 needs it (e.g. 480x360 p6).

    Returns dict(Hpad, chunks=[(r0,r1)], valid_rows=H//2, OH=Hpad//2).
    """
    if _p36_ok(H, W, C, OC) and H % 2 == 0:
        return dict(Hpad=H, chunks=[(0, H)], valid_rows=H // 2, OH=H // 2)
    OW = W // 2
    # OH must be a multiple of m so OH*OW*OC % 512 == 0
    import math
    m = 512 // math.gcd(512, OW * OC)
    per_oh = C * _align(OW, 16) * 2 + _align(OW * OC * 2, 512)
    max_oh = (MAX_CONV_SUM - 1) // per_oh
    max_oh = min(max_oh, MAX_OUTER // OW)
    max_oh = (max_oh // m) * m
    if max_oh < m:
        raise SystemExit("p36_plan: no valid chunk OH (W=%d C=%d OC=%d per_oh=%d)"
                         % (W, C, OC, per_oh))
    unit = 2 * m  # rows per OH unit
    Hpad = (H + unit - 1) // unit * unit
    max_rows = 2 * max_oh
    n = (Hpad + max_rows - 1) // max_rows
    units = Hpad // unit
    base_u, rem = units // n, units % n
    chunks = []
    r0 = 0
    for i in range(n):
        u = base_u + (1 if i < rem else 0)
        rows = u * unit
        chunks.append((r0, r0 + rows))
        r0 += rows
    for r0, r1 in chunks:
        if not _p36_ok(r1 - r0, W, C, OC):
            raise SystemExit("p36_plan: bad chunk (%d,%d) for Hpad=%d W=%d" % (r0, r1, Hpad, W))
    return dict(Hpad=Hpad, chunks=chunks, valid_rows=H // 2, OH=Hpad // 2)


def p36_chunks(pidx, h, w, c, oc):
    return P36E.row_chunks(h, w, c, oc)


def plan_pass_chunks(pidx, shapes, model=None):
    """Static chunk plan for pass pidx (returns dict description)."""
    model = model or MODEL
    if pidx == 0:
        h, w, _ = shapes[0]
        xh, xw = shapes[0][0] * 2, shapes[0][1] * 2
        return dict(kind="p0", rows=P0E.row_chunks(xh, xw), n=len(P0E.row_chunks(xh, xw)))
    if pidx in (3, 6):
        params = P36E.pass_params(pidx)
        h, w, c = shapes[pidx - 1]
        pl = p36_plan(pidx, h, w, c, params["OC"])
        return dict(kind="p36", rows=pl["chunks"], n=len(pl["chunks"]),
                    OC=params["OC"], Hpad=pl["Hpad"])
    if pidx in BODY_PASSES:
        h, w, c = shapes[pidx - 1]
        rows = body_chunks(pidx, h, w, c, model)
        return dict(kind="body", rows=rows, n=len(rows))
    if pidx in CT_PASSES:
        h, w, c = shapes[pidx - 1]
        pl = ct2d_plan(pidx, h, w, c, model)
        return dict(kind="ct2d", rows=pl["rows"], cols=pl["cols"], n=pl["n"],
                    cout=pl["cout"], OC=pl["OC"])
    raise ValueError("bad pass %d" % pidx)


# ---------------------------------------------------------------------------
# chain-mode pass builders (append sub-IR to base; return canonical out name)
# ---------------------------------------------------------------------------
def _add_p0(base, cur, x_dummy, model, prefix):
    p0 = model["passes"][0]
    l0 = p0["layers"][0]
    w = R.load_conv_weight(l0["weights"], FSR4)
    b = R.load_bias(l0, FSR4)
    ir, chunks = P0E.build_ir(x_dummy, w, b, routes=("primary",))
    H, W, _ = x_dummy.shape
    H2, W2 = H // 2, W // 2
    nch = len(chunks)
    if nch == 1:
        _rewire(ir, "x", cur)
        new_ir, mp = _prefixed_ir(ir, prefix, external={cur})
        out = mp[chunks[0]["y32"]]
        base["inputs"] += new_ir["inputs"]
        base["nodes"] += new_ir["nodes"]
        return out
    drop = {ch["prefix"] + "x" for ch in chunks}
    new_ir, mp = _prefixed_ir(ir, prefix, drop_inputs=drop)
    pre = []
    for ci, ch in enumerate(chunks):
        pfx = ch["prefix"]
        Hc = ch["r1"] - ch["r0"]
        pre.append(_copy2d(cur, mp[pfx + "x"], "f16",
                           src_off=ch["r0"] * W * 7, dst_off=0,
                           rows=Hc, copy=W * 7, src_row=W * 7, dst_row=W * 7))
    out = prefix + "_out"
    post = []
    for ch in chunks:
        H2c = ch["H2"]
        post.append(_copy2d(mp[ch["y32"]], out, "u8",
                            src_off=0, dst_off=(ch["r0"] // 2) * W2 * 16,
                            rows=H2c, copy=W2 * 16, src_row=W2 * 16,
                            dst_row=W2 * 16, out_bytes=H2 * W2 * 16))
    base["inputs"] += new_ir["inputs"]
    base["nodes"] += pre + new_ir["nodes"] + post
    return out


def _add_p36(base, pidx, cur, x_dummy, model, prefix):
    params = P36E.pass_params(pidx)
    H, W, C = x_dummy.shape
    OC = params["OC"]
    OH_valid, OW = H // 2, W // 2
    pl = p36_plan(pidx, H, W, C, OC)
    chunks = pl["chunks"]
    Hpad = pl["Hpad"]
    xd = (np.zeros((Hpad, W, C), dtype=np.int8) if Hpad != H else x_dummy)
    single = (len(chunks) == 1 and Hpad == H)
    ir, meta = P36E.build_ir(xd, pidx, params,
                             chunk_override=None if single else chunks)
    if single:
        _rewire(ir, "x", cur)
        new_ir, mp = _prefixed_ir(ir, prefix, external={cur})
        out = mp[meta[0]["y"]]
        base["inputs"] += new_ir["inputs"]
        base["nodes"] += new_ir["nodes"]
        return out
    # chunk_override path: meta entries carry pfx "c%d_" (or "" if one chunk)
    drop = {ch["x"] for ch in meta}
    new_ir, mp = _prefixed_ir(ir, prefix, drop_inputs=drop)
    pre = []
    for ch in meta:
        r0, r1 = ch["r0"], ch["r1"]
        v1 = min(r1, H)
        if v1 > r0:
            pre.append(_copy2d(cur, mp[ch["x"]], "u8",
                               src_off=r0 * W * C, dst_off=0,
                               rows=v1 - r0, copy=W * C, src_row=W * C,
                               dst_row=W * C))
    out = prefix + "_out"
    post = []
    for ch in meta:
        r0, r1 = ch["r0"], ch["r1"]
        o0, o1 = r0 // 2, min(r1 // 2, OH_valid)
        if o1 <= o0:
            continue
        post.append(_copy2d(mp[ch["y"]], out, "u8",
                            src_off=(o0 - r0 // 2) * OW * OC,
                            dst_off=o0 * OW * OC,
                            rows=o1 - o0, copy=OW * OC, src_row=OW * OC,
                            dst_row=OW * OC, out_bytes=OH_valid * OW * OC))
    base["inputs"] += new_ir["inputs"]
    base["nodes"] += pre + new_ir["nodes"] + post
    return out


def _add_body(base, pidx, cur, x_dummy, model, prefix):
    h, w, c = x_dummy.shape
    model, op = body_model_for(model, pidx)
    row_chunks = body_chunks(pidx, h, w, c, model)
    if len(row_chunks) == 1:
        ir, osh = BE.build_body_ir(model, pidx, x_dummy)
        _rewire(ir, "x", cur)
        new_ir, mp = _prefixed_ir(ir, prefix, external={cur})
        outs = new_ir["outputs"]
        if len(outs) != 1:
            raise ValueError("pass %d body returned %d outputs" % (pidx, len(outs)))
        base["inputs"] += new_ir["inputs"]
        base["nodes"] += new_ir["nodes"]
        return outs[0]
    if op == "convnext_block":
        ir, osh, chunks = BE.build_cnb_chunked_ir(model, pidx, x_dummy, row_chunks)
    else:
        ir, osh, chunks = BE.build_fnb_chunked_ir(model, pidx, x_dummy, row_chunks)
    Hout, Wout, Cout = osh
    drop = set()
    for r0, r1 in chunks:
        drop.add("xp%d" % r0)
        drop.add("xc%d" % r0)
    new_ir, mp = _prefixed_ir(ir, prefix, drop_inputs=drop)
    pre = _row_chunk_input_nodes(mp, chunks, cur, h, w, c)
    out = prefix + "_out"
    post = []
    for i, (r0, r1) in enumerate(chunks):
        hc = r1 - r0
        post.append(_copy2d(mp[ir["outputs"][i]], out, "u8",
                            src_off=0, dst_off=r0 * w * Cout,
                            rows=hc, copy=w * Cout, src_row=w * Cout,
                            dst_row=w * Cout, out_bytes=Hout * Wout * Cout))
    base["inputs"] += new_ir["inputs"]
    base["nodes"] += pre + new_ir["nodes"] + post
    return out


def _add_ct2d(base, pidx, cur, skip, body_dummy, model, prefix):
    H2, W2, C = body_dummy.shape
    pl = ct2d_plan(pidx, H2, W2, C, model)
    cout, OC = pl["cout"], pl["OC"]
    max_col = _ct2d_max_col(OC)
    rows, cols = pl["rows"], pl["cols"]
    is_f16 = model["passes"][pidx]["op"] == "convnext_block_ct2d"
    out_dtype = "f16" if is_f16 else "u8"
    itemsize = 2 if is_f16 else 1
    Hout, Wout, Cout = 2 * H2, 2 * W2, cout
    single_all = len(rows) == 1 and len(cols) == 1
    out = prefix + "_out" if not single_all else None
    pre, mid, post = [], [], []
    for ri, (r0, r1) in enumerate(rows):
        hc = r1 - r0
        pe = prefix if len(rows) == 1 else "%s_r%d" % (prefix, ri)
        body_d = np.zeros((hc, W2, C), dtype=np.int8)
        skip_d = (np.zeros((2 * hc, 2 * W2, cout), dtype=np.int8)
                  if skip is not None else None)
        ir, meta = CTE.build_ct2d_ir(pidx, body_d, skip_d, base=FSR4,
                                     chunked=(len(cols) > 1), max_col=max_col)
        ncol = len(meta["chunks"])
        drop = {"body"}
        skip_names = []
        if skip is not None:
            for ci in range(ncol):
                tag = "c%d_" % ci if ncol > 1 else ""
                skip_names.append(tag + "skip")
            drop |= set(skip_names)
        new_ir, mp = _prefixed_ir(ir, pe, drop_inputs=drop)
        pre.append(_copy2d(cur, mp["body"], "u8",
                           src_off=r0 * W2 * C, dst_off=0,
                           rows=hc, copy=W2 * C, src_row=W2 * C, dst_row=W2 * C))
        if skip is not None:
            for ci, cn in enumerate(meta["chunks"]):
                Wc = cn["Wc"]
                x0 = cn["x0"]
                pre.append(_copy2d(
                    skip, mp[skip_names[ci]], "u8",
                    src_off=(2 * r0 * 2 * W2 + 2 * x0) * cout, dst_off=0,
                    rows=2 * hc, copy=2 * Wc * cout,
                    src_row=2 * W2 * cout, dst_row=2 * Wc * cout))
        if single_all:
            out = mp[meta["chunks"][0]["name"]]
        else:
            for cn in meta["chunks"]:
                Wc = cn["Wc"]
                x0 = cn["x0"]
                post.append(_copy2d(
                    mp[cn["name"]], out, out_dtype,
                    src_off=0,
                    dst_off=(2 * r0 * 2 * W2 + 2 * x0) * cout,
                    rows=2 * hc, copy=2 * Wc * cout,
                    src_row=2 * Wc * cout, dst_row=2 * W2 * cout,
                    out_bytes=Hout * Wout * Cout * itemsize))
        mid += new_ir["nodes"]
        base["inputs"] += new_ir["inputs"]
    base["nodes"] += pre + mid + post
    return out


# ---------------------------------------------------------------------------
# chain builder
# ---------------------------------------------------------------------------
def build_chain_ir(x, model=None, outputs="all", verbose=False):
    """Build ONE kgraph IR for the 14-pass fast chain.

    x: float16 (H,W,7).  Returns (ir, pass_outs, shapes).
    """
    model = model or MODEL
    x = np.ascontiguousarray(x.astype(np.float16))
    H, W, _ = x.shape
    if H % 8 or W % 8:
        raise ValueError("H/W must be divisible by 8 (got %dx%d)" % (H, W))
    shapes = pass_shapes(H, W)
    base = {"inputs": [{"name": "x", "bytes": int(x.nbytes),
                        "init": "hex:" + x.tobytes().hex()}],
            "nodes": [], "outputs": []}
    pass_outs = {}
    cur = "x"
    for pidx in PASSES:
        prefix = "p%02d" % pidx
        t0 = time.time()
        if pidx == 0:
            cur = _add_p0(base, cur, x, model, prefix)
        elif pidx in (3, 6):
            xd = np.zeros(shapes[pidx - 1], dtype=np.int8)
            cur = _add_p36(base, pidx, cur, xd, model, prefix)
        elif pidx in BODY_PASSES:
            xd = np.zeros(shapes[pidx - 1], dtype=np.int8)
            cur = _add_body(base, pidx, cur, xd, model, prefix)
        elif pidx in CT_PASSES:
            skip = pass_outs[5] if pidx == 9 else (pass_outs[2] if pidx == 11 else None)
            xd = np.zeros(shapes[pidx - 1], dtype=np.int8)
            mb, _ = body_model_for(model, pidx)
            body = _add_body(base, pidx, cur, xd, mb, prefix + "b")
            cur = _add_ct2d(base, pidx, body, skip, xd, model, prefix)
        else:
            raise ValueError("bad pass %d" % pidx)
        pass_outs[pidx] = cur
        if verbose:
            print("[build] p%02d out=%s nodes=%d inputs=%d t=%.2fs"
                  % (pidx, cur, len(base["nodes"]), len(base["inputs"]),
                     time.time() - t0), flush=True)
    if outputs == "all":
        base["outputs"] = [pass_outs[i] for i in PASSES]
    elif outputs == "final":
        base["outputs"] = [pass_outs[13]]
    elif isinstance(outputs, (list, tuple)):
        base["outputs"] = [pass_outs[i] for i in outputs]
    else:
        raise ValueError("outputs=%r" % (outputs,))
    return base, pass_outs, shapes


def build_chain_split_ir(x, model=None, split_after=9):
    """Split the 14-pass fast chain at a pass boundary into two kgraph IRs.

    Rationale (notes/xmnpu-fsr402-fast.md section 9): a single kgraph for
    480x360 (compiled 11020 nodes) makes libxnumd's midaGraphInstantiate fail
    once the graph exceeds ~7.1k nodes / ~1.62 MB of kernel-arg bytes.  Each
    plan below stays under the limit (A: p00..p09, B: p10..p13).

    Returns dict with keys:
      A, B:      kgraph IRs (A embeds x as hex input; B's external inputs are
                 named b_pNN with init "in", to be fed from A's out-files)
      A_cross:   {pass_idx: buffer_name} A pass outputs consumed by B
      B_ext:     {buffer_name_in_B: pass_idx}
      final:     buffer name of the p13 output in B
      shapes, pass_outs
    """
    model = model or MODEL
    x = np.ascontiguousarray(x.astype(np.float16))
    H, W, _ = x.shape
    if H % 8 or W % 8:
        raise ValueError("H/W must be divisible by 8 (got %dx%d)" % (H, W))
    shapes = pass_shapes(H, W)
    baseA = {"inputs": [{"name": "x", "bytes": int(x.nbytes),
                         "init": "hex:" + x.tobytes().hex()}],
             "nodes": [], "outputs": []}
    outsA = {}
    cur = "x"
    for pidx in PASSES:
        if pidx > split_after:
            break
        prefix = "p%02d" % pidx
        if pidx == 0:
            cur = _add_p0(baseA, cur, x, model, prefix)
        elif pidx in (3, 6):
            xd = np.zeros(shapes[pidx - 1], dtype=np.int8)
            cur = _add_p36(baseA, pidx, cur, xd, model, prefix)
        elif pidx in BODY_PASSES:
            xd = np.zeros(shapes[pidx - 1], dtype=np.int8)
            cur = _add_body(baseA, pidx, cur, xd, model, prefix)
        elif pidx in CT_PASSES:
            skip = outsA[5] if pidx == 9 else (outsA[2] if pidx == 11 else None)
            xd = np.zeros(shapes[pidx - 1], dtype=np.int8)
            mb, _ = body_model_for(model, pidx)
            body = _add_body(baseA, pidx, cur, xd, mb, prefix + "b")
            cur = _add_ct2d(baseA, pidx, body, skip, xd, model, prefix)
        else:
            raise ValueError("bad pass %d" % pidx)
        outsA[pidx] = cur

    # pass outputs of A consumed by passes > split_after
    ext_idx = {split_after}
    for pidx in PASSES:
        if pidx <= split_after or pidx not in CT_PASSES:
            continue
        skip_idx = 5 if pidx == 9 else (2 if pidx == 11 else None)
        if skip_idx is not None and skip_idx <= split_after:
            ext_idx.add(skip_idx)
    baseB = {"inputs": [], "nodes": [], "outputs": []}
    B_ext = {}
    B_outs = {}
    for e in sorted(ext_idx):
        nm = "b_p%02d" % e
        itemsize = 2 if pass_dtype(e) == np.float16 else 1
        nbytes = int(np.prod(shapes[e])) * itemsize
        baseB["inputs"].append({"name": nm, "bytes": nbytes, "init": "in"})
        B_ext[nm] = e
        B_outs[e] = nm
    cur = B_outs[split_after]
    for pidx in PASSES:
        if pidx <= split_after:
            continue
        prefix = "p%02d" % pidx
        if pidx in (3, 6):
            xd = np.zeros(shapes[pidx - 1], dtype=np.int8)
            cur = _add_p36(baseB, pidx, cur, xd, model, prefix)
        elif pidx in BODY_PASSES:
            xd = np.zeros(shapes[pidx - 1], dtype=np.int8)
            cur = _add_body(baseB, pidx, cur, xd, model, prefix)
        elif pidx in CT_PASSES:
            skip_idx = 5 if pidx == 9 else (2 if pidx == 11 else None)
            skip = None
            if skip_idx is not None:
                if skip_idx not in B_outs:
                    raise ValueError("skip pass %d unavailable in part B" % skip_idx)
                skip = B_outs[skip_idx]
            xd = np.zeros(shapes[pidx - 1], dtype=np.int8)
            mb, _ = body_model_for(model, pidx)
            body = _add_body(baseB, pidx, cur, xd, mb, prefix + "b")
            cur = _add_ct2d(baseB, pidx, body, skip, xd, model, prefix)
        else:
            raise ValueError("bad pass %d" % pidx)
        B_outs[pidx] = cur
    baseA["outputs"] = [outsA[split_after]]
    baseB["outputs"] = [B_outs[13]]
    return dict(A=baseA, B=baseB,
                A_cross={e: outsA[e] for e in sorted(ext_idx)},
                B_ext=B_ext, final=B_outs[13], shapes=shapes,
                pass_outs={**outsA, **B_outs})


# ---------------------------------------------------------------------------
# cases / references / metrics
# ---------------------------------------------------------------------------
def load_case(shape_name, seed=None):
    if shape_name not in SHAPES:
        raise SystemExit("unknown shape %r (have %r)" % (shape_name, sorted(SHAPES)))
    z = np.load(SHAPES[shape_name]["npz"])
    x = z["input"]
    exact = {i: z["pass%02d" % i] for i in range(14)}
    return dict(x=x, exact=exact, npz=SHAPES[shape_name]["npz"],
                w=int(x.shape[1]), h=int(x.shape[0]))


def pass_dtype(pidx):
    return np.float16 if pidx == 13 else np.int8


def slice_env(env, name, shape, dtype):
    n = int(np.prod(shape))
    raw = env[name]
    nb = n * (2 if dtype == np.dtype(np.float16) else 1)
    if isinstance(raw, np.ndarray):
        buf = raw[:nb].tobytes()
    else:
        buf = bytes(raw)[:nb]
    return np.frombuffer(buf, dtype=(np.dtype(dtype))).reshape(shape).copy()


def _fnv64(data):
    h = 1469598103934665603
    for b in data:
        h = ((h ^ b) * 1099511628211) & 0xFFFFFFFFFFFFFFFF
    return "%016x" % h


def _stats(ir, comp):
    bufs = comp.get("bufs", {})
    by_op = Counter(n["op"] for n in ir["nodes"])
    hex_in = [it for it in ir.get("inputs", []) if str(it.get("init", "")).startswith("hex:")]
    return {
        "nodes": len(ir["nodes"]),
        "compiled_nodes": len(comp.get("nodes", [])),
        "inputs": len(ir["inputs"]),
        "hex_inputs": len(hex_in),
        "hex_input_bytes": sum(int(it.get("bytes", 0)) for it in hex_in),
        "outputs": len(ir["outputs"]),
        "buffers": len(bufs),
        "buffer_bytes": sum(int(v["size"]) for v in bufs.values()),
        "max_buffer_bytes": max((int(v["size"]) for v in bufs.values()), default=0),
        "plan_bytes": len(comp.get("plan", "")),
        "aliases": len(comp.get("aliases", {})),
        "ops": dict(sorted(by_op.items())),
        "elem_elf": comp.get("elem_elf"),
    }


def run_local(shape_name, model=None, compare_ap=True, verbose=True, save=True):
    model = model or MODEL
    t0 = time.time()
    case = load_case(shape_name)
    x = case["x"]
    exact = case["exact"]
    ir, pass_outs, shapes = build_chain_ir(x, model, outputs="all", verbose=verbose)
    t_build = time.time() - t0
    t1 = time.time()
    comp = GC.compile_graph(ir)
    t_compile = time.time() - t1
    t2 = time.time()
    env = GC.interpret(ir, comp)
    t_interp = time.time() - t2
    st = _stats(ir, comp)
    rows = {}
    for pidx in PASSES:
        dt = pass_dtype(pidx)
        got = slice_env(env, pass_outs[pidx], shapes[pidx], dt)
        ref = exact[pidx]
        if dt == np.float16:
            m = AP.metrics_f16(got, ref, peak=None, compact=False)
        else:
            m = AP.metrics_int8(got, ref, compact=True)
        row = {"out": pass_outs[pidx], "shape": list(shapes[pidx]), "dtype": str(np.dtype(dt)),
               "mismatch": m.get("mismatch", m.get("value_mismatch")),
               "total": int(got.size), "max_abs": m.get("max_abs_lsb", m.get("max_abs")),
               "fnv64": _fnv64(got.tobytes())}
        if "psnr_db" in m:
            row["psnr_db"] = m["psnr_db"]
        rows["p%02d" % pidx] = row
        if verbose:
            print("[local %s] p%02d %-7s mism=%-7s/%-7d max=%-4s fnv=%s"
                  % (shape_name, pidx, "f16" if dt == np.float16 else "i8",
                     row["mismatch"], row["total"], row["max_abs"], row["fnv64"]), flush=True)
    final = slice_env(env, pass_outs[13], shapes[13], np.float16)
    peak = float(np.abs(exact[13].astype(np.float32)).max())
    fm = AP.metrics_f16(final, exact[13], peak=peak, compact=False)
    rec = {
        "shape": shape_name, "w": case["w"], "h": case["h"],
        "ok": True,
        "elapsed_s": round(time.time() - t0, 2),
        "times": {"build": round(t_build, 2), "compile": round(t_compile, 2),
                  "interpret": round(t_interp, 2)},
        "stats": st,
        "chunks": {("p%02d" % i): plan_pass_chunks(i, shapes, model)["n"] for i in PASSES},
        "passes": rows,
        "final": {
            "mismatch": fm["value_mismatch"], "total": fm["elements"],
            "mismatch_pct": fm["value_mismatch_pct"],
            "bit_mismatch": fm.get("bit_mismatch"),
            "max_abs": fm["max_abs"], "mae": fm["mae"], "rmse": fm["rmse"],
            "peak": fm["peak"], "psnr_db": fm["psnr_db"],
            "fnv64": _fnv64(final.tobytes()),
        },
    }
    if compare_ap:
        t3 = time.time()
        ap_res, _ = AP.run_chain(model, FSR4, x, variant="primary")
        t_ap = time.time() - t3
        ap_rows = {}
        for pidx in PASSES:
            dt = pass_dtype(pidx)
            got = slice_env(env, pass_outs[pidx], shapes[pidx], dt)
            ref = ap_res[pidx]
            if dt == np.float16:
                m = AP.metrics_f16(got, ref, peak=None, compact=True)
            else:
                m = AP.metrics_int8(got, ref, compact=True)
            mm = m.get("mismatch", m.get("value_mismatch"))
            ap_rows["p%02d" % pidx] = {"mismatch": mm, "total": int(got.size),
                                       "max_abs": m.get("max_abs_lsb", m.get("max_abs"))}
            if verbose and mm:
                print("[vs AP primary %s] p%02d MISMATCH %d/%d max=%s"
                      % (shape_name, pidx, mm, got.size,
                         m.get("max_abs_lsb", m.get("max_abs"))))
        rec["vs_ap_primary"] = ap_rows
        rec["ap_chain_s"] = round(t_ap, 2)
        rec["ap_primary_final_psnr_db"] = AP.metrics_f16(
            ap_res[13], exact[13], peak=peak, compact=False).get("psnr_db")
        if verbose:
            print("[local %s] AP-primary vs npz p13 psnr=%s; chain vs AP primary: %s"
                  % (shape_name, rec["ap_primary_final_psnr_db"],
                     "ALL 0" if all(v["mismatch"] == 0 for v in ap_rows.values())
                     else {k: v["mismatch"] for k, v in ap_rows.items() if v["mismatch"]}))
    if verbose:
        print("[local %s] final mism=%d/%d psnr=%s dB nodes=%d bufs=%d plan=%.2fMB "
              "build=%.1fs compile=%.1fs interp=%.1fs"
              % (shape_name, rec["final"]["mismatch"], rec["final"]["total"],
                 rec["final"]["psnr_db"], st["nodes"], st["buffers"],
                 st["plan_bytes"] / 1e6, t_build, t_compile, t_interp))
    if save:
        os.makedirs(ART_DIR, exist_ok=True)
        path = os.path.join(ART_DIR, "results_%s.json" % shape_name)
        with open(path, "w") as f:
            json.dump(rec, f, indent=1, ensure_ascii=False)
        if verbose:
            print("[local %s] wrote %s" % (shape_name, os.path.relpath(path, WS)))
    return rec


# ---------------------------------------------------------------------------
# 1080p static estimate
# ---------------------------------------------------------------------------
def estimate_shape(shape_name="1080p", W=1920, H=1080, verbose=True):
    """Static chunk/node/plan-size estimate for a large shape (default 1080p).

    Uses the measured per-chunk coefficients from results_480x360.json when
    available; otherwise reports geometry only.
    """
    shapes = pass_shapes(H, W)
    plan = {i: plan_pass_chunks(i, shapes, MODEL) for i in PASSES}
    ref_coef = None
    ref_path = os.path.join(ART_DIR, "results_480x360.json")
    if os.path.exists(ref_path):
        rec_ref = json.load(open(ref_path))
        nref = {i: plan_pass_chunks(i, pass_shapes(rec_ref["h"], rec_ref["w"]), MODEL)["n"]
                for i in PASSES}
        ref_coef = {"rec": rec_ref, "nref": nref}
    rows = {}
    tot_nodes = 0
    tot_plan = 0
    tot_buf = 0
    for i in PASSES:
        pl = plan[i]
        row = {"kind": pl["kind"], "chunks": pl["n"]}
        if pl["kind"] == "ct2d":
            row["row_chunks"] = len(pl["rows"])
            row["col_chunks"] = len(pl["cols"])
        if ref_coef is not None:
            st = ref_coef["rec"]["stats"]
            pst = ref_coef["rec"]["passes"]["p%02d" % i]
            nref = max(1, ref_coef["nref"][i])
            # measured at 480x360: per-pass nodes = pst? stats are whole-graph;
            # use default single-graph stats only for total; per-pass only chunk counts
            row["ref_chunks"] = ref_coef["nref"][i]
        if pl["kind"] == "ct2d":
            row["note"] = ("p9/p11/p13 via approx CT2D (stock f16 conv OC=%d); "
                           "row chunks needed once conv p5+p6 >= 512KiB" % pl["OC"])
        rows["p%02d" % i] = row
        tot_nodes += pl["n"]
    est = {
        "shape": shape_name, "w": W, "h": H,
        "pass_shapes": {("p%02d" % i): list(shapes[i]) for i in PASSES},
        "chunks": {("p%02d" % i): plan[i]["n"] for i in PASSES},
        "detail": rows,
        "total_chunk_draws": tot_nodes,
        "notes": [
            "1080p fast chain is NOT built as a plan here (offline static estimate only).",
            "Every row chunk carries per-chunk tiled f32 bias/mvec hex constants; "
            "at 1080p the tiled constants dominate plan size (could exceed 1 GB).",
            "Execution plan for 1080p: per-pass repeated launch of <=~50MB-chunk plans "
            "or device-side tiled-constant generation (not yet implemented).",
        ],
    }
    if verbose:
        print("== fast chain static estimate %s (%dx%d) ==" % (shape_name, W, H))
        for i in PASSES:
            pl = plan[i]
            extra = ""
            if pl["kind"] == "ct2d":
                extra = " (rows=%d cols=%d cout=%d OC=%d)" % (
                    len(pl["rows"]), len(pl["cols"]), pl["cout"], pl["OC"])
            print("  p%02d %-5s chunks=%d%s" % (i, pl["kind"], pl["n"], extra))
        print("  total chunk draws = %d" % tot_nodes)
    os.makedirs(ART_DIR, exist_ok=True)
    with open(os.path.join(ART_DIR, "estimate_%s.json" % shape_name), "w") as f:
        json.dump(est, f, indent=1, ensure_ascii=False)
    return est


# ---------------------------------------------------------------------------
# device verify
# ---------------------------------------------------------------------------
def _adb(*a, check=True, timeout=300):
    r = subprocess.run([ADB, "-s", SERIAL, *a], capture_output=True, text=True,
                       timeout=timeout)
    if check and r.returncode != 0:
        print("ADB FAIL", a[:3], (r.stdout or "")[-300:], (r.stderr or "")[-300:])
        raise RuntimeError("adb %r failed rc=%d" % (a[:2], r.returncode))
    return r


def _elf_map(d):
    t = os.path.join(WS, "artifacts", "xmnpu", "tile", "elfs")
    return {
        "dense_cvt.elf": os.path.join(WS, "artifacts/xmnpu/kernels/dense_cvt.elf"),
        "elem.elf": os.path.join(WS, "artifacts/xmnpu/kernels/elem.elf"),
        "quant.elf": os.path.join(WS, "artifacts/xmnpu/quantraw/quant.elf"),
        "convSplitHW.elf": os.path.join(WS, "artifacts/xmnpu/conv_raw/conv_16x16_c16_oc16_3x3_f16.elf"),
        "elf30_gatherFloat.elf": os.path.join(WS, "artifacts/mac-analysis/kernels/elf30_gatherFloat.elf"),
        "demo_add_f16_add.elf": os.path.join(t, "demo_add_f16_add.elf"),
        "demo_add_f32_add.elf": os.path.join(t, "demo_add_f32_add.elf"),
        "demo_add_f16_mul.elf": os.path.join(t, "demo_add_f16_mul.elf"),
        "demo_add_f32_mul.elf": os.path.join(t, "demo_add_f32_mul.elf"),
        "demo_add_f16_copy.elf": os.path.join(t, "demo_add_f16_copy.elf"),
        "demo_add_u8_copy.elf": os.path.join(t, "demo_add_u8_copy.elf"),
        "demo_add_f32_copy.elf": os.path.join(t, "demo_add_f32_copy.elf"),
    }


def _emit_in_files(comp, d):
    out = []
    for name, b in comp["bufs"].items():
        init = str(b.get("init", ""))
        if init.startswith("hex:"):
            raw = bytes.fromhex(init[4:])
            size = int(b["size"])
            raw = raw[:size] + b"\x00" * max(0, size - len(raw))
            fn = name + ".bin"
            with open(os.path.join(d, fn), "wb") as f:
                f.write(raw)
            out.append((name, os.path.join(d, fn)))
    return out


def _compile_device(ir):
    """compile + GC.pack_arena (memory reuse in the plan text only).

    Logical buffers/interpretation are unchanged; comp["bufs"]/["nodes"] stay
    logical, only comp["plan"] is rewritten with __arena0/__zero0 subbufs.
    """
    comp = GC.compile_graph(ir)
    arena = None
    if hasattr(GC, "pack_arena"):
        GC.pack_arena(comp)
        a = comp.get("arena", {})
        arena = {k: a.get(k) for k in (
            "arena_size", "arena_orig_bytes", "arena_subbufs", "zero_size",
            "zero_subbufs", "kept_bytes", "unref_out")}
    return comp, arena


def _plan_elf_names(plan):
    names = set()
    for line in plan.splitlines():
        if line.startswith("node "):
            parts = line.split()
            if len(parts) > 2:
                names.add(parts[2])
    return names


def set_outputs_all(ir, pass_outs, only_final=False):
    ir = dict(ir)
    ir["outputs"] = [pass_outs[13]] if only_final else [pass_outs[i] for i in PASSES]
    return ir


def _verify_split_device(shape_name, model, x, exact, host_final, peak, shapes,
                         st_full, split_after, verbose=True, save=True):
    """Device verify via two kgraph plans (see build_chain_split_ir)."""
    t0 = time.time()
    parts = build_chain_split_ir(x, model, split_after=split_after)
    d = os.path.join(TMP, shape_name + "_split")
    os.makedirs(d, exist_ok=True)
    da, db = os.path.join(d, "A"), os.path.join(d, "B")
    os.makedirs(da, exist_ok=True)
    os.makedirs(db, exist_ok=True)
    compA, arenaA = _compile_device(parts["A"])
    compB, arenaB = _compile_device(parts["B"])
    stA, stB = _stats(parts["A"], compA), _stats(parts["B"], compB)
    if stA["compiled_nodes"] > 6800 or stB["compiled_nodes"] > 6800:
        raise SystemExit("split plan still too large (A=%d B=%d nodes); multi-plan "
                         "split required for this shape (see notes section 9)"
                         % (stA["compiled_nodes"], stB["compiled_nodes"]))
    for tag, comp, dd in (("A", compA, da), ("B", compB, db)):
        with open(os.path.join(dd, "plan.xkg"), "w") as f:
            f.write(comp["plan"])
        if comp.get("elem_elf"):
            GC.write_elem_elf(comp, dd)
    names = _plan_elf_names(compA["plan"]) | _plan_elf_names(compB["plan"])
    emap = _elf_map(d)
    for dd, comp in ((da, compA), (db, compB)):
        if comp.get("elem_elf"):
            emap[comp["elem_elf"]] = os.path.join(dd, comp["elem_elf"])
    missing = [n for n in sorted(names) if n not in emap or not os.path.exists(emap[n])]
    if missing:
        raise SystemExit("missing local ELF(s): %r" % missing)
    _adb("shell", "mkdir -p " + DEV_DIR, check=False)
    _adb("push", RUNNER, DEV_DIR + "/xmnpu_kgraph_run")
    _adb("shell", "chmod 755 " + DEV_DIR + "/xmnpu_kgraph_run", check=False)
    for n in sorted(names):
        _adb("push", emap[n], DEV_DIR + "/" + n)
    rem = DEV_DIR + "/" + shape_name
    _adb("shell", "mkdir -p %s/A %s/B" % (rem, rem), check=False)
    # ---- plan A: x -> p09_y, p02_y ----
    infilesA = _emit_in_files(compA, da)
    with tarfile.open(os.path.join(da, "inputs.tar"), "w") as tf:
        for n, fp in infilesA:
            tf.add(fp, arcname=n + ".bin")
    _adb("push", os.path.join(da, "plan.xkg"), rem + "/A/plan.xkg")
    _adb("push", os.path.join(da, "inputs.tar"), rem + "/A/inputs.tar")
    _adb("shell", 'su -c "cd %s/A && tar -xf inputs.tar && rm inputs.tar"' % rem,
         check=False)
    with open(os.path.join(da, "in_list.txt"), "w") as f:
        for n, fp in infilesA:
            f.write("%s %s.bin\n" % (n, n))
    cross = parts["A_cross"]
    with open(os.path.join(da, "out_list.txt"), "w") as f:
        for e in sorted(cross):
            f.write("%s cross_p%02d.bin\n" % (cross[e], e))
    _adb("push", os.path.join(da, "in_list.txt"), rem + "/A/in_list.txt")
    _adb("push", os.path.join(da, "out_list.txt"), rem + "/A/out_list.txt")
    extraA = (" --split-nodes 3000 --no-inspect"
              if stA["compiled_nodes"] > 4096 else "")
    shA = ('su -c "{ flock -x 0; cd %s/A && '
           'LD_LIBRARY_PATH=/data/local/tmp/fsr4_npu:/vendor/lib64:/system/lib64 '
           'timeout 600 ../../xmnpu_kgraph_run --plan plan.xkg --elf-dir ../.. '
           '--in-list in_list.txt --out-list out_list.txt%s; } 0< %s"'
           % (rem, extraA, DEV_LOCK))
    t1 = time.time()
    rA = _adb("shell", shA, check=False, timeout=900)
    logA = (rA.stdout or "") + (rA.stderr or "")
    with open(os.path.join(da, "device.log"), "w") as f:
        f.write(logA)
    if "DeviceSync=0" not in logA:
        rec = {"shape": shape_name, "error": "plan A failed", "log_tail": logA[-1500:]}
        if verbose:
            print("[device %s] split A failed; log tail: %s" % (shape_name, logA[-500:]))
        if save:
            os.makedirs(ART_DIR, exist_ok=True)
            with open(os.path.join(ART_DIR, "verify_%s.json" % shape_name), "w") as f:
                json.dump(rec, f, indent=1, ensure_ascii=False)
        return rec
    for e in sorted(cross):
        _adb("pull", rem + "/A/cross_p%02d.bin" % e, os.path.join(db, "b_p%02d.bin" % e))
    # ---- plan B: p09_y+p02_y -> p13 ----
    infilesB = _emit_in_files(compB, db)
    with tarfile.open(os.path.join(db, "inputs.tar"), "w") as tf:
        for n, fp in infilesB:
            tf.add(fp, arcname=n + ".bin")
    _adb("push", os.path.join(db, "plan.xkg"), rem + "/B/plan.xkg")
    _adb("push", os.path.join(db, "inputs.tar"), rem + "/B/inputs.tar")
    _adb("shell", 'su -c "cd %s/B && tar -xf inputs.tar && rm inputs.tar"' % rem,
         check=False)
    with open(os.path.join(db, "in_list.txt"), "w") as f:
        for n, fp in infilesB:
            f.write("%s %s.bin\n" % (n, n))
        for nm, e in sorted(parts["B_ext"].items(), key=lambda kv: kv[1]):
            _adb("push", os.path.join(db, "b_p%02d.bin" % e), rem + "/B/b_p%02d.bin" % e)
            f.write("%s b_p%02d.bin\n" % (nm, e))
    with open(os.path.join(db, "out_list.txt"), "w") as f:
        f.write("%s out_p13.bin\n" % parts["final"])
    _adb("push", os.path.join(db, "in_list.txt"), rem + "/B/in_list.txt")
    _adb("push", os.path.join(db, "out_list.txt"), rem + "/B/out_list.txt")
    extraB = (" --split-nodes 3000 --no-inspect"
              if stB["compiled_nodes"] > 4096 else "")
    shB = ('su -c "{ flock -x 0; cd %s/B && '
           'LD_LIBRARY_PATH=/data/local/tmp/fsr4_npu:/vendor/lib64:/system/lib64 '
           'timeout 600 ../../xmnpu_kgraph_run --plan plan.xkg --elf-dir ../.. '
           '--in-list in_list.txt --out-list out_list.txt%s; } 0< %s"'
           % (rem, extraB, DEV_LOCK))
    rB = _adb("shell", shB, check=False, timeout=900)
    logB = (rB.stdout or "") + (rB.stderr or "")
    device_s = round(time.time() - t1, 2)
    with open(os.path.join(db, "device.log"), "w") as f:
        f.write(logB)
    dest = os.path.join(d, "out_p13.bin")
    _adb("pull", rem + "/B/out_p13.bin", dest, check=False)
    rec = {"shape": shape_name, "split_after": split_after,
           "nodes": st_full["nodes"],
           "plan_bytes": stA["plan_bytes"] + stB["plan_bytes"],
           "parts": {"A": stA, "B": stB},
           "arena": {"A": arenaA, "B": arenaB},
           "elfs": sorted(names), "device_s": device_s}
    log = logA + "\n--- B ---\n" + logB
    if os.path.exists(dest):
        raw = open(dest, "rb").read()
        dev = np.frombuffer(raw[:exact[13].nbytes], dtype=np.float16).reshape(exact[13].shape)
        got_host = host_final.reshape(-1).view(np.uint16)
        got_dev = dev.reshape(-1).view(np.uint16)
        a_dev = np.frombuffer(raw[:exact[13].nbytes], dtype=np.uint8)
        a_host = np.frombuffer(host_final.tobytes(), dtype=np.uint8)
        fm = AP.metrics_f16(dev, exact[13], peak=peak, compact=False)
        hm = AP.metrics_f16(host_final, exact[13], peak=peak, compact=False)
        rec.update({
            "device_vs_host_u16_mismatch": int((got_dev != got_host).sum()),
            "device_vs_host_bytes_mismatch": int((a_dev != a_host).sum()),
            "final": fm, "host_final": hm,
        })
        fm_ok = (abs(fm["psnr_db"] - hm["psnr_db"]) <= 1.0
                 and abs(fm["value_mismatch"] - hm["value_mismatch"])
                 <= max(64, int(0.05 * hm["elements"])))
        rec["host_match_ok"] = fm_ok
        rec["device_sync_ok"] = ("DeviceSync=0" in logA) and ("DeviceSync=0" in logB)
        if verbose:
            print("[device %s split@%d] A nodes=%d B nodes=%d dev_vs_host=%d bytes "
                  "(%d u16), final mismatch=%d/%d max=%s psnr=%.1f dB (host: %d/%d "
                  "psnr=%.1f dB) (%.1fs) ok=%s"
                  % (shape_name, split_after, stA["compiled_nodes"],
                     stB["compiled_nodes"],
                     rec["device_vs_host_bytes_mismatch"],
                     rec["device_vs_host_u16_mismatch"], fm["value_mismatch"],
                     fm["elements"], fm["max_abs"], fm["psnr_db"],
                     hm["value_mismatch"], hm["elements"], hm["psnr_db"],
                     device_s, fm_ok and rec["device_sync_ok"]))
    else:
        rec["error"] = "device output missing"
        if verbose:
            print("[device %s] missing split output; log tail: %s" % (shape_name, log[-500:]))
    rec["log_tail"] = log[-1500:]
    rec["ok"] = bool(rec.get("host_match_ok") and rec.get("device_sync_ok")
                     and rec.get("final", {}).get("value_mismatch") is not None)
    if save:
        os.makedirs(ART_DIR, exist_ok=True)
        with open(os.path.join(ART_DIR, "verify_%s.json" % shape_name), "w") as f:
            json.dump(rec, f, indent=1, ensure_ascii=False)
    return rec


def verify_device(shape_name="64x40", model=None, verbose=True, save=True,
                  split_after=None):
    model = model or MODEL
    t0 = time.time()
    case = load_case(shape_name)
    x = case["x"]
    exact = case["exact"]
    ir, pass_outs, shapes = build_chain_ir(x, model, outputs="final", verbose=False)
    comp, arena = _compile_device(ir)
    st = _stats(ir, comp)
    host_env = GC.interpret(ir, comp)
    host_final = slice_env(host_env, pass_outs[13], shapes[13], np.float16)
    peak = float(np.abs(exact[13].astype(np.float32)).max())
    if split_after is None and shape_name == "480x360":
        split_after = 9
    if split_after is not None:
        return _verify_split_device(shape_name, model, x, exact, host_final, peak,
                                    shapes, st, split_after, verbose=verbose, save=save)
    d = os.path.join(TMP, shape_name)
    os.makedirs(d, exist_ok=True)
    plan_path = os.path.join(d, "plan.xkg")
    with open(plan_path, "w") as f:
        f.write(comp["plan"])
    if comp.get("elem_elf"):
        GC.write_elem_elf(comp, d)
    names = _plan_elf_names(comp["plan"])
    emap = _elf_map(d)
    if comp.get("elem_elf"):
        emap[comp["elem_elf"]] = os.path.join(d, comp["elem_elf"])
    missing = [n for n in sorted(names) if n not in emap or not os.path.exists(emap[n])]
    if missing:
        raise SystemExit("missing local ELF(s): %r" % missing)
    _adb("shell", "mkdir -p " + DEV_DIR, check=False)
    _adb("push", RUNNER, DEV_DIR + "/xmnpu_kgraph_run")
    _adb("shell", "chmod 755 " + DEV_DIR + "/xmnpu_kgraph_run", check=False)
    for n in sorted(names):
        _adb("push", emap[n], DEV_DIR + "/" + n)
    infiles = _emit_in_files(comp, d)
    rem = DEV_DIR + "/" + shape_name
    _adb("shell", "mkdir -p " + rem, check=False)
    _adb("push", plan_path, rem + "/plan.xkg")
    tar_local = os.path.join(d, "inputs.tar")
    with tarfile.open(tar_local, "w") as tf:
        for n, fp in infiles:
            tf.add(fp, arcname=n + ".bin")
    _adb("push", tar_local, rem + "/inputs.tar")
    _adb("shell", 'su -c "cd %s && tar -xf inputs.tar && rm inputs.tar"' % rem, check=False)
    in_list = os.path.join(d, "in_list.txt")
    with open(in_list, "w") as f:
        for n, fp in infiles:
            f.write("%s %s.bin\n" % (n, n))
    out_list = os.path.join(d, "out_list.txt")
    with open(out_list, "w") as f:
        f.write("%s out_p13.bin\n" % pass_outs[13])
    _adb("push", in_list, rem + "/in_list.txt")
    _adb("push", out_list, rem + "/out_list.txt")
    extra = (" --split-nodes 3000 --no-inspect"
             if st["compiled_nodes"] > 4096 else "")
    sh = ('su -c "{ flock -x 0; cd %s && '
          'LD_LIBRARY_PATH=/data/local/tmp/fsr4_npu:/vendor/lib64:/system/lib64 '
          'timeout 600 ../xmnpu_kgraph_run --plan plan.xkg --elf-dir .. '
          '--in-list in_list.txt --out-list out_list.txt%s; } 0< %s"'
          % (rem, extra, DEV_LOCK))
    t1 = time.time()
    r = _adb("shell", sh, check=False, timeout=900)
    log = (r.stdout or "") + (r.stderr or "")
    with open(os.path.join(d, "device.log"), "w") as f:
        f.write(log)
    dest = os.path.join(d, "out_p13.bin")
    _adb("pull", rem + "/out_p13.bin", dest, check=False)
    rec = {"shape": shape_name, "nodes": st["nodes"], "plan_bytes": st["plan_bytes"],
           "arena": arena, "elfs": sorted(names),
           "device_s": round(time.time() - t1, 2)}
    if os.path.exists(dest):
        raw = open(dest, "rb").read()
        dev = np.frombuffer(raw[:exact[13].nbytes], dtype=np.float16).reshape(exact[13].shape)
        got_host = host_final.reshape(-1).view(np.uint16)
        got_dev = dev.reshape(-1).view(np.uint16)
        a_dev = np.frombuffer(raw[:exact[13].nbytes], dtype=np.uint8)
        a_host = np.frombuffer(host_final.tobytes(), dtype=np.uint8)
        fm = AP.metrics_f16(dev, exact[13], peak=peak, compact=False)
        hm = AP.metrics_f16(host_final, exact[13], peak=peak, compact=False)
        rec.update({
            "device_vs_host_u16_mismatch": int((got_dev != got_host).sum()),
            "device_vs_host_bytes_mismatch": int((a_dev != a_host).sum()),
            "final": fm,
            "host_final": hm,
        })
        # The approximate primary route is not bit-stable across host sim vs
        # device kernels: p0's 4x f16 conv + tile_add_f16 differ by ~0.07%
        # of 1 LSB (see notes/xmnpu-fsr402-p0-e2e.md), and the 14-pass
        # cascade amplifies that.  Accept when the final PSNR / mismatch vs
        # fsr4_ref stays quantitatively the same as the host-simulated chain.
        fm_ok = (abs(fm["psnr_db"] - hm["psnr_db"]) <= 1.0
                 and abs(fm["value_mismatch"] - hm["value_mismatch"])
                 <= max(64, int(0.05 * hm["elements"])))
        rec["host_match_ok"] = fm_ok
        rec["device_sync_ok"] = ("DeviceSync=0" in log)
        if verbose:
            print("[device %s] dev_vs_host=%d bytes (%d u16 vals), final mismatch=%d/%d "
                  "max=%s psnr=%.1f dB (host: %d/%d psnr=%.1f dB) (%.1fs) ok=%s"
                  % (shape_name, rec["device_vs_host_bytes_mismatch"],
                     rec["device_vs_host_u16_mismatch"], fm["value_mismatch"],
                     fm["elements"], fm["max_abs"], fm["psnr_db"],
                     hm["value_mismatch"], hm["elements"], hm["psnr_db"],
                     rec["device_s"], fm_ok and rec["device_sync_ok"]))
    else:
        rec["error"] = "device output missing"
        if verbose:
            print("[device %s] missing output; log tail: %s" % (shape_name, log[-500:]))
    rec["log_tail"] = log[-1000:]
    rec["ok"] = bool(rec.get("host_match_ok") and rec.get("device_sync_ok")
                     and rec.get("final", {}).get("value_mismatch") is not None)
    if save:
        os.makedirs(ART_DIR, exist_ok=True)
        with open(os.path.join(ART_DIR, "verify_%s.json" % shape_name), "w") as f:
            json.dump(rec, f, indent=1, ensure_ascii=False)
    return rec


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--shapes", default="64x40",
                    help="comma separated shapes: 64x40,320x240,480x360,...")
    ap.add_argument("--local-only", action="store_true")
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--estimate", default=None,
                    help="static estimate tag, e.g. 1080p (optional WxH)")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args(argv)
    if args.estimate:
        tag = args.estimate
        if tag in ("1080p", "1920x1080"):
            estimate_shape("1080p", 1920, 1080, verbose=not args.quiet)
        elif "x" in tag:
            w, h = [int(v) for v in tag.split("x")]
            estimate_shape(tag, w, h, verbose=not args.quiet)
        else:
            raise SystemExit("bad --estimate %r" % tag)
    for sn in [s.strip() for s in args.shapes.split(",") if s.strip()]:
        if args.verify:
            verify_device(sn, verbose=not args.quiet)
        else:
            run_local(sn, verbose=not args.quiet)
    return 0


if __name__ == "__main__":
    sys.exit(main())
