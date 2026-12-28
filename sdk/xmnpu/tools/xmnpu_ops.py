#!/usr/bin/env python3
"""xmnpu_ops.py -- P1 missing-operator primitives (task-53, kc-asm).

High-level IR nodes in ``OPS`` are expanded by :func:`expand_ir` into
*already verified* primitive nodes (copy2d / gather / dense_cvt / tile_* /
scale_f32 / bcast), so no new ELF is required for these ops:

  tile_div_bcast_f16  {op,in:[a],out,len,scalar}         (scalar != 0)
      y = f16(f32(x) * f32(1 / scalar))   (see GC tile_div_bcast_f16 branch:
      the host stores the f32 reciprocal in slot6, NOT an f16-rounded scalar)
  pad_reflect_f16     {op,in:[x],out,N,H,W,C,pt,pl,pb,pr[,dtype]}
      NHWC f16, 4-side reflect pad (ONNX mode="reflect", edge not repeated);
      output [N,H+pt+pb,W+pl+pr,C]; requires 0<=pad<dim and row bytes 16B
      aligned (C%8==0).  Expanded to gather(column chunks K<=32) + copy2d.
  pad_edge_f16         {op,in:[x],out,N,H,W,C,pt,pl,pb,pr[,dtype]}
      NHWC f16, 4-side edge pad (ONNX mode="edge", border replicated);
      output [N,H+pt+pb,W+pl+pr,C]; requires row bytes 16B aligned (C%8==0).
      Unlike reflect, any non-negative pad is allowed (no pad<dim limit).
      Expanded to gather(column chunks K<=32) + copy2d (same machinery).
  resize_nearest_f16  {op,in:[x],out,N,H,W,C,OH,OW,scale_h,scale_w[,dtype]}
      NHWC f16 nearest-neighbour, coordinate_transformation_mode=asymmetric,
      nearest_mode=floor: sy=min(H-1,floor(oy/scale_h)),
      sx=min(W-1,floor(ox/scale_w)); scale is output/input (default OH/H,
      OW/W); requires C%8==0.  Expanded to gather + copy2d.
  reduce_f16          {op,in:[x],out,outer,D,inner,mode,dtype="f16"}
      x logical [outer,D,inner] -> out [outer,inner] f16.
      mode in sum|mean|prod|max|min; sum/mean/prod accumulate in f32; mean
      multiplies the f32 sum by f32(1/D) before the final f16 RNE conversion.
      Implementation: pairwise tree using copy2d + tile_{add_f32,mul_f32,
      max_f16,min_f16} (+ dense_f16_f32/dense_f32_f16/scale_f32 for
      sum/mean/prod).  This
      keeps O(log D) kernel launches and arbitrary D (not limited to 512).
      Requirements: outer>=1, D>=1, inner>=1; inner>1 requires inner%8==0
      (16B-aligned f16 row stride for copy2d).  inner==1 is reduced per flat
      row (one element per row) so no 2D row-stride alignment is needed.
  tile_exp_f16        {op,in:[x],out,len[,dtype]}
      f16 elementwise exp(x) in f32 (range-reduced degree-7 Taylor + 5
      squarings, max rel err ~1.7e-5), final f16 RNE conversion.  Defined for
      finite f16 inputs; +Inf/-Inf/NaN are outside this op's contract.
  softmax_f16         {op,in:[x],out,rows,cols,cp[,dtype]}
      x is f16 [rows, cp] (NHWC-flattened; cp%8==0, cols<=cp).  Softmax over
      the first ``cols`` elements of each row in f32 (max-shift, exp, sum in
      f32, Newton reciprocal, normalize), f16 RNE output; padding columns
      [cols, cp) are zero.  Defined for finite f16 inputs.  rows<=60000.
  instance_norm_f16   {op,in:[x,scale?,bias?],out,N,C,H,W[,Cp,epsilon,dtype]}
      x is NHWC physical f16 [N,H,W,Cp] (Cp%8==0, Cp=align16(C) by default,
      C<=Cp).  scale/bias are optional f16 channel vectors of length Cp
      (missing => 1/0).  y=(x-mean)/sqrt(var+eps)*scale+bias per (N,C) over
      spatial H*W; statistics accumulate in f32; padding channels [C,Cp) are
      zero in the output.  Finite f16 input; eps > 0 finite.  Memory is
      bounded by pixel bands (f32 stats tree + per-band affine).
  lrn_f16             {op,in:[x],out,N,H,W,C,size,alpha,beta,bias[,Cp,dtype]}
      x is NHWC physical f16 [N,H,W,Cp] (Cp%8==0, C<=Cp).  ONNX LRN across
      channels: y=x/(bias+(alpha/size)*sum_{j in window} x_j^2)^beta with
      left=floor((size-1)/2), right=ceil((size-1)/2).  Require bias>0,
      alpha>=0 and beta in {0.5, 0.75, 1.0, 1.5, 2.0}; f32 arithmetic,
      pixel-banded; padding channels are zero.  alpha==0 is a scalar path.

All ops are dtype f16 only.  ``expand_ir`` returns a new IR; compile_graph
and interpret must call ``OPS.expand_ir`` in the same place (after LO/PL).
"""

from __future__ import annotations

import hashlib
import math
import struct
import sys
import os

import numpy as np

OPS = (
    "tile_div_bcast_f16",
    "pad_reflect_f16",
    "pad_edge_f16",
    "resize_nearest_f16",
    "reduce_f16",
    "tile_exp_f16",
    "softmax_f16",
    "instance_norm_f16",
    "lrn_f16",
)

MAX_ROWS = 60000          # copy2d/gather rows are TMA u16 dims
MAX_DIM = 65535           # TMA dimension/stride limit
MAX_K = 32                # conservative gather block-y limit
MAX_BOX_BYTES = 120 * 1024
MAX_TREE_NODES = 80000    # guard against accidental huge expansions


def _err(nd, msg):
    raise SystemExit("xmnpu_ops %s out=%r: %s" % (
        nd.get("op"), nd.get("out", nd.get("outs")), msg))


def _pos(nd, key, default=None):
    v = nd.get(key, default)
    if v is None:
        _err(nd, "missing field %r" % (key,))
    try:
        v = int(v)
    except Exception:
        _err(nd, "field %r=%r is not an integer" % (key, v))
    if v < 1:
        _err(nd, "field %r=%d must be >= 1" % (key, v))
    return v


def _int(nd, key, default=None, lo=0):
    v = nd.get(key, default)
    if v is None:
        _err(nd, "missing field %r" % (key,))
    try:
        v = int(v)
    except Exception:
        _err(nd, "field %r=%r is not an integer" % (key, v))
    if v < lo:
        _err(nd, "field %r=%d must be >= %d" % (key, v, lo))
    return v


def _in1(nd):
    ins = nd.get("in", [])
    if not isinstance(ins, (list, tuple)) or len(ins) != 1 or not ins[0]:
        _err(nd, "need in=[src]")
    return ins[0]


def _out(nd):
    o = nd.get("out")
    if not o:
        _err(nd, "missing out")
    return o


def _dtype(nd):
    dt = str(nd.get("dtype", "f16")).lower()
    if dt != "f16":
        _err(nd, "only dtype=f16 is supported, got %r" % (dt,))
    return dt


class _Names:
    def __init__(self, used=()):
        self.used = set(used)
        # Synthetic constant inputs (hex-initialized) appended by expand_ir.
        self.inputs = []

    def fresh(self, base):
        nm = base
        k = 0
        while nm in self.used:
            k += 1
            nm = "%s_%d" % (base, k)
        self.used.add(nm)
        return nm


def _bands(total, limit=MAX_ROWS):
    s = 0
    out = []
    while s < total:
        n = min(limit, total - s)
        out.append((s, n))
        s += n
    return out


def _copy2d(nodes, src, dst, dtype, rows, copy, src_row, dst_row,
            src_off=0, dst_off=0, out_bytes=None):
    """Emit a copy2d node (banded when rows > MAX_ROWS)."""
    if rows < 1 or copy < 1:
        raise SystemExit("xmnpu_ops copy2d: bad rows=%r copy=%r" % (rows, copy))
    if src_off < 0 or dst_off < 0:
        raise SystemExit("xmnpu_ops copy2d: negative offset")
    if src_row < 1 or dst_row < 1 or src_row > MAX_DIM or dst_row > MAX_DIM:
        raise SystemExit(
            "xmnpu_ops copy2d: row stride src_row=%d/dst_row=%d out of 1..%d"
            % (src_row, dst_row, MAX_DIM))
    if copy > MAX_DIM and rows > 1:
        raise SystemExit("xmnpu_ops copy2d: copy=%d > %d with rows=%d"
                         % (copy, MAX_DIM, rows))
    for p0, pn in _bands(rows):
        nd = {"op": "copy2d", "in": [src], "out": dst, "dtype": dtype,
              "rows": pn, "copy": int(copy), "src_row": int(src_row),
              "dst_row": int(dst_row),
              "src_off": int(src_off + p0 * src_row),
              "dst_off": int(dst_off + p0 * dst_row)}
        if out_bytes is not None:
            nd["out_bytes"] = int(out_bytes)
        nodes.append(nd)
    return nodes


def _gather(nodes, src, dst, dtype, outer, D, inner, K, idx,
            src_off=0, dst_off=0):
    if not (1 <= K <= MAX_K):
        raise SystemExit("xmnpu_ops gather: K=%d out of 1..%d" % (K, MAX_K))
    if not (1 <= outer <= MAX_ROWS):
        raise SystemExit("xmnpu_ops gather: outer=%d out of 1..%d"
                         % (outer, MAX_ROWS))
    if D < 1 or inner < 1:
        raise SystemExit("xmnpu_ops gather: bad D=%d inner=%d" % (D, inner))
    for v in idx:
        if v < 0 or v >= D:
            raise SystemExit("xmnpu_ops gather: index %r out of range D=%d"
                             % (v, D))
    raw = struct.pack("<%di" % K, *[int(v) for v in idx])
    nodes.append({"op": "gather", "dtype": dtype, "in": [src], "out": dst,
                  "outer": int(outer), "D": int(D), "inner": int(inner),
                  "K": int(K), "idx_hex": raw.hex(),
                  "src_off": int(src_off), "dst_off": int(dst_off)})
    return nodes


# ---------------------------------------------------------------------------
# pad_reflect_f16 / resize_nearest_f16 helpers
# ---------------------------------------------------------------------------
def _row_align_f16(nd, C):
    if C % 8 != 0:
        _err(nd, "C=%d must be a multiple of 8 for 16B-aligned f16 TMA rows"
                  " (pad channels to Cp via layout_channel_pad, slice after)" % C)


def _reflect_map(nd, out_len, dim, left):
    res = []
    for o in range(out_len):
        s = o - left
        if s < 0:
            s = -s
        elif s >= dim:
            s = 2 * dim - 2 - s
        if s < 0 or s >= dim:
            _err(nd, "reflect pad exceeds dimension: dim=%d left=%d out=%d"
                      " (ONNX reflect requires pad < dim)" % (dim, left, out_len))
        res.append(s)
    return res


def _edge_map(nd, out_len, dim, left):
    """ONNX mode="edge": source index = clamp(o - left, 0, dim-1).

    Border rows/columns are replicated (no reflection), so any non-negative
    pad is valid (no pad < dim requirement).  Indices are always in [0, dim),
    safe for gather.
    """
    res = []
    for o in range(out_len):
        s = o - left
        if s < 0:
            s = 0
        elif s >= dim:
            s = dim - 1
        res.append(s)
    return res


def _nearest_map(nd, out_len, dim, scale, axis):
    if not (scale > 0 and math.isfinite(scale)):
        _err(nd, "scale_%s must be finite and > 0, got %r" % (axis, scale))
    res = []
    for o in range(out_len):
        s = int(math.floor(o / scale + 1e-12))
        if s < 0:
            s = 0
        if s >= dim:
            s = dim - 1
        res.append(s)
    return res


def _horizontal_copy_chunks(nodes, used, x, target, M, W, OW, C, cmap,
                            target_bytes=None):
    """Expand horizontal sampling/copy of x[M,W,C] -> target[M,OW,C]."""
    if OW == W and cmap == list(range(W)):
        return x
    if target_bytes is None:
        target_bytes = M * OW * C * 2
    row_src = W * C
    row_dst = OW * C
    if row_src > MAX_DIM or row_dst > MAX_DIM:
        raise SystemExit("xmnpu_ops horizontal: row stride W*C=%d / OW*C=%d > %d"
                         % (row_src, row_dst, MAX_DIM))
    # Fast path: K<=32 gather chunks (gather rows=outer=M must fit u16).
    box_per_col = C * 2
    chunk = min(MAX_K, max(1, MAX_BOX_BYTES // box_per_col)) if box_per_col else 0
    if (M <= MAX_ROWS and box_per_col <= MAX_BOX_BYTES and chunk >= 1):
        for ox0 in range(0, OW, chunk):
            cnt = min(chunk, OW - ox0)
            idx = cmap[ox0:ox0 + cnt]
            tmp = used.fresh(target + "__hcol%d" % ox0)
            _gather(nodes, x, tmp, "f16", M, W, C, cnt, idx)
            _copy2d(nodes, tmp, target, "f16", M, cnt * C,
                    cnt * C, row_dst, 0, ox0 * C, out_bytes=target_bytes)
        return None
    # Fallback for very tall/tiny-C tensors: one copy2d per output column.
    for ox in range(OW):
        sx = cmap[ox]
        _copy2d(nodes, x, target, "f16", M, C, row_src, row_dst,
                sx * C, ox * C, out_bytes=target_bytes)
    return None


def _vertical_copy_chunks(nodes, used, src, out, N, H, OH, row_el, ymap,
                          out_bytes):
    """Expand vertical row sampling of src[N,H,row_el] -> out[N,OH,row_el]."""
    if OH == H and ymap == list(range(H)):
        if src == out:
            return
        _copy2d(nodes, src, out, "f16", N * H, row_el, row_el, row_el,
                0, 0, out_bytes=out_bytes)
        return
    row_bytes = row_el * 2
    can_gather = (row_el <= MAX_DIM and row_bytes <= MAX_BOX_BYTES
                  and N <= MAX_ROWS)
    if can_gather:
        max_k = max(1, min(MAX_K, MAX_BOX_BYTES // row_bytes))
        for oy0 in range(0, OH, max_k):
            cnt = min(max_k, OH - oy0)
            idx = ymap[oy0:oy0 + cnt]
            tmp = used.fresh(out + "__vrow%d" % oy0)
            _gather(nodes, src, tmp, "f16", N, H, row_el, cnt, idx)
            for n in range(N):
                _copy2d(nodes, tmp, out, "f16", cnt, row_el, row_el, row_el,
                        n * cnt * row_el, (n * OH + oy0) * row_el,
                        out_bytes=out_bytes)
        return
    # Very wide rows (>120 KiB per row): per-(n,row) copy2d (copy auto-splits).
    for oy in range(OH):
        sy = ymap[oy]
        for n in range(N):
            stride = row_el if row_el <= MAX_DIM else 512
            _copy2d(nodes, src, out, "f16", 1, row_el, stride, stride,
                    (n * H + sy) * row_el, (n * OH + oy) * row_el,
                    out_bytes=out_bytes)


def _expand_pad_reflect(nd, nodes, used):
    x = _in1(nd)
    out = _out(nd)
    _dtype(nd)
    N = _int(nd, "N", 1, lo=1)
    H = _pos(nd, "H")
    W = _pos(nd, "W")
    C = _pos(nd, "C")
    _row_align_f16(nd, C)
    if "pads" in nd and nd["pads"] is not None:
        pads = list(nd["pads"])
        if len(pads) != 4:
            _err(nd, "pads must be [top,left,bottom,right]")
        pt, pl, pb, pr = [int(v) for v in pads]
        if min(pt, pl, pb, pr) < 0:
            _err(nd, "pads must be >= 0 (negative/crop pads unsupported)")
    else:
        pt = _int(nd, "pt", 0, lo=0)
        pl = _int(nd, "pl", 0, lo=0)
        pb = _int(nd, "pb", 0, lo=0)
        pr = _int(nd, "pr", 0, lo=0)
    if pt >= H or pb >= H or pl >= W or pr >= W:
        _err(nd, "reflect pad must be < dim (H=%d,W=%d pads=%s)"
                  % (H, W, [pt, pl, pb, pr]))
    OH, OW = H + pt + pb, W + pl + pr
    cmap = _reflect_map(nd, OW, W, pl)
    ymap = _reflect_map(nd, OH, H, pt)
    total_out = N * OH * OW * C * 2
    vertical_identity = (OH == H and ymap == list(range(H)))
    htarget = out if vertical_identity else used.fresh(out + "__href")
    htarget_bytes = N * H * OW * C * 2
    src = _horizontal_copy_chunks(nodes, used, x, htarget, N * H, W, OW, C,
                                  cmap, target_bytes=htarget_bytes)
    if src is not None:
        # identity horizontal: htarget is conceptually src (x)
        hsrc = src
    else:
        hsrc = htarget
    if not vertical_identity:
        _vertical_copy_chunks(nodes, used, hsrc, out, N, H, OH, OW * C,
                              ymap, total_out)
    elif src is not None:
        # horizontal identity AND vertical identity: no nodes emitted yet.
        _copy2d(nodes, x, out, "f16", N * H, OW * C, W * C, OW * C,
                0, 0, out_bytes=total_out)
    # if target is out and nodes were emitted, out_bytes already total when
    # vertical identity (htarget_bytes == total_out).


def _expand_pad_edge(nd, nodes, used):
    x = _in1(nd)
    out = _out(nd)
    _dtype(nd)
    N = _int(nd, "N", 1, lo=1)
    H = _pos(nd, "H")
    W = _pos(nd, "W")
    C = _pos(nd, "C")
    _row_align_f16(nd, C)
    if "pads" in nd and nd["pads"] is not None:
        pads = list(nd["pads"])
        if len(pads) != 4:
            _err(nd, "pads must be [top,left,bottom,right]")
        pt, pl, pb, pr = [int(v) for v in pads]
        if min(pt, pl, pb, pr) < 0:
            _err(nd, "pads must be >= 0 (negative/crop pads unsupported)")
    else:
        pt = _int(nd, "pt", 0, lo=0)
        pl = _int(nd, "pl", 0, lo=0)
        pb = _int(nd, "pb", 0, lo=0)
        pr = _int(nd, "pr", 0, lo=0)
    OH, OW = H + pt + pb, W + pl + pr
    cmap = _edge_map(nd, OW, W, pl)
    ymap = _edge_map(nd, OH, H, pt)
    total_out = N * OH * OW * C * 2
    vertical_identity = (OH == H and ymap == list(range(H)))
    htarget = out if vertical_identity else used.fresh(out + "__href")
    htarget_bytes = N * H * OW * C * 2
    src = _horizontal_copy_chunks(nodes, used, x, htarget, N * H, W, OW, C,
                                  cmap, target_bytes=htarget_bytes)
    if src is not None:
        # identity horizontal: htarget is conceptually src (x)
        hsrc = src
    else:
        hsrc = htarget
    if not vertical_identity:
        _vertical_copy_chunks(nodes, used, hsrc, out, N, H, OH, OW * C,
                              ymap, total_out)
    elif src is not None:
        # horizontal identity AND vertical identity: no nodes emitted yet.
        _copy2d(nodes, x, out, "f16", N * H, OW * C, W * C, OW * C,
                0, 0, out_bytes=total_out)
    # if target is out and nodes were emitted, out_bytes already total when
    # vertical identity (htarget_bytes == total_out).


def _expand_resize_nearest(nd, nodes, used):
    x = _in1(nd)
    out = _out(nd)
    _dtype(nd)
    N = _int(nd, "N", 1, lo=1)
    H = _pos(nd, "H")
    W = _pos(nd, "W")
    C = _pos(nd, "C")
    _row_align_f16(nd, C)
    OH = _pos(nd, "OH")
    OW = _pos(nd, "OW")
    mode = str(nd.get("mode", nd.get("nearest_mode", "nearest"))).lower()
    if mode not in ("nearest", "floor"):
        _err(nd, "only nearest/floor resize supported, got mode=%r" % (mode,))
    coord = str(nd.get("coord", nd.get("coordinate_transformation_mode",
                                      "asymmetric"))).lower()
    if coord != "asymmetric":
        _err(nd, "only asymmetric coordinate transform supported, got %r"
                  % (coord,))
    scale_h = nd.get("scale_h", OH / float(H))
    scale_w = nd.get("scale_w", OW / float(W))
    scale_h = float(scale_h); scale_w = float(scale_w)
    cmap = _nearest_map(nd, OW, W, scale_w, "w")
    ymap = _nearest_map(nd, OH, H, scale_h, "h")
    total_out = N * OH * OW * C * 2
    vertical_identity = (OH == H and ymap == list(range(H)))
    htarget = out if vertical_identity else used.fresh(out + "__href")
    htarget_bytes = N * H * OW * C * 2
    hsrc = _horizontal_copy_chunks(nodes, used, x, htarget, N * H, W, OW, C,
                                   cmap, target_bytes=htarget_bytes)
    if hsrc is None:
        hsrc = htarget
    if not vertical_identity:
        _vertical_copy_chunks(nodes, used, hsrc, out, N, H, OH, OW * C,
                              ymap, total_out)
    elif hsrc == x:
        # Horizontal identity (OW==W and cmap==range): straight copy x -> out.
        # When vertical_identity holds but the horizontal pass is NOT identity,
        # the gather/copy2d chunks already wrote the full expansion into
        # htarget (== out), so no final copy may be emitted: the previous
        # unconditional copy2d overwrote the gathered columns with a contiguous
        # strided truncation (silent corruption when OW<W, TMA box-width error
        # when OW>W).  hsrc == x only when _horizontal_copy_chunks returned the
        # source unchanged (identity); otherwise hsrc == htarget and the work
        # is already done.
        _copy2d(nodes, x, out, "f16", N * H, OW * C, W * C, OW * C,
                0, 0, out_bytes=total_out)


# ---------------------------------------------------------------------------
# reduce_f16
# ---------------------------------------------------------------------------
def _tile_binary(nodes, op, a, b, out, length):
    if length < 1:
        raise SystemExit("xmnpu_ops tile op %s: bad len=%d" % (op, length))
    nodes.append({"op": op, "in": [a, b], "out": out, "len": int(length)})


def _reduce_flat_rows(nd, nodes, used, x, out, outer, D, mode, use_f32,
                      x32_all):
    """Reduce each contiguous row of length D (inner=1) into out[o]."""
    total_out_bytes = outer * 2
    row_dt = "f32" if use_f32 else "f16"
    row_src = x32_all if use_f32 else x
    t_op = ("tile_mul_f32" if mode == "prod" else "tile_add_f32") if use_f32 else (
        "tile_max_f16" if mode == "max" else "tile_min_f16")
    if D == 1:
        # inner=1: output scalars are contiguous out[o] = x[o].  A dst_row
        # stride of `outer` here used to scatter them (only out[k*outer]
        # landed correctly), corrupting any L=1 reduce.
        _copy2d(nodes, x, out, "f16", outer, 1, 1, 1, 0, 0,
                out_bytes=total_out_bytes)
        return
    for o in range(outer):
        cur = row_src
        cur_base = o * D
        L = D
        tails = []
        while L > 1:
            odd = L & 1
            work = L - 1 if odd else L
            if odd:
                tb = used.fresh(out + "__t%d_%d" % (o, L))
                _copy2d(nodes, cur, tb, row_dt, 1, 1, 1, 1,
                        cur_base + L - 1, 0)
                tails.append(tb)
            half = work // 2
            A = used.fresh(out + "__a%d_%d" % (o, L))
            B = used.fresh(out + "__b%d_%d" % (o, L))
            _copy2d(nodes, cur, A, row_dt, 1, half, half, half,
                    cur_base, 0)
            _copy2d(nodes, cur, B, row_dt, 1, half, half, half,
                    cur_base + half, 0)
            C = used.fresh(out + "__c%d_%d" % (o, L))
            _tile_binary(nodes, t_op, A, B, C, half)
            cur = C
            cur_base = 0
            L = half
        for ti, tb in enumerate(tails):
            C = used.fresh(out + "__tcomb%d_%d" % (o, ti))
            _tile_binary(nodes, t_op, cur, tb, C, 1)
            cur = C
            cur_base = 0
        if use_f32:
            if mode == "mean":
                sc = used.fresh(out + "__mean%d" % o)
                nodes.append({"op": "scale_f32", "in": [cur], "out": sc,
                              "len": 1,
                              "scale": float(np.float32(1.0 / float(D)))})
                cur = sc
            one = used.fresh(out + "__f16_%d" % o)
            nodes.append({"op": "dense_f32_f16", "in": [cur], "out": one,
                          "len": 1})
            _copy2d(nodes, one, out, "f16", 1, 1, 1, outer, 0, o,
                    out_bytes=total_out_bytes)
        else:
            _copy2d(nodes, cur, out, "f16", 1, 1, 1, outer, cur_base, o,
                    out_bytes=total_out_bytes)


def _copy_rows_by_outer(nodes, src, dst, dtype, outer, src_gs, half, inner,
                        start_row=0):
    """Copy rows [start_row, start_row+half) of each outer group to packed dst."""
    dst_row_stride = inner
    for o in range(outer):
        _copy2d(nodes, src, dst, dtype, half, inner, inner, inner,
                (o * src_gs + start_row) * inner, (o * half) * inner)


def _reduce_rows_inner(nd, nodes, used, x, out, outer, D, inner, mode,
                       use_f32, x32_all):
    total = outer * inner
    if D == 1:
        _copy2d(nodes, x, out, "f16", 1, total,
                total if total <= MAX_DIM else 512,
                total if total <= MAX_DIM else 512,
                0, 0, out_bytes=total * 2)
        return
    if inner % 8 != 0:
        _err(nd, "inner=%d must be a multiple of 8 for 16B-aligned f16 copy2d"
                  " rows (pad channels to a multiple of 8/16)" % inner)
    if inner > MAX_DIM:
        _err(nd, "inner=%d > %d (TMA row stride limit)" % (inner, MAX_DIM))
    if use_f32:
        cur = x32_all
        cur_dt = "f32"
        t_op = "tile_mul_f32" if mode == "prod" else "tile_add_f32"
    else:
        cur = x
        cur_dt = "f16"
        t_op = "tile_max_f16" if mode == "max" else "tile_min_f16"
    L = D
    src_gs = D if not use_f32 else D
    tails = []
    while L > 1:
        odd = L & 1
        work = L - 1 if odd else L
        half = work // 2
        if odd:
            tb = used.fresh(out + "__tail%d" % L)
            _copy_rows_by_outer(nodes, cur, tb, cur_dt, outer, src_gs,
                                half=1, inner=inner, start_row=work)
            tails.append(tb)
        A = used.fresh(out + "__a%d" % L)
        B = used.fresh(out + "__b%d" % L)
        _copy_rows_by_outer(nodes, cur, A, cur_dt, outer, src_gs, half,
                            inner, start_row=0)
        _copy_rows_by_outer(nodes, cur, B, cur_dt, outer, src_gs, half,
                            inner, start_row=half)
        C = used.fresh(out + "__c%d" % L)
        _tile_binary(nodes, t_op, A, B, C, outer * half * inner)
        cur = C
        L = half
        src_gs = half
    for ti, tb in enumerate(tails):
        C = used.fresh(out + "__tcomb%d" % ti)
        _tile_binary(nodes, t_op, cur, tb, C, total)
        cur = C
    if use_f32:
        if mode == "mean":
            sc = used.fresh(out + "__mean")
            nodes.append({"op": "scale_f32", "in": [cur], "out": sc,
                          "len": total,
                          "scale": float(np.float32(1.0 / float(D)))})
            cur = sc
        nodes.append({"op": "dense_f32_f16", "in": [cur], "out": out,
                      "len": total})
    else:
        stride = total if total <= MAX_DIM else 512
        _copy2d(nodes, cur, out, "f16", 1, total, stride, stride,
                0, 0, out_bytes=total * 2)


def _expand_reduce(nd, nodes, used):
    x = _in1(nd)
    out = _out(nd)
    _dtype(nd)
    mode = str(nd.get("mode", nd.get("reduce", ""))).lower()
    if mode not in ("sum", "mean", "prod", "max", "min"):
        _err(nd, "mode must be sum|mean|prod|max|min, got %r" % (mode,))
    outer = _pos(nd, "outer")
    D = _pos(nd, "D")
    inner = _pos(nd, "inner")
    use_f32 = mode in ("sum", "mean", "prod")
    if inner == 1:
        x32_all = None
        if use_f32:
            x32_all = used.fresh(out + "__x32")
            nodes.append({"op": "dense_f16_f32", "in": [x], "out": x32_all,
                          "len": outer * D})
        _reduce_flat_rows(nd, nodes, used, x, out, outer, D, mode, use_f32,
                          x32_all)
    else:
        x32_all = None
        if use_f32:
            x32_all = used.fresh(out + "__x32")
            nodes.append({"op": "dense_f16_f32", "in": [x], "out": x32_all,
                          "len": outer * D * inner})
        _reduce_rows_inner(nd, nodes, used, x, out, outer, D, inner, mode,
                           use_f32, x32_all)


def _expand_div_bcast(nd, nodes, used):
    """tile_div_bcast_f16: y = f16(f32(x) * f32(1/scalar))."""
    x = _in1(nd)
    out = _out(nd)
    _dtype(nd)
    L = _pos(nd, "len")
    scalar = nd.get("scalar", None)
    if scalar is None:
        _err(nd, "missing scalar")
    try:
        scalar = float(scalar)
    except Exception:
        _err(nd, "scalar=%r is not a number" % (scalar,))
    if not math.isfinite(scalar) or scalar == 0.0:
        _err(nd, "scalar must be finite and != 0 for division, got %r"
                  % (scalar,))
    inv = float(np.float32(1.0 / np.float32(scalar)))
    tmp = used.fresh(out + "__f32")
    scaled = used.fresh(out + "__div")
    nodes.append({"op": "dense_f16_f32", "in": [x], "out": tmp, "len": int(L)})
    nodes.append({"op": "scale_f32", "in": [tmp], "out": scaled,
                  "len": int(L), "scale": inv})
    nodes.append({"op": "dense_f32_f16", "in": [scaled], "out": out,
                  "len": int(L)})


# ---------------------------------------------------------------------------
# tile_exp_f16 / softmax_f16 (f32 internal polynomial + Newton reciprocal)
# ---------------------------------------------------------------------------
_EXP_C = (1.0, 1.0, 0.5, 1.0 / 6.0, 1.0 / 24.0, 1.0 / 120.0,
          1.0 / 720.0, 1.0 / 5040.0)
_RECIP_TOL = 1e-7


def _fma32(nodes, used, src, scale, bias, length, hint):
    out = used.fresh(hint)
    nodes.append({"op": "fma_f32", "in": [src], "out": out,
                  "len": int(length),
                  "scale": float(np.float32(scale)),
                  "bias": float(np.float32(bias))})
    return out


_FMA32_PAR_MIN_LEN = 4096


def _fma32_par(nodes, used, src, scale, bias, length, hint):
    """Vectorized affine for large tensors, scalar fma for tiny ones.

    The serial fmaF32Kernel loop costs ~218 ns per element and must not be
    used for LRN/softmax tensors with thousands of elements (task-73).  For
    length > _FMA32_PAR_MIN_LEN use the 512-lane elem_affine_f32 primitive
    (b=a, kb=0 -> ((a*scale)+(a*0))+bias == (a*scale)+bias for finite a);
    short vectors keep the already device-verified fma_f32 path bit-for-bit
    (R<=8 / len<=4096), so existing small graphs and plans stay unchanged.
    """
    if int(length) <= _FMA32_PAR_MIN_LEN:
        return _fma32(nodes, used, src, scale, bias, length, hint)
    out = used.fresh(hint)
    nodes.append({"op": "elem_affine_f32", "a": src, "b": src, "out": out,
                  "len": int(length),
                  "ka": float(np.float32(scale)), "kb": 0.0,
                  "bias": float(np.float32(bias)),
                  "lo": float("-inf"), "hi": float("inf")})
    return out


def _tile32(nodes, used, op, a, b, length, hint):
    out = used.fresh(hint)
    _tile_binary(nodes, op, a, b, out, length)
    return out


def _exp_poly_f32(nodes, used, z, N, hint, fma=_fma32):
    """exp(z) for z already clamped to [-18, 12]; f32 result, ~1.7e-5 rel."""
    y = fma(nodes, used, z, 1.0 / 32.0, 0.0, N, hint + "__y")
    p = fma(nodes, used, y, _EXP_C[7], _EXP_C[6], N, hint + "__p7")
    for k in range(5, -1, -1):
        t = _tile32(nodes, used, "tile_mul_f32", p, y, N,
                    hint + "__m%d" % k)
        p = fma(nodes, used, t, 1.0, _EXP_C[k], N,
                hint + "__p%d" % k)
    for k in range(5):
        p = _tile32(nodes, used, "tile_mul_f32", p, p, N,
                    hint + "__sq%d" % k)
    return p


def _row_reduce_f32(nodes, used, src, R, D, mode, hint):
    t_op = "tile_max_f32" if mode == "max" else "tile_add_f32"
    out = used.fresh(hint + "__row")
    out_bytes = 4 * R
    for o in range(R):
        cur = src
        cur_base = o * D
        L = D
        tails = []
        while L > 1:
            odd = L & 1
            work = L - 1 if odd else L
            if odd:
                tb = used.fresh(hint + "__t%d_%d" % (o, L))
                _copy2d(nodes, cur, tb, "f32", 1, 1, 1, 1,
                        cur_base + L - 1, 0)
                tails.append(tb)
            half = work // 2
            A = used.fresh(hint + "__a%d_%d" % (o, L))
            B = used.fresh(hint + "__b%d_%d" % (o, L))
            _copy2d(nodes, cur, A, "f32", 1, half, half, half,
                    cur_base, 0)
            _copy2d(nodes, cur, B, "f32", 1, half, half, half,
                    cur_base + half, 0)
            C = used.fresh(hint + "__c%d_%d" % (o, L))
            _tile_binary(nodes, t_op, A, B, C, half)
            cur = C
            cur_base = 0
            L = half
        for ti, tb in enumerate(tails):
            C = used.fresh(hint + "__tc%d_%d" % (o, ti))
            _tile_binary(nodes, t_op, cur, tb, C, 1)
            cur = C
            cur_base = 0
        _copy2d(nodes, cur, out, "f32", 1, 1, 1, 1,
                cur_base, o, out_bytes=out_bytes)
    return out


def _col_reduce_f32(nodes, used, src, R, D, mode, hint):
    """Extract each f32 column [R] then pairwise elementwise reduce."""
    t_op = "tile_max_f32" if mode == "max" else "tile_add_f32"
    cur = []
    for j in range(D):
        cb = used.fresh(hint + "__col%d" % j)
        _copy2d(nodes, src, cb, "f32", R, 1, D, 1, j, 0,
                out_bytes=4 * R)
        cur.append(cb)
    lvl = 0
    while len(cur) > 1:
        nxt = []
        for i in range(0, len(cur), 2):
            if i + 1 < len(cur):
                c = used.fresh(hint + "__c%d_%d" % (lvl, i // 2))
                _tile_binary(nodes, t_op, cur[i], cur[i + 1], c, R)
                nxt.append(c)
            else:
                nxt.append(cur[i])
        cur = nxt
        lvl += 1
    return cur[0]


def _reduce_packed_f32(nodes, used, src, R, D, mode, hint):
    """Reduce f32 [R,D] along D -> f32 [R] (mode max|sum)."""
    if D == 1:
        return src
    if R > 4 and D <= 64:
        return _col_reduce_f32(nodes, used, src, R, D, mode, hint)
    return _row_reduce_f32(nodes, used, src, R, D, mode, hint)


def _bcast_rows_f32(nodes, used, src, R, cols, hint):
    """Broadcast f32 [R] -> f32 [R,cols] (row-wise replicate)."""
    if cols == 1:
        return src
    if cols <= MAX_K:
        out = used.fresh(hint + "__bc")
        _gather(nodes, src, out, "f32", R, 1, 1, cols, [0] * cols)
        return out
    out = used.fresh(hint + "__bc")
    if R == 1:
        for off in range(0, cols, MAX_K):
            kc = min(MAX_K, cols - off)
            _gather(nodes, src, out, "f32", 1, 1, 1, kc, [0] * kc,
                    dst_off=off)
    else:
        for off in range(0, cols, MAX_K):
            kc = min(MAX_K, cols - off)
            tmp = used.fresh(hint + "__g%d" % off)
            _gather(nodes, src, tmp, "f32", R, 1, 1, kc, [0] * kc)
            _copy2d(nodes, tmp, out, "f32", R, kc, kc, cols, 0, off,
                    out_bytes=4 * R * cols)
    return out


def _expand_tile_exp(nd, nodes, used):
    x = _in1(nd)
    out = _out(nd)
    _dtype(nd)
    L = _pos(nd, "len")
    x32 = used.fresh(out + "__x32")
    nodes.append({"op": "dense_f16_f32", "in": [x], "out": x32, "len": L})
    # Constants via fma(scale=0): valid for finite input lanes.
    cm18 = _fma32_par(nodes, used, x32, 0.0, -18.0, L, out + "__m18")
    lo = _tile32(nodes, used, "tile_max_f32", x32, cm18, L,
                 out + "__lo")
    c12 = _fma32_par(nodes, used, x32, 0.0, 12.0, L, out + "__c12")
    xc = _tile32(nodes, used, "tile_min_f32", lo, c12, L, out + "__xc")
    p = _exp_poly_f32(nodes, used, xc, L, out, fma=_fma32_par)
    nodes.append({"op": "dense_f32_f16", "in": [p], "out": out, "len": L})


def _expand_softmax(nd, nodes, used):
    x = _in1(nd)
    out = _out(nd)
    _dtype(nd)
    R = _pos(nd, "rows")
    cols = _pos(nd, "cols")
    cp = _pos(nd, "cp")
    if R > MAX_ROWS:
        _err(nd, "rows=%d > %d (gather/TMA row limit)" % (R, MAX_ROWS))
    if cp % 8 != 0:
        _err(nd, "cp=%d must be a multiple of 8 (16B-aligned f16 rows; pad"
                  " channels then slice)" % cp)
    if cols > cp:
        _err(nd, "cols=%d > cp=%d" % (cols, cp))
    if cp > MAX_DIM:
        _err(nd, "cp=%d > %d (TMA stride limit)" % (cp, MAX_DIM))
    if cols > MAX_DIM:
        _err(nd, "cols=%d > %d (TMA width limit)" % (cols, MAX_DIM))
    N = R * cols
    # Pack [R, cp] -> [R, cols] f16, then widen to f32.
    if cp != cols:
        packed = used.fresh(out + "__pk")
        _copy2d(nodes, x, packed, "f16", R, cols, cp, cols, 0, 0,
                out_bytes=2 * N)
    else:
        packed = x
    x32 = used.fresh(out + "__x32")
    nodes.append({"op": "dense_f16_f32", "in": [packed], "out": x32,
                  "len": N})
    # Row max, max-shift, clamp at -18 (exp(-18) < half f16 min subnormal).
    max32 = _reduce_packed_f32(nodes, used, x32, R, cols, "max",
                               out + "__max")
    maxb = _bcast_rows_f32(nodes, used, max32, R, cols, out + "__max")
    z = _tile32(nodes, used, "tile_sub_f32", x32, maxb, N, out + "__z")
    cm18 = _fma32_par(nodes, used, x32, 0.0, -18.0, N, out + "__m18")
    zc = _tile32(nodes, used, "tile_max_f32", z, cm18, N, out + "__zc")
    p = _exp_poly_f32(nodes, used, zc, N, out + "__exp", fma=_fma32_par)
    sum32 = _reduce_packed_f32(nodes, used, p, R, cols, "sum",
                               out + "__sum")
    if cols == 1:
        out32 = p
    else:
        r = _fma32_par(nodes, used, x32, 0.0, 1.0 / float(cols), R,
                       out + "__r0")
        q = 1.0 - 1.0 / float(cols)
        ratio = math.log(_RECIP_TOL) / math.log(q)
        iters = max(1, int(math.ceil(math.log2(ratio))))
        for k in range(iters):
            t = _tile32(nodes, used, "tile_mul_f32", sum32, r, R,
                        out + "__sr%d" % k)
            u = _fma32_par(nodes, used, t, -1.0, 2.0, R,
                           out + "__nr%d" % k)
            r = _tile32(nodes, used, "tile_mul_f32", r, u, R,
                        out + "__r%d" % (k + 1))
        rb = _bcast_rows_f32(nodes, used, r, R, cols, out + "__rb")
        out32 = _tile32(nodes, used, "tile_mul_f32", p, rb, N,
                        out + "__nrm")
    if cp == cols:
        nodes.append({"op": "dense_f32_f16", "in": [out32], "out": out,
                      "len": N})
    else:
        pk16 = used.fresh(out + "__pk16")
        nodes.append({"op": "dense_f32_f16", "in": [out32], "out": pk16,
                      "len": N})
        # Zero the full padded output buffer (padding columns must be 0).
        nodes.append({"op": "zero", "in": [x], "out": out,
                      "len": 2 * R * cp})
        _copy2d(nodes, pk16, out, "f16", R, cols, cols, cp, 0, 0,
                out_bytes=2 * R * cp)


# ---------------------------------------------------------------------------
# instance_norm_f16 / lrn_f16 (f32 statistics + piecewise rsqrt + Newton)
# ---------------------------------------------------------------------------
_RSQRT_RATIO = 8.0
_F16_MAX_SQ = 65504.0 * 65504.0


def _const_f32_input(used, vals, hint):
    """Register a synthetic f32 hex input (append to ir['inputs'] in expand_ir)."""
    arr = np.asarray(vals, dtype="<f4").reshape(-1)
    nm = used.fresh(hint)
    used.inputs.append({"name": nm, "bytes": int(arr.size * 4),
                        "init": "hex:" + arr.tobytes().hex()})
    return nm


def _zero_vec_f32(nodes, used, like, L, hint, fma=_fma32):
    return fma(nodes, used, like, 0.0, 0.0, L, hint + "__z")


def _reduce_f32_tree(nodes, used, x, outer, D, inner, hint):
    """Pairwise f32 sum over D rows for each of ``outer`` groups (len outer*D*inner)."""
    if D == 1:
        return x
    cur = x
    src_gs = D
    L = D
    tails = []
    while L > 1:
        odd = L & 1
        work = L - 1 if odd else L
        half = work // 2
        if odd:
            tb = used.fresh(hint + "__tail%d" % L)
            _copy_rows_by_outer(nodes, cur, tb, "f32", outer, src_gs,
                                half=1, inner=inner, start_row=work)
            tails.append(tb)
        A = used.fresh(hint + "__a%d" % L)
        B = used.fresh(hint + "__b%d" % L)
        _copy_rows_by_outer(nodes, cur, A, "f32", outer, src_gs,
                            half, inner, start_row=0)
        _copy_rows_by_outer(nodes, cur, B, "f32", outer, src_gs,
                            half, inner, start_row=half)
        C = used.fresh(hint + "__c%d" % L)
        _tile_binary(nodes, "tile_add_f32", A, B, C, outer * half * inner)
        cur = C
        L = half
        src_gs = half
    for ti, tb in enumerate(tails):
        C = used.fresh(hint + "__tcomb%d" % ti)
        _tile_binary(nodes, "tile_add_f32", cur, tb, C, outer * inner)
        cur = C
    return cur


def _rsqrt_piecewise_f32(nodes, used, a, L, lo, hi, hint, iters=6,
                         ratio=_RSQRT_RATIO, fma=_fma32):
    """f32 rsqrt on a>0 with lo<=a<=hi (piecewise-linear hat guess + Newton).

    Initial guess is a convex combination of knot values 1/sqrt(t_i) via
    tent/hat functions in [0,1] (no large-slope cancellation).  Knots are
    geometric ratio<=8; Newton r <- r*(1.5 - 0.5*a*r*r) gives f32 accuracy.
    """
    if not (lo > 0.0 and hi >= lo and math.isfinite(lo) and math.isfinite(hi)):
        raise SystemExit("xmnpu_ops rsqrt: bad bounds lo=%r hi=%r" % (lo, hi))
    if not (hi > lo * (1.0 + 1e-12)):
        c = 1.0 / math.sqrt(float(lo))
        return fma(nodes, used, a, 0.0, c, L, hint + "__rc")
    nseg = max(1, int(math.ceil(math.log(hi / lo) / math.log(ratio))))
    q = (hi / lo) ** (1.0 / nseg)
    ts = [lo * (q ** i) for i in range(nseg + 1)]
    ts[0] = lo
    ts[-1] = hi
    for i in range(1, nseg):
        if not (ts[i - 1] < ts[i] < ts[i + 1]):
            ts[i] = lo * (hi / lo) ** (float(i) / nseg)
    fs = [1.0 / math.sqrt(t) for t in ts]
    zero = _zero_vec_f32(nodes, used, a, L, hint, fma=fma)
    clo = fma(nodes, used, a, 0.0, lo, L, hint + "__lo")
    chi = fma(nodes, used, a, 0.0, hi, L, hint + "__hi")
    xlo = _tile32(nodes, used, "tile_max_f32", a, clo, L, hint + "__xlo")
    xc = _tile32(nodes, used, "tile_min_f32", xlo, chi, L, hint + "__xc")
    hats = []
    for i in range(nseg + 1):
        if i == 0:
            inv = 1.0 / (ts[1] - ts[0])
            c = ts[1] * inv
            la = fma(nodes, used, xc, -inv, c, L, hint + "__h0l")
            h = _tile32(nodes, used, "tile_max_f32", la, zero, L,
                        hint + "__h0")
        elif i == nseg:
            inv = 1.0 / (ts[i] - ts[i - 1])
            c = -ts[i - 1] * inv
            la = fma(nodes, used, xc, inv, c, L, hint + "__hnl")
            h = _tile32(nodes, used, "tile_max_f32", la, zero, L,
                        hint + "__hn")
        else:
            il = 1.0 / (ts[i] - ts[i - 1])
            cl = -ts[i - 1] * il
            ir = 1.0 / (ts[i + 1] - ts[i])
            cr = ts[i + 1] * ir
            la = fma(nodes, used, xc, il, cl, L,
                     hint + "__h%dl" % i)
            rb = fma(nodes, used, xc, -ir, cr, L,
                     hint + "__h%dr" % i)
            mn = _tile32(nodes, used, "tile_min_f32", la, rb, L,
                         hint + "__h%dm" % i)
            h = _tile32(nodes, used, "tile_max_f32", mn, zero, L,
                        hint + "__h%d" % i)
        hats.append(h)
    acc = None
    for i, h in enumerate(hats):
        term = fma(nodes, used, h, fs[i], 0.0, L, hint + "__t%d" % i)
        if acc is None:
            acc = term
        else:
            acc = _tile32(nodes, used, "tile_add_f32", acc, term, L,
                          hint + "__s%d" % i)
    r = acc
    for it in range(iters):
        ar = _tile32(nodes, used, "tile_mul_f32", a, r, L,
                     hint + "__ar%d" % it)
        ar2 = _tile32(nodes, used, "tile_mul_f32", ar, r, L,
                      hint + "__ar2_%d" % it)
        u = fma(nodes, used, ar2, -0.5, 1.5, L, hint + "__u%d" % it)
        r = _tile32(nodes, used, "tile_mul_f32", r, u, L,
                    hint + "__r%d" % (it + 1))
    return r


def _tile_rows_f32(nodes, used, vec, rows, cols, hint):
    """Repeat f32 vector [cols] into >=rows contiguous rows (doubling copy2d)."""
    if rows < 1 or cols < 1:
        raise SystemExit("xmnpu_ops tile_rows: bad rows=%r cols=%r" % (rows, cols))
    if rows == 1:
        return vec
    cur = vec
    cur_rows = 1
    while cur_rows < rows:
        nr = cur_rows * 2
        nxt = used.fresh(hint + "__rep%d" % nr)
        out_bytes = 4 * nr * cols
        _copy2d(nodes, cur, nxt, "f32", cur_rows, cols, cols, cols,
                0, 0, out_bytes=out_bytes)
        _copy2d(nodes, cur, nxt, "f32", cur_rows, cols, cols, cols,
                0, cur_rows * cols, out_bytes=out_bytes)
        cur = nxt
        cur_rows = nr
    return cur


def _cp_of(nd, C):
    cp = nd.get("Cp", None)
    if cp is None:
        cp = ((C + 15) // 16) * 16
    try:
        cp = int(cp)
    except Exception:
        _err(nd, "Cp=%r is not an integer" % (cp,))
    if cp < C:
        _err(nd, "Cp=%d < C=%d" % (cp, C))
    if cp % 8 != 0:
        _err(nd, "Cp=%d must be a multiple of 8 (16B-aligned f16 rows)" % cp)
    if cp > MAX_DIM:
        _err(nd, "Cp=%d > %d (TMA stride limit)" % (cp, MAX_DIM))
    return cp


def _expand_instance_norm(nd, nodes, used):
    ins = nd.get("in", [])
    if not isinstance(ins, (list, tuple)) or not (1 <= len(ins) <= 3):
        _err(nd, "need in=[x] or in=[x,scale] or in=[x,scale,bias]")
    if not ins[0]:
        _err(nd, "missing input x")
    for nm in ins:
        if not isinstance(nm, str) or not nm:
            _err(nd, "bad input name %r" % (nm,))
    x = ins[0]
    out = _out(nd)
    _dtype(nd)
    N = _pos(nd, "N"); C = _pos(nd, "C")
    H = _pos(nd, "H"); W = _pos(nd, "W")
    cp = _cp_of(nd, C)
    eps = float(nd.get("epsilon", 1e-5))
    if not (math.isfinite(eps) and eps > 0.0):
        _err(nd, "epsilon=%r must be finite and > 0" % (eps,))
    S = H * W
    total = N * S
    if total * cp > 512 * 65535:
        _err(nd, "tensor too large for dense cvt dispatch (%d elems)" %
             (total * cp))
    if len(ins) >= 2 and not ins[1]:
        _err(nd, "in=[x, empty, ...] is ambiguous; pass x only for defaults")
    scale_nm = ins[1] if len(ins) >= 2 else None
    bias_nm = ins[2] if len(ins) >= 3 else None
    hint = out + "__in"
    NC = N * cp
    x32 = used.fresh(out + "__x32")
    nodes.append({"op": "dense_f16_f32", "in": [x], "out": x32,
                  "len": total * cp})
    # Pass 1: per-(n,c) mean over H*W.
    sumx = _reduce_f32_tree(nodes, used, x32, N, S, cp, hint + "__sx")
    invS = 1.0 / float(S)
    mean = _fma32_par(nodes, used, sumx, invS, 0.0, NC, hint + "__mean")
    # Pass 2: variance = mean((x - mean)^2), banded for bounded memory.
    B = min(S, MAX_ROWS, max(1, 262144 // cp))
    var_all = None
    for n in range(N):
        if N == 1:
            mn = mean
        else:
            mn = used.fresh(out + "__mn%d" % n)
            _copy2d(nodes, mean, mn, "f32", 1, cp, cp, cp,
                    n * cp, 0, out_bytes=4 * cp)
        acc = None
        for s0, cnt in _bands(S, limit=B):
            L = cnt * cp
            xb = used.fresh(out + "__xv%d_%d" % (n, s0))
            _copy2d(nodes, x32, xb, "f32", cnt, cp, cp, cp,
                    (n * S + s0) * cp, 0, out_bytes=4 * L)
            mt = _tile_rows_f32(nodes, used, mn, cnt, cp,
                                hint + "__mt%d_%d" % (n, s0))
            diff = _tile32(nodes, used, "tile_sub_f32", xb, mt, L,
                           hint + "__d%d_%d" % (n, s0))
            sq = _tile32(nodes, used, "tile_mul_f32", diff, diff, L,
                         hint + "__q%d_%d" % (n, s0))
            part = _reduce_f32_tree(nodes, used, sq, 1, cnt, cp,
                                    hint + "__pr%d_%d" % (n, s0))
            if acc is None:
                acc = part
            else:
                acc = _tile32(nodes, used, "tile_add_f32", acc, part, cp,
                              hint + "__ps%d_%d" % (n, s0))
        vrow = _fma32_par(nodes, used, acc, invS, 0.0, cp,
                          hint + "__v%d" % n)
        if N == 1:
            var_all = vrow
        else:
            if var_all is None:
                var_all = used.fresh(out + "__varall")
            _copy2d(nodes, vrow, var_all, "f32", 1, cp, cp, cp, 0,
                    n * cp, out_bytes=4 * NC)
    zNC = _zero_vec_f32(nodes, used, var_all, NC, hint, fma=_fma32_par)
    var = _tile32(nodes, used, "tile_max_f32", var_all, zNC, NC,
                  hint + "__varcl")
    aeps = _fma32_par(nodes, used, var, 1.0, eps, NC, hint + "__vpe")
    lo = eps
    hi = eps + _F16_MAX_SQ
    invstd = _rsqrt_piecewise_f32(nodes, used, aeps, NC, lo, hi,
                                  hint + "__is", iters=6, fma=_fma32_par)
    # Per-channel scale/bias as f32 vectors [N,cp].
    if scale_nm is None:
        scN = _fma32_par(nodes, used, mean, 0.0, 1.0, NC, hint + "__ones")
    else:
        sc1 = used.fresh(out + "__sc1")
        nodes.append({"op": "dense_f16_f32", "in": [scale_nm],
                      "out": sc1, "len": cp})
        if N == 1:
            scN = sc1
        else:
            scN = used.fresh(out + "__scN")
            for n in range(N):
                _copy2d(nodes, sc1, scN, "f32", 1, cp, cp, cp, 0,
                        n * cp, out_bytes=4 * NC)
    if bias_nm is None:
        biN = _zero_vec_f32(nodes, used, mean, NC, hint + "__bias0",
                            fma=_fma32_par)
    else:
        bi1 = used.fresh(out + "__bi1")
        nodes.append({"op": "dense_f16_f32", "in": [bias_nm],
                      "out": bi1, "len": cp})
        if N == 1:
            biN = bi1
        else:
            biN = used.fresh(out + "__biN")
            for n in range(N):
                _copy2d(nodes, bi1, biN, "f32", 1, cp, cp, cp, 0,
                        n * cp, out_bytes=4 * NC)
    a_aff = _tile32(nodes, used, "tile_mul_f32", invstd, scN, NC,
                    hint + "__a")
    ma = _tile32(nodes, used, "tile_mul_f32", mean, a_aff, NC,
                 hint + "__ma")
    b_aff = _tile32(nodes, used, "tile_sub_f32", biN, ma, NC,
                    hint + "__b")
    if C < cp:
        mask1 = _const_f32_input(
            used, [1.0 if c < C else 0.0 for c in range(cp)],
            out + "__mask")
        maskN = _tile_rows_f32(nodes, used, mask1, N, cp,
                               hint + "__mtile")
        a_aff = _tile32(nodes, used, "tile_mul_f32", a_aff, maskN, NC,
                        hint + "__am")
        b_aff = _tile32(nodes, used, "tile_mul_f32", b_aff, maskN, NC,
                        hint + "__bm")
    # Pixel-banded affine: bounded temp buffers.
    out_bytes = 2 * total * cp
    for n in range(N):
        if N == 1:
            an, bn = a_aff, b_aff
        else:
            an = used.fresh(out + "__an%d" % n)
            bn = used.fresh(out + "__bn%d" % n)
            _copy2d(nodes, a_aff, an, "f32", 1, cp, cp, cp,
                    n * cp, 0, out_bytes=4 * cp)
            _copy2d(nodes, b_aff, bn, "f32", 1, cp, cp, cp,
                    n * cp, 0, out_bytes=4 * cp)
        a_tile = _tile_rows_f32(nodes, used, an, B, cp,
                                hint + "__at%d" % n)
        b_tile = _tile_rows_f32(nodes, used, bn, B, cp,
                                hint + "__bt%d" % n)
        for s0, cnt in _bands(S, limit=B):
            L = cnt * cp
            xb16 = used.fresh(out + "__xb%d_%d" % (n, s0))
            _copy2d(nodes, x, xb16, "f16", cnt, cp, cp, cp,
                    (n * S + s0) * cp, 0, out_bytes=2 * L)
            xb32 = used.fresh(out + "__x32b%d_%d" % (n, s0))
            nodes.append({"op": "dense_f16_f32", "in": [xb16],
                          "out": xb32, "len": L})
            prod = _tile32(nodes, used, "tile_mul_f32", xb32, a_tile, L,
                           hint + "__p%d_%d" % (n, s0))
            yb = _tile32(nodes, used, "tile_add_f32", prod, b_tile, L,
                         hint + "__y%d_%d" % (n, s0))
            if C < cp:
                zL = _zero_vec_f32(nodes, used, yb, L,
                                   hint + "__z%d_%d" % (n, s0),
                                   fma=_fma32_par)
                yb = _tile32(nodes, used, "tile_add_f32", yb, zL, L,
                             hint + "__yn%d_%d" % (n, s0))
            y16 = used.fresh(out + "__y16_%d_%d" % (n, s0))
            nodes.append({"op": "dense_f32_f16", "in": [yb],
                          "out": y16, "len": L})
            _copy2d(nodes, y16, out, "f16", cnt, cp, cp, cp, 0,
                    (n * S + s0) * cp, out_bytes=out_bytes)


def _expand_lrn(nd, nodes, used):
    x = _in1(nd)
    out = _out(nd)
    _dtype(nd)
    N = _pos(nd, "N"); C = _pos(nd, "C")
    H = _pos(nd, "H"); W = _pos(nd, "W")
    cp = _cp_of(nd, C)
    size = _pos(nd, "size")
    alpha = float(nd.get("alpha", 1e-4))
    beta = float(nd.get("beta", 0.75))
    bias = float(nd.get("bias", 1.0))
    if not (math.isfinite(alpha) and alpha >= 0.0):
        _err(nd, "alpha=%r must be finite and >= 0" % (alpha,))
    if not (math.isfinite(bias) and bias > 0.0):
        _err(nd, "bias=%r must be finite and > 0" % (bias,))
    if beta not in (0.5, 0.75, 1.0, 1.5, 2.0):
        _err(nd, "beta=%r unsupported (supported: 0.5, 0.75, 1.0, 1.5, 2.0)"
             % (beta,))
    left = (size - 1) // 2
    right = size - 1 - left
    total = N * H * W
    if total * cp > 512 * 65535:
        _err(nd, "tensor too large for dense cvt dispatch (%d elems)" %
             (total * cp))
    hint = out + "__lrn"
    s_lo = bias
    s_hi = bias + alpha * _F16_MAX_SQ
    if not math.isfinite(s_hi):
        _err(nd, "scale upper bound overflows f32 (alpha=%r bias=%r)"
             % (alpha, bias))
    if beta == 0.75:
        t_lo = bias ** 1.5
        t_hi = s_hi ** 1.5
        if not (math.isfinite(t_lo) and math.isfinite(t_hi) and t_lo > 0.0):
            _err(nd, "s^1.5 range overflows/underflows f32")
    else:
        t_lo = t_hi = None
    mask1 = None
    if C < cp:
        mask1 = _const_f32_input(
            used, [1.0 if c < C else 0.0 for c in range(cp)],
            out + "__mask")
    invb_const = (float(np.float32(bias) ** (-beta))
                  if alpha == 0.0 else None)
    B = min(total, MAX_ROWS, max(1, 262144 // cp))
    out_bytes = 2 * total * cp
    shifts = [k for k in range(-left, right + 1) if abs(k) < C]
    for base, cnt in _bands(total, limit=B):
        L = cnt * cp
        xb16 = used.fresh(out + "__xb%d" % base)
        _copy2d(nodes, x, xb16, "f16", cnt, cp, cp, cp, base * cp, 0,
                out_bytes=2 * L)
        xb32 = used.fresh(out + "__x32b%d" % base)
        nodes.append({"op": "dense_f16_f32", "in": [xb16],
                      "out": xb32, "len": L})
        if mask1 is not None:
            maskb = _tile_rows_f32(nodes, used, mask1, cnt, cp,
                                   hint + "__mk%d" % base)
            xb32 = _tile32(nodes, used, "tile_mul_f32", xb32, maskb, L,
                           hint + "__xm%d" % base)
        sq = _tile32(nodes, used, "tile_mul_f32", xb32, xb32, L,
                     hint + "__sq%d" % base)
        ss = None
        for k in shifts:
            if k == 0:
                part = sq
            else:
                count = C - abs(k)
                if count <= 0:
                    continue
                part = used.fresh(out + "__sh%d_%d" % (base, k))
                _copy2d(nodes, sq, part, "f32", cnt, count, cp, cp,
                        max(0, k), max(0, -k), out_bytes=4 * L)
            if ss is None:
                ss = part
            else:
                ss = _tile32(nodes, used, "tile_add_f32", ss, part, L,
                             hint + "__ws%d_%d" % (base, k))
        if invb_const is not None:
            invb = _fma32_par(nodes, used, xb32, 0.0, invb_const, L,
                              hint + "__ic%d" % base)
        else:
            scale = _fma32_par(nodes, used, ss, alpha / float(size), bias, L,
                               hint + "__sc%d" % base)
            rs = _rsqrt_piecewise_f32(nodes, used, scale, L, s_lo, s_hi,
                                      hint + "__r%d" % base, iters=6,
                                      fma=_fma32_par)
            if beta == 0.5:
                invb = rs
            elif beta == 1.0:
                invb = _tile32(nodes, used, "tile_mul_f32", rs, rs, L,
                               hint + "__p2_%d" % base)
            elif beta == 1.5:
                r2 = _tile32(nodes, used, "tile_mul_f32", rs, rs, L,
                             hint + "__p2_%d" % base)
                invb = _tile32(nodes, used, "tile_mul_f32", r2, rs, L,
                               hint + "__p3_%d" % base)
            elif beta == 2.0:
                r2 = _tile32(nodes, used, "tile_mul_f32", rs, rs, L,
                             hint + "__p2_%d" % base)
                invb = _tile32(nodes, used, "tile_mul_f32", r2, r2, L,
                               hint + "__p4_%d" % base)
            else:  # 0.75: s^-0.75 = (s*sqrt(s))^-0.5
                sqrt_s = _tile32(nodes, used, "tile_mul_f32", scale, rs, L,
                                 hint + "__sqrt%d" % base)
                t = _tile32(nodes, used, "tile_mul_f32", scale, sqrt_s, L,
                            hint + "__t%d" % base)
                invb = _rsqrt_piecewise_f32(nodes, used, t, L, t_lo, t_hi,
                                            hint + "__rt%d" % base, iters=6,
                                            fma=_fma32_par)
        yb = _tile32(nodes, used, "tile_mul_f32", xb32, invb, L,
                     hint + "__y%d" % base)
        if mask1 is not None:
            zL = _zero_vec_f32(nodes, used, yb, L,
                               hint + "__z%d" % base, fma=_fma32_par)
            yb = _tile32(nodes, used, "tile_add_f32", yb, zL, L,
                         hint + "__yn%d" % base)
        y16 = used.fresh(out + "__y16_%d" % base)
        nodes.append({"op": "dense_f32_f16", "in": [yb], "out": y16,
                      "len": L})
        _copy2d(nodes, y16, out, "f16", cnt, cp, cp, cp, 0, base * cp,
                out_bytes=out_bytes)


# ---------------------------------------------------------------------------
# expand_ir entry
# ---------------------------------------------------------------------------
def expand_ir(ir):
    nodes_in = ir.get("nodes", [])
    if not any(nd.get("op") in OPS for nd in nodes_in):
        return ir
    used = set()
    for it in ir.get("inputs", []):
        if it.get("name"):
            used.add(it["name"])
    for nd in nodes_in:
        if nd.get("out"):
            used.add(nd["out"])
        for nm in nd.get("in", []) or []:
            if isinstance(nm, str):
                used.add(nm)
    names = _Names(used)
    out_nodes = []
    for nd in nodes_in:
        op = nd.get("op")
        if op not in OPS:
            out_nodes.append(nd)
            continue
        before = len(out_nodes)
        if op == "pad_reflect_f16":
            _expand_pad_reflect(nd, out_nodes, names)
        elif op == "pad_edge_f16":
            _expand_pad_edge(nd, out_nodes, names)
        elif op == "resize_nearest_f16":
            _expand_resize_nearest(nd, out_nodes, names)
        elif op == "reduce_f16":
            _expand_reduce(nd, out_nodes, names)
        elif op == "tile_div_bcast_f16":
            _expand_div_bcast(nd, out_nodes, names)
        elif op == "tile_exp_f16":
            _expand_tile_exp(nd, out_nodes, names)
        elif op == "softmax_f16":
            _expand_softmax(nd, out_nodes, names)
        elif op == "instance_norm_f16":
            _expand_instance_norm(nd, out_nodes, names)
        elif op == "lrn_f16":
            _expand_lrn(nd, out_nodes, names)
        if len(out_nodes) - before > MAX_TREE_NODES:
            _err(nd, "expansion produced >%d nodes" % MAX_TREE_NODES)
    new_ir = dict(ir)
    new_ir["nodes"] = out_nodes
    if names.inputs:
        new_ir["inputs"] = list(ir.get("inputs", [])) + names.inputs
    return new_ir


# ---------------------------------------------------------------------------
# small API helpers (kc-ir lowering convenience)
# ---------------------------------------------------------------------------
def pad_reflect(ctx, src, dst, n, h, w, c, pads=None, pt=0, pl=0, pb=0, pr=0,
                dtype="f16"):
    nd = {"op": "pad_reflect_f16", "in": [src], "out": dst, "N": n,
          "H": h, "W": w, "C": c, "dtype": dtype}
    if pads is not None:
        nd["pads"] = list(pads)
    else:
        nd.update(pt=pt, pl=pl, pb=pb, pr=pr)
    ctx.nodes.append(nd)
    return dst


def pad_edge(ctx, src, dst, n, h, w, c, pads=None, pt=0, pl=0, pb=0, pr=0,
             dtype="f16"):
    nd = {"op": "pad_edge_f16", "in": [src], "out": dst, "N": n,
          "H": h, "W": w, "C": c, "dtype": dtype}
    if pads is not None:
        nd["pads"] = list(pads)
    else:
        nd.update(pt=pt, pl=pl, pb=pb, pr=pr)
    ctx.nodes.append(nd)
    return dst


def resize_nearest(ctx, src, dst, n, h, w, c, oh, ow, scale_h=None,
                   scale_w=None, dtype="f16"):
    nd = {"op": "resize_nearest_f16", "in": [src], "out": dst, "N": n,
          "H": h, "W": w, "C": c, "OH": oh, "OW": ow, "dtype": dtype}
    if scale_h is not None:
        nd["scale_h"] = float(scale_h)
    if scale_w is not None:
        nd["scale_w"] = float(scale_w)
    ctx.nodes.append(nd)
    return dst


def reduce(ctx, src, dst, mode, outer, D, inner, dtype="f16"):
    ctx.nodes.append({"op": "reduce_f16", "in": [src], "out": dst,
                      "mode": mode, "outer": int(outer), "D": int(D),
                      "inner": int(inner), "dtype": dtype})
    return dst


def div_bcast(ctx, src, dst, length, scalar):
    ctx.nodes.append({"op": "tile_div_bcast_f16", "in": [src], "out": dst,
                      "len": int(length), "scalar": float(scalar)})
    return dst


def tile_exp_f16(ctx, src, dst, length, dtype="f16"):
    ctx.nodes.append({"op": "tile_exp_f16", "in": [src], "out": dst,
                      "len": int(length), "dtype": dtype})
    return dst


def softmax_f16(ctx, src, dst, rows, cols, cp, dtype="f16"):
    ctx.nodes.append({"op": "softmax_f16", "in": [src], "out": dst,
                      "rows": int(rows), "cols": int(cols), "cp": int(cp),
                      "dtype": dtype})
    return dst


def instance_norm_f16(ctx, src, dst, n, c, h, w, epsilon=1e-5, scale=None,
                      bias=None, cp=None, dtype="f16"):
    ins = [src]
    if scale is not None or bias is not None:
        ins.append(scale)
    if bias is not None:
        ins.append(bias)
    nd = {"op": "instance_norm_f16", "in": ins, "out": dst, "N": int(n),
          "C": int(c), "H": int(h), "W": int(w), "epsilon": float(epsilon),
          "dtype": dtype}
    if cp is not None:
        nd["Cp"] = int(cp)
    ctx.nodes.append(nd)
    return dst


def lrn_f16(ctx, src, dst, n, c, h, w, size, alpha=1e-4, beta=0.75,
            bias=1.0, cp=None, dtype="f16"):
    nd = {"op": "lrn_f16", "in": [src], "out": dst, "N": int(n),
          "C": int(c), "H": int(h), "W": int(w), "size": int(size),
          "alpha": float(alpha), "beta": float(beta), "bias": float(bias),
          "dtype": dtype}
    if cp is not None:
        nd["Cp"] = int(cp)
    ctx.nodes.append(nd)
    return dst


def selftest():
    # tiny structural selftest: expand pad_reflect / resize / reduce
    from types import SimpleNamespace
    def check(nd):
        ir = {"inputs": [{"name": "x", "bytes": 4096, "init": "in"}],
              "nodes": [nd], "outputs": [nd["out"]]}
        out = expand_ir(ir)
        assert out["nodes"], nd["op"]
        # all generated nodes must be primitive ops understood by GC
        prim = {"copy2d", "gather", "dense_f16_f32", "dense_f32_f16",
                "scale_f32", "zero", "fma_f32", "tile_add_f32",
                "tile_sub_f32", "tile_mul_f32", "tile_max_f32",
                "tile_min_f32", "tile_max_f16", "tile_min_f16"}
        for k in out["nodes"]:
            assert k["op"] in prim, (nd["op"], k["op"])
        return out["nodes"]
    n = check({"op": "pad_reflect_f16", "in": ["x"], "out": "y", "N": 1,
               "H": 4, "W": 4, "C": 8, "pads": [1, 1, 1, 1]})
    n = check({"op": "resize_nearest_f16", "in": ["x"], "out": "y", "N": 1,
               "H": 3, "W": 3, "C": 8, "OH": 6, "OW": 6})
    n = check({"op": "reduce_f16", "in": ["x"], "out": "y", "outer": 1,
               "D": 13, "inner": 1, "mode": "mean"})
    n = check({"op": "reduce_f16", "in": ["x"], "out": "y", "outer": 1,
               "D": 13, "inner": 8, "mode": "max"})
    n = check({"op": "reduce_f16", "in": ["x"], "out": "y", "outer": 1,
               "D": 13, "inner": 1, "mode": "prod"})
    n = check({"op": "reduce_f16", "in": ["x"], "out": "y", "outer": 1,
               "D": 13, "inner": 8, "mode": "prod"})
    n = check({"op": "tile_exp_f16", "in": ["x"], "out": "y", "len": 16})
    n = check({"op": "softmax_f16", "in": ["x"], "out": "y", "rows": 2,
               "cols": 4, "cp": 8})
    n = check({"op": "softmax_f16", "in": ["x"], "out": "y", "rows": 1,
               "cols": 48, "cp": 64})
    n = check({"op": "instance_norm_f16", "in": ["x"], "out": "y", "N": 1,
               "C": 8, "H": 4, "W": 4})
    n = check({"op": "lrn_f16", "in": ["x"], "out": "y", "N": 1, "C": 8,
               "H": 4, "W": 4, "size": 5})
    print("xmnpu_ops selftest: OK")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        selftest()
    else:
        ap.print_help()
