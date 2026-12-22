#!/usr/bin/env python3
"""xmnpu_layout_ops.py - NHWC layout primitives (task-41 P1-LAYOUT, kc-elem).

High-level layout IR nodes (``LAYOUT_OPS``) are pure structural ops; they are
expanded by :func:`expand_ir` into existing primitive nodes of
``xmnpu_graph_compiler.py`` (``copy2d`` and ``gather``), so no new ELF/kernel
is introduced.  ``compile_graph`` / ``interpret`` call ``expand_ir`` first.

Physical layout convention: NHWC contiguous, last axis C.  ``dtype`` is one of
``f16 | f32 | u8 | i8`` (default f16); element sizes 2/4/1/1.

High-level nodes (all take ``in=[src]"`` and ``out=``):
  layout_channel_pad        n,h,w,c_in,c_pad[,src_c],dtype
      src rows have physical stride src_c (default c_in); copy c_in channels
      into dst rows of stride c_pad (>= c_in); dst[c_in:c_pad] = 0.
  layout_channel_slice      n,h,w,c_in,c_out[,ch_off=0],dtype
      c_in = source physical row stride; copy channels [ch_off, ch_off+c_out)
      into packed dst rows of stride c_out.
  layout_channel_concat     n,h,w,cs,src_cs,dst_c[,dst_offsets],dtype
      in=[s0,s1,...]; each src_i physical row stride src_cs[i], copy cs[i]
      channels to dst channel offset dst_offsets[i] (default cumulative cs) in
      a dst of physical row stride dst_c (default max(off+cs)); untouched dst
      channels stay 0 (dst buffer zero-init).
  layout_channel_split      in=[src], outs=[o0,o1,...], n,h,w,c_in,parts
                            [,ch_offsets],dtype
      expands to one layout_channel_slice per part (c_in = src row stride).
  layout_transpose_nhwc_nchw  n,h,w,c[,src_c],dtype
      [n,h,w,src_c] -> [n,c,h,w] (channels 0..c-1; src may be padded).
  layout_transpose_nchw_nhwc  n,c,h,w[,dst_c],dtype
      [n,c,h,w] -> [n,h,w,dst_c] (dst_c default c; pad channels zero).
  layout_pixel_shuffle_nhwc n,h,w,c_out,r[,src_c],dtype
      src [n,h,w,src_c] (src_c >= c_out*r*r, default c_out*r*r) -> dst packed
      [n,h*r,w*r,c_out]; src channel oc*r*r+dy*r+dx -> dst[h*r+dy, w*r+dx, oc].
  layout_zero_pad_hw        n,h,w,c,pt,pb,pl,pr[,src_c],dtype
      NHWC H/W zero pad -> [n,h+pt+pb,w+pl+pr,c] (copy w*c per row when
      src_c==c, else per pixel; border stays 0).
  layout_zero_pad           n,h,w,c_in,c_out,pt,pb,pl,pr[,src_c],dtype
      combined H/W zero pad + channel pad (dst [n,H,W,c_out]).
  layout_transpose          dims,perm,dtype
      generic row-major permute for small tensors/ranks (adjacent-swap
      decomposition into copy2d, node-count capped); for NHWC<->NCHW use the
      specialised nodes above.

Python helper API for the lowering frontend (kc-ir): every function appends
one high-level node dict to ``ctx.nodes`` (duck-typed: ``ctx.nodes.append``)
and returns ``dst``.  ``channel_split`` appends one slice node per part.

Constraints (TMA 16-bit dims, see notes/xmnpu-layout-ops.md):
  copy2d: rows/src_row/dst_row each <= 60000/65535; wide copies auto-split by
          GC into <=512-element segments; row bands emitted when rows > 60000.
  gather: outer <= 60000 (banded), K <= 32 (conservative; larger r*c_out
          pixel-shuffle falls back to chunked plane gathers + per-row copy2d),
          D is u32 (not a TMA dim).
"""
import hashlib
import struct

LAYOUT_OPS = (
    "layout_channel_pad",
    "layout_channel_slice",
    "layout_channel_concat",
    "layout_channel_split",
    "layout_transpose_nhwc_nchw",
    "layout_transpose_nchw_nhwc",
    "layout_pixel_shuffle_nhwc",
    "layout_zero_pad_hw",
    "layout_zero_pad",
    "layout_transpose",
)

MAX_ROWS = 60000          # copy2d rows / gather outer are TMA u16 dims (<=65535)
MAX_DIM = 65535           # TMA dimension/stride (u16)
MAX_K = 32                # gather block y=K; stock tests cover K<=16, K=32 is
                          # the conservative cap here (fallback chunks at 32)
MAX_TRANSPOSE_NODES = 4096

_DT = {"f16": (2, 2), "f32": (4, 3), "u8": (1, 1), "i8": (1, 1)}


# ---------------------------------------------------------------------------
# low-level helpers
# ---------------------------------------------------------------------------
def _err(nd, msg):
    raise SystemExit("layout op %r out %r: %s" % (
        nd.get("op"), nd.get("out", nd.get("outs")), msg))


def _need(nd, key):
    if key not in nd or nd[key] is None:
        _err(nd, "missing field %r" % (key,))
    return nd[key]


def _pos(nd, key, lo=1):
    v = _need(nd, key)
    try:
        v = int(v)
    except Exception:
        _err(nd, "field %r=%r is not an integer" % (key, v))
    if v < lo:
        _err(nd, "field %r=%d must be >= %d" % (key, v, lo))
    return v


def _opt_int(nd, key, default, lo=0):
    v = nd.get(key, default)
    if v is None:
        v = default
    try:
        v = int(v)
    except Exception:
        _err(nd, "field %r=%r is not an integer" % (key, v))
    if v < lo:
        _err(nd, "field %r=%d must be >= %d" % (key, v, lo))
    return v


def _dtype(nd):
    dt = nd.get("dtype", "f16")
    if dt not in _DT:
        _err(nd, "dtype %r unsupported (f16/f32/u8/i8)" % (dt,))
    return dt


def _src_name(nd):
    ins = nd.get("in", [])
    if len(ins) != 1 or not ins[0]:
        _err(nd, "needs in=[src]", )
    return ins[0]


def _bands(total, limit=MAX_ROWS):
    res = []
    s = 0
    while s < total:
        k = min(limit, total - s)
        res.append((s, k))
        s += k
    return res


def _prod(xs):
    p = 1
    for x in xs:
        p *= x
    return p


def _copy2d(src, out, dtype, rows, copy, src_row, dst_row, src_off=0, dst_off=0,
            out_bytes=None):
    nd = {"op": "copy2d", "in": [src], "out": out, "dtype": dtype,
          "rows": int(rows), "copy": int(copy), "src_row": int(src_row),
          "dst_row": int(dst_row), "src_off": int(src_off), "dst_off": int(dst_off)}
    if out_bytes is not None:
        nd["out_bytes"] = int(out_bytes)
    return nd


def _copy2d_bands(src, out, dtype, rows, copy, src_row, dst_row,
                  src_off0=0, dst_off0=0, out_bytes=None):
    """Emit copy2d nodes, banding rows when rows > MAX_ROWS."""
    if src_row > MAX_DIM or dst_row > MAX_DIM:
        raise SystemExit(
            "layout copy2d: row stride src_row=%d/dst_row=%d > %d (TMA u16 limit)"
            % (src_row, dst_row, MAX_DIM))
    if copy < 1:
        raise SystemExit("layout copy2d: copy=%d must be >= 1" % copy)
    nodes = []
    for (p0, pn) in _bands(rows):
        nodes.append(_copy2d(src, out, dtype, pn, copy, src_row, dst_row,
                             src_off0 + p0 * src_row, dst_off0 + p0 * dst_row,
                             out_bytes=out_bytes))
    return nodes


def _gather(data, out, dtype, outer, D, inner, K, idx, src_off=0, dst_off=0):
    if dtype not in _DT:
        raise SystemExit("layout gather: dtype %r unsupported" % (dtype,))
    if len(idx) != K:
        raise SystemExit("layout gather: idx length %d != K=%d" % (len(idx), K))
    if K < 1 or K > MAX_K:
        raise SystemExit("layout gather: K=%d unsupported (1..%d; K>64 untested)"
                         % (K, MAX_K))
    if outer < 1 or outer > MAX_ROWS:
        raise SystemExit("layout gather: outer=%d unsupported (1..%d)"
                         % (outer, MAX_ROWS))
    D = int(D)
    if D < 1:
        raise SystemExit("layout gather: D=%d must be >= 1" % D)
    for v in idx:
        if int(v) < 0 or int(v) >= D:
            raise SystemExit("layout gather: index %d out of range D=%d" % (v, D))
    if inner < 1:
        raise SystemExit("layout gather: inner=%d must be >= 1" % inner)
    return {"op": "gather", "in": [data], "out": out, "dtype": dtype,
            "outer": int(outer), "D": D, "inner": int(inner), "K": int(K),
            "_idx": [int(v) for v in idx],
            "src_off": int(src_off), "dst_off": int(dst_off)}


class _NameGen:
    def __init__(self, used=()):
        self.used = set(used)

    def __call__(self, base):
        nm = base
        k = 0
        while nm in self.used:
            k += 1
            nm = "%s_%d" % (base, k)
        self.used.add(nm)
        return nm


# ---------------------------------------------------------------------------
# parse/validate (returns parsed dict; shared by helpers + expansion)
# ---------------------------------------------------------------------------
def _parse_common(nd):
    return dict(dt=_dtype(nd), n=_pos(nd, "n"), h=_pos(nd, "h"), w=_pos(nd, "w"))


def _parse_pad(nd):
    p = _parse_common(nd)
    p["c_in"] = _pos(nd, "c_in")
    p["c_pad"] = _pos(nd, "c_pad")
    p["src_c"] = _opt_int(nd, "src_c", p["c_in"], lo=1)
    if p["src_c"] < p["c_in"]:
        _err(nd, "src_c=%d < c_in=%d" % (p["src_c"], p["c_in"]))
    if p["c_pad"] < p["c_in"]:
        _err(nd, "c_pad=%d < c_in=%d" % (p["c_pad"], p["c_in"]))
    if p["src_c"] > MAX_DIM or p["c_pad"] > MAX_DIM:
        _err(nd, "row stride src_c=%d / c_pad=%d > %d (TMA u16 limit)"
             % (p["src_c"], p["c_pad"], MAX_DIM))
    return p


def _parse_slice(nd):
    p = _parse_common(nd)
    p["c_in"] = _pos(nd, "c_in")       # source physical row stride
    p["c_out"] = _pos(nd, "c_out")
    p["ch_off"] = _opt_int(nd, "ch_off", 0)
    if p["ch_off"] + p["c_out"] > p["c_in"]:
        _err(nd, "channel range [%d,%d) exceeds source row width c_in=%d"
             % (p["ch_off"], p["ch_off"] + p["c_out"], p["c_in"]))
    if p["c_in"] > MAX_DIM or p["c_out"] > MAX_DIM:
        _err(nd, "row stride c_in=%d / c_out=%d > %d (TMA u16 limit)"
             % (p["c_in"], p["c_out"], MAX_DIM))
    return p


def _parse_concat(nd):
    p = _parse_common(nd)
    ins = nd.get("in", [])
    if not ins:
        _err(nd, "needs in=[s0,s1,...]")
    cs = nd.get("cs")
    if cs is None:
        _err(nd, "missing field 'cs'")
    cs = [int(v) for v in cs]
    if len(cs) != len(ins):
        _err(nd, "len(cs)=%d != len(in)=%d" % (len(cs), len(ins)))
    if any(c < 1 for c in cs):
        _err(nd, "cs must all be >= 1")
    src_cs = nd.get("src_cs")
    src_cs = list(cs) if src_cs is None else [int(v) for v in src_cs]
    if len(src_cs) != len(cs):
        _err(nd, "len(src_cs) != len(cs)")
    for i, (c, sc) in enumerate(zip(cs, src_cs)):
        if sc < c:
            _err(nd, "src_cs[%d]=%d < cs[%d]=%d" % (i, sc, i, c))
        if sc > MAX_DIM or c > MAX_DIM:
            _err(nd, "row stride src_cs[%d]=%d / cs[%d]=%d > %d"
                 % (i, sc, i, c, MAX_DIM))
    dst_offsets = nd.get("dst_offsets")
    if dst_offsets is None:
        offs = []
        acc = 0
        for c in cs:
            offs.append(acc)
            acc += c
        dst_offsets = offs
    else:
        dst_offsets = [int(v) for v in dst_offsets]
        if len(dst_offsets) != len(cs):
            _err(nd, "len(dst_offsets) != len(cs)")
    if any(o < 0 for o in dst_offsets):
        _err(nd, "dst_offsets must be >= 0")
    dst_c = nd.get("dst_c")
    need = max(o + c for o, c in zip(dst_offsets, cs))
    dst_c = need if dst_c is None else int(dst_c)
    if dst_c < need:
        _err(nd, "dst_c=%d < max(dst_offset+cs)=%d" % (dst_c, need))
    if dst_c > MAX_DIM:
        _err(nd, "dst_c=%d > %d (TMA u16 limit)" % (dst_c, MAX_DIM))
    p.update(in_names=list(ins), cs=cs, src_cs=src_cs, dst_c=dst_c,
             dst_offsets=dst_offsets)
    return p


def _parse_split(nd):
    p = _parse_common(nd)
    outs = nd.get("outs")
    if not outs:
        _err(nd, "needs outs=[o0,o1,...]")
    parts = nd.get("parts")
    if parts is None:
        _err(nd, "missing field 'parts'")
    parts = [int(v) for v in parts]
    if len(parts) != len(outs):
        _err(nd, "len(parts)=%d != len(outs)=%d" % (len(parts), len(outs)))
    if any(c < 1 for c in parts):
        _err(nd, "parts must all be >= 1")
    c_in = _pos(nd, "c_in")
    ch_offsets = nd.get("ch_offsets")
    if ch_offsets is None:
        offs = []
        acc = 0
        for c in parts:
            offs.append(acc)
            acc += c
        ch_offsets = offs
    else:
        ch_offsets = [int(v) for v in ch_offsets]
        if len(ch_offsets) != len(parts):
            _err(nd, "len(ch_offsets) != len(parts)")
    for o, c, off in zip(outs, parts, ch_offsets):
        if not o:
            _err(nd, "empty out name")
        if off < 0 or off + c > c_in:
            _err(nd, "part %r [%d,%d) exceeds c_in=%d" % (o, off, off + c, c_in))
    p.update(outs=list(outs), parts=parts, ch_offsets=ch_offsets, c_in=c_in)
    return p


def _parse_nhwc_nchw(nd):
    p = _parse_common(nd)
    p["c"] = _pos(nd, "c")
    p["src_c"] = _opt_int(nd, "src_c", p["c"], lo=1)
    if p["src_c"] < p["c"]:
        _err(nd, "src_c=%d < c=%d" % (p["src_c"], p["c"]))
    if p["c"] > MAX_DIM:
        _err(nd, "c=%d > %d" % (p["c"], MAX_DIM))
    return p


def _parse_nchw_nhwc(nd):
    p = dict(dt=_dtype(nd), n=_pos(nd, "n"), c=_pos(nd, "c"),
             h=_pos(nd, "h"), w=_pos(nd, "w"))
    p["dst_c"] = _opt_int(nd, "dst_c", p["c"], lo=1)
    if p["dst_c"] < p["c"]:
        _err(nd, "dst_c=%d < c=%d" % (p["dst_c"], p["c"]))
    if p["dst_c"] > MAX_DIM:
        _err(nd, "dst_c=%d > %d" % (p["dst_c"], MAX_DIM))
    return p


def _parse_pixel_shuffle(nd):
    p = _parse_common(nd)
    p["c_out"] = _pos(nd, "c_out")
    p["r"] = _pos(nd, "r")
    c_in = p["c_out"] * p["r"] * p["r"]
    p["c_in"] = c_in
    p["src_c"] = _opt_int(nd, "src_c", c_in, lo=1)
    if p["src_c"] < c_in:
        _err(nd, "src_c=%d < c_out*r*r=%d" % (p["src_c"], c_in))
    K = p["r"] * p["c_out"]
    fast = (p["r"] == 1) or (K <= MAX_K)
    if not fast:
        # fallback path: gather plane K=chunk (<=MAX_K) + per-row copy2d
        if c_in > MAX_DIM:
            _err(nd, "src_c=%d > %d for r*c_out fallback" % (p["src_c"], MAX_DIM))
        if p["r"] * p["c_out"] > MAX_DIM:
            _err(nd, "r*c_out=%d > %d" % (K, MAX_DIM))
        if p["c_out"] > MAX_DIM:
            _err(nd, "c_out=%d > %d" % (p["c_out"], MAX_DIM))
    p["K"] = K
    p["fast"] = fast
    return p


def _parse_zero_pad(nd, has_c_in=False):
    p = _parse_common(nd)
    if has_c_in:
        p["c_in"] = _pos(nd, "c_in")
        p["c_out"] = _pos(nd, "c_out")
        p["src_c"] = _opt_int(nd, "src_c", p["c_in"], lo=1)
        if p["src_c"] < p["c_in"]:
            _err(nd, "src_c=%d < c_in=%d" % (p["src_c"], p["c_in"]))
        if p["c_out"] < 1 or p["c_out"] > MAX_DIM:
            _err(nd, "c_out=%d invalid (1..%d)" % (p["c_out"], MAX_DIM))
        c = p["c_in"]
    else:
        p["c"] = _pos(nd, "c")
        p["c_in"] = p["c_out"] = p["c"]
        p["src_c"] = _opt_int(nd, "src_c", p["c"], lo=1)
        if p["src_c"] < p["c"]:
            _err(nd, "src_c=%d < c=%d" % (p["src_c"], p["c"]))
        c = p["c"]
    p["pt"] = _opt_int(nd, "pt", 0)
    p["pb"] = _opt_int(nd, "pb", 0)
    p["pl"] = _opt_int(nd, "pl", 0)
    p["pr"] = _opt_int(nd, "pr", 0)
    p["H"] = p["h"] + p["pt"] + p["pb"]
    p["W"] = p["w"] + p["pl"] + p["pr"]
    if p["src_c"] > MAX_DIM or c > MAX_DIM:
        _err(nd, "row stride src_c=%d / c=%d > %d (TMA u16 limit)"
             % (p["src_c"], c, MAX_DIM))
    return p


def _parse_transpose(nd):
    p = dict(dt=_dtype(nd))
    dims = nd.get("dims")
    perm = nd.get("perm")
    if dims is None or perm is None:
        _err(nd, "needs dims and perm")
    dims = [int(v) for v in dims]
    perm = [int(v) for v in perm]
    if not dims or len(perm) != len(dims):
        _err(nd, "dims/perm length mismatch")
    if len(dims) > 5:
        _err(nd, "rank %d too large for layout_transpose (<=5)" % len(dims))
    if any(d < 1 for d in dims):
        _err(nd, "dims must all be >= 1")
    if sorted(perm) != list(range(len(dims))):
        _err(nd, "perm %r is not a permutation of range(%d)" % (perm, len(dims)))
    p["dims"] = dims
    p["perm"] = perm
    return p


# ---------------------------------------------------------------------------
# expansion into primitive nodes
# ---------------------------------------------------------------------------
def _ex_pad(nd, gen):
    p = _parse_pad(nd)
    src = _src_name(nd)
    out = _need(nd, "out")
    rows = p["n"] * p["h"] * p["w"]
    ob = rows * p["c_pad"] * _DT[p["dt"]][0]
    return _copy2d_bands(src, out, p["dt"], rows, p["c_in"], p["src_c"],
                         p["c_pad"], 0, 0, out_bytes=ob)


def _ex_slice(nd, gen):
    p = _parse_slice(nd)
    src = _src_name(nd)
    out = _need(nd, "out")
    rows = p["n"] * p["h"] * p["w"]
    ob = rows * p["c_out"] * _DT[p["dt"]][0]
    return _copy2d_bands(src, out, p["dt"], rows, p["c_out"], p["c_in"],
                         p["c_out"], p["ch_off"], 0, out_bytes=ob)


def _ex_concat(nd, gen):
    p = _parse_concat(nd)
    out = _need(nd, "out")
    rows = p["n"] * p["h"] * p["w"]
    ob = rows * p["dst_c"] * _DT[p["dt"]][0]
    nodes = []
    for i, src in enumerate(p["in_names"]):
        nodes += _copy2d_bands(src, out, p["dt"], rows, p["cs"][i],
                               p["src_cs"][i], p["dst_c"], 0,
                               p["dst_offsets"][i], out_bytes=ob)
    return nodes


def _ex_split(nd, gen):
    p = _parse_split(nd)
    src = _src_name(nd)
    out = nd.get("out")
    nodes = []
    for i, o in enumerate(p["outs"]):
        sub = {"op": "layout_channel_slice", "in": [src], "out": o,
               "n": p["n"], "h": p["h"], "w": p["w"], "c_in": p["c_in"],
               "c_out": p["parts"][i], "ch_off": p["ch_offsets"][i],
               "dtype": p["dt"]}
        nodes.extend(_ex_slice(sub, gen))
    return nodes


def _ex_nhwc_nchw(nd, gen):
    p = _parse_nhwc_nchw(nd)
    src = _src_name(nd)
    out = _need(nd, "out")
    n, h, w, c = p["n"], p["h"], p["w"], p["c"]
    hw = h * w
    ob = n * c * hw * _DT[p["dt"]][0]
    nodes = []
    for nn in range(n):
        for ci in range(c):
            for (p0, pn) in _bands(hw):
                nodes.append(_copy2d(
                    src, out, p["dt"], pn, 1, p["src_c"], 1,
                    (nn * hw + p0) * p["src_c"] + ci,
                    (nn * c + ci) * hw + p0, out_bytes=ob))
    return nodes


def _ex_nchw_nhwc(nd, gen):
    p = _parse_nchw_nhwc(nd)
    src = _src_name(nd)
    out = _need(nd, "out")
    n, c, h, w = p["n"], p["c"], p["h"], p["w"]
    hw = h * w
    dc = p["dst_c"]
    ob = n * hw * dc * _DT[p["dt"]][0]
    nodes = []
    for nn in range(n):
        for ci in range(c):
            for (p0, pn) in _bands(hw):
                nodes.append(_copy2d(
                    src, out, p["dt"], pn, 1, 1, dc,
                    (nn * c + ci) * hw + p0,
                    (nn * hw + p0) * dc + ci, out_bytes=ob))
    return nodes


def _ex_pixel_shuffle(nd, gen):
    p = _parse_pixel_shuffle(nd)
    src = _src_name(nd)
    out = _need(nd, "out")
    n, h, w, r, c_out, src_c, dt = (p["n"], p["h"], p["w"], p["r"],
                                    p["c_out"], p["src_c"], p["dt"])
    c_in = c_out * r * r
    if r == 1:
        rows = n * h * w
        ob = rows * c_out * _DT[dt][0]
        return _copy2d_bands(src, out, dt, rows, c_out, src_c, c_out, 0, 0,
                             out_bytes=ob)
    K = r * c_out
    if p["fast"]:
        # one gather per (n, h, dy): output row [w*r, c_out] contiguous
        nodes = []
        for nn in range(n):
            for hh in range(h):
                row_off = (nn * h * w + hh * w) * src_c
                for dy in range(r):
                    idx = [((k % c_out) * r * r + dy * r + (k // c_out))
                           for k in range(K)]
                    for (x0, xb) in _bands(w):
                        nodes.append(_gather(
                            src, out, dt, outer=xb, D=src_c, inner=1, K=K,
                            idx=idx, src_off=row_off + x0 * src_c,
                            dst_off=((nn * h * r + hh * r + dy) * (w * r)
                                     + x0 * r) * c_out))
        return nodes
    # fallback: per-(n,h,dy,dx[,oc chunk]) plane gather + per-row copy2d into
    # interleaved columns of the destination row.
    nodes = []
    ob = n * (h * r) * (w * r) * c_out * _DT[dt][0]
    for nn in range(n):
        for hh in range(h):
            for dy in range(r):
                for dx in range(r):
                    pi = dy * r + dx
                    row_dst = ((nn * h * r + hh * r + dy) * (w * r)) * c_out
                    for oc0 in range(0, c_out, MAX_K):
                        chunk = min(MAX_K, c_out - oc0)
                        tmp = gen("%s__ps_n%d_h%d_d%d%d_c%d"
                                  % (out, nn, hh, dy, dx, oc0))
                        idx = [(oc0 + k) * r * r + pi for k in range(chunk)]
                        nodes.append(_gather(
                            src, tmp, dt, outer=w, D=src_c, inner=1, K=chunk,
                            idx=idx, src_off=(nn * h * w + hh * w) * src_c,
                            dst_off=0))
                        nodes.append(_copy2d(
                            tmp, out, dt, rows=w, copy=chunk, src_row=chunk,
                            dst_row=r * c_out, src_off=0,
                            dst_off=row_dst + dx * c_out + oc0, out_bytes=ob))
    return nodes


def _ex_zero_pad_hw(nd, gen):
    return _ex_zero_pad_common(nd, gen, has_c_in=False)


def _ex_zero_pad(nd, gen):
    return _ex_zero_pad_common(nd, gen, has_c_in=True)


def _ex_zero_pad_common(nd, gen, has_c_in):
    p = _parse_zero_pad(nd, has_c_in=has_c_in)
    src = _src_name(nd)
    out = _need(nd, "out")
    n, h, w, c_in, c_out = p["n"], p["h"], p["w"], p["c_in"], p["c_out"]
    src_c, dt = p["src_c"], p["dt"]
    pt, pl, H, W = p["pt"], p["pl"], p["H"], p["W"]
    ob = n * H * W * c_out * _DT[dt][0]
    nodes = []
    if src_c == c_in and c_in == c_out and w * c_in <= MAX_DIM \
            and W * c_out <= MAX_DIM:
        # row path: copy=w*c per source row (contiguous), banded over h
        for nn in range(n):
            for (y0, yn) in _bands(h):
                nodes.append(_copy2d(
                    src, out, dt, rows=yn, copy=w * c_in, src_row=w * c_in,
                    dst_row=W * c_out,
                    src_off=(nn * h + y0) * w * c_in,
                    dst_off=((nn * H + pt + y0) * W + pl) * c_out,
                    out_bytes=ob))
        return nodes
    # per-pixel path: rows = w pixels of one source row, stride src_c -> c_out
    for nn in range(n):
        for yy in range(h):
            for (x0, xn) in _bands(w):
                nodes.append(_copy2d(
                    src, out, dt, rows=xn, copy=c_in, src_row=src_c,
                    dst_row=c_out,
                    src_off=((nn * h + yy) * w + x0) * src_c,
                    dst_off=((nn * H + pt + yy) * W + pl + x0) * c_out,
                    out_bytes=ob))
    return nodes


def _emit_swap(srcname, dstname, dtype, dims_now, i, nd, out_bytes=None):
    """Swap adjacent axes i,i+1 of tensor ``dims_now`` (flat -> flat)."""
    r = len(dims_now)
    A = dims_now[i]
    B = dims_now[i + 1]
    O = _prod(dims_now[:i])
    I = _prod(dims_now[i + 2:])
    if I > MAX_DIM:
        _err(nd, "transpose inner stride I=%d > %d (unsupported)" % (I, MAX_DIM))
    opt1 = None
    opt2 = None
    if A * I <= MAX_DIM:
        bands_b = len(_bands(B))
        opt1 = O * A * bands_b
    if B * I <= MAX_DIM:
        bands_a = len(_bands(A))
        opt2 = O * B * bands_a
    if opt1 is None and opt2 is None:
        _err(nd, "transpose adjacent swap A=%d B=%d I=%d: row strides %d/%d > %d"
             % (A, B, I, A * I, B * I, MAX_DIM))
    nodes = []
    if opt1 is not None and (opt2 is None or opt1 <= opt2):
        # loop (o, a): rows = B bands, copy = I
        for o in range(O):
            for a in range(A):
                base_src = (o * A + a) * B * I
                base_dst = (o * B * A + a) * I
                for (b0, bn) in _bands(B):
                    nodes.append(_copy2d(
                        srcname, dstname, dtype, rows=bn, copy=I,
                        src_row=I, dst_row=A * I,
                        src_off=base_src + b0 * I,
                        dst_off=base_dst + b0 * A * I, out_bytes=out_bytes))
    else:
        # loop (o, b): rows = A bands, copy = I
        for o in range(O):
            for b in range(B):
                base_src = (o * A * B + b) * I
                base_dst = (o * B + b) * A * I
                for (a0, an) in _bands(A):
                    nodes.append(_copy2d(
                        srcname, dstname, dtype, rows=an, copy=I,
                        src_row=B * I, dst_row=I,
                        src_off=base_src + a0 * B * I,
                        dst_off=base_dst + a0 * I, out_bytes=out_bytes))
    return nodes


def _ex_transpose(nd, gen):
    p = _parse_transpose(nd)
    src = _src_name(nd)
    out = _need(nd, "out")
    dims = p["dims"]
    perm = p["perm"]
    r = len(dims)
    target = list(perm)
    cur = list(range(r))
    cur_dims = list(dims)
    pos = {a: k for k, a in enumerate(target)}
    swaps = []
    while cur != target:
        found = False
        for i in range(r - 1):
            if pos[cur[i]] > pos[cur[i + 1]]:
                swaps.append((list(cur_dims), i))
                cur[i], cur[i + 1] = cur[i + 1], cur[i]
                cur_dims = [dims[a] for a in cur]
                found = True
                break
        if not found:
            break
    if cur != target:
        _err(nd, "internal: cannot decompose perm")
    if not swaps:
        # identity permutation: straight copy
        total = _prod(dims)
        return _copy2d_bands(src, out, p["dt"], total, 1, 1, 1, 0, 0)
    # estimate node count first (adjacent swap row stride feasibility)
    est = 0
    for dims_now, i in swaps:
        A = dims_now[i]
        B = dims_now[i + 1]
        O = _prod(dims_now[:i])
        I = _prod(dims_now[i + 2:])
        if I > MAX_DIM or (A * I > MAX_DIM and B * I > MAX_DIM):
            _err(nd, "transpose dims=%r perm=%r: adjacent swap A=%d B=%d I=%d "
                 "exceeds TMA row stride limit %d" % (dims, perm, A, B, I, MAX_DIM))
        c1 = O * A * len(_bands(B)) if A * I <= MAX_DIM else None
        c2 = O * B * len(_bands(A)) if B * I <= MAX_DIM else None
        est += min(x for x in (c1, c2) if x is not None)
    if est > MAX_TRANSPOSE_NODES:
        _err(nd, "transpose dims=%r perm=%r needs ~%d copy2d nodes (> %d cap); "
             "use transpose_nhwc_nchw / pixel_shuffle_nhwc or fold the layout "
             "into metadata" % (dims, perm, est, MAX_TRANSPOSE_NODES))
    nodes = []
    srcname = src
    total_bytes = _prod(dims) * _DT[p["dt"]][0]
    for k, (dims_now, i) in enumerate(swaps):
        last = (k == len(swaps) - 1)
        dstname = out if last else gen("%s__t%d" % (out, k))
        nodes += _emit_swap(srcname, dstname, p["dt"], dims_now, i, nd,
                            out_bytes=total_bytes)
        srcname = dstname
    return nodes


_EXPAND = {
    "layout_channel_pad": _ex_pad,
    "layout_channel_slice": _ex_slice,
    "layout_channel_concat": _ex_concat,
    "layout_channel_split": _ex_split,
    "layout_transpose_nhwc_nchw": _ex_nhwc_nchw,
    "layout_transpose_nchw_nhwc": _ex_nchw_nhwc,
    "layout_pixel_shuffle_nhwc": _ex_pixel_shuffle,
    "layout_zero_pad_hw": _ex_zero_pad_hw,
    "layout_zero_pad": _ex_zero_pad,
    "layout_transpose": _ex_transpose,
}


def validate_node(nd):
    """Validate one high-level layout node (raises SystemExit with a diagnostic)."""
    op = nd.get("op")
    if op not in _EXPAND:
        raise SystemExit("not a layout op: %r" % (op,))
    if op == "layout_channel_pad":
        _parse_pad(nd)
    elif op == "layout_channel_slice":
        _parse_slice(nd)
    elif op == "layout_channel_concat":
        _parse_concat(nd)
    elif op == "layout_channel_split":
        _parse_split(nd)
    elif op == "layout_transpose_nhwc_nchw":
        _parse_nhwc_nchw(nd)
    elif op == "layout_transpose_nchw_nhwc":
        _parse_nchw_nhwc(nd)
    elif op == "layout_pixel_shuffle_nhwc":
        _parse_pixel_shuffle(nd)
    elif op == "layout_zero_pad_hw":
        _parse_zero_pad(nd, has_c_in=False)
    elif op == "layout_zero_pad":
        _parse_zero_pad(nd, has_c_in=True)
    elif op == "layout_transpose":
        _parse_transpose(nd)
    return nd


def expand_ir(ir):
    """Return a copy of ``ir`` with all layout nodes expanded to primitives."""
    nodes = ir.get("nodes", [])
    if not any(nd.get("op") in _EXPAND for nd in nodes):
        return ir
    used = set()
    for it in ir.get("inputs", []):
        if it.get("name"):
            used.add(it["name"])
    for nd in nodes:
        if nd.get("out"):
            used.add(nd["out"])
        for o in (nd.get("outs") or []):
            if o:
                used.add(o)
        if nd.get("op") == "gather" and nd.get("out"):
            used.add(nd["out"] + "__idx")
    gen = _NameGen(used)
    out_nodes = []
    for nd in nodes:
        op = nd.get("op")
        fn = _EXPAND.get(op)
        if fn is not None:
            if "out" not in nd and op != "layout_channel_split":
                _err(nd, "missing field 'out'")
            out_nodes.extend(fn(nd, gen))
        else:
            out_nodes.append(nd)
    # Materialise gather index vectors as explicit hex input buffers (one per
    # distinct index vector; GC hashes the gather <out>__idx name per parent
    # buffer, so sharing one name across different vectors would collide).
    idx_by_raw = {}
    idx_name_by_raw = {}
    existing = {}
    for it in ir.get("inputs", []):
        if it.get("name"):
            existing[it["name"]] = it.get("init")
    new_ir = dict(ir)
    for nd in out_nodes:
        if "_idx" not in nd:
            continue
        idx = nd.pop("_idx")
        K = int(nd["K"])
        if len(idx) != K:
            raise SystemExit("layout gather: idx length %d != K=%d" % (len(idx), K))
        raw = struct.pack("<%di" % K, *idx)
        if raw not in idx_name_by_raw:
            nm = "__lo_idx_" + hashlib.md5(raw).hexdigest()[:12]
            k = 0
            while nm in existing or nm in idx_by_raw:
                k += 1
                nm = "__lo_idx_%s_%d" % (hashlib.md5(raw).hexdigest()[:12], k)
            idx_name_by_raw[raw] = nm
            idx_by_raw[nm] = raw
        nm = idx_name_by_raw[raw]
        nd["in"] = [nd["in"][0], nm]
    if idx_by_raw:
        new_inputs = [dict(it) for it in ir.get("inputs", [])]
        for nm, raw in idx_by_raw.items():
            new_inputs.append({"name": nm, "bytes": len(raw),
                               "init": "hex:" + raw.hex()})
        new_ir["inputs"] = new_inputs
    new_ir["nodes"] = out_nodes
    return new_ir


# ---------------------------------------------------------------------------
# frontend helper API (kc-ir lowering): append one high-level node to ctx.nodes
# ---------------------------------------------------------------------------
def _append(ctx, nd):
    if ctx is None:
        raise SystemExit("layout helper: ctx is None (need ctx.nodes.append)")
    validate_node(nd)
    ctx.nodes.append(nd)
    return nd.get("out", nd.get("outs"))


def channel_pad(ctx, src, dst, n, h, w, c_in, c_pad, dtype="f16", src_c=None):
    nd = {"op": "layout_channel_pad", "in": [src], "out": dst, "n": n, "h": h,
          "w": w, "c_in": c_in, "c_pad": c_pad, "dtype": dtype}
    if src_c is not None:
        nd["src_c"] = src_c
    return _append(ctx, nd)


def channel_slice(ctx, src, dst, n, h, w, c_in, c_out, ch_off=0, dtype="f16",
                  src_c=None):
    # c_in = source physical row stride; src_c kept as alias accepted by callers
    if src_c is not None:
        if c_in is None:
            c_in = src_c
        elif int(src_c) != int(c_in):
            raise SystemExit("channel_slice: c_in=%r and src_c=%r differ; pass "
                             "the source physical row stride as c_in" % (c_in, src_c))
    nd = {"op": "layout_channel_slice", "in": [src], "out": dst, "n": n, "h": h,
          "w": w, "c_in": c_in, "c_out": c_out, "ch_off": ch_off,
          "dtype": dtype}
    return _append(ctx, nd)


def channel_concat(ctx, srcs, dst, n, h, w, cs=None, dtype="f16", src_cs=None,
                   dst_c=None, dst_offsets=None):
    if cs is None:
        if src_cs is None:
            raise SystemExit("channel_concat: need cs=[channels per src]")
        cs = list(src_cs)
    nd = {"op": "layout_channel_concat", "in": list(srcs), "out": dst,
          "n": n, "h": h, "w": w, "cs": list(cs), "dtype": dtype}
    if src_cs is not None:
        nd["src_cs"] = list(src_cs)
    if dst_c is not None:
        nd["dst_c"] = dst_c
    if dst_offsets is not None:
        nd["dst_offsets"] = list(dst_offsets)
    return _append(ctx, nd)


def channel_split(ctx, src, outs, n, h, w, c_in, parts, dtype="f16",
                  ch_offsets=None):
    outs = list(outs)
    parts = list(parts)
    if ch_offsets is None:
        offs = []
        acc = 0
        for c in parts:
            offs.append(acc)
            acc += c
        ch_offsets = offs
    for i, o in enumerate(outs):
        channel_slice(ctx, src, o, n, h, w, c_in, parts[i],
                      ch_off=ch_offsets[i], dtype=dtype)
    return outs


def transpose_nhwc_nchw(ctx, src, dst, n, h, w, c, dtype="f16", src_c=None):
    nd = {"op": "layout_transpose_nhwc_nchw", "in": [src], "out": dst,
          "n": n, "h": h, "w": w, "c": c, "dtype": dtype}
    if src_c is not None:
        nd["src_c"] = src_c
    return _append(ctx, nd)


def transpose_nchw_nhwc(ctx, src, dst, n, c, h, w, dtype="f16", dst_c=None):
    nd = {"op": "layout_transpose_nchw_nhwc", "in": [src], "out": dst,
          "n": n, "c": c, "h": h, "w": w, "dtype": dtype}
    if dst_c is not None:
        nd["dst_c"] = dst_c
    return _append(ctx, nd)


def pixel_shuffle_nhwc(ctx, src, dst, n, h, w, c_out, r, dtype="f16",
                       src_c=None):
    nd = {"op": "layout_pixel_shuffle_nhwc", "in": [src], "out": dst,
          "n": n, "h": h, "w": w, "c_out": c_out, "r": r, "dtype": dtype}
    if src_c is not None:
        nd["src_c"] = src_c
    return _append(ctx, nd)


def zero_pad_hw(ctx, src, dst, n, h, w, c, pt=0, pb=0, pl=0, pr=0, dtype="f16",
                src_c=None):
    nd = {"op": "layout_zero_pad_hw", "in": [src], "out": dst, "n": n, "h": h,
          "w": w, "c": c, "pt": pt, "pb": pb, "pl": pl, "pr": pr, "dtype": dtype}
    if src_c is not None:
        nd["src_c"] = src_c
    return _append(ctx, nd)


def zero_pad(ctx, src, dst, n, h, w, c_in, c_out, pt=0, pb=0, pl=0, pr=0,
             dtype="f16", src_c=None):
    nd = {"op": "layout_zero_pad", "in": [src], "out": dst, "n": n, "h": h,
          "w": w, "c_in": c_in, "c_out": c_out, "pt": pt, "pb": pb, "pl": pl,
          "pr": pr, "dtype": dtype}
    if src_c is not None:
        nd["src_c"] = src_c
    return _append(ctx, nd)


def transpose(ctx, src, dst, dims, perm, dtype="f16"):
    nd = {"op": "layout_transpose", "in": [src], "out": dst, "dims": list(dims),
          "perm": list(perm), "dtype": dtype}
    return _append(ctx, nd)


# aliases matching the original draft naming
layout_channel_pad = channel_pad
layout_channel_slice = channel_slice
layout_channel_concat = channel_concat
layout_channel_split = channel_split
layout_transpose_nhwc_nchw = transpose_nhwc_nchw
layout_transpose_nchw_nhwc = transpose_nchw_nhwc
layout_pixel_shuffle_nhwc = pixel_shuffle_nhwc
layout_zero_pad_hw = zero_pad_hw
layout_zero_pad = zero_pad


if __name__ == "__main__":
    print("xmnpu_layout_ops: LAYOUT_OPS =", ", ".join(LAYOUT_OPS))
