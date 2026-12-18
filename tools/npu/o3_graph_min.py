#!/usr/bin/env python3
"""o3_graph_min.py - O3 NPU full-graph (XNNLFG3/V3) node-count minimisation,
arena liveness packing and bit-exactness / approximation study for FSR 4.1.2 Lite.

Standalone tool (imports fullgraph_model.py only for the device-exact plan
interpreter `run_xfg2_plan` and compile_fg3).  Does NOT touch the device, the
runtime or xnnlc_fg3.py.

What it does
------------
* exact V3 plan validation vs lite_ref.run_lite on all shapes (+stress)
* exact node-count reductions:
    - L2F  : merge l2_f_lo(shift6)+l2_f_hi(shift7) into 1 conv OC32 with
             per-output-channel shift (requires runtime per-oc shift array;
             epilogue already takes per-channel xScale)
* approximation variants (error quantified against the golden output):
    - UP   : fold l3_up_merge + up_sum into one IC32->OC64 conv (shift 8)
    - L1F  : fold l1_f + add_r into one IC48->OC16 conv reading [m1|x0]
    - RELUA: producer conv out UINT8 (no cast conv, no Quantize); downstream
             conv reads UINT8 (needs conv UINT8 input)
    - RELUB: producer conv out HALF (no cast conv) + Quantize HALF->UINT8;
             downstream conv reads UINT8
* liveness arena planner (4 KB aligned single arena; static zero_pad_rows
  buffer kept separate) returning tensor offsets + peak bytes
* per-op byte traffic ledger and dense MAC ledger
* relu raw pre-clamp statistics (values >127 / <0 / ties / uint8 equivalence)

Usage:
  python3 tools/npu/o3_graph_min.py --verify      # exact V3 vs ref, 5 shapes + stress
  python3 tools/npu/o3_graph_min.py --variants    # all variants error/traffic/arena, 540x960+64x40
  python3 tools/npu/o3_graph_min.py --arena       # arena table for V3 540x960
  python3 tools/npu/o3_graph_min.py --ledger      # per-op ledger 540x960
  python3 tools/npu/o3_graph_min.py --all
"""
import argparse
import copy
import hashlib
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fullgraph_model as fm  # noqa: E402

ref = fm.ref
ALIGN = 4096
SHAPES = [(8, 12), (16, 16), (64, 40), (270, 480), (540, 960)]
BOUNDARY = [(8, 10), (14, 18), (18, 10), (34, 34), (130, 130)]
DT_SIZE = {0: 4, 1: 2, 4: 1, 5: 1, 6: 2, 7: 2, 8: 4}


# ---------------------------------------------------------------------------
# plan helpers
# ---------------------------------------------------------------------------
def _md5(a):
    return hashlib.md5(np.ascontiguousarray(a).tobytes()).hexdigest()


def get_plan(H, W):
    plan, blob = fm.compile_fg3(H, W, str(fm.OUT / "lite_weights.bin"))
    return copy.deepcopy(plan), bytes(blob)


def _idx_by_name(p, key="convs"):
    return {x["name"]: i for i, x in enumerate(p[key])}


def _tid(p, name):
    for t in p["tensors"]:
        if t["name"] == name:
            return t["id"]
    raise KeyError(name)


def _read_w(blob, c):
    w = np.frombuffer(blob, dtype=np.int8, count=c["w_len"], offset=c["w_off"])
    w = w.reshape(c["oc"], c["kh"], c["kw"], c["ic"]).transpose(0, 3, 1, 2)
    # force a copy: for 1x1 convs the transposed view is already C-contiguous
    # and would otherwise keep a buffer export on the mutable blob bytearray
    return np.array(w, dtype=np.int8, copy=True)


def _read_b(blob, c):
    return np.frombuffer(blob, dtype="<i4", count=c["b_len"] // 4,
                         offset=c["b_off"]).astype(np.int64)


def _w_bytes(w):
    w = np.asarray(w, dtype=np.int64)
    assert w.min() >= -128 and w.max() <= 127, (w.min(), w.max())
    return np.ascontiguousarray(w.transpose(0, 2, 3, 1)).astype(np.int8).tobytes()


def _append(ba, data, align=64):
    while len(ba) % align:
        ba.append(0)
    off = len(ba)
    ba.extend(data)
    return off


def _new_tensor(p, name, dtype, C, H, W):
    nbuf = max(b["id"] for b in p["buffers"]) + 1
    nbytes = C * H * W * DT_SIZE[dtype]
    p["buffers"].append(dict(id=nbuf, name=name + "_buf", bytes=nbytes))
    ntid = max(t["id"] for t in p["tensors"]) + 1
    p["tensors"].append(dict(id=ntid, cls=0, dtype=dtype, C=C, H=H, W=W,
                             buf=nbuf, off=0, bytes=nbytes, name=name))
    return ntid, nbuf


def _add_conv(p, ba, name, ic, oc, kh, kw, stride, pad, shift, out_dtype,
              w, b, in_t, out_t, shifts=None):
    w = np.asarray(w)
    assert w.shape == (oc, ic, kh, kw), (name, w.shape)
    b = np.asarray(b, dtype=np.int64)
    assert b.shape == (oc,), (name, b.shape)
    w_off = _append(ba, _w_bytes(w))
    b_off = _append(ba, b.astype("<i4").tobytes())
    c = dict(name=name, ic=ic, oc=oc, kh=kh, kw=kw, stride=stride, pad=pad,
             shift=int(shift), out_dtype=out_dtype, w_off=w_off,
             w_len=int(w.size), b_off=b_off, b_len=int(4 * oc),
             in_t=in_t, out_t=out_t)
    if shifts is not None:
        c["shifts"] = [int(s) for s in shifts]
    ci = len(p["convs"])
    p["convs"].append(c)
    return ci


def _conv_op(ci, out_tid):
    return dict(kind="CONV", a=ci, b=0, out=out_tid, p=[0] * 8)


def _concat_op(a, b, out, axis, c=0xFFFFFFFF):
    return dict(kind="CONCAT", a=a, b=b, out=out, p=[axis, c, 0, 0, 0, 0, 0, 0])


# ---------------------------------------------------------------------------
# variants
# ---------------------------------------------------------------------------
def variant_l2f(plan, blob):
    """Exact: merge l2_f_lo (shift 6) + l2_f_hi (shift 7) -> one OC32 conv with
    per-output-channel shift.  e0_in concat becomes 2-input [d0 | f2]."""
    p, b = copy.deepcopy(plan), bytearray(blob)
    ci = _idx_by_name(p)
    lo, hi = ci["l2_f_lo"], ci["l2_f_hi"]
    clo, chi = p["convs"][lo], p["convs"][hi]
    assert clo["in_t"] == chi["in_t"] and clo["oc"] == 16 and chi["oc"] == 16
    assert clo["ic"] == 64 and chi["ic"] == 64
    w = np.concatenate([_read_w(b, clo), _read_w(b, chi)], axis=0)
    bias = np.concatenate([_read_b(b, clo), _read_b(b, chi)])
    tid_f2, _ = _new_tensor(p, "f2", 4, 32, p["Hp1"], p["Wp1"])
    shifts = [clo["shift"]] * 16 + [chi["shift"]] * 16
    nc = _add_conv(p, b, "l2_f_merge", 64, 32, 1, 1, 1, 0, clo["shift"], 4,
                   w, bias, clo["in_t"], tid_f2, shifts=shifts)
    d0_id, f2lo_id, f2hi_id = _tid(p, "d0"), _tid(p, "f2_lo"), _tid(p, "f2_hi")
    e0in_id = _tid(p, "e0_in")
    ops, ins = [], False
    for op in p["ops"]:
        if op["kind"] == "CONV" and op["a"] in (lo, hi):
            if not ins:
                ops.append(_conv_op(nc, tid_f2))
                ins = True
            continue
        if op["kind"] == "CONCAT" and op["out"] == e0in_id:
            assert op["a"] == d0_id and op["b"] == f2lo_id and op["p"][1] == f2hi_id, op
            ops.append(_concat_op(d0_id, tid_f2, e0in_id, 3))
            continue
        ops.append(op)
    p["ops"] = ops
    return p, bytes(b)


def variant_up(plan, blob):
    """Approx: fold l3_up_merge (IC32->OC128 shift8) + up_sum (IC128->OC64
    shift0, weights [I|I]) into one IC32->OC64 shift8 conv."""
    p, b = copy.deepcopy(plan), bytearray(blob)
    ci = _idx_by_name(p)
    lu, us = ci["l3_up_merge"], ci["up_sum"]
    cu, cs = p["convs"][lu], p["convs"][us]
    Wu = _read_w(b, cu)
    assert Wu.shape == (128, 32, 1, 1)
    bu = _read_b(b, cu)
    Ws = _read_w(b, cs)[:, :, 0, 0]
    exp = np.zeros((64, 128), dtype=np.int64)
    exp[np.arange(64), np.arange(64)] = 1
    exp[np.arange(64), 64 + np.arange(64)] = 1
    assert np.array_equal(Ws, exp) and np.all(_read_b(b, cs) == 0) and cs["shift"] == 0
    Wf = Wu[:64, :, 0, 0] + Wu[64:, :, 0, 0]
    bf = bu[:64] + bu[64:]
    out_t = cs["out_t"]
    nc = _add_conv(p, b, "up_fold", 32, 64, 1, 1, 1, 0, 8, 4,
                   Wf[:, :, None, None], bf, cu["in_t"], out_t)
    ops, ins = [], False
    for op in p["ops"]:
        if op["kind"] == "CONV" and op["a"] in (lu, us):
            if op["a"] == lu and not ins:
                ops.append(_conv_op(nc, out_t))
                ins = True
            continue
        ops.append(op)
    p["ops"] = ops
    return p, bytes(b)


def variant_l1f(plan, blob):
    """Approx: fold l1_f (IC32->OC16 shift6) + add_r (IC32->OC16 shift1 on
    [f1|x0]) into one IC48->OC16 shift6 conv reading concat(m1_i, x0)."""
    p, b = copy.deepcopy(plan), bytearray(blob)
    ci = _idx_by_name(p)
    lf, ar = ci["l1_f"], ci["add_r"]
    cf, ca = p["convs"][lf], p["convs"][ar]
    Wf = _read_w(b, cf)[:, :, 0, 0]
    Wadd = _read_w(b, ca)[:, :, 0, 0]
    assert Wadd.shape == (16, 32)
    assert np.array_equal(Wadd[:, :16], 2 * np.eye(16, dtype=np.int64)), Wadd[:, :16]
    assert np.array_equal(Wadd[:, 16:], np.eye(16, dtype=np.int64)), Wadd[:, 16:]
    bf, ba = _read_b(b, cf), _read_b(b, ca)
    Wnew = np.concatenate([Wf, 32 * Wadd[:, 16:]], axis=1)
    bnew = bf + 32 * ba
    m1_id, x0_id = cf["in_t"], _tid(p, "x0")
    pair0_id, r_id = _tid(p, "pair0"), ca["out_t"]
    tid_pair, _ = _new_tensor(p, "pair48", 4, 48, p["Hp0"], p["Wp0"])
    nc = _add_conv(p, b, "l1_merge", 48, 16, 1, 1, 1, 0, 6, 4,
                   Wnew[:, :, None, None], bnew, tid_pair, r_id)
    ops, conv_ins = [], False
    for op in p["ops"]:
        if op["kind"] == "CONCAT" and op["out"] == pair0_id:
            assert op["a"] == _tid(p, "f1") and op["b"] == x0_id, op
            ops.append(_concat_op(m1_id, x0_id, tid_pair, 3))
            continue
        if op["kind"] == "CONV" and op["a"] == lf:
            continue
        if op["kind"] == "CONV" and op["a"] == ar:
            ops.append(_conv_op(nc, r_id))
            conv_ins = True
            continue
        ops.append(op)
    assert conv_ins
    p["ops"] = ops
    return p, bytes(b)


_RELU_INFO = [("l1_e", "cast_m1", "m1_h", "m1_i"),
              ("l2_e", "cast_m2", "m2_h", "m2_i"),
              ("l3_e", "cast_m3", "m3_h", "m3_i")]


def variant_reluA(plan, blob):
    """Approx RELUA: producer conv out UINT8 (clamp[0,255]), downstream conv
    input UINT8; drop cast conv + Quantize (2 nodes per relu)."""
    p, b = copy.deepcopy(plan), bytes(blob)
    ci = _idx_by_name(p)
    drop_conv = set()
    for prod, cast, mh, mi in _RELU_INFO:
        cp = p["convs"][ci[prod]]
        cp["out_t"] = _tid(p, mi)
        cp["out_dtype"] = 5
        p["tensors"][_tid(p, mi)]["dtype"] = 5
        drop_conv.add(ci[cast])
    ops = [op for op in p["ops"]
           if not (op["kind"] == "CONV" and op["a"] in drop_conv)
           and op["kind"] != "QUANT"]
    p["ops"] = ops
    return p, b


def variant_reluB(plan, blob):
    """Approx RELUB: producer conv out HALF (no cast conv), Quantize HALF->UINT8
    stays; downstream conv input UINT8; drop cast conv only (1 node per relu)."""
    p, b = copy.deepcopy(plan), bytes(blob)
    ci = _idx_by_name(p)
    drop_conv = set()
    for prod, cast, mh, mi in _RELU_INFO:
        cp = p["convs"][ci[prod]]
        cp["out_t"] = _tid(p, mh)
        cp["out_dtype"] = 1
        p["tensors"][_tid(p, mi)]["dtype"] = 5
        drop_conv.add(ci[cast])
    ops = [op for op in p["ops"]
           if not (op["kind"] == "CONV" and op["a"] in drop_conv)]
    p["ops"] = ops
    return p, b


def apply_chain(plan, blob, fns):
    p, b = copy.deepcopy(plan), bytes(blob)
    for fn in fns:
        p, b = fn(p, b)
    return p, bytes(b)


VARIANTS = [
    ("V3-exact", []),
    ("V3+L2F(exact,pc-shift)", [variant_l2f]),
    ("V3+UP(fold up_sum)", [variant_l2f, variant_up]),
    ("V3+L1F(fold l1_f+add_r)", [variant_l2f, variant_l1f]),
    ("V3+UP+L1F", [variant_l2f, variant_up, variant_l1f]),
    ("V3+RELU-A(u8 conv out)", [variant_reluA]),
    ("V3+RELU-A+L2F+UP", [variant_reluA, variant_l2f, variant_up]),
    ("V3+RELU-B(half out+quant u8)", [variant_reluB]),
    ("V3+RELU-B+L2F+UP", [variant_reluB, variant_l2f, variant_up]),
]


# ---------------------------------------------------------------------------
# execution / metrics
# ---------------------------------------------------------------------------
def eval_plan(plan, blob, x0, capture_ids=None):
    cap = {} if capture_ids else None
    if cap is not None:
        for t in capture_ids:
            cap[t] = None
    st = fm.Stats()
    out = fm.run_xfg2_plan(x0, plan, blob, st, None, capture=cap)
    return out, st, cap


def diff_metrics(a, b):
    a = np.asarray(a).astype(np.int16)
    b = np.asarray(b).astype(np.int16)
    d = a - b
    nz = int((d != 0).sum())
    n = int(d.size)
    if nz == 0:
        return dict(n=n, ndiff=0, maxabs=0, meanabs=0.0, rms=0.0, psnr=float("inf"))
    ad = np.abs(d[d != 0])
    mse = float((d.astype(np.float64) ** 2).sum() / n)
    return dict(n=n, ndiff=nz, frac=nz / n, maxabs=int(ad.max()),
                meanabs=float(np.abs(d).sum() / n), rms=mse ** 0.5,
                psnr=float(20 * np.log10(255.0 / mse ** 0.5)) if mse > 0 else float("inf"),
                hist={int(k): int(v) for k, v in zip(*np.unique(ad, return_counts=True))})


def op_table(p):
    kinds = defaultdict(int)
    for op in p["ops"]:
        kinds[op["kind"]] += 1
    nconv = len(p["ops"])
    return dict(total=nconv, **kinds)


def mac_stats(p):
    tot = 0
    convs = defaultdict(int)
    for op in p["ops"]:
        if op["kind"] == "CONV":
            c = p["convs"][op["a"]]
            t = p["tensors"][c["out_t"]]
            oh, ow = t["H"], t["W"]
            m = oh * ow * c["oc"] * c["ic"] * c["kh"] * c["kw"]
            tot += m
            convs[c["name"]] = m
    return tot, convs


def traffic_stats(p):
    """Per-op byte traffic per frame (activation + weights + indices)."""
    T = p["tensors"]
    rows = []
    bykind = defaultdict(lambda: dict(n=0, rd=0, wr=0))
    for i, op in enumerate(p["ops"]):
        k = op["kind"]
        if k == "CONV":
            c = p["convs"][op["a"]]
            rd = T[c["in_t"]]["bytes"] + c["w_len"] + c["b_len"]
            wr = T[c["out_t"]]["bytes"]
            name = c["name"]
        elif k == "QUANT":
            rd = T[op["a"]]["bytes"] + T[op["p"][0]]["bytes"] + T[op["p"][1]]["bytes"]
            wr = T[op["out"]]["bytes"]
            name = "%s<-%s" % (T[op["out"]]["name"], T[op["a"]]["name"])
        elif k == "GATHER":
            rd = T[op["out"]]["bytes"] + T[op["p"][0]]["bytes"]
            wr = T[op["out"]]["bytes"]
            name = "%s<-%s" % (T[op["out"]]["name"], T[op["a"]]["name"])
        elif k == "CONCAT":
            parts = [op["a"], op["b"]] + ([op["p"][1]] if op["p"][1] != 0xFFFFFFFF else [])
            rd = sum(T[t]["bytes"] for t in parts)
            wr = T[op["out"]]["bytes"]
            name = T[op["out"]]["name"]
        else:
            continue
        rows.append(dict(idx=i, kind=k, name=name, rd=rd, wr=wr, tot=rd + wr))
        bk = bykind[k]
        bk["n"] += 1
        bk["rd"] += rd
        bk["wr"] += wr
    return rows, dict(bykind)


# ---------------------------------------------------------------------------
# liveness arena planner
# ---------------------------------------------------------------------------
def arena_components(plan):
    T = plan["tensors"]
    ops = plan["ops"]
    n = len(ops)
    ev = {}

    def touch(tid, acc, i):
        t = T[tid]
        if t["cls"] == 2 or t["buf"] == 0:
            return
        e = ev.get(tid)
        if e is None:
            e = ev[tid] = dict(tid=tid, name=t["name"], buf=t["buf"], off=t["off"],
                               bytes=t["bytes"], reads=[], writes=[])
        e[acc].append(i)

    for i, op in enumerate(ops):
        k = op["kind"]
        if k == "CONV":
            c = plan["convs"][op["a"]]
            touch(c["in_t"], "reads", i)
            touch(c["out_t"], "writes", i)
        elif k in ("QUANT", "GATHER"):
            touch(op["a"], "reads", i)
            if k == "GATHER":
                touch(op["p"][0], "reads", i)
            touch(op["out"], "writes", i)
        elif k == "CONCAT":
            parts = [op["a"], op["b"]] + ([op["p"][1]] if op["p"][1] != 0xFFFFFFFF else [])
            for t in parts:
                touch(t, "reads", i)
            touch(op["out"], "writes", i)
        else:
            raise ValueError(k)
    ti, to = plan["input_id"], plan["output_id"]
    if ti in ev:
        ev[ti]["writes"].append(-1)          # host stages padded x0 before op 0
    if to in ev:
        ev[to]["reads"].append(n)            # host copies output after op n-1
    for e in ev.values():
        # A tensor without a producing op may still be a read-only alias view
        # assembled from chunks written by other serialised tensors (e.g. d2s
        # built by 4 chunk gathers).  Such views get their interval from the
        # overlapped written views during the merge below.
        e["birth"] = min(e["writes"]) if e["writes"] else None
        e["death"] = max(e["reads"]) if e["reads"] else None
    # merge overlapping tensor views per buffer into one allocation object
    comps = []
    bybuf = defaultdict(list)
    for e in ev.values():
        bybuf[e["buf"]].append(e)
    for buf, es in bybuf.items():
        es.sort(key=lambda e: (e["off"], -e["bytes"]))
        cur = None
        for e in es:
            if cur is not None and e["off"] < cur["end"]:
                cur["end"] = max(cur["end"], e["off"] + e["bytes"])
                cur["tids"].append(e["tid"])
                cur["birth"] = min(x for x in (cur["birth"], e["birth"]) if x is not None) \
                    if (cur["birth"] is not None or e["birth"] is not None) else None
                cur["death"] = max(x for x in (cur["death"], e["death"]) if x is not None) \
                    if (cur["death"] is not None or e["death"] is not None) else None
                cur["writes"] += len(e["writes"])
                cur["names"].append(e["name"])
            else:
                cur = dict(buf=buf, start=e["off"], end=e["off"] + e["bytes"],
                           birth=e["birth"], death=e["death"], writes=len(e["writes"]),
                           tids=[e["tid"]], names=[e["name"]])
                comps.append(cur)
    for c in comps:
        c["bytes"] = c["end"] - c["start"]
        c["size"] = (c["bytes"] + ALIGN - 1) // ALIGN * ALIGN
        c["name"] = "+".join(c["names"])
        c["static"] = (c["writes"] == 0)   # zero_pad_rows: never written, zeroed once
        if c["birth"] is None:
            c["birth"] = -1
        if c["death"] is None:
            c["death"] = len(ops)
    return comps, ev


def _conflict(a, b):
    return a["birth"] <= b["death"] and b["birth"] <= a["death"]


def _pack(comps, key):
    placed = []
    for c in sorted(comps, key=key):
        sz = c["size"]
        off = 0
        while True:
            bad = None
            for q in placed:
                if _conflict(c, q) and off < q["arena_off"] + q["size"] and off + sz > q["arena_off"]:
                    bad = q["arena_off"] + q["size"] if bad is None else max(bad, q["arena_off"] + q["size"])
            if bad is None:
                break
            off = (bad + ALIGN - 1) // ALIGN * ALIGN
        c["arena_off"] = off
        placed.append(c)
    return max((c["arena_off"] + c["size"] for c in placed), default=0)


def arena_layout(plan):
    comps, ev = arena_components(plan)
    live = [c for c in comps if not c["static"]]
    static = [c for c in comps if c["static"]]
    # lower bound: peak live bytes at each op boundary / event point
    n = len(plan["ops"])
    lb = 0
    for t in range(-1, n + 1):
        s = sum(c["size"] for c in live if c["birth"] <= t <= c["death"])
        lb = max(lb, s)
    keys = [lambda c: (-c["bytes"], c["birth"]),
            lambda c: (c["birth"], -c["bytes"]),
            lambda c: (-c["bytes"], -c["death"]),
            lambda c: (c["death"], -c["bytes"])]
    best = None
    for ki, key in enumerate(keys):
        ps = [dict(c) for c in live]
        pk = _pack(ps, key)
        if best is None or pk < best[0]:
            best = (pk, ki, ps)
    peak, ki, placed = best
    # tensor offsets inside the single arena
    toff = {}
    for c in placed:
        for tid in c["tids"]:
            e = ev[tid]
            toff[tid] = c["arena_off"] + (e["off"] - c["start"])
    static_tids = set()
    for c in static:
        for tid in c["tids"]:
            e = ev[tid]
            toff[tid] = e["off"] - c["start"]
            static_tids.add(tid)
    # retain a stable object order (by arena offset) for printing
    placed.sort(key=lambda c: c["arena_off"])
    plan_bytes = sum(b["bytes"] for b in plan["buffers"])
    return dict(peak=peak, lower_bound=lb, heuristic=ki, objects=placed,
                static=static, tensor_offsets=toff, static_tids=static_tids,
                plan_buf_bytes=plan_bytes, zero_offset=0)


ARENA_BUF = 1
STATIC_BUF = 2


def apply_arena(plan):
    """Rewrite a plan onto ONE 4KB-aligned arena buffer (+ one persistent
    static buffer for never-written zero_pad_rows).  All buffer ids become
    ARENA_BUF (data) or STATIC_BUF (static const rows); every tensor gets its
    arena byte offset.  Returns (new_plan, arena_info)."""
    ar = arena_layout(plan)
    p = copy.deepcopy(plan)
    st_bytes = 0
    for c in ar["static"]:
        st_bytes = max(st_bytes, c["size"])
    bufs = [dict(id=ARENA_BUF, name="arena", bytes=ar["peak"])]
    if st_bytes:
        bufs.append(dict(id=STATIC_BUF, name="zero_pad_rows", bytes=st_bytes))
    p["buffers"] = bufs
    for t in p["tensors"]:
        if t["cls"] == 2 or t["buf"] == 0:
            continue                      # blob constants stay at buf=0
        tid = t["id"]
        off = ar["tensor_offsets"][tid]
        if tid in ar["static_tids"]:
            t["buf"] = STATIC_BUF
            t["off"] = off
        else:
            t["buf"] = ARENA_BUF
            t["off"] = off
            assert off + t["bytes"] <= ar["peak"], (tid, t["name"], off, t["bytes"], ar["peak"])
    return p, ar


def _run_arena_verify(shapes=None):
    shapes = shapes or ([(540, 960), (270, 480), (64, 40), (8, 12)] + BOUNDARY)
    print("== apply_arena bit-exactness (single arena buffer + static zero rows) ==")
    for H, W in shapes:
        plan, blob = get_plan(H, W)
        p2, ar = apply_arena(plan)
        x0 = ref.make_input(H, W, seed=0, amp=24 if (H, W) == (540, 960) else 48)
        if (H, W) == (64, 40):
            x0 = ref.make_input(H, W, seed=0, amp=48)
        gold = ref.run_lite(x0, ref.load_weights(), checks=False)
        out, st, _ = eval_plan(p2, blob, x0)
        m = diff_metrics(out, gold)
        # check no live-object overlap inside the arena
        objs = ar["objects"]
        for i in range(len(objs)):
            a = objs[i]
            for j in range(i + 1, len(objs)):
                b = objs[j]
                if a["birth"] <= b["death"] and b["birth"] <= a["death"]:
                    assert a["arena_off"] + a["size"] <= b["arena_off"] or \
                           b["arena_off"] + b["size"] <= a["arena_off"], (a["name"], b["name"])
        print("  %4dx%-4d Hpad=%d arena=%8.2f MB (lb %.2f, plan %.2f, %d->%d bufs) ndiff=%d maxabs=%d md5=%s %s"
              % (H, W, plan["Hpad"], ar["peak"] / 1e6, ar["lower_bound"] / 1e6,
                 ar["plan_buf_bytes"] / 1e6, len(plan["buffers"]), len(p2["buffers"]),
                 m["ndiff"], m["maxabs"], _md5(out), "OK" if m["ndiff"] == 0 else "FAIL"))
        assert m["ndiff"] == 0, (H, W, m)


# ---------------------------------------------------------------------------
# verification suites
# ---------------------------------------------------------------------------
def _run_verify():
    Wt = ref.load_weights()
    print("== exact V3 plan vs lite_ref.run_lite (bit-exact) ==")
    ok = True
    for H, W in SHAPES:
        x0 = ref.make_input(H, W, seed=0, amp=48)
        t0 = time.time()
        gold = ref.run_lite(x0, Wt, checks=False)
        tr = time.time() - t0
        plan, blob = get_plan(H, W)
        t0 = time.time()
        out, st, _ = eval_plan(plan, blob, x0)
        ts = time.time() - t0
        dm = diff_metrics(out, gold)
        ok &= dm["ndiff"] == 0
        print("  %4dx%-4d gold=%s sim=%s ndiff=%d maxabs=%d ops=%d ref=%.2fs sim=%.2fs"
              % (H, W, _md5(gold), _md5(out), dm["ndiff"], dm["maxabs"],
                 len(plan["ops"]), tr, ts))
    print("== boundary shapes (ref vs exact sim) ==")
    for H, W in BOUNDARY:
        x0 = ref.make_input(H, W, seed=0, amp=48)
        gold = ref.run_lite(x0, Wt, checks=False)
        plan, blob = get_plan(H, W)
        out, st, _ = eval_plan(plan, blob, x0)
        dm = diff_metrics(out, gold)
        ok &= dm["ndiff"] == 0
        print("  %4dx%-4d ndiff=%d ops=%d Hpad=%d gathers=%d md5=%s"
              % (H, W, dm["ndiff"], len(plan["ops"]), plan["Hpad"],
                 sum(1 for o in plan["ops"] if o["kind"] == "GATHER"), _md5(out)))
    print("== stress: small shapes, seeds 0..3, amp in {8,48,127} ==")
    fails = 0
    cases = 0
    for H, W in [(8, 12), (8, 10), (16, 16), (14, 18), (32, 18)]:
        plan, blob = get_plan(H, W)
        for seed in range(4):
            for amp in (8, 48, 127):
                x0 = ref.make_input(H, W, seed=seed, amp=amp)
                gold = ref.run_lite(x0, Wt, checks=False)
                out, st, _ = eval_plan(plan, blob, x0)
                cases += 1
                if _md5(out) != _md5(gold):
                    fails += 1
                    print("  FAIL", H, W, seed, amp)
    print("  stress cases=%d bit-exact fails=%d" % (cases, fails))
    return ok and fails == 0


def _run_variants(shapes):
    Wt = ref.load_weights()
    for H, W in shapes:
        x0 = ref.make_input(H, W, seed=0, amp=48)
        gold = ref.run_lite(x0, Wt, checks=False)
        plan, blob = get_plan(H, W)
        cap_ids = [_tid(plan, n) for n in ("out", "r", "up_sum", "d2s")]
        ops0 = op_table(plan)
        print("\n== %dx%d  V3 current ops=%d %s  Hpad=%d ==" % (
            H, W, ops0["total"], dict(ops0), plan["Hpad"]))
        for label, fns in VARIANTS:
            vp, vb = apply_chain(plan, blob, fns)
            t0 = time.time()
            out, st, cap = eval_plan(vp, vb, x0, capture_ids=cap_ids)
            el = time.time() - t0
            dm = diff_metrics(out, gold)
            at = op_table(vp)
            mac, _ = mac_stats(vp)
            rows, bykind = traffic_stats(vp)
            full = [(r["kind"], r["name"], r["rd"], r["wr"], r["tot"]) for r in rows]
            traf = sum(r["tot"] for r in rows)
            ar = arena_layout(vp)
            print("  %-28s ops=%2d %s" % (label, at["total"], dict(at)))
            print("       out ndiff=%s maxabs=%s frac=%s psnr=%s"
                  % (dm["ndiff"], dm["maxabs"], ("%.3g%%" % (dm["frac"] * 100)) if dm["ndiff"] else "-",
                     ("%.1f" % dm["psnr"]) if dm["ndiff"] else "inf"))
            print("       traffic %.1f MB (act rd/wr %.1f/%.1f, consts %.1f)  MAC %.3f GMAC  arena peak %.1f MB (lb %.1f, planbuf %.1f)  sim %.2fs"
                  % (traf / 1e6, sum(r["rd"] for r in rows if r["kind"] != "QUANT") / 1e6,
                     sum(r["wr"] for r in rows) / 1e6, 0.0,
                     mac / 1e9, ar["peak"] / 1e6, ar["lower_bound"] / 1e6,
                     ar["plan_buf_bytes"] / 1e6, el))
            # intermediate captures: compare exact vs this variant
            if label != "V3-exact":
                exact_out, _, cap0 = eval_plan(plan, blob, x0, capture_ids=cap_ids)
                for nm in ("r", "up_sum", "d2s"):
                    tid = _tid(plan, nm)
                    if cap.get(tid) is not None and cap0.get(tid) is not None:
                        a, b0 = np.asarray(cap[tid]), np.asarray(cap0[tid])
                        # reluA/B: tensor dtypes differ (int8 vs uint8) -> compare values
                        d = diff_metrics(a.astype(np.int64), b0.astype(np.int64))
                        print("       cap %-6s ndiff=%d/%d (%.4f%%) maxabs=%s"
                              % (nm, d["ndiff"], d["n"], 100.0 * d["ndiff"] / d["n"], d["maxabs"]))
            if label == "V3-exact" and st.relu_raw if hasattr(st, "relu_raw") else False:
                for k, d in st.relu_raw.items():
                    print("       relu_raw %s: n=%d gt127=%d lt0=%d qmax=%d qmin=%d A_mismatch=%d B_mismatch=%d B_gt127=%d"
                          % (k, d["n"], d["gt127"], d["lt0"], d["qmax"], d["qmin"],
                             d["A_mismatch"], d["B_mismatch"], d["B_gt127"]))
    return True


def _run_relu_stats(shapes):
    Wt = ref.load_weights()
    print("== relu producer raw pre-clamp stats ==")
    for H, W in shapes:
        for seed, amp in [(0, 48), (1, 48), (0, 127)]:
            x0 = ref.make_input(H, W, seed=seed, amp=amp)
            plan, blob = get_plan(H, W)
            out, st, _ = eval_plan(plan, blob, x0)
            rr = getattr(st, "relu_raw", {})
            line = "  %4dx%-4d seed=%d amp=%3d:" % (H, W, seed, amp)
            for k in ("l1_e", "l2_e", "l3_e"):
                d = rr[k]
                line += " %s[gt127=%d lt0=%d qmax=%d Amin=%d Bmin=%d Bgt127=%d]" % (
                    k[:2], d["gt127"], d["lt0"], d["qmax"], d["A_mismatch"],
                    d["B_mismatch"], d["B_gt127"])
            print(line)


def _run_arena(shape=(540, 960)):
    H, W = shape
    plan, blob = get_plan(H, W)
    ar = arena_layout(plan)
    print("== arena %dx%d: plan buffers %.2f MB (%d bufs) -> single arena peak %.2f MB (lower bound %.2f MB), static zero buffer %.2f MB =="
          % (H, W, ar["plan_buf_bytes"] / 1e6, len(plan["buffers"]),
             ar["peak"] / 1e6, ar["lower_bound"] / 1e6,
             sum(c["bytes"] for c in ar["static"]) / 1e6))
    print("  %-32s %10s %7s %7s %8s %8s" % ("object", "bytes", "birth", "death", "arena_MB", "reuse"))
    for c in ar["objects"]:
        print("  %-32s %10d %7d %7d %8.2f" % (c["name"][:32], c["bytes"], c["birth"], c["death"], c["arena_off"] / 1e6))
    for c in ar["static"]:
        print("  [static] %-23s %10d (separate zero buffer)" % (c["name"][:23], c["bytes"]))
    print("  tensor offsets (tid:name -> arena byte offset):")
    T = plan["tensors"]
    for tid, off in sorted(ar["tensor_offsets"].items()):
        t = T[tid]
        print("    t%-2d %-14s buf%-2d off%9d bytes%9d -> arena %9d" % (
            tid, t["name"], t["buf"], t["off"], t["bytes"], off))
    return ar


def _run_ledger(shape=(540, 960)):
    H, W = shape
    plan, blob = get_plan(H, W)
    rows, byk = traffic_stats(plan)
    mac, convs = mac_stats(plan)
    print("== ledger %dx%d ops=%d MAC=%.3f GMAC ==" % (H, W, len(rows), mac / 1e9))
    for k in sorted(byk):
        b = byk[k]
        print("  %-7s n=%2d rd=%8.2f MB wr=%8.2f MB tot=%8.2f MB (%.0f%%)"
              % (k, b["n"], b["rd"] / 1e6, b["wr"] / 1e6,
                 (b["rd"] + b["wr"]) / 1e6,
                 100.0 * (b["rd"] + b["wr"]) / sum(x["tot"] for x in rows)))
    print("  totals: act+const traffic = %.2f MB (host in+out %.2f MB)"
          % (sum(r["tot"] for r in rows) / 1e6,
             (H * W * 16 * 2) / 1e6))
    print("  per op:")
    for r in rows:
        print("  %3d %-7s %-22s rd=%7.2f wr=%7.2f MB" % (
            r["idx"], r["kind"], r["name"][:22], r["rd"] / 1e6, r["wr"] / 1e6))
    print("  top conv MAC:")
    for n, m in sorted(convs.items(), key=lambda kv: -kv[1])[:10]:
        print("    %-16s %.3f GMAC (%.1f%%)" % (n, m / 1e9, 100.0 * m / mac))
    return rows


def _run_node_ledger():
    Wt = ref.load_weights()
    print("== node-count ledger (exact V3 + variants) ==")
    for H, W in SHAPES + [(14, 18)]:
        plan, blob = get_plan(H, W)
        items = []
        for label, fns in [
            ("V3", []),
            ("V3+pcshift(L2F)", [variant_l2f]),
            ("V3+pcshift+UP", [variant_l2f, variant_up]),
            ("V3+pcshift+UP+L1F", [variant_l2f, variant_up, variant_l1f]),
            ("V3+RELU-A", [variant_reluA]),
            ("V3+RELU-A+pcshift+UP", [variant_reluA, variant_l2f, variant_up]),
            ("V3+RELU-B", [variant_reluB]),
            ("V3+RELU-B+pcshift+UP", [variant_reluB, variant_l2f, variant_up]),
        ]:
            vp, vb = apply_chain(plan, blob, fns)
            ot = op_table(vp)
            ar = arena_layout(vp)
            rows, _ = traffic_stats(vp)
            mac, _ = mac_stats(vp)
            items.append((label, ot["total"], ot, ar["peak"] / 1e6,
                          sum(r["tot"] for r in rows) / 1e6, mac / 1e9))
        print("  %dx%d Hpad=%d:" % (H, W, plan["Hpad"]))
        for label, tot, ot, pk, tr, mac in items:
            print("    %-24s ops=%2d  %s  arena=%6.2f MB traffic=%7.2f MB MAC=%.3fG" % (
                label, tot, {k: v for k, v in ot.items() if k != "total" and v}, pk, tr, mac))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--variants", action="store_true")
    ap.add_argument("--arena", action="store_true")
    ap.add_argument("--arena-verify", action="store_true")
    ap.add_argument("--ledger", action="store_true")
    ap.add_argument("--relu-stats", action="store_true")
    ap.add_argument("--node-ledger", action="store_true")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--shape", default="540,960")
    args = ap.parse_args()
    shape = tuple(int(x) for x in args.shape.split(","))
    if args.verify or args.all:
        _run_verify()
    if args.relu_stats or args.all:
        _run_relu_stats([(8, 12), (64, 40), (270, 480), (540, 960)])
    if args.arena or args.all:
        _run_arena(shape)
    if args.arena_verify or args.all:
        _run_arena_verify(None if args.all else [shape])
    if args.ledger or args.all:
        _run_ledger(shape)
    if args.node_ledger or args.all:
        _run_node_ledger()
    if args.variants or args.all:
        _run_variants([(64, 40), (270, 480), (540, 960)])


if __name__ == "__main__":
    main()
