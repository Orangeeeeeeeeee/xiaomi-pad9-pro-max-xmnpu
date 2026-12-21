#!/usr/bin/env python3
"""xmnpu_kernels_pool.py - f16 spatial pooling (MaxPool / AveragePool / GAP)
for the self-hosted xmnpu graph compiler.

Design (task-39, notes/xmnpu-pooling.md):
  * No new NPU ELF/ISA opcode: every pool node is lowered ("expanded") into
    already device-verified primitives:
      - gatherHalfTmaSt (elf30_gatherFloat.elf)
      - tile_max_f16 / tile_add_f32 (demo_add_*.elf, 512-lane)
      - dense_f16_f32 / dense_f32_f16 (dense_cvt.elf)
      - scale_f32 (asm_param.elf, runtime scalar multiply)
  * The expansion happens inside xmnpu_graph_compiler.compile_graph() and
    interpret() before the normal node loop, so the on-device plan is made
    only of existing, static-guard-whitelisted nodes.
  * Input / output layout is physical NHWC f16 with channel stride Cp
    (default ceil(C/16)*16): element [n, h, w, c] at
    ((n*H + h)*W + w)*Cp + c.  The logical channel count C is metadata; the
    extra Cp-C lanes are pooled channel-wise too (independent of valid lanes).
  * MaxPool: output window taps outside [0,H)x[0,W) are clamped to the edge.
    This is exact for max when every window overlaps valid input (pads < KH
    / KW and no window wholly inside padding), because clamping only repeats
    a valid edge element that is already inside the same window.
  * AveragePool: f32 accumulate in ky,kx tap order (dense f16->f32, gather,
    sequential tile_add_f32), multiply by f32(1/count), dense f32->f16 (RNE).
    Only pads=0, full windows ((OH-1)*sh+KH==H and (OW-1)*sw+KW==W) are
    supported; anything else raises NotImplementedError instead of guessing.
  * ceil_mode != 0, dilations != 1 and 1x1x? non-f16 are rejected.
"""
import math
import struct

import numpy as np

POOL_OPS = ("maxpool_f16", "avgpool_f16", "gap_f16")

# Stock gather TMA store box must fit in the 128 KiB shared window; leave a
# conservative margin (120 KiB).  K (gather count, blockDim.y) <= 64.
MAX_BOX_BYTES = 120 * 1024
MAX_GATHER_K = 64
TILE = 512


def _as_int(nd, key, default=None):
    if key in nd and nd[key] is not None:
        return int(nd[key])
    if default is None:
        raise ValueError("pool node missing %r" % (key,))
    return int(default)


def parse_pool(nd):
    """Validate a pool node and return a normalized spec dict."""
    op = nd.get("op")
    if op not in POOL_OPS:
        raise ValueError("not a pool op: %r" % (op,))
    ins = nd.get("in", [nd["input"]] if "input" in nd else None)
    if not ins or len(ins) != 1:
        raise ValueError("%s: need in=[x] (single input), got %r" % (op, ins))
    out = nd.get("out")
    if not out:
        raise ValueError("%s: missing out" % op)
    dtype = str(nd.get("dtype", "f16")).lower()
    if dtype != "f16":
        raise ValueError("%s: only dtype f16 is supported, got %r" % (op, dtype))
    if int(nd.get("dilation", nd.get("dilations", 1))) != 1:
        raise NotImplementedError("%s: dilated pooling is not supported" % op)
    if int(nd.get("ceil_mode", 0)) != 0:
        raise NotImplementedError("%s: ceil_mode=1 is not supported (floor only)" % op)
    N = _as_int(nd, "N", 1)
    H = _as_int(nd, "H")
    W = _as_int(nd, "W")
    C = _as_int(nd, "C")
    if N < 1 or H < 1 or W < 1 or C < 1:
        raise ValueError("%s: invalid shape N=%d H=%d W=%d C=%d" % (op, N, H, W, C))
    Cp = int(nd.get("Cp", ((C + 15) // 16) * 16))
    if Cp < C:
        raise ValueError("%s: Cp=%d < C=%d" % (op, Cp, C))
    if (Cp * 2) % 16 != 0:
        raise ValueError("%s: Cp=%d must be a multiple of 8 for 16B-aligned f16 TMA rows" % (op, Cp))
    if "KH" in nd or op != "gap_f16":
        KH = _as_int(nd, "KH", H if op == "gap_f16" else None)
        KW = _as_int(nd, "KW", W if op == "gap_f16" else None)
    else:
        KH, KW = H, W
    sh = _as_int(nd, "sh", 1 if op == "gap_f16" else None)
    sw = _as_int(nd, "sw", 1 if op == "gap_f16" else None)
    pt = _as_int(nd, "pt", 0)
    pl = _as_int(nd, "pl", 0)
    pb = _as_int(nd, "pb", 0)
    pr = _as_int(nd, "pr", 0)
    cip = int(nd.get("count_include_pad", 0))
    if cip not in (0, 1):
        raise ValueError("%s: count_include_pad must be 0/1" % op)
    if min(KH, KW, sh, sw) < 1 or min(pt, pl, pb, pr) < 0:
        raise ValueError("%s: invalid kernel/stride/pad" % op)
    if op == "gap_f16":
        if (KH, KW, sh, sw, pt, pl, pb, pr, cip) != (H, W, 1, 1, 0, 0, 0, 0, 0):
            raise ValueError("gap_f16 is global average: expected KH=H,KW=W,sh=sw=1,pads=0,count_include_pad=0")
    OH = (H + pt + pb - KH) // sh + 1
    OW = (W + pl + pr - KW) // sw + 1
    if OH < 1 or OW < 1 or H + pt + pb < KH or W + pl + pr < KW:
        raise ValueError("%s: empty output OH=%d OW=%d" % (op, OH, OW))
    kind = "max" if op == "maxpool_f16" else "avg"
    if kind == "max":
        # Every output window must overlap at least one valid input element;
        # then clamped edge-gather is exact for max.
        if (-pt) + KH - 1 < 0 or (OH - 1) * sh - pt > H - 1:
            raise NotImplementedError("%s: window wholly in vertical padding (H=%d KH=%d sh=%d pt=%d pb=%d OH=%d)" % (op, H, KH, sh, pt, pb, OH))
        if (-pl) + KW - 1 < 0 or (OW - 1) * sw - pl > W - 1:
            raise NotImplementedError("%s: window wholly in horizontal padding (W=%d KW=%d sw=%d pl=%d pr=%d OW=%d)" % (op, W, KW, sw, pl, pr, OW))
    else:
        if any((pt, pl, pb, pr)):
            raise NotImplementedError("%s: AveragePool currently requires pads=0 (got %d,%d,%d,%d)" % (op, pt, pl, pb, pr))
        if (OH - 1) * sh + KH != H or (OW - 1) * sw + KW != W:
            raise NotImplementedError("%s: AveragePool currently requires full windows ((OH-1)*sh+KH==H and (OW-1)*sw+KW==W); got H=%d OH=%d sh=%d KH=%d / W=%d OW=%d sw=%d KW=%d" % (op, H, OH, sh, KH, W, OW, sw, KW))
    return dict(op=op, kind=kind, in_name=ins[0], out=out, dtype=dtype,
                N=N, H=H, W=W, C=C, Cp=Cp, KH=KH, KW=KW, sh=sh, sw=sw,
                pt=pt, pl=pl, pb=pb, pr=pr, OH=OH, OW=OW,
                count_include_pad=cip, count=KH * KW)


def _check_gather_limits(p, bpp, ow=1, inner_chunk=None, row_chunk=None):
    if ow > MAX_GATHER_K:
        raise NotImplementedError("%s: gather K=OW=%d > %d" % (p["op"], ow, MAX_GATHER_K))
    box = p["Cp"] * ow * bpp
    if box > MAX_BOX_BYTES:
        raise NotImplementedError("%s: horizontal gather box %dB > %dB (Cp=%d OW=%d)" % (p["op"], box, MAX_BOX_BYTES, p["Cp"], ow))
    if p["N"] * p["H"] > 65535:
        raise NotImplementedError("%s: gather outer=N*H=%d > 65535" % (p["op"], p["N"] * p["H"]))
    if row_chunk is not None:
        rb = ow * p["Cp"] * bpp
        if rb > MAX_BOX_BYTES:
            raise NotImplementedError("%s: vertical gather row %dB > %dB (OW=%d Cp=%d)" % (p["op"], rb, MAX_BOX_BYTES, ow, p["Cp"]))
        if row_chunk < 1 or row_chunk > MAX_GATHER_K or row_chunk * rb > MAX_BOX_BYTES:
            raise NotImplementedError("%s: vertical gather chunk K=%d row=%dB exceeds limits" % (p["op"], row_chunk, rb))


def _expand_node_fixed(nd, idx, inputs, name_set):
    p = parse_pool(nd)
    op, out = p["op"], p["out"]
    N, H, W, Cp = p["N"], p["H"], p["W"], p["Cp"]
    OH, OW, KH, KW = p["OH"], p["OW"], p["KH"], p["KW"]
    sh, sw, pt, pl = p["sh"], p["sw"], p["pt"], p["pl"]
    x = p["in_name"]
    pfx = "%s__pool%d" % (out, idx)
    ntaps = KH * KW

    def fresh(base):
        nm = base
        while nm in name_set:
            nm += "_"
        name_set.add(nm)
        return nm

    idx_cache = {}

    def add_idx(vals):
        key = tuple(vals)
        if key in idx_cache:
            return idx_cache[key]
        nm = fresh("%s_idx%d" % (pfx, len(idx_cache)))
        raw = struct.pack("<%di" % len(vals), *vals)
        inputs.append({"name": nm, "bytes": len(raw), "init": "hex:" + raw.hex()})
        idx_cache[key] = nm
        return nm

    def clamp(v, lo, hi):
        return lo if v < lo else (hi if v > hi else v)

    nodes = []

    def emit_h(vals, dtype, data_name):
        nm = fresh("%s_h%d" % (pfx, len(nodes)))
        nodes.append({"op": "gather", "dtype": dtype, "in": [data_name, add_idx(vals)],
                      "out": nm, "outer": N * H, "D": W, "inner": Cp, "K": OW})
        return nm

    Lin = N * H * W * Cp
    Lout = N * OH * OW * Cp
    if p["kind"] == "avg":
        x32 = fresh(pfx + "_x32")
        nodes.append({"op": "dense_f16_f32", "in": [x], "out": x32, "len": Lin})
        data_src, gather_dt, bpp = x32, "f32", 4
    else:
        data_src, gather_dt, bpp = x, "f16", 2
    row_bytes = OW * Cp * bpp
    if row_bytes > MAX_BOX_BYTES:
        raise NotImplementedError("%s: vertical row %dB > %dB" % (op, row_bytes, MAX_BOX_BYTES))
    chunk = min(OH, MAX_GATHER_K, max(1, MAX_BOX_BYTES // row_bytes))
    _check_gather_limits(p, bpp, ow=OW, row_chunk=chunk)

    acc = None
    tap_no = 0
    for kh in range(KH):
        rows = [clamp(oh * sh - pt + kh, 0, H - 1) for oh in range(OH)]
        for kw in range(KW):
            cols = [clamp(ow * sw - pl + kw, 0, W - 1) for ow in range(OW)]
            hbuf = emit_h(cols, gather_dt, data_src)
            last_tap = (tap_no == ntaps - 1)
            # if single tap and last op is max, write final out directly from
            # gather; otherwise internal vbuf (final tile writes out).
            if ntaps == 1 and p["kind"] == "max":
                vbuf = out
            else:
                vbuf = fresh("%s_v%d" % (pfx, tap_no))
            for n in range(N):
                src_off = n * H * OW * Cp
                for r0 in range(0, OH, chunk):
                    kk = min(chunk, OH - r0)
                    rn = add_idx(rows[r0:r0 + kk])
                    dst_off = (n * OH + r0) * OW * Cp
                    nodes.append({"op": "gather", "dtype": gather_dt,
                                  "in": [hbuf, rn], "out": vbuf,
                                  "outer": 1, "D": H, "inner": OW * Cp, "K": kk,
                                  "src_off": int(src_off), "dst_off": int(dst_off)})
            if ntaps > 1:
                if acc is None:
                    acc = vbuf
                else:
                    # max: last tap writes final out; avg: always internal
                    # because scale_f32 -> dense_f32_f16 follow (final out).
                    final_max = last_tap and p["kind"] == "max"
                    nxt = out if final_max else fresh("%s_acc%d" % (pfx, tap_no))
                    nodes.append({"op": "tile_max_f16" if p["kind"] == "max" else "tile_add_f32",
                                  "in": [acc, vbuf], "out": nxt, "len": Lout})
                    acc = nxt
            else:
                acc = vbuf
            tap_no += 1
    if p["kind"] == "avg":
        if ntaps == 1:
            acc = vbuf
        scaled = fresh(pfx + "_scaled")
        scale = float(np.float32(1.0 / float(p["count"])))
        nodes.append({"op": "scale_f32", "in": [acc], "out": scaled, "len": Lout, "scale": scale})
        nodes.append({"op": "dense_f32_f16", "in": [scaled], "out": out, "len": Lout})
    elif ntaps == 1:
        # single-tap max: vbuf was written as out directly above
        assert vbuf == out
    return nodes


def expand_ir(ir):
    """Return a copy of IR with all pool nodes expanded to primitives.

    Non-pool nodes are kept in order.  If there are no pool nodes the input
    object is returned unchanged (zero overhead for existing graphs).
    """
    nodes_in = ir.get("nodes", [])
    if not any(nd.get("op") in POOL_OPS for nd in nodes_in):
        return ir
    inputs = [dict(it) for it in ir.get("inputs", [])]
    names = {it["name"] for it in inputs}
    for nd in nodes_in:
        if nd.get("out"):
            names.add(nd["out"])
        for k in ("in",):
            for v in nd.get(k, []) or []:
                if isinstance(v, str):
                    names.add(v)
    out_nodes = []
    for idx, nd in enumerate(nodes_in):
        if nd.get("op") in POOL_OPS:
            out_nodes.extend(_expand_node_fixed(nd, idx, inputs, names))
        else:
            out_nodes.append(nd)
    new_ir = dict(ir)
    new_ir["inputs"] = inputs
    new_ir["nodes"] = out_nodes
    return new_ir


def pool_ref(nd, raw_in):
    """Pure numpy reference matching the emitted primitive chain byte for byte.

    raw_in: f16 input bytes of length N*H*W*Cp*2 (NHWC physical layout).
    Returns f16 output bytes of length N*OH*OW*Cp*2.
    """
    p = parse_pool(nd)
    N, H, W, Cp = p["N"], p["H"], p["W"], p["Cp"]
    OH, OW, KH, KW = p["OH"], p["OW"], p["KH"], p["KW"]
    sh, sw, pt, pl = p["sh"], p["sw"], p["pt"], p["pl"]
    need_in = N * H * W * Cp * 2
    if len(raw_in) < need_in:
        raise ValueError("pool_ref: input %d bytes < need %d" % (len(raw_in), need_in))
    if p["kind"] == "max":
        x = np.frombuffer(raw_in[:need_in], dtype="<f2").astype(np.float16).reshape(N, H, W, Cp)
    else:
        x = np.frombuffer(raw_in[:need_in], dtype="<f2").astype(np.float32).reshape(N, H, W, Cp)

    def clamped_idx(o, s, pad, k, lim):
        v = o * s - pad + k
        return 0 if v < 0 else (lim - 1 if v >= lim else v)

    if p["kind"] == "max":
        res = None
        for kh in range(KH):
            for kw in range(KW):
                rows = [clamped_idx(oh, sh, pt, kh, H) for oh in range(OH)]
                cols = [clamped_idx(ow, sw, pl, kw, W) for ow in range(OW)]
                tap = x[:, rows, :, :][:, :, cols, :]
                res = tap if res is None else np.maximum(res, tap)
        return np.ascontiguousarray(res.astype(np.float16)).tobytes()
    else:
        acc = None
        for kh in range(KH):
            for kw in range(KW):
                rows = [clamped_idx(oh, sh, pt, kh, H) for oh in range(OH)]
                cols = [clamped_idx(ow, sw, pl, kw, W) for ow in range(OW)]
                tap = x[:, rows, :, :][:, :, cols, :]
                acc = tap if acc is None else (acc + tap).astype(np.float32)
        scale = np.float32(1.0 / float(p["count"]))
        res = (acc * scale).astype(np.float32).astype(np.float16)
        return np.ascontiguousarray(res).tobytes()


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        rng = np.random.default_rng(7)
        for op, (N, H, W, C, KH, KW, sh, sw, pads) in {
            "maxpool_f16": (1, 9, 11, 8, 3, 3, 2, 2, (1, 1, 1, 1)),
            "avgpool_f16": (1, 4, 4, 8, 2, 2, 2, 2, (0, 0, 0, 0)),
        }.items():
            Cp = ((C + 15) // 16) * 16
            x = (rng.standard_normal((N, H, W, Cp)) * 3).astype(np.float16)
            nd = {"op": op, "in": ["x"], "out": "y", "dtype": "f16",
                  "N": N, "H": H, "W": W, "C": C, "Cp": Cp,
                  "KH": KH, "KW": KW, "sh": sh, "sw": sw,
                  "pt": pads[0], "pl": pads[1], "pb": pads[2], "pr": pads[3]}
            if op == "avgpool_f16":
                nd["count_include_pad"] = 0
            got = pool_ref(nd, x.tobytes())
            assert len(got) == N * ((H + pads[0] + pads[2] - KH) // sh + 1) * ((W + pads[1] + pads[3] - KW) // sw + 1) * Cp * 2
            print("%s selftest OK" % op)
