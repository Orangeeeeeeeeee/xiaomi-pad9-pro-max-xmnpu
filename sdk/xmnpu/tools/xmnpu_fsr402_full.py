#!/usr/bin/env python3
"""FSR4 4.0.2 14-pass full-chain exact graph (task-19, kc-conv).

Builds ONE xmnpu kgraph plan for all 14 FSR4 passes using only exact
primitives:
  * p0: gather channel pad -> phase_deint_f16 -> exactconv f16/f16 (canonical
        exactconv.elf, phases=4, bias) -> elem_affine(1/out_scale) ->
        stock_quant_f32_i8
  * body (1,2,4,5,7,8,10,12): xmnpu_fsr402_body_e2e.build_body_ir
  * p3: dense_s8_f16 -> phase_deint_f16 -> exactconv f16/s8 phases=4 (bias,
        post_scale=in_scale, w_scale) -> elem_mul(mvec=1/out_scale[ch]) ->
        stock_quant_f32_i8.  p6: same but two phases=2 exactconv partials
        (phase_base 0/2) -> tile_add_f32 -> elem_affine(w_scale) ->
        elem_affine(in_scale, +bias_f32) -> elem_mul(mvec) -> stock_quant.
        p3/p6 kernels are generated into exact_phase_f16s8.elf and referenced
        through the exactconv node's "elf" field.
  * p9/p11/p13: xmnpu_fsr402_exact_ct2d.build_pass_ir (true exact CT2D),
        x_name/skip_name re-connected to upstream buffers inside the same IR.

Phase column chunking for p0/p3/p6: phase_deint requires W*C<=2048, gather
requires K<=64, and exactconv geometry requires n_pix % (512/OC) == 0.  Chunks
are chosen with a width step derived from those constraints (padded with
repeated col 0 where the last chunk needs padding; padded output columns are
cropped on combine).  64x40 fits in a single chunk for all three passes.

Shapes: 64x40 (single unchunked graph), and 320x240 / 480x360 / 640x480 /
960x544 (chunked single graph: column-chunked p0/p3/p6, row-chunked body,
row+column-chunked CT2D, copy2d/subbuf combine + GC.pack_arena + runner
--split-nodes).  1920x1080 is offline-only (compile/plan/arena/input stats
via --compile-only; it is not interpreted locally nor run on device).

Usage:
  tools/mlvenv/bin/python tools/xmnpu_fsr402_full.py --local-only --shape both
  tools/mlvenv/bin/python tools/xmnpu_fsr402_full.py --verify --shape 64x40 --diag
  tools/mlvenv/bin/python tools/xmnpu_fsr402_full.py --verify --shape 960x544
  tools/mlvenv/bin/python tools/xmnpu_fsr402_full.py --compile-only --shape 1920x1080
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import re
import subprocess
import sys
import time

import numpy as np

WS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (os.path.join(WS, "tools"), os.path.join(WS, "tools", "fsr4")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import fsr4_ref as R  # noqa: E402
import xmnpu_graph_compiler as GC  # noqa: E402
import xmnpu_exactconv_ops as EO  # noqa: E402
import xmnpu_kernels_exactconv as KX  # noqa: E402
import xmnpu_phase as PH  # noqa: E402
import xmnpu_fsr402_body_e2e as BE  # noqa: E402
import xmnpu_fsr402_exact_ct2d as EC  # noqa: E402

MODEL_PATH = os.path.join(WS, "tools", "fsr4", "model.json")
ADB = os.environ.get("ADB", "adb")
SERIAL = os.environ.get("ANDROID_SERIAL", "192.168.233.158:5555")
RUNNER = os.path.join(WS, "tools", "npu", "out", "xmnpu_kgraph_run")
DEV_DIR = "/data/local/tmp/fsr4_npu/xmnpu/fsr402_full"
DEV_LOCK = "/data/local/tmp/fsr4_npu/.devlock"
ART_DIR = os.path.join(WS, "artifacts", "xmnpu", "fsr402_full")
TMP = os.path.join(ART_DIR, "tmp")
RESULT_PATH = os.path.join(ART_DIR, "results.json")
OFFLINE_STATS_PATH = os.path.join(ART_DIR, "offline_stats.json")
ELF_PHASE = "exact_phase_f16s8.elf"
PASSES = list(range(14))


# ---------------------------------------------------------------------------
# utils
# ---------------------------------------------------------------------------
def spec_dict(s):
    return {
        "in_kind": s.in_kind, "w_kind": s.w_kind, "out_kind": s.out_kind,
        "C": s.C, "OC": s.OC, "phases": s.phases, "phase_base": s.phase_base,
        "bias": s.bias, "post_scale": s.post_scale, "w_scale": s.w_scale,
        "weight_mode": s.weight_mode,
    }


def hexbuf(name, raw):
    raw = bytes(raw)
    return {"name": name, "bytes": len(raw), "init": "hex:" + raw.hex()}


def tiled(vec, n):
    vec = np.asarray(vec, dtype=np.float32)
    return np.tile(vec, n // vec.size).astype(np.float32)


def _fnv64(data):
    h = 1469598103934665603
    for v in data:
        h ^= v
        h = (h * 1099511628211) & 0xFFFFFFFFFFFFFFFF
    return "%016x" % h


def _cmp(got, ref):
    got = np.asarray(got)
    ref = np.asarray(ref)
    if got.shape != ref.shape:
        raise ValueError("shape mismatch got %r ref %r" % (got.shape, ref.shape))
    neq = got != ref
    if ref.dtype == np.float16:
        diff = np.abs(got.astype(np.float32) - ref.astype(np.float32))
    else:
        diff = np.abs(got.astype(np.int32) - ref.astype(np.int32))
    maxabs = float(diff.max()) if diff.size else 0.0
    gb, rb = got.tobytes(), ref.tobytes()
    return {
        "shape": list(ref.shape), "dtype": str(ref.dtype),
        "element_mismatch": int(neq.sum()), "total": int(ref.size),
        "bytes_mismatch": int(sum(a != b for a, b in zip(gb, rb))),
        "maxabs": maxabs,
        "fnv64": _fnv64(gb), "ref_fnv64": _fnv64(rb),
    }


def pass_shapes(H, W):
    return {
        0: (H // 2, W // 2, 16), 1: (H // 2, W // 2, 16),
        2: (H // 2, W // 2, 16), 3: (H // 4, W // 4, 32),
        4: (H // 4, W // 4, 32), 5: (H // 4, W // 4, 32),
        6: (H // 8, W // 8, 64), 7: (H // 8, W // 8, 64),
        8: (H // 8, W // 8, 64), 9: (H // 4, W // 4, 32),
        10: (H // 4, W // 4, 32), 11: (H // 2, W // 2, 16),
        12: (H // 2, W // 2, 16), 13: (H, W, 8),
    }


# ---------------------------------------------------------------------------
# phase helpers: weights / chunk widths
# ---------------------------------------------------------------------------
def phase_specs(model, base_path):
    l3 = model["passes"][3]["layers"][0]
    w3 = R.load_conv_weight(l3["weights"], base_path)
    c_out3, c_in3 = w3.shape[0], w3.shape[3]
    spec3 = EO.ExactConvSpec(
        in_kind="f16", w_kind="s8", out_kind="f32", C=c_in3, OC=c_out3,
        phases=4, phase_base=0, bias=True,
        post_scale=float(l3["in_scale"]),
        w_scale=float(l3["weights"]["scale"])).norm()
    l6 = model["passes"][6]["layers"][0]
    w6 = R.load_conv_weight(l6["weights"], base_path)
    c_out6, c_in6 = w6.shape[0], w6.shape[3]
    wsc = float(np.float32(float(l6["weights"]["scale"])))
    spa = EO.ExactConvSpec(
        in_kind="f16", w_kind="s8", out_kind="f32", C=c_in6, OC=c_out6,
        phases=2, phase_base=0, w_scale=wsc).norm()
    spb = EO.ExactConvSpec(
        in_kind="f16", w_kind="s8", out_kind="f32", C=c_in6, OC=c_out6,
        phases=2, phase_base=2, w_scale=wsc).norm()
    return spec3, spa, spb


def phase_elf_bytes(model, base_path):
    return EO.build_elf_bytes(list(phase_specs(model, base_path)))


def column_chunks(H, W, C, OC, max_w=64):
    """Column chunks (c0,c1,wc_pad) for a stride-2 phase pass.

    Constraints: phase_deint W*C <= 2048; gather K <= 64; exactconv geometry
    n_pix = (H//2)*(wc_pad//2) must be divisible by R = 512//OC (else pad the
    last chunk with repeated col 0 and crop the output columns).
    Returns list of (c0, c1, wc_pad), all wc_pad even and <= max_w.
    """
    Hp = H // 2
    R = 512 // OC
    if 512 % OC != 0:
        raise ValueError("OC=%d does not divide 512 (TILE)" % OC)
    need_half = R // int(np.gcd(Hp, R))
    step = 2 * need_half
    wmax = min(max_w, 2048 // C)
    wmax = (wmax // step) * step
    if wmax < step:
        raise ValueError("column_chunks H=%d W=%d C=%d OC=%d: wmax=%d < step=%d"
                         % (H, W, C, OC, wmax, step))
    chunks = []
    c = 0
    while c < W:
        rem = W - c
        wc = min(wmax, rem)
        wc_pad = ((wc + step - 1) // step) * step
        if wc_pad > wmax:
            wc_pad = wmax
        if wc_pad < wc:
            raise ValueError("column_chunks: padding overflow W=%d c=%d" % (W, c))
        # do not let a padded chunk swallow the whole remainder if it could be split
        if wc_pad > rem and rem > wmax:
            raise ValueError("column_chunks: internal split error W=%d c=%d" % (W, c))
        chunks.append((c, c + wc, wc_pad))
        c += wc
    if c != W:
        raise AssertionError(("column_chunks sum", W, c, chunks))
    return chunks


# ---------------------------------------------------------------------------
# p0 / p3 / p6 node builders (shared by single-graph and static per-pass)
# ---------------------------------------------------------------------------
def add_p0_nodes(base, x_name, H, W, model, base_path, prefix="p0"):
    nodes = base["nodes"]
    inputs = base["inputs"]
    l = model["passes"][0]["layers"][0]
    spec = KX.P0_SPEC.norm()
    w = R.load_conv_weight(l["weights"], base_path)
    if w.shape != (16, 2, 2, 7):
        raise ValueError("p0 weight shape %r" % (w.shape,))
    w16 = np.zeros((16, 2, 2, 16), dtype=np.float16)
    w16[:, :, :, :7] = w.astype(np.float16)
    w_ph = [np.ascontiguousarray(w16[:, ky, kx, :].T)
            for ky in range(2) for kx in range(2)]
    bias0 = R.load_bias(l, base_path).astype(np.float16)
    inv = float(np.float32(1.0 / float(l["out_scale"])))
    x16 = "%s_x16" % prefix
    # Stock gather*TmaSt misbehaves for outer > 65535 (observed on device:
    # flat rows 0..11263 are overwritten with rows 65536..76799 and the tail
    # stays unwritten).  Split the flat H*W gather into row bands <= 60000
    # outer rows; bands write disjoint row ranges of x16 via subbuf aliases.
    if H * W <= 60000:
        band_ranges = [(0, H)]
    else:
        nbands = (H * W + 59999) // 60000
        bh = (H + nbands - 1) // nbands
        band_ranges = [(r0, min(H, r0 + bh)) for r0 in range(0, H, bh)]
    for r0, r1 in band_ranges:
        gh = r1 - r0
        g = {"op": "gather", "dtype": "f16", "in": [x_name], "out": x16,
             "dims": [gh * W, 7, 1], "axis": 1, "K": 16,
             "idx_hex": np.asarray([0, 1, 2, 3, 4, 5, 6, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                                   dtype="<i4").tobytes().hex()}
        if len(band_ranges) > 1:
            g["src_off"] = r0 * W * 7
            g["dst_off"] = r0 * W * 16
        nodes.append(g)
    chunks = column_chunks(H, W, 16, 16, max_w=64)
    out = []
    Hp = H // 2
    for ci, (c0, c1, wc_pad) in enumerate(chunks):
        w_ch = (c1 - c0) // 2
        wc_out = wc_pad // 2
        n_pix = Hp * wc_out
        sfx = "" if len(chunks) == 1 else str(ci)
        A = "%s_A%s" % (prefix, sfx)
        Bn = "%s_B%s" % (prefix, sfx)
        sn = "%s_s%s" % (prefix, sfx)
        vn = "%s_v%s" % (prefix, sfx)
        yn = "%s_y%s" % (prefix, sfx)
        if len(chunks) == 1 and wc_pad == W:
            nodes.append({"op": "phase_deint_f16", "in": [x16], "out": A,
                          "H": H, "W": W, "C": 16})
        else:
            idx = list(range(c0, c1)) + [0] * (wc_pad - (c1 - c0))
            xc = "%s_xc%s" % (prefix, sfx)
            nodes.append({"op": "gather", "dtype": "f16", "in": [x16], "out": xc,
                          "dims": [H, W, 16], "axis": 1, "K": wc_pad,
                          "idx_hex": np.asarray(idx, dtype="<i4").tobytes().hex()})
            nodes.append({"op": "phase_deint_f16", "in": [xc], "out": A,
                          "H": H, "W": wc_pad, "C": 16})
        g = EO.geometry(spec, n_pix)
        B = EO.pack_b(spec, w_ph, bias0, g["n_blocks"])
        inputs.append(hexbuf(Bn, B))
        L = n_pix * 16
        nodes += [
            {"op": "exactconv", "in": [A, Bn], "out": sn, "n_pix": n_pix,
             "spec": spec_dict(spec)},
            {"op": "elem_affine_f32", "in": [sn], "out": vn, "len": L,
             "ka": inv, "kb": 0.0, "bias": 0.0, "lo": float("-inf"),
             "hi": float("inf")},
            {"op": "stock_quant_f32_i8", "in": [vn], "out": yn, "W": 16,
             "R": n_pix, "scale": 1.0, "zp": 0, "scale_dtype": "f32"},
        ]
        out.append({"c0": c0, "c1": c1, "wc_pad": wc_pad, "out": yn,
                    "valid_w": w_ch, "shape": (Hp, wc_out, 16)})
    return out


def add_p36_nodes(base, x_name, H, W, C, pass_idx, model, base_path, prefix=None):
    nodes = base["nodes"]
    inputs = base["inputs"]
    prefix = prefix or ("p%d" % pass_idx)
    l = model["passes"][pass_idx]["layers"][0]
    w = R.load_conv_weight(l["weights"], base_path)
    Cout, Cin = w.shape[0], w.shape[3]
    if Cin != C:
        raise ValueError("p%d weight Cin=%d vs input C=%d" % (pass_idx, Cin, C))
    xf = "%s_xf" % prefix
    nodes.append({"op": "dense_s8_f16", "in": [x_name], "out": xf,
                  "len": H * W * C})
    spec3, spa, spb = phase_specs(model, base_path)
    wph = [np.ascontiguousarray(w[:, ky, kx, :].T)
           for ky in range(2) for kx in range(2)]
    sca = model["passes"][pass_idx]["scalars"]
    inv = np.empty(Cout, dtype=np.float32)
    half = Cout // 2
    inv[:half] = np.float32(1.0 / float(sca["quantOutputScale0"]))
    inv[half:] = np.float32(1.0 / float(sca["quantOutputScale1"]))
    if pass_idx == 3:
        bias16 = R.load_bias(l, base_path).astype(np.float16)
    else:
        bias6 = R.load_bias(l, base_path).astype(np.float32)
    chunks = column_chunks(H, W, C, Cout, max_w=64)
    out = []
    Hp = H // 2
    for ci, (c0, c1, wc_pad) in enumerate(chunks):
        w_ch = (c1 - c0) // 2
        wc_out = wc_pad // 2
        n_pix = Hp * wc_out
        sfx = "" if len(chunks) == 1 else str(ci)
        A = "%s_A%s" % (prefix, sfx)
        if len(chunks) == 1 and wc_pad == W:
            nodes.append({"op": "phase_deint_f16", "in": [xf], "out": A,
                          "H": H, "W": W, "C": C})
        else:
            idx = list(range(c0, c1)) + [0] * (wc_pad - (c1 - c0))
            xc = "%s_xc%s" % (prefix, sfx)
            nodes.append({"op": "gather", "dtype": "f16", "in": [xf], "out": xc,
                          "dims": [H, W, C], "axis": 1, "K": wc_pad,
                          "idx_hex": np.asarray(idx, dtype="<i4").tobytes().hex()})
            nodes.append({"op": "phase_deint_f16", "in": [xc], "out": A,
                          "H": H, "W": wc_pad, "C": C})
        L = n_pix * Cout
        N = ((L + 511) // 512) * 512
        if pass_idx == 3:
            g = EO.geometry(spec3, n_pix)
            B = EO.pack_b(spec3, wph, bias16, g["n_blocks"])
            Bn = "%s_B%s" % (prefix, sfx)
            mn = "%s_mvec%s" % (prefix, sfx)
            sn = "%s_s%s" % (prefix, sfx)
            vn = "%s_vq%s" % (prefix, sfx)
            yn = "%s_y%s" % (prefix, sfx)
            inputs += [hexbuf(Bn, B), hexbuf(mn, tiled(inv, N).tobytes())]
            nodes += [
                {"op": "exactconv", "in": [A, Bn], "out": sn, "n_pix": n_pix,
                 "spec": spec_dict(spec3), "elf": ELF_PHASE},
                {"op": "elem_mul_f32", "in": [sn, mn], "out": vn, "len": L,
                 "bias": 0.0, "lo": float("-inf"), "hi": float("inf")},
                {"op": "stock_quant_f32_i8", "in": [vn], "out": yn, "W": Cout,
                 "R": n_pix, "scale": 1.0, "zp": 0, "scale_dtype": "f32"},
            ]
        else:
            ga = EO.geometry(spa, n_pix)
            gb = EO.geometry(spb, n_pix)
            Ba = EO.pack_b(spa, wph[:2], None, ga["n_blocks"])
            Bb = EO.pack_b(spb, wph[2:], None, gb["n_blocks"])
            ban = "%s_Ba%s" % (prefix, sfx)
            bbn = "%s_Bb%s" % (prefix, sfx)
            bvn = "%s_bias%s" % (prefix, sfx)
            mn = "%s_mvec%s" % (prefix, sfx)
            san = "%s_sa%s" % (prefix, sfx)
            sbn = "%s_sb%s" % (prefix, sfx)
            sumn = "%s_sum%s" % (prefix, sfx)
            wsn = "%s_ws%s" % (prefix, sfx)
            vn = "%s_v%s" % (prefix, sfx)
            vqn = "%s_vq%s" % (prefix, sfx)
            yn = "%s_y%s" % (prefix, sfx)
            bv = np.zeros(N, dtype=np.float32)
            bv[:L] = tiled(bias6, N)[:L]
            inputs += [hexbuf(ban, Ba), hexbuf(bbn, Bb),
                       hexbuf(bvn, bv.tobytes()),
                       hexbuf(mn, tiled(inv, N).tobytes())]
            wsc = float(np.float32(float(l["weights"]["scale"])))
            isc = float(np.float32(float(l["in_scale"])))
            nodes += [
                {"op": "exactconv", "in": [A, ban], "out": san, "n_pix": n_pix,
                 "spec": spec_dict(spa), "elf": ELF_PHASE},
                {"op": "exactconv", "in": [A, bbn], "out": sbn, "n_pix": n_pix,
                 "spec": spec_dict(spb), "elf": ELF_PHASE},
                {"op": "tile_add_f32", "in": [san, sbn], "out": sumn, "len": L},
                {"op": "elem_affine_f32", "in": [sumn], "out": wsn, "len": L,
                 "ka": wsc, "kb": 0.0, "bias": 0.0, "lo": float("-inf"),
                 "hi": float("inf")},
                {"op": "elem_affine_f32", "in": [wsn, bvn], "out": vn, "len": L,
                 "ka": isc, "kb": 1.0, "bias": 0.0, "lo": float("-inf"),
                 "hi": float("inf")},
                {"op": "elem_mul_f32", "in": [vn, mn], "out": vqn, "len": L,
                 "bias": 0.0, "lo": float("-inf"), "hi": float("inf")},
                {"op": "stock_quant_f32_i8", "in": [vqn], "out": yn, "W": Cout,
                 "R": n_pix, "scale": 1.0, "zp": 0, "scale_dtype": "f32"},
            ]
        out.append({"c0": c0, "c1": c1, "wc_pad": wc_pad, "out": yn,
                    "valid_w": w_ch, "shape": (Hp, wc_out, Cout)})
    return out


def combine_column_chunks(env, chunks, Hout, Wout, Cout, dtype=np.int8):
    full = np.empty((Hout, Wout, Cout), dtype=dtype)
    itemsize = np.dtype(dtype).itemsize
    for ch in chunks:
        wc_out = ch["shape"][1]
        need = Hout * wc_out * Cout * itemsize
        v = env[ch["out"]]
        raw = v[:need].tobytes() if isinstance(v, np.ndarray) else bytes(v)[:need]
        if len(raw) < need:
            raise ValueError("chunk %s too short (%d < %d)" % (ch["out"], len(raw), need))
        part = np.frombuffer(raw, dtype=dtype).reshape(Hout, wc_out, Cout)
        vw = ch["valid_w"]
        c0 = ch["c0"] // 2
        full[:, c0:c0 + vw, :] = part[:, :vw, :]
    return full


# ---------------------------------------------------------------------------
# single-graph builder (64x40)
# ---------------------------------------------------------------------------
def _rewire(ir, old, new):
    for nd in ir["nodes"]:
        if isinstance(nd.get("in"), list):
            nd["in"] = [new if v == old else v for v in nd["in"]]
        for k in ("a", "b", "input"):
            if nd.get(k) == old:
                nd[k] = new
    ir["inputs"] = [it for it in ir.get("inputs", []) if it["name"] != old]
    return ir


def _merge_ir(base, ir_local, prefix):
    ir_local = copy.deepcopy(ir_local)
    bound = set()
    for it in ir_local.get("inputs", []):
        bound.add(it["name"])
    for nd in ir_local["nodes"]:
        if nd.get("out") is not None:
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
    for it in ir_local.get("inputs", []):
        it["name"] = ren(it["name"])
    ir_local["outputs"] = [ren(v) for v in ir_local.get("outputs", [])]
    base["inputs"] += ir_local.get("inputs", [])
    base["nodes"] += ir_local["nodes"]
    return ir_local["outputs"]


def _add_body(base, model, pass_idx, cur, shapes):
    prev_shape = shapes[pass_idx - 1]
    dummy = np.zeros(prev_shape, dtype=np.int8)
    ir, osh = BE.build_body_ir(model, pass_idx, dummy)
    if tuple(osh) != shapes[pass_idx]:
        raise ValueError("pass %d body out shape %r != %r"
                         % (pass_idx, osh, shapes[pass_idx]))
    _rewire(ir, "x", cur)
    outs = _merge_ir(base, ir, "p%02d" % pass_idx)
    if len(outs) != 1:
        raise ValueError("pass %d body returned %d outputs" % (pass_idx, len(outs)))
    return outs[0]


def _add_ct2d(base, model, pass_idx, cur, skip, shapes):
    ir, meta = EC.build_pass_ir(pass_idx, x=None, x_shape=shapes[pass_idx - 1],
                                x_name=cur, skip_name=skip, model=model)
    ext = set(meta.get("external_inputs", []))
    ir["inputs"] = [it for it in ir["inputs"] if it["name"] not in ext]
    outs = _merge_ir(base, ir, "p%02d" % pass_idx)
    if len(outs) != 1:
        raise ValueError("pass %d CT2D returned %d outputs" % (pass_idx, len(outs)))
    fs = tuple(meta.get("full_shape", ()))
    if fs and fs != shapes[pass_idx]:
        raise ValueError("pass %d CT2D shape %r != %r"
                         % (pass_idx, fs, shapes[pass_idx]))
    return outs[0]


def build_full_ir(model, x_in, base_path=None, elf_phase=ELF_PHASE):
    base_path = base_path or os.path.join(WS, "tools", "fsr4")
    x = np.ascontiguousarray(x_in.astype(np.float16))
    H, W, _ = x.shape
    shapes = pass_shapes(H, W)
    base = {"inputs": [hexbuf("x", x.tobytes())], "nodes": [], "outputs": []}
    pass_outs = {}
    ch0 = add_p0_nodes(base, "x", H, W, model, base_path, prefix="p0")
    if len(ch0) != 1:
        raise ValueError("build_full_ir: p0 needs a single column chunk (W=%d), got %r; "
                         "use per-pass static chain for 320x240" % (W, len(ch0)))
    cur = ch0[0]["out"]
    pass_outs[0] = cur
    for pi in (1, 2):
        cur = _add_body(base, model, pi, cur, shapes)
        pass_outs[pi] = cur
    ch3 = add_p36_nodes(base, cur, shapes[2][0], shapes[2][1], shapes[2][2],
                        3, model, base_path, prefix="p3")
    if len(ch3) != 1:
        raise ValueError("build_full_ir: p3 needs a single column chunk, got %r" % (len(ch3),))
    cur = ch3[0]["out"]
    pass_outs[3] = cur
    for pi in (4, 5):
        cur = _add_body(base, model, pi, cur, shapes)
        pass_outs[pi] = cur
    ch6 = add_p36_nodes(base, cur, shapes[5][0], shapes[5][1], shapes[5][2],
                        6, model, base_path, prefix="p6")
    if len(ch6) != 1:
        raise ValueError("build_full_ir: p6 needs a single column chunk, got %r" % (len(ch6),))
    cur = ch6[0]["out"]
    pass_outs[6] = cur
    for pi in (7, 8):
        cur = _add_body(base, model, pi, cur, shapes)
        pass_outs[pi] = cur
    cur = _add_ct2d(base, model, 9, cur, pass_outs[5], shapes)
    pass_outs[9] = cur
    cur = _add_body(base, model, 10, cur, shapes)
    pass_outs[10] = cur
    cur = _add_ct2d(base, model, 11, cur, pass_outs[2], shapes)
    pass_outs[11] = cur
    cur = _add_body(base, model, 12, cur, shapes)
    pass_outs[12] = cur
    cur = _add_ct2d(base, model, 13, cur, None, shapes)
    pass_outs[13] = cur
    base["outputs"] = [cur]
    return base, cur, shapes, pass_outs


# ---------------------------------------------------------------------------
# single-graph chunked builder (320x240, task-22)
# ---------------------------------------------------------------------------
def _copy2d(src, out, dtype, src_off=0, dst_off=0, rows=1, copy=1,
            src_row=None, dst_row=None, out_bytes=None):
    """2D strided copy2d node (element units; GC auto-splits copy>512)."""
    nd = {"op": "copy2d", "in": [src], "out": out, "dtype": dtype,
          "src_off": int(src_off), "dst_off": int(dst_off),
          "rows": int(rows), "copy": int(copy),
          "src_row": int(copy if src_row is None else src_row),
          "dst_row": int(copy if dst_row is None else dst_row)}
    if out_bytes is not None:
        nd["out_bytes"] = int(out_bytes)
    return nd


def _prefixed_ir(ir_local, prefix, drop_inputs=(), external=()):
    """Deep-copy ir_local; prefix all bound names, drop selected input decls.

    external names (e.g. upstream skip buffer) are neither renamed nor kept as
    input declarations; node references to them stay unchanged.
    Returns (ir, mapping old_name -> prefixed_name).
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
    """copy2d nodes producing xp{r0} (zero halo) and xc{r0} for row chunks."""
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


def _combine_column_chunks_nodes(chunks, dst, Hout, Wout, Cout, dtype="u8"):
    """copy2d nodes combining p0/p3/p6 column chunk outputs into dst."""
    nodes = []
    itemsize = 2 if dtype == "f16" else 1
    for ch in chunks:
        wc_out = ch["shape"][1]
        c0 = ch["c0"] // 2
        vw = ch["valid_w"]
        nodes.append(_copy2d(
            ch["out"], dst, dtype,
            src_off=0, dst_off=c0 * Cout,
            rows=Hout, copy=vw * Cout,
            src_row=wc_out * Cout, dst_row=Wout * Cout,
            out_bytes=Hout * Wout * Cout * itemsize + 4096))
    return nodes


def _add_body_chunked(base, model, pass_idx, cur, shapes, prefix):
    prev_shape = shapes[pass_idx - 1]
    h, w, c = prev_shape
    dummy = np.zeros(prev_shape, dtype=np.int8)
    p = model["passes"][pass_idx]
    if p["op"] == "convnext_block":
        ir, osh, row_chunks = BE.build_cnb_chunked_ir(model, pass_idx, dummy)
    elif p["op"] == "fasternet_block":
        ir, osh, row_chunks = BE.build_fnb_chunked_ir(model, pass_idx, dummy)
    else:
        raise ValueError("pass %d op=%r is not a body pass" % (pass_idx, p["op"]))
    if tuple(osh) != tuple(shapes[pass_idx]):
        raise ValueError("pass %d body out shape %r != %r"
                         % (pass_idx, osh, shapes[pass_idx]))
    Hout, Wout, Cout = shapes[pass_idx]
    drop = set()
    for r0, r1 in row_chunks:
        drop.add("xp%d" % r0)
        drop.add("xc%d" % r0)
    new_ir, mp = _prefixed_ir(ir, prefix, drop_inputs=drop)
    pre = _row_chunk_input_nodes(mp, row_chunks, cur, h, w, c)
    post = []
    for i, (r0, r1) in enumerate(row_chunks):
        hc = r1 - r0
        post.append(_copy2d(
            mp[ir["outputs"][i]], prefix + "_out", "u8",
            src_off=0, dst_off=r0 * w * Cout,
            rows=hc, copy=w * Cout, src_row=w * Cout, dst_row=w * Cout,
            out_bytes=Hout * Wout * Cout + 4096))
    base["inputs"] += new_ir["inputs"]
    base["nodes"] += pre + new_ir["nodes"] + post
    return prefix + "_out"


def build_ct2d_chunked_ir(model, pass_idx, base, cur, skip, shapes, prefix):
    """Single-graph CT2D pass (p9/p11/p13) with row/col chunks connected.

    Row slices of cur are copied into xp{r0}/xc{r0}; skip slices are taken from
    the upstream skip buffer with stock gather inside EC; chunk outputs are
    combined into one parent buffer with copy2d.
    """
    h, w, c = shapes[pass_idx - 1]
    x_dummy = np.zeros((h, w, c), dtype=np.int8)
    ir, meta = EC.build_pass_ir(pass_idx, x=x_dummy,
                                skip_name=skip,
                                row_chunked=True, chunked_cols=True,
                                max_col=32, model=model)
    fs = tuple(meta.get("full_shape", ()))
    if fs and fs != tuple(shapes[pass_idx]):
        raise ValueError("pass %d CT2D shape %r != %r"
                         % (pass_idx, fs, shapes[pass_idx]))
    row_chunks = []
    for ch in meta["chunks"]:
        key = (ch["r0"], ch["r1"])
        if key not in row_chunks:
            row_chunks.append(key)
    drop = set()
    for r0, r1 in row_chunks:
        drop.add("xp%d" % r0)
        drop.add("xc%d" % r0)
    external = set()
    if skip is not None:
        drop.add(skip)
        external.add(skip)
    new_ir, mp = _prefixed_ir(ir, prefix, drop_inputs=drop, external=external)
    pre = _row_chunk_input_nodes(mp, row_chunks, cur, h, w, c)
    out_dtype = "f16" if meta.get("out_dtype") == "f16" else "u8"
    itemsize = 2 if out_dtype == "f16" else 1
    Hout, Wout, Cout = shapes[pass_idx]
    post = []
    for ch in meta["chunks"]:
        hc, Wc = ch["hc"], ch["Wc"]
        src = mp[ch["name"]]
        post.append(_copy2d(
            src, prefix + "_out", out_dtype,
            src_off=0,
            dst_off=(2 * ch["r0"]) * (2 * w) * Cout + (2 * ch["x0"]) * Cout,
            rows=2 * hc, copy=2 * Wc * Cout,
            src_row=2 * Wc * Cout, dst_row=2 * w * Cout,
            out_bytes=Hout * Wout * Cout * itemsize + 4096))
    base["inputs"] += new_ir["inputs"]
    base["nodes"] += pre + new_ir["nodes"] + post
    return prefix + "_out"


def build_full_ir_chunked(model, x_in, base_path=None, elf_phase=ELF_PHASE):
    """Single graph for 320x240: chunked p0/p3/p6, body and CT2D passes,
    all chunks combined into parent buffers with copy2d (subbuf aliases)."""
    base_path = base_path or os.path.join(WS, "tools", "fsr4")
    x = np.ascontiguousarray(x_in.astype(np.float16))
    H, W, _ = x.shape
    shapes = pass_shapes(H, W)
    base = {"inputs": [hexbuf("x", x.tobytes())], "nodes": [], "outputs": []}
    pass_outs = {}

    ch0 = add_p0_nodes(base, "x", H, W, model, base_path, prefix="p0")
    base["nodes"] += _combine_column_chunks_nodes(
        ch0, "p0_out", shapes[0][0], shapes[0][1], shapes[0][2])
    cur = "p0_out"
    pass_outs[0] = cur
    for pi in (1, 2):
        cur = _add_body_chunked(base, model, pi, cur, shapes, "p%02d" % pi)
        pass_outs[pi] = cur
    ch3 = add_p36_nodes(base, cur, shapes[2][0], shapes[2][1], shapes[2][2],
                        3, model, base_path, prefix="p3")
    base["nodes"] += _combine_column_chunks_nodes(
        ch3, "p3_out", shapes[3][0], shapes[3][1], shapes[3][2])
    cur = "p3_out"
    pass_outs[3] = cur
    for pi in (4, 5):
        cur = _add_body_chunked(base, model, pi, cur, shapes, "p%02d" % pi)
        pass_outs[pi] = cur
    ch6 = add_p36_nodes(base, cur, shapes[5][0], shapes[5][1], shapes[5][2],
                        6, model, base_path, prefix="p6")
    base["nodes"] += _combine_column_chunks_nodes(
        ch6, "p6_out", shapes[6][0], shapes[6][1], shapes[6][2])
    cur = "p6_out"
    pass_outs[6] = cur
    for pi in (7, 8):
        cur = _add_body_chunked(base, model, pi, cur, shapes, "p%02d" % pi)
        pass_outs[pi] = cur
    cur = build_ct2d_chunked_ir(model, 9, base, cur, pass_outs[5], shapes, "p09")
    pass_outs[9] = cur
    cur = _add_body_chunked(base, model, 10, cur, shapes, "p10")
    pass_outs[10] = cur
    cur = build_ct2d_chunked_ir(model, 11, base, cur, pass_outs[2], shapes, "p11")
    pass_outs[11] = cur
    cur = _add_body_chunked(base, model, 12, cur, shapes, "p12")
    pass_outs[12] = cur
    cur = build_ct2d_chunked_ir(model, 13, base, cur, None, shapes, "p13")
    pass_outs[13] = cur
    base["outputs"] = [cur]
    return base, cur, shapes, pass_outs


# ---------------------------------------------------------------------------
# static per-pass builder (320x240 and any shape, local interpret)
# ---------------------------------------------------------------------------
def build_static_pass_ir(model, pass_idx, x_cur, skip_cur=None, shape_name=None):
    base_path = os.path.join(WS, "tools", "fsr4")
    x_cur = np.ascontiguousarray(x_cur)
    if pass_idx == 0:
        x = x_cur.astype(np.float16)
        H, W, _ = x.shape
        base = {"inputs": [hexbuf("x", x.tobytes())], "nodes": [], "outputs": []}
        chunks = add_p0_nodes(base, "x", H, W, model, base_path, prefix="p0")
        base["outputs"] = [ch["out"] for ch in chunks]
        return base, {"kind": "p0", "chunks": chunks, "shape": (H // 2, W // 2, 16)}
    if pass_idx in (3, 6):
        x = np.ascontiguousarray(x_cur, dtype=np.int8)
        H, W, C = x.shape
        base = {"inputs": [hexbuf("x", x.tobytes())], "nodes": [], "outputs": []}
        chunks = add_p36_nodes(base, "x", H, W, C, pass_idx, model, base_path,
                               prefix="p%d" % pass_idx)
        Cout = chunks[0]["shape"][2]
        base["outputs"] = [ch["out"] for ch in chunks]
        return base, {"kind": "p36", "chunks": chunks,
                      "shape": (H // 2, W // 2, Cout)}
    p = model["passes"][pass_idx]
    if p["op"] in ("convnext_block", "fasternet_block"):
        x = np.ascontiguousarray(x_cur, dtype=np.int8)
        row_chunked = (shape_name != "64x40")
        if row_chunked:
            if p["op"] == "convnext_block":
                ir, osh, chunks = BE.build_cnb_chunked_ir(model, pass_idx, x)
            else:
                ir, osh, chunks = BE.build_fnb_chunked_ir(model, pass_idx, x)
            return ir, {"kind": "rowchunk", "chunks": chunks, "oshape": osh}
        ir, osh = BE.build_body_ir(model, pass_idx, x)
        return ir, {"kind": "plain", "out": ir["outputs"][0], "oshape": osh}
    # CT2D passes 9,11,13
    x = np.ascontiguousarray(x_cur, dtype=np.int8)
    skip = None if skip_cur is None else np.ascontiguousarray(skip_cur, dtype=np.int8)
    row_chunked = (shape_name != "64x40")
    ir, meta = EC.build_pass_ir(pass_idx, x=x, skip=skip,
                                row_chunked=row_chunked,
                                chunked_cols=row_chunked, max_col=32, model=model)
    return ir, {"kind": "ct2d", "ct2d_meta": meta}


def evaluate_static(ir, meta, ref_shape):
    comp = GC.compile_graph(ir)
    env = GC.interpret(ir, comp)
    kind = meta["kind"]
    if kind == "p0":
        got = combine_column_chunks(env, meta["chunks"], ref_shape[0], ref_shape[1],
                                    ref_shape[2], dtype=np.int8)
    elif kind == "p36":
        got = combine_column_chunks(env, meta["chunks"], ref_shape[0], ref_shape[1],
                                    ref_shape[2], dtype=np.int8)
    elif kind == "plain":
        out = meta["out"]
        v = env[out]
        need = int(np.prod(ref_shape)) * (1 if ref_shape[2] else 1)
        need = int(np.prod(ref_shape))
        raw = v[:need].tobytes() if isinstance(v, np.ndarray) else bytes(v)[:need]
        got = np.frombuffer(raw, dtype=np.int8).reshape(ref_shape)
    elif kind == "rowchunk":
        osh = meta["oshape"]
        out = np.empty(osh, dtype=np.int8)
        w, oc = osh[1], osh[2]
        for i, (r0, r1) in enumerate(meta["chunks"]):
            hc = r1 - r0
            need = hc * w * oc
            v = env[ir["outputs"][i]]
            raw = v[:need].tobytes() if isinstance(v, np.ndarray) else bytes(v)[:need]
            out[r0:r1] = np.frombuffer(raw, dtype=np.int8).reshape(hc, w, oc)
        got = out
    elif kind == "ct2d":
        got = EC.combine_outputs(env, meta["ct2d_meta"])
    else:
        raise ValueError("unknown meta kind %r" % kind)
    return got, comp, env


def evaluate_local(shape_name="64x40", seed=None, verbose=True):
    # All chunked shapes (320x240 and larger) use the single chunked graph;
    # 320x240 keeps its historical per-pass-static path for the regression.
    if shape_name not in ("64x40", "320x240"):
        return evaluate_local_full(shape_name, seed=seed, verbose=verbose)
    model, base_path, x_in, res = EC.load_case(shape_name, seed=seed)
    rec = {"shape": shape_name, "seed": seed}
    if shape_name == "64x40":
        ir, cur, shapes, pass_outs = build_full_ir(model, x_in, base_path)
        comp = GC.compile_graph(ir)
        env = GC.interpret(ir, comp)
        rows = []
        for i in PASSES:
            nm = pass_outs[i]
            v = env[nm]
            ref = res[i]
            raw = v[:ref.nbytes].tobytes() if isinstance(v, np.ndarray) else bytes(v)[:ref.nbytes]
            got = np.frombuffer(raw, dtype=ref.dtype).reshape(ref.shape)
            row = _cmp(got, ref)
            row["pass"] = i
            row["out_name"] = nm
            rows.append(row)
        rec.update({
            "mode": "single-graph",
            "nodes": len(ir["nodes"]), "inputs": len(ir["inputs"]),
            "plan_bytes": len(comp["plan"]),
            "elem_elf": comp.get("elem_elf"), "phase_elf": comp.get("phase_elf"),
            "passes": rows,
            "all_zero": all(r["element_mismatch"] == 0 for r in rows),
            "final_mismatch": rows[13]["element_mismatch"],
            "final_bits": rows[13]["fnv64"],
            "final_ref_bits": rows[13]["ref_fnv64"],
        })
        if verbose:
            print("[local %s] single-graph nodes=%d inputs=%d plan=%dB all_zero=%s final_bits=%s"
                  % (shape_name, len(ir["nodes"]), len(ir["inputs"]),
                     len(comp["plan"]), rec["all_zero"], rows[13]["fnv64"]))
            for r in rows:
                print("  p%02d %-12s mismatch=%d/%d bytes=%d maxabs=%.6g fnv=%s"
                      % (r["pass"], r["out_name"], r["element_mismatch"], r["total"],
                         r["bytes_mismatch"], r["maxabs"], r["fnv64"]))
        return rec
    # per-pass static chain (320x240 etc.)
    cur = x_in
    pass_outs = {}
    rows = []
    for i in PASSES:
        skip = None
        if i in (9, 11, 13):
            sp = EC.skip_producer(i, model)
            skip = pass_outs[sp] if sp is not None else None
        ir, meta = build_static_pass_ir(model, i, cur, skip, shape_name)
        got, comp, env = evaluate_static(ir, meta, res[i].shape)
        row = _cmp(got, res[i])
        row["pass"] = i
        row["nodes"] = len(ir["nodes"])
        row["out_name"] = ir["outputs"][0] if len(ir["outputs"]) == 1 else "chunks=%d" % len(ir["outputs"])
        rows.append(row)
        if verbose:
            print("  [local %s] p%02d nodes=%d mismatch=%d/%d maxabs=%.6g fnv=%s"
                  % (shape_name, i, len(ir["nodes"]), row["element_mismatch"],
                     row["total"], row["maxabs"], row["fnv64"]))
        cur = got
        pass_outs[i] = got
    rec.update({
        "mode": "per-pass-static",
        "passes": rows,
        "all_zero": all(r["element_mismatch"] == 0 for r in rows),
        "final_mismatch": rows[13]["element_mismatch"],
        "final_bits": rows[13]["fnv64"],
        "final_ref_bits": rows[13]["ref_fnv64"],
    })
    if verbose:
        print("[local %s] per-pass chain all_zero=%s final_bits=%s"
              % (shape_name, rec["all_zero"], rows[13]["fnv64"]))
    return rec


def evaluate_local_full(shape_name="320x240", seed=None, verbose=True):
    """Single-graph chunked local check (GC.interpret) for 320x240 and larger."""
    model, base_path, x_in, res = EC.load_case(shape_name, seed=seed)
    t0 = time.time()
    ir, cur, shapes, pass_outs = build_full_ir_chunked(model, x_in, base_path)
    comp = GC.compile_graph(ir)
    plan_bytes_orig = len(comp["plan"])
    arena = GC.pack_arena(comp, pin_names=set(pass_outs.values()) |
                          set(ir.get("outputs", [])))
    env = GC.interpret(ir, comp)
    rows = []
    for i in PASSES:
        nm = pass_outs[i]
        v = env[nm]
        ref = res[i]
        raw = v[:ref.nbytes].tobytes() if isinstance(v, np.ndarray) else bytes(v)[:ref.nbytes]
        got = np.frombuffer(raw, dtype=ref.dtype).reshape(ref.shape)
        row = _cmp(got, ref)
        row["pass"] = i
        row["out_name"] = nm
        rows.append(row)
    rec = {
        "shape": shape_name, "seed": seed,
        "mode": "single-graph-chunked",
        "nodes": len(ir["nodes"]), "inputs": len(ir["inputs"]),
        "plan_bytes": plan_bytes_orig, "aliases": len(comp.get("aliases", {})),
        "bufs": len(comp["bufs"]),
        "buf_bytes": int(sum(b["size"] for b in comp["bufs"].values())),
        "plan_bytes_arena": len(comp["plan"]),
        "arena": arena,
        "elem_elf": comp.get("elem_elf"), "phase_elf": comp.get("phase_elf"),
        "passes": rows,
        "all_zero": all(r["element_mismatch"] == 0 for r in rows),
        "final_mismatch": rows[13]["element_mismatch"],
        "final_bits": rows[13]["fnv64"],
        "final_ref_bits": rows[13]["ref_fnv64"],
        "seconds": round(time.time() - t0, 2),
    }
    if verbose:
        print("[local %s] single-graph-chunked nodes=%d inputs=%d plan=%dB "
              "arena_plan=%dB aliases=%d all_zero=%s final_bits=%s (%.1fs) "
              "arena=%.1fMB kept=%.1fMB zero=%.1fMB total=%.1fMB edges+%d"
              % (shape_name, rec["nodes"], rec["inputs"], rec["plan_bytes"],
                 rec["plan_bytes_arena"], rec["aliases"], rec["all_zero"],
                 rec["final_bits"], rec["seconds"],
                 arena["arena_size"] / 1e6, arena["kept_bytes"] / 1e6,
                 arena["zero_size"] / 1e6, arena["buf_bytes_after"] / 1e6,
                 arena["reuse_edges"]))
        for r in rows:
            print("  p%02d %-12s mismatch=%d/%d bytes=%d maxabs=%.6g fnv=%s"
                  % (r["pass"], r["out_name"], r["element_mismatch"], r["total"],
                     r["bytes_mismatch"], r["maxabs"], r["fnv64"]))
    return rec


def evaluate_compile_only(shape_name, seed=0, verbose=True, split_nodes=3000):
    """Build IR + compile plan + pack_arena + input-size stats, no interpret.

    Offline feasibility record for large shapes (e.g. 1920x1080): the logical
    buffers (37.9 GB on 1080p) are never allocated, only compiler metadata and
    the emitted plan/input hex buffers are built.
    """
    model, base_path, x_in, res = EC.load_case(shape_name, seed=seed)
    t0 = time.time()
    ir, cur, shapes, pass_outs = build_full_ir_chunked(model, x_in, base_path)
    tb = time.time()
    comp = GC.compile_graph(ir)
    tc = time.time()
    plan_bytes_raw = len(comp["plan"])
    arena = GC.pack_arena(comp, pin_names=set(pass_outs.values()) |
                          set(ir.get("outputs", [])))
    ta = time.time()
    plan = comp["plan"]
    lines = plan.splitlines()
    plan_nodes = sum(1 for l in lines if l.startswith("node "))
    plan_edges = sum(1 for l in lines if l.startswith("edge "))
    plan_buf_lines = sum(1 for l in lines if l.startswith("buf "))
    plan_subbuf_lines = sum(1 for l in lines if l.startswith("subbuf "))
    hex_files = 0
    hex_raw_bytes = 0
    hex_file_bytes = 0
    hex_chars = 0
    for b in comp["bufs"].values():
        if b["init"].startswith("hex:"):
            hex_files += 1
            nch = len(b["init"]) - 4
            hex_chars += nch
            hex_raw_bytes += nch // 2
            hex_file_bytes += b["size"]
    output_bytes = int(sum(comp["bufs"][nm]["size"] for nm in pass_outs.values()))
    rec = {
        "shape": shape_name, "seed": seed, "mode": "compile-only",
        "nodes": len(ir["nodes"]), "inputs": len(ir["inputs"]),
        "bufs": len(comp["bufs"]), "aliases": len(comp.get("aliases", {})),
        "buf_bytes": int(sum(b["size"] for b in comp["bufs"].values())),
        "plan_bytes": plan_bytes_raw,
        "plan_bytes_arena": len(plan),
        "plan_nodes": plan_nodes, "plan_edges": plan_edges,
        "plan_buf_lines": plan_buf_lines, "plan_subbuf_lines": plan_subbuf_lines,
        "split_nodes": split_nodes,
        "split_segments": (plan_nodes + split_nodes - 1) // split_nodes,
        "hex_files": hex_files, "hex_raw_bytes": hex_raw_bytes,
        "hex_file_bytes": hex_file_bytes, "hex_chars": hex_chars,
        "output_bytes": output_bytes,
        "arena": arena,
        "final_ref_bits": _fnv64(res[13].tobytes()),
        "build_s": round(tb - t0, 2), "compile_s": round(tc - tb, 2),
        "arena_s": round(ta - tc, 2),
        "seconds": round(ta - t0, 2),
    }
    if verbose:
        print("[compile-only %s] nodes=%d inputs=%d plan=%dB arena_plan=%dB "
              "plan_nodes=%d edges=%d segs=%d hex_files=%d hex=%.1fMB(raw %.1fMB) "
              "kept=%.1fMB total=%.1fMB build=%.2fs compile=%.2fs arena=%.2fs (%.1fs)"
              % (shape_name, rec["nodes"], rec["inputs"], rec["plan_bytes"],
                 rec["plan_bytes_arena"], plan_nodes, plan_edges,
                 rec["split_segments"], hex_files, hex_file_bytes / 1e6,
                 hex_raw_bytes / 1e6, arena["kept_bytes"] / 1e6,
                 arena["buf_bytes_after"] / 1e6, rec["build_s"],
                 rec["compile_s"], rec["arena_s"], rec["seconds"]))
    return rec


# ---------------------------------------------------------------------------
# device verify (64x40 single graph)
# ---------------------------------------------------------------------------
def _adb(*a, check=True, timeout=300):
    r = subprocess.run([ADB, "-s", SERIAL, *a], capture_output=True, text=True,
                       timeout=timeout)
    if check and r.returncode != 0:
        print("ADB FAIL", a[:3], (r.stdout or "")[-300:], (r.stderr or "")[-300:])
        raise RuntimeError("adb %r failed rc=%d" % (a[:2], r.returncode))
    return r


def _default_elf_map(d):
    return {
        "exactconv.elf": os.path.join(WS, "artifacts/xmnpu/kernels/exactconv.elf"),
        "exact_ct2d.elf": os.path.join(WS, "artifacts/xmnpu/kernels/exact_ct2d.elf"),
        "exact_phase_f16s8.elf": os.path.join(d, ELF_PHASE),
        "dense_cvt.elf": os.path.join(WS, "artifacts/xmnpu/kernels/dense_cvt.elf"),
        "elem.elf": os.path.join(WS, "artifacts/xmnpu/kernels/elem.elf"),
        "quant.elf": os.path.join(WS, "artifacts/xmnpu/quantraw/quant.elf"),
        "convSplitHW.elf": os.path.join(WS, "artifacts/xmnpu/conv_raw/conv_16x16_c16_oc16_3x3_f16.elf"),
        "elf30_gatherFloat.elf": os.path.join(WS, "artifacts/mac-analysis/kernels/elf30_gatherFloat.elf"),
        "demo_add_f16_add.elf": os.path.join(WS, "artifacts/xmnpu/tile/elfs/demo_add_f16_add.elf"),
        "demo_add_f32_add.elf": os.path.join(WS, "artifacts/xmnpu/tile/elfs/demo_add_f32_add.elf"),
        "demo_add_f16_mul.elf": os.path.join(WS, "artifacts/xmnpu/tile/elfs/demo_add_f16_mul.elf"),
        "demo_add_f32_mul.elf": os.path.join(WS, "artifacts/xmnpu/tile/elfs/demo_add_f32_mul.elf"),
        "demo_add_f16_copy.elf": os.path.join(WS, "artifacts/xmnpu/tile/elfs/demo_add_f16_copy.elf"),
        "demo_add_u8_copy.elf": os.path.join(WS, "artifacts/xmnpu/tile/elfs/demo_add_u8_copy.elf"),
        "demo_add_f32_copy.elf": os.path.join(WS, "artifacts/xmnpu/tile/elfs/demo_add_f32_copy.elf"),
    }


def _plan_elf_names(plan):
    names = set()
    for line in plan.splitlines():
        if line.startswith("node "):
            parts = line.split()
            if len(parts) > 2:
                names.add(parts[2])
    return names


def _push_elfs(d, comp, plan):
    names = _plan_elf_names(plan)
    m = _default_elf_map(d)
    if comp.get("elem_elf"):
        m[comp["elem_elf"]] = os.path.join(d, comp["elem_elf"])
    if comp.get("phase_elf"):
        m[comp["phase_elf"]] = os.path.join(d, comp["phase_elf"])
    missing = [n for n in sorted(names) if n not in m or not os.path.exists(m[n])]
    if missing:
        raise SystemExit("missing local ELF(s) for plan: %r (map keys %r)"
                         % (missing, sorted(m)))
    _adb("shell", "mkdir -p " + DEV_DIR, check=False)
    if not os.path.exists(RUNNER):
        raise SystemExit("missing runner %s" % RUNNER)
    _adb("push", RUNNER, DEV_DIR + "/xmnpu_kgraph_run")
    _adb("shell", "chmod 755 " + DEV_DIR + "/xmnpu_kgraph_run", check=False)
    pushed = set()
    for n in sorted(names):
        if n in pushed:
            continue
        _adb("push", m[n], DEV_DIR + "/" + n)
        pushed.add(n)
    return sorted(names)


def verify_device(shape_name="64x40", seed=None, verbose=True, arena_kwargs=None):
    model, base_path, x_in, res = EC.load_case(shape_name, seed=seed)
    if shape_name == "64x40":
        ir, cur, shapes, pass_outs = build_full_ir(model, x_in, base_path)
    else:
        ir, cur, shapes, pass_outs = build_full_ir_chunked(model, x_in, base_path)
    comp = GC.compile_graph(ir)
    arena = GC.pack_arena(comp, pin_names=set(pass_outs.values()) |
                          set(ir.get("outputs", [])), **(arena_kwargs or {}))
    if verbose:
        print("[arena %s] arena=%.1fMB (%d subbufs) zero=%.1fMB (%d ro) "
              "kept=%.1fMB (%d bufs) total=%.1fMB edges+%d"
              % (shape_name, arena["arena_size"] / 1e6, arena["arena_subbufs"],
                 arena["zero_size"] / 1e6, arena["zero_subbufs"],
                 arena["kept_bytes"] / 1e6, arena["kept_bufs"],
                 arena["buf_bytes_after"] / 1e6, arena["reuse_edges"]))
    d = os.path.join(TMP, shape_name)
    os.makedirs(d, exist_ok=True)
    plan_path = os.path.join(d, "plan.xkg")
    with open(plan_path, "w") as f:
        f.write(comp["plan"])
    # generated ELFs
    with open(os.path.join(d, ELF_PHASE), "wb") as f:
        f.write(phase_elf_bytes(model, base_path))
    if comp.get("phase_elf"):
        PH.write_phase_elf(comp, d)
    if comp.get("elem_elf"):
        GC.write_elem_elf(comp, d)
    elf_names = _push_elfs(d, comp, comp["plan"])
    infiles = EC.emit_in_files(comp, d)
    rem = DEV_DIR + "/" + shape_name
    _adb("shell", "mkdir -p " + rem, check=False)
    _adb("push", plan_path, rem + "/plan.xkg")
    # Batch-push all hex input files in one tar (1860+ small files on 320x240;
    # per-file `adb push` would dominate the run time).
    import tarfile
    tar_local = os.path.join(d, "inputs.tar")
    with tarfile.open(tar_local, "w") as tf:
        for n, fp in infiles:
            tf.add(fp, arcname=n + ".bin")
    _adb("push", tar_local, rem + "/inputs.tar")
    _adb("shell", 'su -c "cd %s && tar -xf inputs.tar && rm inputs.tar"' % rem,
         check=False)
    in_list = os.path.join(d, "in_list.txt")
    with open(in_list, "w") as f:
        for n, fp in infiles:
            f.write("%s %s.bin\n" % (n, n))
    out_list = os.path.join(d, "out_list.txt")
    out_names = []
    with open(out_list, "w") as f:
        for i in PASSES:
            nm = pass_outs[i]
            fn = "out_p%02d.bin" % i
            f.write("%s %s\n" % (nm, fn))
            out_names.append((i, nm, os.path.join(d, fn)))
    _adb("push", in_list, rem + "/in_list.txt")
    _adb("push", out_list, rem + "/out_list.txt")
    timeout_s = 600 if shape_name in ("64x40", "320x240") else 1800
    extra = " --split-nodes 3000 --no-inspect" if shape_name not in ("64x40", "320x240") else ""
    sh = ('su -c "{ flock -x 0; cd %s && '
          'LD_LIBRARY_PATH=/data/local/tmp/fsr4_npu:/vendor/lib64:/system/lib64 '
          'timeout %d ../xmnpu_kgraph_run --plan plan.xkg --elf-dir .. '
          '--in-list in_list.txt --out-list out_list.txt%s; echo RUNNER_EXIT=\\$?; } 0< %s"'
          % (rem, timeout_s, extra, DEV_LOCK))
    t0 = time.time()
    r = _adb("shell", sh, check=False, timeout=timeout_s + 300)
    log = (r.stdout or "") + (r.stderr or "")
    with open(os.path.join(d, "device.log"), "w") as f:
        f.write(log)
    host_env = GC.interpret(ir, comp)
    rows = []
    for i, nm, dest in out_names:
        _adb("pull", rem + "/out_p%02d.bin" % i, dest, check=False)
        ref = res[i]
        row = {"pass": i, "out_name": nm}
        if not os.path.exists(dest):
            row.update({"error": "device output missing"})
            rows.append(row)
            if verbose:
                print("[device %s] p%02d MISSING (%s)" % (shape_name, i, log[-200:]))
            continue
        dev_raw = open(dest, "rb").read()[:ref.nbytes]
        got = np.frombuffer(dev_raw, dtype=ref.dtype).reshape(ref.shape)
        row.update(_cmp(got, ref))
        hv = host_env[nm]
        host_raw = hv[:ref.nbytes].tobytes() if isinstance(hv, np.ndarray) else bytes(hv)[:ref.nbytes]
        row["device_vs_host_elems"] = int((got != np.frombuffer(host_raw, dtype=ref.dtype).reshape(ref.shape)).sum())
        rows.append(row)
        if verbose:
            print("[device %s] p%02d mismatch=%d/%d dev_vs_host=%d maxabs=%.6g fnv=%s"
                  % (shape_name, i, row["element_mismatch"], row["total"],
                     row["device_vs_host_elems"], row["maxabs"], row["fnv64"]))
    rec = {
        "shape": shape_name, "seed": seed,
        "nodes": len(ir["nodes"]), "inputs": len(ir["inputs"]),
        "plan_bytes": len(comp["plan"]), "elfs": elf_names,
        "aliases": len(comp.get("aliases", {})),
        "bufs": len(comp["bufs"]),
        "buf_bytes": int(sum(b["size"] for b in comp["bufs"].values())),
        "arena": arena,
        "seconds": round(time.time() - t0, 1),
        "runner_rc": int(r.returncode) if r.returncode is not None else None,
        "passes": rows,
        "all_zero": all(r.get("element_mismatch") == 0 for r in rows),
        "log_tail": log[-1200:],
    }
    inst_ms = [float(x) for x in re.findall(
        r"midaGraphInstantiate -> 0 .*?\(([0-9.]+) ms\)", log)]
    launch_ms = [float(x) for x in re.findall(
        r"LaunchGraphAsync=0 StreamSync=0 DeviceSync=0 \(([0-9.]+) ms\)", log)]
    rec["device_segments"] = len(inst_ms)
    rec["device_instantiate_ms"] = round(sum(inst_ms), 1)
    rec["device_launch_ms"] = round(sum(launch_ms), 1)
    if verbose:
        print("[device %s] all_zero=%s nodes=%d plan=%dB time=%.1fs"
              % (shape_name, rec["all_zero"], len(ir["nodes"]), len(comp["plan"]), rec["seconds"]))
    return rec


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def _write_results(rec, result_path=RESULT_PATH):
    os.makedirs(os.path.dirname(result_path), exist_ok=True)
    all_res = {}
    if os.path.exists(result_path):
        try:
            all_res = json.load(open(result_path))
        except Exception:
            all_res = {}
    sn = rec["shape"]
    old = all_res.get(sn, {})
    if "device" not in rec and "device" in old:
        rec["device"] = old["device"]
    all_res[sn] = rec
    with open(result_path, "w") as f:
        json.dump(all_res, f, indent=1)
    return all_res


def _write_offline(rec, path=OFFLINE_STATS_PATH):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    all_res = {}
    if os.path.exists(path):
        try:
            all_res = json.load(open(path))
        except Exception:
            all_res = {}
    all_res[rec["shape"]] = rec
    with open(path, "w") as f:
        json.dump(all_res, f, indent=1)
    return all_res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--local-only", action="store_true")
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--compile-only", action="store_true",
                    help="build/compile/pack_arena/input stats only; no interpret/device "
                         "(required for 1920x1080 offline feasibility)")
    ap.add_argument("--shape", default="both",
                    choices=("64x40", "320x240", "480x360", "640x480",
                             "960x544", "1920x1080", "both", "all"))
    ap.add_argument("--diag", action="store_true")
    a = ap.parse_args(argv)
    os.makedirs(ART_DIR, exist_ok=True)
    if a.shape == "both":
        shapes = ["64x40", "320x240"]
    elif a.shape == "all":
        shapes = ["64x40", "320x240", "480x360", "640x480", "960x544"]
    else:
        shapes = [a.shape]
    if a.compile_only:
        for sn in shapes:
            print("== compile-only %s ==" % sn)
            rec = evaluate_compile_only(sn, verbose=True)
            _write_offline(rec)
        print("wrote", OFFLINE_STATS_PATH)
        return
    if "1920x1080" in shapes:
        raise SystemExit("1920x1080 is offline-only; use --shape 1920x1080 --compile-only")
    for sn in shapes:
        print("== local %s ==" % sn)
        rec = evaluate_local(sn, verbose=True)
        if a.verify:
            print("== device %s ==" % sn)
            rec["device"] = verify_device(sn, verbose=True)
        _write_results(rec)
    print("wrote", RESULT_PATH)


if __name__ == "__main__":
    main()
