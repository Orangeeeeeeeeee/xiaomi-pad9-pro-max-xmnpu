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
import hashlib
import json
import os
import re
import shutil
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
DEV_CACHE_DIR = DEV_DIR + "/io_cache"
DEV_LOCK = "/data/local/tmp/fsr4_npu/.devlock"
ART_DIR = os.path.join(WS, "artifacts", "xmnpu", "fsr402_full")
TMP = os.path.join(ART_DIR, "tmp")
RESULT_PATH = os.path.join(ART_DIR, "results.json")
OFFLINE_STATS_PATH = os.path.join(ART_DIR, "offline_stats.json")
ELF_PHASE = "exact_phase_f16s8.elf"
PASSES = list(range(14))

# P3 FSR4 1080p device-verify readiness (lead-approved window only).
P3_1080P_REPORT_PATH = os.path.join(WS, "models", "reports", "p3_fsr4_1080p_device.json")
P3_1080P_EVIDENCE_ROOT = os.path.join(WS, "models", "reports", "evidence")
MIN_MEM_AVAIL_KB_1080P = 3 * 1024 * 1024      # 3 GiB free RAM before the run
MIN_DATA_FREE_KB_1080P = 5 * 1024 * 1024      # 5 GiB free /data (tar+extract+plan+out+margin)
MIN_DATA_FREE_AFTER_EXTRACT_KB_1080P = 1024 * 1024  # 1 GiB margin after tar extraction
MIN_HOST_TMP_FREE_KB_1080P = 4 * 1024 * 1024  # 4 GiB host staging (hex files + tar)
DEV_TIMEOUT_1080P = 3600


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
    BE.validate_unique_ir_names(base, allow_multi_out=("copy2d", "gather"),
                                what="full IR %dx%d" % (int(x_in.shape[1]), int(x_in.shape[0])))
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
    BE.validate_unique_ir_names(base, allow_multi_out=("copy2d", "gather"),
                                what="full IR chunked %dx%d" % (int(x_in.shape[1]), int(x_in.shape[0])))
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


def evaluate_compile_only(shape_name, seed=0, verbose=True, split_nodes=3000,
                          include_segmentation=False, pack_in_buffers=False,
                          pack_pool_bytes=32 * 1024 * 1024, pack_align=4096):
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
    plan_arena = comp["plan"]
    pack_res = None
    if pack_in_buffers:
        import xmnpu_memplan as MP
        tp = time.time()
        pack_res = MP.pack_in_buffers(comp, pool_bytes=pack_pool_bytes,
                                      align=pack_align, apply=True)
        tp = round(time.time() - tp, 2)
        if verbose:
            print("[pack-in %s] packed=%d/%d pools=%d top_bufs=%d->%d "
                  "subbufs=%d->%d bytes=%d->%d slack=%.1fMB align_slack=%.1fKB (%.2fs)"
                  % (shape_name, pack_res.packed_bufs, pack_res.in_bufs,
                     pack_res.pool_count, pack_res.top_level_bufs_before,
                     pack_res.top_level_bufs_after, pack_res.subbufs_before,
                     pack_res.subbufs_after, pack_res.plan_bytes_before,
                     pack_res.plan_bytes_after, pack_res.slack_bytes / 1e6,
                     pack_res.alignment_slack_bytes / 1e3, tp))
    else:
        tp = 0.0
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
        "plan_bytes_arena": len(plan_arena),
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
        "seconds": round(time.time() - t0, 2),
    }
    if pack_res is not None:
        rec["plan_bytes_packed"] = len(plan)
        rec["pack_in"] = pack_res.to_dict()
        rec["pack_s"] = tp
    if include_segmentation:
        import xmnpu_compile as XC
        rec["segmentation_auto"] = _segmentation_brief(
            XC.compute_plan_segmentation(plan, split_nodes=None))
        rec["segmentation_manual"] = _segmentation_brief(
            XC.compute_plan_segmentation(plan, split_nodes=split_nodes))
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


_SEG_KEYS = (
    "schema", "plan_nodes", "plan_edges", "plan_bufs", "plan_buf_bytes",
    "plan_arg_bytes_est", "max_node_arg_bytes_est", "node_threshold",
    "arg_bytes_limit", "observed_single_instantiate_limits", "triggered",
    "reason", "disabled", "requested_split_nodes", "split_nodes", "clamped",
    "segment_count", "max_segment_nodes", "max_segment_arg_bytes_est",
    "runner_args", "runner_command", "issues", "notes", "ok",
)


def _segmentation_brief(seg):
    """Keep the scalar/flag fields of xmnpu_compile segmentation; drop the
    full per-segment list (62 segments on 1080p) except first/last."""
    out = {k: seg.get(k) for k in _SEG_KEYS if k in seg}
    segs = seg.get("segments") or []
    out["segments_count"] = len(segs)
    out["segments_head"] = segs[:2]
    out["segments_tail"] = segs[-2:] if len(segs) > 2 else []
    return out


def route_report_1080p(out_path, seed=0, verbose=True):
    """Offline route assessment for the P3 Gate-M3 FSR4 4.0.2 1080p device run.

    Host-only: builds/compiles the 1920x1080 full chain (no interpret, no adb),
    computes the automatic segmentation via xmnpu_compile.compute_plan_segmentation
    (no hand-tuned --split-nodes), and records the memory/timing/risk estimate
    plus the exact device command to run only in a lead-approved window.
    """
    rec = evaluate_compile_only("1920x1080", seed=seed, verbose=verbose,
                                include_segmentation=True)
    seg_auto = rec.get("segmentation_auto") or {}
    seg_manual = rec.get("segmentation_manual") or {}
    refs = {}
    summaries = {
        "device_960x544.json": (
            "shape", "seed", "nodes", "inputs", "plan_bytes", "plan_nodes",
            "bufs", "aliases", "buf_bytes", "arena", "seconds", "runner_rc",
            "device_segments", "device_instantiate_ms", "device_launch_ms",
            "all_zero", "passes"),
        "local_960x544.json": (
            "shape", "seed", "nodes", "inputs", "plan_bytes", "arena",
            "seconds", "all_zero", "passes"),
        "offline_stats.json": ("960x544", "1920x1080"),
    }
    for fn, keys in summaries.items():
        p = os.path.join(ART_DIR, fn)
        if not os.path.exists(p):
            continue
        try:
            raw = open(p, "rb").read()
            data = json.loads(raw.decode("utf-8"))
        except Exception as exc:  # pragma: no cover - defensive
            refs[fn] = {"path": p, "error": str(exc)}
            continue
        item = {"path": p, "sha256": hashlib.sha256(raw).hexdigest()}
        for k in keys:
            if k in data:
                if k == "offline_stats.json":
                    continue
                item[k] = data[k]
        if fn == "offline_stats.json":
            item["shapes"] = {k: data.get(k) for k in keys if k in data}
        refs[fn] = item
    arena = rec["arena"]
    device_command = (
        "tools/mlvenv/bin/python tools/xmnpu_fsr402_full.py "
        "--device-verify-1080p"
    )
    report = {
        "schema": "xmnpu.p3.fsr4_1080p_route.v1",
        "tool": "xmnpu_fsr402_full.py",
        "created_by": "kc-p3 (task-88)",
        "device_access": False,
        "shape": "1920x1080",
        "mode": "compile-only",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "record": rec,
        "reference_artifacts": refs,
        "route": {
            "gate_m3": "FSR4 4.0.2 1080p 真机运行、无手工 --split-nodes 规避",
            "status": "offline_ready_pending_lead_device_window",
            "auto_segmentation": {
                "ok": bool(seg_auto.get("ok")),
                "triggered": bool(seg_auto.get("triggered")),
                "reason": seg_auto.get("reason"),
                "split_nodes": seg_auto.get("split_nodes"),
                "segment_count": seg_auto.get("segment_count"),
                "max_segment_nodes": seg_auto.get("max_segment_nodes"),
                "max_segment_arg_bytes_est": seg_auto.get("max_segment_arg_bytes_est"),
                "arg_bytes_limit": seg_auto.get("arg_bytes_limit"),
                "runner_args": seg_auto.get("runner_args"),
                "issues": seg_auto.get("issues"),
                "notes": seg_auto.get("notes"),
                "manual_3000_runner_args": seg_manual.get("runner_args"),
                "manual_3000_segment_count": seg_manual.get("segment_count"),
            },
            "memory": {
                "logical_buf_bytes": rec["buf_bytes"],
                "arena_total_bytes": arena["buf_bytes_after"],
                "arena_bytes": arena["arena_size"],
                "zero_bytes": arena["zero_size"],
                "kept_bytes": arena["kept_bytes"],
                "reduction_factor": round(rec["buf_bytes"] / max(1, arena["buf_bytes_after"]), 2),
                "device_mem_available_gb_reference": 8.47,
                "source": "notes/xmnpu-fsr402-full-chain.md §10.2 (device measurement not re-taken)",
            },
            "device_transfer": {
                "hex_files": rec["hex_files"],
                "hex_file_bytes": rec["hex_file_bytes"],
                "hex_raw_bytes": rec["hex_raw_bytes"],
                "plan_bytes_arena": rec["plan_bytes_arena"],
                "output_bytes": rec["output_bytes"],
                "data_partition_gb_reference": 178,
            },
            "timing_estimate": {
                "host_compile_seconds": rec["seconds"],
                "device_960x544_measured_seconds": (refs.get("device_960x544.json") or {}).get("seconds"),
                "device_960x544_runner_rc": (refs.get("device_960x544.json") or {}).get("runner_rc"),
                "estimated_device_wall_seconds": "480-600",
                "estimated_runner_input_load_seconds": "320-380",
                "runner_timeout_seconds_recommended": 3600,
                "baseline_device_runner_timeout_seconds": 1800,
                "source": "notes/xmnpu-fsr402-full-chain.md §10.2 extrapolation from 960x544 (12,871 files, 88.3s)",
            },
            "device_command": {
                "lead_approved_host_command": device_command,
                "staging_dry_run_command": (
                    "tools/mlvenv/bin/python tools/xmnpu_fsr402_full.py "
                    "--device-verify-1080p --stage-only"),
                "runner_extra_args": seg_auto.get("runner_args"),
                "runner_command_template": seg_auto.get("runner_command"),
                "safety": "flock .devlock + timeout 3600 + device-only output compare vs fsr4_ref golden; no host GC.interpret on 1080p",
                "prereq": "lead device window approval; verify output against ref_1920x1080_seed0.npz on host; never run without .devlock",
                "staging_dry_run_verified": {
                    "device_access": False,
                    "verified_locally": True,
                    "elfs": [
                        "convSplitHW.elf", "demo_add_f16_add.elf",
                        "demo_add_f16_copy.elf", "demo_add_f32_add.elf",
                        "demo_add_u8_copy.elf", "dense_cvt.elf",
                        "elem_072e8e87.elf", "elf30_gatherFloat.elf",
                        "exact_ct2d.elf", "exact_phase_f16s8.elf",
                        "exactconv.elf", "phase_d22b7d9b.elf", "quant.elf",
                    ],
                    "in_list_entries": 63102,
                    "out_list_entries": 14,
                    "out_bytes": 101606400,
                    "hex_file_bytes": 1722644944,
                    "push_scheme": [
                        "host staging -> artifacts/xmnpu/fsr402_full/tmp/1920x1080 (plan.xkg 116,545,542B; 13 ELF; 63,102 .bin in-files 1,722,644,944B; in_list.txt; out_list.txt)",
                        "adb push runner + plan + 13 ELF to /data/local/tmp/fsr4_npu/xmnpu/fsr402_full/1920x1080",
                        "tar cf inputs.tar 63,102 *.bin (~1.72GB) on host; single adb push tar; su -c 'cd rem && tar -xf inputs.tar && rm inputs.tar' (one archive instead of 63k adb pushes)",
                        "adb push in_list.txt/out_list.txt (63,102 / 14 lines)",
                        "su -c 'flock -x 0; cd rem && timeout 3600 ../xmnpu_kgraph_run --plan plan.xkg --elf-dir .. --in-list in_list.txt --out-list out_list.txt --split-nodes 3000 --no-inspect; echo RUNNER_EXIT=$?' 0< .devlock",
                        "adb pull 14 out_pNN.bin (~101.6MB) and compare elementwise to ref_1920x1080_seed0.npz fsr4_ref golden arrays (host interpret skipped)",
                    ],
                },
            },
            "host_local_full_interpret": {
                "run": False,
                "reason": "37.97GB logical buffers / 128,698 IR nodes; Python GC.interpret would need ~38GB host RAM and long runtime",
                "alternative": "device outputs compared elementwise against fsr4_ref res[i] (exact golden arrays) instead of host interpret",
            },
            "exact_e2e_scope": {
                "tool": "tools/xmnpu_fsr402_exact_e2e.py",
                "shapes": ["64x40", "320x240"],
                "applies_to_1080p": False,
                "reason": "phase kernel W*C<=2048 (8KB TMA window) and p3/p6 use host pre-packed phase planes; only per-pass p0/p3/p6 exact chain, not full 4.0.2 chain",
            },
            "risks": [
                "runner input loading of 63,102 in-files (~1.72GB) dominates wall time; 960x544 measured 88.3s for 12,871 files",
                "plan 116.5MB push + 185,541 plan nodes in 62 segments; instantiate/launch per segment overhead",
                "verify_device currently runs host GC.interpret for comparison; 1080p needs host_compare disabled and golden res[i] comparison",
                "timeout_s=1800 in verify_device for large shapes is tight; --auto-split route uses 3600",
                "device memory: arena 2.056GB << MemAvailable 8.47GB (reference); no memory pressure expected",
            ],
            "constraints": [
                "no device access during offline evaluation (this report)",
                "device run requires lead approval, .devlock flock, timeout wrapper, single-run minimal config",
                "no system partition writes; only /data/local/tmp/fsr4_npu and /tmp",
            ],
        },
    }
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    tmp = out_path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(report, f, indent=1)
    os.replace(tmp, out_path)
    return report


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


# ---------------------------------------------------------------------------
# device preflight / post-check / report (1080p, lead-approved window)
# ---------------------------------------------------------------------------
class DevicePreflightError(RuntimeError):
    def __init__(self, preflight):
        super().__init__("device preflight failed: " +
                         "; ".join(preflight.get("issues", [])))
        self.preflight = preflight


def _utc_now():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _shell_capture(cmd, timeout=30):
    r = _adb("shell", cmd, check=False, timeout=timeout)
    return ((r.stdout or "").strip(), (r.stderr or "").strip(),
            int(r.returncode or 0))


def device_health_1080p():
    """adb/root/boot_id/uptime/MemAvailable snapshot (no mutation)."""
    h = {"adb_state": None, "root_ok": False, "root_id": "",
         "boot_id": None, "uptime_s": None, "mem_available_kb": None,
         "checked_at": _utc_now(), "issues": []}
    try:
        r = _adb("get-state", check=False, timeout=30)
    except Exception as e:
        h["issues"].append("adb get-state failed: %s: %s" % (type(e).__name__, e))
        return h
    h["adb_state"] = (r.stdout or "").strip()
    if h["adb_state"] != "device":
        h["issues"].append("adb state is %r (need 'device')" % h["adb_state"])
        return h
    try:
        out, err, rc = _shell_capture("su -c id")
        h["root_id"] = out[:200]
        h["root_ok"] = rc == 0 and "uid=0" in out
        if not h["root_ok"]:
            h["issues"].append("root lost: su -c id -> rc=%d out=%r err=%r"
                               % (rc, out[:80], err[:80]))
        out, err, rc = _shell_capture('su -c "cat /proc/sys/kernel/random/boot_id"')
        h["boot_id"] = (out.splitlines()[-1].strip() if out else None)
        if not h["boot_id"]:
            h["issues"].append("cannot read boot_id (rc=%d err=%r)"
                               % (rc, err[:80]))
        out, err, rc = _shell_capture('su -c "cat /proc/uptime"')
        try:
            h["uptime_s"] = float(out.split()[0])
        except Exception:
            h["issues"].append("cannot parse /proc/uptime (%r)" % out[:80])
        out, err, rc = _shell_capture('su -c "cat /proc/meminfo"')
        m = re.search(r"MemAvailable:\s+(\d+)\s+kB", out)
        if m:
            h["mem_available_kb"] = int(m.group(1))
        else:
            h["issues"].append("cannot parse MemAvailable from /proc/meminfo")
    except Exception as e:
        h["issues"].append("health shell failed: %s: %s" % (type(e).__name__, e))
    return h


def device_preflight_1080p():
    """Read-only device/host checks before the 1080p run; never retries."""
    pf = {"ok": False, "checked_at": _utc_now(), "issues": [],
          "thresholds": {"mem_available_kb": MIN_MEM_AVAIL_KB_1080P,
                         "data_free_kb": MIN_DATA_FREE_KB_1080P,
                         "host_tmp_free_kb": MIN_HOST_TMP_FREE_KB_1080P},
          "checks": {}}
    h = device_health_1080p()
    chk = pf["checks"]
    chk.update(h)
    pf["issues"].extend(h["issues"])
    if h["adb_state"] != "device":
        return pf
    out, err, rc = _shell_capture(
        'su -c "df -k /data/local/tmp/fsr4_npu 2>/dev/null || df -k /data"')
    df_kb = None
    avail_idx = None
    for line in out.splitlines():
        toks = line.split()
        if not toks:
            continue
        if "Available" in toks:
            avail_idx = toks.index("Available")
            continue
        if avail_idx is not None and len(toks) > avail_idx:
            v = toks[avail_idx].replace(",", "")
            if v.isdigit():
                df_kb = int(v)
    chk["data_free_kb"] = df_kb
    if df_kb is None:
        pf["issues"].append("cannot parse /data free space from df -k (rc=%d out=%r)"
                            % (rc, out[:120]))
    elif df_kb < MIN_DATA_FREE_KB_1080P:
        pf["issues"].append("low /data free space: %d kB < %d kB"
                            % (df_kb, MIN_DATA_FREE_KB_1080P))
    out, err, rc = _shell_capture(
        'su -c "test -f /data/local/tmp/fsr4_npu/.devlock && echo LOCK_OK || echo LOCK_MISSING"')
    chk["devlock_exists"] = "LOCK_OK" in out
    if not chk["devlock_exists"]:
        pf["issues"].append(".devlock missing at /data/local/tmp/fsr4_npu/.devlock")
    out, err, rc = _shell_capture(
        'su -c "test -d /data/local/tmp/fsr4_npu && echo DIR_OK || echo DIR_MISSING"')
    chk["remote_dir_ok"] = "DIR_OK" in out
    if not chk["remote_dir_ok"]:
        pf["issues"].append("remote dir /data/local/tmp/fsr4_npu missing")
    out, err, rc = _shell_capture('su -c "pidof xmnpu_kgraph_run"')
    pids = [p for p in out.replace("\n", " ").split() if p.isdigit()]
    chk["other_runner_pids"] = pids
    if pids:
        pf["issues"].append("another xmnpu_kgraph_run is running: pids=%r" % pids)
    chk["host_runner"] = RUNNER
    chk["host_runner_ok"] = os.path.exists(RUNNER) and os.access(RUNNER, os.X_OK)
    if not chk["host_runner_ok"]:
        pf["issues"].append("host runner missing/not executable: %s" % RUNNER)
    try:
        host_free_kb = int(shutil.disk_usage(os.path.dirname(TMP)).free // 1024)
    except Exception as e:
        host_free_kb = None
        pf["issues"].append("cannot stat host staging disk: %s" % e)
    chk["host_tmp_free_kb"] = host_free_kb
    if host_free_kb is not None and host_free_kb < MIN_HOST_TMP_FREE_KB_1080P:
        pf["issues"].append("low host staging free space: %d kB < %d kB"
                            % (host_free_kb, MIN_HOST_TMP_FREE_KB_1080P))
    mem = chk.get("mem_available_kb")
    if mem is not None and mem < MIN_MEM_AVAIL_KB_1080P:
        pf["issues"].append("low MemAvailable: %d kB < %d kB"
                            % (mem, MIN_MEM_AVAIL_KB_1080P))
    pf["ok"] = not pf["issues"]
    return pf


def device_postcheck_1080p(preflight):
    """Post-run health check: root still uid=0, boot_id unchanged, MemAvailable."""
    post = {"checked_at": _utc_now(), "issues": [], "ok": False}
    try:
        h = device_health_1080p()
    except Exception as e:
        post["issues"].append("post health check failed: %s: %s"
                              % (type(e).__name__, e))
        return post
    post["health"] = h
    post["issues"].extend(h["issues"])
    pf_boot = (preflight or {}).get("checks", {}).get("boot_id")
    post["boot_id_unchanged"] = bool(
        not pf_boot or h.get("boot_id") == pf_boot)
    if not post["boot_id_unchanged"]:
        post["issues"].append("boot_id changed: %s -> %s (device rebooted?)"
                              % (pf_boot, h.get("boot_id")))
    post["ok"] = not post["issues"]
    return post


OUTPUT_TAIL_SLACK = 4096


def compare_strict_output(dev_raw, ref, declared_bytes, slack=OUTPUT_TAIL_SLACK):
    """Strict device-output check: exact size, exact +slack tail, bitwise prefix.

    Accepts only len(dev_raw)==declared_bytes and declared_bytes == ref.nbytes
    or ref.nbytes+slack (the runner writes the declared buffer size, which
    carries a fixed +4096 tail pad on this chain). The optional tail must be
    zero-filled; the reference prefix is returned decoded for bitwise compare.
    Returns (info_fields, got_or_None).
    """
    info = {"got_bytes": len(dev_raw), "declared_bytes": int(declared_bytes),
            "ref_bytes": int(ref.nbytes)}
    if len(dev_raw) != int(declared_bytes):
        info["size_ok"] = False
        info["error"] = ("device output size mismatch: got %d declared %d"
                         % (len(dev_raw), int(declared_bytes)))
        return info, None
    slack_n = int(declared_bytes) - int(ref.nbytes)
    if slack_n not in (0, int(slack)):
        info["size_ok"] = False
        info["error"] = ("device output declared size mismatch: declared %d "
                         "ref %d (slack %d not in (0,%d))"
                         % (int(declared_bytes), int(ref.nbytes), slack_n, int(slack)))
        return info, None
    tail = dev_raw[ref.nbytes:]
    info["tail_bytes"] = len(tail)
    info["tail_zero"] = all(b == 0 for b in tail)
    if tail and not info["tail_zero"]:
        info["size_ok"] = False
        info["error"] = ("device output tail (%d bytes) is not zero-filled"
                         % len(tail))
        return info, None
    info["size_ok"] = True
    got = np.frombuffer(dev_raw[:ref.nbytes], dtype=ref.dtype).reshape(ref.shape)
    return info, got


def evaluate_1080p_run(rec, log, rows, seg_info, runner_timeout, runner_rc):
    """Fail-stop checks for a 1080p device run (pure; unit-testable).

    Returns the list of abort issues; nothing is retried or auto-recovered.
    """
    m_exit = re.search(r"RUNNER_EXIT=(\d+)", log)
    runner_exit = int(m_exit.group(1)) if m_exit else None
    expected_segs = (seg_info or {}).get("segment_count")
    rec["runner_exit"] = runner_exit
    rec["auto_segmentation_expected_segments"] = expected_segs
    issues = []
    if runner_timeout:
        issues.append("host timeout waiting for device runner shell")
    if runner_rc is not None and int(runner_rc or 0) != 0:
        issues.append("adb shell rc=%r" % runner_rc)
    if runner_exit != 0:
        issues.append("runner exit code=%r (RUNNER_EXIT missing or nonzero)"
                      % runner_exit)
    inst_n = int(rec.get("device_segments") or 0)
    launch_n = int(rec.get("launch_count") or 0)
    if expected_segs is not None and inst_n != int(expected_segs):
        issues.append("segment count mismatch: instantiate=%d expected=%d"
                      % (inst_n, int(expected_segs)))
    if expected_segs is not None and launch_n != int(expected_segs):
        issues.append("launch count mismatch: launch=%d expected=%d"
                      % (launch_n, int(expected_segs)))
    bad = [row.get("pass") for row in rows
           if row.get("error") or row.get("element_mismatch") != 0
           or row.get("bytes_mismatch") != 0 or row.get("size_ok") is False]
    if bad:
        issues.append("output mismatch/missing for passes %r" % bad)
    return issues


def _unique_path(path):
    """Never overwrite an existing report/evidence path."""
    if not os.path.exists(path):
        return path
    base, ext = os.path.splitext(path)
    for i in range(2, 10000):
        cand = "%s_%d%s" % (base, i, ext)
        if not os.path.exists(cand):
            return cand
    raise RuntimeError("cannot find free path near %s" % path)


def _file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _render_1080p_device_md(rec):
    L = []
    L.append("# FSR4 4.0.2 1080p 真机验证报告")
    L.append("")
    L.append("- status: **%s** (ok=%s)" % (rec.get("status"), rec.get("ok")))
    L.append("- run_ts: %s; started: %s; finished: %s"
             % (rec.get("run_ts"), rec.get("started_at"), rec.get("finished_at")))
    if rec.get("abort_reason"):
        L.append("- abort_reason: `%s`" % rec.get("abort_reason"))
    pf = rec.get("preflight") or {}
    if pf:
        c = pf.get("checks", {})
        L.append("")
        L.append("## Device preflight")
        L.append("- ok: %s; issues: %r" % (pf.get("ok"), pf.get("issues")))
        L.append("- adb_state=%s root_ok=%s boot_id=%s uptime_s=%s"
                 % (c.get("adb_state"), c.get("root_ok"), c.get("boot_id"),
                    c.get("uptime_s")))
        L.append("- MemAvailable=%s kB (min %s); /data free=%s kB (min %s)"
                 % (c.get("mem_available_kb"),
                    (pf.get("thresholds") or {}).get("mem_available_kb"),
                    c.get("data_free_kb"),
                    (pf.get("thresholds") or {}).get("data_free_kb")))
        L.append("- devlock=%s remote_dir=%s other_runner_pids=%r host_runner_ok=%s"
                 % (c.get("devlock_exists"), c.get("remote_dir_ok"),
                    c.get("other_runner_pids"), c.get("host_runner_ok")))
        L.append("- host staging free=%s kB (min %s)"
                 % (c.get("host_tmp_free_kb"),
                    (pf.get("thresholds") or {}).get("host_tmp_free_kb")))
    if rec.get("plan_bytes") is not None:
        L.append("")
        L.append("## Plan / runner")
        L.append("- nodes=%s inputs=%s plan_bytes=%s plan_sha256=%s"
                 % (rec.get("nodes"), rec.get("inputs"), rec.get("plan_bytes"),
                    rec.get("plan_sha256")))
        seg = rec.get("auto_segmentation") or {}
        L.append("- auto segmentation: %r" % seg)
        L.append("- timeout_s=%s host_compare=%s runner_extra_args=%r"
                 % (rec.get("timeout_s"), rec.get("host_compare"),
                    rec.get("runner_extra_args")))
        L.append("- runner_rc=%s runner_exit=%s runner_timeout=%s seconds=%s"
                 % (rec.get("runner_rc"), rec.get("runner_exit"),
                    rec.get("runner_timeout"), rec.get("seconds")))
        L.append("- segments: instantiate=%s launch=%s expected=%s; "
                 "instantiate_ms=%s launch_ms=%s"
                 % (rec.get("device_segments"), rec.get("launch_count"),
                    rec.get("auto_segmentation_expected_segments"),
                    rec.get("device_instantiate_ms"),
                    rec.get("device_launch_ms")))
    rows = rec.get("passes") or []
    if rows:
        L.append("")
        L.append("## Output compare (device vs fsr4_ref golden, bitwise)")
        L.append("| pass | out | element_mismatch | total | bytes_mismatch | maxabs | fnv64 |")
        L.append("|---|---|---|---|---|---|---|")
        for r in rows:
            if r.get("error"):
                L.append("| %s | %s | ERROR: %s | | | | |"
                         % (r.get("pass"), r.get("out_name"), r.get("error")))
            else:
                L.append("| %s | %s | %s | %s | %s | %s | %s |"
                         % (r.get("pass"), r.get("out_name"), r.get("element_mismatch"),
                            r.get("total"), r.get("bytes_mismatch"), r.get("maxabs"),
                            r.get("fnv64")))
    post = rec.get("post_check")
    if post:
        h = post.get("health", {})
        L.append("")
        L.append("## Post-run health")
        L.append("- ok=%s boot_id_unchanged=%s issues=%r"
                 % (post.get("ok"), post.get("boot_id_unchanged"),
                    post.get("issues")))
        L.append("- root_ok=%s boot_id=%s uptime_s=%s MemAvailable_kb=%s"
                 % (h.get("root_ok"), h.get("boot_id"), h.get("uptime_s"),
                    h.get("mem_available_kb")))
    if rec.get("evidence_dir"):
        L.append("")
        L.append("## Evidence")
        L.append("- dir: `%s`" % rec.get("evidence_dir"))
        for p in rec.get("evidence_files") or []:
            L.append("  - `%s`" % p)
    return "\n".join(L) + "\n"


def write_1080p_device_report(rec, report_path=None, evidence_root=None,
                              verbose=True):
    """Write a standalone 1080p report + evidence copy (never overwrites)."""
    run_ts = rec.get("run_ts") or time.strftime("%Y%m%d_%H%M%S")
    rec["run_ts"] = run_ts
    rp = _unique_path(report_path or P3_1080P_REPORT_PATH)
    md_path = _unique_path(os.path.splitext(rp)[0] + ".md")
    ev_root = evidence_root or P3_1080P_EVIDENCE_ROOT
    ev_dir = _unique_path(os.path.join(ev_root, "p3_fsr4_1080p_" + run_ts))
    os.makedirs(ev_dir, exist_ok=True)
    os.makedirs(os.path.dirname(rp), exist_ok=True)
    d = os.path.join(TMP, "1920x1080")
    ev_files = []
    for fn in ("device.log", "out_list.txt", "in_list.txt"):
        src = os.path.join(d, fn)
        if os.path.exists(src):
            dst = os.path.join(ev_dir, fn)
            shutil.copyfile(src, dst)
            ev_files.append(dst)
    plan_p = os.path.join(d, "plan.xkg")
    lines = []
    if os.path.exists(plan_p):
        rec.setdefault("plan_sha256", _file_sha256(plan_p))
        lines.append("%s  plan.xkg" % rec["plan_sha256"])
    elf_names = list(rec.get("elfs") or [])
    if not elf_names and os.path.exists(plan_p):
        with open(plan_p) as f:
            elf_names = sorted(_plan_elf_names(f.read()))
    m = _default_elf_map(d)
    elf_sha = {}
    for n in elf_names:
        fp = m.get(n) or os.path.join(d, n)
        if os.path.exists(fp):
            elf_sha[n] = _file_sha256(fp)
            lines.append("%s  %s" % (elf_sha[n], n))
    rec["elf_sha256"] = elf_sha
    out_sha = {}
    for row in rec.get("passes") or []:
        if not isinstance(row.get("pass"), int):
            continue
        fn = "out_p%02d.bin" % row["pass"]
        fp = os.path.join(d, fn)
        if os.path.exists(fp):
            out_sha[fn] = _file_sha256(fp)
            lines.append("%s  %s" % (out_sha[fn], fn))
    rec["output_sha256"] = out_sha
    sha_path = os.path.join(ev_dir, "sha256sums.txt")
    with open(sha_path, "w") as f:
        f.write("\n".join(lines) + ("\n" if lines else ""))
    ev_files.append(sha_path)
    rec["evidence_dir"] = ev_dir
    rec["evidence_files"] = ev_files
    rec["report_path"] = rp
    rec["report_md_path"] = md_path
    tmp = rp + ".tmp"
    with open(tmp, "w") as f:
        json.dump(rec, f, indent=1, ensure_ascii=False)
    os.replace(tmp, rp)
    with open(md_path, "w") as f:
        f.write(_render_1080p_device_md(rec))
    for p in (rp, md_path):
        dst = os.path.join(ev_dir, os.path.basename(p))
        shutil.copyfile(p, dst)
        ev_files.append(dst)
    # Refresh the JSON inside the evidence dir (it now lists report copies).
    with open(rp, "w") as f:
        json.dump(rec, f, indent=1, ensure_ascii=False)
    shutil.copyfile(rp, os.path.join(ev_dir, os.path.basename(rp)))
    if verbose:
        print("[report 1080p] %s (evidence %s)" % (rp, ev_dir))
    return rec


def run_device_verify_1080p(report_path=None, evidence_root=None, verbose=True,
                            pack_in_buffers=False,
                            pack_pool_bytes=32 * 1024 * 1024,
                            pack_align=4096, pool_in_files=False,
                            io_cache=False, pull_tar=False):
    """1080p device verify in a lead-approved window; fail-stop, no retries."""
    rec = {"schema": "xmnpu.p3.fsr4_1080p_device.v1", "shape": "1920x1080",
           "seed": None, "mode": "device_only", "precision": "f16",
           "run_ts": time.strftime("%Y%m%d_%H%M%S"),
           "started_at": _utc_now(), "device_access": True, "ok": False,
           "status": "aborted", "abort_reason": None}
    try:
        pf = device_preflight_1080p()
        rec["preflight"] = pf
        if not pf.get("ok"):
            rec["status"] = "aborted_preflight"
            rec["abort_reason"] = ("device preflight failed: " +
                                   "; ".join(pf.get("issues", [])))
        else:
            dev = verify_device("1920x1080", verbose=verbose, preflight=pf,
                                pack_in_buffers=pack_in_buffers,
                                pack_pool_bytes=pack_pool_bytes,
                                pack_align=pack_align,
                                pool_in_files=pool_in_files,
                                io_cache=io_cache, pull_tar=pull_tar)
            rec.update(dev)
            rec["ok"] = bool(dev.get("ok", False))
            rec["status"] = "pass" if rec["ok"] else "fail"
            rec["abort_reason"] = dev.get("abort_reason")
    except BaseException as e:
        if isinstance(e, KeyboardInterrupt):
            raise
        rec["ok"] = False
        rec["status"] = "aborted"
        rec["error"] = "%s: %s" % (type(e).__name__, e)
        rec["abort_reason"] = rec.get("abort_reason") or ("exception: " + rec["error"])
        if isinstance(e, DevicePreflightError) and "preflight" not in rec:
            rec["preflight"] = e.preflight
    rec["finished_at"] = _utc_now()
    try:
        write_1080p_device_report(rec, report_path=report_path,
                                  evidence_root=evidence_root, verbose=verbose)
    except Exception as e:
        print("WARN: failed to write 1080p report: %s: %s"
              % (type(e).__name__, e))
        rec["report_error"] = "%s: %s" % (type(e).__name__, e)
    return rec


def verify_options(shape_name, auto_split=None, timeout_s=None, host_compare=None):
    """Resolve the safe device-run flags for a shape.

    Historical shapes keep (auto_split=False, timeout 600/1800,
    host_compare=True).  1920x1080 defaults to (auto_split=True, timeout 3600,
    host_compare=False): auto segmentation via xmnpu_compile (no hand-tuned
    --split-nodes) and device-vs-golden compare only (no 38GB host interpret).
    """
    if shape_name == "1920x1080":
        return {
            "auto_split": True if auto_split is None else bool(auto_split),
            "timeout_s": 3600 if timeout_s is None else int(timeout_s),
            "host_compare": False if host_compare is None else bool(host_compare),
        }
    return {
        "auto_split": False if auto_split is None else bool(auto_split),
        "timeout_s": (600 if shape_name in ("64x40", "320x240") else 1800)
        if timeout_s is None else int(timeout_s),
        "host_compare": True if host_compare is None else bool(host_compare),
    }


def _sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _buf_hex_payload(comp, name):
    b = comp["bufs"][name]
    init = b.get("init", "zero")
    sz = int(b["size"])
    if isinstance(init, str) and init.startswith("hex:"):
        raw = bytes.fromhex(init[4:])
    else:
        raw = b""
    if len(raw) > sz:
        raise SystemExit("hex buffer %s raw %d > size %d" % (name, len(raw), sz))
    return raw + b"\x00" * (sz - len(raw))


def emit_pool_in_files(comp, pack_res, d):
    """Write one ``<pool>.bin`` per pack_in pool (opt-in --pool-in-files).

    Each pool file is the exact concatenation of its member payloads at the
    plan offsets (zero elsewhere); the runner then loads a pool with one
    ``in_list`` entry and the ``subbuf`` aliases read the member bytes.  The
    result is byte-equivalent to staging each member as its own file (checked
    here).  Returns ``[(pool_name, local_path), ...]``.
    """
    pools = getattr(pack_res, "pools", None) or []
    out = []
    covered = set()
    for pm in pools:
        members = pm.get("members")
        if members is None:
            raise SystemExit("pool-in-files: pack_in_buffers result lacks members "
                             "(include_members=True required)")
        pname = pm["name"]
        psize = int(pm["size"])
        buf = bytearray(psize)
        for m in members:
            nm = m["name"]
            sz = int(m["size"])
            off = int(m["off"])
            if off < 0 or off + sz > psize:
                raise SystemExit("pool %s member %s out of range" % (pname, nm))
            if nm not in comp["bufs"]:
                raise SystemExit("pool %s member %s missing from comp['bufs']"
                                 % (pname, nm))
            payload = _buf_hex_payload(comp, nm)
            if len(payload) != sz:
                raise SystemExit("pool %s member %s size mismatch %d != %d"
                                 % (pname, nm, len(payload), sz))
            if any(buf[off:off + sz]):
                raise SystemExit("pool %s member %s overlaps another member"
                                 % (pname, nm))
            buf[off:off + sz] = payload
            covered.add(nm)
        p = os.path.join(d, pname + ".bin")
        with open(p, "wb") as f:
            f.write(buf)
        out.append((pname, p))
    in_names = []
    for ln in comp["plan"].splitlines():
        toks = ln.split()
        if len(toks) >= 4 and toks[0] == "buf" and toks[3] == "in":
            in_names.append(toks[1])
    missing = [n for n in in_names if n not in covered]
    if missing:
        raise SystemExit("pool-in-files: %d top-level in buffers not covered by "
                         "pools: %r" % (len(missing), missing[:10]))
    return out


def _pack_in_report_dict(pack_res):
    d = pack_res.to_dict()
    d["pools"] = [{k: v for k, v in p.items() if k != "members"}
                  for p in d.get("pools", [])]
    return d


def _cache_plan(infiles):
    """Host-side content dedup plan for --io-cache (no device access)."""
    by_sha = {}
    total_bytes = 0
    for name, fp in infiles:
        sz = os.path.getsize(fp)
        total_bytes += sz
        sha = _sha256_file(fp)
        if sha in by_sha:
            if by_sha[sha]["size"] != sz:
                raise SystemExit("sha %s size mismatch" % sha)
            by_sha[sha]["names"].append(name)
        else:
            by_sha[sha] = {"path": fp, "size": sz, "names": [name]}
    unique_bytes = sum(v["size"] for v in by_sha.values())
    return {
        "files": len(infiles), "total_bytes": int(total_bytes),
        "unique_files": len(by_sha), "unique_bytes": int(unique_bytes),
        "duplicate_bytes": int(total_bytes - unique_bytes),
        "by_sha": by_sha,
    }


def _device_cache_sizes(cache_dir=DEV_CACHE_DIR):
    # Single-quote the su script: with double quotes the outer device shell
    # expands $f / $(...) before su runs it, so the listing came back empty.
    sh = ("su -c 'mkdir -p %s; cd %s && for f in *.bin; do "
          "[ -f \"$f\" ] && printf \"%%s %%s\\n\" \"$f\" \"$(wc -c < \"$f\")\" ; done'"
          % (cache_dir, cache_dir))
    out, err, rc = _shell_capture(sh, timeout=120)
    sizes = {}
    for line in out.splitlines():
        toks = line.strip().split()
        if len(toks) == 2 and toks[0].endswith(".bin") and toks[1].isdigit():
            sizes[toks[0][:-4]] = int(toks[1])
    return sizes, out, err, rc


def _prepare_device_cache(infiles, verbose=True):
    """Upload only content-missing files into a device sha256 cache dir.

    Returns ``(info, in_list_entries)`` where entries are
    ``(buf_name, absolute_device_path)``.  Raises on any failure; the caller
    falls back to legacy per-file staging into the run directory.
    """
    import tarfile
    plan = _cache_plan(infiles)
    by_sha = plan["by_sha"]
    _adb("shell", "su -c \"mkdir -p %s\"" % DEV_CACHE_DIR, check=False)
    dev_sizes, out, err, rc = _device_cache_sizes()
    missing = [sha for sha, v in by_sha.items()
               if dev_sizes.get(sha) != int(v["size"])]
    missing_bytes = sum(int(by_sha[sha]["size"]) for sha in missing)
    upload_tar_bytes = 0
    if missing:
        ts = "%d_%d" % (os.getpid(), int(time.time()))
        tar_local = os.path.join(TMP, "cache_upload_%s.tar" % ts)
        os.makedirs(TMP, exist_ok=True)
        with tarfile.open(tar_local, "w") as tf:
            for sha in missing:
                tf.add(by_sha[sha]["path"], arcname=sha + ".bin")
        upload_tar_bytes = os.path.getsize(tar_local)
        remote_tar = DEV_CACHE_DIR + "/upload_%s.tar" % ts
        _adb("push", tar_local, remote_tar, timeout=1800)
        # Single-quoted su script keeps rc/$? expansion inside su's shell.
        ext = _adb("shell",
                   "su -c 'cd %s && tar -xf upload_%s.tar; rc=$?; "
                   "rm -f upload_%s.tar; echo CACHE_TAR_RC=$rc'" %
                   (DEV_CACHE_DIR, ts, ts), check=False, timeout=1200)
        ext_out = ((ext.stdout or "") + (ext.stderr or "")).strip()
        if "CACHE_TAR_RC=0" not in ext_out:
            _adb("shell", 'su -c "rm -f %s"' % remote_tar, check=False)
            raise RuntimeError("cache tar extract failed: %r" % ext_out[-300:])
        dev_sizes, out, err, rc = _device_cache_sizes()
        bad = [sha for sha, v in by_sha.items()
               if dev_sizes.get(sha) != int(v["size"])]
        if bad:
            raise RuntimeError("cache verification failed for %d file(s): %r"
                               % (len(bad), bad[:5]))
        try:
            os.remove(tar_local)
        except OSError:
            pass
    info = {
        "dir": DEV_CACHE_DIR, "files": plan["files"],
        "total_bytes": plan["total_bytes"],
        "unique_files": plan["unique_files"],
        "unique_bytes": plan["unique_bytes"],
        "duplicate_bytes": plan["duplicate_bytes"],
        "reused_files": len(by_sha) - len(missing),
        "reused_bytes": int(plan["unique_bytes"] - missing_bytes),
        "uploaded_files": len(missing),
        "uploaded_bytes": int(missing_bytes),
        "upload_tar_bytes": int(upload_tar_bytes),
        "verified": True,
    }
    entries = []
    for name, fp in infiles:
        sha = _sha256_file(fp)
        entries.append((name, DEV_CACHE_DIR + "/" + sha + ".bin"))
    if verbose:
        print("[io-cache] unique=%d/%d files bytes=%d/%d uploaded=%d (%d bytes) "
              "reused=%d"
              % (info["unique_files"], info["files"], info["unique_bytes"],
                 info["total_bytes"], info["uploaded_files"],
                 info["uploaded_bytes"], info["reused_files"]))
    return info, entries


def _extract_output_tar(local_tar, out_names):
    """Extract ``out_pNN.bin`` members from a pulled tar (--pull-tar)."""
    import tarfile
    if not os.path.exists(local_tar) or os.path.getsize(local_tar) <= 0:
        return False, "outputs.tar pull failed or empty"
    try:
        with tarfile.open(local_tar, "r") as tf:
            members = set(tf.getnames())
            for i, nm, dest in out_names:
                fn = "out_p%02d.bin" % i
                if fn in members:
                    src = tf.extractfile(fn)
                    if src is not None:
                        with open(dest, "wb") as f:
                            f.write(src.read())
        return True, None
    except Exception as e:
        return False, "%s: %s" % (type(e).__name__, e)


def verify_device(shape_name="64x40", seed=None, verbose=True, arena_kwargs=None,
                  auto_split=None, timeout_s=None, host_compare=None,
                  stage_only=False, preflight=None, pack_in_buffers=False,
                  pack_pool_bytes=32 * 1024 * 1024, pack_align=4096,
                  pool_in_files=False, io_cache=False, pull_tar=False):
    """Run a compiled plan on the device under .devlock + timeout.

    ``auto_split`` True uses xmnpu_compile.compute_plan_segmentation(plan)
    (no hand-tuned --split-nodes); False keeps the historical behavior for the
    64x40/320x240 (no split) and 480/640/960 (`--split-nodes 3000 --no-inspect`)
    shapes.  Defaults: 1920x1080 -> auto_split=True, timeout_s=3600,
    host_compare=False (compare against fsr4_ref goldens only, since the
    37.97GB logical buffers make host GC.interpret infeasible); other shapes
    keep the historical flags/timeouts and host_compare=True.
    """
    opts = verify_options(shape_name, auto_split, timeout_s, host_compare)
    auto_split = opts["auto_split"]
    timeout_s = opts["timeout_s"]
    host_compare = opts["host_compare"]
    if pool_in_files:
        pack_in_buffers = True
    strict = shape_name == "1920x1080"
    pf = None
    if strict and not stage_only:
        if preflight is None:
            preflight = device_preflight_1080p()
        pf = preflight
        if not pf.get("ok"):
            raise DevicePreflightError(pf)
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
    pack_res = None
    if pack_in_buffers:
        import xmnpu_memplan as MP
        pack_res = MP.pack_in_buffers(comp, pool_bytes=pack_pool_bytes,
                                      align=pack_align, apply=True,
                                      include_members=bool(pool_in_files))
        if verbose:
            print("[pack-in %s] packed=%d/%d pools=%d top_bufs=%d->%d "
                  "subbufs=%d->%d bytes=%d->%d slack=%.1fMB align_slack=%.1fKB "
                  "verify=%s"
                  % (shape_name, pack_res.packed_bufs, pack_res.in_bufs,
                     pack_res.pool_count, pack_res.top_level_bufs_before,
                     pack_res.top_level_bufs_after, pack_res.subbufs_before,
                     pack_res.subbufs_after, pack_res.plan_bytes_before,
                     pack_res.plan_bytes_after, pack_res.slack_bytes / 1e6,
                     pack_res.alignment_slack_bytes / 1e3,
                     pack_res.verification.get("ok")))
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
    seg_info = None
    if auto_split:
        import xmnpu_compile as XC
        seg = XC.compute_plan_segmentation(comp["plan"], split_nodes=None)
        if not seg.get("ok", False):
            raise SystemExit("auto segmentation failed for %s: %r"
                             % (shape_name, seg.get("issues")))
        seg_info = _segmentation_brief(seg)
        extra = (" " + " ".join(seg["runner_args"])) if seg.get("runner_args") else ""
    else:
        extra = " --split-nodes 3000 --no-inspect" if shape_name not in ("64x40", "320x240") else ""
    if stage_only:
        elf_names = sorted(_plan_elf_names(comp["plan"]))
        m = _default_elf_map(d)
        if comp.get("elem_elf"):
            m[comp["elem_elf"]] = os.path.join(d, comp["elem_elf"])
        if comp.get("phase_elf"):
            m[comp["phase_elf"]] = os.path.join(d, comp["phase_elf"])
        missing = [n for n in elf_names if n not in m or not os.path.exists(m[n])]
        if missing:
            raise SystemExit("missing local ELF(s) for plan: %r" % (missing,))
        io = {"pool_in_files": bool(pool_in_files),
              "io_cache": bool(io_cache), "pull_tar": bool(pull_tar)}
        if pool_in_files:
            if pack_res is None or not getattr(pack_res, "applied", False):
                raise SystemExit("--pool-in-files requires pack_in_buffers")
            infiles = emit_pool_in_files(comp, pack_res, d)
            io["pool_files"] = len(infiles)
            io["pool_file_bytes"] = int(sum(os.path.getsize(fp)
                                            for _, fp in infiles))
            io["pool_bytes_verified"] = True
        else:
            infiles = EC.emit_in_files(comp, d)
        if io_cache:
            cp = _cache_plan(infiles)
            io["cache_plan"] = {k: v for k, v in cp.items() if k != "by_sha"}
        out_names = []
        for i in PASSES:
            nm = pass_outs[i]
            out_names.append((i, nm, os.path.join(d, "out_p%02d.bin" % i)))
        out = {
            "shape": shape_name, "seed": seed, "stage_only": True,
            "device_access": False,
            "nodes": len(ir["nodes"]), "inputs": len(ir["inputs"]),
            "plan_bytes": len(comp["plan"]),
            "plan_arena_bytes": len(comp["plan"]),
            "elfs": elf_names, "elf_count": len(elf_names),
            "bufs": len(comp["bufs"]),
            "aliases": len(comp.get("aliases", {})),
            "buf_bytes": int(sum(b["size"] for b in comp["bufs"].values())),
            "arena": arena,
            "hex_files": len(infiles),
            "hex_file_bytes": int(sum(os.path.getsize(fp) for _, fp in infiles)),
            "in_list_entries": len(infiles),
            "io": io,
            "out_list_entries": len(out_names),
            "out_bytes": int(sum(int(res[i].nbytes) for i, _, _ in out_names)),
            "tmp_dir": d,
            "auto_split": auto_split, "auto_segmentation": seg_info,
            "runner_extra_args": extra.strip(),
            "timeout_s": timeout_s, "host_compare": host_compare,
        }
        if pack_res is not None:
            out["pack_in"] = _pack_in_report_dict(pack_res)
        return out
    elf_names = _push_elfs(d, comp, comp["plan"])
    rem = DEV_DIR + "/" + shape_name
    _adb("shell", "mkdir -p " + rem, check=False)
    _adb("push", plan_path, rem + "/plan.xkg")
    io = {"pool_in_files": bool(pool_in_files), "io_cache": bool(io_cache),
          "pull_tar": bool(pull_tar)}
    t_stage = time.time()
    if pool_in_files:
        if pack_res is None or not getattr(pack_res, "applied", False):
            raise SystemExit("--pool-in-files requires pack_in_buffers")
        infiles = emit_pool_in_files(comp, pack_res, d)
        io["pool_files"] = len(infiles)
        io["pool_file_bytes"] = int(sum(os.path.getsize(fp)
                                        for _, fp in infiles))
        io["pool_bytes_verified"] = True
    else:
        infiles = EC.emit_in_files(comp, d)
    io["input_files"] = len(infiles)
    io["input_file_bytes"] = int(sum(os.path.getsize(fp) for _, fp in infiles))
    extract_info = {}
    in_list_entries = None
    cache_ok = False
    if io_cache:
        try:
            cinfo, in_list_entries = _prepare_device_cache(infiles,
                                                           verbose=verbose)
            io["cache"] = cinfo
            cache_ok = True
        except Exception as e:
            io["cache_fallback"] = "%s: %s" % (type(e).__name__, e)
            if verbose:
                print("[io-cache] fallback to legacy staging: %s"
                      % io["cache_fallback"])
            in_list_entries = None
    if not cache_ok:
        # Batch-push all input files in one tar (per-file `adb push` would
        # dominate the run time).
        import tarfile
        tar_local = os.path.join(d, "inputs.tar")
        with tarfile.open(tar_local, "w") as tf:
            for n, fp in infiles:
                tf.add(fp, arcname=n + ".bin")
        io["upload_tar_bytes"] = int(os.path.getsize(tar_local))
        _adb("push", tar_local, rem + "/inputs.tar",
             timeout=1800 if strict else 300)
        if strict:
            # Fail-stop: verify tar extraction rc (adb shell rc alone is masked
            # by the echo below and is not authoritative) and remove the tar.
            ext = _adb("shell",
                       'su -c "cd %s && tar -xf inputs.tar && rm inputs.tar && '
                       'test ! -f inputs.tar && echo TAR_OK"' % rem,
                       check=False, timeout=600)
            ext_out = ((ext.stdout or "") + (ext.stderr or "")).strip()
            extract_info["tar_ok"] = "TAR_OK" in ext_out
            if not extract_info["tar_ok"]:
                raise RuntimeError("device input extraction failed: rc=%r out=%r"
                                   % (getattr(ext, "returncode", None),
                                      ext_out[-400:]))
        else:
            _adb("shell", 'su -c "cd %s && tar -xf inputs.tar && rm inputs.tar"'
                 % rem, check=False)
            extract_info["tar_ok"] = True
        in_list_entries = [(n, n + ".bin") for n, _ in infiles]
    if strict:
        # Re-check free space after staging (tar+files/plan/elf/outputs).
        dfo, dfe, dfrc = _shell_capture('su -c "df -k %s"' % rem, timeout=30)
        avail = None
        idx = None
        for line in dfo.splitlines():
            toks = line.split()
            if not toks:
                continue
            if "Available" in toks:
                idx = toks.index("Available")
                continue
            if idx is not None and len(toks) > idx:
                v = toks[idx].replace(",", "")
                if v.isdigit():
                    avail = int(v)
        extract_info["free_kb_after_extract"] = avail
        if avail is None:
            raise RuntimeError("cannot parse /data free space after extraction: "
                               "rc=%r out=%r" % (dfrc, dfo[:200]))
        if avail < MIN_DATA_FREE_AFTER_EXTRACT_KB_1080P:
            raise RuntimeError("low /data free space after extraction: %d kB < %d kB"
                               % (avail, MIN_DATA_FREE_AFTER_EXTRACT_KB_1080P))
    io["stage_s"] = round(time.time() - t_stage, 3)
    in_list = os.path.join(d, "in_list.txt")
    with open(in_list, "w") as f:
        for n, ref in in_list_entries:
            f.write("%s %s\n" % (n, ref))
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
    sh = ('su -c "{ flock -x 0; cd %s && '
          'LD_LIBRARY_PATH=/data/local/tmp/fsr4_npu:/vendor/lib64:/system/lib64 '
          'timeout %d ../xmnpu_kgraph_run --plan plan.xkg --elf-dir .. '
          '--in-list in_list.txt --out-list out_list.txt%s; echo RUNNER_EXIT=\\$?; } 0< %s"'
          % (rem, timeout_s, extra, DEV_LOCK))
    t0 = time.time()
    t_runner = time.time()
    runner_timeout = False
    try:
        r = _adb("shell", sh, check=False, timeout=timeout_s + 300)
    except subprocess.TimeoutExpired:
        r = None
        runner_timeout = True
    log = ((r.stdout or "") + (r.stderr or "")) if r is not None \
        else "HOST_TIMEOUT waiting for device runner shell\n"
    io["runner_s"] = round(time.time() - t_runner, 3)
    with open(os.path.join(d, "device.log"), "w") as f:
        f.write(log)
    host_env = GC.interpret(ir, comp) if host_compare else None
    rows = []
    t_pull = time.time()
    pulled_tar = None
    if pull_tar:
        for _i, _nm, dest in out_names:
            if os.path.exists(dest):
                os.remove(dest)
        out_bins = " ".join("out_p%02d.bin" % i for i, _, _ in out_names)
        remote_tar = "outputs.tar"
        _adb("shell", 'su -c "cd %s && rm -f %s && tar -cf %s %s"' %
             (rem, remote_tar, remote_tar, out_bins), check=False, timeout=300)
        local_tar = os.path.join(d, "outputs.tar")
        if os.path.exists(local_tar):
            os.remove(local_tar)
        _adb("pull", rem + "/" + remote_tar, local_tar, check=False, timeout=600)
        tar_ok, tar_err = _extract_output_tar(local_tar, out_names)
        io["pull_tar"] = {"ok": tar_ok,
                          "tar_bytes": (int(os.path.getsize(local_tar))
                                        if os.path.exists(local_tar) else 0)}
        if tar_err:
            io["pull_fallback_reason"] = tar_err
        _adb("shell", 'su -c "rm -f %s/%s"' % (rem, remote_tar), check=False)
        if not tar_ok:
            for i, nm, dest in out_names:
                if os.path.exists(dest):
                    os.remove(dest)
                _adb("pull", rem + "/out_p%02d.bin" % i, dest, check=False)
    else:
        for i, nm, dest in out_names:
            if os.path.exists(dest):
                os.remove(dest)
            _adb("pull", rem + "/out_p%02d.bin" % i, dest, check=False)
    io["pull_s"] = round(time.time() - t_pull, 3)
    io["outputs_bytes"] = int(sum(os.path.getsize(dest)
                                  for _i, _nm, dest in out_names
                                  if os.path.exists(dest)))
    for i, nm, dest in out_names:
        ref = res[i]
        row = {"pass": i, "out_name": nm}
        if not os.path.exists(dest):
            row.update({"error": "device output missing"})
            rows.append(row)
            if verbose:
                print("[device %s] p%02d MISSING (%s)" % (shape_name, i, log[-200:]))
            continue
        with open(dest, "rb") as _f:
            dev_raw = _f.read()
        if strict:
            declared = int(comp["bufs"][nm]["size"])
            info, got = compare_strict_output(dev_raw, ref, declared)
            row.update(info)
            if got is None:
                rows.append(row)
                if verbose:
                    print("[device %s] p%02d %s"
                          % (shape_name, i, row.get("error")))
                continue
        else:
            dev_raw = dev_raw[:ref.nbytes]
            got = np.frombuffer(dev_raw, dtype=ref.dtype).reshape(ref.shape)
        row.update(_cmp(got, ref))
        if host_env is not None:
            hv = host_env[nm]
            host_raw = hv[:ref.nbytes].tobytes() if isinstance(hv, np.ndarray) else bytes(hv)[:ref.nbytes]
            row["device_vs_host_elems"] = int((got != np.frombuffer(host_raw, dtype=ref.dtype).reshape(ref.shape)).sum())
        else:
            row["device_vs_host_elems"] = None
        rows.append(row)
        if verbose:
            print("[device %s] p%02d mismatch=%d/%d dev_vs_host=%s maxabs=%.6g fnv=%s"
                  % (shape_name, i, row["element_mismatch"], row["total"],
                     ("-" if row["device_vs_host_elems"] is None
                      else row["device_vs_host_elems"]),
                     row["maxabs"], row["fnv64"]))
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
        "host_compare": bool(host_compare),
        "auto_split": bool(auto_split),
        "auto_segmentation": seg_info,
        "runner_extra_args": extra.strip(),
        "timeout_s": timeout_s,
        "passes": rows,
        "all_zero": all(r.get("element_mismatch") == 0 for r in rows),
        "io": io,
        "log_tail": log[-1200:],
    }
    if pack_res is not None:
        rec["pack_in"] = _pack_in_report_dict(pack_res)
    inst_ms = [float(x) for x in re.findall(
        r"midaGraphInstantiate -> 0 .*?\(([0-9.]+) ms\)", log)]
    launch_ms = [float(x) for x in re.findall(
        r"LaunchGraphAsync=0 StreamSync=0 DeviceSync=0 \(([0-9.]+) ms\)", log)]
    rec["device_segments"] = len(inst_ms)
    rec["device_instantiate_ms"] = round(sum(inst_ms), 1)
    rec["device_launch_ms"] = round(sum(launch_ms), 1)
    if strict:
        rec["preflight"] = pf
        rec["extract"] = extract_info
        rec["runner_timeout"] = bool(runner_timeout)
        rec["launch_count"] = len(launch_ms)
        rec["plan_sha256"] = hashlib.sha256(comp["plan"].encode("utf-8")).hexdigest()
        issues = evaluate_1080p_run(
            rec, log, rows, seg_info, runner_timeout,
            None if r is None else r.returncode)
        post = device_postcheck_1080p(pf)
        rec["post_check"] = post
        if not post.get("ok"):
            issues.extend("post: " + s for s in post.get("issues", []))
        rec["abort_reason"] = ("; ".join(issues)) if issues else None
        rec["ok"] = not issues
        rec["status"] = "pass" if rec["ok"] else "fail"
    if verbose:
        print("[device %s] all_zero=%s nodes=%d plan=%dB time=%.1fs"
              % (shape_name, rec["all_zero"], len(ir["nodes"]), len(comp["plan"]), rec["seconds"]))
        if strict:
            print("[device 1080p] ok=%s status=%s abort=%s"
                  % (rec["ok"], rec["status"], rec["abort_reason"]))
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
    ap.add_argument("--route-report", metavar="PATH", default=None,
                    help="with --compile-only --shape 1920x1080: write the P3 route "
                         "assessment JSON (auto segmentation/memory/risk/device cmd)")
    ap.add_argument("--device-verify-1080p", action="store_true",
                    help="opt-in 1920x1080 device verify in a lead-approved window: "
                         "auto segmentation (no hand --split-nodes), timeout 3600, "
                         "device outputs compared against fsr4_ref goldens (no host interpret)")
    ap.add_argument("--stage-only", action="store_true",
                    help="with --device-verify-1080p: host staging dry-run only "
                         "(compile/ELF/in-files/out-list; never calls adb/su)")
    ap.add_argument("--device-report", metavar="PATH", default=None,
                    help="with --device-verify-1080p: standalone report JSON "
                         "(default models/reports/p3_fsr4_1080p_device.json; existing "
                         "files are never overwritten, a _N suffix is chosen)")
    ap.add_argument("--evidence-root", metavar="DIR", default=None,
                    help="with --device-verify-1080p: evidence root dir (default "
                         "models/reports/evidence)")
    ap.add_argument("--pack-in-buffers", action="store_true",
                    help="opt-in: rewrite plan so top-level `in` buffers become "
                         "`subbuf` views into a few large zero pools (reduces "
                         "runner top-level allocations; e.g. 1080p 64,516 -> ~1,469). "
                         "Default off (plan sha unchanged).")
    ap.add_argument("--pool-bytes", type=int, default=32 * 1024 * 1024,
                    help="with --pack-in-buffers: max pool size (default 32MB)")
    ap.add_argument("--pack-align", type=int, default=4096,
                    help="with --pack-in-buffers: alias alignment in bytes (default 4096)")
    ap.add_argument("--pool-in-files", action="store_true",
                    help="opt-in (implies --pack-in-buffers): stage one file per "
                         "in-pool instead of one file per member buffer; "
                         "byte-equivalent, fewer runner in_list entries "
                         "(e.g. 1080p 63,110 -> 55)")
    ap.add_argument("--io-cache", action="store_true",
                    help="opt-in: device content-addressed sha256 input cache "
                         "(skip re-push of unchanged files; falls back to legacy "
                         "staging on any cache failure)")
    ap.add_argument("--pull-tar", action="store_true",
                    help="opt-in: pull all device outputs as one tar "
                         "(falls back to per-file pull on failure)")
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
        if a.route_report:
            if shapes != ["1920x1080"]:
                raise SystemExit("--route-report supports only --shape 1920x1080 --compile-only")
            route_report_1080p(a.route_report, verbose=True)
            print("wrote", a.route_report)
            return
        for sn in shapes:
            print("== compile-only %s ==" % sn)
            rec = evaluate_compile_only(
                sn, verbose=True, pack_in_buffers=a.pack_in_buffers,
                pack_pool_bytes=a.pool_bytes, pack_align=a.pack_align)
            _write_offline(rec)
        print("wrote", OFFLINE_STATS_PATH)
        return
    if a.route_report:
        raise SystemExit("--route-report requires --compile-only --shape 1920x1080")
    if a.device_verify_1080p:
        if a.stage_only:
            info = verify_device("1920x1080", verbose=True, stage_only=True,
                                 pack_in_buffers=a.pack_in_buffers,
                                 pack_pool_bytes=a.pool_bytes,
                                 pack_align=a.pack_align,
                                 pool_in_files=a.pool_in_files,
                                 io_cache=a.io_cache, pull_tar=a.pull_tar)
            print("[stage-only 1920x1080] " + json.dumps(
                {k: v for k, v in info.items() if k != "arena"}, ensure_ascii=False))
            return
        print("== device 1920x1080 (opt-in auto-split) ==")
        rec = run_device_verify_1080p(report_path=a.device_report,
                                      evidence_root=a.evidence_root, verbose=True,
                                      pack_in_buffers=a.pack_in_buffers,
                                      pack_pool_bytes=a.pool_bytes,
                                      pack_align=a.pack_align,
                                      pool_in_files=a.pool_in_files,
                                      io_cache=a.io_cache, pull_tar=a.pull_tar)
        print("[device 1080p] ok=%s status=%s report=%s evidence=%s abort=%s"
              % (rec.get("ok"), rec.get("status"), rec.get("report_path"),
                 rec.get("evidence_dir"), rec.get("abort_reason")))
        raise SystemExit(0 if rec.get("ok") else 1)
    if "1920x1080" in shapes:
        raise SystemExit("1920x1080 is offline-only; use --shape 1920x1080 --compile-only "
                         "(device path: --device-verify-1080p, lead-approved window)")
    for sn in shapes:
        print("== local %s ==" % sn)
        rec = evaluate_local(sn, verbose=True)
        if a.verify:
            print("== device %s ==" % sn)
            rec["device"] = verify_device(sn, verbose=True,
                                          pool_in_files=a.pool_in_files,
                                          io_cache=a.io_cache,
                                          pull_tar=a.pull_tar)
        _write_results(rec)
    print("wrote", RESULT_PATH)


if __name__ == "__main__":
    main()
