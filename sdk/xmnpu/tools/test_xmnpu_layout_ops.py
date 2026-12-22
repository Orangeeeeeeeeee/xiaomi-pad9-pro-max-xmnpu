#!/usr/bin/env python3
"""Local/device tests for NHWC layout primitives (task-41 P1-LAYOUT, kc-elem).

High-level ``layout_*`` IR nodes (tools/xmnpu_layout_ops.py) are expanded to
existing copy2d/gather primitive nodes before ``compile_graph``/``interpret``;
no new ELF is introduced (demo_add_<dt>_copy.elf + elf30_gatherFloat.elf).

Usage:
  tools/mlvenv/bin/python tools/test_xmnpu_layout_ops.py --local-only
  tools/mlvenv/bin/python tools/test_xmnpu_layout_ops.py --verify [--only SUBSTR]
  tools/mlvenv/bin/python tools/test_xmnpu_layout_ops.py --api
"""
import argparse
import hashlib
import os
import shutil
import subprocess
import sys
import types

import numpy as np

WS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(WS, "tools"))
import xmnpu_layout_ops as LO
import xmnpu_graph_compiler as GC

ADB = os.environ.get("ADB", "adb")
SERIAL = os.environ.get("SERIAL", "192.168.233.158:5555")
RUNNER = os.path.join(WS, "tools/npu/out/xmnpu_kgraph_run")
DEV_DIR = "/data/local/tmp/fsr4_npu/xmnpu/layout"
DEV_LOCK = "/data/local/tmp/fsr4_npu/.devlock"
TMP = "/tmp/xmnpu_layout_ops"
TILE_ELF_DIR = os.path.join(WS, "artifacts/xmnpu/tile/elfs")
GATHER_ELF = os.path.join(WS, "artifacts/mac-analysis/kernels/elf30_gatherFloat.elf")
NEEDED_ELFS = ["demo_add_f16_copy.elf", "demo_add_f32_copy.elf",
               "demo_add_u8_copy.elf", "elf30_gatherFloat.elf"]


def elf_path(name):
    if name == "elf30_gatherFloat.elf":
        return GATHER_ELF
    return os.path.join(TILE_ELF_DIR, name)


# ---------------------------------------------------------------------------
# independent numpy reference for high-level layout nodes
# ---------------------------------------------------------------------------
_NPDT = {"f16": "<u2", "f32": "<u4", "u8": "u1", "i8": "u1"}
_BPP = {"f16": 2, "f32": 4, "u8": 1, "i8": 1}


def ref_eval(ir):
    """Independent byte-exact numpy evaluation of high-level layout IR."""
    env = {}
    for it in ir.get("inputs", []):
        init = it.get("init", "")
        raw = bytes.fromhex(init[4:]) if init.startswith("hex:") else b""
        env[it["name"]] = raw

    def load(name, shape, dt):
        n = 1
        for v in shape:
            n *= v
        need = n * _BPP[dt]
        raw = env.get(name, b"")
        raw = (raw + b"\x00" * need)[:need]
        return np.frombuffer(raw, dtype=_NPDT[dt]).reshape(shape).copy()

    def store(name, arr):
        env[name] = np.ascontiguousarray(arr).tobytes()

    for nd in ir["nodes"]:
        op = nd["op"]
        dt = nd.get("dtype", "f16")
        if op == "layout_channel_pad":
            n, h, w = nd["n"], nd["h"], nd["w"]
            c_in, c_pad = nd["c_in"], nd["c_pad"]
            src_c = nd.get("src_c", c_in)
            x = load(nd["in"][0], (n, h, w, src_c), dt)
            y = np.zeros((n, h, w, c_pad), dtype=_NPDT[dt])
            y[..., :c_in] = x[..., :c_in]
            store(nd["out"], y)
        elif op == "layout_channel_slice":
            n, h, w = nd["n"], nd["h"], nd["w"]
            c_in, c_out = nd["c_in"], nd["c_out"]
            off = nd.get("ch_off", 0)
            x = load(nd["in"][0], (n, h, w, c_in), dt)
            store(nd["out"], x[..., off:off + c_out].copy())
        elif op == "layout_channel_concat":
            n, h, w = nd["n"], nd["h"], nd["w"]
            srcs, cs = nd["in"], [int(v) for v in nd["cs"]]
            src_cs = nd.get("src_cs", cs)
            offs = nd.get("dst_offsets")
            if offs is None:
                offs, acc = [], 0
                for c in cs:
                    offs.append(acc)
                    acc += c
            dst_c = nd.get("dst_c")
            if dst_c is None:
                dst_c = max(o + c for o, c in zip(offs, cs))
            y = np.zeros((n, h, w, dst_c), dtype=_NPDT[dt])
            for src, c, sc, o in zip(srcs, cs, src_cs, offs):
                x = load(src, (n, h, w, sc), dt)
                y[..., o:o + c] = x[..., :c]
            store(nd["out"], y)
        elif op == "layout_channel_split":
            n, h, w = nd["n"], nd["h"], nd["w"]
            c_in = nd["c_in"]
            x = load(nd["in"][0], (n, h, w, c_in), dt)
            offs = nd.get("ch_offsets")
            parts = [int(v) for v in nd["parts"]]
            if offs is None:
                offs, acc = [], 0
                for c in parts:
                    offs.append(acc)
                    acc += c
            for o, c, off in zip(nd["outs"], parts, offs):
                store(o, x[..., off:off + c].copy())
        elif op == "layout_transpose_nhwc_nchw":
            n, h, w, c = nd["n"], nd["h"], nd["w"], nd["c"]
            src_c = nd.get("src_c", c)
            x = load(nd["in"][0], (n, h, w, src_c), dt)[..., :c]
            store(nd["out"], np.transpose(x, (0, 3, 1, 2)).copy())
        elif op == "layout_transpose_nchw_nhwc":
            n, c, h, w = nd["n"], nd["c"], nd["h"], nd["w"]
            dst_c = nd.get("dst_c", c)
            x = load(nd["in"][0], (n, c, h, w), dt)
            y = np.zeros((n, h, w, dst_c), dtype=_NPDT[dt])
            y[..., :c] = np.transpose(x, (0, 2, 3, 1))
            store(nd["out"], y)
        elif op == "layout_pixel_shuffle_nhwc":
            n, h, w = nd["n"], nd["h"], nd["w"]
            oc, r = nd["c_out"], nd["r"]
            c_in = oc * r * r
            src_c = nd.get("src_c", c_in)
            x = load(nd["in"][0], (n, h, w, src_c), dt)[..., :c_in]
            x = x.reshape(n, h, w, oc, r, r)
            y = np.transpose(x, (0, 1, 4, 2, 5, 3)).reshape(n, h * r, w * r, oc)
            store(nd["out"], y.copy())
        elif op in ("layout_zero_pad_hw", "layout_zero_pad"):
            n, h, w = nd["n"], nd["h"], nd["w"]
            if op == "layout_zero_pad_hw":
                c = nd["c"]
                c_in = c_out = c
            else:
                c_in, c_out = nd["c_in"], nd["c_out"]
            src_c = nd.get("src_c", c_in)
            pt, pb, pl, pr = nd.get("pt", 0), nd.get("pb", 0), nd.get("pl", 0), nd.get("pr", 0)
            H, W = h + pt + pb, w + pl + pr
            x = load(nd["in"][0], (n, h, w, src_c), dt)[..., :c_in]
            y = np.zeros((n, H, W, c_out), dtype=_NPDT[dt])
            y[:, pt:pt + h, pl:pl + w, :c_in] = x
            store(nd["out"], y)
        elif op == "layout_transpose":
            dims = [int(v) for v in nd["dims"]]
            perm = [int(v) for v in nd["perm"]]
            x = load(nd["in"][0], dims, dt)
            y = np.transpose(x, perm)
            store(nd["out"], y)
        else:
            raise AssertionError("ref_eval: unknown op %r" % op)
    return env


# ---------------------------------------------------------------------------
# case construction
# ---------------------------------------------------------------------------
def _dt_bytes(vals, dt):
    arr = np.asarray(vals)
    if dt == "f16":
        return arr.astype("<f2").tobytes()
    if dt == "f32":
        return arr.astype("<f4").tobytes()
    if dt == "u8" or dt == "i8":
        return arr.astype(np.uint8).tobytes()
    raise AssertionError(dt)


def make_cases():
    rng = np.random.default_rng(20261221)
    cases = []

    def data(nelem, dt, special=False):
        if dt == "f16":
            v = rng.uniform(-4.0, 4.0, size=nelem).astype(np.float16)
            if special and nelem >= 6:
                v[:6] = np.array([0.0, -0.0, 1.0, -1.0, 0.25, -3.5], dtype=np.float16)
            return v.astype("<f2").tobytes()
        if dt == "f32":
            v = rng.uniform(-8.0, 8.0, size=nelem).astype(np.float32)
            if special and nelem >= 6:
                v[:6] = np.array([0.0, -0.0, 1.0, -1.0, 0.125, -7.5], dtype=np.float32)
            return v.astype("<f4").tobytes()
        return rng.integers(0, 256, size=nelem, dtype=np.uint8).tobytes()

    def add(name, inputs, nodes, outputs):
        ir = {"inputs": inputs, "nodes": nodes, "outputs": outputs}
        cases.append((name, ir))

    def inp(name, raw):
        return {"name": name, "bytes": len(raw), "init": "hex:" + raw.hex()}

    # --- channel pad / slice / concat / split -----------------------------
    raw = data(1 * 4 * 5 * 5, "f16")
    add("chpad_f16", [inp("x", raw)],
        [{"op": "layout_channel_pad", "in": ["x"], "out": "y", "n": 1, "h": 4,
          "w": 5, "c_in": 5, "c_pad": 16, "dtype": "f16"}], ["y"])

    raw = data(2 * 3 * 4 * 16, "f16")
    add("chpad_src_c_f16", [inp("x", raw)],
        [{"op": "layout_channel_pad", "in": ["x"], "out": "y", "n": 2, "h": 3,
          "w": 4, "c_in": 9, "src_c": 16, "c_pad": 16, "dtype": "f16"}], ["y"])

    raw = data(1 * 2 * 3 * 5, "i8")
    add("chpad_i8", [inp("x", raw)],
        [{"op": "layout_channel_pad", "in": ["x"], "out": "y", "n": 1, "h": 2,
          "w": 3, "c_in": 5, "c_pad": 8, "dtype": "i8"}], ["y"])

    raw = data(1 * 2 * 3 * 3, "f32")
    add("chpad_f32", [inp("x", raw)],
        [{"op": "layout_channel_pad", "in": ["x"], "out": "y", "n": 1, "h": 2,
          "w": 3, "c_in": 3, "c_pad": 4, "dtype": "f32"}], ["y"])

    raw = data(2 * 3 * 4 * 16, "f16")
    add("chslice_f16", [inp("x", raw)],
        [{"op": "layout_channel_slice", "in": ["x"], "out": "y", "n": 2, "h": 3,
          "w": 4, "c_in": 16, "c_out": 8, "ch_off": 4, "dtype": "f16"}], ["y"])

    raw = data(1 * 3 * 5 * 16, "u8")
    add("chslice_unaligned_u8", [inp("x", raw)],
        [{"op": "layout_channel_slice", "in": ["x"], "out": "y", "n": 1, "h": 3,
          "w": 5, "c_in": 16, "c_out": 9, "ch_off": 3, "dtype": "u8"}], ["y"])

    a = data(1 * 3 * 4 * 16, "f16")
    b = data(1 * 3 * 4 * 16, "f16")
    c = data(1 * 3 * 4 * 16, "f16")
    add("chconcat_f16", [inp("a", a), inp("b", b), inp("c", c)],
        [{"op": "layout_channel_concat", "in": ["a", "b", "c"], "out": "y",
          "n": 1, "h": 3, "w": 4, "cs": [5, 9, 16], "src_cs": [16, 16, 16],
          "dst_c": 40, "dtype": "f16"}], ["y"])

    a = data(1 * 2 * 3 * 8, "f16")
    b = data(1 * 2 * 3 * 8, "f16")
    add("chconcat_offsets_f16", [inp("a", a), inp("b", b)],
        [{"op": "layout_channel_concat", "in": ["a", "b"], "out": "y",
          "n": 1, "h": 2, "w": 3, "cs": [4, 8], "src_cs": [8, 8],
          "dst_offsets": [8, 0], "dst_c": 16, "dtype": "f16"}], ["y"])

    raw = data(1 * 3 * 4 * 16, "f16")
    add("chsplit_f16", [inp("x", raw)],
        [{"op": "layout_channel_split", "in": ["x"],
          "outs": ["y0", "y1", "y2"], "n": 1, "h": 3, "w": 4, "c_in": 16,
          "parts": [4, 8, 4], "dtype": "f16"}], ["y0", "y1", "y2"])

    # --- NHWC <-> NCHW -----------------------------------------------------
    raw = data(2 * 3 * 4 * 16, "f16", special=True)
    add("tnhwc_nchw_f16", [inp("x", raw)],
        [{"op": "layout_transpose_nhwc_nchw", "in": ["x"], "out": "y",
          "n": 2, "h": 3, "w": 4, "c": 5, "src_c": 16, "dtype": "f16"}], ["y"])

    raw = data(2 * 5 * 3 * 4, "f16", special=True)
    add("tnchw_nhwc_f16", [inp("x", raw)],
        [{"op": "layout_transpose_nchw_nhwc", "in": ["x"], "out": "y",
          "n": 2, "c": 5, "h": 3, "w": 4, "dst_c": 16, "dtype": "f16"}], ["y"])

    raw = data(1 * 3 * 2 * 5, "f32", special=True)
    add("tnchw_nhwc_f32", [inp("x", raw)],
        [{"op": "layout_transpose_nchw_nhwc", "in": ["x"], "out": "y",
          "n": 1, "c": 3, "h": 2, "w": 5, "dtype": "f32"}], ["y"])

    # --- pixel shuffle -----------------------------------------------------
    raw = data(1 * 8 * 8 * 64, "f16", special=True)   # K = r*c_out = 32
    add("ps_r2_c16_f16", [inp("x", raw)],
        [{"op": "layout_pixel_shuffle_nhwc", "in": ["x"], "out": "y",
          "n": 1, "h": 8, "w": 8, "c_out": 16, "r": 2, "dtype": "f16"}], ["y"])

    raw = data(1 * 4 * 5 * 16, "f16")                 # c_in=9, src_c=16
    add("ps_r3_c1_pad_f16", [inp("x", raw)],
        [{"op": "layout_pixel_shuffle_nhwc", "in": ["x"], "out": "y",
          "n": 1, "h": 4, "w": 5, "c_out": 1, "r": 3, "src_c": 16,
          "dtype": "f16"}], ["y"])

    raw = data(1 * 3 * 4 * 128, "f16")                # K=64 > 32 -> fallback
    add("ps_r2_c32_fallback_f16", [inp("x", raw)],
        [{"op": "layout_pixel_shuffle_nhwc", "in": ["x"], "out": "y",
          "n": 1, "h": 3, "w": 4, "c_out": 32, "r": 2, "dtype": "f16"}], ["y"])

    raw = data(1 * 2 * 3 * 256, "f16")                # K=128 -> fallback 2 chunks
    add("ps_r2_c64_fallback_f16", [inp("x", raw)],
        [{"op": "layout_pixel_shuffle_nhwc", "in": ["x"], "out": "y",
          "n": 1, "h": 2, "w": 3, "c_out": 64, "r": 2, "dtype": "f16"}], ["y"])

    raw = data(1 * 2 * 3 * 8, "f16")
    add("ps_r1_f16", [inp("x", raw)],
        [{"op": "layout_pixel_shuffle_nhwc", "in": ["x"], "out": "y",
          "n": 1, "h": 2, "w": 3, "c_out": 8, "r": 1, "dtype": "f16"}], ["y"])

    raw = hashlib.sha512(b"xmnpu-layout-ps").digest() * 4  # 256 B random bytes
    add("ps_r2_c8_i8_sha", [inp("x", raw)],
        [{"op": "layout_pixel_shuffle_nhwc", "in": ["x"], "out": "y",
          "n": 1, "h": 2, "w": 4, "c_out": 8, "r": 2, "dtype": "i8"}], ["y"])

    # --- zero pad ----------------------------------------------------------
    raw = data(1 * 3 * 4 * 8, "f16", special=True)
    add("zp_hw_f16", [inp("x", raw)],
        [{"op": "layout_zero_pad_hw", "in": ["x"], "out": "y", "n": 1, "h": 3,
          "w": 4, "c": 8, "pt": 1, "pb": 2, "pl": 2, "pr": 1, "dtype": "f16"}], ["y"])

    raw = data(2 * 2 * 3 * 5, "i8")
    add("zp_hw_i8", [inp("x", raw)],
        [{"op": "layout_zero_pad_hw", "in": ["x"], "out": "y", "n": 2, "h": 2,
          "w": 3, "c": 5, "pt": 0, "pb": 1, "pl": 1, "pr": 0, "dtype": "i8"}], ["y"])

    raw = data(1 * 2 * 3 * 8, "f16")
    add("zp_combined_f16", [inp("x", raw)],
        [{"op": "layout_zero_pad", "in": ["x"], "out": "y", "n": 1, "h": 2,
          "w": 3, "c_in": 5, "c_out": 16, "src_c": 8, "pt": 1, "pb": 1, "pl": 2,
          "pr": 0, "dtype": "f16"}], ["y"])

    # --- generic transpose -------------------------------------------------
    raw = data(2 * 3 * 4, "f16", special=True)
    add("transpose_3d_f16", [inp("x", raw)],
        [{"op": "layout_transpose", "in": ["x"], "out": "y", "dims": [2, 3, 4],
          "perm": [2, 0, 1], "dtype": "f16"}], ["y"])

    raw = data(1 * 2 * 3 * 4, "f16")
    add("transpose_4d_perm_f16", [inp("x", raw)],
        [{"op": "layout_transpose", "in": ["x"], "out": "y", "dims": [1, 2, 3, 4],
          "perm": [0, 3, 1, 2], "dtype": "f16"}], ["y"])

    # --- chains ------------------------------------------------------------
    raw = data(1 * 4 * 4 * 5, "f16")                  # c=5
    add("chain_pad_ps_pad_tr_f16", [inp("x", raw)], [
        {"op": "layout_channel_pad", "in": ["x"], "out": "p1", "n": 1, "h": 4,
         "w": 4, "c_in": 5, "c_pad": 16, "dtype": "f16"},
        {"op": "layout_pixel_shuffle_nhwc", "in": ["p1"], "out": "ps", "n": 1,
         "h": 4, "w": 4, "c_out": 4, "r": 2, "src_c": 16, "dtype": "f16"},
        {"op": "layout_channel_pad", "in": ["ps"], "out": "p2", "n": 1, "h": 8,
         "w": 8, "c_in": 4, "c_pad": 16, "dtype": "f16"},
        {"op": "layout_transpose_nhwc_nchw", "in": ["p2"], "out": "tr",
         "n": 1, "h": 8, "w": 8, "c": 16, "src_c": 16, "dtype": "f16"},
    ], ["p1", "ps", "p2", "tr"])

    raw = data(2 * 3 * 5 * 16, "f16")                 # src_c=16, c=7
    add("chain_roundtrip_f16", [inp("x", raw)], [
        {"op": "layout_transpose_nhwc_nchw", "in": ["x"], "out": "nchw",
         "n": 2, "h": 3, "w": 5, "c": 7, "src_c": 16, "dtype": "f16"},
        {"op": "layout_transpose_nchw_nhwc", "in": ["nchw"], "out": "y",
         "n": 2, "c": 7, "h": 3, "w": 5, "dst_c": 16, "dtype": "f16"},
        {"op": "layout_channel_pad", "in": ["x"], "out": "xp", "n": 2, "h": 3,
         "w": 5, "c_in": 7, "c_pad": 16, "dtype": "f16"},
    ], ["nchw", "y", "xp"])

    # --- realistic-scale cases (64x40 C=16 and super_res 224x224 -> 672x672) --
    raw = data(1 * 64 * 40 * 16, "f16", special=True)
    add("big_64x40_chpad_f16", [inp("x", raw)],
        [{"op": "layout_channel_pad", "in": ["x"], "out": "y", "n": 1,
          "h": 64, "w": 40, "c_in": 9, "src_c": 16, "c_pad": 16,
          "dtype": "f16"}], ["y"])

    a = data(1 * 64 * 40 * 16, "f16")
    b = data(1 * 64 * 40 * 16, "f16")
    add("big_64x40_concat_f16", [inp("a", a), inp("b", b)],
        [{"op": "layout_channel_concat", "in": ["a", "b"], "out": "y",
          "n": 1, "h": 64, "w": 40, "cs": [9, 7], "src_cs": [16, 16],
          "dst_c": 32, "dtype": "f16"}], ["y"])

    raw = data(1 * 64 * 40 * 16, "f16")
    add("big_64x40_slice_f16", [inp("x", raw)],
        [{"op": "layout_channel_slice", "in": ["x"], "out": "y", "n": 1,
          "h": 64, "w": 40, "c_in": 16, "c_out": 8, "ch_off": 4,
          "dtype": "f16"}], ["y"])

    raw = data(1 * 64 * 40 * 16, "f16")
    add("big_64x40_nhwc_nchw_f16", [inp("x", raw)],
        [{"op": "layout_transpose_nhwc_nchw", "in": ["x"], "out": "y",
          "n": 1, "h": 64, "w": 40, "c": 16, "src_c": 16, "dtype": "f16"}], ["y"])

    raw = data(1 * 224 * 224 * 16, "f16")     # c_in=9 padded to 16 (super_res)
    add("big_superres_ps_r3_f16", [inp("x", raw)],
        [{"op": "layout_pixel_shuffle_nhwc", "in": ["x"], "out": "y",
          "n": 1, "h": 224, "w": 224, "c_out": 1, "r": 3, "src_c": 16,
          "dtype": "f16"}], ["y"])

    return cases


# ---------------------------------------------------------------------------
# local validation
# ---------------------------------------------------------------------------
def check_plan_elfs(c):
    known_copy = {"demo_add_f16_copy.elf", "demo_add_f32_copy.elf",
                  "demo_add_u8_copy.elf"}
    seen = set()
    for nd in c["nodes"]:
        e = nd.get("elf")
        seen.add(e)
        if nd["op"] == "copy2d":
            assert e in known_copy, ("unexpected copy2d elf", e)
        elif nd["op"] == "gather":
            assert e == "elf30_gatherFloat.elf", ("unexpected gather elf", e)
        else:
            raise AssertionError("expanded node op %r not primitive" % nd["op"])
    return seen


def local_check(name, ir):
    ref = ref_eval(ir)
    c = GC.compile_graph(ir)
    expanded = LO.expand_ir(ir)
    # expansion must be layout-free and only use copy2d/gather primitives
    for nd in expanded["nodes"]:
        assert nd["op"] in ("copy2d", "gather"), (name, "unexpanded", nd["op"])
        if nd["op"] == "gather":
            assert len(nd["in"]) == 2, (name, "gather idx must be an input", nd)
    assert "layout_" not in c["plan"], (name, "layout op leaked into plan")
    elfs = check_plan_elfs(c)
    env = GC.interpret(ir, c)
    gather_outs = {nd["out"] for nd in expanded["nodes"] if nd["op"] == "gather"}
    for on in ir["outputs"]:
        exp = ref[on]
        got = bytes(env[on])
        size = c["bufs"][on]["size"]
        assert len(got) == size, (name, on, len(got), size)
        if got[:len(exp)] != exp:
            ng = len(exp)
            d = [i for i in range(ng) if got[i] != exp[i]]
            raise AssertionError("%s/%s: interpret != ref (%d diffs, first %r)"
                                 % (name, on, len(d), d[:8]))
        tail = got[len(exp):]
        fill = 0x55 if on in gather_outs else 0x00
        if tail and any(b != fill for b in tail):
            raise AssertionError("%s/%s: bad tail fill (want 0x%02x), tail=%r"
                                 % (name, on, fill, tail[:16]))
    return c, expanded, elfs


def local_cases(cases):
    for name, ir in cases:
        c, expanded, elfs = local_check(name, ir)
        print("  local %-24s OK  nodes %d->%d  bufs=%d  elfs=%s" % (
            name, len(ir["nodes"]), len(expanded["nodes"]), len(c["bufs"]),
            ",".join(sorted(elfs))))
    # API smoke test (ctx.nodes duck typed)
    ctx = types.SimpleNamespace(nodes=[])
    LO.channel_pad(ctx, "x", "p", 1, 2, 3, 5, 16)
    LO.channel_slice(ctx, "p", "s", 1, 2, 3, 16, 7, ch_off=2)
    LO.channel_concat(ctx, ["a", "b"], "c", 1, 2, 3, cs=[4, 8], dst_c=16)
    LO.channel_split(ctx, "x", ["o0", "o1"], 1, 2, 3, 16, [4, 12])
    LO.transpose_nhwc_nchw(ctx, "x", "t0", 1, 2, 3, 5, src_c=16)
    LO.transpose_nchw_nhwc(ctx, "t0", "t1", 1, 5, 2, 3, dst_c=16)
    LO.pixel_shuffle_nhwc(ctx, "x", "t2", 1, 2, 3, 1, 3, src_c=16)
    LO.zero_pad_hw(ctx, "x", "t3", 1, 2, 3, 5, pt=1, pb=1, pl=1, pr=1, src_c=16)
    LO.zero_pad(ctx, "x", "t4", 1, 2, 3, 5, 16, pt=1, src_c=16)
    LO.transpose(ctx, "x", "t5", [2, 3, 5], [2, 0, 1])
    ops = [nd["op"] for nd in ctx.nodes]
    assert ops == [
        "layout_channel_pad", "layout_channel_slice", "layout_channel_concat",
        "layout_channel_slice", "layout_channel_slice",
        "layout_transpose_nhwc_nchw", "layout_transpose_nchw_nhwc",
        "layout_pixel_shuffle_nhwc", "layout_zero_pad_hw", "layout_zero_pad",
        "layout_transpose"], ops
    for nd in ctx.nodes:
        LO.validate_node(nd)
    # error diagnostics
    for bad, why in [
        ({"op": "layout_channel_pad", "in": ["x"], "out": "y", "n": 1, "h": 1,
          "w": 1, "c_in": 8, "c_pad": 4}, "c_pad=4 < c_in=8"),
        ({"op": "layout_channel_slice", "in": ["x"], "out": "y", "n": 1, "h": 1,
          "w": 1, "c_in": 8, "c_out": 8, "ch_off": 1}, "exceeds source row width"),
        ({"op": "layout_pixel_shuffle_nhwc", "in": ["x"], "out": "y", "n": 1,
          "h": 1, "w": 1, "c_out": 4, "r": 2, "src_c": 8}, "src_c=8 < c_out*r*r=16"),
        ({"op": "layout_transpose_nhwc_nchw", "in": ["x"], "out": "y", "n": 1,
          "h": 1, "w": 1, "c": 4, "dtype": "bf16"}, "unsupported"),
    ]:
        try:
            LO.validate_node(bad)
            raise AssertionError("expected diagnostic for %s" % why)
        except SystemExit as e:
            assert why in str(e), (why, str(e))
    print("  API smoke OK (%d layout ops emitted)" % len(ctx.nodes))


# ---------------------------------------------------------------------------
# device validation (flock + timeout, one runner invocation per case)
# ---------------------------------------------------------------------------
def adb(*a, check=True):
    r = subprocess.run([ADB, "-s", SERIAL, *a], capture_output=True, text=True)
    if check and r.returncode != 0:
        raise SystemExit("ADB FAIL %r: %s %s" % (a, r.stdout[-300:], r.stderr[-300:]))
    return r


def emit_in_files(c, d):
    written = []
    for name, b in c["bufs"].items():
        init = b["init"]
        if not init.startswith("hex:"):
            continue
        raw = bytes.fromhex(init[4:])
        size = b["size"]
        if len(raw) > size:
            raise SystemExit("hex buffer %s raw %d > size %d" % (name, len(raw), size))
        p = os.path.join(d, name + ".bin")
        with open(p, "wb") as f:
            f.write(raw + b"\x00" * (size - len(raw)))
        written.append((name, p))
    return written


def device_setup():
    if not os.path.exists(RUNNER):
        raise SystemExit("missing local runner: %s" % RUNNER)
    for e in NEEDED_ELFS:
        if not os.path.exists(elf_path(e)):
            raise SystemExit("missing ELF: %s" % elf_path(e))
    adb("shell", "mkdir -p " + DEV_DIR)
    adb("push", RUNNER, DEV_DIR + "/xmnpu_kgraph_run")
    adb("shell", "chmod 755 %s/xmnpu_kgraph_run" % DEV_DIR)
    for e in NEEDED_ELFS:
        adb("push", elf_path(e), DEV_DIR + "/" + e)


def run_device_case(name, ir):
    c = GC.compile_graph(ir)
    env = GC.interpret(ir, c)
    exp = {n: bytes(env[n]) for n in ir["outputs"]}
    d = os.path.join(TMP, name)
    os.makedirs(d, exist_ok=True)
    open(os.path.join(d, "plan.xkg"), "w").write(c["plan"])
    infiles = emit_in_files(c, d)
    rem = DEV_DIR + "/" + name
    adb("shell", "rm -rf %s && mkdir -p %s" % (rem, rem))
    adb("push", os.path.join(d, "plan.xkg"), rem + "/plan.xkg")
    args = []
    for n, p in infiles:
        adb("push", p, rem + "/" + n + ".bin")
        args += ["--in-file", "%s:%s.bin" % (n, n)]
    for n in ir["outputs"]:
        args += ["--out-file", "%s:out_%s.bin" % (n, n)]
    sh = ('su -c "{ flock -x 0; cd %s && LD_LIBRARY_PATH=/data/local/tmp/fsr4_npu:/vendor/lib64:/system/lib64 '
          'timeout 20 ../xmnpu_kgraph_run --plan plan.xkg --elf-dir .. %s; } 0< %s"'
          % (rem, " ".join(args), DEV_LOCK))
    r = adb("shell", sh, check=False)
    ok = True
    for n in ir["outputs"]:
        gotp = os.path.join(d, "out_%s.bin" % n)
        if os.path.exists(gotp):
            os.remove(gotp)
        p = subprocess.run([ADB, "-s", SERIAL, "pull", rem + "/out_%s.bin" % n, gotp],
                           capture_output=True, text=True)
        if p.returncode != 0 or not os.path.exists(gotp):
            print("  [%s] %s FAIL no out_%s.bin" % (name, n, n))
            ok = False
            continue
        got = open(gotp, "rb").read()
        e = exp[n]
        if got == e:
            print("  [%s] %s PASS (%d B, %d nodes)" % (name, n, len(got), len(c["nodes"])))
        else:
            ok = False
            ng = min(len(got), len(e))
            ga = np.frombuffer(got, dtype=np.uint8)
            ea = np.frombuffer(e, dtype=np.uint8)
            diff = np.flatnonzero(ga[:ng] != ea[:ng])
            print("  [%s] %s FAIL len got=%d exp=%d ndiff=%d/%d first=%s"
                  % (name, n, len(got), len(e), len(diff), ng, diff[:8].tolist()))
            print("    got head:", got[:32].hex())
            print("    exp head:", e[:32].hex())
    if not ok:
        print("  device rc=%d" % r.returncode)
        for l in (r.stdout + r.stderr).splitlines()[:20]:
            print("   |", l)
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--local-only", action="store_true")
    ap.add_argument("--verify", action="store_true", help="device byte-exact tests")
    ap.add_argument("--api", action="store_true", help="API smoke only")
    ap.add_argument("--only", default=None)
    a = ap.parse_args()
    cases = make_cases()
    if a.only:
        cases = [c for c in cases if a.only in c[0]]
        if not cases:
            raise SystemExit("no case matches %r" % a.only)
    if a.api:
        local_cases([])
        return 0
    local_cases(cases)
    if a.local_only or not a.verify:
        print("LOCAL RESULT %d/%d" % (len(cases), len(cases)))
        return 0
    if not shutil.which(ADB):
        raise SystemExit("adb not found: %r (set ADB env)" % ADB)
    shutil.rmtree(TMP, ignore_errors=True)
    os.makedirs(TMP)
    device_setup()
    ok = 0
    for name, ir in cases:
        if run_device_case(name, ir):
            ok += 1
    print("DEVICE RESULT %d/%d" % (ok, len(cases)))
    return 0 if ok == len(cases) else 1


if __name__ == "__main__":
    sys.exit(main())
