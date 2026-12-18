#!/usr/bin/env python3
"""Build the WGSL execution plan for the FSR4 4.0.2 INT8 model.

Reads tools/fsr4/model.json + tools/fsr4/weights/*.bin and produces:
  * tools/fsr4/wgsl_plan.json    : per-node descriptor (op, shapes, scales,
                                   padding/stride/groups/skip/residual, buffer
                                   offsets) + per-pass output metadata
  * tools/fsr4/wgsl_weights.bin  : packed u32 weight words (little-endian)
  * tools/fsr4/wgsl_bias.bin     : f32 bias words (little-endian)

Packing rules (all verified against the HLSL / fsr4_ref.py):
  * int8 conv weights, raw memory [cout][ky][kx][cin]:
        words[cout][ky][kx][cin/4], LE byte order within each u32
  * int8 CT2D weights, raw memory [ky][kx][cout][cin]:
        reordered to [cout][ky][kx][cin], then packed as above
  * p0 fp16 weights, raw memory [cout][ky][kx][8]: stored as f32 (channel 7
        padding is zero and kept), one f32 per word
  * biases (fp16): stored as f32, one f32 per word
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
W0, H0 = 1920, 1080
NO_SPLIT = 0xFFFFFFFF


def f32(x) -> float:
    return float(np.float32(x))


def f32b(x) -> int:
    return int(np.float32(x).view(np.uint32))


def grid_of(shape_chw):
    """Spatial scale factor relative to the 1920x1080 network input."""
    _, h, w = [int(v) for v in shape_chw]
    if W0 % w != 0 or H0 % h != 0:
        raise ValueError("unexpected spatial shape %r" % (shape_chw,))
    g = W0 // w
    if H0 // h != g:
        raise ValueError("inconsistent spatial scale in %r" % (shape_chw,))
    return g


def pack_words(arr_int8: np.ndarray) -> np.ndarray:
    """(..., cin) int8 -> (..., cin/4) uint32, LE byte order."""
    *lead, cin = arr_int8.shape
    if cin % 4:
        raise ValueError("cin %d not divisible by 4" % cin)
    a = (arr_int8.astype(np.int32).reshape(*lead, cin // 4, 4) & 0xFF).astype(np.uint32)
    return a[..., 0] | (a[..., 1] << 8) | (a[..., 2] << 16) | (a[..., 3] << 24)


def read_raw(base, rel):
    with open(os.path.join(base, rel), "rb") as f:
        return f.read()


def pack_conv_i8(meta, base):
    """int8 conv weight -> (cout, ky, kx, cin/4) uint32 words."""
    raw = read_raw(base, meta["raw_file"])
    kx, ky, cin, cout = [int(v) for v in meta["raw_shape"]]
    cs = int(meta.get("cin_storage") or cin)
    n = cout * ky * kx * cs
    if len(raw) != n:
        raise ValueError("%s: size %d != %d" % (meta["raw_file"], len(raw), n))
    arr = np.frombuffer(raw, dtype=np.int8).reshape(cout, ky, kx, cs)[:, :, :, :cin]
    return pack_words(arr)


def pack_ct2d_i8(meta, base):
    """int8 CT2D weight, raw memory [ky][kx][cout][cin] -> (cout,ky,kx,cin/4)."""
    raw = read_raw(base, meta["raw_file"])
    kx, ky, cout, cin = [int(v) for v in meta["raw_shape"]]
    n = cout * ky * kx * cin
    if len(raw) != n:
        raise ValueError("%s: size %d != %d" % (meta["raw_file"], len(raw), n))
    arr = np.frombuffer(raw, dtype=np.int8).reshape(ky, kx, cout, cin).transpose(2, 0, 1, 3)
    return pack_words(arr)


def pack_p0_fp16(meta, base):
    """p0 fp16 weight [cout][ky][kx][cin_storage=8] -> f32 words (flat)."""
    raw = read_raw(base, meta["raw_file"])
    kx, ky, cin, cout = [int(v) for v in meta["raw_shape"]]
    cs = int(meta.get("cin_storage") or cin)
    n = cout * ky * kx * cs
    if len(raw) != n * 2:
        raise ValueError("%s: size %d != %d" % (meta["raw_file"], len(raw), n * 2))
    arr = np.frombuffer(raw, dtype=np.float16).reshape(cout, ky, kx, cs)
    if cs != 8 or cin != 7:
        raise ValueError("unexpected p0 weight layout")
    if np.any(arr[:, :, :, 7] != 0):
        raise ValueError("p0 channel-7 weights are not zero")
    a32 = arr.astype(np.float32)
    return np.ascontiguousarray(a32).view(np.uint32).ravel()


def pack_bias_fp16(meta, base):
    raw = read_raw(base, meta["raw_file"])
    arr = np.frombuffer(raw, dtype=np.float16)
    if len(raw) != arr.size * 2:
        raise ValueError("bad bias file %s" % meta["raw_file"])
    return np.ascontiguousarray(arr.astype(np.float32)).view(np.uint32)


class Builder:
    def __init__(self, model, base):
        self.model = model
        self.base = base
        self.nodes = []
        self.w_parts = []
        self.b_parts = []
        self.w_off = 0
        self.b_off = 0
        self.pass_final = {}
        self.pass_meta = []

    def add_weight(self, words):
        words = np.ascontiguousarray(words, dtype=np.uint32).ravel()
        off = self.w_off
        self.w_parts.append(words)
        self.w_off += int(words.size)
        return off, int(words.size)

    def add_bias(self, words):
        words = np.ascontiguousarray(words, dtype=np.uint32).ravel()
        off = self.b_off
        self.b_parts.append(words)
        self.b_off += int(words.size)
        return off, int(words.size)

    def add_node(self, **kw):
        kw["id"] = len(self.nodes)
        self.nodes.append(kw)
        return kw["id"]

    def build(self):
        for p in self.model["passes"]:
            pi = int(p["pass_index"])
            op = p["op"]
            sc = p["scalars"]
            layers = p["layers"]
            inp0 = p["inputs"][0]
            prod0 = inp0.get("producer")
            pass_in = "input" if prod0 is None else self.pass_final[int(prod0)]
            prev = None
            for li, layer in enumerate(layers):
                in_ref = pass_in if li == 0 else prev
                l_op = layer["op"]
                in_grid = grid_of(layer["in_shape_chw"])
                out_grid = grid_of(layer["out_shape_chw"])
                if pi == 0 and li == 0:
                    in_grid = 1
                wm = layer["weights"]
                bias_meta = layer.get("bias")
                if l_op == "conv2d" and pi == 0 and wm["dtype"] == "float16":
                    # ---- pass 0: fp16 2x2 stride-2 dense conv, 7->16 ----
                    woff, wcnt = self.add_weight(pack_p0_fp16(wm, self.base))
                    boff, bcnt = self.add_bias(pack_bias_fp16(bias_meta, self.base))
                    out_scale = f32(layer["out_scale"])
                    nid = self.add_node(
                        pass_index=pi, layer_index=li, kind="p0_fp16",
                        in_grid=in_grid, out_grid=out_grid,
                        in_ref=in_ref, aux_ref=None,
                        cin=7, cout=16, kh=2, kw=2, stride=2, pad=0,
                        flags={"relu": False, "residual": False, "out_grouped": False},
                        w_off=woff, w_words=wcnt, b_off=boff, b_words=bcnt,
                        wscale=None, in_scale=None,
                        out0=out_scale, out1=out_scale,
                        res0=None, res1=None, res_split=NO_SPLIT, out_split=NO_SPLIT,
                        rcp0=f32(1.0 / out_scale), rcp1=f32(1.0 / out_scale),
                        skip_scale=None, ct_scale=None,
                        meta={"op": "conv2d_k2s2b_fp16", "name": layer.get("name")},
                    )
                elif l_op == "conv2d":
                    # ---- int8 conv (CNB / FNB expand+contract / fused downscale) ----
                    ws = f32(wm["scale"])
                    woff, wcnt = self.add_weight(pack_conv_i8(wm, self.base))
                    boff, bcnt = self.add_bias(pack_bias_fp16(bias_meta, self.base))
                    relu = layer.get("fused_activation") == "relu"
                    res = layer.get("residual")
                    grouped_out = layer.get("out_scale_grouped") is not None
                    in_scale = f32(layer["in_scale"])
                    if grouped_out:
                        o0, o1 = [f32(x) for x in layer["out_scale_grouped"]]
                        out_split = int(layer["out_channels"]) // 2
                    else:
                        if layer["out_scale"] is None:
                            raise ValueError("pass %d layer %d: missing out_scale" % (pi, li))
                        o0 = o1 = f32(layer["out_scale"])
                        out_split = NO_SPLIT
                    r0 = r1 = res_split = None
                    res_split = NO_SPLIT
                    aux_ref = None
                    if res:
                        ranges = res["channel_ranges"]
                        r0 = f32(ranges[0]["scale"])
                        if len(ranges) > 1:
                            res_split = int(ranges[1]["channels"][0])
                            r1 = f32(ranges[1]["scale"])
                        else:
                            r1 = r0
                        aux_ref = pass_in
                    flags = (1 if relu else 0) | (2 if res else 0) | (4 if grouped_out else 0)
                    nid = self.add_node(
                        pass_index=pi, layer_index=li, kind="conv2d_i8",
                        in_grid=in_grid, out_grid=out_grid,
                        in_ref=in_ref, aux_ref=aux_ref,
                        cin=int(layer["in_channels"]), cout=int(layer["out_channels"]),
                        kh=int(layer["kernel"][0]), kw=int(layer["kernel"][1]),
                        stride=int(layer["stride"][0]), pad=int(layer["padding"][0]),
                        flags={"relu": relu, "residual": bool(res), "out_grouped": grouped_out},
                        w_off=woff, w_words=wcnt, b_off=boff, b_words=bcnt,
                        wscale=ws, in_scale=in_scale,
                        out0=o0, out1=o1,
                        res0=r0, res1=r1, res_split=res_split, out_split=out_split,
                        rcp0=f32(1.0 / o0), rcp1=f32(1.0 / o1),
                        skip_scale=None, ct_scale=None,
                        meta={"op": "conv2d", "name": layer.get("name"),
                              "structure": layer.get("structure")},
                    )
                elif l_op == "grouped_partial_conv":
                    # ---- FNB head: grouped 3x3 partial conv + raw copy of 2nd half ----
                    ws = f32(wm["scale"])
                    woff, wcnt = self.add_weight(pack_conv_i8(wm, self.base))
                    boff, bcnt = self.add_bias(pack_bias_fp16(bias_meta, self.base))
                    nf = int(layer["in_channels"])
                    half = int(layer["out_channels"])
                    q0 = f32(layer["in_scale_grouped"][0])
                    q1 = f32(layer["out_scale"])
                    if layer["in_scale_grouped"][1] != layer["out_scale"]:
                        raise ValueError("partial conv expects in_scale_grouped[1] == out_scale")
                    nid = self.add_node(
                        pass_index=pi, layer_index=li, kind="fnb_partial",
                        in_grid=in_grid, out_grid=out_grid,
                        in_ref=in_ref, aux_ref=None,
                        cin=nf, cout=half, kh=3, kw=3, stride=1, pad=1,
                        flags={"relu": False, "residual": False, "out_grouped": False},
                        w_off=woff, w_words=wcnt, b_off=boff, b_words=bcnt,
                        wscale=ws, in_scale=q0,
                        out0=q1, out1=q1,
                        res0=None, res1=None, res_split=NO_SPLIT, out_split=NO_SPLIT,
                        rcp0=f32(1.0 / q1), rcp1=f32(1.0 / q1),
                        skip_scale=None, ct_scale=None,
                        meta={"op": "grouped_partial_conv", "name": layer.get("name"),
                              "group_channels": int(layer["group_channels"]),
                              "groups": int(layer["groups"]),
                              "copy_input_channels": layer.get("copy_input_channels")},
                    )
                elif l_op == "conv2d_transpose":
                    # ---- CT2D 2x2 stride-2 transposed conv (+ skip add for int8) ----
                    ws = f32(wm["scale"])
                    woff, wcnt = self.add_weight(pack_ct2d_i8(wm, self.base))
                    boff, bcnt = self.add_bias(pack_bias_fp16(bias_meta, self.base))
                    cout = int(layer["out_channels"])
                    cin = int(layer["in_channels"])
                    if layer["out_dtype"] == "float16":
                        ct_scale = f32(f32(sc["cnbOutputScale"]) * ws)
                        aux_ref = None
                        skip = None
                        out0 = out1 = None
                        out_split = NO_SPLIT
                        flags_d = {"relu": False, "residual": False, "out_grouped": False}
                        kind = "ct2d_fp16"
                        rcp0 = rcp1 = None
                        skip_scale = None
                    else:
                        ct_scale = f32(f32(sc["fnbOutputScale"]) * ws)
                        skip = layer["skip_add"]
                        aux_ref = self.pass_final[int(skip["producer"])]
                        skip_scale = f32(skip["scale"])
                        grouped = layer.get("out_scale_grouped") is not None
                        if grouped:
                            o0, o1 = [f32(x) for x in layer["out_scale_grouped"]]
                            out_split = cout // 2
                        else:
                            o0 = o1 = f32(layer["out_scale"])
                            out_split = NO_SPLIT
                        out0, out1 = o0, o1
                        rcp0, rcp1 = f32(1.0 / o0), f32(1.0 / o1)
                        flags_d = {"relu": False, "residual": False, "out_grouped": grouped}
                        kind = "ct2d_i8_skip"
                    nid = self.add_node(
                        pass_index=pi, layer_index=li, kind=kind,
                        in_grid=in_grid, out_grid=out_grid,
                        in_ref=in_ref, aux_ref=aux_ref,
                        cin=cin, cout=cout, kh=2, kw=2, stride=2, pad=0,
                        flags=flags_d,
                        w_off=woff, w_words=wcnt, b_off=boff, b_words=bcnt,
                        wscale=ws, in_scale=f32(layer["in_scale"]),
                        out0=out0, out1=out1,
                        res0=None, res1=None, res_split=NO_SPLIT, out_split=out_split,
                        rcp0=rcp0, rcp1=rcp1,
                        skip_scale=skip_scale, ct_scale=ct_scale,
                        meta={"op": "conv2d_transpose", "name": layer.get("name"),
                              "skip_tensor": (skip or {}).get("tensor"),
                              "skip_producer": (skip or {}).get("producer")},
                    )
                else:
                    raise ValueError("unsupported layer op %r (pass %d layer %d)" % (l_op, pi, li))
                prev = nid
            if prev is None:
                raise ValueError("pass %d has no layers" % pi)
            self.pass_final[pi] = prev
            out = p["output"]
            fnode = self.nodes[prev]
            scales = None
            if fnode["out0"] is not None and fnode["out1"] is not None:
                scales = [fnode["out0"]] if fnode["out0"] == fnode["out1"] else [fnode["out0"], fnode["out1"]]
            self.pass_meta.append({
                "pass": pi,
                "op": op,
                "final_node": prev,
                "out_grid": int(fnode["out_grid"]),
                "cout": int(fnode["cout"]),
                "dtype": "float16" if out["dtype"] == "float16" else "int8",
                "scales": scales,
            })
        return self

    def plan(self):
        weights = np.concatenate(self.w_parts) if self.w_parts else np.zeros(0, np.uint32)
        bias = np.concatenate(self.b_parts) if self.b_parts else np.zeros(0, np.uint32)
        return {
            "schema": "fsr4-wgsl-plan/1",
            "model": self.model.get("model"),
            "model_variant": self.model.get("model_variant"),
            "resolution": self.model.get("resolution"),
            "source_model_json": "tools/fsr4/model.json",
            "native_wh": [W0, H0],
            "note": "spatial dims of node = native/grid; driver passes Win=W//in_grid, Hin=H//in_grid, Wout=W//out_grid, Hout=H//out_grid",
            "weights": {"file": "wgsl_weights.bin", "dtype": "u32", "words": int(weights.size)},
            "bias": {"file": "wgsl_bias.bin", "dtype": "f32-bits", "words": int(bias.size)},
            "nodes": self.nodes,
            "passes": self.pass_meta,
        }, weights, bias


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.path.join(HERE, "model.json"))
    ap.add_argument("--base", default=HERE, help="dir relative to which weights/... resolves")
    ap.add_argument("--out-plan", default=os.path.join(HERE, "wgsl_plan.json"))
    ap.add_argument("--out-weights", default=os.path.join(HERE, "wgsl_weights.bin"))
    ap.add_argument("--out-bias", default=os.path.join(HERE, "wgsl_bias.bin"))
    args = ap.parse_args(argv)
    with open(args.model) as f:
        model = json.load(f)
    b = Builder(model, args.base).build()
    plan, weights, bias = b.plan()
    with open(args.out_plan, "w") as f:
        json.dump(plan, f, indent=1)
        f.write("\n")
    weights.astype("<u4").tofile(args.out_weights)
    bias.astype("<u4").tofile(args.out_bias)
    kinds = {}
    for n in plan["nodes"]:
        kinds[n["kind"]] = kinds.get(n["kind"], 0) + 1
    print("nodes: %d  %r" % (len(plan["nodes"]), kinds))
    print("weights: %d words (%.1f KiB)  bias: %d words (%.1f KiB)" % (
        weights.size, weights.size * 4 / 1024.0, bias.size, bias.size * 4 / 1024.0))
    print("passes: %d" % len(plan["passes"]))
    for pm in plan["passes"]:
        print("  pass%02d op=%-30s grid=%d cout=%-3d dtype=%-7s scales=%r" % (
            pm["pass"], pm["op"], pm["out_grid"], pm["cout"], pm["dtype"], pm["scales"]))


if __name__ == "__main__":
    sys.exit(main())
