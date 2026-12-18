#!/usr/bin/env python3
"""Run the FSR4 4.0.2 INT8 model (i8_balanced) with WGSL compute shaders.

Uses wgpu-py with the Vulkan/lavapipe (CPU) adapter, which is available on this
NAS.  The shader is tools/fsr4/fsr4_wgsl.wgsl, the node plan/weights/bias come
from tools/fsr4/wgsl_plan.json + wgsl_weights.bin + wgsl_bias.bin.

Produces an NPZ with the same layout as tools/fsr4/fsr4_ref.py so the two can
be compared with tools/fsr4/compare_wgsl.py:

    input             (H, W, 7) float16
    pass00..pass12    (H//g, W//g, C) int8      and passNN_scales float32
    pass13 / output   (H, W, 8) float16
    meta              JSON string

The model is spatial: W and H are arbitrary multiples of 8 (the full native
size is 1920x1080 for the 1080p model).
"""
import argparse
import json
import os
import struct
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
NO_SPLIT = 0xFFFFFFFF
DEFAULT_PLAN = os.path.join(HERE, "wgsl_plan.json")
DEFAULT_WGSL = os.path.join(HERE, "fsr4_wgsl.wgsl")
DEFAULT_WEIGHTS = os.path.join(HERE, "wgsl_weights.bin")
DEFAULT_BIAS = os.path.join(HERE, "wgsl_bias.bin")

KERNELS = ("p0_fp16", "conv2d_i8", "fnb_partial", "ct2d_i8", "ct2d_fp16")
PIPE = {
    "p0_fp16": "p0_fp16",
    "conv2d_i8": "conv2d_i8",
    "fnb_partial": "fnb_partial",
    "ct2d_i8_skip": "ct2d_i8",
    "ct2d_fp16": "ct2d_fp16",
}


def fbits(v):
    if v is None:
        return 0
    return struct.unpack("<I", struct.pack("<f", np.float32(v)))[0]


def make_input(w, h, seed, zero=False):
    if zero:
        return np.zeros((h, w, 7), dtype=np.float16)
    rng = np.random.default_rng(seed)
    return rng.uniform(-1.0, 1.0, (h, w, 7)).astype(np.float16)


def in_words_per_pixel(node):
    k = node["kind"]
    if k == "p0_fp16":
        return 8
    return node["cin"] // 4


def out_words(node, w, h):
    """Number of u32 words of the node's output tensor at native size w x h."""
    g = node["out_grid"]
    wo, ho = w // g, h // g
    k = node["kind"]
    if k == "ct2d_fp16":
        return wo * ho * node["cout"]  # one f32-bit word per channel
    if k == "p0_fp16":
        return wo * ho * 4
    if k == "fnb_partial":
        # output tensor has full cin channels (conv half + raw-copied half)
        return wo * ho * (node["cin"] // 4)
    return wo * ho * (node["cout"] // 4)


def in_words(node, w, h):
    g = node["in_grid"]
    wi, hi = w // g, h // g
    return wi * hi * in_words_per_pixel(node)


def cfg_bytes(node, w, h):
    k = node["kind"]
    g_in, g_out = node["in_grid"], node["out_grid"]
    win, hin = w // g_in, h // g_in
    if k == "p0_fp16":
        cin, cout = 7, 16
    elif k == "fnb_partial":
        cin, cout = node["cin"], node["cin"] // 2
    else:
        cin, cout = node["cin"], node["cout"]
    kw = node["kw"] if node["kw"] is not None else 3
    kh = node["kh"] if node["kh"] is not None else 3
    stride = node["stride"] if node["stride"] is not None else 1
    pad = node["pad"] if node["pad"] is not None else 0
    flags = node["flags"]
    fl = (1 if flags.get("relu") else 0) | (2 if flags.get("residual") else 0) | (
        4 if flags.get("out_grouped") else 0)
    res_split = node["res_split"] if node["res_split"] is not None else NO_SPLIT
    out_split = node["out_split"] if node["out_split"] is not None else NO_SPLIT
    u = [
        win, hin, cin, cout,
        kw, kh, stride, pad,
        fl, res_split, out_split, 0,
        node["w_off"], node["b_off"], 0, 0,
        fbits(node["in_scale"]), fbits(node["out0"]), fbits(node["out1"]), fbits(node["res0"]),
        fbits(node["res1"]), fbits(node["wscale"]), fbits(node["skip_scale"]), fbits(node["ct_scale"]),
        fbits(node["rcp0"]), fbits(node["rcp1"]), 0, 0,
    ]
    return struct.pack("<28I", *u)


def words_to_int8(words, h, w, c):
    return np.asarray(words, dtype="<u4").view(np.int8).reshape(h, w, c)


def words_to_fp16(words, h, w, c):
    f = np.asarray(words, dtype="<u4").view(np.float32).reshape(h, w, c)
    return f.astype(np.float16)


def run_model(w, h, seed=0, zero=False, plan_path=DEFAULT_PLAN, wgsl_path=DEFAULT_WGSL,
              weights_path=DEFAULT_WEIGHTS, bias_path=DEFAULT_BIAS, quiet=False):
    import wgpu

    plan = json.load(open(plan_path))
    wb_words = np.fromfile(weights_path, dtype="<u4")
    bb_words = np.fromfile(bias_path, dtype="<u4")
    assert wb_words.size == plan["weights"]["words"], (wb_words.size, plan["weights"])
    assert bb_words.size == plan["bias"]["words"], (bb_words.size, plan["bias"])

    adapter = wgpu.gpu.request_adapter_sync(power_preference="low-power")
    if adapter is None:
        raise SystemExit("no wgpu adapter")
    device = adapter.request_device_sync()
    source = open(wgsl_path, encoding="utf-8").read()
    module = device.create_shader_module(code=source, label="fsr4_wgsl")

    SH = wgpu.ShaderStage.COMPUTE
    BU = wgpu.BufferUsage
    bgl = device.create_bind_group_layout(entries=[
        {"binding": 0, "visibility": SH, "buffer": {"type": "uniform"}},
        {"binding": 1, "visibility": SH, "buffer": {"type": "read-only-storage"}},
        {"binding": 2, "visibility": SH, "buffer": {"type": "read-only-storage"}},
        {"binding": 3, "visibility": SH, "buffer": {"type": "read-only-storage"}},
        {"binding": 4, "visibility": SH, "buffer": {"type": "read-only-storage"}},
        {"binding": 5, "visibility": SH, "buffer": {"type": "storage"}},
    ])
    pl = device.create_pipeline_layout(bind_group_layouts=[bgl])
    pipelines = {
        name: device.create_compute_pipeline(
            layout=pl, compute={"module": module, "entry_point": name}, label=name)
        for name in KERNELS
    }

    def make_buf(arr, usage):
        n = max(4, arr.nbytes)
        n = (n + 3) & ~3
        b = device.create_buffer(size=n, usage=usage)
        if arr is not None and n > 0:
            device.queue.write_buffer(b, 0, np.ascontiguousarray(arr).tobytes())
        return b

    stor = BU.STORAGE | BU.COPY_SRC | BU.COPY_DST
    wbuf = make_buf(wb_words, stor)
    bbuf = make_buf(bb_words, stor)
    zero_buf = make_buf(np.zeros(1, dtype="<u4"), stor)
    ubuf = device.create_buffer(size=128, usage=BU.UNIFORM | BU.COPY_DST)

    # input: (H, W, 8) f32 words, channel 7 zero
    x = make_input(w, h, seed, zero)
    x8 = np.zeros((h, w, 8), dtype="<f4")
    x8[:, :, :7] = x.astype(np.float32)
    xbuf = make_buf(x8.view("<u4").reshape(-1), stor)

    bufs = {"input": xbuf}
    results = {}
    scales_out = {}
    timings = {}
    final_by_pass = {p["pass"]: p["final_node"] for p in plan["passes"]}
    nodes = plan["nodes"]

    for node in nodes:
        t0 = time.time()
        nid = node["id"]
        k = node["kind"]
        in_ref = node["in_ref"]
        aux_ref = node["aux_ref"]
        inb = xbuf if in_ref == "input" else bufs[in_ref]
        nout = out_words(node, w, h)
        outb = device.create_buffer(size=nout * 4, usage=stor)
        auxb = zero_buf if aux_ref is None else bufs[aux_ref]
        cfg = cfg_bytes(node, w, h)
        device.queue.write_buffer(ubuf, 0, cfg)
        bg = device.create_bind_group(layout=bgl, entries=[
            {"binding": 0, "resource": {"buffer": ubuf}},
            {"binding": 1, "resource": {"buffer": wbuf}},
            {"binding": 2, "resource": {"buffer": bbuf}},
            {"binding": 3, "resource": {"buffer": inb}},
            {"binding": 4, "resource": {"buffer": auxb}},
            {"binding": 5, "resource": {"buffer": outb}},
        ])
        g_out = node["out_grid"]
        wo, ho = w // g_out, h // g_out
        if k == "p0_fp16":
            total = wo * ho * 4
        elif k == "fnb_partial":
            g_in = node["in_grid"]
            total = (w // g_in) * (h // g_in) * (node["cin"] // 4)
        else:
            total = wo * ho * (node["cout"] // 4)
        groups = (total + 63) // 64
        enc = device.create_command_encoder()
        cpass = enc.begin_compute_pass()
        cpass.set_pipeline(pipelines[PIPE[k]])
        cpass.set_bind_group(0, bg)
        cpass.dispatch_workgroups(groups, 1, 1)
        cpass.end()
        device.queue.submit([enc.finish()])
        data = device.queue.read_buffer(outb, 0, nout * 4)
        words = np.frombuffer(data, dtype="<u4").copy()
        bufs[nid] = outb
        timings[k] = timings.get(k, 0.0) + (time.time() - t0)
        # full readback tensor only needed for pass finals (and debugging); keep words cheaply
        if nid in final_by_pass.values():
            pi = next(p for p in plan["passes"] if p["final_node"] == nid)
            if pi["dtype"] == "float16":
                arr = words_to_fp16(words, ho, wo, node["cout"])
                key = f"pass{pi['pass']:02d}"
                results[key] = arr
                if pi["pass"] == 13:
                    results["output"] = arr
            else:
                arr = words_to_int8(words, ho, wo, node["cout"])
                key = f"pass{pi['pass']:02d}"
                results[key] = arr
                scales_out[f"{key}_scales"] = np.asarray(pi["scales"], dtype=np.float32)
        if not quiet:
            print(f"node {nid:2d} p{node['pass_index']:02d} {k:11s} {wo}x{ho}x{node['cout']:3d} "
                  f"groups={groups:5d} {time.time()-t0:.2f}s", flush=True)

    meta = {
        "schema": "fsr4-wgsl-npz/1",
        "model": plan["model"],
        "model_variant": plan["model_variant"],
        "resolution": plan.get("resolution"),
        "input_shape_whc": [w, h, 7],
        "input_kind": "zero" if zero else "uniform[-1,1]",
        "seed": seed,
        "passes": [],
        "notes": [
            "produced by tools/fsr4/wgsl_run.py via wgpu-py (lavapipe)",
            "pass tensors are NPZ arrays in logical NHWC layout",
        ],
    }
    for p in plan["passes"]:
        key = f"pass{p['pass']:02d}"
        arr = results[key]
        meta["passes"].append({
            "pass": p["pass"], "op": p["op"], "dtype": p["dtype"],
            "shape_whc": list(arr.shape), "scales": p["scales"],
            "min": int(arr.min()), "max": int(arr.max()),
        })
    return results, scales_out, meta, timings


def save_npz(path, w, h, seed, zero, results, scales_out, meta):
    out = {"input": make_input(w, h, seed, zero), "meta": np.array(json.dumps(meta))}
    out.update(results)
    out.update(scales_out)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    np.savez_compressed(path, **out)
    return os.path.getsize(path)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--w", type=int, default=64, help="logical width of the output image (multiple of 8)")
    ap.add_argument("--h", type=int, default=40, help="logical height of the output image (multiple of 8)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--zero-input", action="store_true")
    ap.add_argument("--plan", default=DEFAULT_PLAN)
    ap.add_argument("--wgsl", default=DEFAULT_WGSL)
    ap.add_argument("--weights", default=DEFAULT_WEIGHTS)
    ap.add_argument("--bias", default=DEFAULT_BIAS)
    ap.add_argument("--out", default=None, help="output NPZ (default tools/fsr4/tests/fsr4_wgsl_<w>x<h>.npz)")
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args(argv)
    if a.w % 8 or a.h % 8:
        ap.error("W and H must be multiples of 8")
    t0 = time.time()
    results, scales_out, meta, timings = run_model(
        a.w, a.h, seed=a.seed, zero=a.zero_input, plan_path=a.plan, wgsl_path=a.wgsl,
        weights_path=a.weights, bias_path=a.bias, quiet=a.quiet)
    out = a.out or os.path.join(HERE, "tests", f"fsr4_wgsl_{a.w}x{a.h}.npz")
    size = save_npz(out, a.w, a.h, a.seed, a.zero_input, results, scales_out, meta)
    print(f"wrote {out} ({size} bytes), total {time.time()-t0:.2f}s; per-kind GPU time: "
          + ", ".join(f"{k}={v:.2f}s" for k, v in timings.items()))
    y = results["output"].astype(np.float32)
    print("output", y.shape, y.dtype, "min", float(y.min()), "max", float(y.max()), "mean", float(y.mean()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
