#!/usr/bin/env python3
"""FSR4 4.0.2 p0 end-to-end stock-kernel graph test (kc-conv, task-7).

Graph per row chunk (input x f16 [H,W,7]):
  x -> gather (channel pad 7->16) -> 2 row gathers -> 4 col gathers
    -> 4 x convSplitHW f16 1x1 C=16 OC=16 (2x2 stride-2 phases)
    -> 3 x tile_add_f16 tree sum ((p00+p01)+(p10+p11)) = sum

Two epilogues on the same prefix:
  * route "f16epi" (pure f16 phase path):
      tile_add_f16(sum, bias16) -> stock_quant_f16_i8 (f32 scale) -> y16
  * route "primary" (matches notes/xmnpu-fsr402-approx.md primary):
      dense_f16_f32(sum) -> tile_add_f32(+bias f32) -> stock_quant_f32_i8 -> y32

Row chunking: two stock kernel limits force chunks.
  * gather: dispatchDim z = outer, 65536 truncation at outer > 65535.
  * convSplitHW (f16 1x1 pad0 C16 OC16): output corrupts when its estimated
    input+output bytes p5+p6 reaches 0x80000 (512 KiB); empirical 2026-12-18
    (e.g. 51x160 sum 522240 OK, 52x160 sum 532480 bad; 40x128 C16->OC32 with
    p6=327680 but p5=163840 sum 491520 OK, so it is the SUM, not output bytes).
The script splits rows into even-height chunks satisfying outer <= 60000 and
conv p5+p6 < 0x80000 (both shapes: 64x40 => 1 chunk, 320x240 => 6 chunks of
40 rows, sum 512000) and puts ALL chunk subgraphs into ONE plan; chunk outputs
are concatenated on the host.  Stride-2 p0 is row-independent, so this is exact.

The script compiles the IR with xmnpu_graph_compiler + its numpy interpreter,
compares both routes with the exact fsr4_ref npz pass00 and approx_p0
("primary"/"f16epi"), and (with --verify) runs one xmnpu_kgraph_run plan on
the device via adb under flock /data/local/tmp/fsr4_npu/.devlock.

Usage:
  tools/mlvenv/bin/python tools/xmnpu_fsr402_p0_e2e.py --local-only
  tools/mlvenv/bin/python tools/xmnpu_fsr402_p0_e2e.py --verify --shape 64x40 --diag
  tools/mlvenv/bin/python tools/xmnpu_fsr402_p0_e2e.py --verify --shape 320x240
  tools/mlvenv/bin/python tools/xmnpu_fsr402_p0_e2e.py --verify --shape both
"""
import argparse
import json
import os
import subprocess
import sys
import time

import numpy as np

WS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FSR4 = os.path.join(WS, "tools", "fsr4")
sys.path.insert(0, os.path.join(WS, "tools"))
sys.path.insert(0, FSR4)
import xmnpu_graph_compiler as GC  # noqa: E402
import xmnpu_fsr402_approx as AP  # noqa: E402
import fsr4_ref as R  # noqa: E402

MODEL = json.load(open(AP.MODEL_PATH))
P0 = MODEL["passes"][0]
OUT_SCALE = float(P0["layers"][0]["out_scale"])
ROUTES = ("f16epi", "primary")
MAX_OUTER = 60000
# Stock convSplitHW (f16 1x1 pad0 Cpad=16 OC=16) corrupts its output once the
# kernel's input+output size estimate (p5 + p6) reaches 0x80000 bytes: probed
# 2026-12-18, 51x160 (261120+261120=522240) clean, 52x160 (...=532480) bad),
# 64x128 C16->OC16 (524288) bad, 64x128 C16->OC8 (p5=262144,p6=131072) clean,
# 40x128 C16->OC32 (p6=327680,p5=163840) clean.  Chunk rows so conv sum stays
# below this limit (and gather outer stays <= MAX_OUTER).
MAX_CONV_SUM = 0x80000


def _align(x, a):
    return (x + a - 1) // a * a


def conv_size_sum(rows, W):
    """p5+p6 for a 1x1 pad0 f16 conv chunk: input [rows,W,16] -> out [rows/2,W/2,16]."""
    p5 = rows * 16 * _align(W, 16) * 2
    p6 = (rows // 2) * _align((W // 2) * 16 * 2, 512)
    return p5 + p6

ADB = os.environ.get("ADB", "/usr/bin/adb")
SERIAL = os.environ.get("SERIAL", "192.168.233.158:5555")
RUNNER = os.path.join(WS, "tools/npu/out/xmnpu_kgraph_run")
DEV_DIR = "/data/local/tmp/fsr4_npu/xmnpu/fsr402_p0e2e"
DEV_LOCK = "/data/local/tmp/fsr4_npu/.devlock"
ART_DIR = os.path.join(WS, "artifacts/xmnpu/fsr402_p0e2e")
TMP = "/tmp/xmnpu_fsr402_p0_e2e"

ELFS = [
    ("xmnpu_kgraph_run", RUNNER, True),
    ("convSplitHW.elf", os.path.join(WS, "artifacts/xmnpu/conv_raw/conv_16x16_c16_oc16_3x3_f16.elf"), False),
    ("elf30_gatherFloat.elf", os.path.join(WS, "artifacts/mac-analysis/kernels/elf30_gatherFloat.elf"), False),
    ("demo_add_f16_add.elf", os.path.join(WS, "artifacts/xmnpu/tile/elfs/demo_add_f16_add.elf"), False),
    ("demo_add_f32_add.elf", os.path.join(WS, "artifacts/xmnpu/tile/elfs/demo_add_f32_add.elf"), False),
    ("dense_cvt.elf", os.path.join(WS, "artifacts/xmnpu/kernels/dense_cvt.elf"), False),
    ("quant.elf", os.path.join(WS, "artifacts/xmnpu/quantraw/quant.elf"), False),
]

SHAPES = {
    "64x40": dict(H=40, W=64, npz=os.path.join(FSR4, "tests/fsr4_ref_64x40_seed0.npz")),
    "320x240": dict(H=240, W=320, npz=os.path.join(FSR4, "tests/fsr4_ref_320x240_seed7.npz")),
}


def adb(*a, check=True):
    r = subprocess.run([ADB, "-s", SERIAL, *a], capture_output=True, text=True)
    if check and r.returncode != 0:
        print("ADB FAIL", a, r.stdout[-400:], r.stderr[-400:])
    return r


def elfs_ok():
    for name, path, _is_runner in ELFS:
        if not os.path.exists(path):
            raise SystemExit("missing ELF/runner: %s" % path)


def push_elfs():
    adb("shell", "mkdir -p " + DEV_DIR, check=False)
    for name, path, is_runner in ELFS:
        adb("push", path, DEV_DIR + "/" + name)
    print("[push] device dir %s (runner + %d ELFs)" % (DEV_DIR, len(ELFS) - 1))


def emit_in_files(c, d):
    out = []
    for name, b in c["bufs"].items():
        init = b["init"]
        if not init.startswith("hex:"):
            continue
        raw = bytes.fromhex(init[4:])
        if len(raw) > b["size"]:
            raise SystemExit("hex buffer %s raw %d > size %d" % (name, len(raw), b["size"]))
        p = os.path.join(d, name + ".bin")
        with open(p, "wb") as f:
            f.write(raw + b"\x00" * (b["size"] - len(raw)))
        out.append((name, p))
    return out


def row_chunks(H, W, limit=MAX_OUTER, conv_limit=MAX_CONV_SUM):
    """Even-height row chunks satisfying gather outer <= limit (dispatch z <= 65535)
    and stock conv p5+p6 < conv_limit (empirical 0x80000 byte bug boundary)."""
    def ok(rows):
        return (rows >= 2 and rows % 2 == 0 and rows * W <= limit
                and conv_size_sum(rows, W) < conv_limit
                and ((rows // 2) * (W // 2) * 16) % 512 == 0)
    if ok(H):
        return [(0, H)]
    rows = H - (H % 2)
    while rows >= 2 and not ok(rows):
        rows -= 2
    if rows < 2:
        raise SystemExit("row_chunks: W=%d has no safe chunk (limit=%d conv=%d)"
                         % (W, limit, conv_limit))
    out, r0 = [], 0
    while r0 < H:
        r1 = min(H, r0 + rows)
        if not ok(r1 - r0):
            raise SystemExit("row_chunks: bad tail split H=%d W=%d r0=%d r1=%d" % (H, W, r0, r1))
        out.append((r0, r1))
        r0 = r1
    return out


def _phase_refs(x, w):
    """Primary phase conv outputs + tree sum (same arithmetic as approx_p0)."""
    H, W, _ = x.shape
    H2, W2 = H // 2, W // 2
    x16 = np.zeros((H, W, 16), dtype=np.float16)
    x16[..., :7] = x.astype(np.float16)
    w16 = np.zeros((16, 2, 2, 16), dtype=np.float16)
    w16[:, :, :, :7] = w.astype(np.float16)
    ph = {}
    for ky in range(2):
        for kx in range(2):
            xs = x16[ky::2, kx::2, :].reshape(-1, 16)
            ph[(ky, kx)] = AP.f16_mm(xs, w16[:, ky, kx, :].T, "primary").reshape(H2, W2, 16)
    s = AP._tree_sum(ph, "primary")
    return ph, s


def build_ir(x, w, b, routes=ROUTES):
    H, W, C = x.shape
    assert C == 7 and H % 2 == 0 and W % 2 == 0
    H2, W2 = H // 2, W // 2
    x = np.ascontiguousarray(x.astype("<f2"))
    b16 = np.asarray(b, dtype=np.float16)
    b32 = np.asarray(b, dtype=np.float32)
    chunks = row_chunks(H, W)
    nch = len(chunks)
    inputs, nodes, outputs = [], [], []
    meta = []

    def idx_hex(arr):
        return np.asarray(arr, dtype="<i4").tobytes().hex()

    for ci, (r0, r1) in enumerate(chunks):
        p = "" if nch == 1 else "c%d_" % ci
        Hc = r1 - r0
        H2c = Hc // 2
        L = H2c * W2 * 16
        if L % 512:
            raise SystemExit("chunk len %d not divisible by 512 (shape %dx%d)" % (L, Hc, W))
        xc = x[r0:r1]
        bias16 = np.tile(b16, H2c * W2).reshape(L)
        bias32 = np.tile(b32, H2c * W2).reshape(L)
        inputs.append({"name": p + "x", "bytes": xc.nbytes, "init": "hex:" + xc.tobytes().hex()})
        if "f16epi" in routes:
            inputs.append({"name": p + "bias16", "bytes": bias16.nbytes,
                           "init": "hex:" + bias16.tobytes().hex()})
        if "primary" in routes:
            inputs.append({"name": p + "bias32", "bytes": bias32.nbytes,
                           "init": "hex:" + bias32.tobytes().hex()})
        # channel pad 7 -> 16 (outer = Hc*W, must be <= 65535)
        pad_idx = list(range(7)) + [0] * 9
        nodes.append({"op": "gather", "in": [p + "x"], "out": p + "xp",
                      "dims": [Hc, W, 7], "axis": 2, "K": 16, "dtype": "f16",
                      "idx_hex": idx_hex(pad_idx)})
        # row gathers: dims [H/2, 2, W*16], axis 1, K=1, idx=ky
        for ky in range(2):
            nodes.append({"op": "gather", "in": [p + "xp"], "out": p + "row%d" % ky,
                          "dims": [H2c, 2, W * 16], "axis": 1, "K": 1,
                          "dtype": "f16", "idx_hex": idx_hex([ky])})
        # col gathers: dims [H/2, W/2, 2, 16], axis 2, K=1, idx=kx
        for ky in range(2):
            for kx in range(2):
                nodes.append({"op": "gather", "in": [p + "row%d" % ky],
                              "out": p + "ph%d%d" % (ky, kx),
                              "dims": [H2c, W2, 2, 16], "axis": 2, "K": 1,
                              "dtype": "f16", "idx_hex": idx_hex([kx])})
        # 4 phase 1x1 f16 convs: weight [OC=16,1,1,C=16], c>=7 zero
        for ky in range(2):
            for kx in range(2):
                wp = np.zeros((16, 1, 1, 16), dtype="<f2")
                wp[:, 0, 0, :7] = w[:, ky, kx, :].astype("<f2")
                nodes.append({"op": "conv", "in": [p + "ph%d%d" % (ky, kx)],
                              "out": p + "c%d%d" % (ky, kx), "H": H2c, "W": W2,
                              "C": 16, "OC": 16, "KH": 1, "KW": 1, "pad": 0,
                              "dtype": "f16", "w_hex": wp.tobytes().hex()})
        nodes += [
            {"op": "tile_add_f16", "in": [p + "c00", p + "c01"], "out": p + "s0", "len": L},
            {"op": "tile_add_f16", "in": [p + "c10", p + "c11"], "out": p + "s1", "len": L},
            {"op": "tile_add_f16", "in": [p + "s0", p + "s1"], "out": p + "sum", "len": L},
        ]
        ch = dict(index=ci, prefix=p, r0=r0, r1=r1, H2=H2c, W2=W2, L=L,
                  x=p + "x", phase_out={(ky, kx): p + "c%d%d" % (ky, kx)
                                         for ky in range(2) for kx in range(2)},
                  sum=p + "sum", xp=p + "xp",
                  row={ky: p + "row%d" % ky for ky in range(2)},
                  ph={(ky, kx): p + "ph%d%d" % (ky, kx)
                      for ky in range(2) for kx in range(2)})
        outputs.append(p + "sum")
        if "f16epi" in routes:
            nodes += [
                {"op": "tile_add_f16", "in": [p + "sum", p + "bias16"], "out": p + "sumb16", "len": L},
                {"op": "stock_quant_f16_i8", "in": [p + "sumb16"], "out": p + "y16",
                 "len": L, "scale": OUT_SCALE, "zp": 0, "scale_dtype": "f32"},
            ]
            ch["sumb16"] = p + "sumb16"
            ch["y16"] = p + "y16"
            outputs.append(p + "y16")
        if "primary" in routes:
            nodes += [
                {"op": "dense_f16_f32", "in": [p + "sum"], "out": p + "sum32", "len": L},
                {"op": "tile_add_f32", "in": [p + "sum32", p + "bias32"], "out": p + "sumb32", "len": L},
                {"op": "stock_quant_f32_i8", "in": [p + "sumb32"], "out": p + "y32",
                 "len": L, "scale": OUT_SCALE, "zp": 0, "scale_dtype": "f32"},
            ]
            ch["sum32"] = p + "sum32"
            ch["sumb32"] = p + "sumb32"
            ch["y32"] = p + "y32"
            outputs.append(p + "y32")
        meta.append(ch)
    ir = {"inputs": inputs, "nodes": nodes, "outputs": list(dict.fromkeys(outputs))}
    return ir, meta


def diag_names(chunks):
    names = []
    for ch in chunks:
        names.append(ch["xp"])
        names += [ch["row"][ky] for ky in range(2)]
        names += [ch["ph"][(ky, kx)] for ky in range(2) for kx in range(2)]
        names += [ch["phase_out"][(ky, kx)] for ky in range(2) for kx in range(2)]
        for k in ("sumb16", "sumb32"):
            if k in ch:
                names.append(ch[k])
    return names


def _slice_i8(buf, shape):
    n = int(np.prod(shape))
    raw = buf if isinstance(buf, (bytes, bytearray)) else buf[:n].tobytes()
    return np.frombuffer(raw[:n], dtype=np.int8).reshape(shape)


def _slice_f16(buf, shape):
    n = int(np.prod(shape))
    raw = buf if isinstance(buf, (bytes, bytearray)) else buf[:n * 2].tobytes()
    return np.frombuffer(raw[:n * 2], dtype="<f2").reshape(shape)


def _combine(store, chunks, key, kind):
    parts = []
    for ch in chunks:
        nm = ch.get(key)
        if nm is None or nm not in store:
            return None
        buf = store[nm]
        shp = (ch["H2"], ch["W2"], 16)
        parts.append(_slice_i8(buf, shp) if kind == "i8" else _slice_f16(buf, shp))
    if not parts:
        return None
    return np.concatenate(parts, axis=0) if len(parts) > 1 else parts[0]


def metrics_pair(got, ref, is_f16=False):
    if is_f16:
        return AP.metrics_f16(got.astype(np.float16), ref.astype(np.float16), compact=False)
    return AP.metrics_int8(got, ref, compact=False)


def evaluate_local(shape_name, routes, diag=False):
    S = SHAPES[shape_name]
    z = np.load(S["npz"])
    x = z["input"].astype(np.float16)
    exact = z["pass00"]
    l0 = P0["layers"][0]
    w = R.load_conv_weight(l0["weights"], FSR4)
    b = R.load_bias(l0, FSR4).astype(np.float32)
    H, W, _ = x.shape
    t0 = time.time()
    p_primary = AP.approx_p0(x, P0, FSR4, "primary")[0]
    p_f16epi = AP.approx_p0(x, P0, FSR4, "f16epi")[0]
    t_ap = time.time() - t0
    ir, chunks = build_ir(x, w, b, routes)
    t0 = time.time()
    comp = GC.compile_graph(ir)
    t_comp = time.time() - t0
    t0 = time.time()
    env = GC.interpret(ir, comp)
    t_int = time.time() - t0
    got = {}
    for k, kind in (("y16", "i8"), ("y32", "i8"), ("sum", "f16")):
        g = _combine(env, chunks, k, kind)
        if g is not None:
            got[k] = g
    ph_ref, sum_ref = _phase_refs(x, w)
    res = {
        "shape": shape_name, "H": H, "W": W,
        "routes": list(routes),
        "len": int(exact.size),
        "chunks": [dict(r0=ch["r0"], r1=ch["r1"], L=ch["L"]) for ch in chunks],
        "compile_s": round(t_comp, 3), "interpret_s": round(t_int, 3),
        "approx_s": round(t_ap, 3),
        "host": {
            "primary_vs_exact": metrics_pair(p_primary, exact),
            "f16epi_vs_exact": metrics_pair(p_f16epi, exact),
            "primary_vs_f16epi": metrics_pair(p_primary, p_f16epi),
            "sum_vs_primary_ref": metrics_pair(got["sum"], sum_ref, is_f16=True),
        },
        "local": {},
    }
    for k in ("y16", "y32"):
        if k not in got:
            continue
        res["local"][k + "_vs_exact"] = metrics_pair(got[k], exact)
        res["local"][k + "_vs_primary"] = metrics_pair(got[k], p_primary)
        res["local"][k + "_vs_f16epi"] = metrics_pair(got[k], p_f16epi)
    res["local"]["primary_vs_exact"] = metrics_pair(p_primary, exact)
    res["local"]["f16epi_vs_exact"] = metrics_pair(p_f16epi, exact)
    if diag:
        res["local"]["phases"] = {}
        for ky in range(2):
            for kx in range(2):
                parts = []
                key = "ph%d%d" % (ky, kx)
                for ch in chunks:
                    buf = env[ch["phase_out"][(ky, kx)]]
                    parts.append(_slice_f16(buf, (ch["H2"], ch["W2"], 16)))
                g = np.concatenate(parts, axis=0) if len(parts) > 1 else parts[0]
                r = ph_ref[(ky, kx)]
                m = metrics_pair(g, r, is_f16=True)
                m.pop("dtype", None)
                res["local"]["phases"][key + "_vs_primary"] = m
    return ir, chunks, comp, env, got, res, ph_ref, sum_ref, x, exact, p_primary, p_f16epi


def run_device(shape_name, ir, chunks, comp, env, got_local, diag, outdir):
    S = SHAPES[shape_name]
    z = np.load(S["npz"])
    x = z["input"].astype(np.float16)
    exact = z["pass00"]
    H, W = S["H"], S["W"]
    d = os.path.join(TMP, shape_name)
    os.makedirs(d, exist_ok=True)
    plan = os.path.join(d, "plan.xkg")
    open(plan, "w").write(comp["plan"])
    infiles = emit_in_files(comp, d)
    rem = DEV_DIR + "/" + shape_name
    adb("shell", "mkdir -p " + rem, check=False)
    adb("push", plan, rem + "/plan.xkg")
    args = []
    for n, p in infiles:
        adb("push", p, rem + "/" + n + ".bin")
        args += ["--in-file", "%s:%s.bin" % (n, n)]
    outputs = list(ir["outputs"])
    if diag:
        outputs += diag_names(chunks)
    outputs = list(dict.fromkeys(outputs))
    for n in outputs:
        args += ["--out-file", "%s:out_%s.bin" % (n, n)]
    t0 = time.time()
    sh = ('su -c "{ flock -x 0; cd %s && LD_LIBRARY_PATH=/data/local/tmp/fsr4_npu:/vendor/lib64:/system/lib64 '
          'timeout 40 ../xmnpu_kgraph_run --plan plan.xkg --elf-dir .. %s; } 0< %s"'
          % (rem, " ".join(args), DEV_LOCK))
    r = adb("shell", sh, check=False)
    wall = time.time() - t0
    log = [l for l in (r.stdout + r.stderr).splitlines() if l.strip()]
    open(os.path.join(d, "device.log"), "w").write("\n".join(log) + "\n")
    dumped = {}
    for n in outputs:
        p = os.path.join(d, "out_%s.bin" % n)
        if os.path.exists(p):
            os.remove(p)
        adb("pull", rem + "/out_%s.bin" % n, p, check=False)
        if os.path.exists(p):
            dumped[n] = open(p, "rb").read()
    launch = None
    for l in log:
        if l.startswith("LaunchGraphAsync"):
            launch = l
            break
    res = {
        "rc": r.returncode,
        "wall_s": round(wall, 3),
        "device_files": rem,
        "outputs": sorted(dumped.keys()),
        "log_tail": log[-18:],
        "launch": launch,
        "metrics": {},
    }
    p_primary = AP.approx_p0(x, P0, FSR4, "primary")[0]
    p_f16epi = AP.approx_p0(x, P0, FSR4, "f16epi")[0]
    g16 = _combine(dumped, chunks, "y16", "i8")
    g32 = _combine(dumped, chunks, "y32", "i8")
    gsum = _combine(dumped, chunks, "sum", "f16")
    if g16 is not None:
        res["metrics"]["y16_vs_exact"] = metrics_pair(g16, exact)
        res["metrics"]["y16_vs_primary"] = metrics_pair(g16, p_primary)
        res["metrics"]["y16_vs_f16epi"] = metrics_pair(g16, p_f16epi)
        res["metrics"]["y16_vs_local"] = metrics_pair(g16, got_local["y16"])
    if g32 is not None:
        res["metrics"]["y32_vs_exact"] = metrics_pair(g32, exact)
        res["metrics"]["y32_vs_primary"] = metrics_pair(g32, p_primary)
        res["metrics"]["y32_vs_f16epi"] = metrics_pair(g32, p_f16epi)
        res["metrics"]["y32_vs_local"] = metrics_pair(g32, got_local["y32"])
    _, sref = _phase_refs(x, R.load_conv_weight(P0["layers"][0]["weights"], FSR4))
    if gsum is not None:
        res["metrics"]["sum_vs_local"] = metrics_pair(gsum, got_local["sum"], is_f16=True)
        res["metrics"]["sum_vs_primary_ref"] = metrics_pair(gsum, sref, is_f16=True)
    if diag:
        res["phases"] = {}
        for ky in range(2):
            for kx in range(2):
                key = "ph%d%d" % (ky, kx)
                vals = {}
                ok = True
                for ch in chunks:
                    nm = ch["phase_out"][(ky, kx)]
                    if nm not in dumped:
                        ok = False
                        break
                    gs = _slice_f16(dumped[nm], (ch["H2"], ch["W2"], 16))
                    ls = _slice_f16(env[nm], (ch["H2"], ch["W2"], 16))
                    vals[nm] = (gs, ls)
                if not ok:
                    continue
                gs_all = np.concatenate([v[0] for v in vals.values()], axis=0)
                ls_all = np.concatenate([v[1] for v in vals.values()], axis=0)
                res["phases"][key + "_vs_local"] = metrics_pair(gs_all, ls_all, is_f16=True)
    os.makedirs(outdir, exist_ok=True)
    open(os.path.join(outdir, "plan_%s.xkg" % shape_name), "w").write(comp["plan"])
    open(os.path.join(outdir, "device_%s.log" % shape_name), "w").write("\n".join(log) + "\n")
    return res


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--local-only", action="store_true")
    ap.add_argument("--verify", action="store_true", help="run device plan via adb")
    ap.add_argument("--shape", default="64x40", choices=["64x40", "320x240", "both"])
    ap.add_argument("--diag", action="store_true", help="dump phase outputs/compare")
    ap.add_argument("--out", default=os.path.join(ART_DIR, "results.json"))
    a = ap.parse_args(argv)
    elfs_ok()
    shapes = ["64x40", "320x240"] if a.shape == "both" else [a.shape]
    if a.verify and not a.local_only:
        push_elfs()
    all_res = {}
    if os.path.exists(a.out):
        try:
            all_res = json.load(open(a.out))
        except Exception:
            all_res = {}
    for sn in shapes:
        print("== shape %s ==" % sn)
        (ir, chunks, comp, env, got, res, ph_ref, sum_ref, x, exact,
         p_pri, p_f16) = evaluate_local(sn, ROUTES, diag=a.diag)
        all_res[sn] = res
        print("  chunks=%s L=%d compile=%.3fs interpret=%.3fs approx=%.3fs" % (
            [(ch["r0"], ch["r1"]) for ch in chunks], res["len"],
            res["compile_s"], res["interpret_s"], res["approx_s"]))
        for k, v in res["local"].items():
            if isinstance(v, dict) and "mismatch" in v:
                print("  local %-18s mismatch=%d/%d (%.3f%%) max=%d mae=%.4f" % (
                    k, v["mismatch"], v["elements"], v["mismatch_pct"], v["max_abs_lsb"], v["mae_lsb"]))
            elif isinstance(v, dict) and "value_mismatch" in v:
                print("  local %-18s mismatch=%d/%d (%.3f%%) maxabs=%.6g bitmis=%s" % (
                    k, v["value_mismatch"], v["elements"], v["value_mismatch_pct"], v["max_abs"],
                    v.get("bit_mismatch")))
        if a.diag:
            for k, v in res["local"].get("phases", {}).items():
                print("  local %-26s maxabs=%.6g bitmis=%s" % (
                    k, v.get("max_abs", 0), v.get("bit_mismatch")))
        print("  plan nodes=%d bufs=%d edges=%d" % (
            len(comp["nodes"]), len(comp["bufs"]), len(comp["edges"])))
        if a.verify:
            res["device"] = run_device(sn, ir, chunks, comp, env, got, a.diag, ART_DIR)
            dv = res["device"]
            print("  device rc=%d wall=%.2fs %s" % (dv["rc"], dv["wall_s"], dv.get("launch")))
            for k, v in dv["metrics"].items():
                if "mismatch" in v:
                    print("  device %-20s mismatch=%d/%d (%.3f%%) max=%d mae=%.4f" % (
                        k, v["mismatch"], v["elements"], v["mismatch_pct"], v["max_abs_lsb"], v["mae_lsb"]))
                else:
                    print("  device %-20s mismatch=%d/%d (%.3f%%) maxabs=%.6g bitmis=%s" % (
                        k, v["value_mismatch"], v["elements"], v["value_mismatch_pct"], v["max_abs"],
                        v.get("bit_mismatch")))
            for k, v in dv.get("phases", {}).items():
                print("  device %-24s mismatch=%d maxabs=%.6g" % (
                    k, v.get("value_mismatch", 0), v.get("max_abs", 0)))
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(all_res, f, indent=1)
    print("saved", a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
