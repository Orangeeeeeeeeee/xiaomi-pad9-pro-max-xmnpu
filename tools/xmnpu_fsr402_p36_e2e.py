#!/usr/bin/env python3
"""FSR4 4.0.2 p3/p6 end-to-end stock+elem graph (kc-conv, task-10).

Passes p3/p6 (`conv2d_k2s2b_quantized_output`): int8 input x -> f16 phase convs
with f16-dequantized i8 weights -> f16 phase tree sum -> f32 epilogue
(sum*in_scale + bias) -> per-channel (two halves) divide by out_scale -> i8.

Graph per row chunk (input x int8 [H,W,C]):
  * dense_s8_f16        x i8 -> xf16 f16 (i8 values are exact in f16)
  * gather row (ky)     dims [H/2,2,W*C], axis=1, K=1 -> [H/2,1,W*C]
  * gather col (kx)     dims [H/2,W/2,2,C], axis=2, K=1 -> [H/2,W/2,1,C]
  * 4x convSplitHW f16  1x1 pad0 C->OC, weight = round_f16(w_i8*w_scale)
                        (phase (ky,kx); logical weight [OC,1,1,C])
  * 3x tile_add_f16     (c00+c01)+(c10+c11) = sum
  * dense_f16_f32       sum f16 -> sum32 f32
  * elem_affine_f32     epi0 = sum32*in_scale + bias32  (ka=in_scale, kb=1)
  * elem_mul_f32        epi1 = epi0*mvec, mvec[c]=f32(1/out_scale_ch)
  * stock_quant_f32_i8  y = RNE+clamp(epi1*1.0)  (scale=1, zp=0)

This matches `xmnpu_fsr402_approx.approx_stride2_i8(..., "primary")`:
  v = f32(f16_tree_sum) * f32(in_scale) + b32
  q = R.rint_s8(v * f32(1/out_scale_channel))
The only expected difference is the stock conv's internal f32 accumulation
order vs `approx.f16_mm` (dot2add-like channel pairs); measured on 64x40/320x240
and recorded in results.json / the note.

Geometry: row_chunks() enforces the empirical constraints:
  * gather outer (= OH*OW for col gather) <= 60000 (dispatch z < 65536)
  * stock conv per-chunk p5+p6 < 0x80000 bytes
  * L = OH*OW*OC divisible by 512 (tile/elem/quant tile width)
64x40 and 320x240 both fit in a single chunk for p3 and p6; full-HD needs
row chunks (p3 22 rows, p6 ~? rows; not exercised here).

Device: adb SERIAL, push plan + hex input files + elem_<hash>.elf to
DEV_DIR, run via su -c + flock .devlock with shell timeout 90 (wall measured).

Usage:
  tools/mlvenv/bin/python tools/xmnpu_fsr402_p36_e2e.py --local-only
  tools/mlvenv/bin/python tools/xmnpu_fsr402_p36_e2e.py --verify --shape 64x40
  tools/mlvenv/bin/python tools/xmnpu_fsr402_p36_e2e.py --verify --shape 320x240
"""
import argparse
import json
import os
import subprocess
import sys
import time

import numpy as np

WS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FSR4 = os.path.join(WS, "tools/fsr4")
sys.path[:0] = [FSR4, os.path.join(WS, "tools")]

import fsr4_ref as R
import xmnpu_fsr402_approx as AP
import xmnpu_graph_compiler as GC

MODEL_PATH = os.path.join(FSR4, "model.json")
ADB = os.environ.get("ADB", "/usr/bin/adb")
SERIAL = os.environ.get("SERIAL", "192.168.233.158:5555")
RUNNER = os.path.join(WS, "tools/npu/out/xmnpu_kgraph_run")
DEV_DIR = "/data/local/tmp/fsr4_npu/xmnpu/fsr402_p36e2e"
DEV_LOCK = "/data/local/tmp/fsr4_npu/.devlock"
ART_DIR = os.path.join(WS, "artifacts/xmnpu/fsr402_p36e2e")
TMP = "/tmp/xmnpu_fsr402_p36_e2e"

MAX_OUTER = 60000
MAX_CONV_SUM = 0x80000

ELFS = [
    ("xmnpu_kgraph_run", RUNNER),
    ("convSplitHW.elf", os.path.join(WS, "artifacts/xmnpu/conv_raw/conv_16x16_c16_oc16_3x3_f16.elf")),
    ("elf30_gatherFloat.elf", os.path.join(WS, "artifacts/mac-analysis/kernels/elf30_gatherFloat.elf")),
    ("demo_add_f16_add.elf", os.path.join(WS, "artifacts/xmnpu/tile/elfs/demo_add_f16_add.elf")),
    ("dense_cvt.elf", os.path.join(WS, "artifacts/xmnpu/kernels/dense_cvt.elf")),
    ("quant.elf", os.path.join(WS, "artifacts/xmnpu/quantraw/quant.elf")),
]

SHAPES = {
    "64x40": dict(
        npz=os.path.join(FSR4, "tests/fsr4_ref_64x40_seed0.npz"),
        inp={3: "pass02", 6: "pass05"},
        exact={3: "pass03", 6: "pass06"},
    ),
    "320x240": dict(
        npz=os.path.join(FSR4, "tests/fsr4_ref_320x240_seed7.npz"),
        inp={3: "pass02", 6: "pass05"},
        exact={3: "pass03", 6: "pass06"},
    ),
}

_MODEL = None


def model_passes():
    global _MODEL
    if _MODEL is None:
        _MODEL = {p["pass_index"]: p for p in json.load(open(MODEL_PATH))["passes"]}
    return _MODEL


def align(v, a):
    return ((int(v) + a - 1) // a) * a


def pass_params(pidx):
    p = model_passes()[pidx]
    layer = p["layers"][0]
    w_i8 = R.load_conv_weight(layer["weights"], FSR4)  # (OC,2,2,C)
    OC, _, _, C = w_i8.shape
    w16 = (w_i8.astype(np.float32) * np.float32(layer["weights"]["scale"])).astype(np.float16)
    bias32 = np.asarray(R.load_bias(layer, FSR4), dtype=np.float32)
    in_scale = np.float32(layer["in_scale"])
    scalars = p.get("scalars") or {}
    inv = np.empty(OC, dtype=np.float32)
    if layer.get("out_scale") is not None:
        inv[:] = np.float32(1.0 / float(layer["out_scale"]))
        out_scales = [float(layer["out_scale"])] * OC
    elif "quantOutputScale0" in scalars:
        s0 = float(scalars["quantOutputScale0"])
        s1 = float(scalars["quantOutputScale1"])
        half = OC // 2
        inv[:half] = np.float32(1.0 / s0)
        inv[half:] = np.float32(1.0 / s1)
        out_scales = [s0] * half + [s1] * (OC - half)
    else:
        raise SystemExit("pass %d has no output scale" % pidx)
    return dict(
        p=p, w_i8=w_i8, w16=w16, bias32=bias32, in_scale=in_scale,
        inv=inv, out_scales=out_scales, C=C, OC=OC,
        w_scale=float(layer["weights"]["scale"]),
    )


def conv_size_sum(rows, W, C, OC):
    OH, OW = rows // 2, W // 2
    p5 = OH * C * align(OW, 16) * 2
    p6 = OH * align(OW * OC * 2, 512)
    return p5 + p6


def row_chunks(H, W, C, OC):
    def ok(rows):
        if rows < 2 or rows % 2:
            return False
        OH, OW = rows // 2, W // 2
        if OH * OW > MAX_OUTER:
            return False
        if conv_size_sum(rows, W, C, OC) >= MAX_CONV_SUM:
            return False
        if (OH * OW * OC) % 512:
            return False
        return True

    if ok(H):
        return [(0, H)]
    rows = H - (H % 2)
    while rows >= 2 and not ok(rows):
        rows -= 2
    if rows < 2:
        raise SystemExit("row_chunks: no safe chunk for H=%d W=%d C=%d OC=%d" % (H, W, C, OC))
    out, r0 = [], 0
    while r0 < H:
        r1 = min(H, r0 + rows)
        if not ok(r1 - r0):
            raise SystemExit("row_chunks: bad tail H=%d W=%d r0=%d r1=%d" % (H, W, r0, r1))
        out.append((r0, r1))
        r0 = r1
    return out


def _idx_hex(arr):
    return np.asarray(arr, dtype="<i4").tobytes().hex()


def build_ir(x, pidx, params=None, chunk_override=None):
    if params is None:
        params = pass_params(pidx)
    x = np.ascontiguousarray(np.asarray(x, dtype=np.int8))
    H, W, C = x.shape
    if C != params["C"]:
        raise SystemExit("input C=%d != pass C=%d" % (C, params["C"]))
    OC = params["OC"]
    w16 = params["w16"]
    b32 = params["bias32"]
    inv = params["inv"]
    in_scale = params["in_scale"]
    chunks = chunk_override if chunk_override is not None else row_chunks(H, W, C, OC)
    nch = len(chunks)
    inputs, nodes, outputs, meta = [], [], [], []

    for ci, (r0, r1) in enumerate(chunks):
        pfx = "" if nch == 1 else "c%d_" % ci
        Hc = r1 - r0
        OH, OW = Hc // 2, W // 2
        L = OH * OW * OC
        if L % 512:
            raise SystemExit("chunk L=%d not divisible by 512" % L)
        xc = x[r0:r1]
        bias_v = np.ascontiguousarray(np.tile(b32, OH * OW).astype("<f4"))
        mvec = np.ascontiguousarray(np.tile(inv, OH * OW).astype("<f4"))
        inputs += [
            {"name": pfx + "x", "bytes": xc.nbytes, "init": "hex:" + xc.tobytes().hex()},
            {"name": pfx + "bias32", "bytes": bias_v.nbytes, "init": "hex:" + bias_v.tobytes().hex()},
            {"name": pfx + "mvec", "bytes": mvec.nbytes, "init": "hex:" + mvec.tobytes().hex()},
        ]
        nodes.append({"op": "dense_s8_f16", "in": [pfx + "x"], "out": pfx + "xf16",
                      "len": Hc * W * C})
        for ky in range(2):
            nodes.append({"op": "gather", "in": [pfx + "xf16"], "out": pfx + "row%d" % ky,
                          "dims": [OH, 2, W * C], "axis": 1, "K": 1, "dtype": "f16",
                          "idx_hex": _idx_hex([ky])})
        for ky in range(2):
            for kx in range(2):
                nodes.append({"op": "gather", "in": [pfx + "row%d" % ky],
                              "out": pfx + "ph%d%d" % (ky, kx),
                              "dims": [OH, OW, 2, C], "axis": 2, "K": 1, "dtype": "f16",
                              "idx_hex": _idx_hex([kx])})
        for ky in range(2):
            for kx in range(2):
                wp = np.ascontiguousarray(w16[:, ky, kx, :].reshape(OC, 1, 1, C))
                nodes.append({"op": "conv", "in": [pfx + "ph%d%d" % (ky, kx)],
                              "out": pfx + "c%d%d" % (ky, kx),
                              "H": OH, "W": OW, "C": C, "OC": OC,
                              "KH": 1, "KW": 1, "pad": 0, "dtype": "f16",
                              "w_hex": wp.tobytes().hex()})
        nodes += [
            {"op": "tile_add_f16", "in": [pfx + "c00", pfx + "c01"], "out": pfx + "s0", "len": L},
            {"op": "tile_add_f16", "in": [pfx + "c10", pfx + "c11"], "out": pfx + "s1", "len": L},
            {"op": "tile_add_f16", "in": [pfx + "s0", pfx + "s1"], "out": pfx + "sum", "len": L},
            {"op": "dense_f16_f32", "in": [pfx + "sum"], "out": pfx + "sum32", "len": L},
            {"op": "elem_affine_f32", "a": pfx + "sum32", "b": pfx + "bias32",
             "out": pfx + "epi0", "len": L,
             "ka": float(in_scale), "kb": 1.0, "bias": 0.0,
             "lo": float("-inf"), "hi": float("inf")},
            {"op": "elem_mul_f32", "a": pfx + "epi0", "b": pfx + "mvec",
             "out": pfx + "epi1", "len": L,
             "bias": 0.0, "lo": float("-inf"), "hi": float("inf")},
            {"op": "stock_quant_f32_i8", "in": [pfx + "epi1"], "out": pfx + "y",
             "len": L, "scale": 1.0, "zp": 0, "scale_dtype": "f32"},
        ]
        outputs.append(pfx + "y")
        meta.append(dict(
            index=ci, r0=r0, r1=r1, pfx=pfx, H2=OH, W2=OW, C=C, OC=OC, L=L,
            x=pfx + "x", xf16=pfx + "xf16", y=pfx + "y",
            sum=pfx + "sum", sum32=pfx + "sum32",
            epi0=pfx + "epi0", epi1=pfx + "epi1",
            phase_out={(ky, kx): pfx + "c%d%d" % (ky, kx)
                       for ky in range(2) for kx in range(2)},
        ))
    ir = {"inputs": inputs, "nodes": nodes, "outputs": outputs}
    return ir, meta


def _slice_i8(buf, shape):
    n = int(np.prod(shape))
    raw = buf if isinstance(buf, (bytes, bytearray)) else buf[:n].tobytes()
    return np.frombuffer(raw[:n], dtype=np.int8).reshape(shape)


def _combine(store, chunks, key, kind="i8"):
    parts = []
    for ch in chunks:
        nm = ch.get(key)
        if nm is None or nm not in store:
            return None
        shp = (ch["H2"], ch["W2"], ch["OC"])
        if kind == "i8":
            parts.append(_slice_i8(store[nm], shp))
        else:
            n = int(np.prod(shp))
            raw = store[nm][:n * 2].tobytes()
            parts.append(np.frombuffer(raw, dtype="<f2").reshape(shp))
    if not parts:
        return None
    return parts[0] if len(parts) == 1 else np.concatenate(parts, axis=0)


def metrics_int8(got, ref):
    return AP.metrics_int8(got, ref, compact=False)


def metrics_f16(got, ref):
    return AP.metrics_f16(got, ref, compact=False)


def evaluate_local(shape_name, pidx, diag=False):
    S = SHAPES[shape_name]
    z = np.load(S["npz"])
    x = z[S["inp"][pidx]].astype(np.int8)
    exact = z[S["exact"][pidx]].astype(np.int8)
    params = pass_params(pidx)
    ir, chunks = build_ir(x, pidx, params)
    t0 = time.time()
    comp = GC.compile_graph(ir)
    t_comp = time.time() - t0
    t0 = time.time()
    env = GC.interpret(ir, comp)
    t_int = time.time() - t0
    got = _combine(env, chunks, "y")
    t0 = time.time()
    pri = AP.approx_stride2_i8(x, params["p"], FSR4, "primary")[0]
    t_ap = time.time() - t0
    if got.shape != exact.shape:
        raise SystemExit("shape mismatch %s vs %s" % (got.shape, exact.shape))
    res = {
        "shape": shape_name,
        "pass": "p%d" % pidx,
        "input_shape": list(x.shape),
        "output_shape": list(got.shape),
        "in_scale": float(params["in_scale"]),
        "w_scale": params["w_scale"],
        "out_scales": params["out_scales"],
        "chunks": [dict(r0=ch["r0"], r1=ch["r1"], L=ch["L"]) for ch in chunks],
        "n_chunks": len(chunks),
        "elem_elf": comp.get("elem_elf"),
        "elem_kernels": sorted(comp.get("elem_configs", {}).keys()),
        "counts": {
            "nodes": len(comp["nodes"]), "bufs": len(comp["bufs"]),
            "edges": len(comp["edges"]),
        },
        "compile_s": round(t_comp, 3),
        "interpret_s": round(t_int, 3),
        "approx_s": round(t_ap, 3),
        "host": {"primary_vs_exact": metrics_int8(pri, exact)},
        "local": {
            "y_vs_primary": metrics_int8(got, pri),
            "y_vs_exact": metrics_int8(got, exact),
        },
    }
    if diag:
        # phase conv outputs vs AP primary f16_mm phase outputs
        ph_ref = {}
        p = params["p"]
        layer = p["layers"][0]
        x16 = x.astype(np.float16)
        H, W, C = x.shape
        OC = params["OC"]
        H2, W2 = H // 2, W // 2
        for ky in range(2):
            for kx in range(2):
                xs = x16[ky::2, kx::2, :].reshape(-1, C)
                wmat = params["w16"][:, ky, kx, :].T  # (C,OC)
                ph_ref[(ky, kx)] = AP.f16_mm(xs, wmat, "primary").reshape(H2, W2, OC)
        res["local"]["phases"] = {}
        if len(chunks) == 1:
            ch0 = chunks[0]
            for (ky, kx), refp in ph_ref.items():
                nm = ch0["phase_out"][(ky, kx)]
                gotp = np.frombuffer(env[nm].tobytes()[:ch0["L"] * 2], dtype="<f2").reshape(
                    ch0["H2"], ch0["W2"], ch0["OC"])
                m = metrics_f16(gotp, refp)
                res["local"]["phases"]["ph%d%d_vs_primary" % (ky, kx)] = m
    return ir, chunks, comp, env, got, res, pri, exact, x, params


def adb(*args, check=True):
    r = subprocess.run([ADB, "-s", SERIAL, *args], capture_output=True, text=True)
    if check and r.returncode != 0:
        print("ADB FAIL", args, r.stdout[-400:], r.stderr[-400:])
    return r


def elfs_ok():
    for name, path in ELFS:
        if not os.path.exists(path):
            raise SystemExit("missing ELF/runner: %s" % path)


def emit_in_files(comp, d):
    os.makedirs(d, exist_ok=True)
    out = []
    for name, b in comp["bufs"].items():
        init = b["init"]
        if not init.startswith("hex:"):
            continue
        raw = bytes.fromhex(init[4:])
        size = b["size"]
        if len(raw) > size:
            raise SystemExit("hex buffer %s raw %d > size %d" % (name, len(raw), size))
        pth = os.path.join(d, name + ".bin")
        with open(pth, "wb") as f:
            f.write(raw + b"\x00" * (size - len(raw)))
        out.append((name, pth))
    return out


def push_base_elfs():
    r = adb("shell", "mkdir -p " + DEV_DIR, check=False)
    for name, path in ELFS:
        adb("push", path, DEV_DIR + "/" + name)
    print("[push] base runner+ELFs -> %s" % DEV_DIR)


def push_elem_elf(comp):
    if not comp.get("elem_elf"):
        return
    local_dir = os.path.join(TMP, "elfs")
    wr = GC.write_elem_elf(comp, local_dir)
    if wr is None:
        return
    path, data = wr
    adb("push", path, DEV_DIR + "/" + comp["elem_elf"])
    print("[push] %s (%d B)" % (comp["elem_elf"], len(data)))


def run_device(shape_name, pidx, ir, chunks, comp, env, got_local, diag, outdir):
    params = pass_params(pidx)
    pri = AP.approx_stride2_i8(np.load(SHAPES[shape_name]["npz"])[SHAPES[shape_name]["inp"][pidx]].astype(np.int8),
                               params["p"], FSR4, "primary")[0]
    exact = np.load(SHAPES[shape_name]["npz"])[SHAPES[shape_name]["exact"][pidx]].astype(np.int8)
    tag = "%s_p%d" % (shape_name, pidx)
    d = os.path.join(TMP, tag)
    os.makedirs(d, exist_ok=True)
    write_plan = os.path.join(d, "plan.xkg")
    with open(write_plan, "w") as f:
        f.write(comp["plan"])
    infiles = emit_in_files(comp, d)
    rem = DEV_DIR + "/" + tag
    adb("shell", "mkdir -p " + rem, check=False)
    adb("push", write_plan, rem + "/plan.xkg")
    args = []
    for n, p in infiles:
        adb("push", p, rem + "/" + n + ".bin")
        args += ["--in-file", "%s:%s.bin" % (n, n)]
    outputs = list(ir["outputs"])
    for n in outputs:
        args += ["--out-file", "%s:out_%s.bin" % (n, n)]
    t0 = time.time()
    sh = ('su -c "{ flock -x 0; cd %s && LD_LIBRARY_PATH=/data/local/tmp/fsr4_npu:/vendor/lib64:/system/lib64 '
          'timeout 90 ../xmnpu_kgraph_run --plan plan.xkg --elf-dir .. %s; } 0< %s"'
          % (rem, " ".join(args), DEV_LOCK))
    r = adb("shell", sh, check=False)
    wall = time.time() - t0
    log = [l for l in (r.stdout + r.stderr).splitlines() if l.strip()]
    os.makedirs(outdir, exist_ok=True)
    with open(os.path.join(outdir, "device_%s.log" % tag), "w") as f:
        f.write("\n".join(log) + "\n")
    dumped = {}
    for n in outputs:
        pth = os.path.join(d, "out_%s.bin" % n)
        if os.path.exists(pth):
            os.remove(pth)
        adb("pull", rem + "/out_%s.bin" % n, pth, check=False)
        if os.path.exists(pth):
            dumped[n] = open(pth, "rb").read()
    launch_lines = [l for l in log if "LaunchGraphAsync" in l or "GraphExec" in l]
    launch = launch_lines[0] if launch_lines else None
    res = {
        "rc": r.returncode,
        "wall_s": round(wall, 3),
        "device_files": rem,
        "n_in_files": len(infiles),
        "outputs": sorted(dumped.keys()),
        "output_missing": [n for n in outputs if n not in dumped],
        "launch_lines": launch_lines,
        "log_tail": log[-20:],
        "metrics": {},
    }
    g = _combine(dumped, chunks, "y")
    if g is not None:
        res["metrics"]["y_vs_exact"] = metrics_int8(g, exact)
        res["metrics"]["y_vs_primary"] = metrics_int8(g, pri)
        res["metrics"]["y_vs_local"] = metrics_int8(g, got_local)
    with open(os.path.join(outdir, "plan_%s.xkg" % tag), "w") as f:
        f.write(comp["plan"])
    return res


def _print_metrics(prefix, m):
    if "mismatch" in m:
        print("  %s mismatch=%d/%d (%.3f%%) max=%d mae=%.5f" % (
            prefix, m["mismatch"], m["elements"], m.get("mismatch_pct", 0.0),
            m.get("max_abs_lsb", 0), m.get("mae_lsb", 0.0)))
    else:
        print("  %s %s" % (prefix, m))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--local-only", action="store_true")
    ap.add_argument("--verify", action="store_true", help="run on device via adb")
    ap.add_argument("--shape", default="64x40", choices=["64x40", "320x240", "both"])
    ap.add_argument("--pass", dest="pass_sel", default="both", choices=["p3", "p6", "both"])
    ap.add_argument("--diag", action="store_true")
    ap.add_argument("--out", default=os.path.join(ART_DIR, "results.json"))
    a = ap.parse_args(argv)
    elfs_ok()
    shapes = ["64x40", "320x240"] if a.shape == "both" else [a.shape]
    plist = [3, 6] if a.pass_sel == "both" else [int(a.pass_sel[1:])]
    all_res = {}
    if os.path.exists(a.out):
        try:
            all_res = json.load(open(a.out))
        except Exception:
            all_res = {}
    pushed = False
    for sn in shapes:
        for pidx in plist:
            tag = "%s_p%d" % (sn, pidx)
            print("== %s p%d ==" % (sn, pidx))
            ir, chunks, comp, env, got, res, pri, exact, x, params = evaluate_local(sn, pidx, diag=a.diag)
            print("  chunks=%s L=%d C=%d OC=%d in_scale=%.10g" % (
                [(ch["r0"], ch["r1"]) for ch in chunks], chunks[0]["L"], params["C"], params["OC"],
                float(params["in_scale"])))
            print("  compile=%.3fs interpret=%.3fs approx=%.3fs nodes=%d bufs=%d edges=%d elem_elf=%s" % (
                res["compile_s"], res["interpret_s"], res["approx_s"], res["counts"]["nodes"],
                res["counts"]["bufs"], res["counts"]["edges"], res["elem_elf"]))
            _print_metrics("host primary_vs_exact", res["host"]["primary_vs_exact"])
            _print_metrics("local y_vs_primary", res["local"]["y_vs_primary"])
            _print_metrics("local y_vs_exact", res["local"]["y_vs_exact"])
            if a.diag and "phases" in res["local"]:
                for k, v in res["local"]["phases"].items():
                    print("  local %-24s maxabs=%.6g bitmis=%s" % (k, v.get("max_abs", 0), v.get("value_mismatch", v.get("bit_mismatch"))))
            if a.verify and not a.local_only:
                if not pushed:
                    push_base_elfs()
                    pushed = True
                push_elem_elf(comp)
                res["device"] = run_device(sn, pidx, ir, chunks, comp, env, got, a.diag, ART_DIR)
                dv = res["device"]
                print("  device rc=%d wall=%.2fs in_files=%d outputs=%s" % (
                    dv["rc"], dv["wall_s"], dv["n_in_files"], dv["outputs"]))
                if dv.get("launch_lines"):
                    print("  launch:", dv["launch_lines"][0][:240])
                for k, v in dv["metrics"].items():
                    _print_metrics("device " + k, v)
            all_res[tag] = res
            os.makedirs(os.path.dirname(a.out), exist_ok=True)
            with open(a.out, "w") as f:
                json.dump(all_res, f, indent=1)
            print("  saved", a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
