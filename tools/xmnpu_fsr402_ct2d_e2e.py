#!/usr/bin/env python3
"""FSR4 4.0.2 CT2D (p9/p11/p13) offline end-to-end graph tests.

For each pass, the FNB/CNB body is evaluated with fsr4_ref (exact reference
body) and fed as the graph input; the graph implements the 2x2 transposed
convolution + skip add + per-half/per-tensor quant epilogue + interleave:

  body (i8) -> dense_s8_f16 -> conv f16 1x1 (C -> 4*Cout, stacked 4 phases)
            -> gather f16 interleave ([H2,W2,4Cout] -> [2H2,2W2,Cout])
            -> epilogue (p9: per-half scale + bias + skip; p11: + bias + skip;
                         p13: f16 mul by cnbOutputScale + f16 bias)

The 1x1 conv + interleave recipe is the validated B2 path in
notes/xmnpu-stride2-ct2d-design.md (single conv OC=4*cout, followed by one
gather with K=2*W2).  phase_int_f16 is checked separately with unit tests
(phase layout [4][H2][W2][C]); it cannot be fed directly from the conv output
because the graph compiler has no concat/permute op to assemble the 4 phase
planes into one contiguous buffer.

The FNB/CNB body is a reference/placeholder body (exact fsr4_ref), not a
device body implementation.  All results here are offline GC.interpret
results; --verify builds a chunked-column device plan (gather K<=64) and is
ready to run but requires an unlocked, root-enabled device.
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

MODEL_PATH = os.path.join(FSR4, "model.json")
MANIFEST_PATH = os.path.join(WS, "artifacts/xmnpu/fsr402_manifest/fsr402_manifest.json")
MODEL = json.load(open(MODEL_PATH))
PASSES = {p["pass_index"]: p for p in MODEL["passes"]}

ADB = os.environ.get("ADB", "/usr/bin/adb")
SERIAL = os.environ.get("SERIAL", "192.168.233.158:5555")
RUNNER = os.path.join(WS, "tools/npu/out/xmnpu_kgraph_run")
DEV_DIR = "/data/local/tmp/fsr4_npu/xmnpu/fsr402_ct2d"
DEV_LOCK = "/data/local/tmp/fsr4_npu/.devlock"
ART_DIR = os.path.join(WS, "artifacts/xmnpu/fsr402_ct2d_e2e")
TMP = "/tmp/xmnpu_fsr402_ct2d_e2e"
RESULT_PATH = os.path.join(ART_DIR, "results.json")

ELFS = [
    ("xmnpu_kgraph_run", RUNNER, True),
    ("convSplitHW.elf", os.path.join(WS, "artifacts/xmnpu/conv_raw/conv_16x16_c16_oc16_3x3_f16.elf"), False),
    ("elf30_gatherFloat.elf", os.path.join(WS, "artifacts/mac-analysis/kernels/elf30_gatherFloat.elf"), False),
    ("demo_add_f16_add.elf", os.path.join(WS, "artifacts/xmnpu/tile/elfs/demo_add_f16_add.elf"), False),
    ("demo_add_f16_mul.elf", os.path.join(WS, "artifacts/xmnpu/tile/elfs/demo_add_f16_mul.elf"), False),
    ("dense_cvt.elf", os.path.join(WS, "artifacts/xmnpu/kernels/dense_cvt.elf"), False),
    ("quant.elf", os.path.join(WS, "artifacts/xmnpu/quantraw/quant.elf"), False),
]
SHAPES = {
    "64x40": dict(npz=os.path.join(FSR4, "tests/fsr4_ref_64x40_seed0.npz")),
    "320x240": dict(npz=os.path.join(FSR4, "tests/fsr4_ref_320x240_seed7.npz")),
}
SPECIAL = (9, 11, 13)


def _f16(x):
    return np.asarray(x, dtype=np.float16)


def _idx_hex(arr):
    return np.asarray(arr, dtype="<i4").tobytes().hex()


def _hex_bytes(arr):
    return np.ascontiguousarray(arr).tobytes().hex()


def _npz_inputs(p, z):
    ins = []
    for inp in p["inputs"]:
        prod = inp.get("producer")
        if prod is None:
            ins.append(z["input"])
        else:
            ins.append(z["pass%02d" % int(prod)])
    return ins


def body_mid(p, ins, base=FSR4):
    """Exact fsr4_ref FNB/CNB body output (i8) used as the graph input."""
    if p["op"] == "fasternet_block_ct2d_add":
        v, nf, half = R._fnb_body(ins[0], p["layers"][:3], p["scalars"], base)
        q, _ = R._quant_grouped_or_single(v, p["layers"][2], p["scalars"], nf // 2, None)
        return q
    if p["op"] == "convnext_block_ct2d":
        return R.run_cnb(ins[0], p["layers"][:3], base)
    raise ValueError(p["op"])


def _skip_spec(p):
    for inp in p["inputs"]:
        if inp.get("role") == "skip":
            return inp
    return None


def _ct2d_info(p, base=FSR4):
    l3 = p["layers"][3]
    w_i8 = R.load_ct2d_weight(l3["weights"], base)
    ws = np.float32(l3["weights"]["scale"])
    w16 = (w_i8.astype(np.float32) * ws).astype(np.float16)
    b32 = R.load_bias(l3, base).astype(np.float32)
    b16 = b32.astype(np.float16)
    cout = w_i8.shape[0]
    cin = w_i8.shape[3]
    return dict(l3=l3, w_i8=w_i8, w16=w16, ws=ws, b32=b32, b16=b16,
                cout=cout, cin=cin)


def _stack_weight(w16):
    """Stack 4 phases into a 1x1 conv weight [4*Cout,1,1,Cin] (g=py*2+px)."""
    cout = w16.shape[0]
    cin = w16.shape[3]
    w = np.empty((4 * cout, 1, 1, cin), dtype="<f2")
    for py in range(2):
        for px in range(2):
            g = py * 2 + px
            w[g * cout:(g + 1) * cout, 0, 0, :] = w16[:, py, px, :]
    return w


def _interleave_idx(W2, x0=0, Wc=None):
    if Wc is None:
        Wc = W2
    # after slice of Wc columns the buffer is [H2,Wc,4*cout] = [H2,2Wc,2*cout]
    K = 2 * Wc
    idx = np.empty(K, dtype="<i4")
    for j in range(K):
        idx[j] = (j % Wc) * 2 + (j // Wc)
    return idx


def _col_chunks(W2, max_col=32):
    if W2 <= max_col:
        return [(0, W2)]
    out = []
    x = 0
    while x < W2:
        x1 = min(W2, x + max_col)
        out.append((x, x1))
        x = x1
    return out


def build_ct2d_ir(pass_idx, body, skip, base=FSR4, chunked=False, max_col=32):
    """Build the CT2D graph IR.

    Returns (ir, meta).  meta["out_chunks"] lists (x0,x1,name) for each output
    column chunk; combine_outputs() reassembles [2H2,2W2,Cout].
    """
    p = PASSES[pass_idx]
    info = _ct2d_info(p, base)
    w16, cout, cin = info["w16"], info["cout"], info["cin"]
    l3, b32, b16, ws = info["l3"], info["b32"], info["b16"], info["ws"]
    H2, W2, C = body.shape
    assert C == cin, (pass_idx, C, cin)
    is_fnb = p["op"] == "fasternet_block_ct2d_add"
    if is_fnb:
        assert skip is not None and skip.shape == (2 * H2, 2 * W2, cout)
        fnb_scale = np.float32(l3["in_scale"])
        skip_scale = np.float32(_skip_spec(p)["scale"])
    else:
        cnb_scale = np.float32(p["scalars"]["cnbOutputScale"])
        cnb16 = np.float16(cnb_scale)
    L_full = 2 * H2 * 2 * W2 * cout
    chunks = _col_chunks(W2, max_col) if chunked else [(0, W2)]
    inputs, nodes, outs, meta_chunks = [], [], [], []
    inputs.append({"name": "body", "bytes": body.size, "init": "hex:" + body.astype(np.int8).tobytes().hex()})

    # shared prefix: body i8 -> f16, one 1x1 conv producing [H2,W2,4*cout]
    # For chunked plans the column slice is taken BEFORE the conv, so the
    # conv stays within the stock 512 KiB p5+p6 limit and writes chunk-local
    # buffers; otherwise the full co buffer is used.
    single = len(chunks) == 1
    if single:
        L_body = H2 * W2 * C
        nodes.append({"op": "dense_s8_f16", "in": ["body"], "out": "body16", "len": L_body})
        nodes.append({"op": "conv", "in": ["body16"], "out": "co", "H": H2, "W": W2,
                      "C": C, "OC": 4 * cout, "KH": 1, "KW": 1, "pad": 0,
                      "dtype": "f16", "w_hex": _hex_bytes(_stack_weight(w16))})
    if is_fnb:
        fb = np.float32(l3["out_scale"])
        # per-channel bias / inverse scales
        # p9: output halves have two scales; p11: single output scale
        out_scale_meta = l3.get("out_scale")
        if out_scale_meta is not None:
            inv_ch = np.full(cout, np.float32(1.0) / np.float32(out_scale_meta), dtype=np.float32)
            two_half = False
        else:
            s0 = np.float32(p["scalars"]["quantOutputScale0"])
            s1 = np.float32(p["scalars"]["quantOutputScale1"])
            inv_ch = np.empty(cout, dtype=np.float32)
            inv_ch[:cout // 2] = np.float32(1.0) / s0
            inv_ch[cout // 2:] = np.float32(1.0) / s1
            two_half = True
    for ci, (x0, x1) in enumerate(chunks):
        Wc = x1 - x0
        L = 2 * H2 * 2 * Wc * cout
        if L % 512:
            raise SystemExit("CT2D chunk L=%d not divisible by 512 (pass %d x0=%d x1=%d)" % (L, pass_idx, x0, x1))
        tag = "c%d_" % ci if len(chunks) > 1 else ""
        outs_name = tag + "y"
        co_piece = "co"
        if not single:
            # slice body columns (i8), then conv chunk-local [H2,Wc,C]->[H2,Wc,4Cout]
            body_piece = tag + "bodyc"
            nodes.append({"op": "gather", "in": ["body"], "out": body_piece,
                          "dims": [H2, W2, C], "axis": 1, "K": Wc,
                          "dtype": "i8",
                          "idx_hex": _idx_hex(np.arange(x0, x1, dtype="<i4"))})
            L_body_c = H2 * Wc * C
            node = {"op": "dense_s8_f16", "in": [body_piece],
                    "out": tag + "body16", "len": L_body_c}
            nodes.append(node)
            co_piece = tag + "co_c"
            nodes.append({"op": "conv", "in": [tag + "body16"], "out": co_piece,
                          "H": H2, "W": Wc, "C": C, "OC": 4 * cout,
                          "KH": 1, "KW": 1, "pad": 0, "dtype": "f16",
                          "w_hex": _hex_bytes(_stack_weight(w16))})
        # interleave gather: reinterpret [H2,Wc,4cout] = [H2,2Wc,2cout]
        inter = tag + "inter"
        idx = _interleave_idx(Wc)
        nodes.append({"op": "gather", "in": [co_piece], "out": inter,
                      "dims": [H2, 2 * Wc, 2 * cout], "axis": 1, "K": 2 * Wc,
                      "dtype": "f16", "idx_hex": _idx_hex(idx)})
        if is_fnb:
            inter32 = tag + "inter32"
            nodes.append({"op": "dense_f16_f32", "in": [inter], "out": inter32, "len": L})
            # skip slice for this chunk as a graph input
            sk_name = tag + "skip"
            sk = skip[:, 2 * x0:2 * x1, :]
            inputs.append({"name": sk_name, "bytes": sk.size, "init": "hex:" + sk.astype(np.int8).tobytes().hex()})
            sk32 = tag + "skip32"
            nodes.append({"op": "dense_s8_f32", "in": [sk_name], "out": sk32, "len": L})
            bias_name = tag + "bias32"
            bias_rep = np.tile(b32, 2 * H2 * 2 * Wc).astype(np.float32)
            inputs.append({"name": bias_name, "bytes": bias_rep.nbytes, "init": "hex:" + bias_rep.tobytes().hex()})
            t1 = tag + "t1"
            nodes.append({"op": "elem_affine_f32", "in": [inter32], "out": t1, "len": L,
                          "ka": float(fnb_scale), "kb": 0.0, "bias": 0.0,
                          "lo": float("-inf"), "hi": float("inf")})
            t2 = tag + "t2"
            nodes.append({"op": "elem_affine_f32", "in": [t1, bias_name], "out": t2, "len": L,
                          "ka": 1.0, "kb": 1.0, "bias": 0.0,
                          "lo": float("-inf"), "hi": float("inf")})
            v = tag + "v"
            nodes.append({"op": "elem_affine_f32", "in": [t2, sk32], "out": v, "len": L,
                          "ka": 1.0, "kb": float(skip_scale), "bias": 0.0,
                          "lo": float("-inf"), "hi": float("inf")})
            vq = tag + "vq"
            if two_half:
                inv_name = tag + "inv32"
                inv_rep = np.tile(inv_ch, 2 * H2 * 2 * Wc).astype(np.float32)
                inputs.append({"name": inv_name, "bytes": inv_rep.nbytes, "init": "hex:" + inv_rep.tobytes().hex()})
                nodes.append({"op": "elem_mul_f32", "in": [v, inv_name], "out": vq, "len": L,
                              "bias": 0.0, "lo": float("-inf"), "hi": float("inf")})
            else:
                inv_s = float(np.float32(1.0) / np.float32(out_scale_meta))
                nodes.append({"op": "elem_affine_f32", "in": [v], "out": vq, "len": L,
                              "ka": inv_s, "kb": 0.0, "bias": 0.0,
                              "lo": float("-inf"), "hi": float("inf")})
            nodes.append({"op": "stock_quant_f32_i8", "in": [vq], "out": outs_name,
                          "len": L, "scale": 1.0, "zp": 0, "scale_dtype": "f32"})
        else:
            # p13 epilogue (exact fsr4_ref run_cnb_ct2d):
            #   a16 = f16(f32(inter) * cnb_scale)   (f32 multiply, one f16 RNE)
            #   out = f16(a16 + f16(bias))          (true fp16 add)
            # dense_f16_f32 -> elem_affine_f32 (scalar ka=cnb_scale) ->
            # dense_f32_f16 -> tile_add_f16(bias16).
            inter32 = tag + "inter32"
            nodes.append({"op": "dense_f16_f32", "in": [inter], "out": inter32, "len": L})
            scaled = tag + "scaled32"
            nodes.append({"op": "elem_affine_f32", "in": [inter32], "out": scaled, "len": L,
                          "ka": float(cnb_scale), "kb": 0.0, "bias": 0.0,
                          "lo": float("-inf"), "hi": float("inf")})
            a16 = tag + "a16"
            nodes.append({"op": "dense_f32_f16", "in": [scaled], "out": a16, "len": L})
            bname = tag + "bias16"
            b16_rep = np.tile(b16, 2 * H2 * 2 * Wc).astype(np.float16)
            inputs.append({"name": bname, "bytes": b16_rep.nbytes, "init": "hex:" + b16_rep.tobytes().hex()})
            nodes.append({"op": "tile_add_f16", "in": [a16, bname], "out": outs_name, "len": L})
        outs.append(outs_name)
        meta_chunks.append(dict(index=ci, x0=x0, x1=x1, Wc=Wc, L=L,
                                name=outs_name, inter=inter, co=co_piece))
    ir = {"inputs": inputs, "nodes": nodes, "outputs": outs}
    meta = dict(pass_index=pass_idx, H2=H2, W2=W2, C=C, cout=cout,
                chunks=meta_chunks, two_half=bool(is_fnb and two_half),
                nodes=len(nodes), K_max=max(2 * c["Wc"] for c in meta_chunks),
                L_full=L_full)
    return ir, meta


def combine_outputs(env, meta, labels=None):
    """Reassemble CT2D outputs from graph env for the given buffer labels."""
    p = PASSES[meta["pass_index"]]
    is_f16 = p["op"] == "convnext_block_ct2d"
    H2, W2, cout = meta["H2"], meta["W2"], meta["cout"]
    out = np.empty((2 * H2, 2 * W2, cout), dtype=(np.float16 if is_f16 else np.int8))
    for ch in meta["chunks"]:
        name = labels[ch["index"]] if labels is not None else ch["name"]
        raw = env[name][:ch["L"] * (2 if is_f16 else 1)].tobytes()
        arr = np.frombuffer(raw, dtype=("<f2" if is_f16 else "i1")).reshape(2 * H2, 2 * ch["Wc"], cout)
        out[:, 2 * ch["x0"]:2 * ch["x1"], :] = arr
    return out


def phase_unit_test(pass_idx, body, base=FSR4):
    """Validate CT2D phase order and phase_int/deint layout for a small body.

    Requires output W*C <= 2048 (64x40 shapes fit; 320x240 output W*C=2560).
    """
    p = PASSES[pass_idx]
    info = _ct2d_info(p, base)
    w16, cout, cin = info["w16"], info["cout"], info["cin"]
    H2, W2, C = body.shape
    H, W = 2 * H2, 2 * W2
    if W * cout > 2048:
        return dict(skipped="W*C=%d > 2048 phase kernel limit" % (W * cout))
    x16 = body.astype(np.float16)
    xr = x16.astype(np.float32).reshape(-1, C)
    ph = []
    for py in range(2):
        for px in range(2):
            wf = w16[:, py, px, :].astype(np.float32).T  # [Cin,Cout]
            # numpy float32 matmul -> f16 is the GC _conv_ref arithmetic
            y = (xr @ wf).astype(np.float16).reshape(H2, W2, cout)
            ph.append(y)
    phases = np.stack(ph, axis=0)  # [4,H2,W2,cout]
    expected = np.empty((H, W, cout), dtype=np.float16)
    for py in range(2):
        for px in range(2):
            expected[py::2, px::2, :] = phases[py * 2 + px]
    # phase_int_f16: [4,H2,W2,cout] -> [H,W,cout]
    ir_i = {"inputs": [{"name": "ph", "bytes": phases.nbytes, "init": "hex:" + phases.tobytes().hex()}],
            "nodes": [{"op": "phase_int_f16", "in": ["ph"], "out": "y", "H": H, "W": W, "C": cout}],
            "outputs": ["y"]}
    ci = GC.compile_graph(ir_i)
    ei = GC.interpret(ir_i, ci)
    got_i = np.frombuffer(ei["y"][:expected.nbytes].tobytes(), dtype="<f2").reshape(H, W, cout)
    # phase_deint_f16 round trip
    ir_d = {"inputs": [{"name": "x", "bytes": expected.nbytes, "init": "hex:" + expected.tobytes().hex()}],
            "nodes": [{"op": "phase_deint_f16", "in": ["x"], "out": "ph", "H": H, "W": W, "C": cout}],
            "outputs": ["ph"]}
    cd = GC.compile_graph(ir_d)
    ed = GC.interpret(ir_d, cd)
    got_d = np.frombuffer(ed["ph"][:phases.nbytes].tobytes(), dtype="<f2").reshape(4, H2, W2, cout)
    # tie the phase order to the approx primary CT2D reference
    ref_int = AP._ct2d_phases(x16, w16, "primary")
    pipeline_exact = bool(np.array_equal(got_i, ref_int))
    return dict(H2=H2, W2=W2, cout=cout, phases=4,
                phase_int_exact=bool(np.array_equal(got_i, expected)),
                phase_int_mismatch=int((got_i != expected).sum()),
                phase_deint_exact=bool(np.array_equal(got_d, phases)),
                phase_deint_mismatch=int((got_d != phases).sum()),
                phase_pipeline_vs_primary_exact=pipeline_exact,
                phase_pipeline_mismatch=int((got_i != ref_int).sum()),
                phase_layout="[4][H2][W2][C], p=py*2+px; interleave [2H2,2W2,C]")


def _metrics_for(pass_idx, got, ref):
    p = PASSES[pass_idx]
    if p["op"] == "convnext_block_ct2d":
        return AP.metrics_f16(got.astype(np.float16), ref.astype(np.float16), compact=False)
    return AP.metrics_int8(got, ref, compact=False)


def evaluate_shape(shape_name, diag=False):
    S = SHAPES[shape_name]
    z = np.load(S["npz"])
    rec = {"shape": shape_name, "npz": S["npz"], "passes": {}, "phase_tests": {},
           "notes": ["body = exact fsr4_ref body output (placeholder/reference)",
                     "offline GC.interpret; 320x240 interleave single gather K>64 only offline"]}
    for idx in SPECIAL:
        p = PASSES[idx]
        ins = _npz_inputs(p, z)
        exact = z["pass%02d" % idx]
        prim, prim_sc = AP.approx_pass(p, ins, FSR4, "primary")
        body = body_mid(p, ins)
        skip = None
        if p["op"] == "fasternet_block_ct2d_add":
            sp = _skip_spec(p)
            skip = z["pass%02d" % int(sp["producer"])]
        t0 = time.time()
        ir, meta = build_ct2d_ir(idx, body, skip, FSR4, chunked=False)
        t0c = time.time()
        plan_mode = "single"
        try:
            comp = GC.compile_graph(ir)
        except SystemExit as e:
            if "p5+p6" not in str(e):
                raise
            # Full-width plan exceeds the stock f16 conv 512 KiB p5+p6 limit
            # (e.g. 320x240 p9/p11/p13): evaluate the column-chunked plan that
            # the device path uses instead.
            plan_mode = "chunked"
            ir, meta = build_ct2d_ir(idx, body, skip, FSR4, chunked=True, max_col=32)
            comp = GC.compile_graph(ir)
        t0i = time.time()
        env = GC.interpret(ir, comp)
        t1 = time.time()
        got = combine_outputs(env, meta)
        single_ir = ir if plan_mode == "single" else None
        if diag:
            rec["passes"].setdefault("_diag", {})["p%02d_nodes" % idx] = [
                (n["op"], n["out"]) for n in ir["nodes"]]
        row = {
            "op": p["op"],
            "input_shape": [int(v) for v in body.shape],
            "output_shape": [int(v) for v in got.shape],
            "nodes": meta["nodes"],
            "gather_K": meta["K_max"],
            "len_out": int(got.size),
            "graph_vs_primary": _metrics_for(idx, got, prim),
            "graph_vs_exact": _metrics_for(idx, got, exact),
            "primary_vs_exact": _metrics_for(idx, prim, exact),
            "plan": plan_mode,
            "compile_s": round(t0i - t0c, 3),
            "interpret_s": round(t1 - t0i, 3),
        }
        if idx == 13:
            row["variant"] = "dense_f16_f32 -> elem_affine_f32(scalar cnb_scale) -> dense_f32_f16 -> tile_add_f16(bias16)"
            row["gap"] = "phase conv f16 rounding vs approx primary f16_mm (if any)"
        elif idx == 9:
            row["variant"] = "two-half per-channel inv scale (elem_mul_f32 vector)"
        else:
            row["variant"] = "single output scale (elem_affine_f32 scalar ka)"
        # column-chunked plan used by the device script (gather K<=64)
        if plan_mode == "single":
            ir_ch, meta_ch = build_ct2d_ir(idx, body, skip, FSR4, chunked=True, max_col=32)
            comp_ch = GC.compile_graph(ir_ch)
            env_ch = GC.interpret(ir_ch, comp_ch)
            got_ch = combine_outputs(env_ch, meta_ch)
            row["chunked"] = {
                "chunks": len(meta_ch["chunks"]),
                "nodes": meta_ch["nodes"],
                "gather_K_max": meta_ch["K_max"],
                "vs_single": _metrics_for(idx, got_ch, got),
            }
        else:
            row["chunked"] = {
                "chunks": len(meta["chunks"]),
                "nodes": meta["nodes"],
                "gather_K_max": meta["K_max"],
                "vs_single": "n/a (single plan exceeds conv p5+p6 limit; evaluating chunked plan)",
            }
        # verify phase_int_f16 against the real conv output layout for shapes
        # that satisfy W*C <= 2048 (64x40)
        H2, W2, cout = meta["H2"], meta["W2"], meta["cout"]
        W = 2 * W2
        if W * cout <= 2048 and len(meta["chunks"]) == 1:
            co = np.frombuffer(env["co"][:H2 * W2 * 4 * cout * 2].tobytes(),
                               dtype="<f2").reshape(H2, W2, 4, cout)
            phases_conv = np.ascontiguousarray(co.transpose(2, 0, 1, 3))
            inter_name = meta["chunks"][0]["inter"]
            inter = np.frombuffer(env[inter_name][:got.size * 2].tobytes(),
                                  dtype="<f2").reshape(got.shape)
            ir_p = {"inputs": [{"name": "ph", "bytes": phases_conv.nbytes,
                                "init": "hex:" + phases_conv.tobytes().hex()}],
                    "nodes": [{"op": "phase_int_f16", "in": ["ph"], "out": "y",
                               "H": 2 * H2, "W": W, "C": cout}],
                    "outputs": ["y"]}
            cp = GC.compile_graph(ir_p)
            ep = GC.interpret(ir_p, cp)
            got_p = np.frombuffer(ep["y"][:inter.nbytes].tobytes(),
                                  dtype="<f2").reshape(inter.shape)
            row["phase_conv_check"] = {
                "phase_int_vs_gather_inter_exact": bool(np.array_equal(got_p, inter)),
                "mismatch": int((got_p != inter).sum()),
                "note": "phase_int_f16 on host-repacked conv output [H2,W2,4,Cout] -> [4,H2,W2,Cout] vs gather interleave f16 (before epilogue)",
            }
        rec["passes"]["p%02d" % idx] = row
        rec["phase_tests"]["p%02d" % idx] = phase_unit_test(idx, body)
    return rec


def emit_in_files(c, d):
    out = []
    for name, b in c["bufs"].items():
        if not b["init"].startswith("hex:"):
            continue
        raw = bytes.fromhex(b["init"][4:])
        if len(raw) > b["size"]:
            raise SystemExit("hex buffer %s raw %d > size %d" % (name, len(raw), b["size"]))
        p = os.path.join(d, name + ".bin")
        with open(p, "wb") as f:
            f.write(raw + b"\x00" * (b["size"] - len(raw)))
        out.append((name, p))
    return out


def _adb(*a, check=True):
    r = subprocess.run([ADB, "-s", SERIAL, *a], capture_output=True, text=True)
    if check and r.returncode != 0:
        print("ADB FAIL", a, r.stdout[-400:], r.stderr[-400:])
    return r


def push_elfs():
    _adb("shell", "mkdir -p " + DEV_DIR, check=False)
    for name, path, _ in ELFS:
        if not os.path.exists(path):
            raise SystemExit("missing ELF/runner: %s" % path)
        _adb("push", path, DEV_DIR + "/" + name)
    print("[push] %s (runner + %d ELFs)" % (DEV_DIR, len(ELFS) - 1))


def verify_device(shape_name, diag=False):
    """Build a column-chunked device plan (gather K<=64) and run it.

    Not executed in offline task-12; requires unlocked/rooted device.
    """
    S = SHAPES[shape_name]
    z = np.load(S["npz"])
    push_elfs()
    rec = {"shape": shape_name, "passes": {}, "note": "chunked columns, gather K<=64"}
    for idx in SPECIAL:
        p = PASSES[idx]
        ins = _npz_inputs(p, z)
        exact = z["pass%02d" % idx]
        prim, _ = AP.approx_pass(p, ins, FSR4, "primary")
        body = body_mid(p, ins)
        skip = None
        if p["op"] == "fasternet_block_ct2d_add":
            sp = _skip_spec(p)
            skip = z["pass%02d" % int(sp["producer"])]
        ir, meta = build_ct2d_ir(idx, body, skip, FSR4, chunked=True, max_col=32)
        comp = GC.compile_graph(ir)
        env = GC.interpret(ir, comp)
        host = combine_outputs(env, meta)
        d = os.path.join(TMP, "%s_p%02d" % (shape_name, idx))
        os.makedirs(d, exist_ok=True)
        open(os.path.join(d, "plan.xkg"), "w").write(comp["plan"])
        infiles = emit_in_files(comp, d)
        # per-graph elem ELF if needed
        if comp.get("elem_elf"):
            GC.write_elem_elf(comp, d)
            if os.path.exists(os.path.join(d, comp["elem_elf"])):
                _adb("push", os.path.join(d, comp["elem_elf"]), DEV_DIR + "/" + comp["elem_elf"])
        rem = DEV_DIR + "/%s_p%02d" % (shape_name, idx)
        _adb("shell", "mkdir -p " + rem, check=False)
        _adb("push", os.path.join(d, "plan.xkg"), rem + "/plan.xkg")
        args = []
        for n, fp in infiles:
            _adb("push", fp, rem + "/" + n + ".bin")
            args += ["--in-file", "%s:%s.bin" % (n, n)]
        for n in ir["outputs"]:
            args += ["--out-file", "%s:out_%s.bin" % (n, n)]
        sh = ('su -c "{ flock -x 0; cd %s && LD_LIBRARY_PATH=/data/local/tmp/fsr4_npu:/vendor/lib64:/system/lib64 '
              'timeout 60 ../xmnpu_kgraph_run --plan plan.xkg --elf-dir .. %s; } 0< %s"'
              % (rem, " ".join(args), DEV_LOCK))
        r = _adb("shell", sh, check=False)
        open(os.path.join(d, "device.log"), "w").write((r.stdout + r.stderr))
        outs = {}
        for n in ir["outputs"]:
            lp = os.path.join(d, "out_%s.bin" % n)
            _adb("pull", rem + "/out_%s.bin" % n, lp, check=False)
            if os.path.exists(lp):
                outs[n] = np.fromfile(lp, dtype=np.uint8)
        if len(outs) != len(ir["outputs"]):
            rec["passes"]["p%02d" % idx] = {"error": "device outputs missing"}
            continue
        # map output chunk names to env-like dict
        labels = [out for out in ir["outputs"]]
        got = combine_outputs(outs, meta, labels=labels)
        rec["passes"]["p%02d" % idx] = {
            "nodes": meta["nodes"], "gather_K": meta["K_max"],
            "device_vs_host": _metrics_for(idx, got, host),
            "device_vs_primary": _metrics_for(idx, got, prim),
            "device_vs_exact": _metrics_for(idx, got, exact),
        }
    return rec


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--local-only", action="store_true", default=True)
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--shape", default="both", choices=("64x40", "320x240", "both"))
    ap.add_argument("--diag", action="store_true")
    a = ap.parse_args(argv)
    shapes = ["64x40", "320x240"] if a.shape == "both" else [a.shape]
    os.makedirs(ART_DIR, exist_ok=True)
    all_res = {}
    if os.path.exists(RESULT_PATH):
        try:
            all_res = json.load(open(RESULT_PATH))
        except Exception:
            all_res = {}
    for sn in shapes:
        print("== local %s ==" % sn)
        rec = evaluate_shape(sn, diag=a.diag)
        all_res[sn] = rec
        for k, row in rec["passes"].items():
            if k.startswith("_"):
                continue
            gm = row["graph_vs_primary"]; qm = row["graph_vs_exact"]; pm = row["primary_vs_exact"]
            if row["op"] == "convnext_block_ct2d":
                print(" %s nodes=%d K=%d out=%s  graph/primary val_mism=%d(%.2f%%) max=%.6g | graph/exact val_mism=%d(%.2f%%) max=%.6g | primary/exact val_mism=%d(%.2f%%) max=%.6g"
                      % (k, row["nodes"], row["gather_K"], row["output_shape"],
                         gm.get("value_mismatch", -1), gm.get("value_mismatch_pct", -1), gm.get("max_abs", -1),
                         qm.get("value_mismatch", -1), qm.get("value_mismatch_pct", -1), qm.get("max_abs", -1),
                         pm.get("value_mismatch", -1), pm.get("value_mismatch_pct", -1), pm.get("max_abs", -1)))
            else:
                print(" %s nodes=%d K=%d out=%s  graph/primary mism=%d(%.2f%%) max=%d | graph/exact mism=%d(%.2f%%) max=%d | primary/exact mism=%d(%.2f%%) max=%d"
                      % (k, row["nodes"], row["gather_K"], row["output_shape"],
                         gm.get("mismatch", -1), gm.get("mismatch_pct", -1), gm.get("max_abs_lsb", -1),
                         qm.get("mismatch", -1), qm.get("mismatch_pct", -1), qm.get("max_abs_lsb", -1),
                         pm.get("mismatch", -1), pm.get("mismatch_pct", -1), pm.get("max_abs_lsb", -1)))
        for k, pt in rec["phase_tests"].items():
            print(" phase %s %s" % (k, pt))
    json.dump(all_res, open(RESULT_PATH, "w"), indent=1)
    print("[saved] %s" % RESULT_PATH)
    if a.verify:
        for sn in shapes:
            print("== device %s ==" % sn)
            drec = verify_device(sn, diag=a.diag)
            all_res[sn]["device"] = drec
            for k, row in drec["passes"].items():
                print(" device %s %s" % (k, row))
        json.dump(all_res, open(RESULT_PATH, "w"), indent=1)
        print("[saved] %s (device)" % RESULT_PATH)


if __name__ == "__main__":
    main()
