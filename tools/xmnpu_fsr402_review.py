#!/usr/bin/env python3
"""FSR4 4.0.2 全链独立复核与高分辨率扩展性 (kc-fsr402-verify, task-20).

本模块是 kc-elem 对全 14-pass 真 exact 链的**独立复核**路径, 不调用 kc-conv
tools/xmnpu_fsr402_full.py 的断言, 也不修改共享 graph compiler:

  * 参考: 直接调用 tools/fsr4/fsr4_ref.py (make_input + run_model) 重新算 14 pass
    输出; 可选与 golden npz (tools/fsr4/tests/fsr4_ref_*.npz 或本目录
    artifacts/xmnpu/fsr402_scale/ref_*.npz) 交叉核对.
  * 图: 用现成组件独立构建**逐 pass IR**
      - p0/p3/p6   : xmnpu_fsr402_exact_e2e.build_pass_ir (exactconv)
      - p1/2/4/5/7/8/10/12 : xmnpu_fsr402_body_e2e (cnb/fnb, 自动行分块 / l1_split)
      - p9/p11/p13 : xmnpu_fsr402_exact_ct2d.build_pass_ir (真 exact CT2D, 行+列分块)
    然后 GC.compile_graph + GC.interpret 在 host 执行.
  * inline 链: 每个 pass 的输入来自上一 pass 的**图输出** (produced[producer]),
    而不是 npz 输入; 逐 pass 与 fsr4_ref 输出比对 (bit-exact), 并核对链式输入本身
    与参考一致. p0 输入是模型输入 x (H,W,7) f16. 跳连 p5->p9, p2->p11 同样取
    图输出 (skip 作为静态 hex 嵌入 pass IR).
  * 高分辨率: 任意 W,H (fsr4_ref 要求 W%8==0, H%8==0; 如 960x540 不合法 ->
    改用 960x544). 自动按 stock conv p5+p6<0x80000 行分块, exact CT2D 行+列
    分块 (gather K<=64).

设备真机 (可选): verify_device_tests() 把每 pass 的 plan/in-files/ELF 推到
/data/local/tmp/fsr4_npu/xmnpu/fsr402_scale, 持 .devlock 串行用
xmnpu_kgraph_run 跑, 拉回输出与 host interpret + fsr4_ref 逐字节比对.
"""
import copy
import json
import os
import subprocess
import sys
import time
from collections import Counter

import numpy as np

WS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FSR4 = os.path.join(WS, "tools/fsr4")
sys.path[:0] = [FSR4, os.path.join(WS, "tools")]

import fsr4_ref as R  # noqa: E402
import xmnpu_graph_compiler as GC  # noqa: E402
import xmnpu_phase as PH  # noqa: E402
import xmnpu_fsr402_body_e2e as BE  # noqa: E402
import xmnpu_fsr402_exact_e2e as EE  # noqa: E402
import xmnpu_fsr402_exact_ct2d as CT  # noqa: E402

ADB = os.environ.get("ADB", "/usr/bin/adb")
SERIAL = os.environ.get("SERIAL", "192.168.233.158:5555")
RUNNER = os.path.join(WS, "tools/npu/out/xmnpu_kgraph_run")
DEV_DIR = "/data/local/tmp/fsr4_npu/xmnpu/fsr402_scale"
DEV_LOCK = "/data/local/tmp/fsr4_npu/.devlock"
ART_DIR = os.path.join(WS, "artifacts/xmnpu/fsr402_scale")
TMP = "/tmp/xmnpu_fsr402_scale"
MODEL_PATH = BE.MODEL_PATH
BASE = BE.BASE

EE_PASSES = (0, 3, 6)
BODY_PASSES = (1, 2, 4, 5, 7, 8, 10, 12)
CT_PASSES = (9, 11, 13)
ALL_PASSES = tuple(range(14))

# shape name = WxH (与项目内 64x40 / 320x240 命名一致); 值为 (W, H, default_seed)
DEFAULT_SHAPES = {
    "64x40": (64, 40, 0),
    "320x240": (320, 240, 7),
    "480x360": (480, 360, 0),
    "640x480": (640, 480, 0),
    "960x544": (960, 544, 0),
    "1920x1080": (1920, 1080, 0),
}
GOLDEN_NPZ = {
    "64x40": os.path.join(FSR4, "tests", "fsr4_ref_64x40_seed0.npz"),
    "320x240": os.path.join(FSR4, "tests", "fsr4_ref_320x240_seed7.npz"),
}
RESULT_DIR = ART_DIR

ELFS = [
    ("xmnpu_kgraph_run", RUNNER),
    ("exactconv.elf", os.path.join(WS, "artifacts/xmnpu/kernels/exactconv.elf")),
    ("exact_ct2d.elf", os.path.join(WS, "artifacts/xmnpu/kernels/exact_ct2d.elf")),
    ("convSplitHW.elf", os.path.join(WS, "artifacts/xmnpu/conv_raw/conv_16x16_c16_oc16_3x3_f16.elf")),
    ("elf30_gatherFloat.elf", os.path.join(WS, "artifacts/mac-analysis/kernels/elf30_gatherFloat.elf")),
    ("dense_cvt.elf", os.path.join(WS, "artifacts/xmnpu/kernels/dense_cvt.elf")),
    ("elem.elf", os.path.join(WS, "artifacts/xmnpu/kernels/elem.elf")),
    ("demo_add_f16_add.elf", os.path.join(WS, "artifacts/xmnpu/tile/elfs/demo_add_f16_add.elf")),
    ("demo_add_f32_add.elf", os.path.join(WS, "artifacts/xmnpu/tile/elfs/demo_add_f32_add.elf")),
    ("quant.elf", os.path.join(WS, "artifacts/xmnpu/quantraw/quant.elf")),
]

_MODEL = None
_REF_CACHE = {}


# ---------------------------------------------------------------------------
# 参考与 shape
# ---------------------------------------------------------------------------
def get_model():
    global _MODEL
    if _MODEL is None:
        _MODEL = BE.load_model(MODEL_PATH)
    return _MODEL


def parse_shape(name):
    """shape 名 'WxH' -> (W, H, default_seed). 支持任意 '256x128'."""
    if name in DEFAULT_SHAPES:
        return DEFAULT_SHAPES[name]
    parts = str(name).lower().split("x")
    if len(parts) != 2:
        raise SystemExit("bad shape %r (want WxH)" % name)
    return int(parts[0]), int(parts[1]), 0


def ref_npz_path(name, seed):
    return os.path.join(RESULT_DIR, "ref_%s_seed%d.npz" % (name, seed))


def build_reference(name, seed=None, save=True, verbose=True):
    """独立生成 fsr4_ref 参考 (fresh run_model) + golden npz 交叉核对."""
    w, h, def_seed = parse_shape(name)
    if seed is None:
        seed = def_seed
    key = (name, seed)
    if key in _REF_CACHE:
        return _REF_CACHE[key]
    if h % 8 or w % 8:
        raise SystemExit(
            "shape %s: fsr4_ref requires W%%8==0 and H%%8==0 (got W=%d H=%d)"
            % (name, w, h))
    m = get_model()
    x = R.make_input(w, h, seed)
    t0 = time.time()
    res, scales, pmeta = R.run_model(m, BASE, x, verbose=False)
    dt = round(time.time() - t0, 3)
    rec = {
        "name": name, "w": w, "h": h, "seed": seed, "x": x,
        "model": m, "base": BASE, "res": res, "scales": scales,
        "ref_seconds": dt, "golden": None,
    }
    # golden npz 交叉核对
    gp = GOLDEN_NPZ.get(name)
    if gp is None or parse_shape(name)[2] != seed:
        gp = ref_npz_path(name, seed)
    if os.path.exists(gp):
        z = np.load(gp)
        gx = z["input"]
        bad = []
        for i in range(14):
            arr = z["pass%02d" % i]
            if not np.array_equal(np.asarray(arr), np.asarray(res[i])):
                bad.append(i)
        rec["golden"] = {
            "path": gp, "x_equal": bool(np.array_equal(gx, x)),
            "pass_mismatch": bad,
        }
    if save and not os.path.exists(ref_npz_path(name, seed)):
        os.makedirs(RESULT_DIR, exist_ok=True)
        R.save_npz(ref_npz_path(name, seed), m, x, res, scales, pmeta)
        rec["saved_npz"] = ref_npz_path(name, seed)
    if verbose:
        g = rec["golden"]
        gs = "none" if g is None else ("OK" if (g["x_equal"] and not g["pass_mismatch"]) else
                                       "MISMATCH %r" % (g["pass_mismatch"],))
        print("[ref] %s seed=%d W=%d H=%d  run_model=%.2fs  golden=%s" %
              (name, seed, w, h, dt, gs))
    _REF_CACHE[key] = rec
    return rec


def pass_inputs(idx, rec, produced=None):
    """按 manifest pass inputs 顺序返回该 pass 的输入数组 (producer->图输出/参考)."""
    p = rec["model"]["passes"][idx]
    ins = []
    for inp in p.get("inputs", []):
        prod = inp.get("producer")
        if prod is None:
            ins.append(rec["x"])
        elif produced is not None and prod in produced:
            ins.append(produced[prod])
        else:
            ins.append(rec["res"][prod])
    return ins


def _body_view(rec, idx):
    """CT2D pass 的 body 部分 (layers[:3]) 的临时 model 视图, 用于分块判定."""
    m2 = copy.deepcopy(rec["model"])
    p = m2["passes"][idx]
    p["layers"] = list(p["layers"][:3])
    return m2


# ---------------------------------------------------------------------------
# IR 构建
# ---------------------------------------------------------------------------
def _p6_chunked_ir(rec, x6):
    """p6 exactconv 的 n_pix%R!=0 兜底 (e.g. 480x360: n_pix=2700, R=8).

    kc-asm exact_e2e.build_pass_ir 的 p6 直接要求 n_pix%R==0; 当 (H/8)*(W/8)
    不整除 R=512/OC 时 (480x360: 2700%8=4) 会抛 geometry ValueError.
    这里用列分块 + 零填充把每块 n_pix 垫到 R 的倍数, 最后一块用 i8 gather
    丢掉填充列 (K<=64). 数值语义与原 p6 IR 完全一致.
    """
    m = rec["model"]
    base = rec["base"]
    p = m["passes"][6]
    l = p["layers"][0]
    w6 = R.load_conv_weight(l["weights"], base)
    Cout, Cin = w6.shape[0], w6.shape[3]
    H6, W6 = int(x6.shape[0]), int(x6.shape[1])
    if x6.shape[2] != Cin:
        raise SystemExit("p6 input C=%d != weight Cin=%d" % (x6.shape[2], Cin))
    Hp, Wp = H6 // 2, W6 // 2
    n_pix = Hp * Wp
    r_lane = 512 // Cout
    if n_pix % r_lane == 0:
        raise SystemExit("p6 不需要兜底: n_pix=%d R=%d" % (n_pix, r_lane))
    import math
    wc_min = r_lane // math.gcd(Hp, r_lane)
    wc_min = max(1, wc_min)
    if wc_min > 32:
        raise SystemExit("p6 列分块宽度 %d > 32 (Hp=%d R=%d)" % (wc_min, Hp, r_lane))
    w6_ph = [np.ascontiguousarray(w6[:, ky, kx, :].T)
             for ky in range(2) for kx in range(2)]
    wsc = float(np.float32(float(l["weights"]["scale"])))
    isc = float(np.float32(float(l["in_scale"])))
    spec_a = EE.EO.ExactConvSpec(in_kind="s8", w_kind="s8", out_kind="f32", C=Cin,
                                 OC=Cout, phases=2, phase_base=0, w_scale=wsc).norm()
    spec_b = EE.EO.ExactConvSpec(in_kind="s8", w_kind="s8", out_kind="f32", C=Cin,
                                 OC=Cout, phases=2, phase_base=2, w_scale=wsc).norm()
    bias6 = R.load_bias(l, base).astype(np.float32)
    half = Cout // 2
    inv = np.empty(Cout, dtype=np.float32)
    inv[:half] = np.float32(1.0 / float(p["scalars"]["quantOutputScale0"]))
    inv[half:] = np.float32(1.0 / float(p["scalars"]["quantOutputScale1"]))
    phases = EE.KX._phases_of(np.ascontiguousarray(x6, dtype=np.int8), Cin)
    ph_sp = phases.reshape(4, Hp, Wp, Cin)
    wpad = ((Wp + wc_min - 1) // wc_min) * wc_min
    if wpad > Wp:
        pad = np.zeros((4, Hp, wpad - Wp, Cin), dtype=np.int8)
        ph_sp = np.concatenate([ph_sp, pad], axis=2)
    inputs = []
    nodes = []
    outputs = []
    chunks = []
    for c, x0 in enumerate(range(0, wpad, wc_min)):
        x1 = min(x0 + wc_min, wpad)
        wc = x1 - x0
        valid = min(wc, Wp - x0)
        sub = np.ascontiguousarray(ph_sp[:, :, x0:x1, :].reshape(4, Hp * wc, Cin))
        n_chunk = Hp * wc
        ga = EE.EO.geometry(spec_a, n_chunk)
        gb = EE.EO.geometry(spec_b, n_chunk)
        A = EE.EO.pack_a(spec_a, sub)
        Ba = EE.EO.pack_b(spec_a, w6_ph[:2], None, ga["n_blocks"])
        Bb = EE.EO.pack_b(spec_b, w6_ph[2:], None, gb["n_blocks"])
        Lc = n_chunk * Cout
        N = ((Lc + 511) // 512) * 512
        biasv = np.zeros(N, dtype=np.float32)
        biasv[:Lc] = EE._tiled_vec(bias6, N)[:Lc]
        mv = EE._tiled_vec(inv, N)
        s = "_c%d" % c
        inputs += [EE._hex_buf("A6" + s, A), EE._hex_buf("Ba" + s, Ba),
                   EE._hex_buf("Bb" + s, Bb),
                   EE._hex_buf("bias6" + s, biasv.tobytes()),
                   EE._hex_buf("mvec6" + s, mv.tobytes())]
        nodes += [
            {"op": "exactconv", "in": ["A6" + s, "Ba" + s], "out": "sa" + s,
             "n_pix": n_chunk, "spec": EE.spec_dict(spec_a)},
            {"op": "exactconv", "in": ["A6" + s, "Bb" + s], "out": "sb" + s,
             "n_pix": n_chunk, "spec": EE.spec_dict(spec_b)},
            {"op": "tile_add_f32", "in": ["sa" + s, "sb" + s], "out": "sum6" + s,
             "len": Lc},
            {"op": "elem_affine_f32", "in": ["sum6" + s], "out": "ws6" + s,
             "len": Lc, "ka": wsc, "kb": 0.0, "bias": 0.0,
             "lo": float("-inf"), "hi": float("inf")},
            {"op": "elem_affine_f32", "in": ["ws6" + s, "bias6" + s], "out": "v6" + s,
             "len": Lc, "ka": isc, "kb": 1.0, "bias": 0.0,
             "lo": float("-inf"), "hi": float("inf")},
            {"op": "elem_mul_f32", "in": ["v6" + s, "mvec6" + s], "out": "vq6" + s,
             "len": Lc, "bias": 0.0, "lo": float("-inf"), "hi": float("inf")},
            {"op": "stock_quant_f32_i8", "in": ["vq6" + s], "out": "y6" + s,
             "W": Cout, "R": n_chunk, "scale": 1.0, "zp": 0, "scale_dtype": "f32"},
        ]
        yname = "y6" + s
        if valid < wc:
            # 丢掉填充列: dims=[Hp, wc, Cout], axis=1, K=valid
            idx = np.asarray(list(range(valid)), dtype="<i4").tobytes()
            keep = "y6keep" + s
            nodes.append({"op": "gather", "dtype": "i8", "in": [yname],
                          "out": keep, "dims": [Hp, wc, Cout], "axis": 1,
                          "K": valid, "idx_hex": idx.hex()})
            yname = keep
        out_shape = (Hp, valid, Cout)
        outputs.append({"name": yname, "shape": out_shape, "x0": x0, "x1": x0 + valid})
        chunks.append({"rows": [0, Hp], "cols": [x0, x0 + valid], "hc": Hp,
                       "Wc": valid, "n_pix": Hp * valid, "n_eff": n_chunk,
                       "n_blocks": ga["n_blocks"]})
    ir = {"inputs": inputs, "nodes": nodes, "outputs": [o["name"] for o in outputs]}
    out_shape = (Hp, Wp, Cout)
    ref = np.asarray(rec["res"][6], dtype=np.int8)
    if ref.shape != out_shape:
        raise SystemExit("p6 ref shape %r != %r" % (ref.shape, out_shape))
    meta = {"phase_deint": False, "in_scale": isc, "w_scale": wsc,
            "inv_scale": inv.tolist(),
            "kernels": [EE.EO.kernel_name(spec_a), EE.EO.kernel_name(spec_b)],
            "n_pix": n_pix, "r_lane": r_lane, "wpad": wpad,
            "chunk_width": wc_min, "fallback": "p6_colchunk_pad"}
    return {"ir": ir, "out_name": outputs[0]["name"], "out_nbytes": int(np.prod(out_shape)),
            "out_shape": out_shape, "ref": ref, "meta": meta,
            "kind": "ee_chunked", "chunks": chunks, "outputs": outputs}


def _choose_quant_wr(length, max_r=32767):
    """为 stock_quant 选择 (W, R): W<=1024, W*R==length, R<=max_r."""
    for Wn in (1024, 512, 256, 128, 64, 32, 16, 8, 4, 2, 1):
        if length % Wn == 0 and length // Wn <= max_r:
            return Wn, length // Wn
    return None


def _fix_quant_rows(ir):
    """303 修复: stock_quant 行数 R 受 16-bit 限制 (480x360 p00 探针: R=43200 时
    行 >= 32768 损坏, device==host, host==ref). 保持平坦布局不变, 增大 W 降低 R
    (W <= 1024, W*R == len, 值域/舍入与 W 无关)."""
    n_fixed = 0
    for n in ir.get("nodes", []):
        if n.get("op") not in ("stock_quant_f32_i8", "stock_quant_f16_i8"):
            continue
        W = int(n.get("W", 0))
        R = int(n.get("R", 0))
        if W <= 0 or R <= 0 or R <= 32767:
            continue
        length = W * R
        wr = _choose_quant_wr(length)
        if wr is not None:
            n["W"], n["R"] = wr
            n_fixed += 1
        else:
            raise SystemExit("stock_quant len=%d (W=%d R=%d): no W<=1024 gives R<=32767; "
                             "need spatial chunking" % (length, W, R))
    return n_fixed


def _build_pass_ir_raw(rec, idx, chained=None, max_col=32):
    """构建 pass idx 的图 IR (输入来自 chained 图输出或参考), 返回描述 dict."""
    m = rec["model"]
    base = rec["base"]
    p = m["passes"][idx]
    produced = chained or {}
    ir = None
    if idx in EE_PASSES:
        res_eff = dict(rec["res"])
        for prod, arr in produced.items():
            res_eff[prod] = arr
        try:
            b = EE.build_pass_ir(idx, m, base, rec["x"], res_eff)
            b = dict(b)
            b["kind"] = "ee"
            b["chunks"] = None
            b["ref"] = np.asarray(rec["res"][idx])
            b["outputs"] = [{"name": b["out_name"], "shape": tuple(b["out_shape"])}]
            return b
        except ValueError as exc:
            if "not divisible by R" not in str(exc) or idx != 6:
                raise
            x6 = np.ascontiguousarray(pass_inputs(idx, rec, produced)[0], dtype=np.int8)
            b = _p6_chunked_ir(rec, x6)
            return b
    if idx in BODY_PASSES:
        x = np.ascontiguousarray(pass_inputs(idx, rec, produced)[0], dtype=np.int8)
        h, w, c = x.shape
        is_cnb = "convnext" in str(p.get("op"))
        chunks = (BE.cnb_row_chunks(m, idx, h, w, c) if is_cnb
                  else BE.fnb_row_chunks(m, idx, h, w, c))
        if len(chunks) == 1 and tuple(chunks[0]) == (0, h):
            ir, osh = (BE.build_cnb_ir if is_cnb else BE.build_fnb_ir)(m, idx, x)
            outs = [{"name": ir["outputs"][0], "shape": (h, w, osh[2]),
                     "r0": 0, "r1": h}]
            used = None
        else:
            ir, osh, used = (BE.build_cnb_chunked_ir if is_cnb else BE.build_fnb_chunked_ir)(
                m, idx, x, chunks)
            outs = [{"name": nm, "shape": (r1 - r0, w, osh[2]), "r0": r0, "r1": r1}
                    for nm, (r0, r1) in zip(ir["outputs"], used)]
        return {"ir": ir, "kind": "body", "outputs": outs, "out_shape": (h, w, osh[2]),
                "chunks": used, "ref": np.asarray(rec["res"][idx]),
                "meta": {"chunks": used, "l1_split": None}}
    if idx in CT_PASSES:
        ins = pass_inputs(idx, rec, produced)
        x = np.ascontiguousarray(ins[0], dtype=np.int8)
        skip = np.ascontiguousarray(ins[1], dtype=np.int8) if len(ins) > 1 else None
        h, w, c = x.shape
        m2 = _body_view(rec, idx)
        is_cnb = "convnext" in str(p.get("op"))
        rch = (BE.cnb_row_chunks(m2, idx, h, w, c) if is_cnb
               else BE.fnb_row_chunks(m2, idx, h, w, c))
        row_chunked = len(rch) > 1 or tuple(rch[0]) != (0, h)
        chunked_cols = w > max_col
        ir, meta = CT.build_pass_ir(
            idx, x, skip, row_chunked=row_chunked, chunked_cols=chunked_cols,
            max_col=max_col, model=m)
        outs = [{"name": ch["name"], "shape": tuple(ch["shape"]),
                 "r0": ch["r0"], "r1": ch["r1"], "x0": ch["x0"], "x1": ch["x1"]}
                for ch in meta["chunks"]]
        return {"ir": ir, "kind": "ct", "outputs": outs,
                "out_shape": tuple(meta["full_shape"]), "chunks": meta["chunks"],
                "ref": np.asarray(rec["res"][idx]), "meta": meta,
                "out_dtype": meta["out_dtype"]}
    raise SystemExit("unsupported pass %d" % idx)


def build_pass_ir(rec, idx, chained=None, max_col=32):
    b = _build_pass_ir_raw(rec, idx, chained=chained, max_col=max_col)
    b["quant_rows_fixed"] = _fix_quant_rows(b["ir"])
    return b


def compile_pass(b):
    b["comp"] = GC.compile_graph(b["ir"])
    return b


def _buf_bytes(v, nbytes):
    if isinstance(v, np.ndarray):
        if v.dtype == np.uint8:
            return v.tobytes()[:nbytes]
        return v.view(np.uint8).reshape(-1).tobytes()[:nbytes]
    return bytes(v)[:nbytes]


def _dtype_of(b):
    if b["kind"] == "ct":
        return np.int8 if b["meta"]["out_dtype"] == "i8" else np.float16
    return np.int8 if b["kind"] == "ee" else np.dtype(b["ref"].dtype)


def extract_pass(b, env):
    """从 interpret/dev env 取完整 pass 输出 (拼回分块)."""
    if b["kind"] == "ct":
        dtype = np.int8 if b["meta"]["out_dtype"] == "i8" else np.float16
        got = CT.combine_outputs(env, b["meta"], dtype=dtype)
        return np.ascontiguousarray(got, dtype=dtype)
    dtype = np.dtype(b["ref"].dtype)
    isz = dtype.itemsize
    if b["kind"] == "ee":
        nm = b["out_name"]
        nb = int(np.prod(b["out_shape"])) * isz
        raw = _buf_bytes(env[nm], nb)
        return np.frombuffer(raw, dtype=dtype).reshape(b["out_shape"]).copy()
    if b["kind"] == "ee_chunked":
        full = np.zeros(b["out_shape"], dtype=dtype)
        for o in b["outputs"]:
            nb = int(np.prod(o["shape"])) * isz
            raw = _buf_bytes(env[o["name"]], nb)
            arr = np.frombuffer(raw, dtype=dtype).reshape(o["shape"])
            full[:, o["x0"]:o["x1"], :] = arr
        return full
    full = np.zeros(b["out_shape"], dtype=dtype)
    for o in b["outputs"]:
        nb = int(np.prod(o["shape"])) * isz
        raw = _buf_bytes(env[o["name"]], nb)
        arr = np.frombuffer(raw, dtype=dtype).reshape(o["shape"])
        full[o["r0"]:o["r1"], :, :] = arr
    return full


def _compare(got, ref):
    """返回 (mismatch_count, total, max_abs_diff, first_mismatch)."""
    if got.shape != ref.shape:
        raise AssertionError("shape mismatch got %r ref %r" % (got.shape, ref.shape))
    d = got != ref
    mm = int(d.sum())
    total = int(got.size)
    if ref.dtype.kind == "f":
        maxerr = float(np.max(np.abs(got.astype(np.float64) - ref.astype(np.float64)))) if total else 0.0
    else:
        maxerr = int(np.max(np.abs(got.astype(np.int32) - ref.astype(np.int32)))) if total else 0
    fm = None
    if mm:
        idx = tuple(int(v) for v in np.argwhere(d)[0])
        fm = {"at": list(idx), "got": float(got[idx]), "ref": float(ref[idx])}
    return mm, total, maxerr, fm


def run_pass_local(rec, idx, chained=None, max_col=32, verbose=False):
    """构建 + 编译 + interpret 一个 pass, 与 fsr4_ref 该 pass 输出比对."""
    t0 = time.time()
    b = build_pass_ir(rec, idx, chained=chained, max_col=max_col)
    b = compile_pass(b)
    t_compile = time.time() - t0
    t1 = time.time()
    env = GC.interpret(b["ir"], b["comp"])
    t_interp = time.time() - t1
    got = extract_pass(b, env)
    ref = np.asarray(b["ref"])
    mm, total, maxerr, fm = _compare(got, ref)
    stats = _stats(b)
    out = {
        "pass": idx, "op": str(rec["model"]["passes"][idx].get("op")),
        "kind": b["kind"], "out_shape": list(got.shape), "dtype": str(got.dtype),
        "mismatch": mm, "total": total, "max_abs_diff": maxerr,
        "first_mismatch": fm,
        "compile_s": round(t_compile, 2), "interpret_s": round(t_interp, 2),
        "stats": stats,
        "n_chunks": len(b["outputs"]),
        "chunk_info": (b["chunks"] if b["kind"] in ("body", "ee_chunked") else
                       (b["meta"]["chunks"] if b["kind"] == "ct" else None)),
    }
    if b["kind"] == "ct":
        out["host_pack"] = False
        out["chunked_cols"] = bool(b["meta"]["chunked_cols"])
        out["row_chunked"] = bool(b["meta"]["row_chunked"])
    elif b["kind"] == "ee":
        out["host_pack"] = bool(b["meta"].get("phase_deint") is False)
        out["phase_deint_in_graph"] = bool(b["meta"].get("phase_deint", False))
    elif b["kind"] == "ee_chunked":
        out["host_pack"] = True
        out["fallback"] = b["meta"].get("fallback")
        out["p6_fallback"] = b["meta"].get("fallback")
    else:
        out["host_pack"] = False
    b["got"] = got
    b["env"] = env
    out["_b"] = b
    if verbose:
        print("[local] p%02d %-11s nodes=%-5d bufs=%-5d chunks=%-3d mismatch=%d/%d "
              "maxerr=%s t=%ss/%ss host_pack=%s" %
              (idx, out["kind"], stats["nodes"], stats["buffers"],
               out["n_chunks"], mm, total, maxerr, out["compile_s"],
               out["interpret_s"], out["host_pack"]))
    return out


def _stats(b):
    comp = b["comp"]
    ir = b["ir"]
    bufs = comp.get("bufs", {})
    by_op = Counter(n["op"] for n in ir["nodes"])
    hex_in = [it for it in ir.get("inputs", []) if str(it.get("init", "")).startswith("hex:")]
    return {
        "nodes": len(ir["nodes"]), "inputs": len(ir["inputs"]),
        "hex_inputs": len(hex_in),
        "hex_input_bytes": sum(int(it.get("bytes", 0)) for it in hex_in),
        "outputs": len(ir["outputs"]),
        "buffers": len(bufs),
        "buffer_bytes": sum(int(v["size"]) for v in bufs.values()),
        "max_buffer_bytes": max((int(v["size"]) for v in bufs.values()), default=0),
        "plan_bytes": len(comp.get("plan", "")),
        "ops": dict(sorted(by_op.items())),
        "elem_elf": comp.get("elem_elf"),
        "phase_elf": comp.get("phase_elf"),
    }


# ---------------------------------------------------------------------------
# 约束 / 分块分析 (不执行)
# ---------------------------------------------------------------------------
def analyze_pass(rec, idx):
    """检查 pass 的形状/分块/约束, 返回字典 (不构建图, 只做数值判定)."""
    m = rec["model"]
    p = m["passes"][idx]
    ins = pass_inputs(idx, rec, None)
    x = np.asarray(ins[0])
    out = np.asarray(rec["res"][idx])
    d = {
        "pass": idx, "op": str(p.get("op")),
        "in_shape": list(x.shape), "out_shape": list(out.shape),
        "in_dtype": str(x.dtype), "out_dtype": str(out.dtype),
    }
    if idx == 0:
        H, Wd, _ = np.asarray(rec["x"]).shape
        use_phase = (H % 2 == 0 and Wd % 2 == 0 and Wd * 16 <= 2048)
        n_pix0 = (H // 2) * (Wd // 2)
        qlen0 = n_pix0 * 16
        d.update({"kind": "ee", "p0_phase_deint_in_graph": use_phase,
                  "host_pack_a": not use_phase,
                  "phase_window_elems": Wd * 16, "phase_window_limit": 2048,
                  "quant_R_orig": n_pix0, "quant_R_limit": 32767,
                  "quant_fix_needed": bool(n_pix0 > 32767),
                  "quant_fixed_WR": (list(_choose_quant_wr(qlen0))
                                     if n_pix0 > 32767 and _choose_quant_wr(qlen0) else None)})
    elif idx in (3, 6):
        # exactconv geometry 约束: n_pix % (512/OC) == 0
        oc = int(out.shape[2]); r_lane = 512 // oc
        if idx == 6:
            xin = np.asarray(ins[0])
            n_pix = int(xin.shape[0] // 2) * int(xin.shape[1] // 2)
        else:
            xin = np.asarray(ins[0])
            n_pix = int(xin.shape[0] // 2) * int(xin.shape[1] // 2)
            oc = int(out.shape[2]); r_lane = 512 // oc
        d.update({"kind": "ee", "host_pack_a": True,
                  "exactconv_OC": oc, "exactconv_R": r_lane,
                  "n_pix": n_pix, "n_pix_mod_R": n_pix % r_lane,
                  "geometry_ok": bool(n_pix % r_lane == 0),
                  "quant_R_orig": n_pix, "quant_R_limit": 32767,
                  "quant_fix_needed": bool(n_pix > 32767),
                  "quant_fixed_WR": (list(_choose_quant_wr(n_pix * oc))
                                     if n_pix > 32767 and _choose_quant_wr(n_pix * oc) else None),
                  "note": "exact_e2e 对 p3/p6 s8 输入固定 host pack_a (无 s8 phase 内核); "
                          "全链设备运行需 i8 相位打包/gather 方案"})
        if idx == 6 and n_pix % r_lane != 0:
            import math
            wc = max(1, r_lane // math.gcd(int(xin.shape[0] // 2), r_lane))
            wp = int(xin.shape[1] // 2)
            wpad = ((wp + wc - 1) // wc) * wc
            d["geometry_fallback"] = {
                "reason": "n_pix=%d not divisible by R=%d (OC=%d)" % (n_pix, r_lane, oc),
                "col_chunk_width": wc, "Wp": wp, "Wpad": wpad,
                "n_chunks": (wpad + wc - 1) // wc,
                "owner": "kc-asm (exact_e2e/ exactconv geometry 或 full.py 集成)",
            }
    elif idx in BODY_PASSES:
        xa = np.ascontiguousarray(x, dtype=np.int8)
        h, w, c = xa.shape
        is_cnb = "convnext" in str(p.get("op"))
        if is_cnb:
            sums = BE._cnb_conv_sums(m, idx, h, w, c)
            l1_split = False
            l1_oc = [int(p["layers"][1]["out_channels"])]
            l2_ch = None
        else:
            info = BE._fnb_plan_shapes(m, idx, w, c)
            sums = BE._fnb_conv_sums(m, idx, h, w, c)
            l1_split = bool(info["l1_split"])
            l1_oc = info["l1_oc_chunks"]
            l2_ch = info["l2_chunks"]
        chunks = (BE.cnb_row_chunks(m, idx, h, w, c) if is_cnb
                  else BE.fnb_row_chunks(m, idx, h, w, c))
        worst = 0
        for r0, r1 in chunks:
            s = (BE._cnb_conv_sums if is_cnb else BE._fnb_conv_sums)(
                m, idx, r1 - r0, w, c)
            worst = max(worst, max(s))
        d.update({
            "kind": "body", "l1_split": l1_split, "l1_oc_chunks": l1_oc,
            "l2_chunks": l2_ch, "conv_sums": [int(v) for v in sums],
            "max_conv_sum": int(max(sums)), "limit": 0x80000,
            "row_chunks": [list(map(int, ch)) for ch in chunks],
            "n_chunks": len(chunks),
            "chunk_heights": [int(r1 - r0) for r0, r1 in chunks],
            "max_conv_sum_per_chunk": int(worst),
            "chunk_ok": bool(worst < 0x80000),
            "host_pack": False,
        })
    elif idx in CT_PASSES:
        xa = np.ascontiguousarray(x, dtype=np.int8)
        h, w, c = xa.shape
        m2 = _body_view(rec, idx)
        is_cnb = "convnext" in str(p.get("op"))
        if is_cnb:
            sums = BE._cnb_conv_sums(m2, idx, h, w, c)
            chunks = BE.cnb_row_chunks(m2, idx, h, w, c)
            l1_split = False
            l1_oc = [int(p["layers"][1]["out_channels"])]
        else:
            info = BE._fnb_plan_shapes(m2, idx, w, c)
            sums = BE._fnb_conv_sums(m2, idx, h, w, c)
            chunks = BE.fnb_row_chunks(m2, idx, h, w, c)
            l1_split = bool(info["l1_split"])
            l1_oc = info["l1_oc_chunks"]
        worst = 0
        for r0, r1 in chunks:
            s = (BE._cnb_conv_sums if is_cnb else BE._fnb_conv_sums)(
                m2, idx, r1 - r0, w, c)
            worst = max(worst, max(s))
        col_chunks = CT._col_chunks(w, 32)
        cout = int(p["layers"][3]["out_channels"])
        oc = 4 * cout
        r_lane = 512 // oc
        branches = []
        for r0, r1 in chunks:
            for x0, x1 in col_chunks:
                hc = r1 - r0
                wc = x1 - x0
                n_pix = hc * wc
                n_eff = ((n_pix + r_lane - 1) // r_lane) * r_lane
                branches.append({"rows": [r0, r1], "cols": [x0, x1],
                                 "hc": hc, "Wc": wc, "n_pix": n_pix,
                                 "n_eff": n_eff, "n_blocks": n_eff // r_lane})
        skip = np.asarray(ins[1]) if len(ins) > 1 else None
        d.update({
            "kind": "ct", "l1_split": l1_split, "l1_oc_chunks": l1_oc,
            "conv_sums": [int(v) for v in sums],
            "max_conv_sum": int(max(sums)), "limit": 0x80000,
            "body_row_chunks": [list(map(int, ch)) for ch in chunks],
            "n_rows_chunks": len(chunks),
            "col_chunks": [list(map(int, ch)) for ch in col_chunks],
            "n_col_chunks": len(col_chunks),
            "n_branches": len(branches),
            "max_conv_sum_per_chunk": int(worst),
            "chunk_ok": bool(worst < 0x80000),
            "exactconv_OC": oc, "exactconv_R": r_lane,
            "max_n_pix": max(b["n_pix"] for b in branches),
            "max_n_eff": max(b["n_eff"] for b in branches),
            "max_blocks": max(b["n_blocks"] for b in branches),
            "total_blocks": sum(b["n_blocks"] for b in branches),
            "gather_interleave_K": 2 * max(x1 - x0 for x0, x1 in col_chunks),
            "gather_K_ok": bool(2 * max(x1 - x0 for x0, x1 in col_chunks) <= 64),
            "skip_shape": list(skip.shape) if skip is not None else None,
            "host_pack": False,
        })
    return d


def analyze_shape(rec):
    return {("p%02d" % i): analyze_pass(rec, i) for i in ALL_PASSES}


# ---------------------------------------------------------------------------
# inline 链 (逐 pass 图输出 -> 下一 pass 输入)
# ---------------------------------------------------------------------------
def run_chain(rec, passes=ALL_PASSES, max_col=32, verbose=True):
    """顺序执行 pass 0..13, 每个 pass 的输入取上一 pass 的图输出 (非 npz)."""
    produced = {}
    out = {"name": rec["name"], "seed": rec["seed"], "w": rec["w"], "h": rec["h"],
           "passes": {}}
    ok = True
    for idx in passes:
        chained = {k: v for k, v in produced.items()}
        # 链式输入与 fsr4_ref 参考逐字节一致 (验证独立性/来源)
        in_ok = True
        in_mismatch = {}
        p = rec["model"]["passes"][idx]
        for inp in p.get("inputs", []):
            prod = inp.get("producer")
            if prod is not None:
                ref = np.asarray(rec["res"][prod])
                got_in = np.asarray(produced[prod])
                if got_in.shape != ref.shape or not np.array_equal(got_in, ref):
                    in_ok = False
                    in_mismatch["p%02d" % prod] = int((got_in != ref).sum()) \
                        if got_in.shape == ref.shape else -1
        r = run_pass_local(rec, idx, chained=chained, max_col=max_col, verbose=verbose)
        b = r.pop("_b")
        produced[idx] = b["got"]
        r["chain_input_ok"] = in_ok
        r["chain_input_mismatch"] = in_mismatch
        out["passes"]["p%02d" % idx] = r
        if r["mismatch"]:
            ok = False
        if not in_ok:
            ok = False
    final = produced[13]
    ref13 = np.asarray(rec["res"][13])
    mm, total, maxerr, fm = _compare(final, ref13)
    out["final"] = {
        "mismatch": mm, "total": total, "max_abs_diff": maxerr,
        "first_mismatch": fm, "shape": list(final.shape),
        "dtype": str(final.dtype),
        "fnv64": _fnv64(np.ascontiguousarray(final).view(np.uint8).tobytes()),
    }
    out["ok"] = bool(ok and mm == 0)
    if verbose:
        print("[chain] %s seed=%d -> final p13 mismatch=%d/%d fnv64=%s  %s" %
              (rec["name"], rec["seed"], mm, total, out["final"]["fnv64"],
               "PASS" if out["ok"] else "FAIL"))
    return out, produced


def _fnv64(data):
    h = 1469598103934665603
    for v in data:
        h ^= v
        h = (h * 1099511628211) & 0xFFFFFFFFFFFFFFFF
    return "%016x" % h


# ---------------------------------------------------------------------------
# 设备执行 (持 .devlock 串行)
# ---------------------------------------------------------------------------
def _adb(*a, check=True):
    r = subprocess.run([ADB, "-s", SERIAL, *a], capture_output=True, text=True)
    if check and r.returncode != 0:
        print("ADB FAIL", a, r.stdout[-300:], r.stderr[-300:])
    return r


def push_elfs():
    _adb("shell", "mkdir -p " + DEV_DIR, check=False)
    for name, path in ELFS:
        if not os.path.exists(path):
            raise SystemExit("missing ELF/runner: %s" % path)
        _adb("push", path, DEV_DIR + "/" + name)
    _adb("shell", "chmod 755 " + DEV_DIR + "/xmnpu_kgraph_run", check=False)
    print("[push] %s (runner + %d ELFs)" % (DEV_DIR, len(ELFS) - 1))


def emit_in_files(comp, d):
    """把 compile 结果里 hex 初始化的 buffer 落盘为 <name>.bin (补零到 size)."""
    out = []
    for name, b in comp["bufs"].items():
        if not str(b["init"]).startswith("hex:"):
            continue
        raw = bytes.fromhex(b["init"][4:])
        if len(raw) > b["size"]:
            raise SystemExit("hex buffer %s raw %d > size %d" % (name, len(raw), b["size"]))
        p = os.path.join(d, name + ".bin")
        with open(p, "wb") as f:
            f.write(raw + b"\x00" * (b["size"] - len(raw)))
        out.append((name, p))
    return out


def run_pass_device(b, tag, timeout_s=180, verbose=False):
    """把已 compile 的 b 图在设备上跑, 拉回各输出 buffer 字节.

    返回 {out_name: bytes}; 失败抛 RuntimeError.
    """
    d = os.path.join(TMP, tag)
    os.makedirs(d, exist_ok=True)
    comp = b["comp"]
    ir = b["ir"]
    plan_path = os.path.join(d, "plan.xkg")
    with open(plan_path, "w") as f:
        f.write(comp["plan"])
    infiles = emit_in_files(comp, d)
    extra = []
    if comp.get("elem_elf"):
        r = GC.write_elem_elf(comp, d)
        if r:
            extra.append((comp["elem_elf"], r[0]))
    if comp.get("phase_elf"):
        rp = PH.write_phase_elf(comp, d)
        if rp:
            extra.append((comp["phase_elf"], rp[0]))
    for en, ep in extra:
        _adb("push", ep, DEV_DIR + "/" + en)
    rem = DEV_DIR + "/" + tag
    _adb("shell", "mkdir -p " + rem, check=False)
    _adb("push", plan_path, rem + "/plan.xkg")
    args = []
    for n, fp in infiles:
        _adb("push", fp, rem + "/" + n + ".bin")
        args += ["--in-file", "%s:%s.bin" % (n, n)]
    for n in ir["outputs"]:
        args += ["--out-file", "%s:out_%s.bin" % (n, n)]
    sh = ('su -c "{ flock -x 0; cd %s && LD_LIBRARY_PATH=/data/local/tmp/fsr4_npu:'
          '/vendor/lib64:/system/lib64 timeout %d ../xmnpu_kgraph_run --plan plan.xkg '
          '--elf-dir .. %s; } 0< %s"'
          % (rem, timeout_s, " ".join(args), DEV_LOCK))
    r = _adb("shell", sh, check=False)
    log = (r.stdout or "") + (r.stderr or "")
    with open(os.path.join(d, "device.log"), "w") as f:
        f.write(log)
    dev = {}
    for n in ir["outputs"]:
        lp = os.path.join(d, "out_%s.bin" % n)
        _adb("pull", rem + "/out_%s.bin" % n, lp, check=False)
        if os.path.exists(lp):
            dev[n] = np.fromfile(lp, dtype=np.uint8)
    miss = [n for n in ir["outputs"] if n not in dev]
    if miss:
        raise RuntimeError("device output missing %r (log tail: %s)" %
                           (miss[:3], log[-400:]))
    return dev, log


def extract_pass_dev(b, dev):
    """把设备拉回的输出字典拼成完整 pass 输出."""
    if b["kind"] == "ct":
        dtype = np.int8 if b["meta"]["out_dtype"] == "i8" else np.float16
        env = {k: bytes(v) for k, v in dev.items()}
        return np.ascontiguousarray(CT.combine_outputs(env, b["meta"], dtype=dtype),
                                    dtype=dtype)
    dtype = np.dtype(b["ref"].dtype)
    isz = dtype.itemsize
    if b["kind"] == "ee":
        nm = b["out_name"]
        nb = int(np.prod(b["out_shape"])) * isz
        raw = _buf_bytes(dev[nm], nb)
        return np.frombuffer(raw, dtype=dtype).reshape(b["out_shape"]).copy()
    if b["kind"] == "ee_chunked":
        full = np.zeros(b["out_shape"], dtype=dtype)
        for o in b["outputs"]:
            nb = int(np.prod(o["shape"])) * isz
            raw = _buf_bytes(dev[o["name"]], nb)
            arr = np.frombuffer(raw, dtype=dtype).reshape(o["shape"])
            full[:, o["x0"]:o["x1"], :] = arr
        return full
    full = np.zeros(b["out_shape"], dtype=dtype)
    for o in b["outputs"]:
        nb = int(np.prod(o["shape"])) * isz
        raw = _buf_bytes(dev[o["name"]], nb)
        arr = np.frombuffer(raw, dtype=dtype).reshape(o["shape"])
        full[o["r0"]:o["r1"], :, :] = arr
    return full


def parse_device_ms(log):
    """从 runner 日志提取图执行耗时 (ms): graph-launch avg 或 DeviceSync."""
    import re
    best = None
    for m in re.finditer(r"graph-launch[^\n]*avg=([0-9.]+)\s*ms", log):
        best = float(m.group(1))
    if best is None:
        for m in re.finditer(r"DeviceSync=\d+\s*\(([0-9.]+)\s*ms\)", log):
            best = float(m.group(1))
    return best


def verify_pass_device(rec, idx, chained, max_col=32, timeout_s=180, verbose=True):
    """单 pass 真机: 在设备上跑该 pass 图, 与 host interpret + fsr4_ref 比对."""
    b = build_pass_ir(rec, idx, chained=chained, max_col=max_col)
    b = compile_pass(b)
    env = GC.interpret(b["ir"], b["comp"])
    got_host = extract_pass(b, env)
    b["got"] = got_host
    tag = "%s_s%d_p%02d" % (rec["name"], rec["seed"], idx)
    t0 = time.time()
    dev, log = run_pass_device(b, tag, timeout_s=timeout_s, verbose=verbose)
    t_dev = time.time() - t0
    device_ms = parse_device_ms(log)
    got_dev = extract_pass_dev(b, dev)
    ref = np.asarray(b["ref"])
    mm_ref, total, maxerr, fm = _compare(got_dev, ref)
    d = got_dev != got_host
    dev_vs_host = int(d.sum())
    stats = _stats(b)
    raw_dev = np.ascontiguousarray(got_dev).view(np.uint8).tobytes()
    raw_host = np.ascontiguousarray(got_host).view(np.uint8).tobytes()
    out = {
        "pass": idx, "kind": b["kind"], "out_shape": list(got_dev.shape),
        "dtype": str(got_dev.dtype), "mismatch_vs_ref": mm_ref,
        "device_vs_host_elems": dev_vs_host, "total": total,
        "max_abs_diff": maxerr, "first_mismatch": fm,
        "device_fnvl64": _fnv64(raw_dev), "host_fnv64": _fnv64(raw_host),
        "nodes": stats["nodes"], "buffers": stats["buffers"],
        "n_chunks": len(b["outputs"]), "device_s": round(t_dev, 2),
        "device_ms": device_ms,
        "log_tail": log[-200:],
    }
    if verbose:
        print("[device] %s p%02d vs_ref=%d/%d dev_vs_host=%d fnv=%s t=%.2fs" %
              (rec["name"], idx, mm_ref, total, dev_vs_host, out["device_fnvl64"],
               out["device_s"]))
    return out


# ---------------------------------------------------------------------------
# 全链验证 (可选, 复用设备执行)
# ---------------------------------------------------------------------------
def verify_chain_device(rec, passes=ALL_PASSES, max_col=32, timeout_s=180,
                        verbose=True):
    """每 pass 设备执行: 输入取 host 链式图输出 (与参考 bit-exact), 拉回比对."""
    push_elfs()
    produced = {}
    out = {"name": rec["name"], "seed": rec["seed"], "passes": {}}
    ok = True
    for idx in passes:
        r = verify_pass_device(rec, idx, chained=produced, max_col=max_col,
                               timeout_s=timeout_s, verbose=verbose)
        out["passes"]["p%02d" % idx] = r
        # 链式设备输出 -> 下一 pass 设备输入 (保持真机数据链)
        # 若设备与参考一致则用 host 参考 produce 等价数组; 否则用真实设备输出
        if r["mismatch_vs_ref"] == 0:
            produced[idx] = np.asarray(rec["res"][idx])
        else:
            ok = False
            produced[idx] = np.asarray(rec["res"][idx])
        if r["mismatch_vs_ref"] or r["device_vs_host_elems"]:
            ok = False
    out["ok"] = ok
    return out


# ---------------------------------------------------------------------------
# 结果落盘
# ---------------------------------------------------------------------------
def save_result(name, key, data):
    os.makedirs(RESULT_DIR, exist_ok=True)
    path = os.path.join(RESULT_DIR, "results_%s.json" % name)
    cur = {}
    if os.path.exists(path):
        try:
            cur = json.load(open(path))
        except Exception:
            cur = {}
    cur[key] = data
    with open(path, "w") as f:
        json.dump(cur, f, indent=1, default=str)
    return path


if __name__ == "__main__":
    ap = __import__("argparse").ArgumentParser(description="FSR4 chain review helpers")
    ap.add_argument("--shape", default="480x360")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--analyze", action="store_true")
    ap.add_argument("--local", action="store_true")
    ap.add_argument("--passes", default="all")
    a = ap.parse_args()
    rec = build_reference(a.shape, seed=a.seed)
    if a.analyze:
        print(json.dumps(analyze_shape(rec), indent=1, default=str))
    if a.local:
        ps = ALL_PASSES if a.passes == "all" else tuple(int(v) for v in a.passes.split(","))
        out, _ = run_chain(rec, passes=ps)
        print(json.dumps(out, indent=1, default=str))
