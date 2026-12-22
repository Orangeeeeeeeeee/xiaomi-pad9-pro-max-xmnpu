#!/usr/bin/env python3
"""FSR4 4.0.2 p9/p11/p13 真 exact CT2D 端到端图 (kc-fsr402-exact-ct2d, task-17).

每个 pass 的 FNB/CNB body (layers[:3]) 用 task-13 的自建 body 图构建器, 然后
接 2x2 stride-2 transposed conv (exactconv phases=1, OC=4*Cout) + 2x2 phase
交错 (gather f32) + 严格按 fsr4_ref 的 epilogue (f32/f16 舍入顺序):

  p9  (fasternet_block_ct2d_add, C=64 -> Cout=32, f32 acc -> i8):
      body(x=producer8) -> q_fnb
      -> exactconv P1 C=64 OC=128 (w_kind=s8 原始 i8 权重; f32 累加 == int32)
      -> gather f32 2x2 交错 -> acc spatial f32 [2H2,2W2,32]
      -> elem_affine(acc * ct_scale + b3, ct_scale=f32(f32(fnbScale)*wScale))
      -> skip: dense_s8_f32 -> elem_affine(* skip_scale) -> elem_affine(v + skip)
      -> elem_mul_f32(b=inv[oc], 前半 s0 / 后半 s1) -> stock_quant_f32_i8(scale=1)
      == fsr4_ref.run_fnb_ct2d -> int8

  p11 (fasternet_block_ct2d_add, C=32 -> Cout=16, f32 acc -> i8):
      同 p9, skip producer2; 输出单 scale (l3.out_scale 非 None)

  p13 (convnext_block_ct2d, C=16 -> Cout=8, f32 acc -> f16):
      body(x=producer12) -> q3
      -> exactconv P1 C=16 OC=32
      -> gather f32 交错 -> acc spatial f32 [2H2,2W2,8]
      -> elem_affine(acc * ct_scale) -> dense_f32_f16 -> tile_add_f16(bias16)
      == fsr4_ref.run_cnb_ct2d -> f16

说明:
  * 320x240 的 p11/p13 body 单块 conv 超过 stock 512KiB 边界 (p5+p6 >= 0x80000),
    本地/设备使用 body 行分块 (BE.build_*_chunked_ir) 并 host combine_outputs;
    64x40 单块。单 pass IR 的列分块 (chunked_cols=True) 用于设备 gather K<=64
    (320x240 W2=40 -> Wc=32/8); 单块 IR (chunked_cols=False) 用于本地 interpret.
  * exactconv 的 f32 累加等于 int32 累加: i8*i8 积与和 < 2^24, f32 整数精确.
  * p9/p11 的 v = acc*ct_scale + b3 与 v += skip*skip_scale 各自逐步 f32 舍入;
    inv scale 用 f32(1/scale) 乘法而非除法.
  * 可把 x/skip 重连到上游 buffer: build_pass_ir(pass_idx, x=None, x_shape=...,
    x_name="上游buf", skip_name="上游skipbuf") — 要求 row_chunked=False (64x40
    全链) ; 行分块/x_name 组合暂不支持。

用法:
  tools/mlvenv/bin/python tools/xmnpu_fsr402_exact_ct2d.py --build-elf
  tools/mlvenv/bin/python tools/xmnpu_fsr402_exact_ct2d.py --local-only
  tools/mlvenv/bin/python tools/xmnpu_fsr402_exact_ct2d.py --verify --shape 64x40
  tools/mlvenv/bin/python tools/xmnpu_fsr402_exact_ct2d.py --verify --shape both --passes 9,11,13
"""
import argparse
import copy
import hashlib
import json
import os
import subprocess
import sys
import time

import numpy as np

WS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FSR4 = os.path.join(WS, "tools/fsr4")
sys.path[:0] = [FSR4, os.path.join(WS, "tools")]

import fsr4_ref as R  # noqa: E402
import xmnpu_exactconv_ops as EO  # noqa: E402
import xmnpu_graph_compiler as GC  # noqa: E402
import xmnpu_kernels_exactconv as KX  # noqa: E402
import xmnpu_fsr402_body_e2e as BE  # noqa: E402

ADB = os.environ.get("ADB", "/usr/bin/adb")
SERIAL = os.environ.get("SERIAL", "192.168.233.158:5555")
RUNNER = os.path.join(WS, "tools/npu/out/xmnpu_kgraph_run")
DEV_DIR = "/data/local/tmp/fsr4_npu/xmnpu/fsr402_exact_ct2d"
DEV_LOCK = "/data/local/tmp/fsr4_npu/.devlock"
ART_DIR = os.path.join(WS, "artifacts/xmnpu/fsr402_exact_ct2d")
TMP = "/tmp/xmnpu_fsr402_exact_ct2d"
RESULT_PATH = os.path.join(ART_DIR, "results.json")

MODEL_PATH = BE.MODEL_PATH
BASE = BE.BASE
SHAPES = BE.SHAPES
ELF_NAME = "exact_ct2d.elf"
ELF_PATH = os.path.join(WS, "artifacts/xmnpu/kernels", ELF_NAME)

CT2D_PASSES = (9, 11, 13)
MODEL = None

ELFS = [
    ("xmnpu_kgraph_run", RUNNER),
    ("exact_ct2d.elf", ELF_PATH),
    ("exactconv.elf", os.path.join(WS, "artifacts/xmnpu/kernels/exactconv.elf")),
    ("convSplitHW.elf", os.path.join(WS, "artifacts/xmnpu/conv_raw/conv_16x16_c16_oc16_3x3_f16.elf")),
    ("elf30_gatherFloat.elf", os.path.join(WS, "artifacts/mac-analysis/kernels/elf30_gatherFloat.elf")),
    ("dense_cvt.elf", os.path.join(WS, "artifacts/xmnpu/kernels/dense_cvt.elf")),
    ("elem.elf", os.path.join(WS, "artifacts/xmnpu/kernels/elem.elf")),
    ("demo_add_f16_add.elf", os.path.join(WS, "artifacts/xmnpu/tile/elfs/demo_add_f16_add.elf")),
    ("quant.elf", os.path.join(WS, "artifacts/xmnpu/quantraw/quant.elf")),
]


def _model(model=None):
    global MODEL
    if model is not None:
        return model
    if MODEL is None:
        MODEL = BE.load_model(MODEL_PATH)
    return MODEL


def spec_for_pass(pass_idx, model=None):
    """CT2D exactconv spec: phases=1, A=s8 body output, B=s8 raw weights, out=f32."""
    m = _model(model)
    l3 = m["passes"][pass_idx]["layers"][3]
    w3 = R.load_ct2d_weight(l3["weights"], BASE)
    cout, ky, kx, cin = w3.shape
    return EO.ExactConvSpec(
        in_kind="s8", w_kind="s8", out_kind="f32", C=int(cin), OC=int(4 * cout),
        phases=1, phase_base=0, bias=False, post_scale=None, w_scale=1.0,
        weight_mode="replicated").norm()


def kernel_specs(model=None):
    m = _model(model)
    return [spec_for_pass(i, m) for i in CT2D_PASSES]


def build_elf_bytes(model=None):
    return EO.build_elf_bytes(kernel_specs(model))


def write_elf(path=None, model=None):
    path = path or ELF_PATH
    data = build_elf_bytes(model)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "wb") as f:
        f.write(data)
    return path, data


def spec_dict(spec):
    return {
        "in_kind": spec.in_kind, "w_kind": spec.w_kind, "out_kind": spec.out_kind,
        "C": spec.C, "OC": spec.OC, "phases": spec.phases, "phase_base": spec.phase_base,
        "bias": spec.bias, "post_scale": spec.post_scale, "w_scale": spec.w_scale,
        "weight_mode": spec.weight_mode,
    }


def pack_ct2d_weights(pass_idx, model=None):
    """(C, 4*Cout) int8 matrix: column g*Cout+f = raw[ky=g//2,kx=g%2,f,c], g=ky*2+kx."""
    m = _model(model)
    l3 = m["passes"][pass_idx]["layers"][3]
    w3 = R.load_ct2d_weight(l3["weights"], BASE)
    cout, ky, kx, cin = w3.shape
    if (ky, kx) != (2, 2):
        raise SystemExit("pass %d CT2D kernel %r unsupported (need 2x2)" % (pass_idx, (ky, kx)))
    W = np.empty((cin, 4 * cout), dtype=np.int8)
    for ky_ in range(2):
        for kx_ in range(2):
            g = ky_ * 2 + kx_
            W[:, g * cout:(g + 1) * cout] = np.ascontiguousarray(w3[:, ky_, kx_, :].T)
    return W


def _epi_params(pass_idx, model=None):
    m = _model(model)
    p = m["passes"][pass_idx]
    l2, l3 = p["layers"][2], p["layers"][3]
    w_scale = np.float32(l3["weights"]["scale"])
    b3 = R.load_bias(l3, BASE)
    out_f16 = str(l3.get("out_dtype", "int8")) == "float16"
    skip_prod = None
    skip_scale = None
    for inp in p.get("inputs", []):
        if inp.get("role") == "skip":
            skip_prod = int(inp["producer"])
            skip_scale = np.float32(inp["scale"])
            break
    if out_f16:
        if b3 is None:
            raise SystemExit("pass %d: f16 CT2D output expects bias" % pass_idx)
        ct_scale = np.float32(np.float32(p["scalars"]["cnbOutputScale"]) * w_scale)
        return {
            "out_kind": "f16", "ct_scale": ct_scale,
            "bias16": np.asarray(b3, dtype=np.float32).astype(np.float16),
            "skip_producer": skip_prod, "skip_scale": skip_scale,
            "inv": None, "bias": None,
        }
    fnb_scale = l2.get("out_scale")
    if fnb_scale is None:
        fnb_scale = p["scalars"].get("fnbOutputScale")
    if fnb_scale is None:
        raise SystemExit("pass %d: no fnbOutputScale" % pass_idx)
    ct_scale = np.float32(np.float32(fnb_scale) * w_scale)
    cout = int(l3["out_channels"])
    osc = l3.get("out_scale")
    if osc is not None:
        inv = np.full(cout, np.float32(1.0 / float(osc)), dtype=np.float32)
    else:
        if cout % 2:
            raise SystemExit("pass %d: grouped output scale needs even Cout=%d" % (pass_idx, cout))
        half = cout // 2
        inv = np.empty(cout, dtype=np.float32)
        inv[:half] = np.float32(1.0 / float(p["scalars"]["quantOutputScale0"]))
        inv[half:] = np.float32(1.0 / float(p["scalars"]["quantOutputScale1"]))
    return {
        "out_kind": "i8", "ct_scale": ct_scale,
        "bias": np.asarray(b3, dtype=np.float32) if b3 is not None else np.zeros(cout, np.float32),
        "inv": inv, "skip_producer": skip_prod, "skip_scale": skip_scale,
        "bias16": None,
    }


# ---------------------------------------------------------------------------
# IR 构造
# ---------------------------------------------------------------------------
class _IB:
    """IR 记住已有名字; 追加常量 hex 输入/节点, 自动生成唯一名字."""

    def __init__(self, ir):
        self.ir = ir
        self.counter = 0
        self.names = set()
        for it in ir.get("inputs", []):
            self.names.add(it["name"])
        for nd in ir.get("nodes", []):
            if nd.get("out"):
                self.names.add(nd["out"])
            for k in ("a", "b", "input"):
                v = nd.get(k)
                if isinstance(v, str):
                    self.names.add(v)
            if isinstance(nd.get("in"), list):
                self.names.update(v for v in nd["in"] if isinstance(v, str))
        self.names.update(ir.get("outputs", []))

    def new(self, prefix):
        while True:
            self.counter += 1
            nm = "%s%d" % (prefix, self.counter)
            if nm not in self.names:
                return nm

    def add_input_hex(self, name, raw):
        if name in self.names:
            raise SystemExit("duplicate IR name %r" % name)
        raw = bytes(raw)
        self.names.add(name)
        self.ir.setdefault("inputs", []).append(
            {"name": name, "bytes": len(raw), "init": "hex:" + raw.hex()})
        return name

    def new_hex(self, prefix, raw):
        return self.add_input_hex(self.new(prefix), raw)

    def add(self, nd):
        nd = dict(nd)
        out = nd.get("out")
        if out is None:
            out = self.new("n")
            nd["out"] = out
        elif out in self.names:
            raise SystemExit("duplicate IR output name %r" % out)
        self.names.add(out)
        self.ir.setdefault("nodes", []).append(nd)
        return out

    def gather(self, src, dims, axis, idxs, dtype):
        idxs = [int(v) for v in idxs]
        dims = [int(v) for v in dims]
        axis = int(axis) % len(dims)
        if idxs == list(range(dims[axis])):
            return src
        idx = np.asarray(idxs, dtype="<i4").tobytes()
        return self.add({
            "op": "gather", "dtype": dtype, "in": [src], "out": None,
            "dims": dims, "axis": axis, "K": len(idxs), "idx_hex": idx.hex(),
        })

    def elem_affine(self, a, b, L, ka=1.0, kb=0.0):
        nd = {
            "op": "elem_affine_f32", "a": a, "out": None, "len": int(L),
            "ka": float(ka), "kb": float(kb), "bias": 0.0,
            "lo": float("-inf"), "hi": float("inf"),
        }
        if b is not None:
            nd["b"] = b
        return self.add(nd)

    def const_f32(self, prefix, arr):
        a = np.ascontiguousarray(arr, dtype="<f4")
        return self.new_hex(prefix, a.tobytes())

    def const_f16(self, prefix, arr):
        a = np.ascontiguousarray(arr, dtype="<f2")
        return self.new_hex(prefix, a.tobytes())


def _rewire_input(ir, old, new):
    for nd in ir.get("nodes", []):
        if isinstance(nd.get("in"), list):
            nd["in"] = [new if v == old else v for v in nd["in"]]
        for k in ("a", "b", "input"):
            if nd.get(k) == old:
                nd[k] = new
    for k in ("outputs",):
        if old in ir.get(k, []):
            raise SystemExit("cannot rewire graph output %r" % old)
    ir["inputs"] = [it for it in ir.get("inputs", []) if it["name"] != old]


def _col_chunks(w, max_col):
    out = []
    x = 0
    while x < w:
        x1 = min(x + max_col, w)
        out.append((x, x1))
        x = x1
    return out


def _skip_slice_src(ib, skip, skip_name, skip_shape, h, w, cout, r0, r1, x0, x1):
    """返回本 chunk 的 skip i8 buffer 名 (空间 [2hc,2Wc,Cout])."""
    hc = r1 - r0
    if skip_name is not None:
        full = [2 * h, 2 * w, cout]
        # Gather the column slice first, then the row slice.  Stock gather's
        # per-slice TMA output box (inner*K bytes) must stay <128KiB: with the
        # old row-first order the first gather (axis=0 on the full skip) had
        # inner=2w*cout=2560, K=2hc=60 -> 153600 B, which hits StreamSync=14
        # on device (reproduced in isolation: inner=2560,K=60 FAIL;
        # inner=2048,K=60 PASS; inner=2560,K=32 PASS).  Column-first makes
        # the row gather's box 2hc*(2Wc*cout) = 60*64*16 = 61440 B while the
        # column gather's per-slice box is only cout*2Wc = 1024 B (outer=2h).
        src = ib.gather(skip_name, full, 1, list(range(2 * x0, 2 * x1)), "i8")
        src = ib.gather(src, [2 * h, 2 * (x1 - x0), cout], 0,
                        list(range(2 * r0, 2 * r1)), "i8")
        return src
    if skip is None:
        raise SystemExit("pass requires skip tensor (pass 9/11); got skip=None")
    sk = np.ascontiguousarray(skip[2 * r0:2 * r1, 2 * x0:2 * x1, :], dtype=np.int8)
    return ib.new_hex("skip", sk.tobytes())


def _add_ct2d_branch(ib, body_src, hc, Wc, pass_idx, spec, Wmat, epi,
                     skip_src, elf):
    """body output (i8 [hc,Wc,C]) -> CT2D exactconv -> interleave -> epilogue."""
    oc = spec.OC
    R_ = 512 // oc
    n_pix = hc * Wc
    n_eff = ((n_pix + R_ - 1) // R_) * R_
    n_blocks = n_eff // R_
    B = EO.pack_b(spec, [Wmat], None, n_blocks)
    b_name = ib.new_hex("ctb", B)
    conv = ib.add({
        "op": "exactconv", "in": [body_src, b_name], "out": None,
        "n_pix": int(n_eff), "spec": spec_dict(spec), "elf": elf,
    })
    src = conv
    if n_eff != n_pix:
        # 最后一块 body 像素数不整除 R: 多余输出行丢弃.
        src = ib.gather(src, [1, n_eff, oc], 1, list(range(n_pix)), "f32")
    cout = oc // 4
    w2 = 2 * Wc
    idx = [(j % Wc) * 2 + (j // Wc) for j in range(w2)]
    inter = ib.gather(src, [hc, w2, 2 * cout], 1, idx, "f32")
    L = n_pix * oc
    N = ((L + 511) // 512) * 512

    def tile(vec, n, dtype):
        vec = np.asarray(vec, dtype=dtype)
        if vec.ndim != 1 or n % vec.size:
            raise SystemExit("tile: N=%d not divisible by vec size %d" % (n, vec.size))
        return np.tile(vec, n // vec.size)

    if epi["out_kind"] == "i8":
        bvec = tile(epi["bias"], N, np.float32)
        bbuf = ib.const_f32("bias", bvec)
        # v = round(acc*ct_scale + bias): t1=round(acc*k); t2=bias; add rounded
        v = ib.elem_affine(inter, bbuf, L, ka=float(epi["ct_scale"]), kb=1.0)
        sf = ib.add({"op": "dense_s8_f32", "in": [skip_src], "out": None, "len": int(L)})
        ss = ib.elem_affine(sf, None, L, ka=float(epi["skip_scale"]))
        # v += skip_scaled (both operands *1 exact, add rounded)
        v2 = ib.elem_affine(v, ss, L, ka=1.0, kb=1.0)
        inv = tile(epi["inv"], N, np.float32)
        inv_name = ib.const_f32("inv", inv)
        vq = ib.add({
            "op": "elem_mul_f32", "a": v2, "b": inv_name, "out": None,
            "len": int(L), "bias": 0.0, "lo": float("-inf"), "hi": float("inf"),
        })
        y = ib.add({
            "op": "stock_quant_f32_i8", "in": [vq], "out": None, "len": int(L),
            "W": 16, "R": int(L // 16), "scale": 1.0, "zp": 0, "scale_dtype": "f32",
        })
        return y, (2 * hc, 2 * Wc, cout)
    # f16 输出: a16 = f16(round(acc*ct_scale)); out = f16(a16 + b16)
    t1 = ib.elem_affine(inter, None, L, ka=float(epi["ct_scale"]))
    a16 = ib.add({"op": "dense_f32_f16", "in": [t1], "out": None, "len": int(L)})
    b16 = tile(epi["bias16"], N, np.float16)
    b16_name = ib.const_f16("b16", b16)
    y = ib.add({
        "op": "tile_add_f16", "in": [a16, b16_name], "out": None, "len": int(L),
    })
    return y, (2 * hc, 2 * Wc, cout)


def build_pass_ir(pass_idx, x=None, skip=None, *, x_name=None, skip_name=None,
                  x_shape=None, row_chunked=False, chunked_cols=False, max_col=32,
                  base=BASE, elf=ELF_NAME, model=None, skip_shape=None):
    """构造 pass_idx (9/11/13) 的真 exact CT2D 图 IR, 返回 (ir, meta).

    x: 数组 (h,w,C) int8 或 shape 元组; 若给 x_name 则可传 x=None + x_shape=...
       (x_name 非 None 要求 row_chunked=False, body 输入 x 重连到上游 buffer).
    skip: 数组 [2h,2w,Cout] int8 (静态嵌入 hex); 或给 skip_name 重连上游 buffer.
    row_chunked: 320x240 需要 True (body conv 超 512KiB); x_name 不支持.
    chunked_cols: 列分块 (设备 gather K<=64, 320x240 W2=40 -> Wc=32/8).
    返回 meta: chunks (r0,r1,x0,x1,hc,Wc,name,shape), outputs, full_shape,
    out_dtype, external_inputs 等。
    """
    m = _model(model)
    p = m["passes"][pass_idx]
    op = str(p.get("op"))
    if "fasternet" in op:
        kind, body_op = "fnb", "fasternet_block"
    elif "convnext" in op:
        kind, body_op = "cnb", "convnext_block"
    else:
        raise SystemExit("pass %d op=%r is not a CT2D pass" % (pass_idx, op))
    if x is None:
        if x_name is None or x_shape is None:
            raise SystemExit("build_pass_ir: need x array/shape or x_name+x_shape")
        xa = np.zeros(tuple(x_shape), dtype=np.int8)
    elif isinstance(x, (tuple, list)):
        xa = np.zeros(tuple(x), dtype=np.int8)
    else:
        xa = np.ascontiguousarray(x, dtype=np.int8)
    if xa.ndim != 3:
        raise SystemExit("x must be (H,W,C)")
    h, w, c = xa.shape
    if x_name is not None and row_chunked:
        raise SystemExit("x_name reconnect is not supported with row_chunked=True "
                         "(use row_chunked=False + embedded x, or split rows outside)")
    m2 = copy.deepcopy(m)
    p2 = m2["passes"][pass_idx]
    p2["op"] = body_op
    p2["layers"] = list(p2["layers"][:3])
    if row_chunked:
        if kind == "fnb":
            body_ir, oshape, row_chunks = BE.build_fnb_chunked_ir(m2, pass_idx, xa)
        else:
            body_ir, oshape, row_chunks = BE.build_cnb_chunked_ir(m2, pass_idx, xa)
    else:
        if kind == "fnb":
            body_ir, oshape = BE.build_fnb_ir(m2, pass_idx, xa)
        else:
            body_ir, oshape = BE.build_cnb_ir(m2, pass_idx, xa)
        row_chunks = [(0, h)]
    if tuple(oshape[:2]) != (h, w):
        raise SystemExit("body output shape %r vs input (%d,%d,%d)" % (oshape, h, w, c))
    if len(body_ir["outputs"]) != len(row_chunks):
        raise SystemExit("body outputs %d != row chunks %d" % (len(body_ir["outputs"]), len(row_chunks)))
    # 上游名字不能与 body 内部 buffer 冲突 (x 本身除外, 会被重连).
    internal = set()
    for nd in body_ir["nodes"]:
        if nd.get("out") and nd["out"] != "x":
            internal.add(nd["out"])
        for k in ("a", "b", "input"):
            v = nd.get(k)
            if isinstance(v, str) and v != "x":
                internal.add(v)
        if isinstance(nd.get("in"), list):
            internal.update(v for v in nd["in"] if isinstance(v, str) and v != "x")
    for it in body_ir.get("inputs", []):
        if it["name"] != "x":
            internal.add(it["name"])
    for ext in (x_name, skip_name):
        if ext is not None and ext in internal:
            raise SystemExit("external input name %r collides with body IR name" % ext)
    if x_name is not None:
        _rewire_input(body_ir, "x", x_name)

    spec = spec_for_pass(pass_idx, m)
    Wmat = pack_ct2d_weights(pass_idx, m)
    epi = _epi_params(pass_idx, m)
    cout = spec.OC // 4
    if epi["out_kind"] == "i8":
        if skip is None and skip_name is None:
            raise SystemExit("pass %d needs skip (producer %r)" %
                             (pass_idx, epi["skip_producer"]))
        if skip is not None:
            skip = np.ascontiguousarray(skip, dtype=np.int8)
            if skip.shape != (2 * h, 2 * w, cout):
                raise SystemExit("skip shape %r != (%d,%d,%d)" %
                                 (skip.shape, 2 * h, 2 * w, cout))
        elif skip_shape is not None and tuple(skip_shape) != (2 * h, 2 * w, cout):
            raise SystemExit("skip_shape %r != (%d,%d,%d)" %
                             (skip_shape, 2 * h, 2 * w, cout))

    ib = _IB(body_ir)
    if x_name is not None and x_name not in {it["name"] for it in body_ir.get("inputs", [])}:
        body_ir.setdefault("inputs", []).append(
            {"name": x_name, "bytes": int(xa.size), "init": "zero"})
    if skip_name is not None:
        if skip_name in ib.names:
            raise SystemExit("external skip name %r collides with body IR name" % skip_name)
        body_ir.setdefault("inputs", []).append(
            {"name": skip_name, "bytes": int(2 * h * 2 * w * cout), "init": "zero"})
        ib.names.add(skip_name)
    col_chunks = _col_chunks(w, max_col) if chunked_cols else [(0, w)]
    records = []
    outputs = []
    for bi, (r0, r1) in enumerate(row_chunks):
        hc = r1 - r0
        body_out = body_ir["outputs"][bi]
        for (x0, x1) in col_chunks:
            Wc = x1 - x0
            if Wc < w:
                bsrc = ib.gather(body_out, [hc, w, c], 1, list(range(x0, x1)), "i8")
            else:
                bsrc = body_out
            skip_src = None
            if epi["out_kind"] == "i8":
                skip_src = _skip_slice_src(ib, skip, skip_name, skip_shape,
                                          h, w, cout, r0, r1, x0, x1)
            out_name, osh = _add_ct2d_branch(ib, bsrc, hc, Wc, pass_idx, spec,
                                            Wmat, epi, skip_src, elf)
            outputs.append(out_name)
            records.append({
                "index": len(records), "r0": r0, "r1": r1, "hc": hc,
                "x0": x0, "x1": x1, "Wc": Wc, "name": out_name,
                "shape": tuple(int(v) for v in osh),
            })
    body_ir["outputs"] = outputs
    ext_inputs = []
    if x_name is not None:
        ext_inputs.append(x_name)
    if skip_name is not None and epi["out_kind"] == "i8":
        ext_inputs.append(skip_name)
    meta = {
        "pass": int(pass_idx), "op": op, "kind": kind,
        "kernel": EO.kernel_name(spec), "elf": elf,
        "out_dtype": epi["out_kind"], "full_shape": (2 * h, 2 * w, cout),
        "chunks": records, "outputs": outputs, "external_inputs": ext_inputs,
        "row_chunked": bool(row_chunked), "chunked_cols": bool(chunked_cols),
        "x_name": x_name, "skip_name": skip_name,
        "x_shape": (h, w, c), "n_pix": h * w,
        "ct_scale": float(epi["ct_scale"]),
        "nodes": len(body_ir["nodes"]), "inputs": len(body_ir["inputs"]),
    }
    BE.validate_unique_ir_names(
        body_ir, allow_multi_out=("copy2d", "gather"),
        what="CT2D pass %d IR (row_chunked=%s)" % (pass_idx, row_chunked))
    return body_ir, meta


def combine_outputs(env, meta, dtype=None):
    """把列/行分块输出拼回完整空间张量 [2H,2W,Cout]."""
    if dtype is None:
        dtype = np.int8 if meta["out_dtype"] == "i8" else np.float16
    full = np.zeros(meta["full_shape"], dtype=dtype)
    itemsize = np.dtype(dtype).itemsize
    for ch in meta["chunks"]:
        v = env[ch["name"]]
        nbytes = int(np.prod(ch["shape"])) * itemsize
        if isinstance(v, np.ndarray):
            raw = v[:nbytes].tobytes()
        else:
            raw = bytes(v)[:nbytes]
        arr = np.frombuffer(raw, dtype=dtype).reshape(ch["shape"])
        full[2 * ch["r0"]:2 * ch["r1"], 2 * ch["x0"]:2 * ch["x1"], :] = arr
    return full


# ---------------------------------------------------------------------------
# 参考 / 本地测试
# ---------------------------------------------------------------------------
def skip_producer(pass_idx, model=None):
    m = _model(model)
    for inp in m["passes"][pass_idx].get("inputs", []):
        if inp.get("role") == "skip":
            return int(inp["producer"])
    return None


def input_producer(pass_idx, model=None):
    m = _model(model)
    for inp in m["passes"][pass_idx].get("inputs", []):
        if inp.get("role") == "input":
            return int(inp["producer"])
    raise SystemExit("pass %d has no input producer" % pass_idx)


def reference_pass(pass_idx, model, x, skip=None, base=BASE):
    """fsr4_ref 真 exact 参考 (run_fnb_ct2d / run_cnb_ct2d); 返回 (out, scales)."""
    p = model["passes"][pass_idx]
    if "fasternet" in str(p.get("op")):
        return R.run_fnb_ct2d(x, skip, p["layers"], p["scalars"], p["inputs"], base)
    if "convnext" in str(p.get("op")):
        return R.run_cnb_ct2d(x, p["layers"], p["scalars"], base)
    raise SystemExit("pass %d op=%r not CT2D" % (pass_idx, p.get("op")))


def load_case(shape_name, seed=None):
    """加载 npz 输入 + 各 pass 输出; seed 非 None 时用 fsr4_ref 重跑整网."""
    if shape_name in SHAPES:
        _R, _AP, model, base, x_in, res = KX._load_model_and_inputs(SHAPES[shape_name])
        if seed is not None:
            x_in = R.make_input(x_in.shape[1], x_in.shape[0], seed)
            res, _, _ = R.run_model(model, base, x_in, verbose=False)
        return model, base, x_in, res
    # Generic WxH (e.g. 480x360/640x480/960x544): use the saved exact ref npz
    # when present (fast, same golden arrays as fsr4_ref.run_model), else run
    # the reference once for the requested seed.
    try:
        w_s, h_s = shape_name.lower().split("x")
        W, H = int(w_s), int(h_s)
    except Exception:
        raise SystemExit("unknown shape %r" % shape_name)
    if W % 8 or H % 8:
        raise SystemExit("shape %s: fsr4_ref requires W%%8==0 and H%%8==0" % shape_name)
    if seed is None:
        seed = 0
    model = BE.load_model(MODEL_PATH)
    base = BASE
    npz_path = os.path.join(WS, "artifacts/xmnpu/fsr402_scale",
                            "ref_%s_seed%d.npz" % (shape_name, seed))
    if os.path.exists(npz_path):
        z = np.load(npz_path)
        x_in = np.asarray(z["input"], dtype=np.float16)
        res = [np.asarray(z["pass%02d" % i]) for i in range(14)]
        return model, base, x_in, res
    x_in = R.make_input(W, H, seed)
    res, _, _ = R.run_model(model, base, x_in, verbose=False)
    return model, base, x_in, res


def case_tensors(pass_idx, model, res):
    x = np.asarray(res[input_producer(pass_idx, model)], dtype=np.int8)
    sp = skip_producer(pass_idx, model)
    skip = np.asarray(res[sp], dtype=np.int8) if sp is not None else None
    return x, skip


def run_local_pass(pass_idx, shape_name="64x40", seed=None, row_chunked=None,
                   chunked_cols=False, max_col=32, verbose=False):
    model, base, x_in, res = load_case(shape_name, seed=seed)
    x, skip = case_tensors(pass_idx, model, res)
    if row_chunked is None:
        # 320x240 p11/p13 单块超 512KiB; 统一用行分块 (p9 也一致).
        row_chunked = (shape_name == "320x240")
    ir, meta = build_pass_ir(pass_idx, x, skip, row_chunked=row_chunked,
                             chunked_cols=chunked_cols, max_col=max_col, model=model)
    t0 = time.time()
    comp = GC.compile_graph(ir)
    env = GC.interpret(ir, comp)
    got = combine_outputs(env, meta)
    ref, scales = reference_pass(pass_idx, model, x, skip, base)
    ref = np.asarray(ref, dtype=got.dtype)
    if ref.shape != got.shape:
        raise SystemExit("shape mismatch got %r ref %r" % (got.shape, ref.shape))
    diff = got != ref
    rec = {
        "pass": pass_idx, "shape": shape_name, "seed": seed,
        "mismatch": int(diff.sum()), "total": int(got.size),
        "out_shape": list(got.shape), "dtype": str(got.dtype),
        "row_chunked": bool(row_chunked), "chunked_cols": bool(chunked_cols),
        "chunks": len(meta["chunks"]), "nodes": len(ir["nodes"]),
        "inputs": len(ir["inputs"]), "kernel": meta["kernel"],
        "elem_elf": comp.get("elem_elf"), "seconds": round(time.time() - t0, 2),
    }
    if rec["mismatch"]:
        idx = np.argwhere(diff)
        rec["first_mismatch"] = [
            {"at": [int(v) for v in idx[0]], "got": float(got[tuple(idx[0])]),
             "ref": float(ref[tuple(idx[0])])}
        ]
    if verbose:
        print("[%s%s] p%d local exact CT2D: mismatch=%d/%d shape=%s chunks=%d nodes=%d"
              % (shape_name, "" if seed is None else " seed%d" % seed, pass_idx,
                 rec["mismatch"], rec["total"], tuple(got.shape),
                 rec["chunks"], rec["nodes"]))
    return rec, ir, meta, comp, env


def run_local(shape_name="64x40", seed=None, passes=CT2D_PASSES, verbose=True):
    out = {"shape": shape_name, "seed": seed, "passes": {}}
    for idx in passes:
        rec, _, _, _, _ = run_local_pass(idx, shape_name, seed=seed, verbose=verbose)
        out["passes"]["p%d" % idx] = rec
    return out


# ---------------------------------------------------------------------------
# 设备执行
# ---------------------------------------------------------------------------
def _adb(*a, check=True):
    r = subprocess.run([ADB, "-s", SERIAL, *a], capture_output=True, text=True)
    if check and r.returncode != 0:
        print("ADB FAIL", a, r.stdout[-400:], r.stderr[-400:])
    return r


def push_base_elfs():
    _adb("shell", "mkdir -p " + DEV_DIR, check=False)
    for name, path in ELFS:
        if not os.path.exists(path):
            raise SystemExit("missing ELF/runner: %s" % path)
        _adb("push", path, DEV_DIR + "/" + name)
    _adb("shell", "chmod 755 " + DEV_DIR + "/xmnpu_kgraph_run", check=False)
    print("[push] %s (runner + %d ELFs)" % (DEV_DIR, len(ELFS) - 1))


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


def _fnv64(data):
    h = 1469598103934665603
    for v in data:
        h ^= v
        h = (h * 1099511628211) & 0xFFFFFFFFFFFFFFFF
    return "%016x" % h


def verify_device(shape_name="64x40", seed=None, passes=CT2D_PASSES, verbose=True):
    """真机跑 p9/p11/p13 图, 对拍 fsr4_ref 真 exact 与 host interpret."""
    model, base, x_in, res = load_case(shape_name, seed=seed)
    push_base_elfs()
    rec = {"shape": shape_name, "seed": seed, "passes": {}}
    for idx in passes:
        # 设备: 320x240 用列分块 (K<=64) + body 行分块; 64x40 单块.
        chunked_cols = (shape_name == "320x240")
        row_chunked = (shape_name == "320x240")
        rec_l, ir, meta, comp, env = run_local_pass(
            idx, shape_name, seed=seed, row_chunked=row_chunked,
            chunked_cols=chunked_cols, verbose=False)
        tag = "%s%s_p%02d" % (shape_name, "" if seed is None else "_s%d" % seed, idx)
        d = os.path.join(TMP, tag)
        os.makedirs(d, exist_ok=True)
        plan_path = os.path.join(d, "plan.xkg")
        with open(plan_path, "w") as f:
            f.write(comp["plan"])
        infiles = emit_in_files(comp, d)
        extra_elfs = []
        if comp.get("elem_elf"):
            r = GC.write_elem_elf(comp, d)
            if r and r[0] not in [e[1] for e in ELFS]:
                extra_elfs.append((comp["elem_elf"], r[0]))
        for en, ep in extra_elfs:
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
        sh = ('su -c "{ flock -x 0; cd %s && LD_LIBRARY_PATH=/data/local/tmp/fsr4_npu:/vendor/lib64:/system/lib64 '
              'timeout 240 ../xmnpu_kgraph_run --plan plan.xkg --elf-dir .. %s; } 0< %s"'
              % (rem, " ".join(args), DEV_LOCK))
        t0 = time.time()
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
        if not all(n in dev for n in ir["outputs"]):
            rec["passes"]["p%d" % idx] = {
                "error": "device output missing", "log": log[-600:],
                "chunks": len(meta["chunks"]), "nodes": len(ir["nodes"])}
            if verbose:
                print("[%s%s] p%d DEVICE ERROR: output missing (%s)"
                      % (shape_name, "" if seed is None else " seed%d" % seed, idx, log[-240:]))
            continue
        host_full = combine_outputs(env, meta)
        dev_full = combine_outputs(dev, meta)
        x, skip = case_tensors(idx, model, res)
        ref, _ = reference_pass(idx, model, x, skip, base)
        ref = np.asarray(ref, dtype=dev_full.dtype)
        diff_dev_host = int((dev_full != host_full).sum())
        diff_ref = int((dev_full != ref).sum())
        pr = {
            "mismatch_vs_ref": diff_ref, "total": int(dev_full.size),
            "device_vs_host_elems": diff_dev_host,
            "device_fnv64": _fnv64(dev_full.tobytes()),
            "host_fnv64": _fnv64(host_full.tobytes()),
            "ref_fnv64": _fnv64(ref.tobytes()),
            "out_shape": list(dev_full.shape), "dtype": str(dev_full.dtype),
            "chunks": len(meta["chunks"]), "nodes": len(ir["nodes"]),
            "incount": len(infiles), "plan_bytes": len(comp["plan"]),
            "seconds": round(time.time() - t0, 1),
            "kernel": meta["kernel"],
        }
        rec["passes"]["p%d" % idx] = pr
        if verbose:
            print("[%s%s] p%d device exact CT2D: vs_ref=%d/%d dev_vs_host=%d fnv64=%s"
                  % (shape_name, "" if seed is None else " seed%d" % seed, idx,
                     diff_ref, int(dev_full.size), diff_dev_host, pr["device_fnv64"]))
    return rec


def _merge_results(new):
    os.makedirs(ART_DIR, exist_ok=True)
    data = {}
    if os.path.exists(RESULT_PATH):
        try:
            data = json.load(open(RESULT_PATH))
        except Exception:
            data = {}
    for shape, rec in new.items():
        data[shape] = rec
    json.dump(data, open(RESULT_PATH, "w"), indent=1)
    return data


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--build-elf", action="store_true", help="构建 exact_ct2d.elf")
    ap.add_argument("--local-only", action="store_true", help="只本地 interpret 对拍")
    ap.add_argument("--verify", action="store_true", help="真机验证 (adb + flock)")
    ap.add_argument("--shape", default="both", choices=("64x40", "320x240", "both"))
    ap.add_argument("--passes", default="9,11,13", help="逗号分隔 pass 索引")
    ap.add_argument("--extra-seed", type=int, default=None, help="额外随机输入 seed")
    ap.add_argument("--chunked-cols", action="store_true", help="本地也强制列分块")
    a = ap.parse_args(argv)
    if a.build_elf:
        action = "write_elf"
    action = "write_elf" if a.build_elf else ("verify" if a.verify else "local")
    if a.build_elf:
        path, data = write_elf()
        print("wrote %s (%d bytes md5=%s)" % (path, len(data), hashlib.md5(data).hexdigest()))
        if not a.verify and not a.local_only and a.shape == "both" and a.passes == "9,11,13":
            return 0
    shapes = ["64x40", "320x240"] if a.shape == "both" else [a.shape]
    passes = tuple(int(x) for x in a.passes.split(",") if x.strip() != "")
    os.makedirs(ART_DIR, exist_ok=True)
    results = {}
    for sh in shapes:
        for seed in ([None] + ([a.extra_seed] if a.extra_seed is not None else [])):
            key = sh if seed is None else "%s_seed%d" % (sh, seed)
            if a.verify:
                results[key] = verify_device(sh, seed=seed, passes=passes)
            else:
                out = {"shape": sh, "seed": seed, "passes": {}}
                for idx in passes:
                    rec, _, _, _, _ = run_local_pass(
                        idx, sh, seed=seed, chunked_cols=a.chunked_cols, verbose=True)
                    out["passes"]["p%d" % idx] = rec
                results[key] = out
    bad = []
    for key, rec in results.items():
        for pn, pr in rec["passes"].items():
            mm = pr.get("mismatch", pr.get("mismatch_vs_ref"))
            if pr.get("error") or mm != 0:
                bad.append((key, pn, pr.get("error") or mm))
    _merge_results(results)
    if action == "verify":
        print("RESULT:", "ALL PASS (device bit-exact vs fsr4_ref exact)" if not bad else "FAIL %r" % bad)
    else:
        print("RESULT:", "ALL PASS (host interpret bit-exact vs fsr4_ref exact)" if not bad else "FAIL %r" % bad)
    if bad:
        sys.exit(1)


if __name__ == "__main__":
    main()
