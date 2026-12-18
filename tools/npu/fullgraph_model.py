#!/usr/bin/env python3
"""fullgraph_model.py - CPU model of the no-CPU-glue full-NPU rewrite of FSR 4.1.2 Lite.

Builds the 27-op int8 graph (15 conv + 3 relu + 6 add_shift + 2 concat + 1 d2s_add)
from *NPU primitives* (xnnl Conv / Concat / Transpose / Activation / Quantize and the
AddQuant/DequantAdd kernel-node family) and checks the result bit-exactly against the
current `tools/npu/lite_ref.py:run_lite`.

Every primitive is modelled with NPU arithmetic semantics, not reference arithmetic:
  * conv          : exact int acc, SDP epilogue  out = clamp_i8(RNE(acc*2^-shift + b*2^-shift))
                    (cross-checked against a float32 SDP emulation, see --diag)
  * add kernel    : dequantized to fp16 (or fp32) -> add -> quantize RNE -> clamp int8
  * relu          : int8 -> HALF (identity 1x1 conv) -> unary RELU(HALF) -> quantize HALF->int8
                    or: int8 -> HALF -> quantize HALF->uint8 (clamp [0,255]) -> reinterpret as int8
  * concat        : byte concat (int8 direct, or the HALF/FLOAT fallback route)
  * d2s           : one 4D transpose on the int8 tensor (or HALF fallback route)
Full rationale + proofs: notes/xnnl-fullgraph-design.md.

Usage:
  python3 tools/npu/fullgraph_model.py                 # 8x12, 16x16, 64x40 (+diagnostics)
  python3 tools/npu/fullgraph_model.py --large         # also 540x960
  python3 tools/npu/fullgraph_model.py --emit-table    # dump NPU op table for the primary plan
  python3 tools/npu/fullgraph_model.py --plans P1-addquant-act,P2-convadd-u8
"""
import argparse
import hashlib
import importlib.util
import json
import struct
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = HERE / "out"


def load_lite_ref():
    spec = importlib.util.spec_from_file_location("lite_ref", str(HERE / "lite_ref.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ref = load_lite_ref()
rne_div_pow2 = ref.rne_div_pow2
clamp_i8 = ref.clamp_i8
F16 = np.float16
F32 = np.float32

# ----------------------------------------------------------------------------
# primitive-level statistics / diagnostics
# ----------------------------------------------------------------------------
class Stats:
    def __init__(self):
        self.counts = {}
        self.padded_convs = []   # (logical, H, W, Hp, Wp)
        self.max_abs_acc = 0
        self.fp32_mismatch = 0
        self.add_checks = 0
        self.add_mismatch = 0
        self.rows = []           # full op table (only filled when table=True)

    def hit(self, name, n=1):
        self.counts[name] = self.counts.get(name, 0) + n


# ----------------------------------------------------------------------------
# NPU primitives
# ----------------------------------------------------------------------------
def _conv_acc(x, w, pad, stride):
    """Exact int64 conv accumulation. w: int8 [OC,IC,KH,KW]. x: int8 [H,W,IC]."""
    H, W, C = x.shape
    OC, IC, KH, KW = w.shape
    assert IC == C, (IC, C)
    OH = (H + 2 * pad - KH) // stride + 1
    OW = (W + 2 * pad - KW) // stride + 1
    xf = x.astype(np.float64)
    if pad:
        xf = np.pad(xf, ((pad, pad), (pad, pad), (0, 0)))
    acc = np.zeros((OH, OW, OC), dtype=np.float64)
    for ky in range(KH):
        for kx in range(KW):
            xs = xf[ky:ky + OH * stride:stride, kx:kx + OW * stride:stride, :].reshape(OH * OW, C)
            w2 = w[:, :, ky, kx].astype(np.float64).T          # [IC, OC]
            acc += (xs @ w2).reshape(OH, OW, OC)
    ai = np.rint(acc).astype(np.int64)
    assert np.array_equal(acc, ai.astype(np.float64)), "accumulator left exact int range"
    return ai


def npu_conv_i8(x, w, b, shift, stride=1, pad=0, stats=None, logical=""):
    """xnnlConvCreateGraph, int8 in/w -> int8 out, SDP epilogue.

    SDP computes  out = clamp_i8(RNE((acc * xs[oc] + xb[oc]) * cs))
    with xs[oc] = 2^-shift, xb[oc] = bias[oc] * 2^-shift, cs = 1 (the working config
    verified bit-exact on device: in_scale=1, w per-chn scale 2^-shift, bias in xBias).
    """
    acc = _conv_acc(x, w, pad, stride)
    tot = acc + np.asarray(b, dtype=np.int64)[None, None, :]
    out = clamp_i8(rne_div_pow2(tot, shift))
    if stats is not None:
        stats.hit("conv")
        stats.max_abs_acc = max(stats.max_abs_acc, int(np.abs(tot).max()))
        # float32 SDP emulation cross-check: xs=2^-shift, xb=b*2^-shift, cs=1
        xs = F32(2.0 ** -shift)
        xb = (np.asarray(b, dtype=F32) * xs).astype(F32)
        t = (acc.astype(F32) * xs + xb[None, None, :]).astype(F32)
        out32 = clamp_i8(np.rint(t.astype(np.float64)))
        stats.fp32_mismatch += int((out32 != out).sum())
    return out


def npu_conv_graph(x, w, b, shift, stride=1, pad=0, stats=None, logical=""):
    """Conv graph node with the runtime's storage-padding workaround.

    NPU conv tiling rejects some (H,W) (e.g. 3x3 at H=270 -> pad to 272). The input
    storage is zero-extended at the bottom/right to the next multiple of 4, the conv
    runs on the padded storage and the valid OHxOW region is cropped. The extra storage
    rows/cols never touch a valid output (conv pads with zeros), so this is exact.
    """
    H, W, C = x.shape
    KH, KW = w.shape[2], w.shape[3]
    OH = (H + 2 * pad - KH) // stride + 1
    OW = (W + 2 * pad - KW) // stride + 1
    Hp = (H + 3) // 4 * 4
    Wp = (W + 3) // 4 * 4
    xp = x
    if (Hp, Wp) != (H, W):
        xp = np.zeros((Hp, Wp, C), dtype=np.int8)
        xp[:H, :W] = x
        if stats is not None:
            stats.padded_convs.append((logical, H, W, Hp, Wp))
            stats.hit("storage_pad")
    yp = npu_conv_i8(xp, w, b, shift, stride, pad, stats, logical)
    return yp[:OH, :OW]


def npu_conv_i8_to_half(x, stats=None, logical=""):
    """Identity 1x1 conv int8 -> HALF (w=I_C, shift 0, bias 0, epilogue xs=1,xb=0,cs=1).

    Output = float16(x_acc) ; x is int8 so the cast is exact for every int8 value.
    (No float32/float16 network MACs are wasted: kernel still runs a 1x1 C->C conv.)
    """
    if stats is not None:
        stats.hit("conv_ident_half")
    return x.astype(F16)


def npu_conv_i8_to_float(x, stats=None, logical=""):
    if stats is not None:
        stats.hit("conv_ident_float")
    return x.astype(F32)


def npu_relu_half(h, stats=None):
    """xnnlActivationCreateGraph unaryType=RELU(4), HALF in/out (unaryRELUHalf)."""
    if stats is not None:
        stats.hit("act_relu_half")
    return np.maximum(h, F16(0))


def npu_quantize_half(h, scale=1.0, dtype="int8", stats=None):
    """xnnlQuantizeCreateGraph (Quant_InHalf_ScaleHalf_Out{int8,uint8}_Gen).

    out = clamp(RNE(h * scale)) with saturating clamp to the output dtype range.
    All values fed here are exact multiples of 0.5 in [-384, 381] (exact in fp16),
    and scale is a power of two -> the fp16 multiply is exact, only RNE matters.
    """
    y = (h * F16(scale)).astype(F32)
    q = np.rint(y).astype(np.int64)          # numpy rint = round-half-to-even
    if dtype == "int8":
        out = clamp_i8(q)
        if stats is not None:
            stats.hit("quant_f16_s8")
    elif dtype == "uint8":
        out = np.clip(q, 0, 255).astype(np.uint8)
        if stats is not None:
            stats.hit("quant_f16_u8")
    else:
        raise ValueError(dtype)
    return out


def npu_quantize_float(xf, scale=1.0, dtype="int8", stats=None):
    y = xf.astype(np.float64) * float(scale)
    q = np.rint(y).astype(np.int64)
    if dtype == "int8":
        out = clamp_i8(q)
        if stats is not None:
            stats.hit("quant_f32_s8")
    else:
        raise ValueError(dtype)
    return out


def npu_addquant(a, ea, b, eb, eo, acc_dtype="f16", stats=None):
    """DequantAdd/AddQuant kernel-node: out = clamp_i8(RNE(a*2^ea + b*2^eb) / 2^eo).

    acc_dtype='f16'  models the DequantQuant_f16_s8 kernel (fp16 datapath),
    acc_dtype='f32'  models the DequantQuant_f32_s8 kernel (fp32 datapath).
    """
    if acc_dtype == "f16":
        va = (a.astype(F16) * F16(2.0 ** ea)) + (b.astype(F16) * F16(2.0 ** eb))
        y = (va * F16(2.0 ** -eo)).astype(F32)
    else:
        va = (a.astype(F32) * F32(2.0 ** ea)) + (b.astype(F32) * F32(2.0 ** eb))
        y = (va * F32(2.0 ** -eo)).astype(np.float64)
    out = clamp_i8(np.rint(y).astype(np.int64))
    if stats is not None:
        stats.hit("addquant_kernel")
    return out


def npu_add_half_pipeline(a, ea, b, eb, eo, stats=None):
    """Add without any add kernel: 2x identity conv -> half, fp16 add, quantize int8."""
    sa = 2.0 ** (ea - eo)
    sb = 2.0 ** (eb - eo)
    ha = npu_conv_i8_to_half(a, stats) * F16(sa)
    hb = npu_conv_i8_to_half(b, stats) * F16(sb)
    s = (ha + hb).astype(F16)
    if stats is not None:
        stats.hit("add_half_kernel")
    return npu_quantize_half(s, 1.0, "int8", stats)


def npu_concat_bytes(a, b, stats=None, route="int8"):
    """Concat along channels (axis=2).  route:
    'int8'      : xnnlConcatCreateGraph int8 direct (graph op untested; lead 17:17 says
                  Concat graph op is Float-only -> use 'transpose' in practice);
    'transpose' : 5D int8 transpose on the contiguous pair buffer [2,H,W,C] ->
                  perm (1,2,0,3) -> [H,W,2,C] -> view [H,W,2C]  (Transpose1Byte int8);
    'half' / 'float' : cast both inputs via identity conv, concat, quantize back.
    """
    if route == "int8":
        if stats is not None:
            stats.hit("concat_i8")
        return np.concatenate([a, b], axis=2)
    if route == "transpose":
        if stats is not None:
            stats.hit("concat_transpose_i8")
        H, W, C = a.shape
        buf = np.stack([a, b], axis=0)              # [2,H,W,C] contiguous (producers write halves)
        t = np.ascontiguousarray(np.transpose(buf, (1, 2, 0, 3)))  # [H,W,2,C]
        return t.reshape(H, W, 2 * C)
    if route == "half":
        ha = npu_conv_i8_to_half(a, stats)
        hb = npu_conv_i8_to_half(b, stats)
        h = np.concatenate([ha, hb], axis=2).astype(F16)
        if stats is not None:
            stats.hit("concat_half")
        return npu_quantize_half(h, 1.0, "int8", stats)
    if route == "float":
        fa = npu_conv_i8_to_float(a, stats)
        fb = npu_conv_i8_to_float(b, stats)
        f = np.concatenate([fa, fb], axis=2).astype(F32)
        if stats is not None:
            stats.hit("concat_float")
        return npu_quantize_float(f, 1.0, "int8", stats)
    raise ValueError(route)


def npu_transpose_i8(x, perm, stats=None, name="transpose_i8"):
    if stats is not None:
        stats.hit(name)
    return np.ascontiguousarray(np.transpose(x, perm))


def npu_d2s_transpose(x, stats=None, route="int8"):
    """DepthToSpace2 (DCR, 64->16) as ONE 4D transpose on the [H',W',2,32] view:
    perm (0,2,1,3) -> [H',2,W',32], whose byte layout is exactly [2H',2W',16] DCR.
    route='half': identity conv -> half, transpose half, quantize back to int8.
    """
    H, W, C = x.shape
    assert C == 64
    if route == "int8":
        v = x.reshape(H, W, 2, 32)
        t = npu_transpose_i8(v, (0, 2, 1, 3), stats, "transpose_i8")
        return t.reshape(2 * H, 2 * W, 16)
    if route == "half":
        h = npu_conv_i8_to_half(x, stats).reshape(H, W, 2, 32)
        t = npu_transpose_i8(h, (0, 2, 1, 3), stats, "transpose_half")
        return npu_quantize_half(t.reshape(2 * H, 2 * W, 16), 1.0, "int8", stats)
    raise ValueError(route)


# ----------------------------------------------------------------------------
# ScatterNd (verified int8 overwrite primitive, notes/xnnl-ops-probe2.md §7)
# ----------------------------------------------------------------------------
def npu_scatter_i8(inp, indices, updates, stats=None, group="scatter_i8"):
    """TF ScatterNd, reduction=NONE: out = copy(inp); out[indices[i]] = updates[i].

    indices has shape [N, k] int32 indexing the first k dims of inp (rank<=6);
    updates has shape [N] + inp.shape[k:].  Pure byte move, exact.
    """
    out = inp.copy()
    k = indices.shape[-1]
    parts = tuple(indices[:, j].astype(np.int64) for j in range(k))
    lin = np.ravel_multi_index(parts, inp.shape[:k])
    out.reshape((-1,) + inp.shape[k:])[lin] = updates
    if stats is not None:
        stats.hit(group)
    return out


# concats whose operands can be laid out in a contiguous pair buffer [2,H,W,C]
# (producer conv/scatter writes the two halves directly, or one producer writes
#  into the other pair buffer's free half) -> ONE scatter op instead of two.
CONCAT_ONE_SCATTER = {"c2", "c3", "e0_lo", "z3_lo", "up_sum", "out"}


def npu_concat_scatter(a, b, stats=None, two=False):
    """Concat along channels using ScatterNd(int8) overwrite ops.

    out viewed [H, W, 2, C] (byte-identical to [H, W, 2C]).
    one scatter (two=False): updates = contiguous pair buffer [2,H,W,C] viewed
        [2*H*W, C]; indices [2*H*W, 3] = (y,x,0) for a then (y,x,1) for b.
    two scatters (two=True): updates = a then b separately ([H*W,C] each),
        double buffer (scatter2 input = scatter1 output); works with operands
        living in arbitrary buffers.
    """
    H, W, C = a.shape
    N = H * W
    yy, xx = np.meshgrid(np.arange(H, dtype=np.int32), np.arange(W, dtype=np.int32), indexing="ij")
    yy = yy.reshape(-1)
    xx = xx.reshape(-1)
    junk = np.zeros((H, W, 2, C), dtype=np.int8)
    if not two:
        idx = np.empty((2 * N, 3), dtype=np.int32)
        idx[:N, 0] = yy; idx[:N, 1] = xx; idx[:N, 2] = 0
        idx[N:, 0] = yy; idx[N:, 1] = xx; idx[N:, 2] = 1
        upd = np.concatenate([a.reshape(N, C), b.reshape(N, C)], axis=0)
        out = npu_scatter_i8(junk, idx, upd, stats, "scatter_i8")
        return out.reshape(H, W, 2 * C)
    idx0 = np.empty((N, 3), dtype=np.int32)
    idx0[:, 0] = yy; idx0[:, 1] = xx; idx0[:, 2] = 0
    idx1 = np.empty((N, 3), dtype=np.int32)
    idx1[:, 0] = yy; idx1[:, 1] = xx; idx1[:, 2] = 1
    buf_a = npu_scatter_i8(junk, idx0, a.reshape(N, C), stats, "scatter_i8")
    buf_b = npu_scatter_i8(buf_a, idx1, b.reshape(N, C), stats, "scatter_i8")
    return buf_b.reshape(H, W, 2 * C)


def npu_d2s_scatter_i8(x, stats=None):
    """D2S (DCR) in ONE ScatterNd(int8) op.

    out[2y+dy, 2x+dx, oc] = x[y, x, (2*dy+dx)*16 + oc].
    updates = x viewed [4*H*W, 16] (group g fastest, contiguous); indices
    [4*H*W, 2] = (2y+dy, 2x+dx); out [2H, 2W, 16] = copy(junk) then overwritten
    at every output pixel (bijection) -> exact.
    """
    H, W, C = x.shape
    assert C == 64
    N = H * W
    yy, xx = np.meshgrid(np.arange(H, dtype=np.int32), np.arange(W, dtype=np.int32), indexing="ij")
    yy = yy.reshape(-1)
    xx = xx.reshape(-1)
    idx = np.empty((4 * N, 2), dtype=np.int32)
    idx[0::4, 0] = 2 * yy;     idx[0::4, 1] = 2 * xx
    idx[1::4, 0] = 2 * yy;     idx[1::4, 1] = 2 * xx + 1
    idx[2::4, 0] = 2 * yy + 1; idx[2::4, 1] = 2 * xx
    idx[3::4, 0] = 2 * yy + 1; idx[3::4, 1] = 2 * xx + 1
    upd = np.ascontiguousarray(x).reshape(4 * N, 16)
    junk = np.zeros((2 * H, 2 * W, 16), dtype=np.int8)
    return npu_scatter_i8(junk, idx, upd, stats, "scatter_i8")


def npu_matmul_ew_add_i8(a, ea, b, eb, eo, stats=None, maxM=32768):
    """Matmul(int8 in, int8 W=I, HALF ew) -> int8 out  (notes/xnnl-matmul-add.md).

    y = clamp_i8(RNE(a * 2^(ea-eo) + f16(b * 2^(eb-eo)))), W = 2^(ea-eo) * I.
    ew comes from a preceding identity conv int8->HALF cast (xs=2^(eb-eo)).
    M = H*W is chunked into ceil(M/32768) matmul launches (contiguous rows).
    """
    H, W, C = a.shape
    assert ea >= eo
    wa = 1 << (ea - eo)
    sb = 2.0 ** (eb - eo)
    bscaled = b.astype(np.float64) * sb
    ew = bscaled.astype(F16)
    assert np.all(ew.astype(np.float64) == bscaled), "ew operand not exact in fp16"
    M = H * W
    nchunk = (M + maxM - 1) // maxM
    a2 = a.reshape(M, C).astype(np.int64) * wa
    e2 = ew.reshape(M, C).astype(np.float32)
    out = np.empty((M, C), dtype=np.int8)
    for c in range(nchunk):
        lo = c * maxM
        hi = min(M, (c + 1) * maxM)
        acc = a2[lo:hi].astype(np.float32) + e2[lo:hi]
        out[lo:hi] = clamp_i8(np.rint(acc).astype(np.int64))
    if stats is not None:
        stats.hit("matmul_ew", nchunk)
    return out.reshape(H, W, C)


# ----------------------------------------------------------------------------
# graph-level rewritten graph (the 27 logical ops -> NPU ops)
# ----------------------------------------------------------------------------
def run_plan(x0, Wt, cfg, table=None):
    """Run the rewritten graph. Returns (out, stats).

    cfg keys:
      add    : 'addquant' | 'conv' | 'halfdemo' | 'matmulew'
      addacc : 'f16' | 'f32'           (only for addquant)
      relu   : 'half_act' | 'u8' | 'matmul_epi'
      concat : 'int8' | 'half' | 'float' | 'transpose' | 'scatter1' | 'scatter2' | 'scatter-hybrid'
      d2s    : 'int8' | 'half' | 'scatter1'
    """
    g = Wt
    st = Stats()
    log = table if table is not None else []

    def row(**kw):
        if table is not None:
            log.append(kw)

    def conv(logical, x, w, b, shift, stride=1, pad=0):
        H, W_, C = x.shape
        OC, IC, KH, KW = w.shape
        OH = (H + 2 * pad - KH) // stride + 1
        OW = (W_ + 2 * pad - KW) // stride + 1
        out = npu_conv_graph(x, w, b, shift, stride, pad, st, logical)
        row(logical=logical, op="xnnlConvCreateGraph",
            in_shape=[H, W_, C], out_shape=[OH, OW, OC],
            k=[KH, KW], stride=stride, pad=pad, shift=shift,
            bias=int(np.abs(b).max()), out_dtype="int8",
            w="OHWI reorder of w_int8[OC,IC,KH,KW]")
        return out

    def relu(logical, x):
        H, W_, C = x.shape
        if cfg["relu"] == "half_act":
            h = npu_conv_i8_to_half(x, st)
            row(logical=logical + ".cast", op="xnnlConvCreateGraph", kernel="convSplitHW",
                in_shape=[H, W_, C], out_shape=[H, W_, C], k=[1, 1], stride=1, pad=0,
                shift=0, bias=0, out_dtype="HALF", w="identity I_C int8")
            h = npu_relu_half(h, st)
            row(logical=logical + ".act", op="xnnlActivationCreateGraph", unary="RELU(4)",
                in_shape=[H, W_, C], out_dtype="HALF")
            out = npu_quantize_half(h, 1.0, "int8", st)
            row(logical=logical + ".quant", op="xnnlQuantizeCreateGraph",
                in_dtype="HALF", out_dtype="INT8", scale=1.0, zp=0, rounding="RNE")
            return out
        if cfg["relu"] == "u8":
            h = npu_conv_i8_to_half(x, st)
            row(logical=logical + ".cast", op="xnnlConvCreateGraph", kernel="convSplitHW",
                in_shape=[H, W_, C], out_shape=[H, W_, C], k=[1, 1], stride=1, pad=0,
                shift=0, bias=0, out_dtype="HALF", w="identity I_C int8")
            u = npu_quantize_half(h, 1.0, "uint8", st)
            row(logical=logical + ".quant", op="xnnlQuantizeCreateGraph",
                in_dtype="HALF", out_dtype="UINT8", scale=1.0, zp=0,
                rounding="RNE", clamp="[0,255]", note="reinterpret uint8 bits as int8")
            return u.view(np.int8)
        if cfg["relu"] == "matmul_epi":
            out = np.maximum(x, 0).astype(np.int8)
            st.hit("matmul_epi_relu")
            row(logical=logical, op="xnnlMatmulCreateGraph(assumed)",
                in_shape=[H, W_, C], epilogue="int8 out + ew/act RELU", w="identity I_C")
            return out
        raise ValueError(cfg["relu"])

    def add(logical, a, ea, b, eb, eo):
        ha, wa = a.shape, None
        mode = cfg["add"]
        if mode == "addquant":
            out = npu_addquant(a, ea, b, eb, eo, cfg.get("addacc", "f16"), st)
            row(logical=logical, op="xnnlAddDequantAddKernelNode|AddQuantKernelNode",
                in_shape=[list(a.shape), list(b.shape)], out_shape=list(a.shape),
                scales=[2.0 ** ea, 2.0 ** eb, 2.0 ** eo],
                formula="clamp_i8(RNE(a*2^ea + b*2^eb) / 2^eo)")
        elif mode == "conv":
            C = a.shape[-1]
            gg = min(ea, eb, eo)
            vwa, vwb, sh = 1 << (ea - gg), 1 << (eb - gg), eo - gg
            assert vwa <= 127 and vwb <= 127
            route = cfg["concat"]
            if route == "scatter-hybrid":
                route = "scatter1" if logical in CONCAT_ONE_SCATTER else "scatter2"
            if route == "scatter1":
                c = npu_concat_scatter(a, b, st, two=False)
                row(logical=logical + ".concat",
                    op="xnnlScatterNdCreateGraph(int8, reduction=NONE, 1-scatter)",
                    in_shape=[list(a.shape), list(b.shape)], out_shape=[a.shape[0], a.shape[1], 2 * C],
                    out_view="[%d,%d,2,%d]" % (a.shape[0], a.shape[1], C),
                    indices="[%d,3] int32" % (2 * a.shape[0] * a.shape[1]),
                    updates="[%d,%d] int8" % (2 * a.shape[0] * a.shape[1], C))
            elif route == "scatter2":
                c = npu_concat_scatter(a, b, st, two=True)
                row(logical=logical + ".concat",
                    op="xnnlScatterNdCreateGraph(int8, reduction=NONE, 2-scatter)",
                    in_shape=[list(a.shape), list(b.shape)], out_shape=[a.shape[0], a.shape[1], 2 * C],
                    indices="[%d,3] int32 x2" % (a.shape[0] * a.shape[1]),
                    updates="[%d,%d] int8 x2" % (a.shape[0] * a.shape[1], C))
            else:
                c = npu_concat_bytes(a, b, st, route)
                cop = {"int8": "xnnlConcatCreateGraph(int8)",
                       "transpose": "xnnlTransposeCreateGraph(5D perm=[1,2,0,3], int8)",
                       "half": "xnnlConcatCreateGraph(HALF)",
                       "float": "xnnlConcatCreateGraph(FLOAT)"}[route]
                row(logical=logical + ".concat", op=cop,
                    in_shape=[list(a.shape), list(b.shape)], out_shape=[a.shape[0], a.shape[1], 2 * C],
                    axis=2)
            w = np.zeros((C, 2 * C, 1, 1), dtype=np.int8)
            for oc in range(C):
                w[oc, oc, 0, 0] = vwa
                w[oc, C + oc, 0, 0] = vwb
            out = npu_conv_graph(c, w, np.zeros(C, np.int32), sh, 1, 0, st, logical)
            row(logical=logical + ".convadd", op="xnnlConvCreateGraph", kernel="convSplitHW",
                in_shape=[a.shape[0], a.shape[1], 2 * C], out_shape=list(a.shape),
                k=[1, 1], stride=1, pad=0, shift=sh, bias=0, out_dtype="int8",
                w="block diag 1x1: [wa*I_C | wb*I_C] in OHWI, wa=%d wb=%d" % (vwa, vwb))
        elif mode == "matmulew":
            C = a.shape[-1]
            assert ea >= eo
            sb = 2.0 ** (eb - eo)
            bscaled = b.astype(np.float64) * sb
            ew = bscaled.astype(F16)
            assert np.all(ew.astype(np.float64) == bscaled), "ew not exact in f16"
            st.hit("conv_ident_half")
            row(logical=logical + ".ewcast", op="xnnlConvCreateGraph", kernel="convSplitHW",
                in_shape=[a.shape[0], a.shape[1], C], out_shape=[a.shape[0], a.shape[1], C],
                k=[1, 1], stride=1, pad=0, shift=0, bias=0, out_dtype="HALF",
                w="identity I_%d int8, xScale=%.4g (b*2^(eb-eo) exact in f16)" % (C, sb))
            out = npu_matmul_ew_add_i8(a, ea, b, eb, eo, st)
            wa = 1 << (ea - eo)
            M = a.shape[0] * a.shape[1]
            row(logical=logical, op="xnnlMatmulCreateGraph",
                in_shape=[M, C], out_shape=[M, C], out_dtype="INT8",
                w="%d*I_%d int8 (no reorder)" % (wa, C),
                ew="HALF [1,1,%d,%d] from .ewcast" % (M, C), ew_op="ADD(5)",
                chunks=(M + 32767) // 32768, formula="clamp_i8(RNE(a*%d + ew))" % wa,
                note="M<=32768 per launch -> chunked rows")
        elif mode == "halfdemo":
            out = npu_add_half_pipeline(a, ea, b, eb, eo, st)
            row(logical=logical, op="2x conv(ident i8->HALF) + HALF add + Quantize",
                in_shape=[list(a.shape), list(b.shape)], out_shape=list(a.shape),
                scales=[2.0 ** (ea - eo), 2.0 ** (eb - eo)], out_scale=1.0)
        else:
            raise ValueError(mode)
        gold = ref.add_q(a, ea, b, eb, eo)
        st.add_checks += 1
        if not np.array_equal(out, gold):
            st.add_mismatch += int((out != gold).sum())
            # do not raise: let the caller report the mismatch count
        return out

    def concat(logical, a, b):
        H, W_, C = a.shape
        route = cfg["concat"]
        if route == "scatter-hybrid":
            route = "scatter1" if logical in CONCAT_ONE_SCATTER else "scatter2"
        if route == "scatter1":
            out = npu_concat_scatter(a, b, st, two=False)
            row(logical=logical, op="xnnlScatterNdCreateGraph(int8, reduction=NONE, 1-scatter)",
                in_shape=[list(a.shape), list(b.shape)], out_shape=[H, W_, 2 * C],
                out_view="[%d,%d,2,%d]" % (H, W_, C),
                indices="[%d,3] int32 (y,x,0/1)" % (2 * H * W_),
                updates="[%d,%d] int8 pair-buffer (a|b blocks)" % (2 * H * W_, C))
            return out
        if route == "scatter2":
            out = npu_concat_scatter(a, b, st, two=True)
            row(logical=logical, op="xnnlScatterNdCreateGraph(int8, reduction=NONE, 2-scatter)",
                in_shape=[list(a.shape), list(b.shape)], out_shape=[H, W_, 2 * C],
                indices="[%d,3] int32 x2 (slot0, slot1)" % (H * W_),
                updates="[%d,%d] int8 x2 (a then b)" % (H * W_, C))
            return out
        out = npu_concat_bytes(a, b, st, route)
        opname = {"int8": "xnnlConcatCreateGraph(int8)",
                  "transpose": "xnnlTransposeCreateGraph(5D perm=[1,2,0,3], int8)",
                  "half": "xnnlConcatCreateGraph(HALF)",
                  "float": "xnnlConcatCreateGraph(FLOAT)"}[route]
        row(logical=logical, op=opname,
            in_shape=[list(a.shape), list(b.shape)], out_shape=[H, W_, 2 * C], axis=2)
        return out

    def d2s(logical, x):
        H, W_, C = x.shape
        if cfg["d2s"] == "scatter1":
            out = npu_d2s_scatter_i8(x, st)
            row(logical=logical, op="xnnlScatterNdCreateGraph(int8, reduction=NONE)",
                in_shape=[H, W_, C], out_shape=[2 * H, 2 * W_, C // 4],
                updates="[%d,%d] int8 (x viewed [H*W*4,16], g=dy*2+dx)" % (4 * H * W_, C // 4),
                indices="[%d,2] int32 (2y+dy, 2x+dx)" % (4 * H * W_),
                note="DCR depth_to_space2 exact; junk input overwritten bijectively")
            return out
        out = npu_d2s_transpose(x, st, cfg["d2s"])
        row(logical=logical, op="D2S via xnnlTransposeCreateGraph(route=%s)" % cfg["d2s"],
            in_shape=[H, W_, C], view="[%d,%d,2,32]" % (H, W_), perm=[0, 2, 1, 3],
            out_view="[%d,2,%d,32] -> [%d,%d,16]" % (H, W_, 2 * H, 2 * W_))
        return out

    # ---- the graph (identical structure to lite_ref.run_lite) -----------------
    h1 = conv("l1_c3", x0, g["l1_c3"][0], g["l1_c3"][1], 7, 1, 1)
    m1 = relu("relu_m1", conv("l1_e", h1, g["l1_e"][0], g["l1_e"][1], 9, 1, 0))
    f1 = conv("l1_f", m1, g["l1_f"][0], g["l1_f"][1], 6, 1, 0)
    r = add("r", f1, 1, x0, 0, 1)
    w_d, b_d = g["l1_d"]
    d0_lo = conv("l1_d_lo", r, w_d[:16], b_d[:16], 6, 2, 0)
    d0_hi = conv("l1_d_hi", r, w_d[16:], b_d[16:], 7, 2, 0)
    h2 = conv("l2_c3", d0_lo, g["l2_c3"][0], g["l2_c3"][1], 8, 1, 1)
    c2 = concat("c2", h2, d0_hi)
    m2 = relu("relu_m2", conv("l2_e", c2, g["l2_e"][0], g["l2_e"][1], 8, 1, 0))
    wf, bf = g["l2_f"]
    f2_lo = conv("l2_f_lo", m2, wf[:16], bf[:16], 6, 1, 0)
    f2_hi = conv("l2_f_hi", m2, wf[16:], bf[16:], 7, 1, 0)
    e0_lo = add("e0_lo", f2_lo, 1, d0_lo, 0, 1)
    e0_hi = add("e0_hi", f2_hi, 1, d0_hi, 0, 1)
    h3 = conv("l3_c3", e0_lo, g["l3_c3"][0], g["l3_c3"][1], 8, 1, 1)
    c3 = concat("c3", h3, e0_hi)
    m3 = relu("relu_m3", conv("l3_e", c3, g["l3_e"][0], g["l3_e"][1], 7, 1, 0))
    wf, bf = g["l3_f"]
    f3_lo = conv("l3_f_lo", m3, wf[:16], bf[:16], 6, 1, 0)
    f3_hi = conv("l3_f_hi", m3, wf[16:], bf[16:], 6, 1, 0)
    z3_lo = add("z3_lo", f3_lo, 1, e0_lo, 1, 1)
    z3_hi = add("z3_hi", f3_hi, 0, e0_hi, 1, 0)
    wu, bu = g["l3_up"]
    up_lo = conv("l3_up_lo", z3_lo, wu[:, :16], bu, 8, 1, 0)
    up_hi = conv("l3_up_hi", z3_hi, wu[:, 16:], np.zeros(64, dtype=np.int32), 8, 1, 0)
    up_sum = add("up_sum", up_lo, 1, up_hi, 1, 1)
    up_d2s = d2s("d2s", up_sum)
    out = add("out", up_d2s, 1, r, 1, 1)
    return out, st


# ----------------------------------------------------------------------------
# XNNLFG2-G: the Gather-based single-subgraph plan (xnnlc_fg2.py / .xfg2)
# ----------------------------------------------------------------------------
# Executes the real XNNLFG2 plan format (binary .xfg2 or freshly compiled by
# xnnlc_fg2.py) with device-exact primitive semantics:
#   CONV   int8 in/w -> int8: clamp_i8(RNE((acc+bias) / 2^shift))
#          int8 in/w -> HALF: f16((acc+bias) / 2^shift)   [raw real: no clamp/RNE]
#   ACT    HALF -> HALF RELU (unary=4): max(x, 0) in fp16
#   QUANT  HALF -> INT8: clamp_i8(round_half_away(f32(x/scale)) + zp)
#   GATHER axis=0 over flat rows of `crow` bytes with int32 indices (row copy)
#   PAD    HALF [1,H,W,C] -> [1,H+pad_high,W,C]: zero bottom rows
# Host only stages zero-padded input rows [Hp0,Wp0,16] and crops [H,W,16] output.
_XFG2_KIND = {1: "CONV", 2: "ACT", 3: "QUANT", 5: "GATHER", 6: "PAD", 7: "CONCAT"}
_XFG2_DT = {0: np.dtype("<f4"), 1: np.dtype("<f2"), 4: np.dtype("i1"),
            5: np.dtype("u1"), 6: np.dtype("<i2"), 7: np.dtype("<u2"), 8: np.dtype("<i4")}
_XFG2_DTNAME = {0: "f32", 1: "f16", 4: "i8", 5: "u8", 6: "i16", 7: "u16", 8: "i32"}
_FG2_CACHE = {}


def load_xfg2(path):
    """Parse an XNNLFG2 binary (.xfg2) into (plan dict, blob bytes)."""
    raw = Path(path).read_bytes()
    assert raw[:8] == b"XNNLFG2\x00", "bad XNNLFG2 magic"
    off = 8
    hdr = struct.unpack_from("<11IQ", raw, off)
    off += struct.calcsize("<11IQ")
    ver, H, W, Hp1, Wp1, nbuf, nt, nconv, nops, inp, outp, blob_sz = hdr
    assert ver == 2, ver

    def pad4(o):
        return (o + 3) & ~3

    buffers = []
    for _ in range(nbuf):
        bid, nbytes, nl = struct.unpack_from("<IQI", raw, off)
        off += 16
        name = raw[off:off + nl].decode()
        off = pad4(off + nl)
        buffers.append(dict(id=bid, name=name, bytes=nbytes))
    tensors = []
    for _ in range(nt):
        tid, cls, dt, C, h, w, buf, toff, bytes_, nl = struct.unpack_from(
            "<IIIIIIIQQI", raw, off)
        off += struct.calcsize("<IIIIIIIQQI")
        name = raw[off:off + nl].decode()
        off = pad4(off + nl)
        tensors.append(dict(id=tid, cls=cls, dtype=dt, C=C, H=h, W=w, buf=buf,
                            off=toff, bytes=bytes_, name=name))
    convs = []
    for _ in range(nconv):
        (ic, oc, kh, kw, stride, pad, shift, odt, woff, wlen, boff, blen, it, ot) = \
            struct.unpack_from("<14I", raw, off)
        off += 56
        nl, = struct.unpack_from("<I", raw, off)
        off += 4
        name = raw[off:off + nl].decode()
        off = pad4(off + nl)
        convs.append(dict(name=name, ic=ic, oc=oc, kh=kh, kw=kw, stride=stride,
                          pad=pad, shift=shift, out_dtype=odt, w_off=woff, w_len=wlen,
                          b_off=boff, b_len=blen, in_t=it, out_t=ot))
    ops = []
    for _ in range(nops):
        v = struct.unpack_from("<12I", raw, off)
        off += 48
        ops.append(dict(kind=_XFG2_KIND[v[0]], a=v[1], b=v[2], out=v[3], p=list(v[4:12])))
    blob = raw[off:off + blob_sz]
    assert len(blob) == blob_sz and off + blob_sz == len(raw), (off, blob_sz, len(raw))
    H1, W1 = H // 2, W // 2
    Hp0, Wp0 = 2 * Hp1, 2 * Wp1
    plan = dict(name="xfg2", H=H, W=W, H1=H1, W1=W1, Hp1=Hp1, Wp1=Wp1, Hp0=Hp0, Wp0=Wp0,
                Hpad=Hp1 - H1, N0=Hp0 * Wp0, N1=Hp1 * Wp1, input_id=inp,
                output_id=outp, buffers=buffers, tensors=tensors, convs=convs, ops=ops)
    return plan, blob


def compile_fg2(H, W, weights_path=None):
    """Compile the XNNLFG2 plan with xnnlc_fg2.py; returns (plan dict, blob bytes)."""
    wp = str(weights_path or (OUT / "lite_weights.bin"))
    key = (H, W, wp)
    if key in _FG2_CACHE:
        return _FG2_CACHE[key]
    spec = importlib.util.spec_from_file_location(
        "xnnlc_fg2_mod", str(HERE / "xnnlc_fg2.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    p = mod.compile_lite(wp, H, W)
    plan = dict(name=p.name, H=p.H, W=p.W, H1=p.H1, W1=p.W1, Hp1=p.Hp1, Wp1=p.Wp1,
                Hp0=p.Hp0, Wp0=p.Wp0, Hpad=p.Hpad, N0=p.N0, N1=p.N1,
                input_id=p.input_id, output_id=p.output_id,
                buffers=[dict(b) for b in p.buffers],
                tensors=[dict(t) for t in p.tensors],
                convs=[dict(c) for c in p.convs],
                ops=[dict(kind=_XFG2_KIND[o[0]], a=o[1], b=o[2], out=o[3],
                          p=list(o[4:])) for o in p.ops])
    blob = bytes(p.blob)
    _FG2_CACHE[key] = (plan, blob)
    return plan, blob


def _round_half_away_f32(v):
    v = np.asarray(v, dtype=np.float32)
    return np.trunc(v + np.copysign(np.float32(0.5), v)).astype(np.float64)


def _fg2_wdesc(w, ic, oc, kh, kw):
    if kh == 1 and kw == 1:
        if ic == oc and np.array_equal(w[:, :, 0, 0], np.eye(oc, dtype=np.int8)):
            return "1x1 identity I_%d int8 (int8->HALF cast)" % oc
        if ic == 2 * oc:
            B = w[:, :, 0, 0]
            wa = np.diag(B[:, :oc])
            wb = np.diag(B[:, oc:])
            off = B.copy()
            np.fill_diagonal(off[:, :oc], 0)
            np.fill_diagonal(off[:, oc:], 0)
            if np.all(off == 0) and np.all(wa == wa[0]) and np.all(wb == wb[0]):
                return "1x1 block-diag [%d*I_%d | %d*I_%d] (2^ea=%d, 2^eb=%d)" % (
                    int(wa[0]), oc, int(wb[0]), oc, int(wa[0]), int(wb[0]))
    return "learned weights oc=%d ic=%d k=%dx%d (blob)" % (oc, ic, kh, kw)


def _rne_div_pow2_vec(tot, sh):
    """Exact RNE of tot / 2^sh with one (possibly different) shift per channel."""
    shv = np.asarray(sh, dtype=np.int64)[None, None, :]
    q = tot >> shv
    rem = tot & ((np.int64(1) << shv) - 1)
    half = np.int64(1) << (shv - 1)
    inc = (rem > half) | ((rem == half) & ((q & 1) == 1))
    return np.where(shv > 0, q + inc, tot)


def run_xfg2_plan(x0, plan, blob, stats=None, table=None, capture=None):
    """Execute one XNNLFG2 plan with device-exact semantics; returns int8 [H,W,16]."""
    st = stats if stats is not None else Stats()
    if not hasattr(st, "fg2"):
        st.fg2 = dict(max_conv_acc=0, max_add_acc=0, add_wmax=0, ties=0,
                      conv_i8=0, conv_half=0, act=0, quant=0, gather=0, pad=0,
                      concat=0, max_idx=-1, adds=[])
    f = st.fg2
    H, W = plan["H"], plan["W"]
    Hp0, Wp0 = plan["Hp0"], plan["Wp0"]
    T, C, ops = plan["tensors"], plan["convs"], plan["ops"]
    blob_arr = np.frombuffer(blob, dtype=np.uint8)
    bufs = {b["id"]: np.zeros(b["bytes"], dtype=np.uint8) for b in plan["buffers"]}

    def raw_bytes(t):
        src = blob_arr if t["buf"] == 0 else bufs[t["buf"]]
        return src[t["off"]:t["off"] + t["bytes"]]

    def blob_slice(off, ln):
        return blob_arr[off:off + ln]

    def view(tid):
        t = T[tid]
        assert t["cls"] == 0, (tid, t["name"], "not a NHWC view")
        return raw_bytes(t).view(_XFG2_DT[t["dtype"]]).reshape(t["H"], t["W"], t["C"])

    def write(tid, arr):
        t = T[tid]
        dst = raw_bytes(t)
        src = np.ascontiguousarray(arr).reshape(-1).view(np.uint8)
        assert src.size == dst.size, (tid, t["name"], src.size, dst.size)
        dst[:] = src
        if capture is not None and tid in capture:
            capture[tid] = np.array(arr, copy=True)

    def const_arr(tid):
        t = T[tid]
        assert t["cls"] == 2, (tid, t["name"], "not const")
        return raw_bytes(t).view(_XFG2_DT[t["dtype"]])

    def tview(tid):
        t = T[tid]
        if t["cls"] == 0:
            return "t%d:%s[%dx%dx%d]@b%d+%d" % (
                tid, t["name"], t["H"], t["W"], t["C"], t["buf"], t["off"])
        if t["cls"] == 1:
            return "t%d:%s(flat %dB)@b%d+%d" % (
                tid, t["name"], t["bytes"], t["buf"], t["off"])
        return "t%d:%s(const %dB)@blob+%d" % (tid, t["name"], t["bytes"], t["off"])

    # host staging: zero-padded x0 [Hp0,Wp0,16] into the input view
    t_in = T[plan["input_id"]]
    assert t_in["cls"] == 0 and t_in["H"] == Hp0 and t_in["W"] == Wp0 and t_in["C"] == 16
    assert x0.shape == (H, W, 16), x0.shape
    pad_x = np.zeros((Hp0, Wp0, 16), dtype=np.int8)
    pad_x[:H, :W] = x0
    write(plan["input_id"], pad_x)

    for oi, op in enumerate(ops):
        kind = op["kind"]
        if kind == "CONV":
            c = C[op["a"]]
            tin = view(c["in_t"])
            w = blob_slice(c["w_off"], c["w_len"]).view(np.int8).reshape(
                c["oc"], c["kh"], c["kw"], c["ic"]).transpose(0, 3, 1, 2)
            b = blob_slice(c["b_off"], c["b_len"]).view("<i4").astype(np.int64)
            acc = _conv_acc(tin, w, c["pad"], c["stride"]) + b[None, None, :]
            mx = int(np.abs(acc).max())
            sh = c["shift"]
            if c["out_dtype"] == 4:
                f["max_conv_acc"] = max(f["max_conv_acc"], mx)
                if c["name"].startswith("add_"):
                    f["max_add_acc"] = max(f["max_add_acc"], mx)
                    f["add_wmax"] = max(f["add_wmax"], int(np.abs(w).max()))
                    f["adds"].append(c["name"])
                shr = c.get("shifts")
                if shr is not None:
                    out = clamp_i8(_rne_div_pow2_vec(acc, shr))
                else:
                    if sh > 0:
                        half = 1 << (sh - 1)
                        f["ties"] += int(((acc & ((1 << sh) - 1)) == half).sum())
                    out = clamp_i8(rne_div_pow2(acc, sh))
                if c["name"] in ("l1_e", "l2_e", "l3_e"):
                    # relu feasibility diagnostics at the producer conv (V3 exact plan):
                    if not hasattr(st, "relu_raw"):
                        st.relu_raw = {}
                    q = rne_div_pow2(acc, sh)
                    d = st.relu_raw.setdefault(c["name"], dict(
                        n=0, gt127=0, lt0=0, qmax=-10**9, qmin=10**9,
                        A_mismatch=0, B_mismatch=0, B_gt127=0, B_dr=0,
                        B_ge128_raw=0))
                    # V3 target semantics: int8 clamp then RELU = clip(q,0,127)
                    tgt = np.clip(q, 0, 127).astype(np.int16)
                    d["n"] += int(q.size)
                    d["gt127"] += int((q > 127).sum())
                    d["lt0"] += int((q < 0).sum())
                    d["qmax"] = max(d["qmax"], int(q.max()))
                    d["qmin"] = min(d["qmin"], int(q.min()))
                    # A: producer conv UINT8 out (clamp[0,255]) read as int8
                    #    by next conv: exact iff q never exceeds 127.
                    altA = np.clip(q, 0, 255).astype(np.uint8).astype(np.int8)
                    d["A_mismatch"] += int((altA.astype(np.int16) != tgt).sum())
                    # B: producer conv HALF out -> Quantize HALF->UINT8
                    #    (round_half_away, clamp[0,255]) read as int8.
                    h = (acc.astype(np.float64) * (2.0 ** -sh)).astype(np.float16)
                    xr = h.astype(np.float32)
                    rr = np.trunc(xr + np.copysign(np.float32(0.5), xr))
                    altB_raw = np.clip(rr, 0, 255)
                    d["B_gt127"] += int((altB_raw > 127).sum())
                    altB = altB_raw.astype(np.uint8).astype(np.int8)
                    mm = altB.astype(np.int16) != tgt
                    d["B_mismatch"] += int(mm.sum())
                    d["B_dr"] += int((mm & (q >= 0) & (q <= 127)).sum())
                st.hit("conv")
                f["conv_i8"] += 1
            elif c["out_dtype"] == 5:
                # UINT8 conv output (approximation experiment): SDP RNE then clamp [0,255].
                # Device quirk (verified on 4 seeds x 4.18M elements at 272x480):
                # for values >= 128, |rem - half| <= 1 is treated as an exact tie and
                # rounded to even (because 128*2^sh = 2^16, the SDP's UINT8 path loses
                # the +/-1 LSB distinction there).  Matches device 0/4.18M diffs.
                f["max_conv_acc"] = max(f["max_conv_acc"], mx)
                if sh > 0:
                    half = 1 << (sh - 1)
                    rem = acc & ((1 << sh) - 1)
                    q = acc >> sh
                    inc = (rem > half) | ((rem == half) & ((q & 1) == 1))
                    tband = (q >= 128) & (np.abs(rem - half) <= 1)
                    f["ties"] += int((rem == half).sum())
                    f["u8_tieband"] = f.get("u8_tieband", 0) + int(tband.sum())
                    inc = np.where(tband, (q & 1) == 1, inc)
                    out = np.clip(q + inc, 0, 255).astype(np.uint8)
                else:
                    out = np.clip(acc, 0, 255).astype(np.uint8)
                st.hit("conv_u8")
                f["conv_u8"] = f.get("conv_u8", 0) + 1
            elif c["out_dtype"] == 1:
                out = (acc.astype(np.float64) * (2.0 ** -sh)).astype(np.float16)
                st.hit("conv_half")
                f["conv_half"] += 1
            else:
                raise ValueError("conv out_dtype %d" % c["out_dtype"])
            to = T[c["out_t"]]
            assert out.shape == (to["H"], to["W"], to["C"]), (
                c["name"], out.shape, to["H"], to["W"], to["C"])
            write(c["out_t"], out)
            if table is not None:
                table.append(dict(
                    idx=oi, kind="CONV", name=c["name"],
                    in_t=c["in_t"], out_t=c["out_t"],
                    in_view=tview(c["in_t"]), out_view=tview(c["out_t"]),
                    params="ic=%d oc=%d k=%dx%d s=%d p=%d shift=%d out=%s w@blob+%d/%dB b@blob+%d/%dB" % (
                        c["ic"], c["oc"], c["kh"], c["kw"], c["stride"], c["pad"], sh,
                        _XFG2_DTNAME[c["out_dtype"]], c["w_off"], c["w_len"],
                        c["b_off"], c["b_len"]),
                    detail=_fg2_wdesc(w, c["ic"], c["oc"], c["kh"], c["kw"])))
        elif kind == "ACT":
            unary = op["p"][0]
            assert unary == 4 and T[op["a"]]["dtype"] == 1 and T[op["out"]]["dtype"] == 1
            x = view(op["a"])
            y = np.maximum(x, np.float16(0.0))
            write(op["out"], y)
            st.hit("act_relu_half")
            f["act"] += 1
            if table is not None:
                table.append(dict(
                    idx=oi, kind="ACT", name="%s<-%s" % (T[op["out"]]["name"], T[op["a"]]["name"]),
                    in_t=op["a"], out_t=op["out"], in_view=tview(op["a"]),
                    out_view=tview(op["out"]),
                    params="unary=%d(RELU) HALF->HALF" % unary, detail="MAX(x,0) fp16"))
        elif kind == "QUANT":
            scale_t, zp_t, axis, group, prec = op["p"][0], op["p"][1], op["p"][2], op["p"][3], op["p"][4]
            assert axis == 3 and group == 1 and prec == 0
            scale = np.float32(const_arr(scale_t).reshape(-1)[0])
            zp = int(const_arr(zp_t).reshape(-1)[0])
            x = view(op["a"]).astype(np.float32)
            v = x / scale
            r = _round_half_away_f32(v) + zp
            odt = T[op["out"]]["dtype"]
            if odt == 4:
                out = np.clip(r, -128, 127).astype(np.int8)
                st.hit("quant_half_i8")
            elif odt == 5:
                # clamp [0,255]: for integral x in [-128,127] this IS relu_q;
                # bytes 0..127 are bit-identical to int8 max(x,0).
                out = np.clip(r, 0, 255).astype(np.uint8)
                st.hit("quant_half_u8")
            else:
                raise ValueError("quant out dtype %d" % odt)
            write(op["out"], out)
            f["quant"] += 1
            if table is not None:
                table.append(dict(
                    idx=oi, kind="QUANT", name="%s<-%s" % (T[op["out"]]["name"], T[op["a"]]["name"]),
                    in_t=op["a"], out_t=op["out"], in_view=tview(op["a"]),
                    out_view=tview(op["out"]),
                    params="scale=%g zp=%d axis=3 group=1 precision=0 HALF->%s (round_half_away)" % (
                        float(scale), zp, _XFG2_DTNAME[odt]),
                    detail=("clamp_%s(round_half_away(x/scale)+zp)%s" % (
                        "u8" if odt == 5 else "i8",
                        " = RELU for integral x (reinterpret as int8)" if odt == 5 else ""))))
        elif kind == "GATHER":
            idx_t, crow, axis = op["p"][0], op["p"][1], op["p"][2]
            assert axis == 0, axis
            idx = const_arr(idx_t).astype(np.int64)
            raw_d = raw_bytes(T[op["a"]])
            assert crow > 0 and raw_d.size % crow == 0, (raw_d.size, crow)
            nd = raw_d.size // crow
            if idx.size:
                assert int(idx.min()) >= 0 and int(idx.max()) < nd, (
                    int(idx.min()), int(idx.max()), nd)
            rows = raw_d.reshape(nd, crow)[idx].reshape(-1)
            write(op["out"], rows)
            st.hit("gather_half" if T[op["a"]]["dtype"] == 1 else "gather_i8")
            f["gather"] += 1
            if idx.size:
                f["max_idx"] = max(f["max_idx"], int(idx.max()))
            if table is not None:
                table.append(dict(
                    idx=oi, kind="GATHER", name="%s<-%s" % (T[op["out"]]["name"], T[op["a"]]["name"]),
                    in_t=op["a"], out_t=op["out"], in_view=tview(op["a"]),
                    out_view=tview(op["out"]),
                    params="axis=0 crow=%dB K=%d rows(data=%d rows) idx=t%d idx[%d..%d]" % (
                        crow, idx.size, nd, idx_t,
                        int(idx.min()) if idx.size else 0, int(idx.max()) if idx.size else 0),
                    detail="out[k,:]=data[idx[k],:] row copy (%s)" % _XFG2_DTNAME[T[op["a"]]["dtype"]]))
        elif kind == "CONCAT":
            axis = int(op["p"][0])
            c_id = int(op["p"][1]) if len(op["p"]) > 1 else 0xFFFFFFFF
            tin_a, tin_b, tout = T[op["a"]], T[op["b"]], T[op["out"]]
            parts = [op["a"], op["b"]]
            if c_id != 0xFFFFFFFF:
                assert T[c_id]["dtype"] == tout["dtype"], (T[c_id]["dtype"], tout["dtype"])
                parts.append(c_id)
            assert tin_a["dtype"] == tin_b["dtype"] == tout["dtype"], (tin_a["dtype"], tin_b["dtype"], tout["dtype"])
            assert axis in (1, 3), axis
            ax = {1: 0, 3: 2}[axis]  # NHWC semantic axis -> np axis
            out = np.concatenate([view(pid) for pid in parts], axis=ax)
            assert out.shape == (tout["H"], tout["W"], tout["C"]), (out.shape, tout["name"])
            write(op["out"], out)
            st.hit("concat_ip")
            f["concat"] += 1
            if table is not None:
                table.append(dict(
                    idx=oi, kind="CONCAT", name="%s<-%s+%s" % (
                        tout["name"], tin_a["name"], tin_b["name"]),
                    in_t=op["a"], out_t=op["out"], in_view=tview(op["a"]),
                    out_view=tview(op["out"]),
                    params="axis=%d(%s) %s[%dx%dx%d]+%s[%dx%dx%d]->[%dx%dx%d]" % (
                        axis, "H" if axis == 1 else "C", tin_a["name"], tin_a["H"],
                        tin_a["W"], tin_a["C"], tin_b["name"], tin_b["H"], tin_b["W"],
                        tin_b["C"], tout["H"], tout["W"], tout["C"]),
                    detail="(runtime: xnnlConcatCreateGraph on FLOAT32 raw-byte views; "
                           "int8 layout-equivalent because C_a,C_b %% 4 == 0)"))
        elif kind == "PAD":
            pad_high = op["p"][0]
            tin = T[op["a"]]
            tout = T[op["out"]]
            assert tin["dtype"] == 1 and tout["dtype"] == 1
            assert tout["H"] == tin["H"] + pad_high and tout["W"] == tin["W"] and tout["C"] == tin["C"]
            x = view(op["a"])
            out = np.zeros((tout["H"], tout["W"], tout["C"]), dtype=np.float16)
            out[:tin["H"], :tin["W"], :tin["C"]] = x
            write(op["out"], out)
            st.hit("pad_half")
            f["pad"] += 1
            if table is not None:
                table.append(dict(
                    idx=oi, kind="PAD", name="%s<-%s" % (T[op["out"]]["name"], T[op["a"]]["name"]),
                    in_t=op["a"], out_t=op["out"], in_view=tview(op["a"]),
                    out_view=tview(op["out"]),
                    params="pad_high=%d axis=1(H) low=0 const=0.0 HALF mode=WRAP" % pad_high,
                    detail="bottom %d rows zero" % pad_high))
        else:
            raise ValueError("unknown op kind %s" % kind)

    y = view(plan["output_id"])
    assert y.dtype == np.int8 and y.shape == (Hp0, Wp0, 16), (y.dtype, y.shape)
    return y[:H, :W, :].copy()


def run_xnnlfg2_g(x0, Wt, stats=None, table=None, weights_path=None):
    """XNNLFG2-G: compile the xnnlc_fg2 plan for x0.shape[:2] and execute it."""
    H, W, C = x0.shape
    assert C == 16 and H % 2 == 0 and W % 2 == 0, x0.shape
    st = stats if stats is not None else Stats()
    plan, blob = compile_fg2(H, W, weights_path)
    out = run_xfg2_plan(x0, plan, blob, st, table)
    return out, st


def compile_fg3(H, W, weights_path=None):
    """Compile the fused XNNLFG3 (39/36-op) plan with xnnlc_fg3.py; returns (plan, blob)."""
    wp = str(weights_path or (OUT / "lite_weights.bin"))
    key = (H, W, wp, "fg3")
    if key in _FG2_CACHE:
        return _FG2_CACHE[key]
    spec = importlib.util.spec_from_file_location(
        "xnnlc_fg3_mod", str(HERE / "xnnlc_fg3.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    p = mod.compile_lite_v3(wp, H, W)
    plan = dict(name=p.name, H=p.H, W=p.W, H1=p.H1, W1=p.W1, Hp1=p.Hp1, Wp1=p.Wp1,
                Hp0=p.Hp0, Wp0=p.Wp0, Hpad=p.Hpad, N0=p.N0, N1=p.N1,
                input_id=p.input_id, output_id=p.output_id,
                buffers=[dict(b) for b in p.buffers],
                tensors=[dict(t) for t in p.tensors],
                convs=[dict(c) for c in p.convs],
                ops=[dict(kind=_XFG2_KIND[o[0]], a=o[1], b=o[2], out=o[3],
                          p=list(o[4:])) for o in p.ops])
    blob = bytes(p.blob)
    _FG2_CACHE[key] = (plan, blob)
    return plan, blob


def run_fg3_g(x0, Wt, stats=None, table=None, weights_path=None):
    """XNNLFG3-G: compile the fused plan for x0.shape[:2] and execute it."""
    H, W, C = x0.shape
    assert C == 16 and H % 2 == 0 and W % 2 == 0, x0.shape
    st = stats if stats is not None else Stats()
    plan, blob = compile_fg3(H, W, weights_path)
    out = run_xfg2_plan(x0, plan, blob, st, table)
    return out, st


def check_fg2_weights(plan, blob, Wt):
    """Verify every conv weight/bias in the FG2 blob against lite_ref weights Wt."""
    blob_u8 = np.frombuffer(blob, dtype=np.uint8)
    nchk = nsyn = nmis = 0
    bad = []
    add_pairs = []
    for c in plan["convs"]:
        nm = c["name"]
        w = blob_u8[c["w_off"]:c["w_off"] + c["w_len"]].view(np.int8).reshape(
            c["oc"], c["kh"], c["kw"], c["ic"]).transpose(0, 3, 1, 2)
        b = blob_u8[c["b_off"]:c["b_off"] + c["b_len"]].view("<i4").astype(np.int64)
        if nm.startswith("cast_"):
            nsyn += 1
            ident = np.eye(c["oc"], dtype=np.int8).reshape(c["oc"], c["oc"], 1, 1)
            if not (np.array_equal(w, ident) and np.all(b == 0) and c["shift"] == 0
                    and c["ic"] == c["oc"] and c["kh"] == 1 and c["kw"] == 1):
                bad.append(nm)
                nmis += 1
            continue
        if nm.startswith("add_"):
            nsyn += 1
            oc, ic = c["oc"], c["ic"]
            ok = c["kh"] == 1 and c["kw"] == 1 and ic == 2 * oc and np.all(b == 0)
            if ok:
                B = w[:, :, 0, 0]
                wa = np.diag(B[:, :oc])
                wb = np.diag(B[:, oc:])
                off = B.copy()
                np.fill_diagonal(off[:, :oc], 0)
                np.fill_diagonal(off[:, oc:], 0)
                ok = (np.all(off == 0) and np.all(wa == wa[0]) and np.all(wb == wb[0])
                      and 0 < int(wa[0]) <= 127 and 0 < int(wb[0]) <= 127)
                if ok:
                    add_pairs.append((nm, int(wa[0]), int(wb[0]), c["shift"]))
            if not ok:
                bad.append(nm)
                nmis += 1
            continue
        nchk += 1
        ref = None
        if nm in Wt:
            ref = Wt[nm]
        elif nm in ("l1_d_lo", "l1_d_hi", "l2_f_lo", "l2_f_hi", "l3_f_lo", "l3_f_hi"):
            wr, br = Wt[nm[:-3]]
            sl = slice(0, 16) if nm.endswith("_lo") else slice(16, 32)
            ref = (wr[sl], br[sl])
        elif nm == "l3_up_lo":
            wr, br = Wt["l3_up"]
            ref = (wr[:, :16], br)
        elif nm == "l3_up_hi":
            wr, br = Wt["l3_up"]
            ref = (wr[:, 16:], np.zeros(64, dtype=np.int64))
        if ref is None:
            bad.append(nm + "(unmapped)")
            nmis += 1
            continue
        wr, br = ref
        if not (np.array_equal(w, np.asarray(wr, dtype=np.int8))
                and np.array_equal(b, np.asarray(br, dtype=np.int64))):
            bad.append(nm)
            nmis += 1
    return dict(real_convs=nchk, synthetic_convs=nsyn, mismatches=nmis, bad=bad,
                add_pairs=add_pairs)


def fg2_plan_table_lines(plan, rows):
    """Render plan metadata + per-op table (tensor/view indices and params)."""
    lines = []
    lines.append("plan: H=%(H)d W=%(W)d  L0 [%(Hp0)d x %(Wp0)d]  L1 [%(Hp1)d x %(Wp1)d]  "
                 "Hpad=%(Hpad)d  N0=%(N0)d N1=%(N1)d" % plan)
    cnt = _fg2_plan_counts(plan)
    lines.append("counts: %s total=%d | buffers=%d tensors=%d convs=%d" % (
        " ".join("%s=%d" % kv for kv in sorted(cnt.items())), len(plan["ops"]),
        len(plan["buffers"]), len(plan["tensors"]), len(plan["convs"])))
    lines.append("buffers: " + ", ".join("b%d:%s(%dB)" % (b["id"], b["name"], b["bytes"])
                                         for b in plan["buffers"]))
    lines.append("tensors:")
    for t in plan["tensors"]:
        if t["cls"] == 0:
            lines.append("  t%-2d %-14s NHWC [1,%d,%d,%d] %-3s buf%d+%-8d %dB" % (
                t["id"], t["name"], t["H"], t["W"], t["C"], _XFG2_DTNAME[t["dtype"]],
                t["buf"], t["off"], t["bytes"]))
        elif t["cls"] == 1:
            lines.append("  t%-2d %-14s FLAT %dB %-3s buf%d+%d" % (
                t["id"], t["name"], t["bytes"], _XFG2_DTNAME[t["dtype"]], t["buf"], t["off"]))
        else:
            lines.append("  t%-2d %-14s CONST %dB %-3s blob+%d" % (
                t["id"], t["name"], t["bytes"], _XFG2_DTNAME[t["dtype"]], t["off"]))
    lines.append("ops (1-based):")
    for r in rows:
        lines.append("%2d %-6s %-24s in[%s] out[%s]\n       params: %s\n       detail: %s" % (
            r["idx"] + 1, r["kind"], r["name"], r["in_view"], r["out_view"],
            r["params"], r["detail"]))
    return lines


def _fg2_plan_counts(plan):
    cnt = {}
    for op in plan["ops"]:
        cnt[op["kind"]] = cnt.get(op["kind"], 0) + 1
    return cnt


def _fg2_expected_counts(plan):
    # xnnlc_fg2.py (18:54): relu = cast+Quantize UINT8 (no ACT); bottom pad = zero_
    # buffer pre-zero + Quantize only valid H1 rows (no PAD). PAD accepted if present.
    hp = plan["Hpad"] > 0
    return {"CONV": 27 if hp else 25, "QUANT": 5 if hp else 3,
            "GATHER": 12 if hp else 10}


def _fg2_counts_from_stats(st):
    c = st.counts
    return dict(CONV=c.get("conv", 0) + c.get("conv_half", 0), ACT=c.get("act_relu_half", 0),
                QUANT=c.get("quant_half_i8", 0) + c.get("quant_half_u8", 0),
                GATHER=c.get("gather_i8", 0) + c.get("gather_half", 0),
                PAD=c.get("pad_half", 0))


def _plan_sig(plan):
    return (plan["H"], plan["W"], plan["Hp1"], plan["Wp1"], plan["input_id"],
            plan["output_id"], plan["buffers"], plan["tensors"], plan["convs"],
            plan["ops"])


def run_fg2_table(Wt, H, W):
    """Print the full XNNLFG2-G op table (tensors/views/params) for HxW."""
    x0 = ref.make_input(H, W, 0, 48)
    gold = ref.run_lite(x0, Wt, checks=False)
    tbl = []
    out, st = run_xnnlfg2_g(x0, Wt, table=tbl)
    plan, blob = compile_fg2(H, W)
    for ln in fg2_plan_table_lines(plan, tbl):
        print(ln)
    nd = int((out != gold).sum())
    print("# verify %dx%d: gold_md5=%s out_md5=%s ndiff=%d %s" % (
        H, W, md5_bytes(gold), md5_bytes(out), nd, "OK" if nd == 0 else "MISMATCH"))
    return nd == 0


def run_fg2_suite(Wt, stress=False):
    """Acceptance suite for XNNLFG2-G: bit-exact vs lite_ref + .xfg2/JSON cross-check."""
    ok_all = True
    plan0, blob0 = compile_fg2(8, 12)
    wchk = check_fg2_weights(plan0, blob0, Wt)
    print("XNNLFG2-G acceptance: xnnlc_fg2.py compile + device-exact plan interpreter")
    print("  weights check (8x12): real_convs=%d synthetic_convs=%d mismatches=%d %s" % (
        wchk["real_convs"], wchk["synthetic_convs"], wchk["mismatches"],
        wchk["bad"] if wchk["bad"] else ""))
    for nm, wa, wb, sh in wchk["add_pairs"]:
        print("    %-8s W=[%d*I | %d*I] shift=%d" % (nm, wa, wb, sh))
    ok_all &= wchk["mismatches"] == 0

    cases = [
        ("8x12", load_case("8x12"), OUT / "lite_out_8x12.bin"),
        ("16x16", load_case("16x16"), OUT / "lite_out_16x16.bin"),
        ("64x40", load_case("64x40"), OUT / "lite_out_64x40.bin"),
        ("540x960", load_case("540x960"), OUT / "lite_out_540x960.bin"),
        ("270x480", ref.make_input(270, 480, 0, 48), None),
        ("8x10", ref.make_input(8, 10, 0, 48), None),
        ("14x14", ref.make_input(14, 14, 0, 48), None),
        ("12x10", ref.make_input(12, 10, 0, 48), None),
        ("10x10", ref.make_input(10, 10, 0, 48), None),
        ("6x6", ref.make_input(6, 6, 0, 48), None),
        ("18x12", ref.make_input(18, 12, 0, 48), None),
        ("32x24", ref.make_input(32, 24, 0, 48), None),
    ]
    for label, x0, outbin in cases:
        H, W = x0.shape[:2]
        gold = ref.run_lite(x0, Wt, checks=False)
        gmd5 = md5_bytes(gold)
        bin_note = ""
        if outbin is not None and Path(outbin).exists():
            ob = np.fromfile(outbin, dtype=np.int8).reshape(-1)
            same = bool(np.array_equal(ob, gold.reshape(-1)))
            bin_note = " golden_bin(%s)=%s" % (Path(outbin).name, "same" if same else "DIFF")
            ok_all &= same
        plan, blob = compile_fg2(H, W)
        out, st = run_xnnlfg2_g(x0, Wt)
        nd = int((out != gold).sum())
        ok = (nd == 0 and out.shape == gold.shape and out.dtype == gold.dtype)
        ok_all &= ok
        pc = _fg2_plan_counts(plan)
        exp = _fg2_expected_counts(plan)
        cnt_ok = (all(pc.get(k, 0) == v for k, v in exp.items())
                  and pc.get("ACT", 0) in (0, 3)
                  and pc.get("PAD", 0) in (0, 2)
                  and sum(pc.values()) == sum(exp.values()) + pc.get("ACT", 0) + pc.get("PAD", 0))
        sc = _fg2_counts_from_stats(st)
        stats_ok = all(sc[k] == pc.get(k, 0) for k in sc)
        ok_all &= cnt_ok and stats_ok
        print("  %-7s in_md5=%s gold_md5=%s%s" % (label, md5_bytes(x0), gmd5, bin_note))
        print("          plan: L1[%dx%d] Hpad=%d N0=%d N1=%d ops=%d [%s]%s" % (
            plan["Hp1"], plan["Wp1"], plan["Hpad"], plan["N0"], plan["N1"],
            len(plan["ops"]),
            " ".join("%s=%d" % kv for kv in sorted(pc.items())),
            "" if cnt_ok else " COUNTS_EXPECTED=%s" % exp))
        print("          out_md5=%s ndiff=%d %s%s" % (
            md5_bytes(out), nd, "OK" if ok else "MISMATCH",
            "" if stats_ok else " STATS_COUNTS_DIFF %s" % sc))
        xfg2 = OUT / "xfg2" / ("test_%dx%d.xfg2" % (H, W))
        if xfg2.exists():
            bp, bblob = load_xfg2(xfg2)
            same_live = (_plan_sig(bp) == _plan_sig(plan)) and (bblob == blob)
            bout = run_xfg2_plan(x0, bp, bblob)
            bnd = int((bout != gold).sum())
            jpath = xfg2.with_suffix(".json")
            json_bin = None
            if jpath.exists():
                jd = json.loads(jpath.read_text())
                json_bin = (jd["ops"] == bp["ops"] and jd["convs"] == bp["convs"]
                            and jd["tensors"] == bp["tensors"] and jd["buffers"] == bp["buffers"])
            ok2 = bnd == 0
            ok_all &= ok2
            print("          artifact %s: run_md5=%s ndiff=%d %s | bin==json:%s bin==live_plan:%s%s" % (
                xfg2.name, md5_bytes(bout), bnd, "OK" if ok2 else "MISMATCH",
                json_bin, same_live,
                "" if same_live else " (stale artifact vs current xnnlc_fg2.py)"))
        if label == "540x960":
            f = st.fg2
            print("          fg2 stats: max_conv_acc=%d max_add_acc=%d add_wmax=%d RNE_ties=%d max_idx=%d" % (
                f["max_conv_acc"], f["max_add_acc"], f["add_wmax"], f["ties"], f["max_idx"]))

    if stress:
        print("\n[stress] XNNLFG2-G random inputs + extremes:")
        trials = []
        for seed, amp in ((1, 127), (2, 127), (3, 127), (4, 64), (5, 1), (6, 127)):
            trials.append(("64x40 s%d a%d" % (seed, amp), ref.make_input(64, 40, seed, amp)))
        for seed, amp in ((1, 127), (2, 127), (3, 127)):
            trials.append(("8x10 s%d a%d" % (seed, amp), ref.make_input(8, 10, seed, amp)))
        trials.append(("8x10 all-127", np.full((8, 10, 16), 127, dtype=np.int8)))
        trials.append(("8x10 all--128", np.full((8, 10, 16), -128, dtype=np.int8)))
        trials.append(("64x40 all-127", np.full((64, 40, 16), 127, dtype=np.int8)))
        trials.append(("64x40 all--128", np.full((64, 40, 16), -128, dtype=np.int8)))
        trials.append(("270x480 s1 a127", ref.make_input(270, 480, 1, 127)))
        for label, xs in trials:
            gold = ref.run_lite(xs, Wt, checks=False)
            out, st2 = run_xnnlfg2_g(xs, Wt)
            nd = int((out != gold).sum())
            ok_all &= nd == 0
            print("  %-18s md5=%s ndiff=%-6d %s" % (
                label, md5_bytes(out), nd, "OK" if nd == 0 else "MISMATCH"))
    print("\nXNNLFG2-G SUMMARY:", "ALL BIT-EXACT" if ok_all else "MISMATCH FOUND")
    return ok_all


PLANS = {
    # name: cfg.  "P1"/"P3" = add kernel-node; "P2" = conv-add only; "P4" = fp16 add pipeline.
    # G* = plans that avoid the refuted primitives (Concat int8, int8 add kernel-node,
    # int8 Transpose): concat/D2S via xnnlScatterNdCreateGraph(int8, reduction=NONE).
    "G1-scatter-convadd": dict(add="conv", relu="u8", concat="scatter-hybrid", d2s="scatter1"),
    "G1all2-convadd": dict(add="conv", relu="u8", concat="scatter2", d2s="scatter1"),
    "G2-matmulew-scatter": dict(add="matmulew", relu="u8", concat="scatter1", d2s="scatter1"),
    "P3t-addquant-transcat": dict(add="addquant", relu="u8", concat="transpose", d2s="int8"),
    "P2bt-convadd-transcat": dict(add="conv", relu="u8", concat="transpose", d2s="int8"),
    "P1-addquant-act": dict(add="addquant", relu="half_act", concat="int8", d2s="int8"),
    "P3-addquant-u8": dict(add="addquant", relu="u8", concat="int8", d2s="int8"),
    "P2-convadd-act": dict(add="conv", relu="half_act", concat="int8", d2s="int8"),
    "P2b-convadd-u8": dict(add="conv", relu="u8", concat="int8", d2s="int8"),
    "P4-halfdemo-u8": dict(add="halfdemo", relu="u8", concat="int8", d2s="int8"),
    "F1-fconcat-convadd": dict(add="conv", relu="u8", concat="float", d2s="int8"),
    "F2-halfd2s": dict(add="addquant", relu="u8", concat="int8", d2s="half"),
    "F3-halfconcat": dict(add="addquant", relu="u8", concat="half", d2s="int8"),
    "P5-addf32-u8": dict(add="addquant", addacc="f32", relu="u8", concat="int8", d2s="int8"),
}

# human-readable op grouping for totals
GROUP = {
    "conv": "conv", "conv_ident_half": "conv(ident->HALF)", "conv_ident_float": "conv(ident->FLOAT)",
    "addquant_kernel": "add-kernel", "add_half_kernel": "add(HALF)",
    "concat_i8": "concat(i8)", "concat_half": "concat(HALF)", "concat_float": "concat(FLOAT)",
    "concat_transpose_i8": "concat(5D-transpose i8)",
    "scatter_i8": "scatterNd(i8)", "matmul_ew": "matmul(ew ADD)",
    "transpose_i8": "transpose(i8)", "transpose_half": "transpose(HALF)",
    "act_relu_half": "act(RELU HALF)", "quant_f16_s8": "quant(HALF->i8)",
    "quant_f16_u8": "quant(HALF->u8)", "quant_f32_s8": "quant(FLOAT->i8)",
    "matmul_epi_relu": "matmul(epi RELU)",
    "storage_pad": "(storage pad)", "crop_i8": "(crop i8)",
}


def fmt_counts(st):
    parts = []
    for k, v in st.counts.items():
        if k == "storage_pad":
            continue
        parts.append("%s=%d" % (GROUP.get(k, k), v))
    total = sum(v for k, v in st.counts.items() if k != "storage_pad")
    return total, ", ".join(sorted(parts))


# ----------------------------------------------------------------------------
# diagnostics
# ----------------------------------------------------------------------------
def ref_trace(x0, Wt, want=("m1", "m2", "m3", "c2", "c3", "up_sum")):
    """Reference pipeline capturing pre-quant accumulators of l1_e/l2_e/l3_e + tensors."""
    g = Wt
    tr = {}
    h1 = ref.conv2d_q(x0, g["l1_c3"][0], g["l1_c3"][1], 7, 1, 1)

    def raw_conv(x, w, b, shift, stride=1, pad=0):
        acc = _conv_acc(x, w, pad, stride) + np.asarray(b, dtype=np.int64)[None, None, :]
        return acc

    acc1 = raw_conv(h1, g["l1_e"][0], g["l1_e"][1], 9)
    tr["m1_acc"] = acc1
    tr["m1"] = ref.relu_q(ref.conv2d_q(h1, g["l1_e"][0], g["l1_e"][1], 9, 1, 0))
    f1 = ref.conv2d_q(tr["m1"], g["l1_f"][0], g["l1_f"][1], 6, 1, 0)
    r = ref.add_q(f1, 1, x0, 0, 1)
    w_d, b_d = g["l1_d"]
    d0_lo = ref.conv2d_q(r, w_d[:16], b_d[:16], 6, 2, 0)
    d0_hi = ref.conv2d_q(r, w_d[16:], b_d[16:], 7, 2, 0)
    h2 = ref.conv2d_q(d0_lo, g["l2_c3"][0], g["l2_c3"][1], 8, 1, 1)
    c2 = ref.concat_c(h2, d0_hi)
    tr["c2"] = c2
    acc2 = raw_conv(c2, g["l2_e"][0], g["l2_e"][1], 8)
    tr["m2_acc"] = acc2
    tr["m2"] = ref.relu_q(ref.conv2d_q(c2, g["l2_e"][0], g["l2_e"][1], 8, 1, 0))
    wf, bf = g["l2_f"]
    f2_lo = ref.conv2d_q(tr["m2"], wf[:16], bf[:16], 6, 1, 0)
    f2_hi = ref.conv2d_q(tr["m2"], wf[16:], bf[16:], 7, 1, 0)
    e0_lo = ref.add_q(f2_lo, 1, d0_lo, 0, 1)
    e0_hi = ref.add_q(f2_hi, 1, d0_hi, 0, 1)
    h3 = ref.conv2d_q(e0_lo, g["l3_c3"][0], g["l3_c3"][1], 8, 1, 1)
    c3 = ref.concat_c(h3, e0_hi)
    tr["c3"] = c3
    acc3 = raw_conv(c3, g["l3_e"][0], g["l3_e"][1], 7)
    tr["m3_acc"] = acc3
    tr["m3"] = ref.relu_q(ref.conv2d_q(c3, g["l3_e"][0], g["l3_e"][1], 7, 1, 0))
    wf, bf = g["l3_f"]
    f3_lo = ref.conv2d_q(tr["m3"], wf[:16], bf[:16], 6, 1, 0)
    f3_hi = ref.conv2d_q(tr["m3"], wf[16:], bf[16:], 6, 1, 0)
    z3_lo = ref.add_q(f3_lo, 1, e0_lo, 1, 1)
    z3_hi = ref.add_q(f3_hi, 0, e0_hi, 1, 0)
    wu, bu = g["l3_up"]
    up_lo = ref.conv2d_q(z3_lo, wu[:, :16], bu, 8, 1, 0)
    up_hi = ref.conv2d_q(z3_hi, wu[:, 16:], np.zeros(64, dtype=np.int32), 8, 1, 0)
    up_sum = ref.add_q(up_lo, 1, up_hi, 1, 1)
    tr["up_sum"] = up_sum
    tr["e0_lo"] = e0_lo
    tr["e0_hi"] = e0_hi
    tr["d0_lo"] = d0_lo
    tr["d0_hi"] = d0_hi
    return tr


def diag_conv_half_fused(tr, Wt):
    """Quantify the 'producing conv outputs HALF directly' shortcut.

    If xnnlConvCreateGraph(int8 in, HALF out) returns the raw SDP value as fp16
    (no int8 RNE/clamp), then relu(HALF(raw)) -> quantize differs from
    relu(conv_i8) wherever fp16 loses precision near a .5 rounding boundary.
    """
    print("\n[diag] relu via producing conv -> HALF (raw fp16, no int8 rounding) vs golden:")
    for key, xkey, shift in (("l1_e", "m1_acc", 9), ("l2_e", "m2_acc", 8), ("l3_e", "m3_acc", 7)):
        raw = tr[key.replace("l1_e", "m1_acc")] if False else None
    for name, acc_key, shift in (("l1_e", "m1_acc", 9), ("l2_e", "m2_acc", 8), ("l3_e", "m3_acc", 7)):
        acc = tr[acc_key]
        val = acc.astype(np.float64) * (2.0 ** -shift)
        h_raw = val.astype(F16)                      # conv int8->HALF raw output
        h_relu = np.maximum(h_raw, F16(0))
        q = np.rint(h_relu.astype(F32)).astype(np.int64)
        q = clamp_i8(q)
        gold = tr[acc_key.replace("_acc", "")]
        diff = (q != gold)
        print("  %-5s pre-quant range [%d,%d] -> mismatch %d/%d (%.3f%%) max|diff|=%d ; "
              "if conv HALF-out rounds+RNE+clamps to int8 first: mismatch 0 (f16 holds int8 exactly)" % (
                  name, int(np.floor(val.min())), int(np.ceil(val.max())),
                  int(diff.sum()), diff.size, 100.0 * diff.mean(),
                  int(np.abs(q.astype(np.int64) - gold.astype(np.int64)).max())))
        # variant B: conv outputs fp16(raw) without clamp (values > 2048 lose int precision)
        bad_mod = []
        vmod = np.abs(val * 2.0 ** shift)  # = |acc+b| ; half holds integers up to 2048
        print("        |acc+b| max=%d (>2048 in %d elems: fp16 integer precision loss for |acc+b|>2048)" % (
            int(np.abs(acc).max()), int((np.abs(acc) > 2048).sum())))


def diag_half_range(tr):
    """Worst-case fp16 exactness bounds for the add-half pipeline."""
    print("\n[diag] add/HALF pipeline exactness bounds (all 7 adds, integer operands):")
    in_hi = 127
    print("  scaled operand range: (ea-eo) in {0,1,-1} -> |a*2^(ea-eo)| <= 254; "
          "sum max |a*2^(ea-eo) + b*2^(eb-eo)| <= %d < 2048 (fp16 exact ints); half-integers exact: "
          "binade [128,256) fp16 ulp=0.125 <= 0.5 -> exact." % (254 + 127))
    print("  per-add real-data operand magnitudes at output scale (int8-saturating kernel risk):")
    return in_hi


def diag_split_conv(x0, Wt):
    """Error of eliminating CONCAT by splitting 1x1 conv along input channels."""
    print("\n[diag] concat elimination via split 1x1 conv (l2_e / l3_e): exactness check")
    tr = ref_trace(x0, Wt)
    for name, ckey, sh in (("l2_e", "c2", 8), ("l3_e", "c3", 7)):
        c = tr[ckey]
        w, b = Wt[name]
        full = ref.conv2d_q(c, w, b, sh, 1, 0)
        C = c.shape[2] // 2
        p1 = ref.conv2d_q(c[:, :, :C], w[:, :C], b, sh, 1, 0)      # bias in branch 1
        p2 = ref.conv2d_q(c[:, :, C:], w[:, C:], np.zeros_like(b), sh, 1, 0)
        split = clamp_i8(p1.astype(np.int64) + p2.astype(np.int64))
        d = split.astype(np.int64) - full.astype(np.int64)
        sat1 = int((np.abs(p1.astype(np.int64)) == 128).sum()) + int((np.abs(p2.astype(np.int64)) == 128).sum())
        # branch 2 with bias instead
        p1b = ref.conv2d_q(c[:, :, :C], w[:, :C], np.zeros_like(b), sh, 1, 0)
        p2b = ref.conv2d_q(c[:, :, C:], w[:, C:], b, sh, 1, 0)
        split_b = clamp_i8(p1b.astype(np.int64) + p2b.astype(np.int64))
        db = split_b.astype(np.int64) - full.astype(np.int64)
        # fp16 partials variant: conv int8 in -> HALF out on branches, fp16 add, quantize
        raw1 = (_conv_acc(c[:, :, :C], w[:, :C], 0, 1) + b[None, None, :]).astype(np.float64) * 2.0 ** -sh
        raw2 = _conv_acc(c[:, :, C:], w[:, C:], 0, 1).astype(np.float64) * 2.0 ** -sh
        hs = raw1.astype(F16) + raw2.astype(F16)
        split_h = clamp_i8(np.rint(hs.astype(F32)).astype(np.int64))
        dh = split_h.astype(np.int64) - full.astype(np.int64)
        print("  %s (%d elems): int8 split: mismatch %d (%.2f%%) max|d|=%d sat_partials=%d ; "
              "bias-branch2: mismatch %d (%.2f%%) max|d|=%d ; fp16-partial split: mismatch %d (%.2f%%) max|d|=%d" % (
                  name, full.size, int((d != 0).sum()), 100.0 * (d != 0).mean(), int(np.abs(d).max()), sat1,
                  int((db != 0).sum()), 100.0 * (db != 0).mean(), int(np.abs(db).max()),
                  int((dh != 0).sum()), 100.0 * (dh != 0).mean(), int(np.abs(dh).max())))


def diag_add_magnitudes(tr):
    print("\n[diag] scaled operands per add on real data (max |a*2^(ea-eo)|, |b*2^(eb-eo)|):")
    # r: f1*2/2 (ea=1,eo=1) + x0/2 ; z3_hi: f3_hi*2 + e0_hi
    # only e0_hi/e0_lo/f3* are traced; report the ones we have
    for nm, key, ratio in (("e0_hi(ea=1,eo=2)", "e0_hi", 0.5), ("e0_lo(ea=1,eo=2)", "e0_lo", 0.5),
                           ("d0_hi(ea=0,eo=1)", "d0_hi", 0.5), ("d0_lo(ea=0,eo=1)", "d0_lo", 0.5)):
        v = tr[key].astype(np.int64)
        print("    %-18s operand max=%d -> scaled by %s = %.1f (fits int8: %s)" % (
            nm, int(np.abs(v).max()), ratio, float(np.abs(v).max()) * ratio, np.abs(v).max() * ratio <= 127))


# ----------------------------------------------------------------------------
# test harness
# ----------------------------------------------------------------------------
def md5_bytes(a):
    return hashlib.md5(np.ascontiguousarray(a).tobytes()).hexdigest()


def load_case(name):
    """Return (label, x0 int8) or None."""
    W, H = 0, 0
    if name == "8x12":
        p = OUT / "lite_in_8x12.bin"
        if not p.exists():
            return None
        x = np.fromfile(p, dtype=np.int8).reshape(8, 12, 16)
        return x
    if name == "16x16":
        p = OUT / "lite_in_16x16.bin"
        if not p.exists():
            return None
        return np.fromfile(p, dtype=np.int8).reshape(16, 16, 16)
    if name == "64x40":
        return ref.make_input(64, 40, 0, 48)
    if name == "540x960":
        return ref.make_input(540, 960, 0, 24)
    raise KeyError(name)


def run_case(label, x0, Wt, plans, verbose=True):
    print("\n=== %s  in[%s] md5=%s sum=%d ===" % (
        label, "x".join(map(str, x0.shape)), md5_bytes(x0), int(x0.astype(np.int64).sum())))
    t0 = time.time()
    gold = ref.run_lite(x0, Wt, checks=False)
    t_ref = time.time() - t0
    print("  ref  run_lite: md5=%s sum=%d min=%d max=%d (%.2fs)" % (
        md5_bytes(gold), int(gold.astype(np.int64).sum()), int(gold.min()), int(gold.max()), t_ref))
    ok_all = True
    results = {}
    for pname in plans:
        cfg = PLANS[pname]
        t0 = time.time()
        out, st = run_plan(x0, Wt, cfg)
        dt = time.time() - t0
        ndiff = int((out != gold).sum())
        md = md5_bytes(out)
        total, detail = fmt_counts(st)
        ok = (ndiff == 0 and out.shape == gold.shape and out.dtype == gold.dtype)
        ok_all = ok_all and ok
        results[pname] = (out, st, ndiff)
        print("  %-18s md5=%s ndiff=%d %s ops=%d [%s] addchk=%d/addmis=%d fp32mis=%d max|acc|=%d pads=%d (%.2fs)" % (
            pname, md, ndiff, "OK" if ok else "MISMATCH", total, detail,
            st.add_checks, st.add_mismatch, st.fp32_mismatch, st.max_abs_acc,
            len(st.padded_convs), dt))
    if verbose:
        return gold, results
    return gold, results


def emit_table(Wt, plan="P3-addquant-u8"):
    """Emit the complete NPU op table of a plan on 8x12."""
    x0 = load_case("8x12")
    if x0 is None:
        x0 = np.zeros((8, 12, 16), dtype=np.int8)
    tbl = []
    out, st = run_plan(x0, Wt, PLANS[plan], table=tbl)
    total, detail = fmt_counts(st)
    print("plan %s: 27 logical ops -> %d NPU ops [%s]" % (plan, total, detail))
    for i, r in enumerate(tbl):
        extra = " ".join("%s=%s" % (k, v) for k, v in r.items() if k not in ("op", "logical"))
        print("%2d %-12s %-58s %s" % (i + 1, r["logical"], r["op"], extra))


def print_costs(H=540, W=960):
    """MAC counts of the original 15 convs vs the rewrite overheads (P3 / P2b)."""
    Hp, Wp = H // 2, W // 2
    convs = [
        ("l1_c3", 16, 16, 3, 3, H, W), ("l1_e", 16, 32, 1, 1, H, W), ("l1_f", 32, 16, 1, 1, H, W),
        ("l1_d_lo", 16, 16, 2, 2, Hp, Wp), ("l1_d_hi", 16, 16, 2, 2, Hp, Wp),
        ("l2_c3", 16, 16, 3, 3, Hp, Wp), ("l2_e", 32, 64, 1, 1, Hp, Wp),
        ("l2_f_lo", 64, 16, 1, 1, Hp, Wp), ("l2_f_hi", 64, 16, 1, 1, Hp, Wp),
        ("l3_c3", 16, 16, 3, 3, Hp, Wp), ("l3_e", 32, 64, 1, 1, Hp, Wp),
        ("l3_f_lo", 64, 16, 1, 1, Hp, Wp), ("l3_f_hi", 64, 16, 1, 1, Hp, Wp),
        ("l3_up_lo", 16, 64, 1, 1, Hp, Wp), ("l3_up_hi", 16, 64, 1, 1, Hp, Wp),
    ]
    base = sum(ic * oc * kh * kw * h * w for _, ic, oc, kh, kw, h, w in convs)
    ident = 32 * 32 * H * W + 2 * (64 * 64 * Hp * Wp)
    convadd = (32 * 16 * H * W) + 3 * (32 * 16 * Hp * Wp) + (128 * 64 * Hp * Wp) + (32 * 16 * H * W)
    halfdemo = 2 * ident + 0  # two casts per add: 7 adds -> 14 casts, minus 6 already counted
    print("\n[cost] %dx%d:" % (H, W))
    for nm, ic, oc, kh, kw, h, w in convs:
        print("    %-9s %4dx%-4d C%2d->%-2d k%d stride   %12d MAC" % (nm, h, w, ic, oc, kh, ic * oc * kh * kw * h * w))
    print("  baseline 15 convs      : %d MAC (%.3f GMAC)" % (base, base / 1e9))
    print("  relu identity casts (3): %d MAC (%.3f GMAC) -> P1/P3 total %.3f GMAC (+%.1f%%)" % (
        ident, ident / 1e9, (base + ident) / 1e9, 100 * ident / base))
    print("  conv-add overhead (7)  : %d MAC (%.3f GMAC) -> P2/P2b total %.3f GMAC (+%.1f%%)" % (
        convadd, convadd / 1e9, (base + ident + convadd) / 1e9, 100 * (ident + convadd) / base))
    print("  fp16 add-pipeline casts: +%d MAC (14 identity casts total incl. 3 relu)" % (14 * (32 * 32 * H * W + 2 * 64 * 64 * Hp * Wp) // 3))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--large", action="store_true", help="also run 540x960")
    ap.add_argument("--plans", default="G1-scatter-convadd,G1all2-convadd,G2-matmulew-scatter,P3t-addquant-transcat,P2bt-convadd-transcat,P3-addquant-u8,P1-addquant-act,P2b-convadd-u8,P2-convadd-act,P4-halfdemo-u8,F1-fconcat-convadd,F2-halfd2s,F3-halfconcat,P5-addf32-u8")
    ap.add_argument("--emit-table", action="store_true")
    ap.add_argument("--plan", default="G1-scatter-convadd")
    ap.add_argument("--no-diag", action="store_true")
    ap.add_argument("--stress", action="store_true", help="random-input stress tests on 64x40")
    ap.add_argument("--fg2", action="store_true",
                    help="run XNNLFG2-G acceptance suite (8x12..540x960/270x480/8x10 + .xfg2 cross-check)")
    ap.add_argument("--fg2-stress", action="store_true",
                    help="also run XNNLFG2-G random-seed/amp/extreme stress tests")
    ap.add_argument("--fg2-table", nargs="?", const="540x960", default=None,
                    help="print full XNNLFG2-G op table for HxW (default 540x960)")
    ap.add_argument("--cost", action="store_true", help="print MAC cost breakdown at 540x960")
    a = ap.parse_args()
    Wt = ref.load_weights()
    if a.fg2_table is not None:
        H, W = [int(v) for v in a.fg2_table.lower().split("x")]
        ok = run_fg2_table(Wt, H, W)
        return 0 if ok else 1
    if a.fg2 or a.fg2_stress:
        ok = run_fg2_suite(Wt, stress=a.fg2_stress)
        return 0 if ok else 1
    if a.emit_table:
        emit_table(Wt, a.plan)
        return 0
    if a.cost:
        print_costs(540, 960)
        return 0
    plans = [p.strip() for p in a.plans.split(",") if p.strip()]
    cases = ["8x12", "16x16", "64x40"] + (["540x960"] if a.large else [])
    all_ok = True
    for cname in cases:
        x = load_case(cname)
        if x is None:
            print("[skip] no input bin for", cname)
            continue
        gold, results = run_case(cname, x, Wt, plans)
        # acceptance: G1/G1all2/G2 (recommended, ScatterNd concat/D2S) + legacy plans
        # must be bit-exact
        for key in ("G1-scatter-convadd", "G1all2-convadd", "G2-matmulew-scatter",
                    "P3t-addquant-transcat", "P2bt-convadd-transcat",
                    "P3-addquant-u8", "P2b-convadd-u8", "P1-addquant-act"):
            if key in results:
                out, st, nd = results[key]
                all_ok = all_ok and nd == 0
    if not a.no_diag and "64x40" in cases:
        x64 = load_case("64x40")
        tr = ref_trace(x64, Wt)
        diag_conv_half_fused(tr, Wt)
        diag_add_magnitudes(tr)
        diag_split_conv(x64, Wt)
    if a.stress and "64x40" in cases:
        print("\n[stress] random extremes on 64x40 (recommended G1 + G1all2 + G2):")
        for seed, amp in ((1, 127), (2, 127), (3, 64)):
            xs = ref.make_input(64, 40, seed, amp)
            gold = ref.run_lite(xs, Wt, checks=False)
            for p in ("G1-scatter-convadd", "G1all2-convadd", "G2-matmulew-scatter"):
                out, st = run_plan(xs, Wt, PLANS[p])
                nd = int((out != gold).sum())
                all_ok = all_ok and nd == 0
                print("  seed=%d amp=%d %-18s ndiff=%d %s" % (seed, amp, p, nd, "OK" if nd == 0 else "MISMATCH"))
        for label, val in (("all-127", 127), ("all--128", -128)):
            xs = np.full((64, 40, 16), val, dtype=np.int8)
            gold = ref.run_lite(xs, Wt, checks=False)
            out, st = run_plan(xs, Wt, PLANS["G1-scatter-convadd"])
            nd = int((out != gold).sum())
            all_ok = all_ok and nd == 0
            print("  %-8s %-22s ndiff=%d %s" % (label, "G1-scatter-convadd", nd, "OK" if nd == 0 else "MISMATCH"))
    print("\nSUMMARY:", "ALL BIT-EXACT" if all_ok else "MISMATCH FOUND")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
