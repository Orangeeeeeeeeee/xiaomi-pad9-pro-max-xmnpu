#!/usr/bin/env python3
"""xmnpu_graph_compiler.py - tiny graph compiler / numpy interpreter for the
self-hosted xmnpu kernels (ONNX-subset style JSON IR).

IR (JSON):
{
  "inputs": [{"name": "x", "bytes": 300, "init": "in"|"out"|"zero"|"hex:..."}],
  "nodes": [
    {"op": "copy", "in": ["x"], "out": "y", "len": 300},
    {"op": "zero", "in": ["x"], "out": "z", "len": 300},
    {"op": "fill", "in": ["x"], "out": "f", "value": 171, "len": 300},
    {"op": "not_u8", "in": ["x"], "out": "n", "len": 300},
    {"op": "abs_f32", "in": ["x"], "out": "a", "len": 64}
  ],
  "outputs": ["y", "z", "f", "n", "a"]
}

Every node writes a new output tensor (SSA).  Buffers are allocated with
4 KiB granularity by the runner; buffer init "in" is the kgraph runner pattern
(byte i = (i*37+11)&0xff), "out" is 0x55 sentinel.

Emitted plan is consumed by tools/npu/out/xmnpu_kgraph_run (xmnpu_kgraph_run.cpp):
  buf NAME SIZE [in|out|zero]
  node ID ELF KERNEL arg=ptr:OUT arg=ptr:IN arg=u64:LEN
The numpy interpreter computes the expected output bytes so a host can verify
the device result (`--expected FILE`).
"""
import argparse
import hashlib
import hashlib
import json
import os
import sys
import numpy as np

WS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import xmnpu_conv_ops as CO
import xmnpu_dense as DN
import xmnpu_quant_stock_ops as SQ
import xmnpu_kernels_elem as KE
import xmnpu_phase as PH
import xmnpu_exactconv_ops as EO
import xmnpu_kernels_exactconv as KX
import xmnpu_fp8_quant as FQ
import xmnpu_layout_ops as LO  # kc-elem task-41: layout nodes expanded to copy2d/gather before compilation
import xmnpu_kernels_pool as PL  # kc-asm task-39: pool nodes expanded to gather/tile/dense/scale
import xmnpu_kernels_bcast as BC  # kc-asm task-44: fixed f16 scalar-broadcast kernels
import xmnpu_tileir_ops as TO  # kc-elem task-48: Tile IR v1 generated pointwise kernels
import xmnpu_ops as XOPS  # kc-asm task-53: reduce/pad_reflect/resize/div primitives
import xmnpu_kernels_vecpoint as VP  # kc-asm task-74: fixed 512-lane f32 pointwise ELF for large fma/scale
import xmnpu_int8_ops as I8OPS  # kc-asm task-79/83: int8 semantic lowering hooks (local-only; no device plan yet)
KERNEL_DIR = "kernels"  # relative to the runner cwd on device
CONV_ELF = "convSplitHW.elf"
CONV_KERNEL = "convSplitHW"
# self-hosted dense f32 elementwise kernels (kc-elem, notes/xmnpu-elem-kernels.md):
#   elem_affine_f32: y=clamp((a*ka + b*kb)+bias, lo, hi), b optional (=0)
#   elem_mul_f32:    y=clamp(a*b + bias, lo, hi)
#   node fields: a=, b= (optional), out=, len= (default 512), ka/kb/bias/lo/hi
#   (mul: bias/lo/hi). 3 TMA (A gid0, B gid1, C gid2) + 3 u32, 512-lane,
#   R=ceil(len/512) rows, N=R*512 elements processed.
#   ELF: canonical configs (5, see xmnpu_kernels_elem.CANONICAL_CONFIGS) ->
#   prebuilt artifacts/xmnpu/kernels/elem.elf; any other config -> per-graph
#   elem_<md5[:8]>.elf (build via elem_elf_bytes / write_elem_elf).
ELEM_OPS = ("elem_affine_f32", "elem_mul_f32")
# 精确相位卷积 (kc-fsr402-exactconv, notes/xmnpu-exact-conv.md):
#   op "exactconv" 节点; spec = ExactConvSpec 字段 dict (in_kind/w_kind/out_kind/
#   C/OC/phases/phase_base/bias/post_scale/w_scale/weight_mode); in=[A,B] 两个
#   预打包 hex/上游 buffer (A 4 相位平面 EO.pack_a; B replicated 权重 EO.pack_b),
#   n_pix 像素数; ELF = artifacts/xmnpu/kernels/exactconv.elf (canonical 6 内核
#   或同 spec 的内置 kernel); args = 3 TMA + 3 u32; dispatch=n_blocks.
EXACT_OPS = ("exactconv",)
# E4M3FN 量化/解码 512-lane TMA 内核 (task-30, tools/xmnpu_fp8_quant.py):
#   fp8_quant  : f32[L] -> u8[L]      (Fp8QuantF32Kernel, ELF fp8_quant.elf)
#   fp8_dequant: u8[L]  -> f16[L]     (Fp8DequantF16Kernel)
# 布局与 dense_cvt 相同: 3 TMA (A=in, B=dummy same width, C=out) + 3 u32;
# R=ceil(L/512), N=R*512, dispatch=R, block=512, shared=0x20000.
FP8_OPS = {
    "fp8_quant": dict(kernel="Fp8QuantF32Kernel", in_elem=4, out_elem=1,
                      in_fmt=3, out_fmt=1, out_dtype="u8"),
    "fp8_dequant": dict(kernel="Fp8DequantF16Kernel", in_elem=1, out_elem=2,
                        in_fmt=1, out_fmt=2, out_dtype="f16"),
}
ELEM_ELF = KE.ELF_NAME
_ELEM_ELF_DIR = KE.ELF_DIR
# f16 scalar broadcast/clip kernels (kc-asm task-44, notes/xmnpu-bcast.md):
#   tile_clip_f16      {op,in:[x],out,len,lo?,hi?}   clamp(x,lo,hi), lo/hi f16
#   tile_add_bcast_f16 {op,in:[a],out,len,scalar}    y = f16(x + scalar)
#   tile_mul_bcast_f16 {op,in:[a],out,len,scalar}    y = f16(x * scalar)
#   fixed ELF bcast_f16.elf (3 kernels); runtime u32 slot6/7 carry lo/hi or scalar.
#   Only scalar constants are supported; per-channel b/C is rejected (no lane
#   shuffle / verified zero-stride TMA) and should use the full-buffer fallback.
BCAST_OPS = ("tile_clip_f16", "tile_add_bcast_f16", "tile_mul_bcast_f16")

def _conv_shape_check(dt, C, OC, KH=3, KW=3):
    """Device-probed stock convSplitHW dtype/shape constraints (2026-12-17)."""
    if dt not in ("f16", "i8"):
        raise SystemExit("conv: dtype must be f16 or i8")
    if KH != KW:
        raise SystemExit("conv %s: non-square kernel KH=%d KW=%d unsupported (stock convSplitHW is square-only; probe i8 1x3 fail; xnnl CreateGraph rejects KH!=KW)" % (dt, KH, KW))
    if dt == "f16":
        if C % 16 != 0:
            raise SystemExit("conv f16 (stock convSplitHW): C=%d unsupported; require C%%16==0 (C=8/24/40 fail on device)" % C)
        if OC % 16 != 0 and OC not in (1, 2, 4, 8):
            raise SystemExit("conv f16 (stock convSplitHW): OC=%d unsupported; probe 2026-12-17: pass OC in {1,2,4,8} or OC%%16==0; fail 3,5,6,7,10,12,14,15,17,20,24,28,40" % OC)
    else:
        if OC != 8 and OC % 16 != 0:
            raise SystemExit("conv i8 (stock convSplitHW): OC=%d unsupported; require OC=8 or OC%%16==0 (probe 2026-12-17: 8/16/32/48/64 pass; 4/6/12/18/20/24/40/56/72 fail)" % OC)
        if KH > 1 and not (C in (16, 32) or (C == 8 and OC % 16 == 0)):
            # i8 3x3 device probes 2026-12-17 21:35-21:38: pass C=8 (OC%16==0),
            # C=16, C=32; fail C=4,12,20,24,40,48,64 and C=8+OC=8. 1x1 passes
            # arbitrary C (4/8/24/48/64/128 probed). Not explained by wdst layout.
            raise SystemExit("conv i8 (stock convSplitHW): KH=%d C=%d unsupported; probe pass C=16/32 (and C=8 with OC%%16==0); fail C=4,12,20,24,40,48,64 and C=8+OC=8; 1x1 passes arbitrary C. Pad C to 16/32 or use 1x1." % (KH, C))


def _conv_mem_check(dt, H, W, C, OC, KH=3, KW=3, pad=1, out=None):
    """Reject f16 conv shapes whose stock convSplitHW smem sum p5+p6+p7 >= 0x80000.

    Device evidence 2026-12-21 (notes/xmnpu-m1-report.md §8.1, kc-model probes):
    H=13/W=224/C=16/OC=64/5x5 pad2 (p5+p6+p7=554496) FAILS (output rows 0..3
    corrupt), H=13 OC32 (342528) PASSES, H=12 OC64 (518144) PASSES.
    Earlier p0 scan (notes/xmnpu-fsr402-p0-e2e.md §3.2, f16 1x1 pad0) had
    p5+p6=0x7F800 PASS / 0x80000 FAIL (p7 was only 1024 there, compatible with
    the p7-inclusive strict bound).  (The 51x160 case now sums to 0x7FC00.)
      p5 = Hp*C*align16(Wp)*2, p6 = OH*align512(OW*OC*2),
      p7 = OC*K'*2, K'=kprime('f16',C,OC,KH,KW)
    Only f16 is guarded here; the boundary for i8 has not been scanned.
    """
    if dt != "f16":
        return
    Hp = H + 2 * pad
    Wp = W + 2 * pad
    OH = Hp - KH + 1
    OW = Wp - KW + 1
    if OH <= 0 or OW <= 0:
        raise SystemExit("conv node %r: invalid output size OH=%d OW=%d (H=%d W=%d KH=%d KW=%d pad=%d)" % (out, OH, OW, H, W, KH, KW, pad))
    p5 = Hp * C * CO.align(Wp, 16) * 2
    p6 = OH * CO.align(OW * OC * 2, 512)
    p7 = OC * CO.kprime("f16", C, OC, KH, KW) * 2
    if p5 + p6 + p7 >= 0x80000:
        raise SystemExit(
            "conv node %r: f16 p5+p6+p7=%d (p5=%d p6=%d p7=%d) >= 0x80000 (512 KiB) for H=%d W=%d C=%d OC=%d KH=%d KW=%d pad=%d; "
            "stock convSplitHW corrupts output at >= 0x80000 (notes/xmnpu-m1-report.md §8.1; f16 H13 OC64 5x5 FAIL, H12/H13-OC32 PASS). "
            "Split rows/cols into smaller graph chunks (e.g. max_col<=32 / row_chunks)."
            % (out, p5 + p6 + p7, p5, p6, p7, H, W, C, OC, KH, KW, pad))


def _conv_pack_weights(raw, dtype, KH, KW, C, OC):
    """Logical weights hex [OC,KH,KW,C] -> kernel buffer bytes."""
    if dtype == 'f16':
        w = np.frombuffer(raw, dtype='<f2')
        assert w.size == OC * KH * KW * C, (w.size, OC, KH, KW, C)
        w = w.reshape(OC, KH, KW, C)
        if C % 16 == 0:
            # Stock convSplitHW f16 weight buffer layout, established by
            # single-element device scan 2026-12-17 (C=32, OC=16, 3x3):
            #   [cb=C/16][kh][kw][oc][16]   (16 contiguous input channels)
            # For C==16 this degenerates to the previously known [kh][kw][oc][c].
            wf = w.reshape(OC, KH, KW, C // 16, 16)
            blocks = wf.transpose(3, 1, 2, 0, 4)  # [cb][kh][kw][oc][16]
            return np.ascontiguousarray(blocks).tobytes()
        return np.ascontiguousarray(w.transpose(1, 2, 0, 3)).tobytes()
    w = np.frombuffer(raw, dtype=np.int8)
    assert w.size == OC * KH * KW * C, (w.size, OC, KH, KW, C)
    return CO.i8_reorder(w.reshape(OC, KH, KW, C), KH, KW, C, OC)


def _conv_unpack_weights(packed, dtype, KH, KW, C, OC):
    """Kernel weight buffer bytes -> logical numpy array [OC,KH,KW,C]."""
    if dtype == 'f16':
        w = np.frombuffer(packed[:OC * KH * KW * C * 2], dtype=np.float16)
        if C % 16 == 0:
            blocks = w.reshape(C // 16, KH, KW, OC, 16)
            return blocks.transpose(3, 1, 2, 0, 4).reshape(OC, KH, KW, C).copy()
        return w.reshape(KH, KW, OC, C).transpose(2, 0, 1, 3).copy()
    Krow = KW * C
    Krow_pad = CO.align(Krow, 32)
    Kp = KH * Krow_pad
    buf = np.frombuffer(packed[:OC * Kp], dtype=np.int8)
    w = np.zeros((OC, KH, KW, C), dtype=np.int8)
    for kh in range(KH):
        for kb in range(Krow_pad // 32):
            for oc in range(OC):
                dst0 = ((kh * (Krow_pad // 32) + kb) * OC + oc) * 32
                for j in range(32):
                    k = kb * 32 + j
                    if k < Krow:
                        w[oc, kh, k // C, k % C] = buf[dst0 + j]
    return w


def _conv_ref(x, w, pad, dtype, per_tensor=True, xs=1.0, xb=0.0, cs=1.0,
              cb=0.0, p17=None, p18=None):
    """NumPy reference for one conv node; x [H,W,C], w [OC,KH,KW,C].

    i8 epilogue follows the SDP chunk/array semantics: real = acc*xs + xb,
    q = clip(rint(real*cs + cb), -128, 127), where xs/xb/cs/cb are scalars or
    per-OC arrays according to p17/p18 (resolved by CO.sdp_plan).
    """
    H, W, C = x.shape
    OC, KH, KW, _ = w.shape
    Hp, Wp = H + 2 * pad, W + 2 * pad
    OH, OW = Hp - KH + 1, Wp - KW + 1
    if dtype == 'f16':
        xpad = np.zeros((Hp, Wp, C), dtype=np.float32)
        xpad[pad:pad + H, pad:pad + W] = x.astype(np.float32)
        wf = w.astype(np.float32)
        acc = np.zeros((OH, OW, OC), dtype=np.float32)
        for kh in range(KH):
            for kw in range(KW):
                acc += xpad[kh:kh + OH, kw:kw + OW, :] @ wf[:, kh, kw, :].T
        return acc.astype(np.float16).tobytes()
    plan = CO.sdp_plan('i8', per_tensor, xs=xs, xb=xb, cs=cs, cb=cb,
                       p17=p17, p18=p18, OC=OC)
    xpad = np.zeros((Hp, Wp, C), dtype=np.int32)
    xpad[pad:pad + H, pad:pad + W] = x.astype(np.int32)
    wi = w.astype(np.int64)
    acc = np.zeros((OH, OW, OC), dtype=np.int64)
    for kh in range(KH):
        for kw in range(KW):
            acc += xpad[kh:kh + OH, kw:kw + OW, :] @ wi[:, kh, kw, :].T
    def vec(v):
        return np.asarray(v, dtype=np.float64) if isinstance(v, list) else float(v)
    real = acc.astype(np.float64) * vec(plan['xs']) + vec(plan['xb'])
    y = np.clip(np.rint(real * vec(plan['cs']) + vec(plan['cb'])), -128, 127).astype(np.int8)
    return y.tobytes()

def pattern(n: int) -> np.ndarray:
    return ((np.arange(n, dtype=np.int64) * 37 + 11) & 0xFF).astype(np.uint8)

# op -> (helper, elf, kernel, mode)
# mode: "u8_len" -> arg in = repeated buffer, arg len = byte count
OPS = {
    "copy":    dict(elf="asm_copyKernel.elf",     kernel="copyKernel",     kind="length"),
    "zero":    dict(elf="asm_kernels.elf",        kernel="zeroKernel",     kind="length"),
    "fill":    dict(elf="asm_kernels.elf",        kernel="fillKernelAB",   kind="length"),
    "not_u8":  dict(elf="asm_kernels.elf",        kernel="notU8Kernel",    kind="length", need_value=None),
    "abs_f32": dict(elf="asm_kernels.elf",        kernel="absF32Kernel",   kind="length"),
    # data-dependent unary kernels from kc-asm's alu set (out,in,len ABI)
    "neg_f32": dict(elf="asm_alu.elf",            kernel="negF32Kernel",   kind="length"),
    "abs_f16": dict(elf="asm_alu.elf",            kernel="absF16Kernel",   kind="length"),
    # runtime-scalar kernels (kc-asm kc-param-kernels, asm_param.elf):
    #   out[in]+in/out @slot0/2, len u64 @slot4, scale u32 @slot6, bias u32 @slot7
    "fma_f32": dict(elf="asm_param.elf",         kernel="fmaF32Kernel",   kind="fma"),
    "scale_f32": dict(elf="asm_param.elf",       kernel="scaleF32U64Kernel", kind="scale"),
    "clamp_fma_f32": dict(elf="asm_param.elf",   kernel="clampFmaF32Kernel", kind="fma"),
    # conversion / quant kernels (kc-isa2 kc-isa3-quant, quant.elf, out/in/n ABI)
    #   quant_u8/quant_i8 write 1 byte at out[4*i] (stride-4 sparse, 756/0c rint)
    "f32_to_s32": dict(elf="quant.elf",          kernel="f32_to_s32",     kind="length"),
    "s32_to_f32": dict(elf="quant.elf",          kernel="s32_to_f32",     kind="length"),
    "quant_u8": dict(elf="quant.elf",            kernel="quant_u8",       kind="length"),
    "quant_i8": dict(elf="quant.elf",            kernel="quant_i8",       kind="length"),
    "clamp_s32": dict(elf="quant.elf",           kernel="clamp_s32",      kind="length"),
    # NOTE: quant.elf's clamp_f32 recipe (quant_ops.py) fails on negatives on
    # device (max(.,0) appears inert); use the verified clampFmaF32Kernel with
    # scale=1,bias=0 for clamp[0,6] on f32.
    "clamp_f32": dict(elf="asm_param.elf",       kernel="clampFmaF32Kernel", kind="fma"),
    # CVT family (kc-isa2 kc-cvt-full, asm_cvt.elf; 4B lane model: 每元素占 4B 槽;
    # f32<->f16 时 f16 在低16位，高16位保持/清零按各 kernel 实测)
    "cvt_f32_f16": dict(elf="asm_cvt.elf", kernel="f32ToF16Kernel", kind="length"),
    "cvt_f16_f32": dict(elf="asm_cvt.elf", kernel="f16ToF32Kernel", kind="length"),
    "cvt_f32_s32": dict(elf="asm_cvt.elf", kernel="f32ToS32Kernel", kind="length"),
    "cvt_s32_f32": dict(elf="asm_cvt.elf", kernel="s32ToF32Kernel", kind="length"),
    "cvt_f32_u32": dict(elf="asm_cvt.elf", kernel="f32ToU32Kernel", kind="length"),
    "cvt_u32_f32": dict(elf="asm_cvt.elf", kernel="u32ToF32Kernel", kind="length"),
    "cvt_s8_f32":  dict(elf="asm_cvt.elf", kernel="s8ToF32Kernel",  kind="length"),
    "cvt_u8_f32":  dict(elf="asm_cvt.elf", kernel="u8ToF32Kernel",  kind="length"),
}
# Stock dense quant kernels (kc-conv, notes/xmnpu-quantraw.md):
#   op = stock_quant_<in>_<out> (in f16/f32 -> out i8/u8/i16/u16),
#   node params: len/W/R (Elements), scale= (f16 or f32 per scale_dtype), zp=,
#   optional scale_dtype=f16/f32 (defaults to in dtype), elf (default quant.elf).
#   Kernel = Quant_In{float,__half}_Scale{float,__half}_Out{int8_t,...}_Gen,
#   9 params: 2 TMA descs (out fmt1/2 gid2, in fmt2/3 gid1) + 5 u32 + 2 VA.
STOCK_QUANT_OPS = {}
for _qin in ("f16", "f32"):
    for _qout in ("i8", "u8", "i16", "u16"):
        STOCK_QUANT_OPS["stock_quant_%s_%s" % (_qin, _qout)] = dict(
            elf="quant.elf", kernel=SQ.kernel_name(_qin, None, _qout),
            kind="length", in_dtype=_qin, out_dtype=_qout)
OPS.update(STOCK_QUANT_OPS)
_Q_SZ = {"f16": 2, "f32": 4, "i8": 1, "u8": 1, "i16": 2, "u16": 2}
_Q_FMT = {"f16": 2, "f32": 3, "i8": 1, "u8": 1, "i16": 2, "u16": 2}
# self-hosted single-tile vector ALU kernels (kc-tiler, 512 lanes, block=512)
# op: (elf, kernel, dtype, alu, tma_fmt)
TILE_OPS = {}
for _dt, _fmt in (("f32", 3), ("f16", 2), ("u8", 1)):
    for _alu in ("add", "sub", "mul", "min", "max", "copy"):
        TILE_OPS["tile_%s_%s" % (_alu, _dt)] = (
            "demo_add_%s_%s.elf" % (_dt, _alu), "DemoAddKernel", _dt, _alu, _fmt)

GATHER_SPEC = {
    "i8":  ("gatherInt8TmaSt", 1),
    "u8":  ("gatherUint8TmaSt", 1),
    "f16": ("gatherHalfTmaSt", 2),
    "f32": ("gatherFloatTmaSt", 3),
}
_GATHER_BPP = {"i8": 1, "u8": 1, "f16": 2, "f32": 4}

def _gather_shape(nd):
    """[outer, D, inner] <- data dims; output [outer, K, inner] via gather on axis."""
    if "dims" in nd:
        dims = [int(v) for v in nd["dims"]]
        if not dims:
            raise SystemExit("gather: dims empty")
        axis = int(nd.get("axis", 0)) % len(dims)
        K = int(_need(nd, "K"))
        outer = 1
        for v in dims[:axis]:
            outer *= v
        D = dims[axis]
        inner = 1
        for v in dims[axis + 1:]:
            inner *= v
    else:
        outer = int(_need(nd, "outer")); D = int(_need(nd, "D"))
        inner = int(_need(nd, "inner")); K = int(_need(nd, "K"))
    if outer < 1 or D < 1 or inner < 1 or K < 1:
        raise SystemExit("gather: invalid shape outer=%d D=%d inner=%d K=%d" % (outer, D, inner, K))
    return outer, D, inner, K

def _need(node, key, default=None):
    v = node.get(key, default)
    if v is None:
        raise SystemExit("node %s: missing %r" % (node, key))
    return v

def _stock_quant_shape(nd):
    """Return (W, R, n) for stock_quant node.  W*R == n exactly (no padding)."""
    W = nd.get("W"); R = nd.get("R"); length = nd.get("len")
    if W is not None:
        W = int(W)
        if R is None:
            if length is None:
                R = 1
            else:
                length = int(length)
                if W <= 0 or length % W:
                    raise SystemExit("stock_quant: len=%r not divisible by W=%r" % (length, W))
                R = length // W
        else:
            R = int(R)
            if length is not None and int(length) != W * R:
                raise SystemExit("stock_quant: len=%r != W*R=%r" % (length, W * R))
    elif R is not None:
        R = int(R)
        if length is None:
            raise SystemExit("stock_quant: R=%r needs W or len" % R)
        length = int(length)
        if R <= 0 or length % R:
            raise SystemExit("stock_quant: len=%r not divisible by R=%r" % (length, R))
        W = length // R
    else:
        if length is None:
            raise SystemExit("stock_quant: need len or W/R")
        n = int(length)
        if n <= 0:
            raise SystemExit("stock_quant: len must be > 0")
        if n <= 1024:
            W, R = n, 1
        elif n % 512 == 0:
            W, R = 512, n // 512
        else:
            raise SystemExit("stock_quant: len=%d >1024 not divisible by 512; give W/R" % n)
    n = W * R
    if W <= 0 or R <= 0:
        raise SystemExit("stock_quant: invalid W=%d R=%d" % (W, R))
    if W > 1024:
        raise SystemExit("stock_quant: W=%d > 1024 unsupported (xnnl tested W<=1024)" % W)
    return W, R, n

def _stock_quant_spec(nd):
    op = nd["op"]
    info = STOCK_QUANT_OPS[op]
    in_dt, out_dt = info["in_dtype"], info["out_dtype"]
    scale_dt = (nd.get("scale_dtype") or in_dt).lower()
    if scale_dt not in ("f16", "f32"):
        raise SystemExit("stock_quant: scale_dtype=%r unsupported" % scale_dt)
    W, R, n = _stock_quant_shape(nd)
    return dict(in_dt=in_dt, out_dt=out_dt, scale_dt=scale_dt, W=W, R=R, n=n,
                kernel=SQ.kernel_name(in_dt, scale_dt, out_dt))

def _elem_cfg_of(nd):
    mode = "mul" if nd.get("op") == "elem_mul_f32" else "affine"
    return KE.norm_cfg(nd.get("ka", 1.0), nd.get("kb", 0.0),
                       nd.get("bias", 0.0), nd.get("lo", float("-inf")),
                       nd.get("hi", float("inf")), mode=mode)

def _elem_layout(nd):
    L = int(nd.get("len", 512))
    R = max(1, (L + 511) // 512)
    return L, R, R * 512

def _elem_names(nd):
    ins = nd.get("in", [])
    a_name = nd.get("a") or (ins[0] if len(ins) > 0 else None)
    if not a_name:
        raise SystemExit("elem node %r: missing a" % nd.get("out"))
    b_name = nd.get("b")
    if b_name is None and len(ins) > 1:
        b_name = ins[1]
    out = nd.get("out")
    if not out:
        raise SystemExit("elem node: missing out")
    return a_name, b_name, out

def _elem_elf_name(cfgs):
    """Elem ELF convention: canonical-only -> 'elem.elf' (prebuilt), else per-graph."""
    if not cfgs:
        return None
    if all(nm in KE.CANONICAL_CONFIGS for nm in cfgs):
        return ELEM_ELF
    h = hashlib.md5(",".join(sorted(cfgs)).encode()).hexdigest()[:8]
    return "elem_%s.elf" % h

def elem_elf_name(ir):
    """Return the elem ELF filename required by IR (None if no elem node)."""
    cfgs = {}
    for nd in ir.get("nodes", []):
        if nd.get("op") in ELEM_OPS:
            cfg = _elem_cfg_of(nd)
            cfgs[KE.kernel_name(cfg)] = cfg
    return _elem_elf_name(cfgs)

def elem_ref(nd, raw_a, raw_b=None):
    """numpy reference for one elem node; returns little-endian f32 bytes.

    N = R*512 elements (R=ceil(len/512)); raw_a/raw_b are raw f32 buffers
    (short/absent tail reads as zero, matching zero-padded graph buffers).
    Order per kernel: t1=a*ka; t2=b*kb; s=(t1+t2)+bias; clamp [lo, hi]
    (mul: s=(a*b)+bias; clamp). Every op rounds to f32 (RNE).
    """
    L, R, N = _elem_layout(nd)
    cfg = _elem_cfg_of(nd)
    f = lambda k: np.float32(KE.bits_f32(cfg[k]))
    raw_a = bytes(raw_a)[:N * 4].ljust(N * 4, b"\x00")
    a = np.frombuffer(raw_a, dtype="<f4")
    if raw_b is None:
        b = np.zeros(N, dtype=np.float32)
    else:
        raw_b = bytes(raw_b)[:N * 4].ljust(N * 4, b"\x00")
        b = np.frombuffer(raw_b, dtype="<f4")
    if cfg["mode"] == "mul":
        s = (a * b).astype(np.float32) + f("bias")
    else:
        t1 = (a * f("ka")).astype(np.float32)
        t2 = (b * f("kb")).astype(np.float32)
        s = (t1 + t2).astype(np.float32) + f("bias")
    y = np.minimum(np.maximum(s, f("lo")), f("hi")).astype("<f4")
    return y.tobytes()

def elem_elf_bytes(compiled):
    """Bytes of the elem ELF required by a compiled graph (None if none needed).

    Canonical graphs use prebuilt artifacts/xmnpu/kernels/elem.elf; other graphs
    get a graph-specific ELF built from all elem kernels used in the graph.
    """
    cfgs = compiled.get("elem_configs") or {}
    if not cfgs:
        return None
    if compiled.get("elem_elf") == ELEM_ELF:
        with open(os.path.join(_ELEM_ELF_DIR, ELEM_ELF), "rb") as f:
            return f.read()
    return KE.build_elf_bytes(cfgs)

def write_elem_elf(compiled, out_dir):
    """Write compiled graph's elem ELF (if any) into out_dir; (path, bytes) or None."""
    data = elem_elf_bytes(compiled)
    if data is None:
        return None
    os.makedirs(out_dir, exist_ok=True)
    name = compiled["elem_elf"]
    p = os.path.join(out_dir, name)
    if not (os.path.exists(p) and open(p, "rb").read() == data):
        with open(p, "wb") as f:
            f.write(data)
    return p, data

def _bcast_info(nd):
    """Parse a tile_*_bcast_f16 node -> dict; rejects unsupported per-channel."""
    op = nd["op"]
    ins = nd.get("in", []) or []
    a_name = nd.get("a") or (ins[0] if len(ins) > 0 else None)
    if not a_name:
        raise SystemExit("bcast node %s: missing input" % op)
    out = nd.get("out")
    if not out:
        raise SystemExit("bcast node %s: missing out" % op)
    L, R, N = BC._layout(nd)
    if op == "tile_clip_f16":
        lo = nd.get("lo", None)
        hi = nd.get("hi", None)
        lo_bits = BC.f16_u32(-np.inf if lo is None else lo)
        hi_bits = BC.f16_u32(np.inf if hi is None else hi)
        kernel = "TileClipF16Kernel"
    elif op in ("tile_add_bcast_f16", "tile_mul_bcast_f16"):
        if ("b" in nd) or ("b_in" in nd) or ("C" in nd):
            raise SystemExit(
                "%s: per-channel broadcast (b/C) is not supported natively "
                "(no lane shuffle or verified zero-stride TMA); materialize the "
                "bias buffer and use elem_affine_f32/tile_add, or keep the fallback" % op)
        if "scalar" not in nd:
            raise SystemExit("%s: missing scalar (or unsupported per-channel b/C)" % op)
        lo_bits = BC.f16_u32(nd["scalar"])
        hi_bits = 0
        kernel = ("TileAddBcastF16Kernel" if op == "tile_add_bcast_f16"
                  else "TileMulBcastF16Kernel")
    else:
        raise SystemExit("bcast node: unknown op %r" % op)
    return dict(op=op, a=a_name, out=out, L=L, R=R, N=N, kernel=kernel,
                lo_bits=lo_bits, hi_bits=hi_bits)

def _exact_spec(nd):
    """Parse exactconv node spec -> normalized EO.ExactConvSpec."""
    import dataclasses
    if "spec" in nd and isinstance(nd["spec"], dict):
        raw = dict(nd["spec"])
    else:
        raw = {f.name: nd[f.name] for f in dataclasses.fields(EO.ExactConvSpec) if f.name in nd}
    raw.setdefault("in_kind", "f16"); raw.setdefault("w_kind", "f16")
    raw.setdefault("out_kind", "f32"); raw.setdefault("C", 16); raw.setdefault("OC", 16)
    raw.setdefault("phases", 4); raw.setdefault("phase_base", 0)
    try:
        return EO.ExactConvSpec(**raw).norm()
    except (TypeError, ValueError) as e:
        raise SystemExit("exactconv node %r invalid spec: %s" % (nd.get("out"), e))



def _gemm_m8n_validate(nd):
    """Validate gemm_f32_m8k8_ab2b geometry/attrs; raise typed errors."""
    from xmnpu_ir import XmnpuError
    op = nd.get("op", "gemm_f32_m8k8_ab2b")
    node = nd.get("out")
    M = int(nd.get("M", 8))
    K = int(nd.get("K", 8))
    N = int(nd.get("N", 512))
    dtype = str(nd.get("dtype", "f32")).lower()
    if (M, K, N) != (8, 8, 512) or dtype != "f32":
        raise XmnpuError("E_GEMM_M8N_GEOMETRY",
                         "gemm_f32_m8k8_ab2b requires M=8,K=8,N=512 f32 "
                         "(got M=%d,K=%d,N=%d,dtype=%s)" % (M, K, N, dtype),
                         node=node, op=op)
    layout = str(nd.get("layout", nd.get("order", nd.get("memory_layout", "row-major"))))
    layout = layout.lower().replace("_", "-").replace(" ", "-")
    if layout not in ("row-major", "rowmajor"):
        raise XmnpuError("E_GEMM_M8N_GEOMETRY",
                         "gemm_f32_m8k8_ab2b requires row-major layout (got %r)" % layout,
                         node=node, op=op)
    transA = bool(nd.get("transA", nd.get("trans_a", False)))
    transB = bool(nd.get("transB", nd.get("trans_b", False)))
    if transA or transB:
        raise XmnpuError("E_UNSUPPORTED_ATTR",
                         "gemm_f32_m8k8_ab2b does not support transpose (transA=%s,transB=%s)"
                         % (transA, transB), node=node, op=op)
    bias = nd.get("bias", nd.get("beta", None))
    if bias not in (None, False, 0, 0.0, "none", "None"):
        raise XmnpuError("E_UNSUPPORTED_ATTR",
                         "gemm_f32_m8k8_ab2b does not support bias (got %r)" % (bias,),
                         node=node, op=op)
    act = nd.get("activation", nd.get("act", nd.get("relu", None)))
    if act not in (None, "", "none", "None", False, 0):
        raise XmnpuError("E_UNSUPPORTED_ATTR",
                         "gemm_f32_m8k8_ab2b does not support activation (got %r)" % (act,),
                         node=node, op=op)
    shared_B = nd.get("shared_B", nd.get("shared_b", True))
    if shared_B in (False, 0, "false", "False", "no"):
        raise XmnpuError("E_UNSUPPORTED_ATTR",
                         "gemm_f32_m8k8_ab2b requires shared B", node=node, op=op)
    # extra unknown attrs check (allow known)
    known = {"op", "in", "input", "out", "M", "K", "N", "dtype", "layout", "order",
             "memory_layout", "transA", "trans_a", "transB", "trans_b", "bias", "beta",
             "activation", "act", "relu", "shared_B", "shared_b", "gemm_backend"}
    for k in nd.keys():
        if k not in known:
            raise XmnpuError("E_UNSUPPORTED_ATTR",
                             "gemm_f32_m8k8_ab2b unsupported attr %r" % (k,),
                             node=node, op=op)


def compile_graph(ir):
    ir = LO.expand_ir(ir)  # kc-elem task-41: expand layout_* nodes to copy2d/gather (no new ELF)
    ir = PL.expand_ir(ir)  # kc-asm task-39: expand maxpool_f16/avgpool_f16 to existing primitives
    ir = XOPS.expand_ir(ir)  # kc-asm task-53: expand reduce_f16/pad_reflect_f16/resize_nearest_f16/tile_div_bcast_f16
    bufs = {}
    order = []
    def add_buf(name, nbytes, init):
        if name in bufs:
            b = bufs[name]
            if init != "zero" and b["init"] == "zero":
                b["init"] = init
            if nbytes > b["size"]:
                b["size"] = nbytes
            return b
        b = {"name": name, "size": max(4096, nbytes), "init": init}
        bufs[name] = b
        order.append(name)
        return b
    for it in ir.get("inputs", []):
        init = it.get("init", "in")
        # Keep "hex:" in bufs so --emit-in-files sees input hex too; plan emission
        # below downgrades hex -> in (kgraph_run loads hex via --in-file).
        add_buf(it["name"], int(it.get("bytes", 4096)) + 4096, init)
    nodes = []
    edges = []
    producers = {}
    aliases = []          # plan-level `subbuf NAME PARENT OFF SIZE` views
    alias_names = set()
    copy_last = {}        # last copy2d node writing each parent buffer
    gather_last = {}      # last gather node writing each parent buffer
    def add_alias(name, parent, off_bytes, size_bytes):
        aliases.append((name, parent, int(off_bytes), int(size_bytes)))
        alias_names.add(name)
        return name
    def sub_name(base, tag):
        nm = "%s__%s" % (base, tag)
        while nm in bufs or nm in alias_names:
            nm += "_"
        return nm
    elem_cfgs = {}
    phase_cfgs = PH.collect_cfgs(ir["nodes"])
    for _nd0 in ir["nodes"]:
        if _nd0.get("op") in ELEM_OPS:
            _c0 = _elem_cfg_of(_nd0)
            elem_cfgs[KE.kernel_name(_c0)] = _c0
    elem_elf = _elem_elf_name(elem_cfgs)
    phase_elf = PH.elf_name(phase_cfgs)
    tile_funcs = TO.collect_funcs(ir["nodes"])
    tile_elf = TO.elf_name_for(tile_funcs) if tile_funcs else None
    for idx, nd in enumerate(ir["nodes"]):
        op = nd["op"]
        if op in I8OPS.OPS:
            # kc-asm task-79: semantic int8 graph; no validated device kernel yet.
            I8OPS.compile_node(nd)
        if op == "conv":
            dt = nd.get("dtype", "f16")
            H, W, C, OC = [int(nd[k]) for k in ("H", "W", "C", "OC")]
            KH, KW = int(nd.get("KH", 3)), int(nd.get("KW", 3))
            pad = int(nd.get("pad", 1))
            _conv_shape_check(dt, C, OC, KH, KW)
            if int(nd.get("stride", 1)) != 1:
                raise SystemExit("conv node: stride=%r unsupported (stock convSplitHW stride is fixed at 1; device probe p14/p15=stride still computes unit-stride)" % nd.get("stride"))
            if int(nd.get("dilation", 1)) != 1:
                raise SystemExit("conv node: dilation=%r unsupported (no dilation/xparam field; stock kernel is dilation 1)" % nd.get("dilation"))
            if int(nd.get("group", 1)) != 1:
                raise SystemExit("conv node: group=%r unsupported; expand grouped/depthwise weights block-diagonal at frontend (group=1 only)" % nd.get("group"))
            per_tensor = bool(nd.get("per_tensor", True))
            xs = nd.get("xs", 1.0); xb = nd.get("xb", 0.0); cs = nd.get("cs", 1.0)
            cb = nd.get("cb", 0.0); p17 = nd.get("p17"); p18 = nd.get("p18")
            ins = nd.get("in", [])
            if not ins:
                raise SystemExit("conv node needs in=[x] (or [x,w])")
            x_name = ins[0]
            out = nd["out"]
            if dt == "i8":
                try:
                    plan = CO.sdp_plan('i8', per_tensor, xs=xs, xb=xb, cs=cs, cb=cb,
                                       p17=p17, p18=p18, OC=OC)
                except ValueError as e:
                    raise SystemExit("conv node %r SDP layout: %s" % (out, e))
                sdp_n = plan["n"]
                p17r, p18r = plan["p17"], plan["p18"]
            else:
                plan = None
                sdp_n = 16
                p17r = p18r = None
            p = CO.conv_node_params(H, W, C, OC, KH, KW, pad, 1, dt, (not per_tensor), 0,
                                    sdp_n=sdp_n, p17=p17r, p18=p18r)
            _conv_mem_check(dt, H, W, C, OC, KH, KW, pad, out=out)
            if "w_hex" in nd:
                raw = bytes.fromhex(nd["w_hex"])
                w_packed = _conv_pack_weights(raw, dt, KH, KW, C, OC)
                w_name = out + "__w"
                add_buf(w_name, p["w_size"] + 4096, "hex:" + w_packed.hex())
            else:
                if len(ins) < 2:
                    raise SystemExit("conv node %r: need in=[x,w] or w_hex" % out)
                w_name = ins[1]
                add_buf(w_name, p["w_size"] + 4096, "zero")
            add_buf(x_name, p["in_size"] + 4096, "zero")
            add_buf(out, p["out_size"] + 4096, "out")
            sdp_name = out + "__sdp"
            if dt == "i8":
                sdp = plan["bytes"]
                add_buf(sdp_name, len(sdp) + 4096, "hex:" + sdp.hex())
            nid = "n%d_%s" % (idx, out)
            line, _ = CO.node_line(nid, nd.get("elf", CONV_ELF), CONV_KERNEL,
                                   H, W, C, OC, KH, KW, pad, 1, dt, (not per_tensor),
                                   x_name, w_name, out, sdp_name,
                                   padval=int(nd.get("padval", 0)),
                                   sdp_n=(sdp_n if dt == "i8" else None),
                                   p17=p17r, p18=p18r)
            for src in (x_name, w_name):
                if src in producers:
                    edges.append((producers[src], nid))
            producers[out] = nid
            nodes.append(dict(id=nid, raw_line=line, op="conv", in_name=x_name,
                              w_name=w_name, out=out, H=H, W=W, C=C, OC=OC,
                              KH=KH, KW=KW, pad=pad, dtype=dt, per_tensor=per_tensor,
                              xs=xs, xb=xb, cs=cs, cb=cb, p17=p17r, p18=p18r))
            continue
        if op == "copy2d":
            # 2D strided copy (kc-conv task-22): reuse demo_add_*_copy.elf tile
            # kernel.  Semantics (element units):
            #   for r in range(rows):
            #     dst[dst_off + r*dst_row + j] = src[src_off + r*src_row + j]
            #     for j in range(copy)
            # TMA P1[0]/P2[0] is the tensor row width/stride; P3[0] is the
            # box width.  The hardware clamps P3[0] to P2[0], so a segment
            # wider than src_row/dst_row silently copies fewer elements.
            # Longer copies are split into <=512-element segments.
            dt = nd.get("dtype", "u8")
            dt = "u8" if dt in ("i8", "u8") else dt
            if dt not in ("f16", "u8", "f32"):
                raise SystemExit("copy2d: dtype=%r unsupported (f16/u8/i8/f32)" % nd.get("dtype"))
            elem = 2 if dt == "f16" else (4 if dt == "f32" else 1)
            fmt = 2 if dt == "f16" else (3 if dt == "f32" else 1)
            elf = "demo_add_%s_copy.elf" % dt
            ins = nd.get("in", [])
            if len(ins) != 1 or not ins[0]:
                raise SystemExit("copy2d node %r needs in=[src]" % nd.get("out"))
            src = ins[0]
            out = nd["out"]
            src_off = int(nd.get("src_off", 0))
            dst_off = int(nd.get("dst_off", 0))
            rows = int(nd.get("rows", 1))
            copy = int(nd.get("copy", 0))
            src_row = int(nd.get("src_row", copy))
            dst_row = int(nd.get("dst_row", copy))
            if copy <= 0 or rows < 1 or src_off < 0 or dst_off < 0 or src_row < 0 or dst_row < 0:
                raise SystemExit("copy2d %r: bad geometry rows=%r copy=%r src_off=%r dst_off=%r src_row=%r dst_row=%r" % (out, rows, copy, src_off, dst_off, src_row, dst_row))
            need_src = (src_off + (rows - 1) * src_row + copy) * elem
            need_dst = (dst_off + (rows - 1) * dst_row + copy) * elem
            seg_max = min(512, copy)
            if src_row < seg_max or dst_row < seg_max:
                raise SystemExit(
                    "copy2d %r: TMA box width %d exceeds row width "
                    "(src_row=%d dst_row=%d); row broadcast is unsupported "
                    "(rows=%d copy=%d)" % (
                        out, seg_max, src_row, dst_row, rows, copy))
            add_buf(src, int(nd.get("src_bytes", need_src)), "zero")
            add_buf(out, int(nd.get("out_bytes", need_dst)), "zero")
            if need_src > bufs[src]["size"]:
                bufs[src]["size"] = need_src
            if need_dst > bufs[out]["size"]:
                bufs[out]["size"] = need_dst
            # The stock copy2d kernel's row loop is 16-bit; rows >= 32768
            # wrap and the tail is left unwritten (observed on the int8
            # shuffle input copy: first 32768 rows correct, rest zero).
            # Split rows into <=32767-row chunks, in addition to the
            # existing 512-element copy-width segments.
            seg_no = 0
            chunk_no = 0
            prev = None
            for seg_off in range(0, copy, 512):
                seg_len = min(512, copy - seg_off)
                for row_off in range(0, rows, 32767):
                    chunk_rows = min(32767, rows - row_off)
                    s_el = src_off + seg_off + row_off * src_row
                    d_el = dst_off + seg_off + row_off * dst_row
                    if s_el == 0:
                        s_name = src
                    else:
                        s_alias = ("c%d_s%d_src" % (idx, seg_no)
                                   if row_off == 0 else
                                   "c%d_s%d_r%d_src" % (idx, seg_no, row_off))
                        s_name = add_alias(
                            sub_name(out, s_alias),
                            src, s_el * elem, bufs[src]["size"] - s_el * elem)
                    if d_el == 0:
                        d_name = out
                    else:
                        d_alias = ("c%d_s%d_dst" % (idx, seg_no)
                                   if row_off == 0 else
                                   "c%d_s%d_r%d_dst" % (idx, seg_no, row_off))
                        d_name = add_alias(
                            sub_name(out, d_alias),
                            out, d_el * elem, bufs[out]["size"] - d_el * elem)
                    tma_s = "%d,%d,1:%d,%d,1,1:%d,1,1,1" % (
                        src_row, chunk_rows, src_row, chunk_rows, seg_len)
                    tma_d = "%d,%d,1:%d,%d,1,1:%d,1,1,1" % (
                        dst_row, chunk_rows, dst_row, chunk_rows, seg_len)
                    args = ["arg=tma:%s:%d:0:%s" % (s_name, fmt, tma_s),
                            "arg=tma:%s:%d:1:%s" % (s_name, fmt, tma_s),
                            "arg=tma:%s:%d:2:%s" % (d_name, fmt, tma_d),
                            "arg=u32:0", "arg=u32:0", "arg=u32:0"]
                    nid = ("n%d_copy2d" % idx) if chunk_no == 0 else (
                        "n%d_copy2d_%d" % (idx, chunk_no))
                    if chunk_no == 0:
                        if src in producers:
                            edges.append((producers[src], nid))
                        if out in copy_last:
                            edges.append((copy_last[out], nid))
                    else:
                        edges.append((prev, nid))
                    prev = nid
                    copy_last[out] = nid
                    producers[out] = nid
                    nodes.append(dict(
                        id=nid, elf=elf, kernel="DemoAddKernel", args=args,
                        op="copy2d", in_name=src, out=out, dtype=dt,
                        rows=chunk_rows, copy=seg_len,
                        src_off=s_el, dst_off=d_el,
                        src_row=src_row, dst_row=dst_row,
                        seg_off=seg_off, seg_len=seg_len, row_off=row_off,
                        extra="block=512 dispatch=%d traversal=0 shared=0x20000"
                              % chunk_rows))
                    chunk_no += 1
                seg_no += 1
            continue
        # kc-asm task-74 Phase 1: large fma_f32/scale_f32 scalar kernels are
        # replaced by the fixed TileIR pointwise ELF (len > 4096; Phase 2
        # elem_affine routing is deferred).  interpret() keeps the original
        # IR semantics; small nodes stay on asm_param.elf.
        if op in ("fma_f32", "scale_f32") and int(nd.get("len", 1)) <= 0:
            raise SystemExit("node %d %s: invalid len=%d (must be > 0)"
                             % (idx, op, int(nd.get("len", 1))))
        if op in ("fma_f32", "scale_f32") and int(nd.get("len", 1)) > VP.THRESHOLD:
            L = int(nd.get("len", 1))
            try:
                R, need = VP.route_geometry(L)
            except ValueError as exc:
                raise SystemExit("node %d %s: %s" % (idx, op, exc))
            in_name = (nd["in"][0] if "in" in nd else nd["input"])
            out = nd["out"]
            add_buf(in_name, need, "zero")
            add_buf(out, need, "out")
            scale_bits = int(np.float32(nd.get("scale", 1.0)).view(np.uint32))
            if op == "fma_f32":
                kern = VP.KERNEL_AFFINE
                arg_p7 = int(np.float32(nd.get("bias", 0.0)).view(np.uint32))
            else:
                kern = VP.KERNEL_SCALE
                arg_p7 = 0
            # TileIR v1 TMA layout (P1/P2/P3), 3 desc + 3 u32; desc1 is a
            # dummy reusing input a (the kernels only load tensor a).
            tma = "512,%d,1:512,%d,1,1:512,1,1,1" % (R, R)
            args = ["arg=tma:%s:3:0:%s" % (in_name, tma),
                    "arg=tma:%s:3:1:%s" % (in_name, tma),
                    "arg=tma:%s:3:2:%s" % (out, tma),
                    "arg=u32:%d" % scale_bits, "arg=u32:%d" % arg_p7,
                    "arg=u32:0"]
            nid = "n%d_%s" % (idx, op)
            if in_name in producers:
                edges.append((producers[in_name], nid))
            producers[out] = nid
            nodes.append(dict(id=nid, elf=VP.ELF_NAME, kernel=kern, args=args,
                              op=op, in_name=in_name, out=out, length=L, R=R,
                              dtype="f32",
                              extra="block=512 dispatch=%d traversal=0 shared=0x20000" % R))
            continue
        if op in TILE_OPS:
            elf, kern, dt, alu, fmt = TILE_OPS[op]
            ins = nd.get("in", [nd.get("a"), nd.get("b")])
            if len(ins) == 1:
                ins = [ins[0], ins[0]]
            if len(ins) != 2 or not ins[0] or not ins[1]:
                raise SystemExit("node %d %s needs in=[a,b]" % (idx, op))
            a_name, b_name = ins
            out = nd["out"]
            L = int(nd.get("len", 512))
            R = max(1, (L + 511) // 512)
            elem = 4 if dt == "f32" else (2 if dt == "f16" else 1)
            need = R * 512 * elem
            add_buf(a_name, need, "zero")
            add_buf(b_name, need, "zero")
            add_buf(out, need, "out")
            # TMA: p1/p2 = tensor shape {W=512, R rows, 1}; p3 = per-dispatch box
            # {W=512, 1 row, 1, 1}; dispatchDim[0]=R (kc-tiler multiblock recipe).
            tma_extra = "512,1,1:512,%d,1,1:512,1,1,1" % R
            args = ["arg=tma:%s:%d:0:%s" % (a_name, fmt, tma_extra),
                    "arg=tma:%s:%d:1:%s" % (b_name, fmt, tma_extra),
                    "arg=tma:%s:%d:2:%s" % (out, fmt, tma_extra),
                    "arg=u32:0", "arg=u32:0", "arg=u32:0"]
            nid = "n%d_%s" % (idx, op)
            for src in dict.fromkeys((a_name, b_name)):
                if src in producers:
                    edges.append((producers[src], nid))
            producers[out] = nid
            nodes.append(dict(id=nid, elf=elf, kernel=kern, args=args, op=op,
                              in_name=a_name, b_name=b_name, out=out,
                              length=R * 512, dtype=dt, alu=alu,
                              extra="block=512 dispatch=%d traversal=0 shared=0x20000" % R))
            continue
        if op in DN.DENSE_CVT_OPS:
            # 稠密 tile 转换 (notes/xmnpu-dense-cvt.md): DemoAdd tile 模板,
            # 3 TMA (A=in, B=dummy 同宽, C=out) + 3 u32; R=ceil(len/512) 行.
            ds = DN.dense_parse(op, nd)
            spec = ds["spec"]
            in_name, out, R = ds["in_name"], ds["out"], ds["R"]
            b_name = out + "__b"
            add_buf(in_name, ds["in_n"], "zero")
            add_buf(b_name, ds["in_n"], "zero")
            add_buf(out, ds["out_n"], "out")
            args = DN.dense_args(in_name, b_name, out, spec, R)
            nid = "n%d_%s" % (idx, op)
            if in_name in producers:
                edges.append((producers[in_name], nid))
            producers[out] = nid
            nodes.append(dict(id=nid, elf=nd.get("elf", DN.DENSE_ELF),
                              kernel=spec["kernel"], args=args, op=op,
                              in_name=in_name, b_name=b_name, out=out,
                              length=ds["N"], dtype=spec["out_kind"], R=R,
                              extra=DN.dense_extra(R)))
            continue
        if op in FP8_OPS:
            sp = FP8_OPS[op]
            L = int(nd.get("len", 512))
            R = max(1, (L + 511) // 512)
            N = R * 512
            in_name = nd["in"][0]
            out = nd["out"]
            b_name = out + "__b"
            add_buf(in_name, N * sp["in_elem"], "zero")
            add_buf(b_name, N * sp["in_elem"], "zero")
            add_buf(out, N * sp["out_elem"], "out")
            te = "512,1,1:512,%d,1,1:512,1,1,1" % R
            args = ["arg=tma:%s:%d:0:%s" % (in_name, sp["in_fmt"], te),
                    "arg=tma:%s:%d:1:%s" % (b_name, sp["in_fmt"], te),
                    "arg=tma:%s:%d:2:%s" % (out, sp["out_fmt"], te),
                    "arg=u32:0", "arg=u32:0", "arg=u32:0"]
            nid = "n%d_%s" % (idx, op)
            if in_name in producers:
                edges.append((producers[in_name], nid))
            producers[out] = nid
            nodes.append(dict(id=nid, elf=nd.get("elf", "fp8_quant.elf"),
                              kernel=sp["kernel"], args=args, op=op,
                              in_name=in_name, b_name=b_name, out=out,
                              length=N, L=L, dtype=sp["out_dtype"], R=R,
                              extra="block=512 dispatch=%d traversal=0 shared=0x20000" % R))
            continue
        if op in PH.PHASE_OPS:
            # 2x2 phase 抽取/交错写回 (kc-phase-io, notes/xmnpu-phase-kernels.md):
            # 6 inline 参数 = 3 TMA (A=in gid0, B=dummy gid1, C=out gid2) + 3 u32=0;
            # dispatch=H/2 (每 block 一个行对), 形状由编译期 (dir,W,C) 特化。
            ps = PH.phase_parse(op, nd)
            in_name, out = ps["in_name"], ps["out"]
            b_name = out + "__b"
            nb = ps["nbytes"]
            add_buf(in_name, nb, "zero")
            add_buf(b_name, nb, "zero")
            add_buf(out, nb, "out")
            args = PH.phase_args(ps, in_name, b_name, out)
            nid = "n%d_%s" % (idx, op)
            if in_name in producers:
                edges.append((producers[in_name], nid))
            producers[out] = nid
            nodes.append(dict(id=nid, elf=nd.get("elf", phase_elf), kernel=ps["kernel"],
                              args=args, op=op, in_name=in_name, b_name=b_name, out=out,
                              H=ps["H"], W=ps["W"], C=ps["C"], H2=ps["H2"], dtype="f16",
                              dir=ps["dir"], length=nb // 2,
                              extra=PH.phase_extra(ps["H2"])))
            continue
        if op in EXACT_OPS:
            # 精确相位卷积 (kc-fsr402-exactconv): 512-lane tile, 3 TMA + 3 u32.
            spec = _exact_spec(nd)
            n_pix = int(_need(nd, "n_pix"))
            g = EO.geometry(spec, n_pix)
            ins = nd.get("in", [])
            if len(ins) < 2:
                raise SystemExit("exactconv node %r needs in=[A,B] (packed A/B buffers)" % nd.get("out"))
            a_name, b_name, out = ins[0], ins[1], nd["out"]
            add_buf(a_name, g["A"]["buf_bytes"], "zero")
            add_buf(b_name, g["B"]["buf_bytes"], "zero")
            add_buf(out, g["C"]["buf_bytes"], "out")
            tma = EO.tma_arg_strings(spec, n_pix)
            # tma_arg_strings 固定返回 A/B/C 名字; 图中必须绑定到实际 buffer 名
            tma = [t.replace("tma:A:", "tma:%s:" % a_name, 1).replace(
                       "tma:B:", "tma:%s:" % b_name, 1).replace(
                       "tma:C:", "tma:%s:" % out, 1) for t in tma]
            args = ["arg=" + tma[0], "arg=" + tma[1], "arg=" + tma[2],
                    "arg=u32:0", "arg=u32:0", "arg=u32:0"]
            nid = "n%d_%s" % (idx, op)
            for src in dict.fromkeys((a_name, b_name)):
                if src in producers:
                    edges.append((producers[src], nid))
            producers[out] = nid
            nodes.append(dict(id=nid, elf=nd.get("elf", KX.ELF_NAME),
                              kernel=EO.kernel_name(spec), args=args, op=op,
                              in_name=a_name, b_name=b_name, out=out, spec=spec,
                              n_pix=n_pix, length=n_pix * spec.OC, dtype=spec.out_kind,
                              extra="block=512 dispatch=%d traversal=0 shared=0x20000" % g["n_blocks"]))
            continue
        if op in ELEM_OPS:
            # 稠密 f32 逐元素 affine/mul (kc-elem, notes/xmnpu-elem-kernels.md):
            # 3 TMA (A/B/C) + 3 u32, 512-lane; b omitted -> zero buffer (kb*0).
            a_name, b_name, out = _elem_names(nd)
            L, R, N = _elem_layout(nd)
            if b_name is None:
                b_name = out + "__b"
            cfg = _elem_cfg_of(nd)
            kname = KE.kernel_name(cfg)
            need = N * 4
            add_buf(a_name, need, "zero")
            add_buf(b_name, need, "zero")
            add_buf(out, need, "out")
            te = "512,1,1:512,%d,1,1:512,1,1,1" % R
            args = ["arg=tma:%s:3:0:%s" % (a_name, te),
                    "arg=tma:%s:3:1:%s" % (b_name, te),
                    "arg=tma:%s:3:2:%s" % (out, te),
                    "arg=u32:0", "arg=u32:0", "arg=u32:0"]
            nid = "n%d_%s" % (idx, op)
            for src in dict.fromkeys((a_name, b_name)):
                if src in producers:
                    edges.append((producers[src], nid))
            producers[out] = nid
            nodes.append(dict(id=nid, elf=nd.get("elf", elem_elf), kernel=kname,
                              args=args, op=op, a_name=a_name, b_name=b_name,
                              out=out, length=N, dtype="f32", R=R, cfg=cfg,
                              extra="block=512 dispatch=%d traversal=0 shared=0x20000" % R))
            continue
        if op in BCAST_OPS:
            # f16 标量广播/截断 (kc-asm task-44): 固定 bcast_f16.elf, 3 TMA + 3 u32.
            info = _bcast_info(nd)
            a_name, out = info["a"], info["out"]
            L, R, N = info["L"], info["R"], info["N"]
            need = N * 2
            add_buf(a_name, need, "zero")
            add_buf(out, need, "out")
            te = "512,1,1:512,%d,1,1:512,1,1,1" % R
            args = ["arg=tma:%s:2:0:%s" % (a_name, te),
                    "arg=tma:%s:2:1:%s" % (a_name, te),
                    "arg=tma:%s:2:2:%s" % (out, te),
                    "arg=u32:%d" % info["lo_bits"],
                    "arg=u32:%d" % info["hi_bits"],
                    "arg=u32:0"]
            nid = "n%d_%s" % (idx, op)
            if a_name in producers:
                edges.append((producers[a_name], nid))
            producers[out] = nid
            nodes.append(dict(id=nid, elf=BC.ELF_NAME, kernel=info["kernel"],
                              args=args, op=op, a_name=a_name, out=out,
                              length=N, dtype="f16", R=R, info=info,
                              extra="block=512 dispatch=%d traversal=0 shared=0x20000" % R))
            continue
        if op in TO.TILE_OPS:
            # Tile IR v1 逐点/归约生成内核 (kc-elem task-48/59): f32/f16/u8/i8 任意组合、
            # 运行时参数槽 p6/p7、2D stride（width<=512, stride<=65535；v1 pointwise 宽行
            # width>512 由 TO.node_nodes 列向切 512 tile + subbuf 别名、TMA 尾块 box 截断）；
            # 显式 row_fallback=True 节点由 TO.node_rows 逐行展开（行 subbuf 别名+串行边）；
            # 单图确定性 ELF tile_<md5[:12]>.elf（--emit-elf 写出）。TMA: 3 desc + 3 u32。
            tns = TO.node_rows(nd, "n%d_%s" % (idx, op), nd.get("elf", tile_elf))
            t0 = tns[0]
            # 父缓冲只登记一次（全部 tile 共用 a/b/p/out 父缓冲）
            add_buf(t0["out"], t0["cfg"]["buf_bytes_c"], "out")
            if t0["a_name"]:
                add_buf(t0["a_name"], t0["cfg"]["buf_bytes_a"], "zero")
            if t0["b_name"]:
                add_buf(t0["b_name"], t0["cfg"]["buf_bytes_b"], "zero")
            if t0.get("p_name"):
                add_buf(t0["p_name"], t0["cfg"]["buf_bytes_p"], "zero")
            prev_tid = None
            for tn in tns:
                # 列向/行向子视图经 plan `subbuf` 别名映射到父缓冲（row_fallback 别名
                # 带显式第 4 元 size=单行字节数；旧三元组仍按父缓冲剩余字节数）
                for al in tn["aliases"]:
                    an, par, off = al[0], al[1], al[2]
                    asz = al[3] if len(al) > 3 else bufs[par]["size"] - off
                    add_alias(an, par, off, asz)
                nid = tn["id"]
                for src in dict.fromkeys(tn["in_names"]):
                    if src in producers:
                        edges.append((producers[src], nid))
                if prev_tid is not None:
                    edges.append((prev_tid, nid))  # 列 tile 串行链（末 tile 代表整节点输出）
                producers[tn["out"]] = nid
                nodes.append(dict(id=nid, elf=tn["elf"], kernel=tn["kernel"],
                                  args=tn["args"], op=op, extra=tn["extra"],
                                  a_name=tn["a_name"], b_name=tn["b_name"],
                                  out=tn["out"], cfg=tn["cfg"], R=tn["R"], W=tn["W"],
                                  length=tn["length"], params=tn["params"]))
                prev_tid = nid
            continue
        if op in STOCK_QUANT_OPS:
            # stock dense quant (kc-conv): 9 params = [out TMA, in TMA, 0, rpb,
            # W, 0, R, scaleVA, zpVA]; xnnl geometry rpb=min(R,8), block=32.
            q = _stock_quant_spec(nd)
            in_dt, out_dt, scale_dt = q["in_dt"], q["out_dt"], q["scale_dt"]
            W, R, n = q["W"], q["R"], q["n"]
            in_name = (nd["in"][0] if "in" in nd else nd["input"])
            out = nd["out"]
            add_buf(in_name, n * _Q_SZ[in_dt], "zero")
            add_buf(out, n * _Q_SZ[out_dt], "out")
            scale = float(nd.get("scale", 1.0)); zp = int(nd.get("zp", 0))
            sb, zb = SQ.make_scale_zp(scale, zp, scale_dt, out_dt)
            sc_name, zp_name = out + "__scale", out + "__zp"
            add_buf(sc_name, len(sb), "hex:" + sb.hex())
            add_buf(zp_name, len(zb), "hex:" + zb.hex())
            rpb, block, disp = SQ.geometry(W, R, block=nd.get("block"),
                                           rows_per_block=nd.get("rows_per_block"))
            shared = int(nd.get("shared", 0x20000)); traversal = int(nd.get("traversal", 2))
            args = [
                "arg=tma:%s:%d:2:%d,%d,1:%d,%d,1,1:%d,1,1,1" % (
                    out, _Q_FMT[out_dt], W, R, W, R, W),
                "arg=tma:%s:%d:1:%d,%d,1:%d,%d,1,1:%d,1,1,1" % (
                    in_name, _Q_FMT[in_dt], W, R, W, R, W),
                "arg=u32:0", "arg=u32:%d" % rpb, "arg=u32:%d" % W, "arg=u32:0",
                "arg=u32:%d" % R, "arg=va:%s" % sc_name, "arg=va:%s" % zp_name]
            nid = "n%d_%s" % (idx, op)
            if in_name in producers:
                edges.append((producers[in_name], nid))
            producers[out] = nid
            nodes.append(dict(
                id=nid, elf=nd.get("elf", "quant.elf"), kernel=q["kernel"],
                args=args, op=op, in_name=in_name, out=out,
                scale_name=sc_name, zp_name=zp_name, W=W, R=R, length=n,
                in_dtype=in_dt, out_dtype=out_dt, scale_dtype=scale_dt,
                scale=scale, zp=zp,
                extra=("block=%d,1,1 dispatch=%d,1,1 grid=%d,1,1 shared=0x%x "
                       "interleave=1 traversal=%d subgrid=0 gridid=0" % (
                           block, disp, disp, shared, traversal))))
            continue
        if op == "gather":
            # stock gather*TmaSt raw node (tools 2026-12-17, notes/xmnpu-gather-raw.md):
            #   11 params = [TMA out desc, data VA (u64), idx VA (u64), outer, inner, K,
            #                D, inner, K, 1, 1]
            #   dispatch/grid = {1,1,outer}, block = {32,K,1}, shared=0x20000
            # Optional src_off/dst_off (element units) let multiple gather nodes
            # write disjoint row bands into one buffer (task-22 320x240: stock
            # gather wraps/miswrites when outer > 65535, so p0_x16 is split into
            # row bands <= 60000 rows each).
            dt = nd.get("dtype", "i8")
            if dt not in GATHER_SPEC:
                raise SystemExit("gather: dtype=%r unsupported (i8/u8/f16/f32)" % dt)
            outer, D, inner, K = _gather_shape(nd)
            bpp = _GATHER_BPP[dt]
            src_off = int(nd.get("src_off", 0))
            dst_off = int(nd.get("dst_off", 0))
            if src_off < 0 or dst_off < 0:
                raise SystemExit("gather %r: negative src_off/dst_off" % nd.get("out"))
            ins = nd.get("in", [])
            if not ins:
                raise SystemExit("gather node needs in=[data] or in=[data, idx]")
            data_name = ins[0]
            out = nd["out"]
            add_buf(data_name, (src_off + outer * D * inner) * bpp + 4096, "zero")
            add_buf(out, (dst_off + outer * K * inner) * bpp + 4096, "out")
            idx_name = out + "__idx"
            if "idx_hex" in nd:
                raw_idx = bytes.fromhex(nd["idx_hex"])
                if len(raw_idx) != 4 * K:
                    raise SystemExit("gather %r: idx_hex must be %d bytes (K int32), got %d" % (out, 4 * K, len(raw_idx)))
                add_buf(idx_name, 4 * K + 4096, "hex:" + raw_idx.hex())
            else:
                if len(ins) < 2:
                    raise SystemExit("gather node %r: need idx_hex or in=[data, idx]" % out)
                idx_name = ins[1]
                add_buf(idx_name, 4 * K + 4096, "zero")
            kern, fmt = GATHER_SPEC[dt]
            elf = nd.get("elf", "elf30_gatherFloat.elf")
            data_arg = data_name
            if src_off:
                data_arg = add_alias(sub_name(data_name, "g%d_src" % idx),
                                     data_name, src_off * bpp,
                                     bufs[data_name]["size"] - src_off * bpp)
            out_arg = out
            if dst_off:
                out_arg = add_alias(sub_name(out, "g%d_dst" % idx),
                                    out, dst_off * bpp,
                                    bufs[out]["size"] - dst_off * bpp)
            desc = "arg=tma:%s:%d:0:%d,%d,1:%d,%d,%d,1:%d,%d,1,1" % (
                out_arg, fmt, inner, K, inner, K, outer, inner, K)
            args = [desc, "arg=va:%s" % data_arg, "arg=va:%s" % idx_name,
                    "arg=u32:%d" % outer, "arg=u32:%d" % inner, "arg=u32:%d" % K,
                    "arg=u32:%d" % D, "arg=u32:%d" % inner, "arg=u32:%d" % K,
                    "arg=u32:1", "arg=u32:1"]
            nid = "n%d_%s" % (idx, out)
            for src in dict.fromkeys((data_name, idx_name)):
                if src in producers:
                    edges.append((producers[src], nid))
            if out in gather_last:
                edges.append((gather_last[out], nid))
            gather_last[out] = nid
            producers[out] = nid
            nodes.append(dict(id=nid, elf=elf, kernel=kern, args=args, op=op,
                              in_name=data_name, idx_name=idx_name, out=out,
                              outer=outer, D=D, inner=inner, K=K, dtype=dt,
                              src_off=src_off, dst_off=dst_off,
                              extra=("block=32,%d,1 dispatch=1,1,%d grid=1,1,%d "
                                     "shared=0x20000 interleave=1 traversal=0" % (K, outer, outer))))
            continue
        if op == "quant_dd_u8":
            ins = nd.get("in", [])
            if len(ins) != 2:
                raise SystemExit("quant_dd_u8 needs [x,zp], got %r" % ins)
            x_name = ins[0]
            zp_name = ins[1]
            out = nd["out"]
            length = int(nd.get("len", 1))
            N = ((length + 511) // 512) * 512
            n_blocks = N // 512
            add_buf(x_name, N * 4 + 4096, "zero")
            add_buf(zp_name, N * 4 + 4096, "zero")
            add_buf(out, N + 4096, "out")
            scale = float(nd.get("scale", 1.0))
            try:
                import xmnpu_int8_quant_dd as _QDD
            except Exception:
                _QDD = None
            if _QDD is None:
                raise SystemExit("quant_dd_u8: xmnpu_int8_quant_dd unavailable")
            ih, il = _QDD.inv2(scale)
            try:
                import xmnpu_int8_kernels as _IK
            except Exception:
                _IK = None
            if _IK is None:
                raise SystemExit("quant_dd_u8: xmnpu_int8_kernels unavailable")
            ih_bits = _IK.f32_bits(ih)
            il_bits = _IK.f32_bits(il)
            args = [
                "arg=tma:%s:3:0:512,1,1:512,%d,1,1:512,1,1,1" % (x_name, n_blocks),
                "arg=tma:%s:3:1:512,1,1:512,%d,1,1:512,1,1,1" % (zp_name, n_blocks),
                "arg=tma:%s:1:2:512,1,1:512,%d,1,1:512,1,1,1" % (out, n_blocks),
                "arg=u32:%d" % ih_bits,
                "arg=u32:%d" % il_bits,
                "arg=u32:0",
            ]
            nid = "n%d_%s" % (idx, op)
            for src in (x_name, zp_name):
                if src in producers:
                    edges.append((producers[src], nid))
            producers[out] = nid
            nodes.append(dict(id=nid, elf="int8_quant_dd.elf",
                              kernel="Int8QuantDdU8Kernel", args=args, op=op,
                              in_name=x_name, zp_name=zp_name, out=out,
                              length=N, scale=scale, zp=nd.get("zp"),
                              ih_bits=ih_bits, il_bits=il_bits,
                              extra="block=512 dispatch=%d traversal=0 shared=0x20000" % n_blocks))
            continue
        if op == "gemm_f32_m8k8_ab2b":
            _gemm_m8n_validate(nd)
            import xmnpu_p2_tma_probe_m8n as _P8
            _ins = nd.get("in", ([nd.get("input")] if nd.get("input") else []))
            _in_name = _ins[0] if _ins else "ab"
            _out_name = nd.get("out", "c")
            # fixed buffers matching the frozen M8N recipe
            add_buf(_in_name, _P8.AB2B_INPUT_BYTES, "zero")
            add_buf(_out_name, _P8.AB2B_C_BYTES, "zero")
            _elf_name = _P8.elf_name_for_sha(_P8.AB2B_ELF_SHA256)
            _plan = _P8.gen_probe_ab2b_plan(_elf_name)
            # aliases (subbuf views) for the frozen recipe (parents fixed ab/c)
            _alias_list = []
            for _line in _P8.AB2B_PLAN_BUFFER_LINES:
                _parts = _line.split()
                if _parts and _parts[0] == "subbuf":
                    _alias_list.append((_parts[1], _parts[2],
                                       int(_parts[3]), int(_parts[4])))
            for _al in _alias_list:
                add_alias(_al[0], _al[1], _al[2], _al[3])
            # 8 nodes matching frozen recipe
            _nodes = []
            for _d in range(_P8.AB2B_NODE_COUNT):
                _args = " ".join("arg=" + a for a in _P8.AB2B_PLAN_ARGS_BY_ROW[_d])
                _nodes.append(dict(id="n%d" % _d, elf=_elf_name,
                                   kernel=_P8.AB2B_KERNEL, args=_P8.AB2B_PLAN_ARGS_BY_ROW[_d],
                                   op=op, extra=_P8.AB2B_LAUNCH))
            # store a raw combined plan override on first node? We'll override final plan below.
            # Record in a module-level-ish stash via nd? Use comp plan replacement after loop.
            # Instead, set a flag and stash plan/aliases in local closure variables captured
            # by monkeypatching? compile_graph assembles plan after loop; need inject.
            # We'll append a sentinel node with raw_line containing full plan? Simpler:
            # Override by storing in a global dict keyed by id(self)? Use list on ir.
            ir.setdefault("_m8n_plan", _plan)
            ir.setdefault("_m8n_nodes", _nodes)
            # prevent generic plan node emission for this op by 'continue' with no node append
            # But edges/aliases already added. We still need avoid appending generic node.
            # Record outputs producer
            if _in_name in producers:
                pass
            producers[_out_name] = "n0"
            # append node dicts for metadata (optional)
            for _ndd in _nodes:
                nodes.append(dict(id=_ndd["id"], elf=_ndd["elf"], kernel=_ndd["kernel"],
                                  args=list(_ndd["args"]), op=op, in_name=_in_name,
                                  out=_out_name, extra=_P8.AB2B_LAUNCH))
            continue

        if op not in OPS:
            raise SystemExit("unsupported op %r" % op)
        spec = OPS[op]
        ins = nd["in"] if "in" in nd else [nd["input"]]
        out = nd["out"]
        length = int(nd.get("len", 1))
        elem = 4 if (op.startswith("cvt_") or op.endswith("_f32") or op.endswith("_s32") or op in ("quant_u8", "quant_i8")) else (2 if op.endswith("_f16") else 1)
        nbytes = length * elem
        in_name = ins[0]
        add_buf(in_name, nbytes + 4096, "zero")
        add_buf(out, nbytes + 4096, "out")
        if op in ("quant_u8", "quant_i8"):
            bufs[out]["init"] = "zero"   # sparse 1B stores: keep untouched bytes 0
        args = ["arg=ptr:%s" % out, "arg=ptr:%s" % in_name, "arg=u64:%d" % length]
        if spec.get("kind") == "fma":
            sb = int(np.float32(nd.get("scale", 1.0)).view(np.uint32))
            bb = int(np.float32(nd.get("bias", 0.0)).view(np.uint32))
            args += ["arg=u32:%d" % sb, "arg=u32:%d" % bb]
        elif spec.get("kind") == "scale":
            sb = int(np.float32(nd.get("scale", 1.0)).view(np.uint32))
            args += ["arg=u64:%d" % sb]
        if op == "fill":
            val = int(nd.get("value", 0)) & 0xFF
            # fillKernelAB writes 0xAB; fillKernelA5 writes 0xA5; arbitrary
            # constant is not in the stock builder yet.
            if val == 0xAB:
                kern = "fillKernelAB"
            elif val == 0xA5:
                kern = "fillKernelA5"
            else:
                raise SystemExit("fill value 0x%02x has no kernel (only 0xAB/0xA5)" % val)
        else:
            kern = spec["kernel"]
        nid = "n%d_%s" % (idx, op)
        if in_name in producers:
            edges.append((producers[in_name], nid))
        producers[out] = nid
        nodes.append(dict(id=nid, elf=spec["elf"], kernel=kern,
                          args=args, op=op, in_name=in_name, out=out, length=length, value=nd.get("value")))
        if len(ir.get("inputs", [])):
            pass
    if ir.get("_m8n_plan"):
        plan = ir["_m8n_plan"]
        # ensure trailing newline
        if not plan.endswith("\n"):
            plan = plan + "\n"
    else:
        plan_lines = ["# xmnpu graph plan (xmnpu_graph_compiler.py)"]
        for name in order:
            b = bufs[name]
            init = "in" if b["init"].startswith("hex:") else b["init"]
            plan_lines.append("buf %s %d %s" % (name, b["size"], init))
        for (an, parent, off, size) in aliases:
            plan_lines.append("subbuf %s %s %d %d" % (an, parent, off, size))
        for n in nodes:
            if n.get("raw_line"):
                plan_lines.append(n["raw_line"])
                continue
            extra = (" " + n["extra"]) if n.get("extra") else ""
            plan_lines.append("node %s %s %s %s%s" % (n["id"], n["elf"], n["kernel"], " ".join(n["args"]), extra))
        for a, b in edges:
            plan_lines.append("edge %s %s" % (a, b))
        plan = "\n".join(plan_lines) + "\n"
    return {"bufs": bufs, "nodes": nodes, "edges": edges, "plan": plan,
            "outputs": ir.get("outputs", []), "elem_configs": elem_cfgs,
            "elem_elf": elem_elf, "phase_configs": phase_cfgs,
            "phase_elf": phase_elf, "tile_funcs": tile_funcs,
            "tile_elf": tile_elf, "aliases": aliases}

def interpret(ir, compiled):
    """numpy reference for the same IR."""
    ir = LO.expand_ir(ir)  # kc-elem task-41: expand layout_* nodes before reference eval
    ir = PL.expand_ir(ir)  # kc-asm task-39: expand pool nodes before reference eval
    ir = XOPS.expand_ir(ir)  # kc-asm task-53: expand missing-op nodes before reference eval
    if any(nd.get("op") in I8OPS.OPS for nd in ir.get("nodes", [])):
        # kc-asm task-79: semantic int8 graph local-only numpy reference.
        return I8OPS.interpret_gc(ir, compiled)
    env = {}
    for it in ir.get("inputs", []):
        n = compiled["bufs"][it["name"]]["size"]
        init = it.get("init", "in")
        if init == "in":
            env[it["name"]] = pattern(n)
        elif init.startswith("hex:"):
            raw = bytes.fromhex(init[4:])
            arr = np.zeros(n, dtype=np.uint8); arr[:len(raw)] = np.frombuffer(raw, dtype=np.uint8)
            env[it["name"]] = arr
        else:
            env[it["name"]] = np.zeros(n, dtype=np.uint8)
    def _getbuf(name):
        if name in env:
            return env[name]
        b = compiled["bufs"][name]
        n = b["size"]
        init = b["init"]
        if init.startswith("hex:"):
            raw = bytes.fromhex(init[4:])
            arr = np.zeros(n, dtype=np.uint8)
            arr[:len(raw)] = np.frombuffer(raw, dtype=np.uint8)
        elif init == "in":
            arr = pattern(n)
        elif init == "out":
            arr = np.full(n, 0x55, dtype=np.uint8)
        else:
            arr = np.zeros(n, dtype=np.uint8)
        env[name] = arr
        return arr

    for nd in ir["nodes"]:
        op = nd["op"]
        if op == "gemm_f32_m8k8_ab2b":
            _gemm_m8n_validate(nd)
            import xmnpu_p2_tma_probe_m8n as _P8
            ins = nd.get("in", ([nd.get("input")] if nd.get("input") else []))
            in_name = ins[0] if ins else "ab"
            out_name = nd.get("out", "c")
            raw_in = _getbuf(in_name)
            raw_bytes = bytes(raw_in.tolist()) if hasattr(raw_in, "tolist") else bytes(raw_in)
            raw_bytes = raw_bytes[:_P8.AB2B_INPUT_BYTES]
            out_arr = _P8.simulate_probe_ab2b(raw_bytes)
            out_bytes = np.ascontiguousarray(out_arr, dtype=np.float32).tobytes()
            if out_arr.dtype != np.float32:
                out_bytes = np.ascontiguousarray(out_arr.astype(np.float32)).tobytes()
            outbuf = _getbuf(out_name)
            outbuf[:len(out_bytes)] = np.frombuffer(out_bytes, dtype=np.uint8)
            env[out_name] = outbuf
            continue
        if op == "conv":
            dt = nd.get("dtype", "f16")
            Bpp = 2 if dt == "f16" else 1
            H, W, C, OC = [int(nd[k]) for k in ("H", "W", "C", "OC")]
            KH, KW = int(nd.get("KH", 3)), int(nd.get("KW", 3))
            _conv_shape_check(dt, C, OC, KH, KW)
            pad = int(nd.get("pad", 1))
            _conv_mem_check(dt, H, W, C, OC, KH, KW, pad, out=nd.get("out"))
            per_tensor = bool(nd.get("per_tensor", True))
            xs = nd.get("xs", 1.0); xbias = nd.get("xb", 0.0); cs = nd.get("cs", 1.0)
            cb = nd.get("cb", 0.0); p17 = nd.get("p17"); p18 = nd.get("p18")
            x_name = nd["in"][0]
            w_name = (nd["out"] + "__w") if "w_hex" in nd else nd["in"][1]
            xbuf = _getbuf(x_name)
            xraw = xbuf[:H * W * C * Bpp].tobytes()
            if dt == "f16":
                x = np.frombuffer(xraw, dtype=np.float16).reshape(H, W, C)
            else:
                x = np.frombuffer(xraw, dtype=np.int8).reshape(H, W, C)
            wbuf = _getbuf(w_name)
            w = _conv_unpack_weights(wbuf.tobytes(), dt, KH, KW, C, OC)
            raw = _conv_ref(x, w, pad, dt, per_tensor, xs, xbias, cs, cb, p17, p18)
            size = compiled["bufs"][nd["out"]]["size"]
            out = np.full(size, 0x55, dtype=np.uint8)
            out[:len(raw)] = np.frombuffer(raw, dtype=np.uint8)
            env[nd["out"]] = out
            continue
        if op == "copy2d":
            # byte-wise strided copy reference (kc-conv task-22)
            dt = nd.get("dtype", "u8")
            dt = "u8" if dt in ("i8", "u8") else dt
            elem = 2 if dt == "f16" else (4 if dt == "f32" else 1)
            src = _getbuf(nd["in"][0])
            out = _getbuf(nd["out"])
            src_off = int(nd.get("src_off", 0)); dst_off = int(nd.get("dst_off", 0))
            rows = int(nd.get("rows", 1)); copy = int(nd.get("copy", 0))
            src_row = int(nd.get("src_row", copy)); dst_row = int(nd.get("dst_row", copy))
            for r in range(rows):
                so = (src_off + r * src_row) * elem
                do = (dst_off + r * dst_row) * elem
                n = copy * elem
                if so + n > len(src) or do + n > len(out):
                    raise SystemExit("copy2d %r: row %d out of bounds (so=%d do=%d n=%d src=%d dst=%d)"
                                     % (nd["out"], r, so, do, n, len(src), len(out)))
                out[do:do + n] = src[so:so + n]
            env[nd["out"]] = out
            continue
        if op in TILE_OPS:
            _, _, dt, alu, _ = TILE_OPS[op]
            ins = nd.get("in", [nd.get("a"), nd.get("b")])
            if len(ins) == 1:
                ins = [ins[0], ins[0]]
            L = int(nd.get("len", 512))
            R = max(1, (L + 511) // 512)
            n_el = R * 512
            elem = 4 if dt == "f32" else (2 if dt == "f16" else 1)
            nb = n_el * elem
            A = env[ins[0]][:nb]; B = env[ins[1]][:nb]
            if dt == "f32":
                a = np.frombuffer(A[:nb].tobytes(), dtype=np.float32)
                b = np.frombuffer(B[:nb].tobytes(), dtype=np.float32)
                r = {"add": a + b, "sub": a - b, "mul": a * b, "min": np.minimum(a, b),
                     "max": np.maximum(a, b), "copy": a}[alu].astype(np.float32)
                raw = r.tobytes()
            elif dt == "f16":
                a = np.frombuffer(A[:nb].tobytes(), dtype=np.float16)
                b = np.frombuffer(B[:nb].tobytes(), dtype=np.float16)
                if alu == "add": r = a + b
                elif alu == "sub": r = a - b
                elif alu == "mul": r = a * b
                elif alu == "min": r = np.minimum(a, b)
                elif alu == "max": r = np.maximum(a, b)
                else: r = a
                raw = r.astype(np.float16).tobytes()
            else:
                a = A[:n_el]; b = B[:n_el]
                if alu == "add": r = (a.astype(np.uint16) + b.astype(np.uint16)) & 0xFF
                elif alu == "sub": r = (a.astype(np.int16) - b.astype(np.int16)) & 0xFF
                elif alu == "mul": r = (a.astype(np.uint16) * b.astype(np.uint16)) & 0xFF
                elif alu == "min": r = np.minimum(a, b)
                elif alu == "max": r = np.maximum(a, b)
                else: r = a
                raw = r.astype(np.uint8).tobytes()
            out = np.full(compiled["bufs"][nd["out"]]["size"], 0x55, dtype=np.uint8)
            out[:len(raw)] = np.frombuffer(raw, dtype=np.uint8)
            env[nd["out"]] = out
            continue
        if op in DN.DENSE_CVT_OPS:
            # 稠密 tile 转换参考 (notes/xmnpu-dense-cvt.md)
            ds = DN.dense_parse(op, nd)
            spec = ds["spec"]
            src = env[ds["in_name"]]
            raw = src[:ds["in_n"]].tobytes()
            raw_out = DN.dense_ref(op, raw, ds["N"])
            size = compiled["bufs"][ds["out"]]["size"]
            out = np.full(size, 0x55, dtype=np.uint8)
            out[:len(raw_out)] = np.frombuffer(raw_out, dtype=np.uint8)
            env[ds["out"]] = out
            continue
        if op in PH.PHASE_OPS:
            # 2x2 phase 抽取/交错写回参考 (notes/xmnpu-phase-kernels.md)
            ps = PH.phase_parse(op, nd)
            src = _getbuf(ps["in_name"])
            raw = src[:ps["nbytes"]].tobytes()
            raw_out = PH.phase_ref(op, raw, ps["H"], ps["W"], ps["C"])
            size = compiled["bufs"][ps["out"]]["size"]
            outarr = np.full(size, 0x55, dtype=np.uint8)
            outarr[:len(raw_out)] = np.frombuffer(raw_out, dtype=np.uint8)
            env[ps["out"]] = outarr
            continue
        if op in EXACT_OPS:
            # 精确相位卷积参考 (notes/xmnpu-exact-conv.md): 真 exact 语义
            spec = _exact_spec(nd)
            n_pix = int(_need(nd, "n_pix"))
            g = EO.geometry(spec, n_pix)
            a_name, b_name, out = nd["in"][0], nd["in"][1], nd["out"]
            ab = _getbuf(a_name).tobytes()[:g["A"]["buf_bytes"]]
            bb = _getbuf(b_name).tobytes()[:g["B"]["buf_bytes"]]
            n_planes = 1 if (spec.phases == 1 and spec.phase_base == 0) else 4
            x_planes = np.frombuffer(ab, dtype=EO._np_dtype(spec.in_kind)).reshape(n_planes, n_pix, spec.C)
            w_phases, bias = EO.unpack_b(spec, bb, g["n_blocks"])
            r = EO.reference_exact(spec, x_planes, w_phases, bias if spec.bias else None)
            raw = np.ascontiguousarray(r).tobytes()
            outarr = np.full(compiled["bufs"][out]["size"], 0x55, dtype=np.uint8)
            outarr[:len(raw)] = np.frombuffer(raw, dtype=np.uint8)
            env[out] = outarr
            continue
        if op in ELEM_OPS:
            # 稠密 f32 逐元素 affine/mul 参考 (notes/xmnpu-elem-kernels.md)
            a_name, b_name, out = _elem_names(nd)
            raw_a = _getbuf(a_name).tobytes()
            raw_b = None if b_name is None else _getbuf(b_name).tobytes()
            raw = elem_ref(nd, raw_a, raw_b)
            outarr = np.full(compiled["bufs"][out]["size"], 0x55, dtype=np.uint8)
            outarr[:len(raw)] = np.frombuffer(raw, dtype=np.uint8)
            env[out] = outarr
            continue
        if op in BCAST_OPS:
            # f16 标量广播/截断 numpy 参考 (notes/xmnpu-bcast.md)
            info = _bcast_info(nd)
            raw_a = _getbuf(info["a"]).tobytes()
            if op == "tile_clip_f16":
                raw = BC.clip_ref(nd, raw_a)
            elif op == "tile_add_bcast_f16":
                raw = BC.add_bcast_ref(nd, raw_a)
            else:
                raw = BC.mul_bcast_ref(nd, raw_a)
            outarr = np.full(compiled["bufs"][info["out"]]["size"], 0x55, dtype=np.uint8)
            outarr[:len(raw)] = np.frombuffer(raw, dtype=np.uint8)
            env[info["out"]] = outarr
            continue
        if op in TO.TILE_OPS:
            # Tile IR v1 逐点参考（xmnpu_tileir.interpret_buffer；stride_c 空隙留 0x55）
            raw = TO.node_ref(nd, _getbuf)
            out = nd["out"]
            outarr = np.full(compiled["bufs"][out]["size"], 0x55, dtype=np.uint8)
            outarr[:len(raw)] = np.frombuffer(raw, dtype=np.uint8)
            env[out] = outarr
            continue
        if op in STOCK_QUANT_OPS:
            q = _stock_quant_spec(nd)
            in_name = nd["in"][0] if "in" in nd else nd["input"]
            n = q["n"]
            src = _getbuf(in_name)
            raw = src[:n * _Q_SZ[q["in_dt"]]].tobytes()
            x = np.frombuffer(raw, dtype=("<f2" if q["in_dt"] == "f16" else "<f4"))
            got = SQ.quant_ref(x, float(nd.get("scale", 1.0)), int(nd.get("zp", 0)),
                               q["out_dt"], q["in_dt"], q["scale_dt"])
            ob = got.tobytes()
            out = np.full(compiled["bufs"][nd["out"]]["size"], 0x55, dtype=np.uint8)
            out[:len(ob)] = np.frombuffer(ob, dtype=np.uint8)
            env[nd["out"]] = out
            continue
        if op == "gather":
            outer, D, inner, K = _gather_shape(nd)
            dt = nd.get("dtype", "i8")
            bpp = _GATHER_BPP[dt]
            data_name = nd["in"][0]
            out = nd["out"]
            src_off = int(nd.get("src_off", 0))
            dst_off = int(nd.get("dst_off", 0))
            idx_name = out + "__idx"
            if "idx_hex" in nd:
                raw_idx = bytes.fromhex(nd["idx_hex"])
            else:
                idx_name = nd["in"][1]
                raw_idx = _getbuf(idx_name).tobytes()
            idx = np.frombuffer(raw_idx[:4 * K], dtype="<i4")
            if np.any(idx < 0) or np.any(idx >= D):
                raise SystemExit("gather %r: index out of range (D=%d, idx=%s)" % (out, D, idx.tolist()))
            raw = _getbuf(data_name).tobytes()[src_off * bpp:
                                               (src_off + outer * D * inner) * bpp]
            xb = np.frombuffer(raw, dtype=np.uint8).reshape(outer, D, inner * bpp)
            ob = np.empty((outer, K, inner * bpp), dtype=np.uint8)
            for o in range(outer):
                ob[o] = xb[o, idx, :]
            outarr = _getbuf(out)
            off = dst_off * bpp
            if off + ob.size > len(outarr):
                raise SystemExit("gather %r: dst_off out of bounds" % out)
            outarr[off:off + ob.size] = ob.reshape(-1)
            env[out] = outarr
            continue
        if op in FP8_OPS:
            sp = FP8_OPS[op]
            L = int(nd.get("len", 512))
            R = max(1, (L + 511) // 512)
            N = R * 512
            raw_in = _getbuf(nd["in"][0]).tobytes()
            out = np.zeros(compiled["bufs"][nd["out"]]["size"], dtype=np.uint8)
            if op == "fp8_quant":
                need = N * 4
                raw_in = raw_in[:need].ljust(need, b"\x00")
                vals = np.frombuffer(raw_in, dtype="<f4")
                codes = FQ.encode_e4m3fn_hw(vals).astype(np.uint8)
                raw_out = codes[:L].tobytes()
            else:
                need = N
                raw_in = raw_in[:need].ljust(need, b"\x00")
                codes = np.frombuffer(raw_in, dtype=np.uint8)
                vals = FQ.decode_e4m3fn_hw(codes).astype(np.float16)
                raw_out = vals[:L].tobytes()
            out[:len(raw_out)] = np.frombuffer(raw_out, dtype=np.uint8)
            env[nd["out"]] = out
            continue
        if op == "quant_dd_u8":
            x_name = nd["in"][0]
            zp_name = nd["in"][1]
            out = nd["out"]
            N = int(nd.get("len", 1))
            N = ((N + 511) // 512) * 512
            xbuf = _getbuf(x_name)
            zbuf = _getbuf(zp_name)
            x = np.frombuffer(xbuf[:N * 4].tobytes(), dtype="<f4").astype(np.float32).reshape(-1)
            try:
                zp = float(np.frombuffer(zbuf[:4].tobytes(), dtype="<f4")[0])
            except Exception:
                zp = float(nd.get("zp", 0))
            scale = float(nd.get("scale", 1.0))
            try:
                import xmnpu_int8_quant_dd as _QDD
            except Exception:
                _QDD = None
            if _QDD is None:
                raise SystemExit("quant_dd_u8 interpret: module unavailable")
            got = _QDD.simulate_quant(x[:N], scale, zp)
            size = compiled["bufs"][out]["size"]
            outarr = np.full(size, 0x55, dtype=np.uint8)
            outarr[:len(got)] = got.astype(np.uint8)
            env[out] = outarr
            continue
        src = env[nd["in"][0] if "in" in nd else nd["input"]]
        L = int(nd.get("len", 1))
        out = np.full(compiled["bufs"][nd["out"]]["size"], 0x55, dtype=np.uint8)
        if op == "copy":
            out[:L] = src[:L]
        elif op == "zero":
            out[:L] = 0
        elif op == "fill":
            out[:L] = int(nd.get("value", 0)) & 0xFF
        elif op == "not_u8":
            out[:L] = (~src[:L]) & 0xFF
        elif op == "abs_f32":
            # only the first L*4 bytes are meaningful; operate within limited buffer size
            m = min(L * 4, len(src), len(out))
            n = (m // 4) * 4
            a = np.frombuffer(src[:n].tobytes(), dtype=np.float32)
            out[:n] = np.abs(a).astype(np.float32).view(np.uint8)
        elif op == "neg_f32":
            m = min(L * 4, len(src), len(out))
            n = (m // 4) * 4
            a = np.frombuffer(src[:n].tobytes(), dtype=np.float32)
            out[:n] = (-a).astype(np.float32).view(np.uint8)
        elif op == "abs_f16":
            m = min(L * 2, len(src), len(out))
            n = (m // 2) * 2
            a = np.frombuffer(src[:n].tobytes(), dtype=np.float16)
            out[:n] = np.abs(a).astype(np.float16).view(np.uint8)
        elif op in ("fma_f32", "clamp_fma_f32"):
            m = min(L * 4, len(src), len(out))
            n = (m // 4) * 4
            a = np.frombuffer(src[:n].tobytes(), dtype=np.float32)
            sc = np.float32(nd.get("scale", 1.0))
            bi = np.float32(nd.get("bias", 0.0))
            r = (a * sc).astype(np.float32) + bi
            if op == "clamp_fma_f32":
                r = np.minimum(np.maximum(r, np.float32(0.0)), np.float32(6.0))
            out[:n] = r.astype(np.float32).view(np.uint8)
        elif op == "scale_f32":
            m = min(L * 4, len(src), len(out))
            n = (m // 4) * 4
            a = np.frombuffer(src[:n].tobytes(), dtype=np.float32)
            sc = np.float32(nd.get("scale", 1.0))
            out[:n] = (a * sc).astype(np.float32).view(np.uint8)
        elif op == "f32_to_s32":
            m = min(L * 4, len(src), len(out)); n = (m // 4) * 4
            a = np.frombuffer(src[:n].tobytes(), dtype=np.float32)
            r = np.rint(a.astype(np.float64))
            r = np.clip(r, -2147483648.0, 2147483647.0).astype(np.int32)
            out[:n] = r.view(np.uint8)
        elif op == "s32_to_f32":
            m = min(L * 4, len(src), len(out)); n = (m // 4) * 4
            a = np.frombuffer(src[:n].tobytes(), dtype=np.int32)
            out[:n] = a.astype(np.float32).view(np.uint8)
        elif op in ("quant_u8", "quant_i8"):
            m = min(L * 4, len(src), len(out)); n = (m // 4) * 4
            cnt = n // 4
            a = np.frombuffer(src[:n].tobytes(), dtype=np.float32)
            lo, hi = ((0.0, 255.0) if op == "quant_u8" else (-128.0, 127.0))
            r = np.clip(np.rint(a.astype(np.float64)), lo, hi).astype(np.int64)
            o = np.zeros(L * 4, dtype=np.uint8)
            o[0::4][:cnt] = r[:cnt].astype(np.uint8)
            k = min(len(o), len(out))
            out[:k] = o[:k]
        elif op == "clamp_s32":
            m = min(L * 4, len(src), len(out)); n = (m // 4) * 4
            a = np.frombuffer(src[:n].tobytes(), dtype=np.float32)
            r = np.clip(np.rint(a.astype(np.float64)), -32768.0, 32767.0).astype(np.int32)
            out[:n] = r.view(np.uint8)
        elif op == "clamp_f32":
            m = min(L * 4, len(src), len(out)); n = (m // 4) * 4
            a = np.frombuffer(src[:n].tobytes(), dtype=np.float32)
            sc = np.float32(nd.get("scale", 1.0)); bi = np.float32(nd.get("bias", 0.0))
            r = (a * sc).astype(np.float32) + bi
            r = np.minimum(np.maximum(r, np.float32(0.0)), np.float32(6.0))
            out[:n] = r.astype(np.float32).view(np.uint8)
        elif op in ("cvt_f32_f16", "cvt_f16_f32", "cvt_f32_s32", "cvt_s32_f32",
                    "cvt_f32_u32", "cvt_u32_f32", "cvt_s8_f32", "cvt_u8_f32"):
            m = min(L * 4, len(src), len(out)); n = (m // 4) * 4; cnt = n // 4
            if cnt == 0:
                continue
            u = np.frombuffer(src[:n].tobytes(), dtype=np.uint32).astype(np.uint32)
            if op == "cvt_f32_f16":
                f = u.view(np.float32).astype(np.float16)
                oh = (u & np.uint32(0xFFFF0000)) | f.view(np.uint16).astype(np.uint32)
                out[:n] = oh.view(np.uint8)
            elif op == "cvt_f16_f32":
                lo = (u & np.uint32(0xFFFF)).astype(np.uint16)
                f = lo.view(np.float16).astype(np.float32)
                out[:n] = f.view(np.uint8)
            elif op == "cvt_f32_s32":
                a = u.view(np.float32).astype(np.float64)
                r = np.where(np.isnan(a), 0.0, np.rint(a))
                r = np.clip(r, -2147483648.0, 2147483647.0).astype(np.int64).astype(np.int32)
                out[:n] = r.view(np.uint8)
            elif op == "cvt_s32_f32":
                a = u.view(np.int32).astype(np.float32)
                out[:n] = a.view(np.uint8)
            elif op == "cvt_f32_u32":
                # 真机实测 754/0c：RNE、负→0、饱和到 0xffffffff（65536→65536、1e30→0xffffffff）
                a = u.view(np.float32).astype(np.float64)
                r = np.where(np.isnan(a), 0.0, np.rint(a))
                r = np.clip(r, 0.0, 4294967295.0).astype(np.uint64).astype(np.uint32)
                out[:n] = r.view(np.uint8)
            elif op == "cvt_u32_f32":
                a = u.astype(np.float32)
                out[:n] = a.view(np.uint8)
            elif op in ("cvt_s8_f32", "cvt_u8_f32"):
                lo = src[:n:4].copy()
                a = lo.view(np.int8 if op == "cvt_s8_f32" else np.uint8).astype(np.float32)
                out[:n] = a.view(np.uint8)
        else:
            raise SystemExit("unsupported op %r" % op)
        env[nd["out"]] = out
    return env

def fnv64(data: bytes) -> str:
    # NOTE: matches the C runner (xmnpu_kgraph_run.cpp uses 1469598103934665603ULL
    # which is the "FNV-1a 64" basis with one decimal digit dropped).
    h = 1469598103934665603
    for b in data:
        h ^= b
        h = (h * 0x100000001b3) & 0xFFFFFFFFFFFFFFFF
    return "%016x" % h


def pack_arena(comp, pin_names=(), zero_dedup=True, share_arena=True,
               strong_edges=True, arena_name="__arena0", zero_name="__zero0",
               align=4096):
    """Rewrite comp['plan'] to reuse memory while preserving logical buffers.

    - `init=out` base buffers (not pinned by pin_names) are given disjoint
      lifetimes from all node args and packed best-fit into one `__arena0`
      buffer; their plan `buf` lines become `subbuf` aliases.  A dependency
      edge from every user of the previous owner to the next owner's first
      node is added for every reused slot so the driver cannot overlap
      lifetimes (a single last-user edge is not enough when the old buffer
      has independent readers that can run in parallel with its last node).
    - Read-only `init=zero` base buffers (never written by any node, e.g.
      dummy B operands) alias one shared `__zero0` buffer.
    - comp['bufs'] / comp['nodes'] / comp['aliases'] stay unchanged so the
      numpy interpreter still sees the logical SSA graph.  Only the plan text
      is rewritten; `comp['arena']` records the packing statistics.
    """
    import heapq
    bufs = comp["bufs"]
    aliases = list(comp.get("aliases", []))
    parent = {an: par for (an, par, off, size) in aliases}

    def base_of(name):
        seen = set()
        while name in parent and name not in seen:
            seen.add(name)
            name = parent[name]
        return name

    pin_bases = {base_of(n) for n in pin_names}
    header = []
    buf_order = []
    buf_lines = {}
    sub_lines = []
    node_recs = []
    edge_orig = []
    for line in comp["plan"].splitlines():
        if not line.strip():
            continue
        parts = line.split()
        kw = parts[0]
        if kw == "buf":
            name = parts[1]
            size = int(parts[2])
            init = parts[3] if len(parts) > 3 else "zero"
            buf_order.append(name)
            buf_lines[name] = (line, size, init)
        elif kw == "subbuf":
            sub_lines.append(line)
        elif kw == "node":
            nid = parts[1]
            refs = []
            for tok in parts[4:]:
                if not tok.startswith("arg="):
                    continue
                p = tok[4:].split(":")
                k = p[0]
                if k in ("ptr", "va", "tma") and len(p) >= 2:
                    refs.append(base_of(p[1]))
                elif k == "va5" and len(p) >= 3:
                    refs.append(base_of(p[2]))
            node_recs.append({"id": nid, "raw": line, "refs": refs})
        elif kw == "edge":
            edge_orig.append(line)
        else:
            header.append(line)

    first = {}
    last = {}
    users = {}
    for idx, nd in enumerate(node_recs):
        for r in dict.fromkeys(nd["refs"]):
            if r not in first:
                first[r] = idx
            last[r] = idx
            users.setdefault(r, []).append(nd["id"])

    # Base buffers that some node actually writes (out_name may be alias/base).
    written = set()
    for nd in comp.get("nodes", []):
        o = nd.get("out")
        if o:
            written.add(base_of(o))

    shared = []
    shared_set = set()
    unref_out = []
    for name in buf_order:
        line, size, init = buf_lines[name]
        if share_arena and init == "out":
            if name in pin_bases:
                continue
            if name not in first:
                unref_out.append(name)
                continue
            shared.append(name)
            shared_set.add(name)

    zero_ro = []
    zero_set = set()
    if zero_dedup:
        for name in buf_order:
            line, size, init = buf_lines[name]
            if init != "zero" or name in pin_bases or name in written:
                continue
            if name not in buf_lines:
                continue
            zero_ro.append(name)
            zero_set.add(name)

    # best-fit interval packing of shared out buffers
    cands = sorted(((first[n], last[n], n) for n in shared),
                   key=lambda t: (t[0], t[1], t[2]))
    assign = {}
    free_blocks = []   # dict(off,cap,prev_last,prev_name,users)
    active = []        # heap(last, off, cap, name)
    arena_size = 0
    reuse_edges = []
    existing_edges = set()
    for line in edge_orig:
        p = line.split()
        if len(p) >= 3:
            existing_edges.add((p[1], p[2]))
    for f, l, name in cands:
        while active and active[0][0] < f:
            _, off, cap, aname = heapq.heappop(active)
            free_blocks.append({"off": off, "cap": cap,
                                "prev_last": last[aname],
                                "prev_name": aname,
                                "users": users.get(aname, [])})
        need = ((bufs[name]["size"] + align - 1) // align) * align
        best_i = -1
        best_cap = None
        for i, fb in enumerate(free_blocks):
            if fb["cap"] >= need and (best_cap is None or fb["cap"] < best_cap):
                best_cap = fb["cap"]
                best_i = i
        if best_i >= 0:
            fb = free_blocks.pop(best_i)
            off = fb["off"]
            prev_last = fb["prev_last"]
            prev_name = fb["prev_name"]
            prev_users = fb["users"]
            rem = fb["cap"] - need
            if rem >= align:
                free_blocks.append({"off": off + need, "cap": rem,
                                    "prev_last": prev_last,
                                    "prev_name": prev_name,
                                    "users": prev_users})
        else:
            off = arena_size
            arena_size += need
            prev_last = None
            prev_name = None
            prev_users = ()
        assign[name] = {"off": off, "size": bufs[name]["size"]}
        if prev_last is not None and prev_last < f:
            b = node_recs[f]["id"]
            if strong_edges:
                src_ids = prev_users
            else:
                src_ids = (node_recs[prev_last]["id"],)
            for a in src_ids:
                if a != b and (a, b) not in existing_edges:
                    reuse_edges.append((a, b))
                    existing_edges.add((a, b))
        heapq.heappush(active, (l, off, need, name))

    # Check that no two *simultaneously live* shared buffers overlap.
    live = []
    for f, l, name in cands:
        live = [x for x in live if x[3] >= f]
        a = assign[name]
        for x in live:
            if not (a["off"] + a["size"] <= x[0] or x[1] <= a["off"]):
                raise SystemExit("pack_arena: live overlap %r %r" % (name, x))
        live.append((a["off"], a["off"] + a["size"], name, l))

    zero_size = max((bufs[n]["size"] for n in zero_ro), default=0)
    out_lines = list(header)
    kept_bytes = 0
    kept_count = 0
    for name in buf_order:
        if name in shared_set or name in zero_set:
            continue
        out_lines.append(buf_lines[name][0])
        kept_count += 1
        kept_bytes += buf_lines[name][1]
    if shared:
        out_lines.append("buf %s %d zero" % (arena_name, max(align, arena_size)))
    if zero_ro:
        out_lines.append("buf %s %d zero" % (zero_name, max(1, zero_size)))
    for name in buf_order:
        if name in shared_set:
            a = assign[name]
            out_lines.append("subbuf %s %s %d %d" %
                             (name, arena_name, a["off"], a["size"]))
    for name in buf_order:
        if name in zero_set:
            out_lines.append("subbuf %s %s 0 %d" % (name, zero_name, bufs[name]["size"]))
    out_lines.extend(sub_lines)
    for nd in node_recs:
        out_lines.append(nd["raw"])
    out_lines.extend(edge_orig)
    for a, b in reuse_edges:
        out_lines.append("edge %s %s" % (a, b))
    newplan = "\n".join(out_lines) + "\n"
    old_len = len(comp["plan"])
    comp["plan"] = newplan
    stats = {
        "arena_name": arena_name, "arena_size": arena_size,
        "arena_subbufs": len(shared),
        "arena_orig_bytes": sum(bufs[n]["size"] for n in shared),
        "zero_name": zero_name, "zero_size": zero_size,
        "zero_subbufs": len(zero_ro),
        "zero_orig_bytes": sum(bufs[n]["size"] for n in zero_ro),
        "zero_written_kept": sum(1 for n in buf_order
                                 if buf_lines[n][2] == "zero" and n not in zero_set
                                 and n not in shared_set),
        "kept_bufs": kept_count, "kept_bytes": kept_bytes,
        "unref_out": len(unref_out), "unref_out_bytes":
            sum(bufs[n]["size"] for n in unref_out),
        "reuse_edges": len(reuse_edges),
        "old_plan_bytes": old_len, "new_plan_bytes": len(newplan),
        "buf_bytes_before": sum(b["size"] for b in bufs.values()),
        "buf_bytes_after": (kept_bytes + (max(align, arena_size) if shared else 0)
                            + (max(1, zero_size) if zero_ro else 0)),
    }
    comp["arena"] = stats
    return stats

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ir", help="input JSON IR")
    ap.add_argument("--plan", help="write kgraph plan text")
    ap.add_argument("--expected", help="write expected output JSON (name->fnv64/first16 hex)")
    ap.add_argument("--print-plan", action="store_true")
    ap.add_argument("--find", help="find op names / runner help")
    ap.add_argument("--emit-in-files", metavar="DIR",
                    help="write zero-padded buffer files for hex-initialized buffers")
    ap.add_argument("--emit-elf", metavar="DIR",
                    help="write this graph's elem ELF into DIR (elem.elf or elem_<hash>.elf)")
    args = ap.parse_args()
    ir = json.load(open(args.ir))
    c = compile_graph(ir)
    env = interpret(ir, c)
    if args.plan:
        open(args.plan, "w").write(c["plan"])
        print("wrote", args.plan, len(c["plan"]), "bytes")
    if args.print_plan:
        print(c["plan"])
    if args.emit_in_files:
        os.makedirs(args.emit_in_files, exist_ok=True)
        for name, b in c["bufs"].items():
            init = b["init"]
            if not init.startswith("hex:"):
                continue
            raw = bytes.fromhex(init[4:])
            size = b["size"]
            pad = raw + b"\x00" * max(0, size - len(raw))
            p = os.path.join(args.emit_in_files, name + ".bin")
            open(p, "wb").write(pad)
            print("in-file %s:%s (%d B raw, %d B padded)" % (name, p, len(raw), size))
    if args.emit_elf:
        r = write_elem_elf(c, args.emit_elf)
        if r:
            print("elem-elf %s (%d B)" % (r[0], len(r[1])))
        if c.get("phase_elf"):
            rp = PH.write_phase_elf(c, args.emit_elf)
            if rp:
                print("phase-elf %s (%d B)" % (rp[0], len(rp[1])))
        if c.get("tile_funcs"):
            rt = TO.write_tile_elf(c, args.emit_elf)
            if rt:
                print("tile-elf %s (%d B)" % (rt[0], len(rt[1])))
    exp = {}
    for name in ir.get("outputs", []):
        data = env[name].tobytes()
        exp[name] = {"size": len(data), "fnv64": fnv64(data), "hex64": data[:64].hex()}
        print("%s fnv64=%s" % (name, exp[name]["fnv64"]))
    if args.expected:
        json.dump(exp, open(args.expected, "w"), indent=1)
        print("wrote", args.expected)

if __name__ == "__main__":
    main()
