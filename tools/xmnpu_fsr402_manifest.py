#!/usr/bin/env python3
"""FSR4 4.0.2 (i8_balanced, 1080p) 14-pass manifest for xmnpu graph work.

Exports a machine-readable pass/layer/weight/scale/route manifest derived from
tools/fsr4/model.json, adds the phase decompositions verified by
tools/xmnpu_fsr402_stride2.py, lists the minimal graph/kernel gaps against the
current xmnpu graph compiler + stock kernels, and (optionally) verifies that
tools/fsr4/fsr4_ref.py reproduces the reference NPZ bit-exactly for all passes.

Usage:
  tools/mlvenv/bin/python tools/xmnpu_fsr402_manifest.py \
      --out artifacts/xmnpu/fsr402_manifest/fsr402_manifest.json \
      [--results artifacts/xmnpu/fsr402_approx/approx_results.json] [--no-verify]

No device access is used.
"""
import argparse
import hashlib
import json
import os
import sys

import numpy as np

WS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FSR4 = os.path.join(WS, "tools", "fsr4")
sys.path.insert(0, FSR4)
import fsr4_ref as R  # noqa: E402

BASE = FSR4
MODEL_PATH = os.path.join(BASE, "model.json")
DEFAULT_NPZ = [
    os.path.join(BASE, "tests", "fsr4_ref_64x40_seed0.npz"),
    os.path.join(BASE, "tests", "fsr4_ref_320x240_seed7.npz"),
]
DEFAULT_OUT = os.path.join(WS, "artifacts", "xmnpu", "fsr402_manifest", "fsr402_manifest.json")

# ---------------------------------------------------------------------------
# Global gap registry (minimal missing primitives / capabilities)
# ---------------------------------------------------------------------------
GAPS = {
    "G_dense_cvt_i8_f16": {
        "title": "dense i8 -> f16 conversion",
        "needed": "1 byte per element i8->f16 (or fused into a dense epilogue)",
        "current": "tools/xmnpu_graph_compiler.py OPS has cvt_s8_f16 but CVT kernels are cheap 4-byte-lane/sparse (1 element per 4B lane, input reinterpret not dense); kc-asm dense cvt is in progress (task kc-asm)",
        "affects": [3, 6, 9, 11, 13],
        "blocking": True,
    },
    "G_dense_quant_f16_i8": {
        "title": "dense f16 -> i8 quantize with bias and per-channel/group scales",
        "needed": "q = RNE(clamp((x_f16 + bias_f16) * inv_scale, -128, 127)) densely written as bytes; optional per-half/per-channel scale (p3/p6/p9/p11)",
        "current": "stock convSplitHW SDP provides f32/int32 epilogue only for i8->i8 conv (not f16->i8, and f16 path ignores SDP); graph compiler quant_i8/quant_u8 are sparse 4B-lane, no bias/fused scale; host probe quantizes p0 offline",
        "affects": [0, 3, 6, 9, 11],
        "blocking": True,
    },
    "G_dense_f16_epilogue": {
        "title": "dense f16 epilogue (bias + scale, optional two-step rounding)",
        "needed": "p13: a16=f16(acc16*ct_scale); out=f16(a16+bias16); also useful for p9/p11 f16 skip add",
        "current": "no fused f16 epilogue primitive in graph compiler; can compose dense cvt/ALU half ops once dense cvt exists, or a custom dense epilogue kernel",
        "affects": [9, 11, 13],
        "blocking": False,
    },
    "G_relu_clamp_i8": {
        "title": "ReLU clamp [0,127] in quantized i8 domain",
        "needed": "after 1x1 expand conv output quantization, FSR4 does ReluClampS8 -> clamp(q,0,127)",
        "current": "convSplitHW SDP header[2..4] (ew/act fields) proven inert; SDP only does bias/scale and clamp to [-128,127]; graph compiler OPS has no dense i8 max(0)/min(127) kernel",
        "affects": [1, 2, 4, 5, 7, 8, 9, 10, 11, 12, 13],
        "blocking": True,
    },
    "G_residual_add_epilogue": {
        "title": "residual add before output quantization",
        "needed": "v = conv_acc*(in_scale*w_scale) + bias + residual_int8*res_scale; then divide by out_scale and RNE/clamp. ConvNext/FasterNet L2 (and p9/p11/p13 CT2D skip) need the residual added before quantization.",
        "current": "stock convSplitHW SDP has no external/residual input (header ew/act inert); conv output is already i8; no dense f32/int32 fused add+quant kernel; a separate i8 add in quantized domain is only approximate",
        "affects": [1, 2, 4, 5, 7, 8, 9, 10, 11, 12, 13],
        "blocking": True,
    },
    "G_grouped_partial_conv_concat": {
        "title": "grouped partial conv + raw channel copy + channel concat",
        "needed": "per-group 3x3 conv (16ch in, groups=1 or 2, all convolved inputs at quantScale0, out quantized at L0.out_scale=q1) + raw copy of second half channels (at quantScale1=q1) + channel concat/pack",
        "current": "convSplitHW graph path supports groups=1 only (per-group convs would need input slicing, supported by gather/Slice, then packing outputs+raw copy into channel layout); graph compiler lacks channel concat / strided channel-slice writeback; no grouped partial conv kernel",
        "affects": [4, 5, 7, 8, 9, 10, 11],
        "blocking": True,
    },
    "G_grouped_output_quant": {
        "title": "two-group output quantization (first half scale0, second half scale1)",
        "needed": "quantize first half channels with quantOutputScale0 and second half with quantOutputScale1 when layer out_scale is None (p4,p7,p8,p9,p10)",
        "current": "SDP supports i8->i8 per-channel scale arrays (32-chunk layout, verified OC up to 224) but only inside convSplitHW and without residual/ReLU; after a residual add / CT2D skip the quant must be fused into a dense epilogue or use a custom kernel; for non-residual direct output p3/p6 the stride2/phase-sum block is the blocker",
        "affects": [3, 4, 6, 7, 8, 9, 10],
        "blocking": True,
    },
    "G_stride2_conv_exact": {
        "title": "exact k2s2 dense conv (f16 input -> f32 accum for p0; i8 -> i32 accum for p3/p6)",
        "needed": "sum over 2x2 phases must stay in f32 (p0) / int32 (p3/p6) until bias+scale+quantize; stock convSplitHW has no stride/dilation/transpose field (xnnl rejects stride>1; graph compiler conv rejects stride != 1) and no accumulation output",
        "current": "none stock; 4-phase 1x1 conv decomposition verified offline; approximate route uses f16 conv phases (loses phase-output precision) + tile_add_f16; exact needs self-developed stride2/f32-acc kernel or int32-summing phase path",
        "affects": [0, 3, 6],
        "blocking": True,
    },
    "G_ct2d_int32_interleave": {
        "title": "exact CT2D (2x2 transpose conv): int32 phase accum + skip/bias/quant + interleave",
        "needed": "p9/p11: 4 phase 1x1 int8 convs -> v=acc*(fnbScale*wScale)+bias+skip*skipScale -> grouped/single quant; p13: -> f16 two-step output; interleave phases into 2x2 spatial layout",
        "current": "no stock transpose conv / stride2 template; stock 1x1 int8 conv/SDP quantizes each phase before sum (wrong for exact, phases go to different output pixels so no cross-phase sum is needed, but int32 accumulator + skip/epilogue + strided writeback are missing); graph compiler gather can interleave but requires packing phases and K<=64 chunking",
        "affects": [9, 11, 13],
        "blocking": True,
    },
    "G_interleave_gather": {
        "title": "CT2D phase interleave writeback",
        "needed": "map [H2,W2,phase,F] to [2H2,2W2,F]",
        "current": "stock gather exists (elf30_gatherFloat.elf, 11-param ABI, K<=64; full-res W2=960 chunked 29x K=64 PASS on device in task-3); graph compiler gather node supports K<=64 and constant i4/uint8 idx; needs chunked gather orchestration or a custom interleave tile kernel for perf",
        "affects": [9, 11, 13],
        "blocking": False,
    },
}

# Existing primitives inventory (for the manifest's gap comparison baseline)
EXISTING_PRIMITIVES = {
    "stock_conv_raw": {
        "kernel": "convSplitHW (artifacts/xmnpu/conv_raw/conv_16x16_c16_oc16_3x3_f16.elf)",
        "abi": "20 xparams (s0..s4 TMA 64B descriptors + 15 u32); raw-node usable without libxnnl",
        "dtype": "f16->f16 (SDP ignored) or i8->i8 (SDP bias/scale per-tensor/per-channel); mixed dtype unsupported; C%16==0 constraints for f16, i8 C in {16,32} or C=8&OC%16==0; OC=8 or %16==0 (f16 also 1,2,4,8)",
        "stride": "1 only (no stride/dilation/group; no transpose)",
        "sdp": "i8: 64B per-tensor / 64B-header + per-OC 32-chunk arrays; p17/p18 select scalar/array for xScale,xBias,cScale,cBias; no residual/relu (header[2..4] inert)",
    },
    "stock_gather": {
        "kernel": "elf30_gatherFloat.elf (gatherInt8TmaSt/gatherUint8TmaSt/gatherHalfTmaSt)",
        "abi": "11 params (TMA out + data u64 + idx u64 + outer/inner/K/D/inner/K/1/1); i4 indices; OOB=0 fill; block {32,K,1}, dispatch {1,1,outer}; K<=64, chunk for larger",
        "device": "8/8 PASS (task-2/task-3), full-res chunked interleave PASS",
    },
    "graph_compiler": {
        "file": "tools/xmnpu_graph_compiler.py",
        "ops": "copy,zero,fill,not_u8,abs_f32,neg_f32,abs_f16,fma_f32,scale_f32,clamp_f32,clamp_fma_f32,f32_to_s32,s32_to_f32,quant_u8,quant_i8,clamp_s32,cvt_f32_f16,cvt_f16_f32,cvt_f32_s32,cvt_s32_f32,cvt_f32_u32,cvt_u32_f32,cvt_s8_f32,cvt_u8_f32",
        "tile_ops": "tile_{add,sub,mul,min,max,copy}_{f32,f16,u8} (block 512; length padded to R*512)",
        "conv": "conv f16 (1x1/3x3, pad, C%16==0, OC%16==0 or {1,2,4,8}) and conv i8 with SDP bias/scale; no stride/transpose/group (group conv handled on ONNX frontend by block-diagonal weights)",
        "gather": "gather i8/u8/f16 with constant idx or input idx, K<=64; K chunks must be separate nodes",
        "cvt": "dense cvt kernels are sparse 4B-lane today; kc-asm dense cvt/quant in progress",
    },
    "xmnpu_self_kernels": {
        "alu": "tools/xmnpu_kernels_alu.py / alu3.py: f32/f16/u8 vector ALU; no FMA, no im2col, no gather-in-ALU",
        "tile": "tools/xmnpu_kernels_tile.py: f16/f32/u8 tile add/sub/mul/min/max/copy block 512",
        "cvt": "tools/xmnpu_kernels_cvt.py: sparse 4-byte lane cvt/quant primitives",
    },
}

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _scale_ranges_for_output(p):
    out = p["output"]
    C = int(out["logical_whc"][2])
    sc = p.get("scalars", {})
    if out["dtype"] == "float16":
        return {
            "mode": "none",
            "zero_point": None,
            "scales": [],
            "note": "float16 network output, no quantization",
        }
    if out.get("scale") is not None:
        return {
            "mode": "per_tensor_symmetric",
            "zero_point": 0,
            "scales": [{"channels": [0, C], "scale": float(out["scale"])}],
        }
    s0 = sc.get("quantOutputScale0")
    s1 = sc.get("quantOutputScale1")
    if s0 is not None and s1 is not None:
        half = C // 2
        return {
            "mode": "grouped_symmetric_two_halves",
            "zero_point": 0,
            "scales": [
                {"channels": [0, half], "scale": float(s0)},
                {"channels": [half, C], "scale": float(s1)},
            ],
            "rule": "channels [0, out_channels/2) use quantOutputScale0; [out_channels/2, out_channels) use quantOutputScale1",
        }
    raise AssertionError("pass %r has no output scale info" % p["pass_index"])


def _scale_ranges_for_input(inp, passes):
    if inp["dtype"] == "float16":
        return {"mode": "none", "zero_point": None, "scales": []}
    C = int(inp["logical_whc"][2])
    if inp.get("scale") is not None:
        return {
            "mode": "per_tensor_symmetric",
            "zero_point": 0,
            "scales": [{"channels": [0, C], "scale": float(inp["scale"])}],
        }
    if inp.get("scale_grouped"):
        s0, s1 = inp["scale_grouped"]
        half = C // 2
        return {
            "mode": "grouped_symmetric_two_halves",
            "zero_point": 0,
            "scales": [
                {"channels": [0, half], "scale": float(s0)},
                {"channels": [half, C], "scale": float(s1)},
            ],
            "note": "producer grouped output (Tensor3i8_NHWC)",
        }
    prod = inp.get("producer")
    if prod is not None:
        return _scale_ranges_for_output(passes[prod])
    raise AssertionError("input has no scale info: %r" % inp)


def _summ_layer(pass_idx, j, layer):
    w = layer.get("weights", {})
    b = layer.get("bias", {})
    skip = {"weights", "bias", "origin", "bias_raw_file", "tosa_op", "tosa_layout",
            "tosa_shape", "tosa_group_note"}
    keep = {k: v for k, v in layer.items() if k not in skip}
    keep["index"] = j
    if w:
        keep["weights"] = {
            "name": w.get("name"),
            "raw_file": w.get("raw_file"),
            "dtype": w.get("dtype"),
            "quantized": w.get("quantized"),
            "scale": w.get("scale"),
            "raw_shape": w.get("raw_shape"),
            "storage_shape": w.get("storage_shape"),
            "byte_strides": w.get("byte_strides"),
            "raw_axes": w.get("raw_axes"),
            "memory_order": w.get("memory_order"),
            "oihw_shape": w.get("oihw_shape"),
            "oihw_axes": w.get("oihw_axes"),
            "tosa_phase_decomposition": w.get("tosa_phase_decomposition"),
            "tosa_reorder": w.get("tosa_reorder"),
        }
    if b:
        keep["bias"] = {
            "name": b.get("name"),
            "raw_file": b.get("raw_file"),
            "dtype": b.get("dtype"),
            "raw_shape": b.get("raw_shape"),
            "storage_shape": b.get("storage_shape"),
        }
    return keep


def _decompose(p, passes):
    """Return {kind, stages, exact_status, approx_f16, route...} for one pass."""
    i = p["pass_index"]
    op = p["op"]
    opd = {"kind": op, "stages": []}
    if i == 0:
        opd["kind"] = "stride2_dense_conv_f16_to_i8"
        opd["equivalent"] = [
            "pad channel 7 -> 16 (gather idx=[0..6,0..0], zero fill); raw xnnl conv can use C=8 storage but graph compiler f16 conv requires C%16==0",
            "subsample 4 input phases x[ky::2, kx::2, c] with ky,kx in {(0,0),(0,1),(1,0),(1,1)} (gather / strided slice)",
            "4 x 1x1 f16 conv C=16 (padded, ch7=0) -> OC=16, weights W[:,ky,kx,0:7] zero-padded; output f16 (no SDP on f16 path)",
            "sum 4 phase outputs with tile_add_f16 tree: (p00+p01)+(p10+p11)",
            "dense quant f16->i8: q = RNE(clamp((sum + bias_f16) * (1/0.012475206516683102), -128, 127))",
        ]
        opd["stages"] = [
            {"step": "channel_pad", "op": "gather", "status": "existing", "k_param": 16},
            {"step": "phase_subsample", "op": "gather", "count": 4, "status": "existing"},
            {"step": "phase_conv_1x1", "op": "stock_conv_f16", "count": 4, "params": "C16->OC16, 1x1, pad0, f16 weights raw [cout][ky][kx][cin] pre-packed", "status": "existing_raw_or_graph_node"},
            {"step": "sum", "op": "tile_add_f16", "count": 3, "tree": "(p00+p01)+(p10+p11)", "status": "existing_tile_op"},
            {"step": "epilogue_quant", "op": "dense_quant_f16_i8", "bias": "p00_bias.bin f16[16]", "scale": 0.012475206516683102, "status": "gap", "gaps": ["G_dense_quant_f16_i8"]},
        ]
        opd["exact_stock"] = {
            "feasible": False,
            "reason": "stock convSplitHW has no stride2 and f16 path has no SDP / no f32-output accumulation; exact needs f32 accumulator output before quant (self-developed stride2 or f32 phase sum)",
            "gaps": ["G_stride2_conv_exact", "G_dense_quant_f16_i8"],
        }
        opd["approx_f16"] = {
            "feasible": True,
            "pipeline": "pad7->16 + 4x f16 1x1 phase conv (f32 acc -> f16 store) + tile_add_f16 tree + dense f16->i8 quant",
            "gaps": ["G_dense_quant_f16_i8"],
            "device_prototype": "tools/xmnpu_fsr402_p0_probe.py (129/10240 1-LSB vs npz on device; host quant)",
        }
    elif op == "conv2d_k2s2b_quantized_output":
        s0 = float(p["scalars"]["quantOutputScale0"])
        s1 = float(p["scalars"]["quantOutputScale1"])
        opd["kind"] = "stride2_dense_conv_i8_to_i8_grouped_quant"
        opd["equivalent"] = [
            "4 input phases x[ky::2, kx::2, c] (gather / strided slice); input i8 -> f16 dense cvt (8-bit values are exact in f16)",
            "dequantized weight f16 = f16(W_i8 * w_scale), W_i8 raw [cout][ky][kx][cin] (p3 raw [2,2,16,32], p6 [2,2,32,64]); 4 x 1x1 f16 conv C=16/32 -> OC=32/64 (C%16==0, OC%16==0)",
            "sum 4 phase f16 outputs with tile_add_f16 tree",
            "dense epilogue: v = sum_f16*(in_scale) + bias_f16; quantize channels [0,OC/2) with s0 and [OC/2,OC) with s1: q=RNE(clamp(v*1/s,-128,127))",
        ]
        opd["stages"] = [
            {"step": "input_phase_subsample", "op": "gather", "count": 4, "status": "existing"},
            {"step": "cvt_i8_to_f16", "op": "dense_cvt_i8_f16", "status": "gap", "gaps": ["G_dense_cvt_i8_f16"]},
            {"step": "phase_conv_1x1", "op": "stock_conv_f16", "count": 4, "params": "C16->OC32 (p3) / C32->OC64 (p6), 1x1, pad0, f16 dequantized weights", "status": "existing_raw_or_graph_node"},
            {"step": "sum", "op": "tile_add_f16", "count": 3, "tree": "(p00+p01)+(p10+p11)", "status": "existing_tile_op"},
            {"step": "epilogue_quant", "op": "dense_quant_f16_i8", "bias": "f16[OC]", "scales": [{"channels": [0, "OC/2"], "scale": s0}, {"channels": ["OC/2", "OC"], "scale": s1}], "status": "gap", "gaps": ["G_dense_quant_f16_i8"]},
        ]
        opd["exact_stock"] = {
            "feasible": False,
            "reason": "no stride2 int8 conv stock; phase i8 convs would quantize each phase before int32 sum (wrong, ~97% mismatch / maxerr 131); exact needs int32 accumulation across phases/taps before grouped quant",
            "gaps": ["G_stride2_conv_exact"],
        }
        opd["approx_f16"] = {
            "feasible": True,
            "pipeline": "4x dense cvt i8->f16 + 4x f16 1x1 phase conv + tile_add_f16 tree + dense f16->i8 grouped quant",
            "gaps": ["G_dense_cvt_i8_f16", "G_dense_quant_f16_i8"],
        }
    elif op == "convnext_block" and i in (1, 2, 12):
        opd["kind"] = "convnext_block_i8"
        opd["equivalent"] = [
            "L0 3x3 i8 conv + bias + out_scale (stock conv + SDP; pad1, C16->OC16)",
            "L1 1x1 i8 conv + bias + out_scale + ReluClampS8 (stock conv/SDP + ReLU clamp gap)",
            "L2 1x1 i8 conv + bias + residual input*res_scale + out_scale (SDP bias/scale + residual-before-quant gap)",
            "pass-level out scale is L2.out_scale; residual ranges are source=pass input (channel r0..r1, scale sc)",
        ]
        opd["stages"] = [
            {"step": "L0_conv3x3", "op": "stock_conv_i8_sdp", "status": "existing"},
            {"step": "L1_conv1x1_relu", "op": "stock_conv_i8_sdp", "relu": True, "status": "partial", "gaps": ["G_relu_clamp_i8"]},
            {"step": "L2_conv1x1_residual", "op": "stock_conv_i8_sdp", "residual": True, "status": "partial", "gaps": ["G_residual_add_epilogue"]},
        ]
        opd["exact_stock"] = {
            "feasible": False,
            "reason": "3 convs are stock/SDP capable (i8, C16/32), but ReLU clamp and residual-before-quant cannot be expressed by SDP (header ew/act inert, no residual input); need dense i8 clamp + residual epilogue kernel or fused variant",
            "gaps": ["G_relu_clamp_i8", "G_residual_add_epilogue"],
        }
        opd["approx_f16"] = {
            "feasible": True,
            "pipeline": "keep exact i8 body (no f16 replacement needed for 1x1/3x3 stride1); only upstream input is approximate; requires the same body gaps as exact",
            "gaps": ["G_relu_clamp_i8", "G_residual_add_epilogue"],
        }
    elif op == "fasternet_block":
        is_grouped_out = p["output"]["scale"] is None
        out_scales = ([p["scalars"]["quantOutputScale0"], p["scalars"]["quantOutputScale1"]]
                      if is_grouped_out else [p["layers"][2].get("out_scale")])
        opd["kind"] = "fasternet_block_i8"
        opd["equivalent"] = [
            "L0 grouped_partial_conv: ng groups each 3x3 i8 conv on first-half group slices [0,16] (ng=1) or [0,16],[16,32] (ng=2), using quantScale0; convolved outputs + raw second-half input channels (at quantScale1) concatenated at L0.out_scale=q1",
            "L1 1x1 i8 conv expand (in=2*half -> 2*nf) + bias + out_scale + ReluClampS8",
            "L2 1x1 i8 conv contract (in=2*nf -> out=nf) + bias + residual ranges + final output scale (single or grouped per-half q0/q1)",
            "p5 has single L2.out_scale; p4/p7/p8/p10 quantize output grouped (quantOutputScale0/1)",
        ]
        opd["stages"] = [
            {"step": "L0_grouped_partial_conv", "op": "partial_conv", "groups": p["layers"][0].get("groups"), "group_input_channels": p["layers"][0].get("group_input_channels"), "copy_input_channels": p["layers"][0].get("copy_input_channels"), "status": "partial", "gaps": ["G_grouped_partial_conv_concat"]},
            {"step": "L1_conv1x1_relu", "op": "stock_conv_i8_sdp", "relu": True, "status": "partial", "gaps": ["G_relu_clamp_i8"]},
            {"step": "L2_conv1x1_residual", "op": "stock_conv_i8_sdp", "residual": True, "out_scales": out_scales, "status": "partial", "gaps": ["G_residual_add_epilogue"] + (["G_grouped_output_quant"] if is_grouped_out else [])},
        ]
        opd["exact_stock"] = {
            "feasible": False,
            "reason": "L0 partial conv groups + raw copy concat requires channel concat (stock conv only groups=1); L1 ReLU and L2 residual+quant cannot be SDP; need partial-conv/concat + dense clamp/residual epilogue",
            "gaps": ["G_grouped_partial_conv_concat", "G_relu_clamp_i8", "G_residual_add_epilogue"] + (["G_grouped_output_quant"] if is_grouped_out else []),
        }
        opd["approx_f16"] = {
            "feasible": True,
            "pipeline": "keep exact i8 body (1x1/3x3 stride1 stock convs) on approximate upstream input; same body gaps",
            "gaps": ["G_grouped_partial_conv_concat", "G_relu_clamp_i8", "G_residual_add_epilogue"] + (["G_grouped_output_quant"] if is_grouped_out else []),
        }
    elif op == "fasternet_block_ct2d_add":
        is_grouped_out = p["output"]["scale"] is None
        out_desc = "grouped quantOutputScale0/1 (two halves)" if is_grouped_out else ("single out_scale=%.10g" % p["layers"][3]["out_scale"])
        opd["kind"] = "fasternet_block_plus_ct2d_skip_i8"
        opd["equivalent"] = [
            "FNB body = L0 grouped_partial_conv (groups=1 for p9/p11, first 16ch at quantScale0, second half raw copy at quantScale1, L0 out_scale=q1) + L1 1x1 expand + ReLU + L2 1x1 contract + residual -> fnb q at fnbOutputScale",
            "L3 CT2D (2x2 transpose conv, in=64->32 p9 / 32->16 p11): 4 phase 1x1 convs over the full input grid, out[2y+py,2x+px,f] = sum_c q_fnb[y,x,c]*W[f,c,py,px]*(fnbOutputScale*w_scale) + bias[f] + skip[2y+py,2x+px,f]*skip_scale",
            "then " + out_desc + " RNE clamp int8; interleave the 4 phases into [2H2,2W2,F]",
        ]
        opd["stages"] = [
            {"step": "FNB_L0_partial_conv", "op": "partial_conv", "status": "partial", "gaps": ["G_grouped_partial_conv_concat"]},
            {"step": "FNB_L1_relu", "op": "stock_conv_i8_sdp", "relu": True, "status": "partial", "gaps": ["G_relu_clamp_i8"]},
            {"step": "FNB_L2_residual", "op": "stock_conv_i8_sdp", "residual": True, "status": "partial", "gaps": ["G_residual_add_epilogue"]},
            {"step": "CT2D_phases", "op": "conv2d_transpose_phases", "phases": [[0, 0], [0, 1], [1, 0], [1, 1]], "in": p["layers"][3]["in_channels"], "out": p["layers"][3]["out_channels"], "status": "gap", "gaps": ["G_ct2d_int32_interleave"]},
            {"step": "skip_epilogue_quant", "op": "skip_add_scale_quant", "skip": "pass input role=skip int8 at skip_scale", "status": "gap", "gaps": ["G_residual_add_epilogue", "G_ct2d_int32_interleave"] + (["G_grouped_output_quant"] if is_grouped_out else [])},
            {"step": "phase_interleave", "op": "gather_interleave", "status": "existing_via_gather", "note": "K<=64 chunked gather verified full-res in task-3", "gaps": []},
        ]
        opd["exact_stock"] = {
            "feasible": False,
            "reason": "FNB body gaps plus CT2D needs int32 4-phase 1x1 accum, skip add before quant, output grouped/single quant, and phase interleave; stock transpose conv/stride2 absent and stock i8 conv SDP would quantize each phase before skip/epilogue",
            "gaps": ["G_grouped_partial_conv_concat", "G_relu_clamp_i8", "G_residual_add_epilogue", "G_ct2d_int32_interleave", "G_grouped_output_quant" if is_grouped_out else "G_dense_quant_f16_i8"],
        }
        opd["approx_f16"] = {
            "feasible": True,
            "pipeline": "FNB body i8 exact on approximate upstream; CT2D: dense cvt q_fnb i8->f16 + 4x f16 1x1 phase conv (C64->OC32 p9, C32->OC16 p11; dequant weights f16(W_i8*w_scale)) -> f16 phases -> gather interleave -> f16 skip/bias/scale epilogue -> dense f16->i8 quant (p9 per-half, p11 single)",
            "gaps": ["G_dense_cvt_i8_f16", "G_dense_f16_epilogue", "G_dense_quant_f16_i8", "G_interleave_gather", "G_grouped_partial_conv_concat", "G_relu_clamp_i8", "G_residual_add_epilogue"] + (["G_grouped_output_quant"] if is_grouped_out else []),
        }
    elif op == "convnext_block_ct2d":
        opd["kind"] = "convnext_block_plus_ct2d_f16_out"
        opd["equivalent"] = [
            "CNB body = L0 3x3 + L1 1x1 expand + ReLU + L2 1x1 contract + residual -> q at cnbOutputScale=0.12926477193832397",
            "L3 CT2D 2x2 transpose conv in=16->out=8: 4 phase 1x1 convs over full input grid; ct_scale = cnbOutputScale*w3_scale",
            "original two-step output: a16=f16(acc_f32*ct_scale); out=f16(a16 + bias_f16); interleave phases -> f16 [2H2,2W2,8]",
        ]
        opd["stages"] = [
            {"step": "CNB_L0_conv3x3", "op": "stock_conv_i8_sdp", "status": "existing"},
            {"step": "CNB_L1_relu", "op": "stock_conv_i8_sdp", "relu": True, "status": "partial", "gaps": ["G_relu_clamp_i8"]},
            {"step": "CNB_L2_residual", "op": "stock_conv_i8_sdp", "residual": True, "status": "partial", "gaps": ["G_residual_add_epilogue"]},
            {"step": "CT2D_phases", "op": "conv2d_transpose_phases", "phases": [[0, 0], [0, 1], [1, 0], [1, 1]], "in": 16, "out": 8, "status": "gap", "gaps": ["G_ct2d_int32_interleave"]},
            {"step": "f16_epilogue", "op": "two_step_f16_scale_bias", "ct_scale": "cnbOutputScale*w3_scale", "bias": "p13_ct2d_bias.bin f16[8]", "status": "partial", "gaps": ["G_dense_f16_epilogue", "G_ct2d_int32_interleave"]},
            {"step": "phase_interleave", "op": "gather_interleave", "status": "existing_via_gather", "gaps": []},
        ]
        opd["exact_stock"] = {
            "feasible": False,
            "reason": "CNB body gaps + CT2D no stock transpose/stride; exact needs int32 phase accum then two-step f16 epilogue and interleave; stock f16 conv has no SDP and quantizes/stores f16 per phase before epilogue",
            "gaps": ["G_relu_clamp_i8", "G_residual_add_epilogue", "G_ct2d_int32_interleave", "G_dense_f16_epilogue"],
        }
        opd["approx_f16"] = {
            "feasible": True,
            "pipeline": "CNB body i8 exact on approximate upstream; L3 dense cvt q i8->f16 + 4x f16 1x1 phase conv (C16->OC8, f16 weights) -> f16 phases -> gather interleave -> two-step f16 epilogue a16=f16(acc16*ct_scale), out=f16(a16+bias16)",
            "gaps": ["G_dense_cvt_i8_f16", "G_dense_f16_epilogue", "G_interleave_gather", "G_relu_clamp_i8", "G_residual_add_epilogue"],
        }
    elif op == "convnext_block" and i == 12:
        raise AssertionError("unreachable")
    else:
        raise AssertionError("unhandled pass %d op %s" % (i, op))
    return opd


def build_manifest(model, base, verify_manifest=True):
    passes = model["passes"]
    assert len(passes) == 14, len(passes)
    wfiles = model.get("weights_manifest", [])
    wcheck = {"files": len(wfiles), "bytes_match": 0, "bytes_mismatch": [], "sha256_match": 0,
              "sha256_mismatch": [], "missing": []}
    for wf in wfiles:
        path = os.path.join(base, "weights", wf["file"])
        if not os.path.exists(path):
            wcheck["missing"].append(wf["file"])
            continue
        sz = os.path.getsize(path)
        if sz == int(wf.get("bytes", -1)):
            wcheck["bytes_match"] += 1
        else:
            wcheck["bytes_mismatch"].append({"file": wf["file"], "got": sz, "expected": wf.get("bytes")})
        if wf.get("sha256"):
            h = hashlib.sha256(open(path, "rb").read()).hexdigest()
            if h == wf["sha256"]:
                wcheck["sha256_match"] += 1
            else:
                wcheck["sha256_mismatch"].append({"file": wf["file"], "got": h, "expected": wf["sha256"]})
    out = {
        "schema": "xmnpu-fsr402-manifest/1",
        "model": {
            "name": model.get("model"),
            "variant": model.get("model_variant"),
            "resolution": model.get("resolution"),
            "source": model.get("source"),
            "scalar_pipeline": "NHWC logical (W,H,C), C-contiguous storage [W,H,storage_C] except f16 p0 input storage [W,H,8]; int8 symmetric zp=0",
            "model_json": "tools/fsr4/model.json",
            "offline_reference": "tools/fsr4/fsr4_ref.py",
            "layer_decomposition_note": "fsr4_ref.run_model reproduces tools/fsr4/tests/*.npz bit-exactly for all 14 passes",
        },
        "weights_verification": wcheck,
        "existing_primitives": EXISTING_PRIMITIVES,
        "gaps": {k: dict(v, id=k) for k, v in GAPS.items()},
        "staged_plan": [
            {"stage": 0, "name": "offline_phase_math", "status": "done",
             "content": "tools/xmnpu_fsr402_stride2.py verifies p0/p3/p6 4-phase sums and p9/p11/p13 CT2D phase/transpose equivalence against NPZ; tools/xmnpu_fsr402_approx.py quantifies stock-f16-approx error"},
            {"stage": 1, "name": "minimal_pass0_e2e", "status": "next",
             "passes": [0], "gaps": ["G_dense_quant_f16_i8"],
             "content": "finish kc-asm dense f16->i8 quant (bias+scale); p0 already runs on device with host quant (129/10240 1-LSB); add dense quant to write p0 i8 output fully on device"},
            {"stage": 2, "name": "special_passes_approx", "status": "planned",
             "passes": [3, 6, 9, 11, 13], "gaps": ["G_dense_cvt_i8_f16", "G_dense_quant_f16_i8", "G_dense_f16_epilogue"],
             "content": "dense i8->f16 + f16 phase conv + tile_add_f16 + chunked gather interleave + dense f16 epilogue; p3/p6 need grouped half-scale quant; p13 f16 output"},
            {"stage": 3, "name": "full_chain_body_ops", "status": "planned",
             "passes": [1, 2, 4, 5, 7, 8, 10, 12],
             "gaps": ["G_grouped_partial_conv_concat", "G_relu_clamp_i8", "G_residual_add_epilogue", "G_grouped_output_quant"],
             "content": "partial conv concat + ReLU clamp + residual/grouped-quant epilogues; then full 14-pass approximate chain can run with stock f16 conv path"},
            {"stage": 4, "name": "exact_custom_kernels", "status": "planned",
             "passes": [0, 3, 6, 9, 11, 13],
             "gaps": ["G_stride2_conv_exact", "G_ct2d_int32_interleave", "G_f32_acc_conv"],
             "content": "f32/int32 accumulated stride2/CT2D kernels (self-developed or phased int32 sum) if approximation error (PSNR ~47.9 dB, maxabs ~1.33 at 64x40) is not acceptable"},
        ],
        "passes": [],
    }
    for p in passes:
        i = p["pass_index"]
        out_meta = p["output"]
        scales = _scale_ranges_for_output(p)
        rec = {
            "pass": i,
            "role": p.get("role"),
            "name": p.get("name"),
            "op": p.get("op"),
            "kernel": p.get("kernel"),
            "op_api": p.get("op_api"),
            "hlsl_pass_start_line": p.get("hlsl_pass_start_line"),
            "source_op_comment": p.get("source_op_comment"),
            "inputs": [],
            "output": {
                "tensor": out_meta["tensor"],
                "dtype": out_meta["dtype"],
                "quantized": out_meta.get("quantized"),
                "scale": out_meta.get("scale"),
                "scale_ranges": scales,
                "logical_whc": out_meta["logical_whc"],
                "shape_chw": out_meta.get("shape_chw"),
                "storage": out_meta.get("storage"),
                "byte_strides": out_meta.get("byte_strides"),
                "raw_bytes": out_meta.get("raw_bytes"),
                "storage_kind": out_meta.get("storage_kind"),
            },
            "scalars": p.get("scalars", {}),
            "weights": [
                {k: w.get(k) for k in ("name", "file", "role", "dtype", "quantized", "scale",
                                        "logical", "storage", "byte_strides", "raw_axes", "bytes",
                                        "sha256") if k in w}
                for w in (p.get("weights", {}).values() if isinstance(p.get("weights", {}), dict)
                          else p.get("weights", []))
            ],
            "layers": [_summ_layer(i, j, l) for j, l in enumerate(p.get("layers", []))],
        }
        for inp in p.get("inputs", []):
            rec["inputs"].append({
                "role": inp.get("role", "input"),
                "tensor": inp.get("tensor"),
                "producer": inp.get("producer"),
                "dtype": inp.get("dtype"),
                "quantized": inp.get("quantized"),
                "scale": inp.get("scale"),
                "scale_ranges": _scale_ranges_for_input(inp, passes),
                "logical_whc": inp.get("logical_whc"),
                "shape_chw": [inp["logical_whc"][2], inp["logical_whc"][1], inp["logical_whc"][0]] if inp.get("logical_whc") else None,
                "storage": inp.get("storage"),
                "byte_strides": inp.get("byte_strides"),
                "storage_kind": inp.get("storage_kind"),
            })
        dec = _decompose(p, passes)
        rec["decomposition"] = dec
        rec["route"] = {
            "recommended": ("stock_f16_phase_approx" if i in (0, 3, 6, 9, 11, 13)
                            else "stock_i8_exact_body_plus_missing_epilogues"),
            "exact_stock_feasible": dec["exact_stock"]["feasible"],
            "exact_gaps": dec["exact_stock"]["gaps"],
            "approx_stock_feasible": dec["approx_f16"]["feasible"],
            "approx_gaps": dec["approx_f16"]["gaps"],
            "approx_note": dec["approx_f16"].get("pipeline"),
        }
        out["passes"].append(rec)
    # Consistency checks
    assert [r["pass"] for r in out["passes"]] == list(range(14))
    for r in out["passes"]:
        assert r["inputs"], "pass %d has no inputs" % r["pass"]
        assert r["layers"] or r["op"], "pass %d empty" % r["pass"]
    out["route_summary"] = {
        "stock_f16_approx_passes": [0, 3, 6, 9, 11, 13],
        "unchanged_i8_body_passes": [1, 2, 4, 5, 7, 8, 10, 12],
        "all_stock_exact_feasible": False,
        "note": "exact route needs custom stride2 int32/f32 and CT2D epilogue kernels; approximate route replaces only the 6 dense stride2/transpose layers with stock f16 1x1 phase convs + f16 tree sum + gather interleave + dense epilogue; 8 body passes remain exact i8 (modulo missing ReLU/residual/group-quant/concat kernels)",
    }
    return out


def verify_reference(model, base, npz_paths):
    verify = []
    for path in npz_paths:
        if not os.path.exists(path):
            verify.append({"npz": path, "exists": False})
            continue
        z = np.load(path)
        x = z["input"].astype(np.float16)
        results, scales, _ = R.run_model(model, base, x, verbose=False)
        rec = {
            "npz": os.path.relpath(path, WS),
            "shape_whc": [int(x.shape[1]), int(x.shape[0]), int(x.shape[2])],
            "passes": [],
            "all_bits_exact": True,
        }
        for i in range(len(model["passes"])):
            got = results[i]
            ref = z["pass%02d" % i]
            if got.dtype.kind == "f":
                same = np.array_equal(got.view(np.uint16), ref.view(np.uint16))
                diff = np.abs(got.astype(np.float32) - ref.astype(np.float32))
                mis = int(np.count_nonzero(got.view(np.uint16) != ref.view(np.uint16)))
                mx = float(np.max(diff)) if diff.size else 0.0
                rec["passes"].append({"pass": i, "dtype": str(got.dtype), "bit_exact": bool(same),
                                      "bit_mismatch": mis, "max_abs": mx})
            else:
                d = got.astype(np.int32) - ref.astype(np.int32)
                mis = int(np.count_nonzero(d))
                mx = int(np.max(np.abs(d))) if d.size else 0
                same = mis == 0
                rec["passes"].append({"pass": i, "dtype": str(got.dtype), "bit_exact": bool(same),
                                      "mismatch": mis, "total": int(d.size), "max_abs": mx})
            sc_ref = z.get("pass%02d_scales" % i)
            if sc_ref is not None and scales[i] is not None:
                got_sc = np.asarray(scales[i], dtype=np.float32)
                sc_ok = bool(np.array_equal(got_sc, sc_ref.astype(np.float32)))
                rec["passes"][-1]["scales_match_npz"] = sc_ok
                if i == 13:
                    rec["passes"][-1]["output_exact"] = bool(same)
            rec["all_bits_exact"] = rec["all_bits_exact"] and same
        verify.append(rec)
    return verify


def summarize_accuracy(path):
    """Condense tools/xmnpu_fsr402_approx results JSON for embedding."""
    if not path or not os.path.exists(path):
        return None
    d = json.load(open(path))
    out = {
        "results_file": os.path.relpath(path, WS),
        "schema": d.get("schema"),
        "definitions": d.get("definitions"),
        "sizes": {},
    }

    def norm(met):
        if not isinstance(met, dict):
            return met
        m = dict(met)
        if "pct" not in m:
            if "value_mismatch_pct" in m:
                m["pct"] = m["value_mismatch_pct"]
            elif "mismatch_pct" in m:
                m["pct"] = m["mismatch_pct"]
        if "mismatch" not in m and "value_mismatch" in m:
            m["mismatch"] = m["value_mismatch"]
        if "total" not in m and "elements" in m:
            m["total"] = m["elements"]
        if "maxerr" not in m:
            m["maxerr"] = m.get("max_abs", m.get("max_abs_lsb"))
        if "mae" not in m and "mae_lsb" in m:
            m["mae"] = m["mae_lsb"]
        if "pixel_pct" not in m and "pixel_mismatch_pct" in m:
            m["pixel_pct"] = m["pixel_mismatch_pct"]
        return m

    for size, sd in d.get("sizes", {}).items():
        ss = {
            "exact_verification": sd.get("exact_verification"),
            "exact_final_peak": sd.get("exact_final_peak"),
            "passes": {},
            "chain_variants": {},
            "attribution": sd.get("chain", {}).get(
                "primary", {}).get("attribution", sd.get("chain", {}).get("attribution")),
            "wrong_route": sd.get("wrong_route"),
        }
        for pk, pd in sd.get("passes", {}).items():
            if not isinstance(pd, dict):
                continue
            if "isolated" in pd and isinstance(pd["isolated"], dict):
                iso = pd["isolated"]
            else:
                iso = {k: v for k, v in pd.items() if isinstance(v, dict)}
            ss["passes"][pk] = {"isolated": {mode: norm(met) for mode, met in iso.items()}}
        for vn, vd in sd.get("chain", {}).items():
            if vn in ("attribution",):
                continue
            if not isinstance(vd, dict):
                continue
            fin = vd.get("final", {})
            ss["chain_variants"][vn] = {
                "final": norm(fin),
                "passes": {k: norm(v) for k, v in vd.get("passes", {}).items()},
            }
        out["sizes"][size] = ss
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default=MODEL_PATH)
    ap.add_argument("--base", default=BASE)
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--npz", action="append", default=None, help="reference npz (repeatable); default two standard files")
    ap.add_argument("--results", default=None, help="optional approx results JSON to embed summary")
    ap.add_argument("--no-verify", action="store_true")
    args = ap.parse_args(argv)
    model = json.load(open(args.model))
    manifest = build_manifest(model, args.base)
    npzs = args.npz if args.npz else [p for p in DEFAULT_NPZ if os.path.exists(p)]
    if not args.no_verify and npzs:
        manifest["reference_verification"] = verify_reference(model, args.base, npzs)
        for v in manifest["reference_verification"]:
            if v.get("exists"):
                print("verify %s: all_bits_exact=%s passes=%d" % (
                    v["npz"], v["all_bits_exact"], len(v["passes"])))
                for pr in v["passes"]:
                    if not pr["bit_exact"]:
                        print("  MISMATCH pass %s %s" % (pr["pass"], pr))
    else:
        manifest["reference_verification"] = []
    manifest["weight_verification_ok"] = not any(
        manifest["weights_verification"][k] for k in ("bytes_mismatch", "sha256_mismatch", "missing"))
    if args.results:
        manifest["accuracy_summary"] = summarize_accuracy(args.results)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(manifest, f, indent=1, ensure_ascii=False)
    print("wrote %s (%d bytes)" % (args.out, os.path.getsize(args.out)))
    print("passes:", len(manifest["passes"]),
          "gaps:", len(manifest["gaps"]),
          "weights_ok:", manifest["weight_verification_ok"])
    for p in manifest["passes"]:
        print("  p%02d %-32s %-16s -> %-15s %-12s in=%s out=%s" % (
            p["pass"], p["op"], "/".join(str(x) for x in p["output"]["logical_whc"]),
            p["output"]["dtype"], p["output"]["scale_ranges"]["mode"],
            len(p["inputs"]), len(p["weights"])))


if __name__ == "__main__":
    main()
