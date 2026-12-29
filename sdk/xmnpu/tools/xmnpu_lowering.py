"""xmnpu_lowering.py — P1 generic lowering: Graph IR v2 -> legacy xkg graph IR.

The ONNX importer (``xmnpu_onnx_importer``) produces Graph IR v2 whose logical
tensors are normally **NCHW** (rank-4) or **NC** (rank-2) float tensors with a
logical dtype (f32/f16/f64); rank-3 **NLC** tensors and explicit **NHWC**
rank-4 logical views are supported by the P1 paths that accept them explicitly
(e.g. Softmax axis=2 / NHWC last axis, Reduce axis=1).  The legacy device graph compiler
(``xmnpu_graph_compiler``) knows a small set of primitive nodes (conv, gather,
tile_*, copy2d, ...) and expects tensors in **NHWC** with the channel dimension
padded to a multiple of 16 (``Cp = align16(C)``), f16 little-endian bytes.

This module bridges the two:

* ``lower_graph(graph, precision="f16") -> LoweringResult`` lowers every op of
  the supported P1 generic subset (see ``LOWERING_OPS`` / ``lowering_supported_ops()``)
  into a legacy IR dict accepted by
  ``xmnpu_graph_compiler.compile_graph`` / ``interpret``.
* Graph input tensors become physical ``[N,H,W,Cp]`` f16 buffers (declared
  ``init="in"``); the *host* is responsible for the NCHW f32 <-> NHWC f16
  boundary conversion (see ``io_layout`` in the result / ``xmnpu_compile``).
* Rank-2 tensors (e.g. MatMul/MatAdd outputs ``[N,C]``) use physical layout
  ``[N,Cp]`` (row stride Cp) = the same memory as ``[N,1,1,Cp]``.

Lowering strategies (all deterministic):

* ``BatchNormalization`` is folded into its neighbouring ``Conv`` weights
  (post-conv BN: scale/shift output channels; pre-conv BN: scale input channels
  and add ``sum(W*shift)`` to the conv bias).  A standalone BN is lowered with
  tile_mul/tile_add broadcasts (rank-4 NCHW) or the same f32 affine on the
  lifted NHWC buffer for rank-3 NCL [N,C,L] (1-D, H=1).
* ``InstanceNormalization`` is lowered with ``xmnpu_ops.instance_norm_f16``
  (f32 per-(n,c) mean/var over the spatial dims, piecewise rsqrt, constant f16
  scale/B zero-padded to Cp, single f16 output conversion; epsilon must be
  finite and > 0): rank-4 NCHW [N,C,H,W] and rank-3 NCL [N,C,L] (1-D: H=1,
  W=L on the lifted NHWC buffer, so the per-(n,c) reduction over H*W=L is the
  1-D reduction over L).  scale/B are constant rank-1 [C]; runtime 1-D
  scale/bias inputs are not staged by P1 lowering.
* Constant operands are broadcast with small hex constants + ``copy2d`` row
  replication (never full-size hex for bias/scalar broadcasts).
* ``Add/Sub/Mul/Relu/Clip/LeakyRelu`` map to ``tile_*_f16`` ops, length =
  physical element count.  ``HardSigmoid``/``HardSwish`` use f32 dense/tile
  primitives for rank-4 (NCHW or NHWC logical) / rank-3 (NLC) / rank-2 (NC)
  buffers, then a single f16 output conversion; padded channels stay zero.
* ``Conv`` uses stock ``conv`` nodes when the stock kernel's smem limit
  ``p5+p6+p7 < 512 KiB`` is respected, else a row-band split fallback (halo
  rows copied via copy2d), else one ``xmnpu_convgen.lower_conv`` call when
  available (convgen transparently emits OC chunks / row bands / stride /
  dilation / group kernels; lowering does not chunk OC itself).
* ``MatMul``/``Gemm`` (2-D) with a flatten view of a conv/pool feature map is
  fused into a full-window conv (1x1 output) with transposed/reordered weights;
  after a GlobalAveragePool it becomes the fallback GAP pool followed by a
  1x1 conv; oversized weights fall back to one ``xmnpu_convgen.lower_gemm``
  call (full N, transparent chunking).
* ``MaxPool``/``AveragePool``/``GlobalAveragePool`` use ``xmnpu_asm_pool``
  nodes when that module is present, otherwise a gather + tile_max/tile_add
  fallback (AvgPool accumulates in f16; documented limitation).
* ``GlobalMaxPool`` (rank-4 NCHW and rank-3 NCL, f16) reuses the ReduceMax
  spatial-reduction primitive (``xmnpu_ops.reduce_f16`` mode="max", outer=N,
  D=H*W (rank-4) or D=L (rank-3 NCL), inner=Cp) — the same expansion as
  ReduceMax axes={2,3} keepdims=1; no new kernel/ABI.  rank-5 3-D global
  pooling, plain rank-3 NLC buffers and NHWC logical views fail closed.
* ``Reshape/Flatten/Squeeze/Unsqueeze`` create symbolic views: flattening to
  GEMM is handled at the GEMM; NCHW->6D reshape + transpose [0,1,4,2,5,3] +
  reshape to ``[N,C_out,H*r,W*r]`` is recognised as pixel shuffle and lowered
  via ``xmnpu_layout_ops.pixel_shuffle_nhwc`` when available, else a gather +
  copy2d fallback.  Rank-4 permutations that preserve the logical channel on
  physical axis 3 (NCHW input with p[1]==1, NCHW->NHWC p[3]==1, NHWC->NCHW
  p[1]==3, NHWC->NHWC p[3]==3) and rank-3 NLC permutations with p[2]==2 are
  lowered via ``xmnpu_layout_ops.transpose`` on the channel-last buffer;
  NHWC<->NCHW [0,3,1,2]/[0,2,3,1] view pairs remain zero-copy.  Other
  transposes raise ``E_LOWERING``.
* ``Cast`` between f16 and f32 is an alias: P1 internal compute is always f16
  and Cast preserves shape, so no node is emitted.  Casts involving f64,
  float8, integer or bool sources/targets still raise ``E_LOWERING``.
* ``Concat`` (channel axis) uses ``xmnpu_layout_ops.layout_channel_concat``
  when available, else copy2d channel segments (dst zero-init).

Introspection: ``LOWERING_OPS`` / ``lowering_ops()`` describe every op handled
by this module, and ``probe_lowering(graph)`` dry-runs the P1 path and returns
a machine-readable feasibility report (supported / ir_ops / legacy_op_counts /
error+diagnostics) without touching the legacy graph compiler or device.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from xmnpu_ir import (
    Diagnostic,
    Graph,
    Node,
    Value,
    XmnpuError,
    bytes_to_array,
    canonical_dtype,
    numel_of,
    numpy_dtype,
)

try:  # optional P1 collaborators
    import xmnpu_convgen as CGEN  # type: ignore
except Exception:  # pragma: no cover - optional dependency
    CGEN = None
try:
    import xmnpu_layout_ops as LO  # type: ignore
except Exception:  # pragma: no cover - optional dependency
    LO = None
try:
    import xmnpu_kernels_pool as POOL  # type: ignore
except Exception:  # pragma: no cover - optional dependency
    POOL = None
try:
    import xmnpu_ops as XOPS  # type: ignore
except Exception:  # pragma: no cover - optional dependency
    XOPS = None

PAD_ALIGN = 16
# stock gatherHalfTmaSt functional hard limit is K <= 64 (block=[32,K,1],
# 32*K <= 2048 threads): K=16/32/64 device PASS, K=65/128 FAIL with rc=8
# StreamSync=10 (notes/xmnpu-fsr402-port.md:23, notes/xmnpu-gather-raw.md,
# notes/xmnpu-stride2-ct2d-design.md:169) and xmnpu_kernels_pool.MAX_GATHER_K
# is 64.  The ABI resource quota (32*K <= 4096, 9*K <= 1024 -> K <= 113) is
# necessary but NOT sufficient; an earlier K=112 here made tinyyolov2's large
# MaxPool fallback emit 1928 gather nodes with block=32,112,1 and hang
# (tinyyolov2 25dc0034 device segment0 StreamSync=10 / rc=8).  Keep K <= 64
# so every fallback gather stays inside the verified stock envelope.
_POOL_GATHER_K_MAX = 64
# Explicit copy2d calls generated by one strided Slice are capped so a large
# N*length selection cannot explode compile time / plan size.  This mirrors
# xmnpu_layout_ops.MAX_TRANSPOSE_NODES; it counts generated calls, not the
# row-band expansion inside copy2d.
_MAX_STRIDED_SLICE_COPIES = 4096
F16 = np.float16
_CONVTRANSPOSE_HINT = (
    "P1 ConvTranspose supports general stride>=1 and output_padding (0 <= op < max(stride,dilation)), "
    "ONNX auto_pad SAME_* (resolved by the importer to pads; direct IR requires NOTSET), "
    "rank-4 NCHW N>=1 f16 compute (N>1 via per-batch decomposition) and rank-3 NCL N>=1 "
    "(ConvTranspose1d, lifted H=1 into the 2-D path; N>1 via per-batch decomposition) with constant weights/bias; "
    "equivalent Conv pads must be >= 0. "
    "Strided transpose is lowered by exact zero-insertion upsampling plus equivalent Conv."
)
STRUCTURAL = {
    "Reshape", "Flatten", "Squeeze", "Unsqueeze", "Identity", "Dropout",
    "Constant", "Shape",
}
ELEMENTWISE = {"Add": "add", "Sub": "sub", "Mul": "mul", "Max": "max", "Min": "min"}

#: op -> P1 lowering strategy/category description (for diagnostics, reports
#: and coverage gap audits).  Kept in sync with ``Lowerer.lower``.
LOWERING_OPS: Dict[str, Dict[str, str]] = {
    "Identity": {"category": "structural", "strategy": "alias (no node emitted)"},
    "Dropout": {"category": "structural", "strategy": "alias (inference: identity; optional mask = all ones)"},
    "Cast": {"category": "type", "strategy": "float f16<->f32 alias (internal compute always f16, shape preserved); other source/target dtypes E_LOWERING"},
    "Reshape": {"category": "structural", "strategy": "symbolic view (may fuse with GEMM/transpose/pixel-shuffle)"},
    "Flatten": {"category": "structural", "strategy": "symbolic view (may fuse with GEMM)"},
    "Squeeze": {"category": "structural", "strategy": "symbolic view"},
    "Unsqueeze": {"category": "structural", "strategy": "symbolic view"},
    "Constant": {"category": "structural", "strategy": "folded by importer; materialized only if kept"},
    "Shape": {"category": "structural", "strategy": "folded by importer into int constants"},
    "Concat": {"category": "layout", "strategy": "copy2d segments: rank4 axes 0..3, rank3 axes 0..2, rank2 axes 0/1 (NCHW/non-NHWC; channel padding aligned)"},
    "Softmax": {"category": "elementwise", "strategy": "xmnpu_ops.softmax_f16 (rank2/rank3 last axis, rank4 NCHW axis=1 or NHWC logical last axis=3/-1; f32 max/exp/sum, f16 out)"},
    "Exp": {"category": "elementwise", "strategy": "xmnpu_ops.tile_exp_f16 (f32 range-reduced Taylor exp, f16 out)"},
    "ReduceMean": {"category": "reduce", "strategy": "xmnpu_ops.reduce_f16 mean over spatial axes [2,3] (keepdims 0/1), single axis {2}/{3} (keepdims=1), batch sets rank-4 {0}/{0,2}/{0,2,3} (keepdims=1), rank-3 NLC axis 1 (keepdims 0/1), rank-3 NCL length axis {2} (keepdims 0/1), rank-3 {0} (keepdims 0/1)/{0,1} (keepdims=1), or rank-2 NC axis 0 (keepdims=1); f32 accumulation"},
    "ReduceSum": {"category": "reduce", "strategy": "xmnpu_ops.reduce_f16 sum over spatial axes [2,3] (keepdims 0/1), single axis {2}/{3} (keepdims=1), batch sets rank-4 {0}/{0,2}/{0,2,3} (keepdims=1), rank-3 NLC axis 1 (keepdims 0/1), rank-3 NCL length axis {2} (keepdims 0/1), rank-3 {0} (keepdims 0/1)/{0,1} (keepdims=1), or rank-2 NC axis 0 (keepdims=1); f32 accumulation"},
    "ReduceMax": {"category": "reduce", "strategy": "xmnpu_ops.reduce_f16 max over spatial axes [2,3] (keepdims 0/1), single axis {2}/{3} (keepdims=1), batch sets rank-4 {0}/{0,2}/{0,2,3} (keepdims=1), rank-3 NLC axis 1 (keepdims 0/1), rank-3 NCL length axis {2} (keepdims 0/1), rank-3 {0} (keepdims 0/1)/{0,1} (keepdims=1), or rank-2 NC axis 0 (keepdims=1); f16 max"},
    "ReduceMin": {"category": "reduce", "strategy": "xmnpu_ops.reduce_f16 min over spatial axes [2,3] (keepdims 0/1), single axis {2}/{3} (keepdims=1), batch sets rank-4 {0}/{0,2}/{0,2,3} (keepdims=1), rank-3 NLC axis 1 (keepdims 0/1), rank-3 NCL length axis {2} (keepdims 0/1), rank-3 {0} (keepdims 0/1)/{0,1} (keepdims=1), or rank-2 NC axis 0 (keepdims=1); f16 min"},
    "ReduceProd": {"category": "reduce", "strategy": "xmnpu_ops.reduce_f16 product over spatial axes [2,3] (keepdims 0/1), single axis {2}/{3} (keepdims=1), batch sets rank-4 {0}/{0,2}/{0,2,3} (keepdims=1), rank-3 NLC axis 1 (keepdims 0/1), rank-3 NCL length axis {2} (keepdims 0/1), rank-3 {0} (keepdims 0/1)/{0,1} (keepdims=1), or rank-2 NC axis 0 (keepdims=1); f32 multiplication"},
    "InstanceNormalization": {"category": "normalization", "strategy": "xmnpu_ops.instance_norm_f16 (f32 mean/var over H*W, constant f16 scale/bias, f16 out; epsilon>0; rank-4 NCHW and rank-3 NCL [N,C,L] H=1/W=L on the lifted NHWC buffer)"},
    "LRN": {"category": "normalization", "strategy": "xmnpu_ops.lrn_f16 (channel window size/alpha/beta/bias, f32, f16 out)"},
    "Split": {"category": "layout", "strategy": "copy2d split: rank4 axes 0..3 (channel/row/batch), rank3 axes 0..2, rank2 axes 0/1"},
    "Slice": {"category": "layout", "strategy": "single-axis copy2d slice (rank-4 N/H/W and rank-3 N/L/rank-2 N support positive step via strided copy2d; channel axis step must be 1; W step=1 copy=length*Cp; explicit strided copy2d calls capped at 4096)"},
    "Gather": {"category": "gather", "strategy": "stock gather axis=0 (constant idx_hex, runtime int32 index input, or runtime int64 index input low-word copy2d->int32; f32/f16 tables compute f16, raw i8/u8 tables keep integer dtype, K<=64)"},
    "Pad": {"category": "layout", "strategy": "rank-2 NC/rank-3 NLC/rank-4 NCHW; constant 0 pads all dims via zero-init buffer + copy2d (rank-4 spatial fast path/channel-pad shifted pixel copy, N*H<=4096; rank-3 N/L/channel pads; rank-2 N/C pads); reflect rank-4 spatial H/W only (xmnpu_ops.pad_reflect)"},
    "Resize": {"category": "layout", "strategy": "xmnpu_ops.resize_nearest (nearest, asymmetric, floor)"},
    "Concat": {"category": "layout", "strategy": "copy2d segments: rank4 axes 0..3, rank3 axes 0..2, rank2 axes 0/1 (NCHW/non-NHWC; channel padding aligned)"},
    "Transpose": {"category": "layout", "strategy": "NHWC<->NCHW [0,2,3,1]/[0,3,1,2] zero-copy view; channel-last permutations via xmnpu_layout_ops.transpose: rank4 NCHW p[1]==1, NCHW->NHWC p[3]==1, NHWC->NCHW p[1]==3, NHWC->NHWC p[3]==3, rank3 NLC p[2]==2; pixel-shuffle pattern via xmnpu_layout_ops.pixel_shuffle_nhwc else gather+copy2d; other permutations E_LOWERING"},
    "Reshape": {"category": "structural", "strategy": "symbolic view (rank3 NLC<->rank2, NHWC4<->NLC, GEMM flatten, pixel-shuffle)"},
    "Flatten": {"category": "structural", "strategy": "symbolic view (rank3 NLC -> rank2 rows, GEMM flatten)"},
    "BatchNormalization": {"category": "fold", "strategy": "folded into adjacent Conv weights/bias (post- or pre-conv); standalone f32 affine tile_mul/tile_add (rank-4 NCHW or rank-3 NCL [N,C,L] on lifted NHWC [N,1,L,Cp])"},
    "Add": {"category": "elementwise", "strategy": "tile_add_f16 (broadcast via hex/copy2d materialization)"},
    "Sub": {"category": "elementwise", "strategy": "tile_sub_f16"},
    "Mul": {"category": "elementwise", "strategy": "tile_mul_f16"},
    "Max": {"category": "elementwise", "strategy": "tile_max_f16 (n>=2 inputs, left-folded; broadcast via hex/copy2d materialization)"},
    "Min": {"category": "elementwise", "strategy": "tile_min_f16 (n>=2 inputs, left-folded; broadcast via hex/copy2d materialization)"},
    "Neg": {"category": "elementwise", "strategy": "tile_mul_f16(x, -1) (f16); rank4 NCHW/NHWC, rank3 NLC, rank2 NC; binary TileBackend hook + legacy fallback"},
    "Abs": {"category": "elementwise", "strategy": "tile_max_f16(x, tile_mul_f16(x, -1)) + tile_add_f16(0) (f16, canonical +0); rank4 NCHW/NHWC, rank3 NLC, rank2 NC; binary TileBackend hook + legacy fallback"},
    "Div": {"category": "elementwise", "strategy": "const denom: dense_f16_f32 + tile_mul_f32(1/c) + dense_f32_f16; non-const/broadcast denom (positive): a*rsqrt(clamp(b,1e-6,65504))^2 in f32 (LN var+eps path); assumes positive denominator"},
    "Pow": {"category": "elementwise", "strategy": "const exponent only (0/1/2); y=1, y=x, or y=x*x (f16 tile_mul); other exponents E_LOWERING"},
    "Sqrt": {"category": "elementwise", "strategy": "f32 rsqrt piecewise + Newton: sqrt(x)=x*rsqrt(x). FAIL-CLOSED unless input provably >0 (e.g. ReduceMean(square(x))+positive_const eps for LN). Clamp [1e-6,65504] is numeric guard only for proven-positive values; negative input -> E_LOWERING."},
    "Relu": {"category": "elementwise", "strategy": "tile_max_f16(a, 0); rank4 NCHW/NHWC, rank3 NLC, rank2 NC; optional TileIR hook relu"},
    "LeakyRelu": {"category": "elementwise", "strategy": "tile_max_f16 + tile_mul/tile_add (alpha); rank4 NCHW/NHWC, rank3 NLC, rank2 NC; optional TileIR hook"},
    "HardSigmoid": {"category": "elementwise", "strategy": "f32 affine (masked per-channel alpha/beta on channel pads) + f16 clamp [0,1]; rank4 NCHW/NHWC, rank3 NLC, rank2 NC"},
    "HardSwish": {"category": "elementwise", "strategy": "f32 x*clip(x/6+0.5,0,1) via dense/tile f32; rank4 NCHW/NHWC, rank3 NLC, rank2 NC"},
    "Clip": {"category": "elementwise", "strategy": "tile_max/tile_min_f16 with min/max bounds (zero-copy when both bounds are None); rank4 NCHW/NHWC, rank3 NLC, rank2 NC; optional TileIR hook clip"},
    "MaxPool": {"category": "pool", "strategy": "xmnpu_asm_pool max kernels (NHWC, kernel/stride/pads/ceil_mode validated)"},
    "AveragePool": {"category": "pool", "strategy": "xmnpu_asm_pool avg kernels (count_include_pad=0)"},
    "GlobalAveragePool": {"category": "pool", "strategy": "xmnpu_asm_pool global avg kernel"},
    "GlobalMaxPool": {"category": "pool", "strategy": "xmnpu_ops.reduce_f16 max over H*W / L (rank-4 NCHW and rank-3 NCL f16; same primitive as ReduceMax axes={2,3} keepdims=1; NaN-propagating)"},
    "Conv": {"category": "conv", "strategy": "stock conv (p5+p6+p7<0x80000) -> row-band split copy2d+conv -> xmnpu_convgen.lower_conv (stride/dilation/group/OC chunks transparent)"},
    "ConvTranspose": {"category": "conv", "strategy": "ONNX ConvTranspose stride>=1/output_padding supported via zero-insertion upsampling + spatially flipped dense Conv weights per group [OC,Cin/G,KH,KW] + equivalent pads effK-1-pad_ct (+output_padding) -> existing Conv path (stock/row_split/convgen); rank-4 NCHW N>=1 per-batch (zero-insertion and conv both per batch); rank-3 NCL N>=1 (ConvTranspose1d) lifted H=1 into the same 2-D path, N>1 via per-batch decomposition"},
    "MatMul": {"category": "gemm", "strategy": "xmnpu_convgen.lower_gemm or fused flatten full-window conv / GAP+1x1 conv; 2-D only"},
    "Gemm": {"category": "gemm", "strategy": "same as MatMul (alpha/beta/bias/transB supported; transA=1 via constant-A transpose materialization; flatten view fusion)"},
}


def lowering_ops() -> Dict[str, Dict[str, str]]:
    """Return a copy of the P1 lowering op coverage table."""
    return {op: dict(info) for op, info in LOWERING_OPS.items()}


def lowering_supported_ops() -> List[str]:
    """Sorted list of ONNX op names that P1 lowering handles."""
    return sorted(LOWERING_OPS)


def _align(n: int, a: int = PAD_ALIGN) -> int:
    return (n + a - 1) // a * a


def _err(code: str, msg: str, node: Optional[str] = None,
         op: Optional[str] = None, hint: Optional[str] = None) -> XmnpuError:
    d = Diagnostic(code, msg, node=node, op=op, hint=hint)
    return XmnpuError(code, msg, node=node, op=op, hint=hint, diagnostics=[d])


def _sanitize(name: str) -> str:
    s = re.sub(r"[^A-Za-z0-9_]", "_", str(name))
    return s[:40] if s else "x"


def _attr_bool01(attrs: Dict[str, Any], key: str, node: Node, out: str) -> int:
    """Strict boolean-int attribute read: only False/True/0/1 accepted.

    Anything else (other ints, floats, strings, ...) is a structured
    E_ATTR_VALUE error -- never silently truncated or reinterpreted.
    """
    v = attrs.get(key, 0)
    if isinstance(v, bool):
        return int(v)
    if isinstance(v, int) and v in (0, 1):
        return int(v)
    raise _err("E_ATTR_VALUE",
               "%s %r: attribute %r must be 0 or 1 (boolean int), got %r"
               % (node.op, node.name or out, key, v),
               node=node.name or out, op=node.op)


@dataclass
class LoweringResult:
    """Result of lowering a Graph IR v2 graph to the legacy xkg IR."""

    legacy_ir: Dict[str, Any]
    io_layout: Dict[str, Any]
    stats: Dict[str, Any] = field(default_factory=dict)
    notes: List[str] = field(default_factory=list)
    diagnostics: List[Any] = field(default_factory=list)
    tile_backend: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        legacy_nodes = self.legacy_ir.get("nodes", []) or []
        op_counts: Dict[str, int] = {}
        for n in legacy_nodes:
            op = str(n.get("op", "?"))
            op_counts[op] = op_counts.get(op, 0) + 1
        out = {
            "io_layout": self.io_layout,
            "stats": self.stats,
            "notes": list(self.notes),
            "diagnostics": [d.to_dict() if hasattr(d, "to_dict") else d for d in self.diagnostics],
            "legacy_ir": {
                "inputs": self.legacy_ir.get("inputs", []),
                "outputs": self.legacy_ir.get("outputs", []),
                "node_count": len(legacy_nodes),
                "op_counts": dict(sorted(op_counts.items())),
            },
        }
        if self.tile_backend is not None:
            out["tile_backend"] = self.tile_backend
        return out


class _NeedConvGen(Exception):
    """Internal signal: stock conv path cannot handle this conv."""


class Lowerer:
    def __init__(self, graph: Graph, precision: str = "f16", tile_backend: Any = None,
                 reduce_anyd: Any = "off"):
        if not isinstance(graph, Graph):
            raise _err("E_LOWERING", "lower_graph expects a Graph IR v2 instance")
        p = (precision or "f16").lower()
        if p in ("f16", "fp16", "half"):
            p = "f16"
        elif p not in ("f32",):
            raise _err("E_LOWERING", "unsupported lowering precision %r" % (precision,),
                       hint="P1 lowering supports precision='f16' (f32 is legacy-only)")
        self.graph = graph
        self.precision = p
        self.tile_backend = self._make_tile_backend(tile_backend)
        self.reduce_anyd = self._resolve_reduce_anyd(reduce_anyd)
        self.nodes: List[Dict[str, Any]] = []
        self.ir_inputs: List[Dict[str, Any]] = []
        self.outputs_order: List[str] = []
        self.used_bufs: set = set()
        self.ready: Dict[str, Dict[str, Any]] = {}
        self.views: Dict[str, Dict[str, Any]] = {}
        self.value_alias: Dict[str, str] = {}
        self.skip_nodes: set = set()
        self.conv_pre_bn: Dict[int, Dict[str, Any]] = {}
        self.conv_post_bn: Dict[int, Dict[str, Any]] = {}
        self.bn_standalone: Dict[int, Dict[str, Any]] = {}
        self.const_cache: Dict[str, str] = {}
        self.bcast_cache: Dict[Tuple[str, int, int, int, int], str] = {}
        self.nhwc_inputs: set = set()
        self.stats: Dict[str, int] = {
            "ir_nodes": len(graph.nodes), "emitted_nodes": 0, "skipped_nodes": 0,
            "folded_bn": 0, "conv_stock": 0, "conv_row_split": 0,
            "conv_convgen": 0, "conv_width_pad": 0, "gemm_fused_conv": 0, "pool_node": 0,
            "pool_fallback": 0, "layout_ops": 0, "tile_ops": 0,
            "copy2d_nodes": 0, "gather_nodes": 0, "const_buffers": 0,
            "rank3_inputs": 0, "int_inputs": 0, "int_table_inputs": 0,
            "i64_idx_convert_nodes": 0,
            "softmax_ops": 0, "exp_ops": 0, "reduce_ops": 0, "split_ops": 0,
            "slice_ops": 0, "resize_ops": 0, "pad_ops": 0, "nhwc_inputs": 0,
            "channel_shuffle": 0, "instance_norm_ops": 0, "lrn_ops": 0,
            "tileir_ops": 0, "tileir_nodes": 0, "tileir_fallback": 0,
            "reduce_anyd_ops": 0, "reduce_anyd_nodes": 0, "reduce_anyd_fallback": 0,
        }
        self.notes: List[str] = []
        # Runtime int64 Gather index inputs and the host-side range contract
        # (input name, axis, table D) advertised through io_layout.  The host
        # encoder (xmnpu_e2e_model.encode_input / build_io_contract) rejects
        # values outside [0, D) or with nonzero high 32 bits.
        self.index_constraints: List[Dict[str, Any]] = []
        self.producer: Dict[str, int] = {}
        self.consumers: Dict[str, List[Tuple[int, int]]] = {}
        self._zero_cache: Dict[int, str] = {}
        self._init_state()

    # ------------------------------------------------------------ tile backend
    def _resolve_reduce_anyd(self, spec: Any) -> bool:
        """Resolve ``reduce_anyd`` explicit opt-in (default off).

        Default False keeps the legacy reduce lowering path byte-identical.
        When enabled, a narrow supported ReduceMean/Sum/Max/Min subset may be
        lowered via the P2 ``xmnpu_reduce_anyd`` graph-level composition
        (see notes/xmnpu-p2-codegen-audit.md §3.2). Unsupported shapes/opts
        fall back to the legacy reduce path with a recorded note; an invalid
        option value raises E_LOWERING.
        """
        if spec is None or spec is False:
            return False
        if spec is True:
            return True
        if isinstance(spec, str):
            key = spec.strip().lower()
            if key in ("", "off", "none", "0", "false", "disabled"):
                return False
            if key in ("on", "1", "true", "reduce_anyd", "reduce_anyd_v1"):
                return True
        raise _err("E_LOWERING", "unsupported reduce_anyd option %r" % (spec,),
                   hint="use 'off' (default) or 'on'/'reduce_anyd_v1'")

    def _make_tile_backend(self, spec: Any) -> Any:
        """Resolve ``tile_backend``: None/off (legacy default) or TileIR backend.

        Default ``None`` keeps the legacy lowering path byte-identical; P2
        integration is explicitly opt-in (``tile_backend="tileir"`` or a backend
        object exposing ``lower_binary/lower_relu/lower_clip/lower_exp``).
        """
        if spec is None or spec is False:
            return None
        if isinstance(spec, str):
            key = spec.strip().lower()
            if key in ("", "off", "none", "0", "false", "disabled"):
                return None
            if key in ("tileir", "auto", "1", "true", "on"):
                try:
                    import xmnpu_tilegen as _TG
                except Exception as exc:  # pragma: no cover - missing module
                    raise _err("E_LOWERING",
                               "tile_backend='tileir' requested but xmnpu_tilegen is unavailable: %s" % exc)
                return _TG.TileBackend()
            raise _err("E_LOWERING", "unsupported tile_backend %r" % (spec,),
                       hint="use None/'off' (legacy) or 'tileir'")
        if hasattr(spec, "lower_binary"):
            return spec
        raise _err("E_LOWERING", "tile_backend must be None/'tileir'/backend object, got %r"
                   % (type(spec).__name__,))

    def _reduce_anyd_nodes(self, *, node: Node, src_buf: str, mode: str,
                            R: int, D: int, stride_a: int) -> Optional[Dict[str, Any]]:
        """Try P2 reduce_anyd_v1 graph-level composition for a supported reduce.

        Default-off explicit opt-in (self.reduce_anyd). Returns
        {"tmp_out": buf, "out_bytes": n, "info": info} on success, else None.
        Caller falls back to legacy reduce when None. Only the narrow safe
        subset is attempted (f16 rank-2 axis=1 keepdims=1 reduce handled by
        caller).
        """
        if not self.reduce_anyd:
            return None
        kind = {"mean": "mean", "sum": "sum", "max": "max", "min": "min"}.get(mode)
        if kind is None:
            self.stats["reduce_anyd_fallback"] += 1
            self.notes.append("reduce_anyd skip %s: unsupported mode %s" % (node.name or mode, mode))
            return None
        try:
            import xmnpu_reduce_anyd as _RA
        except Exception as exc:
            self.stats["reduce_anyd_fallback"] += 1
            self.notes.append("reduce_anyd unavailable: %s" % exc)
            return None
        pfx = self._unique("ra_" + _sanitize(node.name or "reduce")) + "__"
        in_name = pfx + "x"
        out_name = pfx + "y"
        try:
            # Build against a synthetic compact input (stride_a==D). We copy the
            # actual source into it so we never re-declare/alias a real buffer.
            ir, info = _RA.make_ir(R, D, dtype="f16", kind=kind, out_dtype="f16",
                                   stride_a=D, input_name=in_name,
                                   output_name=out_name, check_finite=False)
        except Exception as exc:
            # 显式 opt-in 但该 shape/约束不适配 reduce_anyd_v1：回退旧 reduce 路径并记录原因。
            # 不抛错，避免 opt-in 破坏旧路径可处理的 case；默认 off 时不会进入本分支。
            self.stats["reduce_anyd_fallback"] += 1
            self.notes.append("reduce_anyd_v1 skip %s: %s (fallback to legacy reduce)"
                              % (node.name or mode, exc))
            return None
        need_in = int(info["nbytes_in"])
        src_phys = int(R) * int(stride_a) * 2
        if src_phys < need_in:
            self.stats["reduce_anyd_fallback"] += 1
            self.notes.append("reduce_anyd skip %s: src buffer too small" % (node.name or mode,))
            return None
        # Synthetic input buffer + explicit copy from real source (default path untouched).
        # Do not declare as graph input; compile_graph infers buffers from nodes.
        self.nodes.append({
            "op": "copy2d", "in": [src_buf], "out": in_name, "dtype": "f16",
            "src_off": 0, "dst_off": 0, "rows": int(R), "copy": int(D),
            "src_row": int(stride_a), "dst_row": int(D), "out_bytes": int(need_in),
        })
        self.stats["emitted_nodes"] += 1

        out_bytes = int(info["nbytes_out"])
        # Drop the synthetic input declaration from make_ir; we declared it above.
        for nd in ir.get("nodes", []):
            self.nodes.append(dict(nd))
            self.stats["emitted_nodes"] += 1
            self.stats["reduce_anyd_nodes"] += 1
        self.stats["reduce_anyd_ops"] += 1
        self.notes.append("reduce_anyd[%s] %s R=%d D=%d stride_a=%d nodes=%d"
                          % (kind, node.name or out_name, R, D, stride_a, len(ir.get("nodes", []))))
        return {"tmp_out": out_name, "out_bytes": out_bytes, "info": info}

    def _tile_nodes(self, kind: str, *args: Any, **kwargs: Any) -> Optional[List[Dict[str, Any]]]:
        """Ask the tile backend for nodes; any failure falls back cleanly to legacy."""
        if not self.tile_backend:
            return None
        fn = getattr(self.tile_backend, "lower_" + kind, None)
        if fn is None:
            self.stats["tileir_fallback"] += 1
            return None
        try:
            got = fn(*args, **kwargs)
        except Exception as exc:
            self.stats["tileir_fallback"] += 1
            self.notes.append("tileir fallback %s: %s" % (kind, exc))
            return None
        if not got:
            self.stats["tileir_fallback"] += 1
            return None
        return [dict(nd) for nd in got]

    def _emit_tile_nodes(self, nodes: Sequence[Dict[str, Any]]) -> None:
        """Emit TileIR backend nodes (legacy tile op -> 1 node, so callers do
        not add an extra tile_ops increment; ``tile_ops`` counts lowered ops)."""
        for nd in nodes:
            self.nodes.append(dict(nd))
            self.stats["emitted_nodes"] += 1
            self.stats["tileir_nodes"] += 1
        self.stats["tileir_ops"] += 1
        self.stats["tile_ops"] += 1

    # ------------------------------------------------------------------ setup
    def _init_state(self) -> None:
        g = self.graph
        self.opset = g.opset
        for idx, nd in enumerate(g.nodes):
            for slot, vin in enumerate(nd.inputs):
                if vin:
                    self.consumers.setdefault(vin, []).append((idx, slot))
            for vout in nd.outputs:
                if vout:
                    self.producer[vout] = idx
        for name in g.inputs:
            v = g.values[name]
            shape = tuple(int(d) for d in v.shape)
            buf = self._unique("in_" + _sanitize(name))
            dtype = str(v.dtype)
            if dtype in ("i32", "i64"):
                itemsize = 4 if dtype == "i32" else 8
                n_el = int(np.prod(shape)) if shape else 1
                self.ir_inputs.append({"name": buf, "bytes": int(n_el * itemsize), "init": "in"})
                self.ready[name] = {"buf": buf, "rank": len(shape),
                                    "N": int(shape[0]) if shape else 1,
                                    "H": 1, "W": 1, "C": 1, "Cp": 1,
                                    "dtype": dtype, "raw_input": True,
                                    "logical_shape": shape}
                self.stats["int_inputs"] += 1
                continue
            if dtype in ("i8", "u8"):
                # Raw integer byte table (Gather data, e.g. an int8
                # embedding/output); no f16 conversion. Physical rows pad the
                # innermost axis to PAD_ALIGN bytes, same convention as float.
                if len(shape) not in (2, 3, 4):
                    raise _err("E_LOWERING",
                               "graph input %r (%s) has unsupported rank %d (%r); integer table inputs "
                               "need rank 2/3/4" % (name, dtype, len(shape), list(shape)), node=name)
                C_last = int(shape[-1])
                Cp = _align(C_last)
                nrows = int(np.prod(shape[:-1]))
                self.ir_inputs.append({"name": buf, "bytes": int(nrows * Cp), "init": "in"})
                r = {"buf": buf, "rank": len(shape), "N": int(shape[0]),
                     "H": int(shape[1]) if len(shape) == 4 else 1,
                     "W": int(shape[2]) if len(shape) == 4 else 1,
                     "L": int(shape[1]) if len(shape) == 3 else 1,
                     "C": C_last, "Cp": Cp, "dtype": dtype, "raw_input": True,
                     "logical_shape": shape}
                self.ready[name] = r
                self.stats["int_table_inputs"] += 1
                continue
            if dtype not in ("f32", "f16"):
                raise _err("E_LOWERING",
                           "graph input %r has unsupported dtype %r; P1 lowering handles f32/f16 tensors, "
                           "i32/i64 integer index inputs and i8/u8 Gather table inputs" % (name, dtype),
                           node=name, hint="convert the graph input to float32/float16 in the exporter")
            if len(shape) == 4:
                N, D1, D2, D3 = shape
                nhwc_in = False
                for nd in g.nodes:
                    if nd.op == "Transpose" and nd.inputs and nd.inputs[0] == name:
                        if list(nd.attrs.get("perm", [])) == [0, 3, 1, 2]:
                            nhwc_in = True
                            break
                    if nd.op == "Conv" and nd.inputs and nd.inputs[0] == name and len(nd.inputs) > 1:
                        wv = g.values.get(nd.inputs[1])
                        if wv is not None and wv.const is not None and len(wv.shape) == 4:
                            if int(wv.shape[1]) == D3 and D3 != D1:
                                nhwc_in = True
                                break
                if nhwc_in:
                    # Logical NHWC input (e.g. TF efficientnet stem [N,H,W,C],
                    # immediately transposed to NCHW): physical buffer is
                    # already NHWC with padded channels.
                    N, H, W, C = shape
                    Cp = _align(C)
                    self.ir_inputs.append({"name": buf, "bytes": int(N * H * W * Cp * 2), "init": "in"})
                    self.ready[name] = {"buf": buf, "rank": 4, "N": N, "H": H, "W": W,
                                        "C": C, "Cp": Cp, "logical_shape": shape,
                                        "nhwc": True}
                    self.nhwc_inputs.add(name)
                    self.stats["nhwc_inputs"] += 1
                    continue
                N, C, H, W = shape
                Cp = _align(C)
                self.ir_inputs.append({"name": buf, "bytes": int(N * H * W * Cp * 2), "init": "in"})
                self.ready[name] = {"buf": buf, "rank": 4, "N": N, "H": H, "W": W,
                                    "C": C, "Cp": Cp, "logical_shape": shape}
            elif len(shape) == 2:
                N, C = shape
                Cp = _align(C)
                self.ir_inputs.append({"name": buf, "bytes": int(N * Cp * 2), "init": "in"})
                self.ready[name] = {"buf": buf, "rank": 2, "N": N, "H": 1, "W": 1,
                                    "C": C, "Cp": Cp, "logical_shape": shape}
            elif len(shape) == 3:
                # rank-3: NLC linear tensor by default ([N,L,C] physical [N,L,Cp]).
                # Conv1d / 1-D pool / 1-D global pool graph input is NCL [N,C,L] and
                # must be staged as the physical NHWC buffer of lifted NCHW
                # [N,C,1,L] = [N,1,L,Cp].  A 1-D GlobalAveragePool / GlobalMaxPool
                # graph input is likewise NCL [N,C,L] (ONNX rank-3 GAP/GMP input is
                # always NCL); it lifts to the same physical NHWC buffer [N,1,L,Cp].
                # A rank-3 BatchNormalization graph input is NCL [N,C,L] too
                # (ONNX BN channel dim is axis 1); it lifts to the same buffer so
                # the standalone BN f32 affine runs on the lifted NHWC [N,1,L,Cp].
                # A rank-3 InstanceNormalization graph input is NCL [N,C,L] too
                # (ONNX IN channel dim is axis 1); it lifts to the same buffer so
                # instance_norm_f16 runs on the lifted NHWC [N,1,L,Cp] with H=1, W=L.
                N, D1, D2 = shape
                ncl_lift = False
                for nd in g.nodes:
                    if nd.op in ("Conv", "ConvTranspose", "MaxPool", "AveragePool",
                                 "GlobalAveragePool", "GlobalMaxPool",
                                 "BatchNormalization", "InstanceNormalization") \
                        and nd.inputs and nd.inputs[0] == name:
                        ncl_lift = True
                        break
                if ncl_lift:
                    # Conv1d / 1-D pool / 1-D GAP / 1-D GMP / 1-D BN / 1-D IN NCL [N,C,L]
                    # lifted to NCHW [N,C,1,L]; physical NHWC [N,1,L,Cp].
                    C, L = D1, D2
                    Cp = _align(C)
                    self.ir_inputs.append({"name": buf, "bytes": int(N * 1 * L * Cp * 2), "init": "in"})
                    self.ready[name] = {"buf": buf, "rank": 4, "N": N, "H": 1, "W": L,
                                        "C": C, "Cp": Cp,
                                        "logical_shape": (N, C, 1, L),
                                        "ncl1d": True, "ncl_logical_shape": (N, C, L)}
                    self.stats["rank3_inputs"] += 1
                else:
                    L, C = D1, D2
                    Cp = _align(C)
                    self.ir_inputs.append({"name": buf, "bytes": int(N * L * Cp * 2), "init": "in"})
                    self.ready[name] = {"buf": buf, "rank": 3, "N": N, "L": L,
                                        "C": C, "Cp": Cp, "logical_shape": shape}
                    self.stats["rank3_inputs"] += 1
            else:
                raise _err("E_LOWERING",
                           "graph input %r has unsupported rank %d (%r); P1 lowering handles rank-4 NCHW, "
                           "rank-3 NLC and rank-2 NC"
                           % (name, len(shape), list(shape)), node=name,
                           hint="reshape/export the model input to [N,C,H,W], [N,S,C] or [N,C]")
        self._analyze_bn()

    def _unique(self, base: str) -> str:
        name = base
        k = 2
        while name in self.used_bufs:
            name = "%s_%d" % (base, k)
            k += 1
        self.used_bufs.add(name)
        return name

    def _out_buf(self, value_name: str) -> str:
        return self._unique("v_" + _sanitize(value_name))

    # --------------------------------------------------------------- BN fold
    def _is_const(self, name: str) -> bool:
        if not name:
            return False
        v = self.views.get(name)
        if v is not None and v.get("kind") == "const_alias":
            return self._is_const(v["src"])
        return name in self.graph.values and self.graph.values[name].const is not None

    def _const_array(self, name: str) -> np.ndarray:
        v_ = self.views.get(name)
        if v_ is not None and v_.get("kind") == "const_alias":
            arr = self._const_array(v_["src"])
            return np.asarray(arr).reshape(tuple(int(d) for d in v_["logical_shape"]))
        v = self.graph.values[name]
        if v.const is None:
            raise _err("E_LOWERING", "value %r is not a constant" % (name,), node=name)
        arr = bytes_to_array(v.const, v.dtype, tuple(int(d) for d in v.shape))
        return np.asarray(arr)

    def _analyze_bn(self) -> None:
        g = self.graph
        for i, nd in enumerate(g.nodes):
            if nd.op != "BatchNormalization":
                continue
            label = nd.name or ("BatchNormalization_%d" % i)
            ins = nd.inputs
            if len(ins) < 5 or any(not self._is_const(x) for x in ins[1:5]):
                raise _err("E_LOWERING",
                           "BatchNormalization %r: scale/bias/mean/var must be constants for fusion"
                           % label, node=label, op=nd.op)
            if int(nd.attrs.get("training_mode", 0)) != 0:
                raise _err("E_LOWERING",
                           "BatchNormalization %r has training_mode=%r (inference only)"
                           % (label, nd.attrs.get("training_mode")), node=label, op=nd.op)
            scale = self._const_array(ins[1]).astype(np.float32).reshape(-1)
            bias = self._const_array(ins[2]).astype(np.float32).reshape(-1)
            mean = self._const_array(ins[3]).astype(np.float32).reshape(-1)
            var = self._const_array(ins[4]).astype(np.float32).reshape(-1)
            eps = float(nd.attrs.get("epsilon", 1e-5))
            if int(nd.attrs.get("spatial", 1)) != 1:
                raise _err("E_LOWERING", "BatchNormalization %r: spatial=%r unsupported"
                           % (label, nd.attrs.get("spatial")), node=label, op=nd.op)
            inv = 1.0 / np.sqrt(var + eps)
            sc = (scale * inv).astype(np.float32)
            sh = (bias - mean * sc).astype(np.float32)
            x = self._resolve(ins[0])
            out = nd.outputs[0]
            prod_idx = self.producer.get(x)
            prod = g.nodes[prod_idx] if prod_idx is not None else None
            # (A) post-conv BN: conv -> BN (only consumer of conv output)
            if (prod is not None and prod.op == "Conv" and prod_idx not in self.skip_nodes
                    and len(self.consumers.get(x, [])) == 1
                    and self.consumers[x][0][0] == i):
                if prod_idx in self.conv_post_bn or prod_idx in self.conv_pre_bn:
                    # already folded a BN into this conv: leave standalone
                    self.bn_standalone[i] = {"scale": sc, "shift": sh}
                    continue
                self.conv_post_bn[prod_idx] = {"scale": sc, "shift": sh}
                self.skip_nodes.add(i)
                self.value_alias[out] = x
                self.stats["folded_bn"] += 1
                continue
            # (B) pre-conv BN: BN output consumed only by one Conv input slot 0
            cons = self.consumers.get(out, [])
            if (len(cons) == 1 and cons[0][0] != i and cons[0][1] == 0
                    and g.nodes[cons[0][0]].op == "Conv" and out not in g.outputs
                    and not (prod is not None and prod.op == "Conv")):
                conv_i = cons[0][0]
                # A pre-conv BN can only be folded into the conv weights+bias when
                # the conv has no zero padding (or BN maps 0 -> 0): with nonzero
                # padding, ONNX pads *after* BN (zeros), so the constant shift
                # does not contribute at border taps.
                conv_nd = g.nodes[conv_i]
                pads_p = list(conv_nd.attrs.get("pads", [0, 0, 0, 0]))
                if len(pads_p) == 2:
                    pads_p = [pads_p[0], pads_p[1], pads_p[0], pads_p[1]]
                padded = any(int(p) != 0 for p in pads_p)
                if (conv_i not in self.conv_pre_bn and conv_i not in self.conv_post_bn
                        and not (padded and bool(np.any(sh != 0)))):
                    self.conv_pre_bn[conv_i] = {"scale": sc, "shift": sh,
                                                "input": ins[0], "bn_out": out}
                    self.skip_nodes.add(i)
                    self.stats["folded_bn"] += 1
                    continue
            # (C) standalone BN -> tile_mul / tile_add at runtime
            self.bn_standalone[i] = {"scale": sc, "shift": sh}

    def _resolve(self, name: str) -> str:
        seen = set()
        while name in self.value_alias:
            if name in seen:
                raise _err("E_LOWERING", "alias cycle at value %r" % (name,), node=name)
            seen.add(name)
            name = self.value_alias[name]
        return name

    def _shape_of(self, name: str) -> Tuple[int, ...]:
        return tuple(int(d) for d in self.graph.values[name].shape)

    # ------------------------------------------------------- buffers & consts
    def _add_input(self, name: str, nbytes: int, init: str) -> None:
        self.ir_inputs.append({"name": name, "bytes": int(nbytes), "init": init})

    def _const_f16_buf(self, arr16: np.ndarray) -> str:
        flat = np.ascontiguousarray(arr16.astype("<f2").reshape(-1))
        raw = flat.tobytes()
        key = raw.hex()
        if key in self.const_cache:
            return self.const_cache[key]
        buf = self._unique("c_" + key[:8])
        self._add_input(buf, len(raw), "hex:" + key)
        self.const_cache[key] = buf
        self.stats["const_buffers"] += 1
        return buf

    def _hex_buf(self, raw: bytes, tag: str = "c") -> str:
        key = raw.hex()
        if key in self.const_cache:
            return self.const_cache[key]
        buf = self._unique("%s_%s" % (tag, key[:8]))
        self._add_input(buf, len(raw), "hex:" + key)
        self.const_cache[key] = buf
        self.stats["const_buffers"] += 1
        self.stats["hex_bytes"] = int(self.stats.get("hex_bytes", 0)) + len(raw)
        return buf

    # ----------------------------------------------------- value provenance
    def _producer_node(self, name: str) -> Optional[Node]:
        """Return the node producing `name` (after alias resolution), or None."""
        rname = self._resolve(name)
        for n in self.graph.nodes:
            if rname in n.outputs:
                return n
        return None

    def _const_f32_scalar(self, name: str) -> Optional[float]:
        """Return float value if name is a scalar/single-element const, else None."""
        rname = self._resolve(name)
        v = self.graph.values.get(rname)
        if v is None or not v.is_const:
            return None
        try:
            a = np.asarray(v.const_array(), dtype=np.float32).reshape(-1)
        except Exception:
            return None
        if a.size != 1:
            return None
        vv = float(a[0])
        if not math.isfinite(vv):
            return None
        return vv

    def _const_all_finite(self, name: str) -> Optional[np.ndarray]:
        rname = self._resolve(name)
        v = self.graph.values.get(rname)
        if v is None or not v.is_const:
            return None
        try:
            a = np.asarray(v.const_array(), dtype=np.float32)
        except Exception:
            return None
        if not np.all(np.isfinite(a)):
            return None
        return a

    def _is_provably_positive(self, name: str, _depth: int = 0) -> bool:
        """Conservative: True only when value is provably > 0 for all elements."""
        if _depth > 8:
            return False
        rname = self._resolve(name)
        a = self._const_all_finite(rname)
        if a is not None:
            return bool(np.all(a > 0))
        n = self._producer_node(rname)
        if n is None:
            return False
        op = n.op
        if op == "Relu":
            return False
        if op == "Abs":
            return self._is_provably_nonzero(rname, _depth + 1) and self._is_provably_nonneg(n.inputs[0], _depth + 1) is not None
        if op == "Sqrt":
            # Sqrt is only lowered for provably-positive inputs (see _lower_sqrt),
            # so a Sqrt output is provably positive.
            return len(n.inputs) == 1 and self._is_provably_positive(n.inputs[0], _depth + 1)
        if op == "Exp":
            return True  # exp(x) > 0 for finite x (f16/f32 domain here)
        if op == "Add":
            if len(n.inputs) != 2:
                return False
            a0, a1 = n.inputs
            return ((self._is_provably_positive(a0, _depth + 1) and self._is_provably_nonneg(a1, _depth + 1)) or
                    (self._is_provably_positive(a1, _depth + 1) and self._is_provably_nonneg(a0, _depth + 1)))
        if op == "Mul":
            if len(n.inputs) != 2:
                return False
            # square of provably-nonzero, or product of two provably-positive
            if n.inputs[0] == n.inputs[1]:
                return self._is_provably_nonzero(n.inputs[0], _depth + 1)
            return (self._is_provably_positive(n.inputs[0], _depth + 1) and
                    self._is_provably_positive(n.inputs[1], _depth + 1))
        if op == "Pow":
            if len(n.inputs) != 2:
                return False
            e = self._const_f32_scalar(n.inputs[1])
            if e is None:
                return False
            if abs(e - 2.0) < 1e-6:
                return self._is_provably_nonzero(n.inputs[0], _depth + 1)
            if abs(e - 0.0) < 1e-6:
                return True
            if abs(e - 1.0) < 1e-6:
                return self._is_provably_positive(n.inputs[0], _depth + 1)
            return False
        if op in ("ReduceMean", "ReduceSum"):
            # mean/sum of nonneg is nonneg; positive if input provably positive.
            if len(n.inputs) < 1:
                return False
            return self._is_provably_positive(n.inputs[0], _depth + 1)
        if op in ("ReduceMax",):
            if len(n.inputs) < 1:
                return False
            return self._is_provably_positive(n.inputs[0], _depth + 1)
        if op == "Identity":
            return len(n.inputs) == 1 and self._is_provably_positive(n.inputs[0], _depth + 1)
        if op == "Cast":
            return len(n.inputs) == 1 and self._is_provably_positive(n.inputs[0], _depth + 1)
        if op == "Reshape":
            return len(n.inputs) >= 1 and self._is_provably_positive(n.inputs[0], _depth + 1)
        if op == "Unsqueeze":
            return len(n.inputs) >= 1 and self._is_provably_positive(n.inputs[0], _depth + 1)
        if op == "Squeeze":
            return len(n.inputs) >= 1 and self._is_provably_positive(n.inputs[0], _depth + 1)
        return False

    def _is_provably_nonneg(self, name: str, _depth: int = 0) -> bool:
        """Conservative: True only when value is provably >= 0 for all elements."""
        if _depth > 8:
            return False
        rname = self._resolve(name)
        a = self._const_all_finite(rname)
        if a is not None:
            return bool(np.all(a >= 0))
        n = self._producer_node(rname)
        if n is None:
            return False
        op = n.op
        if op in ("Relu", "Abs", "Exp"):
            return True
        if op == "Sqrt":
            # Sqrt lowered only for provably-positive input, result is >=0; but we gate on positive.
            return len(n.inputs) == 1 and self._is_provably_positive(n.inputs[0], _depth + 1)
        if op == "Square":
            return True
        if op == "Pow":
            if len(n.inputs) != 2:
                return False
            e = self._const_f32_scalar(n.inputs[1])
            if e is None:
                return False
            if abs(e - 2.0) < 1e-6 or abs(e - 0.0) < 1e-6:
                return True
            if abs(e - 1.0) < 1e-6:
                return self._is_provably_nonneg(n.inputs[0], _depth + 1)
            return False
        if op == "Mul":
            if len(n.inputs) != 2:
                return False
            if n.inputs[0] == n.inputs[1]:
                return True  # square
            return ((self._is_provably_nonneg(n.inputs[0], _depth + 1) and self._is_provably_nonneg(n.inputs[1], _depth + 1)) or
                    (self._is_provably_positive(n.inputs[0], _depth + 1) and self._is_provably_positive(n.inputs[1], _depth + 1)))
        if op == "Add":
            if len(n.inputs) != 2:
                return False
            return (self._is_provably_nonneg(n.inputs[0], _depth + 1) and
                    self._is_provably_nonneg(n.inputs[1], _depth + 1))
        if op in ("ReduceMean", "ReduceSum", "ReduceMax"):
            if len(n.inputs) < 1:
                return False
            # Max of nonneg is nonneg; Mean/Sum of nonneg nonneg.
            return self._is_provably_nonneg(n.inputs[0], _depth + 1)
        if op in ("Identity", "Cast", "Reshape", "Unsqueeze", "Squeeze"):
            return len(n.inputs) >= 1 and self._is_provably_nonneg(n.inputs[0], _depth + 1)
        if op == "Max":
            # max(x, 0) / max(x, y) where any is nonneg -> nonneg
            return any(self._is_provably_nonneg(inp, _depth + 1) for inp in n.inputs)
        return False

    def _is_provably_nonzero(self, name: str, _depth: int = 0) -> bool:
        """Conservative: True only when value is provably != 0 for all elements."""
        if _depth > 8:
            return False
        rname = self._resolve(name)
        a = self._const_all_finite(rname)
        if a is not None:
            return bool(np.all(a != 0))
        # A provably-positive value is nonzero.
        return self._is_provably_positive(rname, _depth + 1)

    def _zero_buf(self, nbytes: int) -> str:
        """Zero-initialised constant buffer (no plan payload; GC emits init zero)."""
        key = ("zero", int(nbytes))
        if key in self.const_cache:
            return self.const_cache[key]
        buf = self._unique("z0_%d" % int(nbytes))
        self._add_input(buf, int(nbytes), "zero")
        self.const_cache[key] = buf
        self.stats["const_buffers"] += 1
        return buf

    def _emit(self, op: str, ins: Sequence[str], out: str, **kw: Any) -> None:
        d = {"op": op, "in": list(ins), "out": out}
        d.update(kw)
        self.nodes.append(d)
        self.stats["emitted_nodes"] += 1

    def _copy2d(self, src: str, out: str, rows: int, copy: int, src_row: int,
                dst_row: int, src_off: int = 0, dst_off: int = 0,
                out_bytes: Optional[int] = None) -> None:
        kw: Dict[str, Any] = {"dtype": "f16", "rows": int(rows), "copy": int(copy),
                              "src_row": int(src_row), "dst_row": int(dst_row),
                              "src_off": int(src_off), "dst_off": int(dst_off)}
        if out_bytes is not None:
            kw["out_bytes"] = int(out_bytes)
        self._emit("copy2d", [src], out, **kw)
        self.stats["copy2d_nodes"] += 1

    def _scratch(self, tag: str) -> str:
        return self._unique("s_" + _sanitize(tag))

    def _materialize_scalar(self, val: float, n_el: int) -> str:
        """Full f16 constant buffer of n_el copies of val.

        P1 safety: never uses zero-stride copy2d TMA (src_row=0) — the guard
        rejects TMA W/R=0 as unverified and stride-0 broadcast is not proven on
        device.  val == (+/-)0 uses a zero-init buffer (free in plan); other
        values are materialised as a full hex constant (cached by value+len).
        """
        v16 = np.float16(val)
        key = ("scalar_full", v16.tobytes().hex(), int(n_el))
        if key in self.bcast_cache:
            return self.bcast_cache[key]
        n = int(n_el)
        if n <= 0:
            raise _err("E_LOWERING", "cannot materialise scalar %r over %d elements" % (val, n))
        if float(v16) == 0.0:
            out = self._zero_buf(2 * n)
        else:
            out = self._hex_buf(np.full(n, v16, dtype=F16).tobytes(), "zs")
        self.bcast_cache[key] = out
        return out

    def _materialize_vector_repeat(self, vec16: np.ndarray, rows: int,
                                   tag: str = "bcast") -> str:
        """Full f16 buffer [rows, vec] (row-major) without stride-0 TMA."""
        v = np.ascontiguousarray(vec16, dtype=F16).reshape(-1)
        rows = int(rows)
        key = ("vecrep_full", v.tobytes().hex(), rows)
        if key in self.bcast_cache:
            return self.bcast_cache[key]
        if v.size == 0 or rows <= 0:
            raise _err("E_LOWERING", "cannot repeat vector of %d elements over %d rows"
                       % (v.size, rows))
        if not np.any(v):
            out = self._zero_buf(2 * v.size * rows)
        else:
            out = self._hex_buf(np.tile(v, rows).tobytes(), tag)
        self.bcast_cache[key] = out
        return out

    def _materialize_rows_block(self, block16: np.ndarray, times: int,
                                mode: str, tag: str = "bcast") -> str:
        """Full f16 buffer [rows, vec] (row-major) from a row block.

        ``mode='tile'``: the block (R rows) is repeated ``times`` times as a
        whole (block row order preserved), giving ``R*times`` rows.
        ``mode='repeat'``: each of the R rows is repeated ``times`` times
        consecutively.  Cached by block bytes + times + mode; all-zero blocks
        use a zero-init buffer.  Mirrors ``_materialize_vector_repeat``:
        full hex materialisation, no stride-0 TMA, no new kernel/ABI.
        """
        b = np.ascontiguousarray(block16, dtype=F16)
        times = int(times)
        if b.size == 0 or times < 1:
            raise _err("E_LOWERING", "cannot repeat row block of %d rows %d times"
                       % (b.shape[0] if b.ndim else 0, times))
        key = ("rowsblk_full", b.tobytes().hex(), times, mode)
        if key in self.bcast_cache:
            return self.bcast_cache[key]
        if not np.any(b):
            out = self._zero_buf(2 * b.size * times)
        else:
            if mode == "tile":
                full = np.tile(b, (times, 1))
            elif mode == "repeat":
                full = np.repeat(b, times, axis=0)
            else:
                raise _err("E_LOWERING", "unknown row-block mode %r" % (mode,))
            out = self._hex_buf(full.tobytes(), tag)
        self.bcast_cache[key] = out
        return out

    def _full_from_const_array(self, arr: np.ndarray, logical_shape: Tuple[int, ...],
                               n_el: int, Cp: int, tag: str) -> str:
        """Expand a constant operand array (already broadcast-checked) to a
        full physical f16 buffer."""
        a = np.asarray(arr, dtype=np.float32)
        if a.size == 1:
            return self._materialize_scalar(float(a.reshape(-1)[0]), n_el)
        try:
            if len(logical_shape) == 4:
                N, C, H, W = logical_shape
                full = np.broadcast_to(a, (N, C, H, W))
                if not np.any(full):
                    return self._zero_buf(2 * n_el)
                phys = np.zeros((N, H, W, Cp), dtype=np.float16)
                phys[..., :C] = full.transpose(0, 2, 3, 1).astype(np.float16)
                return self._hex_buf(phys.tobytes(), tag)
            if len(logical_shape) == 2:
                N, C = logical_shape
                full = np.broadcast_to(a, (N, C))
                if not np.any(full):
                    return self._zero_buf(2 * n_el)
                phys = np.zeros((N, Cp), dtype=np.float16)
                phys[:, :C] = full.astype(np.float16)
                return self._hex_buf(phys.tobytes(), tag)
            if len(logical_shape) == 3:
                N, L, C = logical_shape
                full = np.broadcast_to(a, (N, L, C))
                if not np.any(full):
                    return self._zero_buf(2 * n_el)
                phys = np.zeros((N * L, Cp), dtype=np.float16)
                phys[:, :C] = full.reshape(N * L, C).astype(np.float16)
                return self._hex_buf(phys.tobytes(), tag)
        except ValueError:
            pass
        raise _err("E_LOWERING",
                   "constant operand shape %r cannot be broadcast to output shape %r in P1 lowering"
                   % (tuple(a.shape), list(logical_shape)),
                   hint="supported: any numpy-broadcastable operand for rank-2/rank-4 outputs; "
                        "P1 materialises full hex buffers (no stride-0 TMA)")

    # --------------------------------------------------------------- views
    @staticmethod
    def _canon_ready(r: Dict[str, Any], shape: Tuple[int, ...], buf: Optional[str] = None) -> Dict[str, Any]:
        """Re-express an existing physical buffer with a new logical shape."""
        b = buf or r["buf"]
        if r.get("raw_input") or r.get("dtype") is not None:
            raise ValueError("integer input cannot be re-expressed as a float tensor")
        if len(shape) == 4:
            N, C, H, W = shape
            if r["rank"] == 4:
                if (N, H, W, C) != (r["N"], r["H"], r["W"], r["C"]):
                    raise ValueError("shape mismatch")
                Cp = r["Cp"]
            else:  # rank2 [N,Cp] -> [N,C,1,1]
                if H != 1 or W != 1 or N != r["N"] or C != r["C"]:
                    raise ValueError("shape mismatch")
                Cp = r["Cp"]
            return {"buf": b, "rank": 4, "N": N, "H": H, "W": W, "C": C, "Cp": Cp,
                    "logical_shape": tuple(shape)}
        if len(shape) == 2:
            N, C = shape
            if r["rank"] == 4:
                if not (r["H"] == 1 and r["W"] == 1 and r["N"] == N and r["C"] == C):
                    raise ValueError("shape mismatch")
            else:
                if N != r["N"] or C != r["C"]:
                    raise ValueError("shape mismatch")
            return {"buf": b, "rank": 2, "N": N, "H": 1, "W": 1, "C": C, "Cp": r["Cp"],
                    "logical_shape": tuple(shape)}
        if len(shape) == 3:
            # NLC logical order == physical row order [N*L, Cp]; only
            # rank-3/rank-2 sources preserve the logical flat element order.
            N, L, C = shape
            if r["rank"] == 3:
                if N * L != r["N"] * r["L"] or C != r["C"]:
                    raise ValueError("shape mismatch")
                Cp = r["Cp"]
            elif r["rank"] == 2:
                if N * L != r["N"] or C != r["C"]:
                    raise ValueError("shape mismatch")
                Cp = r["Cp"]
            else:
                raise ValueError("shape mismatch")
            return {"buf": b, "rank": 3, "N": N, "L": L, "C": C, "Cp": Cp,
                    "logical_shape": tuple(shape)}
        raise ValueError("unsupported rank")

    def _materialize_const_ready(self, name: str, arr: np.ndarray,
                                 shape: Tuple[int, ...]) -> Dict[str, Any]:
        """Materialize a (possibly reshape-aliased) constant as a ready buffer."""
        if len(shape) == 4:
            N, C, H, W = shape
            Cp = _align(C)
            phys = np.zeros((N, H, W, Cp), dtype=np.float16)
            phys[..., :C] = np.asarray(arr).transpose(0, 2, 3, 1).astype(np.float16)
            buf = self._hex_buf(phys.tobytes(), "k")
            r = {"buf": buf, "rank": 4, "N": int(N), "H": int(H), "W": int(W),
                 "C": int(C), "Cp": Cp, "logical_shape": tuple(shape)}
        elif len(shape) == 2:
            N, C = shape
            Cp = _align(C)
            phys = np.zeros((N, Cp), dtype=np.float16)
            phys[:, :C] = np.asarray(arr).astype(np.float16)
            buf = self._hex_buf(phys.tobytes(), "k")
            r = {"buf": buf, "rank": 2, "N": int(N), "H": 1, "W": 1,
                 "C": int(C), "Cp": Cp, "logical_shape": tuple(shape)}
        elif len(shape) == 3:
            N, L, C = shape
            Cp = _align(C)
            phys = np.zeros((N * L, Cp), dtype=np.float16)
            phys[:, :C] = np.asarray(arr).reshape(N * L, C).astype(np.float16)
            buf = self._hex_buf(phys.tobytes(), "k")
            r = {"buf": buf, "rank": 3, "N": int(N), "L": int(L), "H": 1,
                 "W": 1, "C": int(C), "Cp": Cp, "logical_shape": tuple(shape)}
        else:
            raise _err("E_LOWERING", "cannot materialize constant %r of rank %d"
                       % (name, len(shape)), node=name)
        self.ready[name] = r
        return r

    def _ensure_ready(self, name: str, align: bool = True) -> Dict[str, Any]:
        orig = name
        name = self._resolve(name)
        if name in self.ready:
            return self.ready[name]
        v = self.views.get(name)
        if v is None:
            if self._is_const(name):
                return self._materialize_const_ready(name, self._const_array(name),
                                                      self._shape_of(name))
            raise _err("E_LOWERING",
                       "value %r is not materialized (no lowering rule produced a buffer)"
                       % (orig,), node=orig)
        kind = v["kind"]
        if kind == "const_alias":
            return self._materialize_const_ready(
                name, self._const_array(name),
                tuple(int(d) for d in v["logical_shape"]))
        if kind == "gap":
            self._materialize_gap(name, v)
            return self.ready[name]
        if kind == "pixel_shuffle":
            self._materialize_pixel_shuffle(name, v, align=align)
            return self.ready[name]
        if kind == "flatten":
            raise _err("E_LOWERING",
                       "flattened view %r can only feed MatMul/Gemm in P1 lowering" % (orig,),
                       node=v.get("node", orig), op=v.get("op"),
                       hint="materializing flat NHWC->NC reorder is not implemented")
        if kind == "chain":
            ops = " -> ".join("%s%r" % (o[0], o[1]) for o in v["ops"])
            raise _err("E_LOWERING",
                       "symbolic view %r (%s) is only supported by pixel-shuffle detection and "
                       "MatMul/Gemm flatten fusion; generic materialization is not implemented"
                       % (orig, ops), node=v.get("node", orig), op=v.get("op"),
                       hint="byte-level transpose/strided permutation requires xmnpu_layout_ops support")
        if kind == "alias":
            raise _err("E_LOWERING",
                       "alias view %r cannot be materialized because its source %r is not ready"
                       % (orig, v.get("parent")), node=v.get("node", orig))
        raise _err("E_LOWERING", "unknown view kind %r for value %r" % (kind, orig), node=orig)

    def _register_ready(self, name: str, r: Dict[str, Any]) -> None:
        self.ready[name] = r

    # ------------------------------------------------------- structural ops
    def _lower_reshape(self, inp_name: str, out_name: str, out_shape: Tuple[int, ...]) -> None:
        inp = self._resolve(inp_name)
        v = self.views.get(inp)
        if v is not None:
            kind = v["kind"]
            if kind == "flatten":
                if out_shape == v["logical_shape"]:
                    self.views[out_name] = v
                else:
                    self.views[out_name] = {"kind": "flatten", "parent": v["parent"],
                                            "dims": v["dims"], "logical_shape": out_shape}
                return
            if kind == "gap":
                if (len(out_shape) == 4 and out_shape[2] == 1 and out_shape[3] == 1) or \
                        (len(out_shape) == 2 and out_shape[0] == v["N"] and out_shape[1] == v["C"]):
                    nv = dict(v)
                    nv["logical_shape"] = out_shape
                    nv["out_rank"] = len(out_shape)
                    self.views[out_name] = nv
                    return
                raise _err("E_LOWERING", "cannot reshape GlobalAveragePool view %r to %r"
                           % (inp_name, list(out_shape)), node=out_name)
            if kind == "pixel_shuffle":
                if out_shape == v["logical_shape"]:
                    self.views[out_name] = v
                    return
                raise _err("E_LOWERING", "cannot reshape pixel-shuffle view %r to %r"
                           % (inp_name, list(out_shape)), node=out_name)
            if kind == "chain":
                ops = list(v["ops"]) + [("reshape", list(out_shape))]
                if self._try_pixel_shuffle(inp, v["base"], ops, out_name, out_shape):
                    return
                self.views[out_name] = {"kind": "chain", "base": v["base"], "ops": ops,
                                        "logical_shape": out_shape,
                                        "op": "Reshape", "node": out_name}
                return
            if kind == "alias":
                raise _err("E_LOWERING", "internal alias view hit reshape %r" % (out_name,))
        if inp in self.ready:
            r = self.ready[inp]
            in_shape = tuple(r["logical_shape"])
            # NHWC rank-4 physical buffer [N,H,W,Cp] == flat [N,H*W,Cp]
            if r.get("nhwc") and r["rank"] == 4:
                if len(out_shape) == 4 and tuple(out_shape) == (r["N"], r["H"], r["W"], r["C"]):
                    nr = dict(r)
                    nr["logical_shape"] = tuple(out_shape)
                    self.ready[out_name] = nr
                    return
                if len(out_shape) == 3 and out_shape[0] == r["N"] and int(out_shape[2]) > 0 and \
                        r["C"] % int(out_shape[2]) == 0 and \
                        int(out_shape[1]) == r["H"] * r["W"] * (r["C"] // int(out_shape[2])):
                    C2 = int(out_shape[2])
                    g = r["C"] // C2
                    rows = int(r["H"] * r["W"])
                    Cp2 = _align(C2)
                    if g == 1:
                        ob = r["buf"]
                    else:
                        # Re-group logical channels [C1] -> [g, C2] while
                        # splitting each NHWC row into g rows of C2 channels
                        # (interleaved spatial-major).  g copy2d nodes.
                        ob = self._out_buf(out_name)
                        for gi in range(g):
                            self._copy2d(r["buf"], ob, rows=rows, copy=C2,
                                         src_row=r["Cp"], dst_row=g * Cp2,
                                         src_off=gi * C2, dst_off=gi * Cp2)
                    self.ready[out_name] = {"buf": ob, "rank": 3, "N": r["N"],
                                            "L": int(out_shape[1]), "C": C2, "Cp": Cp2,
                                            "logical_shape": tuple(out_shape)}
                    return
                raise _err("E_LOWERING",
                           "reshape %r: NHWC view %r cannot be reshaped to %r"
                           % (out_name, list(in_shape), list(out_shape)), node=out_name, op="Reshape")
            if r["rank"] == 3:
                N3, L3, C3, Cp3 = r["N"], r["L"], r["C"], r["Cp"]
                if len(out_shape) == 2 and out_shape == (N3 * L3, C3):
                    self.ready[out_name] = {"buf": r["buf"], "rank": 2, "N": N3 * L3,
                                            "H": 1, "W": 1, "C": C3, "Cp": Cp3,
                                            "logical_shape": tuple(out_shape)}
                    return
                if len(out_shape) == 2 and int(out_shape[0]) == N3 and \
                        int(out_shape[1]) == L3 * C3:
                    # Flatten axis=1 of [N,L,C] -> [N, L*C] (e.g. seq_tagging_mlp):
                    # rows are channel-major per position, so logical flat is
                    # contiguous only if C was unpadded; otherwise repack.
                    K2 = L3 * C3
                    Cp2 = _align(K2)
                    if Cp3 == C3 and Cp2 == K2:
                        self.ready[out_name] = {"buf": r["buf"], "rank": 2, "N": N3,
                                                "H": 1, "W": 1, "C": K2, "Cp": Cp2,
                                                "logical_shape": tuple(out_shape)}
                        self.notes.append("Flatten %r: NLC %r -> NC %r as contiguous view"
                                          % (out_name, list(in_shape), list(out_shape)))
                        return
                    ob = self._out_buf(out_name)
                    if N3 == 1 or Cp2 == K2:
                        if N3 * L3 > 65535:
                            raise _err("E_LOWERING",
                                       "Flatten %r: rows=%d > 65535" % (out_name, N3 * L3),
                                       node=out_name, op="Flatten")
                        self._copy2d(r["buf"], ob, rows=N3 * L3, copy=C3,
                                     src_row=Cp3, dst_row=C3)
                    else:
                        if L3 > 65535:
                            raise _err("E_LOWERING",
                                       "Flatten %r: rows per batch=%d > 65535" % (out_name, L3),
                                       node=out_name, op="Flatten")
                        for n in range(N3):
                            self._copy2d(r["buf"], ob, rows=L3, copy=C3,
                                         src_row=Cp3, dst_row=C3,
                                         src_off=n * L3 * Cp3, dst_off=n * L3 * Cp2)
                    self.ready[out_name] = {"buf": ob, "rank": 2, "N": N3,
                                            "H": 1, "W": 1, "C": K2, "Cp": Cp2,
                                            "logical_shape": tuple(out_shape)}
                    self.notes.append("Flatten %r: NLC %r -> NC %r repacked via copy2d"
                                      % (out_name, list(in_shape), list(out_shape)))
                    return
                if len(out_shape) == 3 and out_shape == (N3, L3, C3):
                    nr = dict(r)
                    nr["logical_shape"] = tuple(out_shape)
                    self.ready[out_name] = nr
                    return
                if len(out_shape) == 4 and out_shape[0] == N3 and out_shape[1] == C3 and \
                        out_shape[2] * out_shape[3] == L3:
                    self.ready[out_name] = {"buf": r["buf"], "rank": 4, "N": N3,
                                            "H": int(out_shape[2]), "W": int(out_shape[3]),
                                            "C": C3, "Cp": Cp3, "logical_shape": tuple(out_shape)}
                    return
                raise _err("E_LOWERING",
                           "reshape %r: NLC view %r cannot be reshaped to %r"
                           % (out_name, list(in_shape), list(out_shape)), node=out_name, op="Reshape")
            if r["rank"] == 2 and len(out_shape) == 3 and out_shape[2] == r["C"] and \
                    out_shape[0] * out_shape[1] == r["N"]:
                self.ready[out_name] = {"buf": r["buf"], "rank": 3, "N": int(out_shape[0]),
                                        "L": int(out_shape[1]), "C": r["C"], "Cp": r["Cp"],
                                        "logical_shape": tuple(out_shape)}
                return
            if r["rank"] == 2 and len(out_shape) == 3:
                Nn, Ln, Cn = int(out_shape[0]), int(out_shape[1]), int(out_shape[2])
                if Nn * Ln * Cn == r["N"] * r["C"] and not (
                        Cn == r["C"] and Nn * Ln == r["N"]):
                    # Regroup [M, Ctot] rows into [N, L, C] rows (e.g. final
                    # Reshape of seq_tagging_mlp [1,32] -> [1,16,2]).
                    Cp2 = _align(Cn)
                    ob = self._out_buf(out_name)
                    if r["N"] == 1 or r["Cp"] == r["C"]:
                        if Nn * Ln > 65535:
                            raise _err("E_LOWERING",
                                       "Reshape %r: rows=%d > 65535" % (out_name, Nn * Ln),
                                       node=out_name, op="Reshape")
                        self._copy2d(r["buf"], ob, rows=Nn * Ln, copy=Cn,
                                     src_row=Cn, dst_row=Cp2)
                    elif Nn == r["N"]:
                        if Ln > 65535:
                            raise _err("E_LOWERING",
                                       "Reshape %r: rows per batch=%d > 65535" % (out_name, Ln),
                                       node=out_name, op="Reshape")
                        for m in range(r["N"]):
                            self._copy2d(r["buf"], ob, rows=Ln, copy=Cn,
                                         src_row=Cn, dst_row=Cp2,
                                         src_off=m * r["Cp"], dst_off=m * Ln * Cp2)
                    else:
                        raise _err("E_LOWERING",
                                   "Reshape %r: rank-2 %r -> rank-3 %r needs contiguous source rows "
                                   "(M=%d, C=%d, Cp=%d; N=%d)"
                                   % (out_name, list(in_shape), list(out_shape),
                                      r["N"], r["C"], r["Cp"], Nn),
                                   node=out_name, op="Reshape",
                                   hint="reshape to [N,L,C] before the channel padding is introduced")
                    self.ready[out_name] = {"buf": ob, "rank": 3, "N": Nn, "L": Ln,
                                            "C": Cn, "Cp": Cp2,
                                            "logical_shape": tuple(out_shape)}
                    self.notes.append("Reshape %r: NC %r -> NLC %r repacked via copy2d"
                                      % (out_name, list(in_shape), list(out_shape)))
                    return
            # Channel-group split view: [N,C,H,W] -> [N,g,m,H,W] (ShuffleNet
            # channel shuffle prologue; same NHWC physical buffer).
            if r["rank"] == 4 and len(out_shape) == 5 and out_shape[0] == r["N"] and \
                    int(out_shape[3]) == r["H"] and int(out_shape[4]) == r["W"] and \
                    int(out_shape[1]) > 0 and int(out_shape[2]) > 0 and \
                    int(out_shape[1]) * int(out_shape[2]) == r["C"]:
                nr = dict(r)
                nr.update({"rank": 5, "g": int(out_shape[1]), "m": int(out_shape[2]),
                           "logical_shape": tuple(out_shape)})
                self.ready[out_name] = nr
                return
            # Shuffle epilogue: [N,m,g,H,W] -> [N,C,H,W] (view of shuffled buffer).
            if r["rank"] == 5 and len(out_shape) == 4 and out_shape[0] == r["N"] and \
                    out_shape[1] == r["C"] and out_shape[2] == r["H"] and out_shape[3] == r["W"]:
                self.ready[out_name] = {"buf": r["buf"], "rank": 4, "N": r["N"],
                                        "H": r["H"], "W": r["W"], "C": r["C"], "Cp": r["Cp"],
                                        "logical_shape": tuple(out_shape)}
                return
            try:
                self.ready[out_name] = self._canon_ready(r, out_shape)
                return
            except ValueError:
                pass
            if r["rank"] == 4 and len(out_shape) == 2 and out_shape[0] == r["N"] \
                    and out_shape[1] == r["C"] * r["H"] * r["W"]:
                self.views[out_name] = {"kind": "flatten", "parent": inp,
                                        "dims": {"N": r["N"], "H": r["H"], "W": r["W"],
                                                 "C": r["C"], "Cp": r["Cp"]},
                                        "logical_shape": tuple(out_shape)}
                return
            # new symbolic chain from a materialized rank-4 buffer
            if r["rank"] == 4:
                ops = [("reshape", list(out_shape))]
                if self._try_pixel_shuffle(out_name, inp, ops, out_name, out_shape):
                    return
                self.views[out_name] = {"kind": "chain", "base": inp, "ops": ops,
                                        "logical_shape": out_shape,
                                        "op": "Reshape", "node": out_name}
                return
            raise _err("E_SHAPE_INFER",
                       "reshape %r: cannot map rank-%d buffer shape %r to %r"
                       % (out_name, r["rank"], list(in_shape), list(out_shape)),
                       node=out_name)
        if self._is_const(inp):
            arr = self._const_array(inp)
            if tuple(arr.shape) == out_shape or int(arr.size) == int(np.prod(out_shape)):
                self.views[out_name] = {"kind": "const_alias", "src": inp, "logical_shape": out_shape}
                return
        raise _err("E_LOWERING", "reshape %r: operand %r has no ready buffer or supported view"
                   % (out_name, inp_name), node=out_name, op="Reshape")

    def _try_pixel_shuffle(self, inp_name: str, base: str, ops: List[Tuple[str, Any]],
                           out_name: str, out_shape: Tuple[int, ...]) -> bool:
        """Recognise reshape[N,Cout,r,r,H,W] -> transpose[0,1,4,2,5,3] -> reshape[N,Cout,H*r,W*r]."""
        if len(ops) != 3 or ops[0][0] != "reshape" or ops[1][0] != "transpose" or ops[2][0] != "reshape":
            return False
        r6 = list(ops[0][1])
        perm = list(ops[1][1])
        rout = list(ops[2][1])
        if base not in self.ready or self.ready[base]["rank"] != 4:
            return False
        br = self.ready[base]
        if perm != [0, 1, 4, 2, 5, 3] or len(r6) != 6 or len(rout) != 4:
            return False
        bshape = tuple(self.graph.values[base].shape)
        if len(bshape) != 4:
            return False
        N, Cin, H, W = bshape
        if r6[0] != N or r6[4] != H or r6[5] != W:
            return False
        if r6[2] != r6[3] or r6[2] <= 0:
            return False
        r = r6[2]
        c_out = r6[1]
        if c_out * r * r != Cin:
            return False
        if rout != [N, c_out, H * r, W * r] or tuple(out_shape) != (N, c_out, H * r, W * r):
            return False
        self.views[out_name] = {"kind": "pixel_shuffle", "src": base, "r": r,
                                "c_out": c_out, "N": N, "H": H, "W": W,
                                "logical_shape": tuple(out_shape)}
        self.notes.append("pixel_shuffle: reshape+transpose+reshape recognised for %r (r=%d, C_out=%d)"
                          % (out_name, r, c_out))
        return True

    def _transpose_via_layout(self, out_name: str, r: Dict[str, Any],
                              dims: Sequence[int], q: Sequence[int],
                              perm: Sequence[int], out_shape: Tuple[int, ...],
                              out_nhwc: bool,
                              node_label: Optional[str] = None) -> Dict[str, Any]:
        """Materialise a channel-preserving Transpose via layout ops.

        The caller has validated the logical perm/shape and computed the
        physical permutation ``q``.  A dry-run catches layout-expansion
        failures (TMA-incompatible dims, copy2d node cap) as a structured
        ``E_LOWERING`` instead of letting ``SystemExit`` escape later.
        """
        tr = getattr(LO, "transpose", None) if LO is not None else None
        exp = getattr(LO, "expand_ir", None) if LO is not None else None
        if not callable(tr) or not callable(exp):
            raise _err("E_LOWERING",
                       "Transpose %r perm=%r requires xmnpu_layout_ops.transpose/expand_ir"
                       % (out_name, list(perm)), node=node_label or out_name,
                       op="Transpose",
                       hint="xmnpu_layout_ops is unavailable or incomplete in this environment")
        ob = self._out_buf(out_name) if out_name else self._scratch("transpose")
        dry_out = out_name or "transpose_out"
        try:
            exp({"inputs": [{"name": r["buf"]}],
                 "nodes": [{"op": "layout_transpose", "in": [r["buf"]], "out": dry_out,
                            "dims": [int(d) for d in dims], "perm": [int(a) for a in q],
                            "dtype": "f16"}]})
        except SystemExit as exc:
            raise _err("E_LOWERING",
                       "Transpose %r perm=%r layout expansion rejected: %s"
                       % (out_name, list(perm), exc), node=node_label or out_name,
                       op="Transpose",
                       hint="reduce tensor dims or use a supported layout view")
        try:
            tr(self, r["buf"], ob, [int(d) for d in dims], [int(a) for a in q], dtype="f16")
        except SystemExit as exc:
            raise _err("E_LOWERING",
                       "Transpose %r perm=%r layout materialisation rejected: %s"
                       % (out_name, list(perm), exc), node=node_label or out_name,
                       op="Transpose",
                       hint="reduce tensor dims or rewrite the graph")
        nr = dict(r)
        nr["buf"] = ob
        nr["logical_shape"] = tuple(out_shape)
        if len(out_shape) == 4:
            if out_nhwc:
                nr.update({"N": int(out_shape[0]), "H": int(out_shape[1]),
                           "W": int(out_shape[2]), "C": int(out_shape[3]),
                           "Cp": int(r["Cp"]), "nhwc": True})
            else:
                nr.update({"N": int(out_shape[0]), "C": int(out_shape[1]),
                           "H": int(out_shape[2]), "W": int(out_shape[3]),
                           "Cp": int(r["Cp"]), "nhwc": False})
            nr.pop("L", None)
        else:
            nr.update({"N": int(out_shape[0]), "L": int(out_shape[1]),
                       "C": int(out_shape[2]), "Cp": int(r["Cp"])})
            nr.pop("nhwc", None)
            nr.pop("H", None)
            nr.pop("W", None)
        self.stats["layout_ops"] += 1
        self.notes.append(
            "Transpose %r perm=%r lowered via xmnpu_layout_ops.transpose (physical q=%r)"
            % (out_name, list(perm), [int(a) for a in q]))
        return nr

    def _transpose_ncl_to_nlc(self, inp: str, out_name: str, r: Dict[str, Any],
                              out_shape: Tuple[int, ...],
                              node_label: Optional[str] = None) -> None:
        """NCL [N,C,L] (ncl1d) -> NLC [N,L,C], perm=[0,2,1]: zero-copy re-label.

        NCL physical NHWC [N,1,L,Cp] and NLC physical [N,L,Cp] hold the same
        bytes (N*L rows of Cp f16; channel c at offset c; padding channels
        zero), so this perm only re-labels the logical layout — no copy2d /
        layout op / new buffer.  Geometry is validated fail-closed via
        _ncl1d_geom (rank-4 lifted [N,C,1,L] or rank-3 GAP [N,C,1]).
        """
        in_shape = self._shape_of(inp)
        N, C, L, Cp, _L_phys = self._ncl1d_geom(r, in_shape, node_label or out_name, "Transpose")
        if tuple(out_shape) != (N, L, C):
            raise _err("E_LOWERING",
                       "rank-3 Transpose %r output shape %r does not match NCL->NLC "
                       "perm=[0,2,1] of %r" % (out_name, tuple(out_shape), in_shape),
                       node=node_label or out_name, op="Transpose")
        self.ready[out_name] = {"buf": r["buf"], "rank": 3, "N": N, "L": L, "C": C,
                                "Cp": Cp, "logical_shape": (N, L, C)}
        self.stats["transpose_ncl_nlc"] = self.stats.get("transpose_ncl_nlc", 0) + 1
        self.notes.append("Transpose %r: NCL [N,C,L] -> NLC [N,L,C] perm=[0,2,1] "
                          "(zero-copy physical [N,L,%d], channel padding zero)"
                          % (out_name, Cp))

    def _transpose_nlc_to_ncl(self, inp: str, out_name: str, r: Dict[str, Any],
                              out_shape: Tuple[int, ...],
                              node_label: Optional[str] = None) -> None:
        """NLC [N,L,C] -> NCL [N,C,L], perm=[0,2,1]: zero-copy re-label.

        The NLC physical buffer [N,L,Cp] is byte-identical to the NCL lifted
        physical NHWC [N,1,L,Cp], so the output re-uses the same buffer and is
        registered with the ncl1d lifted-ready contract (rank-4 [N,C,1,L],
        ncl_logical_shape=(N,C,L)) that Conv1d / BN1d / 1-D pool / Softmax(axis=1)
        NCL consumers expect.  No copy2d / layout op / new buffer.
        """
        in_shape = self._shape_of(inp)
        if len(in_shape) != 3 or tuple(in_shape) != (int(r["N"]), int(r["L"]), int(r["C"])):
            raise _err("E_LOWERING",
                       "rank-3 Transpose %r input metadata mismatch: logical_shape=%r "
                       "but NLC=(%d,%d,%d)" % (out_name, in_shape, r["N"], r["L"], r["C"]),
                       node=node_label or out_name, op="Transpose")
        N, L, C = (int(d) for d in in_shape)
        Cp = int(r["Cp"])
        if Cp != _align(C):
            raise _err("E_LOWERING",
                       "rank-3 Transpose %r channel layout mismatch (Cp=%d != align(%d))"
                       % (out_name, Cp, C), node=node_label or out_name, op="Transpose")
        if tuple(out_shape) != (N, C, L):
            raise _err("E_LOWERING",
                       "rank-3 Transpose %r output shape %r does not match NLC->NCL "
                       "perm=[0,2,1] of %r" % (out_name, tuple(out_shape), in_shape),
                       node=node_label or out_name, op="Transpose")
        self.ready[out_name] = {"buf": r["buf"], "rank": 4, "N": N, "H": 1, "W": L,
                                "C": C, "Cp": Cp, "logical_shape": (N, C, 1, L),
                                "ncl1d": True, "ncl_logical_shape": (N, C, L)}
        self.stats["transpose_ncl_nlc"] = self.stats.get("transpose_ncl_nlc", 0) + 1
        self.notes.append("Transpose %r: NLC [N,L,C] -> NCL [N,C,L] perm=[0,2,1] "
                          "(zero-copy lifted NHWC [N,1,L,%d], channel padding zero)"
                          % (out_name, Cp))

    def _lower_transpose(self, inp_name: str, out_name: str, perm: Sequence[int],
                         out_shape: Tuple[int, ...],
                         node_label: Optional[str] = None) -> None:
        inp = self._resolve(inp_name)
        if list(perm) == list(range(len(perm))):
            r = self._ensure_ready(inp) if inp in self.ready or inp in self.views else None
            if r is not None:
                self.ready[out_name] = self._canon_ready(r, out_shape)
                return
        if inp in self.views and self.views[inp]["kind"] == "chain":
            v = self.views[inp]
            ops = list(v["ops"]) + [("transpose", list(perm))]
            self.views[out_name] = {"kind": "chain", "base": v["base"], "ops": ops,
                                    "logical_shape": out_shape,
                                    "op": "Transpose", "node": node_label or out_name}
            return
        if inp in self.ready and self.ready[inp]["rank"] == 4:
            r = self.ready[inp]
            if r.get("ncl1d") and list(perm) == [0, 2, 1]:
                # NCL [N,C,L] lifted NHWC [N,1,L,Cp] -> NLC [N,L,C] physical
                # [N,L,Cp]: identical bytes, zero-copy logical re-label.
                self._transpose_ncl_to_nlc(inp, out_name, r, out_shape, node_label)
                return
            if r.get("nhwc") and list(perm) == [0, 3, 1, 2] and \
                    tuple(out_shape) == (r["N"], r["C"], r["H"], r["W"]):
                # NHWC logical view -> NCHW logical view (same NHWC physical buffer)
                nr = dict(r)
                nr["nhwc"] = False
                nr["logical_shape"] = tuple(out_shape)
                self.ready[out_name] = nr
                return
            if not r.get("nhwc") and list(perm) == [0, 2, 3, 1] and \
                    tuple(out_shape) == (r["N"], r["H"], r["W"], r["C"]):
                # NCHW logical buffer -> NHWC logical view (zero-copy view)
                nr = dict(r)
                nr["nhwc"] = True
                nr["logical_shape"] = tuple(out_shape)
                self.ready[out_name] = nr
                return
            p = [int(a) for a in perm]
            if not r.get("nhwc") and len(p) == 4 and p[1] == 1:
                # Logical NCHW -> NCHW with the channel axis still at index 1.
                # Only the physical N/H/W axes move, so channel padding Cp
                # remains valid and no boundary re-pack is required.
                in_shape = tuple(int(a) for a in r.get(
                    "logical_shape", (r["N"], r["C"], r["H"], r["W"])))
                N, H, W, C, Cp = int(r["N"]), int(r["H"]), int(r["W"]), int(r["C"]), int(r["Cp"])
                if tuple(in_shape) != (N, C, H, W):
                    raise _err("E_LOWERING",
                               "rank-4 Transpose %r input metadata mismatch: logical_shape=%r "
                               "but NCHW=(%d,%d,%d,%d)" % (out_name, in_shape, N, C, H, W),
                               node=node_label or out_name, op="Transpose")
                if sorted(p) != [0, 1, 2, 3]:
                    raise _err("E_LOWERING", "rank-4 Transpose %r has invalid perm=%r"
                               % (out_name, p), node=node_label or out_name, op="Transpose")
                if tuple(out_shape) != tuple(in_shape[a] for a in p):
                    raise _err("E_LOWERING",
                               "rank-4 Transpose %r output shape %r does not match perm=%r of %r"
                               % (out_name, tuple(out_shape), p, in_shape),
                               node=node_label or out_name, op="Transpose")
                phys = {0: 0, 1: 3, 2: 1, 3: 2}  # logical NCHW index -> physical NHWC index
                q = [phys[p[0]], phys[p[2]], phys[p[3]], 3]
                self.ready[out_name] = self._transpose_via_layout(
                    out_name, r, [N, H, W, Cp], q, p, tuple(out_shape), False,
                    node_label)
                return
            in_nhwc = bool(r.get("nhwc"))
            if len(p) == 4 and sorted(p) == [0, 1, 2, 3]:
                if in_nhwc and p[1] == 3:
                    # NHWC logical input -> NCHW logical input (channel at 1).
                    # Only N/H/W physical axes move; the channel stays last in
                    # the physical buffer so Cp remains valid.
                    in_shape = tuple(int(a) for a in r.get(
                        "logical_shape", (r["N"], r["H"], r["W"], r["C"])))
                    if in_shape != (int(r["N"]), int(r["H"]), int(r["W"]), int(r["C"])):
                        raise _err("E_LOWERING",
                                   "rank-4 Transpose %r input metadata mismatch: logical_shape=%r "
                                   "but NHWC=(%d,%d,%d,%d)"
                                   % (out_name, in_shape, r["N"], r["H"], r["W"], r["C"]),
                                   node=out_name, op="Transpose")
                    if tuple(out_shape) != tuple(in_shape[a] for a in p) or \
                            int(out_shape[1]) != int(r["C"]):
                        raise _err("E_LOWERING",
                                   "rank-4 Transpose %r output shape %r does not match perm=%r of %r"
                                   % (out_name, tuple(out_shape), p, in_shape),
                                   node=out_name, op="Transpose")
                    q = [p[0], p[2], p[3], 3]
                    self.ready[out_name] = self._transpose_via_layout(
                        out_name, r, [r["N"], r["H"], r["W"], r["Cp"]], q, p,
                        tuple(out_shape), False, node_label)
                    return
                if not in_nhwc and p[3] == 1:
                    # NCHW logical input -> NHWC logical output.  The channel
                    # moves to the output last axis; physical N/H/W axes move
                    # by the derived permutation and keep Cp.
                    in_shape = tuple(int(a) for a in r.get(
                        "logical_shape", (r["N"], r["C"], r["H"], r["W"])))
                    if in_shape != (int(r["N"]), int(r["C"]), int(r["H"]), int(r["W"])):
                        raise _err("E_LOWERING",
                                   "rank-4 Transpose %r input metadata mismatch: logical_shape=%r "
                                   "but NCHW=(%d,%d,%d,%d)"
                                   % (out_name, in_shape, r["N"], r["C"], r["H"], r["W"]),
                                   node=out_name, op="Transpose")
                    if tuple(out_shape) != tuple(in_shape[a] for a in p) or \
                            int(out_shape[3]) != int(r["C"]):
                        raise _err("E_LOWERING",
                                   "rank-4 Transpose %r output shape %r does not match perm=%r of %r"
                                   % (out_name, tuple(out_shape), p, in_shape),
                                   node=out_name, op="Transpose")
                    phys = {0: 0, 1: 3, 2: 1, 3: 2}
                    q = [phys[p[0]], phys[p[1]], phys[p[2]], 3]
                    self.ready[out_name] = self._transpose_via_layout(
                        out_name, r, [r["N"], r["H"], r["W"], r["Cp"]], q, p,
                        tuple(out_shape), True, node_label)
                    return
                if in_nhwc and p[3] == 3:
                    # NHWC logical input -> NHWC logical output (channel stays
                    # last; only spatial/batch physical axes move).
                    in_shape = tuple(int(a) for a in r.get(
                        "logical_shape", (r["N"], r["H"], r["W"], r["C"])))
                    if in_shape != (int(r["N"]), int(r["H"]), int(r["W"]), int(r["C"])):
                        raise _err("E_LOWERING",
                                   "rank-4 Transpose %r input metadata mismatch: logical_shape=%r "
                                   "but NHWC=(%d,%d,%d,%d)"
                                   % (out_name, in_shape, r["N"], r["H"], r["W"], r["C"]),
                                   node=out_name, op="Transpose")
                    if tuple(out_shape) != tuple(in_shape[a] for a in p) or \
                            int(out_shape[3]) != int(r["C"]):
                        raise _err("E_LOWERING",
                                   "rank-4 Transpose %r output shape %r does not match perm=%r of %r"
                                   % (out_name, tuple(out_shape), p, in_shape),
                                   node=out_name, op="Transpose")
                    q = [p[0], p[1], p[2], 3]
                    self.ready[out_name] = self._transpose_via_layout(
                        out_name, r, [r["N"], r["H"], r["W"], r["Cp"]], q, p,
                        tuple(out_shape), True, node_label)
                    return
            self.views[out_name] = {"kind": "chain", "base": inp,
                                    "ops": [("transpose", list(perm))],
                                    "logical_shape": out_shape,
                                    "op": "Transpose", "node": node_label or out_name}
            return
        if inp in self.ready and self.ready[inp]["rank"] == 3:
            r = self.ready[inp]
            if r.get("ncl1d") and list(perm) == [0, 2, 1]:
                # rank-3 NCL GAP [N,C,1] (physical [N,1,1,Cp]) -> NLC [N,1,C]
                # physical [N,1,Cp]: identical bytes, zero-copy re-label.
                self._transpose_ncl_to_nlc(inp, out_name, r, out_shape, node_label)
                return
            if not r.get("nhwc") and len(perm) == 3:
                p = [int(a) for a in perm]
                if sorted(p) == [0, 1, 2] and p[2] == 2:
                    # Rank-3 NLC keeps its channel as the last physical axis.
                    in_shape = tuple(int(a) for a in r.get(
                        "logical_shape", (r["N"], r["L"], r["C"])))
                    if in_shape != (int(r["N"]), int(r["L"]), int(r["C"])):
                        raise _err("E_LOWERING",
                                   "rank-3 Transpose %r input metadata mismatch: logical_shape=%r "
                                   "but NLC=(%d,%d,%d)"
                                   % (out_name, in_shape, r["N"], r["L"], r["C"]),
                                   node=out_name, op="Transpose")
                    if tuple(out_shape) != tuple(in_shape[a] for a in p) or \
                            int(out_shape[2]) != int(r["C"]):
                        raise _err("E_LOWERING",
                                   "rank-3 Transpose %r output shape %r does not match perm=%r of %r"
                                   % (out_name, tuple(out_shape), p, in_shape),
                                   node=out_name, op="Transpose")
                    self.ready[out_name] = self._transpose_via_layout(
                        out_name, r, [r["N"], r["L"], r["Cp"]], p, p,
                        tuple(out_shape), False, node_label)
                    return
                if p == [0, 2, 1] and not r.get("ncl1d"):
                    # NLC [N,L,C] physical [N,L,Cp] -> NCL [N,C,L] lifted NHWC
                    # [N,1,L,Cp]: identical bytes, zero-copy re-label to the
                    # ncl1d lifted-ready contract for downstream NCL consumers.
                    self._transpose_nlc_to_ncl(inp, out_name, r, out_shape, node_label)
                    return
        if inp in self.ready and self.ready[inp]["rank"] == 5:
            r = self.ready[inp]
            g, m = int(r.get("g", 0)), int(r.get("m", 0))
            if g > 0 and m > 0 and g * m == r["C"] and \
                    list(perm) == [0, 2, 1, 3, 4] and \
                    tuple(out_shape) == (r["N"], m, g, r["H"], r["W"]):
                # ShuffleNet channel shuffle: output channel co = (mi, gi)
                # (co = mi*g+gi) reads input channel cin = gi*m+mi
                # ((co % g)*m + co // g).  One copy2d per output channel
                # across all N*H*W pixels; padded channels stay zero.
                N, H, W, C, Cp = r["N"], r["H"], r["W"], r["C"], r["Cp"]
                rows = N * H * W
                ob = self._out_buf(out_name) if out_name else self._scratch("shuffle")
                for co in range(C):
                    cin = (co % g) * m + co // g
                    self._copy2d(r["buf"], ob, rows=rows, copy=1,
                                 src_row=Cp, dst_row=Cp, src_off=cin, dst_off=co)
                nr = dict(r)
                nr.update({"buf": ob, "shuffled": True, "logical_shape": tuple(out_shape)})
                self.ready[out_name] = nr
                self.stats["channel_shuffle"] += 1
                self.stats["layout_ops"] += 1
                self.notes.append("channel shuffle %r: [N,%d,%d,H,W] -> perm[0,2,1,3,4] "
                                  "(C=%d, %d copy2d nodes)" % (out_name, g, m, C, C))
                return
            raise _err("E_LOWERING",
                       "5-D Transpose %r perm=%r is not supported by P1 lowering (only ShuffleNet "
                       "channel shuffle [N,g,m,H,W] perm=[0,2,1,3,4])"
                       % (out_name, list(perm)), node=out_name, op="Transpose")
        raise _err("E_LOWERING",
                   "Transpose %r perm=%r is not supported by P1 lowering (only pixel-shuffle pattern "
                   "reshape->transpose[0,1,4,2,5,3]->reshape and GEMM flatten views)"
                   % (out_name, list(perm)), node=out_name, op="Transpose",
                   hint="wait for xmnpu_layout_ops generic transpose or rewrite the graph")

    # ------------------------------------------------------ materialization
    def _materialize_gap(self, name: str, v: Dict[str, Any]) -> None:
        r = v["ready"]
        N, H, W, C, Cp = r["N"], r["H"], r["W"], r["C"], r["Cp"]
        out_shape = tuple(v["logical_shape"])
        out = self._out_buf(name)
        self._emit_gap_pool(r, out, name)
        Cp_o = _align(C)
        if Cp_o != Cp:
            # impossible: GAP keeps channel count
            Cp_o = Cp
        if len(out_shape) == 2:
            rr = {"buf": out, "rank": 2, "N": N, "H": 1, "W": 1, "C": C, "Cp": Cp,
                  "logical_shape": out_shape}
        elif len(out_shape) == 3:
            # rank-3 NCL GAP output [N,C,1]: physical NHWC [N,1,1,Cp]; the ncl1d
            # marker lets _io_entry / boundary IO emit logical NCL [N,C,1].
            rr = {"buf": out, "rank": 3, "N": N, "H": 1, "W": 1, "L": 1, "C": C, "Cp": Cp,
                  "logical_shape": out_shape, "ncl1d": True,
                  "ncl_logical_shape": out_shape}
        else:
            rr = {"buf": out, "rank": 4, "N": N, "H": 1, "W": 1, "C": C, "Cp": Cp,
                  "logical_shape": out_shape}
        self.ready[name] = rr

    def _materialize_pixel_shuffle(self, name: str, v: Dict[str, Any], align: bool = True) -> None:
        base = v["src"]
        br = self._ensure_ready(base)
        N, H, W, Cp = br["N"], br["H"], br["W"], br["Cp"]
        r, c_out = int(v["r"]), int(v["c_out"])
        out_shape = tuple(v["logical_shape"])
        # final graph outputs may stay unpadded (Cp_out = c_out) so the host
        # boundary conversion handles the channel count from io_layout.
        Cp_out = _align(c_out) if align else int(c_out)
        Hr, Wr = H * r, W * r
        out = self._out_buf(name)
        lo = getattr(LO, "pixel_shuffle_nhwc", None) if LO is not None else None
        if callable(lo):
            # kc-elem layout op: outputs packed c_out channels [N,Hr,Wr,c_out]
            tmp = self._scratch("px_%s" % _sanitize(name))
            lo(self, br["buf"], tmp, N, H, W, c_out, r, dtype="f16", src_c=Cp)
            lpad = getattr(LO, "layout_channel_pad", None)
            if Cp_out == c_out:
                # move/copy to declared out buffer name is unnecessary: use tmp as out
                out = tmp
            elif callable(lpad):
                lpad(self, tmp, out, N, Hr, Wr, c_out, Cp_out, dtype="f16")
                self.stats["layout_ops"] += 1
            else:
                self._copy2d(tmp, out, rows=N * Hr * Wr, copy=c_out, src_row=c_out,
                             dst_row=Cp_out)
            self.stats["layout_ops"] += 1
            self.notes.append("pixel_shuffle %r lowered via xmnpu_layout_ops.pixel_shuffle_nhwc" % name)
        else:
            self._pixel_shuffle_fallback(br, v, out, out_shape)
            self.notes.append("pixel_shuffle %r lowered via gather+copy2d fallback" % name)
        self.ready[name] = {"buf": out, "rank": 4, "N": N, "H": Hr, "W": Wr,
                            "C": c_out, "Cp": Cp_out, "logical_shape": out_shape}

    def _pixel_shuffle_fallback(self, br: Dict[str, Any], v: Dict[str, Any], out: str,
                                out_shape: Tuple[int, ...]) -> None:
        N, H, W, Cp = br["N"], br["H"], br["W"], br["Cp"]
        r, c_out = int(v["r"]), int(v["c_out"])
        Cp_out = _align(c_out)
        Hr, Wr = H * r, W * r
        K = N * Hr * Wr * c_out
        # index array: output flat order n, oh, ow, co -> source flat element index
        n_idx = np.arange(N, dtype=np.int64).reshape(N, 1, 1, 1)
        oh = np.arange(Hr, dtype=np.int64).reshape(1, Hr, 1, 1)
        ow = np.arange(Wr, dtype=np.int64).reshape(1, 1, Wr, 1)
        co = np.arange(c_out, dtype=np.int64).reshape(1, 1, 1, c_out)
        src = (((n_idx * H + oh // r) * W + ow // r) * Cp
               + co * (r * r) + (oh % r) * r + (ow % r))
        idx = src.astype("<i4").reshape(-1)
        D = N * H * W * Cp
        packed = self._scratch("pxpk_%s" % _sanitize(out))
        self._emit("gather", [br["buf"]], packed, dtype="f16",
                   dims=[D], axis=0, K=int(K), idx_hex=idx.tobytes().hex())
        self.stats["gather_nodes"] += 1
        if Cp_out == c_out:
            # gather output buffer becomes the result (cannot rename); copy into out
            # to keep the declared output name (cheap memory copy via copy2d)
            self._copy2d(packed, out, rows=1, copy=int(K), src_row=int(K), dst_row=int(K))
        else:
            rows = N * Hr * Wr
            # packed rows [rows, c_out] -> out rows [rows, Cp_out] zero-init by copy2d
            self._copy2d(packed, out, rows=rows, copy=c_out, src_row=c_out,
                         dst_row=Cp_out)

    # ----------------------------------------------------------- gap pool
    def _emit_gap_pool(self, r: Dict[str, Any], out: str, label: str) -> None:
        """Global average pool over HxW for a rank-4 NHWC buffer -> [N,Cp]."""
        N, H, W, C, Cp = r["N"], r["H"], r["W"], r["C"], r["Cp"]
        k = H * W
        n_el = N * Cp
        if (POOL is not None and k <= 1024
                and self._try_emit_pool_node("gap_f16", r["buf"], out, N, H, W, C, Cp,
                                             H, W, 1, 1, 0, 0, 0, 0, 0)):
            self.notes.append("GlobalAveragePool %r lowered via xmnpu_kernels_pool gap_f16 "
                              "(f32 accumulation)" % label)
            return
        # slice gather per kernel offset, then tile_add tree, then scale 1/(H*W)
        slices: List[str] = []
        dims = [N, H * W, Cp]
        for h in range(H):
            for w in range(W):
                idx = np.array([h * W + w], dtype="<i4")
                b = self._scratch("gap_%s_%d_%d" % (_sanitize(label), h, w))
                self._emit("gather", [r["buf"]], b, dtype="f16", dims=dims, axis=1,
                           K=1, idx_hex=idx.tobytes().hex())
                self.stats["gather_nodes"] += 1
                slices.append(b)
        cur = self._tree_reduce("tile_add_f16", slices, n_el, "gap_%s_sum" % _sanitize(label))
        scale = self._materialize_scalar(1.0 / float(H * W), n_el)
        self._emit("tile_mul_f16", [cur, scale], out, len=int(n_el))
        self.stats["tile_ops"] += 1
        self.stats["pool_fallback"] += 1
        self.notes.append("GlobalAveragePool %r lowered via gather+tile_add fallback (f16 accumulation)" % label)

    def _tree_reduce(self, op: str, bufs: List[str], n_el: int, tag: str) -> str:
        cur = list(bufs)
        while len(cur) > 1:
            nxt = []
            for j in range(0, len(cur), 2):
                if j + 1 < len(cur):
                    b = self._scratch("%s_r%d_%d" % (_sanitize(tag), len(cur), j))
                    self._emit(op, [cur[j], cur[j + 1]], b, len=int(n_el))
                    self.stats["tile_ops"] += 1
                    nxt.append(b)
                else:
                    nxt.append(cur[j])
            cur = nxt
        if not cur:
            raise _err("E_LOWERING", "empty reduce set for %r" % (tag,))
        return cur[0]

    # ------------------------------------------------------------- emitters
    def _bias_broadcast(self, x_buf: str, bias_f32: np.ndarray, rows: int, Cp: int,
                        out_buf: str, tag: str) -> str:
        """Add per-channel bias (length Cp, f16-rounded) to x [rows, Cp]."""
        b16 = np.asarray(bias_f32, dtype=np.float32).reshape(-1)
        if b16.size < Cp:
            b16 = np.concatenate([b16, np.zeros(Cp - b16.size, dtype=np.float32)])
        b16 = b16[:Cp].astype(F16)
        if not np.any(b16):
            # still need a buffer with this name for the output value
            n = int(rows * Cp)
            self._copy2d(x_buf, out_buf, rows=1, copy=n, src_row=n, dst_row=n)
            return out_buf
        bfull = self._materialize_vector_repeat(b16, rows, tag="bias_" + tag)
        self._emit("tile_add_f16", [x_buf, bfull], out_buf, len=int(rows * Cp))
        self.stats["tile_ops"] += 1
        return out_buf

    def _broadcast_nonconst(self, src_name: str, src_r: dict, out_shape: Tuple[int, ...],
                            out_r_template: dict, label: str, op: str) -> str:
        """Materialize a non-const ready buffer to match out_shape via copy2d.

        Supports the broadcast patterns needed for LayerNorm-style graphs:
        rank-2 [N,C] target: src [1,C] (row repeat), src [N,1] (channel scalar per row),
                             src [1,1] (scalar).
        rank-3 [N,L,C] target: src [1,1,C], [1,L,C], [N,1,C], [1,1,1].
        rank-4 [N,C,H,W] target: src [1,C,1,1], [N,C,1,1], [1,1,1,1].
        No stride-0 TMA is used.
        """
        src_shape = tuple(int(d) for d in src_r["logical_shape"])
        dst_shape = tuple(int(d) for d in out_shape)
        if src_shape == dst_shape:
            return src_r["buf"]
        if len(src_shape) != len(dst_shape):
            raise _err("E_LOWERING",
                       "%s %r: non-const broadcast rank mismatch %r -> %r"
                       % (op, label, list(src_shape), list(dst_shape)),
                       node=label, op=op)
        # Validate broadcastability.
        for sd, dd in zip(src_shape, dst_shape):
            if sd != dd and sd != 1:
                raise _err("E_LOWERING",
                           "%s %r: non-const operand shape %r not broadcastable to %r"
                           % (op, label, list(src_shape), list(dst_shape)),
                           node=label, op=op)
        src_buf = src_r["buf"]
        rank = len(dst_shape)

        # Rank-2 [N,C]
        if rank == 2:
            N, C = dst_shape
            sN, sC = src_shape
            Cp = _align(C)
            src_Cp = int(src_r["Cp"])
            if sN == 1 and sC == 1:
                # [1,1] -> [N,C]: scalar replicated to every element.
                tmp1 = self._unique("bc1_%s" % _sanitize(label))
                self._copy2d(src_buf, tmp1, rows=1, copy=1, src_row=src_Cp, dst_row=1)
                row = self._zero_buf(Cp * 2)
                rowbuf = self._unique("bcr_%s" % _sanitize(label))
                self._copy2d(row, rowbuf, rows=1, copy=Cp, src_row=Cp, dst_row=Cp)
                for ci in range(C):
                    self._copy2d(tmp1, rowbuf, rows=1, copy=1, src_row=1, dst_row=Cp,
                                 src_off=0, dst_off=ci)
                out = self._unique("bc_%s" % _sanitize(label))
                self._copy2d(rowbuf, out, rows=1, copy=Cp, src_row=Cp, dst_row=Cp)
                cur_rows = 1
                while cur_rows < N:
                    take = min(cur_rows, N - cur_rows)
                    self._copy2d(out, out, rows=take, copy=Cp,
                                 src_row=Cp, dst_row=Cp,
                                 src_off=0, dst_off=cur_rows * Cp)
                    cur_rows += take
                return out
            if sN == 1 and sC == C:
                # [1,C] -> [N,C]: repeat row 0
                out = self._unique("bc_%s" % _sanitize(label))
                # seed row 0
                self._copy2d(src_buf, out, rows=1, copy=Cp, src_row=src_Cp, dst_row=Cp)
                cur_rows = 1
                while cur_rows < N:
                    take = min(cur_rows, N - cur_rows)
                    self._copy2d(out, out, rows=take, copy=Cp,
                                 src_row=Cp, dst_row=Cp,
                                 src_off=0, dst_off=cur_rows * Cp)
                    cur_rows += take
                return out
            if sN == N and sC == 1:
                # [N,1] -> [N,C]: per-row scalar replicated to C channels.
                # Extract each scalar then build full row. For large N*C this is many nodes,
                # but N and C are small in LN cases.
                out = self._zero_buf(N * Cp * 2)
                dst = self._unique("bc_%s" % _sanitize(label))
                self._copy2d(out, dst, rows=N, copy=Cp, src_row=Cp, dst_row=Cp)
                # For each row, copy its scalar (col0) to all C cols.
                # Do it by: copy src row i col0 to tmp1, then copy tmp1 to dst row i col c.
                # This is O(N*C) nodes - acceptable for small LN shapes.
                for ni in range(N):
                    tmp1 = self._unique("bc1_%s_%d" % (_sanitize(label), ni))
                    self._copy2d(src_buf, tmp1, rows=1, copy=1, src_row=src_Cp, dst_row=1,
                                 src_off=ni * src_Cp, dst_off=0)
                    for ci in range(C):
                        self._copy2d(tmp1, dst, rows=1, copy=1, src_row=1, dst_row=Cp,
                                     src_off=0, dst_off=ni * Cp + ci)
                return dst
            raise _err("E_LOWERING",
                       "%s %r: unsupported non-const rank-2 broadcast %r -> %r"
                       % (op, label, list(src_shape), list(dst_shape)),
                       node=label, op=op)

        # Rank-3 [N,L,C]
        if rank == 3:
            N, L, C = dst_shape
            sN, sL, sC = src_shape
            Cp = _align(C)
            src_Cp = int(src_r["Cp"])
            # Normalize to row view [N*L, Cp]
            if sL == 1 and sC == 1 and sN in (1, N):
                # [N,1,1] / [1,1,1] -> [N,L,C]: scalar-per-batch broadcast
                # (LayerNorm axis=1 reduced mean/invstd over C,L).
                out = self._zero_buf(N * L * Cp * 2)
                dst = self._unique("bc_%s" % _sanitize(label))
                self._copy2d(out, dst, rows=N * L, copy=Cp, src_row=Cp, dst_row=Cp)
                for ni in range(N):
                    sc = self._unique("bcsc_%s_%d" % (_sanitize(label), ni))
                    src_row_off = (0 if sN == 1 else ni) * src_Cp
                    self._copy2d(src_buf, sc, rows=1, copy=1, src_row=src_Cp, dst_row=1,
                                 src_off=src_row_off, dst_off=0)
                    base = ni * L * Cp
                    for ci in range(C):
                        self._copy2d(sc, dst, rows=1, copy=1, src_row=1, dst_row=Cp,
                                     src_off=0, dst_off=base + ci)
                cur = 1
                while cur < L:
                    take = min(cur, L - cur)
                    for ni in range(N):
                        base = ni * L * Cp
                        self._copy2d(dst, dst, rows=take, copy=Cp, src_row=Cp, dst_row=Cp,
                                     src_off=base, dst_off=base + cur * Cp)
                    cur += take
                return dst
            if sN == 1 and sL == 1 and sC == C:
                # [1,1,C] -> [N,L,C]: repeat one row
                out = self._unique("bc_%s" % _sanitize(label))
                self._copy2d(src_buf, out, rows=1, copy=Cp, src_row=src_Cp, dst_row=Cp)
                cur_rows = 1
                total_rows = N * L
                while cur_rows < total_rows:
                    take = min(cur_rows, total_rows - cur_rows)
                    self._copy2d(out, out, rows=take, copy=Cp,
                                 src_row=Cp, dst_row=Cp,
                                 src_off=0, dst_off=cur_rows * Cp)
                    cur_rows += take
                return out
            if sN == 1 and sL == L and sC == C:
                # [1,L,C] -> [N,L,C]: repeat block of L rows per batch
                out = self._unique("bc_%s" % _sanitize(label))
                self._copy2d(src_buf, out, rows=L, copy=Cp, src_row=src_Cp, dst_row=Cp)
                for ni in range(1, N):
                    self._copy2d(out, out, rows=L, copy=Cp,
                                 src_row=Cp, dst_row=Cp,
                                 src_off=0, dst_off=ni * L * Cp)
                return out
            if sN == N and sL == 1 and sC == C:
                # [N,1,C] -> [N,L,C]: repeat each row L times within batch
                out = self._unique("bc_%s" % _sanitize(label))
                for ni in range(N):
                    # copy src row ni to dst block ni*L
                    self._copy2d(src_buf, out, rows=1, copy=Cp, src_row=src_Cp, dst_row=Cp,
                                 src_off=ni * src_Cp, dst_off=ni * L * Cp)
                    cur_rows = 1
                    while cur_rows < L:
                        take = min(cur_rows, L - cur_rows)
                        self._copy2d(out, out, rows=take, copy=Cp,
                                     src_row=Cp, dst_row=Cp,
                                     src_off=ni * L * Cp, dst_off=ni * L * Cp + cur_rows * Cp)
                        cur_rows += take
                return out
            if sN == N and sL == L and sC == 1:
                # [N,L,1] -> [N,L,C]: per-row scalar to all channels
                total_rows = N * L
                out = self._zero_buf(total_rows * Cp * 2)
                dst = self._unique("bc_%s" % _sanitize(label))
                self._copy2d(out, dst, rows=total_rows, copy=Cp, src_row=Cp, dst_row=Cp)
                for ri in range(total_rows):
                    tmp1 = self._unique("bc1_%s_%d" % (_sanitize(label), ri))
                    self._copy2d(src_buf, tmp1, rows=1, copy=1, src_row=src_Cp, dst_row=1,
                                 src_off=ri * src_Cp, dst_off=0)
                    for ci in range(C):
                        self._copy2d(tmp1, dst, rows=1, copy=1, src_row=1, dst_row=Cp,
                                     src_off=0, dst_off=ri * Cp + ci)
                return dst
            raise _err("E_LOWERING",
                       "%s %r: unsupported non-const rank-3 broadcast %r -> %r"
                       % (op, label, list(src_shape), list(dst_shape)),
                       node=label, op=op)

        # Rank-4 [N,C,H,W] physical [N,H,W,Cp]
        if rank == 4:
            N, C, H, W = dst_shape
            sN, sC, sH, sW = src_shape
            Cp = _align(C)
            src_Cp = int(src_r["Cp"])
            total_rows = N * H * W
            if sN == 1 and sC == C and sH == 1 and sW == 1:
                # [1,C,1,1] -> [N,C,H,W]: same channel vector for every spatial row
                out = self._unique("bc_%s" % _sanitize(label))
                self._copy2d(src_buf, out, rows=1, copy=Cp, src_row=src_Cp, dst_row=Cp)
                cur_rows = 1
                while cur_rows < total_rows:
                    take = min(cur_rows, total_rows - cur_rows)
                    self._copy2d(out, out, rows=take, copy=Cp,
                                 src_row=Cp, dst_row=Cp,
                                 src_off=0, dst_off=cur_rows * Cp)
                    cur_rows += take
                return out
            if sN == N and sC == C and sH == 1 and sW == 1:
                # [N,C,1,1] -> [N,C,H,W]: per-batch vector repeated over H*W
                out = self._unique("bc_%s" % _sanitize(label))
                for ni in range(N):
                    self._copy2d(src_buf, out, rows=1, copy=Cp, src_row=src_Cp, dst_row=Cp,
                                 src_off=ni * src_Cp, dst_off=ni * H * W * Cp)
                    cur_rows = 1
                    block = H * W
                    while cur_rows < block:
                        take = min(cur_rows, block - cur_rows)
                        self._copy2d(out, out, rows=take, copy=Cp,
                                     src_row=Cp, dst_row=Cp,
                                     src_off=ni * block * Cp,
                                     dst_off=ni * block * Cp + cur_rows * Cp)
                        cur_rows += take
                return out
            if sN == 1 and sC == 1 and sH == 1 and sW == 1:
                # scalar [1,1,1,1]
                tmp1 = self._unique("bc1_%s" % _sanitize(label))
                self._copy2d(src_buf, tmp1, rows=1, copy=1, src_row=src_Cp, dst_row=1)
                zrow = self._zero_buf(Cp * 2)
                row1 = self._unique("bcr_%s" % _sanitize(label))
                self._copy2d(zrow, row1, rows=1, copy=Cp, src_row=Cp, dst_row=Cp)
                # replicate scalar across C channels
                for ci in range(C):
                    self._copy2d(tmp1, row1, rows=1, copy=1, src_row=1, dst_row=Cp,
                                 src_off=0, dst_off=ci)
                out = self._unique("bc_%s" % _sanitize(label))
                self._copy2d(row1, out, rows=1, copy=Cp, src_row=Cp, dst_row=Cp)
                cur_rows = 1
                while cur_rows < total_rows:
                    take = min(cur_rows, total_rows - cur_rows)
                    self._copy2d(out, out, rows=take, copy=Cp,
                                 src_row=Cp, dst_row=Cp,
                                 src_off=0, dst_off=cur_rows * Cp)
                    cur_rows += take
                return out
            raise _err("E_LOWERING",
                       "%s %r: unsupported non-const rank-4 broadcast %r -> %r"
                       % (op, label, list(src_shape), list(dst_shape)),
                       node=label, op=op)

        raise _err("E_LOWERING",
                   "%s %r: non-const broadcast for rank %d not supported (%r -> %r)"
                   % (op, label, rank, list(src_shape), list(dst_shape)),
                   node=label, op=op)

    def _ncl1d_broadcast(self, src_name: str, src_r: dict, out_shape: Tuple[int, ...],
                         N: int, C: int, L: int, Cp: int, label: str, op: str) -> str:
        """Materialize a non-const ncl1d operand to the rank-3 NCL output layout.

        Minimal LayerNorm-style rank-3 NCL broadcast: operand logical NCL shape has
        channel dim == C (same Cp) and broadcasts over batch and/or length, i.e.
        [N,C,1] or [1,C,1] -> [N,C,L]. Physical layout is NHWC [N,1,L,Cp]; the
        operand holds N (or 1) rows of Cp replicated across the L length rows of
        each batch block via copy2d (no stride-0 TMA).
        """
        src_shape = tuple(int(d) for d in src_r["logical_shape"])
        ncl_shape = tuple(int(d) for d in src_r.get("ncl_logical_shape", src_shape))
        src_buf = src_r["buf"]
        src_Cp = int(src_r["Cp"])
        if len(ncl_shape) == 3 and ncl_shape[1] == 1 and ncl_shape[2] == 1:
            # [N,1,1] / [1,1,1] -> [N,C,L]: a scalar per batch (the LayerNorm
            # axis=1 mean/invstd case, reduced over the (C,L) axes).  The
            # source physical buffer has Cp=align(1) and carries the scalar in
            # column 0 of each batch row; replicate it over all C columns and
            # L positions.  Column 0..Cp-1 are all filled (padding columns are
            # harmless and keep the physical layout consistent).
            out = self._unique("bc_%s" % _sanitize(label))
            sN = ncl_shape[0]
            if sN not in (1, N):
                raise _err("E_SHAPE_INFER",
                           "%s %r: ncl1d scalar-per-batch operand %r does not match output "
                           "batch N=%d" % (op, label, list(ncl_shape), N),
                           node=label, op=op)

            def _fill_batch_row(ni: int, sc: str) -> None:
                base = ni * L * Cp
                for c in range(Cp):
                    self._copy2d(sc, out, rows=1, copy=1, src_row=1, dst_row=Cp,
                                 src_off=0, dst_off=base + c)
                cur = 1
                while cur < L:
                    take = min(cur, L - cur)
                    self._copy2d(out, out, rows=take, copy=Cp, src_row=Cp, dst_row=Cp,
                                 src_off=base, dst_off=base + cur * Cp)
                    cur += take

            sc0 = self._unique("bcsc_%s" % _sanitize(label))
            self._copy2d(src_buf, sc0, rows=1, copy=1, src_row=src_Cp, dst_row=1,
                         src_off=0, dst_off=0)
            for ni in range(1 if sN == 1 else sN):
                sc = sc0 if ni == 0 else None
                if sc is None:
                    sc = self._unique("bcsc_%s_%d" % (_sanitize(label), ni))
                    self._copy2d(src_buf, sc, rows=1, copy=1, src_row=src_Cp, dst_row=1,
                                 src_off=ni * src_Cp, dst_off=0)
                if sN == 1 and ni > 0:
                    # whole batch block copied from batch 0 below
                    break
                _fill_batch_row(ni, sc)
            if sN == 1:
                for ni in range(1, N):
                    self._copy2d(out, out, rows=L, copy=Cp, src_row=Cp, dst_row=Cp,
                                 src_off=0, dst_off=ni * L * Cp)
            return out
        if src_Cp != Cp:
            raise _err("E_LOWERING",
                       "%s %r: ncl1d broadcast operand %r Cp=%d != output Cp=%d"
                       % (op, label, src_name, src_Cp, Cp),
                       node=label, op=op)
        out = self._unique("bc_%s" % _sanitize(label))
        sN = src_shape[0]
        if sN == 1:
            # [1,C,1] -> [N,C,L]: replicate the single row across every batch block,
            # then fill each block's L length rows by doubling from its row 0.
            self._copy2d(src_buf, out, rows=1, copy=Cp, src_row=src_Cp, dst_row=Cp)
            for ni in range(1, N):
                self._copy2d(out, out, rows=1, copy=Cp, src_row=Cp, dst_row=Cp,
                             src_off=0, dst_off=ni * L * Cp)
            cur_rows = 1
            while cur_rows < L:
                take = min(cur_rows, L - cur_rows)
                for ni in range(N):
                    self._copy2d(out, out, rows=take, copy=Cp, src_row=Cp, dst_row=Cp,
                                 src_off=ni * L * Cp, dst_off=ni * L * Cp + cur_rows * Cp)
                cur_rows += take
            return out
        # [N,C,1] -> [N,C,L]: per-batch row replicated over the L length rows.
        for ni in range(N):
            self._copy2d(src_buf, out, rows=1, copy=Cp, src_row=src_Cp, dst_row=Cp,
                         src_off=ni * src_Cp, dst_off=ni * L * Cp)
            cur_rows = 1
            while cur_rows < L:
                take = min(cur_rows, L - cur_rows)
                self._copy2d(out, out, rows=take, copy=Cp, src_row=Cp, dst_row=Cp,
                             src_off=ni * L * Cp, dst_off=ni * L * Cp + cur_rows * Cp)
                cur_rows += take
        return out

    def _ncl1d_const_bias_buf(self, node: Node, operand: str, arr: np.ndarray,
                              out_shape: Tuple[int, ...], N: int, C: int, L: int,
                              Cp: int) -> str:
        """Materialise a rank-3 NCL constant operand to a full physical f16 buffer.

        Stage B channel-bias broadcast (unchanged): constants of shape ``[C,1]``
        or ``[1,C,1]`` that ONNX broadcasts onto the NCL output ``[N,C,L]`` —
        one bias value per channel, replicated across N and L.

        Stage C position/batch broadcast (constants only): ``[C,L]`` /
        ``[1,C,L]`` (per-channel position bias, broadcast along N), ``[1,1,L]``
        and rank-1 ``[L]`` (per-position bias, broadcast along N and C — the
        LayerNorm axis=-1 Scale/B case) and ``[N,C,1]`` with N>1 (per-batch
        per-channel bias, broadcast along L).  The physical buffer
        is NHWC ``[N,1,L,Cp]`` (row-major: N*L rows of Cp f16); each row holds
        the C values for that (n,l) followed by (Cp-C) zero padding, matching
        the zero-pad convention of ``_full_from_const_array``.  Materialisation
        builds a small row block and tiles/repeats it into the full buffer
        (cached hex buffer via ``_materialize_rows_block``); no new
        kernel/ELF/runtime/plan ABI, no stride-0 TMA.

        Fail-closed for everything else: scalar constants (size 1) keep the
        existing scalar path; any other non-scalar shape (e.g. ``[1,L]``,
        rank-1 ``[C]`` with C!=L, ``[N,1,1]``, ``[C,L']`` with L'!=L, rank-4/5) raises
        E_LOWERING/E_SHAPE_INFER with a structured diagnostic — never a silent
        wrong broadcast or truncation.  Dynamic (non-const) operands carrying
        these logical shapes are not implemented and fail closed upstream
        (mixed-layout / rank-mismatch diagnostics in ``_lower_elementwise``).
        """
        label = node.name or node.outputs[0]
        shp = tuple(int(d) for d in arr.shape)
        a = np.asarray(arr, dtype=np.float32)
        tag = "nclbc_" + _sanitize(node.outputs[0])

        # --- channel bias (Stage B, behaviour unchanged): [C,1] / [1,C,1] ---
        ch = None
        if len(shp) == 2 and shp[1] == 1:
            ch = shp[0]
        elif len(shp) == 3 and shp[0] == 1 and shp[2] == 1:
            ch = shp[1]
        if ch is not None:
            if ch != C:
                raise _err("E_SHAPE_INFER",
                           "elementwise %s %r: channel-bias constant %r shape %r has C=%d but the "
                           "output NCL shape is %r (channel count mismatch)"
                           % (node.op, label, operand, list(shp), ch, list(out_shape)),
                           node=label, op=node.op)
            vals = a.reshape(-1).astype(np.float16)
            row = np.zeros(Cp, dtype=np.float16)
            row[:C] = vals
            return self._materialize_vector_repeat(row, N * L, tag)

        # --- position/batch bias (Stage C, constants only) ---
        block = None
        mode = None
        times_override = None
        if len(shp) == 2 and shp == (C, L) and L > 1:
            # [C,L]: physical row l = bias[:, l], tiled over the N batches.
            block = np.zeros((L, Cp), dtype=np.float16)
            block[:, :C] = a.T.astype(np.float16)
            mode = "tile"
        elif len(shp) == 3 and shp == (1, C, L) and L > 1:
            # [1,C,L]: same values as [C,L], broadcast along N.
            block = np.zeros((L, Cp), dtype=np.float16)
            block[:, :C] = a.reshape(C, L).T.astype(np.float16)
            mode = "tile"
        elif len(shp) == 3 and shp == (1, 1, L) and L > 1:
            # [1,1,L]: physical row l = bias[l] replicated over C, tiled over N.
            block = np.zeros((L, Cp), dtype=np.float16)
            block[:, :C] = np.broadcast_to(a.reshape(L, 1), (L, C)).astype(np.float16)
            mode = "tile"
        elif len(shp) == 1 and shp[0] == L and L > 1:
            # [L] (rank-1 position bias, LayerNorm axis=-1 Scale/B): ONNX right-aligns
            # it to [1,1,L], i.e. one value per length position replicated over C and
            # tiled over N. Same physical layout as [1,1,L].
            block = np.zeros((L, Cp), dtype=np.float16)
            block[:, :C] = np.broadcast_to(a.reshape(L, 1), (L, C)).astype(np.float16)
            mode = "tile"
        elif len(shp) == 3 and shp == (N, C, 1) and N > 1:
            # [N,C,1]: physical row n = bias[n, :], each row repeated over L.
            block = np.zeros((N, Cp), dtype=np.float16)
            block[:, :C] = a.reshape(N, C).astype(np.float16)
            mode = "repeat"
        elif len(shp) == 3 and shp == (N, C, L):
            # [N,C,L] exact full-shape constant: physical row (n,l) = a[n,:,l]
            # (NHWC).  This is the LayerNorm axis=1 Scale/B shape.
            block = np.zeros((N * L, Cp), dtype=np.float16)
            block[:, :C] = a.transpose(0, 2, 1).reshape(N * L, C).astype(np.float16)
            mode = "tile"
            times_override = 1
        if block is None:
            raise _err("E_LOWERING",
                       "elementwise %s %r: constant operand %r shape %r cannot be broadcast "
                       "on a rank-3 NCL output %r (supported constants: scalar, channel-bias "
                       "[C,1]/[1,C,1], position-bias [L]/[C,L]/[1,C,L]/[1,1,L], batch-bias "
                       "[N,C,1] with N matching the output batch; other shapes and dynamic "
                       "operands are not implemented)"
                       % (node.op, label, operand, list(shp), list(out_shape)),
                       node=label, op=node.op)
        times = times_override if times_override is not None else (
            N if mode == "tile" else L)
        return self._materialize_rows_block(block, times, mode, tag)

    def _lower_elementwise(self, idx: int, node: Node) -> None:
        out = node.outputs[0]
        out_shape = self._shape_of(out)
        in_names = list(node.inputs)
        if node.op in ("Max", "Min"):
            if len(in_names) < 2:
                raise _err("E_LOWERING", "elementwise %s requires at least 2 inputs" % node.op,
                           node=node.name or out, op=node.op)
        elif len(in_names) != 2:
            raise _err("E_LOWERING", "elementwise %s requires exactly 2 inputs, got %d"
                       % (node.op, len(in_names)), node=node.name or out, op=node.op)
        # rank-3 NCL context: an operand ready carrying the ncl1d marker means the
        # graph value is logical [N,C,L] (physical NHWC [N,1,L,Cp]). Detect it up
        # front so the shape decomposition and operand handling stay NCL-consistent.
        ncl1d_ctx = False
        if len(out_shape) == 3:
            for operand in in_names:
                if self._is_const(operand) and self._resolve(operand) not in self.ready \
                        and self._resolve(operand) not in self.views:
                    continue
                if self._ensure_ready(operand).get("ncl1d"):
                    ncl1d_ctx = True
                    break
        if len(out_shape) == 4:
            N, C, H, W = out_shape
            L = 1
            Cp = _align(C)
            n_el = N * H * W * Cp
        elif len(out_shape) == 3:
            if ncl1d_ctx:
                N, C, L = out_shape
            else:
                N, L, C = out_shape
            H = W = 1
            Cp = _align(C)
            n_el = N * L * Cp
        elif len(out_shape) == 2:
            N, C = out_shape
            L = 1
            H = W = 1
            Cp = _align(C)
            n_el = N * Cp
        else:
            raise _err("E_LOWERING", "elementwise %s output %r rank=%d unsupported"
                       % (node.op, out, len(out_shape)), node=node.name or out, op=node.op)
        bufs = []
        for operand in in_names:
            if self._is_const(operand) and self._resolve(operand) not in self.ready and self._resolve(operand) not in self.views:
                arr = self._const_array(operand)
                if ncl1d_ctx and arr.size > 1:
                    # Stage B/C: constant broadcast on a rank-3 NCL output —
                    # channel-bias [C,1]/[1,C,1], position-bias [C,L]/[1,C,L]/
                    # [1,1,L], batch-bias [N,C,1] (N>1); every other non-scalar
                    # shape fails closed inside the helper.
                    buf = self._ncl1d_const_bias_buf(node, operand, arr, out_shape, N, C, L, Cp)
                else:
                    try:
                        np.broadcast_shapes(tuple(arr.shape), out_shape)
                    except Exception:
                        raise _err("E_SHAPE_INFER", "elementwise %s: operand %r shape %r not broadcastable to %r"
                                   % (node.op, operand, list(arr.shape), list(out_shape)),
                                   node=node.name or out, op=node.op)
                    buf = self._full_from_const_array(arr, out_shape, n_el, Cp, "bc_" + _sanitize(out))
            else:
                r = self._ensure_ready(operand)
                in_shape = tuple(int(d) for d in self._shape_of(self._resolve(operand)))
                # Exact shape/layout match: use directly.
                exact = False
                if len(out_shape) == 4:
                    exact = (r.get("rank") == 4 and r["N"] == N and r["H"] == H and r["W"] == W
                             and r["Cp"] == Cp and in_shape == out_shape and not r.get("nhwc"))
                elif len(out_shape) == 3:
                    if ncl1d_ctx:
                        if not r.get("ncl1d"):
                            raise _err("E_LOWERING",
                                       "elementwise %s %r: rank-3 NCL output requires an ncl1d "
                                       "operand, got %r with logical %r (mixed NLC/NCL layout)"
                                       % (node.op, node.name or out, operand, list(in_shape)),
                                       node=node.name or out, op=node.op)
                        ncl_logical = tuple(int(d) for d in r.get("ncl_logical_shape", ()))
                        ncl_bcast_buf = None
                        if ncl_logical != tuple(out_shape):
                            # Minimal rank-3 NCL broadcast (LayerNorm axis=-1): the
                            # operand channel dim must equal the output C (same Cp)
                            # and broadcast over batch and/or length — i.e.
                            # [N,C,1] or [1,C,1] -> [N,C,L]. Covers mean/invstd
                            # reduction outputs. Everything else fails closed.
                            if (len(ncl_logical) == 3 and ncl_logical[1] in (C, 1)
                                    and ncl_logical[0] in (N, 1) and ncl_logical[2] == 1):
                                ncl_bcast_buf = self._ncl1d_broadcast(
                                    operand, r, out_shape, N, C, L, Cp,
                                    node.name or out, node.op)
                            else:
                                raise _err("E_SHAPE_INFER",
                                           "elementwise %s %r: ncl1d operand %r logical NCL %r does "
                                           "not match output %r (rank-3 NCL elementwise supports only "
                                           "[N,C,1]/[1,C,1]/[N,1,1]/[1,1,1] -> [N,C,L] broadcast)"
                                           % (node.op, node.name or out, operand, list(ncl_logical),
                                              list(out_shape)),
                                           node=node.name or out, op=node.op)
                        if ncl_bcast_buf is not None:
                            bufs.append(ncl_bcast_buf)
                            continue
                        if r["rank"] == 4:
                            if (int(r["N"]), int(r["H"]), int(r["W"]), int(r["C"]),
                                int(r["Cp"])) != (N, 1, L, C, Cp):
                                raise _err("E_LOWERING",
                                           "elementwise %s %r: ncl1d operand %r phys "
                                           "[N=%d,H=%d,W=%d,C=%d,Cp=%d] does not match output NCL %r"
                                           % (node.op, node.name or out, operand, int(r["N"]),
                                              int(r["H"]), int(r["W"]), int(r["C"]), int(r["Cp"]),
                                              list(out_shape)),
                                           node=node.name or out, op=node.op)
                        elif r["rank"] == 3:
                            if (int(r["N"]), int(r["H"]), int(r["W"]), int(r["L"]),
                                int(r["C"]), int(r["Cp"])) != (N, 1, 1, 1, C, Cp):
                                raise _err("E_LOWERING",
                                           "elementwise %s %r: ncl1d GAP operand %r phys "
                                           "[N=%d,C=%d,Cp=%d] does not match output NCL %r"
                                           % (node.op, node.name or out, operand, int(r["N"]),
                                              int(r["C"]), int(r["Cp"]), list(out_shape)),
                                           node=node.name or out, op=node.op)
                        else:
                            raise _err("E_LOWERING",
                                       "elementwise %s %r: ncl1d operand %r has unsupported ready rank %d"
                                       % (node.op, node.name or out, operand, int(r["rank"])),
                                       node=node.name or out, op=node.op)
                        exact = True
                    else:
                        exact = (r.get("rank") == 3 and r["N"] == N and r.get("L") == L
                                 and r["Cp"] == Cp and in_shape == out_shape)
                else:
                    exact = (r.get("rank") == 2 and r["N"] == N and r["Cp"] == Cp and in_shape == out_shape)
                if exact:
                    buf = r["buf"]
                else:
                    # Non-const broadcast: materialize to out layout via copy2d.
                    # Only same-rank broadcast is supported (covers LN x[N,C] op mean[1,C]/[N,1]).
                    buf = self._broadcast_nonconst(
                        operand, r, out_shape,
                        {"N": N, "H": H, "W": W, "C": C, "Cp": Cp, "L": L, "rank": len(out_shape)},
                        node.name or out, node.op)
            bufs.append(buf)
        out_buf = self._out_buf(out)
        op_name = ELEMENTWISE[node.op]
        prev = bufs[0]
        last = len(bufs) - 1
        for bi in range(1, len(bufs)):
            dst = out_buf if bi == last else self._scratch(
                "bcast_%s_%d" % (_sanitize(out), bi))
            tns = self._tile_nodes("binary", op_name, prev, bufs[bi], dst,
                                   int(n_el), "f16")
            if tns is not None:
                self._emit_tile_nodes(tns)
            else:
                op = "tile_%s_f16" % op_name
                self._emit(op, [prev, bufs[bi]], dst, len=int(n_el))
                self.stats["tile_ops"] += 1
            prev = dst
        if ncl1d_ctx:
            self.ready[out] = {"buf": out_buf, "rank": 4, "N": N, "H": 1, "W": L,
                               "C": C, "Cp": Cp, "logical_shape": (N, C, 1, L),
                               "ncl1d": True, "ncl_logical_shape": out_shape}
        else:
            self.ready[out] = {"buf": out_buf, "rank": len(out_shape), "N": N, "H": H, "W": W,
                               "C": C, "Cp": Cp, "logical_shape": out_shape}
            if len(out_shape) == 3:
                self.ready[out]["L"] = L

    def _lower_neg_abs(self, idx: int, node: Node) -> None:
        """``Neg`` = x * -1; ``Abs`` = max(x, x * -1) + 0 (+0 sign), f16 tile ops."""
        opname = "Neg" if node.op == "Neg" else "Abs"
        (out, out_shape, r, N, H, W, C, Cp, _rows, n_el, rank, L, nhwc, ncl1d) = \
            self._f32_activation_layout(node, opname)
        out_buf = self._out_buf(out)
        neg = self._materialize_scalar(-1.0, n_el)

        def _binary(op_name: str, a: str, b: str, dst: str) -> None:
            tns = self._tile_nodes("binary", op_name, a, b, dst, int(n_el), "f16")
            if tns is not None:
                self._emit_tile_nodes(tns)
            else:
                self._emit("tile_%s_f16" % op_name, [a, b], dst, len=int(n_el))
                self.stats["tile_ops"] += 1

        if node.op == "Neg":
            _binary("mul", r["buf"], neg, out_buf)
        else:
            tmp = self._scratch("absneg_" + _sanitize(out))
            maxed = self._scratch("absmax_" + _sanitize(out))
            _binary("mul", r["buf"], neg, tmp)
            _binary("max", r["buf"], tmp, maxed)
            zero = self._materialize_scalar(0.0, n_el)
            _binary("add", maxed, zero, out_buf)
        self._ready_after_f32_activation(out, out_shape, N, H, W, C, Cp, rank, L, nhwc, out_buf, ncl1d=ncl1d)

    def _operand_ready_same(self, node: Node, operand: str, out_shape: Tuple[int, ...],
                            Cp: int) -> Dict[str, Any]:
        r = self._ensure_ready(operand)
        in_shape = self._shape_of(self._resolve(operand))
        if len(out_shape) == 4:
            N, C, H, W = out_shape
            if r["rank"] != 4 or (r["N"], r["H"], r["W"], r["Cp"]) != (N, H, W, Cp) or in_shape != out_shape:
                raise _err("E_LOWERING",
                           "%s %r: operand %r phys [N=%d,H=%d,W=%d,Cp=%d] logical %r does not match output %r"
                           % (node.op, node.name or node.outputs[0], operand, r["N"], r["H"], r["W"],
                              r["Cp"], list(in_shape), list(out_shape)),
                           node=node.name or node.outputs[0], op=node.op)
        elif len(out_shape) == 3:
            N, L, C = out_shape
            if r["rank"] != 3 or (r["N"], r.get("L"), r["Cp"]) != (N, L, Cp) or in_shape != out_shape:
                raise _err("E_LOWERING",
                           "%s %r: operand %r phys [N=%d,L=%r,Cp=%d] logical %r does not match output %r"
                           % (node.op, node.name or node.outputs[0], operand, r["N"],
                              r.get("L"), r["Cp"], list(in_shape), list(out_shape)),
                           node=node.name or node.outputs[0], op=node.op)
        else:
            N, C = out_shape
            if r["rank"] != 2 or (r["N"], r["Cp"]) != (N, Cp) or in_shape != out_shape:
                raise _err("E_LOWERING",
                           "%s %r: operand %r phys [N=%d,Cp=%d] logical %r does not match output %r"
                           % (node.op, node.name or node.outputs[0], operand, r["N"], r["Cp"],
                              list(in_shape), list(out_shape)),
                           node=node.name or node.outputs[0], op=node.op)
        return r

    def _lower_sqrt(self, idx: int, node: Node) -> None:
        """Sqrt(x) via f32 rsqrt(x)*x (piecewise + Newton, no new ELF).

        Fail-closed: ONNX Sqrt of a negative input is NaN; this lowering has no
        NaN lane and must not silently clamp arbitrary negatives to sqrt(eps).
        Therefore Sqrt is lowered only when the input is provably > 0 (e.g.
        LayerNorm ``var + eps`` where eps is a positive const and var is a
        ReduceMean of squares). The clamp to [1e-6, 65504] remains only as a
        numeric guard for already-proven-positive values (f16 underflow/rounding),
        not as semantic support for negative inputs.
        """
        out = node.outputs[0]
        out_shape = self._shape_of(out)
        xin = node.inputs[0]
        # Rank-3 NCL context: an ncl1d operand means logical [N,C,L] (physical NHWC
        # [N,1,L,Cp]); the LN var+eps path feeds Sqrt a [N,C,1] ncl1d buffer.
        ncl1d = False
        if len(out_shape) == 3 and not (self._is_const(xin)
                                        and self._resolve(xin) not in self.ready
                                        and self._resolve(xin) not in self.views):
            ncl1d = bool(self._ensure_ready(xin).get("ncl1d"))
        if len(out_shape) == 4:
            N, C, H, W = out_shape; L = 1; Cp = _align(C); n_el = N * H * W * Cp
        elif len(out_shape) == 3:
            if ncl1d:
                N, C, L = out_shape
            else:
                N, L, C = out_shape
            H = W = 1; Cp = _align(C); n_el = N * L * Cp
        elif len(out_shape) == 2:
            N, C = out_shape; L = 1; H = W = 1; Cp = _align(C); n_el = N * Cp
        else:
            raise _err("E_LOWERING", "Sqrt %r: rank-%d unsupported" % (node.name or out, len(out_shape)),
                       node=node.name or out, op=node.op)
        if not self._is_provably_positive(xin):
            raise _err("E_LOWERING",
                       "Sqrt %r: input %r is not provably positive; refusing to lower (ONNX negative sqrt is NaN, "
                       "and this path has no NaN lane). Supported proven-positive cases include LayerNorm var+eps "
                       "(ReduceMean(square(x)) + positive const eps)." % (node.name or out, xin),
                       node=node.name or out, op=node.op,
                       hint="ensure the Sqrt input is provably >0 (e.g. add a positive eps const to a non-negative variance)")
        if ncl1d:
            r = self._ensure_ready(xin)
            ncl_logical = tuple(int(d) for d in r.get("ncl_logical_shape", ()))
            if (not r.get("ncl1d") or r["rank"] != 4 or ncl_logical != tuple(out_shape)
                    or (int(r["N"]), int(r["H"]), int(r["W"]), int(r["C"]), int(r["Cp"]))
                    != (N, 1, L, C, Cp)):
                raise _err("E_LOWERING",
                           "Sqrt %r: ncl1d operand %r phys [N=%d,H=%d,W=%d,C=%d,Cp=%d] logical %r "
                           "does not match output NCL %r"
                           % (node.name or out, xin, int(r["N"]), int(r["H"]), int(r["W"]),
                              int(r["C"]), int(r["Cp"]), list(ncl_logical), list(out_shape)),
                           node=node.name or out, op=node.op)
        else:
            r = self._operand_ready_same(node, xin, out_shape, Cp)
        out_buf = self._out_buf(out)
        # f32 path: upcast, rsqrt on clamped [eps, max], sqrt=x*rsqrt, downcast.
        x32 = self._scratch("sqrtx32_%s" % _sanitize(out))
        self._emit("dense_f16_f32", [r["buf"]], x32, len=int(n_el))
        # Numeric guard for proven-positive values (f16 rounding/underflow), NOT semantic negative support.
        lo = self._f32_scalar_buf(1e-6, n_el, "sqrtlo_%s" % _sanitize(out))
        hi = self._f32_scalar_buf(65504.0, n_el, "sqrthi_%s" % _sanitize(out))
        xcl = self._scratch("sqrtcl_%s" % _sanitize(out))
        self._emit("tile_max_f32", [x32, lo], xcl, len=int(n_el))
        xc = self._scratch("sqrtc_%s" % _sanitize(out))
        self._emit("tile_min_f32", [xcl, hi], xc, len=int(n_el))
        rsq = self._emit_rsqrt_f32(xc, n_el, "sqrt_%s" % _sanitize(out), lo_val=1e-6, hi_val=65504.0)
        sqrtv = self._scratch("sqrtv_%s" % _sanitize(out))
        self._emit("tile_mul_f32", [xc, rsq], sqrtv, len=int(n_el))
        self._emit("dense_f32_f16", [sqrtv], out_buf, len=int(n_el))
        self.stats["dense_cvt"] = self.stats.get("dense_cvt", 0) + 2
        self.stats["tile_ops"] = self.stats.get("tile_ops", 0) + 4
        if ncl1d:
            self.ready[out] = {"buf": out_buf, "rank": 4, "N": N, "H": 1, "W": L,
                               "C": C, "Cp": Cp, "logical_shape": (N, C, 1, L),
                               "ncl1d": True, "ncl_logical_shape": out_shape}
        else:
            self.ready[out] = {"buf": out_buf, "rank": len(out_shape), "N": N, "H": H, "W": W,
                               "C": C, "Cp": Cp, "logical_shape": out_shape}
            if len(out_shape) == 3:
                self.ready[out]["L"] = L

    def _f32_scalar_buf(self, val: float, n_el: int, tag: str) -> str:
        key = ("f32_scalar", float(np.float32(val)), int(n_el))
        if key in self.bcast_cache:
            return self.bcast_cache[key]
        arr = np.full(int(n_el), np.float32(val), dtype=np.float32)
        name = self._unique("c_%s" % _sanitize(tag))
        self._add_input(name, arr.nbytes, "hex:" + arr.tobytes().hex())
        self.bcast_cache[key] = name
        self.stats["const_buffers"] = self.stats.get("const_buffers", 0) + 1
        return name

    def _emit_rsqrt_f32(self, x_buf: str, n_el: int, hint: str,
                        lo_val: float = 1e-6, hi_val: float = 65504.0) -> str:
        """Emit piecewise-linear rsqrt for f32 buffer with values in [lo_val,hi_val].
        Uses the same geometric-knot hat-function scheme as xmnpu_ops._rsqrt_piecewise_f32
        but emitted as IR nodes (no new ELF)."""
        import math as _math
        lo = float(lo_val); hi = float(hi_val)
        ratio = 8.0
        nseg = max(1, int(_math.ceil(_math.log(hi / lo) / _math.log(ratio))))
        q = (hi / lo) ** (1.0 / nseg)
        ts = [lo * (q ** i) for i in range(nseg + 1)]
        ts[0] = lo; ts[-1] = hi
        for i in range(1, nseg):
            if not (ts[i - 1] < ts[i] < ts[i + 1]):
                ts[i] = lo * (hi / lo) ** (float(i) / nseg)
        fs = [1.0 / _math.sqrt(t) for t in ts]
        zero = self._f32_scalar_buf(0.0, n_el, hint + "_z")
        # x is already clamped to [lo,hi]
        xc = x_buf
        hats = []
        for i in range(nseg + 1):
            if i == 0:
                inv = 1.0 / (ts[1] - ts[0]); c = ts[1] * inv
                # la = xc * (-inv) + c
                la = self._scratch(hint + "_h0l")
                # tile_fma_f32 not a direct IR op name in lowering; use mul+add
                neg_inv = self._f32_scalar_buf(-inv, n_el, hint + "_ninv0")
                cbuf = self._f32_scalar_buf(c, n_el, hint + "_c0")
                tmp = self._scratch(hint + "_h0t")
                self._emit("tile_mul_f32", [xc, neg_inv], tmp, len=int(n_el))
                self._emit("tile_add_f32", [tmp, cbuf], la, len=int(n_el))
                h = self._scratch(hint + "_h0")
                self._emit("tile_max_f32", [la, zero], h, len=int(n_el))
                hats.append(h)
            elif i == nseg:
                inv = 1.0 / (ts[i] - ts[i - 1]); c = -ts[i - 1] * inv
                la = self._scratch(hint + "_hnl")
                invbuf = self._f32_scalar_buf(inv, n_el, hint + "_invn")
                cbuf = self._f32_scalar_buf(c, n_el, hint + "_cn")
                tmp = self._scratch(hint + "_hnt")
                self._emit("tile_mul_f32", [xc, invbuf], tmp, len=int(n_el))
                self._emit("tile_add_f32", [tmp, cbuf], la, len=int(n_el))
                h = self._scratch(hint + "_hn")
                self._emit("tile_max_f32", [la, zero], h, len=int(n_el))
                hats.append(h)
            else:
                il = 1.0 / (ts[i] - ts[i - 1]); cl = -ts[i - 1] * il
                ir = 1.0 / (ts[i + 1] - ts[i]); cr = ts[i + 1] * ir
                la = self._scratch(hint + "_h%dl" % i)
                rb = self._scratch(hint + "_h%dr" % i)
                ilb = self._f32_scalar_buf(il, n_el, hint + "_il%d" % i)
                clb = self._f32_scalar_buf(cl, n_el, hint + "_cl%d" % i)
                nirb = self._f32_scalar_buf(-ir, n_el, hint + "_nir%d" % i)
                crb = self._f32_scalar_buf(cr, n_el, hint + "_cr%d" % i)
                tmp1 = self._scratch(hint + "_h%dt1" % i)
                tmp2 = self._scratch(hint + "_h%dt2" % i)
                self._emit("tile_mul_f32", [xc, ilb], tmp1, len=int(n_el))
                self._emit("tile_add_f32", [tmp1, clb], la, len=int(n_el))
                self._emit("tile_mul_f32", [xc, nirb], tmp2, len=int(n_el))
                self._emit("tile_add_f32", [tmp2, crb], rb, len=int(n_el))
                mn = self._scratch(hint + "_h%dm" % i)
                self._emit("tile_min_f32", [la, rb], mn, len=int(n_el))
                h = self._scratch(hint + "_h%d" % i)
                self._emit("tile_max_f32", [mn, zero], h, len=int(n_el))
                hats.append(h)
        acc = None
        for i, h in enumerate(hats):
            coef = self._f32_scalar_buf(fs[i], n_el, hint + "_f%d" % i)
            term = self._scratch(hint + "_t%d" % i)
            self._emit("tile_mul_f32", [h, coef], term, len=int(n_el))
            if acc is None:
                acc = term
            else:
                acc2 = self._scratch(hint + "_a%d" % i)
                self._emit("tile_add_f32", [acc, term], acc2, len=int(n_el))
                acc = acc2
        # Newton iterations: r = r * (1.5 - 0.5*x*r*r)
        c15 = self._f32_scalar_buf(1.5, n_el, hint + "_15")
        c05 = self._f32_scalar_buf(-0.5, n_el, hint + "_n05")
        r = acc
        for it in range(6):
            rr = self._scratch(hint + "_rr%d" % it)
            self._emit("tile_mul_f32", [r, r], rr, len=int(n_el))
            xrr = self._scratch(hint + "_xrr%d" % it)
            self._emit("tile_mul_f32", [xc, rr], xrr, len=int(n_el))
            # 1.5 + (-0.5)*xrr
            t = self._scratch(hint + "_nt%d" % it)
            self._emit("tile_mul_f32", [xrr, c05], t, len=int(n_el))
            t2 = self._scratch(hint + "_nt2_%d" % it)
            self._emit("tile_add_f32", [t, c15], t2, len=int(n_el))
            rn = self._scratch(hint + "_rn%d" % it)
            self._emit("tile_mul_f32", [r, t2], rn, len=int(n_el))
            r = rn
        return r

    def _lower_pow(self, idx: int, node: Node) -> None:
        """Pow(x, y) for constant scalar exponent. Supports y==2 (Mul), y==1 (identity), y==0 (ones)."""
        out = node.outputs[0]
        out_shape = self._shape_of(out)
        if len(out_shape) == 4:
            N, C, H, W = out_shape; L = 1; Cp = _align(C); n_el = N * H * W * Cp
        elif len(out_shape) == 3:
            N, L, C = out_shape; H = W = 1; Cp = _align(C); n_el = N * L * Cp
        elif len(out_shape) == 2:
            N, C = out_shape; L = 1; H = W = 1; Cp = _align(C); n_el = N * Cp
        else:
            raise _err("E_LOWERING", "Pow %r: rank-%d unsupported" % (node.name or out, len(out_shape)),
                       node=node.name or out, op=node.op)
        a_name, b_name = node.inputs[0], node.inputs[1]
        if not self._is_const(b_name):
            raise _err("E_LOWERING", "Pow %r: only constant exponent is supported" % (node.name or out),
                       node=node.name or out, op=node.op,
                       hint="LayerNorm decompositions typically use Pow(x,2) or Pow(x,-0.5) with constant exponent")
        exp = np.asarray(self._const_array(b_name), dtype=np.float32).reshape(-1)
        if exp.size != 1:
            # allow broadcast scalar-like
            if not np.all(exp == exp.flat[0]):
                raise _err("E_LOWERING", "Pow %r: only scalar constant exponent supported, got shape %r"
                           % (node.name or out, list(self._const_array(b_name).shape)),
                           node=node.name or out, op=node.op)
        e = float(exp.flat[0])
        r = self._operand_ready_same(node, a_name, out_shape, Cp)
        out_buf = self._out_buf(out)
        if abs(e - 2.0) < 1e-6:
            tns = self._tile_nodes("binary", "mul", r["buf"], r["buf"], out_buf, int(n_el), "f16")
            if tns is not None:
                self._emit_tile_nodes(tns)
            else:
                self._emit("tile_mul_f16", [r["buf"], r["buf"]], out_buf, len=int(n_el))
                self.stats["tile_ops"] += 1
        elif abs(e - 1.0) < 1e-6:
            self._copy2d(r["buf"], out_buf, rows=(N*H*W) if len(out_shape)==4 else (N*L if len(out_shape)==3 else N),
                         copy=Cp, src_row=Cp, dst_row=Cp)
        elif abs(e - 0.0) < 1e-6:
            one = self._materialize_scalar(1.0, n_el)
            self._copy2d(one, out_buf, rows=(N*H*W) if len(out_shape)==4 else (N*L if len(out_shape)==3 else N),
                         copy=Cp, src_row=Cp, dst_row=Cp)
        else:
            raise _err("E_LOWERING",
                       "Pow %r: constant exponent %r unsupported (supported: 0,1,2)" % (node.name or out, e),
                       node=node.name or out, op=node.op,
                       hint="use Pow(x,2) for variance; other exponents need a kernel")
        self.ready[out] = {"buf": out_buf, "rank": len(out_shape), "N": N, "H": H, "W": W,
                           "C": C, "Cp": Cp, "logical_shape": out_shape}
        if len(out_shape) == 3:
            self.ready[out]["L"] = L

    def _lower_div(self, idx: int, node: Node) -> None:
        """``Div`` lowering.

        - constant denominator: multiply by reciprocal in f32 (existing path;
          preserves prior semantics including negative/zero const denominators as
          IEEE/NumPy f32 reciprocal would produce, and const/const folding cases).
        - non-const denominator: allowed ONLY when denominator is provably > 0
          (fail-closed). Uses recip(b)=rsqrt(clamp(b,eps,max))^2 in f32 then
          a*recip(b). This covers LayerNorm ``x / sqrt(var+eps)`` where the Sqrt
          input is provably positive and Sqrt is therefore provably positive.

        Rationale: the rsqrt-based path silently miscomputes negative denominators;
        the previous behavior for dynamic denominators was E_LOWERING, so this is a
        strict, semantics-safe extension (not a silent behavior change).
        """
        out = node.outputs[0]
        out_shape = self._shape_of(out)
        a_name, b_name = node.inputs[0], node.inputs[1]
        # Rank-3 NCL context (LN x/std path): an ncl1d operand means logical
        # [N,C,L]; the denominator is typically a [N,C,1] ncl1d broadcast.
        ncl1d = False
        if len(out_shape) == 3:
            for nm in (a_name, b_name):
                if self._is_const(nm) and self._resolve(nm) not in self.ready \
                        and self._resolve(nm) not in self.views:
                    continue
                if self._ensure_ready(nm).get("ncl1d"):
                    ncl1d = True
                    break
        if len(out_shape) == 4:
            N, C, H, W = out_shape
            L = 1
            Cp = _align(C)
            n_el = N * H * W * Cp
        elif len(out_shape) == 3:
            if ncl1d:
                N, C, L = out_shape
            else:
                N, L, C = out_shape
            H = W = 1
            Cp = _align(C)
            n_el = N * L * Cp
        elif len(out_shape) == 2:
            N, C = out_shape
            L = 1
            H = W = 1
            Cp = _align(C)
            n_el = N * Cp
        else:
            raise _err("E_LOWERING", "Div %r: rank-%d output unsupported (rank-4/rank-3/rank-2 only)"
                       % (node.name or out, len(out_shape)), node=node.name or out, op=node.op)

        def _ready_or_broadcast(name: str) -> Dict[str, Any]:
            rname = self._resolve(name)
            if self._is_const(name) and rname not in self.ready and rname not in self.views:
                arr = self._const_array(name)
                try:
                    np.broadcast_shapes(tuple(arr.shape), out_shape)
                except Exception:
                    raise _err("E_SHAPE_INFER", "Div %r: operand %r shape %r not broadcastable to %r"
                               % (node.name or out, name, list(arr.shape), list(out_shape)),
                               node=node.name or out, op=node.op)
                buf = self._full_from_const_array(arr, out_shape, n_el, Cp, "bc_" + _sanitize(out))
                return {"buf": buf, "rank": len(out_shape), "N": N, "H": H, "W": W,
                        "C": C, "Cp": Cp, "L": L, "logical_shape": out_shape}
            rr = self._ensure_ready(name)
            in_shape = tuple(int(d) for d in self._shape_of(rname))
            if ncl1d and rr.get("ncl1d"):
                ncl_logical = tuple(int(d) for d in rr.get("ncl_logical_shape", ()))
                if ncl_logical == tuple(out_shape):
                    if rr["rank"] == 4 and (int(rr["N"]), int(rr["H"]), int(rr["W"]),
                                            int(rr["C"]), int(rr["Cp"])) == (N, 1, L, C, Cp):
                        return rr
                    raise _err("E_LOWERING",
                               "Div %r: ncl1d operand %r phys [N=%d,H=%d,W=%d,C=%d,Cp=%d] "
                               "does not match output NCL %r"
                               % (node.name or out, name, int(rr["N"]), int(rr["H"]), int(rr["W"]),
                                  int(rr["C"]), int(rr["Cp"]), list(out_shape)),
                               node=node.name or out, op=node.op)
                if (len(ncl_logical) == 3 and ncl_logical[1] in (C, 1)
                        and ncl_logical[0] in (N, 1) and ncl_logical[2] == 1):
                    buf = self._ncl1d_broadcast(name, rr, out_shape, N, C, L, Cp,
                                                node.name or out, node.op)
                    return {"buf": buf, "rank": 4, "N": N, "H": 1, "W": L, "C": C, "Cp": Cp,
                            "L": L, "logical_shape": (N, C, 1, L), "ncl1d": True,
                            "ncl_logical_shape": out_shape}
                raise _err("E_SHAPE_INFER",
                           "Div %r: ncl1d operand %r logical NCL %r is not broadcastable to output %r "
                           "(rank-3 NCL Div supports [N,C,L] and [N,C,1]/[1,C,1]/[N,1,1]/[1,1,1] operands)"
                           % (node.name or out, name, list(ncl_logical), list(out_shape)),
                           node=node.name or out, op=node.op)
            exact = False
            if len(out_shape) == 4:
                exact = (rr.get("rank") == 4 and rr["N"] == N and rr["H"] == H and rr["W"] == W
                         and rr["Cp"] == Cp and in_shape == out_shape and not rr.get("nhwc"))
            elif len(out_shape) == 3:
                exact = (rr.get("rank") == 3 and rr["N"] == N and rr.get("L") == L
                         and rr["Cp"] == Cp and in_shape == out_shape)
            else:
                exact = (rr.get("rank") == 2 and rr["N"] == N and rr["Cp"] == Cp and in_shape == out_shape)
            if exact:
                return rr
            buf = self._broadcast_nonconst(name, rr, out_shape,
                                           {"N": N, "H": H, "W": W, "C": C, "Cp": Cp, "L": L, "rank": len(out_shape)},
                                           node.name or out, node.op)
            return {"buf": buf, "rank": len(out_shape), "N": N, "H": H, "W": W,
                    "C": C, "Cp": Cp, "L": L, "logical_shape": out_shape}

        # Const denominator fast path (preserve existing behavior/encoding). This
        # includes const/const cases; do NOT route const denominators through the
        # positive-only generic path.
        if self._is_const(b_name):
            r = _ready_or_broadcast(a_name)
            arr = self._const_array(b_name).astype(np.float32)
            try:
                full = np.broadcast_to(arr, out_shape)
            except Exception:
                raise _err("E_SHAPE_INFER", "Div %r: denominator %r shape %r not broadcastable to %r"
                           % (node.name or out, b_name, list(arr.shape), list(out_shape)),
                           node=node.name or out, op=node.op)
            # No broad try/except: any failure here is a real lowering error.
            rec = 1.0 / full
            if len(out_shape) == 4:
                phys = np.zeros((N, H, W, Cp), dtype="<f4")
                phys[..., :C] = np.transpose(rec, (0, 2, 3, 1)).astype("<f4")
            elif len(out_shape) == 3:
                phys = np.zeros((N * L, Cp), dtype="<f4")
                phys[:, :C] = rec.reshape(N * L, C).astype("<f4")
            else:
                phys = np.zeros((N, Cp), dtype="<f4")
                phys[:, :C] = rec.astype("<f4")
            bfull = self._hex_buf(phys.tobytes(), "divrec_" + _sanitize(out))
            x32 = self._scratch("divx32_%s" % _sanitize(out))
            self._emit("dense_f16_f32", [r["buf"]], x32, len=int(n_el))
            m = self._scratch("divm_%s" % _sanitize(out))
            self._emit("tile_mul_f32", [x32, bfull], m, len=int(n_el))
            out_buf = self._out_buf(out)
            self._emit("dense_f32_f16", [m], out_buf, len=int(n_el))
            self.stats["dense_cvt"] = self.stats.get("dense_cvt", 0) + 2
            self.stats["tile_ops"] += 1
            self.ready[out] = {"buf": out_buf, "rank": len(out_shape), "N": N, "H": H, "W": W,
                               "C": C, "Cp": Cp, "logical_shape": out_shape}
            if len(out_shape) == 3:
                self.ready[out]["L"] = L
            return

        # Non-const denominator: fail-closed unless provably positive.
        if not self._is_provably_positive(b_name):
            raise _err("E_LOWERING",
                       "Div %r: non-const denominator %r is not provably positive; refusing rsqrt-based lowering "
                       "(would silently miscompute negative/zero denominators). Supported: const denominator, or "
                       "provably-positive denominator such as Sqrt(var+positive_eps) in LayerNorm."
                       % (node.name or out, b_name),
                       node=node.name or out, op=node.op,
                       hint="use a constant denominator, or structure denominator as provably-positive (e.g. Sqrt(ReduceMean(square(x))+positive_const))")

        ra = _ready_or_broadcast(a_name)
        rb = _ready_or_broadcast(b_name)
        # Generic f32 path for provably-positive denom: a * (rsqrt(clamp(b,eps,max))^2).
        a32 = self._scratch("diva32_%s" % _sanitize(out))
        b32 = self._scratch("divb32_%s" % _sanitize(out))
        self._emit("dense_f16_f32", [ra["buf"]], a32, len=int(n_el))
        self._emit("dense_f16_f32", [rb["buf"]], b32, len=int(n_el))
        lo = self._f32_scalar_buf(1e-6, n_el, "divlo_%s" % _sanitize(out))
        hi = self._f32_scalar_buf(65504.0, n_el, "divhi_%s" % _sanitize(out))
        bcl = self._scratch("divcl_%s" % _sanitize(out))
        self._emit("tile_max_f32", [b32, lo], bcl, len=int(n_el))
        bc = self._scratch("divc_%s" % _sanitize(out))
        self._emit("tile_min_f32", [bcl, hi], bc, len=int(n_el))
        rsq = self._emit_rsqrt_f32(bc, n_el, "div_%s" % _sanitize(out), lo_val=1e-6, hi_val=65504.0)
        recip = self._scratch("divrec_%s" % _sanitize(out))
        self._emit("tile_mul_f32", [rsq, rsq], recip, len=int(n_el))
        m = self._scratch("divm_%s" % _sanitize(out))
        self._emit("tile_mul_f32", [a32, recip], m, len=int(n_el))
        out_buf = self._out_buf(out)
        self._emit("dense_f32_f16", [m], out_buf, len=int(n_el))
        self.stats["dense_cvt"] = self.stats.get("dense_cvt", 0) + 3
        self.stats["tile_ops"] = self.stats.get("tile_ops", 0) + 5
        if ncl1d:
            self.ready[out] = {"buf": out_buf, "rank": 4, "N": N, "H": 1, "W": L,
                               "C": C, "Cp": Cp, "logical_shape": (N, C, 1, L),
                               "ncl1d": True, "ncl_logical_shape": out_shape}
        else:
            self.ready[out] = {"buf": out_buf, "rank": len(out_shape), "N": N, "H": H, "W": W,
                               "C": C, "Cp": Cp, "logical_shape": out_shape}
            if len(out_shape) == 3:
                self.ready[out]["L"] = L

    def _lower_relu(self, idx: int, node: Node) -> None:
        (out, out_shape, r, N, H, W, C, Cp, _rows, n_el, rank, L, nhwc, ncl1d) = \
            self._f32_activation_layout(node, "Relu")
        out_buf = self._out_buf(out)
        tns = self._tile_nodes("relu", r["buf"], out_buf, int(n_el), "f16")
        if tns is not None:
            self._emit_tile_nodes(tns)
        else:
            z = self._materialize_scalar(0.0, n_el)
            self._emit("tile_max_f16", [r["buf"], z], out_buf, len=int(n_el))
            self.stats["tile_ops"] += 1
        self._ready_after_f32_activation(out, out_shape, N, H, W, C, Cp,
                                         rank, L, nhwc, out_buf, ncl1d=ncl1d)

    def _scalar_attr_or_input(self, node: Node, attr: str, slot: int) -> Optional[float]:
        a = node.attrs or {}
        if attr in a and a[attr] is not None:
            return float(a[attr])
        # Clip bounds may be importer-normalised (has_min/has_max) so that a
        # max-only bound occupies input slot 1 instead of slot 2.
        has_min = bool(a.get("has_min", False))
        has_max = bool(a.get("has_max", False))
        has_min_known = "has_min" in a
        has_max_known = "has_max" in a
        if attr == "min":
            if has_min_known:
                if not has_min:
                    return None
                idx = 1
            elif len(node.inputs) > 1:
                idx = 1
            else:
                return None
        elif attr == "max":
            if has_max_known:
                if not has_max:
                    return None
                idx = 2 if has_min else 1
            elif has_min and len(node.inputs) > 2:
                idx = 2
            elif len(node.inputs) > 1:
                idx = 1 if not has_min else 2
            else:
                return None
        else:
            idx = slot
        if len(node.inputs) > idx and node.inputs[idx] and self._is_const(node.inputs[idx]):
            arr = self._const_array(node.inputs[idx]).reshape(-1)
            if arr.size == 1:
                return float(arr[0])
        return None

    def _lower_clip(self, idx: int, node: Node) -> None:
        (out, out_shape, r, N, H, W, C, Cp, _rows, n_el, rank, L, nhwc, ncl1d) = \
            self._f32_activation_layout(node, "Clip")
        lo = self._scalar_attr_or_input(node, "min", 1)
        hi = self._scalar_attr_or_input(node, "max", 2)
        if lo is None and hi is None:
            if ncl1d:
                self.ready[out] = {"buf": r["buf"], "rank": 4, "N": N, "H": 1, "W": L,
                                   "C": C, "Cp": Cp, "logical_shape": (N, C, 1, L),
                                   "ncl1d": True, "ncl_logical_shape": tuple(out_shape)}
            else:
                self.ready[out] = dict(r, logical_shape=out_shape)
            return
        cur = r["buf"]
        out_buf = self._out_buf(out)
        tns = self._tile_nodes("clip", r["buf"], out_buf, int(n_el), lo, hi, "f16")
        if tns is not None:
            self._emit_tile_nodes(tns)
            self._ready_after_f32_activation(out, out_shape, N, H, W, C, Cp,
                                             rank, L, nhwc, out_buf, ncl1d=ncl1d)
            return
        if lo is not None and hi is not None and float(np.float16(lo)) >= float(np.float16(hi)):
            # clamp to constant hi (min wins if min > max in ONNX Clip? spec: min(max(x,min),max))
            pass
        tmp = None
        if lo is not None:
            lb = self._materialize_scalar(lo, n_el)
            nxt = out_buf if hi is None else self._scratch("clip_min_%s" % _sanitize(out))
            self._emit("tile_max_f16", [cur, lb], nxt, len=int(n_el))
            self.stats["tile_ops"] += 1
            cur = nxt
        if hi is not None:
            hb = self._materialize_scalar(hi, n_el)
            self._emit("tile_min_f16", [cur, hb], out_buf, len=int(n_el))
            self.stats["tile_ops"] += 1
            cur = out_buf
        self._ready_after_f32_activation(out, out_shape, N, H, W, C, Cp,
                                         rank, L, nhwc, out_buf, ncl1d=ncl1d)

    def _lower_leakyrelu(self, idx: int, node: Node) -> None:
        out, out_shape, r, N, H, W, C, Cp, _rows, n_el, rank, L, nhwc, ncl1d = \
            self._f32_activation_layout(node, "LeakyRelu")
        alpha = float(node.attrs.get("alpha", 0.01))
        out_buf = self._out_buf(out)
        tns = self._tile_nodes("leakyrelu", r["buf"], out_buf, int(n_el), alpha, "f16")
        if tns is not None:
            self._emit_tile_nodes(tns)
            self._ready_after_f32_activation(out, out_shape, N, H, W, C, Cp,
                                             rank, L, nhwc, out_buf, ncl1d=ncl1d)
            return
        z = self._materialize_scalar(0.0, n_el)
        pos = self._scratch("lrelu_pos_%s" % _sanitize(out))
        neg = self._scratch("lrelu_neg_%s" % _sanitize(out))
        self._emit("tile_max_f16", [r["buf"], z], pos, len=int(n_el))
        self._emit("tile_min_f16", [r["buf"], z], neg, len=int(n_el))
        a = self._materialize_scalar(alpha, n_el)
        negs = self._scratch("lrelu_negsc_%s" % _sanitize(out))
        self._emit("tile_mul_f16", [neg, a], negs, len=int(n_el))
        self._emit("tile_add_f16", [pos, negs], out_buf, len=int(n_el))
        self.stats["tile_ops"] += 4
        self._ready_after_f32_activation(out, out_shape, N, H, W, C, Cp,
                                         rank, L, nhwc, out_buf, ncl1d=ncl1d)

    def _f32_activation_layout(self, node: Node, opname: str):
        """Common rank-4/3/2 layout resolution for f32-computed activations.

        Returns ``(out, out_shape, r, N, H, W, C, Cp, rows, n_el, rank, L, nhwc)``.
        Rank-4 NHWC logical inputs are supported (ready metadata ``nhwc``);
        rank-4 NCHW/NHWC outputs preserve the ``nhwc`` flag.
        """
        out = node.outputs[0]
        out_shape = tuple(int(d) for d in self._shape_of(out))
        rank = len(out_shape)
        inp = node.inputs[0]
        nhwc = False
        ncl1d = False
        L = None
        if rank == 4:
            r0 = self._ensure_ready(inp)
            if r0.get("nhwc"):
                N, H, W, C = out_shape
                Cp = _align(C)
                if r0["rank"] != 4 or tuple(r0.get("logical_shape", ())) != out_shape:
                    raise _err("E_LOWERING",
                               "%s %r: NHWC operand logical shape %r does not match output %r"
                               % (opname, node.name or out, list(r0.get("logical_shape", ())),
                                  list(out_shape)),
                               node=node.name or out, op=node.op)
                if (int(r0["N"]), int(r0["H"]), int(r0["W"]), int(r0["C"]), int(r0["Cp"])) != (N, H, W, C, Cp):
                    raise _err("E_LOWERING",
                               "%s %r: NHWC operand layout N=%d H=%d W=%d C=%d Cp=%d does not match output %r"
                               % (opname, node.name or out, int(r0["N"]), int(r0["H"]),
                                  int(r0["W"]), int(r0["C"]), int(r0["Cp"]), list(out_shape)),
                               node=node.name or out, op=node.op)
                r = r0
                nhwc = True
            else:
                N, C, H, W = out_shape
                Cp = _align(C)
                r = self._operand_ready_same(node, inp, out_shape, Cp)
            rows = N * H * W
        elif rank == 3:
            r0 = self._ensure_ready(inp)
            if r0.get("ncl1d"):
                # rank-3 NCL [N,C,L] with an ncl1d lifted operand (Conv1d/Pool1d/
                # BN1d/GAP1d output or a lifted graph input): physical NHWC
                # [N,1,L,Cp], logical NCL. Unary activations run on the linear
                # buffer (rows = N*L) with the same f16 primitives as NLC.
                N, C, L = out_shape
                H = W = 1
                Cp = _align(C)
                ncl_logical = tuple(int(d) for d in r0.get("ncl_logical_shape", ()))
                if ncl_logical != out_shape:
                    raise _err("E_LOWERING",
                               "%s %r: ncl1d operand %r logical NCL %r does not match output %r"
                               % (opname, node.name or out, inp, list(ncl_logical), list(out_shape)),
                               node=node.name or out, op=node.op)
                if r0["rank"] == 4:
                    if (int(r0["N"]), int(r0["H"]), int(r0["W"]), int(r0["C"]),
                        int(r0["Cp"])) != (N, 1, L, C, Cp):
                        raise _err("E_LOWERING",
                                   "%s %r: ncl1d operand %r phys [N=%d,H=%d,W=%d,C=%d,Cp=%d] "
                                   "does not match output NCL %r"
                                   % (opname, node.name or out, inp, int(r0["N"]), int(r0["H"]),
                                      int(r0["W"]), int(r0["C"]), int(r0["Cp"]), list(out_shape)),
                                   node=node.name or out, op=node.op)
                elif r0["rank"] == 3:
                    # GAP rank-3 ready [N,C,1]: valid only when L == 1.
                    if (int(r0["N"]), int(r0["H"]), int(r0["W"]), int(r0["L"]),
                        int(r0["C"]), int(r0["Cp"])) != (N, 1, 1, 1, C, Cp):
                        raise _err("E_LOWERING",
                                   "%s %r: ncl1d GAP operand %r phys [N=%d,C=%d,Cp=%d] "
                                   "does not match output NCL %r"
                                   % (opname, node.name or out, inp, int(r0["N"]),
                                      int(r0["C"]), int(r0["Cp"]), list(out_shape)),
                                   node=node.name or out, op=node.op)
                else:
                    raise _err("E_LOWERING",
                               "%s %r: ncl1d operand %r has unsupported ready rank %d"
                               % (opname, node.name or out, inp, int(r0["rank"])),
                               node=node.name or out, op=node.op)
                r = r0
                rows = N * L
                ncl1d = True
            else:
                N, L, C = out_shape
                H = W = 1
                Cp = _align(C)
                r = self._operand_ready_same(node, inp, out_shape, Cp)
                rows = N * L
        elif rank == 2:
            N, C = out_shape
            H = W = 1
            Cp = _align(C)
            r = self._operand_ready_same(node, inp, out_shape, Cp)
            rows = N
        else:
            raise _err("E_LOWERING",
                       "%s %r: rank-%d output unsupported (rank-4 NCHW/NHWC, rank-3 NLC, rank-2 NC)"
                       % (opname, node.name or out, rank),
                       node=node.name or out, op=node.op)
        n_el = int(rows) * int(Cp)
        if n_el <= 0:
            raise _err("E_LOWERING",
                       "%s %r: empty tensor (n_el=%d) is not supported"
                       % (opname, node.name or out, n_el),
                       node=node.name or out, op=node.op)
        return (out, out_shape, r, int(N), int(H), int(W), int(C), int(Cp),
                int(rows), n_el, rank, L, bool(nhwc), ncl1d)

    def _ready_after_f32_activation(self, out: str, out_shape: Tuple[int, ...],
                                    N: int, H: int, W: int, C: int, Cp: int,
                                    rank: int, L: Optional[int], nhwc: bool,
                                    buf: str, ncl1d: bool = False) -> None:
        if ncl1d:
            # rank-3 NCL [N,C,L] output: lifted rank-4 NHWC physical [N,1,L,Cp]
            # (Conv1d/Pool1d/BN1d Stage A contract) so downstream 1-D ops and
            # boundary IO see logical NCL.
            self.ready[out] = {"buf": buf, "rank": 4, "N": N, "H": 1, "W": L,
                               "C": C, "Cp": Cp, "logical_shape": (N, C, 1, L),
                               "ncl1d": True, "ncl_logical_shape": tuple(out_shape)}
            return
        rr: Dict[str, Any] = {"buf": buf, "rank": rank, "N": N, "H": H, "W": W,
                              "C": C, "Cp": Cp, "logical_shape": out_shape}
        if rank == 3:
            rr["L"] = int(L)
        if nhwc:
            rr["nhwc"] = True
        self.ready[out] = rr

    def _full_f32(self, vec: Any, n_el: int, tag: str) -> str:
        """Full-length f32 constant buffer tiled from a scalar or channel vector."""
        arr = np.asarray(vec, dtype=np.float32).reshape(-1)
        n = int(n_el)
        if arr.size == 1:
            full = np.full(n, np.float32(arr[0]), dtype=np.float32)
        else:
            if n % int(arr.size) != 0:
                raise _err("E_LOWERING",
                           "internal f32 constant vector size %d does not divide element count %d"
                           % (int(arr.size), n))
            full = np.tile(arr, n // int(arr.size)).astype(np.float32)
        if not np.any(full):
            return self._zero_buf(4 * n)
        return self._hex_buf(full.astype("<f4").tobytes(), tag)

    def _lower_hardsigmoid(self, idx: int, node: Node) -> None:
        (out, out_shape, r, N, H, W, C, Cp, rows, n_el, rank, L, nhwc, ncl1d) = \
            self._f32_activation_layout(node, "HardSigmoid")
        alpha = np.float32(float(node.attrs.get("alpha", 0.2)))
        beta = np.float32(float(node.attrs.get("beta", 0.5)))
        if self.tile_backend:
            mask = None
            if C != Cp:
                mvec = np.zeros(Cp, dtype=F16)
                mvec[:C] = np.float16(1.0)
                mask = self._materialize_vector_repeat(
                    mvec, rows, "hs_mask_%s" % _sanitize(out))
            out_buf_ir = self._out_buf(out)
            tns = self._tile_nodes("hardsigmoid", r["buf"], out_buf_ir, int(n_el),
                                   float(alpha), float(beta), mask, "f16")
            if tns is not None:
                self._emit_tile_nodes(tns)
                self._ready_after_f32_activation(
                    out, out_shape, N, H, W, C, Cp, rank, L, nhwc, out_buf_ir, ncl1d=ncl1d)
                return
        # Mask padded channels: f(0) would otherwise be beta != 0 and break the
        # zero-padding invariant expected by downstream physical-layout ops.
        avec = np.zeros(Cp, dtype=np.float32)
        bvec = np.zeros(Cp, dtype=np.float32)
        avec[:C] = alpha
        bvec[:C] = beta
        afull = self._full_f32(avec, n_el, "hs_a_%s" % _sanitize(out))
        bfull = self._full_f32(bvec, n_el, "hs_b_%s" % _sanitize(out))
        x32 = self._scratch("hs_x32_%s" % _sanitize(out))
        self._emit("dense_f16_f32", [r["buf"]], x32, len=n_el)
        self.stats["dense_cvt"] = self.stats.get("dense_cvt", 0) + 1
        m = self._scratch("hs_m_%s" % _sanitize(out))
        self._emit("tile_mul_f32", [x32, afull], m, len=n_el)
        self.stats["tile_ops"] += 1
        a = self._scratch("hs_aff_%s" % _sanitize(out))
        self._emit("tile_add_f32", [m, bfull], a, len=n_el)
        self.stats["tile_ops"] += 1
        a16 = self._scratch("hs_a16_%s" % _sanitize(out))
        self._emit("dense_f32_f16", [a], a16, len=n_el)
        self.stats["dense_cvt"] += 1
        z = self._materialize_scalar(0.0, n_el)
        o = self._materialize_scalar(1.0, n_el)
        mid = self._scratch("hs_clip_%s" % _sanitize(out))
        self._emit("tile_max_f16", [a16, z], mid, len=n_el)
        self.stats["tile_ops"] += 1
        out_buf = self._out_buf(out)
        self._emit("tile_min_f16", [mid, o], out_buf, len=n_el)
        self.stats["tile_ops"] += 1
        self._ready_after_f32_activation(out, out_shape, N, H, W, C, Cp, rank, L, nhwc, out_buf, ncl1d=ncl1d)

    def _lower_hardswish(self, idx: int, node: Node) -> None:
        (out, out_shape, r, N, H, W, C, Cp, rows, n_el, rank, L, nhwc, ncl1d) = \
            self._f32_activation_layout(node, "HardSwish")
        out_buf = self._out_buf(out)
        tns = self._tile_nodes("hardswish", r["buf"], out_buf, int(n_el), "f16")
        if tns is not None:
            self._emit_tile_nodes(tns)
            self._ready_after_f32_activation(out, out_shape, N, H, W, C, Cp, rank, L,
                                              nhwc, out_buf, ncl1d=ncl1d)
            return
        inv6 = self._full_f32(np.float32(1.0 / 6.0), n_el, "hsw_i6_%s" % _sanitize(out))
        half = self._full_f32(np.float32(0.5), n_el, "hsw_h_%s" % _sanitize(out))
        one = self._full_f32(np.float32(1.0), n_el, "hsw_1_%s" % _sanitize(out))
        zero = self._zero_buf(4 * n_el)
        x32 = self._scratch("hsw_x32_%s" % _sanitize(out))
        self._emit("dense_f16_f32", [r["buf"]], x32, len=n_el)
        self.stats["dense_cvt"] = self.stats.get("dense_cvt", 0) + 1
        t = self._scratch("hsw_div_%s" % _sanitize(out))
        self._emit("tile_mul_f32", [x32, inv6], t, len=n_el)
        self.stats["tile_ops"] += 1
        u = self._scratch("hsw_add_%s" % _sanitize(out))
        self._emit("tile_add_f32", [t, half], u, len=n_el)
        self.stats["tile_ops"] += 1
        lo = self._scratch("hsw_max_%s" % _sanitize(out))
        self._emit("tile_max_f32", [u, zero], lo, len=n_el)
        self.stats["tile_ops"] += 1
        h = self._scratch("hsw_min_%s" % _sanitize(out))
        self._emit("tile_min_f32", [lo, one], h, len=n_el)
        self.stats["tile_ops"] += 1
        p = self._scratch("hsw_mul_%s" % _sanitize(out))
        self._emit("tile_mul_f32", [x32, h], p, len=n_el)
        self.stats["tile_ops"] += 1
        self._emit("dense_f32_f16", [p], out_buf, len=n_el)
        self.stats["dense_cvt"] += 1
        self._ready_after_f32_activation(out, out_shape, N, H, W, C, Cp, rank, L, nhwc, out_buf, ncl1d=ncl1d)

    def _ncl_operand_ready_for_bn(self, node: Node, operand: str,
                                  N: int, C: int, L: int, Cp: int) -> Dict[str, Any]:
        """Validate that a rank-3 NCL BatchNormalization operand is a lifted NCL buffer.

        Accepts the two ncl1d ready-entry conventions:
        - rank-4 lifted [N,C,1,L] (graph-input lift / Conv1d output / standalone BN
          output), H==1, physical NHWC [N,1,L,Cp];
        - rank-3 GAP output [N,C,1] (physical [N,1,1,Cp]), H==W==L==1.
        NLC rank-3 inputs and geometry mismatches fail closed (E_LOWERING /
        E_SHAPE_INFER); no silent reinterpretation.
        """
        x_val = self._resolve(operand)
        xr = self._ensure_ready(operand)
        xin = self._shape_of(x_val)
        label = node.name or node.outputs[0]
        if len(xin) != 3:
            raise _err("E_LOWERING",
                       "BatchNormalization %r: rank-3 NCL output requires a rank-3 [N,C,L] input, got %r"
                       % (label, list(xin)), node=label, op=node.op,
                       hint="1-D BatchNormalization expects NCL [N,C,L]; NLC [N,L,C] rank-3 tensors "
                            "have no 1-D BN lowering (rewrite the graph to NCL)")
        if not xr.get("ncl1d"):
            raise _err("E_LOWERING",
                       "BatchNormalization %r: input %r must be an NCL [N,C,L] tensor (lifted NCL "
                       "buffer, physical NHWC [N,1,L,Cp]); NLC rank-3 input is not supported"
                       % (label, operand), node=label, op=node.op,
                       hint="1-D BatchNormalization expects NCL [N,C,L]; NLC [N,L,C] rank-3 tensors "
                            "have no 1-D BN lowering (rewrite the graph to NCL)")
        if xr["rank"] == 4:
            if int(xr["H"]) != 1:
                raise _err("E_LOWERING",
                           "BatchNormalization %r: input %r is not a lifted NCL buffer "
                           "(rank-4 [N,C,1,L], physical NHWC [N,1,L,Cp])" % (label, operand),
                           node=label, op=node.op)
            Ni, Ci, Li = int(xr["N"]), int(xr["C"]), int(xr["W"])
        elif xr["rank"] == 3:
            # rank-3 NCL GAP output convention: [N,C,1], physical [N,1,1,Cp]
            if int(xr["H"]) != 1 or int(xr["W"]) != 1 or int(xr.get("L", 1)) != 1:
                raise _err("E_LOWERING",
                           "BatchNormalization %r: input %r rank-3 NCL buffer must be [N,C,1] "
                           "(physical [N,1,1,Cp])" % (label, operand), node=label, op=node.op)
            Ni, Ci, Li = int(xr["N"]), int(xr["C"]), 1
        else:
            raise _err("E_LOWERING",
                       "BatchNormalization %r: input %r is not a lifted NCL buffer "
                       "(rank-4 [N,C,1,L] or rank-3 [N,C,1], physical NHWC)" % (label, operand),
                       node=label, op=node.op)
        if (Ni, Ci, Li) != (N, C, L) or int(xr["Cp"]) != Cp:
            raise _err("E_SHAPE_INFER",
                       "BatchNormalization %r: input %r NCL geometry [N=%d,C=%d,L=%d,Cp=%d] != "
                       "output [N=%d,C=%d,L=%d,Cp=%d]"
                       % (label, operand, Ni, Ci, Li, int(xr["Cp"]), N, C, L, Cp),
                       node=label, op=node.op)
        return xr

    def _lower_standalone_bn(self, idx: int, node: Node) -> None:
        info = self.bn_standalone[idx]
        out = node.outputs[0]
        out_shape = self._shape_of(out)
        ncl1d = False
        if len(out_shape) == 4:
            N, C, H, W = out_shape
            Cp = _align(C)
            r = self._operand_ready_same(node, node.inputs[0], out_shape, Cp)
        elif len(out_shape) == 3:
            # rank-3 NCL [N,C,L] (1-D): the input must be a lifted NCL buffer
            # (physical NHWC [N,1,L,Cp]); the affine runs with H=1, W=L on the
            # same buffer layout as the rank-4 path (single f16 rounding at the
            # final store, identical f32 sc/sh semantics).
            N, C, L = out_shape
            H, W = 1, int(L)
            Cp = _align(C)
            r = self._ncl_operand_ready_for_bn(node, node.inputs[0], N, C, L, Cp)
            ncl1d = True
        else:
            raise _err("E_LOWERING", "BatchNormalization %r output rank=%d unsupported"
                       % (node.name or out, len(out_shape)), node=node.name or out, op=node.op)
        n_el = N * H * W * Cp
        sc, sh = info["scale"], info["shift"]
        if sc.size != C or sh.size != C:
            raise _err("E_SHAPE_INFER", "BatchNormalization %r: scale/shift length %d/%d != C=%d"
                       % (node.name or out, sc.size, sh.size, C), node=node.name or out, op=node.op)
        scp = np.zeros(Cp, dtype=np.float32); scp[:C] = sc
        shp = np.zeros(Cp, dtype=np.float32); shp[:C] = sh
        # Standalone BN computes y = scale*x + shift in f32 (dense f16->f32,
        # f32 tile mul/add with a full f32 broadcast vector, dense f32->f16)
        # so only the final store rounds to f16.  The previous f16 tile path
        # rounded both the scaled value and the shifted value (two f16
        # roundings on every channel), which pushed deep DenseNet-style
        # graphs beyond the f16 tolerance (densenet121: max_abs 0.0715 ->
        # 0.0196, 70 -> 0 failing outputs vs the ORT golden).
        x32 = self._scratch("bnx32_%s" % _sanitize(out))
        self._emit("dense_f16_f32", [r["buf"]], x32, len=int(n_el))
        self.stats["dense_cvt"] = self.stats.get("dense_cvt", 0) + 1

        def full32(vec: np.ndarray, tag: str) -> str:
            if not np.any(vec):
                return self._zero_buf(4 * n_el)
            return self._hex_buf(np.tile(vec.astype("<f4"), N * H * W).tobytes(), tag)

        bfull = full32(scp, "bnsc32_" + _sanitize(out))
        cur = self._scratch("bnmul_%s" % _sanitize(out))
        self._emit("tile_mul_f32", [x32, bfull], cur, len=int(n_el))
        self.stats["tile_ops"] += 1
        if np.any(shp):
            hfull = full32(shp, "bnsh32_" + _sanitize(out))
            add_out = self._scratch("bnadd_%s" % _sanitize(out))
            self._emit("tile_add_f32", [cur, hfull], add_out, len=int(n_el))
            self.stats["tile_ops"] += 1
            cur = add_out
        out_buf = self._out_buf(out)
        self._emit("dense_f32_f16", [cur], out_buf, len=int(n_el))
        self.stats["dense_cvt"] += 1
        if ncl1d:
            self.ready[out] = {"buf": out_buf, "rank": 4, "N": N, "H": 1, "W": W,
                               "C": C, "Cp": Cp, "logical_shape": (N, C, 1, W),
                               "ncl1d": True, "ncl_logical_shape": out_shape}
        else:
            self.ready[out] = {"buf": out_buf, "rank": 4, "N": N, "H": H, "W": W,
                               "C": C, "Cp": Cp, "logical_shape": out_shape}

    # -------------------------------------------------------------- concat
    # ------------------------------------------- kc-asm missing-op nodes
    def _require_xops(self, node: Node, what: str):
        if XOPS is None:
            raise _err("E_LOWERING", "%s %r requires xmnpu_ops (missing-op kernels) which is unavailable"
                       % (what, node.name or (node.outputs[0] if node.outputs else "")),
                       node=node.name, op=node.op,
                       hint="provide tools/xmnpu_ops.py from kc-asm")
        return XOPS

    def _lower_softmax(self, idx: int, node: Node) -> None:
        out = node.outputs[0]
        out_shape = self._shape_of(out)
        rank = len(out_shape)
        axis = int(node.attrs.get("axis", -1))
        if axis < 0:
            axis += rank
        xops = self._require_xops(node, "Softmax")
        nhwc_in = None
        ncl1d_in = None
        if rank == 2:
            N, C = out_shape
            if axis != 1:
                raise _err("E_LOWERING", "Softmax %r: rank-2 axis=%d unsupported (last axis only)"
                           % (node.name or out, axis), node=node.name or out, op=node.op)
            rows, cols = int(N), int(C)
        elif rank == 3:
            r0 = self._ensure_ready(node.inputs[0])
            if r0.get("ncl1d"):
                # NCL [N,C,L] on a lifted NCL operand (Conv1d/Pool1d/BN1d
                # Stage A contract): physical NHWC [N,1,L,Cp].
                # axis=1 (C): channels are contiguous within each (n,l) row, so
                #   softmax_f16(rows=N*L, cols=C, cp=Cp) is exact.
                # axis=2 (L): the L axis is strided by Cp; materialize one row
                #   per (n,c) channel, softmax over L, scatter back (helper).
                # axis=0 (N) reduces across batch -- no strided-batch primitive,
                #   fail closed.
                N, C, L = out_shape
                if axis == 2:
                    self._lower_softmax_ncl_axis2(r0, node, out, out_shape)
                    return
                if axis != 1:
                    raise _err("E_LOWERING",
                               "Softmax %r: NCL rank-3 supports axis=1 (C) and axis=2 (L), got axis=%d"
                               % (node.name or out, axis), node=node.name or out, op=node.op,
                               hint="axis=0 (N) reduces across batch; the physical NHWC "
                                    "[N,1,L,Cp] layout has no strided-batch reduce primitive; "
                                    "use axis=1 (C) / axis=2 (L) or restructure the graph")
                N, C, L, Cp, L_phys = self._ncl1d_geom(r0, out_shape, node.name or out, node.op)
                rows, cols = int(N * L_phys), int(C)
                ncl1d_in = r0
            else:
                N, L, C = out_shape
                if axis != 2:
                    raise _err("E_LOWERING", "Softmax %r: rank-3 (NLC) supports last axis=2 only, got axis=%d"
                               % (node.name or out, axis), node=node.name or out, op=node.op)
                rows, cols = int(N * L), int(C)
        elif rank == 4:
            r0 = self._ensure_ready(node.inputs[0])
            if r0.get("nhwc"):
                # NHWC logical tensor [N,H,W,C] with physical [N,H,W,Cp]:
                # softmax over the last axis.  softmax_f16 handles a packed
                # [rows, cp] buffer and ignores the padded channels.
                if axis != 3:
                    raise _err("E_LOWERING",
                               "Softmax %r: NHWC logical input supports last axis=3 only, got axis=%d"
                               % (node.name or out, axis), node=node.name or out, op=node.op,
                               hint="transpose the NHWC tensor to NCHW before non-channel Softmax")
                N, H, W, C = out_shape
                if tuple(out_shape) != (int(r0["N"]), int(r0["H"]), int(r0["W"]), int(r0["C"])):
                    raise _err("E_LOWERING",
                               "Softmax %r: NHWC logical shape mismatch: output %r vs input "
                               "N=%d H=%d W=%d C=%d"
                               % (node.name or out, list(out_shape), r0["N"], r0["H"], r0["W"], r0["C"]),
                               node=node.name or out, op=node.op)
                if int(r0["Cp"]) != _align(int(C)):
                    raise _err("E_LOWERING",
                               "Softmax %r: NHWC channel padding Cp=%d does not match C=%d"
                               % (node.name or out, int(r0["Cp"]), int(C)),
                               node=node.name or out, op=node.op)
                nhwc_in = r0
                rows, cols = int(N * H * W), int(C)
            else:
                N, C, H, W = out_shape
                if axis != 1:
                    raise _err("E_LOWERING",
                               "Softmax %r: rank-4 NCHW supports channel axis=1 only, got axis=%d"
                               % (node.name or out, axis), node=node.name or out, op=node.op,
                               hint="physical NLC keeps only C contiguous; transpose non-channel axes explicitly")
                rows, cols = int(N * H * W), int(C)
        else:
            raise _err("E_LOWERING",
                       "Softmax %r: rank-%d output unsupported (rank-2 NC / rank-3 NLC last axis / rank-4 NCHW channel axis only)"
                       % (node.name or out, rank), node=node.name or out, op=node.op)
        if rows <= 0 or cols <= 0:
            raise _err("E_LOWERING",
                       "Softmax %r: empty tensor (rows=%d, cols=%d) is not supported"
                       % (node.name or out, rows, cols), node=node.name or out, op=node.op)
        if rows > 60000:
            raise _err("E_LOWERING", "Softmax %r: rows=%d exceeds kernel row limit 60000"
                       % (node.name or out, rows), node=node.name or out, op=node.op)
        cp = _align(cols)
        if nhwc_in is not None:
            r = nhwc_in
        elif ncl1d_in is not None:
            r = ncl1d_in
        else:
            r = self._operand_ready_same(node, node.inputs[0], out_shape, cp)
            if r.get("nhwc"):
                raise _err("E_LOWERING",
                           "Softmax %r: NHWC logical input view is not supported for rank-%d"
                           % (node.name or out, rank), node=node.name or out, op=node.op,
                           hint="transpose the NHWC-flagged tensor to NCHW logical order before Softmax")
        out_buf = self._out_buf(out)
        xops.softmax_f16(self, r["buf"], out_buf, rows=rows, cols=cols, cp=cp, dtype="f16")
        self.stats["softmax_ops"] = self.stats.get("softmax_ops", 0) + 1
        if nhwc_in is not None:
            rr = {"buf": out_buf, "rank": 4, "N": int(out_shape[0]),
                  "H": int(out_shape[1]), "W": int(out_shape[2]),
                  "C": int(out_shape[3]), "Cp": cp, "logical_shape": out_shape,
                  "nhwc": True}
        elif ncl1d_in is not None:
            # rank-3 NCL [N,C,L] output: lifted rank-4 NHWC physical [N,1,L,Cp]
            # (same contract as _ready_after_f32_activation ncl1d) so downstream
            # 1-D ops and boundary IO see logical NCL.
            N, C, L = out_shape
            rr = {"buf": out_buf, "rank": 4, "N": int(N), "H": 1, "W": int(L),
                  "C": int(C), "Cp": cp, "logical_shape": (int(N), int(C), 1, int(L)),
                  "ncl1d": True, "ncl_logical_shape": tuple(out_shape)}
        else:
            rr = {"buf": out_buf, "rank": rank, "N": int(out_shape[0]), "H": 1, "W": 1,
                  "C": cols, "Cp": cp, "logical_shape": out_shape}
            if rank == 3:
                rr["L"] = int(out_shape[1])
            elif rank == 4:
                rr["H"] = int(out_shape[2])
                rr["W"] = int(out_shape[3])
        self.ready[out] = rr

    def _lower_softmax_ncl_axis2(self, r0: Dict[str, Any], node: Node, out: str,
                                 out_shape: Tuple[int, ...]) -> None:
        """Lower rank-3 NCL [N,C,L] Softmax over axis=2 (length axis L).

        The physical NHWC [N,1,L,Cp] layout strides the L axis by Cp, so
        softmax_f16 (contiguous-row reduce) cannot be applied in place.  Instead:
          1. materialize one row per (n,c) channel -- scratch [N*C, cpL] with
             cpL=align(L) -- via a per-channel copy2d (source strided by Cp,
             dest contiguous);
          2. softmax_f16(rows=N*C, cols=L, cp=cpL) -- numerically stable
             (max-shift, exp clamp at -18);
          3. scatter the result back into physical [N,1,L,Cp] via a per-channel
             copy2d (source contiguous, dest strided by Cp).
        L padding columns (cpL-L) are never read by the reduction (softmax packs
        only cols=L) and the output buffer is zero-initialised, so channel padding
        (Cp-C) and L padding stay zero.  Pure copy2d + softmax_f16 -- no new
        kernel/ELF/plan ABI/guard.
        """
        label = node.name or out
        N, C, L, Cp, L_phys = self._ncl1d_geom(r0, out_shape, label, node.op)
        if int(L_phys) != int(L):
            raise _err("E_LOWERING",
                       "Softmax %r: NCL axis=2 physical length W=%d != logical L=%d"
                       % (label, L_phys, L), node=label, op=node.op)
        rows = int(N) * int(C)
        cols = int(L)
        cpL = _align(cols)
        # fail-closed limit diagnostics (never silently mis-compute)
        if rows <= 0 or cols <= 0:
            raise _err("E_LOWERING",
                       "Softmax %r: empty tensor (rows=N*C=%d, cols=L=%d) is not supported"
                       % (label, rows, cols), node=label, op=node.op)
        if rows > 60000:
            raise _err("E_LOWERING",
                       "Softmax %r: rows=N*C=%d exceeds kernel row limit 60000"
                       % (label, rows), node=label, op=node.op)
        if cols > 65535:
            raise _err("E_LOWERING",
                       "Softmax %r: cols=L=%d exceeds TMA width limit 65535"
                       % (label, cols), node=label, op=node.op)
        if Cp > 65535:
            raise _err("E_LOWERING",
                       "Softmax %r: channel pad Cp=%d exceeds TMA stride limit 65535"
                       % (label, Cp), node=label, op=node.op)
        # axis=2 materialization emits 2 copy2d nodes per (n,c) channel pair;
        # cap the expansion so pathological N*C fails closed instead of exploding.
        if rows > 32768:
            raise _err("E_LOWERING",
                       "Softmax %r: NCL axis=2 needs 2 copy2d nodes per (n,c) pair "
                       "(N*C=%d > 32768); reduce N*C or restructure the graph"
                       % (label, rows), node=label, op=node.op)
        xops = self._require_xops(node, "Softmax")
        src_buf = r0["buf"]
        # 1. materialize scratch [N*C, cpL]: row (n*C+c) = x[n, :, c]
        scratch = self._scratch("sm_ncl_a2_%s" % _sanitize(out))
        for n in range(int(N)):
            for c in range(int(C)):
                self._copy2d(src_buf, scratch, rows=int(L), copy=1,
                             src_row=int(Cp), dst_row=1,
                             src_off=int(n) * int(L) * int(Cp) + int(c),
                             dst_off=(int(n) * int(C) + int(c)) * cpL)
        # 2. softmax over L for each (n,c) row
        sm_buf = self._scratch("sm_ncl_a2s_%s" % _sanitize(out))
        xops.softmax_f16(self, scratch, sm_buf, rows=rows, cols=cols, cp=cpL,
                         dtype="f16")
        self.stats["softmax_ops"] = self.stats.get("softmax_ops", 0) + 1
        # 3. scatter sm_buf rows back into physical [N,1,L,Cp]
        out_buf = self._out_buf(out)
        phys_bytes = int(N) * int(L) * int(Cp) * 2
        for n in range(int(N)):
            for c in range(int(C)):
                self._copy2d(sm_buf, out_buf, rows=int(L), copy=1,
                             src_row=1, dst_row=int(Cp),
                             src_off=(int(n) * int(C) + int(c)) * cpL,
                             dst_off=int(n) * int(L) * int(Cp) + int(c),
                             out_bytes=phys_bytes)
        # ncl1d lifted-ready output contract (same as axis=1 path)
        rr = {"buf": out_buf, "rank": 4, "N": int(N), "H": 1, "W": int(L),
              "C": int(C), "Cp": Cp, "logical_shape": (int(N), int(C), 1, int(L)),
              "ncl1d": True, "ncl_logical_shape": tuple(out_shape)}
        self.ready[out] = rr

    def _lower_exp(self, idx: int, node: Node) -> None:
        out = node.outputs[0]
        out_shape = self._shape_of(out)
        rank = len(out_shape)
        if rank == 4:
            N, C, H, W = out_shape
            rows, cols = N * H * W, C
            L = 1
        elif rank == 3:
            N, L, C = out_shape
            rows, cols, H, W = N * L, C, 1, 1
        elif rank == 2:
            N, C = out_shape
            rows, cols, L, H, W = N, C, 1, 1, 1
        else:
            raise _err("E_LOWERING", "Exp %r: rank-%d output unsupported" % (node.name or out, rank),
                       node=node.name or out, op=node.op)
        cp = _align(cols)
        n_el = int(rows) * cp
        r = self._operand_ready_same(node, node.inputs[0], out_shape, cp)
        tmp = self._scratch("exp_%s" % _sanitize(out))
        tns = self._tile_nodes("exp", r["buf"], tmp, n_el, "f16")
        if tns is not None:
            for nd in tns:
                self.nodes.append(dict(nd))
                self.stats["emitted_nodes"] += 1
                self.stats["tileir_nodes"] += 1
            self.stats["tileir_ops"] += 1
        else:
            xops = self._require_xops(node, "Exp")
            xops.tile_exp_f16(self, r["buf"], tmp, n_el, dtype="f16")
        out_buf = self._out_buf(out)
        # copy valid channels only, keeping padded columns of the output zero
        self._copy2d(tmp, out_buf, rows=int(rows), copy=int(cols),
                     src_row=cp, dst_row=cp)
        self.stats["exp_ops"] = self.stats.get("exp_ops", 0) + 1
        self.stats["tile_ops"] = self.stats.get("tile_ops", 0) + 1
        rr = {"buf": out_buf, "rank": rank, "N": int(N), "H": int(H), "W": int(W),
              "C": int(cols), "Cp": cp, "logical_shape": out_shape}
        if rank == 3:
            rr["L"] = int(L)
        self.ready[out] = rr

    def _lower_reduce(self, idx: int, node: Node) -> None:
        """P1 ReduceMean/Sum/Max/Min/Prod for rank-4 NCHW / rank-3 NLC / rank-2 NC f16 buffers.

        Supported reductions:
          * rank-4 NCHW: axes {2,3} keepdims 0/1; single axis {2}/{3}
            keepdims=1; batch sets {0}, {0,2}, {0,2,3} keepdims=1
            (outer=1, D covers the reduced outer dims, inner=kept non-channel
            dims times Cp); channel axis {1} keepdims=1.
          * rank-3 NLC: axis {1} keepdims 0/1; batch axis {0} keepdims 0/1;
            {0,1} keepdims=1; channel axis {2} keepdims 0/1.
          * rank-2 NC: batch axis {0} keepdims=1; channel axis {1} keepdims=1.
          * rank-3 NCL (ncl1d lifted [N,C,L], physical NHWC [N,1,L,Cp]): length
            axis {2} (axes=[2] or [-1]) keepdims 0/1 for mean/sum/max/min/prod.
            keepdims=1 -> logical [N,C,1] (ncl1d, physical [N,1,1,Cp]);
            keepdims=0 -> logical [N,C] rank-2 NC (physical [N,Cp]; padding
            columns C..Cp-1 hold reduction-of-padding and are never exposed by
            IO since unpack reads only :C).  For prod the reduce is per-column
            independent (output[o,c] = product over the D rows of column c), so
            the padding columns C..Cp-1 only produce padding output columns
            (product of the zero padding); valid channels :C read only valid
            input columns and are unaffected by padding.  axes {0}/{1} /
            multi-axis / all-axis on NCL fail closed.

        Unsupported (explicit E_LOWERING): channel-axis cases that would produce a
        rank/order with no P1 carrier (rank-4 C keepdims=0 -> [N,H,W]; rank-2 C
        keepdims=0 -> [N]); ReduceProd on channel axis when C!=Cp (padding zeros
        would pollute the product); reductions whose output rank/order does not
        match P1 NLC/NC convention (e.g. rank-4 H/W keepdims=0, batch keepdims=0
        except the supported rank-3 cases); inner row stride > MAX_DIM; omitted
        axes (ONNX all-axis reduction) and other axis sets. Empty axes with
        noop_with_empty_axes=1 is an identity view.
        """
        op = node.op
        modes = {"ReduceMean": "mean", "ReduceSum": "sum",
                 "ReduceMax": "max", "ReduceMin": "min",
                 "ReduceProd": "prod"}
        mode = modes.get(op)
        out = node.outputs[0]
        label = node.name or out
        if mode is None:
            raise _err("E_LOWERING", "%s %r: unsupported reduce op" % (op, label),
                       node=label, op=op)
        out_shape = self._shape_of(out)
        xops = self._require_xops(node, op)
        xin = node.inputs[0]
        in_shape = self._shape_of(xin)
        rank = len(in_shape)
        if rank not in (2, 3, 4):
            raise _err("E_LOWERING",
                       "%s %r: only rank-4 NCHW / rank-3 NLC / rank-2 NC input reduce supported, got %r"
                       % (op, label, list(in_shape)), node=label, op=op)
        r = self._ensure_ready(xin)
        if r.get("nhwc"):
            raise _err("E_LOWERING", "%s %r: NHWC logical input view is not supported"
                       % (op, label), node=label, op=op)
        if rank == 4:
            N, C, H, W = (int(d) for d in in_shape)
            L = 1
        elif rank == 3:
            if r.get("ncl1d"):
                N, C, L = (int(d) for d in in_shape)  # NCL [N,C,L]
            else:
                N, L, C = (int(d) for d in in_shape)  # NLC [N,L,C]
            H, W = 1, 1
        else:
            N, C = (int(d) for d in in_shape)
            L, H, W = 1, 1, 1
        if N <= 0 or C <= 0 or H <= 0 or W <= 0 or L <= 0:
            raise _err("E_SHAPE_INFER", "%s %r: non-positive input shape %r"
                       % (op, label, list(in_shape)), node=label, op=op)
        axes_raw = node.attrs.get("axes", None)
        if axes_raw is None:
            axes = list(range(rank))
        elif isinstance(axes_raw, (list, tuple)):
            axes = [int(a) for a in axes_raw]
        else:
            axes = [int(axes_raw)]
        na = set()
        for a in axes:
            if a < -rank or a >= rank:
                raise _err("E_ATTR_VALUE", "%s %r: axis %d out of range for rank %d"
                           % (op, label, a, rank), node=label, op=op)
            na.add(a + rank if a < 0 else a)
        keep = int(node.attrs.get("keepdims", 1))
        noop = int(node.attrs.get("noop_with_empty_axes", 0))
        if not na:
            if r.get("ncl1d") and rank == 3:
                raise _err("E_LOWERING",
                           "%s %r: rank-3 NCL input requires an explicit length axis "
                           "axes=[2] or [-1]; empty/all-axis reduction is not supported"
                           % (op, label), node=label, op=op)
            if noop != 1:
                na = set(range(rank))
            else:
                if tuple(out_shape) != tuple(in_shape):
                    raise _err("E_SHAPE_INFER", "%s %r: noop identity output shape %r != input %r"
                               % (op, label, list(out_shape), list(in_shape)),
                               node=label, op=op)
                self.ready[out] = dict(r, logical_shape=tuple(int(d) for d in out_shape))
                self.stats["reduce_noop"] = self.stats.get("reduce_noop", 0) + 1
                return
        Cp = _align(C)
        if rank == 3 and na == {1, 2} and keep == 1:
            # LayerNorm axis=1 (or axis=1 on NCL/NLC rank-3): reduce the two
            # trailing logical axes (C and L) together, keepdims=1 ->
            # [N,1,1].  Two same-type reduce_f16 stages:
            #   1) over L per channel buffer: outer=N, D=L, inner=Cp
            #      (NCL physical [N,1,L,Cp]); for NLC the same outer/D/inner
            #      applies because physical rows are [N*L, Cp] and each batch
            #      block is L rows of Cp.  Stage-1 output is [N, Cp].
            #   2) compact the valid C columns (skip padding) and reduce over
            #      C per batch: outer=N, D=C, inner=1 -> [N] scalars, then
            #      place each scalar in column 0 of an [N,1,1] buffer (Cp=16).
            # No new kernel/ABI: reuses reduce_f16 + copy2d.
            ncl = bool(r.get("ncl1d"))
            if ncl:
                if r.get("rank") != 4 or int(r.get("H", 0)) != 1:
                    raise _err("E_LOWERING",
                               "%s %r: rank-3 NCL input must be the lifted NHWC buffer "
                               "[N,1,L,Cp] (ncl1d rank-4)" % (op, label),
                               node=label, op=op)
                if (int(r["N"]), int(r["W"]), int(r["C"]), int(r["Cp"])) != (N, L, C, Cp):
                    raise _err("E_LOWERING", "%s %r: input buffer layout mismatch" % (op, label),
                               node=label, op=op)
            else:
                if (r.get("rank") != 3 or int(r.get("L", -1)) != L
                        or (int(r["N"]), int(r["C"]), int(r["Cp"])) != (N, C, Cp)):
                    raise _err("E_LOWERING", "%s %r: input buffer layout mismatch" % (op, label),
                               node=label, op=op)
            if tuple(out_shape) != (N, 1, 1):
                raise _err("E_SHAPE_INFER",
                           "%s %r: keepdims=%d output shape %r != expected %r"
                           % (op, label, keep, list(out_shape), [N, 1, 1]),
                           node=label, op=op)
            if Cp > int(xops.MAX_DIM):
                raise _err("E_LOWERING",
                           "%s %r: reduction row stride inner=%d exceeds MAX_DIM=%d "
                           "(TMA row-stride limit); reduce over a smaller axis or "
                           "split/transpose the reduction first"
                           % (op, label, Cp, int(xops.MAX_DIM)), node=label, op=op)
            tmp1 = self._unique("redlc_l_%s" % _sanitize(out))
            xops.reduce(self, r["buf"], tmp1, mode, N, L, Cp, dtype="f16")
            self.stats["reduce_ops"] = self.stats.get("reduce_ops", 0) + 1
            src2 = tmp1
            if C != Cp:
                compact = self._unique("redlc_c_%s" % _sanitize(out))
                self._copy2d(tmp1, compact, rows=N, copy=C, src_row=Cp, dst_row=C)
                src2 = compact
            tmp2 = self._unique("redlc_out_%s" % _sanitize(out))
            xops.reduce(self, src2, tmp2, mode, N, C, 1, dtype="f16")
            self.stats["reduce_ops"] = self.stats.get("reduce_ops", 0) + 1
            out_buf = self._out_buf(out)
            out_Cp = _align(1)
            z = self._zero_buf(N * out_Cp * 2)
            self._copy2d(z, out_buf, rows=N, copy=out_Cp, src_row=out_Cp, dst_row=out_Cp)
            self._copy2d(tmp2, out_buf, rows=N, copy=1, src_row=1, dst_row=out_Cp)
            if ncl:
                self.ready[out] = {"buf": out_buf, "rank": 4, "N": N, "H": 1, "W": 1,
                                   "C": 1, "Cp": out_Cp, "logical_shape": (N, 1, 1, 1),
                                   "ncl1d": True, "ncl_logical_shape": (N, 1, 1)}
            else:
                self.ready[out] = {"buf": out_buf, "rank": 3, "N": N, "L": 1, "H": 1,
                                   "W": 1, "C": 1, "Cp": out_Cp,
                                   "logical_shape": (N, 1, 1)}
            return
        if rank == 4:
            if r.get("rank") != 4 or (r["N"], r["H"], r["W"], r["C"], r["Cp"]) != (N, H, W, C, Cp):
                raise _err("E_LOWERING", "%s %r: input buffer layout mismatch" % (op, label),
                           node=label, op=op)
            if na == {2, 3}:
                exp_shape = (N, C, 1, 1) if keep else (N, C)
                outer, D, inner = N, H * W, Cp
                if keep:
                    ready = {"buf": None, "rank": 4, "N": N, "H": 1, "W": 1,
                             "C": C, "Cp": Cp}
                else:
                    ready = {"buf": None, "rank": 2, "N": N, "H": 1, "W": 1,
                             "C": C, "Cp": Cp}
            elif na == {1}:
                # Channel-axis reduction over C (logical axis 1 in NCHW).
                # Physical [N,H,W,Cp]: each spatial row has C logical channels
                # then Cp-C zero padding. Reduce first C elements per row
                # (D=C, inner=1). Mean divides by logical C (not Cp).
                # prod with padding would multiply by zeros -> wrong; reject.
                if mode == "prod" and C != Cp:
                    raise _err("E_LOWERING",
                               "%s %r: channel-axis prod requires C%%16==0 (no channel padding), got C=%d Cp=%d"
                               % (op, label, C, Cp), node=label, op=op)
                if keep != 1:
                    raise _err("E_LOWERING",
                               "%s %r: rank-4 channel-axis reduction keepdims=0 is not supported "
                               "(no native [N,H,W] carrier); use keepdims=1" % (op, label),
                               node=label, op=op)
                exp_shape = (N, 1, H, W)
                outer, D, inner = N * H * W, C, 1
                ready = {"buf": None, "rank": 4, "N": N, "H": H, "W": W,
                         "C": 1, "Cp": _align(1),
                         "_repack_scalar_rows": N * H * W}
            elif na in ({2}, {3}) and keep == 1:
                if na == {2}:
                    exp_shape = (N, C, 1, W)
                    outer, D, inner = N, H, W * Cp
                    oH, oW = 1, W
                else:
                    exp_shape = (N, C, H, 1)
                    outer, D, inner = N * H, W, Cp
                    oH, oW = H, 1
                ready = {"buf": None, "rank": 4, "N": N, "H": oH, "W": oW,
                         "C": C, "Cp": Cp}
            elif keep == 1 and na in ({0}, {0, 2}, {0, 2, 3}):
                if na == {0}:
                    exp_shape = (1, C, H, W)
                    outer, D, inner = 1, N, H * W * Cp
                    ready = {"buf": None, "rank": 4, "N": 1, "H": H, "W": W,
                             "C": C, "Cp": Cp}
                elif na == {0, 2}:
                    exp_shape = (1, C, 1, W)
                    outer, D, inner = 1, N * H, W * Cp
                    ready = {"buf": None, "rank": 4, "N": 1, "H": 1, "W": W,
                             "C": C, "Cp": Cp}
                else:
                    exp_shape = (1, C, 1, 1)
                    outer, D, inner = 1, N * H * W, Cp
                    ready = {"buf": None, "rank": 4, "N": 1, "H": 1, "W": 1,
                             "C": C, "Cp": Cp}
            else:
                raise _err("E_LOWERING",
                           "%s %r: unsupported axes %r keepdims=%d; P1 supports "
                           "axes {2,3} (keepdims 0/1), single axis {2}/{3} (keepdims=1), "
                           "batch sets {0}/{0,2}/{0,2,3} (keepdims=1), "
                           "channel axis {1} (keepdims 0/1)"
                           % (op, label, axes, keep), node=label, op=op)
        elif rank == 3 and r.get("ncl1d"):
            # rank-3 NCL [N,C,L] (physical NHWC [N,1,L,Cp], Cp=align16(C)):
            # reduce over the length axis (logical axis 2).  The lifted buffer is
            # rank-4 [N,1,L,Cp]; xmnpu_ops.reduce_f16 with outer=N, D=L, inner=Cp
            # reduces the L rows of each batch group over the Cp channel columns,
            # producing [N,Cp] where column c is the reduction of logical channel c
            # over L.  Columns C..Cp-1 reduce the zero padding (harmless; IO and
            # unpack read only :C).  Same primitive/semantics as rank-3 NCL
            # GlobalMaxPool (reduce_f16 max over L).
            if r.get("rank") != 4 or r.get("H") != 1:
                raise _err("E_LOWERING",
                           "%s %r: rank-3 NCL input must be the lifted NHWC buffer "
                           "[N,1,L,Cp] (ncl1d rank-4)" % (op, label),
                           node=label, op=op)
            if (r["N"], r["W"], r["C"], r["Cp"]) != (N, L, C, Cp):
                raise _err("E_LOWERING", "%s %r: input buffer layout mismatch" % (op, label),
                           node=label, op=op)
            if na != {2}:
                raise _err("E_LOWERING",
                           "%s %r: unsupported rank-3 NCL axes %r keepdims=%d; P1 supports "
                           "only the length axis {2} (axes=[2] or [-1]) with keepdims 0/1 "
                           "for mean/sum/max/min/prod" % (op, label, axes, keep),
                           node=label, op=op)
            if keep == 1:
                exp_shape = (N, C, 1)
                outer, D, inner = N, L, Cp
                ready = {"buf": None, "rank": 4, "N": N, "H": 1, "W": 1,
                         "C": C, "Cp": Cp, "ncl1d": True,
                         "ncl_logical_shape": (N, C, 1),
                         "_logical_override": (N, C, 1, 1)}
            else:
                exp_shape = (N, C)
                outer, D, inner = N, L, Cp
                ready = {"buf": None, "rank": 2, "N": N, "H": 1, "W": 1,
                         "C": C, "Cp": Cp}
        elif rank == 3:
            if (r.get("rank") != 3 or r.get("L") != L
                    or (r["N"], r["C"], r["Cp"]) != (N, C, Cp)):
                raise _err("E_LOWERING", "%s %r: input buffer layout mismatch" % (op, label),
                           node=label, op=op)
            if na == {1}:
                exp_shape = (N, 1, C) if keep else (N, C)
                outer, D, inner = N, L, Cp
                if keep:
                    ready = {"buf": None, "rank": 3, "N": N, "L": 1, "H": 1, "W": 1,
                             "C": C, "Cp": Cp}
                else:
                    ready = {"buf": None, "rank": 2, "N": N, "H": 1, "W": 1,
                             "C": C, "Cp": Cp}
            elif na == {2}:
                # Channel-axis reduction over C (last axis in NLC).
                # Physical [N*L, Cp], reduce first C per row.
                if mode == "prod" and C != Cp:
                    raise _err("E_LOWERING",
                               "%s %r: channel-axis prod requires C%%16==0 (no channel padding), got C=%d Cp=%d"
                               % (op, label, C, Cp), node=label, op=op)
                outer, D, inner = N * L, C, 1
                if keep:
                    exp_shape = (N, L, 1)
                    ready = {"buf": None, "rank": 3, "N": N, "L": L, "H": 1, "W": 1,
                             "C": 1, "Cp": _align(1),
                             "_repack_scalar_rows": N * L}
                else:
                    # keepdims=0 [N,L]: represent as rank-2 [N,L] where L is in
                    # the C slot (physical [N, align(L)]). The reduce produces
                    # N*L contiguous scalars; repack into [N, align(L)] rows.
                    exp_shape = (N, L)
                    ready = {"buf": None, "rank": 2, "N": N, "H": 1, "W": 1,
                             "C": L, "Cp": _align(L),
                             "_repack_scalar_rows": N * L,
                             "_repack_as_rank2_nl": True}
            elif na == {0}:
                exp_shape = (1, L, C) if keep else (L, C)
                outer, D, inner = 1, N, L * Cp
                if keep:
                    ready = {"buf": None, "rank": 3, "N": 1, "L": L, "H": 1, "W": 1,
                             "C": C, "Cp": Cp}
                else:
                    ready = {"buf": None, "rank": 2, "N": L, "H": 1, "W": 1,
                             "C": C, "Cp": Cp}
            elif na == {0, 1} and keep == 1:
                exp_shape = (1, 1, C)
                outer, D, inner = 1, N * L, Cp
                ready = {"buf": None, "rank": 3, "N": 1, "L": 1, "H": 1, "W": 1,
                         "C": C, "Cp": Cp}
            else:
                raise _err("E_LOWERING",
                           "%s %r: unsupported rank-3 axes %r keepdims=%d; P1 supports "
                           "rank-3 NLC axis 1 (keepdims 0/1), channel axis 2 (keepdims 0/1), "
                           "and batch sets {0} (keepdims 0/1), {0,1} (keepdims=1)"
                           % (op, label, axes, keep), node=label, op=op)
        else:
            if (r.get("rank") != 2 or (r["N"], r["C"], r["Cp"]) != (N, C, Cp)):
                raise _err("E_LOWERING", "%s %r: input buffer layout mismatch" % (op, label),
                           node=label, op=op)
            if na == {0} and keep == 1:
                exp_shape = (1, C)
                outer, D, inner = 1, N, Cp
                ready = {"buf": None, "rank": 2, "N": 1, "H": 1, "W": 1,
                         "C": C, "Cp": Cp}
            elif na == {1}:
                # Channel-axis reduction over C (last axis in NC).
                # Physical [N, Cp], reduce first C per row.
                if mode == "prod" and C != Cp:
                    raise _err("E_LOWERING",
                               "%s %r: channel-axis prod requires C%%16==0 (no channel padding), got C=%d Cp=%d"
                               % (op, label, C, Cp), node=label, op=op)
                outer, D, inner = N, C, 1
                if keep:
                    exp_shape = (N, 1)
                    ready = {"buf": None, "rank": 2, "N": N, "H": 1, "W": 1,
                             "C": 1, "Cp": _align(1),
                             "_repack_scalar_rows": N}
                else:
                    # keepdims=0 would yield rank-1 [N], but P1 has no rank-1
                    # buffer/io_layout carrier. Keepdims=1 is the common LN case.
                    raise _err("E_LOWERING",
                               "%s %r: rank-2 channel-axis reduction keepdims=0 produces rank-1 output "
                               "(no rank-1 carrier/io_layout); use keepdims=1" % (op, label),
                               node=label, op=op)
            else:
                raise _err("E_LOWERING",
                           "%s %r: unsupported rank-2 axes %r keepdims=%d; P1 supports "
                           "rank-2 NC batch axis {0} (keepdims=1) and channel axis {1} (keepdims 0/1)"
                           % (op, label, axes, keep), node=label, op=op)
        if tuple(out_shape) != exp_shape:
            raise _err("E_SHAPE_INFER", "%s %r: keepdims=%d output shape %r != expected %r"
                       % (op, label, keep, list(out_shape), list(exp_shape)),
                       node=label, op=op)
        if int(inner) > int(xops.MAX_DIM):
            raise _err("E_LOWERING", "%s %r: reduction row stride inner=%d exceeds "
                       "MAX_DIM=%d (TMA row-stride limit); reduce over a smaller "
                       "axis or split/transpose the reduction first"
                       % (op, label, int(inner), int(xops.MAX_DIM)),
                       node=label, op=op)
        repack_rows = ready.pop("_repack_scalar_rows", None)
        repack_rank2_nl = ready.pop("_repack_as_rank2_nl", False)
        logical_override = ready.pop("_logical_override", None)
        if repack_rows is not None:
            # Channel-axis reduce produced `repack_rows` scalar f16 values
            # contiguous (one per row). reduce_f16 writes outer*inner scalars.
            # Physical rows are [outer, Cp] but we only reduce first D=C channels.
            # Compact to [outer, D] when padded (Cp != D) so reduce sees contiguous rows.
            src_buf = r["buf"]
            red_outer = int(outer)
            red_D = int(D)
            red_inner = int(inner)
            if red_inner == 1 and red_D != int(r.get("Cp", red_D)):
                compact = self._unique("redcc_%s" % _sanitize(out))
                src_Cp = int(r["Cp"])
                self._copy2d(src_buf, compact, rows=red_outer, copy=red_D,
                             src_row=src_Cp, dst_row=red_D)
                src_buf = compact
            # Explicit opt-in (default off): P2 reduce_anyd_v1 graph-level
            # composition for narrow supported rank-2 axis=1 keepdims=1 case.
            # Unsupported/disabled -> legacy reduce_f16 path (default unchanged).
            ra = None
            if (self.reduce_anyd and red_inner == 1 and not repack_rank2_nl
                    and ready.get("rank") == 2):
                ra = self._reduce_anyd_nodes(node=node, src_buf=src_buf, mode=mode,
                                             R=red_outer, D=red_D, stride_a=red_D)
            if ra is not None:
                tmp_scalar = ra["tmp_out"]
            else:
                tmp_scalar = self._unique("redc_%s" % _sanitize(out))
                xops.reduce(self, src_buf, tmp_scalar, mode, red_outer, red_D, red_inner, dtype="f16")
                self.stats["reduce_ops"] = self.stats.get("reduce_ops", 0) + 1
            out_buf = self._out_buf(out)
            if repack_rank2_nl:
                # [N*L] scalars -> rank-2 [N, L] with Cp=align(L).
                # Source is contiguous N2*C2 scalars (row stride C2).
                N2 = int(ready["N"]); C2 = int(ready["C"]); Cp2 = int(ready["Cp"])
                if Cp2 != C2:
                    z = self._zero_buf(N2 * Cp2 * 2)
                    self._copy2d(z, out_buf, rows=N2, copy=Cp2, src_row=Cp2, dst_row=Cp2)
                self._copy2d(tmp_scalar, out_buf, rows=N2, copy=C2,
                             src_row=C2, dst_row=Cp2)
            elif ready.get("rank") == 4:
                # [N*H*W] scalars -> rank-4 [N,H,W,1] physical [N,H,W,Cp].
                # Place scalar i into row i, channel 0; zero-fill padding.
                N4 = int(ready["N"]); H4 = int(ready["H"]); W4 = int(ready["W"]); Cp4 = int(ready["Cp"])
                rows4 = N4 * H4 * W4
                if Cp4 > 1:
                    z = self._zero_buf(rows4 * Cp4 * 2)
                    self._copy2d(z, out_buf, rows=rows4, copy=Cp4, src_row=Cp4, dst_row=Cp4)
                self._copy2d(tmp_scalar, out_buf, rows=rows4, copy=1,
                             src_row=1, dst_row=Cp4)
            elif ready.get("rank") == 3:
                # [N*L] scalars -> rank-3 [N,L,1] physical [N,L,Cp].
                N3 = int(ready["N"]); L3 = int(ready["L"]); Cp3 = int(ready["Cp"])
                rows3 = N3 * L3
                if Cp3 > 1:
                    z = self._zero_buf(rows3 * Cp3 * 2)
                    self._copy2d(z, out_buf, rows=rows3, copy=Cp3, src_row=Cp3, dst_row=Cp3)
                self._copy2d(tmp_scalar, out_buf, rows=rows3, copy=1,
                             src_row=1, dst_row=Cp3)
            else:
                # rank-2 [N,1] (keepdims=1) or [N] logical override.
                N2 = int(ready["N"]); Cp2 = int(ready["Cp"])
                if Cp2 > 1:
                    z = self._zero_buf(N2 * Cp2 * 2)
                    self._copy2d(z, out_buf, rows=N2, copy=Cp2, src_row=Cp2, dst_row=Cp2)
                self._copy2d(tmp_scalar, out_buf, rows=N2, copy=1,
                             src_row=1, dst_row=Cp2)
        else:
            out_buf = self._out_buf(out)
            xops.reduce(self, r["buf"], out_buf, mode, int(outer), int(D), int(inner), dtype="f16")
            self.stats["reduce_ops"] = self.stats.get("reduce_ops", 0) + 1
        ready["buf"] = out_buf
        ready["logical_shape"] = tuple(logical_override) if logical_override is not None else out_shape
        self.ready[out] = ready

    def _instance_norm_channel_const(self, node: Node, out: str, role: str,
                                     slot: int, C: int, Cp: int) -> str:
        """Constant f16 [C] scale/B operand for instance_norm_f16, zero-padded to Cp.

        Shared by the rank-4 NCHW and rank-3 NCL [N,C,L] InstanceNormalization
        paths; error codes and messages are identical to the original inline
        closure (rank-4 behaviour unchanged).
        """
        nm = node.inputs[slot] if len(node.inputs) > slot else ""
        if not nm:
            raise _err("E_LOWERING",
                       "InstanceNormalization %r: missing %s input" % (node.name or out, role),
                       node=node.name or out, op=node.op)
        if not self._is_const(nm):
            raise _err("E_LOWERING",
                       "InstanceNormalization %r: %s %r must be a constant initializer "
                       "(runtime 1-D scale/bias inputs are not staged by P1 lowering)"
                       % (node.name or out, role, nm), node=node.name or out, op=node.op)
        arr = self._const_array(nm)
        if tuple(int(d) for d in arr.shape) != (C,):
            raise _err("E_SHAPE_INFER",
                       "InstanceNormalization %r: %s shape %r != [%d]"
                       % (node.name or out, role, list(arr.shape), C),
                       node=node.name or out, op=node.op)
        full = np.zeros(Cp, dtype=np.float16)
        full[:C] = np.asarray(arr, dtype=np.float32).astype(np.float16)
        return self._hex_buf(full.tobytes(), "in_" + role)

    def _ncl_operand_ready_for_in(self, node: Node, operand: str,
                                  N: int, C: int, L: int, Cp: int) -> Dict[str, Any]:
        """Validate that a rank-3 NCL InstanceNormalization operand is a lifted NCL buffer.

        Accepts the two ncl1d ready-entry conventions (same as the 1-D BN path):
        - rank-4 lifted [N,C,1,L] (graph-input lift / Conv1d / Pool1d / BN1d /
          activation-chain output), H==1, physical NHWC [N,1,L,Cp];
        - rank-3 GAP output [N,C,1] (physical [N,1,1,Cp]), H==W==L==1.
        NLC rank-3 inputs and geometry mismatches fail closed (E_LOWERING /
        E_SHAPE_INFER); no silent reinterpretation.
        """
        x_val = self._resolve(operand)
        xr = self._ensure_ready(operand)
        xin = self._shape_of(x_val)
        label = node.name or node.outputs[0]
        if len(xin) != 3:
            raise _err("E_LOWERING",
                       "InstanceNormalization %r: rank-3 NCL output requires a rank-3 [N,C,L] input, got %r"
                       % (label, list(xin)), node=label, op=node.op,
                       hint="1-D InstanceNormalization expects NCL [N,C,L]; NLC [N,L,C] rank-3 tensors "
                            "have no 1-D IN lowering (rewrite the graph to NCL)")
        if not xr.get("ncl1d"):
            raise _err("E_LOWERING",
                       "InstanceNormalization %r: input %r must be an NCL [N,C,L] tensor (lifted NCL "
                       "buffer, physical NHWC [N,1,L,Cp]); NLC rank-3 input is not supported"
                       % (label, operand), node=label, op=node.op,
                       hint="1-D InstanceNormalization expects NCL [N,C,L]; NLC [N,L,C] rank-3 tensors "
                            "have no 1-D IN lowering (rewrite the graph to NCL)")
        if xr["rank"] == 4:
            if int(xr["H"]) != 1:
                raise _err("E_LOWERING",
                           "InstanceNormalization %r: input %r is not a lifted NCL buffer "
                           "(rank-4 [N,C,1,L], physical NHWC [N,1,L,Cp])" % (label, operand),
                           node=label, op=node.op)
            Ni, Ci, Li = int(xr["N"]), int(xr["C"]), int(xr["W"])
        elif xr["rank"] == 3:
            # rank-3 NCL GAP output convention: [N,C,1], physical [N,1,1,Cp]
            if int(xr["H"]) != 1 or int(xr["W"]) != 1 or int(xr.get("L", 1)) != 1:
                raise _err("E_LOWERING",
                           "InstanceNormalization %r: input %r rank-3 NCL buffer must be [N,C,1] "
                           "(physical [N,1,1,Cp])" % (label, operand), node=label, op=node.op)
            Ni, Ci, Li = int(xr["N"]), int(xr["C"]), 1
        else:
            raise _err("E_LOWERING",
                       "InstanceNormalization %r: input %r is not a lifted NCL buffer "
                       "(rank-4 [N,C,1,L] or rank-3 [N,C,1], physical NHWC)" % (label, operand),
                       node=label, op=node.op)
        if (Ni, Ci, Li) != (N, C, L) or int(xr["Cp"]) != Cp:
            raise _err("E_SHAPE_INFER",
                       "InstanceNormalization %r: input %r NCL geometry [N=%d,C=%d,L=%d,Cp=%d] != "
                       "output [N=%d,C=%d,L=%d,Cp=%d]"
                       % (label, operand, Ni, Ci, Li, int(xr["Cp"]), N, C, L, Cp),
                       node=label, op=node.op)
        return xr

    def _lower_instance_norm_ncl1d(self, node: Node, out: str,
                                   out_shape: Tuple[int, ...],
                                   in_shape: Tuple[int, ...]) -> None:
        """rank-3 NCL [N,C,L] InstanceNormalization (1-D, H=1) host lowering.

        The input must be a lifted NCL buffer (ncl1d marker, physical NHWC
        [N,1,L,Cp]): a graph input registered as NCL (InstanceNormalization
        consumer), a Conv1d/Pool1d/BN1d/activation-chain output, or a rank-3
        GAP output [N,C,1].  Reuses xmnpu_ops.instance_norm_f16 with H=1, W=L
        on the lifted buffer: its per-(n,c) f32 mean/var over H*W=L is exactly
        the 1-D reduction over L, and the affine is the same constant f16
        scale/B pass as the rank-4 path.  No new ELF/kernel/plan ABI; the
        rank-4 NCHW behaviour is unchanged.  Output is logically [N,C,L],
        physically NHWC [N,1,L,Cp], registered with the ncl1d marker so
        downstream 1-D ops and boundary IO use the NCL convention.
        rank-2/rank-5, NLC rank-3, dynamic shapes, non-float dtypes, invalid
        scale/B, epsilon<=0/non-finite and oversized tensors fail closed with
        structured codes (E_LOWERING / E_SHAPE_INFER / E_DTYPE / E_ATTR_VALUE).
        """
        label = node.name or out
        if len(out_shape) != 3 or tuple(out_shape) != tuple(in_shape):
            raise _err("E_LOWERING",
                       "InstanceNormalization %r: rank-3 NCL input requires an unchanged "
                       "rank-3 [N,C,L] output shape (got %r -> %r)"
                       % (label, list(in_shape), list(out_shape)),
                       node=label, op=node.op)
        N, C, L = (int(d) for d in in_shape)
        if N < 1 or C < 1 or L < 1:
            raise _err("E_SHAPE_INFER",
                       "InstanceNormalization %r: rank-3 NCL dims must be >= 1 (got %r)"
                       % (label, list(in_shape)), node=label, op=node.op)
        eps = float(node.attrs.get("epsilon", 1e-5))
        if not np.isfinite(eps) or eps <= 0.0:
            raise _err("E_LOWERING",
                       "InstanceNormalization %r: epsilon=%r must be finite and > 0 for xmnpu_ops.instance_norm_f16"
                       % (label, eps), node=label, op=node.op)
        Cp = _align(C)
        # Mirror the xmnpu_ops instance_norm_f16 dense-cvt dispatch limit
        # (expand-time guard: N*H*W*Cp > 512*65535 -> SystemExit) so an
        # oversized tensor fails closed here with a structured E_LOWERING
        # instead of surfacing as an uncaught SystemExit during IR expansion.
        if N * L * Cp > 512 * 65535:
            raise _err("E_LOWERING",
                       "InstanceNormalization %r: tensor size N*L*Cp=%d exceeds the instance_norm "
                       "dense-cvt dispatch limit (512*65535=%d)"
                       % (label, N * L * Cp, 512 * 65535), node=label, op=node.op)
        r = self._ncl_operand_ready_for_in(node, node.inputs[0], N, C, L, Cp)
        scale_buf = self._instance_norm_channel_const(node, out, "scale", 1, C, Cp)
        bias_buf = self._instance_norm_channel_const(node, out, "B", 2, C, Cp)
        xops = self._require_xops(node, "InstanceNormalization")
        out_buf = self._out_buf(out)
        try:
            xops.instance_norm_f16(self, r["buf"], out_buf, N, C, 1, L, epsilon=eps,
                                   scale=scale_buf, bias=bias_buf, cp=Cp, dtype="f16")
        except SystemExit as exc:
            raise _err("E_LOWERING", "InstanceNormalization %r: %s" % (label, exc),
                       node=label, op=node.op)
        self.ready[out] = {"buf": out_buf, "rank": 4, "N": N, "H": 1, "W": L,
                           "C": C, "Cp": Cp, "logical_shape": (N, C, 1, L),
                           "ncl1d": True, "ncl_logical_shape": (N, C, L)}
        self.stats["instance_norm_ops"] = self.stats.get("instance_norm_ops", 0) + 1
        self.notes.append("InstanceNormalization %r xmnpu_ops.instance_norm_f16 N=%d C=%d "
                          "L=%d eps=%g Cp=%d (rank-3 NCL, H=1)" % (out, N, C, L, eps, Cp))

    def _lower_instance_norm(self, idx: int, node: Node) -> None:
        out = node.outputs[0]
        out_shape = self._shape_of(out)
        xin = node.inputs[0]
        in_shape = self._shape_of(xin)
        if len(in_shape) == 3:
            # rank-3 NCL [N,C,L] (1-D): the input must be a lifted NCL buffer;
            # instance_norm_f16 runs with H=1, W=L so its per-(n,c) mean/var
            # over H*W=L is exactly the 1-D reduction over L.  rank-4 NCHW
            # behaviour below is unchanged.
            self._lower_instance_norm_ncl1d(node, out, out_shape, in_shape)
            return
        if len(in_shape) != 4 or len(out_shape) != 4 or tuple(out_shape) != tuple(in_shape):
            raise _err("E_LOWERING",
                       "InstanceNormalization %r: rank-4 NCHW input with unchanged output shape required "
                       "(got %r -> %r)" % (node.name or out, list(in_shape), list(out_shape)),
                       node=node.name or out, op=node.op)
        N, C, H, W = (int(d) for d in in_shape)
        Cp = _align(C)
        r = self._ensure_ready(xin)
        if (r["rank"] != 4 or r.get("nhwc")
                or (r["N"], r["H"], r["W"], r["C"], r["Cp"]) != (N, H, W, C, Cp)):
            raise _err("E_LOWERING", "InstanceNormalization %r: input layout mismatch"
                       % (node.name or out,), node=node.name or out, op=node.op)
        eps = float(node.attrs.get("epsilon", 1e-5))
        if not np.isfinite(eps) or eps <= 0.0:
            raise _err("E_LOWERING",
                       "InstanceNormalization %r: epsilon=%r must be finite and > 0 for xmnpu_ops.instance_norm_f16"
                       % (node.name or out, eps), node=node.name or out, op=node.op)
        scale_buf = self._instance_norm_channel_const(node, out, "scale", 1, C, Cp)
        bias_buf = self._instance_norm_channel_const(node, out, "B", 2, C, Cp)
        xops = self._require_xops(node, "InstanceNormalization")
        out_buf = self._out_buf(out)
        try:
            xops.instance_norm_f16(self, r["buf"], out_buf, N, C, H, W, epsilon=eps,
                                   scale=scale_buf, bias=bias_buf, cp=Cp, dtype="f16")
        except SystemExit as exc:
            raise _err("E_LOWERING", "InstanceNormalization %r: %s" % (node.name or out, exc),
                       node=node.name or out, op=node.op)
        self.ready[out] = {"buf": out_buf, "rank": 4, "N": N, "H": H, "W": W,
                           "C": C, "Cp": Cp, "logical_shape": out_shape}
        self.stats["instance_norm_ops"] = self.stats.get("instance_norm_ops", 0) + 1
        self.notes.append("InstanceNormalization %r xmnpu_ops.instance_norm_f16 N=%d C=%d "
                          "H=%d W=%d eps=%g Cp=%d" % (out, N, C, H, W, eps, Cp))

    def _lower_lrn(self, idx: int, node: Node) -> None:
        out = node.outputs[0]
        out_shape = self._shape_of(out)
        xin = node.inputs[0]
        in_shape = self._shape_of(xin)
        if len(in_shape) != 4 or len(out_shape) != 4 or tuple(out_shape) != tuple(in_shape):
            raise _err("E_LOWERING",
                       "LRN %r: rank-4 NCHW input with unchanged output shape required "
                       "(got %r -> %r)" % (node.name or out, list(in_shape), list(out_shape)),
                       node=node.name or out, op=node.op)
        N, C, H, W = (int(d) for d in in_shape)
        Cp = _align(C)
        r = self._ensure_ready(xin)
        if (r["rank"] != 4 or r.get("nhwc")
                or (r["N"], r["H"], r["W"], r["C"], r["Cp"]) != (N, H, W, C, Cp)):
            raise _err("E_LOWERING", "LRN %r: input layout mismatch" % (node.name or out,),
                       node=node.name or out, op=node.op)
        size = int(node.attrs.get("size", 5))
        alpha = float(node.attrs.get("alpha", 1e-4))
        beta = float(node.attrs.get("beta", 0.75))
        bias = float(node.attrs.get("bias", 1.0))
        if size < 1 or size % 2 == 0:
            raise _err("E_ATTR_VALUE", "LRN %r: size=%d must be a positive odd integer"
                       % (node.name or out, size), node=node.name or out, op=node.op)
        if not np.isfinite(alpha) or alpha < 0.0:
            raise _err("E_ATTR_VALUE", "LRN %r: alpha=%r must be finite and >= 0"
                       % (node.name or out, alpha), node=node.name or out, op=node.op)
        if not np.isfinite(bias) or bias <= 0.0:
            raise _err("E_ATTR_VALUE", "LRN %r: bias=%r must be finite and > 0"
                       % (node.name or out, bias), node=node.name or out, op=node.op)
        if beta not in (0.5, 0.75, 1.0, 1.5, 2.0):
            raise _err("E_LOWERING",
                       "LRN %r: beta=%r unsupported by xmnpu_ops.lrn_f16 "
                       "(supported: 0.5, 0.75, 1.0, 1.5, 2.0)" % (node.name or out, beta),
                       node=node.name or out, op=node.op)
        xops = self._require_xops(node, "LRN")
        out_buf = self._out_buf(out)
        try:
            xops.lrn_f16(self, r["buf"], out_buf, N, C, H, W, size,
                         alpha=alpha, beta=beta, bias=bias, cp=Cp, dtype="f16")
        except SystemExit as exc:
            raise _err("E_LOWERING", "LRN %r: %s" % (node.name or out, exc),
                       node=node.name or out, op=node.op)
        self.ready[out] = {"buf": out_buf, "rank": 4, "N": N, "H": H, "W": W,
                           "C": C, "Cp": Cp, "logical_shape": out_shape}
        self.stats["lrn_ops"] = self.stats.get("lrn_ops", 0) + 1
        self.notes.append("LRN %r xmnpu_ops.lrn_f16 N=%d C=%d H=%d W=%d size=%d alpha=%g beta=%g bias=%g Cp=%d"
                          % (out, N, C, H, W, size, alpha, beta, bias, Cp))

    def _lower_split(self, idx: int, node: Node) -> None:
        outs = [o for o in node.outputs if o]
        if not outs:
            raise _err("E_LOWERING", "Split %r: no outputs" % (node.name,), node=node.name, op=node.op)
        xin = node.inputs[0]
        in_shape = self._shape_of(xin)
        rank = len(in_shape)
        axis = int(node.attrs.get("axis", 0))
        if axis < 0:
            axis += rank
        if axis < 0 or axis >= rank:
            raise _err("E_ATTR_VALUE", "Split %r: axis=%d out of range for rank %d"
                       % (node.name or node.outputs[0], axis, rank),
                       node=node.name or node.outputs[0], op=node.op)
        if any(int(d) <= 0 for d in in_shape):
            raise _err("E_SHAPE_INFER",
                       "Split %r: zero-sized input shape %r unsupported"
                       % (node.name or outs[0], list(in_shape)),
                       node=node.name or outs[0], op=node.op)
        for oname in outs:
            shp = self._shape_of(oname)
            if any(int(d) <= 0 for d in shp):
                raise _err("E_SHAPE_INFER",
                           "Split %r: zero-sized output %r shape %r unsupported"
                           % (node.name or outs[0], oname, list(shp)),
                           node=node.name or outs[0], op=node.op)
        r = self._ensure_ready(xin)
        split = node.attrs.get("split")
        if split is None:
            split = [int(in_shape[axis]) // len(outs)] * len(outs)
        split = [int(s) for s in split]
        if len(split) != len(outs):
            raise _err("E_LOWERING", "Split %r: %d split sizes for %d outputs"
                       % (node.name or outs[0], len(split), len(outs)), node=node.name or outs[0], op=node.op)
        if r.get("ncl1d") and rank == 3:
            self._lower_split_ncl1d(node, outs, in_shape, axis, split, r)
            self.stats["split_ops"] = self.stats.get("split_ops", 0) + 1
            return
        chunks = []  # (out_name, out_buf, out_shape, out_cp)
        if rank == 4 and axis == 1:
            N, C, H, W = in_shape
            if r["rank"] != 4 or r.get("nhwc") or r["Cp"] != _align(C):
                raise _err("E_LOWERING", "Split %r: input layout mismatch" % (node.name or outs[0],),
                           node=node.name or outs[0], op=node.op)
            if sum(split) != C:
                raise _err("E_SHAPE_INFER", "Split %r: split sum %d != C=%d"
                           % (node.name or outs[0], sum(split), C), node=node.name or outs[0], op=node.op)
            rows = N * H * W
            off = 0
            for oname, part in zip(outs, split):
                if part <= 0:
                    raise _err("E_LOWERING", "Split %r: zero-size split parts unsupported"
                               % (node.name or outs[0],), node=node.name or outs[0], op=node.op)
                Cp_o = _align(part)
                ob = self._out_buf(oname)
                self._copy2d(r["buf"], ob, rows=int(rows), copy=int(part),
                             src_row=r["Cp"], dst_row=Cp_o, src_off=off, dst_off=0)
                chunks.append((oname, ob, (N, part, H, W), Cp_o))
                off += part
        elif rank == 3 and axis == 2:
            N, L, C = in_shape
            if r["rank"] != 3 or r.get("nhwc") or r["Cp"] != _align(C):
                raise _err("E_LOWERING", "Split %r: input layout mismatch" % (node.name or outs[0],),
                           node=node.name or outs[0], op=node.op)
            if sum(split) != C:
                raise _err("E_SHAPE_INFER", "Split %r: split sum %d != C=%d"
                           % (node.name or outs[0], sum(split), C), node=node.name or outs[0], op=node.op)
            rows = N * L
            off = 0
            for oname, part in zip(outs, split):
                if part <= 0:
                    raise _err("E_LOWERING", "Split %r: zero-size split parts unsupported"
                               % (node.name or outs[0],), node=node.name or outs[0], op=node.op)
                Cp_o = _align(part)
                ob = self._out_buf(oname)
                self._copy2d(r["buf"], ob, rows=int(rows), copy=int(part),
                             src_row=r["Cp"], dst_row=Cp_o, src_off=off, dst_off=0)
                chunks.append((oname, ob, (N, L, part), Cp_o))
                off += part
        elif rank == 2 and axis == 1:
            N, C = in_shape
            if r["rank"] != 2 or r["Cp"] != _align(C):
                raise _err("E_LOWERING", "Split %r: input layout mismatch" % (node.name or outs[0],),
                           node=node.name or outs[0], op=node.op)
            if sum(split) != C:
                raise _err("E_SHAPE_INFER", "Split %r: split sum %d != C=%d"
                           % (node.name or outs[0], sum(split), C), node=node.name or outs[0], op=node.op)
            off = 0
            for oname, part in zip(outs, split):
                if part <= 0:
                    raise _err("E_LOWERING", "Split %r: zero-size split parts unsupported"
                               % (node.name or outs[0],), node=node.name or outs[0], op=node.op)
                Cp_o = _align(part)
                ob = self._out_buf(oname)
                self._copy2d(r["buf"], ob, rows=int(N), copy=int(part),
                             src_row=r["Cp"], dst_row=Cp_o, src_off=off, dst_off=0)
                chunks.append((oname, ob, (N, part), Cp_o))
                off += part
        elif rank == 4 and axis in (0, 2, 3):
            N, C, H, W = in_shape
            if r["rank"] != 4 or r.get("nhwc") or r["Cp"] != _align(C):
                raise _err("E_LOWERING", "Split %r: input layout mismatch" % (node.name or outs[0],),
                           node=node.name or outs[0], op=node.op)
            dim = {0: int(N), 2: int(H), 3: int(W)}[axis]
            if sum(split) != dim:
                raise _err("E_SHAPE_INFER", "Split %r: split sum %d != axis %d dim=%d"
                           % (node.name or outs[0], sum(split), axis, dim),
                           node=node.name or outs[0], op=node.op)
            cp = int(r["Cp"])
            off = 0
            for oname, part in zip(outs, split):
                if part <= 0:
                    raise _err("E_LOWERING", "Split %r: zero-size split parts unsupported"
                               % (node.name or outs[0],), node=node.name or outs[0], op=node.op)
                ob = self._out_buf(oname)
                if axis == 0:
                    self._copy2d(r["buf"], ob, rows=part * H * W, copy=cp,
                                 src_row=cp, dst_row=cp,
                                 src_off=off * H * W * cp, dst_off=0)
                    chunks.append((oname, ob, (part, C, H, W), cp))
                elif axis == 2:
                    for n in range(N):
                        self._copy2d(r["buf"], ob, rows=part * W, copy=cp,
                                     src_row=cp, dst_row=cp,
                                     src_off=(n * H + off) * W * cp,
                                     dst_off=n * part * W * cp)
                    chunks.append((oname, ob, (N, C, part, W), cp))
                else:  # axis == 3
                    if part * cp > 65535 or W * cp > 65535:
                        raise _err("E_LOWERING",
                                   "Split %r: W split copy/row stride copy=%d/src_row=%d > 65535"
                                   % (node.name or outs[0], part * cp, W * cp),
                                   node=node.name or outs[0], op=node.op)
                    for n in range(N):
                        self._copy2d(r["buf"], ob, rows=H, copy=part * cp,
                                     src_row=W * cp, dst_row=part * cp,
                                     src_off=(n * H * W + off) * cp,
                                     dst_off=n * H * part * cp)
                    chunks.append((oname, ob, (N, C, H, part), cp))
                off += part
        elif rank == 3 and axis in (0, 1):
            N, L, C = in_shape
            if r["rank"] != 3 or r.get("nhwc") or r["Cp"] != _align(C):
                raise _err("E_LOWERING", "Split %r: input layout mismatch" % (node.name or outs[0],),
                           node=node.name or outs[0], op=node.op)
            dim = int(N) if axis == 0 else int(L)
            if sum(split) != dim:
                raise _err("E_SHAPE_INFER", "Split %r: split sum %d != axis %d dim=%d"
                           % (node.name or outs[0], sum(split), axis, dim),
                           node=node.name or outs[0], op=node.op)
            cp = int(r["Cp"])
            off = 0
            for oname, part in zip(outs, split):
                if part <= 0:
                    raise _err("E_LOWERING", "Split %r: zero-size split parts unsupported"
                               % (node.name or outs[0],), node=node.name or outs[0], op=node.op)
                ob = self._out_buf(oname)
                if axis == 0:
                    self._copy2d(r["buf"], ob, rows=part * L, copy=cp,
                                 src_row=cp, dst_row=cp,
                                 src_off=off * L * cp, dst_off=0)
                    chunks.append((oname, ob, (part, L, C), cp))
                else:
                    for n in range(N):
                        self._copy2d(r["buf"], ob, rows=part, copy=cp,
                                     src_row=cp, dst_row=cp,
                                     src_off=(n * L + off) * cp,
                                     dst_off=n * part * cp)
                    chunks.append((oname, ob, (N, part, C), cp))
                off += part
        elif rank == 2 and axis == 0:
            N, C = in_shape
            if r["rank"] != 2 or r["Cp"] != _align(C):
                raise _err("E_LOWERING", "Split %r: input layout mismatch" % (node.name or outs[0],),
                           node=node.name or outs[0], op=node.op)
            if sum(split) != int(N):
                raise _err("E_SHAPE_INFER", "Split %r: split sum %d != N=%d"
                           % (node.name or outs[0], sum(split), N),
                           node=node.name or outs[0], op=node.op)
            cp = int(r["Cp"])
            off = 0
            for oname, part in zip(outs, split):
                if part <= 0:
                    raise _err("E_LOWERING", "Split %r: zero-size split parts unsupported"
                               % (node.name or outs[0],), node=node.name or outs[0], op=node.op)
                ob = self._out_buf(oname)
                self._copy2d(r["buf"], ob, rows=part, copy=cp, src_row=cp, dst_row=cp,
                             src_off=off * cp, dst_off=0)
                chunks.append((oname, ob, (part, C), cp))
                off += part
        else:
            raise _err("E_LOWERING",
                       "Split %r: rank=%d axis=%d unsupported (rank-4 axes 0..3 / rank-3 axes 0..2 / rank-2 axes 0/1)"
                       % (node.name or outs[0], rank, axis), node=node.name or outs[0], op=node.op)
        for oname, ob, oshp, Cp_o in chunks:
            if len(oshp) == 4:
                N, C_o, H, W = oshp
                self.ready[oname] = {"buf": ob, "rank": 4, "N": N, "H": H, "W": W,
                                     "C": C_o, "Cp": Cp_o, "logical_shape": tuple(oshp)}
            elif len(oshp) == 3:
                N, L_o, C_o = oshp
                self.ready[oname] = {"buf": ob, "rank": 3, "N": N, "L": L_o, "H": 1, "W": 1,
                                     "C": C_o, "Cp": Cp_o, "logical_shape": tuple(oshp)}
            else:
                N, C_o = oshp
                self.ready[oname] = {"buf": ob, "rank": 2, "N": N, "H": 1, "W": 1,
                                     "C": C_o, "Cp": Cp_o, "logical_shape": tuple(oshp)}
        self.stats["split_ops"] = self.stats.get("split_ops", 0) + 1

    def _lower_slice(self, idx: int, node: Node) -> None:
        out = node.outputs[0]
        out_shape = self._shape_of(out)
        xin = node.inputs[0]
        in_shape = self._shape_of(xin)
        rank = len(in_shape)
        axes = node.attrs.get("axes")
        starts = node.attrs.get("starts")
        ends = node.attrs.get("ends")
        steps = node.attrs.get("steps")
        if axes is None or starts is None or ends is None:
            raise _err("E_LOWERING", "Slice %r: missing folded axes/starts/ends attributes"
                       % (node.name or out,), node=node.name or out, op=node.op)
        axes = [int(a) for a in axes]
        starts = [int(s) for s in starts]
        ends = [int(e) for e in ends]
        steps = [int(s) for s in steps] if steps is not None else [1] * len(axes)
        if len(axes) != 1 or len(starts) != 1 or len(ends) != 1 or len(steps) != 1:
            raise _err("E_LOWERING", "Slice %r: multi-axis slice unsupported (axes=%r)"
                       % (node.name or out, axes), node=node.name or out, op=node.op)
        step = steps[0]
        if step < 1:
            raise _err("E_LOWERING",
                       "Slice %r: steps=%r unsupported (only positive steps are supported; negative steps are not implemented)"
                       % (node.name or out, steps), node=node.name or out, op=node.op)
        axis = axes[0] + rank if axes[0] < 0 else axes[0]
        if axis < 0 or axis >= rank:
            raise _err("E_ATTR_VALUE",
                       "Slice %r: axis=%d out of range for rank %d"
                       % (node.name or out, axes[0], rank),
                       node=node.name or out, op=node.op)
        r = self._ensure_ready(xin)
        if step > 1 and ((rank == 4 and axis == 1)
                         or (rank == 3 and axis == 2 and not r.get("ncl1d"))
                         or (rank == 2 and axis == 1)):
            raise _err("E_LOWERING",
                       "Slice %r: step=%d on channel axis is unsupported (only positive steps on batch/spatial/L axes)"
                       % (node.name or out, step), node=node.name or out, op=node.op)
        for role, shp in (("input", in_shape), ("output", out_shape)):
            if any(int(d) <= 0 for d in shp):
                raise _err("E_SHAPE_INFER",
                           "Slice %r: zero-sized %s shape %r unsupported"
                           % (node.name or out, role, list(shp)),
                           node=node.name or out, op=node.op)
        dim = int(in_shape[axis])
        st, en = starts[0], ends[0]
        if st < 0:
            st += dim
        if en < 0:
            en += dim
        st = max(0, min(dim, st))
        en = max(0, min(dim, en))
        length = (en - st + step - 1) // step if en > st else 0
        if length <= 0:
            raise _err("E_LOWERING", "Slice %r: empty slice (start=%d end=%d dim=%d) unsupported"
                       % (node.name or out, st, en, dim), node=node.name or out, op=node.op)
        if int(out_shape[axis]) != length:
            raise _err("E_SHAPE_INFER",
                       "Slice %r: output axis %d length %d != expected %d"
                       % (node.name or out, axis, int(out_shape[axis]), length),
                       node=node.name or out, op=node.op)
        if r.get("ncl1d") and rank == 3:
            self._lower_slice_ncl1d(node, out, out_shape, in_shape, axis, st, en, step, length, r)
            self.stats["slice_ops"] = self.stats.get("slice_ops", 0) + 1
            return
        if r.get("nhwc") or r["rank"] != rank:
            raise _err("E_LOWERING", "Slice %r: NHWC view or rank mismatch unsupported" % (node.name or out,),
                       node=node.name or out, op=node.op)
        out_buf = self._out_buf(out)
        if rank == 4:
            N, C, H, W = in_shape
            Cp = r["Cp"]
            if axis == 1:
                if Cp != _align(C):
                    raise _err("E_LOWERING", "Slice %r: input channel layout mismatch" % (node.name or out,))
                Cpl = _align(length)
                self._copy2d(r["buf"], out_buf, rows=N * H * W, copy=length,
                             src_row=Cp, dst_row=Cpl, src_off=st, dst_off=0)
            elif axis == 0:
                if step == 1:
                    rows = length * H * W
                    if rows > 65535:
                        raise _err("E_LOWERING", "Slice %r: batch slice rows=%d > 65535"
                                   % (node.name or out, rows), node=node.name or out, op=node.op)
                    self._copy2d(r["buf"], out_buf, rows=rows, copy=Cp, src_row=Cp, dst_row=Cp,
                                 src_off=st * H * W * Cp, dst_off=0)
                else:
                    if H * W > 65535:
                        raise _err("E_LOWERING", "Slice %r: batch step slice rows=%d > 65535"
                                   % (node.name or out, H * W), node=node.name or out, op=node.op)
                    if length > _MAX_STRIDED_SLICE_COPIES:
                        raise _err("E_LOWERING", "Slice %r: strided N slice needs %d copy2d nodes (> %d cap)"
                                   % (node.name or out, length, _MAX_STRIDED_SLICE_COPIES),
                                   node=node.name or out, op=node.op)
                    for i in range(length):
                        src_n = st + i * step
                        self._copy2d(r["buf"], out_buf, rows=H * W, copy=Cp, src_row=Cp, dst_row=Cp,
                                     src_off=src_n * H * W * Cp, dst_off=i * H * W * Cp)
            elif axis == 2:
                if step == 1:
                    rows = length * W
                    if rows > 65535:
                        raise _err("E_LOWERING", "Slice %r: H slice rows=%d > 65535"
                                   % (node.name or out, rows), node=node.name or out, op=node.op)
                    for n in range(N):
                        self._copy2d(r["buf"], out_buf, rows=rows, copy=Cp, src_row=Cp, dst_row=Cp,
                                     src_off=((n * H) + st) * W * Cp, dst_off=n * length * W * Cp)
                else:
                    if W > 65535:
                        raise _err("E_LOWERING", "Slice %r: H step slice rows=%d > 65535"
                                   % (node.name or out, W), node=node.name or out, op=node.op)
                    if N * length > _MAX_STRIDED_SLICE_COPIES:
                        raise _err("E_LOWERING", "Slice %r: strided H slice needs %d copy2d nodes (> %d cap)"
                                   % (node.name or out, N * length, _MAX_STRIDED_SLICE_COPIES),
                                   node=node.name or out, op=node.op)
                    for n in range(N):
                        for i in range(length):
                            src_h = st + i * step
                            self._copy2d(r["buf"], out_buf, rows=W, copy=Cp, src_row=Cp, dst_row=Cp,
                                         src_off=((n * H + src_h) * W) * Cp,
                                         dst_off=((n * length + i) * W) * Cp)
            elif axis == 3:
                if W * Cp > 65535 or length * Cp > 65535:
                    raise _err("E_LOWERING",
                               "Slice %r: W slice row stride src_row=%d/dst_row=%d > 65535"
                               % (node.name or out, W * Cp, length * Cp),
                               node=node.name or out, op=node.op)
                if step == 1:
                    for n in range(N):
                        self._copy2d(r["buf"], out_buf, rows=H, copy=length * Cp,
                                     src_row=W * Cp, dst_row=length * Cp,
                                     src_off=(n * H * W + st) * Cp, dst_off=n * H * length * Cp)
                else:
                    if N * length > _MAX_STRIDED_SLICE_COPIES:
                        raise _err("E_LOWERING", "Slice %r: strided W slice needs %d copy2d nodes (> %d cap)"
                                   % (node.name or out, N * length, _MAX_STRIDED_SLICE_COPIES),
                                   node=node.name or out, op=node.op)
                    for n in range(N):
                        for i in range(length):
                            src_w = st + i * step
                            self._copy2d(r["buf"], out_buf, rows=H, copy=Cp,
                                         src_row=W * Cp, dst_row=length * Cp,
                                         src_off=(n * H * W + src_w) * Cp,
                                         dst_off=(n * H * length + i) * Cp)
            else:
                raise _err("E_LOWERING", "Slice %r: rank-4 axis=%d unsupported"
                           % (node.name or out, axis), node=node.name or out, op=node.op)
            Cpl = _align(out_shape[1])
            self.ready[out] = {"buf": out_buf, "rank": 4, "N": int(out_shape[0]),
                               "H": int(out_shape[2]), "W": int(out_shape[3]),
                               "C": int(out_shape[1]), "Cp": Cpl, "logical_shape": tuple(out_shape)}
        elif rank == 3:
            N, L, C = in_shape
            Cp = r["Cp"]
            if axis == 2:
                if Cp != _align(C):
                    raise _err("E_LOWERING", "Slice %r: input channel layout mismatch" % (node.name or out,))
                Cpl = _align(length)
                self._copy2d(r["buf"], out_buf, rows=N * L, copy=length,
                             src_row=Cp, dst_row=Cpl, src_off=st, dst_off=0)
            elif axis == 1:
                if step == 1:
                    for n in range(N):
                        self._copy2d(r["buf"], out_buf, rows=length, copy=Cp, src_row=Cp, dst_row=Cp,
                                     src_off=(n * L + st) * Cp, dst_off=n * length * Cp)
                else:
                    if N * length > _MAX_STRIDED_SLICE_COPIES:
                        raise _err("E_LOWERING", "Slice %r: strided L slice needs %d copy2d nodes (> %d cap)"
                                   % (node.name or out, N * length, _MAX_STRIDED_SLICE_COPIES),
                                   node=node.name or out, op=node.op)
                    for n in range(N):
                        for i in range(length):
                            src_l = st + i * step
                            self._copy2d(r["buf"], out_buf, rows=1, copy=Cp, src_row=Cp, dst_row=Cp,
                                         src_off=(n * L + src_l) * Cp,
                                         dst_off=(n * length + i) * Cp)
                Cpl = Cp
            elif axis == 0:
                if step == 1:
                    rows = length * L
                    if rows > 65535:
                        raise _err("E_LOWERING", "Slice %r: batch slice rows=%d > 65535"
                                   % (node.name or out, rows), node=node.name or out, op=node.op)
                    self._copy2d(r["buf"], out_buf, rows=rows, copy=Cp, src_row=Cp, dst_row=Cp,
                                 src_off=st * L * Cp, dst_off=0)
                else:
                    if L > 65535:
                        raise _err("E_LOWERING", "Slice %r: batch step slice rows=%d > 65535"
                                   % (node.name or out, L), node=node.name or out, op=node.op)
                    if length > _MAX_STRIDED_SLICE_COPIES:
                        raise _err("E_LOWERING", "Slice %r: strided rank-3 N slice needs %d copy2d nodes (> %d cap)"
                                   % (node.name or out, length, _MAX_STRIDED_SLICE_COPIES),
                                   node=node.name or out, op=node.op)
                    for i in range(length):
                        src_n = st + i * step
                        self._copy2d(r["buf"], out_buf, rows=L, copy=Cp, src_row=Cp, dst_row=Cp,
                                     src_off=src_n * L * Cp, dst_off=i * L * Cp)
                Cpl = Cp
            else:
                raise _err("E_LOWERING", "Slice %r: rank-3 axis=%d unsupported"
                           % (node.name or out, axis), node=node.name or out, op=node.op)
            self.ready[out] = {"buf": out_buf, "rank": 3, "N": int(out_shape[0]),
                               "L": int(out_shape[1]), "H": 1, "W": 1,
                               "C": int(out_shape[2]), "Cp": Cpl, "logical_shape": tuple(out_shape)}
        elif rank == 2:
            N, C = in_shape
            Cp = r["Cp"]
            if axis == 1:
                if Cp != _align(C):
                    raise _err("E_LOWERING", "Slice %r: input channel layout mismatch" % (node.name or out,))
                Cpl = _align(length)
                self._copy2d(r["buf"], out_buf, rows=N, copy=length, src_row=Cp,
                             dst_row=Cpl, src_off=st, dst_off=0)
            elif axis == 0:
                if step == 1:
                    self._copy2d(r["buf"], out_buf, rows=length, copy=Cp, src_row=Cp, dst_row=Cp,
                                 src_off=st * Cp, dst_off=0)
                else:
                    if length > _MAX_STRIDED_SLICE_COPIES:
                        raise _err("E_LOWERING", "Slice %r: strided rank-2 N slice needs %d copy2d nodes (> %d cap)"
                                   % (node.name or out, length, _MAX_STRIDED_SLICE_COPIES),
                                   node=node.name or out, op=node.op)
                    for i in range(length):
                        src_n = st + i * step
                        self._copy2d(r["buf"], out_buf, rows=1, copy=Cp, src_row=Cp, dst_row=Cp,
                                     src_off=src_n * Cp, dst_off=i * Cp)
                Cpl = Cp
            else:
                raise _err("E_LOWERING", "Slice %r: rank-2 axis=%d unsupported"
                           % (node.name or out, axis), node=node.name or out, op=node.op)
            self.ready[out] = {"buf": out_buf, "rank": 2, "N": int(out_shape[0]),
                               "H": 1, "W": 1, "C": int(out_shape[1]), "Cp": Cpl,
                               "logical_shape": tuple(out_shape)}
        else:
            raise _err("E_LOWERING", "Slice %r: rank-%d unsupported" % (node.name or out, rank),
                       node=node.name or out, op=node.op)
        self.stats["slice_ops"] = self.stats.get("slice_ops", 0) + 1

    # ------------------------------------------------- rank-3 NCL Slice/Split
    def _ncl1d_geom(self, r: Dict[str, Any], in_shape: Tuple[int, ...],
                    label: str, op: str) -> Tuple[int, int, int, int, int]:
        """Validate an ncl1d ready against the graph logical NCL shape.

        Returns (N, C, L, Cp, L_phys):
        - rank-4 lifted [N,C,1,L] physical NHWC [N,1,L,Cp]: L_phys = L;
        - rank-3 GAP [N,C,1] physical [N,1,1,Cp]: L_phys = 1.
        Raises E_LOWERING on any geometry mismatch (never silently mis-copies).
        """
        N, C, L = (int(d) for d in in_shape)
        ncl_logical = tuple(int(d) for d in r.get("ncl_logical_shape", ()))
        if ncl_logical != (N, C, L):
            raise _err("E_LOWERING",
                       "%s: ncl1d operand logical NCL %r does not match graph shape %r"
                       % (label, list(ncl_logical), list(in_shape)), node=label, op=op)
        rk = int(r["rank"])
        if rk == 4:
            if int(r["H"]) != 1 or int(r["N"]) != N or int(r["C"]) != C or int(r["W"]) != L:
                raise _err("E_LOWERING",
                           "%s: ncl1d operand is not a lifted NCL buffer (expect rank-4 "
                           "[N,C,1,L] physical [N,1,L,Cp]); got N=%d H=%d W=%d C=%d"
                           % (label, int(r["N"]), int(r["H"]), int(r["W"]), int(r["C"])),
                           node=label, op=op)
        elif rk == 3:
            if int(r["H"]) != 1 or int(r["W"]) != 1 or int(r.get("L", 1)) != 1 \
                    or int(r["N"]) != N or int(r["C"]) != C:
                raise _err("E_LOWERING",
                           "%s: rank-3 ncl1d operand must be GAP [N,C,1] (physical [N,1,1,Cp])"
                           % (label,), node=label, op=op)
        else:
            raise _err("E_LOWERING",
                       "%s: ncl1d operand ready rank %d unsupported (expect rank-4 lifted "
                       "[N,C,1,L] or rank-3 GAP [N,C,1])" % (label, rk), node=label, op=op)
        Cp = int(r["Cp"])
        if Cp != _align(C):
            raise _err("E_LOWERING",
                       "%s: ncl1d operand channel layout mismatch (Cp=%d != align(%d))"
                       % (label, Cp, C), node=label, op=op)
        L_phys = int(r["W"])
        return N, C, L, Cp, L_phys

    def _lower_slice_ncl1d(self, node: Node, out: str, out_shape: Tuple[int, ...],
                           in_shape: Tuple[int, ...], axis: int, st: int, en: int,
                           step: int, length: int, r: Dict[str, Any]) -> None:
        """Lower a rank-3 NCL [N,C,L] Slice on an ncl1d operand.

        Axes are NCL (0=N, 1=C, 2=L).  Positive steps on N/L; C step>1 fails
        closed (no channel-step copy2d expansion in the current architecture).
        Output keeps the ncl1d lifted-ready contract (rank-4 logical [N',C',1,L'],
        physical NHWC [N',1,L',Cp']) so downstream 1-D ops and boundary IO see
        logical NCL.  Pure copy2d — no new ELF/kernel/runtime/plan ABI.
        """
        label = node.name or out
        N, C, L, Cp, L_phys = self._ncl1d_geom(r, in_shape, label, node.op)
        batch_stride = L_phys * Cp
        out_buf = self._out_buf(out)
        N_o, C_o, L_o = (int(d) for d in out_shape)
        Cp_o = _align(C_o)
        if axis == 0:
            if step == 1:
                rows = length * L_phys
                if rows > 65535:
                    raise _err("E_LOWERING", "Slice %r: NCL batch slice rows=%d > 65535"
                               % (label, rows), node=label, op=node.op)
                self._copy2d(r["buf"], out_buf, rows=rows, copy=Cp, src_row=Cp, dst_row=Cp,
                             src_off=st * batch_stride, dst_off=0)
            else:
                if length > _MAX_STRIDED_SLICE_COPIES:
                    raise _err("E_LOWERING",
                               "Slice %r: strided NCL N slice needs %d copy2d nodes (> %d cap)"
                               % (label, length, _MAX_STRIDED_SLICE_COPIES),
                               node=label, op=node.op)
                for i in range(length):
                    src_n = st + i * step
                    self._copy2d(r["buf"], out_buf, rows=L_phys, copy=Cp, src_row=Cp, dst_row=Cp,
                                 src_off=src_n * batch_stride, dst_off=i * batch_stride)
        elif axis == 1:
            if step > 1:
                raise _err("E_LOWERING",
                           "Slice %r: step=%d on NCL channel axis (C) is unsupported "
                           "(only positive steps on N/L axes; channel step has no copy2d "
                           "expansion in the current architecture)"
                           % (label, step), node=label, op=node.op,
                           hint="rewrite as Gather over the channel axis or a per-channel slice chain")
            self._copy2d(r["buf"], out_buf, rows=N * L_phys, copy=length, src_row=Cp,
                         dst_row=Cp_o, src_off=st, dst_off=0)
        else:
            if step == 1:
                for n in range(N):
                    self._copy2d(r["buf"], out_buf, rows=length, copy=Cp, src_row=Cp, dst_row=Cp,
                                 src_off=(n * L_phys + st) * Cp, dst_off=n * length * Cp)
            else:
                if N * length > _MAX_STRIDED_SLICE_COPIES:
                    raise _err("E_LOWERING",
                               "Slice %r: strided NCL L slice needs %d copy2d nodes (> %d cap)"
                               % (label, N * length, _MAX_STRIDED_SLICE_COPIES),
                               node=label, op=node.op)
                for n in range(N):
                    for i in range(length):
                        src_l = st + i * step
                        self._copy2d(r["buf"], out_buf, rows=1, copy=Cp, src_row=Cp, dst_row=Cp,
                                     src_off=(n * L_phys + src_l) * Cp,
                                     dst_off=(n * length + i) * Cp)
        self.ready[out] = {"buf": out_buf, "rank": 4, "N": N_o, "H": 1, "W": L_o,
                           "C": C_o, "Cp": Cp_o, "logical_shape": (N_o, C_o, 1, L_o),
                           "ncl1d": True, "ncl_logical_shape": (N_o, C_o, L_o)}

    def _lower_split_ncl1d(self, node: Node, outs: List[str], in_shape: Tuple[int, ...],
                           axis: int, split: List[int], r: Dict[str, Any]) -> None:
        """Lower a rank-3 NCL [N,C,L] Split on an ncl1d operand.

        Axes are NCL (0=N, 1=C, 2=L); each output keeps the ncl1d lifted-ready
        contract (rank-4 logical [N',C',1,L'], physical NHWC [N',1,L',Cp']).
        Channel splits copy only the logical channel segment per part (Cp_out
        aligned row stride), so pad regions never overwrite neighbours.  Pure
        copy2d — no new ELF/kernel/runtime/plan ABI.
        """
        label = node.name or outs[0]
        N, C, L, Cp, L_phys = self._ncl1d_geom(r, in_shape, label, node.op)
        batch_stride = L_phys * Cp
        dim = (N, C, L)[axis]
        if sum(split) != dim:
            raise _err("E_SHAPE_INFER",
                       "Split %r: split sum %d != axis %d dim=%d"
                       % (label, sum(split), axis, dim), node=label, op=node.op)
        off = 0
        for oname, part in zip(outs, split):
            if part <= 0:
                raise _err("E_LOWERING", "Split %r: zero-size split parts unsupported"
                           % (label,), node=label, op=node.op)
            ob = self._out_buf(oname)
            if axis == 0:
                rows = part * L_phys
                if rows > 65535:
                    raise _err("E_LOWERING", "Split %r: NCL batch split rows=%d > 65535"
                               % (label, rows), node=label, op=node.op)
                self._copy2d(r["buf"], ob, rows=rows, copy=Cp, src_row=Cp, dst_row=Cp,
                             src_off=off * batch_stride, dst_off=0)
                oshp = (part, C, L)
            elif axis == 1:
                Cp_o = _align(part)
                self._copy2d(r["buf"], ob, rows=N * L_phys, copy=part, src_row=Cp,
                             dst_row=Cp_o, src_off=off, dst_off=0)
                oshp = (N, part, L)
            else:
                for n in range(N):
                    self._copy2d(r["buf"], ob, rows=part, copy=Cp, src_row=Cp, dst_row=Cp,
                                 src_off=(n * L_phys + off) * Cp, dst_off=n * part * Cp)
                oshp = (N, C, part)
            self.ready[oname] = {"buf": ob, "rank": 4, "N": oshp[0], "H": 1, "W": oshp[2],
                                 "C": oshp[1], "Cp": _align(oshp[1]),
                                 "logical_shape": (oshp[0], oshp[1], 1, oshp[2]),
                                 "ncl1d": True, "ncl_logical_shape": oshp}
            off += part

    def _lower_pad(self, idx: int, node: Node) -> None:
        out = node.outputs[0]
        out_shape = self._shape_of(out)
        xin = node.inputs[0]
        in_shape = self._shape_of(xin)
        rank = len(in_shape)
        if rank not in (2, 3, 4) or len(out_shape) != rank:
            raise _err("E_LOWERING", "Pad %r: rank-%d input/output unsupported (P1 Pad handles rank-2 NC, rank-3 NLC, rank-4 NCHW)"
                       % (node.name or out, rank), node=node.name or out, op=node.op)
        mode = str(node.attrs.get("mode", "constant")).lower()
        pads = node.attrs.get("pads")
        if pads is None:
            raise _err("E_LOWERING", "Pad %r: missing pads attribute" % (node.name or out,),
                       node=node.name or out, op=node.op)
        plist = [int(p) for p in pads]

        if rank == 4:
            if len(plist) == 8:
                b, e = plist[:4], plist[4:]
                pn0, pc0, pt, pl = b
                pn1, pc1, pb, pr = e
            elif len(plist) == 4:
                pn0 = pc0 = pn1 = pc1 = 0
                pt, pl, pb, pr = plist
            else:
                raise _err("E_LOWERING", "Pad %r: pads=%r length unsupported"
                           % (node.name or out, plist), node=node.name or out, op=node.op)
            all_pads = [pn0, pc0, pt, pl, pn1, pc1, pb, pr]
            N, C, H, W = in_shape
            ON, OC, OH, OW = out_shape
            exp = (N + pn0 + pn1, C + pc0 + pc1, H + pt + pb, W + pl + pr)
        elif rank == 3:
            if len(plist) != 6:
                raise _err("E_LOWERING", "Pad %r: rank-3 pads=%r length unsupported (expected 6)"
                           % (node.name or out, plist), node=node.name or out, op=node.op)
            # Layout decision: a rank-3 NCL [N,C,L] value whose producer lifted it
            # onto the ncl1d NHWC buffer [N,1,L,Cp] (rank-4 physical, H==1) is
            # padded in NCL order [n0,c0,l0,n1,c1,l1]; otherwise this is the
            # legacy rank-3 NLC [N,L,C] path with NLC order [n0,l0,c0,n1,l1,c1].
            r_peek = self.ready.get(self._resolve(xin))
            ncl1d_in = bool(r_peek is not None and r_peek.get("ncl1d")
                            and r_peek.get("rank") == 4 and r_peek.get("H") == 1)
            if ncl1d_in:
                pn0, pc0, pl0, pn1, pc1, pl1 = plist
                N, C, L = in_shape
                ON, OC, OL = out_shape
                exp = (N + pn0 + pn1, C + pc0 + pc1, L + pl0 + pl1)
            else:
                pn0, pl0, pc0, pn1, pl1, pc1 = plist
                N, L, C = in_shape
                ON, OL, OC = out_shape
                exp = (N + pn0 + pn1, L + pl0 + pl1, C + pc0 + pc1)
            pt = pb = pr = pl = 0
            all_pads = list(plist)
            H = W = OH = OW = 1
        else:
            if len(plist) != 4:
                raise _err("E_LOWERING", "Pad %r: rank-2 pads=%r length unsupported (expected 4)"
                           % (node.name or out, plist), node=node.name or out, op=node.op)
            pn0, pc0, pn1, pc1 = plist
            pl0 = pl1 = 0
            all_pads = list(plist)
            N, C = in_shape
            ON, OC = out_shape
            exp = (N + pn0 + pn1, C + pc0 + pc1)
            L = H = W = OL = OH = OW = 1

        if min(all_pads) < 0:
            raise _err("E_LOWERING", "Pad %r: negative pads %r unsupported"
                       % (node.name or out, all_pads), node=node.name or out, op=node.op)
        if tuple(out_shape) != exp:
            raise _err("E_SHAPE_INFER", "Pad %r: output shape %r != expected %r"
                       % (node.name or out, list(out_shape), list(exp)),
                       node=node.name or out, op=node.op)
        if min(in_shape + out_shape) <= 0:
            raise _err("E_LOWERING", "Pad %r: empty input/output shape %r -> %r unsupported"
                       % (node.name or out, list(in_shape), list(out_shape)),
                       node=node.name or out, op=node.op,
                       hint="zero-sized tensors are not supported by P1 lowering")
        r = self._ensure_ready(xin)

        if rank == 4:
            Cp = int(r["Cp"])
            if r["rank"] != 4 or r.get("nhwc") or r["Cp"] != _align(C) or (r["N"], r["H"], r["W"], r["C"]) != (N, H, W, C):
                raise _err("E_LOWERING", "Pad %r: input layout mismatch" % (node.name or out,),
                           node=node.name or out, op=node.op)
            Cp_out = int(_align(OC))
            out_buf = self._out_buf(out)
            any_pad = any(all_pads)
            if any_pad:
                if mode == "reflect":
                    if pn0 or pc0 or pn1 or pc1:
                        raise _err("E_LOWERING", "Pad %r: reflect mode supports spatial H/W pads only (pads=%r)"
                                   % (node.name or out, all_pads), node=node.name or out, op=node.op)
                    if XOPS is None or not hasattr(XOPS, "pad_reflect"):
                        raise _err("E_LOWERING", "Pad %r: reflect requires xmnpu_ops.pad_reflect (unavailable)"
                                   % (node.name or out,), node=node.name or out, op=node.op)
                    try:
                        XOPS.pad_reflect(self, r["buf"], out_buf, int(N), int(H), int(W), Cp,
                                         pt=pt, pl=pl, pb=pb, pr=pr, dtype="f16")
                    except SystemExit as exc:
                        raise _err("E_LOWERING", "Pad %r: %s" % (node.name or out, exc),
                                   node=node.name or out, op=node.op)
                elif mode == "edge":
                    if pn0 or pc0 or pn1 or pc1:
                        raise _err("E_LOWERING", "Pad %r: edge mode supports spatial H/W pads only (N/C pads must be 0, pads=%r)"
                                   % (node.name or out, all_pads), node=node.name or out, op=node.op,
                                   hint="edge pad replicates the spatial border; pad N/C to 0")
                    if XOPS is None or not hasattr(XOPS, "pad_edge"):
                        raise _err("E_LOWERING", "Pad %r: edge requires xmnpu_ops.pad_edge (unavailable)"
                                   % (node.name or out,), node=node.name or out, op=node.op)
                    try:
                        XOPS.pad_edge(self, r["buf"], out_buf, int(N), int(H), int(W), Cp,
                                      pt=pt, pl=pl, pb=pb, pr=pr, dtype="f16")
                    except SystemExit as exc:
                        raise _err("E_LOWERING", "Pad %r: %s" % (node.name or out, exc),
                                   node=node.name or out, op=node.op)
                elif mode == "constant":
                    cv = node.attrs.get("constant_value", 0.0)
                    try:
                        cvf = float(cv)
                    except Exception:
                        raise _err("E_LOWERING", "Pad %r: constant_value %r is not numeric"
                                   % (node.name or out, cv), node=node.name or out, op=node.op)
                    if cvf != 0.0:
                        if pn0 or pc0 or pn1 or pc1:
                            raise _err("E_LOWERING", "Pad %r: constant_value=%r != 0 supports spatial H/W pads only (N/C pads must be 0, pads=%r)"
                                       % (node.name or out, cv, all_pads), node=node.name or out, op=node.op,
                                       hint="nonzero constant pad fills the spatial border only; pad N/C to 0")
                        if not math.isfinite(cvf):
                            raise _err("E_LOWERING", "Pad %r: constant_value=%r must be finite"
                                       % (node.name or out, cv), node=node.name or out, op=node.op)
                        # Fill the four spatial border regions with cv, then the
                        # interior copy below fills the valid region.  The output
                        # buffer is zero-initialized by GC; border+interior cover
                        # the whole output.  N/C pads are 0 here, so pc0/pc1=0 and
                        # the interior copy below runs for this case too.
                        const_buf = self._materialize_scalar(cvf, int(OH) * int(OW) * Cp)
                        ow_cp = int(OW) * Cp
                        for n in range(int(N)):
                            dst_base = n * int(OH) * ow_cp
                            if pt:
                                self._copy2d(const_buf, out_buf, rows=int(pt), copy=ow_cp,
                                             src_row=ow_cp, dst_row=ow_cp,
                                             src_off=0, dst_off=dst_base)
                            if pb:
                                self._copy2d(const_buf, out_buf, rows=int(pb), copy=ow_cp,
                                             src_row=ow_cp, dst_row=ow_cp,
                                             src_off=(int(pt) + int(H)) * ow_cp,
                                             dst_off=dst_base + (int(pt) + int(H)) * ow_cp)
                            if pl:
                                self._copy2d(const_buf, out_buf, rows=int(H), copy=int(pl) * Cp,
                                             src_row=ow_cp, dst_row=ow_cp,
                                             src_off=int(pt) * ow_cp,
                                             dst_off=dst_base + int(pt) * ow_cp)
                            if pr:
                                self._copy2d(const_buf, out_buf, rows=int(H), copy=int(pr) * Cp,
                                             src_row=ow_cp, dst_row=ow_cp,
                                             src_off=int(pt) * ow_cp + (int(pl) + int(W)) * Cp,
                                             dst_off=dst_base + int(pt) * ow_cp + (int(pl) + int(W)) * Cp)
                    # output buffer is zero-initialized by GC; copy the valid region
                    if not (pc0 or pc1):
                        for n in range(int(N)):
                            self._copy2d(r["buf"], out_buf, rows=int(H), copy=int(W) * Cp,
                                         src_row=int(W) * Cp, dst_row=int(OW) * Cp,
                                         src_off=n * H * W * Cp,
                                         dst_off=(((n + pn0) * OH + pt) * OW + pl) * Cp)
                    else:
                        nodes = int(N) * int(H)
                        if nodes > 4096:
                            raise _err("E_LOWERING",
                                       "Pad %r: channel pads need %d copy2d nodes (>4096)"
                                       % (node.name or out, nodes),
                                       node=node.name or out, op=node.op)
                        try:
                            for n in range(int(N)):
                                for h in range(int(H)):
                                    self._copy2d(
                                        r["buf"], out_buf, rows=int(W), copy=int(C),
                                        src_row=Cp, dst_row=Cp_out,
                                        src_off=(n * H + h) * W * Cp,
                                        dst_off=((((n + pn0) * OH + h + pt) * OW + pl) * Cp_out + pc0))
                        except SystemExit as exc:
                            raise _err("E_LOWERING", "Pad %r: %s" % (node.name or out, exc),
                                       node=node.name or out, op=node.op)
                else:
                    raise _err("E_LOWERING", "Pad %r: mode %r unsupported (constant/reflect/edge only)"
                               % (node.name or out, mode), node=node.name or out, op=node.op,
                               hint="rank-4 NCHW Pad lowers constant (incl. nonzero)/reflect/edge")
            else:
                self._copy2d(r["buf"], out_buf, rows=int(N) * int(H), copy=int(W) * Cp,
                             src_row=int(W) * Cp, dst_row=int(W) * Cp)
            self.ready[out] = {"buf": out_buf, "rank": 4, "N": int(ON), "H": int(OH),
                               "W": int(OW), "C": int(OC), "Cp": Cp_out, "logical_shape": out_shape}
            self.stats["pad_ops"] = self.stats.get("pad_ops", 0) + 1
            self.notes.append("Pad %r mode=%s pads=[N%d,C%d,T%d,L%d,N%d,C%d,B%d,R%d] (NHWC phys Cp=%d)"
                              % (out, mode, pn0, pc0, pt, pl, pn1, pc1, pb, pr, Cp_out))

        elif rank == 3 and ncl1d_in:
            # rank-3 NCL [N,C,L] input lifted onto the ncl1d NHWC buffer
            # [N,1,L,Cp] (rank-4 physical, H==1). Output stays NCL: logical
            # [N,C,L'], physical [N,1,L',Cp']; ncl1d lifted-ready metadata is
            # preserved so downstream Conv1d/Pool1d/BN1d/Activation and the
            # Stage C pack/unpack graph-output path keep working.
            Cp = int(r["Cp"])
            # ncl1d physical NHWC [N,1,L,Cp]: r["N"]=batch, r["H"]=1, r["W"]=L,
            # r["C"]=channels. Validate against ONNX logical [N,C,L].
            if (r["rank"] != 4 or not r.get("ncl1d") or r.get("H") != 1
                    or r["Cp"] != _align(C) or (r["N"], r["W"], r["C"]) != (N, L, C)):
                raise _err("E_LOWERING", "Pad %r: input layout mismatch (expected ncl1d NCL [N,C,L])"
                           % (node.name or out,), node=node.name or out, op=node.op)
            Cp_out = int(_align(OC))
            out_buf = self._out_buf(out)
            any_pad = any(all_pads)
            if any_pad:
                if mode == "reflect":
                    # reflect is supported on the L axis only; N/C pads fail closed.
                    if pn0 or pc0 or pn1 or pc1:
                        raise _err("E_LOWERING", "Pad %r: reflect mode supports L-axis pads only for rank-3 NCL (pads=%r)"
                                   % (node.name or out, all_pads), node=node.name or out, op=node.op)
                    if pl0 >= L or pl1 >= L:
                        raise _err("E_LOWERING", "Pad %r: reflect pads must be < L=%d (pads=%r)"
                                   % (node.name or out, int(L), all_pads), node=node.name or out, op=node.op)
                    if XOPS is None or not hasattr(XOPS, "pad_reflect"):
                        raise _err("E_LOWERING", "Pad %r: reflect requires xmnpu_ops.pad_reflect (unavailable)"
                                   % (node.name or out,), node=node.name or out, op=node.op)
                    try:
                        XOPS.pad_reflect(self, r["buf"], out_buf, int(N), 1, int(L), Cp,
                                         pt=0, pl=pl0, pb=0, pr=pl1, dtype="f16")
                    except SystemExit as exc:
                        raise _err("E_LOWERING", "Pad %r: %s" % (node.name or out, exc),
                                   node=node.name or out, op=node.op)
                elif mode == "edge":
                    # edge mode: replicate the first/last valid L row into the
                    # pad regions.  L-axis only for rank-3 NCL (N/C pads fail
                    # closed).  Implemented with the stock gather kernel (no
                    # new kernel/ELF): one gather per <=32-row band over the
                    # output L axis (outer=N, idx map = [0]*pl0 + arange(L) +
                    # [L-1]*pl1, all indices < L), then copy2d each band into
                    # the output row band — same primitive pattern as the
                    # reflect expansion in xmnpu_ops._vertical_copy_chunks.
                    if pn0 or pc0 or pn1 or pc1:
                        raise _err("E_LOWERING", "Pad %r: edge mode supports L-axis pads only for rank-3 NCL (pads=%r)"
                                   % (node.name or out, all_pads), node=node.name or out, op=node.op)
                    _EDGE_K_MAX = 32  # stock gather block-y limit
                    bands = (int(OL) + _EDGE_K_MAX - 1) // _EDGE_K_MAX
                    if int(N) > 60000 or bands * (int(N) + 1) > 4096:
                        raise _err("E_LOWERING",
                                   "Pad %r: edge mode needs %d gather/copy2d nodes (N=%d, OL=%d; limit 4096)"
                                   % (node.name or out, bands * (int(N) + 1), int(N), int(OL)),
                                   node=node.name or out, op=node.op)
                    edge_idx = np.concatenate([
                        np.zeros(int(pl0), dtype="<i4"),
                        np.arange(int(L), dtype="<i4"),
                        np.full(int(pl1), int(L) - 1, dtype="<i4")])
                    for oy0 in range(0, int(OL), _EDGE_K_MAX):
                        cnt = min(_EDGE_K_MAX, int(OL) - oy0)
                        tmp = self._scratch("pad_edge_%s_%d" % (out, oy0))
                        self._emit("gather", [r["buf"]], tmp, dtype="f16",
                                   outer=int(N), D=int(L), inner=Cp, K=cnt,
                                   idx_hex=edge_idx[oy0:oy0 + cnt].tobytes().hex(),
                                   src_off=0, dst_off=0)
                        self.stats["gather_nodes"] += 1
                        for n in range(int(N)):
                            self._copy2d(tmp, out_buf, rows=cnt, copy=int(Cp),
                                         src_row=int(Cp), dst_row=int(Cp_out),
                                         src_off=n * cnt * Cp,
                                         dst_off=(n * int(OL) + oy0) * Cp_out)
                elif mode == "constant":
                    cv = node.attrs.get("constant_value", 0.0)
                    try:
                        cvf = float(cv)
                    except Exception:
                        raise _err("E_LOWERING", "Pad %r: constant_value %r is not numeric"
                                   % (node.name or out, cv), node=node.name or out, op=node.op)
                    if cvf != 0.0:
                        # nonzero constant fill: L-axis only for rank-3 NCL.
                        # The valid region is copied as usual; the pad regions
                        # are filled with cv via copy2d from a full f16 scalar
                        # buffer (_materialize_scalar, cached by value+len; no
                        # new kernel/ELF).  Fill width = C (valid channels) so
                        # the zero channel padding [C, Cp) stays untouched.
                        if pn0 or pc0 or pn1 or pc1:
                            raise _err("E_LOWERING", "Pad %r: constant_value!=0 supports L-axis pads only for rank-3 NCL (pads=%r, cv=%r)"
                                       % (node.name or out, all_pads, cv), node=node.name or out, op=node.op)
                        if int(N) > 4096 or (int(pl0) + int(pl1)) > 65535:
                            raise _err("E_LOWERING",
                                       "Pad %r: constant_value!=0 unsupported geometry (N=%d, total L pad=%d; "
                                       "limits N<=4096 and pl0+pl1<=65535)"
                                       % (node.name or out, int(N), int(pl0) + int(pl1)),
                                       node=node.name or out, op=node.op)
                        for n in range(int(N)):
                            self._copy2d(r["buf"], out_buf, rows=int(L), copy=int(Cp),
                                         src_row=int(Cp), dst_row=int(Cp_out),
                                         src_off=n * int(L) * Cp,
                                         dst_off=(n * int(OL) + int(pl0)) * Cp_out)
                        if pl0 > 0 or pl1 > 0:
                            # Per-batch fill of the pad regions, valid channels
                            # [0,C) only (channel padding [C, Cp) stays zero).
                            # The scalar buffer is all-cv; the front fill reads
                            # pl0*C and the back fill pl1*C elements (src_off=0,
                            # src_row=C), so size it to max(pl0, pl1)*C.
                            scalar = self._materialize_scalar(cvf, max(int(pl0), int(pl1)) * int(C))
                            if pl0 > 0:
                                for n in range(int(N)):
                                    self._copy2d(scalar, out_buf, rows=int(pl0), copy=int(C),
                                                 src_row=int(C), dst_row=int(Cp_out),
                                                 src_off=0, dst_off=(n * int(OL)) * Cp_out)
                            if pl1 > 0:
                                for n in range(int(N)):
                                    self._copy2d(scalar, out_buf, rows=int(pl1), copy=int(C),
                                                 src_row=int(C), dst_row=int(Cp_out),
                                                 src_off=0,
                                                 dst_off=(n * int(OL) + int(OL) - int(pl1)) * Cp_out)
                    else:
                        # output buffer is zero-initialized by GC; copy the valid region
                        if not (pc0 or pc1):
                            for n in range(int(N)):
                                self._copy2d(r["buf"], out_buf, rows=int(L), copy=int(Cp),
                                             src_row=int(Cp), dst_row=int(Cp_out),
                                             src_off=n * L * Cp,
                                             dst_off=((n + pn0) * OL + pl0) * Cp_out)
                        else:
                            if int(N) > 4096:
                                raise _err("E_LOWERING",
                                           "Pad %r: channel pads need %d copy2d nodes (>4096)"
                                           % (node.name or out, int(N)),
                                           node=node.name or out, op=node.op)
                            try:
                                for n in range(int(N)):
                                    self._copy2d(r["buf"], out_buf, rows=int(L), copy=int(C),
                                                 src_row=int(Cp), dst_row=int(Cp_out),
                                                 src_off=n * L * Cp,
                                                 dst_off=((n + pn0) * OL + pl0) * Cp_out + pc0)
                            except SystemExit as exc:
                                raise _err("E_LOWERING", "Pad %r: %s" % (node.name or out, exc),
                                           node=node.name or out, op=node.op)
                else:
                    raise _err("E_LOWERING", "Pad %r: mode %r unsupported (constant 0/reflect only)"
                               % (node.name or out, mode), node=node.name or out, op=node.op,
                               hint="edge pad has no P1 kernel yet")
            else:
                self._copy2d(r["buf"], out_buf, rows=int(N), copy=int(L) * Cp,
                             src_row=int(L) * Cp, dst_row=int(L) * Cp)
            self.ready[out] = {"buf": out_buf, "rank": 4, "N": int(ON), "H": 1,
                               "W": int(OL), "C": int(OC), "Cp": Cp_out,
                               "logical_shape": out_shape, "ncl1d": True,
                               "ncl_logical_shape": (int(ON), int(OC), int(OL))}
            self.stats["pad_ops"] = self.stats.get("pad_ops", 0) + 1
            self.notes.append("Pad %r rank=3 NCL mode=%s pads=[N%d,C%d,L%d,N%d,C%d,L%d] (Cp=%d)"
                              % (out, mode, pn0, pc0, pl0, pn1, pc1, pl1, Cp_out))

        elif rank == 3:
            Cp = int(r["Cp"])
            if r["rank"] != 3 or r.get("nhwc") or r["Cp"] != _align(C) or (r["N"], r.get("L"), r["C"]) != (N, L, C):
                raise _err("E_LOWERING", "Pad %r: input layout mismatch" % (node.name or out,),
                           node=node.name or out, op=node.op)
            Cp_out = int(_align(OC))
            out_buf = self._out_buf(out)
            if mode == "reflect":
                raise _err("E_LOWERING", "Pad %r: reflect mode is unsupported for rank-3 NLC (pads=%r)"
                           % (node.name or out, all_pads), node=node.name or out, op=node.op)
            if mode != "constant":
                raise _err("E_LOWERING", "Pad %r: mode %r unsupported (constant 0 only for rank-3 NLC)"
                           % (node.name or out, mode), node=node.name or out, op=node.op,
                           hint="edge/reflect pad has no P1 kernel for rank-3")
            cv = node.attrs.get("constant_value", 0.0)
            try:
                cvf = float(cv)
            except Exception:
                raise _err("E_LOWERING", "Pad %r: constant_value %r is not numeric"
                           % (node.name or out, cv), node=node.name or out, op=node.op)
            if cvf != 0.0:
                raise _err("E_LOWERING", "Pad %r: constant_value=%r != 0 unsupported"
                           % (node.name or out, cv), node=node.name or out, op=node.op,
                           hint="only zero pad is lowered for rank-3 NLC")
            if not (pc0 or pc1):
                for n in range(int(N)):
                    self._copy2d(r["buf"], out_buf, rows=int(L), copy=int(Cp),
                                 src_row=int(Cp), dst_row=int(Cp),
                                 src_off=n * L * Cp,
                                 dst_off=((n + pn0) * OL + pl0) * Cp)
            else:
                if int(N) > 4096:
                    raise _err("E_LOWERING",
                               "Pad %r: channel pads need %d copy2d nodes (>4096)"
                               % (node.name or out, int(N)),
                               node=node.name or out, op=node.op)
                try:
                    for n in range(int(N)):
                        self._copy2d(r["buf"], out_buf, rows=int(L), copy=int(C),
                                     src_row=int(Cp), dst_row=int(Cp_out),
                                     src_off=n * L * Cp,
                                     dst_off=((n + pn0) * OL + pl0) * Cp_out + pc0)
                except SystemExit as exc:
                    raise _err("E_LOWERING", "Pad %r: %s" % (node.name or out, exc),
                               node=node.name or out, op=node.op)
            self.ready[out] = {"buf": out_buf, "rank": 3, "N": int(ON), "L": int(OL),
                               "H": 1, "W": 1, "C": int(OC), "Cp": Cp_out,
                               "logical_shape": out_shape}
            self.stats["pad_ops"] = self.stats.get("pad_ops", 0) + 1
            self.notes.append("Pad %r rank=3 NLC mode=%s pads=[N%d,L%d,C%d,N%d,L%d,C%d] (Cp=%d)"
                              % (out, mode, pn0, pl0, pc0, pn1, pl1, pc1, Cp_out))

        else:
            Cp = int(r["Cp"])
            if r["rank"] != 2 or r.get("nhwc") or r["Cp"] != _align(C) or (r["N"], r["C"]) != (N, C):
                raise _err("E_LOWERING", "Pad %r: input layout mismatch" % (node.name or out,),
                           node=node.name or out, op=node.op)
            Cp_out = int(_align(OC))
            out_buf = self._out_buf(out)
            if mode == "reflect":
                raise _err("E_LOWERING", "Pad %r: reflect mode is unsupported for rank-2 NC (pads=%r)"
                           % (node.name or out, all_pads), node=node.name or out, op=node.op)
            if mode != "constant":
                raise _err("E_LOWERING", "Pad %r: mode %r unsupported (constant 0 only for rank-2 NC)"
                           % (node.name or out, mode), node=node.name or out, op=node.op,
                           hint="edge/reflect pad has no P1 kernel for rank-2")
            cv = node.attrs.get("constant_value", 0.0)
            try:
                cvf = float(cv)
            except Exception:
                raise _err("E_LOWERING", "Pad %r: constant_value %r is not numeric"
                           % (node.name or out, cv), node=node.name or out, op=node.op)
            if cvf != 0.0:
                raise _err("E_LOWERING", "Pad %r: constant_value=%r != 0 unsupported"
                           % (node.name or out, cv), node=node.name or out, op=node.op,
                           hint="only zero pad is lowered for rank-2 NC")
            if not (pc0 or pc1):
                self._copy2d(r["buf"], out_buf, rows=int(N), copy=int(Cp),
                             src_row=int(Cp), dst_row=int(Cp),
                             src_off=0, dst_off=int(pn0) * int(Cp))
            else:
                self._copy2d(r["buf"], out_buf, rows=int(N), copy=int(C),
                             src_row=int(Cp), dst_row=int(Cp_out),
                             src_off=0, dst_off=int(pn0) * int(Cp_out) + int(pc0))
            self.ready[out] = {"buf": out_buf, "rank": 2, "N": int(ON), "H": 1,
                               "W": 1, "C": int(OC), "Cp": Cp_out, "logical_shape": out_shape}
            self.stats["pad_ops"] = self.stats.get("pad_ops", 0) + 1
            self.notes.append("Pad %r rank=2 NC mode=%s pads=[N%d,C%d,N%d,C%d] (Cp=%d)"
                              % (out, mode, pn0, pc0, pn1, pc1, Cp_out))

    def _lower_resize(self, idx: int, node: Node) -> None:
        out = node.outputs[0]
        out_shape = self._shape_of(out)
        xin = node.inputs[0]
        in_shape = self._shape_of(xin)
        if len(in_shape) == 3 and len(out_shape) == 3:
            # rank-3 NCL [N,C,L] -> [N,C,OL]: Stage A NCL1d contract, handled
            # by the dedicated NCL path below (physical NHWC [N,1,L,Cp]).
            self._lower_resize_ncl1d(node, in_shape, out_shape)
            return
        if len(in_shape) != 4 or len(out_shape) != 4:
            raise _err("E_LOWERING", "Resize %r: rank-%d->%d unsupported (rank-4 NCHW / rank-3 NCL only)"
                       % (node.name or out, len(in_shape), len(out_shape)),
                       node=node.name or out, op=node.op)
        mode = str(node.attrs.get("mode", "nearest")).lower()
        ctm = str(node.attrs.get("coordinate_transformation_mode", "half_pixel")).lower()
        nm = str(node.attrs.get("nearest_mode", "round_prefer_floor")).lower()
        if mode != "nearest" or ctm != "asymmetric" or nm not in ("floor", "nearest"):
            raise _err("E_LOWERING",
                       "Resize %r: only mode=nearest, coordinate_transformation_mode=asymmetric, "
                       "nearest_mode=floor are supported (got mode=%s ctm=%s nearest_mode=%s)"
                       % (node.name or out, mode, ctm, nm), node=node.name or out, op=node.op,
                       hint="half_pixel/linear/cubic resize needs a dedicated kernel")
        N, C, H, W = in_shape
        ON, OC, OH, OW = out_shape
        if (ON, OC) != (N, C):
            raise _err("E_SHAPE_INFER", "Resize %r: N/C changed (%r -> %r)"
                       % (node.name or out, list(in_shape), list(out_shape)),
                       node=node.name or out, op=node.op)
        r = self._ensure_ready(xin)
        Cp = int(r["Cp"])
        if r["rank"] != 4 or r.get("nhwc") or r["Cp"] != _align(C) or (r["N"], r["H"], r["W"], r["C"]) != (N, H, W, C):
            raise _err("E_LOWERING", "Resize %r: input layout mismatch" % (node.name or out,),
                       node=node.name or out, op=node.op)
        if XOPS is None or not hasattr(XOPS, "resize_nearest"):
            raise _err("E_LOWERING", "Resize %r: requires xmnpu_ops.resize_nearest (unavailable)"
                       % (node.name or out,), node=node.name or out, op=node.op)
        scales = node.attrs.get("scales")
        if scales is not None and len(scales) == 4:
            sh, sw = float(scales[2]), float(scales[3])
        else:
            sh, sw = float(OH) / float(H), float(OW) / float(W)
        out_buf = self._out_buf(out)
        try:
            XOPS.resize_nearest(self, r["buf"], out_buf, int(N), int(H), int(W), Cp,
                                int(OH), int(OW), scale_h=sh, scale_w=sw, dtype="f16")
        except SystemExit as exc:
            raise _err("E_LOWERING", "Resize %r: %s" % (node.name or out, exc),
                       node=node.name or out, op=node.op)
        self.ready[out] = {"buf": out_buf, "rank": 4, "N": int(N), "H": int(OH),
                           "W": int(OW), "C": int(C), "Cp": Cp, "logical_shape": out_shape}
        self.stats["resize_ops"] = self.stats.get("resize_ops", 0) + 1
        self.notes.append("Resize %r nearest asymmetric/floor %dx%d->%dx%d (scale %.3f,%.3f)"
                          % (out, W, H, OW, OH, sw, sh))

    def _lower_resize_ncl1d(self, node: Node, in_shape, out_shape) -> None:
        """Resize on rank-3 NCL [N,C,L] (Stage A NCL1d contract).

        The operand must already be a lifted NCL buffer (Conv1d/Pool1d/BN1d/
        GlobalAveragePool Stage A): physical NHWC [N,1,L,Cp] (or GAP
        [N,1,1,Cp]).  Only mode=nearest + coordinate_transformation_mode=
        asymmetric + nearest_mode=floor/nearest are supported (same subset as
        the rank-4 path); N and C must be unchanged, and the L axis is
        resized via the existing resize_nearest expansion with H=1, OH=1.
        scales input (if present) must be [1,1,sl] with sl finite > 0 and is
        used as the declared coordinate scale (matches ONNX ReferenceEvaluator
        for the scales input); sizes input derives scale = OL/L (matches the
        reference for the sizes input).  linear/cubic/half_pixel/align_corners
        fail closed -- no dedicated kernel exists.
        """
        out = node.outputs[0]
        mode = str(node.attrs.get("mode", "nearest")).lower()
        ctm = str(node.attrs.get("coordinate_transformation_mode", "half_pixel")).lower()
        nm = str(node.attrs.get("nearest_mode", "round_prefer_floor")).lower()
        if mode != "nearest" or ctm != "asymmetric" or nm not in ("floor", "nearest"):
            raise _err("E_LOWERING",
                       "Resize %r: only mode=nearest, coordinate_transformation_mode=asymmetric, "
                       "nearest_mode=floor are supported (got mode=%s ctm=%s nearest_mode=%s)"
                       % (node.name or out, mode, ctm, nm), node=node.name or out, op=node.op,
                       hint="half_pixel/linear/cubic resize needs a dedicated kernel")
        N, C, L = in_shape
        ON, OC, OL = out_shape
        if (ON, OC) != (N, C):
            raise _err("E_SHAPE_INFER", "Resize %r: N/C changed (%r -> %r)"
                       % (node.name or out, list(in_shape), list(out_shape)),
                       node=node.name or out, op=node.op)
        r = self._ensure_ready(node.inputs[0])
        if not r.get("ncl1d"):
            raise _err("E_LOWERING",
                       "Resize %r: rank-3 NCL input %r is not a lifted NCL buffer (ncl1d)"
                       % (node.name or out, node.inputs[0]), node=node.name or out, op=node.op,
                       hint="NCL resize requires a Conv1d/Pool1d/BN1d/GlobalAveragePool Stage A "
                            "operand; a plain rank-3 input is interpreted as NLC linear")
        N, C, L, Cp, L_phys = self._ncl1d_geom(r, in_shape, node.name or out, node.op)
        if XOPS is None or not hasattr(XOPS, "resize_nearest"):
            raise _err("E_LOWERING", "Resize %r: requires xmnpu_ops.resize_nearest (unavailable)"
                       % (node.name or out,), node=node.name or out, op=node.op)
        scales = node.attrs.get("scales")
        if scales is not None:
            if len(scales) != 3:
                raise _err("E_LOWERING", "Resize %r: rank-3 NCL scales must have 3 entries, got %d"
                           % (node.name or out, len(scales)), node=node.name or out, op=node.op)
            if float(scales[0]) != 1.0 or float(scales[1]) != 1.0:
                raise _err("E_LOWERING",
                           "Resize %r: rank-3 NCL scales[0]/scales[1] must be 1.0 (N/C unchanged), got %r"
                           % (node.name or out, list(scales)), node=node.name or out, op=node.op)
            sw = float(scales[2])
            if not (sw > 0.0) or sw == float("inf"):
                raise _err("E_LOWERING", "Resize %r: scales[2]=%r must be finite > 0"
                           % (node.name or out, scales[2]), node=node.name or out, op=node.op)
        else:
            sw = float(OL) / float(L)
        out_buf = self._out_buf(out)
        try:
            XOPS.resize_nearest(self, r["buf"], out_buf, int(N), 1, int(L_phys), Cp,
                                1, int(OL), scale_h=1.0, scale_w=sw, dtype="f16")
        except SystemExit as exc:
            raise _err("E_LOWERING", "Resize %r: %s" % (node.name or out, exc),
                       node=node.name or out, op=node.op)
        self.ready[out] = {"buf": out_buf, "rank": 4, "N": int(N), "H": 1,
                           "W": int(OL), "C": int(C), "Cp": Cp,
                           "logical_shape": (int(N), int(C), 1, int(OL)),
                           "ncl1d": True, "ncl_logical_shape": tuple(out_shape)}
        self.stats["resize_ops"] = self.stats.get("resize_ops", 0) + 1
        self.notes.append("Resize %r nearest asymmetric/floor NCL %dx%d->%dx%d (scale_w %.3f)"
                          % (out, L_phys, 1, int(OL), 1, sw))

    def _lower_concat(self, idx: int, node: Node) -> None:
        out = node.outputs[0]
        out_shape = self._shape_of(out)
        rank = len(out_shape)
        axis = int(node.attrs.get("axis", 0))
        if axis < 0:
            axis += rank
        if rank not in (2, 3, 4):
            raise _err("E_LOWERING", "Concat %r: rank-%d output unsupported" % (node.name or out, rank),
                       node=node.name or out, op=node.op)
        if axis < 0 or axis >= rank:
            raise _err("E_ATTR_VALUE",
                       "Concat %r: axis=%d out of range for rank %d"
                       % (node.name or out, int(node.attrs.get("axis", 0)), rank),
                       node=node.name or out, op=node.op)
        if any(int(d) <= 0 for d in out_shape):
            raise _err("E_SHAPE_INFER",
                       "Concat %r: zero-sized output shape %r unsupported"
                       % (node.name or out, list(out_shape)),
                       node=node.name or out, op=node.op)
        for src in node.inputs:
            shp = self._shape_of(self._resolve(src))
            if any(int(d) <= 0 for d in shp):
                raise _err("E_SHAPE_INFER",
                           "Concat %r: zero-sized input %r shape %r unsupported"
                           % (node.name or out, src, list(shp)),
                           node=node.name or out, op=node.op)
        out_buf = self._out_buf(out)
        if rank == 4:
            if axis not in (0, 1, 2, 3):
                raise _err("E_LOWERING",
                           "Concat %r: rank-4 axis=%d unsupported (axes 0..3), shape=%r"
                           % (node.name or out, axis, list(out_shape)), node=node.name or out, op=node.op)
            N, C, H, W = out_shape
            Cp = _align(C)
            off = 0
            total = 0
            for src in node.inputs:
                sr = self._ensure_ready(src)
                shp = self._shape_of(self._resolve(src))
                if sr["rank"] != 4 or len(shp) != 4 or sr.get("nhwc"):
                    raise _err("E_SHAPE_INFER",
                               "Concat %r: input %r shape %r incompatible with output %r"
                               % (node.name or out, src, list(shp), list(out_shape)),
                               node=node.name or out, op=node.op)
                sn, sc, sh, sw = (int(d) for d in shp)
                if axis == 1:
                    if (sn, sh, sw) != (N, H, W):
                        raise _err("E_SHAPE_INFER",
                                   "Concat %r: input %r shape %r incompatible with output %r"
                                   % (node.name or out, src, list(shp), list(out_shape)),
                                   node=node.name or out, op=node.op)
                    ci = sc
                    if sr["Cp"] != _align(ci):
                        raise _err("E_LOWERING", "Concat input %r channel layout mismatch" % (src,))
                    total += ci
                    self._copy2d(sr["buf"], out_buf, rows=N * H * W, copy=ci,
                                 src_row=sr["Cp"], dst_row=Cp, src_off=0, dst_off=off)
                    off += ci
                    continue
                if sc != C or sr["Cp"] != Cp:
                    raise _err("E_LOWERING",
                               "Concat %r (axis=%d): input %r channel layout mismatch"
                               % (node.name or out, axis, src),
                               node=node.name or out, op=node.op)
                if axis == 0:
                    if (sh, sw) != (H, W):
                        raise _err("E_SHAPE_INFER",
                                   "Concat %r: input %r shape %r incompatible with output %r"
                                   % (node.name or out, src, list(shp), list(out_shape)),
                                   node=node.name or out, op=node.op)
                    ni = sn
                    self._copy2d(sr["buf"], out_buf, rows=ni * H * W, copy=Cp,
                                 src_row=Cp, dst_row=Cp, src_off=0,
                                 dst_off=off * H * W * Cp)
                    off += ni
                    total += ni
                elif axis == 2:
                    if (sn, sw) != (N, W):
                        raise _err("E_SHAPE_INFER",
                                   "Concat %r: input %r shape %r incompatible with output %r"
                                   % (node.name or out, src, list(shp), list(out_shape)),
                                   node=node.name or out, op=node.op)
                    hi = sh
                    for n in range(N):
                        self._copy2d(sr["buf"], out_buf, rows=hi * W, copy=Cp,
                                     src_row=Cp, dst_row=Cp,
                                     src_off=n * hi * W * Cp,
                                     dst_off=(n * H + off) * W * Cp)
                    off += hi
                    total += hi
                else:  # axis == 3
                    if (sn, sh) != (N, H):
                        raise _err("E_SHAPE_INFER",
                                   "Concat %r: input %r shape %r incompatible with output %r"
                                   % (node.name or out, src, list(shp), list(out_shape)),
                                   node=node.name or out, op=node.op)
                    wi = sw
                    if wi * Cp > 65535 or W * Cp > 65535:
                        raise _err("E_LOWERING",
                                   "Concat %r: W concat row stride src_row=%d/dst_row=%d > 65535"
                                   % (node.name or out, wi * Cp, W * Cp),
                                   node=node.name or out, op=node.op)
                    for n in range(N):
                        self._copy2d(sr["buf"], out_buf, rows=H, copy=wi * Cp,
                                     src_row=wi * Cp, dst_row=W * Cp,
                                     src_off=n * H * wi * Cp,
                                     dst_off=n * H * W * Cp + off * Cp)
                    off += wi
                    total += wi
            expect = {0: N, 1: C, 2: H, 3: W}[axis]
            if total != expect:
                raise _err("E_SHAPE_INFER",
                           "Concat %r: sum axis %d=%d != output dim=%d"
                           % (node.name or out, axis, total, expect),
                           node=node.name or out, op=node.op)
            self.ready[out] = {"buf": out_buf, "rank": 4, "N": N, "H": H, "W": W,
                               "C": C, "Cp": Cp, "logical_shape": out_shape}
            return
        if rank == 3:
            N, L, C = out_shape
            if axis not in (0, 1, 2):
                raise _err("E_LOWERING", "Concat %r: rank-3 axis=%d unsupported (axes 0/1/2)"
                           % (node.name or out, axis), node=node.name or out, op=node.op)
            # NCL (1-D) detection: a rank-3 Concat whose inputs ALL carry the
            # ncl1d lifted marker (Conv1d/Pool1d/BN1d/GAP1d/GMP1d/activation
            # outputs or NCL-lifted graph inputs) lowers as NCL [N,C,L] concat
            # (physical NHWC [N,1,L,Cp], axis 0=N / 1=C / 2=L).  All-NLC inputs
            # keep the existing NLC path below byte-for-byte; mixed NCL/NLC
            # layouts fail closed (no silent reinterpretation).
            srs = [self._ensure_ready(src) for src in node.inputs]
            ncl_flags = [bool(sr.get("ncl1d")) for sr in srs]
            if any(ncl_flags) and not all(ncl_flags):
                raise _err("E_LOWERING",
                           "Concat %r: mixing NCL (ncl1d) and NLC rank-3 inputs is unsupported "
                           "(%s)" % (node.name or out, ", ".join(
                               "%s=%s" % (s, "NCL" if f else "NLC")
                               for s, f in zip(node.inputs, ncl_flags))),
                           node=node.name or out, op=node.op,
                           hint="rewrite all Concat inputs to one rank-3 layout: NCL lifted buffers "
                                "(Conv1d/Pool1d/BN1d/GAP1d/GMP1d/activation chain) or NLC linear buffers")
            if srs and all(ncl_flags):
                self._lower_concat_ncl1d(node, out, out_shape, axis, srs)
                return
            Cp = _align(C)
            off = 0
            total = 0
            for src in node.inputs:
                sr = self._ensure_ready(src)
                shp = self._shape_of(self._resolve(src))
                if sr["rank"] != 3 or len(shp) != 3:
                    raise _err("E_SHAPE_INFER",
                               "Concat %r (axis=%d): input %r shape %r incompatible with output %r"
                               % (node.name or out, axis, src, list(shp), list(out_shape)),
                               node=node.name or out, op=node.op)
                sn, sl, sc = (int(d) for d in shp)
                if axis == 0:
                    if (sl, sc) != (L, C):
                        raise _err("E_SHAPE_INFER",
                                   "Concat %r (axis=0): input %r shape %r incompatible with output %r"
                                   % (node.name or out, src, list(shp), list(out_shape)),
                                   node=node.name or out, op=node.op)
                    ni = sn
                    if sr["Cp"] != Cp:
                        raise _err("E_LOWERING",
                                   "Concat %r (axis=0): input %r channel layout mismatch"
                                   % (node.name or out, src), node=node.name or out, op=node.op)
                    self._copy2d(sr["buf"], out_buf, rows=ni * L, copy=Cp,
                                 src_row=Cp, dst_row=Cp, src_off=0,
                                 dst_off=off * L * Cp)
                    off += ni
                    total += ni
                elif axis == 1:
                    # concat along L (rows of the NLC layout), keep channel width Cp
                    if sn != N or sc != C:
                        raise _err("E_SHAPE_INFER",
                                   "Concat %r (axis=1): input %r shape %r incompatible with output %r"
                                   % (node.name or out, src, list(shp), list(out_shape)),
                                   node=node.name or out, op=node.op)
                    li = sl
                    if sr["Cp"] != Cp:
                        raise _err("E_LOWERING",
                                   "Concat %r (axis=1): input %r channel layout mismatch"
                                   % (node.name or out, src), node=node.name or out, op=node.op)
                    for n in range(N):
                        self._copy2d(sr["buf"], out_buf, rows=li, copy=sr["Cp"],
                                     src_row=sr["Cp"], dst_row=sr["Cp"],
                                     src_off=(n * li) * sr["Cp"],
                                     dst_off=(n * L + off) * Cp)
                    off += li
                    total += li
                else:  # axis == 2
                    # channel concat of rank-3 NLC tensors
                    if sn != N or sl != L:
                        raise _err("E_SHAPE_INFER",
                                   "Concat %r (axis=2): input %r shape %r incompatible with output %r"
                                   % (node.name or out, src, list(shp), list(out_shape)),
                                   node=node.name or out, op=node.op)
                    ci = sc
                    if sr["Cp"] != _align(ci):
                        raise _err("E_LOWERING", "Concat input %r channel layout mismatch" % (src,))
                    self._copy2d(sr["buf"], out_buf, rows=N * L, copy=ci,
                                 src_row=sr["Cp"], dst_row=Cp, src_off=0, dst_off=off)
                    off += ci
                    total += ci
            expect = N if axis == 0 else (L if axis == 1 else C)
            if total != expect:
                raise _err("E_SHAPE_INFER",
                           "Concat %r: sum axis %d=%d != output dim=%d"
                           % (node.name or out, axis, total, expect),
                           node=node.name or out, op=node.op)
            self.ready[out] = {"buf": out_buf, "rank": 3, "N": N, "L": L, "H": 1, "W": 1,
                               "C": C, "Cp": Cp, "logical_shape": out_shape}
            return
        # rank 2
        N, C = out_shape
        Cp = _align(C)
        if axis == 1:
            off = 0
            total = 0
            for src in node.inputs:
                sr = self._ensure_ready(src)
                shp = self._shape_of(self._resolve(src))
                if sr["rank"] != 2 or len(shp) != 2 or sr["N"] != N:
                    raise _err("E_SHAPE_INFER",
                               "Concat %r: input %r shape %r incompatible with output %r"
                               % (node.name or out, src, list(shp), list(out_shape)),
                               node=node.name or out, op=node.op)
                ci = int(shp[1])
                if sr["Cp"] != _align(ci):
                    raise _err("E_LOWERING", "Concat input %r channel layout mismatch" % (src,))
                self._copy2d(sr["buf"], out_buf, rows=N, copy=ci, src_row=sr["Cp"],
                             dst_row=Cp, src_off=0, dst_off=off)
                off += ci
                total += ci
            if total != C:
                raise _err("E_SHAPE_INFER", "Concat %r: sum C=%d != output C=%d"
                           % (node.name or out, total, C), node=node.name or out, op=node.op)
            self.ready[out] = {"buf": out_buf, "rank": 2, "N": N, "H": 1, "W": 1,
                               "C": C, "Cp": Cp, "logical_shape": out_shape}
            return
        if axis == 0:
            off = 0
            total = 0
            for src in node.inputs:
                sr = self._ensure_ready(src)
                shp = self._shape_of(self._resolve(src))
                if sr["rank"] != 2 or len(shp) != 2 or int(shp[1]) != C or sr["Cp"] != Cp:
                    raise _err("E_SHAPE_INFER",
                               "Concat %r (axis=0): input %r shape %r incompatible with output %r"
                               % (node.name or out, src, list(shp), list(out_shape)),
                               node=node.name or out, op=node.op)
                ni = int(shp[0])
                self._copy2d(sr["buf"], out_buf, rows=ni, copy=Cp, src_row=Cp, dst_row=Cp,
                             src_off=0, dst_off=off * Cp)
                off += ni
                total += ni
            if total != N:
                raise _err("E_SHAPE_INFER", "Concat %r: sum N=%d != output N=%d"
                           % (node.name or out, total, N), node=node.name or out, op=node.op)
            self.ready[out] = {"buf": out_buf, "rank": 2, "N": N, "H": 1, "W": 1,
                               "C": C, "Cp": Cp, "logical_shape": out_shape}
            return
        raise _err("E_LOWERING", "Concat %r: rank-2 axis=%d unsupported (axes 0/1)"
                   % (node.name or out, axis), node=node.name or out, op=node.op)

    def _lower_concat_ncl1d(self, node: Node, out: str, out_shape: Tuple[int, ...],
                            axis: int, srs: List[Dict[str, Any]]) -> None:
        """Lower a rank-3 NCL [N,C,L] Concat whose inputs all carry ncl1d.

        Axis semantics are NCL (0=N, 1=C, 2=L); the output keeps the ncl1d
        lifted-ready contract (rank-4 logical [N,C,1,L], physical NHWC
        [N,1,L,Cp], ncl_logical_shape NCL) so downstream 1-D ops and Stage C
        boundary IO see logical NCL.  Pure copy2d segments on existing f16
        NHWC buffers — no new ELF/kernel/runtime/plan ABI.  C concat copies
        only the logical channel segment per input (Cp_out-aligned output row
        stride), so each input's zero pad region never overwrites the next
        input's channels or the output tail pad [C',Cp').
        """
        label = node.name or out
        No, Co, Lo = (int(d) for d in out_shape)
        Cp_out = _align(Co)
        out_buf = self._out_buf(out)
        off = 0
        total = 0
        for src, sr in zip(node.inputs, srs):
            shp = self._shape_of(self._resolve(src))
            if len(shp) != 3:
                raise _err("E_SHAPE_INFER",
                           "Concat %r (axis=%d): input %r shape %r incompatible with output %r"
                           % (label, axis, src, list(shp), list(out_shape)),
                           node=label, op=node.op)
            ncl_logical = tuple(int(d) for d in sr.get("ncl_logical_shape", ()))
            if ncl_logical != tuple(shp):
                raise _err("E_LOWERING",
                           "Concat %r (axis=%d): input %r ncl1d logical NCL %r does not match "
                           "graph shape %r" % (label, axis, src, list(ncl_logical), list(shp)),
                           node=label, op=node.op)
            if int(sr["rank"]) == 4:
                if int(sr["H"]) != 1:
                    raise _err("E_LOWERING",
                               "Concat %r (axis=%d): input %r is not a lifted NCL buffer "
                               "(rank-4 [N,C,1,L], physical NHWC [N,1,L,Cp])"
                               % (label, axis, src), node=label, op=node.op)
                Ni, Ci, Li, Cpi = int(sr["N"]), int(sr["C"]), int(sr["W"]), int(sr["Cp"])
            elif int(sr["rank"]) == 3:
                # rank-3 GAP convention [N,C,1]: physical [N,1,1,Cp]
                if int(sr["H"]) != 1 or int(sr["W"]) != 1 or int(sr.get("L", 1)) != 1:
                    raise _err("E_LOWERING",
                               "Concat %r (axis=%d): input %r rank-3 NCL buffer must be [N,C,1] "
                               "(physical [N,1,1,Cp])" % (label, axis, src), node=label, op=node.op)
                Ni, Ci, Li, Cpi = int(sr["N"]), int(sr["C"]), 1, int(sr["Cp"])
            else:
                raise _err("E_LOWERING",
                           "Concat %r (axis=%d): input %r ncl1d ready rank %d unsupported "
                           "(expect rank-4 lifted [N,C,1,L] or rank-3 GAP [N,C,1])"
                           % (label, axis, src, int(sr["rank"])), node=label, op=node.op)
            if axis == 0:
                # N concat: same C/L/Cp; copy whole per-batch row blocks.
                if (Ci, Li) != (Co, Lo) or Cpi != Cp_out:
                    raise _err("E_LOWERING",
                               "Concat %r (axis=0): input %r NCL [N=%d,C=%d,L=%d,Cp=%d] incompatible "
                               "with output [N=%d,C=%d,L=%d,Cp=%d]"
                               % (label, src, Ni, Ci, Li, Cpi, No, Co, Lo, Cp_out),
                               node=label, op=node.op)
                self._copy2d(sr["buf"], out_buf, rows=Ni * Li, copy=Cp_out,
                             src_row=Cp_out, dst_row=Cp_out, src_off=0,
                             dst_off=off * Li * Cp_out)
                off += Ni
                total += Ni
            elif axis == 1:
                # C concat: same N/L; copy logical channel segments only.
                if (Ni, Li) != (No, Lo):
                    raise _err("E_SHAPE_INFER",
                               "Concat %r (axis=1): input %r shape %r incompatible with output %r"
                               % (label, src, list(shp), list(out_shape)),
                               node=label, op=node.op)
                if Cpi != _align(Ci):
                    raise _err("E_LOWERING",
                               "Concat %r (axis=1): input %r channel layout mismatch"
                               % (label, src), node=label, op=node.op)
                self._copy2d(sr["buf"], out_buf, rows=No * Li, copy=Ci,
                             src_row=Cpi, dst_row=Cp_out, src_off=0, dst_off=off)
                off += Ci
                total += Ci
            else:
                # L concat: same N/C/Cp; copy per-batch row runs.
                if (Ni, Ci) != (No, Co) or Cpi != Cp_out:
                    raise _err("E_LOWERING",
                               "Concat %r (axis=2): input %r NCL [N=%d,C=%d,L=%d,Cp=%d] incompatible "
                               "with output [N=%d,C=%d,L=%d,Cp=%d]"
                               % (label, src, Ni, Ci, Li, Cpi, No, Co, Lo, Cp_out),
                               node=label, op=node.op)
                for n in range(No):
                    self._copy2d(sr["buf"], out_buf, rows=Li, copy=Cp_out,
                                 src_row=Cp_out, dst_row=Cp_out,
                                 src_off=n * Li * Cp_out,
                                 dst_off=(n * Lo + off) * Cp_out)
                off += Li
                total += Li
        expect = No if axis == 0 else (Co if axis == 1 else Lo)
        if total != expect:
            raise _err("E_SHAPE_INFER",
                       "Concat %r: sum axis %d=%d != output dim=%d"
                       % (label, axis, total, expect), node=label, op=node.op)
        self.ready[out] = {"buf": out_buf, "rank": 4, "N": No, "H": 1, "W": Lo,
                           "C": Co, "Cp": Cp_out, "logical_shape": (No, Co, 1, Lo),
                           "ncl1d": True, "ncl_logical_shape": tuple(out_shape)}

    # -------------------------------------------------------------- pooling
    def _pool_common(self, idx: int, node: Node):
        out = node.outputs[0]
        out_shape = self._shape_of(out)
        if len(out_shape) == 3:
            return self._pool_common_1d(idx, node, out, out_shape)
        if len(out_shape) != 4:
            raise _err("E_LOWERING", "%s %r: output rank %d unsupported"
                       % (node.op, node.name or out, len(out_shape)), node=node.name or out, op=node.op)
        N, C, OH, OW = out_shape
        Cp = _align(C)
        r = self._operand_ready_same(node, node.inputs[0], (N, C, r_H(node), r_W(node)), Cp) if False else None
        xr = self._ensure_ready(node.inputs[0])
        xin_shape = self._shape_of(self._resolve(node.inputs[0]))
        if len(xin_shape) != 4 or xr["rank"] != 4 or xr["N"] != N or xr["C"] != C or xr["Cp"] != Cp:
            raise _err("E_SHAPE_INFER",
                       "%s %r: input %r shape %r does not match output %r"
                       % (node.op, node.name or out, node.inputs[0], list(xin_shape), list(out_shape)),
                       node=node.name or out, op=node.op)
        a = node.attrs
        K = list(a.get("kernel_shape", []))
        if len(K) != 2:
            raise _err("E_LOWERING", "%s %r: kernel_shape must be 2-D" % (node.op, node.name or out),
                       node=node.name or out, op=node.op)
        KH, KW = int(K[0]), int(K[1])
        S = list(a.get("strides", [1, 1]))
        SH, SW = (int(S[0]), int(S[1])) if len(S) == 2 else (1, 1)
        P = list(a.get("pads", [0, 0, 0, 0]))
        if len(P) == 4:
            pt, pl, pb, pr = [int(x) for x in P]
        else:
            pt = pl = pb = pr = int(a.get("pad", 0)) if len(P) <= 1 else 0
        D = list(a.get("dilations", [1, 1]))
        if len(D) != 2 or int(D[0]) != 1 or int(D[1]) != 1:
            raise _err("E_LOWERING", "%s %r: dilations %r unsupported" % (node.op, node.name or out, D),
                       node=node.name or out, op=node.op)
        if int(a.get("ceil_mode", 0)) != 0:
            raise _err("E_LOWERING", "%s %r: ceil_mode=1 unsupported" % (node.op, node.name or out),
                       node=node.name or out, op=node.op)
        ap = str(a.get("auto_pad", "NOTSET"))
        if ap not in ("NOTSET", ""):
            raise _err("E_LOWERING", "%s %r: auto_pad=%r unsupported" % (node.op, node.name or out, ap),
                       node=node.name or out, op=node.op)
        if int(a.get("storage_order", 0)) != 0:
            raise _err("E_LOWERING", "%s %r: storage_order unsupported" % (node.op, node.name or out),
                       node=node.name or out, op=node.op)
        H, W = int(xin_shape[2]), int(xin_shape[3])
        oh = (H + pt + pb - KH) // SH + 1
        ow = (W + pl + pr - KW) // SW + 1
        if (oh, ow) != (OH, OW):
            raise _err("E_SHAPE_INFER",
                       "%s %r: inferred output spatial (%d,%d) != output shape (%d,%d)"
                       % (node.op, node.name or out, oh, ow, OH, OW),
                       node=node.name or out, op=node.op)
        return xr, out, out_shape, (N, C, OH, OW, Cp, H, W, KH, KW, SH, SW, pt, pl, pb, pr), 4

    def _pool_common_1d(self, idx: int, node: Node, out: str, out_shape):
        """rank-3 NCL [N,C,L] MaxPool/AveragePool -> lifted 2-D pool geometry.

        Stage B scope: N>=1 (batch), static shapes, f16/f32 inputs (compute
        f16).  The 1-D geometry is lifted to the equivalent 2-D pool on
        [N,C,1,L]: KH=1, KW=K, strides [1,S], pads [0,p_begin,0,p_end] — the
        same registration/lowering contract Conv1d uses for rank-3 NCL graph
        inputs and outputs (physical NHWC [N,1,L,Cp]).  N>1 needs no extra
        decomposition here: both emission paths are already batch-aware
        (xmnpu_kernels_pool expansion loops per batch with src_off/dst_off;
        the gather+tile fallback carries dims=[N,H*W,Cp] and per-batch
        copy2d), proven by the rank-4 N=2 pool cases.  Everything else
        (rank-5, dilation>1, ceil_mode=1, non-float dtype, non-lifted NLC
        buffers) fails closed with E_LOWERING/E_SHAPE_INFER.
        """
        N, C, OL = out_shape
        label = node.name or out
        Cp = _align(C)
        x_val = self._resolve(node.inputs[0])
        v = self.graph.values.get(x_val)
        dt = str(v.dtype) if v is not None else "<unknown>"
        if dt not in ("f16", "f32"):
            raise _err("E_LOWERING",
                       "%s %r: input %r dtype %r unsupported; rank-3 NCL pool lowering "
                       "computes f16 (f32 inputs are staged into the f16 physical buffer)"
                       % (node.op, label, node.inputs[0], dt),
                       node=label, op=node.op,
                       hint="export the model with float16/float32 pooling inputs")
        xr = self._ensure_ready(node.inputs[0])
        xin_shape = self._shape_of(x_val)
        if len(xin_shape) != 3:
            raise _err("E_LOWERING",
                       "%s %r: rank-3 NCL pool requires rank-3 [N,C,L] input, got %r"
                       % (node.op, label, list(xin_shape)), node=label, op=node.op)
        if (xr["rank"] != 4 or not xr.get("ncl1d") or int(xr["H"]) != 1
                or int(xr["W"]) != int(xin_shape[2]) or int(xr["C"]) != int(xin_shape[1])
                or int(xr["N"]) != N or int(xr["Cp"]) != Cp):
            raise _err("E_LOWERING",
                       "%s %r: input %r must be a lifted NCL pool buffer "
                       "(rank-4 [N,C,1,L], physical NHWC [N,1,L,Cp]); rank-3 NLC "
                       "buffers are not pooled as NCL" % (node.op, label, node.inputs[0]),
                       node=label, op=node.op,
                       hint="rank-3 NCL pool inputs are registered/lowered like Conv1d "
                            "NCL [N,C,L] -> lifted [N,C,1,L] physical [N,1,L,Cp]")
        a = node.attrs
        K = list(a.get("kernel_shape", []))
        if len(K) != 1 or int(K[0]) < 1:
            raise _err("E_LOWERING",
                       "%s %r: rank-3 NCL pool kernel_shape must be 1-D >= 1, got %r"
                       % (node.op, label, K), node=label, op=node.op)
        KW = int(K[0])
        S = list(a.get("strides", [1]))
        if len(S) != 1 or int(S[0]) < 1:
            raise _err("E_LOWERING",
                       "%s %r: rank-3 NCL pool strides must be 1-D >= 1, got %r"
                       % (node.op, label, S), node=label, op=node.op)
        SW = int(S[0])
        P = list(a.get("pads", [0, 0]))
        if len(P) == 0:
            pl, pr = 0, 0
        elif len(P) == 2:
            pl, pr = int(P[0]), int(P[1])
            if pl < 0 or pr < 0:
                raise _err("E_LOWERING", "%s %r: pads must be non-negative, got %r"
                           % (node.op, label, P), node=label, op=node.op)
        else:
            raise _err("E_LOWERING",
                       "%s %r: rank-3 NCL pool pads must have 2 entries (1-D), got %r"
                       % (node.op, label, P), node=label, op=node.op)
        # rank-3 NCL pool extensions (task Q5): MaxPool dilation>=1 and ceil_mode
        # are accepted and lowered through the gather+tile fallback (the kc-asm
        # xmnpu_kernels_pool path rejects both).  AveragePool has no ONNX dilation
        # attribute, so dil stays 1 there.  rank-4 2-D pool is untouched.
        if node.op == "MaxPool":
            D = list(a.get("dilations", [1]))
            if len(D) != 1 or int(D[0]) < 1:
                raise _err("E_LOWERING",
                           "%s %r: dilations %r must be one entry >= 1"
                           % (node.op, label, D), node=label, op=node.op)
            dil = int(D[0])
        else:
            dil = 1
        ceil_mode = int(a.get("ceil_mode", 0))
        if ceil_mode not in (0, 1):
            raise _err("E_LOWERING", "%s %r: ceil_mode %r must be 0 or 1"
                       % (node.op, label, ceil_mode), node=label, op=node.op)
        ap = str(a.get("auto_pad", "NOTSET"))
        if ap not in ("NOTSET", ""):
            raise _err("E_LOWERING",
                       "%s %r: auto_pad=%r unsupported (importer normalizes auto_pad to pads)"
                       % (node.op, label, ap), node=label, op=node.op)
        if int(a.get("storage_order", 0)) != 0:
            raise _err("E_LOWERING", "%s %r: storage_order unsupported" % (node.op, label),
                       node=label, op=node.op)
        L = int(xin_shape[2])
        eff_k = (KW - 1) * dil + 1
        if L + pl + pr < eff_k:
            raise _err("E_SHAPE_INFER",
                       "%s %r: input L=%d + pads (%d,%d) < effective kernel %d "
                       "(kernel %d, dilation %d) (empty window)"
                       % (node.op, label, L, pl, pr, eff_k, KW, dil), node=label, op=node.op)
        num = L + pl + pr - eff_k
        if ceil_mode:
            OW = -(-num // SW) + 1
            # importer shape rule (tools/xmnpu_onnx_importer.py ceil_mode branch):
            # drop the last window when it starts at/after the end of valid input.
            if (OW - 1) * SW >= L + pl:
                OW -= 1
        else:
            OW = num // SW + 1
        if OW < 1:
            raise _err("E_SHAPE_INFER",
                       "%s %r: inferred output (%d,) < 1 (L=%d, kernel %d, dilation %d, "
                       "stride %d, pads (%d,%d), ceil_mode %d)"
                       % (node.op, label, OW, L, KW, dil, SW, pl, pr, ceil_mode),
                       node=label, op=node.op)
        if OW != OL:
            raise _err("E_SHAPE_INFER",
                       "%s %r: inferred output (%d,) != output shape (%d,)"
                       % (node.op, label, OW, OL), node=label, op=node.op)
        # lifted 2-D geometry on [N,C,1,L]: KH=1, KW=K, SH=1, SW=S, pads [0,pl,0,pr]
        return (xr, out, out_shape,
                (N, C, 1, OW, Cp, 1, L, 1, KW, 1, SW, 0, pl, 0, pr), 3)

    def _try_emit_pool_node(self, op_name: str, x_buf: str, out_buf: str, N: int, H: int,
                            W: int, C: int, Cp: int, KH: int, KW: int, SH: int, SW: int,
                            pt: int, pl: int, pb: int, pr: int, cip: int = 0) -> bool:
        """Emit a kc-asm pool node if xmnpu_kernels_pool supports this geometry.

        Validation mirrors xmnpu_kernels_pool.parse_pool + expansion limits so
        that unsupported shapes fall back to the legacy gather path *before*
        any node is appended (expansion happens later in compile_graph /
        interpret and must not raise).
        """
        if POOL is None:
            return False
        nd = {"op": op_name, "in": [x_buf], "out": out_buf, "dtype": "f16",
              "N": int(N), "H": int(H), "W": int(W), "C": int(C), "Cp": int(Cp),
              "KH": int(KH), "KW": int(KW), "sh": int(SH), "sw": int(SW),
              "pt": int(pt), "pl": int(pl), "pb": int(pb), "pr": int(pr),
              "count_include_pad": int(cip)}
        try:
            p = POOL.parse_pool(nd)
            bpp = 4 if p["kind"] == "avg" else 2
            row_bytes = int(p["OW"]) * int(p["Cp"]) * bpp
            if row_bytes > POOL.MAX_BOX_BYTES:
                return False
            chunk = min(int(p["OH"]), POOL.MAX_GATHER_K,
                        max(1, POOL.MAX_BOX_BYTES // max(1, row_bytes)))
            POOL._check_gather_limits(p, bpp, ow=int(p["OW"]), row_chunk=chunk)
            if p["kind"] == "avg":
                # f16 -> f32 dense conversion buffer uses len = N*H*W*Cp
                pass
        except Exception:
            return False
        self.nodes.append(nd)
        self.stats["pool_node"] += 1
        return True

    def _lower_pool(self, idx: int, node: Node) -> None:
        xr, out, out_shape, g, out_rank = self._pool_common(idx, node)
        N, C, OH, OW, Cp, H, W, KH, KW, SH, SW, pt, pl, pb, pr = g
        out_buf = self._out_buf(out)
        # rank-3 NCL pool extensions (task Q5): MaxPool dilation>=1 / ceil_mode=1 are
        # lowered through the gather+tile fallback only (the kc-asm xmnpu_kernels_pool
        # path rejects both).  rank-4 2-D pool always has dilation=1 / ceil_mode=0
        # (validated in _pool_common), so dil/ceil stay 1/0 here and its emitted plan
        # is byte-identical to before.
        if out_rank == 3:
            D = list(node.attrs.get("dilations", [1]))
            dil = int(D[0]) if len(D) >= 1 else 1
            ceil_mode = int(node.attrs.get("ceil_mode", 0))
        else:
            dil = 1
            ceil_mode = 0
        # optional kc-asm pool node (preferred when available)
        emitted = False
        cip = int(node.attrs.get("count_include_pad", 0))
        op_name = "maxpool_f16" if node.op == "MaxPool" else "avgpool_f16"
        if dil == 1 and ceil_mode == 0 and self._try_emit_pool_node(
                op_name, xr["buf"], out_buf, N, H, W, C, Cp,
                KH, KW, SH, SW, pt, pl, pb, pr, cip):
            emitted = True
            self.notes.append("%s %r lowered via xmnpu_kernels_pool %s"
                              % (node.op, node.name or out, op_name))
        if not emitted:
            if node.op == "MaxPool":
                self._pool_fallback(xr, out_buf, N, H, W, Cp, OH, OW, KH, KW, SH, SW,
                                    pt, pl, pb, pr, "max", dil=dil)
            else:
                cip = int(node.attrs.get("count_include_pad", 0))
                avg_scale_pos = None
                if (pt or pl or pb or pr or ceil_mode) and cip == 0:
                    rows = (np.arange(OH, dtype=np.int64)[:, None] * SH - pt
                            + np.arange(KH, dtype=np.int64)[None, :])
                    cols = (np.arange(OW, dtype=np.int64)[:, None] * SW - pl
                            + np.arange(KW, dtype=np.int64)[None, :] * dil)
                    ch = ((rows >= 0) & (rows < H)).sum(axis=1)
                    cw = ((cols >= 0) & (cols < W)).sum(axis=1)
                    valid = ch[:, None] * cw[None, :]  # [OH, OW]
                    if np.any(valid == 0):
                        raise _err("E_LOWERING",
                                   "AveragePool %r has an output window with zero valid input "
                                   "elements (pads/strides out of range)"
                                   % (node.name or out), node=node.name or out, op=node.op)
                    if not np.all(valid == KH * KW):
                        avg_scale_pos = (1.0 / valid.astype(np.float64)).astype(
                            np.float16).reshape(-1)
                self._pool_fallback(xr, out_buf, N, H, W, Cp, OH, OW, KH, KW, SH, SW,
                                    pt, pl, pb, pr, "avg", avg_scale_pos=avg_scale_pos, dil=dil)
            self.notes.append("%s %r lowered via gather+tile_%s fallback"
                              % (node.op, node.name or out, "max" if node.op == "MaxPool" else "add"))
        if out_rank == 3:
            # rank-3 NCL [N,C,OL]: lifted physical NHWC [N,1,OL,Cp] (Conv1d Stage A contract).
            self.ready[out] = {"buf": out_buf, "rank": 4, "N": N, "H": 1, "W": OW,
                               "C": C, "Cp": Cp,
                               "logical_shape": (N, C, 1, OW),
                               "ncl1d": True, "ncl_logical_shape": (N, C, OW)}
        else:
            self.ready[out] = {"buf": out_buf, "rank": 4, "N": N, "H": OH, "W": OW,
                               "C": C, "Cp": Cp, "logical_shape": out_shape}

    def _lower_gap(self, idx: int, node: Node) -> None:
        out = node.outputs[0]
        out_shape = self._shape_of(out)
        if len(out_shape) == 3:
            self._lower_gap_rank3(idx, node, out, out_shape)
            return
        if len(out_shape) != 4 or out_shape[2] != 1 or out_shape[3] != 1:
            raise _err("E_SHAPE_INFER", "GlobalAveragePool %r: output shape %r not [N,C,1,1]"
                       % (node.name or out, list(out_shape)), node=node.name or out, op=node.op)
        xr = self._ensure_ready(node.inputs[0])
        xin_shape = self._shape_of(self._resolve(node.inputs[0]))
        N, C, H, W = xin_shape
        if xr["rank"] != 4 or xr["N"] != N or xr["C"] != C:
            raise _err("E_LOWERING", "GlobalAveragePool %r: input layout mismatch" % (node.name or out),
                       node=node.name or out, op=node.op)
        if out_shape[1] != C or out_shape[0] != N:
            raise _err("E_SHAPE_INFER", "GlobalAveragePool %r: output shape %r != [%d,%d,1,1]"
                       % (node.name or out, list(out_shape), N, C), node=node.name or out, op=node.op)
        if C != xr["C"]:
            raise _err("E_SHAPE_INFER", "GlobalAveragePool %r: channel mismatch" % (node.name or out,))
        Cp = xr["Cp"]
        self.views[out] = {"kind": "gap", "src": node.inputs[0], "ready": dict(xr),
                           "N": N, "H": H, "W": W, "C": C, "Cp": Cp,
                           "logical_shape": tuple(out_shape), "out_rank": 4,
                           "name": node.name or out}

    def _lower_gap_rank3(self, idx: int, node: Node, out: str,
                         out_shape: Tuple[int, ...]) -> None:
        """rank-3 NCL 1-D GlobalAveragePool [N,C,L] -> [N,C,1] (Stage A).

        The input must be a lifted NCL buffer (ncl1d marker, physical NHWC
        [N,1,L,Cp]): either a graph input registered as NCL (Conv1d / 1-D GAP
        consumers) or a Conv1d chain output.  Reuses the existing GAP
        kernel/fallback emit path with H=1, W=L; no new ELF/kernel/runtime/plan
        ABI.  NLC rank-3 inputs, rank mismatches and wrong output shapes fail
        closed; the rank-4 GAP path is untouched.
        """
        label = node.name or out
        xr = self._ensure_ready(node.inputs[0])
        xin_shape = self._shape_of(self._resolve(node.inputs[0]))
        if len(xin_shape) != 3:
            raise _err("E_SHAPE_INFER",
                       "GlobalAveragePool %r: rank-3 output %r requires a rank-3 NCL input, got %r"
                       % (label, list(out_shape), list(xin_shape)),
                       node=label, op=node.op)
        if not xr.get("ncl1d"):
            raise _err("E_LOWERING",
                       "GlobalAveragePool %r: rank-3 input %r must be an NCL [N,C,L] tensor "
                       "(lifted NCL buffer, physical NHWC [N,1,L,Cp]); NLC rank-3 input is not supported"
                       % (label, node.inputs[0]),
                       node=label, op=node.op,
                       hint="1-D GlobalAveragePool expects NCL [N,C,L]; NLC [N,L,C] rank-3 tensors "
                            "have no 1-D GAP lowering (rewrite the graph to NCL)")
        ncl = xr.get("ncl_logical_shape")
        if not ncl or tuple(ncl) != tuple(xin_shape):
            raise _err("E_SHAPE_INFER",
                       "GlobalAveragePool %r: input %r NCL shape %r != graph shape %r"
                       % (label, node.inputs[0], list(ncl or ()), list(xin_shape)),
                       node=label, op=node.op)
        N, C, L = int(ncl[0]), int(ncl[1]), int(ncl[2])
        if xr["rank"] != 4 or int(xr["N"]) != N or int(xr["C"]) != C \
                or int(xr["H"]) != 1 or int(xr["W"]) != L:
            raise _err("E_LOWERING",
                       "GlobalAveragePool %r: input %r is not a lifted NCL Conv1d buffer "
                       "(rank-4 [N,C,1,L], physical NHWC [N,1,L,Cp])" % (label, node.inputs[0]),
                       node=label, op=node.op)
        if out_shape[0] != N or out_shape[1] != C or out_shape[2] != 1:
            raise _err("E_SHAPE_INFER",
                       "GlobalAveragePool %r: output shape %r != [%d,%d,1]"
                       % (label, list(out_shape), N, C), node=label, op=node.op)
        Cp = xr["Cp"]
        self.views[out] = {"kind": "gap", "src": node.inputs[0], "ready": dict(xr),
                           "N": N, "H": 1, "W": L, "C": C, "Cp": Cp,
                           "logical_shape": tuple(out_shape), "out_rank": 3,
                           "name": label}

    def _lower_gmp(self, idx: int, node: Node) -> None:
        """P1 Stage A/B: GlobalMaxPool f16 host lowering (rank-4 NCHW + rank-3 NCL).

        Reuses the ReduceMax spatial-reduction primitive (``xmnpu_ops.reduce_f16``
        mode="max", outer=N, D=H*W (rank-4) or D=L (rank-3 NCL), inner=Cp) —
        the exact same expansion as ReduceMax axes={2,3} keepdims=1 — so
        NaN/tie semantics match the existing ReduceMax path (tile_max_f16 ->
        np.maximum; NaN propagates, matching the importer's ``np.max`` fold).
        No new kernel/ELF/plan ABI.

        Supported: static rank-4 NCHW input [N,C,H,W] and static rank-3 NCL
        input [N,C,L] (all dims >= 1), f16 compute; output [N,C,1,1] / [N,C,1]
        on physical NHWC [N,1,1,Cp] (Cp=align16(C)).  NHWC graph inputs work
        through the existing Transpose [0,3,1,2] -> NCHW view (same as GAP);
        a direct NHWC logical view is rejected.  rank-5 3-D global pooling,
        plain rank-3 NLC buffers, f64 graph inputs, dynamic shapes and wrong
        output shapes fail closed with structured codes (GlobalMaxPool has no
        attributes; nothing is silently truncated or ignored).
        """
        out = node.outputs[0]
        label = node.name or out
        xin = node.inputs[0]
        in_shape = self._shape_of(xin)
        if len(in_shape) == 3:
            self._lower_gmp_rank3(node, in_shape)
            return
        if len(in_shape) != 4:
            raise _err("E_LOWERING",
                       "GlobalMaxPool %r: only rank-4 NCHW and rank-3 NCL input are supported "
                       "(got rank %d, shape %r); rank-5 3-D global max pooling "
                       "is not lowered yet" % (label, len(in_shape), list(in_shape)),
                       node=label, op=node.op,
                       hint="reshape the input to [N,C,H,W] or [N,C,L] before GlobalMaxPool")
        out_shape = self._shape_of(out)
        if len(out_shape) != 4 or out_shape[2] != 1 or out_shape[3] != 1:
            raise _err("E_SHAPE_INFER",
                       "GlobalMaxPool %r: output shape %r not [N,C,1,1]"
                       % (label, list(out_shape)), node=label, op=node.op)
        xops = self._require_xops(node, "GlobalMaxPool")
        N, C, H, W = (int(d) for d in in_shape)
        if N <= 0 or C <= 0 or H <= 0 or W <= 0:
            raise _err("E_SHAPE_INFER", "GlobalMaxPool %r: non-positive input shape %r"
                       % (label, list(in_shape)), node=label, op=node.op)
        xr = self._ensure_ready(xin)
        if xr.get("nhwc"):
            raise _err("E_LOWERING",
                       "GlobalMaxPool %r: NHWC logical input view is not supported; "
                       "transpose the input to NCHW first (perm [0,3,1,2])" % (label,),
                       node=label, op=node.op)
        Cp = _align(C)
        if xr.get("rank") != 4 or (xr["N"], xr["H"], xr["W"], xr["C"], xr["Cp"]) != (N, H, W, C, Cp):
            raise _err("E_LOWERING", "GlobalMaxPool %r: input buffer layout mismatch" % (label,),
                       node=label, op=node.op)
        if out_shape[0] != N or out_shape[1] != C:
            raise _err("E_SHAPE_INFER", "GlobalMaxPool %r: output shape %r != [%d,%d,1,1]"
                       % (label, list(out_shape), N, C), node=label, op=node.op)
        if Cp > xops.MAX_DIM:
            raise _err("E_LOWERING",
                       "GlobalMaxPool %r: channel pad Cp=%d exceeds MAX_DIM=%d"
                       % (label, Cp, xops.MAX_DIM), node=label, op=node.op)
        out_buf = self._out_buf(out)
        xops.reduce(self, xr["buf"], out_buf, "max", N, H * W, Cp, dtype="f16")
        self.stats["reduce_ops"] = self.stats.get("reduce_ops", 0) + 1
        self.notes.append("GlobalMaxPool %r lowered via xmnpu_ops.reduce_f16 max over H*W "
                          "(f16 max, NaN-propagating; same primitive as ReduceMax axes={2,3} keepdims=1)"
                          % label)
        self.ready[out] = {"buf": out_buf, "rank": 4, "N": N, "H": 1, "W": 1,
                           "C": C, "Cp": Cp, "logical_shape": tuple(out_shape)}

    def _lower_gmp_rank3(self, node: Node, in_shape: Tuple[int, ...]) -> None:
        """P1 Stage B: rank-3 NCL [N,C,L] GlobalMaxPool f16 host lowering.

        Same primitive as the rank-4 path: ``xmnpu_ops.reduce_f16`` mode="max"
        with outer=N, D=L, inner=Cp over the lifted NHWC buffer [N,1,L,Cp] —
        NaN/tie semantics identical to ReduceMax (tile_max_f16 -> np.maximum,
        NaN propagates).  Output logical [N,C,1], physical NHWC [N,1,1,Cp]
        (Cp=align16(C)); the output ready entry is marked ncl1d so io_entry /
        pack_input / unpack_output use the NCL boundary convention (logical
        [N,C,1] / physical [N,1,1,Cp]).  The input must be the ncl1d-lifted
        buffer (an NCL graph input consumed by GlobalMaxPool, or a prior 1-D
        pool / GMP output); a plain NLC rank-3 buffer fails closed.
        """
        out = node.outputs[0]
        label = node.name or out
        xin = node.inputs[0]
        out_shape = self._shape_of(out)
        if len(out_shape) != 3 or out_shape[2] != 1:
            raise _err("E_SHAPE_INFER",
                       "GlobalMaxPool %r: output shape %r not [N,C,1]"
                       % (label, list(out_shape)), node=label, op=node.op)
        xops = self._require_xops(node, "GlobalMaxPool")
        N, C, L = (int(d) for d in in_shape)
        if N <= 0 or C <= 0 or L <= 0:
            raise _err("E_SHAPE_INFER", "GlobalMaxPool %r: non-positive input shape %r"
                       % (label, list(in_shape)), node=label, op=node.op)
        xr = self._ensure_ready(xin)
        if not xr.get("ncl1d") or xr.get("rank") != 4 or xr.get("H") != 1:
            raise _err("E_LOWERING",
                       "GlobalMaxPool %r: rank-3 input %r must be the NCL [N,C,L] lifted "
                       "buffer (physical NHWC [N,1,L,Cp]); plain NLC rank-3 buffers are "
                       "not supported" % (label, xin), node=label, op=node.op)
        Cp = _align(C)
        if (xr["N"], xr["W"], xr["C"], xr["Cp"]) != (N, L, C, Cp):
            raise _err("E_LOWERING", "GlobalMaxPool %r: input buffer layout mismatch" % (label,),
                       node=label, op=node.op)
        if out_shape[0] != N or out_shape[1] != C:
            raise _err("E_SHAPE_INFER", "GlobalMaxPool %r: output shape %r != [%d,%d,1]"
                       % (label, list(out_shape), N, C), node=label, op=node.op)
        if Cp > xops.MAX_DIM:
            raise _err("E_LOWERING",
                       "GlobalMaxPool %r: channel pad Cp=%d exceeds MAX_DIM=%d"
                       % (label, Cp, xops.MAX_DIM), node=label, op=node.op)
        out_buf = self._out_buf(out)
        xops.reduce(self, xr["buf"], out_buf, "max", N, L, Cp, dtype="f16")
        self.stats["reduce_ops"] = self.stats.get("reduce_ops", 0) + 1
        self.notes.append("GlobalMaxPool %r lowered via xmnpu_ops.reduce_f16 max over L "
                          "(rank-3 NCL f16 max, NaN-propagating; same primitive as ReduceMax)"
                          % label)
        self.ready[out] = {"buf": out_buf, "rank": 4, "N": N, "H": 1, "W": 1,
                           "C": C, "Cp": Cp, "logical_shape": (N, C, 1, 1),
                           "ncl1d": True, "ncl_logical_shape": (N, C, 1)}

    def _pool_fallback(self, xr: Dict[str, Any], out_buf: str, N: int, H: int, W: int,
                       Cp: int, OH: int, OW: int, KH: int, KW: int, SH: int, SW: int,
                       pt: int, pl: int, pb: int, pr: int, mode: str,
                       avg_scale_pos: Optional[np.ndarray] = None, dil: int = 1) -> None:
        # task Q5: dil>1 (MaxPool) spreads the kernel taps to padded position
        # o*SW + kw*dil; ceil_mode=1 can push the last window's taps past the padded
        # buffer, so widen the pad buffer by `tail` out-of-range columns (filled -inf
        # for max / 0 for avg) and let those taps read pad values (ignored by max,
        # +0 by avg).  dil=1 / ceil=0 (rank-4 and the pre-existing rank-3 path) give
        # tail=0, so the emitted plan stays byte-identical to before.
        Wp_base = W + pl + pr
        max_tap_w = (OW - 1) * SW + (KW - 1) * dil
        tail = max(0, max_tap_w - (Wp_base - 1))
        padded = (pt or pl or pb or pr) or tail > 0
        if padded:
            Hp, Wp = H + pt + pb, Wp_base + tail
            padbuf = self._scratch("poolpad")
            if mode == "max":
                n_pad = N * Hp * Wp * Cp
                neg = self._materialize_scalar(float("-inf"), n_pad)
                self._copy2d(neg, padbuf, rows=1, copy=int(n_pad),
                             src_row=int(n_pad), dst_row=int(n_pad))
            # place the real input into the padded buffer (zero-init for avg)
            for n in range(N):
                self._copy2d(xr["buf"], padbuf, rows=H, copy=W * Cp,
                             src_row=W * Cp, dst_row=Wp * Cp,
                             src_off=n * H * W * Cp,
                             dst_off=(n * Hp * Wp + pt * Wp + pl) * Cp)
            data_buf = padbuf
            dims = [N, Hp * Wp, Cp]
            Dstride = Wp
        else:
            data_buf = xr["buf"]
            dims = [N, H * W, Cp]
            Dstride = W
        oh_grid = np.arange(OH, dtype=np.int64).reshape(OH, 1)
        ow_grid = np.arange(OW, dtype=np.int64).reshape(1, OW)
        idx_base = (oh_grid * SH) * Dstride + (ow_grid * SW)  # [OH,OW]
        flat_base = idx_base.reshape(-1)
        K = OH * OW
        k_max = _POOL_GATHER_K_MAX
        # Chunk flattened (oh,ow) output positions into bands of <=256 so
        # every gather stays inside the stock ABI quota (32*K <= 8192).
        # Each band produces [N, kb, Cp]; copy2d scatters it into out_buf
        # at spatial offset p0 for every batch (dst row stride = K*Cp).
        for p0 in range(0, K, k_max):
            kb = min(k_max, K - p0)
            slices: List[str] = []
            for kh in range(KH):
                for kw in range(KW):
                    idx = (flat_base[p0:p0 + kb] + kh * Dstride + kw * dil).astype("<i4")
                    b = self._scratch("pl_%s_%d_%d_%d" % (mode, p0, kh, kw))
                    self._emit("gather", [data_buf], b, dtype="f16", dims=dims, axis=1,
                               K=int(kb), idx_hex=idx.tobytes().hex())
                    self.stats["gather_nodes"] += 1
                    slices.append(b)
            n_el = N * kb * Cp
            rop = "tile_max_f16" if mode == "max" else "tile_add_f16"
            cur = self._tree_reduce(rop, slices, n_el, "pool_%s_%d" % (mode, p0))
            if N == 1 and K == kb and p0 == 0:
                if mode == "avg":
                    scale = self._pool_avg_scale_buf(avg_scale_pos, p0, kb, N, Cp, n_el,
                                                     KH, KW)
                    self._emit("tile_mul_f16", [cur, scale], out_buf, len=int(n_el))
                    self.stats["tile_ops"] += 1
                else:
                    # final copy into the declared out buffer name
                    self._copy2d(cur, out_buf, rows=1, copy=int(n_el),
                                 src_row=int(n_el), dst_row=int(n_el))
            else:
                if mode == "avg":
                    scale = self._pool_avg_scale_buf(avg_scale_pos, p0, kb, N, Cp, n_el,
                                                     KH, KW)
                    b_out = self._scratch("pl_avg_%d" % p0)
                    self._emit("tile_mul_f16", [cur, scale], b_out, len=int(n_el))
                    self.stats["tile_ops"] += 1
                    cur = b_out
                self._copy2d(cur, out_buf, rows=N, copy=kb * Cp, src_row=kb * Cp,
                             dst_row=K * Cp, src_off=0, dst_off=p0 * Cp)
        self.stats["pool_fallback"] += 1

    def _pool_avg_scale_buf(self, avg_scale_pos: Optional[np.ndarray], p0: int, kb: int,
                            N: int, Cp: int, n_el: int, KH: int,
                            KW: int) -> str:
        """f16 scale buffer [N, kb, Cp] for an avg-pool band.

        ``avg_scale_pos`` (length OH*OW, f16, row-major over (oh, ow)) carries
        per-position reciprocals of the valid window count for
        count_include_pad=0 with non-zero pads; None means every window uses
        the dense divisor 1/(KH*KW) (count_include_pad=1 or no padding).
        """
        if avg_scale_pos is None:
            return self._materialize_scalar(1.0 / float(KH * KW), n_el)
        sp16 = np.asarray(avg_scale_pos[p0:p0 + kb], dtype=np.float16).reshape(-1)
        row = np.repeat(sp16, Cp)                 # [kb*Cp]
        full = np.tile(row, N) if N > 1 else row  # [N, kb, Cp]
        full = np.ascontiguousarray(full, dtype=F16)
        if full.size != n_el:
            raise _err("E_LOWERING", "avg-pool scale mask size %d != %d"
                       % (full.size, n_el))
        key = ("pool_avg_mask", full.tobytes().hex())
        if key in self.bcast_cache:
            return self.bcast_cache[key]
        if not np.any(full):
            out = self._zero_buf(2 * n_el)
        else:
            out = self._hex_buf(full.tobytes(), "pa")
        self.bcast_cache[key] = out
        return out

    # ------------------------------------------------------------------ conv
    @staticmethod
    def _stock_conv_fits(H: int, W: int, C: int, OC: int, KH: int, KW: int, pad: int) -> bool:
        if H + 2 * pad - KH + 1 <= 0 or W + 2 * pad - KW + 1 <= 0:
            return False
        OH = H + 2 * pad - KH + 1
        OW = W + 2 * pad - KW + 1
        p5 = (H + 2 * pad) * C * _align(W + 2 * pad, 16) * 2
        p6 = OH * _align(OW * OC * 2, 512)
        # kc-model device probes 2026-12-21 (notes/xmnpu-m1-report.md §8.1):
        # stock convSplitHW needs p5+p6+p7 < 0x80000 where p7 = weight buffer
        # OC*K'*2 (K'=KH*KW*C for f16 C/OC%16==0, else align(KH*KW*C,32)).
        # p5+p6 alone < 0x80000 still corrupted valid rows 0..1 of an H=13 band.
        kprime = KH * KW * C if (C % 16 == 0 and OC % 16 == 0) else _align(KH * KW * C, 32)
        p7 = OC * kprime * 2
        return p5 + p6 + p7 < 0x80000

    @staticmethod
    def _conv_width_pad_delta(OW: int, KH: int, KW: int) -> int:
        """Right-pad width needed to avoid the stock convSplitHW geometry bug.

        Device probes (notes/xmnpu-conv-geometry.md, task-54) and resnet18_v2
        dump C (2026-12-21 22:30, stage2_conv2 K=1 stride2 C64->OC128 W=56):
        f16 stock convSplitHW corrupts output tiles whenever OW>16 and
        OW%16!=0; K==1 is affected too (earlier K==1 probes only had
        OC<=64).  K==1 with small OW is also unsafe at large OC: resnet18_v2
        stage4_conv2 (1x1, W=14, OC=512, dump D 2026-12-21 23:05) and
        squeezenet11 conv25 (1x1, W=13, OC=1000); single-node probes show
        W=14 H>=11 OC>=384 fails while W=16 aligned passes.  K>=2 small
        widths are unsafe too: squeezenet11 conv21/conv24 (3x3 pad1,
        H=13 W=13 C64 OC256, unpadded) dumped Inf/NaN on device (dump T
        2026-12-22 00:09) and single-node probe G2 failed 36.2% while
        width-padded G3/G4 passed exact; C48/OC192 (G1) and C64/OC64 (G5)
        happened to pass, so the small-width exemption is not a safe
        predicate.  So pad every square conv with OW%16!=0 to align16(OW)
        and slice the logical OW columns back.  Right zero padding does not
        change outputs 0..OW-1.  Only square stock convs (KH==KW) are
        handled here; non-square goes through convgen.
        """
        if KH != KW or KH < 1:
            return 0
        if OW % 16 == 0:
            return 0
        return (-int(OW)) % 16

    def _emit_stock_conv(self, x_buf: str, w16: np.ndarray, H: int, W: int, Cp: int,
                         OCp: int, KH: int, KW: int, pad: int, out_buf: str) -> None:
        if KH != KW:
            # Stock convSplitHW kernel is square-only; 1D/non-square goes through convgen.
            raise _NeedConvGen()
        if Cp % 16 or OCp % 16:
            raise _NeedConvGen()
        if not self._stock_conv_fits(H, W, Cp, OCp, KH, KW, pad):
            raise _NeedConvGen()
        # w_hex is the *logical* f16 row-major weight [OC,KH,KW,C]; the legacy
        # compile_graph applies _conv_pack_weights to it.
        w = np.ascontiguousarray(w16.astype(np.float16).reshape(OCp, KH, KW, Cp))
        packed = w.tobytes()
        self._emit("conv", [x_buf], out_buf, dtype="f16", H=int(H), W=int(W), C=int(Cp),
                   OC=int(OCp), KH=int(KH), KW=int(KW), pad=int(pad),
                   w_hex=packed.hex(), per_tensor=True)
        self.stats["conv_stock"] += 1

    def _emit_gemm_stock_conv(self, x_buf: str, w16: np.ndarray, H: int, W: int,
                              Cp: int, OCp: int, KH: int, KW: int,
                              out_buf: str, tag: str) -> None:
        """Emit a stock Route-A GEMM conv, width-padding when the bundle
        geometry guard would reject it (Q61).

        Route A GEMM lowers to a stock convSplitHW whose full-resolution output
        width is OW=1 (rank-2/batch: W=1,KW=1; flatten: W=pW,KW=pW).  For OC>64
        ``check_convsplit_geometry`` rejects OW%16!=0 (task-65/67/69), so bundle
        export fails E_CONV_GEOMETRY -> E_BUNDLE (Q60 audit).  OC<=64 is the
        device-verified safe class for K=1 at any width (task-54), so those stay
        byte-identical (W=1, no padding).  For OC>64 apply the same right-zero
        width-pad workaround ``_emit_conv_image`` uses: pad input width to
        align16(OW), run the stock kernel on the physical width, slice the
        logical OW columns back.  KW=1 reads only real input column 0 (flatten
        column 0 reads only real columns), so the sliced output is numerically
        identical.  GEMM convs use pad=0.  If the padded geometry exceeds stock
        smem, or the kernel is non-square, raise _NeedConvGen so the caller falls
        back to xmnpu_convgen.lower_gemm (W=16 padding / OC chunking).
        """
        OW = W - KW + 1  # pad=0, stride=1
        if OCp <= 64 or OW % 16 == 0:
            # OC<=64 device-verified safe for K=1 (task-54); already-aligned OW.
            self._emit_stock_conv(x_buf, w16, H, W, Cp, OCp, KH, KW, 0, out_buf)
            return
        if KH != KW:
            # Non-square kernel: guard rejects regardless of width; convgen.
            raise _NeedConvGen()
        delta = (-int(OW)) % 16  # right-pad to align16(OW)
        W2 = W + delta
        OW2 = OW + delta  # == align16(OW); 16 for GEMM OW=1
        if not self._stock_conv_fits(H, W2, Cp, OCp, KH, KW, 0):
            raise _NeedConvGen()  # padded geometry overflows smem -> convgen
        pad_x = self._scratch("cwidth_%s" % tag)
        # right delta*Cp elements per row stay zero (scratch is zero-init by GC)
        self._copy2d(x_buf, pad_x, rows=H, copy=W * Cp,
                     src_row=W * Cp, dst_row=W2 * Cp)
        phys_out = self._scratch("convphys_%s" % tag)
        self._emit_stock_conv(pad_x, w16, H, W2, Cp, OCp, KH, KW, 0, phys_out)
        OH = H - KH + 1
        self._copy2d(phys_out, out_buf, rows=OH, copy=OW * OCp,
                     src_row=OW2 * OCp, dst_row=OW * OCp)
        self.stats["conv_width_pad"] += 1
        self.notes.append(
            "GEMM conv: width-padded W=%d->%d (OW=%d->%d) and sliced to logical OW "
            "to satisfy stock convSplitHW geometry guard (OC=%d>64)" %
            (W, W2, OW, OW2, OCp))

    def _conv_weights(self, idx: int):
        """Return folded f32 dense weights [OC,KH,KW,Cin], bias [OC] and attrs."""
        nd = self.graph.nodes[idx]
        out = nd.outputs[0]
        label = nd.name or out
        is_ct = nd.op == "ConvTranspose"
        opn = "ConvTranspose" if is_ct else "Conv"
        hint = _CONVTRANSPOSE_HINT if is_ct else None
        out_shape = self._shape_of(out)
        OC = int(out_shape[1])
        x_name = nd.inputs[0]
        xs = self._shape_of(x_name)
        if len(xs) not in (3, 4):
            raise _err("E_LOWERING", "%s %r: input %r rank=%d unsupported (requires rank-3 NCL or rank-4 NCHW)"
                       % (opn, label, x_name, len(xs)), node=label, op=nd.op, hint=hint)
        rank1d = len(xs) == 3
        Cin = int(xs[1])
        a = nd.attrs
        w_shape = ()
        if is_ct:
            wv = self.graph.values[nd.inputs[1]]
            w_shape = tuple(int(d) for d in wv.shape)
            if len(w_shape) not in (3, 4):
                raise _err("E_LOWERING",
                           "ConvTranspose %r: weight %r rank=%d unsupported (requires rank-3 [Cin, OC/group, K] or rank-4 [Cin, OC/group, KH, KW])"
                           % (label, nd.inputs[1], len(w_shape)), node=label, op=nd.op, hint=hint)
            if rank1d != (len(w_shape) == 3):
                raise _err("E_SHAPE_INFER",
                           "ConvTranspose %r: input rank %d does not match weight rank %d"
                           % (label, len(xs), len(w_shape)), node=label, op=nd.op, hint=hint)
            ap = str(a.get("auto_pad", "NOTSET") or "NOTSET")
            if ap not in ("NOTSET",):
                raise _err("E_LOWERING", "ConvTranspose %r: auto_pad=%r unsupported (only NOTSET)"
                           % (label, ap), node=label, op=nd.op, hint=hint)
            st = [int(s) for s in a.get("strides", [1] * (1 if rank1d else 2))]
            dl_ct = [int(d) for d in a.get("dilations", [1] * (1 if rank1d else 2))]
            opad = [int(p) for p in a.get("output_padding", [0] * (1 if rank1d else 2))]
            pads_ct = [int(p) for p in a.get("pads", [0] * (2 if rank1d else 4))]
            if rank1d:
                if len(st) != 1 or any(s < 1 for s in st):
                    raise _err("E_LOWERING", "ConvTranspose %r: strides=%r unsupported (need one integer >= 1)"
                               % (label, st), node=label, op=nd.op, hint=hint)
                if len(dl_ct) != 1 or any(d < 1 for d in dl_ct):
                    raise _err("E_LOWERING", "ConvTranspose %r: dilations=%r unsupported (need one integer >= 1)"
                               % (label, dl_ct), node=label, op=nd.op, hint=hint)
                if len(opad) != 1 or any(p < 0 for p in opad):
                    raise _err("E_LOWERING", "ConvTranspose %r: output_padding=%r unsupported (need one non-negative integer)"
                               % (label, opad), node=label, op=nd.op, hint=hint)
                lim = max(st[0], dl_ct[0])
                if opad[0] >= lim:
                    raise _err("E_LOWERING",
                               "ConvTranspose %r: output_padding[0]=%d must be < max(stride,dilation)=%d"
                               % (label, opad[0], lim), node=label, op=nd.op, hint=hint)
                if len(pads_ct) != 2 or any(p < 0 for p in pads_ct):
                    raise _err("E_LOWERING", "ConvTranspose %r: pads=%r unsupported (need two non-negative integers)"
                               % (label, pads_ct), node=label, op=nd.op, hint=hint)
            else:
                if len(st) != 2 or any(s < 1 for s in st):
                    raise _err("E_LOWERING", "ConvTranspose %r: strides=%r unsupported (need two integers >= 1)"
                               % (label, st), node=label, op=nd.op, hint=hint)
                if len(dl_ct) != 2 or any(d < 1 for d in dl_ct):
                    raise _err("E_LOWERING", "ConvTranspose %r: dilations=%r unsupported (need two integers >= 1)"
                               % (label, dl_ct), node=label, op=nd.op, hint=hint)
                if len(opad) != 2 or any(p < 0 for p in opad):
                    raise _err("E_LOWERING", "ConvTranspose %r: output_padding=%r unsupported (need two non-negative integers)"
                               % (label, opad), node=label, op=nd.op, hint=hint)
                for i in range(2):
                    lim = max(st[i], dl_ct[i])
                    if opad[i] >= lim:
                        raise _err("E_LOWERING",
                                   "ConvTranspose %r: output_padding[%d]=%d must be < max(stride,dilation)=%d"
                                   % (label, i, opad[i], lim), node=label, op=nd.op, hint=hint)
                if len(pads_ct) != 4 or any(p < 0 for p in pads_ct):
                    raise _err("E_LOWERING", "ConvTranspose %r: pads=%r unsupported (need four non-negative integers)"
                               % (label, pads_ct), node=label, op=nd.op, hint=hint)
        K = list(a.get("kernel_shape", []))
        if not K:
            wv = self.graph.values[nd.inputs[1]]
            wsp = tuple(int(d) for d in wv.shape)
            K = [int(d) for d in wsp[2:]]
        if rank1d:
            if len(K) != 1:
                raise _err("E_SHAPE_INFER", "%s %r: kernel_shape=%r must have 1 spatial dim for rank-3 input"
                           % (opn, label, K), node=label, op=nd.op, hint=hint)
            KH, KW = 1, int(K[0])
        else:
            if len(K) != 2:
                raise _err("E_SHAPE_INFER", "%s %r: kernel_shape=%r must have 2 spatial dims for rank-4 input"
                           % (opn, label, K), node=label, op=nd.op, hint=hint)
            KH, KW = int(K[0]), int(K[1])
        if is_ct:
            want_sp = (int(w_shape[2]),) if rank1d else (int(w_shape[2]), int(w_shape[3]))
            got_k = (KW,) if rank1d else (KH, KW)
            if got_k != want_sp:
                raise _err("E_SHAPE_INFER", "ConvTranspose %r: kernel_shape=%r != weight spatial dims %r"
                           % (label, K, list(want_sp)), node=label, op=nd.op, hint=hint)
        G = int(a.get("group", 1))
        if G <= 0 or Cin % G or OC % G:
            raise _err("E_SHAPE_INFER", "%s %r: group=%d incompatible with C=%d OC=%d"
                       % (opn, label, G, Cin, OC), node=label, op=nd.op, hint=hint)
        ICg = Cin // G
        OCg = OC // G
        if not self._is_const(nd.inputs[1]):
            raise _err("E_LOWERING", "%s %r: weights must be a constant initializer (dynamic weights unsupported)"
                       % (opn, label), node=label, op=nd.op, hint=hint)
        expected_w = (Cin, OCg, KW) if (is_ct and rank1d) else ((Cin, OCg, KH, KW) if is_ct else ((OC, ICg, KW) if rank1d else (OC, ICg, KH, KW)))
        w_raw = self._const_array(nd.inputs[1]).astype(np.float32)
        if is_ct and tuple(int(d) for d in w_shape) != expected_w:
            raise _err("E_SHAPE_INFER",
                       "ConvTranspose %r: weight shape %r != %r"
                       % (label, list(w_shape), list(expected_w)), node=label, op=nd.op, hint=hint)
        if w_raw.size != OC * ICg * KH * KW:
            raise _err("E_SHAPE_INFER",
                       "%s %r: weight size %d != OC*IC/G*KH*KW=%d (shape %r)"
                       % (opn, label, w_raw.size, OC * ICg * KH * KW, list(w_raw.shape)),
                       node=label, op=nd.op, hint=hint)
        if is_ct:
            if rank1d:
                eff_kw = (KW - 1) * int(dl_ct[0]) + 1
                equiv_pads = [0, eff_kw - 1 - pads_ct[0], 0, eff_kw - 1 - pads_ct[1] + opad[0]]
            else:
                eff_kh = (KH - 1) * int(dl_ct[0]) + 1
                eff_kw = (KW - 1) * int(dl_ct[1]) + 1
                equiv_pads = [eff_kh - 1 - pads_ct[0],
                              eff_kw - 1 - pads_ct[1],
                              eff_kh - 1 - pads_ct[2] + opad[0],
                              eff_kw - 1 - pads_ct[3] + opad[1]]
            if any(p < 0 for p in equiv_pads):
                raise _err("E_LOWERING",
                           "ConvTranspose %r: pads/output_padding yields negative equivalent Conv pads %r (unsupported)"
                           % (label, equiv_pads), node=label, op=nd.op, hint=hint)
            # ONNX ConvTranspose weight is [Cin, OC/G, K...] -> Conv [OC, Cin/G, K...], flip spatial axes.
            if rank1d:
                w5 = w_raw.reshape(G, ICg, OCg, KW)
                w = np.ascontiguousarray(w5.transpose(0, 2, 1, 3)[:, :, :, ::-1].reshape(OC, ICg, 1, KW))
            else:
                w5 = w_raw.reshape(G, ICg, OCg, KH, KW)
                w = np.ascontiguousarray(
                    w5.transpose(0, 2, 1, 3, 4)[:, :, :, ::-1, ::-1].reshape(OC, ICg, KH, KW))
            a = dict(a)
            a["pads"] = equiv_pads
            a["strides"] = [1, 1]
            a["dilations"] = ([1, int(dl_ct[0])] if rank1d else [int(dl_ct[0]), int(dl_ct[1])])
            a["output_padding"] = [0, 0]
            a["_ct_stride"] = ([1, int(st[0])] if rank1d else [int(st[0]), int(st[1])])
            a["_ct_output_padding"] = ([0, int(opad[0])] if rank1d else [int(opad[0]), int(opad[1])])
            a["auto_pad"] = "NOTSET"
        else:
            # ONNX weight is [OC, IC/G, KH, KW] or [OC, IC/G, KW] for Conv1d.
            w = w_raw.reshape(OC, ICg, KH, KW) if not rank1d else w_raw.reshape(OC, ICg, 1, KW)
        if len(nd.inputs) > 2 and nd.inputs[2]:
            if not self._is_const(nd.inputs[2]):
                raise _err("E_LOWERING", "%s %r: bias must be constant" % (opn, label),
                           node=label, op=nd.op, hint=hint)
            bias = self._const_array(nd.inputs[2]).astype(np.float32).reshape(-1)
            if bias.size != OC:
                raise _err("E_SHAPE_INFER", "%s %r: bias length %d != OC=%d"
                           % (opn, label, bias.size, OC), node=label, op=nd.op, hint=hint)
            bias = bias.copy()
        else:
            bias = np.zeros(OC, dtype=np.float32)
        pre = self.conv_pre_bn.get(idx)
        if pre is not None:
            sc = pre["scale"].reshape(-1)
            sh = pre["shift"].reshape(-1)
            if sc.size != Cin or sh.size != Cin:
                raise _err("E_SHAPE_INFER",
                           "Conv %r pre-BN fold: BN scale/shift length %d/%d != conv input C=%d"
                           % (nd.name or out, sc.size, sh.size, Cin), node=nd.name or out, op=nd.op)
            # W'[oc,icg,kh,kw] = W * sc[g*ICg+icg]
            sc_g = sc.reshape(G, ICg)
            w5 = w.reshape(G, OCg, ICg, KH, KW)
            w5 *= sc_g[:, None, :, None, None]
            w = w5.reshape(OC, ICg, KH, KW)
            # bias' = bias + sum_{icg,kh,kw} W_orig * sh[g*ICg+icg]
            # use original W (before scaling) for the shift contribution
            w_orig = w_raw.reshape(G, OCg, ICg, KH, KW)
            sh_g = sh.reshape(G, ICg)
            contrib = np.einsum("ogijk,oi->og", w_orig, sh_g).reshape(OC)
            bias = bias + contrib
        post = self.conv_post_bn.get(idx)
        if post is not None:
            scp = post["scale"].reshape(-1)
            shp = post["shift"].reshape(-1)
            if scp.size != OC or shp.size != OC:
                raise _err("E_SHAPE_INFER",
                           "Conv %r post-BN fold: BN scale/shift length %d/%d != conv OC=%d"
                           % (nd.name or out, scp.size, shp.size, OC), node=nd.name or out, op=nd.op)
            w = w * scp.reshape(OC, 1, 1, 1)
            bias = bias * scp + shp
        return w, bias, a, Cin, OC, KH, KW, G, ICg

    def _dense_conv_weights(self, w: np.ndarray, bias: np.ndarray, Cin: int, OC: int,
                            KH: int, KW: int, G: int, ICg: int):
        Cp = _align(Cin)
        OCp = _align(OC)
        Wd = np.zeros((OCp, KH, KW, Cp), dtype=np.float32)
        bp = np.zeros(OCp, dtype=np.float32)
        bp[:OC] = bias
        if G == 1:
            Wd[:OC, :, :, :Cin] = w.transpose(0, 2, 3, 1)
        else:
            OCg = OC // G
            wg = w.reshape(G, OCg, ICg, KH, KW)
            for g in range(G):
                o0 = g * OCg
                c0 = g * ICg
                Wd[o0:o0 + OCg, :, :, c0:c0 + ICg] = wg[g].transpose(0, 2, 3, 1)
        return Wd, bp, Cp, OCp

    def _lower_conv(self, idx: int, node: Node) -> None:
        out = node.outputs[0]
        out_shape = self._shape_of(out)
        is_ct = node.op == "ConvTranspose"
        label = node.name or out
        rank1d = len(out_shape) == 3
        if is_ct and len(out_shape) != 4:
            # Stage B: rank-3 ConvTranspose1d (NCL) is supported for N>=1 by lifting
            # H=1 into the existing 2-D CT path (zero-insertion + equivalent Conv);
            # the stride zero-insertion and the conv loop below are both per-batch,
            # so N>1 reuses the proven per-batch decomposition.  rank>3 fails closed
            # (no silent wrong numerics).
            if len(out_shape) != 3:
                raise _err("E_LOWERING", "ConvTranspose %r: output rank=%d unsupported (requires rank-4 NCHW or rank-3 NCL)"
                           % (label, len(out_shape)), node=label, op=node.op, hint=_CONVTRANSPOSE_HINT)
        if (not is_ct) and len(out_shape) not in (3, 4):
            raise _err("E_LOWERING", "Conv %r: output rank=%d unsupported" % (node.name or out, len(out_shape)),
                       node=node.name or out, op=node.op)
        if rank1d:
            N, OC, OL = out_shape
            OH, OW = 1, int(OL)
        else:
            N, OC, OH, OW = out_shape
        # N>1: rank-3 Conv1d and rank-3 ConvTranspose1d (lifted H=1, W=L
        # geometry), rank-4 Conv2D and rank-4 ConvTranspose all fall through to
        # the per-batch decomposition below (the ConvTranspose stride
        # zero-insertion is per-batch as well, so each sample is upsampled
        # independently).
        pre = self.conv_pre_bn.get(idx)
        x_val = pre["input"] if pre is not None else node.inputs[0]
        xr = self._ensure_ready(x_val)
        xin = self._shape_of(self._resolve(x_val))
        if xr["rank"] != 4:
            if is_ct:
                raise _err("E_LOWERING",
                           "ConvTranspose %r: input %r must be rank-4 (rank-4 NCHW for 2-D CT; rank-3 NCL lifted to "
                           "[N,C,1,L] physical [N,1,L,Cp] for 1-D CT)"
                           % (label, x_val),
                           node=label, op=node.op, hint=_CONVTRANSPOSE_HINT)
            if rank1d:
                raise _err("E_LOWERING",
                           "Conv %r: input %r must be a lifted NCL Conv1d buffer (rank-4 [N,C,1,L], physical NHWC [N,1,L,Cp])"
                           % (node.name or out, x_val), node=node.name or out, op=node.op)
            raise _err("E_LOWERING", "Conv %r: input %r must be rank-4 NCHW"
                       % (node.name or out, x_val),
                       node=node.name or out, op=node.op)
        if rank1d:
            # Lift Conv1d NCL [N,C,L] to NCHW [N,C,1,L] physical NHWC [N,1,L,Cp].
            if len(xin) == 3:
                if xr.get("ncl1d") and xr["H"] == 1 and xr["W"] == int(xin[2]) and xr["C"] == int(xin[1]):
                    xin = (int(xin[0]), int(xin[1]), 1, int(xin[2]))
                else:
                    raise _err("E_LOWERING",
                               "Conv %r: rank-3 input %r is not a lifted NCL Conv1d buffer"
                               % (node.name or out, x_val), node=node.name or out, op=node.op,
                               hint="Conv1d lowering expects NCL input [N,C,L] lowered to [N,C,1,L] physical buffer")
            elif len(xin) != 4 or int(xin[2]) != 1:
                raise _err("E_LOWERING",
                           "Conv %r: rank-3 Conv1d requires input lifted to [N,C,1,L], got %r"
                           % (node.name or out, list(xin)), node=node.name or out, op=node.op)
        w, bias, a, Cin2, OC2, KH, KW, G, ICg = self._conv_weights(idx)
        if is_ct:
            ct_stride = a.get("_ct_stride", [1, 1])
            sh0, sw0 = int(ct_stride[0]), int(ct_stride[1])
            if sh0 != 1 or sw0 != 1:
                # Materialise the ConvTranspose stride by inserting (stride-1) zeros
                # between input rows/columns, then run the equivalent Conv with
                # stride=1.  This is exact for integer strides >= 1.  Per batch:
                # each sample is upsampled independently into its own slice of the
                # [N,Hs,Ws,Cp] buffer (for N=1 the offsets are 0, so this is
                # byte-identical to the single-image path).
                H0 = int(xin[2]); W0 = int(xin[3])
                Cp0 = int(xr["Cp"])
                Hs = (H0 - 1) * sh0 + 1
                Ws = (W0 - 1) * sw0 + 1
                vbuf = self._zero_buf(2 * N * Hs * W0 * Cp0)
                for n in range(N):
                    self._copy2d(xr["buf"], vbuf, rows=H0, copy=W0 * Cp0,
                                 src_row=W0 * Cp0, dst_row=sh0 * W0 * Cp0,
                                 src_off=n * H0 * W0 * Cp0, dst_off=n * Hs * W0 * Cp0)
                if sw0 == 1:
                    up_buf = vbuf
                    Wfinal = W0
                else:
                    up_buf = self._zero_buf(2 * N * Hs * Ws * Cp0)
                    for n in range(N):
                        for c in range(W0):
                            self._copy2d(vbuf, up_buf, rows=Hs, copy=Cp0,
                                         src_row=W0 * Cp0, dst_row=Ws * Cp0,
                                         src_off=n * Hs * W0 * Cp0 + c * Cp0,
                                         dst_off=n * Hs * Ws * Cp0 + c * sw0 * Cp0)
                    Wfinal = Ws
                xr = {"buf": up_buf, "rank": 4, "N": N, "H": Hs, "W": Wfinal,
                      "C": int(xin[1]), "Cp": Cp0,
                      "logical_shape": (N, int(xin[1]), Hs, Wfinal)}
                if rank1d:
                    xr["ncl1d"] = True
                    xr["ncl_logical_shape"] = (N, int(xin[1]), Wfinal)
                xin = (xin[0], xin[1], Hs, Wfinal)
        H, W = int(xin[2]), int(xin[3])
        Cin = int(xin[1])
        if xr["H"] != H or xr["W"] != W or xr["C"] != Cin:
            raise _err("E_SHAPE_INFER", "Conv %r: input buffer phys [%d,%d,%d] != logical [%d,%d,%d]"
                       % (node.name or out, xr["H"], xr["W"], xr["C"], H, W, Cin), node=node.name or out, op=node.op)
        if Cin2 != Cin or OC2 != OC:
            raise _err("E_SHAPE_INFER", "Conv %r: folded dims mismatch" % (node.name or out,),
                       node=node.name or out, op=node.op)
        ap = str(a.get("auto_pad", "NOTSET"))
        if ap not in ("NOTSET", ""):
            raise _err("E_LOWERING", "Conv %r: auto_pad=%r unsupported" % (node.name or out, ap),
                       node=node.name or out, op=node.op)
        pads = list(a.get("pads", [0, 0, 0, 0]))
        if rank1d:
            # ONNX Conv1d pads: [begin, end] over L axis -> lifted [pt,pl,pb,pr]=[0,begin,0,end].
            if len(pads) == 2:
                pads = [0, int(pads[0]), 0, int(pads[1])]
            elif len(pads) == 4:
                pass
            else:
                raise _err("E_LOWERING", "Conv %r: 1-D pads=%r must have 2 entries" % (node.name or out, pads),
                           node=node.name or out, op=node.op)
        else:
            if len(pads) == 2:
                pads = [pads[0], pads[1], pads[0], pads[1]]
            if len(pads) != 4:
                raise _err("E_LOWERING", "Conv %r: pads=%r must have 4 entries" % (node.name or out, pads),
                           node=node.name or out, op=node.op)
        pt, pl, pb, pr = [int(x) for x in pads]
        S = list(a.get("strides", [1] * (1 if rank1d else 2)))
        if rank1d:
            SH, SW = (1, int(S[0])) if len(S) == 1 else (1, int(S[-1]))
        else:
            SH, SW = (int(S[0]), int(S[1])) if len(S) == 2 else (1, 1)
        Dl = list(a.get("dilations", [1] * (1 if rank1d else 2)))
        if rank1d:
            DH, DW = (1, int(Dl[0])) if len(Dl) == 1 else (1, int(Dl[-1]))
        else:
            DH, DW = (int(Dl[0]), int(Dl[1])) if len(Dl) == 2 else (1, 1)
        if pt == pb and pl == pr:
            pad = pt
            sym_pad = True
        else:
            pad = 0
            sym_pad = False
        # verify inferred output spatial dims
        eff_kh = DH * (KH - 1) + 1
        eff_kw = DW * (KW - 1) + 1
        oh = (H + pt + pb - eff_kh) // SH + 1
        ow = (W + pl + pr - eff_kw) // SW + 1
        if (oh, ow) != (OH, OW):
            raise _err("E_SHAPE_INFER",
                       "Conv %r: inferred output spatial (%d,%d) != output shape (%d,%d)"
                       % (node.name or out, oh, ow, OH, OW), node=node.name or out, op=node.op)
        Wd, bp, Cp, OCp = self._dense_conv_weights(w, bias, Cin, OC, KH, KW, G, ICg)
        if Cp != xr["Cp"]:
            # input physical channel width must match padded weights
            raise _err("E_LOWERING", "Conv %r: input physical Cp=%d != weight Cp=%d"
                       % (node.name or out, xr["Cp"], Cp), node=node.name or out, op=node.op)
        out_buf = self._out_buf(out)
        conv_out = out_buf
        bias_any = bool(np.any(bp.astype(F16)))
        if bias_any:
            conv_out = self._scratch("conv_%s" % _sanitize(out))
        w16 = Wd.astype(F16)
        name = node.name or out
        if N == 1:
            self._emit_conv_image(xr["buf"], conv_out, H, W, Cp, OCp, KH, KW, pad,
                                  SH, SW, DH, DW, pt, pl, pb, pr, G, w16, w, Cin, OC,
                                  OH, OW, sym_pad, _sanitize(out), name, node.op, N)
            if bias_any:
                self._bias_broadcast(conv_out, bp, OH * OW, OCp, out_buf, _sanitize(out))
        else:
            # N>1: per-batch decomposition (Conv and ConvTranspose; the CT stride
            # zero-insertion above is per-batch too).  Each batch is a standard
            # single-image conv plan op; batch slices are extracted/assembled with
            # offset copy2d — no ABI/runner/kernel change.
            conv_all = out_buf
            if bias_any:
                conv_all = self._scratch("convall_%s" % _sanitize(out))
            for n in range(N):
                btag = "%s_%d" % (_sanitize(out), n)
                xin_buf = self._scratch("xinb_%s" % btag)
                self._copy2d(xr["buf"], xin_buf, rows=H, copy=W * Cp,
                             src_row=W * Cp, dst_row=W * Cp,
                             src_off=n * H * W * Cp, dst_off=0)
                bout_buf = self._scratch("bout_%s" % btag)
                self._emit_conv_image(xin_buf, bout_buf, H, W, Cp, OCp, KH, KW, pad,
                                      SH, SW, DH, DW, pt, pl, pb, pr, G, w16, w, Cin, OC,
                                      OH, OW, sym_pad, btag, "%s[%d]" % (name, n), node.op, N)
                self._copy2d(bout_buf, conv_all, rows=OH, copy=OW * OCp,
                             src_row=OW * OCp, dst_row=OW * OCp,
                             src_off=0, dst_off=n * OH * OW * OCp)
            if bias_any:
                self._bias_broadcast(conv_all, bp, N * OH * OW, OCp, out_buf, _sanitize(out))
        if rank1d:
            # Conv1d NCL [N,OC,L] stored as lifted NHWC physical [N,1,L,OCp].
            self.ready[out] = {"buf": out_buf, "rank": 4, "N": N, "H": 1, "W": OW,
                               "C": OC, "Cp": OCp,
                               "logical_shape": (N, OC, 1, OW),
                               "ncl1d": True, "ncl_logical_shape": (N, OC, OW)}
        else:
            self.ready[out] = {"buf": out_buf, "rank": 4, "N": N, "H": OH, "W": OW,
                               "C": OC, "Cp": OCp, "logical_shape": out_shape}

    def _emit_conv_image(self, x_buf: str, conv_out: str, H: int, W: int, Cp: int,
                         OCp: int, KH: int, KW: int, pad: int,
                         SH: int, SW: int, DH: int, DW: int,
                         pt: int, pl: int, pb: int, pr: int, G: int,
                         w16, w: np.ndarray, Cin: int, OC: int,
                         OH: int, OW: int, sym_pad: bool, tag: str, name: str,
                         op: str, N: int) -> None:
        """Emit a single-image conv into conv_out ([OH,OW,OCp] physical NHWC).

        Extracted verbatim from _lower_conv so N>1 (Stage B) can reuse it per
        batch.  x_buf is the single-image input [H,W,Cp]; conv_out receives the
        conv result (bias added separately by the caller).  tag is the scratch
        name base, name/op are diagnostic labels, N is the batch count (only in
        the no-convgen diagnostic).
        """
        mode = None
        if SH == 1 and SW == 1 and DH == 1 and DW == 1 and sym_pad:
            # task-54 workaround: stock convSplitHW miscomputes f16 convs
            # whose output width is not 16-aligned (K>=1; squeezenet11
            # conv21/24 K=3 H13 W13 OC256 probe G2 failed unpadded, while
            # K1 and >16 widths failed earlier).  Pad the
            # input on the right to make OW'=align16(OW), run the stock kernel
            # on the physical width, then slice logical columns into conv_out.
            delta = (self._conv_width_pad_delta(OW, KH, KW)
                     if (Cp % 16 == 0 and OCp % 16 == 0) else 0)
            if delta:
                W2 = W + delta
                OW2 = OW + delta
                can_direct = self._stock_conv_fits(H, W2, Cp, OCp, KH, KW, pad)
                can_row = False
                if not can_direct and OH > 1:
                    for r in range(OH, 0, -1):
                        B = r + 2 * pad if KH == 2 * pad + 1 else r + KH - 1
                        if self._stock_conv_fits(B, W2, Cp, OCp, KH, KW, pad):
                            n_bands = (OH + r - 1) // r
                            # mirror _row_split_conv's re-embedded weight volume guard
                            can_row = (n_bands * w16.size * 2 * 2 <= 40 * 1024 * 1024)
                            break
                if can_direct or can_row:
                    pad_x = self._scratch("cwidth_%s" % tag)
                    # right delta*Cp elements per row stay zero (buffer init zero)
                    self._copy2d(x_buf, pad_x, rows=H, copy=W * Cp,
                                 src_row=W * Cp, dst_row=W2 * Cp)
                    phys_out = self._scratch("convphys_%s" % tag)
                    if can_direct:
                        self._emit_stock_conv(pad_x, w16, H, W2, Cp, OCp, KH, KW, pad, phys_out)
                        mode = "stock"
                    else:
                        out_rows = self._row_split_conv({"buf": pad_x}, w16, H, W2, Cp, OCp,
                                                        KH, KW, pad, OH, OW2, phys_out)
                        if out_rows:
                            mode = "row_split"
                    if mode is not None:
                        self._copy2d(phys_out, conv_out, rows=OH, copy=OW * OCp,
                                     src_row=OW2 * OCp, dst_row=OW * OCp)
                        self.stats["conv_width_pad"] += 1
                        self.notes.append(
                            "Conv %r: width-padded W=%d->%d (OW=%d->%d) and sliced to logical OW "
                            "to avoid stock convSplitHW geometry bug" %
                            (name, W, W2, OW, OW2))
                # if neither padded geometry fits smem, fall through to convgen
                # (never run stock on the known-unsafe unpadded geometry)
            else:
                try:
                    self._emit_stock_conv(x_buf, w16, H, W, Cp, OCp, KH, KW, pad, conv_out)
                    mode = "stock"
                except _NeedConvGen:
                    mode = None
                if mode is None and OH > 1:
                    out_rows = self._row_split_conv({"buf": x_buf}, w16, H, W, Cp, OCp, KH, KW, pad, OH, OW, conv_out)
                    if out_rows:
                        mode = "row_split"
        if mode is None:
            cgen = getattr(CGEN, "lower_conv", None) if CGEN is not None else None
            if callable(cgen):
                # kc-conv API: logical C/OC + physical NHWC padded layouts
                # C_pad/OC_pad; w_np is the folded logical ONNX weight
                # [OC,IC/G,KH,KW] (convgen pads channels/zero-fills itself).
                # OC chunking / row bands for oversized weights are internal to
                # xmnpu_convgen (transparent single call with full OC); bias is
                # added below via _bias_broadcast (emit_bias=False).
                try:
                    cgen(self, out=conv_out, x=x_buf, w_np=np.ascontiguousarray(w),
                         bias_f16=None, H=H, W=W, C=Cin, OC=OC, KH=KH, KW=KW,
                         strides=(SH, SW), dilations=(DH, DW), pads=(pt, pl, pb, pr),
                         group=G, dtype="f16", C_pad=Cp, OC_pad=OCp, emit_bias=False)
                except XmnpuError:
                    raise
                except Exception as exc:
                    dw_chunk_ok = (
                        CGEN is not None
                        and G == Cin == OC
                        and Cin % 16 == 0
                        and KH == KW
                        and Cp == Cin and OCp == OC
                        and isinstance(exc, getattr(CGEN, "ConvGenError", ()))
                    )
                    if not dw_chunk_ok:
                        raise _err("E_LOWERING", "Conv %r: xmnpu_convgen failed: %s" % (name, exc),
                                   node=name, op=op,
                                   hint="see tools/xmnpu_convgen.py (geometry/guard limits)")
                    # efficientnet_lite4 A plan: full-C dense block-diagonal
                    # expansion of a large depthwise conv exceeds 0x80000
                    # smem at even the smallest OC chunk (e.g. C=672 K5 ->
                    # p7=22.6MB).  Emit 16-channel diagonal chunks instead.
                    self._depthwise_conv_fallback(
                        x_buf, conv_out, w, H, W, Cin, KH, KW,
                        (SH, SW), (DH, DW), (pt, pl, pb, pr), Cp, OCp,
                        name)
                    self.notes.append(
                        "Conv %r: depthwise 16-channel chunk fallback (convgen ConvGenError: %s)"
                        % (name, exc))
                mode = "convgen"
                self.stats["conv_convgen"] += 1
                self.notes.append("Conv %r lowered via xmnpu_convgen" % (name))
            else:
                raise _err("E_LOWERING",
                           "Conv %r [N=%d,C=%d,OC=%d,H=%d,W=%d,KH=%d,KW=%d,stride=(%d,%d),dilation=(%d,%d),"
                           "pads=(%d,%d,%d,%d),group=%d] cannot be lowered with stock conv nodes: "
                           "requires xmnpu_convgen (stride/dilation/group/asymmetric pads/oversized f16 smem)"
                           % (name, N, Cin, OC, H, W, KH, KW, SH, SW, DH, DW,
                              pt, pl, pb, pr, G),
                           node=name, op=op,
                           hint="provide tools/xmnpu_convgen.py lower_conv(ctx, ...) or split the layer")

    def _depthwise_conv_fallback(self, x_buf: str, out_buf: str, w: np.ndarray,
                                 H: int, W: int, C: int, KH: int, KW: int,
                                 strides: Tuple[int, int], dilations: Tuple[int, int],
                                 pads: Tuple[int, int, int, int], Cp: int, OCp: int,
                                 label: str) -> None:
        """Depthwise 16-channel chunk fallback when convgen raises ConvGenError.

        Splits a depthwise f16 conv (group==C==OC, C%16==0, KH==KW) into
        16-channel diagonal blocks: each block is a tiny 16x16 dense conv
        emitted with convgen ``conv_f16`` (width-pad / stride / dilation /
        row-split handled internally), then the 16-channel output slices are
        stitched per pixel into ``out_buf``.  Bias is applied by the caller.
        """
        sh, sw = int(strides[0]), int(strides[1])
        dh, dw = int(dilations[0]), int(dilations[1])
        pt, pl, pb, pr = (int(v) for v in pads)
        Cc = 16
        npix = H * W
        kh_eff = (KH - 1) * dh + 1
        kw_eff = (KW - 1) * dw + 1
        n_out = ((H + pt + pb - kh_eff) // sh + 1) * ((W + pl + pr - kw_eff) // sw + 1)
        conv_f16 = getattr(CGEN, "conv_f16", None)
        ctx_emit = getattr(CGEN, "_ctx_emit", None)
        if not callable(conv_f16) or not callable(ctx_emit):
            raise _err("E_LOWERING", "Conv %r: depthwise chunk fallback requires "
                       "xmnpu_convgen.conv_f16/_ctx_emit" % label,
                       node=label, op="Conv",
                       hint="provide tools/xmnpu_convgen.py conv_f16(ctx) or split the layer")
        for c0 in range(0, C, Cc):
            xch = self._scratch("dw_x_%s_%d" % (_sanitize(label), c0))
            ck = self._scratch("dw_o_%s_%d" % (_sanitize(label), c0))
            for p0 in range(0, npix, 60000):
                nr = min(60000, npix - p0)
                self._copy2d(x_buf, xch, rows=nr, copy=Cc, src_row=Cp, dst_row=Cc,
                             src_off=p0 * Cp + c0, dst_off=p0 * Cc)
            wc = np.ascontiguousarray(w[c0:c0 + Cc])
            frag = conv_f16(xch, ck, H, W, Cc, Cc, wc, KH=KH, KW=KW, bias=None,
                            stride=(sh, sw), dilation=(dh, dw),
                            pads=(pt, pl, pb, pr), group=Cc, dtype="f16",
                            weight_layout="oihw", C_pad=Cc, OC_pad=Cc,
                            emit_bias=False)
            ctx_emit(self, frag)
            for p0 in range(0, n_out, 60000):
                nr = min(60000, n_out - p0)
                self._copy2d(ck, out_buf, rows=nr, copy=Cc, src_row=Cc, dst_row=OCp,
                             src_off=p0 * Cc, dst_off=p0 * OCp + c0)

    def _row_split_conv(self, xr: Dict[str, Any], w16: np.ndarray, H: int, W: int, Cp: int,
                        OCp: int, KH: int, KW: int, pad: int, OH: int, OW: int,
                        out_buf: str) -> bool:
        """Fallback for oversized stride-1 symmetric-pad convs: split output rows."""
        if pad < 0 or KH != 2 * pad + 1 or KW != 2 * pad + 1:
            # row split math also works for arbitrary KH/KW with p=pad, but keep general
            pass
        # find largest out_rows whose stock smem fits on a band patch
        best = 0
        for r in range(OH, 0, -1):
            B = r + 2 * pad  # KB: patch rows = out_rows + (KH - 1); assume KH=2p+1
            if KH != 2 * pad + 1:
                B = r + KH - 1
            if self._stock_conv_fits(B, W, Cp, OCp, KH, KW, pad):
                best = r
                break
        if best <= 0:
            return False
        w16s = w16.astype(F16)
        n_bands = (OH + best - 1) // best
        # weight hex is re-embedded per band; guard plan volume
        if n_bands * w16s.size * 2 * 2 > 40 * 1024 * 1024:
            return False
        # make sure final out buffer exists (zero-init via copy2d)
        first_written = False
        r0 = 0
        while r0 < OH:
            r1 = min(OH, r0 + best)
            rows_out = r1 - r0
            B = rows_out + KH - 1
            band = self._scratch("cband_%d" % r0)
            # copy input rows needed by outputs [r0, r1): [r0-pad, r1-1-pad+KH]
            # (rows_out + KH - 1 rows; equals rows_out + 2*pad only when
            #  KH == 2*pad + 1).  K=9 pad=0 needs 8 rows of trailing halo.
            src_lo = max(0, r0 - pad)
            src_hi = min(H, r1 - 1 - pad + KH)
            if src_hi > src_lo:
                s_off = src_lo - (r0 - pad)
                self._copy2d(xr["buf"], band, rows=src_hi - src_lo, copy=W * Cp,
                             src_row=W * Cp, dst_row=W * Cp,
                             src_off=src_lo * W * Cp, dst_off=s_off * W * Cp)
            else:
                # all-zero band: create a zero buffer by a tiny copy2d from source
                self._copy2d(xr["buf"], band, rows=1, copy=W * Cp, src_row=W * Cp, dst_row=W * Cp,
                             src_off=0, dst_off=0)
            chunk = self._scratch("cchunk_%d" % r0)
            try:
                self._emit_stock_conv(band, w16s, B, W, Cp, OCp, KH, KW, pad, chunk)
            except _NeedConvGen:
                return False
            OHb = B + 2 * pad - KH + 1
            # valid output rows are j = pad .. pad+rows_out-1 in conv output
            if pad + rows_out > OHb:
                return False
            row_elems = OW * OCp
            self._copy2d(chunk, out_buf, rows=rows_out, copy=row_elems,
                         src_row=row_elems, dst_row=row_elems,
                         src_off=pad * row_elems, dst_off=r0 * row_elems)
            r0 = r1
        self.stats["conv_row_split"] += 1
        self.notes.append("Conv row-split into %d bands (max %d output rows/band) for stock smem limit"
                          % (n_bands, best))
        return True

    # --------------------------------------------------------------- gemm
    def _lower_gemm(self, idx: int, node: Node) -> None:
        out = node.outputs[0]
        out_shape = self._shape_of(out)
        if self.precision == "f32":
            raise _err(
                "E_DTYPE",
                "%s %r: P1 lowering computes in f16 only; "
                "precision='f32' for a non-quantized MatMul/Gemm would silently fall back to f16 conv"
                % (node.op, node.name or out),
                node=node.name or out,
                op=node.op,
                hint="use precision='f16' (or lowering='p1' with --precision f16); "
                     "a P1 f32 compute path is not implemented yet — use a quantized (QDQ/QLinear*) model for the f32 quant route")

        if len(out_shape) == 3:
            # Batched MatMul: A rank-3 [B,M,K] x B-const rank-2 [K,N] -> [B,M,N].
            self._lower_matmul_batch(node, out, out_shape)
            return
        if len(out_shape) != 2:
            raise _err("E_LOWERING", "%s %r: batched/rank-%d MatMul is not supported in P1 lowering"
                       % (node.op, node.name or out, len(out_shape)), node=node.name or out, op=node.op)
        M, N = int(out_shape[0]), int(out_shape[1])
        a_name = node.inputs[0]
        b_name = node.inputs[1]
        a = self._resolve(a_name)
        if not self._is_const(b_name):
            raise _err("E_LOWERING", "%s %r: B operand must be a constant initializer (dynamic weights unsupported)"
                       % (node.op, node.name or out), node=node.name or out, op=node.op)
        attrs = node.attrs
        alpha = float(attrs.get("alpha", 1.0))
        beta = float(attrs.get("beta", 1.0))
        if node.op == "MatMul":
            alpha = beta = 1.0
            transA = transB = 0
        else:
            # strict boolean-int attrs: only 0/1 accepted (the ONNX importer
            # already rejects other values with E_ATTR_VALUE; this is defence
            # for hand-built graphs -- never silently reinterpret).
            transA = _attr_bool01(attrs, "transA", node, out)
            transB = _attr_bool01(attrs, "transB", node, out)
        # transA=1 (Gemm only; MatMul forces transA=0 above): A is [K,M].
        # Constant A: A^T [M,K] is materialized as a physical NLC rank-2 f16
        # buffer below (unchanged path).  Dynamic A (graph input / upstream op
        # output, logical [K,M] f16 rank-2): the ready rank-2 buffer
        # [N=K, Cp=_align(M)] is transposed at lowering time into the same
        # physical [M, Cp=_align(K)] layout via per-output-row copy2d nodes
        # (existing primitive, no new kernel/ELF/ABI), and the existing
        # rank-2 Gemm GEMM path is reused.  Anything else (non-rank-2,
        # non-f16, view operands) stays fail-closed with structured diagnostics.
        transA_mat = None
        a_raw = None
        dyn_a = False
        if transA:
            if self._is_const(a):
                a_raw = self._const_array(a)
                if a_raw.ndim != 2:
                    raise _err("E_SHAPE_INFER",
                               "%s %r: transA=1 constant A must be rank-2 [K,M], got shape %r"
                               % (node.op, node.name or out, list(a_raw.shape)),
                               node=node.name or out, op=node.op)
            else:
                dyn_a = True
                a_shape = self._shape_of(a)
                if len(a_shape) != 2:
                    raise _err("E_LOWERING",
                               "%s %r: transA=1 dynamic A must be rank-2 [K,M], got shape %r"
                               % (node.op, node.name or out, list(a_shape)),
                               node=node.name or out, op=node.op)
                view_a = self.views.get(a)
                if view_a is not None:
                    raise _err("E_LOWERING",
                               "%s %r: transA=1 dynamic A %r has view kind %r; dynamic transA=1 "
                               "requires a materialized rank-2 [K,M] f16 buffer (graph input or "
                               "upstream op output)"
                               % (node.op, node.name or out, a, view_a.get("kind")),
                               node=node.name or out, op=node.op)
                a_dtype = str(self.graph.values[a].dtype)
                if a_dtype != "f16":
                    raise _err("E_LOWERING",
                               "%s %r: transA=1 dynamic A must be f16 (got dtype %r); supply a "
                               "constant A [K,M] or an f16 dynamic A [K,M]"
                               % (node.op, node.name or out, a_dtype),
                               node=node.name or out, op=node.op)
        B_raw = self._const_array(b_name).astype(np.float32)
        b_shape = self._shape_of(b_name)
        if node.op == "Gemm" and transB:
            if len(b_shape) != 2 or b_shape[0] != N:
                raise _err("E_SHAPE_INFER", "%s %r: transB weight shape %r incompatible with output %r"
                           % (node.op, node.name or out, list(b_shape), list(out_shape)),
                           node=node.name or out, op=node.op)
            K = int(b_shape[1])
            W_mat = B_raw.reshape(N, K).T  # [K,N]
        else:
            if len(b_shape) == 1:
                K = int(b_shape[0]); N_g = 1
                W_mat = B_raw.reshape(K, 1)
                if N != 1 or N_g != N:
                    raise _err("E_SHAPE_INFER", "%s %r: weight shape mismatch" % (node.op, node.name or out),
                               node=node.name or out, op=node.op)
            elif len(b_shape) == 2:
                K, N_g = int(b_shape[0]), int(b_shape[1])
                if N_g != N:
                    raise _err("E_SHAPE_INFER", "%s %r: weight N=%d != output N=%d"
                               % (node.op, node.name or out, N_g, N), node=node.name or out, op=node.op)
                W_mat = B_raw.reshape(K, N)  # [K,N] (MatMul, or Gemm transB=0)
            else:
                raise _err("E_SHAPE_INFER", "%s %r: weight shape %r unsupported"
                           % (node.op, node.name or out, list(b_shape)), node=node.name or out, op=node.op)
        if transA:
            if dyn_a:
                a_shape = self._shape_of(a)
                Ka, Ma = int(a_shape[0]), int(a_shape[1])
            else:
                Ka, Ma = int(a_raw.shape[0]), int(a_raw.shape[1])
            if Ka != K or Ma != M:
                if dyn_a:
                    raise _err("E_SHAPE_INFER",
                               "%s %r: transA=1 dynamic A shape %r incompatible with output %r "
                               "(need A [K=%d, M=%d])"
                               % (node.op, node.name or out, [Ka, Ma], list(out_shape), K, M),
                               node=node.name or out, op=node.op)
                raise _err("E_SHAPE_INFER",
                           "%s %r: transA=1 constant A shape %r incompatible with output %r "
                           "(need A [K=%d, M=%d])"
                           % (node.op, node.name or out, list(a_raw.shape), list(out_shape), K, M),
                           node=node.name or out, op=node.op)
            # Materialize A^T [M,K] as physical NLC rank-2 f16 (rows=M,
            # Cp=_align(K), zero channel padding) -- the exact layout the
            # rank-2 GEMM path expects from a materialized A.
            Cp_a = _align(K)
            if dyn_a:
                # Dynamic A: transpose the ready rank-2 buffer [N=K, Cp_src]
                # into [M, Cp_a] at lowering time with one copy2d node per
                # output row (existing primitive; zero-init scratch keeps the
                # channel padding K..Cp_a-1 zero, matching the const path).
                ar_src = self._ensure_ready(a)
                if (ar_src["rank"] != 2 or int(ar_src["N"]) != K or int(ar_src["C"]) != M
                        or int(ar_src["Cp"]) != _align(M)
                        or tuple(int(d) for d in ar_src.get("logical_shape", ())) != (K, M)):
                    raise _err("E_LOWERING",
                               "%s %r: transA=1 dynamic A %r is not a materialized rank-2 "
                               "[K=%d, M=%d] f16 buffer (phys rank %d N=%d C=%d Cp=%d)"
                               % (node.op, node.name or out, a, K, M, ar_src["rank"],
                                  ar_src["N"], ar_src["C"], ar_src["Cp"]),
                               node=node.name or out, op=node.op)
                at_buf = self._scratch("gemm_at_%s" % _sanitize(out))
                for m in range(M):
                    # A^T row m = A column m: dst[m*Cp_a + r] = src[r*Cp_src + m]
                    self._copy2d(ar_src["buf"], at_buf, rows=K, copy=1,
                                 src_row=int(ar_src["Cp"]), dst_row=1,
                                 src_off=m, dst_off=m * Cp_a)
                # The last node only covers elements up to (M-1)*Cp_a + K - 1;
                # tell the compiler the full padded buffer size so the conv
                # reads the complete [M, Cp_a] layout.
                self.nodes[-1]["out_bytes"] = M * Cp_a * 2
                transA_mat = {"buf": at_buf, "rank": 2, "N": M, "H": 1, "W": 1,
                              "C": K, "Cp": Cp_a, "logical_shape": (M, K)}
                self.notes.append("%s %r: dynamic A transA=1 materialized via %d copy2d transpose nodes"
                                  % (node.op, node.name or out, M))
            else:
                phys_a = np.zeros((M, Cp_a), dtype=np.float16)
                phys_a[:, :K] = np.ascontiguousarray(a_raw.T).astype(np.float16)
                transA_mat = {"buf": self._hex_buf(phys_a.tobytes(), "k"), "rank": 2,
                             "N": M, "H": 1, "W": 1, "C": K, "Cp": Cp_a,
                             "logical_shape": (M, K)}
        W_mat = W_mat * alpha
        OCp = _align(N)
        # bias (Gemm C) optional
        bias = None
        row_bias = None
        if node.op == "Gemm" and len(node.inputs) > 2 and node.inputs[2]:
            c_name = node.inputs[2]
            if not self._is_const(c_name):
                raise _err("E_LOWERING", "Gemm %r: C operand must be constant or omitted" % (node.name or out,),
                           node=node.name or out, op=node.op)
            carr = self._const_array(c_name).astype(np.float32)
            if M == 1:
                # unchanged legacy behaviour: column-bias only.  At M==1 a full
                # [M,N] C coincides with [N] and is caught by the first branch;
                # any other shape stays fail-closed (E_SHAPE_INFER).
                if carr.size == N:
                    bias = beta * carr.reshape(N)
                elif carr.size == M * N:
                    bias = None
                else:
                    raise _err("E_SHAPE_INFER", "Gemm %r: C shape %r unsupported" % (node.name or out, list(carr.shape)),
                               node=node.name or out, op=node.op)
            else:
                # M>1: column-broadcast C (scalar / [N] / [1,N]) keeps the
                # _bias_broadcast(rows=M) path; full [M,N] matrix C and [M,1]
                # per-row scalar C build a per-row bias matrix [M, OCp] added
                # via tile_add_f16 below.  Any other shape stays fail-closed
                # with a structured diagnostic -- never the legacy silent
                # bias=None that would drop beta*C and yield wrong numbers.
                csh = tuple(int(d) for d in carr.shape)
                if carr.size == 1:
                    bias = np.full(N, beta * float(carr.reshape(-1)[0]), dtype=np.float32)
                elif csh == (N,) or csh == (1, N):
                    bias = beta * carr.reshape(N)
                elif csh == (M, N) or csh == (M, 1):
                    row_bias = np.zeros((M, OCp), dtype=np.float32)
                    row_bias[:, :N] = beta * carr.reshape(M, -1)
                else:
                    raise _err("E_SHAPE_INFER",
                               "Gemm %r: C shape %r unsupported for rank-2 M=%d lowering "
                               "(supported: omitted, scalar, [N], [1,N] column broadcast, "
                               "full [M,N] matrix, [M,1] row broadcast)"
                               % (node.name or out, list(carr.shape), M),
                               node=node.name or out, op=node.op)
        out_buf = self._out_buf(out)
        conv_out = out_buf
        if bias is not None and np.any(bias.astype(F16)):
            conv_out = self._scratch("gemm_%s" % _sanitize(out))
        elif row_bias is not None and np.any(row_bias.astype(F16)):
            conv_out = self._scratch("gemm_%s" % _sanitize(out))
        # determine A source: flatten view of NHWC rank-4 buffer (full-window conv)
        view = self.views.get(a)
        if view is not None and view["kind"] == "flatten":
            parent = view["parent"]
            pr = self._ensure_ready(parent)
            if pr["rank"] != 4 or pr["N"] != M:
                raise _err("E_LOWERING", "%s %r: flatten operand %r phys [N=%d] != M=%d"
                           % (node.op, node.name or out, parent, pr["N"], M),
                           node=node.name or out, op=node.op)
            if pr["N"] != 1:
                raise _err("E_LOWERING", "%s %r: batch M=%d full-window conv fusion currently requires N=1"
                           % (node.op, node.name or out, M), node=node.name or out, op=node.op)
            pH, pW, pCp, pC = pr["H"], pr["W"], pr["Cp"], pr["C"]
            if K != pC * pH * pW:
                raise _err("E_SHAPE_INFER",
                           "%s %r: flatten K=%d != C*H*W=%d (C logical=%d, H=%d, W=%d)"
                           % (node.op, node.name or out, K, pC * pH * pW, pC, pH, pW),
                           node=node.name or out, op=node.op)
            # Wconv[oc,kh,kw,c] = W_mat[c*H*W+kh*W+kw, oc] for c < C logical
            w4 = W_mat.reshape(pC, pH, pW, N).transpose(3, 1, 2, 0)  # [N,H,W,C]
            Wconv = np.zeros((OCp, pH, pW, pCp), dtype=np.float32)
            Wconv[:N, :, :, :pC] = w4
            try:
                self._emit_gemm_stock_conv(pr["buf"], Wconv.astype(F16), pH, pW, pCp, OCp,
                                           pH, pW, conv_out, "gemm_flat_%s" % _sanitize(out))
            except _NeedConvGen:
                # Oversized full-window GEMM: xmnpu_convgen.lower_gemm does the
                # OC chunking/row bands transparently (full N, physical C_pad).
                cgen = getattr(CGEN, "lower_gemm", None) if CGEN is not None else None
                if callable(cgen):
                    try:
                        # lower_gemm vocabulary: w_np is [K,N] (MatMul layout)
                        cgen(self, out=conv_out, x=pr["buf"], w_np=W_mat,
                             bias_f16=None, M=M, K=K, N=N, dtype="f16",
                             H=pH, W=pW, C_pad=pCp, trans_b=False)
                    except XmnpuError:
                        raise
                    except Exception as exc:
                        raise _err("E_LOWERING", "%s %r: xmnpu_convgen.lower_gemm failed: %s"
                                   % (node.op, node.name or out, exc),
                                   node=node.name or out, op=node.op)
                    self.notes.append("%s %r lowered via xmnpu_convgen.lower_gemm" % (node.op, node.name or out))
                else:
                    raise _err("E_LOWERING",
                               "%s %r: flatten GEMM [M=%d,K=%d,N=%d] with H=%d W=%d C=%d Cpad=%d exceeds "
                               "stock conv smem and xmnpu_convgen is unavailable"
                               % (node.op, node.name or out, M, K, N, pH, pW, pC, pCp),
                               node=node.name or out, op=node.op,
                               hint="weight-full-window conv needs K*N weights; provide xmnpu_convgen or materialize flatten")
            self.stats["gemm_fused_conv"] += 1
            self.notes.append("%s %r fused as full-window conv %dx%d on %r (K=%d, N=%d)"
                              % (node.op, node.name or out, pH, pW, parent, K, N))
        else:
            # A must materialize to a rank-2 NC buffer with N == M (typically M == 1)
            if transA_mat is not None:
                # transA=1 constant A: A^T [M,K] already materialized above as
                # physical NLC rank-2 f16 (shape validated against K/M above).
                ar = transA_mat
            else:
                ar = self._ensure_ready(a_name)
                a_shape = self._shape_of(a)
                if ar["rank"] != 2 or ar["N"] != M or len(a_shape) != 2 or a_shape[1] != K:
                    raise _err("E_LOWERING",
                               "%s %r: A operand %r (%r, phys rank %d N=%d Cp=%d) is not a supported "
                               "flattened matmul operand (M=%d,K=%d)"
                               % (node.op, node.name or out, a_name, list(a_shape), ar["rank"], ar["N"],
                                  ar["Cp"], M, K), node=node.name or out, op=node.op,
                               hint="MatMul A must be a Reshape/Flatten of a rank-4 NHWC feature map or [1,C] pooled vector")
                if ar["Cp"] != _align(ar["C"]):
                    raise _err("E_LOWERING", "%s %r: A buffer Cp mismatch" % (node.op, node.name or out),
                               node=node.name or out, op=node.op)
                if ar["C"] != K:
                    raise _err("E_SHAPE_INFER", "%s %r: A logical C=%d != K=%d"
                               % (node.op, node.name or out, ar["C"], K), node=node.name or out, op=node.op)
            # MatMul rank-2 M>1 and Gemm rank-2 M>1 are both supported below
            # (per-row 1x1 conv GEMM).  Gemm applies alpha on W (already scaled
            # into W_mat above) and beta*C as a column-broadcast bias via
            # _bias_broadcast(rows=M), or as a per-row [M,OCp] bias matrix via
            # tile_add_f16 for full [M,N] / [M,1] C.  Other ops with M>1 stay
            # fail-closed; batched/rank-3 Gemm is rejected by the importer
            # (2-D A/B only).
            if M != 1 and node.op not in ("MatMul", "Gemm"):
                raise _err("E_LOWERING", "%s %r: A materialized rank-2 matmul with M=%d > 1 is unsupported "
                           "by single-image conv lowering" % (node.op, node.name or out, M),
                           node=node.name or out, op=node.op)
            # MatMul rank-2: A [M,K] materializes to physical [M,Cp] row-major (ready
            # rank2 N=M, Cp=_align(K)); the 1x1 conv reads it as [H=M, W=1, C=Cp].
            # M==1 -> conv_H=1 (the original single-row path, byte-identical);
            # M>1 -> conv_H=M rows, output [M,OCp] == rank-2 NC physical [N=M, Cp=OCp].
            conv_H = M
            Wconv = np.zeros((OCp, 1, 1, ar["Cp"]), dtype=np.float32)
            Wconv[:N, 0, 0, :K] = W_mat.T
            try:
                self._emit_gemm_stock_conv(ar["buf"], Wconv.astype(F16), conv_H, 1, ar["Cp"], OCp, 1, 1, conv_out, "gemm_r2_%s" % _sanitize(out))
            except _NeedConvGen:
                cgen = getattr(CGEN, "lower_gemm", None) if CGEN is not None else None
                if callable(cgen):
                    if M > 1:
                        # Physical rank-2 rows [M,Cp]: 1x1 conv with H=M, row
                        # banding/OC chunking inside convgen.  "balanced" picks
                        # the OC chunk width minimising total conv nodes; it
                        # only affects the overflow path (one OC chunk that fits
                        # is still emitted as one chunk).
                        cgen_kw = {"rows": True, "oc_chunk_policy": "balanced"}
                    else:
                        cgen_kw = {"H": 1, "W": 1}
                    try:
                        # 1x1 GEMM on the materialized A buffer: rows mode for
                        # [M,Cp] (M>1) or the legacy flatten full-window conv
                        # for the [1,Cp] vector (M==1, args/bytes unchanged).
                        cgen(self, out=conv_out, x=ar["buf"], w_np=W_mat,
                             bias_f16=None, M=M, K=K, N=N, dtype="f16",
                             C_pad=ar["Cp"], trans_b=False, **cgen_kw)
                    except XmnpuError:
                        raise
                    except Exception as exc:
                        raise _err("E_LOWERING", "%s %r: xmnpu_convgen.lower_gemm failed: %s"
                                   % (node.op, node.name or out, exc),
                                   node=node.name or out, op=node.op)
                    self.notes.append("%s %r lowered via xmnpu_convgen.lower_gemm" % (node.op, node.name or out))
                else:
                    raise _err("E_LOWERING",
                               "%s %r: rank-2 %s [M=%d,K=%d,N=%d] exceeds stock conv smem and "
                               "xmnpu_convgen is unavailable"
                               % (node.op, node.name or out, node.op, M, K, N),
                               node=node.name or out, op=node.op,
                               hint="provide tools/xmnpu_convgen.py (row/OC chunking) or reduce M/K/N")
            self.stats["gemm_fused_conv"] += 1
            self.notes.append("%s %r lowered as 1x1 conv on materialized A %r (K=%d, N=%d)"
                              % (node.op, node.name or out, a_name, K, N))
        if bias is not None and np.any(bias.astype(F16)):
            bp = np.zeros(OCp, dtype=np.float32)
            bp[:N] = bias
            self._bias_broadcast(conv_out, bp, M, OCp, out_buf, _sanitize(out))
        elif row_bias is not None and np.any(row_bias.astype(F16)):
            # per-row C (full [M,N] matrix or [M,1] row broadcast): materialize
            # the [M,OCp] f16 bias matrix and tile_add it element-wise (f16 add
            # with the same second-rounding semantics as _bias_broadcast).
            bfull = self._const_f16_buf(row_bias.astype(F16))
            self._emit("tile_add_f16", [conv_out, bfull], out_buf, len=M * OCp)
            self.stats["tile_ops"] += 1
            self.stats["gemm_row_bias"] = self.stats.get("gemm_row_bias", 0) + 1
        self.ready[out] = {"buf": out_buf, "rank": 2, "N": M, "H": 1, "W": 1,
                           "C": N, "Cp": OCp, "logical_shape": out_shape}

    def _lower_matmul_batch(self, node: Node, out: str, out_shape: Tuple[int, ...]) -> None:
        """Batched MatMul host lowering: A rank-3 [B,M,K] (or rank-2 [M,K] broadcast)
        x B-const rank-3 [B,K,N] (per-batch weights) or rank-2 [K,N] (shared) -> [B,M,N].

        Batch-dim broadcast (ONNX MatMul semantics; batch=1 dims broadcast):
        A [1,M,K] x B [B,K,N] -> [B,M,N] (A's single [M,Cp] slice feeds every
        batch directly, no extract copy2d); A [B,M,K] x B [1,K,N] -> [B,M,N]
        (per-batch A slices, but the single weight buffer built from B[0] is
        reused for every batch -- no duplicated weight constants).  Both batch
        dims 1 -> output batch 1.  Non-1 batch dims must still match the output
        batch dim.

        Per-batch decomposition (no new plan ABI/ELF/kernel): for each batch b,
        slice A[b] ([M,Cp] NLC row-major slice) into a scratch via copy2d (broadcast
        A -- rank-2 [M,K] or rank-3 [1,M,K] -- feeds every batch directly), run the
        stock 1x1 conv GEMM (H=M, W=1, C=Cp, OC=OCp, KH=KW=1, pad=0) into a
        per-batch output scratch, then copy2d the [M,OCp] result into the rank-3
        output buffer at element offset b*M*OCp.  The 1x1 conv computes
        out[b,h,oc] = sum_{k<K} A[b,h,k]*W_b[k,oc]; kernel zeros for c>=K / oc>=N
        absorb the channel padding, matching the f16 NLC layout convention.  With
        per-batch rank-3 B each batch gets its own transposed weight constant
        buffer (Wconv_b[oc,0,0,c] = B[b][c,oc]); with rank-2 B or broadcast
        rank-3 B [1,K,N] the single shared weight buffer is reused (byte-identical
        to the previous behavior for the shared-weight cases).

        Fail-closed: B must be a constant initializer of rank 2 [K,N] or rank 3
        [B_b,K,N] with B_b in {1, B} (1 broadcasts, otherwise it must match the
        output batch dim); A rank-3 batch dim must be 1 (broadcast) or B; Gemm
        (rank-3 output), rank>3 A/B, non-1 mismatched batch dims, and
        non-NLC/materialized A are rejected with clear E_LOWERING / E_SHAPE_INFER.
        The rank-2 MatMul/Gemm path above is untouched.  Host-only: verified via
        GC interpret against an independent numpy fp64 reference; no device/kernel
        change.
        """
        label = node.name or out
        B, M, N = int(out_shape[0]), int(out_shape[1]), int(out_shape[2])
        if node.op != "MatMul":
            raise _err("E_LOWERING", "%s %r: batched/rank-3 %s is not supported (MatMul only)"
                       % (node.op, label, node.op), node=label, op=node.op)
        a_name = node.inputs[0]
        b_name = node.inputs[1]
        if not self._is_const(b_name):
            raise _err("E_LOWERING", "%s %r: B operand must be a constant initializer (dynamic weights unsupported)"
                       % (node.op, label), node=label, op=node.op)
        b_shape = self._shape_of(b_name)
        b_rank3 = len(b_shape) == 3
        if len(b_shape) not in (2, 3):
            raise _err("E_SHAPE_INFER",
                       "%s %r: batched MatMul B weight shape %r unsupported "
                       "(need rank-2 [K,N] shared or rank-3 [B,K,N] per-batch weights)"
                       % (node.op, label, list(b_shape)), node=label, op=node.op)
        a = self._resolve(a_name)
        a_shape = self._shape_of(a)
        if len(a_shape) not in (2, 3):
            raise _err("E_LOWERING",
                       "%s %r: A operand %r rank %d unsupported for batched MatMul "
                       "(need rank-3 [B,M,K], or rank-2 [M,K] with rank-3 B)"
                       % (node.op, label, a_name, len(a_shape)), node=label, op=node.op)
        if len(a_shape) == 3:
            K = int(a_shape[2])
            Ab = int(a_shape[0])
            if int(a_shape[1]) != M or (Ab != 1 and Ab != B):
                raise _err("E_SHAPE_INFER",
                           "%s %r: A shape %r incompatible with batched output %r "
                           "(A batch dim must be 1 (broadcast) or %d)"
                           % (node.op, label, list(a_shape), list(out_shape), B), node=label, op=node.op)
            # A must be a materialized rank-3 NLC buffer [Ab, M, Cp]; flatten views and
            # rank-4 operands are not batched matmul operands.
            ar = self._ensure_ready(a_name)
            if ar["rank"] != 3 or ar["L"] != M or ar["C"] != K:
                raise _err("E_LOWERING",
                           "%s %r: A operand %r (%r, phys rank %d N=%d L=%s C=%s Cp=%s) is not a supported "
                           "batched matmul operand (need rank-3 [B=%d,M=%d,K=%d] NLC)"
                           % (node.op, label, a_name, list(a_shape), ar["rank"], ar["N"], ar.get("L"),
                              ar["C"], ar["Cp"], B, M, K), node=label, op=node.op,
                           hint="MatMul batched A must be a rank-3 [B,M,K] tensor materialized as NLC [B,M,Cp]")
            if ar["Cp"] != _align(ar["C"]):
                raise _err("E_LOWERING", "%s %r: A buffer Cp mismatch" % (node.op, label), node=label, op=node.op)
            Cp = ar["Cp"]
            if Ab == 1:
                # A batch=1 broadcast: the physical [1,M,Cp] buffer holds a single
                # [M,Cp] slice at offset 0; feed it to every batch directly (no
                # extract copy2d), same as the rank-2 A broadcast path.
                if ar["N"] != 1:
                    raise _err("E_LOWERING",
                               "%s %r: A operand %r physical batch dim %d != 1 for batch=1 broadcast"
                               % (node.op, label, a_name, ar["N"]), node=label, op=node.op)
                a_shared = True
                a_off = 0
            else:
                if ar["N"] != B:
                    raise _err("E_LOWERING",
                               "%s %r: A operand %r physical batch dim %d != output batch %d"
                               % (node.op, label, a_name, ar["N"], B), node=label, op=node.op)
                a_shared = False   # per-batch A slice: A[b] at element offset b*M*Cp
                a_off = M * Cp
        else:
            # A rank-2 [M,K]: a rank-3 output with rank-2 A implies rank-3 B
            # (broadcast A across the B batch dim).  A materializes to physical
            # [M,Cp] row-major (ready rank2 N=M, Cp=_align(K)); the same buffer
            # feeds every batch's 1x1 conv directly (no extract copy2d).
            if not b_rank3:
                raise _err("E_LOWERING",
                           "%s %r: A operand %r rank-2 cannot produce rank-3 output %r "
                           "(rank-3 output needs rank-3 A or rank-3 B)"
                           % (node.op, label, a_name, list(out_shape)), node=label, op=node.op)
            K = int(a_shape[1])
            if int(a_shape[0]) != M:
                raise _err("E_SHAPE_INFER", "%s %r: A shape %r incompatible with batched output %r"
                           % (node.op, label, list(a_shape), list(out_shape)), node=label, op=node.op)
            ar = self._ensure_ready(a_name)
            if ar["rank"] != 2 or ar["N"] != M or ar["C"] != K:
                raise _err("E_LOWERING",
                           "%s %r: A operand %r (%r, phys rank %d N=%d C=%s Cp=%s) is not a supported "
                           "broadcast matmul operand (need rank-2 [M=%d,K=%d] materialized)"
                           % (node.op, label, a_name, list(a_shape), ar["rank"], ar["N"],
                              ar["C"], ar["Cp"], M, K), node=label, op=node.op,
                           hint="MatMul broadcast A must be a rank-2 [M,K] tensor materialized as [M,Cp]")
            if ar["Cp"] != _align(ar["C"]):
                raise _err("E_LOWERING", "%s %r: A buffer Cp mismatch" % (node.op, label), node=label, op=node.op)
            Cp = ar["Cp"]
            a_shared = True        # same [M,Cp] buffer for every batch
            a_off = 0
        if b_rank3:
            B_b = int(b_shape[0])
            K_b, N_b = int(b_shape[1]), int(b_shape[2])
            if B_b <= 0:
                raise _err("E_SHAPE_INFER", "%s %r: batched MatMul B batch dim %d must be >= 1"
                           % (node.op, label, B_b), node=label, op=node.op)
            if B_b != 1 and B_b != B:
                raise _err("E_SHAPE_INFER",
                           "%s %r: B batch dim %d incompatible with output batch %d (rank-3 B needs "
                           "batch dim 1 for broadcast or %d to match)" % (node.op, label, B_b, B, B),
                           node=label, op=node.op)
            if K_b != K or N_b != N:
                raise _err("E_SHAPE_INFER", "%s %r: B shape %r incompatible with A K=%d / output N=%d"
                           % (node.op, label, list(b_shape), K, N), node=label, op=node.op)
            B_raw = self._const_array(b_name).astype(np.float32)  # [B_b,K,N]
            b_shared_w = (B_b == 1)  # B batch=1 broadcast: one weight buffer for all batches
        else:
            K_b, N_b = int(b_shape[0]), int(b_shape[1])
            if K_b != K or N_b != N:
                raise _err("E_SHAPE_INFER", "%s %r: B shape %r incompatible with A K=%d / output N=%d"
                           % (node.op, label, list(b_shape), K, N), node=label, op=node.op)
            W_mat = self._const_array(b_name).astype(np.float32).reshape(K, N)  # [K,N]
            b_shared_w = False  # rank-2 B: single shared weight buffer (unchanged)
        OCp = _align(N)
        out_buf = self._out_buf(out)
        # 1x1 conv weight: Wconv[oc,0,0,c] = W[c,oc] for c<K, oc<N (zeros elsewhere).
        if b_rank3 and not b_shared_w:
            # per-batch weight constant buffers: Wconv_b[oc,0,0,k] = B[b][k,oc]
            def _wconv_b(b: int) -> np.ndarray:
                w = np.zeros((OCp, 1, 1, Cp), dtype=np.float32)
                w[:N, 0, 0, :K] = B_raw[b].T  # [K,N] -> w[oc,0,0,k] = W_b[k,oc]
                return w.astype(F16)
        else:
            # rank-2 B shared weights, or broadcast rank-3 B [1,K,N] (B_raw[0]
            # reused for every batch -- one weight constant buffer, no duplication)
            src = B_raw[0] if b_rank3 else W_mat  # [K,N]
            Wconv = np.zeros((OCp, 1, 1, Cp), dtype=np.float32)
            Wconv[:N, 0, 0, :K] = src.T  # [N,K] -> Wconv[oc,0,0,k] = W[k,oc]
            w16_shared = Wconv.astype(F16)
        tag = _sanitize(out)
        for b in range(B):
            btag = "%s_b%d" % (tag, b)
            w16 = _wconv_b(b) if (b_rank3 and not b_shared_w) else w16_shared
            if a_shared:
                xin_buf = ar["buf"]  # broadcast A [M,Cp] feeds every batch directly
            else:
                xin_buf = self._scratch("xinb_%s" % btag)
                self._copy2d(ar["buf"], xin_buf, rows=M, copy=Cp,
                             src_row=Cp, dst_row=Cp, src_off=b * a_off, dst_off=0)
            bout_buf = self._scratch("bout_%s" % btag)
            try:
                self._emit_gemm_stock_conv(xin_buf, w16, M, 1, Cp, OCp, 1, 1, bout_buf, "gemm_b_%s" % btag)
            except _NeedConvGen:
                cgen = getattr(CGEN, "lower_gemm", None) if CGEN is not None else None
                if callable(cgen):
                    # Physical rank-2 rows [M,Cp]: convgen rows mode emits a
                    # 1x1 conv with H=M (row banding + balanced OC chunking);
                    # per-batch B weights are passed as [K,N] per batch.
                    w_kn = B_raw[b] if (b_rank3 and not b_shared_w) else src
                    try:
                        cgen(self, out=bout_buf, x=xin_buf, w_np=w_kn,
                             bias_f16=None, M=M, K=K, N=N, dtype="f16",
                             C_pad=Cp, trans_b=False, rows=True,
                             oc_chunk_policy="balanced")
                    except XmnpuError:
                        raise
                    except Exception as exc:
                        raise _err("E_LOWERING",
                                   "%s %r: batched MatMul per-batch GEMM [M=%d,K=%d,N=%d] "
                                   "(Cp=%d,OCp=%d) failed in xmnpu_convgen.lower_gemm: %s"
                                   % (node.op, label, M, K, N, Cp, OCp, exc),
                                   node=label, op=node.op)
                else:
                    raise _err("E_LOWERING",
                               "%s %r: batched MatMul per-batch GEMM [M=%d,K=%d,N=%d] (Cp=%d,OCp=%d) exceeds "
                               "stock conv smem and xmnpu_convgen is unavailable for batched lowering"
                               % (node.op, label, M, K, N, Cp, OCp), node=label, op=node.op,
                               hint="provide tools/xmnpu_convgen.py or reduce per-batch M/K/N")
            self._copy2d(bout_buf, out_buf, rows=M, copy=OCp,
                         src_row=OCp, dst_row=OCp, src_off=0, dst_off=b * M * OCp)
        self.stats["matmul_batch_nodes"] = self.stats.get("matmul_batch_nodes", 0) + 1
        if b_rank3 and not b_shared_w:
            self.notes.append("%s %r lowered as per-batch 1x1 conv GEMM with per-batch rank-3 B weights "
                              "(B=%d, M=%d, K=%d, N=%d, Cp=%d, OCp=%d)"
                              % (node.op, label, B, M, K, N, Cp, OCp))
        elif b_rank3:
            self.notes.append("%s %r lowered as per-batch 1x1 conv GEMM with broadcast rank-3 B [1,K,N] "
                              "shared weights (B=%d, M=%d, K=%d, N=%d, Cp=%d, OCp=%d)"
                              % (node.op, label, B, M, K, N, Cp, OCp))
        elif a_shared:
            self.notes.append("%s %r lowered as per-batch 1x1 conv GEMM with broadcast A (rank-2 [M,K] or "
                              "rank-3 [1,M,K]) and shared rank-2 B weights (B=%d, M=%d, K=%d, N=%d, Cp=%d, OCp=%d)"
                              % (node.op, label, B, M, K, N, Cp, OCp))
        else:
            self.notes.append("%s %r lowered as per-batch 1x1 conv GEMM with shared rank-2 B weights "
                              "(B=%d, M=%d, K=%d, N=%d, Cp=%d, OCp=%d)"
                              % (node.op, label, B, M, K, N, Cp, OCp))
        self.ready[out] = {"buf": out_buf, "rank": 3, "N": B, "L": M, "C": N, "Cp": OCp,
                           "logical_shape": out_shape}

    def _lower_gather(self, idx: int, node: Node) -> None:
        """Gather(axis=0) on a materialized table, via the stock gather kernel.

        The kernel reads int32 indices (``idx_hex`` for constant initializers,
        ``in=[data, idx]`` for an int32 graph input) and copies whole physical
        rows, so the table's physical inner width (padded channels * trailing
        spatial dims) is preserved in the output.  Constant indices are
        normalized (negative -> +D) and bounds-checked.  Runtime int32
        indices are forwarded as-is.  Runtime int64 indices come from a graph
        input; a copy2d u8 strided copy (demo_add_u8_copy.elf, verified copy2d
        geometry with byte elements) packs the low 4 little-endian bytes of
        each int64 into a K-element int32 index buffer, then the same gather
        node consumes it.  Negative / out-of-range *int32* values are rejected
        by GC's gather reference (and must be guarded on device); indices must
        be in [0, D) with zero high 32 bits (see notes/xmnpu-p1-lowering-gaps.md
        for the runtime-range limitation).
        """
        out = node.outputs[0]
        label = node.name or out
        if len(node.inputs) < 2 or not node.inputs[0] or not node.inputs[1]:
            raise _err("E_LOWERING", "Gather %r: data and indices inputs are required" % label,
                       node=label, op="Gather")
        data_name, idx_name = node.inputs[0], node.inputs[1]
        out_shape = self._shape_of(out)
        data_shape = self._shape_of(data_name)
        idx_shape = self._shape_of(idx_name)
        axis = int(node.attrs.get("axis", 0))
        if axis != 0:
            raise _err("E_LOWERING",
                       "Gather %r: axis=%d is not supported by P1 lowering (only axis=0 is implemented)"
                       % (label, axis), node=label, op="Gather",
                       hint="transpose/reshape so Gather runs on axis 0 in the exporter")
        if len(data_shape) < 2 or len(data_shape) > 4:
            raise _err("E_LOWERING",
                       "Gather %r: data %r rank %d unsupported (need rank 2/3/4 table)"
                       % (label, data_name, len(data_shape)), node=label, op="Gather")
        if len(idx_shape) < 1:
            raise _err("E_LOWERING",
                       "Gather %r: scalar indices are not supported by P1 lowering (indices shape %r)"
                       % (label, list(idx_shape)), node=label, op="Gather")
        dv = self.graph.values.get(data_name)
        ddtype = str(dv.dtype) if dv is not None else ""
        if ddtype not in ("f32", "f16", "i8", "u8"):
            raise _err("E_LOWERING",
                       "Gather %r: data %r dtype %r unsupported by P1 lowering (supported: f32, f16, i8, u8)"
                       % (label, data_name, ddtype), node=label, op="Gather")
        int_out = ddtype in ("i8", "u8")
        if int_out:
            dr = self._int_table_ready(data_name, ddtype)
        else:
            dr = self._ensure_ready(data_name)
            if dr.get("raw_input"):
                raise _err("E_LOWERING", "Gather %r: integer data table %r is not supported"
                           % (label, data_name), node=label, op="Gather")
        D = int(data_shape[0])
        if int(dr.get("N", -1)) != D:
            raise _err("E_LOWERING",
                       "Gather %r: data %r lowered batch %d != D=%d"
                       % (label, data_name, int(dr.get("N", -1)), D), node=label, op="Gather")
        if dr["rank"] == 2 and len(data_shape) == 2:
            inner = int(dr["Cp"])
        elif dr["rank"] == 3 and len(data_shape) == 3:
            inner = int(dr["L"]) * int(dr["Cp"])
        elif dr["rank"] == 4 and len(data_shape) == 4:
            inner = int(dr["H"]) * int(dr["W"]) * int(dr["Cp"])
        else:
            raise _err("E_LOWERING",
                       "Gather %r: data %r lowered rank %d (logical rank %d) is not supported on axis 0"
                       % (label, data_name, dr["rank"], len(data_shape)),
                       node=label, op="Gather")
        K = int(np.prod(idx_shape)) if idx_shape else 1
        if K > _POOL_GATHER_K_MAX:
            raise _err("E_LOWERING",
                       "Gather %r: K=%d exceeds the verified stock gather limit %d (block=[32,K,1])"
                       % (label, K, _POOL_GATHER_K_MAX), node=label, op="Gather",
                       hint="split the Gather into K<=%d batches" % _POOL_GATHER_K_MAX)
        expected_out = tuple(idx_shape) + tuple(data_shape[1:])
        if tuple(out_shape) != expected_out:
            raise _err("E_SHAPE_INFER",
                       "Gather %r: output shape %r != indices%r + data tail%r = %r"
                       % (label, list(out_shape), list(idx_shape),
                          list(data_shape[1:]), list(expected_out)),
                       node=label, op="Gather")
        data_buf = dr["buf"]
        gather_kw: Dict[str, Any] = {}
        if self._is_const(idx_name):
            ind = np.asarray(self._const_array(idx_name)).astype(np.int64).reshape(-1)
            if ind.size != K:
                raise _err("E_SHAPE_INFER", "Gather %r: indices count %d != K=%d"
                           % (label, ind.size, K), node=label, op="Gather")
            if ind.size and D > 0:
                ind = np.where(ind < 0, ind + D, ind)
            if ind.size and (int(ind.min()) < 0 or int(ind.max()) >= D):
                raise _err("E_SHAPE_INFER",
                           "Gather %r: constant indices out of range for D=%d (min=%d max=%d)"
                           % (label, D, int(ind.min()), int(ind.max())),
                           node=label, op="Gather")
            gather_kw["idx_hex"] = np.ascontiguousarray(ind, dtype="<i4").tobytes().hex()
            ins = [data_buf]
            idx_mode = "constant idx_hex"
        else:
            iv = self.graph.values.get(idx_name)
            idtype = str(iv.dtype) if iv is not None else ""
            if idtype not in ("i32", "i64"):
                raise _err("E_LOWERING",
                           "Gather %r: runtime indices %r dtype %r unsupported by P1 lowering (need int32 or int64)"
                           % (label, idx_name, idtype), node=label, op="Gather")
            ir = self.ready.get(idx_name)
            if ir is None or not ir.get("raw_input") or ir.get("dtype") != idtype:
                raise _err("E_LOWERING",
                           "Gather %r: runtime indices %r must be an int32/int64 graph input in P1 lowering "
                           "(computed indices are not supported)" % (label, idx_name),
                           node=label, op="Gather",
                           hint="expose indices as a graph input or make them a constant initializer")
            if idtype == "i64":
                # Runtime int64 index input: the stock gather kernel reads
                # int32 indices.  Pack the low 4 little-endian bytes of each
                # 8-byte element into an int32 buffer with the verified
                # copy2d tile kernel (u8 dtype: src_row=8 bytes -> dst_row=4
                # bytes, copy=4 bytes, K rows).  No new/unverified ELF.
                conv = self._unique("i64idx_" + _sanitize(idx_name))
                self._emit("copy2d", [ir["buf"]], conv, dtype="u8",
                           rows=int(K), copy=4, src_row=8, dst_row=4,
                           src_off=0, dst_off=0)
                self.stats["i64_idx_convert_nodes"] += 1
                ins = [data_buf, conv]
                idx_mode = "runtime int64 input -> low-word int32 copy2d"
                self.index_constraints.append({
                    "name": idx_name,
                    "kind": "gather_index_i64",
                    "axis": int(axis),
                    "D": int(D),
                    "K": int(K),
                    "gather": label,
                })
            else:
                ins = [data_buf, ir["buf"]]
                idx_mode = "runtime int32 input"
        out_buf = self._out_buf(out)
        # gather dims = physical data dims on axis 0: [D, inner] (outer=1)
        self._emit("gather", ins, out_buf, dtype=(ddtype if int_out else "f16"),
                   dims=[D, inner],
                   axis=0, K=K, **gather_kw)
        self.stats["gather_nodes"] += 1
        data_C = int(data_shape[-1])
        if len(out_shape) == 2 and len(idx_shape) == 1 and len(data_shape) == 2:
            r_out = {"buf": out_buf, "rank": 2, "N": int(out_shape[0]),
                     "H": 1, "W": 1, "C": data_C, "Cp": inner,
                     "logical_shape": out_shape}
        elif len(out_shape) == 3 and len(idx_shape) == 2 and len(data_shape) == 2:
            r_out = {"buf": out_buf, "rank": 3, "N": int(out_shape[0]),
                     "L": int(out_shape[1]), "C": data_C, "Cp": inner,
                     "logical_shape": out_shape}
        elif len(out_shape) == 3 and len(idx_shape) == 1 and len(data_shape) == 3:
            # [K, L, C] rows keep the per-position channel padding: each of
            # the K output rows is the table's L*Cp physical slice.
            r_out = {"buf": out_buf, "rank": 3, "N": int(out_shape[0]),
                     "L": int(out_shape[1]), "C": data_C,
                     "Cp": int(dr["Cp"]),
                     "logical_shape": out_shape}
        else:
            raise _err("E_LOWERING",
                       "Gather %r: output rank %d (indices rank %d, data rank %d) is not supported by "
                       "P1 lowering (supported: rank-2 [K,C], rank-3 [K0,K1,C] and [K,L,C])"
                       % (label, len(out_shape), len(idx_shape), len(data_shape)),
                       node=label, op="Gather")
        if int_out:
            # P1 lowering computes in f16 and has no integer-consuming op, so
            # an int8/uint8 Gather result is only usable as a graph output
            # (reported with the exact integer dtype in io_layout).
            if out not in self.graph.outputs:
                raise _err("E_LOWERING",
                           "Gather %r: %s output %r is consumed inside the graph; P1 lowering has no "
                           "integer-consuming op (Cast/Dequantize lowering is not implemented)"
                           % (label, ddtype, out), node=label, op="Gather",
                           hint="keep the integer Gather as a graph output, or export a float table")
            if self.consumers.get(out):
                raise _err("E_LOWERING",
                           "Gather %r: %s output %r is both a graph output and an input to node(s) %r; "
                           "P1 lowering cannot feed an integer tensor into float compute"
                           % (label, ddtype, out, self.consumers.get(out)), node=label, op="Gather")
            r_out["dtype"] = ddtype
        self.ready[out] = r_out
        self.notes.append("Gather %r lowered on axis 0: data=%s D=%d inner=%d K=%d (%s)"
                          % (label, data_name, D, inner, K, idx_mode))

    def _int_table_ready(self, name: str, dtype: str) -> Dict[str, Any]:
        """Raw i8/u8 Gather table buffer: initializer or graph input."""
        key = self._resolve(name)
        if key in self.ready:
            r = self.ready[key]
            if not r.get("raw_input") or r.get("dtype") != dtype:
                raise _err("E_LOWERING",
                           "Gather: %s data %r is not a raw %s table buffer"
                           % (dtype, name, dtype), node=name, op="Gather")
            return r
        if not self._is_const(name):
            raise _err("E_LOWERING",
                       "Gather: %s data table %r is not a constant initializer or graph input"
                       % (dtype, name), node=name, op="Gather",
                       hint="P1 lowering reads raw integer tables only as initializers or graph inputs")
        shape = self._shape_of(name)
        if len(shape) not in (2, 3, 4):
            raise _err("E_LOWERING",
                       "Gather: %s table %r has rank %d (need 2/3/4)"
                       % (dtype, name, len(shape)), node=name, op="Gather")
        arr = self._const_array(name)
        np_dt = np.int8 if dtype == "i8" else np.uint8
        if arr.dtype != np.dtype(np_dt):
            raise _err("E_DTYPE",
                       "Gather: table %r constant dtype %s != declared %s"
                       % (name, arr.dtype, dtype), node=name, op="Gather")
        C_last = int(shape[-1])
        Cp = _align(C_last)
        nrows = int(np.prod(shape[:-1]))
        phys = np.zeros((nrows, Cp), dtype=np_dt)
        phys[:, :C_last] = arr.reshape(nrows, C_last)
        buf = self._hex_buf(phys.tobytes(), "k" + dtype)
        r = {"buf": buf, "rank": len(shape), "N": int(shape[0]),
             "H": int(shape[1]) if len(shape) == 4 else 1,
             "W": int(shape[2]) if len(shape) == 4 else 1,
             "L": int(shape[1]) if len(shape) == 3 else 1,
             "C": C_last, "Cp": Cp, "dtype": dtype, "logical_shape": shape}
        self.ready[key] = r
        return r

    # ------------------------------------------------------------- main loop
    def lower(self) -> LoweringResult:
        g = self.graph
        for idx, node in enumerate(g.nodes):
            if idx in self.skip_nodes:
                continue
            label = node.name or ("%s_%d" % (node.op, idx))
            op = node.op
            try:
                if op in ("Identity", "Dropout"):
                    if not node.outputs or not node.outputs[0]:
                        continue
                    out = node.outputs[0]
                    inp = self._resolve(node.inputs[0])
                    if not self._is_const(node.inputs[0]) and inp in self.views:
                        self.views[out] = dict(self.views[inp])
                    else:
                        try:
                            r = self._ensure_ready(node.inputs[0])
                            # rank-3 NCL: Identity preserves layout, so when the
                            # operand is an ncl1d buffer and the output logical shape
                            # equals its NCL logical shape, carry the ncl1d marker
                            # through instead of re-expressing it as NLC.
                            if (r.get("ncl1d")
                                    and tuple(self._shape_of(out)) == tuple(r.get("ncl_logical_shape", ()))):
                                nr = dict(r)
                                nr["logical_shape"] = tuple(self._shape_of(out))
                                self.ready[out] = nr
                            else:
                                self.ready[out] = self._canon_ready(r, self._shape_of(out))
                        except Exception:
                            self.views[out] = {"kind": "alias", "parent": node.inputs[0],
                                               "logical_shape": self._shape_of(out)}
                    continue
                if op == "Cast":
                    if not node.outputs or not node.outputs[0]:
                        continue
                    out = node.outputs[0]
                    in_name = node.inputs[0] if node.inputs else ""
                    if not in_name:
                        raise _err("E_LOWERING", "Cast %r has no input" % label,
                                   node=label, op=op)
                    src_dt = canonical_dtype(self.graph.values[in_name].dtype)
                    dst_dt = canonical_dtype(node.attrs.get("to"))
                    if src_dt not in ("f16", "f32") or dst_dt not in ("f16", "f32"):
                        raise _err("E_LOWERING",
                                   "Cast %r: only float16<->float32 casts are supported by P1 "
                                   "lowering (from=%r to=%r); internal compute is always f16"
                                   % (label, src_dt, dst_dt),
                                   node=label, op=op,
                                   hint="casts to/from f64, float8, integer or bool are not implemented")
                    if "saturate" in node.attrs:
                        raise _err("E_LOWERING",
                                   "Cast %r: attribute 'saturate' is only valid for float8 targets"
                                   % label, node=label, op=op)
                    if self._shape_of(out) != self._shape_of(in_name):
                        raise _err("E_LOWERING",
                                   "Cast %r changes shape from %r to %r; Cast must preserve shape"
                                   % (label, self._shape_of(in_name), self._shape_of(out)),
                                   node=label, op=op)
                    inp = self._resolve(in_name)
                    if not self._is_const(in_name) and inp in self.views:
                        self.views[out] = dict(self.views[inp])
                    else:
                        r = self._ensure_ready(in_name)
                        nr = dict(r)
                        nr["logical_shape"] = tuple(self._shape_of(out))
                        self.ready[out] = nr
                    continue
                if op in ("Reshape", "Flatten", "Squeeze", "Unsqueeze"):
                    out = node.outputs[0]
                    self._lower_reshape(node.inputs[0], out, self._shape_of(out))
                    continue
                if op == "Transpose":
                    out = node.outputs[0]
                    self._lower_transpose(node.inputs[0], out, node.attrs.get("perm", list(range(len(self._shape_of(node.inputs[0]))))), self._shape_of(out), node_label=label)
                    continue
                if op == "Constant":
                    out = node.outputs[0]
                    if self.graph.values[out].const is not None:
                        continue
                    raise _err("E_LOWERING", "Constant node %r not folded to an IR const" % label,
                               node=label, op=op)
                if op == "Shape":
                    raise _err("E_LOWERING", "Shape node %r survived importer constant folding" % label,
                               node=label, op=op)
                if op == "BatchNormalization":
                    self._lower_standalone_bn(idx, node)
                    continue
                if op in ELEMENTWISE:
                    self._lower_elementwise(idx, node)
                    continue
                if op in ("Neg", "Abs"):
                    self._lower_neg_abs(idx, node)
                    continue
                if op == "Div":
                    self._lower_div(idx, node)
                    continue
                if op == "Pow":
                    self._lower_pow(idx, node)
                    continue
                if op == "Sqrt":
                    self._lower_sqrt(idx, node)
                    continue
                if op == "Exp":
                    self._lower_exp(idx, node)
                    continue
                if op == "Softmax":
                    self._lower_softmax(idx, node)
                    continue
                if op in ("ReduceMean", "ReduceSum", "ReduceMax", "ReduceMin",
                          "ReduceProd"):
                    self._lower_reduce(idx, node)
                    continue
                if op == "InstanceNormalization":
                    self._lower_instance_norm(idx, node)
                    continue
                if op == "LRN":
                    self._lower_lrn(idx, node)
                    continue
                if op == "Split":
                    self._lower_split(idx, node)
                    continue
                if op == "Slice":
                    self._lower_slice(idx, node)
                    continue
                if op == "Gather":
                    self._lower_gather(idx, node)
                    continue
                if op == "Pad":
                    self._lower_pad(idx, node)
                    continue
                if op == "Resize":
                    self._lower_resize(idx, node)
                    continue
                if op == "Relu":
                    self._lower_relu(idx, node)
                    continue
                if op == "Clip":
                    self._lower_clip(idx, node)
                    continue
                if op == "LeakyRelu":
                    self._lower_leakyrelu(idx, node)
                    continue
                if op == "HardSigmoid":
                    self._lower_hardsigmoid(idx, node)
                    continue
                if op == "HardSwish":
                    self._lower_hardswish(idx, node)
                    continue
                if op == "Concat":
                    self._lower_concat(idx, node)
                    continue
                if op in ("MaxPool", "AveragePool"):
                    self._lower_pool(idx, node)
                    continue
                if op == "GlobalAveragePool":
                    self._lower_gap(idx, node)
                    continue
                if op == "GlobalMaxPool":
                    self._lower_gmp(idx, node)
                    continue
                if op in ("Conv", "ConvTranspose"):
                    self._lower_conv(idx, node)
                    continue
                if op in ("MatMul", "Gemm"):
                    self._lower_gemm(idx, node)
                    continue
                if op == "ScatterND":
                    raise _err("E_LOWERING",
                               "lowering: ScatterND is not supported by P1 plan lowering (node %r); "
                               "host IR/importer MVP exists but no device/kernel/runtime scatter ABI is wired" % (label,),
                               node=label, op=op,
                               hint="ScatterND MVP is host-side only (const indices, reduction=none, K==rank(data)); "
                                    "do not route to device/plan lowering")
                if op == "ScatterElements":
                    raise _err("E_LOWERING",
                               "lowering: ScatterElements is not supported by P1 plan lowering (node %r); "
                               "host IR/importer MVP exists but no device/kernel/runtime scatter ABI is wired" % (label,),
                               node=label, op=op,
                               hint="ScatterElements MVP is host-side only (const indices, reduction=none, indices/updates same shape as data); "
                                    "do not route to device/plan lowering")
                if op == "GatherElements":
                    raise _err("E_LOWERING",
                               "lowering: GatherElements is not supported by P1 plan lowering (node %r); "
                               "host IR/importer MVP exists but no device/kernel/runtime gather-elements ABI is wired" % (label,),
                               node=label, op=op,
                               hint="GatherElements MVP is host-side only (const int64 indices, static shapes); "
                                    "do not route to device/plan lowering")
                if op == "GatherND":
                    raise _err("E_LOWERING",
                               "lowering: GatherND is not supported by P1 plan lowering (node %r); "
                               "host IR/importer MVP exists but no device/kernel/runtime gather ABI is wired" % (label,),
                               node=label, op=op,
                               hint="GatherND MVP is host-side only (const indices, batch_dims=0, static shapes); "
                                    "do not route to device/plan lowering")
                if op in ("ArgMax", "ArgMin"):
                    raise _err("E_LOWERING",
                               "lowering: %s is not supported by P1 plan lowering (node %r); "
                               "host IR/importer MVP exists but no device/kernel/runtime argreduce ABI is wired" % (op, label),
                               node=label, op=op,
                               hint="%s MVP is host-side only (static shape, host interpret/importer); "
                                    "do not route to device/plan lowering" % op)
                if op == "TopK":
                    raise _err("E_LOWERING",
                               "lowering: TopK is not supported by P1 plan lowering (node %r); "
                               "host IR/importer MVP exists but no device/kernel/runtime topk ABI is wired" % (label,),
                               node=label, op=op,
                               hint="TopK MVP is host-side only (const int64 K [1], static X rank>=1, attrs axis/largest/sorted in {0,1}, 2-output Values/Indices); "
                                    "do not route to device/plan lowering")
                if op == "Erf":
                    raise _err("E_LOWERING",
                               "lowering: Erf is not supported by P1 plan lowering (node %r); "
                               "host IR/importer MVP exists but no device/kernel/runtime Erf ABI is wired" % (label,),
                               node=label, op=op,
                               hint="Erf MVP is host-side only (elementwise float, static shape); "
                                    "do not route to device/plan lowering")
                if op == "CumSum":
                    raise _err("E_LOWERING",
                               "lowering: CumSum is not supported by P1 plan lowering (node %r); "
                               "host IR/importer MVP exists but no device/kernel/runtime cumsum ABI is wired" % (label,),
                               node=label, op=op,
                               hint="CumSum MVP is host-side only (const scalar int32/int64 axis, static X rank>=1, "
                                    "attrs exclusive/reverse in {0,1}); do not route to device/plan lowering")
                if op == "Range":
                    raise _err("E_LOWERING",
                               "lowering: Range is not supported by P1 plan lowering (node %r); "
                               "host IR/importer MVP exists (const-folded to a constant) but no device/kernel/runtime "
                               "Range ABI is wired" % (label,),
                               node=label, op=op,
                               hint="Range MVP is host-side only (const start/limit/delta -> 1-D static-length output, "
                                    "folded to IR const; Graph.interpret recomputes with reference semantics); "
                                    "do not route to device/plan lowering")
                if op == "OneHot":
                    raise _err("E_LOWERING",
                               "lowering: OneHot is not supported by P1 plan lowering (node %r); "
                               "host IR/importer MVP exists but no device/kernel/runtime OneHot ABI is wired" % (label,),
                               node=label, op=op,
                               hint="OneHot MVP is host-side only (int32/int64 indices static shape, const scalar depth>0, "
                                    "const 1-D values[off,on], output dtype=values dtype, axis normalised per reference); "
                                    "do not route to device/plan lowering")
                raise _err("E_LOWERING",
                           "lowering: op %r is not supported by P1 lowering (node %r)" % (op, label),
                           node=label, op=op,
                           hint="P1 lowering covers Conv/ConvTranspose(stride>=1,dilation>=1,output_padding,auto_pad=NOTSET; rank-4 NCHW N>=1, rank-3 NCL N>=1), "
                                 "BatchNormalization(fused; standalone rank-4 NCHW and rank-3 NCL [N,C,L]), Relu/Clip/LeakyRelu/HardSigmoid/HardSwish, "
                                 "Add/Sub/Mul/Max/Min/Neg/Abs/Div/Exp/Softmax, InstanceNormalization(rank-4 NCHW + rank-3 NCL [N,C,L])/LRN, MatMul/Gemm, "
                                 "MaxPool/AveragePool/GlobalAveragePool/GlobalMaxPool, "
                                 "ReduceMean/Sum/Max/Min/Prod(spatial {2,3}, single-axis H/W keepdims=1, rank-4 batch {0}/{0,2}/{0,2,3} keepdims=1, rank-3 NLC axis 1 keepdims 0/1, rank-3 batch {0} keepdims 0/1/{0,1} keepdims=1, rank-2 NC axis 0 keepdims=1), "
                                 "Concat/Split/Slice, Gather(axis=0), Softmax, "
                                 "Reshape/Flatten/Squeeze/Unsqueeze/Identity/Dropout/Cast(f16<->f32)/Transpose(NHWC view/pixel-shuffle)")
            except XmnpuError:
                raise
            except _NeedConvGen as exc:
                raise _err("E_LOWERING", "lowering %s %r: %s" % (op, label, exc), node=label, op=op)
        return self._finish()

    def _finish(self) -> LoweringResult:
        g = self.graph
        max_dim = int(getattr(XOPS, "MAX_DIM", 65535)) if XOPS is not None else 65535
        for nm, rr in self.ready.items():
            cp = rr.get("Cp")
            if cp is not None and int(cp) > max_dim:
                raise _err("E_LOWERING",
                           "lowering: channel padding Cp=%d exceeds MAX_DIM=%d (value %r)"
                           % (int(cp), max_dim, nm), node=nm)
        io_out: Dict[str, Any] = {}
        outputs: List[str] = []
        for name in g.outputs:
            resolved = self._resolve(name)
            if resolved in self.ready:
                r = self.ready[resolved]
            else:
                r = self._ensure_ready(name, align=False)
            shape = tuple(int(d) for d in g.values[name].shape)
            # The last copy2d writing a graph output may only cover the valid
            # (non-padding) channel columns of the final row; tell GC the full
            # padded buffer size so io staging / physical_shape agree.
            try:
                nb = 2
                if len(shape) == 4:
                    nb *= int(shape[0]) * int(shape[2]) * int(shape[3]) * int(r["Cp"])
                elif len(shape) == 3:
                    if r.get("ncl1d"):
                        # NCL [N,C,L] lifted to physical NHWC [N,1,L,Cp]: the full
                        # padded buffer is N*1*L*Cp elements (r["W"] is physical L).
                        # (Equivalent to shape[0]*shape[2]*Cp for NCL [N,C,L].)
                        nb *= int(r["N"]) * int(r["W"]) * int(r["Cp"])
                    else:
                        nb *= int(shape[0]) * int(shape[1]) * int(r["Cp"])
                else:
                    nb *= int(np.prod(shape)) if shape else 1
                    if r.get("Cp") is not None and len(shape) == 2:
                        nb = 2 * int(shape[0]) * int(r["Cp"])
                for nd in reversed(self.nodes):
                    if nd.get("out") == r["buf"] and nd.get("op") == "copy2d":
                        nd["out_bytes"] = max(int(nd.get("out_bytes", 0)), int(nb))
                        break
            except Exception:
                pass
            entry = self._io_entry(name, r, shape, "output")
            io_out[name] = entry
            outputs.append(r["buf"])
            self.stats.setdefault("output_rank_%d" % len(shape), 0)
            self.stats["output_rank_%d" % len(shape)] += 1
        io_in: Dict[str, Any] = {}
        for name in g.inputs:
            v = g.values[name]
            r = self.ready[name]
            shape = tuple(int(d) for d in v.shape)
            entry = self._io_entry(name, r, shape, "input")
            entry["dtype_in"] = str(v.dtype)
            cons = [{"kind": c["kind"], "axis": c["axis"], "D": c["D"],
                     "K": c["K"], "gather": c["gather"]}
                    for c in self.index_constraints if c.get("name") == name]
            if cons:
                entry["index_constraints"] = cons
            io_in[name] = entry
        if not outputs:
            raise _err("E_LOWERING", "graph has no outputs")
        legacy = {
            "inputs": self.ir_inputs,
            "nodes": self.nodes,
            "outputs": outputs,
        }
        stats = dict(self.stats)
        stats["legacy_nodes"] = len(self.nodes)
        stats["legacy_inputs"] = len(self.ir_inputs)
        stats["note"] = "f16 compute; NHWC padded physical layout; f16 accumulation (op-dependent)"
        io_layout = {"inputs": io_in, "outputs": io_out,
                     "internal_layout": "NHWC", "internal_dtype": "f16",
                     "channel_align": PAD_ALIGN,
                     "logical_layout": ("NCHW/NC", "rank4: ONNX NCHW/NHWC; rank3: NLC linear; rank2: NC"),
                     "physical_layout": ("NHWC/NC", "rank4: [N,H,W,Cp]; rank3: [N,L,Cp]; rank2: [N,Cp]"),
                     "precision": self.precision}
        res = LoweringResult(legacy_ir=legacy, io_layout=io_layout, stats=stats,
                             notes=list(dict.fromkeys(self.notes)), diagnostics=[],
                             tile_backend=(self.tile_backend.name if self.tile_backend else None))
        self.stats["emitted_nodes"] = len(self.nodes)
        res.stats["emitted_nodes"] = len(self.nodes)
        return res

    def _io_entry(self, name: str, r: Dict[str, Any], shape: Tuple[int, ...],
                  direction: str) -> Dict[str, Any]:
        buf = r["buf"]
        if r.get("dtype") in ("i32", "i64"):
            # Raw integer index input (Gather runtime indices): never padded,
            # stage the exact int32/int64 payload (e.g. [1,8] -> 32 bytes).
            logical = [int(d) for d in shape]
            dt = "int32" if r["dtype"] == "i32" else "int64"
            ch = int(logical[-1]) if len(logical) >= 2 else 0
            return {
                "buffer": buf, "dtype": dt, "logical_name": name,
                "logical_shape": logical,
                "logical_layout": "linear",
                "physical_shape": list(logical),
                "physical_layout": "linear",
                "channel_pad": ch, "channel_logical": ch,
                "direction": direction,
            }
        if r.get("dtype") in ("i8", "u8"):
            # Raw integer table / integer Gather output: row-major with the
            # innermost axis padded to Cp bytes (no float conversion).
            logical = [int(d) for d in shape]
            if len(logical) < 2:
                raise _err("E_LOWERING", "%s %r integer tensor has rank %d (need >= 2)"
                           % (direction, name, len(logical)), node=name)
            Cp = int(r["Cp"])
            C = int(logical[-1])
            return {
                "buffer": buf,
                "dtype": "int8" if r["dtype"] == "i8" else "uint8",
                "logical_name": name,
                "logical_shape": logical,
                "logical_layout": "linear" if len(logical) >= 3 else "NC",
                "physical_shape": logical[:-1] + [Cp],
                "physical_layout": "linear" if len(logical) >= 3 else "NC",
                "channel_pad": Cp, "channel_logical": C,
                "direction": direction,
            }
        if len(shape) == 4:
            if r.get("nhwc"):
                N, H, W, C = shape
                Cp = int(r["Cp"])
                return {
                    "buffer": buf, "dtype": "f16", "logical_name": name,
                    "logical_shape": [int(N), int(H), int(W), int(C)],
                    "logical_layout": "NHWC",
                    "physical_shape": [int(N), int(H), int(W), Cp],
                    "physical_layout": "NHWC",
                    "channel_pad": Cp, "channel_logical": int(C),
                    "direction": direction,
                }
            N, C, H, W = shape
            Cp = int(r["Cp"])
            return {
                "buffer": buf, "dtype": "f16", "logical_name": name,
                "logical_shape": [int(N), int(C), int(H), int(W)],
                "logical_layout": "NCHW",
                "physical_shape": [int(N), int(H), int(W), Cp],
                "physical_layout": "NHWC",
                "channel_pad": Cp, "channel_logical": int(C),
                "direction": direction,
            }
        if len(shape) == 3:
            if r.get("ncl1d"):
                # Conv1d rank-3 NCL [N,C,L] lifted to rank-4 NHWC physical [N,1,L,Cp].
                N, C, L = shape
                Cp = int(r["Cp"])
                return {
                    "buffer": buf, "dtype": "f16", "logical_name": name,
                    "logical_shape": [int(N), int(C), int(L)],
                    "logical_layout": "NCL",
                    "physical_shape": [int(N), 1, int(L), Cp],
                    "physical_layout": "NHWC",
                    "channel_pad": Cp, "channel_logical": int(C),
                    "direction": direction,
                }
            N, L, C = shape
            Cp = int(r["Cp"])
            return {
                "buffer": buf, "dtype": "f16", "logical_name": name,
                "logical_shape": [int(N), int(L), int(C)],
                "logical_layout": "linear",
                "physical_shape": [int(N), int(L), Cp],
                "physical_layout": "linear",
                "channel_pad": Cp, "channel_logical": int(C),
                "direction": direction,
            }
        if len(shape) == 2:
            N, C = shape
            Cp = int(r["Cp"])
            return {
                "buffer": buf, "dtype": "f16", "logical_name": name,
                "logical_shape": [int(N), int(C)],
                "logical_layout": "NC",
                "physical_shape": [int(N), Cp],
                "physical_layout": "NC",
                "channel_pad": Cp, "channel_logical": int(C),
                "direction": direction,
            }
        raise _err("E_LOWERING", "%s %r has rank %d; P1 io_layout supports rank-4 NCHW/NHWC, "
                   "rank-3 linear NLC and rank-2 NC"
                   % (direction, name, len(shape)), node=name)


def r_H(node):  # pragma: no cover - retained for compatibility; unused
    return 0


def r_W(node):  # pragma: no cover
    return 0


_INT8_ROUTE_OPS = frozenset({
    "QuantizeLinear", "DequantizeLinear", "QLinearConv", "QLinearAdd",
    "QLinearGlobalAveragePool", "QLinearMatMul",
})


def needs_int8_lowering(graph: Graph, precision: str = "f32") -> bool:
    """True when an f32-precision graph carries u8/i8 quantized ops.

    Quantized models (task-79/task-83) are lowered by ``xmnpu_onnx_int8``
    (legacy xkg IR + io_layout, f32 external boundary, quantized compute
    inside).  This predicate only routes; it never inspects model files.
    """
    if str(precision).lower() != "f32":
        return False
    return any(getattr(nd, "op", None) in _INT8_ROUTE_OPS for nd in graph.nodes)


def lower_graph(graph: Graph, *, precision: str = "f16", strict: bool = True,
                tile_backend: Any = None, reduce_anyd: Any = "off") -> LoweringResult:
    """Lower a Graph IR v2 graph into the legacy xkg IR (f16 / NHWC padded).

    Graphs with ``precision="f32"`` and u8/i8 quantized ops (QDQ/QLinear*)
    are dispatched to ``xmnpu_onnx_int8.lower_int8_graph``; everything else
    keeps the P1 f16/NHWC path byte-for-byte unchanged.
    """
    if needs_int8_lowering(graph, precision):
        try:
            from xmnpu_onnx_int8 import lower_int8_graph  # late import (task-79)
        except ImportError as exc:
            raise _err("E_LOWERING",
                       "quantized graph requires tools/xmnpu_onnx_int8.py "
                       "(int8/f32 lowering route); module unavailable",
                       hint=str(exc))
        return lower_int8_graph(graph, strict=strict)
    lo = Lowerer(graph, precision=precision, tile_backend=tile_backend,
                 reduce_anyd=reduce_anyd)
    return lo.lower()


def probe_lowering(graph: Graph, *, precision: str = "f16",
                   tile_backend: Any = None, reduce_anyd: Any = "off") -> Dict[str, Any]:
    """Dry-run P1 lowering and return a machine-readable feasibility report.

    Never raises for lowering failures: the result has ``supported: bool``,
    ``ir_ops``/``ir_op_counts`` (input IR nodes), and either lowering stats /
    ``legacy_op_counts`` (supported) or structured ``error`` + ``diagnostics``
    + ``unsupported_ops`` / ``unsupported_nodes`` (unsupported).  No legacy
    graph compilation or device work happens here.
    """
    if not isinstance(graph, Graph):
        raise TypeError("probe_lowering expects a Graph IR v2 Graph")
    ir_counts: Dict[str, int] = {}
    for nd in graph.nodes:
        ir_counts[nd.op] = ir_counts.get(nd.op, 0) + 1
    try:
        ra = "reduce_anyd_v1" if Lowerer._resolve_reduce_anyd(None, reduce_anyd) else "off"
    except XmnpuError:
        ra = str(reduce_anyd)
    base: Dict[str, Any] = {
        "engine": "p1",
        "precision": precision,
        "reduce_anyd": ra,
        "ir_ops": sorted(ir_counts),
        "ir_op_counts": dict(sorted(ir_counts.items())),
        "supported_ops": sorted(LOWERING_OPS),
    }
    try:
        res = lower_graph(graph, precision=precision, tile_backend=tile_backend,
                          reduce_anyd=reduce_anyd)
    except XmnpuError as exc:
        docs = exc.to_dict()
        diags = docs.get("diagnostics", [])
        return {
            **base,
            "supported": False,
            "error": docs.get("error", docs),
            "diagnostics": diags,
            "unsupported_ops": sorted({d.get("op") for d in diags if d.get("op")}),
            "unsupported_nodes": [d.get("node") for d in diags if d.get("node")],
        }
    except Exception as exc:  # pragma: no cover - defensive
        return {
            **base,
            "supported": False,
            "error": {"code": "E_LOWERING", "message": "%s: %s" % (type(exc).__name__, exc),
                      "node": None, "op": None, "hint": None},
            "diagnostics": [],
            "unsupported_ops": [],
            "unsupported_nodes": [],
        }
    legacy = res.to_dict()["legacy_ir"]
    return {
        **base,
        "supported": True,
        "legacy_ir": legacy,
        "legacy_ir_node_count": legacy["node_count"],
        "legacy_op_counts": legacy["op_counts"],
        "stats": res.stats,
        "notes": list(res.notes),
    }


# --------------------------------------------------------------- boundary io
def _ncl_rank3(io_entry: Dict[str, Any], lshape: Tuple[int, ...]) -> Tuple[int, int, int, int]:
    """Validate a rank-3 NCL io_entry and return (N, C, L, Cp).

    Raises a clear ValueError (not KeyError/crash) when the entry is not a
    valid NCL boundary: channel_pad < channel_logical would silently truncate
    channels, and an inconsistent physical_shape means the entry was mislabeled
    (e.g. an NLC [N,L,C] entry marked NCL).
    """
    N, C, L = lshape
    Cp = int(io_entry["channel_pad"])
    if Cp < C:
        raise ValueError("NCL io_entry channel_pad %d < channel_logical %d "
                         "(physical buffer would truncate channels)" % (Cp, C))
    ps = io_entry.get("physical_shape")
    if ps is not None and [int(x) for x in ps] != [N, 1, L, Cp]:
        raise ValueError("NCL io_entry physical_shape %r inconsistent with logical_shape %r "
                         "(expected %r)" % (list(ps), list(lshape), [N, 1, L, Cp]))
    return N, C, L, Cp


def pack_input(io_entry: Dict[str, Any], arr: np.ndarray) -> np.ndarray:
    """Host-side helper: logical NCHW/NC float array -> physical NHWC/NC f16 bytes array.

    Returns a numpy uint8 1-D byte array of the physical buffer size (with
    channels >= C zero padded), suitable for patching legacy interpret env.
    """
    a = np.asarray(arr, dtype=np.float32)
    try:
        lshape = tuple(int(x) for x in io_entry["logical_shape"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("io_entry missing/invalid logical_shape: %r" % (exc,)) from exc
    try:
        Cp = int(io_entry["channel_pad"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("io_entry missing/invalid channel_pad: %r" % (exc,)) from exc
    if a.shape != lshape:
        # allow f16 input with same logical shape
        if a.shape == lshape:
            pass
        else:
            raise ValueError("input shape %r != logical shape %r" % (a.shape, lshape))
    if len(lshape) == 4:
        if io_entry.get("logical_layout") == "NHWC":
            N, H, W, C = lshape
            phys = np.zeros((N, H, W, Cp), dtype=np.float16)
            phys[..., :C] = a.astype(np.float16)
        else:
            N, C, H, W = lshape
            phys = np.zeros((N, H, W, Cp), dtype=np.float16)
            phys[..., :C] = np.transpose(a, (0, 2, 3, 1)).astype(np.float16)
    elif len(lshape) == 2:
        N, C = lshape
        phys = np.zeros((N, Cp), dtype=np.float16)
        phys[:, :C] = a.astype(np.float16)
    elif len(lshape) == 3:
        if io_entry.get("logical_layout") == "NCL":
            # Conv1d rank-3 NCL logical [N,C,L] -> physical NHWC [N,1,L,Cp]
            # (channel last, Cp-C zero pad). Transpose NCL -> NLC then write
            # into phys[:, 0, :, :C]; padding columns stay zero.
            N, C, L, Cp = _ncl_rank3(io_entry, lshape)
            phys = np.zeros((N, 1, L, Cp), dtype=np.float16)
            phys[:, 0, :, :C] = np.transpose(a, (0, 2, 1)).astype(np.float16)
        else:
            # legacy rank-3 NLC ("linear" or missing logical_layout)
            N, L, C = lshape
            phys = np.zeros((N, L, Cp), dtype=np.float16)
            phys[:, :, :C] = a.astype(np.float16)
    else:
        raise ValueError("unsupported rank")
    return np.frombuffer(phys.astype("<f2").tobytes(), dtype=np.uint8).copy()


def unpack_output(io_entry: Dict[str, Any], raw: np.ndarray) -> np.ndarray:
    """Host-side helper: physical f16 bytes -> logical f32 array (NCHW/NHWC/NLC/NC)."""
    try:
        lshape = tuple(int(x) for x in io_entry["logical_shape"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("io_entry missing/invalid logical_shape: %r" % (exc,)) from exc
    try:
        Cp = int(io_entry["channel_pad"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("io_entry missing/invalid channel_pad: %r" % (exc,)) from exc
    if len(lshape) == 4:
        if io_entry.get("logical_layout") == "NHWC":
            N, H, W, C = lshape
            phys = np.frombuffer(np.asarray(raw, dtype=np.uint8)[: N * H * W * Cp * 2].tobytes(),
                                 dtype="<f2").reshape(N, H, W, Cp)
            out = phys[..., :C].astype(np.float32)
        else:
            N, C, H, W = lshape
            phys = np.frombuffer(np.asarray(raw, dtype=np.uint8)[: N * H * W * Cp * 2].tobytes(),
                                 dtype="<f2").reshape(N, H, W, Cp)
            out = np.transpose(phys[..., :C].astype(np.float32), (0, 3, 1, 2))
        return np.ascontiguousarray(out)
    if len(lshape) == 2:
        N, C = lshape
        phys = np.frombuffer(np.asarray(raw, dtype=np.uint8)[: N * Cp * 2].tobytes(),
                             dtype="<f2").reshape(N, Cp)
        return np.ascontiguousarray(phys[:, :C].astype(np.float32))
    if len(lshape) == 3:
        if io_entry.get("logical_layout") == "NCL":
            # physical NHWC [N,1,L,Cp] -> logical NCL [N,C,L] f32: strip pad,
            # transpose back, contiguous.
            N, C, L, Cp = _ncl_rank3(io_entry, lshape)
            phys = np.frombuffer(np.asarray(raw, dtype=np.uint8)[: N * 1 * L * Cp * 2].tobytes(),
                                 dtype="<f2").reshape(N, 1, L, Cp)
            out = np.transpose(phys[:, 0, :, :C].astype(np.float32), (0, 2, 1))
            return np.ascontiguousarray(out)
        N, L, C = lshape
        phys = np.frombuffer(np.asarray(raw, dtype=np.uint8)[: N * L * Cp * 2].tobytes(),
                             dtype="<f2").reshape(N, L, Cp)
        return np.ascontiguousarray(phys[:, :, :C].astype(np.float32))
    raise ValueError("unsupported rank")


# --------------------------------------------------------------------- CLI
def main(argv: Optional[Sequence[str]] = None) -> int:
    import xmnpu_onnx_importer as imp
    ap = argparse.ArgumentParser(description="Lower an ONNX model / Graph IR v2 graph to legacy xkg IR (P1)")
    ap.add_argument("model", help="ONNX model path")
    ap.add_argument("--shape", action="append", default=[], help="input shape NAME=D0xD1...")
    ap.add_argument("--default-batch", type=int, default=None)
    ap.add_argument("--default-dims", action="append", default=[])
    ap.add_argument("--out", default=None, help="write lowering JSON summary here")
    args = ap.parse_args(argv)
    try:
        from xmnpu_onnx_importer import parse_shape_spec, parse_default_dims
        shape = parse_shape_spec(args.shape) if args.shape else None
        dims = parse_default_dims(args.default_dims) if args.default_dims else None
        g = imp.import_onnx(args.model, shape=shape, default_batch=args.default_batch,
                            default_dims=dims, fold_constants=True)
        res = lower_graph(g, precision="f16")
    except XmnpuError as exc:
        print(exc.format(), file=sys.stderr)
        return 2
    doc = res.to_dict()
    txt = json.dumps(doc, ensure_ascii=False, indent=2, default=str)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(txt + "\n")
    else:
        print(txt)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
