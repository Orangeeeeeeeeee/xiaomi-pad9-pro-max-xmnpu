#!/usr/bin/env python3
"""xmnpu_passes.py — Graph IR v2 通用优化 passes（P3，opt-in）。

设计目标（见 notes/xmnpu-p3-passes.md）：

* 不改变默认行为：只有调用方显式启用（`optimize_graph` / `xmnpu_compile --opt`）时才改写图。
* 每条改写都必须**逐位安全（bit-exact）**或有明确证明；不确定的常量折叠直接跳过并计数，
  绝不“近似”。规则保守，宁可少优化。
* 所有 pass 都是确定性的（不依赖 dict 顺序之外的随机量、不依赖墙钟），同一输入多次运行结果一致。
* 诊断统一为 `xmnpu_ir.Diagnostic`（E_* 码），不静默忽略错误。

Passes
------
fold      常量折叠：仅折叠白名单 op（Add/Sub/Mul/Neg/Abs/Relu/Max/Min/Clip + 结构 op
          Reshape/Flatten/Transpose/Squeeze/Unsqueeze/Concat/Split/Slice/Identity/Dropout）。
          f16/浮点运算用 numpy 原生 dtype 运算（f16 原生舍入）；任何非有限值（NaN/Inf）、
          可能产生 ±0 符号歧义的 Max/Min/Relu/Clip 均跳过折叠。汇总/片大小超限也跳过。
simplify  代数化简（逐位精确规则）：x+(-0.0)（浮点，加 -0 恒等；+0.0 会改变 -0 符号故不化简）、
          整数 x+0 / x-0；浮点 x-(+0.0)；x*1；x/1；Relu(Relu(x))；Neg(Neg(x))。
          Transpose(p)∘Transpose(p⁻¹) 对消（仅第二节点输出非图输出，保留中间消费者/
          图输出/形状类型与 layout 一致）；Max(x,x)/Min(x,x) 幂等（同操作数且输出非图输出，
          覆盖整数与 f16/f32/f64；同操作数 NaN payload/±0 按本仓 numpy 参考语义逐位保持，
          fp8/bool 不启用）；Abs(Abs(x))→Abs(x)。
identity  恒等 reshape/squeeze/unsqueeze/flatten/transpose(单位 perm)/单输入 Concat/单输出 Split
          消除（仅当输入输出 shape/dtype 完全一致，且输出不是图输出）。
fuse      点式链融合：把连续可融合点式 op（同 shape/dtype、中间值单消费者且非图输出）折成单个
          `FusedPointwise` 内部 IR 节点（attrs 保存原始子 op 链与值元数据）。`expand_fused`
          可无损还原成原节点序列（用于当前 lowering；融合内核发射留给后续 P2/P3 后端）。
conv_affine  Conv→[BatchNormalization]→[Mul(per-channel const)]→[Add(per-channel const)]
           折叠进 Conv 权重/偏置（f32 计算，替换后的 f32/f16 常量在 lowering 中只做一次 f16
           舍入）。默认不在 DEFAULT_PASSES 中：opt-in（`--passes ...conv_affine`）。
           数值契约：与原链（Conv f16 + lowering 的 post-BN 折入 + f16 Mul/Add）**不逐位一致**，
           而是减少 f16 舍入次数、更接近 f32 参考；需用 local golden 对比验证（densenet121）。
dce       死代码消除：从图输出反向可达性删除死节点与死值（含死常量）。
verify    shape/type 校验（不修改图）：`verify_shapes(graph)` 返回 Diagnostic 列表。

CRITICAL 语义说明
----------------
* 若节点输出是图输出，fold/simplify/identity 均跳过该节点（保持图输出名字/语义/lowering 约定）。
* `fuse` 的中间值会被 DCE 删除，但 `FusedPointwise.attrs["ops"]` 存有每个子 op 的输出值元数据，
  `expand_fused` 会按需重建这些 Value。
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import sys
import time
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

_TOOLS_DIR = os.path.dirname(os.path.abspath(__file__))
if _TOOLS_DIR not in sys.path:
    sys.path.insert(0, _TOOLS_DIR)

import xmnpu_ir as IR  # noqa: E402

PASSES_VERSION = "1.0"
FUSED_OP = "FusedPointwise"

PASS_NAMES = ("fold", "simplify", "identity", "fuse", "conv_affine", "qdq_conv", "dce")
DEFAULT_PASSES = ("fold", "simplify", "identity", "fuse", "dce")
# conv_affine must run before fuse: otherwise the Conv->BN->Mul->Add chain is
# already collapsed into a FusedPointwise node and the affine fold cannot see it.
AFFINE_PASSES = ("fold", "simplify", "identity", "conv_affine", "fuse", "dce")

FOLD_DEFAULT_MAX_ELEMS = 1 << 20

# -------- fold whitelists ------------------------------------------------
_FOLD_BINARY = {"Add", "Sub", "Mul", "Max", "Min"}
_FOLD_UNARY = {"Neg", "Abs", "Relu"}
_FOLD_STRUCT = {"Reshape", "Flatten", "Transpose", "Squeeze", "Unsqueeze",
                "Concat", "Split", "Slice", "Identity", "Dropout"}
_FOLD_OPS = _FOLD_BINARY | _FOLD_UNARY | _FOLD_STRUCT | {"Clip"}

# -------- fuse whitelists (TileIR/点式后端可表达的点式 op) ---------------
FUSABLE_UNARY = {
    "Relu", "Neg", "Abs", "Clip", "LeakyRelu", "Exp", "Sigmoid", "Tanh",
    "Sqrt", "Reciprocal", "Sign", "Floor", "Ceil", "Round", "Sin", "Cos",
    "Softplus", "HardSigmoid", "HardSwish", "Elu", "Selu", "Identity", "Dropout",
}
FUSABLE_BINARY = {"Add", "Sub", "Mul", "Div", "Min", "Max", "Pow"}
FUSABLE_TERNARY = {"Where"}
FUSABLE_OPS = FUSABLE_UNARY | FUSABLE_BINARY | FUSABLE_TERNARY


# ===========================================================================
# small helpers
# ===========================================================================

def _diag(code: str, msg: str, *, node: Optional[str] = None, op: Optional[str] = None,
          hint: Optional[str] = None) -> IR.Diagnostic:
    return IR.Diagnostic(code, msg, node=node, op=op, hint=hint)


def _node_label(nd: IR.Node, idx: int) -> str:
    return nd.name or "%s_%d" % (nd.op, idx)


def _canonical_dt(name: Any) -> Optional[str]:
    if isinstance(name, str):
        dt = IR.canonical_dtype(name)
        return dt if dt in IR.DTYPES else None
    return None


def clone_graph(graph: IR.Graph) -> IR.Graph:
    """Deep-copy a Graph IR v2 graph without reordering nodes."""
    return IR.Graph(
        name=graph.name,
        nodes=[IR.Node(op=n.op, inputs=list(n.inputs), outputs=list(n.outputs),
                       attrs=copy.deepcopy(n.attrs), name=n.name, domain=n.domain)
               for n in graph.nodes],
        values={k: IR.Value(name=v.name, dtype=v.dtype, shape=tuple(v.shape),
                            layout=v.layout,
                            const=(None if v.const is None else bytes(v.const)),
                            meta=copy.deepcopy(v.meta))
                for k, v in graph.values.items()},
        inputs=list(graph.inputs),
        outputs=list(graph.outputs),
        opset=graph.opset,
        metadata=copy.deepcopy(graph.metadata),
        ir_version=graph.ir_version,
        doc_string=graph.doc_string,
    )


def _const_array(graph: IR.Graph, name: Optional[str]) -> Optional[np.ndarray]:
    if not name:
        return None
    v = graph.values.get(name)
    if v is None or v.const is None:
        return None
    try:
        return IR.bytes_to_array(v.const, v.dtype, v.shape)
    except Exception:
        return None


def _const_list(graph: IR.Graph, name: Optional[str]) -> Optional[List[int]]:
    arr = _const_array(graph, name)
    if arr is None:
        return None
    try:
        return [int(x) for x in np.asarray(arr).reshape(-1).tolist()]
    except Exception:
        return None


def _norm_axis(axis: Any, rank: int) -> int:
    a = int(axis)
    if a < 0:
        a += rank
    return a


def _broadcast_shapes(a: Sequence[int], b: Sequence[int]) -> Optional[Tuple[int, ...]]:
    a = [int(x) for x in a]
    b = [int(x) for x in b]
    n = max(len(a), len(b))
    a = [1] * (n - len(a)) + a
    b = [1] * (n - len(b)) + b
    out: List[int] = []
    for x, y in zip(a, b):
        if x == y:
            out.append(x)
        elif x == 1:
            out.append(y)
        elif y == 1:
            out.append(x)
        else:
            return None
    return tuple(out)


def _broadcast_many(shapes: Sequence[Sequence[int]]) -> Optional[Tuple[int, ...]]:
    cur: Tuple[int, ...] = ()
    for s in shapes:
        cur = _broadcast_shapes(cur, s)  # type: ignore[assignment]
        if cur is None:
            return None
    return cur


def _resolve_reshape_shape(target: Sequence[int], in_shape: Sequence[int]) -> Optional[Tuple[int, ...]]:
    tgt = [int(x) for x in target]
    in_shape = [int(x) for x in in_shape]
    out: List[int] = []
    for i, d in enumerate(tgt):
        if d == 0 and i < len(in_shape):
            out.append(in_shape[i])
        else:
            out.append(d)
    neg = [i for i, x in enumerate(out) if x == -1]
    if len(neg) > 1:
        return None
    if len(out) > IR.MAX_RANK or any(x < -1 for x in out):
        return None
    known = 1
    for x in out:
        if x != -1:
            known *= x
    total = IR.numel_of(in_shape)
    if neg:
        if known == 0:
            if total != 0:
                return None
            out[neg[0]] = 0
        else:
            if total % known != 0:
                return None
            out[neg[0]] = total // known
    if any(x < 0 for x in out) or IR.numel_of(out) != total:
        return None
    return tuple(out)


def _slice_slices(in_shape: Sequence[int], starts: Sequence[int], ends: Sequence[int],
                  axes: Optional[Sequence[int]], steps: Optional[Sequence[int]],
                  lengths: Optional[Sequence[int]] = None) -> Optional[List[slice]]:
    """Build per-axis numpy slices mirroring the ONNX reference Slice semantics.

    Starts/ends/steps follow Python/numpy slice normalization (negative indices
    relative to dim; huge INT_MIN/INT_MAX sentinels work as in the ONNX
    reference implementation).  ``lengths`` (if given) overrides ends.
    """
    rank = len(in_shape)
    if len(starts) != len(ends):
        return None
    n = len(starts)
    if axes is None:
        axes = list(range(n))
    if steps is None:
        steps = [1] * n
    if len(axes) != n or len(steps) != n:
        return None
    if lengths is not None and len(lengths) != n:
        return None
    slices: List[slice] = [slice(0, int(d), 1) for d in in_shape]
    for i in range(n):
        ax = _norm_axis(axes[i], rank)
        if ax < 0 or ax >= rank:
            return None
        dim = int(in_shape[ax])
        st = int(steps[i])
        if st == 0:
            return None
        s = int(starts[i])
        e = int(ends[i])
        if lengths is not None and int(lengths[i]) >= 0:
            ln = int(lengths[i])
            s2 = s + dim if s < 0 else s
            e = s2 + ln * st
        slices[ax] = slice(s, e, st)
    return slices


def _slice_out_shape(in_shape: Sequence[int], slices: Sequence[slice]) -> Tuple[int, ...]:
    out = []
    for dim, sl in zip(in_shape, slices):
        out.append(len(range(*sl.indices(int(dim)))))
    return tuple(out)


def verify_shapes(graph: IR.Graph, *, check_graph: bool = True,
                  report: Optional[Dict[str, Any]] = None) -> List[IR.Diagnostic]:
    """Validate Graph IR v2 shapes/dtypes for every node; returns diagnostics.

    Unknown operators (no shape rule) are listed in ``report["unchecked_ops"]``
    instead of being rejected (so future IR op additions remain checkable by
    ``graph.verify()`` without false positives here).
    """
    diags: List[IR.Diagnostic] = []
    if not isinstance(graph, IR.Graph):
        return [_diag("E_GRAPH", "verify_shapes expects a Graph object")]
    if check_graph:
        diags.extend(graph.verify())
    rep: Dict[str, Any] = {"checked_nodes": 0, "unchecked_ops": [], "checked_ops": {}}
    if report is not None:
        report.update(rep)

    def add(code: str, msg: str, nd: IR.Node, idx: int, hint: Optional[str] = None) -> None:
        diags.append(_diag(code, msg, node=_node_label(nd, idx), op=nd.op, hint=hint))

    def expect(nd: IR.Node, idx: int, out_name: str, *, shape: Any = None,
               dtype: Any = None, what: str = "") -> None:
        v = graph.values.get(out_name)
        if v is None:
            return
        if shape is not None:
            sh = tuple(int(x) for x in shape)
            if tuple(int(x) for x in v.shape) != sh:
                add("E_SHAPE_INFER",
                    "%soutput %r declared shape %r != inferred %r%s"
                    % (("%s: " % nd.op), out_name, tuple(v.shape), sh,
                       (" (" + what + ")") if what else ""), nd, idx)
        if dtype is not None:
            dt = _canonical_dt(dtype)
            if dt is not None and v.dtype != dt:
                add("E_DTYPE",
                    "%s output %r declared dtype %r != inferred %r%s"
                    % (nd.op, out_name, v.dtype, dt, (" (" + what + ")") if what else ""),
                    nd, idx)

    def vals_of(nd: IR.Node, idx: int) -> List[Optional[IR.Value]]:
        out: List[Optional[IR.Value]] = []
        for name in nd.inputs:
            if not name:
                out.append(None)
                continue
            v = graph.values.get(name)
            if v is None:
                out.append(None)
            else:
                out.append(v)
        return out

    for idx, nd in enumerate(graph.nodes):
        if not isinstance(nd, IR.Node):
            continue
        op = nd.op
        ins = vals_of(nd, idx)
        outs = [graph.values.get(o) for o in nd.outputs]
        if any(v is None for v in outs):
            # Graph.verify already reports missing output values
            continue

        def need_inputs(n: int) -> bool:
            if len(ins) < n or any(ins[i] is None for i in range(n)):
                add("E_GRAPH", "%s node %r requires %d input(s), got %d"
                    % (op, _node_label(nd, idx), n, len(ins)), nd, idx)
                return False
            return True

        def out0() -> Optional[IR.Value]:
            return outs[0] if outs else None

        rep["checked_nodes"] += 1
        rep["checked_ops"][op] = rep["checked_ops"].get(op, 0) + 1
        o0 = nd.outputs[0] if nd.outputs else None
        v0 = out0()
        handled = True

        try:
            if op in ("Identity", "Dropout"):
                if need_inputs(1):
                    expect(nd, idx, o0, shape=ins[0].shape, dtype=ins[0].dtype)
                    for k in range(1, len(nd.outputs)):
                        expect(nd, idx, nd.outputs[k], shape=ins[0].shape)
            elif op in ("Softmax", "LogSoftmax", "LRN", "InstanceNormalization",
                        "BatchNormalization"):
                if not need_inputs(1):
                    pass
                else:
                    x = ins[0]
                    if op == "BatchNormalization" and len(ins) >= 5 and all(ins[i] is not None for i in range(5)):
                        c = int(x.shape[1]) if len(x.shape) >= 2 else None
                        for i, nm in ((1, "scale"), (2, "B"), (3, "mean"), (4, "var")):
                            sh = tuple(ins[i].shape)
                            if c is not None and sh not in ((c,),) and sh != (1,):
                                add("E_SHAPE_INFER",
                                    "BatchNormalization %s shape %r != (%d,)" % (nm, sh, c),
                                    nd, idx)
                    if op == "InstanceNormalization" and len(ins) >= 3 and ins[1] is not None and ins[2] is not None:
                        c = int(x.shape[1]) if len(x.shape) >= 2 else None
                        for i, nm in ((1, "scale"), (2, "B")):
                            if ins[i] is not None and c is not None and tuple(ins[i].shape) != (c,):
                                add("E_SHAPE_INFER",
                                    "InstanceNormalization %s shape %r != (%d,)"
                                    % (nm, tuple(ins[i].shape), c), nd, idx)
                    expect(nd, idx, o0, shape=x.shape, dtype=x.dtype)
            elif op == "Cast":
                if need_inputs(1):
                    to = nd.attrs.get("to")
                    dt = _canonical_dt(to)
                    if dt is None and isinstance(to, int):
                        dt = IR.ONNX_ELEM_TO_DTYPE.get(int(to))
                    expect(nd, idx, o0, shape=ins[0].shape, dtype=dt)
            elif op in ("Abs", "Neg", "Relu", "Sigmoid", "Tanh", "Exp", "Log", "Sqrt",
                        "Floor", "Ceil", "Reciprocal", "Sign", "Round", "Sin", "Cos",
                        "Softplus", "HardSigmoid", "HardSwish", "Elu", "Selu", "LeakyRelu"):
                if need_inputs(1):
                    x = ins[0]
                    if op in ("Exp", "Log", "Sqrt", "Sigmoid", "Tanh", "Sin", "Cos",
                              "Softplus", "Reciprocal") and IR.dtype_info(x.dtype).kind != "float":
                        add("E_DTYPE", "%s requires floating input, got %r" % (op, x.dtype),
                            nd, idx)
                    expect(nd, idx, o0, shape=x.shape, dtype=x.dtype)
            elif op == "Clip":
                if need_inputs(1):
                    x = ins[0]
                    expect(nd, idx, o0, shape=x.shape, dtype=x.dtype)
                    for k in (1, 2):
                        if k < len(ins) and ins[k] is not None:
                            if tuple(ins[k].shape) not in ((), (1,)):
                                add("E_SHAPE_INFER",
                                    "Clip bound input %d must be scalar, got shape %r"
                                    % (k, tuple(ins[k].shape)), nd, idx)
            elif op in ("Min", "Max"):
                if len(ins) < 2 or any(v is None for v in ins):
                    add("E_GRAPH", "%s node %r requires at least 2 non-empty inputs, got %d"
                        % (op, _node_label(nd, idx), len(ins)), nd, idx)
                else:
                    first = ins[0]
                    for k, v in enumerate(ins[1:], 1):
                        if v.dtype != first.dtype:
                            add("E_DTYPE", "%s input %d dtype %s != input 0 dtype %s"
                                % (op, k, v.dtype, first.dtype), nd, idx)
                    bs = _broadcast_many([v.shape for v in ins])
                    if bs is None:
                        add("E_SHAPE_INFER", "%s inputs %r are not broadcastable"
                            % (op, [tuple(v.shape) for v in ins]), nd, idx)
                    else:
                        expect(nd, idx, o0, shape=bs, dtype=first.dtype)
            elif op in ("Add", "Sub", "Mul", "Div", "Pow"):
                if need_inputs(2):
                    a, b = ins[0], ins[1]
                    if a.dtype != b.dtype:
                        add("E_DTYPE", "%s requires matching input dtypes, got %s vs %s"
                            % (op, a.dtype, b.dtype), nd, idx)
                    bs = _broadcast_shapes(a.shape, b.shape)
                    if bs is None:
                        add("E_SHAPE_INFER", "%s inputs %r and %r are not broadcastable"
                            % (op, tuple(a.shape), tuple(b.shape)), nd, idx)
                    else:
                        expect(nd, idx, o0, shape=bs, dtype=a.dtype)
            elif op == "Where":
                if need_inputs(3):
                    c, x, y = ins[0], ins[1], ins[2]
                    if x.dtype != y.dtype:
                        add("E_DTYPE", "Where x/y dtype mismatch: %s vs %s" % (x.dtype, y.dtype),
                            nd, idx)
                    bs = _broadcast_many([c.shape, x.shape, y.shape])
                    if bs is None:
                        add("E_SHAPE_INFER", "Where inputs are not broadcastable: %r %r %r"
                            % (tuple(c.shape), tuple(x.shape), tuple(y.shape)), nd, idx)
                    else:
                        expect(nd, idx, o0, shape=bs, dtype=x.dtype)
            elif op == "MatMul":
                if need_inputs(2):
                    a, b = ins[0], ins[1]
                    sa, sb = tuple(a.shape), tuple(b.shape)
                    if len(sa) < 1 or len(sb) < 1:
                        add("E_SHAPE_INFER", "MatMul requires rank >= 1 inputs", nd, idx)
                    else:
                        if len(sa) == 1 and len(sb) == 1:
                            if sa[0] != sb[0]:
                                add("E_SHAPE_INFER", "MatMul inner dims %d != %d" % (sa[0], sb[0]),
                                    nd, idx)
                            out_sh = ()
                        elif len(sa) == 1:
                            if sa[0] != sb[-2]:
                                add("E_SHAPE_INFER", "MatMul inner dims %d != %d" % (sa[0], sb[-2]),
                                    nd, idx)
                            out_sh = sb[:-2] + (sb[-1],)
                        elif len(sb) == 1:
                            if sa[-1] != sb[0]:
                                add("E_SHAPE_INFER", "MatMul inner dims %d != %d" % (sa[-1], sb[0]),
                                    nd, idx)
                            out_sh = sa[:-1]
                        else:
                            if sa[-1] != sb[-2]:
                                add("E_SHAPE_INFER", "MatMul inner dims %d != %d" % (sa[-1], sb[-2]),
                                    nd, idx)
                            batch = _broadcast_shapes(sa[:-2], sb[:-2])
                            if batch is None:
                                add("E_SHAPE_INFER", "MatMul batch dims %r vs %r not broadcastable"
                                    % (sa[:-2], sb[:-2]), nd, idx)
                                batch = ()
                            out_sh = batch + (sa[-2], sb[-1])
                        if a.dtype != b.dtype:
                            add("E_DTYPE", "MatMul dtype mismatch: %s vs %s" % (a.dtype, b.dtype),
                                nd, idx)
                        expect(nd, idx, o0, shape=out_sh, dtype=a.dtype)
            elif op == "Gemm":
                if need_inputs(2):
                    a, b = ins[0], ins[1]
                    if len(a.shape) != 2 or len(b.shape) != 2:
                        add("E_SHAPE_INFER", "Gemm requires rank-2 A/B, got %r and %r"
                            % (tuple(a.shape), tuple(b.shape)), nd, idx)
                    else:
                        ta = bool(nd.attrs.get("transA", 0))
                        tb = bool(nd.attrs.get("transB", 0))
                        mm, kk = (a.shape[1], a.shape[0]) if ta else (a.shape[0], a.shape[1])
                        kk2, nn = (b.shape[1], b.shape[0]) if tb else (b.shape[0], b.shape[1])
                        if kk != kk2:
                            add("E_SHAPE_INFER", "Gemm K dims %d != %d" % (kk, kk2), nd, idx)
                        c = ins[2] if len(ins) >= 3 else None
                        if c is not None:
                            cb = _broadcast_shapes((mm, nn), c.shape)
                            if cb is None or tuple(cb) != (mm, nn):
                                add("E_SHAPE_INFER", "Gemm C shape %r not broadcastable to (%d,%d)"
                                    % (tuple(c.shape), mm, nn), nd, idx)
                        expect(nd, idx, o0, shape=(mm, nn), dtype=a.dtype)
            elif op in ("Conv", "QLinearConv"):
                if op == "Conv":
                    ok = need_inputs(2)
                    x = ins[0] if ok else None
                    w = ins[1] if ok else None
                    bias = ins[2] if len(ins) >= 3 else None
                    bias_idx = 2
                    out_dtype = x.dtype if ok else None
                else:
                    ok = len(ins) >= 4 and all(ins[i] is not None for i in (0, 3))
                    if not ok:
                        add("E_GRAPH", "QLinearConv requires inputs x,w", nd, idx)
                    x = ins[0] if ok else None
                    w = ins[3] if ok else None
                    bias = ins[8] if len(ins) >= 9 else None
                    bias_idx = 8
                    zp = ins[7] if len(ins) >= 8 else None
                    out_dtype = zp.dtype if zp is not None else "u8"
                if ok and x is not None and w is not None:
                    if len(x.shape) != 4:
                        add("E_SHAPE_INFER", "%s requires NCHW rank-4 input, got %r"
                            % (op, tuple(x.shape)), nd, idx)
                    elif len(w.shape) != 4:
                        add("E_SHAPE_INFER", "%s requires OIHW rank-4 weight, got %r"
                            % (op, tuple(w.shape)), nd, idx)
                    else:
                        n, c, h, ww = (int(v) for v in x.shape)
                        oc, cg, kh, kw = (int(v) for v in w.shape)
                        group = int(nd.attrs.get("group", 1))
                        if group <= 0 or c % group != 0:
                            add("E_SHAPE_INFER", "%s group %d does not divide C=%d"
                                % (op, group, c), nd, idx)
                        if cg != c // group:
                            add("E_SHAPE_INFER", "%s weight C/group %d != input C/group %d"
                                % (op, cg, c // group), nd, idx)
                        ks = nd.attrs.get("kernel_shape")
                        if ks is not None and tuple(int(v) for v in ks) != (kh, kw):
                            add("E_SHAPE_INFER", "%s kernel_shape %r != weight %r"
                                % (op, tuple(ks), (kh, kw)), nd, idx)
                        strides = [int(v) for v in (nd.attrs.get("strides") or [1, 1])]
                        dils = [int(v) for v in (nd.attrs.get("dilations") or [1, 1])]
                        pads = nd.attrs.get("pads")
                        pads = [int(v) for v in pads] if pads is not None else [0, 0, 0, 0]
                        auto_pad = str(nd.attrs.get("auto_pad", "NOTSET") or "NOTSET")
                        if len(strides) != 2 or len(dils) != 2 or len(pads) != 4:
                            add("E_ATTR_VALUE", "%s bad strides/dilations/pads" % op, nd, idx)
                        else:
                            outs_hw = []
                            for dim_i, k_i, s_i, d_i, pad0, pad1 in (
                                (h, kh, strides[0], dils[0], pads[0], pads[2]),
                                (ww, kw, strides[1], dils[1], pads[1], pads[3]),
                            ):
                                if auto_pad in ("SAME_UPPER", "SAME_LOWER"):
                                    outs_hw.append(int(math.ceil(dim_i / s_i)))
                                elif auto_pad == "VALID":
                                    outs_hw.append((dim_i - (d_i * (k_i - 1) + 1)) // s_i + 1)
                                else:
                                    outs_hw.append((dim_i + pad0 + pad1 - (d_i * (k_i - 1) + 1)) // s_i + 1)
                            if any(o <= 0 for o in outs_hw):
                                add("E_SHAPE_INFER", "%s non-positive output spatial %r"
                                    % (op, tuple(outs_hw)), nd, idx)
                            if bias is not None and tuple(bias.shape) not in ((oc,), (1,)):
                                add("E_SHAPE_INFER", "%s bias shape %r != (%d,)"
                                    % (op, tuple(bias.shape), oc), nd, idx)
                            expect(nd, idx, o0, shape=(n, oc, outs_hw[0], outs_hw[1]),
                                   dtype=out_dtype)
            elif op in ("MaxPool", "AveragePool"):
                if need_inputs(1):
                    x = ins[0]
                    if len(x.shape) < 3:
                        add("E_SHAPE_INFER", "%s requires rank >= 3 input" % op, nd, idx)
                    else:
                        sp = len(x.shape) - 2
                        ks = nd.attrs.get("kernel_shape")
                        if ks is None or len(ks) != sp:
                            add("E_ATTR_VALUE", "%s kernel_shape %r invalid" % (op, ks), nd, idx)
                        else:
                            strides = [int(v) for v in (nd.attrs.get("strides") or [1] * sp)]
                            dils = [int(v) for v in (nd.attrs.get("dilations") or [1] * sp)]
                            pads = nd.attrs.get("pads")
                            pads = [int(v) for v in pads] if pads is not None else [0] * (2 * sp)
                            auto_pad = str(nd.attrs.get("auto_pad", "NOTSET") or "NOTSET")
                            ceil_mode = bool(nd.attrs.get("ceil_mode", 0))
                            if len(strides) != sp or len(dils) != sp or len(pads) != 2 * sp:
                                add("E_ATTR_VALUE", "%s bad strides/dilations/pads" % op, nd, idx)
                            else:
                                out_sp = []
                                for j in range(sp):
                                    dim = int(x.shape[2 + j])
                                    k = int(ks[j])
                                    eff = dils[j] * (k - 1) + 1
                                    if auto_pad in ("SAME_UPPER", "SAME_LOWER"):
                                        o = int(math.ceil(dim / strides[j]))
                                    elif auto_pad == "VALID":
                                        num = dim - eff
                                        o = (int(math.ceil(num / strides[j])) if ceil_mode
                                             else num // strides[j]) + 1
                                    else:
                                        num = dim + pads[j] + pads[j + sp] - eff
                                        o = (int(math.ceil(num / strides[j])) if ceil_mode
                                             else num // strides[j]) + 1
                                    out_sp.append(o)
                                expect(nd, idx, o0, shape=tuple(x.shape[:2]) + tuple(out_sp),
                                       dtype=x.dtype)
            elif op in ("GlobalAveragePool", "GlobalMaxPool"):
                if need_inputs(1):
                    x = ins[0]
                    if len(x.shape) < 3:
                        add("E_SHAPE_INFER", "%s requires rank >= 3 input" % op, nd, idx)
                    else:
                        expect(nd, idx, o0, shape=tuple(x.shape[:2]) + (1,) * (len(x.shape) - 2),
                               dtype=x.dtype)
            elif op == "Concat":
                if not need_inputs(1):
                    pass
                else:
                    axis = nd.attrs.get("axis", 0)
                    in_vals = [v for v in ins if v is not None]
                    r = len(in_vals[0].shape)
                    ax = _norm_axis(axis, r)
                    if ax < 0 or ax >= r:
                        add("E_ATTR_VALUE", "Concat axis %r out of range for rank %d" % (axis, r),
                            nd, idx)
                    else:
                        ok = True
                        total = 0
                        for v in in_vals:
                            if len(v.shape) != r:
                                add("E_SHAPE_INFER", "Concat input rank %d != %d"
                                    % (len(v.shape), r), nd, idx)
                                ok = False
                                break
                            if any(int(v.shape[k]) != int(in_vals[0].shape[k])
                                   for k in range(r) if k != ax):
                                add("E_SHAPE_INFER", "Concat non-axis dims mismatch: %r vs %r"
                                    % (tuple(v.shape), tuple(in_vals[0].shape)), nd, idx)
                                ok = False
                                break
                            if v.dtype != in_vals[0].dtype:
                                add("E_DTYPE", "Concat dtype mismatch: %s vs %s"
                                    % (v.dtype, in_vals[0].dtype), nd, idx)
                                ok = False
                            total += int(v.shape[ax])
                        if ok:
                            shp = list(in_vals[0].shape)
                            shp[ax] = total
                            expect(nd, idx, o0, shape=shp, dtype=in_vals[0].dtype)
            elif op == "Split":
                if need_inputs(1):
                    x = ins[0]
                    r = len(x.shape)
                    ax = _norm_axis(nd.attrs.get("axis", 0), r)
                    if ax < 0 or ax >= r:
                        add("E_ATTR_VALUE", "Split axis %r out of range for rank %d"
                            % (nd.attrs.get("axis", 0), r), nd, idx)
                    else:
                        dim = int(x.shape[ax])
                        split = nd.attrs.get("split")
                        if split is None and len(ins) >= 2 and ins[1] is not None:
                            split = _const_list(graph, nd.inputs[1])
                        if split is None:
                            nout = len(nd.outputs)
                            if nout <= 0 or dim % nout != 0:
                                add("E_SHAPE_INFER", "Split dim %d not divisible by %d outputs"
                                    % (dim, nout), nd, idx)
                            else:
                                split = [dim // nout] * nout
                        split = [int(v) for v in split]
                        if len(split) != len(nd.outputs):
                            add("E_ATTR_VALUE", "Split sizes %r vs %d outputs"
                                % (split, len(nd.outputs)), nd, idx)
                        elif sum(split) != dim:
                            add("E_SHAPE_INFER", "Split sizes %r sum %d != dim %d"
                                % (split, sum(split), dim), nd, idx)
                        else:
                            for oname, sz in zip(nd.outputs, split):
                                shp = list(x.shape)
                                shp[ax] = int(sz)
                                expect(nd, idx, oname, shape=shp, dtype=x.dtype)
            elif op == "Slice":
                if need_inputs(1):
                    x = ins[0]
                    attrs = nd.attrs
                    starts = attrs.get("starts")
                    ends = attrs.get("ends")
                    if starts is None and len(ins) >= 2 and ins[1] is not None:
                        starts = _const_list(graph, nd.inputs[1])
                    if ends is None and len(ins) >= 3 and ins[2] is not None:
                        ends = _const_list(graph, nd.inputs[2])
                    axes = attrs.get("axes")
                    if axes is None and len(ins) >= 4 and ins[3] is not None:
                        axes = _const_list(graph, nd.inputs[3])
                    steps = attrs.get("steps")
                    if steps is None and len(ins) >= 5 and ins[4] is not None:
                        steps = _const_list(graph, nd.inputs[4])
                    lengths = attrs.get("lengths")
                    if starts is None or ends is None:
                        add("E_DYNAMIC_SHAPE", "Slice starts/ends must be static const",
                            nd, idx)
                    else:
                        slices = _slice_slices(x.shape, starts, ends, axes, steps, lengths)
                        if slices is None:
                            add("E_ATTR_VALUE", "Slice attrs invalid: starts=%r ends=%r axes=%r steps=%r"
                                % (starts, ends, axes, steps), nd, idx)
                        else:
                            expect(nd, idx, o0, shape=_slice_out_shape(x.shape, slices),
                                   dtype=x.dtype)
            elif op == "Gather":
                if need_inputs(2):
                    data, indices = ins[0], ins[1]
                    r = len(data.shape)
                    ax = _norm_axis(nd.attrs.get("axis", 0), r)
                    if ax < 0 or ax >= r:
                        add("E_ATTR_VALUE", "Gather axis out of range", nd, idx)
                    else:
                        if IR.dtype_info(indices.dtype).kind != "int":
                            add("E_DTYPE", "Gather indices must be integer, got %r"
                                % indices.dtype, nd, idx)
                        shp = tuple(data.shape[:ax]) + tuple(indices.shape) + tuple(data.shape[ax + 1:])
                        expect(nd, idx, o0, shape=shp, dtype=data.dtype)
            elif op == "Reshape":
                if need_inputs(1):
                    x = ins[0]
                    target = nd.attrs.get("shape")
                    if target is None and len(ins) >= 2 and ins[1] is not None:
                        target = _const_list(graph, nd.inputs[1])
                    if target is None:
                        add("E_DYNAMIC_SHAPE", "Reshape shape must be static", nd, idx)
                    else:
                        sh = _resolve_reshape_shape(target, x.shape)
                        if sh is None:
                            add("E_SHAPE_INFER", "Reshape %r -> %r is not numel-preserving"
                                % (tuple(x.shape), tuple(target)), nd, idx)
                        else:
                            expect(nd, idx, o0, shape=sh, dtype=x.dtype)
            elif op == "Flatten":
                if need_inputs(1):
                    x = ins[0]
                    r = len(x.shape)
                    ax = _norm_axis(nd.attrs.get("axis", 1), r)
                    if ax < 0 or ax > r:
                        add("E_ATTR_VALUE", "Flatten axis %r out of range for rank %d"
                            % (nd.attrs.get("axis", 1), r), nd, idx)
                    else:
                        d0 = IR.numel_of(x.shape[:ax])
                        d1 = IR.numel_of(x.shape[ax:])
                        expect(nd, idx, o0, shape=(d0, d1), dtype=x.dtype)
            elif op == "Squeeze":
                if need_inputs(1):
                    x = ins[0]
                    r = len(x.shape)
                    axes = nd.attrs.get("axes")
                    if axes is None and len(ins) >= 2 and ins[1] is not None:
                        axes = _const_list(graph, nd.inputs[1])
                    if axes is None:
                        axes = [i for i, d in enumerate(x.shape) if int(d) == 1]
                    axes = [_norm_axis(a, r) for a in axes]
                    if any(a < 0 or a >= r for a in axes) or any(int(x.shape[a]) != 1 for a in axes
                                                                 if 0 <= a < r):
                        add("E_SHAPE_INFER", "Squeeze axes %r invalid for shape %r"
                            % (axes, tuple(x.shape)), nd, idx)
                    else:
                        aset = set(axes)
                        expect(nd, idx, o0,
                               shape=[d for i, d in enumerate(x.shape) if i not in aset],
                               dtype=x.dtype)
            elif op == "Unsqueeze":
                if need_inputs(1):
                    x = ins[0]
                    r = len(x.shape)
                    axes = nd.attrs.get("axes")
                    if axes is None and len(ins) >= 2 and ins[1] is not None:
                        axes = _const_list(graph, nd.inputs[1])
                    if axes is None:
                        add("E_ATTR_VALUE", "Unsqueeze requires axes", nd, idx)
                    else:
                        out_rank = r + len(axes)
                        naxes = [_norm_axis(a, out_rank) for a in axes]
                        if any(a < 0 or a >= out_rank for a in naxes) or len(set(naxes)) != len(naxes):
                            add("E_ATTR_VALUE", "Unsqueeze axes %r invalid" % (axes,), nd, idx)
                        else:
                            aset = set(naxes)
                            shp = []
                            ii = 0
                            for pos in range(out_rank):
                                if pos in aset:
                                    shp.append(1)
                                else:
                                    shp.append(x.shape[ii])
                                    ii += 1
                            expect(nd, idx, o0, shape=shp, dtype=x.dtype)
            elif op == "Transpose":
                if need_inputs(1):
                    x = ins[0]
                    r = len(x.shape)
                    perm = nd.attrs.get("perm")
                    if perm is None:
                        perm = list(reversed(range(r)))
                    perm = [int(p) for p in perm]
                    if sorted(perm) != list(range(r)):
                        add("E_ATTR_VALUE", "Transpose perm %r is not a permutation of rank %d"
                            % (perm, r), nd, idx)
                    else:
                        expect(nd, idx, o0, shape=[x.shape[p] for p in perm], dtype=x.dtype)
            elif op == "Pad":
                if need_inputs(1):
                    x = ins[0]
                    r = len(x.shape)
                    pads = nd.attrs.get("pads")
                    if pads is None and len(ins) >= 2 and ins[1] is not None:
                        pads = _const_list(graph, nd.inputs[1])
                    if pads is None or len(pads) != 2 * r:
                        add("E_ATTR_VALUE", "Pad pads %r invalid for rank %d" % (pads, r), nd, idx)
                    else:
                        pads = [int(v) for v in pads]
                        shp = [int(x.shape[i]) + pads[i] + pads[r + i] for i in range(r)]
                        expect(nd, idx, o0, shape=shp, dtype=x.dtype)
            elif op in ("Resize", "Upsample"):
                if need_inputs(1):
                    x = ins[0]
                    sizes = None
                    if op == "Resize" and len(ins) >= 4 and ins[3] is not None:
                        arr = _const_array(graph, nd.inputs[3])
                        if arr is not None:
                            sizes = [int(v) for v in np.asarray(arr).reshape(-1).tolist()]
                    scales = nd.attrs.get("scales")
                    if scales is None and len(ins) >= 2:
                        sidx = 2 if op == "Resize" else 1
                        if len(ins) > sidx and ins[sidx] is not None:
                            arr = _const_array(graph, nd.inputs[sidx])
                            if arr is not None:
                                scales = [float(v) for v in np.asarray(arr).reshape(-1).tolist()]
                    if scales is not None and op == "Upsample":
                        # Upsample 的属性/输入 shape 是 [2, N] 或 1-D
                        flat = [float(v) for v in np.asarray(scales).reshape(-1).tolist()]
                        if len(flat) == 2 * len(x.shape):
                            flat = flat[len(x.shape):]
                        scales = flat
                    if sizes is not None and len(sizes) == len(x.shape):
                        expect(nd, idx, o0, shape=sizes, dtype=x.dtype)
                    elif scales is not None and len(scales) == len(x.shape):
                        expect(nd, idx, o0,
                               shape=[int(math.floor(int(d) * float(s)))
                                      for d, s in zip(x.shape, scales)], dtype=x.dtype)
                    else:
                        # 无静态 shape 线索：仅检查 dtype/rank 不可得，放过
                        expect(nd, idx, o0, dtype=x.dtype)
            elif op in ("ReduceMean", "ReduceSum", "ReduceMax", "ReduceMin", "ReduceProd"):
                if need_inputs(1):
                    x = ins[0]
                    r = len(x.shape)
                    axes = nd.attrs.get("axes")
                    if axes is None and len(ins) >= 2 and ins[1] is not None:
                        axes = _const_list(graph, nd.inputs[1])
                    noop = bool(nd.attrs.get("noop_with_empty_axes", 0))
                    keep = bool(nd.attrs.get("keepdims", 1))
                    if axes is None or len(axes) == 0:
                        if noop:
                            expect(nd, idx, o0, shape=x.shape, dtype=x.dtype)
                            axes = []
                        else:
                            axes = list(range(r))
                    naxes = [_norm_axis(a, r) for a in axes]
                    if any(a < 0 or a >= r for a in naxes):
                        add("E_ATTR_VALUE", "%s axes %r out of range for rank %d"
                            % (op, axes, r), nd, idx)
                    else:
                        aset = set(naxes)
                        if keep:
                            shp = [1 if i in aset else d for i, d in enumerate(x.shape)]
                        else:
                            shp = [d for i, d in enumerate(x.shape) if i not in aset]
                        expect(nd, idx, o0, shape=shp, dtype=x.dtype)
            elif op == "Tile":
                if need_inputs(2):
                    x, rep = ins[0], ins[1]
                    rl = _const_list(graph, nd.inputs[1])
                    if rl is None or len(rl) != len(x.shape):
                        add("E_ATTR_VALUE", "Tile repeats %r invalid for rank %d"
                            % (rl, len(x.shape)), nd, idx)
                    else:
                        expect(nd, idx, o0, shape=[int(d) * int(r) for d, r in zip(x.shape, rl)],
                               dtype=x.dtype)
            elif op == "Expand":
                if need_inputs(2):
                    x = ins[0]
                    tl = _const_list(graph, nd.inputs[1])
                    if tl is None:
                        add("E_DYNAMIC_SHAPE", "Expand target shape must be const", nd, idx)
                    else:
                        bs = _broadcast_shapes(x.shape, tl)
                        if bs is None:
                            add("E_SHAPE_INFER", "Expand %r -> %r not broadcastable"
                                % (tuple(x.shape), tuple(tl)), nd, idx)
                        else:
                            expect(nd, idx, o0, shape=bs, dtype=x.dtype)
            elif op == "Shape":
                if need_inputs(1):
                    expect(nd, idx, o0, shape=(len(ins[0].shape),), dtype="i64")
            elif op == "ConstantOfShape":
                if need_inputs(1):
                    sl = _const_list(graph, nd.inputs[1] if len(nd.inputs) > 1 else nd.inputs[0])
                    if sl is not None:
                        expect(nd, idx, o0, shape=sl)
            elif op == "Constant":
                pass
            elif op == "SpaceToDepth":
                if need_inputs(1):
                    x = ins[0]
                    b = int(nd.attrs.get("blocksize", 0))
                    if len(x.shape) != 4 or b <= 0 or x.shape[2] % b or x.shape[3] % b:
                        add("E_ATTR_VALUE", "SpaceToDepth invalid blocksize %r for shape %r"
                            % (b, tuple(x.shape)), nd, idx)
                    else:
                        n, c, h, w = (int(v) for v in x.shape)
                        expect(nd, idx, o0, shape=(n, c * b * b, h // b, w // b), dtype=x.dtype)
            elif op == "DepthToSpace":
                if need_inputs(1):
                    x = ins[0]
                    b = int(nd.attrs.get("blocksize", 0))
                    if (len(x.shape) != 4 or b <= 0 or x.shape[1] % (b * b)
                            or str(nd.attrs.get("mode", "DCR")) not in ("DCR", "CRD")):
                        add("E_ATTR_VALUE", "DepthToSpace invalid blocksize/mode for shape %r"
                            % (tuple(x.shape),), nd, idx)
                    else:
                        n, c, h, w = (int(v) for v in x.shape)
                        expect(nd, idx, o0, shape=(n, c // (b * b), h * b, w * b), dtype=x.dtype)
            elif op == "QuantizeLinear":
                if need_inputs(2):
                    x = ins[0]
                    zp = ins[2] if len(ins) >= 3 else None
                    dt = zp.dtype if zp is not None else "u8"
                    expect(nd, idx, o0, shape=x.shape, dtype=dt)
            elif op == "DequantizeLinear":
                if need_inputs(2):
                    x = ins[0]
                    expect(nd, idx, o0, shape=x.shape, dtype="f32")
            elif op == "QLinearMatMul":
                if len(ins) >= 4 and all(ins[i] is not None for i in (0, 3)):
                    a, b = ins[0], ins[3]
                    sa, sb = tuple(a.shape), tuple(b.shape)
                    if len(sa) >= 2 and len(sb) >= 2:
                        if sa[-1] != sb[-2]:
                            add("E_SHAPE_INFER", "QLinearMatMul inner dims %d != %d"
                                % (sa[-1], sb[-2]), nd, idx)
                        batch = _broadcast_shapes(sa[:-2], sb[:-2])
                        if batch is None:
                            add("E_SHAPE_INFER", "QLinearMatMul batch dims not broadcastable",
                                nd, idx)
                            batch = ()
                        zp = ins[7] if len(ins) >= 8 else None
                        expect(nd, idx, o0, shape=batch + (sa[-2], sb[-1]),
                               dtype=(zp.dtype if zp is not None else "u8"))
                else:
                    add("E_GRAPH", "QLinearMatMul requires 4+ inputs", nd, idx)
            elif op == "QLinearAdd":
                if len(ins) >= 4 and all(ins[i] is not None for i in (0, 3)):
                    bs = _broadcast_shapes(ins[0].shape, ins[3].shape)
                    if bs is None:
                        add("E_SHAPE_INFER", "QLinearAdd inputs not broadcastable", nd, idx)
                    else:
                        zp = ins[7] if len(ins) >= 8 else None
                        expect(nd, idx, o0, shape=bs,
                               dtype=(zp.dtype if zp is not None else "u8"))
                else:
                    add("E_GRAPH", "QLinearAdd requires 4+ inputs", nd, idx)
            elif op == "QLinearGlobalAveragePool":
                if need_inputs(1):
                    x = ins[0]
                    zp = ins[4] if len(ins) >= 5 else None
                    if len(x.shape) < 3:
                        add("E_SHAPE_INFER", "QLinearGlobalAveragePool requires rank >= 3 input",
                            nd, idx)
                    else:
                        expect(nd, idx, o0,
                               shape=tuple(x.shape[:2]) + (1,) * (len(x.shape) - 2),
                               dtype=(zp.dtype if zp is not None else "u8"))
            elif op == FUSED_OP:
                ops_spec = nd.attrs.get("ops")
                if not isinstance(ops_spec, list) or not ops_spec:
                    add("E_ATTR_VALUE", "FusedPointwise requires non-empty attrs['ops'] list",
                        nd, idx)
                else:
                    n_inputs = len(nd.inputs)
                    ok_chain = True
                    for j, ent in enumerate(ops_spec):
                        if not isinstance(ent, dict):
                            add("E_ATTR_VALUE", "FusedPointwise ops[%d] must be an object" % j,
                                nd, idx)
                            ok_chain = False
                            break
                        sop = ent.get("op")
                        if sop not in FUSABLE_OPS:
                            add("E_UNSUPPORTED_OP", "FusedPointwise contains non-fusable op %r"
                                % (sop,), nd, idx)
                            ok_chain = False
                        srcs = ent.get("inputs")
                        if not isinstance(srcs, list):
                            add("E_ATTR_VALUE", "FusedPointwise ops[%d].inputs must be a list" % j,
                                nd, idx)
                            ok_chain = False
                            break
                        for tok in srcs:
                            if not isinstance(tok, str) or not tok:
                                add("E_ATTR_VALUE", "FusedPointwise bad input token %r" % (tok,),
                                    nd, idx)
                                ok_chain = False
                                continue
                            if tok[0] == "@":
                                try:
                                    k = int(tok[1:])
                                except ValueError:
                                    k = -1
                                if k < 0 or k >= n_inputs:
                                    add("E_ATTR_VALUE", "FusedPointwise input ref %r out of range"
                                        % (tok,), nd, idx)
                                    ok_chain = False
                            elif tok[0] == "$":
                                try:
                                    k = int(tok[1:])
                                except ValueError:
                                    k = -1
                                if k < 0 or k >= j:
                                    add("E_ATTR_VALUE", "FusedPointwise local ref %r not defined"
                                        % (tok,), nd, idx)
                                    ok_chain = False
                            else:
                                add("E_ATTR_VALUE", "FusedPointwise bad token %r" % (tok,), nd, idx)
                                ok_chain = False
                    if ok_chain and v0 is not None:
                        for in_name in nd.inputs:
                            iv = graph.values.get(in_name)
                            if iv is None:
                                add("E_GRAPH", "FusedPointwise input %r missing" % in_name,
                                    nd, idx)
                            elif iv.dtype != v0.dtype:
                                add("E_DTYPE",
                                    "FusedPointwise input %r dtype %s != output dtype %s"
                                    % (in_name, iv.dtype, v0.dtype), nd, idx)
                            elif _broadcast_shapes(iv.shape, v0.shape) != tuple(v0.shape):
                                add("E_SHAPE_INFER",
                                    "FusedPointwise input %r shape %r not broadcastable to output %r"
                                    % (in_name, tuple(iv.shape), tuple(v0.shape)), nd, idx)
            else:
                handled = False
        except Exception as exc:  # pragma: no cover - defensive
            add("E_SHAPE_INFER", "%s shape check internal error: %s: %s"
                % (op, type(exc).__name__, exc), nd, idx)
            handled = True
        if not handled:
            if op not in rep["unchecked_ops"]:
                rep["unchecked_ops"].append(op)
    if report is not None:
        report.update(rep)
    return diags


# ===========================================================================
# constant folding
# ===========================================================================

def _float_finite(arr: np.ndarray) -> bool:
    if arr.dtype.kind != "f":
        return True
    return bool(np.all(np.isfinite(arr)))


def _zero_sign_conflict(a: np.ndarray, b: np.ndarray) -> bool:
    if a.dtype.kind != "f" or b.dtype.kind != "f":
        return False
    a2, b2 = np.broadcast_arrays(a, b)
    m = (a2 == 0) & (b2 == 0) & (np.signbit(a2) != np.signbit(b2))
    return bool(np.any(m))


def _eval_fold_node(graph: IR.Graph, nd: IR.Node, ops: Dict[str, Any],
                    stats: Dict[str, Any]) -> Optional[List[np.ndarray]]:
    """Evaluate a foldable node on constant inputs; return None if unsafe/skip."""
    op = nd.op
    in_names = nd.inputs
    arrs: List[Optional[np.ndarray]] = []
    for name in in_names:
        if not name:
            arrs.append(None)
            continue
        a = _const_array(graph, name)
        arrs.append(a)
    attrs = nd.attrs

    if op in ("Identity", "Dropout"):
        if not arrs or arrs[0] is None:
            return None
        return [arrs[0].copy()]

    if op in _FOLD_BINARY:
        # Variadic Max/Min (3+ inputs) must not be folded by this binary-only
        # evaluator: the code below would silently ignore inputs[2:].
        if len(arrs) != 2 or arrs[0] is None or arrs[1] is None:
            return None
        a, b = arrs[0], arrs[1]
        if a.dtype != b.dtype:
            return None
        if a.dtype.kind == "f":
            if not (_float_finite(a) and _float_finite(b)):
                stats["skipped_unsafe"] = stats.get("skipped_unsafe", 0) + 1
                return None
        if op == "Add":
            res = np.add(a, b)
        elif op == "Sub":
            res = np.subtract(a, b)
        elif op == "Mul":
            res = np.multiply(a, b)
        elif op == "Max":
            if _zero_sign_conflict(a, b):
                stats["skipped_unsafe"] = stats.get("skipped_unsafe", 0) + 1
                return None
            res = np.maximum(a, b)
        else:  # Min
            if _zero_sign_conflict(a, b):
                stats["skipped_unsafe"] = stats.get("skipped_unsafe", 0) + 1
                return None
            res = np.minimum(a, b)
        if not _float_finite(res):
            stats["skipped_unsafe"] = stats.get("skipped_unsafe", 0) + 1
            return None
        return [np.ascontiguousarray(res)]

    if op in _FOLD_UNARY:
        if not arrs or arrs[0] is None:
            return None
        x = arrs[0]
        if x.dtype.kind == "f" and not _float_finite(x):
            stats["skipped_unsafe"] = stats.get("skipped_unsafe", 0) + 1
            return None
        if op == "Neg":
            res = np.negative(x)
        elif op == "Abs":
            res = np.abs(x)
        else:  # Relu
            if x.dtype.kind == "f" and bool(np.any((x == 0) & np.signbit(x))):
                stats["skipped_unsafe"] = stats.get("skipped_unsafe", 0) + 1
                return None
            if x.dtype.kind == "f":
                res = np.maximum(x, np.zeros((), dtype=x.dtype))
            else:
                res = np.maximum(x, np.zeros((), dtype=x.dtype))
        if x.dtype.kind == "f" and not _float_finite(res):
            stats["skipped_unsafe"] = stats.get("skipped_unsafe", 0) + 1
            return None
        return [np.ascontiguousarray(res)]

    if op == "Clip":
        if not arrs or arrs[0] is None:
            return None
        x = arrs[0]
        if x.dtype.kind == "f" and not _float_finite(x):
            stats["skipped_unsafe"] = stats.get("skipped_unsafe", 0) + 1
            return None
        lo = arrs[1] if len(arrs) >= 2 and arrs[1] is not None else None
        hi = arrs[2] if len(arrs) >= 3 and arrs[2] is not None else None
        if lo is not None and lo.size != 1:
            return None
        if hi is not None and hi.size != 1:
            return None
        if x.dtype.kind == "f":
            # 0 边界与 -0 的符号语义可能与 tile_max/min 不同，保守跳过
            if bool(np.any(x == 0)):
                stats["skipped_unsafe"] = stats.get("skipped_unsafe", 0) + 1
                return None
            if lo is not None and bool(np.any(lo == 0)):
                stats["skipped_unsafe"] = stats.get("skipped_unsafe", 0) + 1
                return None
            if hi is not None and bool(np.any(hi == 0)):
                stats["skipped_unsafe"] = stats.get("skipped_unsafe", 0) + 1
                return None
        lov = float(lo.reshape(-1)[0]) if lo is not None else None
        hiv = float(hi.reshape(-1)[0]) if hi is not None else None
        res = np.clip(x, lov, hiv)
        if x.dtype.kind == "f" and not _float_finite(res):
            stats["skipped_unsafe"] = stats.get("skipped_unsafe", 0) + 1
            return None
        return [np.ascontiguousarray(res.astype(x.dtype, copy=False))]

    if op in ("Reshape", "Flatten", "Squeeze", "Unsqueeze"):
        if not arrs or arrs[0] is None:
            return None
        out_v = graph.values.get(nd.outputs[0])
        if out_v is None:
            return None
        x = arrs[0]
        if IR.numel_of(x.shape) != IR.numel_of(out_v.shape):
            return None
        return [np.ascontiguousarray(np.reshape(x, tuple(int(d) for d in out_v.shape)))]

    if op == "Transpose":
        if not arrs or arrs[0] is None:
            return None
        x = arrs[0]
        r = len(x.shape)
        perm = attrs.get("perm")
        if perm is None:
            perm = list(reversed(range(r)))
        perm = [int(p) for p in perm]
        if sorted(perm) != list(range(r)):
            return None
        return [np.ascontiguousarray(np.transpose(x, perm))]

    if op == "Concat":
        if not arrs or any(a is None for a in arrs):
            return None
        vals = [a for a in arrs if a is not None]
        r = len(vals[0].shape)
        ax = _norm_axis(attrs.get("axis", 0), r)
        if ax < 0 or ax >= r or any(a.dtype != vals[0].dtype for a in vals):
            return None
        try:
            return [np.ascontiguousarray(np.concatenate(vals, axis=ax))]
        except ValueError:
            return None

    if op == "Split":
        if not arrs or arrs[0] is None:
            return None
        x = arrs[0]
        r = len(x.shape)
        ax = _norm_axis(attrs.get("axis", 0), r)
        if ax < 0 or ax >= r:
            return None
        dim = int(x.shape[ax])
        split = attrs.get("split")
        if split is None and len(arrs) >= 2 and arrs[1] is not None:
            split = [int(v) for v in np.asarray(arrs[1]).reshape(-1).tolist()]
        if split is None:
            nout = len(nd.outputs)
            if nout <= 0 or dim % nout != 0:
                return None
            split = [dim // nout] * nout
        split = [int(v) for v in split]
        if len(split) != len(nd.outputs) or sum(split) != dim or any(v < 0 for v in split):
            return None
        idx = np.cumsum([0] + split)
        out = []
        for k in range(len(split)):
            sl = [slice(None)] * r
            sl[ax] = slice(int(idx[k]), int(idx[k + 1]))
            out.append(np.ascontiguousarray(x[tuple(sl)]))
        return out

    if op == "Slice":
        if not arrs or arrs[0] is None:
            return None
        x = arrs[0]
        starts = attrs.get("starts")
        ends = attrs.get("ends")
        if starts is None and len(arrs) >= 2 and arrs[1] is not None:
            starts = [int(v) for v in arrs[1].reshape(-1).tolist()]
        if ends is None and len(arrs) >= 3 and arrs[2] is not None:
            ends = [int(v) for v in arrs[2].reshape(-1).tolist()]
        axes = attrs.get("axes")
        if axes is None and len(arrs) >= 4 and arrs[3] is not None:
            axes = [int(v) for v in arrs[3].reshape(-1).tolist()]
        steps = attrs.get("steps")
        if steps is None and len(arrs) >= 5 and arrs[4] is not None:
            steps = [int(v) for v in arrs[4].reshape(-1).tolist()]
        lengths = attrs.get("lengths")
        if starts is None or ends is None:
            return None
        slices = _slice_slices(x.shape, starts, ends, axes, steps, lengths)
        if slices is None:
            return None
        return [np.ascontiguousarray(x[tuple(slices)])]

    return None


_FOLD_LIMIT_OP = None


def _pass_fold(graph: IR.Graph, stats: Dict[str, Any], notes: List[str],
               max_elems: int = FOLD_DEFAULT_MAX_ELEMS) -> int:
    """In-place constant folding; returns number of folded nodes."""
    stats.setdefault("folded_nodes", 0)
    stats.setdefault("folded_values", 0)
    stats.setdefault("by_op", {})
    stats.setdefault("skipped_large", 0)
    stats.setdefault("skipped_unsafe", 0)
    stats.setdefault("skipped_nonconst", 0)
    stats.setdefault("skipped_unsupported", 0)
    remove_idx: set = set()
    outputs_set = set(graph.outputs)
    for idx, nd in enumerate(list(graph.nodes)):
        op = nd.op
        if op not in _FOLD_OPS:
            continue
        if any(o in outputs_set for o in nd.outputs):
            # 保持图输出由节点产生（lowering/io_layout 约定），不折成无生产者的常量输出
            continue
        # 所有非空输入都必须有常量值
        all_const = True
        any_const = False
        for name in nd.inputs:
            if not name:
                continue
            v = graph.values.get(name)
            if v is None:
                all_const = False
                break
            if v.const is not None:
                any_const = True
            else:
                all_const = False
                break
        if not all_const or not any_const:
            stats["skipped_nonconst"] += 1
            continue
        out_vals = [graph.values.get(o) for o in nd.outputs]
        if any(v is None for v in out_vals):
            continue
        if any(v.numel() > max_elems for v in out_vals if v is not None):
            stats["skipped_large"] += 1
            continue
        try:
            res = _eval_fold_node(graph, nd, {}, stats)
        except Exception:
            res = None
        if res is None:
            if op in _FOLD_OPS and op not in _FOLD_STRUCT and op not in _FOLD_UNARY and op not in _FOLD_BINARY and op != "Clip":
                stats["skipped_unsupported"] += 1
            continue
        if len(res) != len(nd.outputs):
            continue
        ok = True
        enc: List[Tuple[str, bytes]] = []
        for oname, arr, ov in zip(nd.outputs, res, out_vals):
            assert ov is not None
            arr = np.asarray(arr)
            if tuple(int(x) for x in arr.shape) != tuple(int(x) for x in ov.shape):
                ok = False
                break
            try:
                if arr.dtype != IR.numpy_dtype(ov.dtype):
                    # 仅在无损/同 kind 时接受（结构 op 不改变 dtype）
                    arr = arr.astype(IR.numpy_dtype(ov.dtype))
            except Exception:
                ok = False
                break
            try:
                raw = IR.array_to_bytes(np.ascontiguousarray(arr), ov.dtype)
            except Exception:
                ok = False
                break
            if len(raw) != ov.nbytes():
                ok = False
                break
            enc.append((oname, raw))
        if not ok:
            continue
        for oname, raw in enc:
            graph.values[oname].const = raw
        stats["folded_nodes"] += 1
        stats["folded_values"] += len(enc)
        stats["by_op"][op] = stats["by_op"].get(op, 0) + 1
        remove_idx.add(idx)
    if remove_idx:
        graph.nodes = [nd for i, nd in enumerate(graph.nodes) if i not in remove_idx]
    return stats["folded_nodes"]


# ===========================================================================
# algebraic simplification (bit-exact rules only)
# ===========================================================================

def _is_scalar_const(graph: IR.Graph, name: str) -> Optional[Tuple[Any, np.ndarray, str]]:
    """Return (python scalar, array, dtype) if `name` is a single-element const."""
    v = graph.values.get(name)
    if v is None or v.const is None:
        return None
    try:
        arr = IR.bytes_to_array(v.const, v.dtype, v.shape)
    except Exception:
        return None
    if int(arr.size) != 1:
        return None
    return arr.reshape(-1)[0].item(), arr, v.dtype


def _simplify_transpose_perm(nd: IR.Node, rank: int) -> Optional[List[int]]:
    """经校验的 Transpose perm（缺省为逆序）；非法/重复轴返回 None。"""
    perm = nd.attrs.get("perm")
    if perm is None:
        return list(reversed(range(rank)))
    if not isinstance(perm, (list, tuple)):
        return None
    out: List[int] = []
    for p in perm:
        if isinstance(p, bool) or not isinstance(p, (int, np.integer)):
            return None
        out.append(int(p))
    if len(out) != rank or sorted(out) != list(range(rank)):
        return None
    return out


def _replace_uses(graph: IR.Graph, old: str, new: str) -> None:
    if old == new:
        return
    for nd in graph.nodes:
        nd.inputs = [new if x == old else x for x in nd.inputs]


def _pass_simplify(graph: IR.Graph, stats: Dict[str, Any],
                   notes: List[str]) -> int:
    stats.setdefault("simplified_nodes", 0)
    stats.setdefault("rules", {})
    outputs_set = set(graph.outputs)
    # producer map
    prod: Dict[str, IR.Node] = {}
    for nd in graph.nodes:
        for o in nd.outputs:
            prod[o] = nd
    remove_nodes: set = set()

    def drop(nd: IR.Node, rule: str) -> None:
        remove_nodes.add(id(nd))
        stats["simplified_nodes"] += 1
        stats["rules"][rule] = stats["rules"].get(rule, 0) + 1

    for nd in list(graph.nodes):
        op = nd.op
        if id(nd) in remove_nodes:
            continue
        if len(nd.outputs) != 1:
            continue
        out = nd.outputs[0]
        if out in outputs_set:
            continue
        if not nd.inputs:
            continue
        try:
            if op in ("Add", "Sub", "Mul", "Div"):
                if len(nd.inputs) < 2:
                    continue
                left, right = nd.inputs[0], nd.inputs[1]
                v_out = graph.values.get(out)
                if v_out is None:
                    continue
                lv = graph.values.get(left)
                rv = graph.values.get(right)
                if lv is None or rv is None or lv.dtype != v_out.dtype or rv.dtype != v_out.dtype:
                    continue
                want = {
                    "Add": ("x+zero", [right, left]),
                    "Sub": ("x-zero", [right]),
                    "Mul": ("x*one", [right, left]),
                    "Div": ("x/one", [right]),
                }[op]
                rule_name, cands = want
                for cname in cands:
                    sc = _is_scalar_const(graph, cname)
                    if sc is None:
                        continue
                    val, arr, dt = sc
                    kind = IR.dtype_info(dt).kind
                    is_int = kind in ("int", "uint")
                    is_float = kind == "float"
                    other = left if cname == right else right
                    ok = False
                    if op == "Add":
                        if is_int and val == 0:
                            ok = True
                        elif is_float and val == 0 and bool(np.signbit(arr.reshape(-1)[0])):
                            # x + (-0.0) == x bit-exact (incl. -0 + -0 = -0); +0.0 flips -0
                            ok = True
                    elif op == "Sub":
                        if cname == right:
                            if is_int and val == 0:
                                ok = True
                            elif is_float and val == 0 and not bool(np.signbit(arr.reshape(-1)[0])):
                                # x - (+0.0) == x bit-exact; -0.0 flips +0 to -0? (+0)-(-0)=+0, (-0)-(-0)=+0 -> not identity
                                ok = True
                    elif op == "Mul":
                        if is_int and val == 1:
                            ok = True
                        elif is_float and val == 1.0 and not bool(np.signbit(arr.reshape(-1)[0])):
                            ok = True
                    elif op == "Div":
                        if cname == right:
                            if is_int and val == 1:
                                ok = True
                            elif is_float and val == 1.0:
                                ok = True
                    if ok:
                        _replace_uses(graph, out, other)
                        drop(nd, rule_name)
                        break
                continue

            if op == "Relu":
                p = prod.get(nd.inputs[0])
                if p is not None and p is not nd and p.op == "Relu" and p.inputs:
                    _replace_uses(graph, out, p.inputs[0])
                    drop(nd, "relu(relu(x))")
                continue

            if op == "Neg":
                p = prod.get(nd.inputs[0])
                if p is not None and p is not nd and p.op == "Neg" and p.inputs:
                    _replace_uses(graph, out, p.inputs[0])
                    drop(nd, "neg(neg(x))")
                continue

            if op == "Transpose":
                if len(nd.inputs) != 1 or not nd.inputs[0]:
                    continue
                y = nd.inputs[0]
                inner = prod.get(y)
                if inner is None or inner is nd or id(inner) in remove_nodes:
                    continue
                if inner.op != "Transpose" or len(inner.inputs) != 1 or not inner.inputs[0]:
                    continue
                if len(inner.outputs) != 1 or inner.outputs[0] != y:
                    continue
                x = inner.inputs[0]
                xv = graph.values.get(x)
                yv = graph.values.get(y)
                zv = graph.values.get(out)
                if xv is None or yv is None or zv is None:
                    continue
                try:
                    rank = len(xv.shape)
                    p1 = _simplify_transpose_perm(inner, rank)
                    p2 = _simplify_transpose_perm(nd, rank)
                    if p1 is None or p2 is None:
                        continue
                    if yv.dtype != xv.dtype or zv.dtype != xv.dtype:
                        continue
                    if tuple(yv.shape) != tuple(xv.shape[a] for a in p1):
                        continue
                    if tuple(zv.shape) != tuple(yv.shape[a] for a in p2):
                        continue
                except Exception:
                    continue

                inv = [0] * rank
                for i, a in enumerate(p1):
                    inv[a] = i
                if p2 == inv:
                    if tuple(zv.shape) != tuple(xv.shape) or zv.layout != xv.layout:
                        continue
                    _replace_uses(graph, out, x)
                    drop(nd, "transpose(transpose_inv(x))")
                    # 若内层 Transpose 的输出没有其它消费者且不是图输出，
                    # 一并删掉；否则保留它（其输出仍是图输出/其它消费者的输入，语义不变）。
                    still_used = False
                    for other in graph.nodes:
                        if other is inner or other is nd or id(other) in remove_nodes:
                            continue
                        if y in other.inputs:
                            still_used = True
                            break
                    if not still_used and y not in outputs_set and y not in graph.inputs:
                        drop(inner, "transpose(transpose_inv(x))")
                    continue

                # 相邻的任意两个 Transpose 也可以复合成一个 Transpose：
                # y = transpose(x, p1)，z = transpose(y, p2) 等价于
                # z = transpose(x, [p1[p2[i]] for i])。只有在内层输出 y
                # 不再被任何其它节点消费、且不是图输出/图输入时才重写，
                # 避免改变其它消费者的数据来源。
                if y in outputs_set or y in graph.inputs:
                    continue
                still_used = False
                for other in graph.nodes:
                    if other is inner or other is nd or id(other) in remove_nodes:
                        continue
                    if y in other.inputs:
                        still_used = True
                        break
                if still_used:
                    continue
                try:
                    comp = [p1[p2[i]] for i in range(rank)]
                    if tuple(zv.shape) != tuple(xv.shape[a] for a in comp):
                        continue
                except Exception:
                    continue
                nd.inputs[0] = x
                nd.attrs["perm"] = [int(a) for a in comp]
                drop(inner, "transpose(transpose_compose)")
                continue

            if op in ("Max", "Min"):
                if len(nd.inputs) != 2 or not nd.inputs[0] or nd.inputs[0] != nd.inputs[1]:
                    continue
                x = nd.inputs[0]
                xv = graph.values.get(x)
                zv = graph.values.get(out)
                if xv is None or zv is None:
                    continue
                if xv.dtype != zv.dtype or tuple(xv.shape) != tuple(zv.shape) or xv.layout != zv.layout:
                    continue
                dt = xv.dtype
                if dt in ("fp8", "fp8e5m2"):
                    continue
                if IR.dtype_info(dt).kind not in ("int", "uint", "float"):
                    continue
                _replace_uses(graph, out, x)
                drop(nd, "%s(x,x)" % op.lower())
                continue

            if op == "Abs":
                if len(nd.inputs) != 1 or not nd.inputs[0]:
                    continue
                p = prod.get(nd.inputs[0])
                if p is None or p is nd or id(p) in remove_nodes:
                    continue
                if p.op != "Abs" or len(p.inputs) != 1 or not p.inputs[0]:
                    continue
                if len(p.outputs) != 1 or p.outputs[0] != nd.inputs[0]:
                    continue
                yv = graph.values.get(nd.inputs[0])
                zv = graph.values.get(out)
                if yv is None or zv is None:
                    continue
                if yv.dtype != zv.dtype or tuple(yv.shape) != tuple(zv.shape) or yv.layout != zv.layout:
                    continue
                dt = yv.dtype
                if dt in ("fp8", "fp8e5m2"):
                    continue
                if IR.dtype_info(dt).kind not in ("int", "uint", "float"):
                    continue
                _replace_uses(graph, out, p.outputs[0])
                drop(nd, "abs(abs(x))")
                continue
        except Exception as exc:  # pragma: no cover - defensive
            notes.append("simplify skipped %s: %s" % (out, exc))
            continue

    if remove_nodes:
        graph.nodes = [nd for nd in graph.nodes if id(nd) not in remove_nodes]
    return stats["simplified_nodes"]


# ===========================================================================
# identity reshape / squeeze / transpose elimination
# ===========================================================================

def _pass_identity(graph: IR.Graph, stats: Dict[str, Any],
                   notes: List[str]) -> int:
    stats.setdefault("identity_removed", 0)
    stats.setdefault("by_op", {})
    outputs_set = set(graph.outputs)
    remove_nodes: set = set()
    for nd in list(graph.nodes):
        op = nd.op
        if op not in ("Reshape", "Flatten", "Squeeze", "Unsqueeze", "Transpose",
                      "Concat", "Split"):
            continue
        if len(nd.outputs) != 1 or len(nd.inputs) < 1 or not nd.inputs[0]:
            continue
        out = nd.outputs[0]
        inp = nd.inputs[0]
        if out in outputs_set or out in graph.inputs:
            continue
        iv = graph.values.get(inp)
        ov = graph.values.get(out)
        if iv is None or ov is None:
            continue
        if tuple(iv.shape) != tuple(ov.shape) or iv.dtype != ov.dtype:
            continue
        if op == "Transpose":
            r = len(iv.shape)
            perm = nd.attrs.get("perm")
            if perm is None:
                perm = list(reversed(range(r)))
            if [int(p) for p in perm] != list(range(r)):
                continue
        if op == "Concat" and len([x for x in nd.inputs if x]) != 1:
            continue
        if op == "Split":
            if len(nd.inputs) > 1 and nd.inputs[1]:
                # split sizes input (const) must be a single full-dim chunk
                sp = nd.attrs.get("split")
                if sp is None:
                    sp = _const_list(graph, nd.inputs[1])
                rt = len(iv.shape)
                ax = _norm_axis(nd.attrs.get("axis", 0), rt)
                if sp is None or len(sp) != 1 or (0 <= ax < rt and int(sp[0]) != int(iv.shape[ax])):
                    continue
        _replace_uses(graph, out, inp)
        remove_nodes.add(id(nd))
        stats["identity_removed"] += 1
        stats["by_op"][op] = stats["by_op"].get(op, 0) + 1
    if remove_nodes:
        graph.nodes = [nd for nd in graph.nodes if id(nd) not in remove_nodes]
    return stats["identity_removed"]


# ===========================================================================
# pointwise chain fusion + expand_fused
# ===========================================================================

# ---------------------------------------------------------------------------
# conv_affine: Conv -> [BN] -> [Mul(per-channel const)] -> [Add(per-channel const)] fold
# ---------------------------------------------------------------------------

def _affine_safe_name(name: str) -> str:
    out = "".join(ch if (ch.isalnum() or ch == "_") else "_" for ch in str(name or ""))
    return out or "conv"


def _affine_unique_name(graph: IR.Graph, base: str) -> str:
    name = base
    k = 0
    while name in graph.values or name in graph.inputs or name in graph.outputs:
        k += 1
        name = "%s_%d" % (base, k)
    return name


def _f32_bits(arr: np.ndarray) -> bytes:
    return IR.array_to_bytes(np.ascontiguousarray(arr, dtype=np.float32), "f32")


def _per_channel_affine_const(graph: IR.Graph, name: Optional[str],
                              out_shape: Tuple[int, ...]) -> Optional[np.ndarray]:
    """Return the per-channel float32 vector of a Mul/Add const operand.

    The constant must be broadcastable to ``out_shape`` (NCHW) and its fully
    broadcast value must depend only on axis 1 (channel), bit-identically
    (including -0.0) for every N/H/W position.  Non-finite / non-float values
    are rejected.
    """
    if not name or len(out_shape) != 4 or any(int(d) <= 0 for d in out_shape):
        return None
    v = graph.values.get(name)
    if v is None or v.const is None:
        return None
    arr = _const_array(graph, name)
    if arr is None or arr.size == 0:
        return None
    if not np.issubdtype(arr.dtype, np.floating):
        return None
    try:
        a32 = np.ascontiguousarray(arr, dtype=np.float32)
        if not np.all(np.isfinite(a32)):
            return None
        full = np.broadcast_to(a32, out_shape)
    except Exception:
        return None
    C = int(out_shape[1])
    try:
        vec = np.ascontiguousarray(full[0, :, 0, 0], dtype=np.float32).reshape(-1)
        if vec.shape != (C,):
            return None
        exp = np.ascontiguousarray(
            np.broadcast_to(vec.reshape(1, C, 1, 1), out_shape), dtype=np.float32)
        full_c = np.ascontiguousarray(full, dtype=np.float32)
    except Exception:
        return None
    if _f32_bits(full_c) != _f32_bits(exp):
        return None
    return vec


def _fold_bn_into_conv(graph: IR.Graph, bn: IR.Node, w32: np.ndarray,
                       bias32: np.ndarray, OC: int) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Fold a BatchNormalization node's params into (w32, bias32) using f32 math
    identical to xmnpu_lowering._analyze_bn's post-conv folding."""
    if len(bn.inputs) < 5:
        return None
    try:
        if int(bn.attrs.get("training_mode", 0) or 0) != 0:
            return None
        sp = bn.attrs.get("spatial", 1)
        if int(sp if sp is not None else 1) != 1:
            return None
        eps = float(bn.attrs.get("epsilon", 1e-5))
    except Exception:
        return None
    vals: List[np.ndarray] = []
    for nm in bn.inputs[1:5]:
        if not nm:
            return None
        a = _const_array(graph, nm)
        if a is None or a.size == 0:
            return None
        if not np.issubdtype(a.dtype, np.floating):
            return None
        a32 = np.asarray(a, dtype=np.float32).reshape(-1)
        if not np.all(np.isfinite(a32)):
            return None
        if a32.size == 1:
            a32 = np.full(OC, float(a32[0]), dtype=np.float32)
        elif a32.size != OC:
            return None
        vals.append(a32)
    scale, bbn, mean, var = vals
    var_eps = (var + eps).astype(np.float32)
    if not np.all(np.isfinite(var_eps)) or not np.all(var_eps > 0):
        return None
    inv = (1.0 / np.sqrt(var_eps)).astype(np.float32)
    sc = (scale * inv).astype(np.float32)
    sh = (bbn - mean * sc).astype(np.float32)
    if not (np.all(np.isfinite(sc)) and np.all(np.isfinite(sh))):
        return None
    w2 = (w32 * sc.reshape(OC, 1, 1, 1)).astype(np.float32)
    b2 = (bias32 * sc + sh).astype(np.float32)
    if not (np.all(np.isfinite(w2)) and np.all(np.isfinite(b2))):
        return None
    return w2, b2


def _pass_conv_affine(graph: IR.Graph, stats: Dict[str, Any],
                      notes: List[str]) -> int:
    for k in ("affine_folded_groups", "affine_removed_nodes", "affine_folded_bn",
              "affine_folded_mul", "affine_folded_add", "affine_skipped"):
        stats.setdefault(k, 0)
    groups_before = stats["affine_folded_groups"]
    outputs_set = set(graph.outputs)
    while True:
        producer: Dict[str, int] = {}
        consumers: Dict[str, List[int]] = {}
        for i, nd in enumerate(graph.nodes):
            for o in nd.outputs:
                if o:
                    producer[o] = i
            for x in nd.inputs:
                if x:
                    consumers.setdefault(x, []).append(i)
        folded = False
        for conv in graph.nodes:
            if conv.op != "Conv" or len(conv.outputs) != 1:
                continue
            if conv.domain not in ("ai.onnx", "", None):
                continue
            out = conv.outputs[0]
            if not out or out in outputs_set or out in graph.inputs:
                continue
            out_v = graph.values.get(out)
            if out_v is None or out_v.const is not None or len(out_v.shape) != 4:
                continue
            out_shape = tuple(int(d) for d in out_v.shape)
            if any(d <= 0 for d in out_shape):
                continue
            OC = out_shape[1]
            dt = _canonical_dt(out_v.dtype)
            if dt not in ("f16", "f32"):
                continue
            if len(conv.inputs) < 2 or not conv.inputs[1]:
                continue
            wv = graph.values.get(conv.inputs[1])
            if (wv is None or wv.const is None or len(wv.shape) != 4
                    or _canonical_dt(wv.dtype) not in ("f16", "f32")
                    or int(wv.shape[0]) != OC):
                continue
            w_arr = _const_array(graph, conv.inputs[1])
            if w_arr is None or w_arr.size != int(np.prod(wv.shape)):
                continue
            try:
                w32 = np.ascontiguousarray(w_arr, dtype=np.float32).reshape(
                    tuple(int(d) for d in wv.shape))
            except Exception:
                continue
            if not np.all(np.isfinite(w32)):
                continue
            bias_nm = conv.inputs[2] if len(conv.inputs) > 2 else ""
            old_bias = bool(bias_nm)
            bias32 = np.zeros(OC, dtype=np.float32)
            if bias_nm:
                bv = graph.values.get(bias_nm)
                if bv is None or bv.const is None:
                    stats["affine_skipped"] += 1
                    continue
                ba = _const_array(graph, bias_nm)
                if ba is None:
                    stats["affine_skipped"] += 1
                    continue
                ba32 = np.asarray(ba, dtype=np.float32).reshape(-1)
                if ba32.size != OC or not np.all(np.isfinite(ba32)):
                    stats["affine_skipped"] += 1
                    continue
                bias32 = ba32.copy()
            cons0 = consumers.get(out, [])
            if len(cons0) != 1:
                stats["affine_skipped"] += 1
                continue
            n0 = graph.nodes[cons0[0]]
            if n0.op not in ("BatchNormalization", "Mul", "Add"):
                stats["affine_skipped"] += 1
                continue
            w_cur = w32
            b_cur = bias32
            steps: List[Tuple[int, str]] = []
            cur = out
            next_idx = cons0[0]
            # optional BatchNormalization
            if n0.op == "BatchNormalization":
                if len(n0.inputs) < 5 or n0.inputs[0] != out or len(n0.outputs) != 1:
                    stats["affine_skipped"] += 1
                    continue
                bo = n0.outputs[0]
                if not bo or bo in graph.inputs or bo in outputs_set:
                    stats["affine_skipped"] += 1
                    continue
                bv = graph.values.get(bo)
                if (bv is None or _canonical_dt(bv.dtype) != dt
                        or tuple(int(d) for d in bv.shape) != out_shape):
                    stats["affine_skipped"] += 1
                    continue
                bn_cons = consumers.get(bo, [])
                if len(bn_cons) != 1:
                    stats["affine_skipped"] += 1
                    continue
                if graph.nodes[bn_cons[0]].op not in ("Mul", "Add"):
                    stats["affine_skipped"] += 1
                    continue
                res = _fold_bn_into_conv(graph, n0, w_cur, b_cur, OC)
                if res is None:
                    stats["affine_skipped"] += 1
                    continue
                w_cur, b_cur = res
                steps.append((cons0[0], "bn"))
                cur = bo
                next_idx = bn_cons[0]
            # Mul/Add chain with per-channel const operands
            while True:
                nd = graph.nodes[next_idx]
                if nd.op not in ("Mul", "Add") or len(nd.inputs) != 2:
                    break
                if nd.inputs[0] == cur:
                    cname = nd.inputs[1]
                elif nd.inputs[1] == cur:
                    cname = nd.inputs[0]
                else:
                    break
                if len(nd.outputs) != 1 or not nd.outputs[0]:
                    break
                no = nd.outputs[0]
                if no in graph.inputs:
                    break
                nv = graph.values.get(no)
                if (nv is None or nv.const is not None
                        or tuple(int(d) for d in nv.shape) != out_shape
                        or _canonical_dt(nv.dtype) != dt):
                    break
                vec = _per_channel_affine_const(graph, cname, out_shape)
                if vec is None:
                    break
                if nd.op == "Mul":
                    w_new = (w_cur * vec.reshape(OC, 1, 1, 1)).astype(np.float32)
                    b_new = (b_cur * vec).astype(np.float32)
                else:
                    w_new = w_cur
                    b_new = (b_cur + vec).astype(np.float32)
                if not (np.all(np.isfinite(w_new)) and np.all(np.isfinite(b_new))):
                    break
                w_cur, b_cur = w_new, b_new
                steps.append((next_idx, "mul" if nd.op == "Mul" else "add"))
                cur = no
                cons = consumers.get(cur, [])
                if cur in outputs_set or len(cons) != 1:
                    break
                if any(s[0] == cons[0] for s in steps):
                    break
                next_idx = cons[0]
            if not steps or not any(kind in ("mul", "add") for _, kind in steps):
                stats["affine_skipped"] += 1
                continue
            # commit: replace Conv weights/bias and output, drop folded nodes/values
            base = _affine_safe_name(conv.name or out)
            wname = _affine_unique_name(graph, "K_affine_w_" + base)
            w_store = (np.ascontiguousarray(w_cur, dtype=np.float16) if dt == "f16"
                       else np.ascontiguousarray(w_cur, dtype=np.float32))
            graph.values[wname] = IR.Value(
                name=wname, dtype=dt, shape=tuple(int(d) for d in wv.shape),
                layout=wv.layout, const=IR.array_to_bytes(w_store, dt),
                meta=copy.deepcopy(wv.meta))
            b_has = old_bias or bool(np.any(b_cur != 0.0))
            bname: Optional[str] = None
            if b_has:
                bname = _affine_unique_name(graph, "K_affine_b_" + base)
                graph.values[bname] = IR.Value(
                    name=bname, dtype="f32", shape=(OC,), layout=None,
                    const=IR.array_to_bytes(np.ascontiguousarray(b_cur, dtype=np.float32), "f32"),
                    meta={})
            conv.inputs[1] = wname
            if b_has:
                if len(conv.inputs) >= 3:
                    conv.inputs[2] = bname
                else:
                    conv.inputs.append(bname)
            else:
                conv.inputs = conv.inputs[:2]
            conv.outputs = [cur]
            removed_idx = {idx for idx, _ in steps}
            graph.nodes = [nd for i, nd in enumerate(graph.nodes) if i not in removed_idx]
            keep = set(graph.inputs) | set(graph.outputs)
            for nd in graph.nodes:
                for x in nd.inputs:
                    if x:
                        keep.add(x)
                for o in nd.outputs:
                    if o:
                        keep.add(o)
            for nm in list(graph.values):
                if nm not in keep:
                    del graph.values[nm]
            stats["affine_folded_groups"] += 1
            stats["affine_removed_nodes"] += len(steps)
            for _, kind in steps:
                stats["affine_folded_" + kind] += 1
            folded = True
            break
        if not folded:
            break
    if stats["affine_folded_groups"] > groups_before:
        notes.append(
            "conv_affine: folded %d Conv affine chain(s), removed %d node(s) "
            "(BN %d / Mul %d / Add %d)"
            % (stats["affine_folded_groups"] - groups_before,
               stats["affine_removed_nodes"],
               stats["affine_folded_bn"], stats["affine_folded_mul"],
               stats["affine_folded_add"]))
    return stats["affine_folded_groups"]


def _is_fusable_node(graph: IR.Graph, nd: IR.Node) -> bool:
    if nd.op not in FUSABLE_OPS:
        return False
    if len(nd.outputs) != 1 or not nd.outputs[0]:
        return False
    v = graph.values.get(nd.outputs[0])
    if v is None or IR.dtype_info(v.dtype).kind != "float":
        return False
    nin = len(nd.inputs)
    if nd.op in FUSABLE_TERNARY:
        if nin != 3:
            return False
    elif nd.op in FUSABLE_BINARY:
        if nin != 2:
            return False
    elif nd.op == "Clip":
        if nin < 1 or nin > 3:
            return False
    elif nd.op == "Dropout":
        if nin < 1:
            return False
    elif nd.op in FUSABLE_UNARY:
        if nin != 1:
            return False
    return True


def _pass_fuse(graph: IR.Graph, stats: Dict[str, Any],
               notes: List[str]) -> int:
    stats.setdefault("fused_groups", 0)
    stats.setdefault("fused_nodes", 0)
    stats.setdefault("ops_fused", 0)
    stats.setdefault("chain_lengths", {})
    outputs_set = set(graph.outputs)
    # producer/consumer maps
    producer: Dict[str, int] = {}
    for i, nd in enumerate(graph.nodes):
        for o in nd.outputs:
            if o:
                producer.setdefault(o, i)
    # total use count per value and consumer node indices
    use_nodes: Dict[str, List[int]] = {}
    use_count: Dict[str, int] = {}
    for i, nd in enumerate(graph.nodes):
        for x in nd.inputs:
            if not x:
                continue
            use_count[x] = use_count.get(x, 0) + 1
            use_nodes.setdefault(x, [])
            if i not in use_nodes[x]:
                use_nodes[x].append(i)

    in_fused_ids: set = set()
    groups: List[Tuple[List[int], List[str]]] = []

    for i, nd in enumerate(graph.nodes):
        if i in in_fused_ids or not _is_fusable_node(graph, nd):
            continue
        # 链内所有子 op 输出同 shape/dtype；外部输入（含广播常量）必须可广播到输出
        # shape 且 dtype 相同。
        v_start = graph.values.get(nd.outputs[0])
        if v_start is None:
            continue
        bad_start = False
        for x in nd.inputs:
            xv = graph.values.get(x) if x else None
            if (xv is None or xv.dtype != v_start.dtype
                    or _broadcast_shapes(xv.shape, v_start.shape) != tuple(v_start.shape)):
                bad_start = True
                break
        if bad_start:
            continue
        chain_idx = [i]
        local_out_values = {nd.outputs[0]}
        cur_out = nd.outputs[0]
        cur_node = nd
        # forward extension
        while True:
            if cur_out in outputs_set:
                break
            if use_count.get(cur_out, 0) != 1:
                break
            cands = use_nodes.get(cur_out, [])
            if len(cands) != 1:
                break
            j = cands[0]
            if j <= i or j in in_fused_ids:
                break
            m = graph.nodes[j]
            if not _is_fusable_node(graph, m):
                break
            v_out = graph.values.get(cur_out)
            v_next = graph.values.get(m.outputs[0])
            if v_out is None or v_next is None:
                break
            if tuple(v_out.shape) != tuple(v_next.shape) or v_out.dtype != v_next.dtype:
                break
            # every external input of m must broadcast into the chain shape (same dtype)
            ok = True
            for x in m.inputs:
                if not x:
                    ok = False
                    break
                if x in local_out_values:
                    continue
                xv = graph.values.get(x)
                if (xv is None or xv.dtype != v_out.dtype
                        or _broadcast_shapes(xv.shape, v_out.shape) != tuple(v_out.shape)):
                    ok = False
                    break
            if not ok:
                break
            chain_idx.append(j)
            in_fused_ids.add(j)
            local_out_values.add(m.outputs[0])
            cur_out = m.outputs[0]
            cur_node = m

        if len(chain_idx) < 2:
            in_fused_ids.discard(i)
            continue
        in_fused_ids.add(i)
        groups.append((chain_idx, []))
        stats["fused_groups"] += 1
        stats["fused_nodes"] += len(chain_idx)
        stats["ops_fused"] += len(chain_idx)
        key = str(len(chain_idx))
        stats["chain_lengths"][key] = stats["chain_lengths"].get(key, 0) + 1

    if not groups:
        return stats["fused_groups"]

    # Build fused nodes replacing each group at the LAST chain node position.
    group_by_last: Dict[int, Tuple[List[int], IR.Node]] = {}
    for chain_idx, _ in groups:
        nodes = [graph.nodes[k] for k in chain_idx]
        last_i = chain_idx[-1]
        first_out_val = graph.values.get(nodes[0].outputs[0])
        assert first_out_val is not None
        out_shape = tuple(first_out_val.shape)
        out_dtype = first_out_val.dtype
        ext: List[str] = []
        ext_pos: Dict[str, int] = {}
        # local output index: sub-op i produces "$i"
        local_of_value: Dict[str, int] = {}
        ops_spec: List[Dict[str, Any]] = []
        for si, sn in enumerate(nodes):
            toks: List[str] = []
            for x in sn.inputs:
                if x in local_of_value:
                    toks.append("$%d" % local_of_value[x])
                else:
                    if x not in ext_pos:
                        ext_pos[x] = len(ext)
                        ext.append(x)
                    toks.append("@%d" % ext_pos[x])
            ov = graph.values[sn.outputs[0]]
            assert ov is not None
            ops_spec.append({
                "op": sn.op,
                "inputs": toks,
                "attrs": copy.deepcopy(sn.attrs),
                "name": sn.name,
                "domain": sn.domain,
                "out": "$%d" % si,
                "out_name": sn.outputs[0],
                "out_dtype": ov.dtype,
                "out_shape": [int(d) for d in ov.shape],
                "out_layout": ov.layout,
            })
            local_of_value[sn.outputs[0]] = si
        final_out = nodes[-1].outputs[0]
        fname = "fused_" + (nodes[-1].name or nodes[-1].outputs[0])
        fused = IR.Node(
            op=FUSED_OP,
            inputs=list(ext),
            outputs=[final_out],
            attrs={"ops": ops_spec, "num_inputs": len(ext),
                   "source": "xmnpu_passes.fuse_pointwise_chains",
                   "chain_shape": [int(d) for d in out_shape],
                   "chain_dtype": out_dtype},
            name=fname,
            domain="ai.onnx",
        )
        group_by_last[last_i] = (chain_idx, fused)

    drop_ids: set = set()
    for chain_idx, _ in groups:
        drop_ids.update(chain_idx)  # replaced by the fused node at last_i
    new_nodes: List[IR.Node] = []
    for k, nd in enumerate(graph.nodes):
        if k in group_by_last:
            chain_idx, fused = group_by_last[k]
            new_nodes.append(fused)
        elif k in drop_ids:
            continue
        else:
            new_nodes.append(nd)
    graph.nodes = new_nodes
    notes.append("fused %d pointwise chain(s)" % stats["fused_groups"])
    return stats["fused_groups"]


def expand_fused_with_stats(graph: IR.Graph, *, verify: bool = True
                            ) -> Tuple[IR.Graph, Dict[str, Any]]:
    """Expand all FusedPointwise nodes back into their primitive op nodes."""
    if not isinstance(graph, IR.Graph):
        raise XmnpuError_arg("expand_fused expects a Graph")
    g = clone_graph(graph)
    out_nodes: List[IR.Node] = []
    fused_n = 0
    sub_n = 0
    for nd in g.nodes:
        if nd.op != FUSED_OP:
            out_nodes.append(nd)
            continue
        fused_n += 1
        ops_spec = nd.attrs.get("ops")
        ext = list(nd.inputs)
        if not isinstance(ops_spec, list) or not ops_spec:
            raise IR.XmnpuError("E_ATTR_VALUE",
                                "FusedPointwise node %r has invalid attrs['ops']" % nd.name,
                                node=nd.name, op=nd.op)
        if len(nd.outputs) != 1:
            raise IR.XmnpuError("E_ATTR_VALUE",
                                "FusedPointwise node %r must have exactly one output" % nd.name,
                                node=nd.name, op=nd.op)
        final = nd.outputs[0]
        local_names: Dict[int, str] = {}
        for si, ent in enumerate(ops_spec):
            if not isinstance(ent, dict):
                raise IR.XmnpuError("E_ATTR_VALUE", "bad FusedPointwise ops entry",
                                    node=nd.name, op=nd.op)
            sop = ent.get("op")
            toks = ent.get("inputs")
            out_name = ent.get("out_name")
            if not isinstance(sop, str) or not isinstance(toks, list) or not isinstance(out_name, str):
                raise IR.XmnpuError("E_ATTR_VALUE", "bad FusedPointwise ops[%d]" % si,
                                    node=nd.name, op=nd.op)
            in_names: List[str] = []
            for tok in toks:
                if not isinstance(tok, str) or len(tok) < 2:
                    raise IR.XmnpuError("E_ATTR_VALUE", "bad FusedPointwise token %r" % (tok,),
                                        node=nd.name, op=nd.op)
                try:
                    k = int(tok[1:])
                except ValueError:
                    raise IR.XmnpuError("E_ATTR_VALUE", "bad FusedPointwise token %r" % (tok,),
                                        node=nd.name, op=nd.op)
                if tok[0] == "@":
                    if k < 0 or k >= len(ext):
                        raise IR.XmnpuError("E_ATTR_VALUE", "FusedPointwise input ref %r out of range" % tok,
                                            node=nd.name, op=nd.op)
                    in_names.append(ext[k])
                elif tok[0] == "$":
                    if k not in local_names:
                        raise IR.XmnpuError("E_ATTR_VALUE", "FusedPointwise local ref %r undefined" % tok,
                                            node=nd.name, op=nd.op)
                    in_names.append(local_names[k])
                else:
                    raise IR.XmnpuError("E_ATTR_VALUE", "bad FusedPointwise token %r" % (tok,),
                                        node=nd.name, op=nd.op)
            is_last = si == len(ops_spec) - 1
            if is_last:
                if out_name != final:
                    raise IR.XmnpuError(
                        "E_ATTR_VALUE",
                        "FusedPointwise last out_name %r != node output %r" % (out_name, final),
                        node=nd.name, op=nd.op)
                local_names[si] = final
            else:
                local_names[si] = out_name
                if out_name not in g.values:
                    dt = ent.get("out_dtype")
                    sh = ent.get("out_shape")
                    if not isinstance(dt, str) or not isinstance(sh, list):
                        raise IR.XmnpuError(
                            "E_ATTR_VALUE",
                            "FusedPointwise intermediate %r lacks out_dtype/out_shape metadata"
                            % out_name, node=nd.name, op=nd.op)
                    g.values[out_name] = IR.Value(
                        name=out_name, dtype=dt, shape=tuple(int(d) for d in sh),
                        layout=ent.get("out_layout"))
            sub = IR.Node(
                op=sop,
                inputs=in_names,
                outputs=[out_name],
                attrs=copy.deepcopy(ent.get("attrs") or {}),
                name=ent.get("name", "") if isinstance(ent.get("name", ""), str) else "",
                domain=ent.get("domain", "ai.onnx") if isinstance(ent.get("domain", "ai.onnx"), str) else "ai.onnx",
            )
            out_nodes.append(sub)
            sub_n += 1
    g.nodes = out_nodes
    if verify:
        g = g.topo_sort()
        diags = g.verify()
        if diags:
            raise IR.XmnpuError.from_diagnostics(
                diags + [IR.Diagnostic("E_GRAPH", "expand_fused produced an invalid graph")])
    return g, {"fused_nodes": fused_n, "expanded_nodes": sub_n}


def XmnpuError_arg(msg: str) -> IR.XmnpuError:
    return IR.XmnpuError("E_GRAPH", msg)


def expand_fused(graph: IR.Graph, *, verify: bool = True) -> IR.Graph:
    g, _ = expand_fused_with_stats(graph, verify=verify)
    return g


def has_fused_nodes(graph: IR.Graph) -> bool:
    return any(nd.op == FUSED_OP for nd in graph.nodes)


# ===========================================================================
# dead code elimination
# ===========================================================================

def _pass_qdq_conv(graph: IR.Graph, stats: Dict[str, Any], notes: List[str]) -> int:
    """Fuse QDQ + f32 Conv + QDQ into QLinearConv (opt-in, non-bitwise).

    Pattern:
      QuantizeLinear(x) -> DequantizeLinear(x) -> Conv(f32) -> QuantizeLinear(y)
      -> DequantizeLinear(y)
    becomes:
      QuantizeLinear(x) -> QLinearConv -> DequantizeLinear(y)

    The f32 Conv weight is quantized to int8 (per-output-channel symmetric
    scale).  This is an approximation, not a bit-identical rewrite.  It is
    applied only when a conservative worst-case output error bound is at most
    0.5 in the quantized output unit, which guarantees the resulting
    quantized output differs by at most 1 from the QDQ + f32 Conv reference.
    Graphs that do not meet the bound are skipped and counted.
    """
    for k in ("qdq_conv_fused", "qdq_conv_removed_nodes", "qdq_conv_skipped"):
        stats.setdefault(k, 0)
    outputs_set = set(graph.outputs)
    while True:
        producer: Dict[str, int] = {}
        consumers: Dict[str, List[int]] = {}
        for i, nd in enumerate(graph.nodes):
            for o in nd.outputs:
                if o:
                    producer[o] = i
            for x in nd.inputs:
                if x:
                    consumers.setdefault(x, []).append(i)
        fused = False
        for conv_idx, conv in enumerate(graph.nodes):
            if conv.op != "Conv" or len(conv.outputs) != 1:
                continue
            if conv.domain not in ("ai.onnx", "", None):
                continue
            conv_out = conv.outputs[0]
            if (not conv_out or conv_out in outputs_set or conv_out in graph.inputs):
                continue
            if len(conv.inputs) < 2 or not conv.inputs[1]:
                continue
            xdq_name = conv.inputs[0]
            w_name = conv.inputs[1]
            bias_name = conv.inputs[2] if len(conv.inputs) > 2 else ""
            xdq_v = graph.values.get(xdq_name)
            if (xdq_v is None or xdq_v.const is not None
                    or len(xdq_v.shape) != 4
                    or xdq_name in outputs_set or xdq_name in graph.inputs):
                continue
            x_shape = tuple(int(d) for d in xdq_v.shape)
            if x_shape[0] != 1:
                continue
            if _canonical_dt(xdq_v.dtype) != "f32":
                continue
            N, C, H, W = x_shape
            d0_idx = producer.get(xdq_name)
            if d0_idx is None:
                continue
            d0 = graph.nodes[d0_idx]
            if (d0.op != "DequantizeLinear" or len(d0.outputs) != 1
                    or d0.outputs[0] != xdq_name or len(d0.inputs) < 3):
                continue
            qx_name, xs_name, xzp_name = d0.inputs[0], d0.inputs[1], d0.inputs[2]
            qx_v = graph.values.get(qx_name)
            if (qx_v is None or qx_v.const is not None
                    or qx_name in outputs_set or qx_name in graph.inputs):
                continue
            qx_dt = _canonical_dt(qx_v.dtype)
            if qx_dt not in ("i8", "u8"):
                continue
            if consumers.get(qx_name) != [d0_idx]:
                continue
            if consumers.get(xdq_name) != [conv_idx]:
                continue
            q0_idx = producer.get(qx_name)
            if q0_idx is None:
                continue
            q0 = graph.nodes[q0_idx]
            if (q0.op != "QuantizeLinear" or len(q0.outputs) != 1
                    or q0.outputs[0] != qx_name or len(q0.inputs) < 3
                    or q0.inputs[1] != xs_name or q0.inputs[2] != xzp_name):
                continue
            xs_v = graph.values.get(xs_name)
            xzp_v = graph.values.get(xzp_name)
            if xs_v is None or xs_v.const is None or xzp_v is None or xzp_v.const is None:
                continue
            xs_arr = _const_array(graph, xs_name)
            xzp_arr = _const_array(graph, xzp_name)
            if xs_arr is None or xs_arr.size != 1 or xzp_arr is None or xzp_arr.size != 1:
                continue
            xs = float(np.asarray(xs_arr, dtype=np.float64).reshape(-1)[0])
            xzp = int(np.asarray(xzp_arr).reshape(-1)[0])
            if not np.isfinite(xs) or xs <= 0 or xzp != 0:
                continue
            if _canonical_dt(xs_v.dtype) != "f32" or _canonical_dt(xzp_v.dtype) != qx_dt:
                continue
            wv = graph.values.get(w_name)
            conv_out_v = graph.values.get(conv_out)
            if (wv is None or wv.const is None or len(wv.shape) != 4
                    or _canonical_dt(wv.dtype) not in ("f16", "f32")
                    or conv_out_v is None or conv_out_v.const is not None
                    or len(conv_out_v.shape) != 4):
                continue
            out_shape = tuple(int(d) for d in conv_out_v.shape)
            if out_shape[0] != 1:
                continue
            OC = out_shape[1]
            if int(wv.shape[0]) != OC:
                continue
            try:
                w_arr = np.asarray(_const_array(graph, w_name), dtype=np.float32).reshape(
                    tuple(int(d) for d in wv.shape))
            except Exception:
                continue
            if not np.all(np.isfinite(w_arr)):
                continue
            attrs = conv.attrs or {}
            auto_pad = attrs.get("auto_pad", "NOTSET")
            if auto_pad in ("", None):
                auto_pad = "NOTSET"
            if auto_pad != "NOTSET":
                stats["qdq_conv_skipped"] += 1
                continue
            try:
                strides = [int(x) for x in attrs.get("strides", [1, 1])]
                dilations = [int(x) for x in attrs.get("dilations", [1, 1])]
                pads = [int(x) for x in attrs.get("pads", [0, 0, 0, 0])]
                group = int(attrs.get("group", 1))
                kernel = attrs.get("kernel_shape")
                if kernel is None:
                    kernel = [int(wv.shape[2]), int(wv.shape[3])]
                kernel = [int(x) for x in kernel]
            except Exception:
                continue
            if strides != [1, 1] or dilations != [1, 1]:
                continue
            if (len(pads) != 4 or pads[0] != pads[2] or pads[1] != pads[3]
                    or any(p < 0 for p in pads)):
                continue
            if group != 1:
                continue
            if w_arr.shape != (OC, C, kernel[0], kernel[1]):
                continue
            bias_arr = None
            if bias_name:
                bv = graph.values.get(bias_name)
                if (bv is None or bv.const is None
                        or _canonical_dt(bv.dtype) != "f32"):
                    continue
                try:
                    bias_arr = np.asarray(_const_array(graph, bias_name),
                                          dtype=np.float64).reshape(-1)
                except Exception:
                    continue
                if bias_arr.size not in (1, OC) or not np.all(np.isfinite(bias_arr)):
                    continue
                if bias_arr.size == 1:
                    bias_arr = np.broadcast_to(bias_arr, (OC,)).copy()
            q1_candidates = consumers.get(conv_out, [])
            if len(q1_candidates) != 1:
                continue
            q1_idx = q1_candidates[0]
            q1 = graph.nodes[q1_idx]
            if (q1.op != "QuantizeLinear" or len(q1.outputs) != 1):
                continue
            qy_name = q1.outputs[0]
            if (not qy_name or qy_name in outputs_set or qy_name in graph.inputs
                    or q1.inputs[0] != conv_out or len(q1.inputs) < 3):
                continue
            ys_name = q1.inputs[1]
            yzp_name = q1.inputs[2]
            qy_v = graph.values.get(qy_name)
            if (qy_v is None or qy_v.const is not None):
                continue
            qy_dt = _canonical_dt(qy_v.dtype)
            if qy_dt not in ("i8", "u8"):
                continue
            ys_v = graph.values.get(ys_name)
            yzp_v = graph.values.get(yzp_name)
            if ys_v is None or ys_v.const is None or yzp_v is None or yzp_v.const is None:
                continue
            ys_arr = _const_array(graph, ys_name)
            yzp_arr = _const_array(graph, yzp_name)
            if ys_arr is None or ys_arr.size != 1 or yzp_arr is None or yzp_arr.size != 1:
                continue
            ys = float(np.asarray(ys_arr, dtype=np.float64).reshape(-1)[0])
            yzp = int(np.asarray(yzp_arr).reshape(-1)[0])
            if not np.isfinite(ys) or ys <= 0 or yzp != 0:
                continue
            if _canonical_dt(ys_v.dtype) != "f32" or _canonical_dt(yzp_v.dtype) != qy_dt:
                continue
            d1_candidates = consumers.get(qy_name, [])
            if len(d1_candidates) != 1:
                continue
            d1_idx = d1_candidates[0]
            d1 = graph.nodes[d1_idx]
            if (d1.op != "DequantizeLinear" or len(d1.outputs) != 1
                    or d1.inputs[0] != qy_name or d1.inputs[1] != ys_name
                    or d1.inputs[2] != yzp_name):
                continue
            ydq_name = d1.outputs[0]
            if not ydq_name:
                continue
            if len({q0_idx, d0_idx, conv_idx, q1_idx, d1_idx}) != 5:
                continue
            wmax = np.max(np.abs(w_arr), axis=(1, 2, 3))
            w_scale = np.where(wmax == 0, np.float32(1.0),
                               (wmax / np.float32(127.0)).astype(np.float32))
            qw = np.zeros(w_arr.shape, dtype=np.int8)
            for oc in range(OC):
                if wmax[oc] != 0:
                    qw[oc] = np.clip(np.rint(w_arr[oc] / float(w_scale[oc])),
                                      -127, 127).astype(np.int8)
            # Conservative gate: worst-case output error from weight
            # quantization plus bias rounding must not exceed 0.5 output unit.
            weight_err = np.abs(
                w_arr - qw.astype(np.float32) * w_scale[:, None, None, None])
            bound_oc = (
                xs * 127.0 * np.sum(weight_err, axis=(1, 2, 3))
                + 0.5 * xs * w_scale.astype(np.float64))
            if float(np.max(bound_oc)) > 0.5 * ys:
                stats["qdq_conv_skipped"] += 1
                continue

            bias_int = None
            if bias_arr is not None:
                bint = np.zeros(OC, dtype=np.int64)
                for oc in range(OC):
                    bint[oc] = int(np.rint(bias_arr[oc] / (xs * float(w_scale[oc]))))
                if np.any(np.abs(bint) > 2147483647):
                    continue
                bias_int = bint.astype(np.int32)
            base = _affine_safe_name(conv.name or conv_out)
            wname_new = _affine_unique_name(graph, "K_qdqconv_w_" + base)
            wsname_new = _affine_unique_name(graph, "K_qdqconv_ws_" + base)
            wzname_new = _affine_unique_name(graph, "K_qdqconv_wzp_" + base)
            qy_new = _affine_unique_name(graph, "K_qdqconv_qy_" + base)
            graph.values[wname_new] = IR.Value(
                name=wname_new, dtype="i8", shape=tuple(int(d) for d in w_arr.shape),
                layout=wv.layout,
                const=IR.array_to_bytes(np.ascontiguousarray(qw, dtype=np.int8), "i8"),
                meta=copy.deepcopy(wv.meta))
            graph.values[wsname_new] = IR.Value(
                name=wsname_new, dtype="f32", shape=(OC,), layout=None,
                const=IR.array_to_bytes(np.ascontiguousarray(w_scale, dtype=np.float32), "f32"),
                meta={})
            graph.values[wzname_new] = IR.Value(
                name=wzname_new, dtype="i8", shape=(OC,), layout=None,
                const=IR.array_to_bytes(np.zeros((OC,), dtype=np.int8), "i8"),
                meta={})
            bname_new = None
            if bias_int is not None:
                bname_new = _affine_unique_name(graph, "K_qdqconv_b_" + base)
                graph.values[bname_new] = IR.Value(
                    name=bname_new, dtype="i32", shape=(OC,), layout=None,
                    const=IR.array_to_bytes(np.ascontiguousarray(bias_int, dtype=np.int32), "i32"),
                    meta={})
            graph.values[qy_new] = IR.Value(
                name=qy_new, dtype=qy_dt, shape=out_shape, layout=qy_v.layout,
                const=None, meta=copy.deepcopy(qy_v.meta))
            qconv_inputs = [qx_name, xs_name, xzp_name, wname_new, wsname_new,
                            wzname_new, ys_name, yzp_name]
            if bname_new is not None:
                qconv_inputs.append(bname_new)
            qconv = IR.Node(
                op="QLinearConv", domain="ai.onnx", name="qdqconv_" + base,
                inputs=qconv_inputs, outputs=[qy_new],
                attrs={
                    "auto_pad": "NOTSET",
                    "pads": [int(p) for p in pads],
                    "strides": [1, 1],
                    "dilations": [1, 1],
                    "group": 1,
                    "kernel_shape": [int(kernel[0]), int(kernel[1])],
                })
            graph.nodes[d1_idx].inputs[0] = qy_new
            old_nodes = list(graph.nodes)
            new_nodes = []
            for i, nd in enumerate(old_nodes):
                if i in (d0_idx, conv_idx, q1_idx):
                    continue
                if i == d1_idx:
                    new_nodes.append(qconv)
                new_nodes.append(nd)
            graph.nodes = new_nodes
            keep = set(graph.inputs) | set(graph.outputs)
            for nd in graph.nodes:
                for x in nd.inputs:
                    if x:
                        keep.add(x)
                for o in nd.outputs:
                    if o:
                        keep.add(o)
            for nm in list(graph.values):
                if nm not in keep:
                    del graph.values[nm]
            stats["qdq_conv_fused"] += 1
            stats["qdq_conv_removed_nodes"] += 3
            fused = True
            break
        if not fused:
            break
    return stats.get("qdq_conv_fused", 0)



def _pass_dce(graph: IR.Graph, stats: Dict[str, Any], notes: List[str]) -> int:
    stats.setdefault("dead_nodes", 0)
    stats.setdefault("dead_values", 0)
    stats.setdefault("dead_const_bytes", 0)
    producer: Dict[str, int] = {}
    for i, nd in enumerate(graph.nodes):
        for o in nd.outputs:
            if o:
                producer.setdefault(o, i)
    input_set = set(graph.inputs)
    reachable_nodes: set = set()
    stack: List[str] = [v for v in graph.outputs if v]
    seen_vals: set = set()
    while stack:
        v = stack.pop()
        if v in seen_vals:
            continue
        seen_vals.add(v)
        if v in input_set:
            continue
        pi = producer.get(v)
        if pi is None or pi in reachable_nodes:
            continue
        reachable_nodes.add(pi)
        for x in graph.nodes[pi].inputs:
            if x and x not in seen_vals:
                stack.append(x)
    kept_nodes = [nd for i, nd in enumerate(graph.nodes) if i in reachable_nodes]
    dead_nodes = len(graph.nodes) - len(kept_nodes)
    keep_vals = set(graph.inputs) | set(graph.outputs)
    for nd in kept_nodes:
        for x in nd.inputs:
            if x:
                keep_vals.add(x)
        for o in nd.outputs:
            if o:
                keep_vals.add(o)
    dead_vals = 0
    dead_const_bytes = 0
    new_values: Dict[str, IR.Value] = {}
    for name, v in graph.values.items():
        if name in keep_vals:
            new_values[name] = v
        else:
            dead_vals += 1
            if v.const is not None:
                dead_const_bytes += len(v.const)
    graph.nodes = kept_nodes
    graph.values = new_values
    stats["dead_nodes"] += dead_nodes
    stats["dead_values"] += dead_vals
    stats["dead_const_bytes"] += dead_const_bytes
    return dead_nodes + dead_vals


# ===========================================================================
# pipeline + public wrappers
# ===========================================================================

@dataclass
class PassResult:
    graph: IR.Graph
    stats: Dict[str, Any] = field(default_factory=dict)
    diagnostics: List[IR.Diagnostic] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "graph": {"name": self.graph.name, "nodes": len(self.graph.nodes),
                      "values": len(self.graph.values),
                      "inputs": list(self.graph.inputs),
                      "outputs": list(self.graph.outputs)},
            "stats": self.stats,
            "diagnostics": [d.to_dict() for d in self.diagnostics],
            "notes": list(self.notes),
        }


@dataclass
class OptimizeResult:
    graph: IR.Graph
    stats: Dict[str, Any] = field(default_factory=dict)
    diagnostics: List[IR.Diagnostic] = field(default_factory=list)
    applied: List[str] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "graph": {"name": self.graph.name, "nodes": len(self.graph.nodes),
                      "values": len(self.graph.values),
                      "inputs": list(self.graph.inputs),
                      "outputs": list(self.graph.outputs)},
            "stats": self.stats,
            "diagnostics": [d.to_dict() for d in self.diagnostics],
            "applied": list(self.applied),
            "notes": list(self.notes),
        }


def _const_bytes_total(graph: IR.Graph) -> int:
    return sum(len(v.const) for v in graph.values.values() if v.const is not None)


def fold_constants(graph: IR.Graph, *, max_elems: int = FOLD_DEFAULT_MAX_ELEMS) -> PassResult:
    g = clone_graph(graph)
    st: Dict[str, Any] = {}
    notes: List[str] = []
    _pass_fold(g, st, notes, max_elems=max_elems)
    return PassResult(graph=g, stats=st, notes=notes)


def algebraic_simplify(graph: IR.Graph) -> PassResult:
    g = clone_graph(graph)
    st: Dict[str, Any] = {}
    notes: List[str] = []
    _pass_simplify(g, st, notes)
    return PassResult(graph=g, stats=st, notes=notes)


def eliminate_identity_ops(graph: IR.Graph) -> PassResult:
    g = clone_graph(graph)
    st: Dict[str, Any] = {}
    notes: List[str] = []
    _pass_identity(g, st, notes)
    return PassResult(graph=g, stats=st, notes=notes)


def eliminate_identity_reshape(graph: IR.Graph) -> PassResult:
    """Alias of eliminate_identity_ops (恒等 reshape/squeeze 消除)."""
    return eliminate_identity_ops(graph)


def dead_code_elimination(graph: IR.Graph) -> PassResult:
    g = clone_graph(graph)
    st: Dict[str, Any] = {}
    notes: List[str] = []
    _pass_dce(g, st, notes)
    return PassResult(graph=g, stats=st, notes=notes)


def fuse_pointwise_chains(graph: IR.Graph) -> PassResult:
    if FUSED_OP not in IR.IR_OPS:
        raise IR.XmnpuError(
            "E_UNSUPPORTED_OP",
            "FusedPointwise is not registered in xmnpu_ir.IR_OPS",
            hint="update xmnpu_ir.py (kc-ir owns the op registry); fusion needs the internal IR op")
    g = clone_graph(graph).topo_sort()
    st: Dict[str, Any] = {}
    notes: List[str] = []
    _pass_fuse(g, st, notes)
    return PassResult(graph=g, stats=st, notes=notes)


def fold_conv_affine(graph: IR.Graph) -> PassResult:
    """Fold Conv->[BN]->[Mul(const)]->[Add(const)] chains (opt-in, f32 math).

    Not bit-identical to the default Conv+lowering-BN+Mul(f16)+Add(f16) chain:
    it removes intermediate f16 roundings and should be closer to the f32
    reference.  Always validate against a local golden before enabling.
    """
    g = clone_graph(graph).topo_sort()
    diags = verify_shapes(g, check_graph=True)
    if diags:
        raise IR.XmnpuError.from_diagnostics(diags)
    st: Dict[str, Any] = {}
    notes: List[str] = []
    _pass_conv_affine(g, st, notes)
    diags = verify_shapes(g, check_graph=True)
    if diags:
        raise IR.XmnpuError.from_diagnostics(
            diags + [IR.Diagnostic("E_GRAPH", "conv_affine produced an invalid graph")])
    return PassResult(graph=g, stats=st, notes=notes)


def optimize_graph(graph: IR.Graph, *, passes: Optional[Sequence[str]] = None,
                   max_iterations: int = 8, strict: bool = True) -> OptimizeResult:
    """Run the opt-in Graph IR v2 optimization pipeline and return a new Graph.

    The input graph is never mutated.  With ``strict=True`` (default) graph/shape
    errors raise ``XmnpuError``; with ``strict=False`` the input diagnostics are
    returned and no pass is applied.
    """
    if not isinstance(graph, IR.Graph):
        raise IR.XmnpuError("E_GRAPH", "optimize_graph expects a Graph IR v2 Graph")
    if passes is None:
        pass_list = [p for p in DEFAULT_PASSES]
    else:
        pass_list = []
        for p in passes:
            p = str(p).strip()
            if p in ("verify", ""):
                continue
            if p not in PASS_NAMES:
                raise IR.XmnpuError("E_ATTR_VALUE", "unknown pass %r" % (p,),
                                    hint="valid passes: " + ", ".join(PASS_NAMES))
            if p not in pass_list:
                pass_list.append(p)
        # conv_affine sees Conv->[BN]->Mul/Add chains; pointwise fusion would
        # hide those Mul/Add nodes inside FusedPointwise, so normalize the
        # order to run conv_affine before fuse regardless of listing order.
        if "conv_affine" in pass_list and "fuse" in pass_list:
            pass_list.remove("conv_affine")
            pass_list.insert(pass_list.index("fuse"), "conv_affine")
        # qdq_conv consumes QDQ+Conv; run it before fuse and after conv_affine.
        if "qdq_conv" in pass_list and "fuse" in pass_list:
            pass_list.remove("qdq_conv")
            idx = pass_list.index("fuse")
            if "conv_affine" in pass_list and pass_list.index("conv_affine") < idx:
                idx = pass_list.index("conv_affine") + 1
            pass_list.insert(idx, "qdq_conv")
    max_iter = max(1, int(max_iterations))
    t0 = time.perf_counter()
    shape_report: Dict[str, Any] = {}
    diags = verify_shapes(graph, check_graph=True, report=shape_report)
    stats: Dict[str, Any] = {
        "version": PASSES_VERSION,
        "max_iterations": max_iter,
        "requested_passes": list(pass_list),
        "input": {
            "nodes": len(graph.nodes),
            "values": len(graph.values),
            "const_bytes": _const_bytes_total(graph),
        },
        "iterations": 0,
        "elapsed_ms": 0.0,
        "unchecked_ops": list(shape_report.get("unchecked_ops", [])),
    }
    if diags:
        stats["elapsed_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
        if strict:
            raise IR.XmnpuError.from_diagnostics(
                diags, "graph failed shape/type validation (%d diagnostic(s))" % len(diags))
        return OptimizeResult(graph=clone_graph(graph), stats=stats, diagnostics=diags,
                              applied=[], notes=["input graph failed shape/type validation; no pass applied"])

    g = clone_graph(graph).topo_sort()
    notes: List[str] = []
    applied: List[str] = []
    per_pass: Dict[str, Dict[str, Any]] = {}
    for p in pass_list:
        per_pass[p] = {"runs": 0}

    def _run(p: str, st: Dict[str, Any]) -> None:
        if p == "fold":
            _pass_fold(g, st, notes)
        elif p == "simplify":
            _pass_simplify(g, st, notes)
        elif p == "identity":
            _pass_identity(g, st, notes)
        elif p == "fuse":
            if FUSED_OP not in IR.IR_OPS:
                if "fuse_skipped_unregistered" not in notes:
                    notes.append("fusion skipped: FusedPointwise not registered in xmnpu_ir")
                return
            _pass_fuse(g, st, notes)
        elif p == "conv_affine":
            _pass_conv_affine(g, st, notes)
        elif p == "qdq_conv":
            _pass_qdq_conv(g, st, notes)
        elif p == "dce":
            _pass_dce(g, st, notes)

    iters = 0
    for it in range(max_iter):
        iters += 1
        changed = False
        for p in pass_list:
            if p == "fuse" and FUSED_OP not in IR.IR_OPS:
                if not any("fusion skipped" in n for n in notes):
                    notes.append("fusion skipped: FusedPointwise not registered in xmnpu_ir")
                continue
            st = per_pass[p]
            st["runs"] += 1
            # skipped-* counters describe why a node was left alone on each
            # scan; they grow every iteration for unchanged nodes, so they must
            # not be treated as pass progress (otherwise the pipeline would
            # spin to max_iterations even after reaching a fixpoint).
            def _progress(s: Dict[str, Any]) -> int:
                return sum(v for k, v in s.items()
                           if isinstance(v, int) and k != "runs" and "skipped" not in k)
            before = _progress(st)
            before_len_nodes = len(g.nodes)
            _run(p, st)
            after = _progress(st)
            if after != before or len(g.nodes) != before_len_nodes:
                changed = True
                if p not in applied:
                    applied.append(p)
        if len(g.nodes) != stats["input"]["nodes"] and "fold" not in applied:
            pass
        # invariant check after each iteration
        vd = verify_shapes(g, check_graph=True)
        if vd:
            stats["iterations"] = iters
            stats["elapsed_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
            raise IR.XmnpuError.from_diagnostics(
                vd + [IR.Diagnostic("E_GRAPH", "optimization pass %d produced an invalid graph" % iters)])
        if not changed:
            break
    g = g.topo_sort() if g.nodes else g
    final_diags = verify_shapes(g, check_graph=True) if g.nodes else g.verify()
    if final_diags:
        raise IR.XmnpuError.from_diagnostics(final_diags)
    stats["iterations"] = iters
    stats["passes"] = {p: {k: v for k, v in per_pass[p].items() if k != "runs"} for p in pass_list}
    stats["output"] = {
        "nodes": len(g.nodes),
        "values": len(g.values),
        "const_bytes": _const_bytes_total(g),
    }
    stats["elapsed_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
    # keep metadata JSON-safe and additive only
    compact = {
        "version": PASSES_VERSION,
        "passes": list(pass_list),
        "iterations": iters,
        "input": stats["input"],
        "output": stats["output"],
        "folded_nodes": per_pass.get("fold", {}).get("folded_nodes", 0),
        "simplified_nodes": per_pass.get("simplify", {}).get("simplified_nodes", 0),
        "identity_removed": per_pass.get("identity", {}).get("identity_removed", 0),
        "fused_groups": per_pass.get("fuse", {}).get("fused_groups", 0),
        "affine_folded_groups": per_pass.get("conv_affine", {}).get("affine_folded_groups", 0),
        "qdq_conv_fused": per_pass.get("qdq_conv", {}).get("qdq_conv_fused", 0),
        "affine_removed_nodes": per_pass.get("conv_affine", {}).get("affine_removed_nodes", 0),
        "dead_nodes": per_pass.get("dce", {}).get("dead_nodes", 0),
    }
    g.metadata["xmnpu_passes"] = copy.deepcopy(compact)
    return OptimizeResult(graph=g, stats=stats, diagnostics=[], applied=applied, notes=notes)


# ===========================================================================
# CLI
# ===========================================================================

def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        prog="xmnpu_passes",
        description="xmnpu Graph IR v2 优化 passes（P3，opt-in）：导入 ONNX 并运行 "
                    "fold/simplify/identity/fuse/conv_affine/dce，打印统计。")
    ap.add_argument("model", help="input .onnx model path")
    ap.add_argument("--shape", action="append", default=[], metavar="NAME=DX...",
                    help="静态 shape 绑定（可重复）")
    ap.add_argument("--default-batch", type=int, default=None)
    ap.add_argument("--default-dims", action="append", default=[], metavar="SYM=INT")
    ap.add_argument("--passes", default=",".join(DEFAULT_PASSES),
                    help="comma list of passes from %s (default: %s); conv_affine is opt-in only"
                         % (",".join(PASS_NAMES), ",".join(DEFAULT_PASSES)))
    ap.add_argument("--max-iterations", type=int, default=8)
    ap.add_argument("--no-verify", action="store_true")
    ap.add_argument("--out", metavar="FILE", help="write optimized IR v2 JSON (fused nodes preserved)")
    ap.add_argument("--out-expanded", metavar="FILE", help="write expanded (lowering-ready) IR v2 JSON")
    ap.add_argument("--json", action="store_true", help="machine-readable JSON output")
    args = ap.parse_args(argv)
    try:
        from xmnpu_onnx_importer import import_onnx, parse_shape_spec, parse_default_dims  # late import
        shape_arg: Any = None
        if args.shape:
            merged: Dict[str, Any] = {}
            for item in args.shape:
                merged.update(parse_shape_spec(item))
            shape_arg = merged
        dims_arg: Any = None
        if args.default_dims:
            merged_d: Dict[str, Any] = {}
            for item in args.default_dims:
                merged_d.update(parse_default_dims(item))
            dims_arg = merged_d
        graph = import_onnx(args.model, shape=shape_arg, default_batch=args.default_batch,
                            default_dims=dims_arg, verify=not args.no_verify)
        passes = [p.strip() for p in args.passes.split(",") if p.strip()]
        res = optimize_graph(graph, passes=passes, max_iterations=args.max_iterations, strict=True)
        out_d: Dict[str, Any] = res.to_dict()
        if args.out:
            res.graph.save(args.out)
            out_d["out"] = os.path.abspath(args.out)
        if args.out_expanded:
            eg = expand_fused(res.graph)
            eg.save(args.out_expanded)
            out_d["out_expanded"] = os.path.abspath(args.out_expanded)
        if args.json:
            print(json.dumps(out_d, indent=2, ensure_ascii=False, sort_keys=True))
        else:
            print("[xmnpu_passes] %s" % args.model)
            print("  nodes: %d -> %d, values: %d -> %d, const_bytes: %d -> %d, elapsed: %.2f ms"
                  % (res.stats["input"]["nodes"], res.stats["output"]["nodes"],
                     res.stats["input"]["values"], res.stats["output"]["values"],
                     res.stats["input"]["const_bytes"], res.stats["output"]["const_bytes"],
                     res.stats["elapsed_ms"]))
            print("  passes: " + json.dumps(res.stats.get("passes", {}), ensure_ascii=False, sort_keys=True))
            if res.notes:
                print("  notes: " + "; ".join(res.notes))
        return 0
    except IR.XmnpuError as exc:
        if args.json:
            print(json.dumps(exc.to_dict(), indent=2, ensure_ascii=False))
        else:
            print(exc.format(), file=sys.stderr)
            for d in exc.diagnostics[1:]:
                print("  " + str(d), file=sys.stderr)
        return 2
    except Exception as exc:
        err = IR.XmnpuError("E_INTERNAL", "%s: %s" % (type(exc).__name__, exc))
        if args.json:
            print(json.dumps(err.to_dict(), indent=2, ensure_ascii=False))
        else:
            print(err.format(), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
