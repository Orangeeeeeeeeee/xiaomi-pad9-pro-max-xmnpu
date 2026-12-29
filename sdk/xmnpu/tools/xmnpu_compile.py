#!/usr/bin/env python3
"""xmnpu_compile — xmnpu 通用 NPU 编译器 CLI / Python API（P0）。

流程：ONNX -> IR v2（xmnpu_onnx_importer）-> 诊断 -> 现有 P0 lowering（xmnpu_onnx_min）-> xmnpu 图编译器
（xmnpu_graph_compiler.compile_graph）-> plan（.xkg）。P0 阶段只有现有 11 个可 lowering 算子；其它 IR v2
合法算子会得到结构化 E_LOWERING 诊断（退出码 3），不会崩溃。

用法：
  tools/mlvenv/bin/python tools/xmnpu_compile.py model.onnx --out build/foo
  tools/mlvenv/bin/python tools/xmnpu_compile.py model.onnx --analyze-only --emit-ir
  tools/mlvenv/bin/python tools/xmnpu_compile.py model.onnx --shape input=1x3x224x224 --precision f16
  tools/mlvenv/bin/python tools/xmnpu_compile.py model.onnx --precision f16 --out build/foo --bundle-dir build/bundle
退出码：0 成功；2 导入/IR/校验/诊断错误；3 IR 合法但 lowering 尚不支持（P1 待补算子）。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

_TOOLS_DIR = os.path.dirname(os.path.abspath(__file__))
if _TOOLS_DIR not in sys.path:
    sys.path.insert(0, _TOOLS_DIR)

from xmnpu_ir import Diagnostic, Graph, XmnpuError, canonical_dtype, numpy_dtype  # noqa: E402
from xmnpu_onnx_importer import (  # noqa: E402
    implemented_ops,
    import_onnx,
    lowerable_diagnostics,
    parse_default_dims,
    parse_shape_spec,
    to_legacy_ir,
)

# M8N real-input packing helpers (Q128 中3 closure); late-safe import.
try:
    from xmnpu_p2_tma_probe_m8n import (  # noqa: E402
        pack_m8n_ab, unpack_m8n_ab, validate_m8n_ab,
        M8N_INPUT_NAME, M8N_INPUT_BYTES, M8N_PACK_RULE,
    )
except Exception:  # pragma: no cover
    pack_m8n_ab = unpack_m8n_ab = validate_m8n_ab = None  # type: ignore
    M8N_INPUT_NAME = "ab"
    M8N_INPUT_BYTES = 32768
    M8N_PACK_RULE = "pack_m8n_ab(a[8,8], b[8,512]) -> 32768 bytes"

VALID_PRECISIONS = ("auto", "f32", "f16", "i8", "u8")
VALID_LOWERING = ("auto", "p0", "p1")
VALID_TILE_BACKENDS = ("off", "tileir")
VALID_GEMM_BACKENDS = ("conv", "ab2b-m8n")

def _apply_ab2b_m8n_conversion(graph: Any, backend: str) -> bool:
    """Opt-in rewrite of a precise f32 MatMul/Gemm into gemm_f32_m8k8_ab2b.

    Returns True when the graph was rewritten.  Raises XmnpuError with the
    Q125 diagnostic codes when backend='ab2b-m8n' but the graph is not an
    exact match (no silent fallback to conv).  backend != 'ab2b-m8n' is a
    no-op.
    """
    if backend != "ab2b-m8n":
        return False
    nodes = list(getattr(graph, "nodes", []) or [])
    if len(nodes) != 1:
        raise XmnpuError("E_GEMM_M8N_BACKEND_REQUIRED",
                         "ab2b-m8n requires a single qualifying MatMul/Gemm node "
                         "(got %d node(s))" % len(nodes),
                         hint="only a one-node graph MatMul/Gemm A[8,8] x B[8,512] "
                              "f32 with B a constant initializer and A a runtime "
                              "input can be converted")
    node = nodes[0]
    if node.op not in ("MatMul", "Gemm"):
        raise XmnpuError("E_GEMM_M8N_BACKEND_REQUIRED",
                         "ab2b-m8n requires a MatMul or Gemm node (got %r)" % (node.op,),
                         hint="only MatMul/Gemm of exact geometry can be converted")
    vals = getattr(graph, "values", {}) or {}
    if len(node.inputs) < 2 or len(node.outputs) < 1:
        raise XmnpuError("E_GEMM_M8N_BACKEND_REQUIRED",
                         "ab2b-m8n requires two inputs and one output",
                         hint="MatMul/Gemm must have A, B (and optional C for Gemm)")
    a_val = vals.get(node.inputs[0])
    b_val = vals.get(node.inputs[1])
    out_val = vals.get(node.outputs[0])
    if a_val is None or b_val is None or out_val is None:
        raise XmnpuError("E_GEMM_M8N_BACKEND_REQUIRED",
                         "ab2b-m8n could not resolve A/B/output values",
                         hint="ensure A is a graph input and B is a constant initializer")
    # dtype: E_DTYPE (not geometry) per Q125
    if not (str(a_val.dtype).lower() == "f32" and str(b_val.dtype).lower() == "f32"
            and str(out_val.dtype).lower() == "f32"):
        raise XmnpuError("E_DTYPE",
                         "gemm_f32_m8k8_ab2b requires f32 inputs/outputs "
                         "(A=%s, B=%s, C=%s)" % (a_val.dtype, b_val.dtype, out_val.dtype),
                         node=getattr(node, "name", None), op=node.op,
                         hint="use f32 MatMul/Gemm (f16/f64 are not supported)")
    # structural contract: A runtime input, B const initializer, output graph output
    inputs = list(getattr(graph, "inputs", []) or [])
    outputs = list(getattr(graph, "outputs", []) or [])
    if node.inputs[0] not in inputs:
        raise XmnpuError("E_GEMM_M8N_BACKEND_REQUIRED",
                         "ab2b-m8n requires A to be a runtime graph input "
                         "(got %r)" % (node.inputs[0],),
                         hint="A must be a runtime input; constant-folded A has no node to convert")
    if getattr(b_val, "const", None) is None:
        raise XmnpuError("E_GEMM_M8N_BACKEND_REQUIRED",
                         "ab2b-m8n requires B to be a constant initializer",
                         hint="B must be an initializer (non-constant B cannot be packed)")
    if node.outputs[0] not in outputs:
        raise XmnpuError("E_GEMM_M8N_BACKEND_REQUIRED",
                         "ab2b-m8n requires the node output to be a graph output",
                         hint="the MatMul/Gemm result must be the graph output")
    # geometry / attributes
    if not (len(a_val.shape) == 2 and len(b_val.shape) == 2 and len(out_val.shape) == 2):
        raise XmnpuError("E_GEMM_M8N_GEOMETRY",
                         "gemm_f32_m8k8_ab2b requires rank-2 A/B/C "
                         "(got %r, %r, %r)" % (tuple(a_val.shape), tuple(b_val.shape),
                                                tuple(out_val.shape)),
                         node=getattr(node, "name", None), op=node.op)
    if not (tuple(a_val.shape) == (8, 8) and tuple(b_val.shape) == (8, 512)
            and tuple(out_val.shape) == (8, 512)):
        raise XmnpuError("E_GEMM_M8N_GEOMETRY",
                         "gemm_f32_m8k8_ab2b requires A[8,8] x B[8,512] -> C[8,512] "
                         "(got %r x %r -> %r)" % (tuple(a_val.shape), tuple(b_val.shape),
                                                  tuple(out_val.shape)),
                         node=getattr(node, "name", None), op=node.op)
    if node.op == "Gemm":
        attrs = node.attrs or {}
        alpha = attrs.get("alpha", 1.0)
        beta = attrs.get("beta", 1.0)
        transA = bool(attrs.get("transA", 0))
        transB = bool(attrs.get("transB", 0))
        has_c = len(node.inputs) >= 3
        if transA or transB:
            raise XmnpuError("E_GEMM_M8N_GEOMETRY",
                             "gemm_f32_m8k8_ab2b does not support transpose "
                             "(transA=%s, transB=%s)" % (transA, transB),
                             node=getattr(node, "name", None), op=node.op)
        if alpha != 1.0:
            raise XmnpuError("E_GEMM_M8N_GEOMETRY",
                             "gemm_f32_m8k8_ab2b requires alpha=1 (got %r)" % (alpha,),
                             node=getattr(node, "name", None), op=node.op)
        if has_c and beta != 0.0:
            raise XmnpuError("E_GEMM_M8N_GEOMETRY",
                             "gemm_f32_m8k8_ab2b does not support bias "
                             "(beta=%r)" % (beta,),
                             node=getattr(node, "name", None), op=node.op)
    node.op = "gemm_f32_m8k8_ab2b"
    return True
P1_PRECISIONS = ("auto", "f16")
TOOL_VERSION = "0.2-p1"
EXIT_OK = 0
EXIT_ERROR = 2
EXIT_LOWERING_UNSUPPORTED = 3

# ---- P3 automatic large-plan segmentation (task-86) ------------------------
PLAN_SEGMENTATION_SCHEMA = "xmnpu.segmentation.v1"
PLAN_SPLIT_NODE_THRESHOLD = 4096       # auto-split when plan node count exceeds this
PLAN_SPLIT_SEGMENT_NODES = 3000        # default safe segment size (runner --split-nodes)
PLAN_SINGLE_INSTANTIATE_MAX_NODES = 7081
PLAN_SINGLE_INSTANTIATE_MAX_ARGBYTES = 1622452
PLAN_SEGMENT_SAFE_ARGBYTES = 1400000   # headroom under the observed 1,622,452 B limit


def _plan_node_arg_bytes(arg_tok: str) -> int:
    """Conservative runner xparam payload bytes for one ``arg=...`` plan token.

    Mirrors tools/npu/src/xmnpu_kgraph_run.cpp parse_param(): payload size
    (u32=4; u64/ptr/va=8; raw/va5=len(hex)/2; tma=64) plus the 16-byte xparam
    descriptor overhead.  Sizing estimate only (never rejects a plan).
    """
    spec = arg_tok.split("=", 1)[1] if "=" in arg_tok else ""
    parts = spec.split(":")
    kind = parts[0] if parts else ""
    if kind == "u32":
        payload = 4
    elif kind in ("u64", "ptr", "va"):
        payload = 8
    elif kind in ("raw", "va5"):
        payload = len(parts[1]) // 2 if len(parts) > 1 else 0
    elif kind == "tma":
        payload = 64
    else:
        payload = 8
    return 16 + payload


def summarize_plan_for_segmentation(plan_text: str) -> Dict[str, Any]:
    """Lightweight plan scan: node list order + per-node arg-byte estimates."""
    nodes = 0
    arg_bytes = 0
    node_arg_bytes: List[int] = []
    edges = 0
    bufs = 0
    subbufs = 0
    buf_bytes = 0
    for raw in plan_text.splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        toks = line.split()
        kw = toks[0]
        if kw == "node":
            nodes += 1
            nb = 0
            for tok in toks[4:]:
                if tok.startswith("arg="):
                    nb += _plan_node_arg_bytes(tok)
            node_arg_bytes.append(nb)
            arg_bytes += nb
        elif kw == "edge":
            edges += 1
        elif kw == "buf":
            bufs += 1
            if len(toks) > 2:
                try:
                    buf_bytes += int(toks[2])
                except ValueError:
                    pass
        elif kw == "subbuf":
            subbufs += 1
    return {
        "plan_nodes": nodes,
        "plan_edges": edges,
        "plan_bufs": bufs,
        "plan_subbufs": subbufs,
        "plan_buf_bytes": buf_bytes,
        "plan_arg_bytes_est": arg_bytes,
        "node_arg_bytes": node_arg_bytes,
        "max_node_arg_bytes_est": max(node_arg_bytes) if node_arg_bytes else 0,
    }


def compute_plan_segmentation(
    plan: Any,
    *,
    split_nodes: Optional[int] = None,
    node_threshold: int = PLAN_SPLIT_NODE_THRESHOLD,
    segment_nodes: int = PLAN_SPLIT_SEGMENT_NODES,
    arg_bytes_limit: int = PLAN_SINGLE_INSTANTIATE_MAX_ARGBYTES,
    safe_arg_bytes: int = PLAN_SEGMENT_SAFE_ARGBYTES,
    force: bool = False,
) -> Dict[str, Any]:
    """Compute a safe ``--split-nodes`` segmentation for a plan (host-only).

    Auto-triggers only when the plan has more than ``node_threshold`` nodes or
    more than ``arg_bytes_limit`` estimated arg-bytes.  Small plans stay
    untouched (empty ``runner_args``); the plan text itself is never rewritten
    (runner segments the same plan sequentially).  ``split_nodes=0`` disables
    auto segmentation, ``split_nodes=N`` forces N nodes per segment (capped to
    a safe size when N exceeds the observed single-instantiate limits).
    """
    if isinstance(plan, dict):
        plan_text = plan.get("plan", "")
    else:
        plan_text = plan
    if not isinstance(plan_text, str):
        raise XmnpuError("E_INPUT", "compute_plan_segmentation expects plan text or compiled dict")
    if node_threshold < 1 or segment_nodes < 1 or arg_bytes_limit < 1:
        raise XmnpuError("E_ATTR_VALUE", "segmentation thresholds must be positive integers")
    if split_nodes is not None:
        if isinstance(split_nodes, bool) or not isinstance(split_nodes, int) or split_nodes < 0:
            raise XmnpuError("E_ATTR_VALUE",
                             f"split_nodes must be a non-negative integer, got {split_nodes!r}",
                             hint="use 0 to disable auto segmentation or a positive segment size")
    info = summarize_plan_for_segmentation(plan_text)
    nodes = info["plan_nodes"]
    arg_bytes = info["plan_arg_bytes_est"]
    max_node = info["max_node_arg_bytes_est"]
    node_arg_bytes: List[int] = info["node_arg_bytes"]
    issues: List[str] = []
    notes: List[str] = []
    exceeds_nodes = nodes > node_threshold
    exceeds_args = arg_bytes > arg_bytes_limit
    disabled = split_nodes == 0
    triggered = False
    reason: Optional[str] = None
    requested = split_nodes
    clamped = False
    effective = 0
    if disabled:
        if exceeds_nodes or exceeds_args:
            issues.append(
                "segmentation disabled (split_nodes=0) but plan exceeds safe limits: "
                "%d nodes (threshold %d), ~%d arg-bytes (limit %d)"
                % (nodes, node_threshold, arg_bytes, arg_bytes_limit))
    elif requested is not None:
        triggered = True
        reason = "explicit split_nodes=%d" % requested
        effective = requested
    elif force or exceeds_nodes or exceeds_args:
        triggered = True
        if force and not (exceeds_nodes or exceeds_args):
            reason = "forced"
        elif exceeds_nodes and exceeds_args:
            reason = "plan exceeds node threshold and arg-byte limit"
        elif exceeds_nodes:
            reason = "plan node count %d > %d" % (nodes, node_threshold)
        else:
            reason = "plan arg-bytes ~%d > %d" % (arg_bytes, arg_bytes_limit)
        effective = segment_nodes
    if triggered:
        # Choose a uniform segment size whose actual contiguous windows stay
        # under the arg-byte budget (with headroom for auto; observed limit for
        # explicit overrides) and <= the observed node limit.
        prefix_all = [0]
        for nb in node_arg_bytes:
            prefix_all.append(prefix_all[-1] + nb)

        def _max_window_args(k: int) -> int:
            if k < 1 or nodes == 0:
                return 0
            best = 0
            for start in range(0, nodes, k):
                end = min(nodes, start + k)
                best = max(best, prefix_all[end] - prefix_all[start])
            return best

        cap = PLAN_SINGLE_INSTANTIATE_MAX_NODES
        if effective > cap:
            notes.append("requested split_nodes=%d clamped to %d (observed node limit)"
                         % (effective, cap))
            clamped = True
            effective = cap
        if nodes > 0 and effective > nodes:
            effective = nodes
        budget = arg_bytes_limit if requested is not None else safe_arg_bytes
        while effective > 1 and _max_window_args(effective) > budget:
            win = _max_window_args(effective)
            new = max(1, min(effective - 1, (effective * budget) // max(1, win)))
            if requested is not None:
                notes.append("requested split_nodes=%d clamped to %d (arg-byte budget %d)"
                             % (effective, new, budget))
            else:
                notes.append("auto segment size %d reduced to %d (arg-byte budget %d)"
                             % (effective, new, budget))
            clamped = True
            effective = new
        if max_node > arg_bytes_limit:
            issues.append(
                "a single node has ~%d arg-bytes > observed limit %d; even a "
                "1-node segment may fail" % (max_node, arg_bytes_limit))
    segments: List[Dict[str, Any]] = []
    max_seg_nodes = 0
    max_seg_args = 0
    if triggered and effective > 0 and nodes > 0:
        prefix = [0]
        for nb in node_arg_bytes:
            prefix.append(prefix[-1] + nb)
        for start in range(0, nodes, effective):
            end = min(nodes, start + effective)
            seg_args = prefix[end] - prefix[start]
            segments.append({
                "index": len(segments),
                "start": start,
                "end": end,
                "nodes": end - start,
                "arg_bytes_est": seg_args,
            })
            max_seg_nodes = max(max_seg_nodes, end - start)
            max_seg_args = max(max_seg_args, seg_args)
        if max_seg_nodes > PLAN_SINGLE_INSTANTIATE_MAX_NODES:
            issues.append("segment node count %d exceeds observed limit %d"
                          % (max_seg_nodes, PLAN_SINGLE_INSTANTIATE_MAX_NODES))
        if max_seg_args > arg_bytes_limit:
            issues.append("segment arg-bytes ~%d exceeds observed limit %d"
                          % (max_seg_args, arg_bytes_limit))
    if triggered and not segments and nodes > 0:
        issues.append("segmentation produced no segments for %d nodes" % nodes)
    runner_args = (["--split-nodes", str(effective), "--no-inspect"]
                   if triggered and effective > 0 else [])
    command = "xmnpu_kgraph_run --plan plan.xkg --elf-dir elfs"
    if runner_args:
        command += " " + " ".join(runner_args)
    command += " [--in-file ... --out-file ...]"
    segment_count = len(segments) if triggered else (1 if nodes else 0)
    return {
        "schema": PLAN_SEGMENTATION_SCHEMA,
        "plan_nodes": nodes,
        "plan_edges": info["plan_edges"],
        "plan_bufs": info["plan_bufs"],
        "plan_subbufs": info["plan_subbufs"],
        "plan_buf_bytes": info["plan_buf_bytes"],
        "plan_arg_bytes_est": arg_bytes,
        "max_node_arg_bytes_est": max_node,
        "node_threshold": node_threshold,
        "arg_bytes_limit": arg_bytes_limit,
        "observed_single_instantiate_limits": {
            "nodes": PLAN_SINGLE_INSTANTIATE_MAX_NODES,
            "arg_bytes": PLAN_SINGLE_INSTANTIATE_MAX_ARGBYTES,
        },
        "triggered": triggered,
        "reason": reason,
        "disabled": disabled,
        "requested_split_nodes": requested,
        "split_nodes": effective if triggered else 0,
        "clamped": clamped,
        "segment_count": segment_count,
        "segments": segments,
        "max_segment_nodes": max_seg_nodes if segments else (nodes if not triggered else 0),
        "max_segment_arg_bytes_est": max_seg_args if segments else (arg_bytes if not triggered else 0),
        "runner_args": runner_args,
        "runner_command": command,
        "issues": issues,
        "notes": notes,
        "ok": not issues,
    }


@dataclass
class CompileResult:
    model: str
    status: str  # ok | lowering_unsupported | analyze_only
    graph: Graph
    precision: str
    diagnostics: List[Diagnostic] = field(default_factory=list)
    ir_path: Optional[str] = None
    plan_path: Optional[str] = None
    out_dir: Optional[str] = None
    plan_bytes: int = 0
    outputs_fnv64: Dict[str, str] = field(default_factory=dict)
    report: Dict[str, Any] = field(default_factory=dict)
    # P1 lowering artifacts (also for the P0 legacy path, for a uniform API):
    legacy_ir: Optional[Dict[str, Any]] = None
    compiled: Optional[Dict[str, Any]] = None
    io_layout: Optional[Dict[str, Any]] = None
    lowering_stats: Dict[str, Any] = field(default_factory=dict)
    lowering_notes: List[str] = field(default_factory=list)
    # Filled when run_reference=True: {"outputs": {name: logical np.ndarray},
    # "outputs_fnv64": {name: hex}, "precision": dtype}; else None.
    interpret_result: Optional[Dict[str, Any]] = None
    # M8N real-input packing metadata (Q128 中3 closure); None unless
    # gemm_backend='ab2b-m8n' produced a converted graph.
    m8n_ab: Optional[bytes] = None
    m8n_input: Optional[Dict[str, Any]] = None
    # Filled when compile_model(..., bundle_dir=...) exported a runtime bundle
    # (tools/xmnpu_kgraph_bundle.py): manifest dict / directory / ok flag.
    runtime_bundle: Optional[Dict[str, Any]] = None
    bundle_dir: Optional[str] = None
    bundle_ok: bool = False
    # P2 TileIR 物化（out_dir/elfs/tile_<12hex>.elf；None 表示本次编译未产物化）
    tile_elf_path: Optional[str] = None
    tile_elf_sha256: Optional[str] = None
    # 动态 elem/phase ELF 物化（out_dir/elem_<8hex>.elf / phase_<8hex>.elf）
    elem_elf_path: Optional[str] = None
    elem_elf_sha256: Optional[str] = None
    phase_elf_path: Optional[str] = None
    phase_elf_sha256: Optional[str] = None
    # P3 自动分段（compute_plan_segmentation 结果；小图未触发时为未触发摘要）
    segmentation: Optional[Dict[str, Any]] = None

    def to_dict(self) -> Dict[str, Any]:
        return self.report


def _shape_arg(shape: Any) -> Any:
    if shape is None:
        return None
    if isinstance(shape, dict):
        return {k: tuple(v) for k, v in shape.items()}
    if isinstance(shape, str):
        return parse_shape_spec(shape)
    raise XmnpuError("E_SHAPE_INFER", f"unsupported shape argument type: {type(shape).__name__}")


def _dims_arg(default_dims: Any) -> Any:
    if default_dims is None:
        return None
    if isinstance(default_dims, dict):
        return {str(k): int(v) for k, v in default_dims.items()}
    if isinstance(default_dims, str):
        return parse_default_dims(default_dims)
    raise XmnpuError("E_SHAPE_INFER", f"unsupported default_dims type: {type(default_dims).__name__}")


def _graph_report(g: Graph) -> Dict[str, Any]:
    meta = g.metadata or {}
    inputs = []
    for name in g.inputs:
        v = g.value(name)
        inputs.append({"name": name, "dtype": v.dtype, "shape": list(v.shape)})
    outputs = []
    for name in g.outputs:
        v = g.value(name)
        outputs.append({"name": name, "dtype": v.dtype, "shape": list(v.shape)})
    ops: Dict[str, int] = {}
    for nd in g.nodes:
        ops[nd.op] = ops.get(nd.op, 0) + 1
    return {
        "name": g.name,
        "ir_version": meta.get("ir_version"),
        "opset": g.opset,
        "nodes": len(g.nodes),
        "values": len(g.values),
        "constants": sum(1 for v in g.values.values() if v.const is not None),
        "ops": dict(sorted(ops.items())),
        "inputs": inputs,
        "outputs": outputs,
        "fold": meta.get("fold"),
    }


_QUANT_ROUTE_OPS = frozenset({
    "QuantizeLinear", "DequantizeLinear", "QLinearConv", "QLinearMatMul",
    "QLinearAdd", "QLinearGlobalAveragePool", "QLinearConcat", "QLinearMul",
})


def _has_quantized_route(graph: Graph) -> bool:
    """True when the graph needs the int8/u8 quantized lowering route."""
    return any(nd.op in _QUANT_ROUTE_OPS for nd in graph.nodes)


def _extract_m8n_b(graph: Any) -> "np.ndarray":
    import numpy as np
    vals = getattr(graph, "values", {}) or {}
    nodes = list(getattr(graph, "nodes", []) or [])
    if not nodes:
        raise XmnpuError("E_M8N_INPUT_REQUIRED",
                         "cannot extract M8N B: graph has no node")
    node = nodes[0]
    b_val = vals.get(node.inputs[1])
    if b_val is None or getattr(b_val, "const", None) is None:
        raise XmnpuError("E_M8N_INPUT_REQUIRED",
                         "M8N B is not a constant initializer; provide m8n_b explicitly")
    arr = np.frombuffer(b_val.const, dtype="<f4").reshape(-1)
    try:
        shape = tuple(int(v) for v in getattr(b_val, "shape", ()))
    except Exception:
        shape = ()
    if shape and int(np.prod(shape)) != arr.size:
        raise XmnpuError("E_M8N_INPUT_REQUIRED",
                         "M8N B initializer size mismatch")
    if arr.size != 8 * 512:
        raise XmnpuError("E_M8N_INPUT_REQUIRED",
                         "M8N B initializer must have 4096 f32 values (got %d)"
                         % arr.size)
    if not np.all(np.isfinite(arr)):
        raise XmnpuError("E_M8N_INPUT_NONFINITE",
                         "M8N B initializer contains non-finite values")
    return arr.reshape(8, 512).astype(np.float32, copy=True)


def _m8n_nonfinite_error(msg: str) -> XmnpuError:
    return XmnpuError("E_M8N_INPUT_NONFINITE", msg)


def _m8n_validate_packed(raw: bytes) -> bytes:
    try:
        validate_m8n_ab(raw)
    except ValueError as exc:
        msg = str(exc)
        if "E_M8N_INPUT_NONFINITE" in msg or "non-finite" in msg:
            raise _m8n_nonfinite_error(msg)
        raise XmnpuError("E_M8N_INPUT_REQUIRED", msg)
    return raw


def _m8n_b_bytes(b: Any) -> bytes:
    import numpy as np
    return np.ascontiguousarray(b, dtype="<f4").tobytes()


def _m8n_b_sha256(b: Any) -> str:
    return hashlib.sha256(_m8n_b_bytes(b)).hexdigest()


def _m8n_load_input_path(path: Any, kind: str) -> Any:
    import numpy as np
    p = os.fspath(path)
    try:
        with open(p, "rb") as f:
            raw = f.read()
    except OSError as exc:
        raise XmnpuError("E_M8N_INPUT_REQUIRED",
                         f"cannot read M8N {kind} input file {p!r}: {exc}")
    if kind == "ab":
        if len(raw) != M8N_INPUT_BYTES:
            raise XmnpuError("E_M8N_INPUT_REQUIRED",
                             f"M8N ab file {p!r} must be {M8N_INPUT_BYTES} bytes (got {len(raw)})")
        return raw
    if kind == "a":
        n, shape = 8 * 8, (8, 8)
    elif kind == "b":
        n, shape = 8 * 512, (8, 512)
    else:
        raise XmnpuError("E_M8N_INPUT_REQUIRED", f"unknown M8N input kind {kind!r}")
    want = n * 4
    if len(raw) != want:
        raise XmnpuError("E_M8N_INPUT_REQUIRED",
                         f"M8N {kind} file {p!r} must be {want} bytes (got {len(raw)})")
    return np.frombuffer(raw, dtype="<f4").astype(np.float32, copy=True).reshape(shape)


def _coerce_m8n_ab_bytes(x: Any) -> bytes:
    # path support (str/PathLike) is handled by _m8n_load_input_path before
    # this function; keep here as a guard for direct callers.
    if isinstance(x, (bytes, bytearray)):
        raw = bytes(x)
    elif isinstance(x, np.ndarray):
        if x.dtype == np.uint8:
            raw = x.tobytes()
        else:
            raise XmnpuError("E_M8N_INPUT_REQUIRED",
                             "packed ab array must be uint8 bytes")
    else:
        raise XmnpuError("E_M8N_INPUT_REQUIRED",
                         "packed ab must be bytes/bytearray/uint8 ndarray")
    return _m8n_validate_packed(raw)


def _resolve_m8n_ab_from_mapping(m: Any, graph: Any) -> "Optional[bytes]":
    if not isinstance(m, dict):
        return None
    for key in ("ab", "packed", "ab_bytes", "data", "input"):
        if key in m:
            return _coerce_m8n_ab_bytes(m[key])
    a = None
    b = None
    for ka in ("a", "A", "x", "input_a", "A_input", "lhs"):
        if ka in m:
            a = m[ka]
            break
    for kb in ("b", "B", "w", "weight", "input_b", "B_const", "rhs"):
        if kb in m:
            b = m[kb]
            break
    if a is None and b is None:
        return None
    if a is None:
        raise XmnpuError("E_M8N_INPUT_REQUIRED",
                         "M8N input mapping has B but no A")
    if b is None:
        if graph is None:
            raise XmnpuError("E_M8N_INPUT_REQUIRED",
                             "M8N input mapping has A but no B and no graph B")
        b = _extract_m8n_b(graph)
    try:
        packed = pack_m8n_ab(a, b)
    except ValueError as exc:
        msg = str(exc)
        if "E_M8N_INPUT_NONFINITE" in msg or "non-finite" in msg:
            raise _m8n_nonfinite_error(msg)
        raise XmnpuError("E_M8N_INPUT_REQUIRED", msg)
    return _m8n_validate_packed(packed)


def _resolve_m8n_ab_input(*, m8n_ab: Any, m8n_a: Any, m8n_b: Any,
                           m8n_inputs: Any, sample_inputs: Any,
                           input_hex: Any, graph: Any,
                           run_reference: bool, allow_synthetic: bool):
    import numpy as np
    # Optional path support: read raw bytes/arrays from files when given a
    # filesystem path, so the API and CLI share one code path.
    if isinstance(m8n_ab, (str, os.PathLike)):
        m8n_ab = _m8n_load_input_path(m8n_ab, "ab")
    if isinstance(m8n_a, (str, os.PathLike)):
        m8n_a = _m8n_load_input_path(m8n_a, "a")
    if isinstance(m8n_b, (str, os.PathLike)):
        m8n_b = _m8n_load_input_path(m8n_b, "b")
    packed = None
    # 1. explicit packed ab
    if m8n_ab is not None:
        if isinstance(m8n_ab, dict):
            packed = _resolve_m8n_ab_from_mapping(m8n_ab, graph)
            if packed is None:
                raise XmnpuError("E_M8N_INPUT_REQUIRED",
                                 "m8n_ab mapping did not contain A/B/ab")
        else:
            packed = _coerce_m8n_ab_bytes(m8n_ab)
    # 2. explicit a/b
    elif m8n_a is not None or m8n_b is not None:
        a = m8n_a
        b = m8n_b
        if a is None:
            raise XmnpuError("E_M8N_INPUT_REQUIRED", "m8n_a is required")
        if b is None:
            if graph is None:
                raise XmnpuError("E_M8N_INPUT_REQUIRED",
                                 "m8n_b is required (no graph B available)")
            b = _extract_m8n_b(graph)
        try:
            packed = pack_m8n_ab(a, b)
        except ValueError as exc:
            msg = str(exc)
            if "E_M8N_INPUT_NONFINITE" in msg or "non-finite" in msg:
                raise _m8n_nonfinite_error(msg)
            raise XmnpuError("E_M8N_INPUT_REQUIRED", msg)
        packed = _m8n_validate_packed(packed)
    # 3. m8n_inputs
    elif m8n_inputs is not None:
        if isinstance(m8n_inputs, dict):
            packed = _resolve_m8n_ab_from_mapping(m8n_inputs, graph)
            if packed is None:
                raise XmnpuError("E_M8N_INPUT_REQUIRED",
                                 "m8n_inputs mapping did not contain A/B/ab")
        else:
            packed = _coerce_m8n_ab_bytes(m8n_inputs)
    # 4. sample_inputs
    elif sample_inputs is not None:
        if isinstance(sample_inputs, dict):
            packed = _resolve_m8n_ab_from_mapping(sample_inputs, graph)
            if packed is None:
                raise XmnpuError("E_M8N_INPUT_REQUIRED",
                                 "sample_inputs mapping did not contain A/B/ab")
        else:
            packed = _coerce_m8n_ab_bytes(sample_inputs)
    # 5. input_hex['ab']
    elif isinstance(input_hex, dict) and "ab" in input_hex:
        try:
            packed = bytes.fromhex(input_hex["ab"])
        except ValueError as exc:
            raise XmnpuError("E_M8N_INPUT_REQUIRED",
                             f"invalid M8N ab hex: {exc}")
        packed = _m8n_validate_packed(packed)
    else:
        packed = None

    if packed is None:
        if allow_synthetic or (not run_reference):
            packed = bytes(M8N_INPUT_BYTES)
            synthetic = True
        else:
            raise XmnpuError(
                "E_M8N_INPUT_REQUIRED",
                "M8N run_reference requires a real A/B input; pass m8n_a/m8n_b, "
                "m8n_ab, m8n_inputs or sample_inputs (or m8n_allow_synthetic=True)",
                hint=M8N_PACK_RULE)
    else:
        synthetic = False
        # B is bound to the ONNX initializer for the frozen recipe: any
        # supplied real input (packed ab, mapping, hex or explicit B) must
        # reproduce the graph initializer B bit-for-bit (fail-closed).
        if graph is not None:
            graph_b = _extract_m8n_b(graph)
            packed_b = unpack_m8n_ab(packed)[2]
            if _m8n_b_bytes(packed_b) != _m8n_b_bytes(graph_b):
                raise XmnpuError(
                    "E_M8N_B_MISMATCH",
                    "M8N B mismatch: provided B sha256=%s; graph initializer B sha256=%s"
                    % (_m8n_b_sha256(packed_b), _m8n_b_sha256(graph_b)),
                    hint="supply B identical to the ONNX initializer B (or omit --m8n-b)")
    packed = _m8n_validate_packed(packed)
    return packed, synthetic


def compile_model(
    model_path: str,
    *,
    shape: Any = None,
    default_batch: Optional[int] = None,
    default_dims: Any = None,
    precision: str = "auto",
    out_dir: Optional[str] = None,
    emit_ir: bool = True,
    emit_plan: bool = True,
    analyze_only: bool = False,
    strict_lowering: bool = False,
    run_reference: bool = False,
    fold_constants: bool = True,
    input_hex: Optional[Dict[str, str]] = None,
    lowering: str = "auto",
    bundle_dir: Optional[str] = None,
    bundle_preflight: bool = True,
    tile_backend: str = "off",
    gemm_backend: str = "conv",
    reduce_anyd: str = "off",
    m8n_ab: Any = None,
    m8n_a: Any = None,
    m8n_b: Any = None,
    m8n_inputs: Any = None,
    sample_inputs: Any = None,
    m8n_allow_synthetic: bool = False,
    optimize: bool = False,
    passes: Optional[Sequence[str]] = None,
    memplan: bool = False,
    memplan_regions: bool = False,
    memplan_slack_reads: bool = False,
    split_nodes: Optional[int] = None,
    segment_report: Optional[str] = None,
) -> CompileResult:
    """编译 ONNX 模型到 xmnpu IR/plan（P0 骨架）。

    导入/校验失败抛 XmnpuError；IR 合法但存在尚无 lowering 的算子时返回
    status='lowering_unsupported' + diagnostics（strict_lowering=True 则抛 E_LOWERING）。

    lowering:
      * "auto"（默认）— precision == "f16" 时使用 P1 通用 lowering（xmnpu_lowering.lower_graph），
        其它 precision 保持 P0 legacy 路径（11 算子、i8/u8/f32 兼容行为）。
        含 QDQ/QLinear*/com.microsoft 量化算子的图在 precision=="auto" 或 "f32" 时
        自动走 P1 f32 quant 路由（xmnpu_onnx_int8.lower_int8_graph；外部 f32 IO、内部 u8/i8）。
      * "p1" — 强制 P1 通用 lowering（仅 f16 计算；precision 必须 "auto"/"f16"）。
      * "p0" — 强制 P0 legacy 路径。
    P1 路径返回 result.compiled（xmnpu_graph_compiler.compile_graph 结果，含 plan/bufs）、
    result.legacy_ir（legacy xkg IR dict）、result.io_layout（host<->plan IO 契约元数据）。

    bundle_dir: 编译成功后调用 xmnpu_kgraph_bundle.export_runtime_bundle 导出统一
    runtime bundle（plan.xkg/io_layout.json/manifest.json/preflight.json/consts/elfs）；
    bundle_preflight=False 时跳过 xmnpu_preflight 守卫。bundle 不完整/守卫失败抛 E_BUNDLE。
    tile_backend: "off"（默认，旧 P1 lowering，plan 逐字节不变）或 "tileir"（P2 集成：
    逐点/Relu/Clip/Exp 改走 P2 TileIR backend，见 notes/xmnpu-lowering.md §15）。
    optimize: opt-in Graph IR v2 优化 passes（xmnpu_passes.optimize_graph，默认 False 时
    不改变任何默认行为/plan sha）；启用时记录 report["optimization"]，融合节点在
    lowering 前经 expand_fused 还原。
    passes: 传给 optimize_graph 的 pass 列表（None 用默认 fold/simplify/identity/fuse/dce）。
    memplan: opt-in liveness 内存规划（xmnpu_memplan.plan_memory，默认 False 时 plan 不变）。
    开启后 arena 复用始终受 fail-closed 写覆盖证明门控：按每 kernel 精确读写几何验证读区间，
    未证明的 temp 以 ``needs_fresh:<reason>`` 钉在顶层（不回退到复用），证明通过的软 pin
    （existing_subbuf_parent/multi_producer/zero_written/read_before_write）才解锁并加顺序边。
    memplan_regions: 兼容别名（``--memplan-regions``，隐含 memplan）；写覆盖证明始终开启，
    regions=True 与默认 memplan 产出同一 plan。默认 False 时 plan 不变。
    split_nodes: 大图自动分段（P3）：None=自动（plan 节点 > 4096 时采用 3000 节点/段并给出
    runner ``--split-nodes 3000 --no-inspect``；显式 N 强制按 N 分段；0 关闭自动分段）；
    只生成分段元数据/report，不改写 plan 文本（小模型 plan sha 不变）。
    segment_report: 若给出，将分段报告 JSON 写到该文件（即使未触发也写）。
    """
    if precision not in VALID_PRECISIONS:
        raise XmnpuError("E_DTYPE", f"unsupported --precision {precision!r}",
                         hint="valid: " + ", ".join(VALID_PRECISIONS))
    if lowering not in VALID_LOWERING:
        raise XmnpuError("E_DTYPE", f"unsupported lowering engine {lowering!r}",
                         hint="valid: " + ", ".join(VALID_LOWERING))
    if tile_backend not in VALID_TILE_BACKENDS:
        raise XmnpuError("E_LOWERING", f"unsupported tile_backend {tile_backend!r}",
                         hint="valid: " + ", ".join(VALID_TILE_BACKENDS))
    if gemm_backend not in VALID_GEMM_BACKENDS:
        raise XmnpuError("E_LOWERING", f"unsupported gemm_backend {gemm_backend!r}",
                         hint="valid: " + ", ".join(VALID_GEMM_BACKENDS))
    if gemm_backend != "ab2b-m8n" and (
            m8n_ab is not None or m8n_a is not None or m8n_b is not None
            or m8n_inputs is not None or m8n_allow_synthetic):
        raise XmnpuError(
            "E_GEMM_M8N_BACKEND_REQUIRED",
            "M8N real-input options require gemm_backend='ab2b-m8n'",
            hint="pass gemm_backend='ab2b-m8n' (CLI --gemm-backend ab2b-m8n)")

    _reduce_anyd_norm = str(reduce_anyd).strip().lower()
    if _reduce_anyd_norm not in ("", "off", "none", "0", "false", "disabled",
                                  "on", "1", "true", "reduce_anyd", "reduce_anyd_v1"):
        raise XmnpuError("E_LOWERING", f"unsupported reduce_anyd {reduce_anyd!r}",
                         hint="valid: off (default), on/reduce_anyd_v1")
    use_p1 = (lowering == "p1") or (lowering == "auto" and precision == "f16")
    if tile_backend == "tileir" and not use_p1:
        raise XmnpuError("E_LOWERING",
                         "--tile-backend tileir requires P1 lowering (f16)",
                         hint="use --lowering p1 (or auto with --precision f16)")
    if analyze_only and bundle_dir is not None:
        raise XmnpuError("E_BUNDLE",
                         "cannot export a runtime bundle with analyze_only=True",
                         hint="run without analyze_only / --analyze-only")
    model_path = os.fspath(model_path)
    if not os.path.isfile(model_path):
        raise XmnpuError("E_MODEL_PARSE", f"model file not found: {model_path!r}")

    t0 = time.time()
    graph = import_onnx(
        model_path,
        shape=_shape_arg(shape),
        default_batch=default_batch,
        default_dims=_dims_arg(default_dims),
        fold_constants=fold_constants,
        verify=True,
    )

    optimization_report: Optional[Dict[str, Any]] = None
    if optimize:
        from xmnpu_passes import (  # late import: opt-in path only
            expand_fused_with_stats,
            has_fused_nodes,
            optimize_graph,
        )
        opt_res = optimize_graph(graph, passes=passes)
        optimization_report = opt_res.to_dict()
        optimization_report.pop("graph", None)
        if has_fused_nodes(opt_res.graph):
            expanded, ex_stats = expand_fused_with_stats(opt_res.graph)
            optimization_report["expand_fused"] = ex_stats
            graph = expanded
        else:
            graph = opt_res.graph
    # Opt-in ONNX -> M8N conversion (gemm_backend="ab2b-m8n" only).  Run after
    # the optional optimizer so constant folding / graph cleanup happen first;
    # a single qualifying f32 MatMul/Gemm of exact geometry A[8,8] x B[8,512]
    # is then rewritten to the frozen gemm_f32_m8k8_ab2b legacy IR op.  Default
    # (conv) never converts, so existing MatMul/Gemm/f32 behaviour is unchanged.
    _m8n_converted = False
    try:
        _m8n_converted = _apply_ab2b_m8n_conversion(graph, gemm_backend)
    except XmnpuError:
        raise
    # int8/u8 quantized graphs (QDQ/QLinear*/com.microsoft ops) run the P1
    # lowering route at precision="f32" (f32 external boundary, quantized
    # compute inside; see tools/xmnpu_onnx_int8.py + notes/xmnpu-int8-lowering.md).
    # ``precision auto`` (the CLI default) also routes quantized graphs to the
    # f32 quant route instead of falling through to the P0 legacy path; non-quant
    # graphs keep the old auto semantics (f16 P1 only when requested).
    quant_route = (precision in ("auto", "f32") and lowering in ("auto", "p1")
                   and _has_quantized_route(graph))
    if quant_route:
        if tile_backend == "tileir":
            raise XmnpuError(
                "E_LOWERING",
                "--tile-backend tileir is not supported for the int8/f32 quantized route",
                hint="omit --tile-backend (or use off) for quantized models")
        use_p1 = True
    if use_p1 and precision not in P1_PRECISIONS and not quant_route:
        raise XmnpuError("E_DTYPE",
                         f"P1 lowering computes in f16 only; --precision {precision!r} is unsupported",
                         hint="use --precision f16 (or auto) with P1 lowering, or --lowering p0")
    # P0 legacy xmnpu_onnx_min only recognizes its own lowerable subset; the P1
    # lowering engine (xmnpu_lowering.lower_graph) covers the full P1 op set, so
    # do not gate the P1 path on the P0 lowerable diagnostics.
    diags = [] if (use_p1 or _m8n_converted) else lowerable_diagnostics(graph)
    result = CompileResult(
        model=model_path,
        status="analyze_only" if analyze_only else "ok",
        graph=graph,
        precision=precision,
        diagnostics=list(diags),
    )

    if out_dir:
        out_dir = os.fspath(out_dir)
        os.makedirs(out_dir, exist_ok=True)
        result.out_dir = out_dir
    if emit_ir and out_dir:
        result.ir_path = os.path.join(out_dir, "ir_v2.json")
        graph.save(result.ir_path)

    report: Dict[str, Any] = {
        "tool": "xmnpu_compile",
        "version": TOOL_VERSION,
        "model": model_path,
        "precision": precision,
        "precision_note": "P0 阶段不做 dtype 转换；计算精度由 lowering/内核决定（现有 P0 lowering: f16/i8）",
        "tile_backend": tile_backend,
        "graph": _graph_report(graph),
        "diagnostics": [d.to_dict() for d in diags],
        "ir_path": result.ir_path,
        "analyze_only": analyze_only,
        "tile_elf": None,
    }
    if optimization_report is not None:
        report["optimization"] = optimization_report

    if analyze_only:
        if use_p1:
            # P1 内省：干跑 lowering（不编译 legacy 图/不触设备），报告可行性
            try:
                from xmnpu_lowering import probe_lowering  # late import
                report["lowering"] = probe_lowering(
                    graph, precision=("f32" if quant_route else "f16"),
                    tile_backend=("tileir" if tile_backend == "tileir" else None),
                    reduce_anyd=reduce_anyd)
            except Exception as exc:  # pragma: no cover - defensive
                report["lowering"] = {
                    "supported": False, "engine": "p1",
                    "error": {"code": "E_LOWERING", "message": f"{type(exc).__name__}: {exc}"},
                }
        result.report = report
        result.report["status"] = result.status
        result.report["elapsed_s"] = round(time.time() - t0, 4)
        return result

    if (not _m8n_converted) and diags:
        if strict_lowering:
            raise XmnpuError.from_diagnostics(
                diags, f"graph has {len(diags)} op(s) without P0 lowering")
        result.status = "lowering_unsupported"
        report["status"] = result.status
        report["lowering"] = {
            "supported": False,
            "engine": "p0",
            "unsupported_ops": sorted({d.op for d in diags if d.op}),
            "unsupported_nodes": len(diags),
            "hint": "这些算子已进入 IR v2；P1 需实现通用 lowering/内核后即可编译。",
        }
        result.report = report
        result.report["elapsed_s"] = round(time.time() - t0, 4)
        return result

    engine = "p1" if use_p1 else "p0"
    effective_precision = ("f32" if quant_route else
                           ("f16" if use_p1 and precision == "auto" else precision))
    lowering_stats: Dict[str, Any] = {}
    lowering_notes: List[str] = []
    io_layout: Optional[Dict[str, Any]] = None

    if _m8n_converted:
        lowering_stats = {"engine": "m8n-optin", "converted": 1}
        lowering_notes = ["opt-in M8N conversion: qualifying f32 MatMul/Gemm -> gemm_f32_m8k8_ab2b"]
        # Resolve real A/B input for the frozen M8N ab buffer (Q128 中3).  The
        # frozen plan bytes stay unchanged (buf ab ... zero); only the host-side
        # interpret/reference input and metadata reflect the packed bytes.
        _m8n_ab_bytes, _m8n_synthetic = _resolve_m8n_ab_input(
            m8n_ab=m8n_ab, m8n_a=m8n_a, m8n_b=m8n_b,
            m8n_inputs=m8n_inputs, sample_inputs=sample_inputs,
            input_hex=input_hex, graph=graph,
            run_reference=run_reference,
            allow_synthetic=m8n_allow_synthetic,
        )
        if _m8n_synthetic:
            _m8n_source = "synthetic"
        elif m8n_ab is not None:
            _m8n_source = "m8n_ab"
        elif m8n_a is not None or m8n_b is not None:
            _m8n_source = "m8n_a_b"
        elif m8n_inputs is not None:
            _m8n_source = "m8n_inputs"
        elif sample_inputs is not None:
            _m8n_source = "sample_inputs"
        else:
            _m8n_source = "input_hex"
        if _m8n_synthetic:
            _m8n_b_source = "synthetic"
        elif m8n_b is not None:
            _m8n_b_source = "m8n_b"
        elif m8n_a is not None:
            _m8n_b_source = "graph_initializer"
        else:
            _m8n_b_source = "packed_ab"
        if _m8n_synthetic:
            _ab_init = "zero"
        else:
            _ab_init = "hex:" + _m8n_ab_bytes.hex()
        ir = {"inputs": [{"name": "ab", "bytes": 32768, "init": _ab_init}],
              "nodes": [{"op": "gemm_f32_m8k8_ab2b", "in": ["ab"], "out": "c",
                         "M": 8, "K": 8, "N": 512, "dtype": "f32"}],
              "outputs": ["c"]}
        result.m8n_ab = _m8n_ab_bytes
        result.m8n_input = {
            "name": M8N_INPUT_NAME,
            "bytes": M8N_INPUT_BYTES,
            "pack": M8N_PACK_RULE,
            "pack_helper": "xmnpu_compile.pack_m8n_ab",
            "unpack_helper": "xmnpu_compile.unpack_m8n_ab",
            "validate_helper": "xmnpu_compile.validate_m8n_ab",
            "a_shape": [8, 8],
            "b_shape": [8, 512],
            "storage_a_shape": [8, 512],
            "synthetic": bool(_m8n_synthetic),
            "sha256": hashlib.sha256(_m8n_ab_bytes).hexdigest(),
            "source": _m8n_source,
            "b_source": _m8n_b_source,
        }
        if _m8n_synthetic:
            result.m8n_input["synthetic_reason"] = (
                "no real A/B supplied; zero-filled ab (explicit synthetic)")
            lowering_notes.append(
                "M8N reference uses synthetic zero-filled ab (marked synthetic)")
        else:
            lowering_notes.append(
                "M8N reference uses real packed ab (sha256=%s)"
                % result.m8n_input["sha256"])
        # skip the normal lowering branches
        use_p1 = False
    elif use_p1:
        # P1 generic lowering: IR v2 -> legacy xkg graph (tools/xmnpu_lowering.py)
        from xmnpu_lowering import lower_graph  # late import
        try:
            lres = lower_graph(graph, precision=("f32" if quant_route else "f16"),
                               tile_backend=("tileir" if tile_backend == "tileir" else None),
                               reduce_anyd=reduce_anyd)
        except XmnpuError as exc:
            if exc.code != "E_LOWERING":
                raise
            if strict_lowering:
                raise
            result.status = "lowering_unsupported"
            result.precision = effective_precision
            result.diagnostics = list(exc.diagnostics)
            report["precision"] = effective_precision
            report["status"] = result.status
            report["diagnostics"] = [d.to_dict() for d in result.diagnostics]
            report["lowering"] = {
                "supported": False,
                "engine": "p1",
                "error": exc.to_dict().get("error", exc.to_dict()),
                "unsupported_ops": sorted({d.op for d in result.diagnostics if d.op}),
                "unsupported_nodes": [d.node for d in result.diagnostics if d.node],
                "hint": "P1 lowering does not support this graph/shape yet; see diagnostics for node/op.",
            }
            result.report = report
            report["elapsed_s"] = round(time.time() - t0, 4)
            return result
        except Exception as exc:
            raise XmnpuError("E_LOWERING", f"P1 lowering failed: {type(exc).__name__}: {exc}") from exc
        ir = lres.legacy_ir
        io_layout = lres.io_layout
        lowering_stats = dict(lres.stats)
        lowering_notes = list(lres.notes)
        if quant_route:
            # The pure semantic int8 IR remains the reference contract
            # (xmnpu_onnx_int8.interpret_ir).  For real compilation,
            # xmnpu_int8_ops.lower_graph converts per-tensor scalar QDQ to
            # native QDQ layout nodes, then expands the covered semantic ops
            # (qconv/qlinear_add/qlinear_matmul/qgap/reshape/transpose/concat/
            # split/maxpool/reduce_mean for the validated shapes) into GC/LO/PL
            # primitives before xmnpu_graph_compiler.compile_graph.
            # Unsupported ops/geometries raise typed E_INT8_* errors, so no fake
            # plan is emitted and the CLI reports a structured diagnostic.
            import xmnpu_int8_ops as _i8ops
            try:
                n_expanded = _i8ops.lower_graph(ir)
            except XmnpuError:
                raise
            except Exception as exc:
                raise XmnpuError(
                    "E_INT8_NATIVE_LOWERING",
                    "int8 native lowering failed: %s: %s"
                    % (type(exc).__name__, exc),
                    hint="see notes/xmnpu-int8-lowering.md; the semantic IR "
                         "remains available through xmnpu_onnx_int8.interpret_ir") from exc
            i8_stats = ir.get("lowering_stats") or {}
            n_qdq = int(i8_stats.get("native_qdq", 0) or 0)
            if n_qdq:
                lowering_stats["native_qdq_converted"] = n_qdq
                lowering_notes.append(
                    "native QDQ pass: %d per-tensor semantic QDQ node(s) -> "
                    "elem_affine_f32/dense/quant/copy2d" % n_qdq)
            if n_expanded:
                lowering_stats["int8_native_expanded"] = int(n_expanded)
                lowering_notes.append(
                    "int8 native graph pass: %d semantic node(s) -> GC primitives"
                    % n_expanded)
    else:
        # P0 legacy lowering
        try:
            ir = to_legacy_ir(graph, onnx_source=model_path, input_hex=input_hex)
        except XmnpuError:
            raise
        except Exception as exc:
            raise XmnpuError("E_LOWERING", f"legacy lowering failed: {type(exc).__name__}: {exc}") from exc

    # Opt-in M8N backend enforcement (fail-closed): the legacy IR op
    # gemm_f32_m8k8_ab2b may only be compiled when gemm_backend=ab2b-m8n.
    # Default (conv) must not silently change behaviour.
    _has_m8n_op = any(str(n.get("op")) == "gemm_f32_m8k8_ab2b"
                      for n in (ir.get("nodes", []) if isinstance(ir, dict) else []))
    if _has_m8n_op and gemm_backend != "ab2b-m8n":
        raise XmnpuError("E_GEMM_M8N_BACKEND_REQUIRED",
                         "gemm_f32_m8k8_ab2b requires --gemm-backend ab2b-m8n "
                         "(default is conv); refusing to lower with conv backend",
                         hint="pass gemm_backend='ab2b-m8n' (CLI --gemm-backend ab2b-m8n)")
    from xmnpu_graph_compiler import compile_graph, interpret  # late import

    try:
        comp = compile_graph(ir)
    except SystemExit as exc:
        # graph compiler shape/dtype guards keep their legacy SystemExit
        # contract; the compile API surfaces them as structured E_LOWERING.
        raise XmnpuError("E_LOWERING", f"graph compile guard: {exc}",
                         hint="reduce layer/weight geometry (e.g. fewer OC or row splits) or see notes/xmnpu-lowering.md") from exc
    except XmnpuError as exc:
        # Keep typed int8/semantic refusals from the graph compiler (e.g.
        # E_INT8_COMPILE_NOTIMPL from direct compile_node use) instead of
        # wrapping them as E_LOWERING.
        if (str(exc.code).startswith("E_INT8_")
                or str(exc.code).startswith("E_GEMM_M8N_")
                or exc.code in ("E_UNSUPPORTED_ATTR",)):
            raise
        raise XmnpuError("E_LOWERING", f"graph compile failed: {type(exc).__name__}: {exc}") from exc
    except Exception as exc:
        raise XmnpuError("E_LOWERING", f"graph compile failed: {type(exc).__name__}: {exc}") from exc

    if memplan or memplan_regions or memplan_slack_reads:
        from xmnpu_memplan import plan_memory  # late import: opt-in path only
        mp = plan_memory(comp, apply=True, regions=memplan_regions,
                         slack_reads=memplan_slack_reads)
        report["memplan"] = mp.to_dict()
    plan_text = comp["plan"] if isinstance(comp.get("plan"), str) else str(comp.get("plan", ""))
    if plan_text:
        segmentation = compute_plan_segmentation(plan_text, split_nodes=split_nodes)
        result.segmentation = segmentation
        if segmentation["triggered"] or segment_report:
            report["segmentation"] = segmentation
        if segmentation["triggered"] and out_dir and emit_plan:
            try:
                seg_path = os.path.join(out_dir, "segmentation.json")
                with open(seg_path, "w", encoding="utf-8") as f:
                    json.dump(segmentation, f, indent=2, ensure_ascii=False)
                report["segmentation"]["file"] = seg_path
            except OSError as exc:
                raise XmnpuError("E_REPORT",
                                 f"cannot write segmentation summary {seg_path!r}: {exc}") from exc
        if segment_report:
            try:
                parent = os.path.dirname(os.path.abspath(os.fspath(segment_report)))
                if parent:
                    os.makedirs(parent, exist_ok=True)
                with open(os.fspath(segment_report), "w", encoding="utf-8") as f:
                    json.dump(segmentation, f, indent=2, ensure_ascii=False)
            except OSError as exc:
                raise XmnpuError("E_REPORT",
                                 f"cannot write segmentation report {segment_report!r}: {exc}") from exc
    result.compiled = comp
    result.legacy_ir = ir
    result.io_layout = io_layout
    result.lowering_stats = lowering_stats
    result.lowering_notes = lowering_notes
    result.report["tile_backend"] = tile_backend
    result.plan_bytes = len(plan_text.encode("utf-8"))
    if use_p1:
        report["precision"] = effective_precision
        report["lowering"] = {
            "supported": True,
            "engine": "p1",
            "ir_ops": sorted({str(n.op) for n in graph.nodes}),
            "legacy_ops": sorted({str(n.get("op")) for n in ir.get("nodes", [])}),
            "plan_bytes": result.plan_bytes,
            "num_bufs": len(comp.get("bufs", {})),
            "stats": lowering_stats,
            "notes": lowering_notes,
            "tile_backend": tile_backend,
            "reduce_anyd": _reduce_anyd_norm or "off",
            "quant_route": bool(quant_route),
        }
        report["io_layout"] = io_layout
    else:
        report["lowering"] = {
            "supported": True,
            "engine": "p0",
            "legacy_ops": ["Add", "Sub", "Mul", "Min", "Max", "Neg", "Abs", "Relu", "Conv",
                           "QLinearConv", "QuantizeLinear", "DequantizeLinear", "Gather", "Slice", "Identity"],
            "plan_bytes": result.plan_bytes,
            "num_bufs": len(comp.get("bufs", {})),
        }
    if run_reference:
        # expected 摘要（interpret 参考）；不依赖 out_dir（供 API 调用者直接取用）
        env = interpret(ir, comp)
        interp_outputs: Dict[str, Any] = {}
        if use_p1 and io_layout:
            for name, ent in io_layout.get("outputs", {}).items():
                data = _p1_output_bytes(ent, env)
                result.outputs_fnv64[name] = _fnv64(data)
                dt = str(ent.get("dtype", "f16")).lower()
                npdt = np.float32 if dt in ("f32", "float32") else np.float16
                arr = np.frombuffer(data, dtype=npdt).copy()
                arr = arr.reshape(tuple(int(v) for v in ent.get("logical_shape", [])))
                interp_outputs[name] = arr
        else:
            for name in ir.get("outputs", []):
                data = env[name].tobytes()
                result.outputs_fnv64[name] = _fnv64(data)
                interp_outputs[name] = np.asarray(env[name]).copy()
        result.interpret_result = {
            "outputs": interp_outputs,
            "outputs_fnv64": dict(result.outputs_fnv64),
            "precision": effective_precision,
        }
    if out_dir:
        if emit_plan:
            result.plan_path = os.path.join(out_dir, "plan.xkg")
            with open(result.plan_path, "w", encoding="utf-8") as f:
                f.write(plan_text)
            # M8N opt-in frozen probe ELF: materialize the exact reviewed ELF/token
            # next to the frozen plan so runner/preflight can resolve the plan's
            # probe_ProbeAb2bM8K8N512F32_fa430f5545.elf reference (Q124/Q128).
            if _m8n_converted:
                try:
                    from xmnpu_p2_tma_probe_m8n import build_probe_ab2b_elf, AB2B_ELF_TOKEN
                    elf_bytes, _words = build_probe_ab2b_elf()
                    elf_path = os.path.join(out_dir, AB2B_ELF_TOKEN)
                    with open(elf_path, "wb") as f:
                        f.write(elf_bytes)
                    result.elem_elf_path = elf_path
                    result.elem_elf_sha256 = hashlib.sha256(elf_bytes).hexdigest()
                    report.setdefault("artifacts", {})["m8n_elf"] = {
                        "name": AB2B_ELF_TOKEN,
                        "path": elf_path,
                        "bytes": len(elf_bytes),
                        "sha256": result.elem_elf_sha256,
                    }
                except Exception as exc:
                    raise XmnpuError(
                        "E_LOWERING",
                        f"M8N frozen ELF materialization failed: {type(exc).__name__}: {exc}",
                        hint="retry with a writable --out directory; M8N opt-in requires the frozen probe ELF") from exc
            if _m8n_converted and not _m8n_synthetic:
                input_path = os.path.join(out_dir, "input.bin")
                tmp_path = input_path + ".tmp"
                try:
                    with open(tmp_path, "wb") as f:
                        f.write(_m8n_ab_bytes)
                    os.replace(tmp_path, input_path)
                except OSError as exc:
                    try:
                        os.unlink(tmp_path)
                    except OSError:
                        pass
                    raise XmnpuError(
                        "E_LOWERING",
                        f"M8N input.bin write failed: {type(exc).__name__}: {exc}",
                        hint="retry with a writable --out directory") from exc
                result.m8n_input["path"] = input_path
                report.setdefault("artifacts", {})["m8n_input"] = {
                    "name": "input.bin",
                    "path": input_path,
                    "bytes": len(_m8n_ab_bytes),
                    "sha256": result.m8n_input["sha256"],
                    "source": result.m8n_input.get("source"),
                    "b_source": result.m8n_input.get("b_source"),
                    "synthetic": False,
                }
        if comp.get("tile_funcs"):
            # P2 TileIR：plan 引用的动态 tile_<12hex>.elf 必须与 plan 一起物化，
            # 否则 runner/preflight 无法解析（镜像元素/phase 动态 ELF 的约定）。
            try:
                from xmnpu_tileir_ops import write_tile_elf  # late import
                written = write_tile_elf(comp, os.path.join(out_dir, "elfs"))
            except Exception as exc:
                raise XmnpuError(
                    "E_LOWERING",
                    f"tile ELF materialization failed: {type(exc).__name__}: {exc}",
                    hint="retry with a writable --out directory") from exc
            if written is not None:
                elf_path, elf_data = written
                result.tile_elf_path = elf_path
                result.tile_elf_sha256 = hashlib.sha256(elf_data).hexdigest()
                report["tile_elf"] = {
                    "name": comp.get("tile_elf"),
                    "path": elf_path,
                    "bytes": len(elf_data),
                    "sha256": result.tile_elf_sha256,
                }
        if comp.get("elem_configs"):
            # 动态 elem ELF（plan 节点里的 elem_<md5[:8]>.elf）必须与 plan 一起
            # 物化；否则 runner/preflight/guard 无法解析。write_elem_elf 幂等
            #（内容相同不重写）。
            try:
                from xmnpu_graph_compiler import write_elem_elf  # late import
                written = write_elem_elf(comp, out_dir)
            except Exception as exc:
                raise XmnpuError(
                    "E_LOWERING",
                    f"elem ELF materialization failed: {type(exc).__name__}: {exc}",
                    hint="retry with a writable --out directory") from exc
            if written is not None:
                elf_path, elf_data = written
                result.elem_elf_path = elf_path
                result.elem_elf_sha256 = hashlib.sha256(elf_data).hexdigest()
                report["elem_elf"] = {
                    "name": comp.get("elem_elf"),
                    "path": elf_path,
                    "bytes": len(elf_data),
                    "sha256": result.elem_elf_sha256,
                }
        if comp.get("phase_configs"):
            # phase 动态 ELF 与 elem 同属 plan 引用物化；当前 int8 两模型无
            # phase 节点，但保持 API/CLI 对任意图完整一致。
            try:
                import xmnpu_phase as _PH  # late import
                written = _PH.write_phase_elf(comp, out_dir)
            except Exception as exc:
                raise XmnpuError(
                    "E_LOWERING",
                    f"phase ELF materialization failed: {type(exc).__name__}: {exc}",
                    hint="retry with a writable --out directory") from exc
            if written is not None:
                elf_path, elf_data = written
                result.phase_elf_path = elf_path
                result.phase_elf_sha256 = hashlib.sha256(elf_data).hexdigest()
                report["phase_elf"] = {
                    "name": comp.get("phase_elf"),
                    "path": elf_path,
                    "bytes": len(elf_data),
                    "sha256": result.phase_elf_sha256,
                }
    report["plan_path"] = result.plan_path
    if result.outputs_fnv64:
        report["outputs_fnv64"] = result.outputs_fnv64
    report["status"] = result.status
    report["elapsed_s"] = round(time.time() - t0, 4)
    _attach_runtime_bundle(result, report, bundle_dir, bundle_preflight, t0)
    result.report = report
    return result


def _attach_runtime_bundle(result: CompileResult, report: Dict[str, Any],
                           bundle_dir: Optional[str], bundle_preflight: bool,
                           t0: float) -> None:
    """Export runtime bundle (if requested) and add its summary to report."""
    if bundle_dir is None:
        return
    if result.compiled is None:
        return
    from xmnpu_kgraph_bundle import export_runtime_bundle  # late import

    manifest = export_runtime_bundle(result, bundle_dir, preflight=bundle_preflight,
                                     strict=True)
    result.runtime_bundle = manifest
    result.bundle_dir = os.path.abspath(os.fspath(bundle_dir))
    result.bundle_ok = bool(manifest.get("ok"))
    report["bundle"] = {
        "dir": result.bundle_dir,
        "ok": result.bundle_ok,
        "manifest": "manifest.json",
        "plan": manifest["plan"],
        "consts": len(manifest["consts"]),
        "elfs": len(manifest["elfs"]["resolved"]),
        "inputs": len(manifest["inputs"]),
        "outputs": len(manifest["outputs"]),
        "guard": {k: manifest["guard"].get(k) for k in
                  ("ran", "ok", "strict", "allow_waiver", "counts", "errors_total",
                   "warnings_total", "missing_count", "elapsed_s")},
        "config_files": {k: v for k, v in manifest.items()
                         if k in ("io_layout", "runner_args_consts", "unbound_in_buffers")},
    }
    report["elapsed_s"] = round(time.time() - t0, 4)


def _p1_output_bytes(entry: Optional[Dict[str, Any]], env: Dict[str, Any]) -> bytes:
    """Logical output bytes (NCHW/NC f16 or f32) for a P1 io_layout entry."""
    if not entry:
        return b""
    dt = str(entry.get("dtype", "f16")).lower()
    npdt = np.float32 if dt in ("f32", "float32") else np.float16
    bpe = 4 if npdt is np.float32 else 2
    raw = env[entry["buffer"]]
    # interpret() keeps buffers as uint8 byte arrays; the payload starts at byte 0
    # and covers physical_shape elements (buffer allocation may be page-padded).
    shape = list(entry.get("logical_shape", []))
    pshape = entry.get("physical_shape") or shape
    nelem = 1
    for v in pshape:
        nelem *= int(v)
    payload = np.asarray(raw, dtype=np.uint8).tobytes()[: nelem * bpe]
    arr = np.frombuffer(payload, dtype=("<f4" if bpe == 4 else "<f2"))
    if len(shape) == 4:
        # physical [N,H,W,Cp] -> logical [N,C,H,W]; honour padded widths
        n, c, h, w = [int(x) for x in shape]
        cp = int(entry.get("channel_pad") or c)
        arr = arr.reshape(n, h, w, cp)[:, :, :, :c].transpose(0, 3, 1, 2).copy()
    elif len(shape) == 2:
        n, c = [int(x) for x in shape]
        cp = int(entry.get("channel_pad") or c)
        arr = arr.reshape(n, cp)[:, :c].copy()
    return arr.astype(npdt, copy=False).tobytes()


def _fnv64(data: bytes) -> str:
    h = 0xcbf29ce484222325
    for b in data:
        h ^= b
        h = (h * 0x100000001b3) & 0xFFFFFFFFFFFFFFFF
    return "%016x" % h


def _print_human(res: CompileResult, as_json: bool) -> None:
    if as_json:
        print(json.dumps(res.report, indent=2, ensure_ascii=False))
        return
    rep = res.report
    g = rep["graph"]
    print(f"[xmnpu_compile] model={rep['model']} status={rep['status']} precision={rep['precision']}")
    print(f"  graph: opset={g['opset']} nodes={g['nodes']} values={g['values']} constants={g['constants']}")
    print("  inputs : " + ", ".join(f"{i['name']}:{i['dtype']}{i['shape']}" for i in g["inputs"]))
    print("  outputs: " + ", ".join(f"{o['name']}:{o['dtype']}{o['shape']}" for o in g["outputs"]))
    if rep.get("ir_path"):
        print(f"  IR v2  : {rep['ir_path']}")
    if res.diagnostics:
        print(f"  diagnostics ({len(res.diagnostics)}):")
        for d in res.diagnostics[:20]:
            print("   ", d)
        if len(res.diagnostics) > 20:
            print(f"    ... and {len(res.diagnostics) - 20} more")
    if rep.get("lowering", {}).get("supported"):
        if "plan_bytes" in rep["lowering"]:
            print(f"  lowering: ok, plan={rep['lowering']['plan_bytes']} B -> {rep.get('plan_path')}")
        else:
            print("  lowering: ok (analyze-only: no plan compiled)")
    elif "lowering" in rep:
        print(f"  lowering: unsupported ({', '.join(rep['lowering'].get('unsupported_ops', []))})")
    seg = rep.get("segmentation")
    if seg:
        if seg.get("triggered"):
            print(f"  segmentation: {seg['segment_count']} segment(s), split_nodes={seg['split_nodes']}, "
                  f"max_nodes={seg['max_segment_nodes']}, runner: {' '.join(seg['runner_args'])}")
        else:
            print(f"  segmentation: not triggered (plan_nodes={seg['plan_nodes']} <= "
                  f"{seg['node_threshold']}, arg_bytes~{seg['plan_arg_bytes_est']})")
    if rep.get("tile_elf"):
        te = rep["tile_elf"]
        print(f"  tile ELF: {te['name']} ({te['bytes']} B, sha256 {te['sha256'][:16]}...) -> {te['path']}")
    if rep.get("bundle"):
        b = rep["bundle"]
        print(f"  bundle : ok={b['ok']} -> {b['dir']} "
              f"(consts={b['consts']} elfs={b['elfs']} guard_ok={b['guard'].get('ok')})")
    print(f"  elapsed: {rep.get('elapsed_s')} s")


def _emit_report_error(err: XmnpuError, as_json: bool) -> int:
    """Print a report/IO error consistently for --json and text CLI modes."""
    if as_json:
        print(json.dumps(err.to_dict(), indent=2, ensure_ascii=False))
    else:
        print(err.format(), file=sys.stderr)
    return EXIT_ERROR


def _validate_m8n_cli(args: Any) -> None:
    """CLI-level fail-closed preflight for M8N real-input options."""
    used = bool(args.m8n_ab or args.m8n_a or args.m8n_b or args.m8n_allow_synthetic)
    if not used:
        return
    if args.gemm_backend != "ab2b-m8n":
        raise XmnpuError(
            "E_GEMM_M8N_BACKEND_REQUIRED",
            "--m8n-* requires --gemm-backend ab2b-m8n",
            hint="pass --gemm-backend ab2b-m8n")
    if args.m8n_ab and (args.m8n_a or args.m8n_b):
        raise XmnpuError(
            "E_M8N_INPUT_REQUIRED",
            "--m8n-ab is mutually exclusive with --m8n-a/--m8n-b")
    if args.m8n_b and not args.m8n_a:
        raise XmnpuError("E_M8N_INPUT_REQUIRED", "--m8n-b requires --m8n-a")
    for flag, path, want in (
            ("--m8n-ab", args.m8n_ab, 32768),
            ("--m8n-a", args.m8n_a, 256),
            ("--m8n-b", args.m8n_b, 16384)):
        if path:
            if not os.path.isfile(path):
                raise XmnpuError("E_M8N_INPUT_REQUIRED",
                                 f"{flag} file not found: {path!r}")
            got = os.path.getsize(path)
            if got != want:
                raise XmnpuError(
                    "E_M8N_INPUT_REQUIRED",
                    f"{flag} file {path!r} must be {want} bytes (got {got})")


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        prog="xmnpu_compile",
        description="xmnpu 通用 NPU 编译器（P0）：ONNX -> IR v2 -> 诊断 -> plan")
    ap.add_argument("model", help="input .onnx model path")
    ap.add_argument("--shape", action="append", default=[], metavar="NAME=DX...",
                    help="静态 shape 绑定（可重复），如 --shape input=1x3x224x224")
    ap.add_argument("--default-batch", type=int, default=None,
                    help="绑定动态维符号 'batch'")
    ap.add_argument("--default-dims", action="append", default=[], metavar="SYM=INT",
                    help="绑定未定符号维（可重复），如 --default-dims seq=128")
    ap.add_argument("--precision", default="auto", choices=VALID_PRECISIONS,
                    help="目标精度；precision=f16（或 --lowering p1）时走 P1 通用 lowering（f16）；"
                         "含 QDQ/QLinear* 的量化图在 auto/f32 下自动走 P1 f32 quant 路由")
    ap.add_argument("--lowering", default="auto", choices=VALID_LOWERING,
                    help="lowering 引擎：auto（precision=f16 用 P1，否则 P0）/ p0 / p1")
    ap.add_argument("--tile-backend", default="off", choices=VALID_TILE_BACKENDS,
                    help="P2 tile backend（默认 off=旧 P1 plan 不变；tileir=逐点/Relu/Clip/Exp 走 TileIR）")
    ap.add_argument("--gemm-backend", default="conv", choices=VALID_GEMM_BACKENDS,
                    help="GEMM backend（默认 conv；ab2b-m8n 时，单节点 f32 MatMul/Gemm A[8,8]x"
                         "B[8,512] 且 A 为运行时输入、B 为常量 initializer 的 ONNX 图会被 opt-in 转换为"
                         " gemm_f32_m8k8_ab2b 并下降到冻结 M8N 配方；不满足则报 E_GEMM_M8N_BACKEND_REQUIRED")
    ap.add_argument("--m8n-ab", metavar="FILE",
                    help="M8N 真实 packed ab（32768B；与 --m8n-a/--m8n-b 互斥；需 --gemm-backend ab2b-m8n）")
    ap.add_argument("--m8n-a", metavar="FILE",
                    help="M8N 真实 A（raw 小端 f32，8x8=256B；B 取 ONNX initializer 或 --m8n-b）")
    ap.add_argument("--m8n-b", metavar="FILE",
                    help="M8N 真实 B（raw 小端 f32，8x512=16384B；须与 ONNX initializer B 逐位一致）")
    ap.add_argument("--m8n-allow-synthetic", action="store_true",
                    help="允许 M8N 合成零占位 ab（显式合成；不写 input.bin）")
    ap.add_argument("--reduce-anyd", default="off", choices=["off", "on", "reduce_anyd_v1"],
                    help="P2 reduce_anyd_v1 图级组合 reduce 显式 opt-in（默认 off=旧路径/plan 不变）")
    ap.add_argument("--out", metavar="DIR",
                    help="输出目录（ir_v2.json / plan.xkg / elfs/tile_*.elf / report.json）")
    ap.add_argument("--analyze-only", action="store_true", help="仅导入/校验/诊断，不 lowering")
    ap.add_argument("--emit-ir", action="store_true", help="写 IR v2 JSON（默认在 --out 下自动写）")
    ap.add_argument("--no-plan", action="store_true", help="不写 plan.xkg")
    ap.add_argument("--strict-lowering", action="store_true",
                    help="存在未 lowering 算子时以错误退出（退出码 2）")
    ap.add_argument("--reference", action="store_true", help="用 interpret 生成 outputs fnv64 参考")
    ap.add_argument("--no-fold", action="store_true", help="关闭常量折叠")
    ap.add_argument("--opt", "--optimize", dest="optimize", action="store_true",
                    help="启用 P3 Graph IR v2 优化 passes（fold/simplify/identity/fuse/dce；默认关闭，plan 不变）")
    ap.add_argument("--passes", default=None,
                    help="--opt 的 pass 列表（逗号分隔；默认 fold,simplify,identity,fuse,dce；"
                         "可选 conv_affine=Conv+BN/scale+bias 融合，opt-in）")
    ap.add_argument("--memplan", action="store_true",
                    help="启用 P3 liveness 内存规划（arena/zero 去重/只读共享；arena 复用受"
                         "精确读写几何的 fail-closed 写覆盖证明门控，未证明 temp 钉顶层；"
                         "默认关闭，plan 不变）")
    ap.add_argument("--memplan-regions", action="store_true",
                    help="兼容别名（隐含 --memplan）；写覆盖证明始终开启，与默认 memplan 产出"
                         "同一 plan（嵌套 arena subbuf + 节点顺序边；fail-closed）")
    ap.add_argument("--memplan-slack-reads", action="store_true",
                    help="opt-in：在 --memplan 基础上，允许 gather*TmaSt 输出缓冲的 +4096 "
                         "安全尾部读取不阻断复用证明（默认关闭；其它模式仍 fail-closed）")
    ap.add_argument("--split-nodes", type=int, default=None, metavar="N",
                    help="大图自动分段：plan 节点 > %d 时自动按 %d 节点/段并在报告中给出 runner "
                         "--split-nodes N --no-inspect；显式 N 强制该段大小；0 关闭自动分段"
                         % (PLAN_SPLIT_NODE_THRESHOLD, PLAN_SPLIT_SEGMENT_NODES))
    ap.add_argument("--segment-report", metavar="FILE", default=None,
                    help="将自动分段报告 JSON 写入 FILE（即使未触发也写）")
    ap.add_argument("--json", action="store_true", help="机器可读 JSON 输出（stdout）")
    ap.add_argument("--report", metavar="FILE", help="另存 report JSON 文件")
    ap.add_argument("--bundle-dir", metavar="DIR",
                    help="导出统一 runtime bundle（plan.xkg/io_layout.json/manifest.json/"
                         "preflight.json/consts/elfs）到 DIR")
    ap.add_argument("--bundle-only", action="store_true",
                    help="只导出 runtime bundle（需 --bundle-dir；不向 --out 写 IR/plan/report）")
    ap.add_argument("--no-bundle-preflight", action="store_true",
                    help="bundle 导出时跳过 xmnpu_preflight 守卫（仍校验 consts/elfs 完整性）")
    args = ap.parse_args(argv)
    if args.bundle_only and not args.bundle_dir:
        print(XmnpuError("E_BUNDLE", "--bundle-only requires --bundle-dir").format(),
              file=sys.stderr)
        return EXIT_ERROR

    shape_arg: Any = None
    if args.shape:
        merged = {}
        try:
            for item in args.shape:
                part = parse_shape_spec(item)
                for k, v in part.items():
                    if k in merged:
                        raise XmnpuError("E_SHAPE_INFER", f"duplicate --shape binding for {k!r}")
                    merged[k] = v
        except XmnpuError as exc:
            print(exc.format(), file=sys.stderr)
            return EXIT_ERROR
        shape_arg = merged
    dims_arg: Any = None
    if args.default_dims:
        merged_d = {}
        try:
            for item in args.default_dims:
                merged_d.update(parse_default_dims(item))
        except XmnpuError as exc:
            print(exc.format(), file=sys.stderr)
            return EXIT_ERROR
        dims_arg = merged_d

    try:
        _validate_m8n_cli(args)
        res = compile_model(
            args.model,
            shape=shape_arg,
            default_batch=args.default_batch,
            default_dims=dims_arg,
            precision=args.precision,
            out_dir=None if args.bundle_only else args.out,
            emit_ir=not args.bundle_only,
            emit_plan=not args.no_plan and not args.bundle_only,
            analyze_only=args.analyze_only,
            strict_lowering=args.strict_lowering,
            run_reference=args.reference,
            fold_constants=not args.no_fold,
            lowering=args.lowering,
            tile_backend=args.tile_backend,
            gemm_backend=args.gemm_backend,
            m8n_ab=args.m8n_ab,
            m8n_a=args.m8n_a,
            m8n_b=args.m8n_b,
            m8n_allow_synthetic=args.m8n_allow_synthetic,
            bundle_dir=args.bundle_dir,
            bundle_preflight=not args.no_bundle_preflight,
            optimize=args.optimize,
            passes=([p.strip() for p in args.passes.split(",") if p.strip()]
                    if args.passes else None),
            memplan=args.memplan or args.memplan_regions or args.memplan_slack_reads,
            memplan_regions=args.memplan_regions,
            memplan_slack_reads=args.memplan_slack_reads,
            split_nodes=args.split_nodes,
            segment_report=args.segment_report,
            reduce_anyd=args.reduce_anyd,
        )
    except XmnpuError as exc:
        if args.json:
            print(json.dumps(exc.to_dict(), indent=2, ensure_ascii=False))
        else:
            print(exc.format(), file=sys.stderr)
            for d in exc.diagnostics[1:]:
                print("  " + str(d), file=sys.stderr)
        if args.report:
            try:
                with open(args.report, "w", encoding="utf-8") as f:
                    json.dump(exc.to_dict(), f, indent=2, ensure_ascii=False)
            except OSError:
                pass
        return EXIT_ERROR
    except Exception as exc:  # unexpected -> E_INTERNAL diagnostic, never a traceback dump only
        err = XmnpuError("E_INTERNAL", f"{type(exc).__name__}: {exc}")
        if args.json:
            print(json.dumps(err.to_dict(), indent=2, ensure_ascii=False))
        else:
            print(err.format(), file=sys.stderr)
        return EXIT_ERROR

    if args.report:
        try:
            with open(args.report, "w", encoding="utf-8") as f:
                json.dump(res.report, f, indent=2, ensure_ascii=False)
        except OSError as exc:
            return _emit_report_error(
                XmnpuError("E_REPORT", f"cannot write report {args.report!r}: {exc}"),
                args.json)
    if res.out_dir:
        compile_report = os.path.join(res.out_dir, "compile_report.json")
        try:
            with open(compile_report, "w", encoding="utf-8") as f:
                json.dump(res.report, f, indent=2, ensure_ascii=False)
        except OSError as exc:
            return _emit_report_error(
                XmnpuError("E_REPORT",
                           f"cannot write compile report {compile_report!r}: {exc}"),
                args.json)
    _print_human(res, args.json)
    if args.bundle_dir and res.status == "ok" and res.runtime_bundle is None:
        err = XmnpuError("E_BUNDLE",
                         "--bundle-dir requires a runnable compile result "
                         f"(status={res.status!r}); no runtime bundle was written")
        print(err.format(), file=sys.stderr)
        return EXIT_ERROR if res.status == "analyze_only" else EXIT_LOWERING_UNSUPPORTED
    if res.status == "lowering_unsupported":
        return EXIT_LOWERING_UNSUPPORTED
    return EXIT_OK


if __name__ == "__main__":
    raise SystemExit(main())
