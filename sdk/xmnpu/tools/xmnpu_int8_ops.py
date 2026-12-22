#!/usr/bin/env python3
"""GC integration hooks for xmnpu_onnx_int8 (task-79/83, kc-asm).

The int8 lowering emits explicit semantic nodes (see xmnpu_onnx_int8.py).
``compile_node`` intentionally reports E_INT8_COMPILE_NOTIMPL: no int8
qconv kernel has been validated yet, so the planner/guard must never emit a
fake device plan. ``interpret_node`` is the registerable interpreter hook;
``interpret_ir`` is the exact standalone numpy reference used by tests.
"""
from __future__ import annotations

from typing import Any, Dict

import numpy as np

import xmnpu_onnx_int8 as I8

# Semantic ops emitted by xmnpu_onnx_int8.lower_int8_graph.
OPS = {
    "qconv_i8", "qlinear_add_u8", "qgap_u8", "qlinear_matmul_u8",
    "maxpool_u8", "quant_u8_f32", "dequant_u8_f32", "reduce_mean_f32",
    "reshape_f32", "transpose_f32", "concat_f32", "split_f32",
}


def compile_node(nd: Dict[str, Any], *args: Any, **kwargs: Any):
    """GC compile hook entry: refuse (no validated int8 executable yet)."""
    op = nd.get("op", "?")
    from xmnpu_ir import XmnpuError

    raise XmnpuError(
        "E_INT8_COMPILE_NOTIMPL",
        "node op %r is lowered semantically by xmnpu_onnx_int8 (task-79 "
        "skeleton); no device kernel/compile path is validated yet and no "
        "fake plan may be emitted. Use xmnpu_onnx_int8.interpret_ir for local "
        "golden checks." % (op,),
        node=str(nd.get("name") or ""),
        op=str(op),
        hint="int8 semantic lowering is local-only until qconv/dwconv kernels are wired",
    )


def interpret_node(nd: Dict[str, Any], env: Dict[str, np.ndarray],
                   metas: Dict[str, Dict[str, Any]]) -> None:
    """Single-node interpreter hook compatible with GC's env dict style."""
    I8._exec_node(nd, env, metas)


def interpret_ir(ir: Dict[str, Any], feeds: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    return I8.interpret_ir(ir, feeds)


def interpret_gc(ir: Dict[str, Any], compiled: Dict[str, Any]) -> Dict[str, np.ndarray]:
    """GC ``interpret(ir, compiled)`` hook.

    The int8 semantic IR carries typed physical buffers (dense NHWC f32 for
    external IO, NC for rank-2).  E2e injects golden inputs by replacing the
    ``init`` hex of ``ir['inputs']`` entries, so read those overrides first.
    Returns GC-style uint8 output buffers so the caller can decode them with
    the regular io contract.
    """
    metas = ir.get("buffers") or {}
    overrides = {str(it.get("name")): str(it.get("init", ""))
                 for it in (ir.get("inputs") or [])}
    env: Dict[str, np.ndarray] = {}
    for b, meta in metas.items():
        role = meta.get("role")
        init = overrides.get(b, meta.get("init", ""))
        dt = np.dtype(I8._NP[meta["dtype"]])
        if role == "const":
            hx = str(meta.get("init", ""))
            raw = bytes.fromhex(hx[4:] if hx.startswith("hex:") else hx)
            env[b] = np.frombuffer(raw, dtype=dt).reshape(meta["shape"]).copy()
        elif role == "input":
            pshape = tuple(int(x) for x in (meta.get("physical_shape") or meta["shape"]))
            n = int(np.prod(pshape))
            if init.startswith("hex:"):
                raw = bytes.fromhex(init[4:])
            else:
                # mirror GC "in" pattern (callers normally inject golden hex)
                raw = bytes(((i * 37 + 11) & 0xFF) for i in range(n * dt.itemsize))
            env[b] = np.frombuffer(raw[:n * dt.itemsize], dtype=dt).reshape(pshape).copy()
        else:
            pshape = tuple(int(x) for x in (meta.get("physical_shape") or meta["shape"]))
            env[b] = np.zeros(pshape, dtype=dt)
    I8.interpret_buffers(ir, env)
    out: Dict[str, np.ndarray] = {}
    bufs = (compiled or {}).get("bufs") or {}
    for b in ir.get("outputs", []):
        raw = np.ascontiguousarray(env[b]).tobytes()
        size = max(len(raw), int((bufs.get(b) or {}).get("size", 0)))
        arr = np.zeros(size, dtype=np.uint8)
        arr[:len(raw)] = np.frombuffer(raw, dtype=np.uint8)
        out[b] = arr
    return out
