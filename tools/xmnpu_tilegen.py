#!/usr/bin/env python3
"""xmnpu_tilegen.py -- P2.0/P2.1 sandbox: TileProgram compile-time loops (kc-ir).

STATUS: sandbox prototype (new file; does not touch existing tools).  It is
the compiler-side interface study for P2:

  * ``TileProgram`` / ``TileBuilder`` -- structured op description with
    compile-time counted loops (``ctx.serial``); ALU-only / no new ELF.
  * ``compile_tile_program`` (``loops_mode="expand"``, the only mode in this
    sandbox) lowers a program to existing legacy IR nodes (``tile_pointwise``
    / ``tile_reduce``), re-using the deterministic TileIR kernel/ELF mechanism
    in ``xmnpu_tileir_ops`` (``TO.collect_funcs`` / ``TO.elf_name_for`` /
    ``TO.elf_bytes``).  No new ELF kind is introduced.
  * ``interpret_tile`` -- numpy reference over the generated nodes
    (``TO.node_ref``); bitwise identical to the old primitive sequences for
    the finite-input contracts documented in the demos below.
  * ``Lowerer(tile_backend=None)`` default path is untouched (this module is
    not yet imported by any existing tool).

Sandbox scope (P2.0/P2.1):
  * pointwise / reduce / BN-affine / activation class ops are expressible;
    demos: ``demo_add_f32``, ``demo_exp_f16`` (two compile-time loops),
    ``demo_relu_f16``, ``demo_affine_f16`` (p6/p7 runtime params + clamp),
    ``demo_reduce_mean_f32``.
  * ``loops_mode="alu_kernel"`` (counted-loop instruction / ``alu_loop_v1``)
    is deliberately NOT enabled here: it waits for kc-elem's counted-loop
    semantics + guard template + first device probe.  Requesting it raises
    ``TileGenError`` with an explicit reason (never silently expands).
  * compile-time loops expand to a sequence of deterministic nodes; the loop
    metadata (``LoopSpec``) is kept in ``TileEmit.loops`` for the future
    kernel-loop backend and canonical keys.  Loop-carried values use plain
    Python variables across iterations (unroll=1, iteration order serial).

API summary (see notes/xmnpu-p2-tileir-interface.md):
  LoopSpec(var,count,start,step,unroll,kind,depth)
  TileProgram.pointwise(name, inputs, out, expr, ...)
  TileProgram.reduce(name, inputs, out, kind, ...)
  TileProgram.program(name, build, inputs, outputs, ...)
  compile_tile_program(prog, loops_mode=None) -> TileEmit
  interpret_tile(prog_or_emit, inputs) -> {output_name: bytes}
  plan_tiling(kind, rows=None, width=None) -> dict (limit checks helper)
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import os
import sys
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Optional

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import xmnpu_tileir as T          # noqa: E402
import xmnpu_tileir_ops as TO      # noqa: E402

TILEGEN_VERSION = "0.1-sandbox"
LOOPS_MODES = ("expand",)          # "alu_kernel" is reserved (P2.2+, not enabled)

# Limits shared with the tiler / guard (kc-elem supplies them; keep in one place).
#   W / strides <= 65535 (TMA u16), rows dispatch <= 65535, box rows == 1,
#   block = 512 lanes, SMEM 128 KB, wide row splits into <=512-wide tiles.
LIMITS = {
    "max_dim": 65535,
    "max_rows": 65535,
    "max_dispatch": 65535,
    "tile_width": 512,
    "block": 512,
    "box_rows": 1,
    "smem": 0x20000,
}

# exp polynomial coefficients used by xmnpu_ops._expand_tile_exp (finite f16
# inputs; kept identical so the demo can be bitwise compared with the old
# primitive sequence).
EXP_C = (1.0, 1.0, 0.5, 1.0 / 6.0, 1.0 / 24.0, 1.0 / 120.0, 1.0 / 720.0,
         1.0 / 5040.0)


class TileGenError(Exception):
    """TileProgram validation / compile error (diagnostic, user-facing)."""


@dataclass(frozen=True)
class LoopSpec:
    """Compile-time loop metadata.

    ``count`` iterations ``idx = start + k*step`` (k=0..count-1); in expand
    mode iterations run in order and ``body(idx)`` sees ``idx`` as a Python
    constant.  ``unroll`` is recorded for the future kernel-loop backend
    (expand mode always executes every iteration).  ``kind`` is "serial"
    (ALU-only counted loop); "kernel" is reserved for P2.2.
    """
    var: str
    count: int
    start: int = 0
    step: int = 1
    unroll: int = 1
    kind: str = "serial"
    depth: int = 0

    def indices(self) -> List[int]:
        return [self.start + k * self.step for k in range(self.count)]

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)


@dataclass
class TileEmit:
    """compile_tile_program output (all fields are local, deterministic)."""
    program: str
    kind: str
    loops_mode: str
    nodes: List[dict] = field(default_factory=list)
    loops: List[LoopSpec] = field(default_factory=list)
    inputs: List[str] = field(default_factory=list)
    outputs: List[str] = field(default_factory=list)
    funcs: Dict[str, Any] = field(default_factory=dict)
    elf_name: Optional[str] = None
    elf_bytes: Optional[bytes] = None
    elf_sha256: Optional[str] = None
    canonical_key: Optional[str] = None
    need_guard_review: bool = False
    guard_review_reason: str = ""
    diagnostics: List[str] = field(default_factory=list)
    notes: str = ""

    # --- views -----------------------------------------------------------
    def to_ir(self, input_specs: Optional[Iterable[dict]] = None) -> dict:
        """Legacy IR dict ``{'inputs','nodes','outputs'}`` for GC.compile_graph.

        ``input_specs`` entries follow GC IR inputs (name/bytes/init); when
        omitted, inputs are declared with sizes inferred from the generated
        node layouts and ``init='in'``.
        """
        specs = list(input_specs) if input_specs is not None else self.infer_input_specs(init="in")
        return {"inputs": specs, "nodes": [dict(n) for n in self.nodes],
                "outputs": list(self.outputs)}

    def infer_input_specs(self, init: str = "in") -> List[dict]:
        sizes = _input_sizes(self.nodes, self.inputs)
        out = []
        for nm in self.inputs:
            out.append({"name": nm, "bytes": int(sizes.get(nm, 0)), "init": init})
        return out

    def summary(self) -> dict:
        return {
            "program": self.program, "kind": self.kind,
            "loops_mode": self.loops_mode,
            "nodes": len(self.nodes),
            "loops": [l.to_dict() for l in self.loops],
            "inputs": list(self.inputs), "outputs": list(self.outputs),
            "kernels": len(self.funcs), "elf": self.elf_name,
            "elf_bytes": len(self.elf_bytes) if self.elf_bytes else 0,
            "elf_sha256": self.elf_sha256,
            "canonical_key": self.canonical_key,
            "need_guard_review": self.need_guard_review,
            "diagnostics": list(self.diagnostics),
        }


def _loads_in_expr(expr) -> set:
    acc = set()

    def walk(n):
        if not isinstance(n, dict):
            return
        if n.get("op") == "load":
            acc.add(n.get("tensor"))
            return
        for k in ("a", "b"):
            if k in n:
                walk(n[k])
    walk(expr)
    return acc


def plan_tiling(kind: str, rows: Optional[int] = None, width: Optional[int] = None) -> dict:
    """Static tiling/limit helper shared with the future lowerer hook.

    Returns ``{"kind","rows","width","tiles","tile_width","block","box_rows"}``;
    raises TileGenError when a TMA/lane limit is exceeded.
    """
    tile = LIMITS["tile_width"]
    out = {"kind": kind, "rows": rows, "width": width, "tile_width": tile,
           "block": LIMITS["block"], "box_rows": LIMITS["box_rows"]}
    if rows is not None:
        if isinstance(rows, bool) or not isinstance(rows, int) or rows < 1:
            raise TileGenError("tiling: rows must be a positive int, got %r" % (rows,))
        if rows > LIMITS["max_rows"]:
            raise TileGenError("tiling: rows=%d exceeds TMA u16 limit %d" % (rows, LIMITS["max_rows"]))
    if width is not None:
        if isinstance(width, bool) or not isinstance(width, int) or width < 1:
            raise TileGenError("tiling: width must be a positive int, got %r" % (width,))
        if width > LIMITS["max_dim"]:
            raise TileGenError("tiling: width=%d exceeds TMA width limit %d" % (width, LIMITS["max_dim"]))
        out["tiles"] = (width + tile - 1) // tile
    else:
        out["tiles"] = None
    return out


class TileBuilder:
    """Build callback context for ``TileProgram.program``.

    * ``serial(count, body, var="i", step=1, unroll=1, start=0)`` -- compile-
      time counted loop; ``body(idx)`` is called with Python int constants in
      iteration order; return values are collected into a list.  Loop
      metadata is recorded in ``self.loops``.
    * ``pointwise(out, expr, ins=..., in_dtype=..., out_dtype=..., ...)`` --
      append a ``tile_pointwise`` node; returns ``out``.
    * ``reduce(out, src, kind, rows=..., params=..., ...)`` -- append a
      ``tile_reduce`` node; returns ``out``.
    * ``fresh(prefix)`` -- deterministic unique buffer name.
    """

    def __init__(self, prog: "TileProgram"):
        self.prog = prog
        self.nodes: List[dict] = []
        self.loops: List[LoopSpec] = []
        self._loop_stack: List[LoopSpec] = []
        self.available = set(prog.inputs)
        self.produced = set()
        self._used = set(prog.inputs) | set(prog.outputs)

    # -- loops -----------------------------------------------------------
    def serial(self, count, body: Callable[[int], Any], var: str = "i",
               step: int = 1, unroll: int = 1, start: int = 0):
        if isinstance(count, bool) or not isinstance(count, int) or count < 0:
            raise TileGenError("serial: count must be a non-negative int, got %r" % (count,))
        if isinstance(step, bool) or not isinstance(step, int) or step < 1:
            raise TileGenError("serial: step must be a positive int, got %r" % (step,))
        if isinstance(unroll, bool) or not isinstance(unroll, int) or unroll < 1:
            raise TileGenError("serial: unroll must be a positive int, got %r" % (unroll,))
        if not isinstance(var, str) or not var:
            raise TileGenError("serial: var must be a non-empty name")
        spec = LoopSpec(var=var, count=count, start=int(start), step=step,
                        unroll=unroll, kind="serial", depth=len(self._loop_stack))
        self.loops.append(spec)
        self._loop_stack.append(spec)
        out = []
        try:
            for k in range(count):
                out.append(body(int(start) + k * step))
        finally:
            self._loop_stack.pop()
        return out

    # -- helpers ---------------------------------------------------------
    def fresh(self, prefix: str = "t") -> str:
        if not isinstance(prefix, str) or not prefix:
            raise TileGenError("fresh: prefix must be non-empty")
        base = prefix
        k = 0
        nm = base
        while nm in self._used:
            k += 1
            nm = "%s_%d" % (base, k)
        self._used.add(nm)
        return nm

    def _check_in(self, ins) -> List[str]:
        if isinstance(ins, str):
            ins = [ins]
        if not isinstance(ins, (list, tuple)) or len(ins) < 1:
            raise TileGenError("node needs a non-empty 'in' list")
        ins = [str(x) for x in ins]
        for nm in ins:
            if nm not in self.available:
                raise TileGenError("node reads %r before it is defined (available: %s)"
                                   % (nm, sorted(self.available)))
        return ins

    def _add(self, nd: dict) -> str:
        out = nd["out"]
        if out in self._used and out not in self.prog.outputs:
            raise TileGenError("buffer %r already defined" % out)
        if out in self._used and out in self.produced:
            raise TileGenError("buffer %r already defined" % out)
        if out in self.prog.inputs:
            raise TileGenError("node may not overwrite program input %r" % out)
        try:
            TO.node_func(nd)
        except (TO.TileOpError, T.TileIRError) as e:
            raise TileGenError("node %r (%s): %s" % (out, nd.get("op"), e)) from e
        self.nodes.append(nd)
        self.produced.add(out)
        self.available.add(out)
        self._used.add(out)
        return out

    # -- node emitters ---------------------------------------------------
    def pointwise(self, out: str, expr, ins, *, in_dtype: Optional[str] = None,
                  out_dtype: Optional[str] = None, compute: Optional[str] = None,
                  rows: Optional[int] = None, n: Optional[int] = None,
                  width: Optional[int] = None, stride_a: Optional[int] = None,
                  stride_b: Optional[int] = None, stride_c: Optional[int] = None,
                  params: Optional[dict] = None, notes: str = "") -> str:
        dt = self.prog.dtype or "f32"
        ins = self._check_in(ins)
        if len(ins) > 2:
            raise TileGenError("tile_pointwise supports at most 2 input buffers (got %d)" % len(ins))
        if expr is None:
            raise TileGenError("tile_pointwise %r: expr is required" % out)
        if isinstance(expr, dict):
            used = _loads_in_expr(expr)
            allowed = set()
            if len(ins) >= 1:
                allowed.add("a")
            if len(ins) >= 2:
                allowed.add("b")
            extra = sorted(used - allowed)
            if extra:
                raise TileGenError("tile_pointwise %r: expr loads tensor(s) %s not in node "
                                   "inputs %s" % (out, extra, ins))
        if width is None:
            width = LIMITS["tile_width"]
        nd = {"op": "tile_pointwise", "in": ins, "out": str(out), "expr": expr,
              "in_dtype": in_dtype or dt, "out_dtype": out_dtype or dt,
              "width": int(width)}
        if compute:
            nd["compute"] = compute
        if rows is not None:
            nd["rows"] = int(rows)
        if n is not None:
            nd["n"] = int(n)
        if rows is None and n is None:
            raise TileGenError("tile_pointwise %r: needs rows or n" % out)
        for k, v in (("stride_a", stride_a), ("stride_b", stride_b), ("stride_c", stride_c)):
            if v is not None:
                if isinstance(v, bool) or not isinstance(v, int) or v < 1:
                    raise TileGenError("tile_pointwise %r: %s must be positive int" % (out, k))
                nd[k] = int(v)
        for k, v in (params or {}).items():
            if int(k) not in (6, 7):
                raise TileGenError("only runtime param slots 6/7 exist (got %r)" % (k,))
            nd["p%d" % int(k)] = float(v)
        return self._add(nd)

    def reduce(self, out: str, src: str, kind: str, *, in_dtype: Optional[str] = None,
               out_dtype: Optional[str] = None, compute: Optional[str] = None,
               rows: Optional[int] = None, n: Optional[int] = None,
               stride_a: Optional[int] = None, stride_c: Optional[int] = None,
               params: Optional[dict] = None, notes: str = "") -> str:
        dt = self.prog.dtype or "f32"
        ins = self._check_in([src])
        nd = {"op": "tile_reduce", "in": ins, "out": str(out), "kind": kind,
              "in_dtype": in_dtype or dt, "out_dtype": out_dtype or dt}
        if compute:
            nd["compute"] = compute
        if rows is not None:
            nd["rows"] = int(rows)
        if n is not None:
            nd["n"] = int(n)
        if rows is None and n is None:
            raise TileGenError("tile_reduce %r: needs rows or n" % out)
        for k, v in (("stride_a", stride_a), ("stride_c", stride_c)):
            if v is not None:
                if isinstance(v, bool) or not isinstance(v, int) or v < 1:
                    raise TileGenError("tile_reduce %r: %s must be positive int" % (out, k))
                nd[k] = int(v)
        for k, v in (params or {}).items():
            if int(k) not in (6, 7):
                raise TileGenError("only runtime param slots 6/7 exist (got %r)" % (k,))
            nd["p%d" % int(k)] = float(v)
        return self._add(nd)


@dataclass
class TileProgram:
    """Structured P2 program (single op or multi-node build callback)."""
    name: str
    kind: str = "pointwise"        # "pointwise" | "reduce" | "program"
    dtype: str = "f32"
    inputs: List[str] = field(default_factory=list)
    outputs: List[str] = field(default_factory=list)
    build: Optional[Callable[[TileBuilder], Any]] = None
    # single-node convenience fields (kind=pointwise/reduce)
    expr: Optional[dict] = None
    in_dtype: Optional[str] = None
    out_dtype: Optional[str] = None
    compute: Optional[str] = None
    rows: Optional[int] = None
    n: Optional[int] = None
    width: Optional[int] = None
    stride_a: Optional[int] = None
    stride_b: Optional[int] = None
    stride_c: Optional[int] = None
    reduce_kind: Optional[str] = None
    params: Optional[dict] = None
    notes: str = ""
    loops_mode: str = "expand"
    tiling: Optional[dict] = None

    # -- constructors ----------------------------------------------------
    @classmethod
    def pointwise(cls, name, inputs, out, expr, *, dtype="f32", in_dtype=None,
                  out_dtype=None, compute=None, rows=None, n=None, width=None,
                  stride_a=None, stride_b=None, stride_c=None, params=None,
                  notes="", loops_mode="expand") -> "TileProgram":
        return cls(name=name, kind="pointwise", dtype=dtype, inputs=list(inputs),
                   outputs=[out], expr=expr, in_dtype=in_dtype, out_dtype=out_dtype,
                   compute=compute, rows=rows, n=n, width=width, stride_a=stride_a,
                   stride_b=stride_b, stride_c=stride_c, params=params, notes=notes,
                   loops_mode=loops_mode)

    @classmethod
    def reduce(cls, name, inputs, out, kind, *, dtype="f32", in_dtype=None,
               out_dtype=None, compute=None, rows=None, n=None, stride_a=None,
               stride_c=None, params=None, notes="", loops_mode="expand") -> "TileProgram":
        if isinstance(inputs, str):
            inputs = [inputs]
        return cls(name=name, kind="reduce", dtype=dtype, inputs=list(inputs),
                   outputs=[out], reduce_kind=kind, in_dtype=in_dtype,
                   out_dtype=out_dtype, compute=compute, rows=rows, n=n,
                   stride_a=stride_a, stride_c=stride_c, params=params,
                   notes=notes, loops_mode=loops_mode)

    @classmethod
    def program(cls, name, build, inputs, outputs, *, dtype="f32", notes="",
                loops_mode="expand") -> "TileProgram":
        return cls(name=name, kind="program", dtype=dtype, inputs=list(inputs),
                   outputs=list(outputs), build=build, notes=notes,
                   loops_mode=loops_mode)


def _input_sizes(nodes: List[dict], input_names: List[str]) -> Dict[str, int]:
    """Infer minimum byte size of declared program inputs from node layouts."""
    sizes: Dict[str, int] = {nm: 0 for nm in input_names}
    for nd in nodes:
        try:
            lay = TO.node_layout(nd)
        except (TO.TileOpError, T.TileIRError):
            continue
        cfg = lay["cfg"]
        ins = lay["ins"]
        if nd.get("op") == "tile_reduce":
            nm = ins[0]
            if nm in sizes:
                sizes[nm] = max(sizes[nm], int(cfg.get("buf_bytes_a", 0)))
            continue
        if cfg.get("uses_a") and ins and ins[0] in sizes:
            sizes[ins[0]] = max(sizes[ins[0]], int(cfg.get("buf_bytes_a", 0)))
        if cfg.get("uses_b") and len(ins) > 1 and ins[1] in sizes:
            sizes[ins[1]] = max(sizes[ins[1]], int(cfg.get("buf_bytes_b", 0)))
        if cfg.get("uses_rowparam") and lay.get("p_name") in sizes:
            sizes[lay["p_name"]] = max(sizes[lay["p_name"]], int(cfg.get("buf_bytes_p", 0)))
    return sizes


def compile_tile_program(prog: TileProgram, loops_mode: Optional[str] = None) -> TileEmit:
    """Compile a TileProgram to legacy IR nodes + deterministic TileIR ELF info.

    ``loops_mode`` defaults to ``prog.loops_mode``; only ``"expand"`` exists in
    this sandbox.  Requesting ``"alu_kernel"`` raises TileGenError (the
    counted-loop kernel template ``alu_loop_v1`` is owned by kc-elem and not
    yet device-verified).
    """
    if not isinstance(prog, TileProgram):
        raise TileGenError("compile_tile_program expects a TileProgram, got %r" % (type(prog),))
    mode = loops_mode or prog.loops_mode or "expand"
    if mode not in LOOPS_MODES:
        if mode == "alu_kernel":
            raise TileGenError(
                "loops_mode='alu_kernel' is reserved for P2.2: counted-loop "
                "instruction/template alu_loop_v1 is owned by kc-elem and not "
                "yet device-verified; use loops_mode='expand'")
        raise TileGenError("known loops_mode values: %s (got %r)" % (list(LOOPS_MODES), mode))
    if not isinstance(prog.name, str) or not prog.name:
        raise TileGenError("TileProgram.name must be non-empty")
    if not prog.outputs:
        raise TileGenError("TileProgram %r has no outputs" % prog.name)
    for nm in prog.inputs:
        if not isinstance(nm, str) or not nm:
            raise TileGenError("bad input buffer name %r" % (nm,))
    if len(set(prog.inputs)) != len(prog.inputs):
        raise TileGenError("duplicate input names in program %r" % prog.name)
    b = TileBuilder(prog)
    try:
        if prog.build is not None:
            prog.build(b)
        elif prog.kind == "pointwise":
            if prog.expr is None:
                raise TileGenError("pointwise program %r needs expr or build" % prog.name)
            b.pointwise(prog.outputs[0], prog.expr, prog.inputs,
                        in_dtype=prog.in_dtype, out_dtype=prog.out_dtype,
                        compute=prog.compute, rows=prog.rows, n=prog.n,
                        width=prog.width, stride_a=prog.stride_a,
                        stride_b=prog.stride_b, stride_c=prog.stride_c,
                        params=prog.params)
        elif prog.kind == "reduce":
            if len(prog.inputs) != 1:
                raise TileGenError("reduce program %r needs exactly one input" % prog.name)
            if prog.reduce_kind is None:
                raise TileGenError("reduce program %r needs reduce_kind" % prog.name)
            b.reduce(prog.outputs[0], prog.inputs[0], prog.reduce_kind,
                     in_dtype=prog.in_dtype, out_dtype=prog.out_dtype,
                     compute=prog.compute, rows=prog.rows, n=prog.n,
                     stride_a=prog.stride_a, stride_c=prog.stride_c,
                     params=prog.params)
        else:
            raise TileGenError("program %r kind=%r needs a build callback" % (prog.name, prog.kind))
    except TileGenError:
        raise
    except (TO.TileOpError, T.TileIRError) as e:
        raise TileGenError("program %r: %s" % (prog.name, e)) from e
    missing = [o for o in prog.outputs if o not in b.produced]
    if missing:
        raise TileGenError("program %r did not produce output(s) %s" % (prog.name, missing))
    nodes = b.nodes
    if not nodes:
        raise TileGenError("program %r produced no nodes" % prog.name)
    try:
        funcs = TO.collect_funcs(nodes)
        elf_name = TO.elf_name_for(funcs) if funcs else None
        elf_bytes = TO.elf_bytes(funcs) if funcs else None
    except (TO.TileOpError, T.TileIRError) as e:
        raise TileGenError("program %r tile kernel build failed: %s" % (prog.name, e)) from e
    if elf_bytes is not None and not bytes(elf_bytes[:4]) == b"\x7fELF":
        raise TileGenError("program %r: generated tile ELF has bad magic" % prog.name)
    canon = None
    if funcs:
        canon = "\n".join(sorted(T.canonical_func_key(f) for f in funcs.values()))
    elf_sha = hashlib.sha256(bytes(elf_bytes)).hexdigest() if elf_bytes is not None else None
    # expand 模式只是对既有 TileIR pointwise/reduce recipe 的编译期重写，内核本身
    # 仍走 guard 的结构化模板策略（tileir_pointwise_v1 / tile_reduce）；只有内核内
    # 循环/新模板才需要新增 guard 契约。该判据待 kc-guard 最终确认。
    if mode == "expand":
        need_review = False
        reason = "expand mode: existing TileIR pointwise/reduce recipe (tileir_pointwise_v1 structural policy)"
    else:
        need_review = True
        reason = "template/loop mode %r not covered by existing tileir_pointwise_v1 recipe" % mode
    diag = [
        "nodes=%d kernels=%d elf=%s elf_bytes=%d" % (
            len(nodes), len(funcs), elf_name, len(elf_bytes) if elf_bytes else 0),
    ]
    if b.loops:
        diag.append("loops expanded=%d" % len(b.loops))
    return TileEmit(program=prog.name, kind=prog.kind, loops_mode=mode,
                    nodes=[dict(n) for n in nodes], loops=list(b.loops),
                    inputs=list(prog.inputs), outputs=list(prog.outputs),
                    funcs=funcs, elf_name=elf_name, elf_bytes=elf_bytes,
                    elf_sha256=elf_sha, canonical_key=canon,
                    need_guard_review=need_review, guard_review_reason=reason,
                    diagnostics=diag, notes=prog.notes)


def _as_bytes(v) -> bytes:
    if isinstance(v, (bytes, bytearray, memoryview)):
        return bytes(v)
    arr = np.asarray(v)
    if arr.dtype.kind == "f":
        arr = np.ascontiguousarray(arr)
    return arr.tobytes()


def _node_input_needs(nd: dict) -> Dict[str, int]:
    lay = TO.node_layout(nd)
    cfg = lay["cfg"]
    ins = lay["ins"]
    need: Dict[str, int] = {}
    if nd.get("op") == "tile_reduce":
        need[ins[0]] = int(cfg.get("buf_bytes_a", 0))
        return need
    if cfg.get("uses_a"):
        need[ins[0]] = int(cfg.get("buf_bytes_a", 0))
    if cfg.get("uses_b") and len(ins) > 1:
        need[ins[1]] = int(cfg.get("buf_bytes_b", 0))
    if cfg.get("uses_rowparam") and lay.get("p_name"):
        need[lay["p_name"]] = int(cfg.get("buf_bytes_p", 0))
    return need


def interpret_tile(prog_or_emit, inputs: Dict[str, Any]) -> Dict[str, bytes]:
    """Run the generated TileIR node sequence with numpy (bitwise reference).

    ``inputs`` maps program input names to raw bytes / numpy arrays (native
    little-endian); arrays are serialized as-is (no dtype coercion).  Output
    values are raw bytes of the program output buffers (logical size from the
    node layout; padding lanes/rows are not appended).
    """
    emit = prog_or_emit if isinstance(prog_or_emit, TileEmit) else compile_tile_program(prog_or_emit)
    env: Dict[str, bytes] = {}
    for nm in emit.inputs:
        if nm not in inputs:
            raise TileGenError("interpret: missing input %r" % nm)
        env[nm] = _as_bytes(inputs[nm])
    for nd in emit.nodes:
        needs = _node_input_needs(nd)
        for nm, n in needs.items():
            if nm not in env:
                raise TileGenError("interpret: buffer %r is not defined before node %r"
                                   % (nm, nd.get("out")))
            if n and len(env[nm]) < n:
                env[nm] = env[nm] + b"\x00" * (n - len(env[nm]))
        try:
            raw = TO.node_ref(nd, lambda nm: np.frombuffer(env[nm], dtype=np.uint8))
        except (TO.TileOpError, T.TileIRError) as e:
            raise TileGenError("interpret node %r failed: %s" % (nd.get("out"), e)) from e
        env[str(nd["out"])] = bytes(raw)
    return {nm: env[nm] for nm in emit.outputs}


# ---------------------------------------------------------------------------
# Demo programs (P2.0/P2.1)
# ---------------------------------------------------------------------------
def demo_add_f32(rows: int = 4, width: int = 512) -> TileProgram:
    """Pointwise f32 add (no loop): y = a + b.  Single tile_pointwise node."""
    return TileProgram.pointwise(
        "tile_add_f32", ["a", "b"], "y", T.add(T.ld("a"), T.ld("b")),
        dtype="f32", in_dtype="f32", out_dtype="f32", compute="f32",
        rows=int(rows), width=int(width),
        notes="P2 sandbox: direct one-node pointwise (baseline)")


def demo_relu_f16(n: int, width: int = 512) -> TileProgram:
    """Activation (f16 in/out, f32 compute): y = relu(x) = max(x, 0)."""
    n = int(n)
    if n < 1 or n % int(width) != 0:
        raise TileGenError("demo_relu_f16: n must be a positive multiple of width")
    rows = n // int(width)
    return TileProgram.pointwise(
        "tile_relu_f16", ["x"], "y", T.relu(T.ld("a")),
        dtype="f16", in_dtype="f16", out_dtype="f16", compute="f16",
        rows=rows, width=int(width),
        notes="P2 sandbox: relu via TileIR pointwise (compare legacy tile_max_f16(a,0))")


def demo_affine_f16(n: int, *, scale: float, bias: float,
                    lo: Optional[float] = None, hi: Optional[float] = None,
                    width: int = 512) -> TileProgram:
    """BN/activation class: y = clamp((x*scale + bias), lo, hi), f16 in/out.

    ``scale``/``bias`` are runtime params p6/p7; arithmetic is f32 (two
    roundings: mul then add), final store rounds to f16.  This matches the
    old dense_f16_f32 -> fma_f32 -> [tile_max_f32/tile_min_f32] ->
    dense_f32_f16 primitive path for finite inputs.
    """
    n = int(n)
    if n < 1 or n % int(width) != 0:
        raise TileGenError("demo_affine_f16: n must be a positive multiple of width")
    rows = n // int(width)
    expr = T.add(T.mul(T.ld("a"), T.param(6)), T.param(7))
    if lo is not None or hi is not None:
        expr = T.clamp(expr, float(lo if lo is not None else -3.4e38),
                       float(hi if hi is not None else 3.4e38))
    return TileProgram.pointwise(
        "tile_affine_f16", ["x"], "y", expr, dtype="f16", in_dtype="f16",
        out_dtype="f16", compute="f32", rows=rows, width=int(width),
        params={"6": float(scale), "7": float(bias)},
        notes="P2 sandbox: affine (BN-style scalar) + optional clamp via p6/p7")


def demo_exp_f16(n: int, width: int = 512) -> TileProgram:
    """Exp on f16 (finite inputs), f32 internal polynomial, compile-time loops.

    Matches xmnpu_ops._expand_tile_exp bitwise (finite f16 inputs) while
    using two ``ctx.serial`` compile-time loops (6 Horner steps + 5 squarings)
    that emit deterministic TileIR pointwise nodes.  In a later
    ``alu_kernel`` backend these loops would become kernel-internal counted
    loops; in expand mode they are unrolled at compile time.
    """
    n = int(n)
    width = int(width)
    if n < 1 or n % width != 0:
        raise TileGenError("demo_exp_f16: n must be a positive multiple of width")
    rows = n // width
    C = EXP_C

    def build(ctx: TileBuilder):
        # clamp z to [-18, 12] in f32 (f16 input widened by compute=f32)
        xc = ctx.pointwise("xc", T.clamp(T.ld("a"), -18.0, 12.0), ["x"],
                           in_dtype="f16", out_dtype="f32", compute="f32",
                           rows=rows, width=width)
        # y = fma(xc, 1/32, 0) -> f32(xc * 1/32)
        y = ctx.pointwise("y32", T.mul(T.ld("a"), T.c(1.0 / 32.0)), [xc],
                          in_dtype="f32", out_dtype="f32", compute="f32",
                          rows=rows, width=width)
        # p = fma(y, C7, C6) = f32(y*C7) + C6
        p = ctx.pointwise("p_7", T.add(T.mul(T.ld("a"), T.c(C[7])), T.c(C[6])), [y],
                          in_dtype="f32", out_dtype="f32", compute="f32",
                          rows=rows, width=width)

        # compile-time loop: Horner steps k=5..0
        def horner(k: int):
            nonlocal p
            t = ctx.pointwise("h_%d" % k,
                              T.add(T.mul(T.ld("a"), T.ld("b")), T.c(C[k])),
                              [p, y], in_dtype="f32", out_dtype="f32",
                              compute="f32", rows=rows, width=width)
            p = t
        ctx.serial(6, lambda j: horner(5 - j), var="k", step=1, unroll=1)

        # compile-time loop: 5 squarings; the last one stores f16
        def square(j: int):
            nonlocal p
            last = (j == 4)
            out = "y" if last else "sq_%d" % j
            t = ctx.pointwise(out, T.mul(T.ld("a"), T.ld("a")), [p],
                              in_dtype="f32", out_dtype=("f16" if last else "f32"),
                              compute="f32", rows=rows, width=width)
            p = t
        ctx.serial(5, square, var="j", step=1, unroll=1)

    return TileProgram.program("tile_exp_f16", build, ["x"], ["y"], dtype="f16",
                               notes="P2 sandbox: exp with 2 compile-time loops")


def demo_reduce_mean_f32(rows: int) -> TileProgram:
    """Row mean of 512-element f32 rows -> f32 scalars (tile_reduce mean)."""
    rows = int(rows)
    if rows < 1:
        raise TileGenError("demo_reduce_mean_f32: rows must be positive")
    return TileProgram.reduce(
        "tile_reduce_mean_f32", ["x"], "y", "mean", dtype="f32",
        in_dtype="f32", out_dtype="f32", compute="f32", rows=rows,
        params={"6": 1.0 / 512.0},
        notes="P2 sandbox: 512-lane row reduce (mean via p6=1/512)")


TILEIR_BACKEND_VERSION = "p2-tileir-backend-0.1"
TILEIR_BACKEND_OPS = ("add", "sub", "mul", "max", "min")


class TileBackend:
    """Lowerer-side TileIR backend (P2 integration sandbox).

    All methods are pure: they build a ``TileProgram``, compile it to legacy
    IR nodes (``tile_pointwise``) and return fresh node dicts *without*
    touching the Lowerer.  The Lowerer emits the nodes only after this call
    succeeds, so a failure here is a clean fallback to the legacy kernel path.

    Supported (f16/f32, bitwise vs legacy tile kernels, see test file):
      * ``lower_binary(op, a, b, out, n, dtype)`` for op in add/sub/mul/max/min
      * ``lower_relu(x, out, n, dtype)``  == legacy ``tile_max_f16(x, +0)``
      * ``lower_clip(x, out, n, lo, hi, dtype)`` -- max(lo) then min(hi) order
      * ``lower_exp(x, out, n, dtype='f16')`` -- 14-node chain, bitwise equal to
        ``xmnpu_ops._expand_tile_exp`` for finite f16 inputs.
      * ``lower_hardswish(x, out, n, dtype)`` -- f32 affine/clamp/mul chain;
        bitwise equal to the P1 f32-computed HardSwish lowering.
      * ``lower_leakyrelu(x, out, n, alpha, dtype)`` -- f16 compute chain with
        the same max/min/mul/add order as the P1 lowering; numerically equal
        (negative-zero sign follows the TileIR min/max semantics).
      * ``lower_hardsigmoid(x, out, n, alpha, beta, mask, dtype)`` -- f32
        compute `clamp(alpha*x + beta, 0, 1)`; when the physical channel count
        exceeds the logical C, ``mask`` (second input, f16 0/1) zeroes the
        padding so the zero-padding invariant is preserved.  f16 output is the
        single final rounding, equivalent to the legacy f32 affine + f16 clamp.
    """

    name = "tileir"

    def __init__(self, *, name: str = "tileir"):
        self.name = name
        self.calls = 0

    # -- helpers ---------------------------------------------------------
    def _compile(self, prog: TileProgram):
        emit = compile_tile_program(prog)
        return [dict(nd) for nd in emit.nodes]

    def _pw(self, name, ins, out, expr, *, dtype, in_dtype=None, out_dtype=None,
            compute=None, n=None, rows=None, width=512, params=None, notes=""):
        prog = TileProgram.pointwise(
            name, ins, out, expr, dtype=dtype,
            in_dtype=in_dtype or dtype, out_dtype=out_dtype or dtype,
            compute=compute or dtype, n=n, rows=rows, width=width,
            params=params, notes=notes)
        self.calls += 1
        return self._compile(prog)

    # -- pointwise ops ---------------------------------------------------
    def lower_binary(self, op, a, b, out, n, dtype="f16", compute=None):
        if op not in TILEIR_BACKEND_OPS:
            return None
        n = int(n)
        dtype = str(dtype)
        if n < 1 or dtype not in ("f16", "f32"):
            return None
        fn = {"add": T.add, "sub": T.sub, "mul": T.mul,
              "max": T.max_, "min": T.min_}[op]
        return self._pw("p2_%s_%s" % (op, dtype), [a, b], out,
                        fn(T.ld("a"), T.ld("b")), dtype=dtype,
                        compute=compute or dtype, n=n,
                        notes="P2 Lowerer hook: legacy tile_%s" % op)

    def lower_relu(self, x, out, n, dtype="f16", compute=None):
        n = int(n)
        dtype = str(dtype)
        if n < 1 or dtype not in ("f16", "f32"):
            return None
        return self._pw("p2_relu_%s" % dtype, [x], out, T.relu(T.ld("a")),
                        dtype=dtype, compute=compute or dtype, n=n,
                        notes="P2 Lowerer hook: legacy tile_max(+0)")

    def lower_clip(self, x, out, n, lo=None, hi=None, dtype="f16", compute=None):
        n = int(n)
        dtype = str(dtype)
        if n < 1 or dtype not in ("f16", "f32"):
            return None
        if lo is None and hi is None:
            return None
        expr = T.ld("a")
        if lo is not None:
            expr = T.max_(expr, T.c(float(lo)))
        if hi is not None:
            expr = T.min_(expr, T.c(float(hi)))
        return self._pw("p2_clip_%s" % dtype, [x], out, expr, dtype=dtype,
                        compute=compute or dtype, n=n,
                        notes="P2 Lowerer hook: legacy tile_max/tile_min order")

    def lower_hardswish(self, x, out, n, dtype="f16", compute=None):
        n = int(n)
        dtype = str(dtype)
        if n < 1 or dtype not in ("f16", "f32"):
            return None
        a = T.ld("a")
        expr = T.mul(
            a,
            T.min_(
                T.max_(T.add(T.mul(a, T.c(1.0 / 6.0)), T.c(0.5)), T.c(0.0)),
                T.c(1.0),
            ),
        )
        return self._pw("p2_hardswish_%s" % dtype, [x], out, expr, dtype=dtype,
                        compute=compute or "f32", n=n,
                        notes="P2 Lowerer hook: legacy HardSwish f32 chain")

    def lower_leakyrelu(self, x, out, n, alpha=0.01, dtype="f16", compute=None):
        n = int(n)
        dtype = str(dtype)
        if n < 1 or dtype not in ("f16", "f32"):
            return None
        a = T.ld("a")
        expr = T.add(
            T.max_(a, T.c(0.0)),
            T.mul(T.min_(a, T.c(0.0)), T.c(float(alpha))),
        )
        return self._pw("p2_leakyrelu_%s" % dtype, [x], out, expr, dtype=dtype,
                        compute=compute or dtype, n=n,
                        notes="P2 Lowerer hook: legacy LeakyRelu chain order")

    def lower_hardsigmoid(self, x, out, n, alpha=0.2, beta=0.5, mask=None,
                          dtype="f16", compute=None):
        n = int(n)
        dtype = str(dtype)
        if n < 1 or dtype not in ("f16", "f32"):
            return None
        a = T.ld("a")
        aff = T.add(T.mul(a, T.c(float(np.float32(alpha)))),
                    T.c(float(np.float32(beta))))
        ins = [x]
        if mask is not None:
            aff = T.mul(aff, T.ld("b"))
            ins.append(mask)
        # The legacy path applies a per-channel alpha/beta mask on padding,
        # f32 affine, f16 cast and then f16 clamp [0,1]. Clamping in f32 and
        # rounding once is equivalent because 0.0 and 1.0 are exact in f16.
        # On padding the mask multiplies the affine result by 0 (the legacy
        # alpha/beta are zero there); mask==1 lanes are unchanged.
        expr = T.min_(T.max_(aff, T.c(0.0)), T.c(1.0))
        return self._pw("p2_hardsigmoid_%s%s" % (dtype, "_mask" if mask is not None else ""),
                        ins, out, expr, dtype=dtype,
                        compute=compute or "f32", n=n,
                        notes="P2 Lowerer hook: legacy HardSigmoid f32 affine + clamp")

    def lower_exp(self, x, out, n, dtype="f16"):
        n = int(n)
        if dtype != "f16" or n < 1:
            return None
        rows = (n + 511) // 512
        C = EXP_C
        nm_xc = out + "__xc"
        nm_y = out + "__y32"
        nm_p7 = out + "__p7"

        def build(ctx):
            xc = ctx.pointwise(nm_xc, T.clamp(T.ld("a"), -18.0, 12.0), [x],
                               in_dtype="f16", out_dtype="f32", compute="f32",
                               rows=rows, width=512)
            y = ctx.pointwise(nm_y, T.mul(T.ld("a"), T.c(1.0 / 32.0)), [xc],
                              in_dtype="f32", out_dtype="f32", compute="f32",
                              rows=rows, width=512)
            p = ctx.pointwise(nm_p7, T.add(T.mul(T.ld("a"), T.c(C[7])), T.c(C[6])),
                              [y], in_dtype="f32", out_dtype="f32", compute="f32",
                              rows=rows, width=512)
            for k in (5, 4, 3, 2, 1, 0):
                p = ctx.pointwise(out + "__h%d" % k,
                                  T.add(T.mul(T.ld("a"), T.ld("b")), T.c(C[k])),
                                  [p, y], in_dtype="f32", out_dtype="f32",
                                  compute="f32", rows=rows, width=512)
            for j in range(5):
                last = (j == 4)
                p = ctx.pointwise(out if last else out + "__sq%d" % j,
                                  T.mul(T.ld("a"), T.ld("a")), [p],
                                  in_dtype="f32",
                                  out_dtype=("f16" if last else "f32"),
                                  compute="f32", rows=rows, width=512)

        prog = TileProgram.program("p2_exp_f16", build, [x], [out], dtype="f16",
                                   notes="P2 Lowerer hook: legacy tile_exp_f16 chain")
        self.calls += 1
        return self._compile(prog)


def _selftest() -> int:
    """Fast local smoke (no GC; thorough comparisons live in the test file)."""
    rng = np.random.default_rng(0)
    ok = 0

    # 1) add_f32
    a = rng.standard_normal((4, 512)).astype("<f4")
    b = rng.standard_normal((4, 512)).astype("<f4")
    e = compile_tile_program(demo_add_f32(4))
    got = interpret_tile(e, {"a": a, "b": b})["y"]
    assert got == (a + b).tobytes(), "add_f32 mismatch"
    ok += 1

    # 2) exp f16 vs numpy float16 exp within f16 rounding (approx check only)
    N = 2048
    x = rng.standard_normal(N).astype("<f2")
    e = compile_tile_program(demo_exp_f16(N))
    got = np.frombuffer(interpret_tile(e, {"x": x})["y"], dtype="<f2")
    ref = np.exp(x.astype(np.float32)).astype("<f2")
    assert np.allclose(got.astype(np.float32), ref.astype(np.float32), atol=2e-2, rtol=1e-2), "exp mismatch"
    assert e.elf_bytes is not None and e.elf_bytes[:4] == b"\x7fELF"
    ok += 1

    # 3) relu
    x = rng.standard_normal(N).astype("<f2")
    e = compile_tile_program(demo_relu_f16(N))
    got = np.frombuffer(interpret_tile(e, {"x": x})["y"], dtype="<f2")
    assert got.tobytes() == np.maximum(x, np.float16(0)).tobytes(), "relu mismatch"
    ok += 1

    # 4) affine + clamp
    e = compile_tile_program(demo_affine_f16(N, scale=0.75, bias=-0.125, lo=-1.0, hi=1.0))
    got = np.frombuffer(interpret_tile(e, {"x": x})["y"], dtype="<f2")
    y32 = np.clip(x.astype(np.float32) * np.float32(0.75) + np.float32(-0.125),
                  np.float32(-1.0), np.float32(1.0)).astype("<f2")
    assert got.tobytes() == y32.tobytes(), "affine mismatch"
    ok += 1

    # 5) reduce smoke
    rows = 8
    x32 = rng.standard_normal((rows, 512)).astype("<f4")
    e = compile_tile_program(demo_reduce_mean_f32(rows))
    raw = interpret_tile(e, {"x": x32})["y"]
    assert len(raw) == rows * 4, "reduce output bytes mismatch"
    ok += 1

    # 6) alu_kernel explicit refusal
    try:
        compile_tile_program(demo_add_f32(1), loops_mode="alu_kernel")
    except TileGenError as exc:
        assert "alu_kernel" in str(exc)
    else:
        raise AssertionError("alu_kernel must be refused in sandbox")
    ok += 1

    print("xmnpu_tilegen selftest OK (%d checks, version %s)" % (ok, TILEGEN_VERSION))
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="P2.0/P2.1 TileProgram sandbox (kc-ir)")
    p.add_argument("--selftest", action="store_true", help="run local sandbox smoke")
    p.add_argument("--summary", action="store_true", help="print demo program summaries")
    args = p.parse_args(argv)
    if args.summary:
        for prog in (demo_add_f32(4), demo_relu_f16(2048), demo_affine_f16(2048, scale=0.5, bias=0.25),
                     demo_exp_f16(2048), demo_reduce_mean_f32(8)):
            e = compile_tile_program(prog)
            print(json.dumps(e.summary(), ensure_ascii=False))
        return 0
    if args.selftest or not (args.summary):
        return _selftest()
    return 0


if __name__ == "__main__":
    sys.exit(main())
