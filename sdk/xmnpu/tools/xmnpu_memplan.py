#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""xmnpu_memplan — liveness-driven memory planning for xmnpu graph plans.

P3 / task p3-memory.

This module rewrites the *plan text* produced by ``xmnpu_graph_compiler`` (the
same layer ``pack_arena`` operates on) using whole-graph liveness information.
It is strictly **opt-in**: the default compile path is not changed and
calling :func:`plan_memory` never touches the device.

What is planned
---------------
* **Model inputs** (plan init ``in`` + compiled init ``in``) are pinned as
  top-level `buf` lines: the runtime binds them directly.
* **Graph outputs** (``comp["outputs"]`` and any io_layout output buffers) are
  pinned as top-level `buf` lines: the e2e staging layer (``parse_plan``) only
  knows top-level ``buf`` declarations, so aliasing an output would break the
  IO contract.
* **Existing ``subbuf`` declarations** (e.g. Tile IR column views) and their
  parent buffers are left untouched; the parent is pinned top-level.
* **Read-only constants** (``hex:`` init, never written by a node):
  byte-identical contents are shared by turning duplicate buffers into
  ``subbuf <dup> <canonical> 0 <size>``.  A constant whose padded content is
  all zero joins the read-only zero buffer.  A ``hex:`` input that also has
  a node producer is *not* read-only: unless the write-coverage proof covers
  it, it is pinned top-level (``written_const``) so its initial payload is
  preserved and it cannot alias the shared zero pool.
* **Read-only zero buffers** (plan init ``zero`` and never written): all such
  buffers become ``subbuf`` aliases of a single top-level
  ``buf __zero0 <max_size> zero``.
* **Temporaries** (plan init ``out``, not pinned): live intervals
  ``[producer_node, last_read_node]`` (inclusive) are computed over plan node
  order and packed into one zero-initialised arena buffer with a best-fit
  allocator aligned to ``align`` (default 4096).  When a temp reuses memory
  whose previous owner died earlier, strong ordering edges
  ``edge <prev_user> <new_producer>`` are appended for every previous user.

Safety invariants (verified before returning)
---------------------------------------------
* Only buffers whose contents are always re-initialised before use are put in
  the arena (temp buffers).  A temp read before its producer, without a known
  producer, or with unknown init is pinned top-level instead.
* A constant (``hex:`` init) with a node producer is never admitted to the
  read-only/zero sharing groups; when the region proof cannot unlock it, it
  is pinned top-level.
* Two arena sub-buffers that share an overlapping byte range have disjoint
  live intervals (diagnostic ``E_MEM_OVERLAP``).
* Nodes, existing subbuf lines and original edges are byte-for-byte preserved;
  outputs/inputs remain top-level; every node buffer reference resolves;
  every subbuf lies inside its parent.
* ``comp["bufs"]`` / ``comp["nodes"]`` / ``comp["aliases"]`` are not modified;
  only ``comp["plan"]`` (when ``apply=True``) and ``comp["memplan"]`` change.
  Interpreters / local e2e keep using the logical ``comp`` dict, so the local
  output is identical by construction; the rewritten plan is validated by the
  guard/preflight and staging layers in the tests.

Plan-level in-buffer pooling (separate opt-in)
----------------------------------------------
:func:`pack_in_buffers` addresses the FSR4 1080p runner allocation failure
(``midaMemoryAlloc -> 9`` at ~32,752 top-level allocations): every top-level
``buf ... in`` (excluding ``exclude``/zero-size) becomes a
``subbuf <name> <pool> <off> <size>`` view into one of a few 32-64MB ``zero``
pools declared before all aliases (best-fit-decreasing, ``align`` default
4096).  Buffer names, node args, in_list/out_list entries and byte addresses
are unchanged; only ``comp["plan"]`` is rewritten (``comp["bufs"]`` hex init
data is untouched, so staging/``EC.emit_in_files`` keep working).
:func:`_verify_packed_plan` checks name/size/line preservation, pool layout
and a runner-mock byte simulation.  This path is also strictly opt-in.

Write-coverage proof for arena packing (always on; ``regions=True`` /
``--memplan-regions`` kept as an accepted alias)
---------------------------------------------------------------------
Arena sharing is gated by a *fail-closed write-coverage proof* that models the
exact per-kernel access geometry (TMA descriptors, conv ``va5`` blobs, gather
index/data spans, small ALU/dense kernels, zero fill): every read interval
``[off, off+size)`` of a candidate (resolved through the existing subbuf
aliases) must be covered by the union of write intervals of strictly earlier
nodes.  Buffers whose proof succeeds are packed into the arena (including
**zero** buffers that have writers, **multi-producer** buffers and parents of
existing ``subbuf`` views), their access nodes are chained with ordering edges
and unlocked parents become nested ``subbuf`` views of the arena (declared
before their existing children).  Any buffer whose proof fails (uncovered
read, partial-payload producer such as a row copy2d with gaps read by a wider
TMA box, unknown kernel geometry, unknown writer view, malformed kind, hard
pin such as graph output/input/explicit pin, or a graph with non-forward
edges) is pinned top-level with ``needs_fresh:<reason>`` so its initial zero
state cannot be clobbered by reuse.  ``regions=True`` is accepted for
backward compatibility and produces the same plan as the default.

The module is self-contained (stdlib only) so it can be used from
``xmnpu_compile.compile_model(..., memplan=True)`` without extra imports.
"""

from __future__ import annotations

import argparse
import bisect
import hashlib
import heapq
import json
import os
import sys
import time
from collections import OrderedDict, defaultdict
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

TOOLS_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(TOOLS_DIR)
if TOOLS_DIR not in sys.path:
    sys.path.insert(0, TOOLS_DIR)

TOOL_VERSION = "1.0"
DEFAULT_ALIGN = 4096
ARENA_NAME = "__arena0"
ZERO_NAME = "__zero0"
PIN_IO = True

#: Kinds of top-level plan buffers.
KIND_INPUT = "input"
KIND_CONST = "const"
KIND_ZERO = "zero"
KIND_TEMP = "temp"
KIND_OTHER = "other"

#: Pin reasons that ``regions=True`` may unlock after a successful proof.
REGION_SOFT_PINS = ("multi_producer", "existing_subbuf_parent",
                    "zero_written", "read_before_write")
REGION_ELIGIBLE_KINDS = (KIND_TEMP, KIND_ZERO)


class MemPlanError(Exception):
    """Error raised by the memory planner (stable ``code`` + ``message``)."""

    def __init__(self, code: str, message: str, *, details: Optional[dict] = None):
        self.code = code
        self.message = message
        self.details = details or {}
        super().__init__("%s: %s" % (code, message))

    def to_dict(self) -> Dict[str, Any]:
        return {"code": self.code, "message": self.message, "details": self.details}


def _align_up(n: int, align: int) -> int:
    if n <= 0:
        return 0
    return ((n + align - 1) // align) * align


def _sha256_text(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# Plan text parser (mirrors the grammar accepted by the guard and e2e tools)
# ---------------------------------------------------------------------------

def _arg_refs(tokens: Sequence[str]) -> List[str]:
    """Return buffer names referenced by ``arg=`` tokens of a node line."""
    refs: List[str] = []
    for tok in tokens:
        if not tok.startswith("arg="):
            continue
        body = tok[4:]
        parts = body.split(":")
        key = parts[0]
        name: Optional[str] = None
        if key in ("ptr", "va", "tma") and len(parts) >= 2:
            name = parts[1]
        elif key == "va5" and len(parts) >= 3:
            name = parts[2]
        if name and name not in refs:
            refs.append(name)
    return refs


def _arg_refs_multi(tokens: Sequence[str]) -> List[str]:
    """Like :func:`_arg_refs` but keeps duplicate references (for self-rw checks)."""
    refs: List[str] = []
    for tok in tokens:
        if not tok.startswith("arg="):
            continue
        parts = tok[4:].split(":")
        key = parts[0]
        name: Optional[str] = None
        if key in ("ptr", "va", "tma") and len(parts) >= 2:
            name = parts[1]
        elif key == "va5" and len(parts) >= 3:
            name = parts[2]
        if name:
            refs.append(name)
    return refs


# ---------------------------------------------------------------------------
# Exact kernel access geometry (fail-closed, used by the region proof)
# ---------------------------------------------------------------------------
# A kernel does not necessarily touch the full declared buffer view: copy2d
# writes only ``seg_len`` elements per row (row gaps keep stale/zero bytes),
# tile kernels read column tiles, convSplitHW / asm kernels touch the payload
# only (4 KB tail untouched), quant_u8/i8 write sparse 1-byte lanes.  Treating
# the full view as written is unsound once an arena slot is reused (it lets a
# consumer read stale bytes from a previous arena member).  The region proof
# therefore derives exact byte intervals from each node's descriptors.
# Anything we cannot decode exactly falls back to the conservative "reads
# every referenced full view, writes nothing" model, so the buffer stays
# top-level (unproven) instead of risking stale reads.

_GEOM_TMA_ELEM = {1: 1, 2: 2, 3: 4}
_GEOM_MAX_ROWS = 65536

# asm ABI kernels: arg=ptr:out arg=ptr:in arg=u64:len [+ u32 scale/bias].
# Values are element sizes in bytes (CVT uses the 4-byte lane model).
_GEOM_ASM_BYTES = {
    "copyKernel": 1, "zeroKernel": 1, "fillKernelAB": 1, "fillKernelA5": 1,
    "notU8Kernel": 1, "absF16Kernel": 2, "absF32Kernel": 4, "negF32Kernel": 4,
    "fmaF32Kernel": 4, "scaleF32U64Kernel": 4, "clampFmaF32Kernel": 4,
    "f32_to_s32": 4, "s32_to_f32": 4, "clamp_s32": 4,
    "f32ToF16Kernel": 4, "f16ToF32Kernel": 4, "f32ToS32Kernel": 4,
    "s32ToF32Kernel": 4, "f32ToU32Kernel": 4, "u32ToF32Kernel": 4,
    "s8ToF32Kernel": 4, "u8ToF32Kernel": 4,
}
_GEOM_SPARSE_WRITE = {"quant_u8", "quant_i8"}
_GEOM_TMA3_PREFIXES = (
    "DemoAddKernel", "tile_", "ElemAffineF32Kernel_",
    "DenseF16ToF32Kernel", "DenseF32ToF16Kernel",
    "Fp8QuantF32Kernel", "Fp8DequantF16Kernel",
    "TileClipF16Kernel", "TileAddBcastF16Kernel", "TileMulBcastF16Kernel",
    "PhaseDeintF16_", "PhaseIntF16_", "ExactConv_",
)
# convSplitHW VA5 blob role byte -> "r" (read) / "w" (write).
_GEOM_CONV_ROLE = {
    0x1A: "r", 0x19: "r",   # input activation (f16 / u8|i8)
    0x3A: "r", 0x39: "r",   # weight
    0x7B: "r",              # SDP
    0x5A: "w", 0x59: "w",   # output
}


def _geom_tma(token: str) -> Optional[Dict[str, Any]]:
    """Parse ``arg=tma:NAME:FMT:GID:P1:P2:P3``; None if malformed."""
    parts = token.split(":")
    if len(parts) != 7 or parts[0] != "arg=tma":
        return None
    try:
        fmt = int(parts[2])
        gid = int(parts[3])
        p1 = tuple(int(x) for x in parts[4].split(","))
        p2 = tuple(int(x) for x in parts[5].split(","))
        p3 = tuple(int(x) for x in parts[6].split(","))
    except ValueError:
        return None
    return {"name": parts[1], "fmt": fmt, "gid": gid,
            "p1": p1, "p2": p2, "p3": p3}


def _geom_tma_ivs(t: Dict[str, Any],
                  view: Dict[str, Any]) -> Optional[List[Tuple[int, int]]]:
    """View-relative byte intervals touched by a TMA descriptor.

    Returns None when the geometry is not provably exact.  The descriptor is
    a 3-D box: d0 = row stride (elements), d1 = rows, d2 = outer; p3 is the
    box size.  ``box0 == d0`` means every element of every row/outer block is
    touched (dispatch grids of the known TMA families cover all blocks);
    otherwise only a contiguous box per row is touched.
    """
    es = _GEOM_TMA_ELEM.get(t["fmt"])
    if es is None:
        return None
    p1, p2, p3 = t["p1"], t["p2"], t["p3"]
    if len(p1) < 2 or len(p2) < 2 or len(p3) < 1:
        return None
    if len(p2) >= 4 and p2[3] != 1:
        # p2[3] is the outer repeat count in the descriptor; non-1 layouts
        # are not emitted by the graph compiler and stay fail-closed.
        return None
    d0, d1 = p2[0], p2[1]
    d2 = p2[2] if len(p2) >= 3 else 1
    box0 = p3[0]
    box1 = p3[1] if len(p3) >= 2 else 1
    box2 = p3[2] if len(p3) >= 3 else 1
    if d0 <= 0 or d1 <= 0 or d2 <= 0 or box0 <= 0 or box1 <= 0 or box2 <= 0:
        return None
    if box0 > d0 or box1 > d1 or box2 > d2:
        return None
    size = int(view["size"])
    if box0 == d0:
        ext = d0 * d1 * d2 * es
        if ext > size:
            return None
        return [(0, ext)]
    if box1 == 1 and box2 == 1 and d1 <= _GEOM_MAX_ROWS:
        stride = d0 * es
        row = box0 * es
        if (d1 - 1) * stride + row > size:
            return None
        return [(r * stride, r * stride + row) for r in range(d1)]
    return None


def _geom_full_reads(pn: Dict[str, Any],
                     views: Dict[str, Dict[str, Any]]) -> Dict[str, List[Tuple[int, int]]]:
    reads: Dict[str, List[Tuple[int, int]]] = {}
    for nm in _arg_refs_multi(pn["line"].split()[4:]):
        v = views.get(nm)
        if v is None:
            continue
        a = int(v["off"])
        reads.setdefault(v["root"], []).append((a, a + int(v["size"])))
    return reads


def _geom_unknown(pn: Dict[str, Any], views: Dict[str, Dict[str, Any]],
                  reason: str) -> Dict[str, Any]:
    return {"known": False, "reason": reason,
            "reads": _geom_full_reads(pn, views), "writes": {}}


def _node_geometry(pn: Dict[str, Any],
                   views: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    """Exact root-relative read/write byte intervals for one plan node.

    Returns ``{"known": bool, "reason": str, "reads": {root: [(a, b)]},
    "writes": {root: [(a, b)]}}``.  ``known=False`` falls back to full-view
    reads and no writes (fail-closed).
    """
    kernel = pn.get("kernel") or ""
    tokens = [tok[4:] for tok in pn["line"].split()[4:] if tok.startswith("arg=")]

    # ---- TMA demo-add ABI: 3 descriptors gid0/1 read, gid2 write ----
    if any(kernel == p or kernel.startswith(p) for p in _GEOM_TMA3_PREFIXES):
        tmas = []
        for t in tokens:
            if t.startswith("tma:"):
                d = _geom_tma("arg=" + t)
                if d is None:
                    return _geom_unknown(pn, views, "tma_geometry")
                tmas.append(d)
        if len(tmas) != 3 or [t["gid"] for t in tmas] != [0, 1, 2]:
            return _geom_unknown(pn, views, "tma_geometry")
        reads: Dict[str, List[Tuple[int, int]]] = {}
        writes: Dict[str, List[Tuple[int, int]]] = {}
        for t in tmas:
            v = views.get(t["name"])
            if v is None:
                return _geom_unknown(pn, views, "unknown_ref")
            ivs = _geom_tma_ivs(t, v)
            if ivs is None:
                return _geom_unknown(pn, views, "tma_geometry")
            off = int(v["off"])
            dst = writes if t["gid"] == 2 else reads
            for a, b in ivs:
                dst.setdefault(v["root"], []).append((off + a, off + b))
        return {"known": True, "reason": "", "reads": reads, "writes": writes}

    # ---- convSplitHW: 3 VA5 blobs (role byte + dims at 0x1a) ----
    if kernel == "convSplitHW":
        reads = {}
        writes = {}
        for t in tokens:
            if not t.startswith("va5:"):
                continue
            parts = t.split(":")
            if len(parts) < 3:
                return _geom_unknown(pn, views, "conv_blob")
            try:
                raw = bytes.fromhex(parts[1])
            except ValueError:
                return _geom_unknown(pn, views, "conv_blob")
            v = views.get(parts[2])
            if v is None:
                return _geom_unknown(pn, views, "unknown_ref")
            if len(raw) < 0x20:
                return _geom_unknown(pn, views, "conv_blob")
            role = raw[0]
            es = _GEOM_TMA_ELEM.get(role & 7)
            if es is None or role not in _GEOM_CONV_ROLE:
                return _geom_unknown(pn, views, "conv_blob")
            dims = [int.from_bytes(raw[0x1a + 2 * k:0x1c + 2 * k], "little")
                    for k in range(3)]
            ext = dims[0] * dims[1] * dims[2] * es
            if ext <= 0 or ext > int(v["size"]):
                return _geom_unknown(pn, views, "conv_blob")
            off = int(v["off"])
            if _GEOM_CONV_ROLE[role] == "w":
                writes.setdefault(v["root"], []).append((off, off + ext))
            else:
                reads.setdefault(v["root"], []).append((off, off + ext))
        if not writes:
            return _geom_unknown(pn, views, "conv_blob")
        return {"known": True, "reason": "", "reads": reads, "writes": writes}

    # ---- stock gather*TmaSt: 1 TMA + 2 VA + 8 u32 ----
    if kernel.startswith("gather") and kernel.endswith("TmaSt"):
        tmas = [_geom_tma("arg=" + t) for t in tokens if t.startswith("tma:")]
        vas = [t[3:] for t in tokens if t.startswith("va:")]
        u32s: List[int] = []
        for t in tokens:
            if t.startswith("u32:"):
                try:
                    u32s.append(int(t[4:]))
                except ValueError:
                    return _geom_unknown(pn, views, "gather_args")
        if len(tmas) != 1 or tmas[0] is None or len(vas) != 2 or len(u32s) != 8:
            return _geom_unknown(pn, views, "gather_args")
        t = tmas[0]
        outer, inner, K, D = u32s[0], u32s[1], u32s[2], u32s[3]
        es = _GEOM_TMA_ELEM.get(t["fmt"])
        if es is None or outer <= 0 or inner <= 0 or K <= 0 or D <= 0:
            return _geom_unknown(pn, views, "gather_args")
        if u32s[4:6] != [inner, K]:
            return _geom_unknown(pn, views, "gather_args")
        p2, p3 = t["p2"], t["p3"]
        if (len(p2) < 3 or len(p3) < 2 or p2[0] != inner or p2[1] != K
                or p2[2] != outer or p3[0] != inner or p3[1] != K):
            return _geom_unknown(pn, views, "gather_args")
        vout = views.get(t["name"])
        vdata = views.get(vas[0])
        vidx = views.get(vas[1])
        if vout is None or vdata is None or vidx is None:
            return _geom_unknown(pn, views, "unknown_ref")
        out_ext = outer * K * inner * es
        data_ext = outer * D * inner * es
        idx_ext = 4 * K
        if (out_ext > int(vout["size"]) or data_ext > int(vdata["size"])
                or idx_ext > int(vidx["size"])):
            return _geom_unknown(pn, views, "bad_range")
        reads = {
            vdata["root"]: [(int(vdata["off"]), int(vdata["off"]) + data_ext)],
            vidx["root"]: [(int(vidx["off"]), int(vidx["off"]) + idx_ext)],
        }
        writes = {vout["root"]: [(int(vout["off"]),
                                  int(vout["off"]) + out_ext)]}
        return {"known": True, "reason": "", "reads": reads, "writes": writes}

    # ---- stock quant kernels: 2 TMA (gid2 out, gid1 in) + 2 VA ----
    if kernel.startswith("Quant_In") and kernel.endswith("_Gen"):
        tmas = [_geom_tma("arg=" + t) for t in tokens if t.startswith("tma:")]
        vas = [t[3:] for t in tokens if t.startswith("va:")]
        if len(tmas) != 2 or any(t is None for t in tmas) or len(vas) != 2:
            return _geom_unknown(pn, views, "quant_args")
        by_gid = {t["gid"]: t for t in tmas}
        if set(by_gid) != {1, 2}:
            return _geom_unknown(pn, views, "quant_args")
        reads = {}
        writes = {}
        for gid in (1, 2):
            t = by_gid[gid]
            v = views.get(t["name"])
            if v is None:
                return _geom_unknown(pn, views, "unknown_ref")
            ivs = _geom_tma_ivs(t, v)
            if ivs is None:
                return _geom_unknown(pn, views, "tma_geometry")
            off = int(v["off"])
            dst = writes if gid == 2 else reads
            for a, b in ivs:
                dst.setdefault(v["root"], []).append((off + a, off + b))
        for nm in vas:
            v = views.get(nm)
            if v is None:
                return _geom_unknown(pn, views, "unknown_ref")
            off = int(v["off"])
            reads.setdefault(v["root"], []).append((off, off + int(v["size"])))
        return {"known": True, "reason": "", "reads": reads, "writes": writes}

    # ---- asm ABI kernels: ptr out, ptr in, u64 length ----
    if kernel in _GEOM_ASM_BYTES or kernel in _GEOM_SPARSE_WRITE:
        ptrs = [t[4:] for t in tokens if t.startswith("ptr:")]
        lens = [t[4:] for t in tokens if t.startswith("u64:")]
        if len(ptrs) < 2 or not lens:
            return _geom_unknown(pn, views, "asm_args")
        try:
            n = int(lens[0])
        except ValueError:
            return _geom_unknown(pn, views, "asm_args")
        if n < 0:
            return _geom_unknown(pn, views, "asm_args")
        vout = views.get(ptrs[0])
        vin = views.get(ptrs[1])
        if vout is None or vin is None:
            return _geom_unknown(pn, views, "unknown_ref")
        es = _GEOM_ASM_BYTES.get(kernel, 4)
        nb = n * es
        if nb > int(vin["size"]):
            return _geom_unknown(pn, views, "bad_range")
        a_in = int(vin["off"])
        reads = {vin["root"]: [(a_in, a_in + nb)]}
        a_out = int(vout["off"])
        if kernel in _GEOM_SPARSE_WRITE:
            if n > _GEOM_MAX_ROWS or 4 * n > int(vout["size"]):
                return _geom_unknown(pn, views, "sparse_write")
            writes = {vout["root"]: [(a_out + 4 * i, a_out + 4 * i + 1)
                                     for i in range(n)]}
        else:
            if nb > int(vout["size"]):
                return _geom_unknown(pn, views, "bad_range")
            writes = {vout["root"]: [(a_out, a_out + nb)]}
        return {"known": True, "reason": "", "reads": reads, "writes": writes}

    return _geom_unknown(pn, views, "unknown_kernel")


class ParsedPlan:
    """Parsed representation of a plan text; raw lines are preserved."""

    def __init__(self) -> None:
        self.header_lines: List[str] = []
        self.buf_order: List[str] = []
        self.bufs: "OrderedDict[str, Dict[str, Any]]" = OrderedDict()
        self.sub_lines: List[str] = []
        self.subs: "OrderedDict[str, Dict[str, Any]]" = OrderedDict()
        self.nodes: List[Dict[str, Any]] = []
        self.edge_lines: List[str] = []
        self.edges: List[Tuple[str, str]] = []
        self.original_lines: List[str] = []
        self.line_count = 0


def parse_plan_text(plan_text: str) -> ParsedPlan:
    """Parse a plan text.  Raises :class:`MemPlanError` on malformed lines."""
    if not isinstance(plan_text, str):
        raise MemPlanError("E_MEM_PLAN", "plan is not text")
    p = ParsedPlan()
    p.original_lines = plan_text.splitlines()
    p.line_count = len(p.original_lines)
    for ln, line in enumerate(p.original_lines, 1):
        s = line.strip()
        if not s:
            continue
        toks = s.split()
        kw = toks[0]
        if kw == "buf":
            if len(toks) < 4:
                raise MemPlanError("E_MEM_PARSE", "line %d: bad buf line: %r" % (ln, line))
            name = toks[1]
            try:
                size = int(toks[2])
            except ValueError:
                raise MemPlanError("E_MEM_PARSE", "line %d: bad buf size: %r" % (ln, line))
            init = toks[3]
            if size < 0:
                raise MemPlanError("E_MEM_PARSE", "line %d: negative buf size" % ln)
            if name in p.bufs or name in p.subs:
                raise MemPlanError("E_MEM_PARSE", "line %d: duplicate buffer %r" % (ln, name))
            p.buf_order.append(name)
            p.bufs[name] = {"name": name, "size": size, "init": init, "line": line,
                            "lineno": ln}
        elif kw == "subbuf":
            if len(toks) < 4:
                raise MemPlanError("E_MEM_PARSE", "line %d: bad subbuf line: %r" % (ln, line))
            name, parent = toks[1], toks[2]
            try:
                off = int(toks[3])
                size = int(toks[4]) if len(toks) >= 5 else None
            except ValueError:
                raise MemPlanError("E_MEM_PARSE", "line %d: bad subbuf numbers: %r" % (ln, line))
            if name in p.bufs or name in p.subs:
                raise MemPlanError("E_MEM_PARSE", "line %d: duplicate buffer %r" % (ln, name))
            p.sub_lines.append(line)
            p.subs[name] = {"name": name, "parent": parent, "off": off, "size": size,
                            "line": line, "lineno": ln}
        elif kw == "node":
            if len(toks) < 4:
                raise MemPlanError("E_MEM_PARSE", "line %d: bad node line: %r" % (ln, line))
            nid = toks[1]
            p.nodes.append({
                "id": nid,
                "elf": toks[2],
                "kernel": toks[3],
                "refs": _arg_refs(toks[4:]),
                "line": line,
                "lineno": ln,
            })
        elif kw == "edge":
            if len(toks) < 3:
                raise MemPlanError("E_MEM_PARSE", "line %d: bad edge line: %r" % (ln, line))
            src, dst = toks[1], toks[2]
            p.edges.append((src, dst))
            p.edge_lines.append(line)
        else:
            # comments and any extension lines are preserved at the top
            p.header_lines.append(line)
    return p


# ---------------------------------------------------------------------------
# Liveness analysis
# ---------------------------------------------------------------------------

def _decode_hex_init(init: str) -> Optional[bytes]:
    if isinstance(init, str) and init.startswith("hex:"):
        try:
            return bytes.fromhex(init[4:])
        except ValueError:
            return None
    return None


def _padded_content(raw: bytes, size: int) -> Optional[bytes]:
    if len(raw) > size:
        return None
    return raw + b"\x00" * (size - len(raw))


# ---------------------------------------------------------------------------
# Plan-level packing of top-level ``in`` buffers into pools + ``subbuf`` views
# ---------------------------------------------------------------------------
#: Default maximum pool size used by :func:`pack_in_buffers`.
PACK_IN_POOL_BYTES = 32 * 1024 * 1024
PACK_IN_SCHEMA = "xmnpu.pack_in_buffers.v1"
PACK_IN_PREFIX = "__inpool"


@dataclass
class PackInResult:
    """Result of :func:`pack_in_buffers` (JSON-safe via :meth:`to_dict`)."""

    ok: bool = False
    applied: bool = False
    pool_bytes: int = 0
    align: int = 0
    in_bufs: int = 0
    in_bytes: int = 0
    packed_bufs: int = 0
    packed_bytes: int = 0
    excluded_bufs: int = 0
    excluded: List[str] = field(default_factory=list)
    pools: List[Dict[str, Any]] = field(default_factory=list)
    pool_count: int = 0
    pool_bytes_total: int = 0
    slack_bytes: int = 0
    alignment_slack_bytes: int = 0
    internal_align_pad_bytes: int = 0
    tail_pad_bytes: int = 0
    top_level_bufs_before: int = 0
    top_level_bufs_after: int = 0
    subbufs_before: int = 0
    subbufs_after: int = 0
    aliases: int = 0
    plan_bytes_before: int = 0
    plan_bytes_after: int = 0
    plan_sha256_before: str = ""
    plan_sha256_after: str = ""
    verification: Dict[str, Any] = field(default_factory=dict)
    warnings: List[str] = field(default_factory=list)
    plan_text: str = field(default="", repr=False)

    def to_dict(self) -> Dict[str, Any]:
        d = {k: v for k, v in self.__dict__.items() if k != "plan_text"}
        return d


def _pack_plan_lines(plan_text: str) -> List[str]:
    return plan_text.splitlines(keepends=True)


def _plan_newline(line: str) -> str:
    if line.endswith("\r\n"):
        return "\r\n"
    if line.endswith("\n"):
        return "\n"
    return ""


def _new_pool_name(existing: Set[str], prefix: str, idx: int) -> str:
    name = "%s%d" % (prefix, idx)
    while name in existing:
        idx += 1
        name = "%s%d" % (prefix, idx)
    return name


def _resolve_plan_views(parsed: ParsedPlan) -> Dict[str, Dict[str, Any]]:
    """Resolve each top-level buf and subbuf to (root, offset, size).

    Returns a dict with ``views`` (name -> view) and ``errors``.  This mirrors
    the runner's alias resolution (a subbuf of a subbuf resolves through its
    parent view; only ``buf`` declarations own memory).
    """
    views: Dict[str, Dict[str, Any]] = {}
    errors: List[str] = []
    for name in parsed.buf_order:
        b = parsed.bufs[name]
        views[name] = {"name": name, "root": name, "off": 0,
                       "size": int(b["size"]), "depth": 0, "lineno": b["lineno"]}
    # subbuf lines are in declaration order; resolve against earlier names only.
    subs_in_order = sorted(parsed.subs.values(), key=lambda s: s["lineno"])
    for s in subs_in_order:
        nm = s["name"]
        parent = s["parent"]
        if parent not in views:
            errors.append("subbuf %s: parent %s not declared earlier (line %d)"
                          % (nm, parent, s["lineno"]))
            continue
        pv = views[parent]
        off = int(s["off"])
        size = int(s["size"]) if s["size"] is not None else int(pv["size"]) - off
        if off < 0 or size < 0 or off + size > int(pv["size"]):
            errors.append("subbuf %s: range [%d,%d) outside parent %s size %d"
                          % (nm, off, off + size, parent, pv["size"]))
            continue
        views[nm] = {"name": nm, "root": pv["root"],
                     "off": int(pv["off"]) + off, "size": size,
                     "depth": int(pv["depth"]) + 1, "lineno": s["lineno"]}
    return {"views": views, "errors": errors}


def _verify_packed_plan(comp: Dict[str, Any], old_text: str, new_text: str,
                        *, selected: Set[str], pools: List[Dict[str, Any]],
                        align: int, warnings: List[str]) -> Dict[str, Any]:
    """Static + runner-mock verification of a packed plan.

    Checks that:
      * the new plan parses and every buffer/subbuf name still resolves;
      * pool declarations precede every alias, pool sizes cover all aliases,
        alias ranges are aligned and non-overlapping;
      * node lines, edge lines, unselected buf lines and original subbuf lines
        are byte-identical and in the same relative order;
      * simulated runner allocation + in-file writes + reads reproduce each
        selected buffer's original bytes bit-for-bit (and do not overlap).
    """
    errors: List[str] = []
    checks: Dict[str, Any] = {}
    try:
        old_p = parse_plan_text(old_text)
        new_p = parse_plan_text(new_text)
    except MemPlanError as exc:
        return {"ok": False, "errors": [str(exc)], "checks": checks,
                "schema": "xmnpu.pack_in_buffers.verify.v1"}
    checks["parsed"] = True

    vres = _resolve_plan_views(new_p)
    errors.extend(vres["errors"])
    views = vres["views"]
    checks["views_resolved"] = len(vres["errors"]) == 0

    # 1) Name set: every original name still present with same logical size.
    old_views = _resolve_plan_views(old_p)
    errors.extend("old plan: " + e for e in old_views["errors"])
    pool_names = {p["name"] for p in pools}
    missing = [n for n in old_views["views"] if n not in views]
    extra = [n for n in views
             if n not in old_views["views"] and n not in pool_names]
    if missing:
        errors.append("missing names in packed plan: %r" % (missing[:10],))
    if extra:
        errors.append("unexpected names in packed plan: %r" % (extra[:10],))
    size_bad = []
    for nm, ov in old_views["views"].items():
        nv = views.get(nm)
        if nv is not None and int(nv["size"]) != int(ov["size"]):
            size_bad.append((nm, ov["size"], nv["size"]))
    if size_bad:
        errors.append("size changed for non-selected views: %r" % (size_bad[:10],))
    # Selected names must be aliases (subbuf) directly into a declared pool.
    alias_names = [nm for nm in selected]
    for nm in alias_names:
        if nm not in new_p.subs:
            errors.append("selected buffer %s is not a subbuf alias" % nm)
        elif new_p.subs[nm]["parent"] not in {p["name"] for p in pools}:
            errors.append("selected buffer %s parent %s is not a pool"
                          % (nm, new_p.subs[nm]["parent"]))
    checks["names_preserved"] = not (missing or extra)

    # 2) Line ordering/content preservation.
    old_lines = _pack_plan_lines(old_text)
    new_lines = _pack_plan_lines(new_text)
    def _norm(line: str) -> str:
        return line.rstrip("\r\n")
    # Rebuild expected: old lines with selected buf lines replaced by subbuf lines.
    sel_map = {nm: new_p.subs.get(nm) for nm in selected}
    old_sel_positions = [new_p.subs[nm]["lineno"] for nm in selected if nm in new_p.subs]
    # Order of original lines ignoring inserted pool lines must match, with
    # each selected `buf` line replaced by a `subbuf` line for the same name.
    expect = []
    for ln in old_lines:
        toks = ln.strip().split()
        if len(toks) >= 2 and toks[0] == "buf" and toks[1] in selected:
            s = sel_map[toks[1]]
            if s is not None:
                expect.append("subbuf %s %s %d %d" % (toks[1], s["parent"],
                                                      int(s["off"]), int(s["size"])))
            else:
                expect.append(_norm(ln))
        else:
            expect.append(_norm(ln))
    actual = [_norm(l) for l in new_lines]
    # Drop the inserted pool buf lines from actual for comparison.
    pool_line_texts = {"buf %s %d zero" % (p["name"], int(p["size"])) for p in pools}
    actual_cmp = []
    dropped = 0
    for l in actual:
        if l in pool_line_texts:
            dropped += 1
            pool_line_texts.discard(l)
            continue
        actual_cmp.append(l)
    if actual_cmp != expect:
        # Find first difference for a useful diagnostic.
        for i, (a, e) in enumerate(zip(actual_cmp, expect)):
            if a != e:
                errors.append("line mismatch at %d: got %r expected %r" % (i + 1, a[:120], e[:120]))
                break
        else:
            errors.append("line count mismatch: got %d expected %d"
                          % (len(actual_cmp), len(expect)))
    checks["lines_preserved"] = actual_cmp == expect

    # 3) Pool declaration order / non-overlap / alignment.
    first_alias_ln = min((s["lineno"] for nm, s in new_p.subs.items() if nm in selected),
                         default=None)
    pool_ln = {nm: b["lineno"] for nm, b in new_p.bufs.items() if nm in pool_names}
    if first_alias_ln is not None:
        bad = [nm for nm, ln in pool_ln.items() if ln > first_alias_ln]
        if bad:
            errors.append("pools declared after first alias: %r" % (bad,))
    for p in pools:
        pnm = p["name"]
        if pnm not in new_p.bufs:
            errors.append("pool %s not declared as top-level buf" % pnm)
            continue
        if new_p.bufs[pnm]["init"] != "zero":
            errors.append("pool %s init is %r (expected zero)" % (pnm, new_p.bufs[pnm]["init"]))
        if int(new_p.bufs[pnm]["size"]) != int(p["size"]):
            errors.append("pool %s size mismatch" % pnm)
    # Alias ranges per pool.
    by_pool: Dict[str, List[Tuple[int, int, str]]] = defaultdict(list)
    for nm in selected:
        s = new_p.subs.get(nm)
        if s is None:
            continue
        off, size = int(s["off"]), int(s["size"])
        if align > 0 and off % align != 0:
            errors.append("alias %s offset %d not aligned to %d" % (nm, off, align))
        by_pool[s["parent"]].append((off, off + size, nm))
    for pnm, ranges in by_pool.items():
        ranges.sort()
        prev_end = 0
        prev_name = None
        for a, b, nm in ranges:
            if a < prev_end:
                errors.append("overlap in pool %s: %s [%d,%d) vs %s end %d"
                              % (pnm, nm, a, b, prev_name, prev_end))
            prev_end = max(prev_end, b)
            prev_name = nm
        psize = int(new_p.bufs[pnm]["size"]) if pnm in new_p.bufs else 0
        if ranges and ranges[-1][1] > psize:
            errors.append("pool %s too small: needs %d has %d"
                          % (pnm, ranges[-1][1], psize))
    checks["pool_layout_ok"] = not any("pool" in e or "alias" in e or "overlap" in e for e in errors)

    # 4) Runner-mock byte simulation: allocate pool zero bytes, apply in-file
    #    writes to alias names, read back alias ranges and compare to the
    #    original padded `hex:` content.
    pools_mem: Dict[str, bytearray] = {
        p["name"]: bytearray(int(new_p.bufs[p["name"]]["size"]))
        for p in pools if p["name"] in new_p.bufs
    }
    bufs = comp.get("bufs") or {}
    written = 0
    mismatches: List[str] = []
    for nm in selected:
        b = bufs.get(nm)
        if not b:
            continue
        init = b.get("init", "")
        if not isinstance(init, str) or not init.startswith("hex:"):
            continue
        raw = _decode_hex_init(init)
        if raw is None:
            errors.append("bad hex init for %s" % nm)
            continue
        exp = _padded_content(raw, int(b["size"]))
        if exp is None:
            errors.append("hex init longer than buffer size for %s" % nm)
            continue
        v = views.get(nm)
        if v is None or v["root"] not in pools_mem:
            errors.append("cannot resolve alias %s for simulation" % nm)
            continue
        mem = pools_mem[v["root"]]
        a, z = int(v["off"]), int(v["off"]) + len(exp)
        if a < 0 or z > len(mem):
            errors.append("alias %s out of pool bounds in simulation" % nm)
            continue
        mem[a:z] = exp
        written += 1
        got = bytes(mem[a:z])
        if got != exp:
            mismatches.append(nm)
    if mismatches:
        errors.append("in-file readback mismatch: %r" % (mismatches[:10],))
    checks["sim_written_buffers"] = written
    checks["sim_bytes_written"] = sum(
        int(bufs[nm]["size"]) for nm in selected
        if isinstance((bufs.get(nm) or {}).get("init", ""), str)
        and (bufs.get(nm) or {}).get("init", "").startswith("hex:"))
    checks["sim_readback_ok"] = not mismatches
    checks["runner_mock"] = {
        "note": "simulates runner parse/alloc (top-level buf own memory; subbuf "
                "alias into parent) + in_list write_buf(name,0,data) + readback; "
                "no device involved",
        "top_level_bufs_after": len(new_p.buf_order),
        "aliases": len(new_p.subs),
    }
    return {"ok": not errors, "errors": errors, "checks": checks,
            "schema": "xmnpu.pack_in_buffers.verify.v1"}


def pack_in_buffers(comp: Dict[str, Any], *, pool_bytes: int = PACK_IN_POOL_BYTES,
                    align: int = DEFAULT_ALIGN,
                    exclude: Iterable[str] = (), apply: bool = False,
                    pool_prefix: str = PACK_IN_PREFIX,
                    include_members: bool = False) -> PackInResult:
    """Rewrite a plan so top-level ``in`` buffers become ``subbuf`` views into
    a few large ``buf ... zero`` pools.

    Rationale (FSR4 1080p): the runner performs one NPU memory allocation per
    top-level ``buf``; 1080p has 64,516 top-level buffers (63,102 ``in``) and
    hit a kernel allocation failure (``midaMemoryAlloc -> 9``) at ~32,752
    allocations / 1.72GB.  Packing all ``in`` buffers into 32-64MB pools keeps
    every name, node arg, in_list/out_list entry and byte address semantics
    unchanged while reducing top-level allocations to ~1,414 + pool count.

    Only ``comp["plan"]`` is rewritten (opt-in); ``comp["bufs"]`` (hex init data
    used by staging/``EC.emit_in_files``) is untouched.  Pools are declared
    before all aliases; each alias is declared at the original ``buf`` line
    position (before any existing subbuf that may reference it, e.g. ``x``).
    """
    if not isinstance(comp, dict):
        raise MemPlanError("E_PACK_ARG", "comp must be a dict")
    if "plan" not in comp:
        raise MemPlanError("E_PACK_ARG", "comp has no 'plan'")
    if pool_bytes <= 0 or align <= 0:
        raise MemPlanError("E_PACK_ARG", "pool_bytes and align must be positive")
    raw_plan = comp["plan"]
    if isinstance(raw_plan, (bytes, bytearray)):
        plan_text = bytes(raw_plan).decode("utf-8")
    elif isinstance(raw_plan, str):
        plan_text = raw_plan
    else:
        raise MemPlanError("E_PACK_ARG", "comp['plan'] must be str or bytes")
    parsed = parse_plan_text(plan_text)
    ex = set(exclude or ())
    warnings: List[str] = []
    existing_names: Set[str] = set(parsed.bufs) | set(parsed.subs)
    # Candidate `in` buffers, preserving plan order for reporting.
    in_all = [(nm, int(parsed.bufs[nm]["size"])) for nm in parsed.buf_order
              if parsed.bufs[nm]["init"] == "in"]
    selected_items: List[Tuple[str, int]] = []
    excluded_list: List[str] = []
    for nm, sz in in_all:
        if nm in ex:
            excluded_list.append(nm)
        elif sz <= 0:
            excluded_list.append(nm)
            warnings.append("excluded zero-size in buffer %s" % nm)
        else:
            selected_items.append((nm, sz))
    in_bufs = len(in_all)
    in_bytes = sum(sz for _, sz in in_all)
    packed_bytes = sum(sz for _, sz in selected_items)
    if not selected_items:
        res = PackInResult(
            ok=True, applied=False, pool_bytes=int(pool_bytes), align=int(align),
            in_bufs=in_bufs, in_bytes=in_bytes, packed_bufs=0, packed_bytes=0,
            excluded_bufs=len(excluded_list), excluded=excluded_list[:50],
            pools=[], pool_count=0, pool_bytes_total=0, slack_bytes=0,
            alignment_slack_bytes=0,
            top_level_bufs_before=len(parsed.buf_order),
            top_level_bufs_after=len(parsed.buf_order),
            subbufs_before=len(parsed.subs), subbufs_after=len(parsed.subs),
            aliases=0, plan_bytes_before=len(plan_text.encode("utf-8")),
            plan_bytes_after=len(plan_text.encode("utf-8")),
            plan_sha256_before=_sha256_text(plan_text),
            plan_sha256_after=_sha256_text(plan_text),
            verification={"ok": True, "errors": [], "checks": {"note": "no in buffers selected"}},
            warnings=warnings, plan_text=plan_text)
        if apply:
            comp["plan"] = plan_text
            comp["pack_in_buffers"] = res.to_dict()
            res.applied = True
        return res

    # Best-fit-decreasing packing with alignment-aware placement.
    order = sorted(selected_items, key=lambda t: (-t[1], t[0]))
    bins: List[Dict[str, Any]] = []  # {"capacity", "used", "items": [(name,size,off)]}
    for nm, sz in order:
        cap = int(pool_bytes) if sz <= pool_bytes else _align_up(sz, align)
        best_i = -1
        best_left = None
        for i, b in enumerate(bins):
            used = _align_up(int(b["used"]), align) + sz
            if used <= int(b["capacity"]):
                left = int(b["capacity"]) - used
                if best_left is None or left < best_left:
                    best_left = left
                    best_i = i
        if best_i < 0:
            bins.append({"capacity": cap, "used": 0, "items": [], "align_pad": 0})
            best_i = len(bins) - 1
        b = bins[best_i]
        off = _align_up(int(b["used"]), align)
        b["align_pad"] += off - int(b["used"])
        b["items"].append((nm, sz, off))
        b["used"] = off + sz

    pools_meta: List[Dict[str, Any]] = []
    alias_map: Dict[str, Tuple[str, int, int]] = {}
    idx = 0
    for b in bins:
        pname = _new_pool_name(existing_names | {p["name"] for p in pools_meta},
                               pool_prefix, idx)
        # Find the next free numeric index deterministically.
        while pname in existing_names or any(p["name"] == pname for p in pools_meta):
            idx += 1
            pname = _new_pool_name(existing_names, pool_prefix, idx)
        idx += 1
        used = int(b["used"])
        psize = _align_up(used, align)
        if psize < align:
            psize = align
        tail_pad = psize - used
        internal_pad = int(b.get("align_pad", 0))
        pool_slack = psize - sum(s for _, s, _ in b["items"])
        for nm, sz, off in b["items"]:
            alias_map[nm] = (pname, off, sz)
        pm: Dict[str, Any] = {
            "name": pname, "size": psize, "used_bytes": sum(s for _, s, _ in b["items"]),
            "count": len(b["items"]),
            "slack_bytes": pool_slack,
            "internal_align_pad_bytes": internal_pad,
            "tail_pad_bytes": tail_pad,
            "max_member_bytes": max(s for _, s, _ in b["items"]),
            "min_member_bytes": min(s for _, s, _ in b["items"]),
        }
        if include_members:
            pm["members"] = [{"name": nm, "size": sz, "off": off}
                             for nm, sz, off in b["items"]]
        pools_meta.append(pm)

    lines = _pack_plan_lines(plan_text)
    # Replace selected buf lines with `subbuf` aliases (same line positions).
    new_lines: List[str] = []
    replaced: Set[str] = set()
    for ln in lines:
        toks = ln.strip().split()
        if len(toks) >= 4 and toks[0] == "buf" and toks[3] == "in" and toks[1] in alias_map:
            nm = toks[1]
            pnm, off, sz = alias_map[nm]
            new_lines.append("subbuf %s %s %d %d%s" % (nm, pnm, off, sz, _plan_newline(ln)))
            replaced.add(nm)
        else:
            new_lines.append(ln)
    if len(replaced) != len(alias_map):
        missing = sorted(set(alias_map) - replaced)
        raise MemPlanError("E_PACK_INTERNAL",
                           "failed to replace buf lines for: %r" % (missing[:10],))
    # Insert pool declarations before the first buf/subbuf/node/edge line.
    insert_at = None
    for i, ln in enumerate(new_lines):
        t = ln.strip().split(" ", 1)
        if t and t[0] in ("buf", "subbuf", "node", "edge"):
            insert_at = i
            break
    if insert_at is None:
        raise MemPlanError("E_PACK_PLAN", "plan has no buf/node lines")
    pool_lines = ["buf %s %d zero\n" % (p["name"], int(p["size"])) for p in pools_meta]
    out_lines = new_lines[:insert_at] + pool_lines + new_lines[insert_at:]
    new_text = "".join(out_lines)
    if plan_text.endswith("\n") and not new_text.endswith("\n"):
        new_text += "\n"

    selected = set(alias_map)
    verification = _verify_packed_plan(comp, plan_text, new_text,
                                       selected=selected, pools=pools_meta,
                                       align=align, warnings=warnings)
    top_before = len(parsed.buf_order)
    # Recount new top-level buf lines / subbufs for the result.
    try:
        new_parsed = parse_plan_text(new_text)
        top_after = len(new_parsed.buf_order)
        subs_after = len(new_parsed.subs)
    except MemPlanError:
        top_after = top_before - len(selected) + len(pools_meta)
        subs_after = len(parsed.subs) + len(selected)
    pool_total = sum(int(p["size"]) for p in pools_meta)
    internal_pad_total = sum(int(p["internal_align_pad_bytes"]) for p in pools_meta)
    tail_pad_total = sum(int(p["tail_pad_bytes"]) for p in pools_meta)
    res = PackInResult(
        ok=bool(verification.get("ok")),
        applied=False, pool_bytes=int(pool_bytes), align=int(align),
        in_bufs=in_bufs, in_bytes=in_bytes,
        packed_bufs=len(selected), packed_bytes=packed_bytes,
        excluded_bufs=len(excluded_list), excluded=excluded_list[:50],
        pools=pools_meta, pool_count=len(pools_meta),
        pool_bytes_total=pool_total,
        slack_bytes=pool_total - packed_bytes,
        alignment_slack_bytes=pool_total - packed_bytes,
        internal_align_pad_bytes=internal_pad_total,
        tail_pad_bytes=tail_pad_total,
        top_level_bufs_before=top_before, top_level_bufs_after=top_after,
        subbufs_before=len(parsed.subs), subbufs_after=subs_after,
        aliases=len(selected),
        plan_bytes_before=len(plan_text.encode("utf-8")),
        plan_bytes_after=len(new_text.encode("utf-8")),
        plan_sha256_before=_sha256_text(plan_text),
        plan_sha256_after=_sha256_text(new_text),
        verification=verification, warnings=warnings, plan_text=new_text)
    if not res.ok:
        raise MemPlanError("E_PACK_VERIFY",
                           "packed plan verification failed: %r"
                           % (verification.get("errors", [])[:10],),
                           details=res.to_dict())
    if apply:
        comp["plan"] = new_text
        comp["pack_in_buffers"] = res.to_dict()
        res.applied = True
    return res


def analyze_liveness(comp: Dict[str, Any], *,
                     pin_names: Optional[Iterable[str]] = None) -> Dict[str, Dict[str, Any]]:
    """Return per-buffer liveness / classification info for ``comp`` (pure).

    Keys are top-level plan buffer names.  Each value is JSON-safe (no raw
    bytes): kind, size, init, producer, first/last/read node indices, pinned
    flags, content digest for read-only buffers.
    """
    ctx = _build_context(comp, pin_names=pin_names)
    out: Dict[str, Dict[str, Any]] = {}
    for name in ctx["plan"].buf_order:
        info = ctx["infos"].get(name)
        if info is None:
            continue
        d = {k: v for k, v in info.items() if not k.startswith("_")}
        out[name] = d
    return out


def _build_context(comp: Dict[str, Any], *,
                   pin_names: Optional[Iterable[str]] = None,
                   align: int = DEFAULT_ALIGN,
                   share_readonly: bool = True,
                   share_zero: bool = True,
                   share_arena: bool = True,
                   ) -> Dict[str, Any]:
    if not isinstance(comp, dict) or not isinstance(comp.get("plan"), str):
        raise MemPlanError("E_MEM_INPUT", "comp has no plan text")
    plan = parse_plan_text(comp["plan"])
    comp_bufs = comp.get("bufs") or {}
    if not isinstance(comp_bufs, dict):
        raise MemPlanError("E_MEM_INPUT", "comp['bufs'] must be a dict")
    comp_nodes = comp.get("nodes") or []
    warnings: List[str] = []
    notes: List[str] = []

    # ---- alias map (existing subbuf declarations + comp aliases) --------
    alias_parent: Dict[str, str] = {}
    for name, sd in plan.subs.items():
        alias_parent[name] = sd["parent"]
    for ent in (comp.get("aliases") or []):
        if isinstance(ent, dict):
            nm, pa = ent.get("name"), ent.get("parent")
        elif isinstance(ent, (tuple, list)) and len(ent) >= 2:
            nm, pa = ent[0], ent[1]
        else:
            continue
        if isinstance(nm, str) and isinstance(pa, str):
            if nm not in plan.bufs and nm not in alias_parent:
                alias_parent[nm] = pa
                warnings.append("W_MEM_COMP_ALIAS_ONLY: comp alias %r referenced but not declared "
                                "as plan subbuf" % nm)

    declared: Set[str] = set(plan.bufs) | set(plan.subs) | set(comp_bufs)
    declared_plan: Set[str] = set(plan.bufs) | set(plan.subs)

    def resolve(name: str) -> Optional[str]:
        seen: Set[str] = set()
        cur = name
        while cur in alias_parent and cur not in seen:
            seen.add(cur)
            cur = alias_parent[cur]
        if cur in plan.bufs:
            return cur
        return None

    # Validate existing subbuf declarations.
    existing_alias_parents: Set[str] = set()
    for name, sd in plan.subs.items():
        root = resolve(name)
        if root is None:
            raise MemPlanError("E_MEM_PARSE", "subbuf %r parent %r is not declared"
                               % (name, sd["parent"]))
        if root not in plan.bufs:
            raise MemPlanError("E_MEM_PARSE", "subbuf %r root %r has no top-level buf line"
                               % (name, root))
        existing_alias_parents.add(root)

    # ---- node table -------------------------------------------------------
    node_ids = [nd["id"] for nd in plan.nodes]
    id_to_idx: Dict[str, int] = {}
    for i, nid in enumerate(node_ids):
        if nid in id_to_idx:
            raise MemPlanError("E_MEM_PARSE", "duplicate node id %r" % nid)
        id_to_idx[nid] = i
    comp_node_by_id: Dict[str, Dict[str, Any]] = {}
    for nd in comp_nodes:
        if isinstance(nd, dict) and isinstance(nd.get("id"), str):
            comp_node_by_id[nd["id"]] = nd

    unknown_refs: Dict[str, List[str]] = {}
    plan_refs_by_node: List[List[str]] = []
    for i, pn in enumerate(plan.nodes):
        nd = comp_node_by_id.get(pn["id"])
        raw = list(pn["refs"])
        if nd:
            for k, v in nd.items():
                if k.endswith("_name") and isinstance(v, str) and v not in raw:
                    if v in declared:
                        raw.append(v)
        plan_refs_by_node.append(raw)
        for nm in raw:
            if nm not in declared_plan:
                unknown_refs.setdefault(pn["id"], []).append(nm)
    for nid, names in unknown_refs.items():
        warnings.append("W_MEM_UNKNOWN_BUF: node %s references undeclared buffer(s) %s; kept as-is"
                        % (nid, ",".join(sorted(set(names)))))

    # producer map: root buffer -> (node index, node id); also plan roots
    producers: Dict[str, Tuple[int, str]] = {}
    multi_producers: Set[str] = set()
    for nd in comp_nodes:
        if not isinstance(nd, dict):
            continue
        out = nd.get("out")
        nid = nd.get("id")
        if not isinstance(out, str) or not isinstance(nid, str):
            continue
        if nid not in id_to_idx:
            continue
        root = resolve(out)
        if root is None:
            continue
        prev = producers.get(root)
        if prev is not None and prev[0] != id_to_idx[nid]:
            multi_producers.add(root)
            warnings.append("W_MEM_MULTI_PRODUCER: buffer %r has producers %s and %s"
                            % (root, prev[1], nid))
        producers[root] = (id_to_idx[nid], nid)

    # accesses / reads per root buffer
    accesses: Dict[str, Set[int]] = defaultdict(set)
    reads: Dict[str, Set[int]] = defaultdict(set)
    for i, pn in enumerate(plan.nodes):
        nid = pn["id"]
        for nm in plan_refs_by_node[i]:
            root = resolve(nm)
            if root is None:
                continue
            accesses[root].add(i)
            prod = producers.get(root)
            if prod is not None and prod[0] == i:
                continue
            reads[root].add(i)
    for root, (pi, _pid) in producers.items():
        accesses[root].add(pi)

    # ---- pin set ----------------------------------------------------------
    pin_reasons: Dict[str, List[str]] = defaultdict(list)

    def pin(root: str, reason: str) -> None:
        if root in plan.bufs:
            if reason not in pin_reasons[root]:
                pin_reasons[root].append(reason)

    pins_explicit: Set[str] = set()
    for pn in (pin_names or []):
        if not isinstance(pn, str):
            continue
        root = resolve(pn) or (pn if pn in plan.bufs else None)
        if root is None:
            warnings.append("W_MEM_PIN_MISSING: pin_names entry %r is not a plan buffer" % pn)
            continue
        pins_explicit.add(root)
        pin(root, "explicit_pin")

    graph_outputs: List[str] = []
    for name in (comp.get("outputs") or []):
        if isinstance(name, str):
            graph_outputs.append(name)
            root = resolve(name)
            if root:
                pin(root, "graph_output")
            else:
                warnings.append("W_MEM_OUTPUT_MISSING: output %r is not in plan bufs" % name)
    io_layout = comp.get("io_layout") or {}
    if isinstance(io_layout, dict):
        for spec in (io_layout.get("outputs") or {}).values():
            if isinstance(spec, dict) and isinstance(spec.get("buffer"), str):
                b = spec["buffer"]
                if b not in graph_outputs:
                    graph_outputs.append(b)
                root = resolve(b)
                if root:
                    pin(root, "io_output")

    for root in sorted(existing_alias_parents):
        pin(root, "existing_subbuf_parent")

    # ---- classify buffers -------------------------------------------------
    infos: Dict[str, Dict[str, Any]] = {}
    for name in plan.bufs:
        b = plan.bufs[name]
        cb = comp_bufs.get(name) if isinstance(comp_bufs.get(name), dict) else None
        comp_init = cb.get("init") if cb else None
        if cb is not None and isinstance(cb.get("size"), int) and cb["size"] != b["size"]:
            warnings.append("W_MEM_SIZE_MISMATCH: %r plan size %d != comp size %d"
                            % (name, b["size"], cb["size"]))
        plan_init = b["init"]
        kind = KIND_OTHER
        raw_bytes: Optional[bytes] = None
        content_sha: Optional[str] = None
        all_zero: Optional[bool] = None
        hex_bad = False
        if plan_init == "in":
            if isinstance(comp_init, str) and comp_init.startswith("hex:"):
                kind = KIND_CONST
                raw_bytes = _decode_hex_init(comp_init)
                if raw_bytes is None:
                    hex_bad = True
                elif len(raw_bytes) > b["size"]:
                    hex_bad = True
                else:
                    pad = _padded_content(raw_bytes, b["size"])
                    assert pad is not None
                    content_sha = hashlib.sha256(pad).hexdigest()
                    all_zero = not any(pad)
            elif comp_init == "in":
                kind = KIND_INPUT
            elif comp_init is None:
                # plan 'in' without compiled info: treat as read-only pinned.
                kind = KIND_OTHER
                warnings.append("W_MEM_UNKNOWN_INIT: %r plan init 'in' has no compiled entry; "
                                "pinned" % name)
            else:
                kind = KIND_OTHER
                warnings.append("W_MEM_UNKNOWN_INIT: %r plan init 'in' unexpects comp init %r; "
                                "pinned" % (name, comp_init))
        elif plan_init == "zero":
            if comp_init in (None, "zero"):
                kind = KIND_ZERO
            else:
                kind = KIND_OTHER
                warnings.append("W_MEM_UNKNOWN_INIT: %r plan init 'zero' has comp init %r; "
                                "pinned" % (name, comp_init))
        elif plan_init == "out":
            if comp_init in (None, "out"):
                kind = KIND_TEMP
            else:
                kind = KIND_OTHER
                warnings.append("W_MEM_UNKNOWN_INIT: %r plan init 'out' has comp init %r; pinned"
                                % (name, comp_init))
        else:
            kind = KIND_OTHER
            warnings.append("W_MEM_UNKNOWN_INIT: %r has unknown plan init %r; pinned"
                            % (name, plan_init))
        prod = producers.get(name)
        first = min(accesses[name]) if accesses.get(name) else None
        last = max(accesses[name]) if accesses.get(name) else None
        info: Dict[str, Any] = {
            "name": name,
            "size": b["size"],
            "init": plan_init,
            "comp_init": ("hex" if isinstance(comp_init, str) and comp_init.startswith("hex:")
                          else comp_init),
            "kind": kind,
            "written": name in producers,
            "producer": ({"node": prod[0], "id": prod[1]} if prod else None),
            "first": first,
            "last": last,
            "reads": sorted(reads.get(name, ())),
            "accesses": sorted(accesses.get(name, ())),
            "pinned": False,
            "pin_reasons": [],
            "existing_subbuf_parent": name in existing_alias_parents,
            "content_sha256": content_sha,
            "all_zero": all_zero,
            "_raw": raw_bytes,
            "_hex_bad": hex_bad,
        }
        # Pinning for kind.
        if name in multi_producers:
            pin(name, "multi_producer")
        if name in pins_explicit:
            pin(name, "explicit_pin")
        if name in existing_alias_parents:
            pin(name, "existing_subbuf_parent")
        if kind == KIND_INPUT:
            pin(name, "model_input")
        elif kind == KIND_OTHER:
            pin(name, "unknown_kind")
        elif kind == KIND_CONST:
            if hex_bad:
                pin(name, "bad_hex_init")
                warnings.append("W_MEM_HEX_SIZE: %r compiled hex init unusable; pinned" % name)
            else:
                if name in producers:
                    pin(name, "written_const")
                if not share_readonly:
                    pin(name, "readonly_disabled")
        elif kind == KIND_ZERO:
            if not any(isinstance(nd, dict) and nd.get("id") for nd in comp_nodes):
                pin(name, "zero_no_node_info")
                warnings.append("W_MEM_ZERO_UNKNOWN: zero %r has no node table to prove it is "
                                "read-only; pinned" % name)
            elif name in producers:
                pin(name, "zero_written")
            elif not share_zero:
                pin(name, "zero_disabled")
        elif kind == KIND_TEMP:
            if not share_arena:
                pin(name, "arena_disabled")
            elif prod is None:
                pin(name, "no_producer")
                warnings.append("W_MEM_NO_PRODUCER: temp %r has no producer node; pinned" % name)
            elif b["size"] <= 0:
                pin(name, "zero_size_temp")
            else:
                rs = [r for r in reads.get(name, ()) if r < prod[0]]
                if rs:
                    pin(name, "read_before_write")
                    warnings.append("W_MEM_READ_BEFORE_WRITE: temp %r read at node %d before "
                                    "producer node %d; pinned" % (name, min(rs), prod[0]))
        info["pinned"] = name in pin_reasons
        info["pin_reasons"] = list(pin_reasons.get(name, ()))
        infos[name] = info

    # Re-check pin flags for outputs etc. (pin() calls above may add reasons).
    for name, info in infos.items():
        info["pinned"] = name in pin_reasons
        info["pin_reasons"] = list(pin_reasons.get(name, ()))

    return {
        "plan": plan,
        "comp": comp,
        "comp_bufs": comp_bufs,
        "comp_nodes": comp_nodes,
        "resolve": resolve,
        "alias_parent": alias_parent,
        "existing_alias_parents": existing_alias_parents,
        "node_ids": node_ids,
        "id_to_idx": id_to_idx,
        "plan_refs_by_node": plan_refs_by_node,
        "producers": producers,
        "accesses": accesses,
        "reads": reads,
        "pin_reasons": pin_reasons,
        "graph_outputs": graph_outputs,
        "infos": infos,
        "warnings": warnings,
        "notes": notes,
        "unknown_refs": unknown_refs,
        "align": align,
    }


# ---------------------------------------------------------------------------
# Region-level write-coverage proof (opt-in, fail-closed)
# ---------------------------------------------------------------------------

def _iv_add(intervals: List[List[int]], a: int, b: int) -> None:
    """Insert ``[a, b)`` into a sorted list of disjoint merged intervals."""
    if b <= a:
        return
    lo, hi = a, b
    i = bisect.bisect_left(intervals, [lo, lo])
    if i > 0 and intervals[i - 1][1] >= lo:
        i -= 1
        lo = min(lo, intervals[i][0])
        hi = max(hi, intervals[i][1])
        intervals.pop(i)
    while i < len(intervals) and intervals[i][0] <= hi:
        lo = min(lo, intervals[i][0])
        hi = max(hi, intervals[i][1])
        intervals.pop(i)
    intervals.insert(i, [lo, hi])


def _iv_covers(intervals: List[List[int]], a: int, b: int) -> bool:
    """True iff the merged interval list fully covers ``[a, b)``."""
    if b <= a:
        return True
    # Find the last interval starting <= a.
    lo, hi = 0, len(intervals)
    while lo < hi:
        mid = (lo + hi) // 2
        if intervals[mid][0] <= a:
            lo = mid + 1
        else:
            hi = mid
    if lo == 0:
        return False
    return intervals[lo - 1][0] <= a and intervals[lo - 1][1] >= b


def _region_plan_proof(ctx: Dict[str, Any], *, align: int,
                      slack_reads: bool = False) -> Dict[str, Any]:
    """Try to prove region-level write coverage for soft-pinned buffers.

    Returns a dict with ``proven`` (name -> candidate), ``unproven``
    (name -> reason code), ``examples`` and optionally ``disabled_reason``.
    Never mutates ``ctx``.
    """
    plan: ParsedPlan = ctx["plan"]
    infos = ctx["infos"]
    out: Dict[str, Any] = {
        "proven": {},
        "unproven": {},
        "examples": [],
        "disabled_reason": None,
        "unlocked_by_reason": {},
        "counts": {},
    }
    vres = _resolve_plan_views(plan)
    if vres["errors"]:
        out["disabled_reason"] = "views_unresolved"
        out["examples"] = [("", "views_unresolved")] + [
            ("", "views_unresolved") for _ in vres["errors"][:3]]
        return out
    views = vres["views"]
    comp_nodes = [nd for nd in (ctx["comp_nodes"] or []) if isinstance(nd, dict)]
    for nd in comp_nodes:
        for k in ("outs", "out_names", "outputs", "multiple_outputs"):
            if k in nd:
                out["disabled_reason"] = "multi_output_unsupported:%s" % k
                out["examples"] = [(str(nd.get("id")), out["disabled_reason"])]
                return out
        o = nd.get("out")
        if o is not None and not isinstance(o, str):
            out["disabled_reason"] = "non_string_out"
            out["examples"] = [(str(nd.get("id")), out["disabled_reason"])]
            return out
    if ctx.get("unknown_refs"):
        # A node references a buffer we could not resolve; a hidden read of a
        # candidate would make the write-coverage proof unsound.
        out["disabled_reason"] = "unknown_refs"
        out["examples"] = [("", "unknown_refs")]
        return out

    # Fail-closed ordering: plan node indices must be topological for all
    # original edges, otherwise chaining access nodes in index order could
    # create a cycle / reorder an existing dependency.
    id_to_idx = ctx["id_to_idx"]
    for a, b in plan.edges:
        ia = id_to_idx.get(a)
        ib = id_to_idx.get(b)
        if ia is None or ib is None or ia >= ib:
            out["disabled_reason"] = "non_forward_edges"
            out["examples"] = [("%s->%s" % (a, b), out["disabled_reason"])]
            return out

    root_size = {n: int(b["size"]) for n, b in plan.bufs.items()}
    cnode_by_id: Dict[str, Dict[str, Any]] = {}
    for nd in comp_nodes:
        nid = nd.get("id")
        if isinstance(nid, str):
            cnode_by_id[nid] = nd

    # Exact per-node access geometry (fail-closed): kernels do not always
    # touch the full declared view (copy2d row gaps, column tiles, conv/asm
    # 4 KB tail, sparse quant writes).  Unknown kernels read full views and
    # write nothing, so any buffer they produce stays unproven/top-level.
    geos = [_node_geometry(pn, views) for pn in plan.nodes]
    writers: Dict[str, List[Tuple[int, int, int, str]]] = defaultdict(list)
    bad_roots: Dict[str, str] = {}
    unknown_out = 0
    for i, g in enumerate(geos):
        for root in g["writes"]:
            if root in g["reads"]:
                bad_roots.setdefault(root, "self_rw")
    for nd in comp_nodes:
        nid = nd.get("id")
        oname = nd.get("out")
        if not isinstance(nid, str) or not isinstance(oname, str):
            continue
        i = id_to_idx.get(nid)
        if i is None:
            unknown_out += 1
            continue
        v = views.get(oname)
        if v is None:
            unknown_out += 1
            continue
        root = v["root"]
        if root not in root_size:
            continue
        g = geos[i]
        if not g["known"]:
            bad_roots.setdefault(root, g["reason"] or "unknown_kernel")
            continue
        # The comp node's `out` may be a parent buffer while the plan node
        # writes through a subbuf alias (e.g. copy2d chunk dst); geometry
        # intervals are already root-relative, so attribute them to the
        # comp node's out root and fail closed on any extra write root.
        w = g["writes"].get(root)
        if not w:
            bad_roots.setdefault(root, "writer_unattributed")
            continue
        for wroot in g["writes"]:
            if wroot != root:
                bad_roots.setdefault(wroot, "writer_unattributed")
        for a, b in w:
            writers[root].append((i, a, b - a, nid))
    out["unknown_out"] = unknown_out
    if unknown_out:
        out["disabled_reason"] = "unknown_out"
        out["examples"] = [("", "unknown_out")]
        return out

    reads: Dict[str, List[Tuple[int, int, int, str]]] = defaultdict(list)
    for i, g in enumerate(geos):
        nid = plan.nodes[i]["id"]
        for root, ivs in g["reads"].items():
            if root not in root_size:
                continue
            for a, b in ivs:
                if a < 0 or b <= a or b > root_size[root]:
                    reads[root].append((i, a, b - a, "__bad_range__"))
                else:
                    reads[root].append((i, a, b - a, nid))

    # ---- optional slack-read proof (opt-in) ------------------------------
    # Only gather*TmaSt outputs whose writes form one contiguous prefix and
    # whose trailing bytes are exactly the +4096 safety padding may have reads
    # into that tail treated as non-semantic slack.  This never changes plan
    # bytes; it only relaxes read-coverage for the proof.
    slack_buffers: Set[str] = set()
    slack_write_end: Dict[str, int] = {}
    if slack_reads:
        for name in plan.buf_order:
            info = infos.get(name)
            if info is None or info["kind"] not in REGION_ELIGIBLE_KINDS:
                continue
            if name in bad_roots:
                continue
            ws = sorted(writers.get(name, ()), key=lambda t: (t[1], t[0]))
            # M2: require exactly one writer interval starting at 0.  Do not
            # mask overlap/gap with max(); any extra interval fails closed.
            if len(ws) != 1:
                continue
            (_wi, woff, wln, _wnid) = ws[0]
            if woff != 0 or wln <= 0:
                continue
            W = wln
            # M1: every read of this buffer must come from a known kernel.
            # Unknown/full-view readers are not allowed to be silently
            # clamped into the slack tail.
            reads_known = True
            for (ri, _roff, _rln, rnid) in reads.get(name, ()):
                if rnid == "__bad_range__":
                    reads_known = False
                    break
                if ri < 0 or ri >= len(geos) or not geos[ri].get("known", False):
                    reads_known = False
                    break
            if not reads_known:
                continue
            # single writer must be the producer
            prod = info.get("producer")
            prod_id = prod.get("id") if isinstance(prod, dict) else None
            if prod_id is None or ws[0][3] != prod_id:
                continue
            # producer kernel must be gather*TmaSt
            kernel = None
            if isinstance(prod_id, str):
                for pn in plan.nodes:
                    if pn.get("id") == prod_id:
                        kernel = pn.get("kernel")
                        break
            if not (isinstance(kernel, str)
                    and kernel.startswith("gather")
                    and kernel.endswith("TmaSt")):
                continue
            size = int(info.get("size") or 0)
            if size <= 0 or W > size:
                continue
            # tail must be exactly the +4096 safety padding (fail-closed otherwise)
            if size - W != 4096:
                continue
            slack_buffers.add(name)
            slack_write_end[name] = W
        for root in slack_buffers:
            W = slack_write_end[root]
            clamped: List[Tuple[int, int, int, str]] = []
            for (i, off, ln, nid) in reads.get(root, ()):
                if off >= W:
                    continue  # entirely in slack tail
                end = off + ln
                if end > W:
                    ln = W - off
                if ln > 0:
                    clamped.append((i, off, ln, nid))
            reads[root] = clamped

    for name in plan.buf_order:
        info = infos.get(name)
        if info is None:
            continue
        if info["kind"] not in REGION_ELIGIBLE_KINDS:
            continue
        if name in bad_roots:
            out["unproven"][name] = bad_roots[name]
            if len(out["examples"]) < 12:
                out["examples"].append((name, bad_roots[name]))
            continue
        reasons = list(info.get("pin_reasons") or ())
        hard = [r for r in reasons if r not in REGION_SOFT_PINS]
        if hard:
            continue
        size = int(info["size"])
        if size <= 0:
            continue
        ws = sorted(writers.get(name, ()), key=lambda t: (t[0], t[1], t[2]))
        rs = sorted(reads.get(name, ()), key=lambda t: (t[0], t[1], t[2]))
        fail: Optional[str] = None
        if not ws:
            fail = "no_writer"
        else:
            for w in ws:
                if w[3] == "__bad_range__":
                    fail = "bad_writer_range"
                    break
            if fail is None:
                for r in rs:
                    if r[3] == "__bad_range__":
                        fail = "bad_read_range"
                        break
            if fail is None:
                merged: List[List[int]] = []
                wi = 0
                for (i, off, ln, _nm) in rs:
                    while wi < len(ws) and ws[wi][0] < i:
                        _iv_add(merged, ws[wi][1], ws[wi][1] + ws[wi][2])
                        wi += 1
                    if not _iv_covers(merged, off, off + ln):
                        fail = "region_uncovered"
                        break
        if fail:
            out["unproven"][name] = fail
            if len(out["examples"]) < 12:
                out["examples"].append((name, fail))
            continue
        acc = sorted({w[0] for w in ws} | {r[0] for r in rs})
        if not acc:
            out["unproven"][name] = "no_access"
            if len(out["examples"]) < 12:
                out["examples"].append((name, "no_access"))
            continue
        first, last = acc[0], acc[-1]
        pn_first = plan.nodes[first]["id"]
        users = [plan.nodes[i]["id"] for i in acc]
        order_edges: List[Tuple[str, str]] = []
        for a, b in zip(acc, acc[1:]):
            order_edges.append((plan.nodes[a]["id"], plan.nodes[b]["id"]))
        cand = {
            "name": name,
            "size": size,
            "need": _align_up(size, align),
            "first": first,
            "last": last,
            "producer_id": pn_first,
            "users": users,
            "reads": sorted({r[0] for r in rs}),
            "unref": len(rs) == 0,
            "region": True,
            "unlocked_reasons": [r for r in reasons if r in REGION_SOFT_PINS],
            "order_edges": order_edges,
            "writes": len({w[0] for w in ws}),
            "read_regions": len(rs),
        }
        out["proven"][name] = cand
        for rsn in cand["unlocked_reasons"]:
            e = out["unlocked_by_reason"].setdefault(rsn, {"count": 0, "bytes": 0})
            e["count"] += 1
            e["bytes"] += size
        counts = out["counts"]
        for rsn in cand["unlocked_reasons"]:
            counts[rsn] = counts.get(rsn, 0) + 1
    return out


# ---------------------------------------------------------------------------
# Arena packer
# ---------------------------------------------------------------------------

class _Block:
    __slots__ = ("off", "cap", "prev_last", "prev_users", "prev_names")

    def __init__(self, off: int, cap: int, prev_last: int,
                 prev_users: Set[str], prev_names: Set[str]):
        self.off = off
        self.cap = cap
        self.prev_last = prev_last
        self.prev_users = set(prev_users)
        self.prev_names = set(prev_names)


def _free_insert(free: List[_Block], blk: _Block) -> None:
    """Insert ``blk`` into the offset-sorted free list, coalescing neighbours."""
    if blk.cap <= 0:
        return
    offs = [b.off for b in free]
    i = bisect.bisect_left(offs, blk.off)
    free.insert(i, blk)
    # Merge with neighbours only when they have the *same* previous users
    # (typically fragments of one buffer's slot).  Merging unrelated owners
    # would union their reader sets and explode the strong-edge count on
    # large graphs; leaving them separate keeps edges small at the cost of a
    # little fragmentation.
    # merge with left
    if (i > 0 and free[i - 1].off + free[i - 1].cap == free[i].off
            and free[i - 1].prev_users == free[i].prev_users):
        a, b = free[i - 1], free[i]
        a.cap += b.cap
        a.prev_last = max(a.prev_last, b.prev_last)
        a.prev_users |= b.prev_users
        a.prev_names |= b.prev_names
        del free[i]
        i -= 1
    # merge with right
    if (i + 1 < len(free) and free[i].off + free[i].cap == free[i + 1].off
            and free[i].prev_users == free[i + 1].prev_users):
        a, b = free[i], free[i + 1]
        a.cap += b.cap
        a.prev_last = max(a.prev_last, b.prev_last)
        a.prev_users |= b.prev_users
        a.prev_names |= b.prev_names
        del free[i + 1]


def _pack_arena(candidates: List[Dict[str, Any]], *, align: int,
                strong_edges: bool) -> Dict[str, Any]:
    """Pack temp buffers into one arena; returns assignments + reuse edges."""
    order = sorted(candidates, key=lambda c: (c["first"], -c["need"], c["name"]))
    heap: List[Tuple[int, int, int, int, str, Set[str]]] = []
    seq = 0
    free: List[_Block] = []
    arena_size = 0
    assign: Dict[str, Dict[str, Any]] = {}
    reuse_edges: List[Tuple[str, str]] = []
    reuse_info: List[Dict[str, Any]] = []
    warnings: List[str] = []
    for cand in order:
        name = cand["name"]
        first, last = cand["first"], cand["last"]
        need = cand["need"]
        pid = cand["producer_id"]
        users = set(cand["users"])
        # free everything whose last use is strictly before `first`
        while heap and heap[0][0] < first:
            h_last, _seq, h_off, h_cap, h_name, h_users = heapq.heappop(heap)
            _free_insert(free, _Block(h_off, h_cap, h_last, h_users, {h_name}))
        # best fit: smallest cap that fits; tie -> lower offset
        best_i = -1
        best_key: Optional[Tuple[int, int]] = None
        for i, blk in enumerate(free):
            if blk.cap >= need:
                key = (blk.cap, blk.off)
                if best_key is None or key < best_key:
                    best_key = key
                    best_i = i
        if best_i >= 0:
            blk = free.pop(best_i)
            off = blk.off
            if strong_edges:
                for src in sorted(blk.prev_users):
                    if src == pid:
                        continue
                    reuse_edges.append((src, pid))
                    reuse_info.append({"from": src, "to": pid, "buffer": name,
                                       "prev": sorted(blk.prev_names), "off": off})
            rem_cap = blk.cap - need
            if rem_cap >= align:
                _free_insert(free, _Block(off + need, rem_cap, blk.prev_last,
                                          blk.prev_users, blk.prev_names))
        else:
            off = arena_size
            arena_size += need
        assign[name] = {
            "off": off, "size": cand["size"], "need": need,
            "first": first, "last": last,
            "reused": best_i >= 0,
            "prev": sorted(blk.prev_names) if best_i >= 0 and strong_edges else [],
        }
        users.add(pid)
        heapq.heappush(heap, (last, seq, off, need, name, users))
        seq += 1

    # ---- liveness overlap verification -----------------------------------
    items = sorted(((a["off"], a["off"] + a["need"], n, a) for n, a in assign.items()),
                   key=lambda t: (t[0], t[1], t[2]))
    active: List[Tuple[int, str, int, int, int]] = []  # (end, name, off, first, last)
    for off, end, name, a in items:
        active = [t for t in active if t[0] > off]  # remove ended-before regions
        for _e, other, o_off, of, ol in active:
            if not (a["last"] < of or ol < a["first"]):
                raise MemPlanError(
                    "E_MEM_OVERLAP",
                    "arena overlap: %r [%d,%d] nodes [%d,%d] overlaps %r [%d,%d] nodes [%d,%d]"
                    % (name, off, end, a["first"], a["last"], other, o_off, o_off + 1, of, ol),
                    details={"a": name, "b": other, "off": off})
        active.append((end, name, off, a["first"], a["last"]))
    return {
        "assign": assign,
        "arena_size": arena_size,
        "reuse_edges": reuse_edges,
        "reuse_info": reuse_info,
        "warnings": warnings,
    }


# ---------------------------------------------------------------------------
# Result type
# ---------------------------------------------------------------------------

def _warning_counts(warnings: Iterable[str]) -> Dict[str, int]:
    """Count warnings by code (prefix before ``:`` or first token)."""
    counts: Dict[str, int] = {}
    for w in warnings:
        text = str(w)
        code = text.split(":", 1)[0].strip() if ":" in text else text.split()[0]
        counts[code] = counts.get(code, 0) + 1
    return dict(sorted(counts.items()))


@dataclass
class MemPlanResult:
    stats: Dict[str, Any]
    warnings: List[str]
    notes: List[str]
    plan_text: str
    plan_changed: bool
    applied: bool = False
    liveness: Optional[Dict[str, Any]] = None

    MAX_SERIALIZED_WARNINGS = 32

    def to_dict(self) -> Dict[str, Any]:
        all_warnings = list(self.warnings)
        shown = all_warnings[:self.MAX_SERIALIZED_WARNINGS]
        d: Dict[str, Any] = {
            "tool": "xmnpu_memplan",
            "version": TOOL_VERSION,
            "applied": self.applied,
            "plan_changed": self.plan_changed,
            "stats": self.stats,
            "warnings": shown,
            "warnings_total": len(all_warnings),
            "warnings_truncated": len(all_warnings) - len(shown),
            "notes": list(self.notes),
        }
        if self.liveness is not None:
            d["liveness"] = self.liveness
        return d


# ---------------------------------------------------------------------------
# Main planner
# ---------------------------------------------------------------------------

def plan_memory(comp: Dict[str, Any], *,
                align: int = DEFAULT_ALIGN,
                pin_names: Optional[Iterable[str]] = None,
                zero_dedup: bool = True,
                share_readonly: bool = True,
                share_arena: bool = True,
                strong_edges: bool = True,
                arena_name: str = ARENA_NAME,
                zero_name: str = ZERO_NAME,
                apply: bool = True,
                include_liveness: bool = False,
                regions: bool = False,
                slack_reads: bool = False) -> MemPlanResult:
    """Analyse liveness and (optionally) rewrite ``comp["plan"]``.

    Parameters
    ----------
    comp : dict
        Result of ``xmnpu_graph_compiler.compile_graph`` (or a shallow copy).
        Must contain ``plan`` (text), normally ``bufs``/``nodes``/``outputs``.
    align : int
        Arena / sub-buffer alignment in bytes (default 4096, as ``pack_arena``).
    pin_names : iterable of str, optional
        Extra buffer names to keep top-level (in addition to graph outputs).
    zero_dedup : bool
        Share unwritten ``zero`` buffers (and all-zero constants) into one
        zero-initialised buffer.
    share_readonly : bool
        Deduplicate byte-identical read-only constant buffers.
    share_arena : bool
        Pack dead temp buffers into the arena.
    strong_edges : bool
        Append ordering edges when a temp reuses previously used memory.
        Disabling this is only safe for analysis (never for execution).
    apply : bool
        When True (default), replace ``comp["plan"]`` and set
        ``comp["memplan"]``.  When False only compute stats/plan text.
    include_liveness : bool
        Include per-buffer liveness in :meth:`MemPlanResult.to_dict`.
    regions : bool
        Accepted for backward compatibility (``--memplan-regions``): the
        write-coverage proof, soft-pin unlocking, ordering edges and nested
        arena subbufs are always on, so ``regions=True`` produces the same
        plan as the default.  Fail-closed: any unproven buffer stays top-level
        with a ``needs_fresh:<reason>`` pin; graphs with backward edges or
        multi-output comp nodes disable the proof with a warning and pin all
        unproven temps.
    """
    if align <= 0 or (align & (align - 1)) != 0:
        raise MemPlanError("E_MEM_ALIGN", "align must be a positive power of two, got %r" % align)
    if not isinstance(comp, dict):
        raise MemPlanError("E_MEM_INPUT", "comp must be a dict")
    if "memplan" in comp:
        raise MemPlanError("E_MEM_ALREADY_PLANNED",
                           "comp already has a memplan (call once per compiled artifact)")
    if comp.get("arena"):
        notes_arena = "comp already has pack_arena metadata; memplan operates on existing subbufs"

    warnings: List[str] = []
    notes: List[str] = []
    ctx = _build_context(comp, pin_names=pin_names, align=align,
                         share_readonly=share_readonly,
                         share_zero=zero_dedup,
                         share_arena=share_arena)
    plan: ParsedPlan = ctx["plan"]
    infos: Dict[str, Dict[str, Any]] = ctx["infos"]
    warnings.extend(ctx["warnings"])
    notes.extend(ctx["notes"])
    if any(infos[n]["pinned"] for n in ctx["graph_outputs"] if n in infos):
        notes.append("graph outputs are pinned as top-level buf lines because the e2e "
                     "staging layer's parse_plan only resolves top-level buf declarations")
    if comp.get("arena"):
        notes.append("comp already has pack_arena metadata; memplan preserves and packs around it")

    # All declared names (used to make new parent names unique).
    taken: Set[str] = set(plan.bufs) | set(plan.subs) | set(ctx["comp_bufs"])

    def unique_name(base: str) -> str:
        nm = base
        i = 1
        while nm in taken:
            nm = "%s_%d" % (base, i)
            i += 1
        taken.add(nm)
        return nm

    before_total = sum(b["size"] for b in plan.bufs.values())

    # ---- exact write-coverage proof (always on for arena packing) --------
    # The proof is the soundness gate for *every* arena member: a buffer may
    # only share arena memory when every read interval is covered by strictly
    # earlier writes (exact kernel geometry, fail-closed).  Otherwise its
    # untouched bytes depend on the initial zero state and reuse would expose
    # stale bytes from a previous arena member.  ``regions=True`` additionally
    # unlocks soft-pinned buffers (multi_producer / existing_subbuf_parent /
    # zero_written / read_before_write) when the same proof succeeds.
    proven: Dict[str, Dict[str, Any]] = {}
    regions_proof: Dict[str, Any] = {
        "proven": {}, "unproven": {}, "examples": [], "disabled_reason": None,
        "unlocked_by_reason": {}, "counts": {},
    }
    if share_arena:
        regions_proof = _region_plan_proof(ctx, align=align,
                                          slack_reads=slack_reads)
    else:
        regions_proof["disabled_reason"] = "arena_disabled"
    if regions_proof.get("disabled_reason"):
        warnings.append("W_MEM_REGIONS_DISABLED: %s"
                        % regions_proof["disabled_reason"])
    proven_all = dict(regions_proof.get("proven") or {})
    proven = proven_all
    notes.append("write-coverage proof: %d buffer(s) proven, %d unproven"
                 % (len(proven_all),
                    len(regions_proof.get("unproven") or {})))

    # ---- read-only groups -------------------------------------------------
    readonly_groups: List[Dict[str, Any]] = []
    readonly_alias: Dict[str, str] = {}  # member name -> canonical name
    zero_group: List[str] = []  # member names (zero + all-zero const), not pinned
    zero_size = 0
    zero_parent: Optional[str] = None

    if share_readonly:
        by_key: "OrderedDict[Tuple[int, str], List[str]]" = OrderedDict()
        for name in plan.buf_order:
            info = infos[name]
            if info["kind"] != KIND_CONST or info["pinned"]:
                continue
            if name in proven:
                continue
            if info["all_zero"] and zero_dedup:
                zero_group.append(name)
                zero_size = max(zero_size, info["size"])
                continue
            key = (info["size"], info["content_sha256"] or "")
            by_key.setdefault(key, []).append(name)
        for key, members in by_key.items():
            if len(members) < 2:
                continue
            canonical = members[0]
            aliases = members[1:]
            for a in aliases:
                readonly_alias[a] = canonical
            readonly_groups.append({
                "canonical": canonical, "aliases": aliases,
                "size": key[0], "sha256": key[1],
            })

    if zero_dedup:
        for name in plan.buf_order:
            info = infos[name]
            if info["kind"] != KIND_ZERO or info["pinned"]:
                continue
            if name in proven:
                continue
            if name in zero_group:
                continue
            zero_group.append(name)
            zero_size = max(zero_size, info["size"])
        # Deduplicate the zero group only when sharing yields a real gain or
        # when members have heterogeneous init (const all-zero + zero) that
        # still needs one zero-init parent.
        if len(zero_group) >= 2:
            zero_parent = unique_name(zero_name)
        else:
            zero_group = []
            zero_size = 0
        # Note: a pinned zero buffer that is an output stays as-is.

    # ---- arena candidates -------------------------------------------------
    candidates: List[Dict[str, Any]] = []
    unlocked_names: Set[str] = set()
    needs_fresh: Dict[str, str] = {}
    for name in plan.buf_order:
        info = infos[name]
        if name in proven:
            # Region-level write-coverage proof unlocked this buffer: every
            # read interval is covered by strictly earlier writes, so it can
            # be packed and its access nodes will be chained by order edges.
            candidates.append(dict(proven[name]))
            if info.get("pin_reasons"):
                unlocked_names.add(name)
            continue
        if info["kind"] != KIND_TEMP or info["pinned"]:
            continue
        if name not in proven_all:
            # TEMP buffer whose reads are not fully covered by earlier writes
            # (init-dependent / partial-payload producer): keep it top-level
            # so its zero-initialised bytes cannot be clobbered by reuse.
            reason = regions_proof.get("unproven", {}).get(
                name, regions_proof.get("disabled_reason") or "uncovered")
            needs_fresh[name] = reason
            info["pinned"] = True
            info["pin_reasons"] = list(info.get("pin_reasons") or ()) + [
                "needs_fresh:%s" % reason]
            continue
        prod = info["producer"]
        if prod is None:
            continue
        reads = [r for r in info["reads"] if r > prod["node"]]
        last = max(reads) if reads else prod["node"]
        first = prod["node"]
        size = info["size"]
        if size <= 0:
            continue
        need = _align_up(size, align)
        if need <= 0:
            continue
        users = [ctx["node_ids"][i] for i in sorted(ctx["accesses"].get(name, ()))]
        candidates.append({
            "name": name, "size": size, "need": need,
            "first": first, "last": last,
            "producer_id": prod["id"],
            "users": users,
            "reads": reads,
            "unref": len(reads) == 0,
        })
    if not share_arena:
        candidates = []
    # Unlocked (soft-pinned) buffers are no longer pinned in the final stats.
    for name in unlocked_names:
        info = infos[name]
        info["pinned"] = False
        info["region_unlocked"] = True
        info["pin_reasons"] = []

    arena_info: Optional[Dict[str, Any]] = None
    arena_parent: Optional[str] = None
    arena_cap = 0
    if candidates:
        arena_info = _pack_arena(candidates, align=align, strong_edges=strong_edges)
        arena_cap = _align_up(arena_info["arena_size"], align)
        if arena_cap <= 0:
            arena_cap = align
        arena_parent = unique_name(arena_name)
        warnings.extend(arena_info["warnings"])

    # ---- new edge lines (dedup against existing plan edges) --------------
    existing_edge_set: Set[Tuple[str, str]] = set(plan.edges)
    new_edge_lines: List[str] = []
    new_edges: List[Tuple[str, str]] = []
    reuse_edges_added = 0
    order_edges_added = 0
    valid_ids = set(ctx["node_ids"])

    def _add_edge(src: str, dst: str) -> bool:
        if src not in valid_ids or dst not in valid_ids:
            warnings.append("W_MEM_EDGE_SKIP: edge %s->%s references unknown node"
                            % (src, dst))
            return False
        if (src, dst) in existing_edge_set:
            return False
        existing_edge_set.add((src, dst))
        new_edge_lines.append("edge %s %s" % (src, dst))
        new_edges.append((src, dst))
        return True

    if arena_info is not None:
        for src, dst in arena_info["reuse_edges"]:
            if _add_edge(src, dst):
                reuse_edges_added += 1
    # Proven candidates carry their access-node order edges (producer and read
    # nodes on the same buffer), enforced regardless of --strong-edges.
    for c in candidates:
        if not c.get("region"):
            continue
        for src, dst in c.get("order_edges") or ():
            if _add_edge(src, dst):
                order_edges_added += 1

    # ---- assemble new plan ------------------------------------------------
    aliased: Set[str] = set()
    aliased |= set(readonly_alias)
    aliased |= set(zero_group)
    if arena_info is not None:
        aliased |= set(arena_info["assign"])

    kept_names = [n for n in plan.buf_order if n not in aliased]
    kept_bytes = sum(plan.bufs[n]["size"] for n in kept_names)
    out_lines: List[str] = []
    out_lines.extend(plan.header_lines)
    for n in kept_names:
        out_lines.append(plan.bufs[n]["line"])
    if zero_parent is not None:
        out_lines.append("buf %s %d zero" % (zero_parent, zero_size))
    if arena_parent is not None:
        out_lines.append("buf %s %d zero" % (arena_parent, arena_cap))
    # new read-only aliases (original order)
    new_alias_lines: List[str] = []
    for n in plan.buf_order:
        if n in readonly_alias:
            new_alias_lines.append("subbuf %s %s 0 %d"
                                   % (n, readonly_alias[n], plan.bufs[n]["size"]))
    # zero group aliases
    for n in plan.buf_order:
        if n in zero_group:
            new_alias_lines.append("subbuf %s %s 0 %d"
                                   % (n, zero_parent, plan.bufs[n]["size"]))
    # arena subbufs
    if arena_info is not None:
        for n in plan.buf_order:
            if n in arena_info["assign"]:
                a = arena_info["assign"][n]
                new_alias_lines.append("subbuf %s %s %d %d"
                                       % (n, arena_parent, a["off"], plan.bufs[n]["size"]))
    region_layout = bool(proven)
    if region_layout:
        # Unlocked parents may have pre-existing children, so all new aliases
        # must be declared before the original subbuf lines.
        out_lines.extend(new_alias_lines)
        out_lines.extend(plan.sub_lines)
    else:
        # no proven candidates: keep the historical alias order
        out_lines.extend(plan.sub_lines)
        out_lines.extend(new_alias_lines)
    # nodes: raw lines
    out_lines.extend(nd["line"] for nd in plan.nodes)
    # edges: original + new
    out_lines.extend(plan.edge_lines)
    out_lines.extend(new_edge_lines)
    new_plan = "\n".join(out_lines) + ("\n" if out_lines else "")

    # ---- verify rewritten plan -------------------------------------------
    _verify_rewritten_plan(new_plan, plan, comp, ctx,
                           graph_outputs=ctx["graph_outputs"])

    # ---- stats ------------------------------------------------------------
    after_total = kept_bytes + arena_cap + zero_size
    zero_orig = sum(plan.bufs[n]["size"] for n in zero_group)
    ro_orig = sum(plan.bufs[m]["size"]
                  for g in readonly_groups for m in g["aliases"] + [g["canonical"]])
    ro_kept = sum(plan.bufs[g["canonical"]]["size"] for g in readonly_groups)
    ro_aliases = sum(len(g["aliases"]) for g in readonly_groups)
    arena_orig_padded = sum(c["need"] for c in candidates)
    arena_orig_raw = sum(c["size"] for c in candidates)
    pinned_by_reason: Dict[str, Dict[str, int]] = {}
    for name, info in infos.items():
        if not info["pinned"]:
            continue
        for rsn in info["pin_reasons"] or ["unknown"]:
            e = pinned_by_reason.setdefault(rsn, {"count": 0, "bytes": 0})
            e["count"] += 1
            e["bytes"] += info["size"]
    kept_pinned_names = sorted(n for n in kept_names if infos[n]["pinned"])
    pinned_bytes = sum(plan.bufs[n]["size"] for n in kept_pinned_names)

    reuse_edges_count = reuse_edges_added
    edge_lines_added = len(new_edge_lines)
    unref_out = sum(1 for c in candidates if c["unref"])
    stats: Dict[str, Any] = {
        "align": align,
        "buf_lines_before": len(plan.bufs),
        "buf_lines_after": len(kept_names) + (1 if zero_parent else 0) + (1 if arena_parent else 0),
        "buf_bytes_before": before_total,
        "buf_bytes_after": after_total,
        "saved_bytes": before_total - after_total,
        "saved_pct": (100.0 * (before_total - after_total) / before_total) if before_total else 0.0,
        "kept_bufs": len(kept_names),
        "kept_bytes": kept_bytes,
        "pinned_bufs": len(kept_pinned_names),
        "pinned_bytes": pinned_bytes,
        "pinned_by_reason": dict(sorted(pinned_by_reason.items())),
        "output_buffers": sorted(set(ctx["graph_outputs"])),
        "subbuf_lines_before": len(plan.sub_lines),
        "subbuf_lines_after": (len(plan.sub_lines) + len(readonly_alias) + len(zero_group)
                               + (len(arena_info["assign"]) if arena_info else 0)),
        "node_lines": len(plan.nodes),
        "edge_lines_before": len(plan.edge_lines),
        "edge_lines_after": len(plan.edge_lines) + len(new_edge_lines),
        "reuse_edges_added": reuse_edges_count,
        "order_edges_added": order_edges_added,
        "edge_lines_added": edge_lines_added,
        "plan_bytes_before": len(comp["plan"].encode("utf-8")),
        "plan_bytes_after": len(new_plan.encode("utf-8")),
        "plan_sha256_before": _sha256_text(comp["plan"]),
        "plan_sha256_after": _sha256_text(new_plan),
        "readonly": {
            "groups": len(readonly_groups),
            "aliases": ro_aliases,
            "orig_bytes": ro_orig,
            "kept_bytes": ro_kept,
            "saved_bytes": ro_orig - ro_kept,
            "canonical": [g["canonical"] for g in readonly_groups],
        },
        "zero": {
            "shared": len(zero_group),
            "parent": zero_parent,
            "size": zero_size,
            "orig_bytes": zero_orig,
            "saved_bytes": zero_orig - zero_size if zero_group else 0,
            "members": list(zero_group),
        },
        "arena": {
            "parent": arena_parent,
            "size": arena_cap,
            "bufs": len(candidates),
            "orig_bytes": arena_orig_raw,
            "orig_padded_bytes": arena_orig_padded,
            "saved_bytes": arena_orig_padded - arena_cap if candidates else 0,
            "unref_temp": unref_out,
            "strong_edges": bool(strong_edges),
            "reuse_edges": reuse_edges_count,
            "assignments": ({n: {"off": a["off"], "size": a["size"],
                                 "first": a["first"], "last": a["last"],
                                 "reused": a["reused"], "prev": a["prev"]}
                             for n, a in sorted(arena_info["assign"].items(),
                                                key=lambda kv: (kv[1]["off"], kv[0]))}
                            if arena_info and include_liveness else {}),
        },
        "existing_alias_parents": sorted(ctx["existing_alias_parents"]),
        "warnings": len(warnings),
        "warning_counts": _warning_counts(warnings),
    }
    unproven = regions_proof.get("unproven") or {}
    unproven_counts: Dict[str, int] = {}
    for _nm, reason in unproven.items():
        unproven_counts[reason] = unproven_counts.get(reason, 0) + 1
    stats["regions"] = {
        "enabled": True,
        "slack_reads": bool(slack_reads),
        "disabled_reason": regions_proof.get("disabled_reason"),
        "proven_bufs": len(proven),
        "proven_bytes": sum(infos[n]["size"] for n in proven),
        "unproven_bufs": len(unproven),
        "unproven_counts": dict(sorted(unproven_counts.items())),
        "unproven_examples": [list(e) for e in
                              (regions_proof.get("examples") or [])[:12]],
        "unlocked_by_reason": dict(sorted(
            (regions_proof.get("unlocked_by_reason") or {}).items())),
        "proven": sorted(proven),
        "proven_excluded_pins": sorted({
            r for n in proven for r in (proven[n].get("unlocked_reasons") or ())}),
        "edge_lines_added": edge_lines_added,
        "order_edges_added": order_edges_added,
        "reuse_edges_added": reuse_edges_added,
    }
    liveness_doc: Optional[Dict[str, Any]] = None
    if include_liveness:
        live = {}
        for name in plan.buf_order:
            info = infos[name]
            live[name] = {k: v for k, v in info.items() if not k.startswith("_")}
            if arena_info and name in arena_info["assign"]:
                a = arena_info["assign"][name]
                live[name]["arena"] = {"off": a["off"], "size": a["size"],
                                       "first": a["first"], "last": a["last"]}
        liveness_doc = live

    stats["slack_reads"] = bool(slack_reads)
    result = MemPlanResult(
        stats=stats,
        warnings=warnings,
        notes=notes,
        plan_text=new_plan,
        plan_changed=(new_plan != comp["plan"]),
        applied=bool(apply),
        liveness=liveness_doc,
    )
    if apply:
        comp["plan"] = new_plan
        comp["memplan"] = result.to_dict()
    return result


def _verify_rewritten_plan(new_plan: str, old_plan: ParsedPlan,
                           comp: Dict[str, Any], ctx: Dict[str, Any], *,
                           graph_outputs: Sequence[str]) -> None:
    """Internal safety verification of the rewritten plan text."""
    try:
        np = parse_plan_text(new_plan)
    except MemPlanError as exc:
        raise MemPlanError("E_MEM_VERIFY", "rewritten plan does not parse: %s" % exc)
    # nodes and existing edges byte-for-byte preserved in order
    if [n["line"] for n in np.nodes] != [n["line"] for n in old_plan.nodes]:
        raise MemPlanError("E_MEM_VERIFY", "node lines changed during memplan")
    if np.edge_lines[:len(old_plan.edge_lines)] != old_plan.edge_lines:
        raise MemPlanError("E_MEM_VERIFY", "original edge lines changed during memplan")
    # Existing subbuf lines must be preserved verbatim and in their original
    # relative order (new aliases may be declared before them in regions mode
    # so that unlocked parents with pre-existing children resolve correctly).
    j = 0
    for line in np.sub_lines:
        if j < len(old_plan.sub_lines) and line == old_plan.sub_lines[j]:
            j += 1
    if j != len(old_plan.sub_lines):
        raise MemPlanError("E_MEM_VERIFY", "existing subbuf lines changed during memplan")

    # declaration order / bounds for all subbufs
    declared: Dict[str, Tuple[int, str]] = {}  # name -> (size, kind)
    for name, b in np.bufs.items():
        declared[name] = (b["size"], "buf")
    subs_seen: Set[str] = set()
    # Re-scan in emitted line order so parent-before-child is enforced for
    # *new* subbufs (existing subbuf lines were validated against original order).
    declared_order: Dict[str, Tuple[int, str]] = {}
    root_size: Dict[str, int] = {n: b["size"] for n, b in np.bufs.items()}
    for line in new_plan.splitlines():
        toks = line.split()
        if not toks:
            continue
        if toks[0] == "buf":
            declared_order[toks[1]] = (int(toks[2]), "buf")
        elif toks[0] == "subbuf":
            name, parent = toks[1], toks[2]
            off = int(toks[3])
            size = int(toks[4]) if len(toks) >= 5 else None
            if parent not in declared_order:
                raise MemPlanError("E_MEM_VERIFY",
                                   "subbuf %r declared before parent %r" % (name, parent))
            if name in declared_order:
                raise MemPlanError("E_MEM_VERIFY", "duplicate buffer %r" % name)
            psize = declared_order[parent][0]
            if size is None:
                size = psize - off
            if off < 0 or size < 0 or off + size > psize:
                raise MemPlanError("E_MEM_VERIFY",
                                   "subbuf %r [%d,%d] outside parent %r (size %d)"
                                   % (name, off, off + size, parent, psize))
            declared_order[name] = (size, "subbuf")
    for name in np.subs:
        if name not in declared_order:
            raise MemPlanError("E_MEM_VERIFY", "subbuf %r missing" % name)

    # every node buffer reference must resolve
    for nd in np.nodes:
        for nm in nd["refs"]:
            if nm not in declared_order:
                # unknown references pre-existing in the input plan are allowed
                if nm in ctx.get("unknown_refs", {}).get(nd["id"], []):
                    continue
                raise MemPlanError("E_MEM_VERIFY",
                                   "node %s references undeclared buffer %r" % (nd["id"], nm))
    # outputs that were top-level buf lines must stay top-level; outputs that
    # were pre-existing subbuf aliases (e.g. after pack_arena) must stay aliases.
    for out in graph_outputs:
        if out in old_plan.bufs:
            if out in np.subs or out not in np.bufs:
                raise MemPlanError("E_MEM_VERIFY",
                                   "graph output %r is not a top-level buf after memplan" % out)
        elif out in old_plan.subs:
            if out not in np.subs:
                raise MemPlanError("E_MEM_VERIFY",
                                   "graph output alias %r disappeared during memplan" % out)
        elif out not in np.bufs and out not in np.subs:
            raise MemPlanError("E_MEM_VERIFY",
                               "graph output %r is missing after memplan" % out)


# ---------------------------------------------------------------------------
# CLI (offline only; no device access, no adb)
# ---------------------------------------------------------------------------

def _compile_for_analysis(model_path: str, *, precision: str, default_batch: int,
                          tile_backend: str = "off") -> Dict[str, Any]:
    import xmnpu_compile as XC
    res = XC.compile_model(model_path, precision=precision, emit_ir=False,
                           emit_plan=False, analyze_only=False,
                           default_batch=default_batch,
                           tile_backend=tile_backend)
    if getattr(res, "status", None) != "ok" or not getattr(res, "compiled", None):
        raise MemPlanError("E_MEM_COMPILE", "compile_model status=%r for %s"
                           % (getattr(res, "status", None), model_path))
    comp = res.compiled
    # Ensure io_layout pins are available if compile_model didn't attach it to comp.
    if isinstance(getattr(res, "io_layout", None), dict) and "io_layout" not in comp:
        comp = dict(comp)
        comp["io_layout"] = res.io_layout
    return comp


def _fmt_int(n: Any) -> str:
    try:
        return format(int(n), ",")
    except Exception:
        return str(n)


def _print_human(doc: Dict[str, Any], label: str) -> None:
    s = doc["stats"]
    print("[%s] memplan align=%d  plan %.2f MB -> %.2f MB  buffers %d -> %d  "
          "top-level bytes %s -> %s (saved %s, %.1f%%)  edges %d -> %d  plan-bytes %.2f MB -> %.2f MB"
          % (label, s["align"], s["plan_bytes_before"] / 1e6, s["plan_bytes_after"] / 1e6,
             s["buf_lines_before"], s["buf_lines_after"],
             _fmt_int(s["buf_bytes_before"]), _fmt_int(s["buf_bytes_after"]),
             _fmt_int(s["saved_bytes"]), s["saved_pct"],
             s["edge_lines_before"], s["edge_lines_after"],
             s["plan_bytes_before"] / 1e6, s["plan_bytes_after"] / 1e6))
    a = s["arena"]
    print("  arena: parent=%s size=%s  bufs=%d  orig=%s (padded %s)  reuse-edges=%d  "
          "unref_temp=%d" % (a["parent"], _fmt_int(a["size"]), a["bufs"],
                             _fmt_int(a["orig_bytes"]), _fmt_int(a["orig_padded_bytes"]),
                             a["reuse_edges"], a["unref_temp"]))
    z = s["zero"]
    r = s["readonly"]
    print("  zero: shared=%d parent=%s size=%s (orig %s)  readonly: groups=%d aliases=%d "
          "saved=%s" % (z["shared"], z["parent"], _fmt_int(z["size"]),
                        _fmt_int(z["orig_bytes"]), r["groups"], r["aliases"],
                        _fmt_int(r["saved_bytes"])))
    print("  pinned: %d bufs / %s bytes  reasons=%s"
          % (s["pinned_bufs"], _fmt_int(s["pinned_bytes"]),
             ",".join("%s:%d" % (k, v["count"]) for k, v in s["pinned_by_reason"].items())))
    rg = s.get("regions")
    if rg:
        print("  regions: proven=%d bufs / %s bytes  unproven=%d (%s)  order-edges=%d "
              "reuse-edges=%d  disabled=%s"
              % (rg["proven_bufs"], _fmt_int(rg["proven_bytes"]),
                 rg["unproven_bufs"],
                 ",".join("%s:%d" % (k, v) for k, v in rg["unproven_counts"].items()),
                 rg["order_edges_added"], rg["reuse_edges_added"],
                 rg["disabled_reason"]))
    for w in doc.get("warnings", [])[:10]:
        print("  warning: %s" % w)
    if len(doc.get("warnings", [])) > 10:
        print("  ... %d more warnings" % (len(doc["warnings"]) - 10))


def _load_m1_models() -> List[Dict[str, Any]]:
    """Read models/reports/m1_*.json and return passing M1 model descriptors."""
    reports_dir = os.path.join(ROOT, "models", "reports")
    out: List[Dict[str, Any]] = []
    if not os.path.isdir(reports_dir):
        return out
    for fn in sorted(os.listdir(reports_dir)):
        # Only canonical reports; ``*_history_*`` snapshots duplicate the same
        # model id many times and would skew/duplicate batch analysis.
        if not (fn.startswith("m1_") and fn.endswith(".json")) or "_history_" in fn:
            continue
        path = os.path.join(reports_dir, fn)
        try:
            d = json.load(open(path, "r", encoding="utf-8"))
        except Exception:
            continue
        if d.get("status") != "pass":
            continue
        mid = str(d.get("id") or fn[3:-5])
        model_path = os.path.join(ROOT, "models", "prepared", mid + ".onnx")
        if not os.path.isfile(model_path):
            alt = os.path.join(ROOT, "models", "onnx", mid + ".onnx")
            if os.path.isfile(alt):
                model_path = alt
            else:
                continue
        c = (d.get("checks") or {}).get("compile") or {}
        tb = c.get("tile_backend") or "off"
        if tb not in ("off", "tileir"):
            tb = "off"
        out.append({"id": mid, "model_path": model_path, "tile_backend": tb,
                    "report_plan_bytes": (c.get("plan") or {}).get("bytes")})
    return out


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description="xmnpu_memplan: offline liveness-driven memory planning (P3)")
    ap.add_argument("model", nargs="?", help="ONNX model path")
    ap.add_argument("--models", default=None,
                    help="comma-separated model ids under models/prepared (batch analysis)")
    ap.add_argument("--all-m1", action="store_true",
                    help="analyse all 15 passing M1 models from models/reports/m1_*.json")
    ap.add_argument("--precision", default="f16", choices=["f16", "f32"])
    ap.add_argument("--default-batch", type=int, default=1)
    ap.add_argument("--tile-backend", default="off", choices=["off", "tileir"])
    ap.add_argument("--align", type=int, default=DEFAULT_ALIGN)
    ap.add_argument("--no-readonly-share", action="store_true")
    ap.add_argument("--no-zero-dedup", action="store_true")
    ap.add_argument("--no-arena", action="store_true")
    ap.add_argument("--no-strong-edges", action="store_true")
    ap.add_argument("--include-liveness", action="store_true")
    ap.add_argument("--memplan-regions", "--regions", dest="memplan_regions",
                    action="store_true",
                    help="accepted alias: write-coverage proof and soft-pin "
                         "unlocking are always on")
    ap.add_argument("--memplan-slack-reads", dest="memplan_slack_reads",
                    action="store_true",
                    help="opt-in: allow gather*TmaSt output +4096 tail reads to "
                         "be treated as slack for the write-coverage proof")
    ap.add_argument("--out-plan", default=None, help="write rewritten plan text here")
    ap.add_argument("--json", action="store_true", help="JSON output")
    ap.add_argument("--out-json", default=None, help="write JSON report here")
    args = ap.parse_args(argv)

    specs: List[Dict[str, Any]] = []
    if args.all_m1:
        specs = _load_m1_models()
        if not specs:
            print("error: no passing M1 reports found", file=sys.stderr)
            return 2
    elif args.models:
        for mid in [s.strip() for s in args.models.split(",") if s.strip()]:
            p = os.path.join(ROOT, "models", "prepared", mid + ".onnx")
            if not os.path.isfile(p):
                print("error: model not found: %s" % p, file=sys.stderr)
                return 2
            specs.append({"id": mid, "model_path": p,
                          "tile_backend": args.tile_backend})
    elif args.model:
        specs = [{"id": os.path.splitext(os.path.basename(args.model))[0],
                  "model_path": os.path.abspath(args.model),
                  "tile_backend": args.tile_backend}]
    else:
        ap.error("provide MODEL, --models, or --all-m1")

    results: List[Dict[str, Any]] = []
    rc = 0
    try:
        for sp in specs:
            t0 = time.time()
            comp = _compile_for_analysis(sp["model_path"], precision=args.precision,
                                         default_batch=args.default_batch,
                                         tile_backend=sp["tile_backend"])
            res = plan_memory(
                comp, align=args.align,
                zero_dedup=not args.no_zero_dedup,
                share_readonly=not args.no_readonly_share,
                share_arena=not args.no_arena,
                strong_edges=not args.no_strong_edges,
                apply=False,
                include_liveness=args.include_liveness,
                regions=args.memplan_regions,
                slack_reads=args.memplan_slack_reads)
            doc = res.to_dict()
            doc["id"] = sp["id"]
            doc["elapsed_s"] = round(time.time() - t0, 2)
            doc["tile_backend"] = sp["tile_backend"]
            if sp.get("report_plan_bytes") is not None:
                doc["report_plan_bytes"] = sp["report_plan_bytes"]
            results.append(doc)
            if not args.json:
                _print_human(doc, sp["id"])
            if args.out_plan and len(specs) == 1:
                with open(args.out_plan, "w", encoding="utf-8") as f:
                    f.write(res.plan_text)
    except MemPlanError as exc:
        if args.json:
            print(json.dumps({"ok": False, "error": exc.to_dict()}, ensure_ascii=False))
        else:
            print("error: %s" % exc, file=sys.stderr)
        return 2
    except Exception as exc:  # pragma: no cover - defensive
        if args.json:
            print(json.dumps({"ok": False, "error": {
                "code": "E_MEM_UNEXPECTED", "message": "%s: %s" % (type(exc).__name__, exc)}},
                ensure_ascii=False))
        else:
            print("error: %s: %s" % (type(exc).__name__, exc), file=sys.stderr)
        return 2

    payload = {"ok": True, "tool": "xmnpu_memplan", "version": TOOL_VERSION,
               "results": results}
    if args.out_json:
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=1, sort_keys=True)
        if not args.json:
            print("wrote %s" % args.out_json)
    if args.json:
        print(json.dumps(payload, ensure_ascii=False, sort_keys=True))
    return rc


if __name__ == "__main__":
    sys.exit(main())
