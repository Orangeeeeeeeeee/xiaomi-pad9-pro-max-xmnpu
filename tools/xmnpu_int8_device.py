#!/usr/bin/env python3
"""Exact-First int8 QConv device decomposition prototype (offline, numpy).

This module is the *offline prototype* for task-89: it decomposes every
semantic ``qconv_i8`` node of the int8 P1 models into a plan made only of
already-existing device primitives plus the few explicitly-flagged new
primitives that the plan-level prototype still has to land:

    A packing (im2col):   u8 copy2d recipes (existing primitive)
    exactconv (per K chunk):  u8 x s8 -> f32 int-exact partial (existing
                              ``exactconv.elf`` phases=1, broadcast weights)
    int32 merge:          f32 partials -> int32 sum + B_i32   (NEW: int32_add)
    DD requant:           int32 * r32 + yzp -> round/clip u8  (NEW: dd_requant)
    output stitch:        copy2d rows=n_pix copy=oc            (existing)

It does NOT modify the graph compiler or any kernel.  It provides:

* geometry inventory + chunking under the exactconv TMA 8 KB windows and the
  2^23 exact-in-f32 bound;
* ``pack_a`` / ``pack_b`` / ``reference_exact`` cross-checks against
  :mod:`xmnpu_exactconv_ops` (host packing round-trips);
* weight broadcast scheme (B P1 pitch=0, one packed row) and its memory
  numbers vs the replicated fallback;
* a numpy interpreter (``run_plan`` / ``simulate_model``) that executes the
  plan fragments (copy2d recipes, exactconv partials, int32 merge, DD
  requant) and reproduces the P1 semantic interpreter bit-exactly.

All arithmetic conventions are documented in ``notes/xmnpu-int8-lowering.md``
and the numeric constraints are asserted throughout.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import math
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))

import xmnpu_exactconv_ops as EO  # noqa: E402
import xmnpu_onnx_int8 as I8  # noqa: E402
import xmnpu_onnx_importer as IM  # noqa: E402
import xmnpu_lowering as L  # noqa: E402
import xmnpu_int8_ops as IO  # noqa: E402
from xmnpu_ir import XmnpuError  # noqa: E402

f32 = np.float32

TILE = 512
TMA_WINDOW = 8192
EXACT_BUDGET = 1 << 23          # max |partial| must fit exactly in f32 (< 2^24)
MAX_C_CHUNK = 256               # 255*128*256 = 8,355,840 <= 2^23
MAX_PARTIAL_ABS = 255 * 128     # per K position (u8 input, s8 weight)
MAX_ROWS_COPY2D = 60000         # TMA u16 row dim limit used by xmnpu_ops
# First shipping path is replicated (broadcast is pitch=0 TMA, not yet
# device-verified; see kc-ir note).  Set to "broadcast" only for inventory
# numbers / after the dedicated single-node probe passes.
DEFAULT_W_MODE = "replicated"


def _err(code: str, msg: str, **kw) -> XmnpuError:
    return XmnpuError(code, msg, **kw)


# ---------------------------------------------------------------------------
# geometry
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class QConvGeom:
    N: int
    C: int
    H: int
    W: int
    OC: int
    KH: int
    KW: int
    pt: int
    pb: int
    pl: int
    pr: int
    sh: int
    sw: int
    group: int
    out_dtype: str
    Cg: int

    @property
    def Hp(self) -> int:
        return self.H + self.pt + self.pb

    @property
    def Wp(self) -> int:
        return self.W + self.pl + self.pr

    @property
    def OH(self) -> int:
        return (self.H + self.pt + self.pb - self.KH) // self.sh + 1

    @property
    def OW(self) -> int:
        return (self.W + self.pl + self.pr - self.KW) // self.sw + 1

    @property
    def n_pix(self) -> int:
        return self.N * self.OH * self.OW

    @property
    def OCp(self) -> int:
        return (self.OC + 7) // 8 * 8

    @property
    def is_dw(self) -> bool:
        return self.group > 1

    @property
    def kind(self) -> str:
        return "dw" if self.is_dw else "std"

    @property
    def needs_xpad(self) -> bool:
        return bool(self.pt or self.pb or self.pl or self.pr)

    def as_dict(self) -> Dict[str, Any]:
        return {
            "N": self.N, "C": self.C, "H": self.H, "W": self.W, "OC": self.OC,
            "KH": self.KH, "KW": self.KW,
            "pads": [self.pt, self.pl, self.pb, self.pr],
            "strides": [self.sh, self.sw], "group": self.group,
            "OH": self.OH, "OW": self.OW, "n_pix": self.n_pix,
            "OCp": self.OCp, "kind": self.kind, "out_dtype": self.out_dtype,
        }


def parse_qconv_geom(nd: Dict[str, Any], out_dtype: str) -> QConvGeom:
    """Parse a semantic ``qconv_i8`` node into :class:`QConvGeom`."""
    attrs = nd.get("attrs", {})
    x_shape = list(attrs.get("x_shape") or [])
    w_shape = list(attrs.get("w_shape") or [])
    if len(x_shape) != 4 or len(w_shape) != 4:
        raise _err("E_INT8_DEVICE_GEOM", "qconv %r: bad x_shape/w_shape %r/%r"
                   % (nd.get("out"), x_shape, w_shape), node=nd.get("out"))
    N, C, H, W = [int(v) for v in x_shape]
    OC, Cg, KH, KW = [int(v) for v in w_shape]
    ks = attrs.get("kernel_shape") or [KH, KW]
    if [int(v) for v in ks] != [KH, KW]:
        raise _err("E_INT8_DEVICE_GEOM",
                   "qconv %r: kernel_shape %r != w_shape %r" % (nd.get("out"), ks, w_shape),
                   node=nd.get("out"))
    pads = [int(v) for v in (attrs.get("pads") or [0, 0, 0, 0])]
    if len(pads) != 4:
        raise _err("E_INT8_DEVICE_GEOM", "qconv %r: bad pads %r" % (nd.get("out"), pads),
                   node=nd.get("out"))
    strides = [int(v) for v in (attrs.get("strides") or [1, 1])]
    dil = [int(v) for v in (attrs.get("dilations") or [1, 1])]
    if dil != [1, 1]:
        raise _err("E_INT8_DEVICE_DILATION",
                   "qconv %r: dilation %r unsupported by prototype" % (nd.get("out"), dil),
                   node=nd.get("out"))
    if str(attrs.get("auto_pad", "NOTSET")) not in ("NOTSET", ""):
        raise _err("E_INT8_DEVICE_GEOM",
                   "qconv %r: auto_pad %r unsupported" % (nd.get("out"), attrs.get("auto_pad")),
                   node=nd.get("out"))
    group = int(attrs.get("group", 1) or 1)
    if group == 1 and Cg != C:
        raise _err("E_INT8_DEVICE_GEOM",
                   "qconv %r: group=1 but w_shape Cg=%d != C=%d" % (nd.get("out"), Cg, C),
                   node=nd.get("out"))
    if group != 1 and not (group == C == OC and Cg == 1):
        raise _err("E_INT8_DEVICE_GROUP",
                   "qconv %r: only group=1 and depthwise (group=C=OC) are supported, "
                   "got group=%d C=%d OC=%d Cg=%d" % (nd.get("out"), group, C, OC, Cg),
                   node=nd.get("out"))
    if out_dtype not in ("u8", "i8"):
        raise _err("E_INT8_DEVICE_GEOM", "qconv %r: unsupported out dtype %r"
                   % (nd.get("out"), out_dtype), node=nd.get("out"))
    pt, pl, pb, pr = pads
    if min(pt, pl, pb, pr) < 0 or min(strides) < 1 or min(KH, KW) < 1:
        raise _err("E_INT8_DEVICE_GEOM", "qconv %r: bad pads/strides/kernel"
                   % (nd.get("out"),), node=nd.get("out"))
    return QConvGeom(N=N, C=C, H=H, W=W, OC=OC, KH=KH, KW=KW,
                     pt=pt, pb=pb, pl=pl, pr=pr, sh=strides[0], sw=strides[1],
                     group=group, out_dtype=out_dtype, Cg=Cg)


# ---------------------------------------------------------------------------
# chunking / plan data structures
# ---------------------------------------------------------------------------
def _oc_chunk_sizes(geom: QConvGeom) -> List[int]:
    """OC chunk sizes (all powers of two dividing 512).

    Depthwise always uses 8-channel blocks (block-diagonal phase layout);
    dense convs pad OC to a multiple of 8 then greedily take the largest
    power-of-two chunk (512, 256, ..., 8).
    """
    OCp = geom.OCp
    if geom.is_dw:
        return [8] * (OCp // 8)
    out: List[int] = []
    rem = OCp
    for oc in (512, 256, 128, 64, 32, 16, 8):
        while rem >= oc:
            out.append(oc)
            rem -= oc
    if rem != 0:
        raise _err("E_INT8_DEVICE_CHUNK", "OCp %d not decomposable" % OCp)
    return out


def _k_cap_flat(ocs: int) -> int:
    """Max number of K positions per exactconv chunk for flattened A (std)."""
    R = TILE // ocs
    cap = min(TMA_WINDOW // (R * 1), TMA_WINDOW // (ocs * 1), 1024, MAX_C_CHUNK)
    return cap


def _k_cap_dw(ocs: int = 8) -> int:
    R = TILE // ocs
    return min(TMA_WINDOW // (R * 1), TMA_WINDOW // (ocs * 1), 1024, MAX_C_CHUNK)


@dataclass
class AChunk:
    """One packed A buffer (im2col slice) shared by exactconv chunks."""
    key: Tuple[Any, ...]
    kind: str
    k0: int
    klen: int
    n_pix: int
    n_pad: int
    block_c0: int
    buf: str
    zero_init: bool
    alias_x: bool = False
    recipes: List[Dict[str, Any]] = field(default_factory=list)

    @property
    def nbytes(self) -> int:
        if self.alias_x:
            return 0
        return self.n_pad * self.klen


@dataclass
class ExactChunk:
    idx: int
    span_idx: int
    oc_idx: int
    o0: int
    oc: int
    k0: int
    klen: int
    R: int
    n_pix: int
    n_pad: int
    n_blocks: int
    a_key: Tuple[Any, ...]
    a_buf: str
    b_buf: str
    c_buf: str
    spec: EO.ExactConvSpec
    w_mode: str
    tma: List[str]
    a_bytes: int
    b_row_bytes: int
    b_buf_bytes: int
    c_bytes: int
    max_partial_bound: int


@dataclass
class OcSpan:
    span_idx: int
    o0: int
    oc: int
    R: int
    n_pix: int
    n_pad: int
    chunks: List[ExactChunk] = field(default_factory=list)
    out_copy: int = 0
    out_dst_off: int = 0
    merge_buf: str = ""
    req_buf: str = ""

    def as_dict(self) -> Dict[str, Any]:
        return {
            "span_idx": self.span_idx, "o0": self.o0, "oc": self.oc,
            "R": self.R, "n_pix": self.n_pix, "n_pad": self.n_pad,
            "n_chunks": len(self.chunks),
            "out_copy": self.out_copy, "out_dst_off": self.out_dst_off,
        }


@dataclass
class QConvPlan:
    node_out: str
    geom: QConvGeom
    w_mode: str
    Ktot: int
    xzp: int
    yzp: int
    xs: float
    ys: float
    r32: np.ndarray                 # [OCp] f32
    B_i32: np.ndarray               # [OCp] int32
    spans: List[OcSpan]
    a_chunks: List[AChunk]
    xpad: Optional[Dict[str, Any]]
    virt: Dict[str, Dict[str, Any]]  # name -> {dtype, bytes, init?}
    stats: Dict[str, Any] = field(default_factory=dict)

    # -- plan fragments -----------------------------------------------------
    @property
    def exact_chunks(self) -> List[ExactChunk]:
        return [c for sp in self.spans for c in sp.chunks]

    def exact_n_nodes(self) -> int:
        return len(self.exact_chunks)

    def copy2d_n_nodes(self) -> int:
        n = sum(len(a.recipes) for a in self.a_chunks)
        if self.xpad is not None:
            n += len(self.xpad["nodes"])
        return n

    def aux_n_nodes(self) -> int:
        return sum(1 for a in self.a_chunks if a.zero_init)

    def exact_node_dicts(self) -> List[Dict[str, Any]]:
        """Serialisable exactconv plan fragment (for later lowering)."""
        out = []
        for c in self.exact_chunks:
            out.append({
                "op": "exactconv",
                "name": "%s_ec%d" % (self.node_out, c.idx),
                "out": c.c_buf,
                "in": [c.a_buf, c.b_buf],
                "spec": dataclasses.asdict(c.spec),
                "n_pix": c.n_pad,
                "n_blocks": c.n_blocks,
                "tma": c.tma,
                "bytes": {"A": c.a_bytes, "B": c.b_buf_bytes, "C": c.c_bytes},
                "weight_mode": c.w_mode,
            })
        return out

    def arithmetic_constraints(self) -> Dict[str, Any]:
        """Numeric bounds that guarantee bit-exactness of the decomposition."""
        g = self.geom
        bound = 0
        for c in self.exact_chunks:
            bound = max(bound, c.max_partial_bound)
        max_r = float(np.max(np.abs(self.r32[: g.OC]))) if g.OC else 0.0
        max_b = int(np.max(np.abs(self.B_i32.astype(np.int64)))) if self.B_i32.size else 0
        return {
            "max_partial_abs_bound": int(bound),
            "exact_budget": int(EXACT_BUDGET),
            "partial_within_budget": bool(bound <= EXACT_BUDGET),
            "partial_within_f32_exact": bool(bound < (1 << 24)),
            "max_ratio_abs": max_r,
            "max_b_i32_abs": max_b,
            "xzp": int(self.xzp), "yzp": int(self.yzp),
            "xs": float(self.xs), "ys": float(self.ys),
        }


# ---------------------------------------------------------------------------
# constants / env helpers
# ---------------------------------------------------------------------------
def _np_dtype(dt: str) -> np.dtype:
    m = {"u8": np.uint8, "i8": np.int8, "u16": np.uint16, "i16": np.int16,
         "u32": np.uint32, "i32": np.int32, "f16": np.float16, "f32": np.float32,
         "f64": np.float64, "u64": np.uint64, "i64": np.int64}
    if dt not in m:
        raise _err("E_INT8_DEVICE_DTYPE", "unknown dtype %r" % (dt,))
    return np.dtype(m[dt])


def _buf_dtype(meta: Dict[str, Any]) -> np.dtype:
    dt = str(meta.get("dtype", ""))
    if dt in ("u8", "i8", "u16", "i16", "u32", "i32", "f16", "f32", "f64",
              "u64", "i64"):
        return _np_dtype(dt)
    return I8._NP[dt]


def _decode_init(hexstr: str, dt: np.dtype, shape: Sequence[int]) -> np.ndarray:
    s = str(hexstr)
    raw = bytes.fromhex(s[4:] if s.startswith("hex:") else s)
    arr = np.frombuffer(raw, dtype=dt).reshape(tuple(int(v) for v in shape)).copy()
    return arr


def const_env_from_ir(ir: Dict[str, Any]) -> Dict[str, np.ndarray]:
    """All const buffers of a semantic/legacy IR, keyed by buffer name."""
    env: Dict[str, np.ndarray] = {}
    for name, meta in ir["buffers"].items():
        if meta.get("role") == "const":
            init = str(meta.get("init", ""))
            if not init.startswith("hex:"):
                if init.startswith("hex:"):
                    pass
                raise _err("E_INT8_DEVICE_CONST", "const buffer %r has no hex init" % (name,))
            dt = _buf_dtype(meta)
            shape = meta.get("shape") or []
            arr = _decode_init(init, dt, shape)
            env[name] = arr
    return env


def _scalar(env: Dict[str, np.ndarray], name: str, dt: np.dtype, default=None):
    if not name:
        if default is None:
            raise _err("E_INT8_DEVICE_CONST", "missing scalar input")
        return default
    if name not in env:
        raise _err("E_INT8_DEVICE_CONST", "missing const buffer %r" % (name,))
    a = np.asarray(env[name])
    if a.size == 0:
        return default if default is not None else np.zeros((), dtype=dt)
    return a.reshape(-1)[0].astype(dt)


# ---------------------------------------------------------------------------
# DD (double-double) arithmetic helpers (shared with tests)
# ---------------------------------------------------------------------------
def two_prod(a, b):
    a = np.asarray(a, dtype=f32)
    b = np.asarray(b, dtype=f32)
    p = a * b
    e = (np.float64(a).astype(np.float64) * np.float64(b)
         - np.float64(p)).astype(f32)
    return p, e


def two_sum(a, b):
    s = (a + b).astype(f32)
    v = (s - a).astype(f32)
    e = ((a - (s - v)).astype(f32) + (b - v).astype(f32)).astype(f32)
    return s, e


def quick_two_sum(a, b):
    s = (a + b).astype(f32)
    e = (b - (s - a)).astype(f32)
    return s, e


def dd_add(x, y):
    s, e = two_sum(x[0], y[0])
    e = (e + x[1] + y[1]).astype(f32)
    return quick_two_sum(s, e)


def dd_mul_i32_r32(acc_i32, r32):
    """acc_i32 * r32 as a non-overlapping f32 pair (exact product split)."""
    hi = acc_i32.astype(f32)
    lo = (acc_i32.astype(np.float64) - hi.astype(np.float64)).astype(f32)
    ph, eh = two_prod(hi, r32)
    pl, el = two_prod(lo, r32)
    return dd_add((ph, eh), (pl, el))


def _clip_round(R64: np.ndarray, out_dtype: str) -> np.ndarray:
    lo, hi = (0, 255) if out_dtype == "u8" else (-128, 127)
    R = np.clip(np.asarray(R64, dtype=np.float64), lo, hi)
    return np.round(R).astype(np.uint8 if out_dtype == "u8" else np.int8)


def i32_wrap(x) -> np.ndarray:
    """Two's-complement wrap to int32 (ONNX QLinearConv accumulator rule)."""
    return ((np.asarray(x, dtype=np.int64) + (1 << 31)) % (1 << 32)
            - (1 << 31)).astype(np.int32)


def dd_requant(tot_i32: np.ndarray, r32: np.ndarray, yzp: int, out_dtype: str):
    """DD requant: output = round_even(clip(tot_i32 * r32 + yzp)).

    ``tot_i32``: int32 [*, oc]; ``r32``: f32 [oc].  Returns (y, R64_view).
    """
    tot_i32 = np.asarray(tot_i32, dtype=np.int32)
    rr = np.asarray(r32, dtype=f32)
    hi, lo = dd_mul_i32_r32(tot_i32, rr)
    yz = np.full(hi.shape, f32(yzp), dtype=f32)
    hi, lo = dd_add((hi, lo), (yz, np.zeros_like(yz)))
    R64 = hi.astype(np.float64) + lo.astype(np.float64)
    return _clip_round(R64, out_dtype), R64


def f32_requant(tot_i32: np.ndarray, r32: np.ndarray, yzp: int, out_dtype: str):
    """Naive f32 requant (demonstrates why DD is necessary)."""
    tot_i32 = np.asarray(tot_i32, dtype=np.int32)
    rr = np.asarray(r32, dtype=f32)
    R32 = (tot_i32.astype(f32) * rr).astype(f32) + f32(yzp)
    R32 = R32.astype(f32)
    return _clip_round(R32.astype(np.float64), out_dtype), R32.astype(np.float64)


def exact64_requant(tot_i32: np.ndarray, r32: np.ndarray, yzp: int, out_dtype: str):
    """f64 reference of the ONNX reference formula (golden semantics)."""
    tot_i32 = np.asarray(tot_i32, dtype=np.int32)
    rr = np.asarray(r32, dtype=f32)
    R64 = tot_i32.astype(np.float64) * rr.astype(np.float64) + np.float64(yzp)
    return _clip_round(R64, out_dtype), R64


# ---------------------------------------------------------------------------
# recipes: copy2d execution + A packing
# ---------------------------------------------------------------------------
def _norm_recipe(r: Dict[str, Any]) -> Dict[str, Any]:
    d = dict(r)
    d.setdefault("dtype", "u8")
    return d


def _exec_copy2d(bufs: Dict[str, np.ndarray], nd: Dict[str, Any]) -> None:
    """Execute one copy2d node on flat u8 buffers (numpy interpreter)."""
    src = bufs[nd["src"]].reshape(-1)
    dst = bufs[nd["dst"]].reshape(-1)
    rows = int(nd["rows"])
    copy = int(nd["copy"])
    if rows < 1 or copy < 1:
        return
    sr = int(nd["src_row"])
    dr = int(nd["dst_row"])
    so = int(nd["src_off"])
    do = int(nd["dst_off"])
    if sr < 1 or dr < 1:
        raise _err("E_INT8_DEVICE_RECIPE", "bad copy2d row stride %r/%r" % (sr, dr))
    if so < 0 or do < 0:
        raise _err("E_INT8_DEVICE_RECIPE", "negative copy2d offset")
    if so + (rows - 1) * sr + copy > src.size:
        raise _err("E_INT8_DEVICE_RECIPE",
                   "copy2d src OOB: need %d has %d" % (so + (rows - 1) * sr + copy, src.size))
    if do + (rows - 1) * dr + copy > dst.size:
        raise _err("E_INT8_DEVICE_RECIPE",
                   "copy2d dst OOB: need %d has %d" % (do + (rows - 1) * dr + copy, dst.size))
    s = np.lib.stride_tricks.as_strided(src[so:], shape=(rows, copy),
                                        strides=(sr, 1), writeable=False)
    d = np.lib.stride_tricks.as_strided(dst[do:], shape=(rows, copy),
                                        strides=(dr, 1), writeable=True)
    d[:] = s


def _make_xpad_recipe(node: str, geom: QConvGeom, xzp: int) -> Dict[str, Any]:
    """Pre-pad x (NHWC u8) spatially with value xzp via copy2d.

    Layout contract: xpad is [N, Hp, Wp, C] flattened.  Every copy2d node
    uses ``src_row == copy`` (a broadcast row via TMA p1/p2 W < p3 W is not
    supported by the hardware: the source box is clamped to the tensor row
    width).  Top/bottom and left/right strips come from small const buffers
    repeated xzp; one interior copy2d per batch item reproduces x.
    """
    N, H, W, C = geom.N, geom.H, geom.W, geom.C
    Hp, Wp = geom.Hp, geom.Wp
    pt, pb, pl, pr = geom.pt, geom.pb, geom.pl, geom.pr
    xpad_buf = "%s_xpad" % node
    pad_consts: List[Dict[str, Any]] = []
    nodes: List[Dict[str, Any]] = []
    row_bytes = Wp * C
    if pt or pb:
        tb_buf = "%s_pad_tb" % node
        pad_consts.append({"buf": tb_buf,
                           "len": int((pt + pb) * row_bytes)})
        for n in range(N):
            if pt:
                nodes.append(_norm_recipe({
                    "op": "copy2d", "src": tb_buf, "dst": xpad_buf,
                    "dtype": "u8", "rows": pt, "copy": row_bytes,
                    "src_row": row_bytes, "dst_row": row_bytes,
                    "src_off": 0, "dst_off": n * Hp * row_bytes,
                }))
            if pb:
                nodes.append(_norm_recipe({
                    "op": "copy2d", "src": tb_buf, "dst": xpad_buf,
                    "dtype": "u8", "rows": pb, "copy": row_bytes,
                    "src_row": row_bytes, "dst_row": row_bytes,
                    "src_off": 0,
                    "dst_off": (n * Hp + pt + H) * row_bytes,
                }))
    if pl:
        l_buf = "%s_pad_l" % node
        pad_consts.append({"buf": l_buf, "len": int(H * pl * C)})
        for n in range(N):
            nodes.append(_norm_recipe({
                "op": "copy2d", "src": l_buf, "dst": xpad_buf,
                "dtype": "u8", "rows": H, "copy": pl * C,
                "src_row": pl * C, "dst_row": row_bytes,
                "src_off": 0,
                "dst_off": (n * Hp + pt) * row_bytes,
            }))
    if pr:
        r_buf = "%s_pad_r" % node
        pad_consts.append({"buf": r_buf, "len": int(H * pr * C)})
        for n in range(N):
            nodes.append(_norm_recipe({
                "op": "copy2d", "src": r_buf, "dst": xpad_buf,
                "dtype": "u8", "rows": H, "copy": pr * C,
                "src_row": pr * C, "dst_row": row_bytes,
                "src_off": 0,
                "dst_off": (n * Hp + pt) * row_bytes + (pl + W) * C,
            }))
    for n in range(N):
        nodes.append(_norm_recipe({
            "op": "copy2d", "src": "x", "dst": xpad_buf, "dtype": "u8",
            "rows": H, "copy": W * C, "src_row": W * C, "dst_row": row_bytes,
            "src_off": n * H * W * C,
            "dst_off": (n * Hp + pt) * row_bytes + pl * C,
        }))
    return {
        "buf": xpad_buf,
        "pad_byte": int(xzp),
        "pad_consts": pad_consts,
        "shape": [N, Hp, Wp, C],
        "bytes": int(N * Hp * Wp * C),
        "nodes": nodes,
    }


def _make_a_recipes(node: str, geom: QConvGeom, a: AChunk,
                    use_xpad: bool, tag: str) -> None:
    """Fill ``a.recipes`` (copy2d list) for one A chunk.

    K order is *tap-major*: k = tap * C + c for standard conv (tap=kh*KW+kw),
    and k = tap * 8 + cl for depthwise.  That lets one copy2d copy C (resp.
    up to 8) contiguous input channels per output pixel.
    """
    N, C = geom.N, geom.C
    OH, OW = geom.OH, geom.OW
    src = "%s_xpad" % node if use_xpad else "x"
    Hsrc, Wsrc = (geom.Hp, geom.Wp) if use_xpad else (geom.H, geom.W)
    k0, klen = a.k0, a.klen
    dst = a.buf
    recipes: List[Dict[str, Any]] = []

    def emit(kind: str, kh: int, kw: int, c_lo: int, copy: int, dst_col: int):
        if copy <= 0:
            return
        # fast path: 1x1, pad0, stride1 -> all output pixels are affine in src
        if (geom.KH == 1 and geom.KW == 1 and not use_xpad and
                geom.sh == 1 and geom.sw == 1 and geom.N == 1):
            rows = a.n_pix
            # may exceed copy2d row limit only for >60000 pixels; band if needed
            base_src = c_lo
            off = 0
            while off < rows:
                r = min(MAX_ROWS_COPY2D, rows - off)
                recipes.append(_norm_recipe({
                    "op": "copy2d", "src": src, "dst": dst, "dtype": "u8",
                    "rows": r, "copy": copy, "src_row": C, "dst_row": klen,
                    "src_off": base_src + off * C,
                    "dst_off": off * klen + dst_col,
                }))
                off += r
            return
        if (geom.KH == 1 and geom.KW == 1 and not use_xpad and
                geom.sh == 1 and geom.sw == 1 and geom.N > 1):
            # pixels across batch are contiguous; same fast path works for all N
            rows = a.n_pix
            off = 0
            while off < rows:
                r = min(MAX_ROWS_COPY2D, rows - off)
                recipes.append(_norm_recipe({
                    "op": "copy2d", "src": src, "dst": dst, "dtype": "u8",
                    "rows": r, "copy": copy, "src_row": C, "dst_row": klen,
                    "src_off": c_lo + off * C,
                    "dst_off": off * klen + dst_col,
                }))
                off += r
            return
        for n in range(N):
            for oh in range(OH):
                row = n * Hsrc + oh * geom.sh + kh
                base = ((row * Wsrc) + kw) * C + c_lo
                recipes.append(_norm_recipe({
                    "op": "copy2d", "src": src, "dst": dst, "dtype": "u8",
                    "rows": OW, "copy": copy, "src_row": geom.sw * C,
                    "dst_row": klen,
                    "src_off": base,
                    "dst_off": (n * OH + oh) * OW * klen + dst_col,
                }))

    if a.kind == "std":
        for kh in range(geom.KH):
            for kw in range(geom.KW):
                t = kh * geom.KW + kw
                t0, t1 = t * C, (t + 1) * C
                c_lo = max(t0, k0)
                c_hi = min(t1, k0 + klen)
                if c_hi <= c_lo:
                    continue
                emit("std", kh, kw, c_lo - t0, c_hi - c_lo, t0 + (c_lo - t0) - k0)
    else:
        c0 = a.block_c0
        for kh in range(geom.KH):
            for kw in range(geom.KW):
                t = kh * geom.KW + kw
                t0, t1 = t * 8, (t + 1) * 8
                k_lo = max(t0, k0)
                k_hi = min(t1, k0 + klen)
                if k_hi <= k_lo:
                    continue
                cl_lo = k_lo - t0
                cl_hi = k_hi - t0
                c_start = c0 + cl_lo
                c_end = min(c0 + cl_hi, C)
                if c_end <= c_start:
                    continue
                emit("dw", kh, kw, c_start, c_end - c_start, t0 + cl_lo - k0)
    a.recipes = recipes


def _a_zero_init_needed(geom: QConvGeom, kind: str, k0: int, klen: int,
                        block_c0: int) -> bool:
    """True when some columns of the A chunk are never written by recipes."""
    if kind == "std":
        return False
    c0 = block_c0
    for kh in range(geom.KH):
        for kw in range(geom.KW):
            t = kh * geom.KW + kw
            # column range [t*8, t*8+8) clipped to real channels
            for cl in range(8):
                k = t * 8 + cl
                if k < k0 or k >= k0 + klen:
                    continue
                if c0 + cl >= geom.C:
                    return True
    return False


# ---------------------------------------------------------------------------
# weights / A reference matrices
# ---------------------------------------------------------------------------
def build_weight_matrices(geom: QConvGeom, w: np.ndarray, w_zp: np.ndarray,
                          node: Optional[str] = None):
    """Return (Wmat, sumW, B_i32) for the tap-major decomposition.

    ``Wmat``: int8 [OCp, Ktot] (pad rows zero); for dense convs Ktot=KH*KW*C
    with k=tap*C+c; for depthwise it is the 8-channel block-diagonal layout
    k=tap*8+cl per block (caller slices block rows).
    """
    w = np.asarray(w)
    OC, Cg, KH, KW = [int(v) for v in w.shape]
    if w.dtype != np.int8:
        w = w.astype(np.int8)
    OCp = geom.OCp
    wzn = np.asarray(w_zp).reshape(-1)
    if wzn.size and np.any(wzn != 0):
        raise _err("E_INT8_DEVICE_WZP", "weight zero_point must be 0 for prototype",
                   node=node)
    if geom.is_dw:
        # block diagonal: rows per block 8, columns per block KH*KW*8;
        # global Wmat padded to OCp rows x KH*KW*8 columns is per-block, so
        # we store a dict-like matrix per block in the plan builder instead.
        raise ValueError("use build_dw_block_matrix for depthwise")
    # standard: w[oc, c, kh, kw] -> Wmat[oc, (kh*KW+kw)*C + c]
    if Cg != geom.C:
        raise _err("E_INT8_DEVICE_GEOM", "weight Cg %d != geom C %d" % (Cg, geom.C))
    C = geom.C
    W = w.transpose(0, 2, 3, 1).reshape(OC, KH * KW * C)
    Wmat = np.zeros((OCp, KH * KW * C), dtype=np.int8)
    Wmat[:OC] = W
    sumW = Wmat.astype(np.int64).sum(axis=1)
    return Wmat, sumW


def build_dw_block_matrix(geom: QConvGeom, w: np.ndarray, block_c0: int) -> np.ndarray:
    """8-channel depthwise block matrix [8, KH*KW*8] (int8) for block c0."""
    OC, Cg, KH, KW = [int(v) for v in w.shape]
    if Cg != 1:
        raise _err("E_INT8_DEVICE_GEOM", "depthwise weight Cg=%d != 1" % Cg)
    Wb = np.zeros((8, KH * KW * 8), dtype=np.int8)
    for j in range(8):
        oc = block_c0 + j
        if oc >= OC:
            continue
        ww = np.asarray(w[oc, 0], dtype=np.int8).reshape(KH, KW)
        for tap in range(KH * KW):
            Wb[j, tap * 8 + j] = ww.reshape(-1)[tap]
    return Wb


def build_A_reference(geom: QConvGeom, x: np.ndarray, xzp: int,
                      block_c0: Optional[int] = None) -> np.ndarray:
    """Reference tap-major A matrix [n_pix, K] from physical NHWC u8 x.

    For depthwise (block_c0 not None) K=KH*KW*8 and columns whose channel
    c0+cl >= C are zero (weights are zero there).
    """
    x = np.asarray(x)
    N, H, W, C = geom.N, geom.H, geom.W, geom.C
    Hp, Wp = geom.Hp, geom.Wp
    Cpad = geom.OCp if block_c0 is not None else C
    xpad = np.full((N, Hp, Wp, Cpad), int(xzp), dtype=np.uint8)
    xpad[:, geom.pt:geom.pt + H, geom.pl:geom.pl + W, :C] = x
    taps = []
    n_pix = geom.n_pix
    if block_c0 is None:
        for kh in range(geom.KH):
            for kw in range(geom.KW):
                sub = xpad[:, kh: kh + (geom.OH - 1) * geom.sh + 1: geom.sh,
                           kw: kw + (geom.OW - 1) * geom.sw + 1: geom.sw, :]
                taps.append(sub.reshape(n_pix, C))
        return np.concatenate(taps, axis=1)
    c0 = block_c0
    for kh in range(geom.KH):
        for kw in range(geom.KW):
            sub = xpad[:, kh: kh + (geom.OH - 1) * geom.sh + 1: geom.sh,
                       kw: kw + (geom.OW - 1) * geom.sw + 1: geom.sw,
                       c0:c0 + 8].reshape(n_pix, 8)
            for cl in range(8):
                if c0 + cl >= C:
                    sub[:, cl] = 0
            taps.append(sub)
    return np.concatenate(taps, axis=1)


# ---------------------------------------------------------------------------
# plan builder
# ---------------------------------------------------------------------------
def build_plan(nd: Dict[str, Any], consts: Dict[str, np.ndarray],
               metas: Dict[str, Any], w_mode: str = DEFAULT_W_MODE) -> QConvPlan:
    """Build the Exact-First plan for one semantic ``qconv_i8`` node."""
    if w_mode not in ("broadcast", "replicated"):
        raise _err("E_INT8_DEVICE_MODE", "bad weight_mode %r" % (w_mode,))
    out = nd["out"]
    ins = list(nd["in"])
    if len(ins) < 8:
        raise _err("E_INT8_DEVICE_GEOM", "qconv %r: expected >=8 inputs, got %d"
                   % (out, len(ins)), node=out)
    x_name, w_name, ws_name = str(ins[0]), str(ins[3]), str(ins[4])
    for cname, what, idx in ((w_name, "weight", 3), (ws_name, "w_scale", 4),
                             (str(ins[1]), "x_scale", 1),
                             (str(ins[2]), "x_zero_point", 2),
                             (str(ins[6]), "y_scale", 6),
                             (str(ins[7]), "y_zero_point", 7)):
        if cname and cname not in consts:
            raise _err("E_INT8_DEVICE_CONST",
                       "qconv %r: missing constant input[%d] %r (%s)"
                       % (out, idx, cname, what), node=out)
    xm = metas.get(x_name)
    if xm is None:
        raise _err("E_INT8_DEVICE_GEOM", "qconv %r: input buffer %r missing"
                   % (out, x_name), node=out)
    if str(xm.get("dtype", "")).lower() != "u8":
        raise _err("E_INT8_DEVICE_DTYPE",
                   "qconv %r: input %r dtype %r is not u8"
                   % (out, x_name, xm.get("dtype")), node=out)
    w_arr = np.asarray(consts[w_name])
    if w_arr.dtype != np.int8:
        raise _err("E_INT8_DEVICE_DTYPE",
                   "qconv %r: weight %r dtype %s is not i8"
                   % (out, w_name, w_arr.dtype), node=out)
    # validate weight zero point here so the error carries the node
    w_zp_arr = (np.asarray(consts.get(str(ins[5]), np.zeros(1, np.int8)))
                if str(ins[5]) else np.zeros(1, np.int8))
    if np.asarray(w_zp_arr).reshape(-1).size and \
            np.any(np.asarray(w_zp_arr).reshape(-1) != 0):
        raise _err("E_INT8_DEVICE_WZP",
                   "qconv %r: weight zero_point must be 0 for prototype" % out,
                   node=out)
    g_out = metas[out]
    out_dtype = str(g_out.get("dtype", "u8")).lower()
    geom = parse_qconv_geom(nd, out_dtype)
    # physical shape of input / output must agree with the geometry
    for m_name, meta in ((x_name, xm), (out, g_out)):
        sh = [int(v) for v in (meta.get("physical_shape") or meta.get("shape") or [])]
        if meta.get("layout") == "NHWC" and len(sh) == 4:
            pass
        elif len(sh) == 4:
            sh = [sh[0], sh[2], sh[3], sh[1]]
        else:
            raise _err("E_INT8_DEVICE_GEOM",
                       "qconv %r: buffer %r shape %r is not 4D"
                       % (out, m_name, meta.get("shape")), node=out)
        exp = ([geom.N, geom.H, geom.W, geom.C] if m_name == x_name else
               [geom.N, geom.OH, geom.OW, geom.OC])
        if sh != exp:
            raise _err("E_INT8_DEVICE_GEOM",
                       "qconv %r: buffer %r physical shape %r != expected %r"
                       % (out, m_name, sh, exp), node=out)
    xs = float(f32(np.asarray(consts[str(ins[1])]).reshape(-1)[0]))
    xzp = int(np.asarray(consts[str(ins[2])]).reshape(-1)[0])
    w = w_arr
    ws = np.asarray(consts[ws_name], dtype=f32).reshape(-1)
    wzp = w_zp_arr
    ys = float(f32(np.asarray(consts[str(ins[6])]).reshape(-1)[0]))
    yzp = int(np.asarray(consts[str(ins[7])]).reshape(-1)[0])
    bias = None
    if len(ins) > 8 and ins[8] and ins[8] in consts:
        bias = np.asarray(consts[ins[8]], dtype=np.int32).reshape(-1)
    if ws.size != geom.OC:
        raise _err("E_INT8_DEVICE_GEOM", "qconv %r: w_scale size %d != OC %d"
                   % (out, ws.size, geom.OC), node=out)
    if np.frombuffer(w.tobytes(), dtype=np.int8).size != geom.OC * geom.Cg * geom.KH * geom.KW:
        raise _err("E_INT8_DEVICE_GEOM", "qconv %r: weight bytes mismatch" % (out,), node=out)
    w = w.reshape(geom.OC, geom.Cg, geom.KH, geom.KW).astype(np.int8)

    if geom.is_dw:
        Wstd = None
        sumW = np.zeros(geom.OCp, dtype=np.int64)
        for j in range(geom.OC):
            sumW[j] = int(w[j].astype(np.int64).sum())
    else:
        Wstd, sumW = build_weight_matrices(geom, w, wzp, node=out)
    b_pad = np.zeros(geom.OCp, dtype=np.int64)
    if bias is not None:
        m = min(geom.OC, bias.size)
        b_pad[:m] = bias[:m].astype(np.int64)
    B_i32_long = b_pad - int(xzp) * sumW
    B_i32 = ((B_i32_long + (1 << 31)) % (1 << 32) - (1 << 31)).astype(np.int32)
    r32 = np.zeros(geom.OCp, dtype=f32)
    r32[:geom.OC] = (f32(xs) * ws[:geom.OC].astype(f32) / f32(ys)).astype(f32)

    node_tag = "%s" % (out,)
    xpad = _make_xpad_recipe(node_tag, geom, xzp) if geom.needs_xpad else None
    virt: Dict[str, Dict[str, Any]] = {}
    if xpad is not None:
        virt[xpad["buf"]] = {"dtype": "u8", "bytes": xpad["bytes"], "init": "zero"}
        for pc in xpad["pad_consts"]:
            virt[pc["buf"]] = {"dtype": "u8", "bytes": pc["len"],
                               "init": "fill:%d" % xzp}

    Ktot = (geom.KH * geom.KW * 8) if geom.is_dw else (geom.KH * geom.KW * geom.C)
    oc_sizes = _oc_chunk_sizes(geom)
    spans: List[OcSpan] = []
    a_map: Dict[Tuple[Any, ...], AChunk] = {}
    chunks_flat: List[ExactChunk] = []
    idx = 0
    o_acc = 0
    for si, ocs in enumerate(oc_sizes):
        o0 = o_acc
        o_acc += ocs
        R = TILE // ocs
        n_pix = geom.n_pix
        n_pad = (n_pix + R - 1) // R * R
        n_blocks = n_pad // R
        span = OcSpan(span_idx=si, o0=o0, oc=ocs, R=R, n_pix=n_pix, n_pad=n_pad,
                      out_copy=min(ocs, geom.OC - o0) if o0 < geom.OC else 0,
                      out_dst_off=o0)
        span.merge_buf = "%s_m%d" % (node_tag, si)
        span.req_buf = "%s_q%d" % (node_tag, si)
        virt[span.merge_buf] = {"dtype": "i32", "bytes": n_pad * ocs * 4}
        virt[span.req_buf] = {"dtype": out_dtype, "bytes": n_pad * ocs}
        cap = _k_cap_dw(ocs) if geom.is_dw else _k_cap_flat(ocs)
        k_count = 0
        k0 = 0
        # depthwise: Ktot is per 8-channel block; standard: Ktot global
        while k0 < Ktot:
            klen = min(cap, Ktot - k0)
            if klen <= 0:
                raise _err("E_INT8_DEVICE_CHUNK", "bad klen")
            block_c0 = o0 if geom.is_dw else 0
            akind = geom.kind
            alias_x = (
                akind == "std" and not geom.needs_xpad and
                geom.KH == 1 and geom.KW == 1 and
                geom.sh == 1 and geom.sw == 1 and
                k0 == 0 and klen == Ktot and n_pad == n_pix
            )
            akey = (akind, block_c0, k0, klen, n_pad)
            a = a_map.get(akey)
            if a is None:
                a_buf = "x" if alias_x else "%s_a%d" % (node_tag, len(a_map))
                zero_init = _a_zero_init_needed(geom, akind, k0, klen, block_c0)
                a = AChunk(key=akey, kind=akind, k0=k0, klen=klen,
                           n_pix=n_pix, n_pad=n_pad, block_c0=block_c0,
                           buf=a_buf, zero_init=zero_init, alias_x=alias_x)
                if not alias_x:
                    _make_a_recipes(node_tag, geom, a,
                                    use_xpad=(xpad is not None), tag=str(akey))
                a_map[akey] = a
                if not alias_x:
                    virt[a_buf] = {"dtype": "u8", "bytes": a.nbytes, "init": "zero"}
            try:
                spec = EO.ExactConvSpec(
                    in_kind="u8", w_kind="s8", out_kind="f32",
                    C=int(klen), OC=int(ocs), phases=1, phase_base=0,
                    bias=False, post_scale=None, w_scale=1.0,
                    weight_mode=w_mode).norm()
                EO.validate_spec(spec)
            except (ValueError, AssertionError) as exc:
                raise _err("E_INT8_DEVICE_GEOM",
                           "qconv %r: invalid exactconv spec C=%d OC=%d: %s"
                           % (out, klen, ocs, exc), node=out)
            max_b = MAX_PARTIAL_ABS * klen
            if max_b > EXACT_BUDGET:
                raise _err("E_INT8_DEVICE_BOUND",
                           "chunk C=%d bound %d > 2^23" % (klen, max_b), node=out)
            b_buf = "%s_ec%d_b" % (node_tag, idx)
            c_buf = "%s_ec%d_c" % (node_tag, idx)
            try:
                tma = EO.tma_arg_strings(spec, n_pad)
            except (ValueError, AssertionError) as exc:
                raise _err("E_INT8_DEVICE_WINDOW",
                           "qconv %r: exactconv TMA window error: %s" % (out, exc),
                           node=out)
            a_bytes = int(R * klen * 1)
            b_row = int(klen * ocs * 1)
            if a_bytes > TMA_WINDOW or b_row > TMA_WINDOW:
                raise _err("E_INT8_DEVICE_WINDOW",
                           "TMA window exceeded A=%d B=%d" % (a_bytes, b_row), node=out)
            b_buf_bytes = int(b_row if w_mode == "broadcast" else b_row * n_blocks)
            c_bytes = int(n_pad * ocs * 4)
            ch = ExactChunk(idx=idx, span_idx=si, oc_idx=k_count, o0=o0, oc=ocs,
                            k0=k0, klen=klen, R=R, n_pix=n_pix, n_pad=n_pad,
                            n_blocks=n_blocks, a_key=akey, a_buf=a.buf,
                            b_buf=b_buf, c_buf=c_buf, spec=spec, w_mode=w_mode,
                            tma=tma, a_bytes=a_bytes, b_row_bytes=b_row,
                            b_buf_bytes=b_buf_bytes, c_bytes=c_bytes,
                            max_partial_bound=int(max_b))
            span.chunks.append(ch)
            chunks_flat.append(ch)
            virt[b_buf] = {"dtype": "s8", "bytes": b_buf_bytes}
            virt[c_buf] = {"dtype": "f32", "bytes": c_bytes}
            idx += 1
            k_count += 1
            k0 += klen
        spans.append(span)
    plan = QConvPlan(node_out=out, geom=geom, w_mode=w_mode, Ktot=Ktot,
                     xzp=xzp, yzp=yzp, xs=xs, ys=ys, r32=r32, B_i32=B_i32,
                     spans=spans, a_chunks=list(a_map.values()), xpad=xpad,
                     virt=virt)
    plan.stats = {
        "exact_nodes": len(chunks_flat),
        "merge_nodes": len(spans),
        "requant_nodes": len(spans),
        "copy2d_nodes": plan.copy2d_n_nodes(),
        "zero_nodes": plan.aux_n_nodes(),
        "oc_chunks": oc_sizes,
        "n_pix": geom.n_pix,
        "R_values": sorted({sp.R for sp in spans}),
    }
    return plan


def plan_window_stats(plan: QConvPlan) -> Dict[str, Any]:
    chs = plan.exact_chunks
    return {
        "max_c": max((c.klen for c in chs), default=0),
        "max_a_window": max((c.a_bytes for c in chs), default=0),
        "max_b_row": max((c.b_row_bytes for c in chs), default=0),
        "max_partial_bound": max((c.max_partial_bound for c in chs), default=0),
    }


# ---------------------------------------------------------------------------
# weight packing / chunk matrices
# ---------------------------------------------------------------------------
def chunk_b_matrix(plan: QConvPlan, ch: ExactChunk, w: np.ndarray) -> np.ndarray:
    """Return [klen, oc] int8 B matrix for one exactconv chunk (tap-major)."""
    geom = plan.geom
    if geom.is_dw:
        Wb = build_dw_block_matrix(geom, w, ch.o0)
        return np.ascontiguousarray(Wb[:, ch.k0: ch.k0 + ch.klen].T, dtype=np.int8)
    Wstd, _ = build_weight_matrices(geom, w, np.zeros(1, np.int8))
    B = Wstd[ch.o0: ch.o0 + ch.oc, ch.k0: ch.k0 + ch.klen]
    return np.ascontiguousarray(B.T, dtype=np.int8)


def pack_chunk_b(plan: QConvPlan, ch: ExactChunk, w: np.ndarray) -> bytes:
    B = chunk_b_matrix(plan, ch, w)
    return EO.pack_b(ch.spec, [B], None, ch.n_blocks)


def pack_chunk_a(plan: QConvPlan, ch: ExactChunk, A: np.ndarray) -> bytes:
    """Pack an A matrix [n_pix, klen] (or [n_pad, klen]) for exactconv."""
    A = np.asarray(A)
    if A.ndim != 2:
        raise _err("E_INT8_DEVICE_SHAPE", "A must be 2D")
    if A.shape[1] != ch.klen:
        raise _err("E_INT8_DEVICE_SHAPE", "A klen %d != %d" % (A.shape[1], ch.klen))
    if A.shape[0] < ch.n_pad:
        A = np.vstack([A, np.zeros((ch.n_pad - A.shape[0], A.shape[1]), dtype=A.dtype)])
    if A.shape[0] > ch.n_pad:
        A = A[:ch.n_pad]
    return EO.pack_a(ch.spec, np.ascontiguousarray(A, dtype=np.uint8)[None, :, :])


# ---------------------------------------------------------------------------
# numpy interpreter of the plan
# ---------------------------------------------------------------------------
def _exactconv_ref(A_u8: np.ndarray, B_s8: np.ndarray) -> np.ndarray:
    """Exact phases=1 exactconv reference: int exact -> f32 partial.

    Equivalent to EO.reference_exact for a phases=1 spec: the sum per output
    is bounded by 2^23 and hence exact in f32 regardless of accumulation
    order; we use int64/float64 matrix math (exact here) and cast to f32.
    """
    A = A_u8.astype(np.float64)
    B = B_s8.astype(np.float64)
    P = A @ B
    if not np.all(P == np.round(P)):
        raise AssertionError("exactconv partial is not integer")
    if np.max(np.abs(P)) >= (1 << 24):
        raise AssertionError("exactconv partial exceeds f32 exact range")
    return P.astype(f32)


def make_plan_buffers(plan: QConvPlan, x_flat: np.ndarray) -> Dict[str, np.ndarray]:
    bufs: Dict[str, np.ndarray] = {"x": x_flat}
    for name, v in plan.virt.items():
        if v.get("init") == "zero":
            bufs[name] = np.zeros(int(v["bytes"]), dtype=_np_dtype(v["dtype"]))
    if plan.xpad is not None:
        for pc in plan.xpad["pad_consts"]:
            bufs[pc["buf"]] = np.full(int(pc["len"]),
                                      int(plan.xpad["pad_byte"]), dtype=np.uint8)
    return bufs


def execute_a_chunks(plan: QConvPlan, x_flat: np.ndarray,
                     bufs: Optional[Dict[str, np.ndarray]] = None) -> Dict[str, np.ndarray]:
    """Execute xpad + all copy2d A recipes; returns the buffer dict."""
    if bufs is None:
        bufs = make_plan_buffers(plan, x_flat)
    else:
        bufs["x"] = x_flat
        for name, v in plan.virt.items():
            if name not in bufs:
                if v.get("init") == "zero":
                    bufs[name] = np.zeros(int(v["bytes"]), dtype=_np_dtype(v["dtype"]))
        if plan.xpad is not None:
            for pc in plan.xpad["pad_consts"]:
                bufs[pc["buf"]] = np.full(int(pc["len"]),
                                          int(plan.xpad["pad_byte"]), dtype=np.uint8)
    if plan.xpad is not None:
        for nd in plan.xpad["nodes"]:
            _exec_copy2d(bufs, nd)
    for a in plan.a_chunks:
        for nd in a.recipes:
            _exec_copy2d(bufs, nd)
    return bufs


def materialize_b_buffers(plan: QConvPlan, w: np.ndarray,
                          bufs: Optional[Dict[str, np.ndarray]] = None
                          ) -> Dict[str, np.ndarray]:
    """Materialise every chunk's B buffer bytes (pack_chunk_b) into ``bufs``.

    This is the bridge a real GC lowering needs: each ``b_buf`` custom buffer
    is filled from a compile-time constant (replicated: n_blocks rows,
    broadcast: 1 row).  The numpy interpreter then reads B only from
    ``bufs[ch.b_buf]`` so the packed layout is exercised end-to-end.
    """
    if bufs is None:
        bufs = {}
    w = np.asarray(w, dtype=np.int8)
    for ch in plan.exact_chunks:
        raw = pack_chunk_b(plan, ch, w)
        exp = int(plan.virt[ch.b_buf]["bytes"])
        if len(raw) != exp:
            raise _err("E_INT8_DEVICE_SHAPE",
                       "packed B len %d != virt bytes %d for %s"
                       % (len(raw), exp, ch.b_buf))
        bufs[ch.b_buf] = np.frombuffer(raw, dtype=np.int8).copy()
    return bufs


def run_plan(plan: QConvPlan, x_phys: np.ndarray, w: np.ndarray, *,
             mode: str = "dd",
             w_mode: Optional[str] = None,
             bufs: Optional[Dict[str, np.ndarray]] = None,
             return_stats: bool = False):
    """Execute one QConv plan with numpy; returns physical NHWC output.

    ``mode``: 'dd' (DD requant), 'exact64' (f64 reference), 'f32' (naive).
    """
    if w_mode is not None and w_mode != plan.w_mode:
        raise _err("E_INT8_DEVICE_MODE", "plan w_mode %r != %r" % (plan.w_mode, w_mode))
    g = plan.geom
    x = np.asarray(x_phys, dtype=np.uint8)
    if x.shape != (g.N, g.H, g.W, g.C):
        raise _err("E_INT8_DEVICE_SHAPE", "x shape %r != %r"
                   % (x.shape, (g.N, g.H, g.W, g.C)))
    w = np.asarray(w, dtype=np.int8).reshape(g.OC, g.Cg, g.KH, g.KW)
    x_flat = np.ascontiguousarray(x).reshape(-1)
    bufs = execute_a_chunks(plan, x_flat, bufs)
    bufs = materialize_b_buffers(plan, w, bufs)
    y = np.zeros((g.n_pix, g.OC), dtype=np.uint8 if g.out_dtype == "u8" else np.int8)
    max_abs_acc = 0
    n_partial = 0
    for sp in plan.spans:
        # 1) exactconv partials (f32 int-exact) -> int64 sum
        acc = np.zeros((sp.n_pad, sp.oc), dtype=np.int64)
        for ch in sp.chunks:
            A = bufs[ch.a_buf].reshape(ch.n_pad, ch.klen)
            B = bufs[ch.b_buf][: ch.klen * ch.oc].reshape(ch.klen, ch.oc)
            part = _exactconv_ref(A, B)
            acc += part.astype(np.int64)
            n_partial += 1
        # 2) int32 merge with B_i32 (wrap semantics like golden int32 cast)
        b = plan.B_i32[sp.o0: sp.o0 + sp.oc].astype(np.int64)
        tot = acc + b.reshape(1, -1)
        max_abs_acc = max(max_abs_acc, int(np.max(np.abs(tot))) if tot.size else 0)
        tot32 = i32_wrap(tot)
        # 3) requant on real output channels only
        nreal = min(sp.oc, g.OC - sp.o0) if sp.o0 < g.OC else 0
        if nreal <= 0:
            continue
        if mode == "dd":
            yq, _ = dd_requant(tot32[:sp.n_pix, :nreal],
                               plan.r32[sp.o0: sp.o0 + nreal],
                               int(plan.yzp), g.out_dtype)
        elif mode == "exact64":
            yq, _ = exact64_requant(tot32[:sp.n_pix, :nreal],
                                    plan.r32[sp.o0: sp.o0 + nreal],
                                    int(plan.yzp), g.out_dtype)
        elif mode == "f32":
            yq, _ = f32_requant(tot32[:sp.n_pix, :nreal],
                                plan.r32[sp.o0: sp.o0 + nreal],
                                int(plan.yzp), g.out_dtype)
        else:
            raise _err("E_INT8_DEVICE_MODE", "bad mode %r" % (mode,))
        y[:, sp.o0: sp.o0 + nreal] = yq
    out = y.reshape(g.N, g.OH, g.OW, g.OC)
    if return_stats:
        return out, {"max_abs_acc": max_abs_acc, "n_exactconv": n_partial}
    return out


# ---------------------------------------------------------------------------
# model-level helpers: env init, golden pass, device-pass simulation
# ---------------------------------------------------------------------------
def init_physical_env(ir: Dict[str, Any], feed_logical: np.ndarray) -> Dict[str, np.ndarray]:
    """Init all buffers as physical arrays; feed is logical NCHW float32."""
    metas = ir["buffers"]
    env: Dict[str, np.ndarray] = {}
    for name, meta in metas.items():
        dt = _buf_dtype(meta)
        role = meta.get("role")
        if role == "const":
            init = str(meta.get("init", ""))
            env[name] = _decode_init(init, dt, meta.get("shape") or [])
        elif role == "input":
            # external graph input: NCHW f32 -> physical NHWC (same as I8)
            logical_shape = meta.get("shape") or []
            arr = np.asarray(feed_logical, dtype=dt)
            if meta.get("layout") == "NHWC":
                per = meta.get("physical_shape") or I8._phys_shape(meta.get("shape", []), "NHWC")
                # logical is NCHW -> transpose to NHWC
                arr = np.ascontiguousarray(np.transpose(arr, (0, 2, 3, 1)))
                assert list(arr.shape) == list(per), (arr.shape, per)
            env[name] = arr
        else:
            pshape = meta.get("physical_shape") or meta.get("shape") or []
            env[name] = np.zeros(tuple(int(v) for v in pshape), dtype=dt)
    return env


def golden_forward(ir: Dict[str, Any], feed_logical: np.ndarray,
                   stop_before: Optional[str] = None) -> Dict[str, np.ndarray]:
    env = init_physical_env(ir, feed_logical)
    metas = ir["buffers"]
    for nd in ir["nodes"]:
        if stop_before is not None and nd.get("out") == stop_before:
            break
        IO.interpret_node(nd, env, metas)
    return env


_GOLDEN_CACHE: Dict[str, Dict[str, np.ndarray]] = {}


def build_model_plans(ir: Dict[str, Any],
                      w_mode: str = DEFAULT_W_MODE) -> Dict[str, QConvPlan]:
    consts = const_env_from_ir(ir)
    metas = ir["buffers"]
    plans: Dict[str, QConvPlan] = {}
    for nd in ir["nodes"]:
        if nd.get("op") == "qconv_i8":
            plans[nd["out"]] = build_plan(nd, consts, metas, w_mode=w_mode)
    return plans


def simulate_model(ir: Dict[str, Any], feed_logical: np.ndarray, *,
                   mode: str = "dd", w_mode: str = DEFAULT_W_MODE,
                   plans: Optional[Dict[str, QConvPlan]] = None,
                   check_golden: bool = True,
                   collect_layers: bool = False) -> Dict[str, Any]:
    """Run the whole semantic IR with every qconv_i8 executed by run_plan."""
    consts = const_env_from_ir(ir)
    metas = ir["buffers"]
    if plans is None:
        plans = build_model_plans(ir, w_mode=w_mode)
    env = init_physical_env(ir, feed_logical)
    gold_env = init_physical_env(ir, feed_logical) if check_golden else None
    stats: Dict[str, Any] = {
        "qconv_layers": 0, "qconv_mismatch": 0, "qconv_elems": 0,
        "qconv_layers_bad": 0, "max_abs_acc": 0, "n_exactconv": 0,
        "layers": [],
    }
    t0 = time.time()
    for nd in ir["nodes"]:
        op = nd.get("op")
        out = nd.get("out")
        if op == "qconv_i8":
            plan = plans[out]
            ins = nd["in"]
            x = env[ins[0]]
            w = consts[ins[3]]
            bias = consts[ins[8]] if len(ins) > 8 and ins[8] and ins[8] in consts else None
            if bias is not None:
                # bias is already folded into plan.B_i32 at build_plan time
                pass
            got, st = run_plan(plan, x, w, mode=mode, w_mode=w_mode,
                               return_stats=True)
            if gold_env is not None:
                IO.interpret_node(nd, gold_env, metas)
                gold = gold_env[out]
                if got.shape != gold.shape:
                    raise AssertionError("qconv %r shape %r != golden %r"
                                         % (out, got.shape, gold.shape))
                if got.dtype != gold.dtype:
                    raise AssertionError("qconv %r dtype %r != golden %r"
                                         % (out, got.dtype, gold.dtype))
                nm = int(np.count_nonzero(got != gold))
                stats["qconv_mismatch"] += nm
                stats["qconv_elems"] += int(got.size)
                if nm:
                    stats["qconv_layers_bad"] += 1
                    if len(stats["layers"]) < 3:
                        d = np.abs(got.astype(np.int32) - gold.astype(np.int32))
                        idx = tuple(int(v) for v in np.unravel_index(int(np.argmax(d)), d.shape))
                        stats["layers"].append({
                            "out": out, "mismatch": nm, "total": int(got.size),
                            "maxdiff": int(d.max()), "first": idx,
                            "got": int(got[idx]), "gold": int(gold[idx]),
                        })
                stats["layers"].append({"out": out, "mismatch": nm})
            env[out] = got
            stats["qconv_layers"] += 1
            stats["max_abs_acc"] = max(stats["max_abs_acc"], st["max_abs_acc"])
            stats["n_exactconv"] += st["n_exactconv"]
        else:
            IO.interpret_node(nd, env, metas)
            if gold_env is not None:
                IO.interpret_node(nd, gold_env, metas)
    stats["seconds"] = time.time() - t0
    out_name = ir["outputs"][0]
    om = metas[out_name]
    got_logical = np.asarray(I8._to_logical(env[out_name], om))
    if check_golden:
        gold_logical = np.asarray(I8._to_logical(gold_env[out_name], om))
        stats["final_equal_golden"] = bool(np.array_equal(got_logical, gold_logical))
        stats["output_sha256"] = _sha256_bytes(np.ascontiguousarray(got_logical).tobytes())
        stats["out_name"] = om.get("logical_name", out_name)
    stats["env"] = env
    stats["output"] = got_logical
    if not collect_layers:
        stats.pop("layers", None)
    return stats


def _sha256_bytes(b: bytes) -> str:
    import hashlib
    return hashlib.sha256(b).hexdigest()


# ---------------------------------------------------------------------------
# model inventory
# ---------------------------------------------------------------------------
def _layer_inventory(plan: QConvPlan) -> Dict[str, Any]:
    g = plan.geom
    stats = plan.stats
    b_bcast = sum(c.b_row_bytes for c in plan.exact_chunks)
    b_repl = sum(c.b_buf_bytes for c in plan.exact_chunks if c.w_mode == "replicated")
    # recompute replicated total for a broadcast plan
    b_repl_total = sum(c.b_row_bytes * c.n_blocks for c in plan.exact_chunks)
    a_unique_bytes = sum(a.nbytes for a in plan.a_chunks)
    c_bytes = sum(c.c_bytes for c in plan.exact_chunks)
    return {
        "node": plan.node_out,
        "geom": g.as_dict(),
        "Ktot": plan.Ktot,
        "OCp": g.OCp,
        "oc_chunks": stats["oc_chunks"],
        "exact_nodes": stats["exact_nodes"],
        "merge_nodes": stats["merge_nodes"],
        "requant_nodes": stats["requant_nodes"],
        "copy2d_nodes": stats["copy2d_nodes"],
        "zero_nodes": stats["zero_nodes"],
        "n_pix": g.n_pix,
        "n_pad_values": sorted({sp.n_pad for sp in plan.spans}),
        "R_values": stats["R_values"],
        "a_bytes": int(a_unique_bytes),
        "b_bytes_broadcast": int(b_bcast),
        "b_bytes_replicated": int(b_repl_total),
        "partial_c_bytes": int(c_bytes),
        "xpad_bytes": int(plan.xpad["bytes"]) if plan.xpad else 0,
        "b_i32_bytes": int(plan.B_i32.nbytes),
        "r32_bytes": int(plan.r32.nbytes),
        "constraints": plan.arithmetic_constraints(),
        "window": plan_window_stats(plan),
    }


def inventory(ir: Dict[str, Any], w_mode: str = DEFAULT_W_MODE) -> Dict[str, Any]:
    """Model-wide geometry / memory / node-count inventory of qconv plans."""
    metas = ir["buffers"]
    consts = const_env_from_ir(ir)
    layers = []
    totals = {
        "qconv": 0, "exact_nodes": 0, "merge_nodes": 0, "requant_nodes": 0,
        "copy2d_nodes": 0, "zero_nodes": 0,
        "a_bytes": 0, "b_bytes_broadcast": 0, "b_bytes_replicated": 0,
        "partial_c_bytes": 0, "xpad_bytes": 0, "b_i32_bytes": 0, "r32_bytes": 0,
        "max_abs_acc_bound": 0,
    }
    for nd in ir["nodes"]:
        if nd.get("op") != "qconv_i8":
            continue
        plan = build_plan(nd, consts, metas, w_mode=w_mode)
        li = _layer_inventory(plan)
        layers.append(li)
        totals["qconv"] += 1
        for k in ("exact_nodes", "merge_nodes", "requant_nodes", "copy2d_nodes",
                  "zero_nodes", "a_bytes", "b_bytes_broadcast",
                  "b_bytes_replicated", "partial_c_bytes", "xpad_bytes",
                  "b_i32_bytes", "r32_bytes"):
            totals[k] += li[k]
        totals["max_abs_acc_bound"] = max(totals["max_abs_acc_bound"],
                                          li["constraints"]["max_b_i32_abs"])
    totals["total_bytes_broadcast"] = (
        totals["a_bytes"] + totals["b_bytes_broadcast"] + totals["partial_c_bytes"] +
        totals["xpad_bytes"] + totals["b_i32_bytes"] + totals["r32_bytes"])
    totals["total_bytes_replicated"] = (
        totals["a_bytes"] + totals["b_bytes_replicated"] + totals["partial_c_bytes"] +
        totals["xpad_bytes"] + totals["b_i32_bytes"] + totals["r32_bytes"])
    # op census (all nodes)
    op_counts: Dict[str, int] = {}
    for nd in ir["nodes"]:
        op_counts[nd.get("op")] = op_counts.get(nd.get("op"), 0) + 1
    return {
        "w_mode": w_mode,
        "qconv_layers": len(layers),
        "totals": totals,
        "op_counts": op_counts,
        "max_partial_bound": max((l["constraints"]["max_partial_abs_bound"] for l in layers),
                                 default=0),
        "max_c_chunk": max((l["window"]["max_c"] for l in layers), default=0),
        "max_a_window": max((l["window"]["max_a_window"] for l in layers), default=0),
        "max_b_row": max((l["window"]["max_b_row"] for l in layers), default=0),
        "layers": layers,
    }


# ---------------------------------------------------------------------------
# model loading (for tests / __main__)
# ---------------------------------------------------------------------------
MODELS = {
    "mobile": ("mobilenetv2_int8.onnx", "mobilenetv2_int8.ref.npz"),
    "shuffle": ("shufflenetv2_int8.onnx", "shufflenetv2_int8.ref.npz"),
}


def load_model_ir(tag: str):
    onnx_name, ref_name = MODELS[tag]
    onnx_path = ROOT / "models/prepared" / onnx_name
    ref_path = ROOT / "models/golden" / ref_name
    g = IM.import_onnx(onnx_path)
    ir = L.lower_graph(g, precision="f32").legacy_ir
    z = np.load(ref_path)
    in_key = next(k for k in z.files if k.startswith("in::"))
    out_key = next(k for k in z.files if k.startswith("out::"))
    return ir, np.asarray(z[in_key], dtype=np.float32), np.asarray(z[out_key], dtype=np.float32)


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Exact-First int8 QConv plan inventory")
    ap.add_argument("--model", choices=sorted(MODELS), default=None)
    ap.add_argument("--json", default=None, help="write full inventory JSON to this path")
    ap.add_argument("--w-mode", choices=("broadcast", "replicated"),
                    default=DEFAULT_W_MODE)
    ap.add_argument("--no-layers", action="store_true")
    args = ap.parse_args(argv)
    tags = [args.model] if args.model else ["mobile", "shuffle"]
    all_inv = {}
    for tag in tags:
        ir, _, _ = load_model_ir(tag)
        inv = inventory(ir, w_mode=args.w_mode)
        all_inv[tag] = inv
        t = inv["totals"]
        print("[%s] qconv=%d exactconv=%d merge=%d requant=%d copy2d=%d zero=%d"
              % (tag, t["qconv"], t["exact_nodes"], t["merge_nodes"],
                 t["requant_nodes"], t["copy2d_nodes"], t["zero_nodes"]))
        print("  B: broadcast=%d B replicated=%d B (x%.1f saving); A=%d partialC=%d xpad=%d"
              % (t["b_bytes_broadcast"], t["b_bytes_replicated"],
                 t["b_bytes_replicated"] / max(1, t["b_bytes_broadcast"]),
                 t["a_bytes"], t["partial_c_bytes"], t["xpad_bytes"]))
        print("  max C chunk=%d max A window=%d max B row=%d max partial bound=%d (2^23=%d)"
              % (inv["max_c_chunk"], inv["max_a_window"], inv["max_b_row"],
                 inv["max_partial_bound"], EXACT_BUDGET))
        print("  op counts: %s" % (json.dumps(inv["op_counts"], sort_keys=True),))
        if not args.no_layers:
            for l in inv["layers"]:
                g = l["geom"]
                print("   %-28s %sx%s C%d OC%d g%d K%dx%d s%d pad%d "
                      "oc=%s exact=%d copy2d=%d n_pix=%d"
                      % (l["node"], g["H"], g["W"], g["C"], g["OC"], g["group"],
                         g["KH"], g["KW"], g["strides"][0], g["pads"][0],
                         l["oc_chunks"], l["exact_nodes"], l["copy2d_nodes"], l["n_pix"]))
        if args.json:
            Path(args.json).write_text(json.dumps(inv, indent=1, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
