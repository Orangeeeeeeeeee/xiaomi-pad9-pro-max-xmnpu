#!/usr/bin/env python3
"""Offline Exact-First prototype for the 12 QLinearAdd (com.microsoft) nodes.

This module extends the task-89 int8 prototype (``xmnpu_int8_device.py``) to
the non-conv quantized ops.  It is deliberately *offline* (numpy only) and
never touches the graph compiler, lowering, guard, or artifacts.

Semantics (``notes/xmnpu-int8-lowering.md`` §6/§9/§10):

    r = round( clip( ((a - azp)*asc + (b - bzp)*bsc) / csc + czp , 0, 255 ) )

computed in float64, matching ``xmnpu_onnx_int8._exec_node`` (the golden
ReferenceEvaluator口径).  A naive f32 intermediate pipeline differs from this
reference on 6 of 786,432 exhaustive (a,b) pairs across the 12 model layers
and on 0 of 218,384 actual activation elements; an integer-domain direct add
is semantically invalid here because every layer has three distinct f32
scales (asc, bsc, csc).

The Exact-First recipe is an instruction-level f32 double-double pipeline:
two_prod/two_sum (Dekker, no FMA), two-term reciprocal of csc, magic-number
RNE rounding (2^23 * 1.5), f32 clamp, and s32 conversion.  It is verified
exhaustively against the float64 reference on all 65,536 (a,b) pairs for all
12 layers (0 mismatch).

``estimate_qadd_nodes`` gives the minimal slice decomposition:
1 custom 512-lane DD kernel node per layer (new ELF, provenance/guard needed)
plus per-layer tail padding/trimming via existing zero/copy2d nodes, and a
replicated or broadcast constant buffer.  No plan/ELF is generated here.
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

import xmnpu_int8_device as D

F = np.float32
MAGIC = F(12582912.0)          # 2^23 * 1.5: rounds f32 to nearest integer
SPLIT = F(4097.0)              # Dekker split for 24-bit f32
TILE = 512


@dataclass
class QAddLayer:
    model: str
    out: str
    a: str
    b: str
    a_scale: str
    a_zp: str
    b_scale: str
    b_zp: str
    c_scale: str
    c_zp: str
    shape: List[int]
    asc: float
    bsc: float
    csc: float
    azp: int
    bzp: int
    czp: int

    @property
    def n(self) -> int:
        n = 1
        for v in self.shape:
            n *= int(v)
        return n


def qadd_layers(ir: Dict[str, Any], model: str = "",
                ce: Optional[Dict[str, np.ndarray]] = None) -> List[QAddLayer]:
    """Extract all ``qlinear_add_u8`` nodes from a lowered legacy IR."""
    if ce is None:
        ce = D.const_env_from_ir(ir)
    out: List[QAddLayer] = []
    for nd in ir["nodes"]:
        if nd.get("op") != "qlinear_add_u8":
            continue
        ins = nd["in"]
        if len(ins) != 8:
            raise ValueError("qlinear_add_u8 expects 8 inputs, got %r" % (ins,))
        a, a_scale, a_zp, b, b_scale, b_zp, c_scale, c_zp = ins
        meta = ir["buffers"][nd["out"]]
        shape = list(meta.get("physical_shape") or meta.get("shape") or [])
        asc = float(F(np.asarray(ce[a_scale])))
        bsc = float(F(np.asarray(ce[b_scale])))
        csc = float(F(np.asarray(ce[c_scale])))
        azp = int(np.asarray(ce[a_zp]))
        bzp = int(np.asarray(ce[b_zp]))
        czp = int(np.asarray(ce[c_zp]))
        out.append(QAddLayer(
            model=model, out=nd["out"], a=a, b=b,
            a_scale=a_scale, a_zp=a_zp, b_scale=b_scale, b_zp=b_zp,
            c_scale=c_scale, c_zp=c_zp, shape=shape,
            asc=asc, bsc=bsc, csc=csc, azp=azp, bzp=bzp, czp=czp))
    return out


# --------------------------------------------------------------------------
# Reference semantics
# --------------------------------------------------------------------------
def ref_qadd(a: np.ndarray, b: np.ndarray, asc, bsc, csc,
             azp: int, bzp: int, czp: int) -> np.ndarray:
    """float64 canonical reference (matches xmnpu_onnx_int8._exec_node)."""
    xa = a.astype(np.int64) - np.int64(azp)
    xb = b.astype(np.int64) - np.int64(bzp)
    r = (xa.astype(np.float64) * float(F(asc)) +
         xb.astype(np.float64) * float(F(bsc)))
    r = r / float(F(csc)) + float(F(czp))
    return np.clip(np.rint(r), 0, 255).astype(np.uint8)


def f32_qadd(a: np.ndarray, b: np.ndarray, asc, bsc, csc,
             azp: int, bzp: int, czp: int) -> np.ndarray:
    """Naive f32-intermediate pipeline (quantified, non-exact baseline)."""
    xa = (a.astype(F) - F(azp)).astype(F)
    xb = (b.astype(F) - F(bzp)).astype(F)
    s = (xa * F(asc) + xb * F(bsc)).astype(F)
    r = (s / F(csc) + F(czp)).astype(F)
    return np.clip(np.rint(r), 0, 255).astype(np.uint8)


def int_direct_qadd(a: np.ndarray, b: np.ndarray,
                    azp: int, bzp: int, czp: int) -> np.ndarray:
    """Naive integer-domain direct add (invalid unless asc==bsc==csc)."""
    r = (a.astype(np.int64) + b.astype(np.int64) - azp - bzp + czp)
    return np.clip(r, 0, 255).astype(np.uint8)


# --------------------------------------------------------------------------
# Instruction-level f32 double-double simulation
# --------------------------------------------------------------------------
def _two_sum(a, b):
    s = (a + b).astype(F)
    bb = (s - a).astype(F)
    e = ((a - (s - bb)) + (b - bb)).astype(F)
    return s, e


def _two_prod(a, b):
    a = a.astype(F)
    b = b.astype(F)
    c = (SPLIT * a).astype(F)
    ah = (c - (c - a)).astype(F)
    al = (a - ah).astype(F)
    c2 = (SPLIT * b).astype(F)
    bh = (c2 - (c2 - b)).astype(F)
    bl = (b - bh).astype(F)
    p = a * b
    # Left-to-right grouping is required for exact Dekker residual: grouping
    # (al*bh)+(al*bl) first loses low bits near large-magnitude products.
    e = ((ah * bh).astype(F) - p).astype(F)
    e = (e + (ah * bl).astype(F)).astype(F)
    e = (e + (al * bh).astype(F)).astype(F)
    e = (e + (al * bl).astype(F)).astype(F)
    return p, e


def _dd_add(ah, al, bh, bl):
    s, e = _two_sum(ah, bh)
    e = (e + (al + bl)).astype(F)
    return _two_sum(s, e)


def _dd_mul(ah, al, bh, bl):
    ph, pl = _two_prod(ah, bh)
    x1h, x1l = _two_prod(ah, bl)
    x2h, x2l = _two_prod(al, bh)
    ph, pl = _dd_add(ph, pl, x1h, x1l)
    ph, pl = _dd_add(ph, pl, x2h, x2l)
    return _dd_add(ph, pl, (al * bl).astype(F), (al * F(0)).astype(F))


def _rint_dd(h, l):
    q0 = ((h + MAGIC) - MAGIC).astype(F)
    rem = ((h - q0) + l).astype(F)
    d = ((rem + MAGIC) - MAGIC).astype(F)
    return (q0 + d).astype(F)


def dd_qadd(a: np.ndarray, b: np.ndarray, asc, bsc, csc,
            azp: int, bzp: int, czp: int) -> np.ndarray:
    """Instruction-level f32 DD QAdd (two_prod/two_sum + magic rint)."""
    xa = (a.astype(F) - F(azp)).astype(F)
    xb = (b.astype(F) - F(bzp)).astype(F)
    pa, qa = _two_prod(xa, F(asc))
    pb, qb = _two_prod(xb, F(bsc))
    nh, nl = _dd_add(pa, qa, pb, qb)
    inv = 1.0 / float(F(csc))
    ih = F(inv)
    il = F(inv - float(ih))
    qh, ql = _dd_mul(nh, nl, ih, il)
    rh, rl = _dd_add(qh, ql, F(czp), F(0))
    r = _rint_dd(rh, rl)
    return np.clip(r, F(0), F(255)).astype(np.uint8)


# --------------------------------------------------------------------------
# Exhaustive verification / workload
# --------------------------------------------------------------------------
def all_pairs() -> Tuple[np.ndarray, np.ndarray]:
    a = np.repeat(np.arange(256, dtype=np.uint8), 256)
    b = np.tile(np.arange(256, dtype=np.uint8), 256)
    return a, b


def verify_layer_exhaustive(layer: QAddLayer) -> Dict[str, Any]:
    a, b = all_pairs()
    ref = ref_qadd(a, b, layer.asc, layer.bsc, layer.csc,
                   layer.azp, layer.bzp, layer.czp)
    got = dd_qadd(a, b, layer.asc, layer.bsc, layer.csc,
                  layer.azp, layer.bzp, layer.czp)
    f32m = f32_qadd(a, b, layer.asc, layer.bsc, layer.csc,
                    layer.azp, layer.bzp, layer.czp)
    idd = int_direct_qadd(a, b, layer.azp, layer.bzp, layer.czp)
    return {
        "out": layer.out,
        "pairs": int(ref.size),
        "dd_mismatch": int(np.count_nonzero(got != ref)),
        "f32_mismatch": int(np.count_nonzero(f32m != ref)),
        "int_direct_mismatch": int(np.count_nonzero(idd != ref)),
        "asc_eq_bsc": layer.asc == layer.bsc,
        "asc_eq_csc": layer.asc == layer.csc,
        "bsc_eq_csc": layer.bsc == layer.csc,
    }


def estimate_qadd_nodes(layer: QAddLayer, *,
                        zero_init: bool = False) -> Dict[str, Any]:
    """Minimal slice node estimate for one DD QAdd layer (no plan emitted).

    Exact-First option: 1 custom 512-lane kernel (new ELF
    ``QAddDdU8Kernel``) + tail handling when n is not a multiple of 512:
    pad A/B to n_pad (zero + copy2d each) and trim output with copy2d.  With
    ``zero_init=True`` the plan-level zero-initialised buffers remove the
    zero nodes (only 2 input copy2d + 1 output trim remain).

    Constant buffer: 8 replicated f32 rows (asc,bsc,csc,czp,azp,bzp,ih,il),
    each 512 lanes.  ``replicated`` stores one row per block; ``broadcast``
    stores one row total (pitch=0 TMA descriptor, still unverified on device).
    """
    n = layer.n
    n_pad = ((n + TILE - 1) // TILE) * TILE
    n_blocks = n_pad // TILE
    tail = n_pad != n
    pad_nodes = 0
    if tail:
        pad_nodes = 3 if zero_init else 5  # per input: (zero+copy2d) or none; + output trim
    return {
        "n": n,
        "n_pad": n_pad,
        "n_blocks": n_blocks,
        "tail": tail,
        "kernel_nodes": 1,
        "pad_nodes": pad_nodes,
        "total_nodes": 1 + pad_nodes,
        "const_mode": "replicated",
        "const_buffer_bytes": n_blocks * 8 * TILE * 4,
        "const_buffer_bytes_broadcast": 8 * TILE * 4,
    }


def workload(ir: Dict[str, Any], model: str = "",
             ce: Optional[Dict[str, np.ndarray]] = None) -> Dict[str, Any]:
    layers = qadd_layers(ir, model=model, ce=ce)
    per = []
    for l in layers:
        est = estimate_qadd_nodes(l)
        est_zi = estimate_qadd_nodes(l, zero_init=True)
        per.append({
            "out": l.out, "shape": l.shape, "n": l.n,
            "asc": l.asc, "bsc": l.bsc, "csc": l.csc,
            "azp": l.azp, "bzp": l.bzp, "czp": l.czp,
            "nodes": est["total_nodes"],
            "nodes_zero_init": est_zi["total_nodes"],
            "n_blocks": est["n_blocks"],
            "const_bytes_replicated": est["const_buffer_bytes"],
            "const_bytes_broadcast": est["const_buffer_bytes_broadcast"],
        })
    return {
        "model": model,
        "qadd_nodes": len(layers),
        "elements_total": int(sum(l.n for l in layers)),
        "slice_nodes_total": int(sum(p["nodes"] for p in per)),
        "slice_nodes_total_zero_init": int(sum(p["nodes_zero_init"] for p in per)),
        "const_bytes_replicated_total": int(sum(p["const_bytes_replicated"] for p in per)),
        "const_bytes_broadcast_total": int(sum(p["const_bytes_broadcast"] for p in per)),
        "layers": per,
    }


def ort_probe(model_irs: Dict[str, Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """Optional: reproduce the ORT 1.32 CPU QLinearAdd semantics probe.

    Builds one graph with all 12 QLinearAdd nodes and feeds all 65,536
    (a,b) pairs.  Returns mismatch counts vs float64 reference / naive f32.
    Requires ``onnx`` and ``onnxruntime``; returns None if unavailable.
    """
    try:
        import onnx
        import onnxruntime as ort
        from onnx import TensorProto, helper
    except Exception:
        return None
    layers: List[QAddLayer] = []
    for model, ir in model_irs.items():
        layers.extend(qadd_layers(ir, model=model))
    nodes = []
    inits = []
    outs = []
    for i, l in enumerate(layers):
        for nm, val, dt in (
            (f"as{i}", np.array(l.asc, dtype=np.float32), np.float32),
            (f"az{i}", np.array(l.azp, dtype=np.uint8), np.uint8),
            (f"bs{i}", np.array(l.bsc, dtype=np.float32), np.float32),
            (f"bz{i}", np.array(l.bzp, dtype=np.uint8), np.uint8),
            (f"cs{i}", np.array(l.csc, dtype=np.float32), np.float32),
            (f"cz{i}", np.array(l.czp, dtype=np.uint8), np.uint8),
        ):
            inits.append(onnx.numpy_helper.from_array(val, nm))
        nodes.append(helper.make_node(
            "QLinearAdd",
            ["A", f"as{i}", f"az{i}", "B", f"bs{i}", f"bz{i}", f"cs{i}", f"cz{i}"],
            [f"C{i}"], domain="com.microsoft"))
        outs.append(helper.make_tensor_value_info(f"C{i}", TensorProto.UINT8, [None]))
    g = helper.make_graph(
        nodes, "qadd_probe",
        [helper.make_tensor_value_info("A", TensorProto.UINT8, [None]),
         helper.make_tensor_value_info("B", TensorProto.UINT8, [None])],
        outs, inits)
    m = helper.make_model(g, opset_imports=[
        helper.make_opsetid("", 13), helper.make_opsetid("com.microsoft", 1)])
    sess = ort.InferenceSession(m.SerializeToString(),
                                providers=["CPUExecutionProvider"])
    a, b = all_pairs()
    res = sess.run(None, {"A": a, "B": b})
    tot_ref = tot_f32 = 0
    per = []
    for l, r in zip(layers, res):
        ref = ref_qadd(a, b, l.asc, l.bsc, l.csc, l.azp, l.bzp, l.czp)
        f32m = f32_qadd(a, b, l.asc, l.bsc, l.csc, l.azp, l.bzp, l.czp)
        dr = int(np.count_nonzero(r != ref))
        df = int(np.count_nonzero(r != f32m))
        tot_ref += dr
        tot_f32 += df
        per.append({"model": l.model, "out": l.out,
                    "ort_vs_ref64": dr, "ort_vs_f32mid": df})
    return {"onnxruntime": ort.__version__, "layers": per,
            "total_vs_ref64": tot_ref, "total_vs_f32mid": tot_f32}


def run_all_models() -> Dict[str, Any]:
    report: Dict[str, Any] = {"models": {}}
    irs: Dict[str, Dict[str, Any]] = {}
    for tag in ("mobile", "shuffle"):
        ir, _feed, _gold = D.load_model_ir(tag)
        irs[tag] = ir
        ce = D.const_env_from_ir(ir)
        layers = qadd_layers(ir, model=tag, ce=ce)
        wl = workload(ir, model=tag, ce=ce)
        ex = [verify_layer_exhaustive(l) for l in layers]
        report["models"][tag] = {"workload": wl, "exhaustive": ex}
    report["ort_probe"] = ort_probe(irs)
    tot_ex = [e for m in report["models"].values() for e in m["exhaustive"]]
    report["totals"] = {
        "layers": len(tot_ex),
        "pairs": int(sum(e["pairs"] for e in tot_ex)),
        "dd_mismatch": int(sum(e["dd_mismatch"] for e in tot_ex)),
        "f32_mismatch": int(sum(e["f32_mismatch"] for e in tot_ex)),
        "int_direct_mismatch": int(sum(e["int_direct_mismatch"] for e in tot_ex)),
        "elements": int(sum(m["workload"]["elements_total"]
                            for m in report["models"].values())),
        "slice_nodes": int(sum(m["workload"]["slice_nodes_total"]
                               for m in report["models"].values())),
        "slice_nodes_zero_init": int(sum(
            m["workload"]["slice_nodes_total_zero_init"]
            for m in report["models"].values())),
    }
    return report


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="QLinearAdd offline Exact-First survey")
    ap.add_argument("--json", default=None)
    ap.add_argument("--no-exhaustive", action="store_true")
    ap.add_argument("--ort-probe", action="store_true",
                    help="also run ORT 1.32 CPU semantics probe (if installed)")
    args = ap.parse_args(argv)
    report: Dict[str, Any] = {"models": {}}
    irs = {}
    for tag in ("mobile", "shuffle"):
        ir, _feed, _gold = D.load_model_ir(tag)
        if args.ort_probe:
            irs[tag] = ir
        wl = workload(ir, model=tag)
        ex = [] if args.no_exhaustive else [
            verify_layer_exhaustive(l) for l in qadd_layers(ir, model=tag)]
        report["models"][tag] = {"workload": wl, "exhaustive": ex}
    if args.ort_probe:
        report["ort_probe"] = ort_probe(irs)
    if args.json:
        Path(args.json).write_text(json.dumps(report, indent=2) + "\n")
    for tag, m in report["models"].items():
        wl = m["workload"]
        print(f"{tag}: qadd_nodes={wl['qadd_nodes']} elements={wl['elements_total']} "
              f"slice_nodes={wl['slice_nodes_total']} "
              f"(zero_init={wl['slice_nodes_total_zero_init']})")
        for e in m.get("exhaustive", []):
            print(f"  {e['out']}: pairs={e['pairs']} dd={e['dd_mismatch']} "
                  f"f32={e['f32_mismatch']} int_direct={e['int_direct_mismatch']}")
    if "ort_probe" in report:
        op = report["ort_probe"]
        print("ORT probe:", None if op is None else {
            "onnxruntime": op["onnxruntime"],
            "total_vs_ref64": op["total_vs_ref64"],
            "total_vs_f32mid": op["total_vs_f32mid"]})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
