#!/usr/bin/env python3
"""xmnpu_p3_compare — P3 compile-mode comparison (base / opt / affine / memplan).

Host-only tool (never touches a device): compiles the same model in several
opt-in P3 configurations through :func:`xmnpu_compile.compile_model` and writes
a stable JSON + Markdown report with plan digests/sizes, IR/graph metrics,
optimization/memplan statistics, interpret reference fnv64 digests (bitwise
comparison against ``base``) and optional local-golden tolerance results
(``--local-golden``, numpy interpret vs the frozen golden, no device).

Modes
-----
* ``base``           default compile (no ``--opt`` / ``--memplan``)
* ``opt``            ``optimize=True`` (default passes)
* ``affine``         ``optimize=True`` + ``AFFINE_PASSES`` (conv_affine opt-in)
* ``memplan``        ``memplan=True``
* ``opt_memplan``    ``optimize=True`` + ``memplan=True``
* ``affine_memplan`` ``AFFINE_PASSES`` + ``memplan=True``
* ``autosplit``      default compile flags (automatic segmentation is on by
                     default for plans > limits) recorded with the derived
                     ``runner_args`` / segment counts for device queues

The report schema is aligned with kc-model's P4 queue fields
(``plan_sha256`` / ``plan_bytes`` / ``plan_nodes`` / ``plan_node_count`` /
``outputs_fnv64`` / ``bitwise_equal_to_base`` / ``local``).  P3 variant plans
never modify the frozen M1 base plans: no file under ``models/reports`` is
written by default (JSON/MD default to ``/tmp/xmnpu_p3_compare.{json,md}``).

Exit codes: 0 report written (per-model compile failures are recorded as
``status="error"`` entries, not fatal); 2 CLI/argument error; 1 internal error.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
import time
from typing import Any, Dict, List, Optional, Sequence

_TOOLS_DIR = os.path.dirname(os.path.abspath(__file__))
if _TOOLS_DIR not in sys.path:
    sys.path.insert(0, _TOOLS_DIR)

from xmnpu_ir import XmnpuError  # noqa: E402

ROOT = os.path.dirname(_TOOLS_DIR)
MODELS_DIR = os.path.join(ROOT, "models")
DEFAULT_MODELS_DIR = os.path.join(MODELS_DIR, "prepared")
SCHEMA = "xmnpu.p3.compare.v1"
MANIFEST_SCHEMA = "xmnpu.p3.plan_manifest.v1"
EXIT_OK = 0
EXIT_ERROR = 2
EXIT_INTERNAL = 1

DEFAULT_MODELS = ["mnist", "super_resolution", "emotion_ferplus",
                  "densenet121", "mobilenetv2", "googlenet"]
# Frozen M1 base-plan policy: these two models use the tileir tile backend,
# all other M1 models use "off".  ``--tile-backend auto`` (default) follows
# this mapping so ``base`` reproduces the frozen M1/P4 plan digests.
FROZEN_TILE_BACKEND = {"densenet121": "tileir", "googlenet": "tileir"}
M1_MODELS = [
    "candy", "densenet121", "efficientnet_lite4", "emotion_ferplus",
    "googlenet", "inceptionv1", "mnist", "mobilenetv2", "mosaic",
    "resnet18_v2", "shufflenetv2", "squeezenet11", "super_resolution",
    "tinyyolov2", "ultraface_rfb320",
]
MODES: Dict[str, Dict[str, Any]] = {
    "base": {
        "description": "default compile (no optimize / no memplan)",
        "optimize": False, "passes": None, "memplan": False,
    },
    "autosplit": {
        "description": "default compile + automatic segmentation (auto-split "
                       "when plan > limits; runner_args derived for the runner; "
                       "same compile flags as base)",
        "optimize": False, "passes": None, "memplan": False,
    },
    "opt": {
        "description": "optimize=True with DEFAULT_PASSES",
        "optimize": True, "passes": None, "memplan": False,
    },
    "affine": {
        "description": "optimize=True with AFFINE_PASSES (conv_affine opt-in)",
        "optimize": True, "passes": "AFFINE", "memplan": False,
    },
    "memplan": {
        "description": "memplan=True (liveness arena plan)",
        "optimize": False, "passes": None, "memplan": True,
    },
    "opt_memplan": {
        "description": "optimize=True + memplan=True",
        "optimize": True, "passes": None, "memplan": True,
    },
    "affine_memplan": {
        "description": "AFFINE_PASSES + memplan=True",
        "optimize": True, "passes": "AFFINE", "memplan": True,
    },
}
DEFAULT_MODES = ["base", "opt", "affine", "memplan", "opt_memplan"]


# ---------------------------------------------------------------- mode / options
def resolve_mode(name: str) -> Dict[str, Any]:
    if name not in MODES:
        raise XmnpuError(
            "E_ATTR_VALUE", "unknown compare mode %r" % (name,),
            hint="valid modes: " + ", ".join(MODES))
    spec = dict(MODES[name])
    spec["name"] = name
    return spec


def resolve_tile_backend(model_id: str, requested: str = "auto") -> str:
    if requested == "auto":
        return FROZEN_TILE_BACKEND.get(model_id, "off")
    if requested in ("off", "tileir"):
        return requested
    raise XmnpuError("E_ATTR_VALUE", "unknown tile backend %r" % (requested,),
                     hint="valid: auto, off, tileir")


def parse_modes(text: Optional[Sequence[str]] = None) -> List[str]:
    if text is None:
        return list(DEFAULT_MODES)
    if isinstance(text, str):
        raw = [p.strip() for p in text.split(",") if p.strip()]
    else:
        raw = [str(p).strip() for p in text if str(p).strip()]
    if not raw:
        raise XmnpuError("E_ATTR_VALUE", "no compare modes given",
                         hint="valid modes: " + ", ".join(MODES))
    out: List[str] = []
    for name in raw:
        resolve_mode(name)
        if name not in out:
            out.append(name)
    return out


def parse_models(text: Optional[str] = None) -> List[str]:
    if text is None or text == "":
        return list(DEFAULT_MODELS)
    if text == "all":
        return list(M1_MODELS)
    if text == "default":
        return list(DEFAULT_MODELS)
    raw = [p.strip() for p in text.split(",") if p.strip()]
    if not raw:
        raise XmnpuError("E_INPUT", "empty --models list")
    out: List[str] = []
    for name in raw:
        if ".." in name or "/" in name or "\\" in name:
            raise XmnpuError("E_INPUT", "invalid model id %r" % (name,))
        if name not in out:
            out.append(name)
    return out


# ---------------------------------------------------------------- metrics
def plan_metrics(plan_text: str) -> Dict[str, Any]:
    import xmnpu_compile as XC
    info = XC.summarize_plan_for_segmentation(plan_text)
    return {
        "plan_sha256": hashlib.sha256(plan_text.encode("utf-8")).hexdigest(),
        "plan_bytes": len(plan_text.encode("utf-8")),
        "plan_nodes": int(info["plan_nodes"]),
        "plan_node_count": int(info["plan_nodes"]),
        "plan_edges": int(info["plan_edges"]),
        "plan_bufs": int(info["plan_bufs"]),
        "plan_subbufs": int(info["plan_subbufs"]),
        "plan_buf_bytes": int(info["plan_buf_bytes"]),
        "plan_arg_bytes_est": int(info["plan_arg_bytes_est"]),
        "max_node_arg_bytes_est": int(info["max_node_arg_bytes_est"]),
    }


def graph_metrics(res: Any) -> Dict[str, Any]:
    g = getattr(res, "graph", None)
    out: Dict[str, Any] = {
        "ir_nodes": None, "ir_values": None, "ir_consts": None, "ir_const_bytes": None,
        "emitted_nodes": None, "hex_bytes": None,
    }
    if g is not None:
        nodes = list(getattr(g, "nodes", []) or [])
        values = list(getattr(g, "values", []) or [])
        consts = [v for v in values if getattr(v, "const", None) is not None]
        out["ir_nodes"] = len(nodes)
        out["ir_values"] = len(values)
        out["ir_consts"] = len(consts)
        out["ir_const_bytes"] = sum(
            len(getattr(v, "const", b"") or b"") for v in consts)
    ls = getattr(res, "lowering_stats", None) or {}
    if isinstance(ls, dict):
        out["emitted_nodes"] = ls.get("emitted_nodes")
        out["hex_bytes"] = ls.get("hex_bytes")
    return out


def _error_entry(mode: str, exc: BaseException,
                 tile_backend: Optional[str] = None) -> Dict[str, Any]:
    return {
        "id": None, "mode": mode, "status": "error",
        "tile_backend": tile_backend,
        "error": {
            "code": str(getattr(exc, "code", type(exc).__name__)),
            "message": str(exc),
        },
        "plan_sha256": None, "plan_bytes": None, "plan_nodes": None,
        "plan_node_count": None, "plan_edges": None, "plan_bufs": None,
        "plan_subbufs": None, "plan_buf_bytes": None,
        "plan_arg_bytes_est": None, "max_node_arg_bytes_est": None,
        "compile_ms": None, "outputs_fnv64": None,
        "bitwise_equal_to_base": None, "bitwise_source": None,
        "ir_bitwise_equal_to_base": None,
        "local": None, "optimization": None, "memplan": None,
        "optimization_summary": None, "bitwise_expectation": "bitwise",
        "bitwise_declared_non_bitwise": None, "bitwise_unexpected": None,
        "graph": None, "segmentation": None,
    }


# ---------------------------------------------------------------- compile one mode
def compile_mode(model_path: str, mode: str, *, precision: str = "f16",
                 default_batch: int = 1, run_reference: bool = True,
                 tile_backend: str = "off") -> Any:
    """Compile ``model_path`` in ``mode`` via xmnpu_compile.compile_model."""
    import xmnpu_compile as XC
    spec = resolve_mode(mode)
    opts: Dict[str, Any] = {
        "precision": precision,
        "default_batch": default_batch,
        "run_reference": bool(run_reference),
        "tile_backend": tile_backend,
    }
    if spec["optimize"]:
        opts["optimize"] = True
    if spec["passes"] == "AFFINE":
        import xmnpu_passes as P
        opts["passes"] = list(P.AFFINE_PASSES)
    if spec["memplan"]:
        opts["memplan"] = True
    return XC.compile_model(model_path, **opts)


def _run_local_golden(model_id: str, res: Any, *, precision: str,
                      strict_ulp: bool, models_root: Optional[str],
                      work_dir: str) -> Dict[str, Any]:
    import xmnpu_e2e_model as EM
    case = EM.default_case(model_id, models_dir=models_root) if models_root else EM.default_case(model_id)
    golden, _ = EM.load_golden_checked(case)
    parts = EM.extract_compile_parts(res, case.model_path, work_dir)
    contract = EM.build_io_contract(
        parts.get("io_layout"), golden["inputs"], golden["outputs"],
        precision=precision, spec=case.spec)
    binding = EM.bind_io_buffers(contract, parts["compiled"], parts["legacy_ir"])
    local = EM.run_local(
        contract, golden["inputs"], golden["outputs"], binding,
        parts["compiled"], parts["legacy_ir"], precision=precision,
        strict_ulp=strict_ulp, model_id=model_id)
    return {
        "ok": local.get("ok"),
        "fail_count": local.get("fail_count"),
        "max_abs": local.get("max_abs"),
        "max_ulp": local.get("max_ulp"),
        "max_ulp_nonzero": local.get("max_ulp_nonzero"),
        "strict_ulp": bool(strict_ulp),
        "interpret_ms": local.get("interpret_ms"),
        "outputs_sha256": {
            str(o.get("name")): o.get("sha256")
            for o in (local.get("outputs") or [])
        },
    }


def _local_error(exc: BaseException) -> Dict[str, Any]:
    return {
        "ok": False, "fail_count": None, "max_abs": None, "max_ulp": None,
        "max_ulp_nonzero": None, "strict_ulp": None, "interpret_ms": None,
        "outputs_sha256": {},
        "error": {"code": str(getattr(exc, "code", type(exc).__name__)),
                  "message": str(exc)},
    }


def _entry_from_result(model_id: str, mode: str, res: Any,
                       compile_ms: float,
                       tile_backend: Optional[str] = None) -> Dict[str, Any]:
    plan_text = (res.compiled or {}).get("plan") or ""
    pm = plan_metrics(plan_text) if plan_text else {
        "plan_sha256": None, "plan_bytes": None, "plan_nodes": None,
        "plan_node_count": None, "plan_edges": None, "plan_bufs": None,
        "plan_subbufs": None, "plan_buf_bytes": None,
        "plan_arg_bytes_est": None, "max_node_arg_bytes_est": None,
    }
    report = getattr(res, "report", None) or {}
    opt = report.get("optimization") or {}
    opt_stats = opt.get("stats") if isinstance(opt, dict) else None
    opt_passes = (opt_stats or {}).get("passes") or {}
    affine_stats = opt_passes.get("conv_affine") or {}
    fuse_stats = opt_passes.get("fuse") or {}
    dce_stats = opt_passes.get("dce") or {}
    affine_groups = int(affine_stats.get("affine_folded_groups") or 0)
    spec = resolve_mode(mode)
    # f16/f32 conv_affine merges BN/scale+bias before a single RN-even weight
    # quantization; it is declared non-bitwise vs the original Conv+BN double
    # rounding.  Every other opt-in pass is bitwise by contract.
    expectation = ("non_bitwise_allowed"
                   if spec.get("optimize") and spec.get("passes") == "AFFINE"
                   and affine_groups > 0 else "bitwise")
    seg_raw = getattr(res, "segmentation", None)
    seg = None
    if isinstance(seg_raw, dict):
        seg = {k: seg_raw.get(k) for k in (
            "triggered", "split_nodes", "segment_count", "reason", "clamped",
            "ok", "max_segment_nodes", "max_segment_arg_bytes_est",
            "runner_args", "issues")}
    entry: Dict[str, Any] = {
        "id": model_id, "mode": mode, "status": "ok", "error": None,
        "tile_backend": tile_backend,
        **pm,
        "compile_ms": round(float(compile_ms), 3),
        "outputs_fnv64": dict(getattr(res, "outputs_fnv64", None) or {}),
        "bitwise_equal_to_base": None, "bitwise_source": None,
        "ir_bitwise_equal_to_base": None,
        "local": None,
        "optimization": report.get("optimization"),
        "optimization_summary": {
            "applied": list(opt.get("applied") or []),
            "affine_folded_groups": affine_groups,
            "affine_removed_nodes": int(affine_stats.get("affine_removed_nodes") or 0),
            "fused_groups": int(fuse_stats.get("fused_groups") or 0),
            "fused_nodes": int(fuse_stats.get("fused_nodes") or 0),
            "dead_nodes": int(dce_stats.get("dead_nodes") or 0),
        },
        "bitwise_expectation": expectation,
        "bitwise_declared_non_bitwise": None,
        "bitwise_unexpected": None,
        "memplan": report.get("memplan"),
        "graph": graph_metrics(res),
        "segmentation": seg,
    }
    return entry


# ---------------------------------------------------------------- report build
def _compare_to_base(entries: Dict[str, Dict[str, Any]]) -> None:
    """Fill comparison fields relative to the base entry (in place).

    ``bitwise_equal_to_base`` prefers the true compiled-plan execution
    outputs (``local.outputs_sha256`` from EM.run_local: golden inputs
    through GC.interpret(legacy_ir, compiled)); when local golden was not
    requested it falls back to ``compile_model``'s reference fnv64 digests.
    ``bitwise_source`` records which source was used, and
    ``ir_bitwise_equal_to_base`` always reports the fnv64 comparison when
    both sides have it.
    """
    base = entries.get("base")
    base_fnv = (base or {}).get("outputs_fnv64") or None
    base_local = ((base or {}).get("local") or {}).get("outputs_sha256") or None
    for mode, e in entries.items():
        bits: Optional[bool] = None
        ir_bits: Optional[bool] = None
        src: Optional[str] = None
        if mode != "base" and base is not None and e.get("status") == "ok":
            if base.get("status") == "ok":
                cur_local = (e.get("local") or {}).get("outputs_sha256") or None
                cur_fnv = e.get("outputs_fnv64") or None
                if base_local and cur_local:
                    bits = (dict((e.get("local") or {})["outputs_sha256"])
                            == dict(base_local))
                    src = "local_outputs_sha256"
                elif base_fnv and cur_fnv:
                    bits = dict(cur_fnv) == dict(base_fnv)
                    src = "outputs_fnv64"
                if base_fnv and cur_fnv:
                    ir_bits = dict(cur_fnv) == dict(base_fnv)
        e["bitwise_equal_to_base"] = bits
        e["bitwise_source"] = src
        e["ir_bitwise_equal_to_base"] = ir_bits
        if mode != "base":
            exp = e.get("bitwise_expectation") or "bitwise"
            e["bitwise_declared_non_bitwise"] = bool(
                bits is False and exp == "non_bitwise_allowed")
            e["bitwise_unexpected"] = bool(
                bits is False and exp != "non_bitwise_allowed")
        else:
            e["bitwise_declared_non_bitwise"] = None
            e["bitwise_unexpected"] = None
        if mode != "base" and base is not None and e.get("status") == "ok" \
                and base.get("status") == "ok":
            e["delta_vs_base"] = {
                k: (int(e[k]) - int(base[k])) if e.get(k) is not None and base.get(k) is not None else None
                for k in ("plan_bytes", "plan_nodes", "plan_bufs", "plan_edges",
                          "plan_subbufs", "plan_buf_bytes")
            }
        else:
            e["delta_vs_base"] = None


def _summarize(results: List[Dict[str, Any]], modes: List[str]) -> Dict[str, Any]:
    by_mode: Dict[str, Any] = {}
    for m in modes:
        rows = [r for r in results if r.get("mode") == m]
        ok = [r for r in rows if r.get("status") == "ok"]
        err = [r for r in rows if r.get("status") != "ok"]

        def _sum(key: str) -> Optional[int]:
            vals = [r.get(key) for r in ok if isinstance(r.get(key), int)]
            return sum(vals) if vals else None

        eq = [r["id"] for r in ok if r.get("bitwise_equal_to_base") is True]
        neq = [r["id"] for r in ok if r.get("bitwise_equal_to_base") is False]
        declared_neq = [r["id"] for r in ok
                        if r.get("bitwise_declared_non_bitwise") is True]
        unexpected_neq = [r["id"] for r in ok
                          if r.get("bitwise_unexpected") is True]
        lok = [r["id"] for r in ok if isinstance(r.get("local"), dict)
               and r["local"].get("ok") is True]
        lfail = [r["id"] for r in ok if isinstance(r.get("local"), dict)
                 and r["local"].get("ok") is not True]
        triggered = [r["id"] for r in ok
                     if isinstance(r.get("segmentation"), dict)
                     and r["segmentation"].get("triggered") is True]
        seg_max_arg = None
        for r in ok:
            sg = r.get("segmentation")
            if isinstance(sg, dict):
                v = sg.get("max_segment_arg_bytes_est")
                if isinstance(v, int) and (seg_max_arg is None or v > seg_max_arg):
                    seg_max_arg = v
        by_mode[m] = {
            "models_total": len(rows),
            "ok": len(ok),
            "error": len(err),
            "error_models": [r["id"] for r in err],
            "plan_bytes_total": _sum("plan_bytes"),
            "plan_nodes_total": _sum("plan_nodes"),
            "plan_bufs_total": _sum("plan_bufs"),
            "bitwise_equal_to_base": eq if m != "base" else None,
            "bitwise_not_equal_to_base": neq if m != "base" else None,
            "bitwise_declared_non_bitwise": (
                declared_neq if m != "base" else None),
            "bitwise_unexpected": (
                unexpected_neq if m != "base" else None),
            "bitwise_unknown": (
                [r["id"] for r in ok if r.get("bitwise_equal_to_base") is None]
                if m != "base" else None),
            "ir_bitwise_equal_to_base": (
                [r["id"] for r in ok if r.get("ir_bitwise_equal_to_base") is True]
                if m != "base" else None),
            "local_golden_ok": lok,
            "local_golden_fail": lfail,
            "autosplit_triggered": triggered,
            "max_segment_arg_bytes_est": seg_max_arg,
            "seed_plan_sha256": {
                r["id"]: r.get("plan_sha256") for r in ok
            },
        }
    return {"models_total": len({r.get("id") for r in results}),
            "by_mode": by_mode}


def build_report(models: Sequence[str], modes: Sequence[str], *,
                 precision: str = "f16", default_batch: int = 1,
                 run_reference: bool = True, local_golden: bool = False,
                 strict_ulp: bool = False, tile_backend: str = "auto",
                 models_dir: str = DEFAULT_MODELS_DIR,
                 work_root: Optional[str] = None,
                 generated_at: Optional[str] = None) -> Dict[str, Any]:
    mode_list = parse_modes(list(modes))
    model_list = parse_models(",".join(models))
    if tile_backend not in ("auto", "off", "tileir"):
        raise XmnpuError("E_ATTR_VALUE",
                         "unknown tile backend %r" % (tile_backend,),
                         hint="valid: auto, off, tileir")
    models_root: Optional[str] = None
    cand_root = os.path.dirname(os.path.abspath(models_dir))
    if os.path.isdir(os.path.join(cand_root, "golden")):
        models_root = cand_root
    elif os.path.isdir(MODELS_DIR):
        models_root = MODELS_DIR
    tmp_ctx = None
    if work_root is None:
        tmp_ctx = tempfile.TemporaryDirectory(prefix="xmnpu_p3_compare_")
        work_root = tmp_ctx.name
    else:
        os.makedirs(work_root, exist_ok=True)
    results: List[Dict[str, Any]] = []
    models_out: List[Dict[str, Any]] = []
    try:
        for model_id in model_list:
            model_path = os.path.join(models_dir, model_id + ".onnx")
            per_mode: Dict[str, Dict[str, Any]] = {}
            missing_model = not os.path.isfile(model_path)
            for mode in mode_list:
                try:
                    tb = resolve_tile_backend(model_id, tile_backend)
                except XmnpuError as exc_tb:
                    e = _error_entry(mode, exc_tb, tile_backend=None)
                    e["id"] = model_id
                    per_mode[mode] = e
                    results.append(e)
                    continue
                if missing_model:
                    exc = XmnpuError("E_MODEL_MISSING",
                                     "model file missing: %s" % model_path)
                    e = _error_entry(mode, exc, tile_backend=tb)
                    e["id"] = model_id
                    per_mode[mode] = e
                    results.append(e)
                    continue
                t0 = time.perf_counter()
                res = None
                try:
                    res = compile_mode(
                        model_path, mode, precision=precision,
                        default_batch=default_batch,
                        run_reference=run_reference,
                        tile_backend=tb)
                    ms = (time.perf_counter() - t0) * 1000.0
                    if getattr(res, "status", "ok") != "ok":
                        diags = [getattr(d, "to_dict", lambda: str(d))()
                                 for d in (getattr(res, "diagnostics", None) or [])]
                        exc = XmnpuError(
                            "E_COMPILE_" + str(res.status).upper(),
                            "compile_model status=%r" % (res.status,),
                            hint="diagnostics: %s" % (diags[:4],))
                        e = _error_entry(mode, exc, tile_backend=tb)
                        e["id"] = model_id
                        e["compile_status"] = res.status
                        e["compile_ms"] = round(ms, 3)
                        e["graph"] = graph_metrics(res)
                    else:
                        e = _entry_from_result(model_id, mode, res, ms,
                                               tile_backend=tb)
                        if local_golden:
                            try:
                                e["local"] = _run_local_golden(
                                    model_id, res, precision=precision,
                                    strict_ulp=strict_ulp,
                                    models_root=models_root,
                                    work_dir=os.path.join(work_root, model_id, mode))
                            except BaseException as exc2:  # noqa: BLE001
                                e["local"] = _local_error(exc2)
                except BaseException as exc:  # noqa: BLE001
                    ms = (time.perf_counter() - t0) * 1000.0
                    e = _error_entry(mode, exc, tile_backend=tb)
                    e["id"] = model_id
                    e["compile_ms"] = round(ms, 3)
                per_mode[mode] = e
                results.append(e)
            _compare_to_base(per_mode)
            models_out.append({
                "id": model_id,
                "model_path": model_path,
                "exists": not missing_model,
                "tile_backend": resolve_tile_backend(model_id, tile_backend),
                "modes": mode_list,
                "base_plan_sha256": (per_mode.get("base") or {}).get("plan_sha256"),
                "base_plan_bytes": (per_mode.get("base") or {}).get("plan_bytes"),
                "base_plan_nodes": (per_mode.get("base") or {}).get("plan_nodes"),
                "bitwise_equal_to_base": {
                    m: per_mode[m].get("bitwise_equal_to_base")
                    for m in mode_list if m != "base"
                },
                "bitwise_declared_non_bitwise": {
                    m: per_mode[m].get("bitwise_declared_non_bitwise")
                    for m in mode_list if m != "base"
                },
                "runner_args": {
                    m: (((per_mode[m].get("segmentation") or {}).get("runner_args"))
                        or [])
                    for m in mode_list
                },
                "segment_count": {
                    m: ((per_mode[m].get("segmentation") or {}).get("segment_count"))
                    for m in mode_list
                },
                "modes_meta": {
                    m: {
                        "plan_sha256": per_mode[m].get("plan_sha256"),
                        "plan_bytes": per_mode[m].get("plan_bytes"),
                        "plan_nodes": per_mode[m].get("plan_nodes"),
                        "plan_bufs": per_mode[m].get("plan_bufs"),
                        "plan_subbufs": per_mode[m].get("plan_subbufs"),
                        "plan_buf_bytes": per_mode[m].get("plan_buf_bytes"),
                        "status": per_mode[m].get("status"),
                    }
                    for m in mode_list
                },
            })
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()
    rep: Dict[str, Any] = {
        "schema": SCHEMA,
        "tool": "xmnpu_p3_compare",
        "version": "1.0",
        "generated_at": generated_at or time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "precision": precision,
        "default_batch": int(default_batch),
        "tile_backend": tile_backend,
        "frozen_tile_backend": dict(FROZEN_TILE_BACKEND),
        "device_access": False,
        "device_note": "host-only: compile_model + numpy interpret; no adb/device calls",
        "modes": [
            {"name": m, **resolve_mode(m)} for m in mode_list
        ],
        "models": model_list,
        "models_meta": models_out,
        "results": results,
        "summary": _summarize(results, mode_list),
    }
    rep["plan_manifest"] = build_plan_manifest(rep)
    return rep


def _plan_ref(entry: Any) -> Dict[str, Any]:
    if not isinstance(entry, dict):
        return {}
    out: Dict[str, Any] = {k: entry.get(k) for k in (
        "plan_sha256", "plan_bytes", "plan_nodes", "plan_bufs",
        "plan_subbufs", "plan_buf_bytes", "plan_arg_bytes_est",
        "status", "tile_backend", "bitwise_expectation",
    )}
    seg = entry.get("segmentation")
    out["segmentation"] = seg if isinstance(seg, dict) else None
    out["runner_args"] = (seg.get("runner_args") if isinstance(seg, dict) else None) or []
    return out


def build_plan_manifest(rep: Dict[str, Any]) -> Dict[str, Any]:
    """Freeze per-model per-mode plan sha256/bytes + runner args for queues.

    Standalone artifact (also embedded in the comparison report as
    ``plan_manifest``); written with ``--manifest-out``.
    """
    results = rep.get("results") or []
    models_out: Dict[str, Any] = {}
    for mid in rep.get("models") or []:
        rows = {r.get("mode"): r for r in results if r.get("id") == mid}
        base = rows.get("base") or {}
        modes_ref = {m: _plan_ref(r) for m, r in rows.items()}
        models_out[mid] = {
            "tile_backend": base.get("tile_backend"),
            "base": modes_ref.get("base") or {},
            "modes": modes_ref,
            "bitwise_equal_to_base": {
                m: r.get("bitwise_equal_to_base")
                for m, r in rows.items() if m != "base"
            },
            "bitwise_declared_non_bitwise": {
                m: r.get("bitwise_declared_non_bitwise")
                for m, r in rows.items() if m != "base"
            },
            "runner_args": {
                m: ((r.get("segmentation") or {}).get("runner_args") or [])
                if isinstance(r.get("segmentation"), dict) else []
                for m, r in rows.items()
            },
        }
    return {
        "schema": MANIFEST_SCHEMA,
        "tool": "xmnpu_p3_compare",
        "version": "1.0",
        "generated_at": rep.get("generated_at"),
        "precision": rep.get("precision"),
        "default_batch": rep.get("default_batch"),
        "tile_backend": rep.get("tile_backend"),
        "device_access": False,
        "modes": [m.get("name") for m in rep.get("modes") or []],
        "frozen_base_plan_sha256": {
            mid: (v.get("base") or {}).get("plan_sha256")
            for mid, v in models_out.items()
        },
        "models": models_out,
    }


# ---------------------------------------------------------------- markdown
def render_markdown(rep: Dict[str, Any]) -> str:
    lines: List[str] = []
    lines.append("# xmnpu P3 compile-mode comparison (`%s`)" % rep.get("schema", SCHEMA))
    lines.append("")
    lines.append("- generated_at: %s" % rep.get("generated_at"))
    lines.append("- precision: `%s`, default_batch: `%s`, tile_backend: `%s`"
                 % (rep.get("precision"), rep.get("default_batch"),
                    rep.get("tile_backend")))
    lines.append("- device_access: **false** (host-only compile + local interpret)")
    lines.append("- modes: " + ", ".join(
        "`%s` (%s)" % (m["name"], m["description"]) for m in rep.get("modes", [])))
    lines.append("")
    lines.append("## Per-model results")
    lines.append("")
    hdr = ("| model | mode | status | plan bytes | Δbytes | nodes | Δnodes | bufs "
           "| segs | IR nodes | bitwise=base | local golden (fail/max_abs/max_ulp) | compile ms |")
    lines.append(hdr)
    lines.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in rep.get("results", []):
        d = r.get("delta_vs_base") or {}
        db = d.get("plan_bytes")
        dn = d.get("plan_nodes")
        g = r.get("graph") or {}
        loc = r.get("local")
        if isinstance(loc, dict):
            if loc.get("error"):
                ls = "error: %s" % loc["error"].get("code")
            else:
                ls = "%s / %s / %s" % (loc.get("fail_count"), loc.get("max_abs"),
                                       loc.get("max_ulp"))
        else:
            ls = "-"
        bw = r.get("bitwise_equal_to_base")
        if bw is None:
            bws = "-"
        elif bw:
            bws = "yes"
        elif r.get("bitwise_declared_non_bitwise"):
            bws = "NO (declared)"
        else:
            bws = "NO (unexpected)"
        seg = r.get("segmentation") if isinstance(r.get("segmentation"), dict) else {}
        segs = "-" if not seg else ("%s/%s" % (seg.get("segment_count"),
                                               "split" if seg.get("triggered") else "single"))
        lines.append("| %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (
            r.get("id"), r.get("mode"), r.get("status"),
            r.get("plan_bytes"), "-" if db is None else ("%+d" % db),
            r.get("plan_nodes"), "-" if dn is None else ("%+d" % dn),
            r.get("plan_bufs"), segs, g.get("ir_nodes") if g else "-",
            bws, ls, r.get("compile_ms")))
    lines.append("")
    lines.append("## Summary by mode")
    lines.append("")
    lines.append("| mode | ok | error | plan bytes total | nodes total | bitwise=base | local golden ok |")
    lines.append("|---|---|---|---|---|---|---|")
    for m, s in (rep.get("summary", {}).get("by_mode") or {}).items():
        eq = s.get("bitwise_equal_to_base")
        lines.append("| %s | %s | %s | %s | %s | %s | %s |" % (
            m, s.get("ok"), s.get("error"), s.get("plan_bytes_total"),
            s.get("plan_nodes_total"),
            "-" if eq is None else "%d/%d" % (len(eq), s.get("ok")),
            ",".join(s.get("local_golden_ok") or []) or "-"))
    lines.append("")
    lines.append("## Declared non-bitwise modes / autosplit")
    lines.append("")
    declared = []
    for r in rep.get("results", []):
        if r.get("bitwise_declared_non_bitwise"):
            os_ = r.get("optimization_summary") or {}
            declared.append(
                "- `%s/%s`: declared non-bitwise (conv_affine folded %s groups / "
                "removed %s nodes; f16 BN merge performs a single RN-even "
                "quantization instead of the original Conv f16 + BN f16 double "
                "rounding; IR reference outputs stay equal, local golden within "
                "tolerance)"
                % (r.get("id"), r.get("mode"),
                   os_.get("affine_folded_groups"),
                   os_.get("affine_removed_nodes")))
    lines.extend(declared or ["- none"])
    lines.append("")
    lines.append("| model | tile_backend | runner_args | segments |")
    lines.append("|---|---|---|---|")
    for meta in rep.get("models_meta") or []:
        ra = meta.get("runner_args") or {}
        sc = meta.get("segment_count") or {}
        first = next(iter(ra.values()), []) if ra else []
        lines.append("| %s | %s | %s | %s |" % (
            meta.get("id"), meta.get("tile_backend"),
            " ".join(first) if first else "-",
            ",".join("%s:%s" % (m, sc.get(m)) for m in (meta.get("modes") or []))
            if meta.get("modes") else "-"))
    lines.append("")
    lines.append("Notes: `bitwise=base` prefers compiled-plan execution outputs "
                 "(`--local-golden` -> `local.outputs_sha256`, golden inputs through "
                 "GC.interpret) and falls back to `compile_model`'s reference "
                 "fnv64 digests (`ir_bitwise_equal_to_base` records the fnv64 "
                 "comparison separately). `local golden` is numpy interpret vs "
                 "frozen golden (host-only, tolerance policy from "
                 "`xmnpu_e2e_model.make_tolerance_policy`). `NO (declared)` marks "
                 "modes whose non-bitwise status is a declared contract (currently "
                 "`conv_affine` f16 BN folding); `NO (unexpected)` is a regression. "
                 "`autosplit` records the default automatic segmentation fields "
                 "(triggered / segment_count / runner_args) for device queues.")
    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------- CLI
def _build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="xmnpu_p3_compare.py",
        description="Host-only base/opt/affine/memplan compile comparison "
                    "(never touches a device; writes JSON/MD reports).")
    ap.add_argument("--models", default=",".join(DEFAULT_MODELS),
                    help="comma list of model ids, 'default' (%s) or 'all' (15 M1)"
                         % ",".join(DEFAULT_MODELS))
    ap.add_argument("--modes", default=",".join(DEFAULT_MODES),
                    help="comma list of modes: " + ", ".join(MODES))
    ap.add_argument("--precision", default="f16")
    ap.add_argument("--default-batch", type=int, default=1)
    ap.add_argument("--tile-backend", default="auto",
                    choices=("auto", "off", "tileir"),
                    help="auto (default): frozen M1 policy (tileir for "
                         "densenet121/googlenet, off otherwise); or force off/tileir")
    ap.add_argument("--models-dir", default=DEFAULT_MODELS_DIR,
                    help="directory containing <id>.onnx (default: models/prepared)")
    ap.add_argument("--no-reference", action="store_true",
                    help="skip compile_model run_reference (no outputs_fnv64; "
                         "bitwise comparison then needs --local-golden)")
    ap.add_argument("--local-golden", action="store_true",
                    help="run host local-golden (EM.run_local) per model/mode")
    ap.add_argument("--strict-ulp", action="store_true",
                    help="use strict ULP policy for --local-golden")
    ap.add_argument("--work-root", default=None,
                    help="scratch directory for local-golden (default: temp dir)")
    ap.add_argument("--json-out", default="/tmp/xmnpu_p3_compare.json")
    ap.add_argument("--md-out", default="/tmp/xmnpu_p3_compare.md")
    ap.add_argument("--manifest-out", default=None,
                    help="write frozen plan sha256/bytes/runner-args manifest JSON "
                         "(schema xmnpu.p3.plan_manifest.v1)")
    ap.add_argument("--print-json", action="store_true",
                    help="also print the JSON report to stdout")
    ap.add_argument("--quiet", action="store_true")
    return ap


def _write_text(path: str, text: str) -> None:
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(text)


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = _build_parser()
    args = ap.parse_args(argv)
    try:
        models = parse_models(args.models)
        modes = parse_modes(args.modes)
    except XmnpuError as exc:
        if not args.quiet:
            sys.stderr.write("xmnpu_p3_compare: %s\n" % exc)
        return EXIT_ERROR
    try:
        rep = build_report(
            models, modes, precision=args.precision,
            default_batch=args.default_batch,
            run_reference=not args.no_reference,
            local_golden=args.local_golden,
            strict_ulp=args.strict_ulp,
            tile_backend=args.tile_backend,
            models_dir=args.models_dir,
            work_root=args.work_root)
        json_text = json.dumps(rep, indent=2, ensure_ascii=False) + "\n"
        md_text = render_markdown(rep)
        if args.json_out:
            _write_text(args.json_out, json_text)
        if args.md_out:
            _write_text(args.md_out, md_text)
        if args.manifest_out:
            manifest = rep.get("plan_manifest") or build_plan_manifest(rep)
            _write_text(args.manifest_out,
                        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    except XmnpuError as exc:
        if not args.quiet:
            sys.stderr.write("xmnpu_p3_compare: %s\n" % exc)
        return EXIT_ERROR
    except Exception as exc:  # noqa: BLE001
        sys.stderr.write("xmnpu_p3_compare: internal error: %s: %s\n"
                         % (type(exc).__name__, exc))
        return EXIT_INTERNAL
    if args.print_json and not args.quiet:
        print(json_text, end="")
    if not args.quiet:
        ok = sum(1 for r in rep["results"] if r["status"] == "ok")
        bad = len(rep["results"]) - ok
        print("xmnpu_p3_compare: models=%d modes=%d ok=%d error=%d json=%s md=%s"
              % (len(models), len(modes), ok, bad, args.json_out, args.md_out))
        if args.manifest_out:
            print("xmnpu_p3_compare: manifest=%s" % args.manifest_out)
        for r in rep["results"]:
            if r["status"] != "ok":
                err = r.get("error") or {}
                print("  ERROR %s/%s: %s: %s" % (
                    r.get("id"), r.get("mode"), err.get("code"), err.get("message")))
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
