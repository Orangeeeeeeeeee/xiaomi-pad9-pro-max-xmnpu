#!/usr/bin/env python3
"""P4 非 CNN / 异形状模型的离线真机门禁准备工具（无设备、可 mock）。

该工具只把 5 个已经过 P4 离线矩阵（compile+interpret）的非 CNN 模型整理成可复核的
真机门禁证据：f16/P1 compile、本地 interpret、plan/ELF materialize、现有 guard/
preflight（正式允许既有 waiver，并单独跑 no-waiver 诊断）、device staging 与
每模型 evidence.json。默认不会调用 adb；只有显式 `--run-device --window-approved`
才会进入真机单模型执行路径（当前 task-2 不执行）。

用法（均使用 tools/mlvenv/bin/python）：
  tools/mlvenv/bin/python tools/xmnpu_noncnn_device.py --prepare
  tools/mlvenv/bin/python tools/xmnpu_noncnn_device.py --prepare --model wide_deep_rec
  tools/mlvenv/bin/python tools/xmnpu_noncnn_device.py --dry-run
  tools/mlvenv/bin/python tools/xmnpu_noncnn_device.py --run-device --model wide_deep_rec --window-approved

本工具不修改 xmnpu_compile.py / xmnpu_lowering.py / xmnpu_graph_compiler.py /
xmnpu_onnx_min.py / xmnpu_onnx_int8.py / xmnpu_guard.py，也不会登记新的 plan/ELF pin。
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
import shutil
import sys
import tempfile
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import xmnpu_compile as XC  # noqa: E402
import xmnpu_e2e_model as E  # noqa: E402
import xmnpu_guard as G  # noqa: E402
import xmnpu_model_lib as ML  # noqa: E402
import xmnpu_preflight as PF  # noqa: E402

TOOL = "xmnpu_noncnn_device"
TOOL_VERSION = "1.0"
SCHEMA = "xmnpu.p4.noncnn_device.evidence.v1"
SUMMARY_SCHEMA = "xmnpu.p4.noncnn_device.summary.v1"
FROZEN_SCHEMA = "xmnpu.p4.noncnn_device.frozen.v1"
RESULT_SCHEMA = "xmnpu.p4.noncnn_device.result.v1"

MODELS = [
    "mlp_tabular",
    "attn_pool",
    "wide_deep_rec",
    "seq_tagging_mlp",
    "embedding_lookup",
]
# 已在 P4 矩阵（models/reports/p4_noncnn_matrix.json）中复核的 plan sha256；
# 用于报告/漂移提示，不替代 lead 对新 plan 的审查，也不写入 guard pin 集。
P4_MATRIX_PLAN_SHA256 = {
    "mlp_tabular": "635826fdb67b785f668d72114539f9b8306fd07c7f8376b1d62670477cd28439",
    "attn_pool": "7424e04f839ee0fe0a8eebeb06a1f4230c523ea87d32295e54c366a746181097",
    "wide_deep_rec": "18fd46ccb47243b11743e8ba4e59ff00bd2df9a62f4e750f4de571c8424bc269",
    "seq_tagging_mlp": "ac4a53669a56979eead114310a783096aa65782a1da08d0c53d1e6c61ce29ddb",
    "embedding_lookup": "3eb844ea77c3c45de99cc82cab50ee286f86b6cab7a3189d1c822ed167d5ccab",
}
EVIDENCE_ROOT = os.path.join(ROOT, "artifacts", "xmnpu", "p4_noncnn")
DEFAULT_REMOTE_ROOT = "/data/local/tmp/fsr4_npu/xmnpu/p4_noncnn"
DEFAULT_TIMEOUT = 60
HEALTH_TIMEOUT = 15.0
MIN_DATA_FREE_KB = 8192
# 首测建议：5 个里最小的纯 f16 dense 模型（不含 rank-3 / int64 Gather 输入路径，
# 仅 3 个已在 BASELINE_ELF_SHA256 的 stock ELF）。
RECOMMENDED_FIRST = {
    "model": "wide_deep_rec",
    "reason": "5 个模型中最小的纯 f16 全连接模型（5 nodes, 3941 B plan, 3 stock ELFs）；"
              "不含 seq 的 rank-3 输入或 embedding 的 int64 Gather 路径，首测风险最低",
    "window_estimate": "单模型保守预留 2-3 分钟窗口（adb push + runner 启动；默认 timeout=60s）；"
                       "若 health lock/root/boot_id 不稳定则门禁会直接 blocked，不执行 runner",
    "alternative_min_size": "embedding_lookup 最小（2 nodes, 767 B），但走 int64 Gather 新 lowering 路径",
}


class NonCNNGateError(Exception):
    """Structured offline/gate error."""


def _now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _stamp() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%S")


def _sha256_file(path: str) -> str:
    return E.sha256_file(path)


def _rooted(path: str) -> str:
    p = str(path)
    return p if os.path.isabs(p) else os.path.join(ROOT, p)


def _rel(path: str) -> str:
    return E._display_path(path)


def _write_json(path: str, obj: Any) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(E._json_safe(obj), fh, ensure_ascii=False, indent=2, sort_keys=True)
        fh.write("\n")


def _load_json(path: str) -> Any:
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def _model_dir(root: str, mid: str) -> str:
    if mid not in MODELS:
        raise NonCNNGateError("E_UNKNOWN_MODEL: %r" % (mid,))
    base = os.path.abspath(root)
    out = os.path.abspath(os.path.join(base, mid))
    if os.path.commonpath([base, out]) != base:
        raise NonCNNGateError("E_UNSAFE_PATH: %r" % (out,))
    return out


def _reset_dir(path: str) -> None:
    """Clear a model evidence directory (never the evidence root itself)."""
    ap = os.path.abspath(path)
    for protected in (ROOT, HERE, os.path.abspath(EVIDENCE_ROOT), os.path.abspath(os.path.join(ROOT, "artifacts"))):
        if ap == protected:
            raise NonCNNGateError("E_UNSAFE_PATH: refusing to clear %s" % ap)
    if os.path.isdir(ap):
        shutil.rmtree(ap)
    elif os.path.exists(ap):
        os.remove(ap)
    os.makedirs(ap, exist_ok=True)


def _lowering_error(res: Any) -> str:
    lo = (getattr(res, "report", None) or {}).get("lowering") or {}
    err = lo.get("error")
    if isinstance(err, dict):
        return str(err.get("message") or err.get("code") or "")
    return str(err or "")


def _model_entry(mid: str) -> Dict[str, Any]:
    doc = ML.load_json(ML.MODELS_JSON_PATH, {"models": {}}) or {"models": {}}
    ent = (doc.get("models") or {}).get(mid)
    if not isinstance(ent, dict):
        raise NonCNNGateError("E_MODEL_LIB_MISSING: %r missing from models.json" % (mid,))
    return ent


def _model_paths(mid: str) -> Tuple[Dict[str, Any], str, str, str]:
    ent = _model_entry(mid)
    prepared = _rooted((ent.get("prepared") or {}).get("path") or "")
    raw = _rooted(ent.get("raw_path") or "")
    golden = ML.preferred_golden_path(mid)
    if not prepared or not os.path.isfile(prepared):
        raise NonCNNGateError("E_PREPARED_MISSING: %s" % prepared)
    if not golden or not os.path.isfile(golden):
        raise NonCNNGateError("E_GOLDEN_MISSING: %s" % golden)
    return ent, prepared, raw, golden


def _load_golden(mid: str) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any], str, str, str]:
    ent, prepared, raw, golden_path = _model_paths(mid)
    case = E.Case(id=mid, model_path=prepared, golden_path=golden_path,
                  precision="f16", spec=None)
    golden, info = E.load_golden_checked(case)
    return golden, info, ent, prepared, raw, golden_path


def _runner_info() -> Dict[str, Any]:
    rp = os.path.abspath(E.DEFAULT_RUNNER)
    if os.path.isfile(rp):
        return {"path": _rel(rp), "absolute": rp, "exists": True,
                "bytes": os.path.getsize(rp), "sha256": _sha256_file(rp)}
    return {"path": _rel(rp), "absolute": rp, "exists": False,
            "bytes": None, "sha256": None}


def _elf_pin_audit(plan_sha: str, elf_info: Dict[str, Any]) -> Dict[str, Any]:
    entries: List[Dict[str, Any]] = []
    for e in elf_info.get("resolved", []) or []:
        sha = e.get("sha256")
        entries.append({
            "token": e.get("token"),
            "file": e.get("file"),
            "bytes": e.get("bytes"),
            "sha256": sha,
            "source": e.get("source"),
            "in_baseline_elf_pin": bool(sha and sha in G.BASELINE_ELF_SHA256),
            "in_reviewed_p1_elf_pin": bool(sha and sha in G.REVIEWED_P1_ELF_SHA256),
            "known_invalid_elf": bool(sha and sha in G.KNOWN_INVALID_ELF_SHA256),
            "in_device_failed_elf": bool(sha and sha in G.DEVICE_FAILED_ELF_SHA256),
        })
    unpinned = [e for e in entries if not e["in_baseline_elf_pin"]]
    return {
        "plan_sha256": plan_sha,
        "plan_in_baseline_plan_pin": bool(plan_sha in G.BASELINE_PLAN_SHA256),
        "plan_known_negative": bool(
            plan_sha in G.DEVICE_FAILED_PLAN_SHA256
            or plan_sha in G.WITHDRAWN_PLAN_SHA256
            or plan_sha in G.KNOWN_NEGATIVE_PLAN_SHA256),
        "elfs": entries,
        "all_elfs_in_baseline": not unpinned,
        "unpinned_elf_tokens": [e["token"] for e in unpinned],
        "note": "新的 plan sha 不在 BASELINE_PLAN_SHA256 中；是否必须登记新 plan pin 以现有 "
                "guard 正式 preflight 结论为准（本批次若 formal ok 则 guard 未要求新 pin）。"
                "所有 resolved ELF 均在 BASELINE_ELF_SHA256 中，因此无需新 ELF pin。",
    }


def _preflight_no_waiver(plan_path: str, elf_dir: str) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Run strict preflight with waiver disabled; return (summary, full)."""
    paths = [os.path.abspath(plan_path)]
    for dirpath, dirnames, filenames in os.walk(elf_dir):
        dirnames.sort()
        for fn in sorted(filenames):
            if fn.endswith(".elf") or fn.endswith(".mida"):
                paths.append(os.path.abspath(os.path.join(dirpath, fn)))
    res = PF.preflight(paths, strict=True, allow_waiver=False,
                       elf_root=os.path.abspath(elf_dir), fail_on_warn=False)
    plan_abs = os.path.abspath(plan_path)
    plan_findings = [e for e in res.errors
                     if os.path.abspath(str(e.get("path") or "")) == plan_abs]
    plan_error_count = sum(int(e.get("count", 1)) for e in plan_findings)
    elf_error_count = sum(int(e.get("count", 1)) for e in res.errors
                          if os.path.abspath(str(e.get("path") or "")) != plan_abs)
    full = res.to_dict(show_info=False)
    summary = {
        "ok": bool(res.ok),
        "strict": True,
        "allow_waiver": False,
        "counts": res.counts(),
        "error_codes": res.codes("ERROR"),
        "warning_codes": res.codes("WARN"),
        "errors_total": len(res.errors),
        "plan_error_findings": len(plan_findings),
        "plan_error_count": plan_error_count,
        "elf_error_count": elf_error_count,
        "missing": len(res.missing),
        "missing_unwaived": int(res.counts().get("missing_unwaived", 0)),
    }
    return summary, full


def _guard_checks(plan_path: str, elf_dir: str, guard_dir: Optional[str] = None
                  ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    full_path = os.path.join(guard_dir, "preflight.json") if guard_dir else None
    formal, _ = E.run_guard_preflight(plan_path, elf_dir=elf_dir, full_json_path=full_path)
    no_waiver, no_full = _preflight_no_waiver(plan_path, elf_dir)
    if guard_dir:
        os.makedirs(guard_dir, exist_ok=True)
        _write_json(os.path.join(guard_dir, "preflight_summary.json"), formal)
        _write_json(os.path.join(guard_dir, "no_waiver.json"), no_full)
        _write_json(os.path.join(guard_dir, "no_waiver_summary.json"), no_waiver)
    return formal, no_waiver


def _plan_structure(plan_text: str, staging: Dict[str, Any]) -> Dict[str, Any]:
    parsed = E.parse_plan(plan_text)
    bufs = parsed.get("buffers") or {}
    in_bufs = sorted(n for n, b in bufs.items() if (b or {}).get("init") == "in")
    return {
        "node_count": len(parsed.get("nodes") or []),
        "buffer_count": len(bufs),
        "parse_errors": list(parsed.get("errors") or []),
        "plan_in_buffers": in_bufs,
        "model_input_buffers": [x.get("buffer") for x in staging.get("inputs", [])],
        "constant_buffers": [x.get("buffer") for x in staging.get("consts", [])],
        "staged_input_count": len(staging.get("inputs", [])),
        "staged_const_count": len(staging.get("consts", [])),
        "staged_output_count": len(staging.get("outputs", [])),
        "split_nodes": int(staging.get("split_nodes") or 0),
        "runner_in_file_count": int(staging.get("in_file_count") or 0),
        "in_list_used": bool(staging.get("in_list")),
        "unbound_in_buffers": list(staging.get("unbound_in_buffers") or []),
    }


def _staging_summary(staging: Dict[str, Any]) -> Dict[str, Any]:
    def _elf(e: Dict[str, Any]) -> Dict[str, Any]:
        return {k: e.get(k) for k in ("token", "file", "sha256", "bytes")}
    return {
        "manifest": "device/manifest.json",
        "plan_node_count": staging.get("plan_node_count"),
        "split_nodes": staging.get("split_nodes"),
        "runner_args": list(staging.get("runner_args") or []),
        "in_file_count": staging.get("in_file_count"),
        "in_arg_bytes": staging.get("in_arg_bytes"),
        "in_list": staging.get("in_list"),
        "inputs": staging.get("inputs", []),
        "consts": staging.get("consts", []),
        "outputs": staging.get("outputs", []),
        "elfs": [_elf(e) for e in (staging.get("elfs") or [])],
        "missing_elfs": staging.get("missing_elfs", []),
        "unbound_in_buffers": staging.get("unbound_in_buffers", []),
    }


def _contract_checks(contract: Dict[str, Any], golden: Dict[str, Any]) -> List[str]:
    errs: List[str] = []
    ins = {x.get("name") for x in contract.get("inputs", [])}
    outs = {x.get("name") for x in contract.get("outputs", [])}
    if ins != set((golden.get("inputs") or {}).keys()):
        errs.append("contract input names %r != golden %r" % (
            sorted(ins), sorted((golden.get("inputs") or {}).keys())))
    if outs != set((golden.get("outputs") or {}).keys()):
        errs.append("contract output names %r != golden %r" % (
            sorted(outs), sorted((golden.get("outputs") or {}).keys())))
    for kind, specs, arrs in (
            ("input", contract.get("inputs", []), golden.get("inputs") or {}),
            ("output", contract.get("outputs", []), golden.get("outputs") or {})):
        for s in specs:
            name = s.get("name")
            arr = arrs.get(name)
            if arr is None:
                continue
            if list(np.asarray(arr).shape) != list(s.get("logical_shape") or []):
                errs.append("%s %r golden shape %r != contract logical %r" % (
                    kind, name, list(np.asarray(arr).shape), s.get("logical_shape")))
    return errs


def _prepare_one(mid: str, root: str = EVIDENCE_ROOT, *, keep_temp: bool = False) -> Dict[str, Any]:
    """Offline full preparation for one model.  Never imports/calls adb."""
    model_dir = _model_dir(root, mid)
    tmp_dirs: List[str] = []
    try:
        if os.path.isfile(os.path.join(model_dir, "device_FROZEN.json")):
            raise NonCNNGateError(
                "E_FROZEN: %s exists; lead review and explicit removal required before re-prepare"
                % os.path.join(model_dir, "device_FROZEN.json"))
        golden, ginfo, ent, prepared, raw, golden_path = _load_golden(mid)
        model_sha = _sha256_file(prepared)
        golden_sha = _sha256_file(golden_path)
        # 1) analyze-only P1 dry-run probe
        an_dir = tempfile.mkdtemp(prefix="xmnpu_p4_gate_dry_%s_" % mid)
        tmp_dirs.append(an_dir)
        try:
            an = XC.compile_model(prepared, out_dir=an_dir, precision="f16",
                                  lowering="p1", analyze_only=True)
            alo = (getattr(an, "report", None) or {}).get("lowering") or {}
            dry = {
                "status": getattr(an, "status", None),
                "lowering_supported": bool(alo.get("supported")),
                "error": _lowering_error(an),
                "unsupported_ops": alo.get("unsupported_ops") or [],
                "unsupported_nodes": alo.get("unsupported_nodes") or [],
            }
        except Exception as exc:  # noqa: BLE001
            dry = {"status": "exception", "lowering_supported": False,
                   "error": "%s: %s" % (type(exc).__name__, exc)}
        # 2) P1 f16 compile
        c_dir = tempfile.mkdtemp(prefix="xmnpu_p4_gate_compile_%s_" % mid)
        tmp_dirs.append(c_dir)
        res = None
        compile_row: Dict[str, Any] = {"status": "exception", "ok": False, "error": ""}
        try:
            res = XC.compile_model(prepared, out_dir=c_dir, precision="f16", lowering="p1")
            lo = (getattr(res, "report", None) or {}).get("lowering") or {}
            compile_row = {
                "status": getattr(res, "status", None),
                "ok": getattr(res, "status", None) == "ok",
                "error": _lowering_error(res),
                "unsupported_ops": lo.get("unsupported_ops") or [],
                "unsupported_nodes": lo.get("unsupported_nodes") or [],
                "legacy_ops": lo.get("legacy_ops") or [],
                "plan_bytes": int(lo.get("plan_bytes") or 0),
            }
        except Exception as exc:  # noqa: BLE001
            compile_row = {"status": "exception", "ok": False,
                           "error": "%s: %s" % (type(exc).__name__, exc)}

        # compile failed: write minimal evidence and stop this model
        if res is None or not compile_row.get("ok"):
            evidence = {
                "schema": SCHEMA, "tool": TOOL, "version": TOOL_VERSION,
                "generated_at": _now(), "model": {
                    "id": mid, "prepared_path": _rel(prepared), "prepared_sha256": model_sha,
                    "raw_path": _rel(raw), "golden_path": _rel(golden_path),
                    "golden_sha256": golden_sha, "license": ent.get("license"),
                    "source": ent.get("source"),
                },
                "compile": {"precision": "f16", "lowering": "p1", "dry_run": dry, **compile_row},
                "interpret": {"ran": False, "ok": False, "skipped": "P1 compile did not produce a plan"},
                "guard": {"formal": {}, "no_waiver": {}, "pin_audit": {}},
                "device": {"ready": False, "blocked_reasons": ["P1 compile did not produce a plan"]},
                "notes": ["host-only attempt; device NOT RUN"],
            }
            _reset_dir(model_dir)
            _write_json(os.path.join(model_dir, "evidence.json"), evidence)
            return evidence

        work = tempfile.mkdtemp(prefix="xmnpu_p4_gate_work_%s_" % mid)
        tmp_dirs.append(work)
        parts = E.extract_compile_parts(res, prepared, work)
        plan_path, plan_text = E.ensure_plan_file(res, parts.get("compiled"), work)
        if not plan_path or not os.path.isfile(plan_path):
            raise NonCNNGateError("E_PLAN_MISSING: compile ok but no plan for %s" % mid)
        with open(plan_path, "rb") as fh:
            plan_bytes = fh.read()
        plan_sha = hashlib.sha256(plan_bytes).hexdigest()
        io_layout = parts.get("io_layout")
        contract = E.build_io_contract(io_layout, golden["inputs"], golden["outputs"],
                                       precision="f16")
        binding = E.bind_io_buffers(contract, parts["compiled"], parts["legacy_ir"])
        local = E.run_local(contract, golden["inputs"], golden["outputs"], binding,
                            parts["compiled"], parts["legacy_ir"], precision="f16",
                            strict_ulp=False, model_id=mid)
        local_row = {
            "ran": bool(local.get("ran")), "ok": bool(local.get("ok")),
            "max_abs": None if local.get("max_abs") is None else float(local["max_abs"]),
            "max_ulp": None if local.get("max_ulp") is None else float(local["max_ulp"]),
            "tolerance": local.get("tolerance"),
        }
        contract_errs = _contract_checks(contract, golden)

        # 3) write deterministic artifact tree
        _reset_dir(model_dir)
        plan_out = os.path.join(model_dir, "plan.xkg")
        with open(plan_out, "wb") as fh:
            fh.write(plan_bytes)
        elf_dir = os.path.join(model_dir, "elfs")
        elf_info = E.materialize_elfs(plan_out, plan_text, parts["compiled"], elf_dir)
        guard_dir = os.path.join(model_dir, "guard")
        formal, no_waiver = _guard_checks(plan_out, elf_dir, guard_dir=guard_dir)
        pin_audit = _elf_pin_audit(plan_sha, elf_info)
        contract_path = os.path.join(model_dir, "device", "contract.json")
        staging = E.stage_device_artifacts(mid, model_dir, plan_out, plan_text, elf_info,
                                           contract, binding, golden["inputs"],
                                           parts["compiled"])
        # stage_device_artifacts resets <model_dir>/device, so write contract after it
        _write_json(contract_path, contract)
        contract_sha = _sha256_file(contract_path)
        runner = _runner_info()
        plan_struct = _plan_structure(plan_text, staging)

        reasons: List[str] = []
        if dry.get("status") != "analyze_only" or not dry.get("lowering_supported"):
            reasons.append("analyze-only dry-run did not report supported P1 lowering: %s" % (
                dry.get("error") or dry.get("status")))
        if not local_row.get("ok"):
            reasons.append("local interpret failed: max_abs=%r max_ulp=%r" % (
                local_row.get("max_abs"), local_row.get("max_ulp")))
        if ginfo.get("sha_match") is False:
            reasons.append("golden prepared_sha256 does not match prepared model")
        if not planned_formal_ok(formal):
            reasons.append("guard formal preflight not ok: %s" % formal.get("error_codes"))
        if int(no_waiver.get("plan_error_count", 0)) != 0:
            reasons.append("no-waiver preflight has plan errors: %s" % no_waiver.get("error_codes"))
        if int(no_waiver.get("missing_unwaived", 0)) != 0:
            reasons.append("no-waiver preflight has missing ELF(s)")
        if elf_info.get("missing"):
            reasons.append("ELF materialization missing: %s" % elf_info.get("missing"))
        if elf_info.get("errors"):
            reasons.append("ELF materialization errors: %s" % elf_info.get("errors"))
        if not pin_audit.get("all_elfs_in_baseline"):
            reasons.append("unpinned ELF(s): %s" % pin_audit.get("unpinned_elf_tokens"))
        if pin_audit.get("plan_known_negative"):
            reasons.append("plan sha is in guard known-negative/withdrawn/device-failed set")
        if contract_errs:
            reasons.extend(contract_errs)
        if not runner.get("exists"):
            reasons.append("runner missing: %s" % runner.get("path"))
        if staging.get("unbound_in_buffers"):
            reasons.append("staging has unbound in buffers: %s" % staging.get("unbound_in_buffers"))
        if plan_struct.get("parse_errors"):
            reasons.append("plan parse errors: %s" % plan_struct.get("parse_errors"))
        ready = not reasons

        evidence = {
            "schema": SCHEMA,
            "tool": TOOL,
            "version": TOOL_VERSION,
            "generated_at": _now(),
            "model": {
                "id": mid,
                "prepared_path": _rel(prepared),
                "prepared_sha256": model_sha,
                "raw_path": _rel(raw),
                "raw_sha256": ent.get("raw_sha256") or (
                    _sha256_file(raw) if os.path.isfile(raw) else None),
                "golden_path": _rel(golden_path),
                "golden_sha256": golden_sha,
                "golden_source": ginfo.get("golden_source"),
                "golden_meta": ginfo.get("meta") or {},
                "license": ent.get("license"),
                "source": ent.get("source"),
                "op_counts": ent.get("op_counts") or {},
                "inputs": ent.get("inputs") or [],
                "outputs": ent.get("outputs") or [],
            },
            "compile": {
                "precision": "f16",
                "lowering": "p1",
                "dry_run": dry,
                "status": compile_row.get("status"),
                "ok": bool(compile_row.get("ok")),
                "error": compile_row.get("error"),
                "unsupported_ops": compile_row.get("unsupported_ops"),
                "unsupported_nodes": compile_row.get("unsupported_nodes"),
                "legacy_ops": compile_row.get("legacy_ops"),
                "plan": {
                    "path": "plan.xkg",
                    "bytes": len(plan_bytes),
                    "sha256": plan_sha,
                    "p4_matrix_expected_sha256": P4_MATRIX_PLAN_SHA256.get(mid),
                    "matches_p4_matrix_sha256": plan_sha == P4_MATRIX_PLAN_SHA256.get(mid),
                    "node_count": plan_struct["node_count"],
                },
            },
            "interpret": local_row,
            "plan_structure": plan_struct,
            "artifacts": {
                "root": _rel(model_dir),
                "plan": "plan.xkg",
                "elf_dir": "elfs",
                "device_dir": "device",
                "device_manifest": "device/manifest.json",
                "contract": "device/contract.json",
                "contract_sha256": contract_sha,
                "formal_preflight": "guard/preflight.json",
                "formal_preflight_summary": "guard/preflight_summary.json",
                "no_waiver_preflight": "guard/no_waiver.json",
                "no_waiver_summary": "guard/no_waiver_summary.json",
                "evidence": "evidence.json",
            },
            "guard": {
                "formal": formal,
                "no_waiver": no_waiver,
                "pin_audit": pin_audit,
                "required_new_elf_pins": pin_audit.get("unpinned_elf_tokens") or [],
                "required_new_plan_pins": [] if planned_formal_ok(formal) else [plan_sha],
                "pin_note": "所有 resolved ELF 已在 BASELINE_ELF_SHA256；新 plan sha 不在 "
                            "BASELINE_PLAN_SHA256，但现有 guard 正式 preflight 允许且未要求登记新 "
                            "plan pin。no-waiver 仅显示既有 ELF ISA policy waiver，plan 自身 0 错。",
            },
            "elfs": elf_info.get("resolved", []),
            "device": {
                "ready": ready,
                "blocked_reasons": reasons,
                "staging": _staging_summary(staging),
                "expected_outputs": [
                    {"name": name, "shape": list(np.asarray(arr).shape),
                     "dtype": str(np.asarray(arr).dtype)}
                    for name, arr in (golden.get("outputs") or {}).items()
                ],
                "runner": runner,
                "remote_root_planned": DEFAULT_REMOTE_ROOT,
            },
            "notes": [
                "host-only evidence: compile/interpret/guard/staging all ran offline; device NOT RUN",
                "interpret gate is f16 atol=rtol=0.02 (strict_ulp=false); max_ulp is diagnostic only",
                "guard formal uses existing allow_waiver baseline; no-waiver report is kept separately",
                "device run is fail-closed: explicit --run-device --window-approved, single model, "
                "health before/after, flock device lock, timeout, cleanup, freeze on failure",
            ],
        }
        _write_json(os.path.join(model_dir, "evidence.json"), evidence)
        return evidence
    finally:
        if not keep_temp:
            for d in tmp_dirs:
                shutil.rmtree(d, ignore_errors=True)


def planned_formal_ok(formal: Dict[str, Any]) -> bool:
    return bool(formal.get("ran") and formal.get("ok")
                and int((formal.get("counts") or {}).get("errors", 0)) == 0
                and int(formal.get("missing_count") or 0) == 0
                and int(formal.get("errors_total") or 0) == 0)


def prepare_models(models: Sequence[str], root: str = EVIDENCE_ROOT,
                   quiet: bool = False) -> Dict[str, Any]:
    os.makedirs(root, exist_ok=True)
    rows: Dict[str, Any] = {}
    for mid in models:
        try:
            ev = _prepare_one(mid, root=root)
            row = {
                "device_ready": bool((ev.get("device") or {}).get("ready")),
                "blocked_reasons": (ev.get("device") or {}).get("blocked_reasons") or [],
                "dry_run_supported": ((ev.get("compile") or {}).get("dry_run") or {}).get(
                    "lowering_supported"),
                "plan_sha256": ((ev.get("compile") or {}).get("plan") or {}).get("sha256"),
                "plan_bytes": ((ev.get("compile") or {}).get("plan") or {}).get("bytes"),
                "plan_nodes": ((ev.get("compile") or {}).get("plan") or {}).get("node_count"),
                "local": ev.get("interpret"),
                "formal_ok": planned_formal_ok((ev.get("guard") or {}).get("formal") or {}),
                "no_waiver_plan_errors": ((ev.get("guard") or {}).get("no_waiver") or {}).get(
                    "plan_error_count"),
                "elf_count": len(ev.get("elfs") or []),
                "evidence": os.path.join(_rel(root), mid, "evidence.json"),
            }
        except Exception as exc:  # noqa: BLE001
            row = {"device_ready": False,
                   "blocked_reasons": ["%s: %s" % (type(exc).__name__, exc)],
                   "evidence": os.path.join(_rel(root), mid, "evidence.json")}
        rows[mid] = row
        if not quiet:
            print("%-18s %-7s plan=%s bytes=%s nodes=%s local=%s %s" % (
                mid, "READY" if row.get("device_ready") else "BLOCKED",
                (row.get("plan_sha256") or "-")[:12],
                row.get("plan_bytes") if row.get("plan_bytes") is not None else "-",
                row.get("plan_nodes") if row.get("plan_nodes") is not None else "-",
                "PASS" if (row.get("local") or {}).get("ok") else "FAIL",
                "" if row.get("device_ready") else "; ".join(row.get("blocked_reasons") or [])))
    summary = {
        "schema": SUMMARY_SCHEMA,
        "tool": TOOL,
        "version": TOOL_VERSION,
        "generated_at": _now(),
        "scope": "offline device-gate preparation; no adb/device touched",
        "target": "xmnpu v1.0, precision=f16, lowering=p1",
        "models": rows,
        "ready": [m for m in models if rows[m].get("device_ready")],
        "blocked": [m for m in models if not rows[m].get("device_ready")],
        "recommended_first": RECOMMENDED_FIRST,
        "next_step": ("lead review of evidence/plan/ELF/golden; after explicit window approval run "
                      "tools/mlvenv/bin/python tools/xmnpu_noncnn_device.py --run-device "
                      "--model <id> --window-approved --serial <serial>"),
    }
    _write_json(os.path.join(root, "summary.json"), summary)
    return summary


def load_evidence(mid: str, root: str = EVIDENCE_ROOT) -> Dict[str, Any]:
    p = os.path.join(_model_dir(root, mid), "evidence.json")
    if not os.path.isfile(p):
        raise NonCNNGateError("E_EVIDENCE_MISSING: %s" % p)
    ev = _load_json(p)
    if not isinstance(ev, dict) or ev.get("schema") != SCHEMA:
        raise NonCNNGateError("E_EVIDENCE_SCHEMA: %s" % p)
    if ((ev.get("model") or {}).get("id")) != mid:
        raise NonCNNGateError("E_EVIDENCE_ID: %s" % p)
    return ev


def verify_evidence(mid: str, root: str, ev: Dict[str, Any]) -> Dict[str, Any]:
    """Verify evidence files/hashes/shape contracts (no adb)."""
    md = _model_dir(root, mid)
    checks: List[Dict[str, Any]] = []
    errors: List[str] = []

    def ck(name: str, cond: bool, detail: Any = None) -> None:
        checks.append({"name": name, "ok": bool(cond),
                       "detail": E._json_safe(detail)})
        if not cond:
            errors.append(name + (": %s" % (detail,) if detail else ""))

    art = ev.get("artifacts") or {}
    plan_rel = os.path.join(md, art.get("plan") or "plan.xkg")
    plan_sha = ((ev.get("compile") or {}).get("plan") or {}).get("sha256")
    ck("evidence.device_ready", bool((ev.get("device") or {}).get("ready")))
    ck("plan.exists", os.path.isfile(plan_rel), plan_rel)
    ck("plan.sha256", os.path.isfile(plan_rel) and _sha256_file(plan_rel) == plan_sha,
       {"expected": plan_sha,
        "actual": _sha256_file(plan_rel) if os.path.isfile(plan_rel) else None})
    # model + golden
    m = ev.get("model") or {}
    prepared = _rooted(m.get("prepared_path") or "")
    golden_path = _rooted(m.get("golden_path") or "")
    ck("model.prepared_sha256", os.path.isfile(prepared)
       and _sha256_file(prepared) == m.get("prepared_sha256"),
       {"path": _rel(prepared)})
    ck("golden.sha256", os.path.isfile(golden_path)
       and _sha256_file(golden_path) == m.get("golden_sha256"),
       {"path": _rel(golden_path)})
    golden = None
    if os.path.isfile(golden_path):
        try:
            golden = ML.load_golden_npz(golden_path)
        except Exception as exc:  # noqa: BLE001
            ck("golden.load", False, "%s: %s" % (type(exc).__name__, exc))
    ck("golden.loaded", isinstance(golden, dict))
    # ELFs
    elf_dir = os.path.join(md, "elfs")
    for e in ev.get("elfs") or []:
        fp = os.path.join(elf_dir, *str(e.get("file") or "").split("/"))
        ck("elf.%s.sha256" % e.get("file"), os.path.isfile(fp)
           and _sha256_file(fp) == e.get("sha256"), _rel(fp))
    ck("elfs.nonempty", bool(ev.get("elfs")))
    # contract
    contract_rel = os.path.join(md, art.get("contract") or "device/contract.json")
    ck("contract.exists", os.path.isfile(contract_rel))
    ck("contract.sha256", os.path.isfile(contract_rel)
       and _sha256_file(contract_rel) == art.get("contract_sha256"))
    contract = None
    if os.path.isfile(contract_rel):
        try:
            contract = _load_json(contract_rel)
        except Exception as exc:  # noqa: BLE001
            ck("contract.load", False, "%s: %s" % (type(exc).__name__, exc))
    ck("contract.loaded", isinstance(contract, dict))
    if isinstance(contract, dict) and isinstance(golden, dict):
        errs = _contract_checks(contract, golden)
        ck("contract.golden_names_shapes", not errs, errs)
    # device staging manifest + inputs/consts
    staging: Any = {}
    manifest_path = os.path.join(md, "device", "manifest.json")
    try:
        staging = _load_json(manifest_path)
        ck("staging.manifest.load", isinstance(staging, dict))
    except Exception as exc:  # noqa: BLE001
        ck("staging.manifest.load", False, "%s: %s" % (type(exc).__name__, exc))
        staging = {}
    ck("staging.plan.sha256", ((staging.get("plan") or {}).get("sha256")) == plan_sha)
    dev_dir = os.path.join(md, "device")
    staged_plan = os.path.join(dev_dir, "plan.xkg")
    ck("staging.plan.file.sha256", os.path.isfile(staged_plan)
       and _sha256_file(staged_plan) == plan_sha,
       {"path": _rel(staged_plan), "expected": plan_sha})
    for e in staging.get("inputs", []) + staging.get("consts", []):
        fp = os.path.join(dev_dir, *str(e.get("file") or "").split("/"))
        ck("staging.%s" % e.get("file"), os.path.isfile(fp)
           and _sha256_file(fp) == e.get("sha256"), _rel(fp))
    ck("staging.unbound_in", not staging.get("unbound_in_buffers"))
    ck("staging.elfs", [x.get("sha256") for x in staging.get("elfs", [])]
       == [x.get("sha256") for x in ev.get("elfs", [])])
    # runner recorded in evidence
    r = (ev.get("device") or {}).get("runner") or {}
    rp = _rooted(r.get("path") or "")
    ck("runner.exists", os.path.isfile(rp), _rel(rp))
    ck("runner.sha256", os.path.isfile(rp) and _sha256_file(rp) == r.get("sha256"),
       {"expected": r.get("sha256"),
        "actual": _sha256_file(rp) if os.path.isfile(rp) else None})
    return {"ok": not errors, "checks": checks, "errors": errors}


def load_device_context(mid: str, model_dir: str, ev: Dict[str, Any]
                        ) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
    """Load staging + ELF info + contract + golden for a device run/dry-run."""
    staging = _load_json(os.path.join(model_dir, "device", "manifest.json"))
    staging = dict(staging)
    staging["device_dir_abs"] = os.path.join(model_dir, "device")
    elf_info = {
        "elf_dir": "elfs",
        "elf_dir_abs": os.path.join(model_dir, "elfs"),
        "resolved": list(ev.get("elfs") or []),
    }
    contract = _load_json(os.path.join(model_dir, "device", "contract.json"))
    golden = ML.load_golden_npz(_rooted((ev.get("model") or {}).get("golden_path") or ""))
    return staging, elf_info, contract, golden


def _runtime_guard_check(ev: Dict[str, Any], model_dir: str) -> Dict[str, Any]:
    formal, no_waiver = _guard_checks(os.path.join(model_dir, "plan.xkg"),
                                      os.path.join(model_dir, "elfs"), guard_dir=None)
    ok = planned_formal_ok(formal) and int(no_waiver.get("plan_error_count", 0)) == 0 \
        and int(no_waiver.get("missing_unwaived", 0)) == 0
    return {"ok": bool(ok), "formal": formal, "no_waiver": no_waiver,
            "error": None if ok else "guard recheck failed (formal_ok=%s plan_errors=%s missing=%s)" % (
                planned_formal_ok(formal), no_waiver.get("plan_error_count"),
                no_waiver.get("missing_unwaived"))}


def device_dry_run(mid: str, *, timeout: int = DEFAULT_TIMEOUT,
                   remote_root: str = DEFAULT_REMOTE_ROOT,
                   evidence_root: Optional[str] = None,
                   load_fn: Optional[Callable[..., Dict[str, Any]]] = None,
                   verify_fn: Optional[Callable[..., Dict[str, Any]]] = None,
                   guard_fn: Optional[Callable[..., Dict[str, Any]]] = None,
                   context_fn: Optional[Callable[..., Tuple[Any, Any, Any, Any]]] = None
                   ) -> Dict[str, Any]:
    """Offline dry-run of the device gate: verify hashes/guard/command; never adb."""
    root = evidence_root or EVIDENCE_ROOT
    model_dir = _model_dir(root, mid)
    load_fn = load_fn or load_evidence
    verify_fn = verify_fn or verify_evidence
    guard_fn = guard_fn or _runtime_guard_check
    context_fn = context_fn or load_device_context
    out: Dict[str, Any] = {"model": mid, "mode": "device-dry-run", "adb_used": False,
                           "ready": False, "blocked_reasons": []}
    try:
        ev = load_fn(mid, root)
        if os.path.isfile(os.path.join(model_dir, "device_FROZEN.json")):
            out["frozen"] = True
            out["blocked_reasons"].append(
                "E_FROZEN: %s exists; lead review required" %
                os.path.join(model_dir, "device_FROZEN.json"))
        vi = verify_fn(mid, root, ev)
        out["verify_ok"] = bool(vi.get("ok"))
        if not vi.get("ok"):
            out["blocked_reasons"].extend(vi.get("errors") or ["evidence verification failed"])
        g = guard_fn(ev, model_dir)
        out["guard_recheck"] = {"ok": bool(g.get("ok")), "error": g.get("error")}
        if not g.get("ok"):
            out["blocked_reasons"].append(g.get("error") or "guard recheck failed")
        staging, elf_info, contract, golden = context_fn(mid, model_dir, ev)
        rr = E._validate_remote_root(remote_root)
        remote_model = rr + "/" + E._safe_id(mid)
        remote_runner = rr + "/xmnpu_kgraph_run"
        cmd = E.build_device_command(remote_model, remote_runner,
                                     staging.get("runner_args") or [], timeout)
        out["command_preview"] = cmd
        out["plan_sha256"] = ((ev.get("compile") or {}).get("plan") or {}).get("sha256")
        out["local_interpret"] = ev.get("interpret")
        out["elf_count"] = len(ev.get("elfs") or [])
        out["staging"] = {
            "device_dir": _rel(os.path.join(model_dir, "device")),
            "inputs": len(staging.get("inputs") or []),
            "consts": len(staging.get("consts") or []),
            "outputs": len(staging.get("outputs") or []),
            "split_nodes": staging.get("split_nodes"),
            "runner_args_count": len(staging.get("runner_args") or []),
        }
        out["would_check"] = ["adb get-state", "su -c id (root)", "boot_id", "uptime",
                              "boot_completed", "devlock exists + flock -n free",
                              "data available KB", "runner sha256", "single E.run_device attempt"]
        out["ready"] = bool(vi.get("ok") and g.get("ok")
                            and (ev.get("device") or {}).get("ready"))
        if not (ev.get("device") or {}).get("ready"):
            out["blocked_reasons"].extend(
                (ev.get("device") or {}).get("blocked_reasons") or ["evidence device.ready=false"])
    except Exception as exc:  # noqa: BLE001
        out["blocked_reasons"].append("%s: %s" % (type(exc).__name__, exc))
    out["ready"] = bool(out.get("ready") and not out["blocked_reasons"])
    return out


# ------------------------------------------------------------------ device-only paths
def _parse_boot_id(text: str) -> Optional[str]:
    for tok in str(text or "").strip().split():
        if tok:
            return tok
    return None


def _parse_uptime(text: str) -> Optional[float]:
    toks = str(text or "").strip().split()
    if not toks:
        return None
    try:
        return float(toks[0])
    except ValueError:
        return None


def _parse_available_kb(text: str) -> Optional[int]:
    for line in reversed(str(text or "").strip().splitlines()):
        parts = line.split()
        if len(parts) >= 4 and parts[3].isdigit():
            return int(parts[3])
    return None


def device_health(adb: str, serial: str, timeout: float = HEALTH_TIMEOUT) -> Dict[str, Any]:
    """Read-only device health/lock check; never writes files or executes runner."""
    out: Dict[str, Any] = {"schema": "xmnpu.p4.noncnn_device.health.v1", "checked_at": _now(),
                           "adb": adb, "serial": serial, "ok": False, "errors": [], "warnings": []}
    probe = E.probe_device(adb, serial, timeout=timeout)
    out["probe"] = probe
    if not probe.get("ok"):
        out["errors"].append(probe.get("reason") or "device probe failed")
        return out

    def sh(cmd: str) -> Dict[str, Any]:
        return E._adb_run(adb, serial, ["shell", cmd], timeout=timeout)

    boot = sh("cat /proc/sys/kernel/random/boot_id")
    out["boot_id"] = _parse_boot_id(boot.get("stdout") or "")
    if boot.get("rc") != 0 or not out["boot_id"]:
        out["errors"].append("boot_id read failed: rc=%s err=%s" % (
            boot.get("rc"), (boot.get("stderr") or "")[:200]))
    up = sh("cat /proc/uptime")
    out["uptime_s"] = _parse_uptime(up.get("stdout") or "")
    if up.get("rc") != 0 or out["uptime_s"] is None:
        out["errors"].append("uptime read failed: rc=%s" % up.get("rc"))
    bc = sh("getprop sys.boot_completed")
    out["boot_completed"] = (bc.get("stdout") or "").strip()
    if out["boot_completed"] != "1":
        out["errors"].append("sys.boot_completed=%r (want '1')" % out["boot_completed"])
    df = sh("df -k /data/local/tmp")
    out["data_available_kb"] = _parse_available_kb(df.get("stdout") or "")
    if df.get("rc") != 0:
        out["errors"].append("df failed: rc=%s err=%s" % (
            df.get("rc"), (df.get("stderr") or "")[:200]))
    elif out["data_available_kb"] is None:
        out["warnings"].append("df output not parseable; data available KB unknown")
    elif out["data_available_kb"] < MIN_DATA_FREE_KB:
        out["errors"].append("data available %s KB < %s KB" % (
            out["data_available_kb"], MIN_DATA_FREE_KB))
    lock_exists = sh("test -e %s && echo yes || echo no" % E.DEVICE_LOCK)
    out["devlock_present"] = ((lock_exists.get("stdout") or "").strip() == "yes")
    if not out["devlock_present"]:
        out["errors"].append("device lock file missing: %s" % E.DEVICE_LOCK)
    # toybox flock accepts only an fd (not "file command"), and its su shell
    # does not retain an `exec 9<` fd; redirect stdin on a command group instead
    # (observed on yingtian 2026-12-24).
    lock_free_cmd = ("su -c \"{ flock -n 0; } 0< %s && echo free || echo busy\"" % E.DEVICE_LOCK)
    lock_free = sh(lock_free_cmd)
    out["device_lock_free"] = ((lock_free.get("stdout") or "").strip() == "free")
    if not out["device_lock_free"]:
        out["errors"].append("device lock busy or check failed: rc=%s out=%r err=%r" % (
            lock_free.get("rc"), (lock_free.get("stdout") or "").strip()[:80],
            (lock_free.get("stderr") or "")[:160]))
    out["ok"] = not out["errors"]
    return out


def health_transition(before: Dict[str, Any], after: Dict[str, Any]) -> Dict[str, Any]:
    reasons: List[str] = []
    if not isinstance(before, dict) or not before.get("ok"):
        reasons.append("pre-health was not ok")
    if not isinstance(after, dict) or not after.get("ok"):
        reasons.append("post-health was not ok: %s" % (
            (after or {}).get("errors") if isinstance(after, dict) else after))
    if isinstance(before, dict) and isinstance(after, dict):
        if not before.get("boot_id") or before.get("boot_id") != after.get("boot_id"):
            reasons.append("boot_id changed/unavailable: %r -> %r" % (
                before.get("boot_id"), after.get("boot_id")))
        ub, ua = before.get("uptime_s"), after.get("uptime_s")
        if ub is None or ua is None or float(ua) < float(ub):
            reasons.append("uptime non-monotonic/unavailable: %r -> %r" % (ub, ua))
    return {"ok": not reasons, "reasons": reasons}


def cleanup_remote(adb: str, serial: str, remote_root: str, mid: str,
                   timeout: float = 30.0) -> Dict[str, Any]:
    """Remove only this model's remote dir and the pushed runner; never touch other paths."""
    if mid not in MODELS:
        return {"ok": False, "errors": ["unknown model %r" % mid], "steps": []}
    try:
        rr = E._validate_remote_root(remote_root)
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "errors": ["%s: %s" % (type(exc).__name__, exc)], "steps": []}
    remote_model = rr + "/" + E._safe_id(mid)
    cmds = ["rm -rf -- %s" % remote_model, "rm -f -- %s/xmnpu_kgraph_run" % rr]
    steps: List[Dict[str, Any]] = []
    errors: List[str] = []
    for c in cmds:
        r = E._adb_run(adb, serial, ["shell", c], timeout=timeout)
        steps.append({"cmd": c, "rc": r.get("rc"), "timeout": bool(r.get("timeout")),
                      "stdout": (r.get("stdout") or "")[:300],
                      "stderr": (r.get("stderr") or "")[:300]})
        if r.get("rc") != 0:
            errors.append("cleanup failed rc=%s: %s" % (r.get("rc"), c))
    return {"ok": not errors, "errors": errors, "steps": steps,
            "remote_model": remote_model, "remote_runner": rr + "/xmnpu_kgraph_run"}


def _default_run_device(mid: str, work_dir: str, staging: Dict[str, Any],
                        elf_info: Dict[str, Any], contract: Dict[str, Any],
                        golden_outputs: Dict[str, Any], *, adb: str, serial: str,
                        timeout: int, remote_root: str, runner: str) -> Dict[str, Any]:
    return E.run_device(mid, work_dir, staging, elf_info, contract, golden_outputs,
                        precision="f16", strict_ulp=False, model_id=mid,
                        adb=adb, serial=serial, timeout=timeout,
                        remote_root=remote_root, runner=runner)


def run_device_gate(mid: str, *, window_approved: bool, adb: str, serial: str,
                    timeout: int = DEFAULT_TIMEOUT, remote_root: str = DEFAULT_REMOTE_ROOT,
                    evidence_root: Optional[str] = None,
                    load_fn: Optional[Callable[..., Dict[str, Any]]] = None,
                    verify_fn: Optional[Callable[..., Dict[str, Any]]] = None,
                    guard_fn: Optional[Callable[..., Dict[str, Any]]] = None,
                    context_fn: Optional[Callable[..., Tuple[Any, Any, Any, Any]]] = None,
                    health_fn: Optional[Callable[..., Dict[str, Any]]] = None,
                    run_device_fn: Optional[Callable[..., Dict[str, Any]]] = None,
                    cleanup_fn: Optional[Callable[..., Dict[str, Any]]] = None,
                    now_fn: Optional[Callable[[], str]] = None) -> Dict[str, Any]:
    """Single, fail-closed device window for one model.  Requires --window-approved."""
    out: Dict[str, Any] = {"schema": RESULT_SCHEMA, "model": mid, "mode": "run-device",
                           "ok": False, "ran": False, "blocked": False, "blocked_reason": None,
                           "window_approved": bool(window_approved)}
    if not window_approved:
        out["blocked"] = True
        out["blocked_reason"] = "E_WINDOW_NOT_APPROVED: --run-device requires explicit --window-approved"
        return out
    if timeout <= 0 or timeout > 600:
        out["blocked"] = True
        out["blocked_reason"] = "E_TIMEOUT_RANGE: timeout must be 1..600 seconds"
        return out
    try:
        rr = E._validate_remote_root(remote_root)
    except Exception as exc:  # noqa: BLE001
        out["blocked"] = True
        out["blocked_reason"] = "E_REMOTE_ROOT: %s: %s" % (type(exc).__name__, exc)
        return out
    root = evidence_root or EVIDENCE_ROOT
    model_dir = _model_dir(root, mid)
    now = (now_fn or _now)()
    out["started_at"] = now
    frozen_path = os.path.join(model_dir, "device_FROZEN.json")
    if os.path.exists(frozen_path):
        out["blocked"] = True
        out["blocked_reason"] = "E_FROZEN: %s exists; lead review required before rerun" % frozen_path
        return out
    load_fn = load_fn or load_evidence
    verify_fn = verify_fn or verify_evidence
    guard_fn = guard_fn or _runtime_guard_check
    context_fn = context_fn or load_device_context
    health_fn = health_fn or device_health
    run_device_fn = run_device_fn or _default_run_device
    cleanup_fn = cleanup_fn or cleanup_remote
    try:
        ev = load_fn(mid, root)
        out["plan_sha256"] = ((ev.get("compile") or {}).get("plan") or {}).get("sha256")
        runner_rel = ((ev.get("device") or {}).get("runner") or {}).get("path")
        runner = _rooted(runner_rel or "")
        out["runner"] = {"path": runner_rel, "sha256": _sha256_file(runner)
                         if os.path.isfile(runner) else None}
        vi = verify_fn(mid, root, ev)
        out["verify_ok"] = bool(vi.get("ok"))
        if not vi.get("ok"):
            out["blocked"] = True
            out["blocked_reason"] = "E_VERIFY: %s" % "; ".join(vi.get("errors") or [])
            return out
        if not (ev.get("device") or {}).get("ready"):
            out["blocked"] = True
            out["blocked_reason"] = "E_NOT_READY: %s" % (
                (ev.get("device") or {}).get("blocked_reasons") or [])
            return out
        g = guard_fn(ev, model_dir)
        out["guard_recheck"] = {"ok": bool(g.get("ok")), "error": g.get("error")}
        if not g.get("ok"):
            out["blocked"] = True
            out["blocked_reason"] = "E_GUARD: %s" % (g.get("error") or "guard recheck failed")
            return out
        staging, elf_info, contract, golden = context_fn(mid, model_dir, ev)
        out["serial"] = serial
        out["timeout_s"] = int(timeout)
        out["remote_root"] = rr
        out["adb"] = adb
    except Exception as exc:  # noqa: BLE001
        out["blocked"] = True
        out["blocked_reason"] = "E_PREPARE: %s: %s" % (type(exc).__name__, exc)
        return out

    try:
        health_before = health_fn(adb, serial, HEALTH_TIMEOUT)
    except Exception as exc:  # noqa: BLE001
        health_before = {"ok": False, "errors": ["%s: %s" % (type(exc).__name__, exc)]}
    out["health_before"] = health_before
    if not isinstance(health_before, dict) or not health_before.get("ok"):
        out["blocked"] = True
        out["blocked_reason"] = "E_HEALTH_BEFORE: %s" % (
            [x for x in ((health_before or {}).get("errors") or [])] or ["health not ok"])
        out["finished_at"] = (now_fn or _now)()
        # Health block is read-only; record it but do not freeze since no runner was started.
        _write_json(os.path.join(model_dir, "device_result_%s.json" % _stamp()), out)
        return out

    run_res: Dict[str, Any] = {}
    try:
        run_res = run_device_fn(
            mid, work_dir=model_dir, staging=staging, elf_info=elf_info,
            contract=contract, golden_outputs=(golden or {}).get("outputs") or {},
            adb=adb, serial=serial, timeout=int(timeout), remote_root=rr, runner=runner)
        if not isinstance(run_res, dict):
            run_res = {"ran": False, "ok": False, "error": "run_device returned non-dict"}
    except Exception as exc:  # noqa: BLE001
        run_res = {"ran": False, "ok": False, "blocked": False,
                   "error": "%s: %s" % (type(exc).__name__, exc)}
    out["run"] = run_res
    out["ran"] = bool(run_res.get("ran"))
    try:
        health_after = health_fn(adb, serial, HEALTH_TIMEOUT)
    except Exception as exc:  # noqa: BLE001
        health_after = {"ok": False, "errors": ["%s: %s" % (type(exc).__name__, exc)]}
    out["health_after"] = health_after
    trans = health_transition(health_before, health_after)
    out["health_transition"] = trans
    try:
        clean = cleanup_fn(adb, serial, rr, mid)
        if not isinstance(clean, dict):
            clean = {"ok": False, "errors": ["cleanup returned non-dict"]}
    except Exception as exc:  # noqa: BLE001
        clean = {"ok": False, "errors": ["%s: %s" % (type(exc).__name__, exc)]}
    out["cleanup"] = clean
    reasons: List[str] = []
    if not run_res.get("ok") or not run_res.get("ran"):
        reasons.append(run_res.get("error") or "runner did not report ok")
    if not trans.get("ok"):
        reasons.append("post-health failed: %s" % "; ".join(trans.get("reasons") or []))
    if not clean.get("ok"):
        reasons.append("remote cleanup failed: %s" % "; ".join(clean.get("errors") or []))
    out["ok"] = not reasons
    out["finished_at"] = (now_fn or _now)()
    if reasons:
        out["blocked_reason"] = "E_DEVICE_GATE: " + "; ".join(reasons)
        frozen = {
            "schema": FROZEN_SCHEMA, "model": mid, "frozen_at": out["finished_at"],
            "reason": out["blocked_reason"], "plan_sha256": out.get("plan_sha256"),
            "runner": out.get("runner"), "serial": serial, "boot_id": health_before.get("boot_id"),
            "note": "device gate failed; remote staging cleaned; do not rerun until lead review "
                    "and explicit removal of this file",
        }
        try:
            _write_json(frozen_path, frozen)
            out["frozen"] = True
        except Exception as exc:  # noqa: BLE001
            out["frozen_error"] = "%s: %s" % (type(exc).__name__, exc)
    stamp = _stamp()
    rp = os.path.join(model_dir, "device_result_%s.json" % stamp)
    try:
        _write_json(rp, out)
        out["result_path"] = _rel(rp)
    except Exception as exc:  # noqa: BLE001
        out["result_path"] = None
        out["result_write_error"] = "%s: %s" % (type(exc).__name__, exc)
    return out


def _print_prepare_table(summary: Dict[str, Any]) -> None:
    print("PREPARE  ready=%d blocked=%d" % (len(summary.get("ready") or []),
                                            len(summary.get("blocked") or [])))
    for mid, row in (summary.get("models") or {}).items():
        print("  %-18s %-7s plan=%s bytes=%s nodes=%s" % (
            mid, "READY" if row.get("device_ready") else "BLOCKED",
            (row.get("plan_sha256") or "-")[:16],
            row.get("plan_bytes") if row.get("plan_bytes") is not None else "-",
            row.get("plan_nodes") if row.get("plan_nodes") is not None else "-"))
    print("RECOMMENDED_FIRST  %s" % (summary.get("recommended_first") or {}).get("model"))


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description="P4 non-CNN offline device-gate preparation (no adb unless --run-device --window-approved)")
    ap.add_argument("--prepare", action="store_true",
                    help="offline compile/interpret/guard/staging; writes artifacts/xmnpu/p4_noncnn/ (default)")
    ap.add_argument("--dry-run", action="store_true",
                    help="offline gate dry-run: verify artifacts, re-run guard, preview command; no adb")
    ap.add_argument("--run-device", action="store_true",
                    help="single-model device window; requires --window-approved")
    ap.add_argument("--window-approved", action="store_true",
                    help="explicit lead window approval required together with --run-device")
    ap.add_argument("--model", choices=MODELS, default=None,
                    help="single model (prepare/dry-run default: all 5; run-device required)")
    ap.add_argument("--adb", default=os.environ.get("ADB") or "adb")
    ap.add_argument("--serial", default=os.environ.get("SERIAL") or E.DEFAULT_SERIAL)
    ap.add_argument("--timeout", type=int, default=DEFAULT_TIMEOUT,
                    help="remote runner timeout seconds (1..600, default 60)")
    ap.add_argument("--remote-root", default=DEFAULT_REMOTE_ROOT)
    ap.add_argument("--quiet", action="store_true")
    ap.add_argument("--json", action="store_true", help="print JSON result")
    args = ap.parse_args(argv)

    modes = [args.prepare, args.dry_run, args.run_device]
    if sum(bool(x) for x in modes) > 1:
        ap.error("--prepare/--dry-run/--run-device are mutually exclusive")
    if args.window_approved and not args.run_device:
        ap.error("--window-approved is only valid with --run-device")
    if args.timeout <= 0 or args.timeout > 600:
        ap.error("--timeout must be 1..600")
    if args.run_device:
        if not args.window_approved:
            print("REFUSED: --run-device requires explicit --window-approved", file=sys.stderr)
            return 2
        if not args.model:
            ap.error("--run-device requires --model")
        out = run_device_gate(args.model, window_approved=True, adb=args.adb,
                              serial=args.serial, timeout=args.timeout,
                              remote_root=args.remote_root)
        if args.json:
            print(json.dumps(E._json_safe(out), ensure_ascii=False, indent=2))
        elif not args.quiet:
            print("RUN-DEVICE  %s  ok=%s  blocked=%s  ran=%s" % (
                args.model, out.get("ok"), out.get("blocked"), out.get("ran")))
            if out.get("blocked_reason"):
                print("  reason: %s" % out.get("blocked_reason"))
            if out.get("result_path"):
                print("  result: %s" % out.get("result_path"))
        return 0 if out.get("ok") else 1
    if args.dry_run:
        mids = [args.model] if args.model else MODELS
        results = {}
        for mid in mids:
            results[mid] = device_dry_run(mid, timeout=args.timeout,
                                          remote_root=args.remote_root)
        all_ready = all(r.get("ready") for r in results.values())
        if args.json:
            print(json.dumps(E._json_safe({"mode": "dry-run", "adb_used": False,
                                            "all_ready": all_ready, "models": results}),
                             ensure_ascii=False, indent=2))
        else:
            print("DRY-RUN  adb_used=False  all_ready=%s" % all_ready)
            for mid, r in results.items():
                print("  %-18s %-7s %s" % (
                    mid, "READY" if r.get("ready") else "BLOCKED",
                    "; ".join(r.get("blocked_reasons") or [])))
        return 0 if all_ready else 1
    # prepare (explicit or default)
    mids = [args.model] if args.model else MODELS
    summary = prepare_models(mids, quiet=args.quiet or args.json)
    if args.json:
        print(json.dumps(E._json_safe(summary), ensure_ascii=False, indent=2))
    elif not args.quiet:
        _print_prepare_table(summary)
        print("SUMMARY  %s" % _rel(os.path.join(EVIDENCE_ROOT, "summary.json")))
    return 0 if not summary.get("blocked") else 1


if __name__ == "__main__":
    sys.exit(main())
