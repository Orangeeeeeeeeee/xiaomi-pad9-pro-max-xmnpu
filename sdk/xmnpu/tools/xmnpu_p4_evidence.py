#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""xmnpu_p4_evidence.py — P4 证据矩阵 / 门禁摘要工具（只读，可复现）。

目的（门槛导向，不是新算子）：
  * 只读分析仓库现有证据（models/models.json 注册表 + models/reports/* 报告），
    产出可复现的 P4 证据矩阵与门禁摘要，供 v1.0 验收核对，避免手工文档计数/口径漂移。
  * 不修改任何门禁/阈值/验收口径/证据文件；不触设备/adb/su/NPU；不编造、不推断缺失值
    （缺失一律记为 None / missing，并列入缺口清单）。

输出：
  * JSON（--json PATH）与 Markdown（--md PATH）；默认向 stdout 打印摘要。
  * --generated-at ISO 可固定时间戳（测试用，保证输出逐字节稳定）。
  * --as-of STR 覆盖 as-of 标识（默认 best-effort 读取 git HEAD，失败为 None）。

退出码：
  0  分析完成（缺口/缺失文件是数据结论，不是错误）
  2  致命错误（repo root / models.json 缺失或不可解析）
  1  参数错误

口径（与 models/models.json device_pass_counts / notes 一致，本工具只读复核不改动）：
  * 真实模型真机通过 = 15 f16（atol/rtol 门禁）+ 2 int8（bitwise_exact，diff=0）= 17；
  * 5 个合成非 CNN 走独立 f16 atol=rtol=0.02 真机门禁，单列、不计入 17；
  * tinyyolov3 为 v1 非目标 local fail；注册表 device_pass 合计 22 = 17 + 5。
  * atol/rtol 通过 ≠ 严格 ULP（≤2 ULP on |ref|>=1e-3）达标；strict_ulp_required 全为 false。
  * 不同时间/不同模型集合/不同来源报告目录的性能快照不可直接比较。
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import subprocess
import sys
from typing import Any, Dict, List, Optional, Tuple

TOOLS_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_ROOT = os.path.dirname(TOOLS_DIR)

SCHEMA = "xmnpu.p4_evidence_matrix.v1"

CLASS_REAL_F16 = "real_f16"
CLASS_REAL_INT8 = "real_int8"
CLASS_SYNTHETIC_NONCNN = "synthetic_noncnn"
CLASS_LOCAL_FAIL = "local_fail_non_goal"
CLASS_UNCLASSIFIED = "unclassified"

# 性能快照中需要提取的聚合字段（plan/node/buf 总量 + 各时钟域）。
BENCH_STAT_FIELDS = [
    "plan_bytes", "plan_node_count", "buffer_count", "buffer_bytes_sum",
    "compile_ms", "local_interpret_ms", "instantiate_ms_sum", "sync_ms_sum",
    "graph_launch_avg_ms", "graph_core_ms", "run_step_elapsed_s",
    "all_steps_elapsed_s", "push_steps_elapsed_s",
]


# ---------------------------------------------------------------------------
# 基础读取
# ---------------------------------------------------------------------------

def _load_json(path: str) -> Tuple[Any, Optional[str]]:
    """读取 JSON；返回 (data, error)。error 为 None 表示成功。"""
    try:
        with open(path, encoding="utf-8") as fh:
            return json.load(fh), None
    except FileNotFoundError:
        return None, "file_not_found"
    except json.JSONDecodeError as exc:
        return None, "json_decode_error: %s" % exc
    except OSError as exc:
        return None, "os_error: %s" % exc


def _rel(repo_root: str, path: Optional[str]) -> Optional[str]:
    """把 models.json 中的仓库相对路径解析为绝对路径（只读，不要求存在）。"""
    if not path:
        return None
    if os.path.isabs(path):
        return path
    return os.path.normpath(os.path.join(repo_root, path))


def _git_head(repo_root: str) -> Optional[str]:
    """best-effort 读取 git HEAD 短哈希；失败返回 None（不推断）。"""
    try:
        out = subprocess.run(
            ["git", "-C", repo_root, "rev-parse", "--short=7", "HEAD"],
            capture_output=True, text=True, timeout=10,
        )
        if out.returncode == 0:
            return out.stdout.strip() or None
    except Exception:  # noqa: BLE001
        pass
    return None


# ---------------------------------------------------------------------------
# 模型分类与逐模型矩阵
# ---------------------------------------------------------------------------

def classify_model(entry: Dict[str, Any]) -> str:
    """按 models.json 中该模型的 e2e/tolerance 字段分类（只读判定，不改动）。

    规则（与 device_pass_counts 口径一致）：
      * e2e.authority == "p4_noncnn_device_evidence"        -> 合成非 CNN（独立门禁）
      * tolerance.basis == "bitwise_exact"（或 e2e.precision == "exact"）-> 真实 int8
      * e2e.status == "fail" 或 e2e.mode == "local"          -> 非目标 local fail
      * 其余（authority == "final_e2e_report"，basis == "atol_rtol"）-> 真实 f16
      * e2e 缺失/字段不足                                     -> unclassified（记缺口）
    """
    e = entry.get("e2e")
    if not isinstance(e, dict):
        return CLASS_UNCLASSIFIED
    tol = e.get("tolerance")
    if not isinstance(tol, dict):
        tol = entry.get("tolerance") if isinstance(entry.get("tolerance"), dict) else {}
    if e.get("authority") == "p4_noncnn_device_evidence":
        return CLASS_SYNTHETIC_NONCNN
    if tol.get("basis") == "bitwise_exact" or e.get("precision") == "exact":
        return CLASS_REAL_INT8
    if e.get("status") == "fail" or e.get("mode") == "local":
        return CLASS_LOCAL_FAIL
    if e.get("authority") == "final_e2e_report" and tol.get("basis") == "atol_rtol":
        return CLASS_REAL_F16
    return CLASS_UNCLASSIFIED


def _device_pass(e: Dict[str, Any]) -> bool:
    return bool(e.get("status") == "pass" and e.get("mode") == "device")


def _cross_check_evidence(cls: str, e: Dict[str, Any], repo_root: str,
                          missing: List[Dict[str, str]]) -> Dict[str, Any]:
    """按类别读取被引用的证据文件并复核 max_abs/diff（只读）。

    只报告文件中实际存在的字段；文件缺失/解析失败/数值不一致都如实记录，
    不编造、不推断。返回 evidence_check 结构。
    """
    result: Dict[str, Any] = {"status": "not_checked", "details": {}}
    if cls == CLASS_REAL_F16:
        path = _rel(repo_root, e.get("report"))
    elif cls == CLASS_REAL_INT8:
        path = _rel(repo_root, e.get("report"))
    elif cls == CLASS_SYNTHETIC_NONCNN:
        path = _rel(repo_root, e.get("device_result"))
    else:
        return result
    if not path:
        result["status"] = "no_evidence_path"
        return result
    data, err = _load_json(path)
    if err is not None:
        result["status"] = err if err == "file_not_found" else "parse_error"
        if err == "file_not_found":
            missing.append({"path": path, "referenced_by": e.get("report") or e.get("device_result"),
                            "reason": "evidence_file_missing"})
        else:
            result["details"]["error"] = err
        return result

    if cls == CLASS_REAL_F16:
        dev = (data.get("checks") or {}).get("device") if isinstance(data.get("checks"), dict) else None
        if not isinstance(dev, dict):
            result["status"] = "fields_missing"
            return result
        result["details"] = {
            "file_max_abs": dev.get("max_abs"),
            "file_max_ulp": dev.get("max_ulp"),
            "file_fail_count": dev.get("fail_count"),
            "file_ok": dev.get("ok"),
        }
        manifest_max_abs = e.get("device_max_abs")
        file_max_abs = dev.get("max_abs")
        if manifest_max_abs is not None and file_max_abs is not None and manifest_max_abs != file_max_abs:
            result["status"] = "mismatch"
            result["details"]["mismatch"] = "models.json e2e.device_max_abs != evidence checks.device.max_abs"
        else:
            result["status"] = "ok"
    elif cls == CLASS_REAL_INT8:
        cmp = data.get("compare") if isinstance(data.get("compare"), dict) else None
        if not isinstance(cmp, dict):
            result["status"] = "fields_missing"
            return result
        result["details"] = {
            "file_max_abs": cmp.get("max_abs"),
            "file_diff_count": cmp.get("diff_count"),
            "file_match": cmp.get("match"),
            "file_ok": data.get("ok"),
        }
        manifest_max_abs = e.get("device_max_abs")
        file_max_abs = cmp.get("max_abs")
        if manifest_max_abs is not None and file_max_abs is not None and manifest_max_abs != file_max_abs:
            result["status"] = "mismatch"
            result["details"]["mismatch"] = "models.json e2e.device_max_abs != evidence compare.max_abs"
        else:
            result["status"] = "ok"
    else:  # CLASS_SYNTHETIC_NONCNN
        run = data.get("run") if isinstance(data.get("run"), dict) else {}
        cmp = run.get("compare") if isinstance(run.get("compare"), dict) else None
        if not isinstance(cmp, dict):
            result["status"] = "fields_missing"
            return result
        result["details"] = {
            "file_max_abs": cmp.get("max_abs"),
            "file_fail_count": cmp.get("fail_count"),
            "file_ok": data.get("ok"),
        }
        manifest_max_abs = e.get("device_max_abs")
        file_max_abs = cmp.get("max_abs")
        if manifest_max_abs is not None and file_max_abs is not None and manifest_max_abs != file_max_abs:
            result["status"] = "mismatch"
            result["details"]["mismatch"] = "models.json e2e.device_max_abs != device_result run.compare.max_abs"
        else:
            result["status"] = "ok"
    return result


def build_model_rows(manifest: Dict[str, Any], repo_root: str,
                     missing: List[Dict[str, str]]) -> List[Dict[str, Any]]:
    """逐模型矩阵行：name/dtype/class/status/证据路径/max_abs 或 diff/容差/是否带 max_ulp。"""
    rows: List[Dict[str, Any]] = []
    models = manifest.get("models") or {}
    for mid in sorted(models.keys()):
        entry = models[mid]
        cls = classify_model(entry)
        e = entry.get("e2e") if isinstance(entry.get("e2e"), dict) else {}
        tol = e.get("tolerance") if isinstance(e.get("tolerance"), dict) else {}
        if not tol:
            tol = entry.get("tolerance") if isinstance(entry.get("tolerance"), dict) else {}
        evidence_paths: Dict[str, Any] = {}
        for key in ("report", "evidence", "device_result", "evidence_dir"):
            p = e.get(key)
            if p:
                ap = _rel(repo_root, p)
                evidence_paths[key] = {"path": p, "exists": os.path.exists(ap) if ap else False}
        # diff：int8 用 compare.diff_count（来自证据文件），其余用 device_fail_count。
        diff_count = e.get("device_fail_count")
        check = _cross_check_evidence(cls, e, repo_root, missing)
        if cls == CLASS_REAL_INT8 and isinstance(check.get("details"), dict):
            fc = check["details"].get("file_diff_count")
            if fc is not None:
                diff_count = fc
        rows.append({
            "id": mid,
            "class": cls,
            "dtype": e.get("precision") or tol.get("precision"),
            "suite": entry.get("suite"),
            "status": e.get("status"),
            "mode": e.get("mode"),
            "device_pass": _device_pass(e) if e else False,
            "evidence": evidence_paths,
            "max_abs": e.get("device_max_abs"),
            "diff_count": diff_count,
            "tolerance": {
                "gate": tol.get("gate"),
                "basis": tol.get("basis"),
                "atol": tol.get("atol"),
                "rtol": tol.get("rtol"),
                "strict_ulp_required": tol.get("strict_ulp_required"),
            },
            "has_max_ulp": e.get("device_max_ulp") is not None,
            "device_max_ulp": e.get("device_max_ulp"),
            "evidence_check": check,
        })
    return rows


# ---------------------------------------------------------------------------
# 历史不一致标记（int8 dry_run/fail 历史快照 vs 当前 bitwise 证据）
# ---------------------------------------------------------------------------

def build_history_flags(manifest: Dict[str, Any], repo_root: str,
                        rows: List[Dict[str, Any]],
                        missing: List[Dict[str, str]]) -> List[Dict[str, Any]]:
    """对每个真实 int8 模型，收集历史快照与当前证据，标记历史/当前口径关系。

    历史快照（m1_*_history_*.json、m1_<id>.json dry_run、models.json e2e_history_*）
    与当前权威证据（e2e.report -> int8_*_result.json, compare.diff_count=0）并存时，
    标记为“历史快照已被逐位一致证据取代”——历史文件保留、不改，且不得当作当前状态。
    """
    flags: List[Dict[str, Any]] = []
    reports_dir = os.path.join(repo_root, "models", "reports")
    for row in rows:
        if row["class"] != CLASS_REAL_INT8:
            continue
        mid = row["id"]
        entry = (manifest.get("models") or {}).get(mid) or {}
        e = entry.get("e2e") if isinstance(entry.get("e2e"), dict) else {}
        snapshots: List[Dict[str, Any]] = []
        # 1) models/reports 下该模型的 history 文件
        for p in sorted(glob.glob(os.path.join(reports_dir, "m1_%s*history*.json" % mid))):
            d, err = _load_json(p)
            if err is not None:
                missing.append({"path": p, "reason": "history_file_unreadable"})
                continue
            snapshots.append({
                "path": os.path.relpath(p, repo_root),
                "source": "report_file",
                "mode": d.get("mode"), "status": d.get("status"),
                "generated_at": d.get("generated_at"),
            })
        # 1b) models.json e2e_report 字段引用的 m1 快照（如 dry_run/fail 历史报告）
        e2e_report_ref = entry.get("e2e_report")
        if isinstance(e2e_report_ref, str) and e2e_report_ref:
            er_path = _rel(repo_root, e2e_report_ref)
            if er_path and os.path.exists(er_path):
                d, err = _load_json(er_path)
                if err is not None:
                    missing.append({"path": er_path, "reason": "e2e_report_file_unreadable"})
                else:
                    snapshots.append({
                        "path": os.path.relpath(er_path, repo_root),
                        "source": "e2e_report_file",
                        "mode": d.get("mode"), "status": d.get("status"),
                        "generated_at": d.get("generated_at"),
                    })
            else:
                missing.append({"path": e2e_report_ref, "reason": "e2e_report_file_not_found",
                                "referenced_by": "models.json e2e_report"})
        # 2) models.json 中保存的 e2e_history_* 快照
        for key in sorted(k for k in entry.keys() if k.startswith("e2e_history")):
            h = entry.get(key)
            if isinstance(h, dict):
                snapshots.append({
                    "path": "models/models.json#%s" % key,
                    "source": "models_json_history",
                    "mode": h.get("mode"), "status": h.get("status"),
                    "generated_at": h.get("report_generated_at") or h.get("generated_at"),
                })
        # 3) 当前权威证据（e2e.report）
        cur_path = _rel(repo_root, e.get("report"))
        current: Dict[str, Any] = {"path": e.get("report"), "exists": bool(cur_path and os.path.exists(cur_path))}
        bitwise_ok = False
        if cur_path and os.path.exists(cur_path):
            d, err = _load_json(cur_path)
            if err is None:
                cmp = d.get("compare") if isinstance(d.get("compare"), dict) else {}
                current["ok"] = d.get("ok")
                current["timestamp"] = d.get("timestamp") or d.get("generated_at")
                current["compare"] = {
                    "max_abs": cmp.get("max_abs"),
                    "diff_count": cmp.get("diff_count"),
                    "match": cmp.get("match"),
                }
                bitwise_ok = bool(d.get("ok") is True and cmp.get("max_abs") == 0.0
                                  and cmp.get("diff_count") == 0)
            else:
                current["error"] = err
        else:
            missing.append({"path": e.get("report"), "referenced_by": "models.json e2e.report",
                            "reason": "int8_current_evidence_missing"})
        hist_fail = any(s.get("status") == "fail" for s in snapshots)
        hist_dry_run = any(s.get("mode") == "dry_run" for s in snapshots)
        if hist_fail and bitwise_ok:
            flag = "historical_fail_superseded_by_bitwise_exact"
            note = ("存在历史 fail/dry_run 快照（%s），但当前权威证据为逐位一致真机通过"
                    "（compare.max_abs=0.0, diff_count=0）。历史快照按原样保留，"
                    "不得当作当前状态，也不与当前门禁冲突。"
                    % ("dry_run" if hist_dry_run else "fail"))
        elif bitwise_ok:
            flag = "current_evidence_bitwise_exact_no_history"
            note = "当前证据逐位一致（diff=0），未发现历史 fail 快照。"
        elif hist_fail:
            flag = "historical_fail_current_not_bitwise_exact"
            note = "存在历史 fail 快照，且当前证据未达逐位一致（diff!=0 或缺失）；以真实文件为准，不推断。"
        else:
            flag = "no_history_and_current_not_bitwise_exact"
            note = "未发现历史快照，当前证据亦未达逐位一致；以真实文件为准，不推断。"
        flags.append({
            "id": mid,
            "historical_snapshots": snapshots,
            "current_evidence": current,
            "flag": flag,
            "note": note,
        })
    return flags


# ---------------------------------------------------------------------------
# 性能快照 provenance 与可比性
# ---------------------------------------------------------------------------

def _bench_provenance(path: str, repo_root: str) -> Dict[str, Any]:
    d, err = _load_json(path)
    if err is not None:
        return {"path": os.path.relpath(path, repo_root), "error": err}
    stats = (d.get("summary") or {}).get("stats") or {}
    totals = {}
    for field in BENCH_STAT_FIELDS:
        v = stats.get(field)
        if isinstance(v, dict):
            totals[field] = {k: v.get(k) for k in ("count", "sum", "median", "max") if k in v}
    models = d.get("models") or []
    return {
        "path": os.path.relpath(path, repo_root),
        "schema": d.get("schema"),
        "tool": d.get("tool"),
        "kind": d.get("kind"),
        "device_access": d.get("device_access"),
        "generated_at": d.get("generated_at"),
        "reports_dir": d.get("reports_dir"),
        "models_requested": (d.get("summary") or {}).get("models_requested"),
        "model_ids": sorted(m.get("id") for m in models if isinstance(m, dict) and m.get("id")),
        "models_loaded": (d.get("summary") or {}).get("models_loaded"),
        "models_ok": (d.get("summary") or {}).get("models_ok"),
        "status_counts": (d.get("summary") or {}).get("status_counts"),
        "totals": totals,
    }


def collect_bench_snapshots(reports_dir: str, repo_root: str,
                            missing: List[Dict[str, str]]) -> List[Dict[str, Any]]:
    benches = []
    patterns = ["p4_bench*.json", "p4_device_bench*.json"]
    seen = set()
    for pat in patterns:
        for p in sorted(glob.glob(os.path.join(reports_dir, pat))):
            if p in seen:
                continue
            seen.add(p)
            prov = _bench_provenance(p, repo_root)
            if prov.get("error"):
                missing.append({"path": p, "reason": "bench_snapshot_unreadable"})
            benches.append(prov)
    return benches


def collect_device_run_records(reports_dir: str, repo_root: str) -> List[Dict[str, Any]]:
    """p4_device_2*.json 真机队列运行记录（run 级 provenance，非 bench 聚合）。"""
    records = []
    for p in sorted(glob.glob(os.path.join(reports_dir, "p4_device_2*.json"))):
        d, err = _load_json(p)
        if err is not None:
            continue
        summary = d.get("summary") or {}
        records.append({
            "path": os.path.relpath(p, repo_root),
            "schema": d.get("schema"),
            "run_ts": d.get("run_ts"),
            "generated_at": d.get("generated_at"),
            "status": d.get("status"),
            "ok": d.get("ok"),
            "planned_models": summary.get("planned_models"),
            "attempted_models": summary.get("attempted_models"),
            "passed_models": summary.get("passed_models"),
            "failed_ids": summary.get("failed_ids"),
            "bench_path": d.get("bench_path"),
        })
    return records


def build_comparability(benches: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """两两判定 bench 快照是否可直接比较。

    仅当 generated_at、模型集合、reports_dir（来源报告目录）、schema 全部一致时
    才判为可比；否则列出具体原因（不同时间/不同模型集合/不同来源 => 不同测量 run）。
    """
    verdicts = []
    ok_benches = [b for b in benches if not b.get("error")]
    for i in range(len(ok_benches)):
        for j in range(i + 1, len(ok_benches)):
            a, b = ok_benches[i], ok_benches[j]
            reasons = []
            if a.get("generated_at") != b.get("generated_at"):
                reasons.append("generated_at differs (%s vs %s)" % (a.get("generated_at"), b.get("generated_at")))
            if a.get("model_ids") != b.get("model_ids"):
                reasons.append("model set differs")
            if a.get("reports_dir") != b.get("reports_dir"):
                reasons.append("source reports_dir differs (%s vs %s)" % (a.get("reports_dir"), b.get("reports_dir")))
            if a.get("schema") != b.get("schema"):
                reasons.append("schema differs")
            verdicts.append({
                "a": a.get("path"), "b": b.get("path"),
                "comparable": not reasons,
                "reasons": reasons,
            })
    return verdicts


def collect_ort_baseline(reports_dir: str, repo_root: str,
                         missing: List[Dict[str, str]]) -> Dict[str, Any]:
    p = os.path.join(reports_dir, "ort_cpu_baseline.json")
    if not os.path.exists(p):
        missing.append({"path": p, "reason": "ort_baseline_missing"})
        return {"path": "models/reports/ort_cpu_baseline.json", "exists": False}
    d, err = _load_json(p)
    if err is not None:
        missing.append({"path": p, "reason": "ort_baseline_unreadable"})
        return {"path": "models/reports/ort_cpu_baseline.json", "exists": True, "error": err}
    ort = d.get("ort") or {}
    return {
        "path": "models/reports/ort_cpu_baseline.json",
        "exists": True,
        "generated_at": d.get("generated_at"),
        "run_mode": d.get("run_mode"),
        "ort_version": ort.get("version"),
        "execution_provider": ort.get("execution_provider"),
        "providers_used": ort.get("providers_used"),
        "available_providers": ort.get("available_providers"),
        "selected_models": d.get("selected_models"),
        "limits": d.get("limits"),
    }


# ---------------------------------------------------------------------------
# 缺口（缺失数据）——只标记，不编造
# ---------------------------------------------------------------------------

def build_gaps(rows: List[Dict[str, Any]], benches: List[Dict[str, Any]],
               ort: Dict[str, Any], repo_root: str) -> List[Dict[str, Any]]:
    gaps: List[Dict[str, Any]] = []
    # 1) 严格 ULP 覆盖
    strict_true = [r["id"] for r in rows if (r["tolerance"].get("strict_ulp_required")) is True]
    if not strict_true:
        gaps.append({
            "id": "strict_ulp_coverage",
            "status": "gap",
            "detail": ("所有模型 strict_ulp_required=false：f16 门禁为 atol/rtol，int8 门禁为 bitwise_exact；"
                       "严格 ULP（<=2 ULP on |ref|>=1e-3）仅为诊断指标，未宣称达标"
                       "（见 notes/xmnpu-p4-ulp-audit.md）。atol 通过不得写成严格 ULP 达标。"),
            "checked": "models.json 各模型 e2e/tolerance.strict_ulp_required",
        })
    # 2) 同精度整模型设备 A/B
    ab_found = []
    for b in benches:
        if b.get("error"):
            continue
        blob = json.dumps(b.get("totals") or {}, ensure_ascii=False).lower()
        if "ab" in blob or "baseline" in blob or "speedup" in blob:
            ab_found.append(b.get("path"))
    if not ab_found:
        gaps.append({
            "id": "same_precision_device_ab",
            "status": "gap",
            "detail": ("现有性能快照均为 base 测量基线，无同精度整模型设备 A/B（优化 vs 基线）对比；"
                       "不得把 bench 数字当作优化收益结论（见 notes/xmnpu-p4-bench.md 局限）。"),
            "checked": "p4_bench*/p4_device_bench* 快照字段",
        })
    # 3) ORT GPU / xnnl 基线
    providers = ort.get("providers_used") or []
    if ort.get("exists") and not any("GPU" in str(p).upper() for p in providers):
        gaps.append({
            "id": "ort_gpu_baseline",
            "status": "gap",
            "detail": ("ORT 基线仅 CPUExecutionProvider（providers_used=%s）；无 ORT GPU 基线，"
                       "不可与 NPU 数字直接相除算加速比。" % providers),
            "checked": "models/reports/ort_cpu_baseline.json ort.providers_used",
        })
    xnnl_hits = glob.glob(os.path.join(repo_root, "models", "reports", "*xnnl*bench*.json"))
    if not xnnl_hits:
        gaps.append({
            "id": "xnnl_baseline",
            "status": "gap",
            "detail": "models/reports 下无 xnnl 基线报告；xnnl 路径性能未入矩阵。",
            "checked": "models/reports/*xnnl*bench*.json",
        })
    return gaps


# ---------------------------------------------------------------------------
# 计数复核（declared vs recomputed）
# ---------------------------------------------------------------------------

def build_counts(manifest: Dict[str, Any], rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    declared = manifest.get("device_pass_counts") or {}
    by_class: Dict[str, int] = {}
    pass_by_class: Dict[str, int] = {}
    for r in rows:
        by_class[r["class"]] = by_class.get(r["class"], 0) + 1
        if r["device_pass"]:
            pass_by_class[r["class"]] = pass_by_class.get(r["class"], 0) + 1
    real_f16_pass = pass_by_class.get(CLASS_REAL_F16, 0)
    real_int8_pass = pass_by_class.get(CLASS_REAL_INT8, 0)
    synthetic_pass = pass_by_class.get(CLASS_SYNTHETIC_NONCNN, 0)
    local_fail = by_class.get(CLASS_LOCAL_FAIL, 0)
    unclassified = by_class.get(CLASS_UNCLASSIFIED, 0)
    recomputed = {
        "registry_model_count": len(rows),
        "real_f16_device_pass": real_f16_pass,
        "real_int8_device_pass": real_int8_pass,
        "real_model_device_pass": real_f16_pass + real_int8_pass,
        "synthetic_noncnn_device_pass": synthetic_pass,
        "local_fail_non_goal": local_fail,
        "unclassified": unclassified,
        "total_device_pass": real_f16_pass + real_int8_pass + synthetic_pass,
    }
    mismatches = []
    declared_map = {
        "registry_model_count": declared.get("registry_model_count"),
        "real_f16_v1_targets": declared.get("real_f16_v1_targets"),
        "real_int8_whole_graph": declared.get("real_int8_whole_graph"),
        "real_model_device_pass": declared.get("real_model_device_pass"),
        "synthetic_noncnn_separate_gate": declared.get("synthetic_noncnn_separate_gate"),
        "non_goal_local_fail": declared.get("non_goal_local_fail"),
        "total_device_pass": declared.get("total_device_pass"),
    }
    recomputed_map = {
        "registry_model_count": recomputed["registry_model_count"],
        "real_f16_v1_targets": real_f16_pass,
        "real_int8_whole_graph": real_int8_pass,
        "real_model_device_pass": recomputed["real_model_device_pass"],
        "synthetic_noncnn_separate_gate": synthetic_pass,
        "non_goal_local_fail": local_fail,
        "total_device_pass": recomputed["total_device_pass"],
    }
    for k, dv in declared_map.items():
        rv = recomputed_map.get(k)
        if dv is not None and rv is not None and dv != rv:
            mismatches.append({"field": k, "declared": dv, "recomputed": rv})
    e2e_summary = manifest.get("e2e_summary") or {}
    v1_targets = e2e_summary.get("v1_f16_targets") or {}
    if v1_targets.get("device_pass_count") is not None and v1_targets["device_pass_count"] != real_f16_pass:
        mismatches.append({"field": "e2e_summary.v1_f16_targets.device_pass_count",
                           "declared": v1_targets["device_pass_count"], "recomputed": real_f16_pass})
    sc = e2e_summary.get("status_counts") or {}
    if sc.get("device_pass") is not None and sc["device_pass"] != recomputed["total_device_pass"]:
        mismatches.append({"field": "e2e_summary.status_counts.device_pass",
                           "declared": sc["device_pass"], "recomputed": recomputed["total_device_pass"]})
    return {
        "declared": declared,
        "declared_normalized": declared_map,
        "recomputed": recomputed,
        "recomputed_normalized": recomputed_map,
        "consistent_with_declared": not mismatches,
        "mismatches": mismatches,
        "e2e_summary_status_counts": sc,
        "v1_f16_targets": {k: v1_targets.get(k) for k in ("target_count", "device_pass_count", "all_pass")},
    }


# ---------------------------------------------------------------------------
# 总装
# ---------------------------------------------------------------------------

def analyze(repo_root: str, generated_at: Optional[str] = None,
            as_of: Optional[str] = None) -> Dict[str, Any]:
    """对 repo_root 做只读分析，返回完整结果 dict（不写任何文件）。"""
    repo_root = os.path.abspath(repo_root)
    manifest_path = os.path.join(repo_root, "models", "models.json")
    manifest, err = _load_json(manifest_path)
    if err is not None:
        raise RuntimeError("cannot load %s: %s" % (manifest_path, err))
    if not isinstance(manifest, dict) or not isinstance(manifest.get("models"), dict):
        raise RuntimeError("models.json 缺少 models 注册表或格式不符")
    reports_dir = os.path.join(repo_root, "models", "reports")
    missing: List[Dict[str, str]] = []
    rows = build_model_rows(manifest, repo_root, missing)
    history_flags = build_history_flags(manifest, repo_root, rows, missing)
    benches = collect_bench_snapshots(reports_dir, repo_root, missing)
    run_records = collect_device_run_records(reports_dir, repo_root)
    comparability = build_comparability(benches)
    ort = collect_ort_baseline(reports_dir, repo_root, missing)
    gaps = build_gaps(rows, benches, ort, repo_root)
    counts = build_counts(manifest, rows)
    if not os.path.isdir(reports_dir):
        missing.append({"path": reports_dir, "reason": "reports_dir_missing"})
    result = {
        "schema": SCHEMA,
        "tool": "tools/xmnpu_p4_evidence.py",
        "read_only": True,
        "generated_at": generated_at,
        "as_of": {
            "commit": as_of if as_of is not None else _git_head(repo_root),
            "models_json_generated_at": manifest.get("generated_at"),
            "e2e_updated_at": manifest.get("e2e_updated_at"),
            "device_pass_counts_as_of": (manifest.get("device_pass_counts") or {}).get("as_of"),
        },
        "repo_root": repo_root,
        "scope_note": ("只读复核仓库现有证据；不修改任何门禁/阈值/验收口径/证据；不宣告任何新 PASS；"
                       "atol/rtol 通过 != 严格 ULP 达标；不同 run/模型集合的性能数字不可混用。"),
        "counts": counts,
        "models": rows,
        "history_flags": history_flags,
        "performance_snapshots": {
            "bench_snapshots": benches,
            "device_run_records": run_records,
            "comparability": comparability,
            "comparability_note": ("不同 generated_at / 不同模型集合 / 不同来源报告目录的快照属于不同测量 run，"
                                   "不可直接比较或混用数字（例：p4_bench 12-21 聚合主仓报告，"
                                   "p4_device_bench_20261222_100852 聚合 12-22 设备队列 /tmp 报告）。"),
        },
        "ort_baseline": ort,
        "gaps": gaps,
        "missing_files": missing,
    }
    return result


# ---------------------------------------------------------------------------
# Markdown 渲染
# ---------------------------------------------------------------------------

def _fmt_num(v: Any) -> str:
    if v is None:
        return "—"
    if isinstance(v, float):
        return ("%.6g" % v)
    return str(v)


def render_markdown(result: Dict[str, Any]) -> str:
    lines: List[str] = []
    a = result["as_of"]
    lines.append("# P4 证据矩阵 / 门禁摘要（只读工具输出）")
    lines.append("")
    lines.append("> 由 `tools/xmnpu_p4_evidence.py` 生成；只读分析仓库现有证据，"
                 "不修改任何门禁/阈值/验收口径/证据，不宣告任何新 PASS。")
    lines.append("")
    lines.append("- as-of commit: `%s`" % (a["commit"] or "（未检测到 git HEAD）"))
    lines.append("- generated_at: `%s`" % (result["generated_at"] or "（未固定）"))
    lines.append("- models.json generated_at: `%s`；e2e_updated_at: `%s`；device_pass_counts.as_of: `%s`"
                 % (a["models_json_generated_at"], a["e2e_updated_at"], a["device_pass_counts_as_of"]))
    lines.append("- 口径：真实模型真机通过 = 15 f16（atol/rtol）+ 2 int8（bitwise_exact，diff=0）= 17；"
                 "5 合成非 CNN 独立门禁单列；tinyyolov3 非目标 local fail；device_pass 合计 22 = 17 + 5。")
    lines.append("")
    # 1 计数
    c = result["counts"]
    lines.append("## 1. 计数（declared vs recomputed）")
    lines.append("")
    lines.append("| 字段 | declared | recomputed |")
    lines.append("|---|---|---|")
    for k, dv in c["declared_normalized"].items():
        lines.append("| %s | %s | %s |" % (k, _fmt_num(dv), _fmt_num(c["recomputed_normalized"].get(k))))
    lines.append("")
    lines.append("**一致性判定：%s**%s" % (
        "declared 与 recomputed 一致" if c["consistent_with_declared"] else "存在不一致",
        "" if c["consistent_with_declared"] else "；mismatches: %s" % json.dumps(c["mismatches"], ensure_ascii=False)))
    lines.append("")
    lines.append("e2e_summary.status_counts: `%s`；v1_f16_targets: `%s`" % (
        json.dumps(c["e2e_summary_status_counts"], ensure_ascii=False),
        json.dumps(c["v1_f16_targets"], ensure_ascii=False)))
    lines.append("")
    # 2 逐模型矩阵
    lines.append("## 2. 逐模型矩阵（23 模型注册表）")
    lines.append("")
    lines.append("| model | class | dtype | status | mode | device_pass | max_abs | diff/fail | 容差 | max_ulp | 证据 |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for r in result["models"]:
        tol = r["tolerance"]
        tol_s = "%s atol=%s rtol=%s" % (tol.get("gate") or "—", _fmt_num(tol.get("atol")), _fmt_num(tol.get("rtol")))
        if tol.get("basis") == "bitwise_exact":
            tol_s = "bitwise_exact（逐位一致）"
        ev = r["evidence"].get("report") or {}
        ev_s = ev.get("path") or "—"
        extra = []
        for k in ("evidence", "device_result"):
            if k in r["evidence"]:
                extra.append(r["evidence"][k]["path"])
        if extra:
            ev_s += " +%s" % ",".join(extra)
        ulp_s = ("有（%s）" % _fmt_num(r["device_max_ulp"])) if r["has_max_ulp"] else "无"
        lines.append("| %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (
            r["id"], r["class"], r["dtype"] or "—", r["status"] or "—", r["mode"] or "—",
            "PASS" if r["device_pass"] else "no",
            _fmt_num(r["max_abs"]), _fmt_num(r["diff_count"]), tol_s, ulp_s, ev_s))
    lines.append("")
    chk_bad = [r for r in result["models"] if r["evidence_check"].get("status") not in ("ok", "not_checked")]
    if chk_bad:
        lines.append("证据复核异常（以真实文件为准，不推断）：")
        for r in chk_bad:
            lines.append("- %s: %s %s" % (r["id"], r["evidence_check"].get("status"),
                                          json.dumps(r["evidence_check"].get("details"), ensure_ascii=False)))
        lines.append("")
    # 3 历史不一致标记
    lines.append("## 3. 历史不一致标记（int8 历史快照 vs 当前证据）")
    lines.append("")
    if not result["history_flags"]:
        lines.append("（无真实 int8 模型）")
    for h in result["history_flags"]:
        lines.append("- **%s**：flag=`%s`" % (h["id"], h["flag"]))
        lines.append("  - %s" % h["note"])
        for s in h["historical_snapshots"]:
            lines.append("  - 历史快照 `%s`（source=%s, mode=%s, status=%s, generated_at=%s）"
                         % (s["path"], s["source"], s["mode"], s["status"], s["generated_at"]))
        cur = h["current_evidence"]
        lines.append("  - 当前证据 `%s`（exists=%s, ok=%s, timestamp=%s, compare=%s）"
                     % (cur.get("path"), cur.get("exists"), cur.get("ok"), cur.get("timestamp"),
                        json.dumps(cur.get("compare"), ensure_ascii=False) if cur.get("compare") else "—"))
    lines.append("")
    # 4 性能快照 provenance
    lines.append("## 4. 性能快照 provenance 与可比性")
    lines.append("")
    for b in result["performance_snapshots"]["bench_snapshots"]:
        if b.get("error"):
            lines.append("- `%s`：不可读（%s）" % (b["path"], b["error"]))
            continue
        lines.append("- `%s`：generated_at=%s, kind=%s, device_access=%s, reports_dir=%s"
                     % (b["path"], b["generated_at"], b["kind"], b["device_access"], b["reports_dir"]))
        lines.append("  - 模型（%s 个）：%s" % (len(b.get("model_ids") or []), ", ".join(b.get("model_ids") or [])))
        t = b.get("totals") or {}
        if t:
            parts = []
            for k in ("plan_bytes", "plan_node_count", "buffer_count", "buffer_bytes_sum",
                      "compile_ms", "instantiate_ms_sum", "graph_launch_avg_ms", "graph_core_ms",
                      "run_step_elapsed_s", "all_steps_elapsed_s"):
                v = t.get(k)
                if isinstance(v, dict) and v.get("sum") is not None:
                    parts.append("%s(sum=%s, med=%s, max=%s)" % (k, _fmt_num(v.get("sum")),
                                                                 _fmt_num(v.get("median")), _fmt_num(v.get("max"))))
            lines.append("  - 总量/时钟域：" + "；".join(parts))
    lines.append("")
    lines.append("真机队列运行记录（run 级，非 bench 聚合）：")
    for rec in result["performance_snapshots"]["device_run_records"]:
        lines.append("- `%s`：run_ts=%s, status=%s, planned=%s, attempted=%s, passed=%s, failed_ids=%s"
                     % (rec["path"], rec["run_ts"], rec["status"], rec["planned_models"],
                        rec["attempted_models"], rec["passed_models"], rec["failed_ids"]))
    lines.append("")
    lines.append("可比性判定（两两）：")
    for v in result["performance_snapshots"]["comparability"]:
        lines.append("- `%s` vs `%s`：%s%s" % (
            v["a"], v["b"], "可比" if v["comparable"] else "**不可直接比较**",
            "" if v["comparable"] else "（%s）" % "；".join(v["reasons"])))
    lines.append("")
    lines.append("> %s" % result["performance_snapshots"]["comparability_note"])
    lines.append("")
    # 5 缺口
    lines.append("## 5. 缺口（缺失数据，明确标记，不编造）")
    lines.append("")
    for g in result["gaps"]:
        lines.append("- **%s**（%s）：%s［检查：%s］" % (g["id"], g["status"], g["detail"], g["checked"]))
    lines.append("")
    # 6 缺失文件
    lines.append("## 6. 缺失/不可读文件")
    lines.append("")
    if not result["missing_files"]:
        lines.append("（无：所有被引用证据文件均存在且可解析）")
    else:
        for m in result["missing_files"]:
            lines.append("- `%s`：%s" % (m.get("path"), m.get("reason")))
    lines.append("")
    # 7 复现
    lines.append("## 7. 复现命令")
    lines.append("")
    lines.append("```bash")
    lines.append("tools/mlvenv/bin/python tools/xmnpu_p4_evidence.py --json /tmp/p4_evidence.json --md /tmp/p4_evidence.md")
    lines.append("tools/mlvenv/bin/python tools/test_xmnpu_p4_evidence.py")
    lines.append("```")
    lines.append("")
    return "\n".join(lines)


def print_summary(result: Dict[str, Any]) -> None:
    c = result["counts"]
    r = c["recomputed"]
    print("P4 evidence matrix (read-only) — as-of commit %s" % (result["as_of"]["commit"] or "?"))
    print("counts: real_f16=%d real_int8=%d real_total=%d synthetic_noncnn=%d local_fail=%d device_pass_total=%d"
          % (r["real_f16_device_pass"], r["real_int8_device_pass"], r["real_model_device_pass"],
             r["synthetic_noncnn_device_pass"], r["local_fail_non_goal"], r["total_device_pass"]))
    print("consistent_with_declared=%s mismatches=%d" % (c["consistent_with_declared"], len(c["mismatches"])))
    print("history_flags=%d bench_snapshots=%d comparability_pairs=%d gaps=%d missing_files=%d"
          % (len(result["history_flags"]), len(result["performance_snapshots"]["bench_snapshots"]),
             len(result["performance_snapshots"]["comparability"]), len(result["gaps"]),
             len(result["missing_files"])))
    for h in result["history_flags"]:
        print("  history[%s]: %s" % (h["id"], h["flag"]))
    for v in result["performance_snapshots"]["comparability"]:
        if not v["comparable"]:
            print("  not_comparable: %s vs %s (%s)" % (v["a"], v["b"], "; ".join(v["reasons"])))
    for g in result["gaps"]:
        print("  gap[%s]" % g["id"])


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="P4 证据矩阵/门禁摘要（只读；不修改任何证据/门禁）")
    ap.add_argument("--repo-root", default=DEFAULT_ROOT, help="仓库根（默认：tools/ 的上级目录）")
    ap.add_argument("--json", dest="json_path", default=None, help="输出 JSON 到该路径")
    ap.add_argument("--md", dest="md_path", default=None, help="输出 Markdown 到该路径")
    ap.add_argument("--generated-at", default=None, help="固定 generated_at（测试用，保证输出稳定）")
    ap.add_argument("--as-of", default=None, help="覆盖 as-of commit 标识（默认 best-effort git HEAD）")
    ap.add_argument("--quiet", action="store_true", help="写文件时不打印摘要")
    args = ap.parse_args(argv)
    try:
        result = analyze(args.repo_root, generated_at=args.generated_at, as_of=args.as_of)
    except RuntimeError as exc:
        print("FATAL: %s" % exc, file=sys.stderr)
        return 2
    if args.json_path:
        d = os.path.dirname(os.path.abspath(args.json_path))
        if d:
            os.makedirs(d, exist_ok=True)
        with open(args.json_path, "w", encoding="utf-8") as fh:
            json.dump(result, fh, ensure_ascii=False, indent=2)
            fh.write("\n")
    if args.md_path:
        d = os.path.dirname(os.path.abspath(args.md_path))
        if d:
            os.makedirs(d, exist_ok=True)
        with open(args.md_path, "w", encoding="utf-8") as fh:
            fh.write(render_markdown(result))
    if args.json_path or args.md_path:
        if not args.quiet:
            wrote = []
            if args.json_path:
                wrote.append(args.json_path)
            if args.md_path:
                wrote.append(args.md_path)
            print("wrote: %s" % ", ".join(wrote))
            print_summary(result)
    else:
        print_summary(result)
        print("")
        print(render_markdown(result))
    return 0


if __name__ == "__main__":
    sys.exit(main())