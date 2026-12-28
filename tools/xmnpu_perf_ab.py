#!/usr/bin/env python3
"""xmnpu v1.0 同精度设备性能 A/B 报告生成工具（host-only，不触设备）。

解析两个 arm 的 runner `--timing` 日志（TIMING {json} 行，schema
`xmnpu.runner.timing.v1`）与 device.log（复用 tools/xmnpu_bench.py 的
`parse_device_log`），生成 `xmnpu.perf_ab.v1` 对比报告 JSON。

设计依据：notes/xmnpu-v1-perf-ab-protocol.md §3/§4/§6（Q22，commit 83c9905）。

约束：
- 仅主机离线：不读设备、不调用 adb/su、不联网。
- 门禁口径未定：默认 verdict 为 not_evaluated；只有调用方显式传入阈值
  （--max-regression-pct / --min-speedup）才评估 pass/fail，并写明阈值来源。
- 精度/哈希字段仅透传输入 metadata，不篡改、不补造；无数据标 null。

用法：
  tools/mlvenv/bin/python tools/xmnpu_perf_ab.py \
      --base-timing base_timing.log --base-device-log base_device.log \
      --opt-timing opt_timing.log --opt-device-log opt_device.log \
      [--base-metadata base_meta.json] [--opt-metadata opt_meta.json] \
      [--max-regression-pct 5.0] [--min-speedup 1.0] \
      --out report.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from typing import Any, Dict, List, Optional, Sequence, Tuple

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import xmnpu_bench as B  # noqa: E402  （复用 parse_device_log/_stats/_sanitize）

SCHEMA = "xmnpu.perf_ab.v1"
RUNNER_TIMING_SCHEMA = "xmnpu.runner.timing.v1"
PROTOCOL_VERSION = "1.0"

# 门禁默认指标（device core 层，协议 §3 指标分层）；仅在显式传阈值时评估。
DEFAULT_GATE_METRICS: Tuple[str, ...] = (
    "device.instantiate_ms_sum",
    "device.sync_ms_sum",
    "device.graph_launch_avg_ms",
)

LIMITATIONS = [
    "本工具仅解析既有日志，不产生任何设备数据（executed=false, device_access=false）。",
    "门禁口径需用户/lead 裁决；未显式传阈值时 verdict 为 not_evaluated，不自创默认阈值。",
    "未接入 xmnpu_p4_queue.py（p4_queue 仍不透传 --timing/--iters；e2e 已于 Q25/main 3ad1cb4 支持 --runner-* 透传，见 notes/xmnpu-e2e-runner-flags.md），"
    "计时日志需由手动设备命令或未来工具扩展产生。",
    "多 TIMING 行时 runner 阶段指标取首条记录，total_ms 取全部记录 median；"
    "cold/warm 分离需调用方在 metadata 中声明。",
    "精度/哈希一致性（逐位/容差）不在本工具内校验，须先由 compare 步骤通过后再生成计时报告。",
]


def _utc_now() -> str:
    return B._utc_now()


def parse_runner_timing(text: str) -> Dict[str, Any]:
    """解析日志文本中所有 `TIMING {json}` 行（schema xmnpu.runner.timing.v1）。

    坏行/非 JSON/缺必需字段记录 warning 并跳过，绝不抛异常。
    返回 {"line_count", "records", "warnings"}；records 每条含
    schema/label/job/rc/quiet/fnv_skipped/total_ms/upload_ms/launch_sync_ms/
    sync_ms/teardown_ms/phases/counters/raw。
    """
    out: Dict[str, Any] = {"line_count": 0, "records": [], "warnings": []}
    if not text or not text.strip():
        out["warnings"].append("timing 输入为空文本")
        return out
    for lineno, line in enumerate(text.splitlines(), 1):
        stripped = line.strip()
        if not stripped.startswith("TIMING"):
            continue
        out["line_count"] += 1
        brace = stripped.find("{")
        if brace < 0:
            out["warnings"].append(f"第 {lineno} 行 TIMING 后无 JSON：{stripped[:120]}")
            continue
        payload = stripped[brace:]
        try:
            obj = json.loads(payload)
        except (ValueError, TypeError) as exc:
            out["warnings"].append(f"第 {lineno} 行 TIMING JSON 解析失败：{exc}")
            continue
        if not isinstance(obj, dict):
            out["warnings"].append(f"第 {lineno} 行 TIMING 非 JSON 对象，跳过")
            continue
        schema = obj.get("schema")
        if schema != RUNNER_TIMING_SCHEMA:
            out["warnings"].append(
                f"第 {lineno} 行 schema 非 {RUNNER_TIMING_SCHEMA}（实际 {schema!r}），跳过"
            )
            continue
        missing = [k for k in ("total_ms", "phases") if k not in obj]
        if missing:
            out["warnings"].append(
                f"第 {lineno} 行 TIMING 缺必需字段 {missing}，跳过"
            )
            continue
        phases_raw = obj.get("phases")
        phases: Dict[str, Dict[str, Any]] = {}
        if isinstance(phases_raw, dict):
            for name, pv in phases_raw.items():
                if isinstance(pv, dict):
                    phases[str(name)] = {
                        "ms": B._as_float(pv.get("ms")),
                        "calls": B._as_int(pv.get("calls")),
                        "bytes": B._as_int(pv.get("bytes")),
                    }
        counters_raw = obj.get("counters")
        counters: Dict[str, Any] = {}
        if isinstance(counters_raw, dict):
            for name, cv in counters_raw.items():
                counters[str(name)] = B._as_int(cv)
        rec = {
            "schema": schema,
            "label": obj.get("label"),
            "job": B._as_int(obj.get("job")),
            "rc": B._as_int(obj.get("rc")),
            "quiet": obj.get("quiet"),
            "fnv_skipped": obj.get("fnv_skipped"),
            "total_ms": B._as_float(obj.get("total_ms")),
            "upload_ms": B._as_float(obj.get("upload_ms")),
            "launch_sync_ms": B._as_float(obj.get("launch_sync_ms")),
            "sync_ms": B._as_float(obj.get("sync_ms")),
            "teardown_ms": B._as_float(obj.get("teardown_ms")),
            "phases": phases,
            "counters": counters,
            "raw": obj,
        }
        out["records"].append(rec)
    if out["line_count"] and not out["records"]:
        out["warnings"].append("所有 TIMING 行均无效，无可用记录")
    return out


def parse_device_log_text(text: str) -> Dict[str, Any]:
    """以文本形式解析 device.log（复用 xmnpu_bench.parse_device_log，经临时文件）。"""
    fd, path = tempfile.mkstemp(prefix="xmnpu_perf_ab_dlog_", suffix=".log")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", errors="replace") as f:
            f.write(text or "")
        return B.parse_device_log(path)
    finally:
        try:
            os.unlink(path)
        except OSError:
            pass


def _device_summary(dev: Dict[str, Any]) -> Dict[str, Any]:
    """从 parse_device_log 输出提取 A/B 关心的 device core 指标。"""
    return {
        "exists": dev.get("exists"),
        "parse_ok": dev.get("parse_ok"),
        "lines": dev.get("lines"),
        "instantiate_ms_sum": dev.get("instantiate_ms_sum"),
        "instantiate_ms_max": dev.get("instantiate_ms_max"),
        "sync_ms_sum": dev.get("sync_ms_sum"),
        "sync_ms_max": dev.get("sync_ms_max"),
        "sync_rc_ok": dev.get("sync_rc_ok"),
        "graph_launch_nodes": dev.get("graph_launch_nodes"),
        "graph_launch_iters": dev.get("graph_launch_iters"),
        "graph_launch_avg_ms": dev.get("graph_launch_avg_ms"),
        "graph_launch_failed": dev.get("graph_launch_failed"),
        "segments_from_timings": dev.get("segments_from_timings"),
        "stats_instantiate_ms": B._stats(dev.get("instantiate_ms") or []),
        "stats_sync_ms": B._stats(dev.get("sync_ms") or []),
    }


def build_arm(
    arm_id: str,
    label: str,
    timing_text: Optional[str],
    device_text: Optional[str],
    metadata: Optional[Dict[str, Any]] = None,
    inputs: Optional[Dict[str, Any]] = None,
    warnings: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """构造单臂摘要（timing 解析 + device.log 解析 + metadata 透传）。"""
    warns: List[str] = warnings if warnings is not None else []
    timing = parse_runner_timing(timing_text or "")
    warns.extend(f"[{arm_id}] {w}" for w in timing["warnings"])
    records = timing["records"]
    primary = records[0] if records else None
    total_ms_stats = B._stats([r["total_ms"] for r in records])
    arm_timing: Dict[str, Any] = {
        "record_count": len(records),
        "total_ms_stats": total_ms_stats,
        "primary_total_ms": primary["total_ms"] if primary else None,
        "primary_launch_sync_ms": primary["launch_sync_ms"] if primary else None,
        "primary_sync_ms": primary["sync_ms"] if primary else None,
        "primary_phases_ms": {
            name: p["ms"] for name, p in (primary["phases"].items() if primary else [])
        },
        "primary_counters": primary["counters"] if primary else None,
        "records": [{k: v for k, v in r.items() if k != "raw"} for r in records],
    }
    if device_text is None:
        device = {"exists": False, "parse_ok": False, "note": "未提供 device.log 输入"}
        warns.append(f"[{arm_id}] 未提供 device.log，device 指标为 null")
    else:
        device = _device_summary(parse_device_log_text(device_text))
        if not device.get("parse_ok"):
            warns.append(
                f"[{arm_id}] device.log 未同时匹配 instantiate/sync/graph-launch 行，"
                "部分指标可能为 null"
            )
    return {
        "arm_id": arm_id,
        "label": label,
        "metadata": metadata if metadata is not None else {},
        "inputs": inputs or {},
        "timing": arm_timing,
        "device": device,
        "stats": {
            "total_ms": total_ms_stats,
            "instantiate_ms": device.get("stats_instantiate_ms"),
            "sync_ms": device.get("stats_sync_ms"),
        },
    }


def _metric_values(arm: Dict[str, Any]) -> Dict[str, Optional[float]]:
    """从 arm 摘要提取参与对比的指标（device core 层 + runner 层，分列不混算）。"""
    dev = arm.get("device") or {}
    tim = arm.get("timing") or {}
    phases = tim.get("primary_phases_ms") or {}
    return {
        "device.instantiate_ms_sum": dev.get("instantiate_ms_sum"),
        "device.sync_ms_sum": dev.get("sync_ms_sum"),
        "device.graph_launch_avg_ms": dev.get("graph_launch_avg_ms"),
        "runner.total_ms": (tim.get("total_ms_stats") or {}).get("median"),
        "runner.launch_sync_ms": tim.get("primary_launch_sync_ms"),
        "runner.sync_ms": tim.get("primary_sync_ms"),
        "runner.launch_ms": phases.get("launch"),
        "runner.instantiate_phase_ms": phases.get("instantiate"),
    }


def build_comparison(base: Dict[str, Any], opt: Dict[str, Any]) -> Dict[str, Any]:
    """逐指标计算 delta/delta_pct/speedup；缺数据标 null，不补造。"""
    bv = _metric_values(base)
    ov = _metric_values(opt)
    comp: Dict[str, Any] = {}
    for key in bv:
        b, o = bv[key], ov[key]
        delta = (o - b) if (b is not None and o is not None) else None
        delta_pct = (delta / b * 100.0) if (delta is not None and b not in (None, 0)) else None
        speedup = (b / o) if (b is not None and o is not None and o > 0) else None
        comp[key] = {
            "base": b,
            "opt": o,
            "delta": delta,
            "delta_pct": delta_pct,
            "speedup": speedup,
        }
    return comp


def evaluate_verdict(
    comparison: Dict[str, Any],
    max_regression_pct: Optional[float] = None,
    min_speedup: Optional[float] = None,
    gate_metrics: Sequence[str] = DEFAULT_GATE_METRICS,
) -> Dict[str, Any]:
    """门禁评估。默认（无显式阈值）status=not_evaluated、gate_evaluated=false。

    仅当调用方显式传阈值时给 pass/fail，并写明阈值来源；不自创默认阈值。
    """
    thresholds: Dict[str, Any] = {
        "max_regression_pct": max_regression_pct,
        "min_speedup": min_speedup,
        "gate_metrics": list(gate_metrics),
        "source": "caller_supplied" if (max_regression_pct is not None or min_speedup is not None) else None,
    }
    if max_regression_pct is None and min_speedup is None:
        return {
            "status": "not_evaluated",
            "gate_evaluated": False,
            "reason": "未提供显式阈值（--max-regression-pct/--min-speedup）；门禁口径需用户裁决，工具不自创默认阈值",
            "thresholds": thresholds,
        }
    reasons: List[str] = []
    for metric in gate_metrics:
        entry = comparison.get(metric)
        if entry is None:
            reasons.append(f"{metric}: 无数据，未评估")
            continue
        if max_regression_pct is not None:
            dp = entry.get("delta_pct")
            if dp is not None and dp > max_regression_pct:
                reasons.append(
                    f"{metric}: delta_pct={dp:.2f}% 超过 max_regression_pct={max_regression_pct}%"
                )
        if min_speedup is not None:
            sp = entry.get("speedup")
            if sp is not None and sp < min_speedup:
                reasons.append(
                    f"{metric}: speedup={sp:.3f} 低于 min_speedup={min_speedup}"
                )
    if reasons:
        return {
            "status": "fail",
            "gate_evaluated": True,
            "reason": "; ".join(reasons),
            "thresholds": thresholds,
        }
    return {
        "status": "pass",
        "gate_evaluated": True,
        "reason": "所有门禁指标在显式阈值内",
        "thresholds": thresholds,
    }


def build_report(
    base: Dict[str, Any],
    opt: Dict[str, Any],
    max_regression_pct: Optional[float] = None,
    min_speedup: Optional[float] = None,
    warnings: Optional[List[str]] = None,
) -> Dict[str, Any]:
    comparison = build_comparison(base, opt)
    verdict = evaluate_verdict(comparison, max_regression_pct, min_speedup)
    return {
        "schema": SCHEMA,
        "protocol_version": PROTOCOL_VERSION,
        "generated_at": _utc_now(),
        "executed": False,
        "device_access": False,
        "arms": [base, opt],
        "comparison": comparison,
        "verdict": verdict,
        "warnings": warnings or [],
        "limitations": LIMITATIONS,
    }


def _read_text(path: str, label: str, warnings: List[str]) -> Optional[str]:
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            return f.read()
    except OSError as exc:
        raise SystemExit(f"错误：无法读取 {label} 文件 {path}: {exc}")


def _read_metadata(path: Optional[str], label: str, warnings: List[str]) -> Dict[str, Any]:
    if not path:
        return {}
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            obj = json.load(f)
    except (OSError, ValueError) as exc:
        warnings.append(f"[{label}] metadata 文件 {path} 读取/解析失败（{exc}），按空 metadata 处理")
        return {}
    if not isinstance(obj, dict):
        warnings.append(f"[{label}] metadata 非 JSON 对象，按空 metadata 处理")
        return {}
    return obj


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description="生成 xmnpu.perf_ab.v1 A/B 对比报告（host-only，不触设备）"
    )
    ap.add_argument("--base-timing", required=True, help="base 臂 runner --timing 日志文件")
    ap.add_argument("--base-device-log", required=True, help="base 臂 device.log 文件")
    ap.add_argument("--opt-timing", required=True, help="opt 臂 runner --timing 日志文件")
    ap.add_argument("--opt-device-log", required=True, help="opt 臂 device.log 文件")
    ap.add_argument("--base-metadata", default=None, help="base 臂 metadata JSON（可选，透传）")
    ap.add_argument("--opt-metadata", default=None, help="opt 臂 metadata JSON（可选，透传）")
    ap.add_argument("--max-regression-pct", type=float, default=None,
                    help="显式门禁：device core 指标 delta_pct 超过该百分比判 fail（不传则不评估）")
    ap.add_argument("--min-speedup", type=float, default=None,
                    help="显式门禁：device core 指标 speedup 低于该值判 fail（不传则不评估）")
    ap.add_argument("--out", default=None, help="报告输出 JSON 路径（缺省打印到 stdout）")
    args = ap.parse_args(argv)

    warnings: List[str] = []
    for path, label in (
        (args.base_timing, "base-timing"),
        (args.base_device_log, "base-device-log"),
        (args.opt_timing, "opt-timing"),
        (args.opt_device_log, "opt-device-log"),
    ):
        if not os.path.isfile(path):
            raise SystemExit(f"错误：{label} 文件不存在或不是文件：{path}")

    base_timing = _read_text(args.base_timing, "base-timing", warnings)
    base_device = _read_text(args.base_device_log, "base-device-log", warnings)
    opt_timing = _read_text(args.opt_timing, "opt-timing", warnings)
    opt_device = _read_text(args.opt_device_log, "opt-device-log", warnings)

    base_meta = _read_metadata(args.base_metadata, "base", warnings)
    opt_meta = _read_metadata(args.opt_metadata, "opt", warnings)

    base = build_arm(
        "base", "base", base_timing, base_device, base_meta,
        inputs={"timing_path": args.base_timing, "device_log_path": args.base_device_log,
                "metadata_path": args.base_metadata},
        warnings=warnings,
    )
    opt = build_arm(
        "opt", "opt", opt_timing, opt_device, opt_meta,
        inputs={"timing_path": args.opt_timing, "device_log_path": args.opt_device_log,
                "metadata_path": args.opt_metadata},
        warnings=warnings,
    )

    # 空输入检查：任一臂无有效 TIMING 记录 → 非零退出、清晰报错。
    fatal = []
    for arm in (base, opt):
        if arm["timing"]["record_count"] == 0:
            fatal.append(f"臂 {arm['arm_id']} 的 timing 日志无有效 TIMING 记录")
    if fatal:
        for msg in fatal:
            warnings.append(msg)
        raise SystemExit("错误：" + "；".join(fatal) + "（空输入，不生成报告）")

    report = build_report(base, opt, args.max_regression_pct, args.min_speedup, warnings)
    report = B._sanitize(report)
    text = json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True)
    if args.out:
        try:
            with open(args.out, "w", encoding="utf-8") as f:
                f.write(text + "\n")
        except OSError as exc:
            raise SystemExit(f"错误：无法写入输出文件 {args.out}: {exc}")
        print(f"已写入报告：{args.out}")
    else:
        print(text)
    v = report["verdict"]
    print(f"schema={report['schema']} verdict={v['status']} "
          f"gate_evaluated={v['gate_evaluated']} warnings={len(report['warnings'])}")
    return 0


if __name__ == "__main__":
    sys.exit(main())