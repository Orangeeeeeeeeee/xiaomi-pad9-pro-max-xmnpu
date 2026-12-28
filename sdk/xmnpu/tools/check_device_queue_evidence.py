#!/usr/bin/env python3
"""P4 真机 15 模型门禁队列（2026-12-26 复跑）证据只读校验脚本。

用途：核对 2026-12-26 设备队列复跑证据（.tmp_device_queue）与
12-22 冻结注册表（tools/xmnpu_p4_queue.py 的 PLAN_REGISTRY）及
12-22 旧队列报告（models/reports/p4_device_20261222_100852.json /
p4_device_bench_20261222_100852.json）的一致性。

只读：不写任何文件、不触 adb/设备、不修改证据源。仅用标准库。
退出码：0 = 全部核对项通过；1 = 存在不一致/缺失（如实报告，不补造）。

用法：
  tools/mlvenv/bin/python tools/check_device_queue_evidence.py \
    [--evidence-dir DIR] [--repo DIR] [--old-report PATH] [--old-bench PATH]
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import sys
from pathlib import Path

EXPECTED_MODELS = [
    "mnist", "super_resolution", "mobilenetv2", "squeezenet11", "resnet18_v2",
    "densenet121", "emotion_ferplus", "tinyyolov2", "googlenet", "inceptionv1",
    "ultraface_rfb320", "candy", "mosaic", "shufflenetv2", "efficientnet_lite4",
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_registry(queue_tool: Path) -> dict:
    """从 tools/xmnpu_p4_queue.py 源码中用 ast 解析 PLAN_REGISTRY 字面量（只读）。"""
    tree = ast.parse(queue_tool.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.AnnAssign) and getattr(node.target, "id", None) == "PLAN_REGISTRY":
            return ast.literal_eval(node.value)
        if isinstance(node, ast.Assign) and any(
            getattr(t, "id", None) == "PLAN_REGISTRY" for t in node.targets
        ):
            return ast.literal_eval(node.value)
    raise SystemExit(f"未在 {queue_tool} 中找到 PLAN_REGISTRY")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--evidence-dir", default="/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/.tmp_device_queue")
    ap.add_argument("--repo", default=str(Path(__file__).resolve().parent.parent))
    ap.add_argument("--old-report", default=None)
    ap.add_argument("--old-bench", default=None)
    args = ap.parse_args()

    ev = Path(args.evidence_dir)
    repo = Path(args.repo)
    old_report = Path(args.old_report) if args.old_report else repo / "models/reports/p4_device_20261222_100852.json"
    old_bench = Path(args.old_bench) if args.old_bench else repo / "models/reports/p4_device_bench_20261222_100852.json"

    problems: list[str] = []
    notes: list[str] = []

    # ---- 证据文件清单与哈希 ----
    evidence_files = [
        ev / "reports/p4_device_20261226_083140.json",
        ev / "reports/p4_device_bench_20261226_083140.json",
        ev / "run/results.json",
        ev / "device_queue_rerun_report_20261226.md",
        ev / "pre_health_20261226.log",
        ev / "post_health_20261226.log",
        ev / "queue_run_20261226.log",
        ev / "preflight_summary.json",
        ev / "plan_dryrun_20261226.json",
    ]
    print("== 证据文件（sha256 / 字节） ==")
    for p in evidence_files:
        if not p.exists():
            problems.append(f"证据文件缺失: {p}")
            print(f"  MISSING  {p}")
            continue
        print(f"  {sha256_file(p)}  {p.stat().st_size:>9}  {p}")

    logs_dir = ev / "run/logs"
    n_logs = len(list(logs_dir.glob("*.log"))) if logs_dir.is_dir() else 0
    print(f"  run/logs 日志数: {n_logs}（期望 30 = 15 模型 × preflight/device）")
    if n_logs != 30:
        problems.append(f"日志数 {n_logs} != 30")

    # ---- 注册表 ----
    registry = load_registry(repo / "tools/xmnpu_p4_queue.py")
    if list(registry) != EXPECTED_MODELS:
        problems.append(f"PLAN_REGISTRY 模型集合与期望 15 模型不一致: {sorted(registry)}")
    print(f"\n== 冻结注册表 PLAN_REGISTRY: {len(registry)} 模型 ==")

    # ---- 新设备报告 ----
    new_rep_path = ev / "reports/p4_device_20261226_083140.json"
    if not new_rep_path.exists():
        print("\n[FAIL] 新设备报告缺失，无法核对。")
        return 1
    new = json.loads(new_rep_path.read_text(encoding="utf-8"))
    if new.get("status") != "pass" or not new.get("ok") or not new.get("executed"):
        problems.append(f"新报告 status/ok/executed 异常: {new.get('status')}/{new.get('ok')}/{new.get('executed')}")
    steps = {s["id"]: s for s in new.get("steps", []) if s.get("id")}
    if set(steps) != set(EXPECTED_MODELS):
        problems.append(f"新报告模型集合不一致: {sorted(steps)}")

    # ---- 旧设备报告 ----
    old = None
    if old_report.exists():
        old = json.loads(old_report.read_text(encoding="utf-8"))
        old_steps = {s["id"]: s for s in old.get("steps", []) if s.get("id")}
    else:
        problems.append(f"旧报告缺失: {old_report}")
        notes.append("旧报告缺失：无法做 max_abs/max_ulp/fail_count 逐项比对")

    # ---- 逐模型核对 ----
    print("\n== 逐模型核对（exit/plan sha/bytes/tile vs 注册表；device_compare vs 旧队列） ==")
    hdr = f"{'id':<20} {'status':<6} {'sha==reg':<9} {'bytes==reg':<11} {'tile==reg':<10} {'max_abs':<12} {'max_ulp_nz':<10} {'fail':<5} {'vs旧队列':<9}"
    print(hdr)
    sha_match = bytes_match = tile_match = cmp_match = 0
    for mid in EXPECTED_MODELS:
        if mid not in steps:
            problems.append(f"{mid}: 新报告缺步骤")
            continue
        st = steps[mid]
        dev = st.get("device") or {}
        reg = registry.get(mid, {})
        sha_ok = dev.get("plan_sha256") == reg.get("sha256")
        bytes_ok = dev.get("plan_bytes") == reg.get("bytes")
        tile_ok = dev.get("tile_backend") == reg.get("tile_backend")
        sha_match += sha_ok
        bytes_match += bytes_ok
        tile_match += tile_ok
        dc = dev.get("device_compare") or {}
        max_abs = dc.get("max_abs")
        ulp = dc.get("max_ulp_nonzero")
        fail = dc.get("fail_count")
        if st.get("status") != "pass" or fail != 0:
            problems.append(f"{mid}: status={st.get('status')} fail_count={fail}")
        if not (sha_ok and bytes_ok and tile_ok):
            problems.append(f"{mid}: plan sha/bytes/tile 与注册表不一致")
        vs_old = "n/a"
        if old is not None:
            odc = ((old_steps.get(mid) or {}).get("device") or {}).get("device_compare") or {}
            same = (
                odc.get("max_abs") == max_abs
                and odc.get("max_ulp_nonzero") == ulp
                and odc.get("fail_count") == fail
            )
            cmp_match += same
            vs_old = "same" if same else "DIFF"
            if not same:
                problems.append(f"{mid}: device_compare 与旧队列不一致 old={odc} new={dc}")
        print(f"{mid:<20} {st.get('status',''):<6} {str(sha_ok):<9} {str(bytes_ok):<11} {str(tile_ok):<10} "
              f"{max_abs!s:<12} {ulp!s:<10} {fail!s:<5} {vs_old:<9}")
    print(f"合计: sha 匹配 {sha_match}/15, bytes 匹配 {bytes_match}/15, tile 匹配 {tile_match}/15, "
          f"与旧队列 device_compare 一致 {cmp_match}/15")

    # ---- 设备健康 ----
    health = new.get("health") or []
    boot_ids = {h.get("boot_id") for h in health if h.get("boot_id")}
    all_ok = all(h.get("ok") for h in health)
    all_root = all(h.get("root_uid_0") for h in health)
    before = next((h for h in health if h.get("label") == "before_queue"), None)
    after = next((h for h in health if h.get("label") == "after_queue"), None)
    print(f"\n== 设备健康 ==")
    print(f"  health 记录数: {len(health)}（期望 47）, 全部 ok={all_ok}, 全部 root_uid_0={all_root}")
    print(f"  boot_id 集合唯一: {len(boot_ids) == 1} -> {boot_ids}")
    if before and after:
        same_boot = before.get("boot_id") == after.get("boot_id")
        print(f"  before_queue boot_id={before.get('boot_id')} uptime={before.get('uptime_s')}")
        print(f"  after_queue  boot_id={after.get('boot_id')} uptime={after.get('uptime_s')}")
        print(f"  boot_id 前后不变（未重启）: {same_boot}")
        if not same_boot:
            problems.append("boot_id 前后变化（发生过重启）")
    else:
        problems.append("health 中缺 before_queue/after_queue 记录")
    if len(health) != 47:
        notes.append(f"health 记录数 {len(health)} != 47（以实际为准）")
    if not all_ok or not all_root:
        problems.append("存在 health 非 ok 或非 root 记录")

    # ---- 队列退出码 ----
    qlog = ev / "queue_run_20261226.log"
    exit_ok = False
    if qlog.exists():
        txt = qlog.read_text(encoding="utf-8", errors="replace")
        exit_ok = "QUEUE_EXIT=0" in txt
        print(f"\n== 队列退出码 ==\n  QUEUE_EXIT=0: {exit_ok}")
        if not exit_ok:
            problems.append("queue_run 日志未见 QUEUE_EXIT=0")
    else:
        problems.append("queue_run_20261226.log 缺失")

    # ---- bench 对比 ----
    new_bench_path = ev / "reports/p4_device_bench_20261226_083140.json"
    if new_bench_path.exists() and old_bench.exists():
        nb = json.loads(new_bench_path.read_text(encoding="utf-8"))
        ob = json.loads(old_bench.read_text(encoding="utf-8"))
        ns, os_ = nb["summary"]["stats"], ob["summary"]["stats"]
        print("\n== bench 汇总对比（新 12-26 vs 旧 12-22） ==")
        for key in ("plan_bytes", "plan_node_count"):
            nv, ov = ns.get(key, {}).get("sum"), os_.get(key, {}).get("sum")
            same = nv == ov
            print(f"  {key}: new={nv} old={ov} same={same}")
            if not same:
                problems.append(f"bench {key} 与旧值不一致")
        for key in ("compile_ms", "graph_core_ms", "all_steps_elapsed_s"):
            nv, ov = ns.get(key, {}).get("sum"), os_.get(key, {}).get("sum")
            if nv is None or ov is None:
                notes.append(f"bench {key} 字段缺失（新={nv} 旧={ov}）")
                continue
            pct = (nv - ov) / ov * 100 if ov else float("nan")
            print(f"  {key}: new={nv:.2f} old={ov:.2f} 变化 {pct:+.2f}%")
        sm = nb["summary"]
        print(f"  models_ok={sm.get('models_ok')}/{sm.get('models_loaded')} status_counts={sm.get('status_counts')}")
        if sm.get("models_ok") != 15:
            problems.append(f"bench models_ok={sm.get('models_ok')} != 15")
    else:
        notes.append("bench 报告缺失，跳过 bench 对比")

    # ---- 结论 ----
    print("\n== 备注 ==")
    for n in notes:
        print(f"  - {n}")
    print("\n== 问题 ==")
    if problems:
        for p in problems:
            print(f"  [FAIL] {p}")
        print(f"\n结论: 存在 {len(problems)} 项不一致/缺失，校验未通过。")
        return 1
    print("  无。")
    print("\n结论: 全部核对项通过（15/15 PASS、plan sha/bytes/tile 与冻结注册表一致、"
          "device_compare 与旧队列一致、健康/退出码/bench 正常）。")
    return 0


if __name__ == "__main__":
    sys.exit(main())