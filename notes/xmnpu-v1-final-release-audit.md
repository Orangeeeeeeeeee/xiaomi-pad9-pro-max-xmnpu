# xmnpu v1.0 最终发布前一致性审计（主机只读）
> 2026-12-29 | worktree `.worktrees/qwen_v1_final_release_audit` 分支 `qwen/v1-final-release-audit` @`0cd1035`（main）| 仅新增本笔记；未触设备/adb/NPU、未改代码/工具/guard/阈值/既有文档/模型/证据、未 push、未合 main；TMPDIR=/vol1。

## 1. D3 结果一致性 — PASS
- `notes/xmnpu-v1-perf-ab-d3-window-result.md` 与归档 JSON（`models/reports/evidence_archive_20261229/perf_ab_d3/` 的 d3_window_summary/d3_stats/pair1-3）关键数字逐项一致：8 run（2 warmup+6 timed，n=3/臂，交替顺序）；median total off 4592.996 → on 4732.074 ms（+139.078，+3.03%）；pair 符号不一致（−6.216/+51.289/+150.643）且组内极差≥中位差→噪声级；8 run 输出 sha 全 `0ee0d6f4…c8f5`；max_abs 4.986e-4/max_ulp 6/fail_count 0；tileir 57 ops/57 nodes/fallback 0（约 1.08% 节点）；ambient 440MHz 不控频、无 qos_min 写入。
- 笔记明确“不能据此改判验收 3（仍 PARTIAL）”，未把单窗写成验收 3 PASS/回归/提升；acceptance 头注（R155 行）同口径。R1c 保持 opt-in/默认 R2 不变（决策记录 D6）。

## 2. D7 归档 — PASS
- manifest 14 项全部存在，SHA-256/bytes 与归档文件实测一致、全部可 JSON 解析；总计 200,875 B（AB2b 9 项 67,860 + D3 A/B 5 项 133,015）。
- A/B 5 文件源路径（主仓 `artifacts/xmnpu/perf_ab_d3_window/reports/…`）存在且 SHA 与 manifest 一致；无伪造 PASS/FAIL（W2/p0a_v1/p0b2 的 ok=false 如实保留）；无大二进制入库（`artifacts/` 仍 .gitignore:5 ignored）。
- `notes/xmnpu-v1-d7-evidence-archive.md` 已更新：A/B 5 项已补入（R155），不再称待补；SDK 镜像 cmp 一致。

## 3. 最终文档状态 — PASS
- acceptance/release-notes（草案）/final-report/README/toolchain/AGENTS/决策记录与用户 m06165 一致：验收 1/2 PASS、3/4 PARTIAL、M2 未达（v1.x）、M3/M4 部分；发布为草案、最终发布/push 需用户授权；D1 Path C/D2 QA 30/D3 结果/D4–D9 均已落实。
- 未发现“发布就绪/验收 3 PASS”过度宣称（grep 命中均为“不宣称”否定句）。
- README:357 notes 612 篇 `.md`/notes 共 615 文件与实测一致（ls 计数 612/615）；QA runner 实测 30 条目（未重跑，口径 30/30 为 R128+ 当前口径）；SDK 3 篇相关笔记镜像 cmp 一致。

## 4. 发布剩余阻塞/需用户项
- 仅剩：最终发布与 push 的用户明确授权（当前仅本地提交，未合 main 之外动作）。
- 无文档需修项；无不可写项；无 blocker。
