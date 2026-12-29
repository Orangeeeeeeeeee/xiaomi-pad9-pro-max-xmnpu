# xmnpu v1.0 发布前只读复核（R153 落地 + Q140 D7 归档）

> 基线：worktree `qwen_v1_release_audit2` @`d557d22`（含 R153 `ad708ec` + Q140 `d557d22`；main 仍 `ad708ec`，Q140 未合）。主机只读复核；未触设备/adb/NPU、未改代码/工具/guard/阈值/现有文档/SDK/models、未 push；仅新增本笔记。TMPDIR=/vol1。

## D7 归档核验（models/reports/evidence_archive_20261229/）— 通过
- 9 个 result.json + manifest.json 齐全、均可解析；SHA-256/bytes 与 manifest 逐项一致（程序化核对）；合计 67,860 B、目录 96K，无 ELF/bin/input/out/expected 等大文件（无 >100K）。
- 9 个归档件与主仓源 cmp 逐字节一致；manifest state 字段与 result.json 原文一致（抽核全部 9 项），FAIL 窗（w2/p0a_v1/p0b2）如实记录，无伪造 PASS/FAIL。
- p0b2 实际路径已注明：笔记明确 lead 提示目录名不存在、实际为 `artifacts/xmnpu/p2gemm_static/evidence_tma_probe_ab2b_p0b2_20261229_163747`（与 manifest source_path 一致）。
- A/B JSON 仍缺：`artifacts/xmnpu/perf_ab_d3_window/` 现有 0 个 result.json（ds 执行中，仅 preflight/warm 日志）；manifest/笔记已注明「由 lead 后续补入」，未伪造设备结论。

## R153 落地核验 — 通过
- AGENTS.md:14 Path C 容差、:79 精度约定、:48/:49/:115 QA 30、尾注 D1–D9；roadmap:63 QA 30/30 + m06165 裁定行；决策记录 `notes/xmnpu-v1-decisions-20261229.md` D1–D9 与用户选择一致。
- 验收口径不变：`notes/xmnpu-v1-acceptance.md`:17「验收 1/2 PASS、3/4 PARTIAL、M2 未达成、M3/M4 部分」保留；release-notes 增用户决策节且「仍未最终发布/未 push」。
- 无过度宣称：全仓 grep 无「发布就绪/验收3 PASS/M2 达成/严格 ULP 达标/通用 GEMM 达成」正向声明（命中均为否定/历史记录）。
- Q138 简报已加后续注（:3，最终以用户选择为准）；SDK 镜像 6 文件 cmp 逐字节一致；R153 docs-only（未触 tools/代码）→ D6 默认行为不变、D8 固定 M8N（roadmap:123）、D5 M2 延后 v1.x、D9 Z 并入验收 4 不单列，均清晰。

## 需修（集成批可修、无需用户；本代理只读不能改）
1. `docs/xmnpu-v1.0-release-notes-draft.md`:74 验收2 行仍注「AGENTS.md:14/:78 仍写 ≤1–2 ULP 措辞冲突需授权改」——D1 已落地，此限制注过时，应更新。
2. D7 笔记 `notes/xmnpu-v1-d7-evidence-archive.md` 未镜像到 `sdk/xmnpu/notes/`；sdk CHANGELOG/README 无 Q140/D7 条目（任务口径：notes 需同步）。
3. 笔记计数漂移：Q140 后顶层 notes 609（R152 校准 606/609），本审计再 +1；最终批需重校准。
4. 轻微新鲜度：`notes/xmnpu-v1-acceptance.md`:1 头「main 4a1c3a4/R152 落地中」过时（main 已 ad708ec）；决策记录/简报行号引基线 4a1c3a4（改后 AGENTS 行 +1）；D7 笔记复现命令引 `.worktrees/qwen_v1_d7_archive/` 路径，集成后应指仓库根。
5. Q139 runbook `375eaf7` 在未合分支 `qwen/v1-perf-window-prep`，需 cherry-pick 入 main 随发布。

## 发布剩余阻塞（按优先级）/ 需用户
1. D3 A/B 结果未出（ds 执行中）→ 验收 3 维持 PARTIAL；结果出后需其验收 3 表述 + D7 补 A/B 小 JSON。
2. 最终发布批准 + push 授权仍需用户（各文档均注「需另行授权」）；上述需修项收口后才能出最终发布声明。
3. 本复核未发现 P0 硬阻塞；D7/R153 核验通过。不可写项：需修 1–5 均超出本代理写范围，交集成批/lead。