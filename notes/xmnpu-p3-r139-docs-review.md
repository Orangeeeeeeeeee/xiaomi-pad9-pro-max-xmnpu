# P3-R139 文档/SDK 修正质量复核（主机只读）

> 2026-12-29；本地 Qwen 子代理，主机只读/离线；不触设备、不改代码/工具/阈值/笔记/SDK、不 push；仅新增本笔记。
> 工作树 `.worktrees/qwen_r139_docs_review`，分支 `qwen/p2-ab2b-r139-docs-review`，基线 `dbedca0`。复核 `git diff cd9ffd2..dbedca0`（累计 40 文件 = 7 新增笔记 Q106–Q112 + 33 修改）；R139 修正提交 `dbedca0` 自身改 34 文件（含 Q109 笔记:18 更正）。

## 1. 结论
**PASS（附 R140 补充建议）**：R139 未引入回归、未篡改历史，口径统一到位；残留为审计范围缺口（非阻断）。

## 2. 抽查发现（均核实）
- 7 篇笔记（Q106–Q112）各仅新增 1 文件、无他改；6 篇字节未变；Q109 笔记仅第 18 行按 Q110 指示更正（合法，非篡改）。
- Q111 高/中 23+4 项 + Q112 4 漏项（w3-design:8、p0-design-pack:57、compiler-production-gaps:56、w4b-design:21）全部到位。
- 历史快照（w3/w4b/completion-gap-plan/tma-field-hypotheses 等）= 顶部加 2026-12-29 更正注 + 个别误导行内联改写；证据/SHA/PASS 未动，原文可经 git 恢复；与 Q112「不改写原文」略偏（低观察）。
- 活文档（toolchain-status:3335/3346/3357、final-report:9/11/13、release-notes:17/18/20、sdk README:105/108、CHANGELOG:108、probe-ledger:234/235/237、prod-alt-dispatch4:18）统一为「M8N 探针专用/opt-in 候选、非生产默认；通用 GEMM 默认 Route A；M2 未达；AB2b 全解/P0-B2' 未验证」，合 Q105/Q110/Q111/Q112。
- SDK：14 镜像 cmp 逐字节一致；4 无镜像文件未误建；README(1666)/CHANGELOG(1804) 行数未变=历史保留；无大文件/二进制/无关改动；AGENTS/roadmap/acceptance/guard/QA runner 未动；无 Q101/D1–D9 提前改动；无「AB2 已完整/M2 达成」过度宣称。

## 3. 问题清单（残留，均非阻断）
- **中**：根 `README.md:106,107,108`（R119/R120/R121 条目）残留「M8N 仍安全默认」「推荐 M8N 生产化」「生产默认 M8N」，无更正注、R139 未触、Q111/Q112 未纳入——与已修正 sdk README 同文不对齐（审计范围缺口）。
- **低-中**：`notes/xmnpu-p2-ab2b-w4a-result-audit.md:57`「M8N 默认路径不受本探针影响」「保留 M8N 默认」无更正注、未触、未标记。
- **低**：`notes/xmnpu-p2-ab2b-w3-design.md:84,98,105`、`notes/xmnpu-p2-ab2b-w4b-design.md:7` 仍为未限定「默认/推荐生产路径 M8N」，靠文件顶更正注兜底（Q111/Q112 仅标 :8/:21）。
- **低/边界**：`notes/xmnpu-p2-ab2b-completion-gap-plan.md:38`「M8N 生产化设计」任务项（有更正注兜底）。

## 4. 对 R140 及后续建议
- R140 收口：根 README.md:106-108 加更正注/限定；w4a-result-audit.md:57 加更正注；w3-design:84/98/105、w4b-design:7 可顺带限定（非必须）。
- 后续文档批次审计范围须显式纳入根 README.md（最常被读、却漏审）。
- 历史快照处理统一为「更正注+保留原文」或「更正注+内联改写」其一，避免混用。
- iceman 批次可作后续集成样本：逐行审计细、SDK 镜像校验全、活文档口径统一、无过度宣称、提交结构干净；风险=漏审根 README/w4a-audit、历史改写策略与 Q112 建议略偏。