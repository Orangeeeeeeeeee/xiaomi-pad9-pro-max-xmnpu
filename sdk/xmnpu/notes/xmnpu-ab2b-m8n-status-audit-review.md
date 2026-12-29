# P2-AB2b M8N 状态审计复核（Q112，主机只读）

> 2026-12-29；本地 Qwen 子代理，主机只读/离线；不触设备/adb/NPU、不改源码/工具/guard/阈值/现有笔记、不 push；仅新增本笔记。基线 `44a656e`（含 Q111）。复核 Q111 `notes/xmnpu-ab2b-m8n-status-consistency-audit.md`（32 行）。口径：Q105（main `ae40a12`，不在本基线）+ Q110（`1e37fd5`，在基线内）。

## 1. 结论
- Q111 总体准确可用：高 23+中 4 计数正确；抽查 41 处引文行号/内容全部匹配 44a656e，无漂移；"无需改"分类合理（rowfallback-closure:5,120、r60:7、v1-acceptance:1269、codegen-audit:39 均指"未改生产行为"非"M8N 默认"）；两项声明成立——roadmap/v1-acceptance 无任何 M8N 提及、guard :861/:868/:4685 均 probe 语境、全仓无"AB2 已完整/全部解决/M2 达成"正向声明；R127+ 注（final-report:15、release-notes:22、README:67）已写"Route A 仍默认"。
- 漏项 4 处 + 表述瑕疵 1 处（见 §2）；Q105 文件不在本基线（`ae40a12` 非 `44a656e` 祖先，仅在 main/beam-r138/ice-r139/qwen-m8n-production-gap 分支），Q111 引 Q105 §1/§3/§5 仅能经 Q110 转述核实。

## 2. 引文抽查（正确/漂移/漏项）
- 正确 41/41，无漂移：probe-ledger:177,205,234,235,237,250；toolchain-status:3335,3346,3357；tma-field-hypotheses:11,48；compiler-production-gaps:72,95；completion-gap-plan:41,43；w3-result-audit:80；tma-f00-f10:38；r121:24；final-report:9,11,13,15；release-notes:17,18,20,22；README:67,105,108；CHANGELOG:108；prod-alt-dispatch4:18；p0b-next-design:42；w4a-prerequisites:87；w4a-safety-audit:58；rowfallback-closure:5,120；r60:7；v1-acceptance:1269；codegen-audit:39；p0b-device-result:3,55。
- 漏项（Q111 未列，建议补入；均有 SDK 镜像需同步）：
  - `notes/xmnpu-p2-ab2b-w3-design.md:8`"生产可用路径已由 M8N 真机 PASS 提供"——结论位断言生产可用，与 Q105 矛盾；建议归高（或中）。
  - `notes/xmnpu-p2-ab2b-p0-design-pack.md:57`"未解码时 M8N 仍为安全默认"——规划位断言；建议归中。
  - `notes/xmnpu-p2-ab2b-compiler-production-gaps.md:56` 节标题"§3 安全默认路径 M8N 接入方案"——与已列 :72/:95 同文件，顺手改"候选路径"。
  - `notes/xmnpu-p2-ab2b-w4b-design.md:21`"A. M8N 生产化（推荐）"——与已列 probe-ledger:234 同类，按 Q111 中类逻辑应补。
- 瑕疵：Q111:24 对 completion-gap-plan:43、p0b-device-result:3,55 的"已写受控单窗探针/非生产/禁止写入验收"描述非该行原文（:43 为"AB2b 全解必须项"清单、:3 为审批头、:55 为单窗边界），但该行确无 M8N 默认断言，"无需改"分类正确。

## 3. R139 最小执行建议
- 直接改（活文档/当前状态载体）：toolchain-status:3335,3346,3357；final-report:9,11,13；release-notes:17,18,20；README:105,108；CHANGELOG:108；probe-ledger:235,237,234；prod-alt-dispatch4:18（Q110 已标记待改）。统一口径=Q111 §4（M8N 探针专用/opt-in 候选、非生产默认；通用 GEMM 默认 Route A；M2 未开始）。
- 加 2026-12-29 更正注（历史批次/审计/设计快照，不改写原文）：tma-field-hypotheses:11,48；compiler-production-gaps:56,72,95；completion-gap-plan:41；w3-result-audit:80；tma-f00-f10:38；r121:24；p0b-next-design:42；w4a-prerequisites:87；w4a-safety-audit:58；及漏项 w3-design:8、p0-design-pack:57、w4b-design:21。
- 不应改：AGENTS/roadmap/v1-acceptance 阈值判定（本无 M8N 提及）；Q101/D1–D9、QA 26→30（m8n-guard-qa-hardening M1 收尾，待用户/lead）；guard 注释（probe 语境正确）；R127+ 集成注（已正确）；probe-ledger:177,205,250 等已正确者。
- SDK 镜像：8 个被引文件有逐字节镜像（行号一致），修正后须重同步并 cmp 校验；4 个被引文件无镜像（completion-gap-plan/tma-f00-f10/prod-alt-dispatch4/p0b-next-design），Q111"同名行同步"对其不适用，勿误建镜像；漏项 4 文件均有镜像需同步。
- 提交拆分：①活文档状态位修正 ②历史快照更正注 ③SDK 镜像再同步；或按 lead 偏好合并为单提交。
- 风险：改写旧笔记致历史证据失真（单窗 PASS/SHA 记录）→ 一律更正注保留原文；修正后行号漂移 → 镜像与交叉引用（如 ledger:235→field-hypotheses）同步重算；Q105 不在基线，勿以基线外内容作断言依据；勿触 guard/阈值/验收判定（回归底线）。

## 4. 边界
仅新增本笔记；未改任何现有文件/代码/guard/阈值；未触设备/adb/NPU；未 push；worktree clean（除本笔记）。