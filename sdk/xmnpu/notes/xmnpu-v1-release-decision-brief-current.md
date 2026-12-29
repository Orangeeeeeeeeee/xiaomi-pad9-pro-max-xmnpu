# v1.0 发布决策简报（当前刷新）— Q138

> **后续（2026-12-29 20:48）**：用户 m06165 已就 D1/D2/D3/D4/D5/D7/D9 作出选择（见 `notes/xmnpu-v1-decisions-20261229.md`），本表为决策前审计与建议，最终以用户选择为准；D6 由 lead 决定保持 opt-in，D8 已由 m06037 解决。

> 基线 main `4a1c3a4`（R152），刷新 Q78 简报 `notes/xmnpu-v1-release-decision-brief.md`（f0c8ac2）已过时部分。用户口径：m06037 接受固定 M8N 口径恢复 v1.0 收尾；m06044 广义 AB2 纳入 v1.x（R151 `e154164`，`notes/xmnpu-v1x-ab2b-plan.md`）。

## 1. 决策表（★=推荐）
| ID | 状态 | 待决问题 | 选项 | 影响/精确改动点 | 不裁决最保守 |
|---|---|---|---|---|---|
| D1 | 未决（用户） | AGENTS ULP 措辞与 roadmap §0 Path C 冲突 | ★改 :14/:78 为容差口径（§2 草案）；或保留旧措辞 | AGENTS.md:14、:78；不改验收阈值 | 保留并注记冲突 |
| D2 | 部分已解决 | QA 计数 26→30 与 runner 可复现 | ★批准 AGENTS:47/:48/:114、roadmap:63→30；runner 选项 A（入库）或 ★C（保持 ignored+文档化复现命令） | AGENTS.md:47/:48/:114、roadmap:63；release-notes:134、README:374 已修（R152） | 保留 26 措辞并注记过时 |
| D3 | 未决（用户） | 是否开 v1-perf 设备窗 | ★不开窗维持 PARTIAL；或同设备同精度 A/B 单窗（§4） | 需 D3 批准+lead GO；验收 3 维持 PARTIAL | 不开窗 |
| D4 | 未决（用户） | 发布口径 | ★按草案发布并注明验收 3/4 PARTIAL、M2 未达；或先补 M2 再发布 | docs/xmnpu-v1.0-release-notes-draft.md | 不发布 |
| D5 | 未决（用户） | M2 是否延后 v1.x | ★延后至 v1.x（广义 AB2 X0–X4 已规划）；或先补 M2 | roadmap §P2、v1x 计划 | 延后 |
| D6 | lead 可定 | R1c 默认 | ★保持 R1c opt-in/默认 R2（无设备证据改默认） | tools/xmnpu_perf_ab.py 默认 | 维持现状 |
| D7 | 未决（用户） | 证据 JSON 归档 | ★保持 ignored（Q80 manifest 方案 A）；或 tracked 小摘要 JSON | .gitignore、artifacts/xmnpu | 保持 ignored |
| D8 | 已解决 | 固定 M8N 口径 | 用户 m06037 已接受；Q136 `0a902b2`/R150 `9803053` 审计闭合 | notes/xmnpu-p2-ab2b-completion-audit.md | — |
| D9 | 未决（用户） | “Z 支持”含义不明 | ★用户澄清（acceptance/README/docs 无 Z 匹配）；或从发布声明移除 | 发布声明措辞 | 不写“Z 支持” |
## 2. D1 精确补丁草案（需用户批准；不改变验收阈值）
- AGENTS.md:14「浮点 ≤1–2 ULP」→「浮点满足 roadmap §0 容差口径（默认 atol/rtol 0.02/0.02；mobilenetv2 0.05；candy/mosaic 0.6 特例）；严格 ≤2 ULP 仅作诊断参考」。
- AGENTS.md:78「（f16 目标 ≤1–2 ULP）」→「（f16 容差按 roadmap §0：默认 atol/rtol 0.02/0.02，特例见 §0；严格 ULP 仅诊断）」。
- 与 roadmap:17（§0 正确性）Path C 一致；不改验收 PASS/PARTIAL 判定与阈值。

## 3. D2 需用户批准的精确行
- AGENTS.md:47「本地 QA 26 项」→「30 项」；:48「QA 26/26」→「30/30」；:114 注释「当前 26 项」→「当前 30 项」；roadmap:63「工具链回归 26/26 保持」→「30/30 保持」。
- 已修（R152 `5602b70`）：release-notes:134（QA 30 项）、README:374（30/30、notes 606/609）；README:21 历史 P0 描述含 QA 26/26（历史快照，可保留）。
- runner 可复现：A=修 gitignore 夹具使 `artifacts/xmnpu/qa/run_local_tests.py` 入库（干净检出可复现，Q73 方案）；★C=保持 ignored+在 release-notes 文档化复现命令（改动最小）。
## 4. D3 最小范围（需 D3 批准）
- 不开窗：验收 3 维持 PARTIAL，发布声明用 PARTIAL 口径（见 D4）。
- 单窗 A/B：同设备同精度；mnist base-vs-base（既有，−5.29% 单次噪声，not_evaluated）+ googlenet tileir off/on（既有，中位 4658.4 vs 4705.6ms +1.01%，噪声内/覆盖 1.08–1.57% 节点/未控频/单窗）；频点可控（/dev/npu_freq_qos_min hold 需 root 可回退）；证据入 artifacts（ignored）。最小取证 6 步见 `notes/xmnpu-v1-perf-evidence-final-audit.md`（Q75）。
## 5. 未决清单 / 零风险工作 / 不可写重申
- 待用户：D1、D2（AGENTS/roadmap 行+runner 选项）、D3、D4、D5、D7、D9；push 需新授权。lead 可定：D6、D2 非 AGENTS 文档同步、AB2b 任务树收口。
- 零风险 docs-only 可继续：本简报 SDK 镜像同步、ledger 尾、AB2b 任务树收口注记（README 计数已 R152 校准）。
- 不可写重申：不得写“发布就绪”；不得把验收 3/4 PARTIAL 改 PASS；不得宣称 M2/M3 达成；不得宣称严格 ULP 达标；不得宣称通用 GEMM/C box2/f10/窗口上限达成（仅固定 M8N 口径）。
## 6. 建议问用户的问题
1. D1：批准 AGENTS:14/:78 改为 Path C 容差口径？（★是 / 否保留）
2. D2：批准 AGENTS:47/:48/:114+roadmap:63→30？runner 选 A 还是 ★C？
3. D3：开 v1-perf 同设备同精度 A/B 单窗？（★否，维持 PARTIAL）
4. D4/D5：按草案发布（注明 PARTIAL/M2 未达）+ M2 延后 v1.x？（★是）
5. D9：“Z 支持”指什么？（澄清或从声明移除）

_最后更新：2026-12-29（Q138；基线 main `4a1c3a4` R152；主机只读刷新，未触设备、未 push、未改其他文件）。_
