# xmnpu v1.0 最终文档替换草案（Q81，可直接粘贴，未实施）

> 基线 main `434805e`（R128，2026-12-29）。R129（P2-1 `f37a0d0`/Q74 `17cc6dd`/beam 评审 `711043d`/Q75 `078f186`）未入 main，相关行用 `<R129>` 占位。本笔记仅草案：主机离线、未触设备、未 push、未改任何已有文件/代码/验收/`.gitignore`。
> 标记：`[可立即应用]`=纯状态/事实修正（不改判定/阈值/硬约束/发布措辞）；`[待用户批准]`=触 AGENTS/验收口径/`.gitignore`/发布判定（见末 D1–D9）。

## 1. README.md（根）与 sdk/xmnpu/README.md
- README.md:21（P0 行「QA 26/26」）→[待用户批准 D2] 改「QA 30/30（R128+；runner 30 项、gitignored 未入库，见 notes/xmnpu-v1-local-qa-versioning-proposal.md）」。逐轮历史「QA 26/26」（:35/:42/:48/:53/:68/:69/:79 等）保留不改。
- README.md:25-29（R128 节）→[可立即应用] 节末追加「R129 待集成（P2-1 f32 fail-closed/Q74 AGENTS 补丁草案/beam 评审/Q75 验收3 审计），`<R129>`；合入后刷新本节与 QA 计数。」
- README.md:19 后新增 SDK 定位声明→[可立即应用] 粘贴 Q79 草案：「> 本 SDK 为逐轮同步快照（非单一最终快照），含 tools/notes/docs/src 镜像。模型、golden、QA runner 与设备证据在主仓 gitignored 的 models/ 与 artifacts/，不随 SDK 分发。SDK 内单独可用 tools/xmnpu_compile.py 编译用户提供的 ONNX（opset 13–17 子集、静态 shape）；完整 e2e/guard/QA 复现需主仓工作区（mlvenv+models/prepared+models/golden+artifacts/xmnpu）。打包用 git archive 或排除 artifacts/，避免带出 ignored 产物。」
- README.md:86（payload-dumper-go）→[可立即应用] 追加「payload-dumper-go 文件为非主线工具，仅保留历史，不属 xmnpu SDK 交付；是否移除待 lead/用户决定。」
- sdk/xmnpu/README.md:1（标题「Round 65」过期）→[可立即应用] 改「# xmnpu 自研内核编译器 / 汇编器 / 图工具链（SDK 逐轮同步快照 · 当前 main 434805e/R128，2026-12-29）」；标题后新增快速开始/定位节，粘贴同一 Q79 定位声明（根/SDK 一致）。
- sdk/xmnpu/README.md:107（payload-dumper-go）→[可立即应用] 同根 README 注。

## 2. AGENTS.md【整节待用户批准，R130 前不要改】
- :14→[待用户批准 D1] Q74 §4 verbatim：旧「…浮点 ≤1–2 ULP、」新「…浮点按声明 atol/rtol 容差（v1.0 模型级门禁默认 0.02/0.02+已声明特例；严格 ≤1–2 ULP 仅诊断指标，Path A 通用 f32 累加列 v1.x，见 notes/xmnpu-p4-ulp-fix.md §0），」
- :78→[待用户批准 D1] Q74 §4 verbatim：旧「…（f16 目标 ≤1–2 ULP）；」新「…（v1.0 模型级 f16 门禁为声明 atol/rtol Path C，默认 0.02/0.02；严格 ≤1–2 ULP 仅诊断指标，见 notes/xmnpu-p4-ulp-fix.md §0 与验收 §0）；」
- :47/:48/:112（QA 26）→[待用户批准 D2] :47「本地 QA 26/26（或更新后的全量清单）」→「本地 QA 30/30（或更新后的全量清单）」；:48「26 项」→「30 项（R128+）」；:112「当前 26 项」→「当前 30 项（R128+；runner gitignored，见 notes/xmnpu-v1-local-qa-versioning-proposal.md）」。
- :83「控制 274MB 体积」→[待用户批准]（硬约束文件）「控制体积（当前实测 tracked 24.6MB/disk 289MB，见 notes/xmnpu-v1-sdk-package-smoke.md）」。

## 3. notes/xmnpu-general-compiler-roadmap.md
- :63「工具链回归 26/26 保持」→[待用户批准 D2，触验收口径]「工具链回归 30/30 保持（R128+ runner 30 项）」。
- :113（274MB）→[可立即应用] 已有 Q24 更正注，无需改；如统一口径可追加「（Q79 实测 2026-12-29：tracked 1010 文件/24,560,422 B；disk 1742 文件/302,973,785 B）」。
- sdk/xmnpu/notes/xmnpu-general-compiler-roadmap.md:63→[待用户批准 D2] 与根同步（root→SDK 单向）。

## 4. notes/xmnpu-v1-acceptance.md（不改判定）
- :3 更新时间→[可立即应用] 改「更新时间：2026-12-29（Round 128 已入 main 434805e；R129 待集成）」。
- 注块顶部（:13 R114 前）插入→[可立即应用]「R117–R128 离线集成事实注」合并块（每轮一行、最新在前、hash+关键事实+边界；R129 占位行 `<R129>`：P2-1/Q74/beam 评审/Q75）。不重排既有注（保留历史）。
- :4 Path C 注后追加当前状态→[可立即应用]「当前集成状态：R127 `f0c8ac2`、R128 `434805e` 已入 main；R129（P2-1/Q74/beam 评审/Q75）待集成。验收 3 仍 PARTIAL、验收 4 PARTIAL，Gate M2 未达/M3 部分/M4 项 2–4 PARTIAL；本注不改变任何判定。」

## 5. docs/final-report.md（+ sdk/docs/final-report.md 镜像）
- :3「README.md（Round 110 节）」→[可立即应用] 改「README.md（Round 128 节与当前验收）」。
- :5/:7/:9/:11/:13/:15/:16/:19/:21/:23/:25/:27「未 ff main/待 ff main」→[可立即应用] 统一改「已合入 main（hash）」：R116 `b107fd2`、R118 `7d0ac58`、R119 `b280dff`、R120 `c45838b`、R121 `f0ad84a`、R122 `d09e8f1`、R123 `eb99c4d`、R124 `6a338cd`、R125 `a3abcc0`、R126 `6a118e5`、R127 `f0c8ac2`、R128 `434805e`。
- 补 R117 注（`0b2b911`+`cf7dcee`）与 R129 占位注→[可立即应用]。
- 顶部追加当前事实补注→[可立即应用] 粘贴「当前事实（2026-12-29，R128 基线 434805e）：R117–R128 已入 main，R129 待集成；QA 30/30（runner 30 项、gitignored）；验收 1/2 PASS、3/4 PARTIAL；Gate M0/M1 PASS、M2 未达、M3 部分、M4 项 2–4 PARTIAL；不宣称发布就绪。」
- :419（274MB 交付行）→[可立即应用] 追加「（2026-12-18 时点旧值；当前实测 tracked 24.6MB/disk 289MB，见 Q79）」。
- :390–404（§15 可复现路径/§15.1/§15.2 旧 SDK 快照 86 文件 1.1MB）→[可立即应用] 不改历史，§15 顶部加注「（历史快照；SDK 当前 1010 tracked 文件/24.6MB）」。
- SDK 镜像 sdk/docs/final-report.md 缺根 :3-28 顶部注→[可立即应用] 同步根顶部注至镜像（root→SDK 单向，cmp 校验）。

## 6. docs/xmnpu-v1.0-release-notes-draft.md（+ sdk/xmnpu/docs 镜像，逐字节一致）
- :3 状态行→[可立即应用]「R116…未 ff main/R117…未 ff main」改「R116–R128 已合入 main（当前 tip 434805e/R128）；R129 待集成」。
- §3 批次表→[可立即应用] 补 R113–R128 进展行与 R129 占位行 `<R129>`（P2-1/Q74/beam 评审/Q75）。
- §5 限制表→[可立即应用] 加一行「QA runner 与设备证据在 gitignored artifacts/，不随仓分发（复现需主工作区，见 notes/xmnpu-qa-reproducibility.md）」。
- §6 决策清单→[可立即应用] 保留项 8「已解决」；补 Q78 D1–D9 交叉引用；保留「8 条未决前不得声称发布就绪」。
- §7 :168 标题→[可立即应用] 改「批次索引与合入状态（R109–R128）」。
- §7 :170→[可立即应用]「R118–R126 已集成入 main（当前 main tip 6a118e5）」改「R118–R127 已合入 main（R127 `f0c8ac2`）；R128 已合入 main `434805e`（当前 main tip）；R129 待集成 `<R129>`」。
- 「C box>1/B 窗口」陈述（:14 R127 注等）→[可立即应用] 保留（仍阻塞、正确，无需改）。
- 改后同步 sdk/xmnpu/docs/xmnpu-v1.0-release-notes-draft.md 并 cmp 逐字节一致→[可立即应用]。

## 7. notes/xmnpu-toolchain-status.md（最小补丁）
- :49（§2 可复现命令）「26 项，~35s」→[可立即应用] 改「30 项，~38s（R128+；历史轮次 26 项见各轮记录）」。（:344 当前状态已 30/30，无需改。）
- R128 事实已在 §182（:3431，本批已同步），无需新增；§182 末追加 R129 占位行→[可立即应用]「R129 待集成：P2-1 f32 直调 fail-closed（`f37a0d0`）/Q74 AGENTS 补丁（`17cc6dd`）/beam 评审（`711043d`）/Q75 验收3 审计（`078f186`）；合入后在此补事实注。」
- 旧待合入列表：本文件无显式待合入列表（R109–R115 合入事实在 release-notes §7 与各轮节），保留不改；性能 3 仍 PARTIAL 与 release-notes §3/acceptance §0 一致（无过强措辞），无需改。

## 8. QA 版本控制/Q73 待决项（README「QA 30/30 但 runner ignored」声明，不实施入库）
- README.md（或 sdk/xmnpu/README.md）追加→[可立即应用]「QA 当前 30/30（R128+）；但 QA runner `artifacts/xmnpu/qa/run_local_tests.py` 被 gitignored（.gitignore:5），未入库，干净检出无法复现 QA；复现需主工作区。runner 入库（Q73 方案 A）待 lead/用户裁决，本批不实施。」notes/xmnpu-v1-local-qa-versioning-proposal.md 为方案笔记非状态声明，无需改。

## 9. 证据分发声明（D7 待用户决策，两版；不可默认写「已归档」）
- ①维持 ignored+manifest（方案 A，未批准时默认）→[可立即应用] 粘贴「证据（12-28 复跑 JSON/候选 A/AB2b/M8N/W2/W3/W4a/QA runner）均在 gitignored artifacts/，不随仓分发；复现需主工作区（见 notes/xmnpu-qa-reproducibility.md）。如需归档，以 manifest（SHA+快照日期+生成命令）为索引，原始产物需设备重跑复原。」
- ②若用户批准 tracked 最小 JSON 集→[待用户批准 D7] 粘贴「证据归档至 models/reports/evidence_archive_20261229/（tracked，~20 文件/0.17–0.42 MB，manifest+摘要 JSON）；原始产物仍在 artifacts/（ignored）。归档为快照，SHA 随复跑过期，须注明快照日期与生成命令。」
- 不可默认写「已归档」：D7 批准前，所有发布声明用①措辞，不得写「证据已归档/随仓分发」。

## 10. notes/xmnpu-v1-perf-evidence-final-audit.md（R129 `078f186`，未入 main）验收 3 措辞反映
- 该文件为 R129 产物（未入 main）。其结论「验收 3 仍 PARTIAL、现有证据不足以改判」已被 release-notes §3 与 README R128 节正确反映（Q76 确认无过强措辞）→[可立即应用] 无需替换；可选交叉引用（加 release-notes §3 或 README）→[可立即应用]「验收 3 证据审计见 notes/xmnpu-v1-perf-evidence-final-audit.md（Q75 `078f186`）：受控同精度设备 A/B 未执行，mnist/googlenet 仅协议验证，验收 3 仍 PARTIAL。」

## 不能未批准就改的清单（D1–D9，Q78 决策表）
- D1 AGENTS.md:14/:78 ULP 措辞统一为 Path C（Q74 草案）——需用户批准。
- D2 QA 26→30 计数校准（AGENTS:47/48/112、roadmap:63、README:21）+ runner 入库（方案 A）——硬约束/验收口径/`.gitignore`，需用户批准。
- D3 验收 3 性能口径：是否执行同精度设备 A/B（Q22 协议）——需设备窗+用户批准。
- D4 是否接受 PARTIAL 状态发布 v1.0——用户决定。
- D5 M2 是否纳入 v1.0 或延后 v1.x——用户决定。
- D6 R1c runner 是否改默认——用户决定（默认保持 opt-in）。
- D7 证据归档/分发（方案 A ignored+manifest vs tracked 最小 JSON 集）——需用户批准。
- D8 M8N 固定几何 opt-in 是否入 v1.0——用户决定（默认延后）。
- D9 「Z 支持」含义澄清——需 lead/用户澄清；澄清前发布声明不写「Z 支持」。

## R129 合成后需刷新的事实
- `<R129>` 占位→实际 hash（P2-1 `f37a0d0`/Q74 `17cc6dd`/beam `711043d`/Q75 `078f186` 及集成提交）。
- acceptance §0 事实注 R129 行；final-report R129 补注；release-notes §3 批次表 R129 行与 §7 main tip；README R129 节；toolchain-status §182 R129 占位行。
- 若 D1/D2/D7 批准：分别落地 AGENTS.md:14/:78 Path C（+release-notes §3 验收 2 缺口注改「已同步」）、QA 26→30（AGENTS/roadmap/README/release-notes + qa_repro.py 清单+SDK 镜像）、证据分发声明切②版（models/reports/evidence_archive_* 实建）。
- P2-1 f32 直调 fail-closed：合入后 toolchain-status/README 补「f32 直调 fail-closed」事实（R129 `f37a0d0`）。