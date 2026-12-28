# xmnpu v1.0 最终文档同步方案（Q77，仅可执行方案，不实施）

## 范围与基线
- 基线 main `f0c8ac2`（R127）；worktree `.worktrees/qwen_final_doc_plan`，分支 `qwen/v1-final-doc-sync-plan`。
- 本方案假设 R128/R129 已合入（hash 占位 `<R128>`/`<R129>`），供后续 R130/文档批执行；不假定未合入内容已在 main。
- 不改验收判定/阈值/waiver；不触设备；不 push；仅新增本笔记并提交。
- R128 现分支 `ice/batch-r128`（tip `4079952`）仅新增笔记+guard/QA 硬化，未改 README/release-notes/final-report/toolchain-status；若 R128 后续更新文档，行号会漂移，执行时需复核。R129 待集成 P2-1/Q74/beam 评审/Q75（hash 待填）。

## 逐文件改动表（file:line / 现状 → 建议 / 依赖裁决）

### A. acceptance §0 事实注（notes/xmnpu-v1-acceptance.md）
- 现状：顶部事实注最新 R116@:17，缺 R117–R127；顺序乱（:15 R114、:17 R116、:19 R115、:21 R113；:44 R99 在 :46 R100/:48 R101 前）。
- 建议：在注块顶部（:15 前）插入合并块「R117–R127 离线集成事实注」，最新在前、每轮一行（hash+关键事实+边界）；不重排既有注（保留历史）；追加 R128/R129 占位行。
- 关键证据：R117 `0b2b911`(+`cf7dcee`)；R118 `7d0ac58`（M8N 单窗 PASS 20261229_004200/W2 FAIL 负语义/C8 阻塞）；R119 `b280dff`（W3 单窗 PASS 20261229_020500，W3 PASS≠M2）；R120 `c45838b`（W4a 单窗 PASS 20261229_031000 h1_exact 16384B 逐位）；R121 `f0ad84a`（W4a Q53-P2 修复 34→46/W4b 设计/Q55 字段）；R122 `d09e8f1`（Q56/Q57 审计）；R123 `eb99c4d`（Q58/Q59 int8 QMM per-row a_scale fail-closed）；R124 `6a338cd`（Q60/Q61 形状矩阵+OC>64 bundle 守卫修复）；R125 `a3abcc0`（Route A stock GEMM OC>64 真机单窗 PASS 20261229_070000）；R126 `6a118e5`（Q64/Q65 flatten/batch 主机 34/34+复核）；R127 `f0c8ac2`（Q66/Q67/Q68/M8N 方案/ds flatten+batch/Q69）。
- R128 占位：Q71 flatten/batch 真机单窗复核 PASS、Q72 M1 guard 文案/QA 硬化复核、Q70 精度/CLI 契约备忘（P1-1/P1-2/P2-1 裁决点）、Q73 QA 版本控制方案、ds flatten/batch 真机结果（`6c5b403`）；hash `<R128>` 待填。R129 占位：P2-1 裁决（fail-closed 推荐 vs allow_f16_fallback）、Q74 AGENTS 补丁草案、beam 评审、Q75 验收3审计；hash `<R129>` 待填。
- 边界：仅事实，不改验收判定/阈值；不写「M2 达成/发布就绪/device proven」；strict ULP 仍诊断 Fail。依赖裁决：否（R128/R129 hash 集成后填）。

### B. final-report 事实补注（docs/final-report.md）
- 现状：顶部补注 :5 R116、:7 R118、:9 R119、:11 R120、:13 R121、:15 R127、:17 R126、:19 R125、:21 R124、:23 R123、:25 R122；缺 R117；顺序乱（R116–R121 升序、R127–R122 降序）；均写「待 ff main」但 R116–R127 已合入 main（过期）。
- 建议：补 R117 注（`0b2b911`+`cf7dcee`）；把 R116–R127「待 ff main」改「已合入 main（hash）」（R116 `b107fd2`、R118 `7d0ac58`、R119 `b280dff`、R120 `c45838b`、R121 `f0ad84a`、R122 `d09e8f1`、R123 `eb99c4d`、R124 `6a338cd`、R125 `a3abcc0`、R126 `6a118e5`、R127 `f0c8ac2`）；补 R128/R129 占位注；保留历史事实（仅改状态措辞，不删内容）。依赖裁决：否。

### C. QA 26→30（runner 实为 30 项：主仓 `artifacts/xmnpu/qa/run_local_tests.py` TESTS :22-53，:47-50 新增 p2_tma_probe_m8n/w2/w3/w4a）
- 应改（当前计数声明）：AGENTS.md:47/:48/:112【需批准】；roadmap:63「工具链回归 26/26 保持」+ sdk/xmnpu/notes/xmnpu-general-compiler-roadmap.md:63【需批准，触验收口径】；toolchain-status:49/:344（§16 命令引用「26 项/~35s」「本地 26/26」）；sdk/xmnpu/README.md:1236（SDK 镜像命令引用）；qa-reproducibility.md:1/:3/:7/:11/:24/:45/:58/:59（当前项数/预期/建议）；release-notes:123（复现入口「26 项」）；release-notes:98（R112 数字，保留+注「当前 runner 30 项」）；release-notes:111（条10 补「runner 现 30 项」）；README.md:21（P0 行「QA 26/26」现状描述，建议改「30/30（R128+）」或加注）。
- 保留（历史 Round 记录，不改）：README.md:29/:36/:42/:47/:73/:81/:87 等逐轮验证行；sdk/xmnpu/README.md:16/:23/:29/:34/:48/:58/:66/:91/:103/:109/:119/:127/:133/:143/:157/:167/:179/:197/:213 逐轮验证行；sdk/xmnpu/CHANGELOG.md；toolchain-status:12/:309/:311/:375/:397/:424/:446/:468/:482/:508/:538/:551/:623；final-report:13/:17/:19/:21/:23 逐轮补注与 :413/:426/:431（:431 已注「历史计数」）；release-notes:251（Q30 更新注）；qa-reproducibility.md:32（Q21 25/26→26/26）/:33（R108–R110）。
- 待办/建议（Q73 清单，标待办不实施）：tools/xmnpu_qa_repro.py docstring :3/:5、:56 注释（行号引用 :26-53→:22-53）、QA_TEST_SCRIPTS :59-65 加 4 名、:100 path「26 项」→「30 项」、:103 expected:26→30、:78/:91/:104/:116/:129 scope「qa26」→「qa30」（先确认 test_xmnpu_qa_repro.py 不断言 qa26）、:458 描述；SDK 镜像 sdk/xmnpu/tools/xmnpu_qa_repro.py 同步；验证跑 test_xmnpu_qa_repro.py。runner 入 git（方案 A）本身不实施，defer 到 lead/用户裁决。

### D. AGENTS ULP 措辞（AGENTS.md:14/:78；引用 Q74 `17cc6dd` 草案，需用户批准）
- :14 旧「…≥15 个真实模型真机通过、浮点 ≤1–2 ULP、」→ 新「…浮点按声明 atol/rtol 容差（v1.0 模型级门禁默认 0.02/0.02+已声明特例；严格 ≤1–2 ULP 仅诊断指标，Path A 通用 f32 累加列 v1.x，见 `notes/xmnpu-p4-ulp-fix.md` §0），」（Q74 verbatim）。
- :78 旧「…（f16 目标 ≤1–2 ULP）；」→ 新「…（v1.0 模型级 f16 门禁为声明 atol/rtol Path C，默认 0.02/0.02；严格 ≤1–2 ULP 仅诊断指标，见 `notes/xmnpu-p4-ulp-fix.md` §0 与验收 §0）；」（Q74 verbatim）。
- 若不批准：保留现措辞；release-notes §3 验收2 缺口注（:63）已点明冲突，发布口径仍按 Path C（验收2 PASS），不得把 strict ULP Fail 写成 PASS。若批准：同步更新 release-notes §3 :63 缺口注为「已同步」。依赖裁决：是（用户批准，Q74 P1-2）。

### E. 发布说明 §3/§6 与发布判断（docs/xmnpu-v1.0-release-notes-draft.md）
- §3 现状已正确：验收1 PASS、2 PASS(Path C)、3 PARTIAL、4 PARTIAL；Gate M0 PASS/M1 PASS 5/5/M2 未达/M3 部分/M4 项1 PASS 项2/3/4 PARTIAL；:3「草案，未获最终发布批准」。建议：核对 §3 无过度表述（现无）；加 Q76 审计交叉引用；§7 :168「当前 main tip `6a118e5`」更新为「R127 已合入 `f0c8ac2`；R128/R129 待集成」。
- §6 八条未决策项（性能基线口径/频点策略/是否接受 PARTIAL 发布/Path C 与 AGENTS 措辞统一/真机窗口授权/12-28 复跑 JSON 归档/tinyyolov3 归属/R110 批次范围[已解决]）：保留 §6 为「待决/限制」节；确保 §3/§6 不矛盾；明确这 8 条未决前不得声称「发布就绪」。避免「发布就绪/M2 达成/device proven」。依赖裁决：是（8 条为用户决策；本方案仅规定呈现方式）。

### F. 证据分发/可复现
- ignored artifacts/runner 缺口：release-notes §4 条10（:111）已覆盖 Q26/Q28；qa-reproducibility.md 详述。建议：release-notes §5 复现入口加一行「runner 被 .gitignore:5 忽略，tracked 镜像 tools/xmnpu_qa_repro.py 预检」；可选归档方案（证据 JSON 提交 models/reports/ tracked）属 §6 条6 用户决策，不在本方案实施。
- 「Z 支持」：仓内 notes/docs/README 未找到匹配；标记需 lead/用户澄清含义，不改。依赖裁决：是（澄清）。

## 执行顺序与验证
1. 先 A（acceptance 事实注）→ B（final-report）→ C（QA 计数，需批准项单独批）→ D（AGENTS ULP，需批准）→ E（release-notes）→ F（证据注）。
2. 每步后 `git diff --check`；QA 计数改动后跑 `artifacts/xmnpu/qa/run_local_tests.py` 期望 30/30 PASS（主仓夹具）；qa_repro 改动跑 `tools/test_xmnpu_qa_repro.py`。
3. SDK 镜像同步以根为源（root→SDK），`cmp` 校验字节一致；防 SDK 快照反向覆盖根 README/文档（同步方向单向 root→SDK）。
4. 验收判定/阈值/waiver 零改动核对（`git diff` 不含判定行）；不触设备、不 push。

## 待用户裁决项
1. AGENTS.md:14/:78 ULP 措辞统一（Q74 草案，v1.0 前必须）。2. AGENTS.md:47/:48/:112 与 roadmap:63 QA 26→30。3. qa_repro.py 清单+SDK 镜像更新（Q73 待办）。4. runner 入 git 方案 A 与否。5. 验收3 性能口径（是否执行同精度设备 A/B/手写基线）。6. 是否接受 PARTIAL 发布 v1.0。7. M2 纳入 v1.0 或延后 v1.x。8. 证据归档（12-28 复跑 JSON/候选A/AB2b 是否入 git）。9. 「Z 支持」含义澄清。