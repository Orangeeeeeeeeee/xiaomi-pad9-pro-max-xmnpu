# R140 文档/SDK 同步与口径审计（主机只读）
基线：main af550b1；R139=dbedca0，R140=2c24b72+e9bb56b；Q113=cb1fa90/Q114=b5a41ec/Q115=84eeb03/Q116=af550b1(仅测试)；Q117 待集成。worktree 干净，仅新增本笔记，未触其他文件。

## 结论：PASS（附需修项）
Q113/Q114/Q115 文档修改在 main 完整；未触保护文件；无高风险回归。需修项均为已记录口径残留与 P0-B2' 结果缺口，非 R140 引入。

## 已同步项
- Q113/Q114/Q115 笔记在 main：p0b2-final-review.md、p3-r139-docs-review.md、p0b2-softitems-review.md。
- 实现笔记同步 p0b2-implementation.md（2c24b72，plan SHA→fc939bff，Q113⑤ 旧 SHA 已修）。
- M8N 口径：README.md:106-108、w4a-result-audit.md:57 经 e9bb56b 更正为「探针专用/opt-in、非生产默认，通用 GEMM 默认 Route A」。
- SDK：R139 同步 sdk/xmnpu/{CHANGELOG,README,docs/final-report,docs/release-notes-draft,11 notes}，14 镜像字节一致；README/CHANGELOG 就地编辑、历史保留。
- Q116 仅测试：af550b1 只改 test_xmnpu_p2_tma_probe_p0b2.py(+96,5 用例,44/44,SHA 不变)，符合测试不动文档/计数口径，无文档需随之改。

## 缺失/陈旧项（需后续补，非 R140 回归）
- SDK notes 镜像缺：p0b2-{implementation,final-review,softitems-review,design-review,prime-design-review,safety-review}.md、p3-r139-docs-review.md、prod-alt-dispatch4.md、dispatch4-review.md、m8n-status-audit{,-review}.md、p0b-next-design.md、completion-gap-plan.md、tma-f00-f10-window-evidence-matrix.md。
- SDK 镜像陈旧：sdk/xmnpu/notes/w4a-result-audit.md 与根不一致（根 :57 已更正，SDK 未同步）。
- SDK tools 镜像缺：sdk/xmnpu/tools/ 无 p0b2 任何文件（根有 test_/xmnpu_/xmnpu_..._run.py 三件）；R139 未触 sdk/xmnpu/tools。
- 残留旧 M8N 措辞（低优先，Q114 已记，文件头 :3 有 R139 更正注）：w3-design.md:84/98/105、w4b-design.md:7、completion-gap-plan.md:38。

## 高风险/口径
- QA 26 vs 30：实际 runner=30；权威 30（README:31/47/62/67/68、implementation:34、release-notes:15）。AGENTS.md:47/48/114 与 roadmap:63 仍 26——但为保护文件且 pre-existing（AGENTS 末次 cd9ffd2、roadmap a67c175，早于 R139），非 R140 引入；README:62 已记 26→30 同步留 Q73 决策。列口径残留，非本批回归。
- P0-B2' 结果缺口：真机单窗已出（box2_spill/FROZEN；row2 +1 NaN；rows0..1 H1 精确；rows3..7 sentinel；不重试），main 无设备结果笔记（仅 p0a-v1/p0b/p0d-b8），probe-ledger 无 P0B2；implementation:42-43 未解项已被新事实解决而未更新。需后续补记。
- 保护文件：R139/R140 未触 AGENTS/roadmap/acceptance/QA runner/阈值守卫（runner 未入库）。✓ 无高风险误改。

## 低优先建议
补 SDK notes/tools 镜像与 w4a SDK 同步；逐行清理残留 M8N 措辞（已有头部注，非紧急）；AGENTS/roadmap QA 26→30 属保护文件须 lead/用户裁决（Q73），本批不改。

## Q117 / pending
Q117（p0b2-test-review.md，复核 Q116 5 用例 PASS）未合 main，标注 pending、不计 main 缺失；其遗留（pull 失败路径、超长输出无测试、missing_row 死支）待集成后处理。D1–D9 仍待决策（各文档一致），非冲突。