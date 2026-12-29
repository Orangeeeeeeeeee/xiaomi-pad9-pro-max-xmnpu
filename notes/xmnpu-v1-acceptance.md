# xmnpu 通用编译器 v1.0 验收对照、已知限制与最终文档要点

> 更新时间：2026-12-29（Asia/Shanghai，当前 main `334fd8d`/R156；R157 最终发布同步中）。历史：2026-12-28 15:35 Round 108 Q15 P1 rank-3 Transpose NCL `[N,C,L]` ↔ NLC `[N,L,C]`（`perm=[0,2,1]`）零拷贝逻辑重标注主机 lowering 集成（78/78，最大误差 0.017662）与文档/SDK 同步；Round 107 Q14 P1 rank-4 NCHW `[N,C,H,W]` Pad 主机 lowering 扩展 `mode=edge` 与 `constant_value!=0`（仅空间 H/W）集成（49/49，最大误差 0.000976562）与文档/SDK 同步；Round 106 Q13 P1 rank-3 NCL `[N,C,L]` Pad 主机 lowering 扩展 `mode=edge` 与 `constant_value!=0`（仅 L 轴）集成（120/120，最大误差 0.009470）与文档/SDK 同步；Round 105 Q12 P1 rank-3 NCL `[N,C,L]` 长度轴 ReduceProd 主机 lowering 集成（复用 `xmnpu_ops.reduce`，171/171，全用例最大误差 0.0256348）与文档/SDK 同步；Round 104 Q11 P1 rank-3 NCL `[N,C,L]` 长度轴 ReduceMean/Sum/Max/Min 主机 lowering 集成（复用 `xmnpu_ops.reduce`，460/460，全用例最大误差 0.00446606）与文档/SDK 同步；Round 103 Q10 P1 InstanceNormalization rank-3 NCL（1-D）主机 lowering 集成（lift 复用 rank-4 `H=1,W=L`，f16 静态，45/45）与文档/SDK 同步；Round 102 Q9 P1 Gemm rank-2 transA=1 动态 A 主机 lowering 集成（图输入/上游 op 输出 f16，运行时 copy2d 转置物化复用 rank-2 路径）；Round 101 Q8 文档计数校验工具集成（只读计数工具 `tools/xmnpu_doc_counts.py` + 15 项测试）与 ULP smoke 测试环境缺陷修复（仅测试健壮性）；Round 100 Q7 设备队列证据整理集成（只读校验脚本 `tools/check_device_queue_evidence.py` + 12-26 复跑记录；非新设备实验）与 R99 计数笔误更正；Round 99 P1 Gemm transA=1 常量 A 主机 lowering 集成；Round 98 P1 rank-3 NCL Pool1d dilation/ceil_mode 主机 lowering 集成；Round 97 P1 rank-3 NCL Softmax + Resize 主机 lowering 集成与 `_expand_resize_nearest` 修正；Round 96 P1 rank-3 NCL 逐点常量位置/批次广播主机 lowering 集成；Round 95 P1 rank-3 NCL Slice/Split 主机 lowering 集成；Round 94 P4 证据矩阵 + 严格 ULP 诊断只读工具集成 12-28 08:50；Round 93 P1 rank-3 NCL Concat 主机 lowering 集成 12-26 19:00）· 原稿：kc-ir（task-99）· 本轮：flash/integrate-r108（Round 108）
> **2026-12-28 ULP 验收口径裁定（Path C；用户 m27439 授权 lead 抉择）**：v1.0 浮点模型级门禁采用声明的 atol/rtol（默认 0.02/0.02；mobilenetv2 0.05、candy/mosaic 0.6 为已声明特例）；严格 ≤2 ULP 作为诊断指标保留（`tools/xmnpu_ulp_report.py`；当前全量 strict Fail、atol 门禁 Pass，不隐藏），不再作为 v1.0 发布阻断；Path A 通用 f32 累加 conv（预计 8–15 轮）列为 v1.x，Path B 不可行。自本裁定起验收 2 状态为 **PASS（Path C 口径）**，验收 3/4 仍 PARTIAL，Gate M2/M3/M4 状态不变；旧注中“Path A/C 待确认”“验收 2/3/4 PARTIAL”为历史快照。详见 `notes/xmnpu-p4-ulp-fix.md` §0。

> **2026-12-29 R152 事实注（Q137 审计与 R137–R151 收口；不改变验收判定/阈值/门禁/ULP 口径）**：AB2b 按固定 M8N 口径四维完成（Q136 `0a902b2`；R149 主机闭环：CLI 真实 A/B、`input.bin`、非有限值/B 不一致、57/57 测试；M8N 8 行设备证据 `20261229_004200` 经 SHA 迁移，无需新窗；C box2/f10/窗口上限/通用 GEMM 仍 [未证/非阻断]）；探针1（dispatch4）单窗 PASS 仅证 4 行/G3（n=1，不证 C box2）。用户 m06037 已接受固定 M8N 口径并明确 C box2/通用 GEMM 延后非阻断，v1.0 恢复收尾；v1.x 更新计划已纳入广义 AB2（R151 `e154164`，用户 m06044；不阻断 v1.0）。D1–D9 仍待用户/lead 决策；v1-perf 设备窗待 D3 批准；发布措辞维持草案+限制。Q101/Q137 文档缺口可继续同步，本注不改验收 1/2 PASS、3/4 PARTIAL、Gate M2 未达/M3/M4 部分。

> **2026-12-29 用户裁定（m06165）**：D1 AGENTS 浮点验收统一 Path C 容差口径、严格 ≤2 ULP 仅诊断；D2 QA 26→30（runner 保持 ignored+命令文档化）；D3 批准 v1-perf 同设备同精度单窗 A/B（结果未出前不写 PASS）；D4 接受 v1.0 草案+明确限制（验收 1/2 PASS、3/4 PARTIAL、M2 未达、M3/M4 部分）；D5 M2 延后 v1.x；D6 R1c 保持 opt-in/默认 R2；D7 小体积报告 JSON 入 `models/reports/`（其余证据保持 ignored）；D8 固定 M8N 入 v1.0；D9 “Z 支持”=清晰诊断/错误处理，并入验收 4 覆盖、不单列。本注不改变现有验收判定/阈值，发布仍为草案，最终发布/push 需另行授权。

> **2026-12-29 R155 D3 同精度设备 A/B 结果（不改变验收 3=PARTIAL）**：googlenet f16 tileir off/on 单窗 PASS（ds `9b67a7f`，2 warmup+6 timed=n=3/臂，交替顺序、ambient 440MHz 不控频、R1c runner `e3fd69a2…`）；8 run 输出 sha 全为期望 `0ee0d6f4…`、max_abs 4.986e-4/6ULP/fail_count=0；median total 4592.996→4732.074 ms（+3.03%），但 pair 符号不一致且组内极差≥中位差→噪声级，不宣称退化/提升；tileir 57 ops/57 nodes/fallback 0（约 1.08% 节点）；单窗 n=3、ambient 无控频、无手写/ORT GPU/xnnl 同图同精度基线，按 D3/D5 **验收 3 仍维持 PARTIAL**；见 `notes/xmnpu-v1-perf-ab-d3-window-result.md`。

> **2026-12-29 R156 最终发布审计（Q142 `9371d83`，20 行）**：D3 笔记/归档 JSON 数字一致、D7 manifest 14 项/200,875B SHA/bytes 全过、最终文档与用户 m06165 一致、无过度宣称、无文档需修；**仅剩最终发布/push 的用户明确授权**。不改变任何验收判定。

> **2026-12-29 R157 最终发布（用户 m06383 授权）**：push main 与 tag `xmnpu-v1.0`；验收 1/2 PASS、3/4 PARTIAL、M2 延后 v1.x、固定 M8N 口径不变；C box2/通用 GEMM 未证非阻断；D3 单窗 n=3 噪声级、验收3 仍 PARTIAL；限制按原文保留。
> **2026-12-29 R132（worktree 本地集成，待 ff main；本轮未触设备）事实补注**：基线 main `b79b873`（R131）。集成 Q88/Q89（`505f8d7`/`ea5fb7c`）+ P0-B（C box2）离线实现/beam 评审（`e6aa867`/`a3bae01`）+ W4b-lite（dispatch=2,K=2,B box2）离线实现/beam 评审（`97b3b39`/`0566b9d`）；guard 冲突合并保留旧合同/waiver/SHA。Q90（`2be7ad2`，未入本批）将 Q89“窗口字低32=基址”降为[待证/推断]并提示 P0-B C box2 `0x1000>0x800`（窗 size 0x800 时）溢出风险、W4b-lite B 窗需重审：**P0-B/W4b-lite 设备窗暂缓、未批准；未触设备、不宣称 PASS/设备验证；离线 plan/工件不作生产/验收**（历史评审原文不改）。主机 QA 30/30 PASS；guard 214/214；P0-B 38/38 waived=18/FAIL18；W4b-lite 39/39 waived=12/FAIL12。D1–D9 待决；验收 1/2 PASS、3/4 PARTIAL、M2 未达成。

> **2026-12-29 R134（worktree 本地集成，待 ff main；本轮未触设备）事实补注**：基线 main `82d8120`（R133）。集成 Q93（`3ade897`→`04e950a`）+ beam 安全评审（`5c5d4cc`→`cee4b7f`）+ Q94 窗前审计（`a883185`→`9528dae`）+ ds P0-A/P0-D-safe 离线实现/修复（`cdb404b`→`acfe9b7`、`891500d`→`5099619`）。P0-A V1/V3 离线实现已修（不复用 B8 plan；新 plan/ELF/SHA/合同）；V2 **DEFERRED**（runner 拒绝 `--run`/`--dry-run`）。P0-D-safe（B box8，窗 `[0x8000,0xC000)`，复用 W4b-lite ELF/marker 语义）离线实现已修，Q94 判定“可有条件单窗候选”，但**设备结果不在本批 / 另行 R135**；本批不写任何新设备 PASS/FAIL/窗口结果。P0-B/原 W4b-lite 设备窗仍暂缓；f00/f10/C box>1/窗口语义未解。M2 未达；验收 1/2 PASS、3/4 PARTIAL 不变；D1–D9 待用户决定。**本注不改变任何验收 PASS/PARTIAL 判定/门禁/阈值/ULP 口径。** 不纳入 Q95 与 P0-D-safe 设备窗口结果；不改 AGENTS/roadmap/.gitignore/阈值/验收判定；不触设备/不 push；不得把离线 PASS 写成真机 PASS。
> **2026-12-29 R135（worktree 本地集成，待 ff main；本轮未触设备）事实补注**：基线 main `ad18c98`（R134）。集成 Q95（`54bfb28`）+ P0-D-safe 单窗 PASS（`2e83137`，证据 `ab2b_p0d_evidence_20261229_120000/`）+ P0-A runner 清理（`bf3818d`）+ P0-A V1 单窗 FAIL（`40d7849`，证据 `ab2b_p0a_v1_evidence_20261229_120500/`）+ beam 安全评审更新/V1 FAIL 分析/f00/f10 深解码/窗语义暂缓重评（`670ff62`/`2fad531`/`bc9ab5e`/`b354e49`）+ Q96（`10ba5d3`）+ Q97（`fb87471`/`5abe363`/`1514414`）。P0-D-safe 单窗 **PASS**（h1_exact、rows2..7 零、Path C max_abs 0）；P0-A V1 单窗 **FAIL**（fail-closed FROZEN、row0 garbage/nan）。V3 **暂不批准**；V2 deferred/不可排窗；P0-B C box2 暂缓；W4b-lite 不运行（已被 P0-D-safe 取代）；Q95 窗口语义部分采信（lo32 基址/size 由 box 推导仍 [推断]；f00/f10 未完全解码）；Route A 参考不入 AB2b 验收；D1–D9 待用户。**本注不改变任何验收 PASS/PARTIAL 判定/门禁/阈值/ULP 口径。** 不改 AGENTS/roadmap/.gitignore/阈值/验收判定；不触设备/不 push；不宣称 M2/验收变化/发布就绪。
> **2026-12-29 R136（worktree 本地集成，待 ff main；本轮未触设备）事实补注**：基线 main `d939d0d`（R135）。按序 cherry-pick 2 提交无冲突（`fda382c` Q98 全仓/可读工作区盲区扫描；`ab1f6e6` Q99 .bell/APK/截断 mida 主机只读静态扫描）；更新 `notes/xmnpu-ab2b-probe-ledger.md` §10；新增 `notes/xmnpu-p3-sdk-sync-20261229-r136.md`（根+SDK）。主机静态扫描零命中：Q98 扫描 262,477 文本文件（22,919 含 TMA 标记、5,549,696 node 行）+ 厂商库/ELF：3-desc C box>1 非探针 0 例（仅 P0-B 探针 2 例）；3-desc C_SETUP f10 bits3:1≠3 变体 0 例。Q99：18 .bell OMDL、2 APK、8 截断 mida、3 完整 mida、>20MB 代表样本有界扫描；精确描述符计数全 0，零命中。**不能据此称"不存在"**（设备端样本、部分大文件、缺失 `.tmp_device_queue/run/work/efficientnet_lite4/plan.xkg` 仍为盲区）；**主机静态侧已穷尽，无更多可挖**。P0-B C box2 维持暂缓；P0-C 维持原状态；V3 暂不批准；V2 deferred/禁排窗；W4b-lite 不运行；P0-D-safe PASS 完成（ts `20261229_120000`）；P0-A V1 FAIL（fail-closed FROZEN，ts `20261229_120500`）。M2 未达成；验收 3/4 PARTIAL 不变；D1–D9 待决。若解阻 P0-B 需设备端探针/厂商 AINR 样本，须按 AGENTS §5 交 ds 子代理并经 lead/用户批准。**本注不改变任何验收 PASS/PARTIAL 判定/门禁/阈值/ULP 口径。** 不改 AGENTS/roadmap/.gitignore/阈值/验收判定；不触设备/不 push；不宣称 M2/验收变化/发布就绪。

> **2026-12-29 R133（worktree 本地集成，待 ff main；本轮未触设备）事实补注**：基线 main `480846c`（R132）。集成 Q90 独立复核（`2be7ad2`）+ beam Q90 重排设计包/实现级规格（`e6723d7`+`43c3cb8`，设计包总 121 行）+ Q91 台账更新（`ef51f29`）+ Q92 复核（`8c57dc2`）+ Q92 P1 修正（`fd2910e`）。仅文档/notes/SDK 同步；**不改代码/guard/合同/waiver/阈值/验收判定/AGENTS/roadmap/.gitignore，不触设备**。Q90 将“窗口低32=基址”降为[待证/推断]并指出固定窗 size 下 P0-B C box2 有溢出风险；**P0-B 与原 W4b-lite 设备窗暂缓、未经批准不得 `--run`**；下一步为 P0-A V1/V3/V2 + P0-D-safe（B box8）离线实现（不在本批）；窗口语义未定前不做 P0-B/P0-C/原 W4b-lite。不纳入 ds P0-A/P0-D-safe 实现（R134）与 Q93（进行中）；不得写入新的设备 PASS/FAIL 结论或设备窗批准。**本注不改变任何验收 PASS/PARTIAL 判定/门禁/阈值/ULP 口径。**

> **2026-12-29 当前事实注（R129/R130/R131）**：R129 已合入 main（`6568c9f`，P2-1 lower_graph f32 fail-closed/Q74/beam 评审/Q75；主机 QA 30/30 37.3s）。R130 已合入 main（`96e31f1`，Q76–Q81 文档/SDK/证据声明同步，docs-only）。R131（本批，基线 `96e31f1`）集成 Q82–Q87 发布卫生/手册/SDK 镜像审计并修复 2 篇 notes 漂移（root↔SDK 同字节）；Q83 仅掩码 `sdk/docs/onfix_1063667.html` 两处会话级 CSRF token 为 `[REDACTED]`（root 无同名 onfix html）；B/C（`test_xmnpu_reduce_anyd_optin.py`、`tools/npu`/`tools/fsr412`）仍待用户/lead 决策，本批不纳入。QA runner `artifacts/xmnpu/qa/run_local_tests.py` 被 `.gitignore` 忽略（未入库）；证据在 gitignored `artifacts/`（D7 未批准前不宣称“已归档/随仓分发”，见 Q80 manifest 方案）。P1-1/P1-2/D1–D9 待用户/lead 决策（见 `notes/xmnpu-v1-release-decision-brief.md`）。本注不改变任何验收判定/阈值。当前状态：验收 1/2 PASS，3/4 PARTIAL，M2 未达成，M3/M4 部分。
> 口径来源：`notes/xmnpu-general-compiler-roadmap.md` §0（v1.0 验收 1–4）与 §1（P0–P4 验收项）；
> 逐条演进与证据见 `notes/xmnpu-toolchain-status.md` §20–§162。
> 性质：交付支撑件／验收盘点。**§0 为 2026-12-26 当前口径；§1–§5 保留 2026-12-22 技术/证据快照**。
> §1–§5 中的旧数字（guard 157、preflight 47、注册表 18、int8 未落地、默认 memplan 1.67×、regions 有效、
> SDK 12-18 快照等）已过期，与 §0 或顶部更新注冲突时以后者为准。
> 数字来源：仓库内冻结的报告、plan、guard/preflight 记录与各任务 notes（见每条证据）；本文件未触设备。
> 状态标记：`PASS` 真机/主机证据通过 · `LOCAL` 本地/离线通过 · `PARTIAL` 部分覆盖/部分达成 ·
> `MISSING` 未落地 · `NONGOAL` v1.0 非目标。


> **2026-12-28 Round 114 离线集成事实注**（`tree-73f5a29c8ac27b1c / int-batch-r114`，worktree `ice/batch-r114`，主机离线）：在 R113 `fd551b8` 基线上 cherry-pick `80297ee`（Q25 e2e 安全 runner 参数透传，分支 `qwen/v1-e2e-runner-flags`）→ `51ac5db`（无冲突）。纳入 `tools/xmnpu_e2e_model.py`/`tools/test_xmnpu_e2e_model.py`/`notes/xmnpu-e2e-runner-flags.md`：`--runner-*` 安全子集（timing/iters/reuse/frames/reuse-stream/quiet，固定顺序、`_runner_extra_args` 校验非法组合，`--in-list` 重写保留；默认 runner_args/默认参数不变；风险 flag 未放开）。主机回归：`test_xmnpu_e2e_model.py` 34/34 PASS（含 Q25 5 项）；`artifacts/xmnpu/qa/run_local_tests.py` 26/26 PASS（88.55s，worktree 缺夹具用只读临时 symlink+临时补丁副本 `.tmp/run_qa.py`，跑后清理）；`--help` 显示 runner flags 且默认行为核验通过。未触设备/adb/su/NPU/重启，**不得写 device proven**（runner flags 真机透传本轮未复测）。未修改 `AGENTS.md`/`docs/xmnpu-v1.0-release-notes-draft.md`；本注记不改变验收 PASS/PARTIAL 判定、门禁/阈值/AGENTS ULP 口径，**不把验收 3/4 PARTIAL 改为 PASS，不宣称 M2/M3 达成**。

> **2026-12-28 Round 116 离线集成事实注**（`tree-73f5a29c8ac27b1c / int-batch-r116`，worktree `ice/batch-r116`，主机离线，本地未 ff main）：在 R115 `52bde77` 基线上按序 cherry-pick `e5df020`+`d199798`（`ds/p2-ab2b-b8`，AB2b-B8 探针/runner/guard 合同/测试/笔记与单窗 PASS 证据记录）→`7631903`/`311429e`、`2a5f1bc`（Q34 golden 复现审计）→`b19e952`、`ce0d60a`（Q35 MiMo 资产清单）→`3106f99`，无冲突。AB2b-B8 为受控单窗探针：证据在主仓 `artifacts/xmnpu/qa/ab2b_b8_evidence_20261228_225426/`（gitignored，本轮未复跑/未触设备）；记录事实为 B box8 下 K=8 八行参与、`C[0,:]` 前 2048 B 逐字节匹配、`C[1..7,:]` 未定义、`f00/f10` 未解码，**M2 仍未达成**（不扩大为通用 GEMM/生成覆盖/M2 闭环）。Q34 仅审计事实（27 npz 由已跟踪脚本逐位复现；缺口为版本钉住/文档），不改变模型验收结论。Q35 为独立 MiMo 研究记录，**不纳入编译器验收结论**。主机回归：`xmnpu_p2_tma_probe_ab2b.py --check` PASS；`test_xmnpu_p2_tma_probe_ab2b.py` 17/17；`--emit` 两次确定性一致；`xmnpu_guard.py plan --no-waiver .../tma_ab2b_b8_m8k8n512.xkg` FAIL(exit=1, 18 ISA_CTRL/ISA_SYNC_UNVERIFIED)；`test_xmnpu_guard.py` 214/214；`test_xmnpu_p2_gemm_ab2.py` 269/269；`test_xmnpu_p2_tma_probe_a.py` 17/17；`test_xmnpu_p2_tma_probe_a_run.py` 12/12；`test_xmnpu_guard_gemm_v5_registry.py` 7/7；`test_xmnpu_guard_v5safe_registry.py` 6/6；`artifacts/xmnpu/qa/run_local_tests.py` 26/26 PASS（37.7s，FAILS:[]，只读临时 symlink 后清理）。未触设备/adb/su/NPU/重启；不 push；不 ff main。**不改变验收 PASS/PARTIAL 判定、门禁/阈值/waiver/ULP 口径；不把验收 3/4 PARTIAL 改为 PASS；不宣称 M2/M3/验收通过/发布就绪；不得写 device proven（AB2b-B8 为既有单窗证据，本轮未复测）**。

> **2026-12-28 Round 115 离线集成事实注**（`tree-73f5a29c8ac27b1c / int-batch-r115`，worktree `ice/batch-r115`，主机离线）：在 R114 `3ad1cb4` 基线上 cherry-pick/整合 docs-notes 来源 `d6b1901`（Q32 host-prep，含 Q31 9b95e5e 内容，Q31 不单独 cherry-pick）→`c894026`、`25faa5b`（ds mnist R1c base-vs-base 单窗协议验证）→`2e3c008`、`87b7144`（ds googlenet f16 tileir off/on 单窗协议验证）→`dd3f932`、`a131d72`（Q33 发布包/SDK dry-run 审计）→`8a10425`；Q29 `9772c3f`/Q30 `f07d602` 已在 main（R112/R113）本批 skip。性能状态：mnist+googlenet 仅协议验证（googlenet 8 runs 全 exit0、输出 sha 相同；timed n=3 中位 total off 4658.4ms vs on 4705.6ms +1.01%、范围重叠、未控频）——**不构成验收 3 PASS/回归/提升结论**；受控同精度 A/B 仍待执行，验收 3 仍 PARTIAL。同步补齐 Q33 指出的 6+3 SDK 镜像滞后（`xmnpu_compile.py`/`xmnpu_lowering.py` 对齐 b67f330、4 测试对齐 a2355e1、3 篇缺失笔记）。主机回归：`artifacts/xmnpu/qa/run_local_tests.py` 26/26 PASS（worktree 缺夹具用只读临时 symlink+临时补丁副本，跑后清理）；`git diff --check` 通过。未触设备/adb/su/NPU/重启；不 push；证据在 ignored artifacts，不得写 device proven。**不改变验收 PASS/PARTIAL 判定、门禁/阈值/AGENTS ULP 口径；不把验收 3/4 PARTIAL 改为 PASS，不宣称 M2/M3 达成**。详见 `notes/xmnpu-p3-sdk-sync-20261228-r115.md`。

> **2026-12-28 Round 113 离线集成事实注**（`tree-73f5a29c8ac27b1c / int-batch-r113`，worktree `ice/batch-r113`，主机离线）：在 R112 `3305dde` 基线上按序 cherry-pick `f07d602`→`aa14473`（Q30 发布说明草案事实更新，仅 `docs/xmnpu-v1.0-release-notes-draft.md`，本轮不额外改写）与 `57c4170`→`600f71f`（P4 GEMM→stock 1×1 conv 主机+单窗真机验证工具与记录：`tools/xmnpu_dev_verify_gemm_conv.py`、`tools/test_xmnpu_dev_verify_gemm_conv.py`、`notes/xmnpu-dev-verify-gemm-conv.md`）。证据性质（不升级）：**单窗本地证据**（M=4,K=64,N=32 f16、1 节点 stock conv、1 次真机执行；f16-operand 参考 127/128 逐位、max 1 ULP；对 f32-logical 参考 16/128 >2 ULP；§5 atol/rtol gate 通过，非 ULP-bound；不代表全模型/其他形状/convgen 分块/性能）；证据在 worktree ignored `artifacts/xmnpu/dev_verify_gemm_conv/`（不入库），源提交 `57c4170`；本轮未复跑/未触设备，**不得写 device proven**。主机回归：`test_xmnpu_dev_verify_gemm_conv.py` 15/15 PASS（4.238s）；`artifacts/xmnpu/qa/run_local_tests.py` 26/26 PASS（92.79s，worktree 缺夹具用只读临时 symlink+临时补丁副本 `.tmp/run_qa.py`，跑后清理）。`docs/xmnpu-v1.0-release-notes-draft.md` 仅随 Q30 带入保持不额外改写（待 Q32）；本注记不改变验收 PASS/PARTIAL 判定、门禁/阈值/AGENTS ULP 口径，**不把验收 3/4 PARTIAL 改为 PASS，不宣称 M2/M3 达成**。

> **2026-12-28 Round 112 离线工具/R111 收尾事实注**（`tree-73f5a29c8ac27b1c / int-batch-r112`，worktree `ice/batch-r112`，主机离线）：在 R111 `940e0e4` 基线上集成 Qwen `v1-qa-repro`（`467217b`/`82c5ce5`）的 `tools/xmnpu_qa_repro.py`/`tools/test_xmnpu_qa_repro.py` 与 `notes/xmnpu-qa-reproducibility.md` §9、ds `p2-tma-probe-a`（`a09b808`/`a3cb557`/`ed1b6a5`）的 P2 TMA 候选 A probe/probe-run/guard 与 note（真机单窗 PASS 记录已在 note 中，本批仅离线集成不再上机）、Qwen `v1-release-readiness`（`9772c3f`）的 `notes/xmnpu-v1-release-readiness-checklist.md`。主机回归：`test_xmnpu_p2_tma_probe_a.py` 17/17、`test_xmnpu_p2_tma_probe_a_run.py` 12/12、`test_xmnpu_guard.py` 214/214、`test_xmnpu_p2_gemm_ab2.py` 269/269、`test_xmnpu_qa_repro.py --smoke-main-repo --fixtures-root <主仓>` 44/44、`artifacts/xmnpu/qa/run_local_tests.py`（临时补只读 fixtures/npu out symlink，WS/PY 指向 worktree+主仓 mlvenv）26/26 PASS。`docs/xmnpu-v1.0-release-notes-draft.md` 仍待 Q30/用户批准保持不变；本注记不改变验收 PASS/PARTIAL 判定、阈值或 waiver 口径。

> **2026-12-28 Round 111 P2 GEMM/MatMul 扩形+预算工具 + P2 TMA 设备证据 + v1.0 发布说明草案 + Q26 文档审计 批次集成与文档/SDK 同步（仅主机/离线；不改验收口径/阈值/guard/模型注册表结论）**：Round 111（`ice/batch-r111`，基线 main `c648143` = Round 110；保留 Round80–R110 全部内容）按顺序 cherry-pick 4 提交无冲突：`6ca16ad` P2 静态 f16 GEMM/MatMul 安全扩形/诊断/预算工具（convgen `gemm_f16_limits()` + balanced OC 分块 + `lower_gemm(rows=True)`；lowering rank-2 M>1/批量 MatMul per-batch 溢出走既有 convgen row/OC 分块，M==1 保持旧 flatten；K>=8177 清晰拒绝；无新 kernel/ELF/guard/preflight/阈值/默认行为改动）+ `tools/xmnpu_p2_gemm_budget.py` + `tools/test_xmnpu_gemm_chunking.py`（67/67）；`61ad03d` P2 TMA 真机调研三描述符 B box>1 证据（`notes/xmnpu-p2-tma-device-evidence.md`，`notes/xmnpu-p2-gemm-ab2b.md` 更新，AB2b 仍阻塞）；`bc06e24` v1.0 发布说明草案（`docs/xmnpu-v1.0-release-notes-draft.md`，未获发布批准）；`7d76bf3` Q26 文档一致性审计（`notes/xmnpu-v1-docs-consistency-audit.md`，8 项问题）。主机回归（mlvenv + TMPDIR=/vol1；worktree 夹具只读临时 symlink 后清理）：QA **26/26 PASS 40.0s**；convgen **43/43**；gemm chunking **67/67**；onnx_gemm_rank2_m **46/46**；onnx_matmul_rank2_m **24/24**；onnx_matmul_batch **19/19**；onnx_gemm_transa **63/63**；onnx_gemm_transa_dynamic **23/23**（max_err=0.006886）；LayerNorm NCL1d **82/82**；lowering **311 passed 0 failed**。计数（worktree `tools/xmnpu_doc_counts.py --json`，同步后）：tools 325、notes 431 / 顶层 434、sdk tracked 893（commit 前 tracked 基线，本批新增 sdk 文件 commit 后将增加；disk/du 含本地未跟踪项；commit/ff 后以 main 实测为准）。**仅主机/离线，未触设备/adb/su/NPU/重启；不 push；不得写 device proven**；Q24 草案未获发布批准，AB2b 仍阻塞。验收口径/证据结论不变（Path C：验收 2 PASS、3/4 PARTIAL；Gate M1 PASS、M4 项1 PASS 项2/3/4 PARTIAL；真实模型真机 17 = 15 f16 + 2 int8；5 合成非 CNN 单列；tinyyolov3 非目标）。详见 `notes/xmnpu-p3-sdk-sync-20261228-r111.md`、`notes/xmnpu-toolchain-status.md` §165。
> **2026-12-28 Round 110 Q18 LayerNorm NCL1d + P3 preflight budget=0 + 契约测试 + P4 矩阵/设备审计/性能协议+工具 批次集成与文档/SDK 同步（仅主机/离线；不改验收口径/阈值/guard/模型注册表结论）**：Round 110（`ice/batch-r110`，基线 main `532a825` = Round 109；保留 Round80–R109 全部内容）按顺序 cherry-pick 7 提交（1 处冲突）：`aec83ec` Q18 rank-3 NCL `[N,C,L]` LayerNormalization 主机 lowering（Stage A，尾轴归约 + ncl1d 广播/上下文 + D==1 reduce dst_row 步长修复；82/82 PASS；无新 kernel/ELF/runtime/plan ABI）、`bc4cbfc` Q19 preflight `reuse_fd_budget<=0` 视未设置（对齐 runner）/负值拒绝、`2da7ef1` P3 契约测试补强（preflight/lifecycle/bundle/autosplit/guard/split_contract，`notes/xmnpu-p3-split-contracts.md`）、`c9c55c7` Q20 发布矩阵（基于 243a8f7/R109 前审计口径，集成时点 532a825+本批，不伪造更新）、`ab50f39` Q21 host-only 设备可验证性审计、`83c9905` Q22 性能 A/B 协议（未执行）、`66018fa` Q23 host-only perf A/B 报告工具（`tools/xmnpu_perf_ab.py` + 17/17）。冲突仅 `tools/test_xmnpu_runner_preflight.py`（Q19 0 语义用例 vs P3 源码契约/边界/split-segments 用例）——保留两侧全部测试，未改生产语义/阈值/默认行为。本地适配：Q18 扩展 rank-1 `[L]` 位置偏置后，bcast/maxmin 各 1 条“`C==L` rank-1 fail-closed”负例改为正向接受断言（`C!=L` fail-closed 保留）。主机回归（mlvenv + TMPDIR=/vol1；夹具只读临时 symlink 后清理）：QA **26/26 PASS 36.1s**；preflight **21 PASS**；autosplit **16/16 OK**；P3 契约 preflight 21/lifecycle 4/4/bundle 53 passed 0 failed/split_contract 16/16/guard advisory 4/4；LayerNorm 82/82 + conv1d 13/0 bn1d 41/0 gap1d 111/0 conv1d_batch 19/0 ncl1d_act 23/0 ncl1d_bcast 35/0 ncl1d_bcast_pos 40/0 ncl1d_maxmin 80/0 ncl1d_resize 36/0 ncl1d_softmax 25/0 ncl1d_softmax_axis2 32/0；perf_ab 17/17；lowering **311 passed 0 failed**；IR 36/36。**仅主机/离线，未触设备/adb/su/NPU/重启；不 push；不得写 device proven**；Q20/Q21/Q22 为审计/协议笔记（无新设备证据），Q23 未实测性能。验收口径/证据结论不变（Path C：验收 2 PASS、验收 3/4 PARTIAL；Gate M1 PASS、M4 项1 PASS 项2/3/4 PARTIAL；真实模型真机 17 = 15 f16 + 2 int8；5 合成非 CNN 单列；tinyyolov3 非目标）。详见 `notes/xmnpu-p3-sdk-sync-20261228-r110.md`、`notes/xmnpu-toolchain-status.md` §164。

> **2026-12-28 Round 109 Q16/Q17 NCL1d maxmin+softmax(axis=2) + P2 codegen/row_fallback/TMA evidence + P3 runner audit 批次集成与文档/SDK 同步（仅主机/离线；不改验收口径/阈值/guard/模型注册表结论）**：Round 109（`ice/batch-r109`，基线 main `243a8f7`；保留 Round80–R108 全部内容）按顺序 cherry-pick 7 提交无冲突：`a0135b8` Q16 rank-3 NCL Max/Min 覆盖验证（**无 lowering 代码改动**，既有 `_lower_elementwise` 路径；新增 `tools/test_xmnpu_onnx_ncl1d_maxmin.py` 80/80 PASS，max err 0.010704）、`748711b` Q17 rank-3 NCL Softmax `axis=2/-1`（长度轴 L）主机 lowering（per-(n,c) `copy2d` 跨步收集→`softmax_f16(rows=N*C,cols=L,cp=cpL)`→跨步写回；`_copy2d` 可选 `out_bytes`；**未新增 kernel/ELF/plan ABI**；新增 `tools/test_xmnpu_onnx_ncl1d_softmax_axis2.py` 32/32 PASS max err 0.001510，`test_xmnpu_onnx_ncl1d_softmax.py` 25/25）、`da680a5` P2 代码生成能力审计笔记、`7243d2a` P2 row_fallback GC 离线闭环证据与一致性检查（`tools/test_xmnpu_p2_rowfallback_gc_evidence.py` PASS 3 cases，0 failures；GC wrapper 本体 device NOT RUN/证据映射 only）、`f77b802`+`6d1d8e6` P2 TMA 字段证据 + AINR 样本审计（`tools/check_xmnpu_p2_tma_field_evidence.py` `ok=true`，`ab2b_blocked=true`，`f00_f10_semantics_decoded=false`）、`86d3f3f` P3 runner 常驻/异步流水离线审计笔记（既有证据复述，非本轮真机复测）。主机回归（TMPDIR=/vol1，fixtures 只读临时 symlink 后清理）：指定 8 项 + conv1d/conv1d_batch/ncl1d_act/transpose_ncl1d 全 RC=0；`run_local_tests.py` **26/26 PASS, 36.5s, FAILS: []**。计数（worktree `tools/xmnpu_doc_counts.py --json`）：根 tools 319、根 notes 418 / 顶层 421 文件、sdk tracked 881 files（同步后；R110 计数校准：notes_md 417→418、notes_top_level 420→421、sdk tracked 880→881，以 532a825 实测 `tools/xmnpu_doc_counts.py --json` 为准）。**仅主机/离线，未触设备/adb/su/NPU/重启；不 push；不得写 device proven**；验收口径/证据结论不变（Path C：验收 2 PASS、验收 3/4 PARTIAL；Gate M1 PASS、M4 项1 PASS 项2/3/4 PARTIAL；真实模型真机 17 = 15 f16 + 2 int8；5 合成非 CNN 单列；tinyyolov3 非目标）。详见 `notes/xmnpu-p3-sdk-sync-20261228-r109.md`、`notes/xmnpu-toolchain-status.md` §163。

> **2026-12-28 Round 108 Q15 P1 rank-3 Transpose NCL `[N,C,L]` ↔ NLC `[N,L,C]`（`perm=[0,2,1]`）零拷贝逻辑重标注主机 lowering 集成与文档/SDK 同步（仅主机/离线；不改验收口径/阈值/guard/模型注册表结论）**：Round 108（`flash/integrate-r108`，基线 `0ffa1d7` = Round 107 同步提交；保留 Round80–R107 全部内容，含 R107 Q14 rank-4 NCHW Pad edge/nonzero、R106 Q13 rank-3 NCL Pad edge/nonzero、R105 Q12 ReduceProd、R104 Q11 Reduce、R103 Q10 InstanceNormalization、R102 动态 Gemm `transA=1`、R101 Q8 计数工具与 ULP smoke 修复）：源分支 `qwen/transpose-ncl1d @ 414f3f7`（基线 `e2df43f` = Round 106 同步提交，未含 R107 同步），仅 cherry-pick `414f3f7` → worktree 提交 `840a0fb`（4 files +616/-3），无冲突、未带源分支基线历史；Round108 测试适配提交 `480ae98`（`tools/test_xmnpu_onnx_gmp1d.py` +33/-14：旧负例 `neg rank3 swap view` 随 Q15 失效，改为同位置正例数值校验，76/76）；代码/测试 diff vs `0ffa1d7` 恰 **5 files +649/-17**（`tools/xmnpu_lowering.py` +77、`tools/test_xmnpu_lowering.py` +6/-3（Q15 已将 `transpose_nlc_nonlast_rejected` 改为 `perm=[2,1,0]`）、新建 `tools/test_xmnpu_onnx_transpose_ncl1d.py` 420 行（78 项）、`tools/test_xmnpu_onnx_gmp1d.py` +33/-14、新建 `notes/xmnpu-p1-ncl1d-transpose.md` 113 行）；IR registry 87、`LOWERING_OPS` 49 不变；`xmnpu_ir.py`/importer/registry/内核库/ELF/ABI/guard/preflight/阈值/默认行为/模型注册表未改。ONNX `Transpose`（opset 13–17）rank-3 **NCL ↔ NLC** `perm=[0,2,1]`、f16 静态，**零拷贝逻辑重标注**（Stage A 主机 lowering）：核心不变量 NCL 物理 NHWC `[N,1,L,Cp]` 与 NLC 物理 `[N,L,Cp]` 逐字节相同（`Cp=align16(C)`），仅改写 ready 元数据、不生成 copy2d/gather 节点；新增助手 `_transpose_ncl_to_nlc`/`_transpose_nlc_to_ncl`，`_lower_transpose` 三处早退接线，`stats["transpose_ncl_nlc"]` 计数；NLC→NCL 输出 NHWC `[N,1,L,Cp]`、NCL→NLC 输出 linear `[N,L,Cp]`；下游 Softmax/Conv1d/Relu/Add 链可用；无新 kernel/ELF/runtime/plan ABI。**fail-closed**：NLC 输入非 `perm=[0,2,1]`（如 `[2,1,0]`/`[1,2,0]`）、非 f16、动态 shape、rank-4 配 rank-3 perm 等 → `E_LOWERING`/`E_DTYPE`/`E_DYNAMIC_SHAPE`；不静默降级。**限制**：仅 rank-3、仅 `perm=[0,2,1]`、仅 f16 静态；零拷贝依赖 NCL/NLC 物理布局不变量；仅主机 `interpret` 对拍，**未真机验证，不得写 device proven**；未做训练/反向/动态 shape/多输出。测试：`tools/test_xmnpu_onnx_transpose_ncl1d.py` **78/78 PASS**（独立 numpy 参考 + `GC.interpret`，纯 Transpose 数值 0，全用例最大误差 **0.017662**（NCL→NLC 方向 f16 舍入）；覆盖双向、C 对齐/非对齐 Cp=16/32、L 奇偶、N=1/2、roundtrip、下游 Softmax/Conv1d/Relu/Add 链、IO 契约、负例）；`tools/test_xmnpu_lowering.py` **311/311**；`tools/test_xmnpu_onnx_gmp1d.py` **76/76**（适配后）；`pad_rank4_modes` 49/49、`pad1d_modes` 120/120、`pad1d` 65/65；主机回归 **38 测试脚本 + `py_compile` + QA 26/26 全 RC=0**（TMPDIR `.tmp_flash_r108`，日志 `.tmp_flash_r108/logs`；fixtures 仅临时只读 symlink、跑后删除；`models/reports/p4_robustness.json` 未变）：transpose_ncl1d 78、pad_rank4_modes 49、pad1d_modes 120、pad1d 65、lowering 311、ir 36、conv1d 13、conv1d_batch 19、conv_batch 15、in1d 45、bn1d 41、softmax 25、resize 36、slice1d 38、split1d 33、bcast 35、bcast_pos 40、concat1d 32、pool1d 148、pool1d_ext 139、gap1d 111、globalmaxpool 86、gmp1d 76、io_ncl1d 52、reduce_ncl1d 460、prod1d 171、gemm_transa_dynamic 23、gemm_transa 63、doc_counts 15/15、ulp_report 23/23（worktree 条件 SKIP；main ff 后真实 npz 23/23）、e2e_registry 5、e2e_model 29、p4_evidence 8、guard 209、preflight 65、conv `--local-only` 9、p1_lowering_extra 65、QA 26/26（38.1s）。计数（最终 main 实测）：根 `tools/*.py` **315**、根 `notes/*.md` **410** / `notes/` 顶层 **413** 文件、`git ls-files sdk/xmnpu` **870** files（基线 867 + 3）；字节见 `notes/xmnpu-p3-sdk-sync-20261228-r108.md` §6。**仅主机/离线，未触设备/adb/su/NPU/重启；不 push；不得写 device proven**；验收口径/证据结论不变（Path C：验收 2 PASS、验收 3/4 PARTIAL；Gate M1 PASS、Gate M4 项1 PASS 项2/3/4 PARTIAL；真实模型真机 17 = 15 f16 + 2 int8；5 合成非 CNN 单列；tinyyolov3 非目标）；详见 `notes/xmnpu-p3-sdk-sync-20261228-r108.md`、`notes/xmnpu-p1-ncl1d-transpose.md` 与 `notes/xmnpu-toolchain-status.md` §162。

> **2026-12-28 Round 107 Q14 P1 rank-4 NCHW `[N,C,H,W]` Pad 主机 lowering 扩展 `mode=edge` 与 `constant_value!=0`（仅空间 H/W）集成与文档/SDK 同步（仅主机/离线；不改验收口径/阈值/guard/模型注册表结论）**：Round 107（`flash/integrate-r107`，基线 `e2df43f` = Round 106 同步提交；保留 Round80–R106 全部内容，含 R106 Q13 rank-3 NCL Pad edge/nonzero、R105 Q12 ReduceProd、R104 Q11 Reduce、R103 Q10 InstanceNormalization、R102 动态 Gemm `transA=1`、R101 Q8 计数工具与 ULP smoke 修复）：源分支 `qwen/pad-rank4` 提交 `5cf5bbb`（基于 `74ab676` = Round 105 校准提交，未含 R106 同步），仅 cherry-pick `5cf5bbb` → `0574cfc`（无冲突，未带源分支基线历史）；Round107 测试适配 `216e5f3`（`tools/test_xmnpu_onnx_pad1d_modes.py` +14/-11：旧 rank-4 edge/nonzero 整体拒绝负例改为 N pad（edge）/C pad（nonzero）两类 fail-closed `E_LOWERING` 负例并修正输出 shape）；代码/测试 diff vs `e2df43f` 恰 6 files +620/-23（`tools/xmnpu_lowering.py` +51/-5、`tools/xmnpu_ops.py` +84、`tools/test_xmnpu_lowering.py` +8/-7、新建 `tools/test_xmnpu_onnx_pad_rank4_modes.py` 378 行（49 项）、新建 `notes/xmnpu-p1-pad4d-modes.md` 85 行、`tools/test_xmnpu_onnx_pad1d_modes.py` +14/-11）；IR registry 87、`LOWERING_OPS` 49 不变；无新 kernel/ELF/runtime/plan ABI/guard/preflight/阈值/默认行为/模型注册表改动。ONNX `Pad`（opset 13–17）rank-4 **NCHW** `[N,C,H,W]` f16、静态、`pads` 长度 8 `[n0,c0,h0,w0,n1,c1,h1,w1]`，仅**空间 H/W 正 pad、N/C pad=0** 扩展（Stage A 主机 lowering）：①`mode="edge"` 经新增主机 interpret 原语 `xmnpu_ops.pad_edge`/`pad_edge_f16`（`_edge_map(o)=clamp(o-left,0,dim-1)`，`_expand_pad_edge` 复用既有 gather 列块 K≤32 + copy2d，要求 C%8==0；不入设备 ELF）；②`mode="constant"` 且 `constant_value!=0`：`_materialize_scalar(cvf, OH*OW*Cp)` 常量缓冲，逐 N 用 copy2d 填四边空间条带，内部有效区由既有 copy2d 拷贝，通道 padding 保持 0；N/C pad≠0、非有限 cv、mode=linear、reflect 带 N/C pad、rank-5/f64/动态 shape 等 fail-closed（`E_LOWERING`/`E_ATTR_VALUE`/`E_SHAPE_INFER`/`E_DTYPE`）；`constant_value==0`/`reflect` 与 rank-4 既有路径逐字节不变；rank-3 NCL 分支（R106）未触碰。**重要限制**：ONNX opset 13–17 不接受 `constant_value` 属性（onnx 1.24.0 checker 与 importer `check_attrs(("mode","pads","value"))` 均拒绝），非零常量须用 **cv 输入（input 2）或 legacy `value` 属性**且跳过 checker（`use_checker=False`）；仅 H/W 轴（N/C pad 必须 0）、正 pad、静态 f16；仅主机 `interpret` 对拍，**未真机验证**。测试：`tools/test_xmnpu_onnx_pad_rank4_modes.py` **49/49 PASS**（独立 numpy f16 参考，最大误差 **0.000976562**（链式 Conv2D f16 舍入；纯 pad 0），TOL_PAD=1e-6/TOL_CHAIN=1e-2）；`tools/test_xmnpu_lowering.py` 311/311；`tools/test_xmnpu_onnx_pad1d_modes.py` 120/120（0.009470）；`tools/test_xmnpu_onnx_pad1d.py` 65/65；主机回归 **36 测试脚本 + py_compile + QA 26/26 全 RC=0**（TMPDIR `.tmp_flash_r107`，QA 39.7s；`ulp_report` worktree 23/23 条件 SKIP、main 真实 npz 23/23）。计数（最终 main 实测）：根 `tools/*.py` **314**、根 `notes/*.md` **408** / `notes/` 顶层 **411** 文件、`git ls-files sdk/xmnpu` **867** files（基线 864 + 3）；字节见 `notes/xmnpu-p3-sdk-sync-20261228-r107.md` §6。**仅主机/离线，未触设备/adb/su/NPU/重启；不 push；不得写 device proven**；验收口径/证据结论不变（Path C：验收 2 PASS、验收 3/4 PARTIAL；Gate M1 PASS、Gate M4 项1 PASS 项2/3/4 PARTIAL；真实模型真机 17 = 15 f16 + 2 int8；5 合成非 CNN 单列；tinyyolov3 非目标）；详见 `notes/xmnpu-p3-sdk-sync-20261228-r107.md`、`notes/xmnpu-p1-pad4d-modes.md` 与 `notes/xmnpu-toolchain-status.md` §161。

> **2026-12-28 Round 106 Q13 P1 rank-3 NCL `[N,C,L]` Pad 主机 lowering 扩展 `mode=edge` 与 `constant_value!=0`（仅 L 轴）集成与文档/SDK 同步（仅主机/离线；不改验收口径/阈值/guard/模型注册表结论）**：Round 106（`flash/integrate-r106`，基线 `74ab676` = Round 105 校准提交；保留 Round80–R105 全部内容，含 R105 Q12 rank-3 NCL 长度轴 ReduceProd、R104 Q11 ReduceMean/Sum/Max/Min、R103 Q10 InstanceNormalization、R102 动态 Gemm `transA=1`、R101 Q8 计数工具与 ULP smoke 修复）：源分支 `qwen/pad-edge-const @ 80785a3`（父 `93e4195` = Round 104 校准提交，已在 main；源分支未含 R105 同步），仅 cherry-pick `80785a3`，与 main 自动合并无冲突 → `09f192f`；diff vs `74ab676` 恰 4 files +666/-29（`tools/xmnpu_lowering.py` +90/-18、`tools/test_xmnpu_onnx_pad1d.py` +9/-7、新建 `tools/test_xmnpu_onnx_pad1d_modes.py` 492 行（120 项）、`notes/xmnpu-p1-pad1d.md` +75/-4）；IR registry 87、`LOWERING_OPS` 49 不变；无新 kernel/ELF/runtime/plan ABI/guard/preflight/阈值/默认行为/模型注册表改动。ONNX Pad（opset 13–17）rank-3 NCL `[N,C,L]`（ncl1d lifted，物理 `NHWC [N,1,L,Cp]`，`Cp=align16(C)`）仅 L 轴、N/C pad=0 扩展：①`mode="edge"`（`edge_idx=[0]*pl0+arange(L)+[L-1]*pl1`，按 `_EDGE_K_MAX=32` 分 band 复用既有 `gather` 内核 + 逐 batch `copy2d`，`N>60000 or bands*(N+1)>4096` fail-closed）；②`mode="constant"` 且 `constant_value!=0`（pad 区用 `_materialize_scalar` 常量缓冲逐 batch `copy2d` 仅写有效通道 C，通道 padding 保持 0，`N>4096 or pl0+pl1>65535` fail-closed）；`constant_value==0`/`reflect` 与 rank-4/NLC/rank-2 Pad 路径逐字节不变；edge/nonzero 带 N/C pad → `E_LOWERING`，rank-4/NLC/rank-2/rank-5/f64/动态 shape/负 pads/多元素或 f64 constant_value 结构化拒绝。测试：`pad1d_modes` **120/120 PASS**（独立 numpy fp32 参考 + ONNX ReferenceEvaluator + `GC.interpret` 对拍、pad 区逐位 0，全用例最大误差 **0.009470**，16 项 fail-closed 负例）；`pad1d` 65/65；主机回归 30 测试脚本 + py_compile + QA 26/26 全 RC=0（TMPDIR `.tmp_flash_r106`）；计数（最终 main 实测）：根 `tools/*.py` 313、根 `notes/*.md` 406 / `notes/` 顶层 409 文件、`git ls-files sdk/xmnpu` 864 files（基线 862 + 2）；字节见 `notes/xmnpu-p3-sdk-sync-20261228-r106.md` §6。**仅主机/离线，未触设备/adb/su/NPU/重启；不 push；不得写 device proven**；验收口径/证据结论不变（Path C）。

> **2026-12-28 Round 105 Q12 P1 rank-3 NCL `[N,C,L]` 长度轴 ReduceProd 主机 lowering 集成与文档/SDK 同步（仅主机/离线；不改验收口径/阈值/guard/模型注册表结论）**：Round 105（`flash/integrate-r105`，基线 `93e4195` = Round 104 校准提交；保留 Round80–R104 全部内容，含 R104 Q11 rank-3 NCL 长度轴 ReduceMean/Sum/Max/Min、R103 Q10 InstanceNormalization rank-3 NCL（1-D）、R102 动态 Gemm `transA=1`、R101 Q8 计数工具与 ULP smoke 修复、R99 常量 A `transA=1`）：源分支 `qwen/reduceprod-ncl1d @ f0c6223`（父 `8a6af50` = Q11 源提交，基线 `6e0a8f5` = Round 102 同步提交，已在 main；源分支未含 R104 集成同步），仅 cherry-pick `f0c6223`；与 R104 后文件有 2 处内容冲突（`tools/xmnpu_lowering.py` 的 `LOWERING_OPS["ReduceProd"]` 行、`notes/xmnpu-p1-ncl1d-reduce.md` 末尾 R104 记录区），解决后取 Q12 内容并保留 R103 `InstanceNormalization` 行/R104 记录/Q11 全部内容 → 提交 `c82736e`，未带源分支基线历史；diff vs `93e4195` 恰 4 files +760/-42（`tools/xmnpu_lowering.py` +8/-9、`tools/test_xmnpu_onnx_reduce_ncl1d.py` +12/-3、新建 `tools/test_xmnpu_onnx_reduceprod_ncl1d.py` 679 行（171 项）、`notes/xmnpu-p1-ncl1d-reduce.md` +61/-30）；IR registry 87、`LOWERING_OPS` 49 不变；`xmnpu_ir.py`/importer/registry/reduce 原语 `xmnpu_ops.reduce`/内核库/ELF/ABI/guard/preflight/阈值/默认行为/模型注册表结论未改。**语义**：ONNX `ReduceProd`（opset 13–17）rank-3 **NCL** `[N,C,L]`（ncl1d lifted，物理 `NHWC [N,1,L,Cp]`，`Cp=align16(C)`）**长度轴** `axes=[2]`/`[-1]`、`keepdims=0/1` **Stage A 主机 lowering**：f16 输出、f32 累乘、静态 shape、N≥1/C≥1/L≥1；复用 Q11 既有 `ncl1d` 分支与 `xmnpu_ops.reduce(..., "prod", outer=N, D=L, inner=Cp, dtype="f16")` 调用，与 Mean/Sum/Max/Min 及 rank-3 NCL GlobalMaxPool 同一原语；`keepdims=1` → 逻辑 `[N,C,1]`（ncl1d，物理 `[N,1,1,Cp]`），`keepdims=0` → 逻辑 `[N,C]` rank-2 NC（物理 `[N,Cp]`，IO 只读 `:C`，padding 不泄入）；**padding 安全关键**：`reduce_f16` 的 `_reduce_rows_inner`（`tools/xmnpu_ops.py:490`）按列独立归约，padding 列零输入只产生不暴露的 padding 输出列（乘积 0），有效通道 `:C` 只读有效输入列、不被 padding 污染（通道轴 prod 仍要求 `C%16==0`）；Q11 的 `mode == "prod"` fail-closed 移除，`na != {2}` 诊断文案改 `for mean/sum/max/min/prod`，docstring 补 prod 按列独立说明；`LOWERING_OPS["ReduceProd"]` strategy 文案追加 `rank-3 NCL length axis {2} (keepdims 0/1)`；**无新 kernel/ELF/runtime/plan ABI/guard/preflight/阈值/默认行为变更**；rank-4 NCHW / rank-3 NLC / rank-2 NC Reduce 与 GAP/GMP、Q11 Mean/Sum/Max/Min 不变。**fail-closed**：空/全轴（omitted）ncl1d rank-3、`na != {2}`（C 轴 `{1}`、N 轴 `{0}`、多轴）、lifted buffer layout/rank/H/W/C/Cp 不符、`inner > MAX_DIM` → `E_LOWERING`；非 f16 `E_LOWERING`/`E_DTYPE`；动态 shape `E_DYNAMIC_SHAPE`/`E_GRAPH`；越界 axes `E_ATTR_VALUE`/`E_SHAPE_INFER`；不静默降级/错算。**限制**：仅长度轴 `{2}`/`{-1}`、仅 f16 静态、ReduceProd f32 累乘+f16 输出（IEEE 溢出→inf、下溢→0）、NCL 输入须来自 1-D 生产者（Conv1d/BN1d lift 的 ncl1d rank-4 buffer）；`keepdims=0` 输出 rank-2 NC；仅主机 `interpret` 对拍，**未真机验证，不得写 device proven**；未做训练/反向/动态 shape/多输出。测试：`tools/test_xmnpu_onnx_reduceprod_ncl1d.py` **171/171 PASS**（独立显式 per-(n,c) 循环 numpy fp64 乘积参考；全用例最大误差 `0.0256348`（`bn_rand_prod_n2_c5_l33_kd1`，f16 舍入，非 bug）；conv_add 0.000291377、conv_relu_prod 0.000357896、large_val 0、zero_prod 0.000469565；负例 9 项全 fail-closed）；旧测试 `tools/test_xmnpu_onnx_reduce_ncl1d.py` 更新（`neg ReduceProd` 改断言 C 轴 `{1}` 仍拒绝）后仍 **460/460 PASS**；主机回归 **52 条目（51 测试脚本 + py_compile）+ QA 26/26 全 RC=0**（prod1d 171、reduce_ncl1d 460、in1d 45、bn1d 41、conv1d 13、conv1d_batch 19、conv_batch 15、convtranspose 33、convtranspose_batch 24、convtranspose1d 30、convtranspose1d_batch 35、pool1d 148、pool1d_ext 139、gap1d 111、gmp1d 76、globalmaxpool 86、io_ncl1d 52、softmax 25、resize 36、slice 8、slice1d 38、split1d 33、bcast 35、bcast_pos 40、bcast_old 16、pad1d 65、concat1d 32、gemm_transa 63、gemm_transa_dynamic 23、gemm_rank2_m 46、matmul_rank2_m 24、matmul_batch 19、IR 36、lowering 311、passes 35、guard 209、preflight 65、runner_preflight 14、frame_manifest 13、doc_counts 15/15、e2e_registry 5、e2e_model 29、p4_evidence 8、compile 32、robustness 40、ops_kernels 8、ulp_report 23/23、ulp_accum PASS、ulp_phase1 PASS、layout_ops 30、ncl1d_act 23、checker 15/15；fixtures 仅临时只读 symlink、跑后删除；`models/reports/p4_robustness.json` 已还原）。**计数（最终 main 实测）**：根 `tools/*.py` 312、根 `notes/*.md` 405 / `notes/` 顶层 408 文件、`git ls-files sdk/xmnpu` 862 files（基线 860 + 2 新文件）；字节见 `notes/xmnpu-p3-sdk-sync-20261228-r105.md` §6。**验收口径与结论不变**：沿用顶部 ULP Path C 裁定；验收 2 PASS（Path C 口径）、验收 3/4 PARTIAL，Gate M1 PASS、Gate M4 项1 PASS 项2/3/4 PARTIAL；真实模型真机 17 = 15 f16 + 2 int8、5 合成非 CNN 单列、tinyyolov3 非目标；详见 `notes/xmnpu-p3-sdk-sync-20261228-r105.md` 与 `notes/xmnpu-toolchain-status.md` §159。**仅主机/离线，未触设备/adb/su/NPU/重启；不 push；不得写 device proven。**

> **2026-12-28 Round 104 Q11 P1 rank-3 NCL `[N,C,L]` 长度轴 ReduceMean/Sum/Max/Min 主机 lowering 集成与文档/SDK 同步（仅主机/离线；不改验收口径/阈值/guard/模型注册表结论）**：Round 104（`flash/integrate-r104`，基线 `1bd8b47` = Round 103 校准提交；保留 Round80–R103 全部内容，含 R103 Q10 InstanceNormalization rank-3 NCL（1-D）、R102 动态 Gemm `transA=1`、R101 Q8 计数工具与 ULP smoke 修复、R99 常量 A `transA=1`）：源分支 `qwen/reduce-ncl1d-l@8a6af50`（基线 `6e0a8f5` = Round 102 同步提交，已在 main；源分支未含 R103），仅 cherry-pick `8a6af50` → 提交 `2fff43a`，自动合并无冲突、未带源分支基线历史；diff vs `1bd8b47` 恰 3 files +822/-5（`tools/xmnpu_lowering.py` +65/-5、新建 `tools/test_xmnpu_onnx_reduce_ncl1d.py` 641 行（460 项）、新建 `notes/xmnpu-p1-ncl1d-reduce.md` 121 行）；IR registry 87、`LOWERING_OPS` 49 不变；`xmnpu_ir.py`/importer/registry/内核库/ELF/ABI/guard/preflight/阈值/默认行为/模型注册表结论未改。**语义**：ONNX `ReduceMean/ReduceSum/ReduceMax/ReduceMin`（opset 13–17）rank-3 **NCL** `[N,C,L]`（ncl1d lifted，物理 `NHWC [N,1,L,Cp]`，`Cp=align16(C)`）**长度轴** `axes=[2]`/`[-1]`、`keepdims=0/1` **Stage A 主机 lowering**：f16、静态 shape、N≥1/C≥1/L≥1；复用既有 `xmnpu_ops.reduce`（`outer=N, D=L, inner=Cp`，与 rank-3 NCL GlobalMaxPool 同一原语）；`keepdims=1` → 逻辑 `[N,C,1]`（ncl1d，物理 `[N,1,1,Cp]`），`keepdims=0` → 逻辑 `[N,C]` rank-2 NC（物理 `[N,Cp]`，IO 只读 `:C`，padding 通道不泄入）；**Mean/Sum/Max/Min 四算子全部完成**；`_lower_reduce` 新增 `elif rank == 3 and r.get("ncl1d")` 分支，入口 rank-3 解包按 `ncl1d` 区分 NCL/NLC；`LOWERING_OPS` 四条 reduce strategy 文案追加 "rank-3 NCL length axis {2} (keepdims 0/1)"；**无新 kernel/ELF/runtime/plan ABI/guard/preflight/阈值/默认行为变更**；rank-4 NCHW / rank-3 NLC / rank-2 NC Reduce 与 GlobalAveragePool/GlobalMaxPool 不变。**fail-closed**：空/全轴（omitted）ncl1d rank-3、`na != {2}`（C 轴 `{1}`、N 轴 `{0}`、多轴）、ReduceProd（padding 零污染乘积）、lifted buffer layout/rank/H/W/C/Cp 不符、`inner > MAX_DIM` → `E_LOWERING`；非 f16 `E_LOWERING`/`E_DTYPE`；动态 shape `E_DYNAMIC_SHAPE`/`E_GRAPH`；越界 axes `E_ATTR_VALUE`/`E_SHAPE_INFER`；不静默降级/错算。**限制**：仅长度轴 `{2}`/`{-1}`、仅 f16 静态、NCL 输入须来自 1-D 生产者（Conv1d/BN1d lift 的 ncl1d rank-4 buffer）；`keepdims=0` 输出 rank-2 NC；仅主机 `interpret` 对拍，**未真机验证，不得写 device proven**；未做训练/反向/动态 shape/多输出。测试：`tools/test_xmnpu_onnx_reduce_ncl1d.py` **460/460 PASS**（独立显式 per-(n,c) 循环 numpy fp32 参考；全用例最大误差 `0.00446606`（conv_add）；分项 max 0.000488/0.00238/0/0.000513/0.00162/0.000932/0.000629/0.000528/0.000316/0.000374/8.26e-05；负例 9 项全 fail-closed）；主机回归 **52 条目（51 测试脚本 + py_compile）+ QA 26/26 全 RC=0**（reduce_ncl1d 460、in1d 45、bn1d 41、conv1d 13、conv1d_batch 19、conv_batch 15、convtranspose 33、convtranspose_batch 24、convtranspose1d 30、convtranspose1d_batch 35、pool1d 148、pool1d_ext 139、gap1d 111、gmp1d 76、globalmaxpool 86、io_ncl1d 52、softmax 25、resize 36、slice 8、slice1d 38、split1d 33、bcast 35、bcast_pos 40、bcast_old 16、pad1d 65、concat1d 32、gemm_transa 63、gemm_transa_dynamic 23、gemm_rank2_m 46、matmul_rank2_m 24、matmul_batch 19、IR 36、lowering 311、passes 35、guard 209、preflight 65、runner_preflight 14、frame_manifest 13、doc_counts 15/15、e2e_registry 5、e2e_model 29、p4_evidence 8、compile 32、robustness 40、ops_kernels 8、ulp_report 23/23、ulp_accum PASS、ulp_phase1 PASS、layout_ops 30、ncl1d_act 23、checker 15/15；fixtures 仅临时只读 symlink、跑后删除；`models/reports/p4_robustness.json` 已还原）。**计数（最终 main 实测）**：根 `tools/*.py` 311、根 `notes/*.md` 404 / `notes/` 顶层 407 文件、`git ls-files sdk/xmnpu` 860 files（基线 857 + 3 新文件）；字节见 `notes/xmnpu-p3-sdk-sync-20261228-r104.md` §6。**验收口径与结论不变**：沿用顶部 ULP Path C 裁定；验收 2 PASS（Path C 口径）、验收 3/4 PARTIAL，Gate M1 PASS、Gate M4 项1 PASS 项2/3/4 PARTIAL；真实模型真机 17 = 15 f16 + 2 int8、5 合成非 CNN 单列、tinyyolov3 非目标；详见 `notes/xmnpu-p3-sdk-sync-20261228-r104.md` 与 `notes/xmnpu-toolchain-status.md` §158。**仅主机/离线，未触设备/adb/su/NPU/重启；不 push；不得写 device proven。**

> **2026-12-28 Round 103 Q10 P1 InstanceNormalization rank-3 NCL（1-D）主机 lowering 集成与文档/SDK 同步（仅主机/离线；不改验收口径/阈值/guard/模型注册表结论）**：Round 103（`flash/integrate-r103`，基线 `6e0a8f5` = Round 102 同步提交；保留 Round80–R102 全部内容，含 R102 动态 Gemm `transA=1`、R101 Q8 计数工具与 ULP smoke 测试修复、R99 常量 A `transA=1`）：源分支 `qwen/instancenorm1d@f9d91de`（基线 `2b59136` = Round 101 校准提交，已在 main；源分支未含 R102），仅 cherry-pick `ca1d7e2`（lowering）与 `f9d91de`（tests+notes）→ 提交 `5d8b0b2`、`c7e027b`，无冲突、未带源分支基线历史；diff vs `6e0a8f5` 恰 3 files +970/-30（`tools/xmnpu_lowering.py` +172/-30、新建 `tools/test_xmnpu_onnx_instancenorm1d.py` 694 行（45 项）、新建 `notes/xmnpu-p1-ncl1d-instancenorm.md` 104 行）；IR registry 87、`LOWERING_OPS` 49 不变；`xmnpu_ir.py`/importer/registry/内核库/ELF/guard/preflight/阈值/默认行为/模型注册表结论未改。**语义**：ONNX `InstanceNormalization`（opset 13–17 推理）rank-3 **NCL** `[N,C,L]`（1-D，H=1）**Stage A 主机 lowering**：f16、静态 shape、`N>=1`、单输出、`scale`/`B` 常量 rank-1 `[C]`（dtype 与输入一致）、`epsilon` 默认 1e-5；输出逻辑 `[N,C,L]`、物理 `NHWC [N,1,L,Cp]`（`Cp=align16(C)`）；**复用 rank-4 路径**：`_init_state` ncl_lift 消费者元组追加 `InstanceNormalization`（8 者），rank-3 输入 lift 到 rank-4 `[N,C,1,L]` 后在 lifted NHWC buffer 上以 `H=1, W=L` 调用既有 `xmnpu_ops.instance_norm_f16`（per-(n,c) 归约仅依赖空间维，`H*W=L` 与 1-D 归约一致；实测 rank-3 与 rank-4 `[N,C,1,L]` 物理输出**逐位一致** 0.0）；提取共享 `_instance_norm_channel_const`（原 rank-4 闭包，错误码/消息不变）、新增 `_ncl_operand_ready_for_in`（接受 lifted rank-4 `[N,C,1,L]` 与 rank-3 GAP 输出 `[N,C,1]`，拒绝 NLC rank-3）与 `_lower_instance_norm_ncl1d`（`out_shape==in_shape`、`N,C,L>=1`、`epsilon` 非有限/`<=0` 拒绝、**超限守卫 `N*L*Cp > 512*65535` → `E_LOWERING`**、ready 注册 `{"rank":4,"N","H":1,"W":L,"C","Cp","logical_shape":(N,C,1,L),"ncl1d":True,"ncl_logical_shape":(N,C,L)}`、`stats["instance_norm_ops"]+=1`）；`_lower_instance_norm` 开头 rank-3 分发，**rank-4 NCHW 路径逐字节不变**；**无新 kernel/ELF/runtime/plan ABI/guard/preflight/阈值/默认行为变更**。**fail-closed**：rank-2 `E_SHAPE_INFER`、rank-5 `E_LOWERING`、NLC rank-3 `E_LOWERING`（hint 改写 NCL）、动态 shape、非 float、scale/B 长度/dtype 错、非常量 scale/B `E_LOWERING`、epsilon<0 `E_ATTR_VALUE`/<=0 或非有限 `E_LOWERING`、输出 shape 不符、超限 `E_LOWERING`。**限制**：仅 Stage A 主机 lowering（`interpret` 对拍），**未真机验证，不得写 device proven**；scale/B 必须常量；NLC rank-3 不支持；C 受 dense-cvt 总量守卫约束；未做训练/反向/动态 shape/多输出。测试：`tools/test_xmnpu_onnx_instancenorm1d.py` **45/45 PASS**（总体最大误差 `3.906e-3`，atol/rtol 2e-2；rank-3 vs rank-4 逐位一致 0.0；负例全 fail-closed）。主机回归 **51 条目（50 测试脚本 + py_compile）+ QA 26/26 全 RC=0**（in1d 45、bn1d 41、conv1d 13、conv1d_batch 19、conv_batch 15、convtranspose 33、convtranspose_batch 24、convtranspose1d 30、convtranspose1d_batch 35、pool1d 148、pool1d_ext 139、gap1d 111、gmp1d 76、globalmaxpool 86、io_ncl1d 52、softmax 25、resize 36、slice 8、slice1d 38、split1d 33、bcast 35、bcast_pos 40、bcast_old 16、pad1d 65、concat1d 32、gemm_transa 63、gemm_transa_dynamic 23、gemm_rank2_m 46、matmul_rank2_m 24、matmul_batch 19、IR 36、passes 35、lowering 311、guard 209、preflight 65、runner_preflight 14、frame_manifest 13、doc_counts 15/15、ulp_report 23/23（worktree SKIP；main 真实多 key npz 23/23）、ulp_accum PASS、ulp_phase1 PASS、e2e_registry 5、e2e_model 29、p4_evidence 8、compile 32、robustness 40、ops_kernels 8、layout_ops 30、ncl1d_act 23、checker 15/15、QA 26/26）；计数（最终 main 实测）根 `tools/*.py` **310**、根 `notes/*.md` **402** / `notes/` 顶层 **405** 文件、`git ls-files sdk/xmnpu` **857** files（基线 854 + 3 新文件：新测试 + p1 笔记 + 同步记录）。**验收口径/证据结论不变**（沿用顶部 ULP Path C 裁定与 R102 结论）：验收 2 PASS（Path C 口径）、验收 3/4 PARTIAL；Gate M1 PASS；Gate M4 项1 PASS、项2/3/4 PARTIAL；真实模型真机 17 = 15 f16 + 2 int8、5 合成非 CNN 单列、tinyyolov3 非目标。详见 `notes/xmnpu-p3-sdk-sync-20261228-r103.md` 与 `notes/xmnpu-toolchain-status.md` §157。**仅主机/离线，未触设备/adb/su/NPU/重启；不 push；不得写 device proven。**

> **2026-12-28 Round 102 Q9 P1 Gemm transA=1 动态 A 主机 lowering 集成与文档/SDK 同步（仅主机/离线；不改验收口径/阈值/guard/模型注册表结论）**：Round 102（`flash/integrate-r102`，基线 `2b59136` = Round 101 校准提交；保留 Round80–R101 全部内容，含 R99 常量 A transA=1、R100 Q7、R101 Q8 计数工具与 ULP smoke 测试修复）：源分支 `qwen/gemm-transa-dyn@7f05794`（父 `cacf090` = R99 校准，已在 main；未含 R100/R101），仅 cherry-pick `7f05794` → 提交 `e84533a`，无冲突、未带源分支基线历史；diff vs `2b59136` 恰 3 files +589/-22（`tools/xmnpu_lowering.py` +86/-22、新建 `tools/test_xmnpu_onnx_gemm_transa_dynamic.py` 402 行（23 项）、`notes/xmnpu-p1-matmul-batch.md` +101/-0）；IR registry 87、`LOWERING_OPS` 49 不变；`xmnpu_ir.py`/importer/registry/内核库/ELF/guard/preflight/阈值/默认行为/模型注册表结论未改。**语义**：Gemm `transA=1` 新增**动态 A**（图输入或上游 op（Add/Mul 等）输出，逻辑 shape `[K,M]`、f16、静态、rank-2）× 常量 B `[K,N]`（transB=0）或 `[N,K]`（transB=1）→ 输出 `[M,N]` f16；alpha/beta/C 广播与转置规则与 transA=0/常量 transA=1 一致。动态 A 先 `_ensure_ready` 取 ready rank-2 buffer `[N=K, Cp=_align(M)]`，lowering 生成**每输出行 1 个 copy2d 节点、共 M 个**，转置物化为物理 `[M, Cp=_align(K)]` f16（零初始化 scratch 保证通道 padding 为 0，并补全 `out_bytes`），随后复用既有 rank-2 Gemm/1x1-conv GEMM 路径；无新 kernel/ELF/runtime/ABI。常量 A 路径、transA=0 Gemm/MatMul、legacy IR 保持不变。**fail-closed**：动态 A 非 rank-2 → `E_LOWERING`（常量 A 非 rank-2 仍 `E_SHAPE_INFER`）；f32/f64 动态 A → `E_LOWERING`（hint 常量 A 或 f16 动态 A）；view 操作数 → `E_LOWERING`；ready buffer 布局不符 → `E_LOWERING`；形状与输出所需 `[K,M]` 不符 → `E_SHAPE_INFER`；动态 B、`transA∉{0,1}`、非法 C → 既有结构化诊断；rank-3/4 动态 A 在导入期 `E_SHAPE_INFER`；不静默把 transA=1 当 0。**限制**：仅 rank-2 Gemm；动态 A 仅 f16 rank-2 物化 buffer（图输入/上游 op 输出，不支持 view/转置链）；物化引入 O(M) 个 copy2d 节点（M 大时节点数线性增长）；**仅主机 `interpret` 对拍，未真机验证，不得写 device proven**。测试：`tools/test_xmnpu_onnx_gemm_transa_dynamic.py` **23/23 PASS**（worst positive `max_err=0.006886`，atol/rtol 2e-2；1 参考自校验 + 14 正例（M=1/2/3/5、K=1/3/16、N=1/4/16、transB=0/1、alpha/beta、C omit/vec/scalar/full/row1/rowm、A 来源 input/Add/Mul）+ 8 负例 fail-closed）。主机回归 **50 条目（49 测试脚本 + py_compile）+ QA 26/26 全 RC=0**（gemm_transa_dynamic 23/23、gemm_transa 63、gemm_rank2_m 46、matmul_rank2_m 24、matmul_batch 19、IR 36、passes 35、lowering 311、guard 209、preflight 65、runner_preflight 14、frame_manifest 13、doc_counts 15/15、ulp_report 23/23（worktree SKIP）/23/23（main 真实多 key npz，含 R101 修复保持）、e2e_registry 5、e2e_model 29、p4_evidence 8、conv1d 13、conv1d_batch 19、conv_batch 15、convtranspose 33、convtranspose_batch 24、convtranspose1d 30、convtranspose1d_batch 35、pool1d 148、gap1d 111、gmp1d 76、globalmaxpool 86、bn1d 41、io_ncl1d 52、softmax 25、resize 36、slice1d 38、split1d 33、bcast 35、bcast_pos 40、pad1d 65、concat1d 32、layout_ops 30、compile 32、robustness 40、ops_kernels 8、QA 26/26；另附加 checker 15/15、ncl1d_act 23、pool1d_ext 139、slice 8、bcast_old 16）；计数（最终 main 实测）根 `tools/*.py` **309**、根 `notes/*.md` **400** / `notes/` 顶层 **403** 文件、`git ls-files sdk/xmnpu` **854** files（基线 852 + 2 新文件：新测试 + 同步记录）。**验收口径/证据结论不变**（沿用顶部 ULP Path C 裁定与 R101 结论）：验收 2 PASS（Path C 口径）、验收 3/4 PARTIAL；Gate M1 PASS；Gate M4 项1 PASS、项2/3/4 PARTIAL；真实模型真机 17 = 15 f16 + 2 int8、5 合成非 CNN 单列、tinyyolov3 非目标。详见 `notes/xmnpu-p3-sdk-sync-20261228-r102.md` 与 `notes/xmnpu-toolchain-status.md` §156。**仅主机/离线，未触设备/adb/su/NPU/重启；不 push；不得写 device proven。**

> **2026-12-28 Round 99 P1 Gemm transA=1 常量 A 主机 lowering 集成（仅主机/离线；不改验收口径/阈值/guard/模型注册表结论）**：Round 99（`flash/integrate-r99`，基线 `c626990` = Round 98 校准提交；保留 Round80–R98 全部内容，含 Q5 Pool1d 与 R98 Pool1d dilation/ceil）：源分支 `qwen/gemm-transa@064c664`，仅 cherry-pick `2a0ee21`（lowering：`_attr_bool01` + Gemm 常量 A transA=1 物化 A^T）与 `064c664`（新 `tools/test_xmnpu_onnx_gemm_transa.py` 63 项 + `notes/xmnpu-p1-matmul-batch.md` 追加），提交 `9a5803e`/`6509f04`；**未带源分支基线历史**；无冲突；diff vs `c626990` 3 files +656/-20（`tools/xmnpu_lowering.py` +79/-20、`tools/test_xmnpu_onnx_gemm_transa.py` 477 行新建、`notes/xmnpu-p1-matmul-batch.md` +100/-0）；IR registry 87、`LOWERING_OPS` 49 不变；`xmnpu_ir.py`/importer/registry/内核库/ELF/guard/preflight 未改。**语义**：Gemm `transA=1` **仅 rank-2、A 必须常量**（initializer/Constant/常量折叠子图）、A shape `(K,M)`，物化 `A^T` 为物理 NLC rank-2 f16 缓冲 `[M,_align(K)]`（通道零填充）后复用现有 rank-2 Gemm/1x1 conv GEMM 路径（`stats["gemm_fused_conv"] >= 1`、输出 NC）；`_attr_bool01` 严格 0/1（2/-1/1.0/"1"/None/tuple/list → `E_ATTR_VALUE`，缺省 0）；**动态 A + transA=1 → `E_LOWERING` fail-closed**（hint 建议主机侧 Transpose 常量折叠或 `[M,K]` + transA=0）；**rank-3 batched Gemm transA=1 在 importer 即 `E_SHAPE_INFER` fail-closed**（`Gemm requires 2-D A and B (use MatMul for batched inputs)`，transA=0 同）；**transA=0 Gemm/MatMul 与 legacy IR 不变**（`mlp_tabular`/`mnist`/`mobilenetv2`/`googlenet`/`efficientnet_lite4` 5 模型 legacy IR 与基线 `c626990` 逐字节一致）；无新 ELF/kernel/runtime/ABI/guard/阈值/默认行为/验收口径变更。测试：`tools/test_xmnpu_onnx_gemm_transa.py` **63/63 PASS**（max_abs 0.01023，atol/rtol 2e-2）；主机回归 **45 条目（44 测试脚本 + py_compile）+ QA 26/26 全 RC=0**（gemm_rank2_m 46、matmul_rank2_m 24、matmul_batch 19、IR 36、passes 35、lowering 311、guard 209、preflight 65、runner_preflight 14、frame_manifest 13、softmax 25、resize 36、ncl1d_act 23、conv1d 13、conv1d_batch 19、conv_batch 15、convtranspose 33、convtranspose_batch 24、convtranspose1d 30、convtranspose1d_batch 35、pool1d_ext 139、pool1d 148、gap1d 111、gmp1d 76、globalmaxpool 86、bn1d 41、io_ncl1d 52、slice1d 38、split1d 33、slice 8、bcast 35、bcast_pos 40、concat1d 32、pad1d 65、layout_ops 30、compile 32、robustness 40、ops_kernels 8、p4_evidence 8、ulp_report 23/23、e2e_registry 5、e2e_model 29；另附加 bcast_old 16/16）；**仅主机/离线，未触设备/adb/su/NPU/重启；不 push；不得写 device proven**；验收结论不变：验收 2 PASS（Path C 口径）、验收 3/4 PARTIAL，Gate M1 PASS、Gate M4 项1 PASS 项2/3/4 PARTIAL；真实模型真机 17 = 15 f16 + 2 int8、5 合成非 CNN 单列、tinyyolov3 非目标；详见 `notes/xmnpu-p3-sdk-sync-20261228-r99.md` 与 `notes/xmnpu-toolchain-status.md` §153。

> **2026-12-28 Round 100 Q7 设备队列证据整理集成与 R99 计数笔误更正（仅主机/离线；不改验收口径/阈值/guard/模型注册表结论）**：Round 100（`flash/integrate-r100`，基线 `cacf090` = Round 99 校准；保留 Round80–R99 全部内容）：源分支 `qwen/device-evidence@30dd68d`，仅 cherry-pick `ab95628`（新增只读校验脚本 `tools/check_device_queue_evidence.py` 245 行）与 `30dd68d`（新增 `notes/xmnpu-p4-device-rerun-20261226.md` 160 行），无冲突、未带源分支基线历史；Q7 diff 恰 2 files +405/-0；无其它源码/测试/配置改动。**Q7 是既有 2026-12-26 设备队列复跑证据的整理记录，不是新的设备实验**：证据源 `.tmp_device_queue/` 全程只读未改，本轮未重跑设备/未触 adb/su/NPU/重启、未写新设备结论，不得写 device proven；保留全部 limitations：int8 2 模型不在队列且存在 `dry_run` 口径冲突（主报告 `mode=dry_run`/`status=fail`/`precision=f32` vs `models.json` e2e 标 `status=pass`/`mode=device` 引 12-23 证据，如实并存不裁决）、5 个 synthetic 非 CNN 模型单列不在本队列、编译 HEAD/commit 未记录、`preflight_summary.json` `plan_sha256` 为 null/`sha_match=false`（实际 sha 断言在 preflight log/设备报告 15/15 一致）、未做快照门禁、新报告未入库 `models/reports/`。校验脚本运行 RC=0（**15/15 PASS**、plan sha/bytes/tile 与冻结注册表一致、device_compare 与旧队列 15/15 一致、健康 47 条 ok/root_uid_0、boot_id 唯一、QUEUE_EXIT=0、bench 正常）。**R99 计数笔误更正（非验收结论变化）**：R99 同步记录原写根 `tools/*.py` 348（基线 `c626990` 347），实测 main 顶层 = **305**（基线 304，R99 新增 `test_xmnpu_onnx_gemm_transa.py`），已改为 305/304 并注明更正说明；R99 notes 395 md / 398 files 与 sdk tracked 845 / 21,182,197 B 不变；仅计数笔误更正，不改验收口径/证据结论。主机回归 **47 条目（46 测试脚本 + py_compile）全 RC=0** + QA 26/26（36.8s，FAILS []；详细计数见同步记录 §5）。**验收口径不变**（沿用顶部 ULP Path C 裁定与 R99 结论）：验收 2 PASS（Path C 口径）、验收 3/4 PARTIAL，Gate M1 PASS、Gate M4 项1 PASS 项2/3/4 PARTIAL；真实模型真机 17 = 15 f16 + 2 int8、5 合成非 CNN 单列、tinyyolov3 非目标；详见 `notes/xmnpu-p3-sdk-sync-20261228-r100.md` 与 `notes/xmnpu-toolchain-status.md` §154。**仅主机/离线，未触设备/adb/su/NPU/重启；不 push；不得写 device proven。**

> **2026-12-28 Round 101 Q8 文档计数校验工具集成 + ULP smoke 测试环境缺陷修复 + SDK 同步（仅主机/离线；不改验收口径/阈值/guard/模型注册表结论）**：Round 101（`flash/integrate-r101`，基线 `a9fd0a8` = Round 100 校准提交；保留 Round80–R100 全部内容）：源分支 `qwen/doc-count-tool@754768c`，仅 cherry-pick `4776ac4`（新增只读计数工具 `tools/xmnpu_doc_counts.py` 488 行 + 自包含测试 `tools/test_xmnpu_doc_counts.py` 401 行（15 项），提交 `34d04aa`）与 `754768c`（新增 `notes/xmnpu-p4-doc-count-tool.md` 172 行，提交 `55b4f3e`），无冲突、未带源分支基线历史；Q8 diff 恰 3 files +1061/-0；**计数工具只读（仅标准库）**，分口径输出 `tools_top_level_py`/`notes_md`/`notes_top_level_files` 与 `sdk/xmnpu` 的 `tracked`（git 索引）/`disk`（磁盘递归含 ignored）/`du`（含目录 inode）并标注 `source`，`--expected` 可比对，不改任何文档/工具语义；`xmnpu_ir.py`/importer/registry/内核库/ELF/guard/preflight/阈值/默认行为/模型注册表结论未改。Q8 笔记 `notes/xmnpu-p4-doc-count-tool.md` 的旧快照计数（394 md/397 files、tools 306、sdk 843/21,122,176 B、du 21,163,476 B；Q8 完成消息中 `notes_md=394` 亦为旧快照）按 R101 实测修正（399 md/402 files、tools 308、sdk tracked 852 等），工具语义不变。**ULP smoke 测试环境缺陷修复（仅测试健壮性，非产品语义/验收变化；提交 `97fb042`，1 file `tools/test_xmnpu_ulp_report.py` +41/-4）**：`test_real_repo_smoke` 原取 `found[0]` 且不带 `--npz-key`，main 首个候选 `artifacts/xmnpu/fsr402_scale/ref_480x360_seed0.npz` 为 30-key npz（含 `input`/`output`/`passNN`/`meta`），CLI 按原语义返回 `rc=2`（`npz_ambiguous_key`），致 main 上 R100 该测试 1/23 失败；worktree `artifacts` 为 symlink、`os.walk` 不跟随故此前 SKIP 未暴露。修复为逐候选尝试、`.npz` 确定性选 key（`input` 优先，否则字典序首个），仅多 key 传 `--npz-key`，非 float/空/不可读跳过，无合格候选明确 SKIP 返回；自对拍仍断言 `status=="ok"`、`max_ulp==0`。**未改 `tools/xmnpu_ulp_report.py` CLI 主逻辑**（多 key 无 `--npz-key` 仍 `rc=2`）；ULP 严格诊断结论与 Path C 口径不变。验证：main 真实环境（有 npz）**23/23 PASS**（`INFO real_repo_smoke: multi-key npz ref_480x360_seed0.npz -> --npz-key input`）；worktree 无 npz 时明确 `SKIP` 且 **23/23 PASS**。主机回归 **48 条目（47 测试脚本 + py_compile）全部 RC=0**（含 doc_counts 15/15、checker 15/15、gemm_transa 63、gemm_rank2_m 46、matmul_rank2_m 24、matmul_batch 19、IR 36、passes 35、lowering 311、guard 209、preflight 65、runner_preflight 14、frame_manifest 13、QA 26/26、softmax 25、resize 36、ncl1d_act 23、conv1d 13、conv1d_batch 19、conv_batch 15、convtranspose 33、convtranspose_batch 24、convtranspose1d 30、convtranspose1d_batch 35、pool1d_ext 139、pool1d 148、gap1d 111、gmp1d 76、globalmaxpool 86、bn1d 41、io_ncl1d 52、slice1d 38、split1d 33、slice 8、bcast 35、bcast_pos 40、bcast_old 16、concat1d 32、pad1d 65、layout_ops 30、compile 32、robustness 40、ops_kernels 8、p4_evidence 8、ulp_report 23（worktree SKIP）/23（main 真实 npz）、e2e_registry 5、e2e_model 29）；计数（最终 main 实测）根 `tools/*.py` **308**、根 `notes/*.md` **399** / `notes/` 顶层 **402** 文件、`git ls-files sdk/xmnpu` **852** files（基线 848 + 4 新文件）。**验收口径/证据结论不变**（沿用顶部 ULP Path C 裁定与 R100 结论）：验收 2 PASS（Path C 口径）、验收 3/4 PARTIAL；Gate M1 PASS；Gate M4 项1 PASS、项2/3/4 PARTIAL；真实模型真机 17 = 15 f16 + 2 int8、5 合成非 CNN 单列、tinyyolov3 非目标。详见 `notes/xmnpu-p3-sdk-sync-20261228-r101.md` 与 `notes/xmnpu-toolchain-status.md` §155。**仅主机/离线，未触设备/adb/su/NPU/重启；不 push；不得写 device proven。**

> **2026-12-28 Round 98 P1 rank-3 NCL Pool1d dilation/ceil_mode 主机 lowering 集成（仅主机/离线；不改验收口径/阈值/guard/模型注册表结论）**：仅 cherry-pick `qwen/pool1d-ext@75814b7`（4 files +693/-32）到 `flash/integrate-r98`（基线 `69212df` = Round 97 校准；保留 R80–R97、ULP Path C、AB2b）；`tools/xmnpu_lowering.py` rank-3 NCL f16 `MaxPool` 支持 `dilation>1` / `ceil_mode=1`、`AveragePool` 支持 `ceil_mode=1`（AveragePool 无 `dilations` 属性，ONNX checker 拒绝），**仅经 gather+tile fallback**；kc-asm 路径仅 `dil==1 and ceil_mode==0` 使用，否则回退 fallback；rank-4 2D pool `dilation`/`ceil` 仍 fail-closed 且逐字节不变（12 例 plan md5 一致）；`tools/test_xmnpu_onnx_pool1d.py` 旧负例改正例（148/148），新增 `tools/test_xmnpu_onnx_pool1d_ext.py` 139/139；主机回归 39 条目全 RC=0 + QA 26/26；**未触设备、不得 device proven**；无新 ELF/kernel/ABI/guard/阈值/默认行为/验收口径变更；验收结论不变：验收 2 PASS（Path C 口径）、验收 3/4 PARTIAL，Gate M1 PASS、Gate M4 项1 PASS 项2/3/4 PARTIAL；真实模型真机 17 = 15 f16 + 2 int8、5 合成非 CNN 单列、tinyyolov3 非目标；详见 `notes/xmnpu-p3-sdk-sync-20261228-r98.md` 与 `notes/xmnpu-toolchain-status.md` §152。

> **2026-12-28 Round 97 P1 rank-3 NCL Softmax + Resize 主机 lowering 集成与 `_expand_resize_nearest` 修正（仅主机/离线；不改验收口径/阈值/guard/模型注册表结论）**：Round 97（`flash/integrate-r97`，基线 `6c571b5` = Round 96 同步 + ULP Path C 文档 `5c66a2b` + AB2b 备注；保留 Round80–R96 全部内容）：仅 cherry-pick `qwen/resize-softmax@54a220f`（lowering+ops）与 `1875b9d`（tests+note），**未带源分支基线历史**；两提交无冲突；diff vs `6c571b5` = 5 files +1096/-7（`tools/xmnpu_lowering.py` +115/-6、`tools/xmnpu_ops.py` +10/-1、`tools/test_xmnpu_onnx_ncl1d_resize.py` 452 行新建、`tools/test_xmnpu_onnx_ncl1d_softmax.py` 373 行新建、`notes/xmnpu-p1-ncl1d-resize-softmax.md` 146 行新建）；IR registry 87、LOWERING_OPS 49 不变。**语义**：rank-3 NCL `[N,C,L]` f16 `Softmax` **仅 `axis=1 (C)`**（NLC 仅 `axis=2`；NCL `axis=0/2` 与 NLC `axis=0/1` fail-closed `E_LOWERING`）；rank-3 NCL `Resize` **仅 nearest/asymmetric/floor**、**N/C 必须不变**、输入必须 lifted ncl1d，linear/cubic/half_pixel/align_corners/pytorch_half_pixel/round_prefer_* /ceil 等 fail-closed；`tools/xmnpu_ops.py::_expand_resize_nearest` 修正 vertical-identity+horizontal-非-identity 的旧覆盖 bug（`elif hsrc is not None:` → `elif hsrc == x:`；`_horizontal_copy_chunks` 仅真 identity 返回源 `x`），**只修复既有损坏用例，正确旧行为逐字节不变**，rank-4 回归 6 例覆盖（双 identity、vert-id+horiz up 2x、vert-id+horiz down 0.5x、vert-up+horiz-id、双 2x、双 mixed）；输出恒为 rank-4 lifted ncl1d ready；rank-2/rank-4 路径不变（除上述修复用例）。**host-only**：仅主机 `interpret` 对拍，未真机验证，不得写 device proven；无新 ELF/kernel/runtime/plan ABI；不改 guard/preflight/waiver/阈值/默认行为/融合框架/QA；`xmnpu_ir.py`/`xmnpu_onnx_importer.py`/registry 未改。测试：softmax **25/25**、resize **36/36**（正例最大误差 Softmax ≤0.001247、NCL scales ≤8.58e-03、NCL sizes ≤1.51e-02、链式 ≤3.92e-03、rank-4 回归 ≤9.76e-04）；主机回归 **37 条目 + QA 26/26 全绿**（全部 RC=0，含 lowering 311、IR 36、passes 35、guard 209、preflight 65、runner_preflight 14、frame_manifest 13、ops_kernels 8/8、p4_evidence 8/8、ulp_report 23/23（1 条件 SKIP：无 npz）、e2e_registry 5/5、e2e_model 29/29、slice1d 38、split1d 33、slice 8、bcast 35、bcast_pos 40、layout_ops 30、compile 32、robustness 40 等）；详见 `notes/xmnpu-p3-sdk-sync-20261228-r97.md`。**验收口径不变**（按顶部 ULP Path C 裁定）：验收 2 PASS（Path C 口径）、验收 3/4 PARTIAL，Gate M1 PASS、Gate M4 项1 PASS 项2/3/4 PARTIAL；真实模型真机 17 = 15 f16 + 2 int8、5 合成非 CNN 单列、tinyyolov3 非目标。**仅主机/离线，未触设备/adb/su/NPU/重启；不 push；不得写 device proven**。

> **2026-12-28 Round 96 P1 rank-3 NCL 逐点常量位置/批次广播（Stage C）主机 lowering 集成（仅主机/离线；不改验收口径/阈值/guard/模型注册表结论）**：Round 96（`flash/integrate-r96`，基线 `7d280de` = Round 95 同步 + P2 TMA-in-loop/loop8 决策 note；保留 Round80–R95 全部内容）：仅 cherry-pick `qwen/bcast-pos@a6f6fbe` 单提交（4 files +671/-41：`tools/xmnpu_lowering.py` +101/-27、`tools/test_xmnpu_onnx_ncl1d_bcast.py` +10/-14（35/35）、`tools/test_xmnpu_onnx_ncl1d_bcast_pos.py` 427 行新建（40/40）、`notes/xmnpu-p1-ncl1d-bcast-pos.md` 133 行新建）；无冲突自动合并，提交 `effca50`，diff vs `7d280de` 4 files +671/-41；IR registry 87、`LOWERING_OPS` 49 不变；上游 note §3 diffstat `+111/−41` 按实测修正为 `+101/−27`。**语义**：rank-3 NCL `[N,C,L]` f16 逐点 `Add`/`Sub`/`Mul` **常量操作数位置/批次广播（Stage C）**——`[C,L]`/`[1,C,L]`/`[1,1,L]` 沿 N 广播，`[N,C,1]`（N>1）沿 L 广播；常量可在任一操作数位置，`Sub` 保持 ONNX 顺序；新增 `_materialize_rows_block` 以行块 tile/repeat 物化完整 NHWC f16 缓冲 `[N,1,L,Cp]`（`N*L` 行 × `Cp`，值 + `(Cp-C)` 零填充，全 hex 缓存）；标量/`[C,1]`/`[1,C,1]`/双 ncl1d 既有路径逐字节不变，输出仍为 rank-4 lifted ncl1d ready。**fail-closed**：`[1,L]`、rank-1 `[C]`、`[N,1,1]`、`[C,L,1]`、rank-4/5 → `E_LOWERING`/导入期 `E_SHAPE_INFER`；`[C,L']`/`[C',L]` → 导入期 `E_SHAPE_INFER`；动态 `[N,C,1]`/`[C,L]`/`[1,1,L]` `E_LOWERING`（动态位置/批次广播未实现）；f64 `E_DTYPE`；NLC/NCL 混用 `E_LOWERING`；物化缓冲随 `N*L` 线性增长（P1 已知取舍，无 stride-0 TMA）。无新 ELF/kernel/runtime/plan ABI；不改 guard/preflight/waiver/阈值/默认行为/融合框架/QA/验收口径/模型注册表结论；`xmnpu_ir.py`/importer/registry 未改。主机回归（全部 RC=0）：bcast_pos 40/40（最大误差 0.011019）、bcast 35/35（0.013078）、lowering 311/311、IR 36/36、passes 35/35、ncl1d_act 23、bn1d 41、conv1d 13、conv1d_batch 19、conv_batch 15、convtranspose 33、convtranspose_batch 24、convtranspose1d 30、convtranspose1d_batch 35、concat1d 32、pad1d 65、pool1d 144、gap1d 111、gmp1d 76、globalmaxpool 86、io_ncl1d 52、slice1d 38、split1d 33、slice 8、guard 209、preflight 65、runner_preflight 14、frame_manifest 13、p4_evidence 8/8、ulp_report 23/23（1 条件 SKIP：无 npz）、e2e_registry 5/5、e2e_model 29/29、QA 26/26、py_compile 全绿；文档/SDK 同步见 `notes/xmnpu-p3-sdk-sync-20261228-r96.md`。**仅主机/离线，未触设备/adb/su/NPU/重启；不 push；不得写 device proven**；位置/批次广播为 P1 主机支持，未真机验证。验收口径不变：Gate M1 PASS、验收 1 PASS、验收 2/3/4 PARTIAL、Gate M4 项1 PASS 项2/3/4 PARTIAL；真实模型真机 17 = 15 f16 + 2 int8、5 合成非 CNN 单列、tinyyolov3 非目标。

> **2026-12-28 Round 95 P1 rank-3 NCL Slice/Split 主机 lowering 集成（仅主机/离线；不改验收口径/阈值/guard/模型注册表结论）**：Round 95（`ice/integrate-r95`，基线 `52b9ddb` = Round 94 同步提交；保留 Round80–R94 全部内容）：仅 cherry-pick `qwen/slice-split@613e59e` 单提交（4 files +1086/-2：`tools/xmnpu_lowering.py` +166/-2、`tools/test_xmnpu_onnx_slice1d.py` 411 行新建（38/38）、`tools/test_xmnpu_onnx_split1d.py` 376 行新建（33/33）、`notes/xmnpu-p1-ncl1d-slice-split.md` 133 行新建）；无冲突，提交 `ed78efb`，diff vs `52b9ddb` 4 files +1086/-2；IR registry 87、LOWERING_OPS 49 不变。**语义**：rank-3 NCL `[N,C,L]` f16 `Slice`/`Split` 主机 lowering（消费 `ncl1d` lifted 表示，物理 NHWC `[N,1,L,Cp]`、逻辑 `[N,C,L]`、输出恒写 rank-4 lifted ncl1d ready；`_lower_slice` 提前 `_ensure_ready` 并把既有通道 step 检查加 `and not r.get("ncl1d")` 守卫；新增 `_ncl1d_geom`/`_lower_slice_ncl1d`/`_lower_split_ncl1d`）；纯拷贝/重排，纯 Slice/Split max error **0**，链式 0.000460885/0.000307381（ATOL_CHAIN=2e-2）；覆盖 axis N/C/L、负 axis/indices、N/L 正向 step、C 非对齐（`Cp_o=_align(C_o)` 逐段对齐）、L 奇偶、N=1/2、图输出 IO 与 Conv1d→Slice/Split→Relu/Concat/Pad 链；**fail-closed**：C 轴 step>1 `E_LOWERING`（hint 改写通道轴 Gather/逐通道 Slice 链）、负 step 全局拒绝、多轴 Slice `E_LOWERING`、strided N/L 上限 `length≤4096`/`N*length≤4096`（`rows≤65535`）、零尺寸输出/段 `E_SHAPE_INFER`、split 段和≠轴维 `E_SHAPE_INFER`、axis 越界 `E_ATTR_VALUE`、动态 shape/非 const 属性不支持。无新 ELF/kernel/runtime/plan ABI，无 guard/preflight/waiver/阈值/默认行为/融合框架/QA 改动，`xmnpu_ir.py`/importer/registry 未改。主机回归（全部 RC=0）：slice1d 38/38、split1d 33/33、slice 8/8、lowering 311/311、IR 36/36、passes 35/35、guard 209/209、preflight 65/65、conv1d 13、conv1d_batch 19、conv_batch 15、convtranspose 33、convtranspose_batch 24、concat1d 32、pad1d 65、pool1d 144、gap1d 111、gmp1d 76、globalmaxpool 86、bn1d 41、io_ncl1d 52、p4_evidence 8/8、ulp_report 23/23（1 条件 SKIP：无 npz）、e2e_registry 5/5、e2e_model 29/29、QA 26/26、py_compile 全绿；详见 `notes/xmnpu-p3-sdk-sync-20261228-r95.md`。**仅主机/离线，未触设备/adb/su/NPU/重启；不 push；不得写 device proven**；Slice/Split 为 P1 主机支持，未真机验证。验收口径不变：Gate M1 PASS、验收 1 PASS、验收 2/3/4 PARTIAL、Gate M4 项1 PASS 项2/3/4 PARTIAL；真实模型真机 17 = 15 f16 + 2 int8、5 合成非 CNN 单列、tinyyolov3 非目标。

> **2026-12-28 Round 94 P4 证据矩阵 + 严格 ULP 诊断只读工具集成（仅主机/离线；不改验收口径/阈值/guard/模型注册表结论）**：Round 94（`qwen/r94-r95`，基线 `08c47f2` = Round 93 校准提交；保留 Round80–R93 全部内容）：仅 cherry-pick `qwen/p4-matrix@337d226`（3 files +1463：`tools/xmnpu_p4_evidence.py` 912、`tools/test_xmnpu_p4_evidence.py` 416、`notes/xmnpu-p4-evidence-matrix.md` 135）与 `qwen/ulp-diag@f1ee33d`（3 files +1313：`tools/xmnpu_ulp_report.py` 734、`tools/test_xmnpu_ulp_report.py` 444、`notes/xmnpu-p4-ulp-diag.md` 135）；均无冲突，提交 `1b0ae1f`/`76528d3`，diff vs `08c47f2` 6 files +2776。两工具均为**只读诊断/复核**，不改编译器/内核/runtime/ELF/plan/guard/preflight/阈值/验收口径/模型注册表结论，不宣告新 PASS/达标。**P4 证据矩阵**（`tools/xmnpu_p4_evidence.py`，schema `xmnpu.p4_evidence_matrix.v1`，纯 stdlib）：对仓库证据做声明 vs 重算计数一致性核验，mismatches=0（registry 23、real_f16 15、real_int8 2、real device_pass 17、synthetic_noncnn 5、non_goal_local_fail 1、total_device_pass 22）；如实标记缺口（strict_ulp_coverage、same_precision_device_ab、ort_gpu_baseline、xnnl_baseline）；测试 8/8 PASS。**严格 ULP 诊断**（`tools/xmnpu_ulp_report.py`）：现状**严格 ≤2 ULP 当前 Fail**（`strict_ulp_required=false`，门禁仍 atol/rtol；max_ulp 多数远超 2），**atol 门禁 Pass**（15 f16 + 5 extended device PASS，fail_count=0）；根因为 f16 存储舍入逐层累积、conv bias device second-rounding、累加顺序差异、near-zero ULP 放大（非单点 bug）；**Path A/C 口径决策仍待用户确认**（见 `notes/xmnpu-p4-ulp-fix.md` 头部），工具不改变该状态、不宣告达标；测试 23/23 PASS（1 条件 SKIP：仓库无 .npy/.npz）。主机回归：p4_evidence 8/8、ulp_report 23/23、IR 36/36、lowering 311/311、passes 35/35、e2e_registry 5/5、e2e_model 29/29、QA 26/26、py_compile 全绿（全部 RC=0）；计数/校准见 `notes/xmnpu-p3-sdk-sync-20261228-r94.md`。**仅主机/离线，未触设备/adb/su/NPU/重启；不 push；不得写 device proven**。验收口径不变：Gate M1 PASS、验收 1 PASS、验收 2/3/4 PARTIAL、Gate M4 项1 PASS 项2/3/4 PARTIAL；真实模型真机 17 = 15 f16 + 2 int8、5 合成非 CNN 单列、tinyyolov3 非目标。

> **2026-12-26 Round 92 证据/验收口径收尾（仅主机/离线；未触设备/ADB/su/NPU；不 push）**：不改任何 e2e 设备证据、`plan_sha`、模型实测结果与历史报告，仅统一计数与验收口径：**真实模型真机通过 = 15 f16 + 2 int8 = 17**（均为 ONNX Model Zoo 真实模型）；P4 **5 个合成非 CNN 单列**（独立 f16 atol=rtol=0.02 设备门禁 5/5），**不计入 17**；`tinyyolov3` = v1 非目标 local fail（无 plan）；23 模型注册表中 device_pass 条目合计 22 = 17 + 5。**Gate M1 PASS**（5/5 f16；另 int8 2/2、synthetic 5/5 独立门禁）；**验收 1 PASS**；**验收 2/3/4 PARTIAL**；**Gate M4 项1 PASS、项2/3/4 PARTIAL**。两个 int8 `models/reports/m1_*_int8.json` 保留为历史 dry_run/fail 快照不改写（当前 e2e 以 `models/reports/e2e_evidence_20261223/` 的 tracked result JSON 为准）；`models/models.json` 新增顶层 `device_pass_counts` 与 `e2e_summary.real_model_device_pass`/`synthetic_noncnn_device_pass`/`clarified_at`，更新 `non_v1_diagnostic_note`、`e2e_summary.note`、`report_consistency.non_v1_report_note`；`tools/test_xmnpu_e2e_registry.py` 增计数断言（仍 5/5）；§1.1/§1.2/§1.4 与 §2 M4 表的过期 int8/合成计数/交付状态行同步校准。主机回归（registry 5/5、e2e 29/29、IR 36/36、lowering 311/311、robustness 40/40、QA 26/26、py_compile）与计数见 `notes/xmnpu-p3-sdk-sync-20261226-r92.md`。

> **2026-12-26 Round 93 P1 rank-3 NCL `[N,C,L]` f16 Concat 主机 lowering 集成（仅主机/离线）**：Round 93（`flash/integrate-r93`，基线 `1dbf705` = Round92 校准提交）：仅 cherry-pick `qwen/concat1d@fdf545e` 单提交（父 `67acc35`；3 files +894/-1：`tools/xmnpu_lowering.py` +129/-1、`tools/test_xmnpu_onnx_concat1d.py` +32 新建（32/32）、`notes/xmnpu-p1-concat1d.md` +138 新建）；**未 pick 基线 `67acc35`**（= Round90，已在 main）；自动合并 `_finish` hunk，提交 `8d68359`，diff vs `1dbf705` 3 files +889/-0；保留 R91 Pad1d、R92 证据/验收计数口径、R89/R90 ncl1d 链；IR registry 87、LOWERING_OPS 49 不变。语义：rank-3 NCL `[N,C,L]` f16 `Concat` 主机 lowering（axis 0/1/2 + 负 axis；全 NCL 输入进入 `_lower_concat_ncl1d`，axis-wise copy2d；**全 NLC 保持既有 Concat 路径字节不变**；**NCL/NLC 混用 fail-closed `E_LOWERING`**）；`_finish` rank-3 NCL 输出 buffer 定尺修复为 `N*L*Cp`（修复 C 轴非对齐欠定尺）；纯 Concat bit-exact（max error 0），链式最大误差 0.00096488；rank-5/axis 越界/维度不匹配 fail-closed；无新 ELF/kernel/runtime/plan ABI，无 guard/preflight/waiver/阈值/默认行为/融合框架/QA 改动，`xmnpu_ir.py`/importer/registry 未改。测试：新增 `tools/test_xmnpu_onnx_concat1d.py` **32/32 PASS**；主机回归 **42 条目 + QA 26/26 全绿**（全部 RC=0）；详见 `notes/xmnpu-p3-sdk-sync-20261226-r93.md`。**仅主机/离线，未触设备/adb/su/NPU；不得写 device proven**。

> **2026-12-26 Round 91 P1 rank-3 NCL `[N,C,L]` f16 Pad 主机 lowering 集成（仅主机/离线）**：Round 91（`flash/integrate-r91`，基线 `67acc35` = Round90；保留 Round80–R90 全部内容）：仅 cherry-pick `qwen/pad1d@8102568` 单提交（父 `eb08fcf`；3 files +690/-5：`tools/xmnpu_lowering.py` +105/-5、`tools/test_xmnpu_onnx_pad1d.py` +492 新建（65/65）、`notes/xmnpu-p1-pad1d.md` +93 新建）；**未 pick 基线 `eb08fcf`**（= Round89，已在 main）；自动合并无文本冲突，提交 `887a788`；diff vs `67acc35` 3 files +690/-5；保留 `_f32_activation_layout` 14 元组/ncl1d、`_lower_elementwise` ncl1d_ctx、`_ncl1d_const_bias_buf`、`_init_state` ncl_lift 消费者七者与 R84–R90 全部行为；IR registry 87、LOWERING_OPS 49 不变。语义：rank-3 NCL `[N,C,L]` f16 `Pad`（逻辑输入 `[N,C,L]`/物理 NHWC `[N,1,L,Cp]`，输出 `[ON,OC,OL]`/物理 `[ON,1,OL,Cp_out]`、`Cp=align16(C)`/`Cp_out=align16(OC)`）；pads 顺序 **NCL `[n0,c0,l0,n1,c1,l1]`**（`ncl1d_in` 判定 `ncl1d` 且 `rank==4, H==1`），否则 legacy NLC 顺序；constant 0 用 copy2d（无 C pad 拷整行 `Cp`；有 C pad 仅拷 `C` 通道到 `c0` 偏移并 `Cp_out` 重对齐，如 18→32）；**reflect 仅 L 轴**（`XOPS.pad_reflect`），N/C 轴 pad 或 `pl0/pl1>=L` → `E_LOWERING`；输出保持 `ncl1d` lifted-ready 元数据，下游 Conv1d/Pool1d/Activation/BN1d 与 Stage C pack/unpack 兼容；修复 NCL 输入校验 tuple 顺序 bug 与 rank-3 输出物理 buffer sizing（`nb *= N*W*Cp`）；fail-closed：`edge`/`constant_value≠0`/负 pads（`E_ATTR_VALUE`）/rank-5/f64/动态 shape/NLC↔NCL 混用；rank-2 NC/rank-3 NLC/rank-4 NCHW Pad 行为字节不变；N>4096 且 C pad 受 copy2d 节点上限约束；无新 ELF/kernel/runtime/plan ABI，无 guard/preflight/waiver/阈值/默认行为/融合框架/QA 改动；`xmnpu_ir.py`/`xmnpu_onnx_importer.py`/registry 未改。测试：新增 `tools/test_xmnpu_onnx_pad1d.py` **65/65 PASS**（独立 numpy fp32 参考 + `GC.interpret` 对拍、`pack_input` staging 逐位；实测最大绝对误差 **0.011920**，atol 2e-2、Cp 重对齐 3e-2；65 用例：N=1/2、C=16/3、奇偶 L、L 非对称 pad、N pad、C pad 含 16→32 重对齐、reflect-L、链 Conv1d→Pad→Conv1d/Relu/MaxPool1d/AveragePool1d/BN1d；负例 edge/nonzero/负 pads/rank5/f64）；主机回归 **61 条目 + QA 26/26 全绿**（pad1d 65、ncl1d_bcast 38、ncl1d_act 23、bn1d 41、gmp1d 76、globalmaxpool 86、pool1d 144、gap1d 111、io_ncl1d 52、IR 36、lowering 311、lowering_extra 65、conv1d 13、conv1d_batch 19、conv_batch 15、conv_diag 6、convtranspose 33、ct_batch 24、ct1d 30、ct1d_batch 35、range 19、onehot 21、cumsum 24、matmul_bcast 37、matmul_b3 30、matmul_batch 19、gemm_rank2_m 46、matmul_rank2_m 24、convgen 43、combos 1、model_lib 8、passes 35、erf 12、topk 26、argmaxmin 18、gather 12、scatter 12、gather_nd 15、gather_elements 15、scatter_elements 16、gather_k64 13、guard 209、conv_guard 11、preflight 65、runner_preflight 14、frame_manifest 13、ULP 2 PASS、io_cache 17、memplan 40、tilegen 190、conv_ops 17、onnx_int8 3、int8_graph_compile 16、int8_quant_dd PASS、int8_qdq 6、int8_qadd 6、compile 32、onnx_conv --local-only 9、fsr402_scale PASS、QA 26/26（37.1s））；全部 RC=0；py_compile 通过；详见 `notes/xmnpu-p3-sdk-sync-20261226-r91.md`。**仅主机/离线，未触设备/adb/su/NPU；不得写 device proven。**

> **2026-12-26 Round 90 P1 rank-3 NCL 通道偏置广播 `[C,1]`/`[1,C,1]` 主机 lowering 集成（仅主机/离线）**：Round 90（`flash/integrate-r90`，基线 `eb08fcf`；保留 Round80–R89 全部内容）：仅 cherry-pick `qwen/ncl1d-bcast@1cacd66` 单提交（父 `3a80c6c`；3 files +606/-13：`tools/xmnpu_lowering.py` +57/-13、`tools/test_xmnpu_onnx_ncl1d_bcast.py` +431 新建（38/38）、`notes/xmnpu-p1-ncl1d-bcast.md` +118 新建）；**未 pick `3a80c6c`**（Stage A 已在 main `ac2968b`）；自动合并无文本冲突，提交 `3434553`；diff vs `eb08fcf` 3 files +606/-13；保留 `_init_state` ncl_lift 消费者七者、`_f32_activation_layout` 14 元组/ncl1d、`_lower_elementwise` ncl1d_ctx 与 R84–R89 全部行为；IR registry 87、LOWERING_OPS 49 不变。语义：rank-3 NCL `[N,C,L]` f16 `Add`/`Sub`/`Mul` 常量 `[C,1]`/`[1,C,1]` 通道偏置广播（常量可在任一操作数位置；Sub 保持 ONNX 顺序），物化完整 NHWC f16 缓冲 `[N,1,L,Cp]`（每通道行 `N*L` 重复、填充 `[C,Cp)` 置零；按 `N*L*Cp` 增长）；标量/双 ncl1d 保持；位置/批次广播（`[C,L]`/`[1,C,L]`/`[N,C,1](N>1)`/`[1,1,L]`/`[1,C]`/rank-1 `[C]`）仍 fail-closed；rank-3 NLC/rank-4/rank-2 不变；无新 ELF/kernel/runtime/plan ABI，无 guard/preflight/waiver/阈值/默认行为/融合框架/QA 改动；`xmnpu_ir.py`/`xmnpu_onnx_importer.py`/registry 未改。测试：新增 `tools/test_xmnpu_onnx_ncl1d_bcast.py` **38/38 PASS**（26 正例 + 12 负例；独立 numpy fp32 参考 + `GC.interpret`；正例最大误差 0.013078，ATOL=2e-2）；主机回归 **59 条目 + QA 26/26 全绿**（ncl1d_bcast 38、ncl1d_act 23、bn1d 41、gmp1d 76、globalmaxpool 86、pool1d 144、gap1d 111、io_ncl1d 52、IR 36、lowering 311、lowering_extra 65、conv1d 13、conv1d_batch 19、conv_batch 15、conv_diag 6、convtranspose 33、ct_batch 24、ct1d 30、ct1d_batch 35、range 19、onehot 21、cumsum 24、matmul_bcast 37、matmul_b3 30、matmul_batch 19、gemm_rank2_m 46、matmul_rank2_m 24、convgen 43、combos 1、model_lib 8、passes 35、erf 12、topk 26、argmaxmin 18、gather 12、scatter 12、gather_nd 15、gather_elements 15、scatter_elements 16、gather_k64 13、guard 209、conv_guard 11、preflight 65、runner_preflight 14、frame_manifest 13、ULP 2 PASS、io_cache 17、memplan 40、tilegen 190、conv_ops 17、onnx_int8 3、int8_graph_compile 16、int8_quant_dd PASS、int8_qdq 6、int8_qadd 6、compile 32、onnx_conv --local-only 9、fsr402_scale PASS、QA 26/26（35.1s））；全部 RC=0；py_compile 通过；详见 `notes/xmnpu-p3-sdk-sync-20261226-r90.md`。R89/BN1d 限制更新为「**通道偏置 `[C,1]`/`[1,C,1]` 已支持；其他非标量广播仍不支持**」。**仅主机/离线，未触设备/adb/su/NPU；不得写 device proven。**
>
> **2026-12-26 Round 89 P1 rank-3 NCL `[N,C,L]` f16 逐点激活/Add-Sub-Mul 主机 lowering 集成（仅主机/离线）**：Round 89（`flash/integrate-r89`，基线 `27dee4b`；保留 Round80–R88 全部内容，含 R84 GAP1d、R85 Pool1d Stage B、R86 GMP rank-4 Stage A、R87 GMP rank-3 Stage B 与 R88 BN1d Stage A）：仅 cherry-pick `qwen/relu-ncl1d@3a80c6c` 单提交（父 `1422979`；3 files +630/-31：`tools/xmnpu_lowering.py` +156/-31、`tools/test_xmnpu_onnx_ncl1d_act.py` +361 新建（23/23）、`notes/xmnpu-p1-ncl1d-act.md` +113 新建）；**未 pick `1422979`**（已在 main 以 `7d8db32` 存在）；与 R87/R88 自动合并无冲突，提交 `ac2968b`；保留 `_init_state` rank-3 `ncl_lift` 消费者七者（含 `GlobalMaxPool`、`BatchNormalization`）与 R84–R88 全部行为；IR registry 87、`LOWERING_OPS` 49 不变。语义：ONNX **rank-3 NCL `[N,C,L]` f16 逐点链路**——`Relu` 支持 ncl1d lifted ready（`_f32_activation_layout` 14 元组 + `ncl1d` 字段、`_ready_after_f32_activation(..., ncl1d=...)`、`_lower_elementwise` ncl1d_ctx），覆盖 `Conv1d/MaxPool1d/AveragePool1d/GAP1d/BN1d → Relu`（`GAP1d→Relu` 仅 `L==1`）；同路径一元 `Neg`/`Abs`/`Clip`/`LeakyRelu`/`HardSigmoid`/`HardSwish` 支持 ncl1d lifted；`Add`/`Sub`/`Mul` 支持两个 ncl1d 同形或一个 ncl1d + 常量标量广播，**非标量常量广播 fail-closed**；rank2/rank3 NLC/rank4 不变；rank5/f64/f32 compile/动态 shape/NLC-NCL 混用 fail-closed；无新 ELF/kernel/runtime/plan ABI。测试：`tools/test_xmnpu_onnx_ncl1d_act.py` **23/23 PASS**（20 正例 + 3 负例；f16 max_abs 0.000199–0.009853；ad-hoc 探针另验 6 个一元激活与双 ncl1d Sub/Mul）；**主机回归 58 条目 + QA 26/26 全绿（全部 RC=0）**（ncl1d_act 23/23、bn1d 41/41、gmp1d 76/76、globalmaxpool 86/86、pool1d 144/144、gap1d 111/111、io_ncl1d 52/52、IR 36/36、lowering 311/311、lowering_extra 65/65、conv/ct 系列、range/onehot/cumsum、matmul 系列、convgen 43/43、combos 1/1、model_lib 8/8、passes 35/35、erf 12/12、topk 26/26、argmaxmin 18/18、gather/scatter/gather_nd/gather_elements/scatter_elements/gather_k64、guard 209/209、conv_guard 11/11、preflight 65/65、runner_preflight 14/14、frame_manifest 13/13、ULP 2 PASS、io_cache 17 PASS、memplan 40/40、tilegen 190/190、conv_ops 17/17、onnx_int8 3/3、int8_graph_compile 16/16、int8_quant_dd PASS、int8_qdq 6/6、int8_qadd 6/6、compile 32/32、onnx_conv --local-only 9/9、fsr402_scale PASS、QA 26/26）；详见 `notes/xmnpu-p3-sdk-sync-20261226-r89.md`。R88 “rank-3 BN→逐点链未支持”限制已更新：Relu、Add/Sub/Mul（标量/双 ncl1d）与通道偏置 `[C,1]`/`[1,C,1]` 现支持（Round 90 补齐通道偏置），其他非标量广播仍不支持。**仅主机/离线，未触设备/adb/su/NPU；不得写 device proven**。
>
> **2026-12-26 Round 88 P1 rank-3 NCL `[N,C,L]` f16 BatchNormalization Stage A 主机 lowering 集成（仅主机/离线）**：Round 88（`flash/integrate-r88`，基线 `d18f9fe`；保留 Round80–R87 全部内容，含 R84 GAP1d、R85 Pool1d Stage B、R86 GMP rank-4 Stage A 与 R87 GMP rank-3 Stage B）：cherry-pick `qwen/bn1d@1422979` 单提交（父 `7bd7670`；3 files +821/-12：`tools/xmnpu_lowering.py` +88/-12、`tools/test_xmnpu_onnx_bn1d.py` +627 新建、`notes/xmnpu-p1-bn1d.md` +106 新建）到 `d18f9fe`；唯一冲突在 `_init_state` rank-3 `ncl_lift` 消费者元组与注释（分支基线五者 + `BatchNormalization`，main 六者含 `GlobalMaxPool`），按语义取**七者**（`Conv`/`ConvTranspose`/`MaxPool`/`AveragePool`/`GlobalAveragePool`/`GlobalMaxPool`/`BatchNormalization`，:483-485），提交 `7d8db32`；diff vs `d18f9fe` 为 **3 files +821/-11**；IR registry **87 不变**、`LOWERING_OPS` **49 不变**。集成 ONNX **rank-3 NCL `[N,C,L]` `BatchNormalization` f16 主机 lowering（Stage A，standalone）**：推理 `training_mode=0`、f16、静态 shape、N≥1、C≥1、L≥1、常量 `scale/B/mean/var [C]`；物理 NHWC `[N,1,L,Cp]`（`Cp=align16(C)`，H=1 物理 MFM）；`_init_state` `ncl_lift` 消费者含 `BatchNormalization`；`_ncl_operand_ready_for_bn`（:2743-2796）接受 rank-4 lifted `[N,C,1,L]`（`H==1`）与 rank-3 GAP `[N,C,1]`（`H==W==L==1`）；`_lower_standalone_bn`（:2798-2862）rank-3 分支（:2807-2816）与 rank-4 共享 f32 affine：`sc=scale/sqrt(var+eps)`、`sh=bias-mean*sc`（:570-572），`dense_f16_f32 -> tile_mul_f32 -> tile_add_f32 -> dense_f32_f16`（:2835-2854），full32 广播按 `N*L` 重复（:2836-2840），仅最后舍入 f16；rank-3 与 rank-4 `[N,C,1,L]` 同仿射物理输出**逐位一致**（`np.array_equal`，误差 0.0）；**rank-4 路径逐字节不变**；BN 折叠（post-conv 折入 conv 权重 / `BN->Conv`）为基线 rank-agnostic 能力，本轮未改，测试确认 rank-3 `folded_bn=1` 与 `BN->Conv1d` 正常（不夸大）。限制 fail-closed：rank-2/rank-5、NLC rank-3、f64/f32 compile、动态 shape、`training_mode=1`、`spatial!=1`、`epsilon<0`、extra outputs、`scale/B/mean/var` 长度/dtype 不符、非常量操作数、输出 shape 不符等；**BN→逐点（Relu/Add 等）链在 rank-3 当时未支持**（Round 89 已补齐 Relu 与 Add/Sub/Mul 标量/双 ncl1d，Round 90 补齐通道偏置 `[C,1]`/`[1,C,1]`，其他非标量广播仍不支持）。无新 ELF/kernel/runtime/plan ABI/guard/preflight/waiver/阈值/默认行为/融合框架/QA 改动；`xmnpu_ir.py`/`xmnpu_onnx_importer.py`/registry 未改。测试：新增 `tools/test_xmnpu_onnx_bn1d.py` **41/41**（f16 参考 `max_abs 0.000488–0.001953`；11 负例）；主机回归 **57 条目 + QA 26/26 全绿**（bn1d 41/41、gmp1d 76/76、globalmaxpool 86/86、pool1d 144/144、gap1d 111/111、io_ncl1d 52/52、IR 36/36、lowering 311/311、lowering_extra 65/65、conv/ct 系列、range/onehot/cumsum、matmul 系列、convgen 43/43、combos 1/1、model_lib 8/8、passes 35/35、erf 12/12、topk 26/26、argmaxmin 18/18、gather/scatter/gather_nd/gather_elements/scatter_elements/gather_k64、guard 209/209、conv_guard 11/11、preflight 65/65、runner_preflight 14/14、frame_manifest 13/13、ULP 2 PASS、io_cache 17 PASS、memplan 40/40、tilegen 190/190、conv_ops --check-tpl 17/17、onnx_int8 3/3、int8_graph_compile 16/16、int8_quant_dd PASS、int8_qdq 6/6、int8_qadd 6/6、compile 32/32、onnx_conv --local-only 9/9、fsr402_scale PASS、QA 26/26（35.2s）；全部 RC=0；首跑因 `models/golden` 缺 `*.npz` 只读 symlink 失败，补夹具重跑全绿，无代码/测试改动；详见 `notes/xmnpu-p3-sdk-sync-20261226-r88.md`）。计数/校准见该同步记录。**仅主机/离线，未触设备/adb/su/NPU，不得写 device proven。**
>
> **2026-12-26 Round 87 P1 rank-3 NCL f16 GlobalMaxPool Stage B 主机 lowering 集成（仅主机/离线）**：Round 87（`flash/integrate-r87`，基线 `7bd7670`；保留 Round80–R86 全部内容，含 R84 GAP1d、R85 Pool1d Stage B 与 R86 GMP rank-4 Stage A）：cherry-pick `qwen/gmp-rank3@f92887b` 单提交（父 `c5e6d21`；4 files +626/-33；**仅 pick f92887b，不 pick c5e6d21**，因 rank-4 Stage A 已在 main `2ccb7e2`）到 `7bd7670`；唯一冲突在 `_init_state` rank-3 NCL 消费者元组与注释，按语义取并集六者（`Conv`/`ConvTranspose`/`MaxPool`/`AveragePool`/`GlobalAveragePool`/`GlobalMaxPool`），提交 `06d7c0d`；diff vs `7bd7670` 为 **4 files +629/-38**；IR registry 87 不变、`LOWERING_OPS` 49 不变。集成 ONNX **rank-3 NCL `[N,C,L]` GlobalMaxPool f16 主机 lowering（Stage B）**：逻辑 `[N,C,L]`→`[N,C,1]`、物理 NHWC `[N,1,1,Cp]`（`Cp=align16(C)`）；`_lower_gmp`（:4639）对 rank-3 路由 `_lower_gmp_rank3`（:4708），校验输出 shape/非正维度/NCL lifted 输入（`ncl1d`、`rank==4,H==1`、物理 `[N,1,L,Cp]`）/布局/`Cp<=MAX_DIM` 后复用 `xmnpu_ops.reduce_f16 mode="max"`（outer=N, D=L, inner=Cp；与 ReduceMax 同一原语）；输出 ready 条目带 `ncl1d`（io_entry/pack/unpack 走 NCL 边界）；NaN 传播/平局语义同 ReduceMax（`tile_max_f16 -> np.maximum`）；无 gap-max 内核，无新 ELF/kernel/runtime/plan ABI；**rank-4 路径不变**；importer、`xmnpu_ir.py`、guard/preflight/阈值/默认行为/ELF/内核库/QA/waiver 未改。限制（fail-closed）：rank-5、f64、动态 shape、错误输出 shape、非正维度、plain NLC/const NLC buffer（const NLC 负例需 `fold_constants=False`，fold=True 会被 importer 常量折叠）、rank-3 通道交换视图、`Cp>MAX_DIM` 均结构化 `E_*` 拒绝。测试：新增 `tools/test_xmnpu_onnx_gmp1d.py` **76/76 PASS**（独立 numpy fp32 显式 max 参考，max_abs=0.0 逐位一致，NaN 传播）；`tools/test_xmnpu_onnx_globalmaxpool.py` **86/86 PASS**（rank-3 负例改成错误输出 shape 负例）；主机回归 **56 条目 + QA 26/26 全绿**（全部 RC=0）；计数/校准见 `notes/xmnpu-p3-sdk-sync-20261226-r87.md`。**Stage B 真机未做；仅主机/离线，未触设备/adb/su/NPU，不得写 device proven。**
>
> **2026-12-26 Round 86 P1 rank-4 NCHW f16 GlobalMaxPool Stage A 主机 lowering 集成（仅主机/离线）**：Round 86（`flash/integrate-r86`，基线 `753627a`；保留 Round80–R85 全部内容，含 R84 GAP1d 与 R85 Pool1d Stage B）：cherry-pick `qwen/globalmaxpool@c5e6d21` 单提交（父 `00f008a`；3 files +547/-1：`tools/xmnpu_lowering.py` +74/-1、`tools/test_xmnpu_onnx_globalmaxpool.py` +361 新建、`notes/xmnpu-p1-globalmaxpool.md` +113 新建）到 `753627a`，唯一冲突 hunk 在 `_lower_gap`/`_lower_gap_rank3` 与新增 `_lower_gmp` 之间，按语义并集解决（保留 R84 `_lower_gap_rank3` 并追加 `_lower_gmp`），提交 `2ccb7e2`；diff vs `753627a` 为 **3 files +547/-1**；IR registry **87 不变**（`LOWERING_OPS` 48→49）。集成 ONNX **rank-4 NCHW GlobalMaxPool f16 主机 lowering（Stage A）**：逻辑 `[N,C,H,W]`→`[N,C,1,1]`、物理 NHWC `[N,1,1,Cp]`（`Cp=align16(C)`）；`_lower_gmp`（:4638）逐项校验后复用 `xmnpu_ops.reduce_f16 mode="max"`（outer=N, D=H*W, inner=Cp；与 ReduceMax axes={2,3} keepdims=1 同一原语），N≥1、C/H/W≥1、静态 shape、f16 计算（f32 图输入经 staging 转 f16）；NaN 传播/平局语义与 ReduceMax 一致（`tile_max_f16 -> np.maximum`）；无 gap-max 内核（`xmnpu_kernels_pool.POOL_OPS` 仅 maxpool/avgpool/gap_f16），无新 ELF/kernel/runtime/plan ABI；importer 未改（既有 `_pool_ctx`/`_op_GlobalMaxPool`）；NHWC 图输入经 Transpose `[0,3,1,2]` 视图支持，直接 NHWC 逻辑视图拒绝。限制 fail-closed：rank-3 NCL、rank-5、f64、动态 shape、直接 NHWC 逻辑视图、错误输出 shape、非正维度、带属性、`Cp>MAX_DIM` 均结构化 `E_*` 拒绝；Stage B 真机未做（仅主机/离线，未触设备/adb/su/NPU，不得写 device proven）。测试：新增 `tools/test_xmnpu_onnx_globalmaxpool.py` **86/86 PASS**（max_abs=0.0 逐位一致）；R84 GAP1d 保留（`_init_state` `ncl_lift` 消费者仍为 Conv/ConvTranspose/MaxPool/AveragePool/GlobalAveragePool 五者；`_lower_gap`/`_lower_gap_rank3`/`_materialize_gap` 未改）；未改 `xmnpu_ir.py`/`xmnpu_onnx_importer.py`/registry/guard/preflight/阈值/默认行为/ELF/内核库/runtime/plan ABI/QA/waiver。主机回归 **55 条目 + QA 26/26 全绿**（globalmaxpool 86/86、pool1d 144/144、gap1d 111/111、io_ncl1d 52/52、IR 36/36、lowering 311/311、lowering_extra 65/65、conv/ct 系列、range/onehot/cumsum、matmul 系列、convgen 43/43、combos 1/1、model_lib 8/8、passes 35/35、erf 12/12、topk 26/26、argmaxmin 18/18、gather/scatter/gather_nd/gather_elements/scatter_elements/gather_k64、guard 209/209、conv_guard 11/11、preflight 65/65、runner_preflight 14/14、frame_manifest 13/13、ULP 2 PASS、io_cache 17 PASS、memplan 40/40、tilegen 190/190、conv_ops --check-tpl 17/17、onnx_int8 3/3、int8_graph_compile 16/16、int8_quant_dd PASS、int8_qdq 6/6、int8_qadd 6/6、compile 32/32、onnx_conv --local-only 9/9、fsr402_scale PASS、QA 26/26；全部 RC=0）。计数/校准见 `notes/xmnpu-p3-sdk-sync-20261226-r86.md`。**仅主机/离线，未触设备/adb/su/NPU，不得写 device proven。**
>
> **2026-12-26 Round 85 P1 rank-3 NCL 1D MaxPool/AveragePool Stage B（N≥1）f16 主机 lowering 集成（仅主机/离线）**：`flash/integrate-r85`（基线 `4e078fb`；保留 Round80–R84 全部内容，含 R82 Pool1d Stage A、R83 边界 IO rank-3 NCL Stage C 与 R84 rank-3 NCL GlobalAveragePool Stage A）cherry-pick `qwen/pool1d-batch@9febfe2` 单提交（父 `c747667`；3 files +220/-78：`tools/xmnpu_lowering.py` +12/-13、`tools/test_xmnpu_onnx_pool1d.py` +140/-18、`notes/xmnpu-p1-pool1d.md` +68/-47）到 `4e078fb`，**无冲突自动合并**，提交 `cb8b5d2`；diff vs `4e078fb` **3 files +220/-78**；IR registry **87 不变**；未改 `xmnpu_ir.py`/`xmnpu_onnx_importer.py`/registry/guard/preflight/阈值/默认行为/ELF/内核库/runtime/plan ABI/QA/waiver。集成 ONNX **rank-3 NCL `[N,C,L]` MaxPool/AveragePool f16 主机 lowering Stage B（N≥1 batch）**：`_pool_common_1d`（:4372）移除 `N != 1` 门禁（仅删门禁 + docstring + hint（:6343），+12/-13）；两条发射路径本就 batch-aware（`xmnpu_kernels_pool` 逐 batch `src_off`/`dst_off`；gather+tile fallback `dims=[N,H*W,Cp]` + 逐 batch `copy2d`），N>1 无需分解；沿用 Stage A 升维 `[N,C,1,L]`（`KH=1,KW=K`、pad `[0,p_begin,0,p_end]`、stride `[1,s]`）与 NCL/NHWC io 契约。**N=1 与 rank-4 2D pool 行为逐字节不变**；R84 GAP1d 保留（`_init_state` `ncl_lift` 消费者含 `Conv`/`ConvTranspose`/`MaxPool`/`AveragePool`/`GlobalAveragePool` 五者；`_lower_gap`/`_lower_gap_rank3`/`_materialize_gap` 未改）；**Stage C 已在 main**（R83 `pack_input`/`unpack_output` rank-3 NCL，io_ncl1d 52/52）；Gap1d Stage A 已在 main（111/111）。限制保持 fail-closed：rank-5、dilation>1、ceil_mode=1、非 f16/f32、动态 shape、量化、storage_order!=0、空窗口、AveragePool 全 pad `cip=0` 等。测试：`tools/test_xmnpu_onnx_pool1d.py` 92→**144/144**（`max_abs 0.000977`，多 band OL=260 N=2；新增 batch N=2/3/4、非对称 pads、cip、auto_pad、f16 输入、Cp padding、多 band、链式 Conv1d→MaxPool N=2/3 与 MaxPool→MaxPool N=2；删除 N=2 负例）；`test_xmnpu_onnx_gap1d.py` **111/111**；`test_xmnpu_io_ncl1d.py` **52/52**；`test_xmnpu_ir.py` **36/36**；`test_xmnpu_lowering.py` **311/311**；`test_xmnpu_p1_lowering_extra.py` **65/65**；主机回归 **54 条目 + QA 26/26 全绿**（conv/ct 系列、range/onehot/cumsum、matmul 系列、convgen 43/43、combos 1/1、model_lib 8/8、passes 35/35、erf 12/12、topk 26/26、argmaxmin 18/18、gather/scatter/gather_nd/gather_elements/scatter_elements/gather_k64、guard 209/209、conv_guard 11/11、preflight 65/65、runner_preflight 14/14、frame_manifest 13/13、ULP 2 PASS、io_cache 17 PASS、memplan 40/40、tilegen 190/190、conv_ops --check-tpl 17/17、onnx_int8 3/3、int8_graph_compile 16/16、int8_quant_dd PASS、int8_qdq 6/6、int8_qadd 6/6、compile 32/32、onnx_conv --local-only 9/9、fsr402_scale PASS、QA 26/26（35.5s；首跑 17/26 仅因缺 `tools/fsr4/tests` 只读夹具 symlink，补齐后 26/26）；全部 RC=0，见 `notes/xmnpu-p3-sdk-sync-20261226-r85.md`）。**仅主机/离线，未触设备/adb/su/NPU，不得写 device proven。**
>
> **2026-12-26 Round 84 P1 rank-3 NCL GlobalAveragePool（1-D）f16 主机 lowering Stage A 集成（仅主机/离线）**：`flash/integrate-r84`（基线 `00f008a`；保留 Round80–R83 全部内容，含 R82 Pool1d Stage A 与 R83 边界 IO rank-3 NCL Stage C）cherry-pick `qwen/gap1d` 单提交 `dd47a94`（父 `54e2adc`，3 files +598/-5；`_init_state` `ncl_lift` 唯一冲突按语义并集解决：保留 `Conv`/`ConvTranspose`/`MaxPool`/`AveragePool` + 新增 `GlobalAveragePool`；提交 `3baad78`；diff vs `00f008a` **3 files +596/-2**；IR registry 87 不变）集成 ONNX **rank-3 NCL `[N,C,L]` GlobalAveragePool（1-D）→ `[N,C,1]` f16 主机 lowering（Stage A）**：`_init_state` `ncl_lift` 消费者含 `GlobalAveragePool`、`_lower_gap`（:4558）rank-3 dispatch → `_lower_gap_rank3`（:4584）、`_materialize_gap`（:1573）rank-3 分支（:1586）。支持 N≥1、C 对齐或 padding（`Cp=_align16(C)`）、L≥1、静态 shape、f16；复用 GAP `gap_f16` f32 累加 kernel、`L>1024` gather+tile_add fallback（f16 累加，既有行为）；`io_entry` 输入 NCL `[N,C,L]`/物理 NHWC `[N,1,L,Cp]`、输出 `[N,C,1]`/物理 `[N,1,1,Cp]`（padding 通道为 0）；与 R83 `pack_input`/`unpack_output` 组合往返 **GAP1D_IO_ROUNDTRIP_OK**（max_abs 0.000104）。**rank-4 GAP 行为逐字节不变**；`xmnpu_dense.py` overflow `RuntimeWarning` 为既有 rank-4 同样现象。限制 fail-closed：rank5/NLC const（`fold_constants=False`）/wrong shape/wrong channels/f64 compile 等结构化 `E_*`。无新 ELF/kernel/runtime/plan ABI/guard/preflight/waiver/阈值/默认行为改动。新增 `tools/test_xmnpu_onnx_gap1d.py` **111/111**（max_abs **0.000464**，atol 2e-2；10 正例 + 8 负例）；`test_xmnpu_ir.py` **36/36**；`test_xmnpu_lowering.py` **311/311**；主机回归 54 条目 + QA 26/26 全绿（gap1d 111/111、pool1d 92/92、io_ncl1d 52/52、p1_lowering_extra 65/65、IR 36/36、lowering 311/311、conv/ct 系列、range 19/19、onehot 21/21、cumsum 24/24、matmul_bcast 37/37、matmul_b3 30/30、matmul_batch 19/19、gemm_rank2_m 46/46、matmul_rank2_m 24/24、convgen 43/43、combos 1/1、model_lib 8/8、passes 35/35、erf 12/12、topk 26/26、argmaxmin 18/18、gather/scatter/gather_nd/gather_elements/scatter_elements/gather_k64、guard 209/209、conv_guard 11/11、preflight 65/65、runner_preflight 14/14、frame_manifest 13/13、ULP 2 PASS、io_cache 17 PASS、memplan 40/40、tilegen 190/190、conv_ops --check-tpl 17/17、int8 全套、compile 32/32、onnx_conv --local-only 9/9、fsr402_scale PASS、QA 26/26；全部 RC=0，见 `notes/xmnpu-p3-sdk-sync-20261226-r84.md`）。**仅主机/离线，未触设备/adb/su/NPU，不得写 device proven。**
>
> **2026-12-26 Round 83 P1 边界 IO rank-3 NCL `pack_input`/`unpack_output` 修复集成（仅主机/离线）**：`flash/integrate-r83`（基线 `c747667`；保留 Round80–R82 全部内容）cherry-pick `qwen/io-ncl1d` 单提交 `1c0c907`（父 `54e2adc`，3 files +584/-7；`tools/xmnpu_lowering.py` 自动合并无冲突，提交 `53dbc5b`）集成 P1 边界 IO **rank-3 NCL** 修复（Stage C 缺口）：`pack_input`/`unpack_output` 识别 `logical_layout=="NCL"` 的 rank-3 io_entry，逻辑 `[N,C,L]` ↔ 物理 NHWC `[N,1,L,Cp]`（`transpose(0,2,1)` 写入 `phys[:,0,:,:C]`、`Cp-C` 补零、unpack 取前 C 列转置回 NCL contiguous f32）；新增 `_ncl_rank3` 校验（`Cp<C` 或 `physical_shape != [N,1,L,Cp]` 清晰 `ValueError`；`logical_shape`/`channel_pad` 缺失由 KeyError 改 ValueError）；rank-3 NLC（`linear`/缺失字段）、rank-4 NCHW/NHWC、rank-2 NC、int 路径逐字节不变。设备侧 rank-4 专用 `_unpack_output` 辅助未动；**当前无 NCL 设备路径**（未来 Conv1d/Pool1d 真机若需 NCL 设备路径另处理）；仅主机侧边界辅助函数，未改 lowering 算法/布局策略/设备路径；无新 ELF/kernel/runtime/plan ABI/guard/preflight/waiver/阈值/默认行为改动。新增 `tools/test_xmnpu_io_ncl1d.py` **52/52**（真实 Conv1d lowerer io_entry、N=1/N=2、C 对齐/不对齐、L∈{1,4,13}、随机/非对称/极端/NaN/inf、f16 输入、退形、手工 Pool1d 等价 entry、NLC/rank4/rank2 回归、负例）；staged 路径经 legacy interpret 对拍与手动 staging 逐位一致、numpy fp32 Conv1d 参考 **max_abs≈1.8e-3**（实测 0.001798）；Round82 真实 Pool1d lowerer io_entry 只读 demo **POOL1D_IO_CONTRACT_OK**（`[1,5,13]→[1,1,13,16]`，Cp=16）。主机回归 50 条目 + QA 26/26 全绿（io_ncl1d 52/52、pool1d 92/92、IR 36/36、lowering 311/311、conv/ct 系列、range 19/19、onehot 21/21、cumsum 24/24、matmul_bcast 37/37、matmul_b3 30/30、matmul_batch 19/19、gemm_rank2_m 46/46、matmul_rank2_m 24/24、convgen 43/43、convgen phase2_combos 1/1、model_lib 8/8、passes 35/35、erf 12/12、topk 26/26、argmaxmin 18/18、gather/scatter/gather_nd/gather_elements/scatter_elements/gather_k64、guard 209/209、conv_guard 11/11、preflight 65/65、runner_preflight 14/14、frame_manifest 13/13、ULP 2 PASS、io_cache 17 PASS、memplan 40/40、tilegen 190/190、conv_ops --check-tpl 17/17、int8 全套、compile 32/32、onnx_conv --local-only 9/9、fsr402_scale PASS、QA 26/26；全部 RC=0，见 `notes/xmnpu-p3-sdk-sync-20261226-r83.md`）。**仅主机/离线，未触设备/adb/su/NPU，不得写 device proven。**
>
> **2026-12-26 Round 82 rank-3 NCL 1D MaxPool/AveragePool Stage A host lowering 集成（仅主机/离线）**：`flash/integrate-r82`（基线 `54e2adc`；保留 Round80–R81 全部内容）cherry-pick `qwen/pool1d-stage-a` 单提交 `0f994d9`（父 `b5fc081`，3 files +769/-9；`tools/xmnpu_lowering.py` 自动合并无冲突，提交 `2ebdea5`）集成 ONNX **rank-3 NCL `[N,C,L]` MaxPool/AveragePool f16 N=1 Stage A 主机 lowering**：`_pool_common_1d`（:4361）升维 `[N,C,1,L]` 复用 2D pool 路径/kernel 选择（`KH=1,KW=K`、pad `[0,p_begin,0,p_end]`、stride `[1,s]`）；`_lower_pool`（:4497）`out_rank==3` 登记逻辑 NCL/物理 NHWC `[N,1,OL,Cp]`（沿用 Conv1d Stage A IO 契约）。支持 MaxPool/AveragePool × kernel{1,2,3} × stride{1,2} × pads{0,非对称} × count_include_pad{0,1} × auto_pad；f16 计算，独立 numpy fp32 显式循环参考对拍容差 2e-2/链式 3e-2，实测 max_abs **0.000935**（多 band OL=260）。限制（fail-closed）：N>1、rank-5、dilation>1、ceil_mode=1、非 f16/f32、动态 shape、量化等显式拒绝；rank-4 行为不变；`pack_input` rank-3 NCL Stage C 属既有缺口本轮未改；无新 ELF/kernel/runtime/plan ABI/guard/preflight/waiver/阈值/默认行为改动。新增 `tools/test_xmnpu_onnx_pool1d.py` **92/92**；`test_xmnpu_ir.py` **36/36**（registry 87）；`test_xmnpu_lowering.py` **311/311**；主机回归 51 条目 + QA 26/26 全绿（pool1d 92/92、IR 36/36、lowering 311/311、conv/ct 系列、range 19/19、onehot 21/21、cumsum 24/24、matmul_bcast 37/37、matmul_b3 30/30、matmul_batch 19/19、gemm_rank2_m 46/46、matmul_rank2_m 24/24、passes 35/35、guard 209/209、conv_guard 11/11、preflight 65/65、runner_preflight 14/14、frame_manifest 13/13、ULP 2 PASS、io_cache 17 PASS、memplan 40/40、tilegen 190/190、conv_ops --check-tpl 17/17、int8 全套、compile 32/32、onnx_conv --local-only 9/9、fsr402_scale PASS、QA 26/26；全部 RC=0，见 `notes/xmnpu-p3-sdk-sync-20261226-r82.md`）。**仅主机/离线，未触设备/adb/su/NPU，不得写 device proven。**
>
> **2026-12-26 Round 81 Range + OneHot host MVP 集成（仅主机/离线）**：`flash/integrate-r81`（基线 `7e0e513`；保留 Round74–R80 全部内容）cherry-pick `qwen/range-onehot` 单提交 `5e3b62c`（父 `ea2496e`，7 files +1071/-7；实际冲突 3 文件按语义解决：`test_xmnpu_ir.py` registry **85→87**（Round77 CumSum 85 + Range/OneHot 2）、`xmnpu_ir.py` 保留 CumSum+Range+OneHot 的 `EXTRA_OPS`/`OP_CATEGORY`/`interpret` 分支、`xmnpu_lowering.py` 保留 CumSum+Range+OneHot 显式 `E_LOWERING`；`xmnpu_onnx_importer.py` 自动合并）集成 ONNX **Range（opset 13–17）+ OneHot（opset 16–17）主机 MVP**（importer + IR/interpret + 常量折叠）。Range：三标量常量 `start/limit/delta` 共享 T → 一维静态长度 `ceil((limit-start)/delta)`，语义对齐 ONNX reference/`np.arange`（负 step、整数截断、浮点 epsilon）；T 限 `{f32,f64,f16,i16,i32,i64}`（bf16/complex `E_DTYPE`）；`delta==0` `E_ATTR_VALUE`、非标量 `E_SHAPE_INFER`、非常量 `E_DYNAMIC_SHAPE`、`length>max_numel` `E_LIMIT`、无属性（`stash_type` opset19+ 拒）。OneHot：indices i32/i64 静态 shape（值可动态）、常量 scalar depth>0、常量 1-D values `[off,on]`；输出 dtype=values dtype、shape=`indices.shape[:axis]+[depth]+indices.shape[axis:]`；axis 归一化（默认 -1，合法 `[-(rank+1),rank+1]`）；负 indices 加 depth 回绕、越界全 off；非常量 depth/values `E_DYNAMIC_SHAPE`、值域/dtype/axis/形状错误结构化拒绝。lowering 对 Range/OneHot 显式 fail-closed `E_LOWERING`（host-only，无设备/kernel/runtime/plan ABI）；`_UNSUPPORTED_HINTS` 移除 Range/OneHot；无新 ELF/ABI/plan/guard/preflight/waiver/阈值/默认行为改动；仅主机/离线，未触设备/adb/su/NPU，不得写 device proven。新增 `tools/test_xmnpu_onnx_range.py` **19/19**、`tools/test_xmnpu_onnx_onehot.py` **21/21**（固定种子 20261226，对拍 `np.arange`/独立 numpy/ONNX ReferenceEvaluator，最大误差 0 逐位一致）；`test_xmnpu_ir.py` **36/36**（registry 87）；`test_xmnpu_lowering.py` **311/311**；主机回归 52 条目 + QA 26/26 全绿（range 19/19、onehot 21/21、cumsum 24/24、matmul_bcast 37/37、matmul_b3 30/30、matmul_batch 19/19、gemm_rank2_m 46/46、matmul_rank2_m 24/24、IR 36/36、lowering 311/311、passes 35/35、conv/ct 系列、gather/scatter/topk/erf/argmaxmin/gather_k64、guard 209/209、conv_guard 11/11、preflight 65/65、runner_preflight 14/14、frame_manifest 13/13、ULP 2 PASS、io_cache 17 PASS、memplan 40/40、tilegen 190/190、conv_ops --check-tpl 17/17、int8 全套、compile 32/32、onnx_conv --local-only 9/9、fsr402_scale PASS、QA 26/26；全部 RC=0，见 `notes/xmnpu-p3-sdk-sync-20261226-r81.md`）。
>
> **2026-12-26 Round 80 rank-3 MatMul batch=1 广播 host lowering 集成（仅主机/离线）**：`flash/integrate-r80`（基线 `b5fc081`；保留 Round79 全部内容）cherry-pick `qwen/matmul-b-broadcast` 三提交 `9d2f868` + `0f6a21a` + `c6a0874`（base `a0f0c8e`，4 files +890/-40；lowering 自动合并无冲突，notes 尾部冲突保留 Round79 全部内容 + 追加「batch 维广播（batch=1）」节）集成 ONNX **MatMul rank-3 batch 维广播（batch=1）** 主机 lowering：`_lower_matmul_batch`（:5509-5710）A `[1,M,K]`×B `[B,K,N]` A batch0 复用（`Ab==1` → `a_shared=True`、`a_off=0`，校验 `ar["N"]==1`，无抽取 copy2d）；A `[B,M,K]`×B `[1,K,N]` 共享权重（`b_shared_w=(B_b==1)`，仅一个权重常量缓冲 `B_raw[0]`）；双 batch=1 输出 batch=1；B rank-3 校验 `B_b==1` 或 `B_b==B`（否则 `E_SHAPE_INFER` "B batch dim %d incompatible with output batch %d"）；逐 batch rank-3 B、rank-2 B 共享权重、rank-2 MatMul/Gemm 路径不变。限制：A/B batch 均>1 且不等（importer "MatMul batch dims are not broadcastable"）、B 非常量、B rank>3 / A rank>4、K 不匹配、batched Gemm、单 batch conv smem 超限（convgen batched GEMM 未接入）仍 fail-closed；独立 numpy fp64 显式循环参考（不用 `numpy.matmul`）实测 max_abs 0.00553（atol=rtol=2e-2）；无新 ELF/ABI/kernel/runtime/plan/guard/preflight/阈值/默认行为/QA/waiver 改动；仅主机/离线，未触设备/adb/su/NPU，不得写 device proven。测试 `test_xmnpu_onnx_matmul_bcast.py` 37/37（新增）、`test_xmnpu_onnx_matmul_b3.py` 30/30（第 14 项负例→正例，行为变更）、`matmul_batch` 19/19、`gemm_rank2_m` 46/46；主机回归 50 条目全绿（matmul_bcast 37/37、matmul_b3 30/30、matmul_batch 19/19、gemm_rank2_m 46/46、matmul_rank2_m 24/24、cumsum 24/24、IR 36/36、lowering 311/311、passes 35/35、conv/ct 系列、gather/scatter/topk/erf/argmaxmin、guard 209/209、conv_guard 11/11、preflight 65/65、runner_preflight 14/14、frame_manifest 13/13、ULP 2 PASS、io_cache 17 PASS、memplan 40/40、tilegen 190/190、conv_ops --check-tpl 17/17、int8 全套、compile 32/32、onnx_conv --local-only 9/9、gather_k64 13/13、fsr402_scale PASS、QA 26/26；全部 RC=0，见 `notes/xmnpu-p3-sdk-sync-20261226-r80.md`）。
>
> **2026-12-26 Round 79 batched MatMul 常量 rank-3 B / 可选 A rank-2 广播 host lowering 集成（仅主机/离线）**：`flash/integrate-r79`（基线 `1a47bbd`；保留 Round74–R78 全部内容）cherry-pick `qwen/matmul-b-rank3` 两提交 `43c5a8c` + `a0f0c8e`（base `ea2496e`，4 files +815/-58；lowering 自动合并无冲突，notes 头尾冲突保留 Round78「Gemm 完整 C」节 + 新增 rank-3 B 节）集成 ONNX **MatMul 常量 rank-3 B `[B,K,N]`（逐 batch 权重）+ 可选 A rank-2 广播** 主机 lowering：`_lower_matmul_batch` 逐 batch 构造转置权重常量缓冲 `Wconv_b[oc,0,0,k]=B[b][k,oc]`（f32→f16，padding 0），每 batch 既有 stock 1x1 conv GEMM（`H=M,W=1,C=Cp,OC=OCp,KH=KW=1,pad=0`）+ `copy2d` 拼装到 `[B,M,OCp]`；A rank-3（NLC `[B,M,Cp]`，`Cp=_align(K)`）逐 batch 抽取（`src_off=b*M*Cp`），A rank-2 广播复用同一 `[M,Cp]` 缓冲；输出逻辑 `[B,M,N]`（`OCp=_align(N)`）；rank-2 B 共享权重（`w16_shared`）与 rank-2 MatMul/Gemm 路径字节不变。限制：B 非常量、B rank>3/rank<2、B batch ≤0 或与 rank-3 A 不匹配、B K/N 不匹配、A rank>3、A 非 NLC/未物化、batched Gemm、单 batch 1x1 conv smem 超限（convgen batched GEMM 未接入）仍 fail-closed；独立 numpy fp64 显式循环参考实测 max_abs 0.00341（atol=rtol=2e-2）；无新 ELF/ABI/kernel/runtime/plan/guard/preflight/阈值/默认行为/QA/waiver 改动；仅主机/离线，未触设备/adb/su/NPU，不得写 device proven。测试 `test_xmnpu_onnx_matmul_b3.py` 30/30、`test_xmnpu_onnx_matmul_batch.py` 19/19（第 10 项负例→正例，行为变更）、`gemm_rank2_m` 46/46；主机回归 49 套件全绿（matmul_b3 30/30、matmul_batch 19/19、gemm_rank2_m 46/46、matmul_rank2_m 24/24、cumsum 24/24、IR 36/36、lowering 311/311、passes 35/35、conv/ct 系列、gather/scatter/topk/erf/argmaxmin、guard 209/209、conv_guard 11/11、preflight 65/65、runner_preflight 14/14、frame_manifest 13/13、ULP 2 PASS、io_cache 17 PASS、memplan 40/40、tilegen 190/190、conv_ops --check-tpl 17/17、int8 全套、compile 32/32、onnx_conv --local-only 9/9、gather_k64 13/13、fsr402_scale PASS、QA 26/26；全部 RC=0，见 `notes/xmnpu-p3-sdk-sync-20261226-r79.md`）。
>
> **2026-12-26 Round 78 Gemm rank-2 M>1 完整 C / 行广播 C host lowering 集成（仅主机/离线）**：`flash/integrate-r78`（基线 `ec5bc87`；保留 Round74–R77 全部内容）cherry-pick `qwen/gemm-full-c` 两提交 `10fe6d3` + `56e702a`（base `ea2496e`，3 files +181/-24，无冲突）集成 ONNX **Gemm rank-2 M>1 完整 `[M,N]` 矩阵 C 与 `[M,1]` 行广播 C** 主机 lowering：`xmnpu_lowering.py` 新增逐行 bias 矩阵 `[M,OCp]`（`beta*C`）f32→f16 常量缓冲 + 既有 `tile_add_f16` 逐元素相加；列广播 C（标量/`[N]`/`[1,N]`）、`M==1`、MatMul、flatten 融合路径行为不变。限制：不可广播 C/`transA=1`/B 非常量/B rank-3/batched Gemm/convgen rank-2 M>1 仍 fail-closed；C 存在额外 f16 二次舍入，实测 max_abs 0.007977（atol=2e-2）；新增常量缓冲 `M*OCp*2` 字节；无新 ELF/ABI/kernel/runtime/plan/guard/preflight/阈值/默认行为/QA/waiver 改动；仅主机/离线，未触设备/adb/su/NPU，不得写 device proven。测试 `test_xmnpu_onnx_gemm_rank2_m.py` 46/46；主机回归 48 套件全绿（gemm_rank2_m 46/46、matmul_rank2_m 24/24、matmul_batch 19/19、cumsum 24/24、IR 36/36、lowering 311/311、passes 35/35、conv/ct 系列、gather/scatter/topk/erf/argmaxmin、guard 209/209、conv_guard 11/11、preflight 65/65、runner_preflight 14/14、frame_manifest 13/13、ULP 2 PASS、io_cache 17 PASS、memplan 40/40、tilegen 190/190、conv_ops --check-tpl 17/17、int8 全套、compile 32/32、onnx_conv --local-only 9/9、gather_k64 13/13、fsr402_scale PASS、QA 26/26；全部 RC=0，见 `notes/xmnpu-p3-sdk-sync-20261226-r78.md`）。
>
> **2026-12-26 Round 77 CumSum 常量轴 host MVP 集成（仅主机/离线）**：`flash/integrate-r77`（基线 `4b0553e`；保留 Round74–R76 全部内容）cherry-pick `qwen/cumsum-mvp@0c98c67`（base `ea2496e`，单提交 6 files +608/-4，无冲突）集成 ONNX **CumSum 常量轴主机 MVP**（importer + IR/interpret）：`xmnpu_ir.py` 增 `CumSum`（IR registry **84→85**）与共享 `cumsum_host`（镜像 `onnx.reference.ops.op_cum_sum`；reverse 先翻转、exclusive 零首元素、dtype=x.dtype 累加；dtype 集合 f32/f16/f64/i32/i64/u32/u64，bfloat16 拒绝 `E_DTYPE`）；`xmnpu_onnx_importer.py` 增 `_op_CumSum`（常量标量 int32/int64 axis、负轴归一化、`rank>=1`、`exclusive`/`reverse` 仅 0/1、静态 shape、常量折叠；非法输入结构化诊断）；`xmnpu_lowering.py` **显式 fail-closed `E_LOWERING`**（无设备/kernel/runtime/plan CumSum ABI）。新增 `tools/test_xmnpu_onnx_cumsum.py` 24/24（正例 + 独立 numpy/ONNX ReferenceEvaluator 对拍 + 负例 + lowering fail-closed）；`test_xmnpu_ir.py` registry 84→85 与 CumSum 断言更新。主机回归全绿（cumsum 24/24、IR 36/36、lowering 311/311、passes 35/35、conv1d/convtranspose 1d+batch/convgen/model_lib/matmul_batch/matmul_rank2_m/gemm_rank2_m、gather/scatter/gather_nd/gather_elements/scatter_elements/topk/erf/argmaxmin/gather_k64、guard 209/209、conv_guard 11/11、preflight 65/65、runner_preflight 14/14、frame_manifest 13/13、ULP 2 PASS、io_cache 17 PASS、memplan 40/40、tilegen 190/190、conv_ops --check-tpl 17/17、int8 全套、compile 32/32、onnx_conv --local-only 9/9、fsr402_scale PASS、QA 26/26；全部 RC=0，见 `notes/xmnpu-p3-sdk-sync-20261226-r77.md`）。**限制**：仅主机 importer+IR interpret；动态/运行时 axis、非标量 axis、rank0、bfloat16 等 fail-closed；无 plan lowering/设备/新 ELF/ABI/runtime/kernel，无 guard/preflight/阈值/默认行为/QA/waiver 改动；当前 v1 op 子集已包含 CumSum 主机 MVP（R76 的 CumSum 过时说明已加注更正）。**未触设备/adb/su/NPU，不得写 device proven。**
>
> **2026-12-26 Round 76 ConvTranspose1d rank-3 N>1 host lowering 集成（仅主机/离线）**：`flash/integrate-r76`（基线 `a43744e`）cherry-pick `qwen/ct1d-stage-b@642fe93`（Qwen 子代理 `local-qwen4-ct1d-b`，父 `e223119` Stage A，单提交，无冲突；保留 Round75 全部内容）集成 ONNX ConvTranspose rank-3 NCL `[N,C,L]` N≥1（Stage B 补齐 N>1）f16 主机 lowering：移除 rank-3 CT N>1 fail-closed 门（保留 rank>3 拒绝），复用既有逐 batch 分解（stride 零插入上采样与等效 Conv 逐 batch、`bias` 每 batch 仅一次）于抬升 H=1、W=L 几何；N=1（Stage A）、rank-4 CT N=1/N>1 与 Conv1d 行为不变；无新 lowering 代码路径。限制：仅 host lowering/interpret（未真机/未生成 ELF）；rank>3、动态权重/偏置、直接 IR `auto_pad != NOTSET`、负等效 Conv pads fail-closed；`output_padding` 越界 `E_ATTR_VALUE`/负输出空间维 `E_SHAPE_INFER`；逐 batch 上采样缓冲随 `N` 线性增长；下游 batch-aware 消费者未验证；无新 ELF/plan ABI/guard/preflight/阈值/默认行为/内核库/QA/waiver 改动。新增 `test_xmnpu_onnx_convtranspose1d_batch.py` 35/35（13 正向 N=2/3 数值对拍 + 2 逐 batch 独立性（带 bias，与独立 N=1 逐位一致 `max_abs=0`）+ 5 负例，f16 容差 2e-2/DW 3e-2，实测 max_abs 3.84e-4）；3 处陈旧测试断言更新；主机回归 46 套件全绿（含 convtranspose1d_batch 35/35、ct1d 30/30、ct 33/33、ct_batch 24/24、conv1d 13/13、conv1d_batch 19/19、conv_batch 15/15、conv_diag 6/6、convgen 43/43、combo 1/1、model_lib 8/8、IR 36/36、lowering 311/311、passes 35/35、guard 209/209、preflight 65/65、runner_preflight 14/14、frame_manifest 13/13、ULP 2 PASS、io_cache 17 PASS、memplan 40/40、tilegen 190/190、conv_ops --check-tpl 17/17、int8 全套、compile 32/32、onnx_conv --local-only 9/9、gather/scatter/topk/erf/argmaxmin/gather_k64、matmul_batch 19/19、matmul_rank2_m 24/24、gemm_rank2_m 30/30、fsr402_scale PASS、QA 26/26；全部 RC=0，见 `notes/xmnpu-p3-sdk-sync-20261226-r76.md`）。**未触设备/adb/su/NPU，不得写 device proven。**
>
> **2026-12-26 Round 75 ConvTranspose1d rank-3 N=1 host lowering 集成（仅主机/离线）**：`ice/integrate-r75c @ ea2496e` cherry-pick `ice/ct1d-stage-a@e223119`（单提交，无冲突；保留 Round74 Gemm/MatMul 全部改动）集成 ONNX ConvTranspose rank-3 NCL `[N,C,L]` N=1 f16 主机 lowering：lift `H=1` 入既有 2D CT 路径（输入 `[N,C,1,L]`/物理 `[N,1,L,Cp]`、逻辑 NCL；zero-insertion 上采样 + 空间翻转等效 Conv；复用 stride/dilation/非对称 pads/output_padding/group/bias）；rank-4 CT N=1/N>1 与 Conv1d 行为不变。限制：仅 host lowering/interpret；rank-3 N>1 fail-closed `E_LOWERING`（待下游 batch-aware）；rank>3/动态权重/直接 IR `auto_pad != NOTSET`/负等效 Conv pads fail-closed；`output_padding` 越界 `E_ATTR_VALUE`/负输出空间维 `E_SHAPE_INFER`；无新 ELF/plan ABI/guard/preflight/阈值/默认行为。新增 `test_xmnpu_onnx_convtranspose1d.py` 30/30（11 正例+6 负例，numpy fp64 scatter-add 对拍，f16 容差 2e-2/DW 3e-2，max_abs 4.09e-4）；5 处陈旧负例更新；主机回归全绿（ct1d 30/30、ct 33/33、ct_batch 24/24、conv1d 13/13、conv1d_batch 19/19、conv_batch 15/15、conv_diag 6/6、convgen 43/43、combo 1/1、model_lib 8/8、IR 36/36、lowering 311/311、passes 35/35、guard 209/209、preflight 65/65、runner_preflight 14/14、frame_manifest 13/13、ULP 2 PASS、io_cache 17 PASS、memplan 40/40、tilegen 190/190、conv_ops --check-tpl 17/17、int8 全套、compile 32/32、onnx_conv --local-only 9/9、gather_k64 13/13、gather/scatter/topk/erf/argmaxmin、fsr402_scale PASS、QA 26/26；全部 RC=0，见 `notes/xmnpu-p3-sdk-sync-20261226-r75.md`）。**未触设备/adb/su/NPU，不得写 device proven。**
>
> **2026-12-26 Round 74 Gemm rank-2 M>1 host lowering 集成（仅主机/离线）**：`ice/integrate-r74 @ bb9106b` cherry-pick `qwen/gemm-rank2-m@25b4450`（仅该提交）集成 Gemm rank-2 materialized A `[M,K]`（`M>1`）× const B `[K,N]` → `[M,N]` 主机 lowering（复用单图 1x1 conv GEMM，`conv_H=M`，f16/NLC，per-batch bias）；`M==1` 原路径字节不变。新增 `test_xmnpu_onnx_gemm_rank2_m.py` 30/30；`test_xmnpu_onnx_matmul_rank2_m.py` 24/24。限制：仅 host lowering/Gemm；`C` 仅支持标量/`[N]`/`[1,N]` 列广播，`[M,N]`/`[M,1]` 行广播 fail-closed `E_SHAPE_INFER`；`transA=1` fail-closed；convgen rank-2 M>1 未接入（显式 `E_LOWERING`）；batched/rank-3 Gemm importer 拒绝（rank-2 only）；MatMul 不变；无新 ELF/plan ABI/guard/preflight/阈值/默认行为。回归全绿（gemm_rank2_m 30/30、matmul_rank2_m 24/24、matmul_batch 19/19、ct/conv/IR/lowering/model_lib/passes/guard/preflight/int8/compile/QA 26/26 等全部 RC=0，见 `notes/xmnpu-p3-sdk-sync-20261226-r74.md`）。**未触设备/adb/su/NPU，不得写 device proven。**
>
> **2026-12-26 Round 73 MatMul rank-2 M>1 host lowering 集成（仅主机/离线）**：`ice/integrate-r73 @ 6adb5a9` cherry-pick `qwen/matmul-rank2-m@c2adf39`（仅该提交，不重复 645e458/4cc50fd）集成 MatMul rank-2 materialized A `[M,K]`（`M>1`）× const B `[K,N]` → `[M,N]` 主机 lowering（复用单图 1x1 conv GEMM，`conv_H=M`，f16/NLC）；`M==1` 原路径字节不变。新增 `test_xmnpu_onnx_matmul_rank2_m.py` 24/24；`matmul_batch` 19/19（原 M>1 fail-closed 项转正向数值）。限制：仅 host lowering/MatMul；**Gemm rank-2 M>1 仍 fail-closed**；convgen M>1 未接入（显式 `E_LOWERING`）；B 必须常量 rank-2；rank-3 batched `[B,M,K]` 为 Round72 能力；无新 ELF/plan ABI/guard/preflight/阈值/默认行为。回归全绿（见 `notes/xmnpu-p3-sdk-sync-20261226-r73.md`）。**Round72 计数校准**：R72 sync note 字节曾误记为 tracked 19,572,250 B / find 297,985,613 B / du 298,047,913 B，实测（`6adb5a9`）应为 **19,572,470 B / 297,985,833 B / 298,048,133 B**（差 220 B，已校准并加说明）；R72 当时 rank-2 `M>1` 为 fail-closed，R73 已支持 MatMul rank-2 `M>1`（Gemm M>1 仍 fail-closed）。**未触设备/adb/su/NPU，不得写 device proven。**
>
> **2026-12-26 Round 72 batched MatMul host lowering 集成（仅主机/离线）**：`ice/integrate-r72 @ e9b0ab9` cherry-pick `qwen/matmul-batch@645e458`（lead 复核）集成 batched MatMul host lowering：A rank-3 `[B,M,K]` × B 常量 rank-2 `[K,N]` → `[B,M,N]`，逐 batch 1x1 conv GEMM（`xmnpu_lowering.py` +91；`test_xmnpu_onnx_matmul_batch.py` 19 tests；`notes/xmnpu-p1-matmul-batch.md`）。rank-2 MatMul 行为不变。限制：B 必须常量 rank-2；A rank>3 / rank-2 `M>1` 仍 fail-closed；**不支持 batched Gemm**；**不支持 B rank-3 broadcast**；stock conv smem 超限时转 `E_LOWERING`（convgen batched GEMM 未接入）。回归（全部 RC=0，fixtures 仅临时只读 symlink 后删除）：py_compile PASS；matmul_batch 19/19；lowering 311/311；IR 36/36；model_lib 8/8；convtranspose 33/33；convtranspose_batch 24/24；conv1d_batch 19/19；conv_batch 15/15；conv1d 13/13；conv_diag 6/6；convgen 43/43；combo 1/1；passes 35/35；gather/scatter/gather_nd/gather_elements/scatter_elements/argmaxmin/topk/erf/gather_k64 全绿；guard 209/209；preflight 65/65；runner_preflight 14/14；frame_manifest 13/13；ULP 2 PASS；io_cache_plan 17 PASS；memplan 40/40；tilegen 190/190；conv_ops --check-tpl 17/17；onnx_int8 3/3；int8_graph_compile 16/16；int8_quant_dd PASS；int8_qdq 6/6；int8_qadd 6/6；compile 32/32；onnx_conv --local-only 9/9；fsr402_scale PASS（本地 full-chain）；QA 26/26。计数/校准见 `notes/xmnpu-p3-sdk-sync-20261226-r72.md`（Round73 校准 220B 字节误差）。**未触设备/adb/su/NPU，不得写 device proven。**
>
> **2026-12-24 更新注（当前口径）**
> - 主矩阵 **15/15** 真实 f16 模型真机 PASS；**int8 两整模型终版真机 PASS**
>   （mobilenetv2_int8 113,337,583 B、shufflenetv2_int8 47,400,113 B；diff=0/max_abs=0；
>   证据副本 `models/reports/e2e_evidence_20261223/int8_*_result.json`，源
>   `artifacts/xmnpu/int8_full/evidence_*_20261223_222102/222342/`）。
> - **P4 非 CNN 5 模型**（mlp_tabular/attn_pool/wide_deep_rec/seq_tagging_mlp/embedding_lookup）
>   主机 compile+interpret 5/5、独立真机门禁 **5/5**（M1 f16 atol=rtol=0.02；max_abs
>   3.48e-5–7.50e-4；wide_deep_rec/seq_tagging_mlp max_ulp 119/16 仅诊断，非 strict ≤2 ULP；
>   证据副本 `models/reports/e2e_evidence_20261223/p4_noncnn_*`（summary/evidence/device_result），源
>   `artifacts/xmnpu/p4_noncnn/`）；未并入 15/18 device 主矩阵。
> - **注册表/e2e/CI**：`models/models.json` 与 e2e registry 统一 **23 模型**（e2e 29/29、
>   registry **5/5**）；`.github/workflows/xmnpu-local-ci.yml` 已含自包含 host-local 步骤与条件完整
>   e2e 步骤（未远端触发）；自包含主机回归 **21 项**（robustness/conv_guard/e2e_registry +
>   IR/passes `--self-contained` 23/23/ONNX conv/gather/gather_k64/slice/groupconv +
>   layout_ops 30/30/convtranspose 22/0/pool 13/bcast 16/ops_kernels 8/8/tileir_loop 15/15/p2_tmaloop 237 +
>   phase 37/37/kgraph_runner_cli 19/19/p3_queue/p4_queue），HEAD `da5cea2` 干净树 + 覆盖 workflow 修改 21 项全部 rc=0；passes 全量 29/29；
>   `models/models.json` 顶层 `e2e_summary` 已按证据校准为 **23 模型 / 22 device pass / 1 历史 local fail**
>   （int8 两模型 exact、非 CNN 5 模型 f16 atol=rtol=0.02 separate gate；tinyyolov3 保留 v1 非目标 fail），
>   旧 18 模型快照保留在 `e2e_summary_history_20261222`；**不宣称 v1.0 全 gate 完成**。e2e 的
>   report/evidence/device_result 已改为 **13 个 tracked JSON**（`models/reports/e2e_evidence_20261223/`，
>   258919 B，含 `*_source`/`*_sha256` 与 `evidence_tracking`；大 plan.xkg/device logs 仍在 artifacts）；
>   registry 第 5 项检查副本存在/哈希/关键结果/来源一致，5/5 PASS；见 `notes/xmnpu-p4-e2e-evidence.md`、
>   toolchain §96。
> - **P1 HardSigmoid/HardSwish（Round 43）**：`tools/xmnpu_lowering.py` 新增两激活的主机 lowering
>   （rank-4 逻辑 NCHW/NHWC、rank-3 NLC、rank-2 NC；f32 计算、单次 f16 输出；HardSigmoid 的
>   alpha/beta 在 padded channels 掩码为 0，HardSwish `x*clip(x/6+0.5,0,1)`；空张量/不支持 rank
>   结构化 `E_LOWERING`）；`tools/test_xmnpu_lowering.py` 248→**253/253**，free-beam 只读复核 PASS
>   （复核时点 253/253、独立探针 0 误差、padded channels 0、NHWC 链 0 copy2d/transpose；未使用
>   iceman；1 项非阻断 NCHW 分支显式 nhwc 建议经核对为不可达）；全量主机回归 IR 35/35、
>   lowering 253/253、passes 29/29、compile 32/32、guard 209/209、preflight 65/65、robustness 40/40、
>   QA 26/26；**仅主机/离线、未真机、无新 ELF/plan、未触设备/ADB、未改 guard/preflight 规则或
>   waiver**；见 `notes/xmnpu-p1-act-ext.md`、toolchain §97。
> - **P1 Pad rank-3 / rank-2（Round 44）**：`tools/xmnpu_lowering.py::_lower_pad` 扩展 rank-3 `[N,L,C]`
>   （pads 长度 6，N/L/channel）与 rank-2 `[N,C]`（pads 长度 4，N/channel）constant-zero Pad lowering，
>   rank-4 行为不变；channel pad 用 `Cp_out` 行步长与 `pc0` 偏移，输出 ready/`io_layout.channel_pad`
>   正确；负 pad/空维/shape 不匹配/reflect/edge/非零 const/不支持布局结构化拒绝；rank-3 channel pad
>   保留 N≤4096 copy2d 节点上限。由 free-beam 在隔离 worktree 实现（commit `57fd174`），lead 复核
>   后快进合入；独立只读复核 `beam-pad-review` PASS（官方 267/267，独立探针 39/39；未使用 iceman）；
>   `tools/test_xmnpu_lowering.py` 253→**267/267**；全量主机回归 IR 35/35、lowering 267/267、
>   passes 29/29、compile 32/32、guard 209/209、preflight 65/65、robustness 40/40、QA 26/26；
>   **仅主机/离线、未触设备/ADB、无新 ELF/plan、未改 guard/preflight 规则或 waiver、未真机**；
>   见 `notes/xmnpu-p1-pad-rank.md`、toolchain §98。
> - **P2 TileBackend HardSwish / LeakyRelu（Round 45）**：`tools/xmnpu_tilegen.py` 新增
>   `TileBackend.lower_hardswish`/`lower_leakyrelu`（单 `tile_pointwise` 节点；HardSwish f32
>   `x*clip(x/6+0.5,0,1)`、LeakyRelu `max(x,0)+min(x,0)*alpha`），`tools/xmnpu_lowering.py`
>   `_lower_hardswish`/`_lower_leakyrelu` 在显式启用 `tile_backend` 时优先走生成节点，否则保持
>   原 legacy 路径；HardSwish 与 legacy 位级一致，LeakyRelu 数值一致但负零符号可能由 legacy
>   `-0.0` 变为 TileIR `+0.0`（仅允许该零符号差异）。`tools/test_xmnpu_lowering.py` 267→**269/269**；
>   `tools/test_xmnpu_tilegen.py` 190 checks PASS；全量主机回归 IR 35/35、lowering 269/269、
>   passes 29/29、compile 32/32、guard 209/209、preflight 65/65、robustness 40/40、QA 26/26；
>   free-beam 只读复核 **PASS（无阻断 bug）**（HardSwish 65536/65536 f16 位型一致、LeakyRelu 仅 `+0.0` 输入的 ±0 符号差、C=5 padding 通过、默认 legacy 不变；非阻断发现：LeakyRelu 仍未支持 NHWC/rank-3/rank-2、f32 dtype 未接入、alpha 按 f16 舍入）；**仅主机/离线、未真机、无新 ELF/plan、未触设备/ADB**；
>   同步 3 工具与 4 篇 notes（主笔记 + 同步记录）；终版 247 tools / 292 notes.md、notes/ 295 文件、sdk/xmnpu 1,416 文件 / 296931399 B；见 `notes/xmnpu-p2-act-tileir.md`、toolchain §99。
> - **P2 TileBackend HardSigmoid（Round 46）**：`tools/xmnpu_tilegen.py` 新增
>   `TileBackend.lower_hardsigmoid`（单 `tile_pointwise`，f32 affine→clamp；C<Cp 时用 f16 0/1 mask，
>   C==Cp 单输入），`tools/xmnpu_lowering.py::_lower_hardsigmoid` 在显式 `tile_backend` 时优先走生成
>   节点，否则完整回退 legacy（默认 `tile_backend=None` 行为不变）。有限值/±Inf 与 legacy 位级一致；
>   NaN 仅数值等价（lowering 全 65536 f16 位型穷举有 2044 个 NaN payload 位型差，direct generated 位级
>   一致）；alpha/beta 非有限会触发回退。`tools/test_xmnpu_lowering.py` 269→**273/273**（+4 checks），
>   `tools/test_xmnpu_tilegen.py` 190/190；全量主机回归 IR 35/35、lowering 273/273、passes 29/29、
>   compile 32/32、guard 209/209、preflight 65/65、robustness 40/40、QA 26/26；free-beam 只读复核
>   **PASS（无阻断 bug）**（direct generated 65536/65536 bitwise；lowering parity C=5/C=16/NHWC/rank3/rank2
>   mismatch=0；padded NaN `equal_nan=True` 一致；fallback=1 且 legacy tile_ops=4）；**仅主机/离线、
>   未真机、无新 ELF/plan、未触设备/ADB**；同步 3 工具与 4 篇 notes；终版 247 tools / 294 notes.md、
>   notes/ 297 文件、sdk/xmnpu 1,418 文件 / 296961864 B；见 `notes/xmnpu-p2-hardsigmoid-tileir.md`、
>   toolchain §100。
> - **P2 LeakyRelu 布局通用化（Round 47，仅主机/离线）**：`tools/xmnpu_lowering.py::_lower_leakyrelu`
>   改用 `_f32_activation_layout` + `_ready_after_f32_activation`，支持 rank-4 NCHW/NHWC、rank-3 NLC、
>   rank-2 NC（legacy 四算子与 TileBackend hook 两条路径）；默认 `tile_backend=None` 行为不变。
>   f16 数值语义与 legacy 一致，唯一允许差异为输入 `+0.0` 时的 ±0 符号；alpha 按 f16 舍入，NaN/±Inf
>   传播一致；空张量结构化 `E_LOWERING`，f32 输出未接入。`tools/test_xmnpu_lowering.py` 273→**275/275**
>   （+2 checks），`tools/test_xmnpu_tilegen.py` 190/190；全量主机回归 IR 35/35、lowering 275/275、
>   passes 29/29、compile 32/32、guard 209/209、preflight 65/65、robustness 40/40、QA 26/26；
>   free-beam 只读复核 **PASS（无阻断 bug）**（全 65536 f16 位型 direct generated bitwise、fallback 完整
>   legacy、6 种空 shape 结构化拒绝）；**仅主机/离线、未真机、无新 ELF/plan、未触设备/ADB**；同步
>   2 个工具与 4 篇 notes；终版 247 tools / 296 notes.md、notes/ 299 文件、sdk/xmnpu 1,420 文件 /
>   296985710 B；见 `notes/xmnpu-p2-leakyrelu-layouts.md`、toolchain §101。
> - **P4 CI 自包含主机回归 17→21（Round 48，仅 CI/文档）**：`.github/workflows/xmnpu-local-ci.yml`
>   self-contained 步骤新增 `test_xmnpu_phase.py` 37/37、`test_xmnpu_kgraph_runner_cli.py` 19/19、
>   `test_xmnpu_p3_queue.py`、`test_xmnpu_p4_queue.py`；YAML 解析 OK（self_contained_commands=21）；
>   `git archive HEAD`（da5cea2）+ 覆盖 workflow 的无资产/prepared/golden 归档 **21/21 rc=0**；
>   主机全量回归 IR 35/35、lowering 275/275、passes 29/29、compile 32/32、guard 209/209、
>   preflight 65/65、robustness 40/40、QA 26/26；**未改编译器/内核/guard/preflight、未触设备/ADB、无新 ELF/plan**；
>   free-beam 只读复核 **PASS**（干净归档 21/21 rc=0、PyYAML 21 项、phase 37/37、kgraph 19/19、
>   p3/p4 queue OK（19/13 tests），无触设备/ADB/NPU）；见 `notes/xmnpu-p4-ci-more.md`、toolchain §102。
> - **P1 Neg/Abs 布局扩展集成（Round 49，仅主机/离线/文档/SDK）**：集成
>   `free-beam/negabs-layout`（tip `025b9e2`）到 `free-beam/integrate-negabs`（基线 `900f102`）；
>   `tools/xmnpu_lowering.py::_lower_neg_abs` 复用 `_f32_activation_layout` /
>   `_ready_after_f32_activation`，支持 rank-4 NHWC（ready.nhwc=True）并正确传播 nhwc、N/H/W/C/Cp；
>   rank-4 NCHW/rank-3 NLC/rank-2 NC 保持，空张量结构化 `E_LOWERING`，f16 语义不变。
>   `tools/test_xmnpu_lowering.py` 275→**280/280**（+5 checks），tilegen 190/190；
>   全量主机回归 IR 35/35、lowering 280/280、passes 29/29、compile 32/32、guard 209/209、
>   preflight 65/65、robustness 40/40、QA 26/26；仅主机/离线，未触设备/ADB、无新 ELF/plan、
>   未改 guard/preflight 规则或 waiver；同步 2 工具与 4 篇 notes；终版 247 tools / 300 notes.md
>   （notes/ 303 文件）、sdk/xmnpu 1,424 文件；见 `notes/xmnpu-p1-negabs-layouts.md`、
>   `notes/xmnpu-p1-sdk-sync-20261225-negabs-layouts.md`、toolchain §103。
> - **P1 Relu/Clip 布局扩展集成（Round 50，仅主机/离线/文档/SDK）**：集成
>   `free-beam/reluclip-layout`（tip `6c6dd21`）到 `free-beam/integrate-reluclip`（基线主仓 HEAD
>   `6188178`，含 Round 49 Neg/Abs）；`tools/xmnpu_lowering.py::_lower_relu` / `_lower_clip` 复用
>   `_f32_activation_layout` / `_ready_after_f32_activation`，支持 rank-4 NHWC、rank-3 NLC、rank-2 NC；
>   Clip 零拷贝与输入式界限、空张量 `E_LOWERING`；f16 计算链与 TileBackend hook 保持。
>   `tools/test_xmnpu_lowering.py` 286→**291/291**（Neg/Abs 5 + Relu/Clip 11，无漏/重），
>   tilegen 190/190；全量主机回归 IR 35/35、lowering 291/291、passes 29/29、compile 32/32、
>   guard 209/209、preflight 65/65、robustness 40/40、QA 26/26；仅主机/离线，未触设备/ADB、
>   无新 ELF/plan、未改 guard/preflight 规则或 waiver；同步受影响文件；终版 247 tools / 302 notes.md
>   （notes/ 305 文件）、sdk/xmnpu 1,426 文件；见 `notes/xmnpu-p1-reluclip-layouts.md`、
>   `notes/xmnpu-p1-sdk-sync-20261225-reluclip-layouts.md`、toolchain §104。
> - **P2 静态 N 行 TMA 离线生成器集成（Round 52，仅主机/离线/文档/SDK）**：集成
>   `free-beam/loop8-staticn`（commits `dd93fdf` + `bf27354`）到 `free-beam/integrate-staticn`（基线主仓
>   HEAD `64b5d5e`）；新增 `tools/xmnpu_p2_staticn_variants.py`、`tools/test_xmnpu_p2_staticn_variants.py`、
>   `notes/xmnpu-p2-staticn-variants.md`。N=1..8 静态 N 行 TMA 生成器，N=8 与 static8 字节一致；
>   N<8 仅离线、不注册 guard、不上机；f00/f10 语义未证。测试 **105/0**；全量主机回归 IR 35/35、
>   lowering 291/291、passes 29/29、compile 32/32、guard 209/209、preflight 65/65、robustness 40/40、
>   convtranspose 22/0、staticn 105/0、tilegen 190/0、QA 26/26（exit 0）。未触设备/ADB、无新 ELF/plan
>   入库、未改 guard/生产内核；同步受影响文件；终版 249 tools / 304 notes.md（notes/ 307 文件）、
>   sdk/xmnpu 1,431 文件；见 `notes/xmnpu-p2-staticn-variants.md`、toolchain §105。
> - **R1c**：1080p 62 段需 per-node barrier + cache flush；生产 runner `xmnpu_kgraph_run_r1c_flush`
>   sha `e3fd69a2…` 于 02:03 单窗 14/14 逐位 PASS；`--reuse-subgraph` 仍 opt-in，默认推荐 R2
>   `--reuse-stream`；旧二进制勿用于共享 alias 全图。R2/R2M（`--frames 3`）已真机逐位 PASS。
> - **内存**：默认 memplan（含写覆盖证明）**4.11×**（6,093.2→1,482.3 MB），本地 15/15 逐位，
>   新默认真机抽验 6/6 PASS；`--memplan-regions` 5.03× 设计真机 FAIL，默认关闭、不计验收。
> - **P2**：v5 static8/v5safe chain1..8 真机 PASS；**S1i 真机 PASS**（8 行独立逐行乘积 probe，
>   `evidence_s1i_20261224_045010`）；**AB0 真实 A·B 探针真机 PASS**（M=3,K=2,N=512 f32 预打包 A；
>   仅比 rows0..2 的 6144 B，`evidence_ab0_20261224_052343`）；loop8 仍 offline-only；
>   S1d/S1h/S1i/AB0 为静态探针；**AB1a**（M=8,K=1,N=512 全 8 行有效 16384 B，A 窗口 T=9
>   4B uniform 偏移/2 描述符/4 参数）guard 已登记（waived=26）并真机单窗 **PASS**
>   （`evidence_ab1a_20261224_062910/`，out 全 8 行=expected，attempts=1）；**AB1b**
>   （M=8,K=7,N=512 f32，576 词，K=7 静态顺序累加/row7 A 标量打包，全 8 行 16384 B）
>   guard 已登记（waived=74）并真机单窗 **PASS**（`evidence_ab1b_20261224_071324/`，
>   out 16384 B sha `2d33285c…` == expected，attempts=1）；静态探针不证明通用 M/K GEMM；
>   **AB2a**（3 描述符 DemoAdd ABI，M=8,K=1,N=512 f32，128 词，box 512×1 + dispatch=8，
>   全 8 行 16,384 B 逐字节比较）guard 已登记（waived=11）并真机单窗 **PASS**
>   （`evidence_ab2a_20261224_082728/`，out sha `e751b161…` == expected，attempts=1；
>   专用 runner `tools/xmnpu_p2_gemm_ab2_run.py`）；B 8 行复制会掩盖 B 行映射、A rows2/3 ±0
>   输出均 +0，full AB2（B box8/3 描述符 8 行 C_SETUP/K=8 累加）/K>7/动态 gather/f16/int8/
>   性能未实现；**S1g**（保留 word8 d44、A_SETUP 后插 `d02/13 0x6004` count read，160 词，
>   无循环）后补真机单窗 **PASS**（2026-12-24 08:49，
>   `evidence_s1g_20261224_084903/`，全 8 行 16,384 B 逐字节 == expected，attempts=1）；
>   该 PASS 把 S1c_b 的失败归因收敛到 word8 d44 缺失/替换，不证明 A_SETUP 前 count read、
>   非零 count、回边或 TMA 循环；S1e 仍未跑、S1g 无循环。静态探针不证明通用 M/K GEMM 或
>   Gate M2；`tma_loop v2a` 仍 fail-closed。
> - **reduce_anyd（任意 D 行归约，P2 先前已完成项）**：`reduce_anyd_v1` 行带化后
>   **8/8 真机单窗 PASS**（2026-12-22 18:37；rb2 R=600 走 150 bands/452 节点；新的行带 ELF
>   `tile_1179fe1d8031.elf` 入册，旧大 R rb2 ELF fail-closed；证据
>   `artifacts/xmnpu/p2reduce/device_results/`）；本地 `--local-only` 406/406，guard §9.40/
>   §9.41。支持 f16/f32 输入、sum/mean/max/min、f16/f32 输出（图级组合 helper，非任意轴/ONNX
>   自动 Reduce，且受 TMA u16 行跨度与 tail 16B 对齐约束）；不是 Gate M2 通用 reduce/loop 后端。
> - **AB2b B box8（离线 blocker）**：M=1,K=8,N=512 f32 三描述符探针的离线调查
>   （`notes/xmnpu-p2-gemm-ab2b.md`，2026-12-24 09:06）按 fail-closed 判 blocker：
>   195 个 `.xkg/.plan` 的 1,900,273 个 3-TMA node 的 P3 box 行全部为 1，无 3 描述符
>   B box8 实例；f00/f10 17–18 bit CFG 未解码，setup 不对称，无法从 stock A/C 8 行
>   推出 B box8。**未生成候选 ELF/plan/工具/测试，未登记 guard、未开真机窗口**；
>   解除需 CFG 解码或权威参考。full AB2/K=8 累加/3 描述符 8 行 C_SETUP 仍未实现。
> - **P1 Gather K>64 前端多段化（12-24 11:50 主机/guard；12-24 12:22 单窗真机）**：
>   `tools/xmnpu_onnx_min.py` 新增 `_emit_gather_k64`；K≤64 保留原单 stock gather
>   节点，K>64 按物理轴转置→每 64 索引一段 stock gather→`layout_channel_concat`
>   （n=1,h=1,w=outer,dst_c=K）→逆转置；`layout_*` 由既有 `expand_ir` 展开为 copy2d。
>   新增 `test_xmnpu_onnx_gather_k64.py` 13/13+诊断 OK（f16/i8、rank1/4、axis0..3、
>   负 axis、K=65/70/130、Conv→Gather C/H K70、K=64 回归）；13 个生成 plan 用既有
>   stock ELF 做 guard strict **13/13 PASS（errors=0）**；无新 ELF/guard 规则。
>   **真机单窗 PASS（12-24 12:22:12）**：冻结一个 f16 rank4 K=70 常量索引 case
>   （`k70_f16_rank4_1x1x1_outer_inner1`，8 文件；plan 4 节点/3 边 =
>   2×stock `gatherHalfTmaSt` K=64/6 + 2×DemoAdd copy2d）；新 runner
>   `tools/xmnpu_p1_gather_k64_device.py`、host 测试 25/25，kc-guard3 只读复核 PASS；
>   `attempts=1/retry=false`、adb/runner rc 0、out 4096 B 前 140 B == expected
>   sha `289cbc11…`、尾 3956 B 全零、health/boot_id 不变、cleanup ok、无 FROZEN；
>   evidence `artifacts/xmnpu/p1_gather_k64/evidence_gather_k64_20261224_122212/`。
>   只证明该单 case；其他 K>64 shape/i8 与运行时 Gather 未真机；K>65535 或
>   非末轴 rank>5 不支持；无新 ELF/guard 规则/waiver；
>   运行时索引 Gather/Scatter 与通用 GEMM 不在本结果内。
> - **P1 ConvTranspose（stride=1；主机 lowering + CT16 唯一真机单窗 PASS）**：
>   ONNX ConvTranspose（rank-4 N=1 f16、常量权重/bias、stride=(1,1)、
>   output_padding=(0,0)）可经 `import_onnx(verify=True)` 并在 `lower_graph` 复用 Conv
>   路径；支持 group、dilation、非对称 pad、1×1/2×2/一般核与无 bias；ONNX `auto_pad`
>   由 importer 解析为 pads（直接 IR 仅 `NOTSET`）。`IR_OPS`/`IMPLEMENTED_OPS` 75→76
>   （`EXTRA_OPS`/类别同步）；主机 `test_xmnpu_convtranspose.py` 22/22、独立复核 PASS
>   （ORT 对照 max_abs 2.45e-4–2.80e-4）。明确拒绝 stride≠1、output_padding≠0、
>   动态权重、rank≠4、N≠1、负等效 pad。
>   **CT16 真机唯一单窗（14:35）PASS**：冻结 f16 3×3 stride1 pad1 C=OC=16 16×16×16
>   case，plan `9388dc0e…`（stock convSplitHW + DemoAdd，无新 ELF/guard 改动），
>   guard strict waived=42（既有 stock baseline）；新 runner/host 测试 35/35、独立复核
>   PASS（`notes/xmnpu-guard-review-convtranspose-ct16.md`）；attempts=1/retry=false，
>   8192 B 全量比较 max_abs 0.0036273（atol/rtol .02），boot_id 不变、无 FROZEN；
>   evidence `artifacts/xmnpu/p1_convtranspose_static/evidence_ct16_20261224_143457/`。
>   **仅此单 case**，其它几何/精度/性能/生成内核未真机；`P0_LOWERABLE_OPS` 仍 15；
>   详见 `notes/xmnpu-convtranspose.md` §6、toolchain §73。
> - **E0 loop8 语义补齐（离线；loop8 仍冻结）**：`notes/xmnpu-p2-loop8-e0.md`
>   （227 行，sha256 `d91a034d…`，tree-68568ca40b3dca2a）确认 d44 为 TMA A 通路必需
>   但精确条件/副作用未解，d4c 谓词仅推断 s250!=0、zero-trip 未证，d02/13 的 0/满/异常
>   行为未证；copyKernel 仅是 VMEM 计数/早退先例，不能外推 TMA（TMA 与 d02/13 交集 0）。
>   loop8 无入口 zero-trip/上界、guard strict 13 errors/未登记，继续冻结。最小后续 E1 为
>   纯 VMEM count∈{0,1,2} canary 探针，另行 tree-e567ae9465fb4ded。
> - **TMA f00/f10 字段解码（离线，AB2b blocker 维持）**：`notes/xmnpu-p2-tma-cfg-decode.md`
>   （440 行/29,130 B，sha256 `9aeead84…`）核对 3 描述符 (ELF,kernel) 去重 996 个、
>   992 个可定位：全部 `P3[1]=1`、A/B/C `f00/f10` 固定为 `0x1b010/0x10/0x1006`，无
>   B box8 样本；低字段语义未解，gather store box 行 1→128 时 `f10` 恒 `0x1a00e`
>   （反例），旧“强相关”降级；维持 AB2b blocker，lead 已校准旧 notes。
> - **E1 纯 VMEM 零迭代/计数拷贝（guard 登记后真机三档 PASS）**：
>   `artifacts/xmnpu/p2e1/e1_vmem_loop.elf`（1560 B，sha `4d94ea9a…`，32 词与 stock
>   copyKernel 逐词相同、仅 61 B 等长改名）guard exact ELF→`counted_loop_v1` + 3 plan
>   exact SHA 白名单/ELF 绑定（`NONWAIVABLE_CODES`）；guard 209/209、preflight 65/65、
>   E1 静态 271/271、runner 17/17。lead 按 count0→1→2 三次独立单窗（持锁/timeout30/
>   每次一次/完整 8B 比较/失败冻结）**全 PASS**：out sha `e0b5711a…`=`5555…`、
>   `f47c4f46…`=`0155…`、`b0630829…`=`0123 55…`，attempts=1/retry=false，
>   `artifacts/xmnpu/p2e1_device/evidence_e1_count{0,1,2}_20261224_*`，boot_id
>   `26dedf3e…` 未变/health ok/cleanup ok/无 FROZEN。仅证明纯 VMEM count∈{0,1,2}
>   早退/canary/完整输出与改名后加载；不外推 count>2、TMA/f00/f10、loop8 或计数循环、
>   通用 M/K GEMM/Gate M2；AB2b blocker/冻结表不变。
> - **P4 ORT CPU 性能基线（主机离线，非设备）**：`tools/xmnpu_ort_baseline.py`
>   与 `models/reports/ort_cpu_baseline.json`（sha256 `6b21ade4…`，generated_at
>   2026-12-24T02:59:49Z）：ORT 1.32.0 CPUExecutionProvider、1/1 线程、warmup=2/
>   iterations=5、固定 golden 输入、23 模型 **23/23 ok**、`failure_classes={}`；
>   golden 诊断 match=21、reference_golden_diff=2（两 int8 的 ReferenceEvaluator
>   int32 golden 差异 2.242024/1.206800，仅诊断不记失败）；`tinyyolov3` 在 ORT CPU
>   可运行但 xmnpu importer 的 Loop 限制不变。**主机 CPU f32 与设备 f16 p4_bench
>   不可直接计算加速比**；仍无 ORT GPU/xnnl/手写/同精度设备 A/B；见
>   `notes/xmnpu-ort-baseline.md` 与 `notes/xmnpu-toolchain-status.md` §67。
> - **诊断**：tinyyolov3 的 `Loop` 现清晰报 `E_UNSUPPORTED_OP`（非 `E_ATTR_VALUE`），IR 36/36。
> - **回归基线（2026-12-24 10:37 复跑口径；e2e/noncnn 沿用 08:31 未重跑项）**：QA 26/26（35.9 s）、
>   guard 209/209、preflight 65/65、E1 static 271/271、E1 runner 17/17、gemm static 1145/1145、
>   gemm static device 74/74、AB0 250/250、AB0 device 66/66、AB0 runner 6/6、AB1a 454/454、
>   AB1a runner 8/8、AB1b 342/342、AB1b runner 9/9、AB2a 269/269、AB2a runner 9/9、registry 3/3；
>   e2e 29/29、noncnn 52/0、noncnn device mock 13/13（上轮）；
>   guard/preflight 两处测试改为隔离 `elf_root`，不受 `artifacts/xmnpu/p4_noncnn` 新 ELF 副本影响
>   （见 §56）。
> - **2026-12-24 13:06 ConvTranspose 轮回归**：`test_xmnpu_convtranspose.py` 22/22、
>   `test_xmnpu_lowering.py` 99/99、`test_xmnpu_ir.py` 34/34、`test_xmnpu_compile.py`
>   28/28、QA 26/26（34.2 s）；未触设备。
> - **2026-12-24 13:48 P1 Reduce 扩展（主机 lowering；同日 15:14 后单窗见下）**：
>   `tools/xmnpu_lowering.py:_lower_reduce` 初始支持 `ReduceMean/ReduceSum/ReduceMax/ReduceMin`
>   （rank-4 NCHW f16、NLC 对齐物理缓冲）：空间 axes `{2,3}` keepdims 0/1；单轴
>   `{2}`/`{3}` keepdims=1；空 axes + `noop_with_empty_axes=1` alias 输入（`reduce_noop`）。
>   缺省/全轴、其他 axes、单轴 keepdims=0、NHWC view 均清晰拒绝（`ReduceProd` 于 15:40 补齐，见下）。
>   `xmnpu_ops.reduce` 的 sum/mean 用 f32 树形累加（mean 乘 `1/D`），max/min 用 f16；
>   `inner > MAX_DIM(65535)` 预检（复审 MEDIUM 修复）。`test_xmnpu_lowering.py` **114/114**
>   （99→114）、IR 34/34、compile 28/28、guard 209/209、preflight 65/65、QA 26/26（36.1 s）；
>   kc-ir 独立复核（Team task-20/21）最终 PASS（`notes/xmnpu-reduce-review.md`）。
>   **无新 ELF/plan、无 guard 规则变化、未真机**；详见 `notes/xmnpu-p1-reduce.md`、
>   toolchain §72。
> - **2026-12-24 14:37 CT16 轮回归**：CT 22/22、lowering 114/114、IR 34/34、
>   compile 28/28、CT runner 35/35、guard 209/209、preflight 65/65、CT16 --check PASS、
>   QA 26/26（34.8 s）；未再触设备。
> - **2026-12-24 15:14 P1 ReduceMean 唯一真机单窗 PASS（仅主机验证后的一个冻结 case）**：
>   `ReduceMean(x[1,3,6,6] f32, axes=[2,3], keepdims=1)` 编译 f16，
>   4 个既有 stock ELF；plan 7077 B（20 nodes/25 edges/29 bufs），
>   guard strict waived=88（无新 ELF/waiver，preflight targets=1 plans=1 elfs=4 PASS）；
>   `tools/xmnpu_p1_reduce_device.py` + host 35/35，kc-guard3 task-23 独立复核 PASS；
>   evidence `artifacts/xmnpu/p1_reduce_static/evidence_reduce_20261224_151450/`，
>   `attempts=1/retry=false`，out 4096 B（前 32 B 有效）finite，
>   `max_abs=1.0173767805099487e-5`（atol/rtol 0.02），boot_id `26dedf3e…` 未变、
>   root 保持、cleanup ok、无 FROZEN。仅证明该冻结 case；单轴/Sum/Max/Min/其他
>   axes/单轴 keepdims=0 等未真机（ReduceProd 空间 axes case 17:09 单窗 PASS，见下）；`notes/xmnpu-p1-reduce-device.md`、
>   toolchain §74。
> - **2026-12-24 15:18 Reduce 单窗轮回归**：reduce runner 35/35、lowering 114/114、
>   IR 34/34、compile 28/28、guard 209/209、preflight 65/65、QA 26/26（35.4 s）；
>   未再触设备。
> - **2026-12-24 15:40 P1 ReduceProd 主机 lowering（Round 21，仅主机/离线）**：
>   `xmnpu_lowering.py` 注册 `ReduceProd` 并接入 `_lower_reduce`；`xmnpu_ops.reduce_f16`
>   增加 `mode=prod`（sum/mean/prod f32 累加，prod 用 `tile_mul_f32` 配对树、无 `1/D`）。
>   支持 rank-4 NCHW f16 空间 `{2,3}` keepdims 0/1、单轴 `{2}`/`{3}` keepdims=1、noop 恒等；
>   其他 axes/全轴/keepdims=0/NHWC 仍清晰拒绝。`test_xmnpu_lowering.py` **117/117**
>   （114→117；ops selftest OK）、IR 34/34、compile 28/28、guard 209/209、preflight 65/65、
>   QA 26/26（34.3 s）；kc-ir 独立复核 Team task-24 **PASS**
>   （`notes/xmnpu-guard-review-reduceprod.md`）。**无新 ELF/guard 规则/waiver、未触设备**；
>   ReduceProd 空间 axes `{2,3}` keepdims=1 case 于 17:09 单窗 PASS（见下），其余 axes/模式未真机；见 `notes/xmnpu-p1-reduce.md` §5、toolchain §75。
> - **2026-12-24 16:15 P4 健壮性诊断（Round 22；仅主机/离线）**：
>   `tools/test_xmnpu_robustness.py` 23→39 例（新增 `--segment-report` 目录负例 + 15 个固定
>   种子 `0x584D4E5055` 的 ONNX 变异 fuzz：13 `E_MODEL_PARSE`/1 `E_SSA`/1 `E_UNSUPPORTED_OP`），
>   39/39 PASS（`models/reports/p4_robustness.json`，fuzz 15/15）；`--report`/`--segment-report`
>   写 OSError 改 `E_REPORT`（`--json` 时错误 JSON 到 stdout）；错误/诊断 JSON 省略值为 None
>   的可选 `node/op/hint` 键。`test_xmnpu_compile.py` 29/29（加 API 目录断言）、IR 34/34、
>   guard 209/209、preflight 65/65、QA 26/26（36.4 s）；kc-guard3 独立复核 PASS
>   （`notes/xmnpu-guard-review-p4-robustness-r22.md`）。无 ELF/guard 规则变化、未触设备。
>   剩余：out_dir 的 `compile_report.json`/`segmentation.json` 写入仍 best-effort
>   （`except OSError: pass`，复核 F1）；未做随机 plan/ELF 变异与运行期故障注入；
>   详见 `notes/xmnpu-p4-robustness.md`、toolchain §76。
> - **2026-12-24 16:38 P4 健壮性 F1 收尾（Round 23；仅主机/离线）**：
>   复核 F1 关闭：`xmnpu_compile.py` 自动分段 `segmentation.json` 与 CLI
>   `<out_dir>/compile_report.json` 写失败改 `E_REPORT`（`_emit_report_error` 统一
>   JSON/文本输出）；`test_xmnpu_robustness.py` 39→**40/40**（25 定向 + 15 fuzz，新增
>   `compile_report_path_is_directory`）；`test_xmnpu_compile.py` 29→**30/30**
>   （新 `api_segmentation_summary_dir`）；IR 34/34、lowering 117/117、guard 209/209、
>   preflight 65/65、QA 26/26（37.3 s）；kc-guard3 独立复核 Team task-26 PASS
>   （`notes/xmnpu-guard-review-p4-robustness-f1.md`，112 行，sha256 `0cc25e13…`）。
>   无新 ELF/guard 规则/waiver、未触设备；剩余见 `notes/xmnpu-p4-robustness.md` §3、
>   toolchain §77。
> - **2026-12-24 17:09 P1 ReduceProd 冻结空间 case 唯一真机单窗 PASS（Round 24）**：
>   `ReduceProd(x[1,2,3,5] f32, axes=[2,3], keepdims=1) → [1,2,1,1]` 编译 f16；
>   plan 6,310 B（17 nodes/22 edges/20 buffers），`in_x` 4,576 B（payload 480 B）、
>   `v_y` 4,096 B（仅前 32 B 逻辑输出）；3 个既有 stock ELF
>   （`dense_cvt`/`demo_add_f32_copy`/`demo_add_f32_mul`）；guard strict
>   `errors=0 warnings=0 infos=0 waived=88`（无新 ELF/豁免），preflight
>   `targets=1 (plans=1 elfs=3) waived=88 PASS`；host lowering 117/117、IR 34/34、
>   compile 30/30、guard 209/209、preflight 65/65、robustness 40/40、QA 26/26（35.4 s）。
>   单窗 runner `tools/xmnpu_p1_reduce_prod_device.py` + host 35/35；
>   kc-guard3 Team task-27 只读复核 **PASS、无阻断**
>   （`notes/xmnpu-guard-review-reduceprod-device.md`，sha256 `1e339c56…`）。
>   单窗前实测远端 `xmnpu_kgraph_run` sha256 `ae37d85a…50c`（171,072 B，已审版本）、
>   root 与 boot_id `26dedf3e…` 正常。证据
>   `artifacts/xmnpu/p1_reduce_static/evidence_reduce_prod_20261224_170940/`：
>   `SINGLE-WINDOW REDUCE: PASS`、`attempts=1/retry=false/variant_switch=false`、
>   out 4,096 B 前 32 B 与 reference `max_abs=9.956955909729004e-05`
>   （atol/rtol 0.02）、finite；runner rc=0（0.114 s）、boot_id 未变、root 保留、
>   cleanup ok、无 FROZEN。仅证明该冻结 case；其他 axes/单轴/keepdims=0/dtype/rank 与
>   性能未真机，既有 AB2b/loop8/CT16/ReduceMean 边界不变。见
>   `notes/xmnpu-p1-reduce-prod-device.md`、toolchain §78。
> - **2026-12-24 17:45 P1 Softmax rank-4 通道轴主机 lowering（Round 25；仅主机/离线）**：
>   `_lower_softmax` 新增 rank-4 NCHW `axis=1`（含归一化 `axis=-3`）：`rows=N*H*W`、
>   `cols=C`、`Cp=align16(C)`，复用既有 `xmnpu_ops.softmax_f16`；物理 NLC 无新内核/ELF。
>   拒绝 rank-4 非通道轴（H/W，含默认 axis=-1）、NHWC-flag 输入视图（独立复核实测
>   `[1,8,8,8]` + dead Transpose perm=[0,3,1,2] 静默错，已修）、其他秩与 rows>60000。
>   `test_xmnpu_lowering.py` **122/122**（117→122，5 checks）、IR 34/34、compile 30/30、
>   guard 209/209、preflight 65/65、robustness 40/40、QA 26/26（35.7 s）；
>   kc-ir 独立复核 task-28 PASS + MEDIUM → task-29 delta PASS（MEDIUM 关闭；
>   `notes/xmnpu-softmax-rank4-review.md` sha256 `ecf4a392…`）。
>   **无新 ELF/guard 规则/豁免、未触设备**；仅主机扩展，非真机 Softmax 结论；见
>   `notes/xmnpu-p1-softmax-rank4.md`、`notes/xmnpu-lowering.md` §18、toolchain §79。

> - **2026-12-24 18:59 P1 逐点 Max/Min/Neg/Abs 主机 lowering + P3 simplify 规则（Round 27；仅主机/离线）**：
>   P1 `tools/xmnpu_lowering.py` 的 `ELEMENTWISE` 增补 `Max/Min`（复用
>   `_lower_elementwise`，rank-4/3/2、常量广播、legacy/tilegen 双路径），新增
>   `_lower_neg_abs`（`Neg=x*-1`；`Abs=max(x,-x)+0`），并补 rank-3 NLC `pack_input/
>   unpack_output`；`tools/test_xmnpu_lowering.py` **135/135**（122→135）。
>   P3 `tools/xmnpu_passes.py` 增补 opt-in 逐位安全规则：`Transpose(p)∘Transpose(p⁻¹)`
>   对消、`Max/Min(x,x)`、`Abs(Abs(x))`（整数/浮点，排除 fp8/bool），
>   `tools/test_xmnpu_passes.py` **27/27**（24→27）。独立复核：kc-guard3
>   elementwise 复核 PASS 并记录 F1 既有 TileIR/legacy `±0` tie-break 差异（MEDIUM 说明）、
>   F2 `Neg` padding 为 `-0`、F3 测试覆盖等已知限制；kc-model simplify 初判 FAIL
>   （MEDIUM：多输出 Abs 错连）→ lead 加单输出 guard+负例 → delta PASS。
>   主机回归（18:59）：lowering 135/135、passes 27/27（25.05 s）、IR 34/34（5.64 s）、
>   compile 30/30、guard 209/209、preflight 65/65（3.033 s）、robustness 40/40、
>   QA 26/26（34.8 s）；**未触设备/ADB、无新 ELF/plan、未改 guard/preflight 规则或 waiver**。
>   仅主机语义，真实 NPU 上 NaN/±0/Inf 与 Abs 三步链未验；既有限制/blocker 不变。见
>   `notes/xmnpu-p1-elementwise-ext.md`、`notes/xmnpu-p1-elementwise-review.md`、
>   `notes/xmnpu-p3-simplify-ext.md`、`notes/xmnpu-p3-simplify-review.md`、
>   `notes/xmnpu-lowering.md` §19、toolchain §81。

> - **2026-12-25 01:20 P1 Max/Min 变参 n>=2 主机支持（Round 28；仅主机/离线）**：
>   ONNX 前端 `Max/Min` 支持 n>=2 输入并检查全输入 dtype/广播（1 输入仍 E_GRAPH），
>   lowering 左折叠为二元 tile 链（legacy/TileIR，恒等保持 2 输入路径），
>   `verify_shapes` 检查全部输入，P3 二元常量 folder 跳过 n 元节点以免丢输入；
>   独立免费模型 `free-iceman` 只读复核 simplify 边界未发现新 bug（负轴 perm
>   规范化与 bf16 未覆盖为既有边界）。合并后主仓回归：IR 35/35、lowering 138/138、
>   passes 28/28、compile 30/30、guard 209/209、preflight 65/65、QA 26/26、
>   robustness 40/40；**未触设备/ADB、无新 ELF/plan、未改 guard/preflight 规则或 waiver**；
>   新链未真机验证，非常量跨形广播与 P3 n 元折叠限制不变。见
>   `notes/xmnpu-p1-variadic.md`、toolchain §82。

> - **2026-12-25 01:43 P3 simplify 相邻 Transpose 任意置换复合（Round 29；仅主机/离线）**：
>   在 opt-in `simplify` pass 中新增任意相邻 Transpose 复合
>   （`perm=[p1[p2[i]]]`，rule `transpose(transpose_compose)`）；保留逆置换对消优先路径；
>   内层输出仍被其它节点消费或作为图输出/图输入时保守跳过，非法 perm/dtype/shape/metadata
>   一律不改写。`tools/test_xmnpu_passes.py` 新增 1 项（28→**29/29**），覆盖两连非逆、
>   缺省 reverse perm、三连链、共享消费者负例与内层图输出负例，正例前后输出字节一致。
>   主机回归：IR 35/35、lowering 138/138、passes 29/29（25.05 s）、compile 30/30、
>   guard 209/209、preflight 65/65、robustness 40/40、QA 26/26；**未触设备/ADB、
>   无新 ELF/plan、未改 guard/preflight 规则或 waiver**。复合后的单 Transpose 仍受
>   后端 lowering 支持的 perm 限制。见 `notes/xmnpu-p3-simplify-compose.md`、toolchain §83。

> - **2026-12-25 02:13 P1 Transpose 通道轴保持 rank-4 任意置换主机 lowering（Round 30；仅主机/离线）**：
>   在 `_lower_transpose` 对非 NHWC rank-4 NCHW 输入、`perm[1]==1` 的 6 个置换（含 H/W
>   交换 `[0,1,3,2]` 与 N/H/W 环换）复用 `xmnpu_layout_ops.transpose` 物化 NHWC 输出，
>   保持 C/Cp 与逻辑 shape 元数据；`perm[1]!=1`、NHWC 输入、非法 perm/shape 仍
>   E_LOWERING/拒绝，原 identity、NHWC 视图、pixel-shuffle、rank-5 channel shuffle 不变。
>   lowering 测试 138→**148/148**（新增 C=5 正例、LO 缺失/展开上限负例；原 2 正例、
>   负例改 `[0,2,1,3]`）；6 置换附加自检 6/6；`LO.expand_ir` dry-run 将展开失败转
>   `E_LOWERING`。free-beam 复核完成（144/144 时点；6 置换/C=5 正确、2 Medium 已修）。
>   主机回归：IR 35/35、lowering 148/148、passes 29/29、compile 30/30、guard 209/209、
>   preflight 65/65、robustness 40/40、QA 26/26；**未触设备/ADB、无新 ELF/plan、
>   未改 guard/preflight 规则或 waiver**。仅 f16/rank-4/非 NHWC/通道轴保持；转置为
>   物化 copy（大 dims 触 LO 上限时在 lowering 阶段 E_LOWERING），复制 Cp padding；
>   未真机。见 `notes/xmnpu-p1-transpose-chfixed.md`、toolchain §84。

> - **2026-12-25 03:00 P1 Cast 浮点 f16↔f32 主机 lowering（Round 32；仅主机/离线）**：
>   P1 内部计算恒为 f16，浮点 IO 边界本来就用 f16 物理缓冲，`Cast` 在 `f16`/`f32`
>   之间的源/目标只保持/复制视图与 ready 元数据（**保留 NHWC 视图标记**，不发节点；
>   常量折叠/`verify_shapes` 既有路径不变）；`CastLike` 由前端分解覆盖。源或目标为
>   f64/bf16/fp8/整数/bool、含 `saturate` 或 shape 改变时继续以 `E_LOWERING` 拒绝。
>   lowering 测试 148→**151/151**，compile 30→**32/32**（公开 API P1 Cast→Relu→Cast
>   编译 + reference 输出）；主机回归 IR 35/35、lowering 151/151、passes 29/29、
>   compile 32/32、guard 209/209、preflight 65/65、robustness 40/40、QA 26/26。
>   **未触设备/ADB、无新 ELF/plan、未改 guard/preflight 规则或 waiver**；仅 f16/f32，
>   未做真机验证；free-beam 只读复核完成（151/151、32/32；无阻断性 bug，仅 Low 级补测建议）。
>   见 `notes/xmnpu-p1-cast-float.md`、toolchain §86。

> - **2026-12-25 03:48 P1 布局搬运全轴：Concat/Split 全轴 + Slice W 修复（Round 33；仅主机/离线）**：
>   `_lower_slice` W 轴旧 `copy=length` 漏乘 `Cp` 的 bug 修复为 `length*Cp` 并加 W 行步长上限检查；
>   rank-4 `Concat` 扩展 axes 0..3、rank-3 axes 0..2；rank-4 `Split` axes 0..3、rank-3 axes 0..2、
>   rank-2 axis 0；新轴路径拒绝 NHWC 输入并校验 shape/layout；复核加固零尺寸输入/输出拒绝、
>   Slice/Concat 越界 axis E_ATTR_VALUE、const_alias 物化、Cp>MAX_DIM fail-closed。
>   lowering 测试 151→**172/172**（新增 19 + 复核回归 2 check）；主机回归 IR 35/35、
>   lowering 172/172、passes 29/29、compile 32/32、guard 209/209、preflight 65/65、
>   robustness 40/40、QA 26/26；**未触设备/ADB、无新 ELF/plan、未改 guard/preflight 规则或
>   waiver**；free-beam 只读复核完成（随机差分 130 组 0 失败；Medium #1/#3 已修、#2 为明确
>   NHWC fail-closed 限制）；未做真机验证。
>   见 `notes/xmnpu-p1-layout-axes.md`、toolchain §87。

> - **2026-12-25 04:07 P1 Reduce rank-3 NLC 轴 1 主机支持（Round 34；仅主机/离线）**：
>   `_lower_reduce` 允许 rank-3 NLC `(N,L,C)` 的 `ReduceMean/Sum/Max/Min/Prod`，仅轴 1（含 -2），
>   keepdims=0/1；复用 `xmnpu_ops.reduce(outer=N,D=L,inner=Cp)`，keepdims=1 ready `(N,1,C)` rank-3，
>   keepdims=0 ready `(N,C)` rank-2 NC。修复空 axes 非 noop 的全轴集合为 `range(rank)`；
>   rank-4 既有支持集不变；rank-3 其它 axes/全轴/rank-2/NHWC 仍拒绝。
>   lowering 测试 172→**179/179**（新增 7 check：Sum/Mean/noop/空 axes 拒绝/axis0 拒绝；
>   C=5、N=2）；主机回归 IR 35/35、lowering 179/179、passes 29/29、compile 32/32、
>   guard 209/209、preflight 65/65、robustness 40/40、QA 26/26；**未触设备/ADB、无新 ELF/plan、
>   未改 guard/preflight 规则或 waiver**；free-beam 只读复核 PASS（179/179、22/22 探针，
>   无阻断 bug；仅主机/离线，未真机验证）。见 `notes/xmnpu-p1-reduce-nlc.md`、toolchain §88。

> - **2026-12-25 04:31 P1 Reduce batch/rank-2 轴延伸（Round 35；仅主机/离线）**：
>   `_lower_reduce` 增加 rank-4 `{0}/{0,2}/{0,2,3}` keepdims=1、rank-3 `{0}` keepdims 0/1 与
>   `{0,1}` keepdims=1、rank-2 `{0}` keepdims=1 的 ReduceMean/Sum/Max/Min/Prod
>   （outer=1、D=N/N*H/N*H*W/N*L、inner=H*W*Cp/W*Cp/Cp/L*Cp/Cp）；既有 rank-4 空间轴、
>   rank-3 轴 1 与空 axes noop 语义不变；channel/全轴/其它多轴组合与 NHWC 仍拒绝。
>   lowering 测试 179→**196/196**（新增 17 个 check）；主机回归 IR 35/35、lowering 196/196、
>   passes 29/29、compile 32/32、guard 209/209、preflight 65/65、robustness 40/40、QA 26/26；
>   **未触设备/ADB、无新 ELF/plan、未改 guard/preflight 规则或 waiver**；free-beam 只读复核
>   PASS（196/196、62/62 探针，无阻断 bug）；仅主机/离线，未真机验证。
>   见 `notes/xmnpu-p1-reduce-batch.md`、toolchain §89。

> - **2026-12-25 06:05 P1 Softmax rank-4 NHWC 最后一轴（Round 39；仅主机/离线）**：
>   `_lower_softmax` 支持 rank-4 逻辑 NHWC（`[N,H,W,C]`，物理 `[N,H,W,Cp]`）的
>   `axis=3/-1` Softmax：校验 ready 的 NHWC shape/Cp，复用既有 `softmax_f16`
>   （`rows=N*H*W, cols=C, cp=Cp`），输出保持 NHWC 逻辑布局并由既有 `unpack_output`
>   解包；C 不需为 16 倍数，padding 列清零；空张量以 `E_LOWERING` 拒绝，`rows>60000`
>   上限保留；NCHW `axis=1`、rank-2/rank-3 既有路径不变，NHWC 非末轴仍拒绝。lowering
>   测试 243→**248/248**（+3 NHWC checks、+2 空张量 checks）；free-beam 只读复核 PASS
>   （复核时点 246/246；8 NHWC + 3 NCHW + rank2/3 探针通过，max abs ≤ 2.88e-4；
>   Low 空张量项已用 guard 修复；未使用 iceman）。主机回归 IR 35/35、lowering 248/248、
>   passes 29/29、compile 32/32、guard 209/209、preflight 65/65、robustness 40/40、
>   QA 26/26；**未触设备/ADB、无新 ELF/plan、未改 guard/preflight 规则或 waiver**；
>   仅主机/离线，未真机验证。见 `notes/xmnpu-p1-softmax-nhwc.md`、toolchain §93。

> - **2026-12-25 05:47 P1 Pad 四维零填充扩展（Round 38；仅主机/离线）**：
>   `_lower_pad` 支持 rank-4 NCHW constant-0 的 8 值 pads 四维（batch/channel/H/W）：
>   无 channel pad 走 per-N spatial 快路径，有 channel pad 按 `(n,h)` copy2d 搬像素内通道
>   （`copy=C, src_row=Cp, dst_row=Cp_out`，限制 `N*H<=4096`）；空张量输入/输出以
>   `E_LOWERING` 明确拒绝；reflect 仍仅 spatial H/W。lowering 测试 232→**239/239**→
>   **243/243**（+11 checks）；free-beam 只读复核 PASS（复核时点 239/239；独立探针 5 代表 +
>   30 随机均通过，max abs ≤ 6.52e-4；空维度/上限边界 Medium 已修；未使用 iceman）。
>   主机回归 IR 35/35、lowering 243/243、passes 29/29、compile 32/32、guard 209/209、
>   preflight 65/65、robustness 40/40、QA 26/26；**未触设备/ADB、无新 ELF/plan、未改
>   guard/preflight 规则或 waiver**；仅主机/离线，未真机验证。
>   见 `notes/xmnpu-p1-pad-general.md`、toolchain §92。

> - **2026-12-25 05:28 P1 Transpose 通道轴保持布局扩展（Round 37；仅主机/离线）**：
>   `_lower_transpose` 扩展 rank-4 NHWC 逻辑输入/输出（NHWC→NCHW `p[1]==3`、NCHW→NHWC
>   `p[3]==1`、NHWC→NHWC `p[3]==3`）与 rank-3 NLC `p[2]==2` 的通道轴保持置换，复用
>   `xmnpu_layout_ops.transpose` + dry-run，将 expand_ir/材化 `SystemExit` 转 `E_LOWERING`；
>   既有 NCHW `p[1]==1` 统一 helper；修复 `unpack_output` 的 NHWC 4D 解包 bug；通道轴被置换
>   的 rank-4/rank-3 仍拒绝。lowering 测试 218→**231/231**→**232/232**（+13 布局/io/边界
>   checks、+1 材化 SystemExit check）；free-beam 只读复核 PASS（复核时点 231/231；独立探针
>   24 置换/13 支持路径 max abs ≤ 8.13e-4；Medium/Low 已修；未使用 iceman）。主机回归
>   IR 35/35、lowering 232/232、passes 29/29、compile 32/32、guard 209/209、preflight 65/65、
>   robustness 40/40、QA 26/26；**未触设备/ADB、无新 ELF/plan、未改 guard/preflight 规则或 waiver**；
>   仅主机/离线，未真机验证。见 `notes/xmnpu-p1-transpose-channel-last.md`、toolchain §91。

> - **2026-12-25 04:57 P1 Slice 非通道轴正步长（Round 36；仅主机/离线）**：
>   `_lower_slice` 支持单轴正步长（`step>1`）：rank-4 NCHW 的 N/H/W、rank-3 NLC 的 N/L、
>   rank-2 NC 的 N；通道轴 step 仍须为 1，负步长/多轴/NHWC/空结果/shape 不符仍拒绝；
>   正步长长度 `ceil((end-start)/step)` 并校验被切轴输出；`W*Cp`/行数沿用 65535 限制，
>   复核后新增 4096 显式 copy2d 调用上限（六个 strided 分支 fail-closed）。
>   lowering 测试 196→**212/212**（核心）→**218/218**（加 6 个上限拒绝用例）；
>   随机 f16 差分 32/32 逐位一致；free-beam 只读复核 PASS（复核时点 212/212、独立探针 51/51；
>   无阻断 bug；未使用 iceman）。主机回归 IR 35/35、lowering 218/218、passes 29/29、
>   compile 32/32、guard 209/209、preflight 65/65、robustness 40/40、QA 26/26；
>   **未触设备/ADB、无新 ELF/plan、未改 guard/preflight 规则或 waiver**；仅主机/离线，未真机验证。
>   见 `notes/xmnpu-p1-slice-steps.md`、toolchain §90。
> - **2026-12-25 15:33 P4 ULP Phase 1 主机仿真 + P1 Conv 支持矩阵/诊断 + P1 Scatter 调研（Round 59；仅主机/离线；原文误写 15:45，按 b4d5ab5 提交时间修正）**：
>   无冲突 cherry-pick `free-beam/ulp-fix`（`666dfd5`/`692fec3`/`68507bc`）、`free-beam/conv-general`
>   （`90ab4e8`/`c996181`）、`ice/p1-scatter-survey`（`db682d6`）；**未集成** ULP Phase 2 报告、ULP 审计笔记、
>   LN lowering、int8 keepdims；**未改生产 lowering/默认行为/guard/阈值/验收口径**。
>   ULP Phase 1 **仅为 host 仿真/设计与可行性，不是设备验证**，严格 ULP 口径决策（Path A/C）**仍待用户确认、未定**；
>   Conv/Scatter 仅主机/离线调研与主机测试，**Scatter 未实现、未设备验证**。
>   ULP 仿真累计 max current 94 ULP vs fused 1 ULP（seed 0–4 current 15/94/13/4/1，fused 0/1/0/0/0）；
>   MobileNet-like block current max 1024 vs fused 0 ULP（current 64/16/16/64/1024，fused 全 0）。
>   Conv 诊断 6/6、convgen 组合 1/1、convgen 43/43；全量主机回归 IR 36/36、lowering 291/291、passes 35/35、
>   guard 209/209、preflight 65/65、runner_preflight 14/14、frame_manifest 13/13、tilegen 190/190、
>   `--check-tpl` 17/17、QA 26/26，全部 RC=0；**未触设备/adb/su/NPU，不得写 device proven**；
>   见 `notes/xmnpu-p4-ulp-fix.md`、`notes/xmnpu-p1-conv-general-support-matrix.md`、
>   `notes/xmnpu-p1-scatter-survey.md`、`notes/xmnpu-p3-sdk-sync-20261225-r59.md`、toolchain §112。

> - **2026-12-25 Round 60 P1 LayerNorm host lowering 集成（仅主机/离线；`ice/integrate-ln`）**：
>   无冲突 cherry-pick `ice/ln-lowering` `cf6a611`（LayerNorm host lowering：通道轴 ReduceMean + 已声明广播）
>   与 `e45c0d3`（fail-closed 加固 + 真实 ONNX LN e2e）；**未集成** int8 keepdims、ULP Phase2 报告、ULP 审计笔记等待排队分支。
>   保持源码行为不放宽：支持 f16/f32、stash_type=1、Scale 必填、Bias 可选、axis 含最后维且连续、rank2/3/4 已声明广播，
>   分解为 ReduceMean/Sub/Pow/Add/Sqrt/Div/Mul/Add；Div 非常量分母与 Sqrt 输入（非常量/非正）fail-closed `E_LOWERING`；
>   不支持广播/keepdims/shape 组合保持拒绝。真实 ONNX LayerNormalization e2e（f16 lowering）max_abs 0.00094–0.00244。
>   非阻塞小遗留（记录，不改行为）：Abs 正性保守；rank3 scalar docstring。
>   全量主机回归（`TMPDIR=/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/.tmp_r60`）：py_compile PASS；IR 36/36；
>   lowering **311/311**；passes 35/35；guard 209/209；preflight 65/65；runner_preflight 14/14；frame_manifest 13/13；
>   convgen 43/43；ULP 两测试 PASS；Conv 诊断 6/6；convgen 组合 1/1；io_cache_plan 17 PASS；tilegen 190/190；
>   `--check-tpl` 17/17；QA 26/26；全部 RC=0。**未触设备/adb/su/NPU，不得写 device proven**。
>   同时修正 Round59 文档误写时间 15:45→15:33（b4d5ab5 实际提交时间）。见 `notes/xmnpu-p1-layernorm-lowering.md`、
>   `notes/xmnpu-p3-sdk-sync-20261225-r60.md`、toolchain §113。

> - **2026-12-25 Round 62 P1 ScatterND 常量索引 host MVP + ULP 审计 probe 集成（仅主机/离线；`ice/integrate-scatternd-ulp`）**：cherry-pick `26f60cb`（ScatterND importer+IR interpret+fail-closed lowering+12 测试+笔记）与 `c0ea128`（ULP audit+probe），无冲突，保留 Round57–61。ScatterND 仅 host importer/interpret MVP（reduction=none、indices 常量 int64、全静态、K==rank(data)、负索引归一化、OOB/重复索引 fail-closed）；lowering 显式 `E_LOWERING`；**无 plan lowering/设备/新 ELF/runtime/kernel/guard/preflight/waiver 改动**。ULP probe(seed=1/2/42) max_ulp_all=1；审计 strict max_ulp Fail / atol+rtol Pass，`atol=2e-2` 特例，Path A/C 未决，**验收口径未改**。回归（`.tmp_r62/logs/`，RC=0）：py_compile PASS；scatter 12/12；IR 36/36；lowering 311/311；passes 35/35；guard 209/209；preflight 65/65；runner_preflight 14/14；frame_manifest 13/13；convgen 43/43；ULP accum+phase1 PASS；Conv diag 6/6；convgen combo 1/1；io_cache_plan 17 PASS；memplan 40/40；tilegen 190/190；conv_ops --check-tpl 17/17；onnx_int8 3/3；int8_graph_compile 16/16；int8_quant_dd PASS；int8_qdq 6/6；QA 26/26；spot gather 12/12、slice 8/8。Round61 计数更正（lead 实测）：main `sdk/xmnpu` 1,465 文件 / 297,516,681 B，`du -sb sdk/xmnpu`=297,576,869 B（替换“合入后预期 1,465 / 297,516,681 B”）。证据：`notes/xmnpu-p1-scatternd-mvp.md`、`notes/xmnpu-p4-ulp-audit.md`、`notes/xmnpu-p3-sdk-sync-20261225-r62.md`、`notes/xmnpu-toolchain-status.md` §115。**仅主机/离线，未触设备/adb/su/NPU，未真机，不得写 device proven。**

> - **2026-12-25 Round 63 P1 ScatterElements 常量索引 host MVP 集成（仅主机/离线；`ice/integrate-r63`）**：cherry-pick `3d8f625`/`5b6a53c`（`ice/scatterelements-mvp`，base a61a8d0）+ 测试加固 `1d2fe66`（ReferenceEvaluator 对拍仅捕获 ImportError，断言失败不吞）；无冲突，保留 Round62。ScatterElements 仅 host importer/IR interpret MVP：`reduction=none`/缺省、indices initializer/常量 int64、全静态同 rank、axis 归一化（含负 axis）、负 indices 归一化、OOB `E_INDEX_OOB`、重复目标坐标 `E_SCATTER_DUPLICATE_INDEX`、非轴维 `indices.shape[i]<=data.shape[i]`（importer+interpret fail-closed `E_SHAPE_INFER`）；不支持项清晰诊断。lowering 显式 `E_LOWERING`（host-only）；**无 plan lowering/设备/新 ELF/runtime/kernel/guard/preflight/waiver/阈值/默认行为改动**；ScatterND lowering 仍暂停。回归（`.tmp_r63/logs/`，TMPDIR=/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/.tmp_r63，全部 RC=0）：py_compile PASS；scatter_elements 16/16；scatter 12/12；IR 36/36；lowering 311/311；passes 35/35；guard 209/209；preflight 65/65；runner_preflight 14/14；frame_manifest 13/13；convgen 43/43；ULP accum+phase1 PASS；Conv diag (`test_xmnpu_p1_conv_diagnostics.py`) 6/6；convgen combo (`test_xmnpu_convgen_phase2_combos.py`) 1/1；io_cache_plan 17 PASS；memplan 40/40；tilegen 190/190；conv_ops --check-tpl 17/17；onnx_int8 3/3；int8 graph_compile 16/16；int8_quant_dd PASS；int8_qdq 6/6；QA 26/26。计数实测（worktree）：tools 265 py、notes 330 md/333 files、sdk/xmnpu tools 265 py/notes 330 md/333 files、sdk/xmnpu find 741 files/19,176,348 B（tracked 740/19,163,149 B，`du -sb` 19,217,932 B）。Round62 notes 计数更正：实测基线 328 md/331 files（Round62 文档写 327/330，漏计 1）。证据：`notes/xmnpu-p1-scatterelements-mvp.md`、`notes/xmnpu-p3-sdk-sync-20261225-r63.md`、toolchain §116。**仅主机/离线，未触设备/adb/su/NPU，未真机，不得写 device proven。**

> - **2026-12-26 Round 71 ConvTranspose batch N>1 + 陈旧测试断言校准（仅主机/离线；`ice/integrate-r71`，基线 0f8923d）**：cherry-pick `qwen/convtranspose-batch@27c78a6`（Qwen，lead 复核）集成 rank-4 ConvTranspose f16 `N>1` 主机逐 batch lowering（逐 batch 复用现有单图 CT 路径；stride 零插入/上采样按 batch offset；单次 bias；`N==1` 逐字节不变）；rank-3 ConvTranspose1d N>1 仍 `E_LOWERING` fail-closed；下游 batch-aware 未验证；逐 batch 上采样缓冲随 `N` 线性增长；无设备/新 ELF/runtime/plan/kernel ABI。陈旧测试断言校准（非 lowering 修复）：main 0f8923d 上 `test_xmnpu_convtranspose.py` 原 31/32（`diag_weight_rank3` 期待旧 `E_LOWERING`，实际正确行为 `E_SHAPE_INFER`）→ 校准后 33/33（含 batch2 正向数值用例）。回归（`.tmp_r71/`，全部 RC=0）：convtranspose 33/33；convtranspose_batch 24/24；conv1d_batch 19/19；conv1d 13/13；conv_batch 15/15；onnx_conv --local-only 9/9；convgen 43/43+combo 1/1；diag 6/6；IR 36/36；lowering 311/311；passes 35/35；erf/gather/scatter/gather_nd/gather_elements/scatter_elements/argmaxmin/topk/gather_k64 全绿；guard 209/209；preflight 65/65；runner_preflight 14/14；frame_manifest 13/13；ULP 2 PASS；io_cache/memplan/tilegen/conv_ops/int8/compile 全绿；int8_qadd 6/6；fsr402_scale PASS（本地 full-chain）；QA 26/26。计数/校准见 `notes/xmnpu-p3-sdk-sync-20261226-r71.md`。**未触设备/adb/su/NPU，不得写 device proven。**
> - **2026-12-25 Round 70 Conv1d Stage C batch N>1（仅主机/离线；`ice/integrate-r70`，基线 3e28509）**：cherry-pick `qwen/conv1d-batch@d8729e6`（Qwen，lead 复核）集成 Conv1d rank-3 NCL f16 `N>1` Stage C 主机逐 batch lowering（extract/copy2d->单 batch Conv1d->assemble/copy2d，单次 bias；`N==1` 不变）；Conv2D rank-4 / Conv1d rank-3 `N>1` 走逐 batch 分解；ConvTranspose N>1 仍 `E_LOWERING` fail-closed；图 IO 已是 N-aware；下游 batch-aware 与 `pack_input/unpack_output` rank-3 NLC/NCL staging 为既有/后续限制；无设备/新 ELF/runtime/plan/kernel ABI。回归（`.tmp_r70/`，全部 RC=0）：conv1d_batch 19/19；conv1d 13/13；conv_batch 15/15；onnx_conv --local-only 9/9；convgen 43/43+combo 1/1；diag 6/6；IR 36/36；lowering 311/311；passes 35/35；erf 12/12；gather/scatter/gather_nd/gather_elements/scatter_elements/argmaxmin/topk/gather_k64 全绿；guard 209/209；preflight 65/65；runner_preflight 14/14；frame_manifest 13/13；ULP 2 PASS；io_cache/memplan/tilegen/conv_ops/int8/compile 全绿；int8_qadd 6/6；fsr402_scale PASS（本地 full-chain）；QA 26/26。计数/校准见 `notes/xmnpu-p3-sdk-sync-20261225-r70.md`。**未触设备/adb/su/NPU，不得写 device proven。**
> - **2026-12-25 Round 69 Stage B Conv batch N>1 + 测试卫生收尾（仅主机/离线；`ice/integrate-r69`，基线 526bd24）**：cherry-pick `qwen/conv-batch-n@1ce252c+ef30997`（Qwen，lead 复核）集成 rank-4 Conv2D f16 `N>1` Stage B 主机逐 batch lowering（extract/copy2d->单图 conv->assemble/copy2d，单次 bias；`N==1` 不变）；Conv1d N>1/ConvTranspose N>1 仍 fail-closed；下游 batch-aware 限制；无设备/新 ELF/runtime/plan/kernel ABI。cherry-pick `ice/test-hygiene2@c1a7bf2`（fsr402_scale 异常/静默跳过收敛、argmaxmin checker 收窄、gather_k64 BaseException->Exception、int8_qadd 仅 ImportError）；适配 `test_xmnpu_p1_conv_diagnostics.py` N=2 预期。回归（`.tmp_r69/`，全部 RC=0）：conv_batch 15/15（max_abs<=~0.0083）；conv1d 13/13；onnx_conv --local-only 9/9；convgen 43/43+combo 1/1；diag 6/6；IR 36/36；lowering 311/311；passes 35/35；erf 12/12；gather/scatter/gather_nd/gather_elements/scatter_elements/argmaxmin/topk/gather_k64 全绿；guard 209/209；preflight 65/65；runner_preflight 14/14；frame_manifest 13/13；ULP 2 PASS；io_cache/memplan/tilegen/conv_ops/int8/compile 全绿；int8_qadd 6/6；fsr402_scale PASS（本地 full-chain）；QA 26/26。计数/校准见 `notes/xmnpu-p3-sdk-sync-20261225-r69.md`。**未触设备/adb/su/NPU，不得写 device proven。**
> - **2026-12-25 Round 68 Conv1d Stage A 集成 + 提示/注释/测试卫生清理（仅主机/离线；`ice/integrate-r68`）**：cherry-pick `ice/conv-batch-rank3@efa41d7`（Conv1d rank-3 NCL Stage A host lowering，仅 N=1；N>1 `E_LOWERING` fail-closed；无 Stage B/设备/新 ELF）+ `qwen/test-hygiene@15c97d9`（Qwen 子代理审计/修补，lead 核验；ReferenceEvaluator/onnxruntime 仅 ImportError，断言不吞）；清理 3 条陈旧 `_UNSUPPORTED_HINTS`（ScatterND/QLinearMatMul/Resize）并做注释/提示文案修正（ConvTranspose hint 泛化、lowering docstring 泛化、importer TopK 多输出说明、IR interpret docstring 收窄；无生产行为变更）；更新 `AGENTS.md` 本地 Qwen 子代理口径（可与免费模型同时使用，Qwen4 单并发）。**无 plan lowering/设备/新 ELF/runtime/kernel/guard/preflight/waiver/阈值/默认行为改动**；ScatterND lowering 仍暂停。回归（`.tmp_r68/`，全部 RC=0）：py_compile PASS；conv1d 13/13；conv diag 6/6；convgen 43/43；convgen combo 1/1；onnx_conv --local-only 9/9；erf 12/12；IR 36/36；lowering 311/311；passes 35/35；gather 12/12；scatter 12/12；gather_nd 15/15；gather_elements 15/15；scatter_elements 16/16；argmaxmin 18/18；topk 26/26；runner_preflight 14/14；frame_manifest 13/13；guard 209/209；preflight 65/65；ULP 2 PASS；io_cache_plan 17 PASS；memplan 40/40；tilegen 190/190；conv_ops --check-tpl 17/17；onnx_int8 3/3；int8 graph_compile 16/16；int8_quant_dd PASS；int8_qdq 6/6；compile 32/32；QA 26/26。计数/校准见 `notes/xmnpu-p3-sdk-sync-20261225-r68.md`（含 Round67 256B 偏差校准）。**仅主机/离线，未触设备/adb/su/NPU，未真机，不得写 device proven。**
> - **2026-12-25 Round 67 P1 Erf host MVP 集成 + R66 计数口径更正（仅主机/离线；`ice/integrate-r67`）**：cherry-pick `ice/erf-gelu-mvp@640cf21`（+ 小修 `2fb62da`）到 `ice/integrate-r67`（base `1f068da`）。Erf 仅 host importer/IR interpret MVP：ONNX Erf（opset 13–17）单输入/无属性/elementwise float f16/f32/f64，静态 shape；float64 `math.erf` 后 cast 回输入 dtype；const fold；NaN/+inf/-inf 语义；动态 shape/非 float/非法输入数结构化拒绝。lowering 显式 `E_LOWERING`（host-only）；`Gelu/Swish` 未实现。**无 plan lowering/设备/新 ELF/runtime/kernel/guard/preflight/waiver/阈值/默认行为改动**；ScatterND lowering 仍暂停；未触 e35488f。回归（`.tmp_r67/`，全部 RC=0，fixture 缺口只读 symlink 主仓后复跑并移除）：py_compile PASS；erf 12/12；IR 36/36（registry 84）；lowering 311/311；passes 35/35；gather 12/12；scatter 12/12；gather_nd 15/15；gather_elements 15/15；scatter_elements 16/16；argmaxmin 18/18；topk 26/26；guard 209/209；preflight 65/65；runner_preflight 14/14；frame_manifest 13/13；convgen 43/43；ULP 2 PASS；Conv diag 6/6；convgen combo 1/1；io_cache_plan 17 PASS；memplan 40/40；tilegen 190/190；conv_ops --check-tpl 17/17；onnx_int8 3/3；int8 graph_compile 16/16；int8_quant_dd PASS；int8_qdq 6/6；compile 32/32；QA 26/26。Round66 主仓计数口径更正（main 1f068da 实测）：sdk/xmnpu find 1,485/297,771,572 B，`du -sb` 297,832,872 B，tracked 753/19,358,209 B（R65 erratum 后基线 tracked 749/19,293,319 B、find 1,481/297,706,682 B、du-sb 297,767,784 B）。证据：`notes/xmnpu-p1-erf-mvp.md`、`notes/xmnpu-p3-sdk-sync-20261225-r67.md`、toolchain §120。**仅主机/离线，未触设备/adb/su/NPU，未真机，不得写 device proven。**
> - **2026-12-25 Round 66 P1 TopK host MVP 集成（仅主机/离线；`ice/integrate-r66`）**：cherry-pick `ice/topk-mvp@e1bbf6e/05fe7b8`（base 85a6222）-> `ice/integrate-r66`（base `fa04ddd`），按 hunk 解冲突保留 Round64/65 Gather/Scatter/ArgMax/ArgMin 全部 op + TopK；IR registry 实测 82->83，`test_xmnpu_ir.py` 计数/断言同步（含 TopK host-only MVP 断言）。TopK 仅 host importer/IR interpret MVP：const int64 `K`（shape `[1]`，1<=K<=axis dim）、静态 `X` rank>=1、`axis`（默认 -1，归一化）/`largest`/`sorted` ∈ {0,1}、双输出 `Values, Indices`（Indices int64）；主键按 value（largest desc/smallest asc），tie 按原索引升序；`sorted==0` 保持确定性选择顺序（ONNX order undefined）。lowering 显式 `E_LOWERING`（host-only，不路由 device/plan lowering）；`tools/xmnpu_passes.py` 未改。**无 plan lowering/设备/新 ELF/runtime/kernel/guard/preflight/waiver/阈值/默认行为改动**；ScatterND lowering 仍暂停；未触 e35488f。回归（`.tmp_r66/logs/r66_regress.log`，TMPDIR=/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/.tmp_r66，全部 RC=0）：py_compile PASS；topk 26/26；argmaxmin 18/18；gather_elements 15/15；gather_nd 15/15；scatter_elements 16/16；scatter 12/12；gather 12/12；IR 36/36（registry 83）；lowering 311/311；passes 35/35；guard 209/209；preflight 65/65；runner_preflight 14/14；frame_manifest 13/13；convgen 43/43；ULP accum+phase1 PASS；Conv diag 6/6；convgen combo 1/1；io_cache_plan 17 PASS；memplan 40/40；tilegen 190/190；conv_ops --check-tpl 17/17；onnx_int8 3/3；int8 graph_compile 16/16；int8_quant_dd PASS；int8_qdq 6/6；QA 26/26（fixture 缺口只读 symlink 主仓后复跑通过并移除）。计数实测（worktree，同步+提交后实测，最终提交口径）：root tools 269 py；notes 338 md / 341 files；sdk/xmnpu tools 269 py / notes 338 md / 341 files；sdk/xmnpu find 753/19,358,209 B；tracked `git ls-files sdk/xmnpu` 753/19,358,209 B；`du -sb sdk/xmnpu`=19,394,387 B。主仓 `/vol1/1000/DeepSeek 工作区/小米Pad项目/sdk/xmnpu`（R66 合入后 main 1f068da 实测，含未入库 artifacts，本轮未改其 artifacts）：find 1,485/297,771,572 B，`du -sb` 297,832,872 B，tracked 753/19,358,209 B（R65 erratum 后基线为 tracked 749/19,293,319 B、find 1,481/297,706,682 B、du-sb 297,767,784 B）。 证据：`notes/xmnpu-p1-topk-mvp.md`、`notes/xmnpu-p1-topk-survey.md`、`notes/xmnpu-p3-sdk-sync-20261225-r66.md`、toolchain §119。**仅主机/离线，未触设备/adb/su/NPU，未真机，不得写 device proven。**
> - **2026-12-25 Round 65 P1 ArgMax/ArgMin 常量/静态输入 host MVP 集成（仅主机/离线；`ice/integrate-r65`）**：cherry-pick `ice/argmaxmin-mvp@783beac`（base `a61a8d0`）-> `741fa0b`，按 hunk 解冲突保留 Round64 Gather/Scatter 全部 op（ScatterND/ScatterElements/GatherElements/GatherND）+ ArgMax/ArgMin；IR registry 实测 80->82（ArgMax/ArgMin 各 +1），`test_xmnpu_ir.py` 计数/断言同步。ArgMax/ArgMin 仅 host importer/IR interpret MVP：常量/静态输入、rank-0 按 ONNX 拒绝、axis/keepdims/select_last_index 校验、`select_last_index=0` tie 低索引优先、常量折叠；lowering 显式 `E_LOWERING`（host-only，不路由 device/plan lowering）；`test_xmnpu_onnx_argmaxmin.py` 18/18。**无 plan lowering/设备/新 ELF/runtime/kernel/guard/preflight/waiver/阈值/默认行为改动**；ScatterND lowering 仍暂停；未触 e35488f。回归（`.tmp_r65/logs/r65_regress.log`，TMPDIR=/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/.tmp_r65，全部 RC=0）：py_compile PASS；argmaxmin 18/18；gather_elements 15/15；gather_nd 15/15；scatter_elements 16/16；scatter 12/12；gather 12/12；IR 36/36；lowering 311/311；passes 35/35；guard 209/209；preflight 65/65；runner_preflight 14/14；frame_manifest 13/13；convgen 43/43；ULP accum+phase1 PASS；Conv diag (`test_xmnpu_p1_conv_diagnostics.py`) 6/6；convgen combo (`test_xmnpu_convgen_phase2_combos.py`) 1/1；io_cache_plan 17 PASS；memplan 40/40；tilegen 190/190；conv_ops --check-tpl 17/17；onnx_int8 3/3；int8 graph_compile 16/16；int8_quant_dd PASS；int8_qdq 6/6；QA 26/26（35.4s；首次因 worktree 缺 fsr4 tests npz 夹具失败为环境缺口，只读 symlink 主仓后复跑通过并移除 symlink）。计数实测（worktree，同步后）：tools 268 py、notes 335 md/338 files、sdk/xmnpu tools 268 py/notes 335 md/338 files、sdk/xmnpu find 749/19,293,319 B（tracked 749/19,293,319 B；`du -sb` 19,329,299 B，worktree 无未入库 artifacts；含本轮新增 3 文件+后续计数口径更正）。Round64 计数校正（lead 合入后主仓实测 2026-12-25）：root tools 267 py、notes 333 md/336 files、sdk/xmnpu tracked 746 files/19,254,807 B、find 1,478 files/297,668,170 B、`du -sb` 297,729,100 B（R64 sync note 曾写 749/19,248,377 B，属 worktree/tracked 口径混用；以主仓实测为准）；base(85a6222) tracked 741/19,193,101 B（R63 sync note 19,191,658 B 差 +1,443 B；R63 acceptance “740/19,163,149 B”为预提交口径）历史校正保留。证据：`notes/xmnpu-p1-argmaxmin-mvp.md`、`notes/xmnpu-p3-sdk-sync-20261225-r65.md`、toolchain §118。**仅主机/离线，未触设备/adb/su/NPU，未真机，不得写 device proven。**
> - **2026-12-25 Round 64 P1 GatherElements + GatherND 常量索引 host MVP 集成（仅主机/离线；`ice/integrate-r64`）**：cherry-pick `ice/gatherelements-mvp@9c0e05c/4fc9a80` + `ice/gathernd-mvp@9a17e28/a658580`（按 hunk 解冲突，保留 Round63 ScatterElements + 两条新 op）并补 `901b583`（GatherElements interpret 误落 GatherND 分支修复）；registry 按实测 80（ScatterND/ScatterElements/GatherElements/GatherND 均在册）。GatherElements/GatherND 仅 host importer/IR interpret MVP：常量 indices initializer/int64、静态 shape；GatherElements axis 归一化（含负 axis）/负索引归一化/OOB `E_INDEX_OOB`/shape-rank-axis fail-closed；GatherND `batch_dims=0`（MVP）/负索引归一化/OOB `E_INDEX_OOB`/index_depth-rank-shape fail-closed；ReferenceEvaluator 对拍仅 ImportError 跳过、断言失败不吞。lowering 显式 `E_LOWERING`（host-only）；**无 plan lowering/设备/新 ELF/runtime/kernel/guard/preflight/waiver/阈值/默认行为改动**；ScatterND lowering 仍暂停；未触 e35488f。回归（`.tmp_r64/logs/r64_regress.log`，TMPDIR=/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/.tmp_r64，全部 RC=0）：py_compile PASS；gather_elements 15/15；gather_nd 15/15；scatter_elements 16/16；scatter 12/12；gather 12/12；IR 36/36；lowering 311/311；passes 35/35；guard 209/209；preflight 65/65；runner_preflight 14/14；frame_manifest 13/13；convgen 43/43；ULP accum+phase1 PASS；Conv diag (`test_xmnpu_p1_conv_diagnostics.py`) 6/6；convgen combo (`test_xmnpu_convgen_phase2_combos.py`) 1/1；io_cache_plan 17 PASS；memplan 40/40；tilegen 190/190；conv_ops --check-tpl 17/17；onnx_int8 3/3；int8 graph_compile 16/16；int8_quant_dd PASS；int8_qdq 6/6；QA 26/26（35.3s；首次因缺 fsr4 tests npz 夹具失败为环境缺口，只读 symlink 主仓后复跑通过并移除 symlink）。计数（Round64 worktree 实测，同步后）：tools 267 py、notes 333 md/336 files、sdk/xmnpu tools 267 py/notes 333 md/336 files、sdk/xmnpu find 746/19,248,377 B（tracked 746/19,248,377 B，`du -sb` 19,284,185 B）。Round64 计数校正（Round65，lead 合入后主仓实测 2026-12-25）：sdk/xmnpu tracked 746 files/19,254,807 B、find 1,478 files/297,668,170 B、`du -sb` 297,729,100 B（R64 sync note 曾写 749/19,248,377 B，属 worktree/tracked 口径混用；以主仓实测为准）。Round63 口径校正：base(main 85a6222) tracked 实测 741/19,193,101 B（R63 sync note 19,191,658 B 差 +1,443 B；R63 acceptance “tracked 740/19,163,149 B”为预提交口径）。证据：`notes/xmnpu-p1-gatherelements-mvp.md`、`notes/xmnpu-p1-gathernd-mvp.md`、`notes/xmnpu-p3-sdk-sync-20261225-r64.md`、toolchain §117。**仅主机/离线，未触设备/adb/su/NPU，未真机，不得写 device proven。**
> - **2026-12-25 Round 61 P1 int8 `reduce_mean_f32` keepdims=1 host lowering 集成（仅主机/离线；`ice/integrate-keepdims`）**：
>   无冲突 cherry-pick `ice/int8-reduce-keepdims@015fe7a`（base 6778e1b）到 `ice/integrate-keepdims`（base a660c63）。**未集成** 其它待排队分支。
>   保持语义不放宽：`reduce_mean_f32` native 仅支持 `keepdims=1` 在 `f32/NHWC/rank4/N=1/axes=[2,3]`；keepdims=1 输出逻辑 `[1,C,1,1]`/物理 `[1,1,1,C]`；keepdims=0 契约不变（`[1,C]/NC|logical`）；计算链路不变（copy2d+tile_add sequential sum+exact /N+flat copy）；其它 keepdims/axes/rank/N>1/非 f32 仍 fail-closed（`E_INT8_OP_UNSUPPORTED`）。无新增 ELF/plan/guard/preflight/waiver/阈值/默认行为改动。
>   全量主机回归（`TMPDIR=/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/.tmp_r61`）：py_compile PASS；IR 36/36；lowering **311/311**；passes 35/35；guard 209/209；preflight 65/65；runner_preflight 14/14；frame_manifest 13/13；convgen 43/43；ULP 2 PASS；Conv 诊断 6/6；convgen 组合 1/1；io_cache_plan 17 PASS（实际 `test_xmnpu_io_cache_plan.py`）；memplan 40/40；tilegen 190/190；`--check-tpl` 17/17；onnx_int8 3/3；int8 graph_compile 16/16；int8_quant_dd PASS；int8_qdq 6/6；QA 26/26；全部 RC=0。**未触设备/adb/su/NPU，未真机，不得写 device proven**。
>   Round60 主仓磁盘口径推算值（1,463/297,478,852 B）已更正为合入后实测（find 1,464 文件 / 297,493,454 B，`du -sb .`=297,553,576 B）。
>   见 `notes/xmnpu-int8-lowering.md` §21、`notes/xmnpu-p3-sdk-sync-20261225-r61.md`、toolchain §114。

---

## 0. 一页结论（TL;DR，2026-12-26 校准 / Round 92）

| 验收口径（roadmap §0） | 结论 | 一句话数字 |
|---|---|---|
| 1. ≥15 真实模型编译+真机运行 | **PASS** | **真实模型真机通过 = 15 f16 + 2 int8 = 17**（15 f16 `mode=device`/`fail_count=0`；int8 mobile/shuffle 整模型 diff=0/max_abs=0）；P4 **5 个合成非 CNN** 独立真机门禁 5/5，**单列且不计入 17**；`tinyyolov3` v1 非目标 local fail；注册表 23 = 15 + 2 + 5 + 1，device_pass 条目 22 = 17 + 5；仅 host 编译未真机模型数 = 0 |
| 2. 正确性（浮点容差、量化按约定逐位） | **PASS（Path C 口径；strict ULP 诊断 Fail）** | 15 f16 模型 `fail_count=0`（声明 atol/rtol；默认 0.02/0.02，mobilenetv2 0.05、candy/mosaic 0.6 特例）；FSR4 1080p R2 与 R1c cache-flush 均 **14/14 逐位**；int8 两整模型 **diff=0/max_abs=0**；P4 非 CNN 主机 5/5、真机 5/5（独立门禁 atol=rtol=0.02；wide_deep_rec/seq_tagging_mlp max_ulp 119/16 仅诊断）；严格 ≤2 ULP 全量矩阵 **Fail**（`tools/xmnpu_ulp_report.py` 诊断；Path A 列为 v1.x）；通用量化/融合边界未覆盖 |
| 3. 性能不系统性退化于手写 FSR4 链 | **PARTIAL** | 1080p 自动 62 段、R2/R2M/R1c 均真机 14/14；默认 memplan **4.11×**（6,093.2→1,482.3 MB，新默认真机抽验 6/6 PASS）；`--memplan-regions` 5.03× 设计真机 FAIL（默认关闭）；**主机 ORT CPU 单线程 23 模型 f32 基线已补**（23/23 ok；2 量化仅 ReferenceEvaluator golden 诊断；见 notes/xmnpu-ort-baseline.md），但 CPU f32 与设备 p4_bench f16 不可直接比，仍缺 ORT GPU/xnnl/手写/同精度设备 A/B、异步流水与常驻 runner，Gate M2 未达 |
| 4. 通用性（只写 ONNX、清晰诊断） | **PARTIAL（覆盖子集内 PASS）** | 23 模型注册表/e2e/CI（e2e 29/29、registry 5/5）；`tinyyolov3` 的 `Loop` 现报 `E_UNSUPPORTED_OP`、IR 34/34；P2 静态探针已到 AB2a（3 描述符 ABI/box1+dispatch8，全 8 行 16,384 B 真机 PASS；B 行复制限制仍在，full AB2/K>7 未实现）；AB2b B box8 离线判 blocker（无 3 描述符 B box8 字段/实例证据，TMA cfg-decode 复核 996 引用/992 可定位后维持，未生成候选、未登记、未上机）；S1g 后补 PASS 确认保留 d44 时 A_SETUP 后 count read 不破坏静态 A/C 通路（仅 160 词无循环探针）；E0 离线补齐 loop8 语义（d44 必需但条件未解、d4c 谓词/zero-trip 未证、d02/13 0/满/异常未证）；纯 VMEM E1 guard 登记后 count 0/1/2 三次单窗 PASS（仅 stock copyKernel 纯 VMEM，不外推 TMA 计数循环）；loop8/TMA 计数循环仍冻结；P1 ConvTranspose(stride1) 主机 lowering+独立复核，CT16 f16 16×16×16 唯一单窗 PASS（8192 B 全量 max_abs 0.0036273，guard waived=42 基线；其余几何未真机）；P1 Reduce Mean/Sum/Max/Min/Prod 扩展（空间/单轴 H/W keepdims、noop 恒等，主机 117/117、独立复核 PASS；**ReduceMean 空间 axes f16 唯一真机单窗 15:14 PASS** 与 **ReduceProd 空间 axes f16 唯一真机单窗 17:09 PASS**，各仅一个冻结 case；均值/求和/最值等其他 axes/模式未真机，`notes/xmnpu-p1-reduce.md` §6/toolchain §74/§78；P1 Softmax rank-4 通道轴主机 lowering 122/122、独立复核 PASS（未真机，`notes/xmnpu-p1-softmax-rank4.md`）；P1 逐点 Max/Min/Neg/Abs 主机 lowering 135/135，P3 simplify 逆 Transpose/Max-Min/Abs 幂等规则 27/27（未真机，限制见 `notes/xmnpu-p1-elementwise-ext.md`、`notes/xmnpu-p3-simplify-ext.md`）），通用 GEMM/Scatter 等缺口仍在，P2 生成式 GEMM/Conv/TMA 覆盖不全，P3 融合/布局/异步受限 |

**v1.0 总体判断（诚实口径，2026-12-28 Path C 校准）**：验收 1 达成；验收 2 按 Path C 口径**达成 PASS**（模型级 atol/rtol 主门禁：15 f16、FSR4 全链逐位、int8 两整模型；严格 ≤2 ULP 诊断仍 Fail，Path A 列为 v1.x；全量算子/量化配置边界未完成）；验收 3 的 1080p 自动分段与默认 memplan 4.11× 已达成，
但主机 ORT CPU 基线已补齐（仍缺 GPU/手写与同精度设备 A/B）、缺常驻/异步流水与 P2 生成后端覆盖（Gate M2 未达）；验收 4 在 23 模型注册表、
CI 与诊断上取得进展，通用算子/生成器覆盖仍有明确缺口。**计数口径（Round 92 固定）**：真实模型真机通过 = 15 f16 + 2 int8 = 17（均为 ONNX Model Zoo 真实模型；15 f16 的 `m1_*.json` 均 `mode=device`/`fail_count=0`，2 int8 整模型 diff=0/max_abs=0）；5 个合成非 CNN 单列（独立 f16 atol=rtol=0.02 真机门禁 5/5），不计入 17；`tinyyolov3` 为 v1 非目标 local fail；23 模型注册表 = 15 f16 + 2 int8 + 5 synthetic + 1 local fail，device_pass 条目 22 = 17 + 5。**Gate 状态**：M1 **PASS**（5/5）；M4 **项1 PASS、项2/3/4 PARTIAL**；验收 1 **PASS**、验收 2 **PASS（Path C 口径）**、验收 3/4 **PARTIAL**。**发布口径**：f16 通用 CNN/MLP 子集 +
int8 mobile/shuffle 整图 + FSR4 专用全链可用；P4 非 CNN 为独立门禁的合成模型补充；
通用 GEMM/完整量化/融合/常驻 runner/性能基线列为 v1.x 后续。

---

> **以下 §1–§5 为 2026-12-22 技术/证据快照，保留作历史附录；当前验收口径只以 §0 与
> `notes/xmnpu-toolchain-status.md` §20–§81 与 §0 顶部更新注为准。**

## 1. §0 验收口径 1–4 逐条对照

### 1.1 验收 1：真实模型库 ≥15 个编译并真机运行 → PASS（真实 17 = 15 f16 + 2 int8；另 5 synthetic 独立门禁）

证据：`models/reports/m1_<id>.json`（15 个 `summary.mode=device`、`summary.ok=true`、
`checks.device.ok=true`、`compare.fail_count=0`）；汇总见 `notes/xmnpu-p4-model-catalog.md`、
`notes/xmnpu-p4-device-queue.md`；真机队列报告 `models/reports/p4_device_20261222_100852.json`
（2026-12-22 10:08:52–10:18:29，15/15 PASS）。

| 模型（P4 base-15） | precision | tile_backend | 设备 max_abs | 容差 atol/rtol | plan sha（前 12） | 备注 |
|---|---|---:|---:|---|---|---|
| candy | f16 | off | 0.565681 | 0.6 / 0.02 | `b17438ef52bb` | 风格迁移 |
| densenet121 | f16 | tileir | 0.023545 | 0.02 / 0.02 | `74a6edaf405d` | P2 tileir 集成 |
| efficientnet_lite4 | f16 | off | 0.000443 | 0.02 / 0.02 | `38d3cee17c5f` | dwconv fallback |
| emotion_ferplus | f16 | off | 0.001653 | 0.02 / 0.02 | `feb347374a09` | |
| googlenet | f16 | tileir | 0.000499 | 0.02 / 0.02 | `b89729e87660` | P2 tileir 集成 |
| inceptionv1 | f16 | off | 0.000220 | 0.02 / 0.02 | `9238118531d4` | |
| mnist | f16 | off | 0.004853 | 0.02 / 0.02 | `5c650c473905` | MLP |
| mobilenetv2 | f16 | off | 0.040370 | **0.05** / 0.02 | `04a6102f86d8` | 噪声底例外，见 §3.4 |
| mosaic | f16 | off | 1.043999 | 0.6 / 0.02 | `d47526afd83c` | 风格迁移 |
| resnet18_v2 | f16 | off | 0.014828 | 0.02 / 0.02 | `1c7db427d821` | |
| shufflenetv2 | f16 | off | 0.035399 | 0.02 / 0.02 | `dca6d03becca` | |
| squeezenet11 | f16 | off | 0.019150 | 0.02 / 0.02 | `8629fa11a099` | |
| super_resolution | f16 | off | 0.001935 | 0.02 / 0.02 | `baa804278ab7` | 超分 |
| tinyyolov2 | f16 | off | 0.015150 | 0.02 / 0.02 | `ba3db60e8170` | 检测（gather K≤64） |
| ultraface_rfb320 | f16 | off | 0.000890 | 0.02 / 0.02 | `cfb7fb4fdb1c` | 检测 |

- 模型库注册 23 个（`models/models.json` / `tools/xmnpu_model_lib.py --list`；2026-12-26 校准）：
  - 15 个 f16 真机 PASS（上表；官方 P4 队列 15/15）；
  - `mobilenetv2_int8`、`shufflenetv2_int8`：整图 int8 编译+真机 PASS（2026-12-23，diff=0/max_abs=0，`e2e_evidence_20261223`，见 §0/§3.5）；**计入真实模型真机 17**。注意 `models/reports/m1_*_int8.json` 是保留的历史 dry_run/fail 快照（`E_INT8_COMPILE_NOTIMPL`），当前 e2e 以 tracked result JSON 为准；
  - `tinyyolov3`：`E_ATTR_VALUE`/`E_UNSUPPORTED_OP`（Loop 控制流），v1 非目标 local fail（无 plan），不计入；
  - P4 5 个**合成**非 CNN 模型（mlp_tabular/attn_pool/wide_deep_rec/seq_tagging_mlp/embedding_lookup）：独立设备门禁 f16 atol=rtol=0.02，真机 5/5，**单列且不计入 17**。
- 复现（单模型本地/设备；设备命令需 lead 放行、持锁）：
  ```bash
  tools/mlvenv/bin/python tools/xmnpu_e2e_model.py --list-models
  tools/mlvenv/bin/python tools/xmnpu_e2e_model.py --models mobilenetv2 --dry-run --no-report
  tools/mlvenv/bin/python tools/xmnpu_e2e_model.py --models mobilenetv2 --local-only --no-report
  # 真机（仅在有窗口/持锁/timeout 时）：
  tools/mlvenv/bin/python tools/xmnpu_e2e_model.py --models mobilenetv2   # 默认 device 模式
  ```

### 1.2 验收 2：正确性（浮点容差 + 量化逐位）→ PARTIAL（主路径 PASS）

- **浮点主路径（15 模型，f16）**：`compare.pass=true`、`fail_count=0`；
  门限为 `atol/rtol`（多数 `atol=0.02, rtol=0.02`；candy/mosaic `atol=0.6`；mobilenetv2 明示
  `atol=0.05`，因 ~100 节点深 f16 模型的舍入噪声底约 0.04，ORT f16-storage 仿真 max_abs=0.0365，
  lead tolerance ruling 2026-12-21，非 lowering bug）。`--strict-ulp` 为可选诊断门，不是默认门。
- **量化（FSR4 4.0.2 严格链，i8）**：1080p 真机全链 14/14 pass **逐位 0 mismatch**
  （`notes/xmnpu-fsr402-full-chain.md` §11、`models/reports/p3_fsr4_1080p_device_3.json`）；
  960x544 真机 14/14 pass、12 段、88.9s。比较器要求输出长度=declared（ref.nbytes 或 +4096 且尾零）
  并逐字节比较。
- **int8（P1-d）**：
  - 语义：两个 int8 模型 `xmnpu_onnx_int8.interpret_ir` 对 golden（ReferenceEvaluator/f64 语义）
    `max_abs=0.0`、0/1000 mismatch（`tools/test_xmnpu_onnx_int8.py` 2/2 PASS；golden
    `models/golden/*_int8.ref.npz`）；QLinearAdd 离线 DD 穷举 0/786,432、naive f32 中间 6 mismatch；
    ORT 1.32 QLinearConv/QLinearAdd 与 f64 参考存在已知差异（见 §3.5）。
  - 真机：**仅 v480 垂直切片**（3 节点 n0 exactconv_int8 → n1 merge → n2 DD）单次 PASS：
    plan `051755d3…`、`exactconv_int8.elf bf2b1691…`、`int8_kernels.elf 1e69227d…`、
    runner rc=0、StreamSync=0、instantiate 0.821ms、输出 200704B `ndiff=0`、
    sha256 `76572381cd9442704d6ef24cfe772186c5a4f2404a89908230ea93093eb786a6` == golden == manifest；
    健康检查 boot_id 不变（无重启/未丢 root）。证据 `notes/xmnpu-int8-lowering.md` §7.3、
    `/tmp/kc_conv2_int8/v480_device_evidence_20261222_155920/`。
  - 整模型（2026-12-23 已补齐，Round 92 校准）：mobile/shuffle 两整模型编译+真机 PASS，diff=0/max_abs=0，
    证据 `models/reports/e2e_evidence_20261223/`（tracked result JSON：mobilenetv2 plan 113,337,583 B、
    shufflenetv2 plan 47,400,113 B；`models/models.json` 的 `e2e` 字段）；v480 垂直切片为更早历史证据。
    仍为 per-tensor 子集（QLinearConv/Add/GAP/Shuffle/MM/DD 等），其余 int8 配置 fail-closed（`E_INT8_COMPILE_NOTIMPL` 等），
    通用量化配置边界未覆盖；详见 §3.5。
- 复现：
  ```bash
  tools/mlvenv/bin/python tools/test_xmnpu_onnx_int8.py          # 2/2 PASS
  tools/mlvenv/bin/python tools/test_xmnpu_int8_device.py        # 12 tests OK（离线/仿真）
  tools/mlvenv/bin/python tools/test_xmnpu_int8_qadd.py          # 6 tests OK（离线 DD 原型）
  tools/mlvenv/bin/python tools/test_xmnpu_int8_slice.py         # --device 仅真机窗口
  ```

### 1.3 验收 3：性能（相对手写 FSR4 链不系统性退化；图级/延迟目标）→ PARTIAL

- **FSR4 4.0.2 1080p 全链真机**（`--device-verify-1080p --pack-in-buffers`，自动分段 62 段、
  无手工 `--split-nodes`）：RUNNER_EXIT=0、launch 62/62、instantiate 25,082.5ms、launch 10,991.1ms、
  device **167.9s**、14/14 逐位 0 mismatch；960x544：88.9s（inst 8,501.9ms、launch 2,371.1ms，12 段）。
  证据 `models/reports/p3_fsr4_1080p_device_3.json`、`notes/xmnpu-fsr402-full-chain.md` §11。
- **内存（15 模型，离线 plan 统计）**：默认 `--memplan` 顶层 buffer 总字节
  6,093.2MB → 3,651.4MB（**-40.1%，1.67×**）；opt-in `--memplan-regions` → 1,210.8MB
  （**-80.1%，5.03×**），15/15 local bitwise_equal、guard ok，但 plan 文本 +12.8%、regions 真机抽验未见记录。
  1080p `pack_in_buffers`（32MB pool）：in 63,110 → 55 pools/1.841GB，plan 117,161,980→118,404,990B，
  top buf 64,524→1,469。证据 `notes/xmnpu-p3-memory.md` §2/§3.7、`models/reports/p3_plan_manifest.json`。
- **P2 生成内核性能**：仅单 kernel 本地探针 0.82ms vs 手写 demo 0.91ms（≈0.90×，满足
  70–80% 门槛的探针证据）；googlenet tileir 节点 57/6328（1.08%）/ 1.57%，整模型真机 A/B 未见记录；
  `notes/xmnpu-p2-e2e.md`。
- **未达/缺口**：
  - **部分补齐**：已有主机 ORT CPU 单线程 23 模型 f32 基线（`notes/xmnpu-ort-baseline.md`；
    `models/reports/ort_cpu_baseline.json`，23/23 ok，2 量化仅 reference golden 诊断，
    `atol=rtol=0.02`；CPU f32 不可与设备 p4_bench f16 直接算加速比）；仍缺 ORT GPU/xnnl、
    手写/同精度设备基线及 A/B 分离基准（`notes/xmnpu-p4-bench.md` 仍只有编译器/设备自身统计）；
  - 内存 ≥2× 只在 `--memplan-regions` opt-in 且仅本地验证；默认 `--memplan` 1.67× < 2×；
  - 常驻 runner/异步流水未实现（`--batch FILE`、`--pool-in-files`、`--io-cache`、`--pull-tar` 为
    opt-in 本地工具，未做真机 A/B；960 端到端 ~78s 输入加载瓶颈未在默认链路消除）；
  - 1080p 全图本地 interpret 未跑（128k 节点/38GB），正确性证据来自真机 + 单 pass 离线。

### 1.4 验收 4：通用性（只写 ONNX + 清晰诊断而非崩溃）→ PARTIAL（覆盖子集内 PASS）

- **只写 ONNX**：15 个真机模型均由 `tools/xmnpu_onnx_importer.py`（opset 13–17）→ IR v2 →
  `tools/xmnpu_lowering.py`/`xmnpu_convgen.py`/`xmnpu_tileir*` → plan/ELF；`xmnpu_compile.py`
  不要求手写 plan/配方；自动分段（1080p 62 段）替代手工 `--split-nodes`。
- **诊断**：`tools/test_xmnpu_robustness.py` 40/40 PASS（`models/reports/p4_robustness.json`，12-24 后）：
  `E_MODEL_PARSE`、`E_UNSUPPORTED_OPSET`、`E_DYNAMIC_SHAPE`、`E_UNSUPPORTED_OP`、`E_SHAPE_INFER`、
  `E_SSA`、`E_DTYPE`、`E_BUNDLE`、`E_LOWERING`、`E_INT8_COMPILE_NOTIMPL` 等，CLI 非零 rc 且无
  traceback；已知诊断小缺口见 §3.9。
- **未达/缺口**：P1 通用算子表未全落地（通用 GEMM/MatMul 分块核、ConvTranspose、Scatter、
  非行内 Reduce、部分 Resize/Pad 组合）；int8 已支持两整模型（per-tensor 子集）+ v480 切片，通用量化配置未覆盖；动态 shape/控制流为 v1 非目标（有诊断）。
- 复现：`tools/mlvenv/bin/python tools/test_xmnpu_robustness.py`。

---

## 2. P0–P4 验收项逐条对照

### P0 规格与基座（Gate M0）

| 验收/任务项 | 状态 | 证据与数字 | 复现命令 | 未达/差距 |
|---|---|---|---|---|
| §0 口径冻结、15 模型清单、容差 | PASS | `notes/xmnpu-general-compiler-roadmap.md` §0；`notes/xmnpu-p4-model-catalog.md` 18 注册模型；`models/models.json`/`sources.json`（ONNX Model Zoo，opset 13） | `tools/mlvenv/bin/python tools/xmnpu_model_lib.py --list --summary` | 无 |
| 模型库 + golden 工具（固定种子、ORT/NumPy、误差/性能 JSON） | PASS | `tools/xmnpu_model_lib.py`；16 f16 模型 golden 用 ORT 1.32.0 CPU，2 int8 模型用 ReferenceEvaluator+自定义域；`--verify-download` 18/18；`--verify-golden` | `tools/mlvenv/bin/python tools/xmnpu_model_lib.py --verify-golden`；`--oracle` | 量化 golden 语义以 ReferenceEvaluator f64 为准，非 ORT（ORT bug，见 §3.5） |
| CLI + Python API 骨架 | PASS | `tools/xmnpu_compile.py`（`compile_model(model_path, *, shape=None, default_batch=None, default_dims=None, precision="auto", out_dir=None, emit_ir=True, emit_plan=True, analyze_only=False, strict_lowering=False, run_reference=False, fold_constants=True, input_hex=None, lowering="auto", bundle_dir=None, bundle_preflight=True, tile_backend="off", optimize=False, passes=None, memplan=False, memplan_regions=False, split_nodes=None, segment_report=None) -> CompileResult`） | `tools/mlvenv/bin/python tools/xmnpu_compile.py --help` | 无 |
| Graph IR v2（SSA、dtype/layout/shape/const、确定性拓扑序、JSON、verify、诊断） | PASS | `tools/xmnpu_ir.py`、`tools/xmnpu_onnx_importer.py`（opset 13–17、com.microsoft、shape/type、广播、常量折叠、动态维 `--shape`）；`notes/xmnpu-ir-v2.md`；`tools/test_xmnpu_ir.py` **34/34** | `tools/mlvenv/bin/python tools/test_xmnpu_ir.py` | 有限动态维只支持 `--shape`/`--default-batch`/`--default-dims` 静态化 |
| ONNX importer v2 | PASS | 同上；76 IR ops（2026-12-24，含 QDQ/QLinear*）；17/18 可导入（tinyyolov3 Loop 清晰拒绝） | 同上 | 覆盖任务表列出的算子；控制流为 v1 非目标 |
| ISA/ABI 缺口表 + 守卫 | PASS | `notes/xmnpu-isa-gaps.md`（18 项）；`tools/xmnpu_guard.py`、`tools/xmnpu_preflight.py`、`tools/xmnpu_elf_check.py`；当前 **guard 157/157、preflight 47/47**（2026-12-22 16:12 复跑） | `tools/mlvenv/bin/python tools/test_xmnpu_guard.py`；`tools/mlvenv/bin/python tools/test_xmnpu_preflight.py` | 见 §3.1：多处 ISA 语义仍未验证（白名单/policy 拒绝） |
| 验收：CLI 可编译 FSR4 等价图（回归保持） | PASS | FSR4 4.0.2 全链 64x40/320x240/480x360/640x480/960x544/1080p 真机/离线记录；QA **26/26**（`artifacts/xmnpu/qa/results.json`，2026-12-22 15:54） | `tools/mlvenv/bin/python artifacts/xmnpu/qa/run_local_tests.py` | 1080p 只是全链真机 + 单 pass 离线，无全图本地 interpret |
| 验收：3 个样例可加载并生成 IR；缺口表与验证守卫落地 | PASS | `tools/test_xmnpu_compile.py` **28/28**；`test_xmnpu_ir.py` 34/34；18 模型 registry；guard/preflight 通 | 两个测试命令 | 无 |

### P1 算子与形状覆盖（Gate M1）

| 验收/任务项 | 状态 | 证据与数字 | 未达/差距 |
|---|---|---|---|
| 1. 通用 Conv/DWConv | **PARTIAL** | `tools/xmnpu_convgen.py` 生成 f16 conv（zero-pad、group/dwconv→零块对角稠密展开、dilation→零插 taps、stride 下采样、非方核按 max(KH,KW) 补方形权重左上、非对称 pad；行带+halo 切分、OC 分块、可选 bias；15 模型覆盖）；`xmnpu_lowering.py` 宽对齐修复（方核 K≥1 且 OW%16!=0 右 pad 到 16）；efficientnet depthwise fallback（4 模型本地） | stock `convSplitHW` 仍限 stride1/dilation1/group1/方核/对称 pad/OC≤511 且 512%OC==0/f16；**ConvTranspose 未支持**；stride>1 走全分辨率 conv+copy2d 下采样（MAC ×sh×sw）；group/dwconv 为稠密零权重展开（plan/权重膨胀）；无通用 conv 生成器的 i8/fp8 |
| 2. GEMM/MatMul（bias/激活融合） | **PARTIAL** | 1x1 conv/MatMul→1x1 conv 路径；`xmnpu_p2-reduce-gemm-design.md` 仅设计/原型；M1 内 MLP（mnist）真机 PASS | 无通用分块 GEMM 内核/生成后端；无 TileIR GEMM；bias/激活融合仅局部（P3 conv_affine opt-in 为 BN/scale） |
| 3. 布局与数据搬移（Transpose/Concat/Pad/Split/Slice/Gather/Scatter、copy2d） | **PARTIAL** | lowering 支持 Transpose（2D/4D/5D channel shuffle 等）、Concat 任意轴、Pad（rank-4 NCHW spatial pad；constant 0 或 reflect）、Split/Slice、Gather（K≤64）；Resize（rank-4 NCHW、nearest/asymmetric/floor）；copy2d/phase 内核真机验证（FSR4 链）；15 模型覆盖；12-24 前端 Gather K>64 多段化（主机逐字节 13/13+诊断、13/13 plan guard strict PASS；12-24 12:22 冻结 K=70 f16 单 case 真机单窗 PASS，既有 stock ELF，25/25 runner 测试，无新 waiver） | 单 stock gather 仍硬限 K≤64（`E_GATHER_THREADS`）；前端 K>64 已拆分并完成 **1 个 K=70 f16 单窗**（其余 shape/i8/运行时索引未真机）、K>65535 或非末轴 rank>5 不支持且展开节点数随 outer/chunk 增长；**Scatter 未支持**；Pad 仅 rank-4/spatial/零或 reflect（非零 constant 拒绝）；Resize 仅 nearest/asymmetric；Transpose 经 layout ops 非 TileIR 原生、无性能数据；Arbitrary 轴/大 dtype 组合未全测 |
| 4. 广播逐点与归约（elementwise、Reduce、Softmax/LN/BN） | **PARTIAL** | 广播逐点/Relu/Clip/LeakyRelu/Exp 等经 lowering/tileir；Reduce：tile_reduce v1/v2 sum/max/min/mean 真机 23/23（仅 512-lane 行内，rows×512=n）；任意 D 行归约 reduce_anyd **行带化后 8/8 真机 PASS**（2026-12-22 18:37；本地 406/406；受 TMA u16 行跨度限制；12-24 注：此前为本地 360/360 候选）；Softmax（rank-2 NC / rank-3 NLC last-axis；**rank-4 NCHW 通道 axis=1/-3 主机 lowering 122/122、独立复核 PASS，未真机**；rows≤60000）、LRN、InstanceNorm、BatchNormalization（折入 Conv 或独立 tile_mul/add）在 M1 模型真机通过；P1 ONNX ReduceMean/Sum/Max/Min 主机 lowering（空间 `{2,3}` 与单轴 H/W）**114/114**、独立复核 PASS（未真机，`notes/xmnpu-p1-reduce.md`）；conv_affine（Conv+BN/scale+bias 融合）opt-in 本地 PASS | 任意轴组合/全轴 ONNX Reduce 仍未落地；ONNX 自动 Reduce 仅支持 Mean/Sum/Max/Min 空间 `{2,3}` keepdims 0/1 与单轴 `{2}`/`{3}` keepdims=1（未真机）；任意 D 行 helper reduce_anyd 已 8/8 真机（受 TMA u16 行跨度/图级组合限制）；无 softmax/LN 专用融合核；无 tiled GEMM reduce 后端 |
| 5. 量化/类型（QDQ、Cast、per-axis、f16↔f32↔i8/u8、饱和） | **PARTIAL** | IR/importer 支持 QDQ/QLinear*；`xmnpu_onnx_int8.py` 语义 lowering + numpy interpret 对 golden 逐位 0/1000；QLinearAdd DD 穷举 0/786,432；**v480 真机垂直切片 PASS**；FP8 decode/quant 内核与 FSR4 fp8 链有真机记录；f16/f32/i8/u8 CVT 内核本地/真机（`test_xmnpu_dense_cvt.py`） | 整模型 int8（QAdd/QGAP/QDQ/Shuffle/QMM）未落地；无通用 per-axis/int8 图编译路径；fp8 仅专用链，非通用 ONNX fp8 量化图 |
| 6. ONNX 前端 v2 | PASS | `tools/xmnpu_onnx_importer.py`（opset 13–17、com.microsoft 域白名单、shape/type 规则表、广播、简单常量折叠、initializer/Constant、E_* 诊断）；`test_xmnpu_ir.py` 34/34；17/18 可导入 | Loop/If 等控制流清晰拒绝（v1 非目标）；动态维需显式静态化 |
| 验收：新增算子/形状有本地+真机测试；3–5 真实 CNN/MLP 全链真机；无手写 plan JSON | **PASS（范围超出 3–5：15 个）** | 15 模型真机 PASS（表 §1.1）；各算子/原语有本地/真机测试（QA 26/26 + 各 `test_xmnpu_*`）；M1 5/5 | 但 P1 任务 1–5 的完整算子矩阵未全部真机（见上各行）；「每个新增算子都有真机误差表」对部分新算子仅本地/离线 |

Gate M1 结论：**达成**（M1 5/5 → 扩展到 15 模型真机 PASS）；P1 全量算子清单仍为 v1.x 工作。

### P2 通用内核代码生成（Gate M2）

| 验收/任务项 | 状态 | 证据与数字 | 未达/差距 |
|---|---|---|---|
| Tile IR/生成式内核（循环+分块+边界+load/store/ALU/CVT/reduce/barrier） | **PARTIAL** | `tools/xmnpu_tileir.py`（v0/v1/v2/v2b pointwise、宽行、reduce）、`xmnpu_tileir_ops.py`、`xmnpu_tilegen.py`（TileProgram/TileBuilder/plan_tiling/compile_tile_program；仅 `loops_mode="expand"`，拒绝 `alu_kernel`）；`TileBackend` 接 lowering（binary/relu/clip/exp），`--tile-backend tileir`；`xmnpu_tileir_loopgen.py` alu_loop_v1 生成（真机 count 1..8 PASS）；`notes/xmnpu-p2-gen-capability.md`、`p2-e2e.md`、`p2-tileir-loop.md` | 无通用循环代码生成后端（寄存器分配/指令选择/TMA 描述符规划/调度）；TileIR 右操作数须 leaf、左倾链、仅 expand；TMA-in-loop 真机 FAIL 被 fail-closed（见 §3.6）；无 barrier/TMA 通用循环 |
| 代码生成后端（向量寄存器分配、指令选择/调度、TMA/shared、unroll、512 lane） | **PARTIAL** | tilegen 沙箱→共享：Tile IR 生成 ELF（per-graph `tile_<12hex>.elf`，builder provenance）、`xmnpu_tileir_provenance.py`；tileir 与 off 路径 14 模型 bitwise 一致（googlenet local PASS plan `b89729e87660`） | 无完整寄存器分配/调度器；无 loop unroll；TMA 多缓冲/循环尚未真机；生成后端只覆盖逐点子集与行内 reduce |
| ISA 补全（控制流/模式/标量/异常/同步） | **PARTIAL** | `notes/xmnpu-isa-gaps.md` 18 项；d44/d4c 控制流仅有限验证（exactconv 用 d4c/06 报 ISA_CTRL_UNVERIFIED）；同步仅 d60/01 实测；TMA/VMEM 约束由 guard 强制 | d00 标量、mode=2、f16 SUB、多维 DMA/异步、异常语义未解；d44/d4c/d54 语义未验证；不能在未白名单路径使用 |
| 互操作（生成内核按 arg/tma/va 接入 arena，与 stock/手写混跑） | **PASS（子集）** | `tile_pointwise`/`tile_reduce`/`row_fallback` GC 节点协议；FP8/exactconv/stock 混跑；bundle/manifest/preflight；guard provenance（`int8_kernels` 2 内核固定入册等） | 生成内核种类有限；row_fallback 行 subbuf/p 别名 16B 对齐无强制检查（§3.2）；TMA loop 失败冻结 |
| 验收：任意广播逐点/Reduce 图无需手写内核即可生成并逐位通过 | **PARTIAL** | 逐点：TileIR/tilegen 覆盖广播逐点（真机 v1/v2/v2b、宽行本地 51/51）；Reduce：仅 512-lane 行内真机 23/23；行带化任意 D 行 reduce_anyd **8/8 真机 PASS**（本地 406/406；12-24 注：此前为本地 360/360） | 任意广播逐点未全自动（仅白名单 pattern）；任意轴 Reduce/ONNX 自动接入未实现（reduce_anyd 仅为任意 D 行 helper）；无 i8/u8 reduce |
| 验收：GEMM、Transpose、通用 Conv 各 1 类由生成器覆盖 | **MISSING** | GEMM 仅 1x1 conv（stock/convgen），Transpose 经 layout copy ops，通用 Conv 经 `xmnpu_convgen.py`（f16 生成器，属 P1 产物） | 三者均无 TileIR/代码生成后端覆盖；`p2-gen-capability.md` §4 明确 Gate M2 未达 |
| 验收：生成内核性能 ≥ 手写 70–80% | **PARTIAL** | 单 kernel 本地 0.82ms vs 手写 demo 0.91ms ≈ 0.90×；googlenet tileir 局部占比 1.08–1.57% | 无真机 A/B、无整模型性能矩阵、无 reduce/loop 性能数字 |
| 验收：工具链回归 26/26 保持 | **PASS** | QA 26/26（16:13 复跑，38.4s）；guard 157/157、preflight 47/47 | 新增测试需持续并入 QA 清单 |

Gate M2 结论：**未达**（逐点生成可用；Reduce 仅行内；GEMM/Transpose/通用 Conv 生成与 TMA-in-loop 未达；性能仅单 kernel 探针）。

### P3 图优化/内存/调度（Gate M3）

| 验收/任务项 | 状态 | 证据与数字 | 未达/差距 |
|---|---|---|---|
| 图级 pass（常量折叠、化简、算子分解/提升、量化传播、布局、子图切分/自动分段） | **PASS（子集）** | `tools/xmnpu_passes.py`（fold/simplify/identity/fuse/dce；`conv_affine` opt-in）；`xmnpu_p3_autosplit.py`（`compute_plan_segmentation`：节点>4096 或 arg-bytes>1,622,452 触发，按 3,000 节点/段；15 模型 10 个触发；1080p 62 段自动，无需手工 `--split-nodes`）；`notes/xmnpu-p3-passes.md`/`p3-autosplit.md`/`p3-fusion.md` | 量化传播未实现（int8 图不接 pass）；算子提升/分解有限；自动调优（tile/chunk 搜索小表）未见；`--opt` 默认关闭、`conv_affine` 默认关闭且仅 densenet121/emotion/mnist 可折 |
| 通用内存规划（liveness、arena/权重常驻/只读共享/zero 去重） | **PARTIAL** | `tools/xmnpu_memplan.py`（`plan_memory`、regions、`pack_in_buffers`）；默认 `--memplan` 15 模型 1.67×（6093.2→3651.4MB）；`--memplan-regions` 5.03×（→1210.8MB），opt-in、fail-closed；1080p `pack_in_buffers`：63,110 in→55 pools 1.841GB；guard/preflight 通过；本地 4 模型 bitwise 一致、regions 15/15 local bitwise；tests 36/36 | 默认 1.67× < 2× 目标；regions 未真机抽验、plan 文本 +12.8%；权重常驻/只读共享只到静态 buffer 层；IO 文件打包默认关闭；嵌套 subbuf/运行时强边需保守 pin |
| 融合与布局（逐点链、conv+逐点、量化-卷积融合） | **PARTIAL** | lowering 融合（Conv/GAP 等）；`conv_affine` 离线融合 densenet121 删 177 节点（BN/Mul/Add 59/59/59）、affine plan max_abs 0.028683 本地 fail=0、guard ok；TileBackend 局部替换逐点 | 无运行时 conv+逐点融合 kernel；量化-卷积融合未做；conv_affine 数值非逐位一致且 opt-in |
| 异步/流水/常驻 runner | **MISSING（仅 opt-in IO 工具）** | `tools/xmnpu_runner_batch.c`（`--batch FILE`，aarch64 179,896B 已构建）、`--pool-in-files`（1080 in_list/hex 63,110→55）、`--io-cache`（1080 446 unique/72.7MB，141.5×/23.68×）、`--pull-tar`（14 输出→1 tar）；`xmnpu_kgraph_runner.c` in-file 只读 top 前 N 字节；默认行为不变 | 未真机 A/B；`--batch` 未真机冒烟；**常驻 runner（跨帧保持进程/权重常驻）未实现**；异步 DMA/双缓冲未做 |
| 验收：通用模型库内存峰值下降 ≥2× | **PARTIAL** | 默认 1.67×；regions opt-in 5.03×（本地） | 需 regions 真机验证或默认规划再降；「内存峰值」口径为 plan top-level buffer 总字节，非真机 profile |
| 验收：FSR4 1080p 真机可运行 + 单帧/端到端目标 | **PASS（可运行）/ 时间目标见备注** | 1080p 真机 62 段、14/14 逐位、device 167.9s、inst 25.08s、launch 10.99s；960x544 88.9s；`p3_fsr4_1080p_device_3.json` | 无明示端到端目标值与对照基线；167.9s 为全链 14 pass 总 device 时间（含中间输出），不含输入上传/端到端 IO；无单帧 overhead 拆分 |
| 验收：无手工 `--split-nodes` 规避（或自动分段） | **PASS** | 自动分段 62 段（1080p）；960 12 段；15 模型 10 个自动触发；`notes/xmnpu-p3-autosplit.md` | 自动分段阈值/每段 3000 固定，无自适应最优分段 |

Gate M3 结论：**部分达成**：1080p 真机与自动分段、regions 内存 5.03× 已达成；
默认内存 1.67× 未达 2×、常驻 runner 未做、融合覆盖有限、IO/批处理未真机 A/B。

### P4 模型库验证、性能与交付（Gate M4）

| 验收/任务项 | 状态 | 证据与数字 | 未达/差距 |
|---|---|---|---|
| 1. ≥15 真实模型全部编译+真机+报告 | **PASS（真实 17/17 = 15 f16 + 2 int8）** | 15 f16 模型真机 PASS（§1.1；报告 `models/reports/m1_*.json`）；2 int8 整模型真机 PASS（diff=0，`e2e_evidence_20261223`）；模型目录 `notes/xmnpu-p4-model-catalog.md`；队列 `p4_device_20261222_100852.json`；18/18 真实模型下载校验 | 5 个合成非 CNN 走独立门禁（不计入 17）；tinyyolov3 控制流非目标；`m1_*_int8.json` 保留历史 dry_run/fail 快照，当前口径以 `e2e_summary`/tracked result JSON 为准（Round 92 校准） |
| 2. 性能基准（对手写/ORT CPU/GPU/xnnl，记录瓶颈与优化） | **PARTIAL** | `notes/xmnpu-p4-bench.md`（`models/reports/p4_bench.json`）：15 模型 compile/inst/launch/device 统计（如 efficientnet 单模型 all_steps 83.054s、graph_core 8,867.8ms；tinyyolov2 110.893s；mosaic 35.272s；candy 34.634s；mnist 0.71s）；FSR4 全链真机数字；**主机 ORT CPU 单线程 23 模型基线已补**（`models/reports/ort_cpu_baseline.json`，23/23 ok，2 量化 reference_golden_diff 仅诊断；`notes/xmnpu-ort-baseline.md`） | 已有 ORT CPU f32 基线但**不可与设备 f16 p4_bench 直接比**；仍无 ORT GPU、xnnl、手写/同精度设备基线对照表；无设备 A/B 分离 push/初始化开销；无 1080p 全链 baseline 对比；ORI/GPU 未测 |
| 3. 健壮性（随机组合、边界 shape、量化边界、错误诊断、超时/恢复） | **PARTIAL** | `tools/test_xmnpu_robustness.py` **40/40 PASS**（12-24；`p4_robustness.json`：25 定向负例 + 15 个固定种子 ONNX 变异 fuzz，fuzz 15/15；`--report`/`--segment-report`/`--out` compile_report 与自动分段 segmentation 写失败均 `E_REPORT`；错误/诊断 JSON 可选键无 null；独立复核 kc-guard3 PASS）；`test_xmnpu_compile.py` 30/30；边界/错误矩阵涵盖解析、opset、动态、未知 op、P1 缺口、SSA/shape、CLI、精度、bundle、报告、坏 plan/ELF；超时/健康检查脚本 `test_xmnpu_int8_slice.py` 等有 timeout/健康 before-after 逻辑 | 随机 fuzz 仅 ONNX 变异（analyze-only），无随机 plan/ELF 变异或运行期故障注入；编译失败时 `--report` 写失败仍 best-effort；量化边界仅 v480/原型层 |
| 4. 打包（CLI/API、README、notes、SDK 清理与版本快照、CI/真机冒烟） | **PARTIAL** | CLI/API 齐备（`xmnpu_compile.py` + `tools/xmnpu_*.py`）；notes 持续记录；本地 QA 26/26、设备冒烟脚本 `artifacts/xmnpu/qa/run_device_smoke.sh`（18 项）；`sdk/xmnpu/` 已同步至 Round 93（每轮增量同步，不再为 12-18 快照）；`README.md`、`notes/xmnpu-p4-final.md` 已有；CI `.github/workflows/xmnpu-local-ci.yml` 存在（self-contained 21 项） | 交付仍待 lead 最终签收与版本号/发布包冻结（非功能阻塞）；SDK 逐轮增量同步、非单一 P0–P4 快照；`sdk/xmnpu/` 约 299MB，体积控制仍待收口 |
| 验收：满足 §0 v1.0 验收 1–4；已知限制清单与复现命令完整 | **PARTIAL** | 验收 1 满足；2/3/4 见 §1；限制清单见 §3；复现命令见 §4 | 差距即 §1.2–§1.4 未达项 + §3 限制 |

Gate M4 结论：**项1 PASS（真实模型真机 17 = 15 f16 + 2 int8）；项2/3/4 PARTIAL**；交付文档/SDK 已同步至 Round 92，最终签收/发布冻结待 lead 收口（Round 92 校准）。

---

## 3. 已知限制清单（附复现）

### 3.1 ISA 缺口与静态守卫（`notes/xmnpu-isa-gaps.md` 18 项；guard 157/157）
- 控制流未解：d44/d4c/d54 目标/偏移编码、fall-off/无 EXIT/不可达/无界循环守卫仅 policy；
  未验证 `ISA_CTRL_UNVERIFIED`（d44 b4=04、d4c b4=06、d54/02）；CFG 安全约束
  `CFG_FALLOFF/CFG_BRANCH_OOB/CFG_SELF_LOOP`；间接跳转未发现，未知 op `ISA_UNKNOWN_OP`。
- 未验证 ISA 家族：d00 标量、512、524/602、600 f32 SUB、f16 SUB、mode=2、d60 细节
  → `ISA_MODE_UNVERIFIED` / `ISA_SYNC_UNVERIFIED` / `ISA_VMEM_UNVERIFIED`（仅 0x30/u8、
  0x50/f16、0x00/f32 有实测）。
- 多 block（interleave/traversal/subgrid/gridid）部分仅 policy；Scatter 未实现（仅
  reduction=0 rank2 探测记录）；异步 DMA/流水未做；无 E4M3FN 硬件类型（fp8 软件解码）。
- 规模上限：单次 instantiate >7081 节点或 >1,622,452 arg-bytes 失败（7082 节点/1,622,560 FAIL；
  8000 节点单 buf OK、多 buf 6000 崩）；`--no-inspect` 可跳过 inspect 但需分段；
  自动分段把段控制在 3000 节点/≤1,400,000 arg-bytes。
- 白名单机制：guard 以哈希+原因登记 ELF/plan 基线（快照 226 ELF/102 plan；含
  `convSplitHW.elf` 别名）；新产物必须入册，strict 下 ERROR；`--allow-waiver` 仅放宽已登记
  policy finding（如 stock conv 的 `ISA_SYNC/CTRL`）；不可豁免 provenance mismatch 仍 hard error。
- 复现：`tools/mlvenv/bin/python tools/test_xmnpu_guard.py`、`tools/mlvenv/bin/python tools/test_xmnpu_preflight.py`；
  单个 ELF/plan：`tools/mlvenv/bin/python tools/xmnpu_guard.py elf <elf> --summary`（或 `guard plan`）。

### 3.2 TMA 对齐、u16 行跨度与 row-buffer 别名
- TMA 描述符格式/维度/象限约束由 guard 检查（`PLAN_TMA_ZERO_DIM` 等硬错误；P3 维度与字节
  需按 ELF 合同；旧 v2a P3=[512,1,1,1] 与 unary stock 的 512 行加载语义不符，已改为
  [512,count,1,1]，但真机仍 FAIL，见 §3.6）。
- reduce_anyd（行带化后 8/8 真机 PASS）的 TMA u16 行跨度：`R==1` 且 `D≤262,144` 走 single-row；`R>1` 需
  `stride_a≤65535`（连续 `D≤65535`/`C≤128`）；否则 `E_STRIDE_U16` 拒绝（`MAX_ROWS=65535`）。
- row-fallback 行 subbuf/p 别名：subbuf 别名 `off=r*W*ea`、p 别名 `off=r*kW*4`，TMA 基址/长度
  对齐未做编译期强制（实测 kW=2 时 p 别名 off=8/16/24B 非 16B 对齐，测试宽度 256/128 才对齐；
  device 侧未覆盖非对齐情形）。**建议**：生成器/guard 增加 16B 对齐编译期检查或明确限制。
- `copy2d` 尾部对齐：tail 目标偏移 `w_last*ea % 16 != 0` 时 reduce_anyd 拒绝 `E_ALIGN`
  （如 D=1005 f32/f16 测试案例；仅 `check_tail_align=False` 供测试）。
- 复现：`tools/mlvenv/bin/python tools/test_xmnpu_tileir_rowfallback.py`；`tools/mlvenv/bin/python tools/test_xmnpu_reduce_anyd.py --local-only`。

### 3.3 stock `convSplitHW` 几何限制（`notes/xmnpu-conv-geometry.md`）
- stock conv 模板仅支持 `KH==KW`、stride=1、dilation=1、group=1、对称 pad、f16 或 i8（i8
  per-channel/OC 约束）、`OC≤511` 且 f16 `OC∈{1,2,4,8} 或 OC%16==0`、`512%OC==0` 等；
  非方核（KH!=KW）、dilation>1、group>1、stride>1、ConvTranspose 不走 stock 单核。
- 几何 bug：方核 K≥1 且 `OW%16!=0` 时 stock convSplitHW 尾块错（K=1 也中招，resnet18_v2
  stage2_conv2）；修复：`xmnpu_lowering._conv_width_pad_delta` 与 `xmnpu_convgen` 统一
  对所有方核（K≥1）右 pad 到 16 再 slice；非方核仍不支持（`E_*`）。
- P1 通用路径的 stride>1/dilation/group/dwconv 经 `xmnpu_convgen.py` 展开为稠密 f16 conv +
  copy2d 下采样（stride/dilation 下 MAC 乘 sh×sw / 展开），**不是**高效专用内核；大模型代价高。
- i8 仅 stock QLinearConv 等旧路径；v480 使用的 `exactconv_int8.elf` 是固定规格 builder
  产物（不是通用 int8 conv 生成器）。
- 复现：`tools/mlvenv/bin/python tools/xmnpu_conv_ops.py --check-tpl`（17/17）；
  `tools/mlvenv/bin/python tools/test_xmnpu_conv_guard.py`。

### 3.4 f16 累加容差与数值边界（`models/reports/m1_mobilenetv2.json`）
- M1 默认门限 `atol=0.02, rtol=0.02`；mobilenetv2 因 ~100 节点深 + conv 写 f16 再 tile_add_f16
  二次舍入，噪声底 ~0.04，lead 裁定 `atol=0.05`（ORT f16-storage 仿真 max_abs=0.0365，非 lowering
  bug；报告中保留逐 op ULP 统计）。candy/mosaic 为 `atol=0.6`。`--strict-ulp`（ULP≤2 于 |ref|≥1e-3）
  不是默认门；`max_ulp` 受近零/次正规 f16 影响大，仅诊断。**因此「f16 ≤1–2 ULP」不是全模型统一保证；
  实际是 atol/rtol 门 + 逐模型容差裁定。**
- 其他数值约定：f16/f32/i8/u8/fp8 量化参考与累加顺序在 `notes/xmnpu-*.md` 各内核/精度节声明；
  ORT 1.32 CPU 对 QLinearConv/QLinearAdd 存在 int16 饱和/舍入差异（见 §3.5），golden 不以 ORT 量为准。
- 复现：`tools/mlvenv/bin/python tools/xmnpu_e2e_model.py --models mobilenetv2 --local-only --no-report`；
  全报告见 `models/reports/m1_*.json`。

### 3.5 int8（P1-d）：仅 v480 垂直切片真机；其余未落地（`notes/xmnpu-int8-lowering.md`、`notes/xmnpu-int8-p1d-design.md`）
- 架构：Exact-First 语义 = `xmnpu_onnx_int8.interpret_ir`（f64/ReferenceEvaluator 语义）为
  golden；QConv/QLinearAdd/QGAP/QDQ 等以 f64 参考公式（int32 累加后乘 ratio_f32，`rint` RNE + clip）
  定义；QAdd/QGAP 为 com.microsoft 域，ReferenceEvaluator 未实现，自定义参考为准。
- 已落地：语义 lowering（`xmnpu_onnx_int8.py`）+ numpy interpret（`test_xmnpu_onnx_int8.py` 2/2，
  mobile 69 nodes / shuffle 189 nodes bitwise 0/1000）；`compile_model` GC hook 对 int8 节点抛
  `E_INT8_COMPILE_NOTIMPL`（不产假 plan），e2e dry-run/local-only 得明确 blocker；
  QLinearAdd DD 离线穷举（786,432 对）0 mismatch、naive f32 中间 6 mismatch；QGAP 离线 0/49,936×4；
  v480 垂直切片：`xmnpu_conv2d` → merge(int8→u8) → DD(u8 requant) 真机单次 PASS（§1.2）。
- DD tie 边界：DD 使用 two_prod/two_sum + 2 项倒数 + magic RNE 的指令级实现；穷举覆盖 786,432
  对 QAdd 输入 0 mismatch；但通用任意 scale/zp/通道数/边界组合未穷举到底，固定 v480 输入/权重
  通过；golden 的 f64→f32 表示差异在个别 half-way 边界可差 1 级（notes 记录 2/401,408 元素），
  以 ReferenceEvaluator f32 scale 为准。
- 未落地：整模型 int8 compile 路径（QAdd/QGAP/QDQ/Shuffle/QMM；mobile 约 57 节点/zero-init 39、
  replicated 常量 7.0MB vs broadcast 180KB）、per-channel 通用化、i8/u8 通用 ONNX 量化图、
  设备 qconv 通用核、TMA broadcast 验证；两条 int8 模型报告当前为 `dry_run fail/blocked
  E_INT8_COMPILE_NOTIMPL`（lead 裁决 (a)：语义本地 PASS，e2e 预期 blocked，P1-d 二阶段）。
- 非 QConv 离线调研（task-89 ①，2026-12-22 16:50，`tools/xmnpu_int8_survey.py` +
  `tools/test_xmnpu_int8_survey.py` 8/8 PASS，`notes/xmnpu-int8-lowering.md` §11）：
  - QGAP（mobile v_464，[1,1280,1,1] u8）：f64 参考 0 mismatch；S 轴 12,496 穷举 DD 配方 0
    mismatch（f32 配方该参数下也 0，但约一半容差情形未覆盖）；单 hand kernel + 3 trim copy2d =
    4 节点；常量 rep 24,576B / bcast 8,192B（TMA P1 pitch=0 待真机）。
  - QDQ：quant 19 节点/1,120,576 元素，naive 倒数 raw 189,246 但 rint 后 0、DD raw/rint 0
    → 推荐 DD 除法（kernel 35 节点）；dequant 36 节点/933,392 元素 ref 0，但融合 f32 配方
    1,761 mismatch → **dequant 不可融合**，逐位 (x-zp)*scale 两 op（现有 elem_affine 共 72 op）。
  - QMM：mobile K1280/OC1000 per-OC ws、shuffle K1024/OC1000 scalar ws；ref/exact64/golden 0；
    6 个 OC 块方案（OC512/c16/R1、256/c32/R2、128/c64/R4、64/c128/R8、32/c256/R16、8/c128/R64）
    满足 EO 约束；权重 1.28MB/1.024MB。**merge 计数修正（17:03）**：`Int8MergeS32Kernel` 为
    `s32=s32_rne(f32(A))+s32(B)`，QMM 无 bias、首块需 `p0 + zero_s32` 再 merge，故每 OC 块
    merge 数=nk（非 nk-1）；修正后节点 mobile **672**（165+330+165+6+6）/ shuffle **540**
    （132+264+132+6+6），此前 666/534 作废；缺 merge/dd/quant hand kernel 的 guard/provenance。
  - QMM 最小切片原型（离线，17:03，`tools/xmnpu_int8_qmm.py` + `tools/test_xmnpu_int8_qmm.py`
    5/5 PASS，notes §11.8）：仅用既有 `exactconv_int8.elf`+`int8_kernels.elf` 为两模型最终
    QLinearMatMul 构造完整 plan 文本+输入并指令级模拟：mobile 336 节点（exact 165+merge 165+dd 6）、
    plan 673 bufs/337 input files/335 edges/1,345 行、输入 1,415,936B、输出 1000B sha
    `eb617ca1ff1e435f2e2870d36e5e8300fe343481427a1b1adb00c64004a99265` == golden；shuffle 270
    节点（132+132+6）、541 bufs/271 files/269 edges/1,081 行、输入 1,135,616B、输出 sha
    `e0eb13850967f80f2e0610325ad6bf14d690a7d2bc2be2a665043d36a46798d7` == golden；
    gold_bad/exact64_bad/sim_total_bad/sim_dd_bad 全 0；**A/B/r32 预固化为 input 文件**（尚未含
    A zero/copy 与 trim copy2d；全网络 QMM 672/540 节点已含这两类）。
  - Shuffle 布局：实际 **13 块**（B58/28×28×3、B116/14×14×7、B232/7×7×3；此前 16 块估计有误）；
    copy2d 配方 2B+4 节点/块、共 **3,416** 节点，对 reshape2 f32 物理缓冲 0 mismatch
    （split 输出取自 quant 后 `*_quantized`，比较须用 quant 前 reshape2 缓冲）。
  - ReduceMean（shuffle v_611，[1,1024,7,7]，axes[2,3]）：np.mean/顺序 f32 和再 `/49` 0
    mismatch；`*(1/49)` 64 mismatch、f64 累加 114 mismatch；现有 op 路线 147 节点（98 copy2d +
    48 add + 1 div）或 hand kernel。
  - MaxPool u8（shuffle v_342，3x3 pad1 s2，24ch 112→56）：零 padding 配方 0 mismatch/75,264
    元素；CAS gather(9)+max(8)=17 节点或 1 hand kernel；pad 路线 690 节点不可取。
  - QGAP 最小切片原型（离线，17:43，`tools/xmnpu_int8_qgap.py` + `tools/test_xmnpu_int8_qgap.py`
    5/5 PASS，notes §12.1）：4 节点 exactconv（A=[x‖xzp]，B=±1，Ck=98，OC=8，R=64，20 blocks）→
    merge→dd requant→trim copy2d（1280 rows）；输出 sha `454a9f21…` == golden。kc-ir 独立穷举
    该节点全部 S∈[0,12495]：折叠 `r32=f32(xs/(N*ys))` 配方 0 mismatch（最近半整数距 2.18e-5），
    即当前参数下对任意 u8 输入精确；但**泛化到其它 N/xzp/scale 无保证**，需参数检查/穷举
    检查或完整 DD 配方；
  - QDQ 最小切片原型（离线，17:43，`tools/xmnpu_int8_qdq.py` + `tools/test_xmnpu_int8_qdq.py`
    6/6 PASS，notes §12）：19 quant + 36 dequant 全量对 golden **0 mismatch**（quant 1,120,576
    元素、dequant 933,392 元素）；quant=elem_affine(ih/il,zp,clamp[0,255])+quant_u8（每节点 2 core
    node），dequant=dense_u8_f32 +（zp≠0 时 elem_affine(-zp)）+ elem_affine(scale)（2~3 core node，
    融合单步不可行）；聚合 112 core nodes/168 bufs/55 input files（5.4MB）。动态 Elem ELF
    `elem_f672a4ca.elf`（41 configs，68,264B，sha256 `a841517c…`，`KE.build_elf_bytes` 生成；
    guard `elem_builder_provenance` 实测 ok=True）无需逐文件 SHA pin，但生产化需把 configs 接进
    `compiled["elem_configs"]/elem_elf` 或预置 bundle；生产化另需 trim copy2d +63 节点。
    **风险与 lead 裁决（17:58）**：quant 的 2 项倒数乘仅对实际 golden 输入 bitwise 0；kc-ir 在真实
    scale 上找到输出可观测反例（shuffle `v_409_quantized` x=`0.035825423896312714`：golden f32
    除法→2、原型→1；mobile `v_input_quantized` x=`-0.5131072998046875`：golden 87、原型 86）。
    **lead 已裁定生产口径采用 (b) 严格 DD 除法**；严格 DD quant 后置内核已离线实现（见下条），
    但尚未真机/guard 登记/生产接线；当前 (a) 近似仅离线原型，**不得计入验收 PASS**（见 notes
    §12.3 与 `notes/xmnpu-int8-p1d-status.md`）。
  - 严格 DD quant 后置内核（离线，2026-12-22 18:20，`tools/xmnpu_int8_quant_dd.py` +
    `tools/test_xmnpu_int8_quant_dd.py` 全 PASS，notes §12.4 / status §2.7）：独立 ELF
    `int8_quant_dd.elf`（module `int8_quant_dd.mida`、kernel `Int8QuantDdU8Kernel`，290 words，
    3,776 B，sha256 `35ad9ba5e9e0eb0cdef65abdf7e92e1b1ae4db64b2d3f6bac4d5bb0622fc9073`；
    固定仓库工件 `artifacts/xmnpu/kernels/int8_quant_dd.elf`，切片固定
    `artifacts/xmnpu/int8/quant_dd_slice/{mobile,shuffle}/plan.xkg`，sha256 `59ba1761…`/
    `c4c83c7e…` + `manifest.json`），
    ABI 512-lane dense：A=x f32、B=zp replicated 常量 f32、C=u8，inline slot6/7=ih/il bits；
    语义 `rint(f32(x/scale)) + zp` 再 clip[0,255]。离线验证：19 quant 节点 1,120,576 元素
    **0 mismatch**；near-half ±256 ulp + 随机 19 scales 共 7,662,000 元素 0 mismatch；精确
    tie 全对；两真实反例均修正（shuffle→2、mobile→87）；kc-ir 已独立复跑测试、ELF SHA、
    `build_slice` 两切片（mobile n=150,528/294 blocks，golden sha `51c86f9b…`；shuffle
    n=90,944/178 blocks，sha `26a16286…`）均 0 mismatch，`x_in.bin`/`y_gold.bin` 与现算一致。
    **状态：后置/可选，lead 17:45 决定不进本轮交付；尚未真机、未 guard 登记（kc-guard2
    确认本轮后置不登记，待立项任务走固定文件名+精确 SHA+builder provenance；standalone
    strict 只报既有 policy 类别 `d4c/06` 控制形式与 stock suffix `d60` sync 变体）、未生产
    接线；因此 QDQ quant 仍“未真机验证、不计验收 PASS”**。限制：仅离线验证，未覆盖
    NaN/Inf 等非有限输入语义；zp 为 replicated TMA（broadcast 未启用）；kc-ir 复核注：
    内核 docstring 的“~106 bit”精度表述应改为约 48-bit DD（2 项 f32 倒数 + two_prod/two_sum），
    严格正确舍入属经验验证（真实/定向/随机输入）而非形式证明。
  - 朴素合计 **4,903 节点**（修正后：QMM 1,212 = 672+540，Shuffle copy2d 3,416 占 69.7%）；
    所有 TMA 广播常量（P1 pitch=0）未真机；
    QGAP/DD quant/merge/dd requant 需新原语 guard/provenance + lead 窗口；**均未修改生产 GC/语义
    前端、未触设备**，不改变「整模型 int8 未落地」结论。
- 复现：`tools/mlvenv/bin/python tools/test_xmnpu_onnx_int8.py`；
  `tools/mlvenv/bin/python tools/test_xmnpu_int8_device.py`（12 tests）；
  `tools/mlvenv/bin/python tools/test_xmnpu_int8_qadd.py`（6 tests）；
  `tools/mlvenv/bin/python tools/test_xmnpu_int8_survey.py`（8 tests）；
  `tools/mlvenv/bin/python tools/test_xmnpu_int8_qmm.py`（5 tests）；
  `tools/mlvenv/bin/python tools/test_xmnpu_int8_qgap.py`（5 tests）；
  `tools/mlvenv/bin/python tools/test_xmnpu_int8_qdq.py`（6 tests）；
  `tools/mlvenv/bin/python tools/test_xmnpu_int8_quant_dd.py`（quant_dd 离线，全 PASS）。

### 3.6 TMA-in-loop / v2a TMA loop 失败（`notes/xmnpu-p2-tmaloop-v2.md`、`notes/xmnpu-p2-tmaloop.md`、`notes/xmnpu-p2-gen-capability.md`）
- P-L2a `tma_loop_v1`（candidate plan `3cc7c0dd…`）真机 FAIL：rc=0、StreamSync=0、1.241ms，
  但输出 c 全零（应 `26df46c0…`），健康正常无重启；kc-asm 12:16 报，guard/生成器已设为
  `TMA_LOOP_VERIFIED=False`、`supports()=False`/compile/emit fail-closed（默认
  `E_TMA_LOOP_UNVERIFIED`）。
- task-93 `tma_loop_v2a`：修复 P3=[512,count,1,1] 后重新入册（plan sha `cbfbe116…`、ELF
  `3c46ba06…`、P3 `[512,count,1,1]`），15:53 真机仍 FAIL（c.bin 4096B 全零，sha ad7facb2…，
  expected 26df46c0…；无重启）；旧 plan `3cc7c0dd…` 撤回（`PLAN_WITHDRAWN`）。**禁止再用
  tma_loop_v1/v2a 作多行/循环示例**；alu_loop_v1（count 1..8，无 TMA）真机 PASS，可作对照。
- 现有可用循环替代：kc-elem row-split 外部节点方案（GC `row_fallback`，`--row_fallback`）与
  显式分段；无 GC 级 loop lowering。
- 复现（离线，不触设备）：`tools/mlvenv/bin/python tools/test_xmnpu_p2_tmaloop.py`；
  `tools/mlvenv/bin/python tools/test_xmnpu_p2_tmaloop_v2.py`；真机脚本须 lead 窗口+确认参数。

### 3.7 guard provenance 白名单机制（`notes/xmnpu-guard.md` §9.26–§9.39）
- 新 ELF 必须有 builder provenance（动态生成的 `elem_*`/`tile_<12hex>`/`piece_*` 等）或固定
  哈希入册（stock/手写模板）；provenance 校验包括 module_name、kernel 名、text 大小、重建字节
  逐字节相等；失败 hard/non-waivable（如 `ELF_EXACTCONV_PROVENANCE_MISMATCH`、
  `ELF_INT8_KERNELS_PROVENANCE_MISMATCH`）。
- `int8_kernels.elf`（5768B、`1e69227d…`）仅登记 `Int8MergeS32Kernel`+`Int8DdRequantU8Kernel`
  固定的两内核组合，重建要求 module_name=`int8_kernels.mida`；不是通用后端。`exactconv_int8.elf`
  （325,192B、`bf2b1691…`）为 37 specs 固定 builder 产物（module_name=`exactconv_int8_kernel.mida`）；
  `exactconv.elf` 单 spec canonical 为 c5b974ef…，单独跑须保持 builder module_name 一致。
- guard 允许 `--allow-waiver` 将已登记 policy 类 finding 降级（如 ISA_SYNC/CTRL 未验证）；
  `--no-waiver` 严格失败；新 HW 指令/新 ELF 必须走 lead/guard2 入册流程。
- 复现：`tools/mlvenv/bin/python tools/xmnpu_guard.py elf artifacts/xmnpu/kernels/int8_kernels.elf --summary`；
  `tools/mlvenv/bin/python tools/xmnpu_guard.py elf artifacts/xmnpu/kernels/exactconv_int8.elf --summary`；
  `tools/mlvenv/bin/python tools/test_xmnpu_guard.py`（157/157）。

### 3.8 设备约束（AGENTS.md §2–§3，所有真机复现必须遵守）
- 目标设备：小米平板 9 Pro Max（M367FC/yingtian），adb `192.168.233.158:5555`（USB 应急路径
  见 AGENTS.md）；只有 KernelSU 等软件 root，bootloader 未解锁；**重启即丢 root**；只允许写
  `/data/local/tmp/fsr4_npu` 与 `/tmp`；不写/不 remount 系统分区、不改系统属性/SELinux/系统库；
  不刷机/不解锁 BL。
- 同一时间仅一个设备任务，持 `.devlock`（flock）；所有命令 timeout；先本地/interpret/guard/
  preflight 通过再上机最小用例；异常立即停止并离线分析；不批量试错；`su -c` 最小化且有证据。
- v480 真机证据：runbook 记录 pre/post 健康检查（uid=0、boot_id 不变、uptime 增量正常）；
  v2a 失败后已停设备任务、无重启。后续真机窗口需 lead 批准；本文件未执行任何设备命令。
- 复现：`bash artifacts/xmnpu/qa/run_device_smoke.sh`（自动持锁 18 项；需窗口）；单模型
  `tools/mlvenv/bin/python tools/xmnpu_e2e_model.py --models <id>`（默认设备模式，需窗口）。

### 3.9 其他已知缺口/说明
- 健壮性小缺口（12-24 复核后）：`--report`/`--segment-report`/`<out_dir>/compile_report.json`
  与自动分段 `<out_dir>/segmentation.json` 写失败均已报 `E_REPORT`（F1 已修），错误/诊断 JSON
  的可选 `node/op/hint` 已省略；仍余编译失败时 `--report` 写失败 best-effort、未知异常默认
  `E_INTERNAL` 无细分、无随机 plan/ELF 变异与运行期故障注入。
- TileIR 限制：仅 `loops_mode="expand"`、拒绝 `alu_kernel`；二元右操作数须 leaf、左倾链；
  rows/width ≤65535；宽行 >512 多 tile；`tile_exp` 为 14 节点多项式链（finite 输入与 old 一致，
  ±0/Inf/NaN 语义差异记录在案）；无循环指令；TileIR `TileBackend` 未接所有 lowering ops。
- 输出比较器：1080p FSR4 要求 `len(output) in {declared(ref.nbytes), ref.nbytes+4096}` 且
  +4096 尾全零；旧 strict 比较器与 +4096 输出不兼容已修。
- 模型库：`tinyyolov3` 因 Loop/NMS 为 v1 非目标；int8 两模型非真机；ONNX 源均 Model Zoo，
  opset 升到 13，来源/许可见 `models/sources.json`；大权重不入 git。
- SDK/文档：`sdk/xmnpu/` 快照仍为 2026-12-18（未含 P0–P4 新工具/notes/报告），最终 README/
  final report 待 lead 整合；CI 未见配置（本地脚本 QA 26/26 与真机冒烟脚本可作 CI 基础）。
- 非目标（v1.0 外）：训练/反向、任意动态 shape、自动并行多 NPU、复杂控制流、4K 实时性能。
- 版本/基线注意：guard/preflight 测试在 16:04 曾因 guard2 并发改文件出现短暂 5 项失败，
  16:12–16:13 复跑全绿（guard 157/157、preflight 47/47、QA 26/26）；最终交付前建议再复跑一次。

---

## 4. 复现命令速查（全部本地默认；真机命令需 lead 窗口+持锁）

```bash
cd "/vol1/1000/DeepSeek 工作区/小米Pad项目"
PY=tools/mlvenv/bin/python

# 基线
$PY artifacts/xmnpu/qa/run_local_tests.py                 # 26/26 PASS, ~38s
$PY tools/test_xmnpu_guard.py                             # 157/157 PASS
$PY tools/test_xmnpu_preflight.py                         # 47/47 PASS
$PY tools/test_xmnpu_ir.py                                # 34/34 PASS
$PY tools/test_xmnpu_compile.py                           # 28/28 PASS
$PY tools/test_xmnpu_onnx_int8.py                         # 2/2 PASS
$PY tools/test_xmnpu_int8_device.py                       # 12 tests OK (offline)
$PY tools/test_xmnpu_int8_qadd.py                         # 6 tests OK (offline)
$PY tools/test_xmnpu_int8_survey.py                       # 8 tests OK (offline, task-89 ①)
$PY tools/test_xmnpu_int8_qmm.py                          # 5 tests OK (offline, QMM 最小切片)
$PY tools/test_xmnpu_robustness.py                        # 23/23 PASS
$PY tools/xmnpu_conv_ops.py --check-tpl                   # 17/17

# 模型/IR/e2e（本地）
$PY tools/xmnpu_model_lib.py --list --summary
$PY tools/xmnpu_model_lib.py --verify-golden
$PY tools/xmnpu_e2e_model.py --models mobilenetv2 --local-only --no-report
$PY tools/xmnpu_e2e_model.py --models all --dry-run --no-report
$PY tools/xmnpu_compile.py models/prepared/mnist.onnx --precision f16 --out /tmp/xmnpu_mnist
$PY tools/xmnpu_compile.py --help

# 内存/优化/分段（本地）
$PY tools/test_xmnpu_memplan.py                           # 36/36
$PY tools/test_xmnpu_p3_compare.py                        # 16/16
$PY tools/test_xmnpu_passes.py                            # 24/24
$PY tools/test_xmnpu_p3_autosplit.py                      # 16/16（P3 自动分段）
$PY tools/test_xmnpu_tilegen.py                           # TileIR/tilegen 生成器
$PY tools/test_xmnpu_tileir_rowfallback.py                # 15/15

# 真机（仅窗口/持锁；示例）
bash artifacts/xmnpu/qa/run_device_smoke.sh               # 18 项冒烟（脚本自动持锁）
$PY tools/xmnpu_e2e_model.py --models mobilenetv2         # 单模型真机
$PY tools/test_xmnpu_int8_slice.py --device               # v480 单次（已 PASS，复跑需窗口）
```

说明：本文件在 16:22–16:53 复跑并确认了 QA/guard/preflight/IR/compile/onnx_int8/int8_device/
int8_qadd/int8_survey 与 mnist 编译示例；robustness 及其余本地测试数量取自对应 notes/报告，
未在本次全部重跑；未重跑任何设备用例。

---

## 5. 最终 README / final report 要点草案（约 80 行，供 lead 整合）

**标题：xmnpu 通用 AI 编译器 v1.0（玄戒 O3 / yingtian）**

**文档定位**：面向「能不能交付、覆盖到哪、怎么复现」的 release README 主文；验收数字与限制的
唯一权威来源是 `notes/xmnpu-v1-acceptance.md`（含证据索引与未达项），二者同步更新。

1. **是什么**：把 ONNX（opset 13–17 子集、静态 shape）编译为 `.mida` plan/ELF，经真机 runner 在
   小米平板 9 Pro Max NPU 执行；CLI `tools/xmnpu_compile.py` + Python API `compile_model(...)`；
   支持 f32/f16/i8/u8/fp8 精度（图级覆盖以 f16/特定 i8/FP8 链为界）。
2. **硬约束**：KernelSU 软件 root、bootloader 锁、不写系统分区、重启丢 root；真机必须持锁
   `.devlock`、timeout、先本地验证；只写 `/data/local/tmp/fsr4_npu` 与 `/tmp`。
3. **主结果（可直接放 release notes）**：
   - **15/15 真实模型真机 PASS**（分类/检测/超分/风格迁移/MLP；M1 5/5 扩展至 15），
     f16，`fail_count=0`；容差默认 `atol=0.02/rtol=0.02`，mobilenetv2 声明 `atol=0.05`（f16 深图
     累加噪声底）、candy/mosaic `atol=0.6`；报告 `models/reports/m1_*.json`。
   - **FSR4 4.0.2 全链**：1080p 真机 14/14 pass 逐位 0 mismatch（62 段自动分段、167.9s；
     plan `c1d51098…`）；960x544 14/14、88.9s；64x40/320x240/480x360/640x480 历史真机/本地记录齐。
   - **内存规划**：默认 `--memplan` 顶层 buffer 6,093.2→3,651.4MB（1.67×）；opt-in
     `--memplan-regions` →1,210.8MB（5.03×，15/15 本地逐位一致）；1080p pack-in：in 63,110→55 pools。
   - **int8**：语义 lowering + golden 逐位本地 PASS（两模型 0/1000）；**v480 垂直切片真机单次 PASS**
     （rc=0、StreamSync=0、输出 200,704B 逐位 0 diff、boot_id 不变）；整模型 int8 后续版本。
   - **P2/P3 基础设施**：IR v2 + importer v2（75 ops）、TileIR/TileBackend（`--tile-backend tileir`）
     与 alu_loop_v1 生成、自动分段（1080p 62 段）、conv_affine opt-in、guard provenance 体系
     （guard 157/157、preflight 47/47、QA 26/26、robustness 23/23）。
4. **v1.0 支持面一句话**：
   - 模型：`models/prepared/` 18 个（Model Zoo 来源，opset 13）；15 个 f16 真机 PASS，
     2 个 int8 仅语义本地（整模型 compile blocked），1 个控制流模型非目标；
   - 算子/形状：Conv/DWConv/1x1-MatMul/GAP/逐点广播/Reduce（行内 + 任意 D 行 helper reduce_anyd 真机 8/8；非任意轴）/Softmax（rank4 通道轴主机 lowering，未真机）/
     LRN/InstanceNorm/BN/Transpose/Concat/Pad/Split/Slice/Gather（K≤64；12-24 前端 K>64 分段并完成冻结 K=70 f16 单窗真机 PASS，其余 K>64 未真机）/Resize（nearest）；
   - 精度：f16 主路径、f32 量化语义路径、int8 v480 垂直切片（exactconv_int8 + merge + DD）、
     FP8 FSR4 专用链（通用 ONNX fp8 图不在 v1.0 承诺内）；
   - 不承诺：通用 GEMM/MatMul、ConvTranspose、Scatter、任意轴 Reduce、通用 i8 量化图、
     控制流、动态 shape、多 NPU、4K 实时。
5. **快速开始**：
   ```bash
   PY=tools/mlvenv/bin/python
   $PY artifacts/xmnpu/qa/run_local_tests.py              # 26/26 本地基线
   $PY tools/xmnpu_e2e_model.py --models mobilenetv2 --local-only --no-report
   $PY tools/xmnpu_compile.py models/prepared/mnist.onnx --precision f16 --out /tmp/xmnpu_out
   # 真机（持锁/窗口）：e2e_model.py --models mobilenetv2 或 run_device_smoke.sh
   ```
6. **架构一句话**：ONNX → IR v2（SSA/shape/dtype/attrs/const + E_* 诊断）→ P3 passes（可选）→
   lowering（P1 f16 NHWC / int8 语义分支）→ plan/ELF（stock/exactconv/tileir/tilegen/row_fallback）→
   guard/preflight → runner（持锁/健康检查/分段/IO）；P3 memplan/regions 与 IO 优化为 opt-in。
7. **验收对照**：见 `notes/xmnpu-v1-acceptance.md` §1–§2：
   - 验收 1 PASS（15/15）；验收 2 PARTIAL（浮点主路径与 FSR4 量化 PASS，通用 int8/全 ULP 未达）；
   - 验收 3 PARTIAL（1080p 可跑、内存 regions 5.03×；默认 1.67×、常驻 runner、ORT/手写基线缺失）；
   - 验收 4 PARTIAL（ONNX-only 15 模型、诊断 23/23；P1 通用 GEMM/ConvTranspose/Scatter 等未落地）。
8. **已知限制（必须随 release 发布）**：
   - ISA：18 项未验证/仅 policy（控制流 d44/d4c/d54、d00 标量、mode=2、d60 同步、VMEM 变体、
     异步 DMA、多 block 等）；新 ELF 必须过 guard provenance/白名单；
   - 搬运/循环：TMA u16 行跨度（`E_STRIDE_U16`）与 16B 对齐限制；row-fallback 行 subbuf/p
     别名未强制 16B 对齐；**`tma_loop_v1`/`tma_loop_v2a` 真机 FAIL 已 fail-closed，禁止作
     多行/循环示例**；alu_loop_v1 仅计数 1..8；
   - 卷积几何：stock convSplitHW 仅方核/stride=1/dilation=1/group=1/对称 pad/f16 或 i8；
     `OW%16!=0` 统一右 pad 到 16（K=1 修复）；非方核/ConvTranspose/高效 stride>1 未达；
   - 数值：f16 按模型 atol/rtol 裁定而非统一 1–2 ULP；mobilenetv2 `atol=0.05`、candy/mosaic
     `atol=0.6`；int8 仅 v480（DD tie 边界、整模型 QAdd/QGAP/QDQ/Shuffle/QMM 未落地）；
   - 通用性/诊断：未知 op/动态 shape/控制流清晰 `E_*` 拒绝；少量诊断缺口（report 目录报
     E_INTERNAL、部分 JSON 字段 null）；未做随机 fuzz/故障注入；
   - 设备红线：KernelSU 软件 root、bootloader 锁、不写系统分区、重启丢 root；真机持锁
     `.devlock` + timeout + 先本地验证；只写 `/data/local/tmp/fsr4_npu` 与 `/tmp`。
9. **非目标**：训练、任意动态 shape、自动多 NPU、复杂控制流、4K 实时。
10. **复现/证据索引**：`notes/xmnpu-v1-acceptance.md` §4；`notes/xmnpu-p4-model-catalog.md`、
   `notes/xmnpu-p3-memory.md`、`notes/xmnpu-fsr402-full-chain.md`、`notes/xmnpu-int8-lowering.md`、
   `notes/xmnpu-p2-gen-capability.md`、`notes/xmnpu-guard.md`、`notes/xmnpu-isa-gaps.md`；
   报告目录 `models/reports/`；本地 QA `artifacts/xmnpu/qa/`。
11. **交付待办（lead 收口）**：
    - 同步 `sdk/xmnpu/`（P0–P4 工具/notes/报告；当前为 2026-12-18 快照）；
    - 合并本草案到 README/docs/final-report；README 发布前复跑一次 guard/preflight/QA；
    - 真机新窗口需 lead 批准（regions 真机抽验、IO 优化 A/B、int8 下一步以 lead 排期为准）。

## Round 53（2026-12-25）：P1 int8 per-tensor QDQ 严格 DD 生产切换（主机/离线）

- 集成 `free-beam/int8-quantdd-prod`（`e8bad25` + `aa8bebb`）到 `free-beam/integrate-int8`（基线 `1ce40c8`）。
- 生产路径 `lower_native_qdq` quant 分支默认切到严格 DD 内核 `int8_quant_dd.elf`（u8）；保留近似路径开关。
- 测试：int8_quant_dd PASS（19 节点/1,120,576 元素 0 mismatch）、int8_qdq 6/6、int8_graph_compile 14/14、guard 209/209、preflight 65/65；全量主机回归 green（IR 35/35、lowering 291/291、passes 29/29、compile 32/32、robustness 40/40、staticn 105/0、QA 26/26）。
- 限制：仅主机/离线；未触设备/ADB/NPU；不得声称 device proven。`build_slice` 仍走近似 `quant.elf`；i8/f16 仍走原路径；scale=0 等退化输入不保证 gold 语义。未新增 ELF/内核字节，仅注册已有 alias+SHA。

## Round 54（2026-12-25）：P3 memplan slack-read opt-in（主机/离线）

- 集成 `free-beam/mem-slack`（`3b6e286` + `0983187`）到 `free-beam/integrate-mem`（基线主仓 HEAD `9be1d8c`）。
- 新增 opt-in slack-read 证明（`--memplan-slack-reads`，默认关闭）：仅 gather 输出、单 writer、`size-W==4096`、
  所有 reader geometry known 时放行；M1 修复 unknown/full-view reader；M2 移除 overlap/gap 掩盖；M3 暴露开关/CLI/stats。
- 证据（本地 E2E）：mnist unproven 20→7（E2E pass, max_abs=0.005829215049743652, max_ulp=10, fail_count=0）；
  mobilenetv2 unproven 144→95（proven 2176→2225, E2E pass, max_abs=0.04232311248779297, max_ulp=14718.0, fail_count=0）。
- 测试：memplan 40/40；全量主机回归 green（IR 35/35、lowering 291/291、passes 29/29、compile 32/32、guard 209/209、
  preflight 65/65、robustness 40/40、int8 全绿、QA 26/26）。
- 限制：默认 memplan 行为不变；仅主机/离线；设备 md5/性能未验证，不得声称 device proven；
  不新增 ELF/plan 入库、不改 guard/preflight 规则或 waiver；其他模型收益未系统量化。

## Round 55（2026-12-25）：P1 ConvTranspose 一般 stride / output_padding 主机 lowering（主机/离线）

- 集成 `free-beam/ct-stride`（`519fcbe` + `3335f95`）到 `free-beam/integrate-ct`（基线主仓 HEAD `7196270`）。
- ConvTranspose 支持一般 stride/output_padding：校验 stride>=1、`0 <= output_padding < max(stride,dilation)`；
  等效 Conv padding 加入 output_padding；strided transpose 通过插入零上采样后执行 stride=1 等效 Conv。
- 测试：convtranspose 32/32、lowering 291/291、IR 35/35、passes 29/29、compile 32/32、guard 209/209、
  preflight 65/65、robustness 40/40、memplan 40/40、int8_quant_dd PASS、int8_qdq 6/6、
  int8_graph_compile 14/14、tilegen 190/0、QA 26/26。
- 限制：仅主机/离线，未真机；仍仅 rank-4 NCHW、N=1、常量权重/偏置；rank-3/5、N>1、动态权重拒绝；
  strided transpose 物化上采样激活，当前无内存上限；ONNX auto_pad 仍由 importer 解析；
  等效 Conv pads 任一侧 <0 仍拒绝；主机 f16 容差 2e-2。不得声称 device proven。未新增 ELF/plan。

## Round 56（2026-12-25）：P3 async Phase A.1–A.4 host-only 增量（主机/离线）

- 集成 `free-beam/async-survey`（`51ebdbd`、`d5ad192`、`c9636a9`、`984d1e5`）到
  `free-beam/integrate-async`（基线主仓 HEAD `fba53e2`）。
- 新增 4 个 Phase A 增量：runner preflight（14 PASS）、帧 manifest（13 PASS）、IO cache plan（17 PASS）、
  runner 生命周期 host mock（4/4）；kgraph_runner_cli 19/19。
- 全量主机回归：IR 35/35、lowering 291/291、passes 29/29、compile 32/32、guard 209/209、preflight 65/65、
  robustness 40/40、memplan 40/40、int8_quant_dd PASS、int8_qdq 6/6、int8_graph_compile 14/14、
  tilegen 190/0、QA 26/26。
- 限制：这些仅是 host-only 工具/测试增量，不代表已实现常驻 runner、权重常驻、双缓冲或零拷贝；
  未触设备/ADB/NPU；不得写 device proven。未新增 ELF/plan；未改 guard/preflight 规则或 waiver；
  未改默认 memplan/runner 行为。

## Round 57（2026-12-25）：P1 ONNX 前端 v2 LayerNormalization importer 分解（主机/离线）

- 集成：`ice/integrate-frontend`（基线 `6778e1b`）按序 cherry-pick `free-beam/frontend-v2 @ e7dff22`
  （`d5c028c`/`b924ae8`/`a0ad874`/`e7dff22`），无冲突/无 merge 分叉。
- 变更：`tools/xmnpu_onnx_importer.py` 新增 LayerNormalization importer 分解与常量折叠（f16/f32；stash_type 默认/仅 1；
  Scale 必填；Bias 可选；分解为 ReduceMean/Sub/Mul/Add/Sqrt/Div + 可选 Mul/Add）；`tools/test_xmnpu_ir.py` 新增语义/诊断/边界测试（36/36）。
- 事实口径：LayerNormalization 仅 importer 分解与常量折叠；标准 LayerNorm 在 P1 lowering 仍不可端到端 interpret
  （ReduceMean 通道轴、elementwise 非恒定广播、Cast f32 alias；返回 E_LOWERING）。不得写 device proven。
- 证据（主机）：IR 36/36、lowering 291/291、passes 29/29、compile 32/32、guard 209/209、preflight 65/65、
  robustness 40/40、memplan 40/40、int8_quant_dd PASS、int8_qdq 6/6、int8_graph_compile 14/14、
  runner_preflight 14、frame_manifest 13、io_cache_plan 17、kgraph_runner_lifecycle 4/4、kgraph_runner_cli 19/19、
  tilegen 190/0、QA 26/26。日志：`/tmp/free_eval/lead_integrate_frontend/regress.log`。
- 限制：仅主机/离线；未触设备/ADB/NPU；未新增 ELF/plan；未改 lowering/guard 阈值/默认行为/设备路径；
  未改默认 memplan/runner 行为。

## Round 58（2026-12-25）：P3 QDQ/Conv 保守融合原型（主机/离线）

- 集成：`ice/integrate-fusion`（基线 `ab7000b`）按序 cherry-pick `free-beam/fusion-impl`
  （`6e0b614`/`9cb5917`/`ae315f6`/`ebcba0e`），无 merge 分叉。
- 变更：`tools/xmnpu_passes.py` 新增 opt-in `qdq_conv` pass（不在 `DEFAULT_PASSES`）；仅匹配特定 QDQ+Conv(f32)+QDQ 图且满足保守门控/误差界才改写为 QLinearConv。近似/非逐位。`tools/test_xmnpu_passes.py` 新增 6 用例（35/35）。
- 证据（主机，`TMPDIR=/vol1/1000/DeepSeek 工作区/小米Pad项目/.tmp_r58_ice`）：passes 35/35、IR 36/36、lowering 291/291、compile 32/32、guard 209/209、preflight 65/65、runner_preflight 14 PASS、QA 26/26；int8 防回归 qdq 6/6、qadd 6/6、qgap 5/5、qmm 5/5、graph_compile 14/14、quant_dd PASS。
- 限制：**默认关闭（opt-in）**；仅特定图模式；近似/非逐位；**未触设备/ADB/NPU，不得写 device proven**。未新增 ELF/plan；未改 guard/preflight/quantization policy/默认 pipeline。

## Round 59（2026-12-25）：ULP Phase 1 主机仿真、Conv 支持矩阵/诊断、Scatter 调研集成（仅主机/离线）

- 集成：工作树 `ice/integrate-r59`（基线主仓 main `b955a43`）无冲突 cherry-pick `free-beam/ulp-fix`
  （`666dfd5`/`692fec3`/`68507bc`）、`free-beam/conv-general`（`90ab4e8`/`c996181`）、
  `ice/p1-scatter-survey`（`db682d6`）；只读合入，不改生产 lowering/默认行为。
- 变更：新增 `tools/xmnpu_ulp_accum_sim.py`、`tools/xmnpu_ulp_phase1_mobilenet.py`、两 ULP 测试、
  `tools/test_xmnpu_convgen_phase2_combos.py`、`tools/test_xmnpu_p1_conv_diagnostics.py`；
  新增 `notes/xmnpu-p4-ulp-fix.md`、`notes/xmnpu-p1-conv-general-support-matrix.md`、
  `notes/xmnpu-p1-scatter-survey.md` 与本轮同步记录；更新 README、本文与 toolchain-status；同步 `sdk/xmnpu`。
  **未集成** ULP Phase 2 报告、ULP 审计笔记、LN lowering、int8 keepdims。
- 事实口径：**ULP Phase 1 仅 host 仿真/设计与可行性，不是设备验证**；严格 ULP 口径决策（Path A/C）
  **仍待用户确认、未定**，不得写成已定。Conv 支持矩阵为文档 + 主机诊断测试；**Scatter 未实现、未设备验证**。
  本轮未触设备/adb/su/NPU，未 push；不得写 device proven。
- 证据（主机，`TMPDIR=/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/.tmp_r59`）：
  ULP 仿真 aggregate `max_current_vs_ref=94`、`max_fused_vs_ref=1`、`max_bias_effect=95`；
  MobileNet-like block aggregate `current_max=1024`、`fused_max=0`；ULP 两测试 PASS；
  `test_xmnpu_p1_conv_diagnostics.py` 6/6、`test_xmnpu_convgen_phase2_combos.py` 1/1、
  `test_xmnpu_convgen.py` 43/43；全量主机回归 IR 36/36、lowering 291/291、passes 35/35、guard 209/209、
  preflight 65/65、runner_preflight 14/14、frame_manifest 13/13、tilegen 190/190、`--check-tpl` 17/17、
  QA 26/26，全部 RC=0；日志 `.tmp_r59/regress_r59.log`、`.tmp_r59/logs/`。
- 限制：仅主机/离线；未新增 ELF/plan；未改 guard/preflight/阈值/验收口径；未改默认 pipeline/runner 行为；
  ULP 严格口径 Path A/C 待用户确认，Scatter 未实现，故不宣称 v1.0 全 gate 完成。

## Round 60（2026-12-25）：P1 LayerNorm host lowering 集成（仅主机/离线）

- 集成：工作树 `ice/integrate-ln`（基线主仓 main `b4d5ab5`）无冲突 cherry-pick `ice/ln-lowering`
  （`cf6a611`/`e45c0d3`）；仅 host lowering/测试/笔记，**未改生产默认行为/guard/阈值/验收口径**，未改 ELF/plan。
- 变更：`tools/xmnpu_lowering.py`、`tools/test_xmnpu_lowering.py`、`notes/xmnpu-p1-layernorm-lowering.md`；
  文档/SDK 同步（README/acceptance/toolchain-status/sdk README/CHANGELOG/同步记录）；修正 Round59 误写时间 15:45→15:33（b4d5ab5）。
- 事实口径：LayerNorm 支持 f16/f32、stash_type=1、Scale 必填、Bias 可选、axis 含最后维且连续、rank2/3/4 已声明广播；
  Div 非常量分母与 Sqrt 输入 fail-closed `E_LOWERING`；真实 ONNX LayerNormalization e2e（f16 lowering）max_abs 0.00094–0.00244。
  非阻塞小遗留（记录，不改行为）：Abs 正性保守；rank3 scalar docstring。
  **未触设备/adb/su/NPU，不得写 device proven**。
- 证据（主机，`TMPDIR=/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/.tmp_r60`）：py_compile PASS；IR 36/36；
  lowering 311/311；passes 35/35；guard 209/209；preflight 65/65；runner_preflight 14/14；frame_manifest 13/13；
  convgen 43/43；ULP 两测试 PASS；Conv 诊断 6/6；convgen 组合 1/1；io_cache_plan 17 PASS；tilegen 190/190；
  `--check-tpl` 17/17；QA 26/26；全部 RC=0。日志 `.tmp_r60/logs/`。
- 限制：仅主机/离线；未集成 int8 keepdims/ULP Phase2 报告/ULP 审计笔记；未 push。
