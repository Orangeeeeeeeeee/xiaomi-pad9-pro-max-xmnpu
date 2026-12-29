# xmnpu v1.0 发布决策简报（Q78）

> 2026-12-29；基线 main `f0c8ac2`（R127）；分支 `qwen/v1-release-decision-brief`；主机离线只读，未触设备/未改已有文件/未 push，仅新增本笔记。输入：Q75 `078f186`、Q76 `dcb88b9`、Q77 `86b7c18`、Q74 `17cc6dd`、Q70 `afa7914`、Q73 `d717da5`；R128 `ice/batch-r128`（tip `4079952`）集成中。

## 1. 现状（保守判定，与 Q75/Q76 一致）
- 验收 1 **PASS**（17=15 f16+2 int8 真机；12-28 复跑 15/15 fail=0）；验收 2 **PASS（Path C）**（声明 atol/rtol 默认 0.02/0.02+特例；严格 ≤2 ULP 仅诊断且当前全量 Fail）。
- 验收 3 **PARTIAL**（无受控同精度设备 A/B；mnist/googlenet 仅协议验证；手写 FSR4 链无同图同精度基线）；验收 4 **PARTIAL（覆盖子集内 PASS）**。
- Gate：M0 PASS、M1 PASS 5/5、**M2 未达**、M3 部分（memplan 4.11×/1080p 62 段 14/14/常驻 runner 未做）、M4 项1 PASS 项2–4 PARTIAL。
- **v1.0 当前最多以「草案+明确限制」发布；不得写发布就绪/M2 达成/严格 ULP PASS。**

## 2. 决策表（9 条，合并去重 Q76/Q77）

| ID | 问题 | 选项 | 建议默认（lead） | 影响/工作量/风险 | 涉及文件/验证 | 不裁决时最保守处理 |
|---|---|---|---|---|---|---|
| D1 | AGENTS.md:14/:78 仍写「浮点 ≤1–2 ULP」，与 roadmap/验收 Path C 不一致（最严重） | A 按 Q74 §4 草案统一 Path C / B 保留+注冲突 | **A**（v1.0 前必须，防验收歧义） | 2 行最小 diff；需用户批准（硬约束文件）；零行为变更 | AGENTS.md:14/:78；Q74 §4 草案；grep 残留核对 | 保留措辞，release-notes §3:63 注明冲突，口径仍 Path C |
| D2 | QA runner 实为 30 项但文档写 26；runner gitignored 干净检出不可复现 | 文档同步 26→30 / 方案 A ignore 例外+提交 runner / 方案 C tracked 清单为源 | **先文档同步**（AGENTS:47/:48/:112、roadmap:63 需批准）；方案 A defer | 文档同步低风险；A 破「artifacts 全 ignored」先例需显式豁免 | AGENTS.md:47/48/112、roadmap:63、tools/xmnpu_qa_repro.py:59-65/:103、qa-reproducibility.md、release-notes:123、README:21；验证 run_local_tests 30/30 + test_xmnpu_qa_repro | 保留 26+注「runner 现 30 项（R128+）」，不提交 runner |
| D3 | 验收 3 PARTIAL 根因：无受控同精度设备 A/B（Q22 协议未执行） | A 同设备同精度 A/B 主门禁 / B 手写诊断 / C ORT·xnnl 诊断 | **不开设备窗→维持 PARTIAL+明确缺口**；开窗则 A 主门禁+B/C 诊断 | A 需用户批准+lead GO+.devlock+固定频点（临时可回退） | Q22 协议（83c9905）、Q75 §4 六步；p4_queue 不透传 --runner-*（tools/xmnpu_p4_queue.py:889/:947） | 验收 3 维持 PARTIAL，不写 PASS |
| D4 | 是否接受 PARTIAL 状态发布 v1.0（M2 未达/M3 部分/M4 项2–4 PARTIAL） | A 草案+明确限制发布 / B 先补再发 / C 延期 | **A**（若用户接受；最终决定权在用户） | 纯口径/措辞决策，无代码改动 | release-notes §6 项3；本简报 §5 模板 | 仅「草案+明确限制」发布，不写已达成/发布就绪 |
| D5 | M2 是否纳入 v1.0 或延后 v1.x | A 延后 v1.x / B 纳入 v1.0 | **A**（M2 未达：生成 MISSING/性能 70–80% 未证/TMA B box8 阻塞；B 需 P2 3–5 周等效） | B 工程量大（Tile IR/代码生成后端+性能证明） | roadmap §2 M2；Q76 Gate 表 | 发布声明明确 M2 未达 |
| D6 | R1c timing runner 默认化（当前 opt-in、历史二进制、默认推荐 R2） | A 保持 opt-in / B 默认化 | **A**（零风险；A/B 计时显式 --runner） | B 触默认行为需全量回归 | notes/xmnpu-runner.md；runner pin 6cccfb7a…/179896B | 保持 opt-in，发布声明注明「计时需显式 --runner」 |
| D7 | 证据归档/分发：12-28 复跑 JSON/候选A/AB2b/M8N/W2/W3/W4a/QA runner 均 gitignored | A 证据 JSON 提交 models/reports/ tracked / B 保持 ignored+qa-repro 预检 | **A**（小体积、无大二进制；需用户批准） | 低风险；涉 .gitignore 边界与仓体积 | models/reports/、artifacts/xmnpu/qa/；验证 git ls-files + doc_counts | 保持 ignored，发布声明注明「证据不随仓分发，复现需主工作区」 |
| D8 | M8N 固定几何 opt-in 是否入 v1.0（beam 方案 design-only/未实现） | A opt-in 纳入（默认关）/ B 延后 v1.x | **B 默认**；仅当发布前完成实现+guard+单窗设备验证才纳入 A（Route A 仍默认、不宣称 M2） | A 需 graph_compiler/lowering/guard/runner 合同+测试+设备单窗 | notes/xmnpu-p2-m8n-production-plan.md；guard 合同+M8N 单窗 PASS 证据 | v1.0 不含 M8N 生产化，注明「M8N 为探针/设计非生产功能」 |
| D9 | 「Z 支持」含义不明（仓内 notes/docs/README/AGENTS 无匹配） | A lead/用户澄清（若指诊断清晰→验收 4 已覆盖）/ B 其它功能→另立项 | **先澄清**；澄清前发布声明不写任何「Z 支持」表述 | 纯澄清项，无代码 | Q76 跨文档缺口；Q77 §F | 发布声明不提「Z 支持」 |

## 3. 最小收尾路径（不新增设备窗口）
1. **R128 集成**（`ice/batch-r128` tip `4079952`：Q70 备忘/Q71 flatten+batch 单窗复核 PASS/Q72 guard·QA 硬化/Q73 runner 方案 + ds 设备结果 `6c5b403`）——进行中。
2. **R129 集成**：P2-1 fail-closed（`f37a0d0`）/Q74（`17cc6dd`）/beam 评审（`711043d`）/Q75（`078f186`）。
3. **R130 文档同步**（Q77 方案，顺序 A→B→C→D→E→F）：acceptance §0 事实注补 R117–R128；final-report 补注修正（缺 R117/「待 ff main」过期）；QA 26→30（若 AGENTS/roadmap 获批准，否则保留条件注）；AGENTS ULP 措辞（若按 Q74 §4 获批准，否则保留条件注）；release-notes §3 交叉引用+§7:168 main tip 更新；证据分发注。
4. **验证门槛**：QA 30/30 PASS（主仓夹具）、guard 214/214、`tools/test_xmnpu_qa_repro.py`、`git diff --check`、SDK 镜像 root→SDK `cmp` 字节一致、验收判定/阈值/waiver 零改动（`git diff` 不含判定行）。
5. **最终发布声明**：用 §5 模板；预计批次 R128/R129/R130 共 3 批。风险：R128 后续改文档致行号漂移（执行时复核）；AGENTS 批准未决可能阻塞 D1/D2；roadmap:63 QA 计数改动触验收口径需批准。

## 4. 若要求验收 3 PASS 的额外路径（引用 Q75 §4 / Q22）
- **最小同精度设备 A/B 窗口**（需用户批准+lead GO+.devlock）：先裁决口径（A 主门禁/B 手写诊断/C ORT·xnnl 诊断）与频点策略；模型建议 2–3 个代表模型（mnist/googlenet 已有协议记录）+FSR4 1080p 图级目标；arms=base（稳定 main 默认 plan）vs opt（--memplan/tileir/自动分段/R2 --reuse-stream --frames）；warmup 1 排除+N=3–5 迭代、median 主指标；固定频点（ambient 440MHz 或临时 hold /dev/npu_freq_qos_min，root、保持 fd、可回退、两臂同频、记录 cur）；**先精度后计时**（先校验 hash/精度 md5/fnv64/误差表通过再计时；i8 逐位、f16 声明 atol/rtol 内）；证据归档 artifacts/xmnpu/perf_ab_* 并提交 models/reports/（裁决 D7）；timeout（15 模型 150s/1080p 多帧 900s）、boot_id 前后、异常 fail-stop 不重试同配置。
- **手写 FSR4 同图基线（方案 B）**：当前无同图同精度脚本（XFG4 probe 为不同图 540x960 31 ops 8.801 GMAC/帧；NBG/TIM-VX 在 O3 不可执行），短期不可得；若必需需在同图重建手写基线（新工作、非最小路径）。替代：降级为图级目标口径（节点/plan/arena 下降+1080p 真机可跑）并获用户确认。
- **时间/风险**：一个设备窗口；风险=设备重启丢 root（AGENTS §2，出现即停）、频点 hold 需 root 且可回退、googlenet off/on 差异在噪声内（+1.01%/覆盖 1.08–1.57% 节点）故需受控变量与控频。
- **若不做：验收 3 保持 PARTIAL**，发布声明明确缺口，不得写 PASS。

## 5. 发布措辞模板（中文 2 段，带占位；不代替用户决定）
> 段1（严格事实+限制）：「xmnpu 通用 NPU 编译器 v1.0（<日期>，基线 main `<hash>`，草案/未获最终发布批准）：ONNX（opset 13–17 子集、静态 shape）→ .mida plan/ELF → 真机 runner。验收 1 PASS（17 真实模型=15 f16+2 int8 真机通过；12-28 复跑 15/15 fail=0）；验收 2 PASS（Path C 口径：声明 atol/rtol 默认 0.02/0.02+mobilenetv2 0.05/candy·mosaic 0.6 特例；严格 ≤2 ULP 仅诊断指标且当前全量 Fail，Path A 通用 f32 累加列 v1.x）；验收 3 PARTIAL（受控同精度设备 A/B 未执行；mnist/googlenet 仅协议验证；手写 FSR4 链无同图同精度基线）；验收 4 PARTIAL（覆盖子集内 PASS：robustness 40/40、清晰诊断）。Gate：M0/M1 PASS、M2 未达、M3 部分、M4 项1 PASS 项2–4 PARTIAL。已知缺口：QA runner 与设备证据在 gitignored artifacts/ 不随仓分发；SDK 为逐轮同步快照非单一快照。」

> 段2（未决项+下一次评审条件）：「未决项（<N> 项，待用户/lead 裁决）：① AGENTS.md:14/:78 ULP 措辞统一；② QA 26→30 校准与 runner 入 git；③ 验收 3 性能口径与是否开设备 A/B 窗口；④ 是否接受 PARTIAL 发布 v1.0；⑤ M2 纳入 v1.0 或延后 v1.x；⑥ R1c runner 默认化；⑦ 证据归档/分发；⑧ M8N 固定几何 opt-in 是否入 v1.0；⑨「Z 支持」含义澄清。下一次评审条件：用户裁决上述项且 R128/R129/R130 文档同步完成后复核发布声明；若要求验收 3 PASS 需额外执行同精度设备 A/B 窗口（§4），否则验收 3 保持 PARTIAL。本声明不构成发布就绪，最终发布决定权在用户。」

> 「如用户接受 PARTIAL」短版（可选）：「v1.0 按『f16 CNN 子集+int8 mobile/shuffle 整图+FSR4 专用全链』口径发布，明确标注验收 3/4 PARTIAL、M2 未达、M3 部分、严格 ULP 诊断 Fail 与证据归档缺口；上述未决项不阻断本次发布，列为 v1.x 后续。」

## 6. 不可写清单与证据锚点

**不可写**：「v1.0 已达成/发布就绪/发布批准」；「M2 达成/Gate M2 通过/通用 GEMM 生产化完成」；「验收 3 PASS/性能不退化已证」；「严格 ULP 达标/≤1–2 ULP 满足」；「device proven」（未复测/gitignored 证据）；「QA 干净检出可复现」；「SDK 单一快照/最终签收完成」；「常驻 runner/异步流水已实现」；「M8N 生产化完成」（design-only）；「per-row a_scale 已支持」（Q59 fail-closed 非实现）。

**必须引用证据锚点**：Q75 `notes/xmnpu-v1-perf-evidence-final-audit.md`（`078f186`，验收 3 证据表）；Q76 `notes/xmnpu-v1-acceptance-124-final-audit.md`（`dcb88b9`，验收 1/2/4 与 Gates）；Q77 `notes/xmnpu-v1-final-doc-sync-plan.md`（`86b7c18`）；Q74 `notes/xmnpu-p2-gemm-route-a-precision-memo-review.md`（`17cc6dd`，AGENTS 补丁草案）；R125 设备证据 `artifacts/xmnpu/qa/gemm_oc_dev_verify_20261229_070000/`（Route A OC>64 单窗 PASS、严格 ULP max=64 诊断 Fail）；R128 flatten/batch 单窗（`6c5b403`、Q71 复核 PASS、未并 main）；12-28 复跑 `notes/xmnpu-p4-device-rerun-20261228.md`（基线 `260e716`/证据 `ba8f929`）；int8 `models/reports/e2e_evidence_20261223/`（tracked）；Path C 裁定 `notes/xmnpu-p4-ulp-fix.md` §0（用户 m27439）；Q22 协议 `git show 83c9905:notes/xmnpu-v1-perf-ab-protocol.md`。
