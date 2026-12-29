# xmnpu 自研内核编译器 / 汇编器 / 图工具链（SDK 逐轮同步快照 · 当前 main 334fd8d/R156，R157 待 ff，2026-12-29）

> **2026-12-28 ULP 口径（Path C，用户 m27439 授权 lead 抉择）**：模型级 f16 验收采用声明的 atol/rtol（默认 0.02/0.02；mobilenetv2 0.05、candy/mosaic 0.6 已声明特例）；严格 ≤2 ULP 保留为诊断指标（`tools/xmnpu_ulp_report.py`；当前全量 strict Fail），不再作为 v1.0 发布阻断；Path A 通用 f32 累加 conv 列为 v1.x。验收 2 状态=**PASS（Path C 口径）**、验收 3/4 仍 PARTIAL；详见 `notes/xmnpu-p4-ulp-fix.md` §0。下文 2026-12-26 历史条目中“Path A/C 待确认”“验收 2 PARTIAL”为历史快照。AB2b 探针 D 单窗获用户 m27439 批准（先离线设计/guard 审查）。

> **SDK 定位（Q79，可立即应用）**：本 SDK 为**逐轮同步快照**（非单一最终快照），含 tools/notes/docs/src 镜像。模型、golden、QA runner 与设备证据在主仓 gitignored 的 `models/` 与 `artifacts/`，不随 SDK 分发。SDK 内单独可用 `tools/xmnpu_compile.py` 编译用户提供的 ONNX（opset 13–17 子集、静态 shape）；完整 e2e/guard/QA 复现需主仓工作区（`tools/mlvenv` + `models/prepared` + `models/golden` + `artifacts/xmnpu`）。打包用 `git archive` 或排除 `artifacts/`，避免带出 ignored 产物。

## 快速开始（SDK 单独可用范围）

- 编译 ONNX（用户自带模型，opset 13–17 静态 shape）：`python3 tools/xmnpu_compile.py <model.onnx> --out out/`（需本机 Python/numpy/onnx 环境；不含设备 runner/e2e/QA 夹具）。
- 完整 e2e / guard / QA / 设备复现：需主仓工作区（`tools/mlvenv` + `models/prepared` + `models/golden` + `artifacts/xmnpu`），见根 README 与 `notes/xmnpu-qa-reproducibility.md`。




## 近期更新（2026-12-29 Round 157 最终发布（用户 m06383 授权））

- **R157（`.worktrees/ice_batch_r157` / `ice/batch-r157` @334fd8d；待 ff）**：用户 m06383 批准 push 并完成发布；发布说明转最终发布口径（受限：验收 1/2 PASS、3/4 PARTIAL、M2 延后 v1.x，C box2/通用 GEMM 未证非阻断）；推送 main 与 tag `xmnpu-v1.0`；SDK notes/docs/README/CHANGELOG 同步；不改变验收判定/阈值。

## 近期更新（2026-12-29 Round 156 Q142 最终发布审计；host-only）

- **R156（`.worktrees/ice_batch_r156` / `ice/batch-r156` @0cd1035；待 ff）**：cherry-pick Q142 `9371d83`（20 行）；update acceptance 头/R156 注、release-notes/final-report/toolchain、README notes 613/616；SDK notes/docs 同步。
- **Q142 结论**：全部 PASS、无文档需修、无 blocker；D3 数字/归档一致；D7 manifest 14 项/200,875B SHA/bytes 全过；最终文档与用户 m06165 一致、无过度宣称；仅剩最终发布/push 用户授权；不触设备/不 push。

## 近期更新（2026-12-29 Round 155 D3 同精度设备 A/B 单窗结果与 D7 A/B 补档；host+1 device window）

- **R155（`.worktrees/ice_batch_r155` / `ice/batch-r155` @bf9f900；待 ff）**：ds `9b67a7f` 结果笔记；D7 补入 `perf_ab_d3` 5 JSON（133,015B，manifest 14 项/200,875B）；acceptance/R155 注、release-notes 验收3 行+D3 节、Q139 runbook 状态、toolchain/README notes 612/615。
- **D3 结果**：googlenet f16 tileir off/on 单窗 PASS；8 run 输出 sha 全 `0ee0d6f4…`、max_abs 4.986e-4/6ULP/fail0；median total +3.03% 但 pair 符号不一致/组内极差≥中位差→噪声级；tileir 57 ops/1.08% 节点；n=3、ambient 不控频；**验收 3 维持 PARTIAL**；单窗/无手写/ORT GPU/xnnl 基线；不改变默认 runner（R1c opt-in）；不触设备（除 ds 单窗）/不 push。

## 近期更新（2026-12-29 Round 154 D7 小报告 JSON 归档/Q139 runbook/Q141 发布前复核；host-only）

- **R154（`.worktrees/ice_batch_r154` / `ice/batch-r154` @ad708ec；待 ff）**：cherry-pick Q139 `375eaf7`（D3 单窗 runbook）、Q140 `d557d22`（D7 9 个 AB2b `result.json` 67,860B + manifest + 笔记，入 `models/reports/evidence_archive_20261229/`）、Q141 `168a14b`（发布前复核 26 行）；Q139/Q140/Q141 笔记镜像 SDK；修 release-notes:74 过时 ULP 注、acceptance 头、决策记录行号、README notes 计数 611/614。
- **Q141 复核**：D7 9 JSON/manifest SHA/bytes/state 逐项通过、无大二进制/无伪造 PASS/FAIL；R153 AGENTS/roadmap/决策记录/验收/发布说明与用户 m06165 一致、无过度宣称、SDK 同步；A/B JSON 仍缺、已注明待补。剩余阻塞=D3 A/B 结果（ds 单窗）与最终发布/push 用户授权；无 P0 硬阻塞。不触设备/不 push。

## 近期更新（2026-12-29 Round 153 用户 m06165 发布决策落地（AGENTS/路线图/验收/发布说明/SDK）；host-only）

- **R153（`.worktrees/ice_batch_r153` / `ice/batch-r153` @4a1c3a4；待 ff）**：cherry-pick Q138 `79bc11e`（`notes/xmnpu-v1-release-decision-brief-current.md`）；新增 `notes/xmnpu-v1-decisions-20261229.md`；更新 `AGENTS.md`（D1 Path C 容差、D2 QA 30、D6 R1c opt-in 裁定注）、roadmap（QA 30、v1.x 用户裁定）、acceptance/release-notes/toolchain；SDK notes 同步。
- **用户决定**：D1 浮点验收统一 Path C（严格 ≤2 ULP 仅诊断）；D2 QA 26→30（runner 保持 ignored+命令文档化）；D3 批准 v1-perf 同设备同精度单窗 A/B（Q139 runbook→ds；结果未出前验收3仍 PARTIAL）；D4 接受 v1.0 草案+明确限制（验收 3/4 PARTIAL、M2 未达、M3/M4 部分）；D5 M2 延后 v1.x；D6 保持 R1c opt-in/默认 R2；D7 小体积报告 JSON 入 `models/reports/`；D8 固定 M8N 入 v1.0；D9 Z 支持=清晰诊断/错误处理，并入验收 4 不单列。发布仍为草案，最终发布/push 需另行授权；不触设备/不 push。

## 近期更新（2026-12-29 Round 152 Q137 恢复就绪审计与文档修正；host-only）

- **R152（`.worktrees/ice_batch_r152` / `ice/batch-r152` @e154164；已合 main `4a1c3a4`）**：cherry-pick Q137 `aeee739`（`notes/xmnpu-p2-v1-resume-readiness.md`，18 行）；同步 SDK；修正 release-notes QA 26→30、README 快速自检与 notes 计数（606/609）、acceptance/README 头与 R152 事实注、final-report 历史标注与 R137–R152 事实节、ledger 尾；不改变验收判定/阈值/AGENTS/roadmap/发布草案状态。
- **Q137 结论**：固定 M8N 口径与 C box2/通用 GEMM 延后已由用户 m06037 接受，v1.0 可恢复收尾；D1–D9 仍待用户（D3 v1-perf 设备窗、D7 归档、D8 更新、D9 Z 支持等）、push 需新授权；AB2b 未证项入 v1.x（R151）；本轮已完成文档/SDK 修正项。验收 1/2 PASS、3/4 PARTIAL、M2 未达/M3/M4 部分不变；不触设备/不 push。

## 近期更新（2026-12-29 Round 151 v1.x 更新计划：广义 AB2 纳入；host-only）

- **R151（`.worktrees/ice_batch_r151` / `ice/batch-r151` @9803053；已合 main `e154164`）**：用户 m06044「将广义ab2纳入后续1.x更新计划」；新增 `notes/xmnpu-v1x-ab2b-plan.md`，路线图追加 §5 v1.x 更新计划；SDK/notes/toolchain 同步。
- **广义 AB2（v1.x，不阻断 v1.0）**：C box2/C box>1、f10/C_SETUP、窗口 word size/base/上限（G2）、dispatch×box 写行映射（G3）、V3/高风险变体，及解除固定 M=8/K=8/N=512/f32 的通用 GEMM/MatMul、通用 lowering/生产/性能/诊断；Path A 通用 f32 累加 conv 并入 v1.x backlog。**入口条件**：权威模板/oracle/新 ELF 设计→离线验证/独立安全评审→单窗（仅批准后；不盲探/不重试）→通用 lowering→生产/性能/诊断；设备红线不变。**状态**：仅立项，未排期、未开始新探针、未排设备窗；v1.0 固定 M8N 口径不变，C box2/通用 GEMM 仍为未证非阻断项。

## 近期更新（2026-12-29 Round 150 Q136 AB2b 完成度审计与文档修正；host-only）

- **R150（`.worktrees/ice_batch_r150` / `ice/batch-r150` @64ef11f；已合 main `9803053`）**：cherry-pick Q136 `0a902b2`（`notes/xmnpu-p2-ab2b-completion-audit.md`，20 行）；同步 SDK note；修正 R149 “互斥/API 同拒”过强声明为“CLI 互斥拒绝；API 层互斥未单列（固定优先级 ab>inputs>a/b，低风险非阻断）”；ledger/toolchain/SDK README/CHANGELOG 增 Q136 结论。
- **Q136 结论**：按 Q133 四维 + 固定 M8N 口径，①核心语义 ②固定 M8N 生产 ③通用部署（限 M8N）④异常诊断均达成，**AB2b 可宣称“完成”**；限制=固定几何 M=8,K=8,N=512 f32、非任意 GEMM；C box2/f10/窗口上限/通用 GEMM 未证且非固定 M8N 所需（保留未证非阻断）；设备证据经 SHA 匹配迁移（CLI 产物与设备已验产物 SHA 全同，免新窗；生产 runner 经 CLI out_dir 未实跑，仅操作性文件名适配缺口）；API 互斥未拒为低风险非阻断。**v1.0 恢复（m04387）**=条件性恢复，待用户接受固定 M8N 口径并明确 C box2/通用 GEMM 延后非阻断；待办 Q101 文档审计、D1–D9 决策、v1-perf、发布收尾、M2 未达/验收 3/4 PARTIAL 口径。不触设备/不 push。

## 近期更新（2026-12-29 Round 149 M8N 生产闭环：CLI 真实 A/B、input.bin、NaN/Inf、B 不一致；host-only）

- **R149（`.worktrees/ice_batch_r149` / `ice/batch-r149` @4d1ce87；已合 main `64ef11f`）**：集成 Q134 `fa5f081` 设计、Q135 `c783456` 复核、beam 闭合实现 `375edfb`（等效 `9ef208a`，cherry-pick 解决 impl 笔记冲突）；同步 SDK tools `xmnpu_compile.py`/`xmnpu_p2_tma_probe_m8n.py`/`test_xmnpu_m8n_production.py` 与 notes/ledger/toolchain/README/CHANGELOG。
- **实现**：CLI `--m8n-ab/--m8n-a/--m8n-b/--m8n-allow-synthetic`（输出 `--out`）；真实非合成输入原子写 `out_dir/input.bin`（32768B；合成/无输入不写，可覆盖，report `artifacts.m8n_input`）并支持 `--reference` 真算；probe/compile 双层拒绝 NaN/Inf（`E_M8N_INPUT_NONFINITE`，allow_synthetic 仍拒）；`--m8n-b` 与 initializer B 不一致 `E_M8N_B_MISMATCH`；`--gemm-backend conv` 守卫 `E_GEMM_M8N_BACKEND_REQUIRED`；API 对非有限/B 不一致/conv 守卫同拒（API 互斥未单列，固定优先级，Q136 低风险非阻断）；CLI 错误统一退 2（按 Q135 裁决，Q134 稿“退1”不采用）；冻结 plan `4293a675…`/ELF `fa430f55…`/expected `6a421aa8…` 不变。
- **验证**：M8N production 57/57（含 CLI A/B/ab、input.bin、互斥/尺寸、B mismatch、非有限 A/B/ab/list、allow_synthetic、conv 守卫、默认 conv、冻结 SHA）、probe 16/16、QA 30/30；未触设备、未 push、未合 main（本批待 ff）。Q135 复核支持、无硬阻塞，4 项 must-fix 已由实现覆盖。仍不证 C box2/f10/窗口上限/通用 GEMM；设备侧 production runner 实跑未做；v1.0 仍暂停。

## 近期更新（2026-12-29 Round 148 Q133 复核与 R147 文档修正，host-only）

- **R148（`.worktrees/ice_batch_r148` / `ice/batch-r148` @fa9ee27；待 ff）**：cherry-pick Q133 `cd96551`（`notes/xmnpu-p2-ab2b-completion-gap.md`，30 行）；修正探针1 证据清单为 10 文件（含 `artifact_SHA256SUMS.txt`）并注明 `RUNNER_RC/attempts/FROZEN` 在 `device_run.txt/commands.txt`（非 `result.json`）；修正“Q130 4 项建议”归属（M8N 闭合建议属 Q132；Q130 建议属 dispatch4 工具）；同步 ledger/toolchain/SDK。
- **Q133 结论**：M8N 固定 8 行 bit-exact 路线已证（8 节点×dispatch=1×K=8、共享 B box8；设备证据 `20261229_004200`）；探针1（dispatch=4）仅证 4 行/G3，非 8 行目标；探针2（C box2 新 ELF/权威 oracle）前置不具备且暂缓不重试；探针3（row2 确定性）价值低；下一步为 M8N CLI 真实 A/B、`input.bin`、非有限值、测试闭合。核心计算语义+固定 M8N 生产达成，通用部署路径/异常诊断未闭环；不证 C box2/f10/窗口上限；v1.0 仍暂停。不触设备/不 push。

## 近期更新（2026-12-29 Round 147 AB2b 探针1 设备单窗 PASS + M8N 输入闭合集成，host-only 集成 + ds 单窗）

- **R147（`.worktrees/ice_batch_r147` / `ice/batch-r147`，基线 main `ca87331`=R146；本批待 ff-only 入 main）**：cherry-pick `5556838`（探针1 设备单窗结果）、`a96daae`（M8N 真实输入打包/参考闭合）、`b4484c4`（Q132 主机复核）；同步 SDK notes/tools/README/CHANGELOG 与 toolchain-status。未改 guard/阈值/合同/验收判定；不触设备（除 ds 既有单窗）/不 push。
- **探针1 单窗 PASS**：唯一 `dispatch_rows_ok`；rows0..3 = H1 外推（rows0..1 `a3521e7e…`，rows2..3 `4470f7ce…`），rows4..7 全 0x55，NaN/Inf=0；out 16384B sha `2dff356e…`、expected `7dc64e4a…`；RUNNER_RC=0、attempts=1、FROZEN=false、boot/root/runner 正常；证据 `artifacts/xmnpu/qa/ab2b_dispatch4_evidence_20261229_191956/`。限制：n=1；C 窗超 0x1800 未 fault 不证 G2/窗口上限；不证 C box2/f10/M8N 8 行/生产就绪；dispatch=8/多轮禁止。
- **M8N 输入闭合（主机侧）**：真实 A/B → 32768B `ab`、`m8n_input` 元数据、真实 `run_reference`（`hex:`）、无输入 fail-closed `E_M8N_INPUT_REQUIRED`、显式 `allow_synthetic`；冻结 plan/ELF/expected/input SHA 不变（`4293a675…`/`fa430f55…`/`6a421aa8…`/`b762a11c…`）；`test_xmnpu_m8n_production.py` 49/49、probe 16/16。缺口：CLI 无真实 A/B 参数（API-only）、不写 `input.bin`、`m8n_inputs`/`m8n_allow_synthetic` 覆盖不足、非有限值未检查、Q130 4 项建议；**不宣称设备生产闭环**。
- **文档/SDK**：新增/更新 `notes/xmnpu-p2-ab2b-dispatch4-device-result.md`、`notes/xmnpu-p2-ab2b-m8n-input-review.md`、`notes/xmnpu-p2-ab2b-m8n-production-impl.md`、`notes/xmnpu-ab2b-probe-ledger.md` §10.8、`notes/xmnpu-toolchain-status.md`；同步 `sdk/xmnpu/tools/{xmnpu_compile.py,xmnpu_p2_tma_probe_m8n.py,test_xmnpu_m8n_production.py}` 与 notes 镜像。

## 近期更新（2026-12-29 Round 146 AB2b 探针1（C box1+dispatch4）主机实现/复核集成，host-only）

- **R146（分支 `ice/batch-r146`，基线 main `522ee67` = R145；本批待 ff-only 入 main）**：按依赖集成 `0ff79cf`（剩余探针方案 v2）、`62243c9` + `42b641f`（探针1 C box1+dispatch4 主机实现/分类/guard 合同）、`c6cbbdd`（Q129 复核）、`159420e`（Q130 实现复核）、`2664e53`（Q131 设备单窗 runbook）；同步 5 篇笔记与探针1 工具/测试到 SDK；更新 ledger §10.7。不改冻结 plan/ELF/token/expected/guard 旧合同/阈值；不触设备、不 push。
- **事实/边界**：探针1 为 plan-only 主机实现（工具仅 `--emit/--build/--check/--dry-run/--list`，无 `--run`）；复用 ELF `9bda4e7d…`、input `ed132985…`；plan `937eaa3b…`、expected rows0..3 `7dc64e4a…`（rows0..1 `a3521e7e…`）；dispatch=4、A/B/C box=[1,8,1]；B 读末 0xA800<0xC000、C 写末 0x6000<0x8000，但 C 声明窗 [0x4000,0x4800) 超 0x1800=KNOWN RISK；guard strict waived=12 / `--no-waiver` FAIL 12。Q129 明确 rows2..3 为 G3（H1 外推）假设检验，`rows23_mismatch` 显式 FROZEN（G3 否证）；不宣称 C box2/f10/窗口 size/M8N 8 行或生产就绪。Q130 结论可进设备前准备、无 blocker；4 项非阻断建议（词表/死码/陈旧文案/production_ready 字段）留待后续。Q131 仅给出单窗执行/证据 runbook；设备窗尚未执行，需 lead 派发 ds 并明确安全门；本批无设备结果。
- **未解/暂缓**：C box2 需新 ELF/权威 oracle（探针2 暂缓）；窗口 G2/0x1800 未证；f10/f00 未完全解码；M8N 生产输入闭合另批；v1.0 按用户 m04387 暂缓；M2 未达、验收 3/4 PARTIAL 不变。

## 近期更新（2026-12-29 Round 136 Q98/Q99 静态扫描零命中 + 台账/文档/SDK 同步，host-only）

- **R136（worktree `.worktrees/beam_batch_r136` / `beam/batch-r136`，基线 main `d939d0d` = R135；本批待 ff-only 入 main）**：按序 cherry-pick 2 提交（无冲突）：`fda382c`（Q98 全仓/可读工作区盲区扫描，`notes/xmnpu-p2-tma-cbox-gt1-repo-scan.md` 60 行）+ `ab1f6e6`（Q99 .bell/APK/截断 mida 主机只读静态扫描，`notes/xmnpu-p2-ab2b-bell-apk-npu-scan.md` 47 行）；更新 `notes/xmnpu-ab2b-probe-ledger.md` §10；新增 `notes/xmnpu-p3-sdk-sync-20261229-r136.md`（根+SDK）；镜像 Q98/Q99 两笔记与 §10 台账更新到 `sdk/xmnpu/notes/`；同步 README/CHANGELOG/docs/final-report/release-notes/acceptance/toolchain-status。
- **事实/边界**：Q98 扫描 262,477 文本文件（22,919 含 TMA 标记、5,549,696 node 行）+ 厂商库/ELF：3-desc C box>1 非探针 0 例（仅 P0-B 探针 2 例）；3-desc C_SETUP f10 bits3:1≠3 变体 0 例。Q99：18 .bell OMDL、2 APK、8 截断 mida、3 完整 mida、>20MB 代表样本有界扫描；精确描述符计数全 0，零命中。**不能据此称"不存在"**（设备端样本、部分大文件、缺失 `.tmp_device_queue/run/work/efficientnet_lite4/plan.xkg` 仍为盲区）；**主机静态侧已穷尽，无更多可挖**。P0-B C box2 维持暂缓；P0-C 维持原状态；V3 暂不批准；V2 deferred/禁排窗；W4b-lite 不运行。M2 未达成；验收 3/4 PARTIAL 不变；D1–D9 待决。若解阻 P0-B 需设备端探针/厂商 AINR 样本，须按 AGENTS §5 交 ds 子代理并经 lead/用户批准。不改 AGENTS/roadmap/.gitignore/阈值/验收判定/guard/代码/CLI/默认行为；不触设备/不 push。
- **验证（主机/离线）**：`run_local_tests.py` 待跑；`tools/xmnpu_guard.py` 待跑；`git diff --check` 待跑；`tools/xmnpu_doc_counts.py --json` 待跑。

## 近期更新（2026-12-29 Round 132 Q88/Q89 静态解码 + P0-B/W4b-lite 离线实现/评审集成，host-only）

- **R132（worktree `.worktrees/ice_batch_r132` / `ice/batch-r132`，基线 main `b79b873` = R131；本批待 ff-only 入 main，hash 待本批提交后确定）**：按序集成 Q88/Q89（`505f8d7`→`593bc3e`、`ea5fb7c`→`a68c882`）+ P0-B 离线实现/beam 评审（`e6aa867`→`da970ab`、`a3bae01`→`8da8ff8`）+ W4b-lite 离线实现/beam 评审（`97b3b39`→`36685f1`、`0566b9d`→`692eab2`）；guard 冲突合并保留两套合同及全部旧合同/waiver/SHA。
- **事实/边界（Q90 暂缓注记）**：Q90（`2be7ad2`，未入本批）将 Q89“窗口字低32=基址”降为[待证/推断]，并提示 P0-B C box2 `0x1000>0x800`（窗 size 0x800 时）溢出风险、W4b-lite B 窗需同语义重审。**P0-B/W4b-lite 离线实现/评审批复完成，但设备窗暂缓、未批准；未触设备、不宣称 PASS/设备验证；离线 plan/工件不作生产/验收依据**（历史评审原文不改）。P0-B 先于 P0-D；任一单窗需 Q90 结论落地后 lead 批准。D1–D9 待决；不宣称 M2/v1.0 达成。未触设备/未 push。

## 近期更新（2026-12-29 Round 134 Q93/beam 安全评审/Q94 窗前审计 + ds P0-A/P0-D-safe 离线实现/修复 集成，host-only）

- **R134（worktree `.worktrees/ice_batch_r134` / `ice/batch-r134`，基线 main `82d8120` = R133；本批待 ff-only 入 main，hash 待本批提交后确定）**：按序集成 Q93 设计独立复核（`3ade897`→`04e950a`，`notes/xmnpu-p2-ab2b-p0a-p0d-design-review.md`）+ beam P0-A/P0-D-safe 安全评审（`5c5d4cc`→`cee4b7f`，`notes/xmnpu-p2-ab2b-p0a-p0d-safety-review.md`）+ Q94 P0-D-safe 窗前审计（`a883185`→`9528dae`，`notes/xmnpu-p2-ab2b-p0d-window-audit.md`）+ ds P0-A/P0-D-safe 离线实现/修复（`cdb404b`→`acfe9b7`，`891500d`→`5099619`，`notes/xmnpu-p2-ab2b-p0a-p0d.md`；含 P0-A V1/V3/V2 生成器/runner/测试/guard 与 P0-D-safe B box8）。5 个提交按源序无冲突。
- **事实/边界**：P0-A V1/V3 离线实现已修（不复用 B8 plan；新 plan/ELF/SHA/合同）；V2 **DEFERRED**（runner 拒绝 `--run`/`--dry-run`，不可排窗）。P0-D-safe（B box8，窗 `[0x8000,0xC000)`，复用 W4b-lite ELF/marker 语义）离线实现已修，Q94 判定为“可有条件单窗候选”，但**设备结果不在本批 / 另行 R135**；本批不写任何新设备 PASS/FAIL/窗口结果。P0-B/原 W4b-lite 设备窗仍暂缓；f00/f10/C box>1/窗口语义未解。M2 未达；验收 1/2 PASS、3/4 PARTIAL 不变；D1–D9 待用户决定。**不纳入** Q95（进行中）与 ds P0-D-safe 设备窗口结果；不改 AGENTS/roadmap/.gitignore/阈值/验收判定；不触设备/不 push；不得把离线 PASS 写成真机 PASS。

## 近期更新（2026-12-29 Round 135 Q95 窗口语义 + P0-D-safe PASS / P0-A V1 FAIL 设备结果 + Q96/Q97 台账修正 集成，host-only）

- **R135（worktree `.worktrees/beam_batch_r135` / `beam/batch-r135`，基线 main `ad18c98` = R134；本批待 ff-only 入 main，hash 待本批提交后确定）**：按序 cherry-pick 12 提交（无冲突）：`54bfb28`（Q95 窗口语义静态逆向）+ `2e83137`（P0-D-safe 单窗 PASS 结果）+ `bf3818d`（P0-A runner 清理复核 REMOTE_GONE/FROZEN）+ `40d7849`（P0-A V1 FAIL 结果）+ `670ff62`/`2fad531`/`bc9ab5e`/`b354e49`（beam 安全评审更新/V1 FAIL 分析/f00/f10 深解码/窗语义暂缓重评）+ `10ba5d3`（Q96 台账更新）+ `fb87471` + `5abe363` + `1514414`（Q97 复核与修正）。
- **事实/边界**：P0-D-safe 单窗 **PASS**（h1_exact、rows2..7 零、Path C max_abs 0；证据 `ab2b_p0d_evidence_20261229_120000/`）。P0-A V1 单窗 **FAIL**（fail-closed FROZEN、row0 garbage/nan；证据 `ab2b_p0a_v1_evidence_20261229_120500/`）。V3 **暂不批准**；V2 deferred/不可排窗；P0-B C box2 暂缓；W4b-lite 不运行（已被 P0-D-safe 取代）。Q95 窗口语义部分采信：lo32 基址/size 由 box 推导仍 **[推断]**；f00/f10 未完全解码。Route A 参考不入 AB2b 验收；D1–D9 待用户。Q93/Q94/beam/Q95 已 lead 复核。**不宣称 M2/验收变化/发布就绪**；不改 AGENTS/roadmap/.gitignore/阈值/验收判定；不触设备/不 push。
- **验证（主机/离线）**：`run_local_tests.py` 30/30 PASS（real 42.6s，FAILS: []）；`test_xmnpu_p2_tma_probe_p0a.py` 34/34 PASS（23.967s）；`test_xmnpu_p2_tma_probe_p0d_b8.py` 31/31 PASS（11.757s）；`test_xmnpu_guard.py` 214/214 PASS（57.991s）；`git diff --check` 通过。

## 近期更新（2026-12-29 Round 133 Q90 独立复核 + beam Q90 重排设计/实现规格 + Q91/Q92 台账修正 集成，host-only）

- **R133（worktree `.worktrees/ice_batch_r133` / `ice/batch-r133`，基线 main `480846c` = R132；本批待 ff-only 入 main，hash 待本批提交后确定）**：按序集成 Q90 独立复核（`2be7ad2`→`ad7fb28`，`notes/xmnpu-p2-tma-vendor-decode-review.md`，29 行）+ beam Q90 重排设计包/实现级补丁规格（`e6723d7`→`69b2d25`，+104 行；`43c3cb8`→`48864b5`，+17 行，同一 `notes/xmnpu-p2-ab2b-p0-design-pack.md` 总 121 行）+ Q91 AB2b 台账更新（`ef51f29`→`be5ebc2`，`notes/xmnpu-ab2b-probe-ledger.md`）+ Q92 独立复核（`8c57dc2`→`e4a79e9`，`notes/xmnpu-p2-ab2b-ledger-update-review.md`，32 行）+ Q92 P1 修正落地（`fd2910e`→`b217d6f`，同台账 +7/-6）。6 个提交无冲突。
- **事实/边界**：仅集成 Q90/Q91/Q92 与 beam 重排设计；**不改代码/guard/合同/waiver/阈值/验收/AGENTS/roadmap/.gitignore，不触设备、不 push**。Q90 将“窗口低32=基址”降为[待证/推断]并指出固定窗 size 下 P0-B C box2 有溢出风险；**P0-B 与原 W4b-lite 设备窗暂缓、未经批准不得 `--run`**。下一步为 P0-A V1/V3/V2 + P0-D-safe（B box8，窗 `[0x8000,0xC000)`）离线实现（不在本批）；窗口语义未定前不做 P0-B/P0-C/原 W4b-lite。**不纳入** ds P0-A/P0-D-safe 实现（另一工作树，R134）与 Q93 设计独立复核（进行中）；不得写入任何新的设备 PASS/FAIL 结论或设备窗批准。不宣称 M2/验收变化；D1–D9 仍未决。

## 近期更新（2026-12-29 Round 131 Q82–Q87 发布卫生/手册/SDK 镜像审计集成，host-only）

- **R131（worktree `.worktrees/ice_batch_r131` / `ice/batch-r131`，基线 main `96e31f1` = R130；本批待 ff-only 入 main，hash 待本批提交后确定）**：按序集成 Q82–Q87（Q82 发布卫生审计、Q83 掩码+4 篇 SDK notes 漂移修复、Q84 发布手册、Q85 SDK tools 镜像审计、Q86 手册实跑校验、Q87 手册更新）；另加独立提交修复 2 篇剩余 notes 漂移（`xmnpu-p1-sdk-sync-20261225-layernorm.md`、`xmnpu-p1-sdk-sync-20261225-negabs-layouts.md`，root↔SDK 同字节）。六篇 Q82–Q87 笔记入 root notes 与 `sdk/xmnpu/notes/`；新增 `notes/xmnpu-p3-sdk-sync-20261229-r131.md`（根+SDK）。
- **事实/边界**：R130 已入 main（`96e31f1`，Q76–Q81 文档/SDK/证据声明同步）。Q83 仅掩码 `sdk/docs/onfix_1063667.html` 两处会话级 CSRF token 为 `[REDACTED]`（root 无同名 onfix html）；仓内未见真实 token 残留。B 类 `test_xmnpu_reduce_anyd_optin.py` 与 C 类 `tools/npu`/`tools/fsr412` **仍待用户/lead 决策**（本批不纳入 SDK、不改 guard/合同/waiver/CLI/验收）。不改 AGENTS/roadmap/.gitignore/代码/阈值/验收判定/默认行为；未触设备/未 push。验收 3/4 仍 PARTIAL，M2 未达成，D1–D9 待决，不宣称发布就绪/已归档。

## 近期更新（2026-12-29 Round 130 文档/SDK/证据声明同步，host-only）

- **R130（worktree `.worktrees/ice_batch_r130` / `ice/batch-r130`，基线 main `6568c9f` = R129；已入 main `96e31f1`）**：按序集成 Q76–Q81 笔记（`b71bb42`/`8dad804`/`a761d0f`/`983fcaa`/`37b5f84`/`0c1c930`，仅 notes）并应用 Q81 `[可立即应用]` 文档替换/同步：根+SDK README/CHANGELOG/final-report/release-notes/acceptance/toolchain-status 当前事实与镜像对齐；新增 `notes/xmnpu-p3-sdk-sync-20261229-r130.md`（根+SDK）；镜像 Q76–Q81 笔记到 `sdk/xmnpu/notes/`。不改 AGENTS/roadmap/.gitignore/验收判定/阈值/guard/代码/CLI/默认行为。
- **事实/边界**：R129 已入 main（`6568c9f`，P2-1 f32 fail-closed/Q74/beam 评审/Q75；本地 QA 30/30 37.3s）。当前 QA runner `artifacts/xmnpu/qa/run_local_tests.py` 被 `.gitignore` 忽略（未入库）；复现需主工作区（Q73 待裁决，本批不实施）。证据（12-28 复跑 JSON/候选 A/AB2b/M8N/W2/W3/W4a/QA runner）均在 gitignored `artifacts/`，不随仓分发；以 manifest（SHA+快照日期+生成命令）为索引（Q80 方案 A），原始产物需设备重跑复原；**D7 批准前不宣称“已归档/随仓分发”**。P1-1/P1-2/D1–D9 仍待用户/lead 决策（见 `notes/xmnpu-v1-release-decision-brief.md`），本批不写成已决。未触设备/未 push。

## 近期更新（2026-12-29 Round 129 P2-1 lower_graph(f32) fail-closed + Q74/beam 评审 + Q75 性能证据审计集成，host-only）

- **R129（worktree `.worktrees/ice_batch_r129` / `ice/batch-r129`，基线 main `434805e` = R128；仅本地集成，不 push / 未触设备）**：按序 cherry-pick 4 提交（无冲突）→ `f37a0d0`→`71cf162`（P2-1：`tools/xmnpu_lowering.py` `_lower_gemm` 对 `precision='f32'` 非量化 MatMul/Gemm 直接 fail-closed（E_DTYPE），与 `compile_model/CLI` 同口径；新增 `tools/test_xmnpu_lower_graph_f32_failclosed.py` 6 项 + `notes/xmnpu-p2-gemm-lower-graph-f32-fail-closed.md`）+ `17cc6dd`→`4858e3d`（Q74：Q70 备忘独立复核 `notes/xmnpu-p2-gemm-route-a-precision-memo-review.md`）+ `711043d`→`b3637b9`（beam：P2-1 独立评审 PASS `notes/xmnpu-p2-gemm-lower-graph-f32-failclosed-review.md`）+ `078f186`→`1245fef`（Q75：验收 3 性能证据最终审计 `notes/xmnpu-v1-perf-evidence-final-audit.md`）。SDK 镜像同步 4 篇笔记 + `sdk/xmnpu/tools/{xmnpu_lowering.py,test_xmnpu_lower_graph_f32_failclosed.py}` 与 R129 文档/计数。
- **事实/边界**：P2-1 仅使直接 API `lower_graph(precision='f32')` 非量化 MatMul/Gemm fail-closed（不新增 f32 计算路径）；既有 f16/量化/conv/Route A/AB2b 路径与 quant f32 路由不变。Q74 复核无 P0/P1，P2-1 已收口；P1-1（auto/f32 需显式 `--precision f16` 产品口径）/P1-2（AGENTS 旧 ULP 措辞与 roadmap §0 Path C 不一致）**仍待用户/lead 决策**（本批不改 AGENTS/CLI 默认/验收口径）。Q75 结论：验收 3 仍 **PARTIAL**（无同精度设备 A/B / 手写同图基线 / ORT GPU-xnnl），**不得写 Gate M2/M3/验收 3 达成**。不并入 Q76–Q80/Q78（R130）；Q73 runner 版本化/`xmnpu_qa_repro.py` 26→30 同步仍待裁决。
- **验证（主机/离线）**：`test_xmnpu_lower_graph_f32_failclosed.py` 6/6；`test_xmnpu_gemm_chunking.py` 67/67；`test_xmnpu_onnx_matmul_rank2_m.py` 24/24；`test_xmnpu_guard.py` 214/214；`test_xmnpu_p3_compat.py` 6/6；`run_local_tests.py` 30/30 PASS（37.7s，FAILS: []）；`git diff --check` 通过。未触设备/未 push/未改验收判定。

## 近期更新（2026-12-29 Round 128 M1 + ds flatten/batch 结果 + Q70/Q71/Q72/Q73 集成，host-only）

- **R128（worktree `.worktrees/ice_batch_r128` / `ice/batch-r128`，基线 main `f0c8ac2` = R127；仅本地集成，不 push / 未触设备）**：按序 cherry-pick 6 提交（无冲突）→ `1bef634`→`38cdf1e`（M1：`tools/xmnpu_guard.py` registry 文案（B8/M8N/W2/W3/W4a 实际设备状态）+ `tools/test_xmnpu_p2_tma_probe_m8n.py` 2 个 p3[1] 负例 + `notes/xmnpu-m8n-guard-qa-hardening.md`）+ `a74e462`→`6c5b403`（ds：`notes/xmnpu-p2-gemm-route-a-flatten-batch-dev-verify-result.md`，batch 20261229_063500 + flatten C32 20261229_063600 单窗结果）+ `afa7914`→`7776172`（Q70：`notes/xmnpu-p2-gemm-route-a-precision-contract-memo.md`）+ `200e707`→`dfd2056`（Q71：`notes/xmnpu-p2-gemm-route-a-flatten-batch-result-review.md`）+ `8e7fe2c`→`e1e702f`（Q72：`notes/xmnpu-p2-m8n-m1-review.md`）+ `d717da5`→`4079952`（Q73：`notes/xmnpu-v1-local-qa-versioning-proposal.md`）。同步 SDK 镜像（6 篇笔记 + `sdk/xmnpu/tools/{xmnpu_guard.py,test_xmnpu_p2_tma_probe_m8n.py}`）与 R128 文档/计数。
- **事实/边界**：M1 仅 guard 文案/测试硬化与 QA 入册；不改合同名/SHA/waiver 结构/`--no-waiver` 行为/阈值/验收口径；不解码 f00/f10；不宣称 M8N/W2/W3/W4a 生产化或新设备证据（设备结果引用既有 notes：M8N PASS 20261229_004200、W2 FAIL 20261229_011000、W3 PASS 20261229_020500、W4a PASS 20261229_031000、B8 PASS 20261228_225426）。ds 两窗均 exit 0、`SINGLE-WINDOW DEV VERIFY: PASS`（runner `lock_acquired/sha_verified=true`，runner pin `6cccfb7a…`/179896B，`boot_id 26dedf3e-08ea-45fa-84f7-a615a0c1101a` 前后一致，cleanup ok/REMOTE_GONE，无 FROZEN/BLOCKED/重试/变体切换/单窗双执行）：batch `20261229_063500` B=2,M=4,K=64,N=128，Path C max_abs `0.0013804435729980469` / limit `0.08001679420471192`，raw 4096B / payload 2048B，`y.bin` sha256 `bf2fe9682bcd18aeb56ac64e505a9a4b56e9e332e5dbcae80ef56895fa6aaa2c`，payload sha256 `2643998130dce401b24261ade18e29383b1b029bb7adc8ac7c23182a9a29803b`；flatten C32 `20261229_063600` C=32,H=4,W=4,K=512,N=128，Path C max_abs `0.000881195068359375` / limit `0.082644624710083`，raw 4096B / payload 256B，`y.bin` sha256 `fad93e8723aecfd28a3f1601779c1c10901d7e1dab0ef669a8ea88d0f32b1008`，payload sha256 `1a3ac572936d0ee75457a3c7adc3bf194873b43c430337d7df3e51bf00ec9171`。**C64 未执行**。Q71 独立复核 PASS（P2：attempts 字段缺失、REMOTE_GONE 为 cleanup 断言）。Q72 独立复核 M1 PASS；QA 30/30（37.2s）。Q70 仅决策备忘（不改代码/测试/验收/AGENTS/roadmap）：P1-1（auto/f32 需显式 `--precision f16`）/P1-2（AGENTS 旧 ULP 措辞与 roadmap §0 Path C 不一致）/P2-1（`lower_graph(precision=f32)` 非量化 MatMul 静默 f16，CLI 已 fail-closed）**仍待用户/lead 裁决**，本批不改 AGENTS/CLI 默认；P2-1 修复不在本批（另行）。Q73 只出方案未实施：runner 仍 ignored、不提交 runner、不改 `.gitignore`；`tools/xmnpu_qa_repro.py` 26→30 同步与 runner 入库留 lead/用户决策（本批不改）。边界：单窗/非多窗统计/非性能 A/B/非生产化/未达 Gate M2/验收 3 仍 PARTIAL；P1-1/P1-2 未决；C64/K≥8177/M2 等限制保留；flatten/batch 证据仅限本轮两窗，不宣称生产化/M2/通用 GEMM。
- **验证（主机/离线）**：`test_xmnpu_guard.py` 214/214；`test_xmnpu_p2_tma_probe_m8n.py` 16/16；`test_xmnpu_p2_tma_probe_w2.py` 18/18；`test_xmnpu_p2_tma_probe_w3.py` 30/30；`test_xmnpu_p2_tma_probe_w4a.py` 46/46；`test_xmnpu_p2_gemm_ab2.py` 269/269；`run_local_tests.py` 30/30 PASS（38.5s，FAILS: []）；`git diff --check` 通过。未触设备/未 push/未改验收判定。

## 近期更新（2026-12-29 Round 127 Q66/Q67/Q68/M8N 方案/ds flatten+batch 工具/Q69 集成，host-only）

- **R127（worktree `.worktrees/ice_batch_r127` / `ice/batch-r127`，基线 main `6a118e5` = R126；仅本地集成，不 push / 未触设备）**：按序 cherry-pick 6 提交（无冲突）→ `49472da`→`1765a73`（Q66 预审）+ `884505b`→`5ea961c`（Q67 R113 twin-table 审计）+ `1cc4385`→`2b7a54c`（Q68 release-notes §7 最小清理，根/SDK 镜像 `cmp` 一致）+ `fc4c8dd`→`cee067a`（beam M8N 生产化方案，设计-only）+ `e7e0cb9`→`b47161f`（ds flatten/batch 验证工具+自测+说明）+ `c59f13a`→`fc95534`（Q69 安全审计）。SDK 镜像同步 6 篇笔记 + 2 个工具/测试。
- **事实/边界**：Q67/Q68 仅文档/草稿清理，未改验收判定/历史事实。M8N 方案仅设计建议，未实现/未验证，Route A 仍默认，Gate M2 未达成。ds flatten/batch 工具仅主机自测/precheck 通过；**设备窗结果不写入本批（R128），不得声称任何新设备 PASS/FAIL**。Q69 为主机侧只读安全审计记录，非设备执行授权。f00/f10/C box>1/B 窗口仍阻塞。
- **验证（主机/离线）**：`test_xmnpu_dev_verify_gemm_flatten_batch.py` 36/36；`test_xmnpu_gemm_oc_bundle.py` 23/23；`test_xmnpu_guard.py` 214/214；`run_local_tests.py` PASS（FAILS: []）。ds 工具 host/offline precheck `--shape batch/flatten` PASS（无设备、无未跟踪产物）。`git diff --check`/`cmp` 通过。

## 2026-12-29 Round 126 Q64/Q65 Route A stock GEMM OC>64 flatten/batch 主机数值测试+独立复核集成（host-only）

- **R126（worktree `.worktrees/ice_batch_r126` / `ice/batch-r126`，基线 main `a3abcc0` = R125；仅本地集成，不 push / 未触设备）**：按序 cherry-pick 2 提交（无冲突）→ `b41fcc5`←`d236f44`（Q64：`tools/test_xmnpu_gemm_oc_flatten_batch.py` 34/34 + `notes/xmnpu-p2-gemm-oc-flatten-batch-tests.md`）+ `7d5bc45`←`c8c8229`（Q65 独立复核 `notes/xmnpu-p2-gemm-oc-flatten-batch-review.md`，PASS）。同步 SDK 镜像（测试 + 2 篇笔记）与 R126 文档/计数。
- **事实/边界（Q64 主机 interpret/bundle/guard 测试，不改生产代码/guard/合同）**：flatten（rank-4 NCHW→Reshape→MatMul，N=128，OC=64/32）宽填充 W=19/pad=1，max_abs 0.000361/0.000274；OC≤64 对照 W=4。batch 3D OC>64 W=16/pad=B 4 变体 max_abs 0.000114–0.000246；OC≤64 对照 W=1。guard 未削弱。Q65 独立复核 PASS（无 P0/P1；P2-1 未声明累加顺序、P2-2 flatten N>1 负例诊断未测）。**flatten/batch 真机执行尚未验证，不宣称 device proven**；R125 已有一条 rank-2 `M=4,K=256,N=128` 单窗 PASS（不扩展为 flatten/batch 真机证明）。不写 Gate M2/验收达成；不改旧历史事实。
- **验证（主机/离线）**：`test_xmnpu_gemm_oc_flatten_batch.py` 34/34；`test_xmnpu_gemm_oc_bundle.py` 23/23；`test_xmnpu_gemm_chunking.py` 67/67；`test_xmnpu_guard.py` 214/214；`run_local_tests.py` 26/26 PASS（35.7s，FAILS: []）；`git diff --check` 通过。未触设备/未 push/未改验收判定。

## 2026-12-29 Round 125 Route A stock GEMM OC>64 真机单窗复核链集成（host-only 集成）

- **R125（worktree `.worktrees/ice_batch_r125` / `ice/batch-r125`，基线 main `6a338cd` = R124；仅本地集成，不 push / 本轮未触设备）**：按序 cherry-pick 4 提交（无冲突）→ `60ff8b1`←`36e5c5d`（Q62 复核 `notes/xmnpu-p2-gemm-route-a-oc-guard-review.md`）+ `17014e0`←`3d7294c`（ds 工具/测试/说明：`tools/xmnpu_dev_verify_gemm_oc.py`、`tools/test_xmnpu_dev_verify_gemm_oc.py`、`notes/xmnpu-p2-gemm-route-a-oc-dev-verify.md`）+ `fbf8b35`←`ae516fe`（单窗结果 `notes/xmnpu-p2-gemm-route-a-oc-dev-verify-result.md`）+ `297ecd0`←`87197cd`（Q63 复核 `notes/xmnpu-p2-gemm-route-a-oc-dev-verify-review.md`）。同步 SDK 镜像（4 篇笔记 + 2 工具/测试）与 R125 文档/计数。
- **当前状态（R125，新增；不重写 R124 历史“仅主机”表述）**：20261229_070000 唯一单窗 PASS：`M=4,K=256,N=128` f16 Route A stock conv 路径（Q61 OC>64 宽填充 W=16）真机单次执行；runner `lock_acquired/sha_verified=true`（runner pin `6cccfb7a…` / 179896B）、boot_id 前后一致、cleanup ok、无 FROZEN/BLOCKED；`y.bin` 4096B sha `cb417440…`、payload `f36e645d…`；Path C limit `0.086696`，设备 vs f32 逻辑参考 `max_abs=0.001363754`，vs f16 操作数参考 `max_abs=0.000816106`；严格 ULP 诊断 `max=64`、`>1=97`、`>2=57`（不达 ≤1–2 ULP，仅诊断口径，不得当验收通过）。Q62 PASS（无 P0/P1；P2 flatten/batch 数值用例缺口）；Q63 PASS（sha/数值/健康/清理/复现性一致；P2 观察项严格 ULP 与 attempts 字段缺失）。证据归档主仓 `artifacts/xmnpu/qa/gemm_oc_dev_verify_20261229_070000/`。
- **边界**：仅单形状真机证明；flatten/batch 的 OC>64 数值/真机验证待 Q64/后续；K≥8177 split-K 未实现；Route A P1-1（CLI 默认需显式 `--precision f16`）/P1-2（f16 GEMM 2e-2 Path C 与 roadmap §0 严格 ULP 差异）仍待用户/lead 裁决，本批只写文档，不改代码/默认值/验收。不得宣称 Gate M2 达成、通用 GEMM 或生产化完成。未触 Q64 的 `tools/test_xmnpu_gemm_oc_bundle.py` 改动与 `notes/xmnpu-p2-gemm-oc-flatten-batch-tests.md`。
- **验证（主机/离线）**：`test_xmnpu_dev_verify_gemm_oc.py` 18/18；`test_xmnpu_gemm_oc_bundle.py` 23/23；`test_xmnpu_guard.py` 214/214（32.740s）；`run_local_tests.py` 26/26 PASS（35.5s，FAILS: []）；`xmnpu_dev_verify_gemm_oc.py --out-dir /tmp/ice_r125_gemm_oc_host` 默认 host/offline precheck PASS（`conv_width_pad=1`、W=16/OC=128>64、interpret max_abs=0.0013637542724609375）；`git diff --check` 通过。未触设备/未 push/未改验收判定。

## 2026-12-29 Round 124 Q60/Q61 Route A GEMM 形状矩阵审计 + stock OC>64 bundle 守卫修复（host-only）

- **R124（worktree `.worktrees/ice_batch_r124` / `ice/batch-r124`，基线 main `eb99c4d` = R123；仅本地集成，不 push / 未触设备）**：按序 cherry-pick 2 提交（无冲突）→ `e297978`←`d787e71`（Q60 审计笔记 `notes/xmnpu-p2-gemm-route-a-shape-matrix.md`）+ `b57bb37`←`591c43c`（Q61：`tools/xmnpu_lowering.py` 新增 `_emit_gemm_stock_conv`，OC>64 时输入宽度零填充到 align16、stock conv 跑物理宽后 `copy2d` 切回逻辑列；OC≤64 字节不变；超 smem/非方核回落 convgen；新增 `tools/test_xmnpu_gemm_oc_bundle.py` 23/23 + `notes/xmnpu-p2-gemm-route-a-oc-guard-fix.md`）。
- **事实/边界**：Q60 发现 stock Route A GEMM 在 `OC=align16(N)>64` 时 `check_convsplit_geometry` 因 `OW%16!=0` 拒绝（E_CONV_GEOMETRY/E_BUNDLE），但数值 interpret 仍 PASS；OC≤64/convgen 路径全 PASS；K=8176 接受、K>=8177 拒绝（E_LOWERING，split-K 未实现）。Q61 仅做 host 侧 lowering 修复并保持 OC≤64 字节不变、**不放宽 guard/waiver/几何约束**。**仅主机仿真，W=1→16 的 stock 路径尚无真机具体 GEMM 形状验证，不得宣称 device proven / 生产化完成 / M2 达成**。Route A P1-1/P1-2 口径仍待用户/lead 决策，本批不改验收/`AGENTS.md`/roadmap。
- **验证（主机/离线）**：`test_xmnpu_gemm_oc_bundle.py` 23/23；`test_xmnpu_gemm_chunking.py` 67/67；`test_xmnpu_onnx_matmul_rank2_m.py` 24/24；`test_xmnpu_guard.py` 214/214；`xmnpu_conv_ops.py --check-tpl` 17/17；`run_local_tests.py` 26/26 PASS（35.4s，FAILS: []）；可选附加 `onnx_matmul_batch` 19/19、`onnx_matmul_b3` 30/30、`onnx_matmul_bcast` 37/37、`onnx_gemm_rank2_m` 46/46 PASS；`git diff --check` 通过。未触设备/未 push/未改验收判定。
## 2026-12-29 Round 123 Q58/Q59 int8 QLinearMatMul 审计 + per-row a_scale/a_zp fail-closed 集成（host-only）

- **R123（worktree `.worktrees/ice_batch_r123` / `ice/batch-r123`，基线 main `d09e8f1` = R122；仅本地集成，不 push / 未触设备）**：按序 cherry-pick 2 提交（无冲突）→ `69f0b28`←`658aa4e`（Q58 审计笔记 `notes/xmnpu-p2-qlinearmatmul-int8-audit.md`）+ `c3f2085`←`2f70170`（Q59：`tools/xmnpu_int8_ops.py` `_build_qmm` per-row/non-scalar `a_scale/a_zp` fail-closed（`E_INT8_OP_UNSUPPORTED`）+ `tools/test_xmnpu_int8_qmm.py` 4 新增共 9/9 + `notes/xmnpu-int8-qmm-ascale-failclosed.md`）。
- **事实/边界**：Q58 识别的 P1（per-row a_scale 在 plan 生成阶段被静默按标量近似）已在同批由 Q59 以 fail-closed 方式收口（**非实现 per-row 编译**）；标量 `[]`/`[1]`/`[1,1]`/等价标量继续放行；`b_scale` per-channel、importer 语义路由、数值语义未变。仓内已 prepared 的两条 int8 模型均为标量 a_scale，验收 1 不受影响。per-row a_scale/a_zp 编译路径仍未实现，如需支持需后续单独立项；**不得宣称已支持 per-row a_scale**。
- **验证（主机/离线）**：`test_xmnpu_int8_qmm.py` 9/9；`test_xmnpu_int8_graph_compile.py` 16/16；`test_xmnpu_onnx_int8.py` 3/3；`test_xmnpu_int8_qdq.py` 6/6；`artifacts/xmnpu/qa/run_local_tests.py` 26/26 PASS（35.4s，FAILS: []）；`git diff --check` 通过。未触设备/未 push/未改验收判定。

## 2026-12-29 Round 122 Q56/Q57 审计笔记集成 + Route A 文档说明同步（host-only）

- **R122（worktree `ice/batch-r122`，基线 main `f0ad84a` = R121；仅本地集成，不 push / 未触设备）**：按序 cherry-pick 2 个 Qwen 只读审计笔记提交（无冲突）→ `36f2815`←`f6cbe45`（Q56 AB2b 生产化差距刷新，`notes/xmnpu-p2-ab2b-production-gap-refresh.md`）+ `4ba0cfe`←`c0ef6a0`（Q57 Route A f16 conv GEMM 主机覆盖/差距审计，`notes/xmnpu-p2-gemm-route-a-host-audit.md`）；两篇笔记同步镜像至 `sdk/xmnpu/notes/`。
- **Q57 P1-1/P1-2（仅文档说明，不改代码/CLI 默认值/合同/验收判定）**：当前 Route A f32 MatMul 走 CLI 需显式 `--precision f16`（默认 auto/f32 会 exit 3 且诊断清晰）；f16 GEMM route 数值契约采用 Path C 声明的 `atol/rtol=2e-2`（与既有无冲突，不改写旧历史事实/验收判定）。ULP/验收口径仍以 `notes/xmnpu-v1-acceptance.md` 与 `notes/xmnpu-general-compiler-roadmap.md` §0 为准。
- **边界**：Q56/Q57 为主机/离线只读审计记录，**不纳入 M2/M3/验收 3 或发布就绪结论**；不改验收 PASS/PARTIAL/门禁/阈值/waiver/ULP 口径；未触设备/未 push。

## 2026-12-29 Round 121 AB2b-W4a Q53-P2 修复 + W4b 设计结论 + Q55 字段假设 批次集成（host-only）

> 最新状态：Round 121（`ice/batch-r121`，基线 main `c45838b` = R120；保留 R117–R121 及以前全部内容）：按序 cherry-pick 3 提交（无冲突）：`ffb068f`→`444b187`（W4a Q53 P2 三项修复：`tools/xmnpu_p2_tma_probe_w4a_run.py`、`tools/test_xmnpu_p2_tma_probe_w4a.py` 与 `notes/xmnpu-p2-ab2b-w4a-p2fix.md`）、`117de46`→`f94d561`（W4b 离线设计结论 `notes/xmnpu-p2-ab2b-w4b-design.md`）、`4be3a1f`→`e85869f`（Q55 字段假设 `notes/xmnpu-p2-tma-field-hypotheses.md`）。
> **W4a Q53-P2 修复**：runner exit 91/92/93 前置失败回显 `RUNNER_RC` 并区分标签（91→`failed_at=lock`、93→`precheck`、无 RUNNER_RC 且无 LOCK_ACQUIRED→lock；94/95 仍 `remote_runner_sha`；124 超时仍 `runner`/`oob_hang`）；删 `VALID_OUTPUT_BYTES` 与 `classify_output(short_ok)` 死参数；W4a 单测 34→46；不改冻结合同/SHA/waiver。
> **W4b 设计结论**：不建议 W4b-full（单节点 dispatch=8+K=8；H1 下 block d 消费 B 行 d..d+7，d≥1 越 8 行 tensor，d=7 读 14336B 超出，无安全 oracle）；M8N 为探针专用/opt-in 生产替代候选（非生产默认，通用 GEMM 默认 Route A；Q105/Q110/Q111）；W4b-lite（dispatch=2+K=2）仅可选机制探针（需新 K=2 ELF/合同、lead 单独批准、不阻塞生产）。
> **Q55 字段结论**：B box8 f00=0x10 已被设备验证（与 box1 相同），f00/f10 低字段非 box 行数编码（行数由 plan P3[1] 承载）；f00/f10 语义未解码；C box>1/C_SETUP 零样本（2-desc C_SETUP 不可照搬）；dispatch 行偏移=box 起点行=blockIdx（单位步长，c29 先验+W3+W4a 支持，泛化未证）；H0 已否证、H1/H3 待证；M8N 为探针专用/opt-in 生产替代候选（非生产默认，通用 GEMM 默认 Route A；Q105/Q110/Q111）。
> **验证（主机/离线）**：`test_xmnpu_p2_tma_probe_w4a.py` 46/46；W3 30/30；W2 18/18；M8N 16/16；`test_xmnpu_guard.py` 214/214；`test_xmnpu_p2_gemm_ab2.py` 269/269；`run_local_tests.py` 26/26 PASS；W4a 生成器 `--check` PASS strict waived=11 且内部 `--no-waiver` 负向 FAIL 11；runner `--check` PASS；旧合同 waiver 未回归（AB2a 11/B8 18/M8N 18/W2 11/W3 11/W4a 11）；W4a 冻结 6 SHA 未变；`git diff --check` 通过。
> **文档/计数（commit 前实测）**：`tools/xmnpu_doc_counts.py --json` → `tools_top_level_py=350`、`notes_md=483`、`notes_top_level_files=486`；`sdk_xmnpu.tracked count=980 file_bytes=24108121`、`disk` count=980 file_bytes=24108121、`du_bytes=24157535`。
> **本轮集成未触设备/未 push/未改验收判定**；不得宣称 M2/M3 达成或发布就绪；W4b-full 不建议；M8N 为探针专用/opt-in 生产替代候选（非生产默认，通用 GEMM 默认 Route A；Q105/Q110/Q111）。详见 `notes/xmnpu-toolchain-status.md` §175、`notes/xmnpu-p3-sdk-sync-20261229-r121.md`、`notes/xmnpu-p2-ab2b-w4a-p2fix.md`、`notes/xmnpu-p2-ab2b-w4b-design.md`、`notes/xmnpu-p2-tma-field-hypotheses.md`。

## 2026-12-29 Round 120 AB2b-W4a（dispatch=8、K=1、B box8）实现 + 设备唯一单窗 PASS + Q53 审计 批次集成（host-only）

> 最新状态：Round 120（`ice/batch-r120`，基线 main `b280dff` = R119；保留 R117–R120 及以前全部内容）：按序 cherry-pick 4 提交（无冲突）：`5965ffb`（W4a 主机实现/测试/guard 与 `notes/xmnpu-p2-ab2b-w4a.md`）→`8cfcbb0`（Q53 单窗前独立安全审计笔记 `notes/xmnpu-p2-ab2b-w4a-safety-audit.md`）→`e8d6391`（W4a §10 设备结果）→`fe37512`（Q54 设备结果与证据独立复核 `notes/xmnpu-p2-ab2b-w4a-result-audit.md`）。
> **AB2b-W4a 设备唯一单窗 PASS**（`20261229_031000`，exit 0，attempts=1、无重试/无变体切换）：`classification=h1_exact`，H1 全 8 行 16384B 逐字节 == expected（`out_full_sha256=66878cb4fcf7f42de1a594bf66d2b97fc77cc1bd937b3c1c59b07b232c3c44f2`），cleanup ok、无 FROZEN；runner SHA 门在 `.devlock` 锁内 fail-closed（缺失 exit 94/不符 exit 95），runner sha `6cccfb7a…`/179896B 锁内 `sha256sum` 比对（`remote_runner_sha_ok=true`/`recorded_only=false`；缺失 exit 94/不符 exit 95；单一 pin，升级须同步更新）。**W4a PASS ≠ 生产可用 ≠ Gate M2**：M8N 为探针专用/opt-in 生产替代候选（非生产默认，通用 GEMM 默认 Route A；Q105/Q110/Q111）；W3 PASS（受控探针）/W2 FAIL（负语义）/C8 仍阻塞；f00-f10 真语义、C box>1、K=8（W4b）未解；P2 生产化阻塞未变；验收 3/4 仍 PARTIAL。
> **Q53 审计**：有条件批准、无 P0 阻断；P1 残余（d=7 14336B OOB 读可接受、`device_health` 无型号/版本检查）；P2 三项非阻断待修（runner exit 91/92/93 未回显 RUNNER_RC 致分类标签误导、`classify_output` 死参数、健康/boot_id 负例未落测试）。
> **Q54 复核**：无 P0/P1，证据 8 文件+静态产物 6 文件全对、out.bin 独立主机复算逐位一致；低-1 归档路径已在 W4a 笔记 §10 补注，低-2 静态产物 `device_verified=false`/plan "device NOT RUN" 为跑前态（非矛盾），Q53 P2 沿用。
> **验证（主机/离线）**：`test_xmnpu_p2_tma_probe_w4a.py` 34/34；`test_xmnpu_p2_tma_probe_w2.py` 18/18；`test_xmnpu_p2_tma_probe_w3.py` 30/30；`test_xmnpu_guard.py` 214/214；`test_xmnpu_p2_gemm_ab2.py` 269/269；`run_local_tests.py` 26/26 PASS（49.1s，FAILS: []）。W4a 生成器/runner `--check` PASS（strict waived=11 / `--no-waiver` FAIL 11）；旧合同 waived 未回归（AB2a 11、B8 18、M8N 18、W2 11、W3 11）。
> **文档/计数（commit 前实测）**：`tools/xmnpu_doc_counts.py --json` → `tools_top_level_py=350`、`notes_md=479`、`notes_top_level_files=482`；`sdk_xmnpu.tracked count=976 file_bytes=24053942`、disk 同、`du_bytes=24103118`。详见 `notes/xmnpu-p3-sdk-sync-20261229-r120.md`、`notes/xmnpu-toolchain-status.md` §174。
> **本轮集成未触设备/未 push/未改验收判定**；不得宣称 M2/M3 达成或发布就绪。详见 `notes/xmnpu-toolchain-status.md` §174、`notes/xmnpu-p2-ab2b-w4a.md` §10、`notes/xmnpu-p2-ab2b-w4a-safety-audit.md`、`notes/xmnpu-p2-ab2b-w4a-result-audit.md`、`notes/xmnpu-p3-sdk-sync-20261229-r120.md`。

## 2026-12-29 Round 119 AB2b-W3 单窗与 Q46/Q47/Q48/Q49/Q50/Q51 批次集成（host-only）

> 最新状态：Round 119（`ice/batch-r119`，基线 `7d0ac58` = R118；保留 R117–R119 及以前全部内容）：按序 cherry-pick 11 提交（Q46/Q47/Q48/W3 设计+实现+结果/Q49/Q50/Q51 与文档/SDK 同步），`tools/xmnpu_guard.py` 冲突保留 AB2a/Probe-A/B8/M8N/W2/W3 全部合同与旧 waived 数（AB2a 11、B8 18、M8N 18、W2 11、W3 11；W3 `--no-waiver` FAIL 11）。
> **AB2b-W3 单窗 PASS**（20261229_020500，exit 0，attempts=1）：`both_shift_plus1`/H1 确认，row0=(2,4)、row1=(4,12)、(L,R)=(4,3)；out[0:4096] sha `8d77a91b...`==expected，full out sha `a4d6b2c1...`；rows2..7 未判定；boot_id/清理正常；runner sha `6cccfb7a...` 仅记录，G1 仍在。**W3 PASS ≠ 生产可用 ≠ Gate M2；M8N 为探针专用/opt-in 生产替代候选（非生产默认，通用 GEMM 默认 Route A；Q105/Q110/Q111）；C8/f00-f10/C box>1 仍阻塞；验收 3/4 仍 PARTIAL。**
> **验证（主机/离线）**：`test_xmnpu_p2_tma_probe_w3.py` 30/30；`test_xmnpu_p2_tma_probe_w2.py` 18/18；`test_xmnpu_p2_tma_probe_m8n.py` 16/16；`test_xmnpu_guard.py` 214/214；`run_local_tests.py` 26/26 PASS，FAILS: []。
> **文档/计数**：`tools_top_level_py=347`、`notes_md=475`、`notes_top_level_files=478`；`sdk/xmnpu` tracked count=969、file_bytes=23,785,541、du_bytes=23,834,309。
> **未触设备/未 push/未改验收判定**；不得宣称 M2/M3 达成或发布就绪。详见 `notes/xmnpu-toolchain-status.md` §173。

## 2026-12-29 Round 118 AB2b M8N/W2/C8 + Q43/Q44/Q45 审计批次集成（host-only）

> 最新状态：Round 118（`ice/batch-r118`，基线 `cf7dcee`；保留 R117 及以前全部内容）：按序 cherry-pick 13 唯一 AB2b 提交（`eacce90,934498a,80d526c,b9abade,3e98a02,ecdb25f,b9b4aa5,283e60f,c734920,8fb3524,69af46a,f8c9771,f0d5719`），`tools/xmnpu_guard.py` M8N+W2 合同冲突保留双方。
> **M8N PASS**：单窗 20261229_004200，全 8 行 16384B bit-exact，sha `6a421aa8...`（证据 `artifacts/xmnpu/qa/ab2b_m8n_evidence_20261229_004200/`）。**W2 compare FAIL（负语义发现，不得写 PASS）**：单窗 20261229_011000，row0=`2*B0` 精确、row1=`3*B1`=`6*B0`、rows2..7 全零、dispatch 行偏移语义未解（证据 `artifacts/xmnpu/qa/ab2b_w2_evidence_20261229_011000/`）。C8 仍阻塞（`c8_blocked=true`）。
> **G1**：lead 2026-12-29 01:06:37 `.devlock` fd0 锁内确认 runner sha256 `6cccfb7a...`（179896B，boot_id `26dedf3e...`）；旧 `ae37d85a...`（171072B）已覆盖；代码级 G1 缺口仍在。**M2 仍未达成，验收 3/4 仍 PARTIAL；不宣称 C box>1/生产化完成。** 仅主机/离线，不触设备/不 push。

## 2026-12-28 Round 117 MiMo/TMA/perf 研究笔记集成 + e2e 透传表述同步（host-only）

> 最新状态：Round 117（`ice/batch-r117`，基线 `b107fd2` = R116 本地集成；保留 Round80–R116 全部内容）：按序 cherry-pick 7 笔记提交（无冲突）→ `16d9a09`←`416b47f`（Q36 VoiceAssist 触发链）、`0d0a70b`←`81fc62c`（beam MiMo/Taiyi 运行时）、`5f289b9`←`3de9b61`（beam loader/下载/mimoVlm 深挖）、`a1a27be`←`2c50d7a`（ds MiMo 设备状态只读核查）、`9ccfb17`←`dbbf272`（Q37 P2 TMA 生产化差距审计）、`c4aaac3`←`d3511c3`（Q38 验收 3 性能 A/B 证据审计，源提交消息误标 Q34/内容为 Q38）、`0132423`←`302b9fe`（Q39 MiMo 综合报告）。
> **事实边界**：MiMo 分析（Q35/Q36/beam runtime/beam loader/ds device/Q39）为独立研究，**不纳入 xmnpu 编译器验收结论**。Q37 为 P2 TMA 缺口清单（不改变 Gate M2 未达成/验收 3 PARTIAL）。Q38 审计确认 mnist/googlenet 两窗为协议验证（非受控 A/B；googlenet tileir off/on 差异在噪声内、未控频），**验收 3 仍 PARTIAL**。
> **陈旧表述修正**：发布草案/`tools/xmnpu_perf_ab.py`/相关 perf-ab 笔记同步 e2e `--runner-*` 透传事实（Q25/main `3ad1cb4`）；`xmnpu_p4_queue.py` 仍不透传。`test_xmnpu_perf_ab.py` 17/17 PASS。
> **不改判定**：不改验收 PASS/PARTIAL/门禁/阈值/waiver/ULP 口径；不宣称 M2/M3/验收 3 PASS/发布就绪；未触设备/未 ff main/未 push。详见 `notes/xmnpu-p3-sdk-sync-20261228-r117.md`。

## 2026-12-28 Round 116 AB2b-B8 单窗探针 + Q34 golden 审计 + Q35 MiMo 资产盘点 批次集成（host-only）

> 最新状态：Round 116（`ice/batch-r116`，基线 `52bde77` = R115 后 main；保留 Round80–R115 全部内容）：按序 cherry-pick 4 提交（无冲突）→ `7631903`←`e5df020`（AB2b-B8 探针合同/生成器/runner/测试/笔记）+ `311429e`←`d199798`（`tools/test_xmnpu_guard.py` AB2b-B8 waivable 合同断言）+ `b19e952`←`2a5f1bc`（Q34 `notes/xmnpu-v1-golden-repro-audit.md`）+ `3106f99`←`ce0d60a`（Q35 `notes/xmnpu-mimo-xiaoai-assets-inventory.md`）。**仅主机/离线集成，未触设备/adb/su/NPU/重启；不 push；不 ff main。**
>
> **AB2b-B8（受控单窗探针，M2 仍未达成）**：证据由 lead 复制到主仓 ignored `artifacts/xmnpu/qa/ab2b_b8_evidence_20261228_225426/`（本轮未复跑/不入库）。事实：B 组 `BBOX8`，`OC/8=64`，`K=8` 八个输出行均参与；C row0 首 2048B 对 `ref_c0` byte-match（4KB 中后 2048B 与首块重复，属合同内未定义现象）；`C[1..7,:]` 未定义（非预期对照失败，已记录）；`f00/f10` 描述符语义仍未解码。**仅单窗受控探针证据，不构成通用 K-slice / 通用 GEMM 能力证据。**
> **Q34**：27 个 `models/golden/*.npz` 均有已跟踪逐位生成脚本（抽查 `mnist`、`densenet121` SHA-256 等于现有 golden）；缺口为版本/环境钉住与文档补齐，不是“无来源”。
> **Q35**：MiMo/Xiaomi NPU 资产盘点为独立研究记录，**不纳入 xmnpu 编译器验收结论**。
>
> **测试（worktree 只读临时 symlink/副本，跑后清理）**：`xmnpu_p2_tma_probe_ab2b.py --check` PASS；`test_xmnpu_p2_tma_probe_ab2b.py` 17/17；`--emit` 两次 SHA256 一致；`xmnpu_guard.py plan --no-waiver ...ab2b_b8...` FAIL exit=1（18 条 ISA_CTRL/ISA_SYNC_UNVERIFIED 预期）；`test_xmnpu_guard.py` 214/214；`test_xmnpu_p2_gemm_ab2.py` 269/269；`test_xmnpu_p2_tma_probe_a.py` 17/17；`test_xmnpu_p2_tma_probe_a_run.py` 12/12；`test_xmnpu_guard_gemm_v5_registry.py` 7/7；`test_xmnpu_guard_v5safe_registry.py` 6/6；`run_local_tests.py` 26/26 PASS, FAILS:[]。
>
> **文档/计数（commit 前实测）**：`tools/xmnpu_doc_counts.py --json` → `tools_top_level_py=337`、`notes_md=448`、`notes_top_level_files=451`；`sdk_xmnpu.tracked count=925 file_bytes=22868750`、disk 同、`du_bytes=22914966`。详见 `notes/xmnpu-p3-sdk-sync-20261228-r116.md`、`notes/xmnpu-toolchain-status.md` §170。

## 2026-12-28 Round 115 Q29/Q32/ds mnist+googlenet/Q33 发布包 dry-run 文档证据批次集成 + SDK/文档同步（host-only）

> 最新状态：Round 115（`ice/batch-r115`，基线 `3ad1cb4` = R114 后 main；保留 Round80–R114 全部内容）：cherry-pick/整合 docs-notes 来源 `d6b1901`（Q32 host-prep，含 Q31 `9b95e5e` 内容；**Q31 不单独 cherry-pick**）→`c894026`、`25faa5b`（ds mnist R1c runner base-vs-base 单窗协议验证）→`2e3c008`、`87b7144`（ds googlenet f16 tileir off/on 单窗协议验证）→`dd3f932`、`a131d72`（Q33 发布包/SDK 干净检出 dry-run 审计）→`8a10425`；Q29 `9772c3f` / Q30 `f07d602` 已在 main（R112 `9ad333f` / R113 `aa14473`）本批 skip。
>
> **性能状态（仅协议验证，非验收 3 PASS）**：mnist R1c runner base-vs-base 单窗协议验证完成（`notes/xmnpu-v1-perf-ab-mnist.md`）；googlenet f16 tileir off/on 单窗完成（8 runs 全 exit0、输出 sha 相同；timed n=3 中位 total off 4658.4ms vs on 4705.6ms，+1.01%，范围重叠、未控频，**不构成退化/提升或验收 3 PASS**，`notes/xmnpu-v1-perf-ab-googlenet.md`）。证据在 ignored artifacts，本轮未触设备/未复跑，**不得写 device proven**。
>
> **Q33 dry-run 结论纳入（P1）**：SDK 镜像滞后 6+3（`sdk/xmnpu/tools/xmnpu_compile.py`、`xmnpu_lowering.py` 未同步 b67f330；4 个测试未同步 a2355e1；缺失 `notes/xmnpu-p2-reduce-anyd-optin.md`、`notes/xmnpu-p2-tma-loop-decision.md`、`notes/xmnpu-p4-device-rerun-20261228.md`，最后一篇被发布草案引为验收 1 证据）已在本批补齐并同步 SDK。`sdk/xmnpu/tools/README.md` 与 `sdk/xmnpu/tools/CHANGELOG.md` 为 payload-dumper-go 无关文件，**非 xmnpu SDK 主线交付物，仅保留历史，不属 xmnpu SDK 交付**；是否移除待 lead/用户决定，本批不删除。
>
> **测试（主机/离线）**：`artifacts/xmnpu/qa/run_local_tests.py` **26/26 PASS, FAILS: []**（worktree 缺夹具用只读临时 symlink+临时补丁副本，跑后清理）；`git diff --check` 通过。**未触设备/adb/su/NPU/重启；不 push**；不改 `AGENTS.md`；不改验收 PASS/PARTIAL 判定/门禁/阈值/AGENTS ULP 口径。详见 `notes/xmnpu-p3-sdk-sync-20261228-r115.md`。

## 2026-12-28 Round 114 Q25 e2e 安全 runner 参数透传（--runner-*）批次集成 + 文档/SDK 同步（host-only）

> 最新状态：Round 114（`ice/batch-r114`，基线 `fd551b8` = R113 后 main；保留 Round80–R113 全部内容）：cherry-pick `80297ee`（Q25，分支 `qwen/v1-e2e-runner-flags`，基底 `532a825`）→ `51ac5db`，无冲突。纳入 `tools/xmnpu_e2e_model.py`/`tools/test_xmnpu_e2e_model.py`/`notes/xmnpu-e2e-runner-flags.md`：`xmnpu_e2e_model.py` 新增安全 `--runner-*` 子集（`--runner-timing/--runner-iters/--runner-reuse/--runner-frames/--runner-reuse-stream/--runner-quiet`，固定顺序、校验非法组合，默认参数/默认 runner_args 不变；风险 flag 未放开）。
>
> **测试（主机/离线，mlvenv + TMPDIR=$PWD/.tmp on /vol1；只读临时 symlink/补丁副本跑后清理）**：`tools/test_xmnpu_e2e_model.py` **34/34 PASS**（含 Q25 新增 5 项）；`artifacts/xmnpu/qa/run_local_tests.py` **26/26 PASS, total 88.55s, FAILS: []**。`--help` 已显示 `--runner-*`，默认行为核验通过。**未触设备/adb/su/NPU/重启；不 push**；不得写 device proven。
>
> **文档/计数**：同步 `sdk/xmnpu/`（e2e 工具/测试/笔记 + R114 同步记录 + README/CHANGELOG/status/acceptance）；更新根/SDK `README.md`、`sdk/xmnpu/CHANGELOG.md`、`notes/xmnpu-toolchain-status.md` §168、`notes/xmnpu-v1-acceptance.md` 顶部 Round114 事实注（不改验收判定/阈值/waiver）。doc_counts（同步后、commit 前实测，mlvenv）见 `notes/xmnpu-p3-sdk-sync-20261228-r114.md`。**仅主机/离线**；未改 `AGENTS.md`；未改 `docs/xmnpu-v1.0-release-notes-draft.md`；不改验收 PASS/PARTIAL 判定/门禁/阈值/AGENTS ULP 口径。详见 `notes/xmnpu-p3-sdk-sync-20261228-r114.md`、`notes/xmnpu-toolchain-status.md` §168。

## 2026-12-28 Round 113 P4 dev-verify GEMM→stock 1×1 conv + Q30 发布说明草案事实更新 批次集成 + 文档/SDK 同步（host-only）

> 最新状态：Round 113（`ice/batch-r113`，基线 `3305dde` = R112 后 main；保留 Round80–R112 全部内容）：按序 cherry-pick 2 提交（无冲突）→ `aa14473`←`f07d602`（Q30 发布说明草案事实更新，仅 `docs/xmnpu-v1.0-release-notes-draft.md`，本轮不额外改写）+ `600f71f`←`57c4170`（P4 GEMM→stock 1×1 conv 主机+单窗真机验证工具与记录：`tools/xmnpu_dev_verify_gemm_conv.py`、`tools/test_xmnpu_dev_verify_gemm_conv.py`、`notes/xmnpu-dev-verify-gemm-conv.md`）。
>
> **证据性质（不升级）**：dev-verify 为**单窗本地证据**（M=4,K=64,N=32 f16、1 节点 stock conv、1 次真机执行；f16-operand 参考 127/128 逐位、max 1 ULP；对 f32-logical 参考 16/128 >2 ULP；§5 atol/rtol gate 通过，非 ULP-bound；**不代表全模型/其他形状/convgen 分块/性能**）。证据在 worktree ignored `artifacts/xmnpu/dev_verify_gemm_conv/`（不入库），源提交 `57c4170`；本轮未复跑/未触设备，**不得写 device proven**。
>
> **测试（主机/离线，mlvenv + TMPDIR=$PWD/.tmp on /vol1；只读临时 symlink/补丁副本跑后清理）**：`test_xmnpu_dev_verify_gemm_conv.py` **15/15 PASS**（4.238s）；`artifacts/xmnpu/qa/run_local_tests.py` **26/26 PASS, total 92.79s, FAILS: []**。`git diff --check` 通过。
>
> **计数（同步后、commit 前实测）**：`tools/xmnpu_doc_counts.py --json`（mlvenv，TMPDIR on /vol1）→ `tools_top_level_py=334`、`notes_md=438`、`notes_top_level_files=441`；`sdk_xmnpu.tracked count=910 file_bytes=22576748`（commit 前 tracked 基线；本批新增 sdk 文件 commit 后将增加）、`sdk_xmnpu.disk count=914 file_bytes=22692239`、`sdk_xmnpu.du du_bytes=22737779`（disk/du 含本地未跟踪项，仅 tracked 为 git 口径；commit/ff 后以 main 实测为准）。**仅主机/离线，未触设备/adb/su/NPU/重启；不 push**；不改验收判定/门禁/阈值/AGENTS ULP 口径；不得把验收 3/4 PARTIAL 改为 PASS；不得宣称 M2/M3 达成。`docs/xmnpu-v1.0-release-notes-draft.md` 仅随 Q30 带入，无额外改写。详见 `notes/xmnpu-p3-sdk-sync-20261228-r113.md`、`notes/xmnpu-toolchain-status.md` §167。

## 2026-12-28 Round 112 P2-TMA-Probe-A 候选A + QA 复现预检工具 + Q29 发布就绪清单 批次集成 + 文档/SDK 同步（host-only）

> 最新状态：Round 112（`ice/batch-r112`，基线 `6b243c9` = R111 后 main；保留 Round80–R111 全部内容）：按序 cherry-pick 6 提交（无冲突，作者保留）→ `8a6fbfc`←`7c22673`←`b47ac07`（ds `p2-tma-probe-a` @ed1b6a5：P2-TMA-Probe-A 候选 A 离线探针/静态合同、单窗 runner+离线测试、guard 登记+测试、note 含真机单窗 PASS 记录——本轮仅离线集成未复跑）+ `70de2fb`←`e9eaeb8`（Qwen `v1-qa-repro` @82c5ce5：`tools/xmnpu_qa_repro.py` + `tools/test_xmnpu_qa_repro.py` + `notes/xmnpu-qa-reproducibility.md` §9）+ `9ad333f`（Qwen `v1-release-readiness` @9772c3f：`notes/xmnpu-v1-release-readiness-checklist.md`，只读审计）。
>
> **测试（主机/离线，mlvenv + TMPDIR=$PWD/.tmp on /vol1；临时只读 artifacts/fixtures/npu out symlink 跑后清理）**：`test_xmnpu_p2_tma_probe_a.py` **17/17 PASS**（0.94s）；`test_xmnpu_p2_tma_probe_a_run.py` **12/12 PASS**（0.84s）；`test_xmnpu_guard.py` **214/214 PASS, failures=0 errors=0**（11.80s）；`test_xmnpu_p2_gemm_ab2.py` **269/269 PASS**（0.23s）；`test_xmnpu_qa_repro.py --smoke-main-repo --fixtures-root <主仓>` **44/44 PASS**（0.49s）；`artifacts/xmnpu/qa/run_local_tests.py` **26/26 PASS, total 35.6s**（临时补丁副本绑定 worktree WS+主仓 mlvenv；只读 fixtures/npu out symlink 后清理）。**仅主机/离线，未触设备/adb/su/NPU/重启；不 push；不得写 device proven**（probe A 真机 PASS 为源 note 既有记录，本轮未复测）。未改 `AGENTS.md`、`docs/xmnpu-v1.0-release-notes-draft.md`、验收 PASS/PARTIAL 判定/阈值/waiver。详见 `notes/xmnpu-p3-sdk-sync-20261228-r112.md`、`notes/xmnpu-toolchain-status.md` §166。

## 2026-12-28 Round 111 P2 GEMM/MatMul 扩形+预算工具 + P2 TMA 设备证据 + v1.0 发布说明草案 + Q26 文档审计 批次集成 + 文档/SDK 同步（host-only）

> 最新状态：Round 111（`ice/batch-r111`，基线 `c648143` = Round 110；保留 Round80–R110 全部内容）：按顺序 cherry-pick 4 提交（无冲突）→ `b4c18f0`←`23c6441`←`a83bdf8`←`55f2e3a`（源 6ca16ad/61ad03d/bc06e24/7d76bf3）。纳入：P2 静态 f16 GEMM/MatMul 安全扩形/诊断/预算工具（`tools/xmnpu_convgen.py`：`gemm_f16_limits()`、balanced OC 分块（默认 greedy 不变）、`_gemm_wrap_error` 带 GEMM 上下文；`tools/xmnpu_lowering.py`：rank-2 M>1 溢出与批量 MatMul per-batch 溢出落到既有 convgen row/OC 分块 `oc_chunk_policy="balanced"`，M==1 保持旧 flatten；K>=8177 清晰拒绝；无新 kernel/ELF/guard/preflight/阈值/默认行为改动）+ `tools/xmnpu_p2_gemm_budget.py` + `tools/test_xmnpu_gemm_chunking.py` + `notes/xmnpu-p2-gemm-shapes.md`/`notes/xmnpu-p2-gemm-budget-report.md`；P2 TMA 真机调研证据 `notes/xmnpu-p2-tma-device-evidence.md`（`notes/xmnpu-p2-gemm-ab2b.md` 更新，AB2b 仍阻塞）；Q24 v1.0 发布说明草案 `docs/xmnpu-v1.0-release-notes-draft.md`（未获发布批准）；Q26 文档一致性审计 `notes/xmnpu-v1-docs-consistency-audit.md`（只读审计，8 项问题）。
>
> **测试（主机）**：QA **26/26 PASS 40.0s**；convgen **43/43**；gemm chunking **67/67**；onnx_gemm_rank2_m **46/46**；onnx_matmul_rank2_m **24/24**；onnx_matmul_batch **19/19**；onnx_gemm_transa **63/63**；onnx_gemm_transa_dynamic **23/23**（max_err=0.006886）；LayerNorm NCL1d **82/82**；lowering **311 passed 0 failed**（补只读 symlink `models/prepared`/`models/golden/mnist.npz` 后通过，已清理）。worktree 夹具为主仓只读临时 symlink，跑后清理。
>
> **计数（worktree `tools/xmnpu_doc_counts.py --json`，同步后）**：`tools_top_level_py=325`、`notes_md=431`、`notes_top_level_files=434`；`sdk_xmnpu.tracked count=893 file_bytes=22223629`（commit 前 tracked 基线；本批新增 sdk 文件 commit 后将增加）、`sdk_xmnpu.disk count=900 file_bytes=22308285`、`sdk_xmnpu.du du_bytes=22353029`（disk/du 含本地未跟踪项，仅 tracked 为 git 口径；commit/ff 后以 main 实测为准）。Q26 P5 校准：`notes/xmnpu-v1-acceptance.md` Round109 计数 417/420/880 → 418/421/881（532a825 实测校准来源）。**仅主机/离线，未触设备/adb/su/NPU/重启；不 push；验收口径与结论不变（Path C）；不得写 device proven**。AB2b 仍阻塞；Q24 草案未获发布批准。详见 `notes/xmnpu-p3-sdk-sync-20261228-r111.md`、`notes/xmnpu-p2-gemm-shapes.md`、`notes/xmnpu-p2-tma-device-evidence.md`、`notes/xmnpu-v1-docs-consistency-audit.md`、`notes/xmnpu-toolchain-status.md` §165。

## 2026-12-28 Round 110 Q18 LayerNorm NCL1d + P3 preflight budget=0 + 契约测试 + P4 矩阵/设备审计/性能协议+工具 批次集成 + 文档/SDK 同步（host-only）

> 最新状态：Round 110（`ice/batch-r110`，基线 `532a825` = Round 109；保留 Round80–R109 全部内容）：按顺序 cherry-pick 7 提交（1 处冲突）→ `adcc5a8`←`88e6f80`←`9697c0b`←`d77bbc3`←`35ae838`←`3cea7da`←`dd544fa`（源 aec83ec/bc4cbfc/2da7ef1/c9c55c7/ab50f39/83c9905/66018fa）。冲突仅 `tools/test_xmnpu_runner_preflight.py`（Q19 budget=0 语义用例 vs P3 源码契约/边界/split-segments 用例）——保留两侧全部测试，未改生产语义/阈值/默认行为。纳入：Q18 rank-3 NCL `[N,C,L]` LayerNormalization 主机 lowering（Stage A）+ 82 项测试（尾轴归约、ncl1d 广播/上下文、D==1 reduce 步长修复；无新 kernel/ELF/runtime/plan ABI）；Q19 preflight `reuse_fd_budget<=0` 视未设置（对齐 runner）/负值拒绝；P3 契约测试补强（preflight/lifecycle/bundle/autosplit/guard/split_contract）；Q20 发布矩阵/Q21 host-only 设备可验证性审计/Q22 性能 A/B 协议（只读审计/笔记，Q20 基于 243a8f7/R109 前审计口径，集成时点 532a825+本批，不伪造更新）；Q23 host-only perf A/B 报告工具 `tools/xmnpu_perf_ab.py` + 17 项测试。
>
> **本地适配**：Q18 扩展 rank-1 `[L]` 位置偏置后，`tools/test_xmnpu_onnx_ncl1d_bcast.py` / `tools/test_xmnpu_onnx_ncl1d_maxmin.py` 各 1 条“`C==L` rank-1 fail-closed”负例改为正向接受断言（与 Q18 语义一致）；`C!=L` rank-1 fail-closed 保留。
>
> **测试（主机）**：QA **26/26 PASS 36.1s**；preflight **21 PASS**；autosplit **16/16 OK**（临时只读 symlink `asm_param.elf` 等后通过并清理）；P3 契约 preflight 21/lifecycle 4/4/bundle **53 passed 0 failed**/split_contract **16/16**/guard advisory 4/4；LayerNorm **82/82** + 回归 conv1d 13/0、bn1d 41/0、gap1d 111/0、conv1d_batch 19/0、ncl1d_act 23/0、ncl1d_bcast 35/0、ncl1d_bcast_pos 40/0、ncl1d_maxmin 80/0、ncl1d_resize 36/0、ncl1d_softmax 25/0、ncl1d_softmax_axis2 32/0；`test_xmnpu_perf_ab.py` **17/17 OK**；lowering **311 passed 0 failed**（补只读 symlink mac-analysis kernels/tileir 后）；IR **36/36**。夹具均主仓只读临时 symlink，跑后清理。
>
> **计数（最终 main 实测，`tools/xmnpu_doc_counts.py --json`）**：`tools_top_level_py=323`、`notes_md=426`、`notes_top_level_files=429`；`sdk_xmnpu.tracked count=893 file_bytes=22122530`、`sdk_xmnpu.disk count=1625 file_bytes=300535893`、`sdk_xmnpu.du du_bytes=300605355`（disk/du 含本地未跟踪项，仅 tracked 为 git 口径）。**仅主机/离线，未触设备/adb/su/NPU/重启；不 push；验收口径与结论不变（Path C）；不得写 device proven**。详见 `notes/xmnpu-p3-sdk-sync-20261228-r110.md`、`notes/xmnpu-p1-layernorm-ncl1d.md`、`notes/xmnpu-p3-preflight-budget-zero.md`、`notes/xmnpu-p3-split-contracts.md`、`notes/xmnpu-v1-release-matrix.md`、`notes/xmnpu-host-only-device-verify-audit.md`、`notes/xmnpu-v1-perf-ab-protocol.md`、`notes/xmnpu-perf-ab-tool.md`、`notes/xmnpu-toolchain-status.md` §164。

## 2026-12-28 Round 109 Q16/Q17 NCL1d maxmin+softmax(axis=2) + P2 codegen/row_fallback/TMA evidence + P3 runner audit 批次集成 + 文档/SDK 同步（host-only）

> 最新状态：Round 109（`ice/batch-r109`，基线 `243a8f7` = main；保留 Round80–R108 全部内容）：按顺序 cherry-pick 7 提交无冲突 → `25a3872`←`1913df8`←`3b5965b`←`7243d2a`←`da680a5`←`748711b`←`a0135b8`（源 86d3f3f/6d1d8e6/f77b802/bb0a55b/9e941e4/4ca4125/9b79ceb）。diff vs `243a8f7` 恰 12 files +2289/-26（`tools/xmnpu_lowering.py` +118/-26；新增 maxmin/softmax_axis2/p2_tma_checker/p2_rowfallback_evidence 测试与 6 笔记；`tools/test_xmnpu_onnx_ncl1d_softmax.py` +35）；IR registry 87、`LOWERING_OPS` 49 不变；无新 kernel/ELF/runtime/plan ABI/guard/preflight/阈值/默认行为/模型注册表结论改动。
>
> **Q16（P1，主机 lowering，Stage A）**：rank-3 NCL `[N,C,L]` f16 逐点 Max/Min 已由既有通用 `_lower_elementwise` 路径覆盖，**无 lowering 代码改动**。`tools/test_xmnpu_onnx_ncl1d_maxmin.py` **80/80 PASS**（max err numpy=0.010704 / onnx=0.010702，ATOL=2e-2）；覆盖同 shape 动态 NCL operand、标量/`[C,1]`/`[1,C,1]`/`[C,L]`/`[1,C,L]`/`[1,1,L]`/`[N,C,1]`(N>1) 常量广播、variadic 3 输入、Conv1d→Max/Min→Relu/Add/BN1d 链、非对齐 C padding 零填充（`pad_absmax=0.0`）、负例 fail-closed 与 rank-4/rank-3 NLC/rank-2 回归。**仅主机 interpret 对拍，未真机验证，不得写 device proven。**
>
> **Q17（P1，主机 lowering，Stage A）**：rank-3 NCL Softmax `axis=2`/`-1`（长度轴 L）。`_lower_softmax_ncl_axis2`：per-(n,c) `copy2d` 跨步收集到连续 scratch `[N*C,cpL]` → `softmax_f16(rows=N*C,cols=L,cp=cpL)`（max-shift+exp clamp）→ per-(n,c) `copy2d` 跨步写回 physical `[N,1,L,Cp]`；`_copy2d` 新增可选 `out_bytes`（零初始化输出）；NCL 分支 `axis==2` 分派，`axis==1`（C）既有路径不变；**未新增 kernel/ELF/plan ABI**。fail-closed：`axis=0`(N)→`E_LOWERING`、越界 axis→`E_ATTR_VALUE`/`E_LOWERING`、超限 `rows=N*C>60000`/`cols=L>65535`/`Cp>65535`/`rows>32768`；NLC rank-3 `axis=2`/rank-2/4/5 不变。`tools/test_xmnpu_onnx_ncl1d_softmax_axis2.py` **32/32 PASS**（max err 0.001510，ATOL=2e-2）；`tools/test_xmnpu_onnx_ncl1d_softmax.py` **25/25 PASS**（含 axis=2 正例与原 axis=1 回归）。**仅主机/离线，未真机验证，不得写 device proven。**
>
> **P2/P3 离线证据（无代码行为变更）**：P2 codegen 审计笔记；row_fallback GC 离线闭环证据 `tools/test_xmnpu_p2_rowfallback_gc_evidence.py` **PASS 3 cases, 0 failures**（wrapper 结构一致性/guard/preflight SHA 登记一致，GC wrapper 本体 device NOT RUN/证据映射 only）；TMA 字段证据检查器 `tools/check_xmnpu_p2_tma_field_evidence.py`（`ok=true, required_sources=16, ab2a_elf_sha256=7cca64e1..., ab2a_plan_sha256=ac50c5c5..., runner_has_tma_desc_builder_only=true, f00_f10_semantics_decoded=false, b_box8_derivable_from_repo_evidence=false, ab2b_blocked=true`，AINR 样本仍不可审计）；P3 runner 常驻/异步流水离线审计笔记（既有证据复述，非本轮真机复测）。
>
> **测试（主机）**：maxmin 80、softmax_axis2 32、softmax 25、lowering 311、IR 36（2.18s）、p2_rowfallback_gc_evidence PASS 3 cases、tma checker ok、conv1d 13、conv1d_batch 19、ncl1d_act 23、transpose_ncl1d 78（MAX_ERR=0.017662）、`artifacts/xmnpu/qa/run_local_tests.py` **26/26 PASS, total 36.5s, FAILS: []**（fixtures 临时只读 symlink 后清理）。计数（最终 main 实测，`tools/xmnpu_doc_counts.py --json`）：根 `tools/*.py` **319**、根 `notes/*.md` **418** / `notes/` 顶层 **421** 文件、`git ls-files sdk/xmnpu` **881** files（基线 870 + 11：4 新工具/测试 + 3 同步/镜像笔记）；字节见 `notes/xmnpu-p3-sdk-sync-20261228-r109.md` §5。**仅主机/离线，未触设备/adb/su/NPU/重启；不 push；验收口径与结论不变（Path C）；不得写 device proven**。详见 `notes/xmnpu-p3-sdk-sync-20261228-r109.md`、`notes/xmnpu-p1-ncl1d-maxmin.md`、`notes/xmnpu-p1-ncl1d-softmax-axis2.md`、`notes/xmnpu-p2-codegen-audit.md`、`notes/xmnpu-p2-rowfallback-closure.md`、`notes/xmnpu-p2-tma-field-evidence.md`、`notes/xmnpu-p3-runner-audit.md`、`notes/xmnpu-toolchain-status.md` §163。

## 2026-12-28 Round 108 Q15 P1 rank-3 Transpose NCL `[N,C,L]` ↔ NLC `[N,L,C]`（`perm=[0,2,1]`）零拷贝逻辑重标注集成 + 文档/SDK 同步（host-only）

> 最新状态：Round 108（`flash/integrate-r108`，基线 `0ffa1d7` = Round 107 同步提交；保留 Round80–R107 全部内容，含 R107 Q14 rank-4 NCHW Pad edge/nonzero、R106 Q13 rank-3 NCL Pad edge/nonzero、R105 Q12 ReduceProd、R104 Q11 Reduce、R103 Q10 InstanceNormalization、R102 动态 Gemm `transA=1`、R101 Q8 计数工具与 ULP smoke 修复）：源分支 `qwen/transpose-ncl1d @ 414f3f7`（基线 `e2df43f` = Round 106 同步提交，未含 R107 同步），仅 cherry-pick `414f3f7` → `840a0fb`（4 files +616/-3，无冲突，未带源分支基线历史）；Round108 测试适配 `480ae98`（`tools/test_xmnpu_onnx_gmp1d.py` +33/-14：旧负例 `neg rank3 swap view` 随 Q15 失效，改为同位置正例数值校验，76/76）；代码/测试 diff vs `0ffa1d7` 恰 **5 files +649/-17**（`tools/xmnpu_lowering.py` +77、`tools/test_xmnpu_lowering.py` +6/-3（Q15 已将 `transpose_nlc_nonlast_rejected` 改为 `perm=[2,1,0]`）、新建 `tools/test_xmnpu_onnx_transpose_ncl1d.py` 420 行（78 项）、`tools/test_xmnpu_onnx_gmp1d.py` +33/-14、新建 `notes/xmnpu-p1-ncl1d-transpose.md` 113 行）；IR registry 87、`LOWERING_OPS` 49 不变；无新 kernel/ELF/runtime/plan ABI/guard/preflight/阈值/默认行为改动。
>
> **能力（rank-3 Transpose NCL ↔ NLC，仅主机 lowering/interpret，Stage A）**：ONNX `Transpose`（opset 13–17）rank-3 **NCL `[N,C,L]` ↔ NLC `[N,L,C]`**、`perm=[0,2,1]`、f16 静态，**零拷贝逻辑重标注**：核心不变量 NCL 物理 NHWC `[N,1,L,Cp]`（`Cp=align16(C)`）与 NLC 物理 `[N,L,Cp]` 逐字节相同（`N*1*L*Cp == N*L*Cp`），仅改写 ready 元数据（`logical_shape`/`logical_layout`/`physical_shape`/`physical_layout`/`ncl1d`/`ncl_logical_shape`），不生成 copy2d/gather 节点；新增助手 `_transpose_ncl_to_nlc`/`_transpose_nlc_to_ncl`，`_lower_transpose` 三处早退接线，`stats["transpose_ncl_nlc"]` 计数；NLC→NCL 输出 NHWC `[N,1,L,Cp]`，NCL→NLC 输出 linear `[N,L,Cp]`；下游 Softmax/Conv1d/Relu/Add 链可用；rank-4 NCHW/NHWC/NLC、rank-2 Transpose 行为逐字节不变。
>
> **fail-closed**：NLC 输入非 `perm=[0,2,1]`（如 `[2,1,0]`/`[1,2,0]`）、非 f16、动态 shape、rank-4 NHWC 配 rank-3 perm、其他 rank/perm/布局 → `E_LOWERING`/`E_DTYPE`/`E_DYNAMIC_SHAPE`；不静默降级/错算。**限制**：仅 rank-3、仅 `perm=[0,2,1]`、仅 f16 静态；零拷贝依赖 NCL/NLC 物理布局不变量（若未来改物理布局须同步更新）；仅主机 `interpret` 对拍，**未真机验证，不得写 device proven**；未做训练/反向/动态 shape/多输出。
>
> **测试（主机）**：`tools/test_xmnpu_onnx_transpose_ncl1d.py` **78/78 PASS**（独立 numpy 参考 + `GC.interpret`，纯 Transpose 数值 0，全用例最大误差 **0.017662**（NCL→NLC 方向 f16 舍入）；覆盖双向、C 对齐/非对齐 Cp=16/32、L 奇偶、N=1/2、roundtrip、下游 Softmax/Conv1d/Relu/Add 链、IO 契约、负例全 fail-closed）；`tools/test_xmnpu_lowering.py` **311/311**（`transpose_nlc_nonlast_rejected` 改为 `perm=[2,1,0]`）；`tools/test_xmnpu_ir.py` **36/36**；`tools/test_xmnpu_onnx_gmp1d.py` **76/76**（适配后）；主机回归 **38 测试脚本 + `py_compile` + QA 26/26 全 RC=0**（TMPDIR `.tmp_flash_r108`，QA 38.1s；`ulp_report` worktree 23/23 条件 SKIP、main 真实 npz 23/23）。
>
> **计数（最终 main 实测）**：根 `tools/*.py` **315**、根 `notes/*.md` **410** / `notes/` 顶层 **413** 文件、`git ls-files sdk/xmnpu` **870** files（基线 867 + 3）；字节见 `notes/xmnpu-p3-sdk-sync-20261228-r108.md` §6。**仅主机/离线，未触设备/adb/su/NPU/重启；不 push；验收口径与结论不变（Path C）；不得写 device proven**。详见 `notes/xmnpu-p3-sdk-sync-20261228-r108.md`、`notes/xmnpu-p1-ncl1d-transpose.md`、`notes/xmnpu-toolchain-status.md` §162。

## 2026-12-28 Round 107 Q14 P1 rank-4 NCHW `[N,C,H,W]` Pad 主机 lowering 扩展 `mode=edge` 与 `constant_value!=0`（仅空间 H/W）集成 + 文档/SDK 同步（host-only）

> 最新状态：Round 107（`flash/integrate-r107`，基线 `e2df43f` = Round 106 同步提交；保留 Round80–R106 全部内容）：源分支 `qwen/pad-rank4` 提交 `5cf5bbb`（基于 `74ab676` = Round 105 校准提交，未含 R106 同步），仅 cherry-pick `5cf5bbb` → `0574cfc`（无冲突，未带源分支基线历史）；Round107 测试适配 `216e5f3`（`tools/test_xmnpu_onnx_pad1d_modes.py` +14/-11：旧 rank-4 edge/nonzero 整体拒绝负例改为 N pad（edge）/C pad（nonzero）两类 `E_LOWERING` 负例并修正输出 shape）；代码/测试 diff vs `e2df43f` 恰 6 files +620/-23（`tools/xmnpu_lowering.py` +51/-5、`tools/xmnpu_ops.py` +84、`tools/test_xmnpu_lowering.py` +8/-7、新建 `tools/test_xmnpu_onnx_pad_rank4_modes.py` 378 行（49 项）、新建 `notes/xmnpu-p1-pad4d-modes.md` 85 行、`tools/test_xmnpu_onnx_pad1d_modes.py` +14/-11）；IR registry 87、`LOWERING_OPS` 49 不变；无新 kernel/ELF/runtime/plan ABI/guard/preflight/阈值/默认行为改动。
>
> **能力（rank-4 NCHW Pad，仅主机 lowering/interpret，Stage A）**：ONNX `Pad`（opset 13–17 推理）rank-4 **NCHW** `[N,C,H,W]` f16、静态 shape、`pads` 长度 8 `[n0,c0,h0,w0,n1,c1,h1,w1]`，仅**空间 H/W 正 pad、N/C pad=0** 扩展：①`mode="edge"` 经新增主机 interpret 原语 `xmnpu_ops.pad_edge`/`pad_edge_f16`（`_edge_map(o)=clamp(o-left,0,dim-1)`；`_expand_pad_edge` 复用既有 gather 列块 K≤32 + copy2d，要求 C%8==0；不入设备 ELF）；②`mode="constant"` 且 `constant_value!=0`：`_materialize_scalar(cvf, OH*OW*Cp)` 常量缓冲，逐 N 用 copy2d 填四边空间条带，内部有效区由既有 copy2d 拷贝，通道 padding `[C,Cp)` 保持 0；`constant_value==0`/`reflect` 与 rank-4 既有 zero-init copy2d 路径逐字节不变；rank-3 NCL 分支（R106）未触碰。
>
> **fail-closed**：edge/cval 带 N/C pad、非有限 cv → `E_LOWERING`；负 pads → importer `E_ATTR_VALUE`；mode=linear/其他、reflect 带 N/C pad、rank-5、非 f16、动态 shape → 结构化拒绝（`E_LOWERING`/`E_ATTR_VALUE`/`E_SHAPE_INFER`/`E_DTYPE`）。**重要限制**：ONNX opset 13–17 不接受 `constant_value` 属性（onnx 1.24.0 checker 与 importer `check_attrs(("mode","pads","value"))` 均拒绝），非零常量须用 **cv 输入（input 2，scalar 常量张量，dtype 匹配）或 legacy `value` 属性**且跳过 checker（`use_checker=False`）；仅 H/W 轴（N/C pad 必须 0）、正 pad、静态 f16；**仅主机 lowering（`interpret` 对拍），未真机验证，不得写 device proven**。
>
> **测试（主机）**：`tools/test_xmnpu_onnx_pad_rank4_modes.py` **49/49 PASS**（独立 numpy f16 参考、无 ONNX ReferenceEvaluator 依赖；全用例最大误差 **0.000976562**（链式 Conv2D f16 舍入；纯 pad 0），TOL_PAD=1e-6/TOL_CHAIN=1e-2）；`tools/test_xmnpu_lowering.py` **311/311**；`tools/test_xmnpu_onnx_pad1d_modes.py` **120/120**（0.009470）；`tools/test_xmnpu_onnx_pad1d.py` **65/65**；主机回归 **36 测试脚本 + py_compile + QA 26/26 全 RC=0**（TMPDIR `.tmp_flash_r107`，QA 39.7s；`ulp_report` worktree 23/23 条件 SKIP、main 真实 npz 23/23）。
>
> **计数（最终 main 实测）**：根 `tools/*.py` **314**、根 `notes/*.md` **408** / `notes/` 顶层 **411** 文件、`git ls-files sdk/xmnpu` **867** files（基线 864 + 3）；字节见 `notes/xmnpu-p3-sdk-sync-20261228-r107.md` §6。**仅主机/离线，未触设备/adb/su/NPU/重启；不 push；验收口径与结论不变（Path C）；不得写 device proven**。详见 `notes/xmnpu-p3-sdk-sync-20261228-r107.md`、`notes/xmnpu-p1-pad4d-modes.md`、`notes/xmnpu-toolchain-status.md` §161。

## 2026-12-28 Round 106 Q13 P1 rank-3 NCL `[N,C,L]` Pad 主机 lowering 扩展 `mode=edge` 与 `constant_value!=0`（仅 L 轴）集成 + 文档/SDK 同步（host-only）

> 最新状态：Round 106（`flash/integrate-r106`，基线 `74ab676` = Round 105 校准提交；保留 Round80–R105 全部内容）：源分支 `qwen/pad-edge-const @ 80785a3`（父 `93e4195` = Round 104 校准提交，已在 main；源分支未含 R105 同步），仅 cherry-pick `80785a3`，无冲突 → `09f192f`；diff vs `74ab676` 恰 4 files +666/-29（`tools/xmnpu_lowering.py` +90/-18、`tools/test_xmnpu_onnx_pad1d.py` +9/-7、新建 `tools/test_xmnpu_onnx_pad1d_modes.py` 492 行（120 项）、`notes/xmnpu-p1-pad1d.md` +75/-4）；IR registry 87、`LOWERING_OPS` 49 不变；无新 ELF/ABI/guard 改动。rank-3 NCL `[N,C,L]` Pad（ncl1d lifted，物理 `NHWC [N,1,L,Cp]`）仅 L 轴扩展 `mode="edge"`（`edge_idx=[0]*pl0+arange(L)+[L-1]*pl1`，`_EDGE_K_MAX=32` 分 band 复用 `gather` + 逐 batch `copy2d`，`N>60000 or bands*(N+1)>4096` fail-closed）与 `mode="constant"` 且 `constant_value!=0`（`_materialize_scalar` 常量缓冲逐 batch `copy2d` 仅写有效通道 C，`N>4096 or pl0+pl1>65535` fail-closed）；`constant_value==0`/`reflect`/rank-4/NLC/rank-2 行为不变，edge/nonzero 带 N/C pad 及 rank-4/NLC/rank-2/rank-5/f64 等 fail-closed。测试：`pad1d_modes` **120/120 PASS**（最大误差 0.009470）、`pad1d` 65/65；主机回归 30 脚本 + py_compile + QA 26/26 全 RC=0（TMPDIR `.tmp_flash_r106`）。计数（最终 main 实测）：根 `tools/*.py` 313、根 `notes/*.md` 406 / `notes/` 顶层 409 文件、`git ls-files sdk/xmnpu` 864 files；字节见 `notes/xmnpu-p3-sdk-sync-20261228-r106.md` §6。**仅主机/离线，未触设备/adb/su/NPU/重启；不 push；验收口径与结论不变（Path C）；不得写 device proven**。详见 `notes/xmnpu-p3-sdk-sync-20261228-r106.md` 与 `notes/xmnpu-p1-pad1d.md` §7–§8、`notes/xmnpu-toolchain-status.md` §160。

## 2026-12-28 Round 105 Q12 P1 rank-3 NCL `[N,C,L]` 长度轴 ReduceProd 主机 lowering 集成 + 文档/SDK 同步（host-only）

> 最新状态：Round 105（`flash/integrate-r105`，基线 `93e4195` = Round 104 校准提交；保留 Round80–R104 全部内容）：源分支 `qwen/reduceprod-ncl1d@f0c6223`（父 `8a6af50` = Q11 源提交，基线 `6e0a8f5` = Round 102 同步提交，已在 main；源分支未含 R104），**仅 cherry-pick `f0c6223`**；与 R104 后文件有 2 处内容冲突（`tools/xmnpu_lowering.py` 的 `LOWERING_OPS["ReduceProd"]` 行与旧 `ReduceProd` fail-closed；`notes/xmnpu-p1-ncl1d-reduce.md` 末尾 R104 记录区），解决后取 Q12 内容并保留 R103 `InstanceNormalization` 行/R104 记录/Q11 全部内容 → 提交 `c82736e`；未带源分支基线历史；diff vs `93e4195` 恰 4 files +760/-42（`tools/xmnpu_lowering.py` +8/-9、`tools/test_xmnpu_onnx_reduce_ncl1d.py` +12/-3、新建 `tools/test_xmnpu_onnx_reduceprod_ncl1d.py` 679 行/171 项、`notes/xmnpu-p1-ncl1d-reduce.md` +61/-30）；`LOWERING_OPS` 49、IR registry 87 不变；未改 `xmnpu_ir.py`/importer/registry/reduce 原语 `xmnpu_ops.reduce`/内核库/ELF/ABI/guard/preflight/阈值/默认行为/模型注册表结论；R104 Q11 长度轴 ReduceMean/Sum/Max/Min（`reduce_ncl1d` 460/460）、R103 `InstanceNormalization`（`in1d` 45/45）、R102 动态 Gemm `transA=1`（`gemm_transa` 63/63、`gemm_transa_dynamic` 23/23 worst `max_err=0.006886`）全部内容与行为保留。
>
> **能力（rank-3 NCL length-axis ReduceProd，仅主机 lowering/interpret，Stage A）**：ONNX `ReduceProd`（opset 13–17）rank-3 **NCL** `[N,C,L]`（ncl1d lifted，物理 `NHWC [N,1,L,Cp]`，`Cp=align16(C)`）**长度轴** `axes=[2]`/`[-1]`、`keepdims=0/1`，f16 输出、f32 累乘、静态 shape、N≥1/C≥1/L≥1；复用 Q11 既有 `ncl1d` 分支与 `xmnpu_ops.reduce(..., "prod", outer=N, D=L, inner=Cp, dtype="f16")` 调用，与 Mean/Sum/Max/Min 及 rank-3 NCL GlobalMaxPool 同一原语；`keepdims=1` → 逻辑 `[N,C,1]`（ncl1d，物理 `[N,1,1,Cp]`），`keepdims=0` → 逻辑 `[N,C]` rank-2 NC（物理 `[N,Cp]`，IO 只读 `:C`，padding 不泄入）；**padding 安全关键**：`reduce_f16` 的 `_reduce_rows_inner`（`tools/xmnpu_ops.py:490`）按列独立归约，padding 列零输入只产生不暴露的 padding 输出列（乘积 0），有效通道 `:C` 只读有效输入列、不被 padding 污染（通道轴 prod 仍要求 `C%16==0`）；Q11 的 `mode == "prod"` fail-closed 移除，`na != {2}` 诊断文案改 `for mean/sum/max/min/prod`，docstring 补 prod 按列独立说明；`LOWERING_OPS["ReduceProd"]` strategy 文案追加 `rank-3 NCL length axis {2} (keepdims 0/1)`；**无新 kernel/ELF/runtime/plan ABI/guard/preflight/阈值/默认行为变更**；rank-4 NCHW / rank-3 NLC / rank-2 NC Reduce 与 GAP/GMP、Q11 Mean/Sum/Max/Min 不变。
>
> **fail-closed**：空/全轴（omitted）ncl1d rank-3、`na != {2}`（C 轴 `{1}`、N 轴 `{0}`、多轴）、lifted buffer layout/rank/H/W/C/Cp 不符、`inner > MAX_DIM` → `E_LOWERING`；非 f16 `E_LOWERING`/`E_DTYPE`；动态 shape `E_DYNAMIC_SHAPE`/`E_GRAPH`；越界 axes `E_ATTR_VALUE`/`E_SHAPE_INFER`；不静默降级/错算。
>
> **限制**：仅长度轴 `{2}`/`{-1}`、仅 f16 静态、ReduceProd f32 累乘+f16 输出（IEEE 溢出→inf、下溢→0）、NCL 输入须来自 1-D 生产者（Conv1d/BN1d lift 的 ncl1d rank-4 buffer）；`keepdims=0` 输出 rank-2 NC；仅 Stage A 主机 lowering（`interpret` 对拍），**未真机验证，不得写 device proven**；未做训练/反向/动态 shape/多输出；无新 ELF/kernel/ABI。
>
> **测试（主机）**：`tools/test_xmnpu_onnx_reduceprod_ncl1d.py` **171/171 PASS**（独立显式 per-(n,c) 循环 numpy fp64 乘积参考，不依赖 ONNX Runtime；opset 13；覆盖 N=1/2、C=5/8/16/17、L=1/3/7/33、keepdims 0/1、`axes=[-1]` 等价、全零/负值/大值（f16 溢出 inf）/下溢 0、BN1d(identity/随机仿射)→ReduceProd、Conv1d(k=1/一般)→ReduceProd→Relu/Add rank-2 常量、BN1d→ReduceProd→Relu、IO 契约/channel_pad、padding 非污染断言、负例 9 项；全用例最大误差 **0.0256348**（`bn_rand_prod_n2_c5_l33_kd1`，f16 舍入，非 bug；conv_add 0.000291377、conv_relu_prod 0.000357896、large_val 0、zero_prod 0.000469565））；旧测试 `tools/test_xmnpu_onnx_reduce_ncl1d.py` 更新（`neg ReduceProd` 改断言 C 轴 `{1}` 仍拒绝）后仍 **460/460 PASS**。全量主机回归 **52 条目（51 测试脚本 + py_compile）+ QA 26/26 全 RC=0**（详见 `notes/xmnpu-p3-sdk-sync-20261228-r105.md` §5）；`ulp_report` 23/23、`ulp_accum`/`ulp_phase1` PASS。
>
> **验收口径/结论不变**：验收 2 PASS（Path C 口径）、验收 3/4 PARTIAL；Gate M1 PASS；Gate M4 项1 PASS 项2/3/4 PARTIAL；真实模型真机 17 = 15 f16 + 2 int8、5 合成非 CNN 单列、tinyyolov3 非目标。**仅主机/离线，未触设备/adb/su/NPU/重启；不 push；不得写 device proven。**
>
> 文档/SDK：`notes/xmnpu-p3-sdk-sync-20261228-r105.md`（Round 105 同步记录）、`notes/xmnpu-toolchain-status.md` §159、`notes/xmnpu-v1-acceptance.md` 顶部 Round105 注（口径不变）、`notes/xmnpu-p1-ncl1d-reduce.md` 集成记录、根 `README.md` Round 105 节、`notes/xmnpu-p4-doc-count-tool.md` 快照；SDK 镜像新增 `tools/test_xmnpu_onnx_reduceprod_ncl1d.py`、`notes/xmnpu-p3-sdk-sync-20261228-r105.md`，更新 `tools/xmnpu_lowering.py`、`tools/test_xmnpu_onnx_reduce_ncl1d.py`、`notes/xmnpu-p1-ncl1d-reduce.md`、`notes/xmnpu-toolchain-status.md`、`notes/xmnpu-v1-acceptance.md`、`notes/xmnpu-p4-doc-count-tool.md`、本 README 与 CHANGELOG。

## 2026-12-28 Round 104 Q11 P1 rank-3 NCL `[N,C,L]` 长度轴 ReduceMean/Sum/Max/Min 主机 lowering 集成 + 文档/SDK 同步（host-only）

> 最新状态：Round 104（`flash/integrate-r104`，基线 `1bd8b47` = Round 103 校准提交；保留 Round80–R103 全部内容）：源分支 `qwen/reduce-ncl1d-l@8a6af50`（基线 `6e0a8f5` = Round 102 同步提交，已在 main；源分支未含 R103），**仅 cherry-pick `8a6af50`** → 提交 `2fff43a`，自动合并无冲突、未带源分支基线历史；diff vs `1bd8b47` 恰 3 files +822/-5（`tools/xmnpu_lowering.py` +65/-5、新建 `tools/test_xmnpu_onnx_reduce_ncl1d.py` 641 行/460 项、新建 `notes/xmnpu-p1-ncl1d-reduce.md` 121 行）；未改 `xmnpu_ir.py`/importer/registry/内核库/ELF/ABI/guard/preflight/阈值/默认行为/模型注册表结论；`LOWERING_OPS` 49、IR registry 87 不变；R103 InstanceNormalization rank-3 NCL 1-D（in1d 45/45）与 R102 动态 Gemm `transA=1`（gemm_transa 63/63、gemm_transa_dynamic 23/23 worst `max_err=0.006886`）全部内容与行为保留。
>
> **能力（rank-3 NCL length-axis Reduce，仅主机 lowering/interpret，Stage A）**：ONNX `ReduceMean/ReduceSum/ReduceMax/ReduceMin`（opset 13–17）rank-3 **NCL** `[N,C,L]`（ncl1d lifted，物理 `NHWC [N,1,L,Cp]`，`Cp=align16(C)`）长度轴 `axes=[2]`/`[-1]`、`keepdims=0/1`，f16、静态 shape、N≥1/C≥1/L≥1；**复用既有 `xmnpu_ops.reduce`**（`outer=N, D=L, inner=Cp`），与 rank-3 NCL GlobalMaxPool 同一原语；`keepdims=1` → 逻辑 `[N,C,1]`（ncl1d，物理 `[N,1,1,Cp]`，`ncl_logical_shape=(N,C,1)`、`_logical_override=(N,C,1,1)`）；`keepdims=0` → 逻辑 `[N,C]` rank-2 NC（物理 `[N,Cp]`，IO 只读 `:C`，padding 不泄入）；**Mean/Sum/Max/Min 四算子全部支持**；`_lower_reduce` 新增 `elif rank == 3 and r.get("ncl1d")` 分支，入口 rank-3 解包按 `ncl1d` 区分 NCL/NLC；`LOWERING_OPS` 四条 reduce strategy 文案追加 "rank-3 NCL length axis {2} (keepdims 0/1)"；**无新 kernel/ELF/runtime/plan ABI/guard/preflight/阈值/默认行为变更**；rank-4 NCHW / rank-3 NLC / rank-2 NC Reduce 与 GlobalAveragePool/GlobalMaxPool 不变。
>
> **fail-closed**：空 axes/全轴（omitted）ncl1d rank-3、`na != {2}`（C 轴 `{1}`、N 轴 `{0}`、多轴）、ReduceProd（padding 零污染乘积）、lifted buffer layout/rank/H/W/C/Cp 不符、`inner > MAX_DIM` → `E_LOWERING`；非 f16 `E_LOWERING`/`E_DTYPE`；动态 shape `E_DYNAMIC_SHAPE`/`E_GRAPH`；越界 axes `E_ATTR_VALUE`/`E_SHAPE_INFER`；不静默降级/错算。
>
> **限制**：仅长度轴 `{2}`/`{-1}`、仅 f16 静态、NCL 输入须来自 1-D 生产者（Conv1d/BN1d lift 的 ncl1d rank-4 buffer）；`keepdims=0` 输出 rank-2 NC；仅 Stage A 主机 lowering（`interpret` 对拍），**未真机验证，不得写 device proven**；未做训练/反向/动态 shape/多输出；无新 ELF/kernel/ABI。
>
> **测试（主机）**：`tools/test_xmnpu_onnx_reduce_ncl1d.py` **460/460 PASS**（独立显式 per-(n,c) 循环 numpy fp32 参考，mean/sum float64 累加、max/min NaN 传播，opset 13；N=1/2、C=5/8/16/17、L=1/3/7/33、keepdims 0/1、四算子、BN1d→Reduce、Conv1d→Reduce→Relu/Add、axes=[-1] 等价、NaN 传播、IO 契约、padding 非污染、负例 9 项；全用例最大误差 **0.00446606**（conv_add）；分项 max 0.000488/0.00238/0/0.000513/0.00162/0.000932/0.000629/0.000528/0.000316/0.000374/8.26e-05）。全量主机回归 **52 条目（51 测试脚本 + py_compile）+ QA 26/26 全 RC=0**（详见 `notes/xmnpu-p3-sdk-sync-20261228-r104.md` §5）；`ulp_report` 23/23、`ulp_accum`/`ulp_phase1` PASS。
>
> **验收口径/结论不变**：验收 2 PASS（Path C 口径）、验收 3/4 PARTIAL；Gate M1 PASS；Gate M4 项1 PASS 项2/3/4 PARTIAL；真实模型真机 17 = 15 f16 + 2 int8、5 合成非 CNN 单列、tinyyolov3 非目标。**仅主机/离线，未触设备/adb/su/NPU/重启；不 push；不得写 device proven。**
>
> 文档/SDK：`notes/xmnpu-p3-sdk-sync-20261228-r104.md`（Round 104 同步记录）、`notes/xmnpu-toolchain-status.md` §158、`notes/xmnpu-v1-acceptance.md` 顶部 Round104 注（口径不变）、`notes/xmnpu-p1-ncl1d-reduce.md` 集成记录、根 `README.md` Round 104 节、`notes/xmnpu-p4-doc-count-tool.md` 快照；SDK 镜像新增 `tools/test_xmnpu_onnx_reduce_ncl1d.py`、`notes/xmnpu-p1-ncl1d-reduce.md`、`notes/xmnpu-p3-sdk-sync-20261228-r104.md`，更新 `tools/xmnpu_lowering.py`、`notes/xmnpu-toolchain-status.md`、`notes/xmnpu-v1-acceptance.md`、`notes/xmnpu-p4-doc-count-tool.md`、本 README 与 CHANGELOG。

## 2026-12-28 Round 103 Q10 P1 InstanceNormalization rank-3 NCL（1-D）主机 lowering 集成 + 文档/SDK 同步（host-only）

> 最新状态：Round 103（`flash/integrate-r103`，基线 `6e0a8f5` = Round 102 同步提交；保留 Round80–R102 全部内容）：源分支 `qwen/instancenorm1d@f9d91de`（基线 `2b59136` = Round 101 校准提交，已在 main；源分支未含 R102），**仅 cherry-pick `ca1d7e2`（lowering）与 `f9d91de`（tests+notes）** → 提交 `5d8b0b2`、`c7e027b`，自动合并无冲突、未带源分支基线历史；diff vs `6e0a8f5` 恰 3 files +970/-30（`tools/xmnpu_lowering.py` +172/-30、新建 `tools/test_xmnpu_onnx_instancenorm1d.py` 694 行/45 项、新建 `notes/xmnpu-p1-ncl1d-instancenorm.md` 104 行）；未改 `xmnpu_ir.py`/importer/registry/内核库/ELF/ABI/guard/preflight/阈值/默认行为/模型注册表结论；`LOWERING_OPS` 49、IR registry 87 不变；R102 动态 Gemm `transA=1` 全部内容与行为保留（gemm_transa 63/63、gemm_transa_dynamic 23/23 worst `max_err=0.006886`）。
>
> **能力（InstanceNormalization rank-3 NCL 1-D，仅主机 lowering/interpret，Stage A）**：ONNX `InstanceNormalization`（opset 13–17 推理）rank-3 **NCL** `[N,C,L]`（1-D，H=1）f16、静态 shape、单输出、`scale`/`B` 常量 rank-1 `[C]`（dtype 与输入一致）、`epsilon` 默认 1e-5；输出逻辑 `[N,C,L]`、物理 `NHWC [N,1,L,Cp]`（`Cp=align16(C)`）。`_init_state` 的 ncl_lift 消费者元组追加 `InstanceNormalization`（8 者），rank-3 输入 lift 到 rank-4 `[N,C,1,L]` 后在 lifted NHWC buffer 上以 `H=1, W=L` **复用既有 `xmnpu_ops.instance_norm_f16`**（per-(n,c) 归约仅依赖空间维，`H*W=L` 与 1-D 归约一致；实测 rank-3 与 rank-4 物理输出逐位一致 0.0）；提取共享 `_instance_norm_channel_const`（原 rank-4 闭包，错误码/消息不变）、新增 `_ncl_operand_ready_for_in`（接受 lifted rank-4 `[N,C,1,L]` 与 rank-3 GAP 输出 `[N,C,1]`，拒绝 NLC rank-3）与 `_lower_instance_norm_ncl1d`（`out_shape==in_shape`、`N,C,L>=1`、`epsilon` 非有限/`<=0` 拒绝、**超限守卫 `N*L*Cp > 512*65535` → `E_LOWERING`**、ready 注册 `{"rank":4,"N","H":1,"W":L,"C","Cp","logical_shape":(N,C,1,L),"ncl1d":True,"ncl_logical_shape":(N,C,L)}`、`stats["instance_norm_ops"]+=1`）；`_lower_instance_norm` 开头 rank-3 分发，**rank-4 NCHW 路径逐字节不变**；**无新 kernel/ELF/runtime/plan ABI/guard/preflight/阈值/默认行为变更**。transA=0 Gemm/MatMul、legacy IR、Conv/Pool/BN/Reduce 行为不变。
>
> **fail-closed**：rank-2 `E_SHAPE_INFER`（importer）；rank-5、NLC rank-3（hint 改写 NCL）、非 float、非常量 scale/B、epsilon<=0 或非有限、超限 `E_LOWERING`；动态 shape `E_DYNAMIC_SHAPE`/`E_GRAPH`；scale/B 长度 `E_SHAPE_INFER`/dtype `E_DTYPE`；epsilon<0 `E_ATTR_VALUE`；输出 shape 不符 `E_SHAPE_INFER`。
>
> **限制**：仅 Stage A 主机 lowering（`interpret` 对拍），**未真机验证，不得写 device proven**；scale/B 必须常量；NLC rank-3 不支持；C 受 dense-cvt 总量守卫约束；未做训练/反向/动态 shape/多输出。
>
> **测试（主机）**：`tools/test_xmnpu_onnx_instancenorm1d.py` **45/45 PASS**（独立 numpy fp32 参考 + onnx ReferenceEvaluator 对拍，atol/rtol 2e-2，固定种子 20261228；总体最大误差 `3.906e-3`，rank-3 vs rank-4 逐位一致 0.0；正例含 N=1/2、C=5/8/16/17、Cp>C padding、多种 epsilon/L、f16 图输入、极端/负值、Conv1d→IN→Relu/Add/BN1d 链、GAP rank-3→IN（L=1）、IN→IN、pack/unpack；负例覆盖全部门禁）。全量主机回归 **51 条目（50 测试脚本 + py_compile）+ QA 26/26 全 RC=0**（详见 `notes/xmnpu-p3-sdk-sync-20261228-r103.md` §5）；ULP smoke 在 main 真实环境（含 artifacts 多 key npz）**23/23 PASS**，worktree 23/23（1 条件 SKIP），`ulp_accum`/`ulp_phase1` PASS。
>
> **验收口径/结论不变**：验收 2 PASS（Path C 口径）、验收 3/4 PARTIAL；Gate M1 PASS；Gate M4 项1 PASS 项2/3/4 PARTIAL；真实模型真机 17 = 15 f16 + 2 int8、5 合成非 CNN 单列、tinyyolov3 非目标。**仅主机/离线，未触设备/adb/su/NPU/重启；不 push；不得写 device proven。**
>
> 文档/SDK：`notes/xmnpu-p3-sdk-sync-20261228-r103.md`（Round 103 同步记录）、`notes/xmnpu-toolchain-status.md` §157、`notes/xmnpu-v1-acceptance.md` 顶部 Round103 注（口径不变）、`notes/xmnpu-p1-ncl1d-instancenorm.md` 集成记录、根 `README.md` Round 103 节、`notes/xmnpu-p4-doc-count-tool.md` 快照；SDK 镜像新增 `tools/test_xmnpu_onnx_instancenorm1d.py`、`notes/xmnpu-p1-ncl1d-instancenorm.md`、`notes/xmnpu-p3-sdk-sync-20261228-r103.md`，更新 `tools/xmnpu_lowering.py`、`notes/xmnpu-toolchain-status.md`、`notes/xmnpu-v1-acceptance.md`、`notes/xmnpu-p4-doc-count-tool.md`、本 README 与 CHANGELOG。

## 2026-12-28 Round 102 Q9 P1 Gemm `transA=1` 动态 A 主机 lowering 集成 + 文档/SDK 同步（host-only）

> 最新状态：Round 102（`flash/integrate-r102`，基线 `2b59136` = Round 101 校准提交；保留 Round80–R101 全部内容）：源分支 `qwen/gemm-transa-dyn@7f05794`（父 `cacf090` = R99 校准，已在 main；不含 R100/R101），仅 cherry-pick `7f05794` → 提交 `e84533a`，无冲突、未带源分支基线历史；diff vs `2b59136` 恰 3 files +589/-22（`tools/xmnpu_lowering.py` +86/-22、新建 `tools/test_xmnpu_onnx_gemm_transa_dynamic.py` 402 行/23 项、`notes/xmnpu-p1-matmul-batch.md` +101）。未改 `xmnpu_ir.py`/importer/registry/内核库/ELF/ABI/guard/preflight/阈值/默认行为/模型注册表结论；IR registry 87、`LOWERING_OPS` 49 不变。
>
> **能力（动态 A transA=1，仅主机 lowering/interpret）**：Gemm `transA=1` 在原有「A 为常量」基础上新增「A 为动态值」（图输入或上游 op 如 Add/Mul 输出，**f16、静态、rank-2**，逻辑 shape `[K,M]`）× 常量 B `[K,N]`（transB=0）或 `[N,K]`（transB=1）→ 输出 `[M,N]` f16；alpha/beta/C（omit/标量/向量/行/全广播）语义与 transA=0、常量 transA=1 一致。动态 A 先 `_ensure_ready` 取 ready rank-2 buffer（N=K、C=M、Cp=`_align(M)`），lowering 生成**每输出行 1 个 copy2d、共 M 个**，把 A^T 物化为物理 `[M,_align(K)]` f16（零初始化 scratch 保证通道 padding 为 0，并补全 `out_bytes`），随后复用既有 rank-2 Gemm/1x1-conv GEMM 路径；无新 kernel/ELF/runtime/ABI。常量 A 路径、transA=0 Gemm、MatMul、legacy IR 不变。
>
> **fail-closed**：动态 A 非 rank-2 → `E_LOWERING`（常量 A 非 rank-2 仍 `E_SHAPE_INFER`）；动态 A 为 f32/f64 → `E_LOWERING`（提示常量 A 或 f16 动态 A）；动态 A 为 view 操作数 → `E_LOWERING`；ready buffer 布局不符 → `E_LOWERING`；形状与输出所需 `[K,M]` 不符 → `E_SHAPE_INFER`；动态 B、`transA∉{0,1}`、非法 C → 既有结构化诊断；rank-3/4 动态 A 在导入期 `E_SHAPE_INFER`；不静默把 `transA=1` 当 0。
>
> **限制**：仅 rank-2 Gemm；动态 A 仅 f16 rank-2 物化 buffer（图输入/上游 op 输出，不支持 view/转置链）；物化引入 **O(M) 个 copy2d 节点**（M 大时节点数线性增长）；**仅主机 `interpret` 对拍，未真机验证，不得写 device proven**。
>
> **测试（主机）**：`tools/test_xmnpu_onnx_gemm_transa_dynamic.py` **23/23 PASS**（最坏正例 `max_err=0.006886`，atol/rtol 2e-2；1 项参考自校验 + 14 项正例（M=1/2/3/5、K=1/3/16、N=1/4/16、transB=0/1、alpha/beta、C omit/向量/标量/全图/单行/单列、A 来源图输入与上游 Add/Mul）+ 8 项负例 fail-closed）。全量主机回归 **50 条目（49 测试脚本 + py_compile）+ QA 26/26 全 RC=0**（详见 `notes/xmnpu-p3-sdk-sync-20261228-r102.md` §5）；ULP smoke 在 main 真实环境（含 artifacts 多 key npz）**23/23 PASS**，保持 R101 修复有效。
>
> **验收口径/结论不变**：验收 2 PASS（Path C 口径）、验收 3/4 PARTIAL；Gate M1 PASS；Gate M4 项1 PASS 项2/3/4 PARTIAL；真实模型真机 17 = 15 f16 + 2 int8、5 合成非 CNN 单列、tinyyolov3 非目标。**仅主机/离线，未触设备/adb/su/NPU/重启；不 push；不得写 device proven。**
>
> 文档/SDK：`notes/xmnpu-p3-sdk-sync-20261228-r102.md`（Round 102 同步记录）、`notes/xmnpu-toolchain-status.md` §156、`notes/xmnpu-v1-acceptance.md` 顶部 Round102 注（口径不变）、根 `README.md` Round 102 节、`notes/xmnpu-p4-doc-count-tool.md` 快照；SDK 镜像新增 `tools/test_xmnpu_onnx_gemm_transa_dynamic.py`、`notes/xmnpu-p3-sdk-sync-20261228-r102.md`，更新 `tools/xmnpu_lowering.py`、`notes/xmnpu-p1-matmul-batch.md`、`notes/xmnpu-toolchain-status.md`、`notes/xmnpu-v1-acceptance.md`、`notes/xmnpu-p4-doc-count-tool.md`、本 README 与 CHANGELOG。

## 2026-12-28 Round 101 Q8 文档计数校验工具集成 + ULP smoke 测试环境缺陷修复 + 文档/SDK 同步（host-only）

> 最新状态：Round 101（`flash/integrate-r101`，基线 `a9fd0a8` = Round 100 校准提交；保留 Round80–R100 全部内容）：源分支 `qwen/doc-count-tool@754768c`，仅 cherry-pick `4776ac4`（新增只读计数工具 `tools/xmnpu_doc_counts.py` 488 行 + 自包含测试 `tools/test_xmnpu_doc_counts.py` 401 行（15 项），提交 `34d04aa`）与 `754768c`（新增 `notes/xmnpu-p4-doc-count-tool.md` 172 行，提交 `55b4f3e`）；无冲突、**未带源分支基线历史**；Q8 diff 恰 3 files +1061/-0；未改 IR/importer/registry/内核库/ELF/guard/preflight/阈值/默认行为/模型注册表结论/sync 口径。
>
> **Q8 工具（只读、仅标准库）**：分口径输出根 `tools/*.py`、`notes/*.md`、`notes/` 顶层全部文件与 `sdk/xmnpu` 的 `tracked`（git 索引）/`disk`（磁盘递归含 ignored 产物）/`du`（`du -sb`，含目录 inode），每字段带 `source`；`--json`/`--root`/`--extra-dir`/`--expected`，退出码 0/1/2；不写文件/不刷新索引/不产生 `__pycache__`；无 git/du 时 `unavailable` 不猜测。`tools/test_xmnpu_doc_counts.py` **15/15 PASS**。
>
> **Q8 笔记计数修正**：`notes/xmnpu-p4-doc-count-tool.md` 原示例快照为旧值（394 md/397 files、tools 306、sdk 843/21,122,176 B、du 21,163,476 B），按 R101 集成后实测更新（399 md/402 files、tools 308、sdk tracked 852 等）；**工具语义与描述未改**；Q8 完成消息中的 `notes_md=394` 是旧快照，以 `tools/xmnpu_doc_counts.py` 实测为准。
>
> **ULP smoke 测试环境缺陷修复（仅测试健壮性，非产品语义/验收变化）**：`tools/test_xmnpu_ulp_report.py::test_real_repo_smoke` 原取 `found[0]` 且不带 `--npz-key`，在 main 真实环境（`artifacts/xmnpu/fsr402_scale/ref_480x360_seed0.npz` 为 30-key npz：`input`/`output`/`passNN`/`meta`）触发 CLI `rc=2`（`npz_ambiguous_key`）致 1/23 失败；worktree `artifacts` 为 symlink、`os.walk` 不跟随故此前 SKIP 未暴露。修复（提交 `97fb042`，1 file +41/-4）：逐候选尝试，`.npz` 确定性选 key（`input` 存在则 `input`，否则字典序首个），仅多 key 传 `--npz-key`，非 float/空/不可读候选跳过，无合格候选明确 `SKIP`；自对拍仍断言 `status=="ok"` 且 `max_ulp==0`。**未改 `tools/xmnpu_ulp_report.py` CLI 主逻辑**（多 key 无 `--npz-key` 仍 `rc=2`），ULP 严格诊断结论与 Path C 口径不变。验证：main 真实环境 **23/23 PASS**（`INFO real_repo_smoke: multi-key npz ref_480x360_seed0.npz -> --npz-key input`）；worktree 无 npz 时明确 `SKIP` 且 **23/23 PASS**。
>
> **主机回归（全部 RC=0；TMPDIR `.tmp_flash_r101`；48 条目 = 47 测试脚本 + py_compile）**：doc_counts 15/15、checker 15/15、gemm_transa 63、gemm_rank2_m 46、matmul_rank2_m 24、matmul_batch 19、IR 36、passes 35、lowering 311、guard 209、preflight 65、runner_preflight 14、frame_manifest 13、QA 26/26、softmax 25、resize 36、ncl1d_act 23、conv1d 13、conv1d_batch 19、conv_batch 15、convtranspose 33、convtranspose_batch 24、convtranspose1d 30、convtranspose1d_batch 35、pool1d_ext 139、pool1d 148、gap1d 111、gmp1d 76、globalmaxpool 86、bn1d 41、io_ncl1d 52、slice1d 38、split1d 33、slice 8、bcast 35、bcast_pos 40、bcast_old 16、concat1d 32、pad1d 65、layout_ops 30、compile 32、robustness 40、ops_kernels 8、p4_evidence 8、ulp_report 23（worktree SKIP）/23（main 真实 npz）、e2e_registry 5、e2e_model 29；fixtures 仅临时只读 symlink、跑后删除，`models/reports/p4_robustness.json` 已还原。
>
> **验收结论不变**：验收 2 PASS（Path C 口径）、验收 3/4 PARTIAL；Gate M1 PASS；Gate M4 项1 PASS 项2/3/4 PARTIAL；真实模型真机 17 = 15 f16 + 2 int8、5 合成非 CNN 单列、tinyyolov3 非目标。**仅主机/离线，未触设备/adb/su/NPU/重启；不 push；不得写 device proven。**
>
> 文档/SDK：`notes/xmnpu-p3-sdk-sync-20261228-r101.md`（Round 101 同步记录）、`notes/xmnpu-toolchain-status.md` §155、`notes/xmnpu-v1-acceptance.md` 顶部 Round101 注（口径不变）；SDK 镜像新增 `tools/xmnpu_doc_counts.py`、`tools/test_xmnpu_doc_counts.py`、`notes/xmnpu-p4-doc-count-tool.md`（计数修正）、`notes/xmnpu-p3-sdk-sync-20261228-r101.md`，更新 `tools/test_xmnpu_ulp_report.py`、`notes/xmnpu-toolchain-status.md`、`notes/xmnpu-v1-acceptance.md`、本 README、`CHANGELOG.md`；计数口径见同步记录 §6。

## 2026-12-28 Round 100 Q7 设备队列证据整理集成（只读校验脚本 + 12-26 复跑记录；非新设备实验）、R99 计数笔误更正与文档/SDK 同步（host-only）

> 最新状态：Round 100（`flash/integrate-r100`，基线 `cacf090` = Round 99 校准提交；保留 Round80–R99 全部内容）：源分支 `qwen/device-evidence@30dd68d`（父 `ab95628`，再父 `c626990` = R98 校准），仅 cherry-pick `ab95628`（新增只读校验脚本 `tools/check_device_queue_evidence.py` 245 行，提交 `1e43bba`）与 `30dd68d`（新增 `notes/xmnpu-p4-device-rerun-20261226.md` 160 行，提交 `0172002`）；无冲突、**未带源分支基线历史**；Q7 diff 恰 2 files +405/-0；无其它源码/测试/配置改动；未改 IR/importer/registry/内核库/ELF/guard/preflight/阈值/默认行为/模型注册表结论。
>
> **性质（重要）：Q7 是既有 2026-12-26 设备队列复跑证据的整理记录，不是新的设备实验。** 证据源 `.tmp_device_queue/` 全程只读未改；本轮未重跑设备、未触设备/adb/su/NPU/重启、未写新设备结论；**不得写 device proven**。脚本只读、仅标准库，核对 15 模型 plan sha256/bytes/tile 与 `tools/xmnpu_p4_queue.py::PLAN_REGISTRY`、device_compare 与 12-22 旧队列报告、健康/退出码/bench；RC=0 实测 **15/15 PASS**（健康 47 条 ok/root_uid_0、boot_id 唯一、QUEUE_EXIT=0）。
>
> 限制全部保留：int8 2 模型不在队列且存在 `dry_run` 口径冲突（主报告 `mode=dry_run`/`status=fail`/`precision=f32` vs `models.json` e2e 标 `status=pass`/`mode=device` 引 12-23 证据，如实并存不裁决）；5 个 synthetic 非 CNN 模型单列不在本队列；编译 HEAD/commit 未记录；`preflight_summary.json` `plan_sha256` 为 null/`sha_match=false`（实际 sha 断言在 preflight log/设备报告 15/15 一致）；未做快照门禁；新报告未入库 `models/reports/`。
>
> **R99 计数笔误更正（非验收结论变化）**：R99 同步记录（及 SDK 镜像）原写根 `tools/*.py` 348（基线 `c626990` 347），实测 main 顶层 = **305**（基线 304，R99 新增 `test_xmnpu_onnx_gemm_transa.py`），已改 305/304 并加更正说明；R99 notes 395 md / 398 files 与 sdk tracked 845 / 21,182,197 B 不变；仅计数笔误更正，不改验收口径/证据结论。主机回归 **47 条目（46 测试脚本 + py_compile）全 RC=0** + QA 26/26（36.8s，FAILS []；含 checker 15/15、gemm_transa 63、lowering 311、IR 36、passes 35、guard 209、preflight 65、e2e_registry 5、e2e_model 29、p4_evidence 8、ulp_report 23 等）；`test_xmnpu_p4_evidence_matrix.py` 仓库不存在，对应 8 项回归为 `test_xmnpu_p4_evidence.py` 8/8。**验收结论不变**：验收 2 PASS（Path C 口径）、验收 3/4 PARTIAL，Gate M1 PASS、Gate M4 项1 PASS 项2/3/4 PARTIAL；真实模型真机 17 = 15 f16 + 2 int8、5 合成非 CNN 单列、tinyyolov3 非目标。
>
> 文档/SDK：`notes/xmnpu-p3-sdk-sync-20261228-r100.md`（Round 100 同步记录）、`notes/xmnpu-toolchain-status.md` §154、`notes/xmnpu-v1-acceptance.md` 顶部 Round100 注（口径不变）；SDK 镜像新增 `tools/check_device_queue_evidence.py`、`notes/xmnpu-p4-device-rerun-20261226.md`、`notes/xmnpu-p3-sdk-sync-20261228-r100.md`，更新 `notes/xmnpu-p3-sdk-sync-20261228-r99.md`、`notes/xmnpu-toolchain-status.md`、`notes/xmnpu-v1-acceptance.md`、本 README、`CHANGELOG.md`；计数校准见同步记录 §6。

## 2026-12-28 Round 99 P1 Gemm transA=1 常量 A 主机 lowering 集成（host-only）

> 最新状态：Round 99（`flash/integrate-r99`，基线 `c626990` = Round 98 校准提交；保留 Round80–R98 全部内容，含 Q5 Pool1d 与 R98 Pool1d dilation/ceil）：源分支 `qwen/gemm-transa@064c664`，仅 cherry-pick `2a0ee21`（lowering：`_attr_bool01` + Gemm 常量 A transA=1 物化 A^T）与 `064c664`（新 `tools/test_xmnpu_onnx_gemm_transa.py` 63 项 + `notes/xmnpu-p1-matmul-batch.md` 追加），提交 `9a5803e`/`6509f04`；**未带源分支基线历史**；无冲突；diff vs `c626990` 3 files +656/-20（`tools/xmnpu_lowering.py` +79/-20、`tools/test_xmnpu_onnx_gemm_transa.py` 477 行新建、`notes/xmnpu-p1-matmul-batch.md` +100/-0）；IR registry 87 / `LOWERING_OPS` 49 不变；`xmnpu_ir.py`/importer/registry/内核库/ELF/guard/preflight 未改。
>
> 语义：Gemm `transA=1` **仅 rank-2 且 A 必须常量**（initializer/Constant/常量折叠子图）、A shape `(K,M)`，物化 `A^T` 为物理 NLC rank-2 f16 缓冲 `[M,_align(K)]`（通道零填充）后**复用现有 rank-2 Gemm/1x1 conv GEMM 路径**（`stats["gemm_fused_conv"] >= 1`、输出 NC）；`_attr_bool01` 严格 0/1（2/-1/1.0/"1"/None/tuple/list → `E_ATTR_VALUE`，缺省 0）。
>
> 限制/fail-closed：动态 A + `transA=1` → `E_LOWERING`（hint：主机侧 Transpose 常量折叠或 `[M,K]` + transA=0）；常量 A 非 rank-2 / shape 不兼容 → `E_SHAPE_INFER`；**rank-3 batched Gemm transA=1 在 importer 即 `E_SHAPE_INFER` fail-closed**（`Gemm requires 2-D A and B (use MatMul for batched inputs)`，transA=0 同）；**transA=0 Gemm/MatMul 与 legacy IR 不变**（`mlp_tabular`/`mnist`/`mobilenetv2`/`googlenet`/`efficientnet_lite4` 5 模型 legacy IR 与基线 `c626990` 逐字节一致）；仅 rank-2 Gemm；无新 ELF/kernel/runtime/ABI/guard/阈值/默认行为/验收口径变更。**仅主机/离线；未触设备/adb/su/NPU/重启；不 push；不得写 device proven。** 主机回归 45 条目（44 测试脚本 + py_compile）+ QA 26/26 全 RC=0（gemm_transa 63/63、lowering 311/311、gemm_rank2_m 46/46、matmul_rank2_m 24/24、matmul_batch 19/19、IR 36、passes 35、guard 209、preflight 65 等）。
>
> 文档/SDK：`notes/xmnpu-p3-sdk-sync-20261228-r99.md`（Round 99 同步记录）、`notes/xmnpu-toolchain-status.md` §153、`notes/xmnpu-v1-acceptance.md` 顶部 Round99 注（口径不变）；SDK 镜像 `tools/xmnpu_lowering.py`、`tools/test_xmnpu_onnx_gemm_transa.py`、`notes/xmnpu-p1-matmul-batch.md`、`notes/xmnpu-p3-sdk-sync-20261228-r99.md`、toolchain/acceptance 镜像。

## 2026-12-28 Round 98 P1 rank-3 NCL Pool1d dilation/ceil_mode 主机 lowering 集成（host-only）

> 最新状态：Round 98（`flash/integrate-r98`，基线 `69212df` = Round 97 校准提交；保留 Round80–R97 全部内容，含 R94–R97、ULP Path C 与 AB2b 备注）：仅 cherry-pick `qwen/pool1d-ext@75814b7`（父 `6c571b5`；4 files +693/-32：`tools/xmnpu_lowering.py` +65/-19、`tools/test_xmnpu_onnx_pool1d.py` +36/-13（148/148）、`tools/test_xmnpu_onnx_pool1d_ext.py` 499 行新建（139/139）、`notes/xmnpu-p1-ncl1d-pool-ext.md` 93 行新建）；**未带源分支基线历史**；无冲突，提交 `b136f42`；IR registry 87 / `LOWERING_OPS` 49 不变；`xmnpu_ir.py`/importer/registry/内核库/ELF/guard/preflight 未改。
>
> 语义：rank-3 NCL `[N,C,L]` f16 `MaxPool` 支持 `dilation>1` 与 `ceil_mode=1`（含组合）、`AveragePool` 支持 `ceil_mode=1`（**AveragePool 无 `dilations` 属性**，ONNX checker 直接拒绝，语义不适用），**仅经 gather+tile fallback**；`_pool_common_1d` 移除拒绝门禁并按 ONNX 规则推断 OW（ceil 边界 `if (OL-1)*S >= L+pl: OL-=1`；`num<0`/`OL<1` → `E_SHAPE_INFER`）；`_lower_pool` rank-3 读取 dil/ceil、rank-4 恒 dil=1/ceil=0（2D 逐字节不变）；kc-asm `xmnpu_kernels_pool` 路径仅 `dil==1 and ceil_mode==0` 使用，否则回退 fallback（非静默误算）；`_pool_fallback` 新增 dil 参数 + tail padding + `kw*dil` 索引（dil=1/ceil=0 时 tail=0 逐字节不变）；AveragePool `avg_scale_pos` 改为 dilation/ceil 感知。
>
> 限制/fail-closed：rank-4 2D pool `dilation!=1`/`ceil_mode!=0` 仍拒绝（`_pool_common` 未改；12 例 plan md5 与 `69212df` 逐项一致）；AveragePool+dilations 由 ONNX checker 拒绝；MaxPool `eff_k>L+pl+pr` → `E_SHAPE_INFER`；无新 ELF/kernel/ABI/guard/阈值/默认行为/验收口径变更；旧负例 `dilation=2`/`ceil_mode=1` 改正例（144→148）。**仅主机/离线；未触设备/adb/su/NPU/重启；不 push；不得写 device proven。** 主机回归 39 条目全 RC=0（pool1d_ext 139/139、pool1d 148/148、lowering 311/311、conv1d 13、gap1d 111、gmp1d 76、globalmaxpool 86、conv1d_batch 19、conv_batch 15、convtranspose 33、convtranspose_batch 24、convtranspose1d 30、convtranspose1d_batch 35、concat1d 32、pad1d 65、io_ncl1d 52、softmax 25、resize 36、ncl1d_act 23、bn1d 41、ops_kernels 8/8、IR 36/36、passes 35/35、guard 209/209、preflight 65/65、runner_preflight 14/14、frame_manifest 13/13、p4_evidence 8/8、ulp_report 23/23、e2e_registry 5/5、e2e_model 29/29、pool_local 13、slice1d 38、split1d 33、layout_ops 30/30、bcast 16、robustness 40/40、compile 32/32、ncl1d_bcast 35、ncl1d_bcast_pos 40）+ py_compile + QA 26/26。
>
> 文档/SDK：`notes/xmnpu-p3-sdk-sync-20261228-r98.md`（Round 98 同步记录）、`notes/xmnpu-toolchain-status.md` §152、`notes/xmnpu-v1-acceptance.md` 顶部 Round98 注（口径不变）；SDK 镜像 `tools/xmnpu_lowering.py` + 2 个 pool1d 测试、`notes/xmnpu-p1-ncl1d-pool-ext.md`、`notes/xmnpu-p3-sdk-sync-20261228-r98.md`、toolchain/acceptance 镜像。

## 2026-12-28 Round 97 P1 rank-3 NCL Softmax + Resize 主机 lowering 集成与 `_expand_resize_nearest` 修正（host-only）

> 最新状态：Round 97（`flash/integrate-r97`，基线 `6c571b5` = Round 96 同步 + ULP Path C 文档 `5c66a2b` + AB2b 备注；保留 Round80–R96 全部内容）：仅 cherry-pick `qwen/resize-softmax@54a220f`（lowering+ops）与 `1875b9d`（tests+note），**未带源分支基线历史**；两提交无冲突；diff vs `6c571b5` = 5 files +1096/-7（`tools/xmnpu_lowering.py` +115/-6、`tools/xmnpu_ops.py` +10/-1、`tools/test_xmnpu_onnx_ncl1d_resize.py` 452 行新建（36/36）、`tools/test_xmnpu_onnx_ncl1d_softmax.py` 373 行新建（25/25）、`notes/xmnpu-p1-ncl1d-resize-softmax.md` 146 行新建）；上游 note §3 diffstat `+121/−7`/`+11/−1`（变更行数合计）按实测修正为 `+115/−6`/`+10/−1`；IR registry 87、`LOWERING_OPS` 49 不变；`xmnpu_ir.py`/importer/registry 未改。**rank-3 NCL `[N,C,L]` f16 `Softmax` 仅 `axis=1 (C)`**（C 在物理 NHWC `[N,1,L,Cp]` 每 `(n,l)` 行内连续，走 `softmax_f16(rows=N*L, cols=C, cp=Cp)`；`axis` 负值归一化；`axis=0/2` fail-closed `E_LOWERING`；**NLC 仅 `axis=2`**，`axis=0/1` fail-closed；rank-2/rank-4 不变）。**rank-3 NCL `Resize` 仅 nearest/asymmetric/floor**、**N/C 必须不变**、输入必须 **lifted ncl1d**（普通 rank-3 NLC 被拒），linear/cubic/half_pixel/align_corners/pytorch_half_pixel/round_prefer_floor/round_prefer_ceil/ceil 等 fail-closed；scales/sizes 必须 const；复用 `XOPS.resize_nearest(N,1,L_phys,Cp, 1,OL, scale_h=1.0, scale_w=sw)`。**`tools/xmnpu_ops.py::_expand_resize_nearest` 修正**：`_horizontal_copy_chunks` 仅 `OW==W and cmap==range(W)` 返回源 `x`，否则写 target 返回 `None`，调用处 `hsrc=None→htarget`；旧 `elif hsrc is not None:` 在 vertical-identity 且 horizontal 非 identity 时恒真，会再 `_copy2d(x,out,...)` 覆盖已 gather 写入的列（`OW<W` 静默截断、`OW>W` TMA box-width 错），改为 `elif hsrc == x:`（仅水平真 identity 才直拷 x→out）；**只修复既有损坏用例，正确旧行为逐字节不变**；rank-4 回归 6 例（双 identity、vert-id+horiz upscale 2x、vert-id+horiz downscale 0.5x、vert-up+horiz-id、双 2x、双 mixed vert 2x/horiz 1.5x）在 `tools/test_xmnpu_onnx_ncl1d_resize.py:381 rank4_regression` 全过（≤9.76e-04）。输出恒为 rank-4 lifted ncl1d ready；rank-2/rank-4 路径不变（除上述修复用例）。无新 ELF/kernel/runtime/plan ABI；无 guard/preflight/waiver/阈值/默认行为/融合框架/QA 改动。主机回归（全部 RC=0，37 条目 + QA）：softmax 25/25（正例最大误差 ≤0.001247；行内和 `max|sum−1|=0.000250`）、resize 36/36（NCL scales ≤8.58e-03、NCL sizes ≤1.51e-02、链式 ≤3.92e-03、formula 一致性 ≤2.86e-06）、lowering 311/311、IR 36/36、passes 35/35、guard 209/209、preflight 65/65、runner_preflight 14/14、frame_manifest 13/13、ops_kernels 8/8、p4_evidence 8/8、ulp_report 23/23（1 条件 SKIP：无 npz）、e2e_registry 5/5、e2e_model 29/29、ncl1d_act 23、conv1d 13、conv1d_batch 19、conv_batch 15、convtranspose 33、convtranspose_batch 24、convtranspose1d 30、convtranspose1d_batch 35、concat1d 32、pad1d 65、pool1d 144、gap1d 111、gmp1d 76、globalmaxpool 86、bn1d 41、io_ncl1d 52、slice1d 38、split1d 33、slice 8、bcast 35、bcast_pos 40、layout_ops 30/30、compile 32/32、robustness 40/40、QA 26/26（36.0s）、py_compile 全绿。SDK 镜像同步 4 新文件（`tools/test_xmnpu_onnx_ncl1d_softmax.py`、`tools/test_xmnpu_onnx_ncl1d_resize.py`、`notes/xmnpu-p1-ncl1d-resize-softmax.md`、`notes/xmnpu-p3-sdk-sync-20261228-r97.md`）+ 更新 `tools/xmnpu_lowering.py`、`tools/xmnpu_ops.py`、`notes/xmnpu-toolchain-status.md`、`notes/xmnpu-v1-acceptance.md`、本 README、`CHANGELOG.md`；计数/校准见 `notes/xmnpu-p3-sdk-sync-20261228-r97.md`。**仅主机/离线，未触设备/adb/su/NPU/重启；不 push；不得写 device proven**；Softmax/Resize 为 P1 主机支持，未真机验证。

## 2026-12-28 Round 96 P1 rank-3 NCL 逐点常量位置/批次广播主机 lowering 集成（host-only）

> 最新状态：Round 96（`flash/integrate-r96`，基线 `7d280de` = Round 95 同步 + P2 TMA-in-loop/loop8 决策 note；保留 Round80–R95 全部内容）：仅 cherry-pick `qwen/bcast-pos@a6f6fbe` 单提交（4 files +671/-41：`tools/xmnpu_lowering.py` +101/-27、`tools/test_xmnpu_onnx_ncl1d_bcast.py` +10/-14（35/35）、`tools/test_xmnpu_onnx_ncl1d_bcast_pos.py` 427 行新建（40/40）、`notes/xmnpu-p1-ncl1d-bcast-pos.md` 133 行新建；上游 note §3 diffstat `+111/−41` 按实测修正为 `+101/−27`）；无冲突自动合并，提交 `effca50`，diff vs `7d280de` 4 files +671/-41；IR registry 87、LOWERING_OPS 49 不变。**rank-3 NCL `[N,C,L]` f16 逐点 `Add`/`Sub`/`Mul` 常量操作数位置/批次广播（Stage C）**：`[C,L]`/`[1,C,L]`/`[1,1,L]` 沿 N 广播，`[N,C,1]`（N>1）沿 L 广播；常量可在任一操作数位置，`Sub` 保持 ONNX 顺序；`_materialize_rows_block` 行块 tile/repeat 物化完整 NHWC f16 缓冲 `[N,1,L,Cp]`（全 hex 缓存）；标量/`[C,1]`/`[1,C,1]`/双 ncl1d 既有路径逐字节不变；**fail-closed**：`[1,L]`、rank-1 `[C]`、`[N,1,1]`、`[C,L,1]`、rank-4/5、`[C,L']`/`[C',L]`、动态操作数、f64、NLC/NCL 混用；**仅常量操作数**、动态位置/批次广播未实现；无新 ELF/kernel/runtime/plan ABI，未用 stride-0 TMA，无 guard/preflight/waiver/阈值/默认行为/融合框架/QA 改动，`xmnpu_ir.py`/importer/registry 未改。主机回归（全部 RC=0，34 条目）：bcast_pos 40/40（最大误差 0.011019）、bcast 35/35（0.013078）、lowering 311/311、IR 36/36、passes 35/35、ncl1d_act 23、bn1d 41、conv1d 13、conv1d_batch 19、conv_batch 15、convtranspose 33、convtranspose_batch 24、convtranspose1d 30、convtranspose1d_batch 35、concat1d 32、pad1d 65、pool1d 144、gap1d 111、gmp1d 76、globalmaxpool 86、io_ncl1d 52、slice1d 38、split1d 33、slice 8、guard 209、preflight 65、runner_preflight 14、frame_manifest 13、p4_evidence 8/8、ulp_report 23/23（1 条件 SKIP：无 npz）、e2e_registry 5/5、e2e_model 29/29、QA 26/26、py_compile 全绿。SDK 镜像同步 3 新文件（`tools/test_xmnpu_onnx_ncl1d_bcast_pos.py`、`notes/xmnpu-p1-ncl1d-bcast-pos.md`、`notes/xmnpu-p3-sdk-sync-20261228-r96.md`）+ 更新 `tools/xmnpu_lowering.py`、`tools/test_xmnpu_onnx_ncl1d_bcast.py`、`notes/xmnpu-toolchain-status.md`、`notes/xmnpu-v1-acceptance.md`、本 README、`CHANGELOG.md`；计数/校准见 `notes/xmnpu-p3-sdk-sync-20261228-r96.md`。**仅主机/离线，未触设备/adb/su/NPU/重启；不 push；不得写 device proven**；位置/批次广播为 P1 主机支持，未真机验证。

## 2026-12-28 Round 95 P1 rank-3 NCL Slice/Split 主机 lowering 集成（host-only）

> 最新状态：Round 95（`ice/integrate-r95`，基线 `52b9ddb` = Round 94 同步提交；保留 Round80–R94 全部内容）：仅 cherry-pick `qwen/slice-split@613e59e` 单提交（4 files +1086/-2：`tools/xmnpu_lowering.py` +166/-2、`tools/test_xmnpu_onnx_slice1d.py` 411 行新建（38/38）、`tools/test_xmnpu_onnx_split1d.py` 376 行新建（33/33）、`notes/xmnpu-p1-ncl1d-slice-split.md` 133 行新建）；无冲突，提交 `ed78efb`，diff vs `52b9ddb` 4 files +1086/-2；IR registry 87、LOWERING_OPS 49 不变。**rank-3 NCL `[N,C,L]` f16 Slice/Split 主机 lowering**：消费并产出 `ncl1d` lifted 表示（物理 NHWC `[N,1,L,Cp]`、逻辑 `[N,C,L]`），纯拷贝/重排（纯 Slice/Split max error **0**；链式 0.000460885/0.000307381，ATOL_CHAIN=2e-2）；axis N/C/L、负 axis/indices、N/L 正向 step、C 非对齐（`Cp_o=_align(C_o)` 逐段对齐）、L 奇偶、N=1/2、图输出 IO 与 Conv1d→Slice/Split→Relu/Concat/Pad 链；**fail-closed**：C 轴 step>1 `E_LOWERING`（hint 改写通道轴 Gather/逐通道 Slice 链）、负 step 全局拒绝、多轴 Slice `E_LOWERING`、strided N/L 上限 `length≤4096`/`N*length≤4096`（`rows≤65535`）、零尺寸输出/段 `E_SHAPE_INFER`、split 段和≠轴维 `E_SHAPE_INFER`、axis 越界 `E_ATTR_VALUE`、动态 shape/非 const 属性不支持；无新 ELF/kernel/runtime/plan ABI，无 guard/preflight/waiver/阈值/默认行为/融合框架/QA 改动，`xmnpu_ir.py`/importer/registry 未改。主机回归（全部 RC=0）：slice1d 38/38、split1d 33/33、slice 8/8、lowering 311/311、IR 36/36、passes 35/35、guard 209/209、preflight 65/65、conv1d 13、conv1d_batch 19、conv_batch 15、convtranspose 33、convtranspose_batch 24、concat1d 32、pad1d 65、pool1d 144、gap1d 111、gmp1d 76、globalmaxpool 86、bn1d 41、io_ncl1d 52、p4_evidence 8/8、ulp_report 23/23（1 条件 SKIP：无 npz）、e2e_registry 5/5、e2e_model 29/29、QA 26/26、py_compile 全绿；SDK 镜像同步 2 新工具/2 新笔记 + `tools/xmnpu_lowering.py`、`notes/xmnpu-p1-ncl1d-slice-split.md`、`notes/xmnpu-toolchain-status.md`、`notes/xmnpu-v1-acceptance.md`、本同步记录镜像；计数/校准见 `notes/xmnpu-p3-sdk-sync-20261228-r95.md`。**仅主机/离线，未触设备/adb/su/NPU/重启；不 push；不得写 device proven**；Slice/Split 为 P1 主机支持，未真机验证。

## 2026-12-28 Round 94 P4 证据矩阵 + 严格 ULP 诊断只读工具集成（host-only）

> 最新状态：Round 94（`qwen/r94-r95`，基线 `08c47f2` = Round 93 校准提交；保留 Round80–R93 全部内容）：仅 cherry-pick `qwen/p4-matrix@337d226`（3 files +1463：`tools/xmnpu_p4_evidence.py` 912、`tools/test_xmnpu_p4_evidence.py` 416、`notes/xmnpu-p4-evidence-matrix.md` 135）与 `qwen/ulp-diag@f1ee33d`（3 files +1313：`tools/xmnpu_ulp_report.py` 734、`tools/test_xmnpu_ulp_report.py` 444、`notes/xmnpu-p4-ulp-diag.md` 135）；均无冲突，提交 `1b0ae1f`/`76528d3`，diff vs `08c47f2` 6 files +2776。两工具均为**只读诊断/复核**，不改编译器/内核/runtime/ELF/plan/guard/preflight/阈值/验收口径/模型注册表结论，不宣告新 PASS/达标。**P4 证据矩阵**（`tools/xmnpu_p4_evidence.py`，schema `xmnpu.p4_evidence_matrix.v1`，纯 stdlib）：声明 vs 重算计数一致性核验 mismatches=0（registry 23、real_f16 15、real_int8 2、real device_pass 17、synthetic_noncnn 5、non_goal_local_fail 1、total_device_pass 22），如实标记缺口（strict_ulp_coverage、same_precision_device_ab、ort_gpu_baseline、xnnl_baseline）；测试 8/8 PASS。**严格 ULP 诊断**（`tools/xmnpu_ulp_report.py`）：现状**严格 ≤2 ULP 当前 Fail**（`strict_ulp_required=false`，门禁仍 atol/rtol；max_ulp 多数远超 2），**atol 门禁 Pass**（15 f16 + 5 extended device PASS，fail_count=0）；根因为 f16 存储舍入逐层累积、conv bias device second-rounding、累加顺序差异、near-zero ULP 放大（非单点 bug）；**Path A/C 口径决策仍待用户确认**，工具不改变该状态、不宣告达标；测试 23/23 PASS（1 条件 SKIP：仓库无 .npy/.npz）。主机回归：p4_evidence 8/8、ulp_report 23/23、IR 36/36、lowering 311/311、passes 35/35、e2e_registry 5/5、e2e_model 29/29、QA 26/26、py_compile 全绿（全部 RC=0）；SDK 镜像同步 4 新工具/2 新笔记 + `notes/xmnpu-toolchain-status.md`/`notes/xmnpu-v1-acceptance.md`/本同步记录镜像；计数/校准见 `notes/xmnpu-p3-sdk-sync-20261228-r94.md`。**仅主机/离线，未触设备/adb/su/NPU/重启；不 push；不得写 device proven**。

## 2026-12-26 Round 93 P1 rank-3 NCL `[N,C,L]` f16 Concat 主机 lowering 集成（host-only）

> 最新状态：Round 93（`flash/integrate-r93`，基线 `1dbf705` = Round92 校准提交；保留 Round80–R92 全部内容）：**仅 cherry-pick `qwen/concat1d@fdf545e` 单提交**（父 `67acc35`；3 files +894/-1：`tools/xmnpu_lowering.py` +129/-1、`tools/test_xmnpu_onnx_concat1d.py` +32 新建（32/32）、`notes/xmnpu-p1-concat1d.md` +138 新建）；**未 pick 基线 `67acc35`**（= Round90，已在 main）；自动合并 `_finish` hunk（上游 `nb *= shape[0] * shape[2] * r["Cp"]` 与 R91 Pad1d 已有 `nb *= N*W*Cp` 语义等价），提交 `8d68359`，diff vs `1dbf705` 3 files +889/-0；保留 R91 Pad1d、R92 证据/验收计数口径（真实模型真机 17 = 15 f16 + 2 int8、5 合成非 CNN 单列、tinyyolov3 非目标）、R89/R90 ncl1d 链；IR registry 87、LOWERING_OPS 49 不变。语义：ONNX **rank-3 NCL `[N,C,L]` f16 `Concat` 主机 lowering**（axis 0/1/2 + 负 axis）：全输入 ncl1d 时进入 `_lower_concat_ncl1d`（axis-wise copy2d，axis1 仅拷贝逻辑 C 通道、输出 `Cp_out=align16(Co)` 重对齐）；**全 NLC 保持既有 Concat 路径字节不变**；**NCL/NLC 混用 fail-closed `E_LOWERING`**；`_finish` rank-3 NCL 输出 buffer 定尺修复为 `N*L*Cp`（修复 C 轴非对齐欠定尺）；纯 Concat bit-exact（max error 0），链式最大误差 0.00096488；rank-5/axis 越界/维度不匹配 fail-closed；无新 ELF/kernel/runtime/plan ABI，无 guard/preflight/waiver/阈值/默认行为/融合框架/QA 改动；`xmnpu_ir.py`/importer/registry 未改。测试：新增 `tools/test_xmnpu_onnx_concat1d.py` **32/32 PASS**；主机回归 **42 条目 + QA 26/26 全绿**（全部 RC=0）；计数/校准见 `notes/xmnpu-p3-sdk-sync-20261226-r93.md`。**仅主机/离线，未触设备/adb/su/NPU/重启；不 push；不得写 device proven**；Concat1d 为 P1 主机支持，无新 ELF/kernel/runtime/plan ABI。

## 2026-12-26 Round 92 证据/验收计数口径收尾（host-only，不改设备证据）

> 最新状态：Round 92（`flash/integrate-r92`，基线 `b1a913c` = Round91 校准提交；保留 Round80–R91 全部内容）：仅主机/离线，统一计数口径：**真实模型真机通过 = 15 f16 + 2 int8 = 17**；5 个合成非 CNN 单列（独立 f16 atol=rtol=0.02 设备门禁 5/5，不计入 17）；`tinyyolov3` 非目标 local fail；23 模型注册表 device_pass 22 = 17 + 5。Gate M1 **PASS**、验收 1 **PASS**、验收 2/3/4 **PARTIAL**；Gate M4 项1 **PASS**、项2/3/4 **PARTIAL**。`models/models.json` 新增 `device_pass_counts` 与 `e2e_summary.real_model_device_pass`/`synthetic_noncnn_device_pass`/`clarified_at`，保留 `m1_*_int8.json` 历史 dry_run/fail 快照；`notes/xmnpu-v1-acceptance.md` §0/§1.1–§1.4/§2 M4、`notes/xmnpu-p4-final.md`、`notes/xmnpu-toolchain-status.md` §146、root `README.md`、`models/README.md` 同步；SDK 镜像同步 `notes/xmnpu-v1-acceptance.md`、`xmnpu-toolchain-status.md`、`xmnpu-p4-final.md`、`tools/test_xmnpu_e2e_registry.py`、`notes/xmnpu-p3-sdk-sync-20261226-r92.md`；主机回归 registry 5/5、e2e 29/29、IR 36/36、lowering 311/311、robustness 40/40、QA 26/26、py_compile 全绿；仅主机/离线，未触设备/adb/su/NPU，不 push，**不得写 device proven**。

## 2026-12-26 Round 91 P1 rank-3 NCL `[N,C,L]` f16 Pad 主机 lowering 集成（主机/离线）

> 最新状态：Round 91（`flash/integrate-r91`，分支基线 `67acc35` = Round90；保留 Round80–R90 全部内容，含 R84 GAP1d、R85 Pool1d Stage B、R86 GMP rank-4 Stage A、R87 GMP rank-3 Stage B、R88 BN1d Stage A、R89 ncl1d 激活/Add-Sub-Mul 与 R90 通道偏置）：仅 cherry-pick `qwen/pad1d@8102568` 单提交（父 `eb08fcf`；3 files +690/-5：`tools/xmnpu_lowering.py` +105/-5、`tools/test_xmnpu_onnx_pad1d.py` +492 新建（65/65）、`notes/xmnpu-p1-pad1d.md` +93 新建）；**未 pick 基线 `eb08fcf`**（= Round89，已在 main；该分支未含 R90 bcast、main 有）；自动合并无文本冲突，提交 `887a788`；diff vs `67acc35` 为 **3 files +690/-5**；保留 `_f32_activation_layout` **14 元组**含 `ncl1d`、`_lower_elementwise` `ncl1d_ctx`、`_ncl1d_const_bias_buf`（R90）、`_init_state` rank-3 `ncl_lift` 消费者**七者**与 R84–R90 全部既有行为；IR registry **87 不变**、`LOWERING_OPS` **49 不变**。集成 ONNX **rank-3 NCL `[N,C,L]` f16 `Pad` 主机 lowering**：逻辑输入 `[N,C,L]`/物理 NHWC `[N,1,L,Cp]`，输出 `[ON,OC,OL]=[N+n0+n1,C+c0+c1,L+l0+l1]`/物理 `[ON,1,OL,Cp_out]`（`Cp=align16(C)`、`Cp_out=align16(OC)`）；`ncl1d_in`（`ncl1d` 且 `rank==4, H==1`）为真时 pads **NCL 顺序 `[n0,c0,l0,n1,c1,l1]`**，否则沿用 legacy **NLC 顺序**（rank-2 NC/rank-3 NLC/rank-4 NCHW 字节不变）；constant 0 用 copy2d（无 C pad 拷整行 `Cp`；有 C pad 仅拷 `C` 有效通道到 `c0` 偏移并 `Cp_out` 重对齐，如 18→32）；**reflect 仅 L 轴**（`XOPS.pad_reflect(N,1,L,Cp)`），N/C 轴 pad 或 `pl0/pl1>=L` → `E_LOWERING`；输出保持 `ncl1d` lifted-ready 元数据（`ncl_logical_shape`），下游 Conv1d/Pool1d/Activation/BN1d 与 Stage C pack/unpack 兼容；修复 rank-3 NCL 输入校验 tuple 顺序 bug（`(N,L,C)`）与 rank-3 输出物理 buffer sizing（`nb *= N*W*Cp`）；fail-closed：`edge`/`constant_value≠0`/负 pads（`E_ATTR_VALUE`）/rank-5/f64/动态 shape/NLC↔NCL 混用；N>4096 且 C pad 受 copy2d 节点上限约束；无新 ELF/kernel/runtime/plan ABI，无 guard/preflight/waiver/阈值/默认行为/融合框架/QA 改动；`xmnpu_ir.py`/`xmnpu_onnx_importer.py`/registry 未改。测试：新增 `tools/test_xmnpu_onnx_pad1d.py` **65/65 PASS**（独立 numpy fp32 参考 + `GC.interpret` 对拍、`pack_input` staging 逐位；实测最大绝对误差 **0.011920**，atol 2e-2、Cp 重对齐 3e-2；正例 N=1/2、C=16/3、奇偶 L、L 非对称 pad、N pad、C pad 含 16→32 重对齐、reflect-L、链 Conv1d→Pad→Conv1d/Relu/MaxPool1d/AveragePool1d/BN1d；负例 edge/nonzero/负 pads/rank5/f64）；主机回归 **61 条目 + QA 26/26 全绿**（pad1d 65、ncl1d_bcast 38、ncl1d_act 23、bn1d 41、gmp1d 76、globalmaxpool 86、pool1d 144、gap1d 111、io_ncl1d 52、IR 36、lowering 311、lowering_extra 65、conv1d 13、conv1d_batch 19、conv_batch 15、conv_diag 6、convtranspose 33、ct_batch 24、ct1d 30、ct1d_batch 35、range 19、onehot 21、cumsum 24、matmul_bcast 37、matmul_b3 30、matmul_batch 19、gemm_rank2_m 46、matmul_rank2_m 24、convgen 43、combos 1、model_lib 8、passes 35、erf 12、topk 26、argmaxmin 18、gather 12、scatter 12、gather_nd 15、gather_elements 15、scatter_elements 16、gather_k64 13、guard 209、conv_guard 11、preflight 65、runner_preflight 14、frame_manifest 13、ULP 2 PASS、io_cache 17、memplan 40、tilegen 190、conv_ops --check-tpl 17、onnx_int8 3、int8_graph_compile 16、int8_quant_dd PASS、int8_qdq 6、int8_qadd 6、compile 32、onnx_conv --local-only 9、fsr402_scale PASS、QA 26/26（37.1s））；全部 RC=0；fixtures 仅临时只读 symlink 后删除；py_compile 通过；详见 `notes/xmnpu-p3-sdk-sync-20261226-r91.md`）。**仅主机/离线，未触设备/adb/su/NPU，不得写 device proven。**

## 2026-12-26 Round 90 P1 rank-3 NCL 通道偏置广播 `[C,1]`/`[1,C,1]` 主机 lowering 集成（主机/离线）

> 最新状态：Round 90（`flash/integrate-r90`，分支基线 `eb08fcf`；保留 Round80–R89 全部内容，含 R84 GAP1d、R85 Pool1d Stage B、R86 GMP rank-4 Stage A、R87 GMP rank-3 Stage B、R88 BN1d Stage A 与 R89 ncl1d 激活/Add-Sub-Mul Stage A/B）：仅 cherry-pick `qwen/ncl1d-bcast@1cacd66` 单提交（父 `3a80c6c`；3 files +606/-13：`tools/xmnpu_lowering.py` +57/-13、`tools/test_xmnpu_onnx_ncl1d_bcast.py` +431 新建（38/38）、`notes/xmnpu-p1-ncl1d-bcast.md` +118 新建）；**未 pick `3a80c6c`**（Stage A，已在 main 以 `ac2968b` 存在）；与 R87/R88/R89 自动合并无文本冲突，提交 `3434553`；diff vs `eb08fcf` 为 **3 files +606/-13**；保留 `_init_state` rank-3 `ncl_lift` 消费者**七者**（`Conv`/`ConvTranspose`/`MaxPool`/`AveragePool`/`GlobalAveragePool`/`GlobalMaxPool`/`BatchNormalization`）、`_f32_activation_layout` **14 元组**含 `ncl1d` 字段、`_ready_after_f32_activation(..., ncl1d=...)`、`_lower_elementwise` `ncl1d_ctx` 与 `_f32_activation_layout` 全部 7 个消费者及 R84–R89 全部行为；IR registry **87 不变**、`LOWERING_OPS` **49 不变**。集成 ONNX **rank-3 NCL `[N,C,L]` f16 `Add`/`Sub`/`Mul` 常量 `[C,1]`/`[1,C,1]` 通道偏置广播**（Stage B 补全）：新增 `_ncl1d_const_bias_buf`（`_lower_elementwise` 常量分支调用），常量可在任一操作数位置（`Add(bias,conv)`、`Sub(bias,conv)`；Sub 保持 ONNX 顺序）；校验 `shape[0]==1`/`shape[1]==1`（否则 `E_LOWERING`）与通道维 `==C`（否则 `E_SHAPE_INFER`）；输出物化为**完整 NHWC f16 缓冲** `[N,1,L,Cp]`（`Cp=align16(C)`，每通道行 `N*L` 重复、填充通道 `[C,Cp)` 置零；缓冲按 `N*L*Cp` 增长，无 stride-0 TMA），逻辑 `[N,C,L]`；标量广播与双 ncl1d 同形保持；**位置/批次广播（`[C,L]`/`[1,C,L]`/`[N,C,1](N>1)`/`[1,1,L]`、`[1,C]`/rank-1 `[C]` 即使 C==L 可广播）仍 fail-closed**（`E_LOWERING`/`E_SHAPE_INFER`）；rank-3 NLC/rank-4/rank-2 不变；无新 ELF/kernel/runtime/plan ABI，无 guard/preflight/waiver/阈值/默认行为/融合框架/QA 改动；`xmnpu_ir.py`/`xmnpu_onnx_importer.py`/registry 未改。R89/BN1d 限制同步更新：**通道偏置 `[C,1]`/`[1,C,1]` 已支持；其他非标量广播仍不支持**（不夸大）。测试：新增 `tools/test_xmnpu_onnx_ncl1d_bcast.py` **38/38 PASS**（独立 numpy fp32 参考 + `GC.interpret`，f16 容差 ATOL=2e-02；正例 26：Add/Sub/Mul × `[C,1]`/`[1,C,1]` × N=1/2 × C=1/5/8/16/17 × 奇偶 L、常量在前 `Add(bias,conv)`/`Sub(bias,conv)`、GAP1d→Add、BN1d→Add、Conv1d→BN1d(fold)→Add、MaxPool1d→Mul、标量/双 ncl1d/Conv1d→Relu 回归；正例最大误差 0.013078；负例 12：`[C,L]`/`[1,C,L]`/`[N,C,1](N>1)`/`[1,1,L]`/`[1,C](C==L)`/rank-1 `[C]`(C==L)/`[C](C!=L)`/C 不匹配/f64/rank-5/NLC-NCL 混用）；主机回归 **59 条目 + QA 26/26 全绿**（ncl1d_bcast 38、ncl1d_act 23、bn1d 41、gmp1d 76、globalmaxpool 86、pool1d 144、gap1d 111、io_ncl1d 52、IR 36、lowering 311、lowering_extra 65、conv1d 13、conv1d_batch 19、conv_batch 15、conv_diag 6、convtranspose 33、ct_batch 24、ct1d 30、ct1d_batch 35、range 19、onehot 21、cumsum 24、matmul_bcast 37、matmul_b3 30、matmul_batch 19、gemm_rank2_m 46、matmul_rank2_m 24、convgen 43、combos 1、model_lib 8、passes 35、erf 12、topk 26、argmaxmin 18、gather 12、scatter 12、gather_nd 15、gather_elements 15、scatter_elements 16、gather_k64 13、guard 209、conv_guard 11、preflight 65、runner_preflight 14、frame_manifest 13、ULP 2 PASS、io_cache 17、memplan 40、tilegen 190、conv_ops --check-tpl 17、onnx_int8 3、int8_graph_compile 16、int8_quant_dd PASS、int8_qdq 6、int8_qadd 6、compile 32、onnx_conv --local-only 9、fsr402_scale PASS、QA 26/26（35.1s））；全部 RC=0；fixtures 仅临时只读 symlink 后删除；py_compile 通过；详见 `notes/xmnpu-p3-sdk-sync-20261226-r90.md`）。**仅主机/离线，未触设备/adb/su/NPU，不得写 device proven。**

## 2026-12-26 Round 89 rank-3 NCL 逐点激活/Add-Sub-Mul 主机 lowering 集成（主机/离线）

> 最新状态：Round 89（`flash/integrate-r89`，基线 `27dee4b`；保留 Round80–R88 全部内容，含 R84 GAP1d、R85 Pool1d Stage B、R86 GMP rank-4 Stage A、R87 GMP rank-3 Stage B 与 R88 BN1d Stage A）：仅 cherry-pick `qwen/relu-ncl1d@3a80c6c` 单提交（父 `1422979`；3 files +630/-31：`tools/xmnpu_lowering.py` +156/-31、`tools/test_xmnpu_onnx_ncl1d_act.py` +361 新建、`notes/xmnpu-p1-ncl1d-act.md` +113 新建）到 `27dee4b`；**未 pick `1422979`**（已在 main 以 `7d8db32` 存在）；与 R87/R88 自动合并无冲突，提交 `ac2968b`；diff vs `27dee4b` 为 **3 files +630/-31**；保留 `_init_state` rank-3 `ncl_lift` 消费者**七者**（`Conv`/`ConvTranspose`/`MaxPool`/`AveragePool`/`GlobalAveragePool`/`GlobalMaxPool`/`BatchNormalization`）与 R84–R88 全部行为；IR registry **87 不变**（`LOWERING_OPS` 49 不变）。集成 ONNX **rank-3 NCL `[N,C,L]` f16 逐点激活/Add-Sub-Mul 主机 lowering**：Stage A `Relu` 支持 ncl1d lifted ready（`_f32_activation_layout` 13→**14 元组**加 `ncl1d` 字段、`_ready_after_f32_activation(..., ncl1d=...)`、`_lower_elementwise` ncl1d_ctx），覆盖 `Conv1d/MaxPool1d/AveragePool1d/GAP1d/BN1d → Relu` 链（`GAP1d→Relu` 仅 `L==1`）；同路径一元激活 `Neg`/`Abs`/`Clip`/`LeakyRelu`/`HardSigmoid`/`HardSwish` 支持 ncl1d lifted；Stage B `Add`/`Sub`/`Mul` 支持两个 ncl1d 同形张量或一个 ncl1d + 常量标量广播，**非标量常量广播 fail-closed**；rank2/rank3 NLC/rank4 行为不变；rank5/f64/f32 compile/动态 shape/NLC-NCL 混用 fail-closed；无新 ELF/kernel/runtime/plan ABI/guard/preflight/waiver/阈值/默认行为/融合框架/QA 改动；`xmnpu_ir.py`/`xmnpu_onnx_importer.py`/registry 未改。测试：新增 `tools/test_xmnpu_onnx_ncl1d_act.py` **23/23 PASS**（20 正例 + 3 负例；独立 numpy f32 参考，f16 max_abs 0.000199–0.009853；ad-hoc 探针另验 6 个一元激活与双 ncl1d Sub/Mul）；R84–R88 回归保持（bn1d 41/41、gmp1d 76/76、globalmaxpool 86/86、pool1d 144/144、gap1d 111/111、io_ncl1d 52/52、IR 36/36、lowering 311/311、lowering_extra 65/65）；主机回归 **58 条目 + QA 26/26 全绿**（ncl1d_act 23/23、bn1d 41/41、gmp1d 76/76、globalmaxpool 86/86、pool1d 144/144、gap1d 111/111、io_ncl1d 52/52、IR 36/36、lowering 311/311、lowering_extra 65/65、conv/ct 系列、range/onehot/cumsum、matmul 系列、convgen 43/43、combos 1/1、model_lib 8/8、passes 35/35、erf 12/12、topk 26/26、argmaxmin 18/18、gather/scatter/gather_nd/gather_elements/scatter_elements/gather_k64、guard 209/209、conv_guard 11/11、preflight 65/65、runner_preflight 14/14、frame_manifest 13/13、ULP 2 PASS、io_cache 17 PASS、memplan 40/40、tilegen 190/190、conv_ops --check-tpl 17/17、onnx_int8 3/3、int8_graph_compile 16/16、int8_quant_dd PASS、int8_qdq 6/6、int8_qadd 6/6、compile 32/32、onnx_conv --local-only 9/9、fsr402_scale PASS、QA 26/26；全部 RC=0）。计数/校准见 `notes/xmnpu-p3-sdk-sync-20261226-r89.md`。**仅主机/离线，未触设备/adb/su/NPU，不得写 device proven。**

## 2026-12-26 Round 88 rank-3 NCL `[N,C,L]` f16 BatchNormalization Stage A 主机 lowering 集成（主机/离线）

> 最新状态：Round 88（`flash/integrate-r88`，基线 `d18f9fe`；保留 Round80–R87 全部内容，含 R84 GAP1d、R85 Pool1d Stage B、R86 GMP rank-4 Stage A 与 R87 GMP rank-3 Stage B）：cherry-pick `qwen/bn1d@1422979` 单提交（父 `7bd7670`；3 files +821/-12：`tools/xmnpu_lowering.py` +88/-12、`tools/test_xmnpu_onnx_bn1d.py` +627 新建、`notes/xmnpu-p1-bn1d.md` +106 新建）到 `d18f9fe`；唯一冲突在 `_init_state` rank-3 `ncl_lift` 消费者元组与注释，按语义取**七者**（`Conv`/`ConvTranspose`/`MaxPool`/`AveragePool`/`GlobalAveragePool`/`GlobalMaxPool`/`BatchNormalization`，:483-485），提交 `7d8db32`；diff vs `d18f9fe` 为 **3 files +821/-11**；IR registry **87 不变**（`LOWERING_OPS` 49 不变）。集成 ONNX **rank-3 NCL `[N,C,L]` `BatchNormalization` f16 主机 lowering（Stage A，standalone 无相邻 Conv 可折叠）**：推理 `training_mode=0`、静态 shape、N≥1、C≥1、L≥1、常量 `scale/B/mean/var [C]`（dtype 同输入）；逻辑 `[N,C,L]`、物理 NHWC `[N,1,L,Cp]`（`Cp=align16(C)`，H=1 物理 MFM）；`_init_state` `ncl_lift` 消费者含 `BatchNormalization`；`_ncl_operand_ready_for_bn`（:2743-2796）只接受 rank-4 lifted `[N,C,1,L]`（`H==1`）与 rank-3 GAP `[N,C,1]`（`H==W==L==1`）；`_lower_standalone_bn`（:2798-2862）rank-3 分支（:2807-2816）与 rank-4 共享 f32 affine：`sc=scale/sqrt(var+eps)`、`sh=bias-mean*sc`（:570-572），`dense_f16_f32 -> tile_mul_f32 -> tile_add_f32 -> dense_f32_f16`（:2835-2854），full32 广播按 `N*L` 重复（:2836-2840），**最后一次舍入 f16**；rank-3 与 rank-4 `[N,C,1,L]` 同仿射输出**逐位一致**（`np.array_equal`，误差 0.0）；**rank-4 路径逐字节不变**；BN 折叠（post-conv 折入 conv 权重 / `BN->Conv`）为基线 rank-agnostic 能力，本轮未改，测试确认 rank-3 `folded_bn=1` 与 `BN->Conv1d` 正常（不夸大）。限制 fail-closed：rank-2/rank-5、NLC rank-3、f64/f32 compile、动态 shape、`training_mode=1`、`spatial!=1`、`epsilon<0`、extra outputs、`scale/B/mean/var` 长度/dtype 不符、非常量操作数、输出 shape 不符等；**BN→逐点（Relu/Add 等）链在 rank-3 当时未支持**（elementwise 不接受 ncl1d lifted buffer；Round 89 已补齐 Relu 与 Add/Sub/Mul 标量/双 ncl1d，其余非标量广播仍不支持）。无新 ELF/kernel/runtime/plan ABI/guard/preflight/waiver/阈值/默认行为/融合框架/QA 改动；`xmnpu_ir.py`/`xmnpu_onnx_importer.py`/registry 未改。测试：新增 `tools/test_xmnpu_onnx_bn1d.py` **41/41 PASS**（独立 numpy f32 仿射参考，f16 参考 `max_abs 0.000488–0.001953`，atol 2e-2；11 负例；rank-3 vs rank-4 逐位一致）；R84/R85/R86/R87 保持（gmp1d 76/76、globalmaxpool 86/86、pool1d 144/144、gap1d 111/111、io_ncl1d 52/52）；主机回归 **57 条目 + QA 26/26 全绿**（bn1d 41/41、gmp1d 76/76、globalmaxpool 86/86、pool1d 144/144、gap1d 111/111、io_ncl1d 52/52、IR 36/36、lowering 311/311、lowering_extra 65/65、conv/ct 系列、range/onehot/cumsum、matmul 系列、convgen 43/43、combos 1/1、model_lib 8/8、passes 35/35、erf 12/12、topk 26/26、argmaxmin 18/18、gather/scatter/gather_nd/gather_elements/scatter_elements/gather_k64、guard 209/209、conv_guard 11/11、preflight 65/65、runner_preflight 14/14、frame_manifest 13/13、ULP 2 PASS、io_cache 17 PASS、memplan 40/40、tilegen 190/190、conv_ops --check-tpl 17/17、onnx_int8 3/3、int8_graph_compile 16/16、int8_quant_dd PASS、int8_qdq 6/6、int8_qadd 6/6、compile 32/32、onnx_conv --local-only 9/9、fsr402_scale PASS、QA 26/26；全部 RC=0）。计数/校准见 `notes/xmnpu-p3-sdk-sync-20261226-r88.md`。**仅主机/离线，未触设备/adb/su/NPU，不得写 device proven。**

## 2026-12-26 Round 87 rank-3 NCL f16 GlobalMaxPool Stage B 主机 lowering 集成（主机/离线）

> 最新状态：Round 87（`flash/integrate-r87`，基线 `7bd7670`；保留 Round80–R86 全部内容，含 R84 GAP1d、R85 Pool1d Stage B 与 R86 GMP rank-4 Stage A）：cherry-pick `qwen/gmp-rank3@f92887b` 单提交（父 `c5e6d21`；4 files +626/-33：`tools/xmnpu_lowering.py` +83/-22、`tools/test_xmnpu_onnx_gmp1d.py` +426 新建、`tools/test_xmnpu_onnx_globalmaxpool.py` +10/-6、`notes/xmnpu-p1-globalmaxpool.md` +107/-5）到 `7bd7670`；**仅 pick f92887b，不 pick `c5e6d21`**（rank-4 Stage A 已在 main `2ccb7e2`）；唯一冲突在 `_init_state` rank-3 NCL 消费者元组与注释，按语义并集解决为**六者**（`Conv`/`ConvTranspose`/`MaxPool`/`AveragePool`/`GlobalAveragePool`/`GlobalMaxPool`），提交 `06d7c0d`；diff vs `7bd7670` 为 **4 files +629/-38**；IR registry **87 不变**（`LOWERING_OPS` 49 不变）。集成 ONNX **rank-3 NCL `[N,C,L]` GlobalMaxPool f16 主机 lowering（Stage B）**：逻辑 `[N,C,L]`→`[N,C,1]`、物理 NHWC `[N,1,1,Cp]`（`Cp=align16(C)`）；`_lower_gmp`（:4639）对 rank-3 路由 `_lower_gmp_rank3`（:4708），校验输出 `[N,C,1]`、N/C/L≥1、NCL lifted 输入（`ncl1d` 且 `rank==4,H==1`，物理 `[N,1,L,Cp]`）、布局一致、`Cp<=MAX_DIM`，复用 `xmnpu_ops.reduce_f16 mode="max"`（outer=N, D=L, inner=Cp；与 ReduceMax 同一原语）；输出 ready 条目带 `ncl1d`，io_entry/pack/unpack 走 NCL 边界约定；NaN 传播/平局语义与 ReduceMax 一致（`tile_max_f16 -> np.maximum`）；无 gap-max 内核，无新 ELF/kernel/runtime/plan ABI；**rank-4 NCHW 路径（:4665-4706）不变**，R84/R85/R86 行为保留；importer/`xmnpu_ir.py`/guard/preflight/阈值/默认行为/ELF/内核库/runtime/plan ABI/QA/waiver 未改。限制 fail-closed：rank-5、f64、动态 shape、错误输出 shape、非正维度、plain NLC/const NLC buffer（const NLC 负例需 `fold_constants=False`，fold=True 会被 importer 常量折叠）、rank-3 通道交换视图（Transpose 等）、`Cp>MAX_DIM` 均结构化 `E_*` 拒绝；Stage B 真机未做（仅主机/离线，未触设备/adb/su/NPU，不得写 device proven）。测试：新增 `tools/test_xmnpu_onnx_gmp1d.py` **76/76 PASS**（独立 numpy fp32 显式 max 参考，max_abs=0.0 逐位一致，NaN 传播）；`tools/test_xmnpu_onnx_globalmaxpool.py` 保持 **86/86 PASS**（rank-3 负例改输出 shape 负例）；R84 GAP1d（111/111）、R85 Pool1d（144/144）、R83 io_ncl1d（52/52）仍在。主机回归 **56 条目 + QA 26/26 全绿**（globalmaxpool 86/86、gmp1d 76/76、pool1d 144/144、gap1d 111/111、io_ncl1d 52/52、IR 36/36、lowering 311/311、lowering_extra 65/65、conv/ct 系列、range/onehot/cumsum、matmul 系列、convgen 43/43、combos 1/1、model_lib 8/8、passes 35/35、erf 12/12、topk 26/26、argmaxmin 18/18、gather/scatter/gather_nd/gather_elements/scatter_elements/gather_k64、guard 209/209、conv_guard 11/11、preflight 65/65、runner_preflight 14/14、frame_manifest 13/13、ULP 2 PASS、io_cache 17 PASS、memplan 40/40、tilegen 190/190、conv_ops --check-tpl 17/17、onnx_int8 3/3、int8_graph_compile 16/16、int8_quant_dd PASS、int8_qdq 6/6、int8_qadd 6/6、compile 32/32、onnx_conv --local-only 9/9、fsr402_scale PASS、QA 26/26；全部 RC=0）。计数/校准见 `notes/xmnpu-p3-sdk-sync-20261226-r87.md`。**仅主机/离线，未触设备/adb/su/NPU，不得写 device proven。**

## 2026-12-26 Round 86 rank-4 NCHW f16 GlobalMaxPool Stage A 主机 lowering 集成（主机/离线）

> 最新状态：Round 86（`flash/integrate-r86`，基线 `753627a`；保留 Round80–R85 全部内容，含 R84 GAP1d 与 R85 Pool1d Stage B）：cherry-pick `qwen/globalmaxpool@c5e6d21` 单提交（父 `00f008a`；3 files +547/-1：`tools/xmnpu_lowering.py` +74/-1、`tools/test_xmnpu_onnx_globalmaxpool.py` +361 新建、`notes/xmnpu-p1-globalmaxpool.md` +113 新建）到 `753627a`，唯一冲突 hunk 在 `_lower_gap`/`_lower_gap_rank3` 与新增 `_lower_gmp` 之间，按语义并集解决（保留 R84 `_lower_gap_rank3` 并追加 `_lower_gmp`），提交 `2ccb7e2`；diff vs `753627a` 为 **3 files +547/-1**；IR registry **87 不变**（`LOWERING_OPS` 48→49）。集成 ONNX **rank-4 NCHW GlobalMaxPool f16 主机 lowering（Stage A）**：逻辑 `[N,C,H,W]`→`[N,C,1,1]`、物理 NHWC `[N,1,1,Cp]`（`Cp=align16(C)`）；`_lower_gmp`（:4638）逐项校验后复用 `xmnpu_ops.reduce_f16 mode="max"`（outer=N, D=H*W, inner=Cp；与 ReduceMax axes={2,3} keepdims=1 同一原语），N≥1、C/H/W≥1、静态 shape、f16 计算（f32 图输入经 staging 转 f16）；NaN 传播/平局语义与 ReduceMax 一致（`tile_max_f16 -> np.maximum`）；无 gap-max 内核（`xmnpu_kernels_pool.POOL_OPS` 仅 maxpool/avgpool/gap_f16），无新 ELF/kernel/runtime/plan ABI；importer 未改（既有 `_pool_ctx`/`_op_GlobalMaxPool`）；NHWC 图输入经 Transpose `[0,3,1,2]` 视图支持，直接 NHWC 逻辑视图拒绝。限制 fail-closed：rank-3 NCL、rank-5、f64、动态 shape、直接 NHWC 逻辑视图、错误输出 shape、非正维度、带属性、`Cp>MAX_DIM` 均结构化 `E_*` 拒绝；Stage B 真机未做（仅主机/离线，未触设备/adb/su/NPU，不得写 device proven）。测试：新增 `tools/test_xmnpu_onnx_globalmaxpool.py` **86/86 PASS**（max_abs=0.0 逐位一致）；R84 GAP1d 保留（`_init_state` `ncl_lift` 消费者仍为 Conv/ConvTranspose/MaxPool/AveragePool/GlobalAveragePool 五者；`_lower_gap`/`_lower_gap_rank3`/`_materialize_gap` 未改）；未改 `xmnpu_ir.py`/`xmnpu_onnx_importer.py`/registry/guard/preflight/阈值/默认行为/ELF/内核库/runtime/plan ABI/QA/waiver。主机回归 **55 条目 + QA 26/26 全绿**（globalmaxpool 86/86、pool1d 144/144、gap1d 111/111、io_ncl1d 52/52、IR 36/36、lowering 311/311、lowering_extra 65/65、conv/ct 系列、range/onehot/cumsum、matmul 系列、convgen 43/43、combos 1/1、model_lib 8/8、passes 35/35、erf 12/12、topk 26/26、argmaxmin 18/18、gather/scatter/gather_nd/gather_elements/scatter_elements/gather_k64、guard 209/209、conv_guard 11/11、preflight 65/65、runner_preflight 14/14、frame_manifest 13/13、ULP 2 PASS、io_cache 17 PASS、memplan 40/40、tilegen 190/190、conv_ops --check-tpl 17/17、onnx_int8 3/3、int8_graph_compile 16/16、int8_quant_dd PASS、int8_qdq 6/6、int8_qadd 6/6、compile 32/32、onnx_conv --local-only 9/9、fsr402_scale PASS、QA 26/26；全部 RC=0）。计数/校准见 `notes/xmnpu-p3-sdk-sync-20261226-r86.md`。**仅主机/离线，未触设备/adb/su/NPU，不得写 device proven。**

## 2026-12-26 Round 85 rank-3 NCL 1D MaxPool/AveragePool Stage B（N≥1）主机 lowering 集成（主机/离线）

> 最新状态：Round 85（`flash/integrate-r85`，基线 `4e078fb`；保留 Round80–R84 全部内容，含 R82 Pool1d Stage A、R83 边界 IO rank-3 NCL Stage C 与 R84 rank-3 NCL GlobalAveragePool Stage A）cherry-pick `qwen/pool1d-batch@9febfe2` 单提交（父 `c747667`；3 files +220/-78：`tools/xmnpu_lowering.py` +12/-13、`tools/test_xmnpu_onnx_pool1d.py` +140/-18、`notes/xmnpu-p1-pool1d.md` +68/-47）到 `4e078fb`，**无冲突自动合并**，提交 `cb8b5d2`；diff vs `4e078fb` **3 files +220/-78**；IR registry **87 不变**；未改 `xmnpu_ir.py`/`xmnpu_onnx_importer.py`/registry/guard/preflight/阈值/默认行为/ELF/内核库/runtime/plan ABI/QA/waiver。集成 ONNX **rank-3 NCL `[N,C,L]` MaxPool/AveragePool f16 主机 lowering Stage B（N≥1 batch）**：`_pool_common_1d`（:4372）移除 `N != 1` 门禁（仅删门禁 + docstring + hint（:6343）`rank-3 NCL N=1`→`N>=1`，+12/-13）；两条发射路径本就 batch-aware（`xmnpu_kernels_pool` 展开逐 batch `src_off`/`dst_off`；gather+tile fallback `dims=[N,H*W,Cp]` + 逐 batch `copy2d`，既有 rank-4 N=2 pool 已证明），N>1 无需逐 batch 分解；沿用 Stage A 升维 `[N,C,1,L]`（`KH=1,KW=K`、pad `[0,p_begin,0,p_end]`、stride `[1,s]`）与 NCL/NHWC io 契约（`_io_entry`、`_lower_pool` 输出 `[N,1,OL,Cp]`、消费者按 N 参数化）。**N=1 行为与 rank-4 2D pool 行为逐字节不变**；R84 GAP1d 保留（`_init_state` `ncl_lift` 消费者含 `Conv`/`ConvTranspose`/`MaxPool`/`AveragePool`/`GlobalAveragePool` 五者；`_lower_gap`/`_lower_gap_rank3`/`_materialize_gap` 未改）；**Stage C 已在 main**（R83 `pack_input`/`unpack_output` rank-3 NCL，io_ncl1d 52/52 仍在）；Gap1d Stage A 已在 main（111/111 仍在）。语义：MaxPool pad `-inf`；AveragePool pad 对和贡献 0，`count_include_pad=1` 除数恒 K，`cip=0` 除数为有效槽数；逐 batch 独立无串扰。**限制（fail-closed）**：rank-5 3D pool、dilation>1、ceil_mode=1、非 f16/f32、动态 shape、量化、storage_order!=0、空窗口、AveragePool 全 pad `cip=0`、rank-3 NLC 等保持拒绝；上游 `notes/xmnpu-p1-pool1d.md` 保留分支基线历史表述。无新 ELF/kernel/runtime/plan ABI；`xmnpu_dense.py` overflow `RuntimeWarning` 为既有现象。测试：`tools/test_xmnpu_onnx_pool1d.py` 92→**144/144**（`max_abs 0.000977`，多 band OL=260 N=2；新增 batch MaxPool/AveragePool N=2/3/4、非对称 pads、cip、auto_pad、f16 输入、Cp padding、多 band、链式 Conv1d→MaxPool N=2/3 与 MaxPool→MaxPool N=2；删除 N=2 负例）；`tools/test_xmnpu_onnx_gap1d.py` **111/111**；`tools/test_xmnpu_io_ncl1d.py` **52/52**；`tools/test_xmnpu_ir.py` **36/36**（registry 87）；`tools/test_xmnpu_lowering.py` **311/311**；`tools/test_xmnpu_p1_lowering_extra.py` **65/65**；主机回归 **54 条目 + QA 26/26 全绿**（conv/ct 系列、range 19/19、onehot 21/21、cumsum 24/24、matmul_bcast 37/37、matmul_b3 30/30、matmul_batch 19/19、gemm_rank2_m 46/46、matmul_rank2_m 24/24、convgen 43/43、combos 1/1、model_lib 8/8、passes 35/35、erf 12/12、topk 26/26、argmaxmin 18/18、gather/scatter/gather_nd/gather_elements/scatter_elements/gather_k64、guard 209/209、conv_guard 11/11、preflight 65/65、runner_preflight 14/14、frame_manifest 13/13、ULP 2 PASS、io_cache 17 PASS、memplan 40/40、tilegen 190/190、conv_ops --check-tpl 17/17、onnx_int8 3/3、int8_graph_compile 16/16、int8_quant_dd PASS、int8_qdq 6/6、int8_qadd 6/6、compile 32/32、onnx_conv --local-only 9/9、fsr402_scale PASS、QA 26/26（35.5s；首跑 17/26 仅因缺 `tools/fsr4/tests` 只读夹具 symlink，补齐后 26/26）；全部 RC=0）；新增 `notes/xmnpu-p3-sdk-sync-20261226-r85.md`。计数/校准见该同步记录。保持 R72–R84 计数校准与 AGENTS §5 原样。**仅主机/离线，未触设备/adb/su/NPU，不得写 device proven。**

## 2026-12-26 Round 84 rank-3 NCL GlobalAveragePool（1-D）Stage A 主机 lowering 集成（主机/离线）

> 最新状态：Round 84（`flash/integrate-r84`，基线 `00f008a`；保留 Round80–R83 全部内容，含 R82 Pool1d Stage A 与 R83 边界 IO rank-3 NCL Stage C）cherry-pick `qwen/gap1d` 单提交 `dd47a94`（父 `54e2adc`；3 files +598/-5：`tools/xmnpu_lowering.py` +68/-5、`tools/test_xmnpu_onnx_gap1d.py` +446 新建、`notes/xmnpu-p1-gap1d.md` +84 新建；唯一冲突 hunk 在 `_init_state` 的 rank-3 `ncl_lift` 消费者与注释，按语义并集解决为 `Conv`/`ConvTranspose`/`MaxPool`/`AveragePool` + `GlobalAveragePool`，提交 `3baad78`；diff vs `00f008a` 3 files +596/-2；IR registry 87 不变）集成 ONNX **rank-3 NCL `[N,C,L]` GlobalAveragePool（1-D）→ `[N,C,1]` f16 主机 lowering（Stage A）**：`_init_state` `ncl_lift` 消费者含 `GlobalAveragePool`；`_lower_gap`（:4558）rank-3 dispatch → `_lower_gap_rank3`（:4584）；`_materialize_gap`（:1573）rank-3 分支（:1586）。支持 N≥1、C 对齐或 padding（`Cp=_align16(C)`）、L≥1、静态 shape、f16；复用 GAP `gap_f16` f32 累加 kernel、`L>1024` gather+tile_add fallback（f16 累加，既有 GAP 行为）；io_entry 输入 NCL `[N,C,L]`/物理 NHWC `[N,1,L,Cp]`、输出 `[N,C,1]`/物理 `[N,1,1,Cp]`（padding 通道为 0）；与 R83 `pack_input`/`unpack_output` 组合往返 **GAP1D_IO_ROUNDTRIP_OK**（max_abs 0.000104）。**rank-4 GAP 行为逐字节不变**；`xmnpu_dense.py` overflow `RuntimeWarning` 为既有 rank-4 同样现象。**限制（fail-closed）**：rank5/NLC const（`fold_constants=False`）/wrong shape/wrong channels/f64 compile 等结构化 `E_*`；动态 shape/量化不在 Stage A；无新 ELF/kernel/runtime/plan ABI/guard/preflight/waiver/阈值/默认行为改动。测试：新增 `tools/test_xmnpu_onnx_gap1d.py` **111/111**（max_abs **0.000464**，atol 2e-2；10 正例 + 8 负例）；`tools/test_xmnpu_ir.py` **36/36**（registry 87）；`tools/test_xmnpu_lowering.py` **311/311**；`tools/test_xmnpu_onnx_pool1d.py` **92/92**；`tools/test_xmnpu_io_ncl1d.py` **52/52**；主机回归 54 条目 + QA 26/26 全绿（gap1d 111/111、pool1d 92/92、io_ncl1d 52/52、p1_lowering_extra 65/65、IR 36/36、lowering 311/311、conv/ct 系列、range 19/19、onehot 21/21、cumsum 24/24、matmul_bcast 37/37、matmul_b3 30/30、matmul_batch 19/19、gemm_rank2_m 46/46、matmul_rank2_m 24/24、convgen 43/43、combos 1/1、model_lib 8/8、passes 35/35、erf 12/12、topk 26/26、argmaxmin 18/18、gather/scatter/gather_nd/gather_elements/scatter_elements/gather_k64、guard 209/209、conv_guard 11/11、preflight 65/65、runner_preflight 14/14、frame_manifest 13/13、ULP 2 PASS、io_cache 17 PASS、memplan 40/40、tilegen 190/190、conv_ops --check-tpl 17/17、int8 全套、compile 32/32、onnx_conv --local-only 9/9、fsr402_scale PASS、QA 26/26；全部 RC=0）。计数/校准见 `notes/xmnpu-p3-sdk-sync-20261226-r84.md`。保持 R72–R83 计数校准与 AGENTS §5 原样。**仅主机/离线，未触设备/adb/su/NPU，不得写 device proven。**

## 2026-12-26 Round 83 P1 边界 IO rank-3 NCL `pack_input`/`unpack_output` 修复集成（主机/离线）

> 最新状态：Round 83（`flash/integrate-r83`，基线 `c747667`；保留 Round80 MatMul batch=1 广播、Round81 Range/OneHot 与 Round82 rank-3 NCL 1D MaxPool/AveragePool Stage A 全部内容）cherry-pick `qwen/io-ncl1d` 单提交 `1c0c907`（父 `54e2adc`；3 files +584/-7；`tools/xmnpu_lowering.py` 自动合并无冲突，提交 `53dbc5b`；IR registry 87 不变）集成 P1 边界 IO **rank-3 NCL** 修复（Stage C 缺口）：`pack_input`/`unpack_output` 识别 `logical_layout=="NCL"` 的 rank-3 io_entry，逻辑 `[N,C,L]` ↔ 物理 NHWC `[N,1,L,Cp]`（pack：`transpose(0,2,1)` 写入 `phys[:,0,:,:C]`、`Cp-C` 补零、uint8 1D 长度 `N*1*L*Cp*2`；unpack：取 `phys[:,0,:,:C]` `transpose(0,2,1)` 回 `[N,C,L]`、`ascontiguousarray` 后 f32）；新增 `_ncl_rank3` 校验（`Cp<C` 或 `physical_shape != [N,1,L,Cp]` 清晰 `ValueError`；`logical_shape`/`channel_pad` 缺失由 KeyError 改 ValueError）；rank-3 NLC（`linear`/缺失字段）、rank-4 NCHW/NHWC、rank-2 NC、int 路径逐字节不变。**限制/口径**：仅主机侧边界辅助函数；未改 lowering 算法/张量布局策略/设备路径；设备侧 rank-4 专用 `_unpack_output` 辅助未动；**当前无 NCL 设备路径**——未来 Conv1d/Pool1d 真机若需 NCL 设备路径另处理；无新 ELF/kernel/runtime/plan ABI/guard/preflight/waiver/阈值/默认行为改动。测试：新增 `tools/test_xmnpu_io_ncl1d.py` **52/52**（真实 Conv1d lowerer io_entry、N=1/N=2、C 对齐 C=16 与不对齐 C=5、L∈{1,4,13}、随机/非对称/极端/NaN/inf、f16 输入、退形 L=0/C=0、手工 Pool1d 等价 entry、rank-3 NLC/rank4/rank2 回归、负例 ValueError）；staged 路径经 legacy interpret 对拍与手动 staging 逐位一致、numpy fp32 Conv1d 参考 **max_abs≈1.8e-3**（实测 0.001798）；Round82 真实 Pool1d lowerer io_entry 只读 demo **POOL1D_IO_CONTRACT_OK**（`[1,5,13]→[1,1,13,16]`、`[1,5,12]→[1,1,12,16]`，Cp=16）；`tools/test_xmnpu_ir.py` **36/36**（registry 87）；`tools/test_xmnpu_lowering.py` **311/311**；`tools/test_xmnpu_onnx_pool1d.py` **92/92**；主机回归 50 条目 + QA 26/26 全绿（io_ncl1d 52/52、pool1d 92/92、IR 36/36、lowering 311/311、conv/ct 系列、range 19/19、onehot 21/21、cumsum 24/24、matmul_bcast 37/37、matmul_b3 30/30、matmul_batch 19/19、gemm_rank2_m 46/46、matmul_rank2_m 24/24、convgen 43/43、convgen phase2_combos 1/1、model_lib 8/8、passes 35/35、erf 12/12、topk 26/26、argmaxmin 18/18、gather/scatter/gather_nd/gather_elements/scatter_elements/gather_k64、guard 209/209、conv_guard 11/11、preflight 65/65、runner_preflight 14/14、frame_manifest 13/13、ULP 2 PASS、io_cache 17 PASS、memplan 40/40、tilegen 190/190、conv_ops --check-tpl 17/17、int8 全套、compile 32/32、onnx_conv --local-only 9/9、fsr402_scale PASS、QA 26/26；全部 RC=0）。计数/校准见 `notes/xmnpu-p3-sdk-sync-20261226-r83.md`。保持 R72–R82 计数校准与 AGENTS §5 原样。**仅主机/离线，未触设备/adb/su/NPU，不得写 device proven。**

## 2026-12-26 Round 82 rank-3 NCL 1D MaxPool/AveragePool Stage A host lowering 集成（主机/离线）

> 最新状态：Round 82（`flash/integrate-r82`，基线 `54e2adc`；保留 Round80 MatMul batch=1 广播与 Round81 Range/OneHot 全部内容）cherry-pick `qwen/pool1d-stage-a` 单提交 `0f994d9`（父 `b5fc081`；3 files +769/-9；`tools/xmnpu_lowering.py` 自动合并无冲突，提交 `2ebdea5`；IR registry 87 不变）集成 ONNX **rank-3 NCL `[N,C,L]` MaxPool/AveragePool f16 N=1 Stage A 主机 lowering**：`_pool_common_1d`（:4361）将 `[N,C,L]` 升维为等价 2D 几何 `[N,C,1,L]`（`KH=1,KW=K`；pad `[0,p_begin,0,p_end]`；stride `[1,s]`）复用既有 2D pool 路径/kernel 选择；`_lower_pool`（:4497）`out_rank==3` 时登记逻辑 NCL、物理 NHWC `[N,1,OL,Cp]`（:4535-4541，沿用 Conv1d Stage A IO 契约）。支持 MaxPool/AveragePool × kernel{1,2,3} × stride{1,2} × pads{0,非对称} × count_include_pad{0,1} × auto_pad（importer 归一 SAME_UPPER/SAME_LOWER/VALID）；f16 计算。**限制（fail-closed）**：N>1、rank-5、dilation>1、ceil_mode=1、非 f16/f32 dtype、空窗口、AveragePool cip=0 全 pad 窗口、直接 IR auto_pad!=NOTSET 等显式 `E_LOWERING`/`E_SHAPE_INFER`；动态 shape/量化不支持；rank-4 2D pool 行为逐字节不变；`pack_input` 的 rank-3 NCL Stage C 属既有缺口，本轮未改；无新 ELF/kernel/runtime/plan ABI/guard/preflight/waiver/阈值/默认行为改动。测试：新增 `tools/test_xmnpu_onnx_pool1d.py` **92/92**（独立显式循环 numpy fp32 参考对拍，容差 2e-2/链式 3e-2，实测 max_abs **0.000935**，多 band OL=260）；`tools/test_xmnpu_ir.py` **36/36**（registry 87）；`tools/test_xmnpu_lowering.py` **311/311**；主机回归 51 条目 + QA 26/26 全绿（pool1d 92/92、IR 36/36、lowering 311/311、conv/ct 系列、range 19/19、onehot 21/21、cumsum 24/24、matmul_bcast 37/37、matmul_b3 30/30、matmul_batch 19/19、gemm_rank2_m 46/46、matmul_rank2_m 24/24、convgen 43/43、convgen phase2_combos 1/1、model_lib 8/8、passes 35/35、erf 12/12、topk 26/26、argmaxmin 18/18、gather/scatter/gather_nd/gather_elements/scatter_elements/gather_k64、guard 209/209、conv_guard 11/11、preflight 65/65、runner_preflight 14/14、frame_manifest 13/13、ULP 2 PASS、io_cache 17 PASS、memplan 40/40、tilegen 190/190、conv_ops --check-tpl 17/17、int8 全套、compile 32/32、onnx_conv --local-only 9/9、fsr402_scale PASS、QA 26/26；全部 RC=0）。计数/校准见 `notes/xmnpu-p3-sdk-sync-20261226-r82.md`。保持 R72–R81 计数校准与 AGENTS §5 原样。**仅主机/离线，未触设备/adb/su/NPU，不得写 device proven。**

## 2026-12-26 Round 81 Range + OneHot host MVP 集成（主机/离线）

> 最新状态：Round 81（`flash/integrate-r81`，基线 `7e0e513`；保留 Round74–R80 全部内容）cherry-pick `qwen/range-onehot` 单提交 `5e3b62c`（父 `ea2496e`，7 files +1071/-7；实际冲突 3 文件按语义解决：`tools/test_xmnpu_ir.py` registry **85→87**（Round77 CumSum 85 + Range/OneHot 2）、`tools/xmnpu_ir.py` 保留 CumSum+Range+OneHot 的 `EXTRA_OPS`/`OP_CATEGORY`/`interpret` 分支、`tools/xmnpu_lowering.py` 保留 CumSum+Range+OneHot 三处显式 `E_LOWERING`；`tools/xmnpu_onnx_importer.py` 自动合并）集成 ONNX **Range（opset 13–17）+ OneHot（opset 16–17）主机 MVP**（importer + IR/interpret + 常量折叠）。**Range**：三标量常量 `start/limit/delta` 共享 T → 一维静态长度 `ceil((limit-start)/delta)`，语义对齐 ONNX reference/`np.arange`（负 step、整数截断、浮点 epsilon）；T 限 `{f32,f64,f16,i16,i32,i64}`（bf16/complex `E_DTYPE`）；`delta==0` `E_ATTR_VALUE`、非标量 `E_SHAPE_INFER`、非常量 `E_DYNAMIC_SHAPE`、`length>max_numel` `E_LIMIT`（分配前）、无属性（`stash_type` opset19+ 拒）。**OneHot**：indices i32/i64 静态 shape（值可动态）、常量 scalar depth>0、常量 1-D values `[off,on]`（dtype 限 `ARITH_DTYPES`）；输出 dtype=values dtype、shape=`indices.shape[:axis]+[depth]+indices.shape[axis:]`；axis 归一化（默认 -1，合法 `[-(rank+1),rank+1]`）；负 in-range indices 加 depth 回绕、越界全 off；非常量 depth/values `E_DYNAMIC_SHAPE`、depth<=0/axis 越界 `E_ATTR_VALUE`、values 非一维 len2 `E_SHAPE_INFER`、indices/depth dtype 非 i32/i64 `E_DTYPE`、indices 动态 shape `E_DYNAMIC_SHAPE`、输出 rank/numel 超限 `E_LIMIT`。`Graph.interpret` 新增 Range/OneHot 分支；`RANGE_DTYPES`/`range_host`/`range_length`/`onehot_host` 新增。lowering 对 Range/OneHot 显式 fail-closed `E_LOWERING`（host-only，无设备/kernel/runtime/plan ABI）；`_UNSUPPORTED_HINTS` 移除 Range/OneHot；无新 ELF/ABI/guard/preflight/waiver/阈值/默认行为改动。测试：新增 `tools/test_xmnpu_onnx_range.py` **19/19**、`tools/test_xmnpu_onnx_onehot.py` **21/21**（固定种子 20261226，对拍 `np.arange`/独立 numpy/ONNX ReferenceEvaluator，最大误差 0 逐位一致）；`tools/test_xmnpu_ir.py` **36/36**（registry 87）；`tools/test_xmnpu_lowering.py` **311/311**；主机回归 52 条目 + QA 26/26 全绿（range 19/19、onehot 21/21、cumsum 24/24、matmul_bcast 37/37、matmul_b3 30/30、matmul_batch 19/19、gemm_rank2_m 46/46、matmul_rank2_m 24/24、IR 36/36、lowering 311/311、passes 35/35、conv/ct 系列、gather/scatter/topk/erf/argmaxmin/gather_k64、guard 209/209、conv_guard 11/11、preflight 65/65、runner_preflight 14/14、frame_manifest 13/13、ULP 2 PASS、io_cache 17 PASS、memplan 40/40、tilegen 190/190、conv_ops --check-tpl 17/17、int8 全套、compile 32/32、onnx_conv --local-only 9/9、fsr402_scale PASS、QA 26/26；全部 RC=0）。计数/校准见 `notes/xmnpu-p3-sdk-sync-20261226-r81.md`。保持 R72–R80 计数校准与 AGENTS §5 原样。**仅主机/离线，未触设备/adb/su/NPU，不得写 device proven。**

## 2026-12-26 Round 80 rank-3 MatMul batch=1 广播 host lowering 集成（主机/离线）

> 最新状态：Round 80（`flash/integrate-r80`，基线 `b5fc081`；保留 Round79 全部内容）cherry-pick `qwen/matmul-b-broadcast` 三提交 `9d2f868` + `0f6a21a` + `c6a0874`（base `a0f0c8e`，4 files +890/-40；`xmnpu_lowering.py` 自动合并无冲突，notes 尾部冲突保留 Round79 全部内容 + 追加「扩展：batch 维广播（batch=1）」节）集成 ONNX **MatMul rank-3 batch 维广播（batch=1）** 主机 lowering：`_lower_matmul_batch`（:5509-5710）A `[1,M,K]`×B `[B,K,N]`（**A batch0 复用**，`Ab==1` → `a_shared=True`、`a_off=0`，校验 `ar["N"]==1`，无抽取 copy2d）；A `[B,M,K]`×B `[1,K,N]`（**共享权重**，`b_shared_w=(B_b==1)`，仅一个权重常量缓冲 `B_raw[0]`）；双 batch=1 输出 batch=1；B rank-3 校验 `B_b==1` 或 `B_b==B`（否则 `E_SHAPE_INFER` "B batch dim %d incompatible with output batch %d (rank-3 B needs batch dim 1 for broadcast or %d to match)"）；逐 batch rank-3 B、rank-2 B 共享权重路径（`w16_shared`）与 rank-2 MatMul/Gemm 路径不变。数值/误差：独立 numpy fp64 显式循环参考（不用 `numpy.matmul`）经 GC `interpret` 对拍，atol=rtol=2e-2，实测 max_abs **0.00553**（方向 2，B=2,M=2,K=16,N=16）。限制（保持 fail-closed）：A/B batch 均>1 且不等（importer "MatMul batch dims are not broadcastable"）、B 非常量（`E_LOWERING` "B operand must be a constant initializer"）、B rank>3/rank<2（`E_SHAPE_INFER` "need rank-2 [K,N] shared or rank-3 [B,K,N] per-batch weights"）、B batch ≤0 或不匹配、B K/N 不匹配、K 不匹配、A rank>3（`E_LOWERING` "batched/rank-4 MatMul is not supported"）、A 非 NLC/未物化（带 hint）、batched Gemm（importer `E_SHAPE_INFER` "Gemm requires 2-D A and B"）、单 batch 1x1 conv smem 超限（`E_LOWERING` "exceeds stock conv smem and xmnpu_convgen batched GEMM is not wired for batched lowering"；convgen batched GEMM 未接入）；无新 ELF/ABI/kernel/runtime/plan/guard/preflight/阈值/默认行为/QA/waiver 改动。新增 `tools/test_xmnpu_onnx_matmul_bcast.py` **37/37**；`tools/test_xmnpu_onnx_matmul_b3.py` 第 14 项负例→正例（行为变更），仍 **30/30**；`tools/test_xmnpu_onnx_matmul_batch.py` 19/19；`tools/test_xmnpu_onnx_matmul_rank2_m.py` 24/24；`tools/test_xmnpu_onnx_gemm_rank2_m.py` 46/46；`notes/xmnpu-p1-matmul-batch.md` 增「扩展：batch 维广播（batch=1）」节 + 「Round80 集成记录」。主机回归 50 条目全绿（matmul_bcast 37/37、matmul_b3 30/30、matmul_batch 19/19、gemm_rank2_m 46/46、matmul_rank2_m 24/24、cumsum 24/24、IR 36/36、lowering 311/311、passes 35/35、conv/ct 系列、gather/scatter/topk/erf/argmaxmin、guard 209/209、conv_guard 11/11、preflight 65/65、runner_preflight 14/14、frame_manifest 13/13、ULP 2 PASS、io_cache 17 PASS、memplan 40/40、tilegen 190/190、conv_ops --check-tpl 17/17、int8 全套、compile 32/32、onnx_conv --local-only 9/9、gather_k64 13/13、fsr402_scale PASS、QA 26/26；全部 RC=0）。计数/校准见 `notes/xmnpu-p3-sdk-sync-20261226-r80.md`。保持 R72–R79 计数校准与 AGENTS §5 原样。**仅主机/离线，未触设备/adb/su/NPU，不得写 device proven。**

## 2026-12-26 Round 79 batched MatMul 常量 rank-3 B / 可选 A rank-2 广播 host lowering 集成（主机/离线）

> 最新状态：Round 79（`flash/integrate-r79`，基线 `1a47bbd`；保留 Round74–R78 全部内容）cherry-pick `qwen/matmul-b-rank3` 两提交 `43c5a8c` + `a0f0c8e`（base `ea2496e`，4 files +815/-58；`xmnpu_lowering.py` 自动合并无冲突，notes 头尾冲突保留 Round78「Gemm 完整 C」节 + 新增 rank-3 B 节）集成 ONNX **MatMul 常量 rank-3 B `[B,K,N]`（逐 batch 权重）+ 可选 A rank-2 广播** 主机 lowering：`_lower_matmul_batch` 对常量 rank-3 B 逐 batch 构造转置权重常量缓冲 `Wconv_b[oc,0,0,k] = B[b][k,oc]`（f32→f16，padding 0），每 batch 既有 stock 1x1 conv GEMM（`H=M,W=1,C=Cp,OC=OCp,KH=KW=1,pad=0`）产出 `[M,OCp]` 后经 `copy2d` 拼装到 rank-3 输出 `[B,M,OCp]`；A rank-3 `[B,M,K]`（NLC 物理 `[B,M,Cp]`，`Cp=_align(K)`）逐 batch `copy2d` 抽取（`src_off=b*M*Cp`），A rank-2 `[M,K]` 广播复用同一 `[M,Cp]` 缓冲（无抽取 copy2d）；输出逻辑 `[B,M,N]`（`OCp=_align(N)`）；rank-2 B 共享权重路径（`w16_shared`）与 rank-2 MatMul/Gemm 路径字节不变。数值/误差：独立 numpy fp64 显式循环参考（不调用 `numpy.matmul`）对拍，atol=rtol=2e-2，实测 max_abs **0.00341**（广播 A=[3,4]×B=[2,4,5]），rank-3 A 次大 0.003273，rank-2 B 共享权重回归 ≤0.001395。限制（保持 fail-closed）：B 非常量（`E_LOWERING` "B operand must be a constant initializer"）、B rank>3/rank<2（`E_SHAPE_INFER` "need rank-2 [K,N] shared or rank-3 [B,K,N] per-batch weights"）、B batch ≤0 或与 rank-3 A 不匹配（`E_SHAPE_INFER`；B_b=1 由 lowering、B_b=3 由 importer "batch dims are not broadcastable" 拒绝）、B K/N 不匹配、A rank>3（`E_LOWERING` "batched/rank-4 MatMul is not supported"）、A 非 NLC/未物化（带 hint）、单 batch 1x1 conv smem 超限（`E_LOWERING` "exceeds stock conv smem and xmnpu_convgen batched GEMM is not wired for batched lowering"；convgen batched GEMM 未接入）、batched Gemm（importer `E_SHAPE_INFER` "Gemm requires 2-D A and B"）；无新 ELF/ABI/kernel/runtime/plan/guard/preflight/阈值/默认行为/QA/waiver 改动。新增 `tools/test_xmnpu_onnx_matmul_b3.py` **30/30**；旧 `tools/test_xmnpu_onnx_matmul_batch.py` 第 10 项负例→正例（行为变更），仍 **19/19**；`tools/test_xmnpu_onnx_gemm_rank2_m.py` 46/46；`notes/xmnpu-p1-matmul-batch.md` 增「扩展：batched MatMul 常量 rank-3 B」节 + 「Round79 集成记录」。主机回归 49 套件全绿（matmul_b3 30/30、matmul_batch 19/19、gemm_rank2_m 46/46、matmul_rank2_m 24/24、cumsum 24/24、IR 36/36、lowering 311/311、passes 35/35、conv/ct 系列、gather/scatter/topk/erf/argmaxmin、guard 209/209、conv_guard 11/11、preflight 65/65、runner_preflight 14/14、frame_manifest 13/13、ULP 2 PASS、io_cache 17 PASS、memplan 40/40、tilegen 190/190、conv_ops --check-tpl 17/17、int8 全套、compile 32/32、onnx_conv --local-only 9/9、gather_k64 13/13、fsr402_scale PASS、QA 26/26；全部 RC=0）。计数/校准见 `notes/xmnpu-p3-sdk-sync-20261226-r79.md`。保持 R72–R78 计数校准与 AGENTS §5 原样。**仅主机/离线，未触设备/adb/su/NPU，不得写 device proven。**

## 2026-12-26 Round 78 Gemm rank-2 M>1 完整 C / 行广播 C host lowering 集成（主机/离线）

> 最新状态：Round 78（`flash/integrate-r78`，基线 `ec5bc87`；保留 Round74–R77 全部内容）cherry-pick `qwen/gemm-full-c` 两提交 `10fe6d3` + `56e702a`（base `ea2496e`，3 files +181/-24，无冲突）集成 ONNX **Gemm rank-2 M>1 完整 `[M,N]` 矩阵 C 与 `[M,1]` 行广播 C** 主机 lowering：`xmnpu_lowering.py` rank-2 GEMM 分支新增 `csh == (M,N)` / `(M,1)` 分支，构造逐行 bias 矩阵 `[M,OCp]`（`beta*C`；`[M,1]` 广播到 N 列），经 `_const_f16_buf(row_bias.astype(F16))` 物化 f16 常量缓冲后以既有 `tile_add_f16` 逐元素相加；`OCp = _align(N)` 前移；列广播 C（标量/`[N]`/`[1,N]`，`_bias_broadcast(rows=M)`）、`M==1` C 处理、MatMul（无 C）、flatten 全窗口融合路径行为不变。语义按 ONNX `Y = alpha*A'@B' + beta*C`；C 经 f32→f16 物化后再 f16 相加，存在额外 f16 二次舍入，实测 max_abs **0.007977**（atol=rtol=2e-2）。限制（保持 fail-closed）：不可广播 C（importer `E_SHAPE_INFER` "not broadcastable"）、`transA=1`、B 非常量、B rank-3、A rank>2（非 flatten）、batched/rank-3 Gemm、C 非常量、stock conv smem 不足且 M>1（`E_LOWERING` "convgen rank-2 M>1 lowering is not wired"）；新增常量缓冲 `M*OCp*2` 字节；无新 ELF/ABI/kernel/runtime/plan/guard/preflight/阈值/默认行为/QA/waiver 改动。`tools/test_xmnpu_onnx_gemm_rank2_m.py` 扩展至 **46/46**（新增 8 组完整 C / `[M,1]` 行广播正例；原 C[M,N] 拒绝负例改为 importer 不可广播 C 负例）；`notes/xmnpu-p1-matmul-batch.md` 增「扩展：Gemm 完整 C / 行广播 C」节。主机回归 48 套件全绿（gemm_rank2_m 46/46、matmul_rank2_m 24/24、matmul_batch 19/19、cumsum 24/24、IR 36/36、lowering 311/311、passes 35/35、conv/ct 系列、gather/scatter/topk/erf/argmaxmin、guard 209/209、conv_guard 11/11、preflight 65/65、runner_preflight 14/14、frame_manifest 13/13、ULP 2 PASS、io_cache 17 PASS、memplan 40/40、tilegen 190/190、conv_ops --check-tpl 17/17、int8 全套、compile 32/32、onnx_conv --local-only 9/9、gather_k64 13/13、fsr402_scale PASS、QA 26/26；全部 RC=0）。计数/校准见 `notes/xmnpu-p3-sdk-sync-20261226-r78.md`。保持 R72–R77 计数校准与 AGENTS §5 原样。**仅主机/离线，未触设备/adb/su/NPU，不得写 device proven。**

## 2026-12-26 Round 77 CumSum 常量轴 host MVP 集成（主机/离线）

> 最新状态：Round 77（`flash/integrate-r77`，基线 `4b0553e`；保留 Round74–R76 全部内容）cherry-pick `qwen/cumsum-mvp@0c98c67`（base `ea2496e`，单提交 6 files +608/-4，无冲突）集成 ONNX **CumSum 常量轴主机 MVP**（importer + IR/interpret）：`xmnpu_ir.py` 增 `CumSum`（IR registry **84→85**）与共享 `cumsum_host`（镜像 `onnx.reference.ops.op_cum_sum`：reverse 先翻转、exclusive 零首元素、dtype=x.dtype 累加；dtype 集合 f32/f16/f64/i32/i64/u32/u64，bfloat16 拒绝 `E_DTYPE`）；`xmnpu_onnx_importer.py` 增 `_op_CumSum`（常量标量 int32/int64 `axis`、负轴归一化、`rank>=1`、`exclusive`/`reverse` 仅 0/1、静态 shape、常量折叠、非法输入结构化诊断）；`xmnpu_lowering.py` **显式 fail-closed `E_LOWERING`**（无设备/kernel/runtime/plan CumSum ABI）。限制：仅主机 importer+IR interpret；动态/运行时 axis、非标量 axis、rank0、bfloat16 等 fail-closed；非设备执行；无新 ELF/ABI/plan/runtime/内核库/guard/preflight/阈值/默认行为/QA/waiver 改动。新增 `tools/test_xmnpu_onnx_cumsum.py` 24/24（正例 + 独立 numpy/ONNX ReferenceEvaluator 对拍 + 负例 + lowering fail-closed）；`tools/test_xmnpu_ir.py` 更新 registry 84→85 与 CumSum 断言；新增 `notes/xmnpu-p1-cumsum.md`。主机回归全绿（cumsum 24/24、IR 36/36、lowering 311/311、passes 35/35、conv/ct/matmul/gemm 保护套件、guard 209/209、preflight 65/65、runner_preflight 14/14、frame_manifest 13/13、ULP 2 PASS、io_cache 17 PASS、memplan 40/40、tilegen 190/190、conv_ops --check-tpl 17/17、int8 全套、compile 32/32、onnx_conv --local-only 9/9、gather_k64 13/13、fsr402_scale PASS、QA 26/26；全部 RC=0）。计数/校准见 `notes/xmnpu-p3-sdk-sync-20261226-r77.md`。当前 v1 op 子集已包含 CumSum 主机 MVP，R76 的过时说明已加注更正。保持 R72–R76 计数校准与 AGENTS §5 原样。**仅主机/离线，未触设备/adb/su/NPU，不得写 device proven。**

## 2026-12-26 Round 76 ConvTranspose1d rank-3 N>1 host lowering 集成（主机/离线）

> 最新状态：Round 76（`flash/integrate-r76`，基线 `a43744e`）cherry-pick `qwen/ct1d-stage-b@642fe93`（Qwen 子代理 `local-qwen4-ct1d-b`，父 `e223119` Stage A，单提交，无冲突；保留 Round75 全部内容）集成 ONNX ConvTranspose rank-3 NCL `[N,C,L]` **N≥1**（Stage B 补齐 N>1）f16 主机 lowering：移除 `xmnpu_lowering.py` rank-3 CT N>1 fail-closed 门（保留 rank>3 拒绝），复用既有逐 batch 分解（零插入上采样与等效 Conv 逐 batch、`bias` 每 batch 仅加一次）于抬升 H=1、W=L 几何；N=1（Stage A）、rank-4 CT N=1/N>1 与 Conv1d 行为不变；无新 lowering 代码路径。限制：仅 host lowering/interpret（未真机/未生成 ELF）；rank>3、动态权重/偏置、直接 IR `auto_pad != NOTSET`、负等效 Conv pads fail-closed；importer：`output_padding` 越界 `E_ATTR_VALUE`、负输出空间维 `E_SHAPE_INFER`；逐 batch 上采样缓冲随 `N` 线性增长；下游 batch-aware 消费者未验证；无新 ELF/plan ABI/guard/preflight/阈值/默认行为/内核库/QA/waiver 改动。新增 `tools/test_xmnpu_onnx_convtranspose1d_batch.py` 35/35（13 正向 N=2/3 数值对拍 + 2 逐 batch 独立性（带 bias，与独立 N=1 逐位一致 `max_abs=0`）+ 5 负例，f16 容差 2e-2/DW 3e-2，max_abs 3.84e-4）；3 处陈旧测试断言更新（`test_xmnpu_onnx_convtranspose1d.py` #12、`test_xmnpu_onnx_convtranspose_batch.py` #11、`test_xmnpu_onnx_conv1d_batch.py`/`test_xmnpu_onnx_conv_batch.py` docstring）；`notes/xmnpu-p1-convtranspose1d.md` 增补 §8 并校准 §1/§3 支持口径。主机回归 46 套件全绿（convtranspose1d_batch 35/35、ct1d 30/30、ct 33/33、ct_batch 24/24、conv1d 13/13、conv1d_batch 19/19、conv_batch 15/15、conv_diag 6/6、convgen 43/43、combo 1/1、model_lib 8/8、IR 36/36、lowering 311/311、passes 35/35、gather/scatter/topk/erf/argmaxmin/gather_k64、guard 209/209、preflight 65/65、runner_preflight 14/14、frame_manifest 13/13、ULP 2 PASS、io_cache 17 PASS、memplan 40/40、tilegen 190/190、conv_ops --check-tpl 17/17、int8 全套、compile 32/32、onnx_conv --local-only 9/9、matmul_batch 19/19、matmul_rank2_m 24/24、gemm_rank2_m 30/30、fsr402_scale PASS、QA 26/26；全部 RC=0）。计数/校准见 `notes/xmnpu-p3-sdk-sync-20261226-r76.md`。保持 R72/R73/R74/R75 计数校准与 AGENTS §5 原样。**仅主机/离线，未触设备/adb/su/NPU，不得写 device proven。**

## 2026-12-26 Round 75 ConvTranspose1d rank-3 N=1 host lowering 集成（主机/离线）

> 最新状态：Round 75（`ice/integrate-r75c`，基线 `ea2496e`）cherry-pick `ice/ct1d-stage-a@e223119`（单提交，无冲突；保留 Round74 Gemm/MatMul 全部改动）集成 ONNX ConvTranspose rank-3 NCL `[N,C,L]` N=1 f16 主机 lowering：输入 lift `[N,C,1,L]`（物理 `[N,1,L,Cp]`、逻辑 NCL）、输出 lift `[N,M,1,OL]`，复用既有 2D CT 路径（zero-insertion 上采样 + 空间翻转等效 Conv；复用 stride/dilation/非对称 pads/output_padding/group/bias）；rank-4 CT N=1/N>1 与 Conv1d 行为不变。限制：仅 host lowering/interpret；rank-3 N>1 fail-closed `E_LOWERING`（待下游 batch-aware；`rank-3 NCL output N=%d > 1 unsupported`）；rank>3、动态权重、直接 IR `auto_pad != NOTSET`、负等效 Conv pads 均 fail-closed；importer：`output_padding` 越界 `E_ATTR_VALUE`、负输出空间维 `E_SHAPE_INFER`；无新 ELF/plan ABI/guard/preflight/阈值/默认行为。新增 `tools/test_xmnpu_onnx_convtranspose1d.py` 30/30（11 正例 + 6 负例，numpy fp64 scatter-add 对拍，f16 容差 2e-2/DW 3e-2，max_abs 4.09e-4）；5 处陈旧测试负例更新（ct/conv1d/conv1d_batch/ct_batch/conv_diag）。主机回归全绿（部分清单：convtranspose1d 30/30、ct 33/33、ct_batch 24/24、conv1d 13/13、conv1d_batch 19/19、conv_batch 15/15、diag 6/6、convgen 43/43、combo 1/1、model_lib 8/8、IR 36/36、lowering 311/311、passes 35/35、guard 209/209、preflight 65/65、runner_preflight 14/14、frame_manifest 13/13、ULP 2 PASS、io_cache 17 PASS、memplan 40/40、tilegen 190/190、conv_ops --check-tpl 17/17、int8 全套、compile 32/32、onnx_conv --local-only 9/9、gather_k64 13/13、gather/scatter/topk/erf/argmaxmin、fsr402_scale PASS、QA 26/26；全部 RC=0）。计数/校准见 `notes/xmnpu-p3-sdk-sync-20261226-r75.md`。保持 R72/R73/R74 计数校准与 AGENTS §5 原样。**仅主机/离线，未触设备/adb/su/NPU，不得写 device proven。**

## 2026-12-25 Round 65 P1 ArgMax/ArgMin 常量/静态输入 host MVP 集成补同步（仅主机/离线）

> 最新状态：Round 67（`ice/integrate-r67`，基线 `1f068da`）cherry-pick `ice/erf-gelu-mvp@640cf21`（+ 小修 `2fb62da`：ReferenceEvaluator 仅 ImportError 跳过；非法输入数断言结构化 E_GRAPH；补 f64/NaN±inf 用例与笔记；修正 `Graph.interpret` 陈旧 docstring），集成 Erf host importer+IR interpret MVP；lowering 显式 `E_LOWERING`（host-only）。Erf：ONNX opset 13–17，单输入/无属性/elementwise float f16/f32/f64，静态 shape；float64 `math.erf` 后 cast 回输入 dtype；const fold；NaN/+inf/-inf 语义。`Gelu/Swish` 未实现（提示保留）。**无 plan lowering/设备/新 ELF/runtime/kernel/guard/preflight/waiver/阈值/默认行为改动**；ScatterND lowering 仍暂停；未触 e35488f。主机回归（`.tmp_r67/`，全部 RC=0，fixture 缺口只读 symlink 主仓后复跑并移除）：py_compile PASS；erf 12/12；IR 36/36（registry 84）；lowering 311/311；passes 35/35；gather 12/12；scatter 12/12；gather_nd 15/15；gather_elements 15/15；scatter_elements 16/16；argmaxmin 18/18；topk 26/26；guard 209/209；preflight 65/65；runner_preflight 14/14；frame_manifest 13/13；convgen 43/43；ULP 2 PASS；Conv diag 6/6；convgen combo 1/1；io_cache_plan 17 PASS；memplan 40/40；tilegen 190/190；conv_ops --check-tpl 17/17；onnx_int8 3/3；int8 graph_compile 16/16；int8_quant_dd PASS；int8_qdq 6/6；compile 32/32；QA 26/26。计数实测（worktree，同步+提交后实测，最终提交口径）：root tools 270 py；notes 340 md / 343 files；sdk/xmnpu tools 270 py / notes 340 md / 343 files；sdk/xmnpu find 757/19,383,410 B；tracked `git ls-files sdk/xmnpu` 755/19,370,127 B；`du -sb sdk/xmnpu`=19,420,070 B（du 含本地未跟踪目录元数据）。Round66 主仓计数口径更正（main 1f068da 实测）：sdk/xmnpu find 1,485/297,771,572 B，`du -sb` 297,832,872 B，tracked 753/19,358,209 B（R65 erratum 后基线 tracked 749/19,293,319 B、find 1,481/297,706,682 B、du-sb 297,767,784 B）。详见 `notes/xmnpu-p3-sdk-sync-20261225-r67.md`。**仅主机/离线，未触设备/adb/su/NPU，未真机，不得写 device proven。**
> 最新状态：Round 65（`ice/integrate-r65`，基线 `33ac644`）cherry-pick `ice/argmaxmin-mvp@783beac`（按 hunk 解冲突，保留 Round64 Gather/Scatter 全部 op + ArgMax/ArgMin；IR registry 实测 80→82），集成 ArgMax/ArgMin host importer+IR interpret MVP；lowering 显式 `E_LOWERING`（host-only）。ArgMax/ArgMin：常量/静态输入；rank-0 按 ONNX 拒绝；axis/keepdims/select_last_index 校验；`select_last_index=0` tie 低索引优先；常量折叠。**无 plan lowering/设备/新 ELF/runtime/kernel/guard/preflight/waiver/阈值/默认行为改动**；ScatterND lowering 仍暂停；未触 e35488f。主机回归（`.tmp_r65/logs/r65_regress.log`，全部 RC=0）：py_compile PASS；argmaxmin 18/18；gather_elements 15/15；gather_nd 15/15；scatter_elements 16/16；scatter 12/12；gather 12/12；IR 36/36；lowering 311/311；passes 35/35；guard 209/209；preflight 65/65；runner_preflight 14/14；frame_manifest 13/13；convgen 43/43；ULP 2 PASS；Conv diag 6/6；convgen combo 1/1；io_cache_plan 17 PASS；memplan 40/40；tilegen 190/190；conv_ops --check-tpl 17/17；onnx_int8 3/3；int8 graph_compile 16/16；int8_quant_dd PASS；int8_qdq 6/6；QA 26/26（QA 首次因 worktree 缺 fsr4 tests npz 夹具失败为环境缺口，只读 symlink 主仓后复跑通过并移除 symlink）。**仅主机/离线，未触设备/adb/su/NPU，未真机，不得写 device proven**。终版（worktree 实测，同步后）：tools 268 py、notes 335 md/338 files、sdk/xmnpu tools 268 py/notes 335 md/338 files、sdk/xmnpu find 749/19,293,319 B（tracked 749/19,293,319 B；`du -sb` 19,329,299 B，worktree 无未入库 artifacts；含本轮新增 3 文件+后续计数口径更正）。Round64 计数校正（lead 合入后主仓实测 2026-12-25）：root tools 267 py、notes 333 md/336 files、sdk/xmnpu tracked 746 files/19,254,807 B、find 1,478 files/297,668,170 B、`du -sb` 297,729,100 B（R64 sync note 曾写 749/19,248,377 B，属 worktree/tracked 口径混用；以主仓实测为准）；base(85a6222) tracked 741/19,193,101 B（R63 sync note 19,191,658 B 差 +1,443 B）历史校正保留。详见 `notes/xmnpu-p3-sdk-sync-20261225-r65.md`。

## 2026-12-25 Round 64 P1 GatherElements+GatherND 常量索引 host MVP 集成补同步（仅主机/离线）

> 最新状态：Round 64（`ice/integrate-r64`，基线 `85a6222`）cherry-pick `ice/gatherelements-mvp@9c0e05c/4fc9a80` + `ice/gathernd-mvp@9a17e28/a658580`（按 hunk 解冲突，保留 Round63 ScatterElements + 两条新 op）并补 `901b583`（GatherElements interpret 误落 GatherND 分支修复），集成 GatherElements+GatherND host importer+IR interpret MVP；lowering 显式 `E_LOWERING`（host-only）。GatherElements：常量 indices/int64/静态 shape/axis 归一化（含负 axis）/负索引归一化/OOB+shape-rank-axis fail-closed。GatherND：常量 indices/int64/静态 shape/`batch_dims=0`（MVP）/负索引归一化/OOB+index_depth-rank-shape fail-closed。ReferenceEvaluator 对拍仅 ImportError 跳过、断言失败不吞。**无 plan lowering/设备/新 ELF/runtime/kernel/guard/preflight/waiver/阈值/默认行为改动**；ScatterND lowering 仍暂停。主机回归（`.tmp_r64/logs/r64_regress.log`，全部 RC=0）：py_compile PASS；gather_elements 15/15；gather_nd 15/15；scatter_elements 16/16；scatter 12/12；gather 12/12；IR 36/36；lowering 311/311；passes 35/35；guard 209/209；preflight 65/65；runner_preflight 14/14；frame_manifest 13/13；convgen 43/43；ULP 2 PASS；Conv diag 6/6；convgen combo 1/1；io_cache_plan 17 PASS；memplan 40/40；tilegen 190/190；conv_ops --check-tpl 17/17；onnx_int8 3/3；int8 graph_compile 16/16；int8_quant_dd PASS；int8_qdq 6/6；QA 26/26。**仅主机/离线，未触设备/adb/su/NPU，未真机，不得写 device proven**。终版（worktree 实测，同步后）：tools 267 py、notes 333 md/336 files、sdk/xmnpu tools 267 py/notes 333 md/336 files、sdk/xmnpu find 746/19,248,377 B（tracked 746/19,248,377 B，`du -sb` 19,284,185 B）。Round64 计数校正（Round65，lead 合入后主仓实测 2026-12-25）：主仓 sdk/xmnpu tracked 746 files/19,254,807 B、find 1,478 files/297,668,170 B、`du -sb` 297,729,100 B（R64 sync note 曾写 749/19,248,377 B，worktree/tracked 口径混用；以主仓实测为准）。Round63 口径校正：base(main 85a6222) tracked 实测 741/19,193,101 B（R63 sync note 19,191,658 B 差 +1,443 B；R63 acceptance “740/19,163,149 B”为预提交口径）。详见 `notes/xmnpu-p3-sdk-sync-20261225-r64.md`。

## 2026-12-25 Round 63 P1 ScatterElements 常量索引 host MVP 集成补同步（仅主机/离线）

> 最新状态：Round 63（`ice/integrate-r63`，基线 `a61a8d0`）cherry-pick `ice/scatterelements-mvp@3d8f625`/`5b6a53c`（+测试加固 1d2fe66）集成 ScatterElements host importer+IR interpret MVP；lowering 显式 `E_LOWERING`（host-only）。语义：`reduction=none`/缺省、indices initializer/常量 int64、全静态同 rank、axis 归一化（含负 axis）、负 indices 归一化、OOB `E_INDEX_OOB`、重复目标坐标 `E_SCATTER_DUPLICATE_INDEX`、非轴维 `indices.shape[i]<=data.shape[i]`（importer+interpret fail-closed `E_SHAPE_INFER`）。**无 plan lowering/设备/新 ELF/runtime/kernel/guard/preflight/waiver/阈值/默认行为改动**；ScatterND lowering 仍暂停。主机回归（`.tmp_r63/logs/`，全部 RC=0）：py_compile PASS；scatter_elements 16/16；scatter 12/12；IR 36/36；lowering 311/311；passes 35/35；guard 209/209；preflight 65/65；runner_preflight 14/14；frame_manifest 13/13；convgen 43/43；ULP 2 PASS；Conv diag 6/6；convgen combo 1/1；io_cache_plan 17 PASS；memplan 40/40；tilegen 190/190；conv_ops --check-tpl 17/17；onnx_int8 3/3；int8 graph_compile 16/16；int8_quant_dd PASS；int8_qdq 6/6；QA 26/26。**仅主机/离线，未触设备/adb/su/NPU，未真机，不得写 device proven**。终版（worktree 实测）：tools 265 py、notes 330 md/333 files、sdk/xmnpu tools 265 py/notes 330 md/333 files、sdk/xmnpu find 741 files/19,176,348 B（tracked 740/19,163,149 B，`du -sb` 19,217,932 B）。主仓 `/vol1/1000/DeepSeek 工作区/小米Pad项目/sdk/xmnpu`（含未入库 artifacts，R63 当时主仓基线）find 1,470/297,561,450 B，`du -sb` 297,611,662 B，tracked 738，untracked 732。Round62 notes 计数更正：328 md/331 files（Round62 文档写 327/330，漏计 1）。详见 `notes/xmnpu-p3-sdk-sync-20261225-r63.md`。

## 2026-12-25 16:05 Round 60 P1 LayerNormalization host lowering 集成补同步（仅主机/离线）

> 最新状态：Round 61（`ice/integrate-keepdims`，基线 `a660c63`）cherry-pick `ice/int8-reduce-keepdims@015fe7a`（base 6778e1b）集成 int8 `reduce_mean_f32` keepdims=1 host lowering；无新增 ELF/plan/guard/preflight/waiver/阈值/默认行为改动。语义：仅 `f32/NHWC/rank4/N=1/axes=[2,3]`；keepdims=1 输出逻辑 `[1,C,1,1]`/物理 `[1,1,1,C]`；keepdims=0 契约不变（`[1,C]/NC|logical`）；计算链路不变（copy2d+tile_add sequential sum+exact /N+flat copy）；其它 keepdims/axes/rank/N>1/非 f32 仍 fail-closed（`E_INT8_OP_UNSUPPORTED`）。主机回归：py_compile PASS；IR 36/36；lowering 311/311；passes 35/35；guard 209/209；preflight 65/65；runner_preflight 14/14；frame_manifest 13/13；convgen 43/43；ULP 2 PASS；Conv diag 6/6；convgen 组合 1/1；io_cache_plan 17 PASS；memplan 40/40；tilegen 190/190；conv_ops --check-tpl 17/17；onnx_int8 3/3；int8 graph_compile 16/16；int8_quant_dd PASS；int8_qdq 6/6；QA 26/26；全部 RC=0（日志 `.tmp_r61/logs/`）。**仅主机/离线，未触设备/adb/su/NPU，未真机，不得写 device proven**。终版 262 tools / 325 notes.md（notes/ 328 文件）、sdk/xmnpu tracked 733 文件 / 19,103,146 B，sdk/xmnpu 全部文件 733 / 19,103,146 B，`du -sb sdk/xmnpu`=19,138,212 B（worktree 实测）；主仓磁盘口径（含未入库 `sdk/xmnpu/artifacts`）Round61 合入后实测：sdk/xmnpu find 1,465 文件 / 297,516,307 B（Round60 实测 1,464/297,493,454 B + 本轮 sdk delta +1/+23,055 B）；`du -sb sdk/xmnpu` 合入后实测见报告。详见 `notes/xmnpu-p3-sdk-sync-20261225-r61.md`。

## 2026-12-26 Round 74 Gemm rank-2 M>1 host lowering 集成（主机/离线）

> 最新状态：Round 74（`ice/integrate-r74`，基线 `bb9106b`）cherry-pick `qwen/gemm-rank2-m@25b4450`（仅该提交）集成 Gemm rank-2 materialized A `[M,K]`（`M>1`）× const B `[K,N]` → `[M,N]` 主机 lowering（复用单图 1x1 conv GEMM，`conv_H=M`，f16/NLC，per-batch bias）；`M==1` 原路径字节不变。新增 `test_xmnpu_onnx_gemm_rank2_m.py` 30/30；`test_xmnpu_onnx_matmul_rank2_m.py` 24/24。限制：仅 host lowering/Gemm；`C` 仅支持标量/`[N]`/`[1,N]` 列广播，`[M,N]`/`[M,1]` 行广播 fail-closed `E_SHAPE_INFER`；`transA=1` fail-closed；convgen rank-2 M>1 未接入（显式 `E_LOWERING`）；batched/rank-3 Gemm importer 拒绝（rank-2 only）；MatMul 不变；无新 ELF/plan ABI/guard/preflight/阈值/默认行为。回归全绿（含 QA 26/26，全部 RC=0）。计数/校准见 `notes/xmnpu-p3-sdk-sync-20261226-r74.md`。保持 R72/R73 计数校准与 AGENTS §5 原样。**仅主机/离线，未触设备/adb/su/NPU，不得写 device proven。**

## 2026-12-26 Round 73 MatMul rank-2 M>1 host lowering 集成（主机/离线）

> 最新状态：Round 73（`ice/integrate-r73`，基线 `6adb5a9`）cherry-pick `qwen/matmul-rank2-m@c2adf39`（仅该提交）集成 MatMul rank-2 materialized A `[M,K]`（`M>1`）× const B `[K,N]` → `[M,N]` 主机 lowering（复用单图 1x1 conv GEMM，`conv_H=M`，f16/NLC）；`M==1` 原路径字节不变。新增 `test_xmnpu_onnx_matmul_rank2_m.py` 24/24；`matmul_batch` 19/19（原 M>1 fail-closed 项转正向数值）。限制：仅 host lowering/MatMul；**Gemm rank-2 M>1 仍 fail-closed**；convgen M>1 未接入（显式 `E_LOWERING`）；B 必须常量 rank-2；rank-3 batched `[B,M,K]` 为 Round72 能力；无新 ELF/plan ABI/guard/preflight/阈值/默认行为。回归全绿（含 QA 26/26，全部 RC=0）。R72 计数校准：19,572,250/297,985,613/298,047,913 B → 实测 **19,572,470/297,985,833/298,048,133 B**（差 220 B，已校准）。计数/校准见 `notes/xmnpu-p3-sdk-sync-20261226-r73.md`。**仅主机/离线，未触设备/adb/su/NPU，不得写 device proven。**

## 2026-12-26 Round 72 batched MatMul host lowering 集成（主机/离线）

> 最新状态：Round 72（`ice/integrate-r72`，基线 `e9b0ab9`）cherry-pick `qwen/matmul-batch@645e458`（lead 复核）集成 batched MatMul host lowering：A rank-3 `[B,M,K]` × B 常量 rank-2 `[K,N]` → `[B,M,N]`，逐 batch 1x1 conv GEMM（`xmnpu_lowering.py` +91；新增 `test_xmnpu_onnx_matmul_batch.py` 19 tests、`notes/xmnpu-p1-matmul-batch.md`）。rank-2 MatMul 行为不变。限制：B 必须常量 rank-2；A rank>3 / rank-2 `M>1` 仍 fail-closed；**不支持 batched Gemm**；**不支持 B rank-3 broadcast**；stock conv smem 超限时转 `E_LOWERING`（convgen batched GEMM 未接入）。回归（全部 RC=0，fixtures 仅临时只读 symlink 后删除）：py_compile PASS；matmul_batch 19/19；lowering 311/311；IR 36/36；model_lib 8/8；convtranspose 33/33；convtranspose_batch 24/24；conv1d_batch 19/19；conv_batch 15/15；conv1d 13/13；conv_diag 6/6；convgen 43/43；combo 1/1；passes 35/35；gather/scatter/gather_nd/gather_elements/scatter_elements/argmaxmin/topk/erf/gather_k64 全绿；guard 209/209；preflight 65/65；runner_preflight 14/14；frame_manifest 13/13；ULP 2 PASS；io_cache_plan 17 PASS；memplan 40/40；tilegen 190/190；conv_ops --check-tpl 17/17；onnx_int8 3/3；int8 graph_compile 16/16；int8_quant_dd PASS；int8_qdq 6/6；int8_qadd 6/6；compile 32/32；onnx_conv --local-only 9/9；fsr402_scale PASS（本地 full-chain）；QA 26/26。计数/校准见 `notes/xmnpu-p3-sdk-sync-20261226-r72.md`（Round73 校准 220B 字节误差）。**仅主机/离线，未触设备/adb/su/NPU，不得写 device proven。**

## 2026-12-26 Round 71 ConvTranspose batch N>1 + 陈旧测试断言校准（主机/离线）

> 最新状态：Round 71（`ice/integrate-r71`，基线 `0f8923d`）cherry-pick `qwen/convtranspose-batch@27c78a6`（Qwen 子代理，lead 复核）集成 rank-4 ConvTranspose f16 `N>1` 主机逐 batch lowering（逐 batch 复用现有单图 CT 路径；stride 零插入/上采样按 batch offset；单次 bias；`N==1` 逐字节不变）。rank-3 ConvTranspose1d `N>1` 仍 `E_LOWERING` fail-closed；下游 batch-aware 未验证；逐 batch 上采样缓冲随 `N` 线性增长；无设备/新 ELF/runtime/plan/kernel ABI。陈旧测试断言校准（非 lowering 修复）：main 0f8923d 上 `test_xmnpu_convtranspose.py` 原 31/32（`diag_weight_rank3` 期待旧 `E_LOWERING`，实际正确行为 `E_SHAPE_INFER`）→ 校准后 33/33。主机回归全绿（convtranspose 33/33、convtranspose_batch 24/24、conv1d_batch 19/19、conv1d 13/13、conv_batch 15/15、diag 6/6、IR 36/36、lowering 311/311、QA 26/26 等全部 RC=0）。计数/校准见 `notes/xmnpu-p3-sdk-sync-20261226-r71.md`。**仅主机/离线，未触设备/adb/su/NPU，不得写 device proven。**

## 2026-12-25 Round 70 Conv1d Stage C batch N>1（主机/离线）

> 最新状态：Round 70（`ice/integrate-r70`，基线 `3e28509`）cherry-pick `qwen/conv1d-batch@d8729e6`（Qwen 子代理，lead 复核）集成 Conv1d rank-3 NCL f16 `N>1` Stage C 主机逐 batch lowering（`extract(copy2d) -> 单 batch Conv1d（复用现有单图路径） -> assemble(copy2d)`；单次 bias；`N==1` 路径不变）。Conv2D rank-4 / Conv1d rank-3 `N>1` 走逐 batch 分解；ConvTranspose `N>1` 仍 `E_LOWERING` fail-closed；图 IO 已是 N-aware；下游 batch-aware 与 `pack_input/unpack_output` rank-3 NLC/NCL staging 为既有/后续限制；无设备/新 ELF/runtime/plan/kernel ABI。主机回归全绿（conv1d_batch 19/19、conv1d 13/13、conv_batch 15/15、diag 6/6、IR 36/36、lowering 311/311、QA 26/26 等全部 RC=0）。计数/校准见 `notes/xmnpu-p3-sdk-sync-20261225-r70.md`。**仅主机/离线，未触设备/adb/su/NPU，不得写 device proven。**

## 2026-12-25 Round 69 Stage B Conv batch N>1 + 测试卫生收尾（主机/离线）

> 最新状态：Round 69（`ice/integrate-r69`，基线 `526bd24`）cherry-pick `qwen/conv-batch-n@1ce252c+ef30997`（Qwen 子代理，lead 复核）集成 rank-4 Conv2D f16 `N>1` Stage B 主机逐 batch lowering（`extract(copy2d) -> 单图 conv（复用 stock/convgen） -> assemble(copy2d)`；单次 bias；`N==1` 路径不变）；Conv1d N>1/ConvTranspose N>1 仍 `E_LOWERING` fail-closed；下游 batch-aware 限制；无设备/新 ELF/runtime/plan/kernel ABI。cherry-pick `ice/test-hygiene2@c1a7bf2`（fsr402_scale 异常/静默跳过收敛、argmaxmin checker 收窄、gather_k64 BaseException->Exception、int8_qadd 仅 ImportError）。适配 `test_xmnpu_p1_conv_diagnostics.py`（root+SDK）N=2 预期。主机回归全绿（conv_batch 15/15 max_abs<=~0.0083、conv1d 13/13、onnx_conv --local-only 9/9、QA 26/26 等全部 RC=0）。计数/校准见 `notes/xmnpu-p3-sdk-sync-20261225-r69.md`。**仅主机/离线，未触设备/adb/su/NPU，不得写 device proven。**

## 2026-12-25 Round 68 Conv1d Stage A 集成 + 提示/注释/测试卫生清理（主机/离线）

> 最新状态：Round 68（`ice/integrate-r68`，基线 `3ecef7d`）集成 Conv1d rank-3 NCL Stage A host lowering（`ice/conv-batch-rank3@efa41d7`，仅 N=1；N>1 fail-closed `E_LOWERING`；无 Stage B/设备/新 ELF）；清理 3 条陈旧 `_UNSUPPORTED_HINTS`（ScatterND/QLinearMatMul/Resize，handler 已存在）并做 Qwen 审计（lead 核验）注释/提示文案修正（无生产行为变更）；cherry-pick `qwen/test-hygiene@15c97d9`（ReferenceEvaluator/onnxruntime 仅 ImportError，断言不吞）；更新 `AGENTS.md` 本地 Qwen 子代理口径（可与免费模型同时使用，Qwen4 单并发）。主机回归全绿（conv1d 13/13、onnx_conv --local-only 9/9、QA 26/26 等全部 RC=0）。计数/256B 校准见 `notes/xmnpu-p3-sdk-sync-20261225-r68.md`。**仅主机/离线，未触设备/adb/su/NPU，不得写 device proven。**

## 2026-12-25 15:33 Round 59 ULP Phase 1 主机仿真 + Conv 支持矩阵/诊断 + Scatter 调研集成补同步（时间按 b4d5ab5 修正）

> 最新状态：Round 59（ice/integrate-r59，基线 `b955a43`）无冲突 cherry-pick `free-beam/ulp-fix`（`666dfd5`/`692fec3`/`68507bc`）、`free-beam/conv-general`（`90ab4e8`/`c996181`）、`ice/p1-scatter-survey`（`db682d6`），仅主机/离线：新增 ULP Phase 1 主机仿真/设计/测试与 Conv 支持矩阵/诊断/Scatter 调研笔记，无生产 lowering 改动。**ULP Phase 1 仅 host 仿真/设计与可行性，非设备验证；严格 ULP 口径决策（Path A/C）仍待用户确认、未定**；**Scatter 未实现、未设备验证**。未集成 ULP Phase 2 报告/ULP 审计笔记/LN lowering/int8 keepdims；未改 guard/阈值/默认行为/验收口径。主机证据：ULP 仿真 aggregate max current 94 ULP vs fused 1 ULP、MobileNet-like block current max 1024 vs fused 0 ULP；ULP 两测试、Conv 诊断 6/6、convgen 组合 1/1、convgen 43/43；全量回归 IR 36/36、lowering 291/291、passes 35/35、guard 209/209、preflight 65/65、runner_preflight 14/14、frame_manifest 13/13、tilegen 190/190、`--check-tpl` 17/17、QA 26/26，全部 RC=0。**未触设备/adb/su/NPU，不得写 device proven**。详见 `notes/xmnpu-p3-sdk-sync-20261225-r59.md`；SDK 730 文件 / `18,999,807` B。同步工具/笔记镜像与字节 SHA 见该记录。

## 2026-12-25 10:48 Round 52 P2 静态 N 行 TMA 离线生成器集成补同步

> 最新状态：Round 58（ice/integrate-fusion，基线 `ab7000b`）按序 cherry-pick `free-beam/fusion-impl`（`6e0b614`/`9cb5917`/`ae315f6`/`ebcba0e`）集成 P3 QDQ/Conv 保守融合原型：新增 opt-in `qdq_conv` pass（不在 `DEFAULT_PASSES`，**默认关闭**）；仅匹配特定 `QuantizeLinear->DequantizeLinear->Conv(f32)->QuantizeLinear->DequantizeLinear` 且满足保守门控/误差界才改写为 `QuantizeLinear->QLinearConv->DequantizeLinear`；per-channel 对称 int8 权重量化为**近似/非逐位**。**仅主机/离线**，未触设备/ADB/NPU，不得写 device proven；未新增 ELF/plan；未改 guard/preflight/quantization policy/默认 pipeline。主机回归 green（passes 35/35、IR 36/36、lowering 291/291、compile 32/32、guard 209/209、preflight 65/65、runner_preflight 14 PASS、QA 26/26；int8 qdq 6/6、qadd 6/6、qgap 5/5、qmm 5/5、graph_compile 14/14、quant_dd PASS）。同步 2 工具 + 5 篇 notes；root/SDK 共享文件 SHA-256 一致；终版 **256 tools / 318 notes.md**（notes/ 321 文件）、sdk/xmnpu **720 tracked 文件 / 18,931,931 B**（本 worktree 磁盘口径；Round56 主仓磁盘口径——含主仓未入库 sdk/xmnpu/artifacts——同口径计算 **1,452 文件 / 297,345,909 B**）。详见 `xmnpu/notes/xmnpu-p3-fusion-qdq.md`、`xmnpu/notes/xmnpu-p3-sdk-sync-20261225-fusion-qdqconv.md`、`xmnpu/notes/xmnpu-toolchain-status.md` §111。

## 2026-12-25 10:25 Round 50 P1 Relu/Clip 布局扩展集成补同步

> 最新状态：Round 50（lead 集成；free-beam 只读复核 PASS，未使用 iceman）集成 `free-beam/reluclip-layout`（tip `6c6dd21`）到 `free-beam/integrate-reluclip`（基线主仓 HEAD `6188178`，含 Round 49 Neg/Abs）；合并冲突最小 hunk 解决，同时保留 Neg/Abs 与 Relu/Clip；`tools/xmnpu_lowering.py::_lower_relu` / `_lower_clip` 复用 `_f32_activation_layout` / `_ready_after_f32_activation`，支持 rank-4 NHWC、rank-3 NLC、rank-2 NC；Clip 零拷贝与输入式界限、空张量 `E_LOWERING`；f16 计算链与 TileBackend hook 保持。`tools/test_xmnpu_lowering.py` 286→**291/291**（Neg/Abs 5 + Relu/Clip 11，无漏/重），`tools/test_xmnpu_tilegen.py` **190/190**；主机全量回归 IR 35/35、lowering 291/291、passes 29/29、compile 32/32、guard 209/209、preflight 65/65、robustness 40/40、QA 26/26；**仅主机/离线，未触设备/ADB、无新 ELF/plan、未改 guard/preflight 规则或 waiver、未真机**。同步受影响文件（2 工具与 4 篇 notes，含 `xmnpu/notes/xmnpu-p1-reluclip-layouts.md` 与 `xmnpu/notes/xmnpu-p1-sdk-sync-20261225-reluclip-layouts.md`）；root/SDK 共享文件 SHA-256 一致；终版 **247 tools / 302 notes.md**（notes/ 305 文件）、sdk/xmnpu **1,426 文件**（字节以最终求和为准）。详见 `xmnpu/notes/xmnpu-p1-reluclip-layouts.md`、`xmnpu/notes/xmnpu-p1-sdk-sync-20261225-reluclip-layouts.md`、`xmnpu/notes/xmnpu-toolchain-status.md` §104。

## 2026-12-25 10:15 Round 49 P1 Neg/Abs 布局扩展集成补同步

> 最新状态：Round 49（lead 集成；free-beam 只读复核 PASS，未使用 iceman）集成 `free-beam/negabs-layout`（tip `025b9e2`）到 `free-beam/integrate-negabs`（基线 `900f102`）；`tools/xmnpu_lowering.py::_lower_neg_abs` 复用 `_f32_activation_layout` / `_ready_after_f32_activation`，支持 rank-4 NHWC（ready.nhwc=True）并正确传播 nhwc、N/H/W/C/Cp；rank-4 NCHW/rank-3 NLC/rank-2 NC 保持，空张量结构化 `E_LOWERING`，f16 语义不变。`tools/test_xmnpu_lowering.py` 275→**280/280**（+5 checks），`tools/test_xmnpu_tilegen.py` **190/190**；主机全量回归 IR 35/35、lowering 280/280、passes 29/29、compile 32/32、guard 209/209、preflight 65/65、robustness 40/40、QA 26/26；**仅主机/离线，未触设备/ADB、无新 ELF/plan、未改 guard/preflight 规则或 waiver、未真机**。同步 2 工具与 4 篇 notes（含 `xmnpu/notes/xmnpu-p1-negabs-layouts.md` 与 `xmnpu/notes/xmnpu-p1-sdk-sync-20261225-negabs-layouts.md`）；root/SDK 共享文件 SHA-256 一致；终版 **247 tools / 300 notes.md**（notes/ 303 文件）、sdk/xmnpu **1,424 文件**（字节以最终求和为准）。详见 `xmnpu/notes/xmnpu-p1-negabs-layouts.md`、`xmnpu/notes/xmnpu-p1-sdk-sync-20261225-negabs-layouts.md`、`xmnpu/notes/xmnpu-toolchain-status.md` §103。

## 2026-12-25 09:40 P4 CI 自包含主机回归 17→21 项补同步（最新）

> 最新状态：Round 48（lead，free-beam 只读复核 **PASS**，未使用 iceman）在 `.github/workflows/xmnpu-local-ci.yml` 的 self-contained 步骤新增 `test_xmnpu_phase.py` 37/37、`test_xmnpu_kgraph_runner_cli.py` 19/19、`test_xmnpu_p3_queue.py`（19 tests OK）、`test_xmnpu_p4_queue.py`（13 tests OK）；自包含主机回归 **17→21 项**。干净归档 `git archive HEAD`（da5cea2）+ 覆盖 workflow、无 assets/prepared/golden → **21/21 rc=0**；PyYAML jobs=host-local,device-smoke、21 命令；主仓全量主机回归 IR 35/35、lowering 275/275、passes 29/29（23.96s）、compile 32/32、guard 209/209、preflight 65/65、robustness 40/40、QA 26/26；**仅 CI/文档，未改编译器/内核/guard/preflight、未触设备/ADB、无新 ELF/plan、未真机**。workflow 仅根仓库、不入 SDK；同步 4 篇 notes（新增主笔记与同步记录 `notes/xmnpu-p4-ci-more.md`、`notes/xmnpu-p4-sdk-sync-20261225-ci-more.md`，更新 toolchain/acceptance）；root/SDK 共享 notes SHA-256 一致；终版 **247 tools / 298 notes.md**（notes/ 301 文件）、sdk/xmnpu **1,422 文件 / 297003629 B**。详见 `xmnpu/notes/xmnpu-p4-ci-more.md`、`xmnpu/notes/xmnpu-p4-sdk-sync-20261225-ci-more.md`、`xmnpu/notes/xmnpu-toolchain-status.md` §102。

## 2026-12-25 09:10 P2 LeakyRelu 布局通用化补同步

> 最新状态：Round 47（lead 实现；free-beam 只读复核 PASS，未使用 iceman）在 `tools/xmnpu_lowering.py::_lower_leakyrelu` 复用 `_f32_activation_layout` 与 `_ready_after_f32_activation`，把 LeakyRelu 的 legacy 四算子与 TileBackend hook 两条路径扩到 rank-4 NCHW/NHWC、rank-3 NLC、rank-2 NC；默认 `tile_backend=None` 行为不变。f16 数值语义与 legacy 一致，唯一允许差异为输入 `+0.0` 时 legacy `-0.0` 与 TileIR `+0.0` 的零符号；alpha 按 f16 舍入，NaN/±Inf 传播一致；空张量结构化 `E_LOWERING`，f32 输出未接入。`tools/test_xmnpu_lowering.py` 273→**275/275**（+2 checks），`tools/test_xmnpu_tilegen.py` **190/190**；free-beam 只读复核 PASS（全 65536 f16 位型 direct generated bitwise equal、fallback 完整 legacy、6 种空 shape 结构化拒绝；未修改仓库）；主机全量回归 IR 35/35、lowering 275/275、passes 29/29、compile 32/32、guard 209/209、preflight 65/65、robustness 40/40、QA 26/26；**仅主机/离线，未触设备/ADB、无新 ELF/plan、未改 guard/preflight 规则或 waiver、未真机**。同步 2 工具与 4 篇 notes（含主笔记 `xmnpu/notes/xmnpu-p2-leakyrelu-layouts.md` 与 `xmnpu/notes/xmnpu-p2-sdk-sync-20261225-leakyrelu-layouts.md`）；root/SDK 共享文件 SHA-256 一致；终版 **247 tools / 296 notes.md**（notes/ 299 文件）、sdk/xmnpu **1,420 文件 / 296985710 B**。详见 `xmnpu/notes/xmnpu-p2-leakyrelu-layouts.md`、`xmnpu/notes/xmnpu-p2-sdk-sync-20261225-leakyrelu-layouts.md`、`xmnpu/notes/xmnpu-toolchain-status.md` §101。

## 2026-12-25 08:55 P2 TileBackend HardSigmoid 生成 hook 补同步

> 最新状态：Round 46（lead 实现；free-beam 只读复核 PASS，未使用 iceman）在 `tools/xmnpu_tilegen.py` 新增 `TileBackend.lower_hardsigmoid`（f32 affine→clamp，单 `tile_pointwise`；C<Cp 时第二输入为 f16 0/1 mask，C==Cp 单输入）；`tools/xmnpu_lowering.py::_lower_hardsigmoid` 在 `tile_backend` 启用时优先走生成节点并维护 ready/stats，否则完整回退 legacy（默认 `tile_backend=None` 行为不变）。有限值/±Inf 与 legacy 位级一致；NaN 仅数值等价（lowering 全 65536 f16 位型穷举 2044 个 NaN payload 位型差，direct generated 位级一致）；`alpha`/`beta` 非有限时回退 legacy。`tools/test_xmnpu_lowering.py` 269→**273/273**，`tools/test_xmnpu_tilegen.py` **190/190**；主机全量回归 IR 35/35、lowering 273/273、passes 29/29、compile 32/32、guard 209/209、preflight 65/65、robustness 40/40、QA 26/26；**仅主机/离线，未触设备/ADB、无新 ELF/plan、未改 guard/preflight 规则或 waiver、未真机**。同步 3 工具与 4 篇 notes（含 `xmnpu/notes/xmnpu-p2-sdk-sync-20261225-hardsigmoid.md`）；root/SDK 共享文件 SHA-256 一致；终版 **247 tools / 294 notes.md**（notes/ 297 文件）、sdk/xmnpu **1,418 文件 / 296961864 B**。详见 `xmnpu/notes/xmnpu-p2-hardsigmoid-tileir.md`、`xmnpu/notes/xmnpu-p2-sdk-sync-20261225-hardsigmoid.md`、`xmnpu/notes/xmnpu-toolchain-status.md` §100。

## 2026-12-25 08:30 P2 TileBackend HardSwish / LeakyRelu 生成 hook 补同步

> 最新状态：Round 45（lead 实现；free-beam 只读复核 PASS，未使用 iceman）在 `tools/xmnpu_tilegen.py` 新增 `TileBackend.lower_hardswish`（f32 compute，单节点 `x*clip(x/6+0.5,0,1)`）与 `lower_leakyrelu`（f16 compute，单节点 `max(x,0)+min(x,0)*alpha`，alpha 按 f16 舍入）；`tools/xmnpu_lowering.py` 的 `_lower_hardswish` / `_lower_leakyrelu` 在 `tile_backend` 启用时优先走生成节点并维护 ready/stats，否则保持 legacy 路径；默认 `tile_backend=None` 完全不变（`tileir_ops=0`）。HardSwish 与 legacy 位级一致；LeakyRelu 数值一致，但 `+0.0` 输入时 legacy `-0.0` 可为 TileIR `+0.0`（仅该零符号差异）；LeakyRelu 仍仅 rank-4 NCHW、NHWC/rank-3/rank-2 未支持，f32 dtype 未接入 lowering，HardSigmoid 未接入（padding mask 语义）。`tools/test_xmnpu_lowering.py` 267→**269/269**，`tools/test_xmnpu_tilegen.py` **190/190**；free-beam 复核 PASS（独立探针全 65536 f16 位型、C=5→Cp=16、legacy 默认不变；未触设备；非阻断发现已记录主笔记 §6/§7）。主机全量回归 IR 35/35、lowering 269/269、passes 29/29、compile 32/32、guard 209/209、preflight 65/65、robustness 40/40、QA 26/26；**仅主机/离线，未触设备/ADB、无新 ELF/plan、未改 guard/preflight 规则或 waiver、未真机**。同步 3 工具与 4 篇 notes（含主笔记与 `xmnpu/notes/xmnpu-p2-sdk-sync-20261225-act-tileir.md`）；终版 **247 tools / 292 notes.md**（notes/ 295 文件）、sdk/xmnpu **1,416 文件 / 296931399 B**。详见 `xmnpu/notes/xmnpu-p2-act-tileir.md`、`xmnpu/notes/xmnpu-p2-sdk-sync-20261225-act-tileir.md`、`xmnpu/notes/xmnpu-toolchain-status.md` §99。

## 2026-12-25 07:56 P1 Pad rank-3/rank-2 零填充 lowering 补同步

> 最新状态：Round 44（free-beam 在隔离 worktree 实现，提交 `57fd174`；独立只读复核 `beam-pad-review` PASS，未使用 iceman）在 `tools/xmnpu_lowering.py::_lower_pad` 扩展 rank-3 NLC `[N,L,C]`（pads 长度 6）与 rank-2 NC `[N,C]`（pads 长度 4）的 constant-zero lowering；channel pad 用 `Cp_out` 行步长与 `pc0` 偏移，rank-4 行为不变；负 pad/空维/shape 不匹配/reflect/edge/非零 constant/不支持布局结构化拒绝；rank-3 channel pad 保留 N≤4096 copy2d 节点上限。`tools/test_xmnpu_lowering.py` 253→**267/267**（新增 14 个检查）；独立复核官方 267/267、独立探针 **39/39 PASS**，无阻断问题；主机全量回归 IR 35/35、lowering 267/267、passes 29/29、compile 32/32、guard 209/209、preflight 65/65、robustness 40/40、QA 26/26；**仅主机/离线，未触设备/ADB、无新 ELF/plan、未改 guard/preflight 规则或 waiver、未真机**。同步 2 工具与 4 篇 notes（含主笔记与 `xmnpu/notes/xmnpu-p1-sdk-sync-20261225-pad-rank.md`）；root/SDK 共享文件 SHA-256 一致；终版 **247 tools / 290 notes.md**（notes/ 293 文件）、sdk/xmnpu **1,414 文件 / 296903093 B**。详见 `xmnpu/notes/xmnpu-p1-pad-rank.md`、`xmnpu/notes/xmnpu-toolchain-status.md` §98、`xmnpu/notes/xmnpu-p1-sdk-sync-20261225-pad-rank.md`。

## 2026-12-25 07:34 P1 HardSigmoid/HardSwish 主机 lowering 补同步

> 最新状态：Round 43（lead 实现；free-beam 只读复核 PASS，未使用 iceman）在 P1 lowering 新增 HardSigmoid/HardSwish（rank-4 逻辑 NCHW/NHWC、rank-3 NLC、rank-2 NC；f32 计算、单次 f16 输出；HardSigmoid alpha/beta padded channels 掩码 0，HardSwish `x*clip(x/6+0.5,0,1)`；空张量与不支持 rank 结构化 `E_LOWERING`）；`tools/test_xmnpu_lowering.py` 248→**253/253**；复核 24 个 rank-4 + 大用例/rank-3/rank-2、NHWC 链误差均 0.0、NHWC 链 0 copy2d/transpose、C=5 padded channels 全 0、空/rank-1 拒绝；主机回归 IR 35/35、lowering 253/253、passes 29/29、compile 32/32、guard 209/209、preflight 65/65、robustness 40/40、QA 26/26；**仅主机/离线，未触设备/ADB、无新 ELF/plan、未改 guard/preflight 规则或 waiver、未真机**。同步 2 工具与 4 篇 notes（含 `xmnpu/notes/xmnpu-p1-sdk-sync-20261225-act-ext.md`）；root/SDK 共享文件 SHA-256 一致；终版 **247 tools / 288 notes.md**（notes/ 291 文件）、sdk/xmnpu **1,412 文件 / 296870552 B**。详见 `xmnpu/notes/xmnpu-p1-act-ext.md`、`xmnpu/notes/xmnpu-toolchain-status.md` §97、`xmnpu/notes/xmnpu-p1-sdk-sync-20261225-act-ext.md`。

## 2026-12-25 07:10 P4 e2e 证据 JSON 入库补同步

> 最新状态：Round 42（lead 实现；free-beam 只读复核 PASS）把 Round 41 引用的 13 个 int8/非 CNN 小证据 JSON 复制入 tracked `models/reports/e2e_evidence_20261223/`（258919 B），`models/models.json` 的 e2e report/evidence/device_result 改引用 tracked 副本并记录 `*_source`/`*_sha256`（`evidence_tracking`、`updated_at=2026-12-25T07:04:59+08:00`）；新增 registry 第 5 项 `test_e2e_evidence_files_are_tracked_and_consistent`（引用/哈希/关键 compare/来源一致），**5/5 PASS**；主机回归 IR 35/35、lowering 248/248、passes 29/29、compile 32/32、guard 209/209、preflight 65/65、robustness 40/40、QA 26/26；**仅证据拷贝/元数据/测试/文档，未触设备/ADB、未新跑模型、无新 ELF/plan、未改编译器/guard/preflight**。同步更新 1 测试与 4 篇 notes（含同步记录 `xmnpu/notes/xmnpu-p4-sdk-sync-20261225-e2e-evidence.md`），root/SDK 共享文件 SHA-256 一致；终版 **247 tools / 286 notes.md**（notes/ 289 文件）、sdk/xmnpu **1,410 文件 / 296837076 B**。`models/models.json`、`models/reports/`、`README.md` 仅根仓库、不进 SDK；详见 `xmnpu/notes/xmnpu-p4-e2e-evidence.md`、`xmnpu/notes/xmnpu-toolchain-status.md` §96、`xmnpu/notes/xmnpu-p4-sdk-sync-20261225-e2e-evidence.md`。

## 2026-12-25 06:57 P4 e2e 元数据快照校准补同步

> 最新状态：Round 41（lead 实现；free-beam 只读复核 PASS）校准 `models/models.json` 顶层 `e2e_summary` 与 23 模型逐模型 `e2e`：旧 18 模型快照保留为 `e2e_summary_history_20261222`，新 summary model_count=23 / 22 device pass / 1 历史 local fail（int8 两模型 exact diff=0；非 CNN 5 模型 f16 atol=rtol=0.02 单独门禁；tinyyolov3 仍 v1 非目标 fail）；新增防漂移测试 `test_e2e_summary_metadata_matches_registry`，registry 3→4/4；主机回归 IR 35/35、lowering 248/248、passes 29/29、compile 32/32、guard 209/209、preflight 65/65、robustness 40/40、QA 26/26；**仅元数据/测试/文档，未触设备/ADB、未新跑模型/无新 ELF/plan、未改编译器/guard/preflight**。同步更新 1 测试与 4 篇 notes、新增主笔记与同步记录；root/SDK 共享文件 SHA-256 一致；终版 **247 tools / 284 notes.md**（notes/ 287 文件）、sdk/xmnpu **1,408 文件 / 296815203 B**。详见 `xmnpu/notes/xmnpu-p4-e2e-snapshot.md`、`xmnpu/notes/xmnpu-toolchain-status.md` §95、`xmnpu/notes/xmnpu-p4-sdk-sync-20261225-e2e-snapshot.md`。

## 2026-12-25 06:30 P4 CI 自包含主机回归 10→17 项与 ops 测试修复补同步

> 最新状态：Round 40（lead 实现；free-beam 只读复核 PASS）完成仅 CI/测试/文档扩展：`.github/workflows/xmnpu-local-ci.yml` self-contained 主机回归 10→17 项（新增 layout_ops 30/30、convtranspose 22/0、pool 13、bcast 16、ops_kernels 8/8、tileir_loop 15/15、p2_tmaloop 237），并修复 `tools/test_xmnpu_ops_kernels.py` 两处 Round 34 后过期断言（docstring 补 prod、删除 `mode="prod"` 旧拒绝用例，保留 21 rejection cases）；修复后 8/8 PASS。干净归档（`git archive HEAD` 2039c6f + overlay，无 artifacts/prepared/golden）17/17 命令 rc=0，PyYAML OK；free-beam 复核 PASS（17/17 rc=0、8/8+21 cases；未使用 iceman）。主机回归 IR 35/35、lowering 248/248、passes 29/29、compile 32/32、guard 209/209、preflight 65/65、robustness 40/40、QA 26/26；**仅 CI/测试/文档，未触设备/ADB、无新 ELF/plan、未改编译器/guard/preflight 规则或 waiver**。同步更新 1 测试与 3 篇 notes、新增主笔记与同步记录；root/SDK 共享文件 SHA-256 一致；终版 **247 tools / 282 notes.md**（notes/ 285 文件）、sdk/xmnpu **1,406 文件 / 296792827 B**。详见 `xmnpu/notes/xmnpu-p4-ci-expand.md`、`xmnpu/notes/xmnpu-toolchain-status.md` §94、`xmnpu/notes/xmnpu-p4-sdk-sync-20261225-ci-expand.md`。

## 2026-12-25 06:05 P1 Softmax rank-4 NHWC 最后一轴主机 lowering 补同步

> 最新状态：Round 39（lead 实现；free-beam 只读复核）完成仅主机 P1 Softmax 扩展：rank-4 逻辑 NHWC `[N,H,W,C]`（物理 `[N,H,W,Cp]`）支持最后一轴 `axis=3/-1`，复用 `xmnpu_ops.softmax_f16`（`rows=N*H*W, cols=C, cp=Cp`），C 不必为 16 倍数、padding 列清零；校验 ready shape/Cp，输出保持 NHWC 逻辑布局并由既有 `unpack_output` 解包；空张量以 `E_LOWERING` 拒绝，`rows>60000` 上限保留；NCHW `axis=1`、rank-2/rank-3 不变，NHWC 非末轴仍拒绝。`tools/test_xmnpu_lowering.py` 243→**248/248**（+3 NHWC checks、+2 空张量 checks）。free-beam 只读复核 PASS（复核时点 246/246；8 NHWC + 3 NCHW + rank2/3 独立探针通过，max abs ≤0.00028800964；Low 空张量项已修；未使用 iceman）。主机回归 IR 35/35、lowering 248/248、passes 29/29、compile 32/32、guard 209/209、preflight 65/65、robustness 40/40、QA 26/26；**仅主机/离线，未触设备/ADB、无新 ELF/plan、未改 guard/preflight 规则或 waiver**。同步更新 2 工具与 4 篇 notes（新增主笔记与同步记录 `xmnpu/notes/xmnpu-p1-sdk-sync-20261225-softmax-nhwc.md`，更新 toolchain §93/acceptance），root/SDK 共享文件 SHA-256 一致；终版 **247 tools / 280 notes.md**（notes/ 283 文件）、sdk/xmnpu **1,404 文件 / 296777403 B**。详见 `xmnpu/notes/xmnpu-p1-softmax-nhwc.md`、`xmnpu/notes/xmnpu-toolchain-status.md` §93、`xmnpu/notes/xmnpu-p1-sdk-sync-20261225-softmax-nhwc.md`。

## 2026-12-25 05:47 P1 Pad 四维零填充扩展主机 lowering 补同步

> 最新状态：Round 38（lead 实现；free-beam 只读复核）完成仅主机 P1 Pad 扩展：`_lower_pad` 支持 rank-4 NCHW constant-0 的 8 值 pads batch/channel/H/W 四维（无 channel pad 走 per-N spatial 快路径；有 channel pad 按 `(n,h)` copy2d、`copy=C`、`src_row=Cp`/`dst_row=Cp_out`、`N*H<=4096`）；空张量输入/输出以 `E_LOWERING` 拒绝；reflect 仍仅 spatial H/W；非零 constant/edge/负 pads/rank!=4 仍拒绝。`tools/test_xmnpu_lowering.py` 232→**239/239**→**243/243**（+7 四维 Pad checks、+4 复核边界 checks）。free-beam 只读复核 PASS（复核时点 239/239；独立探针 5 代表+30 随机全部通过，max abs error ≤0.00065135956；Medium 空维度/上限边界已修；未使用 iceman）。主机回归 IR 35/35、lowering 243/243、passes 29/29、compile 32/32、guard 209/209、preflight 65/65、robustness 40/40、QA 26/26；**仅主机/离线，未触设备/ADB、无新 ELF/plan、未改 guard/preflight 规则或 waiver**。同步更新 2 工具与 4 篇 notes（新增主笔记与同步记录 `xmnpu/notes/xmnpu-p1-sdk-sync-20261225-pad-general.md`，更新 toolchain §92/acceptance），root/SDK 共享文件 SHA-256 一致；终版 **247 tools / 278 notes.md**（notes/ 281 文件）、sdk/xmnpu **1,402 文件 / 296752556 B**。详见 `xmnpu/notes/xmnpu-p1-pad-general.md`、`xmnpu/notes/xmnpu-toolchain-status.md` §92、`xmnpu/notes/xmnpu-p1-sdk-sync-20261225-pad-general.md`。

## 2026-12-25 05:28 P1 Transpose 通道轴保持布局扩展主机 lowering 补同步

> 最新状态：Round 37（lead 实现；free-beam 只读复核）完成仅主机 P1 Transpose 扩展：`_lower_transpose` 支持 rank-4 NHWC 逻辑输入/输出（NHWC→NCHW `p[1]==3`、NCHW→NHWC `p[3]==1`、NHWC→NHWC `p[3]==3`）与 rank-3 NLC `p[2]==2`，NCHW `p[1]==1` 统一走 helper；复用 `xmnpu_layout_ops.transpose` + dry-run，把 expand_ir/材化 `SystemExit` 转 `E_LOWERING`；修复 `unpack_output` 的 NHWC 4D 解包 bug；通道轴被置换的 rank-4/rank-3 仍拒绝。`tools/test_xmnpu_lowering.py` 218→**231/231**→**232/232**（+13 布局/io/边界 checks、+1 材化 SystemExit check）。free-beam 只读复核 PASS（复核时点 231/231、独立探针 24 置换/13 支持路径 max abs ≤ 8.13e-4、无阻断 bug；Low/Medium 已修；未使用 iceman）。主机回归 IR 35/35、lowering 232/232、passes 29/29、compile 32/32、guard 209/209、preflight 65/65、robustness 40/40、QA 26/26；**仅主机/离线，未触设备/ADB、无新 ELF/plan、未改 guard/preflight 规则或 waiver**。同步更新 2 工具与 4 篇 notes（新增主笔记与同步记录 `xmnpu/notes/xmnpu-p1-sdk-sync-20261225-transpose-channel-last.md`，更新 toolchain §91/acceptance），root/SDK 共享文件 SHA-256 一致；终版 **247 tools / 276 notes.md**（notes/ 279 文件）、sdk/xmnpu **1,400 文件 / 296724553 B**。详见 `xmnpu/notes/xmnpu-p1-transpose-channel-last.md`、`xmnpu/notes/xmnpu-toolchain-status.md` §91、`xmnpu/notes/xmnpu-p1-sdk-sync-20261225-transpose-channel-last.md`。

## 2026-12-25 04:56 P1 Slice 非通道轴正步长主机 lowering 补同步


> 最新状态：Round 36（lead 实现；free-beam 只读复核）完成仅主机 P1 Slice 正步长支持：`_lower_slice` 支持 rank-4 NCHW 的 N/H/W、rank-3 NLC 的 N/L、rank-2 NC 的 N 的 `step>1`，通道轴 step 仍为 1、负步长/多轴/NHWC/空结果/shape 不符仍拒绝；复核后新增 4096 显式 copy2d 调用上限（六个 strided 分支 fail-closed）。`tools/test_xmnpu_lowering.py` 196→**212/212**（核心）→**218/218**（加 6 个上限拒绝用例）；随机 f16 差分 32/32 位级一致。free-beam 只读复核 PASS（复核时点 212/212、独立探针 51/51；无阻断 bug；未使用 iceman）。主机回归 IR 35/35、lowering 218/218、passes 29/29、compile 32/32、guard 209/209、preflight 65/65、robustness 40/40、QA 26/26；**仅主机/离线，未触设备/ADB、无新 ELF/plan、未改 guard/preflight 规则或 waiver**。同步更新 2 工具与 4 篇 notes（新增主笔记与同步记录 `xmnpu/notes/xmnpu-p1-sdk-sync-20261225-slice-steps.md`，更新 toolchain §90/acceptance），root/SDK 共享文件 SHA-256 一致；终版 **247 tools / 274 notes.md**（notes/ 277 文件）、sdk/xmnpu **1,398 文件 / 296689099 B**。详见 `xmnpu/notes/xmnpu-p1-slice-steps.md`、`xmnpu/notes/xmnpu-toolchain-status.md` §90、`xmnpu/notes/xmnpu-p1-sdk-sync-20261225-slice-steps.md`。

## 2026-12-25 04:31 P1 Reduce batch/rank-2 轴延伸主机 lowering 补同步

> 最新状态：Round 35（lead 实现；free-beam 只读复核）完成仅主机 P1 Reduce 扩展：`_lower_reduce` 新增 rank-4 `{0}/{0,2}/{0,2,3}` keepdims=1、rank-3 `{0}` keepdims 0/1 与 `{0,1}` keepdims=1、rank-2 `{0}` keepdims=1 的 `ReduceMean/Sum/Max/Min/Prod`（outer=1、D=N/N*H/N*H*W/N*L、inner=H*W*Cp/W*Cp/Cp/L*Cp/Cp），既有空间轴/rank-3 轴 1/空 axes noop 不变，channel/全轴/其它组合/NHWC 仍拒绝。`tools/test_xmnpu_lowering.py` 179→**196/196**（新增 17 check）。复核：free-beam 独立探针 62/62、lowering 196/196、PASS 无阻断 bug；按用户指示未使用 iceman。主机回归 IR 35/35、lowering 196/196、passes 29/29、compile 32/32、guard 209/209、preflight 65/65、robustness 40/40、QA 26/26；**仅主机/离线，未触设备/ADB、无新 ELF/plan、未改 guard/preflight 规则或 waiver**。同步更新 2 工具与 4 篇 notes（新增主笔记与同步记录 `xmnpu/notes/xmnpu-p1-sdk-sync-20261225-reduce-batch.md`，更新 toolchain §89/acceptance），root/SDK 共享文件 SHA-256 一致；终版 **247 tools / 272 notes.md**（notes/ 275 文件），sdk/xmnpu **1,396 文件 / 296656648 B**。详见 `xmnpu/notes/xmnpu-p1-reduce-batch.md`、`xmnpu/notes/xmnpu-toolchain-status.md` §89、`xmnpu/notes/xmnpu-p1-sdk-sync-20261225-reduce-batch.md`。

## 2026-12-25 04:07 P1 Reduce rank-3 NLC 轴 1 主机 lowering 补同步

> 最新状态：Round 34（lead 实现；free-beam 只读复核）完成仅主机 P1 Reduce 扩展：`_lower_reduce` 支持 rank-3 NLC `(N,L,C)` 的 `ReduceMean/Sum/Max/Min/Prod` 轴 1（含 -2），`keepdims=0/1`，复用 `xmnpu_ops.reduce(outer=N,D=L,inner=Cp)`（keep=1 ready `(N,1,C)` rank-3，keep=0 ready `(N,C)` rank-2 NC）；修复空 axes 非 noop 时全轴集合为 `range(rank)`；rank-4 既有支持集不变，rank-3 其它 axes/全轴/rank-2/NHWC 仍拒绝。`tools/test_xmnpu_lowering.py` 172→**179/179**（新增 7 check：Sum/Mean/noop/空 axes 拒绝/axis0 拒绝；C=5、N=2）。复核：free-beam 独立探针 22/22、lowering 179/179、PASS 无阻断 bug；按用户指示未使用 iceman。主机回归 IR 35/35、lowering 179/179、passes 29/29、compile 32/32、guard 209/209、preflight 65/65、robustness 40/40、QA 26/26；**仅主机/离线，未触设备/ADB、无新 ELF/plan、未改 guard/preflight 规则或 waiver**。同步更新 2 工具与 4 篇 notes（新增主笔记与同步记录 `xmnpu/notes/xmnpu-p1-sdk-sync-20261225-reduce-nlc.md`，更新 toolchain §88/acceptance），root/SDK 共享文件 SHA-256 一致；终版 **247 tools / 270 notes.md**（notes/ 273 文件），sdk/xmnpu **1,394 文件 / 296627478 B**。详见 `xmnpu/notes/xmnpu-p1-reduce-nlc.md`、`xmnpu/notes/xmnpu-toolchain-status.md` §88、`xmnpu/notes/xmnpu-p1-sdk-sync-20261225-reduce-nlc.md`。

## 2026-12-25 03:48 P1 layout 全轴 Concat/Split 与 Slice H/W 主机 lowering 补同步

> 最新状态：Round 33（lead 实现；free-beam 只读复核）完成仅主机 P1 布局扩展：`_lower_slice` 修复 W 轴切片 copy2d 宽度（`copy=length*Cp`），0 长度/越界 axis 拒绝；`_lower_concat` 支持 rank-4 N/H/W/C 全 4 轴（axis 0/1/2/3）与 rank-3 全 3 轴；`_lower_split` 支持 rank-4 全 4 轴、rank-3 全 3 轴与 rank-2 双轴。复核后加固：零尺寸输入/输出 `E_SHAPE_INFER`、Slice/Concat 越界 axis `E_ATTR_VALUE`、`_ensure_ready` const_alias 物化、`_finish` 对 `Cp>MAX_DIM` fail-closed。`tools/test_xmnpu_lowering.py` 151→**172/172**（新增 19 check 与复核 2 check）；free-beam 复核时点 170/170、随机差分 130 组 0 失败；Medium #1（零尺寸 Concat 下游 SystemExit）与 #3（const_alias 视图）已修，Medium #2 NHWC（conv_affine）保留 fail-closed 限制。主机回归 IR 35/35、lowering 172/172、passes 29/29、compile 32/32、guard 209/209、preflight 65/65、robustness 40/40、QA 26/26；**仅主机/离线，未触设备/ADB、无新 ELF/plan、未改 guard/preflight 规则或 waiver**；按用户指示未使用 iceman。同步更新 2 工具与 3 篇 notes（新增主笔记与同步记录 `xmnpu/notes/xmnpu-p1-sdk-sync-20261225-layout-axes.md`，更新 toolchain §87/acceptance），root/SDK 共享文件 SHA-256 一致；终版 **247 tools / 268 notes.md**（notes/ 271 文件），sdk/xmnpu **1,392 文件 / 296603181 B**。详见 `xmnpu/notes/xmnpu-p1-layout-axes.md`、`xmnpu/notes/xmnpu-toolchain-status.md` §87、`xmnpu/notes/xmnpu-p1-sdk-sync-20261225-layout-axes.md`。

## 2026-12-25 03:18 P1 Cast 浮点 f16↔f32 主机 lowering 补同步

> 最新状态：Round 32（lead 实现；free-beam 只读复核）完成仅主机 P1 Cast 支持：`LOWERING_OPS`/`lower()` 对源与目标均为 f16/f32、无 `saturate`、shape 不变的 Cast 作为别名（不发节点）；非常量符号视图复制 `views`，就绪缓冲复制 `ready` 并保留 `nhwc`，f64/bf16/fp8/整数/bool、`saturate`、shape 改变仍以 `E_LOWERING` 拒绝。`tools/test_xmnpu_lowering.py` 148→**151/151**（f32→f16→f32 精度、Transpose NHWC→Cast→Transpose 视图保留、f64 拒绝），`tools/test_xmnpu_compile.py` 30→**32/32**（公开 API P1 Cast→Relu→Cast 编译 + reference 输出）；主机回归 IR 35/35、lowering 151/151、passes 29/29、compile 32/32、guard 209/209、preflight 65/65、robustness 40/40、QA 26/26。**仅主机/离线，未触设备/ADB、无新 ELF/plan、未改 guard/preflight 规则或 waiver**；free-beam 只读复核完成（151/151、32/32；无阻断性 bug，Low 级补测建议留后续）。同步更新 3 工具与 4 篇 notes（新增主笔记与本文，更新 toolchain §86/acceptance/README），root/SDK 共享文件 SHA-256 一致；终版 **247 tools / 266 notes.md**（notes/ 269 文件），sdk/xmnpu **1,390 文件 / 296558188 B**。详见 `xmnpu/notes/xmnpu-p1-cast-float.md`、`xmnpu/notes/xmnpu-toolchain-status.md` §86、`xmnpu/notes/xmnpu-p1-sdk-sync-20261225-cast-float.md`。

## 2026-12-25 02:45 P4 CI passes 自包含子集接入 host-local 补同步

> 最新状态：Round 31（lead）仅主机/CI 完成 passes 自包含测试子集：`tools/test_xmnpu_passes.py` 新增 `--self-contained` 与 6 项模型依赖排除，过滤置于 `--list`/`--only` 之前，默认全量仍 29/29，自包含子集 **23/23**；`.github/workflows/xmnpu-local-ci.yml` 的 host-local 自包含步骤在 IR 后加入 `test_xmnpu_passes.py --self-contained`，9→**10 项**；HEAD `69ccece` 干净归档覆盖两修改文件后 10 条命令全部 rc=0（日志 `/tmp/xmnpu_clean_ci_passes.log`）。**仅 CI/文档、未触设备/ADB、无新 ELF/plan、未改 guard/preflight 规则或 waiver**。同步更新 1 工具（`test_xmnpu_passes.py`）与 2 篇 notes（`toolchain-status.md` §85、`v1-acceptance.md`），新增任务笔记 `xmnpu-p4-ci-passes-selfcontained.md` 与同步记录；workflow 仅根仓库不同步；root/SDK 共享 5 文件 SHA-256 一致；终版 **247 tools / 264 notes.md**（notes/ 267 文件），sdk/xmnpu **1,388 文件 / 296532307 B**。详见 `xmnpu/notes/xmnpu-p4-ci-passes-selfcontained.md`、`xmnpu/notes/xmnpu-toolchain-status.md` §85、`xmnpu/notes/xmnpu-p4-sdk-sync-20261225-ci-passes.md`。

## 2026-12-25 02:25 P1 Transpose 通道轴保持 rank-4 置换主机 lowering 补同步

> 最新状态：Round 30（lead 实现；free-beam 只读复核）完成仅主机 P1 Transpose 扩展：`_lower_transpose` 对非 NHWC NCHW rank-4 输入、`perm[1]==1` 的 6 个置换复用 `xmnpu_layout_ops.transpose` 物化 NHWC 输出，保持 C/Cp 与逻辑 shape 元数据；调用前对单节点 dry-run `LO.expand_ir`，把 `SystemExit` 展开失败（`MAX_DIM=65535` / `MAX_TRANSPOSE_NODES=4096` 等）转为 `E_LOWERING`；其他置换/非法 perm/shape/NHWC 输入仍拒绝。`tools/test_xmnpu_lowering.py` 138→**148/148**（新增 2 正例、C=5 非 16 倍数正例、LO 缺失/上限负例；旧负例改为 `[0,2,1,3]`），6 个 `p[1]==1` 置换自检 6/6；free-beam 复核在 144/144 时点确认全部 6 置换/C=5 正确（误差 0.000854），2 个 Medium（`SystemExit` 未结构化、缺 TMA/节点上限预校验）已修复。主机回归：IR **35/35**、lowering **148/148**、passes **29/29**、compile **30/30**、guard **209/209**、preflight **65/65**、robustness **40/40**、QA **26/26**；**仅主机/离线，未触设备/ADB、无新 ELF/plan、未改 guard/preflight 规则或 waiver**。同步更新 2 工具（`xmnpu_lowering.py`、`test_xmnpu_lowering.py`）与 4 篇 notes（新增主笔记/同步记录，更新 toolchain/acceptance），root/SDK 自动同步 5 个共享文件 SHA-256 一致；终版 **247 tools / 262 notes.md**（notes/ 265 文件），sdk/xmnpu **1,386 文件 / 296516487 B**。详见 `notes/xmnpu-p1-transpose-chfixed.md`、`notes/xmnpu-toolchain-status.md` §84、`notes/xmnpu-p1-sdk-sync-20261225-transpose-chfixed.md`。

## 2026-12-25 01:43 P3 simplify 相邻 Transpose 任意置换复合补同步

> 最新状态：Round 29（lead；按用户 2026-12-25 指示 iceman 免费模型不稳定、尽量不使用，
> 本轮未用其复核）完成 P3 `simplify` opt-in 的相邻 Transpose 任意置换复合：内层输出
> y 非图输出/图输入且无其它消费者时，把 `Transpose(p1)`→`Transpose(p2)` 合并为单
> Transpose `perm=[p1[p2[i]]]`（rule `transpose(transpose_compose)`），原逆置换对消
> 保留；共享输出/图输出及 metadata 异常保守跳过。`tools/test_xmnpu_passes.py`
> **29/29**（25.05 s）、IR **35/35**、lowering **138/138**、compile **30/30**、
> guard **209/209**、preflight **65/65**、robustness **40/40**、QA **26/26**（36.4 s）；
> rank 3/4 全置换对 **612 组**穷举交叉验证通过。**仅主机/离线，未触设备/ADB、
> 无新 ELF/plan、无 guard/preflight 规则或 waiver 变更、未做真机验证。** 同步更新
> 2 tools（`xmnpu_passes.py`、`test_xmnpu_passes.py`）与 3 篇 notes（新增
> `xmnpu-p3-simplify-compose.md`、更新 toolchain §83 与 acceptance 01:43），新增同步
> 记录 `notes/xmnpu-p3-sdk-sync-20261225-simplify-compose.md`；终版
> **247 tools / 260 notes.md**（notes/ 263 文件），sdk/xmnpu **1,384 文件 /
> 296486309 B**。详见 `xmnpu-p3-simplify-compose.md`、toolchain §83 与
> `notes/xmnpu-p3-sdk-sync-20261225-simplify-compose.md`。

## 2026-12-25 01:20 P1 Max/Min 变参（n>=2）主机支持补同步

> 最新状态：Round 28（lead；free-iceman / free-beam 只读复核）完成 P1 `Max/Min`
> 变参（n>=2）**主机/离线**支持：ONNX 前端校验全部输入 dtype、逐级广播、全常量
> 按输入顺序折叠（n<2 仍 E_GRAPH）；lowering 按输入顺序左折叠二元 tile 链
> （legacy/TileIR，2 输入行为不变）；`verify_shapes` 校验全部输入；P3 二元常量
> folder 跳过 n 元输入以免丢输入。`tools/test_xmnpu_ir.py` **35/35**、
> `tools/test_xmnpu_lowering.py` **138/138**、`tools/test_xmnpu_passes.py` **28/28**
> （24.34s）；主机回归 compile 30/30、guard 209/209、preflight 65/65、
> robustness 40/40、QA 26/26（34.6s）。**未触设备/ADB、无新 ELF/plan、
> 无 guard/preflight 规则或 waiver 变更、未做真机验证。**
> 免费模型 `free-iceman` 复核 P3 simplify 27/27、`free-beam` 复核 P1 逐点
> lowering 135/135，均未发现新的错改 bug；±0 tie-break、Neg padding、负轴 perm、
> bf16 等为既有边界。详见 `xmnpu-p1-variadic.md`、
> `xmnpu-free-model-eval-20261225.md`、toolchain §82 与
> `notes/xmnpu-p1-sdk-sync-20261225-variadic.md`。
> 同步更新 6 个工具、4 篇 notes（2 新增 + 2 更新），新增同步记录 1 篇；
> root/SDK 自动同步范围 SHA-256 一致；终版 **247 tools / 258 notes.md**
> （notes/ 261 文件），sdk/xmnpu **1,382 文件 / 296459929 B**（约 296.4 MB，
> 统计含既有 ignored artifacts/out）。边界：变参仅主机、未真机；非常量跨形广播
> 限制不变；P3 不做 n 元常量折叠；simplify 幂等仍二元；AB2b/loop8/S1f/S1e
> 冻结件与 Gate M2/M3 未达不变。

## 2026-12-24 18:59 P1 逐点 Max/Min/Neg/Abs 主机 lowering + P3 simplify 逆 Transpose/幂等规则补同步（历史）

> 最新状态：Round 27（lead / kc-lower / kc-ir / kc-guard3 / kc-model）完成两项主机侧增量：
> （1）`tools/xmnpu_lowering.py` 逐点扩展 `Max`/`Min`/`Neg`/`Abs`（复用 stock `tile_max_f16`、
> `tile_min_f16`、`tile_mul_f16`（-x）、`tile_abs_f16` 路径）并扩 rank-3 的 `pack_input`/`unpack_output`；
> `tools/test_xmnpu_lowering.py` 122→**135/135**；kc-guard3 独立复核 PASS（既有 ±0 tie-break、
> Neg padding、测试覆盖记录为边界，未声称设备位精确）。（2）`tools/xmnpu_passes.py` 的 simplify
> 新增逆 Transpose 对消、`Max(x,x)`/`Min(x,x)` 幂等、`Abs(Abs(x))` 幂等；初审 kc-model 发现多输出
> `Abs` 被错误重连的 MEDIUM，修复为只接受单输出且输出即输入（`len(p.outputs)==1 and p.outputs[0]==nd.inputs[0]`）
> 并补 `absmulti` 负例，delta 复核 PASS；`tools/test_xmnpu_passes.py` **27/27**（25.05s；delta 24.57s）。
> **仅主机/离线，未触及任何设备/ADB；无新 ELF/plan，无 guard/preflight 规则或 waiver 变更；无真机结论。**
> 主机回归：lowering 135/135、passes 27/27、IR 34/34、compile 30/30、guard 209/209、preflight 65/65、
> robustness 40/40、QA 26/26（34.8s）。同步更新 4 个工具、3 篇既有 notes，新增 4 篇 notes 与 1 篇同步记录
> （`notes/xmnpu-p3-sdk-sync-20261224-elem-simplify.md`；逐文件大小/sha256 见表），root/SDK SHA-256 一致；
> 终版 **247 tools / 255 notes.md**（notes/ 258 文件），全 SDK **1,379 文件 / 296,422,108 B**（约 296.4 MB）。
> 边界：P1 逐点仅主机、未做设备验证，且未覆盖一般广播/更多 rank 与 dtype；P3 simplify 未覆盖一般广播、
> 布局、量化传播与融合；既有 ReduceMean/ReduceProd/CT16/Gather K>64/E1 单窗、AB2b blocker、
> loop8/TMA 计数循环冻结、S1f 冻结、S1e NOT RUN 与 Gate M2/M3 未达均不变。详见
> `notes/xmnpu-p1-elementwise-ext.md`、`notes/xmnpu-p1-elementwise-review.md`、
> `notes/xmnpu-p3-simplify-ext.md`、`notes/xmnpu-p3-simplify-review.md`、toolchain §81。

## 2026-12-24 18:05 P4 CI 自包含主机回归扩展补同步（历史）

> 最新状态：Round 26（lead）仅更新 `.github/workflows/xmnpu-local-ci.yml` 的 host-local
> “Self-contained compiler regressions”，从 3 项扩为 **9 项**：新增 `test_xmnpu_ir.py` 34/34、
> `test_xmnpu_onnx_conv.py` 9/9、`test_xmnpu_onnx_gather.py` 12/12、
> `test_xmnpu_onnx_gather_k64.py` 13/13 + 诊断、`test_xmnpu_onnx_slice.py` 8/8、
> `test_xmnpu_onnx_groupconv.py` 8/8；连同 robustness 40/40、conv_guard 11/11、
> e2e_registry 3/3。所有测试不依赖 artifacts/、18 模型 baseline、prepared golden 或网络。
> 以 `git archive e16c61f` 生成的无 artifacts/prepared/golden 干净树逐项运行，9 项全部 rc=0
> （合计约 55 s；robustness 约 27 s，其余每项 ≤5 s）；PyYAML `safe_load` 通过；
> **未在 GitHub 远端实际触发**。workflow 仅根仓库不同步到 SDK；同步更新 3 篇 notes
> （p4-noncnn §8、toolchain §80、acceptance 18:05 口径）与本文档/SDK 文档，新增同步记录。
> 未新增工具/内核/ELF/plan、未改 guard/preflight 规则或 waiver、**未触设备/ADB**；
> 终版 **247 tools / 250 notes.md**（notes/ 253 文件），全 SDK **1,374 文件 / 296,338,253 B**。
> 边界：`test_xmnpu_lowering.py` 需要未入库 MNIST golden，未纳入自包含步骤；
> `test_xmnpu_compile.py` 等仍按 artifacts 条件跳过；未验证 GitHub Actions 远端或 self-hosted
> runner/device-smoke。既有真机冻结边界全部不变，详见
> `notes/xmnpu-p4-sdk-sync-20261224-ci-host.md`。

## 2026-12-24 17:55 P1 Softmax rank-4 通道轴主机 lowering 补同步（历史）

> 最新状态：Round 25（lead；kc-ir Team task-28/29 只读独立复核 PASS；唯一 MEDIUM NHWC-flag 问题修复后 delta PASS）：
> `tools/xmnpu_lowering.py::_lower_softmax` 为 rank-4 NCHW 增加通道轴 `axis=1`（含归一化 `axis=-3`）：
> 物理 NLC `[N,H,W,Cp]`，`rows=N*H*W`、`cols=C`、`cp=align16(C)`，复用既有 `xmnpu_ops.softmax_f16`
> （f32 max/exp/sum，f16 输出）；输出 ready 带 `rank=4,N,H,W,C,Cp,logical_shape`、NCHW 逻辑输出、无 `nhwc`。
> 拒绝（`E_LOWERING`）：rank-4 非通道轴（H/W，含默认 axis=-1 归一化为 3）、NHWC-flag 输入视图、
> 其他秩与 `rows>60000`；rank-2/3 末轴路径不变。
> `tools/test_xmnpu_lowering.py` 117→**122/122**（new checks: `softmax_r4` `[2,7,3,4]` C 非对齐、
> `softmax_r4_c1`、`softmax_r4_axis_neg3`、`softmax_r4_axis3_rejected`、`softmax_r4_nhwc_flag_rejected`）。
> 主机回归：lowering 122/122、IR 34/34、compile 30/30、guard 209/209、preflight 65/65、
> robustness 40/40、QA 26/26（35.7 s）。独立复核报告 `notes/xmnpu-softmax-rank4-review.md`
> sha256 `ecf4a392…`（181 行）；NHWC-flag 反例（`[1,8,8,8]` + dead Transpose perm=[0,3,1,2]）旧版
> 静默按 C 归一化 max_abs 0.26595，修复后报 `E_LOWERING`，NCHW `[2,7,3,4]` max_abs 2.91e-4。
> 同步更新 2 工具 + 3 篇 notes，新增 2 篇 notes（主笔记、独立复核）+ 同步记录；root/SDK SHA-256 一致；
> 终版 **247 tools / 249 notes.md**（notes/ 252 文件），全 SDK **1,373 文件 / 296,328,113 B**。
> **未触设备、无新 ELF/plan、无 guard/preflight 规则/waiver 变更**。边界：仅主机 Softmax rank-4 通道轴；
> 其他 axes/rank、NHWC 逻辑视图、f32/i8/fp8、性能与 Gate M2/M3 未真机/未达；既有 ReduceMean 15:14 /
> ReduceProd 17:09 各仅冻结 case、CT16、Gather K>64、E1 纯 VMEM、AB2b B box8 blocker、loop8/TMA
> 计数循环冻结、S1f 冻结、S1e NOT RUN 不变。详见 `notes/xmnpu-p1-sdk-sync-20261224-softmax-r4.md`、
> `notes/xmnpu-p1-softmax-rank4.md`、`notes/xmnpu-softmax-rank4-review.md`、`notes/xmnpu-lowering.md` §18、toolchain §79。

## 2026-12-24 17:15 P1 ReduceProd 唯一真机单窗补同步（前一轮）

> 最新状态：Round 24（lead；kc-guard3 Team task-27 只读独立复核 **PASS**、7 项 LOW 非阻断）：
> 冻结 `ReduceProd(x[1,2,3,5] f32, axes=[2,3], keepdims=1) → y[1,2,1,1]` 编译 f16；
> plan 6,310 B（17 nodes/22 edges/20 buffers），3 个既有 stock ELF；guard strict
> `errors=0/warnings=0/infos=0 waived=88`、preflight `targets=1 (plans=1 elfs=3) waived=88`，
> 无新 ELF/guard 规则/waiver。新 `tools/xmnpu_p1_reduce_prod_device.py`（933 行，sha256
> `c63014fd…`）与 `tools/test_xmnpu_p1_reduce_prod_device.py`（617 行，**35/35** host mock）。
> **唯一真机单窗 PASS**：evidence `artifacts/xmnpu/p1_reduce_static/evidence_reduce_prod_20261224_170940/`；
> attempts=1、retry=false、variant_switch=false；out 4,096 B 前 32 B 逻辑输出 finite
> `max_abs=9.956955909729004e-05`（atol/rtol 0.02）；runner rc=0（0.114 s）；boot_id
> `26dedf3e…` 未变、root 保持、uptime 单调、cleanup ok、无 FROZEN；远端 runner 实测
> sha256 `ae37d85a…`（171,072 B，已审版本）。主机回归：lowering 117/117、IR 34/34、
> compile 30/30、guard 209/209、preflight 65/65、robustness 40/40、QA 26/26（35.4 s）。
> 同步新增 2 工具、更新 3 篇 notes、新增 3 篇 notes（设备笔记、独立复核、同步记录）；
> root/SDK SHA-256 一致；终版 **247 tools / 246 notes.md**（notes/ 249 文件），全 SDK
> **1,370 文件 / 296,289,521 B**。边界：仅此冻结 rank-4 NCHW f16 axes `{2,3}` keepdims=1
> case；其他 axes/单轴/keepdims=0/dtype/性能未真机；既有 AB2b B box8 blocker、loop8/TMA
> 计数循环冻结、S1f 冻结、S1e NOT RUN、E1 纯 VMEM 边界、CT16 与 ReduceMean 各仅其冻结
> case 均不变。详见 `notes/xmnpu-p1-sdk-sync-20261224-reduceprod-device.md` 与
> `notes/xmnpu-p1-reduce-prod-device.md`。

## 2026-12-24 16:43 P4 健壮性 F1 收尾补同步（前一轮）

> 最新状态：Round 23 F1（lead；kc-guard3 Team task-26 只读独立复核 PASS）：
> `--out` 的 `<out_dir>/compile_report.json` 与自动分段 `<out_dir>/segmentation.json` 写 OSError
> 由 best-effort 改为 `E_REPORT`（新增 `_emit_report_error`；`--json` 错误 JSON 到 stdout，非 JSON 到 stderr）；
> `tools/test_xmnpu_robustness.py` **40/40**（新增 `compile_report_path_is_directory`）、
> `tools/test_xmnpu_compile.py` **30/30**（新增 API `segmentation_summary_dir` 断言）。
> 主机（16:39–16:41）：robustness 40/40、compile 30/30、IR 34/34、lowering 117/117、
> guard 209/209、preflight 65/65、QA 26/26（37.3 s）；独立复核无阻断
> （`notes/xmnpu-guard-review-p4-robustness-f1.md`，112 行，sha256 `0cc25e13…`），
> 记录编译失败路径 `--report` 仍 best-effort、部分 out_dir 残留；**未触设备、
> 无新 ELF/plan、未改 guard/preflight 规则或 waiver**。
> 同步更新 3 tools + 4 notes，新增 1 篇 review 与同步记录；root/SDK SHA-256 一致；
> 终版 **247 tools / 243 notes.md**（notes/ 246 文件），全 SDK **1,365 文件 / 296,184,927 B**。
> 详见 `notes/xmnpu-p4-sdk-sync-20261224-robustness-f1.md`。

## 2026-12-24 16:20 P4 健壮性诊断补同步（前一轮）

> 最新状态：`tree-65740fd06fa97ecf`（Round 22；lead；kc-guard3 Team task-25 只读独立复核 PASS）：
> `--report`/`--segment-report` 写 OSError 改 `E_REPORT`（`--json` 错误 JSON 到 stdout；非 JSON 走 stderr）；
> `Diagnostic.to_dict`/`XmnpuError.to_dict` 仅在非 None 时输出 `node/op/hint`（错误/诊断 JSON 无 null 可选键）；
> `tools/test_xmnpu_robustness.py` **39/39**（24 定向 + 15 固定种子 ONNX 变异 fuzz，fuzz 15/15；
> 13 `E_MODEL_PARSE`/1 `E_SSA`/1 `E_UNSUPPORTED_OP`）、`tools/test_xmnpu_compile.py` **29/29**
> （新增 API `segment_report` 目录断言 `E_REPORT`）、IR 34/34、guard 209/209、preflight 65/65、
> QA 26/26（36.4 s）；`models/reports/p4_robustness.json` 更新为 39/39。**未触设备、无新 ELF/plan、
> 未改 guard/preflight 规则或 waiver**；独立复核 150 行（sha256 `6c56e7c1…`）。
>
> 同步：更新 4 tools + 5 notes、新增 1 篇 review 与同步记录；root/SDK SHA-256 一致；终版
> **247 tools / 241 notes.md**（notes/ 244 文件），全 SDK **1,363 文件 / 296,163,129 B**
> （约 296.2 MB）。详见 `notes/xmnpu-p4-sdk-sync-20261224-robustness.md`。
>
> 边界：仅 CLI/报告错误路径与负例容错；`<out_dir>/compile_report.json` 与自动分段
> `<out_dir>/segmentation.json` 写失败仍 best-effort（复核 F1）；无随机 plan/ELF 变异与
> 运行期故障注入；既有设备结论（ReduceMean/CT16/Gather K>64/E1 纯 VMEM/AB2b blocker/loop8 冻结）不变。

## 2026-12-24 15:40 P1 ReduceProd 主机 lowering 补同步（前一轮）

> 最新状态：`tree-26132a99ff3de43e`（Round 21；lead 实现；kc-ir Team task-24 只读独立复核 PASS）：
> P1 Reduce 扩展新增 `ReduceProd` 主机 lowering（注册/`_lower_reduce` mode map/dispatch/诊断 hint；
> `tools/xmnpu_ops.py` 增加 `mode=prod`，sum/mean/prod 统一 f32 累加、prod 用 `tile_mul_f32`
> 配对树无 `1/D`，max/min 仍 f16；`test_xmnpu_lowering.py` 的 `reduce_prod_diag` 改为空间
> `{2,3}` 与单轴 W 负值两个数值用例）。支持边界与既有 Reduce 一致：rank-4 NCHW f16 空间
> `{2,3}` keepdims 0/1、单轴 `{2}`/`{3}` keepdims=1、noop 恒等；其他 axes/全轴/单轴
> keepdims=0/NHWC 仍清晰拒绝。
>
> 主机（2026-12-24 15:40）：`xmnpu_ops --selftest` OK；lowering **117/117**；IR 34/34；
> compile 28/28；guard 209/209；preflight 65/65；QA 26/26（34.3 s）；`git diff --check` 干净。
> **未触设备、未新增 ELF、未改 guard/preflight 规则或 waiver**；kc-ir 独立复核 **PASS**
> （无 HIGH/MEDIUM；11/11 边界探针），见 `notes/xmnpu-guard-review-reduceprod.md`。
>
> 同步：更新 3 tools + 3 notes，新增复核笔记与本同步记录；root/SDK SHA-256 一致；终版
> **247 tools / 239 notes.md**（notes/ 242 文件），全 SDK **1,361 文件 / 296,131,774 B**
> （约 296.1 MB）。详见 `notes/xmnpu-p1-sdk-sync-20261224-reduceprod.md`。
>
> 边界：仅主机 lowering/interpret，ReduceProd 及 Reduce 其余 axes/模式均未真机；既有 ReduceMean
> 15:14 唯一单窗（仅此 case）、AB2b B box8 blocker、loop8/TMA 计数循环冻结、S1f 冻结、
> S1e NOT RUN、E1 仅纯 VMEM count∈{0,1,2}、CT16 单 case 边界均不变。

## 2026-12-24 15:20 P1 ReduceMean 空间 axes 唯一真机单窗 PASS 补同步（前一轮）

> 最新状态：`tree-07d640e0c828e652` 在 P1 Reduce 主机 lowering 基础上只验证一个冻结 case：
> `ReduceMean(x[1,3,6,6] f32, axes=[2,3], keepdims=1)` 编译 f16 → `y[1,3,1,1]`。
> 新增 `tools/xmnpu_p1_reduce_device.py`（42046 B，sha256 `dee2e86d…`）与
> `tools/test_xmnpu_p1_reduce_device.py`（28255 B，sha256 `0ed4cb48…`，host 35/35，全 mock/FakeADB）。
>
> **唯一真机单窗 PASS（2026-12-24 15:14:50，attempts=1、retry=false、variant=false）**：evidence
> `artifacts/xmnpu/p1_reduce_static/evidence_reduce_20261224_151450/`；plan 20 nodes/25 edges/29 bufs
> （7077 B，sha `be9142d3…`），4 个既有 stock ELF（dense_cvt / demo_add_copy / demo_add_add /
> asm_param）；runner/adb rc=0，0.118 s；`out_v_y.bin` 4096 B sha `a3d17817…`，前 32 B 逻辑输出
> NCHW (1,3,1,1) finite、max_abs=1.0173767805099487e-5、allclose(atol=rtol=0.02)=True；health
> 前后 root、boot_id `26dedf3e…` 不变、uptime 单调；cleanup ok、无 FROZEN。
>
> 前置：10 个 PINNED 匹配；guard strict `PASS errors=0 warnings=0 infos=0 waived=88`
> （16 ISA_CTRL_UNVERIFIED + 72 ISA_SYNC_UNVERIFIED，均既有 stock baseline）；preflight
> `targets=1 plans=1 elfs=4 unwaived=0 waived=88`；无新 ELF/guard 规则/waiver。kc-guard3 只读独立复核
> **PASS**（35/35、--check PASS、PINNED 10/10、独立 ORT max_abs 一致），7 项 Low/Nit 已记录
> （cleanup 错误字段、meta 非 PINNED、无跨 timestamp 全局 FROZEN、flock 范围、uptime nan、
> art_dir 未传、ResourceWarning），未触设备。
>
> 回归：runner 35/35、lowering 114/114、IR 34/34、compile 28/28、guard 209/209、preflight 65/65、
> QA 26/26（35.4 s）。copied 2 tools + 5 notes（新增设备 note 与同步记录；更新 p1-reduce、
> toolchain §74、acceptance 15:20）；root/SDK SHA-256 一致；终版 **247 tools / 237 notes.md**
> （notes/ 240 文件），全 SDK **1,359 文件 / 296,110,686 B**。详见
> `notes/xmnpu-p1-sdk-sync-20261224-reduce-device.md` 与 `notes/xmnpu-p1-reduce-device.md`。
>
> 边界：仅此 frozen f16 ReduceMean 空间 axes `[2,3]` keepdims=1 单 case；不证明单轴 `{2}`/`{3}`
> keepdims=1、keepdims=0、noop、Sum/Max/Min 真机、任意/全轴 axes、ReduceProd、NHWC、N>1/其它 shape、
> f32、性能、生成内核/Gate M2/M3；AB2b B box8 blocker、loop8/TMA 计数循环冻结、S1f 冻结、
> S1e NOT RUN、E1 仅纯 VMEM count∈{0,1,2} 不变。

## 2026-12-24 14:38 P1 ConvTranspose CT16 唯一单窗真机 PASS 补同步（前一轮）

> 最新状态：`tree-0660ddd2eb4d0074` 的 `p1-ct`（lead 实现/验证、kc-guard3 Team task-22 只读独立复核）：
> P1 ConvTranspose（stride=1，rank-4 NCHW f16、N=1、常量权重/偏置）在既有主机 lowering + IR 登记
> 基础上完成冻结 **CT16** 单 case 真机验证：f16 3×3 stride1 pad1 C=OC=16
> `x[1,16,16,16]→y[1,16,16,16]`。
>
> **唯一真机单窗 PASS（2026-12-24 14:34:57，仅此一次）**：evidence
> `artifacts/xmnpu/p1_convtranspose_static/evidence_ct16_20261224_143457/`；attempts=1、retry=false、
> variant_switch=false；runner/adb rc=0、elapsed 0.129 s；out 8192 B sha256
> `31a475aed7942247eef467c9dc282aa0e33834289b7ba1e4116fa734ad344d6a`；全量
> NHWC→NCHW f16→f32 对比 max_abs=0.0036273003、atol/rtol=0.02、finite/shape 正确；
> health 前后 root、boot_id `26dedf3e…` 不变、uptime 单调；cleanup ok、无 FROZEN。
>
> 前置：冻结 10 个 PINNED（meta 语义检查）；guard strict `PASS errors=0 warnings=0 infos=0
> waived=42`（9 CTRL_UNCONFIRMED + 3 CTRL_UNVERIFIED + 30 SYNC_UNVERIFIED，全部既有 stock
> baseline：conv 31 + demo_add 11）；preflight `PASS targets=1 plans=1 elfs=2 unwaived=0 waived=42`；
> 无新 ELF、无 guard 规则/waiver 变化。独立复核（`notes/xmnpu-guard-review-convtranspose-ct16.md`，
> sha256 `c90df44bcc88ea4b389b7d066eb60afa8bd73261a53b5b32a22c4c963b823348`）：host 35/35（1.105 s）、
> --check/preflight PASS、PINNED 10/10 重现、ORT 对照 max_abs=0.003627300262451172、6 项 Low/Nit
> （cleanup 失败时 result.error、meta 无 pin、跨 timestamp 无全局冻结检查、host 侧操作在 flock 外、
> uptime nan/inf、open 未关闭）记录为已知风险，未运行设备/adb。
>
> 新增 `tools/xmnpu_p1_convtranspose_device.py`（39567 B / sha `2dc6db6d…`）与
> `tools/test_xmnpu_p1_convtranspose_device.py`（28132 B / sha `e6ed5c77…`，35/35 host tests）；
> 回归：CT 22/22、lowering 114/114、IR 34/34、compile 28/28、CT runner 35/35、guard 209/209、
> preflight 65/65、QA 26/26（34.8 s）。
>
> 边界：只证明此 f16 rank4 stride1 N=1 单 case；不证明 stride>1、output_padding>0、rank≠4、
> N>1、动态权重/偏置、其它 shape/dtype、性能、生成内核或 Gate M2/M3；AB2b B box8 blocker、
> loop8/TMA 计数循环冻结、S1f 冻结、S1e NOT RUN、E1 仅纯 VMEM count∈{0,1,2} 等既有边界不变。
> copied 2 tools（新增）+ 5 notes（3 更新 + 1 新复核笔记 + 同步记录）；root/SDK SHA-256 一致；
> 终版 **245 tools / 235 notes.md**（notes/ 238 文件），全 SDK **1,355 文件 / 296,019,137 B**
> （约 295.9 MB）。详见 `notes/xmnpu-p1-sdk-sync-20261224-convtranspose-device.md` 与
> `notes/xmnpu-convtranspose.md` §6。

## 2026-12-24 13:54 P1 Reduce Mean/Sum/Max/Min 主机 lowering（前一轮）

> 最新状态：`tree-8abd9d7e670bebba`（Round 17；实现 lead，独立复核 kc-ir Team task-20/21）：
> `tools/xmnpu_lowering.py:_lower_reduce` 支持 `ReduceMean/ReduceSum/ReduceMax/ReduceMin`
> （rank-4 NCHW f16、NLC 对齐物理缓冲）：空间 axes `{2,3}` keepdims 0/1；
> 单轴 `{2}`/`{3}` keepdims=1；空 axes + `noop_with_empty_axes=1` alias 输入
> （`reduce_noop`，不建节点）。缺省/全轴、其他 axes 集合、单轴 keepdims=0、
> `ReduceProd`、NHWC view、`inner > MAX_DIM(65535)` 均给结构化 `E_LOWERING`/`E_ATTR_VALUE`，
> 不静默降级。
>
> 数值：`xmnpu_ops.reduce` sum/mean 先 f32 树形累加（mean 乘 `1/D` 再转 f16），max/min 用
> f16 树形归约；全负测试确认无零 padding 泄漏。`inner > xops.MAX_DIM(65535)` 预检来自独立
> 复核 MEDIUM，已修复并 delta 复验（合法边界 65520 通过，65536 拒绝）。
>
> 工具：`tools/xmnpu_lowering.py`（新增 P1 Reduce 扩展）、`tools/test_xmnpu_lowering.py`
> （99→**114/114**）。主机测试：`test_xmnpu_lowering.py` **114/114**、`test_xmnpu_ir.py` 34/34、
> `test_xmnpu_compile.py` 28/28、`test_xmnpu_guard.py` 209/209、`test_xmnpu_preflight.py` 65/65、
> QA 26/26（36.1 s）；kc-ir 独立复核最终 PASS（`notes/xmnpu-reduce-review.md`，numpy 84/84、
> ORT 16/16、边界探针）。
>
> **边界（不得外推）**：仅主机 lowering/interpret 语义，**未真机**、无新 ELF/plan、无 guard/preflight
> 规则/waiver 变更；不改变 AB2b blocker、loop8/TMA 计数循环冻结、S1f 冻结、S1e NOT RUN、
> E1 仅纯 VMEM count∈{0,1,2} 等既有边界；Gate M2/M3 未达。本次同步 copied 2 tools（更新）+
> 5 notes（3 更新 + 2 新增）+ 1 同步记录；root/SDK SHA-256 一致。
>
> 终版 **243 tools / 233 notes.md**（`notes/` 236 文件），全 SDK **1,351 文件 / 295,923,869 B**（约 295.9 MB）。
> 详见 `xmnpu/notes/xmnpu-p1-sdk-sync-20261224-reduce.md` 与 `xmnpu/notes/xmnpu-p1-reduce.md`。

## 2026-12-24 13:05 xmnpu v1.0 Round 16 P1 ConvTranspose（stride=1）主机 lowering（历史）

> 最新状态：`tree-49d79c4c09e76b9d`（Team task-18 实现 / task-19 独立复核；kc-lower + kc-ir）：**纯主机 importer→IR→lowering/interpret**，无设备操作、无新 ELF/plan/guard 规则/waiver。ONNX ConvTranspose 子集（rank-4 N=1 f16、stride=(1,1)、output_padding=0、group≥1、dilation≥1、非对称 pad/auto_pad 由 importer 解析、常量权重/偏置、1×1/一般 KH×KW）等价映射到既有 Conv 通路（权重空间翻转 + `effK-1-pad`，复用 Conv 的 dilation/group/padding/bias）；stride≠1、output_padding≠0、rank≠4、N≠1、动态权重/偏置、权重形状/分组不符、负等效 pad 明确拒绝（`E_UNSUPPORTED_OP`/`E_ATTR_VALUE`/`E_SHAPE_INFER` 对应诊断）。
>
> 工具：`tools/xmnpu_lowering.py`（新增 CT 路径）、`tools/xmnpu_ir.py`（`EXTRA_OPS`/`OP_CATEGORY` 加入 `ConvTranspose`，`IR_OPS`/`IMPLEMENTED_OPS` **75→76**；`P0_LOWERABLE_OPS` 仍 15）、`tools/test_xmnpu_ir.py` 适配、新 `tools/test_xmnpu_convtranspose.py`（22 用例：6 数值 + 8 诊断，含 SAME_UPPER/SAME_LOWER、group/dilation/非对称 pad/1×1 bias）。主机测试：`test_xmnpu_convtranspose.py` **22/22**、`test_xmnpu_lowering.py` **99/99**、`test_xmnpu_ir.py` **34/34**、`test_xmnpu_compile.py` **28/28**、QA **26/26**（34.2 s）；独立复核 kc-ir PASS（8 组 SAME pads 对照 ORT 逐位一致，max_abs 2.45e-4–2.80e-4）；lead ORT 对照 12 组合 max_abs ≤5.99e-4。
>
> **边界（不得外推）**：仅主机 lowering/interpret 语义，**未真机**、无新 ConvTranspose 内核/ELF/plan/evidence、guard/preflight 未改；不改变 AB2b blocker、loop8/TMA 计数循环冻结、S1f 冻结、S1e NOT RUN、E1 仅纯 VMEM count∈{0,1,2} 等既有边界；Gate M2/M3 未达。本次同步 copied 4 tools（3 更新+1 新增）+ 5 notes（4 更新+1 新增）+ 1 同步记录；root/SDK SHA-256 一致。
>
> 终版 **243 tools / 230 notes.md**（`notes/` 233 文件），全 SDK **1,348 文件 / 295,883,049 B**（约 295.9 MB）。详见 `xmnpu/notes/xmnpu-p1-sdk-sync-20261224-convtranspose.md` 与 `xmnpu/notes/xmnpu-convtranspose.md`。

## 2026-12-24 12:35 xmnpu v1.0 Round 15 P1 Gather K>64 单窗真机（历史）

> 最新状态：`tree-5b43cae08116856e`，P1 Gather K>64 冻结单 case
> `k70_f16_rank4_1x1x1_outer_inner1` 在既有 stock ELF 上唯一真机单窗 PASS（2026-12-24
> 12:22:12）：plan `8a4afa6f…`（4 节点/3 边 = 2×`gatherHalfTmaSt` K=64/6 + 2×DemoAdd
> copy2d），Y 4096 B（前 140 B == expected sha `289cbc11…`、尾 3956 B 全零）。新增
> `tools/xmnpu_p1_gather_k64_device.py`（720 行）与 host 测试
> `tools/test_xmnpu_p1_gather_k64_device.py`（376 行，**25/25 PASS**）；kc-guard3 只读
> 独立复核 PASS；`--check` PASS `strict=True errors=0 warnings=0 infos=0 waived=163`
> （仅既有 baseline waiver；`--no-waiver` 仍 FAIL 163），无新 ELF/guard 规则/waiver。
> 唯一窗口 evidence
> `artifacts/xmnpu/p1_gather_k64/evidence_gather_k64_20261224_122212/`：
> attempts=1、retry=false、adb_rc/runner_rc=0/0（0.104 s）、health/boot_id `26dedf3e…`
> 未变、cleanup OK、无 FROZEN（result 的 `out_sha256` 为前 140 B 前缀哈希，
> `out_full_sha256` 为全量 `1bfb668b…`）。
> 回归：host 25/25、前端 Gather K>64 13/13+诊断、guard 209/209、preflight 65/65、
> QA 26/26（34.8 s）。边界：只证明此 f16 rank4 K=70 单 case；其他 K>64 shape/i8、
> 运行时 Gather/Scatter、通用 GEMM、TMA 计数循环/loop8、Gate M2、AB2b blocker、
> S1f 冻结、S1e NOT RUN 均不变。
> 终版 **242 tools / 228 notes.md**（`notes/` 231 文件），全 SDK **1,345 文件 /
> 295,843,233 B**（约 295.9 MB）。详见
> `xmnpu/notes/xmnpu-p1-sdk-sync-20261224-gather-k64-device.md` 与
> `xmnpu/notes/xmnpu-gather-k64.md` §6。

## 2026-12-24 11:54 xmnpu v1.0 Round 14 P1 Gather K>64 前端多段化（历史；主机/guard，随后已单窗真机）

> 最新状态：`tree-5605ccce6dab8de6`，Team task-16，纯离线主机处理（无设备操作、无新
> ELF/plan、无新 guard 规则/waiver）。`tools/xmnpu_onnx_min.py` 新增
> `Frontend._emit_gather_k64`（+63/-2）；K≤64 保持单节点原路径，K>64 且物理轴非末轴
> rank≤5 时 `layout_transpose` 到末轴 → 每 64 索引一段 stock `gather` →
> `layout_channel_concat(n=1,h=1,w=outer,dst_c=K)` → 必要时逆转置；`layout_*` 由既有
> `expand_ir` 展开为 copy2d。新增 `tools/test_xmnpu_onnx_gather_k64.py` 13 用例 + 1 诊断，
> 主机 `OM→GC.compile_graph→GC.interpret` 对 numpy **13/13 + 诊断 OK**（f16/i8、rank1/4、
> axis0..3、负 axis、K=65/70/130、K=64 回归、Conv→Gather C/H K=70；最大展开 213 节点）；
> 既有回归 gather 12/12、layout_ops 30/30、QA 26/26、guard 209/209、preflight 65/65。
> lead 用既有 stock ELF 临时 root 对 13 个生成 plan 逐个 `xmnpu_guard.py plan --summary`
> 复核：**13/13 strict PASS errors=0**（仅既有 baseline waivers，单例 waived=163）。
>
> **边界（不得外推）**：未真机执行，无新 device PASS；单 stock gather 仍硬限 K≤64
> （`E_GATHER_THREADS`）；K>65535（concat TMA u16 dst_c）与非末轴 rank>5 不支持；
> 运行时索引 Gather/Scatter、AB2b blocker、S1f 冻结、S1e NOT RUN、loop8/TMA 计数循环冻结
> 不变。本次同步 copied 2 tools + 4 notes + 1 同步记录，root/SDK 逐文件 SHA-256 一致；
> 计数以文件清单逐字节统计（见下）。
>
> 终版 **240 tools / 226 notes.md**（notes/ 229 文件），全 SDK **1,341 文件 /
> 295,774,080 B**（约 295.8 MB）。详见
> `notes/xmnpu-gather-k64.md`、`notes/xmnpu-toolchain-status.md` §69 与
> `notes/xmnpu-p2-sdk-sync-20261224-gather-k64.md`。

## 2026-12-24 11:20 xmnpu v1.0 Round 13 验收口径校准（历史）

> 最新状态：`tree-97fbfd4fe938f497` 纯文档校准（无工具/runner 代码、无设备操作）。修正
> `reduce_anyd` 已真机 8/8（2026-12-22 18:37，行带化 ELF `tile_1179fe1d8031.elf` 入册，
> 旧大 R rb2 fail-closed；本地 406/406）却在 acceptance 部分条目仍记为本地 360/360 候选的
> 矛盾：`xmnpu-v1-acceptance.md` 顶部当前口径新增 bullet，§2 行 4/验收 Reduce 行/§3.2/§5
> 加 12-24 注记；`xmnpu-reduce-anyd.md` 顶部恢复已 PASS 历史并新增 §14。边界不变：
> 图级组合 helper（R>7 行带），受 TMA u16 行跨度/16B tail 对齐限制；非任意轴/ONNX 自动
> Reduce、非 TMA 计数循环、非 GEMM/Gate M2。
>
> E1 审查笔记 `xmnpu-guard-review-e1-vmem-loop.md` 登记时 sha `ca36d3e0…`、回填终版
> `e8a89a59…`，guard §9.66/笔记 §8/toolchain §66 已注明“登记时 vs 终版”。
>
> 本次同步 copied 6 notes（5 更新 + 同步记录），无 tools 改动，root/SDK SHA-256 一致；
> 终版 **239 tools / 224 notes.md**（notes/ 227 文件），全 SDK **1,338 文件 /
> 295,742,261 B**（约 295.7 MB）。离线回归：reduce_anyd 406/406、guard 209/209、
> preflight 65/65、QA 26/26。S1f 冻结、S1e NOT RUN、AB2b blocker、loop8/TMA 循环冻结
> 与 E1 边界均不变。详见 `notes/xmnpu-p2-sdk-sync-20261224-reduce-calib.md`。

## 2026-12-24 11:09 P4 ORT CPU 主机基线 23 模型补同步（历史）

> 最新状态：`tree-559028cc97834dc4` 新增主机 ONNX Runtime CPU 基线
> `tools/xmnpu_ort_baseline.py`（1286 行，sha256 `02a48aa1…`）与
> `tools/test_xmnpu_ort_baseline.py`（601 行，sha256 `87c68ebd…`），笔记
> `notes/xmnpu-ort-baseline.md`（178 行，sha256 `958a6d20…`），报告
> `models/reports/ort_cpu_baseline.json`（7,922 行 / 213,212 B，sha256 `6b21ade4…`，
> generated_at `2026-12-24T02:59:49Z`；**models/ 不随 SDK 同步**）。
>
> 主机 Linux x86_64 / i5-10400F 12 vCPU / Python 3.11.2 / ONNX Runtime 1.32.0
> CPUExecutionProvider、intra=inter=1、warmup=2、iterations=5，固定 golden 输入：
> **23/23 status=ok、failed=0、failure_classes={}**；golden 诊断 match=21、
> reference_golden_diff=2（mobilenetv2_int8 max_abs 2.242024、shufflenetv2_int8
> 1.206800，均为 ReferenceEvaluator int32 golden 差异，仅诊断不记失败）；
> tinyyolov3 在 ORT CPU OK/match，但 xmnpu importer 仍拒其 Loop。lead 独立复核
> 26/26 unittest（10.488 s）、`--models all --check` 23/23 ready、全量重跑 23/23 ok
> 与报告 SHA/哈希一致。
>
> **口径限制**：这是主机 CPU f32 参考基线，与设备 f16 `models/reports/p4_bench.json`
> 的精度路径/执行单元/搬运/测量方式不同，**不可直接相除算加速比**；仍缺 ORT GPU、
> xnnl、手写/同精度设备 A/B、逐算子/内存剖析。本任务全程主机离线、无设备操作，
> S1f 冻结、AB2b blocker、loop8/TMA 计数循环冻结与 E1 边界均不变。
>
> 本次同步 copied 2 tools + 5 notes（新增 `xmnpu-ort-baseline.md` 与本同步记录，
> 更新 `xmnpu-toolchain-status.md` §67、`xmnpu-v1-acceptance.md` 11:05 校准、
> `xmnpu-p4-bench.md` 交叉指针）；root/SDK 逐文件 SHA-256 一致；终版
> **239 tools / 223 notes.md**（notes/ 226 文件），全 SDK **1,337 文件 / 295,730,043 B**
> （约 296.0 MB）。验证：ORT 26/26、`--check` 23/23；最近一次全量离线回归沿用
> 2026-12-24 10:39（QA 26/26、guard 209/209、preflight 65/65、E1 271/271 + runner
> 17/17 等）。详见 `notes/xmnpu-p4-sdk-sync-20261224-ort.md`。

## 2026-12-24 10:39 P2 TMA f00/f10 字段复核 + E1 纯 VMEM count 0/1/2 真机三档/guard 登记补同步（历史）

> 最新状态：E1 纯 VMEM 探针（M=1,K=1,N=512 f32，32 词 stock copyKernel 同构，仅 61 B ELF
> 等长改名）guard 登记 `counted_loop_v1` + 3 个 exact plan SHA/ELF 绑定（`NONWAIVABLE_CODES`）；
> guard 209/209、preflight 65/65、E1 静态 271/271、E1 runner 17/17。lead 独立复核后按
> count0→count1→count2 三次独立单窗（持锁、timeout 30、单次、完整 8B 比较）全 PASS：
> out sha `e0b5711a…`/`f47c4f46…`/`b0630829…` == expected，attempts=1、retry=false、
> health before/after OK、boot_id `26dedf3e…` 未变、cleanup rc=0、无 FROZEN；证据
> `artifacts/xmnpu/p2e1_device/evidence_e1_count{0,1,2}_20261224_1031*/`（不随 SDK）。
> 边界：仅证明 pinned ELF 纯 VMEM count∈{0,1,2} 早退/canary/完整 8B 输出与改名后加载；
> 不外推 count>2、TMA/f00/f10/3 描述符 setup、loop8/TMA 循环或通用 M/K GEMM/Gate M2。
>
> TMA `f00/f10` 字段离线复核：3 描述符 (ELF,kernel) 去重 996/可定位 992，全部 P3[1]=1、
> A/B/C f00/f10 固定 0x1b010/0x10/0x1006，无 B box8 实例；gather f10 在 box 行 1→128
> 恒 0x1a00e（反例），旧“强相关”降级、低字段语义未解；维持 AB2b B box8 blocker
> （无候选/guard 登记/设备窗口）。旧 notes 已校准，`loop8`/TMA 计数循环继续冻结。
>
> 本次同步 copied 6 tools（更新 guard/test_guard，新增 E1 静态/runner 及配套测试）+
> 9 notes（新增 TMA/E1/guard-review，更新 guard/ab2b/next/static/toolchain-status/acceptance）+
> 1 同步记录；root/SDK 逐文件 SHA-256 一致，无 artifacts/ELF/plan/二进制入库，无 `__pycache__`。
> 终版 **237 tools / 221 notes**（notes/ 224 文件），全 SDK **1,333 文件 / 295,620,085 B**
> （约 295.4 MB）。全离线回归：QA 26/26（35.9 s）、guard 209/209、preflight 65/65、
> E1 271/271、E1 runner 17/17、gemm static 1145/1145、gemm static device 74/74、
> AB0 250/250 + device 66/66 + run 6/6、AB1a 454/454 + run 8/8、AB1b 342/342 + run 9/9、
> AB2a 269/269 + run 9/9、registry 3/3；详见 `notes/xmnpu-p2-e1-vmem-loop.md`、
> `notes/xmnpu-guard-review-e1-vmem-loop.md`、`notes/xmnpu-p2-tma-cfg-decode.md`、
> `notes/xmnpu-toolchain-status.md` §65–§66、`notes/xmnpu-v1-acceptance.md` 10:35 校准、
> `notes/xmnpu-p2-sdk-sync-20261224-e1.md`。

## 2026-12-24 09:42 P2 loop8 E0 语义补齐文档补同步（历史）

> 最新状态：P2 loop8 E0 离线语义复核交付 `notes/xmnpu-p2-loop8-e0.md`（34,308 B，sha256
> `d91a034d…`，227 行）：d44/02 对 TMA A 通路必需但精确条件/副作用未解；d4c/02 回边
> 谓词仅推断 `s250!=0`，zero-trip/零/异常未证；d02/13 的 0x6004/0xc004 读/更新语义
> 与 0/满/异常未证；stock copyKernel（32 词纯 VMEM）是 len=0/1/8 先例，但 TMA 与
> d02/13 的 stock 交集为 0，不能外推。loop8 与任何 TMA 运行时计数循环继续冻结、
> 未登记（loop8 guard strict 13 errors）；S1g 仅证明保留 word8 d44 时 A_SETUP 后
> count read 不破坏静态 A/C 通路；最小后续为另行 tree-e567ae9465fb4ded 的纯 VMEM E1。
>
> 仅文档补同步：copied 4 篇 notes + 1 篇同步记录（`xmnpu-p2-loop8-e0.md` 新增、
> `xmnpu-toolchain-status.md` §64、`xmnpu-v1-acceptance.md` 09:46 校准、
> `xmnpu-p2-loop8-analysis.md` 补记；root/SDK 逐文件 SHA-256 一致），无 tools/guard/
> 测试改动；同步记录 `notes/xmnpu-p2-sdk-sync-20261224-e0.md`；终版 **233 tools / 217 notes**
> （notes/ 220 文件），全 SDK 1,325 文件 / 295,433,319 B（约 295.4 MB）。离线验证
> QA 26/26、guard 204/204、preflight 65/65。详见 `notes/xmnpu-p2-loop8-e0.md`、
> `notes/xmnpu-toolchain-status.md` §64、`notes/xmnpu-p2-sdk-sync-20261224-e0.md`。

## 2026-12-24 09:10 P2 AB2b B box8 离线 blocker 文档补同步（历史）

> 最新状态：P2 AB2b（3 描述符 B box8、M=1,K=8,N=512 f32）离线调查按 fail-closed 判 **blocker**：
> 扫描 195 个 `.xkg/.plan`（167 含 TMA）、1,900,273 个 3-TMA node、5,700,819 个 TMA 参数项，
> P3[1] box rows 全=1；唯一 `tma:b` 的 3 描述符实例 demo.plan/AB2a 均 box1。AB1b A/C 8 行
> setup `0x1700c`/`0x100c`；AB2a A/B/C box1 `0x1b010`/`0x10`/`0x1006`；A/B setup 长度
> 不对称（22/15 词）。f00/f10 的 17–18 bit CFG 未解，不能推出 B box8，故不生成候选、
> 不登记 guard、不开真机窗口（无 AB2b SHA/预检/设备证据）。
> 解除需解码 f00/f10/CFG 字段或取得权威可审计的 3 描述符 B box8 参考 ELF/plan；之后先做
> 无 ALU 搬运控制，再做 K=8 累加；C_SETUP 8 行/M=8 保持独立探针。
>
> 仅文档补同步：copied 4 篇 notes + 1 篇同步记录（`xmnpu-p2-gemm-ab2b.md` 新增、`xmnpu-toolchain-status.md`
> §63、`xmnpu-v1-acceptance.md` 09:10 校准、`xmnpu-p2-gemm-next.md` 补记；root/SDK 逐文件
> SHA-256 一致），无 tools/guard/测试改动；同步记录 `notes/xmnpu-p2-sdk-sync-20261224-ab2b.md`；
> 终版 **233 tools / 215 篇 notes**（notes/ 218 文件），全 SDK 1,323 文件 / 295,389,015 B
> （约 295.4 MB）。离线验证（无设备）：QA 26/26、guard 204/204、preflight 65/65；
> S1f 冻结表与 S1e device NOT RUN 不变，loop8 仍 offline-only。
> 详见 `notes/xmnpu-p2-gemm-ab2b.md`、`notes/xmnpu-toolchain-status.md` §63、
> `notes/xmnpu-p2-sdk-sync-20261224-ab2b.md`。

## 2026-12-24 08:49 P2 S1g 计数读隔离真机探针补同步（历史）

> 最新状态：P2 GEMM 静态探针在 AB2a 后新增 **S1g**（`gemm_probe_static_s1g_f32`，static8
> 保留 word8 d44，在 A_SETUP 后 word35 插入 `d02/13 0x6004` count read；160 词、4 参数、
> box 512×8，全 8 行 C 16,384 B 比较；ELF 3,264 B sha `517223ed…`、plan sha `17513d04…`）。
> guard §9.56 已登记（strict PASS waived=18；`--no-waiver` 仍 FAIL 18）；lead 于
> 2026-12-24 08:49:03–08:49:04 唯一真机单窗 **PASS**（`evidence_s1g_20261224_084903`，
> out[0:16384] sha `06d97fbc…` == expected，attempts=1、无重试、health/boot/cleanup 正常；
> runner adb_rc=0/rc=0，plan nodes=1 args=4 dispatch=1 block=512 shared=0x20000）。
> 结论：保留 word8 d44 时 A_SETUP 后插 count read 不破坏 A/C 全 8 行静态通路；结合 S1f
>（d44→NOP FAIL）与 S1c_b（word8 被 count read 替换 FAIL），S1c_b 可归因于 word8 d44
> 缺失/替换而非 count-read 本身。未证明 A_SETUP 前 count read、非零 count、分支/回边、
> zero-trip 或 loop/TMA 循环体；`loop8` 仍 fail-closed、S1e 仍 device NOT RUN。

- copied 5（root/SDK 逐文件 SHA-256 一致，仅 notes）+ 新增同步记录：`xmnpu-guard.md`
  （§9.56 补记）、`xmnpu-p2-gemm-static.md`（§19）、`xmnpu-p2-loop8-analysis.md`（E2 完成）、
  `xmnpu-toolchain-status.md`（§62）、`xmnpu-v1-acceptance.md`（08:54 校准）；无 tools 改动。
  同步记录 `notes/xmnpu-p2-sdk-sync-20261224-s1g.md`；终版 **233 tools / 213 篇 notes**
  （notes/ 216 文件），全 SDK 1,321 文件 / 295,366,214 B（约 295.4 MB）。
- 验证（root 离线、无设备）：QA 26/26（36.9 s）、guard 204/204、preflight 65/65、gemm static
  1145/1145、gemm static device 74/74、AB2a 269/269、S1g `--check --variant s1g` strict PASS
  waived=18。`artifacts/`、ELF/plan/evidence、二进制与 `models/` 不随 SDK 同步。完整 SHA-256
  与限制见 `notes/xmnpu-p2-sdk-sync-20261224-s1g.md`。

## 2026-12-24 08:33 P2 AB2a 真机探针补同步（历史）

> 最新状态：P2 GEMM 在 AB1b 后新增 **AB2a**（3 描述符 DemoAdd ABI，M=8,K=1,N=512 f32，128 词；
> slots 0/2/4 + u32 6/7/8、3 TMA + 3 u32、box 512×1 + dispatch=8；A 窗口 lane0=A[m,0]，
> B 8 行复制 B[0,:]，C 全 8 行 16,384 B 比较）。kc-guard3 独立复核登记
> `gemm_probe_ab2a_3desc_f32`（strict waived=11；`--no-waiver` 仍 FAIL 11）；lead 专用 runner
> `tools/xmnpu_p2_gemm_ab2_run.py` 于 2026-12-24 08:27:28 单窗真机 **PASS**
> （`evidence_ab2a_20261224_082728`，out[0:16384] sha `e751b161…` == expected，attempts=1、
> 无重试、health/boot/cleanup 正常）。`test_xmnpu_p2_gemm_ab2.py` 269/269、
> `test_xmnpu_p2_gemm_ab2_run.py` 9/9。AB2a 仍是静态探针：B 行复制掩盖 B 映射错误、A rows2/3
> ±0 输出均 +0；未证明 B box8、3 描述符 8 行 C_SETUP、K=8 累加、动态 A gather、f16/int8、
> 性能或 Gate M2；`loop8` 仍 fail-closed、device NOT RUN。

- copied 13（root/SDK 逐文件 SHA-256 一致）：新增 tools 4（`xmnpu_p2_gemm_ab2.py`、
  `test_xmnpu_p2_gemm_ab2.py`、`xmnpu_p2_gemm_ab2_run.py`、`test_xmnpu_p2_gemm_ab2_run.py`），
  变更 tools 2（`xmnpu_guard.py`、`test_xmnpu_guard.py`）；新增 notes 2
  （`xmnpu-guard-review-gemm-ab2.md`、`xmnpu-p2-gemm-ab2.md`），变更 notes 4
  （`xmnpu-guard.md` §9.65 真机回填、`xmnpu-p2-gemm-next.md` 进展补记、
  `xmnpu-toolchain-status.md` §61、`xmnpu-v1-acceptance.md` 08:33 校准）。同步记录
  `notes/xmnpu-p2-sdk-sync-20261224-ab2a.md`；终版 **233 tools / 212 篇 notes**（notes/ 215 文件），
  全 SDK 1,320 文件 / 295,350,488 B（约 295.3 MB）。
- 验证（root 离线、无设备）：guard 204/204、preflight 65/65、AB2a 269/269、AB2 runner 9/9、
  AB1a 454/454、AB1b 342/342、AB0 250/250、AB0 device 66/66、gemm static 1145/1145、gemm static
  device 74/74、registry 7/7、e2e 29/29、e2e registry 3/3、QA 26/26（34.7 s）；
  `xmnpu_p2_gemm_ab2_run.py --check` → GUARD PASS (waived=11) / PRECHECK PASS。
  `artifacts/`、ELF/plan/evidence、二进制与 `models/` 不随 SDK 同步。完整 SHA-256 与限制见
  `notes/xmnpu-p2-sdk-sync-20261224-ab2a.md`。

## 2026-12-24 07:22 P2 AB1b 真机探针补同步

> 最新状态：P2 GEMM 在 AB1a 后推进到 **AB1b**（M=8,K=7,N=512 f32 静态顺序累加，576 词；
> A 窗口 rows0..6=B、row7 A 标量 k-major；全部 8 行有效共 16384 B）。`kc-guard3` 独立复核并
> 登记 `gemm_probe_ab1b_f32`（waived=74；`--no-waiver` 仍 FAIL 74）；lead 用专用 runner
> `tools/xmnpu_p2_gemm_ab1b_run.py` 于 2026-12-24 07:13:24 单窗真机 **PASS**
> （`evidence_ab1b_20261224_071324`，8 行逐字节等于 expected，out sha `2d33285c…`；
> attempts=1、无重试、health/boot/cleanup 正常）。`test_xmnpu_p2_gemm_ab1b.py` 342/342、
> `test_xmnpu_p2_gemm_ab1b_run.py` 9/9。AB1b 仍是最小静态探针（K≤7、f32、预打包 A）；AB2
> （3 描述符/更大 K/动态 gather）与 f16/int8/性能、Gate M2 未达；`loop8` 仍 fail-closed、
> device NOT RUN。

- copied 13（root/SDK 逐文件 SHA-256 一致）：新增 tools 4（`xmnpu_p2_gemm_ab1b.py`、
  `test_xmnpu_p2_gemm_ab1b.py`、`xmnpu_p2_gemm_ab1b_run.py`、`test_xmnpu_p2_gemm_ab1b_run.py`），
  变更 tools 2（`xmnpu_guard.py`、`test_xmnpu_guard.py`）；新增 notes 2
  （`xmnpu-guard-review-gemm-ab1b.md`、`xmnpu-p2-gemm-ab1b.md`），变更 notes 4
  （`xmnpu-guard.md` §9.64 真机回填、`xmnpu-p2-gemm-next.md` 进展补记、
  `xmnpu-toolchain-status.md` §60、`xmnpu-v1-acceptance.md` 07:20 校准）。同步记录
  `notes/xmnpu-p2-sdk-sync-20261224-ab1b.md`；终版 **227 tools / 209 篇 notes**（notes/ 212 文件），
  全 SDK 1,313 文件 / 约 295.1 MB。
- 验证（root 离线、无设备）：guard 200/200、preflight 65/65、AB1b 342/342、AB1b run 9/9、
  AB0 250/250、AB0 run 6/6、AB1a 454/454、AB1a run 8/8、gemm static 1145/1145、gemm static
  device 74/74、registry 7/7、e2e 29/29、e2e registry 3/3、noncnn 52/0、noncnn device mock
  13/13、QA 26/26；`xmnpu_p2_gemm_ab1b_run.py --check` → GUARD PASS (waived=74) / PRECHECK PASS。
  `artifacts/`、ELF/plan/evidence、二进制与 `models/` 不随 SDK 同步。完整 SHA-256 与限制见
  `notes/xmnpu-p2-sdk-sync-20261224-ab1b.md`。

## 2026-12-24 06:34 P2 AB1a 真机探针补同步

> 最新状态：P2 GEMM 从 AB0（M=3,K=2,N=512，比较 6144 B）推进到 **AB1a**（M=8,K=1,N=512 f32；
> A 窗口 T=9 4B uniform offset / 2 描述符 / 4 参数；全部 8 行有效共 16384 B）。`kc-guard3`
> 独立复核并登记 `gemm_probe_ab1a_f32`（waived=26；`--no-waiver` 仍 FAIL 26）；lead 用专用
> runner `tools/xmnpu_p2_gemm_ab1_run.py` 于 2026-12-24 06:29:10 单窗真机 **PASS**
> （`evidence_ab1a_20261224_062910`，8 行逐字节等于 expected，out sha `086e8886…`；
> attempts=1、无重试、health/boot/cleanup 正常）。`test_xmnpu_p2_gemm_ab1.py` 454/454、
> `test_xmnpu_p2_gemm_ab1_run.py` 8/8。AB1a 仍是最小静态探针；AB1b（K=7 累加）与 AB2
> （3 描述符/更大 K）未实现，Gate M2 未达；`loop8` 仍 fail-closed、device NOT RUN。

- copied 12（root/SDK 逐文件 SHA-256 一致）：新增 tools 4（`xmnpu_p2_gemm_ab1.py`、
  `test_xmnpu_p2_gemm_ab1.py`、`xmnpu_p2_gemm_ab1_run.py`、`test_xmnpu_p2_gemm_ab1_run.py`），
  变更 tools 2（`xmnpu_guard.py`、`test_xmnpu_guard.py`）；新增 notes 2
  （`xmnpu-guard-review-gemm-ab1a.md`、`xmnpu-p2-gemm-ab1.md`），变更 notes 4
  （`xmnpu-guard.md` §9.63 真机回填、`xmnpu-p2-gemm-next.md` 进展补记、
  `xmnpu-toolchain-status.md` §59、`xmnpu-v1-acceptance.md` 06:32 校准）。同步记录
  `notes/xmnpu-p2-sdk-sync-20261224-ab1a.md`；终版 **223 tools / 206 篇 notes**（notes/ 209 文件），
  全 SDK 1,306 文件 / 约 294.9 MB。
- 验证（root 离线、无设备）：guard 196/196、preflight 65/65、AB1a 454/454、AB1a run 8/8、
  `xmnpu_p2_gemm_ab1_run.py --check` → GUARD PASS (waived=26) / PRECHECK PASS、registry 3/3、
  QA 26/26（36.1 s）。`artifacts/`、ELF/plan/evidence、二进制与 `models/` 不随 SDK 同步。
  完整 SHA-256 与限制见 `notes/xmnpu-p2-sdk-sync-20261224-ab1a.md`。

## 2026-12-24 05:31 P2 GEMM 探针（S1i/AB0）补同步

> 最新状态：P2 GEMM 从 S1i（8 行独立逐行乘积探针，真机单窗 04:50:10 PASS，out 16384 B sha `ff0d6581…`）推进到 AB0（真实 A·B M=3,K=2,N=512 f32 预打包 A；guard 登记 `gemm_probe_ab0_f32`，唯一真机单窗 05:23:43 PASS，out[0:6144] sha `c49be999…`；runner rc=0、0.108 s；rows3..7 未定义未比较）。`notes/xmnpu-p2-loop8-analysis.md` 记录 loop8 REJECT，仍 fail-closed、device NOT RUN。AB0 仍为静态最小探针，Gate M2 未达；AB1a/AB1b、更大 M/K、f16/int8 与性能未做。

- copied 21（root/SDK 逐文件 SHA-256 一致）：新增 tools 6（`xmnpu_p2_gemm_ab*.py` 与 `test_xmnpu_p2_gemm_ab*.py`），变更 tools 6（`xmnpu_guard.py`、`test_xmnpu_guard.py`、`xmnpu_p2_gemm_static*.py` 与测试）；新增 notes 5（`xmnpu-guard-review-gemm-s1i.md`、`xmnpu-p2-loop8-analysis.md`、`xmnpu-p2-gemm-next.md`、`xmnpu-p2-gemm-ab.md`、`xmnpu-guard-review-gemm-ab0.md`），变更 notes 4（`xmnpu-guard.md`、`xmnpu-p2-gemm-static.md`、`xmnpu-toolchain-status.md` §57–§58、`xmnpu-v1-acceptance.md`）。同步记录 `notes/xmnpu-p2-sdk-sync-20261224.md`；终版 **219 tools / 203 篇 notes**（notes/ 206 文件），全 SDK 1,299 文件 / 约 294.7 MB。
- 验证（root 离线、无设备）：guard 192/192、preflight 65/65、AB0 250/250、AB0 device 66/66、AB0 run 6/6、gemm static 1145/1145、gemm static device 74/74、registry 7/7、QA 26/26（34.9 s）；`tools/xmnpu_p2_gemm_ab_device.py --check`（不 skip-guard）PASS。`artifacts/`、ELF/plan/evidence、二进制与 `models/` 不随 SDK 同步；完整 SHA-256 与限制见 `notes/xmnpu-p2-sdk-sync-20261224.md`。

## 2026-12-24 验收口径校准与夹具隔离补同步（03:52）

> 最新状态：`xmnpu-v1-acceptance.md` 更新为 2026-12-24 口径（§0 一页结论；§1–§5 明确标为 2026-12-22 历史快照）；生产 guard/preflight 语义未改，两处基线夹具改用空临时 `elf_root` 隔离，不受 P4 evidence 的 `convSplitHW.elf` 副本影响。

- copied 4（root/SDK 逐文件 SHA-256 一致）：`notes/xmnpu-v1-acceptance.md`（60,409 B，sha256 `55e3425e66a96a066c8552b66d596fcca68ada911fbdb9793acceabe31b4a6ff`）；`notes/xmnpu-toolchain-status.md`（114,646 B，sha256 `fb4b37ed4479905fc207f8f74ae5ef6debc348584d9213285c2d3ce17299102c`，§56）；`tools/test_xmnpu_guard.py`（341,815 B，sha256 `1f0afb6b6aee50fc128b69a7ee40a638bd6e580c7bcd44f6ab19867dc302541f`）；`tools/test_xmnpu_preflight.py`（80,397 B，sha256 `273a7e634ad0aacd4cf788e85b8374495d51d96eee9a9f57b157b688dba3e85b`）。本轮记录追加至 `notes/xmnpu-sdk-sync-20261224-diag.md`（无新增文件）；终版 209 tools / 197 篇 notes（notes/ 200 文件），全 SDK 1,287 文件 / 294,399,553 B。
- 验证（根仓库、离线、无设备）：guard 184/184、preflight 65/65、QA 26/26、e2e 29/29、e2e registry 3/3、noncnn 52/0、noncnn device mock 13/13；artifacts/二进制/models 不随 SDK 同步。

## 2026-12-24 控制流诊断修复补同步

> 最新状态：`tinyyolov3` 的 `Loop` 带 `body` GraphProto 属性时，importer 现在先检查不支持的算子 handler、再解码属性，报清晰 `E_UNSUPPORTED_OP`（保留 node/op 与 hint：control-flow ops (If/Loop/Scan) outside v1 scope；unroll the loop at export time），不再误报 `E_ATTR_VALUE`；`tinyyolov3` 仍为 v1 非目标，控制流不实现。

- copied 4（root/SDK 逐文件 SHA-256 一致）：`tools/xmnpu_onnx_importer.py`（225,872 B，sha256 `a7312ea20ec9d7da6163194e98b084c9c263f3b63694c84c61bcb5803a00de9d`）；`tools/test_xmnpu_ir.py`（144,393 B，sha256 `431358b5a8b1bfe0576b0548509e30607ebda0f094e385a6aba0ad2dd9624d9b`）；`notes/xmnpu-op-gap-audit.md`（26,277 B，sha256 `b5f16d9ab59f1360409dd28c1af098cc2b230599bd8755ac38e6413c09153d76`，头部与 §7.6）；`notes/xmnpu-toolchain-status.md`（112,636 B，sha256 `52f450c25ddcd971c8370301479062fa658dff444dae58ca1b3cddd55f337379`，§55）。本记录 `notes/xmnpu-sdk-sync-20261224-diag.md` 随后加入；终版 **209 tools / 197 篇 notes（notes/ 200 文件）**，全 SDK 1,287 文件 / 约 294.4 MB。
- 验证（离线、无设备）：root `tools/test_xmnpu_ir.py` 34/34（新增带 `body` GraphProto 的 Loop 回归，`tinyyolov3` 预期码更新为 `E_UNSUPPORTED_OP`）；`tools/xmnpu_compile.py models/prepared/tinyyolov3.onnx` 文本与 `--json` 均为上述诊断；QA 26/26；noncnn 52/0；e2e 29/29；SDK `tools/test_xmnpu_ir.py` 34/34（真实模型用例因 SDK 无 `models/prepared` SKIP）。
- 边界：仅调整诊断顺序与错误分类，不改变控制流支持范围；无设备操作、无 runner/ELF/guard 改动。

## 2026-12-24 03:25 P4 CI 注册表门禁与文档校准补同步

> 最新状态：新增自包含 `tools/test_xmnpu_e2e_registry.py`（3/3，无 models/ONNX/golden/ELF 资产依赖），校验 manifest/registry 23 模型顺序、M1 5 / extended 18 划分、P4 5 个非 CNN 的 `suite=extended`/tolerance/`strict_ulp_passed=false` 声明与 `--list-models` 23 条；CI workflow 的 host-local 自包含回归接入该测试，完整 e2e 29 项仅在基线模型资产存在时条件运行（SDK 无 `models/`，模型回归需回根工作区）。

- copied 3（root/SDK 逐文件 SHA-256 一致）：new `tools/test_xmnpu_e2e_registry.py`（6,119 B，sha256 `f0642a5a73138e03b4831ba138750627fe8ff5aedbd69a103476f346a61ffc99`）；changed `notes/xmnpu-p4-noncnn.md`（35,701 B，sha256 `f9da2ef5809568325e0baa198c9b63f3b889650574730208d3ab0fea1e2dbd4f`，§8 CI 三个自包含回归与条件 e2e）；changed `notes/xmnpu-toolchain-status.md`（111,243 B，sha256 `4b0b62ff0f70d531bac1d3265c7cba0dd84c4b41859a5bf22e4de524e6d9e854`，§54）。本记录 `notes/xmnpu-p4-sdk-sync-20261224-ci.md`（2,848 B，sha256 `80d3c4d25127330474d51b7408907d6dfeac42914ad9cb85424a87d9a26f0236`）随后加入；终版 **209 tools / 196 篇 notes（notes/ 199 文件）**，全 SDK 1,286 文件 / 约 294.4 MB（已清理 `__pycache__`）。
- 验证（离线、无设备）：`test_xmnpu_e2e_registry.py` 3/3；`.github/workflows/xmnpu-local-ci.yml` PyYAML `safe_load` 通过、2 jobs/11 run 块全部 `bash -n` 通过（workflow 与 `models/README.md` 仅根仓库，不入 SDK）；此前 29/29 e2e、52/0 noncnn、13/13 noncnn_device、26/26 QA 代码/资产未变。
- 边界：5 个非 CNN 仍未并入 v1 的 15/18 device 矩阵（真机走 `tools/xmnpu_noncnn_device.py`）；`models/models.json` 顶层 `e2e_summary` 仍历史 18 快照（`models/` 不随 SDK 同步）；本轮无 runner/ELF/guard 改动、无设备操作。

## 2026-12-24 03:15 P4 23 模型 e2e 注册表补同步

> 最新状态：`tools/xmnpu_e2e_model.py` registry 为 **23 模型**（原 18 + 5 个非 CNN，`EXTENDED_MODELS=18`、`TARGET_MODELS=5` 与默认 `--models` 仍 M1 5 个）；5 个非 CNN 以 `suite=extended` 仅入 host compile/interpret/dry-run 元数据，**未并入 v1 的 15/18 device 验收矩阵**，真机仍走独立 `tools/xmnpu_noncnn_device.py` 单窗门禁。

- copied 4（root/SDK 逐文件 SHA-256 一致）：`tools/xmnpu_e2e_model.py`（177,688 B，sha256 `b7f7fdc1e55ade3bdb4c5b0033847118bb7ed3f80704f7b7c387a89ba1ab08bd`）；`tools/test_xmnpu_e2e_model.py`（87,628 B，sha256 `5b6c24f251ee243bbe8c3093d424e692ed2fbede0362df1badeb79287445c004`，root host 29/29）；`notes/xmnpu-p4-noncnn.md`（35,021 B，sha256 `96e390f2de2e410dbe7ff73d8a72f2cf9205412f5bfb0de5a4e147e8a7daef99`）；`notes/xmnpu-toolchain-status.md`（109,901 B，sha256 `b3bd00995f3724e92d305301dccf0dc110fe8e7c563b2bdc018535df785f8a26`，§53）。本记录 `notes/xmnpu-p4-sdk-sync-20261224-e2e23.md` 随后加入；终版 **208 tools / 195 篇 notes（notes/ 198 文件）**，全 SDK 1,284 文件 / 约 294.4 MB。
- 验证（root，均离线）：`test_xmnpu_e2e_model.py` 29/29、`test_xmnpu_noncnn.py` 52/0、`test_xmnpu_noncnn_device.py` 13/13、QA 26/26；`--list-models` root/SDK 均为 23 条（M1 5 / extended 18）；`--models all --dry-run` 返回 23 条（22 条 `dry_run=true`，`tinyyolov3` 既有 `E_COMPILE_ERROR`，v1 非目标）。SDK `test_xmnpu_e2e_model.py` 为 9/29，20 项失败均因 SDK 不同步 `models/`（prepared/golden/models.json）与 ELF 资产，非代码回归；根仓库同测试 29/29。
- 仅根仓库（不入 SDK）：重跑 `test_xmnpu_noncnn.py` 后 `models/reports/p4_noncnn_matrix.json` 的 5 模型 tolerance 更新为注册表声明（`declared=true` 等 40 行）；`models/models.json` 顶层 `e2e_summary` 仍历史 18 快照（未授权改 models，见 `notes/xmnpu-p4-noncnn.md` §10 item 10）。
- 边界：5 个模型为仓库内合成模型，f16 默认 `atol=rtol=0.02` 门控，`wide_deep_rec`/`seq_tagging_mlp` max_ulp 119/16 仅诊断、未声称 strict ≤2 ULP；ensuite 未并入 15/18 device 矩阵；本轮无设备操作、无 runner/ELF/guard 改动。

## 2026-12-24 02:51:42 P4 非 CNN 增量同步（5 模型真机 5/5）

> 最新状态：5 个仓库内合成非 CNN 模型单帧真机 **5/5 PASS**（M1 f16 默认 `atol=rtol=0.02`；`wide_deep_rec`/`seq_tagging_mlp` max_ulp 119/16，未满足 strict ≤2 ULP；非公开真实模型）；R1c 仍 opt-in、默认推荐 R2，cache-flush 依赖当前驱动。

- 触发：`tools/xmnpu_noncnn_device.py` 门禁（health before/after + 持锁 + 单窗 timeout + 失败冻结）与 5 模型真机补证（2026-12-24 02:44–02:45）写入 `notes/xmnpu-p4-noncnn.md` §11、`notes/xmnpu-toolchain-status.md` §52。
- copied 4（root/SDK 逐文件 SHA-256 一致）：new `tools/xmnpu_noncnn_device.py`（60,075 B，sha256 `bf22054e45335faf7131e019f29a593870b1afea3d2b94a0aee5d115c13992bb`，`--prepare/--dry-run/--run-device`）；new `tools/test_xmnpu_noncnn_device.py`（16,521 B，sha256 `54138d5923a9edf4a28e3e5e0467c62dbda2dbed0f9991924f0bda69049630cf`，root host mock 13/13；SDK 无 `models/`，fixture 需回根工作区）；changed `notes/xmnpu-p4-noncnn.md`（32,865 B，sha256 `35abf967b0aa9bb8431b2730178bcc4bf5abe8980ef5eccc72679a5f1e94b6ef`）；changed `notes/xmnpu-toolchain-status.md`（107,837 B，sha256 `4ca07e4de82b8d25852d672953d9767f7a2f26e5a3c6b4cfb8f8a9f067ad83e8`，§52）。runner 源码无改动（`775683e3…`）。
- 同步前后（`tree_stat` 排除 `__pycache__`）：1,280 files / 294,237,278 B → 1,282 files / 294,323,154 B；tools 206→208（new 2）、notes 193（changed 2）；加本报告后终版 **208 tools / 194 notes**。本报告为 `notes/xmnpu-p4-sdk-sync-20261224-noncnn.md`（8,481 B，sha256 `69fbab5c13ef1aeeac0a78849ae245f1058f7eb2753e0ed2d94975fc3c8195c7`），不计入 copied 4。
- 5 模型结果：`wide_deep_rec`（plan `18fd46cc…`/3,941 B/5 nodes/3 ELF，logits 32 B sha `b90ca5f7…`，max_abs 7.4965e-4，max_ulp 119）、`attn_pool`（`7424e04f…`/29,868 B/82/11，embedding 32 B sha `3facaf1a…`，3.4100e-4，ulp 1）、`mlp_tabular`（`635826fd…`/31,315 B/84/12，probs 20 B sha `b1b6b8d5…`，3.4802e-5，ulp 1）、`seq_tagging_mlp`（`ac4a5366…`/3,183 B/5/3，logits 64 B sha `b8f7983f…`，2.4940e-4，ulp 16）、`embedding_lookup`（`3eb844ea…`/767 B/2/2，embeddings 128 B sha `231f16cc…`，5.4389e-5，ulp 0）。全部 runner exit 0、`compare.fail_count=0`、health before/after OK、cleanup OK。
- guard：正式（既有 ELF waiver）5/5 ok、errors=0；no-waiver 仅既有 ELF policy waiver，plan errors=0；`required_new_elf_pins=[]`、`required_new_plan_pins=[]`（新 plan 由 lead 核验接受）。两次初测因 toybox flock 语法造成 health-blocked（`ran=false`，未启动 runner、无 FROZEN），改为 `{ flock -n 0; } 0< .devlock` 后修复。
- 边界：plan/device outputs/evidence/apk 等仅根 `artifacts/`（`artifacts/xmnpu/p4_noncnn/`），不随 SDK 同步；`models/` 不同步；SDK 中无 `models/` 时 `--dry-run`/模型回归需回根工作区。该 02:51 时点 `xmnpu_e2e_model.py` 注册表仍 18（已于 03:15 统一为 23，见顶部）；CI 骨架仍 host-only。详见两篇 notes 与 `notes/xmnpu-p4-sdk-sync-20261224-noncnn.md`。

## 2026-12-24 R1c cache-flush 增量同步（02:11:48）

> R1c 状态（2026-12-24 02:11 同步时口径）：R1c 仍为显式 `--reuse-subgraph` opt-in，常驻默认推荐仍是 R2 `--reuse-stream`；旧仅 barrier（`d8d6f1ed…`）/无 barrier 版本勿用于共享 alias 全图。

- 本轮 copied 5（与根工作区逐文件 SHA-256 一致）：`tools/test_xmnpu_kgraph_runner_cli.py`（63,370 B，sha256 `4efc9c4f…`，host mock 19/19）；`notes/xmnpu-p3-runner-r1.md`（76,347 B，sha256 `c6e98f3e…`，§4.16/§5）；`notes/xmnpu-toolchain-status.md`（104,372 B，sha256 `3d3519df…`，§51）；runner 源码 `src/xmnpu_kgraph_run.cpp` 与 `tools/npu/src/xmnpu_kgraph_run.cpp`（150,990 B，sha256 `775683e3…`）。完整 sha256 与计数见 `CHANGELOG.md` 与 `notes/xmnpu-p4-sdk-sync-20261224.md`。
- 同步前后（`tree_stat` 排除 `__pycache__`）：1279 files / 294,203,635 B → 1279 files / 294,223,701 B；自动同步范围 400 个目标路径（tools 206 / notes 192 / runner 2）中 same 395 + copied 5，`unstable=[]`；随后加入本报告副本与文档更新，终版 206 tools / 193 notes。
- **R1c cache flush 修复**：生产 runner 在 R1c `--reuse-subgraph` 每节点 `barrier(mode 0)` 后追加 `midaSubgraphAddCacheFlushNode`（`l1c_mode=4, l2c_mode=2, cache_type=20`，其余参数 0），新增 `--reuse-subgraph-no-cache-flush` 仅作 ablation；`R1P` 输出 `cache_flushes_added=N`。生产二进制 `artifacts/xmnpu/p3fusion/xmnpu_kgraph_run_r1c_flush`（246,888 B，sha256 `e3fd69a2…`）于 2026-12-24 02:03 单窗通过 1080p 62 段 / 185,541 节点，**14/14 输出 sha == R0 baseline**（p13 `ebba8f15…`、fnv64 `d9e5a5d1…`、tail zero），host_wall 44.425 s；smoke 64x40 19 节点/19 barrier/19 flush PASS；证据 `artifacts/xmnpu/p3fusion/evidence/r1c_flush_1080p_20261224_020313/`。主机 `test_xmnpu_kgraph_runner_cli.py` 19/19；root 与 SDK 副本各重跑 19/19。
- 边界与未决：新二进制、evidence、artifacts 不随 SDK 同步（SDK `artifacts/` 仍为旧快照，`tools/npu/out/xmnpu_kgraph_run` 未刷新）；R1c 多帧未验证；cache flush 语义依赖当前 xnrt/driver/libxnumd，换驱动/平台需重验；R1c 仍 opt-in、默认推荐 R2；旧无 barrier/仅 barrier 版本禁用。

## 2026-12-23 终版同步（历史；两轮主同步 + R1c 收尾/barrier 补同步）

> 以下为 2026-12-23 历史快照口径；R1c 1080p 与 cache flush 最新结果见顶部 2026-12-24 节。

- 同步时间线：第一轮 17:51:42（copied 79；tools 204、notes 187 篇）；第二轮 22:34:59（copied 34；tools 206：new 2/changed 15；notes 191 篇：new 4/changed 11；runner 2 路径变更）；R1c 1500 节点链收尾补同步 22:40:57（copied 2，均为 notes：`xmnpu-p3-runner-r1.md`、`xmnpu-toolchain-status.md`）；R1c barrier 补同步 23:07:32（copied 5：tools 1 changed 1、notes 2、runner 2；206 tools/192 notes 均 same）。逐文件名单、计数与校验见 `CHANGELOG.md` 与 `notes/xmnpu-p4-sdk-sync-20261223.md`。
- 同步范围与边界：`tools/`、`notes/`、`src/`（runner）与根工作区一致（tools 206 / notes 192 篇含 `xmnpu-p4-sdk-sync-20261223.md`；runner 两路径）；`artifacts/` 仍为 12-18 旧快照，`models/` 不随 SDK 同步；未复制新二进制、缓存、venv；SDK 仅保留 2 个旧 `artifacts/densecvt/__pycache__` pyc。
- 最新验证（2026-12-23，均无设备）：
  - **int8 整图真机终版 PASS**：mobilenetv2_int8（plan `1c4e92dd…` / 113,337,583 B，manifest `9a56bed3…`，consts 4,645）与 shufflenetv2_int8（plan `81787c59…` / 47,400,113 B，manifest `562a700e…`，consts 2,228）均 diff=0、max_abs=0；evidence `artifacts/xmnpu/int8_full/evidence_shuffle_int8_20261223_222102/` 与 `artifacts/xmnpu/int8_full/evidence_mobile_int8_20261223_222342/`。修复 gate const-bundle `--in-file`、memplan written-const pin、xpad/copy2d 行广播 TMA 截断；`xmnpu_int8_full_device.py --check --variant all` CHECK PASS，guard strict errors=0（waived 4604/5651）。
  - **P2 GEMM**：S1d 单窗 PASS（word47 low 0x7000 根因）；S1f 单窗 FAIL 已冻结（word8 d44 不可删）；S1e/S1g device NOT RUN；S1h 单窗 PASS 但仅 row0 探针数据（expected 8 行均等于 row0），不是完整 8 行独立 GEMM；loop8 仍 offline-only。
  - **P3 runner**：R2 `--reuse-stream` 1080p 单帧真机 PASS；R2M `--frames 3` 1080p 真机 PASS（3 帧×14/14 逐位一致、host_wall 285.8 s；每帧仍重建 62 段）；R1c 1500 节点链初始 split=256 前 512 B 错配的根因已定位并修复——`create_reuse_subgraphs` 缺 `midaSubgraphAddBarrierNode`（kernel→kernel TMA RAW barrier）；新二进制 `xmnpu_kgraph_run_r1c_barrier`（sha `d8d6f1ed…`）23:03:11–23:03:19 单窗 baseline R2 + 7 splits（256/512/768/1024/1500/2048/3000）全部 4096 B 逐字节 PASS（sha `d1c8a877…`、mismatch 0、`barriers_added=节点数`）；R2/R2M 结论不变，R1c 1080p 62 段全图与 barrier 开销在 12-23 当时未复验（已由 2026-12-24 cache-flush 修复验证，见顶部），默认仍 R2，旧无 barrier 二进制禁用。
  - **P4 非 CNN/异形状**：5 模型 `mlp_tabular`、`attn_pool`、`wide_deep_rec`、`seq_tagging_mlp`、`embedding_lookup` 本地 compile+interpret 5/5（`test_xmnpu_noncnn.py` 52/52、`models/reports/p4_noncnn_matrix.json`），ORT CPU golden、来源/许可见 `models/sources.json`；仅主机未真机，e2e 注册表仍 18。CI 骨架 `.github/workflows/xmnpu-local-ci.yml` 仅跑无设备本地回归，真机步骤默认不跑。
  - **回归/自检**：root `noncnn` 52/52、`model_lib` 8/8、`e2e_model` 27/27、QA 26/26、`p1_lowering_extra` 65/65、int8 `--check` PASS；SDK 230 个 `.py` AST 错误 0、`xmnpu_guard` 1.0、`conv_guard` 11/11、`robustness` 23/23、`ir` 34/34；SDK `p1_lowering_extra` 51/53 因缺 `models/` 2 项环境性失败（根仓库 65/65）。
- 硬约束与未决：KernelSU 软件 root / bootloader 锁定，只写 `/data/local/tmp/fsr4_npu` 与 `/tmp`，真机 `.devlock`+timeout+preflight+前后健康检查；kc-p4 两轮同步未触设备/adb、未 commit，R1c barrier 的离线构建、门禁准备与 23:03 真机单窗由 lead 完成（不含在 SDK 同步脚本内）；`artifacts/` 新 evidence/二进制不随 SDK；S1h evidence 目录已统一为 `..._184241/`（root 与 SDK 的 `toolchain-status` §48 均已修正），`p1-lowering-gaps` 测试计数已更新为 65/65、noncnn 52/52（5/5 compile+interpret）；R1c 1080p 62 段全图已由 2026-12-24 cache-flush 修复验证（barrier 开销未单独复验；R1c 多帧未验）、S1f 冻结、S1e/S1g 未跑、P4 仅主机、SDK 无 models 导致 2 项失败等详见 `notes/xmnpu-p4-sdk-sync-20261223.md`。

## 历史：2026-12-22 18:45 v1.0 增补快照（P0–P4 实施后）

- 已同步工作区最新 `tools/*.py`（177 个）、`tools/fsr4/` 工具与配置（不含 `tests/_pydeps/weights` 之外的大目录）、`notes/*.md`（166 篇）、`src/xmnpu_*.cpp` 与 `xmnpu_*.h`；`artifacts/` 仍为 2026-12-18 快照，本轮新增产物（`artifacts/xmnpu/{p2reduce,tileir,googlenet,densenet,fsr402_full,p3,*}` 等）在工作区 `artifacts/xmnpu/`。
- v1.0 现状与验收：根 `README.md`「v1.0 验收现状（2026-12-22）」、`notes/xmnpu-v1-acceptance.md`、`notes/xmnpu-p4-final.md`、`notes/xmnpu-toolchain-status.md` §20–§21、`docs/final-report.md` §17。
- 关键结果：M1 15/15 真实模型真机通过；FSR4 4.0.2 1920x1080 真机 14/14 逐位 0 mismatch（62 段、device 167.9s，final fnv `d9e5a5d1054db4f9`）；IO 优化后 1080p 260.7→196.2s（-24.7%）、960x544 46.7→36.7s（-21.4%）；TileIR v1 15/15、v2 21/21×3、v2b 8/8、googlenet/densenet121 tileir、aluLoop 计数循环、reduce_anyd 行带化 8/8 真机 PASS；tma_loop_v1 v2a 真机 FAIL 已 fail-closed 冻结；guard 166/166、preflight 53/53、QA 26/26；int8 语义 lowering 0 mismatch、exactconv_int8/merge/DD v480 真机、QMM/QGAP/QDQ 离线 0 mismatch、严格 DD quant 核离线（未真机/未登记）。
- 硬约束不变：KernelSU 软件 root / bootloader 未解锁，只写 `/data/local/tmp/fsr4_npu` 与 `/tmp`，真机 `.devlock` + timeout + preflight + 前后健康检查。

玄戒 O3 NPU（yingtian / 小米 Pad 9 Pro Max）的 xmnpu 内核 ELF 生成、汇编、加载执行、TMA/tile 向量内核、多 block 执行、图编译器与 FSR4 移植工具链。

**历史状态（2026-12-18 14:30）**
- **编译/执行底座**：自建 `.mida` ELF 可被 `libxnumd.so` 加载并在真机执行；基础内核 11/11、tile 18/18、多 block 17/17、图编译器 5 节点/64KB 图、xnnl 混排 19/19 均真机 PASS。
- **已接入内核/原语**：stock conv raw（f16/i8、group 块对角、20 xparam、SDP per-tensor/per-OC+bias OC≤224/96）、stock Gather（K≤64）、Slice、dense CVT（f16/f32/i8/u8 + stock quant 8 节点）、elem（i8 逐点 + 独立 f32/f16 核）、phase（打包/解包/宽相位）以及 exactconv 自研精确内核（f16/f32/i8；p0/p3/p6/p9/p11/p13 与 CT2D；含 fp8 11 规格）。
- **FSR4 4.0.2**：
  - **i8 exact 严格链**（14/14 pass 0 mismatch）：真机 64x40 / 320x240 / 480x360 / 640x480 / **960x544**（27,369 节点、plan 22.0MB、arena 0.512GB、12 段、verify 88.3s）；**1920x1080 仅离线 compile-only**（128,698 节点、arena 116.5MB、arena 2.06GB、62 段、4,759 chunks、final_ref `d9e5a5d1054db4f9`，未真机）。详见 `notes/xmnpu-fsr402-full-chain.md` §10。
  - **fp8_no_scale 严格链**：64x40 三配置真机 14/14 0 mismatch（857 节点、plan 374KB、inst 84–89ms + launch 14.8–15.1ms）；320x240 真机==本地严格链 0 mismatch（1941 IR/2241 plan 节点、447MB、inst 262.5ms + launch 113.4ms）。与 `fsr4_ref_fp8` 的差异起于 p0 1/307200（host 顺序累加 vs exact 成对累加，f32 舍入边界，已归因）。详见 `notes/xmnpu-fp8-model.md` §10。
  - **fast 近似链 + 真实 GPU pre/post**：e2e vs 参考 PSNR 320x240 52.12dB、480x360 54.84dB、640x480 51.37dB（GPU pre 0.2–0.5ms、post 0.2–0.4ms；NPU launch 0.32–1.31s；端到端 wall 3–15s 主耗在 runner 计划加载/建图/IO）；temporal3 52.80–54.84dB（残差来自 f16 exact 1-ulp 经 recurrent 级联）。详见 `notes/xmnpu-fsr402-e2e-fast.md`。
- **QA**：本地 `test_xmnpu_*` 26/26 PASS（~35s，`artifacts/xmnpu/qa/run_local_tests.py`）；真机冒烟 18 项 PASS（~2min）。SDK 根目录旧副本已清理，`artifacts` 扁平同步（不含 tmp）。
- **未解/限制**：1080p 未真机（外推 6–10min/次，需 runner 常驻/权重常驻/少 in-file）；全量本地 interpret 1080p 需 38GB buffer 未跑；10-bit FP16 路线与 4.1.0/4.1.1 Full 未移植；dwConv raw 仅 f32 探针、f16 不可行；stride2/dilation/非方核仅靠相位拆解；scatter 未接入图编译器；runtime/内存复用与 4K/全帧仍受限。
- 文档索引：`notes/xmnpu-toolchain-status.md` §16（终稿）、`notes/xmnpu-integration-qa.md`、各 `notes/xmnpu-*`；SDK 与工作区 `sdk/xmnpu/{tools,notes,src,artifacts}` 一致。

## 目录

| 路径 | 内容 |
|---|---|
| `tools/xmnpu_elf.py` | `.mida` ELF 解析/构造（64/64 既有模块 round-trip 逐字节一致） |
| `tools/xmnpu_asm.py` | 汇编器 DSL（`Asm`、`kernel_def`、`write_elf`、`copykernel_asm` 等） |
| `tools/xmnpu_isa.py` / `xmnpu_decode.py` | ISA 字段表/反汇编/统计 |
| `tools/xmnpu_kernels.py` | 基础内核库 11 个（copy/zero/fill/stride/f16/f32/memov/abs/not/branch），29/29 真机 PASS |
| `tools/xmnpu_kernels_alu.py` | ALU 内核集（clampU8/reluU8/mulU8/subF32/negF32/reluF32/relu6F32/clampF32/relu6F16/subF16/i16Sub/pack*/absF16 等） |
| `tools/xmnpu_kernels_alu3.py` | 可复用指令常量/配方（`--selftest`/`--verify`） |
| `tools/xmnpu_kernels_tile.py` | tile 内核生成：patch stock `elf22_DemoAddKernel.elf` 模板 → 18 个 ELF（`demo_add_{f32,f16,u8}_{add,sub,mul,min,max,copy}.elf`） |
| `tools/xmnpu_kernels_tile_test.py` | tile 单/多 block 真机自测（18/18 PASS） |
| `tools/xmnpu_multiblock_test.py` | 多 block 配方与吞吐自测（17/17 PASS；P1={W,R,1}, P2={W,R,1,1}, P3={W,1,1,1}, dispatchDim[0]=R, bit22=0） |
| `tools/xmnpu_graph_compiler.py` | 类 ONNX JSON IR → `xmnpu_kgraph_run --plan` 文本 + numpy 参考 fnv64；OPS/TILE_OPS 完整列表见 `--find`（含 conv/elem/phase/dense/quant/gather/copy2d/exactconv 等；03:10 时的“5+14”已过时） |
| `tools/test_xmnpu_graph_tile.py` | 5 节点混合 dtype 图端到端真机测试（图编译器→plan→push→执行→fnv64 对拍） |
| `tools/xmnpu_loader.py` | libxnumd loader 静态复刻（ELF 分发、参数打包规则） |
| `tools/verify_kernels.py` | 真机逐字节验证脚本（`--no-build` 可复用二进制） |
| `tools/xmnpu_kgraph_test.py` | 多内核 mida Graph 测试（13/13） |
| `tools/kernel_abi.py` | 内核 ABI 辅助 |
| `src/xmnpu_elf_run.cpp` | 单 ELF 内核运行器（`--arg ptr/u32/u64/va/tma/raw`、`--dispatch/--block/--grid/--shared/--in-file/--out-file/--selftest`） |
| `src/xmnpu_kgraph_run.cpp` | 多内核图运行器（Kahn 拓扑/依赖保序；tile 节点 `arg=tma:NAME:FMT:GID[:WxR\|P1:P2:P3]`） |
| `src/xnnl_fg4_mix.cpp` + `src/test_xnnl_mix.py` | 自研 ELF 节点与 xnnl 节点同一 subgraph 混排（19/19） |
| `artifacts/kernels/` | 自建 ELF 样本（`asm_copyKernel.elf`、`asm_kernels.elf`、`asm_alu.elf` 等） |
| `artifacts/tile/` | 18 个 tile ELF（`elfs/`）、自测结果（`results/selftest.json`、`validate_ops.json`）、`README.md` |
| `artifacts/multiblock/` | 多 block 测试结果摘要（`results/multiblock_test.json`） |
| `artifacts/kgraph/` | 早期图测试 plan（`plans/`） |
| `artifacts/mix/` | xnnl 混排日志摘要（`logs/`） |
| `tools/xmnpu_conv_ops.py` / `xmnpu_conv_raw.cpp` | stock convSplitHW raw ABI（20 xparam、wdst/SDP 布局、模板生成；`--check-tpl` 17/17） |
| `tools/xmnpu_onnx_min.py` + `test_xmnpu_onnx_*.py` | ONNX 子集前端（Conv/QLinearConv/Gather/Slice/逐点 op；真机 19/19、12/12、9/9、8/8、8/8） |
| `tools/xmnpu_gather_raw.cpp` / `xmnpu_gather_dump.cpp` | stock gather raw ABI（K≤64，8 参）与抓取工具 |
| `tools/xmnpu_dense.py` / `xmnpu_kernels_dense.py` | 稠密 CVT 5 内核（f16/f32/s8/u8）+ `dense_*` 图节点（24/24） |
| `tools/xmnpu_quant_stock_ops.py` / `xmnpu_dense_quant_stock.py` | stock `Quant_*_Gen` 9 参 ABI 与 host 参考；`artifacts/quantraw/quant.elf` |
| `tools/xmnpu_fsr402_*.py` + `artifacts/fsr402_manifest/` | FSR4 4.0.2 14-pass manifest、10 gaps/staged_plan、stride2/CT2D 相位拆解与近似评估 |
| `artifacts/kernels/dense_cvt.elf` | 稠密 CVT ELF（7720 B，md5 `e18e34fc862648ead53fb3a1a266a747`） |
| `notes/` | 全部逆向/设计笔记（ELF、loader、ISA、VMEM/ALU、tile、多 block、图、混排、架构、状态） |

| `tools/xmnpu_kernels_dense.py` / `xmnpu_dense.py` / `test_xmnpu_dense_cvt.py` | 5 个 512-lane 稠密转换内核（f16→f32、s8/u8→f32、f16）+ `dense_*` 图节点；24/24 真机 PASS |
| `tools/xmnpu_kernels_elem.py` / `xmnpu_elem_ops.py` / `test_xmnpu_elem.py` | i8 逐点内核（relu/sub/add/affine/mul…）与独立 f32/f16 内核（打包 arg struct）；18/18 真机 PASS |
| `tools/xmnpu_kernels_phase.py` / `xmnpu_phase.py` / `test_xmnpu_phase.py` | 相位交错/解包/宽相位内核（37/37 PASS）；CT2D/exact 链的基础 |
| `tools/xmnpu_kernels_exactconv.py` / `xmnpu_exactconv_ops.py` / `test_xmnpu_exactconv.py` | 自研 exactconv（f16/f32/i8，p0/p3/p6/p9/p11/p13、CT2D；11 f16 规格含 fp8 p6、exactconv_fp8.elf）5/5+9 例真机 PASS |
| `tools/xmnpu_fsr402_{p0,p36,ct2d,body,exact_e2e,exact_ct2d,full,fast,scale,review,e2e_demo}.py` | FSR4 4.0.2 i8 全 14 pass 各段/全链/e2e（从 exact 到 fast 近似）；见各 `test_xmnpu_fsr402_*.py` |
| `tools/xmnpu_fp8_quant.py` / `xmnpu_kernels_fp8.py` / `xmnpu_fsr402_fp8_full.py` / `tools/fsr4/fsr4_ref_fp8.py` / `parse_hlsl_fp8.py` | FP8 E4M3FN 量化/解码内核与 fp8_no_scale 14-pass 严格链；`notes/xmnpu-fp8-model.md` |
| `tools/fsr4/e2e_demo.py` / `e2e_fast_demo.py` / `prepost_gl.py` / `prepost_glsl/` | 真实 GPU pre/post（Mali pre 0.2–0.5ms/post 0.2–0.4ms）+ NPU 链 e2e；PNG/JSON 产物 |
| `artifacts/xmnpu/{fsr402_full,fsr402_fast,fsr402_e2e,fsr402_e2e_fast,fp8,qa,fsr402_scale,...}` | 全链/fast/e2e/fp8/QA 的 JSON、日志、PNG（tmp 不入 SDK）；全量结果读 `results.json` 与 notes |

## 快速工具用法（host 侧；真机命令需 adb root + 设备锁，见各笔记）

以下命令在工作区根目录运行（系统 `python3` 无 numpy，统一 `tools/mlvenv/bin/python`；SDK 内单独使用按下方说明调整 `artifacts/` 前缀）。

```bash
# 生成 18 个 tile ELF（不依赖设备）
tools/mlvenv/bin/python tools/xmnpu_kernels_tile.py build --out artifacts/xmnpu/tile/elfs
# 反汇编/统计一个 .mida ELF
tools/mlvenv/bin/python tools/xmnpu_decode.py --list artifacts/xmnpu/kernels/asm_kernels.elf
# 图编译器：JSON IR → plan + expected（无需设备；另支持 --find/--emit-in-files/--emit-elf）
tools/mlvenv/bin/python tools/xmnpu_graph_compiler.py ir.json --plan p.plan --expected e.json --print-plan
# 全部本地 test_xmnpu_*（26 项，~35s；日志/结果 artifacts/xmnpu/qa/）
tools/mlvenv/bin/python artifacts/xmnpu/qa/run_local_tests.py
# 真机抽测 18 项（~2min，自动持 .devlock；只写 /data/local/tmp/fsr4_npu 与 /tmp）
bash artifacts/xmnpu/qa/run_device_smoke.sh
# 运行图（设备侧，脚本自动 push/持锁；设备目录 /data/local/tmp/fsr4_npu/xmnpu）
tools/mlvenv/bin/python tools/test_xmnpu_graph_tile.py --serial 192.168.233.158:5555
# tile / 多 block 真机自测
tools/mlvenv/bin/python tools/xmnpu_kernels_tile_test.py --serial 192.168.233.158:5555 --bench
tools/mlvenv/bin/python tools/xmnpu_multiblock_test.py --serial 192.168.233.158:5555 --bench --big
```

说明：脚本默认按工作区布局查找 `artifacts/...` 与 `../..`（相对路径）；在 SDK 内单独使用时把脚本里的
`artifacts/xmnpu/...` 路径改为 `sdk/xmnpu/artifacts/...` 或在工作区根目录调用。
真机运行约定：adb `192.168.233.158:5555`（root，`su -c`），所有 NPU 运行持 `/data/local/tmp/fsr4_npu/.devlock` 排他锁；
绝不动系统分区。设备时钟：NPU 440 MHz、GPU top 238.74 MHz。

## 真机验证摘要（fnv64 逐位 MATCH）

- **5 节点混合 dtype 图**（tile_add_f32→tile_mul_f32→tile_max_f32、tile_add_u8、tile_copy_f16，len=16384）：graph-launch 1.406 ms；
  y `2388f22cae212b83`、z `bd875969dcab2a43`、u `af5fa6c571f91d83`、v `41bb129b13ad5f83`。
- **64 KB 大图**（pattern 16384 元素，5 节点图）：graph-launch 1.087–1.474 ms；
  y `0a679c42d5850383`、z `47a707c0c2a14b83`、u `613bbeb8fe8d8383`、v `9914a9b8f3bd0383`。
- **多 block 吞吐**（3-buffer 稳态）：2 MB 1.18 ms；8 MB ~1.54–1.65 ms ≈ 15.3 GB/s（单次 2.45 ms）；16 MB 3.59 ms；launch ~1 ms。
- **tile 18/18 PASS**（512 lanes 逐元素）；**多 block 17/17 PASS**；**xnnl 混排 19/19 PASS**。

## 关键结论（详见 `notes/`）

- 分支 d44/d4c/d54 全为 PC 基址；d54 无条件；必须以 EXIT 结束。
- 二元向量 `602/600`：`low=(srcB<<12)|(mode<<8)|srcA`；f32/f16 ADD `b4=01`、MUL `00`、MIN `02`、MAX `03`；
  u8 SUB `602/1a`（mod 256）、u8 mul `602/0e`；f32 SUB 用 `602/14`+翻符号位或 `b4=01`+low bit22（0x400000）。
- RELU/CLAMP：`d20/01 sX=imm32` + `602/03`(MAX)/`602/02`(MIN)；RELU=max(x,0)、RELU6=min(max(x,0),6)。
- 一元：`702/b4=0a` ABS、`702/b4=05` NOT；VMEM `0x800` load / `0x820` store；`d02/06` 读参数流；`d20/01` MOVI imm32。
- TMA 描述符：64 B，word0=`fmt|3<<3|gid<<5|1<<26`，bit22=0；fmt 3=f32/2=f16/1=u8；共享内存窗口 0x20000；
  描述符槽 `0x800+s` / `0x20800+s`；多 block 必须 P3[1]=1、dispatchDim[0]=R。
- 自研 ELF 与 xnnl 节点可同 sub 混排（instantiate 前加节点；instantiate 后添加会静默不执行）。
- 未解：conv/dwconv、量化 CVT/ROUND、gather/scatter 未实现；d00 标量、600 f32 SUB 原生、f16 SUB、mode=2、
  602 b4=04–09/33/34、512 b3=0x13、slot≥6、W>512、f16/u8 NaN/Inf 未解/未测；runner 未接零拷贝（copyin 性能）。

## 2026-12-17 17:45 增补（kc-param-kernels / kc-isa3-quant / kc-cvt-full + CVT 图接入）

- 新增工具（已同步 `sdk/xmnpu/tools/`）：`xmnpu_kernels_param.py`（运行期标量，7/7 PASS：fmaF32、scaleF32U64、clampFmaF32 等）、`xmnpu_kernels_alu3.py`、`xmnpu_quant_ops.py`、`xmnpu_cvt_ops.py`、`xmnpu_kernels_cvt.py`（8 个 CVT 内核 → `artifacts/xmnpu/kernels/asm_cvt.elf`，7280 B md5 66be78d872b464f3ef6cbd03ed146855）。
- 新增笔记：`xmnpu-param-abi.md`、`xmnpu-isa-quant.md`、`xmnpu-cvt-f16.md`、`xmnpu-conv-feasibility.md`；`xmnpu-graph-compiler.md` 追加 param/quant/CVT。
- 图编译器 `OPS` 扩到 **24 个**（+ fma_f32/scale_f32/clamp_fma_f32、f32_to_s32/s32_to_f32/f32_to_u32/u32_to_f32、quant_u8/quant_i8/clamp_s32、cvt_f32_f16/f16_f32/f32_s32/s32_f32/f32_u32/u32_f32/s8_f32/u8_f32）；`TILE_OPS` 21 个。
- 真机验证：3 节点 param 图（fma/scale/clamp，1.058 ms）与解释器一致；6 节点 quant 图（1.068 ms）前 52B 逐字节一致；**10 节点 CVT/quant 图（1.135 ms）输出 y1..y8 前 64B 逐字节一致**（f32→f16→f32、f32→s32→f32、f32→u32→f32、quant_u8→u8→f32、quant_i8→s8→f32）。
- 语义更正：`754/0c`（f32→u32）真机为完整 u32 饱和（65536→0x10000、1e30→0xffffffff、负→0），非 16-bit 回绕；`756/0c` 为 RNE s32；`758/02` f16→f32；`744/0c` f32→f16 RNE（溢出→Inf，写低16位保留高16位）。
- 新发现的坑：(1) `recipe_clamp_f32` 的根因是向量 ALU/CVT 写 vreg 后到 VMEM store 之间需 ≥2 条同步间隔（`SY,NOP,SY` 或 `SY,SY`）；(2) 饱和常量用整数位型（`movi_v(1,0x7f)` / `movi_v(2,0xffffff80)`）而非 f32 位型；(3) 运行期标量只余 `s6/s7` 槽（硬件在首条指令前按 `.k_arg` word slot 预载 s0..s7，u64 占 2 槽；s6 默认被循环步长占用需转存）。
- 卷积评估结论（`notes/xmnpu-conv-feasibility.md`，静态）：stock `convSplitHW` 无向量 ALU，是 5×TMA 结构体 + 15×u32 标量的固定功能内核（20 参数、5×u64+15×u32、dsmem=128），权重/SDP 重排仍不透明；自研 tile 软件卷积缺 FMA/gather/im2col/跨 lane 归约且无 i8 widen 优势，仅作兜底研究（满利用率粗估 ~0.5–0.8 TMAC/s）。

## 2026-12-17 19:28 增补（kc-conv-raw：stock convSplitHW 接入图编译器 + ONNX Conv）

- 新工具（已同步 `sdk/xmnpu/tools/`）：`xmnpu_conv_ops.py`（20 参数 stock conv 打包/SDP/plan 生成，`--selftest-tpl` 17/17）、
  `xmnpu_conv_raw.cpp` + `conv_dump_shim.c` + `parse_conv_dump.py` + `conv_dump_to_tpl.py` + `conv_matrix.sh`
  （真机直调 stock convSplitHW，xnnl golden 逐位 EXACT；`notes/xmnpu-conv-raw.md`）、
  `test_xmnpu_conv_graph.py`（12/12 PASS：f16 8 例含链/混排，i8 4 例含 per-tensor/per-channel/OC32/链）、`test_xmnpu_onnx_conv.py`（4/4 PASS）。
- 图编译器：`xmnpu_graph_compiler.py` 支持 `conv=1` f16 节点（`H,W,C,KH,KW,OC,stride_pad,stride,dilation,group` + `w_hex`，
  自动打包 stock 权重 `[KH][KW][OC][C]` / `K'=KH*align32(KW*C)` 与 SDP，生成 5×va5+15×u32 plan）；
  `interpret` 的 conv 参考实现通过独立 NumPy 参考验证。
- ONNX 前端：`xmnpu_onnx_min.py` 新增 f16 Conv（1x1/3x3，pads/strides/dilations/group=1，bias 自动扩 `tile_add_f16`）、
  f16 Add/Sub/Mul/Min/Max/Relu/Identity；`--emit-in-files` 导出全部 hex buffer。真机三方比对（NumPy NCHW /
  host interpret / 设备）4/4 bit-exact：conv_k3_p1、conv_bias_relu、conv_chain_relu_conv（Conv→Relu→Conv）、conv_1x1_add_const。
- 重要坑：f16 stock conv 输入通道 **C 需为 16 的倍数**（C=8、OC=16 时第二层输出通道错位）；f16 权重线性内存布局确认为
  `[KH][KW][OC][IC]`；`in_hex` 按 ONNX NCHW 输入，中间张量用 meta `[N,H,W,C]`。
- 设备目录 `/data/local/tmp/fsr4_npu/xmnpu/onnxconv/`；持有 `.devlock` 锁运行。

## 2026-12-17 19:45 增补（ONNX QLinearConv 接入 + i8 OC 约束）

- ONNX 前端新增 `QLinearConv`（int8 对称量化，x_zp=w_zp=y_zp=0）：支持 w_scale 标量（per-tensor）与
  `w_scale[OC]` 向量（per-channel，OC≤32，192B SDP），xs=x_scale*w_scale、cs=1/y_scale、权重 `[OC,C,KH,KW]`→NHWC、
  输入 NCHW int8→NHWC；不支持 bias/非对称 zp/stride·dilation≠1/group≠1/非对称 pad。
- 真机测试 `tools/test_xmnpu_onnx_qconv.py` **4/4 PASS**（qconv_pt OC16 3x3、qconv_pc OC8 per-channel、
  qconv_oc32_pc OC32 per-channel、qconv_chain 两层）。`test_xmnpu_conv_graph.py` 回归 12/12 PASS，`test_xmnpu_onnx_conv.py` 4/4 PASS。
- **i8 卷积 OC 约束（实测）**：stock `convSplitHW` i8 路径要求 **OC=8 或 OC%16==0**；
  OC=4/6/12/18/20/24/40/56/72 FAIL，OC=8/16/32/48/64 PASS（per-tensor 与 per-channel 同规则）。
  前端/图编译器/interpret 已加拒绝检查；根因（kernel OC 分块或 wdst padding）待用 xnnl golden 探明。
- 运行：`tools/mlvenv/bin/python tools/test_xmnpu_onnx_qconv.py [--local-only] [--only NAME]`。
- 笔记：`notes/xmnpu-conv-raw.md` §OC 约束、`notes/xmnpu-onnx-frontend.md` §7。

## 2026-12-17 21:46 增补（f16 布局更正、group/depthwise、i8 C 约束、图编译器 conv 基准）

- **f16 权重布局更正**：stock `convSplitHW` 按 16 通道块 `[C/16][KH][KW][OC][16]` 读取 f16 权重
  （逻辑 `w[oc][kh][kw][ic]`；C=16 等价于 `[KH][KW][OC][C]`，C≥32 时不 transpose 会错位）。
  已修 `xmnpu_graph_compiler._conv_pack_weights` 与 ONNX 前端；C=32/48/64 真机 PASS。
  约束：f16 要求 `C%16==0` 且（`OC%16==0` 或 `OC∈{1,2,4,8}`）；非方核拒绝。
- **group/depthwise Conv**：ONNX 前端 `conv_weight_group` 将 group>1 权重块对角展开为
  C_out×C_in 稠密权重 + 输出通道分组重排；真机 `test_xmnpu_onnx_groupconv.py` **8/8 PASS**
  （group=2/4、depthwise C=16/32、3x3/1x1、bias）。
- **i8 QLinearConv C/核约束**：除 OC=8 或 OC%16==0 外，3x3 时要求 `C∈{16,32}` 或
  `C=8 且 OC%16==0`（C=4/12/20/24/40/48/64 FAIL；C=8+OC=8 FAIL）；1x1 任意 C 通过
  （4/8/24/48/64/128）；5x5 C=8 OC16 PASS；非方核拒绝。校验统一在
  `xmnpu_graph_compiler._conv_shape_check`（被 ONNX 前端/编译器/interpret 调用）。
- 真机回归（21:41–21:42）：`test_xmnpu_onnx_conv.py` **9/9**（+conv_3x3_c64_oc16）、
  `test_xmnpu_onnx_qconv.py` **5/5**（+qconv_1x1_c24）、`test_xmnpu_onnx_groupconv.py` 8/8、
  `test_xmnpu_conv_graph.py` 12/12。
- **图编译器 conv 基准**（`xmnpu_kgraph_run --iters 30` 设备真机 avg，f16 3x3 pad1，5 次取整）：
  单层 64×64 C16→16 = **0.933 ms**；128×128 = **1.147 ms**；256×256 = **1.749 ms**；
  两层链 64×64 = **1.051 ms**。
- 笔记：`notes/xmnpu-conv-raw.md` §7.8/§图编译器集成、`notes/xmnpu-onnx-frontend.md` §6/§7、`notes/xmnpu-toolchain-status.md`。

## 2026-12-17 21:50 增补（dwConvGeneral raw ABI 与真机直调）

- 新增 `tools/xmnpu_dwconv_raw.py` 与 `notes/xmnpu-dwconv-raw.md`：dwConvGeneral 19 参（4×u64+15×u32）ABI 探明，真机 raw kernel node 直接调用成功（f32，16×16 C16 3x3 pad1 与 NumPy maxdiff 7.2e-7）。
- 向量限制：dispatch=(b0,b1,b2) 写像素 b0*32+b1，y>0 行驱动尚未解出；f16 无 `0x600` 运算路径不可行；dwConvOptiK1x1C128/C256/Stride2 29 参（含 4×64B TMA 描述符）raw f32 不写 out，TMA-LS 结构未通。
- 新 ISA 发现：`VMEM.LD/ST b4=00` 且 b1=09 时为 vreg 对 64 位地址的 gather/scatter（v5:v6 等），b1=08 为标量 sreg 地址；OP40/44/51 语义待续。
- 后续方向（笔记 §7）：反汇编 d00 系统寄存器 0x0140..0x0220、host 按 y 预偏移、blockIdx.z/thread 维、TMA-LS 64B 结构。

## 2026-12-17 21:55 增补（i8 group QLinearConv 真机验证）

- `test_xmnpu_onnx_qconv.py` 扩到 **10/10 PASS**：新增 5 例 i8 group（group=2 C16/OC16；group=2 C32/OC16；group=4 C32/OC32；depthwise group=C=16 per-channel；group=2 1x1 C24/OC16），真机 bit-exact。
- 块对角展开后按稠密 C 走 `_conv_shape_check`；FSR4 p7/p8 的 C=64/OC=32/group=4 无法稠密展开，需拆 4×(C16→OC8)+Slice/Concat。
- FSR4 4.0.2 移植差距评估：`notes/xmnpu-fsr402-port.md`（stock conv 覆盖 1x1/3x3 i8；剩余缺口 stride2 conv、ConvTranspose2x2、C=64 partial conv 拆分、i8 residual/Concat）。

## 2026-12-17 22:10 增补（stock Gather raw ABI 解锁）

- 新笔记 `notes/xmnpu-gather-raw.md`：stock `gather*TmaSt` 节点 11 参数/几何完整 ABI（outer=prod(dims[:axis])、inner=prod(dims[axis+1:])，dispatch/grid={1,1,outer}，thdblk={32,K,1}，p0=64B TMA 输出描述符，fmt i8/u8=1、f16=2）。
- `xmnpu_elf_run` 直调 `elf30_gatherFloat.elf::gatherInt8TmaSt` 真机两用例逐字节一致：`[8,32]` axis0 K5（160B md5 `e7862b1da5d8833cfbe16a6a60a97b53`）、axis1 K5 outer=8（40B md5 `b45cc4925d716c809a5fb93221e7cc36`）。
- 解锁 Slice/Concat/stride2 子采样/conv 4 相位抽取的数据搬移：待接入图编译器 Gather op、ONNX 前端与抓 `scatternd*` ABI。

## 2026-12-17 22:17 增补（Gather 接入图编译器，真机 8/8 PASS）

- `xmnpu_graph_compiler.py` 新增 `gather` op（stock `elf30_gatherFloat.elf::gatherInt8TmaSt/gatherUint8TmaSt/gatherHalfTmaSt`；IR 支持 `dims`+`axis`+`K`+`idx_hex`，或 `outer/D/inner/K`；interpret 同步）。
- `tools/test_xmnpu_gather_graph.py` 真机 8/8 PASS：i8 axis0/axis1、f16 rank3、u8 rank3、i8 Concat 交错、i8 stride2 行抽样、i8 channel Slice C=16、`tile_add_f16 → gather` 2 节点链；详见 `notes/xmnpu-gather-raw.md` §5。

## 2026-12-17 22:28 增补（ONNX 前端 Gather，真机 12/12 PASS）

- `xmnpu_onnx_min.py` 新增 ONNX `Gather`：data dtype 仅 f16/i8；indices 为 1-D 常量 int32/int64 初始值（越界/负值拒绝）；axis 默认 0、支持负轴；NHWC 生产者（Conv/QLinearConv `meta.nhwc=True`）按 ONNX NCHW 轴→物理 NHWC 轴 `{0:0,1:3,2:1,3:2}` 映射，runtime NCHW 输入（`nhwc=False`）轴不变；输出 `meta={dt,n,dims:odims(物理序),nhwc,buf}`；`__init__` 对 dtype 6/7 同时保留 `vals` 与 `val`。
- `tools/test_xmnpu_onnx_gather.py` 真机 12/12 PASS：7 例 runtime NCHW 输入（f16/i8，axis1/2/3、K=1/16、int32/int64 索引）+ 4 例 `Conv(f16 3x3 pad1 16→16)→Gather`（axis1/2/3、全通道）+ 1 例 `Conv(C=32 3x3)→Gather(0..15)→Conv(1x1 C=16)` 链，host interpret==独立 numpy 参考且设备输出逐字节一致。
- 现状：`Conv→Gather` 可产出 NHWC f16 连续张量供后续 Conv（C=16）；u8 data、动态 indices、Slice/Concat/Reshape/Transpose 前端尚未接入；输出交错仍需 scatter/自研写回。详见 `notes/xmnpu-gather-raw.md` §6、`notes/xmnpu-onnx-frontend.md` §8。


## 2026-12-17 22:46 增补（ONNX 前端 Slice，真机 8/8 PASS）

- `tools/xmnpu_onnx_min.py` 新增 ONNX `Slice`（f16/i8 data；starts/ends/axes/steps 为 1-D 常量 int32/int64 初始化器；支持负轴/负步长/多轴；NHWC-flagged rank-4 张量按 NCHW 轴→物理 NHWC 映射）。实现为逐轴 `gather` 图原语节点链，恒等切片退化为 `copy`。
- 测试 `tools/test_xmnpu_onnx_slice.py`：host 8/8、真机 8/8 PASS（通道/空间 step/int32/i8 反向/多轴/Conv→Slice→Conv 链/恒等）。
- 说明见 `notes/xmnpu-onnx-frontend.md` §9。

## 2026-12-17 23:30 增补（FSR4 4.0.2 stride2/CT2D 相位拆解与 stock 能力结论）

- 新笔记 `notes/xmnpu-stride2-ct2d-design.md` + `tools/xmnpu_fsr402_{stride2,p0_probe,ct2d_interleave_probe}.py`。
- 离线拆解验证（npz 64×40）：p0 4×1x1 f32 相位和+量化 == pass00（0/10240）；p3/p6 int32 相位和 == 整卷积（0/5120、0/2560）；p9/p11/p13 交错 == transpose int32/bit-exact（0/5120、0/10240、0/20480）。
- 能力结论：stock convSplitHW 无 stride/dilation/group/非方核字段；TMA 64B 无任意 stride → 不能 stride2/im2col/交错写回；唯一任意索引原语是 stock gather（真机 K≤64 可用，K=128 rc=8；处理全分辨率 CT2D W2=240/480/960 需自研/分块）。
- CT2D 方案：单 conv OC=4*cout + 单 gather 交错（W2≤32 时），64×40 的 p9/p11/p13 真机 exact；全分辨率需自研写回。
- p0 端到端真机：7 gather + 4 f16 1x1 conv + tile_add + host quant → 129/10240 mismatch maxerr=1（离线 f16 仿真一致）；bit-exact 需自研 f32 累加内核；p3/p6 精确 int32 与 p9/p11 skip/分组量化依赖 kc-asm 稠密 cvt/quant 或融合内核（依赖已在 notes 标注）。

## 2026-12-18 00:27 增补（MVS 探针：SDP 全解、gather K 上限、MVS bench）

- 新笔记 `notes/xmnpu-mvs-probe.md` + `tools/xmnpu_fsr402_{sdp_probe,gather_kprobe,mvs_probe}.py`；`notes/xmnpu-stride2-ct2d-design.md` §9 更新。
- **SDP（s4）字段级**：头 64B `[xs,xb,ewS,ewB,actS,cs,cb,0×9]`；per-OC 数组 32 通道 chunk/槽宽 32 float；公式 `d=acc*xs+xb; q=d*cs+cb; y=clamp(RNE(q),-128,127)`；p17/p18∈1..8 选择标量/数组组合；header[2..4] 无效（无 act/residual）；仅 i8→i8 生效，f16 忽略 SDP、混合 dtype 不支持；s4 TMA box ≤256 floats。
- **gather K 硬上限 64**（K=65/66/96/128 FAIL）；全分辨率 CT2D 需按 W2 分 32 像素块多次 gather（1920 宽末块真机 exact）；TMA 无零 stride 广播；MVS 自研 conv 吞吐粗估 5–30ms（TMA 持续 ~10–11 GB/s，512-lane block ~0.21–0.23µs）。
- p0 近似误差 129/10240 maxerr=1 LSB 来自 f16 相位输出舍入；bit-exact 需自研 f32 累加。

## 2026-12-18 00:48 增补（SDP 完整布局/模式接入 + QLinearConv 扩展，真机 19/19 PASS）

- `tools/xmnpu_conv_ops.py`：`sdp_plan/make_sdp` 通用 SDP（64B 头 + 32-chunk × 32-float 槽、
  `off=16+(g*n_active+a)*32`、p17/p18 1..8 模式、s4 box ≤256 floats 超限 ValueError）；
  旧 per-tensor/per-channel OC≤32 字节保持兼容；`--check-tpl` 17/17。
- `tools/xmnpu_graph_compiler.py`：conv 节点支持 `xs,xb,cs,cb,p17,p18`，自动 sdp_plan/上限校验，
  `_conv_ref` 语义 `d=acc*xs+xb; q=d*cs+cb; clamp(RNE(q),-128,127)`。
- `tools/xmnpu_onnx_min.py`：QLinearConv 解除 per-channel OC>32 限制，支持 int32 bias input[8]
  折叠（`xs=x_scale*w_scale, xb=bias, cs=1/y_scale, cb=0`；注意 SDP 里 xb 在真实域）。
- `tools/test_xmnpu_onnx_qconv.py` 真机 **19/19 PASS**：OC64/128/224 per-channel、bias p17=5/6/7/8、
  group2+bias；`test_xmnpu_onnx_conv.py` 9/9、`conv_graph` 12/12、`groupconv` 8/8 回归通过；
  SDP 上限测试：OC96 p17=8 n=208 编译通过、OC128 p17=8 n=272 明确报错。
- 限制：p17=7 单数组 OC≤224；p17=8 双数组 OC≤96；更大 per-channel+bias 需拆 conv；
  f16 SDP 忽略、i8↔f16 混合不支持。详见 `notes/xmnpu-conv-raw.md` 文末 task-4 节。

## 2026-12-18 01:40 增补（FSR4 4.0.2 近似路线离线量化 + pass manifest）

- `tools/xmnpu_fsr402_manifest.py`（14 pass 全清单 → `artifacts/fsr402_manifest/fsr402_manifest.json`，含 gaps/staged_plan，权重校验通过，对 fsr4_ref 64x40 与 320x240 全 14 pass bit-exact）；`tools/xmnpu_fsr402_approx.py`（离线近似评估 → `artifacts/fsr402_approx/approx_results.json`）；笔记 `notes/xmnpu-fsr402-approx.md`。
- 误差结论（stock f16 相位 conv + f16/f32 求和 + RNE 量化近似 vs exact）：孤立 pass primary i8 1.2–1.7% 值不同（max 1 LSB，p0 1.25%/1.42%、p3 1.74%/1.67%、p6 1.21%/1.43%、p9 0.61%/0.55%、p11 0.47%/0.47%）；p0 近似主导；整链 final PSNR≈47.6/49.5 dB、99% 值不同、maxabs 1.28/1.68（f32 求和理想模型可达 61–122 dB，但需精确 f32/int32 内核）。错误路线（每相位先 i8 量化再求和）42–44% mismatch、max 21 LSB，不可用。→ 要 bit-exact/高质量需自研精确内核；stock 路线仅适合可接受 ~48–49 dB 的演示。
- 10 gaps：dense cvt i8↔f16、dense quant f16→i8、f16 epilogue、i8 relu/clamp、residual add epilogue、grouped partial conv concat、grouped output quant、stride2 exact、ct2d int32 interleave、interleave gather。

## 2026-12-18 03:05 增补（Round 7：稠密 CVT 内核 + stock Quant 图节点）

- **稠密 CVT（kc-asm）**：`tools/xmnpu_kernels_dense.py` 5 个 512-lane tile 内核
  （f16→f32、s8/u8→f32、s8/u8→f16）→ `artifacts/xmnpu/kernels/dense_cvt.elf`（7720 B，
  md5 `e18e34fc862648ead53fb3a1a266a747`）；`tools/xmnpu_dense.py`（`DENSE_CVT_OPS` + `dense_ref`）。
  结论：TMA 不按 fmt 自动 widen/narrow；lane 排布由窗口 dtype 码决定；convert 用等宽窗口 +
  `758` 系 CVT + `602/14`/`602/33` 按输出宽度重算偏移，store 前必须专用 `SYNC_TMA`/`SYNC7`/`SYNC3`。
  `f32→s8` 算术链真机 512/512 对，但 1B dense store 仍稀疏 → 该场景走 stock quant。详见 `notes/xmnpu-dense-cvt.md`。
- **stock Quant_*_Gen（kc-conv）**：抓 `Quant_In__half_Scale__half_Outint8_t_Gen` 等 16 个内核 →
  `artifacts/xmnpu/quantraw/quant.elf`、`tools/xmnpu_quant_stock_ops.py`；图编译器新增 8 个
  `stock_quant_<in>_<out>` 节点（`kind=length`，9 参，P1={W,R,1} P2={W,R,1,1} P3={W,1,1,1}，
  rpb=min(R,8)、block=32、dispatch=ceil(R/rpb)、shared=0x20000、interleave=1、traversal=2；
  自动生成 `y__scale`/`y__zp` hex 缓冲）。`tools/test_xmnpu_quant_stock.py`（49 例）与
  `tools/test_xmnpu_dense_cvt.py` 真机 **24/24 PASS**；回归 conv_graph 12/12、gather_graph 8/8、
  onnx_gather 12/12、onnx_qconv 19/19、onnx_conv 9/9、groupconv 8/8 全 PASS。详见 `notes/xmnpu-quantraw.md`。
- 限制：stock_quant 节点 W≤1024 且 `W*R == len`（无 padding）；f16 输入勿含 ±inf（设备饱和 ↔ numpy int64 cast 差）。
- **FSR4 4.0.2 进度**：`notes/xmnpu-fsr402-approx.md` + `tools/xmnpu_fsr402_manifest.py`（10 gaps / staged_plan
  stage0–4，stage1 = pass0 最小端到端）；task-7（kc-conv：p0 e2e 全设备图）与 task-8（kc-asm：自研
  deinterleave/interleave 相位内核，解 W>64/full-width 与 CT2D 写回）进行中。

## 2026-12-18 03:08 增补（stock dense quant 内核 ABI + 49 用例真机 PASS）

- 新笔记 `notes/xmnpu-quantraw.md`，代码 `tools/xmnpu_quant_stock_ops.py`（实现）、`tools/xmnpu_dense_quant_stock.py`（兼容入口）、`tools/test_xmnpu_quant_stock.py`（49 用例真机自测），数据 `artifacts/quantraw/{quant.elf,plan_64x40.xkg,out_64x40_i8.bin,results.json}`；探针源码 `src/xnnl_quant_probe.cpp`。
- `quant.elf` = elf43 `quant_kernel.mida`（sha256 `7277158824abe5f1d9ebdf4fa25d6402e0fffc54156ef2425edd95c59707f9ac`），16 个 `Quant_In{f16,f32}_Scale{f16,f32}_Out{i8,u8,i16,u16}_Gen`。9 参：p0/p1 为 64B inline TMA struct（xparam type=1, size=64；out gid2 fmt1/2、in gid1 fmt2/3），p2=0，p3=rpb，p4=W，p5=0，p6=R，p7 scale VA，p8 zp VA。
- 几何：`block=32` 必需、`rpb=min(R,8)`、`dispatch=ceil(R/rpb)`；`shared=0x20000`；TMA P1={W,R,1}、P2={W,R,1,1}、P3={W,1,1,1}、TMA word0 bit22 必须 0。
- 公式（真机验证）：f16/f32 标量 scale 先按 scale_dtype 缩窄→转 f32→`inv=1/scale`→`v=float32(x)*inv`→RNE (`np.rint`)→`+zp`→clamp 输出 dtype。仅 per-tensor（取标量首元素）；per-channel 需拆分调用。
- 真机 49/49 PASS（W=64/R=40、128×72、320×240、960×540、W=8192/R=1、W=1/R=8192、全 16 dtype 组合×2 组 scale/zp、RNE tie、饱和；有限值输入）。耗时 ~1.0–1.6 ms/次（含 launch）。
- 无 stock i8→f16/f32 稠密内核（elf43/elf04 仅 fp 输入→int 输出；elf23 DequantQuant 输出 int16 且输入 fp）；i8→f16 需 identity `convSplitHW`、自研 tile 或 kc-asm dense cvt。
- kc-asm 已将 `stock_quant_{f16,f32}_{i8,u8,i16,u16}` 接入工作区图编译器（`STOCK_QUANT_OPS`；workspace graph_compiler/onnx 文件不在本次 sdk 同步内），`tools/test_xmnpu_dense_cvt.py` 真机 24/24 PASS。

## 2026-12-18 03:47 增补（Round 7：FSR4 pass0 全设备 e2e + elem 仿射/激活内核）

- **FSR4 pass0 全设备 e2e（kc-conv，task-7）**：`tools/xmnpu_fsr402_p0_e2e.py` + `tools/test_xmnpu_fsr402_p0.py`
  （`--verify --shape both`，flock `.devlock` + su -c）。图：pad gather 7→16 → 2 row gather (+1) → 4 col gather
  → 4×stock convSplitHW f16 1x1 pad0 C=16 OC=16 → tile_add_f16 树 → epilogue 两条路线：
  f16epi（tile_add_f16 bias → stock_quant_f16_i8）与 primary（dense_f16_f32 → tile_add_f32 bias → stock_quant_f32_i8），
  scale=0.012475206516683102 zp=0，bias 全在图内。真机结果：64x40（1 块，19 节点，DeviceSync 4.335ms）
  y32 vs exact 129/10240=1.260% max1、y16 vs exact 1.523%（primary 预测 1.25%/1.42%）；320x240（6×40 行块，
  114 节点，71.010ms）y32 vs exact 4344/307200=1.414% max1、y16 vs exact 1.567%。**新定位两条 stock 静默损坏**：
  (1) stock gather dispatchDim z=outer，outer>65535 静默截断（须按 outer≤60000 行分块）；
  (2) stock convSplitHW f16 1x1 当且仅当 `p5+p6>=0x80000`（512 KiB）静默损坏（p5=Hp*C*align16(Wp)*Bpp,
  p6=OH*align512(OW*OC*Bpp)），须行分块使其严格小于（320x240→6×40 行）。详见 `notes/xmnpu-fsr402-p0-e2e.md`、
  `artifacts/fsr402_p0e2e/`。
- **i8 仿射/激活/残差/重定量（kc-elem，task-9）**：`tools/xmnpu_kernels_elem.py` 自研 512-lane dense f32
  `ElemAffineF32Kernel_<hex>`/`ElemMulF32Kernel_<hex>`（y=min(max((a*ka+b*kb)+bias,lo),hi)，无 FMA），
  `artifacts/kernels/elem.elf`（5 canonical 内核 8968 B，md5 `1b531a9c262023c8ed7d2da08d7ee6b0`）；
  `tools/xmnpu_elem_ops.py`（独立 IR/plan 组装 + CPU interpret，不改图编译器）+ `tools/test_xmnpu_elem.py`
  真机 **18/18 bit-exact PASS**（f32 内核 5、i8 ReLU/requant/残差加+bias/zp 9、per-channel 两半 4）。
  图组合：i8 a,b → dense_s8_f32 → elem_affine_f32(ka=sa,kb=sb,bias=0,lo=0,hi=inf) → stock_quant_f32_i8(scale=1,zp=0)
  = clip(RNE(a*sa+b*sb),-128,127) 逐位一致；per-channel 方案 = per-OC/两半 scale 折入 f32 向量 mvec（elem_mul_f32
  y*mvec）+ stock_quant scale=1（C=16/32/64 已真机）。限制：常量编译期烘焙（每组合一个内核条目）；无 1B store。
  详见 `notes/xmnpu-elem-kernels.md`。
- 当前进行中：kc-asm task-8（deinterleave/interleave 相位 tile 内核 + 图编译器接入）；kc-conv task-10（p3/p6
  特殊 pass e2e）；kc-elem task-11（elem 节点接入 xmnpu_graph_compiler.py）。

## 2026-12-18 08:44 增补（设备 root 恢复：elem/phase/CT2D/p3p6 真机通过，精确相位卷积 exactconv 离线交付）

- 设备 08:26 恢复唤醒与 KernelSU root（adb 192.168.233.158:5555，`su -c id` = uid=0 ksu）；真机测试统一持
  `/data/local/tmp/fsr4_npu/.devlock` flock 串行。
- **elem 真机**（kc-elem，task-11）：`test_xmnpu_elem.py --verify` 18/18 PASS（union elem.elf 12 内核 20336 B，
  md5 `645b4d3d53ba104e3094721d601ada34`）；`test_xmnpu_elem_graph.py --verify` 7/7 PASS（canonical elem.elf
  8968 B，md5 `1b531a9c262023c8ed7d2da08d7ee6b0`）。见 `notes/xmnpu-elem-kernels.md` §7。
- **phase 内核**（kc-asm，task-8）：真机首测 `deint_4x64x16` 失败根因 = body 内多次 `602/33` 重生成 ramp 仅首次生效
  （后续不重写 v0），修复为开头一次 `602/33` + `602/31` 自复制保存 v12 后再模式化生成；修复后该例 PASS（8192 B），
  全量 37 例真机验证进行中。见 `notes/xmnpu-phase-kernels.md`。
- **p3/p6 真机**（kc-conv，task-10）：`test_xmnpu_fsr402_p36.py --verify --shape both` 4 case rc=0；device vs
  local/primary/exact 均 max 1 LSB：64x40 p3 0.078%/87(1.70%)、p6 0.039%/32(1.25%)；320x240 p3 0.093%/1.667%、
  p6 0.066%/1.432%；结果 `artifacts/xmnpu/fsr402_p36e2e/results.json`。见 `notes/xmnpu-fsr402-p36-e2e.md` §6。
- **CT2D p9/p11/p13 真机**（kc-conv，task-12）：先 gather 切 body 列（K=Wc≤32）→ 块内 dense_s8_f16 → 块内 conv
  → 单 gather 交错，解 p5+p6 超限与 co 差分；修 ELFS 需带 `demo_add_f16_mul.elf`/`demo_add_f16_add.elf`。结果：
  64x40 p9 vs host 1/5120 (0.02%)、p11 1/10240 (0.01%)；320x240 p9 29/153600 (0.019%)、p11 68/307200 (0.022%)；
  p13 vs host 1.21–1.34%（≤2 ULP），vs primary 7.6–9.0%。见 `notes/xmnpu-fsr402-ct2d-e2e.md` §6/§7。
- **精确相位卷积内核 exactconv**（kc-asm，task-14，离线）：`tools/xmnpu_exactconv_ops.py` /
  `tools/xmnpu_kernels_exactconv.py` / `tools/test_xmnpu_exactconv.py` / `notes/xmnpu-exact-conv.md` /
  `artifacts/xmnpu/kernels/exactconv.elf`（44080 B，md5 `fe035d2cca3c4529c2c354b78d89751e`）；6 内核
  p0/p3/p6a/p6b/min/p0_f16out，指令级仿真 57 组合 0 mismatch、真实 pass 64x40/320x240 p0/p3/p6 与 f32sum
  0 mismatch；真机验证待执行（notes §7 首测 min P1 再 p0/p3/p6）。task-15 进行中：exactconv 接入图编译器 +
  p0/p3/p6 精确路线离线 e2e。
- 新增任务：task-13（kc-elem，body ops 离线）、task-15（kc-asm，exact e2e）、task-16（kc-conv，dense_f32_f16 +
  p13 精度收敛 + conv p5+p6 编译 guard）。

## 2026-12-18 09:33 增补（真 exact 路线：p0/p3/p6 真机 12/12；p13 收敛；full-chain 集成启动）

- **task-15 真 exact p0/p3/p6**（kc-asm）：exactconv i8/f16 权重模式 + 严格 epilogue 顺序，重建
  `artifacts/xmnpu/kernels/exactconv.elf`（40496 B，md5 `f6595503b719600d4713179bad27e61b`）。
  `tools/xmnpu_fsr402_exact_e2e.py` / `test_xmnpu_fsr402_exact_e2e.py` 离线 12/12、真机
  `--verify --shape both --extra-seed` 12/12 **全 0 mismatch**（64x40/320x240 p0/p3/p6 vs fsr4_ref 真 exact）。
  图编译器新增 `exactconv` 节点（`EXACT_OPS`/`_exact_spec`），坑：`EO.tma_arg_strings` 的 A/B/C 名需替换为
  实际 buffer 名（否则 4KB 垃圾窗 → StreamSync=14）。见 `notes/xmnpu-fsr402-exact-e2e.md`、`notes/xmnpu-exact-conv.md`。
  限制：p0 320x240 与 p3/p6 输入相位打包仍 host；每 pass 独立 e2e。
- **task-16 dense_f32_f16 + p13 收敛**（kc-conv）：`xmnpu_kernels_dense.py` 新增
  `DenseF32ToF16Kernel`（f32→744/0c RNE→f16），修正 602/33 语义（v0 按 dtype code 左移），
  `dense_cvt.elf` 9200 B md5 `4856593d0e149a38ab519310b348a76a`，`test_xmnpu_dense_cvt.py --verify` **30/30 PASS**。
  p13 epilogue 改 7 节点（conv→gather 交错→dense_f16_f32→elem_affine(cnb_scale)→dense_f32_f16→tile_add_f16(bias)）：
  离线 graph vs primary 0 mismatch；真机 p13 vs primary 64x40 1.35%、320x240 1.22%（≤2 f16 ULP，残差来自
  stock f16 相位 conv 1-ULP）。离线/真机 p9/p11 仍 ~0.01–0.02% 1-LSB。见 `notes/xmnpu-fsr402-ct2d-e2e.md` §9。
- **conv memory guard**：`xmnpu_graph_compiler.py` 新增 `_conv_mem_check`（f16 p5+p6 ≥ 0x80000 报错提示分块），
  `evaluate_shape` 自动列分块（max_col=32）；`test_xmnpu_conv_guard.py` 9/9。
- **任务**：task-17（kc-fsr402-exact-ct2d p9/p11/p13 真 exact，kc-asm）、task-18（kc-body-device 8 body pass 真机，
  kc-elem；64x40 全 PASS，320x240 p7/p8 ~14% mismatch 排查中）、task-19（kc-fsr402-exact-full 全 14-pass 真 exact 链
  + 设备侧相位打包，kc-conv）。参考 `tools/xmnpu_fsr402_body_e2e.py`、`notes/xmnpu-fsr402-body-e2e.md`。

## 2026-12-18 09:48 增补（body 8 pass 真机 16/16 bit-exact；320x240 根因修复）

- **task-18 真机全通过**（kc-elem）：8 exact body pass 在 64x40 与 320x240 均 device vs fsr4_ref/golden/host **0 mismatch**：
  - 64x40：p01 3.45ms/103 节点、p02 3.51/103、p04 3.86/137、p05 3.97/137、p07 5.83/241、p08 5.98/241、p10 3.81/137、p12 3.58/103。
  - 320x240：p01/p02/p12 36.4–39.7ms/440 节点（4×30 行块，每块 76800B）；p04/p05/p10 24.3–25.4/274 节点（2×30 行块）；p07/p08 15.8/299 节点（单图，l1 split 后 241→299）。
  - 320x240 根因：① stock convSplitHW f16 在 W%16==8 且 W>8 且 OC>64 时输出损坏（探针 W=40 OC=80..128 等；OC≤64/W=8/W%16==0 正常）→ FNB L1 expand `l1_split` 沿 OC 拆 ≤64 块，L2 直消费；② conv p5+p6≥0x80000 → CNB/FNB 行分块（手工 halo 零填充 + pad=0 + 残差中心行）。详见 `notes/xmnpu-fsr402-body-e2e.md` §7、`notes/xmnpu-fsr402-approx.md` §12。
  - 工具：`tools/xmnpu_fsr402_body_e2e.py --verify --shape {64x40,320x240,both} --iters N`（push runner+ELF、flock、逐块 out-file 比对）；`test_xmnpu_fsr402_body.py` 增 320x240 分块本地测试。
- 新增任务（lead）：task-20（kc-fsr402-verify：独立复核全链 + 480x360 离线扩展性/性能外推，kc-elem）。

## 2026-12-18 10:19 增补（task-17：p9/p11/p13 真 exact CT2D 离线 18/18、真机 9/9）

- **task-17 真 exact CT2D**（kc-asm）：`tools/xmnpu_fsr402_exact_ct2d.py`（图构造/本地 interpret/真机 `--verify`）、
  `tools/test_xmnpu_fsr402_exact_ct2d.py`（`--local-only` / `--verify`）、`notes/xmnpu-fsr402-exact-ct2d.md`；
  新 ELF `artifacts/xmnpu/kernels/exact_ct2d.elf`（15448 B，md5 `c0445ca9d530731596819339b962a742`，含
  `ExactConv_s8_ws8_p1_c64_o128_f32Kernel`(p9)/`_c32_o64_`(p11)/`_c16_o32_`(p13) 三个 exact 内核）。
- 路线：`q_fnb`/`q3` → exactconv phases=1 in=s8 w=s8 out=f32 OC=4*Cout（原始 i8 权重 f32 整数精确累加）→
  gather f32 2x2 相位交错 → p9/p11 `elem_affine(acc*ct_scale+b3)` → skip(dense_s8_f32→*skip_scale→独立加) →
  `elem_mul_f32(inv[oc])`（两半 s0/s1 乘法）→ `stock_quant_f32_i8(scale=1,zp=0)`；p13
  `elem_affine(*ct_scale)` → `dense_f32_f16` → `tile_add_f16(bias)`。`ct_scale=f32(base_scale*f32(ws))`。
- 验证：离线 18/18 PASS（64x40/320x240 seed0/seed1 p9/p11/p13 全 0 mismatch；chunked-cols 同 0）；真机 9/9 PASS
  （64x40 seed0 fnv64 p9 `70b674084841d969`、p11 `3f821134a9c1a9c4`、p13 `c2e8670c422a5b89`；320x240 seed0
  p9 `26c2a922ac9161fe`、p11 `4abfc3ead2f5cac0`、p13 `df2f33b7d7790e7f`；device==host==ref 0 mismatch；
  320x240 行/列分块 chunks=2/6/20、nodes=317/328/560）。
- 接口（供 task-19 full-chain）：`CT.build_pass_ir(pass_idx, x, skip, x_name=..., skip_name=...,
  row_chunked=..., chunked_cols=..., max_col=32)`、`CT.combine_outputs(env,meta)`、`CT.reference_pass`；
  `x_name`+`row_chunked=True` 暂不支持（先 xp{r0} 手工切片）。限制：320x240 设备侧相位打包仍待 task-19 方案；
  seed1 320x240 设备未跑（本地已 0 mismatch）。

## 2026-12-18 10:45 增补（task-19：FSR4 4.0.2 全 14 pass 单图 64x40 真机 14/14 0 mismatch）

- **task-19 全链**（kc-conv）：`tools/xmnpu_fsr402_full.py`、`tools/test_xmnpu_fsr402_full.py`、
  `notes/xmnpu-fsr402-full-chain.md`、`artifacts/xmnpu/fsr402_full/results.json`。
  - 64x40 单图：1723 nodes、63 inputs（x + 权重等，plan 不嵌 hex，全部 `--in-file` 加载）、plan 995,827 B、
    3,182 buffers 合计 47.91 MB、11 个 ELF 共 354,272 B。本地 `GC.interpret` 14/14 0 mismatch；真机
    `xmnpu_kgraph_run`（flock）14/14 `mismatch=0` 且 `dev_vs_host=0`，final fnv64 `c2e8670c422a5b89`，耗时 2.1 s
    （不含 push/pull/本地对拍）。逐 pass fnv 见 note §5.1。
  - 320x240：per-pass 静态链本地 14/14 0 mismatch（final `df2f33b7d7790e7f`），p0/p3/p6 列分块
    （step 16/16/16，末块 padding 裁列）+ body/CT2D 行分块；**设备单图受 GC/runner 无 concat/输出子区间写阻塞**（note §6），
    已开 task-22（kc-fsr402-320p）实现该原语并打通。
  - 480x360 p6 padding 边界：`test_p6_480x360` 0/172800 mismatch；`column_chunks` 统一支持 64x40/320x240/480x360。
  - 部署边界：输入走文件（换帧只需替换 x.bin，无需重编译）；GPU/相机零拷贝需 runner 扩展 `--bind-va`/外部 VA（当前未做）。
- **task-20 独立复核中**（kc-elem）：`tools/xmnpu_fsr402_review.py`、`tools/test_xmnpu_fsr402_scale.py`、
  `artifacts/xmnpu/fsr402_scale/results_{64x40,320x240,480x360}.json`（480x360 本地 14-pass 0 mismatch，fnv64 `6086b5ead78cade0`；
  480x360 真机代表 pass 进行中）；`notes` 待写。

## 2026-12-18 12:52 增补（task-26：FSR 4.0.2 fp8_no_scale 参考与 O3 评估，kc-fp8-model）

- 新增 `tools/fsr4/fsr4_ref_fp8.py`（14 pass NumPy 参考，E4M3FN RNE+饱和、全 scale=1.0、p0 f16/其余 fp8、
  bias f32、p13 f16）、`tools/fsr4/parse_hlsl_fp8.py`（SDK fp8 HLSL 解析）、`tools/test_xmnpu_fsr4_fp8.py`
  （8 组测试 ALL PASS 0.37s）、`tools/xmnpu_fsr402_fp8.py`（逐 pass O3 映射 + 量化模拟）、
  `notes/xmnpu-fp8-model.md`；`tools/xmnpu_fp8_decode.py` 为 E4M3FN 编解码表。
- 关键结论：fp8 模型 6 个 preset（balanced/drs/native/performance/quality/ultraperf，各 130088 B 且 md5 不同，
  共用同一份 1904 行 passes shader）、无任何 per-tensor/per-channel scale；权重 122880/122880 可无损转 f16，
  bias 1544 个中 1527 个不可 f16 精确；与 i8 balanced 同输入 64x40 输出 99.98% 不同（PSNR 15.12 dB）。
- O3 严格移植阻断项：缺设备端 E4M3FN 激活量化内核（f32→E4M3FN RNE+饱和）；另有 f16 dense 3x3 图节点、
  f16 exactconv 多规格、f16 CT2D 路线。省略 FP8 量化（f32/f16 激活）rmse 0.562、max_abs 10.26，不可接受；
  bias 截 f16 rmse 0.532。64x40 strict full-chain 未落地（待 FP8 量化内核）。

## 2026-12-18 13:55 增补（task-28：exact 全链泛化 480x360/640x480、GC arena、runner --split-nodes）

- **exact 全链泛化**（kc-conv）：`tools/xmnpu_fsr402_exact_ct2d.py` `load_case` 通用 WxH + `artifacts/xmnpu/fsr402_scale/ref_<shape>_seed0.npz`，`tools/xmnpu_fsr402_full.py` 的 `build_full_ir_chunked`/`evaluate_local_full`/`verify_device` 参数化到任意 shape；480x360 与 640x480 单图 **真机 14/14 pass 0 mismatch**（`device_vs_host=0`）：
  - 480x360: nodes=9553 inputs=479 aliases=2774 plan 逻辑 6,108,905→arena 7,189,912 B，buffers 2906.9→176.9 MB，本地 16.46s / 设备 25.2s，final `6086b5ead78cade0`。
  - 640x480: nodes=15718 inputs=864 aliases=5701 plan 10,295,389→12,102,429 B，buffers 5195.3→299.2 MB，本地 31.2s / 设备 45.6s，final `1db8b9e6f479922f`。
  - 64x40: buffers 48.78→8.28 MB（设备 1.9s）；320x240 单图: buffers 1277.5→83.6 MB（设备 10.6s），均 maintain 14/14 0 mismatch。
  - `test_xmnpu_fsr402_full.py --verify --all` **ALL TESTS PASSED**（本地 9-shape geometry、480 p6 pad、64/320/320_full/480/640 本地 + 4 shape 真机）；`results.json` 写 64/320/320_full/480/640 与 arena 统计。
- **GC `pack_arena`**（`tools/xmnpu_graph_compiler.py`）：只改写 plan，把非 pinned `init=out` 临时量按生命周期 best-fit 复用进 `__arena0`、只读 `init=zero` 去重进 `__zero0`，用 subbuf 别名 + strong reuse edges（旧 owner 所有 users→新 owner first；单条 last-user 边在 480 p04+ 出现覆盖错误，已修）；`va5:HEX:NAME` 需取 NAME 计引用。降幅 83–94%；离线 960x544 8.97GB→0.512GB、1920x1080 37.97GB→2.06GB（`arena_scale.json`，未真机验证）。
- **runner `--split-nodes N` / `--no-inspect`**（`tools/npu/src/xmnpu_kgraph_run.cpp`）：`midaGraphInstantiate` 在 480x360 exact（10785 plan nodes）和 11k 节点 fast 图 SIGSEGV rc=139（非单纯内存不足）；plan 节点序按 N 切段，每段独立 instantiate→launch→sync→销毁，跨段依赖靠拓扑序+host 同步；`--no-inspect` 关闭大图诊断。当前 runner 171,072 B / md5 `2397e51c6ce0a74816c788c504407415`（task-22 版 169,520 B / `b599204f…`）；`verify_device` 对非 64/320 固定 `--split-nodes 3000 --no-inspect`。480=4 段、640=7 段。
- 说明文档：`notes/xmnpu-fsr402-full-chain.md` §9、`notes/xmnpu-graph-compiler.md` 追加节；测试/日志在 `artifacts/xmnpu/fsr402_full/{results.json,local_480x360.json,local_640x480.json,arena_scale.json,test_verify_all.log,verify_all.log}`。
- **未解限制**：960x544/1920x1080 仅离线构建+arena 估算，未加 `--shape` CLI、未真机、未 `GC.interpret` 全量对拍（1080 plan ~116.5MB/128k nodes、逻辑 buffer 38GB，本地解释内存需另议；设备 arena 后 2.06GB 可行）；`--split-nodes` 是规避 instantiate 崩溃的工程方案，分段 instantiate/host sync 开销未优化；kc-elem fast 480x360 旧失败同因，需同样改 runner 调用。


## 2026-12-18 14:15 增补（task-32 集成 QA 与 SDK 清理 · kc-elem + lead）

- **QA 报告**：`notes/xmnpu-integration-qa.md`（26 本地测试 26/26 PASS ~35s；真机冒烟 18 项 ~2min PASS；2 处测试过期断言修复；审计清单）。
- **SDK 清理**（lead）：删除 `sdk/xmnpu/` 根 8 个 07:57 旧副本（xmnpu_graph_compiler.py 等），删除嵌套 `artifacts/xmnpu/` 与旧 tmp；工作区 `tools/`、`notes/`、`artifacts/xmnpu/`（排除 `tmp/`、`__pycache__/`）与 `artifacts/npu/` 已平铺同步进 SDK；补齐 `test_xmnpu_fp8_decode.py`、`xmnpu-fp8-analysis.md`、`fsr402_e2e`、`fsr402_e2e_fast`、`fsr402_exacte2e`、`fsr402_body_e2e`、`fsr402_scale`、`qa`、`npu/prepost` 等。SDK 体积 573M→274M（artifact tmp 与旧副本已剔除）。一致性：`diff -qr` 对 xmnpu_*/test_xmnpu_*/notes/xmnpu-* 与 artifacts（除 tmp）无差异。

## 2026-12-18 14:23 增补（task-34：fp8_no_scale 严格链真机 64x40 三配置 14/14 0 mismatch · kc-asm）

- 新增 f16 phases=2 conv 内核 `ExactConv_f16_wf16_p2_c32_o64_f32Kernel`/`_b2_`（B row 8192B，A/C 2048B，R=8；sim==ref 0 diff）；新 ELF `artifacts/xmnpu/fp8/exactconv_fp8.elf`（63,640B，md5 `1cfd198a4475933da420090475b7e959`，11 个 f16 规格）；既有 `exactconv.elf` 未动（40,496B md5 `f6595503b719600d4713179bad27e61b`）。
- **64x40 真机**：balanced seed0/seed1、quality seed0 均 **14/14 pass 0 mismatch**（104,960 元素逐位）；857 节点、plan 374,086B、206 in-files 4.68MB；instantiate 84–89ms、launch 14.8–15.1ms、wall 0.58–0.59s（冷 6.56s）。全链 7 ELF：exactconv_fp8、fp8_quant、elem、dense_cvt、demo_add_f16/f32 copy、demo_add_f32_add；p13 fnv `c3861e0902b3f6da`/`17b90b35bd1df5d9`/`ed36126e83d8e121`。
- **320x240 真机**：跑通（IR 1941、plan 2241 节点、1,090,115B、447.32MB、206 in-files 114.95MB；inst 262.5ms + launch 113.4ms、wall 2.48s），设备==本地严格链 14/14 **0 mismatch**（614,400 元素）；vs `fsr4_ref_fp8` 从 p0 起 1/307200（maxerr 2^-7）、p13 154,325/614,400（maxerr 12.9375）——根因 host 参考 conv 按通道顺序 f32 累加 vs 内核成对累加，非设备/内核错误。
- 限制：480+ 需无 GC arena 复用的内存方案；fp8 激活存 f16 网格（内存 2×）。notes `xmnpu-fp8-model.md` §10；回归 `test_xmnpu_fp8_quant.py`、`test_xmnpu_exactconv.py --full` 5/5、`xmnpu_kernels_exactconv.py --selftest` 全 PASS。

## 2026-12-18 14:24 增补（task-31：真实 GPU pre/post + fast 全链 e2e · fsr-prepost）

- 工具 `tools/fsr4/e2e_fast_demo.py`（single/split@9，parse_fast_log、montage/zoom、JSON）；notes `xmnpu-fsr402-e2e-fast.md`；产物 `artifacts/xmnpu/fsr402_e2e_fast/`。
- 真机（M367FC Mali-G2-Ultra-NX）结果：320x240 e2e 52.12dB（max 0.0630；post oracle ≤1ulp）、480x360 split@9 A 6678+B 4318 节点 e2e 54.84dB、640x480 18,252 节点 7 段 e2e 51.37dB；temporal3 @480x360 f0/f1/f2 = 54.84/52.80/52.83dB（f1/f2 特征 99.5% f16 不同来自 f0 fast-vs-exact 1-ulp tie 经 history 级联，图像误差不发散）。
- 用时：NPU launch 0.32–1.31s/帧，device_total 3.03/7.41/14.80s（主耗 runner 启动/plan 解析/建图/日志 IO 2.0–9.9s 与 adb 传输）；GPU kernel 0.2–0.7ms 但 wall 0.5–1.0s 为 DeviceRunner 进程/IO。
- 限制：fast 链是近似（严格用 task-29 `e2e_demo.py`）；depth/velocity=0（仅 temporal pan）；PNG 按线性处理；常驻 runner 为最大优化方向（未做）。

## 2026-12-18 14:24 增补（task-33：960x544 exact 全链真机 14/14 0 mismatch；1080p 离线 compile-only · kc-conv）

- **960x544 真机**：14/14 pass device==host==ref 0 mismatch，final fnv `56eff91651b3122a`；IR 27,369 节点、in-files 12,871（420.9MB）、plan arena 22,008,887B、buffers 逻辑 8.97GB→arena 31.1MB + kept 478.8MB + zero 2.09MB = **0.512GB**；12 段（`--split-nodes 3000 --no-inspect`），inst 8,254ms + launch 2,246ms，verify seconds 88.3s（其中 ~78s 为 runner 加载 12,871 文件），本地 54.12s。
- **1920x1080 离线**：compile-only 24.69s；128,698 节点、12,019 in-files、逻辑 37.97GB→arena 84.1MB + kept 1.96GB + zero 8.3MB = **2.056GB**；plan 116,545,542B；62 段；hex in-files 63,102（1.72GB/raw 1.47GB）；final_ref_bits `d9e5a5d1054db4f9`；列/行分块总 4,759 chunks（p0 30、p3 15、p6 8、p9 136、p11 810、p13 3240 等）；预计真机 6–10min/次，**未跑真机**。
- 代码：`tools/xmnpu_fsr402_full.py` 增 `--compile-only`/`--shape 960x544,1920x1080`、`offline_stats.json`；`test_xmnpu_fsr402_full.py` 增 `test_local_960x544`/`test_offline_1080p_stats`/`test_device_960x544`；notes `xmnpu-fsr402-full-chain.md` §10。回归全 PASS（`test_default_t33.log` 等）。

## 2026-12-18 14:30 终稿备注

- 所有任务均已完成并同步 SDK；设备约束（仅 root、bootloader 未解锁、只写 `/data/local/tmp/fsr4_npu` 与 `/tmp`、持 `.devlock` 串行）全程遵守。SDK 快照 = 工作区 `tools/xmnpu_*`、`tools/test_xmnpu_*`、`tools/fsr4/`（不含 weights/tests）、`notes/xmnpu-*`、`notes/fsr4-*`、`artifacts/xmnpu/`（不含 tmp）与 `artifacts/npu/`。
- 后续可选方向：1080p 真机（runner 常驻、权重 in-file 缩减、arena/分块合并、timeout 3600s）；FSR 4.1.x Full 模型移植；自研通用卷积（stride2/dilation/非方核）；dwConv 原生 f32 扩展；scatter 原语；10-bit 精度以降低内存/提升时间稳定性和速度。
