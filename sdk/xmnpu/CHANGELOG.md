# xmnpu SDK 同步变更记录

## 2026-12-29 Round 157（最终发布，用户 m06383 授权）

- **R157**：发布说明转最终发布口径（受限：验收 1/2 PASS、3/4 PARTIAL、M2 延后 v1.x；C box2/通用 GEMM 未证非阻断）；D3 单窗 n=3 噪声级、验收3 仍 PARTIAL；D7 14 JSON/200,875B；QA 30/30；推送 main 与 tag `xmnpu-v1.0`；SDK 同步。

## 2026-12-29 Round 156（Q142 最终发布审计，host-only）

- **R156**：Q142 `9371d83` 最终审计；全部 PASS/无文档需修/无 blocker；D3/归档一致性、D7 manifest 14 项/200,875B、最终文档与用户 m06165 一致、无过度宣称、SDK 同步、README notes 613/616、QA 30/30。
- **剩余**：仅剩最终发布/push 用户授权；不触设备/不 push/不改验收判定。

## 2026-12-29 Round 155（D3 同精度 A/B 单窗结果 + D7 A/B 补档，host+1 device window）

- **R155**：ds `9b67a7f` D3 结果；D7 5 JSON（133,015B）补入，manifest 14 项/200,875B；acceptance/release-notes/Q139 runbook/toolchain/README 同步；SDK notes/docs 同字节。
- **D3**：googlenet f16 off/on n=3/臂，输出 sha 全同、max_abs 4.986e-4/6ULP/fail0；median total +3.03% 噪声级（pair 符号不一致）；单窗/ambient 不控频/无手写/ORT GPU/xnnl 基线；验收 3 仍 PARTIAL；不改变默认 runner；不触设备（除 ds 单窗）/不 push。

## 2026-12-29 Round 154（D7 归档/Q139 runbook/Q141 发布前复核，host-only）

- **R154**：Q139 `375eaf7` 单窗 runbook；Q140 `d557d22` D7 9 个 AB2b result.json（67,860B）+manifest+笔记；Q141 `168a14b` 发布前复核；笔记入 SDK；修 release-notes:74/acceptance 头/决策记录行号/README 计数（611/614）。
- **Q141**：D7 核验通过、无伪造 PASS/FAIL；R153 决策一致、无过度宣称、SDK 同；剩余=D3 A/B 结果+最终发布/push 授权；A/B JSON 待补；无 P0 阻塞；不触设备/不 push。

## 2026-12-29 Round 153（用户 m06165 发布决策落地，host-only）

- **R153**：cherry-pick Q138 `79bc11e` 当前决策简报；新增 `notes/xmnpu-v1-decisions-20261229.md`；AGENTS D1 Path C/D2 QA30/D6 注；roadmap QA30 + v1.x 用户裁定；acceptance/release-notes/toolchain 记录；SDK notes 同步。
- **用户决定**：D1 Path C 容差、严格 ULP 仅诊断；D2 QA 26→30；D3 批准 v1-perf 单窗 A/B（结果前不写 PASS）；D4/D5 接受 PARTIAL 草案+M2 延后 v1.x；D6 R1c opt-in/默认 R2；D7 小报告 JSON 入库；D8 固定 M8N 入 v1.0；D9 Z 并入验收 4 不单列；发布仍草案，最终发布/push 需授权；不触设备/不 push。

## 2026-12-29 Round 152（Q137 恢复就绪审计与文档修正，host-only）

- **R152**：cherry-pick Q137 `aeee739`（18 行）；release-notes QA 26→30；README QA 30/30 与 notes 计数 606/609；acceptance/README 头；final-report 历史标注与 R137–R152 事实节；ledger 尾；SDK notes/tools 同步。
- **Q137 结论**：固定 M8N 口径与 C box2/通用 GEMM 延后已由用户 m06037 接受，v1.0 恢复收尾；D1–D9 仍待用户、v1-perf 设备窗待 D3、push 需新授权；ab2b 未证项入 v1.x（R151）；验收 1/2 PASS、3/4 PARTIAL、M2 未达/M3/M4 部分不变；发布仍为草案；不触设备/不 push。

## 2026-12-29 Round 151（v1.x 更新计划：广义 AB2 纳入，host-only）

- **R151**：用户 m06044 要求将广义 AB2 纳入后续 1.x 更新计划；新增 `notes/xmnpu-v1x-ab2b-plan.md`，路线图追加 §5 v1.x 计划，SDK/notes/toolchain 同步。
- **范围/状态**：C box2/C box>1、f10/C_SETUP、窗口 size/base/上限（G2）、dispatch×box（G3）、V3/高风险变体，及解除固定 M=8/K=8/N=512/f32 的通用 GEMM/MatMul、通用 lowering/生产/性能/诊断；Path A 通用 f32 累加 conv 一并作为 v1.x backlog。仅立项，未排期、未开始新探针/设备窗；不阻断 v1.0；不盲探/不重试；v1.0 固定 M8N 口径不变。

## 2026-12-29 Round 150（Q136 AB2b 完成度审计与文档修正，host-only）

- **R150**：集成 Q136 `0a902b2`（完成度审计，20 行）；同步 SDK note；修正 R149 “互斥/API 同拒”过强表述（CLI 严拒；API 互斥未单列，低风险非阻断）；ledger/toolchain/README/CHANGELOG 增结论。
- **结论**：AB2b 按固定 M8N 口径四维完成，可宣称完成；限制=C box2/f10/窗口/通用 GEMM 未证且非固定 M8N 所需；设备证据经 SHA 迁移、production runner 文件名适配未实跑；v1.0 恢复需用户接受固定 M8N 口径（条件性）；不触设备/不 push。

## 2026-12-29 Round 149（M8N 生产闭环：CLI/input.bin/非有限值/B 不一致，host-only）

- **R149**：集成 Q134 `fa5f081` 设计、Q135 `c783456` 复核与 beam `375edfb` 实现；同步 SDK tools（compile/probe/test production）与 notes/ledger/toolchain/README/CHANGELOG。
- **实现**：CLI `--m8n-ab/--m8n-a/--m8n-b/--m8n-allow-synthetic`；真实非合成输入原子写 `out_dir/input.bin`；`--reference` 真算；probe/compile 双层 NaN/Inf → `E_M8N_INPUT_NONFINITE`；`--m8n-b` 不一致 → `E_M8N_B_MISMATCH`；conv 守卫；CLI 错误退 2（Q135 裁决）。冻结 plan/ELF/expected SHA 不变。
- **测试**：M8N production 57/57、probe 16/16、QA 30/30；不触设备/不 push/未合 main；仍不宣称 C box2/f10/窗口/通用 GEMM/设备 production 实跑；v1.0 暂停。

## 2026-12-29 Round 148（Q133 复核与 R147 文档修正，host-only）

- **R148**：cherry-pick Q133 `cd96551`（M8N 8 行路线/探针1 定位/探针2-3 结论）；修正探针1 证据清单（10 文件含 `artifact_SHA256SUMS.txt`；RUNNER_RC/attempts/FROZEN 来源 device_run/commands）；修正 Q130/Q132 建议归属；同步 notes/ledger/toolchain/SDK。
- **结论**：固定 M8N 8 行 bit-exact 已证；探针1 仅证 dispatch4 4 行/G3，非 8 行目标；探针2 前置不具备、不重试；探针3 价值低；下一步 M8N CLI/input.bin/非有限值/测试闭合。核心语义+固定 M8N 生产达成，通用部署/异常诊断未闭环；v1.0 暂停；不触设备/不 push。

## 2026-12-29 Round 147（探针1 设备单窗 PASS + M8N 输入闭合集成，host-only 集成 + ds 单窗）

- **R147**：cherry-pick `5556838`（探针1 单窗结果）、`a96daae`（M8N 输入打包/参考闭合）、`b4484c4`（Q132 复核）；同步 notes/tools/README/CHANGELOG/toolchain-status。
- **探针1 设备结果**：单窗 PASS `dispatch_rows_ok`；rows0..3=H1 外推（rows0..1 `a3521e7e…`，rows2..3 `4470f7ce…`），rows4..7 sentinel，NaN/Inf=0；out `2dff356e…`；RUNNER_RC=0、attempts=1、FROZEN=false；证据 `artifacts/xmnpu/qa/ab2b_dispatch4_evidence_20261229_191956/`（主仓 ignored，不入 SDK）。限制：n=1；不证 C box2/f10/G2/M8N 8 行/生产就绪；dispatch=8/多轮禁止。
- **M8N 输入闭合（主机侧）**：真实 A/B→32768B `ab`、真实 `run_reference`、无输入 fail-closed、allow_synthetic；冻结 SHA 不变；M8N 生产 49/49 + probe 16/16；缺口：CLI 无真实 A/B 参数、不写 `input.bin`、部分测试空缺、非有限值未检查、Q130 建议；不宣称设备闭环。
- **测试/边界**：本批实跑 49/49、16/16、12/12、44/44、QA 30/30；不改 guard/阈值/合同/验收；不触设备（除既有单窗）/不 push；v1.0 暂停。

## 2026-12-29 Round 136（Q98/Q99 静态扫描零命中 + 台账/文档/SDK 同步，host-only）

- **R136（`.worktrees/beam_batch_r136` / `beam/batch-r136`，基线 main `d939d0d`=R135；本批待 ff-only 入 main，hash 待本批提交后确定）**：按序 cherry-pick 2 提交无冲突：`fda382c`（Q98 `notes/xmnpu-p2-tma-cbox-gt1-repo-scan.md` 60 行）+ `ab1f6e6`（Q99 `notes/xmnpu-p2-ab2b-bell-apk-npu-scan.md` 47 行）；更新 `notes/xmnpu-ab2b-probe-ledger.md` §10；新增 `notes/xmnpu-p3-sdk-sync-20261229-r136.md`（根+SDK）。
- **事实/边界**：Q98 扫描 262,477 文本文件（22,919 含 TMA 标记、5,549,696 node 行）+ 厂商库/ELF：3-desc C box>1 非探针 0 例（仅 P0-B 探针 2 例）；3-desc C_SETUP f10 bits3:1≠3 变体 0 例。Q99：18 .bell OMDL、2 APK、8 截断 mida、3 完整 mida、>20MB 代表样本有界扫描；精确描述符计数全 0，零命中。**不能据此称"不存在"**（设备端样本、部分大文件、缺失 `.tmp_device_queue/run/work/efficientnet_lite4/plan.xkg` 仍为盲区）；**主机静态侧已穷尽，无更多可挖**。P0-B C box2 维持暂缓；P0-C 维持原状态；V3 暂不批准；V2 deferred/禁排窗；W4b-lite 不运行。M2 未达成；验收 3/4 PARTIAL 不变；D1–D9 待决。若解阻 P0-B 需设备端探针/厂商 AINR 样本，须按 AGENTS §5 交 ds 子代理并经 lead/用户批准。不改 AGENTS/roadmap/.gitignore/阈值/验收判定/guard/代码/CLI/默认行为；不触设备/不 push。
- **验证（主机/离线）**：`run_local_tests.py` 待跑；`tools/xmnpu_guard.py` 待跑；`git diff --check` 待跑；`tools/xmnpu_doc_counts.py --json` 待跑。
- **SDK 镜像**：新增/更新 `notes/xmnpu-p2-tma-cbox-gt1-repo-scan.md`、`notes/xmnpu-p2-ab2b-bell-apk-npu-scan.md`、`notes/xmnpu-ab2b-probe-ledger.md`、`notes/xmnpu-p3-sdk-sync-20261229-r136.md` 到 `sdk/xmnpu/notes/`；根/SDK cmp 通过。

## 2026-12-29 Round 135（Q95 窗口语义 + P0-D-safe PASS / P0-A V1 FAIL 设备结果 + Q96/Q97 台账修正 集成，host-only）

- **R135（`.worktrees/beam_batch_r135` / `beam/batch-r135`，基线 main `ad18c98`=R134；本批待 ff-only 入 main，hash 待本批提交后确定）**：按序 cherry-pick 12 提交无冲突：`54bfb28`（Q95 `notes/xmnpu-p2-window-parser-decode.md` 53 行）+ `2e83137`（P0-D-safe 结果 `notes/xmnpu-p2-ab2b-p0d-b8-device-result.md` 34 行）+ `bf3818d`（P0-A runner 清理 REMOTE_GONE/FROZEN）+ `40d7849`（P0-A V1 结果 `notes/xmnpu-p2-ab2b-p0a-v1-device-result.md` 36 行）+ `670ff62`/`2fad531`/`bc9ab5e`/`b354e49`（beam 安全评审更新/V1 FAIL 分析/f00/f10 深解码/窗语义暂缓重评）+ `10ba5d3`（Q96 台账）+ `fb87471`+`5abe363`+`1514414`（Q97 复核与修正）。
- **事实/边界**：P0-D-safe 单窗 **PASS**（h1_exact、rows2..7 零、Path C max_abs 0；证据 `ab2b_p0d_evidence_20261229_120000/`）。P0-A V1 单窗 **FAIL**（fail-closed FROZEN、row0 garbage/nan；证据 `ab2b_p0a_v1_evidence_20261229_120500/`）。V3 **暂不批准**；V2 deferred/不可排窗；P0-B C box2 暂缓；W4b-lite 不运行（已被 P0-D-safe 取代）。Q95 窗口语义部分采信：lo32 基址/size 由 box 推导仍 **[推断]**；f00/f10 未完全解码。Route A 参考不入 AB2b 验收；D1–D9 待用户。Q93/Q94/beam/Q95 已 lead 复核。**不宣称 M2/验收变化/发布就绪**；不改 AGENTS/roadmap/.gitignore/阈值/验收判定；不触设备/不 push。
- **验证（主机/离线）**：`run_local_tests.py` 30/30 PASS（real 42.6s，FAILS: []）；`test_xmnpu_p2_tma_probe_p0a.py` 34/34 PASS（23.967s）；`test_xmnpu_p2_tma_probe_p0d_b8.py` 31/31 PASS（11.757s）；`test_xmnpu_guard.py` 214/214 PASS（57.991s）；`git diff --check` 通过。
- **SDK 镜像**：新增/更新 9 篇 notes 到 `sdk/xmnpu/notes/`（window-parser-decode、p0d-b8-device-result、p0a-v1-device-result、p0a-p0d-safety-review、p0a-v1-failure-review、f00-f10-decode、window-hold-reassessment、ab2b-probe-ledger、ledger-update-review-v2）；根/SDK cmp 通过。

## 2026-12-29 Round 134（Q93 设计复核 + beam 安全评审 + Q94 窗前审计 + ds P0-A/P0-D-safe 离线实现/修复 集成，host-only）

- **R134（`.worktrees/ice_batch_r134` / `ice/batch-r134`，基线 main `82d8120`=R133；本批待 ff-only 入 main，hash 待本批提交后确定）**：按序集成 Q93 设计独立复核（`3ade897`→`04e950a`）+ beam P0-A/P0-D-safe 安全评审（`5c5d4cc`→`cee4b7f`）+ Q94 P0-D-safe 窗前审计（`a883185`→`9528dae`）+ ds P0-A/P0-D-safe 离线实现/修复（`cdb404b`→`acfe9b7`、`891500d`→`5099619`）。5 提交无冲突。
- **事实/边界**：P0-A V1/V3 离线实现已修（不复用 B8 plan；新 plan/ELF/SHA/合同）；V2 **DEFERRED**（runner 拒绝 `--run`/`--dry-run`）。P0-D-safe（B box8，窗 `[0x8000,0xC000)`，复用 W4b-lite ELF/marker）离线实现已修，Q94 判定“可有条件单窗候选”，但**设备结果不在本批 / 另行 R135**；本批不写任何新设备 PASS/FAIL/窗口结果。P0-B/原 W4b-lite 设备窗仍暂缓；f00/f10/C box>1/窗口语义未解；M2 未达；验收 1/2 PASS、3/4 PARTIAL 不变；D1–D9 待用户决定。不纳入 Q95 与 P0-D-safe 设备窗口结果；不改 AGENTS/roadmap/.gitignore/阈值/验收判定；不触设备/不 push；不得把离线 PASS 写成真机 PASS。
- **验证（主机/离线）**：`test_xmnpu_p2_tma_probe_p0a.py` 33/33（24.098s）；`test_xmnpu_p2_tma_probe_p0d_b8.py` 31/31（12.154s）；`test_xmnpu_guard.py` 214/214（64.261s，主仓 artifacts+fixtures）；旧套件 B8 17/17、AB2a 17/17、M8N 16/16、P0-B 38/38、W4b-lite 39/39、W4a 46/46、W2 18/18、W3 30/30；`run_local_tests.py` 30/30 PASS（real 38.3s，user 159.72s，sys 7.33s，FAILS:[]，worktree 缺 gitignored 夹具用临时只读 symlink 跑后清理）；`git diff --check` 通过。

## 2026-12-29 Round 133（Q90 独立复核 + beam Q90 重排设计/实现规格 + Q91/Q92 台账修正 集成，host-only）

- **R133（`.worktrees/ice_batch_r133` / `ice/batch-r133`，基线 main `480846c`=R132；本批待 ff-only 入 main，hash 待本批提交后确定）**：按序集成 Q90 独立复核（`2be7ad2`→`ad7fb28`，`notes/xmnpu-p2-tma-vendor-decode-review.md`，29 行）+ beam Q90 重排设计包/实现级补丁规格（`e6723d7`→`69b2d25` +104 行、`43c3cb8`→`48864b5` +17 行，同一 `notes/xmnpu-p2-ab2b-p0-design-pack.md` 总 121 行）+ Q91 AB2b 台账更新（`ef51f29`→`be5ebc2`，`notes/xmnpu-ab2b-probe-ledger.md`）+ Q92 独立复核（`8c57dc2`→`e4a79e9`，`notes/xmnpu-p2-ab2b-ledger-update-review.md`，32 行）+ Q92 P1 修正落地（`fd2910e`→`b217d6f`，同台账 +7/-6；须在 ef51f29 之后应用）。6 个提交无冲突。
- **事实/边界**：仅集成 Q90/Q91/Q92 与 beam 重排设计；**不改代码/guard/合同/waiver/阈值/验收/AGENTS/roadmap/.gitignore，不触设备、不 push**。Q90 将“窗口低32=基址”降为[待证/推断]并指出固定窗 size 下 P0-B C box2 有溢出风险；**P0-B 与原 W4b-lite 设备窗暂缓、未经批准不得 `--run`**。下一步为 P0-A V1/V3/V2 + P0-D-safe（B box8，窗 `[0x8000,0xC000)`）离线实现（不在本批）；窗口语义未定前不做 P0-B/P0-C/原 W4b-lite。**不纳入** ds P0-A/P0-D-safe 实现（另一工作树，R134）与 Q93 设计独立复核（进行中）；不得写入任何新的设备 PASS/FAIL 结论或设备窗批准。不宣称 M2/验收变化；D1–D9 仍未决。
- **验证（主机/离线）**：`run_local_tests.py` 30/30 PASS（临时只读 symlink 指向 main 跑后清理）；`git diff --check` 通过；根/SDK 同名文档 cmp 通过；`tools/xmnpu_doc_counts.py --json` 计数写入 R133 同步记录。未触设备/未 push。

## 2026-12-29 Round 132（Q88/Q89 静态解码 + P0-B/W4b-lite 离线实现/评审集成，host-only）

- **R132（`.worktrees/ice_batch_r132` / `ice/batch-r132`，基线 main `b79b873`=R131；本批待 ff-only 入 main，hash 待本批提交后确定）**：按序集成 Q88/Q89（`505f8d7`→`593bc3e`、`ea5fb7c`→`a68c882`）+ P0-B（C box2）离线实现/beam 安全评审（`e6aa867`→`da970ab`、`a3bae01`→`8da8ff8`）+ W4b-lite（dispatch=2,K=2,B box2）离线实现/beam 安全/语义评审（`97b3b39`→`36685f1`、`0566b9d`→`692eab2`）。`tools/xmnpu_guard.py` 冲突合并：保留 P0-B + W4b-lite 两套新合同/登记及全部旧合同/waiver/SHA。
- **Q90 暂缓注记（不改历史评审原文）**：Q90（`2be7ad2`，`qwen/p2-tma-vendor-decode-review`，未入本批）将 Q89“窗口字低32=基址”降为[待证/推断]，并提示 P0-B C box2 `0x1000>0x800`（窗 size 0x800 时）溢出风险、W4b-lite B 窗需同语义重审。**P0-B/W4b-lite 离线实现/评审批复完成，但设备窗暂缓、未批准；未触设备、不宣称 PASS/设备验证；离线 plan/工件不作生产/验收依据**。P0-B 先于 P0-D；任一单窗需 Q90 结论落地后 lead 批准。
- **验证（主机/离线）**：P0-B 38/38、W4b-lite 39/39、guard 214/214；P0-B emit/check waived=18（--no-waiver FAIL18）、W4b-lite waived=12（--no-waiver FAIL12）；runner --check/--dry-run 仅离线；QA 30/30 PASS（real 38.4s，临时只读 symlink 指向 main 跑后清理）；`git diff --check` 通过。
- **边界**：未触设备/未 push；不改 AGENTS/roadmap/.gitignore/验收判定/阈值/默认行为；D1–D9 待决；验收 1/2 PASS、3/4 PARTIAL、M2 未达成；不宣称发布就绪/已归档。

## 2026-12-29 Round 131（Q82–Q87 发布卫生/手册/SDK 镜像审计集成，host-only）

- **R131（`.worktrees/ice_batch_r131` / `ice/batch-r131`，基线 main `96e31f1`=R130；本批待 ff-only 入 main，hash 待本批提交后确定）**：按序集成 Q82–Q87（`bd4e749`→`a5f929e` 发布卫生审计、`24e5a9f`→`f876a80` 掩码+4 篇 SDK notes 漂移修复、`ff2e648`→`87d341a` 发布手册、`a2846f7`→`dfe7d33` SDK tools 镜像审计、`9d32588`→`1a05e21` 手册实跑校验、`ae0cb8d`→`c95c340` 手册更新）+ 独立提交（`2aaadae`）修复 2 篇剩余 notes 漂移（`xmnpu-p1-sdk-sync-20261225-layernorm.md`、`xmnpu-p1-sdk-sync-20261225-negabs-layouts.md`，root↔SDK 同字节）。六篇 Q82–Q87 笔记入 root notes 与 `sdk/xmnpu/notes/`；新增 `notes/xmnpu-p3-sdk-sync-20261229-r131.md`（根+SDK）。
- **事实/边界**：R130 已入 main（`96e31f1`，Q76–Q81 文档/SDK/证据声明同步）。Q83 仅掩码 `sdk/docs/onfix_1063667.html` 两处会话级 CSRF token 为 `[REDACTED]`（root 无同名 onfix html；仓内未见真实 token 残留）。Q84/Q87 手册/校验见 `notes/xmnpu-v1-release-runbook.md`、`notes/xmnpu-v1-release-runbook-validation.md`（仅手册/校验，不改 guard/合同/waiver/CLI/验收/阈值）。B 类 `test_xmnpu_reduce_anyd_optin.py` 与 C 类 `tools/npu`/`tools/fsr412` **仍待用户/lead 决策**（本批不纳入 SDK、不改 guard/合同/waiver/CLI/验收）。不改 AGENTS/roadmap/.gitignore/代码/阈值/验收判定/默认行为；未触设备/未 push。验收 3/4 仍 PARTIAL，M2 未达成，D1–D9 待决，不宣称发布就绪/已归档。

## 2026-12-29 Round 130（文档/SDK/证据声明同步，host-only）

- **R130（`.worktrees/ice_batch_r130` / `ice/batch-r130`，基线 main `6568c9f`=R129；已入 main `96e31f1`）**：按序集成 Q76–Q81 笔记（`b71bb42`/`8dad804`/`a761d0f`/`983fcaa`/`37b5f84`/`0c1c930`，仅 notes）并应用 Q81 `[可立即应用]` 文档替换/同步：根+SDK README/CHANGELOG/final-report/release-notes/acceptance/toolchain-status 当前事实与镜像对齐；新增 `notes/xmnpu-p3-sdk-sync-20261229-r130.md`（根+SDK）；镜像 Q76–Q81 笔记到 `sdk/xmnpu/notes/`。
- **事实/边界**：R129 已入 main（`6568c9f`，P2-1 f32 fail-closed/Q74/beam 评审/Q75；本地 QA 30/30 37.3s）。QA runner `artifacts/xmnpu/qa/run_local_tests.py` 被 `.gitignore` 忽略（未入库）；复现需主工作区（Q73 待裁决，本批不实施）。证据（12-28 复跑 JSON/候选 A/AB2b/M8N/W2/W3/W4a/QA runner）均在 gitignored `artifacts/`，不随仓分发；以 manifest（SHA+快照日期+生成命令）为索引（Q80 方案 A），D7 批准前不宣称“已归档/随仓分发”。P1-1/P1-2/D1–D9 仍待用户/lead 决策（见 `notes/xmnpu-v1-release-decision-brief.md`），本批不写成已决。未触设备/未 push。

## 2026-12-29 Round 129（P2-1 lower_graph f32 fail-closed + Q74/beam 评审 + Q75 性能证据审计集成，host-only）

- **R129（`.worktrees/ice_batch_r129` / `ice/batch-r129`，基线 main `434805e`=R128；仅本地集成，不 push / 未触设备）**：按序 cherry-pick 4 提交（无冲突）`f37a0d0`→`71cf162`（P2-1 lower_graph f32 fail-closed）+ `17cc6dd`→`4858e3d`（Q74 memo 独立复核）+ `711043d`→`b3637b9`（beam P2-1 评审 PASS）+ `078f186`→`1245fef`（Q75 性能证据最终审计）。
- **事实/边界**：P2-1 仅使直接 API `lower_graph(precision='f32')` 对非量化 MatMul/Gemm fail-closed（E_DTYPE），与 `compile_model/CLI` f32 不可用口径一致；**不新增 f32 计算路径**；既有 f16/量化/conv/Route A/AB2b 路径不变；quant f32 路由（`needs_int8_lowering`/int8 路径）不变。Q74 无 P0/P1；P1-1/P1-2/P2-1 实测复现核对通过，P2-1 已收口，P1-1/P1-2 仍待用户/lead 裁决（本批不改 AGENTS/CLI 默认/验收口径）。beam 评审 PASS（无 P0/P1）。Q75 结论：验收 3 仍 **PARTIAL（不得写 PASS）**，无同精度设备 A/B/手写同图基线/ORT GPU-xnnl；M2 不能由此项单独关闭；不构成 Gate M2/M3/验收 3 达成。不得并入 Q76–Q80/Q78 决策（R130 处理）；Q73 runner 版本化/26→30 同步仍待裁决。
- **验证（主机/离线）**：`test_xmnpu_lower_graph_f32_failclosed.py` 6/6；`test_xmnpu_gemm_chunking.py` 67/67；`test_xmnpu_onnx_matmul_rank2_m.py` 24/24；`test_xmnpu_guard.py` 214/214；`test_xmnpu_p3_compat.py` 6/6；`run_local_tests.py` 30/30 PASS（37.7s，FAILS: []）；`git diff --check` 通过。
- **待决/未改**：`AGENTS.md`、`notes/xmnpu-general-compiler-roadmap.md`（+SDK 镜像）、`.gitignore`、`tools/xmnpu_qa_repro.py`（+SDK 镜像）、CLI 默认、guard/阈值/合同/waiver/验收判定；Q76–Q80/Q78 未并入。

## 2026-12-29 Round 128（M1 + ds flatten/batch 结果 + Q70/Q71/Q72/Q73 集成，host-only）

- **R128（`.worktrees/ice_batch_r128` / `ice/batch-r128`，基线 main `f0c8ac2`=R127；仅本地集成，不 push / 未触设备）**：按序 cherry-pick 6 提交（无冲突）`1bef634`→`38cdf1e`（M1 guard 文案/QA 硬化）+ `a74e462`→`6c5b403`（ds flatten/batch 单窗结果）+ `afa7914`→`7776172`（Q70 精度/CLI 契约备忘）+ `200e707`→`dfd2056`（Q71 复核 PASS）+ `8e7fe2c`→`e1e702f`（Q72 M1 复核 PASS）+ `d717da5`→`4079952`（Q73 QA runner 版本化方案，仅审计不实施）。
- **事实/边界**：M1 仅 guard 文案/测试硬化与 QA 入册；不改合同名/SHA/waiver 结构/`--no-waiver`/阈值/验收口径；不解码 f00/f10；不宣称 M8N/W2/W3/W4a 生产化/新设备证据（引用既有 notes：M8N PASS 20261229_004200、W2 FAIL 20261229_011000、W3 PASS 20261229_020500、W4a PASS 20261229_031000、B8 PASS 20261228_225426）。ds 两窗 exit 0 `SINGLE-WINDOW DEV VERIFY: PASS`（runner lock/sha 门通过 `6cccfb7a…`/179896B，boot_id `26dedf3e…` 前后一致，cleanup ok/REMOTE_GONE，无 FROZEN/BLOCKED/重试/变体切换/单窗双执行）：batch `20261229_063500` B=2,M=4,K=64,N=128 Path C max_abs 0.0013804435729980469/limit 0.08001679420471192 raw 4096B/payload 2048B y.bin `bf2fe968…` payload `26439981…`；flatten C32 `20261229_063600` C=32,H=4,W=4,K=512,N=128 Path C max_abs 0.000881195068359375/limit 0.082644624710083 raw 4096B/payload 256B y.bin `fad93e87…` payload `1a3ac572…`。**C64 未执行**。Q70 P1-1/P1-2/P2-1 待用户/lead 裁决（本批不改 AGENTS/CLI 默认；P2-1 修复不在本批）。Q73 只出方案未实施：runner 仍 ignored、不提交 runner、不改 `.gitignore`；`tools/xmnpu_qa_repro.py` 26→30 与 runner 入库待决。单窗/非多窗统计/非性能 A/B/非生产化/未达 Gate M2/验收 3 仍 PARTIAL；P1-1/P1-2 未决；C64/K≥8177/M2 等限制保留。
- **验证（主机/离线）**：guard 214/214；M8N 16/16、W2 18/18、W3 30/30、W4a 46/46、AB2a 269/269；`run_local_tests.py` 30/30 PASS（38.5s，FAILS: []）；`git diff --check` 通过。
- **待决/未改**：`AGENTS.md`、`notes/xmnpu-general-compiler-roadmap.md`（+SDK 镜像）、`.gitignore`、`tools/xmnpu_qa_repro.py`（+SDK 镜像）；Q70 P1-1/P1-2/P2-1；R129 `f37a0d0`/`17cc6dd`/beam 评审/Q75 未并入。

## 2026-12-29 Round 127：Q66/Q67/Q68/M8N 方案/ds flatten+batch 工具/Q69 集成（worktree 本地，host-only）

- **基线/分支**：main `6a118e5`（R126）；worktree `.worktrees/ice_batch_r127` / `ice/batch-r127`；不 push / 未触设备 / 未改验收判定。
- **cherry-pick（无冲突）**：`49472da`→`1765a73`（Q66 flatten/batch 真机验证主机预审，`notes/xmnpu-p2-gemm-route-a-flatten-batch-dev-prep.md`）；`884505b`→`5ea961c`（Q67 R113 twin-table 审计，`notes/xmnpu-r113-docs-twin-table-audit.md`）；`1cc4385`→`2b7a54c`（Q68 release-notes §7 最小清理，根/SDK 镜像 `cmp` 一致 + `notes/xmnpu-r113-docs-cleanup-applied.md`）；`fc4c8dd`→`cee067a`（beam AB2b-M8N 生产化方案，`notes/xmnpu-p2-m8n-production-plan.md`）；`e7e0cb9`→`b47161f`（ds flatten/batch 验证工具+自测+说明：`tools/xmnpu_dev_verify_gemm_flatten_batch.py`、`tools/test_xmnpu_dev_verify_gemm_flatten_batch.py`、`notes/xmnpu-p2-gemm-route-a-flatten-batch-dev-verify.md`）；`c59f13a`→`fc95534`（Q69 安全审计，`notes/xmnpu-p2-gemm-route-a-flatten-batch-safety-audit.md`）。
- **事实/边界**：Q67/Q68 仅文档/草稿清理（未改验收判定/历史事实；根与 SDK release notes 一致）。M8N 方案仅设计建议，未实现/未验证，Route A 仍默认，Gate M2 未达成。ds flatten/batch 工具仅主机自测/host-offline precheck 通过；**设备窗结果不写入本批（另行 R128），不得声称任何新设备 PASS/FAIL**。Q69 为主机侧只读安全审计记录，非设备执行授权。f00/f10/C box>1/B 窗口仍阻塞。不写 Gate M2/验收达成；不改旧历史事实。
- **验证（主机/离线）**：`test_xmnpu_dev_verify_gemm_flatten_batch.py` 36/36；`test_xmnpu_gemm_oc_bundle.py` 23/23；`test_xmnpu_guard.py` 214/214；`run_local_tests.py` PASS（FAILS: []）。ds 工具默认 host/offline precheck（不触设备）：`--shape batch` PASS、`--shape flatten` PASS（无未跟踪产物）。`git diff --check` 通过；根/SDK release notes `cmp` 一致。

## 2026-12-29 Round 126：Q64/Q65 Route A stock GEMM OC>64 flatten/batch 主机数值测试+独立复核集成（worktree 本地，host-only）

- **基线/分支**：main `a3abcc0`（R125）；worktree `.worktrees/ice_batch_r126` / `ice/batch-r126`；不 push / 未触设备 / 未改验收判定。
- **cherry-pick（无冲突）**：`d236f44`→`b41fcc5`（Q64：`tools/test_xmnpu_gemm_oc_flatten_batch.py` + `notes/xmnpu-p2-gemm-oc-flatten-batch-tests.md`）；`c8c8229`→`7d5bc45`（Q65 独立复核 `notes/xmnpu-p2-gemm-oc-flatten-batch-review.md`）。
- **事实/边界**：Q64 为主机 interpret/bundle/guard 测试（不改生产代码/guard/合同）：flatten（rank-4 NCHW→Reshape→MatMul，N=128，OC=64/32）宽填充 W=19/pad=1 max_abs 0.000361/0.000274，OC≤64 对照 W=4；batch 3D OC>64 W=16/pad=B 4 变体 max_abs 0.000114–0.000246，OC≤64 对照 W=1；guard 未削弱。Q65 独立复核 PASS（无 P0/P1；P2-1 未声明累加顺序、P2-2 flatten N>1 负例诊断未测）。**flatten/batch 真机执行尚未验证，不宣称 device proven**；R125 已有一条 rank-2 `M=4,K=256,N=128` 单窗 PASS（不扩展为 flatten/batch 真机证明）。不写 Gate M2/验收达成；不改旧历史事实。
- **验证（主机/离线）**：`test_xmnpu_gemm_oc_flatten_batch.py` 34/34；`test_xmnpu_gemm_oc_bundle.py` 23/23；`test_xmnpu_gemm_chunking.py` 67/67；`test_xmnpu_guard.py` 214/214；`run_local_tests.py` 26/26 PASS（35.7s，FAILS: []）；`git diff --check` 通过。

## 2026-12-29 Round 125：Route A stock GEMM OC>64 真机单窗复核链集成（worktree 本地，host-only 集成）

- **基线/分支**：main `6a338cd`（R124）；worktree `.worktrees/ice_batch_r125` / `ice/batch-r125`；不 push / 本轮未触设备 / 未改验收判定。
- **cherry-pick（无冲突）**：`36e5c5d`→`60ff8b1`（Q62 `notes/xmnpu-p2-gemm-route-a-oc-guard-review.md`）；`3d7294c`→`17014e0`（ds 工具/测试/说明：`tools/xmnpu_dev_verify_gemm_oc.py`、`tools/test_xmnpu_dev_verify_gemm_oc.py`、`notes/xmnpu-p2-gemm-route-a-oc-dev-verify.md`）；`ae516fe`→`fbf8b35`（单窗结果 `notes/xmnpu-p2-gemm-route-a-oc-dev-verify-result.md`）；`87197cd`→`297ecd0`（Q63 复核 `notes/xmnpu-p2-gemm-route-a-oc-dev-verify-review.md`）。
- **事实/边界（不重写 R124 历史“仅主机”表述）**：20261229_070000 唯一单窗 PASS：`M=4,K=256,N=128` f16 Route A stock conv 路径（Q61 OC>64 宽填充 W=16）真机单次执行；runner `lock_acquired/sha_verified=true`（`6cccfb7a…`/179896B）、boot_id 前后一致、cleanup ok、无 FROZEN/BLOCKED；`y.bin` 4096B sha `cb417440…`、payload `f36e645d…`；Path C limit `0.086696`，设备 vs f32 逻辑参考 `max_abs=0.001363754`，vs f16 操作数参考 `max_abs=0.000816106`；严格 ULP 诊断 `max=64/>1=97/>2=57`（不达 ≤1–2 ULP，仅诊断口径，不得当验收通过）。Q62 PASS（P2：flatten/batch 数值用例缺口）；Q63 PASS（P2：严格 ULP 口径/attempts 字段）。证据归档主仓 `artifacts/xmnpu/qa/gemm_oc_dev_verify_20261229_070000/`。边界：仅单形状真机证明；flatten/batch OC>64 数值/真机验证待 Q64/后续；K≥8177 split-K 未实现；Route A P1-1/P1-2 仍待用户/lead 裁决，本批不改代码/默认值/验收；不得宣称 Gate M2/通用 GEMM/生产化完成。未触 Q64 的 `test_xmnpu_gemm_oc_bundle.py` 改动与 `notes/xmnpu-p2-gemm-oc-flatten-batch-tests.md`。
- **验证（主机/离线）**：`test_xmnpu_dev_verify_gemm_oc.py` 18/18；`test_xmnpu_gemm_oc_bundle.py` 23/23；`test_xmnpu_guard.py` 214/214（32.740s）；`run_local_tests.py` 26/26 PASS（35.5s，FAILS: []）；`xmnpu_dev_verify_gemm_oc.py --out-dir /tmp/ice_r125_gemm_oc_host` 默认 host/offline precheck PASS（conv_width_pad=1、W=16/OC=128>64）；`git diff --check` 通过。

## 2026-12-29 Round 124：Q60/Q61 Route A GEMM 形状矩阵审计 + stock OC>64 bundle 守卫修复（worktree 本地，host-only）

- **基线/分支**：main `eb99c4d`（R123）；worktree `.worktrees/ice_batch_r124` / `ice/batch-r124`；不 push / 未触设备 / 未改验收判定。
- **cherry-pick（无冲突）**：`d787e71`→`e297978`（Q60 `notes/xmnpu-p2-gemm-route-a-shape-matrix.md`）；`591c43c`→`b57bb37`（Q61：`tools/xmnpu_lowering.py` `_emit_gemm_stock_conv`，OC>64 输入宽度零填充到 align16 后 stock conv 再切回逻辑列；OC≤64 字节不变；超 smem/非方核回落 convgen；`tools/test_xmnpu_gemm_oc_bundle.py` 23/23；`notes/xmnpu-p2-gemm-route-a-oc-guard-fix.md`）。
- **事实/边界**：Q60 发现 stock Route A GEMM 在 `OC=align16(N)>64`（OW=1）触发 bundle guard 失败（E_CONV_GEOMETRY/E_BUNDLE），数值 interpret 仍 PASS；K=8176 接受、K>=8177 拒绝（split-K 未实现）。Q61 仅 host lowering 修复，不放宽 guard/waiver/几何约束；**仅主机仿真，W=1→16 stock 路径尚无真机具体 GEMM 形状验证，不得宣称 device proven/生产化完成/M2 达成**。Route A P1-1/P1-2 口径仍待用户/lead 决策，本批不改验收/`AGENTS.md`/roadmap。
- **验证（主机/离线）**：`test_xmnpu_gemm_oc_bundle.py` 23/23；`test_xmnpu_gemm_chunking.py` 67/67；`test_xmnpu_onnx_matmul_rank2_m.py` 24/24；`test_xmnpu_guard.py` 214/214；`xmnpu_conv_ops.py --check-tpl` 17/17；`run_local_tests.py` 26/26 PASS（35.4s，FAILS: []）；可选附加 matmul_batch 19/19、matmul_b3 30/30、matmul_bcast 37/37、gemm_rank2_m 46/46 PASS；`git diff --check` 通过。

## 2026-12-29 Round 123：Q58/Q59 int8 QLinearMatMul 审计 + per-row a_scale/a_zp fail-closed 集成（worktree 本地，host-only）

- **基线/分支**：main `d09e8f1`（R122）；worktree `.worktrees/ice_batch_r123` / `ice/batch-r123`；不 push / 未触设备 / 未改验收判定。
- **cherry-pick（无冲突）**：`658aa4e`→`69f0b28`（Q58 `notes/xmnpu-p2-qlinearmatmul-int8-audit.md`）；`2f70170`→`c3f2085`（Q59：`tools/xmnpu_int8_ops.py` `_build_qmm` per-row/non-scalar `a_scale/a_zp` fail-closed `E_INT8_OP_UNSUPPORTED`；`tools/test_xmnpu_int8_qmm.py` +4 共 9/9；`notes/xmnpu-int8-qmm-ascale-failclosed.md`）。
- **事实/边界**：Q58 P1（per-row a_scale 编译静默近似）同批由 Q59 fail-closed 收口（非实现 per-row 编译）；标量 `[]`/`[1]`/`[1,1]`/等价标量放行；`b_scale` per-channel、importer 语义路由、数值语义未变；仓内 prepared 两条 int8 模型均标量 a_scale，验收 1 不受影响；per-row a_scale/a_zp 编译路径仍未实现，不得宣称已支持。
- **验证（主机/离线）**：`test_xmnpu_int8_qmm.py` 9/9；`test_xmnpu_int8_graph_compile.py` 16/16；`test_xmnpu_onnx_int8.py` 3/3；`test_xmnpu_int8_qdq.py` 6/6；`run_local_tests.py` 26/26 PASS（35.4s，FAILS: []）；`git diff --check` 通过。

## 2026-12-29 Round 122：Q56/Q57 审计笔记集成 + Route A 文档说明同步（worktree 本地，host-only）

- 基线：`f0ad84a`（R121 本地集成 / `ice/batch-r122` worktree）。按序 cherry-pick 2 个 Qwen 只读审计笔记提交（无冲突）：`f6cbe45`→`36f2815`（Q56 `notes/xmnpu-p2-ab2b-production-gap-refresh.md`，AB2b 生产化差距刷新）+ `c0ef6a0`→`4ba0cfe`（Q57 `notes/xmnpu-p2-gemm-route-a-host-audit.md`，Route A f16 conv GEMM 主机覆盖/差距审计）；两篇笔记同步镜像至 `sdk/xmnpu/notes/`。
- Q57 P1-1/P1-2（仅文档说明，不改代码/CLI 默认值/合同/验收判定）：当前 Route A f32 MatMul 走 CLI 需显式 `--precision f16`（默认 auto/f32 会 exit 3 且诊断清晰）；f16 GEMM route 数值契约采用 Path C 声明的 `atol/rtol=2e-2`（与既有无冲突，不改写旧历史事实/验收判定）。ULP/验收口径仍以 `notes/xmnpu-v1-acceptance.md` 与 `notes/xmnpu-general-compiler-roadmap.md` §0 为准。
- 验证（主机/离线）：`tools/mlvenv/bin/python artifacts/xmnpu/qa/run_local_tests.py` 26/26 PASS（FAILS: []）；`git diff --check` 通过。
- SDK/文档：同步根/SDK README、CHANGELOG、`docs/final-report.md`、`docs/xmnpu-v1.0-release-notes-draft.md`、`notes/xmnpu-toolchain-status.md` §176、`notes/xmnpu-p3-sdk-sync-20261229-r122.md`（+SDK 镜像）；镜像 Q56/Q57 笔记；校准计数。
- 边界：Q56/Q57 为主机/离线只读审计记录，**不纳入 M2/M3/验收 3 或发布就绪结论**；不改验收 PASS/PARTIAL/门禁/阈值/waiver/ULP 口径；未触设备/未 push。详见 `notes/xmnpu-toolchain-status.md` §176、`notes/xmnpu-p3-sdk-sync-20261229-r122.md`。

## 2026-12-29 Round 121：AB2b-W4a Q53-P2 修复 + W4b 设计结论 + Q55 字段假设 批次集成（worktree 本地，host-only）

- 基线：`c45838b`（R120 本地集成 / `ice/batch-r121` worktree）。按序 cherry-pick 3 提交（无冲突）：`ffb068f`（W4a Q53 P2 三项修复，runner/test + `notes/xmnpu-p2-ab2b-w4a-p2fix.md`）→`444b187`、`117de46`（W4b 设计笔记 `notes/xmnpu-p2-ab2b-w4b-design.md`）→`f94d561`、`4be3a1f`（Q55 字段假设 `notes/xmnpu-p2-tma-field-hypotheses.md`）→`e85869f`。
- W4a Q53-P2：runner exit 91/92/93 前置失败回显 `RUNNER_RC` 并区分标签（91→`failed_at=lock`、93→`precheck`、无 RUNNER_RC 且无 LOCK_ACQUIRED→lock；94/95 仍 `remote_runner_sha`；124 超时仍 `runner`/`oob_hang`）；删 `VALID_OUTPUT_BYTES` 与 `classify_output(short_ok)` 死参数；W4a 单测 34→46（健康/boot_id/transition/SHA/锁负例）；不改冻结合同/SHA/waiver。
- W4b 设计：不建议 W4b-full（单节点 dispatch=8+K=8；H1 下 block d 消费 B 行 d..d+7，d≥1 越 8 行 tensor，d=7 读 14336B 超出，无安全 oracle）；M8N 为探针专用/opt-in 生产替代候选（非生产默认，通用 GEMM 默认 Route A；Q105/Q110/Q111）；W4b-lite（dispatch=2+K=2）仅可选机制探针（需新 K=2 ELF/合同、lead 单独批准、不阻塞生产）。
- Q55 字段：B box8 f00=0x10 已被设备验证（与 box1 相同），f00/f10 低字段非 box 行数编码（行数由 plan P3[1] 承载）；f00/f10 语义未解码；C box>1/C_SETUP 零样本；dispatch 行偏移=box 起点行=blockIdx（单位步长，W3/W4a 支持，泛化未证）；H0 已否证、H1/H3 待证；M8N 为探针专用/opt-in 生产替代候选（非生产默认，通用 GEMM 默认 Route A；Q105/Q110/Q111）。
- 验证（主机/离线）：W4a 46/46、W3 30/30、W2 18/18、M8N 16/16、guard 214/214、AB2a 269/269、本地 QA 26/26（FAILS: []）；W4a 生成器 `--check` PASS strict waived=11 且内部 `--no-waiver` 负向 FAIL 11；runner `--check` PASS；旧合同 waiver 未回归（AB2a 11/B8 18/M8N 18/W2 11/W3 11/W4a 11）；W4a 冻结 6 SHA 未变；`git diff --check` 通过。
- SDK/文档：镜像 `sdk/xmnpu/tools/xmnpu_p2_tma_probe_w4a_run.py`、`sdk/xmnpu/tools/test_xmnpu_p2_tma_probe_w4a.py` 与 3 篇新笔记；同步根/SDK README、CHANGELOG、`docs/final-report.md`、`docs/xmnpu-v1.0-release-notes-draft.md`、`notes/xmnpu-toolchain-status.md` §175、`notes/xmnpu-ab2b-probe-ledger.md` §7、`notes/xmnpu-p2-ab2b-compiler-production-gaps.md` §7、`notes/xmnpu-p3-sdk-sync-20261229-r121.md`；校准计数。
- 边界：**W4a PASS ≠ 生产可用 ≠ Gate M2**；M8N 为探针专用/opt-in 生产替代候选（非生产默认，通用 GEMM 默认 Route A；Q105/Q110/Q111）；W4b-full 不建议；W3 PASS/W2 FAIL/C8 仍阻塞；f00-f10 真语义、C box>1、K=8 仍未解；验收 3/4 仍 PARTIAL；未 push/未改验收判定。详见 `notes/xmnpu-toolchain-status.md` §175。

## 2026-12-29 Round 120：AB2b-W4a（dispatch=8、K=1、B box8）实现 + 设备唯一单窗 PASS + Q53 审计 批次集成（worktree 本地，host-only）

- 基线：`b280dff`（R119 本地集成 / `ice/batch-r120` worktree）。按序 cherry-pick 4 提交（无冲突）：`5965ffb`（W4a 实现 5 文件 +3047/-3 与 `notes/xmnpu-p2-ab2b-w4a.md`）、`8cfcbb0`（Q53 安全审计笔记 `notes/xmnpu-p2-ab2b-w4a-safety-audit.md`）、`e8d6391`（W4a §10 设备结果）、`fe37512`（Q54 设备结果与证据独立复核 `notes/xmnpu-p2-ab2b-w4a-result-audit.md`）。
- 设备结果（既有单窗记录，本轮集成未触设备）：AB2b-W4a 单窗 PASS（`20261229_031000`，exit 0，attempts=1、无重试/无变体切换）：`h1_exact`，H1 全 8 行 16384B 逐字节 == expected（`out_full_sha256=66878cb4fcf7f42de1a594bf66d2b97fc77cc1bd937b3c1c59b07b232c3c44f2`），cleanup ok、无 FROZEN；runner SHA 门锁内 fail-closed（缺失 exit 94/不符 exit 95），runner `6cccfb7a…`/179896B 锁内 `sha256sum` 比对（`remote_runner_sha_ok=true`/`recorded_only=false`；缺失 exit 94/不符 exit 95；单一 pin，升级须同步更新）。
- Q53 审计：有条件批准、无 P0；P1 残余（d=7 14336B OOB 读可接受、`device_health` 无型号/版本）；P2 三项非阻断待修（runner exit 91/92/93 未回显 RUNNER_RC 标签误导、`classify_output` 死参数、健康/boot_id 负例未落测试）。
- Q54 复核：无 P0/P1，证据 8 文件+静态产物 6 文件全对、out.bin 独立主机复算逐位一致；低-1 归档路径已在 W4a 笔记 §10 补注，低-2 静态产物为跑前态（非矛盾），Q53 P2 沿用。
- 验证（主机/离线）：W4a 34/34、W2 18/18、W3 30/30、guard 214/214、AB2a 269/269、本地 QA 26/26（49.1s，FAILS: []）；生成器/runner `--check` PASS；旧合同 waiver 未回归（AB2a 11/B8 18/M8N 18/W2 11/W3 11）。
- SDK/文档：新增 `notes/xmnpu-p2-ab2b-w4a.md`（§10 补注归档路径）、`notes/xmnpu-p2-ab2b-w4a-safety-audit.md`、`notes/xmnpu-p2-ab2b-w4a-result-audit.md`、`notes/xmnpu-p3-sdk-sync-20261229-r120.md`，同步 `tools/xmnpu_p2_tma_probe_w4a.py`、`tools/xmnpu_p2_tma_probe_w4a_run.py`、`tools/test_xmnpu_p2_tma_probe_w4a.py`、`tools/xmnpu_guard.py`，并镜像更新 `README.md`、`CHANGELOG.md`（本条）、`docs/final-report.md`、`docs/xmnpu-v1.0-release-notes-draft.md`、`notes/xmnpu-toolchain-status.md`（§174）、`notes/xmnpu-ab2b-probe-ledger.md`（§1.8）、`notes/xmnpu-p2-ab2b-compiler-production-gaps.md`（§6 补记）；计数（commit 前实测）：`tools_top_level_py=350`、`notes_md=479`、`notes_top_level_files=482`；`sdk_xmnpu.tracked count=976 file_bytes=24053942`、`du_bytes=24103118`。
- 边界：**W4a PASS ≠ 生产可用 ≠ Gate M2**；M8N 为探针专用/opt-in 生产替代候选（非生产默认，通用 GEMM 默认 Route A；Q105/Q110/Q111）；W3 PASS/W2 FAIL/C8 仍阻塞；f00-f10/C box>1/K=8（W4b）未解；验收 3/4 仍 PARTIAL；未 push/未改验收判定。详见 `notes/xmnpu-toolchain-status.md` §174。

## 2026-12-28 Round 117：MiMo/TMA/perf 研究笔记集成 + e2e 透传表述同步（worktree 本地，host-only）

- 基线：`b107fd2`（R116 本地集成 / `ice/batch-r117` worktree）。按序 cherry-pick 7 笔记提交（无冲突）：`416b47f`→`16d9a09`（Q36 VoiceAssist 触发链）、`81fc62c`→`0d0a70b`（beam MiMo/Taiyi 运行时）、`3de9b61`→`5f289b9`（beam loader/下载/mimoVlm 深挖）、`2c50d7a`→`a1a27be`（ds MiMo 设备状态只读核查）、`dbbf272`→`9ccfb17`（Q37 P2 TMA 生产化差距审计）、`d3511c3`→`c4aaac3`（Q38 验收 3 性能 A/B 证据审计，源提交消息误标 Q34/内容为 Q38，保留原样）、`302b9fe`→`0132423`（Q39 MiMo 综合报告）。
- 事实边界：MiMo 分析（Q35/Q36/beam runtime/beam loader/ds device/Q39）为独立研究，**不纳入 xmnpu 编译器验收结论**。Q37 为 P2 TMA 缺口清单，不改变 Gate M2 未达成/验收 3 PARTIAL。Q38 审计确认 mnist/googlenet 两窗为协议验证（非受控 A/B；googlenet tileir off/on 差异在噪声内、未控频），验收 3 仍 PARTIAL。
- 陈旧表述修正：`docs/xmnpu-v1.0-release-notes-draft.md` §4 限制 4 与 `tools/xmnpu_perf_ab.py` LIMITATIONS 同步为事实（Q25/main `3ad1cb4` 后 e2e 支持 6 个 `--runner-*` 透传；`xmnpu_p4_queue.py` 仍不透传；perf_ab 仍 host-only）。相关 perf-ab 笔记补充历史/修正说明；根/SDK 镜像同步。
- SDK/文档：新增 `notes/xmnpu-p3-sdk-sync-20261228-r117.md`（根+SDK）；镜像 7 篇新笔记到 `sdk/xmnpu/notes/`；同步 release notes/README/CHANGELOG/perf_ab.py/相关 perf-ab 笔记。
- 测试（主机/离线，mlvenv；worktree 缺 gitignored artifacts 时用主仓只读临时 symlink/副本，跑后清理）：`test_xmnpu_perf_ab.py` 17/17 PASS（0.230s）；`run_local_tests.py` 26/26 PASS（37.08s）；`test_xmnpu_guard.py` 214/214 PASS（11.533s）；`test_xmnpu_p2_gemm_ab2.py` 269/269 PASS（2.111s）；`test_xmnpu_p2_tma_probe_ab2b.py` 17/17 PASS（1.467s）；`test_xmnpu_p2_tma_probe_a_run.py` 12/12 PASS（1.294s）；`xmnpu_p2_tma_probe_ab2b.py --check` PASS；`git diff --check` 通过。
- 计数（commit 前实测，`xmnpu_doc_counts.py --json`）：tools 337、notes 456 / 顶层 459、sdk tracked 930 / 23,006,744 B、disk 930 / 23,006,744 B、du 23,053,260 B（本 worktree 无 ignored artifacts 膨胀）。
- 限制：仅主机/离线；未触设备/adb/su/NPU/重启；不 push；不 ff main。未改 `AGENTS.md`；未改验收 PASS/PARTIAL 判定/门禁/阈值/waiver/ULP 口径；不宣称 M2/M3/验收通过/发布就绪。

## 2026-12-28 Round 116：AB2b-B8 探针 + Q34 golden 复现审计 + Q35 MiMo 资产清单（worktree 本地，host-only）

- 基线：`52bde77`（R115 后 main / `ice/batch-r116` worktree）。按序 cherry-pick：`e5df020`+`d199798`（ds `p2-ab2b-b8`）→`7631903`/`311429e`；`2a5f1bc`（qwen `v1-golden-repro-audit`）→`b19e952`；`ce0d60a`（qwen `mimo-assets-inventory`）→`3106f99`。无冲突；未 ff main/未 push。
- AB2b-B8（受控单窗探针，**M2 仍未达成**）：新增/同步 `tools/xmnpu_p2_tma_probe_ab2b.py`、`tools/xmnpu_p2_tma_probe_ab2b_run.py`、`tools/test_xmnpu_p2_tma_probe_ab2b.py`、`tools/xmnpu_guard.py`（合同登记）与 `notes/xmnpu-p2-ab2b-b8-implementation.md`（根+SDK）。记录事实：B 窗口 `[0x8000,0xC000)`、B TMA `512,8,1` box 0x4000 B、K=8、192 words/1536 B、`dispatch=1`；`C[0,:]` 前 2048 B 与 oracle 逐字节匹配；`C[1..7,:]` undefined；`f00/f10` 未解码。证据由 lead 复制在主仓 `artifacts/xmnpu/qa/ab2b_b8_evidence_20261228_225426/`（gitignored，本轮未复跑）。
- Q34：`notes/xmnpu-v1-golden-repro-audit.md`（根+SDK）——27 个 `models/golden/*.npz` gitignored 但生成脚本已跟踪，`mnist`/`densenet121` 逐位复现（整文件 SHA-256 一致）；缺口为版本钉住/文档。
- Q35：`notes/xmnpu-mimo-xiaoai-assets-inventory.md`（根+SDK）——MiMo/超级小爱 APK 本地资产清单；**独立研究记录，不纳入编译器验收结论**。
- 测试（主机/离线，mlvenv + 只读临时 symlink 后清理）：`xmnpu_p2_tma_probe_ab2b.py --check` PASS；`test_xmnpu_p2_tma_probe_ab2b.py` 17/17；`--emit` 两次确定性一致；`xmnpu_guard.py plan --no-waiver .../tma_ab2b_b8_m8k8n512.xkg` FAIL(exit=1, 18 ISA_CTRL/ISA_SYNC_UNVERIFIED)；`test_xmnpu_guard.py` 214/214；`test_xmnpu_p2_gemm_ab2.py` 269/269；`test_xmnpu_p2_tma_probe_a.py` 17/17；`test_xmnpu_p2_tma_probe_a_run.py` 12/12；`test_xmnpu_guard_gemm_v5_registry.py` 7/7；`test_xmnpu_guard_v5safe_registry.py` 6/6；`artifacts/xmnpu/qa/run_local_tests.py` 26/26 PASS（37.7s，FAILS:[]）。
- 限制：仅主机/离线；未触设备/adb/su/NPU/重启；不 push；不 ff main。未改 `AGENTS.md`；未删 `sdk/xmnpu/tools/README.md`/`CHANGELOG.md`。不得写 device proven（AB2b-B8 为既有单窗证据）；不改变验收 PASS/PARTIAL 判定/门禁/阈值/waiver/ULP 口径；不把验收 3/4 PARTIAL 改为 PASS；不宣称 M2/M3/验收通过/发布就绪。

## 2026-12-28 Round 115：Q29/Q32/ds mnist+googlenet perf notes + Q33 发布包 dry-run 审计（docs/notes-only，host-only）

- 基线：`3ad1cb4`（R114 后 main / `ice/batch-r115`）；cherry-pick `d6b1901`(Q32)→`c894026`、`25faa5b`(ds mnist)→`2e3c008`、`87b7144`(ds googlenet)→`dd3f932`、`a131d72`(Q33)→`8a10425`，无冲突。`9772c3f`(Q29)/`f07d602`(Q30) 已在 main（R112/R113）跳过；**Q31 `9b95e5e` 被 Q32 取代**，未单独 cherry-pick。
- 纳入：`notes/xmnpu-v1-perf-ab-host-prep.md`、`notes/xmnpu-v1-perf-ab-mnist.md`（R1c base-vs-base 单窗协议验证；非验收 3）、`notes/xmnpu-v1-perf-ab-googlenet.md`（f16 tileir off/on 8 runs exit0、sha 相同、timed n=3 中位 +1.01% 重叠/未控频；非退化/提升/验收 3 PASS）、`notes/xmnpu-v1-release-bundle-dry-run.md`（P0 none；P1 6+3 镜像滞后已修；P2 payload-dumper-go 无关文件待决）；`notes/xmnpu-v1-perf-ab-protocol.md`/`notes/xmnpu-v1-release-readiness-checklist.md`（R115 注记）/`docs/xmnpu-v1.0-release-notes-draft.md` 事实刷新（不宣称验收 3 完成/验收通过/发布就绪）。
- Q33 P1 修复：SDK 镜像补齐 6 diff（`xmnpu_compile.py`/`xmnpu_lowering.py`/`test_xmnpu_fsr402_scale.py`/`test_xmnpu_int8_qadd.py`/`test_xmnpu_onnx_argmaxmin.py`/`test_xmnpu_onnx_gather_k64.py`）+ 3 缺失笔记（`xmnpu-p2-reduce-anyd-optin.md`、`xmnpu-p2-tma-loop-decision.md`、`xmnpu-p4-device-rerun-20261228.md`）+ release draft 镜像。
- 测试（主机/离线，mlvenv + 只读临时 symlink 后清理）：QA 26/26 PASS（34.75s）；`test_xmnpu_doc_counts.py` 18/18 PASS；`git diff --check` 通过。
- 计数（commit 前实测）：tools 334、notes 444 / 顶层 447、sdk tracked 916/22742212 B、disk 924/22856211 B、du 22902359 B（disk/du 含本地未跟踪项；commit/ff 后以 main 实测为准）。
- 限制：仅主机/离线；未触设备/adb/su/NPU/重启；不 push。未改 `AGENTS.md`；未删 `sdk/xmnpu/tools/README.md`/`CHANGELOG.md`（payload-dumper-go 无关，待决）。不得写 device proven；不得把验收 3/4 PARTIAL 改为 PASS；不得宣称 M2/M3/验收通过/发布就绪。

## 2026-12-28 Round 114：Q25 e2e 安全 runner 参数透传（--runner-*）（host-only）

- 基线：`fd551b8`（R113 后 main / `ice/batch-r114`）；cherry-pick `80297ee`（Q25，分支 `qwen/v1-e2e-runner-flags`，基底 `532a825`）→ `51ac5db`，无冲突。
- 纳入：`tools/xmnpu_e2e_model.py` 新增安全 `--runner-*` 子集（`--runner-timing/--runner-iters/--runner-reuse/--runner-frames/--runner-reuse-stream/--runner-quiet`，固定顺序、`_runner_extra_args` 校验非法组合，`--in-list` 重写保留，默认 runner_args/默认参数不变；风险 flag 未放开）；`tools/test_xmnpu_e2e_model.py` +5 项；`notes/xmnpu-e2e-runner-flags.md`。
- 测试（主机/离线，mlvenv + TMPDIR=$PWD/.tmp on /vol1；只读临时 symlink/补丁副本跑后清理）：`test_xmnpu_e2e_model.py` 34/34 PASS；QA 26/26 PASS（88.55s）；`--help` 显示 runner flags 且默认行为核验通过；`git diff --check` 通过。
- 文档/SDK：新增 `notes/xmnpu-p3-sdk-sync-20261228-r114.md`（根+SDK 镜像）；同步更新根/SDK `README.md`、`CHANGELOG.md`、`notes/xmnpu-toolchain-status.md` §168、`notes/xmnpu-v1-acceptance.md` 顶部 Round114 事实注（不改验收判定/阈值/waiver/ULP 口径）；e2e 工具/测试/笔记根↔SDK 字节一致。
- 限制：仅主机/离线；未触设备/adb/su/NPU/重启；不 push；不 rebase 源分支。未改 `AGENTS.md`；未改 `docs/xmnpu-v1.0-release-notes-draft.md`。不得写 device proven；不得把验收 3/4 PARTIAL 改为 PASS；不得宣称 M2/M3 达成。

## 2026-12-28 Round 113：P4 dev-verify GEMM→stock 1×1 conv + Q30 发布说明草案事实更新（host-only）

- 基线：`3305dde`（R112 后 main / `ice/batch-r113`）。按序 cherry-pick 2 提交（无冲突，内容不改）：`f07d602` → `aa14473`（Q30 发布说明草案事实更新，仅 `docs/xmnpu-v1.0-release-notes-draft.md`，本轮不额外改写）；`57c4170` → `600f71f`（P4 dev-verify，分支 `ds/p4-dev-verify-gemm-conv`）。
- 纳入（P4 dev-verify）：`tools/xmnpu_dev_verify_gemm_conv.py`、`tools/test_xmnpu_dev_verify_gemm_conv.py`、`notes/xmnpu-dev-verify-gemm-conv.md`。证据性质（不升级）：**单窗本地证据**（M=4,K=64,N=32 f16、1 节点 stock conv、1 次真机执行；f16-operand 参考 127/128 逐位、max 1 ULP；对 f32-logical 参考 16/128 >2 ULP；§5 atol/rtol gate 通过，非 ULP-bound；不代表全模型/其他形状/convgen 分块/性能）；证据在 worktree ignored `artifacts/xmnpu/dev_verify_gemm_conv/`（不入库）；本轮未复跑/未触设备，**不得写 device proven**。
- 测试（主机/离线，mlvenv + TMPDIR on /vol1；只读临时 symlink/补丁副本跑后清理）：`test_xmnpu_dev_verify_gemm_conv.py` 15/15 PASS（4.238s）；`artifacts/xmnpu/qa/run_local_tests.py` 26/26 PASS（92.79s）；`git diff --check` 通过。
- 文档/SDK：新增 `notes/xmnpu-p3-sdk-sync-20261228-r113.md`（根+SDK 镜像）；同步更新根/SDK `README.md`、`sdk/xmnpu/CHANGELOG.md`、`notes/xmnpu-toolchain-status.md` §167、`notes/xmnpu-v1-acceptance.md` 顶部 Round113 事实注（不改验收判定/阈值/waiver/ULP 口径）；dev-verify 工具/测试/笔记根↔SDK 字节一致。
- 限制：仅主机/离线；未触设备/adb/su/NPU/重启；不 push；不 rebase 源分支。未改 `AGENTS.md`；`docs/xmnpu-v1.0-release-notes-draft.md` 仅随 Q30 带入，无额外改写。不得把验收 3/4 PARTIAL 改为 PASS；不得宣称 M2/M3 达成。

## 2026-12-28 Round 112：P2-TMA-Probe-A 候选A + QA 复现预检工具 + Q29 发布就绪清单（host-only）

- 基线：`6b243c9`（R111 后 main）；分支 `ice/batch-r112`，无冲突 cherry-pick 6 提交（作者保留）。
- 纳入（ds `p2-tma-probe-a`，`a09b808/a3cb557/ed1b6a5` → `8a6fbfc/7c22673/b47ac07`）：P2-TMA-Probe-A 候选 A 离线探针/静态合同（`tools/xmnpu_p2_tma_probe_a.py`、`tools/test_xmnpu_p2_tma_probe_a.py`、`notes/xmnpu-p2-tma-probe-a.md`）、单窗 runner+离线测试（`tools/xmnpu_p2_tma_probe_a_run.py`、`tools/test_xmnpu_p2_tma_probe_a_run.py`）、`tools/xmnpu_guard.py`/`tools/test_xmnpu_guard.py` 登记与测试；note 中真机单窗 PASS 为源提交既有记录，本轮未复跑。
- 纳入（Qwen `v1-qa-repro`，`467217b/82c5ce5` → `70de2fb/e9eaeb8`）：`tools/xmnpu_qa_repro.py`（只读 11 项夹具依赖预检，`--print-setup` 仅打印建议）、`tools/test_xmnpu_qa_repro.py`（44 项）、`notes/xmnpu-qa-reproducibility.md` §9。
- 纳入（Qwen `v1-release-readiness`，`9772c3f` → `9ad333f`）：`notes/xmnpu-v1-release-readiness-checklist.md`（只读审计，不改验收口径/发布结论）。
- 测试（主机/离线，mlvenv + TMPDIR on /vol1；临时只读 symlink/补丁副本跑后清理）：probe_a 17/17、probe_a_run 12/12、guard 214/214（failures=0 errors=0）、gemm_ab2 269/269、qa_repro `--smoke-main-repo --fixtures-root <主仓>` 44/44、`artifacts/xmnpu/qa/run_local_tests.py` 26/26 PASS 35.6s。
- 限制：未触设备/adb/su/NPU/重启；不 push；不得写 device proven；未改 `AGENTS.md`、`docs/xmnpu-v1.0-release-notes-draft.md`、验收 PASS/PARTIAL 判定/阈值/waiver。

## 2026-12-28 Round 111：P2 GEMM/MatMul 扩形+预算工具 + P2 TMA 设备证据 + v1.0 发布说明草案 + Q26 文档审计（host-only）

- 集成（`ice/batch-r111`，基线 `c648143`=R110）：按顺序 cherry-pick 4 提交无冲突 → `b4c18f0`←`23c6441`←`a83bdf8`←`55f2e3a`（源 6ca16ad/61ad03d/bc06e24/7d76bf3）。
- P2 GEMM/MatMul（主机/离线，无新 kernel/ELF/guard/preflight/阈值/默认行为）：`tools/xmnpu_convgen.py` 新增 `gemm_f16_limits()`、balanced OC 分块（默认 greedy 字节不变）、`_gemm_wrap_error`（GEMM 上下文+0x80000+限额）；`tools/xmnpu_lowering.py` rank-2 M>1 溢出与批量 MatMul per-batch 溢出落到既有 convgen row/OC 分块（`oc_chunk_policy="balanced"`），M==1 保持旧 flatten；K>=8177 清晰拒绝。新增 `tools/xmnpu_p2_gemm_budget.py`、`tools/test_xmnpu_gemm_chunking.py`、`notes/xmnpu-p2-gemm-shapes.md`、`notes/xmnpu-p2-gemm-budget-report.md`。
- P2 TMA 证据（只读/笔记）：`notes/xmnpu-p2-tma-device-evidence.md`；`notes/xmnpu-p2-gemm-ab2b.md` 更新（AB2b 仍阻塞）。
- Q24/Q26 文档（只读/草案）：`docs/xmnpu-v1.0-release-notes-draft.md`（草案，未获发布批准）；`notes/xmnpu-v1-docs-consistency-audit.md`（8 项问题）。
- 测试（主机，TMPDIR=/vol1，worktree 夹具只读临时 symlink 后清理）：QA 26/26 PASS 40.0s；convgen 43/43；gemm_chunking 67/67；gemm_rank2_m 46/46；matmul_rank2_m 24/24；matmul_batch 19/19；gemm_transa 63/63；gemm_transa_dynamic 23/23（max_err=0.006886）；layernorm_ncl1d 82/82；lowering 311 passed 0 failed。
- 文档/计数：Q26 P5 校准 acceptance Round109 计数 417/420/880→418/421/881（532a825 实测）；本轮同步后 worktree 实测：tools 325、notes 431 / 顶层 434、sdk tracked 893（commit 前 tracked 基线，本批新增 sdk 文件 commit 后将增加；disk/du 含本地未跟踪项）。根↔SDK 同步（字节一致）：convgen/lowering/预算工具+测试+4 笔记+R111 同步记录+README/CHANGELOG/acceptance/status；sdk README 保留历史头部。
- 限制：仅主机/离线；未触设备/adb/su/NPU/重启；不 push；不得写 device proven。AB2b 仍阻塞；Q24 草案未获发布批准。验收口径/证据结论不变（Path C）。

## 2026-12-28 Round 110：Q18 LayerNorm NCL1d + P3 preflight budget=0 + 契约测试 + P4 矩阵/设备审计/性能协议+工具 批次集成与文档/SDK 同步（host-only）

- **Round 110（`ice/batch-r110`，基线 `532a825` = Round 109；保留 Round80–R109 全部内容）**：按顺序 cherry-pick 7 提交（1 处冲突）→ `adcc5a8`←`88e6f80`←`9697c0b`←`d77bbc3`←`35ae838`←`3cea7da`←`dd544fa`（源 aec83ec/bc4cbfc/2da7ef1/c9c55c7/ab50f39/83c9905/66018fa）。冲突仅 `tools/test_xmnpu_runner_preflight.py`（Q19 budget=0 语义测试 vs P3 源码契约/边界/split-segments 测试）——两侧全部保留，未改生产语义/阈值/默认行为。无新 kernel/ELF/runtime/plan ABI/guard/阈值/默认行为/模型注册表结论改动。
- **Q18（P1，主机 lowering，Stage A）**：rank-3 NCL `[N,C,L]` LayerNormalization（f16 静态，axis=1/尾轴归约）+ rank-1 `[L]` 位置偏置广播支持（`tools/xmnpu_onnx_importer.py` 归约轴/校验、`tools/xmnpu_lowering.py` ncl1d 广播物化+上下文、`tools/xmnpu_ops.py` D==1 reduce dst_row 步长修复）；`tools/test_xmnpu_onnx_layernorm_ncl1d.py` **82/82 PASS**；回归 conv1d 13/0、bn1d 41/0、gap1d 111/0、conv1d_batch 19/0、ncl1d_act 23/0、ncl1d_bcast 35/0、ncl1d_bcast_pos 40/0、ncl1d_maxmin 80/0、ncl1d_resize 36/0、ncl1d_softmax 25/0、ncl1d_softmax_axis2 32/0。**仅主机 interpret 对拍，未真机验证。**
- **Q19（P3）**：`tools/xmnpu_runner_preflight.py` 将 `reuse_fd_budget<=0` 视为“未设置”（对齐 runner，走 rlimit/默认回退）；负值→`fd_budget.invalid`。测试 `tools/test_xmnpu_runner_preflight.py` **21 PASS**（含 0 语义 + 源码契约/边界/split-segments）。
- **P3 契约测试**：`tools/test_xmnpu_runner_preflight.py`/`test_xmnpu_kgraph_runner_lifecycle.py`(4/4)/`test_xmnpu_kgraph_bundle.py`(53 passed 0 failed)/`test_xmnpu_p3_split_contract.py`(16/16)+`test_xmnpu_p3_autosplit.py`(16/16)+guard advisory(4/4)；`notes/xmnpu-p3-split-contracts.md`。阈值语义不变。
- **Q20/Q21/Q22（P4 离线审计/协议）**：`notes/xmnpu-v1-release-matrix.md`（基于 243a8f7/R109 前审计口径，集成时点 532a825+本批，不伪造更新）、`notes/xmnpu-host-only-device-verify-audit.md`、`notes/xmnpu-v1-perf-ab-protocol.md`（未执行）。无新设备证据。
- **Q23（P4 工具）**：`tools/xmnpu_perf_ab.py` + `tools/test_xmnpu_perf_ab.py` **17/17 OK** + `notes/xmnpu-perf-ab-tool.md`（离线报告工具，未实测性能）。
- **本地适配**：Q18 扩展 rank-1 `[L]` 位置偏置后，bcast/maxmin 各 1 条“`C==L` rank-1 fail-closed”负例改为正向接受断言（与 Q18 语义一致）；`C!=L` fail-closed 保留。
- **测试（主机）**：QA **26/26 PASS 36.1s**；preflight 21；autosplit 16/16；P3 契约如上；LayerNorm 82/82 + NCL1d 回归全绿；perf_ab 17/17；lowering **311 passed 0 failed**；IR **36/36**。夹具主仓只读临时 symlink，跑后清理。
- **文档/SDK**：新增 `notes/xmnpu-p3-sdk-sync-20261228-r110.md`（根+SDK 镜像）；更新根/SDK `README.md`、`CHANGELOG.md`、`notes/xmnpu-toolchain-status.md` §164、`notes/xmnpu-v1-acceptance.md` 顶部 Round110 注（事实性，不改验收口径）、`notes/xmnpu-p4-doc-count-tool.md`；Q18/Q19/P3/Q23 tools+tests+7 源笔记根↔SDK `cmp` 字节一致。
- **计数（worktree 实测，`tools/xmnpu_doc_counts.py --json`）**：`tools_top_level_py=323`、`notes_md=426`、`notes_top_level_files=429`；`sdk_xmnpu.tracked count=881 file_bytes=22060033`、`sdk_xmnpu.disk count=893 file_bytes=22206511`、`sdk_xmnpu.du du_bytes=22250851`（disk/du 含本地未跟踪项，仅 tracked 为 git 口径；commit/ff 后以 main 实测为准）。
- **限制**：仅主机/离线，未触设备/adb/su/NPU/重启；不 push；**不得写 device proven**；Q20/Q21/Q22 为审计/协议笔记（无新设备证据），Q23 未实测性能。验收口径/证据结论不变（Path C：验收 2 PASS、验收 3/4 PARTIAL；Gate M1 PASS、M4 项1 PASS 项2/3/4 PARTIAL；真实模型真机 17 = 15 f16 + 2 int8；5 合成非 CNN 单列；tinyyolov3 非目标）。

## 2026-12-28 Round 109：Q16/Q17 NCL1d maxmin+softmax(axis=2) + P2 codegen/row_fallback/TMA evidence + P3 runner audit 批次集成与文档/SDK 同步（host-only）

- 源提交按序 cherry-pick（基线 `243a8f7`，分支 `ice/batch-r109`）：`25a3872`←`1913df8`←`3b5965b`←`7243d2a`←`da680a5`←`748711b`←`a0135b8`（源 86d3f3f/6d1d8e6/f77b802/bb0a55b/9e941e4/4ca4125/9b79ceb），无冲突；diff vs `243a8f7` 恰 12 files +2289/-26；IR registry 87、`LOWERING_OPS` 49 不变；无新 kernel/ELF/runtime/plan ABI/guard/preflight/阈值/默认行为/模型注册表结论改动。
- **Q16**（`a0135b8`）：rank-3 NCL `[N,C,L]` f16 逐点 Max/Min 已由既有通用 `_lower_elementwise` 路径覆盖，**无 lowering 代码改动**；新增 `tools/test_xmnpu_onnx_ncl1d_maxmin.py`（80/80 PASS，max err numpy=0.010704 / onnx=0.010702，ATOL=2e-2）与 `notes/xmnpu-p1-ncl1d-maxmin.md`；覆盖同 shape 动态 NCL operand、标量/`[C,1]`/`[1,C,1]`/`[C,L]`/`[1,C,L]`/`[1,1,L]`/`[N,C,1]`(N>1) 常量广播、variadic 3 输入、Conv1d→Max/Min→Relu/Add/BN1d 链、非对齐 C padding 零填充（`pad_absmax=0.0`）、负例 fail-closed 与 rank-4/rank-3 NLC/rank-2 回归；仅主机 Stage A interpret 对拍，未真机验证。
- **Q17**（`748711b`）：`tools/xmnpu_lowering.py` rank-3 NCL Softmax `axis=2`/`-1`（长度轴 L）——`_lower_softmax_ncl_axis2`：per-(n,c) `copy2d` 跨步收集到连续 scratch `[N*C,cpL]` → `softmax_f16(rows=N*C,cols=L,cp=cpL)`（max-shift+exp clamp）→ per-(n,c) `copy2d` 跨步写回 physical `[N,1,L,Cp]`；`_copy2d` 新增可选 `out_bytes`（零初始化输出）；NCL 分支 `axis==2` 分派，`axis==1`（C）既有路径不变；未新增 kernel/ELF/plan ABI。fail-closed：`axis=0`(N)→`E_LOWERING`、越界 axis→`E_ATTR_VALUE`/`E_LOWERING`、超限 `rows=N*C>60000`/`cols=L>65535`/`Cp>65535`/`rows>32768`；NLC rank-3 `axis=2`/rank-2/4/5 不变。新增 `tools/test_xmnpu_onnx_ncl1d_softmax_axis2.py`（32/32 PASS，max err 0.001510）与 `notes/xmnpu-p1-ncl1d-softmax-axis2.md`；`tools/test_xmnpu_onnx_ncl1d_softmax.py` 更新（25/25 PASS，含 axis=2 正例与原 axis=1 回归）。仅主机/离线，未真机验证。
- **P2/P3 离线证据（无代码行为变更）**：`da680a5` `notes/xmnpu-p2-codegen-audit.md`（TileIR/row_fallback/TileGen/alu_loop_v1/tma_loop_v1(冻结)/convgen/reduce_anyd_v1/guard 准入能力矩阵与 Gate M2 差距）；`7243d2a` `tools/test_xmnpu_p2_rowfallback_gc_evidence.py`（PASS 3 cases, 0 failures，GC wrapper 结构一致性/guard/preflight SHA 登记一致，GC wrapper 本体 device NOT RUN/证据映射 only）+ `notes/xmnpu-p2-rowfallback-closure.md`；`3b5965b`/`1913df8` `tools/check_xmnpu_p2_tma_field_evidence.py`（`ok=true, required_sources=16, ab2a_elf_sha256=7cca64e1..., ab2a_plan_sha256=ac50c5c5..., runner_has_tma_desc_builder_only=true, f00_f10_semantics_decoded=false, b_box8_derivable_from_repo_evidence=false, ab2b_blocked=true`，AINR 样本仍不可审计）+ `notes/xmnpu-p2-tma-field-evidence.md`；`25a3872` `notes/xmnpu-p3-runner-audit.md`（runner R2/R1/R1c/cache-flush 能力/缺口/根因证据链，既有证据复述非本轮真机复测）。
- 测试/回归（主机/离线，全部 RC=0）：maxmin 80、softmax_axis2 32、softmax 25、lowering 311、IR 36（2.18s）、p2_rowfallback_gc_evidence PASS 3 cases、tma checker ok、conv1d 13、conv1d_batch 19、ncl1d_act 23、transpose_ncl1d 78（MAX_ERR=0.017662）、`artifacts/xmnpu/qa/run_local_tests.py` **26/26 PASS, total 36.5s, FAILS: []**（fixtures 临时只读 symlink 后清理）。计数（最终 main 实测，`tools/xmnpu_doc_counts.py --json`）：根 tools 319、根 notes 418 / 顶层 421 文件、sdk tracked 881 files（+11：4 新工具/测试 + 7 新 notes 镜像）；字节见 `notes/xmnpu-p3-sdk-sync-20261228-r109.md` §5。
- 镜像同步（根↔sdk/xmnpu，`cmp` 字节一致）：`tools/xmnpu_lowering.py`、`tools/test_xmnpu_onnx_ncl1d_maxmin.py`、`tools/test_xmnpu_onnx_ncl1d_softmax.py`、`tools/test_xmnpu_onnx_ncl1d_softmax_axis2.py`、`tools/check_xmnpu_p2_tma_field_evidence.py`、`tools/test_xmnpu_p2_rowfallback_gc_evidence.py`、`notes/xmnpu-p1-ncl1d-maxmin.md`、`notes/xmnpu-p1-ncl1d-softmax-axis2.md`、`notes/xmnpu-p2-codegen-audit.md`、`notes/xmnpu-p2-rowfallback-closure.md`、`notes/xmnpu-p2-tma-field-evidence.md`、`notes/xmnpu-p3-runner-audit.md`、`notes/xmnpu-p3-sdk-sync-20261228-r109.md`、`notes/xmnpu-toolchain-status.md`、`notes/xmnpu-v1-acceptance.md`、`notes/xmnpu-p4-doc-count-tool.md`、`README.md`、`sdk/xmnpu/README.md`、`sdk/xmnpu/CHANGELOG.md`。
- 仅主机/离线，未触设备/adb/su/NPU/重启；不 push；不得写 device proven；验收口径与结论不变（Path C）。

## 2026-12-28 Round 108：Q15 P1 rank-3 Transpose NCL `[N,C,L]` ↔ NLC `[N,L,C]`（`perm=[0,2,1]`）零拷贝逻辑重标注集成与文档/SDK 同步（host-only）

- 源分支 `qwen/transpose-ncl1d @ 414f3f7`（基线 `e2df43f` = Round 106 同步提交，未含 R107 同步），仅 cherry-pick `414f3f7` → `840a0fb`（4 files +616/-3，与 R107 无冲突，未带源分支基线历史）；Round108 测试适配 `480ae98`（`tools/test_xmnpu_onnx_gmp1d.py` +33/-14：旧负例 `neg rank3 swap view` 随 Q15 失效，改为同位置正例数值校验，76/76）；代码/测试 diff vs `0ffa1d7` 恰 5 files +649/-17（`tools/xmnpu_lowering.py` +77、`tools/test_xmnpu_lowering.py` +6/-3、新建 `tools/test_xmnpu_onnx_transpose_ncl1d.py` 420 行（78 项）、`tools/test_xmnpu_onnx_gmp1d.py` +33/-14、新建 `notes/xmnpu-p1-ncl1d-transpose.md` 113 行）；IR registry 87、`LOWERING_OPS` 49 不变；无新 kernel/ELF/runtime/plan ABI/guard/preflight/阈值/默认行为改动。
- `tools/xmnpu_lowering.py`：`Transpose` rank-3 **NCL ↔ NLC** `perm=[0,2,1]` 零拷贝逻辑重标注（NCL 物理 NHWC `[N,1,L,Cp]` 与 NLC 物理 `[N,L,Cp]` 逐字节相同，仅改写 ready 元数据）；新增 `_transpose_ncl_to_nlc`/`_transpose_nlc_to_ncl` 助手，`_lower_transpose` 三处早退接线，`stats["transpose_ncl_nlc"]`；NLC→NCL 输出 NHWC `[N,1,L,Cp]`，NCL→NLC 输出 linear `[N,L,Cp]`；rank-4/rank-2 Transpose 与既有路径逐字节不变。
- fail-closed：NLC 输入非 `perm=[0,2,1]`（`[2,1,0]`/`[1,2,0]` 等）、非 f16、动态 shape、rank-4 配 rank-3 perm 等 → `E_LOWERING`/`E_DTYPE`/`E_DYNAMIC_SHAPE`。
- 重要限制：仅 rank-3、仅 `perm=[0,2,1]`、仅 f16 静态；零拷贝依赖 NCL/NLC 物理布局不变量；仅主机 lowering（`interpret` 对拍），未真机验证，不得写 device proven。
- 测试/回归：`tools/test_xmnpu_onnx_transpose_ncl1d.py` **78/78 PASS**（最大误差 0.017662）；`tools/test_xmnpu_lowering.py` 311/311（`transpose_nlc_nonlast_rejected` 改为 `perm=[2,1,0]`）；`tools/test_xmnpu_onnx_gmp1d.py` 76/76；主机回归 **38 测试脚本 + py_compile + QA 26/26 全 RC=0**（TMPDIR `.tmp_flash_r108`，QA 38.1s）；计数：根 tools 315、根 notes 410 / 顶层 413 文件、sdk tracked 870 files（+3：新测试 + p1-ncl1d 笔记 + 同步记录）；字节见 `notes/xmnpu-p3-sdk-sync-20261228-r108.md` §6。
- 镜像同步：`sdk/xmnpu/tools/xmnpu_lowering.py`、`sdk/xmnpu/tools/test_xmnpu_lowering.py`、`sdk/xmnpu/tools/test_xmnpu_onnx_gmp1d.py`、`sdk/xmnpu/tools/test_xmnpu_onnx_transpose_ncl1d.py`（新）、`sdk/xmnpu/notes/xmnpu-p1-ncl1d-transpose.md`（新）、`sdk/xmnpu/notes/xmnpu-p3-sdk-sync-20261228-r108.md`（新）、`sdk/xmnpu/notes/xmnpu-toolchain-status.md`、`sdk/xmnpu/notes/xmnpu-v1-acceptance.md`、`sdk/xmnpu/notes/xmnpu-p4-doc-count-tool.md`、`sdk/xmnpu/README.md`、`sdk/xmnpu/CHANGELOG.md`；与根文件 `cmp`/`diff` 字节一致。
- 仅主机/离线，未触设备/adb/su/NPU/重启；不 push；不得写 device proven；验收口径与结论不变（Path C）。

## 2026-12-28 Round 107：Q14 P1 rank-4 NCHW `[N,C,H,W]` Pad 主机 lowering 扩展 `mode=edge` 与 `constant_value!=0`（仅空间 H/W）集成与文档/SDK 同步（host-only）

- 源分支 `qwen/pad-rank4` 提交 `5cf5bbb`（基于 `74ab676` = Round 105 校准提交，未含 R106 同步），仅 cherry-pick `5cf5bbb` → `0574cfc`（与 R106 无冲突，未带源分支基线历史）；Round107 测试适配 `216e5f3`（`tools/test_xmnpu_onnx_pad1d_modes.py` +14/-11：旧 rank-4 edge/nonzero 整体拒绝负例改为 N pad（edge）/C pad（nonzero）两类 `E_LOWERING` 负例并修正输出 shape）；代码/测试 diff vs `e2df43f` 恰 6 files +620/-23（`tools/xmnpu_lowering.py` +51/-5、`tools/xmnpu_ops.py` +84、`tools/test_xmnpu_lowering.py` +8/-7、新建 `tools/test_xmnpu_onnx_pad_rank4_modes.py` 378 行（49 项）、新建 `notes/xmnpu-p1-pad4d-modes.md` 85 行、`tools/test_xmnpu_onnx_pad1d_modes.py` +14/-11）；IR registry 87、`LOWERING_OPS` 49 不变；无新 kernel/ELF/runtime/plan ABI/guard/preflight/阈值/默认行为改动。
- `tools/xmnpu_lowering.py`：`_lower_pad` rank-4 NCHW 分支扩展 `mode="edge"`（仅空间 H/W，N/C pad 必须 0）：调用 `xmnpu_ops.pad_edge(...)`，N/C pad≠0 → `E_LOWERING`；`mode="constant"` 且 `constant_value!=0`（仅空间 H/W，N/C pad 必须 0）：`_materialize_scalar(cvf, OH*OW*Cp)` 常量缓冲，逐 N 用 copy2d 填上/下/左/右四个空间条带，内部有效区由既有 copy2d 拷贝，通道 padding 保持 0，非有限 cv → `E_LOWERING`；`constant_value==0`/`reflect` 与 rank-4 既有 zero-init copy2d 路径逐字节不变；rank-3 NCL 分支（R106）未触碰。
- `tools/xmnpu_ops.py`：新增主机 interpret 原语 `pad_edge_f16`（`OPS` 注册/`expand_ir` 分发/`pad_edge` helper/`_edge_map(nd,out_len,dim,left)=clamp(o-left,0,dim-1)`/`_expand_pad_edge` 复用既有 gather 列块 K≤32 + copy2d），要求 C%8==0；不入设备 ELF。
- fail-closed：edge/cval 带 N/C pad、非有限 cv → `E_LOWERING`；负 pads → importer `E_ATTR_VALUE`；mode=linear/其他、reflect 带 N/C pad、rank-5、非 f16、动态 shape 结构化拒绝（`E_LOWERING`/`E_ATTR_VALUE`/`E_SHAPE_INFER`/`E_DTYPE`）。
- **重要限制**：ONNX opset 13–17 不接受 `constant_value` 属性（onnx 1.24.0 checker 与 importer `check_attrs(("mode","pads","value"))` 均拒绝），非零常量须用 cv 输入（input 2）或 legacy `value` 属性且 `use_checker=False`；仅 H/W 轴（N/C pad 必须 0）、正 pad、静态 f16；仅主机 lowering（`interpret` 对拍），未真机验证，不得写 device proven。
- 测试/回归：`tools/test_xmnpu_onnx_pad_rank4_modes.py` **49/49 PASS**（最大误差 0.000976562；纯 pad 0）；`tools/test_xmnpu_lowering.py` 311/311；`tools/test_xmnpu_onnx_pad1d_modes.py` 120/120（0.009470）；`tools/test_xmnpu_onnx_pad1d.py` 65/65；主机回归 **36 测试脚本 + py_compile + QA 26/26 全 RC=0**（TMPDIR `.tmp_flash_r107`，QA 39.7s）；计数：根 tools 314、根 notes 408 / 顶层 411 文件、sdk tracked 867 files（+3：新测试 + p1-pad4d 笔记 + 同步记录）；字节见 `notes/xmnpu-p3-sdk-sync-20261228-r107.md` §6。
- 镜像同步：`sdk/xmnpu/tools/xmnpu_lowering.py`、`sdk/xmnpu/tools/xmnpu_ops.py`、`sdk/xmnpu/tools/test_xmnpu_lowering.py`、`sdk/xmnpu/tools/test_xmnpu_onnx_pad1d_modes.py`、`sdk/xmnpu/tools/test_xmnpu_onnx_pad_rank4_modes.py`（新）、`sdk/xmnpu/notes/xmnpu-p1-pad4d-modes.md`（新）、`sdk/xmnpu/notes/xmnpu-p3-sdk-sync-20261228-r107.md`（新）、`sdk/xmnpu/notes/xmnpu-toolchain-status.md`、`sdk/xmnpu/notes/xmnpu-v1-acceptance.md`、`sdk/xmnpu/notes/xmnpu-p4-doc-count-tool.md`、`sdk/xmnpu/README.md`、`sdk/xmnpu/CHANGELOG.md`；与根文件 `cmp`/`diff` 字节一致。
- 仅主机/离线，未触设备/adb/su/NPU/重启；不 push；不得写 device proven；验收口径与结论不变（Path C）。

## 2026-12-28 Round 106：Q13 P1 rank-3 NCL `[N,C,L]` Pad 主机 lowering 扩展 `mode=edge` 与 `constant_value!=0`（仅 L 轴）集成与文档/SDK 同步（host-only）

- 源分支 `qwen/pad-edge-const@80785a3`（父 `93e4195` = Round 104 校准提交，已在 main；源分支未含 R105 同步），仅 cherry-pick `80785a3`；与 main `74ab676` 自动合并无冲突 → `09f192f`；diff vs `74ab676` 恰 4 files +666/-29（`tools/xmnpu_lowering.py` +90/-18、`tools/test_xmnpu_onnx_pad1d.py` +9/-7、新建 `tools/test_xmnpu_onnx_pad1d_modes.py` 492 行（120 项）、`notes/xmnpu-p1-pad1d.md` +75/-4）；IR registry 87、`LOWERING_OPS` 49 不变；无新 kernel/ELF/runtime/plan ABI/guard/preflight/阈值/默认行为改动。
- `tools/xmnpu_lowering.py`：`_lower_pad` 的 rank-3 NCL（ncl1d lifted，物理 `NHWC [N,1,L,Cp]`）分支新增 `mode="edge"`（仅 L 轴，N/C pad 必须 0）：`edge_idx=[0]*pl0+arange(L)+[L-1]*pl1`，按 `_EDGE_K_MAX=32` 分 band（`bands=(OL+31)//32`）用既有 `gather` 内核（`outer=N, D=L, inner=Cp, K=cnt`）生成 `tmp`，逐 batch `copy2d` 写输出（`stats["gather_nodes"]+=1`）；`N>60000 or bands*(N+1)>4096 → E_LOWERING`。`mode="constant"` 且 `constant_value!=0`（仅 L 轴，N/C pad 必须 0）：有效区逐 batch copy2d；pad 区用 `_materialize_scalar(cvf, max(pl0,pl1)*C)` 常量缓冲逐 batch `copy2d` 仅写有效通道 `C`（通道 padding `[C,Cp)` 保持 0）；`N>4096 or pl0+pl1>65535 → E_LOWERING`。`constant_value==0`/`reflect` 与 rank-4/NLC/rank-2 Pad 路径不变。
- fail-closed：edge/nonzero 带 N/C pad → `E_LOWERING`；rank-4 NCHW edge/nonzero、rank-3 NLC edge/nonzero、rank-2 edge/nonzero、rank-5、f64、动态 shape、负 pads、`constant_value` 多元素/f64 结构化拒绝（`E_LOWERING`/`E_ATTR_VALUE`/`E_SHAPE_INFER`/`E_DTYPE`）。旧 `tools/test_xmnpu_onnx_pad1d.py` 负例更新（pads 含 N/C pad 仍拒绝），仍 65/65。
- 测试/回归：`tools/test_xmnpu_onnx_pad1d_modes.py` **120/120 PASS**（最大误差 0.009470，pad 区逐位 0；16 项负例）；主机回归 30 测试脚本 + py_compile + QA 26/26 全 RC=0（TMPDIR `.tmp_flash_r106`）；计数：根 tools 313、根 notes 406 / 顶层 409 文件、sdk tracked 864 files（+2：新测试 + 同步记录）；字节见 `notes/xmnpu-p3-sdk-sync-20261228-r106.md` §6。
- 镜像同步：`sdk/xmnpu/tools/xmnpu_lowering.py`、`sdk/xmnpu/tools/test_xmnpu_onnx_pad1d.py`、`sdk/xmnpu/tools/test_xmnpu_onnx_pad1d_modes.py`（新）、`sdk/xmnpu/notes/xmnpu-p1-pad1d.md`、`sdk/xmnpu/notes/xmnpu-toolchain-status.md`、`sdk/xmnpu/notes/xmnpu-v1-acceptance.md`、`sdk/xmnpu/notes/xmnpu-p4-doc-count-tool.md`、`sdk/xmnpu/notes/xmnpu-p3-sdk-sync-20261228-r106.md`（新）、`sdk/xmnpu/README.md`、`sdk/xmnpu/CHANGELOG.md`；与根文件 `cmp`/`diff` 字节一致。
- 仅主机/离线，未触设备/adb/su/NPU/重启；不 push；不得写 device proven；验收口径与结论不变（Path C）。

## 2026-12-28 Round 105：Q12 P1 rank-3 NCL `[N,C,L]` 长度轴 ReduceProd 主机 lowering 集成与文档/SDK 同步（host-only）

- 源分支 `qwen/reduceprod-ncl1d@f0c6223`（父 `8a6af50` = Q11 源提交，基线 `6e0a8f5` = Round 102 同步提交，已在 main；源分支未含 R104），仅 cherry-pick `f0c6223`；与 R104 后文件有 2 处内容冲突（`tools/xmnpu_lowering.py` 的 `LOWERING_OPS["ReduceProd"]` 行与旧 `ReduceProd` fail-closed；`notes/xmnpu-p1-ncl1d-reduce.md` 末尾 R104 记录区），解决后取 Q12 内容并保留 R103 `InstanceNormalization` 行/R104 记录/Q11 全部内容 → 提交 `c82736e`；未带源分支基线历史；diff vs `93e4195` 恰 4 files +760/-42（`tools/xmnpu_lowering.py` +8/-9、`tools/test_xmnpu_onnx_reduce_ncl1d.py` +12/-3、新增 `tools/test_xmnpu_onnx_reduceprod_ncl1d.py` 679 行/171 项、`notes/xmnpu-p1-ncl1d-reduce.md` +61/-30）。
- `tools/xmnpu_lowering.py`：`_lower_reduce` 的 rank-3 **NCL** `[N,C,L]`（ncl1d lifted，物理 `NHWC [N,1,L,Cp]`，`Cp=align16(C)`）**长度轴** `axes=[2]`/`[-1]`、`keepdims=0/1` 支持扩展到 ReduceProd（Stage A 主机 lowering，f16 输出、f32 累乘、静态 shape）；复用 Q11 既有 `ncl1d` 分支与 `xmnpu_ops.reduce(..., "prod", outer=N, D=L, inner=Cp, dtype="f16")` 调用，与 Mean/Sum/Max/Min 及 rank-3 NCL GlobalMaxPool 同一原语；`keepdims=1` → 逻辑 `[N,C,1]`（ncl1d，物理 `[N,1,1,Cp]`），`keepdims=0` → 逻辑 `[N,C]` rank-2 NC（物理 `[N,Cp]`，IO 只读 `:C`，padding 不泄入）；**padding 安全关键**：`reduce_f16` 的 `_reduce_rows_inner`（`tools/xmnpu_ops.py:490`）按列独立归约，padding 列零输入只产生不暴露的 padding 输出列（乘积 0），有效通道 `:C` 只读有效输入列、不被 padding 污染（通道轴 prod 仍要求 `C%16==0`）；Q11 的 `mode == "prod"` fail-closed 移除，`na != {2}` 诊断文案改 `for mean/sum/max/min/prod`，docstring 补 prod 按列独立说明；`LOWERING_OPS["ReduceProd"]` strategy 文案追加 `rank-3 NCL length axis {2} (keepdims 0/1)`；无新 kernel/ELF/runtime/plan ABI/guard/preflight/阈值/默认行为；rank-4 NCHW / rank-3 NLC / rank-2 NC Reduce 与 GAP/GMP、Q11 Mean/Sum/Max/Min 不变。
- fail-closed：空/全轴（omitted）ncl1d rank-3、`na != {2}`（C 轴 `{1}`、N 轴 `{0}`、多轴）、lifted buffer layout/rank/H/W/C/Cp 不符、`inner > MAX_DIM` → `E_LOWERING`；非 f16 `E_LOWERING`/`E_DTYPE`；动态 shape `E_DYNAMIC_SHAPE`/`E_GRAPH`；越界 axes `E_ATTR_VALUE`/`E_SHAPE_INFER`；不静默降级/错算。
- 限制：仅长度轴 `{2}`/`{-1}`、仅 f16 静态、ReduceProd f32 累乘+f16 输出（IEEE 溢出→inf、下溢→0）、NCL 输入须来自 1-D 生产者（Conv1d/BN1d lift 的 ncl1d rank-4 buffer）；`keepdims=0` 输出 rank-2 NC；仅 Stage A 主机 lowering（`interpret` 对拍），**未真机验证，不得写 device proven**；未做训练/反向/动态 shape/多输出。
- 测试：`tools/test_xmnpu_onnx_reduceprod_ncl1d.py` 171/171（独立显式 per-(n,c) 循环 numpy fp64 乘积参考；全用例最大误差 `0.0256348`（`bn_rand_prod_n2_c5_l33_kd1`，f16 舍入，非 bug）；负例 9 项全 fail-closed）；旧 `tools/test_xmnpu_onnx_reduce_ncl1d.py` 更新（`neg ReduceProd` 改断言 C 轴 `{1}` 仍拒绝）后仍 460/460；全量主机回归 **52 条目（51 测试脚本 + py_compile）全 RC=0 + QA 26/26**（含 prod1d 171、in1d 45、bn1d 41、conv1d 13、gap1d 111、gmp1d 76、globalmaxpool 86、lowering 311、IR 36、passes 35、guard 209、preflight 65、gemm_transa 63、gemm_transa_dynamic 23、compile 32、robustness 40、ops_kernels 8、ULP `ulp_report` 23/23、`ulp_accum`/`ulp_phase1` PASS）；fixtures 临时只读 symlink、跑后删除，`p4_robustness.json` 已还原。
- 文档/SDK：`notes/xmnpu-p3-sdk-sync-20261228-r105.md`、`notes/xmnpu-toolchain-status.md` §159、`notes/xmnpu-v1-acceptance.md` 顶部 Round105 注（口径不变）、`notes/xmnpu-p1-ncl1d-reduce.md` 集成记录、根 `README.md` Round 105 节、`notes/xmnpu-p4-doc-count-tool.md` 快照；SDK 镜像新增新测试与同步记录，更新 lowering、旧测试、p1 笔记、toolchain/acceptance/p4-doc 笔记、SDK README/CHANGELOG。
- 计数（最终 main 实测）：根 `tools/*.py` 312、根 `notes/*.md` 405 / `notes/` 顶层 408 文件、`git ls-files sdk/xmnpu` 862 files（基线 860 + 2 新文件）；字节见同步记录 §6。
- **验收口径/结论不变**：验收 2 PASS（Path C 口径）、验收 3/4 PARTIAL；Gate M1 PASS；Gate M4 项1 PASS 项2/3/4 PARTIAL；真实模型真机 17 = 15 f16 + 2 int8、5 合成非 CNN 单列、tinyyolov3 非目标。**仅主机/离线；未触设备/adb/su/NPU/重启；不 push；不得写 device proven。**

## 2026-12-28 Round 104：Q11 P1 rank-3 NCL `[N,C,L]` 长度轴 ReduceMean/Sum/Max/Min 主机 lowering 集成与文档/SDK 同步（host-only）

- 源分支 `qwen/reduce-ncl1d-l@8a6af50`（基线 `6e0a8f5` = Round 102 同步提交，已在 main；源分支未含 R103），仅 cherry-pick `8a6af50` → 提交 `2fff43a`；无冲突、未带源分支基线历史；diff vs `1bd8b47` 恰 3 files +822/-5（`tools/xmnpu_lowering.py` +65/-5、新增 `tools/test_xmnpu_onnx_reduce_ncl1d.py` 641 行/460 项、新增 `notes/xmnpu-p1-ncl1d-reduce.md` 121 行）。
- `tools/xmnpu_lowering.py`：`_lower_reduce` 补齐 rank-3 **NCL** `[N,C,L]`（ncl1d lifted，物理 `NHWC [N,1,L,Cp]`，`Cp=align16(C)`）**长度轴** `axes=[2]`/`[-1]`、`keepdims=0/1` 的 ReduceMean/ReduceSum/ReduceMax/ReduceMin（Stage A 主机 lowering，f16 静态）；复用既有 `xmnpu_ops.reduce`（`outer=N, D=L, inner=Cp`，与 rank-3 NCL GlobalMaxPool 同一原语）；`keepdims=1` → 逻辑 `[N,C,1]`（ncl1d，物理 `[N,1,1,Cp]`），`keepdims=0` → 逻辑 `[N,C]` rank-2 NC（物理 `[N,Cp]`，IO 只读 `:C`，padding 不泄入）；`_lower_reduce` 入口 rank-3 解包按 `ncl1d` 区分 NCL/NLC，新增 `elif rank == 3 and r.get("ncl1d")` 分支；`LOWERING_OPS` 四条 reduce strategy 文案追加 "rank-3 NCL length axis {2} (keepdims 0/1)"；无新 kernel/ELF/runtime/plan ABI/guard/preflight/阈值/默认行为；rank-4 NCHW / rank-3 NLC / rank-2 NC Reduce 与 GAP/GMP 不变。
- fail-closed：空/全轴、C 轴 `{1}`、N 轴 `{0}`、多轴、ReduceProd（padding 零污染乘积）、lifted layout 不符、`inner > MAX_DIM` → `E_LOWERING`；非 f16 `E_LOWERING`/`E_DTYPE`；动态 shape `E_DYNAMIC_SHAPE`/`E_GRAPH`；越界 axes `E_ATTR_VALUE`/`E_SHAPE_INFER`；不静默降级/错算。
- 限制：仅长度轴 `{2}`/`{-1}`、仅 f16 静态、NCL 输入须来自 1-D 生产者；`keepdims=0` 输出 rank-2 NC；仅 Stage A 主机 lowering（`interpret` 对拍），**未真机验证，不得写 device proven**；未做训练/反向/动态 shape/多输出。
- 测试：`tools/test_xmnpu_onnx_reduce_ncl1d.py` 460/460（独立显式循环 numpy fp32 参考；全用例最大误差 `0.00446606`（conv_add）；负例 9 项全 fail-closed）；全量主机回归 **52 条目（51 测试脚本 + py_compile）全 RC=0 + QA 26/26**（含 R103 in1d 45、R102 gemm_transa 63、gemm_transa_dynamic 23、lowering 311、IR 36、passes 35、guard 209、preflight 65、compile 32、robustness 40、ops_kernels 8、ULP worktree `ulp_report` 23/23、`ulp_accum`/`ulp_phase1` PASS）；fixtures 临时只读 symlink、跑后删除，`p4_robustness.json` 已还原。
- 文档/SDK：`notes/xmnpu-p3-sdk-sync-20261228-r104.md`、`notes/xmnpu-toolchain-status.md` §158、`notes/xmnpu-v1-acceptance.md` 顶部 Round104 注（口径不变）、`notes/xmnpu-p1-ncl1d-reduce.md` 集成记录、根 `README.md` Round 104 节、`notes/xmnpu-p4-doc-count-tool.md` 快照；SDK 镜像新增新测试、p1 笔记与同步记录，更新 lowering、toolchain/acceptance/p4-doc 笔记、SDK README/CHANGELOG。
- 计数（最终 main 实测）：根 `tools/*.py` 311、根 `notes/*.md` 404 / `notes/` 顶层 407 文件、`git ls-files sdk/xmnpu` 860 files（基线 857 + 3 新文件）；字节见同步记录 §6。
- **验收口径/结论不变**：验收 2 PASS（Path C 口径）、验收 3/4 PARTIAL；Gate M1 PASS；Gate M4 项1 PASS 项2/3/4 PARTIAL；真实模型真机 17 = 15 f16 + 2 int8、5 合成非 CNN 单列、tinyyolov3 非目标。**仅主机/离线；未触设备/adb/su/NPU/重启；不 push；不得写 device proven。**

## 2026-12-28 Round 103：Q10 P1 InstanceNormalization rank-3 NCL（1-D）主机 lowering 集成与文档/SDK 同步（host-only）

- 源分支 `qwen/instancenorm1d@f9d91de`（基线 `2b59136` = Round 101 校准提交，已在 main；源分支未含 R102），仅 cherry-pick `ca1d7e2`（lowering）与 `f9d91de`（tests+notes）→ 提交 `5d8b0b2`、`c7e027b`；无冲突、未带源分支基线历史；diff vs `6e0a8f5` 恰 3 files +970/-30（`tools/xmnpu_lowering.py` +172/-30、新增 `tools/test_xmnpu_onnx_instancenorm1d.py` 694 行/45 项、新增 `notes/xmnpu-p1-ncl1d-instancenorm.md` 104 行）。
- `tools/xmnpu_lowering.py`：新增 ONNX `InstanceNormalization` rank-3 **NCL** `[N,C,L]`（1-D，H=1）f16 静态 Stage A 主机 lowering：`_init_state` ncl_lift 消费者元组追加 `InstanceNormalization`（8 者），lift 到 rank-4 `[N,C,1,L]` 后以 `H=1, W=L` 复用既有 `xmnpu_ops.instance_norm_f16`（rank-3 与 rank-4 物理输出逐位一致 0.0）；提取共享 `_instance_norm_channel_const`；新增 `_ncl_operand_ready_for_in` 与 `_lower_instance_norm_ncl1d`（epsilon 校验、`N*L*Cp > 512*65535` 超限守卫、ready 注册、`stats["instance_norm_ops"]+=1`）；`_lower_instance_norm` 开头 rank-3 分发，rank-4 路径逐字节不变；无新 kernel/ELF/ABI/guard/preflight/阈值/默认行为。
- fail-closed：rank-2 `E_SHAPE_INFER`；rank-5、NLC rank-3、非 float、非常量 scale/B、epsilon<=0 或非有限、超限 `E_LOWERING`；动态 shape `E_DYNAMIC_SHAPE`/`E_GRAPH`；scale/B 长度 `E_SHAPE_INFER`/dtype `E_DTYPE`；epsilon<0 `E_ATTR_VALUE`；输出 shape 不符 `E_SHAPE_INFER`。
- 限制：仅 Stage A 主机 lowering（`interpret` 对拍），**未真机验证，不得写 device proven**；scale/B 必须常量；NLC rank-3 不支持；C 受 dense-cvt 总量守卫约束；未做训练/反向/动态 shape/多输出。
- 测试：`tools/test_xmnpu_onnx_instancenorm1d.py` 45/45（总体最大误差 `3.906e-3`，atol/rtol 2e-2；rank-3 vs rank-4 0.0）；全量主机回归 **51 条目（50 测试脚本 + py_compile）全 RC=0 + QA 26/26**（含 R102 gemm_transa 63、gemm_transa_dynamic 23、lowering 311、IR 36、passes 35、guard 209、preflight 65、compile 32、robustness 40、ops_kernels 8、ULP worktree 23/23（1 条件 SKIP）/main 真实环境 23/23、ulp_accum/ulp_phase1 PASS）；fixtures 临时只读 symlink、跑后删除，`p4_robustness.json` 已还原。
- 文档/SDK：`notes/xmnpu-p3-sdk-sync-20261228-r103.md`、`notes/xmnpu-toolchain-status.md` §157、`notes/xmnpu-v1-acceptance.md` 顶部 Round103 注（口径不变）、`notes/xmnpu-p1-ncl1d-instancenorm.md` 集成记录、根 `README.md` Round 103 节、`notes/xmnpu-p4-doc-count-tool.md` 快照；SDK 镜像新增新测试、p1 笔记与同步记录，更新 lowering、toolchain/acceptance/p4-doc 笔记、SDK README/CHANGELOG。
- 计数（最终 main 实测）：根 `tools/*.py` 310、根 `notes/*.md` 402 / `notes/` 顶层 405 文件、`git ls-files sdk/xmnpu` 857 files（基线 854 + 3 新文件）；字节见同步记录 §6。
- **验收口径/结论不变**：验收 2 PASS（Path C 口径）、验收 3/4 PARTIAL；Gate M1 PASS；Gate M4 项1 PASS 项2/3/4 PARTIAL；真实模型真机 17 = 15 f16 + 2 int8、5 合成非 CNN 单列、tinyyolov3 非目标。**仅主机/离线；未触设备/adb/su/NPU/重启；不 push；不得写 device proven。**

## 2026-12-28 Round 102：Q9 P1 Gemm `transA=1` 动态 A 主机 lowering 集成与文档/SDK 同步（host-only）

- 源分支 `qwen/gemm-transa-dyn@7f05794`（父 `cacf090` = R99 校准，已在 main），仅 cherry-pick `7f05794` → 提交 `e84533a`；无冲突、未带源分支基线历史；diff vs `2b59136` 恰 3 files +589/-22（`tools/xmnpu_lowering.py` +86/-22、新增 `tools/test_xmnpu_onnx_gemm_transa_dynamic.py` 402 行/23 项、`notes/xmnpu-p1-matmul-batch.md` +101）。
- `tools/xmnpu_lowering.py`：Gemm `transA=1` 支持**动态 A**（图输入/上游 op 输出，f16 静态 rank-2 `[K,M]`）→ 每输出行 1 个 copy2d、共 M 个，物化物理 `[M,_align(K)]` f16 后复用 rank-2 Gemm/1x1-conv GEMM 路径；常量 A 路径、transA=0、MatMul、legacy IR 不变；无新 kernel/ELF/ABI。
- fail-closed：动态 A 非 rank-2、f32/f64、view 操作数、ready buffer 布局不符 → `E_LOWERING`；形状不符 → `E_SHAPE_INFER`；rank-3/4 动态 A 在导入期 `E_SHAPE_INFER`；动态 B、`transA∉{0,1}`、非法 C → 既有结构化诊断；不静默把 `transA=1` 当 0。
- 限制：仅 rank-2 Gemm；动态 A 仅 f16 rank-2 物化 buffer；物化引入 O(M) 个 copy2d 节点；**仅主机 `interpret` 对拍，未真机验证，不得写 device proven**。
- 测试：`tools/test_xmnpu_onnx_gemm_transa_dynamic.py` 23/23（最坏正例 `max_err=0.006886`）；全量主机回归 **50 条目（49 测试脚本 + py_compile）全 RC=0 + QA 26/26**；ULP smoke 在 main 真实环境（含 artifacts 多 key npz）23/23（R101 修复保持）。
- 文档/SDK：`notes/xmnpu-p3-sdk-sync-20261228-r102.md`、`notes/xmnpu-toolchain-status.md` §156、`notes/xmnpu-v1-acceptance.md` 顶部 Round102 注（口径不变）、根 `README.md` Round 102 节、`notes/xmnpu-p4-doc-count-tool.md` 快照；SDK 镜像新增 `tools/test_xmnpu_onnx_gemm_transa_dynamic.py` 与同步记录，更新 lowering、p1-matmul 笔记、toolchain/acceptance/p4-doc 笔记、SDK README/CHANGELOG。
- 计数（最终 main 实测）：根 `tools/*.py` 309、根 `notes/*.md` 400 / `notes/` 顶层 403 文件、`git ls-files sdk/xmnpu` 854 files（基线 852 + 2 新文件）；字节见同步记录 §6。
- **验收口径/结论不变**：验收 2 PASS（Path C 口径）、验收 3/4 PARTIAL；Gate M1 PASS；Gate M4 项1 PASS 项2/3/4 PARTIAL；真实模型真机 17 = 15 f16 + 2 int8、5 合成非 CNN 单列、tinyyolov3 非目标。**仅主机/离线；未触设备/adb/su/NPU/重启；不 push。**

## 2026-12-28 Round 101：Q8 文档计数校验工具集成（只读计数工具 + 15 项测试）、ULP smoke 测试环境缺陷修复与文档/SDK 同步（host-only）

- 源分支 `qwen/doc-count-tool@754768c`，仅 cherry-pick `4776ac4`（新增 `tools/xmnpu_doc_counts.py` 488 行 + `tools/test_xmnpu_doc_counts.py` 401 行（15 项），提交 `34d04aa`）与 `754768c`（新增 `notes/xmnpu-p4-doc-count-tool.md` 172 行，提交 `55b4f3e`）；无冲突、未带源分支基线历史；Q8 diff 恰 3 files +1061/-0；未改 IR/importer/registry/内核库/ELF/guard/preflight/阈值/默认行为/模型注册表结论。
- `tools/xmnpu_doc_counts.py` **严格只读、仅标准库**：分口径输出 `tools_top_level_py`/`notes_md`/`notes_top_level_files`/`sdk_xmnpu.tracked`/`.disk`/`.du` 并标注 `source`；`--json`/`--root`/`--extra-dir`/`--expected`，退出码 0/1/2；无 git/du 时 `unavailable`；测试 **15/15 PASS**（含只读前后哈希不变）。`notes/xmnpu-p4-doc-count-tool.md` 示例快照按 R101 实测修正（399 md/402 files、tools 308、sdk tracked 852 等；工具语义不变；Q8 完成消息 `notes_md=394` 为旧快照）。
- **ULP smoke 测试环境缺陷修复（仅测试健壮性，非产品语义/验收变化；提交 `97fb042`，1 file `tools/test_xmnpu_ulp_report.py` +41/-4）**：`test_real_repo_smoke` 对多 key `.npz` 确定性选 key（`input` 优先，否则字典序首个）并传 `--npz-key`，非 float/空/不可读候选跳过，无合格候选明确 `SKIP`；自对拍仍断言 `status=="ok"`、`max_ulp==0`。**未改 `tools/xmnpu_ulp_report.py` CLI 主逻辑**（多 key 无 `--npz-key` 仍 `rc=2`）；验证 main 真实环境（30-key npz）**23/23 PASS**、worktree 无 npz 时 `SKIP` + **23/23 PASS**。ULP 严格诊断结论/Path C 口径不变。
- **主机回归 48 条目（47 测试脚本 + py_compile）全 RC=0 + QA 26/26**：doc_counts 15/15、checker 15/15、gemm_transa 63、gemm_rank2_m 46、matmul_rank2_m 24、matmul_batch 19、IR 36、passes 35、lowering 311、guard 209、preflight 65、runner_preflight 14、frame_manifest 13、QA 26/26、softmax 25、resize 36、ncl1d_act 23、conv1d 13、conv1d_batch 19、conv_batch 15、convtranspose 33、convtranspose_batch 24、convtranspose1d 30、convtranspose1d_batch 35、pool1d_ext 139、pool1d 148、gap1d 111、gmp1d 76、globalmaxpool 86、bn1d 41、io_ncl1d 52、slice1d 38、split1d 33、slice 8、bcast 35、bcast_pos 40、bcast_old 16、concat1d 32、pad1d 65、layout_ops 30、compile 32、robustness 40、ops_kernels 8、p4_evidence 8、ulp_report 23（worktree SKIP）/23（main 真实 npz）、e2e_registry 5、e2e_model 29。
- 文档/SDK：`notes/xmnpu-p3-sdk-sync-20261228-r101.md`、`notes/xmnpu-toolchain-status.md` §155、`notes/xmnpu-v1-acceptance.md` 顶部 Round101 注（口径不变）、根 `README.md` Round 101 节、本 SDK README/CHANGELOG；SDK 镜像新增 `tools/xmnpu_doc_counts.py`、`tools/test_xmnpu_doc_counts.py`、`notes/xmnpu-p4-doc-count-tool.md`、`notes/xmnpu-p3-sdk-sync-20261228-r101.md`，更新 `tools/test_xmnpu_ulp_report.py`、`notes/xmnpu-toolchain-status.md`、`notes/xmnpu-v1-acceptance.md`。
- 计数（最终 main 实测）：根 `tools/*.py` 308、根 `notes/*.md` 399 / `notes/` 顶层 402 文件、`git ls-files sdk/xmnpu` 852 files（基线 848 + 4 新文件）；字节见同步记录 §6。
- **验收口径/结论不变**：验收 2 PASS（Path C 口径）、验收 3/4 PARTIAL；Gate M1 PASS；Gate M4 项1 PASS 项2/3/4 PARTIAL；真实模型真机 17 = 15 f16 + 2 int8、5 合成非 CNN 单列、tinyyolov3 非目标。仅主机/离线，未触设备/adb/su/NPU/重启；不 push；不得写 device proven。

## 2026-12-28 Round 100：Q7 设备队列证据整理集成（只读校验脚本 + 12-26 复跑记录；非新设备实验）、R99 计数笔误更正与文档/SDK 同步（host-only）

- 源分支 `qwen/device-evidence@30dd68d`（父 `ab95628`，再父 `c626990` = R98 校准），仅 cherry-pick `ab95628`（新增 `tools/check_device_queue_evidence.py` 245 行，提交 `1e43bba`）与 `30dd68d`（新增 `notes/xmnpu-p4-device-rerun-20261226.md` 160 行，提交 `0172002`）；无冲突、**未带源分支基线历史**；Q7 diff 恰 2 files +405/-0；无其它源码/测试/配置改动，未改 IR/importer/registry/内核库/ELF/guard/preflight/阈值/默认行为/模型注册表结论。
- **Q7 是既有 2026-12-26 设备队列复跑证据的整理记录，不是新的设备实验。** 证据源 `.tmp_device_queue/` 全程只读未改；未重跑设备、未触设备/adb/su/NPU/重启、未写新设备结论；不得写 device proven。校验脚本只读、仅标准库，核对 15 模型 plan sha256/bytes/tile 与 `PLAN_REGISTRY`、device_compare 与 12-22 旧队列、健康/退出码/bench；RC=0 实测 **15/15 PASS**（健康 47 条 ok/root_uid_0、boot_id 唯一、QUEUE_EXIT=0）。
- 限制（全部保留）：int8 2 模型不在队列且存在 `dry_run` 口径冲突（主报告 `mode=dry_run`/`status=fail`/`precision=f32` vs `models.json` e2e 标 `status=pass`/`mode=device` 引 12-23 证据，如实并存不裁决）；5 个 synthetic 非 CNN 模型单列；编译 HEAD/commit 未记录；`preflight_summary.json` `plan_sha256` 为 null/`sha_match=false`（实际 sha 断言在 preflight log/设备报告 15/15 一致）；未做快照门禁；新报告未入库 `models/reports/`。
- 测试：`tools/check_device_queue_evidence.py` RC=0（15/15）；主机回归 **47 条目（46 测试脚本 + py_compile）全 RC=0** + QA 26/26（36.8s，FAILS []）：checker 15/15、gemm_transa 63、gemm_rank2_m 46、matmul_rank2_m 24、matmul_batch 19、IR 36、passes 35、lowering 311、guard 209、preflight 65/65、runner_preflight 14/14、frame_manifest 13/13、softmax 25、resize 36、ncl1d_act 23、conv1d 13、conv1d_batch 19、conv_batch 15、convtranspose 33、convtranspose_batch 24、convtranspose1d 30、convtranspose1d_batch 35、pool1d_ext 139、pool1d 148、gap1d 111、gmp1d 76、globalmaxpool 86、bn1d 41、io_ncl1d 52、slice1d 38、split1d 33、slice 8、bcast 35、bcast_pos 40、bcast_old 16、concat1d 32、pad1d 65、layout_ops 30、compile 32、robustness 40、ops_kernels 8、p4_evidence 8、ulp_report 23/23、e2e_registry 5、e2e_model 29；`test_xmnpu_p4_evidence_matrix.py` 仓库不存在，对应 8 项回归为 `test_xmnpu_p4_evidence.py` 8/8。
- **R99 计数笔误更正（非验收结论变化）**：`notes/xmnpu-p3-sdk-sync-20261228-r99.md` §6 原写根 `tools/*.py` 348（基线 `c626990` 347），实测 main 顶层 = **305**（基线 304，R99 新增 `test_xmnpu_onnx_gemm_transa.py`），已改 305/304 并加更正说明；R99 notes 395 md / 398 files 与 sdk tracked 845 / 21,182,197 B 不变。
- SDK 镜像：新增 `tools/check_device_queue_evidence.py`、`notes/xmnpu-p4-device-rerun-20261226.md`、`notes/xmnpu-p3-sdk-sync-20261228-r100.md`；更新 `notes/xmnpu-p3-sdk-sync-20261228-r99.md`、`notes/xmnpu-toolchain-status.md`、`notes/xmnpu-v1-acceptance.md`、本 README、`CHANGELOG.md`。计数：sdk tracked 848 files / 21,233,115 B、`du -sb sdk/xmnpu` 21,274,735 B（worktree 实测）；根 tools 306、notes 397 md/400 files；主仓 ff 后实测见同步记录 §6。
- 限制：仅主机/离线；未触设备/adb/su/NPU/重启；不 push；**不得写 device proven**；Q7 不是新设备实验，既有 12-26 证据整理；未改验收口径/阈值/guard/默认行为/模型注册表结论；验收结论不变（验收 2 PASS（Path C）、验收 3/4 PARTIAL、Gate M1 PASS、Gate M4 项1 PASS 项2/3/4 PARTIAL）。

## 2026-12-28 Round 99：P1 Gemm transA=1 常量 A 主机 lowering 集成（host-only）

- 源分支 `qwen/gemm-transa@064c664`；仅 cherry-pick `2a0ee21`（lowering：`_attr_bool01` + Gemm 常量 A transA=1 物化 A^T）与 `064c664`（新测试 63 项 + `notes/xmnpu-p1-matmul-batch.md` 追加），**未带源分支基线历史**；无冲突，提交 `9a5803e`/`6509f04`；diff vs `c626990` 3 files +656/-20（`tools/xmnpu_lowering.py` +79/-20、`tools/test_xmnpu_onnx_gemm_transa.py` 477 行新建、`notes/xmnpu-p1-matmul-batch.md` +100/-0）；IR registry 87 / `LOWERING_OPS` 49 不变；保留 R98/Q5 Pool1d 改动与 `LOWERING_OPS["Pool"]`。
- 语义：Gemm `transA=1` **仅 rank-2 且 A 必须常量**、A shape `(K,M)`，物化 `A^T` 为物理 NLC rank-2 f16 缓冲 `[M,_align(K)]`（通道零填充）后复用现有 rank-2 Gemm/1x1 conv GEMM 路径；`_attr_bool01` 严格 0/1（2/-1/1.0/"1"/None/tuple/list → `E_ATTR_VALUE`，缺省 0）；动态 A + transA=1 → `E_LOWERING`；rank-3 batched Gemm transA=1 在 importer 即 `E_SHAPE_INFER` fail-closed；transA=0 Gemm/MatMul 与 legacy IR 不变（5 模型逐字节一致）。
- 测试：`tools/test_xmnpu_onnx_gemm_transa.py` 63/63（max_abs 0.01023，atol/rtol 2e-2）；回归：gemm_rank2_m 46、matmul_rank2_m 24、matmul_batch 19、IR 36、passes 35、lowering 311、guard 209、preflight 65、runner_preflight 14、frame_manifest 13、QA 26/26、softmax 25、resize 36、ncl1d_act 23、conv1d 13、conv1d_batch 19、conv_batch 15、convtranspose 33、convtranspose_batch 24、convtranspose1d 30、convtranspose1d_batch 35、pool1d_ext 139、pool1d 148、gap1d 111、gmp1d 76、globalmaxpool 86、bn1d 41、io_ncl1d 52、slice1d 38、split1d 33、slice 8、bcast 35、bcast_pos 40、concat1d 32、pad1d 65、layout_ops 30、compile 32、robustness 40、ops_kernels 8、p4_evidence 8、ulp_report 23/23、e2e_registry 5、e2e_model 29 全部 RC=0。
- SDK 镜像：新增 `tools/test_xmnpu_onnx_gemm_transa.py`、`notes/xmnpu-p3-sdk-sync-20261228-r99.md`；更新 `tools/xmnpu_lowering.py`、`notes/xmnpu-p1-matmul-batch.md`、`notes/xmnpu-toolchain-status.md`、`notes/xmnpu-v1-acceptance.md`、本 README、`CHANGELOG.md`。
- 限制：仅主机/离线；未触设备/adb/su/NPU/重启；不 push；**不得写 device proven**；仅 rank-2 Gemm、A 必须常量；动态 A transA=1 与 rank-3 batched Gemm transA=1 fail-closed；transA=0/MatMul 不变；无新 ELF/kernel/runtime/ABI/guard/阈值/默认行为/验收口径变更。

## 2026-12-28 Round 98：P1 rank-3 NCL Pool1d dilation/ceil_mode 主机 lowering 集成（host-only）

- 仅 cherry-pick `qwen/pool1d-ext@75814b7`（父 `6c571b5`）单提交，**未带源分支基线历史**；无冲突，提交 `b136f42`；diff vs `69212df` 4 files +693/-32（`tools/xmnpu_lowering.py` +65/-19、`tools/test_xmnpu_onnx_pool1d.py` +36/-13、`tools/test_xmnpu_onnx_pool1d_ext.py` 499 行新建、`notes/xmnpu-p1-ncl1d-pool-ext.md` 93 行新建）；IR registry 87 / `LOWERING_OPS` 49 不变。
- 语义：rank-3 NCL `[N,C,L]` f16 `MaxPool` 支持 `dilation>1`/`ceil_mode=1`（含组合）、`AveragePool` 支持 `ceil_mode=1`（**AveragePool 无 `dilations` 属性**，ONNX checker 拒绝），仅经 gather+tile fallback；`_pool_common_1d` 移除拒绝门禁并按 ONNX 推断 OW（ceil 边界 `if (OL-1)*S >= L+pl: OL-=1`；`num<0`/`OL<1` → `E_SHAPE_INFER`）；`_lower_pool` rank-3 读 dil/ceil、rank-4 恒 dil=1/ceil=0；kc-asm `xmnpu_kernels_pool` 仅 `dil==1 and ceil_mode==0` 使用，否则回退 fallback（非静默误算）；`_pool_fallback` 新增 dil + tail padding + `kw*dil`（dil=1/ceil=0 逐字节不变）；AveragePool `avg_scale_pos` 改为 dilation/ceil 感知。
- 测试：`tools/test_xmnpu_onnx_pool1d_ext.py` 139/139（对拍 ONNX ReferenceEvaluator + 独立 numpy，最大误差 0.000890，ATOL 2e-2）；`tools/test_xmnpu_onnx_pool1d.py` 148/148（旧负例 `dilation=2`/`ceil_mode=1` 改正例，144→148）；lowering 311/311。
- 回归：py_compile、conv1d 13、gap1d 111、gmp1d 76、globalmaxpool 86、conv1d_batch 19、conv_batch 15、convtranspose 33、convtranspose_batch 24、convtranspose1d 30、convtranspose1d_batch 35、concat1d 32、pad1d 65、io_ncl1d 52、softmax 25、resize 36、ncl1d_act 23、bn1d 41、ops_kernels 8/8、IR 36/36、passes 35/35、guard 209/209、preflight 65/65、runner_preflight 14/14、frame_manifest 13/13、p4_evidence 8/8、ulp_report 23/23、e2e_registry 5/5、e2e_model 29/29、pool_local 13、slice1d 38、split1d 33、layout_ops 30/30、bcast 16、robustness 40/40、compile 32/32、ncl1d_bcast 35、ncl1d_bcast_pos 40 全部 RC=0；QA 26/26。
- SDK 镜像：新增 `tools/test_xmnpu_onnx_pool1d_ext.py`、`notes/xmnpu-p1-ncl1d-pool-ext.md`、`notes/xmnpu-p3-sdk-sync-20261228-r98.md`；更新 `tools/xmnpu_lowering.py`、`tools/test_xmnpu_onnx_pool1d.py`、`notes/xmnpu-toolchain-status.md`、`notes/xmnpu-v1-acceptance.md`。
- 限制：仅主机/离线；未触设备/adb/su/NPU/重启；不 push；**不得写 device proven**；dilation/ceil 为 P1 主机支持，未真机验证；rank-4 2D pool `dilation!=1`/`ceil_mode!=0` 仍 fail-closed（12 例 plan md5 与 `69212df` 逐项一致）；AveragePool+dilations 由 ONNX checker 拒绝；无新 ELF/kernel/runtime/plan ABI；不改 guard/preflight/阈值/默认行为/验收口径。

## 2026-12-28 Round 97：P1 rank-3 NCL Softmax + Resize 主机 lowering 集成与 `_expand_resize_nearest` 修正（host-only）

- 仅 cherry-pick `qwen/resize-softmax@54a220f`（lowering+ops）与 `1875b9d`（tests+note），**未带源分支基线历史**；两提交无冲突自动应用；分支基线 `6c571b5`（Round 96 同步 + ULP Path C 文档 `5c66a2b` + AB2b 备注）；diff vs `6c571b5` = 5 files +1096/-7（`tools/xmnpu_lowering.py` +115/-6、`tools/xmnpu_ops.py` +10/-1、`tools/test_xmnpu_onnx_ncl1d_resize.py` 452 行新建、`tools/test_xmnpu_onnx_ncl1d_softmax.py` 373 行新建、`notes/xmnpu-p1-ncl1d-resize-softmax.md` 146 行新建）；保留 R96/R95/R94/R93/R91/R89–R90 全部内容；IR registry 87、LOWERING_OPS 49 不变。上游 note §3 diffstat `+121/−7`/`+11/−1`（变更行数合计）按实测修正为 `+115/−6`/`+10/−1`。
- 语义：rank-3 NCL `[N,C,L]` f16 `Softmax` 仅 `axis=1 (C)`（`softmax_f16(rows=N*L, cols=C, cp=Cp)`；`axis` 负值归一化；`axis=0/2` fail-closed `E_LOWERING`；NLC 仅 `axis=2`，`axis=0/1` fail-closed；rank-2/rank-4 不变）。rank-3 NCL `Resize` 仅 nearest/asymmetric/floor，N/C 必须不变，输入必须 lifted ncl1d（普通 rank-3 NLC 被拒），linear/cubic/half_pixel/align_corners/pytorch_half_pixel/round_prefer_floor/round_prefer_ceil/ceil 等 fail-closed；scales/sizes 必须 const；复用 `XOPS.resize_nearest(N,1,L_phys,Cp, 1,OL, scale_h=1.0, scale_w=sw)`；`_nearest_map` `s=floor(o/scale+1e-12)` clamp `[0,dim-1]`，与 ONNX ReferenceEvaluator 一致（probe maxerr=0）。输出恒为 rank-4 lifted ncl1d ready。
- `tools/xmnpu_ops.py::_expand_resize_nearest` 修正（+10/-1）：`_horizontal_copy_chunks` 仅 `OW==W and cmap==range(W)` 返回源 `x`，否则写 target 返回 `None`；调用处 `hsrc=None→htarget`；旧 `elif hsrc is not None:` 恒真在 vertical-identity 且 horizontal 非 identity 时再 `_copy2d(x,out,...)` 覆盖已 gather 写入的列（`OW<W` 静默截断、`OW>W` TMA box-width 错）；改为 `elif hsrc == x:`（仅水平真 identity 才直拷）。vertical 非 identity 路径与 `_expand_pad_reflect` 不受影响；**只修复既有损坏用例，正确旧行为逐字节不变**；rank-4 回归 6 例（双 identity、vert-id+horiz upscale 2x、vert-id+horiz downscale 0.5x、vert-up+horiz-id、双 2x、双 mixed vert 2x/horiz 1.5x）。
- 测试：softmax 25/25（正例最大误差 ≤0.001247；行内和 `max|sum−1|=0.000250`；NLC 回归 ≤0.000292）；resize 36/36（NCL scales ≤8.58e-03、NCL sizes ≤1.51e-02、链式 ≤3.92e-03、rank-4 回归 ≤9.76e-04、formula 一致性 ≤2.86e-06）；主机回归 37 条目 + QA 26/26 全绿（全部 RC=0）：lowering 311、IR 36、passes 35、guard 209、preflight 65、runner_preflight 14、frame_manifest 13、ops_kernels 8/8、p4_evidence 8/8、ulp_report 23/23（1 条件 SKIP：无 npz）、e2e_registry 5/5、e2e_model 29/29、ncl1d_act 23、conv1d 13、conv1d_batch 19、conv_batch 15、convtranspose 33、convtranspose_batch 24、convtranspose1d 30、convtranspose1d_batch 35、concat1d 32、pad1d 65、pool1d 144、gap1d 111、gmp1d 76、globalmaxpool 86、bn1d 41、io_ncl1d 52、slice1d 38、split1d 33、slice 8、bcast 35、bcast_pos 40、layout_ops 30/30、compile 32/32、robustness 40/40、QA 26/26（36.0s）、py_compile 全绿；fixtures 仅临时只读 symlink、跑后删除。
- SDK 镜像：新增 `tools/test_xmnpu_onnx_ncl1d_softmax.py`、`tools/test_xmnpu_onnx_ncl1d_resize.py`、`notes/xmnpu-p1-ncl1d-resize-softmax.md`、`notes/xmnpu-p3-sdk-sync-20261228-r97.md`；更新 `tools/xmnpu_lowering.py`、`tools/xmnpu_ops.py`、`notes/xmnpu-toolchain-status.md` §151、`notes/xmnpu-v1-acceptance.md` Round 97 注、本 README、`CHANGELOG.md`；root `README.md` 同步；`diff -q` 校验字节一致；计数/校准见同步记录。
- 限制：仅主机/离线；未触设备/adb/su/NPU/重启；不 push；**不得写 device proven**；Softmax/Resize 为 P1 主机支持，未真机验证；无新 ELF/kernel/runtime/plan ABI；不改 guard/preflight/waiver/阈值/默认行为/融合框架/QA/验收口径/模型注册表结论。

## 2026-12-28 Round 96：P1 rank-3 NCL 逐点常量位置/批次广播主机 lowering 集成（host-only）

- 仅 cherry-pick `qwen/bcast-pos@a6f6fbe` 单提交（4 files +671/-41：`tools/xmnpu_lowering.py` +101/-27、`tools/test_xmnpu_onnx_ncl1d_bcast.py` +10/-14、`tools/test_xmnpu_onnx_ncl1d_bcast_pos.py` 427 行新建、`notes/xmnpu-p1-ncl1d-bcast-pos.md` 133 行新建）到 `7d280de`（Round 95 同步 + P2 TMA-in-loop/loop8 决策 note）；无冲突自动合并，提交 `effca50`，diff vs `7d280de` 4 files +671/-41；保留 R95/R94/R93/R91/R89–R90 全部内容；IR registry 87、LOWERING_OPS 49 不变。上游 note §3 diffstat `+111/−41` 按实测修正为 `+101/−27`。
- 语义：rank-3 NCL `[N,C,L]` f16 逐点 `Add`/`Sub`/`Mul` 常量操作数位置/批次广播（Stage C）：`[C,L]`/`[1,C,L]`/`[1,1,L]` 沿 N 广播，`[N,C,1]`（N>1）沿 L 广播；常量可在任一操作数位置，`Sub` 保持 ONNX 顺序；新增 `_materialize_rows_block(block16, times, mode, tag)`（行块 tile/repeat + 全 hex 缓存）物化完整 NHWC f16 缓冲 `[N,1,L,Cp]`；标量/`[C,1]`/`[1,C,1]`/双 ncl1d 既有路径逐字节不变，输出仍为 rank-4 lifted ncl1d ready。**fail-closed**：`[1,L]`、rank-1 `[C]`、`[N,1,1]`、`[C,L,1]`、rank-4/5、`[C,L']`/`[C',L]`、动态操作数、f64、NLC/NCL 混用；**仅常量操作数**，动态位置/批次广播未实现。无新 ELF/kernel/runtime/plan ABI；不改 guard/preflight/waiver/阈值/默认行为/融合框架/QA/验收口径/模型注册表结论；`xmnpu_ir.py`/importer/registry 未改。
- 测试：bcast_pos 40/40（最大误差 0.011019）、bcast 35/35（0.013078）、lowering 311/311、IR 36/36、passes 35/35、ncl1d_act 23、bn1d 41、conv1d 13、conv1d_batch 19、conv_batch 15、convtranspose 33、convtranspose_batch 24、convtranspose1d 30、convtranspose1d_batch 35、concat1d 32、pad1d 65、pool1d 144、gap1d 111、gmp1d 76、globalmaxpool 86、io_ncl1d 52、slice1d 38、split1d 33、slice 8、guard 209、preflight 65、runner_preflight 14、frame_manifest 13、p4_evidence 8/8、ulp_report 23/23（1 条件 SKIP：无 npz）、e2e_registry 5/5、e2e_model 29/29、QA 26/26、py_compile 全绿（全部 RC=0）。
- SDK 镜像：新增 `tools/test_xmnpu_onnx_ncl1d_bcast_pos.py`、`notes/xmnpu-p1-ncl1d-bcast-pos.md`、`notes/xmnpu-p3-sdk-sync-20261228-r96.md`；更新 `tools/xmnpu_lowering.py`、`tools/test_xmnpu_onnx_ncl1d_bcast.py`、`notes/xmnpu-toolchain-status.md` §150、`notes/xmnpu-v1-acceptance.md` Round 96 注、本 README、`CHANGELOG.md`；root `README.md` 同步；`diff -q` 校验字节一致；计数/校准见同步记录。

## 2026-12-28 Round 95：P1 rank-3 NCL Slice/Split 主机 lowering 集成（host-only）

- 仅 cherry-pick `qwen/slice-split@613e59e` 单提交（4 files +1086/-2：`tools/xmnpu_lowering.py` +166/-2、`tools/test_xmnpu_onnx_slice1d.py` 411 行新建、`tools/test_xmnpu_onnx_split1d.py` 376 行新建、`notes/xmnpu-p1-ncl1d-slice-split.md` 133 行新建）到 `52b9ddb`（Round 94 同步提交）；无冲突，提交 `ed78efb`，diff vs `52b9ddb` 4 files +1086/-2；保留 R94/R93/R91/R89–R90 全部内容；IR registry 87、LOWERING_OPS 49 不变。
- 语义：rank-3 NCL `[N,C,L]` f16 `Slice`/`Split` 主机 lowering（消费并产出 `ncl1d` lifted 表示，物理 NHWC `[N,1,L,Cp]`、逻辑 `[N,C,L]`，输出恒写 rank-4 lifted ncl1d ready；`_lower_slice` 提前 `_ensure_ready` 并将既有通道 step 检查加 `and not r.get("ncl1d")` 守卫；新增 `_ncl1d_geom`/`_lower_slice_ncl1d`/`_lower_split_ncl1d`）。纯拷贝/重排，纯 Slice/Split max error 0，链式 0.000460885/0.000307381（ATOL_CHAIN=2e-2）。**fail-closed**：C 轴 step>1 `E_LOWERING`（hint 改写通道轴 Gather/逐通道 Slice 链）、负 step 全局拒绝、多轴 Slice `E_LOWERING`、strided N/L 上限 `length≤4096`/`N*length≤4096`（`rows≤65535`）、零尺寸输出/段 `E_SHAPE_INFER`、split 段和≠轴维 `E_SHAPE_INFER`、axis 越界 `E_ATTR_VALUE`、动态 shape/非 const 属性不支持。无新 ELF/kernel/runtime/plan ABI；不改 guard/preflight/waiver/阈值/默认行为/融合框架/QA/验收口径/模型注册表结论。
- 测试：slice1d 38/38、split1d 33/33、slice 8/8、lowering 311/311、IR 36/36、passes 35/35、guard 209/209、preflight 65/65、conv1d 13、conv1d_batch 19、conv_batch 15、convtranspose 33、convtranspose_batch 24、concat1d 32、pad1d 65、pool1d 144、gap1d 111、gmp1d 76、globalmaxpool 86、bn1d 41、io_ncl1d 52、p4_evidence 8/8、ulp_report 23/23（1 条件 SKIP：无 npz）、e2e_registry 5/5、e2e_model 29/29、QA 26/26、py_compile 全绿（全部 RC=0）。
- SDK 镜像：`tools/xmnpu_lowering.py`、`tools/test_xmnpu_onnx_slice1d.py`、`tools/test_xmnpu_onnx_split1d.py`、`notes/xmnpu-p1-ncl1d-slice-split.md`、`notes/xmnpu-p3-sdk-sync-20261228-r95.md`（新增）；`notes/xmnpu-toolchain-status.md` §149、`notes/xmnpu-v1-acceptance.md` Round 95 注（镜像更新）；root `README.md` 与 `sdk/xmnpu/README.md`、`sdk/xmnpu/CHANGELOG.md` 同步；`diff -q` 校验字节一致。
- 限制：仅主机/离线；未触设备/adb/su/NPU/重启；不 push；**不得写 device proven**；Slice/Split 为 P1 主机支持，未真机验证。

## 2026-12-28 Round 94：P4 证据矩阵 + 严格 ULP 诊断只读工具集成（host-only）

- 仅 cherry-pick `qwen/p4-matrix@337d226`（3 files +1463：`tools/xmnpu_p4_evidence.py` 912、`tools/test_xmnpu_p4_evidence.py` 416、`notes/xmnpu-p4-evidence-matrix.md` 135）与 `qwen/ulp-diag@f1ee33d`（3 files +1313：`tools/xmnpu_ulp_report.py` 734、`tools/test_xmnpu_ulp_report.py` 444、`notes/xmnpu-p4-ulp-diag.md` 135）到 `08c47f2`（Round 93 校准提交）；均无冲突，提交 `1b0ae1f`/`76528d3`，diff vs `08c47f2` 6 files +2776。
- 两工具均为只读诊断/复核：P4 证据矩阵（声明 vs 重算计数 mismatches=0，如实标记缺口）；严格 ULP 诊断（现状 strict ≤2 ULP Fail、atol 门禁 Pass，Path A/C 口径决策仍待用户确认，不宣告达标）。不改编译器/内核/runtime/ELF/plan/guard/preflight/阈值/验收口径/模型注册表结论。
- 测试：p4_evidence 8/8、ulp_report 23/23（1 条件 SKIP）；主机回归 IR 36/36、lowering 311/311、passes 35/35、e2e_registry 5/5、e2e_model 29/29、QA 26/26、py_compile 全绿（全部 RC=0）。
- SDK 镜像：`tools/xmnpu_p4_evidence.py`、`tools/test_xmnpu_p4_evidence.py`、`tools/xmnpu_ulp_report.py`、`tools/test_xmnpu_ulp_report.py`、`notes/xmnpu-p4-evidence-matrix.md`、`notes/xmnpu-p4-ulp-diag.md`、`notes/xmnpu-p3-sdk-sync-20261228-r94.md`（新增）；`notes/xmnpu-toolchain-status.md`、`notes/xmnpu-v1-acceptance.md`（镜像更新）；root `README.md`、`notes/xmnpu-toolchain-status.md` §148、`notes/xmnpu-v1-acceptance.md` Round 94 注同步。
- 限制：仅主机/离线；未触设备/adb/su/NPU/重启；不 push；**不得写 device proven**；严格 ULP 达标口径（Path A/C）仍待用户确认。

## 2026-12-26 Round 93：P1 rank-3 NCL `[N,C,L]` f16 Concat 主机 lowering 集成（host-only）

- 仅 cherry-pick `qwen/concat1d@fdf545e` 单提交（父 `67acc35`；3 files +894/-1：`tools/xmnpu_lowering.py` +129/-1、`tools/test_xmnpu_onnx_concat1d.py` +32 新建（32/32）、`notes/xmnpu-p1-concat1d.md` +138 新建）到 `1dbf705`（Round92）；**未 pick 基线 `67acc35`**（= Round90，已在 main）；自动合并 `_finish` hunk（上游 `nb *= shape[0] * shape[2] * r["Cp"]` 与 R91 Pad1d 已有 `nb *= N*W*Cp` 语义等价），提交 `8d68359`，diff vs `1dbf705` 3 files +889/-0；保留 R91 Pad1d、R92 证据/验收计数口径、R89/R90 ncl1d 链；IR registry 87、LOWERING_OPS 49 不变。
- 语义：rank-3 NCL `[N,C,L]` f16 `Concat` 主机 lowering（axis 0/1/2 + 负 axis）：全输入 ncl1d 时进入 `_lower_concat_ncl1d`（axis-wise copy2d，axis1 仅拷贝逻辑 C 通道、输出 `Cp_out=align16(Co)` 重对齐）；**全 NLC 保持既有 Concat 路径字节不变**；**NCL/NLC 混用 fail-closed `E_LOWERING`**；`_finish` rank-3 NCL 输出 buffer 定尺修复为 `N*L*Cp`（修复 C 轴非对齐欠定尺）；纯 Concat bit-exact（max error 0），链式最大误差 0.00096488；rank-5/axis 越界/维度不匹配 fail-closed；无新 ELF/kernel/runtime/plan ABI。
- 测试：新增 `tools/test_xmnpu_onnx_concat1d.py` **32/32 PASS**；主机回归 **42 条目 + QA 26/26 全绿**（全部 RC=0）；py_compile 通过。
- SDK 镜像：`tools/xmnpu_lowering.py`、`tools/test_xmnpu_onnx_concat1d.py`、`notes/xmnpu-p1-concat1d.md`、`notes/xmnpu-toolchain-status.md`、`notes/xmnpu-v1-acceptance.md`、`notes/xmnpu-p3-sdk-sync-20261226-r93.md`；root `README.md`、`notes/xmnpu-toolchain-status.md` §147、`notes/xmnpu-v1-acceptance.md` Round 93 注同步。
- 限制：仅主机/离线；未触设备/adb/su/NPU/重启；不 push；**不得写 device proven**；Concat1d 为 P1 主机支持，未真机验证，无新 ELF/kernel/runtime/plan ABI。

## 2026-12-26 Round 92：证据/验收计数口径收尾（host-only，不改设备证据）

- 统一计数口径并落文档/注册表：真实模型真机通过 = 15 f16 + 2 int8 = 17；5 个合成非 CNN 单列（独立设备门禁 5/5，不计入 17）；tinyyolov3 非目标 local fail；23 模型 device_pass 22 = 17 + 5。Gate M1 PASS、验收 1 PASS、验收 2/3/4 PARTIAL；Gate M4 项1 PASS、项2/3/4 PARTIAL。
- `models/models.json`（root 模型库，不同步 SDK）：新增顶层 `device_pass_counts` 与 `e2e_summary.real_model_device_pass`/`synthetic_noncnn_device_pass`/`clarified_at`；更新 `non_v1_diagnostic_note`/`e2e_summary.note`/`report_consistency.non_v1_report_note`；保留 `m1_*_int8.json` 历史 dry_run/fail 快照与 e2e 结果/plan_sha 不改写（`e2e_summary.updated_at` 仍 2026-12-25）。
- `tools/test_xmnpu_e2e_registry.py` 增计数断言（5/5）；同步 `notes/xmnpu-v1-acceptance.md`、`notes/xmnpu-toolchain-status.md` §146、`notes/xmnpu-p4-final.md`、`notes/xmnpu-p3-sdk-sync-20261226-r92.md`。
- 主机回归：registry 5/5、e2e 29/29、IR 36/36、lowering 311/311、robustness 40/40、QA 26/26、py_compile，全绿。
- 限制：仅主机/离线；未触设备/adb/su/NPU/重启；不 push；不得写 device proven；无编译器/内核/runtime/ELF/plan 行为改动。

## 2026-12-26 Round 91：P1 rank-3 NCL `[N,C,L]` f16 Pad 主机 lowering 集成（host-only）

- 仅 cherry-pick `qwen/pad1d@8102568` 单提交（父 `eb08fcf`；3 files +690/-5：`tools/xmnpu_lowering.py` +105/-5、`tools/test_xmnpu_onnx_pad1d.py` +492 新建（65/65）、`notes/xmnpu-p1-pad1d.md` +93 新建）；**未 pick 基线 `eb08fcf`**（= Round89，已在 main）；基线 `67acc35`，自动合并无文本冲突，提交 `887a788`；保留 `_f32_activation_layout` 14 元组、`_lower_elementwise` `ncl1d_ctx`、`_ncl1d_const_bias_buf`、`_init_state` ncl_lift 消费者七者与 R84–R90 全部行为；IR registry 87、LOWERING_OPS 49 不变。
- 语义：rank-3 NCL `[N,C,L]` f16 `Pad`；pads 顺序 **NCL `[n0,c0,l0,n1,c1,l1]`**（`ncl1d_in` 判定 `ncl1d and rank==4 and H==1`），否则 legacy NLC 顺序；constant 0 用 copy2d，C pad 时 `Cp_out=align16(OC)` 重对齐（如 18→32）；reflect 仅 L 轴，N/C 轴 pad 或 `pl0/pl1>=L` → `E_LOWERING`；输出保持 `ncl1d` lifted-ready 元数据，下游 Conv1d/Pool1d/Activation/BN1d 与 Stage C pack/unpack 兼容；修复 NCL 输入校验 tuple 顺序 bug 与 rank-3 输出物理 buffer sizing（`nb *= N*W*Cp`）；rank-2 NC/rank-3 NLC/rank-4 NCHW Pad 行为字节不变；fail-closed：edge/constant_value≠0/负 pads/rank-5/f64/动态 shape/NLC↔NCL 混用；无新 ELF/kernel/runtime/plan ABI。
- 测试：新增 `tools/test_xmnpu_onnx_pad1d.py` **65/65 PASS**（独立 numpy fp32 参考 + `GC.interpret`；实测最大误差 0.011920，atol 2e-2、Cp 重对齐 3e-2）；主机回归 **61 条目 + QA 26/26 全绿**（全部 RC=0；详见 `notes/xmnpu-p3-sdk-sync-20261226-r91.md`）。
- 限制：仅主机/离线；未触设备/adb/su/NPU/重启；不 push；**不得写 device proven**；N>4096 且 C pad 受 copy2d 节点上限约束。

## 2026-12-26 Round 90：P1 rank-3 NCL 通道偏置广播 `[C,1]`/`[1,C,1]` 主机 lowering 集成（host-only）

- 仅 cherry-pick `qwen/ncl1d-bcast@1cacd66` 单提交（父 `3a80c6c`；3 files +606/-13：`tools/xmnpu_lowering.py` +57/-13、`tools/test_xmnpu_onnx_ncl1d_bcast.py` +431 新建（38/38）、`notes/xmnpu-p1-ncl1d-bcast.md` +118 新建）到 `eb08fcf`（保留 R80–R89 全部内容，含 R84 GAP1d、R85 Pool1d Stage B、R86 GMP rank-4、R87 GMP rank-3、R88 BN1d、R89 ncl1d 激活/Add-Sub-Mul）；**未 pick `3a80c6c`**（Stage A，已在 main `ac2968b`）；自动合并无文本冲突，提交 `3434553`；保留 `_init_state` ncl_lift 消费者七者、`_f32_activation_layout` 14 元组/ncl1d、`_lower_elementwise` ncl1d_ctx；IR registry 87、LOWERING_OPS 49 不变；未改 `xmnpu_ir.py`/`xmnpu_onnx_importer.py`/guard/preflight/阈值/默认行为/ELF/内核库/runtime/plan ABI/QA。
- 语义：rank-3 NCL `[N,C,L]` f16 `Add`/`Sub`/`Mul` 常量 `[C,1]`/`[1,C,1]` 通道偏置广播（常量可在任一操作数位置；Sub 保持 ONNX 顺序），物化完整 NHWC f16 缓冲 `[N,1,L,Cp]`（每通道行 `N*L` 重复、填充 `[C,Cp)` 置零；按 `N*L*Cp` 增长）；标量广播与双 ncl1d 同形保持；位置/批次广播（`[C,L]`/`[1,C,L]`/`[N,C,1](N>1)`/`[1,1,L]`/`[1,C]`/rank-1 `[C]` 可广播情形）仍 fail-closed；rank-3 NLC/rank-4/rank-2 不变。R89/BN1d 限制更新为「通道偏置 `[C,1]`/`[1,C,1]` 已支持；其他非标量广播仍不支持」。
- 测试：新增 `tools/test_xmnpu_onnx_ncl1d_bcast.py` **38/38 PASS**（26 正例 + 12 负例；独立 numpy fp32 参考 + `GC.interpret`；正例最大误差 0.013078，ATOL=2e-2）；主机回归 **59 条目 + QA 26/26 全绿**（全部 RC=0；ncl1d_bcast 38、ncl1d_act 23、bn1d 41、gmp1d 76、globalmaxpool 86、pool1d 144、gap1d 111、io_ncl1d 52、IR 36、lowering 311、lowering_extra 65、conv/ct 系列、range/onehot/cumsum、matmul 系列、convgen 43、combos 1、model_lib 8、passes 35、erf 12、topk 26、argmaxmin 18、gather/scatter 系列、guard 209、conv_guard 11、preflight 65、runner_preflight 14、frame_manifest 13、ULP 2 PASS、io_cache 17、memplan 40、tilegen 190、conv_ops 17、onnx_int8 3、int8_graph_compile 16、int8_quant_dd PASS、int8_qdq 6、int8_qadd 6、compile 32、onnx_conv --local-only 9、fsr402_scale PASS、QA 26/26（35.1s））；py_compile 通过；夹具临时只读 symlink 后删除。
- 限制：仅主机/离线；未触设备/adb/su/NPU/重启；不 push；**不得写 device proven**；仅常量通道偏置 `[C,1]`/`[1,C,1]`，其他非标量广播仍 fail-closed；物化缓冲按 `N*L*Cp` 增长（无 stride-0 TMA）；无新 ELF/kernel/runtime/plan ABI。计数/校准见 `notes/xmnpu-p3-sdk-sync-20261226-r90.md`。

## 2026-12-26 Round 89：P1 rank-3 NCL 逐点激活/Add-Sub-Mul 主机 lowering 集成（host-only）

- 仅 cherry-pick `qwen/relu-ncl1d@3a80c6c` 单提交（父 `1422979`；3 files +630/-31：`tools/xmnpu_lowering.py` +156/-31、`tools/test_xmnpu_onnx_ncl1d_act.py` +361 新建（23/23）、`notes/xmnpu-p1-ncl1d-act.md` +113 新建）到 `27dee4b`（保留 R80–R88 全部内容，含 R84 GAP1d、R85 Pool1d Stage B、R86 GMP rank-4、R87 GMP rank-3、R88 BN1d）；**未 pick `1422979`**（已在 main 以 `7d8db32` 存在）；与 R87/R88 自动合并无冲突，提交 `ac2968b`；diff vs `27dee4b` 为 **3 files +630/-31**；`_init_state` rank-3 `ncl_lift` 消费者保持**七者**（`Conv`/`ConvTranspose`/`MaxPool`/`AveragePool`/`GlobalAveragePool`/`GlobalMaxPool`/`BatchNormalization`）；IR registry 87、`LOWERING_OPS` 49 不变；无新 ELF/kernel/runtime/plan ABI/guard/preflight/waiver/阈值/默认行为/融合框架/QA 改动。
- 语义：rank-3 NCL `[N,C,L]` f16 逐点链路主机 lowering。`Relu` 支持 ncl1d lifted ready（`_f32_activation_layout` 14 元组 + `ncl1d` 字段、`_ready_after_f32_activation(..., ncl1d=...)`、`_lower_elementwise` ncl1d_ctx），覆盖 `Conv1d/MaxPool1d/AveragePool1d/GAP1d/BN1d → Relu`（`GAP1d→Relu` 仅 `L==1`）；同路径一元 `Neg`/`Abs`/`Clip`/`LeakyRelu`/`HardSigmoid`/`HardSwish` 支持 ncl1d lifted；`Add`/`Sub`/`Mul` 支持两个 ncl1d 同形或一个 ncl1d + 常量标量广播；**非标量常量广播（NCL 通道/位置广播）fail-closed**；rank2/rank3 NLC/rank4 不变；rank5/f64/f32 compile/动态 shape/NLC-NCL 混用 fail-closed。
- 测试：新增 `tools/test_xmnpu_onnx_ncl1d_act.py` **23/23 PASS**（20 正例 + 3 负例；f16 max_abs 0.000199–0.009853；主机 ad-hoc 探针另验 6 个一元激活与双 ncl1d Sub/Mul）；主机回归 **58 条目 + QA 26/26 全绿**（全部 RC=0；ncl1d_act 23/23、bn1d 41/41、gmp1d 76/76、globalmaxpool 86/86、pool1d 144/144、gap1d 111/111、io_ncl1d 52/52、IR 36/36、lowering 311/311、lowering_extra 65/65、guard 209/209、preflight 65/65、runner_preflight 14/14、frame_manifest 13/13、memplan 40/40、tilegen 190/190、compile 32/32、QA 26/26 等；其余见同步记录）。
- 限制：仅主机/离线；未触设备/adb/su/NPU/重启；不 push；**不得写 device proven**；R88 “rank-3 BN→逐点链未支持”限制已更新为 Relu 与 Add/Sub/Mul（标量/双 ncl1d）现支持、其余非标量广播仍不支持；rank-3 NLC、rank-5、f64/f32 compile、动态 shape、NLC-NCL 混用 fail-closed。计数/校准见 `notes/xmnpu-p3-sdk-sync-20261226-r89.md`。

## 2026-12-26 Round 88：P1 rank-3 NCL `[N,C,L]` f16 BatchNormalization Stage A 主机 lowering 集成（host-only）

- 集成 `qwen/bn1d@1422979` 单提交（父 `7bd7670`；3 files +821/-12：`tools/xmnpu_lowering.py` +88/-12、`tools/test_xmnpu_onnx_bn1d.py` +627 新建、`notes/xmnpu-p1-bn1d.md` +106 新建）到 `d18f9fe`（保留 Round80–R87 全部内容，含 R84 GAP1d、R85 Pool1d Stage B、R86 GMP rank-4 Stage A、R87 GMP rank-3 Stage B）；唯一冲突在 `_init_state` rank-3 `ncl_lift` 消费者元组与注释（分支基线五者 + `BatchNormalization`，main 六者含 `GlobalMaxPool`），按语义取**七者**（`Conv`/`ConvTranspose`/`MaxPool`/`AveragePool`/`GlobalAveragePool`/`GlobalMaxPool`/`BatchNormalization`，:483-485），提交 `7d8db32`；diff vs `d18f9fe` **3 files +821/-11**；IR registry **87 不变**（`LOWERING_OPS` **49 不变**）。ONNX **rank-3 NCL `[N,C,L]` `BatchNormalization` f16 主机 lowering（Stage A，standalone）**：推理 `training_mode=0`、静态 shape、N≥1、C≥1、L≥1、常量 `scale/B/mean/var [C]`；逻辑 `[N,C,L]`、物理 NHWC `[N,1,L,Cp]`（`Cp=align16(C)`，H=1 物理 MFM）；`_init_state` `ncl_lift` 消费者含 `BatchNormalization`；`_ncl_operand_ready_for_bn`（:2743-2796）接受 rank-4 lifted `[N,C,1,L]`（`H==1`）与 rank-3 GAP `[N,C,1]`（`H==W==L==1`）；`_lower_standalone_bn`（:2798-2862）rank-3 分支（:2807-2816）与 rank-4 共享 f32 affine：`sc=scale/sqrt(var+eps)`、`sh=bias-mean*sc`（:570-572），`dense_f16_f32 -> tile_mul_f32 -> tile_add_f32 -> dense_f32_f16`（:2835-2854），full32 广播按 `N*L` 重复（:2836-2840），**仅最后舍入 f16**；rank-3 与 rank-4 `[N,C,1,L]` 同仿射物理输出**逐位一致**（误差 0.0）；**rank-4 路径逐字节不变**；R84–R87 行为保留。
- 限制：rank-2/rank-5、NLC rank-3、f64/f32 compile、动态 shape、`training_mode=1`、`spatial!=1`、`epsilon<0`、extra outputs、`scale/B/mean/var` 长度/dtype 不符、非常量操作数、输出 shape 不符等 fail-closed（结构化 `E_*`）；**BN→逐点（Relu/Add 等）链在 rank-3 当时未支持**（elementwise 不接受 ncl1d lifted buffer；Round 89 已补齐 Relu 与 Add/Sub/Mul 标量/双 ncl1d，其余非标量广播仍不支持）；BN 折叠（post-conv / `BN->Conv`）为基线 rank-agnostic 能力，测试确认 rank-3 `folded_bn=1` 与 `BN->Conv1d` 正常，不夸大；**Stage A 真机未做**（仅主机/离线，未触设备/adb/su/NPU，不 push，**不得写 device proven**）；无新 ELF/kernel/runtime/plan ABI；未改 `xmnpu_ir.py`/`xmnpu_onnx_importer.py`/registry/guard/preflight/阈值/默认行为/融合框架/QA/waiver。
- 新增/更新测试：`tools/test_xmnpu_onnx_bn1d.py` **41/41 PASS**（独立 numpy f32 仿射参考，f16 参考 `max_abs 0.000488–0.001953`，atol 2e-2；rank-3 vs rank-4 逐位一致；11 负例）；`tools/test_xmnpu_onnx_gmp1d.py` 76/76；`tools/test_xmnpu_onnx_globalmaxpool.py` 86/86；`tools/test_xmnpu_onnx_pool1d.py` 144/144；`tools/test_xmnpu_onnx_gap1d.py` 111/111；`tools/test_xmnpu_io_ncl1d.py` 52/52；`tools/test_xmnpu_ir.py` 36/36；`tools/test_xmnpu_lowering.py` 311/311；`tools/test_xmnpu_p1_lowering_extra.py` 65/65；新增 `notes/xmnpu-p3-sdk-sync-20261226-r88.md`。
- 回归（`.tmp_flash_r88/`，全部 RC=0，56→**57 条目 + QA 26/26**，fixtures 仅临时只读 symlink 后删除）：py_compile PASS；bn1d 41/41；gmp1d 76/76；globalmaxpool 86/86；pool1d 144/144；gap1d 111/111；io_ncl1d 52/52；IR 36/36；lowering 311/311；lowering_extra 65/65；conv1d 13/13；conv1d_batch 19/19；conv_batch 15/15；conv_diag 6/6；convtranspose 33/33；ct_batch 24/24；ct1d 30/30；ct1d_batch 35/35；range 19/19；onehot 21/21；cumsum 24/24；matmul_bcast 37/37；matmul_b3 30/30；matmul_batch 19/19；gemm_rank2_m 46/46；matmul_rank2_m 24/24；convgen 43/43；combos 1/1；model_lib 8/8；passes 35/35；erf 12/12；topk 26/26；argmaxmin 18/18；gather 12/12；scatter 12/12；gather_nd 15/15；gather_elements 15/15；scatter_elements 16/16；gather_k64 13/13；guard 209/209；conv_guard 11/11；preflight 65/65；runner_preflight 14/14；frame_manifest 13/13；ULP 2 PASS；io_cache 17 PASS；memplan 40/40；tilegen 190/190；conv_ops --check-tpl 17/17；onnx_int8 3/3；int8_graph_compile 16/16；int8_quant_dd PASS；int8_qdq 6/6；int8_qadd 6/6；compile 32/32；onnx_conv --local-only 9/9；fsr402_scale PASS（errs=0）；QA 26/26（FAILS []，35.2s；首跑因 `models/golden` 缺 `*.npz` 只读 symlink 失败，补夹具重跑全绿）。

## 2026-12-26 Round 87：P1 rank-3 NCL `[N,C,L]` f16 GlobalMaxPool Stage B 主机 lowering 集成（host-only）

- 集成 `qwen/gmp-rank3@f92887b` 单提交（父 `c5e6d21`；4 files +626/-33：`tools/xmnpu_lowering.py` +83/-22、`tools/test_xmnpu_onnx_gmp1d.py` +426 新建、`tools/test_xmnpu_onnx_globalmaxpool.py` +10/-6、`notes/xmnpu-p1-globalmaxpool.md` +107/-5）到 `7bd7670`（保留 Round80–R86 全部内容，含 R84 GAP1d、R85 Pool1d Stage B 与 R86 GMP rank-4 Stage A）；**仅 pick f92887b，不 pick `c5e6d21`**（rank-4 Stage A 已在 main `2ccb7e2`）；唯一冲突在 `_init_state` rank-3 NCL 消费者元组与注释，按语义取并集六者（`Conv`/`ConvTranspose`/`MaxPool`/`AveragePool`/`GlobalAveragePool`/`GlobalMaxPool`），提交 `06d7c0d`；diff vs `7bd7670` **4 files +629/-38**；IR registry **87 不变**（`LOWERING_OPS` 49 不变）。ONNX **rank-3 NCL `[N,C,L]` `GlobalMaxPool` f16 主机 lowering（Stage B）**：逻辑 `[N,C,L]`→`[N,C,1]`、物理 NHWC `[N,1,1,Cp]`（`Cp=align16(C)`）；`_lower_gmp`（:4639）路由 `_lower_gmp_rank3`（:4708），校验输出 `[N,C,1]`/非正维度/NCL lifted 输入（`ncl1d` 且 `rank==4,H==1`，物理 `[N,1,L,Cp]`）/布局/`Cp<=MAX_DIM` 后复用 `xmnpu_ops.reduce_f16 mode="max"`（outer=N, D=L, inner=Cp；同 ReduceMax 原语）；输出 ready 条目带 `ncl1d`（io_entry/pack/unpack 走 NCL 边界）；NaN 传播/平局同 ReduceMax（`tile_max_f16 -> np.maximum`）；无 gap-max 内核、无新 ELF/kernel/runtime/plan ABI；**rank-4 路径不变**；importer/`xmnpu_ir.py` 未改。
- 限制：rank-5、f64、动态 shape、错误输出 shape、非正维度、plain NLC、const NLC（负例需 `fold_constants=False`，fold=True 会被 importer 常量折叠）、rank-3 通道交换视图、`Cp>MAX_DIM` fail-closed；**Stage B 真机未做**（仅主机/离线，未触设备/adb/su/NPU，不 push，**不得写 device proven**）；未改 guard/preflight/阈值/默认行为/ELF/内核库/runtime/plan ABI/QA/waiver。
- 新增/更新测试：`tools/test_xmnpu_onnx_gmp1d.py` **76/76 PASS**（独立 numpy fp32 显式 max 参考，max_abs=0.0 逐位一致，NaN 传播）；`tools/test_xmnpu_onnx_globalmaxpool.py` 保持 **86/86 PASS**（rank-3 负例改输出 shape 负例）；`tools/test_xmnpu_onnx_pool1d.py` 144/144；`tools/test_xmnpu_onnx_gap1d.py` 111/111；`tools/test_xmnpu_io_ncl1d.py` 52/52；`tools/test_xmnpu_ir.py` 36/36；`tools/test_xmnpu_lowering.py` 311/311；`tools/test_xmnpu_p1_lowering_extra.py` 65/65；新增 `notes/xmnpu-p3-sdk-sync-20261226-r87.md`。
- 回归（`.tmp_flash_r87/`，全部 RC=0，56 条目 + QA 26/26，fixtures 仅临时只读 symlink 后删除）：py_compile PASS；globalmaxpool 86/86；gmp1d 76/76；pool1d 144/144；gap1d 111/111；io_ncl1d 52/52；IR 36/36；lowering 311/311；lowering_extra 65/65；conv1d 13/13；conv1d_batch 19/19；conv_batch 15/15；conv_diag 6/6；convtranspose 33/33；ct_batch 24/24；ct1d 30/30；ct1d_batch 35/35；range 19/19；onehot 21/21；cumsum 24/24；matmul_bcast 37/37；matmul_b3 30/30；matmul_batch 19/19；gemm_rank2_m 46/46；matmul_rank2_m 24/24；convgen 43/43；combos 1/1；model_lib 8/8；passes 35/35；erf 12/12；topk 26/26；argmaxmin 18/18；gather 12/12；scatter 12/12；gather_nd 15/15；gather_elements 15/15；scatter_elements 16/16；gather_k64 13/13；guard 209/209；conv_guard 11/11；preflight 65/65；runner_preflight 14/14；frame_manifest 13/13；ULP 2 PASS；io_cache 17 PASS；memplan 40/40；tilegen 190/190；conv_ops --check-tpl 17/17；onnx_int8 3/3；int8_graph_compile 16/16；int8_quant_dd PASS；int8_qdq 6/6；int8_qadd 6/6；compile 32/32；onnx_conv --local-only 9/9；fsr402_scale PASS（errs=0）；QA 26/26（FAILS []，35.7s）。

## 2026-12-26 Round 86：P1 rank-4 NCHW f16 GlobalMaxPool Stage A 主机 lowering 集成（host-only）

- 集成 `qwen/globalmaxpool@c5e6d21` 单提交（父 `00f008a`；3 files +547/-1：`tools/xmnpu_lowering.py` +74/-1、`tools/test_xmnpu_onnx_globalmaxpool.py` +361 新建、`notes/xmnpu-p1-globalmaxpool.md` +113 新建）到 `753627a`（保留 Round80–R85 全部内容，含 R84 GAP1d 与 R85 Pool1d Stage B）；唯一冲突 hunk 在 `_lower_gap`/`_lower_gap_rank3` 与新增 `_lower_gmp` 之间，按语义并集解决（保留 R84 `_lower_gap_rank3` 并追加 `_lower_gmp`），提交 `2ccb7e2`；diff vs `753627a` **3 files +547/-1**；IR registry **87 不变**（`LOWERING_OPS` 48→49）。ONNX **rank-4 NCHW `GlobalMaxPool` f16 主机 lowering（Stage A）**：逻辑 `[N,C,H,W]`→`[N,C,1,1]`、物理 NHWC `[N,1,1,Cp]`（`Cp=align16(C)`）；`_lower_gmp`（:4638）复用 `xmnpu_ops.reduce_f16 mode="max"`（outer=N, D=H*W, inner=Cp；同 ReduceMax axes={2,3} keepdims=1）；NaN 传播/平局同 ReduceMax；无 gap-max 内核、无新 ELF/kernel/runtime/plan ABI；importer 未改；NHWC 图输入经 Transpose `[0,3,1,2]` 视图支持，直接 NHWC 逻辑视图拒绝。
- 限制：仅 rank-4 NCHW f16 主机 lowering；rank-3 NCL、rank-5、f64、动态 shape、直接 NHWC 逻辑视图、错误输出 shape、非正维度、带属性、`Cp>MAX_DIM` fail-closed；**Stage B 真机未做**（仅主机/离线，未触设备/adb/su/NPU，不 push，**不得写 device proven**）；未改 guard/preflight/阈值/默认行为/ELF/内核库/runtime/plan ABI/QA/waiver；`xmnpu_ir.py`/`xmnpu_onnx_importer.py` 未改；R84 GAP1d `_init_state` `ncl_lift` 消费者仍为 Conv/ConvTranspose/MaxPool/AveragePool/GlobalAveragePool 五者。
- 新增/更新测试：`tools/test_xmnpu_onnx_globalmaxpool.py` **86/86 PASS**（max_abs=0.0，逐位一致）；`test_xmnpu_onnx_pool1d.py` 144/144；`test_xmnpu_onnx_gap1d.py` 111/111；`test_xmnpu_io_ncl1d.py` 52/52；`test_xmnpu_ir.py` 36/36；`test_xmnpu_lowering.py` 311/311；`test_xmnpu_p1_lowering_extra.py` 65/65；新增 `notes/xmnpu-p3-sdk-sync-20261226-r86.md`。
- 回归（`.tmp_flash_r86/`，全部 RC=0，fixtures 仅临时只读 symlink 后删除；55 条目 + QA）：py_compile PASS；globalmaxpool 86/86；pool1d 144/144；gap1d 111/111；io_ncl1d 52/52；IR 36/36；lowering 311/311；lowering_extra 65/65；conv1d 13/13；conv1d_batch 19/19；conv_batch 15/15；conv diag 6/6；convtranspose 33/33；convtranspose_batch 24/24；convtranspose1d 30/30；convtranspose1d_batch 35/35；range 19/19；onehot 21/21；cumsum 24/24；matmul_bcast 37/37；matmul_b3 30/30；matmul_batch 19/19；gemm_rank2_m 46/46；matmul_rank2_m 24/24；convgen 43/43；convgen phase2_combos 1/1；model_lib 8/8；passes 35/35；erf 12/12；topk 26/26；argmaxmin 18/18；gather 12/12；scatter 12/12；gather_nd 15/15；gather_elements 15/15；scatter_elements 16/16；gather_k64 13/13；guard 209/209；conv_guard 11/11；preflight 65/65；runner_preflight 14/14；frame_manifest 13/13；ULP 2 PASS；io_cache 17 PASS；memplan 40/40；tilegen 190/190；conv_ops --check-tpl 17/17；onnx_int8 3/3；int8_graph_compile 16/16；int8_quant_dd PASS；int8_qdq 6/6；int8_qadd 6/6；compile 32/32；onnx_conv --local-only 9/9；fsr402_scale PASS（errs=0）；QA 26/26（FAILS []，35.8s）。

## 2026-12-26 Round 85：P1 rank-3 NCL 1D MaxPool/AveragePool Stage B（N≥1）f16 主机 lowering 集成（host-only）

- 集成 `qwen/pool1d-batch` 单提交 `9febfe2`（父 `c747667`；3 files +220/-78：`tools/xmnpu_lowering.py` +12/-13、`tools/test_xmnpu_onnx_pool1d.py` +140/-18、`notes/xmnpu-p1-pool1d.md` +68/-47）到 main `4e078fb`（保留 Round80–R84 全部内容，含 R82 Pool1d Stage A、R83 边界 IO rank-3 NCL Stage C 与 R84 rank-3 NCL GlobalAveragePool Stage A）；**无冲突自动合并**，提交 `cb8b5d2`；diff vs `4e078fb` **3 files +220/-78**；IR registry 87 不变。ONNX rank-3 NCL `[N,C,L]` `MaxPool`/`AveragePool` f16 主机 lowering 扩展到 **batch N≥1（Stage B）**：`_pool_common_1d`（:4372）移除 `N != 1` 门禁（仅删门禁 + docstring + hint（:6343），+12/-13）；两条发射路径本就 batch-aware（`xmnpu_kernels_pool` 逐 batch `src_off`/`dst_off`；gather+tile fallback `dims=[N,H*W,Cp]` + 逐 batch `copy2d`），N>1 无需逐 batch 分解；沿用 Stage A 升维 `[N,C,1,L]`（`KH=1,KW=K`、pad `[0,p_begin,0,p_end]`、stride `[1,s]`）与 NCL/NHWC io 契约。**N=1 与 rank-4 2D pool 行为逐字节不变**；R84 GAP1d 保留（`_init_state` `ncl_lift` 消费者含 `Conv`/`ConvTranspose`/`MaxPool`/`AveragePool`/`GlobalAveragePool` 五者；`_lower_gap`/`_lower_gap_rank3`/`_materialize_gap` 未改）；**Stage C 已在 main**（io_ncl1d 52/52 仍在）；Gap1d 111/111 仍在；上游 `notes/xmnpu-p1-pool1d.md` 保留分支基线历史表述。
- 限制：**fail-closed**：rank-5 3D pool、dilation>1、ceil_mode=1、非 f16/f32、动态 shape、量化、storage_order!=0、空窗口、AveragePool 全 pad `cip=0`、rank-3 NLC 等保持拒绝；schema：MaxPool pad `-inf`、AveragePool pad 贡献 0（`cip=1` 除数恒 K，`cip=0` 除有效槽数）、逐 batch 独立无串扰；语义/数值对拍独立显式循环 numpy fp32 参考（atol=rtol=2e-2，链式 3e-2）；无新 ELF/kernel/runtime/plan ABI/guard/preflight/waiver/阈值/默认行为改动；`xmnpu_ir.py`/`xmnpu_onnx_importer.py` 未改；仅主机/离线，未触设备/adb/su/NPU，不 push，**不得写 device proven**。
- 新增/更新测试：`tools/test_xmnpu_onnx_pool1d.py` 92→**144/144**（`max_abs 0.000977`，多 band OL=260 N=2；新增 batch N=2/3/4、非对称 pads、cip、auto_pad、f16 输入、Cp padding、多 band、链式 Conv1d→MaxPool N=2/3 与 MaxPool→MaxPool N=2；删除 N=2 负例）；`tools/test_xmnpu_onnx_gap1d.py` **111/111**；`tools/test_xmnpu_io_ncl1d.py` **52/52**；`tools/test_xmnpu_ir.py` **36/36**；`tools/test_xmnpu_lowering.py` **311/311**；`tools/test_xmnpu_p1_lowering_extra.py` **65/65**；新增 `notes/xmnpu-p3-sdk-sync-20261226-r85.md`。
- 回归（`.tmp_flash_r85/`，全部 RC=0，fixtures 仅临时只读 symlink 后删除；54 条目 + QA）：py_compile PASS；pool1d 144/144；gap1d 111/111；io_ncl1d 52/52；IR 36/36；lowering 311/311；lowering_extra 65/65；conv1d 13/13；conv1d_batch 19/19；conv_batch 15/15；conv diag 6/6；convtranspose 33/33；convtranspose_batch 24/24；convtranspose1d 30/30；convtranspose1d_batch 35/35；range 19/19；onehot 21/21；cumsum 24/24；matmul_bcast 37/37；matmul_b3 30/30；matmul_batch 19/19；gemm_rank2_m 46/46；matmul_rank2_m 24/24；convgen 43/43；convgen phase2_combos 1/1；model_lib 8/8；passes 35/35；erf 12/12；topk 26/26；argmaxmin 18/18；gather 12/12；scatter 12/12；gather_nd 15/15；gather_elements 15/15；scatter_elements 16/16；gather_k64 13/13；guard 209/209；conv_guard 11/11；preflight 65/65；runner_preflight 14/14；frame_manifest 13/13；ULP 2 PASS；io_cache 17 PASS；memplan 40/40；tilegen 190/190；conv_ops --check-tpl 17/17；onnx_int8 3/3；int8_graph_compile 16/16；int8_quant_dd PASS；int8_qdq 6/6；int8_qadd 6/6；compile 32/32；onnx_conv --local-only 9/9；fsr402_scale PASS（本地 full-chain，errs=0）；QA 26/26（FAILS []，35.5s；首跑 17/26 仅因缺 `tools/fsr4/tests` 只读夹具 symlink，补齐后 26/26）。

## 2026-12-26 Round 84：P1 rank-3 NCL GlobalAveragePool（1-D）f16 主机 lowering 集成（host-only）

- 集成 `qwen/gap1d` 单提交 `dd47a94`（父 `54e2adc`；3 files +598/-5；`tools/xmnpu_lowering.py` +68/-5、`tools/test_xmnpu_onnx_gap1d.py` +446 新建、`notes/xmnpu-p1-gap1d.md` +84 新建）到 main `00f008a`（保留 Round80–R83 全部内容，含 R82 Pool1d Stage A 与 R83 边界 IO rank-3 NCL Stage C）；唯一冲突 hunk 在 `_init_state` 的 rank-3 `ncl_lift` 消费者与注释，按语义并集解决（`Conv`/`ConvTranspose`/`MaxPool`/`AveragePool` + `GlobalAveragePool`），提交 `3baad78`；diff vs `00f008a` **3 files +596/-2**；IR registry 87 不变。ONNX `GlobalAveragePool` rank-3 NCL `[N,C,L]` → `[N,C,1]` f16 主机 lowering（Stage A）；`_init_state` `ncl_lift` 含 `GlobalAveragePool`、`_lower_gap`（:4558）rank-3 dispatch → `_lower_gap_rank3`（:4584）、`_materialize_gap`（:1573）rank-3 分支（:1586）。支持 N≥1、C 对齐或 padding（`Cp=_align16(C)`）、L≥1、静态 shape、f16；复用现有 GAP `gap_f16` f32 累加 kernel、`L>1024` gather+tile_add fallback（f16 累加，既有行为）；io_entry 输入 NCL `[N,C,L]`/物理 NHWC `[N,1,L,Cp]`、输出 `[N,C,1]`/物理 `[N,1,1,Cp]`；与 R83 `pack_input`/`unpack_output` 组合往返 **GAP1D_IO_ROUNDTRIP_OK**（max_abs 0.000104）。
- 限制：**rank-4 GAP 行为逐字节不变**；无新 ELF/kernel/runtime/plan ABI/guard/preflight/waiver/阈值/默认行为改动；fail-closed：rank5/NLC const（`fold_constants=False`）/wrong shape/wrong channels/f64 compile 等结构化 `E_*`；`xmnpu_dense.py` overflow `RuntimeWarning` 为既有 rank-4 同样现象；仅主机/离线，未触设备/adb/su/NPU，不 push，**不得写 device proven**。
- 新增/更新测试：`tools/test_xmnpu_onnx_gap1d.py` 新增 **111/111**（max_abs **0.000464**，atol 2e-2；独立 numpy fp32 三重循环参考、手动 staging、10 正例 + 8 负例）；`tools/test_xmnpu_ir.py` **36/36**（registry 87）；`tools/test_xmnpu_lowering.py` **311/311**；`tools/test_xmnpu_p1_lowering_extra.py` **65/65**；`tools/test_xmnpu_onnx_pool1d.py` **92/92**；`tools/test_xmnpu_io_ncl1d.py` **52/52**；新增 `notes/xmnpu-p1-gap1d.md` 与本同步记录。
- 回归（`.tmp_flash_r84/`，全部 RC=0，fixtures 仅临时只读 symlink 后删除；54 条目 + QA）：py_compile PASS；gap1d 111/111；pool1d 92/92；io_ncl1d 52/52；IR 36/36；lowering 311/311；lowering_extra 65/65；conv1d 13/13；conv1d_batch 19/19；conv_batch 15/15；conv diag 6/6；convtranspose 33/33；convtranspose_batch 24/24；convtranspose1d 30/30；convtranspose1d_batch 35/35；range 19/19；onehot 21/21；cumsum 24/24；matmul_bcast 37/37；matmul_b3 30/30；matmul_batch 19/19；gemm_rank2_m 46/46；matmul_rank2_m 24/24；convgen 43/43；convgen phase2_combos 1/1；model_lib 8/8；passes 35/35；erf 12/12；topk 26/26；argmaxmin 18/18；gather 12/12；scatter 12/12；gather_nd 15/15；gather_elements 15/15；scatter_elements 16/16；gather_k64 13/13；guard 209/209；conv_guard 11/11；preflight 65/65；runner_preflight 14/14；frame_manifest 13/13；ULP 2 PASS；io_cache 17 PASS；memplan 40/40；tilegen 190/190；conv_ops --check-tpl 17/17；onnx_int8 3/3；int8_graph_compile 16/16；int8_quant_dd PASS；int8_qdq 6/6；int8_qadd 6/6；compile 32/32；onnx_conv --local-only 9/9；fsr402_scale PASS（本地 full-chain，errs=0）；QA 26/26（FAILS []，35.4s）。

## 2026-12-26 Round 83：P1 边界 IO rank-3 NCL `pack_input`/`unpack_output` 修复集成（host-only）

- 集成 `qwen/io-ncl1d` 单提交 `1c0c907`（父 `54e2adc`；3 files +584/-7；`tools/xmnpu_lowering.py` 自动合并无冲突，提交 `53dbc5b`；保留 Round80 MatMul batch=1 广播、Round81 Range/OneHot 与 Round82 rank-3 NCL 1D MaxPool/AveragePool Stage A 全部内容；IR registry 87 不变）：P1 边界 IO **rank-3 NCL** 修复（Stage C 缺口）。`pack_input`/`unpack_output` 识别 `logical_layout=="NCL"` 的 rank-3 io_entry，逻辑 `[N,C,L]` ↔ 物理 NHWC `[N,1,L,Cp]`（pack：`transpose(0,2,1)` 写入 `phys[:,0,:,:C]`、`Cp-C` 补零、uint8 1D 长度 `N*1*L*Cp*2`；unpack：取 `phys[:,0,:,:C]` `transpose(0,2,1)` 回 `[N,C,L]`、`ascontiguousarray` 后 f32）；新增 `_ncl_rank3` 校验（`Cp<C` 或 `physical_shape != [N,1,L,Cp]` 清晰 `ValueError`；`logical_shape`/`channel_pad` 缺失由 KeyError 改 ValueError）；rank-3 NLC（`linear`/缺失字段）、rank-4 NCHW/NHWC、rank-2 NC、int 路径逐字节不变。
- 限制：仅主机侧边界辅助函数，未改 lowering 算法/张量布局策略/设备路径；设备侧 rank-4 专用 `_unpack_output` 辅助未动；**当前无 NCL 设备路径**——未来 Conv1d/Pool1d 真机若需 NCL 设备路径另处理；无新 ELF/kernel/runtime/plan ABI/guard/preflight/waiver/阈值/默认行为改动；仅主机/离线，未触设备/adb/su/NPU，不 push，**不得写 device proven**。
- 新增/更新测试：`tools/test_xmnpu_io_ncl1d.py` 新增 **52/52**（真实 Conv1d lowerer io_entry、N=1/N=2、C 对齐/不对齐、L∈{1,4,13}、随机/非对称/极端/NaN/inf、f16 输入、退形、手工 Pool1d 等价 entry、NLC/rank4/rank2 回归、负例 ValueError；staged 路径经 legacy interpret 对拍与手动 staging 逐位一致、numpy fp32 Conv1d 参考 max_abs≈1.8e-3 实测 0.001798）；`tools/test_xmnpu_ir.py` **36/36**（registry 87）；`tools/test_xmnpu_lowering.py` **311/311**；`tools/test_xmnpu_onnx_pool1d.py` **92/92**；Round82 真实 Pool1d lowerer io_entry 只读 demo **POOL1D_IO_CONTRACT_OK**（`[1,5,13]→[1,1,13,16]`，Cp=16）；新增 `notes/xmnpu-p1-io-ncl1d.md` 与本同步记录。
- 回归（`.tmp_flash_r83/`，全部 RC=0，fixtures 仅临时只读 symlink 后删除；50 条目 + QA）：py_compile PASS；io_ncl1d 52/52；pool1d 92/92；IR 36/36；lowering 311/311；conv1d 13/13；conv1d_batch 19/19；conv_batch 15/15；conv diag 6/6；convtranspose 33/33；convtranspose_batch 24/24；convtranspose1d 30/30；convtranspose1d_batch 35/35；range 19/19；onehot 21/21；cumsum 24/24；matmul_bcast 37/37；matmul_b3 30/30；matmul_batch 19/19；gemm_rank2_m 46/46；matmul_rank2_m 24/24；convgen 43/43；convgen phase2_combos 1/1；model_lib 8/8；passes 35/35；erf 12/12；topk 26/26；argmaxmin 18/18；gather 12/12；scatter 12/12；gather_nd 15/15；gather_elements 15/15；scatter_elements 16/16；gather_k64 13/13；guard 209/209；conv_guard 11/11；preflight 65/65；runner_preflight 14/14；frame_manifest 13/13；ULP 2 PASS；io_cache 17 PASS；memplan 40/40；tilegen 190/190；conv_ops --check-tpl 17/17；onnx_int8 3/3；int8_graph_compile 16/16；int8_quant_dd PASS；int8_qdq 6/6；int8_qadd 6/6；compile 32/32；onnx_conv --local-only 9/9；fsr402_scale PASS（本地 full-chain，errs=0）；QA 26/26（FAILS []）。

## 2026-12-26 Round 82：rank-3 NCL 1D MaxPool/AveragePool Stage A host lowering 集成（host-only）

- 集成 `qwen/pool1d-stage-a` 单提交 `0f994d9`（父 `b5fc081`；3 files +769/-9；`tools/xmnpu_lowering.py` 自动合并无冲突，提交 `2ebdea5`；保留 Round80 MatMul batch=1 广播与 Round81 Range/OneHot 全部内容；IR registry 87 不变）：ONNX rank-3 NCL `[N,C,L]` MaxPool/AveragePool f16 N=1 Stage A 主机 lowering。`_pool_common_1d`（:4361）升维为等价 2D 几何 `[N,C,1,L]`（`KH=1,KW=K`；pad `[0,p_begin,0,p_end]`；stride `[1,s]`），复用既有 2D pool 路径/kernel 选择；`_lower_pool`（:4497）`out_rank==3` 时登记逻辑 NCL、物理 NHWC `[N,1,OL,Cp]`（:4535-4541，沿用 Conv1d Stage A IO 契约）；支持 MaxPool/AveragePool × kernel{1,2,3} × stride{1,2} × pads{0,非对称} × count_include_pad{0,1} × auto_pad（importer 归一 SAME_UPPER/SAME_LOWER/VALID）；f16 计算。
- 限制：N>1、rank-5、dilation>1、ceil_mode=1、非 f16/f32 dtype、空窗口、AveragePool cip=0 全 pad 窗口、直接 IR auto_pad!=NOTSET 等 fail-closed（`E_LOWERING`/`E_SHAPE_INFER`）；动态 shape/量化不支持；rank-4 2D pool 行为逐字节不变；`pack_input` rank-3 NCL Stage C 属既有缺口本轮未改；无新 ELF/kernel/runtime/plan ABI/guard/preflight/waiver/阈值/默认行为改动；仅主机/离线，未触设备/adb/su/NPU，不 push，不得写 device proven。
- 新增/更新测试：`tools/test_xmnpu_onnx_pool1d.py` 新增 **92/92**（独立显式循环 numpy fp32 参考对拍，容差 2e-2/链式 3e-2，实测 max_abs **0.000935**，多 band OL=260）；`tools/test_xmnpu_ir.py` **36/36**（registry 87）；`tools/test_xmnpu_lowering.py` **311/311**；新增 `notes/xmnpu-p1-pool1d.md` 与本同步记录。
- 回归（`.tmp_flash_r82/`，全部 RC=0，fixtures 仅临时只读 symlink 后删除；51 条目 + QA）：py_compile PASS；pool1d 92/92；IR 36/36；lowering 311/311；conv1d 13/13；conv1d_batch 19/19；conv_batch 15/15；conv diag 6/6；convtranspose 33/33；convtranspose_batch 24/24；convtranspose1d 30/30；convtranspose1d_batch 35/35；range 19/19；onehot 21/21；cumsum 24/24；matmul_bcast 37/37；matmul_b3 30/30；matmul_batch 19/19；gemm_rank2_m 46/46；matmul_rank2_m 24/24；convgen 43/43；convgen phase2_combos 1/1；model_lib 8/8；passes 35/35；erf 12/12；topk 26/26；argmaxmin 18/18；gather 12/12；scatter 12/12；gather_nd 15/15；gather_elements 15/15；scatter_elements 16/16；gather_k64 13/13；guard 209/209；conv_guard 11/11；preflight 65/65；runner_preflight 14/14；frame_manifest 13/13；ULP 2 PASS；io_cache 17 PASS；memplan 40/40；tilegen 190/190；conv_ops --check-tpl 17/17；onnx_int8 3/3；int8_graph_compile 16/16；int8_quant_dd PASS；int8_qdq 6/6；int8_qadd 6/6；compile 32/32；onnx_conv --local-only 9/9；fsr402_scale PASS（本地 full-chain，errs=0）；QA 26/26（FAILS []）。
- 计数/校准见 `notes/xmnpu-p3-sdk-sync-20261226-r82.md`（main ff 后实测）。保持 R72–R81 计数校准与 AGENTS §5 原样。

## 2026-12-26 Round 81：Range + OneHot host MVP 集成（host-only）

- 集成 `qwen/range-onehot` 单提交 `5e3b62c`（父 `ea2496e`，7 files +1071/-7；实际冲突 3 文件按语义解决：`tools/test_xmnpu_ir.py` registry **85→87**（Round77 CumSum 85 + Range/OneHot 2）；`tools/xmnpu_ir.py` 保留 CumSum+Range+OneHot 的 `EXTRA_OPS`/`OP_CATEGORY`/`interpret` 分支；`tools/xmnpu_lowering.py` 保留 CumSum+Range+OneHot 三处显式 `E_LOWERING`；`tools/xmnpu_onnx_importer.py` 自动合并；保留 Round74–R80 全部内容）：ONNX Range（opset 13–17）+ OneHot（opset 16–17）主机 MVP（importer + IR/interpret + 常量折叠）。Range：三标量常量 `start/limit/delta` 共享 T → 一维静态长度 `ceil((limit-start)/delta)`，对齐 ONNX reference/`np.arange`；T 限 `{f32,f64,f16,i16,i32,i64}`；`delta==0` `E_ATTR_VALUE`、非标量 `E_SHAPE_INFER`、非常量 `E_DYNAMIC_SHAPE`、`length>max_numel` `E_LIMIT`。OneHot：indices i32/i64 静态 shape（值可动态）、常量 scalar depth>0、常量 1-D values `[off,on]`；输出 dtype=values dtype、shape=`indices.shape[:axis]+[depth]+indices.shape[axis:]`；axis 归一化（默认 -1，合法 `[-(rank+1),rank+1]`）；负 in-range indices 加 depth 回绕、越界全 off；非常量 depth/values `E_DYNAMIC_SHAPE` 等结构化拒绝。`Graph.interpret` 新增 Range/OneHot 分支；`RANGE_DTYPES`/`range_host`/`range_length`/`onehot_host` 新增。
- 限制：lowering 对 Range/OneHot 显式 fail-closed `E_LOWERING`（host-only，无设备/kernel/runtime/plan ABI）；`_UNSUPPORTED_HINTS` 移除 Range/OneHot；无新 ELF/ABI/guard/preflight/waiver/阈值/默认行为改动；仅主机/离线，未触设备/adb/su/NPU，不 push，不得写 device proven。
- 新增/更新测试：`tools/test_xmnpu_onnx_range.py` 新增 **19/19**；`tools/test_xmnpu_onnx_onehot.py` 新增 **21/21**（固定种子 20261226，对拍 `np.arange`/独立 numpy/ONNX ReferenceEvaluator，最大误差 0 逐位一致）；`tools/test_xmnpu_ir.py` **36/36**（registry 87）；`tools/test_xmnpu_lowering.py` **311/311**；新增 `notes/xmnpu-p1-range-onehot.md` 与本同步记录。
- 回归（`.tmp_flash_r81/`，全部 RC=0，fixtures 仅临时只读 symlink 后删除；52 条目 + QA）：py_compile PASS；range 19/19；onehot 21/21；cumsum 24/24；matmul_bcast 37/37；matmul_b3 30/30；matmul_batch 19/19；gemm_rank2_m 46/46；matmul_rank2_m 24/24；convtranspose1d_batch 35/35；convtranspose1d 30/30；convtranspose 33/33；convtranspose_batch 24/24；conv1d 13/13；conv1d_batch 19/19；conv_batch 15/15；conv diag 6/6；convgen 43/43；convgen phase2_combos 1/1；model_lib 8/8；IR 36/36；lowering 311/311；passes 35/35；erf 12/12；topk 26/26；argmaxmin 18/18；gather 12/12；scatter 12/12；gather_nd 15/15；gather_elements 15/15；scatter_elements 16/16；gather_k64 13/13 + diagnostic OK；guard 209/209；conv_guard 11/11；preflight 65/65；runner_preflight 14/14；frame_manifest 13/13；ULP 2 PASS；io_cache 17 PASS；memplan 40/40；tilegen 190/190；conv_ops --check-tpl 17/17；onnx_int8 3/3；int8_graph_compile 16/16；int8_quant_dd PASS；int8_qdq 6/6；int8_qadd 6/6；compile 32/32；onnx_conv --local-only 9/9；fsr402_scale PASS（本地 full-chain，errs=0）；QA 26/26（首次 25/26 仅 `fsr402_p0` 缺既有构建产物 `tools/npu/out/xmnpu_kgraph_run`，只读 symlink main `tools/npu/out` 后复跑 26/26）。
- 计数/校准见 `notes/xmnpu-p3-sdk-sync-20261226-r81.md`（main ff 后实测）。保持 R72–R80 计数校准与 AGENTS §5 原样。

## 2026-12-26 Round 80：rank-3 MatMul batch=1 广播 host lowering 集成（host-only）

- 集成 `qwen/matmul-b-broadcast` 三提交 `9d2f868` + `0f6a21a` + `c6a0874`（base `a0f0c8e`，4 files +890/-40；`xmnpu_lowering.py` 自动合并无冲突，`notes/xmnpu-p1-matmul-batch.md` 尾部冲突保留 Round79 全部内容 + 追加「扩展：batch 维广播（batch=1）」节；保留 Round74–R79 全部内容）：ONNX MatMul rank-3 batch 维广播（batch=1）主机 lowering。`_lower_matmul_batch`（:5509-5710）A `[1,M,K]`×B `[B,K,N]` A batch0 复用（`Ab==1` → `a_shared=True`、`a_off=0`，校验 `ar["N"]==1`，无抽取 copy2d，直接喂每个 batch 1x1 conv）；A `[B,M,K]`×B `[1,K,N]` 共享权重（`b_shared_w=(B_b==1)`，仅一个权重常量缓冲 `B_raw[0]`）；双 batch=1 输出 batch=1；B rank-3 校验 `B_b==1` 或 `B_b==B`（否则 `E_SHAPE_INFER` "B batch dim %d incompatible with output batch %d (rank-3 B needs batch dim 1 for broadcast or %d to match)"）；逐 batch rank-3 B、rank-2 B 共享权重路径与 rank-2 MatMul/Gemm 路径不变。
- 限制：A/B batch 均>1 且不等（importer "MatMul batch dims are not broadcastable"）、B 非常量（`E_LOWERING` "B operand must be a constant initializer"）、B rank>3/rank<2（`E_SHAPE_INFER` "need rank-2 [K,N] shared or rank-3 [B,K,N] per-batch weights"）、B batch ≤0 或不匹配、B K/N 不匹配、K 不匹配、A rank>3（`E_LOWERING` "batched/rank-4 MatMul is not supported"）、A 非 NLC/未物化（带 hint）、batched Gemm（importer `E_SHAPE_INFER` "Gemm requires 2-D A and B"）、单 batch 1x1 conv smem 超限（`E_LOWERING` "exceeds stock conv smem and xmnpu_convgen batched GEMM is not wired for batched lowering"；convgen batched GEMM 未接入）仍 fail-closed；独立 numpy fp64 显式循环参考实测 max_abs 0.00553（atol=rtol=2e-2）；无新 ELF/ABI/kernel/runtime/plan/guard/preflight/阈值/默认行为/QA/waiver 改动；仅主机/离线，未触设备/adb/su/NPU，不 push，不得写 device proven。
- 新增/更新测试：`tools/test_xmnpu_onnx_matmul_bcast.py` 新增 **37/37**（ref 自检 2 + 方向 1 正例 9 + 方向 2 正例 8 + 双 batch=1 正例 2 + 结构 2 + 负例 7 + 回归 7）；`tools/test_xmnpu_onnx_matmul_b3.py` 第 14 项「B batch dim 1 != A batch dim 2」负例改为正例（行为变更），仍 **30/30**；`tools/xmnpu_lowering.py` `_lower_matmul_batch` 1 处集成 hunk（A 分流 + B 校验 + 共享权重 + notes）；`notes/xmnpu-p1-matmul-batch.md` 增「扩展：batch 维广播（batch=1）」节 + 「Round80 集成记录」；新增本同步记录。
- 回归（`.tmp_flash_r80/`，全部 RC=0，fixtures 仅临时只读 symlink 后删除；50 条目）：py_compile PASS；matmul_bcast 37/37；matmul_b3 30/30；matmul_batch 19/19；gemm_rank2_m 46/46；matmul_rank2_m 24/24；cumsum 24/24；IR 36/36；lowering 311/311；passes 35/35；erf 12/12；topk 26/26；argmaxmin 18/18；gather 12/12；scatter 12/12；gather_nd 15/15；gather_elements 15/15；scatter_elements 16/16；model_lib 8/8；convtranspose1d_batch 35/35；convtranspose1d 30/30；convtranspose 33/33；convtranspose_batch 24/24；conv1d 13/13；conv1d_batch 19/19；conv_batch 15/15；conv diag 6/6；convgen 43/43；convgen phase2_combos 1/1；guard 209/209；conv_guard 11/11；preflight 65/65；runner_preflight 14/14；frame_manifest 13/13；ULP 2 PASS；io_cache 17 PASS；memplan 40/40；tilegen 190/190；conv_ops --check-tpl 17/17；onnx_int8 3/3；int8_graph_compile 16/16；int8_quant_dd PASS；int8_qdq 6/6；int8_qadd 6/6；compile 32/32；onnx_conv --local-only 9/9；gather_k64 13/13 + diagnostic OK；fsr402_scale PASS（本地 full-chain，errs=0）；QA 26/26（35.7s, FAILS []）。
- 计数/校准见 `notes/xmnpu-p3-sdk-sync-20261226-r80.md`（main ff 后实测）。保持 R72–R79 计数校准与 AGENTS §5 原样。

## 2026-12-26 Round 79：batched MatMul 常量 rank-3 B / 可选 A rank-2 广播 host lowering 集成（host-only）

- 集成 `qwen/matmul-b-rank3` 两提交 `43c5a8c` + `a0f0c8e`（base `ea2496e`，4 files +815/-58；`xmnpu_lowering.py` 自动合并无冲突，`notes/xmnpu-p1-matmul-batch.md` 头尾冲突保留 Round78「Gemm 完整 C / 行广播 C」节 + 新增「batched MatMul 常量 rank-3 B」节；保留 Round74–R78 全部内容）：ONNX MatMul 常量 rank-3 B `[B,K,N]`（逐 batch 权重）与可选 A rank-2 广播主机 lowering。`_lower_matmul_batch`（:5509-5671）逐 batch 构造转置权重常量缓冲 `Wconv_b[oc,0,0,k] = B[b][k,oc]`（f32→f16，padding 0），每 batch 一次 stock 1x1 conv GEMM（`H=M,W=1,C=Cp,OC=OCp,KH=KW=1,pad=0`）+ `copy2d` 拼装到 `[B,M,OCp]`；A rank-3（NLC `[B,M,Cp]`，`Cp=_align(K)`）逐 batch `copy2d` 抽取（`src_off=b*M*Cp`），A rank-2 `[M,K]` 广播复用同一 `[M,Cp]` 缓冲；输出逻辑 `[B,M,N]`（`OCp=_align(N)`）；rank-2 B 共享权重路径（`w16_shared`）与 rank-2 MatMul/Gemm 路径字节不变。
- 限制：B 非常量（`E_LOWERING` "B operand must be a constant initializer"）、B rank>3/rank<2（`E_SHAPE_INFER` "need rank-2 [K,N] shared or rank-3 [B,K,N] per-batch weights"）、B batch ≤0 或与 rank-3 A 不匹配（`E_SHAPE_INFER`；B_b=1 由 lowering、B_b=3 由 importer "batch dims are not broadcastable" 拒绝）、B K/N 不匹配、A rank>3（`E_LOWERING` "batched/rank-4 MatMul is not supported"）、A 非 NLC/未物化（带 hint）、batched Gemm（importer `E_SHAPE_INFER` "Gemm requires 2-D A and B"）、单 batch 1x1 conv smem 超限（`E_LOWERING` "exceeds stock conv smem and xmnpu_convgen batched GEMM is not wired for batched lowering"；convgen batched GEMM 未接入）仍 fail-closed；独立 numpy fp64 显式循环参考实测 max_abs 0.00341（atol=rtol=2e-2）；无新 ELF/ABI/kernel/runtime/plan/guard/preflight/阈值/默认行为/QA/waiver 改动；仅主机/离线，未触设备/adb/su/NPU，不 push，不得写 device proven。
- 新增/更新测试：`tools/test_xmnpu_onnx_matmul_b3.py` 新增 **30/30**（ref 自检 2 + A rank-3×B rank-3 9 组 + A rank-2 广播 3 组 + 负例 7 + 回归 3）；`tools/test_xmnpu_onnx_matmul_batch.py` 第 10 项「B rank-3 rejected」负例改为「B rank-3 supported numeric」正例（行为变更），仍 **19/19**；`tools/xmnpu_lowering.py` `_lower_matmul_batch` 3 处 hunk；`notes/xmnpu-p1-matmul-batch.md` 增「扩展：batched MatMul 常量 rank-3 B」节 + 「Round79 集成记录」；新增本同步记录。
- 回归（`.tmp_flash_r79/`，全部 RC=0，fixtures 仅临时只读 symlink 后删除；49 套件）：py_compile PASS；matmul_b3 30/30；matmul_batch 19/19；gemm_rank2_m 46/46；matmul_rank2_m 24/24；cumsum 24/24；IR 36/36；lowering 311/311；passes 35/35；erf 12/12；topk 26/26；argmaxmin 18/18；gather 12/12；scatter 12/12；gather_nd 15/15；gather_elements 15/15；scatter_elements 16/16；model_lib 8/8；convtranspose1d_batch 35/35；convtranspose1d 30/30；convtranspose 33/33；convtranspose_batch 24/24；conv1d 13/13；conv1d_batch 19/19；conv_batch 15/15；conv diag 6/6；convgen 43/43；convgen phase2_combos 1/1；guard 209/209；conv_guard 11/11；preflight 65/65；runner_preflight 14/14；frame_manifest 13/13；ULP 2 PASS；io_cache 17 PASS；memplan 40/40；tilegen 190/190；conv_ops --check-tpl 17/17；onnx_int8 3/3；int8_graph_compile 16/16；int8_quant_dd PASS；int8_qdq 6/6；int8_qadd 6/6；compile 32/32；onnx_conv --local-only 9/9；gather_k64 13/13 + diagnostic OK；fsr402_scale PASS（本地 full-chain，errs=0）；QA 26/26（35.6s, FAILS []）。
- 计数/校准见 `notes/xmnpu-p3-sdk-sync-20261226-r79.md`（main ff 后实测）。保持 R72–R78 计数校准与 AGENTS §5 原样。

## 2026-12-26 Round 78：Gemm rank-2 M>1 完整 C / 行广播 C host lowering 集成（host-only）

- 集成 `qwen/gemm-full-c` 两提交 `10fe6d3` + `56e702a`（base `ea2496e`，3 files +181/-24，无冲突；`xmnpu_lowering.py` 自动合并；保留 Round74–R77 全部内容）：ONNX Gemm rank-2 M>1 完整 `[M,N]` 矩阵 C 与 `[M,1]` 行广播 C 主机 lowering。`xmnpu_lowering.py` 新增 `csh == (M,N)` / `(M,1)` 分支构造逐行 bias 矩阵 `[M,OCp]`（`beta*C`），f32→f16 物化常量缓冲后以既有 `tile_add_f16` 逐元素相加；`OCp = _align(N)` 前移；列广播 C（标量/`[N]`/`[1,N]`）、`M==1`、MatMul、flatten 融合路径行为不变。
- 限制：不可广播 C、`transA=1`、B 非常量、B rank-3、A rank>2（非 flatten）、batched Gemm、C 非常量、stock conv smem 不足且 M>1（`E_LOWERING` "convgen rank-2 M>1 lowering is not wired"）仍 fail-closed；C 经 f16 物化再 f16 相加存在额外二次舍入（实测 max_abs 0.007977，atol=2e-2）；新增常量缓冲 `M*OCp*2` 字节；无新 ELF/ABI/kernel/runtime/plan/guard/preflight/阈值/默认行为/QA/waiver 改动；仅主机/离线，未触设备/adb/su/NPU，不 push，不得写 device proven。
- 新增/更新测试：`tools/test_xmnpu_onnx_gemm_rank2_m.py` 扩展 30→46（46/46；新增 8 组完整 C / `[M,1]` 行广播正例，原 C[M,N] 拒绝负例改为 importer 不可广播 C 负例）；`tools/xmnpu_lowering.py` 3 处 hunk；`notes/xmnpu-p1-matmul-batch.md` 增「扩展：Gemm 完整 C / 行广播 C」节并补齐小节换行；新增本同步记录。
- 回归（`.tmp_flash_r78/`，全部 RC=0，fixtures 仅临时只读 symlink 后删除；48 套件）：py_compile PASS；gemm_rank2_m 46/46；matmul_rank2_m 24/24；matmul_batch 19/19；cumsum 24/24；IR 36/36；lowering 311/311；passes 35/35；erf 12/12；topk 26/26；argmaxmin 18/18；gather 12/12；scatter 12/12；gather_nd 15/15；gather_elements 15/15；scatter_elements 16/16；model_lib 8/8；convtranspose1d_batch 35/35；convtranspose1d 30/30；convtranspose 33/33；convtranspose_batch 24/24；conv1d 13/13；conv1d_batch 19/19；conv_batch 15/15；conv diag 6/6；convgen 43/43；convgen phase2_combos 1/1；guard 209/209；conv_guard 11/11；preflight 65/65；runner_preflight 14/14；frame_manifest 13/13；ULP 2 PASS；io_cache 17 PASS；memplan 40/40；tilegen 190/190；conv_ops --check-tpl 17/17；onnx_int8 3/3；int8_graph_compile 16/16；int8_quant_dd PASS；int8_qdq 6/6；int8_qadd 6/6；compile 32/32；onnx_conv --local-only 9/9；gather_k64 13/13 + diagnostic OK；fsr402_scale PASS（本地 full-chain，errs=0）；QA 26/26（36.1s, FAILS []）。
- 计数/校准见 `notes/xmnpu-p3-sdk-sync-20261226-r78.md`（main ff 后实测）。保持 R72–R77 计数校准与 AGENTS §5 原样。

## 2026-12-26 Round 77：CumSum 常量轴 host MVP 集成（host-only）

- 集成 `qwen/cumsum-mvp@0c98c67`（base `ea2496e`，单提交 6 files +608/-4，无冲突；保留 Round74–R76 全部内容；`xmnpu_lowering.py` 自动合并）：ONNX CumSum 常量轴主机 MVP（importer + IR/interpret）。`xmnpu_ir.py` 增 `CumSum`（IR registry 84→85）与共享 `cumsum_host`（镜像 `onnx.reference.ops.op_cum_sum`；dtype 集合 f32/f16/f64/i32/i64/u32/u64，bfloat16 拒绝 `E_DTYPE`）；`xmnpu_onnx_importer.py` 增 `_op_CumSum`（常量标量 int32/int64 axis、负轴归一化、`rank>=1`、`exclusive`/`reverse` 仅 0/1、静态 shape、常量折叠、非法输入结构化诊断）；`xmnpu_lowering.py` 显式 fail-closed `E_LOWERING`（无设备/kernel/runtime/plan CumSum ABI）。
- 限制：仅主机 importer+IR interpret；动态/运行时 axis、非标量 axis、rank0、bfloat16 等 fail-closed；无 plan lowering/设备/新 ELF/ABI/runtime/kernel；无 guard/preflight/阈值/默认行为/QA/waiver 改动；仅主机/离线，未触设备/adb/su/NPU，不 push，不得写 device proven。
- 新增/更新测试：新增 `tools/test_xmnpu_onnx_cumsum.py` 24/24（正例 + 独立 numpy/ONNX ReferenceEvaluator 对拍 + 负例 + lowering fail-closed）；更新 `tools/test_xmnpu_ir.py` registry 84→85 与 CumSum 断言；新增 `notes/xmnpu-p1-cumsum.md`；`notes/xmnpu-p3-sdk-sync-20261226-r76.md` 的 CumSum 过时说明更正（当前 v1 op 子集已包含 CumSum 主机 MVP）。
- 回归（`.tmp_flash_r77/`，全部 RC=0，fixtures 仅临时只读 symlink 后删除）：py_compile PASS；cumsum 24/24；IR 36/36（registry 85）；erf 12/12；topk 26/26；argmaxmin 18/18；gather 12/12；scatter 12/12；gather_nd 15/15；gather_elements 15/15；scatter_elements 16/16；lowering 311/311；passes 35/35；model_lib 8/8；convtranspose1d_batch 35/35；convtranspose1d 30/30；convtranspose 33/33；convtranspose_batch 24/24；conv1d 13/13；conv1d_batch 19/19；conv_batch 15/15；conv diag 6/6；convgen 43/43；convgen phase2_combos 1/1；matmul_batch 19/19；matmul_rank2_m 24/24；gemm_rank2_m 30/30；guard 209/209；conv_guard 11/11；preflight 65/65；runner_preflight 14/14；frame_manifest 13/13；ULP 2 PASS；io_cache 17 PASS；memplan 40/40；tilegen 190/190；conv_ops --check-tpl 17/17；onnx_int8 3/3；int8_graph_compile 16/16；int8_quant_dd PASS；int8_qdq 6/6；int8_qadd 6/6；compile 32/32；onnx_conv --local-only 9/9；gather_k64 13/13 + diagnostic OK；fsr402_scale PASS（本地 full-chain，errs=0）；QA 26/26（35.5s, FAILS []）。
- 计数/校准见 `notes/xmnpu-p3-sdk-sync-20261226-r77.md`（main ff 后实测）。保持 R72–R76 计数校准与 AGENTS §5 原样。

## 2026-12-26 Round 76：ConvTranspose1d rank-3 N>1 host lowering 集成（host-only）

- 集成 `qwen/ct1d-stage-b@642fe93`（父 `e223119` Stage A，单提交，无冲突；保留 Round75 全部内容）：ONNX ConvTranspose rank-3 NCL `[N,C,L]` f16 N≥1（Stage B 补齐 N>1）主机 lowering；移除 rank-3 CT N>1 fail-closed 门（保留 rank>3 拒绝），复用既有逐 batch 分解（stride 零插入上采样与等效 Conv 逐 batch、`bias` 每 batch 仅一次）于抬升 H=1、W=L 几何；N=1（Stage A）、rank-4 CT N=1/N>1 与 Conv1d 行为不变；无新 lowering 代码路径。
- 限制：仅 host lowering/interpret（未真机/未生成 ELF）；rank>3、动态权重/偏置、直接 IR `auto_pad != NOTSET`、负等效 Conv pads fail-closed `E_LOWERING`；importer：`output_padding` 越界 `E_ATTR_VALUE`、负输出空间维 `E_SHAPE_INFER`；逐 batch 上采样缓冲随 `N` 线性增长；下游 batch-aware 消费者未验证；仅主机/离线，无新 ELF/plan ABI/guard/preflight/阈值/默认行为/内核库/QA/waiver 改动。
- 新增/更新测试：新增 `tools/test_xmnpu_onnx_convtranspose1d_batch.py` 35/35（13 正向 N=2/3 数值对拍 + 2 逐 batch 独立性（带 bias，与独立 N=1 逐位一致 `max_abs=0`）+ 5 负例，f16 容差 2e-2/DW 3e-2，实测 max_abs 3.84e-4）；3 处陈旧测试断言更新（`test_xmnpu_onnx_convtranspose1d.py` #12、`test_xmnpu_onnx_convtranspose_batch.py` #11、`test_xmnpu_onnx_conv1d_batch.py`/`test_xmnpu_onnx_conv_batch.py` docstring）；`notes/xmnpu-p1-convtranspose1d.md` 增补 §8 并校准 §1/§3 支持口径为 N=1/N>1。
- 回归（`.tmp_flash_r76/`，全部 RC=0，46 套件；fixtures `models/prepared`、`models/golden`、`tools/fsr4/tests/*.npz` 仅临时只读 symlink 后删除）：py_compile PASS；convtranspose1d_batch 35/35；convtranspose1d 30/30；convtranspose 33/33；convtranspose_batch 24/24；conv1d 13/13；conv1d_batch 19/19；conv_batch 15/15；conv diag 6/6；convgen 43/43；convgen combo 1/1；model_lib 8/8；IR 36/36；lowering 311/311；passes 35/35；gather 12/12；gather_elements 15/15；gather_nd 15/15；scatter 12/12；scatter_elements 16/16；topk 26/26；erf 12/12；argmaxmin 18/18；guard 209/209；preflight 65/65；runner_preflight 14/14；frame_manifest 13/13；ULP 2 PASS；io_cache 17 PASS；memplan 40/40；tilegen 190/190；conv_ops --check-tpl 17/17；onnx_int8 3/3；int8_graph_compile 16/16；int8_quant_dd PASS；int8_qdq 6/6；int8_qadd 6/6；compile 32/32；onnx_conv --local-only 9/9；gather_k64 13/13 + diagnostic OK；matmul_batch 19/19；matmul_rank2_m 24/24；gemm_rank2_m 30/30；fsr402_scale PASS（本地 full-chain）；QA 26/26（43.5s, FAILS []）。
- 计数/校准见 `notes/xmnpu-p3-sdk-sync-20261226-r76.md`（R75 基线：tools 278 py、notes 353 md/356 files、sdk tracked 777/19,684,905 B、find 1,509/298,098,268 B、du 298,161,016 B）。保持 R72/R73/R74/R75 计数校准与 AGENTS §5 原样。
- 限制：仅主机/离线；未触设备/adb/su/NPU；不 push；不改 guard/preflight/阈值/默认行为/ELF/内核库/QA/waiver。**不得写 device proven。**

## 2026-12-26 Round 75：ConvTranspose1d rank-3 N=1 host lowering 集成（host-only）

- 集成 `ice/ct1d-stage-a@e223119`（单提交，无冲突；保留 Round74 Gemm/MatMul 全部改动）：ONNX ConvTranspose rank-3 NCL `[N,C,L]` N=1 f16 主机 lowering，输入 lift `[N,C,1,L]`（物理 `[N,1,L,Cp]`、逻辑 NCL）、输出 lift `[N,M,1,OL]`，复用既有 2D CT 路径（zero-insertion 上采样 + 空间翻转等效 Conv；stride/dilation/非对称 pads/output_padding/group/bias）。rank-4 CT N=1/N>1 与 Conv1d 行为不变。
- 限制：rank-3 N>1 fail-closed `E_LOWERING`（仅 N=1 Stage A，待下游 batch-aware）；rank>3、动态权重、直接 IR `auto_pad != NOTSET`、负等效 Conv pads fail-closed；importer：`output_padding` 越界 `E_ATTR_VALUE`、负输出空间维 `E_SHAPE_INFER`；仅主机/离线，无新 ELF/plan ABI/guard/preflight/阈值/默认行为/内核库改动。
- 新增/更新测试：新增 `test_xmnpu_onnx_convtranspose1d.py` 30/30（11 正例 + 6 负例，独立 numpy fp64 scatter-add 对拍，f16 容差 2e-2/DW 3e-2，实测 max_abs 4.09e-4）；5 处陈旧负例更新（`test_xmnpu_convtranspose.py`、`test_xmnpu_onnx_conv1d.py`、`test_xmnpu_onnx_conv1d_batch.py`、`test_xmnpu_onnx_convtranspose_batch.py`、`test_xmnpu_p1_conv_diagnostics.py`）；新增 `notes/xmnpu-p1-convtranspose1d.md` 并同步 `notes/xmnpu-convtranspose.md`。
- 回归（`.tmp_flash_r75c/`，全部 RC=0，fixtures 仅临时只读 symlink 后删除）：py_compile PASS；convtranspose1d 30/30；convtranspose 33/33；convtranspose_batch 24/24；conv1d 13/13；conv1d_batch 19/19；conv_batch 15/15；conv diag 6/6；convgen 43/43；convgen combo 1/1；model_lib 8/8；IR 36/36；lowering 311/311；passes 35/35；gather 12/12；gather_elements 15/15；gather_nd 15/15；scatter 12/12；scatter_elements 16/16；topk 26/26；erf 12/12；argmaxmin 18/18；guard 209/209；preflight 65/65；runner_preflight 14/14；frame_manifest 13/13；ULP 2 PASS；io_cache 17 PASS；memplan 40/40；tilegen 190/190；conv_ops --check-tpl 17/17；onnx_int8 3/3；int8_graph_compile 16/16；int8_quant_dd PASS；int8_qdq 6/6；int8_qadd 6/6；compile 32/32；onnx_conv --local-only 9/9；gather_k64 13/13 + diagnostic OK；fsr402_scale PASS（本地 full-chain）；QA 26/26（36.2s, FAILS []）。
- 计数/校准见 `notes/xmnpu-p3-sdk-sync-20261226-r75.md`（R74 基线：tools 277 py、notes 351 md/354 files、sdk tracked 774/19,638,733 B、find 1,506/298,052,096 B、du 298,114,656 B）。保持 R72/R73/R74 计数校准与 AGENTS §5 原样。
- 限制：仅主机/离线；未触设备/adb/su/NPU；不 push；不改 guard/preflight/阈值/默认行为/ELF/内核库。**不得写 device proven。**

## 2026-12-26 Round 74：Gemm rank-2 M>1 host lowering 集成（host-only）

- 集成 `qwen/gemm-rank2-m@25b4450`（仅该提交）：Gemm rank-2 materialized A `[M,K]`（`M>1`）× const B `[K,N]` → `[M,N]` 主机 lowering（复用单图 1x1 conv GEMM，`conv_H=M`，f16/NLC，per-batch bias）；`M==1` 原路径字节不变。`C` 仅支持标量/`[N]`/`[1,N]` 列广播；`[M,N]`/`[M,1]` 行广播 fail-closed `E_SHAPE_INFER`；`transA=1` fail-closed；convgen rank-2 M>1 未接入（显式 `E_LOWERING`）；batched/rank-3 Gemm importer 拒绝（rank-2 only）；MatMul 不变。仅 host lowering，无新 ELF/plan ABI/guard/preflight/阈值/默认行为。
- 新增/更新测试：`test_xmnpu_onnx_gemm_rank2_m.py` 30/30；`test_xmnpu_onnx_matmul_rank2_m.py` 24/24。
- 回归（`.tmp_r74/`，全部 RC=0，fixtures 临时只读 symlink 后删除）：py_compile PASS；gemm_rank2_m 30/30；matmul_rank2_m 24/24；matmul_batch 19/19；ct 33/33；ct_batch 24/24；conv1d 13/13；conv1d_batch 19/19；conv_batch 15/15；conv diag 6/6；convgen 43/43；convgen combo 1/1；IR 36/36；lowering 311/311；model_lib 8/8；passes 35/35；guard 209/209；preflight 65/65；runner_preflight 14/14；frame_manifest 13/13；ULP 2 PASS；io_cache 17；memplan 40/40；tilegen 190/190；conv_ops --check-tpl 17/17；onnx_int8 3/3；int8_graph_compile 16/16；int8_quant_dd PASS；int8_qdq 6/6；int8_qadd 6/6；compile 32/32；onnx_conv --local-only 9/9；gather_k64 13/13+diag OK；fsr402_scale PASS；QA 26/26（35.3s, FAILS []）。
- 计数/校准见 `notes/xmnpu-p3-sdk-sync-20261226-r74.md`（R73 基线：tools276/notes350md353files、sdk tracked 772/19,604,189 B、find 1,504/298,017,552 B、du 298,079,984 B）。保持 R72/R73 计数校准与 AGENTS §5 原样。
- 限制：仅主机/离线；未触设备/adb/su/NPU；不 push；不改 guard/preflight/阈值/默认行为/ELF/内核库。**不得写 device proven。**

## 2026-12-26 Round 73：MatMul rank-2 M>1 host lowering 集成（host-only）

- 集成 `qwen/matmul-rank2-m@c2adf39`（仅该提交）于 Round72 基线（`6adb5a9`）：MatMul rank-2 materialized A `[M,K]`（`M>1`）× const B `[K,N]` → `[M,N]` 主机 lowering（复用单图 1x1 conv GEMM，`conv_H=M`，f16/NLC）；`M==1` 原路径字节不变。新增 `test_xmnpu_onnx_matmul_rank2_m.py` 24 tests；`matmul_batch` 第13项改为正向数值（19/19）。
- 限制：仅 host lowering/MatMul；**Gemm rank-2 M>1 仍 fail-closed**；convgen M>1 未接入（显式 `E_LOWERING`）；B 必须常量 rank-2；rank-3 batched `[B,M,K]` 为 Round72 能力；无新 ELF/plan ABI/guard/preflight/阈值/默认行为。
- R72 计数校准：R72 sync note 字节误记 tracked 19,572,250 B / find 297,985,613 B / du 298,047,913 B，实测（6adb5a9）应为 **19,572,470 B / 297,985,833 B / 298,048,133 B**（差 220 B，已校准并注明）。
- 回归（全部 RC=0，fixtures 仅临时只读 symlink 后删除）：py_compile PASS；matmul_rank2_m 24/24；matmul_batch 19/19；lowering 311/311；IR 36/36；model_lib 8/8；convtranspose 33/33；ct_batch 24/24；conv1d_batch 19/19；conv_batch 15/15；conv1d 13/13；conv_diag 6/6；convgen 43/43；combo 1/1；passes 35/35；gather/scatter/gather_nd/gather_elements/scatter_elements/argmaxmin/topk/erf/gather_k64 全绿；guard 209/209；preflight 65/65；runner_preflight 14/14；frame_manifest 13/13；ULP 2 PASS；io_cache_plan 17 PASS；memplan 40/40；tilegen 190/190；conv_ops --check-tpl 17/17；onnx_int8 3/3；int8 graph_compile 16/16；int8_quant_dd PASS；int8_qdq 6/6；int8_qadd 6/6；compile 32/32；onnx_conv --local-only 9/9；fsr402_scale PASS（本地 full-chain）；QA 26/26。计数/校准见 `notes/xmnpu-p3-sdk-sync-20261226-r73.md`。
- 限制：仅主机/离线；未触设备/adb/su/NPU；不 push；不改 guard/preflight/阈值/默认行为/ELF/内核库。**不得写 device proven。**

## 2026-12-26 Round 72：batched MatMul host lowering 集成（host-only）

- 集成 `qwen/matmul-batch@645e458`（lead 复核）：batched MatMul host lowering，A rank-3 `[B,M,K]` × B 常量 rank-2 `[K,N]` → `[B,M,N]`，逐 batch 1x1 conv GEMM（`xmnpu_lowering.py` +91；新增 `test_xmnpu_onnx_matmul_batch.py` 19 tests、`notes/xmnpu-p1-matmul-batch.md`）。rank-2 MatMul 行为不变。
- 限制：B 必须常量 rank-2；A rank>3 / rank-2 `M>1` 仍 fail-closed；**不支持 batched Gemm**；**不支持 B rank-3 broadcast**；stock conv smem 超限时转 `E_LOWERING`（convgen batched GEMM 未接入）。
- 回归（全部 RC=0，fixtures 仅临时只读 symlink 后删除）：py_compile PASS；matmul_batch 19/19；lowering 311/311；IR 36/36；model_lib 8/8；convtranspose 33/33；convtranspose_batch 24/24；conv1d_batch 19/19；conv_batch 15/15；conv1d 13/13；conv_diag 6/6；convgen 43/43；combo 1/1；passes 35/35；gather/scatter/gather_nd/gather_elements/scatter_elements/argmaxmin/topk/erf/gather_k64 全绿；guard 209/209；preflight 65/65；runner_preflight 14/14；frame_manifest 13/13；ULP 2 PASS；io_cache_plan 17 PASS；memplan 40/40；tilegen 190/190；conv_ops --check-tpl 17/17；onnx_int8 3/3；int8 graph_compile 16/16；int8_quant_dd PASS；int8_qdq 6/6；int8_qadd 6/6；compile 32/32；onnx_conv --local-only 9/9；fsr402_scale PASS（本地 full-chain）；QA 26/26。
- 限制：仅主机/离线；未触设备/adb/su/NPU；不 push；不改 guard/preflight/阈值/默认行为/ELF/内核库。计数/校准见 `notes/xmnpu-p3-sdk-sync-20261226-r72.md`。

## 2026-12-26 Round 71：ConvTranspose batch N>1 主机 lowering + 陈旧测试断言校准（host-only）

- 集成 `qwen/convtranspose-batch@27c78a6`（Qwen 子代理，lead 复核）：rank-4 ConvTranspose f16 `N>1` 主机逐 batch lowering（逐 batch 复用现有单图 CT 路径；stride 零插入/上采样按 batch offset；单次 bias；`N==1` 逐字节不变）。rank-3 ConvTranspose1d N>1 仍 `E_LOWERING` fail-closed；下游 batch-aware 未验证；逐 batch 上采样缓冲随 `N` 线性增长；无设备/新 ELF/runtime/plan/kernel ABI。
- 陈旧测试断言校准（非 lowering 修复）：main 0f8923d 上 `test_xmnpu_convtranspose.py` 原 31/32（`diag_weight_rank3` 期待旧 `E_LOWERING`，实际正确行为 `E_SHAPE_INFER`）→ 校准后 33/33（含 batch2 正向数值用例，max_abs=0.000421405）。
- 回归（`.tmp_r71/`，全部 RC=0，fixtures 临时只读 symlink 后删除）：py_compile PASS；convtranspose 33/33；convtranspose_batch 24/24；conv1d_batch 19/19；conv1d 13/13；conv_batch 15/15；onnx_conv --local-only 9/9；convgen 43/43；convgen combo 1/1；diag 6/6；IR 36/36；lowering 311/311；passes 35/35；erf/gather/scatter/gather_nd/gather_elements/scatter_elements/argmaxmin/topk 全绿；guard 209/209；preflight 65/65；runner_preflight 14/14；frame_manifest 13/13；ULP 2 PASS；io_cache/memplan/tilegen/conv_ops/int8/compile 全绿；gather_k64 13/13+diag OK；int8_qadd 6/6；fsr402_scale PASS；QA 26/26。
- 限制：仅主机/离线；未触设备/adb/su/NPU；不 push；不改 guard/preflight/阈值/默认行为/ELF/内核库。计数/校准见 `notes/xmnpu-p3-sdk-sync-20261226-r71.md`。

## 2026-12-25 Round 70：Conv1d Stage C batch N>1 主机 lowering（host-only）

- 集成 `qwen/conv1d-batch@d8729e6`（Qwen 子代理，lead 复核）：Conv1d rank-3 NCL f16 `N>1` Stage C 主机逐 batch lowering（`extract(copy2d) -> 单 batch Conv1d（复用现有单图路径） -> assemble(copy2d)`；单次 bias；`N==1` 路径不变）。Conv2D rank-4 / Conv1d rank-3 `N>1` 走逐 batch 分解；ConvTranspose N>1 仍 `E_LOWERING` fail-closed；图 IO 已是 N-aware；下游 batch-aware 与 `pack_input/unpack_output` rank-3 NLC/NCL staging 为既有/后续限制；无设备/新 ELF/runtime/plan/kernel ABI。
- 回归（`.tmp_r70/`，全部 RC=0，fixtures 临时只读 symlink 后删除）：py_compile PASS；conv1d_batch 19/19；conv1d 13/13；conv_batch 15/15；onnx_conv --local-only 9/9；convgen 43/43；convgen combo 1/1；diag 6/6；IR 36/36；lowering 311/311；passes 35/35；erf 12/12；gather/scatter/gather_nd/gather_elements/scatter_elements/argmaxmin/topk 全绿；guard 209/209；preflight 65/65；runner_preflight 14/14；frame_manifest 13/13；ULP 2 PASS；io_cache/memplan/tilegen/conv_ops/int8/compile 全绿；gather_k64 13/13+diag OK；int8_qadd 6/6；fsr402_scale PASS；QA 26/26。
- 限制：仅主机/离线；未触设备/adb/su/NPU；不 push；不改 guard/preflight/阈值/默认行为/ELF/内核库。计数/校准见 `notes/xmnpu-p3-sdk-sync-20261225-r70.md`。

## 2026-12-25 Round 69：Stage B Conv batch N>1 主机 lowering + 测试卫生收尾（host-only）

- 集成 `qwen/conv-batch-n@1ce252c+ef30997`（Qwen 子代理，lead 复核）：rank-4 Conv2D f16 `N>1` Stage B 主机逐 batch lowering（`extract(copy2d) -> 单图 conv（复用 stock/convgen） -> assemble(copy2d)`；单次 bias；`N==1` 路径不变）。Conv1d N>1/ConvTranspose N>1 仍 `E_LOWERING` fail-closed；下游 batch-aware 限制；无设备/新 ELF/runtime/plan/kernel ABI。
- 集成 `ice/test-hygiene2@c1a7bf2`：fsr402_scale IR 审查异常不再空转通过且 perf_report 记录不可读文件；argmaxmin checker 仅容忍 shape 类 ValidationError；gather_k64 `BaseException->Exception`；int8_qadd onnxruntime 仅 `ImportError`。
- 适配：`test_xmnpu_p1_conv_diagnostics.py`（root+SDK）N=2 Conv 预期更新为 Stage B 成功。
- 回归（`.tmp_r69/`，全部 RC=0，fixtures 临时只读 symlink 后删除）：py_compile PASS；conv_batch 15/15（max_abs<=~0.0083）；conv1d 13/13；onnx_conv --local-only 9/9；convgen 43/43；convgen combo 1/1；diag 6/6；IR 36/36；lowering 311/311；passes 35/35；erf 12/12；gather/scatter/gather_nd/gather_elements/scatter_elements/argmaxmin/topk 全绿；guard 209/209；preflight 65/65；runner_preflight 14/14；frame_manifest 13/13；ULP 2 PASS；io_cache/memplan/tilegen/conv_ops/int8/compile 全绿；gather_k64 13/13+diag OK；int8_qadd 6/6；fsr402_scale PASS；QA 26/26。
- 限制：仅主机/离线；未触设备/adb/su/NPU；不 push；不改 guard/preflight/阈值/默认行为/ELF/内核库。计数/校准见 `notes/xmnpu-p3-sdk-sync-20261225-r69.md`。

## 2026-12-25 Round 68：Conv1d Stage A 集成 + 提示/注释/测试卫生清理（host-only）

- 集成 `ice/conv-batch-rank3@efa41d7`：Conv1d rank-3 NCL Stage A host lowering（仅 N=1；N>1 显式 `E_LOWERING` fail-closed；无 Stage B/plan/device/ELF/runtime）。
- 清理陈旧 `_UNSUPPORTED_HINTS`：移除 `ScatterND`/`QLinearMatMul`/`Resize`（对应 handler 已存在）；不改 handler 行为。
- Qwen 审计（lead 核验）无行为变更清理：ConvTranspose fallback hint 泛化；lowering 模块 docstring 泛化；importer 多输出 docstring 补 TopK；IR `Graph.interpret` docstring 收窄为实际 dispatch 子集；`qwen/test-hygiene@15c97d9`（scatter/lowering 测试 ImportError 卫生，断言不吞）。
- `AGENTS.md` 补充本地 Qwen 子代理口径（provider `orange` Qwen4，可与免费模型同时使用；单槽/Qwen4 单并发）。
- 回归（`.tmp_r68/`，全部 RC=0，fixtures 临时只读 symlink 后删除）：py_compile PASS；conv1d 13/13；conv diag 6/6；convgen 43/43；convgen combo 1/1；onnx_conv --local-only 9/9；erf 12/12；IR 36/36；lowering 311/311；passes 35/35；gather 12/12；scatter 12/12；gather_nd 15/15；gather_elements 15/15；scatter_elements 16/16；argmaxmin 18/18；topk 26/26；runner_preflight 14/14；frame_manifest 13/13；guard 209/209；preflight 65/65；ULP 2 PASS；io_cache_plan 17 PASS；memplan 40/40；tilegen 190/190；conv_ops --check-tpl 17/17；onnx_int8 3/3；int8 graph_compile 16/16；int8_quant_dd PASS；int8_qdq 6/6；compile 32/32；QA 26/26。
- 计数校准：Round67 记录 256B find/du 偏差已按 lead 实测校准（3ecef7d：find 1,488/297,799,198 B，du 297,860,646 B）；Round68 最终计数见 `notes/xmnpu-p3-sdk-sync-20261225-r68.md`（ff 后实测校准）。
- 限制：仅主机/离线；未触设备/adb/su/NPU/真机，不得写 device proven。无 plan lowering/设备/新 ELF/runtime/kernel/guard/preflight/waiver/阈值/默认行为改动；ScatterND lowering 仍暂停。

## 2026-12-25 Round 67：P1 Erf host MVP 集成 + R66 计数口径更正（host-only）

- 集成 `ice/erf-gelu-mvp@640cf21`（+ 小修 `2fb62da`）：Erf 仅 host importer+IR interpret MVP（ONNX opset 13–17，单输入/无属性/elementwise float f16/f32/f64，静态 shape；float64 `math.erf` 后 cast 回输入 dtype；const fold；NaN/+inf/-inf 语义）；lowering 显式 `E_LOWERING`（host-only）。`Gelu/Swish` 未实现（unsupported hint 保留）。
- 小修（复核后）：ReferenceEvaluator 仅 `ImportError` 跳过；非法输入数断言结构化 `E_GRAPH`；补 f64/NaN±inf 用例；修正 `Graph.interpret` 陈旧 docstring。
- 回归（`.tmp_r67/`，全部 RC=0，fixture 缺口只读 symlink 主仓后复跑并移除）：py_compile PASS；erf 12/12；IR 36/36（registry 84）；lowering 311/311；passes 35/35；gather 12/12；scatter 12/12；gather_nd 15/15；gather_elements 15/15；scatter_elements 16/16；argmaxmin 18/18；topk 26/26；guard 209/209；preflight 65/65；runner_preflight 14/14；frame_manifest 13/13；convgen 43/43；ULP 2 PASS；Conv diag 6/6；convgen combo 1/1；io_cache_plan 17 PASS；memplan 40/40；tilegen 190/190；conv_ops --check-tpl 17/17；onnx_int8 3/3；int8 graph_compile 16/16；int8_quant_dd PASS；int8_qdq 6/6；compile 32/32；QA 26/26。
- Round66 计数口径更正：main（`1f068da`，已 ff R66）sdk/xmnpu 实测 find 1,485/297,771,572 B、`du -sb` 297,832,872 B、tracked 753/19,358,209 B；R65 erratum 后基线 tracked 749/19,293,319 B、find 1,481/297,706,682 B、du-sb 297,767,784 B。
- 限制：仅主机/离线；未触设备/adb/su/NPU/真机，不得写 device proven。无 plan lowering/设备/新 ELF/runtime/kernel/guard/preflight/waiver/阈值/默认行为改动；ScatterND lowering 仍暂停；未触 e35488f；未 push。
- 同步：5 工具 + 1 测试 + 3 notes（含 R67 sync note）+ README/toolchain/acceptance/CHANGELOG/sdk README；终版计数以最终 main 实测为准。

## 2026-12-25 Round 66：P1 TopK host MVP 集成（仅主机/离线，未触设备）
- 集成 `ice/topk-mvp @ e1bbf6e/05fe7b8`（cherry-pick 到 `ice/integrate-r66`，base `fa04ddd`，按 hunk 解冲突保留 Round64/65 Gather/Scatter/ArgMax/ArgMin + TopK；IR registry 实测 82→83）。
- IR/Importer/Lowering：TopK host importer+IR interpret MVP（const int64 K shape `[1]`、静态 X rank>=1、`axis`/`largest`/`sorted` ∈ {0,1}、双输出 Values/Indices int64、tie 低索引优先/排序语义按实现与测试）；lowering 显式 `E_LOWERING` fail-closed（host-only）；`tools/xmnpu_passes.py` 未改。
- 证据（主机，`.tmp_r66/logs/r66_regress.log`，全部 RC=0）：py_compile PASS；topk 26/26；argmaxmin 18/18；gather_elements 15/15；gather_nd 15/15；scatter_elements 16/16；scatter 12/12；gather 12/12；IR 36/36（registry 83）；lowering 311/311；passes 35/35；guard 209/209；preflight 65/65；runner_preflight 14/14；frame_manifest 13/13；convgen 43/43；ULP 2 PASS；Conv diag 6/6；convgen combo 1/1；io_cache_plan 17 PASS；memplan 40/40；tilegen 190/190；conv_ops --check-tpl 17/17；onnx_int8 3/3；int8 graph_compile 16/16；int8_quant_dd PASS；int8_qdq 6/6；QA 26/26（fixture 缺口只读 symlink 主仓后复跑通过并移除）。
- 约束：无 plan lowering/设备/新 ELF/runtime/kernel/guard/preflight/waiver/阈值/默认行为改动；ScatterND lowering 仍暂停；未触 e35488f；未触设备/adb/su/NPU；未 push；仅主机/离线。
- 计数实测（worktree，同步+提交后实测，最终提交口径）：root tools 269 py；notes 338 md / 341 files；sdk/xmnpu tools 269 py / notes 338 md / 341 files；sdk/xmnpu find 753/19,358,209 B；tracked `git ls-files sdk/xmnpu` 753/19,358,209 B；`du -sb sdk/xmnpu`=19,394,387 B。主仓 `/vol1/1000/DeepSeek 工作区/小米Pad项目/sdk/xmnpu`（含未入库 artifacts，本轮未改其 artifacts）：find 1,481/297,706,682 B，`du -sb` 297,767,784 B，tracked 749/19,293,319 B（R65 erratum 后基线；本轮未合入主仓）。

## 2026-12-25 Round 65：P1 ArgMax/ArgMin 常量/静态输入 host MVP 集成（仅主机/离线，未触设备）

- 集成：`ice/integrate-r65`（基线 33ac644）cherry-pick `ice/argmaxmin-mvp@783beac`（base a61a8d0，单提交）-> `741fa0b`；按 hunk 解冲突保留 Round64 Gather/Scatter 全部 op（ScatterND/ScatterElements/GatherElements/GatherND）+ ArgMax/ArgMin；无强推；未触 e35488f；未恢复 ScatterND lowering。
- ArgMax/ArgMin MVP（host-only）：`tools/xmnpu_onnx_importer.py` + `tools/xmnpu_ir.py` 注册/interpret + `tools/xmnpu_lowering.py` fail-closed `E_LOWERING` + `tools/test_xmnpu_onnx_argmaxmin.py` 18/18 + `notes/xmnpu-p1-argmaxmin-mvp.md`。语义：常量/静态输入；rank-0 按 ONNX 拒绝；axis/keepdims/select_last_index 校验；`select_last_index=0` tie 低索引优先；常量折叠。**无 plan lowering/设备/新 ELF/runtime/kernel/guard/preflight/waiver/阈值/默认行为改动**。
- 回归（`.tmp_r65/logs/r65_regress.log`，全部 RC=0）：py_compile PASS；argmaxmin 18/18；gather_elements 15/15；gather_nd 15/15；scatter_elements 16/16；scatter 12/12；gather 12/12；IR 36/36；lowering 311/311；passes 35/35；guard 209/209；preflight 65/65；runner_preflight 14/14；frame_manifest 13/13；convgen 43/43；ULP accum+phase1 PASS；Conv diag 6/6；convgen combo 1/1；io_cache_plan 17 PASS；memplan 40/40；tilegen 190/190；conv_ops --check-tpl 17/17；onnx_int8 3/3；int8 graph_compile 16/16；int8_quant_dd PASS；int8_qdq 6/6；QA 26/26（35.4s；首次 QA 缺 fsr4 tests npz 为环境缺口，只读 symlink 主仓后复跑通过并移除 symlink）。
- 计数（实测，worktree，同步后）：tools 268 py；notes 335 md/338 files；sdk/xmnpu tools 268 py / notes 335 md/338 files；sdk/xmnpu find 749/19,293,319 B（tracked 749/19,293,319 B；`du -sb` 19,329,299 B，worktree 无未入库 artifacts；含本轮新增 3 文件+后续计数口径更正）。主仓 `/vol1/1000/DeepSeek 工作区/小米Pad项目/sdk/xmnpu`（含未入库 artifacts，本轮未改其 artifacts）find 1,481/297,706,412 B，`du -sb` 297,767,514 B，tracked 749/19,293,319 B（Round65 最终 ff-only 合入 main 后实测，2026-12-25）。
- Round64 计数校正（lead 合入后主仓实测 2026-12-25）：root tools 267 py、notes 333 md/336 files、sdk/xmnpu tracked 746 files/19,254,807 B、find 1,478 files/297,668,170 B、`du -sb` 297,729,100 B。R64 sync note 曾写 749/19,248,377 B（worktree/tracked 口径混用）且与主仓实测不一致；以主仓实测为准。base(85a6222) tracked 741/19,193,101 B（R63 sync note 19,191,658 B 差 +1,443 B）历史校正保留。
- 限制：仅主机/离线；未触设备/adb/su/NPU；未真机；不得写 device proven。

## 2026-12-25 Round 64：P1 GatherElements + GatherND 常量索引 host MVP 集成（仅主机/离线，未触设备）

- 集成：`ice/integrate-r64`（基线 85a6222）cherry-pick `ice/gatherelements-mvp@9c0e05c/4fc9a80` + `ice/gathernd-mvp@9a17e28/a658580`（按 hunk 解冲突，保留 Round63 ScatterElements + 两条新 op）+ 回归修复 `901b583`（GatherElements interpret 误落 GatherND 分支补 continue）；无强推；未触 e35488f。
- GatherElements MVP（host-only）：`tools/xmnpu_onnx_importer.py` `_op_GatherElements` + `tools/xmnpu_ir.py` 注册/interpret + `tools/xmnpu_lowering.py` fail-closed `E_LOWERING` + `tools/test_xmnpu_onnx_gather_elements.py` 15/15 + `notes/xmnpu-p1-gatherelements-mvp.md`。语义：常量 indices/int64、静态 shape、axis 归一化（含负 axis）、负索引归一化、OOB `E_INDEX_OOB`、shape/rank/axis fail-closed。
- GatherND MVP（host-only）：`tools/xmnpu_onnx_importer.py` `_op_GatherND` + `tools/xmnpu_ir.py` 注册/interpret + `tools/xmnpu_lowering.py` fail-closed `E_LOWERING` + `tools/test_xmnpu_onnx_gather_nd.py` 15/15 + `notes/xmnpu-p1-gathernd-mvp.md`。语义：常量 indices/int64、静态 shape、`batch_dims=0`（MVP）、负索引归一化、OOB `E_INDEX_OOB`、index_depth/rank/shape fail-closed。
- ReferenceEvaluator 对拍仅 `ImportError` 跳过，断言失败不吞。**无 plan lowering/设备/新 ELF/runtime/kernel/guard/preflight/waiver/阈值/默认行为改动**；ScatterND lowering 仍暂停。
- 回归（`.tmp_r64/logs/r64_regress.log`，全部 RC=0）：py_compile PASS；gather_elements 15/15；gather_nd 15/15；scatter_elements 16/16；scatter 12/12；gather 12/12；IR 36/36；lowering 311/311；passes 35/35；guard 209/209；preflight 65/65；runner_preflight 14/14；frame_manifest 13/13；convgen 43/43；ULP accum+phase1 PASS；Conv diag 6/6；convgen combo 1/1；io_cache_plan 17 PASS；memplan 40/40；tilegen 190/190；conv_ops --check-tpl 17/17；onnx_int8 3/3；int8 graph_compile 16/16；int8_quant_dd PASS；int8_qdq 6/6；QA 26/26（35.3s；首次 QA 缺 fsr4 tests npz 为环境缺口，只读 symlink 主仓后复跑通过并移除 symlink）。
- 计数（实测，worktree，同步后）：tools 267 py；notes 333 md/336 files；sdk/xmnpu tools 267 py / notes 333 md/336 files；sdk/xmnpu find 746/19,248,377 B（tracked 746/19,248,377 B；`du -sb` 19,284,185 B）。Round64 计数校正（Round65，lead 合入后主仓实测 2026-12-25）：主仓 `/vol1/1000/DeepSeek 工作区/小米Pad项目/sdk/xmnpu` tracked 746 files/19,254,807 B、find 1,478 files/297,668,170 B、`du -sb` 297,729,100 B（R64 sync note 曾写 749/19,248,377 B，worktree/tracked 口径混用；以主仓实测为准）；base(85a6222) tracked 741/19,193,101 B。
- Round63 口径校正：base(main 85a6222) tracked 实测 741/19,193,101 B（R63 sync note 19,191,658 B 差 +1,443 B；R63 acceptance “740/19,163,149 B”为预提交口径）。
- 限制：仅主机/离线；未触设备/adb/su/NPU；未真机；不得写 device proven。

## 2026-12-25 Round 63：P1 ScatterElements 常量索引 host MVP 集成（仅主机/离线，未触设备）

- 集成：`ice/integrate-r63`（基线 a61a8d0）cherry-pick `ice/scatterelements-mvp@3d8f625`/`5b6a53c` + 测试加固 `1d2fe66`（ReferenceEvaluator 对拍仅捕获 ImportError，断言失败不吞）；无冲突；保留 Round62。
- ScatterElements MVP（host-only）：`tools/xmnpu_onnx_importer.py` `_op_ScatterElements` + `tools/xmnpu_ir.py` 注册/interpret + `tools/xmnpu_lowering.py` fail-closed `E_LOWERING` + `tools/test_xmnpu_onnx_scatter_elements.py` 16/16 + `notes/xmnpu-p1-scatterelements-mvp.md`。语义：reduction=none/缺省、indices initializer/常量 int64、全静态同 rank、axis 归一化（含负 axis）、负 indices 归一化、OOB `E_INDEX_OOB`、重复目标坐标 `E_SCATTER_DUPLICATE_INDEX`、非轴维 `indices.shape[i]<=data.shape[i]`（importer+interpret fail-closed `E_SHAPE_INFER`）；不支持项清晰诊断。**无 plan lowering/设备/新 ELF/runtime/kernel/guard/preflight/waiver/阈值/默认行为改动**；ScatterND lowering 仍暂停。
- 回归（`.tmp_r63/logs/`，全部 RC=0）：py_compile PASS；scatter_elements 16/16；scatter 12/12；IR 36/36；lowering 311/311；passes 35/35；guard 209/209；preflight 65/65；runner_preflight 14/14；frame_manifest 13/13；convgen 43/43；ULP accum+phase1 PASS；Conv diag 6/6；convgen combo 1/1；io_cache_plan 17 PASS；memplan 40/40；tilegen 190/190；conv_ops --check-tpl 17/17；onnx_int8 3/3；int8 graph_compile 16/16；int8_quant_dd PASS；int8_qdq 6/6；QA 26/26（35.0s）。
- 计数（实测，worktree）：tools 265 py；notes 330 md/333 files；sdk/xmnpu tools 265 py / notes 330 md/333 files；sdk/xmnpu find 741 files / 19,176,348 B（tracked 740/19,163,149 B；`du -sb` 19,217,932 B）。主仓 `/vol1/1000/DeepSeek 工作区/小米Pad项目/sdk/xmnpu`（含未入库 artifacts，R63 当时主仓基线）find 1,470/297,561,450 B，du-sb 297,611,662 B，tracked 738，untracked 732。
- Round62 notes 计数更正：实测基线 328 md/331 files（Round62 文档写 327/330，漏计 1）；Round63 为 330/333。
- 限制：仅主机/离线；未触设备/adb/su/NPU；未真机；不得写 device proven。

## 2026-12-25 Round 62：ScatterND 常量索引 host MVP + ULP 审计 probe 集成（仅主机/离线，未触设备）

- 集成：`ice/integrate-scatternd-ulp`（基线 06359ba）cherry-pick `26f60cb`（ScatterND host MVP）+ `c0ea128`（ULP audit+probe）；无冲突；保留 Round57–61。
- ScatterND MVP：`tools/xmnpu_onnx_importer.py` `_op_ScatterND` + `tools/xmnpu_ir.py` interpret + `tools/xmnpu_lowering.py` fail-closed `E_LOWERING` + `tools/test_xmnpu_onnx_scatter.py` 12/12 + `notes/xmnpu-p1-scatternd-mvp.md`。语义：reduction=none、indices 常量 int64、全静态、K==rank(data)、负索引归一化、OOB/重复索引 fail-closed；不支持项清晰诊断。**无 plan lowering/设备/新 ELF/runtime/kernel/guard/preflight/waiver 改动**。
- ULP 审计：`tools/xmnpu_ulp_probe.py` + `notes/xmnpu-p4-ulp-audit.md`（诊断，不改阈值/门禁/口径）；probe max_ulp_all=1（seed=1/2/42）；strict max_ulp Fail / atol+rtol Pass，`atol=2e-2` 特例，Path A/C 未决。
- 回归（`.tmp_r62/logs/regressions.log`，全部 RC=0）：py_compile PASS；scatter 12/12；IR 36/36；lowering 311/311；passes 35/35；guard 209/209；preflight 65/65；runner_preflight 14/14；frame_manifest 13/13；convgen 43/43；ULP accum+phase1 PASS；Conv diag 6/6；convgen combo 1/1；io_cache_plan 17 PASS；memplan 40/40；tilegen 190/190；conv_ops --check-tpl 17/17；onnx_int8 3/3；int8_graph_compile 16/16；int8_quant_dd PASS；int8_qdq 6/6；QA 26/26（34.9s）；spot gather 12/12、slice 8/8。
- 计数（实测）：tools 顶层 264 py（tools/ 全量 307 py）；notes 327 md / 330 文件；sdk/xmnpu tracked 733 文件 / 19\,018\,813 B（`git ls-files` 字节和）；worktree find 738 / 19,045,768 B；`du -sb sdk/xmnpu` = 19,081,080 B。主仓（Round61 合入后 lead 实测）find 1,465 文件 / 297,516,681 B，`du -sb sdk/xmnpu` = 297,576,869 B（find/du 口径，含未入库 artifacts）。
- Round61 计数更正：合入后实测 1,465 / 297,516,681 B，du 297,576,869 B（替换“合入后预期 1,465 / 297,516,681 B”）。
- 限制：仅主机/离线；未触设备/adb/su/NPU；未真机；不得写 device proven。

## 2026-12-25（Round 61：int8 reduce_mean_f32 keepdims=1 host lowering 集成，ice/integrate-keepdims；仅主机/离线，未触设备）

- cherry-pick `ice/int8-reduce-keepdims@015fe7a`（base 6778e1b）到 `ice/integrate-keepdims`（base a660c63）；无新增 ELF/plan/guard/preflight/waiver/阈值/默认行为改动。
- 语义：`reduce_mean_f32` keepdims=1 仅 `f32/NHWC/rank4/N=1/axes=[2,3]`；输出逻辑 `[1,C,1,1]`/物理 `[1,1,1,C]`；keepdims=0 契约不变（`[1,C]/NC|logical`）；计算链路不变（copy2d+tile_add sequential sum+exact /N+flat copy）。其它 keepdims/axes/rank/N>1/非 f32 仍 fail-closed（`E_INT8_OP_UNSUPPORTED`）。
- 回归：py_compile PASS；IR 36/36；lowering 311/311；passes 35/35；guard 209/209；preflight 65/65；runner_preflight 14/14；frame_manifest 13/13；convgen 43/43；ULP 2 PASS；Conv diag 6/6；convgen 组合 1/1；io_cache_plan 17 PASS；memplan 40/40；tilegen 190/190；conv_ops --check-tpl 17/17；onnx_int8 3/3；int8 graph_compile 16/16；int8_quant_dd PASS；int8_qdq 6/6；QA 26/26；全部 RC=0（`.tmp_r61/logs/`）。
- 计数（实测）：262 tools / 325 notes.md（notes/ 328 文件）；sdk/xmnpu tracked 733 文件 / 19,103,146 B，sdk/xmnpu 全部文件 733 / 19,103,146 B，`du -sb sdk/xmnpu`=19,138,212 B；主仓磁盘口径（含未入库 artifacts）Round61 合入后实测：sdk/xmnpu find 1,465 文件 / 297,516,307 B（Round60 实测 1,464/297,493,454 B + 本轮 sdk delta +1/+23,055 B）；`du -sb sdk/xmnpu` 合入后实测见报告。
- 口径更正：Round60 主仓磁盘口径推算值更正为实测（find 1,464 / 297,493,454 B，du -sb 297,553,576 B）。见 `notes/xmnpu-p3-sdk-sync-20261225-r61.md`。

## 2026-12-25（Round 60：P1 LayerNorm host lowering 集成，ice/integrate-ln；仅主机/离线，未触设备）

- cherry-pick `ice/ln-lowering`（`cf6a611`/`e45c0d3`，基于 b955a43）到 `ice/integrate-ln`（基线 b4d5ab5）并 ff-only 入 main（`a660c63`）；无新增 ELF/plan/guard/preflight/waiver/阈值/默认行为改动。
- 语义：Div 非常量分母 / Sqrt 输入 fail-closed（`E_LOWERING`）；rank2/3/4 已声明广播支持；真实 ONNX `LayerNormalization` e2e（f16 lowering）max_abs 0.00094–0.00244。非阻塞遗留（记录不改）：Abs 正性保守、rank3 scalar mean/var docstring。
- 回归：py_compile PASS；IR 36/36；lowering 311/311；passes 35/35；guard 209/209；preflight 65/65；runner_preflight 14/14；frame_manifest 13/13；convgen 43/43；ULP 2 PASS；Conv diag 6/6；convgen 组合 1/1；tilegen 190/190；conv_ops --check-tpl 17/17；QA 26/26；io_cache_plan 17 PASS；全部 RC=0（`.tmp_r60/logs/`）。
- 计数（实测）：262 tools / 324 notes.md（notes/ 327 文件）/ sdk/xmnpu 732 文件 19,080,091 B（worktree）；主仓磁盘口径（含未入库 sdk/xmnpu/artifacts）Round60 合入后实测：find 1,464 文件 / 297,493,454 B，du -sb 297,553,576 B（取代先前基线+净增推算）。
- 口径更正：Round59 文档时间 15:45→15:33（按 b4d5ab5）。见 `notes/xmnpu-p3-sdk-sync-20261225-r60.md`。

## 2026-12-25 Round 59：ULP Phase 1 主机仿真 + Conv 支持矩阵/诊断 + Scatter 调研集成同步

- 集成：`ice/integrate-r59`（基线主仓 `b955a43`）无冲突 cherry-pick `free-beam/ulp-fix`（`666dfd5`/`692fec3`/`68507bc`）、`free-beam/conv-general`（`90ab4e8`/`c996181`）、`ice/p1-scatter-survey`（`db682d6`）；无 merge 分叉。
- 代码/笔记：新增 `tools/xmnpu_ulp_accum_sim.py`、`tools/xmnpu_ulp_phase1_mobilenet.py`、`tools/test_xmnpu_ulp_accum_sim.py`、`tools/test_xmnpu_ulp_phase1_mobilenet.py`、`tools/test_xmnpu_convgen_phase2_combos.py`、`tools/test_xmnpu_p1_conv_diagnostics.py` 与 `notes/xmnpu-p4-ulp-fix.md`、`notes/xmnpu-p1-conv-general-support-matrix.md`、`notes/xmnpu-p1-scatter-survey.md`；无生产 lowering 改动。
- 事实口径：**ULP Phase 1 仅 host 仿真/设计与可行性，非设备验证；严格 ULP 口径决策（Path A/C）仍待用户确认、未定**；Conv/Scatter 仅主机/离线，**Scatter 未实现、未设备验证**；未集成 ULP Phase 2 报告/ULP 审计笔记/LN lowering/int8 keepdims；未改 guard/阈值/默认行为/验收口径；**未触设备/ADB/NPU，不得写 device proven**。
- 证据（主机，`TMPDIR=/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/.tmp_r59`）：ULP aggregate max_current_vs_ref 94 / max_fused_vs_ref 1 / max_bias_effect 95；phase1 current_max 1024 / fused_max 0；ULP 两测试 PASS、conv 诊断 6/6、convgen 组合 1/1、convgen 43/43；IR 36/36、lowering 291/291、passes 35/35、guard 209/209、preflight 65/65、runner_preflight 14/14、frame_manifest 13/13、tilegen 190/190、`--check-tpl` 17/17、QA 26/26。
- SDK：同步 6 个新工具 + 4 篇新 notes（含本轮 sync note）+ 更新后的 toolchain/acceptance 镜像；root/SDK 共享文件 SHA-256 一致；终版 262 tools / 322 notes.md（notes/ 325 文件）、sdk/xmnpu 730 文件 / `18,999,807` B（worktree 磁盘口径）；主仓磁盘口径 1,462 文件 / `297,413,170` B（实测）。

## 2026-12-25 Round 58：P3 QDQ/Conv 保守融合原型同步

- 集成：`ice/integrate-fusion`（基线 `ab7000b`）按序 cherry-pick `free-beam/fusion-impl`
  （`6e0b614`/`9cb5917`/`ae315f6`/`ebcba0e`），无冲突/无 merge 分叉。
- 代码：`tools/xmnpu_passes.py` 新增 opt-in `qdq_conv` pass（不在 `DEFAULT_PASSES`，默认关闭）；仅匹配特定 QDQ+Conv(f32)+QDQ 图且满足保守门控/误差界才改写为 QLinearConv；per-channel 对称 int8 权重量化为近似/非逐位。`tools/test_xmnpu_passes.py` 新增 6 用例（passes 35/35）。
- 事实口径：opt-in、默认关闭、仅特定图模式、近似/非逐位、误差界门控；**仅主机/离线，未触设备/ADB/NPU，不得写 device proven**；未新增 ELF/plan；未改 guard/preflight/quantization policy/默认 pipeline。
- 证据（主机，`TMPDIR=/vol1/1000/DeepSeek 工作区/小米Pad项目/.tmp_r58_ice`）：passes 35/35、IR 36/36、lowering 291/291、compile 32/32、guard 209/209、preflight 65/65、runner_preflight 14 PASS、QA 26/26；int8 qdq 6/6、qadd 6/6、qgap 5/5、qmm 5/5、graph_compile 14/14、quant_dd PASS。
- SDK：同步 2 工具 + 5 篇 notes（含 `xmnpu-p3-fusion-survey.md`、`xmnpu-p3-fusion-qdq.md`、本轮 sync note、更新 status/acceptance）；root/SDK 共享文件 SHA-256 一致；终版 256 tools / 318 notes.md（notes/ 321 文件）、sdk/xmnpu 720 tracked 文件 / 18,931,931 B（worktree 磁盘口径；Round56 主仓磁盘口径同口径计算 1,452 文件 / 297,345,909 B）。

## 2026-12-25 Round 57：P1 ONNX 前端 v2 LayerNormalization importer 分解同步

- 集成：`ice/integrate-frontend`（基线 `6778e1b`）按序 cherry-pick `free-beam/frontend-v2 @ e7dff22`
  （`d5c028c`/`b924ae8`/`a0ad874`/`e7dff22`），无冲突/无 merge 分叉。
- 代码：`tools/xmnpu_onnx_importer.py` 新增 LayerNormalization importer 分解与常量折叠（f16/f32；stash_type 默认/仅 1；
  Scale 必填；Bias 可选；分解为 ReduceMean/Sub/Mul/Add/Sqrt/Div + 可选 Mul/Add）；`tools/test_xmnpu_ir.py` 新增语义/诊断/边界测试（IR 36/36）。
- 事实口径：LayerNormalization 仅 importer 分解与常量折叠；标准 LayerNorm 在 P1 lowering 仍不可端到端 interpret
  （ReduceMean 通道轴、elementwise 非恒定广播、Cast f32 alias；返回 E_LOWERING）。仅主机/离线，未触设备/ADB/NPU，不得写 device proven。
- 证据（主机，`/tmp/free_eval/lead_integrate_frontend/regress.log`）：IR 36/36、lowering 291/291、passes 29/29、compile 32/32、
  guard 209/209、preflight 65/65、robustness 40/40、memplan 40/40、int8_quant_dd PASS、int8_qdq 6/6、int8_graph_compile 14/14、
  runner_preflight 14、frame_manifest 13、io_cache_plan 17、kgraph_runner_lifecycle 4/4、kgraph_runner_cli 19/19、tilegen 190/0、QA 26/26。
- SDK：同步 2 工具 + 3 篇 notes（含 `xmnpu-p1-layernorm-decomp.md`、`xmnpu-p1-frontend-v2-survey.md`、本轮 sync note）；
  root/SDK 共享文件 SHA-256 一致；终版 256 tools / 315 notes.md（notes/ 318 文件）、sdk/xmnpu 717 tracked 文件 / 18,886,714 B（worktree 磁盘口径；Round56 主仓磁盘口径合入后预计 1,449 文件 / 297,300,692 B（主仓磁盘实测））。

> 事实源是根工作区 `/vol1/1000/DeepSeek 工作区/小米Pad项目`；`sdk/xmnpu/` 是交付快照。
> 自动同步范围：顶层 `tools/xmnpu_*.py`、`tools/test_xmnpu_*.py`、`notes/*.md`，以及 runner 源
> `tools/npu/src/xmnpu_kgraph_run.cpp` → `sdk/xmnpu/src/xmnpu_kgraph_run.cpp` 与
> `sdk/xmnpu/tools/npu/src/xmnpu_kgraph_run.cpp`。
> `artifacts/`、`models/`、二进制、缓存、虚拟环境与 git 不在自动同步范围。同步脚本按 SHA-256
> 比较逐文件复制，并在扫描前后检查源文件 mtime/size 稳定性。

## 2026-12-25 Round 60 — P1 LayerNormalization host lowering 集成（仅主机/离线）

- 基线：`b4d5ab5`（Round 59）。分支 `ice/integrate-ln` cherry-pick `ice/ln-lowering` `cf6a611`/`e45c0d3`。
- 变更：`tools/xmnpu_lowering.py` + `tools/test_xmnpu_lowering.py` + `notes/xmnpu-p1-layernorm-lowering.md`；Div 非常量分母/Sqrt 输入 fail-closed；rank2/3/4 已声明广播支持；真实 ONNX LayerNormalization e2e max_abs 0.00094–0.00244（f16 lowering）。无 guard/preflight/waiver/阈值/默认行为改动，无新 ELF/plan。
- 文档修正：Round59 时间 15:45→15:33（按 b4d5ab5；`notes/xmnpu-v1-acceptance.md`、`sdk/xmnpu/README.md`）。
- 回归（TMPDIR=.tmp_r60）：py_compile PASS；IR 36/36；lowering 311/311；passes 35/35；guard 209/209；preflight 65/65；runner_preflight 14/14；frame_manifest 13/13；convgen 43/43；ULP 2 PASS；Conv diag 6/6；convgen 组合 1/1；tilegen 190/190；conv_ops --check-tpl 17/17；QA 26/26；io_cache_plan 17 PASS；全部 RC=0。
- 限制：仅主机/离线，未触设备/adb/su/NPU，非 device proven；Abs 正性保守/rank3 scalar docstring 为非阻塞遗留（记录不改）。
- 计数（实测）：262 tools / 324 notes.md（notes/ 327 文件）/ sdk/xmnpu 732 文件 19,080,091 B（worktree）；主仓磁盘口径（含未入库 sdk/xmnpu/artifacts）Round60 合入后实测：find 1,464 文件 / 297,493,454 B，du -sb 297,553,576 B（取代先前基线+净增推算）。见 `notes/xmnpu-p3-sdk-sync-20261225-r60.md`。

## 2026-12-25 10:48 Round 52 P2 静态 N 行 TMA 离线生成器集成补同步

- 触发：Round 52（lead 集成；free-beam 只读复核 PASS，未使用 iceman）集成 `free-beam/loop8-staticn`（commits `dd93fdf` + `bf27354`）到 `free-beam/integrate-staticn`（基线主仓 HEAD `64b5d5e`）；cherry-pick 原样带入，无内容改动。
- 实现：新增 `tools/xmnpu_p2_staticn_variants.py`、`tools/test_xmnpu_p2_staticn_variants.py`、`notes/xmnpu-p2-staticn-variants.md`；N=1..8 静态 N 行 TMA 生成器；N=8 与 static8 字节一致；N<8 仅离线、不注册 guard、不上机；f00/f10 语义未证。
- 测试：staticn **105/0**；py_compile 通过；全量主机回归 OVERALL_RC=0：IR 35/35、lowering 291/291、passes 29/29、compile 32/32、guard 209/209、preflight 65/65、robustness 40/40、convtranspose 22/0、tilegen 190/0、QA 26/26（exit 0）。
- 复核：free-beam 只读 PASS（未使用 iceman）；未修改仓库、未触设备/ADB/NPU。
- 文档：更新主笔记、新增同步记录、更新 toolchain §105、acceptance；同步受影响文件；终版 **249 tools / 304 notes.md**（notes/ 307 文件）、sdk/xmnpu **1,431 文件**。workflow/README 不进 SDK；仅主机/离线、未触设备/未真机、无新 ELF/plan、未改 guard/生产内核。


## 2026-12-25 10:25 Round 50 P1 Relu/Clip 布局扩展集成补同步

- 触发：Round 50（lead 集成；free-beam 只读复核 PASS，未使用 iceman）集成 `free-beam/reluclip-layout`（tip `6c6dd21`）到 `free-beam/integrate-reluclip`（基线主仓 HEAD `6188178`，含 Round 49 Neg/Abs）；合并冲突最小 hunk 解决，同时保留 Neg/Abs 与 Relu/Clip。
- 实现：`tools/xmnpu_lowering.py::_lower_relu` / `_lower_clip` 复用 `_f32_activation_layout` / `_ready_after_f32_activation`，支持 rank-4 NHWC、rank-3 NLC、rank-2 NC；Clip 零拷贝与输入式界限、空张量 `E_LOWERING`；f16 计算链与 TileBackend hook 保持。
- 测试：`tools/test_xmnpu_lowering.py` 286→**291/291**（Neg/Abs 5 + Relu/Clip 11，无漏/重）；`tools/test_xmnpu_tilegen.py` **190/190**；py_compile 通过。
- 主仓全量主机回归 `OVERALL_RC=0`：IR 35/35（8.49s）、lowering 291/291、passes 29/29（31.78s）、compile 32/32、guard 209/209、preflight 65/65（3.114s）、robustness 40/40、QA 26/26（37.8s）、tilegen 190/190。
- 复核：free-beam 只读 PASS（lowering 291/291、tilegen 190/190；未修改仓库、未触设备/ADB/NPU、未使用 iceman）。
- 文档：更新主笔记 `notes/xmnpu-p1-reluclip-layouts.md`、新增同步记录 `notes/xmnpu-p1-sdk-sync-20261225-reluclip-layouts.md`、更新 toolchain §104、acceptance；同步受影响文件；终版 **247 tools / 302 notes.md**（notes/ 305 文件）、sdk/xmnpu **1,426 文件**。workflow/README 不进 SDK；仅主机/离线、未触设备/未真机、无新 ELF/plan。


## 2026-12-25 10:15 Round 49 P1 Neg/Abs 布局扩展集成补同步

- 触发：Round 49（lead 集成；free-beam 只读复核 PASS，未使用 iceman）集成 `free-beam/negabs-layout`（tip `025b9e2`）到 `free-beam/integrate-negabs`（基线 `900f102`）；`tools/xmnpu_lowering.py::_lower_neg_abs` 复用 `_f32_activation_layout` / `_ready_after_f32_activation`，支持 rank-4 NHWC；仅改动 3 个功能文件。
- 实现：rank-4 NCHW/NHWC、rank-3 NLC、rank-2 NC 行为保持；空张量结构化 `E_LOWERING`；f16 语义 Neg=x*-1、Abs=max(x,-x)+0；binary TileBackend hook / legacy 回退保持；`LOWERING_OPS` strategy 文案补充。
- 测试：`tools/test_xmnpu_lowering.py` 275→**280/280**（+5 checks）；`tools/test_xmnpu_tilegen.py` **190/190**；py_compile 通过。
- 主仓全量主机回归 `OVERALL_RC=0`：IR 35/35（7.52s）、lowering 280/280、passes 29/29（28.02s）、compile 32/32、guard 209/209（8.182s）、preflight 65/65（3.303s）、robustness 40/40、QA 26/26（44.7s）。
- 复核：free-beam 只读 PASS（lowering 280/280、tilegen 190/190；未修改仓库、未触设备/ADB/NPU、未使用 iceman）。
- 文档：更新主笔记 `notes/xmnpu-p1-negabs-layouts.md`、新增同步记录 `notes/xmnpu-p1-sdk-sync-20261225-negabs-layouts.md`、更新 toolchain §103、acceptance；同步 2 工具与 4 篇 notes；终版 **247 tools / 300 notes.md**（notes/ 303 文件）、sdk/xmnpu **1,424 文件**。workflow/README 不进 SDK；仅主机/离线、未触设备/未真机、无新 ELF/plan。


## 2026-12-25 09:40 Round 48 P4 CI 自包含主机回归 17→21 项补同步

- 触发：Round 48（lead；free-beam 只读复核 PASS，未使用 iceman）在 `.github/workflows/xmnpu-local-ci.yml` self-contained 步骤追加 4 个纯主机测试：`test_xmnpu_phase.py`、`test_xmnpu_kgraph_runner_cli.py`、`test_xmnpu_p3_queue.py`、`test_xmnpu_p4_queue.py`（17→21 项）。仅改 workflow 与文档，未改编译器/lowering/passes/内核/guard/preflight。
- 干净归档：`git archive HEAD`（da5cea2）+ 覆盖 workflow，无 artifacts/prepared/golden → 21/21 rc=0（`/tmp/round46_clean_ci.log`；job `bash-5602ffcf4b344c8c`），YAML jobs=host-local,device-smoke、self_contained_commands=21；新增测试结果：phase 37/37、kgraph_runner_cli 19/19、p3_queue OK（19 tests）、p4_queue OK（13 tests）。
- 主仓全量主机回归 EXIT=0（`/tmp/round46_regress.log`）：IR 35/35（5.93s）、lowering 275/275、passes 29/29（23.96s）、compile 32/32、guard 209/209（7.770s）、preflight 65/65（2.963s）、robustness 40/40（`--no-write`）、QA 26/26（34.5s）。
- 复核：free-beam 只读 PASS（Timeline `p4-ci-more-review`、报告 `/tmp/free_eval/beam_r46/review.md`；未修改仓库、未触设备/ADB/NPU）：干净归档 21/21 rc=0、独立覆盖 workflow、YAML 21 项、新增测试结果一致、依赖审计无 NDK/设备依赖（`kgraph_runner_cli` 宿主 C++ CLI 测试需 g++，GitHub runner 自带）；残余风险：未触发远端 GitHub Actions、21 项非全部测试、clean run 用仓库 venv。
- 文档：新增主笔记与同步记录 `notes/xmnpu-p4-ci-more.md`、`notes/xmnpu-p4-sdk-sync-20261225-ci-more.md`；更新 `notes/xmnpu-toolchain-status.md` §102、acceptance、README；终版 **247 tools / 298 notes.md**（notes/ 301 文件）、sdk/xmnpu **1,422 文件 / 297003629 B**。workflow/README 不进 SDK。

## 2026-12-25 09:10 Round 47 P2 LeakyRelu 布局通用化补同步

- 触发：Round 47（lead 实现；free-beam 只读复核 PASS，未使用 iceman）在 `tools/xmnpu_lowering.py::_lower_leakyrelu` 改用 `_f32_activation_layout` / `_ready_after_f32_activation`，使 legacy 四算子与 TileBackend hook 都支持 rank-4 NCHW/NHWC、rank-3 NLC、rank-2 NC；默认 `tile_backend=None` 不变，未改 `tools/xmnpu_tilegen.py`。
- 语义：f16 数值与 legacy 一致，唯一允许差异为输入 `+0.0` 时的 ±0 符号；alpha 按 f16 舍入；NaN/±Inf 传播一致；空张量结构化 `E_LOWERING`；f32 输出未接入。
- 测试：`tools/test_xmnpu_lowering.py` 273→**275/275**（NHWC 链/rank-3/rank-2 parity 与 NumPy accuracy），`tools/test_xmnpu_tilegen.py` 190/190；主机全量回归 IR 35/35、lowering 275/275、passes 29/29、compile 32/32、guard 209/209、preflight 65/65、robustness 40/40、QA 26/26；**仅主机/离线，未触设备/ADB、无新 ELF/plan、未改 guard/preflight 规则或 waiver、未真机**。
- 复核：free-beam 只读 PASS（`/tmp/free_eval/beam_r47/review.md`）：全 65536 f16 位型 direct generated bitwise equal（alpha 0.2/0.0/-0.3/1000.0）、NCHW/NHWC/rank3/rank2 parity 通过、fallback 探针完整 legacy、6 种空 shape 结构化拒绝；非阻断项（±0 符号差异、alpha f16 舍入、f32 输出未接入、stats 按 backend 调用计数）入主笔记。
- 文档：新增主笔记与同步记录 `notes/xmnpu-p2-leakyrelu-layouts.md`、`notes/xmnpu-p2-sdk-sync-20261225-leakyrelu-layouts.md`；更新 toolchain §101、acceptance、README；终版 **247 tools / 296 notes.md**（notes/ 299 文件）、sdk/xmnpu **1,420 文件 / 296985710 B**。

## 2026-12-25 08:55 Round 46 P2 TileBackend HardSigmoid 生成 hook 补同步

- 触发：Round 46（lead 实现；free-beam 只读复核 PASS，未使用 iceman）在 `tools/xmnpu_tilegen.py` 新增 `TileBackend.lower_hardsigmoid`：f32 affine→clamp 的单 `tile_pointwise` 节点，C<Cp 用 f16 0/1 mask、C==Cp 单输入；`tools/xmnpu_lowering.py::_lower_hardsigmoid` 在 `tile_backend` 启用时优先走生成节点，否则完整回退 legacy；默认 `tile_backend=None` 时 `tileir_ops=0`、行为与 Round 43 一致。
- 语义：有限值/±Inf 与 legacy 位级一致；NaN 仅数值等价（lowering 全 65536 f16 位型穷举 2044 个 NaN payload 位型差，direct generated 位级一致）；`alpha`/`beta` 非有限时 hook 常量校验回退 legacy；mask 为前 C=1、padding=0 的 f16 向量。
- 测试：`tools/test_xmnpu_lowering.py` 269→**273/273**（C=5 双层位级 parity/stats、C=16 单输入 parity/stats、NHWC+rank3+rank2 parity/stats）；`tools/test_xmnpu_tilegen.py` **190/190**；主机全量回归 IR 35/35、lowering 273/273、passes 29/29、compile 32/32、guard 209/209、preflight 65/65、robustness 40/40、QA 26/26；**仅主机/离线，未触设备/ADB、无新 ELF/plan、未改 guard/preflight 规则或 waiver、未真机**。
- 复核：free-beam 只读 PASS（`/tmp/free_eval/beam_r46/review.md`）：direct generated 全 65536 f16 位型 bitwise、lowering parity mismatch=0、padding（含 NaN，`equal_nan=True`）一致、fallback 探针 `tileir_fallback=1` 且 legacy `tile_ops=4`；非阻断项入主笔记。
- 文档：新增主笔记与同步记录 `notes/xmnpu-p2-hardsigmoid-tileir.md`、`notes/xmnpu-p2-sdk-sync-20261225-hardsigmoid.md`；更新 toolchain §100、acceptance、README；终版 **247 tools / 294 notes.md**（notes/ 297 文件）、sdk/xmnpu **1,418 文件 / 296961864 B**。

## 2026-12-25 08:30 Round 45 P2 TileBackend HardSwish/LeakyRelu 生成 hook 补同步

- 触发：Round 45（lead 实现；free-beam 只读复核 PASS，未使用 iceman）在 `tools/xmnpu_tilegen.py` 新增 `TileBackend.lower_hardswish` / `lower_leakyrelu`，`tools/xmnpu_lowering.py` 的 `_lower_hardswish` / `_lower_leakyrelu` 在 `tile_backend` 启用时优先走单 `tile_pointwise` 节点，否则保持 legacy 路径；默认 `tile_backend=None` 时 `tileir_ops=0`。
- 语义：HardSwish 65536/65536 f16 位型与 legacy 一致；LeakyRelu 数值相等，除 `+0.0` 输入的 `±0` 符号差外位型一致；LeakyRelu 仍仅 rank-4 NCHW（未支持 NHWC/rank-3/rank-2），f32 dtype 未接入 lowering，alpha 按 f16 舍入，HardSigmoid 未接入。
- 测试：`tools/test_xmnpu_lowering.py` 267→**269/269**；`tools/test_xmnpu_tilegen.py` **190/190**；主机全量回归 IR 35/35、lowering 269/269、passes 29/29、compile 32/32、guard 209/209、preflight 65/65、robustness 40/40、QA 26/26；**仅主机/离线，未触设备/ADB、无新 ELF/plan、未改 guard/preflight 规则或 waiver、未真机**。
- 文档：新增主笔记与同步记录 `notes/xmnpu-p2-act-tileir.md`、`notes/xmnpu-p2-sdk-sync-20261225-act-tileir.md`；更新 toolchain §99、acceptance、README；终版 **247 tools / 292 notes.md**（notes/ 295 文件）、sdk/xmnpu **1,416 文件 / 296931399 B**。

## 2026-12-25 07:56 Round 44 P1 Pad rank-3/rank-2 零填充 lowering 补同步

- 触发：Round 44（free-beam 在隔离 worktree 实现，提交 `57fd174`；lead 复核后快进合入；独立只读复核 `beam-pad-review` PASS，未使用 iceman）在 `tools/xmnpu_lowering.py::_lower_pad` 新增 rank-3 `[N,L,C]`（pads 长度 6）与 rank-2 `[N,C]`（pads 长度 4）constant-zero lowering，rank-4 行为保留；channel pad 以 `Cp_out` 行步长、`pc0` 偏移写入，输出 ready/`io_layout.channel_pad` 一致；负 pad/空维/形状不匹配/reflect/edge/非零 constant/不支持的 rank/布局结构化拒绝；rank-3 channel pad 保留 N≤4096 copy2d 节点上限。仅主机/离线，未触设备/ADB、无新 ELF/plan、未改 guard/preflight 规则或 waiver。
- 验证：`tools/test_xmnpu_lowering.py` 253→**267/267**；独立复核官方 267/267、独立探针 **39/39 PASS**；主机全量回归 IR 35/35、lowering 267/267、passes 29/29、compile 32/32、guard 209/209、preflight 65/65、robustness 40/40、QA 26/26（`/tmp/round44_regress.log` EXIT=0）。
- 同步：更新 2 工具与 4 篇 notes（新增主笔记 `notes/xmnpu-p1-pad-rank.md` 与同步记录 `notes/xmnpu-p1-sdk-sync-20261225-pad-rank.md`，更新 toolchain §98/acceptance）；终版 **247 tools / 290 notes.md**（notes/ 293 文件）、sdk/xmnpu **1,414 文件 / 296903093 B**。详见 `notes/xmnpu-p1-pad-rank.md`、`notes/xmnpu-p1-sdk-sync-20261225-pad-rank.md`。

## 2026-12-25 07:34 Round 43 P1 HardSigmoid/HardSwish 主机 lowering 补同步

- 触发：Round 43（lead 实现；free-beam 只读复核 PASS，未使用 iceman）在 `tools/xmnpu_lowering.py` 新增 HardSigmoid/HardSwish 主机 lowering（rank-4 逻辑 NCHW/NHWC、rank-3 NLC、rank-2 NC；f32 计算、单次 f16 输出；HardSigmoid alpha/beta padded channels 掩码 0，HardSwish `x*clip(x/6+0.5,0,1)`；空张量与不支持 rank 结构化 `E_LOWERING`）；`tools/test_xmnpu_lowering.py` 248→**253/253**。仅主机/离线，未触设备/ADB、无新 ELF/plan、未改 guard/preflight 规则或 waiver。
- 验证：free-beam 只读复核 PASS（复核时点 253/253、24 个 rank-4 + 大用例/rank-3/rank-2/NHWC 链误差 0.0、padded channels 0、空/rank-1 拒绝；无阻断 bug）；本机探针 C=3/5/7/17 padded channels 全 0、`tile_backend="tileir"` 链路误差 0.0。主机回归 IR 35/35、lowering 253/253、passes 29/29、compile 32/32、guard 209/209、preflight 65/65、robustness 40/40、QA 26/26（`/tmp/round42_act_regress.log` EXIT=0）。
- 同步：更新 2 工具与 4 篇 notes（新增主笔记与同步记录 `notes/xmnpu-p1-sdk-sync-20261225-act-ext.md`）；终版 **247 tools / 288 notes.md**（notes/ 291 文件）、sdk/xmnpu **1,412 文件 / 296870552 B**。详见 `notes/xmnpu-p1-act-ext.md`、`notes/xmnpu-p1-sdk-sync-20261225-act-ext.md`。

## 2026-12-25 07:10 Round 42 P4 e2e 证据 JSON 入库补同步

- 触发：Round 42（lead；free-beam 只读复核 PASS）把 Round 41 引用的 13 个小证据 JSON 复制入 tracked `models/reports/e2e_evidence_20261223/`（258919 B）：int8 两模型 result、非 CNN summary、5 个 evidence、5 个 device_result；`models/models.json` 的 e2e report/evidence/device_result 改引用 tracked 副本并记录 `*_source`/`*_sha256`/`evidence_tracking`。仅证据拷贝/元数据/测试/文档；未触设备/ADB、未新跑模型、无新 ELF/plan、未改编译器/guard/preflight。
- 验证：新增 registry 第 5 项 `test_e2e_evidence_files_are_tracked_and_consistent`，**5/5 PASS**；`--list-models` 23 条；free-beam 复核 PASS（13 副本与源逐字节一致、干净镜像 registry 5/5、models.json 审计 0 errors；未使用 iceman）。主机回归 IR 35/35、lowering 248/248、passes 29/29、compile 32/32、guard 209/209、preflight 65/65、robustness 40/40、QA 26/26（`/tmp/round42_regress.log` EXIT=0）。
- 同步：更新 `tools/test_xmnpu_e2e_registry.py`、toolchain §96、acceptance，新增 `notes/xmnpu-p4-e2e-evidence.md` 与本记录；终版 **247 tools / 286 notes.md**（notes/ 289 文件）、sdk/xmnpu **1,410 文件 / 296837076 B**。`models/models.json`、`models/reports/`、`README.md` 仅根仓库、不进 SDK。详见 `notes/xmnpu-p4-e2e-evidence.md`、`notes/xmnpu-p4-sdk-sync-20261225-e2e-evidence.md`。

## 2026-12-25 06:57 Round 41 P4 e2e 元数据快照校准补同步

- 触发：Round 41（lead；free-beam 只读复核 PASS）校准 `models/models.json` 顶层 `e2e_summary` 与 23 模型逐模型 `e2e`：旧 18 模型快照保留为 `e2e_summary_history_20261222`，旧 int8 e2e 保留为模型级 `e2e_history_20261222`；新 summary model_count=23、device_pass 22（除 tinyyolov3）、local_fail 1；int8 两模型 exact/bitwise_exact（diff=0、max_abs=0、attempts=1、retry=false、guard waived、boot 不变）；5 个 P4 非 CNN 模型 f16 atol=rtol=0.02 单独门禁、strict_ulp 不声称；`next_gate` 明确不宣称 v1.0 gate 完成。
- 验证：`tools/test_xmnpu_e2e_registry.py` 新增元数据防漂移测试并 **4/4 PASS**；`--list-models` 23 条；free-beam 复核 PASS（`/tmp/free_eval/beam_r41/review.md`、audit 0 errors；未使用 iceman）。主机回归 IR 35/35、lowering 248/248、passes 29/29、compile 32/32、guard 209/209、preflight 65/65、robustness 40/40、QA 26/26（`/tmp/round41_regress.log`，EXIT=0）；仅元数据/测试/文档，未触设备/ADB、未新跑模型、无新 ELF/plan、未改编译器/guard/preflight 规则或 waiver。
- 同步：更新 `tools/test_xmnpu_e2e_registry.py`、toolchain（§95）、acceptance，新增 `notes/xmnpu-p4-e2e-snapshot.md` 与本记录；终版 **247 tools / 284 notes.md**（notes/ 287 文件）、sdk/xmnpu **1,408 文件 / 296815203 B**。`models/models.json`、`README.md` 仅根仓库、不进 SDK。详见 `notes/xmnpu-p4-e2e-snapshot.md`、`notes/xmnpu-p4-sdk-sync-20261225-e2e-snapshot.md`。

## 2026-12-25 06:30 Round 40 P4 CI 自包含主机回归 10→17 项与 ops 测试修复补同步

- 触发：Round 40（lead 实现；free-beam 只读复核 PASS）将 `.github/workflows/xmnpu-local-ci.yml` self-contained 主机回归扩为 **17 项**（新增 `test_xmnpu_layout_ops.py` 30/30、`test_xmnpu_convtranspose.py` 22/0、`test_xmnpu_pool.py` 13、`test_xmnpu_bcast.py` 16、`test_xmnpu_ops_kernels.py` 8/8、`test_xmnpu_tileir_loop.py` 15/15、`test_xmnpu_p2_tmaloop.py` 237）；修复 `tools/test_xmnpu_ops_kernels.py` 中 Round 34 后过期的 `mode="prod"` 拒绝用例与 docstring；workflow 仅根仓库，不进 SDK。
- 验证：干净归档（`git archive HEAD` 2039c6f + overlay 两工作树文件；无 artifacts/prepared/golden）**17/17 命令 rc=0**、PyYAML OK；free-beam 独立复核 PASS（17/17、ops_kernels 8/8 + 21 rejection diagnostics、tmaloop 237，无 g++/adb/device/NDK/未入库资产依赖；未使用 iceman）。主机回归 IR 35/35、lowering 248/248、passes 29/29、compile 32/32、guard 209/209、preflight 65/65、robustness 40/40、QA 26/26（`/tmp/round40_regress.log`，EXIT=0）；仅 CI/测试/文档，未触设备/ADB、无新 ELF/plan、未改编译器/guard/preflight 规则或 waiver。
- 同步：更新 `tools/test_xmnpu_ops_kernels.py`、`notes/xmnpu-p4-ci-passes-selfcontained.md`、toolchain（§94）、acceptance，新增 `notes/xmnpu-p4-ci-expand.md` 与本记录；终版 **247 tools / 282 notes.md**（notes/ 285 文件）、sdk/xmnpu **1,406 文件 / 296792827 B**。详见 `notes/xmnpu-p4-ci-expand.md`、`notes/xmnpu-p4-sdk-sync-20261225-ci-expand.md`。

## 2026-12-25 06:05 Round 39 P1 Softmax rank-4 NHWC 最后一轴主机 lowering 补同步

- 触发：Round 39（lead 实现；free-beam 只读复核）在 `_lower_softmax` 增加 rank-4 逻辑 NHWC `[N,H,W,C]`（物理 `[N,H,W,Cp]`）的最后一轴 `axis=3/-1` 支持：校验 ready 的 NHWC shape 与 C/Cp，复用 `xmnpu_ops.softmax_f16`（`rows=N*H*W, cols=C, cp=Cp`），输出保持 NHWC 逻辑布局并由既有 `unpack_output` 解包；空张量 `rows<=0`/`cols<=0` 以 `E_LOWERING` 拒绝，`rows>60000` 原行上限保留；NCHW `axis=1`、rank-2/rank-3 旧路径不变，NHWC 非末轴仍拒绝。仅改 lowering/测试/文档，未改 importer/passes/guard/preflight/内核/runner。
- 测试/复核：`tools/test_xmnpu_lowering.py` 243→**248/248**（+3 NHWC checks、+2 空张量 checks）；额外 24 组随机 NHWC 探针通过；free-beam 只读复核 PASS（复核时点 246/246；8 NHWC+3 NCHW+rank2/3 独立探针通过，max abs ≤0.00028800964；Low 空张量项已修；未使用 iceman）。
- 回归：IR 35/35、lowering 248/248、passes 29/29、compile 32/32、guard 209/209、preflight 65/65、robustness 40/40、QA 26/26（`/tmp/round39_regress2.log`，EXIT=0）；仅主机/离线，**未触设备/ADB、无新 ELF/plan、未改 guard/preflight 规则或 waiver**。
- 文档/同步：新增 `notes/xmnpu-p1-softmax-nhwc.md` 与同步记录 `notes/xmnpu-p1-sdk-sync-20261225-softmax-nhwc.md`；更新 toolchain §93/acceptance/README/sdk 文档；终版 247 tools / 280 notes.md（notes/ 283 文件）、sdk/xmnpu 1,404 文件 / 296777403 B。

## 2026-12-25 05:47 Round 38 P1 Pad 四维零填充扩展主机 lowering 补同步

- 触发：Round 38（lead 实现；free-beam 只读复核）完成 `_lower_pad` 的 rank-4 NCHW constant-0 四维 pads 扩展：支持 batch/channel/H/W；无 channel pad 走 per-N spatial 快路径，有 channel pad 按 `(n,h)` copy2d（`rows=W, copy=C, src_row=Cp, dst_row=Cp_out`，`N*H<=4096`）；空张量输入/输出以 `E_LOWERING` 明确拒绝；reflect 仍仅 spatial H/W；非零 constant/edge/负 pads/rank!=4 继续拒绝。仅改 lowering/测试/文档，未改 importer/passes/guard/preflight/内核/runner。
- 测试/复核：`tools/test_xmnpu_lowering.py` 232→**239/239**→**243/243**（+11 checks）；free-beam 只读复核 PASS（复核时点 239/239、独立探针 5 代表+30 随机均通过，max abs ≤0.00065135956；Medium 空维度/上限边界已修；未使用 iceman）。
- 回归：IR 35/35、lowering 243/243、passes 29/29、compile 32/32、guard 209/209、preflight 65/65、robustness 40/40、QA 26/26（`/tmp/round38_regress2.log`，EXIT=0）；仅主机/离线，**未触设备/ADB、无新 ELF/plan、未改 guard/preflight 规则或 waiver**。
- 文档/同步：新增 `notes/xmnpu-p1-pad-general.md` 与同步记录 `notes/xmnpu-p1-sdk-sync-20261225-pad-general.md`；更新 toolchain §92/acceptance/README/sdk 文档；终版 247 tools / 278 notes.md（notes/ 281 文件）、sdk/xmnpu 1,402 文件 / 296752556 B。

## 2026-12-25 05:28 Round 37 P1 Transpose 通道轴保持布局扩展主机 lowering 补同步

- 触发：Round 37（lead 实现；free-beam 只读复核）扩展 `_lower_transpose` 的通道轴保持布局族：rank-4 NHWC→NCHW `p[1]==3`、NCHW→NHWC `p[3]==1`、NHWC→NHWC `p[3]==3` 与 rank-3 NLC `p[2]==2`；复用 `xmnpu_layout_ops.transpose` + dry-run，NCHW `p[1]==1` 统一 helper，expand_ir/材化 `SystemExit` 转 E_LOWERING；修复 `unpack_output` 的 NHWC 4D 解包 bug；其它置换/通道轴被置换仍拒绝。未改 importer/passes/guard/preflight/内核/runner。
- 测试/复核：`tools/test_xmnpu_lowering.py` 218→**231/231**→**232/232**；free-beam 只读复核 PASS（231/231、独立探针 24 置换/13 支持路径 max abs ≤ 8.13e-4，Low/Medium 已修；未使用 iceman）。
- 回归：IR 35/35、lowering 232/232、passes 29/29、compile 32/32、guard 209/209、preflight 65/65、robustness 40/40、QA 26/26（`/tmp/round37_regress2.log`）；仅主机/离线，**未触设备/ADB、无新 ELF/plan、未改 guard/preflight 规则或 waiver**。
- 文档：新增 `notes/xmnpu-p1-transpose-channel-last.md`、同步记录 `notes/xmnpu-p1-sdk-sync-20261225-transpose-channel-last.md`；更新 toolchain §91/acceptance/README；终版 247 tools / 276 notes.md（notes/ 279 文件）、sdk/xmnpu 1,400 文件 / 296724553 B。

## 2026-12-25 04:56 Round 36 P1 Slice 非通道轴正步长主机 lowering 补同步


- 触发：Round 36（lead 实现；free-beam 只读复核）在 `tools/xmnpu_lowering.py::_lower_slice` 增加单轴正步长（`step>1`）支持：rank-4 NCHW 的 N/H/W、rank-3 NLC 的 N/L、rank-2 NC 的 N；通道轴 step 须为 1，负步长/多轴/NHWC/空结果/shape 不符仍拒绝；新增长度 `ceil((end-start)/step)` 与输出 shape 校验；复核后新增 `_MAX_STRIDED_SLICE_COPIES=4096` 与六个 strided 分支的显式 copy2d 调用数 fail-closed 上限；未改 importer/passes/guard/preflight/内核/runner。
- 测试/复核：`tools/test_xmnpu_lowering.py` 196→**212/212**（核心新增 16 checks）→**218/218**（复核后 6 个上限拒绝用例）；随机 f16 差分 32/32 位级一致；free-beam 只读复核 PASS（复核时点 212/212、独立探针 51/51，无阻断 bug）；未使用 iceman。
- 回归：IR 35/35、lowering 218/218、passes 29/29、compile 32/32、guard 209/209、preflight 65/65、robustness 40/40、QA 26/26（`/tmp/round36_regress2.log`）；仅主机/离线，**未触设备/ADB、无新 ELF/plan、未改 guard/preflight 规则或 waiver**。
- 文档：新增 `notes/xmnpu-p1-slice-steps.md`、同步记录 `notes/xmnpu-p1-sdk-sync-20261225-slice-steps.md`；更新 toolchain §90/acceptance/README；终版 247 tools / 274 notes.md（notes/ 277 文件）、sdk/xmnpu 1,398 文件 / 296689099 B。

## 2026-12-25 04:31 Round 35 P1 Reduce batch/rank-2 轴延伸主机 lowering 补同步

- 触发：Round 35（lead 实现；free-beam 只读复核）在 `_lower_reduce` 增加 rank-4 NCHW batch 轴组合 `{0}/{0,2}/{0,2,3}` keepdims=1、rank-3 NLC `{0}` keepdims 0/1 与 `{0,1}` keepdims=1、rank-2 NC `{0}` keepdims=1 的 ReduceMean/Sum/Max/Min/Prod；复用 `xmnpu_ops.reduce`（outer=1，D=N/N*H/N*H*W/N*L，inner=H*W*Cp/W*Cp/Cp/L*Cp/Cp）；既有 rank-4 空间轴、rank-3 轴 1、空 axes noop 语义保持；未改 parser/importer/passes/guard/preflight/内核/runner。
- 测试/复核：`tools/test_xmnpu_lowering.py` 179→**196/196**（新增 17 check：rank-4/rank-3/rank-2 正例与负例）；free-beam 只读复核 PASS（196/196、独立探针 62/62）；按用户指示未使用 iceman。
- 回归：IR 35/35、lowering 196/196、passes 29/29、compile 32/32、guard 209/209、preflight 65/65、robustness 40/40、QA 26/26（`/tmp/round35_regress.log`，仅主机/离线）。**未触设备/ADB、无新 ELF/plan、未改 guard/preflight 规则或 waiver**。
- 文档：新增 `notes/xmnpu-p1-reduce-batch.md`、同步记录 `notes/xmnpu-p1-sdk-sync-20261225-reduce-batch.md`；更新 toolchain §89/acceptance/README；终版 247 tools / 272 notes.md（notes/ 275 文件）、sdk/xmnpu 1,396 文件 / 296656648 B。

## 2026-12-25 04:07 Round 34 P1 Reduce rank-3 NLC 轴 1 主机 lowering 补同步

- 触发：Round 34（lead 实现；free-beam 只读复核）在 `_lower_reduce` 增加 rank-3 NLC `(N,L,C)` 的 `ReduceMean/Sum/Max/Min/Prod` 轴 1（含 -2）支持，keepdims=0/1；复用 `xmnpu_ops.reduce(outer=N,D=L,inner=Cp)`，keep=1 ready `(N,1,C)` rank-3，keep=0 ready `(N,C)` rank-2 NC；空 axes 非 noop 全轴集合修正为 `range(rank)`；rank-4 既有支持集不变，rank-3 其它 axes/全轴/rank-2/NHWC 仍拒绝；未改 parser/importer/passes/guard/preflight/内核/runner。
- 测试：`tools/test_xmnpu_lowering.py` 172→**179/179**（新增 7 check：ReduceSum axes[1] keep=1、ReduceMean axes[-2] keep=0、空 axes noop identity、空 axes 非 noop E_LOWERING、rank-3 axis0 E_LOWERING；C=5、N=2）。
- 复核：free-beam 只读复核完成（179/179、独立探针 22/22、PASS 无阻断 bug；报告不入库）；按用户指示未使用 iceman。主机回归 IR 35/35、lowering 179/179、passes 29/29、compile 32/32、guard 209/209、preflight 65/65、robustness 40/40、QA 26/26；日志 `/tmp/round34_regress.log`。仅主机/离线，未触设备/ADB、无新 ELF/plan、未改 guard/preflight 规则或 waiver。
- 文档/同步：新增 `notes/xmnpu-p1-reduce-nlc.md` 与同步记录 `notes/xmnpu-p1-sdk-sync-20261225-reduce-nlc.md`；更新 toolchain §88、acceptance、README；终版 **247 tools / 270 notes.md**（notes/ 273 文件），sdk/xmnpu **1,394 文件 / 296627478 B**。

## 2026-12-25 03:48 Round 33 P1 layout 全轴 Concat/Split 与 Slice H/W 主机 lowering 补同步

- 触发：Round 33（lead 实现；free-beam 只读复核）补齐 P1 布局类：修复 `_lower_slice` 的 W 切片 copy2d 宽度（`copy=length*Cp`，原漏乘 Cp）；`_lower_concat` 支持 rank-4 N/H/W/C 全 4 轴、rank-3 N/L/C 全 3 轴；`_lower_split` 支持 rank-4 全 4 轴、rank-3 全 3 轴、rank-2 双轴；`_lower_split` rank-4/rank-3 逻辑与 `LOWERING_OPS` 策略字符串同步更新。复核后加固：零尺寸输入/输出拒绝、Slice/Concat axis 越界 `E_ATTR_VALUE`、`_ensure_ready` 支持 const_alias 物化、`_finish` 对 `Cp > MAX_DIM` fail-closed（`Cp=65536` 不再静默产生非法布局）。
- 测试：`tools/test_xmnpu_lowering.py` 151→**172/172**（新增 19 check：Slice N/H/W、Concat N/H/W 全轴、Split N/H/W、rank3 Concat N / Split N、rank2 Split N；复核新增 2 check：零尺寸 Concat E_SHAPE_INFER、const_alias Reshape→Slice 成功；Concat H/W 改 N=2 覆盖多 batch）。
- 回归：IR 35/35、lowering 172/172、passes 29/29、compile 32/32、guard 209/209、preflight 65/65、robustness 40/40、QA 26/26；日志 `/tmp/round33_regress2.log`。仅主机/离线，未触设备/ADB、无新 ELF/plan、未改 guard/preflight 规则或 waiver。
- 复核：free-beam 只读复核（task `p1-layout-axes-review`）复核时点 lowering 170/170、随机差分 130 组 0 失败；Medium #1（零尺寸触发下游 copy2d SystemExit）、#3（const_alias 视图物化失败）已修；Medium #2（conv_affine 对非 4D NHWC 输入静默忽略）按 fail-closed 原则保留为限制；按用户指示未使用 iceman。
- 文档：新增任务笔记 `notes/xmnpu-p1-layout-axes.md` 与同步记录 `notes/xmnpu-p1-sdk-sync-20261225-layout-axes.md`；更新 toolchain §87、acceptance、README。
- 计数：终版 247 tools / 268 notes.md（notes/ 271 文件），sdk/xmnpu 1,392 文件 / 296603181 B。

## 2026-12-25 03:18 Round 32 P1 Cast 浮点 f16↔f32 主机 lowering 补同步

- 触发：Round 32（lead 实现；free-beam 只读复核）补齐 P1 Cast 浮点别名支持（仅主机/离线，无新 ELF/plan、未触设备/ADB、未改 guard/preflight 规则或 waiver）。
- 工具：`tools/xmnpu_lowering.py` 的 `LOWERING_OPS` 与 `lower()` 增加 Cast 分支：源/目标均为 f16/f32、无 `saturate`、shape 不变时别名（保留 view/ready 与 `nhwc`）；其他 dtype/属性/shape 以 `E_LOWERING` 拒绝。`tools/test_xmnpu_lowering.py` 148→**151/151**（3 项），`tools/test_xmnpu_compile.py` 30→**32/32**（2 项）。
- 回归：IR 35/35、lowering 151/151、passes 29/29、compile 32/32、guard 209/209、preflight 65/65、robustness 40/40、QA 26/26；日志 `/tmp/round32_regress.log`。
- 复核：free-beam 只读复核（task `p1-cast-review`）独立跑 lowering 151/151、compile 32/32、QA 26/26；无阻断性 bug；Low 级补测建议留后续；按用户指示未使用 iceman。
- 文档：新增任务笔记 `notes/xmnpu-p1-cast-float.md` 与同步记录 `notes/xmnpu-p1-sdk-sync-20261225-cast-float.md`；更新 toolchain §86、acceptance、README。
- 计数：终版 247 tools / 266 notes.md（notes/ 269 文件），sdk/xmnpu 1,390 文件 / 296558188 B。

## 2026-12-25 02:45 Round 31 P4 CI passes 自包含子集接入 host-local 补同步

- 触发：Round 31（lead）补齐 P4 CI 主机回归；`tools/test_xmnpu_passes.py` 新增 `--self-contained` 与 6 项模型依赖排除（过滤位于 `--list`/`--only` 前），全量仍 29/29、自包含 23/23；`.github/workflows/xmnpu-local-ci.yml` 的 host-local 自包含步骤加入该子集，9→**10 项**（workflow 仅根仓库，不同步）。
- 验证：`PASS 23/23` 0.02 s、全量 `29/29` 23.85 s；HEAD `69ccece` 干净归档覆盖两修改文件后 10 条命令全部 rc=0（robustness 40/40、conv_guard 11/11、e2e_registry 3/3、IR 35/35、passes 23/23、ONNX conv 9/9、gather 12/12、gather_k64 13/13、slice 8/8、groupconv 8/8；日志 `/tmp/xmnpu_clean_ci_passes.log`）。仅 CI/文档，未触设备/ADB、无新 ELF/plan、未改 guard/preflight 规则或 waiver。
- 文档：新增任务笔记 `notes/xmnpu-p4-ci-passes-selfcontained.md` 与同步记录 `notes/xmnpu-p4-sdk-sync-20261225-ci-passes.md`；更新 `toolchain-status.md` §85、`v1-acceptance.md`（CI 自包含 10 项、passes 29/29）与 README。终版 247 tools / 264 notes.md（notes/ 267 文件），sdk/xmnpu 1,388 文件 / 296532307 B。

## 2026-12-25 02:25 Round 30 P1 Transpose 通道轴保持 rank-4 置换主机 lowering 补同步

- 触发：Round 30（lead 实现；free-beam 只读复核）完成 `_lower_transpose` 的 rank-4 非 NHWC 通用置换支持（`perm[1]==1`，6 个置换，复用 `xmnpu_layout_ops.transpose`），并加入 dry-run `LO.expand_ir` 预检，把布局展开的 `SystemExit` 转 `E_LOWERING`。
- 工具：`tools/xmnpu_lowering.py`、`tools/test_xmnpu_lowering.py`（138→**148/148**）；新增 C=5 非 16 倍数正例与 LO 缺失/展开上限负例；旧负例改 `[0,2,1,3]`。
- 复核：free-beam 144/144 时点通过，6 个 `p[1]==1` 置换与 C=5（误差 0.000854）正确，2 个 Medium 已修；未发现 q 映射/基础输出 bug。按用户指示未使用 iceman。
- 回归：IR 35/35、lowering 148/148、passes 29/29、compile 30/30、guard 209/209、preflight 65/65、robustness 40/40、QA 26/26；仅主机/离线，未触设备/ADB、无新 ELF/plan、未改 guard/preflight 规则或 waiver。
- 文档：新增 `notes/xmnpu-p1-transpose-chfixed.md` 与同步记录 `notes/xmnpu-p1-sdk-sync-20261225-transpose-chfixed.md`；更新 toolchain §84、acceptance、README。终版 247 tools / 262 notes.md（notes/ 265 文件），sdk/xmnpu 1,386 文件 / 296516487 B。

## 2026-12-25 01:43 Round 29 P3 simplify 相邻 Transpose 任意置换复合补同步

- 触发：Round 29（lead）完成 opt-in `simplify` 的相邻 Transpose 复合（保留逆置换
  对消；新增 `transpose(transpose_compose)`；内层输出非图输出/图输入且无其它消费者
  保护；metadata 异常保守跳过）。`tools/test_xmnpu_passes.py` 28→29，定向 simplify
  5/5、全量 29/29（25.05 s）；主机回归 IR 35/35、lowering 138/138、compile 30/30、
  guard 209/209、preflight 65/65、robustness 40/40、QA 26/26（36.4 s）；另做 rank 3/4
  全置换对 612 组穷举验证（逆置换对消/非逆复合、输出 bytes 一致、
  `verify_shapes`/`graph.verify` 通过）。
- **按用户 2026-12-25 指示未使用 iceman 模型复核；未触设备/ADB、无新 ELF/plan、
  无 guard/preflight 规则或 waiver 变更、未真机验证。**
- 同步：更新 2 tools（`xmnpu_passes.py`、`test_xmnpu_passes.py`）与 3 篇 notes
  （新增 `xmnpu-p3-simplify-compose.md`、更新 toolchain §83、acceptance 01:43）；
  新增本文同步记录；SDK 文档同步更新。root/SDK 自动同步范围逐文件 SHA-256 一致；
  终版 **247 tools / 260 notes.md**（notes/ 263 文件），sdk/xmnpu **1,384 文件 /
  296486309 B**（约 296.5 MB，含既有 ignored artifacts/out 口径）。
- 限制：仅主机图优化；负轴 perm 仍按 ONNX 非法跳过；合并后的 perm 仍受后端 lowering
  支持范围限制；AB2b/loop8/S1f/S1e 等冻结状态与 Gate M2/M3 未达不变。详见
  `notes/xmnpu-p3-simplify-compose.md`、toolchain §83 与
  `notes/xmnpu-p3-sdk-sync-20261225-simplify-compose.md`。

## 2026-12-25 01:20 Round 28 P1 Max/Min 变参（n>=2）主机支持 + 免费模型评估补同步

- 触发：Round 28（lead 实现；free-iceman/free-beam 只读复核）完成 P1 `Max/Min` 变参
  n>=2 **主机/离线**支持：ONNX 前端新增 `_variadic_minmax_ctx`（全输入 dtype 一致、
  逐级广播、全常量按输入顺序折叠、n<2 仍 E_GRAPH）；lowering 左折叠为二元 tile 链
  （legacy/TileIR，2 输入行为不变）；`verify_shapes` 校验全输入；P3 二元常量 folder
  跳过 n 元输入，避免只算前两个输入丢输入；新增 IR/lowering/passes 测试。
- **未触设备/ADB、无新 ELF/plan、无 guard/preflight 规则或 waiver 变更、未真机验证。**
  合并后主仓主机回归：IR 35/35、lowering 138/138、passes 28/28（24.34s）、
  compile 30/30、guard 209/209、preflight 65/65、robustness 40/40、QA 26/26（34.6s）。
- 同步：更新 6 tools（`xmnpu_onnx_importer.py`、`xmnpu_lowering.py`、`xmnpu_passes.py`、
  `test_xmnpu_ir.py`、`test_xmnpu_lowering.py`、`test_xmnpu_passes.py`）与 2 篇既有
  notes（toolchain §82、acceptance 01:20）；新增 2 篇 notes
  （`xmnpu-p1-variadic.md`、`xmnpu-free-model-eval-20261225.md`）与本文同步记录；
  SDK 文档同步更新。root/SDK 自动同步范围逐文件 SHA-256 一致；终版
  **247 tools / 258 notes.md**（notes/ 261 文件），sdk/xmnpu **1,382 文件 /
  296459929 B**（约 296.4 MB，含既有 ignored artifacts/out 口径）。
- 限制：变参仅主机、未真机；非常量跨形广播受既有 lowering 限制；P3 不做 n 元常量
  折叠；simplify 幂等仍二元；AB2b/loop8/S1f/S1e 等冻结状态与 Gate M2/M3 未达不变。
  详见 `notes/xmnpu-p1-variadic.md`、`notes/xmnpu-free-model-eval-20261225.md`、
  toolchain §82 与 `notes/xmnpu-p1-sdk-sync-20261225-variadic.md`。

## 2026-12-24 18:59 Round 27 P1 逐点 Max/Min/Neg/Abs 主机 lowering + P3 simplify 逆 Transpose/幂等补同步

- 触发：Round 27（lead；kc-guard3/kc-model 独立复核）完成两项**仅主机**增量：
  （1）P1 `tools/xmnpu_lowering.py` 扩展逐点 `Max/Min/Neg/Abs`（复用 stock
  `tile_max_f16`/`tile_min_f16`/`tile_mul_f16`/`tile_abs_f16`）并扩 rank-3 `pack_input`/`unpack_output`；
  `tools/test_xmnpu_lowering.py` **135/135**（122→135）；kc-guard3 独立复核 PASS
  （F1 ±0 tie-break、F2 Neg padding、F3 测试覆盖为已知边界）。
  （2）P3 `tools/xmnpu_passes.py` simplify 新增逆 Transpose 对消、`Max(x,x)`/`Min(x,x)` 幂等、
  `Abs(Abs(x))` 幂等；kc-model 初审发现多输出 `Abs` 错连 MEDIUM，修复为
  `if len(p.outputs) != 1 or p.outputs[0] != nd.inputs[0]: continue` 并增加 `absmulti` 负例，
  delta 复核 PASS；`tools/test_xmnpu_passes.py` **27/27**（25.05s）。
- **未触设备/ADB、无新 ELF/plan、无 guard/preflight 规则或 waiver 变更、无真机结论。**
  主机回归：lowering 135/135、passes 27/27、IR 34/34、compile 30/30、guard 209/209、
  preflight 65/65、robustness 40/40、QA 26/26（34.8s）。
- 同步：更新 4 tools（`xmnpu_lowering.py`、`test_xmnpu_lowering.py`、`xmnpu_passes.py`、
  `test_xmnpu_passes.py`）与 3 篇既有 notes（lowering、toolchain §81、acceptance 18:59）；
  新增 4 篇 notes（`xmnpu-p1-elementwise-ext.md`、`xmnpu-p1-elementwise-review.md`、
  `xmnpu-p3-simplify-ext.md`、`xmnpu-p3-simplify-review.md`）与本同步记录；root/SDK 逐文件
  SHA-256 一致；终版 **247 tools / 255 notes.md**（notes/ 258 文件），
  全 SDK **1,379 文件 / 296,422,108 B**（约 296.4 MB）。
- 边界：两项均未真机；既有 ReduceMean/ReduceProd/CT16/Gather K>64/E1 单窗与冻结边界、
  AB2b blocker、loop8/TMA、S1f/S1e 与 Gate M2/M3 未达不变。详见
  `notes/xmnpu-p3-sdk-sync-20261224-elem-simplify.md`。

## 2026-12-24 18:05 P4 CI 自包含主机回归扩展补同步（历史）

- 触发：Round 26（lead）仅修改 `.github/workflows/xmnpu-local-ci.yml` 的 host-local
  “Self-contained compiler regressions” 步骤，自包含主机回归 3→**9 项**：
  新增 IR 34/34、ONNX conv 9/9、gather 12/12、gather_k64 13/13 + 诊断、
  slice 8/8、groupconv 8/8（加既有 robustness 40/40、conv_guard 11/11、e2e registry 3/3）；
  均不依赖 artifacts/、18 模型 baseline、prepared golden 或网络。
- 验证：`git archive e16c61f` 的无 artifacts/prepared/golden 干净树逐项运行 9 项全部 rc=0
  （约 55 s），PyYAML `safe_load` 通过；**未在 GitHub 远端触发**；workflow 仅根仓库，
  不同步到 SDK；未触设备/ADB，未改工具/内核/ELF/plan/guard/preflight 规则或 waiver。
- 同步：更新 3 篇 notes（`xmnpu-p4-noncnn.md` §8、`xmnpu-toolchain-status.md` §80、
  `xmnpu-v1-acceptance.md` 18:05 口径），新增本同步记录（本文）；更新 README/CHANGELOG/SDK 文档；
  root/SDK SHA-256 一致；终版 **247 tools / 250 notes.md**（notes/ 253 文件），
  全 SDK **1,374 文件 / 296,338,253 B**。
- 边界：`test_xmnpu_lowering.py` 需要未入库 MNIST golden，未纳入自包含步骤；未验证 GitHub
  Actions 远端或 self-hosted runner/device-smoke；既有真机冻结边界不变。

## 2026-12-24 17:55 P1 Softmax rank-4 通道轴主机 lowering 补同步

- 触发：Round 25（lead；kc-ir Team task-28/29 只读独立复核 PASS；唯一 MEDIUM NHWC-flag 问题修复后 delta PASS）：
  rank-4 NCHW `Softmax(axis=1/-3)` 主机 lowering；物理 NLC `[N,H,W,Cp]`、`rows=N*H*W`、`cols=C`、
  `cp=align16(C)`，复用既有 `xmnpu_ops.softmax_f16`（f32 max/exp/sum，f16 输出）；输出 ready 带逻辑 shape、
  NCHW 输出、无 `nhwc`；非通道轴（H/W，含默认 axis=-1）、NHWC-flag 输入视图、其他秩与 rows>60000 报 `E_LOWERING`。
  **仅主机/离线，未触设备、无新 ELF/plan、未改 guard/preflight 规则或 waiver。**
- 工具：更新 `tools/xmnpu_lowering.py`、`tools/test_xmnpu_lowering.py`（117→**122/122**，新增 5 checks）。
- 复核：kc-ir task-28 主功能 PASS（独立 probe 17/17）；发现 MEDIUM（`[1,8,8,8]` + dead
  `Transpose(perm=[0,3,1,2])` 被当 NCHW 静默按 C 归一化，max_abs 0.26595）；lead 在
  `_operand_ready_same` 后加 `if r.get("nhwc"): raise _err("E_LOWERING", ...)` 并加负例，
  task-29 delta PASS（原反例报 `E_LOWERING`；NCHW `[2,7,3,4]` max_abs 2.91e-4）。
  复核报告 `notes/xmnpu-softmax-rank4-review.md` sha256 `ecf4a392…`（181 行）。
- 回归（主机）：lowering **122/122**、IR 34/34、compile 30/30、guard 209/209、preflight 65/65、
  robustness 40/40、QA 26/26（35.7 s）；未触设备/ADB。
- 同步：更新 2 工具 + 3 篇 notes（`xmnpu-lowering.md` §18、`xmnpu-toolchain-status.md` §79、
  `xmnpu-v1-acceptance.md` 17:50 口径），新增 2 篇 notes（`xmnpu-p1-softmax-rank4.md`、
  `xmnpu-softmax-rank4-review.md` + 本同步记录）；更新 README/CHANGELOG/SDK 文档；root/SDK SHA-256 一致；
  终版 **247 tools / 249 notes.md**（notes/ 252 文件），全 SDK **1,373 文件 / 296,328,113 B**
  （旧 296,289,521 B）。
- 边界：仅主机 Softmax rank-4 通道轴；其他 axes/rank、NHWC 逻辑视图、f32/i8/fp8、性能与
  Gate M2/M3 未达；既有 ReduceMean 15:14/ReduceProd 17:09 各仅冻结 case、CT16、Gather K>64、
  E1 纯 VMEM、AB2b B box8 blocker、loop8/TMA 计数循环冻结、S1f 冻结、S1e NOT RUN 不变。
- 详见 `notes/xmnpu-p1-sdk-sync-20261224-softmax-r4.md`、`notes/xmnpu-p1-softmax-rank4.md`。

## 2026-12-24 17:15 P1 ReduceProd 唯一真机单窗补同步

- 触发：Round 24（lead；kc-guard3 Team task-27 只读独立复核 **PASS**、7 项 LOW 非阻断）：
  `ReduceProd(x[1,2,3,5] f32, axes=[2,3], keepdims=1) → y[1,2,1,1]` 编译 f16；冻结
  plan 6,310 B（17 nodes/22 edges/20 buffers）；3 个既有 stock ELF；guard strict
  `errors=0/warnings=0/infos=0 waived=88`、preflight `targets=1 (plans=1 elfs=3) waived=88`；
  **无新 ELF、无 guard 规则/豁免变更、无设备重试/变体**。
- 工具：新增 `tools/xmnpu_p1_reduce_prod_device.py`（933 行，sha256 `c63014fd…`）与
  `tools/test_xmnpu_p1_reduce_prod_device.py`（617 行，host **35/35**，仅 mock）。
- **唯一真机单窗 PASS**（evidence `artifacts/xmnpu/p1_reduce_static/evidence_reduce_prod_20261224_170940/`；
  attempts=1、retry=false、variant_switch=false；out 4,096 B 前 32 B 逻辑输出 finite
  `max_abs=9.956955909729004e-05`，atol/rtol 0.02；runner rc=0（0.114 s）；boot_id
  `26dedf3e…` 未变、root 保持、uptime 单调、cleanup ok、无 FROZEN）；远端 runner 实测
  sha256 `ae37d85a…`（171,072 B，已审版本）。
- 回归（主机）：lowering 117/117、IR 34/34、compile 30/30、guard 209/209、preflight 65/65、
  robustness 40/40、QA 26/26（35.4 s）。
- 同步：新增 2 工具、更新 3 篇 notes（`xmnpu-p1-reduce.md` §6、
  `xmnpu-toolchain-status.md` §78、`xmnpu-v1-acceptance.md` 17:10 口径）、新增 3 篇 notes
  （`xmnpu-p1-reduce-prod-device.md`、`xmnpu-guard-review-reduceprod-device.md`、本同步记录）；
  更新 README/CHANGELOG/SDK 文档；root/SDK SHA-256 一致；终版 **247 tools / 246 notes.md**
  （notes/ 249 文件），全 SDK **1,370 文件 / 296,289,521 B**。
- 边界：仅此冻结 rank-4 NCHW f16 axes `{2,3}` keepdims=1 case；其他 axes/单轴/keepdims=0/
  dtype/性能/其他 shape 未真机。既有 AB2b B box8 blocker、loop8/TMA 计数循环冻结、S1f 冻结、
  S1e NOT RUN、E1 纯 VMEM 边界、CT16 与 ReduceMean 各仅其冻结 case 均不变。
- 详见 `notes/xmnpu-p1-sdk-sync-20261224-reduceprod-device.md`、`notes/xmnpu-p1-reduce-prod-device.md`。

## 2026-12-24 16:43 P4 健壮性 F1 收尾补同步

- 触发：Round 23 F1（lead；kc-guard3 Team task-26 只读独立复核 PASS）：`--out` 的
  `<out_dir>/compile_report.json` 与自动分段 `<out_dir>/segmentation.json` 写失败由
  best-effort 改 `E_REPORT`（`--json` 错误 JSON 到 stdout，非 JSON 到 stderr）；
  `test_xmnpu_robustness.py` 39→40（新增 `compile_report_path_is_directory`），
  `test_xmnpu_compile.py` 29→30（新增 API `segmentation_summary_dir`）。**仅主机/离线，
  无新 ELF/plan、未改 guard/preflight 规则/waiver、未触设备。**
- 测试（16:39–16:41）：robustness **40/40**、compile **30/30**、IR 34/34、lowering 117/117、
  guard 209/209、preflight 65/65、QA 26/26（37.3 s）；`models/reports/p4_robustness.json`
  更新为 40/40（fuzz 15/15）。
- 独立复核：PASS、无阻断（`notes/xmnpu-guard-review-p4-robustness-f1.md`，112 行，
  sha256 `0cc25e13…`）；备注：编译失败路径 `--report` 仍 best-effort、部分 out_dir 残留。
- 同步：更新 3 tools（`xmnpu_compile.py`、`test_xmnpu_robustness.py`、`test_xmnpu_compile.py`）
  + 4 notes（`xmnpu-p4-robustness.md`、`xmnpu-compile-cli.md`、`xmnpu-toolchain-status.md`、
  `xmnpu-v1-acceptance.md`），新增 review 笔记与本同步记录；root/SDK SHA-256 一致；
  终版 **247 tools / 243 notes.md**（notes/ 246 文件），全 SDK **1,365 文件 /
  296,184,927 B**。详见 `notes/xmnpu-p4-sdk-sync-20261224-robustness-f1.md`。

## 2026-12-24 16:20 P4 健壮性诊断补同步

- 触发：`tree-65740fd06fa97ecf`（Round 22；lead 实现；kc-guard3 Team task-25 只读独立复核 PASS）：
  `--report`/`--segment-report` 写 OSError 改 `E_REPORT`（`--json` 错误 JSON 到 stdout；非 JSON
  stderr），错误/诊断 JSON 的 `node/op/hint` 改为仅非 None 时输出（去掉 null 可选键）；
  `test_xmnpu_robustness.py` 23→39 例（24 定向 + 15 固定种子 `0x584D4E5055` ONNX 变异 fuzz；
  新增 `--segment-report` 目录用例），`test_xmnpu_compile.py` 28→29（API `segment_report`
  目录断言 typed `E_REPORT`）。**仅主机/离线，无新 ELF/plan、未改 guard/preflight 规则/waiver、
  未触设备。**
- 测试（16:07–16:15）：robustness **39/39 PASS**（~24 s；fuzz 15/15，13 `E_MODEL_PARSE`/
  1 `E_SSA`/1 `E_UNSUPPORTED_OP`，全 rc=2，无 traceback/无 null 可选键）；compile **29/29**；
  IR **34/34**（5.77 s）；guard **209/209**；preflight **65/65**；QA **26/26**（36.4 s）；
  `models/reports/p4_robustness.json` 更新为 39/39。
- 复核：`notes/xmnpu-guard-review-p4-robustness-r22.md`（150 行，sha256
  `6c56e7c1787c28aea0052d9a8ae9aa51b5faae1b9e12d380912198155b34999a`）PASS；Low 发现
  F1 out_dir report/segmentation 写失败仍 `except OSError: pass`（best-effort，非本轮引入）、
  F2 可选键省略的 schema 收敛、F3 旧笔记用词已同步、F4 fuzz 未覆盖 rc=0 与 plan/ELF 变异。
- 同步：更新 4 tools（`xmnpu_compile.py`、`xmnpu_ir.py`、`test_xmnpu_robustness.py`、
  `test_xmnpu_compile.py`）与 5 notes（`xmnpu-p4-robustness.md`、`xmnpu-ir-v2.md`、
  `xmnpu-v1-acceptance.md`、`xmnpu-toolchain-status.md`、`xmnpu-compile-cli.md`），
  新增 1 篇复核笔记与本同步记录；root/SDK SHA-256 一致；终版 **247 tools / 241 notes.md**
  （notes/ 244 文件），全 SDK **1,363 文件 / 296,163,129 B**（约 296.2 MB）。
- 边界：不改变任何既有设备结论（ReduceMean 唯一 case、CT16、Gather K>64 单窗、E1 纯 VMEM、
  AB2b blocker、loop8/TMA 计数循环冻结）；不替代运行期故障注入或随机 plan/ELF 变异。

## 2026-12-24 15:40 P1 ReduceProd 主机 lowering 补同步

- 触发：`tree-26132a99ff3de43e`（Round 21；lead 实现；kc-ir Team task-24 只读独立复核 PASS）：
  P1 Reduce 扩展新增 `ReduceProd` 主机 lowering（`tools/xmnpu_lowering.py` 注册/`_lower_reduce`
  mode map/dispatch/hint；`tools/xmnpu_ops.py` `reduce_f16` 增加 `mode=prod`，sum/mean/prod
  统一 f32 累加、prod 用 `tile_mul_f32` 配对树无 `1/D`，max/min 仍 f16）。
- 支持边界与既有 Reduce 一致：rank-4 NCHW f16 空间 `{2,3}` keepdims 0/1、单轴 `{2}`/`{3}`
  keepdims=1、空 axes+noop 恒等；其他 axes/全轴/单轴 keepdims=0/NHWC 仍清晰拒绝。**仅主机
  lowering/interpret，未真机；未新增 ELF/guard 规则/waiver。**
- 测试（15:40）：`xmnpu_ops.py --selftest` OK；`test_xmnpu_lowering.py` **117/117**（114→117）；
  IR 34/34；compile 28/28；guard 209/209；preflight 65/65；QA 26/26（34.3 s）。独立复核
  `notes/xmnpu-guard-review-reduceprod.md`（PASS，无 HIGH/MEDIUM，11/11 边界探针）。
- 同步：更新 3 tools（`xmnpu_lowering.py`、`xmnpu_ops.py`、`test_xmnpu_lowering.py`）与
  3 notes（`xmnpu-p1-reduce.md`、`xmnpu-toolchain-status.md` §75、`xmnpu-v1-acceptance.md`
  15:40），新增本复核笔记与本同步记录；终版 **247 tools / 239 notes.md**（notes/ 242 文件），
  全 SDK **1,361 文件 / 296,131,774 B**（约 296.1 MB）。
- 边界：ReduceProd 及 Reduce 其余 axes/模式未真机；既有 ReduceMean 15:14 唯一单窗（仅此 case）、
  AB2b B box8 blocker、loop8/TMA 计数循环冻结、S1f 冻结、S1e NOT RUN、E1 仅纯 VMEM
  count∈{0,1,2}、CT16 单 case 边界不变。

## 2026-12-24 15:20 P1 ReduceMean 空间 axes 唯一真机单窗 PASS 补同步

- 触发：`tree-07d640e0c828e652` 的 ReduceMean 单窗收尾（lead；kc-guard3 Team task-23 只读独立复核）；
  仅验证 f16 rank-4 NCHW `ReduceMean(x[1,3,6,6] f32, axes=[2,3], keepdims=1)→y[1,3,1,1]` 单 case。
- 新增 2 工具：`tools/xmnpu_p1_reduce_device.py`（42046 B，sha256 `dee2e86d…`，runner）与
  `tools/test_xmnpu_p1_reduce_device.py`（28255 B，sha256 `0ed4cb48…`，host 35/35 mock/FakeADB）；
  新增 `notes/xmnpu-p1-reduce-device.md`（6693 B，sha256 `df6af681…`）与同步记录；更新
  `notes/xmnpu-p1-reduce.md`、`notes/xmnpu-toolchain-status.md` §74、`notes/xmnpu-v1-acceptance.md` 15:20。
- 唯一真机单窗 PASS：evidence `artifacts/xmnpu/p1_reduce_static/evidence_reduce_20261224_151450/`；
  attempts=1、retry=false、variant=false；runner/adb rc=0，0.118 s；plan 20 nodes/25 edges/29 bufs
  （7077 B，sha `be9142d3…`），4 个既有 stock ELF；`out_v_y.bin` 4096 B sha `a3d17817…`，前 32 B
  逻辑输出 NCHW (1,3,1,1) finite、max_abs=1.0173767805099487e-5、allclose(0.02)=True；health
  boot_id `26dedf3e…` 未变、cleanup ok、无 FROZEN。
- 前置：PINNED 10/10；guard strict `PASS errors=0 warnings=0 infos=0 waived=88`（16 CTRL_UNVERIFIED +
  72 SYNC_UNVERIFIED，均既有 stock baseline）；preflight `targets=1 plans=1 elfs=4 unwaived=0 waived=88`；
  无新 ELF/guard 规则/waiver。独立复核 PASS（35/35、--check PASS、PINNED/ORT 复算一致；7 项 Low/Nit
  已记录：cleanup 错误字段、meta 非 PINNED、无跨 timestamp 全局 FROZEN、flock 范围、uptime nan、
  art_dir 未传、ResourceWarning），未触设备。
- 回归：reduce runner 35/35、lowering 114/114、IR 34/34、compile 28/28、guard 209/209、preflight 65/65、
  QA 26/26（35.4 s）。计数：同步前 245 tools / 235 notes.md（238 notes files）/ 1,355 SDK files /
  296,019,137 B；复制 2 tools + 5 notes（4 notes：device 新增、p1-reduce/toolchain/acceptance 更新，
  另加本记录）；同步后 **247 tools / 237 notes.md**（240 notes files）/**1,359 files /
  296,110,686 B**；root/SDK SHA-256 一致；无 artifacts/__pycache__ 入 SDK。
- 边界：仅此 f16 ReduceMean 空间 `[2,3]` keepdims=1 单 case；单轴 `{2}`/`{3}` keepdims=0/1、noop、
  Sum/Max/Min、任意/全轴 axes、ReduceProd、NHWC、N>1/其它 shape、f32、性能和 Gate M2/M3 未真机/
  未达；AB2b blocker、loop8/TMA 计数循环冻结、S1f 冻结、S1e NOT RUN、E1 边界不变。

## 2026-12-24 14:38 P1 ConvTranspose CT16 唯一真机单窗 PASS 补同步

- 触发：`tree-0660ddd2eb4d0074` 的 `p1-ct` 收尾（lead；kc-guard3 Team task-22 只读独立复核）；
  仅 P1 ConvTranspose（stride=1）冻结 f16 CT16 单 case，不改变其它几何/模式边界。
- 新增 2 工具：`tools/xmnpu_p1_convtranspose_device.py`（39567 B，sha256 `2dc6db6d…`）与
  `tools/test_xmnpu_p1_convtranspose_device.py`（28132 B，sha256 `e6ed5c77…`，35/35 host/mock）；
  新增 1 篇复核笔记 `notes/xmnpu-guard-review-convtranspose-ct16.md`（sha256 `c90df44b…`）；
  更新 `notes/xmnpu-convtranspose.md` §6、`notes/xmnpu-toolchain-status.md` §73、
  `notes/xmnpu-v1-acceptance.md` 14:38 与 §0 行；本同步记录。
- 唯一真机单窗 PASS：evidence `artifacts/xmnpu/p1_convtranspose_static/evidence_ct16_20261224_143457/`；
  attempts=1、retry=false、variant=false；runner/adb rc=0，0.129 s；out 8192 B 全量比较
  max_abs=0.0036273003（atol/rtol=0.02）；guard waived=42/preflight 均既有 stock baseline；
  无新 ELF/guard 规则/waiver；boot_id `26dedf3e…` 未变、cleanup ok、无 FROZEN。
- 独立复核 PASS（未运行设备/adb）：35/35、--check strict PASS（waived=42）、preflight PASS、
  10 pins 重现；host ORT 对照 max_abs=0.003627300262451172 allclose(0.02)=True；6 项 Low/Nit 记录
  （cleanup 失败时 result.error、meta 无 pin、跨 timestamp 无全局冻结、flock 外 host 操作、
  uptime nan/inf、open 未关闭）。
- 回归：CT 22/22、lowering 114/114、IR 34/34、compile 28/28、CT runner 35/35、guard 209/209、
  preflight 65/65、QA 26/26（34.8 s）。
- 计数：同步前 243 tools / 233 notes.md（236 notes 文件）/ 1,351 全 SDK 文件 / 295,923,869 B；
  复制 2 tools + 5 notes（3 更新 + 1 新复核 + 本同步记录）；同步后
  **245 tools / 235 notes.md**（238 notes 文件）/ **1,355 文件 / 296,019,137 B**（约 295.9 MB）；
  root/SDK SHA-256 一致；无 artifacts/__pycache__ 入 SDK。
- 边界：仅此 f16 rank4 stride1 N=1 单 case 端到端 PASS；stride>1、output_padding、rank≠4、N>1、
  动态权重/偏置、性能、生成内核与 Gate M2/M3 未达；AB2b blocker、loop8/TMA 计数循环冻结、
  S1f 冻结、S1e NOT RUN、E1 边界不变。

## 2026-12-24 13:54 P1 Reduce Mean/Sum/Max/Min 主机 lowering 补同步

- 触发：`tree-8abd9d7e670bebba`（Round 17；lead 实现，kc-ir Team task-20/21 独立复核）：
  `tools/xmnpu_lowering.py:_lower_reduce` 支持 `ReduceMean/ReduceSum/ReduceMax/ReduceMin`
  （rank-4 NCHW f16）：空间 axes `{2,3}` keepdims 0/1、单轴 `{2}`/`{3}` keepdims=1、
  空 axes+`noop_with_empty_axes=1` alias 输入；其余 axes、单轴 keepdims=0、`ReduceProd`、
  NHWC view 清晰拒绝。**纯主机解释验证，无设备操作、无新 ELF/plan、无 guard 规则/waiver 变更**。
- `tools/xmnpu_lowering.py`：实现扩展（sha `bdd51694…`）；`tools/test_xmnpu_lowering.py`：
  99→**114/114**（新增 spatial Sum keep0、Max/Min 全负 keep1、W-mean/H-sum keep1、noop、
  axes/单轴 keep0/Prod、inner 上限诊断；sha `1d53b778…`）。`xmnpu_ops.reduce` 未改：
  sum/mean f32 树形累加（mean 乘 `1/D`），max/min f16 树形；`inner>MAX_DIM(65535)` 预检
  （独立复核 MEDIUM 发现后加入，合法边界 65520 通过/65536 拒绝，delta PASS）。
- 主机测试：lowering **114/114**、IR 34/34、compile 28/28、guard 209/209、preflight 65/65、
  QA 26/26（36.1 s）。独立复核 kc-ir 最终 PASS（numpy 84/84、ORT 16/16、边界探针；
  `notes/xmnpu-reduce-review.md`，sha `7de5a12b…`）。同步 updated notes：`xmnpu-p1-reduce.md`、
  `xmnpu-lowering.md` §17、`xmnpu-toolchain-status.md` §72、`xmnpu-v1-acceptance.md` 13:48；
  新增同步记录 `notes/xmnpu-p1-sdk-sync-20261224-reduce.md`。
- 同步后：**243 tools / 233 notes.md**（`notes/` 236 文件），全 SDK **1,351 文件 /
  295,923,869 B**。边界：仅主机 lowering/interpret；不改变 AB2b blocker、loop8/TMA 计数循环冻结、
  S1f 冻结、S1e NOT RUN、E1 边界与 Gate M2/M3 未达；`artifacts/`、ELF/plan/evidence 与
  `models/` 不随 SDK 同步。

## 2026-12-24 13:05 P1 ConvTranspose（stride=1）主机 lowering 补同步

- 触发：`tree-49d79c4c09e76b9d`（Round 16，Team task-18 实现 / task-19 独立复核）：
  ONNX importer→IR→lowering 复用 Conv 通路支持 ConvTranspose stride=1 子集；**纯主机
  解释验证，无设备操作、无新 ELF/guard 规则/waiver**。
- `tools/xmnpu_ir.py`：`EXTRA_OPS`/`OP_CATEGORY` 加入 `ConvTranspose`，
  `IR_OPS`/`IMPLEMENTED_OPS` **75→76**，`P0_LOWERABLE_OPS` 仍 15（sha `1c844fc1…`）。
- `tools/xmnpu_lowering.py`：CT 等价映射（权重空间翻转 + `effK-1-pad` + 组/dilation/bias；
  sha `5ffb5f6e…`）；`tools/test_xmnpu_ir.py` 适配（34/34）；新增
  `tools/test_xmnpu_convtranspose.py`（22 用例：6 数值 + 8 诊断；含 SAME_UPPER/SAME_LOWER）。
- 主机测试：CT **22/22**、lowering **99/99**、IR **34/34**、compile **28/28**、
  QA **26/26**（34.2 s）。独立复核 kc-ir PASS（8 组 SAME pads 逐位对照 ORT，
  max_abs 2.45e-4–2.80e-4；lead ORT 对照 12 组合 max_abs ≤5.99e-4）。
- copied 4 tools（3 更新+1 新增）+ 5 notes（4 更新+1 新增）+ 同步记录
  `notes/xmnpu-p1-sdk-sync-20261224-convtranspose.md`；root/SDK SHA-256 一致。
  终版 **243 tools / 230 notes.md**（`sdk/xmnpu/notes/` 233 文件），全 SDK
  **1,348 文件 / 295,883,049 B**（约 295.9 MB）。
- 边界：仅主机 lowering/interpret 语义，**未真机**；拒绝 stride≠1、output_padding≠0、
  rank≠4、N≠1、动态权重/偏置、权重形状/分组不符、负等效 pad；无新 ConvTranspose 内核/
  ELF/plan/evidence，guard/preflight 未改；AB2b blocker、loop8/TMA 计数循环冻结、
  S1f 冻结、S1e NOT RUN、Gate M2/M3 未达均不变。

## 2026-12-24 12:35 P1 Gather K>64 单窗真机 PASS 补同步

- 触发：`tree-5b43cae08116856e`（Round 15）：冻结单 case
  `k70_f16_rank4_1x1x1_outer_inner1` 在既有 stock ELF 上唯一真机单窗 PASS
  （2026-12-24 12:22:12）；无新 ELF/guard 规则/waiver，无 guard/preflight 行为改动。
- plan `8a4afa6f…` 为 4 节点/3 边：2×`gatherHalfTmaSt`（K=64、6）+ 2×DemoAdd copy2d；
  Y 4096 B 前 140 B == expected sha `289cbc11…`、尾 3956 B 全零（full sha `1bfb668b…`）。
- 新增 `tools/xmnpu_p1_gather_k64_device.py`（720 行，sha `2d41bdad…4994`）与
  `tools/test_xmnpu_p1_gather_k64_device.py`（376 行，sha `4d0441a0…1a4`）：
  host 25/25 PASS；`--check` PASS `strict=True errors=0 warnings=0 infos=0 waived=163`
  （仅既有 baseline waiver）；kc-guard3 只读独立复核 PASS。
- 唯一窗口 evidence `artifacts/xmnpu/p1_gather_k64/evidence_gather_k64_20261224_122212/`：
  attempts=1、retry=false、adb_rc/runner_rc=0/0（0.104 s），health/boot_id `26dedf3e…`
  未变、cleanup OK、无 FROZEN。
- copied 2 tools + 7 notes（新增复核笔记/同步记录、更新 gather/guard/toolchain/acceptance/
  roadmap）+ 同步记录 `notes/xmnpu-p1-sdk-sync-20261224-gather-k64-device.md`；root/SDK
  SHA-256 一致。终版 **242 tools / 228 notes.md**（notes/ 231 文件），全 SDK
  **1,345 文件 / 295,843,233 B**（约 295.9 MB）。
- 回归：host 25/25、前端 Gather K>64 13/13+诊断、guard 209/209、preflight 65/65、
  QA 26/26（34.8 s）。边界：只证明此 f16 rank4 K=70 单 case；其他 K>64 shape/i8、
  运行时 Gather/Scatter、GEMM、TMA 计数循环/loop8、Gate M2 不变；AB2b blocker、
  S1f 冻结、S1e NOT RUN 不变。

## 2026-12-24 11:54 P1 Gather K>64 前端多段化（历史；随后已单窗真机）

- 触发：`tree-5605ccce6dab8de6`（Round 14，Team task-16）：ONNX 前端常量一维索引
  Gather K>64 拆为多段；`tools/xmnpu_onnx_min.py` 新增 `Frontend._emit_gather_k64`
  （+63/-2；K≤64 保持单节点路径不变）：物理轴非末轴且 rank≤5 先 `layout_transpose` 到
  末轴 → indices 每 64 个发 1 个 stock `gather` → `layout_channel_concat`
  （n=1,h=1,w=outer,dst_c=K）→ 必要时逆转置；`layout_*` 由既有 `expand_ir` 展开。
- 新增 `tools/test_xmnpu_onnx_gather_k64.py`（13 用例 + 1 诊断）：主机
  `OM.parse_model → GC.compile_graph → GC.interpret` 对 numpy 逐字节 **13/13 + 诊断 OK**；
  f16/i8、rank1/4、axis0..3、负 axis、outer/inner=1、K=65/70/130、K=64 单节点回归、
  NHWC Conv→Gather C/H K=70；最大展开 213 节点。回归：gather `--local-only` 12/12、
  layout_ops 30/30、onnx_conv 9/9、onnx_slice 8/8、lowering 99/99、noncnn 52/52、
  ir 34/34、guard 209/209、preflight 65/65、QA 26/26（34.7 s）。
- lead 独立 guard 复核：13 个生成 plan 用既有 stock ELF 临时 root 逐个跑
  `xmnpu_guard.py plan --summary --elf-root ...`，**13/13 strict PASS errors=0**；
  仅既有 baseline waivers（单例 waived=163）；无新 ELF/guard 规则/waiver。
- copied 2 tools（更新 `xmnpu_onnx_min.py` sha `d98d526a…`，新增测试 sha `559c691…`）
  + 4 notes（新增 `xmnpu-gather-k64.md` sha `141a8ca6…`，更新 toolchain §69
  sha `e25ebde1…`、acceptance 11:50 sha `c27d87b5…`、roadmap sha `aa48890c…`）
  + 同步记录 `notes/xmnpu-p2-sdk-sync-20261224-gather-k64.md`；root/SDK SHA-256 一致。
  终版 **240 tools / 226 notes.md**（notes/ 229 文件），全 SDK **1,341 文件 /
  295,774,080 B**（约 295.8 MB）。
- 边界：**未真机执行**、无新 device PASS；单 stock gather 仍硬限 K≤64（`E_GATHER_THREADS`）；
  K>65535（concat TMA u16）与非末轴 rank>5（transpose 上限）不支持；运行时索引
  Gather/Scatter、AB2b blocker、S1f 冻结、S1e NOT RUN、loop8/TMA 计数循环冻结不变。
- 详见 `notes/xmnpu-gather-k64.md`、`notes/xmnpu-p2-gemm-next.md` 无改动、
  `xmnpu/notes/xmnpu-p2-sdk-sync-20261224-gather-k64.md`。

## 2026-12-24 11:20 xmnpu v1.0 Round 13 验收口径校准（reduce_anyd 真机状态、E1 哈希时间注）

- 触发：`tree-97fbfd4fe938f497`（goal Round 13/300）。纯文档校准，无工具/runner/guard
  代码改动，无设备操作。
- 修正：`reduce_anyd_v1` 行带化后 8/8 真机 PASS（2026-12-22 18:37，`tile_1179fe1d8031.elf`
  入册；旧大 R rb2 fail-closed，本地 406/406）此前在 acceptance §2 行 4/验收 Reduce 行/
  §3.2/§5 写成“本地 360/360 / 8 ELF 待入册/窗口”；已在 `xmnpu-v1-acceptance.md`
  顶部当前口径新增 bullet 并加 12-24 注记（历史快照保留），`xmnpu-reduce-anyd.md`
  顶部恢复 PASS 历史并新增 §14。边界不变：图级组合 helper（R>7 行带、TMA u16 行跨度与
  16B tail 对齐限制），非任意轴/ONNX 自动 Reduce、非 TMA 计数循环/GEMM/Gate M2。
- E1 哈希时间注：审查笔记 `xmnpu-guard-review-e1-vmem-loop.md` 登记时 sha
  `ca36d3e0…`，lead 回填 §8 后终版 sha `e8a89a59…`；已注明登记时/终版，不改结论。
- copied 6 notes（5 更新 + 同步记录）；无 tools 变更；root/SDK 文件 SHA-256 一致。
  终版 **239 tools / 224 notes.md**（notes/ 227 文件），全 SDK **1,338 文件 /
  295,742,261 B**（约 295.7 MB）。离线回归：reduce_anyd 406/406、guard 209/209、
  preflight 65/65、QA 26/26。S1f 冻结、S1e NOT RUN、AB2b blocker、loop8/TMA 循环冻结
  与 E1 边界不变。
- 详见 `notes/xmnpu-p2-sdk-sync-20261224-reduce-calib.md`。

## 2026-12-24 11:09 P4 ORT CPU 主机基线 23 模型补同步（历史）

- 触发：`tree-559028cc97834dc4`（Team task-15）补齐验收口径 3 的 ONNX Runtime CPU 参考
  基线；lead 独立复核无设备/网络调用、26/26 unittest、`--models all --check` 23/23、
  全量重跑 23/23 ok 与报告 SHA 一致；无 runner/ELF/guard 改动、无设备操作。
- copied 2 tools：新增 `xmnpu_ort_baseline.py`（1286 行，sha256 `02a48aa1…`，52,911 B）
  与 `test_xmnpu_ort_baseline.py`（601 行，sha256 `87c68ebd…`，29,581 B）。
- copied 5 notes：新增 `xmnpu-ort-baseline.md`（178 行，sha256 `958a6d20…`，13,815 B）与
  同步记录本 note；更新 `xmnpu-toolchain-status.md` §67（sha `12ea2c97…`，142,920 B）、
  `xmnpu-v1-acceptance.md` 11:05 校准（sha `7f777280…`，67,525 B）、
  `xmnpu-p4-bench.md` 交叉指针（sha `efeec005…`，11,972 B）；root/SDK SHA-256 一致。
- 结果/口径：主机 ORT 1.32.0 CPU、1/1 线程、warmup2/iter5、固定 golden 输入，23/23 ok、
  failed=0、failure_classes={}；golden 诊断 match=21、reference_golden_diff=2
  （mobilenetv2_int8 2.242024 / shufflenetv2_int8 1.206800，ReferenceEvaluator int32 golden，
  仅诊断）。主机 CPU f32 与设备 f16 p4_bench 精度路径/执行单元/搬运/计时边界不同，
  **不可直接相除算加速比**；报告 `models/reports/ort_cpu_baseline.json`（213,212 B，
  sha `6b21ade4…`，generated_at 02:59:49Z）不入 SDK；仍缺 ORT GPU/xnnl/手写/同精度设备 A/B。
- 终版 **239 tools / 223 notes.md**（notes/ 226 文件），全 SDK **1,337 文件 / 295,730,043 B**
  （约 295.9 MB）；无 `__pycache__`/大二进制；本任务未触及 S1f 冻结、AB2b blocker、
  loop8/TMA 计数循环冻结与 E1 边界。离线验证：ORT 26/26、`--check` 23/23；
  其余沿用 10:39 全量回归（QA 26/26、guard 209/209、preflight 65/65、E1 271/271+17/17 等）。

## 2026-12-24 10:39 P2 TMA f00/f10 字段复核 + E1 纯 VMEM 三档真机/guard 登记补同步（历史）

- 触发：E1 纯 VMEM count∈{0,1,2}（`tree-e567ae9465fb4ded`）完成 guard 独立审查/登记与
  三次独立单窗真机 PASS（2026-12-24 10:31–10:32）；TMA `f00/f10` 离线解码
  （`tree-d4fae5e896a78092`，`notes/xmnpu-p2-tma-cfg-decode.md`）经 lead 复核并校准旧
  “强相关”表述，维持 AB2b B box8 blocker。无新增 runner/ELF/artifacts/设备窗口。
- copied 6 tools：更新 `xmnpu_guard.py`（`e6b83cc4…`，636,602 B）与
  `test_xmnpu_guard.py`（`a9f88f81…`，400,899 B）；新增
  `xmnpu_p2_e1_vmem_loop.py`（`2847fbb3…`，35,451 B）、
  `test_xmnpu_p2_e1_vmem_loop.py`（`1cd31071…`，22,532 B）、
  `xmnpu_p2_e1_vmem_loop_run.py`（`697d0fc0…`，21,768 B）、
  `test_xmnpu_p2_e1_vmem_loop_run.py`（`fe5ce408…`，12,779 B）。
- copied 9 notes：新增 `xmnpu-p2-tma-cfg-decode.md`（`9aeead84…`）、
  `xmnpu-p2-e1-vmem-loop.md`（`5d5036b2…`）、
  `xmnpu-guard-review-e1-vmem-loop.md`（`e8a89a59…`）；更新 `xmnpu-guard.md` §9.66、
  `xmnpu-toolchain-status.md` §65–§66、`xmnpu-v1-acceptance.md` 10:35 校准、
  `xmnpu-p2-gemm-ab2b.md`/`-next.md`/`-static.md` 的 TMA 复核校准；新增同步记录
  `notes/xmnpu-p2-sdk-sync-20261224-e1.md`。root/SDK 逐文件 SHA-256 一致。
- 验证（离线）：QA 26/26（35.9 s）、guard 209/209、preflight 65/65、E1 271/271、
  E1 runner 17/17、gemm static 1145/1145、gemm static device 74/74、AB0 250/250 +
  device 66/66 + run 6/6、AB1a 454/454 + run 8/8、AB1b 342/342 + run 9/9、
  AB2a 269/269 + run 9/9、registry 3/3；未重跑项沿用 08:31（e2e 29/29、noncnn 52/0、
  noncnn device mock 13/13）。终版 **237 tools / 221 notes**（notes/ 224 文件），
  全 SDK 1,333 文件 / 295,620,085 B（约 295.4 MB）；无 `__pycache__`/大二进制。
- 边界：E1 仅证明纯 VMEM count 0/1/2 早退/canary/完整 8B 输出与改名后加载；不证明
  count>2、TMA/f00/f10/3 描述符 setup、loop8/TMA 计数循环或通用 M/K GEMM/Gate M2；
  AB2b blocker、S1f 冻结、S1e NOT RUN、loop8 未登记均不变。

## 2026-12-24 09:42 P2 loop8 E0 语义补齐文档补同步（历史）

- 触发：P2 loop8 E0 离线语义复核交付 `notes/xmnpu-p2-loop8-e0.md`（34,308 B，sha256
  `d91a034d…`，227 行；tree-68568ca40b3dca2a / e0-decode，kc-asm）。结论：d44
  必需但条件/副作用未解；d4c 谓词仅推断、zero-trip 未证；d02/13 0/满/异常未证；
  copyKernel 纯 VMEM 先例不能外推 TMA；loop8/TMA 计数循环继续冻结。仅文档同步；
  无 tools/guard/测试改动、无设备。
- copied 4 篇 notes + 1 篇同步记录（root/SDK 逐文件 SHA-256 一致）：
  `notes/xmnpu-p2-loop8-e0.md`（新增，34,308 B，sha256
  `d91a034d602318b8005b433378c8270215c3360ba9fc987f49e987f9fa588627`），更新
  `notes/xmnpu-toolchain-status.md`（§64，135,806 B，sha256
  `3bd38ce485927367902e4124842dcf9a07edaf22bddb6b4814437321b84f2f72`）、
  `notes/xmnpu-v1-acceptance.md`（09:46 校准，64,211 B，sha256
  `e72aaad5b551b4a65687ec2c258e297aed321d6f30cd9ea068af207a061f8459`）、
  `notes/xmnpu-p2-loop8-analysis.md`（补记，31,658 B，sha256
  `0d12e36ab97a8ed5638ae7520f104d1f877f4e74378573ba5cc110f3358151c8`）；同步记录
  `notes/xmnpu-p2-sdk-sync-20261224-e0.md`。终版 **233 tools / 217 notes**（notes/ 220 文件），
  SDK 1,325 文件 / 295,433,319 B（约 295.4 MB）。
- 验证（root 离线、无设备）：QA 26/26（36.8 s）、guard 204/204、preflight 65/65。
  `artifacts/`、ELF/plan/evidence、二进制与 `models/` 不随 SDK 同步；S1f 冻结、
  S1e device NOT RUN、loop8/TMA 计数循环未登记；E1 另行纯 VMEM 任务。

## 2026-12-24 09:10 P2 AB2b B box8 离线 blocker 文档补同步（历史）

- 触发：P2 AB2b（3 描述符 B box8、M=1,K=8,N=512 f32）离线调查 fail-closed 判 blocker：
  195 个 `.xkg/.plan`（167 含 TMA）、1,900,273 个 3-TMA node、5,700,819 个 TMA 参数项，
  P3[1] box rows 全=1；唯一 `tma:b` 3 描述符实例 demo.plan/AB2a 均 box1。AB1b A/C 8 行
  setup `0x1700c`/`0x100c`，AB2a A/B/C box1 `0x1b010`/`0x10`/`0x1006`；A/B setup 长度
  不对称（22/15 词）。f00/f10 的 17–18 bit CFG 未解，不能推出 B box8；不生成候选 /
  不产生 AB2b SHA / 不登记 guard / 不开真机窗口。解除需解 CFG 或权威参考 ELF/plan；
  之后先无 ALU 搬运控制、再 K=8 累加；C_SETUP 8 行/M=8 独立。
- copied 4 篇 notes + 1 篇同步记录（root/SDK 逐文件 SHA-256 一致，无 tools/测试改动）：
  新增 `notes/xmnpu-p2-gemm-ab2b.md`（13,888 B，sha256
  `ebf0bcf030ef8cbb47314d0d38eef053fb85c22e9347f06093ea13f4bb40678d`），更新
  `notes/xmnpu-toolchain-status.md`（§63）、`notes/xmnpu-v1-acceptance.md`（09:10 校准）、
  `notes/xmnpu-p2-gemm-next.md`（进展补记）；同步记录
  `notes/xmnpu-p2-sdk-sync-20261224-ab2b.md`。终版 **233 tools / 215 notes**（notes/ 218 文件），
  SDK 1,323 文件 / 295,389,015 B（约 295.4 MB）。
- 验证（root 离线、无设备）：QA 26/26（36.1 s）、guard 204/204、preflight 65/65。
  `artifacts/`、ELF/plan/evidence、二进制与 `models/` 不随 SDK 同步；S1f 冻结不变，
  S1e device NOT RUN，loop8 仍 fail-closed。

## 2026-12-24 08:49 P2 S1g 计数读隔离真机探针补同步（历史）

- 触发：P2 GEMM 在 AB2a 后完成 **S1g** 单窗验证（`gemm_probe_static_s1g_f32`，static8
  保留 word8 d44，在 A_SETUP 后 word35 插入 `d02/13 0x6004` count read；160 词、4 参数、
  box 512×8；全 8 行 C 16,384 B 比较；ELF 3,264 B sha `517223ed…`、plan sha `17513d04…`）。
  guard §9.56 已登记（strict PASS waived=18；`--no-waiver` 仍 FAIL 18），lead 于
  2026-12-24 08:49:03–08:49:04 唯一真机单窗 PASS（`evidence_s1g_20261224_084903`，
  out[0:16384] sha `06d97fbc5c9698c9995feab6fb49f7679391a8285510e8a67efad92f5f44df2f`
  == expected；attempts=1、无重试、health/boot/cleanup 正常；plan nodes=1 args=4 dispatch=1
  block=512 shared=0x20000）。结论：保留 d44 时 A_SETUP 后 count read 不破坏 A/C 全 8 行
  静态通路；未证明 A_SETUP 前 count read、非零 count、分支/回边、zero-trip 或 loop/TMA
  循环体；`loop8` 仍 fail-closed、S1e 仍 device NOT RUN。
- copied 5 篇 notes（root/SDK 逐文件 SHA-256 一致）+ 新增同步记录；无 tools 改动：
  `notes/xmnpu-guard.md`（§9.56 补记）、`notes/xmnpu-p2-gemm-static.md`（§19）、
  `notes/xmnpu-p2-loop8-analysis.md`（E2 完成）、`notes/xmnpu-toolchain-status.md`（§62）、
  `notes/xmnpu-v1-acceptance.md`（08:54 校准）。同步记录
  `notes/xmnpu-p2-sdk-sync-20261224-s1g.md` 随后加入；终版 **233 tools / 213 篇 notes**
  （notes/ 216 文件），全 SDK 1,321 文件 / 295,366,214 B（约 295.4 MB）。
- 验证（root 离线、无设备）：QA 26/26（36.9 s）、guard 204/204、preflight 65/65、
  gemm static 1145/1145、gemm static device 74/74、AB2a 269/269、S1g `--check --variant s1g`
  strict PASS waived=18。边界：`artifacts/`、ELF/plan/evidence、二进制与 `models/` 不随 SDK
  同步；S1f 冻结表不变，S1e device NOT RUN。

## 2026-12-24 08:33 P2 AB2a 真机探针补同步

- 触发：P2 GEMM 在 AB1b（M=8,K=7,N=512，576 词）后新增 AB2a（3 描述符 DemoAdd ABI，
  M=8,K=1,N=512 f32，128 词；slots 0/2/4 + u32 6/7/8、3 TMA + 3 u32、box 512×1 + dispatch=8；
  A 窗口 lane0=A[m,0]、B 8 行复制 B[0,:]、全 8 行 16,384 B 比较）；kc-guard3 独立复核登记
  （`gemm_probe_ab2a_3desc_f32`，strict waived=11；`--no-waiver` 仍 FAIL 11；11 errors 全为既有
  policy-only，Lead 决策保留 DemoAdd 三描述符前缀），lead 专用 runner 的单窗真机
  2026-12-24 08:27:28 PASS（`evidence_ab2a_20261224_082728`，out[0:16384] sha
  `e751b1614f0e3dd1df206882350a8e7ea1fc938639ceef03b86c369348a081ef` == expected，attempts=1、
  无重试、health/boot/cleanup ok）。`test_xmnpu_p2_gemm_ab2.py` 269/269、runner 9/9。
- copied 13（root/SDK 逐文件 SHA-256 一致）：新增 `tools/xmnpu_p2_gemm_ab2.py`、
  `tools/test_xmnpu_p2_gemm_ab2.py`、`tools/xmnpu_p2_gemm_ab2_run.py`、
  `tools/test_xmnpu_p2_gemm_ab2_run.py`；变更 `tools/xmnpu_guard.py`、
  `tools/test_xmnpu_guard.py`；新增 `notes/xmnpu-guard-review-gemm-ab2.md`、
  `notes/xmnpu-p2-gemm-ab2.md`；变更 `notes/xmnpu-guard.md`（§9.65 真机回填）、
  `notes/xmnpu-p2-gemm-next.md`（AB2a 进展补记）、`notes/xmnpu-toolchain-status.md`（§61）、
  `notes/xmnpu-v1-acceptance.md`（08:33 校准）。同步记录
  `notes/xmnpu-p2-sdk-sync-20261224-ab2a.md` 随后加入；终版 **233 tools / 212 篇 notes**
  （notes/ 215 文件），全 SDK 1,320 文件 / 295,350,488 B（约 295.3 MB）。
- 验证（离线、无设备）：guard 204/204、preflight 65/65、AB2a 269/269、AB2 runner 9/9、
  AB1a 454/454、AB1b 342/342、AB0 250/250、AB0 device 66/66、gemm static 1145/1145、
  gemm static device 74/74、registry 7/7、e2e 29/29、e2e registry 3/3、QA 26/26；
  `xmnpu_p2_gemm_ab2_run.py --check` PASS（waived=11）。
  边界：AB2a 为静态探针（B 行复制掩盖 B 映射、A rows2/3 ±0），未证明 B box8、3 描述符
  8 行 C_SETUP、K=8 累加、动态 A gather、f16/int8、性能或 Gate M2；`loop8` 仍 fail-closed、
  device NOT RUN；`artifacts/`、ELF/plan/evidence、二进制与 `models/` 不随 SDK 同步。

## 2026-12-24 07:22 P2 AB1b 真机探针补同步

- 触发：P2 GEMM 探针从 AB1a（M=8,K=1,N=512，A 窗口 T=9 4B uniform offset/2 描述符/4 参数，
  全 8 行 16384 B）推进到 AB1b（M=8,K=7,N=512 f32 静态顺序累加，576 词；A 窗口 rows0..6=B、
  row7 为 A 标量 k-major；全 8 行 16384 B）；kc-guard3 独立复核登记
  （`gemm_probe_ab1b_f32`，74 条既有 policy-only waiver），lead 专用 runner 的单窗真机
  2026-12-24 07:13:24 PASS（`evidence_ab1b_20261224_071324`，out 16384 B、
  `out[0:16384]` sha `2d33285ca8dad5f53beb4c990879bf5eee4283efe792efeb88e9dc4e25d3f565`
  == expected，attempts=1、无重试、health/boot/cleanup ok）。
- copied 13（root/SDK 逐文件 SHA-256 一致）：新增 `tools/xmnpu_p2_gemm_ab1b.py`、
  `tools/test_xmnpu_p2_gemm_ab1b.py`、`tools/xmnpu_p2_gemm_ab1b_run.py`、
  `tools/test_xmnpu_p2_gemm_ab1b_run.py`；变更 `tools/xmnpu_guard.py`、
  `tools/test_xmnpu_guard.py`；新增 `notes/xmnpu-guard-review-gemm-ab1b.md`、
  `notes/xmnpu-p2-gemm-ab1b.md`；变更 `notes/xmnpu-guard.md`（§9.64 真机回填）、
  `notes/xmnpu-p2-gemm-next.md`（07:13 进展补记）、`notes/xmnpu-toolchain-status.md`（§60）、
  `notes/xmnpu-v1-acceptance.md`（07:20 校准）。同步记录
  `notes/xmnpu-p2-sdk-sync-20261224-ab1b.md` 随后加入；终版 **227 tools / 209 篇 notes**
  （notes/ 212 文件），全 SDK 1,313 文件 / 约 295.1 MB。
- 验证（离线、无设备）：guard 200/200、preflight 65/65、AB1b 342/342、AB1b run 9/9、
  AB0 250/250、AB0 run 6/6、AB1a 454/454、AB1a run 8/8、gemm static 1145/1145、gemm static
  device 74/74、registry 7/7、e2e 29/29、e2e registry 3/3、noncnn 52/0、noncnn device mock
  13/13、QA 26/26；`xmnpu_p2_gemm_ab1b_run.py --check` PASS（waived=74）。
  边界：AB1b 仍为静态探针（K≤7、f32、预打包 A）；AB2/更大 K/动态 gather、f16/int8、性能与
  Gate M2 未达；`loop8` 仍 fail-closed、device NOT RUN；`artifacts/`、ELF/plan/evidence、
  二进制与 `models/` 不随 SDK 同步。

## 2026-12-24 06:34 P2 AB1a 真机探针补同步

- 触发：P2 GEMM 探针从 AB0（M=3,K=2,N=512，比较 6144 B）推进到 AB1a（M=8,K=1,N=512 f32，
  A 窗口 T=9 4B uniform offset/2 描述符/4 参数，全 8 行 16384 B）；kc-guard3 独立复核登记
  （`gemm_probe_ab1a_f32`，26 条既有 policy-only waiver），lead 专用 runner 的单窗真机
  2026-12-24 06:29:10 PASS（`evidence_ab1a_20261224_062910`，out 16384 B、
  `out[0:16384]` sha `086e88862911a91bb6650878faecc4250eec0807a54f0139bebe98ab0a9f8c9f`
  == expected，attempts=1、无重试、health/boot/cleanup ok）。
- copied 12（root/SDK 逐文件 SHA-256 一致）：新增 `tools/xmnpu_p2_gemm_ab1.py`、
  `tools/test_xmnpu_p2_gemm_ab1.py`、`tools/xmnpu_p2_gemm_ab1_run.py`、
  `tools/test_xmnpu_p2_gemm_ab1_run.py`；变更 `tools/xmnpu_guard.py`、
  `tools/test_xmnpu_guard.py`；新增 `notes/xmnpu-guard-review-gemm-ab1a.md`、
  `notes/xmnpu-p2-gemm-ab1.md`；变更 `notes/xmnpu-guard.md`（§9.63 真机回填）、
  `notes/xmnpu-p2-gemm-next.md`（进展补记）、`notes/xmnpu-toolchain-status.md`（§59）、
  `notes/xmnpu-v1-acceptance.md`（06:32 校准）。同步记录
  `notes/xmnpu-p2-sdk-sync-20261224-ab1a.md` 随后加入；终版 **223 tools / 206 篇 notes**
  （notes/ 209 文件），全 SDK 1,306 文件 / 约 294.9 MB。
- 验证（离线、无设备）：guard 196/196、preflight 65/65、AB1a 454/454、AB1a run 8/8、
  `xmnpu_p2_gemm_ab1_run.py --check` PASS（waived=26）、registry 3/3、QA 26/26（36.1 s）。
  边界：AB1b/AB2 未实现/未验证，Gate M2 未达；`artifacts/`、ELF/plan/evidence、二进制与
  `models/` 不随 SDK 同步。

## 2026-12-24 05:31 P2 GEMM 探针（S1i/AB0 真机）补同步

- 触发：P2 GEMM 从 S1i（8 行独立逐行乘积探针，真机单窗 04:50:10 PASS，out 16384 B sha
  `ff0d6581…`）推进到 AB0（真实 A·B M=3,K=2,N=512 f32 预打包 A；guard 登记
  `gemm_probe_ab0_f32`，唯一真机单窗 05:23:43 PASS，out[0:6144] sha `c49be999…`；
  runner rc=0、0.108 s；rows3..7 未定义未比较）。`xmnpu-p2-loop8-analysis.md` 记录 loop8
  REJECT，仍 fail-closed、device NOT RUN。
- copied 21（root/SDK 逐文件 SHA-256 一致）：新增 `tools/xmnpu_p2_gemm_ab.py`、
  `tools/xmnpu_p2_gemm_ab_device.py`、`tools/xmnpu_p2_gemm_ab_run.py`、
  `tools/test_xmnpu_p2_gemm_ab.py`、`tools/test_xmnpu_p2_gemm_ab_device.py`、
  `tools/test_xmnpu_p2_gemm_ab_run.py`；变更 `tools/xmnpu_guard.py`、
  `tools/test_xmnpu_guard.py`、`tools/xmnpu_p2_gemm_static.py`、
  `tools/test_xmnpu_p2_gemm_static.py`、`tools/xmnpu_p2_gemm_static_device.py`、
  `tools/test_xmnpu_p2_gemm_static_device.py`。新增 notes 5：`xmnpu-guard-review-gemm-s1i.md`、
  `xmnpu-p2-loop8-analysis.md`、`xmnpu-p2-gemm-next.md`、`xmnpu-p2-gemm-ab.md`、
  `xmnpu-guard-review-gemm-ab0.md`；变更 notes 4：`xmnpu-guard.md`（§9.61–§9.62）、
  `xmnpu-p2-gemm-static.md`（§18）、`xmnpu-toolchain-status.md`（§57–§58）、
  `xmnpu-v1-acceptance.md`（05:27 口径）。
- 同步记录 `notes/xmnpu-p2-sdk-sync-20261224.md`（4449 B / sha256
  `e42dc53d3945d4c78505e7ce1c2bc4212c4e594369b7270086448656e538e58e`）随后随 SDK 更新；
  终版 **219 tools / 203 篇 notes**（notes/ 206 文件），全 SDK 1,299 文件约 294.7 MB；
  完整 21 文件 SHA-256、AB0 guard 登记与窗口证据见该记录。
- 验证（根仓库离线、无设备）：guard 192/192、preflight 65/65、AB0 250/250、AB0 device 66/66、
  AB0 run 6/6、gemm static 1145/1145、gemm static device 74/74、registry 7/7、QA 26/26
  （34.9 s）；`tools/xmnpu_p2_gemm_ab_device.py --check`（不 skip-guard）PASS。
- 边界：`artifacts/`、ELF/plan/evidence、`models/` 与 `.github/` 不同步；AB0 仍为静态最小探针，
  Gate M2 未达；AB1a/AB1b、更大 M/K、f16/int8 与性能未做；R1c 依赖、设备安全纪律不变。

## 2026-12-24 03:52 验收口径校准与夹具隔离补同步

- 触发：P4 非 CNN 证据新增 `artifacts/xmnpu/p4_noncnn/<model>/elfs/convSplitHW.elf` 副本，被全局 artifact 索引看见，使两个既有基线夹具测试失败；为恢复回归且不删除 evidence，测试改用空临时 `elf_root` 隔离（生产 guard/preflight 逻辑未改）。
- copied 4（root/SDK 逐文件 SHA-256 一致）：
  - `notes/xmnpu-v1-acceptance.md`（60,409 B，sha256 `55e3425e66a96a066c8552b66d596fcca68ada911fbdb9793acceabe31b4a6ff`）：更新头部与当前更新注、§0 一页结论（15/15 f16、int8 两整模型、P4 非 CNN 5/5 独立门禁、23 模型 e2e/CI、R1c cache-flush、默认 memplan 4.11×、测试基线），§1–§5 明确标为 2026-12-22 历史快照；
  - `notes/xmnpu-toolchain-status.md`（114,646 B，sha256 `fb4b37ed4479905fc207f8f74ae5ef6debc348584d9213285c2d3ce17299102c`）：新增 §56；
  - `tools/test_xmnpu_guard.py`（341,815 B，sha256 `1f0afb6b6aee50fc128b69a7ee40a638bd6e580c7bcd44f6ab19867dc302541f`）：缺失 ELF 夹具改用空 `elf_root`；
  - `tools/test_xmnpu_preflight.py`（80,397 B，sha256 `273a7e634ad0aacd4cf788e85b8374495d51d96eee9a9f57b157b688dba3e85b`）：convSplitHW alias 禁用夹具改用空 `elf_root`。
  - 本轮记录追加至 `notes/xmnpu-sdk-sync-20261224-diag.md`；终版 209 tools / 197 篇 notes（notes/ 200 文件），全 SDK 1,287 文件 / 294,399,553 B（无新增文件）。
- 验证（离线、无设备）：guard 184/184、preflight 65/65、QA 26/26、e2e 29/29、e2e registry 3/3、noncnn 52/0、noncnn device mock 13/13；artifacts/二进制/models 不同步。

## 2026-12-24 控制流诊断修复补同步

- 触发：`tinyyolov3` 的 `Loop` 带 `body` GraphProto 时 importer 先解码属性报 `E_ATTR_VALUE`；改为先判不支持算子，报清晰 `E_UNSUPPORTED_OP`；新增真实 body Loop 回归并更新 18 模型准备集预期错误码。
- copied 4（root/SDK 逐文件 SHA-256 一致）：
  - `tools/xmnpu_onnx_importer.py`（225,872 B，sha256 `a7312ea20ec9d7da6163194e98b084c9c263f3b63694c84c61bcb5803a00de9d`）：handler 缺失检查前置于 `_decode_attrs`；支持算子的属性校验保持不变；
  - `tools/test_xmnpu_ir.py`（144,393 B，sha256 `431358b5a8b1bfe0576b0548509e30607ebda0f094e385a6aba0ad2dd9624d9b`）：新增带 `body` GraphProto 的 Loop 回归；`test_real_models_prepared` 的 tinyyolov3 预期从 `E_ATTR_VALUE` 改为 `E_UNSUPPORTED_OP`；
  - `notes/xmnpu-op-gap-audit.md`（26,277 B，sha256 `b5f16d9ab59f1360409dd28c1af098cc2b230599bd8755ac38e6413c09153d76`）：头部更新说明与 §7.6；
  - `notes/xmnpu-toolchain-status.md`（112,636 B，sha256 `52f450c25ddcd971c8370301479062fa658dff444dae58ca1b3cddd55f337379`）：新增 §55。
  - 本记录 `notes/xmnpu-sdk-sync-20261224-diag.md` 随后加入；终版 209 tools / 197 篇 notes（notes/ 200 文件），全 SDK 1,287 文件 / 约 294.4 MB。
- 验证（离线、无设备）：root `test_xmnpu_ir.py` 34/34；`xmnpu_compile.py models/prepared/tinyyolov3.onnx` 文本与 `--json` 均报 `E_UNSUPPORTED_OP`（node=`TFNodes/yolo_evaluation_layer_1/arange__173_loop`，op=`Loop`）；QA 26/26；`test_xmnpu_noncnn.py` 52/0；`test_xmnpu_e2e_model.py` 29/29；SDK `test_xmnpu_ir.py` 34/34（真实模型用例因 SDK 无 `models/prepared` SKIP）。SDK 文档（`README.md`、`CHANGELOG.md`、`sdk/README.md`）同步增补。
- 边界：仅诊断顺序/错误分类；控制流仍属 v1 非目标；无 runner/ELF/guard/模型/设备改动。

## 2026-12-24 03:25 P4 CI 注册表门禁与文档校准补同步

- 触发：补齐 P4 CI 的 23 模型 e2e 注册表自包含覆盖并校准文档（`notes/xmnpu-toolchain-status.md` §54、`notes/xmnpu-p4-noncnn.md` §8；根 `models/README.md` §9 与 `.github/workflows/xmnpu-local-ci.yml` 仅根仓库）。
- copied 3（root/SDK 逐文件 SHA-256 一致）：
  - new `tools/test_xmnpu_e2e_registry.py`（6,119 B，sha256 `f0642a5a73138e03b4831ba138750627fe8ff5aedbd69a103476f346a61ffc99`）：无 prepared/ONNX/golden/ELF 资产依赖，3 项契约测试（manifest 23 顺序与 registry 一致、M1 5/extended 18 与 P4 5 模型声明、`--list-models` 23 条离线 JSON），实测 3/3；
  - changed `notes/xmnpu-p4-noncnn.md`（35,701 B，sha256 `f9da2ef5809568325e0baa198c9b63f3b889650574730208d3ab0fea1e2dbd4f`）：§8 自包含回归改为三个（新增 registry 3/3），完整 e2e 改为资产存在时条件运行；
  - changed `notes/xmnpu-toolchain-status.md`（111,243 B，sha256 `4b0b62ff0f70d531bac1d3265c7cba0dd84c4b41859a5bf22e4de524e6d9e854`）：新增 §54。
  - 本记录 `notes/xmnpu-p4-sdk-sync-20261224-ci.md`（2,848 B，sha256 `80d3c4d25127330474d51b7408907d6dfeac42914ad9cb85424a87d9a26f0236`）随后加入；终版 209 tools / 196 notes（notes/ 199 文件），全 SDK 1,286 文件 / 约 294.4 MB。
- 仅根仓库：`.github/workflows/xmnpu-local-ci.yml` host-local 自包含回归新增 registry 测试；增加条件 e2e 步骤（`models/prepared/mnist.onnx` 与 `models/golden/mnist.npz` 存在才运行 29 项，干净 clone 以 `::notice` 跳过）；YAML `safe_load` 与 11 个 run 块 `bash -n` 均通过，未在 GitHub 远端触发。`models/README.md` §9 更新为 2026-12-24 主机+真机 5/5 口径（真机列、独立门禁、ULP 119/16 仅诊断、e2e 注册表已 23）。
- SDK 文档：`sdk/xmnpu/README.md`、`sdk/xmnpu/CHANGELOG.md`、`sdk/README.md` 增补本轮记录（不参与源文件 parity）。
- 边界与验证：离线、无设备操作、无 runner/ELF/guard 改动；此前 e2e 29/29、noncnn 52/0、noncnn_device 13/13、QA 26/26 保持；5 个非 CNN 未并入 15/18 device 矩阵，模型验收仍走独立 `xmnpu_noncnn_device.py`；`models/models.json` e2e_summary 仍历史 18 快照。

## 2026-12-24 03:15 P4 23 模型 e2e 注册表补同步

- 触发：`models/models.json`（23 个）与 `tools/xmnpu_e2e_model.py` registry（18 个）口径统一；`notes/xmnpu-p4-noncnn.md` G5/§10.4、`notes/xmnpu-toolchain-status.md` §53。
- copied 4（root/SDK 逐文件 SHA-256 一致）：
  - `tools/xmnpu_e2e_model.py`（177,688 B，sha256 `b7f7fdc1e55ade3bdb4c5b0033847118bb7ed3f80704f7b7c387a89ba1ab08bd`）：`ALL_MODELS`/`MODEL_SPECS` 23、`EXTENDED_MODELS=18`、`TARGET_MODELS=5` 不变，新增 5 个非 CNN 的 host registry 元数据（`suite=extended`、IO/golden/tolerance 声明）；
  - `tools/test_xmnpu_e2e_model.py`（87,628 B，sha256 `5b6c24f251ee243bbe8c3093d424e692ed2fbede0362df1badeb79287445c004`，27→29 tests）；
  - `notes/xmnpu-p4-noncnn.md`（35,021 B，sha256 `96e390f2de2e410dbe7ff73d8a72f2cf9205412f5bfb0de5a4e147e8a7daef99`）；
  - `notes/xmnpu-toolchain-status.md`（109,901 B，sha256 `b3bd00995f3724e92d305301dccf0dc110fe8e7c563b2bdc018535df785f8a26`，§53）。
  - 本记录 `notes/xmnpu-p4-sdk-sync-20261224-e2e23.md` 随后加入；终版 208 tools / 195 篇 notes（notes/ 198 文件），全 SDK 1,284 文件 / 约 294.4 MB。
- 验证（离线、无设备）：root `test_xmnpu_e2e_model.py` 29/29、`test_xmnpu_noncnn.py` 52/0、`test_xmnpu_noncnn_device.py` 13/13、QA 26/26；`--list-models` root/SDK 均 23 条（M1 5 / extended 18）；`--models all --dry-run` 23 条（22 条 dry_run=true，`tinyyolov3` 既有 E_COMPILE_ERROR 属 v1 非目标）。SDK 同测试 9/29（20 失败均为缺 models/ 与 ELF 资产，属环境边界，非代码回归）。
- 仅根仓库：`models/reports/p4_noncnn_matrix.json` 重生成，5 模型 tolerance 按 registry 更新（`declared=true` 等 40 行）；`models/models.json` 的 `e2e_summary` 仍历史 18 快照；根 `README.md` 与 SDK 文档同步更新。
- 边界：非 CNN 5 模型不入 15/18 device 验收矩阵（真机仍走 `tools/xmnpu_noncnn_device.py`）；`strict_ulp` 不声称通过；本轮无 runner/ELF/guard 改动、无设备操作。

## 2026-12-24 02:51:42 补同步（P4 非 CNN 5 模型真机 5/5）

- 触发：`tools/xmnpu_noncnn_device.py` 单模型真机门禁与 5 个合成非 CNN 模型单帧真机 5/5 PASS（2026-12-24 02:44–02:45）写入 `notes/xmnpu-p4-noncnn.md` §11、`notes/xmnpu-toolchain-status.md` §52；对应 Timeline `tree-ba9e703554ccc433` 与 Team task `task-2`。
- copied 4（root/SDK 逐文件 SHA-256 一致）：
  - tools new 2：`xmnpu_noncnn_device.py`（60,075 B，sha256 `bf22054e45335faf7131e019f29a593870b1afea3d2b94a0aee5d115c13992bb`）、`test_xmnpu_noncnn_device.py`（16,521 B，sha256 `54138d5923a9edf4a28e3e5e0467c62dbda2dbed0f9991924f0bda69049630cf`，root host mock 13/13；SDK 无 `models/`，fixture 需回根工作区）；
  - notes changed 2：`xmnpu-p4-noncnn.md`（32,865 B，sha256 `35abf967b0aa9bb8431b2730178bcc4bf5abe8980ef5eccc72679a5f1e94b6ef`）、`xmnpu-toolchain-status.md`（107,837 B，sha256 `4ca07e4de82b8d25852d672953d9767f7a2f26e5a3c6b4cfb8f8a9f067ad83e8`，§52）。
  - runner 无变化：`src/xmnpu_kgraph_run.cpp`、`tools/npu/src/xmnpu_kgraph_run.cpp` 仍为 `775683e3…`（150,990 B）。
- 同步前后（`tree_stat` 排除 `__pycache__`）：1,280 files / 294,237,278 B → 1,282 files / 294,323,154 B；tools 206→208（new 2）、notes 193（changed 2）；自动同步目标 same 396 + copied 4、`unstable=[]`。报告副本 `notes/xmnpu-p4-sdk-sync-20261224-noncnn.md`（8,481 B，sha256 `69fbab5c13ef1aeeac0a78849ae245f1058f7eb2753e0ed2d94975fc3c8195c7`）随后加入，终版 208 tools / 194 notes，不计入 copied 4。
- 5 模型单帧真机结果（全部 runner exit 0、`compare.fail_count=0`、health before/after OK、cleanup OK；M1 f16 `atol=rtol=0.02`）：
  - `wide_deep_rec`：plan `18fd46cc…`/3,941 B/5 nodes/3 ELF；logits 32 B sha `b90ca5f7…`；max_abs 7.4965e-4，max_ulp 119（strict ≤2 ULP 未过）；
  - `attn_pool`：`7424e04f…`/29,868 B/82/11；embedding 32 B sha `3facaf1a…`；3.4100e-4，ulp 1；
  - `mlp_tabular`：`635826fd…`/31,315 B/84/12；probs 20 B sha `b1b6b8d5…`；3.4802e-5，ulp 1；
  - `seq_tagging_mlp`：`ac4a5366…`/3,183 B/5/3；logits 64 B sha `b8f7983f…`；2.4940e-4，ulp 16（strict ULP 未过）；
  - `embedding_lookup`：`3eb844ea…`/767 B/2/2；embeddings 128 B sha `231f16cc…`；5.4389e-5，ulp 0。
- guard：正式（既有 ELF waiver）5/5 ok、errors=0；no-waiver 仅既有 ELF policy waiver，plan errors=0；`required_new_elf_pins=[]`、`required_new_plan_pins=[]`（新 plan 由 lead 核验接受）。两次 health-blocked 因 toybox `flock` 旧语法（`ran=false`、未启动 runner、无 FROZEN），改为 `{ flock -n 0; } 0< .devlock` 后修复。
- 边界：plan/evidence/device outputs/二进制仅在根 `artifacts/` 与 `artifacts/xmnpu/p4_noncnn/`，不随 SDK；`models/` 不同步；02:51 时点 e2e 注册表仍 18（03:15 已统一为 23，见上一节）；异常模型/多帧/性能未验。
- 自检：root `test_xmnpu_noncnn_device.py` 13/13 PASS；SDK 副本因无 `models/`，fixture `--prepare` 得到 `E_MODEL_LIB_MISSING`（0 tests，环境边界，需回根工作区）；root `test_xmnpu_noncnn.py` 52/52；root `xmnpu_noncnn_device.py --dry-run` 5/5 ready（不触 adb）；root 本地 QA 26/26。
- 文档：本 CHANGELOG、根 `README.md`（208 tools/194 notes + SDK 同步段）、`sdk/README.md`、`sdk/xmnpu/README.md` 与 `notes/xmnpu-p4-sdk-sync-20261224-noncnn.md` 已更新。

## 2026-12-24 02:11:48 补同步（R1c cache flush 修复与 1080p 全图 PASS）

- 触发：R1c 共享 alias 1080p 全图 stale TMA 根因（barrier-only 13/14）与生产 runner 每节点
  `sub_add → barrier(mode 0) → cache_flush` 修复写入 `notes/xmnpu-p3-runner-r1.md` §4.16/§5、
  `notes/xmnpu-toolchain-status.md` §51。
- copied 5（与工作区逐文件 SHA-256 一致）：
  - tools 1：`tools/test_xmnpu_kgraph_runner_cli.py`（63,370 B，sha256
    `4efc9c4f6143de7fbbc7554b2f04d65b907f729225e98d9b3c211228014c606a`，host mock 19/19）；
  - notes 2：`notes/xmnpu-p3-runner-r1.md`（76,347 B，sha256
    `c6e98f3e213216e7fa04d3f1d07f4e8dd457a57b383d33f854341620260a8909`）、
    `notes/xmnpu-toolchain-status.md`（104,372 B，sha256
    `3d3519df08cc6da3df387d1ab016db47f1c70f0a4c69403a0b451df4258a8528`）；
  - runner 2 路径：`src/xmnpu_kgraph_run.cpp`、`tools/npu/src/xmnpu_kgraph_run.cpp`
    （150,990 B，sha256 `775683e35a63211e52ea7d168f2bfa13f3ee07cb88f51a27720615209428ce12`；
    每节点 barrier + cache flush，新 flag `--reuse-subgraph-no-cache-flush` 仅 ablation，
    `R1P` 增 `cache_flushes_added=N`）。
- 同步前后（`tree_stat` 排除 `__pycache__`）：1279 files / 294,203,635 B →
  1279 files / 294,223,701 B；tools 206（same 205 + changed 1）、notes 192 篇（same 190 +
  changed 2）、runner 2 路径 changed；自动同步范围 400 个目标路径 same 395 + copied 5，
  `unstable=[]`。报告副本 `xmnpu-p4-sdk-sync-20261224.md` 随后加入（终版 notes 193 篇），
  不计入 copied。
- 新二进制 `artifacts/xmnpu/p3fusion/xmnpu_kgraph_run_r1c_flush`（246,888 B，sha256
  `e3fd69a295fd3315194f69e8f1bddc662297b0ce6265a2fedf0fdf21d904cefe`）与 evidence
  `artifacts/xmnpu/p3fusion/evidence/r1c_flush_1080p_20261224_020313/` 不随 SDK 同步。
- 真机结果（lead，2026-12-24 02:03 单窗）：1080p 62 段 / 185,541 节点，14/14 输出 sha
  逐位等于 R0 baseline（p13 `ebba8f15…`、fnv64 `d9e5a5d1…`、tail zero），host_wall 44.425 s；
  smoke 64x40 19 节点/19 barrier/19 flush PASS。口径：R1c 仍 opt-in，常驻默认推荐 R2；
  旧仅 barrier（`d8d6f1ed…`）/无 barrier 二进制勿用于共享 alias 全图；R1c 多帧未验证，
  cache flush 语义依赖当前 xnrt/driver/libxnumd。
- 自检：root 与 SDK 的 `test_xmnpu_kgraph_runner_cli.py` 各 19/19 PASS（主机 mock，无设备）；
  SHA-256 副本一致；`unstable=[]`。
- 文档：本 CHANGELOG、根 `README.md`、`sdk/README.md`、`sdk/xmnpu/README.md` 与
  `notes/xmnpu-p4-sdk-sync-20261224.md` 已更新；artifacts/新二进制/证据不入 SDK。

## 2026-12-23 23:07:32 补同步（R1c barrier 修复与单窗 PASS）

- 触发：R1c 1500 节点链 split=256 早期错配离线根因（subgraph 连续 kernel 节点间缺
  `midaSubgraphAddBarrierNode`）与 23:03:11–23:03:19 新二进制单窗 PASS 写入
  `notes/xmnpu-p3-runner-r1.md` §4.14/§4.15、`notes/xmnpu-toolchain-status.md` §50。
- copied 5（与工作区逐文件 SHA-256 一致）：
  - tools 1：`tools/test_xmnpu_kgraph_runner_cli.py`（19/19，新增 barrier/复现/清理测试）；
  - notes 2：`notes/xmnpu-p3-runner-r1.md`、`notes/xmnpu-toolchain-status.md`；
  - runner 2 路径：`src/xmnpu_kgraph_run.cpp`、`tools/npu/src/xmnpu_kgraph_run.cpp`
    （barrier 修复，源码 sha256 前缀 `32f419f3a04c`）。
- 同步前后（`tree_stat` 排除 `__pycache__`）：1279 files / 294,174,654 B →
  1279 files / 294,196,421 B；tools 206（same 205 + changed 1）、notes 192 篇（same 190 +
  changed 2）、自动同步范围 400 个目标路径全部一致；`unstable=[]`。
- 新二进制 `artifacts/xmnpu/p3fusion/xmnpu_kgraph_run_r1c_barrier`
  sha256 `d8d6f1ed162dcf442640a4c48555f96a70b76d4a5cd3519ee42b76e2f1b2dbe7`（245,848 B，AArch64 PIE）
  与门禁脚本 `r1c_chain_isolation_barrier_device.py` 不随 SDK 同步（位于 `artifacts/`）。
- 真机单窗结果（evidence
  `artifacts/xmnpu/p3fusion/evidence/r1c_chain1500_barrier_20261223_230311/`）：baseline R2（split=3000）
  与 R1c 7 splits（256/512/768/1024/1500/2048/3000）全部 exit 0、out_y 4096 B 逐字节等于 expected
  （sha `d1c8a877…`，mismatch 0、max_abs 0，host_wall 0.335–0.372 s/split）；每段 markers 显示
  `barriers_added=节点数`（s256 各段 256/256）。gate verdict `not_reproduced` 表示 IB 链阈值假说未复现。
  口径：R1c 1500 链通过；R1c 1080p 62 段全图正确性与每节点 +8 B IB 开销未真机复验，默认仍用 R2，
  旧无 barrier 二进制禁用。详见两篇 notes。
- 最终主机回归（23:09–23:12，无设备）：QA 26/26；`test_xmnpu_kgraph_runner_cli.py` 19/19；
  `xmnpu_int8_full_device.py --check --variant all` 两变体 CHECK PASS；`test_xmnpu_int8_graph_compile.py`
  13/13；int8 ops proto PASS；qdq 6/6、qadd 6/6、qgap 5/5、qmm 5/5、slice `--local-only` PASS、
  quant_dd all PASS。
- 文档：本 CHANGELOG、`README.md`（终版同步时间线/最新验证/未决）与
  `notes/xmnpu-p4-sdk-sync-20261223.md` 已更新；报告随后复制到 SDK 不重复计 copied。

## 2026-12-23 22:40:57 补同步（R1c 1500 节点链收尾）

> 历史记录：本节 R1c「根因查清前不再开窗」口径已被随后的 barrier 根因修复取代，
> 最新结果见顶部「2026-12-23 23:07:32 补同步（R1c barrier 修复）」与
> `notes/xmnpu-p3-runner-r1.md` §4.14/§4.15、`notes/xmnpu-toolchain-status.md` §50。

- 触发：22:35:57–22:36:00 的 R1c 1500 节点链真机单窗结果写入
  `notes/xmnpu-p3-runner-r1.md` §4.13 与 `notes/xmnpu-toolchain-status.md` §49。
- copied 2（均为 notes）：`xmnpu-p3-runner-r1.md`、`xmnpu-toolchain-status.md`；
  tools/runner 无变化（206 个 tools 与 2 个 runner 路径均 same）。
- 同步前后（tree_stat 排除 `__pycache__`）：1277 files / 294,145,662 B →
  1277 files / 294,148,797 B；`unstable=[]`；notes 191 篇与工作区逐文件一致。
- 以下 SDK 侧文档在同步完成后写入/更新，不参与上述 copied 计数：
  `README.md`、`CHANGELOG.md`、`notes/xmnpu-p4-sdk-sync-20261223.md`（报告）。
- 结果口径：R1c split=256（6 段，最大段 IB 67,584 B < 114,688 B 阈值）exit 0 但
  `out_y` 前 512 B 错配、后 3584 B 匹配；IB-chain 阈值假设未复现。R2/R2M 仍 PASS；
  根因查清前不再开 R1c 真机窗口。详见两篇 notes。

## 2026-12-23 22:34:59 第二轮主同步

- 同步范围与校验：copied 34（tools 17、notes 15、runner 2）；`unstable=[]`。
- 前后（tree_stat 排除 `__pycache__`）：1271 files / 293,921,558 B →
  1277 files / 294,145,662 B。
- tools 总数 206：new 2、changed 15、same 189。

新 tools（2）：
- `test_xmnpu_r1c_chain_isolation.py`
- `test_xmnpu_r1c_split_scan.py`

变更 tools（15）：
- `test_xmnpu_int8_full_device.py`
- `test_xmnpu_int8_graph_compile.py`
- `test_xmnpu_int8_ops_proto.py`
- `test_xmnpu_kgraph_runner_cli.py`
- `test_xmnpu_memplan.py`
- `test_xmnpu_p2_gemm_static.py`
- `test_xmnpu_p2_gemm_static_device.py`
- `xmnpu_graph_compiler.py`
- `xmnpu_guard.py`
- `xmnpu_int8_device.py`
- `xmnpu_int8_full_device.py`
- `xmnpu_int8_ops_proto.py`
- `xmnpu_memplan.py`
- `xmnpu_p2_gemm_static.py`
- `xmnpu_p2_gemm_static_device.py`

notes 总数 191 篇（另有 3 个既有非 `.md` 文件 `mida_elf_names.txt`、`xnnl_exports.txt`、
`xnnl_exports_flat.txt`）：new 4、changed 11、same 176。

新 notes（4）：
- `xmnpu-guard-review-gemm-s1h.md`
- `xmnpu-guard-review-gemm-s1x.md`
- `xmnpu-guard-review-int8-full.md`
- `xmnpu-guard-review-int8-prefix.md`

变更 notes（11）：
- `xmnpu-guard-review-int8-device.md`
- `xmnpu-guard.md`
- `xmnpu-int8-lowering.md`
- `xmnpu-int8-p1d-design.md`
- `xmnpu-int8-p1d-status.md`
- `xmnpu-isa-gaps.md`
- `xmnpu-layout-ops.md`
- `xmnpu-p2-gemm-static.md`
- `xmnpu-p3-runner-r1.md`
- `xmnpu-p4-noncnn.md`
- `xmnpu-toolchain-status.md`

runner（工具路径 2 个目标文件均变更）：
- `src/xmnpu_kgraph_run.cpp`
- `tools/npu/src/xmnpu_kgraph_run.cpp`

同步后校验：398 个实体（206 tools + 191 notes + 1 runner 源）SHA-256 与工作区 0 mismatch。

## 2026-12-23 17:51:42 第一轮主同步

- copied 79（tools 49、notes 30、runner 2）。
- 报告统计（含 2 个遗留 artifacts pycache）：1221 files / 291,715,269 B →
  1273 files / 293,942,683 B；tools 总数 204；notes 篇数 187（另 3 个非 `.md`）。
  注：第二轮起 tree_stat 排除 `__pycache__`，因此第二轮前值为 1271 files /
  293,921,558 B（差值 21,125 B 即这两个既有 pycache）。
- tools new 31、changed 18、same 155；notes new 21、changed 9；runner 2 个目标文件。

新 tools（31）：
- `test_xmnpu_guard_gemm_v5_registry.py`
- `test_xmnpu_guard_v5safe_registry.py`
- `test_xmnpu_int8_full_device.py`
- `test_xmnpu_int8_graph_compile.py`
- `test_xmnpu_int8_ops_proto.py`
- `test_xmnpu_kgraph_runner_cli.py`
- `test_xmnpu_noncnn.py`
- `test_xmnpu_p1_lowering_extra.py`
- `test_xmnpu_p2_gemm_probe.py`
- `test_xmnpu_p2_gemm_static.py`
- `test_xmnpu_p2_gemm_static_device.py`
- `test_xmnpu_p2_tmaloop_v3.py`
- `test_xmnpu_p2_tmaloop_v4.py`
- `test_xmnpu_p2_tmaloop_v5.py`
- `test_xmnpu_p2_tmaloop_v5_device.py`
- `test_xmnpu_p2_tmaloop_v5safe.py`
- `test_xmnpu_p2_tmaloop_v5safe_device.py`
- `xmnpu_int8_full_device.py`
- `xmnpu_int8_ops_proto.py`
- `xmnpu_p2_gemm_probe.py`
- `xmnpu_p2_gemm_probe_device.py`
- `xmnpu_p2_gemm_static.py`
- `xmnpu_p2_gemm_static_device.py`
- `xmnpu_p2_tmaloop_v3.py`
- `xmnpu_p2_tmaloop_v3_device.py`
- `xmnpu_p2_tmaloop_v4.py`
- `xmnpu_p2_tmaloop_v4_device.py`
- `xmnpu_p2_tmaloop_v5.py`
- `xmnpu_p2_tmaloop_v5_device.py`
- `xmnpu_p2_tmaloop_v5safe.py`
- `xmnpu_p2_tmaloop_v5safe_device.py`

变更 tools（18）：
- `test_xmnpu_guard.py`
- `test_xmnpu_int8_device.py`
- `test_xmnpu_memplan.py`
- `test_xmnpu_model_lib.py`
- `test_xmnpu_onnx_int8.py`
- `test_xmnpu_p3_compat.py`
- `test_xmnpu_preflight.py`
- `xmnpu_compile.py`
- `xmnpu_e2e_model.py`
- `xmnpu_guard.py`
- `xmnpu_int8_ops.py`
- `xmnpu_int8_qdq.py`
- `xmnpu_int8_qmm.py`
- `xmnpu_kgraph_bundle.py`
- `xmnpu_lowering.py`
- `xmnpu_memplan.py`
- `xmnpu_model_lib.py`
- `xmnpu_onnx_int8.py`

新 notes（21）：
- `xmnpu-generality-audit.md`
- `xmnpu-guard-review-gemm-s1b.md`
- `xmnpu-guard-review-gemm-s1c.md`
- `xmnpu-guard-review-gemm-v5.md`
- `xmnpu-guard-review-int8-device.md`
- `xmnpu-guard-review-v5safe.md`
- `xmnpu-int8-device-probe-audit.md`
- `xmnpu-int8-device-probe-plan.md`
- `xmnpu-int8-ops-proto.md`
- `xmnpu-p1-lowering-gaps.md`
- `xmnpu-p2-gemm-audit.md`
- `xmnpu-p2-gemm-probe.md`
- `xmnpu-p2-gemm-static.md`
- `xmnpu-p2-tmaloop-v3-audit.md`
- `xmnpu-p2-tmaloop-v3.md`
- `xmnpu-p2-tmaloop-v4.md`
- `xmnpu-p2-tmaloop-v5-safe.md`
- `xmnpu-p2-tmaloop-v5.md`
- `xmnpu-p3-fusion-next.md`
- `xmnpu-p3-runner-r1.md`
- `xmnpu-p4-noncnn.md`

变更 notes（9）：
- `xmnpu-guard.md`
- `xmnpu-int8-lowering.md`
- `xmnpu-int8-p1d-status.md`
- `xmnpu-p2-reduce-gemm-design.md`
- `xmnpu-p3-bench.md`
- `xmnpu-p3-fusion.md`
- `xmnpu-p3-memory.md`
- `xmnpu-toolchain-status.md`
- `xmnpu-v1-acceptance.md`

runner（2 个目标文件）：
- `src/xmnpu_kgraph_run.cpp`
- `tools/npu/src/xmnpu_kgraph_run.cpp`

## 2026-12-22 18:45 增补快照（历史）

- 上次增补同步：`tools/*.py` 177 个、`notes/*.md` 166 篇、`src/*` 与工作区一致；
  `artifacts/` 仍为 2026-12-18 快照。能力口径见根 `README.md`、`notes/xmnpu-v1-acceptance.md`、
  `notes/xmnpu-p4-final.md`。逐文件名单未保留在本 CHANGELOG，历史差异以当时报告为准。

## 本轮（2026-12-23）验证与已知限制

- root 回归（22:36–22:37，未触设备）：`test_xmnpu_noncnn.py` 52/52；`test_xmnpu_model_lib.py`
  8/8；`test_xmnpu_e2e_model.py` 27/27；`artifacts/xmnpu/qa/run_local_tests.py` 26/26；
  `test_xmnpu_p1_lowering_extra.py` 65/65；`xmnpu_int8_full_device.py --check --variant all`
  rc=0（两变体 CHECK PASS）。
- SDK 自检（22:35，未触设备；注意部分脚本会写 SDK 内相对路径）：`tools/**/*.py` 230 个 AST 语法
  错误 0；`xmnpu_guard --version` 为 `xmnpu_guard 1.0`；`test_xmnpu_conv_guard.py` 11/11；
  `test_xmnpu_robustness.py` 23/23；`test_xmnpu_ir.py` 34/34（models 相关 skip）；
  `test_xmnpu_p1_lowering_extra.py` 51 passed / 2 failed——仅因 SDK 不包含
  `models/prepared/embedding_lookup.onnx` 与 `models/golden/embedding_lookup.npz`，根仓库同一测试
  65/65 PASS。测试产生的 `sdk/xmnpu/tools/__pycache__/` 与 `sdk/xmnpu/models/` 已清理；
  SDK 仅保留 2 个既有的 `artifacts/densecvt/__pycache__/*.pyc`。
- 未决/限制（历史，R1c 根因已由 23:07 barrier 补同步修复并单窗 PASS；R1c 1080p 全图仍未复验）：S1f 已冻结，
  S1e/S1g 未跑；S1h 仅验证 row0 探针数据、非完整 8 行独立 GEMM；P4 非 CNN 5 模型仅主机
  compile+interpret；`models/` 不随 SDK 同步；`artifacts/` 仍是 12-18 旧快照；SDK 侧
  `test_xmnpu_p1_lowering_extra.py` 因缺 models 有 2 项环境性失败。详见
  `notes/xmnpu-p4-sdk-sync-20261223.md`。

## 2026-12-25 Round 53：P1 int8 per-tensor QDQ 严格 DD 生产切换同步

- 集成 `free-beam/int8-quantdd-prod`（`e8bad25` + `aa8bebb`）：`lower_native_qdq` quant 默认切
  `int8_quant_dd.elf`（u8）；保留近似路径开关；`make_gc_node` 半提供修正；`inv2` IEEE 边界；
  guard/kgraph bundle 注册 alias+SHA `35ad9ba5…`。
- 测试：int8_quant_dd PASS（19 节点/1,120,576 元素 0 mismatch）、int8_qdq 6/6、
  int8_graph_compile 14/14、guard 209/209、preflight 65/65；全量主机回归 green。
- 限制：仅主机/离线；未触设备/ADB/NPU；不得声称 device proven。`build_slice` 仍走近似 `quant.elf`；
  i8/f16 仍走原路径；未新增 ELF/内核字节。
- 同步：8 工具 + 4 notes；新增 `notes/xmnpu-p1-int8-quantdd-prod.md`、
  `notes/xmnpu-p1-sdk-sync-20261225-int8-quantdd.md`；终版计数以合并后最终求和为准。

## 2026-12-25 Round 54：P3 memplan slack-read opt-in 同步

- 集成 `free-beam/mem-slack`（`3b6e286` + `0983187`）：P3 `--memplan/--memplan-regions` 写覆盖证明默认 fail-closed；
  新增 **opt-in** slack-read 证明，仅 gather 输出、单 writer `[0,W)`、`size-W==4096`、所有 reader geometry known 时放行；
  M1 修复 unknown/full-view reader；M2 移除 overlap/gap 掩盖；M3 暴露 `plan_memory(..., slack_reads=False)`、
  `compile_model(..., memplan_slack_reads=False)`、CLI `--memplan-slack-reads` 与 `xmnpu_memplan.py --memplan-slack-reads`，stats 暴露。
- 证据（本地 E2E）：mnist unproven 20→7（E2E pass, max_abs=0.005829215049743652, max_ulp=10, fail_count=0）；
  mobilenetv2 unproven 144→95（proven 2176→2225, E2E pass, max_abs=0.04232311248779297, max_ulp=14718.0, fail_count=0）。
- 测试：memplan 40/40；全量主机回归 green（IR 35/35、lowering 291/291、passes 29/29、compile 32/32、guard 209/209、
  preflight 65/65、robustness 40/40、int8 全绿、QA 26/26）。
- 限制：默认 memplan 行为不变；仅主机/离线；设备 md5/性能未验证，不得声称 device proven；
  不新增 ELF/plan 入库、不改 guard/preflight 规则或 waiver；其他模型收益未系统量化。
- 同步：4 文件（3 工具 + 4 篇 notes，含主笔记与同步记录）；终版计数以合并后最终求和为准。

## 2026-12-25 Round 55：P1 ConvTranspose 一般 stride / output_padding 主机 lowering同步

- 集成 `free-beam/ct-stride`（`519fcbe` + `3335f95`）：ConvTranspose 支持一般 stride/output_padding；
  校验 stride>=1、`0 <= output_padding < max(stride,dilation)`；等效 Conv padding 加入 output_padding；
  strided transpose 通过零插值上采样后执行 stride=1 等效 Conv；权重翻转/分组映射不变。
- 测试：convtranspose 32/32、lowering 291/291、IR 35/35、passes 29/29、compile 32/32、
  guard 209/209、preflight 65/65、robustness 40/40、memplan 40/40、int8_quant_dd PASS、
  int8_qdq 6/6、int8_graph_compile 14/14、tilegen 190/0、QA 26/26。
- 限制：仅主机/离线；未真机；仍仅 rank-4 NCHW、N=1、常量权重/偏置；rank-3/5、N>1、动态权重拒绝；
  strided transpose 物化上采样激活，当前无内存上限；ONNX auto_pad 仍由 importer 解析；
  等效 Conv pads 任一侧 <0 仍拒绝；主机 f16 容差 2e-2。不得声称 device proven。
  未新增 ELF/plan，未改 guard/preflight 规则或 waiver。
- 同步：2 工具 + 4 篇 notes；新增 `notes/xmnpu-p1-convtranspose-stride.md`、
  `notes/xmnpu-p1-sdk-sync-20261225-convtranspose-stride.md`；终版计数以合并后最终求和为准。

## 2026-12-25 Round 56：P3 async Phase A.1–A.4 host-only 增量同步

- 集成 `free-beam/async-survey`（`51ebdbd`、`d5ad192`、`c9636a9`、`984d1e5`）：
  Phase A.1 runner preflight（14 PASS）、Phase A.2 帧 manifest（13 PASS）、
  Phase A.3 IO cache plan（17 PASS）、Phase A.4 runner 生命周期 host mock（4/4）；
  kgraph_runner_cli 19/19。
- 全量主机回归 green：IR 35/35、lowering 291/291、passes 29/29、compile 32/32、
  guard 209/209、preflight 65/65、robustness 40/40、memplan 40/40、int8 三项、QA 26/26。
- 限制：仅主机/离线；未触设备/ADB/NPU；不得写 device proven。
  这些仅 host-only 工具/测试增量，不代表已实现常驻 runner、权重常驻、双缓冲或零拷贝，
  也不代表设备性能。未新增 ELF/plan；未改 guard/preflight 规则或 waiver；
  未改默认 memplan/runner 行为。
- 同步：7 工具 + 4 篇 notes；新增 `notes/xmnpu-p3-async-survey.md`、
  `notes/xmnpu-p3-sdk-sync-20261225-async-survey.md`；终版计数以合并后最终求和为准。
