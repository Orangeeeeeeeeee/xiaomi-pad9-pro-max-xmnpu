# xmnpu 通用 NPU 编译器 v1.0 发布说明（最终发布 2026-12-29）

> **状态：最终发布（2026-12-29 用户 m06383 授权；R157 状态同步）。** 本文档由只读审计生成（Q30 事实更新，2026-12-28），经 R115 主机/离线事实同步，并于 R116（worktree 本地集成，未 ff main）/R117（worktree 本地集成，未 ff main）补充事实同步；R157 经用户批准转为最终发布口径。
> **R157 发布范围与限制**：验收 1/2 PASS、3/4 PARTIAL、M2 延后 v1.x；固定 M8N 口径完成，C box2/f10/窗口上限/通用 GEMM 未证且非阻断；D1–D9 按用户 m06165 落实；D3 单窗 A/B 为 n=3、噪声级、验收3 仍 PARTIAL；D7 14 JSON/200,875B 归档；发布动作=推送 main 与 tag `xmnpu-v1.0`；已知限制与未决项按原文保留。
> 基于 main R115 基线 `52bde77` + R116 worktree 本地集成 + R117 worktree 本地集成（见 §7）与截至 2026-12-28 的仓库证据；未触设备、未改代码/阈值/guard、未 push。
> R116 同步仅做事实更新：纳入 AB2b-B8 受控单窗探针证据记录（B box8 下 K=8 八行参与、C row0 逐字节匹配、C row1..7 未定义、f00/f10 语义仍未解码、**M2 仍未达成**）、Q34 golden 复现审计事实（27 npz 均由已跟踪脚本逐位复现；缺口为版本钉住/文档）、Q35 MiMo 资产清单（独立研究记录，**不纳入编译器验收结论**）。
> R117 同步仅做事实更新：按序纳入 7 篇笔记（Q36 VoiceAssist 触发链、beam MiMo/Taiyi 运行时、beam loader/下载/mimoVlm 深挖、ds MiMo 设备状态只读核查、Q37 P2 TMA 生产化差距、Q38 验收 3 性能 A/B 证据审计、Q39 MiMo 综合报告）；**MiMo 分析（Q35/Q36/beam/ds/Q39）为独立研究，不纳入 xmnpu 编译器验收**。Q37 为审计缺口清单（不改变 M2 未达成/验收 3 PARTIAL）。Q38 审计确认 mnist/googlenet 两窗为协议验证（非受控 A/B，googlenet off/on 差异在噪声内、未控频），**验收 3 仍 PARTIAL**；并指出 e2e timing/iters 透传陈旧表述（本批已在 docs/tools/notes 同步修正：e2e 已于 Q25/main 3ad1cb4 支持 `--runner-*` 透传，`p4_queue` 仍不透传）。
> R118 同步仅做事实更新：纳入 AB2b M8N/W2/C8 与 Q43/Q44/Q45 审计（13 唯一提交）。M8N 单窗 PASS（20261229_004200，全 8 行 16384B bit-exact，sha `6a421aa8…`）；W2 单窗 compare FAIL（20261229_011000，row0=`2*B0` 精确、row1=`3*B1`=`6*B0`、rows2..7 全零、dispatch 行偏移语义未解）——**负语义发现，不得写 PASS**。C8 仍阻塞（`c8_blocked=true`）。lead 2026-12-29 01:06:37 `.devlock` fd0 锁内确认 runner sha256 `6cccfb7a…`（179896B，boot_id 同 boot）；代码级 G1 缺口仍在。**不改变 M2 未达成/验收 3 PARTIAL/验收 4 PARTIAL/不宣称 C box>1 或生产化完成。**
>
> **2026-12-29 R132（worktree 本地集成，待 ff main；本轮未触设备）事实补注**：基线 main `b79b873`（R131）。集成 Q88/Q89（`505f8d7`/`ea5fb7c`）+ P0-B（C box2）离线实现/beam 评审（`e6aa867`/`a3bae01`）+ W4b-lite（dispatch=2,K=2,B box2）离线实现/beam 评审（`97b3b39`/`0566b9d`）；guard 冲突合并保留旧合同/waiver/SHA。Q90（`2be7ad2`，未入本批）将 Q89“窗口字低32=基址”降为[待证/推断]并提示 P0-B C box2 `0x1000>0x800`（窗 size 0x800 时）溢出风险、W4b-lite B 窗需重审：**P0-B/W4b-lite 设备窗暂缓、未批准；未触设备、不宣称 PASS/设备验证；离线 plan/工件不作生产/验收**（历史评审原文不改）。主机 QA 30/30 PASS；guard 214/214；P0-B 38/38 waived=18/FAIL18；W4b-lite 39/39 waived=12/FAIL12。D1–D9 待决；验收 1/2 PASS、3/4 PARTIAL、M2 未达成。

> **2026-12-29 R134（worktree 本地集成，待 ff main；本轮未触设备）事实补注**：基线 main `82d8120`（R133）。集成 Q93（`3ade897`→`04e950a`）+ beam 安全评审（`5c5d4cc`→`cee4b7f`）+ Q94 窗前审计（`a883185`→`9528dae`）+ ds P0-A/P0-D-safe 离线实现/修复（`cdb404b`→`acfe9b7`、`891500d`→`5099619`）。P0-A V1/V3 离线实现已修（不复用 B8 plan；新 plan/ELF/SHA/合同）；V2 **DEFERRED**（runner 拒绝 `--run`/`--dry-run`）。P0-D-safe（B box8，窗 `[0x8000,0xC000)`，复用 W4b-lite ELF/marker 语义）离线实现已修，Q94 判定“可有条件单窗候选”，但**设备结果不在本批 / 另行 R135**；本批不写任何新设备 PASS/FAIL/窗口结果。P0-B/原 W4b-lite 设备窗仍暂缓；f00/f10/C box>1/窗口语义未解。M2 未达；验收 1/2 PASS、3/4 PARTIAL 不变；D1–D9 待用户决定。不纳入 Q95 与 P0-D-safe 设备窗口结果；不改 AGENTS/roadmap/.gitignore/阈值/验收判定；不触设备/不 push；不得把离线 PASS 写成真机 PASS。

> **2026-12-29 R133（worktree 本地集成，待 ff main；本轮未触设备）事实补注**：基线 main `480846c`（R132）。按序集成 Q90 独立复核（`2be7ad2`→`ad7fb28`，29 行）+ beam Q90 重排设计包/实现级规格（`e6723d7`→`69b2d25` +104 行、`43c3cb8`→`48864b5` +17 行，同一 `notes/xmnpu-p2-ab2b-p0-design-pack.md` 总 121 行）+ Q91 AB2b 台账更新（`ef51f29`→`be5ebc2`）+ Q92 独立复核（`8c57dc2`→`e4a79e9`，32 行）+ Q92 P1 修正落地（`fd2910e`→`b217d6f`，+7/-6）。6 提交无冲突。仅集成 Q90/Q91/Q92 与 beam 重排设计；**不改代码/guard/合同/waiver/阈值/验收/AGENTS/roadmap/.gitignore，不触设备、不 push**。Q90 将“窗口低32=基址”降为[待证/推断]并指出固定窗 size 下 P0-B C box2 有溢出风险；**P0-B 与原 W4b-lite 设备窗暂缓、未经批准不得 `--run`**；下一步为 P0-A V1/V3/V2 + P0-D-safe（B box8，窗 `[0x8000,0xC000)`）离线实现（不在本批）；窗口语义未定前不做 P0-B/P0-C/原 W4b-lite。**不纳入** ds P0-A/P0-D-safe 实现（R134）与 Q93（进行中）；不得写入新的设备 PASS/FAIL 结论或设备窗批准。不宣称 M2/验收变化；D1–D9 仍未决。

> **2026-12-29 R129/R130/R131 事实同步（docs-only）**：R127–R130 已入 main（`f0c8ac2`/`434805e`/`6568c9f`/`96e31f1`，见下方 Round 127–130 条目）；R131（本批，基线 `96e31f1`，待 ff-only 入 main，hash 待本批提交后确定）集成 Q82–Q87（发布卫生审计/`sdk/docs/onfix_1063667.html` 两处 CSRF token 掩码/发布手册与 Q86 实跑校验/Q87 手册更新/SDK tools 镜像审计）并修复 2 篇剩余 notes 漂移（`xmnpu-p1-sdk-sync-20261225-layernorm.md`、`xmnpu-p1-sdk-sync-20261225-negabs-layouts.md`，root↔SDK 同字节）。手册见 `notes/xmnpu-v1-release-runbook.md`（Q87 更新；Q86 校验 `notes/xmnpu-v1-release-runbook-validation.md`）。本批不改代码/验收判定/阈值/guard/默认行为。证据分发当前状态（D7 未批准前默认）：证据目录默认 gitignored，最小归档/核验清单见 `notes/xmnpu-v1-evidence-archive-proposal.md`（Q80 提案，**非已归档**）。QA 运行器 `artifacts/xmnpu/qa/run_local_tests.py` 当前仍为未跟踪本地文件（Q73 仅方案未实施）；当前本地 QA 为 30/30（R128+）。未决事项 D1–D9 见 `notes/xmnpu-v1-release-decision-brief.md`。B 类 `test_xmnpu_reduce_anyd_optin.py` 与 C 类 `tools/npu`/`tools/fsr412` 仍待用户/lead 决策（本批不纳入）。

> R119 同步仅做事实更新：纳入 AB2b-W3（非线性哨兵）+ Q46/Q47/Q48/Q49/Q50/Q51（9 提交；guard 合同冲突保留 AB2a/Probe-A/B8/M8N/W2/W3 全部合同与旧 waived 数）。W3 单窗 PASS（20261229_020500，exit 0 attempts=1；`both_shift_plus1` H1 确认，row0=(2,4) row1=(4,12) (L,R)=(4,3)；out[0:4096]==expected，rows2..7 未判定；boot_id/清理正常；runner sha `6cccfb7a…` 仅记录，G1 仍在）。**W3 PASS ≠ 生产可用 ≠ Gate M2；M8N 为探针专用/opt-in 生产替代候选（非生产默认，通用 GEMM 默认 Route A；Q105/Q110/Q111）；C8/f00-f10/C box>1 仍阻塞；不改变 M2 未达成/验收 3 PARTIAL/验收 4 PARTIAL。**
> R120 同步仅做事实更新：纳入 AB2b-W4a（dispatch=8、K=1、B box8）主机实现、Q53 单窗前独立安全审计与设备唯一单窗结果（按序 cherry-pick `5965ffb`→`8cfcbb0`→`e8d6391`→`fe37512`，无冲突）。W4a 单窗 PASS（`20261229_031000`，exit 0，attempts=1、无重试/无变体切换；`classification=h1_exact`，H1 全 8 行 16384B 逐字节 == expected，`out_full_sha256=66878cb4fcf7f42de1a594bf66d2b97fc77cc1bd937b3c1c59b07b232c3c44f2`，cleanup ok、无 FROZEN；runner SHA 门锁内 fail-closed，runner `6cccfb7a…` 锁内 `sha256sum` 比对（`remote_runner_sha_ok=true`/`recorded_only=false`；单一 pin，升级须同步更新））。Q53 审计有条件批准、无 P0；P1 残余（d=7 14336B OOB 读、`device_health` 无型号/版本）与 P2 三项非阻断（91/92/93 未回显 RUNNER_RC 标签误导、`classify_output` 死参数、健康/boot_id 负例未落测试）待后续修复。Q54 复核无 P0/P1（证据 8 文件+静态产物 6 文件全对、out.bin 独立主机复算逐位一致；低-1 归档路径已在 W4a 笔记 §10 补注主仓归档目录；低-2 静态产物 `device_verified=false`/plan "device NOT RUN" 为跑前态、非矛盾）。**W4a PASS ≠ 生产可用 ≠ Gate M2；M8N 为探针专用/opt-in 生产替代候选（非生产默认，通用 GEMM 默认 Route A；Q105/Q110/Q111）；W3 PASS/W2 FAIL（负语义）/C8 仍阻塞；f00-f10/C box>1/K=8（W4b）未解；不改变 M2 未达成/验收 3 PARTIAL/验收 4 PARTIAL。** 详见 `notes/xmnpu-toolchain-status.md` §174 与 `notes/xmnpu-p2-ab2b-w4a-safety-audit.md`、`notes/xmnpu-p2-ab2b-w4a-result-audit.md`。
> R115 性能状态保持不变（仅协议验证，非验收 3 PASS）：mnist R1c runner base-vs-base 单窗协议验证（`notes/xmnpu-v1-perf-ab-mnist.md`）；googlenet f16 tileir off/on 单窗（8 runs 全 exit0、输出 sha 相同；timed n=3 中位 total off 4658.4ms vs on 4705.6ms，+1.01%，范围重叠、未控频，不构成退化/提升或验收 3 PASS，`notes/xmnpu-v1-perf-ab-googlenet.md`）。**不宣称验收 3 完成、不宣称验收通过/发布就绪**。
> R121 同步仅做事实更新：纳入 AB2b-W4a Q53-P2 修复（前置失败标签与 `RUNNER_RC` 回显、死参数清理、W4a/runner 单测 34→46）、W4b 离线设计结论（**不建议 W4b-full**；按 H1 下 d≥1 越 8 行 tensor，d=7 读 14336B 超，无安全 oracle；M8N 为探针专用/opt-in 生产替代候选（非生产默认，通用 GEMM 默认 Route A；Q105/Q110/Q111）；W4b-lite 仅可选探针）与 Q55 字段假设（B box8 f00=0x10 已设备验证，f00/f10 语义未解码，C box>1 零样本，dispatch 行偏移有 W3/W4a 支持但泛化未证，H0 否证、H1/H3 待证）。W4b-full 不建议；M8N 为探针专用/opt-in 生产替代候选（非生产默认，通用 GEMM 默认 Route A；Q105/Q110/Q111）；W4a 仅单窗受控探针，Gate M2 未达成、验收 3/4 仍 PARTIAL；本轮未触设备、未改阈值/判定/waiver。详见 `notes/xmnpu-toolchain-status.md` §175 与 `notes/xmnpu-p3-sdk-sync-20261229-r121.md`。

> **Round 127（2026-12-29，本地集成 / 本轮未触设备）事实更新**：在 R126（`6a118e5`）基线上集成 Q66/Q67/Q68/beam M8N 方案/ds flatten+batch 工具/Q69（6 提交无冲突）：Q66 flatten/batch 真机验证主机预审（`notes/xmnpu-p2-gemm-route-a-flatten-batch-dev-prep.md`）；Q67 R113 twin-table 只读审计（`notes/xmnpu-r113-docs-twin-table-audit.md`）；Q68 按 Q67 实施 release-notes §7 最小清理（根/SDK 镜像 `cmp` 逐字节一致，`notes/xmnpu-r113-docs-cleanup-applied.md`；仅文档/草稿清理，未改验收判定/历史事实）；beam AB2b-M8N 生产化设计方案（`notes/xmnpu-p2-m8n-production-plan.md`，设计-only/待 lead 用户决策，Route A 仍默认）；ds flatten/batch 真机验证工具+离线自测+说明（`tools/xmnpu_dev_verify_gemm_flatten_batch.py`、`tools/test_xmnpu_dev_verify_gemm_flatten_batch.py`、`notes/xmnpu-p2-gemm-route-a-flatten-batch-dev-verify.md`）；Q69 flatten/batch 工具单窗前安全审计（`notes/xmnpu-p2-gemm-route-a-flatten-batch-safety-audit.md`）。事实/边界：M8N 方案未实现/未验证，Gate M2 未达成；ds flatten/batch 工具仅主机自测/host-offline precheck 通过，**设备窗结果不写入本批（另行 R128），不得声称任何新设备 PASS/FAIL**；Q69 非设备执行授权；f00/f10/C box>1/B 窗口仍阻塞。主机回归：flatten_batch 36/36、gemm_oc_bundle 23/23、guard 214/214、run_local_tests PASS（FAILS: []）；ds host/offline precheck `--shape batch/flatten` PASS（无设备、无未跟踪产物）。详见 `notes/xmnpu-toolchain-status.md` §181 与 `notes/xmnpu-p3-sdk-sync-20261229-r127.md`。
> **Round 129（2026-12-29，本地集成 / 本轮未触设备）事实更新**：在 R128（`434805e`）基线上集成 P2-1 + Q74 + beam 评审 + Q75（4 提交无冲突：`f37a0d0`→`71cf162` P2-1 lower_graph(f32) 非量化 MatMul/Gemm fail-closed + `17cc6dd`→`4858e3d` Q74 Q70 备忘独立复核 + `711043d`→`b3637b9` beam P2-1 评审 PASS + `078f186`→`1245fef` Q75 验收 3 性能证据最终审计）。事实/边界：P2-1 仅使直接 API `lower_graph(precision='f32')` 非量化 MatMul/Gemm fail-closed（E_DTYPE），与 `compile_model/CLI` 同口径；**不新增 f32 计算路径**；既有 f16/量化/conv/Route A/AB2b 路径与 quant f32 路由不变。Q74/beam 评审无 P0/P1；P2-1 已收口；P1-1（auto/f32 需显式 `--precision f16` 产品口径）/P1-2（AGENTS 旧 ULP 措辞与 roadmap §0 Path C 不一致）仍待用户/lead 决策（本批不改 AGENTS/CLI 默认/验收口径）。Q75：验收 3 仍 **PARTIAL**（无同精度设备 A/B / 手写同图基线 / ORT GPU-xnnl），**不得写 Gate M2/M3/验收 3 达成**。不并入 Q76–Q80/Q78（R130）；Q73 runner 版本化/`xmnpu_qa_repro.py` 26→30 同步仍待裁决。主机回归：lower_graph_f32_failclosed 6/6、gemm_chunking 67/67、onnx_matmul_rank2_m 24/24、guard 214/214、p3_compat 6/6、run_local_tests 30/30 PASS（37.7s）。未触设备/未 push/未改验收判定。详见 `notes/xmnpu-toolchain-status.md` §183 与 `notes/xmnpu-p3-sdk-sync-20261229-r129.md`。
> **Round 128（2026-12-29，本地集成 / 本轮未触设备）事实更新**：在 R127（`f0c8ac2`）基线上集成 M1 + ds flatten/batch 设备单窗结果 + Q70/Q71/Q72/Q73（6 提交无冲突）：`1bef634`→`38cdf1e`（M1：`tools/xmnpu_guard.py` AB2b 探针文案（B8/M8N/W2/W3/W4a 实际设备状态）+ `tools/test_xmnpu_p2_tma_probe_m8n.py` 2 个 p3[1] 负例 + `notes/xmnpu-m8n-guard-qa-hardening.md`）；`a74e462`→`6c5b403`（ds：`notes/xmnpu-p2-gemm-route-a-flatten-batch-dev-verify-result.md`，batch 20261229_063500 + flatten C32 20261229_063600 单窗结果）；`afa7914`→`7776172`（Q70：`notes/xmnpu-p2-gemm-route-a-precision-contract-memo.md`）；`200e707`→`dfd2056`（Q71：`notes/xmnpu-p2-gemm-route-a-flatten-batch-result-review.md`）；`8e7fe2c`→`e1e702f`（Q72：`notes/xmnpu-p2-m8n-m1-review.md`）；`d717da5`→`4079952`（Q73：`notes/xmnpu-v1-local-qa-versioning-proposal.md`）。事实/边界：M1 仅 guard 文案/测试硬化与 QA 入册（不改合同名/SHA/waiver 结构/`--no-waiver`/阈值/验收口径；不解码 f00/f10；不宣称 M8N/W2/W3/W4a 生产化/新设备证据，引用既有 notes：M8N PASS 20261229_004200、W2 FAIL 20261229_011000、W3 PASS 20261229_020500、W4a PASS 20261229_031000、B8 PASS 20261228_225426）。ds 两窗 exit 0 `SINGLE-WINDOW DEV VERIFY: PASS`（runner lock/sha 门通过 `6cccfb7a…`/179896B，boot_id `26dedf3e…` 前后一致，cleanup ok/REMOTE_GONE，无 FROZEN/BLOCKED/重试/变体切换/单窗双执行）：batch `20261229_063500` B=2,M=4,K=64,N=128 Path C max_abs 0.0013804435729980469/limit 0.08001679420471192 raw 4096B/payload 2048B y.bin `bf2fe9682bcd18aeb56ac64e505a9a4b56e9e332e5dbcae80ef56895fa6aaa2c` payload `2643998130dce401b24261ade18e29383b1b029bb7adc8ac7c23182a9a29803b`；flatten C32 `20261229_063600` C=32,H=4,W=4,K=512,N=128 Path C max_abs 0.000881195068359375/limit 0.082644624710083 raw 4096B/payload 256B y.bin `fad93e8723aecfd28a3f1601779c1c10901d7e1dab0ef669a8ea88d0f32b1008` payload `1a3ac572936d0ee75457a3c7adc3bf194873b43c430337d7df3e51bf00ec9171`；**C64 未执行**。Q71 独立复核 PASS（P2：attempts 字段缺失、REMOTE_GONE 为 cleanup 断言）；Q72 复核 M1 PASS（QA 30/30）。Q70 仅决策备忘（P1-1/P1-2/P2-1 待用户/lead 裁决，本批不改 AGENTS/CLI 默认；P2-1 修复不在本批）；Q73 只出方案未实施（runner 仍 ignored、不提交 runner、不改 `.gitignore`；`tools/xmnpu_qa_repro.py` 26→30 与 runner 入库待决）。边界：单窗/非多窗统计/非性能 A/B/非生产化/未达 Gate M2/验收 3 仍 PARTIAL；P1-1/P1-2 未决；C64/K≥8177/M2 等限制保留；不并入 R129 `f37a0d0`/`17cc6dd`/beam 评审/Q75。未触设备/未 push/未改验收判定。详见 `notes/xmnpu-toolchain-status.md` §182 与 `notes/xmnpu-p3-sdk-sync-20261229-r128.md`。


> **Round 126（2026-12-29，本地集成 / 本轮未触设备）事实更新**：在 R125（`a3abcc0`）基线上集成 Q64/Q65（2 提交无冲突）：Q64（`tools/test_xmnpu_gemm_oc_flatten_batch.py` 34/34 + `notes/xmnpu-p2-gemm-oc-flatten-batch-tests.md`）补齐 Route A stock GEMM OC>64 flatten/batch 主机 interpret/bundle/guard 数值测试（不改生产代码/guard/合同）；Q65 独立复核 PASS（`notes/xmnpu-p2-gemm-oc-flatten-batch-review.md`，无 P0/P1，P2：未声明累加顺序、flatten N>1 负例诊断未测）。事实：flatten（rank-4 NCHW→Reshape→MatMul，N=128，OC=64/32）宽填充 W=19/pad=1 max_abs 0.000361/0.000274，OC≤64 对照 W=4；batch 3D OC>64 W=16/pad=B 4 变体 max_abs 0.000114–0.000246，OC≤64 对照 W=1；guard 未削弱。边界：**flatten/batch 真机执行尚未验证，不宣称 device proven**；R125 已有一条 rank-2 `M=4,K=256,N=128` 单窗 PASS（不扩展为 flatten/batch 真机证明）；不写 Gate M2/验收达成；不改旧历史事实。主机回归：flatten_batch 34/34、gemm_oc_bundle 23/23、gemm_chunking 67/67、guard 214/214、run_local_tests 26/26 PASS（35.7s）。详见 `notes/xmnpu-toolchain-status.md` §180 与 `notes/xmnpu-p3-sdk-sync-20261229-r126.md`。

> **Round 125（2026-12-29，本地集成 / 本轮未触设备）事实更新**：在 R124（`6a338cd`）基线上集成 Route A stock GEMM OC>64 真机单窗复核链（Q62/Q63/ds，4 提交无冲突）：Q62 复核（`notes/xmnpu-p2-gemm-route-a-oc-guard-review.md`，PASS/无 P0P1，P2 flatten/batch 数值用例缺口）；ds 工具/测试/说明（`tools/xmnpu_dev_verify_gemm_oc.py`、`tools/test_xmnpu_dev_verify_gemm_oc.py`、`notes/xmnpu-p2-gemm-route-a-oc-dev-verify.md`）；单窗结果（`notes/xmnpu-p2-gemm-route-a-oc-dev-verify-result.md`）；Q63 复核（`notes/xmnpu-p2-gemm-route-a-oc-dev-verify-review.md`，PASS）。**当前状态（新增，不重写 R124 历史“仅主机”表述）**：20261229_070000 唯一单窗 PASS：`M=4,K=256,N=128` f16 Route A stock conv 路径（Q61 OC>64 宽填充 W=16）真机单次执行；runner lock/sha 门通过（`6cccfb7a…`/179896B）、boot_id 前后一致、cleanup ok、无 FROZEN/BLOCKED；y.bin 4096B sha `cb417440…`、payload `f36e645d…`；Path C limit `0.086696`，设备 vs f32 逻辑参考 `max_abs=0.001363754`，vs f16 操作数参考 `max_abs=0.000816106`；严格 ULP 诊断 `max=64/>1=97/>2=57`（不达 ≤1–2 ULP，仅诊断口径，不得当验收通过）。证据归档主仓 `artifacts/xmnpu/qa/gemm_oc_dev_verify_20261229_070000/`。边界：仅单形状真机证明；flatten/batch OC>64 数值/真机验证待 Q64/后续；K≥8177 split-K 未实现；Route A P1-1/P1-2 仍待用户/lead 裁决，本批只写文档不改代码/默认值/验收；不得宣称 Gate M2/通用 GEMM/生产化完成。主机回归：dev_verify 18/18、gemm_oc_bundle 23/23、guard 214/214、run_local_tests 26/26 PASS（35.5s）；host/offline precheck PASS。详见 `notes/xmnpu-toolchain-status.md` §179 与 `notes/xmnpu-p3-sdk-sync-20261229-r125.md`。

> **Round 124（2026-12-29，本地集成 / host-only）事实更新**：集成 Q60（`notes/xmnpu-p2-gemm-route-a-shape-matrix.md`，Route A f16 conv GEMM 主机形状覆盖矩阵与边界）+ Q61（`tools/xmnpu_lowering.py` `_emit_gemm_stock_conv`：OC>64 时输入宽度零填充到 align16 后 stock conv 跑物理宽再 `copy2d` 切回逻辑列；OC≤64 字节不变；超 smem/非方核回落 convgen；`tools/test_xmnpu_gemm_oc_bundle.py` 23/23；`notes/xmnpu-p2-gemm-route-a-oc-guard-fix.md`）。Q60 发现 stock Route A GEMM 在 `OC=align16(N)>64`（OW=1）触发 bundle guard 失败（E_CONV_GEOMETRY/E_BUNDLE）但数值 interpret 仍 PASS；K=8176 接受、K>=8177 拒绝（split-K 未实现）。Q61 仅 host lowering 修复，**不放宽 guard/waiver/几何约束**。**仅主机仿真，W=1→16 stock 路径尚无真机具体 GEMM 形状验证，不得宣称 device proven/生产化完成/M2 达成**。Route A P1-1/P1-2 口径仍待用户/lead 决策，本批不改验收/`AGENTS.md`/roadmap。主机回归 23/23+67/67+24/24+214/214+17/17+QA 26/26 PASS（35.4s）。详见 `notes/xmnpu-toolchain-status.md` §178 与 `notes/xmnpu-p3-sdk-sync-20261229-r124.md`。

> **Round 123（2026-12-29，本地集成 / host-only）事实更新**：集成 Q58（`notes/xmnpu-p2-qlinearmatmul-int8-audit.md`，QLinearMatMul/int8 MatMul 路由与覆盖审计）+ Q59（`tools/xmnpu_int8_ops.py` `_build_qmm` per-row/non-scalar `a_scale/a_zp` fail-closed `E_INT8_OP_UNSUPPORTED`；`tools/test_xmnpu_int8_qmm.py` 9/9；`notes/xmnpu-int8-qmm-ascale-failclosed.md`）。Q58 P1（per-row a_scale 编译静默近似）同批由 Q59 fail-closed 收口（**非实现 per-row 编译**）；标量 `[]`/`[1]`/`[1,1]`/等价标量放行；`b_scale` per-channel、importer 语义路由、数值语义未变；仓内 prepared 两条 int8 模型均标量 a_scale，验收 1 不受影响；per-row a_scale/a_zp 编译路径仍未实现，不得宣称已支持。主机回归 9/9+16/16+3/3+6/6+QA 26/26 PASS（35.4s）。详见 `notes/xmnpu-toolchain-status.md` §177 与 `notes/xmnpu-p3-sdk-sync-20261229-r123.md`。

> R122 同步仅做事实更新：纳入 Q56（`notes/xmnpu-p2-ab2b-production-gap-refresh.md`，AB2b 生产化差距刷新）与 Q57（`notes/xmnpu-p2-gemm-route-a-host-audit.md`，Route A f16 conv GEMM 主机覆盖/差距审计）两篇主机/离线只读审计笔记（不纳入 M2/M3/验收 3 或发布就绪结论）。Q57 P1-1/P1-2 仅文档说明（不改代码/CLI 默认值）：当前 Route A f32 MatMul 走 CLI 需显式 `--precision f16`（默认 auto/f32 会 exit 3 且诊断清晰）；f16 GEMM route 数值契约采用 Path C 声明的 `atol/rtol=2e-2`（与既有无冲突，不改写旧历史事实/验收判定）。ULP/验收口径仍以 `notes/xmnpu-v1-acceptance.md` 与 `notes/xmnpu-general-compiler-roadmap.md` §0 为准。详见 `notes/xmnpu-toolchain-status.md` §176 与 `notes/xmnpu-p3-sdk-sync-20261229-r122.md`。

> **发布批准状态与待用户裁决事项未变**（仍为草案，未获最终发布批准；裁决项见 §6）。

## 1. 一句话定位与范围

在小米平板 9 Pro Max（玄戒 O3 / `yingtian`，VeriSilicon VIP9000 + 自研 `libxnumd`/`libxnnl`）上，
输入 ONNX（opset 13–17 子集、**静态 shape**），经图编译器生成 `.mida` plan/ELF 并由真机 runner 执行的
通用 AI 编译器，交付 `xmnpu_compile` CLI + Python API。

**支持（v1.0 口径内）**：
- 推理精度 f32/f16；量化 i8/u8/fp8（per-tensor / per-axis 对称，zp=0）。
- 算子族：通用 Conv 族（stride/dilation/group/depthwise、非方核受 stock 约束）、GEMM/MatMul、
  广播逐点（Add/Sub/Mul/Min/Max）、Reduce、Softmax、LayerNorm、BatchNormalization、
  布局搬运（Transpose/Concat/Pad/Split/Gather/Slice）、Resize、QuantizeLinear/DequantizeLinear、Cast。
- 缺算子/形状时清晰诊断（`E_UNSUPPORTED_OP`/`E_LOWERING` 等）而非崩溃。

**不支持（roadmap §0 非目标，v1.0 以外）**：训练/反向、任意动态 shape、控制流算子（If/Loop/Scan）、
多 NPU 并行、4K 实时性能。

## 2. 交付物清单

| 交付物 | 路径 | 状态 |
|---|---|---|
| CLI + Python API | `tools/xmnpu_compile.py` | 已交付（P0 骨架，含诊断框架） |
| 图编译器 | `tools/xmnpu_graph_compiler.py`（JSON IR→plan，numpy `interpret` 参考） | 已交付 |
| ONNX 前端 | `tools/xmnpu_onnx_min.py`（子集）+ `tools/xmnpu_onnx_importer.py`（shape/type 推导、广播、常量、算子分解） | 已交付（子集口径） |
| 内核库/后端 | `tools/xmnpu_kernels_*.py`（tile/alu/param/cvt/quant/elem）、`tools/npu/`（xnnl 源码）、`tools/fsr4/`（FSR4 参考与前置/后置） | 已交付 |
| P2 生成式 tile 内核 | tileir 后端 | **部分**：仅覆盖 googlenet 1.08–1.57% 节点；GEMM/Transpose/通用 Conv 生成 MISSING（M2 未达）；候选 A TMA 探针仅最小组合（见 §3/§4） |
| P3 图优化/内存/调度 | memplan（自动内存规划）、自动分段、R2 `--reuse-stream`/R2M `--frames`/R1c cache-flush | **部分**：异步流水/常驻 runner 未交付 |
| 模型库 | `models/`（23 个 ONNX：15 f16 + 2 int8 + 5 合成非 CNN + 1 非目标 tinyyolov3）；`models/prepared/` 被 gitignore，需 `models/download_models.py` / `export_noncnn_models.py` 获取 | 已交付（模型文件不随仓分发） |
| SDK | `sdk/xmnpu/`（git tracked **910 文件 / 22,565,386 B**，R112/main `3305dde` 实测 `tools/xmnpu_doc_counts.py --json`；worktree du 22,610,674 B ≈ tracked 字节；**主工作区 du 301,049,159 B / ~291M**，其中 ~267M 为未跟踪 `artifacts/`（fsr402_scale 参考 npz、kernels.pkl 等，gitignore 不随仓分发）；AGENTS.md 体积控制目标 274MB 针对 SDK 快照口径）；`sdk/npu/`（FSR4 Lite 交付，worktree 1.3M / 主工作区 105M） | 逐轮同步，**非单一快照**，最终签收待 lead |
| 文档入口 | 根 `README.md`、`docs/final-report.md`、`notes/xmnpu-toolchain-status.md`、`notes/xmnpu-v1-acceptance.md`、`notes/xmnpu-general-compiler-roadmap.md`、`notes/xmnpu-v1-release-readiness-checklist.md`（Q29）、`notes/xmnpu-qa-reproducibility.md`（Q28 §9）、`sdk/xmnpu/README.md` + `CHANGELOG.md` | 已交付 |

## 3. 验收状态矩阵（roadmap §0 / acceptance §0 口径）

| 项 | 状态 | 证据与数字 | 缺口 |
|---|---|---|---|
| 验收 1：≥15 真实模型编译+真机 | **PASS** | 15 f16 模型 2026-12-28 真机 **15/15 PASS**（基线 main `260e716`，证据提交 `ba8f929`，16:20:04–16:30:22，`notes/xmnpu-p4-device-rerun-20261228.md`）；2 int8 整模型 diff=0/max_abs=0（2026-12-23，`models/reports/e2e_evidence_20261223/`）；真实模型合计 **17=15 f16+2 int8**；5 合成非 CNN 单列；tinyyolov3 非目标（Loop→`E_UNSUPPORTED_OP`） | 复跑 JSON 在 `artifacts/`（gitignore 未提交）；复跑仅覆盖 15 f16，不含 int8/合成 |
| 验收 2：浮点容差 | **PASS（Path C 口径）** | 声明 atol/rtol（默认 0.02/0.02；mobilenetv2 0.05、candy/mosaic 0.6 特例）；15 f16 fail_count=0；FSR4 1080p R2/R1c 14/14 逐位；int8 逐位一致；非 CNN 真机 5/5（0.02/0.02）。Path C 为用户 2026-12-28 裁定（m27439 授权） | strict ≤2 ULP 仅诊断且**全量 Fail**（Path A 列 v1.x）；**AGENTS.md:14/:79 已按用户 m06165 批准统一 Path C（严格 ≤2 ULP 仅诊断参考）** |
| 验收 3：性能不退化于手写 FSR4 链 | **PARTIAL** | 1080p 自动 62 段 R2/R2M/R1c 真机 14/14；默认 memplan **4.11×**（6,093.2→1,482.3 MB，新默认真机抽验 6/6 PASS）；ORT CPU 单线程 f32 基线 23/23 ok（仅诊断）；`models/reports/p4_bench.json` 15 模型 plan 88,092,436 B / nodes 147,889；**D3 同精度 A/B 单窗完成**（Q139 runbook/ds `9b67a7f`：googlenet f16 tileir off/on，n=3/臂，median total +3.03% 噪声级、pair 符号不一致、输出 sha 全同/max_abs 4.99e-4/6ULP；tileir 57 ops/1.08% 节点；单窗/ambient 不控频） | **仍缺**手写 FSR4 链同图同精度可复现基线、ORT GPU/xnnl 基线；单窗 A/B 不足以改判；**验收 3 维持 PARTIAL**（D3/D5 已接受） |
| 验收 4：通用性/诊断 | **PARTIAL（覆盖子集内 PASS）** | 23 模型注册表/e2e/CI（e2e 29/29、registry 5/5）；robustness 40/40（25 定向负例+15 fuzz，seed 0x584D4E5055）；tinyyolov3 Loop 清晰报 `E_UNSUPPORTED_OP` | 通用 GEMM/Scatter 缺口仍在；P2 生成式覆盖不全；fuzz 仅 ONNX 变异 |

**15 个 f16 模型真机结果（12-28 复跑，全部 device pass / fail_count=0；容差除标注外均 0.02/0.02）**：

| 模型 | plan sha（前 12） | max_abs | 备注 |
|---|---|---|---|
| mnist | 5c650c473905 | 0.00485 | M1 |
| super_resolution | baa804278ab7 | 0.00194 | M1 |
| mobilenetv2 | 04a6102f86d8 | 0.04037 | 容差 0.05 特例；M1 |
| squeezenet11 | 8629fa11a099 | 0.01915 | M1 |
| resnet18_v2 | 1c7db427d821 | 0.01483 | M1 |
| densenet121 | 74a6edaf405d | 0.02355 | tileir |
| emotion_ferplus | feb347374a09 | 0.00165 | |
| tinyyolov2 | ba3db60e8170 | 0.01515 | |
| googlenet | b89729e87660 | 0.00050 | tileir |
| inceptionv1 | 9238118531d4 | 0.00022 | |
| ultraface_rfb320 | cfb7fb4fdb1c | 0.00089 | |
| candy | b17438ef52bb | 0.5657 | 容差 0.6 特例 |
| mosaic | d47526afd83c | 1.044 | 容差 0.6 特例 |
| shufflenetv2 | dca6d03becca | 0.03540 | |
| efficientnet_lite4 | 38d3cee17c5f | 0.00044 | |

**2 个 int8 整模型（2026-12-23）**：mobilenetv2_int8（plan 113,337,583 B）、shufflenetv2_int8（plan 47,400,113 B）；diff=0 / max_abs=0 / attempts=1 / retry=false。
**5 个合成非 CNN**（单列，不计入真实模型验收）：attn_pool、embedding_lookup、mlp_tabular、seq_tagging_mlp（max_ulp 16 仅诊断）、wide_deep_rec（max_ulp 119 仅诊断）。
**1 个非目标**：tinyyolov3（local fail，Loop→`E_UNSUPPORTED_OP`，清晰诊断）。

**Gate 状态**：
- **M0 PASS**（规格冻结、IRv2、CLI 骨架、模型语料、ISA 缺口表）。
- **M1 PASS（5/5）**：12-28 复跑 M1 五模型（mnist/super_resolution/mobilenetv2/squeezenet11/resnet18_v2）全 PASS。
- **M2 未达**：GEMM/Transpose/通用 Conv 生成 MISSING；仅单 kernel 探针 0.82ms vs 手写 0.91ms≈0.90×（非门禁）；TMA-in-loop FAIL 冻结（B box8 阻塞，`ab2b_blocked=true`；R111 `23c6441` 真机调研维持阻塞）。候选 A（P2-TMA-Probe-A）真机单窗 PASS（2026-12-28 20:21:52，`notes/xmnpu-p2-tma-probe-a.md`）**仅证明「3 描述符 B box rows=2 + dispatch=1」最小组合**，AB2b/B box8 仍阻塞，**不构成 M2 达成，不得泛化为 device proven**。
- **M3 部分达成**：1080p 真机+自动分段达成；memplan 4.11×≥2× 按当前口径达成（§1.3 快照 1.67×<2× 口径冲突，以 §0 为准）；regions 5.03× 真机 FAIL 默认关闭不计验收；常驻 runner 未做。
- **M4 项1 PASS、项2/3/4 PARTIAL**：项2 缺同精度 A/B 与 GPU/xnnl 基线；项3 fuzz 仅 ONNX 变异；项4 SDK 逐轮同步非单一快照、最终签收待 lead。

**主机测试数字（R112 主机回归，`notes/xmnpu-p3-sdk-sync-20261228-r112.md` §2，主机/离线，未触设备）**：本地 QA **26/26 PASS**（35.6s，FAILS:[]）；`test_xmnpu_guard.py` **214/214**（11.8s）；`test_xmnpu_preflight.py` **65/65**（当前口径）；候选 A `test_xmnpu_p2_tma_probe_a.py` **17/17** + `test_xmnpu_p2_tma_probe_a_run.py` **12/12** + `test_xmnpu_p2_gemm_ab2.py` **269/269**；QA 夹具预检 `test_xmnpu_qa_repro.py --smoke-main-repo` **44/44**。历史记录（R109 集成）：Q16 maxmin 80/80、Q17 softmax axis=2 32/32 + softmax 25/25。

## 4. 已知限制与风险

1. **性能 A/B 未达成验收 3**：Q22 同精度设备 A/B 协议（`git show 83c9905:notes/xmnpu-v1-perf-ab-protocol.md`）为设计稿；R115 仅补齐主机准备/协议验证记录（mnist R1c runner base-vs-base 单窗；googlenet f16 tileir off/on 单窗 8 runs 全 exit0、输出 sha 相同、timed n=3 中位 total off 4658.4ms vs on 4705.6ms +1.01%、范围重叠、未控频）。这些**不构成回归/提升结论，也不构成验收 3 PASS**；受控 before/after 同精度 A/B 仍未执行，验收 3 仍 PARTIAL。
2. **手写 FSR4 链无同图同精度基线**：方案 B 仅诊断（XFG4 540x960 31 ops 8.801 GMAC/帧等历史数据，NBG/TIM-VX 在 O3 不可执行）。
3. **ORT GPU / xnnl 基线缺失**：ORT CPU f32 与设备 f16 不可直接相除算加速比；缺 ORT GPU/xnnl 基线。
4. **e2e timing/iters 透传状态**：Q25（main `3ad1cb4` / `51ac5db`）已为 `tools/xmnpu_e2e_model.py` 增加安全 `--runner-*` 透传（含 `--runner-timing/--runner-iters` 等 6 个 flag，校验与追加见 `tools/xmnpu_e2e_model.py:2457-2517`/`:3768-3782`）；A/B 计时可经 e2e device 模式透传。`xmnpu_p4_queue.py` 仍不透传 `--timing/--iters`（仅记录 `runner_args_tail`）；Q23 `tools/xmnpu_perf_ab.py` 仍为 host-only 报告工具（不接入 e2e/p4_queue 执行）。
5. **host-only 分支未真机验证**：Q21 盘点（`git show ab50f39:notes/xmnpu-host-only-device-verify-audit.md`）9 个分支中仅部分有设备路径；12-28 复跑基线 `260e716` 不含这些分支的设备语义。
6. **TMA B box8 阻塞 / 候选 A 仅最小组合**：`ab2b_blocked=true`——无 3 描述符样本证据、f00/f10 未解码、AINR 样本不可审计（R111 `23c6441` 真机调研维持阻塞）。候选 A（P2-TMA-Probe-A）真机单窗 PASS（2026-12-28 20:21:52，`notes/xmnpu-p2-tma-probe-a.md`）**仅证明「3 描述符 B box rows=2 + dispatch=1」最小组合**；其真机证据在 gitignore 的 `artifacts/` 且来自源提交 `ed1b6a5` 记录（本轮未复跑），**不得写 M2 达成或泛化 device proven**。
7. **设备安全红线**（AGENTS.md §2）：仅软件 root（KernelSU）、BL 锁定；**重启即丢 root**；真机操作必须持 `.devlock` 锁 + `timeout` + 最小规模单次执行；禁止动系统分区。
8. **代码批次已全部合入（截至 R115）**：R109–R115 均已合入 main（R112=`3305dde`，R113/R114 已合入，R115 本批 ff 集成，见 §7）；GEMM 扩形内容已经 R111 `b4c18f0` 集成（`ds/p2-gemm-shapes@6ca16ad` 分支冗余）。剩余为待用户裁决与设备窗口事项（§6）。
9. **strict ≤2 ULP 全量 Fail**（明确为诊断指标，非验收门禁）。
10. **不随仓分发内容 / QA 夹具复现限制**：`models/prepared/`、`artifacts/`、`rom/`、`nx/out/`、NDK 均 gitignore；复现需按 README 指引重新获取。本地 QA 26/26 依赖 gitignore 的 `artifacts/` 夹具，干净检出不可复现（Q26 实测 MISS）；Q28 新增 `tools/xmnpu_qa_repro.py` 只读预检 11 项夹具依赖（`notes/xmnpu-qa-reproducibility.md` §9），仅检查/提示，不替代真实 QA 运行、不提交夹具。
11. **SDK 非单一快照**：逐轮同步（R112/main `3305dde` tracked 910 文件 / 22,565,386 B；R115 同步后计数见 `notes/xmnpu-p3-sdk-sync-20261228-r115.md`，commit 前实测）。Q33 dry-run 发现并在 R115 补齐的镜像滞后：`sdk/xmnpu/tools/xmnpu_compile.py`、`xmnpu_lowering.py`（b67f330 reduce_anyd opt-in）、4 个测试（a2355e1 测试卫生）及 3 篇缺失笔记（`xmnpu-p2-reduce-anyd-optin.md`、`xmnpu-p2-tma-loop-decision.md`、`xmnpu-p4-device-rerun-20261228.md`，最后一篇被本草案引为验收 1 证据）；补齐后仍为逐轮同步快照，最终签收待 lead。
12. **常驻/异步 runner 未做**：P3 异步流水/常驻 runner 未交付（验收 3 / Gate M3 因此 PARTIAL）；memplan 4.11× 为当前口径抽验。
13. **M2 生成覆盖不全**：GEMM/Transpose/通用 Conv 生成 MISSING；P2 生成式 tile 内核仅覆盖 googlenet 1.08–1.57% 节点；候选 A TMA 探针不构成生成覆盖（Gate M2 未达）。
14. **发布包/SDK dry-run（Q33）**：`notes/xmnpu-v1-release-bundle-dry-run.md`（基线 3ad1cb4，主机/离线）确认干净检出冒烟无真实代码缺陷（2 项失败为 gitignored 夹具缺失且诊断清晰）；但发现 SDK 镜像滞后 6+3（已在 R115 补齐，见 §11）、`sdk/xmnpu/tools/README.md` 与 `CHANGELOG.md` 为 payload-dumper-go 无关文件（本批不删除，仅记录待决）、golden 无生成脚本、SDK README 标题过期/无快速开始、sdk 磁盘含 ignored artifacts 使 du 口径偏大。

## 5. 复现与验证入口

**主机（无需设备）**——以当前 main 实际脚本为准：

```bash
cd "/vol1/1000/DeepSeek 工作区/小米Pad项目"
tools/mlvenv/bin/python artifacts/xmnpu/qa/run_local_tests.py      # 本地 QA 30 项（~36s）
tools/mlvenv/bin/python tools/xmnpu_conv_ops.py --check-tpl        # conv 模板 17/17
tools/mlvenv/bin/python tools/test_xmnpu_exactconv.py --full       # exactconv 仿真
tools/mlvenv/bin/python tools/test_xmnpu_dense_cvt.py --local-only # dense/quant 本地
tools/mlvenv/bin/python tools/xmnpu_compile.py models/prepared/mnist.onnx --precision f16  # CLI 烟雾
tools/mlvenv/bin/python tools/test_xmnpu_noncnn.py                 # 非 CNN 52/52
tools/mlvenv/bin/python tools/xmnpu_qa_repro.py                    # Q28 QA 夹具预检（只读检查 11 项依赖）
tools/mlvenv/bin/python tools/test_xmnpu_p2_tma_probe_a.py         # 候选 A 离线探针 17/17
tools/mlvenv/bin/python tools/test_xmnpu_p2_tma_probe_a_run.py     # 候选 A 单窗 runner 离线测试 12/12
```

注意：`artifacts/` 与 `models/prepared/` 被 gitignore，仅存在于主工作区；worktree 中需先运行
`models/download_models.py` 获取模型。CI 自包含 21 项见 `.github/workflows/xmnpu-local-ci.yml`。

**真机流程（尚未执行；必须先 lead GO + 持锁 + timeout）**：

```bash
bash artifacts/xmnpu/qa/run_device_smoke.sh        # 自动持锁冒烟 18 项
tools/mlvenv/bin/python tools/test_xmnpu_onnx_qconv.py  # 自动持锁+push+su
```

安全前提：设备可用且 root 有效（重启后先确认 `su -c id`）；所有 NPU 运行持
`/data/local/tmp/fsr4_npu/.devlock` 排他锁；只写 `/data/local/tmp/fsr4_npu` 与 `/tmp`。

**SDK 与证据查看**：
- SDK 状态：`sdk/xmnpu/README.md`（顶部状态块）+ `sdk/xmnpu/CHANGELOG.md`（逐轮记录）。
- 验收矩阵：`git show c9c55c7:notes/xmnpu-v1-release-matrix.md`（Q20）；`notes/xmnpu-v1-acceptance.md`（main 当前版，§0 为当前口径，§1–§5 为历史快照）。
- 发布就绪清单（Q29）：`notes/xmnpu-v1-release-readiness-checklist.md`；QA 可复现性（Q28）：`notes/xmnpu-qa-reproducibility.md` §9。
- 候选 A：`notes/xmnpu-p2-tma-probe-a.md`；R112 同步记录：`notes/xmnpu-p3-sdk-sync-20261228-r112.md`。
- 12-28 复跑：`notes/xmnpu-p4-device-rerun-20261228.md`；模型报告 `models/reports/m1_*.json`、`models/reports/p4_bench.json`。
- 性能协议/工具：`git show 83c9905:notes/xmnpu-v1-perf-ab-protocol.md`、`git show 66018fa:notes/xmnpu-perf-ab-tool.md`。

## 6. 发布决策清单（需要 lead/用户确认）

1. **性能基线口径**：Q22 方案 A（同设备同精度优化前后真机 A/B，推荐主门禁）/ B（手写 FSR4 链参考，仅诊断）/ C（ORT CPU/GPU、xnnl，仅诊断）——需选定并授权真机窗口。**仍待裁决**（验收 3 PARTIAL 根因）。
2. **频点策略**：A/B 计时需固定频点（如 SetDefaultPerformance/`/dev/npu_freq_qos_min` 临时可回退测试），策略需裁决。**仍待裁决**。
3. **是否接受 PARTIAL 状态发布 v1.0**：M2 未达、M3 部分、M4 项 2–4 PARTIAL——是否按"f16 CNN 子集 + int8 mobile/shuffle 整图 + FSR4 专用全链"口径放行 v1.0，或先补哪些项。**仍待裁决**。
4. **Path C 与 AGENTS 浮点措辞统一**：AGENTS.md:14/:78 仍写"浮点 ≤1–2 ULP"，需同步为 Path C 口径（改文件需用户授权）。**仍待授权**。
5. **真机窗口授权**：GEMM 扩形内容已经 R111 集成，但小形状真机验证窗口仍待授权；rowfallback GC wrapper（`ice/p2-rowfallback`，可行性中，GC wrapper 本体 NOT RUN）仍待。**仍待授权**。
6. **12-28 复跑 JSON 证据归档**：是否将复跑 JSON 提交到 `models/reports/`（当前在 gitignore 的 `artifacts/`）。**仍待裁决**。
7. **tinyyolov3 归属**：确认其"非目标"归类（Loop 控制流，roadmap 非目标）。**仍待确认**。
8. **R110 待集成批次范围**：已解决——R110/R111/R112 均已合入 main `3305dde`（见 §7），无待集成代码批次。

## 7. 批次索引与合入状态（R109–R117）

以下批次均已合入 main（已用 `git merge-base --is-ancestor` 逐项核验，非猜测）：R109–R112 位于 `3305dde`；R113/R114/R115 其后合入，批次 tip 依次为 `fd551b8`/`3ad1cb4`/`52bde77`；R116/R117 当时为 worktree 本地集成，其集成提交现均已 IN-main。R118–R126 已集成入 main（当前 main tip `6a118e5`），事实见文首同步注，本节不展开。

**R109（cherry-pick 集成，内容已在 main）**：`qwen/maxmin-ncl1d@9b79ceb`→`a0135b8`、`qwen/softmax-ncl-axis2@4ca4125`→`748711b`、`ice/p2-codegen-audit@9e941e4`→`da680a5`、`ice/p2-rowfallback@bb0a55b`→`7243d2a`、`ice/p2-tma-fields@6d1d8e6`→`3b5965b`+`1913df8`、`ice/p3-runner-audit@86d3f3f`→`25a3872`。

**R110 批次（7 提交，原 `ice/batch-r110`，均 IN-main）**：

| 提交 | 内容 |
|---|---|
| `adcc5a8` | Q18 rank-3 NCL [N,C,L] LayerNormalization 主机 lowering |
| `88e6f80` | Q19 preflight reuse_fd_budget=0 语义对齐 |
| `9697c0b` | P3 runner 预检与自动分段契约测试 |
| `d77bbc3` | Q20 发布验收证据矩阵 |
| `35ae838` | Q21 host-only 分支真机执行路径盘点 |
| `3cea7da` | Q22 同精度设备性能 A/B 协议设计稿 |
| `dd544fa` | Q23 host-only 性能 A/B 报告工具 |

**R111 批次（集成提交 `70972f7`，均 IN-main）**：`b4c18f0` P2 静态 f16 GEMM/MatMul 安全扩形、诊断与预算工具；`23c6441` P2 TMA 真机调研三描述符 B box>1 证据（阻塞维持）；`a83bdf8` v1.0 发布说明草案（Q24）；`55f2e3a` Q26 文档一致性审计。

**R112 批次（6 提交，均 IN-main）**：

| 提交 | 内容 |
|---|---|
| `8a6fbfc` | 候选 A（P2-TMA-Probe-A）离线探针与静态合同 |
| `7c22673` | 候选 A 单窗 runner 与离线测试 |
| `b47ac07` | 候选 A 真机单窗通过结果记录 |
| `70de2fb` | Q28 QA 夹具预检工具 `tools/xmnpu_qa_repro.py` + 自测 |
| `e9eaeb8` | QA 可复现性笔记 §9（预检工具使用节） |
| `9ad333f` | Q29 发布就绪检查清单 |

**已集成、分支冗余**：`ds/p2-gemm-shapes@6ca16ad` 内容已经 R111 `b4c18f0` 集成；`qwen/v1-qa-repro`、`ds/p2-tma-probe-a` 内容已经 R112 集成；`qwen/v1-docs-fixes@fb623ff` 与 main `a67c175` 逐字节相同。

**R113 批次（2 源提交，均 IN-main）**：`f07d602` Q30 发布说明草案事实更新（仅本文档）→独立集成提交 `aa14473`；`57c4170` P4 dev-verify GEMM→stock 1×1 conv（主机+单窗设备记录，证据在 ignored artifacts，本轮未复跑）→独立集成提交 `600f71f`（新增 3 文件）；批次 tip `fd551b8`（R113 文档/SDK 计数同步）。

**R114 批次（1 提交，均 IN-main `3ad1cb4`）**：`80297ee` Q25 e2e 安全 runner 参数透传（`--runner-*`）→`51ac5db`（集成提交 `3ad1cb4`）。

**R115 批次（本批，基线 `3ad1cb4`）**：

| 源提交 | 内容 | 集成提交 |
|---|---|---|
| `d6b1901` | Q32 v1.0 性能 A/B 主机准备笔记（新增 `notes/xmnpu-v1-perf-ab-host-prep.md` 234 行 + 追加 `notes/xmnpu-v1-perf-ab-protocol.md` 6 行）；已含 Q31（9b95e5e，184 行 host-prep）内容，Q31 不单独 cherry-pick 以免重复/冲突 | `c894026` |
| `25faa5b` | ds mnist R1c runner base-vs-base 真机单窗协议验证（`notes/xmnpu-v1-perf-ab-mnist.md`，257 行；仅协议验证，非验收 3；证据在 ignored artifacts） | `2e3c008` |
| `87b7144` | ds googlenet f16 tileir off/on 真机单窗 A/B 协议验证（`notes/xmnpu-v1-perf-ab-googlenet.md`，182 行；8 runs 全 exit0、输出 sha 相同；timed n=3 中位 total off 4658.4ms vs on 4705.6ms，+1.01%，范围重叠、未控频；非验收 3 PASS；证据在 ignored artifacts） | `dd3f932` |
| `a131d72` | Q33 发布包/SDK 干净检出 dry-run 与一致性审计（`notes/xmnpu-v1-release-bundle-dry-run.md`，95 行；主机/离线） | `8a10425` |

本批源提交 `9772c3f`（Q29 发布就绪检查清单，148 行，基线 `6b243c9`）与 `f07d602`（Q30 发布说明草案事实更新）因内容已在 main（经 `9ad333f`/R112、`aa14473`/R113）而 skip，不重复 cherry-pick；内容事实仅在各对应轮次小节列出一次，此处保留 skip 记录以备审计追溯。

R115 文档/SDK 同步提交：见 `notes/xmnpu-p3-sdk-sync-20261228-r115.md`（本批最终 commit/ff 后补最终 HEAD）。

**R116 批次（worktree 本地集成，基线 `52bde77`；集成提交现均已 IN-main）**：

| 源提交 | 内容 | 集成提交 |
|---|---|---|
| `e5df020` | AB2b-B8 离线实现：`tools/xmnpu_p2_tma_probe_ab2b.py` / `tools/xmnpu_p2_tma_probe_ab2b_run.py` / `tools/test_xmnpu_p2_tma_probe_ab2b.py` + guard 合同登记 + 实现笔记 | `7631903` |
| `d199798` | AB2b-B8 单窗真机 PASS 证据记录（笔记补充；证据由 lead 复制在主仓 `artifacts/xmnpu/qa/ab2b_b8_evidence_20261228_225426/`，gitignored，本轮未复跑） | `311429e` |
| `2a5f1bc` | Q34 golden 复现审计：`notes/xmnpu-v1-golden-repro-audit.md`（27 npz 均由已跟踪脚本逐位复现；缺口为版本钉住/文档） | `b19e952` |
| `ce0d60a` | Q35 MiMo/超级小爱 APK 本地资产清单：`notes/xmnpu-mimo-xiaoai-assets-inventory.md`（独立研究记录） | `3106f99` |

R116 事实边界（本批）：AB2b-B8 仅记录单窗受控探针证据（B box8 下 K=8 八行参与；C row0 逐字节匹配；C row1..7 未定义；f00/f10 语义仍未解码；**M2 仍未达成**，不得扩大为通用 GEMM/生成覆盖/M2 闭环）。Q34 仅审计事实，不改变模型验收结论。Q35 为独立 MiMo 研究记录，**不纳入编译器验收结论**。

**R117 批次（worktree 本地集成，基线 `b107fd2`；集成提交现均已 IN-main）**：

| 源提交 | 内容 | 集成提交 |
|---|---|---|
| `416b47f` | Q36 端侧小爱（osbot.taiyi）VoiceAssist 入口与触发链静态分析笔记 | `16d9a09` |
| `81fc62c` | beam MiMo/Taiyi 运行时链路离线静态分析笔记 | `0d0a70b` |
| `3de9b61` | beam MiMo loader/下载/mimoVlm 深挖笔记 | `5f289b9` |
| `2c50d7a` | ds MiMo 设备状态只读核查笔记（不触发模型下载） | `a1a27be` |
| `dbbf272` | Q37 P2 TMA 生产化差距审计笔记（只读；列缺口，不改 M2/验收状态） | `9ccfb17` |
| `d3511c3` | Q38 验收 3 性能 A/B 证据审计笔记（源提交消息误标 Q34，内容为 Q38；保留原样） | `c4aaac3` |
| `302b9fe` | Q39 超级小爱/MiMo 端侧模型综合报告（整合 Q35/Q36/beam/ds） | `0132423` |

R117 事实边界（本批）：7 篇笔记均为离线研究/审计记录。MiMo 分析（Q35/Q36/beam runtime/beam loader/ds device/Q39）为独立研究，**不纳入 xmnpu 编译器验收结论**。Q37 为 P2 TMA 生产化缺口审计，**不改变 Gate M2 未达成/验收 3 PARTIAL**。Q38 确认 mnist/googlenet 两窗为协议验证（非受控 A/B；googlenet tileir off/on 差异在噪声内、未控频），**验收 3 仍 PARTIAL**；本批同步修正 e2e `--runner-*` 透传陈旧表述（docs/tools/notes）。

**R118–R129 事实补注（已入 main；R130 本批 docs-only）**：

| 批次 | main tip / 状态 | 事实（最小） |
|---|---|---|
| R118–R126 | 已入 main（见 `git log`；R126=`6a118e5`） | AB2b M8N/W2/W3/W4a 受控单窗证据与 P2 路线收敛（Route A 默认；M8N PASS 候选仅设计未实现；W2 FAIL 负语义/W4a PASS 仅单窗），Q56-Q65 主机审计/Route A OC>64 修复/单形状真机单窗等；**Gate M2 未达成，验收 3/4 仍 PARTIAL**。 |
| R127 | `f0c8ac2` | Q66/Q67/Q68/beam M8N 方案/ds flatten+batch 工具/Q69；Q68 仅文档清理；M8N 方案未实现；ds flatten/batch 工具仅主机自测/host-offline precheck，**设备窗结果不写入本批**。 |
| R128 | `434805e` | M1 guard 文案+QA 硬化（30/30）+ ds flatten/batch 设备单窗结果（batch/flatten C32 PASS；C64 未执行）+ Q70-Q73；P1-1/P1-2 待决；Q73 未实施。 |
| R129 | `6568c9f` | P2-1 lower_graph(f32) 非量化 MatMul/Gemm fail-closed + Q74 复核 + beam 评审 PASS + Q75 验收 3 审计（仍 PARTIAL）；P1-1/P1-2 仍待决；未触设备。 |
| R130 | 本批 docs-only（hash 待定） | Q76-Q81 文档/SDK/证据声明同步；不改代码/验收判定/阈值/guard/默认行为/AGENTS/roadmap；D1-D9 待用户决策。 |
| R135 | hash 待定 | Q95 窗口语义静态逆向 + P0-D-safe 单窗 PASS（h1_exact、rows2..7 零、Path C max_abs 0）+ P0-A V1 单窗 FAIL（fail-closed FROZEN、row0 garbage/nan）+ Q96/Q97 台账修正；V3 暂不批准、V2 deferred、P0-B 暂缓、W4b-lite 不运行；Q95 lo32 基址/size 由 box 推导仍 [推断]；f00/f10 未完全解码；Route A 参考不入 AB2b 验收；D1-D9 待用户；不宣称 M2/验收变化/发布就绪。 |

**待用户裁决与设备窗口事项**（见 §6）：受控同精度性能 A/B 真机窗口与口径（验收 3 仍 PARTIAL）、频点策略、AGENTS.md:14/:78 ULP 措辞统一授权、复跑/候选 A/AB2b-B8/性能证据归档、tinyyolov3 归属确认、SDK 6+3 镜像滞后已在 R115 补齐后的最终签收、`sdk/xmnpu/tools/README.md` 与 `CHANGELOG.md`（payload-dumper-go 无关文件）是否移除。候选 A / AB2b-B8 / Q32-Q33 / mnist+googlenet 协议验证均为受限证据：不触设备复跑，不得写 device proven。

---
_草案生成：2026-12-28，Q30（local-qwen4-release-notes-update），worktree `qwen/v1-release-notes-update`，基于 main `3305dde`（Round112）。R115 事实同步：2026-12-28（ice-batch-r115，主机/离线，不改发布结论/验收判定）。R116 事实同步：2026-12-28（ice-batch-r116，worktree 本地/主机离线，未 ff main；不改发布结论/验收判定/M2 状态）。R117 事实同步：2026-12-28（ice-batch-r117，worktree 本地/主机离线，未 ff main；纳入 Q36-Q39/Q37-Q38 笔记；修正 e2e --runner-* 透传陈旧表述；不改发布结论/验收判定/M2 状态）。_

## Q30 更新说明

本轮（Q30）为**事实更新**，仅修改本文档一个文件，未触设备/未改代码/阈值/guard/AGENTS、未 push：
- 基线由 main `532a825`（R109）推进到 main `3305dde`（R112，2026-12-28）；R110/R111/R112 已合入 main，Q18–Q29 已集成，Q28 QA 夹具预检工具与 Q29 发布就绪清单已集成。
- §2 SDK 计数更新为 R112 实测（`tools/xmnpu_doc_counts.py --json`）：tracked 910 文件 / 22,565,386 B；区分 tracked 与主工作区 du 口径（主工作区 du 301,049,159 B / ~291M，含 ~267M 未跟踪 artifacts）。最终签收仍待 lead。
- §3 主机回归数字更新为 R112（QA 26/26、guard 214/214、preflight 65/65、候选 A probe 17/17 + runner 12/12 + AB2a 269/269 + QA 预检 44/44）；验收 1/2 PASS、验收 3/4 PARTIAL、Gate M0/M1 PASS、M2 未达、M3 部分、M4 项1 PASS 其余 PARTIAL **判定不变**；保留 AGENTS.md:14/:78 ULP 措辞冲突待用户授权。
- 候选 A TMA 单窗 PASS 仅证明「3 描述符 B box rows=2 + dispatch=1」最小组合，AB2b/B box8 仍阻塞，**未写成 M2 达成或泛化 device proven**。
- 发布批准状态与待用户裁决事项**未变**（仍为草案，未获最终发布批准）。

## R155 D3 同精度设备 A/B 单窗（2026-12-29，ds `9b67a7f`；host+1 device window）

- **执行**：googlenet f16 `tileir off/on`，2 warmup + 6 timed（n=3/臂），交替顺序 off/on、on/off、off/on；Q139 runbook `375eaf7`；显式 R1c timing runner sha `e3fd69a2…`；ambient 频点 440MHz 不控频；单窗/单设备/持锁；boot_id/root/健康/清理全过；8/8 run rc=0、精度门通过。
- **结果**：8 run 输出 sha 全为期望 `0ee0d6f4…`；max_abs 4.986e-4/6ULP/fail_count=0；median total 4592.996（off）→4732.074 ms（on），+139.078 ms（+3.03%）；pair 差值为 −6.216 / +51.289 / +150.643 ms，符号不一致、组内极差≥中位差 → 噪声级，**不宣称退化或提升**；tileir 臂 57 ops/57 nodes/fallback 0（约 1.08% 节点）。
- **结论/限制**：验收 3 仍 **PARTIAL**（D3/D5）；单窗 n=3、ambient 不控频、无手写/ORT GPU/xnnl 同图同精度基线；不改变默认 runner（R1c opt-in，D6）。
- **D7 归档补入**：`models/reports/evidence_archive_20261229/perf_ab_d3/` 5 个 JSON（summary/stats/pair1–3，133,015B；manifest 14 项共 200,875B）；大二进制/日志仍 ignored；见 `notes/xmnpu-v1-perf-ab-d3-window-result.md`。

## R156 最终发布审计（2026-12-29，Q142 `9371d83`；host-only）

- 复核结论：全部 PASS，无文档需修、无 blocker；D3 笔记与归档 JSON 数字一致；D7 manifest 14 项/200,875B SHA/bytes 全过、无伪造 PASS/FAIL；最终文档与用户 m06165 一致、验收 1/2 PASS、3/4 PARTIAL、M2 延后 v1.x；无过度宣称；SDK 镜像一致；README notes 613/616（R156 实测）；QA 30/30。
- **剩余阻塞**：仅剩最终发布与 push 的**用户明确授权**；发布仍为草案。

## R136 集成事实（2026-12-29，host-only，不改验收判定/阈值/AGENTS/roadmap/.gitignore）

- 基线 main `d939d0d`（R135）；worktree `beam/batch-r136`；按序 cherry-pick 2 提交无冲突（`fda382c` Q98 全仓/可读工作区盲区扫描；`ab1f6e6` Q99 .bell/APK/截断 mida 主机只读静态扫描）；更新 `notes/xmnpu-ab2b-probe-ledger.md` §10；新增 `notes/xmnpu-p3-sdk-sync-20261229-r136.md`（根+SDK）。
- 主机静态扫描零命中：Q98 扫描 262,477 文本文件（22,919 含 TMA 标记、5,549,696 node 行）+ 厂商库/ELF：3-desc C box>1 非探针 0 例（仅 P0-B 探针 2 例）；3-desc C_SETUP f10 bits3:1≠3 变体 0 例。Q99：18 .bell OMDL、2 APK、8 截断 mida、3 完整 mida、>20MB 代表样本有界扫描；精确描述符计数全 0，零命中。
- **不能据此称"不存在"**（设备端样本、部分大文件、缺失 `.tmp_device_queue/run/work/efficientnet_lite4/plan.xkg` 仍为盲区）；**主机静态侧已穷尽，无更多可挖**。
- 状态不变：P0-B C box2 维持暂缓；P0-C 维持原状态；V3 暂不批准；V2 deferred/禁排窗；W4b-lite 不运行；P0-D-safe PASS 完成（ts `20261229_120000`）；P0-A V1 FAIL（fail-closed FROZEN，ts `20261229_120500`）；M2 未达成；验收 3/4 PARTIAL 不变；D1–D9 待决。若解阻 P0-B 需设备端探针/厂商 AINR 样本，须按 AGENTS §5 交 ds 子代理并经 lead/用户批准。不改 AGENTS/roadmap/.gitignore/阈值/验收判定/guard/代码/CLI/默认行为；不触设备/不 push。

## R137–R152 集成事实（2026-12-29；host-only 文档同步，不改验收判定/阈值）

- **AB2b 收口（固定 M8N 口径）**：R145 集成 M8N opt-in（ONNX 单节点 `gemm_f32_m8k8_ab2b`）；R149 完成主机闭环（CLI `--m8n-ab/--m8n-a/--m8n-b/--m8n-allow-synthetic`、真实非合成输入原子写 `out_dir/input.bin`、NaN/Inf→`E_M8N_INPUT_NONFINITE`、B 不一致→`E_M8M_B_MISMATCH`、conv 守卫、57/57+16/16+QA 30/30；冻结 SHA 不变）。Q136 `0a902b2` 判定按四维+固定 M8N 口径“完成”，限制=固定几何 M=8,K=8,N=512 f32、非任意 GEMM；设备证据经 SHA 迁移（20261229_004200），生产 runner 经 CLI out_dir 未实跑仅文件名适配缺口；C box2/f10/窗口上限/通用 GEMM 未证且非固定 M8N 所需（保留未证非阻断）。
- **探针1**：C box1+dispatch4 单窗 PASS 仅证 4 行/G3（n=1），不证 8 行/C box2/窗口 size/生产；8 行目标已由固定 M8N 达成。
- **v1.0 恢复**：用户 m06037 选择“接受固定 M8N 口径（AB2b 完成，C box2/通用 GEMM 延后未证非阻断），恢复 v1.0 收尾”；Q137 `aeee739` 就绪审计：q101 文档项、D1–D9 待用户、v1-perf 设备窗待 D3、push 需新授权；本轮 R152 修复 QA 26→30、README 计数、验收/最终报告事实注、ledger 尾与 SDK 同步。验收 1/2 PASS、3/4 PARTIAL、M2 未达/M3/M4 部分不变；发布措辞仍为草案+已知限制，未获最终发布批准。
- **v1.x**：用户 m06044 要求将广义 AB2 纳入后续 1.x 更新计划；R151 `e154164` 新增 `notes/xmnpu-v1x-ab2b-plan.md` 与路线图 §5（C box2/f10/窗口上限/通用 GEMM 等；X0–X4；仅立项未排期/未开新窗，不阻断 v1.0）。不触设备/不 push（本批 docs-only）。

## 用户发布决策（m06165，2026-12-29）

- **D1/D2**：批准 AGENTS/路线图统一 Path C 与 QA 30/30（严格 ≤2 ULP 仅诊断；runner 保持 ignored+文档化命令）。
- **D3**：批准单窗同设备同精度 A/B（固定模型/频点；runbook `notes/xmnpu-v1-perf-d3-window-runbook.md` 待 Q139；结果未出前验收 3 仍 PARTIAL）。
- **D4/D5**：接受 v1.0 草案+明确限制发布口径（验收 3/4 PARTIAL、M2 未达、M3/M4 部分）；M2 延后 v1.x。D6 保持 R1c opt-in/默认 R2。
- **D7**：小体积报告 JSON 入 `models/reports/`，大二进制/其余证据保持 ignored；本批后执行并记录。
- **D8/D9**：固定 M8N 入 v1.0（C box2/f10/窗口上限/通用 GEMM 未证非阻断）；“Z 支持”=清晰诊断/错误处理，并入验收 4，不再单列。
- **发布状态**：仍未最终发布/未 push；待 D3 单窗结果、D7 报告 JSON 与最终文档复核后再出最终发布声明。
