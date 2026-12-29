# 小米平板 9 Pro Max（玄戒 O3 / yingtian）系统逆向与 FSR4 工具链 — 阶段报告

> **历史标注（2026-12-28 追加，Q27 文档一致性修正）：** 本报告为 **2026-12-16 阶段快照**（§13–§17 追加截至 2026-12-22），属历史记录，已被 v1.0 当前验收取代。当前能力与验收口径以 `notes/xmnpu-v1-acceptance.md` §0 与 `README.md`（Round 110 节）为准；本文件 §16/§17 的计数与状态陈述为当时快照（见各节「已过时」标注），不应作为当前状态引用。
>
> **2026-12-28 R116（worktree 本地集成，未 ff main）事实补注**：集成 AB2b-B8（ds `e5df020+d199798`，受控单窗探针 PASS 证据记录见 `notes/xmnpu-p2-ab2b-b8-implementation.md`；证据 `artifacts/xmnpu/qa/ab2b_b8_evidence_20261228_225426/` 由 lead 复制于主仓，本轮未复跑；**M2 仍未达成**）+ Q34 golden 复现审计（`notes/xmnpu-v1-golden-repro-audit.md`）+ Q35 MiMo 资产清单（`notes/xmnpu-mimo-xiaoai-assets-inventory.md`，独立研究记录，不纳入编译器验收）。仅主机/离线验证；不改 §1–§17 历史结论。

> **2026-12-29 R118（worktree 本地集成，待 ff main）事实补注**：集成 AB2b M8N/W2/C8 与 Q43/Q44/Q45 审计（13 唯一提交，`tools/xmnpu_guard.py` M8N+W2 合同冲突已保留双方）。M8N 单窗 PASS（2026-12-29 00:39:25 ts 20261229_004200，全 8 行 16384B bit-exact，sha `6a421aa8…`，证据 `artifacts/xmnpu/qa/ab2b_m8n_evidence_20261229_004200/`）。W2 单窗 compare FAIL（2026-12-29 01:06:53 ts 20261229_011000，exit 2 FROZEN 单次无重试；row0=`2*B0` 精确，row1=`3*B1`=`6*B0` 非预期 `3*B0`，rows2..7 全零；dispatch 行偏移语义未解）——**负语义发现，不得写 PASS**。C8 仍阻塞（`c8_blocked=true`）。lead 2026-12-29 01:06:37 `.devlock` fd0 锁内确认 runner sha256 `6cccfb7a…`（179896B）/boot_id `26dedf3e…`；旧 `ae37d85a…`（171072B）已被覆盖；代码级 G1 缺口仍在。**M2 仍未达成，验收 3 仍 PARTIAL，不宣称 C box>1/生产化完成。** 仅主机/离线集成，不触设备。

> **2026-12-29 R119（worktree 本地集成，待 ff main）事实补注**：集成 W3 非线性哨兵 + Q46/Q47/Q48/Q49/Q50/Q51（9 提交；`tools/xmnpu_guard.py` M8N+W2+W3 合同冲突已保留全部旧合同与旧 waived 数）。AB2b-W3 单窗 PASS（2026-12-29 02:05:00 ts 20261229_020500，exit 0 attempts=1；`both_shift_plus1` H1 确认，row0=(2,4) row1=(4,12) (L,R)=(4,3)；out[0:4096] sha `8d77a91b…`==expected，full 16384B sha `a4d6b2c1…`；rows2..7 未判定；boot_id/清理正常；证据 `artifacts/xmnpu/qa/ab2b_w3_evidence_20261229_020500/`）。runner sha `6cccfb7a…` 仅记录，G1 代码级缺口仍在。**W3 PASS ≠ 生产可用 ≠ Gate M2；M8N 为探针专用/opt-in 生产替代候选（非生产默认，通用 GEMM 默认 Route A；Q105/Q110/Q111）；C8/f00-f10/C box>1 仍阻塞；验收 3 仍 PARTIAL。** 仅主机/离线集成，不触设备。

> **2026-12-29 R120（worktree 本地集成，待 ff main）事实补注**：按序 cherry-pick 4 提交（无冲突）：`5965ffb`（W4a 主机实现）→`8cfcbb0`（Q53 审计）→`e8d6391`（W4a §10）→`fe37512`（Q54 复核）。AB2b-W4a（dispatch=8、K=1、B box8，复用 W2 ELF `1b34824c…`）设备唯一单窗 PASS（ts `20261229_031000`，exit 0、attempts=1、无重试/无变体切换；`h1_exact`，H1 全 8 行 16384B 逐字节 == expected，`out_full_sha256=66878cb4fcf7f42de1a594bf66d2b97fc77cc1bd937b3c1c59b07b232c3c44f2`，cleanup ok、无 FROZEN；runner `6cccfb7a…` 锁内 `sha256sum` 比对（`remote_runner_sha_ok=true`/`recorded_only=false`；单一 pin，升级须同步更新））。Q53 有条件批准、无 P0；P1 残余（d=7 14336B OOB 读、health 无型号/版本）、P2 三项非阻断待修。Q54 复核无 P0/P1（证据+静态产物全对、out.bin 独立复算逐位一致；低-1 归档路径已在 W4a 笔记 §10 补注；低-2 静态产物为跑前态非矛盾）。**W4a PASS ≠ 生产可用 ≠ Gate M2；M8N 为探针专用/opt-in 生产替代候选（非生产默认，通用 GEMM 默认 Route A；Q105/Q110/Q111）；W3 PASS/W2 FAIL/C8 仍阻塞；f00-f10/C box>1/K=8（W4b）未解；验收 3/4 仍 PARTIAL。** 仅主机/离线集成，未触设备。

> **2026-12-29 R121（worktree 本地集成，待 ff main）事实补注**：按序 cherry-pick 3 提交（`ffb068f`→`444b187` W4a Q53 P2 三项修复；`117de46`→`f94d561` W4b 设计结论；`4be3a1f`→`e85869f` Q55 字段假设）。W4a runner exit 91/92/93 前置失败回显 `RUNNER_RC` 并区分标签（91→`failed_at=lock`、93→`precheck`、无 RUNNER_RC 且无 LOCK_ACQUIRED→lock；94/95 仍 `remote_runner_sha`；124 超时仍 `runner`/`oob_hang`）；删 `VALID_OUTPUT_BYTES` 与 `classify_output(short_ok)` 死参数；W4a 单测 34→46；不改冻结合同/SHA/waiver。W4b 设计不建议 W4b-full（dispatch=8+K=8 在 H1 下 d≥1 越 8 行 B tensor，d=7 读 14336B 超，无安全 oracle）；M8N 为探针专用/opt-in 生产替代候选（非生产默认，通用 GEMM 默认 Route A；Q105/Q110/Q111），W4b-lite（dispatch=2+K=2）仅可选机制探针（需新 K=2 ELF/合同、lead 批准、不阻塞生产）。Q55：B box8 f00=0x10 已被设备验证（与 box1 相同）；f00/f10 语义未解码；C box>1/C_SETUP 零样本；dispatch 行偏移=box 起点行=blockIdx（W3/W4a 支持，泛化未证）；H0 否证、H1/H3 待证。主机回归：W4a 46/46、W3 30/30、W2 18/18、M8N 16/16、guard 214/214、AB2a 269/269、本地 QA 26/26；W4a 生成器 `--check` PASS strict waived=11 且内部 `--no-waiver` FAIL 11；runner `--check` PASS；旧合同 waiver 未回归（AB2a 11/B8 18/M8N 18/W2 11/W3 11/W4a 11）；W4a 冻结 6 SHA 未变。**无验收判定变化**：Gate M2 未达成、验收 3/4 仍 PARTIAL；本轮未触设备/未 push/未修复冻结产物。

> **2026-12-29 R127（worktree 本地集成，待 ff main；本轮未触设备）事实补注**：在 R126 基线（`6a118e5`）上集成 Q66/Q67/Q68/beam M8N 方案/ds flatten+batch 工具/Q69（6 提交无冲突）：`49472da`→`1765a73` Q66（flatten/batch 真机验证主机预审，`notes/xmnpu-p2-gemm-route-a-flatten-batch-dev-prep.md`）；`884505b`→`5ea961c` Q67（R113 twin-table 审计，`notes/xmnpu-r113-docs-twin-table-audit.md`）；`1cc4385`→`2b7a54c` Q68（release-notes §7 最小清理，根/SDK 镜像 `cmp` 逐字节一致，`notes/xmnpu-r113-docs-cleanup-applied.md`）；`fc4c8dd`→`cee067a` beam M8N 生产化设计方案（`notes/xmnpu-p2-m8n-production-plan.md`，设计-only/待 lead 用户决策）；`e7e0cb9`→`b47161f` ds flatten/batch 验证工具+离线自测+说明（`tools/xmnpu_dev_verify_gemm_flatten_batch.py`、`tools/test_xmnpu_dev_verify_gemm_flatten_batch.py`、`notes/xmnpu-p2-gemm-route-a-flatten-batch-dev-verify.md`）；`c59f13a`→`fc95534` Q69 安全审计（`notes/xmnpu-p2-gemm-route-a-flatten-batch-safety-audit.md`）。事实/边界：Q67/Q68 仅文档/草稿清理（未改验收判定/历史事实）。M8N 方案仅设计建议，未实现/未验证，Route A 仍默认，Gate M2 未达成。ds flatten/batch 工具仅主机自测/host-offline precheck 通过；**设备窗结果不写入本批（另行 R128），不得声称任何新设备 PASS/FAIL**。Q69 为主机侧只读安全审计记录，非设备执行授权。f00/f10/C box>1/B 窗口仍阻塞。主机回归：flatten_batch 36/36、gemm_oc_bundle 23/23、guard 214/214、run_local_tests PASS（FAILS: []）；ds host/offline precheck `--shape batch/flatten` PASS（无设备、无未跟踪产物）。未触设备/未 push/未改验收判定。
> **2026-12-29 R132（worktree 本地集成，待 ff main；本轮未触设备）事实补注**：基线 main `b79b873`（R131）。按序集成 Q88/Q89 静态解码（`505f8d7`→`593bc3e`、`ea5fb7c`→`a68c882`）+ P0-B（C box2）离线实现/beam 评审（`e6aa867`→`da970ab`、`a3bae01`→`8da8ff8`）+ W4b-lite（dispatch=2,K=2,B box2）离线实现/beam 评审（`97b3b39`→`36685f1`、`0566b9d`→`692eab2`）；guard 冲突合并保留两套新合同及全部旧合同/waiver/SHA。**Q90（`2be7ad2`，未入本批）将 Q89“窗口字低32=基址”降为[待证/推断]并提示 P0-B C box2 `0x1000>0x800`（窗 size 0x800 时）溢出风险、W4b-lite B 窗需同语义重审：P0-B/W4b-lite 离线实现/评审批复完成，但设备窗暂缓、未批准；未触设备、不宣称 PASS/设备验证；离线 plan/工件不作生产/验收（历史评审原文不改）。** 主机 QA 30/30 PASS（临时只读 symlink，跑后清理）；`git diff --check` 通过；guard 214/214、P0-B 38/38、W4b-lite 39/39；P0-B waived=18（--no-waiver FAIL18）、W4b-lite waived=12（--no-waiver FAIL12）；runner --check/--dry-run 仅离线。D1–D9 待决；验收 1/2 PASS、3/4 PARTIAL、M2 未达成。

> **2026-12-29 R134（worktree 本地集成，待 ff main；本轮未触设备）事实补注**：基线 main `82d8120`（R133）。按序集成 Q93 设计复核（`3ade897`→`04e950a`）+ beam 安全评审（`5c5d4cc`→`cee4b7f`）+ Q94 窗前审计（`a883185`→`9528dae`）+ ds P0-A/P0-D-safe 离线实现/修复（`cdb404b`→`acfe9b7`，`891500d`→`5099619`；5 提交无冲突）。P0-A V1/V3 离线实现已修（不复用 B8 plan；新 plan/ELF/SHA/合同）；V2 **DEFERRED**（runner 拒绝 `--run`/`--dry-run`）。P0-D-safe（B box8，窗 `[0x8000,0xC000)`，复用 W4b-lite ELF/marker 语义）离线实现已修，Q94 判定“可有条件单窗候选”，但**设备结果不在本批 / 另行 R135**；本批不写任何新设备 PASS/FAIL/窗口结果。P0-B/原 W4b-lite 设备窗仍暂缓；f00/f10/C box>1/窗口语义未解。M2 未达；验收 1/2 PASS、3/4 PARTIAL 不变；D1–D9 待用户决定。不纳入 Q95 与 P0-D-safe 设备窗口结果；不改 AGENTS/roadmap/.gitignore/阈值/验收判定；不触设备/不 push；不得把离线 PASS 写成真机 PASS。

> **2026-12-29 R133（worktree 本地集成，待 ff main；本轮未触设备）事实补注**：基线 main `480846c`（R132）。按序集成 Q90 独立复核（`2be7ad2`→`ad7fb28`，29 行）+ beam Q90 重排设计包/实现级规格（`e6723d7`→`69b2d25` +104 行、`43c3cb8`→`48864b5` +17 行，同一 `notes/xmnpu-p2-ab2b-p0-design-pack.md` 总 121 行）+ Q91 AB2b 台账更新（`ef51f29`→`be5ebc2`）+ Q92 独立复核（`8c57dc2`→`e4a79e9`，32 行）+ Q92 P1 修正落地（`fd2910e`→`b217d6f`，+7/-6）。6 提交无冲突。仅集成 Q90/Q91/Q92 与 beam 重排设计；**不改代码/guard/合同/waiver/阈值/验收/AGENTS/roadmap/.gitignore，不触设备、不 push**。Q90 将“窗口低32=基址”降为[待证/推断]并指出固定窗 size 下 P0-B C box2 有溢出风险；**P0-B 与原 W4b-lite 设备窗暂缓、未经批准不得 `--run`**；下一步为 P0-A V1/V3/V2 + P0-D-safe（B box8，窗 `[0x8000,0xC000)`）离线实现（不在本批）；窗口语义未定前不做 P0-B/P0-C/原 W4b-lite。**不纳入** ds P0-A/P0-D-safe 实现（R134）与 Q93（进行中）；不得写入新的设备 PASS/FAIL 结论或设备窗批准。不宣称 M2/验收变化；D1–D9 仍未决。

> **2026-12-29 R131（worktree 本地集成，待 ff main；本轮未触设备）事实补注**：基线 main `96e31f1`（R130）。按序集成 Q82–Q87（`bd4e749`→`a5f929e` 发布卫生审计、`24e5a9f`→`f876a80` 掩码+4 篇 SDK notes 漂移修复、`ff2e648`→`87d341a` 发布手册、`a2846f7`→`dfe7d33` SDK tools 镜像审计、`9d32588`→`1a05e21` 手册实跑校验、`ae0cb8d`→`c95c340` 手册更新）+ 独立提交（`2aaadae`）修复 2 篇剩余 notes 漂移（`xmnpu-p1-sdk-sync-20261225-layernorm.md`、`xmnpu-p1-sdk-sync-20261225-negabs-layouts.md`，root↔SDK 同字节）。Q83 仅掩码 `sdk/docs/onfix_1063667.html` 两处会话级 CSRF token 为 `[REDACTED]`（root 无同名 onfix html；仓内未见真实 token 残留）。Q84/Q87 仅手册/校验笔记，不改 guard/合同/waiver/CLI/验收/阈值。B 类 `test_xmnpu_reduce_anyd_optin.py` 与 C 类 `tools/npu`/`tools/fsr412` **仍待用户/lead 决策**（本批不纳入 SDK）。主机本地 QA `30/30` PASS（`run_local_tests.py`，worktree 缺夹具时用临时只读 symlink 指向 main 后清理）；`git diff --check` 通过；root/SDK 同名 docs/notes（排除 README）cmp SAME。**验收 1/2 PASS，3/4 PARTIAL，M2 未达成，D1–D9 待决；不宣称发布就绪/已归档。** 未触设备/未 push/未改验收判定/阈值/guard/代码。
> **2026-12-29 R130（已入 main `96e31f1`，docs-only）事实补注**：在 R129 基线（`6568c9f`）上按序集成 Q76–Q81 笔记并应用 Q81 `[可立即应用]` 文档替换/同步（root+SDK README/CHANGELOG/final-report/release-notes/acceptance/toolchain-status 当前事实与镜像对齐；新增 `notes/xmnpu-p3-sdk-sync-20261229-r130.md`）。事实/边界：R129 已入 main（`6568c9f`，P2-1 f32 fail-closed/Q74/beam 评审/Q75；主机 QA 30/30）。QA runner `artifacts/xmnpu/qa/run_local_tests.py` 仍为未跟踪本地文件（Q73 仅方案未实施）；证据默认 gitignored（D7 未批准前不宣称“已归档/随仓分发”，见 Q80 manifest 方案）。P1-1/P1-2/D1–D9 待用户/lead 决策。未触设备/未 push/未改验收判定/阈值/guard/代码。
> **2026-12-29 R129（已入 main `6568c9f`；本轮未触设备）事实补注**：在 R128 基线（`434805e`）上集成 P2-1 + Q74 + beam 评审 + Q75（4 提交无冲突：`f37a0d0`→`71cf162` P2-1 lower_graph(f32) 非量化 MatMul/Gemm fail-closed + `17cc6dd`→`4858e3d` Q74 Q70 备忘独立复核 + `711043d`→`b3637b9` beam P2-1 评审 PASS + `078f186`→`1245fef` Q75 验收 3 性能证据最终审计）。事实/边界：P2-1 仅使直接 API `lower_graph(precision='f32')` 非量化 MatMul/Gemm fail-closed（E_DTYPE），与 `compile_model/CLI` 同口径；**不新增 f32 计算路径**；既有 f16/量化/conv/Route A/AB2b 路径与 quant f32 路由不变。Q74/beam 评审无 P0/P1；P2-1 已收口；P1-1（auto/f32 需显式 `--precision f16` 产品口径）/P1-2（AGENTS 旧 ULP 措辞与 roadmap §0 Path C 不一致）仍待用户/lead 裁决（本批不改 AGENTS/CLI 默认/验收口径）。Q75：验收 3 仍 **PARTIAL**（无同精度设备 A/B / 手写同图基线 / ORT GPU-xnnl），**不得写 Gate M2/M3/验收 3 达成**。不并入 Q76–Q80/Q78（R130）；Q73 runner 版本化/`xmnpu_qa_repro.py` 26→30 同步仍待裁决。主机回归：lower_graph_f32_failclosed 6/6、gemm_chunking 67/67、onnx_matmul_rank2_m 24/24、guard 214/214、p3_compat 6/6、run_local_tests 30/30 PASS（37.7s）；`git diff --check` 通过。未触设备/未 push/未改验收判定。
> **2026-12-29 R128（worktree 本地集成，待 ff main）事实补注**：集成 M1 + ds flatten/batch 设备单窗结果 + Q70/Q71/Q72/Q73（6 提交无冲突：`1bef634`→`38cdf1e` M1 guard 文案/QA 硬化 + `a74e462`→`6c5b403` ds 结果 + `afa7914`→`7776172` Q70 + `200e707`→`dfd2056` Q71 + `8e7fe2c`→`e1e702f` Q72 + `d717da5`→`4079952` Q73）。M1 仅 guard 文案/测试硬化与 QA 入册（不改合同名/SHA/waiver 结构/`--no-waiver`/阈值/验收口径；不解码 f00/f10；不宣称 M8N/W2/W3/W4a 生产化/新设备证据，引用既有 notes：M8N PASS 20261229_004200、W2 FAIL 20261229_011000、W3 PASS 20261229_020500、W4a PASS 20261229_031000、B8 PASS 20261228_225426）。ds 两窗 exit 0 `SINGLE-WINDOW DEV VERIFY: PASS`（runner lock/sha 门通过 `6cccfb7a…`/179896B，boot_id `26dedf3e…` 前后一致，cleanup ok/REMOTE_GONE，无 FROZEN/BLOCKED/重试/变体切换/单窗双执行）：batch `20261229_063500` B=2,M=4,K=64,N=128 Path C max_abs 0.0013804435729980469/limit 0.08001679420471192 raw 4096B/payload 2048B y.bin `bf2fe968…` payload `26439981…`；flatten C32 `20261229_063600` C=32,H=4,W=4,K=512,N=128 Path C max_abs 0.000881195068359375/limit 0.082644624710083 raw 4096B/payload 256B y.bin `fad93e87…` payload `1a3ac572…`；**C64 未执行**。Q71 独立复核 PASS（P2：attempts 字段缺失、REMOTE_GONE 为 cleanup 断言）；Q72 复核 M1 PASS（QA 30/30）。Q70 仅决策备忘（P1-1/P1-2/P2-1 待用户/lead 裁决，本批不改 AGENTS/CLI 默认；P2-1 修复不在本批）；Q73 只出方案未实施（runner 仍 ignored、不提交 runner、不改 `.gitignore`；`tools/xmnpu_qa_repro.py` 26→30 与 runner 入库待决）。边界：单窗/非多窗统计/非性能 A/B/非生产化/未达 Gate M2/验收 3 仍 PARTIAL；P1-1/P1-2 未决；C64/K≥8177/M2 等限制保留；不并入 R129 `f37a0d0`/`17cc6dd`/beam 评审/Q75。未触设备/未 push/未改验收判定。


> **2026-12-29 R126（worktree 本地集成，待 ff main；本轮未触设备）事实补注**：在 R125 基线（`a3abcc0`）上集成 Q64/Q65（Route A stock GEMM OC>64 flatten/batch 主机数值测试 + 独立复核）：`d236f44`→`b41fcc5`（`tools/test_xmnpu_gemm_oc_flatten_batch.py` 34/34 + `notes/xmnpu-p2-gemm-oc-flatten-batch-tests.md`）；`c8c8229`→`7d5bc45`（Q65 复核 `notes/xmnpu-p2-gemm-oc-flatten-batch-review.md`，PASS/无 P0P1，P2：未声明累加顺序、flatten N>1 负例诊断未测）。事实：Q64 为主机 interpret/bundle/guard 测试（不改生产代码/guard/合同）：flatten（rank-4 NCHW→Reshape→MatMul，N=128，OC=64/32）宽填充 W=19/pad=1 max_abs 0.000361/0.000274，OC≤64 对照 W=4；batch 3D OC>64 W=16/pad=B 4 变体 max_abs 0.000114–0.000246，OC≤64 对照 W=1；guard 未削弱。边界：**flatten/batch 真机执行尚未验证，不宣称 device proven**；R125 已有一条 rank-2 `M=4,K=256,N=128` 单窗 PASS（不扩展为 flatten/batch 真机证明）；不写 Gate M2/验收达成；不改旧历史事实。主机回归：flatten_batch 34/34、gemm_oc_bundle 23/23、gemm_chunking 67/67、guard 214/214、run_local_tests 26/26 PASS（35.7s）。未触设备/未 push/未改验收判定。

> **2026-12-29 R125（worktree 本地集成，待 ff main；本轮未触设备）事实补注**：在 R124 基线（`6a338cd`）上集成 Route A stock GEMM OC>64 真机单窗复核链（Q62/Q63/ds）：`36e5c5d`→`60ff8b1` Q62 复核（`notes/xmnpu-p2-gemm-route-a-oc-guard-review.md`，PASS/无 P0P1，P2 flatten/batch 数值用例缺口）；`3d7294c`→`17014e0` ds 工具/测试/说明（`tools/xmnpu_dev_verify_gemm_oc.py`、`tools/test_xmnpu_dev_verify_gemm_oc.py`、`notes/xmnpu-p2-gemm-route-a-oc-dev-verify.md`）；`ae516fe`→`fbf8b35` 单窗结果（`notes/xmnpu-p2-gemm-route-a-oc-dev-verify-result.md`）；`87197cd`→`297ecd0` Q63 复核（`notes/xmnpu-p2-gemm-route-a-oc-dev-verify-review.md`，PASS）。**当前状态（新增，不重写 R124 历史“仅主机”表述）**：20261229_070000 唯一单窗 PASS：`M=4,K=256,N=128` f16 Route A stock conv 路径（Q61 OC>64 宽填充 W=16）真机单次执行；runner lock/sha 门通过（`6cccfb7a…`/179896B）、boot_id 前后一致、cleanup ok、无 FROZEN/BLOCKED；y.bin 4096B sha `cb417440…`、payload `f36e645d…`；Path C limit `0.086696`，设备 vs f32 逻辑参考 `max_abs=0.001363754`，vs f16 操作数参考 `max_abs=0.000816106`；严格 ULP 诊断 `max=64/>1=97/>2=57`（不达 ≤1–2 ULP，仅诊断口径，不得当验收通过）。证据归档主仓 `artifacts/xmnpu/qa/gemm_oc_dev_verify_20261229_070000/`。边界：仅单形状真机证明；flatten/batch OC>64 数值/真机验证待 Q64/后续；K≥8177 split-K 未实现；Route A P1-1/P1-2 仍待用户/lead 裁决，本批只写文档不改代码/默认值/验收；不得宣称 Gate M2/通用 GEMM/生产化完成。主机回归：dev_verify 18/18、gemm_oc_bundle 23/23、guard 214/214、run_local_tests 26/26 PASS（35.5s）；host/offline precheck PASS（`conv_width_pad=1`、W=16/OC=128>64）。未触设备/未 push/未改验收判定。

> **2026-12-29 R124（worktree 本地集成，待 ff main）事实补注**：集成 Q60/Q61（`d787e71`→`e297978` Q60 `notes/xmnpu-p2-gemm-route-a-shape-matrix.md`；`591c43c`→`b57bb37` Q61：`tools/xmnpu_lowering.py` 新增 `_emit_gemm_stock_conv`，OC>64 时输入宽度零填充到 align16 后 stock conv 跑物理宽再 `copy2d` 切回逻辑列；OC≤64 字节不变；超 smem/非方核回落 convgen；`tools/test_xmnpu_gemm_oc_bundle.py` 23/23；`notes/xmnpu-p2-gemm-route-a-oc-guard-fix.md`；SDK 镜像同步）。Q60 发现 stock Route A GEMM 在 `OC=align16(N)>64`（OW=1）触发 bundle guard 失败（E_CONV_GEOMETRY/E_BUNDLE）但数值 interpret 仍 PASS；K=8176 接受、K>=8177 拒绝（split-K 未实现）。Q61 仅 host lowering 修复，**不放宽 guard/waiver/几何约束**。**仅主机仿真，W=1→16 stock 路径尚无真机具体 GEMM 形状验证，不得宣称 device proven/生产化完成/M2 达成**。Route A P1-1/P1-2 口径仍待用户/lead 决策，本批不改验收/`AGENTS.md`/roadmap。主机回归 23/23+67/67+24/24+214/214+17/17+QA 26/26 PASS（35.4s）；可选 matmul_batch 19/19、matmul_b3 30/30、matmul_bcast 37/37、gemm_rank2_m 46/46 PASS。未触设备/未 push/未改验收判定。

> **2026-12-29 R123（worktree 本地集成，待 ff main）事实补注**：集成 Q58/Q59（`658aa4e`→`69f0b28` Q58 `notes/xmnpu-p2-qlinearmatmul-int8-audit.md`；`2f70170`→`c3f2085` Q59 per-row/non-scalar `a_scale/a_zp` fail-closed `E_INT8_OP_UNSUPPORTED` + `tools/test_xmnpu_int8_qmm.py` 9/9 + `notes/xmnpu-int8-qmm-ascale-failclosed.md`；SDK 镜像同步）。Q58 P1（per-row a_scale 编译静默近似）同批由 Q59 fail-closed 收口（**非实现 per-row 编译**）；标量 `[]`/`[1]`/`[1,1]`/等价标量放行；`b_scale` per-channel、importer 语义路由、数值语义未变；仓内 prepared 两条 int8 模型均标量 a_scale，验收 1 不受影响；per-row a_scale/a_zp 编译路径仍未实现，不得宣称已支持。主机回归 9/9+16/16+3/3+6/6+QA 26/26 PASS（35.4s）。未触设备/未 push/未改验收判定。

> **2026-12-29 R122（worktree 本地集成，待 ff main）事实补注**：集成 Q56/Q57 两篇主机/离线只读审计笔记（`f6cbe45`→`36f2815` `notes/xmnpu-p2-ab2b-production-gap-refresh.md`；`c0ef6a0`→`4ba0cfe` `notes/xmnpu-p2-gemm-route-a-host-audit.md`；SDK 镜像同步）。Q57 P1-1/P1-2 仅文档说明（不改代码/CLI 默认值/合同/验收判定）：当前 Route A f32 MatMul 走 CLI 需显式 `--precision f16`（默认 auto/f32 会 exit 3 且诊断清晰）；f16 GEMM route 数值契约采用 Path C 声明的 `atol/rtol=2e-2`（与既有无冲突，不改写旧历史事实/验收判定）。Q56/Q57 为审计记录，不纳入 M2/M3/验收 3 或发布就绪结论。未触设备/未 push/未改验收判定。

> **更正（2026-12-17 00:38）：** `NPU_OUT_BASE=16684928` 为错误偏移（K1 读取基址应为 **16687104**，差 2176B=136px）；本文中的旧 golden `e3a34a50…` 与 `1a10067d…` 分别是错位输出，新 golden 为 `ed6a2ac6…` 与 `81cca8ab…`。详见 `notes/o3-npu-k1-offset-fix.md`。


- 日期：2026-12-16（Asia/Shanghai）
- 工作区根目录：`/vol1/1000/DeepSeek 工作区/小米Pad项目`
- 执行者：lead（根代理）+ 子代理 web-intel、mac-analyst、xnnl-reverse
- 设备状态：平板已连接（USB 调试接 Mac，`adb tcpip 5555` 后 host 通过 `192.168.233.158:5555` 操作）；已获 root shell（KernelSU，uid=0 `u:r:ksu:s0`，`/system/bin/su` 可用），**bootloader 仍锁定，所有文件只写入 `/data/local/tmp`，未触碰任何系统分区**。**FSR4 整链 VGF 已在平板 GPU（Mali-G2-Ultra-NX）上运行成功，输出与 host 仿真逐位一致**；NPU NBG 编译在设备上逐字节复现，但执行受 O1 遗留运行时 ABI 限制不可用（详见 §5、§8、`notes/device-vgf-validation.md`）。 **另：FSR 4.1.2 Lite 端到端混合链路（GPU prepass → O3 NPU 15 层 int8 网络 → GPU K1/K2）已在本机真机跑通，输出经数值/视觉核验（详见 §0.7、§10 与 `notes/fsr412-lite-end2end.md`）。**

---

## 0. 摘要

1. **ROM 已拿到并解包**：`OS4.0.21.0.XBMCNXM` 官方卡刷包（10,591,930,521 B，MD5 校验通过）→ payload 解出 45 个分区镜像（EROFS）→ `vendor`、`vendor_dlkm`、`system_ext` 已解出到 `rom/`。内核源码方面，小米开源仓库**没有** yingtian / lhasa / 玄戒 O3 分支（最新只有 O1 的 `dijun-v-oss` 与高通平台的 `shuntian-x-oss`，后者是 Pad 9 Pro 而非 Pro Max，不可用）。
2. **"玄戒 O3 的 GPU 驱动 + NPU 编译工具"的真相**：
   - GPU 为 **Arm Mali-G2-Ultra NX**（DDK `Avalon-r56p0-15bet0`）。它的驱动 `libGLES_mali.so` 同时是 Vulkan ICD，暴露完整的 `VK_ARM_data_graph` + `VK_ARM_data_graph_instruction_set_tosa` + `VK_ARM_neural_accelerator` + `VK_ARM_tensors` 扩展，并在驱动内含 TOSA→NX 的 MLIR 编译/调度路径（"GPU 驱动即编译器"）。Arm 官方 NX 教程（NX-101）给出的公开工具链正是：**TOSA MLIR → Model Converter 0.10.0 → VGF → Scenario Runner（`VkTensor` + data graph pipeline）**。这条路线不依赖任何未公开的玄戒私有编译器。
   - NPU 是 VeriSilicon VIP9000（`VIP9000NANOQI_MP6_PID0X1000002B`），小米自研 xnnl/xnumd 软件栈：xnnl 路线无设备端内核编译器，686 个预编译 kernel 以 65 个 `.mida` ELF 内嵌在 `libxnnl.so`，只能经 xnnl 图 API / mida 子图 API 在设备组装。**但设备同时带完整的 VeriSilicon OVX/TIM-VX 编译器闭包**（`libovxlib.so` 1.2.19、`libVSC`、`libCLC`、`libArchModelSw`、`libNBGlinker`、`libOpenVX`、`libGAL`）；本轮已在 host 用 qemu-aarch64 跑通它，把 FSR4 全图离线编译为 NPU 的 VPMN NBG（见下第 4 点与 §5）。
3. **FSR4 移植（本阶段主攻 GPU/NX 路线）已打通 host 端全流程**：
   - 从 Arm 官方开源的 FidelityFX-SDK-2.0.0 中提取 FSR4 4.0.2 **INT8 balanced** 模型（14 个 pass、106 个张量、78 个权重，7 通道 fp16 输入 → 8 通道 fp16 输出，1080p），并写成完整的 NumPy 参考实现（与 WebGPU/GLSL 参考逐位一致）。
   - 自行实现 `tools/fsr4/lower_tosa.py`：把 14 个 pass 降级为纯 **TOSA 1.x INT 算子**的 MLIR（int8 卷积 `i8×i8→i32`、逐通道 rescale、bias/残差定点折叠、ReLU 用 `maximum`、分组输出用逐通道 rescale、p0 的 fp16 卷积与 p13 的 fp16 输出用 f32 路径）。
   - 用 `tools/model-converter`（0.10.0）成功把 1080p 整图编成 **VGF**（667,581 B MLIR → 175,008 B VGF，编译 0.04 s）；在 host 上用 Lavapipe + Arm ML 仿真层 0.10.0 跑通整链（1080p 14.4 s）。
   - 数值验证：逐 pass 14 个中有 9 个与参考**逐位一致**，其余 3 个（p02/p04/p09）仅 0.01%–0.25% 元素差 ±1 个 int8 LSB，最终 p13 输出 1 个 fp16 ULP 级别的差（最大 0.0156）；整链因 int8 逐层重量化对舍入边界敏感而放大到平均 0.0395、最大 1.63（SNR ≈ 29 dB）。结论：**图与降级语义正确**，差异来自定点舍入边界，不是结构错误（详见 §8）。
4. **玄戒 NPU 编译工具链（本轮新增，已打通离线编译）**：
   - 用 `VeriSilicon/tim-vx` 1.2.22（NDK r27c 编出 `libtim-vx.so`）+ 设备厂商 8 个编译器库 + `VIP9000NANOQI_MP6_PID0X1000002B.config`，在 x86_64 host 以 **qemu-aarch64 user-mode** 执行（rootfs 由 `make_rootfs.py` 符号链接自 `rom/`，`prop_shim.cc` 提供 `vendor.VIV_GPU_FILE` 属性避免 libGAL 空指针崩溃），**无需平板**即可编译。
   - 写 `tools/npu/gen_fsr4_timvx.py` + `src/fsr4_builder.h`：把 FSR4 4.0.2 14 pass 映射为 103 个 TIM-VX op / 104 个权重（int8 conv 用 int32 bias；p0 fp16 conv→DataConvert；分组输出、残差、切片、skip、CT2D 按语义拆分；p13 DeConv int8→fp16），生成整图并调用 `Graph::CompileToBinary`。
   - **FSR4 NBG 编译成功**：`fsr4_64x40.nbg` 417,360 B（3.85 s）、`fsr4_1080p.nbg` 6,307,384 B（2 m 33 s）；独立 NBG 解析器确认 `VPMN 1.33 / product 0x1000002b / v1-fixed / layer_count=56 / 1 in 1 out`；op 级测试给出支持矩阵（int8 conv/deconv+int32 bias、fp16 conv、DataConvert、Add/Relu/Slice/Concat OK；i8→f16 conv 与 fp16 bias deconv 被拒，已绕开）。
   - **设备端执行结果（2026-12-16，root）**：`fsr4_timvx_run`（TIM-VX `ops::NBG`）在设备上 `Compile()=1`、`Run()=1`，但输出全零；设备端 `fsr4_timvx_gen` 生成的 64×40 NBG（417,360 B，sha256 `d9a1afb5…`）与 host 逐字节一致（需把设备上 root-only 的 `libNNVXCBinary.so`/`libOvx12VXCBinary.so` 可读副本放进 `LD_LIBRARY_PATH`）。根因已定位：`libNPURuntime.so`（`VIPLite … xring_o1.0`，tag `mnne_runtime`）走 O1 的 sft 内存驱动，`Network::Create` 对 `/dev/hpc-rpmsg` 的 ioctl `0xc03c5800` 返回 ENOTTY；O3 内核 `hpc-rpc.ko` 命令集（0x48/0x52 系列）与 `libNPURuntime` 的 O1 命令集无交集，与 `libxnumd.so` 匹配；设备无 `/dev/ocm-buf`。故 **yingtian(O3) 没有可用的 NBG 执行路径**，其 NPU 实际栈是 `libxnumd.so`(xnrt/mida)+`libxnnl.so`（bellv100 图 API，65 个内嵌 `.mida` ELF/686 个预编译 kernel；o3-experiments 已在 O3 上跑通 RMSNorm/Softmax/GGML unary 等）。NBG 编译链作为离线编译器成果保留；FSR4 的 NPU 执行需改走 xnnl kernel 路线（未完成，`notes/npu-fsr4-nbg.md` §8）。
5. **交付物**：`out/fsr4_yingtian/`（1080p/320x240 的 TOSA MLIR、VGF、manifest、验证 JSON，以及 `device_run/` 下的真机输出与对比）、`out/fsr4_yingtian_npu/`（FSR4 NBG 64×40/1080p + `fsr4_64x40_{input,ref_out}_nchw.f16` + manifest）、`sdk/`（927 MB 便携包：GPU/NX 工具链 + NPU 离线编译器与执行器 `sdk/npu/` + fsr4 代码/模型/权重 + 设备端 scenario-runner + 上机脚本）、`notes/`（全套 md 技术记录 + 辅助文本）、`tools/{fsr4,npu}/`（源代码）、`rom/`（OS4.0.21.0 原包与解包结果）、`artifacts/`（Mac 项目拷贝、web 资料、内核源码等）。
6. **真机 GPU/NX 验证（本轮完成）**：`sdk/nx/build-android/scenario-runner` + `fsr4_320x240.vgf`/`fsr4_1080p.vgf` 在平板（Mali-G2-Ultra-NX MC16，Android 17/API 37，**16 KB 页**）上经 `VK_ARM_data_graph` 执行成功：320×240 输出 (1,240,320,8) fp16，与 host 仿真**逐位一致**（ndiff 96.4964%、maxdiff 1.2236、SNR 29.22 dB）；1080p 输出 (1,1080,1920,8) fp16，与 host 仿真**逐位一致**（ndiff 96.5965%、maxdiff 1.6343、MSE 0.004268、SNR 28.96 dB）。设备端 setup（资源+会话，会话内存 126.6 MiB）约 3.0 s、10 次排队 dispatch 共 456 ms（≈45.6 ms/帧，≈22 fps；单次 171 ms 含 fence 与 33 MB 写回），驱动接受全部 14 pass 的 `pro_int` 降级（p0 f32 卷积/乘法、p13 f32→f16）。详见 `notes/device-vgf-validation.md` 与 §8.4。
7. **FSR 4.1.2 Lite（用户 m04153；「能用 NPU 的都在 NPU」m04343/m04355）端到端完成**：
   - **NPU**：逆向 `xnnlConvCreateGraph`/`xnnlConvDataReorder`/`xnnlConvGetDataReorderSize`/`xnnlSetEpilogue*` ABI（12 参数、descriptor 布局、权重块布局 `[IC/16][KH][KW][OC][IC%16]`、per-channel xScale/xBias per-tensor cScale 量化、SDP reordered epilogue 数据），在 O3 上跑通 int8/fp16 conv（`notes/xnnl-conv-abi.md`）。
   - **Lite 网络**：导出 `pack_fsr412_lite_weights.py` 的 15 层 conv（3×3 s1、1×1、k2s2 展开、两路 depth_to_space2 拆分）为 `lite_weights.bin`；自写 `tools/npu/src/fsr412_lite_npu.cpp`（15 层、relu/concat/add/d2s 胶水、k3s3 输出整除约束/scatter-pad 处理），生成 `xnnlConv*` 图并执行；**与 `lite_ref.py` 逐字节一致**（8×12、16×16、64×40、540×960 全部 ndiff=0/8,294,400，输出 sum=-36,855,141，TOTAL 280 ms；权重与 ABI 详见 `notes/npu-fsr412-lite.md`）。
   - **GPU 侧**：采用官方 AMD 预编译 SPIR-V（0000=prepass、0009=K1、0013=K2；`fsr412_lite.c` NPU 零拷贝路径只跑这三者）；写 `tools/fsr412/src/lite_harness.cpp`（纯 Vulkan compute，不依赖 DroidDeck 层；host lavapipe + 真机 Mali 均验证）；产物 `tools/fsr412/make_test_input.py`、`lite_demo.py`、`out/fsr412_lite_demo/`。
   - **验证**：prepass host vs Mali：x0 仅 51/8,294,400 元素 ±1 LSB，reproj maxdiff 4.9e-4；post host vs Mali：meanabs 1.9e-4；整链输出范围 [0.080,0.950]，R 相关 0.9985（旧 0.9953），Laplacian 方差 0.000332（旧错位 0.000714）（最近邻 0.000198，双线性 1.91e-5）；输出通道 3=通道 2（Lite 设计，vec4(v.xyz,v.z)）。
   - **计时（真机冷启动）**：pre GPU=14 ms（dev/res/record 31/105/21 ms），NPU=279 ms（15 次 launch+sync 合计仅 37 ms，其余为权重重排/host↔device 拷贝/CPU 胶水），post GPU=14 ms（dev/res/record 24/201/49 ms）；整帧墙钟约 0.9–1.0 s。
   - **性能优化（12:40 完成）**：`tools/npu/src/fsr412_lite_npu_opt.cpp`（源/bin 已入 `sdk/npu/fsr412_lite/`）把 descriptor/reorder/instantiate 全部并入 init（~3 ms）、设备缓冲常驻并用 VA 直连免去层间拷贝、CPU 胶水在 device-mapped 缓冲上用 NEON 向量化（relu/add/concat/clamp-add/d2s+add 融合，`mem_cache_start/end` 成对）；修复漏 `cache_start` 的偶发脏读后，540×960 帧 **NPU 279→~58 ms**（12 次 52.6–65.9 ms，均值 ~57.7；launch+sync ~25 ms，胶水 ~33 ms），输出 md5 `98eb12b1…` 与参考一致（12/12）。默认 `O3NPU_CU=2, O3NPU_PERF=2`（CU≥6 挂起勿用）。结合 pre+post≈28 ms，核心帧时可到 ~0.1 s 级（`notes/fsr412-lite-perf.md`）。
   - **单进程帧循环（14:10 完成）**：`tools/npu/src/fsr412_lite_frameloop.cpp`（源/bin 已入 `sdk/npu/fsr412_lite/`）把 Vulkan prepass 0000 → NPU 15 层（子图合并 `{{0,1},{2},{3,4},{5},{6},{7,8},{9},{10},{11,12},{13,14}}`，10 次 launch）→ K1 0009 + K2 0013 串联在同一进程。真机 10 帧平均：**默认 86.1 ms/帧（min 74.3/max 93.6；pre 21.9 + npu 44.2 + post 18.6）≈11.6 fps**，`--zero-pre` 82.2 ms（pre 17.2 + npu 46.0 + post 17.5）；末帧 `out.rgba16f` md5 `ed6a2ac6…`，x0/x0_npu/reproj 与分进程基线 md5 全部一致（`notes/fsr412-lite-frameloop.md`）。优化要点：K1/K2 只读 scratch 的 NPU 输出区（`NPU_OUT_BASE=16687104`，`X0_REGION=8,342,464`），pre scratch 留在 GPU 显存；host 回读改用 `HOST_VISIBLE|HOST_CACHED` + `vkInvalidateMappedMemoryRanges`，消除 v1 中从 GPU 写过的 uncached 缓冲读 25 MB 导致的 ~30 ms；post 用一次 `vkCmdCopyBuffer(stg_npu→scratch@NPU_OUT_BASE)`；out/reproj 仅末帧回读。 **OpenMP 胶水并行（14:15）**：把 relu/add/concat/clamp/d2s/x0 提取等 CPU 循环并行（`-fopenmp -static-openmp`，默认线程=设备 10 核）后，20 帧均值 **45.2 ms/帧（min 36.0/max 67.5）**、60 帧连续 **47.2 ms（≈21.2 fps；pre 14.9 + npu 18.0 + post 13.7）**；md5 仍为 `ed6a2ac6…`；60 帧 thermal_zone 约 25–35→45–55 °C；**2400 帧长稳压测（约 144 s）**：均值 55.2 ms/帧（≈18 fps；pre 16.3 + npu 23.5 + post 14.8），md5 仍 `ed6a2ac6…`，稳态温度 gpu 52–53 / npu 59–61 / soc 70–71 / batt 31 °C，负载电流 1.72–1.93 A @4.40 V ≈ 7.6–8.5 W，结束降至 0.64 A。 **两槽流水线（14:27 实现、14:29 验证）**：`fsr412_lite_pipeline`（源/bin 入 `sdk/npu/fsr412_lite/`）用两帧 slot 双缓冲（hist/reproj/recur/exposure/outimg、scratch、描述符集、命令缓冲、fence 各两份）实现 pre(i+1) 与 npu(i)/post(i) 重叠；输出 md5 仍 `ed6a2ac6…`；**2400 帧干净 soak：均值 29.0 ms/帧（min 21.3 / max 59.6；npu 26.6 + post 1.2，pre 等待≈0）≈34.45 fps（墙钟 69.66 s）**，稳态温度 gpu ~50–52 / npu ~57–59 / soc 64–68 / batt 31 °C，电流 1.5–2.3 A @ ~4.4 V（≈6.7–10 W）。

---

## 1. 用户目标

> 用户（m00002）："设立一个目标，对小米平板9 pro max 的系统进行逆向，下载对应的澎湃系统；重点是玄界O3的GPU驱动+NPU的编译工具，用来编译玄界专用fsr4的文件，你可以在macos ssh找到一些内容，也是小米 pad项目，你找找，现在连不到平板，你全网搜索有没有相关内容，如果没有，我们就自己反编译构建工具链和sdk。你有1000个轮次。"

对应地：目标已注册（1000 轮上限），任务树 `tree-e030d91fe31aff2b` 覆盖 ROM 获取/解包、GPU/NPU 栈调研、FSR4 模型与工具链、上机验证、交付。

---

## 2. 设备与系统画像

| 项 | 值 | 证据 |
|---|---|---|
| 机型 / 代号 | Xiaomi Pad 9 Pro Max / **yingtian**，型号 M367FC，13.3" 3408×2272 | xmfirmwareupdater、payload metadata、vendor build.prop |
| SoC | **XRing O3**（3nm，10 核 CPU，ARMv9.3-A） | 公开报道 + `ro.soc.model=O3`、`ro.board.platform=xring_o3_asic` |
| 系统 | HyperOS 4 / **OS4.0.21.0.XBMCNXM**，Android 17（SDK 37），安全补丁 2026-10-01 | payload metadata `post-build=Xiaomi/yingtian/yingtian:17/CP2A.260605.016/17OS4.0.261111.170143747.XRPDCN.S:user/release-keys` |
| 页面/内存 | 16 KB page，gralloc 1730，first_api_level=37 | `vendor/build.prop` |
| GPU | Arm **Mali-G2-Ultra NX**（16 核，8 个带 NX 神经加速块；宣传 36 TOPS AI；GPU 内置 AI 超分/插帧） | `libGLES_mali.so` 字符串、`mali_kbase.ko` 参数、Arm 文档 |
| NPU | VeriSilicon **VIP9000**（MP6，`PID0X1000002B`）+ 小米 xnnl/xnumd | `vendor/etc/npu/compiler/*.config`、`libxnnl.so`/`libxnumd.so` |
| 显示 | `xring_drm`（DRM） | O1 内核参考 + omarchy PR 日志（`XiaoMi,Xring_o3-q81a-pad`） |

官方包（cdnorg 主源，`cdnorg.d.miui.com/OS4.0.21.0.XBMCNXM/`）：
- 卡刷：`yingtian-ota_full-OS4.0.21.0.XBMCNXM-user-17.0-43f94e5be8.zip`，MD5 `43f94e5be8e23ef702d69c11d6fed67e`（**已下载并校验**，`rom/`）
- 线刷：`yingtian-images-OS4.0.21.0.XBMCNXM-user-20261112.0000.00-17.0-cn-1153028aee.tgz`（12.9 GB，MD5 `1153028aeea798d117471462ff35a51b`，未下载）
- 其他版本：4.0.3.0 / 4.0.7.0 / 4.0.10.0 / 4.0.11.0 / 4.0.13.0 / 4.0.15.0 / 4.0.16.0 / 4.0.19.0 / 4.0.21.0（后缀均 XBMCNXM；XMF 列表）
- 增量包：4.0.16→4.0.21（2.38 GB）、4.0.19→4.0.21（134 MB）
- 注意：`bigota.d.miui.com` / `hugeota.d.miui.com` 对 NAS 出口返回 403；`cdnorg` 可用（多连接经 Mac 代理隧道 ~6 MiB/s，单连接 ~210 KB/s–1.2 MB/s）。

详细清单见 `notes/rom-inventory.md`、`notes/web-research.md`。

---

## 3. 系统逆向进展

### 3.1 包与解包
- `rom/yingtian-ota_full-...zip`（10.59 GB）内为 `payload.bin`（10,591,921,532 B）+ `META-INF/*` + `payload_properties.txt`；`payload-dumper-go` 解出 **45 个分区镜像**到 `rom/images/`（product 6.66 GB、odm 3.1 GB、system 945 MB、vendor 675 MB、system_ext 656 MB、mi_ext 585 MB、vendor_boot 205 MB、boot 100 MB、vendor_dlkm 40 MB、dtbo 25 MB 等）。
- 镜像为 **EROFS**；用 Debian 12 的 erofs-utils 1.5（`tools/erofs/usr/bin/fsck.erofs`）解出 `rom/vendor_root`（1.2 GB）、`rom/vendor_dlkm_root`、`rom/system_ext_root`。

### 3.2 内核源码（缺口）
- `MiCode/Xiaomi_Kernel_OpenSource` 274 个分支中没有 yingtian / lhasa / O3；最新只有 `dijun-v-oss`（Xiaomi 15S Pro / Pad 7 Ultra，玄戒 O1，含 `drivers/gpu/arm/avalon_r49p1-*`、`xring-modules/drivers/hpc`、`npufreq` 等）与 `shuntian-x-oss`（Pad 9 Pro，高通 msm，不是本机）。
- 结论：O3 内核**未开源**，O1 源码只作同族参考（如 kbase 参数、hpc 驱动接口）。已落盘 `artifacts/web/kernel/`。

### 3.3 macOS 上的小米 Pad 项目（已通过 SSH 找到并分析）
- 主机 `Orange@192.168.233.132`（NAS 用 `~/.ssh/mac_re` 直连 SSH 可用；dsh-ssh 工具因 DBus keychain 失败，未使用）。
- Mac 上是 **DroidDeck**（基于开源 DroidDeck 0.8.0085 的 fork）并改造了 `fsr4` 目录：
  - `fsr4/layer/`：`VK_LAYER_DROIDDECK_upscale` Vulkan 层（GPL-3.0，派生自 Winlator-NeuralScale / `fsr4vk` + `fsr4-hexagon`），含 `fsr411_full_gpu.c`（FSR 4.1.1 Full INT8 GPU DP4a，28 个 SPIR-V pass + `fsr411_full_zc_s8.wpack` 从数据目录加载）、`fsr412_lite.c`（4.1.2 Lite，GPU DP4a/NPU）、`fsr4_qnn.c`（Hexagon QNN，102 KB）、`fsr4_pipeline.c/h`、`fsr4_layer.c` 等；`fsr4-extra.tar` 仅 7 个源文件（无 shader/权重）。
  - **该层只支持高通 Adreno/Hexagon（QNN/FastRPC/AHardwareBuffer），没有任何 XRing/Mali support**，其 wpack 打包脚本与 SPIR-V（4.1.1）才是现有资产；不能直接用于 O3。
  - DroidDeck 的 `libs` 带了 `libxnnl.so`/`libxnumd.so`（Mac 版）与 `xnpu_api.c`/`xnumd` 封装，用于 NPU 帧插值/超分实验，已在设备验证过 DemoAdd / gridSample / frameInterpolation 三个内核可跑。
- 因此 Mac 项目的价值 = NPU API 逆向参考 + FSR4 Vulkan 层架构参考；GPU 侧真正可用的是 O3 驱动自带的 NX/TOSA 路径（见 §4）。

### 3.4 设备自带超分资产
`vendor/etc/gpu/xgameplus/`：`fsr1.0*.spv`、`xsr1.0.*.spv`、`xsr2.0.{comp,frag,vert}.spv`、`lut_128_128_R16F.bin`；`egl/libxgameplus.so`；`etc/gpu/vulkan_blur.bin`、`white_list/gpu_config.json`（按包名放行 gles/vulkan feature）。说明小米自己的超分走 GPU 侧 SPIR-V，而不是 NPU。

---

## 4. GPU 栈与工具链（NX 路线）

### 4.1 驱动事实
- 用户态：`vendor/lib64/egl/libGLES_mali.so`（101,171,544 B，DDK `Avalon-r56p0-15bet0`，GLES + Vulkan ICD 一体）；`vendor/lib64/hw/vulkan.mali.so`（133,224 B Android Vulkan HAL）；`vendor/firmware/mali_csffw.bin`（344,064 B，CSF 固件）。
- 内核：`mali_kbase.ko` `.modinfo` `version=r56p0-15bet0 (UK version 1.39)`、`import_ns=DMA_BUF`、`softdep=pre: memory_group_manager`，参数含 **`neural_allowed_mask`**（" restricts which neural accelerator cores any CSG can enable"）、`csf_firmware_log_buf_size` 等；另有 `xr_gpufreq.ko`、`gpu_hotplug_cdev.ko`。
- 驱动字符串/符号暴露：`VK_ARM_data_graph`、`VK_ARM_data_graph_instruction_set_tosa`、`VK_ARM_data_graph_neural_accelerator_statistics`、`VK_ARM_data_graph_optical_flow`、`VK_ARM_neural_accelerator`、`VK_ARM_tensors`、`VK_ARM_tensor_controls`；"Convert Tosa operations to LinAlg"、`tosa-conformant tensor`、`expected one of [pro_int, pro_fp, none] for supported TOSA profiles`、`Begin building a Dispatch Neural item`、`vkCreateDataGraphPipelinesARM`/`vkCmdDispatchDataGraphARM`/`vkCreateDataGraphPipelineSessionARM` 等。
- 结论：**O3 的"GPU 驱动 + NPU 编译工具"就是 Mali DDK 的 data graph/TOSA(NX) 编译能力**；公开侧对应 Arm ML for Vulkan（VK_ARM_data_graph）+ NX-101 的 Model Converter / Scenario Runner。DDK 未暴露离线编译器二进制，也不需要：TOSA MLIR 交给驱动在运行时编译到 NX。

### 4.2 已搭好的 host 工具链（`notes/nx-sdk-setup.md` 有完整记录）
- **Model Converter 0.10.0**：`tools/mlvenv`（Python 3.11）+ `tools/ubuntu2404`（Ubuntu 24.04 的 libc 2.39 / libstdc++ 6.0.33 等，绕过宿主 glibc 2.36）；包装脚本 `tools/model-converter` 用 Ubuntu loader 运行。验证：`tools/model-converter --tosa-flatbuffer --input nx/test/matmul.mlir --output matmul.tosa` 与 `--input matmul.tosa --output matmul.vgf`（`tools/mc09` 是 0.9.0，仅作备用，不用于正式 VGF）。
- **Scenario Runner**（host + Android）：按 NX-101 固定 revision 拉取 `nx/third_party/{Vulkan-Headers,flatbuffers,vgf-lib,scenario-runner,argparse,json,SPIRV-Headers,SPIRV-Tools,glslang}`（`nx/fetch.sh`）；host 构建产物在 `nx/build-android/`（CMake 4.5.1 + NDK r27c，API 35）：`scenario-runner`（aarch64，186 MB，动态依赖仅 `libdl/liblog/libm/libc`）、`libscenario_runner_jni.so`。
- **host 运行栈**：Lavapipe（`/usr/share/vulkan/icd.d/lvp_icd.json`）+ Arm 仿真层 0.10.0（`tools/emul10`，`VK_LAYER_ML_Graph_Emulation` + `VK_LAYER_ML_Tensor_Emulation`）；`nx/hostrun.sh` 封装好 loader 与环境变量。诊断细节：仿真层需要较新的 glibc，通过 Ubuntu loader 统一启动无用；当前运行栈组合已被 `nx/hostrun.sh` 验证可用（1080p 整链 14.4 s）。
- 中间表示：TOSA 1.0/1.1 的 int8/fp16/fp32 语义经仿真层验证可用（`tools/fsr4/` 探针见 §7）。

---

## 5. NPU 栈逆向与离线 NBG 编译器（xnnl 备选 + OVX/TIM-VX 编译闭环）

- 设备文件：`vendor/lib64/{libxnnl.so, libxnumd.so, libxnn*.so, libNPURuntime*.so, libNBGlinker.so, libOpenVX*.so, libVSC.so, libOpenCL.so, libSPIRV_viv.so, libCLC.so, libnpu_ainr.so, ...}`；`vendor/etc/npu/compiler/VIP9000NANOQI_MP6_PID0X1000002B.config`、`models/{ainr/*.bell, aon/*.nb}`；`vendor/nnemodel/*`（aiclose/aiopen/asc_int8/pad/voiceprint）；内核模块 `hpc-*.ko`（`/dev/hpc-cdev`、xrp）。
- `libxnnl.so`：设备版 8,716,144 B，与 Mac 拷贝同尺寸但哈希不同（设备 `278c8a129fcc6de5fbe480da233e55ea`，Mac `2d4391880e594a8cc237dee3811b57b6`）；`libxnumd.so` 两边一致（`5ffb1c260627600807a6f21fc1201ee1`）。设备版含 65 个内嵌 `.mida` ELF（自定义 NPU ISA，LLD 16.0.6 构建，ET_EXEC、machine=288），共 686 个 kernel；每个 kernel 带 `.k_text/.k_abi/.k_arg/.k_info`。**xnnl/mida 路线没有设备端内核编译器**（小米构建机用 `compile_discrete_mida_genrule`/`bellv100` 预编），只能组装预编译 kernel。
- API 面：`libxnnl.so` 导出 699 个 xnnl* 符号（`xnnlCreate`、各算子 `xnnl*CreateGraph`、`xnnlGetDiscreteElfCount/Data/Name/Size` 等）；`libxnumd.so` 提供 mida 驱动/UMD 接口（`midaDeviceGet`、`midaModuleLoadData/GetFunction`、`midaGraph*/midaSubgraph*/midaStream*` 等）。
- 参考实现：`j4ger/o3-experiments`（Xiaomi 18 Fold / lhasa，同代玄戒 O3 NPU）已给出可用的 xnnl 图 API 调用范式（`xnnlCreate` → 算子 `CreateGraph` → `midaSubgraphCreate/Instantiate` → `midaStreamLaunchSubgraphAsync`），以及 mida 子图和 65 内核 ABI 的详细逆向（`artifacts/web/npu/o3-experiments`，`notes/xnnl-graph-api.md`、`notes/xnnl-reverse.md`、`notes/mac-npu-analysis.md`）。其 NPU 可直接执行 RMSNorm/Softmax/RoPE/LayerNorm/Gather/GroupNormV2/Unary/GLU 等；卷积类 kernel 共 5 个（`conv.mida` 的 convSplitHW、`dwconv.mida` 的 dwConvGeneral/OptiK1x1、`pad*`、`concat*`），**没有 1x1 专用 conv，也无证据支持 16ch int8 FSR4 卷积在全部分辨率正确运行**。
- **离线 NBG 编译闭环（本轮已验证，详见 `notes/npu-fsr4-nbg.md`）**：
  - 设备带完整 VeriSilicon 编译栈：`libovxlib.so`（1.2.19，`vsi_nn_GenerateNBG`）、`libOpenVX.so`/`libOpenVXU.so`（`vxGenerateNBG`）、`libVSC.so`（11.4 MB，`gcSHADER`/`vsc_*`）、`libCLC.so`（2.4 MB）、`libArchModelSw.so`（架构模型/量化校验）、`libNBGlinker.so`、`libNNArchPerf.so`、`libGAL.so`。设备模型以 `.bell`/`.nb` 存在 `vendor/etc/npu/models/`。
  - 做法：`tools/npu/make_rootfs.py` 用 `rom/vendor_root/lib64` + `rom/system_root` 搭符号链接 rootfs；`tools/npu/src/prop_shim.cc` 强符号覆盖 Android `property_get`/`__system_property_get`，把 `vendor.VIV_GPU_FILE` 指向 config（libGAL 的 `gcoOS_GetEnv` 在 qemu 下无属性服务会返回成功但输出空指针 → SIGSEGV）；NDK r27c 编出 `libtim-vx.so`（18.7 MB）与生成器；`qemu-aarch64-static -L tools/npu/rootfs` 运行。身份查询（TIM-VX Context 初始化后）：`chip_model=0x9000`、`chip_revision=0x9205`、`chip_product_id=0x0509000b`、`eco=0x60000000`、`customer=0x1000002b`。
  - 单算子探针先出 `8600 B` Erf NBG；随后把 FSR4 全 14 pass 编为 103 op 图（`tools/npu/gen_fsr4_timvx.py` + `src/fsr4_builder.h`）：int8 conv/deconv 配 int32 量化 bias（`b_i32=round(bias_f16*in_scale*w_scale)`，zp=0）、p0 fp16 conv→DataConvert、分组输出拆半/切片残余/残差 Add（Add 输出 scale 必须取 conv 的 out_scale）、p13 DeConv int8 入 + fp16 出；**产物 `fsr4_64x40.nbg` 417,360 B、`fsr4_1080p.nbg` 6,307,384 B**，解析 `VPMN 1.33 / product 0x1000002b / v1-fixed / layer_count=56`。
  - 支持矩阵（编译级）：int8 Conv2d 3×3/1×1/k2s2/32ch、fp16 Conv2d、int8 DeConv→int8/fp16（int32 bias）、分组 DeConv 64→32/32→16、DataConvert 全向、Add/Relu/Slice+Concat 均通过；**`i8→f16 conv` 与 `fp16 bias deconv` 被编译器拒绝**（生成器已绕开）。
  - **加载级已验证**：`fsr4_timvx_run`（TIM-VX `ops::NBG` 载入 NBG，`sdk/npu/bin/`）在 qemu 下对 64×40 NBG 报 `Compile status=1`，即厂商 OVX/TIM-VX NBG 加载器（`vsi_nn_op_nbg`→`vxoBinaryGraph_LoadNBG`）接受该 NBG；反证：截断到 100 B 的同一 NBG 同路径 `Compile status=0` 并报 `Create node[0] NBG fail`（`vendor/xring/ai/compiler1225/.../vsi_nn_graph.c:compute_node:447`），随机字节 NBG → SIGSEGV。但 qemu 无 NPU 硬件，`Run status=1` 为 no-op（真实/零输入输出均全零，日志无错误）。**真机（2026-12-16）**：设备端生成 64×40 NBG 与 host 逐字节一致（需 `libNNVXCBinary.so`/`libOvx12VXCBinary.so` 可读副本）；`fsr4_timvx_run` 设备上 `Compile=1/Run=1` 但输出全零——O3 无可用 NBG 运行时（O1 sft ABI 不匹配，详见下条与 §8）；解析器提示 `version exceeds pinned public TIM-VX parser maximum`（1.33 > 公开解析器上限，结构未报错）。IO 布局：TIM-VX WHCN 张量 `{W,H,8,1}` 的内存布局是 **NCHW** `(8,H,W)`（TIM-VX `docs/Programming_Guide.md`："WHCN in OpenVX is NCHW in Caffe"），测试向量已按此准备；权重 OIHW。
- FSR4 与 xnnl 路线的关系：把 FSR4 14 层 int8 网络映射到 686 个预编译 xnnl kernel 仍需完整 ABI（参数布局、TMA、tiling）逆向，且需 root/权限；**真机结论（§5 上条）表明 NBG 路径在 O3 上无可用运行时（`libNPURuntime` 为 O1 遗留 ABI），因此 O3 NPU 上执行 FSR4 只能走 xnnl 图 API（`xnnlConv*`/`xnnlCreateTensorDescriptor` 等，见 `notes/xnnl-graph-api.md` §1.7）**，该工作未在本轮完成。NX（TOSA/VGF）是 GPU 侧主线且已在真机验证成功。

Mac 侧 NPU 的旧实验（DroidDeck `xnpu_api.c`/`xnpu_upscale2x`/`xnpu_frame_interp`）证明设备可加载并运行 gridSample/frameInterpolation 等 NX 无关的 xnnl 内核；本阶段没有把它作为主线。

---

## 6. FSR4 模型前端（4.0.2 INT8 balanced）

- 来源：`Uklosk/FidelityFX-SDK-2.0.0`（Arm 官方 MIT 镜像）中 `upscalers/fsr4/internal/shaders/fsr4_model_v07_i8_balanced/`：`passes_{1080,2160,4320}.hlsl`（ML2Code 生成）、`pre.hlsl`、`post.hlsl`、`initializers.bin`；对应 ONNX 名称 `fsr4_model_v07_i8.onnx`（Release7/Balanced）。另有 `Rolaand-Jayz/RE-of-FSR-4.1.0-Upscaling`（4.1.0 78 张量结构规范）作对照。
- 前端解析（`tools/fsr4/parse_hlsl.py` → `tools/fsr4/model.json` 403,521 B）：
  - 14 个 pass：`conv2d_k2s2b_fp16`（p0）→ `convnext_block`（p1）→ `convnext_block`（p2）→ `conv2d_k2s2b_quantized_output`（p3）→ `fasternet_block`（p4,p5）→ `conv2d_k2s2b_quantized_output`（p6）→ `fasternet_block`（p7,p8）→ `fasternet_block_ct2d_add`（p9，64→2 组）→ `fasternet_block`（p10，32→1 组）→ `fasternet_block_ct2d_add`（p11，32→1 组）→ `convnext_block`（p12）→ `convnext_block_ct2d`（p13，8 通道 fp16 输出）。
  - 106 个张量、78 个权重（raw bin，合计 126,992 B；`extract_weights.py --verify` 通过）；权重布局：conv 为 `[cout][ky][kx][cin]`（NHWC 源），transpose_conv 为 `[ky][kx][cout][cin]`。
  - 语义：per-tensor int8 量化；HLSL `round()` 为 RNE + clamp [-128,127]；ReLU 为 `clamp(round, 0, 127)`；CNB = dense 3×3 conv（16→16，groups=1）+ 1×1 expand（→32，ReLU）+ 1×1 contract（→16）+ 残差（输入 int8×in_scale），fp32 累加；FNB = 部分 3×3（grouped partial conv，前半通道卷积、后半通道直通拼接）+ 1×1 expand（→2×C，ReLU）+ 1×1 contract + 分组残差/tensor 输出（两组 scale）；p9 = FNB（32ch@480×270，残差来自 p5 skip）+ CT2D 2× + skip add（p5），输出 2×32ch；p11 = FNB（16ch）+ CT2D 2× + skip（p2），输出 2×16ch；p13 = CNB（16ch）+ CT2D 2× → fp16 8ch（模型 filter 0..3 + recurrent 0..3）。
  - 输入/输出合同：`NHWC_inputs` fp16 形状 [1,H,W,8]（7 个有效通道：`2*Y_current-1, 2*Y_history-1, color_distance, 2*recurrent0-1..2*recurrent3-1`，第 8 通道必须为 0）；输出 `fused_quantized_NHWC_output` fp16 [1,H,W,8]（`model_filter0..3, recurrent0..3`）。`pre.hlsl`（7→16ch、2×2 stride2 fp16 conv，`downscale_quantizationScale=0.012475206516683102`，bias fp16 在 fp32 累加后 round）和 `post.hlsl`（CNB_CT2D<8> + 显示输出）属于 ZN/显示阶段，不在本次 ML 图内。
- 参考实现 `tools/fsr4/fsr4_ref.py`（NumPy，49 KB）：逐 pass 结果（`tools/fsr4/tests/fsr4_ref_64x40_seed0.npz`、`fsr4_ref_320x240_seed7.npz`，含每 pass 张量与尺度）与 GLSL/WebGPU 参考逐位一致（web-intel 报告）；1080p 参考 15.4 s（`/tmp/fsr4_ref_1080p_seed0.npz` 153 MB）。已知不确定项：p0 的 fp16 累加顺序（dot2add 语义）未在真 GPU 上实测；p13 输出 fp16 的双段舍入。
- **WGSL 后备路径**（`notes/fsr4-frontend.md` §11）：`tools/fsr4/wgsl_plan.py`（→ `wgsl_plan.json`、`wgsl_weights.bin` 122 KiB、`wgsl_bias.bin`）、`tools/fsr4/fsr4_wgsl.wgsl`（5 entry：`p0_fp16`/`conv2d_i8`/`fnb_partial`/`ct2d_i8`/`ct2d_fp16`，uniform `Cfg` + 5 storage bindings）、`tools/fsr4/wgsl_run.py`（wgpu-py 0.33.0，本机 lavapipe/llvmpipe CPU）、`tools/fsr4/compare_wgsl.py`、`tests/fsr4_wgsl_{64x40,320x240}.npz`。验证：64×40 全 14 pass 与 NumPy ref **逐字节一致**（pass13 fp16 0/20480）；320×240 仅 pass00 1/307200 元素差 1 LSB（`q=-112.50001` 舍入边界 tie），级联后 pass13 max|d|=0.81、mean=0.0052。p0 `dot2add` 累加顺序在 320×240 上也仅 1 个 tie 点差 1 LSB（99.9997% 一致），但真实 RDNA/DXIL 的精确舍入仍是遗留不确定项。WGSL 路径未在目标 Android/Mali 设备上验证；它可作为 NX 路线不可用时的 Vulkan 计算着色器后备实现。

---

## 7. TOSA 降级与编译（`tools/fsr4/lower_tosa.py`，无外部依赖，纯 NumPy 权重加载 + MLIR 文本生成）

### 7.1 设计
- **INT8 profile**：所有中间状态 int8 `(1,H,W,C)` NHWC；conv 用 `tosa.conv2d`（i8×i8→i32，bias i32，`acc_type=i32`）、转置卷积用 `tosa.transpose_conv2d`（TOSA 权重布局 [CO,KH,KW,CI]，从 raw [KH,KW,CO,CI] 转置），padding 用显式每维对；深度卷积用 `groups=in_channels` 的 `conv2d`（权重对焦）。
- **定点缩放**：每层选 K = clamp(floor(log2(2^30/B)), 8, 24)，B 为该层输出最坏幅度界；残差/偏置在 `i32` 域按同一 K 折叠，`tosa.rescale` 用逐通道 32 位乘子（`multiplier ∈ [2^30,2^31)`，`shift` 随之），`rounding_mode=SINGLE_ROUND`；ReLU 用 `tosa.maximum` 与 0 常量（i32）。
- **分组输出**（FNB/FNB_CT2D 的 2 组 scale）：对结果做逐通道 `rescale` 到两组输出 scale（per-channel multiplier）。
- **特殊 pass**：p0 用 f32 `tosa.conv2d`（fp16 权重转 f32）+ `tosa.mul` 乘 `1/0.012475206516683102` + `tosa.cast`→i8（因为需要 1/scale 的舍入；无 TOSA fp16 算子）；p13 先 `tosa.cast` i32→f32、`tosa.mul` 2^-K、`tosa.cast`→f16（最终输出 8 通道）。p9/p11 的 skip 用 `tosa.add` i32（将 skip i8 经逐通道 rescale 到当前 K）后再 rescale。
- **TOSA 约束证实**（`tools/fsr4/test_quant.py`、`validate_tosa.py` 探针）：rescale 支持 i8↔i32、i32→i8（饱和 [-128,127]）；conv2d f32 可用（maxdiff 0–1e-6）；cast f16→i8 为 RNE + 饱和，f32→f16 为 RNE；`maximum` 需要相同元素类型（i32 可用；i8 被拒）；`tosa.add` f32 广播可用；mul 的 shift 对 f32 必须为 0；常量 literal 需显式类型且多维需嵌套数组；`slice` 需要显式 !tosa.shape 操作数；`transpose_conv2d` 可用。
- 生成 `out/fsr4_yingtian/fsr4_1080p.tosa.mlir`（667,581 B，872 行）与 `fsr4_320x240.tosa.mlir`；kernel 数：每个 pass 1–3 个 conv/其他算子，共约 60+ TOSA ops。

### 7.2 编译与运行
```bash
# 生成 1080p MLIR 并编译 VGF（0.04 s）
tools/model-converter --tosa-flatbuffer --input out/fsr4_yingtian/fsr4_1080p.tosa.mlir --output out/fsr4_yingtian/fsr4_1080p.vgf --require-static-shape
# host 整链验证（Lavapipe + 仿真层），用 Python 参考对比
tools/mlvenv/bin/python tools/fsr4/run_full.py --ref tools/fsr4/tests/fsr4_ref_320x240_seed7.npz --workdir /tmp/fsr4_320 \
  --emit-mlir out/fsr4_yingtian/fsr4_320x240.tosa.mlir --emit-vgf out/fsr4_yingtian/fsr4_320x240.vgf --report out/fsr4_yingtian/validation_320x240.json
```
`build.py` 可一键重建 MLIR+VGF+manifest（`--h --w --outdir --name --report`）。

### 7.3 产物
- `out/fsr4_yingtian/fsr4_1080p.tosa.mlir`（667,581 B）、`fsr4_1080p.vgf`（175,008 B）
- `out/fsr4_yingtian/fsr4_320x240.tosa.mlir`（666,845 B）、`fsr4_320x240.vgf`（175,024 B）
- `manifest_1080p.json` / `manifest_320x240.json`（sha256、尺寸、IO 合同、工具链版本）、`validation_1080p.json` / `validation_320x240.json`
- 注意：**VGF 大小与分辨率几乎无关（约 175 KB）**，因为权重全部内联为常量、不依赖外部初始值文件；分辨率相关的 shape 在 data graph 的 tensor 描述里。图内不含 `pre.hlsl`（7→16ch）与 `post.hlsl` 阶段，输入即 8 通道（7 有效 + 1 零），输出为 8 通道 fp16，对应 TOSA 模型的边界。

---

## 8. 验证结果（host，Lavapipe + Arm ML 仿真层 0.10.0）

### 8.1 逐 pass（40×64，输入为参考的上游张量；`validate_tosa.py`）
| pass | 与参考的差异（int8 元素数） | 备注 |
|---|---|---|
| 0,1,3,5,6,7,8,10,11,12 | **0**（逐位一致） | 9/14 pass |
| 2 | 4 / 10240（±1） | 单图三连 CNB；0.04% 元素 |
| 4 | 1 / 5120（±1） | FNB |
| 9 | 13 / 5120（±1） | FNB_CT2D_ADD |
| 13 | 5145 / 20480（±1 fp16 ULP，max 0.015625） | 最终 fp16 输出；双段舍入差异 |
- 整链（14 pass 串联）40×64：p0/p1 精确，p2 的 4 个 ±1 经 int8 重量化与 3×3/1×1 混合逐层放大，到 p13 时 96.5% 元素不同、平均 0.0395、最大 0.8125。
- 单模块（14 pass 合一 MLIR）40×64 结果与分段链一致（96.5%、mean 0.03953、max 0.8125），排除"分段执行"偏差。

### 8.2 整链（单模块 VGF，host）
| 分辨率 | 运行耗时（host） | 不同元素比例 | 平均绝对差 | 最大差 | MSE | SNR |
|---|---|---|---|---|---|---|
| 320×240 | 3.79 s | 96.5% (592,874/614,400) | 0.0395 | 1.224 | 0.00427 | 28.98 dB |
| 1920×1080 | 14.42 s | 96.6% (16,024,204/16,588,800) | 0.0395 | 1.634 | 0.00427 | 28.96 dB |
（参考输出 std ≈ 1.83–1.84；范围约 [-25, 37]。）

### 8.3 误差归因与可信度
- 9/14 pass 逐位一致 → 图结构、权重加载、布局、分组/残差/skip 语义正确。
- 其余差异只出现在 int8 量化舍入边界（±1 LSB，0.01%–0.25% 元素），来源是 **HLSL fp32 舍入 vs TOSA 定点 K=12–19 位舍入** 的边界翻转；p13 的 25% 元素 ±1 fp16 ULP 来自输出 fp16 的"fp32→fp16→加 bias"两段舍入与 TOSA 单次 cast 的差别。
- int8 网络逐层重量化使单点 ±1 误差在后续层经过卷积/ReLU 扩散，整链最终 SNR 约 29 dB、均值 0.04 —— 这是**任何非逐位一致的定点重实现**都会有的现象（chain 的误差放大来自模型对舍入的敏感性，而不是某个 kernel 算错）。
- 已明确不能声称的：不能声称与 HLSL/GPU 逐位一致；host 用的是 Arm 官方仿真层（TOSA 语义）+ Lavapipe（CPU Vulkan）。**真机验证后**：设备输出与 host 仿真逐位一致，说明 Mali 驱动语义 = 仿真层语义；与 HLSL 的 29 dB 级差异仍是上述定点舍入边界问题。p0 的 fp16 累加顺序在 64×40 上无差异，1080p/320×240 仅按参考语义验证。
- 建议后续：若需要更接近/逐位一致，可将 K 提高到 23–24（需把 B 界收紧或分两段 rescale）或对边界像素做后校正；或直接对 HLSL 参考做逐元素比较归因。

复现命令与更多表格见 `notes/fsr4-tosa-validation.md`、`out/fsr4_yingtian/validation_*.json`。

### 8.4 真机验证（2026-12-16，Mali-G2-Ultra-NX，Android 17 / API 37）
- 设备：小米平板 9 Pro Max（`yingtian`，M367FC），GPU `Mali-G2-Ultra-NX MC16`（`IntegratedGpu, Vendor 0x13b5`），bootloader 锁定；root shell 仅用于运行 `/data/local/tmp` 下程序与读日志，未写系统分区。
- 运行器与步骤：`sdk/nx/build-android/scenario-runner`（aarch64，API 35，16 KB 页兼容）+ `libscenario_runner_jni.so` + 场景 JSON + `model.vgf` + `NHWC_inputs.npy`；`LD_LIBRARY_PATH=/data/local/tmp/fsr4_vgf:/vendor/lib64:/system/lib64`；`./scenario-runner --scenario scenario.json --output out`；结果 `out/__out.npy`。驱动仅提示 `VK_ARM_data_graph_neural_accelerator_statistics` 特性未启用（仅统计不可用）。
- 结果对拍（与 host Lavapipe+Arm ML 0.10.0 仿真）：320×240（`fsr4_320x240.vgf`，输入 `fsr4_ref_320x240_seed7.npz`）设备输出 (1,240,320,8) fp16，与参考 ndiff 592,874/614,400=96.496%、maxdiff 1.2236328125、mean 0.03949535、SNR 29.22 dB，与 host 输出 `np.array_equal=True`；1080p（`fsr4_1080p.vgf`，`/tmp/fsr4_ref_1080p_seed0.npz`）设备输出 (1,1080,1920,8) fp16，ndiff 16,024,204/16,588,800=96.5965%、maxdiff 1.63427734375、mean 0.039543、MSE 0.004268、SNR 28.96 dB，与 host 输出逐位一致。会话内存：320×240 4,915,200 B；1080p 132,710,400 B。
- 耗时：1080p setup（资源+会话，含驱动着色器编译）首次约 2.97 s；单次 dispatch→结果写回 171 ms（含 fence 与 33 MB 写回）；10 条 `dispatch_graph` 排队共 456 ms（≈45.6 ms/帧、≈22 fps）。设备被占用/负载高时 setup 可增至 ~36 s；**单次排队勿超过 10 条 dispatch**（50 条尝试导致进程 RSS ≈4.8 GB 并卡在 futex，已 kill）。
- 产物：`out/fsr4_yingtian/device_run/{device_out_320x240.npy, device_out_1080p.npy, device_validation_1080p.json}`；复现细节与日志时间戳见 `notes/device-vgf-validation.md`。

---

## 9. 交付物

### 9.1 SDK 便携包 `sdk/`（927 MB，镜像工作区布局，内部路径自洽）
```
sdk/
  README.md                  # 快速开始（host 复现 + 设备端步骤）
  docs/final-report.md       # 本报告
  docs/notes/*               # 全部技术记录（含 rom-inventory、web-research、gpu-nx-analysis、nx-sdk-setup、fsr4-*、xnnl-*、mac-npu-analysis、npu-fsr4-nbg）
  tools/fsr4/                # 编译器+模型+权重+参考+WGSL 后备路径+测试（run_full.py/build.py/validate_tosa.py/fsr4_ref.py/wgsl_*.py/fsr4_wgsl.wgsl/model.json/weights/tests）
  tools/{model-converter,mlvenv,ubuntu2404,sr10,emul10,mc09}   # host 工具链（0.10.0 converter + Lavapipe 仿真层 + scenario-runner）
  npu/                       # 玄戒 NPU 离线 NBG 编译工具链（49 MB）：README、bin（aarch64 生成器/执行器/探针）、src、scripts（含 build_runner.sh、npu_compare.py）、lib（libtim-vx.so+厂商编译期库）、include、out（64x40/1080p NBG+测试向量+manifest）、notes
  nx/hostrun.sh              # host 运行封装（相对路径）
  nx/build-android/scenario-runner, libscenario_runner_jni.so   # 设备端 aarch64 运行器（API 35）
  out/fsr4_yingtian/         # 1080p/320x240 的 MLIR、VGF、manifest、验证 JSON
  out/fsr4_yingtian_npu/     # 与 npu/out 相同（NBG + fsr4_64x40_{input,ref_out}_nchw.f16 + manifest）
  npu/fsr412_lite/           # FSR 4.1.2 Lite：lite_harness（GPU pre/post）、fsr412_lite_npu（NPU 15 层）、lite_weights.bin、lite_ref.py、export/compare 脚本、src、README、demo/（PNG+stats）
  out/fsr412_lite_demo/      # Lite 演示输出（输入/最近邻/双线性/Lite 1080p PNG、裁切对比、stats.json）
  device/{make_scenario.py, make_input.py, run_on_device.sh}   # 设备端脚本（GPU/NX 流程已在真机验证；需显式 -s <serial>）
  out/fsr4_yingtian/device_run/                                # 真机 GPU 输出与 1080p 验证 JSON（320x240 结果见 §8.4）
```
在 SDK 内复现（已在 64×40 上复测通过）：
```bash
cd sdk
tools/mlvenv/bin/python tools/fsr4/run_full.py --ref tools/fsr4/tests/fsr4_ref_64x40_seed0.npz \
  --workdir /tmp/sdk_test --emit-vgf /tmp/sdk_test/fsr4_64x40.vgf --report /tmp/sdk_test/report.json
```

### 9.2 工作区其他位置
- `tools/fsr4/`：源代码与权重（`lower_tosa.py`、`tosa_mlir.py`、`nxhost.py`、`parse_hlsl.py`、`extract_weights.py`、`fsr4_ref.py`、`run_full.py`、`build.py`、`validate_tosa.py`、`model.json`、`weights/`、`tests/`）
- `tools/npu/`：NPU 离线编译器/执行器（`gen_fsr4_timvx.py`、`make_rootfs.py`、`npu_compare.py`、`build_runner.sh`、`src/{fsr4_builder.h,fsr4_timvx_gen.cc,fsr4_timvx_run.cc,prop_shim.cc,timvx_probe.cc,optest.cc,id_probe.cc}`、`build/`、`vivsdk/`、`rootfs/`）
- `out/fsr4_yingtian/`：编译产物与验证记录
- `out/fsr4_yingtian_npu/`：NPU NBG（64×40/1080p）、64×40 输入/参考输出向量（NCHW f16）与 `manifest_npu.json`（含 `runner`、`device_test_vectors`、`validation.qemu_nbg_loader`）
- `notes/`：12 份 md 技术记录 + 辅助文本（`xnnl_exports*.txt`、`mida_elf_names.txt`）；`docs/final-report.md`：本报告；`sdk/docs/notes/` 为其副本
- `rom/`：`OS4.0.21.0` 原包、`images/`（45 分区）、`vendor_root/`、`vendor_dlkm_root/`、`system_ext_root/`
- `artifacts/`：`mac/`（Mac 项目 Npu 库/日志）、`mac-analysis/`（DroidDeck 仓库与 FSR4 层）、`web/`（FSR4 SDK、RE 仓库、o3-experiments、内核源码等）
- `nx/`：NX-101 工具链源码、`fetch.sh`、`hostrun.sh`、Android 构建产物

---

## 10. 上机步骤（GPU/NX 已在真机实测；以下为复现方式与 NPU 现状）

1. 连接平板（开启 USB 调试；`adb devices` 可见），确认 Android 17 / API 37 且 16 KB page 应用兼容（scenario-runner 用 NDK r27c 构建；NDK r27 默认 16 KB 对齐，未单独验证 `-Wl,-z,max-page-size=16384` 已生效——若启动报 page size 错误，重新用 r27c+该链接选项构建 `nx`）。
2. 生成输入与场景（host）：
   ```bash
   sdk/tools/mlvenv/bin/python sdk/device/make_input.py --h 1080 --w 1920 --seed 0 --out /tmp/fsr4dev/NHWC_inputs.npy
   cp sdk/nx/build-android/scenario-runner sdk/nx/build-android/libscenario_runner_jni.so \
      sdk/out/fsr4_yingtian/fsr4_1080p.vgf /tmp/fsr4dev/
   python3 sdk/device/make_scenario.py --vgf /tmp/fsr4dev/fsr4_1080p.vgf \
      --input /tmp/fsr4dev/NHWC_inputs.npy --h 1080 --w 1920 --out /tmp/fsr4dev/scenario.json
   ```
3. 推上设备并运行：`sdk/device/run_on_device.sh /tmp/fsr4dev`（内部：`adb push` 到 `/data/local/tmp/fsr4`，`./scenario-runner --scenario scenario.json --output out`，再 `adb pull out/__out.npy`）。
4. **已实测结果（2026-12-16）**：设备走 `VK_ARM_data_graph`/`VK_ARM_tensors`（Mali-G2-Ultra NX 驱动内 TOSA 编译 + NX 核）；320×240 与 1080p 设备输出均与 host 仿真**逐位一致**（详见 §8.4、`notes/device-vgf-validation.md`）。实测使用 `adb -s 192.168.233.158:5555`（设备 USB 接 Mac，Mac 上 `adb tcpip 5555` 后直连）；测试文件在 `/data/local/tmp/fsr4_vgf/`。
5. 风险与回退：
   - 驱动对 **pro_int** 的接受度已实测：14 pass 全部（含 p0 f32 conv/mul、p13 f32→f16）被驱动接受并正确执行，无需回退纯整数 p0。
   - 若在新固件/机型上 `scenario-runner` 加载失败：检查 `/vendor/lib64/hw/vulkan.mali.so` 是否被系统 libvulkan 选中（`VK_LOADER_DEBUG=all`），以及是否需要 `libscenario_runner_jni.so` 放在 runner 旁。
   - 16 KB 页对齐已在 Android 17 设备上实测可用（scenario-runner 由 NDK r27c 构建）。
6. **NPU NBG 上机（已实测：编译成功、执行不可用）**：`/data/local/tmp/fsr4_npu/` 中需要 `libNNVXCBinary.so`/`libOvx12VXCBinary.so` 可读副本（设备 `/vendor/lib64` 原文件 0600 root-only，`libovxlib` 运行时 dlopen）与 `LD_LIBRARY_PATH=/data/local/tmp/fsr4_npu:/vendor/lib64:/system/lib64`；设备端 `fsr4_timvx_gen --w 64 --h 40` 生成 417,360 B NBG，sha256 与 host 逐字节一致；`fsr4_timvx_run --nbg fsr4_64x40.nbg --w 64 --h 40 --input … --output /tmp/out.f16` 报 `Compile status=1`、`Run status=1` 但输出全零。原因：`libNPURuntime.so`（O1 sft ABI）与 O3 内核 `hpc-rpc` 不兼容（`memory_driver.cpp:246` ioctl `0xc03c5800` → ENOTTY），设备无 `/dev/ocm-buf`，`hpc-boot` 的 mem-ctrl 只支持 `0x80105800`。O3 NPU 实际执行栈是 `libxnumd.so`+`libxnnl.so`（预编译 kernel），FSR4 走该路线需后续逆向 `xnnlConv*` ABI；详见 `notes/npu-fsr4-nbg.md` §8。

### 10.1 FSR 4.1.2 Lite 混合链路（GPU prepass → NPU 15 层 → GPU K1/K2，已真机验证）

设备连接（adb TCP `192.168.233.158:5555`，root `u:r:ksu:s0`）后，按 `notes/fsr412-lite-end2end.md` §4 操作：
1) `tools/mlvenv/bin/python3 tools/fsr412/make_test_input.py /tmp/ftest/vcol.rgba16f`（或任意 960×540 RGBA16F）；
2) push `sdk/npu/fsr412_lite/{lite_harness,lite_weights.bin}` 与 SPIR-V `{0000,0009,0013}.spv`+`weights.bin`（27392 B）到 `/data/local/tmp/fsr4_npu/{,lite_data/}`；
3) `lite_harness pre --data lite_data --in ftest/vcol.rgba16f --out ftest`（GPU prepass；输出 `ftest/x0.bin`、`ftest/reproj.rgba16f`）；
4) `fsr412_lite_npu_opt --h 540 --w 960 --input ftest/x0.bin --output ftest/x0_npu.bin --weights lite_weights.bin`（NPU 15 层，优化版 ~58 ms；原版 `fsr412_lite_npu` ~279 ms）；
5) `lite_harness post --data lite_data --in ftest/vcol.rgba16f --out ftest`（GPU K1+K2；输出 `ftest/out.rgba16f`）；
6) `tools/mlvenv/bin/python3 tools/fsr412/lite_demo.py out.rgba16f vcol.rgba16f out/fsr412_lite_demo`（统计+PNG）。
结果：主机 lavapipe 与真机 Mali 输出一致量级（meanabs 1.9e-4、R 相关 0.9985、细节增强明显）；NPU 网络与参考逐字节一致。**复现要点**：Mali 支持 `computeDerivativeGroupLinear` 但不支持 Quads，自建 harness 必须显式开启 Linear 并启用 `VK_KHR_compute_shader_derivatives`（DroidDeck 层源码的 `has_compute_derivs` 只用 quads 判定，在本机拒绝 Lite）；`0013.spv` 的 recurrent 存储图像格式为 `Rgba32f`；scratch 偏移：prepass 写 padded 基址 0（16(x+1)+15392(y+1)），NPU 输出基址 16687104，K1 连续写回基址 0；K2 写 output(130)/history(129)。

### 10.2 单进程帧循环 `fsr412_lite_frameloop`（pre → NPU → post，14:10 完成）

- 源/二进制：`sdk/npu/fsr412_lite/fsr412_lite_frameloop.cpp` / `fsr412_lite_frameloop`（NDK r27c 编译：`-O3 -std=c++17 -fopenmp -static-openmp -fPIE -pie -I nx/third_party/Vulkan-Headers/include -Wl,--dynamic-linker=/system/bin/linker64 -Wl,-rpath,/vendor/lib64:/system/lib64 -lvulkan`）。
- 设备运行（`/data/local/tmp/fsr4_npu`，`LD_LIBRARY_PATH=.:/vendor/lib64:/system/lib64`）：
  `./fsr412_lite_frameloop --data lite_data --weights lite_weights.bin --in lite_in_960x540.rgba16f --out DIR [--frames N] [--zero-pre]`
  （`lite_in_960x540.rgba16f` = `lite_harness pre` 产出的 `ftest/vcol.rgba16f`，4,147,200 B；输出末帧 `out.rgba16f/x0.bin/x0_npu.bin/reproj.rgba16f`）。
- 结构：Vulkan init + 3 条 compute 管线（dsl1/0000、dsl10/0009、dsl10/0013）+ 15 个 xnnl conv 组成的 10 个子图（init 时 instantiate 一次）；每帧：pre cmd（复制 scratch 区域 0 到 `stg_scr` 8.3 MB、最后帧复制 reproj/out）→ host 提取 x0（host-cached 回读，padded→compact）→ `npu_frame`（10 次 launch+sync，NEON 胶水）→ host 填 `stg_npu`（compact→padded）→ post cmd（`stg_npu→scratch@NPU_OUT_BASE`、K1 60×34、barrier、K2 60×34）。
- 结果：v1 10 帧默认 120.7 ms / zero-pre 89.8 ms；v2 **86.1 ms / 82.2 ms**；**OpenMP 胶水并行后**：10 帧 53.0 ms、20 帧 **45.2 ms**（min 36.0 / max 67.5）、60 帧连续 **47.2 ms（≈21.2 fps）**；全场 md5 与基线一致；剩余瓶颈：GPU pre ~14–15 ms + NPU launch+sync ~10 ms + 胶水 ~6–8 ms + post ~13–14 ms；帧间无重叠（单队列顺序，历史/scratch 串行依赖）。**2400 帧长稳压测**：均值 55.2 ms/帧（min 30.4/max 94.0；pre 16.3 + npu 23.5 + post 14.8），输出 md5 全程 `ed6a2ac6…`；稳态温度 gpu 52–53 / npu 59–61 / soc 70–71 / batt 31 °C（起始 ~28/28/34/25），负载电池电流 1.72–1.93 A @ ~4.40 V（约 7.6–8.5 W），结束回落 0.64 A；热态下 20 帧短测 55.0 ms（`OMP_WAIT_POLICY=active` 57.0 ms、`passive` 84.9 ms）。

---

## 11. 未完成 / 阻塞 / 下一步

- **本轮更新（14:42）**：真机实时显示查看器完成（`notes/fsr412-lite-viewer.md`）：`fsr412_lite_pipeline` 新增 `--in-dir`（循环读入 960×540 RGBA16F 帧）与 `--live`（K2 输出 1920×1080 转 RGBA8 原子写 `frame.rgba8`，对无 live 输出 md5 无影响）；NDK 构建 NativeActivity 查看器 `fsr4lite-viewer.apk`（16.6 KB，`com.dsh.fsr4lite`，源码 `sdk/npu/fsr412_lite/viewer/`），App 轮询 `/data/user/0/com.dsh.fsr4lite/files/live/frame.rgba8` 全屏显示。真机验证：pipeline 30 帧 avg 28.8 ms（min 25.5/max 49.9，33.5 fps），logcat `displayed frame 1/61/121/181/241`，`screencap` 截图（`demo/tablet_viewer_shot.png` 2272×3408）目视正常全屏输出；新增主机脚本 `sdk/device/run_lite_viewer.sh`。SELinux 约束不变：NPU 仅 root shell；App 读私有文件不碰 NPU；DroidDeck 层 xnnl 后端改造列为后续。
- **本轮更新（14:31）**：真机截图图像演示完成（`notes/fsr412-lite-demo.md`）：`adb exec-out screencap -p` 取平板桌面截图 1920×1080 → `tools/npu/lite_rgba16f.py` 转 960×540 RGBA16F → `fsr412_lite_pipeline` 跑 1 帧（total 48.0 ms，x0sum=4103640 outsum=-25887503）→ 回读输出转 1920×1080 PNG，目视确认画面正常（md5 `81cca8ab…`）；新增主机脚本 `sdk/device/run_lite_on_image.sh`（复跑 md5 相同）；素材/输出随 SDK 于 `sdk/npu/fsr412_lite/demo/`。另记录 SELinux 结论：`/dev/hpc-cdev` 仅对 platform_app/priv_app/system_server/minetd 等域开放，untrusted_app/shell 不可用（NPU 需 root shell `u:r:ksu:s0`）；DroidDeck 层 NPU 路径为 QNN 专有（`fsr4_qnn.h`），改为 xnnl 需重写层后端（列入后续）。
- **本轮更新（14:30）**：SDK 一键安装脚本 `sdk/device/install_fsr412_lite.sh` 完成并实测（推送 `sdk/npu/fsr412_lite/` runtime+data，2 帧 md5 `ed6a2ac6…`；首帧 47.6 ms/次帧 18.8 ms），文档 `sdk/device/README.md` §6；`sdk/npu/fsr412_lite/` 补齐 `data/{0000,0009,0013}.spv`+`weights.bin` 与示例输入 `lite_in_960x540.rgba16f`。
- **本轮更新（14:29）**：两槽流水线 `fsr412_lite_pipeline` 完成并真机验证（§10.2）：2400 帧干净 soak 均值 **29.0 ms/帧（≈34.45 fps；min 21.3 / max 59.6）**，输出 md5 不变（ed6a2ac6…）；稳态温度 gpu ~50–52 / npu ~57–59 / soc 64–68 / batt 31 °C，电流 1.5–2.3 A @ ~4.4 V。设计：两帧 slot 双缓冲 + pre(i+1)/npu(i)/post(i) 重叠；修 reproj barrier 末帧 TRANSFER_SRC 与仅首末帧求和。
- **本轮更新（14:15）**：帧循环 OpenMP 并行完成：`fsr412_lite_frameloop.cpp` 的 CPU 胶水（relu/add/concat/clamp/d2s）与 host x0 提取循环用 OpenMP 并行（`-fopenmp -static-openmp`，默认线程=设备 10 核），真机 20 帧均值 **45.2 ms/帧（min 36.0/max 67.5）**、60 帧连续 **47.2 ms（min 35.1/max 69.8）≈21.2 fps**，输出 md5 全一致（ed6a2ac6…）；60 帧热区读数 ~25–35→45–55 °C；**2400 帧（144 s）长稳压测**完成：均值 55.2 ms/帧（min 30.4/max 94.0），输出 md5 不变（ed6a2ac6…），稳态温度 gpu 52–53 / npu 59–61 / soc 70–71 / batt 31 °C，负载电流 1.72–1.93 A（≈7.6–8.5 W），结束 0.64 A；OMP_WAIT_POLICY 调优无收益（默认最快）。
- **上一轮更新（14:10）**：单进程帧循环完成（`fsr412_lite_frameloop`，§10.2、`notes/fsr412-lite-frameloop.md`）：① 子图合并 15→10 launch、② pre/NPU/post 同进程串联与 10 帧端到端压测均已完成：默认 86.1 ms/帧（≈11.6 fps，min 74.3 ms；pre 21.9 + npu 44.2 + post 18.6），`--zero-pre` 82.2 ms；输出与分进程基线 md5 逐字节一致（ed6a2ac6…）；v1→v2 通过 HOST_CACHED 回读 + 仅回读 NPU 输入区 + GPU 端保留 scratch 把 120.7 ms 降到 86.1 ms。**仍待做**：③ 接入 DroidDeck 层/系统显示链路与长时间温升/功耗测试；④ 帧间流水线/多流重叠与胶水进一步优化（当前 NPU ~44 ms 中 launch+sync 16–17 ms、CPU 胶水 27–30 ms）。
- **上一轮更新（12:40）**：Lite NPU 性能优化完成：`fsr412_lite_npu_opt` 在 540×960 上把 NPU 15 层从 ~279 ms 降到 **~58 ms**（12/12 次 md5 一致、与参考逐位相同；launch+sync ~25 ms + NEON 胶水 ~33 ms；init ~3 ms 一次性；`notes/fsr412-lite-perf.md`）。子图合并与同进程整合已于 14:10 完成（见上条）；接入 DroidDeck 层/系统显示链路与长时间温升/功耗测试仍待做。FSR 4.1.2 Lite 端到端已跑通（§0.7、§10.1）；xnnlConv*/DataReorder/Epilogue ABI 逆向完成并真机逐位验证（`notes/xnnl-conv-abi.md`）；FSR 4.0.2 的 14 pass NPU 实现亦逐字节一致（`notes/npu-fsr412-lite.md`）；FSR4 GPU/NX VGF 路线照旧可用（§8.4）。
- **已解除的阻塞**：平板已连接并获 root shell，GPU/NX 真机验证完成（§8.4）：pro_int 降级被驱动接受、16 KB 页可用、1080p 输出与 host 仿真逐位一致、排队 dispatch ≈45.6 ms/帧（≈22 fps，含写回）。**后续（12:28 更新）**：xnnlConv* 12 参数 ABI、descriptor/权重/量化布局已逆向并完成真机数值对拍（逐位一致）；O3 NPU 执行 FSR4/Lite 走 xnnl 图 API 已可行（详见 §0.7、§10.1、`notes/xnnl-conv-abi.md`、`notes/npu-fsr412-lite.md`）。剩余待做仅为性能优化与工程化接入。
- **待验证**：p13 双段舍入与 HLSL 的逐位对拍（当前仅与仿真层/参考数值比较，SNR ≈29 dB）；VGF 在真实 Mali 上的着色器编译耗时拆分与长时间热稳定性/频率功耗；GPU 整机显示链路时延；**NPU：NBG 已证不可执行；xnnl/mida 路线的算子覆盖（int8 conv/deconv/pad/concat/quant）、ABI 与数值未验证**。
- **未做功能**：pre/post 阶段（ZN 输入准备 + 后处理）——本图的 I/O 是 8 通道边界，尚未接到 Android 显示/录制；4.1.0/fp8 模型（更高质量）以及 4.1.1 Full GPU 的 Vulkan DP4a 回退路径（Mac 项目里已有 4.1.1 层结构，但如果 NX 路线可用则无必要）；NPU FSR4 已编译为 NBG，但 O3 无可执行 NBG 的运行时（§5/§8）。
- **NPU 编译工具状态**：TIM-VX + 厂商 OVX 编译器已在 qemu 与**真机**上把 FSR4 全 14 pass 编成 NBG（设备产物与 host 逐字节一致；`libNNVXCBinary.so`/`libOvx12VXCBinary.so` 需可读副本，见 §5、`notes/npu-fsr4-nbg.md` §8）；执行器 `fsr4_timvx_run` 在设备上 `Compile()=1`、`Run()=1` 但输出全零，根因是 `libNPURuntime` 为 O1 sft ABI（`0xc03c5800` ENOTTY），O3 内核 `hpc-rpc` 命令集与 `libxnumd` 匹配。**O3 NPU 实际可执行栈是 xnnl/mida（预编译 kernel）**；xnnl FSR4 图是后续工作。
- **WGSL 后备路径状态**：已在 lavapipe（CPU Vulkan）上与 NumPy 参考逐字节一致（64×40 全 14 pass）；未在 Mali-Vulkan 设备上运行，未做 Android 端封装；p0 的 dot2add tie 行为仅在 320×240 上观察到 1 个 ±1 LSB 点。
- **建议顺序**：① 与 HLSL/GLSL 参考做逐位对拍与 K 值调优（把 29 dB 提到可接受或逐位）；② 接 `pre.hlsl`/`post.hlsl` 与 Android 显示链路，形成可用的超分/插帧演示（并做长时间热稳定性/频率功耗压测）；③ NPU 路线改走 xnnl/mida 图 API：先逆向 `xnnlConvCreateGraph` 12 参数 ABI 与 descriptor/量化/权重布局，评估 int8 conv/deconv/pad/concat/quant 覆盖，跑 64×40 数值对拍；④ 视需要再评估 4.1.x 档位与 WGSL 后备路径。

---

## 12. 参考与证据索引

- NX-101 教程：https://learn.arm.com/learning-paths/mobile-graphics-and-gaming/nx-101/ ；VK_ARM_data_graph 规范：https://docs.vulkan.org/refpages/latest/refpages/source/VK_ARM_data_graph.html
- Arm ML SDK：`ai-ml-sdk-model-converter==0.10.0`、`ai-ml-emulation-layer-for-vulkan==0.10.0`（PyPI）；NX-101 固定 revision 见 `notes/nx-sdk-setup.md`
- FSR4 资产：`Uklosk/FidelityFX-SDK-2.0.0`、`Rolaand-Jayz/RE-of-FSR-4.1.0-Upscaling`（已落盘 `artifacts/web/fsr4/`）
- 玄戒 NPU 逆向：`j4ger/o3-experiments`（`artifacts/web/npu/o3-experiments`）
- TIM-VX 开源实现：https://github.com/VeriSilicon/tim-vx （v1.2.22 源码 `artifacts/web/ovxlib/TIM-VX-main`）；Wave NPU 编译采集参考：`artifacts/web/npu/wave/`（`wave-npu-program.md`、`nbg_format.py` 等）
- 设备信息/镜像：xmfirmwareupdater.com/hyperos/yingtian/、miuirom.org、`cdnorg.d.miui.com/OS4.0.21.0.XBMCNXM/`（`notes/web-research.md` §10 列有全部 URL）
- 小米内核：MiCode/Xiaomi_Kernel_OpenSource（`dijun-v-oss` O1、`shuntian-x-oss` Pad 9 Pro）
- 内部记录：`notes/rom-inventory.md`（镜像盘点）、`notes/web-research.md`（网络调研）、`notes/gpu-nx-analysis.md`（GPU/NX 资产）、`notes/nx-sdk-setup.md`（工具链搭建）、`notes/fsr4-structure.md`（模型结构）、`notes/fsr4-frontend.md`（前端语义与验证）、`notes/fsr4-tosa-validation.md`（TOSA 验证）、`notes/device-vgf-validation.md`（真机 GPU/NX 验证）、`notes/npu-fsr4-nbg.md`（NPU 离线 NBG 编译闭环与真机 ABI 结论）、`notes/npu-host-compiler.md` / `notes/acuity-graph-plan.md`（NPU 编译器路径探索）、`notes/xnnl-graph-api.md` / `notes/xnnl-reverse.md` / `notes/mac-npu-analysis.md`（NPU 逆向）、`notes/mac-analysis.md`（Mac 项目分析）、`notes/fsr412-lite-end2end.md`（Lite 端到端）、`notes/fsr412-lite-perf.md`（Lite NPU 性能优化）、`notes/fsr412-lite-frameloop.md`（Lite 单进程帧循环与真机压测）


## K1 偏移修复（2026-12-17 00:38，关键正确性）
- 根因：`0009.spv`（K1）读取 padded NPU 输出的基址是 scratch + **16687104**（DroidDeck `WL_FSR4_LITE_OUT_OFFSET`；= `align_up(2*8342464,4096)`）。我们的 `fsr412_lite_pipeline` / `fsr412_lite_frameloop` / `lite_harness` 误写为 `NPU_OUT_BASE=16684928`（少 2176 B = 136 px），导致 K1/K2 在特征层读到错位 136px 的 NPU 细节，最终图仍完整但细节重影/发虚。
- 修复：全仓源码副本改回 `16687104` 并重建二进制：`fsr412_lite_pipeline` 1,010,848 B md5 `d7982b4ece415473b633201ac996812c`；`lite_harness` 81,080 B `3e3bcf48deb7865d64f2458faa14852a`；`fsr412_lite_frameloop`（=fg4 版）1,017,544 B `e9c0ec859ffb135c2e7c603051122a85`；`fullgraph/fsr412_lite_frameloop_async` 1,033,192 B `4bb1af9f1708bc19b6dbbbf561cf4499`。
- 新 golden（输入 `lite_in_960x540.rgba16f`）：`out.rgba16f` **`ed6a2ac66fb35b3319f172ad29075ec3`**（同步 fg4 10 帧 / 异步 12 帧 / pipeline 1 帧一致），`x0.bin=be881acc…`、`x0_npu.bin=397f512f…` 不变。
- 截图演示新输出：rgba16f `77f1c30a06eaad95b8f58ce96618a7f6` → PNG `81cca8abee226c46e32648a94319f6e1`；`demo/lite_o3_1080p.png` 已用新输出重生成并重算 `stats.json`（corr_r_2x 0.9953→0.9985，meanabs_vs_nearest 0.00275→0.00204，rmse_vs_nearest 0.0218→0.0153；旧错位版 lapvar 0.000714 是重影伪高频，修正后 0.000332）。
- 性能不变（仅改常量）。详见 `notes/o3-npu-k1-offset-fix.md`。

## 13. xnnl 全图 NPU 编译工具链与性能优化总结（2026-12-16 晚—12-17 01:35）

- **编译器/运行时**：`tools/npu/xnnlc_fg6.py`（前端 → XFG4 计划）与 `tools/npu/src/xnnl_fg4_rt.cpp`（设备运行时，单 mida subgraph）把 FSR4.1.2 Lite 整网编译到玄戒 O3 NPU 执行，无 CPU glue。slim-c 后：exact 20 conv/28 ops/9.737 GMAC，fast 18 conv/24 ops/8.671 GMAC。
- **精度**：540×960 exact 与 `lite_ref.py` 逐位一致（md5 `98eb12b1…`）；fast（m1/m2 直接 UINT8 producer）在真实 frameloop 帧上与 exact 逐位一致、合成 amp24 输入相对 golden 18,923/8.29M 差异（max 10，PSNR 71.9 dB）。
- **性能（默认 GPU top 238.74 MHz、NPU 440 MHz）**：单图 CU4/P5 exact 18.9–20.0 ms、fast 14.3–14.7 ms（1530 MHz fast 13.5–13.9 ms）；异步流水线（GPU pre(i+1) ∥ NPU i ∥ GPU post(i)）12 帧稳态 fast 22.05–25.36 ms（最佳单次 21.3 ms）、exact 26.6–27.9 ms；同步 V5 基线 50.8 ms（GPU 1593 43.0 ms）。K1 偏移修复后 golden `out.rgba16f=ed6a2ac6…`。异步 frameloop 改为 init-only clears（仅第 0 帧清 5 张暂存图，3 种输入逐位一致）后 13 帧 fast 稳态 avg 22.3–26.9 ms（中位 23.1–27.2 ms）。**零拷贝双 arena（双 runtime 实例 + GPU dmabuf 540 行 copy）版 `fsr412_lite_frameloop_async_zc`** 将 fast 稳态进一步降至 **19.4 / 21.1 / 21.3 ms**（中位 18.2 / 20.4 / 21.9 ms；13 帧 3 次，golden 全命中 `ed6a2ac6…`），exact 为 23.3 / 23.3 / 23.6 ms；代价是双 arena 内存（fast 2×45.8MB、exact 2×62.3MB）与 +19–27 ms 一次性第二实例 init。
- **硬件语义发现**：n≥3 `xnnlConcatCreateGraph` 后建任何节点会破坏输出（运行时自动拆 n=2）；UINT8 conv 在 ≥128 的 tie 带按偶舍入；dmabuf 脏 cache 行覆盖问题（分配后 CacheStart+End 清除）；GATHER 65536 行上限；NPU 锁定 1530 需保持打开 `/dev/npu_freq_qos_min` fd 写 4B LE。
- **与市面对比**：O3 200T 为 A8W4 口径（INT8 稠密约 97 TOPS）；实测单 conv 峰值 3.46 TOPS@440 MHz（1.75 TMAC/s）；本实现 fast 有效 8.671 GMAC/14.5 ms ≈ 0.60 TMAC/s（1.2 TOPS，约 INT8 峰值 1.2%、200T 口径 0.6%）。同代 DroidDeck SM8975 HTP 纯 NPU demo 1.3–1.6 ms（3.915 GMAC，约 5–6 TOPS），差距约 10×（约 2.25× 来自融合扩通道的 MAC 膨胀，其余为 4 CU/128 KB tiler、小通道、DDR 往返与 4 个 int8->float concat 复制）。
- **剩余瓶颈/后续**：CPU copyin/copyout 已由零拷贝双 arena 消除（`notes/o3-npu-async-zc.md`）；当前关键路径是 NPU run 17.4 ms（fast）/ 21.7 ms（exact）与 GPU pre/post ~13–14 ms，其中 4 个 FLOAT concat 复制（约 7–8 ms 合计）、cast_m3+quant、18 个小通道 conv 为主要项；公开 API 无 int8 add/relu 融合。后续可让 prepass 直接 compact 写 arena 或用 compute pack/unpack 再省 1–2ms GPU 时间。
- **主要产物**：`sdk/npu/fsr412_lite/fullgraph/`（`README.md`、`xnnlc_fg6.py`、`fullgraph_model.py`、`xnnl_fg4_rt_v6`、`xnnl_fg4_rt_async.cpp`、`fsr412_lite_frameloop_async`（init-only clears，md5 `d9cee885…`）、`xnnl_fg4_rt_async_zc.cpp`、`fsr412_lite_frameloop_async_zc`（零拷贝双 arena，md5 `57b4169b…`）、`plans_slim/{exact,fast}/`、`notes/`）；总笔记 `notes/o3-npu-e2e-opt.md`，零拷贝笔记 `notes/o3-npu-async-zc.md`。

## 14. xmnpu 自研通用内核编译器 / 图工具链（2026-12-17 08:50 起，进行中）

- **阶段 0/1 成果（真机验证）**：自建 `.mida` ELF 可被 `libxnumd.so` 加载并在 O3 NPU 上执行。`tools/xmnpu_elf.py` 构造/解析 ELF（64/64 既有模块 round-trip 逐字节一致，保留 `.k_abi/.k_info/.k_arg/.comment/.symtab/.bss/k_text` 布局）；`tools/xmnpu_asm.py` 汇编 DSL + `tools/xmnpu_kernels.py` 11 个自写内核（copy/zero/fill/stride/f16/f32/memov/abs/not/branch）29/29 真机逐字节通过；`tools/xmnpu_decode.py`/`xmnpu_isa.py` ISA 反汇编与字段表。
- **ISA 已解**：64-bit 定长指令，`b7`+`b6h` 12-bit 家族、`(b6l<<4)|b5h` 寄存器、`b5l` 辅助、`b4` 子类型/dtype、`low32` 立即数/偏移；分支 d44/d4c/d54 全为 PC 基址（`target=pc+s20`），d54 无条件、无“落出末尾退出”；VMEM `0x800` load/`0x820` store（`low[7:0]`=sreg 地址号，dtype `b4=30/50/00`+`b3=1/2/4`、s6 字节步长）；`d02/06` 读参数流，`d02/13` 读 count；`d20/01` MOVI sreg imm32、`d20/00` MOVI sreg imm8（可写特殊 sreg）；`702/b4=0a` ABS、`702/b4=05` NOT；`d60` 同步；`d40/01` EXIT。尚未解：二元向量 ALU（ADD/MAX/MIN）、CVT/ROUND（quant）、TMA/tile/sharedMem、slot≥6 参数寻址。
- **ELF/loader 结论**：`notes/xmnpu-elf-format.md`、`notes/xmnpu-loader.md`、`notes/xmnpu-isa-draft.md`、`notes/xmnpu-isa-vmem-alu.md`、`notes/xmnpu-runner.md`。关键：`ElfReader::Load` 仅以节名分发、无校验和；`.k_text` 顺序拼接到 text buffer，入口 = text 基址 + `k_text` 偏移（128 对齐）；bss 大小写入 `.k_info` 的 dsmem 字段（loader 以实际 minimal 偏移 0x20 访问）；调用 `midaModuleLoadData → midaModuleGetFunction → midaSubgraphAddKernelNode(instantiate 前) → Instantiate → Stream_LaunchGraphAsync`（`su -c` 运行，shell 用户 uid 2000 无权限，midaDeviceGet rc=2）。`midaKernelNodeParams` 的 `midaKernelParams` 参数 type0=inline（按 `.k_arg` 槽打包到 `.k_arg` 区）、type1=struct（常量/内存块）。
- **多内核图与 xnnl 混排**：`tools/npu/src/xmnpu_kgraph_run.cpp`（mida Graph，13/13 PASS：显式依赖 Kahn 拓扑、无依赖按加入顺序且 RAW/WAW 自动保序、环拒绝、多 ELF）与 `tools/npu/src/xnnl_fg4_mix.cpp` + `tools/npu/test_xnnl_mix.py`（19/19 PASS：自研 ELF 节点与 xnnl 节点同一 subgraph 按加入顺序执行、共享 arena、可读 xnnl 中间张量；instantiate 后追加节点静默不执行）。笔记 `notes/xmnpu-kernel-graph.md`、`notes/xmnpu-xnnl-mix.md`。
- **架构草案**：`notes/xmnpu-compiler-architecture.md`（分层 L0 ISA/ELF → L1 汇编器/内核库 → L2 图运行器/混合子图 → L3 图编译器（ONNX 子集→混合 plan）；目标用自研 kernel 替换 FSR4.1.2 Lite 的 xnnl glue 算子）。
- **SDK**：`sdk/xmnpu/`（README、tools、src、notes、artifacts/kernels）。

## 15. xmnpu 通用内核编译器阶段性总结（2026-12-17 16:05）

**范围**：从“能把自建 `.mida` ELF 塞进 libxnumd 跑起来”推进到“tile 向量内核库 + 多 block 配方 + JSON IR 图编译器 + 真机 fnv64 对拍”的闭环；不含 conv/量化等算子级内核。总览见 `notes/xmnpu-compiler-architecture.md`（v1.0），一页速览见 `notes/xmnpu-toolchain-status.md`。

- **已实现层次（真机证据）**：
  1. **ELF/ABI/loader/runner**：`xmnpu_elf.py` 64/64 既有 `.mida` 模块 round-trip 逐字节一致；`xmnpu_loader.py` 复刻 libxnumd 节名分发与参数打包；`xmnpu_elf_run.cpp --selftest` 6/6 PASS；11 个基础内核（copy/zero/fill/stride/f16/f32/memov/abs/not/branch）真机 29/29 逐字节 PASS。
  2. **汇编器/ISA 字段**：`xmnpu_asm.py` DSL 覆盖分支、VMEM（`0x800`/`0x820`）、`d02/06` 参数流、`d20/01` MOVI imm32、`702/0a` ABS、`702/05` NOT；二元向量 `602/600` 的 `low=(srcB<<12)|(mode<<8)|srcA`、f32/f16 ADD `b4=01`/MUL `00`/MIN `02`/MAX `03`、u8 SUB `602/1a`（mod 256）、u8 mul `602/0e`、f32 SUB 的 `602/14`+翻符号位或 `b4=01`+low bit22（0x400000）配方；RELU/CLAMP 走 `d20/01`+`602/03/02`（`notes/xmnpu-isa-vmem-alu.md` §10、`notes/xmnpu-kernels-alu.md`）。
  3. **tile 内核库**：`xmnpu_kernels_tile.py` 以 stock `elf22_DemoAddKernel.elf` 为模板 patch 5 个 word 生成 18 个 ELF（f32/f16/u8 × add/sub/mul/min/max/copy，外加 `xmnpu_kernels_alu.py` 的 abs/not/relu/relu6/clamp/neg 等 ALU 内核）；`xmnpu_kernels_tile_test.py` 真机 **18/18 PASS**（512 lanes 逐元素），结果 `artifacts/xmnpu/tile/results/selftest.json`；单 tile 2 KB f32 0.756 ms/launch（2.7 MB/s，launch 固定开销主导）。
  4. **多 block 配方**：TMA 参数 `P1={W=512,R,1}`、`P2={W,R,1,1}`、`P3={W,1,1,1}`（P3[1] 必须=1），`dispatchDim[0]=R`、`block=512`、`traversal=0`、`shared=0x20000`、`bit22=0`；`xmnpu_multiblock_test.py` 真机 **17/17 PASS**（R=16..8192，32 KB..16 MB 逐字节正确，含 3 个反例）；吞吐 2 MB(R=1024) 1.18 ms、8 MB(R=4096) ~1.54–1.65 ms ≈ **15.3 GB/s**（单次 2.45 ms）、16 MB(R=8192) 3.59 ms、launch ~1 ms；对照 stock copyKernel 65 KB 14.2–14.8 ms（4.4 MB/s），提升 >20×。
  5. **图编译器 + 测试**：`xmnpu_graph_compiler.py` 把类 ONNX JSON IR 编译为 `xmnpu_kgraph_run --plan` 文本并输出 numpy 参考 fnv64（OPS 5 个 + TILE_OPS 14 个，`len` 自动折算 R 行）；`test_xmnpu_graph_tile.py` **5 节点混合 dtype 图**（tile_add_f32→tile_mul_f32→tile_max_f32、tile_add_u8、tile_copy_f16，len=16384）真机 graph-launch **1.406 ms**，fnv64 全 MATCH（y `2388f22cae212b83`、z `bd875969dcab2a43`、u `af5fa6c571f91d83`、v `41bb129b13ad5f83`）；**64 KB 大图**（16384 元素）graph-launch **1.087–1.474 ms**，fnv64 全 MATCH（y `0a679c42d5850383`、z `47a707c0c2a14b83`、u `613bbeb8fe8d8383`、v `9914a9b8f3bd0383`）；早期 4 输出 300 B IR 用例 15:05 亦全 MATCH。
  6. **xnnl 混排（既有）**：`xnnl_fg4_mix.cpp`+`test_xnnl_mix.py` 19/19 PASS，保留给后续“xnnl conv + 自研逐元素”拼图；instantiate 后追加节点静默不执行。

- **限制/未解清单**：
  - 算子级未实现：conv/dwconv、量化转换（CVT/ROUND/quant/dequant，602 仅 f32→f16x2 pack `0a`）、gather/scatter、transpose/pad/concat、归约/池化/softmax；图编译器只支持同长度/同字节长度的逐元素+拷贝子图（无广播、动态 shape、自定义 stride）。→ 尚不能端到端替换 FSR4.1.2 Lite 的 xnnl 算子，仅覆盖 glue 类。
  - ISA 未解：`d00` 标量全貌（0x20 未解、0x21 部分效果、部分 X 触发 StreamSync=14）、600 f32 SUB 原生、f16 SUB、f32 DIV、`mode=2`、602 b4=04–09/33/34、512 b3=0x13、slot≥6 参数寻址、W>512、f16/u8 NaN/Inf/饱和边界、gridDim 扩展字与 xnnl grid 关系。
  - 性能/集成：图仅 5 节点时 launch ~1 ms 占比高，无跨节点融合/常驻 kernel；tile 吞吐 ~15 GB/s 为设备读写上限量级；自研 runner 仍走 `--in-file` 文件/buffer 拷贝，未接 dmabuf/arena 零拷贝（copyin 未优化）；`xmnpu_elf_run.cpp` 的 `WxR` 简写映射 P3 待确认（他人文件未改）。
  - 工程化：ELF loader 无校验和；缺版本/兼容检查；`xmnpu_kernels_alu.py` 内核计数与早期笔记（11 个）口径不一，以 `--selftest`/`--verify` 输出为准。

- **可复现路径**（工作目录 `/vol1/1000/DeepSeek 工作区/小米Pad项目`，需 adb `192.168.233.158:5555` root + `su -c` + `/data/local/tmp/fsr4_npu/.devlock` 排他锁；无设备只能 build/编译）：
  - tile：`python3 tools/xmnpu_kernels_tile.py build --out artifacts/xmnpu/tile/elfs`；`python3 tools/xmnpu_kernels_tile_test.py --serial 192.168.233.158:5555 --bench`
  - 多 block：`python3 tools/xmnpu_multiblock_test.py --serial 192.168.233.158:5555 --bench --big`
  - 图编译/对拍：`python3 tools/xmnpu_graph_compiler.py ir.json --plan p.plan --expected e.json --print-plan`；`python3 tools/test_xmnpu_graph_tile.py --serial 192.168.233.158:5555`
  - 旧回归：`python3 tools/verify_kernels.py --no-build --only copyKernel`；`python3 tools/xmnpu_kernels_alu.py --selftest`
  - SDK 快照（16:05 同步，86 文件 1.1 MB，无 >2 MB 文件）：`sdk/xmnpu/`（`README.md`、`tools/` 16 个脚本、`src/` 运行器源码、`notes/` 16 篇、`artifacts/` 含 18 tile ELF + 结果 JSON + 图 plan + 混排日志）；`sdk/README.md` §3.3 已加 xmnpu 小节。

### §15.1 增补（2026-12-17 17:45，param / quant / CVT 与 10 节点图真机通过）

- 工具链新增：`tools/xmnpu_kernels_param.py`（运行期标量预载探明：硬件在首条指令前把 `.k_arg` word slot 预载到 s0..s7，u64 占 2 槽；7/7 PASS：fmaF32/scaleF32U64/clampFmaF32 等，slot6/7 为仅余运行期槽）；`tools/xmnpu_quant_ops.py` + `tools/xmnpu_cvt_ops.py`（0x744/754/756/758 家族 b4=源类型全表、f16↔f32、f32→s32/u32、int↔f32、饱和 s8/u8 配方、clamp_f32 根因=末尾需 ≥2 同步）；`tools/xmnpu_kernels_cvt.py`（asm_cvt.elf 8 内核）。
- 图编译器 `OPS` 24 个 + `TILE_OPS` 21 个，numpy 解释器与 plan 生成同步扩展；真机验证：param 3 节点图 1.058 ms、quant 6 节点图 1.068 ms、**CVT/quant 10 节点图 1.135 ms**，输出与解释器逐字节一致（含 f32→f16→f32、s32/u32 往返、u8/s8→f32、1e30→u32 饱和 0xffffffff）。
- 卷积可行性（只读静态，`notes/xmnpu-conv-feasibility.md`）：stock convSplitHW=5×TMA+15×u32 标量、dsmem=128 的固定功能内核（20 参数 ABI，权重/SDP 重排未解）；自研 tile 软件卷积缺 FMA/gather/跨 lane 归约，仅兜底（粗估 ~0.5–0.8 TMAC/s）；`convsplithw_disasm.txt` 已归档 `artifacts/xmnpu/`。
- SDK 同步：`sdk/xmnpu/` 20 个工具脚本、20 篇笔记、artifacts（含 asm_param.elf/quant.elf/asm_cvt.elf 及图 plan/日志），约 2.0 MB，单文件均 <2 MB。

### §15.2 增补（2026-12-17 17:48，卷积可行性评估完成）

- `notes/xmnpu-conv-feasibility.md`（kc-conv，258 行）：stock `convSplitHW` 20×xparam 打包已静态还原（5 个结构体 64/64/64/56/64B type=1 + 15 个 u32 type=0；`sub_588fc8`；ABI 5×u64+15×u32 mode=1；sreg=44/vreg=3/dsmem=128；text 416 words；固定功能算子 `c00/50` 读参数、无 602 ALU/VMEM），dwconv 分支 `0x58baf0`；普通卷积分支流程 `sub_587bf4→sub_588950→sub_588fc8`；权重/SDP 重排尺寸来自 `xnnlConvGetDataReorderSize(0x589f90)/DataReorder(0x58a6a8)`，布局仍未逐字节解。**建议：stock convSplitHW 为主路线，先做 raw-node 20 xparam 直调探针；自研 tile 软件卷积仅 1×1/小图兜底（无 FMA/gather/跨 lane 归约，9-tap 估 40–60 指令/元素）。**
- 文档/脚本已同步 `sdk/xmnpu/`（20 工具、20 笔记、artifacts）。


## 16. xmnpu 通用内核编译器与 FSR4.0.2 移植终稿（2026-12-18 14:30）

> **历史状态（已过时）**：本节为 2026-12-18 时点快照；下文计数与状态（模型库、guard/preflight、memplan、SDK 体积等）已被后续轮次取代，当前口径以 `notes/xmnpu-v1-acceptance.md` §0 与 `README.md` 为准。

本节接 §14–§15，总结 xmnpu 编译器逆向与 FSR4 移植的最终状态；完整工具/证据/复现见 `notes/xmnpu-toolchain-status.md` §16 与 `sdk/xmnpu/README.md`。

- **编译器/运行时闭环**：xmnpu ISA/ELF/loader/ABI、汇编器、图编译器已覆盖 4 种内核族（基础/ALU/param/CVT/quant、tile、elem、phase、exactconv、stock conv/gather/quant raw、dense CVT、FP8 quant/dequant），全部在真机逐字节验证；图编译器支持 JSON IR→plan、stock 原语与自研节点混合、arena 复用（`GC.pack_arena`）、`GC.interpret` 参考；runner 支持 `--split-nodes`（规避 `midaGraphInstantiate` 在 >~8k 节点 SIGSEGV）与分块/VA 参数。本地 QA 26/26 PASS（历史计数；当前 QA 30/30），真机冒烟 18 项 PASS。
- **FSR4 4.0.2 i8 exact 全链（14 pass，逐位一致）**：真机 64x40/320x240/480x360/640x480/**960x544** 均 0 mismatch（960：27,369 节点、arena 22.0MB、buffers 0.512GB、12 段、inst+launch 10.5s，verify 88.3s）；**1920x1080 仅离线 compile-only**（128,698 节点、plan 116.5MB、arena 2.056GB、62 段、4,759 chunks，24.7s，final_ref `d9e5a5d1054db4f9`，未真机/未全量 interpret）。（历史推进注：「未真机」为 2026-12-18 时点状态；其后 §17（2026-12-21—22）已记录 1080p 真机 14/14 达成——`--device-verify-1080p`；两者为时间推进关系，非矛盾）
- **FSR4 4.0.2 fp8_no_scale 严格链**：64x40 三配置真机 14/14 0 mismatch（857 节点、inst 84–89ms + launch 15ms），320x240 真机==本地严格链 0 mismatch（447MB）；与参考 f32 顺序累加差异已归因（p0 起 1/307200）。
- **真实 GPU pre/post + NPU 全链 e2e**：exact 链 320x240 83.91dB/64x40 84.89dB；fast 近似链 320x240 52.12dB、480x360 54.84dB、640x480 51.37dB、temporal3 f0–f2 52.80–54.84dB；Mali pre 0.2–0.5ms、post 0.2–0.4ms，NPU launch 0.32–1.31s/帧，墙钟主耗在 runner 计划加载/IO（端到端 3–15s）。
- **交付**：`sdk/xmnpu/`（274MB 为 2026-12-18 历史快照；当前体积以 `tools/xmnpu_doc_counts.py` 实测为准，旧副本已清理，artifacts 不含 tmp）；工作区 `tools/`（xmnpu_*/test_xmnpu_*/fsr4/e2e）、`notes/xmnpu-*`、`artifacts/xmnpu/`；`sdk/final-report.md` 同步本节。
- **未解/后续**：1080p 真机需常驻 runner/权重常驻/timeout 3600s；4.1.x Full 未移植；fp8 480+ 需 arena 复用；通用 stride2/dilation/非方核卷积、dwConv 原生、scatter、跨节点融合/常驻 kernel 未做；host 参考累加顺序与 exactconv 成对累加造成 1-LSB 差异（如需 0 mismatch 统一约定）。设备约束全程遵守（仅 root、不刷分区、只写 `/data/local/tmp/fsr4_npu` 与 `/tmp`、持 `.devlock` 串行）。

## 17. xmnpu 通用编译器 v1.0（P0–P4）实施总结（2026-12-21—22）

> **历史状态（部分已过时）**：本节为 2026-12-21—22 时点快照；下文模型库计数（18）、guard/preflight 计数（166/53）与 memplan 数值（1.67×）为当时计数，已被当前注册表与口径取代（见节内各注）。

按 `notes/xmnpu-general-compiler-roadmap.md` 与 `AGENTS.md` 硬约束（KernelSU 软件 root、bootloader 锁定、只写 `/data/local/tmp/fsr4_npu` 与 `/tmp`、真机 `.devlock` + timeout + preflight + 前后健康检查、先本地后真机），在 18 个真实 ONNX 模型库上实施 P0–P4（历史计数；当前注册表为 23 模型 = 15 f16 + 2 int8 + 5 synthetic + 1 local fail，见 `README.md`/`notes/xmnpu-v1-acceptance.md` §0）：

- **P0（已完成，Gate M0 达成）**：冻结 v1.0 口径/模型库/容差；`tools/xmnpu_ir.py`（Graph IR v2）与 `tools/xmnpu_compile.py`（CLI+API）、ONNX importer v2、模型库 18 个（15 f16 + 2 int8 + tinyyolov3 非目标）、golden/报告/bench 工具、ISA 缺口表与静态 guard/preflight、本地 QA 26/26（历史计数；当前 QA 30/30）。
- **P1（M1 Gate 达成）**：**15/15 真实模型真机通过**（mnist、super_resolution、resnet18_v2、mobilenetv2、squeezenet11、densenet121、tinyyolov2、emotion_ferplus、candy、mosaic、googlenet、inceptionv1、efficientnet_lite4、shufflenetv2、ultraface_rfb320）；修复 convSplitHW 几何（K=1/宽度 pad16+slice）、densenet BN f32、LRN/softmax 标量 fma watchdog→elem_affine、池化 gather K 分块、pool fallback、大图 runner 分段/参数文件化；逐模型误差与 plan sha 见 `notes/xmnpu-p4-final.md`、`models/reports/m1_*.json`。int8 两模型：语义 lowering+interpret 0 mismatch，exactconv_int8/merge/DD 单节点真机 v480 PASS；QAdd/QMM/QGAP/QDQ 等切片离线 0 mismatch，QDQ quant 近似配方被真实 scale 反例否决，严格 DD 除法待实现（`notes/xmnpu-int8-p1d-status.md`）。
- **P2（部分，Gate M2 未达）**：TileIR v1 15/15、v2 21/21×3、v2b 8/8 真机 PASS；`--tile-backend tileir` 在 googlenet/densenet121 真机 PASS；计数循环 aluLoop 探针真机 PASS（1.206ms）；row_fallback/路基 reduce_anyd：R>7 行带化（MAX_R_PER_NODE=7/BAND_ROWS=4）后 **8/8 真机 PASS**（rb2 R=600 prefix sha `15ea185c…`、452 节点、inst 43.3ms + launch 8.2ms），本地 406/406；旧大 R ELF fail-closed；`tma_loop_v1` P-L2a v2a 两次真机 FAIL 已 fail-closed 冻结（旧 ELF 入 DEVICE_FAILED）；生成器已覆盖逐点/量化/reduce/计数循环，但 GEMM/Conv/Transpose 仍依赖手写/stock/exactconv 内核，性能对标 70–80% 未做。
- **P3（部分，Gate M3 部分）**：自动分段（1080p 62 段，无需手工 `--split-nodes`）；通用 liveness memplan：15 模型 top buf 6093.2 MB→3651.4 MB（-40.1%，1.67×；目标 ≥2× 未达——历史数值；当前默认 memplan 为 4.11×，见 `README.md`/`notes/xmnpu-v1-acceptance.md` §0/`notes/xmnpu-toolchain-status.md` §24），`--memplan-regions` 设计 1210.8 MB（5.03×）但真机抽验 mobilenetv2 FAIL（s_cwidth_* 带 pad 读全 payload、行内 2 列未写，复用残留数据；默认关闭、实验性、不计入 bench）；IO 优化（`--pool-in-files/--io-cache/--pull-tar`）同 plan 逐位一致：**1920x1080 wall 260.7→196.2 s（-24.7%），960x544 46.7→36.7 s（-21.4%）**，warm 上传 1.82GB→0，runner 1080p 145.1→104.0 s；`--batch` 64x40 2 job 冒烟 PASS。
- **FSR4 4.0.2 1080p**：`--device-verify-1080p` 真机 14/14 逐位 0 mismatch（packed plan 118,404,990 B，62 段，inst 25.1 s + launch 11.0 s，device 167.9 s，final fnv `d9e5a5d1054db4f9`，前后 boot_id `26dedf3e…` 不变）；960x544 同样 14/14。
- **P4（主验收 1 达成，交付收尾）**：统一真机队列 15/15 PASS（`p4_device_20261222_100852.json`），P3 队列 12/12（`p3_device_20261222_1134.json`）；P4 bench（1080p plan 88,092,436 B/147,889 nodes/compile 17.5s/run 106.2s）、健壮性 23/23；`notes/xmnpu-v1-acceptance.md` 逐条验收/限制、`notes/xmnpu-p4-final.md` 15 模型表；README/SDK 已同步；guard 166/166、preflight 53/53、QA 26/26（历史计数；当前 guard 209/209、preflight 65/65，见 `README.md`/`notes/xmnpu-v1-acceptance.md` §0）。
- **已知限制**：见 `notes/xmnpu-v1-acceptance.md` §3（ISA 18 项缺口、TMA/对齐、convSplitHW 旧几何、f16 逐模型容差、int8 未整模型、regions 实验 FAIL、tma_loop fail-closed、guard provenance 白名单、SDK 快照）。设备全程健康（boot_id `26dedf3e-08ea-45fa-84f7-a615a0c1101a`，root uid=0，未重启、未写系统分区）。

## R135 集成事实（2026-12-29，host-only，不改验收判定/阈值/AGENTS/roadmap/.gitignore）

- 基线 main `ad18c98`（R134）；worktree `beam/batch-r135`；按序 cherry-pick 12 提交无冲突（`54bfb28` Q95 窗口语义、`2e83137` P0-D-safe 单窗 PASS 结果、`bf3818d` P0-A runner 清理 REMOTE_GONE/FROZEN、`40d7849` P0-A V1 FAIL 结果、`670ff62`/`2fad531`/`bc9ab5e`/`b354e49` beam 安全评审更新/V1 FAIL 分析/f00/f10 深解码/窗语义暂缓重评、`10ba5d3` Q96 台账、`fb87471`+`5abe363`+`1514414` Q97 复核与修正）。
- 设备事实：P0-D-safe 单窗 **PASS**（h1_exact、rows2..7 零、Path C max_abs 0；证据 `artifacts/xmnpu/qa/ab2b_p0d_evidence_20261229_120000/`）；P0-A V1 单窗 **FAIL**（fail-closed FROZEN、row0 garbage/nan；证据 `ab2b_p0a_v1_evidence_20261229_120500/`）。
- 状态不变：V3 **暂不批准**；V2 deferred/不可排窗；P0-B C box2 暂缓；W4b-lite 不运行（已被 P0-D-safe 取代）；Q95 窗口语义部分采信（lo32 基址/size 由 box 推导仍 [推断]；f00/f10 未完全解码）；Route A 参考不入 AB2b 验收；D1–D9 待用户；Q93/Q94/beam/Q95 已 lead 复核。**不宣称 M2/验收变化/发布就绪**。
- 验证：`run_local_tests.py` 30/30 PASS（real 42.6s）；`test_xmnpu_p2_tma_probe_p0a.py` 34/34 PASS（23.967s）；`test_xmnpu_p2_tma_probe_p0d_b8.py` 31/31 PASS（11.757s）；`test_xmnpu_guard.py` 214/214 PASS（57.991s）；`git diff --check` 通过。未触设备/不 push。


## R136 集成事实（2026-12-29，host-only，不改验收判定/阈值/AGENTS/roadmap/.gitignore）

- 基线 main `d939d0d`（R135）；worktree `beam/batch-r136`；按序 cherry-pick 2 提交无冲突（`fda382c` Q98 全仓/可读工作区盲区扫描 `notes/xmnpu-p2-tma-cbox-gt1-repo-scan.md` 60 行；`ab1f6e6` Q99 .bell/APK/截断 mida 主机只读静态扫描 `notes/xmnpu-p2-ab2b-bell-apk-npu-scan.md` 47 行）；更新 `notes/xmnpu-ab2b-probe-ledger.md` §10；新增 `notes/xmnpu-p3-sdk-sync-20261229-r136.md`（根+SDK）。
- 主机静态扫描零命中：Q98 扫描 262,477 文本文件（22,919 含 TMA 标记、5,549,696 node 行）+ 厂商库/ELF：3-desc C box>1 非探针 0 例（仅 P0-B 探针 2 例）；3-desc C_SETUP f10 bits3:1≠3 变体 0 例（厂商库 libxnnl f10 仅 `0x1006`×3/`0x100c`×67/`0x1a00e`×12）。Q99：18 .bell OMDL、2 APK、8 截断 mida、3 完整 mida、>20MB 代表样本有界扫描；精确描述符计数全 0，零命中。
- **不能据此称"不存在"**（设备端样本、部分大文件、缺失 `.tmp_device_queue/run/work/efficientnet_lite4/plan.xkg` 仍为盲区）；**主机静态侧已穷尽，无更多可挖**。
- 状态不变：P0-B C box2 **维持暂缓**；P0-C 维持原状态；V3 暂不批准；V2 deferred/禁排窗；W4b-lite 不运行；P0-D-safe PASS 完成（ts `20261229_120000`）；P0-A V1 FAIL（fail-closed FROZEN，ts `20261229_120500`）；M2 未达成；验收 3/4 PARTIAL 不变；D1–D9 待决。若解阻 P0-B 需设备端探针/厂商 AINR 样本，须按 AGENTS §5 交 ds 子代理并经 lead/用户批准。不改 AGENTS/roadmap/.gitignore/阈值/验收判定/guard/代码/CLI/默认行为；不触设备/不 push。

## R137–R155 最终阶段事实（2026-12-29，host + 1 device window）

- **AB2b（固定 M8N 口径，Q136/R149/R150）**：核心语义+固定 M8N 8 行生产+通用部署（限 M8N）+异常诊断四维完成；设备 8 行 bit-exact 证据 `20261229_004200` 经 SHA 迁移；探针1（dispatch4）单窗 PASS 仅证 4 行/G3（n=1）。C box2/f10/窗口上限/通用 GEMM 仍未证、非固定 M8N 所需、非阻断；已按用户 m06044 纳入 v1.x 计划（R151 `e154164`，不阻断 v1.0）。
- **用户 m06165 决策**：D1 浮点验收统一 Path C（严格 ≤2 ULP 仅诊断）；D2 QA 26→30；D3 批准 v1-perf 单窗 A/B；D4/D5 接受验收 1/2 PASS、3/4 PARTIAL、M2 未达（M2 延后 v1.x）；D6 R1c opt-in/默认 R2；D7 小体积报告 JSON 入库；D8 固定 M8N 入 v1.0；D9 “Z 支持”=诊断并入验收 4。
- **D3 同精度 A/B（R155，ds `9b67a7f`）**：googlenet f16 tileir off/on 单窗 PASS（n=3/臂，2 warmup+6 timed）；输出 sha 全同 `0ee0d6f4…`、max_abs 4.986e-4/6ULP/fail0；median total 4592.996→4732.074 ms（+3.03%），pair 符号不一致/组内极差≥中位差→噪声级；tileir 57 ops/1.08% 节点；单窗/ambient 不控频/无手写/ORT GPU/xnnl 基线；**验收 3 仍 PARTIAL**；不改变默认 runner。
- **D7 归档**：`models/reports/evidence_archive_20261229/` 14 个 JSON（AB2b 9 + D3 A/B 5，共 200,875B）+ manifest；大二进制/日志仍 ignored。
- **最终状态**：验收 1/2 PASS、3/4 PARTIAL；M0/M1 PASS、M2 未达、M3/M4 部分；QA 30/30；最终发布/push 需用户授权；文档/SDK/决策记录已同步。

## R156 最终发布审计（2026-12-29，Q142 `9371d83`）

- Q142 最终只读审计：全部 PASS，无文档需修、无 blocker；D3 数字与归档一致；D7 manifest 14 项/200,875B 的 SHA/bytes 全过；最终文档与用户 m06165 一致、无过度宣称；SDK 镜像一致；README notes 613/616。**仅剩最终发布/push 用户授权**；QA 30/30。

## R157 最终发布（2026-12-29，用户 m06383 授权）

- 用户 m06383 批准 push 并完成发布；发布说明由草案转为最终发布口径（受限：验收 1/2 PASS、3/4 PARTIAL、M2 延后 v1.x，C box2/通用 GEMM 未证非阻断）。发布动作：推送 main 与 tag `xmnpu-v1.0`；测试/BOM/环境限制按原文保留；不改变验收判定/阈值。

## R137–R152 集成事实（2026-12-29，host-only 文档同步）

- **AB2b（固定 M8N 口径）**：R145 集成 ONNX opt-in `gemm_f32_m8k8_ab2b`；R149 完成 M8N 主机生产闭环（CLI 真实 A/B、`input.bin`、NaN/Inf/B 不一致/conv 守卫、57/57+16/16+QA30；冻结 plan `4293a675…`/ELF `fa430f55…`/expected `6a421aa8…` 不变）；Q136 `0a902b2` 判定四维完成、限制=固定 M=8/K=8/N=512 f32 非任意 GEMM；C box2/f10/窗口上限/通用 GEMM 未证且非固定 M8N 所需（未证非阻断）；设备证据经 SHA 迁移（20261229_004200），生产 runner 经 CLI out_dir 未实跑（仅文件名适配缺口）。
- **探针1**：C box1+dispatch4 单窗 PASS 仅证 4 行/G3（n=1），不证 8 行/C box2/窗口 size/生产；8 行目标由固定 M8N 达成。
- **v1.0 恢复/v1.x**：用户 m06037 接受固定 M8N 口径并恢复 v1.0 收尾；Q137 `aeee739` 审计 D1–D9 待用户、v1-perf 设备窗待 D3、Q101 文档项本轮 R152 修复；验收 1/2 PASS、3/4 PARTIAL、M2 未达/M3/M4 部分不变；发布仍为草案。用户 m06044 要求广义 AB2 纳入 1.x；R151 `e154164` 新增 `notes/xmnpu-v1x-ab2b-plan.md` 与路线图 §5（仅立项，不阻断 v1.0，未开新探针/窗）。不触设备/不 push。
