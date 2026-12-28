# xmnpu 通用 NPU 编译器 v1.0 发布就绪检查清单（Q29 只读审计）

> 生成：2026-12-28，Qwen 子代理（local-qwen4-release-readiness），任务 tree-73f5a29c8ac27b1c / Q29。
> 审计基线：worktree `.worktrees/qwen_release_readiness`，分支 `qwen/v1-release-readiness`，HEAD = main = `6b243c97630ba559e0daa8c50fa1eea34a96ea31`（2026-12-28 20:18），`git status --short` 干净。

## R115 同步注记（2026-12-28，离线/仅主机事实同步；不重写本审计主体）
- 本清单原审计基线仍为 `6b243c9`（2026-12-28 20:18）时点；以下仅补记 R112–R115 已合入 main 的事实，供后续裁决参考。
- Q28 QA 复现夹具预检工具已由 R112 合入 main（`notes/xmnpu-qa-reproducibility.md` §9 / `tools/xmnpu_qa_repro.py`；R112 集成链含 `82c5ce5`）。
- P2-TMA-Probe-A 候选 A 已由 R112 合入 main，且真机单窗 PASS（源记录：commit `ed1b6a5` / `6b243c9` 链内 note `notes/xmnpu-p2-tma-probe-a.md`；证据在 gitignored `artifacts/`，本轮未复跑/未触设备/不得写 device proven）。本清单正文 §4 P0-3 关于 “待定/待复核” 的描述为 6b243c9 审计时点原文，保留不改写。
- Q25 e2e 安全 runner 参数透传（`--runner-*`）已由 R114 合入 main（`3ad1cb4`）。
- 当前 main/R115 集成后基线推进到 R115 最终 HEAD（见本轮同步记录/发布说明草案）；本注记不改变发布结论与待用户裁决项。
> 本清单为**只读审计产物**：仅新增本文件，未修改任何现有文件、未改验收口径/门禁/结论、未触设备、未跑重型测试、未 push、未 rebase。
> 所有引用均为本次审计实际核对过的路径/行号/commit；未核实条目一律标注「未验证/待补证据」，不从旧笔记外推。

## 1. 当前基线

### 1.1 基线 commit 与确定性范围

- **基线 commit**：`6b243c97630ba559e0daa8c50fa1eea34a96ea31`（2026-12-28 20:18，main tip = 本 worktree HEAD）。
- **该 commit 的确定性范围**：仅改 `AGENTS.md`（1 file, +3/−2）——§5 设备探针分工条措辞更新（允许 ds 子代理在 §2 红线内获得更宽泛灵活的设备权限，仍须先离线/静态验证、查看设备健康与 root、串行持锁、超时、单窗、异常即停并保留证据）+ 尾部更新日期。**纯文档，不含代码/阈值/guard/设备行为变更**（`git diff --stat 6b243c9~1 6b243c9` 实测）。
- 前一提交 `3068d02`（20:17）同为纯文档（AGENTS.md 新增设备探针分工条，+4/−1）。两者均不改变任何编译/验收行为。

### 1.2 基线附近 main 历史（均已核实为 main 祖先，新→旧）

| commit | 时间 | 内容 | 性质 |
|---|---|---|---|
| `6b243c9` | 2026-12-28 20:18 | AGENTS ds 探针权限措辞 | 纯文档 |
| `3068d02` | 2026-12-28 20:17 | AGENTS 探针任务交 ds4.1 | 纯文档 |
| `b67f330` | 2026-12-28 20:11 | P2 reduce_anyd 显式 opt-in（`tools/xmnpu_compile.py` +17、`tools/xmnpu_lowering.py` +125、新测试 `tools/test_xmnpu_reduce_anyd_optin.py` 178 行、新 note `notes/xmnpu-p2-reduce-anyd-optin.md` 40 行）；默认 off，本地 406/406，**真机未验证** | 代码（opt-in，默认关闭） |
| `a67c175` | 2026-12-28 20:04 | Q27 文档一致性修正（5 个文档文件；补丁与 `fb623ff`@qwen/v1-docs-fixes 逐字节相同，内容已合入） | 纯文档 |
| `70972f7` | 2026-12-28 20:03 | R111 集成（16 文件：GEMM 扩形、TMA 证据、发布说明草案、文档审计、TMA/notes/SDK 同步；cherry-pick `b4c18f0`←`23c6441`←`a83bdf8`←`55f2e3a`） | 代码+文档 |
| `55f2e3a` | 2026-12-28 19:41 | Q26 文档一致性审计（`notes/xmnpu-v1-docs-consistency-audit.md`） | 纯文档 |
| `a83bdf8` | 2026-12-28 18:56 | 发布说明草案（Q24，基于 main `532a825`=R109） | 纯文档 |

- R110（`047a0b0`+`c648143`）及其全部 7 提交、R111 四个 cherry-pick 均已核实 IN main；Q18–Q27 已并入 R110/R111，**不重复列为未集成**。
- 12-28 真机复跑基线：`notes/xmnpu-p4-device-rerun-20261228.md`（commit `ba8f929`，基线 `260e716`，15 f16 15/15 PASS）——注意该复跑范围仅 15 f16，不含 host-only 分支（`notes/xmnpu-v1-release-matrix.md` §3 已注明）。
- 计数快照（`tools/mlvenv/bin/python tools/xmnpu_doc_counts.py --json`，2026-12-28 20:25 只读实测，基线 6b243c9）：tools 顶层 py=326、notes md=433、notes 顶层文件=436、sdk/xmnpu tracked=900 文件/22,308,416 B。与 R111 提交前计数（325/431/434/893）的差异=b67f330 新增 1 tool+1 note 及 sdk 入账，自洽。
- 能力基线文档：`notes/xmnpu-toolchain-status.md` §16 终稿（:328）；R110/R111 状态节见 §164（:3246）/§165（:3256）。
- R110 批次（Q18–Q23，12-28 18:19–19:38）要点：`3cea7da` 新增 v1.0 同精度设备性能 A/B 协议设计稿（验收 3 PARTIAL 缺口与可执行方案，**未执行**）；`dd544fa` 新增 host-only 性能 A/B 报告工具 `xmnpu_perf_ab.py` 与测试；`047a0b0` 批次集成后同步文档/SDK 与本地回归适配；`c648143` 修复集成误覆盖的 `sdk/xmnpu/README.md`。
- R111 批次（12-28 18:56–20:03）要点：`a83bdf8` 发布说明草案、`55f2e3a` Q26 文档审计、`23c6441` TMA 真机调研（三描述符 B box>1 证据，阻塞维持）、`b4c18f0` GEMM 扩形等，经 cherry-pick 链合入 `70972f7`。

## 2. 验收 1–4 与 Gate M0–M4 逐项对照

口径来源：`notes/xmnpu-general-compiler-roadmap.md` §0（:8-20，验收 1–4 原文 :15-19）与 `notes/xmnpu-v1-acceptance.md` §0（:609-622，2026-12-26 校准/Round 92）；Gate 定义见 roadmap :87 起「里程碑（Gate）」节与 acceptance §2（:743-812）。

### 2.1 验收 1–4（roadmap §0 :15-19）

| 验收项 | 判定 | 证据 | 仍缺项 |
|---|---|---|---|
| 1. 真实模型库 ≥15 编译+真机运行 | **PASS** | acceptance §0 :613 与 §1.1 :631：真实真机通过 = 15 f16 + 2 int8 = 17；注册表 23 = 15+2+5+1，device_pass 22 = 17+5；5 个合成非 CNN 单列不计入；`tinyyolov3` 为 v1 非目标 local fail；仅 host 编译未真机模型数 = 0 | 无（口径内达成） |
| 2. 正确性（浮点容差、量化逐位） | **PASS（Path C 口径；strict ULP 诊断 Fail）** | roadmap :17 已含 Path C 裁定；`notes/xmnpu-p4-ulp-fix.md` §0 :14-21（用户 m27439 授权）：模型级门禁=声明 atol/rtol（默认 0.02/0.02；mobilenetv2 0.05、candy/mosaic 0.6 特例）；15 f16 fail_count=0、FSR4 1080p R2/R1c 14/14 逐位、int8 两整模型 diff=0；`tools/xmnpu_ulp_report.py` 全量 strict Fail 仅诊断，Path A（f32 累加 conv，8–15 轮）列 v1.x | 通用量化/融合边界未覆盖；严格 ≤2 ULP 达标未实现（按裁定不阻断 v1.0） |
| 3. 性能不系统性退化于手写 FSR4 链 | **PARTIAL** | acceptance §0 :615 与 §1.3 :704：1080p 自动 62 段、R2/R2M/R1c 真机 14/14；默认 memplan 4.11×（6,093.2→1,482.3 MB，抽验 6/6 PASS）；主机 ORT CPU 单线程 23 模型 f32 基线 23/23（`notes/xmnpu-ort-baseline.md`） | **同精度设备 A/B 未执行**；ORT GPU/xnnl/手写链对比未做；异步流水与常驻 runner 缺失；Gate M2 未达 |
| 4. 通用性（只写 ONNX、清晰诊断） | **PARTIAL（覆盖子集内 PASS）** | acceptance §0 :616：23 模型注册表/e2e 29/29/registry 5/5；`tinyyolov3` 的 `Loop` 报 `E_UNSUPPORTED_OP`（诊断而非崩溃）；IR 34/34 | 通用 GEMM/Scatter 等算子缺口；P2 生成式 GEMM/Conv/TMA 覆盖不全；P3 融合/布局/异步受限 |

计数口径（Round 92 固定，acceptance §0 :620-622）：真实模型真机通过 = 15 f16 + 2 int8 = 17（均为 ONNX Model Zoo 真实模型）；5 个合成非 CNN 单列（独立 f16 atol=rtol=0.02 真机门禁 5/5），不计入 17；`tinyyolov3` 为 v1 非目标 local fail；注册表 23 = 15 f16 + 2 int8 + 5 synthetic + 1 local fail，device_pass 条目 22 = 17 + 5。

### 2.2 Gate M0–M4（roadmap :87 起；acceptance §2 :743-812）

| Gate | 判定 | 证据 | 仍缺项 |
|---|---|---|---|
| M0 规格与基座 | **PASS** | acceptance §2 P0 节（:743 起）逐项 PASS；规格冻结、模型清单、CLI/API 骨架、Graph IR v2、缺口表齐备 | 无 |
| M1 ≥5 真实模型真机通过 | **PASS（5/5）** | acceptance §0 :620「M1 PASS（5/5）」；§2 :770 | 无 |
| M2 逐点/归约无需手写、GEMM/Transpose/通用 Conv 生成覆盖、性能 ≥ 手写 70–80% | **未达** | acceptance §2 :781 GEMM/Transpose/通用 Conv 生成 MISSING；:782 性能仅单 kernel 探针 0.82ms vs 0.91ms≈0.90×（非图级口径）；TMA B box8 离线判 blocker（`notes/xmnpu-p2-tma-device-evidence.md` §0：65 个 stock ELF 非 3-desc family、无 B box8 字段证据，AB2b blocker 维持） | GEMM/Transpose/通用 Conv 生成式覆盖；TMA B box8 解阻；图级性能 ≥70–80% |
| M3 FSR4 1080p 真机、无手工 `--split-nodes` | **部分达成** | acceptance §2 :799-800：1080p 自动 62 段真机 14/14、默认 memplan 4.11× 达成 | 常驻/异步流水 runner 缺失；`--memplan-regions` 5.03× 真机 FAIL（默认关闭） |
| M4 ≥15 模型+基准+健壮性+交付 | **项1 PASS、项2/3/4 PARTIAL** | acceptance §0 :620 与 §2 :812 | 性能基准 A/B、完整量化/融合、SDK/CI 收尾（详见 §3 阻塞项） |

主机回归证据（R111 顶部注，acceptance :1-25 / README :23-27）：QA 26/26（40.0s）、convgen 43/43、gemm chunking 67/67、onnx_gemm_rank2_m 46/46、matmul_rank2_m 24/24、matmul_batch 19/19、gemm_transa 63/63、gemm_transa_dynamic 23/23（max_err=0.006886）、LayerNorm 82/82、lowering 311 passed 0 failed。

### 2.3 总体发布口径（acceptance §0 :618-622 诚实口径，2026-12-28 Path C 校准）

- 验收 1 达成；验收 2 按 Path C 口径达成 PASS（模型级 atol/rtol 主门禁：15 f16、FSR4 全链逐位、int8 两整模型；严格 ≤2 ULP 诊断仍 Fail，Path A 列 v1.x；全量算子/量化配置边界未完成）。
- 验收 3 的 1080p 自动分段与默认 memplan 4.11× 已达成，但主机 ORT CPU 基线已补齐（仍缺 GPU/手写与同精度设备 A/B）、缺常驻/异步流水与 P2 生成后端覆盖（Gate M2 未达）。
- 验收 4 在 23 模型注册表、CI 与诊断上取得进展，通用算子/生成器覆盖仍有明确缺口。
- **发布口径**：f16 通用 CNN/MLP 子集 + int8 mobile/shuffle 整图 + FSR4 专用全链可用；P4 非 CNN 为独立门禁的合成模型补充；通用 GEMM/完整量化/融合/常驻 runner/性能基线列为 v1.x 后续。
- 本清单不改变上述口径，仅做就绪核对；若 lead/用户决定按更宽口径发布，需先补齐 §3 对应阻塞项。

## 3. 发布阻塞项与待用户决策项

1. **Path C 与 AGENTS §1 ULP 措辞冲突（需用户授权）**：`AGENTS.md:14`「浮点 ≤1–2 ULP」与 `AGENTS.md:78`「f16 目标 ≤1–2 ULP」仍是旧口径，与 roadmap :17 / `notes/xmnpu-p4-ulp-fix.md` §0 的 Path C 裁定（模型级 atol/rtol 门禁、strict ULP 仅诊断）冲突。Q26 审计列为 P1 高严重度（`notes/xmnpu-v1-docs-consistency-audit.md` 第 1 项）。**修改 AGENTS.md 需用户授权**，本任务未动。
2. **验收 3 同精度设备 A/B 未执行（需设备窗口）**：`notes/xmnpu-v1-release-matrix.md` §5（:45 起）明确列为「未验证」；ORT CPU f32 基线与设备 p4_bench f16 不可直接比。A/B 协议设计稿已在 main（R110 `3cea7da`：`notes/xmnpu-v1-perf-ab-protocol.md` 126 行，标注「未执行」），host-only 报告工具已具备（`dd544fa`：`tools/xmnpu_perf_ab.py` 448 行 + 测试 307 行 + `notes/xmnpu-perf-ab-tool.md`）——**执行本身需要设备窗口**。发布前若要在文档中宣称性能结论，必须补做或明确标注未验证。
3. **M2 GEMM/Transpose/通用 Conv 生成缺失 + TMA B box8 阻塞**：见 §2.2；这是 v1.x 范围（acceptance §0 :620-622 发布口径已将通用 GEMM/完整量化/融合/常驻 runner/性能基线列为 v1.x 后续），但若按 M2 字面标准则未达——发布口径需 lead/用户明确「按子集发布」。
4. **TMA 探针 A 真机结果待定**：分支 `ds/p2-tma-probe-a` 的 note（tip `ed1b6a5`，20:23）已记录候选 A（B box rows=2/dispatch=1，复用 AB2a ELF `probe_ProbeGemmAb2aM8K1N512F32_7cca64e1d8.elf`，新 plan SHA256 `7b4dcc32…`，guard 登记 `tma_probe_a_b2_f32_plan`）真机单窗 PASS（2026-12-28 20:21:52，out[0:2048] 逐字节一致）。**但**：证据在 gitignored `artifacts/` 下、未合入 main、待 lead 复核。任务描述中 @`a3cb557` 已过时（分支现 tip 为 `ed1b6a5`）。**未验证/待 lead 复核**，不得计入 main 现状。
5. **release notes 为草案且基线过期（需用户批准）**：`docs/xmnpu-v1.0-release-notes-draft.md:3`「状态：草案，未获最终发布批准」；其基线为 main `532a825`（R109），**已落后于 6b243c9**——§7 待集成批次索引（:137 起）中 R110 七提交现已 IN main、`ds/p2-gemm-shapes@6ca16ad` 内容已经 R111 集成、sdk tracked 计数已变（881→900）。发布批准前须按当前基线更新并获用户裁决（草案 §6 :126 起列 8 项决策：性能基线口径/频点策略/是否接受 PARTIAL 发布/Path C 与 AGENTS 措辞统一/真机窗口授权/复跑 JSON 归档/tinyyolov3 归属/批次范围）。
6. **QA 夹具依赖 gitignore 的复现限制**：`.gitignore:5` 忽略 `artifacts/`，本地 QA 26/26 入口 `artifacts/xmnpu/qa/run_local_tests.py` 不随仓分发，干净 checkout 不可复现（Q26 实测 MISS；`notes/xmnpu-qa-reproducibility.md` §2-§3 :15-33 列 7 项夹具依赖：qa 入口、fsr4 npz×4、prepared 23 项、golden 27 npz、mlvenv、npu/out）。发布说明须注明该限制或补最小夹具清单。
7. **无主仓/设备提交则标注「待验证」**：本审计未触设备、未跑真机；所有真机相关结论均引自既有 note/commit。凡本清单中标「未验证/待补证据」的条目，发布前不得升级为已验证表述。
8. **Q26 审计遗留文档项（发布前应处理或注明）**：P2 final-report.md §16/§17 过期无历史标注、P4 Q20 m1_*.json 计数错误、P6 sdk 字节差 29B、P7 路线图 sdk 体积旧值、P8 Q21 基线过期（均低严重度，见 `notes/xmnpu-v1-docs-consistency-audit.md`）。

## 4. 未集成分支与未落地变更清单（不计入 main 现状）

| 分支 | tip | 内容 | 集成注意事项 |
|---|---|---|---|
| `qwen/v1-qa-repro` | `82c5ce5`（含 `467217b`） | 新增 `tools/xmnpu_qa_repro.py`（525 行，只读检查 11 项夹具依赖）+ `tools/test_xmnpu_qa_repro.py`（345 行，44/44）+ `notes/xmnpu-qa-reproducibility.md` §9（+37 行） | 纯离线、只读检查，低风险；建议集成以支撑 §3.6 复现限制说明 |
| `ds/p2-tma-probe-a` | `ed1b6a5`（链：`7eac730` 设计稿 → `a09b808` 离线探针 → `a3cb557` runner → `ed1b6a5` 真机单窗 PASS 记录） | `notes/xmnpu-p2-tma-probe-a.md`（433 行）、`tools/xmnpu_p2_tma_probe_a.py`（1155 行）+ 测试 776 行、`tools/xmnpu_guard.py` +268、`tools/xmnpu_p2_tma_probe_a_run.py`（480 行）+ 测试 222 行；note 记录候选 A 真机单窗 PASS | **任务描述 @a3cb557 已过时**；真机证据 gitignored、未入 main、待 lead 复核后决定是否集成；guard 登记需随集成复核 |
| `ds/p2-gemm-shapes` | `6ca16ad` | GEMM 扩形 | **非 main 祖先但与 main 的 gemm 文件 diff 为空**——内容已经 R111 `b4c18f0` 集成，分支冗余，无需集成 |
| `qwen/v1-docs-fixes` | `fb623ff` | Q27 文档修正 | 补丁与 main `a67c175` 逐字节相同，内容已合入，无需集成 |

## 5. 发布前最小行动清单

**P0（发布前必须完成或明确裁决）**
- [P0-1] 用户授权统一 `AGENTS.md:14`/`:78` ULP 措辞与 Path C 口径（可离线；需用户授权）。
- [P0-2] 用户批准发布说明草案，并按基线 `6b243c9` 更新其 §3 验收矩阵、§7 批次索引与计数（可离线；需用户裁决）。
- [P0-3] lead 复核 `ds/p2-tma-probe-a@ed1b6a5` 真机单窗 PASS 证据并决定是否集成（需设备窗口或 lead 裁决；证据当前 gitignored）。
- [P0-4] 验收 3 同精度设备 A/B 性能对比，或在发布文档中明确标注「未验证」（需设备窗口）。

**P1（建议发布前完成）**
- [P1-1] 集成 `qwen/v1-qa-repro@82c5ce5`（可离线；低风险）。
- [P1-2] 发布说明注明 QA 夹具 gitignore 复现限制，或补最小夹具清单（可离线）。
- [P1-3] `b67f330` reduce_anyd opt-in 真机验证（需设备窗口；默认 off，不阻断发布）。
- [P1-4] 发布口径声明：按「f16 通用 CNN/MLP 子集 + int8 整图 + FSR4 专用全链」发布，通用 GEMM/完整量化/融合/常驻 runner/性能基线列 v1.x（acceptance §0 :620-622 口径，需 lead/用户确认）。
- [P1-5] 处理 Q26 遗留文档项（final-report 历史标注、计数勘误等，可离线）。

## 6. 限制与口径

- 本审计为只读：仅新增本文件；未修改任何现有文件、未改验收口径/门禁/结论、未触设备、未 push、未 rebase。
- 判定依据全部来自仓库内可核对的 note/commit/行号；凡未在本基线核实的条目均标「未验证/待补证据」，未从旧笔记外推。
- 已知口径冲突（如实记录，不擅自修正）：AGENTS §1/§5 ULP 措辞 vs Path C 裁定（§3.1）；M2 字面标准 vs 发布子集口径（§3.3）。
- 历史快照提醒：`notes/xmnpu-v1-acceptance.md` §1–§5 为 2026-12-22 快照（:626-627 声明），当前口径只以 §0 与 `notes/xmnpu-toolchain-status.md` §20–§81 顶部注为准；能力基线见 toolchain-status §16（:328）。
- 审计时间窗：2026-12-28 20:21–20:32。期间 `ds/p2-tma-probe-a` 分支 tip 由 `a3cb557` 前进到 `ed1b6a5`（20:23 真机结果记录），任务描述中的 @`a3cb557` 因此过时；本清单按审计时点如实记录。
- 本清单不替代发布批准流程；最终发布与否由 lead/用户按 §3 决策项裁决。

## 附录 A：本次审计使用的只读核对命令（均可复核）

```bash
cd "/vol1/1000/DeepSeek 工作区/小米Pad项目/.worktrees/qwen_release_readiness"
git branch --show-current && git rev-parse HEAD && git status --short   # 基线与干净状态
git log --format="%h %ad %s" --date=format:"%Y-%m-%d %H:%M" -8          # 近期 main 历史
git diff --stat 6b243c9~1 6b243c9                                       # 基线 commit 范围（仅 AGENTS.md +3/−2）
git branch --merged main                                                # 未合入分支判定（§4 表）
git show --stat --format="%h %s" 3cea7da / dd544fa                      # R110 文件清单核实
tools/mlvenv/bin/python tools/xmnpu_doc_counts.py --json                # 计数快照（只读，不写文件）
grep -n "ULP" AGENTS.md                                                 # :14 / :78 旧口径定位
sed -n '8,20p' notes/xmnpu-general-compiler-roadmap.md                  # 验收 1–4 原文
sed -n '609,627p' notes/xmnpu-v1-acceptance.md                          # §0 一页结论与历史快照声明
sed -n '14,21p' notes/xmnpu-p4-ulp-fix.md                               # Path C 裁定 §0
grep -n "artifacts" .gitignore                                          # :5 复现限制根因
```

## 附录 B：关键数字速查（均已在本基线核实）

| 项目 | 数值 | 出处 |
|---|---|---|
| 基线 commit | `6b243c97630ba559e0daa8c50fa1eea34a96ea31`（2026-12-28 20:18） | `git rev-parse HEAD` |
| 真实模型真机通过 | 17 = 15 f16 + 2 int8（注册表 23，device_pass 22） | acceptance §0 :613/:620 |
| 合成非 CNN 独立门禁 | 5/5（不计入 17） | acceptance §0 :613 |
| 浮点门禁 | 声明 atol/rtol（默认 0.02/0.02；mobilenetv2 0.05、candy/mosaic 0.6） | ulp-fix §0 :16 |
| strict ≤2 ULP | 全量 Fail（仅诊断） | ulp-fix §0 :17；acceptance §0 :614 |
| FSR4 1080p | 自动 62 段，R2/R2M/R1c 真机 14/14 逐位 | acceptance §0 :615 |
| 默认 memplan | 4.11×（6,093.2→1,482.3 MB，抽验 6/6 PASS） | acceptance §0 :615 |
| ORT CPU f32 基线 | 23/23 ok（单线程） | acceptance §0 :615；ort-baseline note |
| Gate | M0 PASS；M1 PASS 5/5；M2 未达；M3 部分；M4 项1 PASS 项2/3/4 PARTIAL | acceptance §0 :620 |
| 本地 QA | 26/26（R111 注 40.0s） | acceptance 顶部注 :1-25 |
| 计数（6b243c9） | tools 326 / notes 433 / notes 顶层 436 / sdk tracked 900（22,308,416 B） | doc_counts 实测 20:25 |
| 探针 A 单窗 | PASS 2026-12-28 20:21:52（分支 note，未入 main，待复核） | ds/p2-tma-probe-a@ed1b6a5 note §0 |

_生成于 2026-12-28，Q29 只读审计；基线 6b243c9；引用均可复核。_
