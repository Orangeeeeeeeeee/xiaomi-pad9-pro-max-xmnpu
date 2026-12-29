# xmnpu 通用编译器 v1.0 发布验收证据矩阵

> 只读审计笔记（不改代码、不触设备、不 push）。供 lead 复核与后续发布判断。
> 审计基准：worktree 分支 `qwen/v1-release-matrix`，HEAD=main `243a8f7`（2026-12-28）。
> 权威口径：`notes/xmnpu-general-compiler-roadmap.md` §0（验收口径）+ `notes/xmnpu-v1-acceptance.md` §0 顶部更新注（2026-12-28 Path C 校准）。两者冲突时以 §0 为准；`notes/xmnpu-v1-acceptance.md` §1–§5 为 2026-12-22 历史快照，旧数字已过期。

## 1. 总览表（roadmap §0 验收 1–4 逐条）

| 验收条目（roadmap §0 原文/编号） | 当前判定 | 证据（路径 + 关键数字/commit/日期） | 缺口/风险 | 最小下一步 | 真机验证 |
|---|---|---|---|---|---|
| **1. 真实模型库 ≥15 个编译成功并真机运行** | **PASS** | `notes/xmnpu-v1-acceptance.md` §0/§1.1（:603/:625）；`models/models.json` 注册表 23=15 f16+2 int8+5 synthetic+1 local fail，device_pass 22=17+5；15 f16 `models/reports/m1_*.json` 均 `mode=device`/`fail_count=0`；2 int8 整模型 diff=0/max_abs=0（`models/reports/e2e_evidence_20261223/int8_*_result.json`，2026-12-23）；12-28 复跑 15/15 device pass fail=0（`notes/xmnpu-p4-device-rerun-20261228.md`，commit `ba8f929`，基线 main `260e716`，2026-12-28 16:20:04–16:30:22）；12-22 队列 `models/reports/p4_device_20261222_100852.json`（sha256 `685ff6e8…`） | 5 合成非 CNN 单列不计入 17（独立门禁 5/5）；`tinyyolov3` 非目标 local fail（`m1_tinyyolov3.json`）；12-28 复跑证据 JSON 在 `artifacts/`（.gitignore 未提交），仅笔记+sha256 可复核；复跑仅 15 f16，不含 int8/合成 | 集成轮把 12-28 复跑摘要同步到验收/SDK 文档；如需 git 内证据，提交摘要 JSON 到 `models/reports/` | Y |
| **2. 正确性：浮点声明 atol/rtol 内；严格 ≤2 ULP 仅诊断；量化逐位/按约定** | **PASS（Path C 口径；strict ULP 诊断 Fail）** | roadmap §0.2 原文 + `notes/xmnpu-p4-ulp-fix.md` §0（2026-12-28 Path C 裁定，用户 m27439 授权）；15 f16 `fail_count=0`（默认 atol/rtol 0.02/0.02，mobilenetv2 0.05、candy/mosaic 0.6 特例；candy max_abs 0.5657、mosaic 1.044 在声明特例内）；FSR4 1080p R2/R1c 14/14 逐位；int8 2 整模型 diff=0/max_abs=0；非 CNN 真机 5/5（atol=rtol=0.02）；`notes/xmnpu-v1-acceptance.md` §0/§1.2（:664） | 严格 ≤2 ULP 全量矩阵 **Fail**（`tools/xmnpu_ulp_report.py` 诊断，Path A 列 v1.x）；通用量化/融合边界未覆盖；**AGENTS.md §1 仍写"浮点 ≤1–2 ULP"未同步 Path C 口径（冲突）** | lead 确认 Path C 为 v1.0 终态口径；AGENTS.md §1 口径同步需改文件授权 | Y |
| **3. 性能：相对手写 FSR4 链无系统性退化（图级/延迟目标）** | **PARTIAL** | `notes/xmnpu-v1-acceptance.md` §0/§1.3（:698）；1080p 自动 62 段 R2/R2M/R1c 真机 14/14；默认 memplan **4.11×**（6,093.2→1,482.3 MB，新默认真机抽验 6/6 PASS）；ORT CPU 单线程 23 模型 f32 基线 23/23 ok（`notes/xmnpu-ort-baseline.md`、`models/reports/ort_cpu_baseline.json`）；`models/reports/p4_bench.json`（15 模型 plan 88,092,436 B / nodes 147,889） | **缺同精度设备 A/B**（优化 vs 手写/基线）；ORT CPU f32 与设备 p4_bench f16 不可直接比；缺 ORT GPU/xnnl 基线；缺异步流水/常驻 runner；Gate M2 未达；多 bench 快照 generated_at/reports_dir 不同不可直接比较 | lead 定性能基线口径（同精度设备 A/B 或手写链参考）；补 ORT GPU/xnnl 基线需设备/授权 | Y（1080p/memplan 抽验）/ N（A/B 基线缺） |
| **4. 通用性：新模型只写 ONNX；缺算子/形状清晰诊断而非崩溃** | **PARTIAL（覆盖子集内 PASS）** | `notes/xmnpu-v1-acceptance.md` §0/§1.4（:722）；23 模型注册表/e2e/CI（e2e 29/29、registry 5/5）；`tinyyolov3` 的 `Loop` 报 `E_UNSUPPORTED_OP`、IR 34/34；`notes/xmnpu-p4-robustness.md` 40/40 PASS（25 定向负例+15 fuzz，seed `0x584D4E5055`，`models/reports/p4_robustness.json`）；错误码 E_MODEL_PARSE/…/E_INTERNAL | 通用 GEMM/Scatter 缺口仍在；P2 生成式 GEMM/Conv/TMA 覆盖不全（loop8/TMA 计数循环冻结）；P3 融合/布局/异步受限；fuzz 仅 ONNX 变异（无随机 plan/ELF 变异/运行期故障注入） | 补通用 GEMM/Scatter 主机 lowering+真机；扩展 fuzz 到 plan/ELF 变异 | Y（注册模型）/ N（缺口算子） |

## 2. Gate M0–M4 逐条（roadmap §4 / v1-acceptance §2）

| Gate | 判定 | 证据与说明 |
|---|---|---|
| **M0**（P0 规格与基座） | **PASS** | `notes/xmnpu-v1-acceptance.md` §2 P0 全 PASS；口径冻结/模型清单/golden/CLI 骨架/IR v2/缺口表已落盘 |
| **M1**（P1 ≥5 真实模型真机） | **PASS（5/5）** | v1-acceptance §0/§2；12-28 复跑 M1 五模型（mnist/super_resolution/mobilenetv2/squeezenet11/resnet18_v2）全 PASS |
| **M2**（P2 生成内核 ≥手写 70–80%） | **未达** | GEMM/Transpose/通用 Conv 生成 MISSING；性能仅单 kernel 探针 0.82ms vs 手写 0.91ms≈0.90×（非门禁）；TMA-in-loop FAIL 冻结（v1-acceptance §2/§3.6） |
| **M3**（P3 内存 ≥2×、1080p FSR4 真机、无手工 --split-nodes） | **部分达成** | 1080p 真机+自动分段达成；默认 memplan 4.11×≥2×（当前口径）达成，但 §1.3/§2 快照写 1.67×<2×（口径冲突，以 §0 为准）；regions 5.03× 真机 FAIL 默认关闭不计验收；常驻 runner 未做 |
| **M4**（P4 ≥15 模型+性能基准+SDK/CI） | **项1 PASS、项2/3/4 PARTIAL** | 项1（≥15 模型真机）PASS；项2 性能基准 PARTIAL（缺 A/B/GPU/xnnl）；项3 健壮性 PARTIAL（fuzz 仅 ONNX 变异）；项4 打包 PARTIAL（SDK 逐轮同步非单一快照、最终签收待 lead） |

## 3. 证据冲突 / 口径差异（需 lead 留意）

1. **模型计数**："15 f16" vs "17 真实模型" vs "5 合成" vs "tinyyolov3 非目标"。当前口径（Round 92/v1-acceptance §0）：真实 17=15 f16+2 int8，5 合成单列不计入，tinyyolov3 非目标 local fail。`notes/xmnpu-p4-final.md` 正文旧快照"15/18 设备 PASS"已过期（顶部 Round 92 注 :9–13 取代）。
2. **ULP 口径**：AGENTS.md §1 "浮点 ≤1–2 ULP" vs roadmap §0/v1-acceptance Path C "atol/rtol 门禁 + strict ULP 仅诊断（当前 Fail）"。以 roadmap §0 为准；AGENTS.md 未同步。
3. **memplan 内存**：§0 默认 4.11×（当前，:206/:609）vs §1.3/§2 快照 1.67×<2×（2026-12-22，:705/:717/:786）。头部注（:8）明确 §1–§5 旧数字过期，以 §0 为准；regions 5.03× 真机 FAIL 默认关闭不计验收。
4. **int8 证据**：当前 bitwise-exact（diff=0，`e2e_evidence_20261223`）vs 历史 fail/dry_run 快照（`m1_mobilenetv2_int8_history_local_fail_ort_golden_0708.json` 等）。历史快照标记 superseded，共存不冲突但需注明口径。
5. **bench 快照不可直接比较**：`p4_bench.json`（离线聚合）vs `p4_device_20261222_100852.json`（真机队列）vs 12-28 bench（compile 18,927.31ms）——generated_at/reports_dir 不同，不能直接算加速比（p4-evidence-matrix §5）。
6. **1080p 真机**：`notes/xmnpu-toolchain-status.md` §16.3（2026-12-18）"1080p 真机当时未验证 compile-only" vs v1-acceptance §0"1080p R2/R1c 真机 14/14"。§16 为旧基线，已被后续真机验证覆盖。
7. **12-28 复跑范围**：仅 15 f16，不含 int8/合成/tinyyolov3；且基线 main `260e716` 不含 host-only 分支（Q16 maxmin、Q17 softmax-axis2、P2 rowfallback/audit），这些分支设备语义未盘点。

## 4. 需要 lead 决策 / 用户授权的事项

1. **性能基线口径裁决**："不退化于手写 FSR4 链"以何种基线为准（同精度设备 A/B / 手写链参考 / ORT CPU 仅诊断）——需 lead 定口径，补基线可能需设备窗口。
2. **Path C 终态确认**：用户已授权（m27439），但 lead 应确认 strict ULP Fail + Path A 列 v1.x 作为 v1.0 发布非阻塞项；AGENTS.md §1 口径同步需改文件授权。
3. **发布阻塞项裁决**：M2 未达 / M3 部分达成 / M4 项2–4 PARTIAL——v1.0 是否按"f16 CNN 子集 + int8 mobile/shuffle 整图 + FSR4 专用全链"发布口径放行（v1-acceptance §0 已列），还是要求 M2/M3 全达成。
4. **真机验证窗口**：若需补同精度 A/B、ORT GPU/xnnl 基线、regions 真机修复验证、int8/合成复跑——需设备窗口 + 持锁 + 用户授权（AGENTS §2 红线）。
5. **证据归档**：12-28 复跑 JSON 在 `artifacts/`（gitignore 未提交）——是否提交摘要到 `models/reports/` 或 SDK 镜像（`sdk/xmnpu/notes` 尚未同步本文件）。
6. **非目标/缺口归属**：tinyyolov3 非目标确认；通用 GEMM/Scatter/完整量化/融合/常驻 runner 是否明确列 v1.x。

## 5. 未验证项及理由（不能把计划当结果）

| 项 | 状态 | 理由 |
|---|---|---|
| 同精度设备 A/B（优化 vs 手写/基线） | 未验证 | 缺基线口径与数据；bench 数字非优化收益结论（p4-evidence-matrix §5） |
| ORT GPU 基线 | 未验证 | ORT 仅 CPUExecutionProvider（ort_cpu_baseline.json） |
| xnnl 基线 | 未验证 | 无报告（p4-evidence-matrix §5） |
| M2 生成内核性能 ≥手写 70–80% | 未验证 | 仅单 kernel 探针 0.90×，非门禁、非全模型 A/B |
| 常驻 runner / 异步流水 | 未实现/未验证 | v1-acceptance §0/§2 明确未做 |
| regions memplan 5.03× 真机 | FAIL（默认关闭） | 设计真机 FAIL，不计验收（v1-acceptance §0:207） |
| 严格 ≤2 ULP 全量矩阵 | FAIL（诊断） | 非未验证，是明确 Fail；Path A 列 v1.x（p4-ulp-fix §0） |
| host-only 分支设备语义（Q16/Q17/P2 rowfallback） | 未盘点/未验证 | 12-28 复跑基线 `260e716` 不含这些分支（rerun 笔记 §范围2） |
| 通用量化/融合边界 | 未覆盖 | v1-acceptance §0 验收2 缺口 |
| SDK 单一快照最终签收 | 待 lead | 逐轮同步非单一快照（v1-acceptance §2 M4 项4） |

## 6. 真实模型证据清单（17 真实 + 5 合成 + 1 非目标）

**15 个 f16 真实模型**（12-28 复跑 `notes/xmnpu-p4-device-rerun-20261228.md`，main `260e716`，全部 `fail=0`；容差默认 atol/rtol 0.02/0.02，特例已标注）：

| 模型 | plan sha（前 12） | max_abs | 容差 | 备注 |
|---|---|---|---|---|
| mnist | `5c650c473905` | 0.00485 | 0.02/0.02 | M1 |
| super_resolution | `baa804278ab7` | 0.00194 | 0.02/0.02 | M1 |
| mobilenetv2 | `04a6102f86d8` | 0.04037 | **0.05**（特例） | M1 |
| squeezenet11 | `8629fa11a099` | 0.01915 | 0.02/0.02 | M1 |
| resnet18_v2 | `1c7db427d821` | 0.01483 | 0.02/0.02 | M1 |
| densenet121 | `74a6edaf405d` | 0.02355 | 0.02/0.02 | tileir |
| emotion_ferplus | `feb347374a09` | 0.00165 | 0.02/0.02 | |
| tinyyolov2 | `ba3db60e8170` | 0.01515 | 0.02/0.02 | |
| googlenet | `b89729e87660` | 0.00050 | 0.02/0.02 | tileir |
| inceptionv1 | `9238118531d4` | 0.00022 | 0.02/0.02 | |
| ultraface_rfb320 | `cfb7fb4fdb1c` | 0.00089 | 0.02/0.02 | |
| candy | `b17438ef52bb` | 0.5657 | **0.6**（特例） | 超 0.5 但在声明特例内 |
| mosaic | `d47526afd83c` | 1.044 | **0.6**（特例） | 超 1.0 但在声明特例内 |
| shufflenetv2 | `dca6d03becca` | 0.03540 | 0.02/0.02 | |
| efficientnet_lite4 | `38d3cee17c5f` | 0.00044 | 0.02/0.02 | |

**2 个 int8 真实模型**（整模型，2026-12-23，`models/reports/e2e_evidence_20261223/int8_mobilenetv2_result.json`、`int8_shufflenetv2_result.json`）：diff=0 / max_abs=0 / attempts=1 / retry=false（逐位一致）。

**5 个合成非 CNN 模型**（独立 f16 atol=rtol=0.02 真机门禁 5/5，单列不计入 17；`models/reports/e2e_evidence_20261223/p4_noncnn_*`、`p4_noncnn_matrix.json`）：attn_pool、embedding_lookup、mlp_tabular、seq_tagging_mlp、wide_deep_rec。其中 wide_deep_rec/seq_tagging_mlp 的 max_ulp 119/16 仅诊断。

**1 个非目标**：`tinyyolov3`（`m1_tinyyolov3.json`）v1 非目标 local fail，`Loop` 报 `E_UNSUPPORTED_OP`。

## 7. 逐条证据细节（验收 1–4）

- **验收 1（≥15 真实模型真机）**：注册表 `models/models.json` 23 模型 = 15 f16 + 2 int8 + 5 synthetic + 1 local fail；device_pass 条目 22 = 17 + 5；仅 host 编译未真机模型数 = 0（v1-acceptance §0）。12-22 队列报告 sha256 `685ff6e8…`（15/15，10:08:52–10:18:29）；12-28 复跑 15/15（sha `7050da8f…`/`17cab541…`，gitignore 未提交）。
- **验收 2（正确性）**：主门禁 = 模型级 atol/rtol（15 f16 fail_count=0）+ FSR4 1080p 全链逐位（R2/R1c 14/14）+ int8 两整模型 diff=0。strict ≤2 ULP 全量 Fail（`tools/xmnpu_ulp_report.py` host-only 诊断）；bias second rounding 可致最大 95 ULP，融合 bias 后最大 1 ULP（host 仿真）；deep f16 逐层舍入不支持 strict 作门禁（p4-ulp-fix §0）。Path A（通用 f32 累加 conv，预计 8–15 轮）列 v1.x。
- **验收 3（性能）**：1080p 自动 62 段、R2/R2M/R1c 真机 14/14；默认 memplan 4.11×（6,093.2→1,482.3 MB，新默认真机抽验 6/6 PASS）；regions 5.03× 设计真机 FAIL（默认关闭）；ORT CPU 单线程 23 模型 f32 基线 23/23 ok（2 量化仅 ReferenceEvaluator golden 诊断）。缺同精度设备 A/B、ORT GPU/xnnl/手写基线、异步流水/常驻 runner。
- **验收 4（通用性）**：只写 ONNX + 自动分段替代 `--split-nodes`；robustness 40/40（25 定向负例 + 15 fuzz，seed `0x584D4E5055`）；错误码体系完整、无 traceback、不触设备。P2 静态探针 AB2a（8 行 16,384 B 真机 PASS）/AB2b（B box8 离线 blocker）/loop8（TMA 计数循环冻结）；通用 GEMM/Scatter 缺口仍在。

## 8. 证据检索范围

- **读取笔记**（worktree `notes/`）：`xmnpu-general-compiler-roadmap.md`（§0 :15–20）、`xmnpu-v1-acceptance.md`（§0 :603–622、§1.1–§1.4 :625–736、§2 :737–809、§3 :810–1029）、`xmnpu-p4-final.md`（Round 92 注 :9–13）、`xmnpu-p4-evidence-matrix.md`（as-of `1dbf705`）、`xmnpu-p4-model-catalog.md`、`xmnpu-p4-e2e-evidence.md`（Round 42）、`xmnpu-p4-robustness.md`、`xmnpu-p4-bench.md`、`xmnpu-p4-device-rerun-20261228.md`（全文）、`xmnpu-p4-ulp-fix.md`（§0）、`xmnpu-toolchain-status.md`（§16 :328）、`AGENTS.md`。
- **读取数据**：`models/models.json`（注册表 23）；`models/reports/{m1_*.json（16 个，含 tinyyolov3 非目标）, p4_device_20261222_100852.json, p4_bench.json, p4_robustness.json, p4_noncnn_matrix.json, ort_cpu_baseline.json}`；`models/reports/e2e_evidence_20261223/`（13 文件：2 int8 + 5 合成 noncnn）。
- **git 核验**：HEAD/main=`243a8f7`（2026-12-28）；`ba8f929`（12-28 复跑笔记，+54 行）；`260e716`（AGENTS 集成回退）；`1dbf705`（evidence-matrix as-of，HEAD 祖先）。
- **工具存在性核验**：`tools/xmnpu_p4_evidence.py`、`tools/xmnpu_ulp_report.py`、`tools/check_device_queue_evidence.py`。
- **日期**：审计 2026-12-28；证据日期 2026-12-22 / 12-23 / 12-25 / 12-26 / 12-28。
- **限制**：本审计只读，未触设备/未跑测试/未 push；12-28 复跑原始 JSON 在 `artifacts/`（gitignore），仅凭笔记 sha256 与 scratch 路径复核。

---

## 9. 勘误/后续注（2026-12-28 追加，Q27 文档一致性修正；原审计正文与表格保持不变）

- **`models/reports/m1_*.json` 计数勘误**：§8「读取数据」中「`m1_*.json`（16 个，含 tinyyolov3 非目标）」为计数错误。实测（本 worktree，main `c648143`）：`models/reports/m1_*.json` 共 **93** 个文件（`git ls-tree -r --name-only HEAD -- models/reports/ | grep -c 'm1_.*\.json'`），其中非 history 主报告 **18** 个（15 f16 + 2 int8 + tinyyolov3 非目标；`ls models/reports/m1_*.json | grep -vc '_history_'`），其余 **75** 个为 history/evidence 变体（文件名含 `_history_`）。原「16 个」与任何一致口径不符（仅 15 f16 + tinyyolov3 = 16 勉强吻合但漏 2 个 int8），系历史基线 `243a8f7` 下的计数错误。
- Q26 只读审计（`qwen/v1-docs-consistency-audit` @ `7d76bf3`，基线 main `532a825`）在 `532a825` 时点实测同为 93 总 / 18 主报告，与本注一致。
- 本注为勘误附录：原审计正文、表格、基线 `243a8f7` 与日期均保留不改；93/18/75 为 `c648143` 时点实测，不同基线计数不混写。