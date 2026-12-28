# Round 94 P4 证据矩阵 + 严格 ULP 诊断只读工具集成与 SDK 同步记录（2026-12-28，local-qwen4-r94-r95）

> 日期：2026-12-28（Asia/Shanghai）· 分支/worktree：`qwen/r94-r95` / `/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/qwen_r94_r95` · 基线 main `08c47f2`（Round 93 校准提交后）· TMPDIR `/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/.tmp_qwen_r94_r95` · **仅主机/离线**，未触设备/adb/su/NPU/重启，不 push，不得写 device proven。

## 1. 背景与集成

- 仅 cherry-pick 两个只新增文件的分支提交，**未 pick 其它提交**：
  - `qwen/p4-matrix@337d226`（3 files +1463：`tools/xmnpu_p4_evidence.py` 912、`tools/test_xmnpu_p4_evidence.py` 416、`notes/xmnpu-p4-evidence-matrix.md` 135）→ 提交 `1b0ae1f`；
  - `qwen/ulp-diag@f1ee33d`（3 files +1313：`tools/xmnpu_ulp_report.py` 734、`tools/test_xmnpu_ulp_report.py` 444、`notes/xmnpu-p4-ulp-diag.md` 135）→ 提交 `76528d3`。
  - 均无冲突；diff vs `08c47f2` 为 **6 files +2776**。
- 保留 R93 全部内容（Concat1d、R92 证据/验收计数口径、R89–R91 ncl1d 链）；IR registry **87 不变**、`LOWERING_OPS` **49 不变**；`xmnpu_ir.py`/`xmnpu_onnx_importer.py`/registry/模型注册表结论未改。
- 两工具均为**只读诊断/复核**：不改编译器/内核/runtime/ELF/plan/guard/preflight/阈值/验收口径/模型注册表结论，不宣告新 PASS/达标；无新 ELF/kernel/runtime/plan ABI。

## 2. 本轮改动

- `tools/xmnpu_p4_evidence.py`（新增，912 行）：P4 证据矩阵/门禁摘要只读复核工具，schema `xmnpu.p4_evidence_matrix.v1`，纯 stdlib；对 `models/models.json` 注册表、e2e 报告、bench 快照做声明 vs 重算计数一致性核验。
- `tools/test_xmnpu_p4_evidence.py`（新增，416 行）：8 项测试（含真实仓库 smoke 只读校验）。
- `notes/xmnpu-p4-evidence-matrix.md`（新增，135 行）：P4 证据矩阵复核笔记（用途/限制/计数/缺口）。
- `tools/xmnpu_ulp_report.py`（新增，734 行）：严格 ULP 诊断只读工具（IEEE-754 有序整数键 ULP，镜像 `xmnpu_e2e_model.py` 口径）。
- `tools/test_xmnpu_ulp_report.py`（新增，444 行）：23 项测试（1 条件 SKIP）。
- `notes/xmnpu-p4-ulp-diag.md`（新增，135 行）：严格 ULP 诊断笔记（现状/根因/Path A/C 未决）。
- `notes/xmnpu-toolchain-status.md`：新增 §148。
- `notes/xmnpu-v1-acceptance.md`：新增 Round 94 顶部注、更新时间行。
- `README.md`：新增 Round 94 节、更新 `notes/` 计数。
- `sdk/xmnpu/README.md`、`sdk/xmnpu/CHANGELOG.md`：新增 Round 94 节。
- SDK 镜像：`tools/xmnpu_p4_evidence.py`、`tools/test_xmnpu_p4_evidence.py`、`tools/xmnpu_ulp_report.py`、`tools/test_xmnpu_ulp_report.py`、`notes/xmnpu-p4-evidence-matrix.md`、`notes/xmnpu-p4-ulp-diag.md`、`notes/xmnpu-toolchain-status.md`、`notes/xmnpu-v1-acceptance.md`、`notes/xmnpu-p3-sdk-sync-20261228-r94.md`。

## 3. 证据与验收状态（当前口径，保留 R92/R93）

- Gate M1 **PASS**；验收 1 **PASS**；验收 2/3/4 **PARTIAL**；Gate M4 项1 **PASS**、项2/3/4 **PARTIAL**。
- 真实模型真机通过 = **17 = 15 f16 + 2 int8**；P4 **5 个合成非 CNN 单列**（不计入 17）；`tinyyolov3` = v1 非目标 local fail；23 模型注册表 device_pass 条目 22 = 17 + 5。**本轮不改任何验收口径/阈值/guard/模型注册表结论**。
- **P4 证据矩阵**（`tools/xmnpu_p4_evidence.py`）：声明 vs 重算计数一致性核验 **mismatches=0**（registry 23、real_f16 15、real_int8 2、real device_pass 17、synthetic_noncnn 5、non_goal_local_fail 1、total_device_pass 22；missing_files=0）；如实标记缺口 `strict_ulp_coverage`、`same_precision_device_ab`、`ort_gpu_baseline`、`xnnl_baseline`；历史 int8 fail/dry_run 快照标记 `historical_fail_superseded_by_bitwise_exact` 保留原样；**不宣告新 PASS**。测试 **8/8 PASS**。
- **严格 ULP 诊断**（`tools/xmnpu_ulp_report.py`）：现状**严格 ≤2 ULP 当前 Fail**（`strict_ulp_required=false`，门禁仍 atol/rtol；max_ulp 多数远超 2，如 mobilenetv2 15115、candy 20681、mosaic 22266），**atol 门禁 Pass**（15 f16 + 5 extended device PASS，fail_count=0）；根因为 f16 存储舍入逐层累积、conv bias device second-rounding（主机仿真最大 94–95 ULP，融合 bias 后 1 ULP）、累加顺序差异、near-zero ULP 放大（非单点 bug）；**Path A/C 口径决策仍待用户确认**（见 `notes/xmnpu-p4-ulp-fix.md` 头部），工具不改变该状态、**不宣告达标**。测试 **23/23 PASS**（1 条件 SKIP：仓库无 .npy/.npz，真实数据需先经 e2e/runner 落盘）。
- 主机回归：见 §4（全部 RC=0）。

## 4. 主机回归（TMPDIR=`.tmp_qwen_r94_r95/logs/`，fixtures 仅临时只读 symlink 后删除；全部 RC=0）

- py_compile（4 新文件）：PASS
- p4_evidence：8/8 PASS
- ulp_report：23/23 PASS（1 条件 SKIP）
- IR：36/36 PASS
- lowering：311/311 PASS
- passes：35/35 PASS
- e2e_registry：5/5 PASS
- e2e_model：29/29 PASS
- QA（`artifacts/xmnpu/qa/run_local_tests.py`）：26/26 PASS（34.6s，FAILS []）
- 环境差异说明：passes/lowering/e2e_model/QA 首跑因 worktree 缺 `models/prepared/mnist.onnx` 等夹具失败（`[E_MODEL_PARSE] model file not found`）；按任务指引用主仓临时只读 symlink 补齐（`models/prepared` 23 个 onnx、`models/golden/*.npz` 27 个、`tools/fsr4/tests/*.npz` 4 个）后重跑全绿；跑完已删除全部链接，工作树 clean。主仓 `artifacts/` 整体被 `.gitignore` 忽略，QA 日志写入不影响主仓 git 状态。

## 5. 计数（worktree 实测；main ff 后由 lead 校准磁盘口径）

- root：tools **298** py（顶层）；notes **385** md / **388** files（含本记录）。
- sdk（worktree 实测，本同步记录镜像后）：`git ls-files sdk/xmnpu` **829** files / **20,832,780** B；`find sdk/xmnpu -type f` **829** files / **20,832,780** B（worktree 内 sdk/xmnpu 无未跟踪产物，find==tracked）；`du -sb sdk/xmnpu` **20,873,232** B（含目录元数据）。
- 基线（main `08c47f2`，Round 93 校准提交后）：root tools 294 py；notes 382 md / 385 files；sdk tracked 822 files / 20,680,114 B。
- SDK 增量：tracked **+7**（本记录 `notes/xmnpu-p3-sdk-sync-20261228-r94.md`、`tools/xmnpu_p4_evidence.py`、`tools/test_xmnpu_p4_evidence.py`、`tools/xmnpu_ulp_report.py`、`tools/test_xmnpu_ulp_report.py`、`notes/xmnpu-p4-evidence-matrix.md`、`notes/xmnpu-p4-ulp-diag.md`）；镜像更新 4 文件（`notes/xmnpu-toolchain-status.md`、`notes/xmnpu-v1-acceptance.md`、`sdk/xmnpu/README.md`、`sdk/xmnpu/CHANGELOG.md`）。
- 同步范围：root `README.md`、`notes/xmnpu-toolchain-status.md`、`notes/xmnpu-v1-acceptance.md`、`notes/xmnpu-p3-sdk-sync-20261228-r94.md`、4 个新 tools/2 个新 notes；SDK `README.md`、`CHANGELOG.md` 与上述 notes/tools 镜像。
- **校准说明**：本记录写入并镜像后，sdk tracked bytes 以 `git add` 实测终值为准；若计数行字节数因本记录自身写入而变化，最后再校准一次（main ff 后由 lead 以主仓磁盘实测校准）。

## 6. 限制与未做

- 仅主机/离线；未触设备/adb/su/NPU/重启；不 push；不得写 device proven。
- 两工具均为只读诊断/复核，不改编译器/内核/runtime/ELF/plan/guard/preflight/阈值/验收口径/模型注册表结论；无新 ELF/kernel/runtime/plan ABI。
- 严格 ULP 达标口径（Path A/C）仍待用户确认，**不宣告达标**；P4 证据矩阵如实标记缺口，不宣告新 PASS。
- 主仓 ff 与磁盘计数校准在本记录之后由 lead 执行；最终 commit 以 main 实测计数为准。