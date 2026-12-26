# Round 92 证据/验收计数口径收尾记录（2026-12-26，flash-device-audit）

> 日期：2026-12-26 08:20–08:40（Asia/Shanghai）· 分支 `flash/integrate-r92` · worktree
> `/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/flash_integration_r92` · 基线 main `b1a913c`（Round91 校准提交）
> · TMPDIR `.tmp_flash_r92` · **仅主机/离线**；未触设备/adb/su/NPU；不 push。

## 1. 背景（审计发现）

- 设备门槛审计（2026-12-26 08:15–08:21，`.tmp_device_audit/device_gate_audit_20261226.md`）确认：23 模型注册表
  device_pass 22（15 f16 + 2 int8 + 5 synthetic），`tinyyolov3` local fail；真实模型真机 = 17；但文档口径不一：
  - `notes/xmnpu-v1-acceptance.md` §1.1 仍写“模型库注册 18 个”“int8 `mode=dry_run status=fail`”，§1.2 写“int8
    整模型尚未编译/真机”，§1.4 写“int8 仅 v480”“robustness 23/23”，§2 M4 写“15/15、int8 未编译/真机、SDK 为
    2026-12-18 快照、CI 配置未见”；
  - `README.md` 行 21 写“18 模型库 15 个 device PASS，2 个 int8 与 tinyyolov3 另列；15/18 报告”，行 131 写 5 个
    synthetic “仅入 host compile/interpret 元数据”；
  - `notes/xmnpu-p4-final.md` 写“15/18 模型设备 PASS”、int8 compile/device pending；
  - `models/README.md` §8 写 int8 pending、`report_counts` = 18 + 4 = 22（实测 `models/reports/index.json`：
    models 23 + bench_reports 4 = 27）；
  - `models/models.json` 缺显式计数汇总字段；`non_v1_diagnostic_models` 把 2 个已真机 int8 与 `tinyyolov3`
    并列为“diagnostic only”，易误读为不计入真机。
- `e2e_summary` 为最终真相；本轮**不改写**任何设备证据/结果/plan_sha，只统一计数与验收口径，并保留历史快照。

## 2. 本轮改动

- `models/models.json`：
  - 新增顶层 `device_pass_counts`：`as_of=2026-12-26`、`registry_model_count=23`、`total_device_pass=22`、
    `real_model_device_pass=17`、`real_f16_v1_targets=15`、`real_int8_whole_graph=2`、
    `synthetic_noncnn_separate_gate=5`、`non_goal_local_fail=1` + 中文 note；
  - `e2e_summary` 新增 `real_model_device_pass`（count 17 = 15 + 2）、`synthetic_noncnn_device_pass`（count 5）、
    `clarified_at=2026-12-26T08:25:00+08:00`；
  - 更新 `non_v1_diagnostic_note`（int8 计入 17；synthetic 不计入 17；total 22 = 17 + 5）、`e2e_summary.note`、
    `report_consistency.non_v1_report_note`（`m1_*_int8.json` 仅历史快照，不得当 e2e 真相）；
  - **未改**任何模型 `e2e` 字段、`e2e_summary.updated_at`（保持 2026-12-25）、`device_pass_models`、
    `status_counts`、`status_breakdown`、plan_sha256、证据 sha、历史报告文件（`m1_*_int8.json` 原样保留）。
- `tools/test_xmnpu_e2e_registry.py`：`test_e2e_summary_metadata_matches_registry` 增加计数断言（`device_pass_counts`
  7 字段、real=15+2、`status_breakdown` 4 项、real/synthetic 与顶层一致、`clarified_at`、三处 note 关键文字）；
  测试总数仍 5；SDK 镜像同步。
- 文档：
  - `notes/xmnpu-v1-acceptance.md`：顶部 Round 92 注 + 更新时间/口径范围；§0（2026-12-26 校准、行1真实 17、
    行4 registry 5/5 + IR 36/36、计数口径段、Gate 状态）；§1.1（23 注册表、真实 17 = 15 f16 + 2 int8、5 synthetic
    单列）；§1.2 int8 整模型段；§1.4 robustness 40/40 与 int8 状态；§2 M4 项1/项4 行与结论；
  - `notes/xmnpu-p4-final.md`：顶部 Round 92 校准注（正文历史快照保留）；
  - `models/README.md`：顶部校准注、§8 最终状态与 index 计数；
  - `README.md`：行 21 成果、新 Round 92 近期更新节、行 128–131 验收现状；
  - `notes/xmnpu-toolchain-status.md`：§146（本文件）；
  - SDK：`sdk/xmnpu/README.md`、`sdk/xmnpu/CHANGELOG.md` 加 Round 92 节；镜像 `notes/xmnpu-v1-acceptance.md`、
    `notes/xmnpu-p4-final.md`、`notes/xmnpu-toolchain-status.md`、`tools/test_xmnpu_e2e_registry.py`、本记录。
- 未改：`notes/xmnpu-general-compiler-roadmap.md`、e2e 报告/结果、plan、ELF、设备证据、`artifacts/`、其他
  worktree；未 push。

## 3. 证据与验收状态（当前口径）

| 项 | 状态 | 依据 |
|---|---|---|
| 真实模型真机通过 | **17 = 15 f16 + 2 int8** | 15 个 `models/reports/m1_*.json`（`mode=device`、`fail_count=0`）；int8 `models/reports/e2e_evidence_20261223/int8_{mobilenetv2,shufflenetv2}_result.json`（diff=0/max_abs=0；plan 113,337,583 / 47,400,113 B） |
| 合成非 CNN（单列，不计入 17） | **5/5** | `models/reports/p4_noncnn_matrix.json` + `e2e_evidence_20261223/p4_noncnn_*`（f16 atol=rtol=0.02；`wide_deep_rec`/`seq_tagging_mlp` max_ulp 119/16 仅诊断） |
| v1 非目标 | `tinyyolov3` local fail | 无 plan；`E_UNSUPPORTED_OP`/`E_ATTR_VALUE` 清晰诊断 |
| 注册表 | 23 = 15 + 2 + 5 + 1；device_pass 22 | `models/models.json` `device_pass_counts`/`e2e_summary` |
| Gate M1 | **PASS**（5/5 f16） | mnist、mobilenetv2、resnet18_v2、squeezenet11、super_resolution |
| 验收 1 | **PASS** | 真实 17 真机（15 f16 + 2 int8） |
| 验收 2 / 3 / 4 | **PARTIAL** | 见 acceptance §0（严格 ULP、同精度设备 A/B、通用算子缺口） |
| Gate M4 | 项1 **PASS**；项2/3/4 **PARTIAL** | 见 acceptance §0/§2 |
| 保留的历史不一致 | `m1_mobilenetv2_int8.json`、`m1_shufflenetv2_int8.json` 仍 `dry_run`/`fail`（`E_INT8_COMPILE_NOTIMPL`） | 有意保留、不改写；`e2e_summary.report_consistency` 已注明；当前真相以 tracked `e2e_evidence_20261223` 为准 |

## 4. 主机回归（2026-12-26 08:27–08:29；TMPDIR=`.tmp_flash_r92`；全部 RC=0）

- py_compile `tools/test_xmnpu_e2e_registry.py`；registry **5/5**；IR **36/36**；e2e **29/29**；lowering **311/311**；
  robustness **40/40**；QA **26/26**（38.8s）。
- 夹具：仅临时只读 symlink `models/prepared`、`models/onnx`、`models/golden/*`、`tools/fsr4/tests/*`、
  `tools/npu/out/*` 指向主仓未跟踪资产；跑后全部删除。`robustness` 运行曾改写
  `models/reports/p4_robustness.json`，已 `git checkout --` 还原（不进提交）。
- 日志：`.tmp_flash_r92/logs/{summary.txt,*.log}`、`run_all.sh`（临时，不提交）。

## 5. 计数（main ff 后实测）

- root：tools **293** py（未变）；notes **380** md / **383** files（+1 md：本记录）。
- sdk：tools **293** py；notes **380** md / **383** files；`git ls-files sdk/xmnpu` **819 files / 20,613,237 B**；`find sdk/xmnpu -type f` **1,551 files / 299,026,600 B**；`du -sb sdk/xmnpu` **299,091,678 B**。
- 基线（main `b1a913c`，Round91）：root tools 293 py；notes 379 md/382 files；sdk tracked 818 files/20,594,079 B；
  find 1,550 files/299,007,442 B；du 299,072,454 B。
- SDK 增量：tracked +1（本记录 `notes/xmnpu-p3-sdk-sync-20261226-r92.md`）；镜像更新 5 文件（notes:
  xmnpu-v1-acceptance/toolchain-status/p4-final；tools: test_xmnpu_e2e_registry；README/CHANGELOG）。
- 同步范围：root `README.md`、`models/models.json`、`models/README.md`、`notes/xmnpu-v1-acceptance.md`、
  `notes/xmnpu-p4-final.md`、`notes/xmnpu-toolchain-status.md`、`notes/xmnpu-p3-sdk-sync-20261226-r92.md`、
  `tools/test_xmnpu_e2e_registry.py`；SDK `README.md`、`CHANGELOG.md` 与上述 notes/tools 镜像。

## 6. 限制与未做

- 仅主机/离线；未触设备/adb/su/NPU/重启；不 push；**不得写 device proven**（本轮无新真机证据）。
- 未改 e2e 设备证据/结果/plan_sha/模型实测结果；`m1_*_int8.json` 历史 dry_run/fail 快照保留原样。
- 未改编译器/内核/runtime/ELF/plan/QA 行为；`models.json` 之外无模型数据变更。
- 未改其他 worktree/分支；夹具 symlink 已删除；工作树 clean（`.tmp_flash_r92` 未跟踪目录除外）。
- 验收 2/3/4 与 Gate M4 项2/3/4 的 PARTIAL 未闭项仍见 `notes/xmnpu-v1-acceptance.md` §0/§3；本轮仅口径收尾，
  未新做性能/严格 ULP/健壮性实验。
