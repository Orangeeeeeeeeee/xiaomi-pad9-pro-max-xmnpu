# P4 e2e 元数据快照：23 模型、22 device pass + 1 历史 local fail（Round 41）

> 2026-12-25 06:55（Asia/Shanghai）· lead · **仅 models/models.json 元数据与自包含测试/文档，不改编译器、
> lowering、passes、guard/preflight、内核或运行器；未触设备/ADB；未重跑模型或修改任何证据文件。**

## 1. 背景与范围

- 注册表（`models/models.json`、`tools/xmnpu_e2e_model.py`、`tools/test_xmnpu_e2e_registry.py`）已是
  **23 模型**，但顶层 `e2e_summary` 仍是 2026-12-22 的 **18 模型**历史快照：
  device_pass 15、`mobilenetv2_int8`/`shufflenetv2_int8` 为 `mode=local/status=fail`
  （compile pending）、5 个 P4 非 CNN 模型 e2e 为 null/缺失。
- 本轮按**现有证据原样**校准 e2e 元数据，不重新实验、不修改证据：
  - 15 个 v1 f16 目标：保留原有 `mode=device/status=pass` 数据与容差；
  - 2 个 int8 整模型：来自 `artifacts/xmnpu/int8_full/evidence_*_20261223_222*/result.json` 与 plan；
  - 5 个 P4 非 CNN：来自 `artifacts/xmnpu/p4_noncnn/summary.json` 与各 `device_result_*.json`；
  - `tinyyolov3`：仍是 v1 非目标，`mode=local/status=fail`（Loop/NMS 控制流诊断），保留。
- 历史口径保留：旧顶层 `e2e_summary` 原样存为 `e2e_summary_history_20261222`（model_count=18）；
  两 int8 模型旧 e2e 存为模型级 `e2e_history_20261222`。旧 P0 模型库字段、`m1_gate`、
  `p4_device_queue`、`phase1_status` 等历史字段不改。

## 2. 变更内容

### `models/models.json`

- 顶层 `e2e_summary`：`model_count=23`、`updated_at=2026-12-25T06:47:57+08:00`、
  `authority="final E2E truth..."`；
  `status_counts={device_pass:22, local_fail:1, blocked:0, pending:0}`；
  `device_pass_models` 为除 `tinyyolov3` 外的 22 个模型；
  `history_preserved=true`、`history_snapshot_key=e2e_summary_history_20261222`。
- int8（`mobilenetv2_int8` / `shufflenetv2_int8`）：
  `mode=device/status=pass/ok=true/precision=exact`、`v1_compiled=true`、`device_ran=true`、
  `device_pass=true`、`device_compare_match=true`、`device_max_abs=0.0`、`device_fail_count=0`、
  `device_attempts=1`、`device_retry=false`、`tolerance.basis=bitwise_exact`、
  `device_guard.ok=true/errors=0`、`health_boot_id_unchanged=true`，含
  `expected/device_output_sha256`、plan sha/bytes、evidence paths、elapsed 与 guard waived；
  旧 `e2e` 保存在 `e2e_history_20261222`。
- 5 个 P4 非 CNN（`mlp_tabular`/`attn_pool`/`wide_deep_rec`/`seq_tagging_mlp`/`embedding_lookup`）：
  `mode=device/status=pass/ok=true`、`suite=extended`、`precision=f16`、
  `tolerance={basis:atol_rtol, gate:atol_rtol, atol:0.02, rtol:0.02, declared:true,
  provisional:false, strict_ulp_required:false, quantized:false}`、
  plan sha/bytes/node 数、local/device max_abs/max_ulp、`report=models/reports/p4_noncnn_matrix.json`、
  `device_result=artifacts/xmnpu/p4_noncnn/<model>/device_result_*.json`、`evidence`；
  `authority=p4_noncnn_device_evidence`，明确非原 15/18 主矩阵成员。
- `e2e_summary.p1d_int8_whole_graph`、`p4_noncnn`（5/5 host+device、gate、evidence/device_results）等
  摘要字段补齐；`next_gate` 明确注明此快照**不表示 v1.0 各 gate 完成**（P1 通用/严格 ULP、P2 codegen/TMA、
  P3 runtime/memory/fusion/perf、P4 性能/严格正确性仍单独跟踪）；未把非 CNN 5 模型计入 15 f16 目标矩阵。

### `tools/test_xmnpu_e2e_registry.py`

新增 `test_e2e_summary_metadata_matches_registry`（第 4 个测试）：校验旧 18 模型快照保留、
新 model_count=23、22/1/0/0 状态、`device_pass_models` 与除 tinyyolov3 外 22 模型一致、
tinyyolov3 仍 fail；逐模型 e2e.status/ok 与 device_pass 一致；int8 exact/bitwise_exact/diff=0/
attempts=1/retry=false/guard/health/plan sha/bytes 与旧 history；非 CNN f16 atol=rtol=0.02、
strict_ulp_required=false、report/evidence/device_result 引用、plan sha/bytes、fail_count=0；
`p4_noncnn` 5/5 与 `p1d_int8_whole_graph` 存在；`next_gate` 不宣称 v1 gate 完成。运行 `--list-models` 仍 23 条。

## 3. 验证

- 自包含测试：`tools/test_xmnpu_e2e_registry.py` **4/4 passed**；`models.json` JSON 合法，
  `--list-models` 输出 23 条、顺序与注册表一致。
- 主机全量回归（`/tmp/round41_regress.log`，2026-12-25 06:51–06:53，EXIT=0）：
  IR 35/35（5.90 s）、lowering 248/248、passes 29/29（25.80 s）、compile 32/32、
  guard 209/209（ran=209 failures=0 errors=0 skipped=0，7.803 s）、
  preflight 65/65（2.984 s）、robustness 40/40（`--no-write`）、QA 26/26（35.4 s）。
  未写脏 `models/reports/p4_robustness.json`。
- 独立只读复核：free-beam `p4-e2e-snapshot-review` **PASS**（报告 `/tmp/free_eval/beam_r41/review.md`）：
  registry 4/4、`--list-models` 23 条；独立审计 `/tmp/free_eval/beam_r41/audit.py` 0 errors；
  int8 plan sha/bytes 与 evidence result.json/plan 一致；non-CNN plan sha/bytes/nodes/local max_abs
  与 summary.json 一致、device_result ok=true；所有引用存在；15 f16 目标 pass/f16/device_pass；
  tinyyolov3 local_fail；未修改仓库/证据。未使用 iceman。
- 复核后仅补充 `next_gate` 的谨慎措辞（明确不宣称 v1.0 各 gate 完成）及非 CNN tolerance 的
  `declared/provisional/strict_ulp_required/quantized` 兼容字段，并加对应断言；这些均为说明/元数据
  一致性字段，不改变任何证据、状态或数值；重跑 registry 仍 4/4 PASS。
- 未触设备/ADB；无新 ELF/plan；无编译/内核语义变化；无 guard/preflight 规则或 waiver 变更。

## 4. 限制与残余风险

- `artifacts/xmnpu/int8_full/evidence_*` 与多数 `artifacts/xmnpu/p4_noncnn/*` 证据文件未纳入 git；
  e2e 元数据引用的是工作区 artifacts 路径（`models/reports/p4_noncnn_matrix.json` 已跟踪）。干净 clone
  仅有元数据，不能独立重放这些 device 证据；证据完整性依赖当前工作区/归档。
- P4 非 CNN 的 `device_result_*.json` 不直接包含 compare max_abs/fail_count；`models.json` 中的
  device_max_abs 与 summary/设备日志一致，但只能经 summary.json 间接确认；strict ≤2 ULP 不声称。
- e2e `device_pass=22` 含 15 f16 目标 + 2 int8 + 5 非 CNN extended，不是对 v1.0 全部 gate 的完成声明
  （v1 f16 目标仍 15/15；P2/P3/P4 性能、严格 ULP、通用性等仍由验收/路线图跟踪）；tinyyolov3 为 v1 非目标。
- 新测试只覆盖元数据不变量与引用存在性，不深查所有证据数值（深查由本轮 free-beam 审计完成）。
- 本轮没有重新执行任何模型或设备测试。

## 5. 复现

```bash
cd "/vol1/1000/DeepSeek 工作区/小米Pad项目"
tools/mlvenv/bin/python tools/test_xmnpu_e2e_registry.py
tools/mlvenv/bin/python tools/test_xmnpu_e2e_model.py --list-models | head
tools/mlvenv/bin/python -m json.tool models/models.json >/dev/null
```

## 6. 变更文件

- `models/models.json`
- `tools/test_xmnpu_e2e_registry.py`
- `notes/xmnpu-p4-e2e-snapshot.md`（本文）
- `notes/xmnpu-p4-sdk-sync-20261225-e2e-snapshot.md`（同步记录）
- `notes/xmnpu-toolchain-status.md`（§95）、`notes/xmnpu-v1-acceptance.md`、`README.md`
- SDK 同步（`sdk/xmnpu/`）由同步记录列出
