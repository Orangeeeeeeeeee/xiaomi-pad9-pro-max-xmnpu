# P4 e2e 证据入库与引用一致性（Round 42）

> 2026-12-25 07:05（Asia/Shanghai）· lead · 仅证据拷贝/元数据/测试/文档；未触设备/ADB、未新跑模型、未改编译器或 lowering。

## 1. 范围与结论

Round 41 的 e2e 元数据快照把 int8 两模型与 5 个非 CNN 模型的 `report`/`evidence`/`device_result`
指向 `artifacts/xmnpu/`。这些 artifacts 大多未纳入 git，干净 clone 中 e2e 引用会悬空。
本轮把 13 个小 JSON 证据文件复制到跟踪目录 `models/reports/e2e_evidence_20261223/`（总计 **258919 B**），
把 `models/models.json` 中对应引用改为 tracked 副本并记录来源路径与 SHA-256；
新增自包含测试第 5 项检查引用、副本哈希与关键结果字段。**大 plan.xkg、设备日志与 kernel ELF 仍留在
artifacts，不进入 git**；本轮不改变任何模型判定、数值或设备证据内容。

## 2. 入库证据文件

源文件位于 `artifacts/xmnpu/int8_full/` 与 `artifacts/xmnpu/p4_noncnn/`；副本逐字节一致
（free-beam 复核比对 13/13 SHA-256 一致）。

| 副本（`models/reports/e2e_evidence_20261223/`） | 字节 | SHA-256 |
|---|---:|---|
| `int8_mobilenetv2_result.json` | 35404 | `cf859acc3253a48b15c1c1e4491996b56d6c1812af6798fd23d2de55d68bf1b9` |
| `int8_shufflenetv2_result.json` | 18627 | `f13c9da440808dbc85b9608e63d7aee08a1e27e9e2fe90e1e35ba271cc090761` |
| `p4_noncnn_summary.json` | 10383 | `bbb1c134426d3e98a7a1ee7c449d420b756b7d52149a7559e0427dfbabae21ff` |
| `p4_noncnn_mlp_tabular_evidence.json` | 24627 | `1d592b809b654c3261739eac202dc786fd6f15a6778d84e06a1ee37b614eb91e` |
| `p4_noncnn_attn_pool_evidence.json` | 23143 | `a456c5ebae54efe08fbee8ac08462ab3fbe10ab288456cdfa3d531ff52161dec` |
| `p4_noncnn_wide_deep_rec_evidence.json` | 14537 | `19cf465af52f1f329a3cb4452152544e7930e088fec0d442b1809e624a6d8881` |
| `p4_noncnn_seq_tagging_mlp_evidence.json` | 14160 | `ff8be04a4d512628b4882dabdfa335c7a01497be506f52281dcf18eabf165cdc` |
| `p4_noncnn_embedding_lookup_evidence.json` | 12484 | `041e9701d3929e7e3da56c0747af02cbba30d8863f22a3970b2133569cba9995` |
| `p4_noncnn_mlp_tabular_device_result.json` | 24292 | `baffca8409cb43fb5aa578928c7fec3c766d1fef4d3c9b8b7e351901db182659` |
| `p4_noncnn_attn_pool_device_result.json` | 23400 | `236815e8a34221dd57ca3b2636e60ec88ccc09ec21b005f4abf6e50aa377ca95` |
| `p4_noncnn_wide_deep_rec_device_result.json` | 19806 | `b7dbd0e7998c8a8055626202eb7d0d931de4faf3486c2d0f1255a5ddf92709f8` |
| `p4_noncnn_seq_tagging_mlp_device_result.json` | 19465 | `f6309b00bf5863cdd6479ccf12b89dca636e5f2089e69a30e50af703bf6e62f7` |
| `p4_noncnn_embedding_lookup_device_result.json` | 18591 | `5105feae11ca20f24a9283a9ad85ce5b94712015d44b978886878d110d043693` |

- int8 源：`artifacts/xmnpu/int8_full/evidence_mobile_int8_20261223_222342/result.json`、
  `.../evidence_shuffle_int8_20261223_222102/result.json`（两模型 `compare.match=true`、`max_abs=0`、
  `attempts=1`、`retry=false`；plan/输出/expected/run/guard cache 等字段原样保留）。
- 非 CNN 源：`artifacts/xmnpu/p4_noncnn/summary.json`、各模型目录的 `evidence.json` 与
  `device_result_20261223T184449/184526/184537/184545/184553.json`；`wide_deep_rec` 选用 18:44:49 成功结果
  （同目录保留过历史失败/短结果，本轮未入库）。
- 证据只读：未修改源文件或副本内容；`models/models.json` 里保留 `*_source` 指回 artifacts。

## 3. models.json 变更

- int8 两模型：`e2e.report` = tracked result；新增 `e2e.report_source`、`e2e.report_sha256`；
  `summary.p1d_int8_whole_graph.evidence[*]` 的 `evidence_result` 改 tracked 并加
  `evidence_result_source`/`evidence_result_sha256`；`evidence_plan` 仍指 artifacts 大 plan。
- 非 CNN 5 模型：`e2e.report` 仍为 `models/reports/p4_noncnn_matrix.json`；`e2e.evidence` 与
  `e2e.device_result` 改 tracked 并加 `*_source`、`*_sha256`；`summary.p4_noncnn.evidence` 与
  `summary.p4_noncnn.device_results` 改 tracked，并加 `evidence_source`、`device_results_source` 与
  SHA 映射。
- 顶层新增 `e2e_summary.evidence_tracking = {"tracked_at": "...", "dir": "models/reports/e2e_evidence_20261223", "note": ...}`；
  `e2e_summary.updated_at` 更新为 `2026-12-25T07:04:59+08:00`；
  `report_consistency.non_v1_report_note` 说明 report/evidence/device_result 已入 tracked JSON 副本。
- 23 模型数量、状态划分（22 device pass / 1 历史 local fail）、int8 exact、非 CNN separate gate 判定与
  旧 18 模型快照均未改变；`models.json` 为 313204 B（diff +77/-28）。

## 4. 测试变更

`tools/test_xmnpu_e2e_registry.py` 新增 `test_e2e_evidence_files_are_tracked_and_consistent`（第 5 项）：

- 断言 `e2e_summary.evidence_tracking.dir == "models/reports/e2e_evidence_20261223"`；
- int8：report 存在、SHA 一致、result `ok`、`plan_sha256` 与 plan 字段一致、`compare.match=true`、
  `max_abs=0`、`attempts=1`、`retry=false`、`report_source` 指向 artifacts 原路径；summary 的
  `evidence_result`/hash 与 report 同路径；
- 非 CNN：summary 的 evidence/device_results 存在且哈希一致、来源字段指向 artifacts；每模型 evidence
  含 `model.id`；device_result `ok && ran`、`model`、plan SHA 与 summary 一致、`run.compare.pass` 且
  `fail_count==0`；`device_results` 哈希映射完整；
- 所有模型 `e2e.report` / `e2e.evidence` / `e2e.device_result` 必须以 `models/reports/` 开头且文件存在；
- 模块 docstring 补充“证据入库 + 测试”说明。

## 5. 验证与复核

- 自包含：`tools/test_xmnpu_e2e_registry.py` **5/5 PASS**；`--list-models` 仍 23 条且顺序不变。
- 主机全量回归 `/tmp/round42_regress.log`（07:06–07:08，EXIT=0）：IR 35/35（5.92 s）、lowering 248/248、
  passes 29/29（26.66 s）、compile 32/32、guard 209/209、preflight 65/65（2.968 s）、robustness 40/40
  （`--no-write`）、QA 26/26（35.0 s）、registry 5/5。
- free-beam 只读复核（`p4-e2e-evidence-review`，报告 `/tmp/free_eval/beam_r42/review.md`）**PASS**：
  13 副本与源 SHA-256 逐字节一致；用 `git archive` + overlay + 13 文件构建干净镜像跑 registry **5/5**；
  models.json 审计 0 errors；复核时点唯一阻塞是 13 个证据 JSON 尚未 `git add`，本轮本地提交后解除
  （提交后用 §7 的 `git ls-files` 复验）。
- 未触设备/ADB、未运行设备 smoke、未新生成 ELF/plan；未使用 iceman（按用户口径）。

## 6. 限制与残余风险

- 大 `plan.xkg`/设备原始日志/kernel ELF 仍只保留在 `artifacts/xmnpu/`；e2e 的 `evidence_plan`、
  `evidence_dir` 等大资产字段仍可能随 artifacts 变化而未由第 5 项测试保护。
- 第 5 项测试未保护所有 artifacts 路径字段（例如 `e2e.evidence_plan`、`evidence_dir`、部分
  `report_source`），仅保证 tracked report/evidence/device_result 的可用性与内部一致性。
- 证据为历史设备运行结果的副本，本轮没有新的设备验证；`device_pass=22` 仍是混合口径（15 目标 f16 +
  2 int8 + 5 extended 非 CNN），不宣称 v1.0 全部 gate 完成。
- `models/models.json` 与 `models/reports/` 不进入 `sdk/xmnpu/`；SDK 只同步测试、notes 与 README/CHANGELOG。

## 7. 复现

```bash
cd "/vol1/1000/DeepSeek 工作区/小米Pad项目"
tools/mlvenv/bin/python tools/test_xmnpu_e2e_registry.py          # 5/5
tools/mlvenv/bin/python tools/test_xmnpu_e2e_registry.py --list-models
git ls-files models/reports/e2e_evidence_20261223 | wc -l         # 13
# 源/副本一致性（逐个 sha256sum 比较；源路径见 models.json 的 *_source）
```

提交后复验：本轮本地提交包含上述 13 个文件；`git ls-files models/reports/e2e_evidence_20261223 | wc -l`
应为 13，具体提交号见本地 `git log`。
