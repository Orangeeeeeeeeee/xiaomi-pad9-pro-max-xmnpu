# P4 真机 15 模型门禁队列复跑证据整理（2026-12-26）

> 更新时间：2026-12-28（local-qwen4-dev-evidence，task Q7）。
> **性质声明：本记录只整理既有 2026-12-26 设备队列复跑证据，不是新设备实验。**
> 本任务未触设备/adb/su/NPU，未重跑队列，未覆盖或修改任何历史证据；证据源全程只读。

## 0. 目的与边界

- 目的：把 2026-12-26 用既有文档化脚本 `tools/xmnpu_p4_queue.py --device` 对 15 个 f16 模型
  做的真机门禁队列复跑证据，整理为可追溯的 notes 记录，并逐项核对与 12-22 冻结注册表、
  12-22 旧队列的一致性。
- 边界：仅整理既有证据；不重跑、不覆盖历史证据、不做 int8/非 CNN/新 host lowering；
  不宣称超过证据的 device proven。
- 工作树：`/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/qwen_device_evidence`（分支 `qwen/device-evidence`，基线 main `c626990`）。

## 1. 证据来源（绝对路径 / sha256 / 字节）

证据源目录（只读，未修改/删除/移动）：`/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/.tmp_device_queue/`

| 文件 | sha256 | 字节 |
|---|---|---|
| `reports/p4_device_20261226_083140.json` | `298f4b6980cb61d112eb3e5071000eaafc0f44f982aa9bb76e519082d1a15390` | 256186 |
| `reports/p4_device_bench_20261226_083140.json` | `8d11dc0c3c9b59b58ca76448fea90b2274fb60444631c9819c7f9f6f5b3dda13` | 115167 |
| `run/results.json` | `31cf9ebc607e1535d00cf8b59c344585fc9f0faf725d55c3b20514bf0d681ae3` | 256316 |
| `device_queue_rerun_report_20261226.md` | `e8755cb87a766b56fffd5a54fe60b31c75f3b6a7b344643667e07c5c106ea041` | 4569 |
| `pre_health_20261226.log` | `274ed3db10ed9f793560f277c387aeaa3cfba5bb76c89dd2a3dcfeb0394100b5` | 603 |
| `post_health_20261226.log` | `b7ddc14edd031cbc88a2c535edb4221fbbca5b769c587324646ca78f3af82405` | 500 |
| `queue_run_20261226.log` | `3ce77bb6940e3f6000defdae646240eb7fb3c49e30c85e64c06d877e8161f601` | 1721 |
| `preflight_summary.json` | `332fefcb7a95877286643fd6b11afc31d2e511212ff83c3b43696e4fc023dab3` | 4299 |
| `plan_dryrun_20261226.json`（= `dryrun_stdout.json`，同哈希） | `caaaf019bd89cdd69dfeeaa29e01fd43927736ac29e18658e7766519e067f72a` | 44034 |

- `run/logs/` 共 **30 个日志**（15 模型 × `*.preflight.log` / `*.device.log`），计数核对一致。
- 比对基准（仓库内，只读）：
  - 冻结注册表 `tools/xmnpu_p4_queue.py` 的 `PLAN_REGISTRY`（`tools/xmnpu_p4_queue.py:79`）：
    sha256 `8549545c9eb01c89b342a77057ce6e1320de45686a0b9cce80c4b884e336c418`，76202 B，15 模型。
  - 旧队列设备报告 `models/reports/p4_device_20261222_100852.json`：
    sha256 `685ff6e8635aaf71e56e064c0f2346eb65b767b588f5ce3a4cd68d91863ae582`，258726 B。
  - 旧队列 bench `models/reports/p4_device_bench_20261222_100852.json`：
    sha256 `e6b6ef6a0d9bee282d284fe794f3b0156ed30c9889aa51ec3b877afe8e7135e2`，113046 B。
  - 旧队列笔记 `notes/xmnpu-p4-device-queue.md`：sha256 `f5dc1cec853ea540f343fdd8304c51a3d7af7e85fd66d65e6481cde41fc71353`。

## 2. 方法

- 队列命令（据 `device_queue_rerun_report_20261226.md`，在主仓执行）：
  ```bash
  cd "/vol1/1000/DeepSeek 工作区/小米Pad项目"
  PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0 tools/mlvenv/bin/python -u tools/xmnpu_p4_queue.py \
    --device --timeout 150 \
    --out-dir "/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/.tmp_device_queue/run" \
    --device-report-dir "/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/.tmp_device_queue/reports"
  ```
- 设备窗口 **08:31:40–08:42:11（约 10.5 分钟，< 25 分钟预算）**，单一窗口（`run/results.json`
  `started_at=2026-12-26T00:31:40Z` / `finished_at=2026-12-26T00:42:11Z`，UTC）。
- 每模型流程：fresh local-only preflight → plan sha/bytes/tile_backend 断言 → 单次设备命令
  （E2E 内 `.devlock` flock + 远端 timeout 150）；失败即停不重试。未用 `--snapshot-file`
  （旧快照对应旧 HEAD），以「fresh 编译 sha == 冻结注册表 sha」替代完整性保证。
- **本次重新编译的 HEAD/commit：证据未记录。** `run/results.json` 与设备报告 JSON 均无
  git/commit/head 字段（已检索确认）。仅 `device_queue_rerun_report_20261226.md` 文字记录：
  开始 main @ `b1a913c`（Round91）、结束 main @ `08c47f2`（Round93，lead 并行推进）；
  队列基于当时 main HEAD fresh 重编译（非 frozen snapshot replay）。具体编译 commit 哈希无法从证据确定。
- 只读校验脚本：`tools/check_device_queue_evidence.py`（本任务新增，自包含、只读、仅标准库）。
  复现命令：
  ```bash
  cd "/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/qwen_device_evidence"
  tools/mlvenv/bin/python tools/check_device_queue_evidence.py
  ```
  退出码 0 = 全部核对项通过；脚本不写文件、不触 adb。

## 3. 结果表（15 模型，全部 pass / fail_count=0 / guard 全 OK）

容差：f16 gate atol=rtol=0.02 vs ORT golden；ULP 仅诊断口径。
`sha==reg` = 设备报告 `device.plan_sha256`/`plan_bytes`/`tile_backend` 与冻结注册表一致。

| id | tile | exit | sha==reg | max_abs | max_ulp_nz | fail | compile_ms | graph_core_ms | all_steps_s | device_s |
|---|---|---|---|---|---|---|---|---|---|---|
| mnist | off | pass | yes | 0.00485265 | 10 | 0 | 46.87 | 8.311 | 0.709 | 2.161 |
| super_resolution | off | pass | yes | 0.00193548 | 942 | 0 | 233.91 | 950.944 | 7.756 | 11.628 |
| mobilenetv2 | off | pass | yes | 0.04036999 | 15115 | 0 | 1128.52 | 1824.755 | 19.353 | 26.490 |
| squeezenet11 | off | pass | yes | 0.01914954 | 61 | 0 | 259.80 | 324.159 | 4.753 | 8.018 |
| resnet18_v2 | off | pass | yes | 0.01482773 | 458 | 0 | 1646.08 | 461.270 | 7.380 | 12.762 |
| densenet121 | tileir | pass | yes | 0.02354527 | 1372 | 0 | 2050.43 | 1339.123 | 26.317 | 35.593 |
| emotion_ferplus | off | pass | yes | 0.00165303 | 46 | 0 | 1157.22 | 118.333 | 3.646 | 7.229 |
| tinyyolov2 | off | pass | yes | 0.01515007 | 12367 | 0 | 2309.27 | 2874.183 | 104.559 | 115.543 |
| googlenet | tileir | pass | yes | 0.00049862 | 6 | 0 | 1092.25 | 940.678 | 15.307 | 21.964 |
| inceptionv1 | off | pass | yes | 0.00021957 | 5 | 0 | 1086.19 | 879.798 | 14.295 | 21.251 |
| ultraface_rfb320 | off | pass | yes | 0.00088966 | 145 | 0 | 215.55 | 288.539 | 6.137 | 9.327 |
| candy | off | pass | yes | 0.56568146 | 20744 | 0 | 905.95 | 5043.728 | 37.288 | 48.050 |
| mosaic | off | pass | yes | 1.04399872 | 21517 | 0 | 843.08 | 5043.882 | 38.476 | 48.865 |
| shufflenetv2 | off | pass | yes | 0.03539896 | 921 | 0 | 519.97 | 963.133 | 8.056 | 12.700 |
| efficientnet_lite4 | off | pass | yes | 0.00044332 | 17 | 0 | 5055.45 | 9007.759 | 77.979 | 104.834 |

字段来源：`exit`/`sha==reg`/`max_abs`/`max_ulp_nz`/`fail` 取自 `reports/p4_device_20261226_083140.json`
各 step 的 `status`、`device.plan_sha256` vs 注册表、`device.device_compare.{max_abs,max_ulp_nonzero,fail_count}`；
`compile_ms` 取自 bench `models[].performance.compile_ms`；`graph_core_ms` 取自
`models[].device_timing.graph_core_ms`；`all_steps_s` 取自 `device_timing.all_steps_elapsed_s`；
`device_s` 取自设备报告 step `host_device.elapsed_s`。

## 4. 一致性核对结论

- **通过数：15/15 PASS，队列 exit 0**（`queue_run_20261226.log` 末行 `QUEUE_EXIT=0`；
  设备报告 `status=pass`、`ok=true`、`executed=true`）。
- **plan sha256/字节/tile_backend 与冻结注册表：15/15 一致**（sha 匹配 15/15、bytes 匹配 15/15、
  tile 匹配 15/15）。即当前 HEAD 编译产物与 12-22 冻结 plan 逐字节相同（确定性编译；
  P1/P2/P3 主机改动未影响这 15 模型）。不一致数 0，总数 15。
- **device_compare max_abs/max_ulp_nonzero/fail_count 与 12-22 旧队列：15/15 逐项一致（0 差异）。**
- **bench 汇总**：`plan_bytes` sum 88,092,436、`plan_node_count` sum 147,889 与旧值完全一致；
  `compile_ms` sum 18,550.54 vs 旧 17,549.08（**+5.71%**）、`graph_core_ms` sum 30,068.60 vs 旧
  28,720.18（**+4.70%**）、`all_steps_elapsed_s` sum 372.01 vs 旧 367.39（**+1.26%**）。
  幅度小、方向一致，属正常波动，无退化（与 `device_queue_rerun_report_20261226.md` §与旧证据一致性 相符）。

## 5. 设备健康与纪律

- **before（08:31:25，`pre_health_20261226.log`）**：在线；root `uid=0`、`context=u:r:ksu:s0`；
  boot_id `26dedf3e-08ea-45fa-84f7-a615a0c1101a`；uptime 708060s；MemAvailable 6901648 kB（≈6.9GB）；
  `/data/local/tmp/fsr4_npu/.devlock` 存在（LOCK_FREE）；`rc=0`。
- **after（19:03:04，`post_health_20261226.log`）**：在线；root 正常 `uid=0`；
  **boot_id 不变** `26dedf3e-08ea-45fa-84f7-a615a0c1101a`（**未重启**）；uptime 745960s；`rc=0`。
- **队列内 health：47 条记录全部 `ok=true`、全部 `root_uid_0=true`，boot_id 集合唯一**
  （`reports/p4_device_20261226_083140.json` `health`，47 条）。
- **锁/超时/单窗口纪律**：E2E 内 `.devlock` flock 串行持锁；远端 timeout 150s；单一设备窗口
  08:31:40–08:42:11（约 10.5 分钟，< 25 分钟预算）；失败即停不重试。
- **红线遵守**：只写 `/data/local/tmp/fsr4_npu` 与主机 scratch；无 remount/系统分区改动；
  无新 ELF；未刷机等。

## 6. 覆盖边界与已知口径问题（如实记录）

- **本队列仅复验 15 个 f16 真机模型**（5 M1 + 10 extended）。
- **int8 2 模型不在本队列**（`mobilenetv2_int8`、`shufflenetv2_int8`）。已知口径冲突（未修，范围外）：
  - 主报告 `models/reports/m1_mobilenetv2_int8.json` / `m1_shufflenetv2_int8.json`：
    `mode=dry_run`、`status=fail`、`precision=f32`、`ok=false`。
  - 而 `models/models.json` 的 `e2e`（`e2e_summary.updated_at=2026-12-25T07:04:59+08:00`）将两者标为
    `status=pass`、`mode=device`，引用 `models/reports/e2e_evidence_20261223/int8_*_result.json`
    （`ok=true`）与 `artifacts/xmnpu/int8_full/evidence_*` 证据。
  - 该冲突在 `device_queue_rerun_report_20261226.md` 风险项 3 已注明「仍未修（范围外）」。
    本记录如实并存两处口径，不裁决、不补造。
- **5 个 synthetic 非 CNN 模型不在本队列**（单列）：`attn_pool`、`embedding_lookup`、`mlp_tabular`、
  `seq_tagging_mlp`、`wide_deep_rec`；其证据在 `models/reports/e2e_evidence_20261223/`
  （`p4_noncnn_*` 与 `p4_noncnn_summary.json`，`generated_at=2026-12-23T18:39:03Z`）。
- **未做新 host lowering**；本队列不覆盖 int8/非 CNN/新 lowering。

## 7. 限制与不可宣称事项

1. **本记录只整理既有 12-26 证据，不是新设备实验**；未重跑队列、未覆盖历史证据。
2. **不得写超过证据的 device proven**：证据仅支持「15 个 f16 模型在 2026-12-26 单次设备窗口
   fresh 编译 + 真机运行 pass，plan 与 12-22 冻结注册表逐字节一致」；不支持任何更强的泛化宣称。
3. **未做快照门禁**（旧快照对应旧 HEAD）；以 fresh 编译 sha 比对替代，15/15 一致。
   若需严格快照，须对当前 HEAD 重建快照。
4. **新报告未入库 `models/reports/`**（任务约束）；M4 若需入库证据需 lead 批准。
5. **int8/非 CNN/新 host lowering 未做**（见 §6）。
6. **编译 HEAD/commit 证据未记录**（见 §2）；仅 md 报告文字记录开始/结束 main 提交。
7. `preflight_summary.json` 的 `plan_sha256` 字段为 null、`sha_match=false`（摘要未填该字段），
   但 15 条 preflight `status=pass`/`ok=true`；plan sha 断言实际体现在各 `run/logs/*.preflight.log`
   （含 `plan_sha256=`）与设备报告 `plan_sha256_expected` vs `device.plan_sha256`（15/15 一致）。
8. 设备侧 `/data/local/tmp/fsr4_npu/xmnpu/m1_e2e` 留有本次运行产物（E2E 既有行为，允许路径），未清理。

## 8. 未做项（本任务）

- 未重跑设备队列、未触设备/adb/su/NPU、未 push、未改主仓。
- 未修改 README/toolchain/acceptance/SDK 同步文件（留待集成轮）。
- 未提交大 JSON/日志/二进制（证据源保持只读，仅本 note 与只读校验脚本入库）。