# P4 设备队列准备与本地验证（task-84）

> 更新时间：2026-12-22 10:32（kc-model）。**状态：已完成真实设备队列——10:08:52–10:18:29 按 lead GO 执行 base 15 模型，15/15 device PASS（exit 0；32 次快照检查 475 文件未变；health 全 OK；0 fail/timeout/fault；`m1_*` 主报告未覆盖）。**  
> 新文件：`tools/xmnpu_p4_queue.py`、`tools/test_xmnpu_p4_queue.py`；期间修复 `tools/xmnpu_bench.py`（去掉旧 `--device`，补 `--reuse-preflight`/`--work-root` 等）与测试；未改
> `xmnpu_compile.py` / `xmnpu_lowering.py` / `xmnpu_guard.py` / `xmnpu_e2e_model.py` 等共享文件，未提交 git。
> 下文 §1–§6 为（08:30）准备阶段记录；**实际执行结果、两次启动失败与 selective 快照见 §7**（§6 的“未做”已被 §7 取代）。

## 1. 目的与边界

- 把已冻结的 15 个 P4/M1 真机 PASS 模型（5 M1 + 10 extended）串行队列化，补齐：
  每次真机前的 fresh local-only preflight、plan sha/bytes/tile_backend、guard/staging 断言、
  `.devlock`/timeout 与失败停止、前后 health + 快照检查、bench 汇总和失败证据落盘。
- 可选 `--include-int8`（`mobilenetv2_int8`/`shufflenetv2_int8`，当前未就绪）与
  `--include-pl1`（P-L1-pack-v2，模板 pending 不阻塞；提供 `--pl1-command` 才可执行）。
- 本任务**不申请设备窗口、不执行推断**；真正 `--device` 必须等 lead 冻结放行，
  并保持 AGENTS.md 设备红线（只写 `/data/local/tmp/fsr4_npu` 与 `/tmp`、持 `.devlock`、
  单次 timeout、失败停队列不重试、前后 boot_id/根/内存/健康检查）。

## 2. 冻存注册表（15 模型）

`PLAN_REGISTRY` 从当前 15 个 M1 device PASS 主报告固化（plan bytes / sha256 / tile_backend）：
`densenet121`、`googlenet` 为 `tileir`，其余 13 个为 `off`。明细与 `models/reports/m1_*.json`
及 `notes/xmnpu-p4-bench.md` 表一致；任一主报告缺失、非 device/pass、plan sha/bytes 或
tile_backend 不匹配都会让 dry-run `ready=false` 并在 `summary.blockers` 给出代码。

## 3. dry-run 验证结果（只读）

```bash
tools/mlvenv/bin/python tools/xmnpu_p4_queue.py --dry-run --json \
  --models mnist,densenet121 --out /tmp/p4q_dry.json
tools/mlvenv/bin/python tools/xmnpu_p4_queue.py --dry-run --include-int8
tools/mlvenv/bin/python tools/xmnpu_p4_queue.py --dry-run --include-pl1
```

- 15 模型：`ready=True, planned_models=15, ready_models=15, blockers=0`；
  `tile_backend` 忠实地从注册表取（含 densenet121/googlenet=tileir）。
- 每模型生成两条命令：`preflight_argv` 是 `xmnpu_e2e_model.py --models <id> --local-only ...
  --work-root <out>/preflight --report-dir <out>/preflight_reports`；
  `device_argv` 是 `--device --allow-extended-device --tile-backend <tb> ...
  --work-root <out>/work --report-dir <out>/reports --timeout 150 --adb ... --serial ... --remote-root ...`。
  队列不改写 E2E 的 `--split-nodes 3000 --no-inspect` / `--in-list` 自动分段逻辑。
- `--include-int8`：`planned_models=17`，但两个 int8 当前主报告仍是
  `mode=local/status=fail/precision=f16` 且无 plan，故 `ready=false` 并列出
  `E_INT8_NOT_PASS` / `E_INT8_NOT_F32_ROUTE` / `E_INT8_PLAN_MISSING` / phase blockers；
  只有 kc-ir 的 int8 路由落盘且两报告满足 local/device PASS、`precision=f32`、
  `precision_requested=f16`、tolerance 为 bitwise exact（`quantized=true`,
  `precision=exact`, `gate=bitwise_exact`, `atol=rtol=0`）、
  可解析 plan sha/bytes、local+guard+staging(/device) PASS、
  `golden.path=*.ref.npz` 且 `golden_source` 含 `ReferenceEvaluator`、`checks.golden.ok=true`
  时才放行。旧 `.ort.npz` golden 一律拒绝。
- `--include-pl1` 无 `--pl1-command`：`pending_template`，非阻塞 warning
  `E_PL1_TEMPLATE_PENDING`；带命令：shlex 拆分为 argv，`ready_external_command`；
  空字符串：`E_PL1_COMMAND_EMPTY` 阻塞。外部 probe 必须自行持设备锁，队列只做
  health/snapshot/超时/失败停止包装。
- 只读保证：dry-run 不调用 `subprocess`、不触 adb；`build_queue` 只读报告/快照。

## 4. 真机队列执行语义（待 lead 放行后用）

`run_queue`（仅 CLI `--device` 且 plan ready 时）：
1. 队列级基线：`health_check`（`adb get-state == device`、`su -c id` 含 `uid=0`、
   `/proc/sys/kernel/random/boot_id`、`/proc/uptime`、`MemAvailable >= 102400 kB`、
   `ls -ld /data/local/tmp/fsr4_npu`）+ 可选快照校验（`--snapshot-file`）。
2. 逐模型：步骤前快照 → health → fresh `--local-only` preflight（独立 work/report 目录，
   先清除该目录旧报告，host 总超时 `model_timeout + preflight_grace`）→ 验证 local report
   的 mode/status/ok/plan sha/bytes/tile_backend/local+guard+staging 相位，且 device 未运行
   → health → 清除旧 device 报告 → 单次 `device_argv`（总超时 `model_timeout + device_grace`）
   → 无论 rc/timeout 都做 health + 快照 → 验证 device report 的 mode/pass/plan/phases
   （int8 还要求 `precision=f32`）→ 读 `xmnpu_bench.bench_model` 记录。
3. 任一模型失败立即停止，后续模型不执行（`remaining_models` 记录）；不重试。
4. 所有模型 pass 后才运行可选 probe（pending 则跳过）；失败则队列 fail。
5. 队列级收尾 health + 快照；failed 也保留收尾证据；写：
   - `out_dir/results.json`（增量与最终）、`out_dir/logs/<id>.preflight.log` / `.device.log`；
   - `device_report_dir/p4_device_<ts>.json`（仅真正 attempted 的队列；blocked/基线失败不写）；
   - 全部通过时 `device_report_dir/p4_device_bench_<ts>.json`（基于 queue 自己 reports 的 bench）；
   - **不覆盖** `models/reports/m1_<id>.json`。
6. 安全边界：`--device` 遇到不可用的 plan（如 int8 未就绪、主报告不匹配、快照不匹配）
   直接 `return 2` 拒绝，不触 adb；默认 per-model timeout 150s；
   E2E 内 `.devlock` 仍由 E2E 自己持有；失败证据保留 JSON/log，不自动清理。

### 4.1 回滚/中止说明

- 中止：任一阶段失败即停止后续模型（不重试）；host 侧 `Popen` 用进程组 timeout
  `killpg`，E2E 内 `timeout` 终止远端 runner；`.devlock` 由 E2E 的正常/超时退出释放。
- 现场保留：失败 session 的 `out_dir/logs/*.log`、`out_dir/reports/m1_<id>.json`、
  `device_report_dir/p4_device_<ts>.json` 保留；待 lead/kc-ir 分析，不重跑同一 plan。
- 回滚：队列**不改** `models/reports/m1_<id>.json`；只需人工删除本次
  `p4_device_<ts>.json` / `p4_device_bench_<ts>.json`（如已写入 `models/reports`）与
  `/tmp/xmnpu_p4_queue_<ts>/` 即可回到运行前状态；不要删除 M1 主报告或历史归档。
- 设备侧：不写系统分区、不重启；若 health 报 boot_id 变化/掉 root/低内存，停止并上报，
  不尝试重启或重试队列。

## 5. 本地测试（无设备）

```bash
tools/mlvenv/bin/python tools/test_xmnpu_p4_queue.py   # 13 tests, OK
tools/mlvenv/bin/python tools/test_xmnpu_bench.py      # 6 tests, OK
tools/mlvenv/bin/python tools/test_xmnpu_robustness.py # 23/23 PASS（08:37 修正 fixture）
```

`test_xmnpu_p4_queue.py` 覆盖：15 模型 dry-run 命令形状与 tileir 判定、主报告 sha 篡改阻塞、
int8 readiness/`--include-int8`/旧 ORT golden 拒绝、pl1 pending/command/空值、无效 id、
快照变更阻塞、fake health + fake runner 全队列 PASS 且不覆盖主报告、device 失败即停、
preflight 失败在设备前停止、health 失败零设备命令、boot_id 重启检测、设备后快照不一致、
probe pending/ready、CLI dry-run 与 unready `--device` 拒绝。

## 6. 当前局限 / 交接

- **未做**：任何 `--device` 真机运行、真实 `health_check`（仅 fake health 注入）、真实
  preflight（fake runner 写最小报告；E2E 路径仅 dry-run 验证 argv）、`--include-int8`
  真报告、外部 pl1 probe。
- **robustness 已对齐**：`p1_requires_f16` 用合法 2-input Add（`valid_add`）验证 non-quant
  P1 f32 仍 `E_DTYPE`；quant graph 的 P1 f32 `quant_route` 是独立分支。`test_xmnpu_robustness.py`
  23/23 PASS（`p4_robustness.json` 重生成）；`test_xmnpu_bench.py` 6/6、
  `test_xmnpu_p4_queue.py` 13/13 PASS。
- **kc-p3 对齐**：未接入 `xmnpu_segment.plan_segmentation`（E2E 固定 3000 分段已真机验证，
  不在 task-84 改 E2E 范围）；P3 对比 JSON 不消费、不写 models/reports；`conv_affine` 默认
  不启、不进入冻结队列。
- **待 lead**：审阅 dry-run 输出和本 notes 后决定是否批准真实设备窗口；若批准，下一步用
  `--dry-run --json --snapshot-file <frozen_snapshot>` 先确认 snapshot/plan，再以 lead 指定
  的 out-dir/device-report-dir 运行 `--device`；device 产物写 `/tmp` 或 lead 指定目录，
  `models/reports` 主报告仍只由后续 lead 指示更新。

## 7. 真实 15 模型设备队列执行结果（2026-12-22 10:08:52–10:18:29）

### 7.1 启动前排错（两次失败均零 NPU 执行、保留现场）

1. **09:56 首启 argv 失败**：首版 `build_device_plan` 给 E2E 追加已废弃的 `--device`；E2E CLI
   的 device 是默认模式（只有 `--dry-run`/`--local-only` 互斥分支），立即 `exit 2` 于 argparse。
   只做了只读 health（全部 OK、boot_id `26dedf3e…`），未下发任何设备命令；现场
   `/tmp/xmnpu_p4_queue_0956/`、`models/reports/p4_device_20261222_095622.json` 保留。
   修复：`tools/xmnpu_bench.py::build_device_plan` 去掉 `--device`；`tools/xmnpu_p4_queue.py`
   的 `_derive_preflight_argv` 检查无 `--device/--local-only` 并插入 `--local-only`；
   `test_xmnpu_bench.py` 6/6、`test_xmnpu_p4_queue.py` 13/13 PASS。
2. **10:00 第二次在快照校验被拒**：前次宽 glob 快照含了非必需模块；kc-elem 在 10:00 后改
   `tools/xmnpu_p2_probes.py`（仅被 `xmnpu_kernels_p2probe.py:24` docstring 提及，不在运行依赖闭包），
   队列在设备前 exit 2，零设备命令；现场 `/tmp/xmnpu_p4_queue_1000/` 保留。
   修复：**selective snapshot** 只纳入 base-15 运行依赖闭包（48 个核心 module，排除
   `xmnpu_p2_probes.py`/`xmnpu_p2_rowfallback.py`/`xmnpu_onnx_int8.py`/`xmnpu_int8_ops.py`）
   + registry/config/m1 报告/golden/ELF/notes 等相关文件；冻结 `/tmp/xmnpu_p4_freeze_1012/snapshot.json`
   （475 files，sha256 `e27e5145cd6ecac0`，10:07:36；dry-run 15/15 ready）。

### 7.2 冻结队列实际执行（15/15 PASS）

- 命令：`PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0 tools/mlvenv/bin/python tools/xmnpu_p4_queue.py --models mnist,super_resolution,mobilenetv2,squeezenet11,resnet18_v2,densenet121,emotion_ferplus,tinyyolov2,googlenet,inceptionv1,ultraface_rfb320,candy,mosaic,shufflenetv2,efficientnet_lite4 --snapshot-file /tmp/xmnpu_p4_freeze_1012/snapshot.json --device --timeout 150 --out-dir /tmp/xmnpu_p4_queue_1012 --report-dir models/reports --device-report-dir models/reports`
  （实际以 wrapper/queue script 运行；含 `--include-int8` 关闭，int8 未进队列；exit 0）。
- 32 次快照检查（队列前/后、每模型 before/after、每 device before/after）475/475 不变；
  每模型 fresh local-only preflight PASS + guard 0 errors、staging 校验、plan sha 断言；
  device 经过 `.devlock`、远端 `timeout 150`、单次；全部 `rc=0`、无 timeout/fault、无重启
  （boot_id `26dedf3e-08ea-45fa-84f7-a615a0c1101a` 全程一致）、前后 health OK、`LaunchGraphAsync=0 /
  StreamSync=0 / DeviceSync=0`。`m1_*` 主报告未被覆盖。
- 报告：`models/reports/p4_device_20261222_100852.json`（schema `xmnpu.p4_device_queue.v1`）、
  `models/reports/p4_device_bench_20261222_100852.json`（`xmnpu.p4_device_bench.v1`）、
  `/tmp/xmnpu_p4_queue_1012/results.json`。

| id | tile | plan sha16 | plan B | nodes/split | dev max_abs / ULP_nz / fail | elapsed s |
|---|---|---|---|---|---|---|
| mnist | off | 5c650c473905b449 | 26354 | 49/0 | 0.00485265 / 10 / 0 | 0.71 |
| super_resolution | off | baa804278ab745da | 3240726 | 6519/3000 | 0.00193548 / 942 / 0 | 7.42 |
| mobilenetv2 | off | 04a6102f86d88a1b | 6862858 | 11380/3000 | 0.04036999 / 15115 / 0 | 18.02 |
| squeezenet11 | off | 8629fa11a0993d73 | 1357014 | 2176/0 | 0.01914954 / 61 / 0 | 4.24 |
| resnet18_v2 | off | 1c7db427d8212f93 | 2197441 | 3242/0 | 0.01482773 / 458 / 0 | 6.73 |
| densenet121 | tileir | 74a6edaf405d79e0 | 4357751 | 8042/3000 | 0.02354527 / 1372 / 0 | 26.27 |
| emotion_ferplus | off | feb347374a09e0f0 | 615429 | 937/0 | 0.00165303 / 46 / 0 | 3.55 |
| tinyyolov2 | off | ba3db60e8170eb07 | 7086632 | 12250/3000 | 0.01515007 / 12367 / 0 | 110.89 |
| googlenet | tileir | b89729e8766096dc | 3071933 | 5283/3000 | 0.00049862 / 6 / 0 | 11.81 |
| inceptionv1 | off | 9238118531d40209 | 2899232 | 5002/3000 | 0.00021957 / 5 / 0 | 12.26 |
| ultraface_rfb320 | off | cfb7fb4fdb1ca544 | 979993 | 1882/0 | 0.00088966 / 145 / 0 | 5.33 |
| candy | off | b17438ef52bb16b0 | 10912269 | 23262/3000 | 0.56568146 / 20744 / 0 | 34.63 |
| mosaic | off | d47526afd83c8be9 | 10912269 | 23262/3000 | 1.04399872 / 21517 / 0 | 35.27 |
| shufflenetv2 | off | dca6d03becca49a4 | 2896267 | 5997/3000 | 0.03539896 / 921 / 0 | 7.17 |
| efficientnet_lite4 | off | 38d3cee17c5f8ba9 | 30676268 | 38606/3000 | 0.00044332 / 17 / 0 | 83.05 |

- bench 汇总：`models_ok=15`，`plan_bytes=88,092,436`，`nodes=147,889`，
  `compile_ms=17,549.08`，`device_core_ms=28,720.175`，`run_step_elapsed_s=106.187`，
  `all_steps_elapsed_s=367.387`；详细统计与 per-model 字段见 bench JSON 与 `notes/xmnpu-p4-bench.md` §7。
- **int8（不进本队列）**：`P1-d semantic local PASS; compile/device pending (E_INT8_COMPILE_NOTIMPL)`
  （test 2/2 PASS、bitwise 0/1000、max_abs=0；`compile_node` 有意抛 `E_INT8_COMPILE_NOTIMPL`，
  非 M1 真机 PASS、非 e2e local PASS）；详见 `notes/xmnpu-m1-report.md` §25。
