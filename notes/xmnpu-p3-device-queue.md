# P3 真机队列（`tools/xmnpu_p3_queue.py`）— task-88

> 更新时间：2026-12-22 11:44（**修复后第二次全 12 步真机队列全部 PASS**；见 §4）。
> 首次队列 9 PASS 后在 densenet121/opt 因队列脚本漏传 `allow_extended_device` 被 E2E
> 本地守卫拦截，未触 NPU，证据保留；修复 + 新快照后重跑全 12 步，12/12 PASS。
>
> 范围：P3 优化设备对照队列（mnist、mobilenetv2、densenet121 × base/opt/memplan/affine），
> 只读消费 kc-p3 的 `models/reports/p3_plan_manifest.json`（sha256 `be7227d0…`）与 P4/M1
> 报告；不覆盖 `m1_*.json`/`p4_*.json`；设备执行仅在 lead 批准的窗口内，失败即停。

## 1. 模块与接口

- `tools/xmnpu_p3_queue.py`：`--freeze-snapshot PATH`（选择性冻结核心 tools + 选中模型）、
  `--dry-run`（默认；校验 manifest/选择/快照并写 `plan.json`，不 compile/adb）、
  `--device`（仅 ready 计划 + 有效快照；单次执行，不重试）。`--no-skip-p4-base` 强制重跑
  tileir base；默认模式 `base,opt,memplan,affine`；已知可选 `opt_memplan`/`affine_memplan`/`autosplit`。
- 每个 `(model, mode)`：独立子进程注入 P3 flags（`optimize`/`memplan`/`passes=AFFINE_PASSES`/`tile_backend`）
  后调 `xmnpu_e2e_model.run_case`，不复用旧 plan：先 local preflight（compile/local/guard/staging，
  逐项核对 manifest 的 plan sha256/bytes/nodes、split_nodes、runner_args、tile_backend、local golden
  fail_count=0、nonfinite=0、guard errors=0、staging 完整），再做（若未 skip）一次 device run，
  核对 device rc/rc timeout/compare pass/fail_count=0/逐位输出。
- 逐位口径：`local` 输出对 base local 输出（同一 tolerance/golden 路径）；`device` 输出对 base device
  输出（P4 已验 tileir base 时取其 `outputs[0].sha256`）。`bitwise_expectation="bitwise"` 模式必须
  local+device 均匹配 base（opt/memplan/affine 等）；`densenet121 affine` 为
  `non_bitwise_allowed`，按 local golden 容差口径（max_abs 0.021592→0.028683, fail_count=0），
  不做逐位相等 gate，但仍必须 local/device golden pass。
- `densenet121 base`（tileir，plan `74a6edaf405d…`）：本地 preflight 仍跑；若 `models/reports/m1_densenet121.json`
  是匹配该 plan sha/bytes/tile_backend 的 device PASS 报告，则 `device_skip=p4_tileir_base_verified`，
  不重复真机执行，直接把 P4 的 device 输出 SHA 作为后续模式 device 逐位 base。报告不匹配则
  warning `P4_BASE_REFERENCE_UNAVAILABLE` 并正常排队真机；`--no-skip-p4-base` 强制重跑。
- 安全/守卫：每次 `--device` 用选择性快照（当前 69/72 文件：tools 核心 `xmnpu_*.py`（排除
  `fsr402*`/`onnx_int8`/`int8_ops`/`p2_probes`/`kernels_p2probe`）+ `models/models.json` +
  选中模型 onnx/golden）；开始/每步/结束快照校验 + baseline/每步/设备前/设备后 health
  （root uid=0、boot_id 不变、uptime、mem、fsr4_npu_rc）；host 超时本地 600s、设备 390s
  （runner 150s+240s grace），E2E 内部 `.devlock` + timeout 150；任何失败立即停。
- 输出：`/tmp/xmnpu_p3_queue_<ts>/`（`plan.json`、`logs/`、`work/<model>/<mode>_{local,device}/report.json`、
  `results.json`）；仅 device 模式写 `models/reports/p3_device_<run_ts>.json`（已存在则 `_2` 后缀），
  不写 m1/p4；dry-run 只写 `/tmp` 的 plan。
- 单元测试 `tools/test_xmnpu_p3_queue.py`（fake health/child runner，全程无 adb/无 compiler）：
  manifest/flags/split/tb 校验、P4 skip 验证、12 步全 pass、preflight/local-bitwise/device/local
  失败即停、snapshot/health/reboot、报告命名不复写、CLI 拒绝、`_child_main` 对 device 传
  `allow_extended_device=True`；当前 **19/19 PASS**。

## 2. 冻结与 dry-run（首次）

- 旧快照 `/tmp/xmnpu_p3_queue_dryrun/p3_selective_snapshot.json`：69 文件，
  sha256 `a74709920662714335bd47d752a4cbd57c84d0f0db4040e378e299edb892872b`；dry-run manifest
  sha `be7227d0…`，ready=True，planned 12 steps（12 preflight + 11 device runs + 1 skip[densenet121/base]）。
- dry-run 计划输出：`/tmp/xmnpu_p3_queue_dryrun/plan/plan.json`。示例 flags：
  - mnist base/opt `5c650c473905` (26354B/49 nodes, split0)；memplan `995356b00778`；affine `f36774507677`。
  - mobilenetv2 base/opt `04a6102f86d8` (6862858B/11380, split3000)；memplan `c32bc22302c9`。
  - densenet121 tileir base/opt `74a6edaf405d` (4357751B/8042, split3000)；memplan `2febbfc6da25`；
    affine `36e44683caa` (non_bitwise)。

## 3. 首次真机队列（11:23–11:26，停在 densenet121/opt，未触 NPU）

- 命令：`--device --snapshot /tmp/xmnpu_p3_queue_dryrun/p3_selective_snapshot.json --timeout 150`
  → out `/tmp/xmnpu_p3_queue_run_1121`，报告 `models/reports/p3_device_20261222_1123.json`。
- 结果 **9 pass / 1 fail / 2 remaining**：mnist 4/4 PASS（plan 5c650c/5c650c/995356b0/f3677450；
  device max_abs 0.00485265, ULP10, fail0；host 1.84/2.05/1.92/1.83s，device run 0.135–0.142s；
  opt/memplan/affine local+device 逐位一致）；mobilenetv2 4/4 PASS（plan
  04a6102f/04a6102f/c32bc223/04a6102f；device max_abs 0.04036999, ULP15115, fail0；host
  26.6/26.1/25.4/26.3s，device run 6.23/6.59/5.48/6.34s；opt/memplan/affine local+device 逐位一致）；
  densenet121 base preflight PASS 并 skip（P4 引用）；densenet121/opt local preflight PASS 且与
  base local 逐位一致，但 device 子步 E2E 直接返回 `status=blocked`,
  blockers=[`E_EXTENDED_DEVICE_BLOCKED`]（device rc=None、steps=0，**无任何设备推送/执行**）。
- 根因：队列 `_child_main` 调 `EM.run_case(mode="device")` 未传 `allow_extended_device=True`
  （E2E 对 extended 13 模型默认 local-only 守卫）；非 NPU/plan 数值失败。修复：device 子步显式
  `allow_extended_device=True`，`p3_child_meta.json` 记录该字段；测试新增断言，**19/19 PASS**。
- 环境：baseline/每步/after-device-fail health 均 OK；boot_id `26dedf3e-08ea-45fa-84f7-a615a0c1101a`
  未变、root OK；snapshot 29 次校验全 True（69 文件 sha a7470992… 未变）；原失败证据保留在
  `models/reports/p3_device_20261222_1123.json` 与 `/tmp/xmnpu_p3_queue_run_1121/`，不覆盖。
- 收到 lead 批准后重冻结并重跑全 12 步（新 out/新报告），结果待补（见 §4）。

## 4. 修复后重冻结与重跑（12/12 PASS）

- 修复：`tools/xmnpu_p3_queue.py::_child_main` device 步传 `allow_extended_device=True`，
  `p3_child_meta` 记录该字段；按 lead 方案 B 在 `DEFAULT_SNAPSHOT_EXCLUDES` 排除 P2 并发文件
  `p2_tmaloop`/`tileir_loop`（`xmnpu_p2_tmaloop.py`/`xmnpu_tileir_loop.py`/`xmnpu_tileir_loopgen.py`，
  非 P3 依赖；kc-ir 11:31:20 后停笔）。测试 **19/19 PASS**。
- 新快照 `/tmp/xmnpu_p3_queue_freeze_1133/p3_selective_snapshot.json`：**69 文件**（旧 69 文件仅
  `tools/xmnpu_p3_queue.py` 变；sha256 `33d9ea4286aed9c2e2db65921bb0c6ad54ca768d06fb012ac1d1416644b7d7d3`；
  `xmnpu_p3_queue.py` sha256 `…` 随本次快照记录，test `854c561d…` 不纳入运行快照）。
- 执行（11:33:42–11:39:24，5m42s；out `/tmp/xmnpu_p3_queue_run_1133`，run_ts `20261222_1134`）：
  `tools/mlvenv/bin/python tools/xmnpu_p3_queue.py --device --snapshot …/p3_selective_snapshot.json
  --timeout 150 --out-dir /tmp/xmnpu_p3_queue_run_1133 --run-ts 20261222_1134 --json` → exit 0。
  报告 `models/reports/p3_device_20261222_1134.json`（sha256 `1a86ff53ba5e5ef2b69d19360b5edef9507ecb211b450273cf1c557264d5e288`，
  = `/tmp/xmnpu_p3_queue_run_1133/results.json`）；**status=pass, ok=true, 12/12 steps pass, blockers=[]**。
  设备运行合计 12 次（host device 步合计 253.148s；local preflight host 合计 73.435s）；
  snapshot_checks 38/38 全 True；health 38 次全 OK，boot_id 始终
  `26dedf3e-08ea-45fa-84f7-a615a0c1101a`、root uid=0、uptime 373,395.66→373,736.84s。
- 12 步结果（全部 local preflight PASS + device PASS；plan sha/bytes/nodes 与 manifest 一致）：

  | model/mode | plan sha12 / bytes / nodes | split | local max_abs / ULP / fail | device max_abs / ULP / fail | 逐位 / 容差 |
  |---|---|---|---|---|---|
  | mnist base | 5c650c473905 / 26354 / 49 | 0 | 0.0058292 / 10 / 0 | 0.00485265 / 10 / 0 | base |
  | mnist opt | 5c650c473905 / 26354 / 49 | 0 | 0.0058292 / 10 / 0 | 0.00485265 / 10 / 0 | local+device 逐位 True |
  | mnist memplan | 995356b00778 / 31347 / 49 | 0 | 0.0058292 / 10 / 0 | 0.00485265 / 10 / 0 | local+device 逐位 True |
  | mnist affine | f36774507677 / 26182 / 49 | 0 | 0.0058292 / 10 / 0 | 0.00485265 / 10 / 0 | golden PASS（manifest 标 non_bitwise_allowed；输出同 base） |
  | mobilenetv2 base | 04a6102f86d8 / 6862858 / 11380 | 3000 | 0.0423231 / 14718 / 0 | 0.04036999 / 15115 / 0 | base（atol .05 rtol .02） |
  | mobilenetv2 opt | 04a6102f86d8 / 6862858 / 11380 | 3000 | 同 base | 同 base | local+device 逐位 True |
  | mobilenetv2 memplan | c32bc22302c9 / 7074251 / 11380 | 3000 | 同 base | 同 base | local+device 逐位 True |
  | mobilenetv2 affine | 04a6102f86d8 / 6862858 / 11380 | 3000 | 同 base | 同 base | local+device 逐位 True |
  | densenet121 base | 74a6edaf405d / 4357751 / 8042 | 3000 | 0.0215921 / 11634 / 0 | 0.02354527 / 10554 / 0 | base（tileir tile_861b64d7bd92.elf 235800B sha ceb5e531…） |
  | densenet121 opt | 74a6edaf405d / 4357751 / 8042 | 3000 | 0.0215921 / 11634 / 0 | 0.02354527 / 10554 / 0 | local+device 逐位 True |
  | densenet121 memplan | 2febbfc6da25 / 4445319 / 8042 | 3000 | 0.0215921 / 11634 / 0 | 0.02354527 / 10554 / 0 | local+device 逐位 True |
  | densenet121 affine | 36e446834caa / 4361315 / 7924 | 3000 | 0.0286826 / 10812 / 0 | 0.02770603 / 10428 / 0 | non_bitwise_allowed（golden PASS；tile_59ee74fd916e.elf 232896B sha 8615334b…） |

  - `bitwise_stats`: local_checks 7 / mismatches 0；device_checks 7 / mismatches 0。
    densenet121 affine 输出与 base 不同（按容差 gate，fail0）；mnist affine 输出与 base 相同但按
    manifest `non_bitwise_allowed` 处理。
  - **异常/需裁决（报告记录）**：原计划 densenet121/base 用 P4 证据 skip（期望 11 次真机），
    但运行中 `models/reports/m1_densenet121.json` 在 **11:36:38（03:36:36Z）被外部进程改写为
    `mode=dry_run status=dry_run ok=True`**（`work_dir=/tmp/xmnpu_m1_e2e/densenet121`，非本队列写），
    导致队列在 densenet121/base 步 `_p4_base_reference` 返回 `P4_BASE_REFERENCE_UNAVAILABLE`，
    **实际真机跑了全部 12 步（含 densenet121/base 新 plan 74a6edaf）均 PASS**。旧 P4 设备 PASS
    证据仍保存在 `models/reports/m1_densenet121_history_device_pass_0411_0ab231787ced.json`
    （phase1 tileir 0ab231…）；本队列未覆盖/恢复 `m1_densenet121.json`，待 lead 裁决恢复。
    kc-ir 后续核查（11:50）：**非其操作**；`models/reports/m1_*.json` 全部 15 个在
    **11:36:16–11:36:39** 被顺序改写为 `mode/status=dry_run`（mnist 11:36:16.67 → googlenet
    11:36:39.49），疑似另一进程并发跑了一轮全 M1 模型 e2e dry-run（缺 `--no-report`）。
    已同步 lead 追查；本队列只写 `p3_device_*.json`，未改任何 m1 报告。
    **已定位并恢复（lead 11:55）**：kc-elem `test_xmnpu_tileir_loopgen.py --full` 调 e2e
    `--dry-run` 未带 `--no-report`，覆盖 15 个 `m1_*.json`；lead 已从 P4 队列 child
    `report.json`（`/tmp/xmnpu_p4_queue_1012/work/*/report.json`，mode=device/pass，sha 与冻结一致）
    恢复全部 15 个主报告，dry_run 备份在 `/tmp/m1_dryrun_backup_1136`，kc-elem 修复测试并复跑验证。
  - warning：`P4_BASE_REPEAT`（mnist/mobilenetv2 off base 正常重复）、
    `P4_BASE_REFERENCE_UNAVAILABLE`（densenet121 见上）；无 blocker。
  - 旧首次失败报告 `models/reports/p3_device_20261222_1123.json` 与 `/tmp/xmnpu_p3_queue_run_1121`
    保留未改；m1/p4 报告未被本队列写入（除上述外部改写）。

## 5. 复现命令

```bash
cd "/vol1/1000/DeepSeek 工作区/小米Pad项目"
# 单元测试（无设备）
tools/mlvenv/bin/python -W ignore::ResourceWarning tools/test_xmnpu_p3_queue.py
# 新冻结快照
tools/mlvenv/bin/python tools/xmnpu_p3_queue.py --freeze-snapshot \
  /tmp/xmnpu_p3_queue_freeze_1133/p3_selective_snapshot.json --snapshot-root "$PWD"
# dry-run（无设备）
tools/mlvenv/bin/python tools/xmnpu_p3_queue.py --dry-run \
  --manifest models/reports/p3_plan_manifest.json \
  --models mnist mobilenetv2 densenet121 --modes base opt memplan affine \
  --snapshot /tmp/xmnpu_p3_queue_freeze_1133/p3_selective_snapshot.json \
  --out-dir /tmp/xmnpu_p3_queue_freeze_1133/dryrun
# 真机队列（lead 窗口内）
PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1 tools/mlvenv/bin/python tools/xmnpu_p3_queue.py \
  --device --snapshot /tmp/xmnpu_p3_queue_freeze_1133/p3_selective_snapshot.json \
  --timeout 150 --out-dir /tmp/xmnpu_p3_queue_run_1133 --run-ts 20261222_1134 --json
```

限制：仅 3 模型×4 模式（12 步）；`googlenet`/`super_resolution`/`emotion_ferplus` P3 全模式未在本轮
设备覆盖（base 已有 P4 PASS，其它模式只有 kc-p3 离线 30/30）；`opt_memplan` 等未排；FSR4 1080p
真机验证待 lead 单独窗口（`--device-verify-1080p --stage-only` 零 adb 演练已过，非本队列）。
