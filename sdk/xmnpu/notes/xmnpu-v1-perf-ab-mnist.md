# xmnpu v1.0 验收 3 性能 A/B 协议验证：mnist f16 base vs base（第一、二窗）

- 日期：2026-12-28；worktree `.worktrees/ds_perf_ab_mnist/`（分支 `ds/v1-perf-ab-mnist`，基线
  `3ad1cb4`，main R114）；不 push；不提交 artifacts/临时产物；不改编译器/guard 代码。
- 范围：**只做**验收 3「同精度设备性能 A/B」的协议验证——mnist f16 `base vs base`（两臂均
  `--precision f16 --tile-backend off`、无优化、无 reuse/frames/stream/quiet），各 1 次 warmup +
  1 次 timed，共 4 次设备执行。**不做** densenet121/googletest tileir A/B，**不宣称**验收 3 PASS、
  性能无退化或全模型证明。
- 授权：用户 2026-12-28 设备探针/实验口径（AGENTS §2 红线内）；lead 批准第一窗单窗，并在第一窗
  因 runner 版本受阻后批准方案 A（改用既有 R1c timing-capable runner 重开单窗）。设备操作全程
  `flock` 持锁 `.devlock`、`timeout`、异常即停不重试；不写 freq/thermal 节点、不改系统分区/库。

## 0. 结论摘要

- **第一窗：受阻**。默认 runner 不识别 e2e（Q25）透传的 `--timing`，首臂立即 rc=1
  `error: unknown option --timing`；按 fail-stop 停止，未执行第二臂。根因是默认/已部署 runner
  二进制（`6cccfb7a…`，2026-12-22 构建）早于 `--timing` 源码落地，并非设备/精度/锁问题。
- **第二窗（方案 A，R1c runner）：协议验证通过**。4 次执行全部 e2e exit=0、设备 rc=0、无超时；
  每次均产生且仅产生 1 条 `xmnpu.runner.timing.v1` TIMING；4 次输出逐字节一致、误差门通过；
  健康/boot_id/root/锁/清理均正常。旧/新 runner 的公开部署路径未被覆盖。
- **证据链可复现**：e2e 的 `--runner-timing` 已正确透传 `--timing` 并把 TIMING 原样写入
  `device/device.log`；e2e report 不内嵌解析后的 TIMING（见限制），需从 `device.log` 提取
  `^TIMING ` 行交给 `tools/xmnpu_perf_ab.py` 配对，已离线验证可解析（`parse_ok=true`）。
- 本轮仅协议验证；单次样本（n=1/warmup+timed）不构成性能结论。

## 1. 主机准备（两窗共用，可复现）

worktree 缺 ignored 夹具时按 Q31 做法临时只读 symlink 主仓同名路径（用后清理）；Python 用主仓
`tools/mlvenv/bin/python`。证据固定放 ignored `artifacts/xmnpu/perf_ab_mnist/`。
编译命令（两臂相同，仅 work/report 目录不同；优化关闭 = `--tile-backend off`，未开复用）：

```bash
timeout 120 "$PY" tools/xmnpu_e2e_model.py --models mnist --precision f16 --tile-backend off \
  --local-only --work-root artifacts/xmnpu/perf_ab_mnist/runs/host_<base|opt> \
  --report-dir artifacts/xmnpu/perf_ab_mnist/reports/host_<base|opt> --json
```

| 项 | base 臂 | opt 臂 |
|---|---|---|
| exit code / status | 0 / pass | 0 / pass |
| plan sha256 | `5c650c473905b449a04e03c9f709d9602274241a0437d5c2beac8123142393f4` | 同左（逐字节一致） |
| plan 字节 / 节点数 | 26354 B / 49 | 26354 B / 49 |
| precision / tile_backend / tile_elf | f16 / off / null | f16 / off / null |
| IR nodes/values/constants | 11 / 21 / 9 | 11 / 21 / 9 |
| compile_elapsed_ms / interpret_ms | 47.16 / 3.256 | 48.29 / 3.499 |
| host wall（shell 计时，含启动/guard/staging） | 817 ms | 898 ms |
| local compare | pass；max_abs `0.005829215049743652`，max_ulp 10，fail_count 0 | 同左 |
| guard | ok；targets 6 / plans 1 / elfs 6 / missing 0 / errors 0 / warnings 0 / waived 432 | 同左 |

- 模型 `models/prepared/mnist.onnx` sha256 `d50d717f86c12bcc125c54890e346879ac8b3d40247bc2d60f284834a87ce43e`。
- golden `models/golden/mnist.npz` sha256 `597f3f91e31bfbedf7fd4feff213cb2fa9f83003d46e7b6738b4a6a01a5075a0`；
  golden 输入 f32 `11cf2372e58222c513e074b67c55c9f7f3da57ce38920960c0e1404cbf8806ab`；
  golden 输出 f32 `a5410f8d0484925cdef601464745148f6c5e07cd11ad3f13541658c90ba7828b`。
- staged 输入 padded sha256 `ff78bb21d079b6b1aa14f0e1f13ab0ef9ae473fb6320da6763f860437bbd7dff`
  （29184 B；payload 25088 B，sha256 `3824ac4071f342c62293b8d81d243c4d10cfe70aec5279915a79cd7628f5f148`）。
- 5 个 ELF（两臂相同）：convSplitHW.elf 5168 B `1c11d990910eac79e1b238e7aef3fb4d125feeeb8cb9bcee6782200fafe3a5e8`；
  demo_add_f16_add.elf 2600 B `1a7f6db2734a7e87596a990f70b5d79e9321f5ada41873c50c62850daf2b91db`；
  demo_add_f16_copy.elf 2600 B `0721c0252474cd3a9faf3086bffee64cf515c57921ca6db71f8e7cf4919f8d98`；
  demo_add_f16_max.elf 2600 B `4598ce15ca92657843225f4ef3e9d907699f7d78e4f068cf8eabf245b57241ac`；
  elf30_gatherFloat.elf 23832 B `9f607f81c71cc776e52e89d6ff791494df3d6505fee2ec06c35d03fec92e5f6c`。
- 所有主机 sha 与 Q31 主机准备逐项一致；plan 逐字节相同说明编译确定性保持。

## 2. 第一窗：旧默认 runner 失败记录与根因

- 设备前只读检查（21:53:54）：adb=device；boot_id `26dedf3e-08ea-45fa-84f7-a615a0c1101a`；
  uptime 929011.37；`su -c id`=uid=0(root) context u:r:ksu:s0；`.devlock` rw。
- 既有 runner 部署路径 `/data/local/tmp/fsr4_npu/xmnpu/xmnpu_kgraph_run` 与
  `.../m1_e2e/xmnpu_kgraph_run` 均 179896 B、sha256
  `6cccfb7a793bb13130bb0d677662bb0c5d35f2ced6a30366e5c13cfad6713986`，与 worktree
  symlink 的 `tools/npu/out/xmnpu_kgraph_run` 同 sha（mtime 2026-12-22 15:49）。
- 第一窗实际命令（`timeout 200`，专用远端根 `.../m1_e2e_perf_ab_mnist`）：

```bash
timeout 200 "$PY" tools/xmnpu_e2e_model.py --models mnist --precision f16 --tile-backend off \
  --work-root artifacts/xmnpu/perf_ab_mnist/runs/base_warm \
  --report-dir artifacts/xmnpu/perf_ab_mnist/reports/base_warm \
  --remote-root /data/local/tmp/fsr4_npu/xmnpu/m1_e2e_perf_ab_mnist \
  --timeout 30 --runner-timing --json \
  > artifacts/xmnpu/perf_ab_mnist/logs/base_warm.json \
  2> artifacts/xmnpu/perf_ab_mnist/logs/base_warm.err
```

- 结果：e2e exit=1，status=fail，blocker `E_DEVICE_FAIL`；push 步骤全部 rc=0；runner 步骤
  rc=1、elapsed_s=0.071、timeout=False、stdout 空、stderr 恰为
  **`error: unknown option --timing`**；输出未 pull、无 TIMING、无精度数据；未重试、未跑 opt 臂。
- 根因：HEAD 源码 `tools/npu/src/xmnpu_kgraph_run.cpp` 已含 `--timing`/`--quiet`/`--iters` 与
  `xmnpu.runner.timing.v1`（timing 落地于 commit `3c7ca84`，2026-12-23 12:01），但默认/已部署
  runner 二进制构建于 2026-12-22，`strings` 无 `--timing`，即 e2e（Q25）透传正常而 runner 版本过旧。
- 第一窗失败后立即停止；`rm -rf` 专用远端根 rc=0 并确认消失；共享 `m1_e2e` 未改；boot_id
  仍 `26dedf3e…`、root 正常、无残留进程。详见 `logs/health_pre.txt`、`logs/health_post_cleanup.txt`。
- 证据保留：第一窗 `runs/base_warm/`、`runs/host_base/`、`runs/host_opt/` 及 `logs/base_warm.*`
  均在清单中；第一窗失败 `device.log` sha256 `7460461bd5aaa538bf45fcd66ff3b6dd9727e2aace24d8970a36c0f8ce788a58`。

## 3. 第二窗（方案 A）：R1c timing runner 真机单窗

### 3.1 Runner 选择与校验（只读）

- 唯一使用：`artifacts/xmnpu/p3fusion/xmnpu_kgraph_run_r1c_flush`，246888 B，host sha256
  `e3fd69a295fd3315194f69e8f1bddc662297b0ce6265a2fedf0fdf21d904cefe`。
- `strings` 确认含 `--timing`、`--quiet`、`--iters`、`TIMING {...\"schema\":\"xmnpu.runner.timing.v1\"...}`；
  `notes/xmnpu-p3-runner-r1.md` §4.16 记录 R1c 于 2026-12-24 02:03 通过 1080p 全图 62 段 14/14
  逐位验证。未使用/未改其他二进制，未覆盖 `tools/npu/out` 或远端既有 runner。
- e2e `--runner` 行为确认：host 路径经 `_abs()` 后由 `run_device` 每次通过 `adb push` 到
  `<remote_root>/xmnpu_kgraph_run`（固定目标名，chmod 755），模型目录为 `<remote_root>/mnist`。
  故本窗为每次执行使用独立新远端根 `.../xmnpu/m1_e2e_perf_ab_mnist_r2/<run>`，绝不覆盖既有 runner；
  运行后人工清理。`--runner` 不改变 plan/输入/精度/编译，只决定被推送的设备端 runner。

### 3.2 设备前检查（`logs/health_pre2.txt`，21:57:51）

- adb get-state=`device`；boot_id `26dedf3e-08ea-45fa-84f7-a615a0c1101a`；uptime 929247.61；
  `su -c id`=uid=0(root)；`.devlock` rw；`m1_e2e_perf_ab_mnist_r2` 尚不存在；既有两份 runner 仍
  sha `6cccfb7a…`；无 `xmnpu_kgraph_run`/`flock` 残留。

### 3.3 实际命令

四次 e2e 调用同构，仅 `<run>` 与 `<remote_sub>` 替换（`base_warm`/`base_timed`/`opt_warm`/`opt_timed`）；
每次外层 `timeout 200`、设备 `--timeout 30`。`base_timed` 实际 host 命令：

```bash
timeout 200 /vol1/1000/DeepSeek 工作区/小米Pad项目/tools/mlvenv/bin/python tools/xmnpu_e2e_model.py \
  --models mnist --precision f16 --tile-backend off \
  --runner /vol1/1000/DeepSeek 工作区/小米Pad项目/artifacts/xmnpu/p3fusion/xmnpu_kgraph_run_r1c_flush \
  --work-root artifacts/xmnpu/perf_ab_mnist/runs/r1c_base_timed \
  --report-dir artifacts/xmnpu/perf_ab_mnist/reports/r1c_base_timed \
  --remote-root /data/local/tmp/fsr4_npu/xmnpu/m1_e2e_perf_ab_mnist_r2/base_timed \
  --timeout 30 --runner-timing --json \
  > artifacts/xmnpu/perf_ab_mnist/logs/r1c_base_timed.json \
  2> artifacts/xmnpu/perf_ab_mnist/logs/r1c_base_timed.err
```

设备端实际命令（`runs/r1c_base_timed/mnist/device/device.log` 原文；其余三次仅远端根不同）：

```text
cmd: su -c "{ flock -x 0; cd /data/local/tmp/fsr4_npu/xmnpu/m1_e2e_perf_ab_mnist_r2/base_timed/mnist && LD_LIBRARY_PATH=/data/local/tmp/fsr4_npu:/vendor/lib64:/system/lib64 timeout 30 /data/local/tmp/fsr4_npu/xmnpu/m1_e2e_perf_ab_mnist_r2/base_timed/xmnpu_kgraph_run --plan plan.xkg --elf-dir elfs --in-file in_Input3:inputs/in_0.bin --in-file bc_Plus112_Output_0_44adf8ae:consts/bc_Plus112_Output_0_44adf8ae.bin --in-file bc_Plus214_Output_0_bea9fb1f:consts/bc_Plus214_Output_0_bea9fb1f.bin --in-file bc_Plus30_Output_0_2bb1f1b6:consts/bc_Plus30_Output_0_2bb1f1b6.bin --in-file s_convphys_Convolution110_Output_0__w:consts/s_convphys_Convolution110_Output_0__w.bin --in-file s_convphys_Convolution28_Output_0__w:consts/s_convphys_Convolution28_Output_0__w.bin --in-file v_Pooling160_Output_0__pool11_idx0:consts/v_Pooling160_Output_0__pool11_idx0.bin --in-file v_Pooling160_Output_0__pool11_idx1:consts/v_Pooling160_Output_0__pool11_idx1.bin --in-file v_Pooling160_Output_0__pool11_idx2:consts/v_Pooling160_Output_0__pool11_idx2.bin --in-file v_Pooling66_Output_0__pool5_idx0:consts/v_Pooling66_Output_0__pool5_idx0.bin --in-file v_Pooling66_Output_0__pool5_idx1:consts/v_Pooling66_Output_0__pool5_idx1.bin --in-file v_Times212_Output_0__w:consts/v_Times212_Output_0__w.bin --out-file v_Plus214_Output_0:outputs/out_0.bin --timing; } 0< /data/local/tmp/fsr4_npu/.devlock"
```

### 3.4 实测结果（单窗，n=1 warmup + n=1 timed/臂）

| 臂/运行 | e2e exit/status | 设备 rc / elapsed_s / timeout | TIMING total_ms | launch_sync_ms | sync_ms | teardown_ms | instantiate ms | launch ms |
|---|---|---|---|---|---|---|---|---|
| base warmup | 0 / pass | 0 / 0.135 / False | 35.743 | 1.557 | 1.443 | 9.777 | 6.721 | 0.114 |
| base timed | 0 / pass | 0 / 0.130 / False | 38.963 | 1.969 | 1.854 | 10.843 | 6.371 | 0.115 |
| opt warmup | 0 / pass | 0 / 0.138 / False | 37.157 | 1.706 | 1.455 | 10.639 | 6.794 | 0.250 |
| opt timed | 0 / pass | 0 / 0.125 / False | 36.902 | 1.757 | 1.482 | 10.682 | 6.684 | 0.275 |

- 每次 1 条 TIMING，`schema=xmnpu.runner.timing.v1`，`label=plan.xkg`、`job=0`、`rc=0`、`quiet=false`、
  `fnv_skipped=false`；counters 一致：nodes 49 / edges 59 / bufs 63 / segments 1 / inst_calls 1 /
  launch_calls 1 / mod_loads 5 / elf_bytes 36800 / alloc_bytes 798720 / input_files 12 / out_bytes 4096 /
  fnv_buffers 63。`plan_parse` 9.277–11.326 ms、`input_load` 1.444–1.880、`module_load` 0.668–0.973、
  `build` 1.503–4.288、`post_fnv` 2.497–3.639、`graph_destroy` 6.795–7.405、`buffer_free` 2.978–3.576；
  各阶段完整值见报告/日志。
- 每次 e2e 内部重新编译与本地 interpret 均通过：compile_elapsed_ms 48.79 / 48.34 / 48.82 / 52.10，
  interpret_ms 3.327 / 3.537 / 3.675 / 4.003；四次 plan sha 均为
  `5c650c473905b449a04e03c9f709d9602274241a0437d5c2beac8123142393f4`、26354 B；
  local_pass/guard_pass/device_pass 全 true，blocker_codes 空。
- e2e 报告未保存 host wall；设备实际命令外层 e2e 每次 `timeout 200` 内完成，无超时。

### 3.5 精度、误差门与输出一致性

- 四次 device compare 完全一致：`pass=true`、`pass_atol_rtol=true`（atol=rtol=0.02）、max_abs
  `0.004852652549743652`、max_ulp 10、max_ulp_nonzero 10、mismatch_count 0、fail_count 0、
  finite_count 10、nan/inf 计数全 0。`pass_ulp_target=false` 为诊断项（strict_ulp=false，target 2），
  与已知 mnist f16 行为一致（local max_ulp 同为 10）。
- 四次 e2e local compare 一致：max_abs `0.005829215049743652`、max_ulp 10、fail_count 0。
- 四次设备输出逐字节一致：`device/outputs/out_0.bin` 4096 B，文件 sha256
  `8a91f84d35274fd3b162c376d7adb769b80d9228bc1162fc8ea0fcdf05aae54c`；报告内 20 B payload
  sha256 `0c602f4892aa0b1ae9a2cdea6f576eebc322cb9be197fcb8976e7752ac0fa13f`（四次全同）。
  local interpret 的 32 B 物理输出 sha256 `b1a70f3d2f592dfc7eedcf915f15f470562a92cc7bf2be551550cf5943e2802a`
  （四次全同；与设备报告按不同物理长度提取，不冲突）。输入 payload sha 仍为 `3824ac40…`。

### 3.6 离线配对验证（`xmnpu.perf_ab.v1`）

- 从 `r1c_base_timed` / `r1c_opt_timed` 的 `device.log` 各提取唯一 `^TIMING ` 行，运行
  `tools/xmnpu_perf_ab.py --base-timing … --base-device-log … --opt-timing … --opt-device-log …`，
  exit=0，生成 `reports/perf_ab/mnist_base_vs_base_timed.json`（`schema=xmnpu.perf_ab.v1`）。
- 配对解析：两臂 `parse_ok=true`、`sync_rc_ok=true`、`graph_launch_failed=false`、record_count=1；
  `verdict.status=not_evaluated`（未传阈值，符合 Q22“不自创阈值”口径），`device_access=false`、
  `executed=false`。comparison：runner.total_ms 38.963→36.902（delta_pct -5.29%）、
  device.graph_launch_avg_ms 1.969→1.757（-10.77%）、device.instantiate_ms_sum 6.371→6.684（+4.91%）、
  runner.launch_ms 0.115→0.275（+139.13%）。**这些是 n=1 的协议样本，不是性能结论**；
  base 与 opt 实际为同配置，差异只反映单次运行噪声。
- 注：`tools/xmnpu_perf_ab.py` 的 `limitations` 旧文案曾称 e2e 不透传 `--timing`；当前 Q25 e2e
  已透传并落到 device.log（本窗实测）。R117 集成已修正文案（p4_queue 仍不透传；工具仍 host-only）。

### 3.7 健康、持锁与清理

- 每次 e2e 通过 `su -c "{ flock -x 0; … } 0< /data/local/tmp/fsr4_npu/.devlock"` 串行执行；
  四次顺序调用，未并发占用设备；无 `--runner-reuse`/`--runner-frames`/`--runner-reuse-stream`。
- 运行后（`logs/health_post_run.txt`，21:58:36）：boot_id 仍 `26dedf3e-08ea-45fa-84f7-a615a0c1101a`、
  uptime 929293.38、root 正常、`.devlock` 存在、无残留 xmnpu/flock 进程；推送后的设备端 R1c
  runner sha 复核为 `e3fd69a2…`，既有两份 runner 仍 `6cccfb7a…`。
- 清理（`logs/health_post_cleanup2.txt`，21:58:41）：删除
  `/data/local/tmp/fsr4_npu/xmnpu/m1_e2e_perf_ab_mnist_r2`（含 base_warm/base_timed/opt_warm/opt_timed），
  `rm_rc=0`，随后确认 “No such file or directory”；`m1_e2e/mnist` 与既有 runner 保持未改；
  boot_id 不变、uptime 929298.15、root 正常、无残留进程。未写 freq/thermal 节点、未写系统分区/库、
  未重启；未访问/上传用户数据。

## 4. 与 Q31 主机数据及第一窗对照

- 主机：plan sha/字节、模型/golden/输入 sha、IR 计数、local max_abs `0.005829215049743652`/max_ulp 10/
  fail_count 0、guard 计数与 Q31 完全一致；compile/interpret 耗时同量级（本轮 48.3–52.1 / 3.3–4.0 ms
  vs Q31 121.41–46.59 / 3.088–3.222 ms；不同次 host jitter）。第一窗 host wall 817/898 ms。
- 设备：第一窗无设备耗时（runner 未知 `--timing` 立即失败）；第二窗四次均成功，TIMING total_ms
  35.743/38.963/37.157/36.902，device elapsed 0.125–0.138 s；两臂计划、输入、输出哈希完全一致。
- 旧/新 runner：旧默认 sha `6cccfb7a…` 无 `--timing`；本窗指定 R1c sha `e3fd69a2…` 有 `--timing`。
  方案 A 未覆盖默认 `tools/npu/out` 或远端既有 runner（复核 sha 不变）。

## 5. 协议有效性结论

- **通过（范围限于本协议的 mnist f16 base vs base）**：`--runner` 指定 host runner 的 staging
  链路可用；`flock`+`timeout` 持锁执行成功；`--runner-timing` → 设备 `--timing` → device.log 中
  TIMING JSON 可用；输出回传/误差门/哈希证据一致；TIMING 可被既有 `xmnpu_perf_ab.py` 解析配对
  （`not_evaluated` 属预期，因未给门禁阈值）。
- **仍需注意**：当前默认 runner 对 `--runner-timing` 不兼容，协议运行必须显式选择 timing-capable
  runner 并记录 sha；e2e 报告不内嵌 TIMING 解析结果，配对依赖 device.log 提取；单窗 n=1 仅验证
  数据链可复现，不作性能/回归判定。

## 6. 限制

- 仅 mnist f16、base vs base（同配置、优化关闭），每臂仅 1 warmup + 1 timed；未做多次重复/统计。
- 未执行 densenet121/googletest tileir off/on、未启用 reuse/frames/stream/quiet、未改编译器/guard。
- 不能据此宣称验收 3 PASS、性能无退化、所有模型通过或最终性能数值；未比较不同编译器优化。
- R1c 为既有历史二进制而非当前默认 `tools/npu/out`；其长期默认化/构建路径待 lead 决策。

## 7. 下一步建议（需 lead 批准）

1. 以本窗为协议基线，批准后再做 densenet121 / googletest 的 tileir off/on 单窗；每臂记录 runner
   sha、plan sha、输入/输出 sha、TIMING、device wall 与误差门，并保持串行持锁/超时/清理。
2. 若要形成验收 3 性能结论，需要显式门禁阈值、≥N 次重复（含 warmup 策略与 cold/warm 定义）及
   预先声明的统计口径；本工具不设默认阈值。
3. 文档/工具小改进（非本任务范围）：明确“`--runner-timing` 需 timing-capable runner，默认
   `tools/npu/out/xmnpu_kgraph_run` 旧基线不支持”；修正 `xmnpu_perf_ab.py` 中“e2e 不透传
   --timing”的旧文案；可选让 e2e 将 TIMING 结构化写入 report 或由配对工具直接读取 device.log。

## 8. 证据（worktree ignored，不提交）

根目录：`artifacts/xmnpu/perf_ab_mnist/`；全量清单 `EVIDENCE_SHA256SUMS.txt`（273 行，5.4M，
sha256 `56e8b3961afc93ebcfbae43c793951a77f59ffa28f34eaffaba8a2fe77ac873a`）。关键文件：

| 证据 | sha256 |
|---|---|
| 第一窗 `runs/base_warm/mnist/device/device.log` | `7460461bd5aaa538bf45fcd66ff3b6dd9727e2aace24d8970a36c0f8ce788a58` |
| 第二窗 `logs/health_pre2.txt` | `466647b75fb635864dee8dfdf50894d867de94293c0f69ada555550e3f7ba048` |
| 第二窗 `logs/health_post_run.txt` | `de952640b6248e586c49e0a8ada24483a52cce171a94875a91ccdac715a269fb` |
| 第二窗 `logs/health_post_cleanup2.txt` | `5f523154363d263af4da296601d01d53f04aac343a09e785fd365fbfb39e4604` |
| `runs/r1c_base_warm/mnist/device/device.log` | `5b3a4c239ef1654c8afb0168f5a60cbd3f285cb967b6eaa19a1696de9e27ac8d` |
| `runs/r1c_base_timed/mnist/device/device.log` | `468086fbe6ac4a3011ed67ef33b67d70d4dc3e107f5952a0bd35f61c9f732bd4` |
| `runs/r1c_opt_warm/mnist/device/device.log` | `cfc16f3eb1d54e707feda69d51e749bf3d57267cb941ad31232990ff159ab0b3` |
| `runs/r1c_opt_timed/mnist/device/device.log` | `870539f8856b1dc31c83a79053d8367d57adcbcd7408dc1305d832028aef2e74` |
| `reports/r1c_four_run_summary.json` | `33f4dfacb5d1e06b222ed9d9d1f5e5bbbd4453c1fa41b64332e9e38812a3318b` |
| `reports/perf_ab/mnist_base_vs_base_timed.json` | `9dc53f61be4f1b41f387ecdb88c75b199bd8e829a1aba8f75bd3d010cd436c98` |
| `reports/perf_ab/timing_base_timed.jsonl` | `b0cfcdba07c244e31d4a1289c6adf844221ff41bc2537e675b76168b9e40ae5b` |
| `reports/perf_ab/timing_opt_timed.jsonl` | `81c9fa70af79ce4ce5cc14c74ad1f9303808af0f2b565fff8144b478e294d578` |

四次 e2e 的 host 命令副本在 `logs/r1c_*.cmd`，退出码在 `logs/r1c_*.rc`，stdout/stderr 在
`logs/r1c_*.json` / `logs/r1c_*.err`；完整 report 在 `runs/r1c_*/mnist/report.json`，证据文件目录
含 plan/输入/const/ELF/manifest/output。临时只读 symlink 用后清理；提交仅包含本笔记。
