# P3 性能与内存基线（`notes/xmnpu-p3-bench.md`）

> task-96 · tree `tree-2cd485ec1476b647` · 2026-12-22 · kc-p3
> 口径：本地/离线可复现数据 + 已由 lead 批准窗口执行的真机数据（960x544 / 1920x1080 FSR4 4.0.2 full）；
> **task-96 IO/常驻优化（`--pool-in-files`/`--io-cache`/`--pull-tar`）已于 2026-12-22 lead 批准窗口完成真机 A/B**
> （960x544 与 1920x1080 各 legacy/opt_cold/opt_warm，报告 `models/reports/p3_fsr4_io_bench.json`，输出 14/14 逐位一致）；
> task-104（2026-12-22 晚）：写覆盖证明修复后，默认 `--memplan` 达 **6093.2→1482.3 MB（-75.7%，4.11×）**，
> `--memplan-regions` 成为兼容别名（同 plan），见 §1.1 与 `notes/xmnpu-p3-memory.md` §3.8；旧 regions 真机抽验 FAIL 记录保留于 §4/§3.7.4，
> 新实现真机抽验（mnist/mobilenetv2/densenet121 base vs `--memplan`）已通过 6/6 device 运行（`models/reports/p3_memplan_spotcheck_2.json`）。
> 配套：`notes/xmnpu-p3-memory.md` §3.6–§3.7、`notes/xmnpu-fsr402-full-chain.md` §11.5、
> `models/reports/p3_memory_summary.json`、`models/reports/p3_bench_io.json`、`models/reports/p3_fsr4_1080p_device_3.json`、
> `models/reports/p3_fsr4_io_bench.json`。

## 1. 内存基线：15 个 M1 模型 top-level `buf` 字节（task-96 时点，已被 §1.1 取代）

来源：`/tmp/kc_p3_run/regions_survey.json`（`tools/xmnpu_memplan.py --all-m1` / survey 脚本，host-only，2026-12-22）。
`default` 为 `--memplan`，`regions` 为 `--memplan-regions`；`plan 文本` 为 def→regions；`elapsed` 为 survey 单模型耗时（s）。

| 模型 | 原始 top buf MB | memplan MB (%) | regions MB (%) | plan 文本 def→regions MB | edge 行 原→regions | order/reuse edges | elapsed s |
|---|---:|---:|---:|---:|---:|---:|---:|
| candy | 1142.0 | 841.8 (-26.3%) | 99.7 (-91.3%) | 11.17→12.89 | 26,861→78,020 | 1,502 / 49,657 | 4.30 |
| mosaic | 1142.0 | 841.8 (-26.3%) | 99.7 (-91.3%) | 11.17→12.89 | 26,861→78,020 | 1,502 / 49,657 | 3.54 |
| googlenet | 761.1 | 158.0 (-79.2%) | 69.2 (-90.9%) | 3.24→3.80 | 6,358→22,634 | 326 / 15,950 | 1.12 |
| inceptionv1 | 730.8 | 151.1 (-79.3%) | 67.3 (-90.8%) | 3.06→3.55 | 6,067→20,712 | 356 / 14,289 | 1.06 |
| densenet121 | 677.5 | 392.4 (-42.1%) | 223.0 (-67.1%) | 4.45→5.14 | 8,450→29,202 | 120 / 20,632 | 3.25 |
| efficientnet_lite4 | 520.4 | 422.0 (-18.9%) | 197.2 (-62.1%) | 31.62→35.17 | 43,580→138,766 | 3,667 / 91,519 | 10.48 |
| tinyyolov2 | 257.8 | 167.3 (-35.1%) | 115.2 (-55.3%) | 7.85→8.75 | 16,714→48,508 | 4,360 / 27,434 | 3.36 |
| mobilenetv2 | 257.0 | 221.0 (-14.0%) | 132.8 (-48.3%) | 7.07→7.75 | 13,179→34,243 | 1,271 / 19,793 | 2.96 |
| resnet18_v2 | 158.8 | 108.7 (-31.6%) | 63.5 (-60.0%) | 2.27→2.48 | 3,772→9,372 | 162 / 5,438 | 1.03 |
| super_resolution | 145.2 | 125.1 (-13.8%) | 41.4 (-71.5%) | 3.24→3.65 | 7,286→18,596 | 4 / 11,306 | 0.86 |
| squeezenet11 | 96.7 | 57.6 (-40.4%) | 19.9 (-79.4%) | 1.45→1.63 | 2,570→7,965 | 39 / 5,356 | 0.37 |
| ultraface_rfb320 | 88.6 | 67.9 (-23.3%) | 28.6 (-67.7%) | 1.00→1.15 | 2,301→6,896 | 42 / 4,553 | 0.40 |
| shufflenetv2 | 72.9 | 62.8 (-13.9%) | 28.2 (-61.4%) | 2.91→3.33 | 10,461→23,266 | 39 / 12,766 | 0.94 |
| emotion_ferplus | 41.8 | 33.4 (-20.2%) | 24.8 (-40.6%) | 0.64→0.68 | 1,060→2,437 | 35 / 1,342 | 0.57 |
| mnist | 0.7 | 0.4 (-45.8%) | 0.3 (-57.0%) | 0.03→0.03 | 59→138 | 0 / 79 | 0.01 |
| **合计** | **6093.2** | **3651.4 (-40.1%, 1.67×)** | **1210.8 (-80.1%, 5.03×)** | **91.2→102.9 (+12.8%)** | — | — | — |

- 结论：默认 `--memplan` 已达 1.67×（距 2× 目标尚差 1.20×）；`--memplan-regions` 达 **5.03×**（远 ≥2×），
  且 15/15 模型 base vs regions 本地 e2e 逐位一致（`/tmp/kc_p3_run/reg_e2e_all.json`，合计约 180s）。
- 代价：plan 文本 +12.8%、edge 行数约 3.1×；未证明 buffer（efficientnet 1,247、densenet 139、candy 136 等）仍 top-level pin。
- 编译耗时（passes/memplan 等）见 `models/reports/p3_compare_queue.json` 与 `notes/xmnpu-p3-passes.md` / `xmnpu-p3-memory.md`；
  passes/memplan 默认关闭，不改变默认 plan sha（`models/reports/p3_plan_manifest.json`）。

### 1.1 task-104 修复后默认 `--memplan` 基线（2026-12-22 21:38，host-only）

来源 `/tmp/kc_p3_run/survey_t104_final.py` → `survey_t104_final.json`；精确 kernel 读写几何 + fail-closed 写覆盖证明始终开启，
`--memplan-regions` 为兼容别名（同 plan）。15 模型合计 **6093.2 → 1482.3 MB（-75.7%，4.11×）**，15/15 本地 e2e 逐位一致。

| 模型 | before MB | after MB | saved | plan MB（后） | edges 前→后 |
|---|---:|---:|---:|---:|---:|
| candy | 1142.0 | 115.4 | 89.9% | 12.86 | 26861→76945 |
| mosaic | 1142.0 | 115.4 | 89.9% | 12.86 | 26861→76945 |
| googlenet | 761.1 | 98.1 | 87.1% | 3.67 | 6358→19550 |
| inceptionv1 | 730.8 | 108.7 | 85.1% | 3.45 | 6067→18681 |
| densenet121 | 677.5 | 269.1 | 60.3% | 4.92 | 8450→23000 |
| efficientnet_lite4 | 520.4 | 233.8 | 55.1% | 34.54 | 43580→115742 |
| tinyyolov2 | 257.8 | 126.8 | 50.8% | 8.53 | 16714→42592 |
| mobilenetv2 | 257.0 | 142.3 | 44.6% | 7.73 | 13179→33455 |
| resnet18_v2 | 158.8 | 69.2 | 56.4% | 2.46 | 3772→9087 |
| super_resolution | 145.2 | 70.9 | 51.2% | 3.53 | 7286→14954 |
| squeezenet11 | 96.7 | 36.5 | 62.3% | 1.58 | 2570→7350 |
| ultraface_rfb320 | 88.6 | 36.1 | 59.3% | 1.12 | 2301→6227 |
| shufflenetv2 | 72.9 | 33.6 | 53.9% | 3.31 | 10461→22703 |
| emotion_ferplus | 41.8 | 25.9 | 38.1% | 0.68 | 1060→2395 |
| mnist | 0.7 | 0.4 | 33.1% | 0.030 | 59→104 |
| **合计** | **6093.2** | **1482.3 (-75.7%, 4.11×)** | — | — | — |

代价：plan 文本约 +3–10%（edge 2.4–3×）；未证明 TEMP 以 `needs_fresh:<reason>` 钉顶层（candy/mosaic 975、squeezenet11 179、
efficientnet 74、googlenet/inceptionv1 51、mobilenetv2 50、mnist 14 等，均为 gather/conv slack 越界读）。详见
`notes/xmnpu-p3-memory.md` §3.8。

## 2. FSR4 4.0.2 full 真机基线（2026-12-22，已执行并 PASS）

| shape | plan sha | plan 字节 | 分段 | instantiate | launch | device 总耗时 | 输出比对 |
|---|---|---:|---:|---:|---:|---:|---|
| 960x544 | `79185970…`（unpacked）/ `1952a35b…`（packed，14 pools） | 22,010,377（unpacked）/22,262,534（packed） | 12（auto） | 8,501.9 ms | 2,371.1 ms | 88.9 s | 14/14 device==host==ref 0 mismatch，all_zero=True |
| 1920x1080 | `c1d510984daac1e20a62c23a33e9578089d7a7d8bb0d30e075cd97d0e36363bc`（packed；unpacked `d446249a…`） | 118,404,990（packed）/117,161,980（unpacked） | 62（auto，`--split-nodes 3000 --no-inspect`） | 25,082.5 ms | 10,991.1 ms | 167.9 s | 14/14 逐位 0 mismatch，declared=ref+4096 且 tail_zero，all_zero=True |

- 来源：`models/reports/p3_fsr4_1080p_device_3.{json,md}`、`models/reports/evidence/p3_fsr4_1080p_20261222_141654/`
  （device.log 71.7MB、in_list 2.5MB、out_list、sha256sums）；960x544 见 `artifacts/xmnpu/fsr402_full/results.json['960x544']`、
  `tmp/960x544/device.log`；健康检查 preflight/post_check ok（boot_id `26dedf3e-08ea-45fa-84f7-a615a0c1101a` 不变，
  MemAvailable 8.97→9.15GB，/data free 182GB，root uid=0，devlock 持有）。
- 1080p 首跑失败（13:01）的失配根因（row-chunk 同名碰撞）与修复记录见 `notes/xmnpu-p3-memory.md` §3.6、
  `notes/xmnpu-fsr402-full-chain.md` §11；修复后 1080p/960x544 均通过，旧失败报告 `p3_fsr4_1080p_device_2.*` 保留未覆盖。
- 运行环境：设备仅 KernelSU root、BL 锁定；`/data/local/tmp/fsr4_npu` 为唯一设备写目录；`.devlock` flock + timeout；
  单次 1080p 运行约 168s（含 62 段），设备日志无错误、无重启。

### 2.1 IO/加载/回传真机 A/B（2026-12-22 17:40–18:07，lead 批准窗口，串行）

同一 packed plan（960x544 sha `1952a35b…`，1080p sha `c1d51098…`），仅 IO 路径不同：
`legacy` = `--pack-in-buffers` 逐成员 hex staging + 逐文件 pull；`opt` = `+ --pool-in-files --io-cache --pull-tar`；
`opt_cold` 先清设备 `io_cache`，`opt_warm` 复用 cache。来源：`models/reports/p3_fsr4_io_bench.json`
（schema `xmnpu.p3.fsr4_io_bench.v1`，status pass；两阶段窗口合并：legacy 来自 17:40 运行，opt 来自修复 shell 引号后 17:58 重跑；
首轮 cache 回退数据归档于 `models/reports/evidence/p3_fsr4_io_bench_20261222_174059/report_cachefallback.json`）。

| shape | variant | wall s | stage s | runner s | pull s | 上传字节（cache tar） | instantiate ms | launch ms | 输出 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| 960x544 | legacy | 46.7 | 10.270 | 22.584 | 0.714 | 441,169,920（hex 12,871 文件） | 4361.3 | 2374.4 | 14/14 0 mismatch |
| 960x544 | opt_cold | 45.2 | 12.203 | 18.839 | 0.589 | 442,695,680（cache 442,671,104；14 pools） | 4348.1 | 2364.1 | 14/14 0 mismatch |
| 960x544 | opt_warm | **36.7** | **4.689** | **18.106** | 0.621 | **0**（cache 复用 14/14） | 4196.4 | 2361.0 | 14/14 0 mismatch |
| 1920x1080 | legacy | 260.7 | 42.902 | 145.110 | 1.788 | 1,823,272,960（hex 63,110 文件） | 25629.7 | 10980.0 | 14/14 0 mismatch |
| 1920x1080 | opt_cold | 226.9 | 47.865 | 105.068 | 1.807 | 1,841,500,160（cache 1,841,414,144；55 pools） | 25448.9 | 11012.2 | 14/14 0 mismatch |
| 1920x1080 | opt_warm | **196.2** | **19.162** | **103.987** | 1.779 | **0**（cache 复用 55/55） | 25603.1 | 11024.1 | 14/14 0 mismatch |

- **opt_warm vs legacy**：wall 960x544 46.7→36.7s（-21.4%）、1080p 260.7→196.2s（-24.7%）；
  stage 10.27→4.69s（-54.3%）/42.90→19.16s（-55.3%）；runner 22.58→18.11s（-19.8%）/145.11→103.99s（-28.3%）；
  pull 基本持平（0.714→0.621s / 1.788→1.779s，输出 25.6MB/101.7MB 传输主导，tar 只省 adb 往返）；
  upload 1.82GB→0（warm）/1.84GB 仅首次（cold）。
- **opt_cold vs legacy**：wall 45.2s（-3.2%）/226.9s（-13.0%）；cold stage 略高（+18.8%/+11.6%）因 pool 载荷
  442.7MB/1.841GB 比 hex 420.9MB/1.723GB 多 ~6.9% 对齐 slack 且只上传一次；之后 warm 命中即 0 上传。
- instantiate/launch 三变体在噪声内不变（960 4.2–4.4s / 2.36–2.37s；1080 25.45–25.63s / 10.98–11.02s）：IO 路径不改 NPU 计算，
  收益来自 staging 与 runner 输入文件加载（55/14 pool 文件 vs 63,110/12,871 hex 文件）。
- 全部变体 14/14 输出逐位一致（`outputs_equal=true`、mismatch 0、all_zero=true）；每次前后健康检查 ok，
  boot_id `26dedf3e-08ea-45fa-84f7-a615a0c1101a` 不变，无重启/无异常。证据：
  `models/reports/evidence/p3_fsr4_io_bench_20261222_174059/`（legacy + 首轮 cache 回退归档）、
  `models/reports/evidence/p3_fsr4_io_bench_20261222_175847/`（opt 重跑）。
- **关键修复**：首轮 opt cold/warm 因 `su -c "..."` 双引号在设备外层 shell 提前展开 `$?`/`$rc`/`$f`，
  出现 `CACHE_TAR_RC=` 与空目录列表，cache 回退 legacy（首轮 opt 数值被 17:58 重跑取代）；
  已改单引号 `su -c '...'` 脚本（`_device_cache_sizes`/`_prepare_device_cache`）并加单测
  `test_fsr4_cache_shell_quoting`（p3_compare 现 17/17）。
- 剩余空间：opt_warm 1080p stage 仍 19.2s（plan ELF 推送 + cache 列目录），可后续做 plan/ELF 缓存；
  `--batch` 已在 64x40 冒烟 PASS（`models/reports/p3_batch_64x40_smoke.json`），960/1080p 单 plan 仅 1 job，
  batch 收益在多 plan/多轮窗口，未纳入本次 A/B。

## 3. IO/加载/回传优化（task-96，离线测量 + 真机 A/B）

### 3.1 in-file 去重（`--io-cache`）

来源：`/tmp/kc_p3_run/dedup_stats.py`（`evaluate_compile_only` 同源构建 + `GC.compile_graph` + `GC.pack_arena` + sha256 payload），
结果 `/tmp/kc_p3_run/dedup_stats.json`。

| shape | 未打包 in 文件数 | 未打包 in 字节 | 唯一文件数 | 唯一字节 | 重复文件数 | 重复字节 | 文件倍数 | 字节倍数 | sha256 去重耗时 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1920x1080 | 63,110 | 1,722,677,712 | 446 | 72,749,544 | 62,664 | 1,649,928,168 | 141.5× | 23.68× | 5.93 s |
| 960x544 | 12,871 | 420,908,832 | 412 | 59,543,872 | 12,459 | 361,364,960 | 31.24× | 7.07× | 1.41 s |

- 含义：`--io-cache` 首次上传从 1.72GB→72.7MB（1080p）/420.9MB→59.5MB（960x544），重复运行命中 cache 后为 0 上传；
  staging 文件数 63,110→446（或与 pool 组合为 55 个 pool 文件，见下）。

### 3.2 `--pool-in-files`（pack_in 池文件）

| shape | in 文件/`in_list` 条目 | pool 数 | pool 总字节 | packed plan 字节 | 说明 |
|---|---:|---:|---:|---:|---|
| 1920x1080 | 63,110→**55** | 55 | 1,841,414,144 | 118,404,990 | stage-only 实测 `hex_files=in_list_entries=55`、`pool_bytes_verified=True`、plan sha c1d51098… |
| 960x544 | 12,871→**14** | 14 | 442,671,104 | 22,262,534 | packed plan 已真机 PASS（14/14） |
| 64x40（smoke） | 855→**1** | 1 | — | 1,320,350（packed） | top buf 871→17、subbuf 2,640→3,495、bytes 1,304,957→1,320,350 |

- 收益：1080p 每次 staging 少写 63,055 个文件、in_list 从 2.5MB/63,110 行降到 55 行；设备侧少 63,055 次 `--in-file` 读取；
  代价：pool 对齐 slack（packed plan +1.24MB，+6.9% in 字节；`pack_in` 报告 `slack_bytes`/`alignment_slack_bytes` 可查）。
- 1080p stage-only（pool+io_cache+pull_tar）：`device_access=False`，`cache_plan` 55/55 unique，pull 目标 14 文件→1 tar。

### 3.3 `--pull-tar` 与 `--batch` 常驻 runner

- `--pull-tar`：输出 14 个 `out_pNN.bin` 由设备端 `tar -cf outputs.tar` + 单次 `adb pull` + 主机解包，减少 13 次 adb pull
  往返；失败自动回退逐文件（`pull_fallback_reason`）。真机 A/B 中 pull 0.714→0.621s（960）/1.788→1.779s（1080），
  因输出字节（25.6MB/101.7MB）传输主导，收益有限但无回归、无回退。
- `--batch FILE`：单进程单 `rt_init`，逐 job 复用已加载模块缓存、job 间释放 buffer；适合同一窗口内连续跑多 plan/
  多 shape（如 960x544 + 1080p + 回归队列）或多轮 A/B，避免重复 `rt_init`/模块加载；单 job 输出与单次 `run_plan`
  一致，默认非 batch 路径不变。已交叉编译（aarch64，179,896B）；2026-12-22 16:21 真机 64x40 最小冒烟 PASS
  （3 jobs 单 Rt、`BATCH_JOB_OK 0/1/2`、`BATCH_DONE jobs=3`、job2 warm 1.0s vs cold 3.5s、输出与逐次运行逐位一致，
  报告 `models/reports/p3_batch_64x40_smoke.json`）；960/1080p 单 plan 每 shape 仅 1 job，batch 收益在多 plan/多轮窗口，
  本次未纳入 960/1080p A/B（单 job 行为与 `run_plan` 等价）。
- 真机 A/B 已完成（§2.1，报告 `models/reports/p3_fsr4_io_bench.json`）；`--pool-in-files --io-cache --pull-tar`
  在 960x544 与 1080p 均 PASS，输出与 legacy 逐位一致；未覆盖旧报告 `p3_fsr4_1080p_device_3.*` 与 `results.json`。

### 3.4 runner R0 可观测性（task-110，2026-12-22，host 验证，未触设备）

- `tools/npu/src/xmnpu_kgraph_run.cpp` 新增 opt-in `--timing`/`--quiet`，默认路径与旧 runner 语义等价
  （地址/耗时归一化后逐行相等）：
  - `--timing`：plan（及 batch 每 job）结束输出 `TIMING {json}`（schema `xmnpu.runner.timing.v1`），阶段
    `plan_parse/build/instantiate/input_load/launch/stream_sync/device_sync/post_fnv/dump/write/graph_destroy/
    buffer_free/mod_unload/alloc/alloc_init/module_load/inspect` 毫秒 + counters（nodes/edges/bufs/segments/
    inst_calls/launch_calls/alloc_bytes/fnv_buffers/out_bytes 等）；batch 末尾另输出 `BATCH_TIMING`。
  - `--quiet`：抑制 node/addnode/deps/alloc/graph/instantiate/buf fnv/elf/module 成功日志，保留 `plan:`、
    `graph-launch`、`wrote`、错误与 `RUNNER_EXIT`；跳过全量 post-run fnv/changed 扫描（打印 skipped 摘要，
    `--timing` 中 `fnv_skipped=1`）。默认输出与旧源码 host 二进制在默认/`--iters 2`/`--split-nodes 1`/
    `--dump out:8`/`--clobber-after-add`/`--chain`/`--no-inspect`/`--verbose` 下归一化全部相等。
- 主机测试：`tools/mlvenv/bin/python tools/test_xmnpu_kgraph_runner_cli.py` **7/7 PASS**（mock libxnumd +
  host runner + 2 节点 plan；覆盖默认/--timing/--quiet/--quiet --timing/--iters 2/batch/--help；默认与
  timing 输出除 TIMING 行外归一化相等；quiet 无 node/alloc/graph/buf 行；batch job2 mod_loads=0）。
- 二进制/备份：旧 `artifacts/xmnpu/p3fusion/xmnpu_kgraph_run_old_6cccfb7a`（179,896B，sha256
  `6cccfb7a793bb13130bb0d677662bb0c5d35f2ced6a30366e5c13cfad6713986`）；新交叉编译
  `artifacts/xmnpu/p3fusion/xmnpu_kgraph_run_r0`（AArch64 PIE，189,504B，sha256
  `2302b996521c4bd4cdbfa992c89faa6499866e52b8464f85889f2d527da1fbc0`；构建命令见
  `notes/xmnpu-p3-fusion-next.md` §3）。`tools/npu/out/xmnpu_kgraph_run` 未覆盖。
- 真机 A/B 待 lead 批准窗口（尚未执行）：持 `.devlock`、timeout、健康检查；最小命令在
  `--in-list/--out-list/--split-nodes 3000 --no-inspect` 基础上加 `--timing [--quiet]`，预期与默认输出逐位一致、
  得到 instantiate/launch/残余的实测归因；回滚为 push 回旧二进制备份（仅 `/data/local/tmp/fsr4_npu`，不写系统分区）。
  R1 常驻 runner 已由 task-112 离线实现（2026-12-22 22:34）：`--reuse N`/`--serve N` 显式 opt-in
  （与 `--batch` 互斥、要求 `--iters 1`），段句柄/buffer/alias/模块跨帧持有，每帧重置 init/重读输入/
  launch+sync/写回，输出 `FRAME_TIMING`（`xmnpu.runner.frame_timing.v1`）与 `REUSE_TIMING`
  （`xmnpu.runner.reuse_timing.v1`）；host mock 测试 **12/12 PASS**（原 7 + R1 5，覆盖逐位一致、
  第 2 帧 `inst_calls=0/mod_loads=0/alloc_calls=0`、split 多段、quiet、失败清理、选项冲突）；
  交叉编译 `artifacts/xmnpu/p3fusion/xmnpu_kgraph_run_r1`（221,992B，sha256 `5d80c232…`），旧
  `tools/npu/out/xmnpu_kgraph_run` 与 R0 二进制未覆盖；**未触设备**，真机多帧窗口计划见
  `notes/xmnpu-p3-runner-r1.md` §4（待 lead 审核批准）。设计原文与 R0 新基线仍在
  `notes/xmnpu-p3-fusion-next.md` §2.4/§2.6。

## 4. 测试与回归证据（2026-12-22）

- QA `artifacts/xmnpu/qa/run_local_tests.py`：**26/26 PASS，41.1s**（含 fsr402_full 22.41s、fsr402_fast 37.85s 子项）。
- guard **184/184**（22:45 复跑）；preflight **60/60**；compile **28/28**；passes **24/24**；memplan **37/37（57.20s，task-104 后）**；
  p3_compare **17/17（17.29s）**；p3_compat **5/5**；ir **34/34**；lowering **99/99**；
  autosplit **16/16**；conv_guard **11/11**；fsr402_chunks **5/5**；fsr402_full 本地全过；
  runner CLI **12/12**（task-112 后；R0 7 + R1 5）。
- `test_xmnpu_fsr402_full.py` 默认本地全通过（64x40 bits c2e8670c422a5b89；320x240 bits df2f33b7d7790e7f；
  320x240_full nodes=4133 inputs=188 plan=2,536,626B arena_total=83.6MB；compile_only 64x40 plan=1,350,186B hex_files=871）。
- 15 模型 base vs 新默认 memplan 本地 e2e（task-104）：**15/15 ok、bitwise_equal=True、compare_pass=[True,True]、
  device_ran=False**（`/tmp/kc_p3_run/t104_e2e_all.json`，合计 212.8s；旧 regions 对照 `reg_e2e_all.json` 保留）。
- 2026-12-22 IO A/B 后新增 `test_fsr4_cache_shell_quoting`（单引号 `su -c` 回归）；p3_compare 全量重跑 **17/17**。
- 真机记录：旧实验 regions 抽验 mnist PASS / mobilenetv2 FAIL（431/1000 元素、max_abs 0.3743）→ fail-stop，densenet121 未跑；
  报告 `models/reports/p3_regions_spotcheck.json`（历史失败记录）；task-104 精确几何修复后的新默认/新证明真机抽验已通过
  6/6 device 运行（base vs `--memplan` 输出逐位一致，mnist/mobilenetv2/densenet121，rc=0，boot_id 不变；
  报告 `models/reports/p3_memplan_spotcheck_2.json`，证据 `models/reports/evidence/p3_memplan_20261222_221209/`；
  详见 `notes/xmnpu-p3-memory.md` §3.7.4/§3.8/§3.8.1）。
  IO A/B（§2.1）6 次运行全部 PASS、14/14 逐位一致、健康检查 ok。
- 说明：2026-12-22 15:57 期间 `xmnpu_guard.py` 曾因 `TMA_LOOP_V2A_PLAN_SHA256` 定义顺序导致 import NameError
  （kc-guard2 正在编辑，影响 autosplit/lowering 两个测试临时失败）；kc-guard2 修复后 autosplit 16/16、lowering 99/99 复测通过。

## 5. 复现命令

```bash
cd "/vol1/1000/DeepSeek 工作区/小米Pad项目"

# 15 模型默认 memplan survey（离线；task-104 最终版）
tools/mlvenv/bin/python /tmp/kc_p3_run/survey_t104_final.py
tools/mlvenv/bin/python /tmp/kc_p3_run/t104_e2e_all.py   # 15 模型 base vs 默认 memplan local e2e 逐位
tools/mlvenv/bin/python tools/xmnpu_memplan.py --all-m1 --json --out-json /tmp/memplan_all_m1.json
# （旧 regions 对照脚本 /tmp/kc_p3_run/reg_survey.py、reg_e2e_all.py 保留；--memplan-regions 现为兼容别名）

# 内存/IO 去重统计
tools/mlvenv/bin/python /tmp/kc_p3_run/dedup_stats.py

# FSR4 staging 演练（不触设备）
tools/mlvenv/bin/python tools/xmnpu_fsr402_full.py --device-verify-1080p --stage-only
tools/mlvenv/bin/python tools/xmnpu_fsr402_full.py --device-verify-1080p --stage-only \
  --pool-in-files --io-cache --pull-tar

# 测试
tools/mlvenv/bin/python tools/test_xmnpu_memplan.py          # 37/37
tools/mlvenv/bin/python tools/test_xmnpu_p3_compare.py       # 17/17
tools/mlvenv/bin/python tools/test_xmnpu_fsr402_chunks.py    # 5/5（--full 6/6）
tools/mlvenv/bin/python tools/test_xmnpu_fsr402_full.py      # 本地默认全通过
tools/mlvenv/bin/python tools/test_xmnpu_kgraph_runner_cli.py # host 12/12（R0 7 + R1 5；task-110/112）
tools/mlvenv/bin/python artifacts/xmnpu/qa/run_local_tests.py # 26/26

# runner 交叉编译（aarch64，见 notes/xmnpu-runner.md；仅本地编译，不推设备）
NDK="/vol1/1000/DeepSeek 工作区/小米Pad项目/tools/android-ndk-r27c/toolchains/llvm/prebuilt/linux-x86_64/bin"
"$NDK/aarch64-linux-android35-clang++" -std=c++17 -O2 -Wall -Wextra \
  -fPIE -pie -Wl,--dynamic-linker=/system/bin/linker64 \
  -Wl,--allow-shlib-undefined -Wl,-rpath,/vendor/lib64:/system/lib64 \
  tools/npu/src/xmnpu_kgraph_run.cpp -ldl -o tools/npu/out/xmnpu_kgraph_run

# 真机 A/B 与抽验（仅 lead 批准窗口；串行持锁，见 xmnpu_fsr402_full.py --device-verify-1080p）
# 本次 A/B driver（/tmp/kc_p3_run/dev_window_io_ab.py，非仓库文件；已执行，日志 /tmp/kc_p3_run/dev_window_io_ab*.log）：
# tools/mlvenv/bin/python /tmp/kc_p3_run/dev_window_io_ab.py --variants legacy,opt_cold,opt_warm \
#   --report models/reports/p3_fsr4_io_bench.json
# 等价单命令：
# tools/mlvenv/bin/python tools/xmnpu_fsr402_full.py --verify --shape 960x544 --pool-in-files --io-cache --pull-tar
# tools/mlvenv/bin/python tools/xmnpu_fsr402_full.py --device-verify-1080p --pool-in-files --io-cache --pull-tar
```

*最终更新：2026-12-22 22:15（kc-p3，task-104；补 §3.8.1 真机抽验 6/6 PASS 与报告/证据路径）*
