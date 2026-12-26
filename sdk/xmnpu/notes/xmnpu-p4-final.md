# xmnpu 通用编译器 v1.0 — P4 最终汇总（15 模型真机、P3/P4 bench、队列证据）

> 更新时间：2026-12-22 16:56（Asia/Shanghai）；task-100 收尾。
> 数据来源：`models/reports/m1_<id>.json`（15 个 v1 f16 目标，当前均为 device PASS）、
> `models/reports/p4_device_bench_20261222_100852.json`、`models/reports/p3_*`、
> `models/reports/p4_device_20261222_100852.json`、`models/reports/p3_device_20261222_1134.json`。
> 已知限制与验收逐条对照见 `notes/xmnpu-v1-acceptance.md`（§1–§5，尤其 §3 已知限制清单）。

> **Round 92 校准（2026-12-26，仅主机/离线，不改历史证据）**：本文件正文为 2026-12-22 快照；当前计数口径以
> `models/models.json` 的 `device_pass_counts` 与 `notes/xmnpu-v1-acceptance.md` §0 为准：**真实模型真机通过 =
> 15 f16 + 2 int8 = 17**（mobile/shuffle 整模型 2026-12-23 已编译+真机 PASS，diff=0，`e2e_evidence_20261223`）；
> **5 个合成非 CNN 单列**（独立 f16 atol=rtol=0.02 设备门禁 5/5，不计入 17）；`tinyyolov3` 为非目标 local fail；
> 注册表 23 模型 = 15 + 2 + 5 + 1，device_pass 条目 22 = 17 + 5。正文中的 "15/18 模型设备 PASS"、"int8 compile/device
> pending（`E_INT8_COMPILE_NOTIMPL`）" 等旧表述已被本注取代；`m1_*_int8.json` 保留为历史 dry_run/fail 快照不改写。

## 0. 一页结论

- **15/15 个 v1 f16 目标模型真机 PASS**（含 M1 5/5：mnist、mobilenetv2、resnet18_v2、
  squeezenet11、super_resolution）；P4 设备队列 **15/15 PASS**（10:08:52–10:18:29，report
  `models/reports/p4_device_20261222_100852.json`），P3 设备队列 **12/12 PASS**
  （11:33:42–11:39:24，report `models/reports/p3_device_20261222_1134.json`，sha256
  `1a86ff53ba5e5ef2b69d19360b5edef9507ecb211b450273cf1c557264d5e288`）。
- 15 个 `m1_<id>.json` 当前全部 `mode=device`/`status=pass`/`device_fail_count=0`；`models/models.json`
  的 `e2e` 字段已与这 15 份报告逐项同步（`tile_backend`、`report_generated_at`、squeezenet11/
  resnet18_v2 的 `plan_node_count`/`split_nodes` 已补齐）。
- 剩余 3 个非 v1 f16 目标：`mobilenetv2_int8`、`shufflenetv2_int8` 为 P1-d semantic local PASS，
  compile/device pending（`E_INT8_COMPILE_NOTIMPL`）；`tinyyolov3` 因 Loop/NonMaxSuppression
  非 v1 目标而 local fail。15/18 模型设备 PASS，M1 gate 5/5。
- P3/P4 bench 报告已登记进 `models/reports/index.json` 的 `bench_reports`（schema
  `xmnpu.reports.bench.v1`，count=4；`report_counts` models=18、bench_reports=4、total=22）与
  `models/README.md` §8；`fsr4_bench.present` 已命中 `p3_fsr4_io_bench.json`（task-96 IO A/B，
  sha256 `e3c6b0fb…`）。`p3_fsr4_io_bench_opt.json` 为已合并的中间产物，不单独登记；
  `p3_regions_spotcheck.json` 记为 `known_failure_reports`（experimental regions，默认关闭，不计入 bench）。

## 1. 15 模型真机表（当前 m1 报告，plan sha / 误差 / 耗时）

口径：`max_abs`/`max_ulp`/`max_ulp_nonzero`/`fail` 为设备输出对 golden 的误差（f16 gate 为
`|a-b| <= atol + rtol*|ref|`，atol=rtol=0.02；`max_ulp` 为全元素诊断值，near-zero f16 会放大，
`max_ulp_nonzero` 为 `|ref|>=1e-3` 域）；`compile`/`local` 为最新 m1 报告的 host 耗时；
`inst`/`launch`/`run s`/`wall s` 来自 `p4_device_bench_20261222_100852.json`（`run s` 为 device steps
中 run 步墙钟，`wall s` 为该模型全部设备步骤含 push 的墙钟）。

| 模型 | tile | plan_sha256 | plan B | nodes / split | max_abs | ULP all / nonzero | fail | compile ms | local ms | inst ms | launch ms | run s | wall s |
|---|---|---|---:|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| mnist | off | `5c650c473905b449a04e03c9f709d9602274241a0437d5c2beac8123142393f4` | 26354 | 49 / 0 | 0.0048526525 | 10 / 10 | 0 | 16.25 | 3.299 | 6.988 | 1.615 | 0.163 | 0.712 |
| super_resolution | off | `baa804278ab745daf6bb05ad5639dc6e78329d2bfe17a2c6637f6e9b428d673d` | 3240726 | 6519 / 3000 | 0.0019354820 | 6455 / 942 | 0 | 182.57 | 837.319 | 789.325 | 119.551 | 3.184 | 7.425 |
| mobilenetv2 | off | `04a6102f86d88a1ba46113869675ca8d97157a1582e2c5566e4bd79f43185ce6` | 6862858 | 11380 / 3000 | 0.0403699875 | 15115 / 15115 | 0 | 1119.69 | 1852.342 | 1657.826 | 188.566 | 6.626 | 18.021 |
| squeezenet11 | off | `8629fa11a0993d732b19704990a037c3a0ddcbaf73be25ac4ce7f2f68d63bcde` | 1357014 | 2176 / 0 | 0.0191495419 | 121 / 61 | 0 | 206.39 | 441.718 | 153.753 | 49.215 | 1.195 | 4.243 |
| resnet18_v2 | off | `1c7db427d8212f93be8e46e668f99a00db20cd23fa41183b938d4ff4eac5d680` | 2197441 | 3242 / 0 | 0.0148277283 | 458 / 458 | 0 | 1539.65 | 646.094 | 432.010 | 61.321 | 1.910 | 6.734 |
| densenet121 | tileir | `74a6edaf405d79e080bca6569218669994bbc42fbafd5ea69339f7dc183c7833` | 4357751 | 8042 / 3000 | 0.0235452652 | 10554 / 1372 | 0 | 2035.25 | 2321.352 | 955.841 | 160.185 | 5.601 | 26.271 |
| emotion_ferplus | off | `feb347374a09e0f019387d03ac68b58f3d333289bf5201e502dee691c2300872` | 615429 | 937 / 0 | 0.0016530305 | 46 / 46 | 0 | 1128.26 | 238.153 | 92.043 | 15.252 | 0.677 | 3.555 |
| tinyyolov2 | off | `ba3db60e8170eb07d95cf0f6d91624f2a514dee5cfd4019cc2876041b0c0d2d3` | 7086632 | 12250 / 3000 | 0.0151500702 | 12367 / 12367 | 0 | 2210.86 | 3321.653 | 2625.868 | 198.622 | 11.934 | 110.893 |
| googlenet | tileir | `b89729e8766096dccc236d3f0dc7e982d0e9fb7b9f28a377b00245c4c950a995` | 3071933 | 5283 / 3000 | 0.0004986227 | 6 / 6 | 0 | 973.82 | 1739.565 | 697.928 | 188.221 | 4.382 | 11.809 |
| inceptionv1 | off | `9238118531d402093a2556efa156716c17d762b75636aa2bc08416a2a5da4f53` | 2899232 | 5002 / 3000 | 0.0002195686 | 5 / 5 | 0 | 1008.57 | 1330.744 | 435.967 | 174.490 | 3.209 | 12.259 |
| ultraface_rfb320 | off | `cfb7fb4fdb1ca544c34f0210ea440df71381e596948456314b13acc00f61f938` | 979993 | 1882 / 0 | 0.0008896589 | 507 / 145 | 0 | 179.08 | 312.262 | 215.913 | 62.527 | 1.139 | 5.331 |
| candy | off | `b17438ef52bb16b0f80fee2b3308ffd479300ea82c94cb954fcc60ce6c27677c` | 10912269 | 23262 / 3000 | 0.5656814575 | 20744 / 20744 | 0 | 802.08 | 3144.048 | 4031.740 | 722.814 | 16.512 | 34.634 |
| mosaic | off | `d47526afd83c8be951322ad2720f5a2ad669e73e6d9ccf749ba74a97441c7105` | 10912269 | 23262 / 3000 | 1.0439987183 | 21517 / 21517 | 0 | 756.98 | 3037.800 | 4142.620 | 721.008 | 16.402 | 35.272 |
| shufflenetv2 | off | `dca6d03becca49a4c9782c2e5c63b1a458fcd038b0f0a98ecb0229171add17d9` | 2896267 | 5997 / 3000 | 0.0353989601 | 921 / 921 | 0 | 461.09 | 653.836 | 763.198 | 187.989 | 2.926 | 7.174 |
| efficientnet_lite4 | off | `38d3cee17c5f8ba95eb675a513847599924f72d5cdf82571b526442d67559005` | 30676268 | 38606 / 3000 | 0.0004433170 | 20 / 17 | 0 | 4928.54 | 7460.194 | 8252.002 | 615.777 | 30.327 | 83.054 |

说明：`candy`/`mosaic` 的 max_abs（0.566/1.044）在声明容差 atol=0.6/rtol=0.02 下 fail_count=0，
非缺陷（详见 `notes/xmnpu-candy-mosaic-f16-tolerance.md`）；`max_ulp_nonzero` 对 `candy/mosaic/
mobilenetv2/tinyyolov2` 仍很大但不在 `--strict-ulp` 门禁内，属于已知 f16 累加边界（验收 §3.4）。
`plan_sha256` 完整值与 `models/reports/m1_<id>.json`、`models/models.json` 的 `e2e.plan_sha256` 一致。
`mobilenetv2` 当前 m1 报告 plan 为 `04a6102f…`（与 models.json 一致）；历史 `1c7db427` 仅用于
resnet18_v2，densenet121 tileir 为 `74a6edaf…`，googlenet tileir 为 `b89729e8…`。

## 2. P4 / P3 队列证据

- **P4 15/15**：`models/reports/p4_device_20261222_100852.json`（sha256
  `685ff6e8635aaf71e56e064c0f2346eb65b767b588f5ce3a4cd68d91863ae582`；started
  2026-12-22T10:08:52+08，ended 10:18:29，exit 0，models 15/15 device_pass，snapshot 475 files sha
  `e27e5145cd6ecac0…`，timeout 150，32 次 snapshot 检查均 unchanged，all_steps 367.387 s）；
  同批 bench `models/reports/p4_device_bench_20261222_100852.json`。队列过程与 15 模型冻结注册表见
  `notes/xmnpu-p4-device-queue.md`；离线 bench 汇总（较早 23:46 快照）见
  `models/reports/p4_bench.json` 与 `notes/xmnpu-p4-bench.md`。
- **P3 12/12**：`models/reports/p3_device_20261222_1134.json`（=results.json，sha256
  `1a86ff53ba5e5ef2b69d19360b5edef9507ecb211b450273cf1c557264d5e288`），11:33:42–11:39:24，
  exit 0；38/38 snapshot、38/38 health、boot_id `26dedf3e-08ea-45fa-84f7-a615a0c1101a` 未变。
  首次 11:23 队列 9 PASS 后 densenet121/opt 因漏传 `--allow-extended-device` 本地 blocked（未触
  NPU），失败报告 `p3_device_20261222_1123.json` 保留；修正测试 19/19 后第二次队列 12/12。
  偏差：densenet121/base 因主 m1 报告被外部 dry_run 覆盖，`P4_BASE_REFERENCE_UNAVAILABLE`，实际
  真机重跑 base 并 PASS（12 次真机，预期 11）。详见 `notes/xmnpu-p3-device-queue.md`。
- **M1 gate 5/5**：mnist、mobilenetv2、resnet18_v2、squeezenet11、super_resolution（均 device PASS，
  当前 m1 报告）。P4/P3 队列不覆盖 m1 报告内容，历史失败/本地快照另存 `m1_*_history_*.json`。

## 3. P3 / P4 bench 摘要

### 3.1 P3 内存 / IO / batch smoke（均已登记 index.json `bench_reports`）

- `models/reports/p3_memory_summary.json`（`xmnpu-p3-memory-summary-v1`，generated
  2026-12-22T16:08:21+0800，device_ran=false）：15 模型 buffer 总量 6,093,246,944 B →
  default memplan 3,651,401,780 B（-40.07%，1.67×）→ regions 1,210,768,212 B（-80.13%，5.03×）；
  plan 91,156,075 → 102,874,649 B（+12.86%）；local e2e regions 15 模型
  `all_bitwise_equal/all_base_ok/all_regions_ok=true`，total 180.0 s。
- `models/reports/p3_bench_io.json`（`xmnpu-p3-bench-io-v1`，generated 2026-12-22T16:08:21+0800，
  status 为离线测量 + 既有设备验证 FSR4 基线；IO/batch 优化尚未完整设备 A/B）：
  - 960x544：unpacked 22,010,377 B sha `79185970…` → packed 22,262,534 B sha `1952a35b…`，12 段，
    instantiate 8501.9 ms，launch 2371.1 ms，device_s 88.9，14/14 输出 0 mismatch；
  - 1920x1080：unpacked 117,161,980 B sha `d446249a…` → packed 118,404,990 B sha `c1d51098…`，
    62 段，instantiate 25082.5 ms，launch 10991.1 ms，device_s 167.9，14/14 输出 0 mismatch
    （`models/reports/p3_fsr4_1080p_device_3.json`，evidence
    `models/reports/evidence/p3_fsr4_1080p_20261222_141654/`）；
  - IO 去重：1080p 63,110 文件 / 1,722,677,712 B → 446 唯一文件 / 72,749,544 B（141.5×/23.68×）；
    960x544 12,871/420,908,832 → 412/59,543,872（31.24×/7.07×）；
  - pack-in：1080p 55 pools、1,841,414,144 B；960x544 14 pools；64x40 smoke 1 pool；
  - tests 全过：qa 26/26、guard 157/157、preflight 47/47、compile 28/28、passes 24/24、memplan
    36/36、p3_compare 16/16、p3_compat 5/5、ir 34/34、lowering 99/99、autosplit 16/16、
    conv_guard 11/11、fsr402_chunks 5/5。
- `models/reports/p3_batch_64x40_smoke.json`（`xmnpu.p3.batch64x40.smoke.v1`，run_ts
  `20261222_162116`，device_access=true，ok=true/pass）：nodes 1897，inputs 66，plan 1,304,957 B
  sha `00675eda6d3af1d5178bd93ffe43d5a01350787a9c3f675eb79e63ef4775994d`；in_files 855 /
  in_bytes 6,935,552；runner_s 2.01 / rc0；batch_job_ok 2、batch_done 1、batch_fail 0、
  passes 28、all_zero=true、job1_eq_job2=true；evidence
  `models/reports/evidence/p3_batch64x40_20261222_162116`。
- **FSR4 bench 与已知失败项（18:11 更新）**：`models/reports/p3_fsr4_io_bench.json`
  （`xmnpu.p3.fsr4_io_bench.v1`，task-96，sha256
  `e3c6b0fb4c98d25445f3688331865d0428dff6eb5c80e652c8255ae3af2a2ffa`，67,217 B，status=pass，
  ok=true，abort_reason=null，device_access=true，health_post ok，boot_id `26dedf3e-…` 未变），
  已登记进 index.json `bench_reports`（count=4，fsr4_bench.present）。`p3_fsr4_io_bench_opt.json`
  是中间产物，已合并且不单独登记。`models/reports/p3_regions_spotcheck.json`
  （`xmnpu.p3.regions_spotcheck.v1`，run_ts `20261222_162653`，device_access=true，ok=false/
  fail）abort_reason 为 `RuntimeError: regions device run failed: ok=False err=device output
  mismatch vs golden ...`；regions（`--memplan-regions`）为实验性、默认关闭，不纳入 bench，保留为
  `known_failure_reports`，说明见 `notes/xmnpu-p3-memory.md` §3.7.4；不改报告内容。

#### 3.1.1 FSR4 IO A/B（`p3_fsr4_io_bench.json`，task-96）

- 口径：960x544 与 1920x1080 各含 legacy / opt_cold / opt_warm 三变体；同一 packed plan、仅 IO 路径
  不同（legacy = `--pack-in-buffers` per-member hex staging + per-file pull；opt = `--pool-in-files
  --io-cache --pull-tar`）；14/14 输出逐位一致（`comparisons.outputs_equal=true`，mismatch 0，
  all_zero=true），health_post ok、boot_id 不变；两阶段窗口 run_ts
  `20261222_174059+20261222_175847`（started 2026-12-22T09:40:59Z，finished 10:07:20Z）。
- 960x544（plan sha `1952a35b…`，22,262,534 B，27,369 nodes，12 段）：legacy wall 46.7 s →
  opt_warm 36.7 s（-21.4%），stage 10.27→4.689 s，runner 22.584→18.106 s，pull 0.714→0.621 s；
  opt_cold wall 45.2 s（-3.2%）；首次上传 pool cache tar 442,695,680 B，warm 命中后上传 0；
  input_files 12,871→14；opt_cold/opt_warm 的 stage 12.203/4.689 s、runner 18.839/18.106 s。
- 1920x1080（plan sha `c1d51098…`，118,404,990 B，128,698 nodes，62 段）：legacy wall 260.7 s →
  opt_warm 196.2 s（-24.7%），stage 42.902→19.162 s，runner 145.11→103.987 s，pull 1.788→1.779 s；
  opt_cold wall 226.9 s（-13.0%）；首次上传 pool cache tar 1,841,500,160 B，warm 命中后上传 0；
  input_files 63,110→55；opt_cold/opt_warm 的 stage 47.865/19.162 s、runner 105.068/103.987 s。
- 证据与修复：`models/reports/evidence/p3_fsr4_io_bench_20261222_174059/`（legacy + 首轮 cache
  回退归档 `report_cachefallback.json`）与 `models/reports/evidence/p3_fsr4_io_bench_20261222_175847/`
  （opt 重跑归档 `report_opt_rerun.json`）。首轮 opt 因 `su -c` 双引号提前展开 `$?`/`$f` 导致 cache
  回退，已修复为单引号脚本并加单测 `test_fsr4_cache_shell_quoting`（p3_compare 17/17 PASS）。

### 3.2 P4 性能汇总（`p4_device_bench_20261222_100852.json`，15/15）

- 规模：plan 总量 88,092,436 B（min 26,354 / median 3,071,933 / max 30,676,268）；nodes 147,889
  （min 49 / median 5,997 / max 38,606）；bufs 49,894；buffer 总量 6,093,246,944 B。
- 耗时合计：compile 17,549.08 ms；local interpret 27,340.379 ms；instantiate 25,253.022 ms；
  sync 3,467.153 ms；graph core 28,720.175 ms；run step 106.187 s；all steps 367.387 s
  （其中 push 261.200 s）；device max_abs 中位 0.014828、max 1.044（mosaic，容差内 fail0）。
- 较早离线快照 `models/reports/p4_bench.json`（generated 2026-12-21T23:46:59Z，
  `offline_aggregate_of_existing_device_reports`）的 host 耗时与本次略有差异（如 compile
  15,804.86 ms / local 30,384.415 ms / instantiate 28,370.418 ms / run 118.212 s / all 350.116 s）；
  本表与 15 模型行采用 P4 队列后的 `p4_device_bench_20261222_100852.json` 与当前 m1 报告。
- 解读：efficientnet_lite4 规模最大（38,606 nodes / 11,147 bufs / inst 8.25 s / run 30.33 s /
  all 83.05 s）；candy/mosaic 次大（23,262 nodes / 7,255 bufs / inst 4.03–4.14 s / sync 0.72 s）；
  tinyyolov2 all 110.89 s 中 push 占 98.96 s；FSR4 1080p 注意 IO/arena 口径与 P1 e2e 不同
  （详见 `notes/xmnpu-p4-bench.md`、`notes/xmnpu-p3-bench.md`）。

## 4. 已知限制与指向

完整清单与复现命令见 **`notes/xmnpu-v1-acceptance.md` §3 已知限制清单**（§3.1 ISA 缺口/静态守卫、
§3.2 TMA 对齐与 row-buffer 别名、§3.3 stock convSplitHW 几何限制、§3.4 f16 累加容差、
§3.5 int8 P1-d 仅 v480 垂直切片真机、§3.6 TMA-in-loop/v2a 失败、§3.7 guard provenance 白名单、
§3.8 设备约束、§3.9 其他缺口）；验收 1 PASS、验收 2–4 为 PARTIAL（§1.1–§1.4、§2）。要点：
- 两个 int8 模型 semantic local PASS、compile/device pending（`E_INT8_COMPILE_NOTIMPL`）；其
  `m1_<id>.json` 当前为 `dry_run`/fail 报告（03:27），与 `models/models.json` 中 P1-d semantic
  local 状态口径不同；task-100 不改旧报告内容，如实列此不一致，详见验收 §3.5。
- `tinyyolov3` 为 v1 非目标控制流（Loop/NonMaxSuppression）local fail（models.json
  `local_fail_models`）；其 `m1_tinyyolov3.json` 同为 `dry_run`/fail 报告。
- `p3_regions_spotcheck.json` 真机 FAIL（regions 模式 device output mismatch）；regions
  （`--memplan-regions`）为实验性、默认关闭、不纳入 bench（说明见 `notes/xmnpu-p3-memory.md`
  §3.7.4），保留为 known_failure_report；`p3_fsr4_io_bench.json` 已落盘并登记，但 P3/P4 性能验收
  仍为 PARTIAL（见 `notes/xmnpu-v1-acceptance.md` §1.3/§3.9）。
- 本任务未触设备、未改 tools 共享文件、未修改旧报告内容；仅更新
  `models/models.json`、`models/reports/index.json`、`models/README.md`、新建本文件。
- 报告一致性检查记录：15 份 m1 报告全部 device PASS；`models/models.json` 修复
  tile_backend（13 个 null→`off`）、report_generated_at（15 个刷新为当前报告 generated_at）、
  squeezenet11/resnet18_v2 的 plan_node_count/split_nodes；历史 `phase1_status.report` 指针改指
  `m1_densenet121_history_device_pass_0411_0ab231787ced.json`（避免误指当前 tileir 主报告）。

## 5. 复现与验证命令

```bash
cd "/vol1/1000/DeepSeek 工作区/小米Pad项目"
PY=tools/mlvenv/bin/python
$PY tools/test_xmnpu_model_lib.py          # 模型库/golden 本地测试
$PY tools/test_xmnpu_bench.py              # bench 聚合测试
$PY tools/xmnpu_bench.py --models mnist,super_resolution,mobilenetv2,squeezenet11,resnet18_v2,densenet121,emotion_ferplus,tinyyolov2,googlenet,inceptionv1,ultraface_rfb320,candy,mosaic,shufflenetv2,efficientnet_lite4 --out models/reports/p4_bench.json   # 离线重算（不触设备）
# 历史真机队列证据（只读复核；不要在本任务中重新触设备）
$PY -c "import json;d=json.load(open('models/reports/p4_device_20261222_100852.json'));print(d['summary']['models_ok'], d['summary']['status_counts'])"
$PY -c "import json;d=json.load(open('models/reports/p3_device_20261222_1134.json'));print(d['summary'] if 'summary' in d else list(d))"
```
