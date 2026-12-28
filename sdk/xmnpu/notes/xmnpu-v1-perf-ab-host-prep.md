# xmnpu v1.0 同精度设备性能 A/B — 纯主机准备（Q31 原稿 · Q32 刷新）

> 任务：验收3「同精度设备性能 A/B」的纯主机准备。本笔记把 A/B 两臂计划与命令准备到「设备窗口可直接执行」的程度，
> 并修正协议中的过期限制。**本轮全程未触设备、未 push、未执行任何设备计时**；所有数值均来自本轮主机真实输出。
> Q31 原稿：worktree `.worktrees/qwen_perf_host_prep`（分支 `qwen/v1-perf-host-prep` @ `3305dde` = main R112），提交 `9b95e5e`（184 行）。
> Q32 刷新：worktree `.worktrees/qwen_perf_host_prep_v2`（分支 `qwen/v1-perf-host-prep-v2` @ `3ad1cb4` = main R114）。
> **R114 已合入 Q25 e2e runner flags（`51ac5db`）**：e2e 支持 6 个 `--runner-*` 透传 flag；Q31 旧结论「e2e 不透传 timing/iters/reuse」**已过期**
> （协议 :90/:122 限制解除，见 `notes/xmnpu-v1-perf-ab-protocol.md` 文末附注）。
> 依据：`notes/xmnpu-v1-perf-ab-protocol.md`（Q22，commit 83c9905）、`notes/xmnpu-perf-ab-tool.md`（Q23，commit dd544fa）、
> `notes/xmnpu-e2e-runner-flags.md`（Q25，main `3ad1cb4` 合入）、`notes/xmnpu-p3-runner-r1.md` §4.16、`notes/xmnpu-host-only-device-verify-audit.md` §7。
> Timeline：tree=`tree-73f5a29c8ac27b1c`，task=`qwen-perf-host-prep-v2`。

## 0. 结论速览

- **e2e 已支持 runner 参数透传**（main `3ad1cb4`，Q25 `51ac5db`）：6 个 `--runner-*` flag（`--runner-timing/--runner-iters/--runner-reuse/--runner-frames/--runner-reuse-stream/--runner-quiet`），**默认行为逐字节不变**（`test_runner_flag_defaults_unchanged` 本轮复验 PASS）。设备窗口计时可直接用 e2e device 模式完成；手动 runner 命令模板降级为实验参数后备通道（§5.4）。
- **runner 前置条件（新增，lead 补充 + 本轮主机核验）**：默认 `tools/npu/out/xmnpu_kgraph_run`（sha256 `6cccfb7a793bb131…`，179896B，2026-12-22 构建）是**旧构建，不支持 `--timing/--quiet`**（strings 0 命中；ds 首次 mnist 真机单窗报 `error: unknown option --timing`，Q25 e2e 参数透传本身正确）。`--runner-timing` 必须配 timing-capable runner：显式 `--runner artifacts/xmnpu/p3fusion/xmnpu_kgraph_run_r1c_flush`（sha256 `e3fd69a295fd3315…`，246888B，2026-12-24；strings 含 `--timing/--quiet/--reuse-stream` 与 TIMING/REUSE_TIMING schema；`notes/xmnpu-p3-runner-r1.md` §4.16 记录 2026-12-24 1080p 全图 62 段 14/14 逐位验证）。**不得覆盖旧基线二进制，不得宣称默认 runner 支持 timing**（§5.0）。
- **轮1（mnist 确定性）复验通过**：`3ad1cb4` 上 base 默认配置两臂编译 plan 逐字节一致，sha256 `5c650c47…`/26354B 与 Q31 记录一致，EXIT=0/0、status=pass。
- **轮2（densenet121 tileir vs off）复验通过**：两臂 plan sha 与 Q31 记录一致；完整 kernels 夹具下 tileir 真正生效（`tileir_fallback=0`、`tile_861b64d7bd92.elf` 235800B）。googlenet 本轮未重跑（Q31 数据保留，§3.2）。
- **perf_ab 工具（Q23）主机可用**：17/17 自测通过（Q31 实测；工具本轮未变、未重跑）。注意：perf_ab LIMITATIONS 第3条旧文曾称 e2e 不透传 `--timing/--iters`；对 e2e 已过期（Q25 后 e2e 支持 `--runner-*` 透传），p4_queue 仍不透传（仅记录 `runner_args_tail`，`tools/xmnpu_p4_queue.py:889/947`）；R117 集成已同步修正 `tools/xmnpu_perf_ab.py:53` 表述。
- **未验证/阻塞**：任何设备计时、设备输出、TIMING/reuse/frames 设备端行为——本轮未触设备，全部留待设备窗口。

## 1. CLI / flag 核对（协议旧说法 → 当前事实 @ 3ad1cb4 → 建议）

证据来源：`tools/xmnpu_e2e_model.py`（main `3ad1cb4`）源码行号 + 本轮 `--help`/实跑输出 + `notes/xmnpu-e2e-runner-flags.md`。

| 协议旧说法 | 当前事实（main 3ad1cb4） | 建议 |
|---|---|---|
| :90/:122「e2e 不透传 `--timing`/`--iters`/`--reuse`」 | **已解除**。Q25 合入 `3ad1cb4`（`51ac5db`）：`_runner_extra_args`（`tools/xmnpu_e2e_model.py:2457-2517`）校验并按固定顺序生成 6 flag；`stage_device_artifacts`（`:2521`，新增 6 kwargs `:2526-2531`）先校验（`:2544-2545`，任何写盘前）再在 `--split-nodes` 块后追加（`:2698`）；`--in-list` 重写分支经 `other_args` 保留（`:2726`）；`main()` 先校验（`:3822-3827`，非法组合 `ap.error` 退出码 2）再传 `run_case`（`:3848`）。本轮 `--help` 实测 EXIT=0、6 flag 全部可见。 | 设备窗口计时用 e2e device 模式 + `--runner-*`（§5）；实验参数仍手动命令（§5.4）。 |
| 6 flag 与约束 | `--runner-timing`→`--timing`（bool，TIMING JSON 行，opt-in）；`--runner-iters N`→`--iters N`（正整数 ≥1，拒 bool）；`--runner-reuse N`→`--reuse N`（≥1，**与 frames 互斥**）；`--runner-frames N`→`--frames N`（1..1000000，与 reuse 互斥）；`--runner-reuse-stream`→`--reuse-stream`（**须同时给 reuse 或 frames 之一**）；`--runner-quiet`→`--quiet`（bool）。主机侧镜像校验：给 reuse/frames 且同时给 iters 时 iters 必须=1（镜像 runner 硬约束 `--reuse/--serve requires --iters 1`）。透传顺序固定：`--timing`、`--iters N`、`--reuse N` 或 `--frames N`、`--reuse-stream`、`--quiet`（追加在 `--in-file/--out-file/--split-nodes` 之后）。非法组合 `E_RUNNER_ARGS`：CLI 退出码 2 / staging fail-closed 无残留目录。 | 详见 `notes/xmnpu-e2e-runner-flags.md`；本轮 5 个新测试（`tools/test_xmnpu_e2e_model.py:1555/1582/1628/1668/1724`）全 PASS。 |
| `--tile-backend` | `default=off`，`choices=(off,tileir)`（`:3747`）。off=legacy plan；tileir=`tile_pointwise/tile_reduce`→每图 `tile_<12hex>.elf`。**但 tileir 需完整 stock kernels 目录，否则静默回退**（见 §3.3）。 | 设备窗口前先验证 `tileir_fallback=0` 且 `tile_elf!=None`，否则 A/B 无实质差异。 |
| `--local-only` / `--dry-run` | 互斥（`:3742-3745`）。`--dry-run`=compile+IO 契约（无 interpret/guard/device）；`--local-only`=compile+local interpret+guard preflight+device staging（不执行设备）；都不给→device（默认，`:3828`）。 | 主机准备用 `--local-only`（含 golden 误差）；仅验计划用 `--dry-run`；设备窗口用默认 device 模式。 |
| `--models` / `--list-models` | `--models` nargs+ default=M1 5 个（`:3735`）；token `all`/`m1`/`extended` 展开；`--list-models` 打印 23 模型注册 JSON 退出 0 不编译（`:3739`）。Q31 实测 count=23、EXIT=0。 | 注册模型共 23 个（含 googlenet/densenet121）。 |
| `--precision` | `choices=(f16,f32)` default=f16（`:3746`，`DEFAULT_PRECISION` `:102`）；`PRECISION_TO_DTYPE={f16:float16,f32:float32}`（`:116`）。 | A/B 同精度用 f16（协议口径）。 |
| 其他 | `--strict-ulp`（`:3750`）；`--work-dir` 需单模型（`:3755`）；`--report-dir` default=`models/reports`（**会覆盖跟踪文件**，主机准备须指向 tmp）（`:3757`）；`--no-report`（`:3759`）；`--timeout` default=60（设备 runner 秒，`:3761`）；`--runner` default=`tools/npu/out/xmnpu_kgraph_run`（`:113`/`:3767`，**旧构建不支持 --timing，见 §5.0**）；`--allow-extended-device`（`:3784`）；`--json`（`:3787`）。退出码：全 ok→0 否则 1。 | 主机准备：`--report-dir` 指 tmp；设备窗口显式 `--runner` 指 timing-capable 二进制。 |

## 2. 轮1：mnist f16 base 确定性（协议验证）

命令模板（worktree cwd，TMPDIR=`/vol1/.../小米Pad项目/.worktrees/_tmp_q32`，Python=主仓 `tools/mlvenv/bin/python`；夹具经主根只读 symlink 补齐，用后删除）：

```bash
cd "/vol1/1000/DeepSeek 工作区/小米Pad项目/.worktrees/qwen_perf_host_prep_v2"
export TMPDIR="/vol1/1000/DeepSeek 工作区/小米Pad项目/.worktrees/_tmp_q32"
PY="/vol1/1000/DeepSeek 工作区/小米Pad项目/tools/mlvenv/bin/python"
# 臂A / 臂B（同配置重复）
"$PY" tools/xmnpu_e2e_model.py --models mnist --local-only \
  --work-root "$TMPDIR/work_r1a" --report-dir "$TMPDIR/reports"
"$PY" tools/xmnpu_e2e_model.py --models mnist --local-only \
  --work-root "$TMPDIR/work_r1b" --report-dir "$TMPDIR/reports"
```

| 项 | Q31（3305dde）臂A/B | Q32 复验（3ad1cb4，2026-12-28）臂A/B |
|---|---|---|
| 退出码 / status | 0 / pass | 0 / 0，`status=pass ok=True local=True guard=True device=None` |
| 主机 compile wall | 1100 / 819 ms | 1186 / 1197 ms |
| plan_sha256 | `5c650c473905b449a04e03c9f709d9602274241a0437d5c2beac8123142393f4`（两臂同） | **同左**（两臂 plan.xkg sha256sum 逐字节一致，与 Q31 记录相同） |
| plan_bytes | 26354 | 26354 |
| model_sha256 | `d50d717f86c12bcc125c54890e346879ac8b3d40247bc2d60f284834a87ce43e` | Q31 记录保留（源模型哈希，不随代码变） |
| golden_sha256 | `597f3f91e31bfbedf7fd4feff213cb2fa9f83003d46e7b6738b4a6a01a5075a0` | Q31 记录保留 |
| 输入 Input3 sha256（前16）/payload | `ff78bb21d079b6b1` / 25088 B | Q31 记录保留 |
| local 误差（Plus214_Output_0） | pass=True max_abs=0.005829215049743652 max_ulp=10.0 max_ulp_nonzero=10.0 fail_count=0 | max_abs=0.005829215049743652、fail_count=0、mismatch=0（臂A 日志实测，与 Q31 一致） |
| tolerance | f16 gate=atol_rtol atol=0.02 rtol=0.02 declared=True | Q31 记录保留 |

**结论**：`3ad1cb4` 上 mnist 确定性仍成立，plan sha 与 Q31 一致 → Q25 改动不影响编译输出。本轮附加 CLI 校验实测：`--dry-run` + `--runner-timing --runner-iters 1` EXIT=0（dry_run 模式不执行设备命令，flag 仅过 CLI 校验）；非法组合 `--runner-reuse 2 --runner-frames 3` EXIT=2，stderr 含 `E_RUNNER_ARGS: --runner-reuse and --runner-frames are mutually exclusive (both set the resident frame count; the runner requires them to agree)`；非法 `--tile-backend tir` EXIT=2，`invalid choice: 'tir' (choose from 'off', 'tileir')`。segments 不在报告（nodes<4096 不触发 split，`split_nodes=3000` 仅当 nodes>4096，`:2617`）。

## 3. 轮2：densenet121 / googlenet f16 tileir vs off（实质 A/B）

命令模板（每臂换 `--tile-backend` 与 `--work-root`）：

```bash
"$PY" tools/xmnpu_e2e_model.py --models <densenet121|googlenet> --local-only \
  --tile-backend <off|tileir> --work-root "$TMPDIR/work_<arm>" --report-dir "$TMPDIR/reports"
```

### 3.1 densenet121（f16）— Q31 数据 + Q32 复验确认

| 项 | off 臂 | tileir 臂 |
|---|---|---|
| Q31（3305dde）退出码 / wall | 0 / 16107 ms | 0 / 16877 ms |
| Q32 复验（3ad1cb4）退出码 / wall | 0 / 16448 ms | 0 / 17425 ms |
| status（两轮） | pass ok=True local=True guard=True device=None | 同左 |
| plan_sha256 | `0ab231787ced57375f9404ec5599e8f1c8709469e9b8b4c6611d32e5b0feb7c6`（**Q32 复验一致**） | `74a6edaf405d79e080bca6569218669994bbc42fbafd5ea69339f7dc183c7833`（**Q32 复验一致**，与 off 不同） |
| plan_bytes | 4353095 | 4357751（Q32 复验一致） |
| model_sha256 | `4d613552221d889e2113de4f6dcc063b8f7ff027ec09bbe45901e9de42afc4fa` | 同左 |
| golden_sha256 | `24db5a31ab3e596147b2fc1e8dd5ec813a3696185f1fcb79f381b84cb21ea706` | 同左 |
| 输入 data_0 sha256（前16）/payload | `0c354f66694c7914` / 1605632 B | 同左 |
| IR nodes/values/constants | 668 / 2001 / 1332 | 同左 |
| tileir_ops / tileir_nodes / tileir_fallback / tile_ops | 0 / 0 / — / —（off；Q32 复验 tile_ops=547） | **363 / 363 / 0 / 547**（Q32 复验一致） |
| tile_elf | None | `tile_861b64d7bd92.elf`（235800 B，sha256 前16 `ceb5e531228921e0`；**Q32 复验一致**） |
| guard | ok，waived=674，warnings=1，elfs resolved=11 missing=[] | ok，waived=4216，elfs resolved=11 missing=[]（Q32 复验 waived=4216、missing=0） |
| local 误差（fc6_1） | pass=True max_abs=0.021592140197753906 max_ulp=11634.0 max_ulp_nonzero=561.0 fail_count=0 | 同左（数值一致） |
| compile_ms / interpret_ms | 2275.34 / 1875.07 | 2127.61 / 2274.703 |

### 3.2 googlenet（f16）— Q31 数据保留（**本轮未重跑**）

| 项 | off（work_r2g_off） | tileir（work_r2g_tir2） |
|---|---|---|
| 退出码 / status | 0 / pass | 0 / pass |
| 主机 compile wall | 8270 ms | 8460 ms |
| plan_sha256 | `0fd768a73ce0350d6dc68a70108b7c96aaa21cc748c23600975101b2d77f6f2a` | `b89729e8766096dccc236d3f0dc7e982d0e9fb7b9f28a377b00245c4c950a995`（**不同**） |
| plan_bytes | 3070977 | 3071933 |
| model_sha256 | `7fe47aeb8203eedbcbfc85f63ec86c2c3e5bc86f58c57c5937ee2e38552ed355` | 同左 |
| golden_sha256 | `f529c1c11105a91801d97c87c62e3540f52b112c6dcbcb9be307f61e42be09b8` | 同左 |
| 输入 data_0 sha256（前16）/payload | `0c354f66694c7914` / 1605632 B | 同左 |
| IR nodes/values/constants | 143 / 263 / 118 | 同左 |
| tileir_ops / tileir_nodes / tileir_fallback / tile_ops | 0 / 0 / — / —（off） | **57 / 57 / 0 / 115** |
| tile_elf | None | `tile_c28ec5ad19bc.elf`（37144 B，sha256 前16 `7bbb902738b942ac`） |
| guard | ok，waived=1974，warnings=1，elfs resolved=16 missing=[] | ok，waived=2524，elfs resolved=16 missing=[] |
| local 误差（prob_1） | pass=True max_abs=0.0004986226558685303 max_ulp=6.0 max_ulp_nonzero=6.0 fail_count=0 | 同左（数值一致） |
| compile_ms / interpret_ms | 963.4 / 1196.051 | 1044.8 / 1253.966 |

注：googlenet 数据为 Q31（3305dde 基线）实测，本轮未在 `3ad1cb4` 重跑；mnist/densenet121 复验 sha 全部一致，佐证 Q25 改动不影响编译输出，googlenet 风险低但不等于已复验。

### 3.3 关键夹具发现（tileir 静默回退）— 仍有效，Q32 复验确认

- Q31 首次 tileir 跑（夹具仅含最小 ELF symlink）时，densenet121/googlenet 的 tileir 臂 plan 与 off **逐字节相同**、`tile_elf=None`、无 `tile_*.elf`——A/B 退化。
- 根因（report `lowering.notes` 实证）：`tileir fallback relu: [Errno 2] No such file or directory: '.../artifacts/mac-analysis/kernels/elf22_DemoAddKernel.elf'`。tileir 后端 `lower_relu` 需加载 stock kernel `elf22_DemoAddKernel.elf`，缺失即回退 legacy（googlenet `tileir_fallback=57`）。
- 修复：将 `artifacts/mac-analysis/kernels` 整目录 symlink 到主仓（66 文件）后，tileir 生效（`tileir_fallback=0`、生成 tile ELF、plan 与 off 不同）。**Q32 复验（3ad1cb4，完整 kernels 夹具）确认仍成立**：densenet121 tileir 臂 `tileir_fallback=0`、生成 `tile_861b64d7bd92.elf`、plan 与 off 不同。
- **设备窗口前提**：必须保证 `artifacts/mac-analysis/kernels/` 完整（或主仓 artifacts 可用），并在编译后校验 `tileir_fallback=0` 且 `tile_elf!=None`，否则 tileir 臂与 off 臂是同一 plan，设备 A/B 只测噪声。
- 注：off 臂不查询 tile_backend，故 off 臂 plan 哈希不受 kernels 目录影响（mnist 两次跑逐字节一致已证确定性）。

## 4. perf_ab 报告工具（Q23）主机验证 — Q31 数据保留

工具 `tools/xmnpu_perf_ab.py`（commit dd544fa，R110 集成；本轮未变、未重跑）。Q31 主机验证：

- **自测**：`tools/mlvenv/bin/python tools/test_xmnpu_perf_ab.py` → **17/17 OK，EXIT=0**（合成 fixture，不触设备）。
- **`--help`**：EXIT=0。CLI：`--base-timing/--base-device-log/--opt-timing/--opt-device-log`（必填）、`--base-metadata/--opt-metadata`（可选透传）、`--max-regression-pct/--min-speedup`（显式门禁，不传则不评估）、`--out`（缺省 stdout）。
- **空输入真实行为**：传空 timing/device 文件 → `EXIT=1`，stderr「臂 base/opt 的 timing 日志无有效 TIMING 记录（空输入，不生成报告）」，**不生成输出文件**。即工具拒绝在无真实 TIMING 时产出报告（防伪造）。
- **占位 JSON**（`build_report` 空臂构造，无伪造 TIMING，存 tmp 不入库）：`verdict.status=not_evaluated`、`gate_evaluated=false`、`executed=false`、`device_access=false`、8 个 comparison 指标全 `null`、`record_count=0`。明确标 `not_run`，不含任何设备计时。

**schema `xmnpu.perf_ab.v1`（protocol_version 1.0）顶层**：`schema/protocol_version/generated_at/executed/device_access/arms[2]/comparison/verdict/warnings/limitations`。arm：`arm_id/label/metadata/inputs/timing/device/stats`。comparison 8 指标分列（device core 层 `device.instantiate_ms_sum/device.sync_ms_sum/device.graph_launch_avg_ms` + runner 层 `runner.total_ms/runner.launch_sync_ms/runner.sync_ms/runner.launch_ms/runner.instantiate_phase_ms`），每项 `{base,opt,delta,delta_pct,speedup}`，缺数据 null。verdict 默认 `not_evaluated`，仅显式传阈值才 `pass/fail`（门禁指标=三个 device core 指标，`thresholds.source=caller_supplied`）。

**字段与 Q22 §6 协议提案的不一致（逐项）**：

| Q22 §6 提案字段 | perf_ab 工具现状 | 差异/处理 |
|---|---|---|
| arms 含 `plan_sha/tile_backend/precision/input_sha` | 工具 arm 无这些一等字段，仅 `metadata`（透传） | 调用方须用 `--base-metadata/--opt-metadata` 自行填入（工具不从 e2e 报告自动抽取） |
| arms 含 `outputs{sha256/fnv64,bitwise_equal}` | 工具无 `outputs` 一等字段 | 同上，须放 metadata；逐位/容差一致性工具不校验（LIMITATIONS 第5条：须先 compare 通过） |
| 顶层 `device{serial,boot_id,root_uid,freq_mhz,driver}` / `runner{binary_sha,args}` | 工具无顶层 device/runner 块 | 须放各 arm metadata |
| `stats{median/min/max}` | 工具每臂 `total_ms_stats`（median/min/max）+ `stats` | 一致 ✓ |
| `cold_vs_warm` | 非一等字段 | LIMITATIONS 第4条：cold/warm 分离需调用方在 metadata 声明 |
| `exclusions` / `health{pre/post}` | 工具无 | 缺失，须调用方在 metadata 补充 |
| `verdict{pass/fail,gate}` | `verdict{status:pass/fail/not_evaluated, gate_evaluated, reason, thresholds}` | 一致 ✓（status 覆盖 pass/fail，gate_evaluated 覆盖 gate） |
| `executed` / `device_access` | `executed:false` / `device_access:false` | 一致 ✓ |

**Q32 附注**：perf_ab LIMITATIONS 第3条旧文曾称「e2e 不透传 --timing/--iters」；对 e2e **已过期**——Q25 合入后 e2e 透传 6 个 `--runner-*` flag；p4_queue 仍不透传（仅记录 `runner_args_tail`，`tools/xmnpu_p4_queue.py:889/947`）。R117 集成已同步修正 `tools/xmnpu_perf_ab.py:53`（工具仍 host-only，不驱动 e2e/p4_queue）。

## 5. 设备窗口执行清单（命令模板；本轮未执行）

> 前提：设备健康（`su -c id` 确认 root）、串行持锁 `/data/local/tmp/fsr4_npu/.devlock`（flock）、带 timeout、fail-stop。设备只有软件 root，重启即丢 root→停真机。只写 `/data/local/tmp/fsr4_npu` 与 `/tmp`。

### 5.0 runner 前置条件（新增；lead 补充 + 本轮主机核验）

- **默认 runner 是旧构建，不支持 timing**：`tools/npu/out/xmnpu_kgraph_run`（e2e `--runner` 缺省，`tools/xmnpu_e2e_model.py:113`）sha256 `6cccfb7a793bb131…`、179896B、2026-12-22 构建；本轮 strings 实测 `--timing`/`--quiet` **0 命中**。ds 首次 mnist 真机单窗用该二进制报 `error: unknown option --timing`（Q25 e2e 参数透传本身正确，是二进制不支持）。**不得宣称默认 runner 支持 timing。**
- **timing-capable 已验证二进制**：`artifacts/xmnpu/p3fusion/xmnpu_kgraph_run_r1c_flush`，sha256 `e3fd69a295fd3315…`、246888B、2026-12-24；本轮 strings 实测含 `--timing`、`--quiet`、`--reuse-stream`、TIMING schema `xmnpu.runner.timing.v1`、REUSE_TIMING schema `xmnpu.runner.reuse_timing.v1`。`notes/xmnpu-p3-runner-r1.md` §4.16 记录：R1c cache-flush 修复于 2026-12-24 02:03 通过 1080p 全图 62 段 14/14 逐位验证。
- **所有设备命令必须显式 `--runner artifacts/xmnpu/p3fusion/xmnpu_kgraph_run_r1c_flush`**（或未来经批准的新构建并记录 sha256/日期）；**不得覆盖旧基线二进制**（`tools/npu/out` 为 gitignored 构建产物，保持原样）。A/B 两臂必须同一 runner 二进制（协议 §3「同 runner 二进制 sha」），metadata 记录其 sha256。
- e2e device 模式自动把 `--runner` 所指主机二进制 push 到设备（`push_runner` 步，`tools/xmnpu_e2e_model.py:2979`），远端路径 `/data/local/tmp/fsr4_npu/xmnpu/m1_e2e/xmnpu_kgraph_run`（`DEFAULT_REMOTE_ROOT` `:110`）。

### 5.1 步骤（每臂）

1. **主机编译 + 本地预检**（worktree cwd，TMPDIR=/vol1，夹具 symlink 补齐）：
   `"$PY" tools/xmnpu_e2e_model.py --models <id> --local-only --tile-backend <off|tileir> --runner artifacts/xmnpu/p3fusion/xmnpu_kgraph_run_r1c_flush --work-root <tmp> --report-dir <tmp>`；
   记录 EXIT、plan_sha256、tile_elf、`tileir_fallback`（须=0）、elfs resolved/missing（missing 须=[]）。
2. **校验计划**：确认 plan_sha256 与主机记录一致；tileir 臂确认 `tile_elf!=None` 且 `tileir_fallback=0`（否则 A/B 无实质差异，回到 §3.3 补夹具）。
3. **设备执行（e2e device 模式，替代 Q31 手动 runner 计时模板）**：
   ```bash
   "$PY" tools/xmnpu_e2e_model.py --models <id> --tile-backend <off|tileir> \
     --runner artifacts/xmnpu/p3fusion/xmnpu_kgraph_run_r1c_flush \
     --runner-timing --runner-iters <N> --runner-quiet \
     --work-root "$TMPDIR/work_<arm>" --report-dir "$TMPDIR/reports" --timeout 150
   ```
   - e2e 设备命令由 `build_device_command`（`:2835-2845`）组装：`su -c "{ flock -x 0; timeout <T> <runner> <runner_args>; } 0< /data/local/tmp/fsr4_npu/.devlock"`——**持锁/timeout 内置**，无需手动拼 flock；runner_args 固定顺序 `--in-file/--out-file [--split-nodes] --timing --iters N [--quiet]`（`:2698`）。
   - `--runner-iters N`：warmup 1 次排除 + N 次（协议 §3 建议 N=3-5，median 主指标；轮1 协议验证 N=1 即可）。
   - 轮3 FSR4 备选：`--runner-reuse-stream --runner-frames 3`（或 `--runner-reuse N --runner-iters 1`；给 reuse/frames 且同时给 iters 时 iters 必须=1，主机侧镜像校验 `:2499-2504`）。
   - TIMING 行由 runner stdout 输出，e2e 落盘到 `<work-root>/<model>/device/device.log`（`:3033-3038`，含 cmd/rc/elapsed_s/timeout/stdout/stderr）；`--timeout` 缺省 60s，设备窗口建议 150（单臂；队列 900s）。异常即停、离线分析，不盲目重试。
   - **精度门先于计时**：`run_device` 仅在 local interpret + guard preflight 通过后才调用（`:2849` docstring「only called after local+guard gates pass」）；设备输出 compare（vs golden）在执行后进行；**仅当 e2e status=pass 时 TIMING 才可采信**（工具不校验精度一致性，perf_ab 亦不校验——LIMITATIONS 第5条）。
4. **健康快照（操作者手动；e2e probe 仅覆盖设备状态 + root uid）**：boot_id 前后、MemAvailable、/data free、`su -c id` uid=0（协议 §3）；rc≠0/timeout/健康异常即 fail-stop，不重试同配置，不重启设备。
5. **生成报告**：两臂各自 `device.log` 可同时作 perf_ab 的 `--base-timing` 与 `--base-device-log` 输入（`parse_runner_timing` 逐行扫 `TIMING {json}`、`parse_device_log_text` 用 instantiate/sync/graph-launch 正则，均能解析混合文本；多 TIMING 行时 runner 阶段指标取首条、total_ms 取全部记录 median）：
   ```bash
   "$PY" tools/xmnpu_perf_ab.py \
     --base-timing <work_r2a>/<id>/device/device.log --base-device-log <work_r2a>/<id>/device/device.log \
     --opt-timing <work_r2b>/<id>/device/device.log --opt-device-log <work_r2b>/<id>/device/device.log \
     --base-metadata <base_meta.json> --opt-metadata <opt_meta.json> \
     [--max-regression-pct <P>] [--min-speedup <S>] --out <report.json>
   ```
   metadata 建议填入 plan_sha/tile_backend/precision/input_sha/outputs/health/cold-warm 声明 + runner 二进制 sha256（补 §6 一等字段缺口，见 §4 表）。门禁阈值须用户/lead 裁决（工具不自创默认）。

### 5.2 轮1 推荐命令（mnist f16 base vs base，协议验证；本轮未执行）

```bash
# 臂A 预检（host-only）
"$PY" tools/xmnpu_e2e_model.py --models mnist --local-only \
  --runner artifacts/xmnpu/p3fusion/xmnpu_kgraph_run_r1c_flush \
  --work-root "$TMPDIR/work_r1a" --report-dir "$TMPDIR/reports"
# 臂B 设备执行（e2e device 模式；持锁/timeout 内置；N=1 仅验证管线）
"$PY" tools/xmnpu_e2e_model.py --models mnist \
  --runner artifacts/xmnpu/p3fusion/xmnpu_kgraph_run_r1c_flush \
  --runner-timing --runner-iters 1 --runner-quiet \
  --work-root "$TMPDIR/work_r1b" --report-dir "$TMPDIR/reports" --timeout 150
```

两臂 plan_sha256 须一致（`5c650c47…`，§2 已主机预证）；设备执行后确认 status=pass、device.log 含 TIMING 行，再交 perf_ab（或仅验证计时解析管线）。

### 5.3 轮2 推荐命令（densenet121 / googlenet f16 tileir off vs on；本轮未执行）

```bash
# base 臂（off）
"$PY" tools/xmnpu_e2e_model.py --models <densenet121|googlenet> --tile-backend off \
  --runner artifacts/xmnpu/p3fusion/xmnpu_kgraph_run_r1c_flush \
  --runner-timing --runner-iters 3 --runner-quiet \
  --work-root "$TMPDIR/work_r2a" --report-dir "$TMPDIR/reports" --timeout 150
# opt 臂（tileir；须先确认 kernels 夹具完整，编译后 tileir_fallback=0）
"$PY" tools/xmnpu_e2e_model.py --models <densenet121|googlenet> --tile-backend tileir \
  --runner artifacts/xmnpu/p3fusion/xmnpu_kgraph_run_r1c_flush \
  --runner-timing --runner-iters 3 --runner-quiet \
  --work-root "$TMPDIR/work_r2b" --report-dir "$TMPDIR/reports" --timeout 150
```

`--runner-timing` 等加在 **e2e CLI 层**（经 `stage_device_artifacts` 透传到设备 runner 命令），不是手动拼设备命令；两臂除 `--tile-backend`/`--work-root` 外参数完全一致。

### 5.4 仍不可用 e2e 透传的参数（手动命令后备通道）

实验/高风险子集不透传（Q25 安全边界，`notes/xmnpu-e2e-runner-flags.md`）：`--reuse-subgraph`、`--reuse-subgraph-no-barrier`、`--reuse-subgraph-no-cache-flush`、`--reuse-fd-budget`（0=unset 见审计 §7）、`--reuse-progress`、`--reuse-preload`、`--frame-seed`、`--clobber-after-add`。需要时仍用手动 runner 命令（Q31 §5 旧模板），**同样必须显式 `--runner` 指 timing-capable 二进制并记录 sha**；注意 `xmnpu_kgraph_run_r1c_flush` 含 `--reuse-subgraph` cache-flush 修复（`notes/xmnpu-p3-runner-r1.md` §4.16），但 e2e 不透传该参数。

## 6. 限制与未验证项

- **未验证/阻塞（全部因本轮未触设备）**：设备计时（TIMING）、设备输出 sha256/fnv64、`--timing`/`--iters`/`--reuse-stream` 设备端行为、设备频点/health、cold-vs-warm 分离。留待设备窗口。**另：ds 首次 mnist 真机单窗因默认 runner 不支持 `--timing` 失败（`error: unknown option --timing`）；本轮仅在主机核验二进制 strings/sha，timing-capable runner 的设备端行为仍须真机窗口验证。**
- **主机 compile wall 不是设备时间**：§2/§3 的 wall/compile_ms/interpret_ms 均为主机编译/仿真耗时，**不得**当作设备性能。
- **夹具依赖**：本轮在 worktree 内建了临时只读 symlink（`artifacts`、`models/prepared`、`models/onnx`、`models/golden/*.npz`）指向主仓，均 gitignored、未提交、用后删除。设备窗口若用独立 worktree，须同样补齐（尤其 `artifacts/mac-analysis/kernels/` 完整，见 §3.3）。
- **googlenet 本轮未重跑**：§3.2 为 Q31（3305dde 基线）数据；mnist/densenet121 复验 sha 全部一致，佐证 Q25 不影响编译输出，但 googlenet 未在 `3ad1cb4` 复验。
- **perf_ab 字段缺口**：plan_sha/tile_backend/precision/input_sha/outputs/health/cold-warm/runner 二进制 sha 须调用方经 metadata 填入（§4 表）。perf_ab LIMITATIONS 第3条对 e2e 已过期但工具源码未改（§4 附注）。
- 本轮仅新增本笔记文件并在 `notes/xmnpu-v1-perf-ab-protocol.md` 文末追加简短附注；未改代码/测试/协议主体/共享文件/AGENTS；未 push；未提交 artifacts/临时产物/symlink。

---
_生成：2026-12-28（Q31 纯主机准备原稿 184 行 @ `9b95e5e`/3305dde；Q32 在 `3ad1cb4`/R114 刷新：e2e runner flags 已合入、runner 前置条件新增、mnist/densenet121 主机复验；全部数值来自本轮主机真实输出，未触设备）。_