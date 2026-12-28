# xmnpu v1.0 验收 3 性能 A/B 证据审计（mnist/googlenet 单窗，Q34）

> **状态：只读审计笔记（local-qwen4-perf-results），主机/离线，未触设备，未改代码/测试/夹具，未 push。**
> 基线 main `52bde77`（R115）。证据来源：ds 分支 `ds/v1-perf-ab-mnist`（`25faa5b` mnist、`87b7144` googlenet；两笔记已随 R115 集成入 main：`2e3c008`/`dd3f932`）及其 ignored artifacts（本审计仅只读抽查，未复跑）。
> 本笔记不改变任何验收 PASS/PARTIAL 判定、门禁/阈值、文档计数；陈旧表述修正与计数校准留给后续集成批次（§5/§6）。

## 0. 审计结论摘要

1. 两窗均为**协议验证**性质，非验收 3 的受控 A/B：mnist 窗 base=opt 同配置（无优化变量，仅验证测量管线）；googlenet 窗 tileir off/on 但覆盖仅 1.08–1.57% 节点、差值在噪声内。**建议验收 3 维持 PARTIAL**（§4）。
2. ds 笔记关键数字与证据 JSON 抽查一致：mnist `reports/perf_ab/mnist_base_vs_base_timed.json` comparison 字段、googlenet `reports/r1c_stats.json` arms/phase_* 字段（本审计直接解析验证）。
3. 无无效设备 run：mnist 第一窗 1 次失败 run（旧默认 runner 不支持 `--timing`，根因已定位，第二窗重跑通过）；googlenet 无设备失败 run（首次主机尝试因夹具 ELF 缺失 guard 失败，补 symlink 解决，未触设备）。
4. 发现 2 处陈旧表述（发布草案 §4 限制 4、perf_ab LIMITATIONS 第 3 条仍称"e2e 不透传 timing/iters"，而 Q25 已合入 `--runner-*` 透传）——本任务不改，留集成批次（§5）。

## 1. 实验设计与运行条件

### 1.1 窗 1：mnist f16 base vs base（协议验证，ds `25faa5b`）

- **目的**：验证「e2e → R1c timing runner → TIMING 日志 → perf_ab 配对报告」端到端管线（Q22 协议 §4 模板），不产出性能结论。
- **host 命令**（4 次同构，仅 `<run>`/远端根不同；mnist 笔记 §3.3 :114-136）：
  `timeout 200 tools/mlvenv/bin/python tools/xmnpu_e2e_model.py --models mnist --precision f16 --tile-backend off --runner <绝对路径>/artifacts/xmnpu/p3fusion/xmnpu_kgraph_run_r1c_flush --work-root … --report-dir … --remote-root /data/local/tmp/fsr4_npu/xmnpu/m1_e2e_perf_ab_mnist_r2/<run> --timeout 30 --runner-timing --json`
- **设备命令**（device.log 原文，mnist 笔记 §3.3）：`su -c "{ flock -x 0; cd <remote>/<run>/mnist && LD_LIBRARY_PATH=… timeout 30 xmnpu_kgraph_run --plan plan.xkg --elf-dir elfs --in-file ×12 --out-file v_Plus214_Output_0:outputs/out_0.bin --timing; } 0< .devlock"`。
- **runner**：timing-capable R1c `artifacts/xmnpu/p3fusion/xmnpu_kgraph_run_r1c_flush`，sha256 `e3fd69a295fd3315…`、246888B、2026-12-24 构建（host-prep :16/:154；R1c 1080p 62 段 14/14 逐位验证 `notes/xmnpu-p3-runner-r1.md` §4.16）。默认 runner `tools/npu/out/xmnpu_kgraph_run`（sha `6cccfb7a…`、179896B、2026-12-22）strings 0 命中 `--timing/--quiet`，不支持 timing。
- **频率条件**：ambient，未控频/热，未写 `/dev/npu_freq_qos_min` 等节点（mnist 笔记 §3.7 :185-197 明确"未写 freq/thermal 节点"）。
- **健康/持锁/清理**：设备前检查 21:57:51 boot_id `26dedf3e-08ea-45fa-84f7-a615a0c1101a`、uptime 929247.61、uid=0(root)、`.devlock` rw（§3.2 :108-113）；e2e 内置 flock 串行、未并发；运行后 21:58:36 boot_id 不变、设备端 R1c sha 复核 `e3fd69a2…`、既有 runner 仍 `6cccfb7a…`；清理 21:58:41 删专用远端根 rm_rc=0 复核消失、未重启（§3.7）。
- **失败 run（第一窗）**：e2e exit=1、status=fail、blocker `E_DEVICE_FAIL`；runner rc=1、elapsed_s=0.071、stderr 恰为 `error: unknown option --timing`；fail-stop 未跑第二臂。根因：timing 源码落地 commit `3c7ca84`（2026-12-23 12:01）晚于默认二进制构建日 2026-12-22；e2e 透传本身正确（mnist 笔记 §2 :63-92；host-prep :16）。第一窗 device.log sha256 `7460461bd5aaa538…`。
- **精度/输出校验（第二窗）**：4 run（base_warm/base_timed/opt_warm/opt_timed）全 e2e exit=0、设备 rc=0、elapsed 0.125–0.138s、无超时；device compare pass=true（atol=rtol=0.02）、max_abs `0.004852652549743652`、max_ulp 10、mismatch 0、fail 0；设备输出 out_0.bin 4096B sha256 `8a91f84d35274fd3…` 四次全同（§3.4-3.5 :137-170）。
- **证据位置**：`artifacts/xmnpu/perf_ab_mnist/`（ignored，5.4M；EVIDENCE_SHA256SUMS.txt 273 行 sha256 `56e8b3961afc93eb…`）；关键文件 sha 见 mnist 笔记 §8 :235+。

### 1.2 窗 2：googlenet f16 tileir off vs on（A/B 协议验证，ds `87b7144`）

- **目的**：验证 off/on A/B 管线并产出首个同精度设备配对计时（仍协议阶段，非受控门禁）。
- **主机两臂**（googlenet 笔记 §2.3 :35-51）：off plan sha256 `0fd768a73ce0…`/3070977B/5283 nodes/split 3000；tileir plan `b89729e87660…`/3071933B、tileir_ops 57/57/fallback 0/tile_ops 115、tile_elf `tile_c28ec5ad19bc.elf` 37144B sha256 `7bbb902738b9…`；guard PASS missing=[] warnings=1 waived 1974/2524；local max_abs `0.0004986226558685303`/max_ulp 6/fail 0 两臂同。
- **主机失败尝试（未触设备）**：首次 off 尝试因缺 9 个生成 ELF guard 失败（rc=1 missing=616），补 `artifacts/mac-analysis/kernels` symlink 后通过（与 Q32 §3.3 夹具发现一致）。
- **设备命令**（googlenet 笔记 §3.2 :59-85）：`timeout 240 e2e --models googlenet --precision f16 --tile-backend <off|tileir> --allow-extended-device --runner <R1c e3fd69a2…> --runner-timing --timeout 60 --work-root … --remote-root /data/local/tmp/fsr4_npu/xmnpu/m1_e2e_perf_ab_googlenet_r1/<run> --json`；5283>4096 时 e2e 自动追加 `--split-nodes 3000 --no-inspect`；设备端 `su -c "{ flock -x 0; … timeout 60 xmnpu_kgraph_run --plan plan.xkg --elf-dir elfs <282 个 --in-file> --out-file v_prob_1:outputs/out_0.bin --split-nodes 3000 --no-inspect --timing; } 0< .devlock"`。
- **执行顺序**：warm_off→warm_on→p1_off→p1_on→p2_on→p2_off→p3_off→p3_on（两臂各 1 warmup；timed 配对 off-first/on-first/off-first）；8 run 全 e2e/device rc=0、无超时、无 fail-stop（§3-4）。
- **频率条件**：ambient，未控频/热（§8 :178）。
- **健康/清理**：boot_id 始终 `26dedf3e…`；结束 uptime 930089.05、uid=0；清理删 `m1_e2e_perf_ab_googlenet_r1`（8 run 子目录）复核不存在；`.devlock` 保留 mode=666；主仓 R1c sha 未变；symlink 已清理（§7 :172-177）。
- **精度/输出**：8/8 status=pass、compare.pass=True、max_abs `0.0004986226558685303`、max_ulp 6、fail 0、nan/inf 0 两臂同；输出 prob_1 6112B（payload 2000B）sha256 `0ee0d6f40f6226ad…` 全 8 次同（§4.4 :153-158）。
- **证据位置**：`artifacts/xmnpu/perf_ab_googlenet/`（ignored，3185 文件约 989MB；EVIDENCE_SHA256SUMS.txt sha256 `5baa003557bdc1…`）；关键文件：`reports/host_{off,tileir}/m1_googlenet.json`、`reports/r1c_<run>/m1_googlenet.json`（8）、`runs/r1c_<run>/googlenet/device/device.log`（8）、`reports/r1c_stats.json`、`reports/perf_ab/pair{1,2,3}.json`、`logs/health_*`（§7）。

## 2. 结果表

### 2.1 mnist（单窗 n=1 warmup + n=1 timed/臂；mnist 笔记 §3.4 :137-157，TIMING jsonl 核对）

| run | total_ms | launch_sync | sync | teardown | instantiate | launch |
|---|---|---|---|---|---|---|
| base warmup | 35.743 | 1.557 | 1.443 | 9.777 | 6.721 | 0.114 |
| base timed | 38.963 | 1.969 | 1.854 | 10.843 | 6.371 | 0.115 |
| opt warmup | 37.157 | 1.706 | 1.455 | 10.639 | 6.794 | 0.250 |
| opt timed | 36.902 | 1.757 | 1.482 | 10.682 | 6.684 | 0.275 |

perf_ab 配对（`reports/perf_ab/mnist_base_vs_base_timed.json` comparison 字段，本审计解析核对一致；verdict=not_evaluated、executed=false、device_access=false）：
- runner.total_ms 38.963→36.902，Δ−2.061ms/−5.29%（speedup 1.056）
- device.graph_launch_avg_ms = runner.launch_sync_ms 1.969→1.757，Δ−0.212/−10.77%（1.121）
- device.instantiate_ms_sum 6.371→6.684，Δ+0.313/+4.91%（0.953）
- runner.launch_ms 0.115→0.275，Δ+0.160/+139.13%（0.418）
- runner.sync_ms 1.854→1.482，Δ−0.372/−20.06%（1.251）

**解释**：base/opt 同配置（base vs base），全部差值为单次噪声，非性能结论（mnist 笔记 §3.6 :171-184）。

### 2.2 googlenet（单窗 timed n=3 对；googlenet 笔记 §4.1/§4.3，`r1c_stats.json` 核对）

每 run（输出 sha 前 16 全为 `0ee0d6f40f6226ad`）：

| run | arm | host_wall | elapsed_s | total_ms | launch_sync | sync | teardown |
|---|---|---|---|---|---|---|---|
| warm_off | off | 21586 | 4.422 | 4315.169 | 185.763 | 184.926 | 1416.892 |
| warm_on | tileir | 21971 | 4.820 | 4714.187 | 187.305 | 186.730 | 1417.034 |
| p1_off | off | 20572 | 3.911 | 3793.528 | 188.700 | 188.189 | 1320.301 |
| p1_on | tileir | 21851 | 4.001 | 3889.237 | 188.191 | 187.507 | 1334.047 |
| p2_on | tileir | 21937 | 4.826 | 4705.603 | 186.883 | 186.303 | 1431.581 |
| p2_off | off | 20792 | 4.810 | 4702.063 | 187.507 | 186.963 | 1415.291 |
| p3_off | off | 21857 | 4.773 | 4658.379 | 188.165 | 187.714 | 1402.543 |
| p3_on | tileir | 22699 | 4.807 | 4706.161 | 187.580 | 187.022 | 1419.114 |

汇总（timed n=3，median/min/max；off vs tileir 中位差；`r1c_stats.json` arms 字段）：

| 指标 | off med/min/max | tileir med/min/max | 中位Δ | Δ% | 比值 |
|---|---|---|---|---|---|
| total_ms | 4658.379/3793.528/4702.063 | 4705.603/3889.237/4706.161 | +47.224 | +1.01% | 1.0101 |
| launch_sync_ms | 188.165/187.507/188.700 | 187.580/186.883/188.191 | −0.585 | −0.31% | 0.9969 |
| sync_ms | 187.714/186.963/188.189 | 187.022/186.303/187.507 | −0.692 | −0.37% | 0.9963 |
| teardown_ms | 1402.543/1320.301/1415.291 | 1419.114/1334.047/1431.581 | +16.571 | +1.18% | 1.0118 |
| host_wall_ms | 20792/20572/21857 | 21937/21851/22699 | +1145 | +5.51% | 1.0551 |
| compile_ms | 977.06/961.54/989.64 | 1015.95/1011.53/1038.11 | +38.89 | +3.98% | 1.0398 |
| local_interpret_ms | 1723.971/1211.927/1744.292 | 1957.023/1604.417/2205.839 | +233.052 | +13.52% | 1.1352 |
| device_elapsed_s | 4.773/3.911/4.810 | 4.807/4.001/4.826 | +0.034 | +0.71% | 1.0071 |

phase 中位（off vs tileir，`r1c_stats.json` phase_* 字段）：plan_parse 647.836/654.062（+0.96%）、alloc 513.841/512.025（−0.35%）、instantiate 753.735/754.908（+0.16%）、launch 0.511/0.579（+13.31%）、stream_sync 187.110/186.702（−0.22%）、post_fnv 1447.484/1459.455（+0.83%）、graph_destroy 1252.417/1277.483（+2.00%）、buffer_free 144.801/141.534（−2.26%）。
配对差（base=off、opt=tileir）：pair1 +95.709ms/+2.52%；pair2 +3.540ms/+0.075%（实际执行 on 先 off 后）；pair3 +47.782ms/+1.03%（§5 :159-165）。

**解释**：tileir 中位 total 高 47.224ms（+1.01%），但两臂 min/max 区间重叠、p1 两臂均比后续低约 800ms（噪声/状态波动）、launch_sync/sync 反而低约 0.6ms——差值与范围同量级，**不能判定 tileir 退化或提升**（§5）。host wall +5.51% 主要来自每 run 重编译/interpret 波动，非纯设备指标。

### 2.3 可直接提取 vs 缺失

- **可直接提取**（证据 JSON/笔记实有字段）：每 run total/launch_sync/sync/teardown/instantiate/launch 与 17 项 phase（googlenet `r1c_stats.json`；mnist TIMING jsonl）、host wall/compile/interpret、device elapsed、精度 max_abs/max_ulp/fail_count、输出/plan/runner sha、boot_id/健康、verdict/gate_evaluated。
- **缺失/未记录**：逐层时间（无 layer 级分解）；arena/内存数字（TIMING schema 无）；运行时实际频率/温度（ambient 未控、无记录）；perf_ab metadata 的 cold/warm 声明字段（mnist 有 warmup/timed 区分但 JSON metadata 未声明——perf_ab LIMITATIONS 第 4 条要求调用方声明）；稳态逐帧推理延迟（均为单次全管线计时，含 compile/load/instantiate/teardown，非推理循环）；ORT GPU/xnnl/手写 FSR4 对照数字。

## 3. 证据强度与限制

1. **同设备同精度但单模型/单窗**：mnist（1 模型、n=1/臂）与 googlenet（1 模型、n=3 对）各单窗，无跨窗复现；boot_id 窗内一致但无跨窗对照。
2. **非手写 FSR4 基线对照**：roadmap 验收 3（:18）对照对象是"当前手写 FSR4 链"；两窗均无手写 FSR4 同图同精度基线（Q22 方案 B 仅诊断，XFG4 为不同图 540x960 31ops，协议 §5）。
3. **无 ORT GPU/xnnl**：ORT CPU f32 基线（23/23）仅诊断，CPU f32 与设备 f16 不可直接相除算加速比（acceptance :623；发布草案 §4 限制 3）。
4. **无逐层时间、未控频**：ambient 频率、无热控、无频点记录；单次计时含大量非 NPU 执行 phase（googlenet total_ms 由 plan_parse/alloc/instantiate/post_fnv/graph_destroy 主导，launch_sync 仅约 187ms）。
5. **short-run 次数**：mnist n=1/臂（协议样本）；googlenet n=3 对（Q22 协议 §3 建议 N=3–5 的下限）；均无跨窗复现。
6. **tileir 覆盖低**：googlenet tileir_ops 57/5283 节点（1.08%）、tile_ops 115（1.57%）——即使有差异也难反映到端到端 total（googlenet 笔记 §2.3；acceptance :623"Gate M2 未达"）。
7. **证据在 ignored artifacts**：两窗证据目录 gitignore（mnist 5.4M / googlenet 约 989MB），不随仓分发；sha 记录于 EVIDENCE_SHA256SUMS.txt 与笔记，复核需本地 artifacts 存在。本审计仅只读抽查、未复跑。
8. **R1c 为历史二进制非默认**：两窗显式 `--runner` 指 `e3fd69a2…`（2026-12-24 构建），非默认 runner；长期默认化待 lead 决策（mnist 笔记 §7）。

## 4. 验收 3（性能）判定建议

**建议：维持 PARTIAL，不可 PASS。** 理由（均可核实）：
- roadmap :18 验收 3 原文："性能：相对当前手写 FSR4 链无系统性退化（图级目标：节点/plan/arena 显著下降，单图端到端延迟目标见 P3/P4）"——对照对象（手写 FSR4 链）在两窗中均无同图同精度基线。
- acceptance :623 现状 PARTIAL；R115 注（:17）明确：mnist+googlenet 仅协议验证，"不构成验收 3 PASS/回归/提升结论；受控同精度 A/B 仍待执行，验收 3 仍 PARTIAL"。
- googlenet 差值（中位 total +1.01%）在噪声内、tileir 覆盖仅 1.08–1.57% 节点；mnist 窗无优化变量。两窗均不能支持"无退化"或"提升"结论。
- Gate M2（roadmap :93"生成内核性能 ≥ 手写 70–80%"）未达，验收 3 与之关联（acceptance :623"Gate M2 未达"）。

**可直接引用的限制性表述**（供发布材料，与发布草案 :6/:83、acceptance :17 一致）：
> "mnist R1c runner base-vs-base 与 googlenet f16 tileir off/on 均为单窗协议验证（googlenet 8 runs 全 exit0、输出 sha 相同；timed n=3 中位 total off 4658.4ms vs on 4705.6ms，+1.01%，范围重叠、未控频），不构成回归/提升结论，也不构成验收 3 PASS；受控同精度 A/B 仍待执行，验收 3 仍 PARTIAL。"

**关闭验收 3 尚缺的最小步骤（仅列出，不执行；需 lead/用户授权）**：
1. 裁决性能基线口径（Q22 方案 A 同设备同精度 A/B 推荐主门禁 / B 手写诊断 / C ORT GPU·xnnl 诊断）与频点策略（发布草案 §6 项 1/2，仍待裁决）。
2. 受控同精度设备 A/B 窗口：同模型同精度、明确优化变量（如 tileir on/off、memplan on/off、R2 reuse-stream）、固定频点（临时可回退）、N≥3–5 对、warmup 排除、先校验 hash/精度后计时（Q22 协议 §3）。
3. 手写 FSR4 链同图同精度基线（方案 B），或明确将验收 3 降级为"图级目标"口径并获 lead/用户确认。
4. ORT GPU/xnnl 基线（诊断，方案 C）。
5. R1c timing runner 默认化裁决（当前需显式 `--runner`，默认 runner 不支持 timing）。
6. 证据归档裁决（ignored artifacts 是否提交，发布草案 §6 项 6）。
7. 明确验收 3 口径是否含 Gate M2（生成内核 ≥70–80%）与常驻/异步流水——独立缺口（acceptance :623/:626-630），关闭验收 3 需 lead 澄清关联。

## 5. 与 Q22 协议、Q31/Q32 host prep 的一致性/差异

- **Q25 事实核实（当前 main `52bde77`）**：`tools/xmnpu_e2e_model.py` 已支持 6 个 `--runner-*` 透传 flag（:3768-3782 定义；:2476-2504 校验，含 reuse/frames 要求 iters=1 约束 :2499-2504）。Q22 协议 :90/:122"e2e 不透传 --timing/--iters"为旧限制，已由协议笔记文末附注（:130，Q25 于 main `3ad1cb4`/commit `51ac5db` 合入）解除。**两 ds 窗实际使用 `--runner-timing` 透传，与当前事实一致。**
- **p4_queue 仍不透传**：`tools/xmnpu_p4_queue.py`:889/:947 仅记录 `runner_args_tail`（末 12 项），无 `--runner-*` 透传——与协议附注、host-prep 一致。
- **2 处陈旧表述（不改，留集成批次）**：
  1. `docs/xmnpu-v1.0-release-notes-draft.md`:86 限制 4 仍称"e2e 不透传 timing/iters…A/B 计时需手动设备命令或未来工具扩展"——与其自身 :6（头部已记 ds 两窗完成）、:182（R114 Q25 合入）矛盾，也与 ds googlenet 实际用 `--runner-timing` 的事实矛盾。
  2. `tools/xmnpu_perf_ab.py`:53 LIMITATIONS 第 3 条旧文称“二者不透传 --timing/--iters”；对 e2e 已过期（Q25 已透传），对 p4_queue 仍正确。R117 集成已修正文案为“p4_queue 仍不透传；e2e 已支持 --runner-* 透传；工具仍 host-only 不驱动执行”。
- **Q31 vs ds googlenet 主机数据**：plan sha/bytes/nodes/tileir 计数/tile_elf/model/golden/input sha/guard missing=[] warnings=1 一致（googlenet 笔记 §6 :166-171）；差异：Q31 off guard elfs resolved=16 vs ds 轮 15（未追查）；compile/interpret ms 不同（主机负载差异，仅参考）。Q31 当时 e2e 未透传 `--runner-timing`（该轮用手动命令），本轮用 Q25 能力。
- **mnist 笔记 vs Q31 主机复验**：plan sha `5c650c473905…`/26354B 与 local max_abs `0.005829215049743652`/max_ulp 10/fail 0 一致（host-prep mnist 复验节；mnist 笔记 §4 :198-207）。
- **perf_ab 工具边界**：Q23 `tools/xmnpu_perf_ab.py`（main `dd544fa`）host-only（executed=false/device_access=false）、schema `xmnpu.perf_ab.v1`、8 指标 comparison、verdict 默认 not_evaluated（仅显式阈值才 pass/fail）；Q22 §6 提案字段（plan_sha/tile_backend/precision/input_sha/health/cold-warm/runner sha）须调用方经 metadata 填入——两 ds 窗均经 metadata 填入（mnist 报告 20B payload sha `0c602f48…`；googlenet `reports/perf_ab/pair{1,2,3}.json`）。

## 6. 遗留问题

1. 发布草案 :86 与 perf_ab LIMITATIONS 第 3 条陈旧表述——建议集成批次修正（本任务不改）。
2. Q31 off guard elfs resolved=16 vs ds 轮 15 差异未追查（低风险，主机侧）。
3. R1c timing runner 默认化待 lead 决策（mnist 笔记 §7）。
4. ignored artifacts（mnist 5.4M / googlenet 约 989MB）是否归档待裁决（发布草案 §6 项 6）。
5. densenet121 tileir off/on 单窗（更高覆盖建议）与控频/热控窗口待 lead 批准（googlenet 笔记 §8；mnist 笔记 §7）。

---
_审计生成：2026-12-28，Q34（local-qwen4-perf-results），worktree `qwen/v1-perf-ab-results`，基线 main `52bde77`（R115）。只读审计：未触设备/adb/su/NPU，未改代码/测试/夹具/文档计数，未 push；证据目录仅只读抽查。_