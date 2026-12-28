# xmnpu v1.0 同精度设备性能 A/B 协议（设计稿，未执行）

> 只读审计 + 方案文档（不改代码、不触设备、不 push）。供 lead 裁决与后续真机窗口使用。
> 审计基准：worktree 分支 `qwen/v1-perf-protocol`，HEAD=main `243a8f7`（2026-12-28）。
> 权威口径：`notes/xmnpu-general-compiler-roadmap.md` §0（验收 3：性能相对手写 FSR4 链无系统性退化）。
> **本文件所有命令模板与计划均未执行**；不得把计划当结果。

## 1. 现状与 PARTIAL 原因

验收 3 当前判 **PARTIAL**（`notes/xmnpu-v1-acceptance.md` §0:609、§1.3:698–720；发布矩阵 `git show c9c55c7:notes/xmnpu-v1-release-matrix.md` §1 行3/§4.1/§5）。

**已证（有真机/离线证据）**：
- FSR4 4.0.2 1080p 全链真机：自动 62 段、14/14 逐位 0 mismatch、device 167.9s、instantiate 25,082.5ms、launch 10,991.1ms（`models/reports/p3_fsr4_1080p_device_3.json`）；960x544：88.9s、inst 8,501.9ms、launch 2,371.1ms、12 段。
- 默认 `--memplan` 内存 4.11×（6,093.2→1,482.3 MB），新默认真机抽验 6/6 PASS（`models/reports/p3_memplan_spotcheck_2.json`）。
- IO 路径真机 A/B（`models/reports/p3_fsr4_io_bench.json`，schema `xmnpu.p3.fsr4_io_bench.v1`）：960x544 legacy wall 46.7s → opt_warm 36.7s（-21.4%）；1080p 260.7→196.2s（-24.7%）；instantiate/launch 三变体噪声内不变（IO 不改 NPU 计算）；14/14 逐位一致；boot_id 不变。
- R2M 多帧真机 3 帧 PASS（`notes/xmnpu-p3-runner-r1.md` §4.10）：frame total 92.893/96.077/92.839s，frame1/2 `alloc_calls=0`/`mod_loads=0`，输出与 R0 baseline 逐位一致。
- ORT CPU 单线程 23 模型 f32 基线 23/23 ok（`notes/xmnpu-ort-baseline.md`；warmup=2、iterations=5、`intra/inter_op_num_threads=1`）。
- 12-28 复跑 15/15 device pass（`notes/xmnpu-p4-device-rerun-20261228.md`，main `260e716`）：compile sum 18,927.31ms、instantiate sum 25,911.273ms。

**缺失（PARTIAL 根因）**：
- **同精度设备 A/B**：现有性能快照均为 base 测量基线，无"优化 vs 基线"同精度整模型设备对比（`notes/xmnpu-p4-evidence-matrix.md` §5 `same_precision_device_ab` gap；`notes/xmnpu-p4-bench.md` §6）。
- **跨快照不可比**：`p4_bench.json`（generated_at 2026-12-21T23:46:59Z，reports_dir 主仓）vs `p4_device_bench_20261222_100852.json`（2026-12-22T02:18:29Z，reports_dir `/tmp/xmnpu_p4_queue_1012/reports`）——不同 run，不可直接比或算加速比（evidence-matrix §4）。
- **ORT CPU f32 与设备 f16 不可直接比**：精度路径/执行单元/搬运边界/测量方式不同（`notes/xmnpu-ort-baseline.md` §1 明示）。
- **缺 ORT GPU / xnnl 基线**：ORT 仅 `CPUExecutionProvider`；`models/reports` 下无 xnnl 报告（evidence-matrix §5）。
- **手写 FSR4 链无同图同精度可复现 A/B**（见 §2 选项 B）。
- 异步流水/常驻 runner 未实现；Gate M2（生成内核 ≥手写 70–80%）仅单 kernel 探针 0.82ms vs 0.91ms≈0.90×，非门禁、非全模型 A/B。

## 2. 基线方案选项（≥3）

**A) 同一设备、同精度、优化前后真机 A/B（推荐主门禁）**
- base 臂 = 稳定 main（`260e716`，12-28 复跑基线）默认 plan；opt 臂 = 默认 `--memplan` / `--tile-backend tileir` / 自动分段 / R2 `--reuse-stream --frames N`。
- 同模型、同输入 golden（固定种子）、同 runner 二进制、同精度、同频点、同 timeout。
- 理由：唯一可用现有工具直接执行、直接填补 `same_precision_device_ab` gap 的选项；所有编译/推送/持锁/计时命令已存在。
- 需授权：真机窗口 + `.devlock` 持锁（AGENTS §2）；lead GO。

**B) "手写 FSR4 链"作为参考（诊断，非门禁）**
- 现状：手写链有真机计时但为**不同图**——`notes/o3-npu-perf-v4.md` XFG4 540x960（31 ops=20 CONV+3 QUANT+7 CONCAT+1 GATHER，8.801 GMAC/帧）：1530MHz CU4P2 21.4–21.8ms；440MHz ambient 34.1–35.1ms；`SetDefaultPerformance(5)`@440MHz → 20.5–22.7ms（逐位 golden）；计时仅 launch+sync（不含 init/staging）。`notes/o3-npu-e2e-opt.md` V4/V5 frameloop NPU run≈17.4ms（GPU 频率为必须标注变量）。
- NBG/TIM-VX 路径在 O3 **不可执行**（`notes/npu-fsr4-nbg.md` §8：libNPURuntime/libNBGlinker/OVXLIB 为 O1 遗留，ioctl 集合与 O3 hpc-rpc 无交集）——非可用参考。
- 结论：**无同图同精度可复现脚本/报告**；手写链数字只能作外部参照（图/精度/边界/频点均不同）。要成为真门禁需在同图上重建手写基线——当前无脚本（XFG4 probe 为不同图），短期不可得。**需 lead 裁决口径**。

**C) ORT CPU/GPU、xnnl 仅作诊断/外部参照**
- ORT CPU 已有（f32、host、单线程）；ORT GPU 无基线；xnnl 无报告。
- 精度/执行单元不同，**不得相除算加速比**；仅作外部诊断参照。
- 补 ORT GPU 需 host GPU EP/授权；补 xnnl 基线需设备窗口。

**推荐**：主门禁 = A（同精度设备 A/B）；B/C 为诊断项。需用户授权/口径裁决：真机窗口、频点策略、ORT GPU/xnnl 补基线、手写链口径。

## 3. 测量口径

- **同设备/驱动/频点**：设备 `192.168.233.158:5555`；root 状态 `su -c id` uid=0、boot_id 前后不变；同 runner 二进制 sha；同 plan sha（每臂）；同输入 golden sha；同精度（逐模型声明 f16/i8）；同 tile_backend；同 timeout。频点：默认 ambient（440MHz）或临时 hold（`/dev/npu_freq_qos_min`，root、保持 fd、可回退——AGENTS §2 临时可回退、不常驻）；A/B 两臂必须同频点；记录 cur 频率。`SetDefaultPerformance(5)` 为 mida API（手写 probe 用），编译器 runner 未暴露——开放问题。
- **热身**：1 次 warmup frame/iteration 排除（frame0 cold：alloc/module_load）；随后 N=3–5 次测量迭代；cold vs warm 分开报告。
- **统计量**：median 为主指标，min/max 为界；分段 instantiate/launch/sync 求和 + graph-launch avg；wall（host `perf_counter`）与 device core 分离。
- **排除 frame0/setup/IO upload 的分离指标**：stage s、push s、pull s vs runner s vs device core ms——沿用 `p3_fsr4_io_bench` 口径。
- **精度一致性门槛**：A/B 两臂必须同一数值语义——同 plan 精度、同输入 golden sha、输出比对逐位（i8/量化）或声明 atol/rtol 内（f16）；**先校验 hash/精度（md5/fnv64/误差表）通过后再计时**（AGENTS §5）。
- **并发/持锁/超时/异常停机**：单设备任务串行；`flock -x 0` 持 `/data/local/tmp/fsr4_npu/.devlock`；每 run 带 `timeout`（15 模型 150s、1080p 多帧 900s）；前后健康检查（boot_id、MemAvailable、/data free、root uid）；rc≠0/timeout/健康异常即 fail-stop，不重试同配置，不重启设备。

**指标分层（A/B 报告必须分列，不得混算）**：

| 层 | 指标 | 来源 | 备注 |
|---|---|---|---|
| host 墙钟 | `wall_run_s`、`all_steps_elapsed_s`、stage s、push s、pull s | 报告 `steps[].elapsed_s` | 含 adb/初始化；与 device core 分离 |
| device core | `instantiate_ms_sum`、`sync_ms_sum`、`graph_launch_avg_ms` | device.log 正则（`parse_device_log`） | 分段求和；NPU 计算本体 |
| runner 阶段 | TIMING 各 phase ms + counters | runner `--timing`（`xmnpu.runner.timing.v1`） | alloc/input_load/module_load 等归因 |
| 精度 | `max_abs`、逐位 diff、输出 sha256/fnv64 | compare + 输出文件 | 先校验后计时 |
| cold/warm | frame0 vs frame1..N | R2 `--frames`/`--reuse` | frame0 含 alloc/module_load，排除出 warm 统计 |

## 4. 执行命令模板（**未执行**）

```bash
# 0) 编译 + 本地预检（host-only，不触设备）
cd "/vol1/1000/DeepSeek 工作区/小米Pad项目"
tools/mlvenv/bin/python tools/xmnpu_e2e_model.py --models <id> --local-only   # compile+interpret+guard+staging
tools/mlvenv/bin/python tools/xmnpu_e2e_model.py --models <id> --dry-run      # 仅 compile+IO 契约

# 1) 推文件到设备（仅 /data/local/tmp/fsr4_npu）
adb -s 192.168.233.158:5555 push <work_dir>/plan.xkg      /data/local/tmp/fsr4_npu/<dir>/plan.xkg
adb -s 192.168.233.158:5555 push <work_dir>/elfs          /data/local/tmp/fsr4_npu/<dir>/elfs
adb -s 192.168.233.158:5555 push <work_dir>/inlist.txt    /data/local/tmp/fsr4_npu/<dir>/inlist.txt

# 2) 设备执行（su -c + flock .devlock + timeout；--timing 输出 TIMING JSON 行）
adb -s 192.168.233.158:5555 shell \
  "su -c '{ flock -x 0; cd /data/local/tmp/fsr4_npu/<dir> && LD_LIBRARY_PATH=/vendor/lib64:/system/lib64 timeout 150 ./xmnpu_kgraph_run --plan plan.xkg --elf-dir elfs --in-list inlist.txt --out-file <buf>:outputs/out_0.bin --timing --iters 3 --quiet; } 0< /data/local/tmp/fsr4_npu/.devlock'"

# 3) 拉回输出 + 校验 hash/精度（先于计时采信）
adb -s 192.168.233.158:5555 pull /data/local/tmp/fsr4_npu/<dir>/outputs/out_0.bin <work_dir>/outputs/
sha256sum <work_dir>/outputs/out_0.bin   # 对比 golden / baseline 臂；逐位或声明容差内才计计时
```

- 输出 JSON 路径与字段：runner `--timing` 输出 `TIMING {json}`（schema `xmnpu.runner.timing.v1`，阶段 plan_parse/alloc/alloc_init/input_load/module_load/build/inspect/instantiate/launch/stream_sync/device_sync/post_fnv/dump/write/graph_destroy/buffer_free/mod_unload + counters nodes/edges/bufs/segments/inst_calls/launch_calls/alloc_bytes/fnv_buffers/out_bytes）；device.log 用 `tools/xmnpu_bench.py` 的 `_RE_INST`/`_RE_SYNC`/`_RE_GL` 正则解析（`midaGraphInstantiate -> N exec=… (X ms)`、`LaunchGraphAsync=… StreamSync=… DeviceSync=… (X ms)`、`graph-launch nodes=N iters=N avg=X ms`）。
- 注意（历史，Q25 前）：`tools/xmnpu_e2e_model.py` 当时**不透传 `--timing`/`--iters`/`--reuse`**（runner_args 内部构建，tools/xmnpu_e2e_model.py:2525–2646 旧口径）；Q25（main `3ad1cb4` / `51ac5db`）后已支持 6 个 `--runner-*` 透传（见本文末附注与 `notes/xmnpu-e2e-runner-flags.md`），A/B 计时可经 e2e device 模式透传；本节手动命令仍保留为后备/复核模板。

## 5. 最小可行首轮（推荐，未执行）

- **协议验证**：`mnist`（最小，12-22 all_steps 0.71s）——端到端验证计时解析 + 精度门禁 + 持锁纪律，风险最小；每臂约 1–2 min。
- **实质 A/B**：`densenet121` 或 `googlenet` 的 `--tile-backend off` vs `tileir`（f16、同模型同精度、仅 tile_backend 不同）——直接对应 Gate M2"生成内核 ≥手写 70–80%"与同精度设备 A/B。densenet121 12-22 all_steps 26.271s、googlenet 11.811s；×2 臂 ×(1 warmup+3 测量) ≈ 10–15 min。风险：tileir 仅覆盖 googlenet 1.08–1.57% 节点，计时差可能在噪声内——这本身是发现。
- **备选**：FSR4 960x544 base vs R2 `--reuse-stream --frames 3`（R0 baseline 数字已有：legacy wall 46.7s；R2M 1080p frame ~93s）；960x544 每次约 45s × 变体。
- **队列替代**：若走 `tools/xmnpu_p4_queue.py`（dry-run + 冻结快照 sha 校验 + fresh local-only preflight + guard/staging + `.devlock`/timeout/health/快照 + fail-stop），可复用其 15 模型队列纪律，但该队列当前不传 `--timing`，A/B 计时仍需手动命令或扩展。
- **所需授权**：真机窗口 + `.devlock` 持锁（AGENTS §2）、lead GO；频点策略需 lead 裁决。

**首轮估算（未执行）**：

| 轮次 | 模型/工作负载 | A/B 类型 | 预计设备时间 | 风险 | 授权 |
|---|---|---|---|---|---|
| 1 协议验证 | mnist | base vs base（仅验证计时/精度/持锁管线） | ~2–4 min | 极低 | lead GO + 持锁 |
| 2 实质 A/B | densenet121 或 googlenet | tileir off vs on（f16） | ~10–15 min | 低（差异可能在噪声内） | lead GO + 持锁 |
| 3 备选 | FSR4 960x544 | base vs R2 reuse-stream | ~5–10 min | 中（多帧/段） | lead GO + 持锁 + 频点裁决 |

## 6. 主机侧脚本/报告设计（不改代码，仅提案）

- **报告 JSON schema 提案** `xmnpu.perf_ab.v1`：`protocol_version`、`generated_at`、`device{serial,boot_id,root_uid,freq_mhz,driver}`、`runner{binary_sha,args}`、`arms[{arm_id,label,plan_sha,tile_backend,precision,input_sha,timing{…},outputs{sha256/fnv64,bitwise_equal}}]`、`stats{median/min/max per metric}`、`cold_vs_warm`、`exclusions`、`health{pre/post}`、`verdict{pass/fail,gate}`、`executed`/`device_access` 标志。
- **工具修改点**：扩展 `tools/xmnpu_p3_compare.py` 加设备 timing 输入（解析 TIMING JSON 行 / device.log），或新增 `tools/xmnpu_perf_ab.py`；从 runner `--timing` 输出（schema `xmnpu.runner.timing.v1`）与现有 `parse_device_log` 正则解析；扩展 `tools/xmnpu_bench.py` 加 A/B 配对。
- **现状缺口**：`tools/xmnpu_p3_compare.py` 目前只做 compile-mode 对比（plan/段/内存/stat + local golden numpy interpret），`device_access=False`，**不是设备 A/B 计时**（已核实 tools/xmnpu_p3_compare.py:4–9、607–608）。

## 7. 开放问题 / 未验证项（不能把计划当结果）

- 频点策略：ambient vs 临时 hold；`SetDefaultPerformance(5)` 在编译器 runner 是否可用（未暴露）。
- 手写链能否在同图重建（无脚本；XFG4 probe 为不同图）——短期不可得，需 lead 裁决。
- ORT GPU 在 host 是否可用（当前 ORT 仅 CPUExecutionProvider；GPU EP 需构建/授权）。
- xnnl 基线：无报告；xnnl 路径性能未入矩阵。
- R2M frame 计时：1080p frame total ~93s，per-frame device core vs wall 分离需 TIMING 解析。
- tileir A/B 差异是否可测（高于噪声）——未验证。
- e2e 工具不透传 `--timing`/`--iters`——历史限制（Q25 前）；Q25 后 e2e 已支持 `--runner-*` 透传（见文末附注），手动命令保留为后备模板。
- 本文件所有命令模板与首轮计划**均未执行**；无新真机数据。

---
_最后更新：2026-12-28（只读审计 + 协议设计稿；未触设备、未改代码、未 push）。_

## 附注（2026-12-28，Q32 刷新）

- Q25 e2e runner flags 已于 main `3ad1cb4` 合入（commit `51ac5db`）：`tools/xmnpu_e2e_model.py` 现支持 `--runner-timing`/`--runner-iters`/`--runner-reuse`/`--runner-frames`/`--runner-reuse-stream`/`--runner-quiet` 六个透传 flag（详见 `notes/xmnpu-e2e-runner-flags.md`）。**本文 §4「e2e 工具不透传 `--timing`/`--iters`」的限制已解除**（§7 限制清单中对应条目同样不再适用于 e2e；`xmnpu_p4_queue.py` 仍不透传）。
- 最新主机准备（flag 核对、mnist/densenet121 主机复验、设备窗口执行清单与推荐命令、runner 前置条件）见 `notes/xmnpu-v1-perf-ab-host-prep.md`（Q32 刷新版）。协议主体未改写。