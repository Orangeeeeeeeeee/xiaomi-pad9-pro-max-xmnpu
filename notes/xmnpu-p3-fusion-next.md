# P3 融合后续设计与 FSR4 1080p runner 时间构成（task-108）

> task-108（owner kc-model）· 2026-12-22 · **host-only / 无新设备窗口**
> 关联：`notes/xmnpu-p3-fusion.md`（conv_affine 与真机 A/B §4.4）、`notes/xmnpu-p3-bench.md`、
> `notes/xmnpu-p3-memory.md`、`notes/xmnpu-toolchain-status.md` §16.3/§22、`notes/xmnpu-p4-final.md`
> 证据：`models/reports/p3_fusion_ab_20261222.json`、`artifacts/xmnpu/p3fusion/fusion_next_survey.json`、
> `artifacts/xmnpu/p3fusion/survey_fusion_next.py`、`models/reports/p3_fsr4_io_bench.json`
> 本文只做收益量化、契约/验收设计与 runner 方案分析；**未实现**新融合内核或 resident/async runner，未改 C++ 默认行为。

## 1. 15 模型单 kernel 点式融合收益量化

### 1.1 口径与数据

- 工具：`artifacts/xmnpu/p3fusion/survey_fusion_next.py`（sha256 `7b7fd974…`，4,065B），对 15 个 v1 模型
  `import_onnx(default_batch=1)` 后比较两条管线：
  - `default`：默认 passes（`fold/simplify/identity/fuse/dce`）；
  - `affine`：`AFFINE_PASSES`（多 `conv_affine`，再 `fuse/dce`）。
- 统计对象是 `FusedPointwise` 组（`fuse` pass 产生的多算子链），不是运行时内核：`groups` 组、`subops` 子算子数、
  `intermediate_bytes` 链内中间值总字节、`avoided_traffic_bytes = 2 × intermediate_bytes`（单 kernel 融合后省去中间写+读），
  `node_savings_if_single_kernel = subops - groups`。
- 完整数据：`artifacts/xmnpu/p3fusion/fusion_next_survey.json`（sha256 `431196ad…`，89,789B，
  schema `xmnpu.p3.fusion_next.survey.v1`）。

### 1.2 逐模型结果（default → affine）

| 模型 | default groups/subops/interB/avoidB | affine groups/subops/interB/avoidB | conv_affine fold/removed |
|---|---|---|---|
| candy | 0/0/0/0 | 0/0/0/0 | 0/0 |
| densenet121 | **121/363/125,339,648/250,679,296** | **62/186/84,396,032/168,792,064** | **59/177** |
| efficientnet_lite4 | 0/0/0/0 | 0/0/0/0 | 0/0 |
| emotion_ferplus | 13/28/4,161,536/8,323,072 | 3/8/32,768/65,536 | 10/10 |
| googlenet | 0/0/0/0 | 0/0/0/0 | 0/0 |
| inceptionv1 | 0/0/0/0 | 0/0/0/0 | 0/0 |
| mnist | 2/4/37,632/75,264 | 0/0/0/0 | 2/2 |
| mobilenetv2 | 0/0/0/0 | 0/0/0/0 | 0/0 |
| mosaic | 0/0/0/0 | 0/0/0/0 | 0/0 |
| resnet18_v2 | 0/0/0/0 | 0/0/0/0 | 0/0 |
| shufflenetv2 | 0/0/0/0 | 0/0/0/0 | 0/0 |
| squeezenet11 | 0/0/0/0 | 0/0/0/0 | 0/0 |
| super_resolution | 0/0/0/0 | 0/0/0/0 | 0/0 |
| tinyyolov2 | 1/2/2,076,672/4,153,344 | 1/2/2,076,672/4,153,344 | 0/0 |
| ultraface_rfb320 | 5/12/519,360/1,038,720 | 5/12/519,360/1,038,720 | 0/0 |
| **合计** | **142/409/132,134,848/264,269,696** | **71/208/87,024,832/174,049,664** | **71/189** |

### 1.3 链结构与可行性判断

- **densenet121**：default 121 组全部是长度 3 的 `Mul + Add + Relu`；`conv_affine` 折叠 59 组后剩 62 组同型链
  （62 组/186 子算子，删 124 个节点，链内中间值 124 个/84.4MB，单 kernel 可省 168.8MB 读写流量）。
  这是全清单最大收益来源（占 affine 总 avoided traffic 的 97.0%）。
- **emotion_ferplus**：default 13 组（11 条长度 2 + 2 条长度 3；Add×12/Relu×12/Dropout×2/Sub×1/Div×1）；
  affine 后剩 3 组（1 条长度 2 + 2 条长度 3；Add×2/Relu×2/Dropout×2/Sub×1/Div×1），收益 65,536B。
- **ultraface_rfb320**：5 组（3 条长度 2 + 2 条长度 3；Mul×4/Add×3/Div×2/Relu×1/Exp×1/Sub×1），519,360B。
- **tinyyolov2**：1 组长度 2 `Mul + Add`，2,076,672B；**mnist**：default 2 组 `Add + Relu`，affine 后 0 组。
- **其余 10 个模型**：没有 `FusedPointwise` 组（0 收益），不应为它们引入额外融合开销或默认行为变化。

### 1.4 TileIR 约束与内核/Pass 设计建议

当前 `tools/xmnpu_tileir.py` v1 pointwise 表达式约束（已读源码）：

- 数据输入只有 `a`/`b` 两个 vreg（`ld("a")`/`ld("b")`）；右操作数必须是叶子（`c()`/`ld()`），不能是复合表达式；
  常量 `c()` 是标量，`rowparam`/`param` 仅 f32；`abs` 只支持叶子。
- 原生表达式 op 支持 add/sub/mul/min/max/relu/clamp/neg/abs；**没有 div/exp/pow**；f16/f32 逐元素；
  `_PointwiseEmitter` 的 v1 模式每行 load 两个输入，超出需扩展或多 kernel。
- 因此不能直接假设“FusedPointwise 组 = 一个现有 TileIR kernel”：
  - `tinyyolov2` 的 `Mul + Add` 若两个操作数都是数据张量（或一个常量向量），可用 v1 表达；
  - `densenet121` 的 `Mul + Add + Relu` 需要 3 个输入（x、per-channel Mul 常量、per-channel Add 常量）→
    需扩展 pointwise 支持第三数据操作数/常量向量加载（或改为 `x*mul + add` 的 affine 表达式 + relu），否则只能保持多 kernel；
  - `emotion_ferplus`/`ultraface` 的 Div/Exp/Sub 链需要扩展 TileIR 表达式（Div/Exp）或保持回退，不应强行单 kernel；
  - 所有 per-channel 常量广播、f16 舍入顺序和累加顺序必须显式声明，不能静默改数值。

建议分两阶段：

1. **Phase F1（低风险，先做 densenet/ultraface 共同子集）**：为 TileIR pointwise 增加“第三常量向量操作数
   （常量缓冲加载）”与 `div`/`exp` 表达式的明确支持范围；`fuse` 仍保持默认关闭的 opt-in，只有 lowering 明确
   支持该 `attrs["ops"]` 链时才发射单 kernel，否则保留现有 `expand_fused` 展开（回退要计数并写入报告，
   不得静默降级或产生错误 plan）。
2. **Phase F2（可选）**：对 emotion/ultraface 的 Div/Exp 链补齐后端；对不支持的链明确列出 `fusion_next_unsupported`
   统计，供下一轮优先级决策。

**验收口径（建议，需 lead 确认）**：

- 默认路径不变：未启用 opt-in 时 15 模型 plan sha/bytes 与现有冻结值一致；`--opt` 默认仍不含新 pass。
- 单 kernel 融合必须 opt-in，报告 `fusion_kernel` 统计（组数/子算子数/跳过/回退原因/预计省流量）；每个模型
  至少 densenet121、tinyyolov2、ultraface_rfb320 做 local golden + 真机 A/B（同参数）。
- 数值：由于单 kernel 合并会改变 f16 舍入次数，允许声明“非逐位一致”，但 local/device golden `fail_count=0`
  且 max_abs/max_ulp 与 base 同量级；若无法满足则保持多 kernel 回退。逐位一致仅作为可选模式（若可做到）。
- 收益目标：densenet121 affine 组 62 组全部单 kernel 时最多删 124 节点、省 168.8MB 读写（理论值）；
  实际验收以 local interpret 节点数/内存统计 + 真机 runner 时间对比为准，不以理论流量代替实测。

## 2. FSR4 1080p runner 104s 时间构成

### 2.1 数据来源与总览

- 数据：`models/reports/p3_fsr4_io_bench.json`（FSR4 IO A/B，1080p `opt_warm` 与 `opt_cold`、`legacy` 同输入），
  以及本次解压的 `device.log`：`/tmp/xmnpu_p3fusion_build/opt_warm_1080.log`
  （71,700,810B，798,076 行；来源 `/tmp/kc_p3_run/fsr4_io_opt_20261222_175847/out/device.log`，`run_ts=20261222_175847`）。
- 1080p `opt_warm` 关键报告字段：plan `c1d51098…` 118,404,990B，report `nodes=128,698`（IR 节点），
  `inputs=12,019`，62 段；`runner_seconds=128.0`（整条 host record 墙钟，含记录层开销），
  `stage_s=19.162`（分段/打包/stage 阶段），`runner_s=103.987`（adb shell 执行 runner 的耗时），
  `pull_s=1.779`（拉回输出/证据），`wall_s=196.2`；`upload_bytes=0`（io-cache 55/55 复用），
  `input_files=55`，输入文件总字节 1,841,414,144（1.84GB），输出 101,663,744B（14 个 f16 输出，逻辑 14 个）。
- 同报告 960x544 `opt_warm`：plan 22,262,534B/27,369 nodes/1,804 inputs/12 段；`instantiate_ms=4,196.4`，
  `launch_ms=2,361.0`，`runner_seconds=24.1`，`wall_s=36.7`，`stage_s=4.689`，`runner_s=18.106`，
  `pull_s=0.621`。

### 2.2 runner_s 103.987s 的日志级分解

runner 日志（`--no-inspect`，无逐阶段计时）中可精确抽取的时间只有 instantiate 与 launch/sync：

| 阶段（62 段合计） | 时间 | 占比 | 证据 |
|---|---:|---:|---|
| graph create + instantiate（`midaGraphInstantiate...`） | **25.603s** | 24.6% | 62 条 `midaGraphInstantiate` 行；min 240.281ms / median 435.379ms / max 459.424ms |
| `LaunchGraphAsync` + `stream_sync` + `dev_sync` | **11.024s** | 10.6% | 62 条 `midaGraphLaunchGraphAsync` 行；min 35.92ms / median 172.944ms / max 975.159ms；末尾 `graph-launch nodes=185541 iters=1 avg=11024.117 ms` |
| **未计时残余（解析/内存/IO/日志/fnv/输出等）** | **67.36s** | **64.8%** | `runner_s 103.987 - 25.603 - 11.024` |

辅助观测：

- 日志行数 798,076：`node` 185,541 行（25.29MB）、`midaGraphAddKernelNode` 185,541（14.83MB）、
  `midaGraphAddDependencies` 423,564（31.33MB）、`alloc` 1,469 行、`buf` 1,469 行、`wrote out` 14 行；
  `plan: plan.xkg nodes=185541 edges=558244 bufs=353855`。注意报告 `nodes=128,698` 是 IR 节点，
  runner 实际处理 185,541 个 lowering 后节点。
- `alloc` 总分配 2,177,404,928B（全部 `init=0`）；`buf` 行对应总 size 2,174,866,816B；
  即 runner 在 post-run 对 1,469 个 buffer 做 `read_buf` + `fnv64` + `changed_vs_0x55` 时读取约 2.17GB。
- 960x544 `opt_warm` 的残余为 `18.106 - 4.196 - 2.361 = 11.549s`，日志 14,202,354B/160,140 行，
  `nodes=33,945`/`deps=91,279`；与 1080p 残余 67.36s/798k 行近似线性（960: 72µs/行；1080: 84µs/行），
  提示逐行文本处理/日志输出/节点与依赖创建/缓冲扫描占主导，但**无逐阶段计时，不能把 67.36s 精确拆分**。
- 1080p `opt_cold` 的 `runner_s=105.068`、`wall=226.9`（上传 1.84GB 摊入 wall，runner_s 仅多 1.081s 缓存差异）；
  `legacy` 1080p `runner_s=145.11`、`wall=260.7`（输入为逐成员 hex/分文件 staging，读放大与解析更多）。
- 报告 wall 与 runner_s 的差额（约 71s）包含记录层开销（健康检查、adb 调用、快照、日志拉取/解压、
  `runner_seconds` 的 128.0s 与 `runner_s` 103.987s 的口径差等），本次未逐项计时；不要把它全部归因于 runner。

### 2.3 runner 源码行为（`tools/npu/src/xmnpu_kgraph_run.cpp`）

- `run_plan_on` 每次调用：`std::getline` 逐行解析 118MB 文本 plan；`in_list` 去重后对输入文件
  `std::ifstream` 读入并 `write_buf`（1080 输入 1.84GB）；逐段建图/instantiate/`LaunchGraphAsync`+
  `stream_sync`+`dev_sync`（顺序等待，无 host/NPU 重叠）；post-run 对全部非 alias buffer 读回、算 fnv64、
  统计 changed（2.17GB）；输出 `read_buf`+`fwrite`（101.7MB）；node/addnode/deps 的 printf 无 quiet 开关，
  `--no-inspect` 仅跳过 graph 检查，不减少这些日志。
- `--batch` 模式：只创建一个 `Rt`（device+stream）；`run_batch` 对每个 job 调 `run_plan_on(..., keep_mods=true)`，
  因此模块/函数加载跨 job 复用；但每个 job 重新读 plan、重新 alloc buffers、重建图/instantiate/launch，
  job 结束 `free_all_bufs()`；全部结束才 `unload_all_mods()`；失败即停；**没有 plan/graph/buffer 复用、没有跨 job
  异步重叠、没有逐阶段计时**。所以 `--batch` 只省 Rt 初始化与模块加载，不省 67s 残余与 25.6s instantiate。
- 1080p 分段来自自动分段（`PLAN_SPLIT_SEGMENT_NODES=3000`、`PLAN_SINGLE_INSTANTIATE_MAX_NODES=7081`、
  `PLAN_SEGMENT_SAFE_ARGBYTES=1400000`），不是手工 `--split-nodes`；62 段 = 61×3000 + 2541 节点，
  每段 1 次 instantiate+launch。960p 使用 `--split-nodes 3000`。

### 2.4 常驻/异步 runner 方案与收益上限

**原则**：默认 one-shot 行为不变；任何 C++ 改动 opt-in、先 host/静态检查，再经 lead 批准最小设备窗口验证；
不改 ABI/描述符/guard 语义；复用既有 `--batch` 的 `keep_mods` 已验证路径。

1. **R0 已实现（task-110，opt-in，默认路径不变）**：`tools/npu/src/xmnpu_kgraph_run.cpp` 新增
   `--timing` 与 `--quiet`（原设计的 `--phase-timers` 定名改为 `--timing`）：
   - `--timing` 在 plan 结束（及 batch 每个 job 结束）输出一行 `TIMING {json}`，schema
     `xmnpu.runner.timing.v1`，含 `plan_parse`/`build`/`instantiate`/`input_load`/`launch`/
     `stream_sync`/`device_sync`/`post_fnv`/`dump`/`write`/`graph_destroy`/`buffer_free`/`mod_unload`/
     `alloc`/`alloc_init`/`module_load`/`inspect` 阶段毫秒、`total_ms`、`upload_ms`（固定 0，上传在 host
     adb 侧，不在 runner 内）与 counters（plan_lines/bytes、nodes、edges、bufs、segments、inst_calls、
     launch_calls、graph_nodes、graph_deps、mod_loads、elf_bytes、alloc_calls/req_bytes/bytes、
     input_files/unique_files/read_bytes/write_bytes、fnv_buffers/bytes/skipped、out_files/bytes、
     dump_calls/bytes）；batch 末尾另输出 `BATCH_TIMING`（schema `xmnpu.runner.batch_timing.v1`，
     jobs/mod_unload_ms）。
   - `--quiet` 抑制 node/addnode/deps/alloc/graph create/instantiate/buf fnv/elf/module 成功日志，保留
     `plan:`、`graph-launch`、`wrote` 摘要、错误、`RUNNER_EXIT`；同时跳过全量 post-run fnv/changed
     扫描并输出 `buf-summary skipped (--quiet): N non-alias buffers; fnv64/changed_vs_0x55 not computed`。
     `--quiet --timing` 时 `fnv_skipped=1`。默认（不带任一 flag）输出与旧 runner 逐行一致（归一化地址/耗时）。
   - 这是后续优化的验收基线；日志体积预计从 71.7MB 降到 KB 级（实测待设备窗口）。
2. **常驻 runner（Phase R1，核心收益；task-110 只完成设计，尚未实现）**：新增 opt-in `--serve`/`--loop`
   （或 `--repeat N` 模式）：
   - 进程启动后只创建一次 `Rt`、加载一次模块/函数、解析一次 plan、建一次 62 段 graph、instantiate 一次、
     保留 353,855 个 buffer/aliases 的映射与输入 pool 文件缓存；每帧只做输入写入、launch+sync、输出写回；
   - 对同一 plan/shape 的第 2..N 帧，**25.603s instantiate + 67.36s 残余中的 plan 解析/图创建/缓冲分配/逐行日志
     全部消失**（前提是 R0 证实这些项占残余；fnv/输出写回可改为可选或按帧复用）；输入 1.84GB 读/写、
     11.024s launch+sync 和输出 101.7MB 写回仍需每帧支付；
   - **R0 实测后的新基线（§2.6）**：第 2 帧起可消除 plan_parse 2.55 + build 12.15 + instantiate 23.57 +
     graph_destroy 43.58 + buffer_free/mod_unload 0.09 ≈ **81.96s**；保留 input_load 4.70 + launch/sync 10.99 +
     write 0.06（quiet；默认再加 post_fnv 2.85）≈ **15.8s（quiet）/18.6s（默认）**，理论约 5–6×；输入
     1.84GB/帧设备读与输出 101.7MB 写回仍需每帧支付。目标需 R1 实现后按冷启动/稳态多帧实测确认，不预先承诺。
   - 协议与安全：单进程顺序 job、每帧健康检查/错误立即停、与 one-shot 相同输出字节（同输入逐位比较）；
     常驻模式必须显式超时/最大帧数，避免无界循环；不改变 `.devlock`/guard/ABI。
   - **task-110 评估**：未在本次落最小 `--reuse`/`--serve` opt-in。原因：R1 必须把 `run_graph_nodes` 的
     “建图→instantiate→launch→destroy”拆成可跨帧持有的段句柄（62 个 graph/exec）、保留 353,855 个 buffer/alias
     映射和输入 pool 缓存，并把 per-job 清理改为 per-frame；这需要重构 runner 生命周期并新增本地/设备验证，
     不能在不触设备的前提下只做低风险小补丁。建议另立任务（先 R0 真机确认残余归因，再实现 R1 并做同输入
     逐位一致 + 冷/稳态多帧测试）。R0 真机已实测（§2.6），上述 25.603s instantiate 与 67.36s 残余已细化归因。
3. **输入/output 复用与流式写盘（Phase R2）**：
   - `--pool-in-files` + `--io-cache` 已把 1080p 上传降到 0（warm 55/55 复用，1.84GB 输入在设备上）；常驻进程
     可保持 pool 文件缓存与 `in_list` 映射跨帧；若上游帧生产者直接写 pool 文件/共享缓冲，可避免每次从
     hex 重新 staging；仍需实测设备读盘与 `write_buf` 成本（当前残余中未单列）。
   - 输出只在最后段产生（14 个 f16 缓冲，101.7MB），可在 launch 完成后立即流式写回/下一帧 launch 重叠，
     不必等整段收尾；写回与 fnv 应可配置关闭（benchmark 需要 fnv，生产帧循环未必需要逐 buffer 全量 fnv）。
4. **异步/流水（Phase R3，可选）**：62 段是顺序依赖链，无法跨段并行 NPU 计算；可做的是 host 侧
   instantiate/建图与 NPU launch 的双缓冲重叠。当前每段 instantiate 中位数 435ms、launch 中位数 173ms，
   即使完全重叠，单帧最多隐藏 `min(25.6s, 11.0s)=11.0s` 的 host 时间（且 R1 已把 instantiate 移出每帧）；
   跨帧可重叠上一帧输出写回/下一帧输入准备与当前帧 launch。需先验证 libxnumd 同 stream/多线程建图安全性，
   不满足则只做单线程常驻，不做冒险并发。
5. **预期分解（1080p opt_warm，当前 wall 196.2s / runner_s 103.987s）**：
   - R0 仅诊断+quiet：不改计算/IO，预计主要削减 67.36s 残余中的日志与全量 fnv/缓冲扫描部分（需实测）；
   - R1 常驻（第 2 帧起）：移除 parse/alloc/graph/instantiate/日志，保留 launch+IO；
   - R2 流式/缓存：再削减输出写回与输入 staging 的重叠/重复；最终以多帧平均值报告，单帧冷启动单独列出。

**验收建议**：

- 同一输入、同一 plan 下，常驻模式每帧输出与 one-shot 逐位一致（或明确声明差异并 golden 通过）；
- 至少 960x544 与 1920x1080 各测 1 帧冷启动 + ≥3 帧稳态，报告每帧 wall/runner_s/阶段计时/内存峰值；
- 任何 C++ 改动必须先 `--local-only`/静态检查/回归，再经 lead 批准单次真机窗口（持锁、timeout、健康检查）；
  不改变默认 `--batch`/one-shot 行为；不修改设备系统分区/root/ABI。

### 2.5 R1 实现拆解与实测结果（task-112 离线实现，2026-12-22 22:34）

> 原设计原文保留如下；实际实现/测试/二进制结果见 §2.5.1 与 `notes/xmnpu-p3-runner-r1.md`。
> **未触设备**，真机多帧窗口待 lead 精确批准。

1. **句柄与生命周期**：把 `run_graph_nodes` 拆成 `build_segment()`（节点参数解析 + `midaGraphCreate` +
   `midaGraphAddKernelNode`/`AddDependencies` + `midaGraphInstantiate`）与 `launch_segment()`；新增
   `struct SegHandle { size_t start, end; void* graph; void* exec; }`，R1 模式在 plan 解析后一次性构建
   `std::vector<SegHandle>` 并持有到进程结束；退出/失败路径统一 `midaGraphExecDestroy`/`midaGraphDestroy`，
   模块卸载保留到 batch/服务末尾。现有 `run_graph_nodes` 默认路径保持原样，R1 走新分支，避免回归。
2. **缓冲与每帧语义**：R1 模式不释放 `g_bufs`（含 353,855 个 buffer/alias 映射），输入 pool 文件缓存保留；
   每帧只重读输入文件/重写输入 buffer、launch+sync、按 out-list 写回输出。**为保证与 one-shot 逐位一致，
   每帧 launch 前必须把输出 buffer 重置为初始 pattern（one-shot 的 init=2 即 0x55；输入 buffer 若文件未
   覆盖全部字节也按 init 规则重置），否则 padding 残留会导致差异**；fnv/输出写回可独立开关。
3. **最小协议**：建议先做 `--serve --max-frames N --out-prefix P`（或 `--repeat N` 配合同一 in/out list），
   单线程顺序帧，每帧输出 `FRAME_TIMING {json}`（复用 R0 schema，`job=frame_idx`，`inst_calls=0` 从第 2 帧起、
   `mod_loads=0`、`launch_calls=segments`），失败立即退出并释放句柄；必须 `--max-frames` 有界，避免无界循环。
4. **内存与风险**：峰值设备内存与 one-shot 运行中相同（2.17GB buffers 已在运行期分配），R1 不增加峰值但
   延迟释放到进程结束；需要验证 1080p 设备剩余内存/其他进程共存；host mock 测试应断言第 2 帧
   `inst_calls=0`/`mod_loads=0`/输出与 one-shot 逐位一致、错误路径释放无泄漏；真机验收见 §2.4 验收建议。

#### 2.5.1 task-112 离线实测结果（2026-12-22 22:34–22:45）

- **实现**：`tools/npu/src/xmnpu_kgraph_run.cpp` 新增 `--reuse N`/`--serve N` 显式 opt-in（与 `--batch`
  互斥、要求 `--iters 1`），新增 `parse_plan_reuse`/`prepare_reuse_nodes`/`create_reuse_graphs`/`run_reuse`
  与 `reset_all_bufs_for_reuse`/`load_in_files_frame`/`launch_reuse_frame`/`post_frame_summaries`/
  `write_frame_outputs`；段句柄（graph/exec）与 buffer/alias/module 跨帧持有，每帧重置 init（`in` pattern、
  out/sentinel 0x55、zero 0）后重读输入、launch+sync、写回输出；失败 rc=7（instantiate）/8（launch/sync）
  统一释放。`FRAME_TIMING`（`xmnpu.runner.frame_timing.v1`）逐帧输出，`REUSE_TIMING`
  （`xmnpu.runner.reuse_timing.v1`）结束时输出；frame>=1 的 `inst_calls=0/mod_loads=0/alloc_calls=0`。
  输出路径支持 `{frame}` 占位符；无占位符时 frame>=1 追加 `.frame<k>`。默认 one-shot/batch 路径不变。
- **主机测试**：`tools/mlvenv/bin/python tools/test_xmnpu_kgraph_runner_cli.py` → **12/12 PASS**
  （原 R0 7 项 + R1 5 项：`--reuse 2` 多帧逐位一致/单次 create/instantiate/mod_load、frame1 计数为 0；
  `--split-nodes 1` 两段复用与 launch_calls=4；`--serve 3 --quiet --timing --in-file` init 重置/重载输入/
  quiet；instantiate/launch 失败清理无泄漏且无输出；`--reuse` 与 `--iters 2`/`--batch` 冲突 rc=2）。
- **交叉编译**：AArch64 ELF64 PIE，221,992B，sha256
  `5d80c232c20a40bceec5100422ee0960ae74802d088a83a264da11e5069fb0f7`；复编 sha 一致；仅 4 个原有
  unused-function warning；存 `artifacts/xmnpu/p3fusion/xmnpu_kgraph_run_r1`。旧备份
  `xmnpu_kgraph_run_old_6cccfb7a`（179,896B）与 R0 `xmnpu_kgraph_run_r0`（189,504B）及
  `tools/npu/out/xmnpu_kgraph_run` 均未覆盖。
- **回归**：p3_compare **17/17**、p3_compat **5/5**、guard **184/184**、preflight **60/60**、QA **26/26**
  全 PASS；证据 `artifacts/xmnpu/p3fusion/evidence/r1_offline_20261222/`（runner_cli_test.txt、
  regressions.txt、sha256sums.txt）。
- **未完成**：真机多帧（先 64x40/960x544 快速逐位，再 1080p 冷启动+≥2 稳态帧）待 lead 批准单次窗口；
  计划/门禁/命令见 `notes/xmnpu-p3-runner-r1.md` §4；不改变 R0 真机基线，不触设备系统分区。

### 2.6 R0 真机 A/B 实测（2026-12-22 21:38–21:43，lead 批准窗口）

- **执行与证据**：`tools/mlvenv/bin/python artifacts/xmnpu/p3fusion/r0_device_ab.py --run-device
  --window-approved --out-dir artifacts/xmnpu/p3fusion/evidence/r0_20261222_2140`；结果 `verdict=pass`、
  `issues=[]`、`ab_bitwise_equal=True`；A/B 14/14 输出 raw sha256/declared size/+4096 tail zero/decoded
  fnv64 与 baseline 全部一致；boot_id `26dedf3e-08ea-45fa-84f7-a615a0c1101a` 前后不变，MemAvailable
  9,256,652 kB、/data free 182,838,468 kB；旧 runner 未覆盖，新二进制仅 `xmnpu_kgraph_run_r0`（sha
  `2302b996…`）。证据含 `r0_device_ab_result.json`、`summary.json`、`runA.log.gz`、`runB.log`、
  `timing_A.txt`、`timing_B.txt`、`health_before/after.json`、`sha256sums.txt`。
- **Run A（`--timing`）**：host_wall **100.917s**，TIMING total **100.599s**，log **71,703,003B/798,077 行**；
  阶段：plan_parse 2.554s（含 alloc+alloc_init 0.918s 嵌套，不重复计）、build 12.150s、instantiate 23.571s、
  input_load 4.696s、launch+stream_sync+device_sync 10.988s、post_fnv 2.853s、write 0.059s、
  graph_destroy 43.578s、buffer_free 0.092s、mod_unload 0.000s、未归属 0.049s。counters：62 段、
  nodes=185,541、bufs=353,855、mod_loads=13、alloc 1,469 次/2,177,404,928B、fnv 1,469/2,174,866,816B、
  out 14/101,663,744B。
- **Run B（`--timing --quiet`）**：host_wall **97.259s**，TIMING total **96.887s**，log **2,836B/22 行**；
  `quiet=true`、`fnv_skipped=1`、post_fnv 0；输出仍 14/14 写出并与 baseline/A 逐位一致。阶段：plan_parse
  3.232s、build 8.484s、instantiate 25.402s、input_load 5.516s、launch/sync 10.990s、write 0.074s、
  graph_destroy 43.004s、buffer_free 0.142s、未归属 0.039s。
- **quiet 节省**：host wall -3.658s（-3.62%）；TIMING total -3.712s（-3.69%）；日志 -71,700,167B
  （71.7MB→2.8KB，比例 3.955e-05，-99.996%）；其中 post_fnv 2.853s，其余约 0.86s 为日志输出/解析开销。
- **残余 67.36s 实测归因（Run A）**：graph_destroy **43.58s（64.7%）** + build **12.15s（18.0%）** +
  input_load **4.70s（7.0%）** + plan_parse **2.55s（3.8%）** + post_fnv **2.85s（4.2%）** + write/其他
  ~0.15s；launch/sync 11.0s 与 instantiate 23.6s 单列。R0 只做计时/quiet，不改变计算/IO；默认路径输出与
  旧 runner 行为未变（host 等价性 8 模式 + 真机 A/B 输出逐位一致）。
- **R1 建议**：以 Run A 为新基线，R1 常驻（第 2 帧起）理论可省 ~82.0s，目标约 15.8s（quiet）/18.6s（默认）；
  需实现段句柄/缓冲跨帧持有、每帧输入重读（4.70s）与输出写回（0.06s）、每帧输出重置 0x55 语义，并做
  同输入逐位一致 + 冷启动/≥3 稳态帧 + 有界帧数/失败释放验证。单次采样（尤其 graph_destroy/build）有波动，
  Run B instantiate/build 与 A 差约 1.8/3.7s，正式 R1 验收需多帧均值。

## 3. 本次验证与复现

- task-108 本地真机证据复核：`models/reports/p3_fusion_ab_20261222.json`（sha256 `422c0935…`），
  源 `models/reports/p3_device_20261222_1134.json` sha256 `1a86ff53…`；本地 fresh rebuild plan sha/bytes、
  local outputs sha 与设备报告一致（详见 `notes/xmnpu-p3-fusion.md` §4.4）。
- task-110 R0（`tools/npu/src/xmnpu_kgraph_run.cpp`，host 验证 + 2026-12-22 21:38–21:43 lead 批准真机 A/B）：
  - 新增 opt-in `--timing`/`--quiet`，默认路径不变；主机测试 `tools/test_xmnpu_kgraph_runner_cli.py`
    **7/7 PASS**（mock libxnumd + host runner + 2 节点 plan，覆盖默认/--timing/--quiet/--quiet --timing/
    --iters 2/batch/--help；默认与 timing 输出除 TIMING 行外归一化相等；quiet 无 node/alloc/graph/buf 行；
    batch 2 个 TIMING、job2 mod_loads=0、BATCH_TIMING/BATCH_DONE）。
  - 旧源码（`/tmp/xmnpu_kgraph_run_orig.cpp`）vs 新源码 host 二进制在同一 mock/plan 上：默认、`--iters 2`、
    `--split-nodes 1`、`--dump out:8`、`--clobber-after-add`、`--chain`、`--no-inspect`、`--verbose`
    的归一化输出全部相等（行数相同）。
  - 旧二进制备份 `artifacts/xmnpu/p3fusion/xmnpu_kgraph_run_old_6cccfb7a`（179,896B，sha256
    `6cccfb7a793bb13130bb0d677662bb0c5d35f2ced6a30366e5c13cfad6713986`）；新交叉编译二进制
    `artifacts/xmnpu/p3fusion/xmnpu_kgraph_run_r0`（AArch64 ELF64 PIE，189,504B，sha256
    `2302b996521c4bd4cdbfa992c89faa6499866e52b8464f85889f2d527da1fbc0`），构建命令：
    ```bash
    NDK=tools/android-ndk-r27c/toolchains/llvm/prebuilt/linux-x86_64/bin/aarch64-linux-android35-clang++
    $NDK -std=c++17 -O2 -Wall -Wextra -fPIE -pie \
      -Wl,--dynamic-linker=/system/bin/linker64 -Wl,--allow-shlib-undefined \
      -Wl,-rpath,/vendor/lib64:/system/lib64 tools/npu/src/xmnpu_kgraph_run.cpp -ldl \
      -o artifacts/xmnpu/p3fusion/xmnpu_kgraph_run_r0
    ```
  - **真机 A/B（已执行，21:38–21:43）**：`r0_device_ab.py --run-device --window-approved` 在 lead 批准窗口
    内执行 Run A（`--timing`）与 Run B（`--timing --quiet`）：持 `.devlock` flock、`timeout 900`、前后健康
    检查、失败即停；新二进制仅推 `/data/local/tmp/fsr4_npu/xmnpu/fsr402_full/xmnpu_kgraph_run_r0`，旧 runner
    未覆盖。结果见 §2.6 与 `artifacts/xmnpu/p3fusion/evidence/r0_20261222_2140/`；回滚仅需继续使用旧
    runner/删除独立新二进制（不写系统分区、不改 root/ABI）。
- 回归（2026-12-22，`tools/mlvenv/bin/python`）：
  - `tools/test_xmnpu_passes.py` **24/24 PASS**（27.95s）
  - `tools/test_xmnpu_p3_compare.py` **17/17 PASS**（25.81s）
  - `tools/test_xmnpu_p3_compat.py` **5/5 OK**（8.25s）
  - `tools/test_xmnpu_guard.py` **171/171 PASS**（7.44s）
  - `tools/test_xmnpu_preflight.py` **56/56 PASS**（3.29s）
  - `artifacts/xmnpu/qa/run_local_tests.py` **26/26 PASS**（39.4s）
- 复现：
  ```bash
  cd "/vol1/1000/DeepSeek 工作区/小米Pad项目"
  PY=tools/mlvenv/bin/python
  $PY artifacts/xmnpu/p3fusion/survey_fusion_next.py   # 生成 fusion_next_survey.json（需 15 模型）
  $PY tools/test_xmnpu_passes.py
  $PY tools/test_xmnpu_p3_compare.py
  $PY tools/test_xmnpu_p3_compat.py
  $PY tools/test_xmnpu_guard.py
  $PY tools/test_xmnpu_preflight.py
  $PY artifacts/xmnpu/qa/run_local_tests.py
  ```
- 1080p 日志分解可复算：解压 `/tmp/kc_p3_run/fsr4_io_opt_20261222_175847/out/device.log`
  到 `/tmp/xmnpu_p3fusion_build/opt_warm_1080.log`，按 `midaGraphInstantiate`、`midaGraphLaunchGraphAsync`、
  `node `、`midaGraphAddKernelNode`、`midaGraphAddDependencies`、`alloc `、`buf `、`wrote out` 行统计；
  `runner_s` 与 `runner_seconds` 口径来自 `models/reports/p3_fsr4_io_bench.json` 的 1080p `opt_warm` 行
  （`runner_seconds=128.0`、`runner_s=103.987`、`stage_s=19.162`、`pull_s=1.779`、`wall_s=196.2`）。

## 4. 局限

- 无新设备窗口：task-108 真机结论复用 2026-12-22 03:33–03:39Z 的 P3 队列记录，未重新上机；历史
  `--split-nodes 3000` 口径不等同 M3 无手工 split。
- 已实现并真机验证 R0 opt-in runner（`--timing`/`--quiet`，host 7/7 + 真机 A/B PASS）；R1 已由 task-112
  离线实现（`--reuse/--serve`，host 12/12 + 交叉编译，见 §2.5.1 / `notes/xmnpu-p3-runner-r1.md`），
  **尚未真机多帧验证**；R2/R3 常驻异步/流式与融合内核未实现。R0 真机分解为单次 1080p opt_warm 采样
  （Run A/B 各 1 次，阶段值有波动），R1 的 15.8–18.6s/帧为静态阶段扣除后的估算上界，需真机多帧/冷启动实测；
  960p 未重复上机。
- 日志/报告来自单次 1080p `opt_warm` 记录（run_ts 20261222_175847），设备侧温度/调度波动未测量；
  960p 数据来自同报告对照，模型/输入/plan 不同（960p report nodes 27,369 / runner plan nodes 33,945
  vs 1080p report nodes 128,698 / plan nodes 185,541）。
- 融合链的 Div/Exp/多输入约束需后端扩展；在 TileIR v1 扩展完成前，不能把 FusedPointwise 组数当作可立即
  实现的单 kernel 数。

*最终更新：2026-12-22（kc-model，task-112；R0 已真机 A/B 通过，R1 离线实现/12 项 host 测试/交叉编译完成，待真机多帧窗口）*
