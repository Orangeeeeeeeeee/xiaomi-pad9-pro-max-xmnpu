# xmnpu P3 runner 常驻/异步流水离线审计（ice/p3-runner-audit）

> 状态：**离线审计（主机/本地）**。本报告不触设备/adb/su/NPU，不 push，不改 guard/安全阈值，不生成/运行设备内核，不新增/重编 ELF。报告中的设备结果均为既有笔记/产物记录的复述，**不代表本轮真机复测 PASS**；未验证项明确标注。

- 工作区：`/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/ice_p3_runner`
- 分支/基线：`ice/p3-runner-audit` @ `260e716`（审计时工作树干净）
- 审计时间（本地记录）：2026-12-28（Asia/Shanghai）
- 先读/证据来源：`notes/xmnpu-runner.md`、`notes/xmnpu-p3-async-survey.md`、`notes/xmnpu-p2-gen-capability.md`、`notes/xmnpu-p3-runner-r1.md`、`notes/xmnpu-p3-memory.md`、`notes/xmnpu-p3-device-queue.md`、`notes/xmnpu-p3-bench.md`、`notes/xmnpu-p3-autosplit.md`、`notes/xmnpu-guard.md`；代码 `tools/npu/src/xmnpu_kgraph_run.cpp`、`tools/xmnpu_runner_preflight.py`、`tools/xmnpu_io_cache_plan.py`、`tools/xmnpu_frame_manifest.py`、`tools/xmnpu_compile.py`、`tools/xmnpu_e2e_model.py`、`tools/xmnpu_graph_compiler.py` 及相关测试。
- 请求但缺失的笔记（未找到，不能作为证据）：`notes/xmnpu-p3-sigsegv.md`、`notes/xmnpu-p3-io.md`、`notes/xmnpu-p3-runner.md`、`notes/xmnpu-runner-preflight.md`、`notes/xmnpu-io-cache-plan.md`（代码/测试存在：`tools/xmnpu_io_cache_plan.py`）。

## 1. 审计范围与约束

本轮只做离线梳理/证据审计/最小入口定位，不修改产品行为，不修改 guard/安全阈值，不执行设备命令。重点回答：P3 runner 当前能力/缺口、历史 SIGSEGV/异常/性能退化根因证据链（已证/推测分离）、可离线验证的最小改进入口、单窗设备验证前置条件与风险。

## 2. 能力/缺口矩阵（对照路线图 M3）

M3 目标摘录（`notes/xmnpu-p2-gen-capability.md` §P3/M3、`notes/xmnpu-p3-async-survey.md`）：1080p 真机、无手工 `--split-nodes` 规避、liveness/调度改善；通用权重常驻/零拷贝/双缓冲/异步流水/自动调优。

| 能力 | 当前状态（离线证据） | 证据（文件:行 / 笔记） | 缺口/风险 |
|---|---|---|---|
| R2 常驻 buffer/module，每帧重建 graph+exec（`--reuse-stream`） | 已有，opt-in；笔记记录 1 帧 1080p 14/14 逐位等于 R0 基线，3 帧 R2M 14/14/帧逐位一致 | `tools/npu/src/xmnpu_kgraph_run.cpp:2062`(`reuse_handle_preflight`), `2936`(`FRAME_TIMING`), `2997`(`REUSE_TIMING`), `3019`(`run_reuse`); `notes/xmnpu-p3-runner-r1.md` §4.7（2026-12-23 13:18-13:19，binary sha `9c748699…`，14/14 sha/fnv match）、§4.8/§4.10（2026-12-23 18:15-18:21，binary sha `69fe00f0…`，`R2P end frames_ok=3 requested=3 rc=0`） | 不是“零重建”：每帧每段仍 build/instantiate/launch/sync/destroy graph+exec；跨帧输入仍重读文件（frame1/2 alloc_calls=0 但 input_read 仍发生）。设备证据为历史窗口，非本轮复测。 |
| R1 常驻 graph+exec（同 graph 多帧 launch） | 原型失败（历史） | `notes/xmnpu-p3-runner-r1.md` §4.1-§4.3 Window2 `RUNNER_EXIT=139` SIGSEGV（08:08，计划打印后无 frame timing/output）；Window3 `RUNNER_EXIT=134` SIGABRT at `R1P seg=3 instantiate start`（12:01-12:02）；boot_id unchanged `26dedf3e-08ea-45fa-84f7-a615a0c1101a` | 根因未设备回溯栈确认；handle 累积+libxnumd 失败清理 bug 为高置信推测（见 §3）。不可作为常驻默认。 |
| R1c 常驻 subgraph+exec（`--reuse-subgraph`，add-order） | 已有 opt-in；barrier+cache flush 后历史 1080p 62 段 14/14 PASS | `tools/npu/src/xmnpu_kgraph_run.cpp:2296`(`create_reuse_subgraphs`), `2325/2374-2399`(barrier + cache flush, template l1c_mode=4/l2c_mode=2/cache_type=20/va=0/len=0), `3345/3448/3457/3478/3497/3538`(CLI/guards)；`notes/xmnpu-p3-runner-r1.md` §4.13-§4.16（诊断/生产二进制 sha `e3fd69a2…`，1080p 14/14，2026-12-24 02:03 窗口） | 仍 opt-in；默认推荐仍 R2。cache flush 模板来自 xnrt/libxnumd 反汇编，换驱动/平台需重验；每节点 barrier+flush 有额外开销（单次 1080p 记录 host_wall 44.425s vs barrier-only 失败窗 42.753s，单次非对照性能结论）。 |
| R1c cache flush（共享 alias stale TMA 修复） | 已实现（代码）+ 历史设备证据 | `tools/npu/src/xmnpu_kgraph_run.cpp:187`(`sub_cache_flush` fn ptr), `283`(dlsym), `2374-2399`(per-node barrier then global cache flush), `3448`(`--reuse-subgraph-no-cache-flush`); `notes/xmnpu-p3-runner-r1.md` §4.16（shareA 最小诊断：仅 barrier 仍错，flush 修复；1080p 14/14） | 仅覆盖“共享 TMA 输出 barrier 后需 cache flush”这一机制；未做所有 shape/多帧 R1c 性能基准。 |
| R2/R2M 多帧 | 已实现（代码）+ 历史 3 帧 1080p 证据 | `tools/npu/src/xmnpu_kgraph_run.cpp:76/2708/2744`(frame-seed/splitmix64), `2936/2997`(timing JSON), `3345/3457/3478`(CLI)；`notes/xmnpu-p3-runner-r1.md` §4.8/§4.10 | 未验证 960 形状（缺输入重建）；跨帧输入重读；无异步双缓冲。 |
| IO/batch/pool/io-cache | host 规划/校验工具存在；FSR4 full 路径有原型记录；通用 runner 未接入零拷贝池 | `tools/xmnpu_io_cache_plan.py`(schema `xmnpu.io_cache_plan.v1`, sha256 dedup, size mismatch/duplicate fail-closed, `extract_output_tar` strict); `tools/xmnpu_frame_manifest.py`(splitmix64 与 runner 一致)；`notes/xmnpu-p3-async-survey.md` §1/§3（FSR4 io cache/pool-in-files/pull-tar 原型）；`notes/xmnpu-p3-bench.md`（IO A/B warm wall/upload 降低，显式声明不代表 NPU compute 变化） | io-cache planner 未被通用 runner 主路径调用；无通用权重常驻/输入零拷贝/dmabuf；性能数据受频点/热身/IO 影响。 |
| preflight/runner 边界 | host preflight 已有（离线） | `tools/xmnpu_runner_preflight.py:9/136/158/350`(`not_checked` 语义, build_report), schema `xmnpu.runner_preflight.v1`；复用 `xmnpu_compile.compute_plan_segmentation`；预算镜像 runner `GRAPH_HANDLE_FACTOR=4/RESERVE=16/SUBGRAPH_HANDLE_NEED=64` | 无设备 fd 实测时 handle 检查为 `not_checked`（不伪装 0）；不执行 runner/不验证设备上限；CLI/runner 预算逻辑独立维护需防漂移。 |
| 动态 DMA/异步等待 | FSR4 专用 async/zc 有证据；通用 kgraph runner 无异步流水 | `notes/xmnpu-p3-async-survey.md` §1（`o3-npu-async-pipeline.md` V5 ~24-27ms，`o3-npu-async-zc.md` xfg7f 23.0->19.3ms）；`tools/npu/src/xmnpu_kgraph_run.cpp` 为同步 launch+stream_sync+device_sync 路径 | 通用 runner 缺双缓冲/事件驱动提交/零拷贝；FSR4 证据不能外推为通用 ONNX runner 能力。 |
| 权重常驻/零拷贝 | 缺失（通用） | `notes/xmnpu-p3-async-survey.md` §2/§4；runner 仅常驻 buffers/modules/plan（R2）或 resident graphs/subgraphs（R1/R1c） | 需 memplan/liveness 与只读缓冲协同；设备 ABI（dmabuf import flags/type）需重验。 |
| 启动/IO/launch/内存瓶颈 | 部分有证据 | `notes/xmnpu-p3-runner-r1.md` §4.7 FRAME_TIMING：`graph_destroy 43578.186/62`、`instantiate 23894.574/62`、`stream_sync 12842.55/62`、setup 2872.488ms（单帧 1080p，历史）；§4.10 frame0 alloc 1469/2.174GB；`notes/xmnpu-runner.md` 单次 instantiate 上限 ~7081 nodes/1,622,452 arg-bytes，>4096 需分段/--no-inspect | R2 主要瓶颈是每帧重建/销毁与同步等待；R1/R1c 尝试降低重建但受 handle/语义/flush 约束。 |
| 自动分段（无手工 split 规避） | 编译/CLI 侧已有自动策略；设备覆盖有限 | `tools/xmnpu_compile.py:53-57,129-285`(`PLAN_SPLIT_NODE_THRESHOLD=4096`,`PLAN_SPLIT_SEGMENT_NODES=3000`,`PLAN_SINGLE_INSTANTIATE_MAX_NODES=7081`,`PLAN_SEGMENT_SAFE_ARGBYTES=1400000`,`compute_plan_segmentation`); `tools/xmnpu_e2e_model.py:2532,2609`(`split_nodes=3000 if plan_node_count>4096` + `--split-nodes ... --no-inspect`)；`notes/xmnpu-p3-autosplit.md` | “无手工 --split-nodes 规避”在编译入口层面部分成立，但需更多真实模型/真机覆盖；guard 仍是 WARN/阈值提示，不自动改 plan（见 §5）。 |

## 3. 历史 SIGSEGV/异常/性能退化证据链（已证 / 推测分离）

| 事件 | 已证事实（证据） | 推测/未证 | 置信度 | 可离线验证入口 |
|---|---|---|---|---|
| R1 resident graph+exec 1080p Window2：`RUNNER_EXIT=139` SIGSEGV | `notes/xmnpu-p3-runner-r1.md` §4.3：2026-12-23 08:08 窗口，R1 one-shot 62 段 build 完成/plan 打印后 SIGSEGV；无 frame timing/无输出；postcheck/boot_id unchanged。 | 无设备栈/核心转储；根因未实证。笔记推断：62 resident graphs+execs 触达 libxnumd/xnrt ~32768 handle 上限，失败清理路径 bug 触发 SIGSEGV（与 §4.1 handle 计算一致）。 | 症状=已证；根因=中置信推测 | `tools/xmnpu_runner_preflight.py`/`reuse_handle_preflight` 预算公式审计；补 host 测试覆盖 62*3000 节点级预算与“resident graph 累积”风险提示（不改 runner 语义）。 |
| R1b resident graph+exec 1080p Window3：`RUNNER_EXIT=134` SIGABRT at seg=3 instantiate start | `notes/xmnpu-p3-runner-r1.md` §4.3：2026-12-23 12:01-12:02，`R1P seg=3 instantiate start` 后 abort；postcheck/cleanup OK，boot_id unchanged。`notes/xmnpu-p3-memory.md` 记录 handle/内存上限观测（32768 相关）为同一问题背景。 | “seg3 越过 handle cap => libxnumd unload/cleanup bug => SIGABRT”是推测；未有设备 backtrace。 | 症状=已证；根因=中高置信推测 | 离线：对 `tools/npu/src/xmnpu_kgraph_run.cpp:2062`(`reuse_handle_preflight`) 与 `2097`(`create_reuse_graphs`) 做静态一致性检查：R1 路径是否在每 seg instantiate 前预算检查、是否把 resident exec/graph 计入；host mock 增加“累计 handle”场景（纯逻辑测试）。 |
| R1c subgraph 1080p 无 crash 但 13/14 输出错误（仅 p00 正确） | `notes/xmnpu-p3-runner-r1.md` §4.12-§4.13：2026-12-23 12:48-12:49 exit 0，14/14 size/tail_zero 对但仅 `p00_out` sha256=`02023a0c8bb7…` 匹配；p00 由 seg0 nodes 185-216 产出。后续 chain1500（1500 nodes, unique buffers）复现 split=256 错误。 | 早期“IB split 0x1c000 阈值”假设被反证（split=256 也错）——该假设不成立。 | 症状=已证；IB 阈值假设=已证伪 | 离线：保留 chain1500 计划/证据引用；用 host 侧文档化“反证”避免重复错误假设。 |
| R1c chain1500 stale read 根因：subgraph 缺 kernel->kernel barrier | 已证（历史修复+对照）：`notes/xmnpu-p3-runner-r1.md` §4.14-§4.15：加 `midaSubgraphAddBarrierNode(mode=0)` 后 chain1500 split 256..3000 全 4096B 逐字节 PASS；无 barrier 版本失败。代码现状 `tools/npu/src/xmnpu_kgraph_run.cpp:2374-2399` 默认加 barrier。生产二进制 sha `d8d6f1ed…`（barrier-only）记录于笔记。 | 无。 | 已证（设备历史窗口） | 离线：静态检查 runner 默认路径 barrier 存在；mock CLI 测试 `tools/test_xmnpu_kgraph_runner_cli.py`（本轮未跑，历史 19/19 记录）覆盖 barrier 参数。 |
| R1c 1080p 共享 alias stale TMA：barrier-only 仍 p13 错，需 cache flush | 已证（历史诊断）：`notes/xmnpu-p3-runner-r1.md` §4.16：shareA 最小诊断中 barrier mode0/1/重复均错，只有 barrier 后 `midaSubgraphAddCacheFlushNode` 修复；1080p 62 段 14/14 PASS（生产 `xmnpu_kgraph_run_r1c_flush` sha `e3fd69a2…`，2026-12-24 02:03）。代码 `tools/npu/src/xmnpu_kgraph_run.cpp:187,283,2374-2399` 使用模板 `l1c_mode=4,l2c_mode=2,cache_type=20,va/len=0`。 | cache flush 模板对未来驱动/平台仍成立——未证；仅覆盖共享 TMA 输出机制，非所有 shape/多帧。 | 机制=已证（历史窗口）；跨驱动泛化=未证 | 离线：源码审计模板常量/参数顺序；CLI/mock 测试覆盖 flush 字段与 fail-closed（`--reuse-subgraph-no-cache-flush`/缺符号）；报告中保留模板与反证。 |
| R2 性能“退化”感知：每帧重建/销毁成本高 | 已证为测量事实：`notes/xmnpu-p3-runner-r1.md` §4.7 FRAME_TIMING 单帧 1080p total 96213.854ms，`graph_destroy 43578.186/62`、`instantiate 23894.574/62`、`stream_sync 12842.55/62`；R2M 3 帧 frame totals 92.893/96.077/92.839s（§4.10）。 | 这不是功能回归而是已知结构成本；不能外推为所有 shape/频点下的性能结论。 | 已证（历史单窗测量） | 离线：preflight/报告模板强制标注“历史单窗、非本轮复测、非通用性能结论”；对比时要求同形状/同频点/同窗口。 |
| IO/吞吐观测（FSR4） | `notes/xmnpu-p3-bench.md` 记录 opt_warm wall/stage/upload 下降；笔记明确“不代表 NPU compute 变化”。 | 任何 NPU 算力提升结论均无证。 | 已证（受限口径） | 离线：检查报告/bench 脚本输出字段是否保留口径警告。 |

**证据不足（不得写成已证）**：无 `notes/xmnpu-p3-sigsegv.md`；R1/R1b 无设备 backtrace/symbolized stack/core dump；handle-cap 触发点仅由时序+预算推断；R1c cache flush 模板跨驱动兼容性未验证；960 形状 R2M/输入重建未验证；通用 runner 零拷贝/dmabuf/异步流水无通用实现证据。

## 4. 当前代码/工具可离线验证的最小改进入口（不改行为/不改阈值）

| 优先级 | 入口（最小） | 目的 | 可离线验证 | 单窗设备验证前置（仅当后续被授权） |
|---|---:|---|---|---|
| P0 | `tools/test_xmnpu_runner_preflight.py` + 新增“预算公式与 runner 常量漂移”纯 Python 测试（只读对照源码常量/公式字符串） | 防止 preflight 与 `xmnpu_kgraph_run.cpp` 的 handle budget/rc 语义漂移 | `py_compile` + pytest/unittest；对比 `GRAPH_HANDLE_FACTOR/RESERVE/SUBGRAPH_HANDLE_NEED/DEFAULT_*` 与 `reuse_handle_preflight` 代码片段 | 同一模型 plan，先 host preflight 产出 JSON，再单窗 `--reuse-stream --frames 1` 仅做 smoke（持锁/timeout）对照预算字段；不改阈值。 |
| P0 | `tools/xmnpu_io_cache_plan.py` / `tools/xmnpu_frame_manifest.py` CLI 回归补充（已有测试 10/10） | 固化 fail-closed（size mismatch/duplicate/missing/traversal/frame template） | 现有测试 + py_compile（本轮已过） | 仅在 FSR4/通用 runner 真正接入 io-cache 时需要；单窗前置：固定输入 tar/manifest，校验 cache hit/miss 与 sha256。 |
| P1 | `tools/test_xmnpu_kgraph_runner_lifecycle.py` 的 TMPDIR 空格路径兼容（测试侧） | 消除本轮观察到的假阴性（`cannot write /vol1/1000/DeepSeek.frame1`，RC 0 但输出路径错） | 在含空格 TMPDIR 下复现并修复测试构造；不改 runner | 不需要设备；若要验证 runner 真实行为，单窗用 ASCII 路径 out-list。 |
| P1 | `tools/xmnpu_compile.py` / `tools/xmnpu_e2e_model.py` 的 autosplit 一致性测试 | 防止“编译自动分段”和“runner preflight/guard 阈值”口径漂移 | 纯 host 测试：`compute_plan_segmentation` 对 >4096 节点 plan 返回 split_nodes=3000/--no-inspect；e2e 逻辑常量一致 | 单窗 1080p compile->preflight->runner（R2）验证自动分段命令链，不手工传 split。 |
| P2 | R1c/R2 host mock 覆盖缺失模型依赖（`models/prepared/mnist.onnx`）的 bundle 测试夹具 | 解除 `test_xmnpu_kgraph_bundle.py` 在最小 worktree 的阻塞 | 增加本地小 ONNX fixture 或跳过条件；不触设备 | 不需要设备。 |

不建议本轮做的代码改动：改 guard 阈值、改 runner 默认模式、删 barrier/cache flush、引入异步路径、修改设备脚本行为。

## 5. 风险与 guard/preflight/设备红线检查清单

### 5.1 风险

- **句柄/资源累积**：R1 常驻 graph+exec 历史触发 SIGSEGV/SIGABRT（症状已证，根因推测）。R2 每帧重建但每段 destroy；仍需 budget preflight。
- **语义正确性**：R1c 无 barrier/cache flush 会产生 stale read（已证历史）。共享 alias/TMA 场景必须保守。
- **路径/模板**：out-list/frame 模板、含空格路径、`{frame}` 缺失会导致假阴性或错误写入位置；preflight/runner 都需 fail-closed。
- **性能误判**：单窗、频点、热身、IO cache、frame0/setup 混入会误导；`notes/xmnpu-p3-bench.md` 已要求口径。
- **设备安全**：任何未验证 ISA/大图/常驻实验都可能导致 NPU hang/重启丢 root。

### 5.2 Guard / preflight（不得修改阈值）

- Guard：`PLAN_LARGE_INSTANTIATE` >4096 为 WARN（`notes/xmnpu-guard.md:2028-2033,2470-2476`）；不因 waiver/baseline 消失；不得放宽。
- Runner/preflight：单次 instantiate 上限经验值 7081 nodes / 1,622,452 arg-bytes；`PLAN_SEGMENT_SAFE_ARGBYTES=1400000`（`tools/xmnpu_compile.py:53-57,284-285`）。超限必须分段或拒绝。
- `tools/xmnpu_runner_preflight.py`：设备 fd 不可得时 `not_checked`（`tools/xmnpu_runner_preflight.py:9,136,158,350`）——不得当成 0/通过。
- TMA：`word0 bit22` 必须为 0（`notes/xmnpu-runner.md`）；默认 `--tma-tflags 0`。
- autosplit：`compute_plan_segmentation` / e2e 只在 plan/命令层给出分段；不代表设备已验证。

### 5.3 设备红线（后续单窗才适用，本轮未执行）

- 仅目标设备；确认 `su -c id`/root；重启后 root 消失即停。
- 真机前：本地/仿真/静态验证通过；最小规模、单次、`timeout`、持 `.devlock`（flock）；同一时间一个设备任务。
- 不写系统分区、不 remount、不改系统属性/SELinux/系统库；只写 `/data/local/tmp/fsr4_npu` 与 `/tmp`。
- 不执行未验证 ISA/非法控制流/未知描述符/无界循环；异常先停先离线分析。
- 不 push、不重编/不生成设备内核 ELF（本任务要求）；不宣称设备 PASS。

## 6. 仍缺的实测项（缺口）

1. R1/R1b SIGSEGV/SIGABRT 的设备 backtrace/symbolized stack（需要授权的单窗 + 最小复现，不在本轮）。
2. R1c cache flush 模板在其他驱动/xnrt 版本上的兼容性（当前仅历史模板证据）。
3. R2M 960 形状（输入重建后）与更多真实模型的多帧正确性/资源占用。
4. R2 vs R1c 在同一 1080p/同频点/同输入下的多帧性能对照（含 frame0/setup/steady 口径）。
5. 通用 runner 权重常驻/零拷贝/dmabuf/异步双缓冲的真实设备可行性与正确性。
6. 含空格/非 ASCII 路径在真实 runner out-list 场景的行为（本轮仅见测试环境假阴性）。
7. `test_xmnpu_kgraph_bundle.py` 在完整模型资产环境下的回归（本 worktree 缺 `models/prepared/mnist.onnx`）。

## 7. 按价值/风险排序的离线下一步（2-4）

### Next-1（价值高/风险低）：preflight-runner 预算契约漂移测试

- 内容：新增 host 测试（或扩展 `test_xmnpu_runner_preflight.py`）锁定 `reuse_handle_preflight` 公式/常量与 runner 源码关键字（`seg_len*4+16`/`64`/budget rc=12/`not_checked`）一致；不改生产代码。
- 测试/验收：`tools/mlvenv/bin/python -m py_compile ...`；新增测试 PASS；现有 preflight/frame_manifest/io_cache_plan/lifecycle 不回归。
- 单窗前置（后续授权才做）：设备可用、root 确认、`.devlock`、timeout；先跑 host preflight 产出 JSON；再跑 R2 `--frames 1 --reuse-stream --split-nodes 3000 --no-inspect --reuse-progress --timing --quiet`；比较 JSON budget 与 runner `R2P budget` 行。

### Next-2（价值高/风险低）：lifecycle/路径假阴性收敛 + bundle fixture 条件

- 内容：修复/隔离 `test_xmnpu_kgraph_runner_lifecycle.py` 在含空格 TMPDIR 下的 out-list 断言路径问题（测试侧）；为 `test_xmnpu_kgraph_bundle.py` 增加模型存在性 skip/fixture 说明（不伪造 PASS）。
- 测试/验收：含空格 TMPDIR 与 /tmp 均 4/4 PASS；bundle 测试在缺模型时明确 SKIP/阻塞原因，在有模型时 PASS。
- 单窗前置：无（纯离线）。

### Next-3（价值中/风险中）：autosplit + guard + preflight 一致性“合同”测试

- 内容：新增 host 测试覆盖 `compute_plan_segmentation` 阈值（>4096 => split 3000）、e2e 自动注入参数、guard `PLAN_LARGE_INSTANTIATE` 仍为 WARN 且阈值不变（仅读取常量/已有行为，不改阈值）。
- 测试/验收：`test_xmnpu_guard.py`（如环境具备）/新测试 PASS；确认不引入 guard 文案/阈值变化。
- 单窗前置（后续授权）：选已知 1080p/64x40 plan；compile 后确认命令含 `--split-nodes --no-inspect`；preflight JSON `ok=true`；R2 单帧 smoke 14/14 或与已知 baseline 比对（需既有 baseline）。

### Next-4（价值中/风险中高，需设备窗口）：R1c shared-alias 回归 smoke（仅验证，不开发）

- 内容：不改代码；按 §4.16 已证路径做最小 smoke（shareA 最小诊断或 64x40 带 subbuf 计划）确认 barrier+cache_flush 二进制语义未漂移。
- 测试/验收：host mock CLI 19/19（若环境含模型/依赖齐全）；设备单窗输出 sha 与 golden 一致；`R1P cache_flushes_added` 与 nodes/barriers 对齐。
- 单窗前置：用户明确授权；root/boot_id 记录；`.devlock`；timeout；仅使用已验证生产 runner（sha `e3fd69a2…` 记录一致）；单次小图；异常立即停；不刷机不改系统分区。

## 8. 本轮本地验证

在 `/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/ice_p3_runner`，`TMPDIR="/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/.tmp_ice_p3_runner"`：

| 命令 | 结果 |
|---|---|
| `tools/mlvenv/bin/python -m py_compile tools/xmnpu_runner_preflight.py tools/xmnpu_io_cache_plan.py tools/xmnpu_frame_manifest.py tools/xmnpu_kgraph_bundle.py tools/xmnpu_compile.py tools/xmnpu_e2e_model.py tools/xmnpu_graph_compiler.py tools/test_xmnpu_runner_preflight.py tools/test_xmnpu_frame_manifest.py tools/test_xmnpu_io_cache_plan.py tools/test_xmnpu_kgraph_runner_lifecycle.py tools/test_xmnpu_kgraph_bundle.py tools/test_xmnpu_kgraph_runner_cli.py` | PASS（exit 0） |
| `tools/mlvenv/bin/python tools/test_xmnpu_runner_preflight.py` | 10/10 PASS |
| `tools/mlvenv/bin/python tools/test_xmnpu_frame_manifest.py` | 10/10 PASS |
| `tools/mlvenv/bin/python tools/test_xmnpu_io_cache_plan.py` | 10/10 PASS |
| `tools/mlvenv/bin/python tools/test_xmnpu_kgraph_runner_lifecycle.py`（TMPDIR 含空格） | FAIL（假阴性）：runner stdout 显示 `REUSE_TIMING ... rc=0` 但 stderr `cannot write /vol1/1000/DeepSeek.frame1`，out 文件未落在预期目录；疑似 out-list 路径被空格截断（测试环境路径问题，非设备问题）。 |
| `tools/mlvenv/bin/python tools/test_xmnpu_kgraph_runner_lifecycle.py`（TMPDIR=/tmp） | 4/4 PASS |
| `tools/mlvenv/bin/python tools/test_xmnpu_kgraph_bundle.py` | BLOCKED：缺 `models/prepared/mnist.onnx`（本 worktree 无该模型资产）；不是代码回归证据。 |

未运行：设备测试、`adb`、`su`、NPU kernel、长测、`run_device_smoke.sh`（需要设备）；未运行完整本地 QA（本轮按任务做定向测试）。

## 9. 结论

- P3 runner 离线可确认：R2/R2M 常驻复用、R1c barrier+cache flush、preflight/io-cache/frame-manifest/分段预算等 host 工具链存在且关键定向测试通过。
- 历史异常中，R1c stale-read 两个根因（缺 barrier、共享 alias 下 barrier 后仍需 cache flush）有明确代码+历史证据链；R1/R1b SIGSEGV/SIGABRT 有症状证据但缺设备栈，根因只能标中置信推测。
- M3 距离“1080p 真机、无手工 --split-nodes 规避、liveness/调度改善”仍有缺口：R2 重建成本高、R1c 仍 opt-in、通用零拷贝/双缓冲/异步/权重常驻/自动调优未落地，且多项设备结论需要受控单窗复核。
