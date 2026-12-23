# P3 常驻/复用 runner R1（task-112，2026-12-22）

> 状态：**R2 `--reuse-stream` 已通过真机单窗口（1 帧 1080p 14/14 逐位等于 R0、无崩溃、handle 安全），
> 现为常驻复用默认推荐路径**；R1b 真机定位 handle 耗尽 SIGABRT（§4.4），R1c `--reuse-subgraph`
> 无崩溃但输出 1/14（§4.6），R1/R1c 保留为非默认。默认 one-shot / `--batch` 行为不变；
> 详细证据与后续建议见 §4.7 与 §5。

## 1. 实现（`tools/npu/src/xmnpu_kgraph_run.cpp`）

- 新增显式 opt-in 参数：`--reuse N` / `--serve N`（同义，`N >= 1` 为有界帧数）。与 `--batch` 互斥、
  要求 `--iters 1`（默认）；不指定时仍走原 `run_plan`/`run_batch` 路径。
- 新增 R1 分支（不改默认路径）：
  - `parse_plan_reuse()`：解析 plan 一次，创建 `buf`/`subbuf`（alias）映射；
  - `prepare_reuse_nodes()`：加载 ELF/module/函数一次，构建 `xnode`/`xparam`/blobs 并校验节点/依赖一次；
  - `create_reuse_graphs()`：按 `--split-nodes`（或单段）创建 graph、加节点/依赖/chain/可选 inspect/clobber、
    `midaGraphInstantiate` 一次，保存 `ReuseSeg{graph, exec}`（每帧不再 build/instantiate）；
  - 帧循环 `run_reuse()`：
    1. `reset_all_bufs_for_reuse()`：每帧把所有非 alias buffer 重置为 plan 声明的 init pattern
       （`in`→pattern、`out`/`sentinel`→0x55、`zero`→0）；alias 随父 buffer 重置；
    2. `load_in_files_frame()`：每帧重新读取 `--in-file`/`--in-list` 并写回 buffer（与 one-shot 语义一致）；
    3. `launch_reuse_frame()`：逐段 `midaStreamLaunchGraphAsync` + `StreamSync` + `DeviceSync`（不重建句柄）；
    4. 非 quiet 时逐 buffer fnv64/changed 摘要（`--quiet` 跳过，与 R0 相同）、可选 dump、按 out 路径写回；
    5. 每帧输出 `FRAME_TIMING {json}`；全部帧结束后输出 `REUSE_TIMING {json}`。
  - 输出路径：`{frame}` 占位符按帧展开；无占位符时 frame=0 写原路径、frame>=1 追加 `.frame<k>`
    （例如 `out.bin` → `out.bin.frame1`）。
  - 失败路径：instantiate 失败返回 7、launch/sync 失败返回 8，统一经 `cleanup_reuse_all()` 销毁
    exec/graph、释放 buffers、卸载 modules；无泄漏（host mock 断言计数）。
- 新增/扩展 timing schema：
  - `FRAME_TIMING`：`xmnpu.runner.frame_timing.v1`；字段 `label/frame/rc/quiet/fnv_skipped/total_ms/
    launch_sync_ms/sync_ms/phases/counters`，`phases` 含 `reset` 及原 R0 阶段；frame0 含一次 setup
    （`plan_parse/build/instantiate/module_load/alloc` 等），frame>=1 的 `inst_calls=0`、`mod_loads=0`、
    `alloc_calls=0`、`graph_destroy` 不计入帧内。
  - `REUSE_TIMING`：`xmnpu.runner.reuse_timing.v1`；`frames/segments/rc/quiet/total_ms/setup_ms/
    teardown_ms/frame_total_ms[]/phases{graph_destroy,buffer_free,mod_unload}/counters{inst_calls=segments,
    launch_calls,mod_loads,alloc_calls,graph_nodes,graph_deps}`。
- `tools/test_xmnpu_kgraph_runner_cli.py` 的 mock libxnumd 扩展为可计数/可模拟内核执行/可注入
  instantiate/launch 失败（环境变量 `MOCK_EMULATE`、`MOCK_FAIL_INSTANTIATE`、`MOCK_FAIL_LAUNCH`、
  `MOCK_STATS_PATH`），不触设备。

## 2. 主机验证

```text
$ tools/mlvenv/bin/python tools/test_xmnpu_kgraph_runner_cli.py
test_xmnpu_kgraph_runner_cli: 12/12 PASS
```

- 原 7 项：默认路径、`--timing`、`--quiet`、`--quiet --timing`、`--iters 2`、`--batch`（2 job）、`--help`。
- 新增 R1 项（mock 内核语义：k0 copy、k2 XOR）：
  1. `--reuse 2`：两帧输出逐位等于 one-shot 模拟输出；`midaGraphCreate`/`midaGraphInstantiate` 各 1 次；
     `mod_loads=1`；frame0 `inst_calls=1/mod_loads=1/alloc_calls=2`，frame1 三者均 0；
     `FRAME_TIMING` ×2 + `REUSE_TIMING` ×1，`reset.calls=1`/帧，输出 `{frame}` 展开正确；
     mock 统计 `g_create=1,g_add=2,g_inst=1,g_launch=2,g_destroy=1,exec_destroy=1,mod_loads=1,
     mod_unloads=1,mem_alloc=2,mem_free=2`。
  2. `--split-nodes 1 --reuse 2`：2 段各 build/instantiate 一次，2 帧逐段 launch；`inst_calls=2`、
     `launch_calls=4`；无占位符输出 frame1 追加 `.frame1`。
  3. `--serve 3 --quiet --timing` + `--in-file`：每帧输入 buffer 重置并重新加载，3 帧输出均等于 one-shot；
     quiet 无 node/alloc/buf 逐行与 fnv 输出；每帧 `reset.calls=1`、`input_load.calls=1`、
     `input_files=1/read=16/write=16`、`fnv_skipped=1`。
  4. 失败清理：`MOCK_FAIL_INSTANTIATE=1` → rc=7，graph 被 destroy、exec_destroy=0、bufs 全 free、
     modules 全 unload；`MOCK_FAIL_LAUNCH=1` → rc=8，exec+graph destroy、bufs free、modules unload；
     不写帧输出。
  5. 选项冲突：`--reuse 2 --iters 2` rc=2、`--reuse 2 --batch ...` rc=2；`--help` 列出 `--reuse/--serve`。
- 另回归（2026-12-22 22:29–22:30，`tools/mlvenv/bin/python`）：
  - `tools/test_xmnpu_p3_compare.py` **17/17 pass**（14.84s）
  - `tools/test_xmnpu_p3_compat.py` **5/5 OK**（8.8s，22:44 复跑）
  - `tools/test_xmnpu_guard.py` **184/184 PASS**（7.7s，22:45 复跑）
  - `tools/test_xmnpu_preflight.py` **60/60 PASS**（3.1s）
  - `artifacts/xmnpu/qa/run_local_tests.py` **26/26 PASS**（37.1s）
- 证据日志：`artifacts/xmnpu/p3fusion/evidence/r1_offline_20261222/`（`runner_cli_test.txt`、
  `regressions.txt`、`sha256sums.txt`）。

## 3. 构建产物

- 旧二进制备份（task-110）：`artifacts/xmnpu/p3fusion/xmnpu_kgraph_run_old_6cccfb7a`（179,896B，
  sha256 `6cccfb7a793bb13130bb0d677662bb0c5d35f2ced6a30366e5c13cfad6713986`）。
- R0 二进制：`artifacts/xmnpu/p3fusion/xmnpu_kgraph_run_r0`（189,504B，sha256 `2302b996…`）。
- R1 二进制（本次）：`artifacts/xmnpu/p3fusion/xmnpu_kgraph_run_r1`（AArch64 ELF64 PIE，221,992B，
  sha256 `5d80c232c20a40bceec5100422ee0960ae74802d088a83a264da11e5069fb0f7`）。
- 交叉编译命令：
  ```bash
  NDK=tools/android-ndk-r27c/toolchains/llvm/prebuilt/linux-x86_64/bin/aarch64-linux-android35-clang++
  $NDK -std=c++17 -O2 -Wall -Wextra -fPIE -pie \
    -Wl,--dynamic-linker=/system/bin/linker64 -Wl,--allow-shlib-undefined \
    -Wl,-rpath,/vendor/lib64:/system/lib64 tools/npu/src/xmnpu_kgraph_run.cpp -ldl \
    -o artifacts/xmnpu/p3fusion/xmnpu_kgraph_run_r1
  ```
  仅 4 个原有 unused-function warning（`Pptr_new/Pu32/Praw/node_label`），无新增 warning。
- `tools/npu/out/xmnpu_kgraph_run` 未覆盖（保留 R0/旧默认基线，回滚只需不使用新二进制）。

## 4. 真机窗口计划（待 lead 批准，未执行）

- **门禁**：lead 明确批准窗口后再触设备；单次窗口、持 `/data/local/tmp/fsr4_npu/.devlock` flock、
  `timeout`、前后健康检查（uid=0、boot_id 必须 `26dedf3e-08ea-45fa-84f7-a615a0c1101a`、uptime 单调、
  无其他 runner 进程、`/data` 剩余空间）；只写 `/data/local/tmp/fsr4_npu`，不改系统分区/root/ABI。
- **新二进制**：仅 push 为独立文件 `/data/local/tmp/fsr4_npu/xmnpu/fsr402_full/xmnpu_kgraph_run_r1`
  （sha256 `5d80c232…`），不覆盖旧 runner/R0；回滚=继续用旧 runner 或删除 r1 文件。
- **快速验证**：先 960x544（或 64x40）2 帧 `--reuse 2 --timing --quiet`，确认 frame0/1 输出与
  one-shot/基线逐位一致、frame1 `inst_calls=0/mod_loads=0/alloc_calls=0`、日志 KB 级；
  通过后再 1080p opt_warm 同输入 ≥2 帧（建议 3 帧）`--reuse 3 --timing --quiet`。
- **1080p 数据**：复用 R0 窗口已 staging 的 plan/输入/输出基线（`artifacts/xmnpu/p3fusion/
  r0_baseline_1080p_opt_warm.json`：plan sha `c1d51098…`、118,404,990B、128,698 report nodes/
  185,541 runner nodes、12,019 inputs、62 段、14 outputs 101,663,744B；staging 目录
  `/data/local/tmp/fsr4_npu/xmnpu/fsr402_full/1920x1080`，runner 参数
  `--plan plan.xkg --elf-dir .. --in-list in_list.txt --out-list <r1_out_list> --split-nodes 3000
  --no-inspect`）。需生成含 `{frame}` 的新 out_list（如 `out/frame{frame}_p0_out`），避免覆盖基线
  `out/p0_out`；每帧输出 raw sha256/size 对照 baseline `output_sha256` 与 decoded fnv64。
- **预期**：frame0 含 setup（instantiate ~23–25s、build ~12s、plan_parse ~2.5s），frame>=1 仅
  reset/input_load/launch+sync/post/write，静默模式约 15–20s/帧（待实测，单次采样有波动）；
  所有帧 14/14 输出逐位等于 R0 one-shot 基线。窗口结束后回传 `FRAME_TIMING`/`REUSE_TIMING`、
  `sha256sums`、健康检查与每帧 wall/日志体积到 `artifacts/xmnpu/p3fusion/evidence/r1_<ts>/`。

### 4.1 真机窗口 1（2026-12-22 22:57）——preflight 失败，已停止

- lead 批准单次窗口后执行 `artifacts/xmnpu/p3fusion/r1_device_ab.py --run-device --window-approved
  --out-dir artifacts/xmnpu/p3fusion/evidence/r1_20261222_2258`；**preflight 即失败，未 push R1、未运行
  任何帧、未尝试 1080p、未重试**。
- 失败原因：960x544 staging 的 `in_list.txt`（sha `8364d7e0…`，14 行）指向 `io_cache/<hash>.bin`，
  但设备 `io_cache` 只剩 55 个 1080p 输入文件，960 的 14 个 pool 文件全部缺失
  （`MISSING:__inpool0..13`；1080p in_list 55/55 存在）。960 plan sha `1952a35b…`、in_list/out_list sha、
  13 个 ELF、基线输出 `out_p00..13.bin` 均在且匹配；健康正常（boot_id `26dedf3e-08ea-45fa-84f7-a615a0c1101a`、
  uid=0、MemAvailable 9,304,684kB、/data free 182,864,864kB、runner_pids=[]、.devlock 存在）；
  old/R0 runner sha 未变；R1 未 push。
- 证据：`artifacts/xmnpu/p3fusion/evidence/r1_20261222_2258/`（`preflight.json`、`health_before.json`、
  `r1_device_result.json`）。按 lead 门禁停止并上报；待 lead 指示（重建 960 输入后新窗口 / 仅 1080p / 其他）。

### 4.2 真机窗口 2（2026-12-23 08:08）——1080p 运行段 SIGSEGV，已停止

- lead 批准并执行 `artifacts/xmnpu/p3fusion/r1_device_ab.py --run-device --window-approved
  --shapes 1080p --out-dir artifacts/xmnpu/p3fusion/evidence/r1_1080p_20261223_0808`（单次、持锁、
  timeout 900s、前后健康检查；基线为 R0 opt_warm 1080p 62 段 plan `c1d51098…`）。
- **结果 verdict=fail**：runner `RUNNER_EXIT=139`（SIGSEGV），host_wall 9.764s；日志仅 302B，
  打印 `plan: ../plan.xkg nodes=185541 edges=558244 bufs=353855` 后即崩溃；无 `FRAME_TIMING`、
  无 `REUSE_TIMING`、输出 0/14×3 帧。证据 `r1_device_result.json`（issues: `RUNNER_EXIT != [0]` 等）。
- 判定：R1 新复用路径在 plan 建图/阶段初始化段 segfault（未进入 launch/sync，非 NPU 内核崩溃）；
  preflight PASS；postcheck PASS（健康，boot_id `26dedf3e-08ea-45fa-84f7-a615a0c1101a` 不变、
  uid=0、runner_pids=[]）。远端失败 run_dir `…/1920x1080/r1_1920x1080_20261223_080812` 已清理；
  R1 二进制 `xmnpu_kgraph_run_r1`（221,992B sha `5d80c232…`）未覆盖 old/R0；未重试。
- 下一步：离线根因（对照 one-shot 路径与 `parse_plan_reuse`/`instantiate` 的 62 段句柄/buffer
  alias 初始化；新候选必须新文件名/新 SHA，不改 `xmnpu_kgraph_run_r1`），本地 host mock 覆盖
  多段 plan 与失败路径后再申请新窗口；R1 收益暂不可宣称。

### 4.3 离线根因进展与 R1b 诊断候选（2026-12-23 09:00–09:53，未触设备）

- **代码/反汇编对照**：`prepare_reuse_nodes` / `create_reuse_graphs` 与 one-shot
  `run_graph_nodes` 规范化后建图、add、deps、instantiate 逻辑一致；`GraphExecImpl::Instantiate`
  （libxnumd `0x8d9cc`）只按 topo 序调每节点 `PrepareIB`，不读取 buffer 内容；`GraphImpl::Check`
  （`0x883a4`）只写日志；`GraphExecImpl` 构造保存 `GraphImpl*`/节点数组指针，故 graph 不能先于
  exec 销毁。**R1 与 one-shot 的实质差异**：(a) R1 同时保留 62 个 graph/exec（one-shot 每段
  launch 后立即 destroy）；(b) R1 在建图前尚未加载 in-files（one-shot 先 load 输入再建图）。
  libxnumd 符号/反汇编未找到显式图数量/节点上限或 "too many graphs" 检查；已知上限仍是单次
  instantiate ~7081 节点/1,622,452 argbytes（`--split-nodes 3000` 安全）。
- **host mock 证据**：用 `tools/test_xmnpu_kgraph_runner_cli.py` 的 mock libxnumd 在真实 1080p
  plan（185,541 nodes / 558,244 edges / 353,855 bufs / 62 段）上运行 R1b：
  `--reuse 1 --quiet --timing --reuse-progress --split-nodes 3000 --no-inspect` → rc=0，
  setup_ms 13100.5、total_ms 13302.1、331 条 `R1P` 进度标记；mock 不模拟设备资源上限，因此
  **不能**在主机复现设备 SIGSEGV，仅证明 runner 的 parse/prepare/create/62 段/进度代码路径正常。
- **R1b 诊断候选**：`artifacts/xmnpu/p3fusion/xmnpu_kgraph_run_r1b`（224,704B，sha256
  `6915add564290bff852d6c177e213b8d0e8e1a697f2a65317186b181f24f6c2d`，AArch64 PIE）：
  - `--reuse-progress`：stderr 无缓冲输出 `R1P` 标记（preload、prepare 每 20k 节点、每段
    graph_created/nodes_added/instantiate start+rc/kept、frame start/launch start+done、setup done），
    用于下次单次窗口定位 SIGSEGV 在 prepare 还是第几段 instantiate；
  - `--reuse-preload`：建图前先加载 in-files，frame 0 跳过 reset/load（其余帧不变）；
  - 默认行为/输出不变；旧 `xmnpu_kgraph_run_r1`（5d80c232…）、R0、old 二进制均未覆盖。
- **测试**：`tools/test_xmnpu_kgraph_runner_cli.py` **13/13 PASS**（新增第 13 项覆盖 progress
  stderr 标记、preload、frame0 跳过 reset/load 且输出逐位一致）；`tools/test_xmnpu_guard.py`
  **184/184 PASS**。证据 `artifacts/xmnpu/p3fusion/evidence/r1_offline_r1b_20261223/`
  （runner_cli_test.txt、guard_test.txt、host_mock_real_1080p*.{out,err}、summary.json、sha256sums.txt）。
- **根因结论状态**：**尚未确证**。当前假设优先级：① 设备侧多 graph/exec 共存资源限制
  （R1 保留 62 个，one-shot 逐个销毁）；② 建图/instantiate 时输入未加载导致的隐式依赖（已提供
  `--reuse-preload` 对照）。下一步需 lead 批准单次诊断窗口，用 R1b `--reuse-progress`（可先不带
  preload）跑 1080p，按最后一条 `R1P` 标记定位崩溃阶段/段号；不触设备、不重试。

### 4.4 真机窗口 3（2026-12-23 12:01–12:02）——R1b 单次诊断窗口：`seg=3 instantiate start` 后 SIGABRT

- lead 批准的单次诊断窗口，门禁 `artifacts/xmnpu/p3fusion/r1b_device_ab.py`（R1B_SHA 固定
  `6915add5…`，dry-run 通过），命令：
  `tools/mlvenv/bin/python artifacts/xmnpu/p3fusion/r1b_device_ab.py --run-device --window-approved
  --out-dir artifacts/xmnpu/p3fusion/evidence/r1b_1080p_20261223_1201`。
- 安全记录：preflight ok（boot_id `26dedf3e-08ea-45fa-84f7-a615a0c1101a`、`su -c id` uid=0、
  runner_pids=[]、mem_available 8,876,368 kB、/data free 183,096,464 kB）；持 `.devlock` flock；
  单次 `timeout 900`；R1b 以新文件名推送并校验远端 sha256=`6915add5…`（`r1b_pushed=true`），
  old/r0/r1 的 sha256 前后一致（`6cccfb7a…`/`2302b996…`/`5d80c232…`）未被覆盖；只写
  `/data/local/tmp/fsr4_npu` 与 `/tmp`；运行 flags `--reuse-progress --reuse 1 --timing --quiet
  --split-nodes 3000 --no-inspect`，1080p plan sha `c1d51098…`、in_list sha `c2fcdf5b…`；
  postcheck ok（boot_id 不变、uid=0、无残留进程）；远端 run_dir
  `…/1920x1080/r1b_1920x1080_20261223_120201` 已清理（`cleaned=true`）；无重试。
- **结果 verdict=fail**：`runner_exit=134`（SIGABRT，128+6；不同于 R1 窗口的 139/SIGSEGV），
  host_wall 10.191s，日志 1,486B/39 行，共 34 条 `R1P` 标记。最后一条标记：
  **`R1P seg=3 instantiate start`**。完整标记序列（`r1p_markers.txt`）：prepare 全部完成
  （185,541 节点、353,855 buf，逐 20k 节点进度）、`R1P validate start`、`prepare done`、
  `create start nodes=185541 split=3000`；seg0/1/2 均 `graph_created`→`nodes_added=3000`→
  `instantiated rc=0`（249.6/369.0/591.3 ms）→`kept segs=1/2/3`；seg3 `graph_created`、
  `nodes_added=3000`、`instantiate start` 后无任何输出即退出。无 `FRAME_TIMING`、无
  `REUSE_TIMING`、无帧输出；准备/建图/帧 launch 均未崩溃。
- 证据：`evidence/r1b_1080p_20261223_1201/`（`r1b_device_result.json`、`1920x1080.log`、
  `r1p_markers.txt`、`r1p_last.txt`、`preflight.json`、`health_before/after.json`、
  `remote_cleanup.json`、`out_list_*.txt`、`sha256sums.txt`）。
- 判定：崩溃位于**第 4 个 segment 的 `midaGraphInstantiate` 内部**（seg3 = plan 节点
  9000..11999），发生在 libxnumd 返回 rc 之前；不是 preload（本次未用 `--reuse-preload`）、
  不是 plan 解析/prepare、不是 frame launch/sync。R1(139) 与 R1b(134) 失败阶段一致，信号差异
  指向 libxnumd 即时失败清理路径的不确定性（见 §4.5）。

### 4.5 离线根因结论与 R1c 修复候选（2026-12-23 12:03–12:40，未触设备）

- **已确证（设备标记）**：崩溃阶段 = seg3 的 graph instantiate；前 3 段 instantiate 成功并常驻，
  prepare 与缓冲准备全部完成；无帧 launch。
- **机制（高置信假设，反汇编+计数推导）**：`notes/xmnpu-p3-memory.md` §3.5 记录设备
  `midaMemoryAlloc -> 9` 发生在第 ~32,752 个顶层 handle（上限 ~32,768）。打包后 1080p 虽仅
  1,469 个 top-level buffer，但 R1/R1b 每个常驻 graph 的 instantiate 会按节点再分配驱动 buffer：
  建 `GraphExecImpl` 时每个节点的 `KernelGraphNodeExecImpl` 经 `SubgraphExecImpl(DeviceImpl*,
  NodeImpl*)` 构造函数**无条件**分配一个 `NPU_SubgraphExec`（256B，flag 1，`0x73a00`，返回值
  未检查）；随后 `SubgraphExecImpl::Instantiate` 为每个节点分配 `NPU_IBCmd`、`NPU_OBCmd`
  （`GetIBSize` 中 OB size 含每 kernel 子节点 8B，故恒 >0），printf size>0 时再分配
  `NPU_KernelPrintf`；stack 非零节点（quant）另分配 `NPU_KernelStack`（32768B）。按
  ~3 handle/节点计：前 3 段常驻后约 `1469 + 3 图级 + 3×3000×3 + (30+230) ≈ 28.7k`，seg3
  （3000 节点 +300 stack）需再 ~9.3k，必越过 ~32,752 上限，失败点正好在 seg3 的 instantiate
  内（先耗尽 handle 的节点中途返回失败）。
- **为什么是 134/139 而不是干净的 rc**：反汇编显示 instantiate 失败后的清理路径存在缺陷——
  `GraphImpl::Instantiate` 失败后销毁 `GraphExecImpl`，而节点执行对象持有的
  `SubgraphExecImpl` 指针在失败路径被释放后残留（`KernelGraphNodeExecImpl::Prepare`
  `0x8c5c8` 在 instantiate 失败时 `0x8c69c` 调 `SubgraphExecImplD1Ev` 并 free 但未清
  `[this+0x18]`，随后 `GraphExecImpl::~/Destroy` 再次析构 `[this+0x18]`），触发分配器 abort
  （SIGABRT 134，`KernelGraphNodeExecImpl::~` `0x8c538` 二次 free）或悬空访问（SIGSEGV 139）。
  该缺陷是 libxnumd
  内部错误处理问题，runner 无法捕获；run 期间的驱动日志被 `--quiet`/driver 关闭，所以 stderr
  没有额外错误行。**尚未在设备上抓取 libxnumd 内部原因/回栈**，故将“句柄耗尽触发失败清理”
  整体标为高置信假设；已确证的只有崩溃阶段。
- **R1c 修复候选（新文件，不覆盖旧二进制）**：`artifacts/xmnpu/p3fusion/xmnpu_kgraph_run_r1c`
  （231,832B，sha256 `775c0bedd1df92a59bfb10ac39dc65f0f39b12c0e735d079852c99f8ed2da15a`，
  AArch64 PIE）。新增 `--reuse-subgraph`：用 `midaSubgraphCreate(&sub, dev, nullptr)`（与 xnnl_conv_probe 相同的三参调用，config=NULL）/`midaSubgraphAddKernelNode`/
  `midaSubgraphInstantiate` 把每段建成**一个 subgraph**（零 `midaSubgraphExecParams`，由一个
  IB/OB/stack 集合覆盖整段，handle 数 O(段数) 而非 O(节点数)）；add 顺序即 plan 节点顺序
  （段内依赖校验为“只允许指向本段更早节点”，跨段依赖由顺序 launch 保证），launch 用
  `midaStreamLaunchSubgraphAsync`（`midaLaunchConfig` 全零 + cu_num=1、ddr_ratio=1.0、
  fw_timeout=10000、name="xmnpu_kgraph_run"），帧循环/输入重载/输出语义不变。旧图模式
  不变，另加 `--reuse-fd-budget N`/自动预算 preflight：在 instantiate **之前**检查
  `open_fds + (子图? 64 : seg_len*4+16) > min(RLIMIT_NOFILE,32768)-64` 时以 exit 12 干净退出
  并打印 `reuse handle budget exceeded…`（R1b 式图模式在 seg3 前即会拒绝，避免再次撞 libxnumd
  失败清理）。host 符号全部 dlsym 可选，缺失时仅 `--reuse-subgraph` 报错，R0/R1 行为不变。
- **离线验证**：`tools/test_xmnpu_kgraph_runner_cli.py`（mock libxnumd）**15/15 PASS**；新增第
  14 项覆盖 `--reuse-subgraph` 单段/拆分两段、add-order emulation 输出逐位一致、无 graph API
  调用、`LaunchSubgraphAsync`、`s_create/s_add/s_inst/s_launch/s_destroy/s_exec_destroy` 计数、
  子图 instantiate 失败清理（rc=7、sub 销毁、无 exec/buffer/module 泄漏）；第 15 项覆盖预算
  preflight（图模式 rc=12、g_inst=0、g_destroy=1、buffer/module 释放）、预算覆盖后正常通过、
  `--reuse-subgraph` 需配 `--reuse`、`--help` 文本。交叉编译 `aarch64-linux-android35-clang++`
  RC=0（仅既有 unused-function warnings）。证据 `evidence/r1c_offline_20261223_1240/`
  （`runner_cli_test.txt`、`build_notes.txt`、`host_help.txt`、`file.txt`、`r1c_source.diff`、
  `summary.json`、`sha256sums.txt`）。
- **本轮（§4.5 离线阶段）未做**：未申请/执行 R1c 真机窗口；未改 guard/GC/onnx/compile 其他文件；
  未 git commit（该窗口随后已按 §4.6 执行）。
  **下一次窗口建议**（待 lead 批准）：用 `xmnpu_kgraph_run_r1c`（新 gate 固定 SHA
  `775c0bed…`，沿用 `r1b_device_ab.py` 全部安全门禁）只跑 1080p，flags
  `--reuse-subgraph --reuse-progress --reuse 1 --timing --quiet --split-nodes 3000 --no-inspect`；
  期望看到 `R1P seg=0 start=0 len=3000 subgraph_created` / `nodes_added=3000` /
  `instantiated rc=0`（无 graph API），全部 62 段 setup 完成并进入帧 0，输出 14 个文件与
  baseline 比对；若失败，按最后一条 R1P 标记停止、保存健康证据，不重试。960 形状仍缺输入，
  待重建后再单独安排窗口。

### 4.6 真机窗口 4（2026-12-23 12:48–12:49）——R1c `--reuse-subgraph` 单窗口：不再崩溃，但输出仅 1/14 正确

- lead 批准的单次 R1c 窗口（m01042）。先按 R1c 门禁做 `--preflight-only` PASS
  （`evidence/r1c_preflight_20261223_1248/`），再执行：
  `tools/mlvenv/bin/python artifacts/xmnpu/p3fusion/r1c_device_ab.py --run-device --window-approved
  --out-dir artifacts/xmnpu/p3fusion/evidence/r1c_1080p_20261223_1249`。
- 安全记录：preflight ok（boot_id `26dedf3e-08ea-45fa-84f7-a615a0c1101a`、uid=0、runner_pids=[]、
  mem_available 8,423,388 kB、/data free 183,129,376 kB）；持 `.devlock` flock 严格串行；
  timeout 900s；R1c 以新文件名推送并校验远端 sha256=`775c0bedd1df92a59bfb10ac39dc65f0f39b12c0e735d079852c99f8ed2da15a`
  （`r1c_pushed=true`），old/r0/r1/r1b 未被覆盖；只写 `/data/local/tmp/fsr4_npu` 与 `/tmp`；
  flags `--reuse-subgraph --reuse-progress --reuse 1 --timing --quiet --split-nodes 3000 --no-inspect`；
  plan sha256 `c1d510984daac1e20a62c23a33e9578089d7a7d8bb0d30e075cd97d0e36363bc`；
  同窗口先跑 64x40 smoke（19 节点/38 buf/1 段，R1P 18 条，`smoke_exit=[0]`，out_sum/out_y16/out_y32
  写出，`smoke.ok=true`），再跑唯一一次 1080p；无重试；postcheck ok（boot_id 不变、无残留进程）；
  远端 run_dir `…/1920x1080/r1c_1920x1080_20261223_124835` 已清理（`cleaned=true`）。
- **结果：`runner_exit=[0]`，不再 SIGSEGV/SIGABRT**；host_wall 44.825s；日志 19,173B/417 行；
  393 条 R1P 标记，最后一条 `R1P frame=0 launch done rc=0`。62 个 segment 全部
  `subgraph_created`→`nodes_added`→`instantiated rc=0`，`graph_deps=0`；帧 0 完成
  launch/stream_sync/device_sync/write（FRAME_TIMING total 44,193.743 ms：plan_parse 2,536.193、
  input_load 5,664.272、build 538.475、instantiate 175.405、launch 34.084、stream_sync 34,736.943、
  device_sync 47.554；REUSE_TIMING total 44,485.358 ms：setup 3,300.505、frame_total 40,893.221、
  teardown 291.549，其中 graph_destroy 118.144ms/62 次）。
- **门禁 verdict=fail，原因不是崩溃**：`outputs_verify` 帧 0 仅 **1/14** 通过——`p00_out`
  （8,298,496B，sha256 `02023a0c8bb7…`）与 baseline 逐位一致；`p01_out`…`p13_out` 的尺寸与
  tail-zero 均匹配，但 sha256/FNV64 全部不同。14 个输出文件都已写出，非缺文件或全零。
- **崩溃根因归档**：§4.5 的“图模式 handle 累积 + libxnumd 失败清理缺陷”假设与设备现象一致；
  R1c 用每段一个 subgraph 将 handle 数降到 O(段数)，窗口无崩溃，验证了“避免逐节点驱动 handle”
  可绕过 R1b 的 instantiate 失败路径。**但 R1c 子图路径的正确性未通过**，不能作为 1080p 交付路径。
- **对 1/14 的已确证事实与假设**：唯一通过的 `p00_out` 由节点 185–245（seg0 前部）写出；seg0 共
  3000 节点，IB 总量必然超过反汇编中 `SubgraphExecImpl::PrepareIBCmd` 的
  `cmp w24, #0x1c000`（0x1c000=114,688B）分段阈值，而 xnnl 子图验证只到 16 节点（远低于阈值）。
  高置信假设：**大 IB 的链式分段（IB chain split）在 subgraph 路径下执行顺序/fence 处理有缺陷**，
  首个 IB 链内的节点正常（p00_out 正确），后续链/后续段产生错误数据；次选假设是 3000 节点单队列
  的子图执行语义或 launch config 约束。尚未在设备抓取 libxnumd 内部日志/分链证据，故标为假设；
  没有审批不申请第二次窗口。若要隔离该假设，下一次窗口可在同一 smoke 栈上逐步增大
  `--split-nodes`（如 64/256/512/768/1024 节点）并逐次校验输出，定位分链阈值。
- 证据：`evidence/r1c_1080p_20261223_1249/`（`r1c_device_result.json`、`1920x1080.log(.gz)`、
  `r1p_markers.txt`、`r1p_last.txt`、`smoke_64x40.log`、`smoke_r1p_*`、`preflight.json`、
  `health_before/after.json`、`remote_cleanup.json`、`out_list_r1c_1920x1080.txt`、
  `sha256sums.txt`）。

### 4.7 R2 流式复用 — 离线实现与真机单窗口验证（2026-12-23 13:05–13:19）

- **设计**（`tools/npu/src/xmnpu_kgraph_run.cpp` 新 flag `--reuse-stream`）：保留常驻的
  parsed plan、buffers、loaded modules 与输入重载逻辑；每帧按 `--split-nodes` 的段范围
  （ReuseSeg{start,len}）**重建 R0 式 graph+exec**：`midaGraphCreate` → 逐节点
  `midaGraphAddKernelNode`（段内 deps）→ 段内 `midaGraphAddDependencies` → 跳过 inspect →
  handle 预算 preflight → `midaGraphInstantiate` → `midaStreamLaunchGraphAsync` →
  stream_sync + device_sync → `midaGraphExecDestroy` + `midaGraphDestroy`。即“计划/内存常驻、
  图定义与 exec 每帧按段重建并立即销毁”，走的是 R0 已被验证的图路径，不复用 R1 的跨帧常驻
  exec，也不依赖 R1c 的 subgraph 大 IB 路径。
- **安全/诊断**：`--reuse-stream` 与 `--reuse-subgraph`、`--clobber-after-add` 互斥，必须配
  `--reuse/--serve N`；每段 instantiate 前调用 `reuse_handle_preflight`（未显式指定预算时按
  min(RLIMIT_NOFILE,32768)-64 与 `seg_len*4+16` 检查，超限 rc=12 并先销毁已建 graph），防止再次
  触发 R1b 的 handle 耗尽失败清理；R2 专用进度前缀 `R2P`（`--reuse-progress`），标记覆盖 stream
  setup、段 build/graph_created/nodes_added/budget/instantiate/launch/done；`FRAME_TIMING` 新增
  graph_destroy 相位，`REUSE_TIMING` 的 inst_calls 累计每帧重建次数、graph_nodes/graph_deps
  累计实际提交数；空 ReuseSeg 占位不进入 teardown 销毁计数。
- **离线验证**：`tools/test_xmnpu_kgraph_runner_cli.py` 扩展为 **17/17 PASS**（mock libxnumd）；
  第 16 项覆盖 R2 2 帧单段与 `--split-nodes 1` 两段：输出逐位一致、g_create/g_add/g_inst/g_launch/
  g_destroy/exec_destroy 与 mod_loads/mem_alloc 计数、FRAME_TIMING/REUSE_TIMING 计数、R2P 标记、
  段内/段间 deps 数；第 17 项覆盖预算拒绝 rc=12（未 instantiate/launch，graph 与 buffer/module
  全部释放）、instantiate 失败 rc=7、launch 失败 rc=8 的清理、选项互斥与 help。
  mock 计时证据（仅证明相位/计数一致，不代表设备时间）：1 段 3 帧 `outputs_ok=True`、
  markers=42、frame_total_ms=[0.178, 0.037, 0.032]、teardown graph_destroy calls=0；
  split1 3 帧 markers=66、frame_total_ms=[0.148, 0.045, 0.044]。
- **构建产物**：`artifacts/xmnpu/p3fusion/xmnpu_kgraph_run_r2`（239,712B，AArch64 PIE，新文件名，
  不覆盖 old/r0/r1/r1b/r1c），sha256
  `9c748699dc7ddff90302913b2cf1ed6a296e44893cc4576fbfd1e99d59e6ff1f`；源码 sha256
  `4a497979632bba9dfa46874091fd23b8091888876beb35ffef4d55fc3d1e9ff6`；测试文件 sha256
  `e204273a097404cb265fb3c9b3f2c5697e3ca2dca236d286f1475e79b8cfec8d`。证据
  `evidence/r2_offline_20261223_1311/`（`runner_cli_test.txt`、`mock_timing.txt`、
  `mock_timing.py`、`help.txt`、`sha256sums.txt`、`r2_source.diff`，以及门禁 dry-run 输出）。
- **真机门禁与单窗口（lead 批准，2026-12-23 13:18–13:19）**：
  `artifacts/xmnpu/p3fusion/r2_device_ab.py`（由 r1c 门禁复制改造；固定 `R2_SHA=9c748699…`、
  新远端名 `xmnpu_kgraph_run_r2`、flags `--reuse-stream --reuse-progress --reuse N --timing
  --quiet --split-nodes 3000 --no-inspect`、boot_id/root/进程/内存/空间/devlock/plan+in_list+ELF
  sha、smoke 64x40、单次 timeout 900s、前后健康检查、run_dir 清理、失败不重试；额外校验远端
  `xmnpu_kgraph_run_r1c` 仍为 `775c0bed…`）。门禁 dry-run 离线通过（`issues: none`）；
  preflight-only 结果 `evidence/r2_preflight_20261223_1318/preflight.json` PASS，随后执行唯一一次
  `--run-device --window-approved`（同锁内先 64x40 smoke 后 1080p 单帧）。
- **真机结果：PASS**。`evidence/r2_1080p_20261223_1320/r2_device_result.json`：`verdict=pass`、
  `issues=[]`、`runner_exit=[0]`、`host_wall_s=96.716`；R2P 标记 517 条，最后一条
  `R2P frame=0 launch done rc=0`（stderr 日志 27,208B / 541 行）；`r2_pushed=True`、远端 sha256
  `9c748699…`；`outputs_verify` frame0 14/14 `sha_match=true`、`all_frames_bitwise_equal_baseline=true`；
  smoke 64x40 `ok=True`、exit 0（19 节点 / 21 edges / 3 outputs）；
  前后健康检查 OK（boot_id `26dedf3e…` 不变、uid=0、无残留 runner，pre mem_available 8,789,416 kB、
  /data free 183,117,084 kB），远端 run_dir 已清理（`remote_cleanup.json` cleaned=true）。
  计时（`--timing`）：`FRAME_TIMING.total=96,213.854 ms`（plan_parse 2,404.873、reset 115.882、
  input_load 4,718.747、build 8,284.301/63、instantiate 23,894.574/62、launch 18.808/62、
  stream_sync 12,842.55/62、device_sync 13.539/62、graph_destroy 43,578.186/62、write 78.446/14），
  `REUSE_TIMING.frame_total=93,341.343 ms`（setup 2,872.488、teardown 142.308）。
  即**每帧按 62 段逐段重建 graph+exec**，1 帧 1080p 与 R0 baseline 逐位一致、无崩溃、handle 安全；
  相对 R1 的常驻 exec 方案没有跨帧零重建收益，但避开了 R1 的 handle 累积与 R1c 的子图大 IB 路径。
- **当前默认推荐**：1080p/常驻复用用 `--reuse-stream`（命令行显式开启；runner 默认行为未改）。
  R1（常驻 graph/exec）与 R1c（`--reuse-subgraph`）保留为已记录的非默认路径；R1c 本轮未再验证，
  其 1/14 输出的分块实验另议（需单独审批窗口）。
- **证据完整性**：`evidence/r2_1080p_20261223_1320/sha256sums.txt` 覆盖除自身外全部 13 个文件，
  `sha256sum -c` 13/13 OK；`evidence/r2_preflight_20261223_1318/` 原先只有 `preflight.json`
  （sha256 `7e0d5620…`）缺校验清单，本轮补写 `sha256sums.txt` 并校验通过（见该目录）。

## 5. 局限

- 真机多帧未执行；R1 的内存峰值与 one-shot 相同（1080p 2.17GB buffers + 353,855 alias 映射常驻到进程结束），
  未在设备验证与其他进程/内存压力的共存；未实现异步双缓冲（R3）。
- `parse_plan_reuse` 与默认 `run_plan_on` 解析逻辑独立维护，后续 plan 语法扩展需同步两处（已有 host
  mock 覆盖基本 buf/subbuf/node/edge/arg；全量 1080p plan 已在真机 R2 窗口验证解析成功，但 host
  mock 尚未运行真实 plan 的全量解析）。
- `--reuse` 不支持 `--batch` 同用；`--iters` 必须为 1（由帧数控制）；每帧输入文件缓存仅帧内去重
  （跨帧重新读文件，输入 1.84GB/帧的设备读开销仍保留，后续可缓存到常驻 buffer 池）。
- 未 git 提交；未改其他模块（p3_compare/guard/preflight/QA 仅回归运行）。
- R1c `--reuse-subgraph` 已真机验证**不崩溃**（62 段全部 instantiate/launch 成功），但 1080p
  输出仅 1/14 与 baseline 一致；小 19 节点 smoke 输出只验证了文件写出/exit 0，**没有做逐位输出
  比对**，因此不能据此宣称 subgraph 路径正确。大 IB 链式分段（PrepareIBCmd 0x1c000 阈值）是最可能
  的原因（§4.6），未做隔离实验；在查清前不要用 subgraph 路径跑大段。
- R2 `--reuse-stream` 已真机验证 1 帧 1080p：逐位等于 R0 baseline（14/14）、无崩溃、handle 安全
  （§4.7），现为默认推荐路径；但**尚未做多帧真机验证**。R2 每帧按 62 段重建 graph+exec，多帧
  场景下相对 R1 没有“零重建”收益，只是正确性/handle 安全回退；跨帧常驻 graph 定义或异步双缓冲
  留待后续。960 形状仍待输入重建。

*最后更新：2026-12-23 13:22（R2 真机单窗口 PASS：1 帧 1080p 逐位等于 R0、无崩溃；R2
`--reuse-stream` 成为默认推荐；R1c 无崩溃但输出 1/14，分块实验另议；R1/R1c 保留非默认）*
