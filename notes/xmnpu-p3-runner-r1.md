# P3 常驻/复用 runner R1（task-112，2026-12-22）

> 状态：**R2 `--reuse-stream` 已通过真机单窗口（1 帧 1080p 14/14 逐位等于 R0、无崩溃、handle 安全），
> 现为常驻复用默认推荐路径**；**R1c `--reuse-subgraph` cache-flush 修复（`xmnpu_kgraph_run_r1c_flush`，
> sha256 `e3fd69a2…`）于 2026-12-24 02:03 通过 1080p 全图 62 段 14/14 逐位验证（§4.16），
> 仍为 opt-in**；R1b 真机定位 handle 耗尽 SIGABRT（§4.4），旧无 barrier r1c 与仅 barrier 的
> `d8d6f1ed…` 版本对共享 alias 全图不安全（§4.15 只验证了唯一 buffer 的 1500 节点链）。
> 默认 one-shot / `--batch` 行为不变；详细证据与后续建议见 §4.7、§4.16 与 §5。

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

### 4.8 R2 多帧离线路径（`--frames N` / `--frame-seed`）与 mock 证据（2026-12-23 17:46–18:12，未触设备）

- lead 要求（本轮仅离线实现与测试）：给 runner 增加/确认多帧能力（默认 1 保持兼容），每帧重写
  输入（固定种子）并校验输出，保留 `--reuse-stream --reuse-progress --split-nodes 3000 --no-inspect
  --timing --quiet` 语义；host mock 覆盖 N=2/3、R2P、graph/exec 生命周期与计数、frame 目录输出、
  失败清理；提供离线 `--check` 与真机窗口命令（由 lead 执行）。不触 adb、不改 guard/内核/图编译器、
  不提交，不改 R2 已真机验证的 1 帧行为与旧二进制 SHA 断言。
- **Runner 实现**（`tools/npu/src/xmnpu_kgraph_run.cpp`，diff +139/-2，sha256
  `76ed57faf21e1e99cb038f6739d024ff7056a4aee3f95d58de012807c4de9343`）：
  - `--frames N`（1..1000000，默认 1）等价于 `--reuse N`；若同时给 `--reuse/--serve` 且不一致，
    rc=2；`--frame-seed BASE` 在无 `--reuse/--serve/--frames` 时 rc=2。未显式给 `--frames` 时，
    `--reuse N` 的旧 marker/行为逐字节保持不变（tests 1–17 原断言全部通过）。
  - `--frame-seed BASE`：frame k 以 splitmix64(seed=BASE+k, in-file path) 重写每个 in-file buffer，
    长度不变、与 `test.seeded_in_bytes` 算法一致；不指定 seed 时每帧仍 reset 后重载同一 in-file。
  - `--out-list` 路径支持 `{frame}` 展开，缺失父目录自动 mkdir。显式 `--frames` 时新增 R2P 标记：
    `frame=k input seed=… mode=seeded preloaded=…` / `frame=k input files=… mode=files preloaded=…`、
    `frame=k done rc=…`、`frames done ok=… requested=… rc=…`、`end frames_ok=… requested=… rc=…`；
    `frames_ok` 仅统计 rc=0 的帧。
  - R2 语义保留：setup 只加载模块/分配 buffers 一次；每帧 `stream_reuse_frame` 逐段
    create→add nodes→add deps→preflight→instantiate→launch+sync→exec destroy→graph destroy；
    后续帧 frame counters `mod_loads=0 alloc_calls=0`；任一段失败立即停帧并释放本帧已建对象，
    失败帧不写输出、不留 graph/exec handle（防 R1b 式 handle 泄漏）。
- **Host mock 测试**：`tools/mlvenv/bin/python tools/test_xmnpu_kgraph_runner_cli.py` → **18/18 PASS**
  （新增 test 18；测试文件 sha256 `86a85de2c46a76d1fe4da9848de9d7b9a23453e40a94a6d9b3a14b31670f176a`）。
  - N=3 seeded（`--frames 3 --frame-seed 100 --reuse-stream --reuse-progress --timing --quiet
    --split-nodes 1`）：3 帧输出分别等于 `seeded_in_bytes(100+k, in_path, 16)`；R2P 74 条；
    frame0 `mod_loads=1 alloc_calls=3`、frame1/2 `mod_loads=0 alloc_calls=0`；
    mock stats `g_create=6 g_add=6 g_inst=6 g_launch=6 g_destroy=6 exec_destroy=6 mod_loads=1
    mod_unloads=1 mem_alloc=3 mem_free=3`；`R2P frames done ok=3 requested=3 rc=0`、
    `R2P end frames_ok=3 requested=3 rc=0`。
  - N=3 unseeded：每帧重载同一输入，3 帧输出相同且等于输入文件；`--frames 2 --reuse 2` 兼容；
    `--frames` 与 `--reuse` 不一致、`--frame-seed` 无帧数均 rc=2。
  - 失败清理：`MOCK_FAIL_LAUNCH_AT=3`（frames=2、split=1）→ rc=8，frame0 输出存在、frame1 目录不存在，
    `g_create=3 g_destroy=3 exec_destroy=3 mem_free=3 mod_unloads=1`；`MOCK_FAIL_INSTANTIATE_AT=3`
    → rc=7，`g_launch=2 g_destroy=3 exec_destroy=2 mem_free=3`。
  - `evidence/r2m_offline_20261223_1810/mock_timing_r2m.py` 独立复跑 seeded/unseeded 3 帧，输出逐一
    匹配；mock 计时（约 0.05–0.2 ms/帧）只证明相位与计数路径，不代表设备时间。
- **构建与门禁**：
  - 新二进制 `artifacts/xmnpu/p3fusion/xmnpu_kgraph_run_r2m`（245,152B，AArch64 ELF64 PIE，
    新文件名不覆盖 old/r0/r1/r1b/r1c/r2），sha256
    `69fe00f064962f7de81fb7fa367dcd31a056fa93b550f9970da6c7b8faf83e7e`；旧 R2 二进制
    `xmnpu_kgraph_run_r2` 仍为 `9c748699…`（未改）。
  - 新门禁 `artifacts/xmnpu/p3fusion/r2m_device_ab.py`（sha256
    `f2348df5fb357cbda720b57e8972584221c21e673a0947a8f287e323ec71164d`）：固定 R2M_SHA 与新远端名
    `xmnpu_kgraph_run_r2m`、校验旧 R2/R1C 二进制未被覆盖、preflight（boot_id `26dedf3e-…`、root uid=0、
    无残留 runner、内存/空间、`.devlock`、plan sha `c1d51098…`、输入文件 sha、out_list 14 行模板 sha
    `516c9ff3…`）、同锁内 64x40 smoke 可选先跑、1080p `--frames 3 --timeout 900` 单次不重试、前后
    健康检查、`run_dir` 清理；结果 schema `xmnpu.p3.r2m_device.v1`。
  - 离线 `--check --frames 3` PASS（`issues: none`，未触 adb、未创建 evidence 目录）。真机窗口命令
    （由 lead 持锁执行）：
    - 预检：`tools/mlvenv/bin/python artifacts/xmnpu/p3fusion/r2m_device_ab.py --preflight-only`
    - 唯一窗口（首测 3 帧）：`tools/mlvenv/bin/python artifacts/xmnpu/p3fusion/r2m_device_ab.py
      --run-device --window-approved --frames 3 --timeout 900 --out-dir
      artifacts/xmnpu/p3fusion/evidence/r2m_1080p_<ts>`
    - 远端 flags：`--reuse-stream --reuse-progress --frames 3 --timing --quiet --split-nodes 3000
      --no-inspect`；任何异常冻结并停。
  - 证据：`evidence/r2m_offline_20261223_1810/`（`runner_cli_tests.txt`、`mock_timing_r2m.py`、
    `mock_timing_r2m.txt`、`r1c_output_analysis.py`、`r1c_output_analysis.txt`、`r2m_gate_check.txt`、
    `r2m_source.diff`、`sha256sums.txt`）。

### 4.9 R1c `--reuse-subgraph` 输出错误离线根因分析（2026-12-23 18:00–18:12，无新真机窗口）

- 已有事实（§4.6）：62 段 subgraph instantiate/launch 全 `rc=0`、无崩溃；14 个输出 size 与
  tail-zero 均正确，但仅 pass0 `p0_out`（8,298,496B，sha256 `02023a0c…`）与 baseline 一致；
  pass1–13 的 sha256 均不同，且不等于其它输出的期望值、也不是全零——执行已发生但数据错误。
- 离线写节点映射（`r1c_output_analysis.py`，按 plan 中 TMA 目的子缓冲 `_dst` 或直接输出 buffer）：
  - `p0_out`：32 个写节点 n185–216，全在 seg0（正确输出）；
  - `p01_out` n12311–12420（seg4）、`p02_out` n24515–24623（seg8）、`p3_out` n24699–24715（seg8）、
    `p04_out` n32220–32275（seg10）、`p05_out` n39780–39834（seg13）、`p6_out` n39907–39916（seg13）、
    `p07_out` n45032–45050（seg15）、`p08_out` n50166–50184（seg16）、`p09_out` n56796–56933（seg18）、
    `p10_out` n64438–64493（seg21）、`p11_out` n80908–81719（seg26–27）、`p12_out` n93814–93923（seg31）、
    `p13_out` n125458–128697（seg41–42）；以上 13 项全部错误。
  - 即**唯一正确的输出其写节点都在 seg0 最前面（n185–216）；其余 13 个输出的写节点起点全在 seg4 及以后**。
    修正 §4.6 的粗估：`p0_out` 写节点为 n185–216（32 个节点、29 个 `_dst` 子缓冲），不是 185–245。
  - 注：最大写节点 128697 只说明输出写节点分布到 43 段，plan 总节点为 185,541（62 段）。
- 反汇编量化（libxnumd，aarch64）：
  - `GetKernelIBSize` 0x95b80：单节点 IB 最小 136B（17 words×8；带 cache 标志时 21 words=168B）；
  - `SubgraphExecImpl::PrepareIBCmd` 0x6dccc：累计 IB 达 `0x1c000`=114,688B 触发分链
    （`cmp w24,#0x1c, lsl#12` @0x6df9c）；3000 节点/段的 IB 下界 408,000B ⇒ **每段至少 4 条 IB 链**；
    全部按最小节点计，单链至多 843 节点，p0_out 的 n185–216 必然落在 seg0 首链。
  - xnnl 子图历史验证只到 16 节点（C3，单链内），从未覆盖分链；R2 graph 路径同样 62×3000 节点却
    14/14 正确（每段独立 graph handle + 显式 edges），与“subgraph 大 IB 链式分段路径缺陷”一致。
  - 高置信假设（未在设备抓 libxnumd 内部日志，标为假设）：subgraph 模式下多 IB 链的顺序/链间
    fence 或跨段执行有缺陷，首链之外数据错误；所有后续输出都跨过链阈值。次选假设（launch config
    `cu_num=1/perf=0`、zero eparams、queue w2）已被反汇编/xnnl 文档基本排除：w2 实为 queue id 且全 0，
    eparams 全 0 允许且单 NPU_KernelStack 由内部自动分配，launch config memset 0（`stripe_names` 布局
    写错但未使用）。
- 最小后续实验建议（本轮不执行，需 lead 另批窗口）：在 64x40 smoke 栈上用
  `--reuse-subgraph --reuse-progress --reuse 1 --timing --quiet --no-inspect` 扫描 `--split-nodes`
  （64/256/512/768/1024/1500/3000），单帧、单次、持锁、timeout，比较输出逐位匹配首次失败点，
  验证“跨 0x1c000 链阈值即错”；或在批准后从 libxnumd 侧抓 `ib chain` 日志/验证分链修复。
  在此之前 1080p 继续使用已验证的 R2 `--reuse-stream`（14/14 逐位一致）。

### 4.10 R2M 多帧真机窗口（2026-12-23 18:15–18:21）——3 帧 PASS

- 门禁/二进制：`artifacts/xmnpu/p3fusion/r2m_device_ab.py --check --frames 3` PASS（issues none，
  mock suite 18/18）；runner 为 R2M 新二进制 sha `69fe00f0…`（245,152 B），远端新增
  `/data/local/tmp/fsr4_npu/xmnpu/fsr402_full/xmnpu_kgraph_run_r2m`，旧 R0/R1/R1b/R1c/R2
  二进制 sha 全部保持原值；`--preflight-only` PASS（boot_id `26dedf3e-…`、uid=0、
  mem 8,558,300 kB、data free 183,098,632 kB、无残留 runner、64x40 smoke 栈 sha 可用）。
- 单窗执行（18:15:53–18:21:13，evidence `artifacts/xmnpu/p3fusion/evidence/r2m_1080p_20261223_1816/`）：
  `--run-device --window-approved --frames 3 --timeout 900`；先 64x40 smoke PASS（rc=0，R2P
  `frame=0 launch done rc=0`），随后 1080p 3 帧：runner exit `[0]`，无 parse/sync error；
  R2P 共 1523 条，末条 `R2P end frames_ok=3 requested=3 rc=0`；host_wall 285.8 s，
  setup 3.313 s，frame total 92.893 / 96.077 / 92.839 s，teardown 0.159 s；frame0
  `alloc` 1469 次 / 2.174 GB，frame1/2 `alloc_calls=0`、`mod_loads=0`（跨帧复用生效）；
  每段预算 marker `open_fds=1496 need<=12016 budget=32704`。
- 输出验收：每帧 14/14 输出 sha256/fnv64 与 R0 baseline 逐位一致（`outputs_verify` 每帧
  passes_ok=14/14，`all_frames_bitwise_equal_baseline=true`）；临时输出已按门禁删除，比较
  JSON 留在 evidence。
- 健康/清理：postcheck ok、boot_id 不变（`26dedf3e-…`）、uptime 单调、uid=0、mem_available
  8.95 GB、data free 183.1 GB、runner_pids=[]；远端 run_dir `rm_rc=0`、exists_after=false；
  无重试、无 variant 切换。
- 结论：R2 `--reuse-stream --frames 3` 多帧复用真机 PASS，3 帧重复输出逐位一致；每帧仍按
  62 段重建 graph+exec（R2 语义，不是零重建）。R1c `--reuse-subgraph` 仍未修复（§4.9），
  1080p 默认继续用 R2 `--reuse-stream`。真机多帧窗口已不再“待执行”；表现稳定后可考虑
  R3 异步双缓冲/常驻 graph 定义。

### 4.11 R1c 分链假设隔离实验门禁（离线实现与检查，未触 adb/设备，待 lead 批准窗口）

- 目标（对应 §4.9 假设）：固定现有 R2 二进制（sha `9c748699…`，远端
  `/data/local/tmp/fsr4_npu/xmnpu/fsr402_full/xmnpu_kgraph_run_r2`，不覆盖/不推送），
  在 64x40 smoke 栈 `/data/local/tmp/fsr4_npu/xmnpu/fsr402_p0e2e/64x40/` 上以
  `--reuse-subgraph` 跑同一小 plan，按 `--split-nodes` 序列
  `64,256,512,768,1024,1500,3000` 扫描并与 golden 输出逐字节比较；若首个跨过 IB 链阈值
  `0x1c000 = 114,688 B` 的 split 开始 mismatch 即支持“大 IB 链式分段”假设。每 split 单次
  `timeout 120`、cwd window_dir、每条命令 `flock -x` `.devlock`、不重试、首错停止、
  前后健康检查（boot_id/root/残留 runner）、每 split 清理、失败仍保留 marker 与日志。
  固定 flags：`--reuse-subgraph --reuse-progress --reuse 1 --timing --quiet --no-inspect
  --plan ../plan.xkg --elf-dir ../..`（窗口内每次建 `s<N>/` 为输出目录，cmd `--out-file
  name:s<N>/out_name.bin`）。plan pin sha `5bb7e6f2…`（9,728 B，19 nodes）。
- 新增/更新文件：
  - 门禁 `artifacts/xmnpu/p3fusion/r1c_split_scan_device.py`（sha `b3c4c9a8…`）；支持
    `--check`（纯离线 + 单测）、`--preflight-only`（写
    `evidence/r1c_split_preflight_<ts>/preflight.json`）、`--run-device --window-approved
    --out-dir <dir>`（双门禁，拒绝已有 result.json；`--timeout` 仅允许 1..120，默认 120，
    超过 120 直接报错防止超时外失控）；默认 dry-run。窗口结果写 result.json + 递归
    sha256sums.txt，含 preflight/health_before/health_after、每 split markers/log/
    输出比较、remote_cleanup、verdict、hypothesis_reproduced、summary（含
    `threshold_testable`/`plan_analysis`/caveats）。判定：preflight/hung/失败或 postcheck
    /cleanup/未跑全 → fail；出现输出 mismatch → mismatch；全匹配 → pass。
  - 单测 `tools/test_xmnpu_r1c_split_scan.py`（sha `df12c782…`）17 项：pins/plan/IB 门槛
    推导/args 固定 flags/锁+timeout shell 结构/R1P 标记解析/逐字节比较与缺文件/全匹配/
    mismatch 首错停止/rc 与 timeout 停止不重试/verdict 规则/preflight 各失败态
    （boot_id/root/mem/data/devlock/runner sha/残留进程/输入 sha 等）/
    preflight-fail 不触设备且写 result 与 sha256sums/CLI 参数校验/离线 check/tar 路径穿越
    安全。
  - 64x40 golden 基线 pin 到 `artifacts/xmnpu/p3fusion/baselines/fsr402_p0e2e_64x40/`
    （`provenance.json` sha `25dde134…`）：`out_sum.bin` sha `f4468201…`/fnv
    `e6f0bf8660256dc2`（20,480 B）、`out_y16.bin` sha `b86fd657…`/fnv
    `3c580c815bd44bd8`（10,240 B）、`out_y32.bin` sha `56f8b15d…`/fnv
    `2940781ecb726c3b`（10,240 B）、`device.log`（2026-12-18 设备 e2e 日志）及 18 个输入
    bin（x,bias16,bias32,xp__idx,row0/1__idx,ph00/01/10/11__idx,c00/c01/c10/c11__w,
    y16/y32__scale/__zp）。来源：`/tmp/xmnpu_fsr402_p0_e2e/64x40`（易失）与历史
    `tools/xmnpu_fsr402_p0_e2e.py --verify`；三个输出 fnv64 与 device.log 逐 buf 记录一致
    （本地 interpret 与设备有 1-LSB 差异，故必须用设备 golden 而非本地重算）。
- **关键发现 / 必须先告知 lead 的 caveat**：该 64x40 p0e2e plan 只有 **19 nodes**；
  split 序列全部 > 19 → 每个 split 实际只产生 **1 段（19 节点）**，单节点 IB 下界 136 B
  （带 cache 168 B），整段下界仅 2,584 B（带 cache 3,192 B）<< 114,688 B；按 min-IB 需
  ≥844 节点（带 cache ≥683）才可能过阈值。因此该栈**无法检验“IB 链阈值”假设**，7 个
  split 只会得到 7 次相同的单段 19 节点运行（只能验证 1 段小 subgraph 输出是否逐字节等于
  golden）。门禁在 `--check`/result 中已硬编码该 caveat 并令 `threshold_testable=false`、
  `hypothesis_reproduced` 强制为 false；要真正隔离链阈值，需另 pin 一个 ≥844 节点（最好
  1024+ 节点且多段）的栈/plan（例如本地 `artifacts/xmnpu/fsr402_full/tmp/64x40/plan.xkg`
  的 1723 节点版本 sha `bf889a…`，但需确认设备端已有/单窗推送与输入/输出 golden，本轮未
  擅自改 pin），或直接批准 1080p 62 段隔离窗口（按 §4.9 的 IB 链分界预期在段内某节点处
  失败，但需新的计划与更长预算）。
- 离线验证结果（`artifacts/xmnpu/p3fusion/evidence/r1c_split_offline_20261223_1830/`：
  `check.txt`、`unit_tests.txt`、`preflight_only_NOTE.txt`、`sha256sums.txt`）：
  `--check` rc=0、issues none、local pins OK（runner sha `9c748699…` 239,712 B、plan sha
  `5bb7e6f2…` 19 nodes）、`test_xmnpu_r1c_split_scan: 17/17 PASS`。`--preflight-only`
  需 adb，按本轮“不触设备/adb”约束**未在本会话执行**（NOT_RUN note 已落盘），由 lead
  在持锁/批准后运行并将输出留在 `r1c_split_preflight_<ts>/`。
- 真机窗口命令（由 lead 统一安排；单窗、无重试）：
  `tools/mlvenv/bin/python artifacts/xmnpu/p3fusion/r1c_split_scan_device.py --preflight-only`
  通过后：
  `tools/mlvenv/bin/python artifacts/xmnpu/p3fusion/r1c_split_scan_device.py --run-device
  --window-approved --timeout 120 --out-dir artifacts/xmnpu/p3fusion/evidence/r1c_split_64x40_<ts>`
  （门禁自带每条命令 `flock -x` 锁、`timeout 120`、内层 su 命令、前后健康检查与清理）。
- 本轮未触设备、未新增真机证据、未改 runner/guard/编译器、未 commit。

### 4.12 R1c IB 链隔离栈（1500 节点 Add 链）与专用门禁（离线实现/检查，2026-12-23 18:37–18:47，未触 adb/设备，待 lead 批准窗口）

- 背景：§4.11 发现 `fsr402_p0e2e/64x40` 的 19 节点 plan 无法跨 114,688 B 的
  `PrepareIBCmd` 链阈值。本轮不改 §4.11 的门禁/pin，**新建**一个可离线复现的
  合成栈和独立门禁，用来检验 §4.9 的“大 IB 链式分段”假设。
- 新增栈 `artifacts/xmnpu/p3fusion/r1c_chain_isolation/`（由 `build_chain_stack.py`
  sha `806bd8ad11900edf47c2ccbec8f5b2cee55e67bfbfb0432fa38bd9aa1e234a42` 可重建）：
  - ONNX `addchain1500.onnx` sha `6d0cee42957fd4ac5e6e53e44e1609502c88e554d657d1d9ea18d9cb8faafb58`
    （47,272 B）：1500 个 Add、ops `f16` [1,512]、单个共享 initializer `c=0.0625`；
    经既有 P0 lowering 编译为 `plan.xkg`（sha `6d554978a64742a47eb6aff051a9338e2c1003905ed23abc9e9fa905f869877c`，
    492,861 B，**1500 nodes / 1499 edges / 1502 bufs**）。内核为既有已审计
    `artifacts/xmnpu/tile/elfs/demo_add_f16_add.elf`（`DemoAddKernel`，sha
    `1a7f6db2734a7e87596a990f70b5d79e9321f5ada41873c50c62850daf2b91db`，未改动/未新增
    kernel）。`compile_report.json` sha `9309f19c…`。
  - 输入 `input_x.bin` sha `d4ca6b7b…` / `input_c.bin` sha `a6a003b1…`（各 9216 B = 1024 B
    f16 数据 + 8192 B 零填充），`expected_y.bin` sha `d1c8a877…`（4096 B = 1024 B 顺序
    累加结果 + 3072 B 0x55，匹配 runner 对 out buffer 的填充）。数值取 1/16 的整数倍，
    部分和/终值（x+93.75，≤127.75）在 f16 中精确，无舍入歧义；`--check` 用 NumPy 重算
    并断言等于 f64 精确值→f16。
  - 单节点 `GetKernelIBSize(DemoAdd)=264 B`（loader 探测；33 words×8），保守下界
    136 B/节点。单段 1500 节点 IB：264 B 模型 396,000 B（≥4 链），136 B 下界 204,000 B
    （≥2 链）——单段必然跨 114,688 B 阈值。
- 分段预测（详表见 `evidence/r1c_chain1500_offline_20261223_1845/ib_calculation.md`）：
  - split=256 → 6 段（max 256 节点，IB 67,584 B < 阈值）→ 预期 **match**；
  - split=512 → 3 段（max 512，264B 模型 IB 135,168 B > 阈值；136B 下界 69,632 B < 阈值）
    → 264B 模型下**首个预期 mismatch**；
  - split=768（2 段）/1024（2 段）/1500、2048、3000（1 段）→ 264B 模型均 > 阈值；
    其中 **1024 及以上即使按 136 B 下界也必然越阈值**。
  - 风险/解释：若运行时实际 per-node IB 低于 264 B，首个 mismatch 可能落在 768 或 1024
    而非 512；门禁 `hypothesis_reproduced` 目前只在“baseline 匹配、256 匹配、首个 mismatch
    恰为 512、且之前各 split 均匹配”时为 true，因此窗后要同时看 `first_mismatch_split` /
    `unexpected_early_mismatch` 判断与链阈值假设是否相容。
- 新增门禁 `artifacts/xmnpu/p3fusion/r1c_chain_isolation_device.py`（sha
  `85c2ab2a983f67a29a1c46678edd8d8e4578ad1dadc6731a6061980f806fbac7`）：
  - 固定远端 R2 二进制 `/data/local/tmp/fsr4_npu/xmnpu/fsr402_full/xmnpu_kgraph_run_r2`
    sha `9c748699…`（本地 `artifacts/xmnpu/p3fusion/xmnpu_kgraph_run_r2`，不推送/不覆盖）；
    新栈只推送到 `/data/local/tmp/fsr4_npu/xmnpu/fsr402_chain1500/`（plan/ELF/x/c，远端缺失
    才推送并逐一 sha 校验，同名不同 sha 拒绝；不覆盖旧栈或 runner）。远端栈目录属于
    `/data/local/tmp`，运行 stage 目录 `run_<ts>/` 结束后清理，不删除 pinned 栈。
  - 同一窗口先 baseline：R2 `--reuse-stream --reuse-progress --reuse 1 --timing --quiet
    --no-inspect --split-nodes 3000`（`--out-file y:baseline/out_y.bin`，cwd=`run_<ts>`，
    `--plan ../plan.xkg --elf-dir ..`），必须 `RUNNER_EXIT=[0]`、1 次 instantiated rc=0 +
    1 次 launch done rc=0，拉回与 `expected_y.bin` 逐字节比较；baseline 不匹配/失败即停
    （`baseline_mismatch`/`fail`）。然后按 `256,512,768,1024,1500,2048,3000` 顺序跑 R1c
    `--reuse-subgraph --reuse-progress --reuse 1 --timing --quiet --no-inspect
    --split-nodes <S>`（`--out-file y:s<S>/out_y.bin`），每 S：marker 段内 instantiate rc=0
    数量必须等于预期分段数、恰好 1 个 `launch done rc=0`、`RUNNER_EXIT=[0]`，fail 或输出
    mismatch 立即停止（首错不重试），其后 split 记 `not_run_splits`。
  - 安全/清理：`--check` 纯离线（不触 adb）；`--preflight-only` 只读检查；`--run-device`
    必须带 `--window-approved --out-dir <空目录>`，`--timeout` 仅允许 1..120（默认 120）；
    每条设备命令经 `su -c` 包裹 `flock -x 0 ... 0< /data/local/tmp/fsr4_npu/.devlock` 并于
    内层 `timeout <N>`，严格串行；前后健康检查（boot_id `26dedf3e-…`、root uid=0、无残留
    runner、内存≥3GB、/data 可用≥2GB、devlock 存在且可 flock）；每 stage 拉取输出后清理
    远端 stage 与 tar；只读取预检不写用户数据；失败保留最后 markers/log/result；不重试。
  - 门禁输出：result.json（schema `xmnpu.p3.r1c_chain_isolation.v1`，含 plan_analysis、
    baseline、scans、first_mismatch_split、hypothesis_reproduced、verdict、remote_cleanup、
    postcheck 等）+ 递归 sha256sums.txt；输出文件位于 out-dir。
- 离线验证（全部无 adb/设备）：
  - 新增 `tools/test_xmnpu_r1c_chain_isolation.py`（sha
    `c31064c0ebdaae55f49bb153a8787ee5b52e8655fa89abc8435a3413e9fe3dad`）**18/18 PASS**
    （pins/plan/ONNX 结构+确定性/expected 重算/IB 与 split 矩阵/runner args/flock+timeout
    shell/日志解析/字节比较/分类/verdict/CLI gating/离线 check/无批准不触 adb/tar 安全解包/
    gate help+compile）。测试中早先 4 个失败已修：padding 检查对 bytes 用 numpy 比较、
    ONNX I/O dtype 实际为 f16(label 10)、partial scan outcome 应为 `partial`、verdict
    测试冗余条件。
  - `r1c_chain_isolation_device.py --check` rc=0，local pins OK，plan 1500/1499/1502，
    base config PASS，单测 18/18 PASS。
  - guard plan 严格：`xmnpu_guard.py plan .../plan.xkg --elf-root artifacts/xmnpu/tile/elfs
    --show-info` → PASS（errors=0 warnings=0 waived=11：DemoAdd 基线 ELF 的
    `ISA_CTRL_UNVERIFIED x2` + `ISA_SYNC_UNVERIFIED x9`）；`--lax` 同样 PASS。**未注册新
    guard 条目**，plan/ELF 沿用既有 ELF corpus waiver。
  - 证据目录 `artifacts/xmnpu/p3fusion/evidence/r1c_chain1500_offline_20261223_1845/`：
    `stack_sha256sums.txt`、`guard_plan_strict.txt`/`.json`、`guard_plan_lax.txt`、
    `test_run.log`、`gate_check.log`、`local_check.json`、`ib_calculation.md`、
    `window_commands.txt`、`preflight_only_NOTE.txt`、`summary.json`、`sha256sums.txt`。
  - `--preflight-only` **未执行**（需 adb，本轮禁止触设备，见
    `preflight_only_NOTE.txt`）；`preflight_only`/`run-device` 均待 lead 在持锁窗口内运行。
- 真机窗口命令（由 lead 统一安排持锁执行；本轮不跑 adb；单窗首测，不重试）：
  1. `tools/mlvenv/bin/python artifacts/xmnpu/p3fusion/r1c_chain_isolation_device.py
     --preflight-only`
  2. preflight 通过后：
     `tools/mlvenv/bin/python artifacts/xmnpu/p3fusion/r1c_chain_isolation_device.py
     --run-device --window-approved --timeout 120 --out-dir
     artifacts/xmnpu/p3fusion/evidence/r1c_chain1500_<ts>`
  门禁会自动：校验/推送新栈→baseline（R2）逐字节验证→R1c split 扫描→首错停止→清理并写
  result/sha。窗口建议 900 s 总超时（8 条短命令，每条硬 timeout 120 s；1500 节点/1.5KB
  输入/4KB 输出规模预期每条数秒，但门禁不假设实测时长）。任何异常（boot_id 变化/root
  丢失/超时/健康失败）门禁会停在 fail 并保留日志。
- 未改 guard/内核/编译器/既有 runner/旧门禁/旧 pin；未 commit；未触设备/adb。

### 4.13 R1c 1500 节点链真机单窗（2026-12-23 22:35:57–22:36:00）——split=256 即早期错配

- 门禁前置 bug 修正：真实设备 toybox `flock` 只接受已打开 fd（`flock -n PATH true` 会报
  “Max 1 argument”，恒判 BUSY）；`r1c_chain_isolation_device.py` 健康检查改用
  `exec 0<LOCK; flock -n 0`，并修正 `preflight_issues` 取 `checks["health"]` 的
  `devlock_exists/devlock_free` 字段。`--check` 18/18 PASS，`--preflight-only` PASS
  （health/devlock free/runner 无残留/stack absent/MemAvailable ~8.8GB/data free ~183GB）。
- 窗口（`--run-device --window-approved --timeout 120`，evidence
  `artifacts/xmnpu/p3fusion/evidence/r1c_chain1500_20261223_223600/`）：
  - baseline（R2，`--reuse-stream --reuse-progress --reuse 1 --split-nodes 3000`）：
    exit 0，1 段、R2P instantiate/launch rc=0，out_y 4096 B sha `d1c8a877…` == expected；
    栈推送成功并保留（`fsr402_chain1500`），run 目录已清理。
  - 首次扫描 split=256（R1c `--reuse-subgraph … --split-nodes 256`）：exit 0，
    **6 段**全部 instantiate rc=0、launch done rc=0，无崩溃/超时；但 out_y 4096 B
    sha `3a621276dbdbdcb4723990281521c4ac02c2cd3c71aa739583974d011ee864a6` 与 expected
    仅后 3584 B 一致，**offset 0 起 512 B 错配**（512/4096），`matched=3584`。
  - 预测 split=256 时最大段 IB 67,584 B < 114,688 B，应 match；实际误差在阈值以下即出现，
    **IB-chain 阈值假设未被复现**（`hypothesis_reproduced=false`、
    `unexpected_early_mismatch=true`）。门禁按首错停止，512/768/1024/1500/2048/3000 未跑。
  - 结果：boot_id `26dedf3e…` 未变、root/health 前后 OK、postcheck OK、无 runner 残留、
    run 目录清理、栈保留；无设备异常或重启，无 FROZEN 语义（仅比对失败）。
- 结论/下一步：R1c subgraph 复用路径在**未跨链阈值**（6 段、256 节点/段）即产生固定前
  512 B 错配；重点转向 `--reuse-subgraph` 的段间状态/输出回写映射（而不是继续调 IB 阈值）。
  在找到根因并离线复现前，**不再开 R1c 真机窗口**；R2/R2M 的已通过结论不变。19 节点
  `r1c_split_scan` 旧门禁不再单独用于阈值实验。

### 4.14 R1c 1500 链错配离线根因：subgraph 缺少 kernel→kernel barrier（2026-12-23 22:38–23:00，未触设备）

- **修复前证据**（窗口 evidence
  `artifacts/xmnpu/p3fusion/evidence/r1c_chain1500_20261223_223600/`，§4.13）：baseline
  R2 split=3000 的 out_y 4096 B sha `d1c8a877…` == expected；R1c split=256（6 段，
  256×5+220）6 段 instantiate/launch 均 rc=0、exit 0、无崩溃；out_y sha
  `3a621276…`，`mismatch_bytes=512`、`first_offset=0`。逐字节复核：前 1024 B（512 个 f16）
  全部为 `0x5556`，后 3072 B 为 `0x55`；即已计算的 512 个 f16 全是"末节点读到未提交
  前驱 buffer"的陈旧值（reset 填充 `0x5555` + 单个 c=0.0625 的 f16 结果），不是段间
  offset 漂移，也不是 IB 链阈值（段 IB 67,584 B < 114,688 B）。
- **根因**（pre-fix `tools/npu/src/xmnpu_kgraph_run.cpp` 行号，修复前工作树版本）：
  - `create_reuse_subgraphs`（pre-fix L2266）对每个节点只调用
    `rc = A->sub_add(&h, sub, nd.xn.subGridId, &nd.xn);`（pre-fix L2304），没有插入
    `midaSubgraphAddBarrierNode`；`api_t`（pre-fix L163）也没有 barrier 函数指针。
  - libxnumd 的 subgraph 路径不自动推导 kernel→kernel 的 TMA store→load RAW 依赖：
    `SubgraphExecImpl::PrepareIBCmd` 只按序拼接各节点 IB（仅按 `0x1c000` 切 IB 链），
    `midaSubgraphInstantiate` 也不插入依赖。xnnl 正常 conv 在每个 kernel node 后显式追加
    `midaSubgraphAddBarrierNode(out, sub, queue=0, &mode=0)`（`notes/o3-npu-perf-apis.md`
    §4、L92-93；`SubgraphImpl::AddBarrierNode`@0x66b84）。R1c 把 1500 个 Add 连续放进
    subgraph、每段 256 个节点无 barrier，节点 i 的 TMA load 可在节点 i-1 的 TMA store
    完成前读到 reset/上一帧旧值；split=256 时末节点 n1499 读到 a1498=0x5555，加 c 后为
    0x5556 写入 y 前 512 个 f16（后 3584 B 未写保持 0x55）。split=3000 的 baseline 走
    R2 graph 路径（`midaGraphAddDependencies` 建边），所以逐位正确。
  - 顺序 graph 路径同样无显式 barrier 但正确，说明 graph 依赖不能外推到 subgraph 顺序；
    19 节点 64x40 smoke 未与 golden 逐位比对，不能证明旧 R1c 输出正确（§4.13 已注）。
- **最小修复**（仅 R1c `--reuse-subgraph` 路径；不动 R0/R1/R1b/R2 语义）：
  - `tools/npu/src/xmnpu_kgraph_run.cpp:164` 增加 `sub_barrier` 指针，L258-259
    `dlsym("midaSubgraphAddBarrierNode")`；`--reuse-subgraph` 缺该符号时明确 exit 2。
  - L2320-2339：每个 kernel node `sub_add` 成功后调用
    `A->sub_barrier(&bh, sub, nd.xn.subGridId, &barrier_mode)`，`barrier_mode=0`，
    queue 与 kernel node 相同（现有 FSR4 plan 全为 0）；失败时销毁 subgraph 并 return 7；
    `R1P seg=N nodes_added=K barriers_added=K` 记录每段 barrier 数。
  - 新增诊断开关 `--reuse-subgraph-no-barrier`（必须与 `--reuse-subgraph` 同用，help 可见），
    用于离线复现修复前行为；默认修复生效。
  - 第 3 个参数实际是 subgraph queue id 而非 subGridId（xnnl 传 0）；现有 plan 的
    `subGridId` 均为 0，所以本轮不改既有参数选择，只加 barrier 且与 kernel 同 queue。
  - 旧二进制 `xmnpu_kgraph_run_r1`/`r1b`/`r1c` 未覆盖；R2 已真机验证的 1 帧行为与
    `9c748699…` SHA 断言不变；未改 guard/编译器/内核。
- **离线验证**（未触 adb/设备）：
  - `tools/test_xmnpu_kgraph_runner_cli.py` 增加 test 19：4 节点 copy 链、`--split-nodes 2`
    两段、`MOCK_SUB_HAZARD_MODEL=1` 让 barrier-free 组逆序执行（确定性复现 TMA RAW 竞态）。
    - 默认（含 barrier）：2 帧输出均 == 输入；`midaSubgraphAddBarrierNode` 4 次、
      `s_barrier=4`、`s_add=4`、`s_create=2`、`s_inst=2`、`s_launch=4`、`s_destroy=2`、
      `s_exec_destroy=2`，`mem_alloc=5/mem_free=5`、`mod_loads=1/mod_unloads=1`。
    - `--reuse-subgraph-no-barrier`：2 帧输出均为 reset 零（`0x00*16`），`s_barrier=0`，
      复现"末节点读 stale"；标记 `nodes_added=2 barriers_added=0`。
    - `MOCK_FAIL_SUB_BARRIER=1`：exit 7，`s_create=1/s_add=1/s_barrier=1/s_inst=0/
      s_launch=0/s_destroy=1/s_exec_destroy=0`，buffers/modules 全部释放、无输出文件。
    - `--help` 含新开关；单独 `--reuse-subgraph-no-barrier` 报 exit 2。
  - 命令：`tools/mlvenv/bin/python tools/test_xmnpu_kgraph_runner_cli.py` →
    `test_xmnpu_kgraph_runner_cli: 19/19 PASS`（host g++ 编译 + 19 项 mock；日志见
    `/tmp/r1c_barrier_test.log`，未入库）。
  - 独立 A/B 复核（同 mock 库、4 节点/2 段/2 帧）：默认 barrier 时两帧输出 sha
    `c5e97a2f…` == 输入（`s_barrier=4`）；加 `--reuse-subgraph-no-barrier` 时输出
    `374708ff…`（16×0x00，`s_barrier=0`），复现修复前 stale 读；日志
    `/tmp/r1c_barrier_ab.log`。
- **残留/下一步**：修复尚未真机验证（本轮不触设备）。下一次窗口建议：用
  `r1c_chain1500` 现有栈（plan sha `6d554978…`、expected `d1c8a877…`），先 baseline R2
  split=3000 复核，再 R1c split=256 期望 out_y 与 expected 逐字节一致，然后依次
  512/768/1024/1500/2048/3000；需重新交叉编译新二进制（新文件名，不能覆盖旧 r1c），
  更新 gate pin 后方可执行（本任务未做）。风险：每节点多 8 B barrier IB，3000 节点段约
  多 24 KB IB，可能改变大段的 IB 链切分/性能；barrier mode/queue 已与 xnnl 证据对齐，
  但真机仍需验证；若未来 plan 的 subGridId 非 0，需先校正 queue 参数语义。

### 4.15 R1c barrier 修复交叉编译与真机验证（2026-12-23 23:01–23:03，单窗 PASS）

- **新二进制**：`artifacts/xmnpu/p3fusion/xmnpu_kgraph_run_r1c_barrier`（AArch64 PIE，
  245,848 B，sha256 `d8d6f1ed162dcf442640a4c48555f96a70b76d4a5cd3519ee42b76e2f1b2dbe7`）；
  NDK r27c `-std=c++17 -O2 -Wall -Wextra -fPIE -pie -Wl,--dynamic-linker=/system/bin/linker64
  -Wl,--allow-shlib-undefined -Wl,-rpath,/vendor/lib64:/system/lib64 ... -ldl` 交叉编译
  RC=0，仅 4 个既有 unused-function warning（`Pptr_new`/`Pu32`/`Praw`/`node_label`）；
  未覆盖 R0/R1/R1b/R1c/R2/R2M 二进制。
- **门禁**：`artifacts/xmnpu/p3fusion/r1c_chain_isolation_barrier_device.py`（仅替换
  runner pin 路径与 sha），`--check` PASS（本地 pins/plan 校验 + 18/18 链单测），
  `--preflight-only` PASS（boot_id `26dedf3e…`、root、devlock、MemAvailable 9,072,460 kB、
  /data 183,118,908 kB、无残留 runner）。手工 `su` 写入新 runner 名并核对 sha
  `d8d6f1ed…`；后续统一用 gate 锁模式推送（toybox `flock` 对 fd9 报 Bad file descriptor，
  该次为无并发设备任务的单文件写入，未影响设备状态）。
- **真机单窗**（23:03:11–23:03:19；remote 窗口目录 `.../run_20261223_230312` 已清理，栈保留；
  evidence `artifacts/xmnpu/p3fusion/evidence/r1c_chain1500_barrier_20261223_230311/`）：
  - baseline R2 split=3000：exit 0、out_y 4096 B sha `d1c8a877…` == expected，host_wall
    0.835 s。
  - R1c 7 个 split（256/512/768/1024/1500/2048/3000）：**全部** exit 0、instantiate/launch
    rc=0、out_y 4096 B 均 sha `d1c8a877…` == expected（`mismatch_bytes=0`、
    `first_mismatch_offset=null`）；各 split host_wall 0.335–0.372 s。run.log/markers.txt
    可见 `seg=0 nodes_added=256 barriers_added=256`（其余各段同样 barriers_added=节点数），
    确认新二进制实际插入 barrier。
  - 健康/清理：boot_id `26dedf3e-…` 未变、root OK、devlock free、无残留 runner；
    postcheck OK、窗口目录/临时文件清理完成。gate 的 `verdict=not_reproduced` 表示
    “IB 链阈值错配假说未复现”（全部逐位一致），不是输出失败。
- **结论**：R1c subgraph 1500 节点链在 256..3000 全 split 下与 expected 逐字节一致，
  验证了 kernel→kernel barrier 最小修复。R1c 1080p 62 段全图的正确性/性能与每节点
  额外 8 B IB 的开销尚未真机复验；默认继续 R2 `--reuse-stream`，旧 r1c 二进制继续禁用。

### 4.16 R1c 1080p 共享 alias stale TMA：定位 cache flush 需求与生产修复（2026-12-23 23:22–2026-12-24 02:04）

- **barrier-only 1080p 失败（split=3000 与 2000）**：barrier 二进制
  `xmnpu_kgraph_run_r1c_barrier`（sha `d8d6f1ed…`）在完整 1080p 62 段/185,541 节点上仍只有
  13/14 输出正确（p0–p12 对，p13 错；evidence
  `artifacts/xmnpu/p3fusion/evidence/r1c_barrier_1080p_20261223_2318/`：p13 got sha
  `8e0da519…` vs baseline `ebba8f15…`）。split=2000 复现（
  `.../r1c_barrier_1080p_split2000_20261224_0006/`，got p13 `de1ed670…`）：raw p13 显示
  1107/3240 个 10×64 tile 错、NaN 7,978 / +Inf 286,735 / -Inf 9，大量错误 tile 整块复制
  历史 baseline tile（0/190/523 等）或 5 个 2-row band 拼接。不是数值舍入，而是 tile 中间
  buffer 的旧数据被读入。
- **共享 alias 与最小诊断**：plan 的 p13 链每 tile 6 节点（gatherInt8TmaSt→exactconv→
  gatherFloatTmaSt→elem_affine_f32→dense_f32_f16→tile_add_f16），后接 copy2d 写唯一
  subbuf；memplan 把 exactconv 输出 `n3/n11`（offset 22519808 起 842 tiles）等中间 buffer
  跨 tile 复用。构造 12 节点 2-tile 计划（计划与 payload/输出证据保留在
  `artifacts/xmnpu/p3fusion/r1c_flush_diag_20261224/`，`evidence4/result_20261224_013913.json`），
  q/idx 用非周期随机数：
  - `unique`/`shareB`（只共享 gatherFloat 输出）t1 输出正确（p13_n13 `2bf2a332…`、p13_n14
    `eee7212f…`、p13_n16 `6642a980…`）；`shareA`（exactconv 输出 n3=n11）t1 的 p13_n13/n16
    完全等于 t0 旧值（`ced18394…`/`7e79db96…`），即 gatherFloat 读到了共享 buffer 中 t0 的
    残留数据；R2 graph 模式（`plan_shared_graph.xkg`，显式加依赖边）输出正确。
  - **仅 barrier 不够**：诊断 runner 的 barrier mode=0/1 × 重复 1/2 次在 shareA 上均同样错
    （evidence6）；只有每节点 barrier 后再 `midaSubgraphAddCacheFlushNode` 才修复
    （evidence7/8，shareA/flush 多次复现 pass）。从 xnnl/libxnumd 反汇编得到的调用模板为
    `l1c_mode=4, l2c_mode=2, cache_type=20, l1c_va=0, l1c_va_len=0, l1b/l2b_invalid=0`，
    `midaSubgraphAddCacheFlushNode(&fh, sub, queue, &params)` 紧跟 barrier 调用。
- **生产实现**（`tools/npu/src/xmnpu_kgraph_run.cpp`）：R1c `--reuse-subgraph` 默认每节点
  `sub_add → barrier(mode 0) → cache_flush`，新增 `--reuse-subgraph-no-cache-flush` 仅作
  ablation/诊断（缺 `midaSubgraphAddCacheFlushNode` 时该路径 exit 2；缺 flush 符号且未禁用
  时也 fail-closed）。`R1P` 标记增加 `cache_flushes_added=N`（与 `nodes_added`/`barriers_added`
  同段）；测试 mock 校验 12 字段参数（v[3]=4,v[4]=2,v[10]=20，其余 0）及失败清理；
  `tools/test_xmnpu_kgraph_runner_cli.py` **19/19 PASS**。新二进制
  `artifacts/xmnpu/p3fusion/xmnpu_kgraph_run_r1c_flush`（246,888 B, sha
  `e3fd69a295fd3315194f69e8f1bddc662297b0ce6265a2fedf0fdf21d904cefe`，NDK r27c 同 §4.15 配方）；
  未覆盖 R0/R1/R1b/R2 等旧二进制。旧 `d8d6f1ed…` 对没有共享中间 buffer 的 1500 节点链有效，
  对共享 alias 的 1080p 全图**不安全**。
- **诊断全图单窗（XN_FLUSH 临时补丁）**：01:56:51–01:57:44，
  `artifacts/xmnpu/p3fusion/evidence/r1c_flush_diag_full_20261224_0158/`（97 MB raw tar 未纳入
  artifacts），62 段、185,541 节点、14/14 输出 sha==baseline（p13 `ebba8f15…`），host_wall
  43.041 s；随后编译进生产 runner。
- **生产门禁全图单窗**：2026-12-24 02:03:10–02:04:09（UTC 前一日 18:03:10–18:04:09；窗口目录
  `.../1920x1080/r1c_1920x1080_20261224_020313` 已清理），evidence
  `artifacts/xmnpu/p3fusion/evidence/r1c_flush_1080p_20261224_020313/`（含
  `r1c_device_result.json`、preflight、markers、log、cleanup；不含大 raw 输出）。
  `r1c_flush_1080p_device.py` 以单窗、`.devlock`+timeout900 运行，smoke 64x40 19 节点/19
  barrier/19 flush 通过（host_wall 0.146 s）；全图 verdict **pass**，runner_exit=[0]，
  r1p 393 条无错误，smoke_ok；**14/14 输出 sha==R0 baseline**，p13 33,181,696 B sha
  `ebba8f15434efafcbed512048a1d27fa5668fdf3da16b421ee8c3b0ed16c4a83`、fnv64
  `d9e5a5d1054db4f9`、tail_zero；frame total 43,763.128 ms、launch_sync 32,853.109 ms、
  setup 5,089.959 ms、host_wall 44.425 s（对照 barrier-only 失败窗 42.753 s / setup 3.356 s；
  新增约 1.7 s 量级开销，单次测量）。health before/after boot `26dedf3e…` 未变、root OK、
  devlock free、无残留 runner、postcheck/cleanup OK。生产 runner 已按新路径
  `.../xmnpu_kgraph_run_r1c_flush` 保留；旧 `xmnpu_kgraph_run_r1c_barrier` 未覆盖。
- **复用约束**：R1c 仍为显式 `--reuse-subgraph` opt-in；常驻默认推荐仍为 R2
  `--reuse-stream`（多帧 `--frames N` 已验证，见 §4.10）。cache flush 语义依赖 xnrt/driver
  的该模板与当前 libxnumd；换驱动/平台需重验。该修复仅说明“共享 TMA 输出在 barrier 后仍需
  cache flush”这一可复现机制，尚未做所有 shape/多帧 R1c 性能基准（单帧 1080p 开销见上）。

## 5. 局限

- R2 多帧（R2M `--frames 3`）已 2026-12-23 18:15–18:21 真机 PASS（§4.10，3 帧 ×14/14 输出
  逐位一致，setup 3.3 s、单帧 ~93 s、host_wall 285.8 s）；R2 每帧按 62 段重建 graph+exec，
  多帧场景下相对 R1 没有“零重建”收益，只是正确性/handle 安全回退。
  R1 的内存峰值与 one-shot 相同（1080p 2.17GB buffers + 353,855 alias 映射常驻到进程结束），
  未在设备验证与其他进程/内存压力的共存；未实现异步双缓冲（R3）。
- `parse_plan_reuse` 与默认 `run_plan_on` 解析逻辑独立维护，后续 plan 语法扩展需同步两处（已有 host
  mock 覆盖基本 buf/subbuf/node/edge/arg；全量 1080p plan 已在真机 R2 窗口验证解析成功，但 host
  mock 尚未运行真实 plan 的全量解析）。
- `--reuse` 不支持 `--batch` 同用；`--iters` 必须为 1（由帧数控制）；每帧输入文件缓存仅帧内去重
  （跨帧重新读文件，输入 1.84GB/帧的设备读开销仍保留，后续可缓存到常驻 buffer 池）。
- 本轮改动仅 runner/test/notes/README/SDK（2026-12-24 本地提交），未改其他模块
  （p3_compare/guard/preflight/QA 仅回归运行）。
- R1c `--reuse-subgraph` 旧 1080p 62 段输出仅 1/14，根因为 subgraph 缺 kernel→kernel barrier
  （§4.14）；仅补 barrier 的 `xmnpu_kgraph_run_r1c_barrier`（sha `d8d6f1ed…`）通过唯一 buffer
  的 1500 节点链（§4.15），但在共享 alias 的 1080p 上仍 13/14（§4.16）。最终修复在每个节点
  barrier 后追加 `midaSubgraphAddCacheFlushNode`：`xmnpu_kgraph_run_r1c_flush`（sha
  `e3fd69a2…`）通过 1080p 62 段 14/14、smoke 与 19/19 host mock；R1c 仍为 opt-in，常驻
  默认推荐仍为 R2 `--reuse-stream`。旧的仅 barrier/无 barrier r1c 二进制勿用于共享 alias 全图。
- §4.11 的分链隔离门禁 `r1c_split_scan_device.py` 已离线就绪（`--check` PASS、17/17 单测），
  但固定 pin 的 64x40 p0e2e smoke plan 仅 19 nodes，split 序列 `64..3000` 全 >19 → 每 split
  只 1 段，IB 下界 2,584 B << 114,688 B，**无法检验 IB 链阈值假设**；要隔离需另 pin
  ≥844 节点（实际建议 ≥1024 节点、多段）且带可信 golden 的栈（见 §4.11 caveat）。因此本轮
  未执行真机窗口，也未做 `--preflight-only`（需 adb，由 lead 执行）。

- R2 `--reuse-stream` 已真机验证 1 帧 1080p：逐位等于 R0 baseline（14/14）、无崩溃、handle 安全
  （§4.7），现为默认推荐路径；多帧能力已离线实现（§4.8）并于 18:15–18:21 真机验证 3 帧
  PASS（§4.10：`--frames 3`，3 帧 ×14/14 逐位一致，host_wall 285.8 s）。
  跨帧常驻 graph 定义或异步双缓冲留待后续。960 形状仍待输入重建。

- §4.12 的 1500 节点 Add 链（plan sha `6d554978…`，1500/1499/1502）：22:35:57–22:36:00
  首次单窗（§4.13）发现 split=256 前 512 B 错配、阈值假设未复现；§4.14 定位缺 barrier，
  修复后 §4.15 新二进制 23:03 单窗 baseline R2 + R1c 7 splits（256..3000）全部 4096 B
  逐字节 PASS；该链中间 buffer 全部唯一，不能覆盖 memplan 共享场景，后者见 §4.16。960 形状
  仍待输入重建。

*最后更新：2026-12-24 02:04（新增 §4.16：R1c 共享 alias 的 stale TMA 需在 barrier 后
cache flush；最小 shareA 诊断→诊断 1080p PASS→生产 `xmnpu_kgraph_run_r1c_flush` 1080p
62 段 14/14 PASS，host mock 19/19；默认仍 R2）*
