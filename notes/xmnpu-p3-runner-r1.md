# P3 常驻/复用 runner R1（task-112，2026-12-22）

> 状态：**离线实现 + host mock 测试 + aarch64 交叉编译完成；未触设备**。真机多帧窗口待 lead 审核批准，
> 窗口计划见 §4；默认 one-shot / `--batch` 行为不变。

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

## 5. 局限

- 真机多帧未执行；R1 的内存峰值与 one-shot 相同（1080p 2.17GB buffers + 353,855 alias 映射常驻到进程结束），
  未在设备验证与其他进程/内存压力的共存；未实现异步双缓冲（R2/R3）。
- `parse_plan_reuse` 与默认 `run_plan_on` 解析逻辑独立维护，后续 plan 语法扩展需同步两处（已有 host
  mock 覆盖基本 buf/subbuf/node/edge/arg；未在真实 1080p plan 上运行 host mock 全量解析，待真机窗口验证）。
- `--reuse` 不支持 `--batch` 同用；`--iters` 必须为 1（由帧数控制）；每帧输入文件缓存仅帧内去重
  （跨帧重新读文件，输入 1.84GB/帧的设备读开销仍保留，后续可缓存到常驻 buffer 池）。
- 未 git 提交；未改其他模块（p3_compare/guard/preflight/QA 仅回归运行）。

*最后更新：2026-12-23 09:53（R1b progress/preload 诊断候选 + host mock 真实 1080p plan 证据；设备 SIGSEGV 根因待单次诊断窗口定位）*
