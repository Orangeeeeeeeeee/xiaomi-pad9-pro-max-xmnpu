# O3 NPU FSR4.1.2 Lite 异步流水线零拷贝（GPU dmabuf 搬运）实验

日期：2026-12-17（第二轮优化，zc-async）
设备：小米平板 9 Pro Max（yingtian / 玄戒 O3），root，NPU 440MHz、GPU `gpufreq_top` 238.74MHz（测后已恢复），全部设备命令持 `.devlock`。
结论：**可行且逐位一致**。**双 arena（双运行时实例）+ pre/post 内 GPU 搬运**把 CPU copyin/copyout（含 mida cache）彻底移出关键路径，`xfg7f` 稳态中位数 **23.0ms → 19.3ms（-3.7ms，约 -16%）**，`xfg7e` 稳态 **25.2ms → 24.4ms**（受 NPU 21.7ms 限制），输出/中间张量 md5 全部与 golden 一致。建议进主干（需接受 2 份 arena 内存与两次 runtime init）。

## 1. 交付文件

| 文件 | 说明 |
|---|---|
| `tools/npu/src/xnnl_fg4_rt_async_zc.cpp` | 在 async runtime 副本上新增双槽 runtime 实例 API：`xfg2_init_slot(slot,plan)`、`xfg2_get_arena_slot(slot,…)`、`xfg2_submit_zc_slot(slot,…)`、`xfg2_finish_zc_slot(slot,…)`；每槽独立 `fg2_rt`（mida device/xnnl/stream/subgraph/buffers）。原有 slot0 接口保留。md5 `c613be1d852db823fe6dfcaa1eeab8c5` |
| `tools/npu/src/fsr412_lite_frameloop_async_zc.cpp` | 双 arena 零拷贝异步主循环：启动时创建第二个 runtime 实例（`xfg2_init_slot(1,plan)`），import 两个 arena dmabuf 为 VkBuffer（`VK_EXT_external_memory_dma_buf`+`VK_KHR_external_memory_fd`，memory type 14，dedicated=1），GPU 540 行 region `vkCmdCopyBuffer` 搬入/搬出，无任何 CPU cache 操作。md5 `97389b147b1ae40ac563815f31e5f1da` |
| `tools/npu/out/fsr412_lite_frameloop_async_zc` | 新二进制（1,043,368B，md5 `57b4169b8cce5eab8a084ae0e8a9eb09`），已 push 到设备 `/data/local/tmp/fsr4_npu/` |
| 设备 `/data/local/tmp/fsr4_npu/zo_d1/ zo_dc{1,2,3}/ zo_e1/ zo_e2/ zo_gl/ zc_gl/ zo_b{1,2,3}/ zo_gl/ zo_eb/` | 本轮验证/基准日志与输出（`log.txt`、`out.rgba16f`、`x0.bin`、`x0_npu.bin`） |

未改动 `fsr412_lite_frameloop_async.cpp`、`xnnl_fg4_rt_async.cpp` 与旧二进制。

## 2. 实现要点

### 2.1 双 arena / 双运行时实例（关键设计）
单 arena 版本（第一版实现，已实测逐位正确）中，x0 与 out 在同一 arena，且 `xfg7f` 计划里 **x0 与 out 张量位于 arena 同一偏移**（in = `[4239360,+8294400]`，out = `[4239360,+8294400]`，in-place）。因此 copyin+copyout 必须串行在 NPU 两帧之间（GPU 搬 8.29MB×2 实测 ~3.2ms，其中 540 行 region copy 比单次大 copy 慢约 3×；单 arena 稳态 21.2–25.0ms，xfer 3.2–3.6ms 仍在关键路径）。

双 arena 版本：
- 两个独立 `xfg2` 实例 slot 0/1（各 1 个 arena：xfg7f 45,772,800B ×2 = 91.5MB；xfg7e 62,300,160B ×2 = 124.6MB），第二实例 init 额外 19–27ms（一次性）。
- 帧 i 使用 slot `s=i&1`，scratch 也按 s 交替：
  - `pre(i+1)`（GPU，提交后异步）：清图（仅首次）+ 0000.spv prepass 写 `scratch[1-s]` → barrier → 540 行 copy 把 padded x0 写入 `arena[1-s]` 的 in 偏移；与 NPU i（slot s）完全并行。若为最后一帧（或 `ZC_SUMS=1`）同时把 padded x0 整块拷贝到 `stg_scr` 供输出/校验（post 的 K1/K2 会把 scratch 低区当 workspace 覆盖，不能等 post 后再读）。
  - host `xfg2_finish_zc_slot(s)`：只 `stream_sync`，无 CPU copy/cache。
  - `wait_gpu()`（pre(i+1) 完成，实际通常已被 NPU 运行时间盖住）→ `xfg2_submit_zc_slot(1-s)` 立即发射 NPU i+1（只用 launch 开销，无 copyin/cache）。
  - `post(i)`（GPU，异步）：540 行 copy 把 `arena[s]` 的 compact out 写入 `scratch[s]` 的 padded NPU-out 区（base `NPU_OUT_BASE=16687104`，行 stride 15392，row y、col x 在 `base+15392*(y+1)+16+x*16`；只写 active 行，padding 在启动时 fill zeros 一次）→ barrier → K1/K2（沿用原逻辑、仅在首次 clear 的优化）。与 NPU i+1 并行。最后一帧（或 `ZC_SUMS=1`）再整块拷 padded out 到 `stg_npu` 供 `out.rgba16f` 写出与 sum。
  - 帧末 `wait_gpu()` 等 post(i)；下一轮才写 `arena[s]`（pre(i+2)），此时 post(i) 已读完，无 WAR 竞争。两 arena 交替天然消除 in-place 计划的 x0/out 冲突，无需额外 barrier/顺序调整。
- 去掉 `xcmd/xfence/record_transfer` 路径（源码中以 `#if 0` 保留单 arena 旧路径参考）；`zc_sums` 校验开销（额外整块 staging 拷贝）默认关闭，`ZC_SUMS=1` 时打开。
- 数据正确性关键点：GPU 写 arena 后 host 等 GPU fence 才 `xnnl` launch；NPU `stream_sync` 完成后才由 GPU 读 arena；CPU 对 x0/out 区间零访问（无 dirty cache 行）。

### 2.2 复现命令
构建：
```sh
NDK=tools/android-ndk-r27c/toolchains/llvm/prebuilt/linux-x86_64/bin
$NDK/aarch64-linux-android35-clang++ -std=c++17 -O2 -fPIE -pie -fopenmp -static-openmp \
  -I nx/third_party/Vulkan-Headers/include -DXNNLFG2_NO_MAIN \
  -Wl,--dynamic-linker=/system/bin/linker64 -Wl,-rpath,/vendor/lib64:/system/lib64 \
  tools/npu/src/fsr412_lite_frameloop_async_zc.cpp tools/npu/src/xnnl_fg4_rt_async_zc.cpp \
  -lvulkan -ldl -o tools/npu/out/fsr412_lite_frameloop_async_zc
```
设备运行（示例；旧基线把二进制换回 `fsr412_lite_frameloop_async`）：
```sh
adb -s 192.168.233.158:5555 push tools/npu/out/fsr412_lite_frameloop_async_zc /data/local/tmp/fsr4_npu/
adb -s 192.168.233.158:5555 shell '{ flock -x 0; cd /data/local/tmp/fsr4_npu; \
  export LD_LIBRARY_PATH=/data/local/tmp/fsr4_npu:/vendor/lib64:/system/lib64; \
  ./fsr412_lite_frameloop_async_zc --data data --weights lite_weights.bin \
    --in frames/f00000.rgba16f --out zo_out --frames 12 \
    --fg-plan xfg7f/fg6_540x960.xfg4 --async; } 0< /data/local/tmp/fsr4_npu/.devlock'
```
稳态公式：`(wall - frame0_total)/(frames-1)`（程序输出 `ASYNC_ZC ... steady=`）。

## 3. 正确性验证（全部逐位一致）

- `xfg7f` 12 帧（`ZC_SUMS=1` 带每帧 sum 校验）：`out.rgba16f` md5 `ed6a2ac66fb35b3319f172ad29075ec3`（golden）、`x0.bin` `be881acc1c39e28916ba52a2f0c49263`、`x0_npu.bin` `397f512ff054dc2e69820ac9bd39042e`；每帧 `x0sum=-4448552`、`outsum=-36855141` 与旧二进制逐帧一致。`ZC_SUMS=0` 3 次运行 out md5 均 golden。
- `xfg7e` 12 帧（in=`[54005760,+8294400]`，out=`[20828160,+8294400]`，两段不重叠）：`ZC_SUMS=1` 与 `ZC_SUMS=0` 的 out md5 均 golden `ed6a2ac6…`，x0 `be881acc…`、x0_npu `397f512f…`，与旧二进制 `zo_eb` 完全一致。
- 导入日志：`ZC arena[0] import OK: arena=45772800B req=45772800B type=14 dedicated=1 in=[4239360,+8294400] out=[4239360,+8294400]`（slot1 同，xfg7e arena=62300160B）。说明：`xfg7f` 的 x0/out 在 arena 中重叠为 in-place，初次实现曾因此把 out 拷成 x0 导致 md5 错误，已由双 arena 彻底规避。

## 4. 性能数据（12 帧，`frames/f00000.rgba16f`，NPU 440MHz，GPU top 238.74MHz）

### 4.1 `xfg7f`（V7 slim+fast，NPU run ≈17.4ms）
| 程序 | 3 次 wall(ms) | frame0(ms) | steady (ms) | SUMMARY pre/npu/post | npu_run |
|---|---|---|---|---|---|
| 旧 async（CPU copyin/copyout，设备 md5 `d9cee885…`） | 318.2 / 311.9 / 352.0 | 66.1 / 59.1 / 62.2 | **22.9 / 23.0 / 26.3**（中位 23.0） | 6.7/4.6/8.8；5.6/4.8/9.1；8.5/3.6/10.0 | 17.0 / 17.4 / 17.5 |
| 新 zc 双 arena | 251.7 / 258.4 / 277.5 | 47.2 / 45.6 / 50.0 | **18.6 / 19.3 / 20.7**（中位 19.3，fps≈52） | 4.1/7.3/9.6；4.6/7.1/9.9；5.9/6.7/10.5 | 17.3 / 17.4 / 17.4 |
| 旧 async 的 copyin/copyout | — | — | 串行 1.2–1.4 + 0.7–0.9 ms | — | — |
| 新 zc 单 arena（第一版参考，另测） | 332.0 / 283.7 / 286.1 | — | 25.0 / 21.2 / 21.5（中位 21.5） | xfer 3.2–3.6ms 在关键路径 | 16.8–17.1 |

双 arena 相比旧版：中位 steady **23.0 → 19.3ms（-3.7ms，-16%）**；相对单 arena zc 再降 2.2ms（把剩余 3.2ms xfer 完全藏进 NPU 执行/pre 之后）。每帧程序耗时（`SUMMARY avg total`）21.0–23.1ms vs 旧 26.0–29.3ms。

### 4.2 `xfg7e`（V7 exact，NPU run ≈21.0–21.7ms）
| 程序 | wall(ms) | frame0(ms) | steady(ms) | npu_run |
|---|---|---|---|---|
| 旧 async（1 次） | 342.3 | 64.8 | 25.2 | 21.3 |
| 新 zc 双 arena（clean，1 次） | 319.5 | 51.0 | **24.4** | 21.7 |
| 新 zc 双 arena（ZC_SUMS=1） | 312.8 | 59.8 | 23.0 | 21.0 |

`xfg7e` 中 NPU 本身 21.7ms 占大头，ZC 收益 ~0.8ms；仍逐位一致。

### 4.3 GPU 锁频对照（仅实验用，测后已恢复 238740000）
`echo 1593600000 > /sys/class/devfreq/gpufreq_top/userspace/set_freq`，NPU 440MHz，`xfg7f` 各 1 次：
- 旧 async：steady `(269.5-52.9)/11 = 19.7ms`，pre 3.8 / post 7.5 / copyin 1.0 / copyout 0.7 / npu_run 16.4。
- zc 双 arena：steady `(243.8-42.6)/11 = 18.3ms`，pre 3.6 / post 9.5 / npu_run 17.1。
- GPU 高频下收益缩小（~1.4ms），因为旧版 CPU 拷贝+GPU 搬运整体更快；默认 238MHz 下 GPU pre/post 本身已接近 NPU 时间（GPU 每帧工作量约 pre 2–4 + x0 copy ~0.9 + post K1/K2 ~8.3 + out copy ~1.6 ≈13–14ms），CPU 拷贝的 ~2ms 与 GPU 抖动叠加，zc 双 arena 收益更大。测后 `gpufreq_top/cur_freq=238740000`、`npu_freq/cur_freq=440000000`，无残留进程。

## 5. 结论与剩余瓶颈

- **结论**：零拷贝异步流水线值得进主干，推荐“双运行时实例 + 双 arena”实现（输出逐位一致；稳态 `xfg7f` 19.3ms 中位 vs 23.0ms）。若设备内存紧张，单 arena 零拷贝版（21.5ms 中位）也可行但收益仅 ~1.5ms；双 arena 额外成本：xfg7f +45.8MB / xfg7e +62.3MB arena 内存，+19–27ms 启动初始化。
- **剩余瓶颈**：
  1. NPU 单帧运行 ~17.4ms（xfg7f）/ ~21.7ms（xfg7e）；zc 后稳态已逼近 `npu_run + 1.5–2ms`（launch/sync 延迟、GPU 抖动/占用）。进一步降帧时间要靠 NPU 计划/频点（或降低 GPU post 抢占导致的共享带宽竞争）。
  2. 默认 GPU 238.74MHz 下 GPU 每帧工作量约 13–14ms，与 NPU 17.4ms 仅差 3–4ms；偶发帧 `post` 到 10.5–12ms、`pre` 到 15.9ms（排队）造成单帧 24–26ms 抖动（3 次运行 max total 45–50ms 含 frame0）。
  3. 540 行 region DMA 每次搬运 ~1.5–1.6ms（比单次 8.3MB copy 0.54ms 慢约 3×，推测小 region 描述符开销）。后续可做：①改 0000.spv prepass 直接以 compact 布局写 `arena[s].x0`，彻底去掉 copyin 方向；②用 compute shader pack/unpack 替代 540 region copy（zc_prof 实测 compute 8.3MB ≈1.1ms/方向，省 ~0.8–1ms）；③把 out copy 后移到 GPU 空闲窗口或与 K1 前处理合并；④post 的 4 张图 clear 目前每帧执行，仍可做跳过优化（本轮未改 post 逻辑，避免影响逐位一致验证）。
- **改动边界**：只新增 `*_zc.cpp`、`tools/npu/out/fsr412_lite_frameloop_async_zc`、本 note 及设备 `/data/local/tmp/fsr4_npu/zo_*` 输出目录；未碰系统分区/系统属性/旧源码与旧二进制。`xfg7f` 计划 in-place 特性（x0/out 同偏移）已在本 note 记录，若后续单 arena 合并需保留 out 先读、barrier、x0 后写的顺序（或直接采用双 arena）。

## 6. 校验痕迹
- 设备二进制运行输出：`zo_d1/log.txt`（ZC_SUMS=1）、`zo_dc{1,2,3}/log.txt`（clean）、`zo_e1/log.txt`（xfg7e ZC_SUMS=1）、`zo_e2/log.txt`（xfg7e clean）、`zo_gl/`+`zc_gl/`（GPU 1593.6MHz 对照）、`zo_b{1,2,3}/`（旧二进制基线）、`zo_eb/`（旧 xfg7e）。
- 频率恢复确认：`gpufreq_top/cur_freq=238740000`、`npu_freq/cur_freq=440000000`。
