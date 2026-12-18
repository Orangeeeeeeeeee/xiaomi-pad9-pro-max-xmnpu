> **更正（2026-12-17 00:38）：** `NPU_OUT_BASE=16684928` 为错误偏移（K1 读取基址应为 **16687104**，差 2176B=136px）；本文中的旧 golden `e3a34a50…` 与 `1a10067d…` 分别是错位输出，新 golden 为 `ed6a2ac6…` 与 `81cca8ab…`。详见 `notes/o3-npu-k1-offset-fix.md`。

# FSR 4.1.2 Lite 单进程帧循环（pre → NPU 15 层 → post）与真机压测

更新时间：2026-12-16 14:10（设备 adb TCP 192.168.233.158:5555，Mali-G2-Ultra-NX，Android 17 / OS4.0.21.0，uid=0 context u:r:ksu:s0）

## 结论

- 已把 Lite 全链路集成进**单个进程**：Vulkan compute prepass（0000.spv，960×540→x0 960×540×16 int8）
  → 玄戒 O3 NPU 15 层（xnnl conv，分组为 10 个子图，NEON 胶水）→ Vulkan compute K1（0009.spv）+ K2（0013.spv）→ 1920×1080 RGBA16F 输出。
- 数值**逐位一致**：单帧（`--zero-pre --frames 1`）与分进程基线 `lite_harness` 的 out.rgba16f/x0.bin/x0_npu.bin/reproj.rgba16f md5 全部一致
  （e3a34a50… / be881acc… / 397f512f… / c954b8db…）；10 帧默认与 `--zero-pre` 的末帧输出也是 `e3a34a50c141788642d17e05d605811f`。
- 真机帧耗时（10 帧平均，含首帧 warmup）：默认（post 保留 pre scratch）**86.1 ms（min 74.3 / max 93.6；pre 21.9 + npu 44.2 + post 18.6）≈ 11.6 fps**；
  `--zero-pre` **82.2 ms（min 74.1 / max 98.3；pre 17.2 + npu 46.0 + post 17.5）**。帧间无流水线重叠（单队列顺序提交）。

## 演进与优化点

| 阶段 | 10 帧均值 | pre | npu | post | 说明 |
|---|---|---|---|---|---|
| 分进程基线（lite_harness pre / fsr412_lite_npu_opt / lite_harness post） | 各进程单帧 29.2 / 38.0 / 18.2 ms（冷启） | 29.2 | 38.0 | 18.2 | 进程启动 + 权重加载/预编译（npu init ~2–3 ms）+ 磁盘 IO |
| frameloop v1 默认（post 读 pre scratch） | 120.7 ms | 15.1 | 41.9 (launch 14.9 + glue 23.1) | 48.7 | **host 从 GPU 写过的 host-visible(uncached) 缓冲读 25 MB + 回写 25 MB**，post 多 ~31 ms |
| frameloop v1 `--zero-pre` | 89.8 ms | 16.0 | 41.5 | 17.3 | x0 提取读 padded 区仍需 ~15 ms（other ≈ 15 ms） |
| **frameloop v2 默认** | **86.1 ms** | 21.9 | 44.2 | 18.6 | 只回读 X0_REGION（8.3 MB host-cached）；post 不再经过 host scratch；out/reproj 仅末帧回读 |
| **frameloop v2 `--zero-pre`** | **82.2 ms** | 17.2 | 46.0 | 17.5 | 同上 |

关键事实：
1. **K1/K2 不读 pre scratch 区域 0**（只读 NPU 输出区 `NPU_OUT_BASE=16684928`，长度 `X0_REGION=PAD_STRIDE*(H+2)=8,342,464`）：v1 的默认与 `--zero-pre` 输出 md5 相同；
   因此 pre 的 scratch 可以留在 GPU 显存，不必 host 往返。
2. **回读 GPU 写过的 host-visible 缓冲非常慢**（25 MB 拷贝 ~30 ms）；改用 `HOST_VISIBLE|HOST_CACHED` 回读缓冲 + fence 后 `vkInvalidateMappedMemoryRanges` 生效（剩余为 GPU 拷贝/CPU 补齐 ~1–2 ms）。
3. **x0 提取**：pre 只从 scratch 拷贝区域 0 到 `stg_scr`（8,342,464 B），host 按 padded 偏移 `16 + PAD_STRIDE*(y+1) + 16*x` 读取 960×16 B/行拼成 compact `x0[i]`（padded→compact 约 1–2 ms）。
4. **post 输入**：host 把 NPU 输出 `N.out`（padded→compact 逆过程）按 `16 + PAD_STRIDE*(y+1) + 16*x` 写入 `X0_REGION` 缓冲 `stg_npu`，post 命令里一次 `vkCmdCopyBuffer(stg_npu → scratch, dstOffset=NPU_OUT_BASE, size=X0_REGION)`，不触碰 pre 区域。
5. **子图分组** `gidx = {{0,1},{2},{3,4},{5},{6},{7,8},{9},{10},{11,12},{13,14}}`（10 个子图/10 次 launch），子图在 init 时 instantiate 一次；15 conv 总耗时 ~38 ms（每 conv ~2 ms）。
6. NPU 侧 ~44 ms 中：launch+sync ≈15.6–17.1 ms，NEON/CPU 胶水（relu/add/concat/d2s/补齐拷贝）≈27–30 ms；pre ≈15–22 ms（含 x0 回读提取），post ≈17–19 ms。

## 实现文件与用法

- 源文件：`tools/npu/src/fsr412_lite_frameloop.cpp`（~1100 行，单文件；由 `/tmp/gen_frameloop.py` 将 `fsr412_lite_npu_opt.cpp` 的 NPU 核心与 `lite_harness.cpp` 的 Vulkan helpers 合并，再把 W/H 宏改名为 IMG_W/IMG_H；main 自写）。
- 编译（NDK r27c）：
  `tools/android-ndk-r27c/toolchains/llvm/prebuilt/linux-x86_64/bin/aarch64-linux-android35-clang++ -std=c++17 -O3 -fPIE -pie -I nx/third_party/Vulkan-Headers/include -Wl,--dynamic-linker=/system/bin/linker64 -Wl,-rpath,/vendor/lib64:/system/lib64 tools/npu/src/fsr412_lite_frameloop.cpp -lvulkan -o tools/npu/out/fsr412_lite_frameloop`
- 设备依赖文件（`/data/local/tmp/fsr4_npu/`）：`lite_data/{0000.spv,0009.spv,0013.spv,weights.bin}`、`lite_weights.bin`、输入 `lite_in_960x540.rgba16f`（4,147,200 B，960×540 RGBA16F；取自 `lite_harness pre` 生成的 `ftest/vcol.rgba16f`）、NPU 运行库 `lib/`（libxnumd/libxnnl/libGAL/... 或 LD_LIBRARY_PATH 含 `/vendor/lib64`、`/data/local/tmp/fsr4_npu/lib`）。
- 运行：
  `LD_LIBRARY_PATH=/data/local/tmp/fsr4_npu/lib:/vendor/lib64:/system/lib64 ./fsr412_lite_frameloop --data lite_data --weights lite_weights.bin --in lite_in_960x540.rgba16f --out DIR [--frames N] [--zero-pre]`
  输出 `DIR/{out.rgba16f, x0.bin, x0_npu.bin, reproj.rgba16f}`（末帧）。
- 环境变量：`O3NPU_CU`（默认 2）、`O3NPU_PERF`（默认 2）；`--zero-pre` 跳读 pre 输出区域（等价把区域 0 清零后放 NPU 输出，仅用于性能对照）。

## 限制与下一步

- 帧间无 pipeline 重叠；NPU 10 次 launch 与 ~28 ms CPU 胶水是下一步优化对象（双缓冲/多流、胶水 NEON 化/融合、relu/激活是否可进 epilogue 或换 NPU 算子，尚未验证）。
- 单帧 86 ms ≈ 11.6 fps，未达 60 fps 目标（Lite 仅神经网络部分；pre/post 是 Mali GPU 着色器；未做长时间温升/功耗、未接入 DroidDeck 层/演示 App）。
- 全链路仅 1920×1080 输出（内部 960×540），未做分辨率降级/回退路径；未与 DroidDeck 的调度/交换链接入。

## OpenMP CPU 胶水并行（2026-12-16 14:15 更新）

在 frameloop v2 基础上把 CPU 胶水与主机端循环用 OpenMP 并行（`#include <omp.h>`，NDK r27c 静态链接 libomp：`-fopenmp -static-openmp`）：
- 并行的函数：`relu_p`、`add_2a_b_p`、`add_clamp_p`、`add_a2b_clamp_p`、`concat_nhwc_p`（快路径 + 通用路）、`copy_padded_in`（按行）、末层 d2s 加法循环（按行）、host 端 x0 提取（按行）。
- 默认线程数 = 设备 CPU 数（设备 `/proc/cpuinfo` 10 个逻辑核；不设置 `OMP_NUM_THREADS` 时默认最快）；`OMP_NUM_THREADS=2/4/8/10` 对比：4 线程 67.2 ms、2 线程 61.5 ms（10 帧），8 线程 52.4–53.0 ms（20 帧 52.4）。

真机结果（`fsr412_lite_frameloop_omp`，同输入/权重）：
| 测试 | avg | min | max | pre | npu (launch+glue) | post | md5 |
|---|---|---|---|---|---|---|---|
| 10 帧 默认线程 | 53.0 ms | 35.4 | 66.2 | 18.0 | 18.4 (9.9+5.8) | 15.9 | e3a34a50… |
| 20 帧 默认线程 | **45.2 ms** | 36.0 | 67.5 | 13.6 | 18.2 | 12.6 | e3a34a50… |
| 60 帧 默认线程（连续） | **47.2 ms（≈21.2 fps）** | 35.1 | 69.8 | 14.9 | 18.0 | 13.7 | e3a34a50… |
| 20 帧 `OMP_NUM_THREADS=8` | 52.4 ms | 45.2 | 66.1 | 17.4 | 18.7 | 15.7 | e3a34a50… |
| 20 帧 `OMP_NUM_THREADS=10` | 51.1 ms | 37.2 | 78.7 | 18.1 | 17.7 | 14.4 | e3a34a50… |

- 相对 v2（86.1 ms 默认 10 帧）**86.1 → 45.2–53.0 ms**（单帧 60 帧平均 47.2 ms ≈ 21 fps）；**所有 md5 与基线一致（e3a34a50…）**；`compile: -fopenmp -static-openmp`（二进制 984,544 B）。
- 60 帧连续压测：前 30 帧 ~41–47 ms，末帧 69.8 ms；thermal_zone 读数从 ~25–35 °C 升到 ~45–55 °C（未观察到降频异常，但未做长时间 >5 分钟测试）。
- 当前主循环为严格串行（pre→npu→post 有历史/scratch 依赖），下一步若继续优化：GPU pre/post 的 13–15 ms 与 NPU launch+sync ~10 ms 可考虑双缓冲历史/多流重叠、或把 relu 等并入 NPU epilogue。

## 2400 帧长稳压测：温升、电流与持续帧率（2026-12-16 14:20）

`fsr412_lite_frameloop_omp` 连续 2400 帧（墙钟 14:18:30 → 14:20:54，约 144 s，含初始化/日志，端到端 ≈16.7 fps；逐帧均值 **55.2 ms**，min 30.4 / max 94.0；pre=16.3 + npu=23.5 + post=14.8）：
- 输出 `out.rgba16f` md5 `e3a34a50c141788642d17e05d605811f` 全程不变；每帧 `x0sum=-4448552 outsum=-36855141` 一致。
- 对比短测（20 帧 45.2 ms）：持续负载下约 +10 ms/帧（SOС 70 °C 附近）；60 帧时 47.2 ms，2400 帧均值 55.2 ms → 持续约 18 fps。
- 温度（/sys/class/thermal，`gpu-ss-1..5` 取 max / `npu-ss-1..6` 取 max / `soc-thermal` / `thermal_zone48 battery`，单位 0.001 °C）：
  - 起始 14:18:30：gpu 28.6，npu 27.9，soc 34.0，batt 25.3；电流 0。
  - +8 s：gpu 46.3，npu 53.3，soc 64.0，batt 25.3；电流 ~1.73 A。
  - +1 min：gpu 50.6，npu 57.5，soc 70.0，batt 28.1；电流 ~1.88 A。
  - +2 min：gpu 52.9，npu 60.9，soc 71.0，batt 30.6；电流 ~1.83–1.88 A。
  - 结束：gpu 44.6，npu 0（释放后），soc 46.0，batt 31.1；电流降至 0.64 A。稳态约 gpu 52–53 / npu 59–61 / soc 70–71 / batt 31 °C。
- 功耗观测：负载时 `/sys/class/power_supply/battery/current_now` 1.72–1.93 A、`voltage_now` ~4.38–4.41 V → 约 7.6–8.5 W（整机电池侧，含屏幕/其它；方向以系统读数为准）。
- OpenMP 环境变量：默认（未设 OMP_NUM_THREADS）最快；`OMP_WAIT_POLICY=active GOMP_SPINCOUNT=300000` 20 帧均值 57.0 ms（热态下与默认 55.0 ms 相当/略差），`passive` 84.9 ms（明显更差）。结论：不设置这些变量。
- 说明：热稳态下 55 ms/帧 ≈ 18 fps 是当前可复现的持续性能；未做 >10 min 压测与降频阈值精细分析。


## 两槽流水线 `fsr412_lite_pipeline`（14:27 实现并真机验证，14:29 重测 2400 帧）

为消除帧间串行等待，新增 `tools/npu/src/fsr412_lite_pipeline.cpp`（源/bin 入 `sdk/npu/fsr412_lite/`）：
- 两帧 slot 双缓冲：`hist/reproj/recur/exposure/outimg` 图像 + `scratch` GPU buffer + `stg_npu` + `dpre/dpost` 描述符集 + `cpre/cpost` 命令缓冲 + `fpre/fpost` fence（`slot = i & 1`）；`vcol/vmv/vdep` 输入图像与 `weights/ubo` 单份共享。
- 调度：提交 pre(0) → 循环 i：`wait fpre[s]` → 提取 x0 → 提交 pre(i+1)（槽 1-s）→ `npu_frame(i)` → 若 i≥2 `wait fpost[s]` → 上传 `stg_npu[s]` → 提交 post(i)（槽 s）→ 循环末 `wait fpost[last]` 后回读 md5 文件。每帧自洽模式下 pre(i+1) 可与 npu(i)/post(i) 重叠（GPU 与 NPU/CPU 并行）；历史/重投影/循环缓冲每帧独立清零（pre/post 内各一 command buffer）。
- 修正：reproj barrier 在末帧用 `TRANSFER_SRC→GENERAL`（回读），其余帧 `GENERAL→GENERAL`；禁止每帧 `sum_i8`（仅首末帧打印 x0sum/outsum）。
- 正确性：1 帧 `frame 0: total=45.8 ms (wait_pre=10.9 xtr=3.5 npu=26.8 [launch=14.3 glue=12.6] postsub=4.0)`；md5 `out=e3a34a50c141788642d17e05d605811f`、`x0=be881acc…`、`x0_npu=397f512f…`、`reproj=c954b8db…` 均与串行基线一致。
- 短测（无每帧求和开销）：1 帧 32.5 ms（wall 55.8）；10 帧 avg 27.6 / wall 296.8（33.7 fps）；60 帧 avg 31.7 / wall 1927.0（31.1 fps，热态）。
- **2400 帧干净 soak（14:28–14:29，墙钟 69.66 s）**：`avg total=29.0 ms`（min 21.3 / max 59.6；`pre=0.0 npu=26.6 post=1.2`，npu 内 launch≈13–15 + glue≈7–14）→ **34.45 fps** 持续；输出 `out.rgba16f` md5 `e3a34a50…` 不变；首末帧 `x0sum=-4448552 outsum=-36855141` 一致。
  - 温度（°C，gpu-ss-1 / npu-ss-1 / soc-thermal / batt）：起始 32.1/0/33.0/29.8 → 5 s：47.2/56.9/68.0/29.8 → 10 s：50.5/60.9/72.0/29.7 → 15 s：52.4/62.6/74.0/29.7 → 20 s：53.6/63.9/75.0/30.2 → 25 s 起稳态波动：~50–52/57–59/64–68/30–32；末 50.6/57.4/64.0/31.8。
  - 电流：5–20 s 采样 2.14–2.28 A；25 s 后 1.52–1.79 A（@4.39–4.44 V → 约 6.7–10.1 W，采样点与负载波动有关）。
- 结论：流水线把 2400 帧均值从 55.2 ms（OpenMP 串行版）降到 29.0 ms（≈1.9×），端到端 34.45 fps；当前瓶颈为 NPU 内部 launch+sync 13–15 ms 与 CPU 胶水 7–14 ms。

## NPU 输出非确定性根因与修复（2026-12-16 17:05）

**现象**：`xnnl_rt`/`fsr412_lite_npu_opt` 在 540×960 上输出偶发错误（md5 每次不同，如 `9cf4106d…`、`0a4ba271…`），8×12/64×40 小输出稳定；错误表现为输出中随机出现 **64 字节对齐的整块全零**（单 conv l1_c3 540×960 一次 304 块=19,248 元素、一次 1115 块=70,535 元素，位置散布且多出现在输出后半），并会传播到后续层。

**定位过程**：
1. 读回顺序实验（`XNNLC_READ_TEST=1`）：CacheStart→copy→CacheEnd、CacheEnd→copy→CacheStart、CacheStart→CacheEnd→copy、64MB 写穿透驱逐缓存后直接 copy、驱逐后 CacheStart→copy 五种方式结果**完全一致**，排除了“CPU 缓存未失效/读到死值”这种简单解释。
2. 输出缓冲区预触碰实验（`XNNLC_PRIME_OUT`）：
   - 0=不处理：8 次仅 1 次正确；
   - 2=CacheStart→只读遍历→CacheEnd：6/6 正确；
   - 3=CacheStart→memset 0x55→CacheEnd：6/6 正确；
   - 4=只 memset 0x55 不做 CacheStart/End：全部错误；
   - 5=只读遍历不做 CacheStart/End：全部错误；
   - 6=仅 CacheStart→CacheEnd（不触碰内存）：9/9 正确。
3. 结论：`midaMemoryAlloc` 分配的 dmabuf 在分配/清零时会给 CPU cache 留下**脏的全零行**；NPU 写 DDR 后，CPU 第一次调用 `midaMemoryCacheStart`（DMA_BUF_SYNC START_RW）会把残留脏行**刷回 DDR**，覆盖掉 NPU 已写好的输出，因此出现随机 64B 全零块。

**修复**：每次 `midaMemoryAlloc` 之后、任何 NPU 写入之前，立刻对该 buffer 调用一次 `midaMemoryCacheStart(mem)` + `midaMemoryCacheEnd(mem)`，把分配器留下的脏 cache 行清掉/失效。已加入：
- `tools/npu/src/xnnl_rt.cpp`（`XNNLC_ALLOC_CLEAN`，默认开）；`tools/npu/src/fsr412_lite_npu_opt.cpp` / `fsr412_lite_npu.cpp` / `fsr412_lite_frameloop.cpp` / `fsr412_lite_pipeline.cpp`（`O3NPU_ALLOC_CLEAN`，默认开）；`xnnl_ops_probe2.cpp`、xnnl_conv_probe.cpp 同步。

**验证**：
- 单 conv `c3_540.xplan` 540×960：修复后 6/6 正确（CU=1/P=0），默认 CU=2/P=2 6/6 正确，md5=`63ef170f34504e90c5a79ff240309c0c`；
- 全图 `fsr412_lite.xplan` 540×960（`xnnl_rt`）：默认 4/4 + CU=1/P=0 3/3 正确，md5=`98eb12b1c07c7a5e3be17553a3882127`；
- `fsr412_lite_npu_opt` 540×960：6/6 正确，md5 同上；
- `fsr412_lite_frameloop_omp` 10 帧：全部 x0sum=-4448552、outsum=-36855141，输出 md5=`e3a34a50c141788642d17e05d605811f`、x0_npu md5=`397f512ff054dc2e69820ac9bd39042e`（与历史 golden 一致）。
- 所有 4 个 runner 已用 NDK r27c 重新编译（`-fopenmp -static-openmp`），`tools/npu/out/` 下为新二进制。

## 全图 NPU 版本 frameloop_fg（2026-12-16 19:00）

按用户要求「编译成在 NPU 跑全图」（m11474），`fsr412_lite_frameloop.cpp` 增加 `--fg-plan <xfg2>`：
- 不传该参数时行为与旧 NPU（15 conv 分组 + CPU glue）完全一致；
- 传入时跳过 `npu_init`，改用链接进来的 `xnnl_fg2_rt`（编译时 `-DXNNLFG2_NO_MAIN`）：
  `xfg2_init(plan)`（一个 subgraph 覆盖整网 27 conv / 12 gather / 5 quant，Hpad>0 时）和 `xfg2_run(x0, out, &ms)`；
  `xfg2_run` 内部完成输入零填充（H×W→Hp0×Wp0）、launch、输出裁剪，无 CPU glue。
- 构建：在 frameloop 原命令（`-fopenmp -static-openmp -I nx/third_party/Vulkan-Headers/include`）上链接
  `xnnl_fg2_rt.o`、`-lvulkan -ldl`，产出 `tools/npu/out/fsr412_lite_frameloop_fg`（1,013,240 B，md5 `88328472…`）。
- 真机：`fsr412_lite_frameloop_fg --data lite_data --in lite_in_960x540.rgba16f --out fo_fg --frames N --fg-plan xfg2/test_540x960.xfg2`
  - 10 帧：稳态 total ~87–90 ms（pre 6.0 / npu 71–72 [run 66.4] / post 9.5 ms），x0sum=-4448552、outsum=-36855141 恒定；
    `out.rgba16f` md5 `e3a34a50c141788642d17e05d605811f`、x0 md5 `be881acc1c39e28916ba52a2f0c49263`、x0_npu md5 `397f512ff054dc2e69820ac9bd39042e`（均与旧 golden 相同）。
  - 60 帧：avg total 92.6 ms（min 84.2 / max 144.5；pre 7.6 / npu 73.1 / post 11.3），输出 md5 不变，≈10.8 fps。
  - init 约 241 ms（405 MB 数据 buffer 分配 + 单子图 instantiate）。
- 全图方案细节、计划格式、逐位证据与后续优化见 `notes/xnnl-fg2.md`、`notes/xnnl-fg2-plan.md`。
