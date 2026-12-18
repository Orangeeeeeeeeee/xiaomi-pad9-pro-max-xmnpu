> **更正（2026-12-17 00:38）：** `NPU_OUT_BASE=16684928` 为错误偏移（K1 读取基址应为 **16687104**，差 2176B=136px）；本文中的旧 golden `e3a34a50…` 与 `1a10067d…` 分别是错位输出，新 golden 为 `ed6a2ac6…` 与 `81cca8ab…`。详见 `notes/o3-npu-k1-offset-fix.md`。

# O3 NPU 异步流水线重叠优化（FSR4.1.2 Lite 端到端）

- 负责：pipe-async；tree `tree-7a47ad0a06ae8201`，task `opt-async-pipeline`
- 设备：小米平板 9 Pro Max（玄戒 O3 NPU + Mali-G2-Ultra-NX MC16），`adb -s 192.168.233.158:5555` root
- 设备文件目录：`/data/local/tmp/fsr4_npu`
- GPU 频率：测量结束后已恢复 `gpufreq_top = 238740000`；NPU 默认 440MHz 未改（`npu_freq=440000000`）

## 1. 结论

把 GPU pre/post 与 NPU 执行做错帧双缓冲异步重叠后，稳态端到端从 **43.0ms (GPU=1593) / 50.8ms (默认 GPU)** 降到 **~25.4ms (GPU=1593) / ~26.8–27.0ms (默认 GPU)**（12 帧运行，稳态 = `(wall − frame0_total)/(frames−1)`）。全配置逐位 golden 不变。

| 配置（V5 plan，`xfg5/fg5_540x960.xfg4`） | 原同步基线 | 异步流水线 |
|---|---|---|
| 默认 GPU 238740000 | avg total 50.8ms（pre 15.1 / npu 20.5 / post 14.1）；本次复测 `fsr412_lite_frameloop_fg4` 10 帧 avg 50.1–51.1ms | 12 帧 SUMMARY avg total 27.3–31.3ms，秒级稳态 **24.4–27.0ms**（多次运行中位数 ~26.8ms）；frame0（含 fill）60–79ms 不计入稳态 |
| GPU 固定 1593600000 | avg total 43.0ms（pre 11.3 / npu 19.9 / post 11.1） | 12 帧 SUMMARY avg total 28.7ms，稳态 **25.4–25.5ms**（两次一致） |
| V4 plan (`xfg4/fg4_540x960.xfg4`) | 未单独复测 | 默认 GPU 10 帧稳态 30.9ms；GPU=1593 10 帧稳态 26.6ms（单次，受系统抖动影响） |

> 注：帧级计时含约 0.4–1ms 的系统抖动；同一时段 `fsr412_lite_frameloop_fg4` 基线复测为 50.1/51.1ms，与 lead 给的 50.8ms 吻合。另外 `pre` 字段是"pre(i+1) 提交+等待残余"的合计，稳态大多 0.2–0.6ms，偶发 10–18ms（GPU pre 超出 NPU finish 窗口或系统抖动），平均 2.5–4.6ms。

## 2. 代码改动点

为不与其它 agent 对 `tools/npu/src/xnnl_fg4_rt.cpp` 的修改（23:34 为 v6 改动）冲突，全部改动放在**新源文件**中，旧二进制/旧源码均保留：

- `tools/npu/src/xnnl_fg4_rt_async.cpp`（原 `xnnl_fg4_rt.cpp` 副本 + 下列 diff）
- `tools/npu/src/fsr412_lite_frameloop_async.cpp`（原 `fsr412_lite_frameloop.cpp` 副本 + 下列 diff）
- 输出二进制：`tools/npu/out/fsr412_lite_frameloop_async`（1,033,192 B，md5 `43562beea16b6f84734ee8de105539e3`）
- 旧二进制未覆盖：`tools/npu/out/fsr412_lite_frameloop_fg4`、`xnnl_fg4_rt` 等保持原样。

### 2.1 `xnnl_fg4_rt_async.cpp`（NPU 运行时拆分 API）

保留 `xfg2_run()` 原语义与结果不变。新增：

- `static int launch_async(fg2_rt &R)`：把原 `launch_exec()` 中 `midaStreamLaunchSubgraphAsync`（`midaLaunchConfig{cu=O3NPU_CU 默认 4, perf=O3NPU_PERF 默认 5, ddr_ratio=1.0, fw_timeout=10000}`）单独拆出，不做 `midaStreamSynchronize`。
- `launch_exec(R)` = `launch_async(R)` + `stream_sync` + `XNNLFG_SETTLE_US` settle，`xfg2_run` 照常调用。
- `extern "C" int xfg2_submit(const void *in, double *copy_in_ms, double *launch_ms)`：
  `cache_begin(input)` → 拷 H 行 × W×16B 到 arena input（尾行补零）→ `cache_end` → `launch_async` → 置 `g_xfg_inflight`；返回 launch 计时。
- `extern "C" int xfg2_finish(void *out, double *sync_ms, double *copy_out_ms)`：
  `stream_sync`（+settle）→ `cache_begin(output)` → 拷 arena output → `out` → `cache_end`，清 inflight。
- `extern "C" int xfg2_submit_ex(const void *src, uint32_t src_stride, uint32_t src_off, double *copy_in_ms, double *launch_ms)`：
  跨行步长版 submit：第 y 行源地址 `src + src_off + y*src_stride`，只拷贝 H 行 × W×16B，直接读 padded host staging（跳过 compact extract）。
- `extern "C" int xfg2_finish_ex(void *dst, uint32_t dst_stride, uint32_t dst_off, double *sync_ms, double *copy_out_ms)`：
  strided finish：只写 H×W×16B 到 `dst + dst_off + y*dst_stride`，直接写 padded staging（跳过 pack）。
- `extern "C" bool xfg2_inflight(void)`；内部 `g_xfg_inflight` 单飞保护（重复 submit 返回 -2，未 submit finish 返回 -3）。
- 与 compact 版共用同一 cache_begin/cache_end、同一 arena 布局/行拷贝顺序，因此**逐位一致**（如输入 padding 已清零）。

### 2.2 `fsr412_lite_frameloop_async.cpp`（前端流水线）

- 新增 `--async`（要求同时 `--fg-plan`，否则报 `--async requires --fg-plan` 退出）；legacy 同步路径完全保留。
- 异步资源双缓冲：
  - `Img reproj[2]`、`Buf scratch[2]`（pre 的 padded x0 区域 `X0_REGION = PAD_STRIDE*(IMG_H+2)`，`PAD_STRIDE=15392`，prepass 输出写到 `scratch[s]+0`，row y 内偏移 `PAD_STRIDE*(y+1)+16`）；
  - `VkDescriptorSet dpre[2] / dpost[2]`（descriptor pool maxSets=8；两套分别绑定 `reproj[s]`/`scratch[s]`，其余 hist/recur/exposure/outimg/vcol/vmv/vdep/ubo 共享）；
  - `stg_npu` 初始化后 `memset(stg_npu.map, 0, X0_REGION)`，保证 padding 保持 0（配合 strided finish_ex 直接写 interior 而不触碰 padding，语义等价于原 pack 清零后写内部）。
- async 主循环（slot `s = i&1`，`pre` 用 slot `1-s`，`post` 用 slot `s`）：
  1. fill：`pre(0)` GPU（提交+等待+`invalidate(stg_scr)`）→ `xfg2_submit_ex(stg_scr.map, PAD_STRIDE, PAD_STRIDE+16, ...)` 启动 NPU0 → `sum_rows_padded(stg_scr.map)` 得 x0sum（NPU0 并行）。
  2. 迭代 i：
     - 若 `!last`：`record_pre(1-s, (i+1)==frames-1)` + `submit_async()` 启动 GPU `pre(i+1)`（与 NPU i 执行并行）；
     - `xfg2_finish_ex(stg_npu.map, PAD_STRIDE, PAD_STRIDE+16, &sync,&cout)` 等 NPU i 完成并直接写入 padded `stg_npu`（嵌在 GPU pre 窗口内）；
     - 若 `!last`：`wait_gpu()` + `invalidate(stg_scr)`（记 pre 残余耗时）→ `xfg2_submit_ex(...)` 启动 NPU i+1（在 GPU post 之前，copyin+launch 被 post 与 host 工作覆盖）；
     - 等 GPU post 前的 host 残余工作（NPU i+1 并行）：`st[i].outsum = sum_rows_padded(stg_npu.map)`；`st[i+1].x0sum = sum_rows_padded(stg_scr.map)`；已无 extract/pack（ex=0、pack=0）；
     - `record_post(s, last)` + `submit_async()` 启动 GPU `post(i)`（与 NPU i+1 并行）→ `wait_gpu()`。post 若最后一帧把 reproj 拷到 `stg_reproj`，否则不拷（省 0.3ms 级）。`post(i)` 内部 pipeline barrier 按是否 last 切换 layout（last: TRANSFER_SRC_OPTIMAL/TRANSFER_READ；else: GENERAL/SHADER_WRITE）。
  3. 循环后：从 padded `stg_scr`/`stg_npu` 的 interior 行拷出最后一帧到 `N.x0`/`N.out`（仅用于写 golden 文件 `x0.bin`/`x0_npu.bin`，不进稳态关键路径），再写 `out.rgba16f`/`reproj.rgba16f`。
- 计时字段：
  - 每帧：`pre`（pre 异步提交+wait 残余）、`ex`=0、`npu=copyin+launch+sync+copyout`、`post`（submit+wait）、`pack`=0、`npu_run=(f0−t_launch[i])+sync_ms`（launch→完成墙钟，含 NPU 并行期）；
  - `SUMMARY frames=... avg total=... (min max) pre npu post`：与旧版同格式；`npu`= avg(subw+sync+cout)；
  - `ASYNC` 行：`wall`、`avg`、`fps`、`pre ex copyin launch npu_sync copyout pack post | npu_run`。
  - **帧0 的 total 包含 fill（pre0 完整 + submit 等）**，不是稳态；稳态按 `(wall − frame0_total)/(frames−1)` 计算。
- 辅助：`sum_rows_padded(base)` OMP 4 线程按行读 padded interior 求 int8 和（用于 x0sum/outsum，避开了未缓存 mapped 区域读的额外拷贝）；`sum_i8` 也改为 OMP `reduction(+:s)`（legacy 路径共用）。
- 原本地的 `extract_x0` / `pack_npup` 被 strided API 取代，`xfg2_submit/finish` compact API 仍保留但 async 路径不再使用。

### 2.3 合并提示（给 lead）

`xnnl_fg4_rt_async.cpp` 是从 23:36 左右的 `xnnl_fg4_rt.cpp` 复制的，另一 agent 在 23:34 已改过 `xnnl_fg4_rt.cpp`（v6 构建）。合并到主干只需把 2.1 的增量（`launch_async` 拆分、`launch_exec`、`g_xfg_inflight`、`xfg2_submit/finish/submit_ex/finish_ex/inflight`）port 到当时的 `xnnl_fg4_rt.cpp`；`fsr412_lite_frameloop_async.cpp` 同理（`--async`、双缓冲、descriptor 两套、循环重排、strided 调用、padded sums、末尾 golden 提取）。

## 3. 构建命令（aarch64 NDK r27c）

```bash
cd "/vol1/1000/DeepSeek 工作区/小米Pad项目"
NDK=tools/android-ndk-r27c/toolchains/llvm/prebuilt/linux-x86_64/bin
$NDK/aarch64-linux-android35-clang++ -std=c++17 -O2 -fPIE -pie \
  -fopenmp -static-openmp -I nx/third_party/Vulkan-Headers/include -DXNNLFG2_NO_MAIN \
  -Wl,--dynamic-linker=/system/bin/linker64 -Wl,-rpath,/vendor/lib64:/system/lib64 \
  tools/npu/src/fsr412_lite_frameloop_async.cpp tools/npu/src/xnnl_fg4_rt_async.cpp \
  -lvulkan -ldl -o tools/npu/out/fsr412_lite_frameloop_async
adb -s 192.168.233.158:5555 push tools/npu/out/fsr412_lite_frameloop_async /data/local/tmp/fsr4_npu/fsr412_lite_frameloop_async
```

（早期版本曾用 `-O3` 编译测试未变性能；最终验证二进制为上面 `-O2` 构建。）

## 4. 设备运行命令（务必持锁；结束后恢复 GPU 频率）

```bash
# 设置 GPU 频率（默认 238740000；测 1593 时写 1593600000）
adb -s 192.168.233.158:5555 shell 'echo 1593600000 > /sys/class/devfreq/gpufreq_top/userspace/set_freq'
adb -s 192.168.233.158:5555 shell '({ flock -x 0; cd /data/local/tmp/fsr4_npu; \
  export LD_LIBRARY_PATH=/data/local/tmp/fsr4_npu:/vendor/lib64:/system/lib64; \
  mkdir -p fo_v5_1593_r1; \
  ./fsr412_lite_frameloop_async --data data --weights lite_weights.bin \
    --in frames/f00000.rgba16f --out fo_v5_1593_r1 --frames 12 \
    --fg-plan xfg5/fg5_540x960.xfg4 --async; \
} 0< /data/local/tmp/fsr4_npu/.devlock)'
adb -s 192.168.233.158:5555 shell 'echo 238740000 > /sys/class/devfreq/gpufreq_top/userspace/set_freq; cat /sys/class/devfreq/gpufreq_top/cur_freq'
# md5 golden
adb -s 192.168.233.158:5555 shell 'cd /data/local/tmp/fsr4_npu/fo_v5_1593_r1 && md5sum out.rgba16f x0.bin x0_npu.bin'
```

约束遵守：使用 `.devlock` flock；未动系统分区/属性；NPU 频率未改（默认 440MHz）；GPU top 测完恢复 `238740000`；只写 `tools/npu/src/`、`tools/npu/out/`、本 note。

## 5. 数据表

### 5.1 12 帧 V5（`xfg5/fg5_540x960.xfg4`，最终 strided 异步二进制）

所有运行每帧 `x0sum=-4448552`、`outsum=-36855141`；md5 全部为 golden：
`out.rgba16f=ed6a2ac66fb35b3319f172ad29075ec3`，`x0.bin=be881acc1c39e28916ba52a2f0c49263`，`x0_npu.bin=397f512ff054dc2e69820ac9bd39042e`。

| 运行 | GPU | frames | SUMMARY avg total (min–max) / pre / npu / post | wall (fps) | 稳态 `(wall−f0)/(N−1)` | ASYNC 均值：ex / copyin / sync / copyout / pack / post / npu_run |
|---|---|---|---|---|---|---|
| m00209 | 238740000 | 12 | 27.3 (15.1–60.0) / 2.4 / 11.0 / 8.9 | 327.9 (36.6) | **24.35 ms** | 0 / 0.6 / 9.8 / 0.5 / 0 / 8.9 / 23.1 |
| m00212 r1 | 238740000 | 12 | 31.3 (21.3–79.0) / 4.6 / 10.7 / 9.4 | 376.1 (31.9) | 27.01 ms | 0 / 1.3 / 7.9 / 1.4 / 0 / 9.4 / 22.7 |
| m00212 r2 | 238740000 | 12 | 30.0 (15.8–65.2) / 4.4 / 9.6 / 9.8 | 360.4 (33.3) | 26.84 ms | 0 / 1.3 / 7.0 / 1.2 / 0 / 9.8 / 22.3 |
| m00212 1593 r1 | 1593600000 | 12 | 28.7 (19.0–65.4) / 2.7 / 12.0 / 8.2 | 344.7 (34.8) | **25.39 ms** | 0 / 1.3 / 9.4 / 1.2 / 0 / 8.2 / 22.6 |
| m00212 1593 r2 | 1593600000 | 12 | 28.7 (22.5–64.5) / 2.5 / 12.0 / 8.3 | 344.6 (34.8) | **25.46 ms** | 0 / 1.4 / 9.1 / 1.3 / 0 / 8.3 / 22.5 |

基线复测（同时段）：
- `fsr412_lite_frameloop_fg4` V5 默认 GPU 10 帧：SUMMARY avg total **51.1** (43.1–71.8) / pre 15.7 / npu 20.8 / post 13.9；另一次 10 帧 avg 50.1 (41.9–74.1)，均与 lead 的 50.8 一致。
- lead 提供的 GPU=1593 基线 43.0 (pre 11.3 / npu 19.9 / post 11.1)。

### 5.2 10 帧 V4 / V5 其他运行

| 运行 | plan | GPU | frames | SUMMARY avg total (min–max) / pre / npu / post | wall | 稳态 | md5 |
|---|---|---|---|---|---|---|---|
| fo_v4_def | `xfg4/fg4_540x960.xfg4` | 238740000 | 10 | 35.2 (24.0–73.8) / 7.3 / 9.9 / 11.2 | 351.8 | 30.89 ms | golden 同 3 项（V4 与 V5 输出逐位相同） |
| fo_v4_1593 | xfg4 | 1593600000 | 10 | 30.5 (20.4–65.9) / 2.9 / 13.5 / 8.4 | 305.1 | 26.58 ms | golden 同 3 项 |
| fo_async_s_def_r1/r2（同二进制，受系统抖动影响） | xfg5 | 238740000 | 10 | r1: 35.2 (17.0–82.2) / 9.4 / 9.0 / 10.5；r2: 32.4 (18.8–75.2) / 5.9 / 10.5 / 10.1 | 351.8 / 324.3 | 29.96 / 27.68 ms | golden 同 3 项 |

> 抖动说明：同一设备在不同时刻运行帧级波动明显（偶发 post 14–17ms、pre 残余 10–18ms、copyout 1.4–4.8ms），上述 10f 两轮与 V4 默认轮恰逢系统较忙；以稳态值和多次运行区间为准。所有运行的每帧 sum 与 md5 均一致。

### 5.3 组件对比（同步基线 → 异步重叠）

- pre：11–16ms GPU → 异步后大部分被 NPU 窗口覆盖；稳态残余 avg 2.5–4.6ms（GPU=1593 时 2.5–2.7ms，默认 GPU 4.4–4.6ms；最佳轮 2.4ms）。
- post：10–14ms（同步）→ 8.2–9.8ms 稳态等待（被 NPU i+1 覆盖），不占关键路径全时。
- NPU：基线 idle `run=17.2–17.4ms`；异步重叠时 `npu_run=22.3–23.1ms`（DDR/总线与 GPU pre/post 互相争用 + 启动延迟），成为主瓶颈。
- copyin/copyout：strided API 后 `ex=0`、`pack=0`；copyout 0.5–1.4ms、copyin 0.4–1.6ms（两档 ~0.5/1.4ms，疑似与行对齐/cacheline 或系统负载有关）。
- 帧0 fill：60–79ms（pre0 GPU ~18–29ms + NPU0 完整 + 首次同步），只影响首帧；N 帧平均时摊薄，长视频/长序列可忽略。

## 6. 剩余瓶颈与建议

1. **NPU 重叠时变慢（~22.5–23ms vs idle 17.3ms）**：主要限制。GPU pre/post 与 NPU 同时跑时共享 DDR/带宽（pre 访存大）。可尝试：GPU 频率折中扫描（默认 238MHz 下 GPU pre 偏慢使残余 pre 变大；1593 只是略好，可在 600–1000MHz 找平衡）；减少 pre shader 访存；限制 CPU 侧读 staging 的并发（`sum_rows_padded` 在 NPU 运行期间读 16.6MB padded 映射内存，虽在关键路径外但抢带宽）。其它 agent 的 zerocopy（`x0` 直接驻留 PartCache/避免 host 往返）若与 NPU 频点/带宽协调，可与本异步框架叠加。
2. **copyin/copyout 固定串行 ~1.7–2.7ms/帧**：strided API 已消除 extract/pack（原 ~1.0ms），剩余是 arena↔host 轨迹。根治方向是 NPU 输入/输出 tensor 放可缓存 arena、或 PartCache 长期驻留 x0/out、或完成事件/双 arena 让 finish 拷贝与下一次 launch 并发。
3. **pre 残余（2.5–4.6ms）**：pre(i+1) 必须赶在 NPU i finish 前完成；默认 238MHz 下 pre 约 12–16ms，与 NPU 22.5ms 窗口的余量被 sum+post wait 吃掉后紧张，偶发溢出。加快 pre shader（或 GPU 频率折中）可把残余压到接近 0，稳态逼近 `npu_run + copyin + copyout` ≈ 24–25ms。
4. **host 统计与 printf**：当前每帧 `sum_rows_padded` ×2 + printf 约 0.5–1ms 级在 NPU 窗口内，已隐藏；生产化可移除统计/文件写入（仅基准保留）。
5. **帧0 延迟**：无前帧可重叠，首帧 60–79ms；如需降低首帧延迟可单独优化 pre0/NPU0 启动（init 56ms 也在帧0前）。
6. **合并**：strided `xfg2_submit_ex/finish_ex` 改动小且保持 `xfg2_run/xfg2_submit/xfg2_finish` 兼容，建议并入主干运行时；frameloop 的 `--async` 可作为默认/可选模式。

## 7. 复现路径

- 源码：`tools/npu/src/xnnl_fg4_rt_async.cpp`、`tools/npu/src/fsr412_lite_frameloop_async.cpp`
- 二进制：`tools/npu/out/fsr412_lite_frameloop_async`（设备 `/data/local/tmp/fsr4_npu/fsr412_lite_frameloop_async`）
- 二进制 md5：`43562beea16b6f84734ee8de105539e3`；源码 md5：`xnnl_fg4_rt_async.cpp=81eed7589a5d3668978713bf4460d2e6`，`fsr412_lite_frameloop_async.cpp=40f0de14fa9978c2d87df96cb7e4a5a5`
- 设备输出目录：`fo_v5_def_r1/r2`、`fo_v5_1593_r1/r2`、`fo_v4_def`、`fo_v4_1593`、`fo_chk_async`、`fo_chk_base`
