> **更正（2026-12-17 00:38）：** `NPU_OUT_BASE=16684928` 为错误偏移（K1 读取基址应为 **16687104**，差 2176B=136px）；本文中的旧 golden `e3a34a50…` 与 `1a10067d…` 分别是错位输出，新 golden 为 `ed6a2ac6…` 与 `81cca8ab…`。详见 `notes/o3-npu-k1-offset-fix.md`。

# 玄戒 O3 NPU FSR4.1.2 Lite 端到端性能实测（2026-12-16 优化阶段）

设备：小米平板 9 Pro Max（yingtian），XRing O3，4 核 NPU（libxnnl/libxnumd 路径），Mali-G2-Ultra NX。
环境：adb TCP root（192.168.233.158:5555，uid=0 u:r:ksu:s0）；所有测量在设备锁内执行：
`adb shell '({ flock -x 0; cd /data/local/tmp/fsr4_npu; export LD_LIBRARY_PATH=/data/local/tmp/fsr4_npu:/vendor/lib64:/system/lib64; ...; } 0< /data/local/tmp/fsr4_npu/.devlock)'`
NPU 频点：默认 440MHz（governor npu_freq_qos，min 440 / max 1530）；GPU：gpufreq_top userspace 默认 238.74MHz（可写 set_freq 至 1593.6MHz），gpufreq_core 仅 dynamic（受 top 联动）；CPU governor=xres。

## 1. NPU 全图（xnnl_fg4_rt，默认 CU4/P5 + midaDeviceSetDefaultPerformance(5)）

| 计划 | 形状 | 环境 | run ms（3 次） | 输出 md5 |
|---|---|---|---|---|
| V4 fg4_540x960.xfg4 | 540x960 | 440MHz，默认 | 22.0 / 22.2 / 22.4 | 98eb12b1…（golden） |
| V5 fg5_540x960.xfg4 | 540x960 | 440MHz，默认 | 20.4 / 20.7 / 21.7 | 98eb12b1…（golden） |
| V4 fg4_270x480.xfg4 | 270x480 | 440MHz，默认 | 7.7 / 8.3 / 8.5 | 72fa9d99…（golden） |
| V5 fg5_270x480.xfg4 | 270x480 | 440MHz，默认 | 7.5 / 7.5 / 7.6 | 72fa9d99…（golden） |
| V5 fg5_8x12/16x16/64x40 | 小图 | 440MHz，默认 | 1.3 / 1.3 / 2.0 | e81e7c8f / a4f89a92 / 32b258bd（golden） |

- V5 五形状在设备上全部逐位 golden（xnnl_fg4_rt 26b18a35；xfg5/ 目录）。
- V5 在 540x960 仅比 V4 快 ~0.5–2ms：融合拷贝通道把 l2_c3/l3_c3 3x3 conv 从 32→16 扩到 32→48（3× MACs），抵消了省掉 2 个 concat 的收益；270x480 收益 ~0.7–0.9ms。
- V4 单节点/分类剖析见 notes/o3-npu-perf-v4.md：solo 合计 35.81ms（CONV 18.58 / QUANT 6.22 / CONCAT 9.85 / GATHER 1.17），整图 21.4ms（节点重叠 1.67×）；最大单项 op3 m1_u QUANT 2.88–3.15ms、op22 m3_u QUANT 1.77–1.93ms、op5 pair0 CONCAT 2.05–2.14ms、op29 out_pair CONCAT 2.09–2.29ms、cast_m1 1.13ms。
- 带宽口径：cast 44GB/s、conv/cast 33–44GB/s、QUANT 14–17GB/s、CONCAT 11–16GB/s、GATHER ~14GB/s；整图 640.3MB/21ms ≈ 30GB/s。
- 有效算力换算（web-intel 更正）：模型 8.801 GMAC/帧 = 17.602 GOP（乘加算 2 ops）；V4 21.4ms → 0.411 TMAC/s = **0.822 TOPS**（20.6ms 时 0.854 TOPS），约 INT8 稠密（≈97T）的 0.85–0.92%、200T（A8W4）口径的 0.41–0.44%。
- 实测峰值：1x1 conv 512x512 IC=OC=256 = 17.18 GMAC/9.924ms = 1.73 TMAC/s = 3.46 TOPS@440MHz；3x3 2.5–2.6 TOPS；与官方 200T（A8W4 口径，INT8 稠密≈97T）差距来自小通道 + 逐节点开销 + DDR 往返 + 驱动 tiler 限制（128KB 预算、4 CU）。

## 2. 端到端 frameloop（frameloop_fg4，10–12 帧 avg）

| 帧配置 | 计划 | GPU top | avg total | pre | npu（run） | post | md5 out |
|---|---|---|---|---|---|---|---|
| V4 | fg4_540x960 | 默认 238.74MHz | 57.2ms（min45.9/max76.5） | 17.6 | 21.7（18.6） | 16.8 | ed6a2ac6… golden |
| V4 | fg4_540x960 | 1593.6MHz | 44.5ms（min40.4/max64.6） | 11.1 | 21.4（18.7） | 11.2 | ed6a2ac6… golden |
| V5 | fg5_540x960 | 默认 238.74MHz | 50.8ms（min40.5/max70.8） | 15.1 | 20.5（17.4） | 14.1 | ed6a2ac6… golden |
| V5 | fg5_540x960 | 1593.6MHz | 43.0ms（min40.1/max59.5） | 11.3 | 19.9（17.4） | 11.1 | ed6a2ac6… golden |

- 输出 golden（每帧一致）：x0sum=-4448552 outsum=-36855141；md5：
  - out.rgba16f = ed6a2ac66fb35b3319f172ad29075ec3
  - x0.bin = be881acc1c39e28916ba52a2f0c49263
  - x0_npu.bin = 397f512ff054dc2e69820ac9bd39042e
- GPU top 频点对 pre/post 影响显著（固定 1593MHz 后 pre/post 各降 ~4–6ms，总时延 -13ms）；GPU 频率是端到端公平对比必须标注的变量。
- NPU 在 frameloop 内 run≈17.4ms（xfg2_run 含 cache_start/copy in/cache_end/launch/sync/cache_start/copy out/cache_end；frameloop 打印 npu=20.5 含额外开销）。
- 剩余 e2e 瓶颈（GPU=1593 下）：GPU work = pre 11.3 + post 11.1 = 22.4ms 与 NPU ~20ms 目前**串行**，总计 43ms。理论重叠上限 ≈ max(22.4, 20+CPU copies) ≈ 25–30ms（异步流水线 pipe-async 在研，task opt-async-pipeline；dmabuf 零拷贝 xnnl-reverse 在研，task opt-zerocopy）。

## 3. 已验证设备语义（供 V6 等近似/精确优化）

来源 notes/o3-npu-epilogue-relu.md（kn-add，真机）：
- conv out dtype=UINT8：`clamp_u8(RNE((acc*xs+xb)*cs))`，RNE ties-to-even，负→0，>255→255；无偏移/wrap。
- conv in dtype=UINT8 + INT8 权重：输入按无符号 u∈[0,255] 直接乘 `acc=Σ w_q*u`；asym zp 不参与累加，只影响 OOB padding 填充值（3x3 时需 fill=zp 才与对称一致；1x1 无影响）。
- conv out dtype=HALF：`f16((acc*xs+xb)*cs)`（float 运算后转 f16，无 clamp）；epilogue activation/EW（RELU/…/ADD/MAX/MIN）全部被 planner 强制忽略（与基线 diff=0）；FLOAT 输出 sync=14 不可用。
- Quantize：`clamp_outdtype(RHA(x/scale)+zp)`，scale 是除数，RHA 远离零舍入；与 conv 的 RNE 不同。

## 4. 近似 ReLU（V6 fast 模式）仿真与语义

用 /tmp/test_u8relu.py（540x960，lite_in_540x960.bin，ref md5 98eb12b1…）：
- 将 producer conv（l1_e、l2_e、l3_e）输出改 UINT8（clamp 0..255，不截 127），下游 conv 以 UINT8 输入（0..255 计入 Σw*u）：
  - 仅 m1 近似：输出 ndiff 4943，max|Δ|=10，mean|Δ|=0.00078；
  - 仅 m2 近似：ndiff 13980，max=7，mean=0.00205；
  - m1+m2 同时近似：ndiff 18923 / 8.3M（0.23%），max=10，mean|Δ|=0.00283（PSNR≈80dB+）；
  - m3 近似（l3_e >127 多，max=205）：ndiff ~830k，max=39，mean=0.32 → 不可接受。
- 结论：V6 fast 只对 m1、m2 用 UINT8 producer（去掉 cast_m1+quant_m1 与 cast_m2+quant_m2 共 4 节点），m3 保留精确 cast+quant。计划由 algebra 生成于 tools/npu/out/xfg6/（待设备验证）。

## 5. 下一步

1. pipe-async：xfg2_submit/xfg2_finish 拆分 + frameloop 重叠 pre/post 与 NPU（期望 43→~25–30ms@GPU1593）。
2. xnnl-reverse：midaMemoryGetFd + Vulkan external memory dmabuf 零拷贝/quantify pre/post 分量。
3. ops-graph：CONCAT/QUANT 低效内核提速（raw TMA concat、Quantize 变体）。
4. algebra：V6 fast 计划（out/xfg6）+ 其它精确压节点探索；lead 设备验证。
5. matmul-add：matmul epilogue/残差 探索；mac-analyst：DroidDeck Lite 口径；web-intel：市面对比更新。

## 6. GPU 占用（用户要求 GPU 留给游戏，尽量不用 GPU）

- 当前 pre/post 走 GPU（0000.spv pre、0009.spv/0013.spv post），frameloop 内 pre/post 各 11–17ms（含拷贝、flush、CPU 回读/提取）；GPU 频点固定 1593MHz 时 pre 11.3 / post 11.1ms。xnnl-reverse 零拷贝阶段已验证 dmabuf import 可行（midaMemoryGetFd=0x8fe8c/0x8fe90；Mali 支持 VK_KHR_external_memory_fd + dma_buf；import type 14；GPU↔CPU 需 CacheStart/End），正在验证 GPU↔NPU arena 直连一致性与纯 shader 时间占比。
- gpu-lite 已按用户要求停止 GPU 全路径探索，改为静态分析 pre/post 是否可移至 CPU（NEON/OpenMP）或 NPU（task=opt-prepost-analysis，notes/o3-prepost-offload-analysis.md）。
- 目标：尽量减少 FSR 对 GPU 的占用（当前 ~22ms/帧@1593 不可接受，游戏需 GPU）；优先零拷贝/CPU/NPU 替代，NPU 图本身继续优化（V6/新算子）。

## 7. V6 fast / slim / fold_up 与设备 UINT8 舍入（2026-12-17 00:00–00:06）

- 编译器：`tools/npu/xnnlc_fg6.py`（XFG4 格式，运行时沿用 `xnnl_fg4_rt.cpp`）。
  - `--fast m1,m2`（默认）：m1/m2 的 producer conv 直接输出 UINT8（不截 127），省去 cast_m1/quant_m1/cast_m2/quant_m2 共 4 节点；m3 保留精确 cast+quant。
  - `--slim-c`：l2_c3/l3_c3 OC 48→32（合并 copy 通道），l2_e/l3_e IC 48→32，MAC -13.1%。
  - 计划：`out/xfg6slim/`（fast slim，540 为 24 ops/18 conv/8.671 GMAC）、`out/xfg5slim/`（exact slim，540 为 28 ops/20 conv/9.737 GMAC）。
- **设备 UINT8 conv 舍入规则**（2 个 1×1 输出 conv 跨 4 seeds×4.18M 元素验证）：`clamp_u8(RNE(acc/2^sh))`，但 **q≥128 且 rem∈{half-1,half,half+1} 时按 tie-to-even 取偶**（疑似 UINT8 SDP 在 ≥2^7 处 ±1 LSB 分辨率丢失）。已写入 `tools/npu/fullgraph_model.py` dtype=5 分支；5 形状 sim md5 与设备完全一致。
- 设备实测（`/data/local/tmp/fsr4_npu/xnnl_fg4_rt_v6`，NPU 440MHz，CU4/PERF5/SetDefaultPerformance(5)）：
  | plan | 8x12 | 16x16 | 64x40 | 270x480 | 540x960 |
  |---|---|---|---|---|---|
  | exact slim | e81e7c8f 1.4ms | a4f89a92 1.0ms | 32b258bd 2.0ms | 72fa9d99 7.4ms | 98eb12b1 19.3–20.6ms |
  | fast slim | c9436666 1.4ms | 30341f79 1.0ms | 25735023 1.4ms | 7f991c7b 6.9ms | bded2b31 15.0–15.5ms |
  - 全 5 形状输出与模拟/预期 md5 逐字节一致（exact 为 golden；fast md5 见上）。
- 精度（vs exact golden；540 测试输入 amp24，270 amp48）：
  - 540 fast-nofold ndiff 18923/8.3M，max 10，PSNR 71.9dB；270 fast-nofold ndiff 876256/2.07M，max 52，PSNR 45.8dB（amp48 极端输入）。
  - **真实 frameloop x0 帧**（从设备 fo_as_slim5/x0.bin 提取，范围 [-37,42]）：fast-nofold 与 exact **逐位相同**（0/8.29M）；即真实画面下 fast 为无损；fast+fold 为 ±1 系统误差 ndiff 2.09M、max 1、PSNR 54.1dB。
- `--fold-up` 实验（把 l3_up_merge + up_sum0/1 折成直接 conv：flat 3→1、row_gather 3→2；MAC -1.33G、arena 45.8→37.6MB）：540 run=14.4–15.2ms（对比不 fold 15.0–15.5，无显著收益），且引入 ±1 误差 → 不默认启用（代码保留可选）。
- 频点：`/sys/class/devfreq/npu_freq` 1530MHz 下 V6 slim 540 exact 18.2–20.1ms / fast 14.0–15.3ms，与 440MHz+DEFPERF5 基本相同 → mode5 自身已拉满调度，不必升 NPU 频点；测后已恢复 governor npu_freq_qos / 440MHz、GPU 238.74MHz。

## 8. 端到端异步流水线 + V6 slim（12 帧，默认 GPU 238.74MHz / NPU 440MHz）

| plan | wall(12f) | avg total | 稳态 (wall-frame0)/11 | fps(墙钟/12) | golden/输出 md5 |
|---|---|---|---|---|---|
| xfg5slim exact | 369.0ms | 30.7ms | **27.0ms**（37.0fps） | 32.5 | e3a34a50 / be881acc / 397f512f ✓ |
| xfg6slim fast | 295.9ms | 24.7ms | **21.3ms**（46.9fps） | 40.6 | fast 近似，x0.NPU 输出与 exact 逐位相同（真实帧）、复测 md5 不变 |
| xfg6slim fast + GPU1593/NPU1530 | 314.2ms | 26.2ms | 23.5ms（42.5fps） | 38.2 | 无收益（npu_run 16.5ms） |
| xfg5slim exact + GPU1593/NPU1530 | 336.7ms | 28.1ms | 25.0ms（40.0fps） | 35.6 | golden ✓ |

- 组件（fast）：pre=4.7 / npu=6.6 / post=7.7（SUMMARY avg）；ASYNC：copyin 1.0、launch 0.1、npu_sync 4.5、copyout 0.9、npu_run=17.4ms（与 GPU pre/post 重叠时）。
- 对比基线：同步 `frameloop_fg4` V5 默认 GPU 50.8ms → 异步 V5 26.8–27ms → 异步 V6 slim fast 21.3ms（稳态 ~2.4× 加速）。
- 对比 DroidDeck（SM8975 HTP QNN demo NPU 1.3–1.6ms；同机游戏内 Lite 5.0+4.9ms/5.9ms）/AMD 原图口径：O3 fast 8.671 GMAC / 15ms ≈ 0.58 TMAC/s ≈ 1.16 TOPS（有效），e2e 21.3ms；仍受 4 个 concat 复制、cast_m3+quant、18 conv 小通道与 4 CU/128KB tiler 限制。

## 9. V7 slim 复核（2026-12-17 00:45–01:00，K1 偏移修复后）

> 命名说明：V7 exact/fast = 用当前 `xnnlc_fg6.py` 重新编译的 slim-c 计划（即 `plans_slim/exact`、`plans_slim/fast`，md5 分别 `a4bab950…`、`b1e3b6fa…` 于 540×960；`out/xfg7e`、`/tmp/xfg7f` 与 SDK 内文件逐字节一致）。V7 = V6 slim 的新鲜复编译 + 完整真机复核；不是新的算法版本。

### 9.1 单图真机复核（`xnnl_fg4_rt_v6`，NPU 440MHz，CU4/PERF5/DEFPERF5）

| 计划 | 8×12 | 16×16 | 64×40 | 270×480 | 540×960 |
|---|---|---|---|---|---|
| exact slim（golden） | e81e7c8f 1.0ms | a4f89a92 0.9ms | 32b258bd 1.4ms | 72fa9d99 6.3ms | **98eb12b1 19.5ms** |
| fast slim | c9436666 1.0ms | 30341f79 0.9ms | 25735023 1.2ms | 7f991c7b 5.0ms | **bded2b31 14.5ms** |

- 5 形状真机输出与模拟/预期 md5 全部一致；540 重复 3 次 fast 14.0–15.0ms（平均 14.6ms）。
- 同步对照（同一二进制、无 async）：V7e 540 20.2/19.8/18.9ms、V7f 14.7/15.1/14.0ms。

### 9.2 NPU 1530MHz 锁频复核（`/dev/npu_freq_qos_min`，必须保持打开 fd，关闭即回 440）

- 正确姿势：`exec 9>/dev/npu_freq_qos_min; printf '\x80\xf2\x31\x5b' >&9`（4 字节 LE = 1530000000），在 fd 9 保持期间 `cur_freq=1530000000`；`exec 9>&-` 后约 0.5s 回 440MHz。**注意**：`printf ... > /dev/npu_freq_qos_min` 会在写后立即 close，请求被移除，等于没写；ASCII 写按 base-16 解析（`"1530000000"` 非法）。
- 单图 @1530：V7f 13.5/13.7/13.9ms（比 440 的 14.0–15.0ms 略快 ~4%）；V7e 19.1/19.2/19.5ms（无差）。
- 异步 12 帧 @1530（V7f）：稳态 (wall−f0)/11 = 25.6 / 21.3 / 26.5ms（3 次），npu_run 仍 17.2–17.8ms（与 GPU pre/post 共享 DDR），与 440 的 22.1–25.4ms 无显著差异 → **保持默认 440MHz**，不锁频。测后已恢复 npu=440MHz、gpufreq_top=238740000。

### 9.3 异步流水线 V7 复核（12 帧，GPU 238.74MHz + NPU 440MHz）

- V7f 重复 3 次（正确路径 `xfg7f/fg6_540x960.xfg4`）：稳态 24.67 / 25.36 / 22.05ms（输出 md5 均 `ed6a2ac6…`）；V7e：稳态 26.6–27.9ms（均 golden）。早先单次 21.3ms 属低抖动样本；重复下稳态中位 ~24ms（系统抖动 ±3ms）。
- V7f 与 V7e 在**真实 frameloop 帧**上输出逐位一致（`ed6a2ac6…`）；V7f 仅在合成 test 输入（amp24）上相对 golden `98eb12b1…` 有 18,923/8.29M 点小差异（max 10，PSNR 71.9dB）。
- OpenMP sums / JSON 读取 / CPU copy 均不变；异步流水线关键路径仍是 npu_run 17–18ms + copyin/copyout ~2.5ms（见 §10 零拷贝实验）。

### 9.4 结论

- V7 slim 已全部可用并入库 SDK（`sdk/npu/fsr412_lite/fullgraph/plans_slim/{exact,fast}`）；exact 为逐位验证默认，fast 适合真实画面且与 exact 逐位一致，合成压力输入有极小误差（可切换）。
- 默认运行点：GPU top 238.74MHz、NPU 440MHz（`midaDeviceSetDefaultPerformance(5)`+CU4 P5）。1530MHz 锁频对异步 e2e 无收益。
- 下一可行优化：零拷贝（GPU copy/dmabuf 承载 copyin/copyout，去掉 CPU cache op 与串行搬运）——见 `notes/o3-npu-async-zc.md`（进行中）。

### 9.5 异步 frameloop clears 精简（init-only clears，已集成）

- 观察：`record_pre` 每帧清 5 张图（hist/reproj/recur/exposure/outimg）≈83MB 写带宽；但 pre/post 每帧都会先写后读这些暂存图。
- 验证：跳过第 1 帧之后的 clears，在 3 种输入（重复 golden 帧、`frames/f00001.rgba16f`、随机合成帧）上 8–12 帧输出 md5 **逐位一致**（`ed6a2ac6…`、`77f1c30a…`、`efdbfa59…`）。
- 集成：第 0 帧仍清一次；`XNNLFG_FORCE_CLEAR=1` 可恢复逐帧清除。新二进制 `tools/npu/out/fsr412_lite_frameloop_async`（md5 `d9cee885701d76fa4656396c186c9c07`）已同步 SDK。
- 真机 12 帧 fast 3 次：avg 30.2 / 26.9 / 27.5ms（wall 362.4/323.1/330.0），pre 9.8/6.8/6.5、npu 3.8/4.0/4.6、post 10.2/9.2/9.0；输出 md5 全部 `ed6a2ac6…`。单帧 58.2ms。

## 10. 干净基准复核（2026-12-17 01:10，默认 GPU top 238.74MHz / NPU 440MHz，`fsr412_lite_frameloop_async` init-only clears + `xnnl_fg4_rt_v6` CU4/P5/DEFPERF5）

- 单图 runtime（`lite_in_540x960.bin` 合成输入，3 次）：exact `run=18.9/18.9/20.0ms`（md5 `98eb12b1…`），fast `run=14.7/14.3/14.7ms`（md5 `bded2b31…`）；init≈45–59ms（alloc 10–16 / re 4–5 / sub 0.7）；fast bufs=45.8MB（18 conv/24 ops），exact bufs=62.4MB（20 conv/28 ops）。
- 异步 frameloop 13 帧（取 frame 1..12 稳态；输入 `frames/f00000.rgba16f`，golden `ed6a2ac6…` 全部命中）：

| 计划 | run | steady avg | median | min–max | wall(13 帧) | SUMMARY 组件 pre/npu/post |
|---|---|---|---|---|---|---|
| fast V7f | 1 | 22.3ms | 23.1ms | 12.6–28.6 | 329.5ms | 5.7/4.6/9.0 |
| fast V7f | 2 | 24.1ms | 25.5ms | 13.7–29.7 | 351.1ms | 7.9/4.3/9.0 |
| fast V7f | 3 | 26.9ms | 27.2ms | 13.5–34.4 | 391.6ms | 8.6/3.8/10.6 |
| exact V7e | 1 | 28.9ms | 26.1ms | 21.8–51.0 | 408.0ms | 5.5/8.8/10.5 |
| exact V7e | 2 | 26.9ms | 26.9ms | 21.5–33.6 | 387.9ms | 4.9/8.3/10.2 |
| exact V7e | 3 | 25.1ms | 24.8ms | 21.1–30.4 | 364.7ms | 3.0/9.9/9.7 |

- 结论：fast 13 帧稳态平均 22.3–26.9ms（中位 23.1–27.2ms，jitter ±3–5ms）；exact 25.1–28.9ms；单图 NPU 14.5ms(fast)/19.3ms(exact)。与 12 帧数据一致。

## 11. 零拷贝双 arena 异步版（zc-async，2026-12-17 01:33–01:35，独立复核）

- 方案：双 runtime 实例/双 arena（xfg7f x0/out 在 arena 同偏移 in-place，必须交替槽位）+ GPU dmabuf 540 行 copy 在 pre/post pass 内搬运，CPU 不再触碰 x0/out 区域；`ZC_SUMS=1` 打开额外校验和拷贝。
- 交付：`tools/npu/src/xnnl_fg4_rt_async_zc.cpp`（md5 `c613be1d…`）、`tools/npu/src/fsr412_lite_frameloop_async_zc.cpp`（md5 `97389b14…`）、`tools/npu/out/fsr412_lite_frameloop_async_zc`（1,043,368B，md5 `57b4169b8cce5eab8a084ae0e8a9eb09`）；报告 `notes/o3-npu-async-zc.md`；均已同步 SDK。
- 独立复核（13 帧，默认 NPU 440MHz / GPU top 238.74MHz，`frames/f00000.rgba16f`，golden `out=ed6a2ac6…`、`x0=be881acc…`、`x0_npu=397f512f…` 全部命中）：

| 计划 | run | steady（frame1..12 avg / median / min–max） | wall(13 帧) | npu_run |
|---|---|---|---|---|
| fast V7f | 1 | 19.4 / 18.2 / 16.5–26.4 ms | 278.1 ms | 17.1 ms |
| fast V7f | 2 | 21.1 / 20.4 / 19.0–28.8 ms | 294.8 ms | 17.4 ms |
| fast V7f | 3 | 21.3 / 21.9 / 17.0–27.5 ms | 296.7 ms | 17.2 ms |
| exact V7e | 1 | 23.3 / 23.4 / 18.4–26.5 ms | 333.9 ms | 22.2 ms |
| exact V7e | 2 | 23.3 / 22.9 / 19.3–27.6 ms | 331.8 ms | 21.7 ms |
| exact V7e | 3 | 23.6 / 23.6 / 20.1–26.6 ms | 335.9 ms | 21.7 ms |

- 对比旧 async（CPU copyin/out）：fast 稳态中位 23.0ms → 19.3ms（zc 报告，-16%），本复核 19.4–21.3ms；exact 23.3–23.6ms（受 NPU run 21.7ms 限制）。测后频率已恢复 npu=440000000、gpufreq_top=238740000，无残留进程。
