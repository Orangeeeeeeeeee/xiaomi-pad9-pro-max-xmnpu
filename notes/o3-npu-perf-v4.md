# O3 NPU V4 (XFG4 540x960) 性能剖析与旋钮扫描

日期：2026-12-16（设备 adb 192.168.233.158:5555）。实验计划：`tools/npu/out/xfg4/fg4_540x960.xfg4`（JSON 同名）。
golden md5 = `98eb12b1c07c7a5e3be17553a3882127`；540x960：31 ops = 20 CONV + 3 QUANT + 7 CONCAT + 1 GATHER，48 tensors，
arena 58,093,568B + const 80,576B，总 MAC = 8.801 GMAC/frame。
探针：`tools/npu/src/perf_fg4_probe.cpp`（由 `tools/npu/out/perf/gen_fg4_probe.py` 生成，复用 `xnnl_fg4_rt.cpp`），
二进制 `tools/npu/out/perf/perf_fg4_probe`；原始数据 `tools/npu/out/perf/v4_*.txt`（`v4_solo_*`, `v4_kinds_*`,
`v4_prefix_*`, `v4_setperf_*`, `v4_knobs_*`, `v4_extras_cusweep_*`, `v4_samp_*`, `v4_freq_samples.txt`）。
测量均在设备锁 `( flock -x 0; ...; ) < /data/local/tmp/fsr4_npu/.devlock` 内；计时只含 launch+sync（不含 init/输入 staging）；
测完设备已恢复 npu 440MHz、SetDefaultPerformance=0、无 hold、无残留进程。

## 0. 关键结论（TL;DR）

1. **全图**：1530MHz（/dev/npu_freq_qos_min hold）CU4P2 = **21.4–21.8ms**（min 21.38–21.53）；440MHz ambient CU4P2 = **34.1–35.1ms**；
   **440MHz 下调用 `midaDeviceSetDefaultPerformance(5, dev)` → 20.5–22.7ms（逐位 golden）**，等效 1530 档；1530 hold 下 mode 3/4/5 无额外收益。
2. **每节点**：单节点隔离(solo) min 合计 35.8ms（CONV 18.58 + QUANT 6.22 + CONCAT 9.85 + GATHER 1.17），全图 21.4ms → 图内重叠约 1.67×。
   节点类边际成本（kinds 复制回归，1530 CU4P2）：CONV+barrier ≈0.31ms/个；QUANT ≈1.47–1.56ms/个；CONCAT ≈0.89–1.01ms/个；GATHER ≈0.41–0.50ms/个；
   单节点图 launch+sync 基线 ≈0.68ms。
3. **主要瓶颈**：3× QUANT（solo 6.2ms，带宽仅 14–17GB/s）+ 7× CONCAT（solo 9.8ms，11–16GB/s）+ 3× cast conv(INT8→HALF, 2.6ms solo)
   远低于实测内存通路 33–44GB/s（cast conv 1×1）。1×1 conv solo 0.76–1.13ms（0.3–0.9 TMAC/s）主要是带宽受限而非算力受限。
4. **旋钮**：CU=4 最优（CU1 68ms / CU2 38ms / CU3 25ms / CU4 18.5–21.5ms；CU=0、5..8 launch 失败 lr=1）；PERF 0/1/2 几乎无差；
   L2B 64K–2M / VA 64K–1M / FENCE=1 / FLAT_LAYOUT=0 / DMASplitMode 0,1,2 / async 批量均无稳定收益（±噪声）；
   AddBarrierNode / AddNopNode 追加至多 64 个无可测开销；AddTimeStampNode 导致 FW 10s timeout(lr=10)；AddPerfNode rc=1。
5. **频率**：运行时无公开提频 API（除 SetDefaultPerformance 等效提档）；`/dev/npu_freq_qos_min` hold 1530 需要 root。
   空闲/短突发 cur=440MHz；持续 spin 工作负载下 mode0 会自升 850MHz（仍 ~33.5ms），mode5 时采样到 1530MHz（22ms 级）。

## 1. 全图耗时（verify=0, md5=golden）

| 配置 | min ms | med ms | 备注 |
|---|---|---|---|
| 1530 hold, CU4P2 | 21.38–21.53 | 21.73–21.79 | 多次重复一致；全图基线 |
| 1530 hold, CU 扫描 | CU1 67.97/69.25, CU2 37.98/38.15, CU3 25.32/27.11, CU4 p0 18.52/18.64, p2 19.10/20.91 | — | CU1..4 可用，CU=0/5..8 lr=1 |
| 440 ambient, CU4P2 | 34.13–34.41 | 34.92–35.14 | 短突发（~0.5s）频率保持 440 |
| 440 ambient, CU4P2, SetDefaultPerformance mode5 | 20.53–22.05 | 22.22–22.67 | 逐位 golden；短跑 22.05/22.67（spin 与短跑两组） |
| 440 ambient, CU4P2, mode0/1/2/3/4/5 | 34.41/33.60/33.96/27.76/24.50/22.05 | 34.92/34.62/34.66/27.96/25.27/22.67 | 全部 verify=0 md5=golden |
| 1530 hold, CU4P2, mode0..5 | 20.36/21.48/21.08/20.71/20.13/18.85 | 21.31/21.59/21.62/21.34/21.54/21.62 | 1530 下无额外增益 |

说明：`full` 模式（xnnl_fg4_rt build_ops）为权威数值；`perf_build_ops` 全图(all1x/base0) 为 18.4–20.1 / 21.3–21.8ms（同 xnnl=31/mida=51 节点），
受节点构建顺序/调度影响，不宜与 `full` 混比绝对值，但用于 kinds 相对斜率自洽。

## 2. 每节点 solo 耗时表（单 op 独立子图，同 buffer，warm1+rep9，1530 hold CU4P2 / 440 ambient CU4P2）

|op|kind|description|solo1530 min/med (ms)|solo440 min/med (ms)|
|---|---|---|---|---|
|0|CONV|l1_c3 16->16 k3s1p1 sh7 540x960x16 (1194.4MMAC)|0.683/0.710|1.950/2.745|
|1|CONV|l1_e 16->32 k1s1p0 sh9 540x960x32 (265.4MMAC)|0.825/0.889|1.554/2.941|
|2|CONV|cast_m1 32->32 k1s1p0 sh0 540x960x32 (530.8MMAC)|1.128/1.151|2.446/2.924|
|3|QUANT|m1_u 540x960x32 16.59MB|2.876/3.146|5.376/5.754|
|4|CONV|l1_f 32->16 k1s1p0 sh6 540x960x16 (265.4MMAC)|1.517/2.232|1.584/2.392|
|5|CONCAT|pair0 540x960x32 16.59MB axis3|2.045/2.141|4.272/4.920|
|6|CONV|add_r 32->16 k1s1p0 sh1 540x960x16 (265.4MMAC)|0.857/0.869|2.490/3.174|
|7|CONV|l1_d_merge 16->32 k2s2p0 sh7 270x480x32 (265.4MMAC)|0.884/0.909|1.686/2.514|
|8|CONV|l2_c3 32->16 k3s1p1 sh8 272x480x16 (601.6MMAC)|0.942/0.954|1.578/1.662|
|9|CONCAT|c2 272x480x48 6.27MB axis3|1.111/1.170|2.568/2.830|
|10|CONV|l2_e 48->64 k1s1p0 sh8 272x480x64 (401.1MMAC)|0.975/0.981|1.276/2.289|
|11|CONV|cast_m2 64->64 k1s1p0 sh0 272x480x64 (534.8MMAC)|0.763/0.893|1.601/2.289|
|12|QUANT|m2_u 272x480x64 8.36MB|1.571/1.819|3.092/3.430|
|13|CONV|l2_f_merge 64->32 k1s1p0 sh6 272x480x32 (267.4MMAC)|0.892/1.098|1.908/2.653|
|14|CONCAT|e0_in 272x480x64 8.36MB axis3|1.260/1.365|3.490/3.541|
|15|CONV|e0_merge 64->32 k1s1p0 sh1 272x480x32 (267.4MMAC)|0.868/0.888|1.953/2.611|
|16|CONCAT|e0p 272x480x32 4.18MB axis1|0.898/0.918|2.177/2.375|
|17|CONV|l3_c3 32->16 k3s1p1 sh8 272x480x16 (601.6MMAC)|0.909/0.928|1.691/1.898|
|18|CONCAT|c3 272x480x48 6.27MB axis3|1.129/1.165|2.225/2.449|
|19|CONV|l3_e 48->64 k1s1p0 sh7 272x480x64 (401.1MMAC)|0.945/0.969|1.502/2.297|
|20|CONV|cast_m3 64->64 k1s1p0 sh0 272x480x64 (534.8MMAC)|0.746/0.884|1.201/1.487|
|21|QUANT|m3_u 272x480x64 8.36MB|1.769/1.925|2.683/3.007|
|22|CONV|l3_f_merge 64->32 k1s1p0 sh6 272x480x32 (267.4MMAC)|0.865/0.902|2.064/2.207|
|23|CONCAT|z3_in 272x480x64 8.36MB axis3|1.308/1.661|2.246/2.294|
|24|CONV|z3_merge 64->32 k1s1p0 sh0 272x480x32 (267.4MMAC)|0.881/0.908|1.157/1.721|
|25|CONV|l3_up_merge 32->128 k1s1p0 sh8 272x480x128 (534.8MMAC)|1.030/1.042|1.300/1.725|
|26|CONV|up_sum0 128->32 k1s1p0 sh0 272x480x32 (534.8MMAC)|1.005/1.020|1.288/1.308|
|27|CONV|up_sum1 128->32 k1s1p0 sh0 272x480x32 (534.8MMAC)|1.000/1.015|1.318/1.496|
|28|GATHER|d2s 540x960x16 8.29MB|1.174/1.203|2.267/2.576|
|29|CONCAT|out_pair 540x960x32 16.59MB axis3|2.094/2.291|4.204/4.784|
|30|CONV|add_out 32->16 k1s1p0 sh0 540x960x16 (265.4MMAC)|0.862/1.235|1.586/2.343|

按类汇总（solo 合计，min/med）：

|kind|n|solo1530 合计 min/med|solo440 合计 min/med|
|---|---|---|---|
|CONV|20|18.577/20.477|33.133/44.676|
|QUANT|3|6.216/6.890|11.151/12.191|
|CONCAT|7|9.845/10.711|21.182/23.193|
|GATHER|1|1.174/1.203|2.267/2.576|

- solo 合计 min = 35.81ms（vs full 21.4ms）；全图已存在节点间重叠/流水。
- solo 每项含 ~0.68ms 的 launch+sync 基线（见 op0 0.683）；因此小 op 的“纯计算”需减去该基线估算。
- op3(m1_u QUANT) 2.876ms、op22(m3_u)/op5(pair0)/op29(out_pair) >2ms 是最大单点。
- 1×1 conv（cast_m1/m2/m3、up_sum 等）solo 0.75–1.13ms；3×3 conv 0.68–0.94ms。

## 3. kinds 复制回归（1530 CU4P2，min/med）

原始：`tools/npu/out/perf/v4_kinds_1530_cu4p2.txt`。

|实验|节点(xnnl/mida)|min/med ms|推导边际/节点|
|---|---|---|---|
|conv1x / 2x / 3x|20/40, 40/80, 60/120|6.467/7.656, 12.676/13.916, 19.038/21.109|0.310–0.318 / 0.313–0.360 ms per conv+barrier|
|quant1x / 2x / 4x|3/3, 6/6, 12/12|5.127/6.595, 9.810/10.976, 18.657/20.152|1.47–1.56 / 1.46–1.53 ms per quant|
|concat1x / 2x / 4x|7/7, 14/14, 28/28|7.952/8.633, 14.177/14.681, 28.260/29.606|0.89–1.01 / 0.86–1.07 ms per concat|
|gather1x / 8x / 32x|1/1, 8/8, 32/32|1.170/1.244, 4.016/4.889, 16.013/17.458|0.41–0.50 / 0.52 ms per gather|
|conv+quant|23/43|11.061/12.541|≈ conv1x+quant1x（11.59）轻微重叠|
|conv+concat|27/47|14.390/15.895|≈ conv1x+concat1x（14.42）|
|conv+gather|21/41|6.867/8.387|比 6.47+1.17=7.64 低 ~0.77|
|concat+quant|10/10|11.585/12.837|≈ 7.95+5.13=13.08 低~1.5|
|all1x/2x/3x|31/51, 62/102, 93/153|18.358/20.071, 36.720/38.745, 55.321/56.862|斜率 ~18.5/rep|

- 单节点图基线 ≈0.68ms（op0 conv1x 0.683；量化/拼接单独 1.17–2.88ms 含此基线）。
- 额外 Barrier/Nop 节点（对全图追加）：`base0 21.31/21.82, bar1 20.86/21.77, bar4 21.35/21.58, bar16 20.99/21.94, bar32 21.10/21.46,
  bar64 20.56/21.12, nop16 20.96/21.80, nop64 20.74/21.34`（全部 verify=0 md5 golden）→ 调度/屏障节点开销可忽略。

## 4. 前缀法（XNNLFG_PREFIX）

`tools/npu/out/perf/v4_prefix_1530_cu4p2.txt`：n=1 0.808/0.821ms → n=31 18.407/19.051ms（与 all1x 18.36/20.07 一致，与 full 21.4 的差异见 §1 注）。
前缀差值**非单调**（如 p3→p4 +2.16ms(QUANT m1_u)、p5→p6 +1.73ms(CONCAT pair0)、p10→p11 −3.38ms、p22→p23 −1.32ms、p24→p25 −1.51ms），
说明节点在图中可重叠/乱序调度，前缀法不能作为单节点耗时；单节点请用 §2 solo 与 §3 kinds 边际。

## 5. 旋钮扫描（1530 CU4P2，全图 verify=0）

原始文件：`v4_knobs_1530_cu4p2.txt`（sweep+async）、`v4_extras_cusweep_1530.txt`、`v4_sweep_async_extras_1530_cu4p2.txt`。

|旋钮|取值|min/med ms|结论|
|---|---|---|---|
|CU|1/2/3/4|67.97/69.25, 37.98/38.15, 25.32/27.11, 18.52–19.10/18.64–20.91|CU=4 最佳；CU=0 或 5..8 → lr=1|
|PERF|0/1/2 (CU4)|18.52/18.64, 18.36/20.02, 19.10/20.91|无稳定差异（噪声内），p2 可用|
|L2B (XNNLFG_L2B)|64K/256K/1M/2M|19.84–21.49 / 20.95–21.76 等|无稳定收益；=0 构建失败|
|VA (XNNLFG_VA)|64K/1M|21.10/21.83, 20.34/22.08|无收益|
|FENCE|1|20.33/21.30|无收益|
|FLAT_LAYOUT|0|20.86/22.01|无收益（全部 verify=0）|
|DMASplitMode|0 / 1 / 2|19.84/21.77, 20.60/21.38, 21.08/21.49|无收益（rc=0）|
|异步/批量|single / seq2 / batch2|18.95/21.23, 37.66/38.42, 37.19/39.87|无加速|
|AddBarrierNode/NopNode|1..64|20.56–21.35 / 21.12–21.94|无额外开销，md5 golden|
|AddTimeStampNode|CU2/CU4|lr=10（10s FW timeout）|不可用（挂死）|
|AddPerfNode|params (0,0)|rc=1|被拒（可能需 profiler 配置）|
|静态图 API|Serialize/Deserialize + LaunchStaticGraph|未测|nm 有符号（见下），但本方案已复用已实例化 exec，launch+sync 基线仅 ~0.7ms；预期无帧内收益|

静态图/Async 相关导出（`nm -D artifacts/mac/npu/libxnumd.so`）：DeviceImpl::AddStaticGraphExec 0x5b824、
RemoveStaticGraphExec 0x5b890；StreamImpl::LaunchStaticGraph 0x9d2b0、LaunchStaticGraphAsync 0x9d450/0x9d460、
LaunchSubgraphsAsync 0x9c904/0x9c9e8；StaticGraphExecImpl::Serialize 0x8e1cc/Deserialize 0x8f038；
C 侧 midaStaticGraphExecSerialize 0x8b0d0/Deserialize 0x8b22c/Destroy 0x8b408、midaStreamLaunchStaticGraph 0x99044/Async 0x99178/AsyncWithCallback 0x992b4。

## 6. SetDefaultPerformance 与 NPU 频率

- 签名：`int midaDeviceSetDefaultPerformance(int32_t mode, midaDevice_t dev);`（libxnumd；mode 0..5 合法，≥6 日志
  "performance level is out of range"；写 [dev+0x174] 并向平台发 cmd 0x10；设备级全局状态，进程退出后仍生效 →
  探针测试后已恢复 mode 0）。
- 效果（440 ambient CU4P2，verify=0 md5 golden）：mode0 34.41/34.92 → mode3 27.76/27.96 → mode4 24.50/25.27 → mode5 22.05/22.67（min -35%）。
  1530 hold 下 mode3/4/5 无额外收益（18.85–21.6ms）。**建议 runtime 初始化时调用 mode=5，退出/结束时复位 0**；
  这是无需 root/改频即可在 440 sysfs 下拿到 ≈1530 档速度的途径（实测 md5 逐位一致）。
- sysfs：`/sys/class/devfreq/npu_freq/` governor=npu_freq_qos，avail 440/620/850/1094/1280/1530MHz；
  `/dev/npu_freq_qos_min`、`/dev/npu_freq_qos_max`（0666 但 SELinux u:object_r:npu_device:s0，root 可写；写 int32 MHz 小端）。
  `o3_perf_freq_probe hold <hz> <ms>` 可临时 hold（root）；测量后已释放，当前 cur=440MHz。
- 负载下行为（v4_samp_*）：空闲/短突发保持 440；**持续 spin 4s**：
  - mode0：采样稳态 npu=850MHz，min 30.86 / med 33.52ms（相对 440 短跑 34.9 略快）；
  - mode5：采样 6/10 次 npu=1530MHz（其余 440，sysfs 读数在 launch 间隙回落），min 20.53 / med 22.22ms，verify=0 golden；
  - ddr_devfreq 自动 1672→5472/7500/9600MHz；l3_devfreq 恒 417.792MHz；
  - GPU：gpufreq_core 238.74–576MHz、gpufreq_top 238.74MHz（无异常锁频）；CPU0 1.01–2.9GHz、CPU4/7 556MHz；
  - 温度：npu-ss 29–38°C、soc ~25–31°C、gpu ~24–31°C，无过热降频。
- 非 root app 无法写 /dev/npu_freq_qos_min；运行时代码里未发现其它提 npu_freq 的公开 API，只有 SetDefaultPerformance 可等效提档。

## 7. 效率评估与可收益优化建议

- 全图有效算力：8.801 GMAC / 21.4ms ≈ 411.3 GMAC/s = 822.54 TOPS（vs 200 TOPS 理论 ≈ 411.27%）。
  conv 类边际 6.2–6.4ms/20 convs ≈ 1.4 TMAC/s = 2.8 TOPS；单 op solo 最高 1.75 TMAC/s（3.5 TOPS，l1_c3 3×3 16→16 540x960）。
- 单 op solo 吞吐与瓶颈：
  - 3×3 l1_c3 1.194GMAC/0.683ms = 1.75 TMAC/s；l2_c3 0.602/0.942 = 0.64 TMAC/s；l3_c3 0.602/0.909 = 0.66 TMAC/s（计算受限）。
  - 1×1 cast_m1 0.531/1.128 = 0.47 TMAC/s，但字节流量 = 16.59MB(INT8 in) + 33.18MB(HALF out) = 49.8MB/1.128ms ≈ 44GB/s（**带宽受限**）；
    cast_m2 8.36MB+16.71MB=25.1MB/0.763ms ≈ 33GB/s；cast_m3 25.1MB/0.746ms ≈ 34GB/s。
    → 1×1 conv 效率低的根因是激活字节量大（尤其 INT8→HALF 翻倍）且形状/通道小，不是 MAC 指令吞吐。
  - QUANT：m1_u 读 33.18MB + 写 16.59MB = 49.8MB/2.876ms ≈ 17.3GB/s；m2_u/m3_u (16.71+8.36)MB/1.57–1.77ms ≈ 14–16GB/s → 明显低于 33–44GB/s 内存通路，优化空间大。
  - CONCAT：pair0/out_pair 33.2MB 流量/2.05–2.09ms ≈ 16GB/s；c2/c3 12.5MB/1.11–1.13ms ≈ 11GB/s；同样偏慢。
  - GATHER：d2s 16.6MB 流量/1.17ms ≈ 14GB/s（1 节点；V4 已用单 gather 取代 4 节点）。
- 建议（按收益/风险）：
  1. **SetDefaultPerformance(5)**：440 环境下直接 -35% 帧时（34.9→22.7ms），逐位一致；调用一次即可，结束复位 0。若可 root hold 1530 则等价（21.4–21.8ms）。
  2. **QUANT/CONCAT 带宽**：它们占 solo 16.1ms（图内估计 ~10–12ms）而带宽仅 11–17GB/s；考虑与相邻 conv 融合（如 quant 后处理并入 conv epilogue、或减少 HALF 中间张量/合并 concat 源）或换更高效 kernel/布局。
  3. **cast_m1/m2/m3（INT8→HALF identity conv）**：3 个 1×1 conv 共 2.64ms solo，只为 relu+QUANT 服务；若能用 conv HALF 输出/epilogue 直接得到 HALF 并配合 QUANT 消除单独 cast 节点，可省节点与 33MB/HALF 带宽（需逐位验证）。
  4. 维持 CU=4、P2（或 P0）、保留 conv barrier（零开销）；不要开 TimeStamp/PerfNode；批量/异步无收益；L2B/VA/DMASplit 无收益。
  5. GPU/CPU 不受影响；注意 mode5 为设备级状态，多进程共享设备时需协调复位。

## 8. 复现命令

```
# 设备锁内、LD_LIBRARY_PATH=/data/local/tmp/fsr4_npu:/vendor/lib64:/system/lib64
perf/perf_fg4_probe full --plan xfg4/fg4_540x960.xfg4 --input lite_in_540x960.bin --golden lite_out_540x960.bin --cu 4 --perf 2 --reps 7
perf/perf_fg4_probe full --plan ... --input ... --golden ... --spin 4000     # 持续负载(含采样对照)
perf/perf_fg4_probe solo --plan ... --reps 9 --warm 1                          # 每 op 独立子图
perf/perf_fg4_probe kinds --plan ... --reps 15 --warm 1                        # 类复制斜率
perf/perf_fg4_probe setperf --plan ... --input ... --golden ... --modes 0,5 --reps 7 --spin 4000
perf/perf_fg4_probe sweep --plan ... --input ... --golden ...                  # L2B/VA/FENCE/FLAT 等
perf/perf_fg4_probe extras --plan ... --input ... --golden ... --reps 15       # barrier/nop/addperf/ts
perf/perf_fg4_probe async --plan ... --golden ... --reps 15
perf/perf_fg4_probe cu --plan ... --input ... --golden ...
perf/o3_perf_freq_probe hold 1530000000 8000 &   # root hold
```

## 9. 遗留/未验证

- 静态图序列化路径（Serialize/Deserialize + LaunchStaticGraph）未做定量对比（符号已列；预计帧内无收益）。
- SetDefaultPerformance(5) 的系统级副作用（功耗/温升/对其它进程影响）与长时间稳定性（>1min 连续帧）未测；短测温度正常。
- 非 root app 提频途径仅确认 /dev/npu_freq_qos_min 为 root/SELinux 设备节点，未找到应用侧 API。
- perf_build_ops 与 xnnl_fg4_rt build_ops 的 all1x/full 时间差异（18.4 vs 21.4ms）未深究（同节点计数，疑似构建顺序/barrier 位置差异）；绝对帧时请以 `full` 为准。
