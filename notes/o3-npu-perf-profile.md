# O3 NPU 性能画像（FSR4 Lite 540x960 全图）

日期：2026-12-16 晚
设备：小米 Pad（adb `192.168.233.158:5555`，root），O3 NPU，运行期间 npu 频点全程 **440 MHz**。
计划：`/data/local/tmp/fsr4_npu/xfg2/test_540x960.xfg2`（`tools/npu/out/perf/` 下 `prefix_*.txt` 等全部为真机输出）
探针：`tools/npu/src/o3_perf_probe.cpp`（含 `xnnl_fg2_rt.cpp`），设备端 `/data/local/tmp/fsr4_npu/o3_perf_probe`
补充：`tools/npu/src/o3_perf_concat_gather.cpp`，设备端 `/data/local/tmp/fsr4_npu/o3_perf_concat_gather`（concat/gather 专项，结果在 `tools/npu/out/perf/{concat_m2,gather_g32}.txt`）

## 1. 结论摘要

- **540x960 全图（44 ops → 104 个 mida kernel node，27 CONV + 5 QUANT + 72 GATHER，MAC=7.487 GMAC/frame）**：
  - 默认 **CU=2/PERF=2：93.4 ms/frame**（前缀法 92.4ms；全程 440MHz 稳定，无热节流）。
  - **CU=4/PERF=2：69.8 ms/frame**（比 CU2/P2 快 24%，是本次扫描最优）。CU=6 在全部 PERF 下 `lr=1` 失败（非法 cu_num，1/2/4 合法）。
  - CU1/P0 233ms、CU1/P2 151ms、CU2/P0 140ms、CU4/P0 101ms、CU4/P1 81.7ms（详见 §4）。
- **时间构成（CU4/P2，69.8ms）**：**GATHER 44.5ms（63.7%，72 个节点）** > **CONV 14.1ms（20.2%，27 节点）** > **QUANT 11.2ms（16.0%，5 节点）**。
  - CU2/P2（92.4ms）：GATHER 52.1ms(56.3%) / CONV 21.3ms(23.0%) / QUANT 19.0ms(20.6%)。
  - 瓶颈不是卷积算力而是**搬运/量化节点**：72 个 Gather 节点吃掉 ~2/3 时间，单个 Gather 节点平均 ~0.6–0.9ms；5 个 Quantize 节点（整图 2.1M 元素 HALF→u8 级别）合计 11–19ms。
- **单节点固定开销**：空载/微图单 launch 约 0.6–0.7ms（8KB concat 0.638ms、46KB 0.720ms、K=2 gather 0.693ms），与 440MHz 下调度开销一致；节点数从 104 降到更少（例如把多节点 Gather 换成单节点 rank2 Concat，见 §7）能直接省时间。
- **峰值算力（int8 conv，xnnlConvCreateGraph，CU4/P2，440MHz）**：
  - 1x1 512x512 (IC=OC=256, 17.18 GMAC) 9.924ms → **1.731 TMAC/s = 3.46 TOPS**（本机实测可达 ~3.5 TOPS）。
  - 3x3 256x256 (64→64, 2.42 GMAC) 1.855ms → 1.302 TMAC/s = 2.60 TOPS；3x3 96→96 2.53 TOPS。
  - 注意 `xnnlConvDataReorderSize` 对权重体积 >~100KB 会 `rc=1`（96KB 成功、129.6KB 失败；FSR 权重都远小于此，不受影响）。
  - 200 TOPS 理论值 vs 实测：即便按 1.53GHz 折算到 440MHz 也有 ~57 TOPS，实测 3.46 TOPS ≈ 折算峰值的 6%，1x1/3x3 卷积在该小规模框架下远未打满；FSR 图 7.487GMAC/69.8ms = 0.107 TMAC/s ≈ 0.214 TOPS，只有 200T 名义值的 ~0.1%、实测峰值的 ~6%。
- **DDR**：CPU memcpy 1 线程 17.6 GB/s（读写合计 35.2GB/s），4 线程 31.2GB/s（合计 62.3GB/s）；经 mida 映射 buffer 写 5.57 GB/s、读 4.66 GB/s（32MB）。DDR 频率在 1672–4200MHz 间浮动。
- **温度/频率**：8s 连续 87 次 full launch 全部成功（CU2/P2 92–94ms 稳定），npu 440MHz 全程不变（直方图 87 次全为 440MHz，不升频也不降频），soc-thermal 27–29°C、shell 35°C、无节流；npu 有升到 850MHz 的瞬时观察（短小图/空闲后），但持续负载稳定在 440MHz。

## 2. 540x960 图结构（完整节点表）

完整逐 op 表见 `tools/npu/out/perf/node_table_540x960.txt`（44 行：kind/name/nodes/dims/dtype/mac，含每个 GATHER 的 rows×B 与 K）。统计：

- 节点：**104 = 27 CONV + 5 QUANT + 72 GATHER 节点（12 个 GATHER op 展开：16+2+4+4+4+2+4+4+4+4+8+16=72）**。
- 计算量：**7,486.8 MMAC/frame**（卷积均含 padding 到 544x960 / 272x480 后）。
- 尺寸：H=540 W=960；H1=270 W1=480；Hp1=272 Wp1=480（Hpad=2，N1=130560 像素）；Hp0=544 Wp0=960（N0=522240 像素）。
- 主要卷积 MAC：l1_c3 1203.2M、add_up 1069.5M、cast_m1/cast_m2/cast_m3 各 534.8M、l2_c3/l3_c3 各 300.8M、l1_e/l1_f/add_r/l2_e/l3_e 各 267.4M、add_out 267.4M、其余 33–134M。
- 输入/输出/缓冲 42 bufs，数据合计 ~394.5 MiB（plans 8.44MB）；setup：alloc≈150–160ms + reorder 4.5ms，约 200ms 一次性初始化。

## 3. 方法

- **前缀截断法**：对每个前缀 p=1..44 重建 subgraph（1..p ops，自动展开 Gather 分块节点）、instantiate，warm 1 次，测 iters 次 launch+sync（`midaStreamLaunchSubgraphAsync` + `stream_sync`），`avg_ms` 取 iters 平均。相邻前缀 delta 即该 op 的边际耗时（含其展开的所有节点）；负 delta 是 ±1ms 级测量抖动（保留原值，类别合计因逐项望远镜相消而准确）。
- 输出文件：`tools/npu/out/perf/prefix_540_cu4p2.txt`（iters=5）、`prefix_540_cu2p2.txt`（iters=2，第一轮）、`full_540_cu2p2.txt`（full k=0..4）、`scan_540.txt`（CU×PERF）、`longrun_540_cu2p2.txt`、`ddr.txt`、`convbench_*.txt`。
- 说明：`nodecost` 子命令实测不可用——Gather 节点 create_rc=1（探针节点构造缺陷），Quant 节点首次 launch `sr=10`(5s timeout) 未产出，故单节点开销改由 keep-alive 微图（8KB/46KB concat、K=2/100 gather）与 prefix 单节点 delta 估计。
- 设备排他：运行前 `ps -A` 仅 `traced_probes`，未见其它 NPU 负载进程；跑完设备已释放（无残留进程）。

## 4. CU/PERF 扫描（540x960 full，launch+sync，npu 始终 440MHz）

| CU \ PERF | 0 | 1 | 2 |
|---|---:|---:|---:|
| 1 | 233.5 ms | 181.8 ms | 151.2 ms |
| 2 | 140.6 ms | 111.0 ms | **92.9 ms** |
| 4 | 101.4 ms | 81.7 ms | **70.1 ms**（最优） |
| 6 | lr=1 失败 | lr=1 失败 | lr=1 失败 |

（每格 3 次均值；launch 调用本身仅 0.2–0.5ms，sync 占绝大部分；CU6 三种 perf 均 `lr=1 sr=1` 立即返回。之前 notes 里 CU2/P2=89–90ms 的旧值与本次 92.9ms 一致；**CU4/P2 未被采用过，建议默认 CU=4/PERF=2**。）

## 5. 逐 op 耗时表（前缀法）

`Δ_cu4` 与 `Δ_cu2` 为相邻前缀 avg 差（ms，含该 op 全部节点；噪声 ±1ms 级）。`avg_cu4` 为到该前缀为止的累计。

| idx | kind | name | nodes | cum | MAC(M) | avg_cu4(ms) | Δ_cu4(ms) | Δ_cu2(ms) |
|---:|---|---|---:|---:|---:|---:|---:|---:|
| 0 | CONV | l1_c3 | 1 | 1 | 1203.2 | 1.18 | +1.18 | +1.38 |
| 1 | CONV | l1_e | 1 | 2 | 267.4 | 1.86 | +0.69 | +1.11 |
| 2 | CONV | cast_m1 | 1 | 3 | 534.8 | 3.22 | +1.36 | +2.02 |
| 3 | QUANT | - | 1 | 4 | 0.0 | 7.81 | +4.59 | +9.61 |
| 4 | CONV | l1_f | 1 | 5 | 267.4 | 7.96 | +0.15 | +1.23 |
| 5 | GATHER | - | 16 | 21 | 0.0 | 19.02 | +11.06 | +11.84 |
| 6 | CONV | add_r | 1 | 22 | 267.4 | 20.32 | +1.30 | +0.60 |
| 7 | CONV | l1_d_lo | 1 | 23 | 133.7 | 20.86 | +0.53 | +1.68 |
| 8 | CONV | l1_d_hi | 1 | 24 | 133.7 | 20.69 | -0.16 | -1.26 |
| 9 | CONV | cast_p1 | 1 | 25 | 33.4 | 21.25 | +0.56 | +1.64 |
| 10 | GATHER | - | 2 | 27 | 0.0 | 21.61 | +0.36 | +0.59 |
| 11 | QUANT | - | 1 | 28 | 0.0 | 22.82 | +1.20 | -0.72 |
| 12 | CONV | l2_c3 | 1 | 29 | 300.8 | 22.33 | -0.48 | +1.73 |
| 13 | GATHER | - | 4 | 33 | 0.0 | 24.92 | +2.58 | +3.49 |
| 14 | CONV | l2_e | 1 | 34 | 267.4 | 25.45 | +0.54 | +0.39 |
| 15 | CONV | cast_m2 | 1 | 35 | 534.8 | 26.33 | +0.88 | +0.16 |
| 16 | QUANT | - | 1 | 36 | 0.0 | 28.82 | +2.49 | +3.97 |
| 17 | CONV | l2_f_lo | 1 | 37 | 133.7 | 29.08 | +0.26 | +1.26 |
| 18 | CONV | l2_f_hi | 1 | 38 | 133.7 | 29.43 | +0.34 | +0.57 |
| 19 | GATHER | - | 4 | 42 | 0.0 | 31.11 | +1.69 | +3.76 |
| 20 | CONV | add_e0lo | 1 | 43 | 66.8 | 31.30 | +0.18 | +0.22 |
| 21 | GATHER | - | 4 | 47 | 0.0 | 34.30 | +3.00 | +2.84 |
| 22 | CONV | add_e0hi | 1 | 48 | 66.8 | 34.54 | +0.24 | +0.77 |
| 23 | CONV | cast_p2 | 1 | 49 | 33.4 | 34.45 | -0.09 | -0.40 |
| 24 | GATHER | - | 2 | 51 | 0.0 | 35.78 | +1.33 | +0.47 |
| 25 | QUANT | - | 1 | 52 | 0.0 | 36.29 | +0.51 | +1.52 |
| 26 | CONV | l3_c3 | 1 | 53 | 300.8 | 36.45 | +0.16 | +1.34 |
| 27 | GATHER | - | 4 | 57 | 0.0 | 39.20 | +2.76 | +2.89 |
| 28 | CONV | l3_e | 1 | 58 | 267.4 | 39.92 | +0.72 | -0.71 |
| 29 | CONV | cast_m3 | 1 | 59 | 534.8 | 40.91 | +0.98 | +1.35 |
| 30 | QUANT | - | 1 | 60 | 0.0 | 43.30 | +2.40 | +4.66 |
| 31 | CONV | l3_f_lo | 1 | 61 | 133.7 | 43.05 | -0.26 | -1.77 |
| 32 | CONV | l3_f_hi | 1 | 62 | 133.7 | 43.55 | +0.50 | +2.99 |
| 33 | GATHER | - | 4 | 66 | 0.0 | 45.42 | +1.87 | +2.29 |
| 34 | CONV | add_z3lo | 1 | 67 | 66.8 | 45.83 | +0.41 | +1.42 |
| 35 | GATHER | - | 4 | 71 | 0.0 | 48.10 | +2.27 | +2.69 |
| 36 | CONV | add_z3hi | 1 | 72 | 66.8 | 48.75 | +0.65 | +1.34 |
| 37 | CONV | l3_up_lo | 1 | 73 | 133.7 | 48.79 | +0.04 | -1.10 |
| 38 | CONV | l3_up_hi | 1 | 74 | 133.7 | 49.85 | +1.06 | +1.13 |
| 39 | GATHER | - | 4 | 78 | 0.0 | 51.61 | +1.76 | +4.11 |
| 40 | CONV | add_up | 1 | 79 | 1069.5 | 53.01 | +1.40 | +1.41 |
| 41 | GATHER | - | 8 | 87 | 0.0 | 54.63 | +1.61 | +5.25 |
| 42 | GATHER | - | 16 | 103 | 0.0 | 68.83 | +14.21 | +11.88 |
| 43 | CONV | add_out | 1 | 104 | 267.4 | 69.80 | +0.96 | +0.79 |

按类别合计（逐项求和，可认为稳健）：

| 类别 | 节点数 | CU4/P2 合计 | 占比 | CU2/P2 合计 | 占比 |
|---|---:|---:|---:|---:|---:|
| GATHER | 72 | 44.49 ms | 63.7% | 52.07 ms | 56.3% |
| CONV | 27 | 14.11 ms | 20.2% | 21.30 ms | 23.0% |
| QUANT | 5 | 11.19 ms | 16.0% | 19.03 ms | 20.6% |
| 总计 | 104 | 69.79 ms | 100% | 92.40 ms | 100% |

要点：
- 两个 16 节点 Gather（op5 r_pair、op42 out_pair；K=1,044,480 行×16B，输出 16.7MB）各约 11–14ms，合计占 CU4 全图 ~36%；op41(8 节点, K=522240, 8.4MB/32B行) 1.6–5ms；其余 4 节点 Gather（K=261120, 4.2MB）每个 1.7–3ms。
- 单 Gather 节点（chunk=65536 行）平均 ~0.6–0.9ms；与独立探针 `G32` 一致：K=65536/1节点 avg=1.625ms、K=65537/2节点 1.821ms、K=261120/4节点 3.795ms（CU2/P2），CU1/P0 8.69ms。
- Quantize 单节点：最小 op11/op25 为 129600 行×16B HALF→i8（4.15MB）约 0.5–1.5ms；op3/op16/op30 为 522240×32B（16.7MB u8）约 2.4–9.6ms（CU4 比 CU2 显著快）。5 个 Quant 合计 11.2ms@CU4。
- 卷积：27 个合计 14.1ms@CU4 → 平均 0.52ms/个；大 conv l1_c3(1.2G)≈1.2–1.4ms、add_up(1.07G)≈1.4ms、小 conv 多为 0.2–1.1ms，受节点固定开销影响显著。
- 前缀首个节点 p=1=1.18ms（CU4）为 1.2G MAC conv + 固定开销，独立 convbench 显示 1.2G MAC 本身 ~1.5ms 量级；模型误差允许 ±0.5ms。

## 6. 频率 / 热 / 稳定性（longrun，CU2/P2，8000ms，bucket 500ms）

- `longrun_540_cu2p2.txt`：87 次 launch，`ok=87 err=0`，`ms_per_frame=92.813`，avg 92.4（91.1–94.0）ms 全程稳定。
- NPU 频率直方图 `440000000:87`——**全程 440MHz 固定**（持续负载下不升频；短时小任务曾见 850MHz 瞬时值，如 `npu1=850000000`）。
- DDR：在 1672MHz 与 4200MHz 两档间波动（1672/2750/4200 出现在 snap 中），l3 417.79MHz 固定，gpu 238.74MHz。
- 温度：soc-thermal 27–29°C、cpu-0 25–33°C、shell-thermal 35°C、batt_temp 23.9°C，**无热节流**。
- 结论：当前耗时不是热/降频造成的；440MHz 是持续负载下的实际工作频率，优化只能从节点数/搬运/量化/调度入手（或确认是否可外部控频；不可写系统分区，仅观测）。

## 7. 搬运/量化替代方案实测（o3_perf_concat_gather，供融合图优化）

来源：`tools/npu/out/perf/concat_m2.txt`、`gather_g32.txt`（全部 `checks/fails=0`）。

- **rank2 Concat 走 normal 内核（strategy=10），绕开 TMA 限制且单节点**：
  - R2_L1：float [130560,4]×2 → [130560,8]（输出 4,177,920B），**CU2/P2 avg 2.612ms**（min 2.200），CU1/P0 6.959ms。
  - R2_L0：float [522240,4]×2 → [522240,8]（输出 16,711,680B），**CU2/P2 avg 7.251ms**（min 7.069），CU1/P0 25.266ms。
  - 对比同尺寸 Gather：16 节点（16.7MB）~11–14ms；8 节点（4.2MB）~3–5ms；4 节点（4.2MB）~3.8ms 独立探针。→ **rank2 Concat 比 65536 分块 Gather 快 ~1.5–2× 且 1 节点替代 4–16 节点**（可作为 concat/交织路径候选；注意它要求 FLOAT 视图，当前 int8 路径需先确认 dtype 转换或改 FLOAT 中间表示，见原 fg2 探针结论）。
  - rank4 不等通道 axis=3（4+8→12）与不等 H axis=1（H1+Hpad，含 135x240+p1 与 136x480+p2 的 1–2MB 输出）均逐字节通过（CU2/P2 0.62–1.25ms）。
  - rank4 T_8MB（[1,512,512,8] 8.4MB）Concat create rc=2 被拒（TMA 尺寸限制），大张量只能走 rank2 或分块。
- **Gather int8 crow=32B 分块方案**：K=2/100/65536/65537/261120 全部逐字节通过；耗时见上（K65536 1.625ms、K261120 3.795ms @CU2/P2；K=261120 CU1/P0 8.690ms）。chunk=65536 触发 2/4 节点自动分块，canary/内容 md5 全对。
- 备注：`xnnlPadCreateGraph` HALF rank4 支持任意轴 pad（已测 270→272、4→8 等，`useConst` 不置零、wrap 复制输入行）；int8 Pad 被拒（rc=1）。`xnnlGatherCreateGraph` 重复启动正确性已单独验证（FG 语义探针）；`xnnlActivationCreateGraph` 存在**同一 exec 仅第一次 launch 正确、后续 launch 退化为恒等拷贝**的库级问题（另见 `notes/xnnl-fg-semantics.md`），全图方案应避免 Activation 或每次重建 exec。

## 8. DDR 带宽（`ddr.txt`，32MB，440MHz 空载/轻载）

| 项目 | 耗时 | 带宽 |
|---|---:|---:|
| CPU memcpy 1 线程 | avg 1.90ms（min 1.38, max 2.95） | 拷贝 17.62 GB/s，读写合计 35.23 GB/s |
| CPU memcpy 4 线程 | avg 1.08ms（min 0.96, max 1.29） | 拷贝 31.16 GB/s，读写合计 62.32 GB/s |
| mida buffer write 32MB（带 cache clean） | 6.03ms | 5.57 GB/s |
| mida buffer read 32MB（带 cache start） | 7.20ms | 4.66 GB/s |

注：mida 写/读包含 cache clean/invalidate 及映射开销，不代表 DDR 物理峰值；CPU memcpy 的 35–62 GB/s 是该设备单/4 线程实际可达吞吐。采集时 ddr 频点 1672–4200MHz。

## 9. conv 峰值 benchmark（`convbench_*.txt`，outdt=int8，CU4/P2，iters=2–3）

| tag | shape | MACs | avg ms (min–max) | TMAC/s | TOPS | npu 频率 |
|---|---|---:|---:|---:|---:|---|
| big1_512_256 | 1x1 512x512, IC=OC=256, p0 | 17.180G | 9.924 (8.965–11.200) | 1.731 | **3.462** | 440MHz |
| big2_256_310 | 1x1 256x256, IC=OC=310, p0 | 6.298G | 7.387 (6.252–7.998) | 0.853 | **1.705** | 440MHz |
| big3_256_64k3 | 3x3 256x256, 64→64, p=1 | 2.416G | 1.855 (1.376–2.149) | 1.302 | **2.605** | 440MHz |
| big4_256_96k3 | 3x3 256x256, 96→96, p=1 | 5.436G | 4.295 (3.047–5.806) | 1.266 | **2.531** | 440MHz |
| t1_64_128 | 1x1 64x64, 128→128 | 67.1M | 0.785 (0.734–0.835) | 0.086 | 0.171 | 440–850 瞬时 |
| t2_64_256 | 1x1 64x64, 256→256 | 268.4M | 1.132 (1.119–1.145) | 0.237 | 0.474 | 440 |
| w_96k | 1x1 64x64, 310→310 | 393.8M | 2.080 (1.615–2.546, avg 含 first) | 0.189 | 0.378 | 440 |
| t3_64_64k3 | 3x3 64x64, 64→64, p=1 | 151.0M | 0.717 (0.686–0.749) | 0.210 | 0.421 | 850 瞬时 |

注：CU4/P2；`big*` 来自 `convbench_big.txt`（iters=5）。

- 权重 reorder（`xnnlConvDataReorderSize`）限制：1x1 64x64 256→256（w=64KB）OK；310→310（w=96,100B）OK；360→360（w=129,600B）`rc=1`；3x3 128→128（147,456B）`rc=1`；3x3 96→96（82,944B）OK；3x3 64→64（36,864B）OK。即**权重 ~96KB 可、~130KB 拒**（精确阈值未逐块定位；FSR 最大权重 1x1 128→128 才 16KB 不受限）。
- 结论：本机实测 int8 conv 峰值约 **3.46 TOPS**（1x1，大权重/空间，CU4/P2，440MHz），3x3 约 2.5–2.6 TOPS。与 200 TOPS 名义值差距约 58×；即便考虑 440MHz（×0.287 折算约 57T）也有 ~16× 差距。小 shape 利用率更低（<10%）。
- FSR 全图 7.487 GMAC/frame ÷ 70ms = **107 GMAC/s（0.214 TOPS）**：相对 200T 仅 0.11%，相对实测 3.46T 峰值 ~6.2%；即使不算 GATHER/QUANT，27 个 CONV 合计 14.1ms → 532 GMAC/s = 1.06 TOPS（峰值的 31%）。**图内大量小卷积 + 搬运/量化节点使整体利用率极低**。

## 10. 优化建议（按收益排序）

1. **默认 launch 配置改 CU=4/PERF=2**：540x960 从 92.9→70.1 ms（-24.5%）。CU=6 非法（lr=1）。
2. **压缩 GATHER 节点数与总搬运**（63.7% 时间）：16 节点 16.7MB 的 pair 交织可考虑 rank2 Concat（normal 内核 1 节点 7.25ms vs 16 节点 11–14ms）；或把 chunk 从 65536 增大到接近整段（若 K≤65536 单节点最优；K=1,044,480 的 16 节点主要受每节点固定开销 + 吞吐限制）。
3. **减少 QUANT 节点/尺寸**（16% 时间）：5 个 Quantize 中有 2 个是 16.7MB 级，合计 ~7–14ms；若能用 conv epilogue/其它 int8 路径消除 HALF→u8 量化（例如直接输出 u8/i8）可省大块。
4. **减少卷积触发次数/合并小 conv**：小 conv 0.2–0.7ms 接近固定开销；epilogue 融合（fp16 后处理改为 int8 epilogue）可去掉 Activation/Quantize 节点及相应 data roundtrip。
5. **初始化 ~200ms**（alloc 150–160ms + reorder 4.5ms）只在建图一次，per-frame 不计；若需冷启动优化可复用 buffer/desc。
6. 热/freq 无优化空间（持续 440MHz，温升低），除非系统控频策略可外部修改（不可写系统分区，未尝试）。
7. 峰值吞吐本身：大 conv 只能到 3.5 TOPS@440MHz，说明 xnnl conv 核在小空间尺寸下远未打满；这也是 FSR 全图 conv 仅 1.06 TOPS 的主因之一。

## 11. 产物与复现

- 探针源码：`tools/npu/src/o3_perf_probe.cpp`（prefix/full/scan/longrun/convbench/ddr/nodecost 子命令，含 `#define XNNLFG2_NO_MAIN` 复用 `xnnl_fg2_rt.cpp`）、`tools/npu/src/o3_perf_concat_gather.cpp`（concat rank2/不等 C/H + gather32 分块）。
- 二进制：`tools/npu/out/perf/o3_perf_probe`、`tools/npu/out/perf/o3_perf_concat_gather`；设备 `/data/local/tmp/fsr4_npu/{o3_perf_probe,o3_perf_concat_gather}`。
- 原始数据：`tools/npu/out/perf/`（prefix_540_cu4p2.txt、prefix_540_cu2p2.txt、full_540_cu2p2.txt、scan_540.txt、longrun_540_cu2p2.txt、ddr.txt、convbench_big.txt、convbench_peak.txt、convbench_try.txt、concat_m2.txt、gather_g32.txt、node_table_540x960.txt、nodecost_*.txt）。
- 运行命令示例：
  `adb -s 192.168.233.158:5555 shell 'LD_LIBRARY_PATH=/vendor/lib64:/system/lib64 /data/local/tmp/fsr4_npu/o3_perf_probe scan /data/local/tmp/fsr4_npu/xfg2/test_540x960.xfg2 1,2,4,6 0,1,2 3'`
  `... o3_perf_probe prefix /data/local/tmp/fsr4_npu/xfg2/test_540x960.xfg2 -1 4 2 5`
- 编译（同仓 NDK clang++，-O2）：
  `tools/android-ndk-r27c/toolchains/llvm/prebuilt/linux-x86_64/bin/aarch64-linux-android35-clang++ -std=c++17 -O2 -fPIE -pie -Wl,--dynamic-linker=/system/bin/linker64 -Wl,--allow-shlib-undefined -Wl,-rpath,/vendor/lib64:/system/lib64 ...`
- 设备临时目录：`/data/local/tmp/fsr4_npu/`、`xfg2/`；未修改系统分区。

## 12. 未决/备注

- `nodecost` 探针节点构造有 bug（Gather create rc=1；Quant 5s timeout），未用于结论；单节点开销由微图（0.6–0.7ms/launch）与前缀 delta 推断。
- 前缀法的单 op delta 噪声 ±1ms（iters=2 时更大）；CU4/P2 iters=5 明显更稳，类别合计与 full/scan 总量吻合（69.80 vs 70.1；92.40 vs 92.9）。
- `notes/xnnl-fg2.md` 中旧结论（CU2/P2 89–90ms 最佳、npu 850MHz）以本报告为准：默认应 CU4/P2 70ms；持续负载锁定 440MHz。
- task 板 `team_task_list` 为空、`team_task_get("perf-profile")` 未找到，按分配消息（tree=tree-7a47ad0a06ae8201, task=perf-profile fg-ops-graph）执行并回报。

## 13. FG3 新原语实测（n 元 rank2 Concat、ScatterNd 单节点 D2S）

探针：`tools/npu/src/o3_perf_fg3_probe.cpp`（子命令 `m3` / `s1`），二进制 `tools/npu/out/perf/o3_perf_fg3_probe`（md5 `571fc31eb39005df4d5a21d52a75e369`），设备 `/data/local/tmp/fsr4_npu/perf/o3_perf_fg3_probe`。原始日志：`tools/npu/out/perf/fg3_m3_def440.txt`、`fg3_m3_perf1530.txt`、`fg3_s1_def440.txt`、`fg3_s1_perf1530.txt`、`fg3_m3_default.txt`（首次运行，实际 1530——接手时 governor=performance）。

**频点说明**：接手时设备 governor=performance、cur=1530；写回 `npu_freq_qos` 后 cur 仍停 1530。先 `echo 440000000 > max_freq` 再恢复 `1530000000` 可把 cur 降回 440（之后 `npu_freq_qos` 下 440 保持），以此取得真"默认 440MHz"点；跑完已恢复 governor=`npu_freq_qos`、max=1530、cur=440（设备无残留本任务进程）。所有 case 均为单 subgraph 单节点、9 参 out-first Concat / 11 参 ScatterNd，warm + 5/3 iters。

### 13.1 n 元 rank2 Concat（FLOAT NHWC，axis=1，[N,·] 行内拼接）

N=130560（V3 e0_in 规模），逐字节对拍全部 `md5_out==md5_exp`、match_elems 全等、canary_ok=1、rep 5/5 一致、`fails=0`。

| case（dims） | n | out bytes | 440MHz CU2P2 avg ms | 440MHz CU4P2 avg ms | 1530MHz CU2P2 avg ms | 1530MHz CU4P2 avg ms |
|---|---:|---:|---:|---:|---:|---:|
| n3 [N,8]+[N,4]+[N,4]→[N,16] | 3 | 8.36MB | 3.900 (min 3.884) | **2.693** (min 2.313) | 2.494 | **1.618** (min 1.552) |
| n3 [N,4]+[N,4]+[N,8]→[N,16] | 3 | 8.36MB | 4.384 | **2.734** | 2.361 | **1.474** |
| n4 [N,8]×4→[N,32] | 4 | 16.71MB | 7.988 | **4.643** | 4.466 | **2.570** |
| n2 [N,8]+[N,4]→[N,12] | 2 | 6.27MB | 3.179 | **2.105** | 2.376 | **1.267** |
| chain2x2：两次 n2（→[N,12]→[N,16]） | 2+2 | 6.27+8.36MB | 6.766 | **3.833** | 3.711 | **2.072** |

- **n=3 与 n=4 均被接受**（输入个数 3/4 可用，输出 dims 正确），顺序无关（[4,4,8] 同 [8,4,4]）；小尺寸 16 行 sanity 同样全对（n3 256/256、n4 512/512）。
- **与两次 n=2 拼接比较**：单次 n=3 省 1 节点，且省掉中间 [N,12] FLOAT 的写+读 = 2×6.27MB ≈ **12.5MB 流量**；时间：CU4P2 2.693 vs 3.833ms @440（-1.14ms, -30%），CU2P2 3.900 vs 6.766（-2.87ms, -42%）；1530 下 CU4P2 1.618 vs 2.072（-0.45ms），CU2P2 2.494 vs 3.711（-1.22ms）。**建议 fg3 用 n=3 单节点替代链式两次 concat**。
- 1530/440 倍率约 1.5–1.8×（CU4P2 n3：2.693→1.618）。n4 输出 16.7MB 时 CU4P2 4.643ms@440、2.570ms@1530。

### 13.2 ScatterNd 单节点 D2S（int8 NHWC，K=522240，H=544 W=960 C=16）

映射：base/out `[1,544,960,16]` int8 NHWC（8.36MB），updates `[K,16]`（8.36MB），indices `[K,3]=(b,h,w)` int32 LINEAR，k→p 为与 K 互质的置换（覆盖全部 522240 像素），reduction=0；逐行对拍全部 `522240/522240`、`md5_out==md5_exp==a1cc7c9b5d17836eaf5ce2fbc287559c`、canary_ok=1、`fails=0`。

| 配置 | 440MHz avg ms (min–max) | 1530MHz avg ms | 结果 |
|---|---:|---:|---|
| 独立 base，updates 2D LINEAR，CU2P2 | 882.337 (875.85–895.07) | 501.080 (497.31–508.31) | rc=0，全对 |
| 独立 base，updates 2D LINEAR，CU4P2 | 886.839 (873.14–894.03) | 497.382 (497.12–497.72) | rc=0，全对 |
| inplace（out==base），2D LINEAR，CU2P2/CU4P2 | 874.784 / 893.879 | 501.705 / 504.655 | rc=0，全对 |
| updates NHWC 布局（2D） | 886.852 | — | rc=0，全对 |
| **indices rank3 [K/2,2,3]、updates rank3 [K/2,2,16]** | 880.281 | — | rc=0，全对 |
| small H=64 W=64 C=16（K=4096）sep / inplace | 8.899 / 8.532 | — | rc=0，全对 |

- **限制均通过**：rank2/rank3 indices 均接受（[K/2,2,3] rank3 通过，K=522240 远大于 Gather 65536 阈值无问题）、inplace（out==base）正确、updates NHWC 布局正确、CU2 与 CU4 时间相同（kernel 似单核/固定开销）。
- **性能不可用**：440MHz 下 8.36MB 单节点 ~880ms（有效 ~9.5MB/s，单行 ~1.7µs），1530MHz 仍 ~500ms（~16.8MB/s，仅 1.76× 加速）。对比分块 Gather：4 节点 Gather K=261120（4.18MB）3.795ms@CU2P2（有效 ~1.1GB/s，见 §7）；按字节 ScatterNd 慢 **~100×+**（440）/ **~65×**（1530）。即使单节点能省 3 个节点（36→33），每帧多 +~490–880ms，**结论：放弃 ScatterNd 单节点 D2S，继续用分块 Gather**。
- 备注：ScatterNd 接受 rank3 indices 且结果正确，说明库的 ScatterNd 语义本身完备，问题仅在吞吐。

## 14. FG3 540x960 V3 每 op / 每节点耗时（1530MHz CU4 PERF2，本轮实测）

探针：`tools/npu/src/o3_perf_fg3_probe2.cpp`（模式 `full|prefix|sweep|cusweep|settle|spin|info|solo`；本任务新增 `sweep` 环境/API 扫描、`solo` 独立子图逐 op、`apply_dmasplit`、`apply_nodes`），二进制 `tools/npu/out/perf/o3_perf_fg3_probe2`（设备 `/data/local/tmp/fsr4_npu/perf/`）。plan `/data/local/tmp/fsr4_npu/xfg3/v4/fg3_540x960.xfg2`，input `/data/local/tmp/fsr4_npu/lite_in_540x960.bin`，golden `/data/local/tmp/fsr4_npu/lite_out_540x960.bin`。用法：`o3_perf_fg3_probe2 full --plan P --input I --golden G --cu 4 --perf 2 --reps 5 --warm 1`。

**图规模**：35 ops → **36 mida 节点**（20 CONV + 3 QUANT + 9 CONCAT 节点 + 4 GATHER；`e0_in` n=3 展开 2 节点）；**9.6259 GMAC**；32 bufs / 54 tensors / 306.1MB。完整 36 节点表（op idx、kind、nodes、out tensor、shape、bytes、MAC）见 `tools/npu/out/perf/fg3_node_table.txt`。关键节点：CONCAT 9 节点（axis=3 的 6 个 + axis=1 的 2 个 + op16 n=3 的 2 节点），GATHER 4 节点（D2S chunk 65536×3 + 64512×1，crow=32），QUANT 3 节点（HALF→UINT8 544×960×32 / 272×480×64 ×2）。

**全图** @1530 CU4P2（reps 4–9，warm1）：~**21.4–22.3ms**（runs：21.404/21.851/21.950/22.330；逐 rep 抖动 ±1–1.5ms）。@440MHz CU4P2（无 holder，自然 idle）：37.3–38.3ms（med 37.706）→ 倍率 1.71×。全部 verify OK bad=0/8294400。

### 14.1 独立子图（solo）逐 op 实测（每个 op 单独一个 subgraph，21 reps，正序/逆序各 1 遍）
原始：`tools/npu/out/perf/fg3_solo_1530_cu4p2.txt`。op0 基线（1×1 conv 16→16）min 0.692ms。各类 min（ms）：
| 类 | 节点数 | 单节点 min 范围 | 该类 min 合计 |
|---|---:|---|---:|
| CONV | 20 | 0.74–1.10 | 17.48 |
| QUANT | 3 | 1.50–2.65 | 5.67 |
| CONCAT | 9 | 小 0.92–1.25；大 op5(op33) 2.07–2.10；op16(n=3,2 节点) 1.86–1.88 | 11.32 |
| GATHER | 4 | 0.88–0.92 | 3.55 |
| 合计（solo min 和） | 36 | — | **38.03**（med 均值 44.48） |

- solo 总和 ≫ 全图 22ms：单节点独立 launch 时每 op 含 launch/sync 固定开销，且节点间无并行；图内 op 大量并发/重叠，**不能把 solo 时间当作图内耗时**。
- solo 的 op0 基线 0.692ms 可视为单节点 launch+sync 地板（≈固定调度开销 + 极小核）。

### 14.2 前缀截断法（同进程 / 每前缀新进程 / 交错新进程）
原始：`fg3_prefix_fresh_1530_cu4p2_r7.txt`、`..._r21.txt`、`fg3_prefix_interleave_r2x35_a.txt`、`..._b.txt`、`fg3_probe2_prefix_1530_cu4p2_r15.txt`（in-process r15）。
- 新进程逐前缀（p=1..35，每进程 reps 5~21，warm 2）：p1≈0.83–0.87ms → p35≈21.4–22.3ms（r21 fresh p1 0.828，p35 med 21.404；interleave 4 轮×35 前缀×2 文件共 140 进程：p1 med 0.869 → p35 med 21.851，min 20.369）。
- 按 kind 的边际和（4 轮交错数据）：**CONV +3.50，CONCAT +10.72，QUANT +5.90，GATHER +0.87**（合计 20.98ms）。**但非单调、非可加**：如 fresh r21 中 p4>p5、p19 15.5→p20 14.5、p27 19.5→p28 18.8、p32 20.7→p33 20.1；in-process r15 也出现 p19→p20、p27→p28 类似下降；跨进程/跨轮次一致 → 不是噪声，而是前缀截断改变节点并行/关键路径/调度冷启动（删尾节点使剩余图更快地完成首尾依赖）。
- 结论：前缀差分只可作粗量级（CONCAT 系最重，QUANT 次之，20 个 CONV 大部分被重叠/或在关键路径外；GATHER 4 节点很轻）；**真正的逐 op 墙钟时间需硬件时间戳/PerfNode/依赖图控制实验**（见 §15 未测项）。solo 与 prefix 两套数据不可混用。

## 15. 调度/缓存/环境参数扫描（1530MHz CU4P2，加设备锁）

**设备锁协议**（lead 通知其他 agent 并发探针干扰）：所有真机跑测用 `( { flock -x 0; ... ; } < /data/local/tmp/fsr4_npu/.devlock )`（mksh 下 `exec 9>lock` 后 toybox flock 不可用，stdin 重定向方式有效）。锁下基线噪声仍 ±1–1.5ms（gate 内其他调度/热等）。以下每项 verify 均 `OK bad=0/8294400`，耗时与 base 同处噪声带，无一致收益：
| 参数/API | 值 | 结果 |
|---|---|---|
| `XNNLFG_L2B` → ep.l2bSize | 0 / 64K / 256K / 512K / 1M / 2M | 0: build failed（op0 conv_create rc=1）；其余 OK、无收益（21.6–24.5ms） |
| `XNNLFG_VA` → ep.vaSize | 64K / 1M / 16M | OK、无收益 |
| `XNNLFG_FENCE` → ep.regFenceFlag | 1 / 2 | OK、无收益 |
| `XNNLFG_FLAT_LAYOUT=0`（LINEAR） | 0 | OK、多轮略慢（23.6–24.0 vs 22–23），不推荐（默认 NHWC=2） |
| `XNNLFG_DMASPLIT` → `midaSubgraphSetDMASplitMode(sub,mode)` | 0/1/2（分别写 sub+0x368=0x20000/0x10000/0x8000） | OK、无收益；mode=3 rc=1（build failed） |
| `O3NPU_MEM_FLAG` | 0–8 | 仅 **5（默认）与 7** 可用，其余 alloc 失败（`alloc b0_const: bad cpu/va`，midaMemoryAlloc 后 cpu/va=0）；7 verify OK 但 alloc 107–120ms（vs 80–90）且无收益 |
| `XNNLC_ALLOC_CLEAN=0` | 0 | 无收益（alloc 90–97ms） |
| **Barrier 节点** `midaSubgraphAddBarrierNode(out,sub,uint32 queue, midaBarrierNodeParams*)`（params=uint32 mode）经 probe2 `XNNLFG_BARRIER` 追加到图尾 | 1/4/8/16 @q0 mode=1；1 @q1；1 @q3；1 @q0 mode=0 | 全部 rc=0、verify OK；med 22.72/22.19/22.73/20.76/21.91/21.31/23.57 vs base 22.33（全在噪声内）；**queue 0/1/3 与 mode 0/1 均接受，无约束错误**；增加 16 个 barrier 无可见调度开销也无加速 |
| **Nop 节点** `midaSubgraphAddNopNode(out,sub,uint32 queue)` 经 `XNNLFG_NOP` | 1/8 @q0；8 @q1 | 全部 rc=0、verify OK；med 21.42/22.13/22.22（噪声内） |
- 原始：`fg3_sweep_lock_1530_cu4p2_r9.txt`、`fg3_sweep_lock_rep3.txt`、`fg3_memflag_scan_lock.txt`、`fg3_memflag57_lock.txt`、`fg3_nodes_1530_cu4p2.txt`。
- 未测（时间/风险）：TimeStampNode（`midaTimeStampNodeParams` 0x38B 字段未恢复）、PerfNode、L2B 节点（Alloc/Write/Read 结构仅部分恢复；且 xnnl 常规 conv/quant/concat 构建器不引用 L2B，需内核配合，单插 L2B DMA 节点无法让 XNNL 算子受益/易 segfault，不建议在 app 侧硬猜）。`midaSubgraphExecPrintInfo/DumpDataToFile` 也未调用。
- 结论：**xnnl 图层面没有可通过 L2B/VA/FENCE/FLAT/DMASplit/Barrier/Nop 调整获得的免费收益**；当前 540x960 全图 1530 CU4P2 ~22ms（440 下 ~38ms）。由上 §14，优化空间主要在 CONCAT（8 op/9 节点）与 QUANT（3 节点）的替代方案，而非调度参数。

## 16. 频率/QoS 机制：440↔1530、非 root 可写性、图执行不抬频（2026-12-16 22:04–22:12 实测）

- devfreq：`/sys/class/devfreq/npu_freq/` available `440 620 850 1094 1280 1530 MHz`，governor `npu_freq_qos`，min=440、max=1530；初始 device 状态 1530（先前残留/手动），**本轮结束后 idle=440**。
- 驱动源码（`artifacts/web/kernel/dijun-v-oss/xring-modules/drivers/npufreq/npu_freq_qos.c`、`npu_freq_drv.c`）：`/dev/npu_freq_qos_min`、`/dev/npu_freq_qos_max`（misc 设备，mode **0666** system:system，SELinux 标签 `u:object_r:npu_device:s0`；`getenforce=Enforcing`）。open 时添加 FREQ_QOS_MIN（默认 0）/ MAX（默认 INT_MAX）请求；write 接受 4 字节 int32 或 base-16 字符串（`kstrtos32_from_user`），release 移除请求；governor `npu_freq_qos` 取 min_freq 为目标（min>max 取 max）→ `npu_set_target_freq` 经 `vote_mng_vote_min(npu_vote, 0, HZ_TO_MHZ)` 投票；`get_cur_freq` 取 `vote_mng_mode2_result` 的 min（小者）。无请求时 target=0 → 自然 idle 440MHz。
- 真机验证（`tools/npu/src/o3_perf_freq_probe.cpp` → `tools/npu/out/perf/o3_perf_freq_probe`，设备 `/data/local/tmp/fsr4_npu/perf/o3_perf_freq_probe`）：
  - `hold 850000000 1500`：打开 `/dev/npu_freq_qos_min` O_RDWR + write 850000000 → cur_freq 立即 **850MHz**；close → ~300ms 回落到 **440MHz**。`hold 1530000000` → **1530MHz**，close → 440MHz。**1530 不是持久状态，只由持有请求的进程维持；无人持有时自然 idle=440。**
  - 非 root：fork 后 `setuid(2000)` 子进程（DAC 层验证；SELinux 仍处 shell/ksu 域，真实 app 的 `untrusted_app*` 域未测，不能排除 sepolicy 拒绝）：open `/dev/npu_freq_qos_min` O_RDWR 成功、write 1530000000 成功、保持期间 parent 读 cur_freq=1530，子进程退出后回 440；子进程也可读 `cur_freq`。→ 若 app 的 SELinux 允许访问 `npu_device` 字符设备（或经系统服务/持有请求的 daemon），app 可在运行期间自行请求 1530；否则需系统侧 holder。
  - **图执行自身不抬频**：440MHz 下跑 full 图（CU4P2，warm1+4 rep，每 100ms 采 cur_freq 共 15 次）：全程 440（仅 setup 初期一次 blip 850）→ 37.7ms。手动 hold 1530 时同配置 20.85–23.07ms（med 22.05）→ **1.71×** 速度差，纯频点决定。
  - 早先“手动 1530 常驻”被清除的原因：请求者 fd 关闭 / 无进程持有 → target 归 0 → 440；早期残留 1530 是历史请求未清。若 benchmark 需 1530：`setsid /data/local/tmp/fsr4_npu/perf/o3_perf_freq_probe hold 1530000000 <ms> >/dev/null 2>&1 &`（或用 app 自身持有 fd），结束关闭恢复 440。当前 governor 未改（npu_freq_qos），系统分区未动，无残留进程/无 holder，device idle=440。

---
（本轮任务：lead 分配 tree-7a47ad0a06ae8201 / perf-profile fg-ops-graph，2026-12-16 21:55–22:15；全部写入范围为 `tools/npu/src/o3_perf_{fg3_probe,fg3_probe2,freq_probe}.cpp`、`tools/npu/out/perf/`、本 notes。）
