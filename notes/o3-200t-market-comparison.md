# 玄戒 O3「200 TOPS」口径、市面神经超分/FSR4 性能对照与「应有水平」目标

- 日期：2026-12-16（外网资料抓取/核对时间 2026-12-16）；**2026-12-16 晚更新**：加入本机 V4 全图、单算子微基准、`performance_level` 旋钮、`frameloop_fg4` 端到端实测（§0.1、§2.1、§3.6），并修正一处有效 TOPS 换算（见 §0.1.B 口径核对）。
- 范围：玄戒 O3（XRing O3）NPU/GPU 官方算力与设备、代际/竞品对照；FSR4/PSSR/DLSS/XeSS/移动 NPU 超分的单帧耗时与带宽口径；本机 V4（8.801 GMAC/帧）与 5.5 GMAC/帧（15 conv INT8 + glue，540p→1080p）在 200 TOPS / INT8 97T 硬件上的理论下限、实测瓶颈与「达到应有水平」的可量化目标；对比表模板。
- 标注约定：**【已证实】**=多源或一手来源可核对；**【推算】**=本文基于公开数值的计算，非官方；**【待核实】**=口径冲突或未查到权威来源。
- 本机数据来源：`notes/fsr412-lite-*.md`、`notes/xnnl-fg2.md`、`notes/o3-npu-perf-v4.md`、`notes/o3-npu-v4-knobs.md`、`notes/o3-npu-perf-profile.md`、`notes/o3-npu-graph-minimization.md`（2026-12-16 真机实测，小米平板 9 Pro Max / yingtian，adb `192.168.233.158:5555`，uid 0 / KernelSU）；`frameloop_fg4` 10 帧数据由 lead/ops-graph 于 2026-12-16 实测，非估算。

---

## 0. 结论速览（TL;DR）

1. **官方口径**：玄戒 O3 的「200 TOPS」是 **NPU 张量算力、A8W4（INT8 激活 × INT4 权重）**，4 核 NPU（低功耗 4 核设计），Vector 3.13 TFLOPS；**不是** NPU+GPU+CPU 的异构总和。GPU 另有 8 个 NX 张量单元 = 36 TOPS，CPU 双 SME2 矩阵引擎 = 3.5 TOPS，三者是并列的独立数字（来源：小米玄戒技术沟通会 2026-08-24，界面新闻/新浪/泡泡网/星岛/Notebookcheck 等）。【已证实】
   - 换算：O1 的 INT8 为 6 核 44 TOPS；O3 官方称 **INT8 精度下是 O1 的 2.2 倍**（≈97 TOPS INT8）【已证实：爱集微/eet-china】→ 200T 必须写清 A8W4 才有意义；若用 INT8 权重（A8W8），有效峰值约 97 TOPS。【推算】
2. **5.5 GMAC/帧（1080p）** = 11 GFLOP/帧。在 200 TOPS 上**算术下限 0.055 ms**，在 INT8≈97 TOPS 上 0.113 ms；换算成 60fps 只需 0.66 TFLOP/s（200T 的 0.33%），120fps 只需 1.32 TFLOP/s（0.66%）。**瓶颈不是峰值 TOPS，而是延迟/调度/访存**。【推算】
3. **市面实现的真实利用率约 7–9% 峰值**：DroidDeck 在骁龙 SM8975（Red Magic 12 Pro，Snapdragon 8 Elite Extreme Gen 6）HTP 上跑 **FSR 4.1.2 Lite INT8（960×540→1080p）≈1.3–1.6 ms/帧**；PS5 Pro PSSR 2 跑 1080p→4K ≈2.0 ms；RX 9070 XT 跑 FSR4 540p→1080p ≈0.35 ms、1080p→4K FP8 ≈1.3 ms——按 11 GOP/帧（或 4K 的 4×=44 GOP）反推有效算力均 ≈20–34 TFLOPS，对应各自峰值 ≈7–9%。【已证实耗时 + 推算利用率】
4. **本机现状（2026-12-16 晚实测，取代旧数字）**：FSR4.1.2 Lite V4 全图（31 ops：20 CONV + 3 QUANT + 7 CONCAT + 1 GATHER；**8.801 GMAC = 17.6 GOP/帧**；640.3 MB 流量）在 **440 MHz、CU4 + `midaDeviceSetDefaultPerformance(5)`** 下 **20.6–22.2 ms**（1530 MHz hold CU4P5 19.8–21.5 ms；默认 mode0 440 为 34.1–35.1 ms）；**有效 0.82–0.89 TOPS（0.41–0.44 TMAC/s）**，占 INT8 稠密 97T 的 **0.85–0.92%**、占 200T 的 **0.41–0.44%**。端到端 `frameloop_fg4` 10 帧：默认 57.2 ms（pre 17.6 / npu 21.7 / post 16.8）；GPU 顶频锁 1593 MHz 后 44.5 ms（11.1 / 21.4 / 11.2），逐位一致。单算子微基准：1×1 conv 峰值 1.75 TMAC/s = 3.5 TOPS（1530/等效）、conv 边际 2.8 TOPS、cast 44 GB/s、quant 14–17 GB/s、concat 11–16 GB/s；DDR CPU 1t 17.6 / 4t 31 GB/s。【本机实测 + 推算；详见 §0.1】
5. **合理目标（2026-12-16 晚更新，分两层）**：(a) **市面对齐线（工程目标）**：NPU 段 15-conv 5.5 GMAC ≤1.5 ms、端到端 ≤4 ms（对齐 DroidDeck SM8975 的 1.3–1.6 ms；那需要 11 GOP/1.5ms ≈7.3 TOPS 有效，核心是 QNN 单图 + 零拷贝 + 厂商编译器）；(b) **本机现实可达**（当前 xnnl + 实测峰值 3.5 TOPS@1530 / 44 GB/s）：V4 节点边际之和 17.9 ms、带宽下限 640 MB/44 GB/s ≈14.5 ms、conv 算力下限 17.6 GOP/3.5 T ≈5.0 ms → **V5（28 ops）≈17–19 ms、V6（~23–24 ops）≈12–15 ms、再叠加 concat/quant 带宽优化 + 零拷贝 ≈7–9 ms（乐观 5–6 ms）**；端到端（pre/post 各优化到 5–8 ms）串行 ≈19–25 ms、流水 ≈12–16 ms（乐观 10–12 ms）。**不要把 0.055–0.088 ms（200T 100% 利用率）当目标**——实测单算子峰值只有 200T 的 1.8%（INT8 稠密 97T 的 3.6%），200T 是 A8W4/稀疏口径且面向大矩阵，FSR4 16ch 小图结构上打不满。【推算，见 §3.4、§3.6】
6. **备选/配套路线**：**GPU 内 NX 超分**（36 TOPS，GPU 内联省去 NPU↔内存往返；官方称 540p→1080p 内联超分比原生 1080p 省 20% 功耗）+ **端到端 pre/post 优化**（`frameloop_fg4` 中 pre/post 由 GPU `gpufreq_top` 238.74 MHz 主导，固定 1593 MHz 即省 ~12.7 ms）。GPU NX 计算下限 11 GOP/36T ≈0.31 ms（V4 17.6 GOP/36T ≈0.49 ms）；若 NPU 路线停在 8–10 ms，NX 路线应作为对标 200T 的并行主攻。【推算 + 官方口径】

---

## 0.1 最新实测更新（2026-12-16 晚，设备实测；取代旧本机数字）

> 来源：`notes/o3-npu-perf-v4.md`（V4 全图/单节点/旋钮/频率）、`notes/o3-npu-v4-knobs.md`（performance_level）、`notes/o3-npu-perf-profile.md`（大 conv 峰值、DDR、gather/concat）、`notes/o3-npu-graph-minimization.md`（节点最小化）、lead/ops-graph 消息（`frameloop_fg4` 10 帧）。设备 adb `192.168.233.158:5555`（root/KernelSU）；440 MHz ambient 或 root hold 1530 实测，全部 golden 逐位校验（输出 md5 `98eb12b1c07c7a5e3be17553a3882127`）。

### A. 实测硬件口径（微基准，CU4）

| 项目 | 实测值 | 说明 |
|---|---|---|
| NPU 可用核数 | **CU 1..4** | UMD `CheckLaunchConfig` 硬编码拒绝 cu∉[1,4]；CU=0/5..8 launch 失败；与官方 4 核一致 |
| NPU 频点（sysfs avail） | 440 / 620 / 850 / 1094 / 1280 / 1530 MHz（governor `npu_freq_qos`） | 空闲/短突发 440；持续 spin mode0 自升 850；mode5 时采样到 1530（sysfs 读值在 launch 间隙回落） |
| conv 峰值（1×1/3×3 大形状；1530 hold 或 440+mode5 等效） | **1.75 TMAC/s = 3.5 TOPS**（l1_c3 3×3 16→16 540×960：1.194 GMAC/0.683 ms；大 conv 512×512 256→256：3.46 TOPS） | 440 ambient 下约 1/3.48（~1.0 TOPS） |
| conv 图内边际 | ≈1.4 TMAC/s = **2.8 TOPS**（20 conv 合计 6.2–6.4 ms） | kinds 复制回归斜率 0.31 ms/conv（含 barrier） |
| cast（INT8→HALF 1×1 identity conv） | **44 GB/s**（49.8 MB/1.13 ms） | 带宽受限，不是算力受限 |
| QUANT | **14–17 GB/s**（49.8 MB/2.88 ms；16.7 MB/1.57–1.77 ms） | 远低于 44 GB/s |
| CONCAT | **11–16 GB/s**（33.2 MB/2.05 ms；12.5 MB/1.11 ms） | 同上 |
| GATHER（d2s 单节点） | ≈14 GB/s（16.6 MB/1.17 ms） | — |
| DDR CPU memcpy（32 MB） | 1 线程 **17.6 GB/s**（读写 35.2）；4 线程 **31.2 GB/s**（读写 62.3） | LPDDR6 官方口径 113.8 GB/s |

### B. V4 全图（31 ops：20 CONV + 3 QUANT + 7 CONCAT + 1 GATHER；8.801 GMAC/帧 = 17.602 GOP；arena 58,093,568 B；640.3 MB 总流量）

| 配置 | 耗时（min–med ms） | 有效算力（8.801 GMAC/耗时） | 占 INT8 稠密 97T | 占 200T |
|---|---|---|---|---|
| 440 ambient CU4P2 mode0 | 34.1–35.1 | 0.50–0.52 TOPS | 0.52–0.53% | 0.25–0.26% |
| **440 ambient CU4 + `midaDeviceSetDefaultPerformance(5)`** | **20.6–22.2** | **0.82–0.89 TOPS**（0.41–0.44 TMAC/s） | **0.85–0.92%** | **0.41–0.44%** |
| 1530 hold CU4P5 | 19.8–21.5（另一组 21.4–21.8） | 0.85–0.93 TOPS | 0.88–0.96% | 0.43–0.46% |
| CU 扫描（1530 hold，mode2） | CU1 68.0 / CU2 38.0 / CU3 25.3 / CU4 18.5–21.5 | — | — | — |
| `performance_level` 0..5（440 CU4） | 58.0 / 44.5 / 34.3 / 28.5 / 24.2 / 22.3 ms | — | — | — |

- **口径核对（重要）**：8.801 GMAC/帧 = 17.602 GOP/帧（1 MAC = 2 ops）。V4 有效算力 = 8.801 GMAC / 21.4 ms = **0.411 TMAC/s = 0.823 TOPS**（20.6 ms 时 0.854 TOPS），即 INT8 稠密 97T 的 **~0.85%**、200T 的 **~0.41%**（20.6 ms 时 0.88% / 0.43%）。lead 消息中「0.85 TMAC/s = 1.7 TOPS（1.8% / 0.9%）」与 `notes/o3-npu-perf-v4.md` §7「822.54 TOPS（vs 200 T 411%）」均为把 GOP 当 GMAC 后再 ×2 的量纲笔误；按上表为准。
- 流量侧：640.3 MB / 21.4 ms = **29.9 GB/s 平均**，远低于 cast 44 GB/s 与 LPDDR6 113.8 GB/s；**QUANT（3 个，solo 6.2 ms）+ CONCAT（7 个，solo 9.8 ms）是最大瓶颈**（两项占 solo 合计 35.8 ms 的 45%），3 个 cast conv（1.60 GMAC）solo 2.6 ms、gather 1.17 ms，20 个 conv solo 合计 18.6 ms（其中边际 6.2 ms）。
- 节点开销：单节点 launch+sync 基线 **≈0.68 ms**；solo 合计 35.8 ms vs 全图 21.4 ms（图内重叠 ≈1.67×）；kinds 边际：CONV+barrier 0.31 ms、QUANT 1.47–1.56 ms、CONCAT 0.89–1.01 ms、GATHER 0.41–0.50 ms。追加 Barrier/Nop 节点到 64 个无可测开销；TimeStamp 会 10 s 超时；PerfNode 被拒；L2B/VA/FENCE/FLAT/DMASplit/async 均无稳定收益。
- **模型组成**：V4 的 20 CONV 中 3 个是 cast identity conv（1.60 GMAC），其余 17 个 conv 合计 7.20 GMAC；旧「15-conv Lite 5.5–5.6 GMAC」对应核心 15 个卷积。与市面 15-conv 模型（DroidDeck）对比时，应用 5.5–5.6 GMAC/11 GOP 同口径，或注明 V4 额外 5 个 conv（3 cast + up-sum 拆分/合并 2 个）。

### C. 端到端 `frameloop_fg4` 10 帧（lead/ops-graph，2026-12-16；输出与 gold bit-exact）

| 配置 | total avg ms | pre | npu | post | 等效 fps |
|---|---|---|---|---|---|
| 默认（GPU `gpufreq_top` 238.74 MHz，core 238.74–576 MHz；NPU 440+mode5） | **57.2** | 17.6 | 21.7 | 16.8 | 17.5 |
| `gpufreq_top` 固定 1593 MHz（core 仍 119 MHz） | **44.5** | 11.1 | 21.4 | 11.2 | 22.5 |

- pre/post 由 GPU 频率主导（238.74→1593 MHz 时 pre 17.6→11.1、post 16.8→11.2）；锁 GPU 顶频可免改代码省 ~12.7 ms（-22%）。NPU 段即 440+mode5 的 21.4–21.7 ms；端到端剩余空间在 pre/post（Vulkan 着色器/零拷贝）与 NPU 的 V5/V6 减节点。
- **V5/V6 状态**：V5 = 28 ops（20 CONV + 4 CONCAT + 3 QUANT + 1 GATHER，`tools/npu/out/xfg5/` 已生成、**性能待测**），预计省 3 个 concat（~3 ms）；V6 ≈23–24 ops（UINT8 近似 ReLU，PSNR 80 dB+，在途）。按节点边际外推：V4 节点边际之和 ≈17.9 ms（实测含重叠/截距 20.6–22.2）→ **V5 ≈17–19 ms → V6 ≈12–15 ms**；若 concat/quant 带宽从 11–17 提到 44 GB/s 或融合掉，再省 ~4–6 ms；零拷贝/去 cast 再省 ~1–3 ms → **V6+融合+零拷贝现实区间 ~7–9 ms（NPU 段），乐观 5–6 ms**（均为推算，待 V6 实测）。

---

## 1. 玄戒 O3 官方算力、设备与竞品

### 1.1 发布与设备【已证实】

- 2026-08-24 小米玄戒芯片技术沟通会发布 O3（同场发布 O100 AI 加速芯片、D100 智驾芯片）。O3 于 2026 年 9 月量产上机。
  - 品玩 2026-08-25：<https://www.pingwest.com/a/316722>
- 首发/搭载设备：**Xiaomi 18 Fold**（首款「阔折叠」）与 **Xiaomi Pad 9 Pro Max**（即本机 yingtian，2026-09-07 发布；型号 M367FC、13.3" 3408×2272，本仓库 `notes/web-research.md` 亦有记录）。
  - Notebookcheck 2026-08-24：<https://www.notebookcheck.net/Xiaomi-launches-XRing-O3-claims-it-is-the-fastest-smartphone-SoC-with-an-AnTuTu-score-of-over-5-million.1376668.0.html>
  - 品玩/爱集微等多家一致。
- **没有 O2**：O1（2025-05，小米 15S Pro / 小米 Pad 7 Ultra）→ O3（2026-09）跨代命名（3arrafni 等 2026-08-25 报道明确“小米未推出 O2”）。【已证实】

### 1.2 O3 规格与「200 TOPS」口径拆解

| 项目 | 数值/口径 | 来源与备注 |
|---|---|---|
| 制程/面积/晶体管 | TSMC N3P（第二代 3nm）；133 mm²；240 亿（比 O1 190 亿 +26%） | Notebookcheck、品玩、界面新闻 |
| CPU | 10 核全大核：2×C1-Ultra 4.35GHz + 4×C1-Premium 3.68GHz + 4×C1-Pro 3.15GHz；12MB L2 + 16MB L3（CPU 侧）；安兔兔 5,228,014；GB6.5 单 3945 / 多 15221 | Notebookcheck、品玩、界面 |
| 片上缓存/内存 | 主要模块约 60MB 片上缓存（含 16MB SLC）；LPDDR6-10667，4×24bit，**113.8 GB/s**；静态访存时延 82ns | 品玩、Notebookcheck |
| GPU | 未发布 **Mali-G2 Ultra NX MC16**：16 CU、4MB L2、**8 个 CU 带 NX 张量加速器**（GPU 侧 AI 算力 **36 TOPS**）；传统性能 +85%、光追 +182%、同性能功耗 -64%；GPU 内联 AI 超分/插帧 | Notebookcheck、品玩、爱集微 |
| **NPU 张量** | **4 核低功耗 NPU；200 TOPS @ A8W4（INT8 激活 / INT4 权重）**；架构面向 LLM 优化（转置矩阵乘、SiLU、W4 矩阵乘），SIMT 架构 | 界面新闻、新浪、泡泡网、星岛、Notebookcheck、Engineer Live |
| NPU Vector | 移动端首款 **SIMT** Vector 单元，**3.13 TFLOPS**（较 O1 提升 6.8×） | 爱集微、泡泡网、界面 |
| NPU 缓存/近存 | 口径冲突：芯智讯/品玩称 28MB L2 + 16MB SLC 共享；Notebookcheck 规格页写 8MB 专用缓存 | 【待核实】见 §5 |
| NPU 量化 | 与 MiMo 团队联合 5 值量化 + 硬件霍夫曼无损压缩，平均权重位宽 ≈2.6 bit、带宽 -30%；MiMo 3B Prefill +40%、Decode +45%、功耗 -26% | 品玩、Notebookcheck、界面 |
| CPU SME2 | 2 组矩阵引擎，SME2，**3.5 TOPS**（端侧翻译/音视频/图形编码） | 爱集微（seccw 转载） |
| AI 总口径 | 官方未给出“NPU+GPU+CPU”合计 TOPS；媒体常并列写 200T（NPU）/36T（GPU）/3.5T（CPU）。**不要把 200T 当作异构总和** | 多源对照【已证实】 |

- ISH/异构背景：O3 NPU **INT8 为 O1 的 2.2 倍**（4 核 200T A8W4 vs O1 6 核 44T INT8）；O1 是 6 核 NPU、44 TOPS、10MB 专属缓存、100+ 算子硬化，第一代采用芯原 NPU IP（下一代计划全自研）。来源：芯智讯 2025-05-25 <https://www.icsmart.cn/92326/>、芯智讯 2025-05-22 <https://www.icsmart.cn/92236/>、经济网 2025-05-23 <https://www.ceweekly.cn/company/2025/0523/474101.html>；O3 的 2.2× 说法见 eet-china 2026-08 <https://www.eet-china.com/mp/a519961.html>（转述爱集微）。
- 200T 与 INT8 的关系（推算）：若 44 TOPS × 2.2 = 96.8 TOPS 是 O3 的 INT8 峰值，则 A8W4 相对 INT8 约 2.07×，与“4/8 bit 权重吞吐翻倍”的常见设计一致；反过来说，**A8W8 的 4.1.2 Lite（INT8 权重）理论上拿不到 200T，只能用到 ≈97T 的峰值**，实际还要再乘利用率。【推算，待核实：官方未直接给 INT8 峰值】
- **换算口径（2026-12-16 晚核对）**：200T 有两种自洽解释：① **A8W4 稠密**（W4 权重吞吐为 W8 的 2×）：INT8 稠密 ≈ 200/2.07 ≈ 97T；② **INT8 2:4 稀疏**：稠密 INT8 ≈ 200/2 = 100T。两者都指向 **INT8 稠密分母 ≈97–100T**；官方中文口径为 A8W4（未公开声明稀疏）。本报告后续：**A8W8 网络（FSR4 int8 权重）以 INT8 稠密 ≈97T 为分母，200T 仅作 A8W4/稀疏口径上限**。**实测单算子峰值 1.75 TMAC/s = 3.5 TOPS（1530/等效）仅达 200T 的 1.75%、INT8 97T 的 3.6%**——xnnl conv kernel 本身远未打满硬件（详见 §0.1、§3.6）。

### 1.3 能效、频率与岚图（本机实测 + 官方）

- 官方能效口径：O3 中低负载（覆盖约 80% 日常使用）功耗比 O1 降 25%；GPU 同性能功耗降 64%；端侧 AI 推理较主流旗舰 SoC 快 45%；5G 综合功耗 -20%（都是厂商实验室口径，非第三方能效曲线）。来源：品玩、界面、Notebookcheck。
- 本机实测 devfreq（2026-12-16 晚）：`/sys/class/devfreq/npu_freq/` avail 频点 **440/620/850/1094/1280/1530 MHz**（governor `npu_freq_qos`）——所谓“6 个”是频点不是核数；UMD `CheckLaunchConfig` 硬编码只允许 **CU 1..4**（CU=0/5..8 launch 失败），与官方 **4 核 NPU** 一致，**4 核可配**。空闲/短突发 440 MHz；持续 spin mode0 会自升 850 MHz（V4 全图仍 ~33.5 ms，接近 440 档）；调用 **`midaDeviceSetDefaultPerformance(5)`** 或 root 写 `/dev/npu_freq_qos_min` 可达 1530 等效（V4 全图 20.5–22.7 ms，golden 逐位一致，见 §0.1）。
- 频率换算（推算 + 实测）：若 200 TOPS 对应 1530 MHz，则 440 MHz 线性约 57.5 TOPS；但实测 V4 全图 440 ambient 34.1–35.1 ms vs 1530 hold 21.4–21.8 ms（~1.6×，非 3.48×）——440 档受访存/调度支配；`performance_level=5` 可把 440 环境直接拉到 20.5–22.7 ms（等效 1530）。**报告 ms 时必须带频率 + performance_level + CU。**

### 1.4 竞品 NPU/GPU 口径对照【已证实/标注来源】

| 平台 / 年份 | NPU 或 AI 峰值口径 | 备注/来源 |
|---|---|---|
| **玄戒 O3（2026-08）** | **200 TOPS @ A8W4；INT8 推算 ≈97T；Vector 3.13 TFLOPS；4 核**；GPU NX 36T；CPU SME2 3.5T | 见 §1.2；Notebookcheck 规格页写 “200 INT8 TOPS”；A8W4 与 INT8 的两种写法并存【待核实】 |
| 玄戒 O1（2025-05） | 6 核 NPU，44 TOPS INT8，10MB 缓存，芯原 IP | 芯智讯 <https://www.icsmart.cn/92326/>、<https://www.icsmart.cn/92236/> |
| 骁龙 8 Elite Gen 5（SD8850-AC，2025-09-25） | 官方未公开 TOPS；Hexagon NPU 12 标量+8 向量+1 张量核；AI 性能 +37%；支持 INT2/FP8；NPU 功耗 -16% | 快科技 2025-09-25 <https://m.mydrivers.com/newsview/1076752.html>；第三方口径 80–100 TOPS（36kr 2025-12 称 Gen4=80T、Gen5=100T，但高通不公开宣传）【待核实】 |
| 骁龙 8 Elite Extreme Gen 6（SM8975，2026-09） | 本机 DroidDeck 所用 Red Magic 12 Pro 的芯片；NPU 峰值官方未找到可靠 TOPS 数字；5GHz CPU、16MB Oryon Flex Cache | RedMagic 官网、Android Authority 2026-11-04 <https://www.androidauthority.com/snapdragon-elite-gen-6-phone-test-3730103/>【峰值待核实】 |
| 天玑 9500（2025-09） | NPU 990，**100 TOPS**（Counterpoint/CNMO 口径）；双 NPU（NPU 990 + 另一核）设计，GenAI Engine 2.0 | Counterpoint 2025-09-22；CNMO 2026-12 称 100 TOPS |
| 天玑 9600 Pro（2026） | NPU 1090；AI-Benchmark AI Score 22631（天玑 9600M NPU 990 为 18306） | AI-Benchmark 搜索榜单（via 搜索片段；O3 未收录） |
| Apple A19 Pro（2025-09） | 16 核 Neural Engine，**35 TOPS**（Wikipedia 引 Apple；A19 同 NE） | 与 A18 Pro 35 TOPS 同级；芯智讯 2025-05 亦以 A18 Pro 35T 作对比 |
| PS5 Pro（2024-11） | **300 TOPS INT8 目标**；15MB WGP 向量寄存器（200 TB/s 带宽）+ 44 条新 shader 指令，PSSR = 前处理 + 轻量 CNN + 后处理；因 GDDR6 带宽不足选择在定制 RDNA 的着色器核/缓存上实现而非独立 NPU | IT 之家 2024-12-20（转 Sony 技术说明）<https://www.163.com/dy/article/JJS75GQA0511B8LM.html>；PSSR 的 ML 由 GPU 而非独立 NPU 完成 |
| RX 9070 XT（RDNA4，2025-03） | INT8 matrix **389 TOPS**（FP8 389 TFLOPS、FP16 195 TFLOPS、FP32 48.7 TFLOPS、INT4 779 TOPS、稀疏 INT8 779 TOPS、稀疏 INT4 1557 TOPS）；64 CU、2970MHz boost、128 AI 加速器、TBP 304W；FSR4 使用 FP8 WMMA | AMD 官方规格页 <https://www.amd.com/en/products/graphics/desktops/radeon/9000-series/amd-radeon-rx-9070xt.html>（§1.4 表）；超能网 2025-02-28 <https://m.expreview.com/98535.html>（RDNA4 AI 加速器每 CU INT8 稀疏吞吐为 RDNA3 的 8 倍、FSR4 用 FP8 WMMA） |
| RX 6700（≈Xbox Series X 级别） | 无 INT8 矩阵加速（需回退 FP16 模拟）；XSX 的矩阵 INT8 吞吐常引 ~97 TOPS | gamegpu 2026-10/11 测试；XSX 峰值口径【待核实】 |

> 说明：TOPS 各家口径不一（稠密/稀疏、INT8/INT4/FP8、是否含稀疏、是否只算张量核），**跨厂商只应比“同一模型同一分辨率下的实测 ms/帧”与“有效 TOPS”**，不要直接比宣传 TOPS。

### 1.5 竞品实测利用率证据（为什么“小网络达不到峰值”）

- DroidDeck（<https://github.com/droid-deck/droiddeck>，GPL-3.0；Vulkan layer 把 Windows 游戏的 FSR4/FSR3/FSR2/DLSS/XeSS 调用转 Adreno GPU 或 Hexagon NPU via QNN；FSR4.1.2 Lite INT8 15 conv 与 FSR4.1.1 Full）：
  - Red Magic 12 Pro（SM8975，HTP V85，无 root，厂商 QNN）：XeSS SDK demo 960×540→1080p，**FSR4.1.2 Lite on NPU = 1.3–1.6 ms/帧**（比 GPU 跑 Lite 少 2–2.5 ms GPU 时间）；FSR 4.0 on NPU 3.5–3.7 ms；XeSS 3 = 10 ms；图编译 ~2 s 后走 cache。（`artifacts/web/market/dd_docs_progress-log.md`；抓取 2026-12-16）
  - 若按 5.5 GMAC/帧 → 11 GOP / 1.45 ms ≈ **7.6 TOPS 有效**（6.9–8.5 TOPS 区间）。即使 SM8975 NPU 峰值按 100T 量级粗算，也只有 **~7–8% 利用率**；且这只是“纯 NPU 图”的时间。
  - 游戏内（GPU 96–99% 满载，Hi-Fi RUSH 795×360→1590×720）：FSR3.1 GPU 3.0 ms；XeSS3 11.0 ms；SGSR2 1.4 ms；Lite GPU 9.8 ms；**Lite NPU async 5.9 ms（GPU 6.6 ms，帧率 ~57）**；Full GPU 36.1 ms；Full NPU async 6.4 ms（GPU 6.3 ms，帧率 ~53–56，sync 时 ~48–52）—— NPU 有优势但远非“免费”，且 async 调度/同步仍会拖帧（Cyberpunk 1590×720 下 Full NPU 每帧多 ~18 ms，状态显示 GPU 8.2 + NPU 6.2 ms）。
  - 掌机 AYN Odin 3 Portal（852×479/480→720p）：NPU ~5.6 ms，GPU share 3.8–3.9 ms vs 全 GPU 5.8–6.5 ms。
  - GameNative 1.4.2-prerelease（Android Authority 2026-12-04 <https://www.androidauthority.com/gamenative-anticheat-fsr-upscaling-3742912/>）：拦截 DLSS/XeSS/FSR 调用，提供 NPU 版 FSR 4.1 Lite、FSR 4.0（仅 Snapdragon Hexagon）与 GPU 版 FSR4.1 Lite/FSR3.1/XeSS3 DP4a/SGSR2；基于 Winlator NeuralScale fork。
- 主机实测（gamegpu 2026-11-08 <https://en.gamegpu.com/news/zhelezo/pssr-2-0-na-playstation-5-pro-v-4k-okazalsya-bystree-full-fsr-4-na-xbox-series-x-pochti-v-dva-raza>）：纯 GPU 计算时间，升采样到 **2160p / 1440p / 1080p**：
  - PS5 Pro + PSSR 2.0：**2.0 ms（2160p）/ 1.1 ms（1440p）**（原文归为 Full FSR4 INT8 档）。
  - Xbox Series X + Full FSR4 INT8：3.86 ms / 1.95 ms；Lite FSR4 INT8：2.75 ms / 1.29 ms。
  - Xbox Series S：Full INT8 5.2 ms（1440p）/ 2.9 ms（1080p）；Lite INT8 3.4 / 1.9 ms。
  - PS5 基础版（无 INT8，FP16）：Lite FP16 4.4 ms（2160p）/ 1.8 ms（1440p）。
  - 反推：PS5 Pro 2160p（≈4× 1080p 工作量）2.0 ms → 44 GOP/2 ms ≈ 22 TOPS 有效；/300T ≈ **7.3%**。
- gamegpu 2026-10-25（<https://gamegpu.com/news/zhelezo/pssr-2-na-ps5-pro-obrabatyvaet-kadr-v-4k-za-2-ms-protiv-4-4-ms-u-qssr>）：PS5 Pro PSSR2 1080p→4K ≈2 ms（约 12% 帧预算）；PS5 基础版 QSSR ≈4.4 ms；FSR4 INT8 on RX 6700 ≈5.4 ms；**RX 9070 XT FP8 4K ≈1.3 ms；540p→1080p ≈0.35 ms**；ROG Xbox Ally X Lite INT8 ≈3 ms。
- 桌面 GPU：Osvaldo Pinali Doederlein 用 FFX SDK 2.0 demo 在 RX 9070 XT 测 FSR 3.1.5 = 290 fps / 0.51 ms vs FSR 4.0.2 = 276 fps / **0.70 ms**（+37%）；RTX 5080 + FSR3.1.5 = 356 fps（gamegpu 2025-08-25 <https://gamegpu.com/news/zhelezo/fsr-4-0-2-snizhaet-proizvoditelnost-na-37-po-sravneniyu-s-fsr-3-1-5-v-svezhikh-testakh>、vgtimes 2025-08-26；文中未写明测试分辨率）。
- 第三方 upscaler 逐项开销（LostOdysseyRecomp 笔记，1080p 输出、RTX 5080，2026-10-15 <https://github.com/freefrank/LostOdysseyRecomp/blob/main/docs/notes/graphics-options-cost-1080p-2026-10-15.md>）：1280×720→1920×1080：**DLSS Quality GPU +0.83 ms（帧间隔 +1.11 ms）；FSR Quality GPU +0.38 ms（帧间隔 +1.20 ms）**；DLSS Performance GPU +0.53 ms；DLSS Balanced 0.71 ms；DLAA +2.13 ms；XeSS 1080p 各档 GPU +0.60–1.49 ms / 帧间隔 +1.0–1.3 ms。**注意**：帧间隔增量远大于 GPU 增量（CPU/render thread 同步开销），说明即便桌面端也不是“算完就完”，小网络尤其受同步/提交延迟支配。

---

## 2. 市面 FSR4 / 神经超分可比性能口径汇总

| 平台/方案 | 分辨率（输入→输出） | 精度/模型 | 单帧耗时 | 有效算力（按 11/44 GOP 推算） | 峰值口径/利用率 | 来源/日期 |
|---|---|---|---|---|---|---|
| RX 9070 XT + FSR4 | 540p→1080p | FP8/INT8 | **0.35 ms** | 11 GOP/0.35ms ≈ 31.4 TOPS | 389 TOPS INT8/FP8 → ≈8.1% | gamegpu 2026-10-25 |
| RX 9070 XT + FSR4 | 1080p→4K | FP8 | **1.3 ms** | 44 GOP/1.3ms ≈ 33.8 TOPS | 389 TFLOPS FP8 → ≈8.7% | 同上 |
| PS5 Pro + PSSR 2.0 | 1080p→4K | INT8（Full 档） | **2.0 ms** | 44 GOP/2.0ms ≈ 22 TOPS | 300 TOPS INT8（官方目标）→ ≈7.3% | gamegpu 2026-11-08 |
| Xbox Series X + Full FSR4 | 1080p→4K | INT8 | **3.86 ms** | 44 GOP/3.86ms ≈ 11.4 TOPS | XSX INT8 ~97T（待核实）→ ≈11.8% | 同上 |
| PS5 基础版（Lite/QSSR） | 1080p→4K | FP16 | 4.4 ms | — | 无 INT8，需 FP16 模拟 | 同上 |
| RX 6700 + FSR4 | 1080p→4K | INT8 | ≈5.4 ms | ≈8.1 TOPS | — | gamegpu 2026-10-25 |
| ROG Xbox Ally X + Lite | 540p→1080p | INT8 | ≈3 ms | ≈3.7 TOPS | — | gamegpu 2026-10-25 |
| 骁龙 SM8975（Red Magic 12 Pro HTP）DroidDeck FSR4.1.2 Lite | 960×540→1080p | INT8（15 conv） | **1.3–1.6 ms** | ≈6.9–8.5 TOPS | 峰值官方未公开 | DroidDeck progress-log（2026-12） |
| 骁龙 SM8975 DroidDeck FSR4.0 | 960×540→1080p | INT8 | 3.5–3.7 ms | — | 模型更大 | 同上 |
| 骁龙 SM8975 游戏内 Lite NPU async | 795×360→1590×720 | INT8 | NPU 5.9 ms / GPU 6.6 ms | — | GPU 96–99% 占用下 | 同上 |
| AYN Odin 3 Portal NPU | 852×480→720p | INT8 | ≈5.6 ms | — | 与 GPU 3.8–3.9 ms 对比 | 同上 |
| RTX 5080 + DLSS Quality | 1280×720→1080p | — | GPU **+0.83 ms**（帧间隔 +1.11） | — | — | LostOdysseyRecomp 2026-10-15 |
| RTX 5080 + FSR Quality | 1280×720→1080p | — | GPU **+0.38 ms**（帧间隔 +1.20） | — | — | 同上 |
| RTX 5080 + XeSS 3.0.2 | 960×540→1080p | — | 帧间隔 +1.1–1.2 ms（GPU +0.6–0.75） | — | — | 同上 |
| **本机 O3 NPU：V4 全图（2026-12-16 晚最新）** | 960×540→1080p | INT8（20 CONV 含 3 cast + 3 QUANT + 7 CONCAT + 1 GATHER；8.801 GMAC=17.6 GOP；640.3 MB 流量） | **NPU 段 20.6–22.2 ms**（440 CU4 + `SetDefaultPerformance(5)`；1530 hold CU4P5 19.8–21.5）；端到端 `frameloop_fg4` 10 帧 **44.5 ms**（GPU 顶频锁 1593：pre 11.1/npu 21.4/post 11.2），默认 57.2 ms | 8.801 GMAC/21.4 ms → **0.82–0.89 TOPS**（0.41–0.44 TMAC/s） | INT8 97T→**0.85–0.92%**；200T→**0.41–0.44%** | 本仓 `notes/o3-npu-perf-v4.md`、`o3-npu-v4-knobs.md`、lead frameloop_fg4，2026-12-16 晚 |
| **本机 O3 NPU：V5（28 ops）/ V6（~23–24 ops，在途）** | 同上 | INT8 / UINT8 近似 ReLU | V5：20 CONV+4 CONCAT+3 QUANT+1 GATHER（`xfg5` 已生成、性能待测）；V6 PSNR 80 dB+、在途 | 推算 V5 ≈17–19 ms、V6 ≈12–15 ms（节点边际外推） | — | 同上 |
| 本机 O3 NPU：早期 15conv Lite 分组路径（OpenMP 胶水）（旧） | 960×540→1080p | INT8 | 端到端 **45.2 ms**（20 帧平均；pre 13.6 / NPU 18.2 / post 12.6），≈22 fps；2 槽流水线 29.0 ms ≈34.5 fps；viewer 28.8 ms ≈33.5 fps | NPU 18.2 ms → ≈0.5 TOPS（5.5 GMAC） | 200T/97T → **0.25–0.55%** | 本仓 notes（2026-12-16） |
| 本机 O3 NPU：早期整网单子图 xfg2（旧） | 960×540→1080p | INT8 | 端到端 **87–90 ms**（NPU 71–72 / pre 6 / post 9.5），≈11 fps；60 帧均值 92.6 ms | NPU 71.5 ms → ≈0.15 TOPS（V4 口径 0.25） | 0.08–0.25% | 本仓 `notes/xnnl-fg2.md`（2026-12-16） |
| 本机 O3 NPU：早期 15conv+胶水裸进程（旧） | 960×540→1080p | INT8 | NPU 段 52.6–65.9 ms（launch+sync 22–28 + 胶水 29.7–37.9）；端到端各进程 ~29–38 ms | — | — | 本仓 `notes/fsr412-lite-perf.md` |

> 本机 V4 数字只计 launch+sync（不含 pre/post/胶水）；与 DroidDeck 的“纯 NPU 图 1.3–1.6 ms”同口径，对比时注意 V4 为 8.801 GMAC（含 3 个 cast + up-sum 合并，核心 15 conv 为 5.6 GMAC）。早期本机行保留作历史对照。`frameloop_fg4` 端到端含 pre/post（Vulkan 着色器），默认 57.2 ms 与 GPU 顶频 1593 的 44.5 ms 均 2026-12-16 实测、输出 bit-exact。
> **同口径换算**：DroidDeck 1.3–1.6 ms 对应 11 GOP/帧 → 7.6 TOPS 有效；本机 V4 同按 17.6 GOP/21.4 ms → 0.82 TOPS，差 ≈9×（若按 15-conv 核心 5.6 GMAC=11.2 GOP 估，本机约 0.52 TOPS，差 ≈14×）。

---

## 3. 5.5 GMAC/帧、200 TOPS 的理论下限与「应有水平」

### 3.1 计算下限（推算）

前提（lead 口径，来自本项目 15 conv INT8 + glue 的统计）：**5.5 GMAC/帧 = 11.0 GFLOP/帧**（1080p 输出，960×540 输入）。

| 硬件分母 | 0.055–0.113 ms 逻辑 | 说明 |
|---|---|---|
| 200 TOPS（A8W4，官方口径） | 11/200 = **0.055 ms** | 100% 峰值利用率，现实不可达 |
| ≈97 TOPS（INT8，按 O1 44T×2.2 推算） | 11/97 = **0.113 ms** | 我们当前 INT8 权重网络真正的分母【推算】 |
| 200 TOPS × 8% 利用率 | **0.69 ms** | ≈ 市面桌面/主机实现的 7–9% 利用率 |
| 200 TOPS × 2% 利用率 | 2.75 ms | — |
| ≈97 TOPS × 8% 利用率 | 1.42 ms | 与 DroidDeck 实测 1.3–1.6 ms 吻合 |
| 现在（15conv NPU 18.2–25 ms） | 0.3–0.6% | 距 8% 还有 13–27× |
| 现在（全图 NPU 71.5 ms） | 0.1–0.16% | 距 8% 还有 50–80× |

- 频率换算（推算）：200 TOPS 若在 1530 MHz 达成，440 MHz 时峰值 ≈57.5 TOPS；在 440 MHz 下限，11 GOP 的计算下限仍只有 0.19 ms（峰值），8% 利用率 → 2.4 ms。**所以低频率也不足以解释 70 ms**，主因仍是调度/胶水。
- 需求侧：60 fps = 0.66 TFLOP/s（200T 的 0.33%）；120 fps = 1.32 TFLOP/s（0.66%）。**这个网络对“峰值算力”的消耗几乎可以忽略，真正要吃的是每次 launch 的固定开销。**

**V4 全图（2026-12-16 晚实测口径：8.801 GMAC = 17.602 GOP，640.3 MB 流量，实测 20.6–22.2 ms @440+mode5）的下限分解（推算）：**

| 项 | 数值 | 说明 |
|---|---|---|
| 200T（A8W4）100% 利用率 | 17.6/200 = **0.088 ms** | 口径上限，不可达 |
| INT8 稠密 97T 100% | 17.6/97 = **0.181 ms** | A8W8 网络正确分母 |
| 200T @440 MHz 线性（57.5T） | 0.306 ms | 若 200T 在 1530 达成 |
| 实测 conv 峰值 3.5 TOPS（1.75 TMAC/s） | 17.6/3.5 = **5.0 ms** | 纯计算、100% kernel 效率 |
| 实测带宽 44 GB/s（cast 最高） | 640.3/44 = **14.5 ms** | 若全部流量走 44 GB/s 通路 |
| DDR 4 线程 31.2 GB/s | 640.3/31.2 = **20.5 ms** | **与实测 20.6–22.2 ms 高度吻合 → V4 当前是带宽/节点主导** |
| 市面 7–9% 利用率（200T 口径） | 1.10–1.4 ms | 向市面对齐的目标区间 |
| 当前实测有效（V4） | **0.82–0.89 TOPS**（0.41–0.44 TMAC/s） | 占 97T **0.85–0.92%**、200T **0.41–0.44%** |

> V4 的 8.801 GMAC 含 3 个 cast identity conv（1.60 GMAC）与 up-sum 拆分/合并（1.60 GMAC），核心 15-conv 为 5.60 GMAC（11.2 GOP）；对齐 DroidDeck 的 15-conv 口径时按 11.2 GOP 折算即可。

### 3.2 带宽下限（推算，需以实测带宽/缓存命中校正）

- 权重：FSR4 4.0.2 的 INT8 权重共 356 KB（本仓 `tools/fsr4/weights/`，78 个权重）；4.1.2 Lite 同量级（<1 MB）。每帧读一次：0.356 MB / 113.8 GB/s ≈ **0.003 ms**（可忽略；但若被逐节点反复从 DRAM 重读或未驻留 NPU SRAM，会被放大 100×+）。
- 激活（无融合/全 DRAM 往返时）：顶层 960×540×16 INT8 = **8.29 MB/特征图**；**2026-12-16 晚实测 V4 总流量 640.3 MB/帧**（31 节点、48 张量，比早先 150–250 MB 的粗估大 2.5–4×）→ 113.8 GB/s 理论上 **5.6 ms**，但实测有效通路只有 30–44 GB/s，因此实际 **14.5–21.4 ms**。→ 若架构要靠外部 DRAM 逐层搬运，带宽下限是 **毫秒级**，与 DroidDeck 实测 1.3–1.6 ms 差 10×；说明对方很大程度上靠 NPU 片上缓存/近存把激活留在片上。
- **2026-12-16 晚实测带宽校正**：V4 实际 640.3 MB / 21.4 ms = **29.9 GB/s**；单项实测 cast **44 GB/s**、QUANT **14–17 GB/s**、CONCAT **11–16 GB/s**、GATHER ~14 GB/s；DDR CPU memcpy 1 线程 17.6 GB/s、4 线程 31.2 GB/s（32 MB，读写合计）。→ **带宽下限不再是 1.3–2.2 ms，而是 640 MB/44 GB/s ≈14.5 ms（若全走实测最快通路）或 640/31.2 ≈20.5 ms（DDR 4 线程）**；要突破 14 ms 必须减少中间流量（更少节点/融合/cast 去除/片上驻留），而非只提单节点占比。
- 本机实测证据：frameloop v2 中 host 从 GPU 写过的 host-visible(uncached) 缓冲读 25 MB + 回写 25 MB 就多出 ~30 ms（`notes/fsr412-lite-frameloop.md`）——**访存路径/同步方式不对，带宽会直接变成几十毫秒**，这也是“200T 应有水平”落空的直接原因之一。
- O3 有 LPDDR6 113.8 GB/s 与 16MB SLC + NPU 近存（28MB 或 8MB，冲突见 §5）：若 NPU 图能原地驻留权重/激活，11 GOP 的带宽下限可压到 **<0.1 ms**；若每个节点都做一次 NPU↔host/DRAM 往返 + cache 同步，则按本机数据 100 节点 × 0.7 ms = **70 ms**。

### 3.3 调度/节点开销：为什么小网络受节点数支配

- **最新（V4，31 节点，2026-12-16 晚实测）**：solo 合计 35.8 ms（CONV 18.58 + QUANT 6.22 + CONCAT 9.85 + GATHER 1.17 @1530 各自 isolation）→ 全图 21.4 ms（图内重叠 ≈1.67×）。单节点 launch+sync 基线 **≈0.68 ms**；kinds 复制边际：CONV+barrier **0.31 ms/节点**、QUANT **1.47–1.56 ms**、CONCAT **0.89–1.01 ms**、GATHER **0.41–0.50 ms**。**31 节点 × ~0.7 ms ≈21.7 ms，与全图时间几乎相等 → 节点调度基线本身就是 V4 全图时间的主导项。**
- **带宽受限的节点**：3× QUANT（solo 6.2 ms，14–17 GB/s）+ 7× CONCAT（solo 9.8 ms，11–16 GB/s）+ 3× cast conv（INT8→HALF，solo 2.6 ms，44 GB/s）合计 18.6 ms，是全图 21.4 ms 的计算/访存主体；1×1 conv solo 0.76–1.13 ms（0.3–0.9 TMAC/s）同样是带宽受限而非算力（§0.1.A）；3×3 conv @16ch solo 0.68–0.94 ms（0.6–1.75 TMAC/s）已达本机峰值。
- **为什么小图打不满**：16 通道、540×960 的空间面积、每层权重仅 KB 级；conv planner 仅一个 `convSplitHW` 变体且 tiling 固定（128 KB 预算、不读任何旋钮），CU=4 与 PERF=5 已是上限；L2B/VA/FENCE/DMASplit/async/barrier/nop 均无收益，TimeStamp 会挂死。**结构性瓶颈 = 节点数 × 固定开销（~0.7 ms/节点）+ 中间张量带宽（640 MB/帧）+ 低效的 quant/concat/identity-cast 实现**，不是 TOPS。
- **与旧 xfg2 对比**：xfg2 44 节点 71–72 ms（含 12 gather，单节点 ~1.6 ms）→ V4 用单 gather + concat 合并把节点降到 31、时间 21.4 ms（~3.3× 加速）；按节点边际模型，V5（28 ops）≈17–19 ms、V6（~23–24 ops）≈12–15 ms（在途，§3.6）。旧 15conv 分组路径（10 次 launch + NEON 胶水）NPU 18–44 ms、端到端 29–45 ms（34.5 fps 流水线）已被 V4 端到端 44.5 ms（GPU 顶频 1593）追平/超越，但两者瓶颈不同（旧：launch+胶水；V4：节点基线+带宽）。
- 对照：桌面/主机单帧耗时里有 **1 次图提交 + 低延迟队列**；DroidDeck 的核心经验是“单图 + QNN 厂商编译器 + 一次 launch + 图缓存”，在 SM8975 上把同一 15-conv 网络做到 1.3–1.6 ms——**不是算子更快，而是没有几十次节点往返，且 QNN 对量化/concat/布局做了融合**。

### 3.4 「达到玄戒 O3 200T 应有水平」的可量化指标（2026-12-16 晚更新：分市面对齐线与本机现实线）

基准：FSR4.1.2 Lite 15 conv INT8，**960×540→1080p**；核心 5.60 GMAC（11.2 GOP），V4 含 cast/up-sum 合计 **8.801 GMAC（17.6 GOP）**，实测 20.6–22.2 ms @440 CU4+mode5（流量 640.3 MB）。

| 指标 | 理论绝对下限（V4 17.6 GOP） | 市面对齐线（冲刺/理想） | 本机现实可达（2026-12-16 证据；V6+优化推算） | 当前实测（V4） |
|---|---|---|---|---|
| NPU 段（launch+sync） | 0.088 ms（200T）/ 0.181 ms（97T）；实测 conv 峰 3.5T → 5.0 ms | **≤1.5–2 ms**（DroidDeck 同级；需 ≈7.3 TOPS 有效 = 实测 conv 峰的 2.1×） | **7–9 ms（主目标）；乐观 5–6 ms**（V6+concat/quant 带宽优化+零拷贝） | **20.6–22.2 ms**（440+mode5）；34.1–35.1 ms（mode0） |
| 端到端（pre+NPU+post） | 启动+交换 ~1–2 ms | **≤4–6 ms** | **18–25 ms（串行）；12–16 ms（pre/post 与 NPU 流水重叠）**；乐观 10–12 ms | 57.2 ms（默认）/ **44.5 ms**（GPU 顶频 1593） |
| 有效算力（按 17.6 GOP） | — | ≥7 TOPS（对齐 DroidDeck 15-conv 口径） | **2.0–2.5 TOPS（7–9 ms）；乐观 3.5 TOPS（5–6 ms）** | **0.82–0.89 TOPS** |
| 峰值利用率（INT8 97T 稠密） | — | ≥7% | **2.1–2.6%（乐观 3.6%）** | **0.85–0.92%** |
| 峰值利用率（200T A8W4/稀疏） | — | ≥3.5–5% | **1.0–1.3%（乐观 1.8%）** | **0.41–0.44%** |
| 调度/节点数 | 1 次图提交 | ≤2–4 子图/帧 | V5 28 节点 → V6 23–24 节点；目标 ≤20 节点、1 子图 | 31 节点/帧（20 CONV+3 QUANT+7 CONCAT+1 GATHER） |
| 频率/功耗 | — | 1530 等效并记录 | mode5（440 环境等效 1530）或 root hold 1530；**长时间稳定性/功耗/对其它进程影响未测** | 440 ambient，温度 npu-ss 29–38°C 无降频 |

- **为什么市面对齐线（≤1.5–2 ms）在本机不是“加把劲”就能到**：DroidDeck 1.3–1.6 ms 对应 15-conv/11 GOP 的 7.6 TOPS 有效；本机 xnnl **conv 实测峰值只有 3.5 TOPS**（1.75 TMAC/s），且 640 MB 流量在 44 GB/s 下下限即 14.5 ms。要 ≤1.5 ms 需同时：① 有效算力 ≥12 TOPS（实测峰 3.5×）；② 流量 ≤66 MB（当前 1/10）。这要求换内核/运行路径（W4A8+稀疏、片上驻留融合或 GPU NX 36T），不是调参可及。
- **“200T 应有的水平”不是 0.088 ms**：市面最好 ≈ 7–9% 峰值（PS5 Pro 7.3%、RX 9070 XT 8.1%）；200T 的 8% 对应 V4 ≈1.1 ms；本机当前 20.6–22.2 ms 是 200T 的 0.41–0.44%。**“应有水平”应写成“相对 97T 稠密峰值的 2–4%（近期）→ 5–8%（目标）”，而不是绝对 TOPS**；只拿 200T 当分母时注意分子网络是 INT8 权重（A8W8），200T 是 A8W4/稀疏口径（§1.2）。
- 功耗侧：官方 540p→1080p GPU 内联超分比原生 1080p 省 20% 功耗；NPU 路线整机功耗增量无数据，建议与频率/温度一起验收。

### 3.5 建议（按收益/确定性排序，2026-12-16 晚更新）

1. **开 `performance_level=5`（已完成可复现，最大单点收益）**：`midaDeviceSetDefaultPerformance(5, dev)`（或 launch config performance_level=5）让 440 MHz 环境的 V4 从 34.1–35.1 → 20.6–22.2 ms（-35%，golden 逐位一致）；目前 runtime 默认 `O3NPU_PERF=2`。**注意它是设备级全局状态**（写 [dev+0x174]+cmd 0x10，进程退出后仍生效），多进程共享需协调复位；长时间热/功耗副作用未测，建议初始化设 5、退出复位 0。
2. **锁 GPU 顶频/优化 pre/post（立即可得 -12.7 ms）**：`frameloop_fg4` 中 pre/post 受 GPU `gpufreq_top` 238.74 MHz 支配；固定 1593 MHz（core 仍 119 MHz）→ 57.2→44.5 ms（pre 17.6→11.1，post 16.8→11.2）。应用侧若不能 root 锁频，则需优化 pre/post shader/零拷贝/减少中间 RW，目标各 ≤8 ms、最好 ≤5 ms。
3. **砍节点/合图（最强杠杆）**：V4 31 节点（20 CONV+3 QUANT+7 CONCAT+1 GATHER）→ V5 28（4 CONCAT，省 ~3 ms）→ V6 23–24（UINT8 近似 ReLU，PSNR 80 dB+，在途）；继续把 quant 并进 conv epilogue、去 3 个 cast identity conv（1.6 GMAC + ~2.6 ms solo）、减少 up-sum 拆分（2 conv）、合并 concat（零拷贝/直接布局）→ 目标 ≤20 节点、1 子图。**节点数 × ~0.7 ms 是当前最大项**（31 节点 ≈21.7 ms）。
4. **修 quant/concat 带宽（11–17 → 44 GB/s）**：QUANT solo 6.2 ms、CONCAT solo 9.8 ms，合计 16.1 ms/35.8 ms（≈45%）；它们占 640 MB 流量的近一半。若融合/换 kernel 到 44 GB/s，可省 ~5–7 ms；至少消除 3 个 cast conv 的 HALF 中间量（INT8→HALF 翻倍：m1 49.8 MB/1.13 ms@44 GB/s）。
5. **CU/PERF/其它旋钮**：CU=4 最优（CU1 68 / CU2 38 / CU3 25 ms；CU=0、5..8 launch 失败）；PERF 0/1/2 无稳定差异；L2B/VA/FENCE/FLAT/DMASplit/async/barrier/nop 全部无收益；TimeStamp 会 10 s 超时、PerfNode 被拒——不要再花时间扫这些。
6. **精度/分母对齐**：FSR4.1.2 Lite 为 INT8 权重（A8W8），正确分母是 **INT8 稠密 ≈97T**（200T 是 A8W4/稀疏口径）；实测 kernel 峰值 3.5 TOPS 仅 97T 的 3.6%——**“200T 应有水平”在本机库上不能直接对标，先修内核/运行路径**。若未来 W4A8/W4A4 跑通且画质可接受，分母才可用 200T。
7. **多帧批处理/更大形状（中远期）**：V4 瓶颈是节点固定开销 + 小张量带宽；4–8 帧合批（沿 N/空间摊薄每帧调度，让 conv 进计算受限区；大 conv 512×512 实测 3.46 TOPS 仅略高于小图 3.5T 峰值——xnnl 库整体上限 ~3.5T，需厂商/手写 kernel 或 GPU NX）可减少每帧 0.7 ms×31 调度基线。真正逼近 200T 需：W4A8+稀疏（2–4×）× 大 C/batch（16→64–128ch 或 batch 8–16）× 片上驻留融合（640 MB→<50 MB）× 1530——**10×–200× 级别重构，不是帧内调优**。
8. **并行评估 GPU NX 内联**：G2-Ultra NX 8 个 NX 单元 **36T**，V4 17.6 GOP 下限 ≈0.49 ms（核心 15 conv 11.2 GOP ≈0.31 ms）；GPU 内联省去 2 次 NPU↔内存往返（官方称省 20% 功耗，540p→1080p、1080p→3.4K、60→120fps）。若 NPU 路线现实停在 7–9 ms，NX 是对标“200T 应有水平”的更可能落点；目前无公开 SDK/已验证 API（`notes/gpu-nx-analysis.md`、`notes/nx-sdk-setup.md`）。
9. **停止按“峰值 TOPS”做 KPI**：用“同模型同分辨率 ms/帧（带 freq/CU/PERF/模式）+ 有效 TOPS（GMAC/s 与 GOP/s 都写，注明 1 MAC=2 ops）+ 峰值利用率（注明分母 97T 或 200T）+ 节点数/子图数 + 功耗/温度”五项作为对比口径（§4）。

### 3.6 现实可达上限估算 & 逼近 200T 所需量级（2026-12-16 晚推算）

**NPU 段（V4 基线 20.6–22.2 ms，440+mode5）**：

| 步骤 | 节点变化 | 预计 NPU ms | 依据 |
|---|---|---|---|
| V4 实测 | 31 ops | 20.6–22.2 | 实测 |
| V5 | 28 ops（−3 CONCAT） | **17–19** | −3×~0.95 ms（20.6–22.2 减 2.6–3.2），其余不变（推算） |
| V6（UINT8 近似 ReLU） | ~23–24 ops | **12–15** | −4–5 节点（部分 quant/concat），PSNR 80 dB+ 在途（推算） |
| + concat/quant 带宽优化（11–17→44 GB/s，或融合/零拷贝） | −2~3 节点 | **7–9** | 省 ~4–6 ms（16.1 ms solo 带宽项的大半） |
| + 去 cast/去 up-sum/1 子图 + 1530 满速 | ≤20 ops | **5–6（乐观）** | 节点基线 ≤14 ms，流量 ~350 MB/44 GB/s ≈8 ms，需实测 |

**端到端**：V4 现 44.5 ms（GPU 顶频 1593：pre 11.1 + NPU 21.4 + post 11.2）。若 pre/post 优化到各 5–8 ms、NPU 7–9 ms：串行 ≈19–25 ms（40–53 fps）；pre/post 与 NPU 流水重叠（pre 下一帧/post 上一帧）：≈ max(GPU 10–16, NPU 7–9)+同步 → **12–16 ms（60–80 fps）**；乐观 **10–12 ms**（NPU 5–6 + pre/post 各 5 且流水）；主目标 **15–20 ms（50–67 fps）**。要 ≤4 ms 端到端，仅 NPU 段需 ≤2 ms，超出当前 xnnl 库实测上限（conv 3.5T、带宽 44 GB/s），需 GPU NX 或换内核/厂商支持。

**逼近 200T 的量级**：17.6 GOP 在 1 ms 内完成需 17.6 TOPS 有效（当前 0.82 TOPS 的 21×）；0.5 ms 需 35 TOPS（43×）；0.088 ms（200T 100%）需 200 TOPS（243×）。当前实测 conv 峰 3.5 TOPS（1530 等效）意味着**不换 kernel/算法，V4 纯计算下限就是 5.0 ms**；带宽下限（640 MB@44 GB/s）14.5 ms。进入 1–2 ms 必须同时：① 流量 ≤50–100 MB（全融合/片上驻留/无中间 HALF）；② 有效算力 ≥10–20 TOPS（W4A8+稀疏+更大 C/大 batch+高效 kernel）；③ 消除 0.7 ms 级 launch+sync（单图/异步）。对 16ch 的 FSR4 小网络，**“200T 应有水平”合理落点是 6–9 ms 量级（乐观 5–6；INT8 97T 的 2.0–3.0%、200T 的 1.0–1.5%）**；200T 的个位数 % 只有在大矩阵/LLM 或 GPU NX 36T 路径上有意义。**对照市面：DroidDeck 1.3–1.6 ms 是 7.6 TOPS 有效（≈97T 的 7.8%），不是 200T 的 8%；本机做到 5–6 ms 也只有 ~3 TOPS（97T 的 3%），要到 DroidDeck 同级需 7.6 TOPS——当前 xnnl conv 峰 3.5 TOPS 是硬约束。**

---

## 4. 对比表模板（本机实测 vs 峰值基准 vs 市面）

> 用法：每换一版优化/一个硬件填一行；外网数字必须带来源与日期；本机数字带 commit/日期/频率/温度/线程数。

### 4.1 主表（单帧延迟与利用率）

| 方案/设备 | 模型（#conv/#节点，GMAC/帧） | 输入→输出 | 精度（A/W） | 硬件峰值（口径） | NPU 段 ms | 端到端 ms（pre/NPU/post/胶水） | 有效算力 TOPS | 峰值利用率 | 调度次数/帧 | NPU 频率/温度/功耗 | 来源/日期 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **本机 O3：V4 全图（最新）** | FSR4.1.2 Lite 优化图（20 CONV+3 QUANT+7 CONCAT+1 GATHER；8.801 GMAC=17.6 GOP；640.3 MB） | 960×540→1080p | INT8（A8W8） | 200T A8W4/稀疏；INT8≈97T | **20.6–22.2**（440 CU4P5+mode5）；1530 hold 19.8–21.5 | **44.5**（GPU 顶频 1593：11.1/21.4/11.2）；默认 GPU 频 57.2（17.6/21.7/16.8）；bit-exact | **0.82–0.89** | **0.85–0.92%（97T）/ 0.41–0.44%（200T）** | 31 节点（节点边际 0.31–1.5 ms；launch+sync 基线 0.68 ms） | 440/1530 MHz，npu-ss 29–38°C 无降频；mode5 未做长稳/功耗 | 本仓 `notes/o3-npu-perf-v4.md`、`o3-npu-v4-knobs.md`、lead frameloop_fg4，2026-12-16 晚 |
| **本机 O3：V5（28 ops，待测）/ V6（~23–24 ops，在途）** | 同上（V5：20 CONV+4 CONCAT+3 QUANT+1 GATHER） | 同上 | INT8 | 同上 | V5 推算 **17–19**；V6 推算 **12–15** | 推算 **19–25（串行）/ 12–16（流水）** | 推算 2.0–2.5 | 推算 2.1–2.6%（97T） | 28 / ~23–24 | 待测 | 本文 §3.6 推算 |
| 本机 O3：早期 15conv 分组+OpenMP 胶水（旧） | FSR4.1.2 Lite（15 conv，5.5 GMAC） | 960×540→1080p | INT8/INT8 | 200T A8W4；INT8≈97T | 18.2 | **45.2**（13.6/18.2/12.6）→22 fps；流水线 29.0→34.5 fps | ≈0.6（15-conv 口径；V4 口径 ~0.25） | 0.3–0.6% | 10 launch | 待补 | 本仓，2026-12-16 |
| 本机 O3：早期整网单子图 xfg2（旧） | 同上 | 同上 | INT8/INT8 | 同上 | 71–72 | **87–90**（6/71.5/9.5）→11 fps | ≈0.15 | 0.08–0.16% | 44 节点/1 子图 | 待补 | `notes/xnnl-fg2.md`，2026-12-16 |
| **本机 O3：单帧理论下限** | 同上 | 同上 | A8W4 / A8W8 | 200T / 97T | V4 17.6 GOP：**0.088 / 0.181**（15-conv 11.2 GOP：0.056 / 0.115） | — | — | 100% | 1 | — | 本表推算 |
| **本机 O3：目标（应有水平）** | 同上 | 同上 | INT8 权重（A8W8） | INT8 97T / 200T 参考 | **市面对齐 ≤1.5–2 ms；本机现实 7–9 ms（乐观 5–6 ms）** | **≤4–6 ms（市面对齐）；18–25 ms（串行）/12–16（流水）** | ≥7（对齐 DroidDeck）/ 2.0–2.5（现实） | ≥7%（97T）/ 2.1–2.6%（97T 现实上界） | ≤2–4 子图 / ≤20 节点 | 记录 freq+CU+PERF+温度 | 本文 §3.4 |
| 骁龙 SM8975（Red Magic 12 Pro）HTP | FSR4.1.2 Lite（15 conv INT8） | 960×540→1080p | INT8/INT8 | 官方未公开 | **1.3–1.6** | 纯 NPU 图（不计交换） | ≈7.6（6.9–8.5） | 未知峰值 | 单图（QNN） | 未记录 | DroidDeck progress-log，2026-12 |
| 骁龙 SM8975 HTP | FSR4.1.1 Full | 960×540→1080p | INT8 | 官方未公开 | 5.9–6.4（游戏内 async；GPU 6.3–6.6） | 帧率 53–57 vs GPU 21–22 | — | — | 单图 | — | 同上 |
| PS5 Pro + PSSR 2.0 | 主机神经超分（Full FSR4 档） | 1080p→4K | INT8 | 300 TOPS INT8（官方目标） | 2.0（纯 GPU 计算） | 2.0 | ≈22 | ≈7.3% | — | — | gamegpu 2026-11-08 |
| Xbox Series X + Full FSR4 | 同上 | 1080p→4K | INT8 | ~97T INT8（待核实） | 3.86 | 3.86 | ≈11.4 | ≈11.8%（按97T） | — | — | 同上 |
| RX 9070 XT + FSR4 | FSR4 | 540p→1080p | FP8/INT8 | 389 TOPS INT8 / 389 TFLOPS FP8 | 0.35 | 0.35 | ≈31.4 | ≈8.1% | — | — | gamegpu 2026-10-25 |
| RX 9070 XT + FSR4 | FSR4 | 1080p→4K | FP8 | 389 TFLOPS FP8 | 1.3 | 1.3 | ≈33.8 | ≈8.7% | — | — | 同上 |
| RTX 5080 + DLSS Quality | DLSS | 720p→1080p | — | — | GPU +0.83（帧间隔 +1.11） | — | — | — | — | — | LostOdysseyRecomp 2026-10-15 |
| RTX 5080 + FSR Quality | FSR | 720p→1080p | — | — | GPU +0.38（帧间隔 +1.20） | — | — | — | — | — | 同上 |
| ROG Ally X + FSR4 Lite | Lite | 540p→1080p | INT8 | — | ≈3 | 3 | ≈3.7 | — | — | — | gamegpu 2026-10-25 |

### 4.2 计算/带宽下限对照（O3，1080p；V4 = 17.6 GOP / 640.3 MB，旧口径 = 5.5 GMAC / 150–250 MB 粗估）

| 项 | 计算下限（ms） | 带宽下限（ms，假设无片上复用） | 实测/目标（ms） | 结论 |
|---|---|---|---|---|
| V4 200T A8W4 绝对下限 | 0.088 | 权重 <0.02 + 激活 640.3 MB/113.8 GB/s = **5.6**（理论）；实测通路 44 GB/s → **14.5** | 20.6–22.2（440+mode5） | 计算可忽略，瓶颈在流量与节点 |
| V4 INT8 97T 绝对下限 | 0.181 | 同上 | 同上 | 同上 |
| V4 实测 conv 峰 3.5 TOPS | 17.6/3.5 = **5.0** | — | — | 不换内核的纯计算下限 |
| V4 实测有效带宽 29.9 GB/s（640.3 MB/21.4 ms） | — | 640.3/31.2（DDR 4t）= **20.5** | 与实测 20.6–22.2 吻合 | **V4 当前是带宽/节点主导** |
| 旧 15-conv 口径（11.2 GOP） | 200T 0.056 / 97T 0.115 | 150–250 MB/113.8 = 1.3–2.2（旧估偏小；实测 V4 流量 640 MB） | 18–72（旧本机） | 旧估偏小，实际见 V4 行 |
| 市面 7–9% 利用率 | 0.7–1.4（200T）/ 1.1–1.4（97T） | — | DroidDeck 1.3–1.6（7.6 TOPS） | 合理目标区间（需流量 ≤50–100 MB 才可达） |
| 本机 V4 现实可达（推算） | 7–9 ms NPU（乐观 5–6） | 需 concat/quant 修到 44 GB/s、流量 ≤350–400 MB | 端到端 18–25（串行）/ 12–16（流水） | §3.6 |

---

## 5. 未解问题 / 口径冲突 / 待核实

1. **NPU 核数（2026-12-16 晚已核对）**：官方与多家中文媒体一致写 **4 核低功耗 NPU**；本机 devfreq 的“6 个”是**频点**（440/620/850/1094/1280/1530 MHz）不是核数；UMD `CheckLaunchConfig` 硬编码只允许 **CU 1..4**（CU=0/5..8 launch 失败），与 4 核一致。**不要再称 6 核 NPU。**
2. **200 TOPS @ A8W4 还是 INT8**：小米沟通会中文口径是 **A8W4**（爱集微/界面）；Notebookcheck 规格页写 “200 INT8 TOPS”；芯智讯称 INT8 是 O1 的 2.2 倍（≈97T）。本报告采用：**200T = A8W4/稀疏口径；INT8 稠密 ≈97T**（§1.2）。真机 200T 对应的实际频点/稠密 INT8 峰值仍未直接读出（本机只能测到 lib/UMD 侧 conv 峰 3.5 TOPS）。
3. **NPU 缓存/近存**：28MB L2 + 16MB SLC 共享（芯智讯/品玩）vs 8MB 专用缓存（Notebookcheck）；需查 O3 官方白皮书/芯片架构图。
4. **频率对应**：官方未公布 200 TOPS 对应频率；本机 devfreq 频点 440/620/850/1094/1280/1530 MHz，440 ambient 短测无降频（npu-ss 29–38°C）；mode5 时 6/10 采样 1530。**200T 是否在 1530 MHz 达成、长时负载是否降频仍未确认。**
5. **5.5 GMAC/帧 的精确分解**：lead 口径，未在公开资料或本仓库独立复核；若要对外发布，建议用 `tools/fsr4`/DroidDeck 的 15-conv 统计重新核算，并注明是 4.1.2 Lite INT8。
6. **QS​​RR/PSSR2/FSR4 的“Full/Lite”模型是否同构**：主机测试（gamegpu）的 Full/Lite 与本机 15-conv Lite 未必完全同模型，表内 4K 4× 外推是近似（`1080p→4K` 约 4× 像素）；跨平台对比只作数量级参考。
7. **骁龙 SM8975 的 NPU 峰值 TOPS** 未找到官方数字；DroidDeck 行只填“有效 TOPS/耗时”，不填利用率。
8. **UE/主机 TOPS 利用率**：PS5 Pro 300 TOPS 为 2024 年官方目标口径；XSX INT8 ~97T 为社区常引数字，均未找到官方最新确认；表中利用率标“≈/待核实”。
9. **DroidDeck 是否把 FSR4.1.2 Lite 的胶水/交换计入 1.3–1.6 ms**：其 progress-log 写的是 FSR 4 Lite “1.3–1.6 ms/frame”（XeSS SDK demo），未见是否含交换；对比本机 NPU 段（18–72 ms）时已注明只比纯 NPU 图，但严格说仍可能口径不同（DroidDeck 可能有零拷贝/单图）。建议后续在 SM8975 上或看其 log 确认。
10. **本机“200T 应有水平”的验收还缺功耗/温升数据**（当前只有 ms 与频点入口），需补 devfreq/温度/整机功耗采样；以及需要明确是否以“纯 NPU 段”还是“端到端帧”为 KPI。
11. **度量口径笔误（2026-12-16 晚更正）**：`notes/o3-npu-perf-v4.md` §7 把 `8.801 GMAC/21.4 ms` 写成 “411.3 GMAC/s = 822.54 TOPS（vs 200T 411%）”，实为 **0.4113 TMAC/s = 0.8225 TOPS**（0.41% of 200T）；lead 消息中的 “0.85 TMAC/s = 1.7 TOPS” 是重复把 GOP 当 GMAC 再 ×2，正确为 **0.82–0.89 TOPS**（读 20.6 ms 时 0.854 TOPS；0.41–0.44 TMAC/s）。对外只用后者。
12. **V4/V5/V6 状态**：V5（28 ops：20 CONV+4 CONCAT+3 QUANT+1 GATHER）计划已生成（`tools/npu/out/xfg5/fg5_540x960.json`，23:14），**性能未测**；V6（UINT8 近似 ReLU，~23–24 ops，PSNR 80 dB+）在途。§3.6 的 7–9 ms/5–6 ms 为节点边际外推，非实测。
13. **xnnl 库上限**：大 conv（512×512 256→256 1×1）实测 3.46 TOPS@440，与小图 3.5 TOPS 峰值几乎相同 → **3.5 TOPS 不是小图 tiling 问题，而是 xnnl conv kernel/库的上限**；距 200T 差 57×、距 97T 差 28×。要达到 DroidDeck 级（≥7.6 TOPS）必须换 kernel（W4A8/稀疏/手写）或走 GPU NX 36T，不在本仓库调参能力内。
14. **frameloop_fg4 数据来源**：截止 2026-12-16 23:20 该实测仅在 lead 消息中（默认 GPU 238.74 MHz→57.2 ms；锁 gpufreq_top 1593 MHz→44.5 ms，core 仍 119 MHz），未在 `notes/` 落盘；写入本笔记时已注明出处为 lead/ops-graph 2026-12-16 晚。pre/post 为 GPU-bound，优化前需先确认 GPU 频点策略（应用侧无 root 能否拉频）。
15. **mode5 副作用**：`midaDeviceSetDefaultPerformance(5)` 是设备级全局状态（写 [dev+0x174]、cmd 0x10，进程退出后仍生效）；长时间热/功耗、对其它进程（相机/GPU/系统负载）的影响未测。验收时应固定在 mode5 并记录温度，同时验证退出时复位 0。

---

## 6. 参考链接（抓取日期均为 2026-12-16）

**玄戒 O3 / O1（厂商口径与报道）**
- Notebookcheck（2026-08-24）：<https://www.notebookcheck.net/Xiaomi-launches-XRing-O3-claims-it-is-the-fastest-smartphone-SoC-with-an-AnTuTu-score-of-over-5-million.1376668.0.html>
- 品玩（2026-08-25）：<https://www.pingwest.com/a/316722>
- 界面新闻（2026-08-24）：<https://www.163.com/dy/article/L53SF8O40534A4SC.html>、<https://www.163.com/dy/article/L545S89G0534A4SC.html>
- 星岛（转界面）：<https://www.stnn.cc/detail/6a8beb3e4b8562665bc45c5d.html>
- 新浪（2026-08-24）：<https://finance.sina.cn/2026-08-24/detail-inipmhfp0031892.d.html>
- 泡泡网（2026-08-24）：<https://www.pcpop.com/article/6947345.shtml>
- 太平洋电脑网（2026-08-24）：<https://news.pconline.com.cn/2180/21808314.html>
- 爱集微（seccw 转载，2026-08-25）：<http://wap.seccw.com/Document/detail/id/49326.html>
- eet-china（2026-08，转爱集微/O1 对比）：<https://www.eet-china.com/mp/a519961.html>
- 芯智讯 O1（2025-05-25）：<https://www.icsmart.cn/92326/>；芯智讯 O1（2025-05-22）：<https://www.icsmart.cn/92236/>
- 经济网 O1（2025-05-23）：<https://www.ceweekly.cn/company/2025/0523/474101.html>
- 快速科技（骁龙 8 Elite Gen 5，2025-09-25）：<https://m.mydrivers.com/newsview/1076752.html>
- Android Authority（Red Magic 12 Pro / SM8975，2026-11-04）：<https://www.androidauthority.com/snapdragon-elite-gen-6-phone-test-3730103/>

**市面 FSR4/神经超分性能**
- gamegpu FSR 4.0.2 0.70ms（2025-08-25）：<https://gamegpu.com/news/zhelezo/fsr-4-0-2-snizhaet-proizvoditelnost-na-37-po-sravneniyu-s-fsr-3-1-5-v-svezhikh-testakh>
- vgtimes（2025-08-26，FFX SDK 2.0 demo 数据，转 Osvaldo Pinali Doederlein）：<https://vgtimes.com/tech-and-hardware/132290-amds-fsr-4-boosts-image-detail-but-comes-with-a-small-performance-hit-vs-fsr-3.html>
- gamegpu PS5 Pro/XSX/XSS FSR4 与 PSSR2 延迟（2026-11-08）：<https://en.gamegpu.com/news/zhelezo/pssr-2-0-na-playstation-5-pro-v-4k-okazalsya-bystree-full-fsr-4-na-xbox-series-x-pochti-v-dva-raza>
- gamegpu PS5 Pro 2ms / XSX 参考 RX 6700 / RX 9070 XT 时间（2026-10-25）：<https://gamegpu.com/news/zhelezo/pssr-2-na-ps5-pro-obrabatyvaet-kadr-v-4k-za-2-ms-protiv-4-4-ms-u-qssr>
- DroidDeck：<https://github.com/droid-deck/droiddeck>（缓存：`artifacts/web/market/dd_docs_progress-log.md`、`dd_tools_upscale_layer_README.md`、`dd_README.md`）
- Android Authority GameNative（2026-12-04）：<https://www.androidauthority.com/gamenative-anticheat-fsr-upscaling-3742912/>
- LostOdysseyRecomp 1080p 图形选项成本（2026-10-15）：<https://github.com/freefrank/LostOdysseyRecomp/blob/main/docs/notes/graphics-options-cost-1080p-2026-10-15.md>
- AMD RX 9070 XT 规格页（INT8 389 TOPS、128 AI 加速器等）：<https://www.amd.com/en/products/graphics/desktops/radeon/9000-series/amd-radeon-rx-9070xt.html>
- 超能网（RX 9070 系列发布，RDNA4 FP8 WMMA 用于 FSR4，2025-02-28）：<https://m.expreview.com/98535.html>
- IT 之家（PS5 Pro PSSR 300 TOPS/15MB WGP 向量寄存器/44 条新 shader 指令说明，2024-12-20，网易转载）：<https://www.163.com/dy/article/JJS75GQA0511B8LM.html>

**本机实测（本仓库）**
- `notes/fsr412-lite-perf.md`、`notes/fsr412-lite-frameloop.md`、`notes/xnnl-fg2.md`、`notes/fsr412-lite-demo.md`、`notes/fsr412-lite-viewer.md`、`notes/fsr4-frontend.md`（2026-12-16）
- **2026-12-16 晚更新**：`notes/o3-npu-perf-v4.md`（V4 20.6–22.2 ms、31 ops、640.3 MB、8.801 GMAC、golden bit-exact）、`notes/o3-npu-v4-knobs.md`（CU/PERF/频点/mode5）、`notes/o3-npu-perf-profile.md`（单算子/带宽/DDR）、`notes/o3-npu-graph-minimization.md`；`tools/npu/out/xfg4/fg4_540x960.json`、`tools/npu/out/xfg5/fg5_540x960.json`（V5 计划）；lead/ops-graph frameloop_fg4 10 帧实测（消息记录，未落 notes）。
- 缓存：`artifacts/web/market/`（DroidDeck 文档）。
