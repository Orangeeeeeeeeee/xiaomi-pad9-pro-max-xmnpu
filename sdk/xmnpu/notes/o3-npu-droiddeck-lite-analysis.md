# DroidDeck FSR4.1.2 Lite 实现与性能口径分析（对比玄戒 O3）

日期：2026-12-16  
任务：`opt-droiddeck-lite`（tree=tree-7a47ad0a06ae8201）  
分析对象：Mac 仓库 `/Volumes/Data/Code/xiaomipad-build/droiddeck`（`origin=https://github.com/droid-deck/droiddeck.git`，HEAD `1de1397` “DroidDeck 0.8.0085 baseline”，branch `main`；相关源码均由该 commit 跟踪）  
本机/工作区证据副本：`artifacts/mac-analysis/mac-repo/fsr4/`、`artifacts/mac/fsr4_assets/fsr412_lite/`、`artifacts/web/market/dd_docs_progress-log.md`

---

## 0. TL;DR（先给结论）

1. **DroidDeck 的 “FSR4.1.2 Lite” 就是 AMD 官方 FidelityFX SDK v2.4.0 的 FSR 4.1.2 Lite 15-conv INT8 网络**，不是自研替代模型：权重从 AMD 官方 `weights.bin`（27,392 B）与 `0002/0005/0007.comp` 中提取，`pack_fsr412_lite_weights.py` 的 docstring 明确写 “Pack genuine AMD FidelityFX SDK v2.4.0 FSR 4.1.2 Lite INT8 weights & QNN HTP op graph”。实际 NPU 执行的是一个 **33 op / 64 tensor 的 QNN HTP 异构量化图**，其中 **15 个 CONV2D**；这只是 AMD Lite 的核心网络，GPU 侧 pre/ K1 / K2 不在此图内。
2. **精确规模（解析 `fsr412_lite_zc_s8.wpack`）**：核心输入/输出 `[1, 540, 960, 16]` S8（zero-copy 图带 1px halo，实际 `[1, 542, 962, 16]`，scale=1.0 / 2.0），中间在 480×270 上跑；**15 个 conv 合计 3.915 GMAC = 7.830 GOP/帧**（不是 5.5–5.6 GMAC；后者是我们 V4 融合改造后 15 核 conv 的 MAC 数）。**权重 8-bit（int8）**，15 个权重 tensor 共 20,224 B；偏置 int32 共 448 个（1,792 B）；按原网络去重约 **19,200 int8 权重 + 384 个 bias ≈ 1.96 万参数**（`weights.bin` 本身 27,392 B，包含不止 NPU conv 的 initializer）。输入输出是 **16 通道 int8**，中间层最大 32/64 通道（不是全程 16ch）。
3. **“1.3–1.6 ms/帧” 出处**：只找到 DroidDeck 仓库 `docs/progress-log.md:288-300`（2026-12-04，`feat/neural-upscaler`，Red Magic 12 Pro，SM8975，HTP V85，DroidDeck-Bionic r104）这一条开发日志；**不是 README/Release 的正式性能规格**。原文：
   > XeSS SDK demos (DX12, Vulkan), 960x540 to 1080p: FSR 4 Lite on the NPU = NPU 1.3-1.6 ms per frame and 2-2.5 ms less GPU time than FSR 4 Lite on the GPU, picture correct; FSR 4.0 on the NPU (3.5-3.7 ms), XeSS 3 (10 ms) ... NPU graph compiles on the phone in about 2 s and loads from cache after.
   这是 **NPU 图执行时间**：代码里即状态文件 `htp_us`（`fsr4_layer.c:822`），来自 `fsr412_lite.c:771-776` 用 `mono_ms()` 包住 `QnnGraph_execute()`（`fsr4_qnn.c:2114-2126`）的墙上时间；**不含** GPU prepass、K1/K2、RCAS 与 CPU staging，也不是整帧 1080p 的端到端耗时。
4. **同机后续数据说明 1.3–1.6 ms 是 demo/最佳情况**：同一手机同一分支在 12-05 的游戏内实测量级是 **Lite NPU 5.0+4.9 ms**（新 DLL 测试）与 Hi-Fi RUSH **NPU 5.9 ms**（`docs/progress-log.md:121-123,186-187`）；AYN Odin 3 上 NPU ~5.6 ms。因此做市面对比时不能把 1.3–1.6 ms 当成常态；需同时标注 5–6 ms 的游戏内数据与测试场景。
5. **折算有效算力**：3.915 GMAC / 1.3–1.6 ms = **2.45–3.01 TMAC/s = 4.9–6.0 TOPS**（按 1.45 ms 中点约 2.70 TMAC/s = 5.4 TOPS）。此前市场笔记把 15-conv 记成 5.5 GMAC，从而写成 7.6 TOPS；按真实 wpack 应修正为 4.9–6.0 TOPS。
6. **与 O3 同口径对比（修正量纲）**：O3 V4 全图 8.801 GMAC/帧、31 ops、640.3 MB 流量，在 440 MHz ambient + CU4 + `midaDeviceSetDefaultPerformance(5)` 下 **20.6–22.2 ms**（1530 MHz hold CU4P5 19.8–21.5 ms），即 **0.396–0.427 TMAC/s = 0.79–0.85 TOPS**（21.4 ms 典型 = 0.411 TMAC/s = 0.82 TOPS；1530 hold 最好约 0.89 TOPS）。任务消息中的 “0.85 TMAC/s = 1.7 TOPS” 是把 GMAC/s 与 TMAC/s 弄混了 2 倍；**单 conv 峰值 3.5 TOPS（1.75 TMAC/s）的条件是 1530 hold 或 440+mode5 等效**（440 ambient 直接跑 l1_c3 是 1.95 ms ≈ 0.61 TMAC/s）。V5 实测 **20.4–21.7 ms**，仅比 V4 快 0.5–2 ms，没有量级改善。
7. **差距分解**：21.4 ms / 1.45 ms ≈ **14.8× 时间差**（范围 14–16×），其中：
   - 图工作量：V4 8.801 GMAC vs AMD Lite 3.915 GMAC = **2.25×**（V4 的 20 CONV 中 3 个 cast identity conv 1.60 GMAC + up-sum 拆分/合并及融合放大，核心 15 conv 也变成 5.6 GMAC，而不是 AMD 原图 3.915 GMAC）；
   - 单 MAC 有效吞吐：DroidDeck 2.45–3.01 TMAC/s vs O3 V4 0.40–0.43 TMAC/s = **5.9–7.3×**。
   也就是说 14.8× ≈ 2.25× × 6.6×。**这不是“O3 200T 峰值比 SM8975 低一个数量级”**；O3 的 200T 是 A8W4 口径（INT8 稠密官方推算 ≈97T），而且 O3 实测单 conv 最好也只有 3.5 TOPS（INT8 稠密 97T 的 3.6%）。DroidDeck 的 15-conv 图平均 2.45–3.01 TMAC/s，**已经比 O3 实测单 conv 峰值 1.75 TMAC/s 高 1.4–1.7×**。所以用当前 xnnl 内核/图结构去追 1.3–1.6 ms 不现实；即使 3.915 GMAC 在 O3 上能跑满实测单 conv 峰值，算术下限也是 **2.24 ms**（3.915/1.75），已经高于 1.6 ms。
8. **O3 现实瓶颈与机会**：V4 的 20.6 ms 中，640.3 MB 流量按实测内存通路 30–44 GB/s 的带宽下限已经 ~14.5 ms；3× QUANT（solo 6.2 ms，14–17 GB/s）+ 7× CONCAT（solo 9.8 ms，11–16 GB/s）+ 3× cast conv（1.6 GMAC，solo 2.6 ms）占大头；31 节点、51 mida 节点的发射/同步基线 0.68 ms/节点。DroidDeck 的价值在于：**单图、零拷贝、厂商 QNN 融合量化算子、无逐节点 host 往返、NPU/GPU 异步重叠**。对 O3 最可执行的方向是：V6/V5 继续压节点与流量（优先去掉 cast/quant/concat 的额外字节）、全链路零拷贝（dmabuf/xnnl-reverse）、pre/post 与 NPU 异步流水、原生 int8 glue 能力评估、以及必要时 GPU NX 36T 路线；不要用 200T 峰值做目标线。

---

## 1. DroidDeck 实际跑的 FSR4.1.2 Lite 网络（问题 1）

### 1.1 文件与出处

Mac 仓库（只读）：

- `tools/upscale/layer/fsr412_lite.c`（2,114 行，sha256 `71ccbf49d04a1c3986c439aaf8c69e8abbd4b37470d14dfe6fe7e644b280bf1c`）
- `tools/upscale/layer/fsr4_qnn.c`（2,393 行，sha256 `84184d2758f8359dff00531fbc5d3d85a09e4c1993da81975106ca947f3ce5fa`）
- `tools/upscale/scripts/pack_fsr412_lite_weights.py`（359 行，sha256 `6bf884ad6c256c68e09372fd1960ec7253e14c8fd797f8f3c6b1779c13c38435`）
- `tools/upscale/scripts/build_fsr412_lite_tiers.py`（544 行，sha256 `bf24b05d9de55a67ef9613bcdee6ec41a14351a7313eff08d6ea4d4c11986e37`）
- `tools/upscale/layer/README.md`（230 行，`layer-README.md` 副本，sha256 `6c479195019962b420d0a1294992f66d2a4ce8bfd6f87b8c48105c166c02a232`）
- `docs/progress-log.md`（工作区抓取副本 `artifacts/web/market/dd_docs_progress-log.md`，sha256 `00ed0f51fb65cf192fab1f5ce0af0c88f213edb4903fcf4bb2ba3cd1ab66c436`）

工作区副本：

- `artifacts/mac-analysis/mac-repo/fsr4/layer/fsr412_lite.c`、`fsr4_qnn.c`、`fsr4_layer.c`、`fsr4_pipeline.c` 等
- `artifacts/mac-analysis/mac-repo/fsr4/pack_fsr412_lite_weights.py`、`build_fsr412_lite_tiers.py`
- `artifacts/mac/fsr4_assets/fsr412_lite/weights.bin`（27,392 B，sha256 `4b9898da719dc2dca5dc45fd71dec5f80bdb9886a580fe3038af59efe637d55e`）
- `artifacts/mac/fsr4_assets/fsr412_lite/fsr412_lite_zc_s8.wpack`（27,272 B，sha256 `f45ab49039ad27041ebc6edd76de54d14246693445e53362d94b4a9514ae65a7`）
- `artifacts/mac/fsr4_assets/fsr412_lite/fsr412_lite_zc_i8.wpack`（27,440 B，sha256 `5a00ff5e9a444708ce66b17a12fa8ffc2a3bdbd798399a0d26807de121ab2140`）
- `artifacts/mac/fsr4_assets/fsr412_lite/` 还有 SPIR-V `0000.spv..0013.spv`（GPU prepass/K1/K2 与相关 pass，AMD 预编译）。

### 1.2 来源确认：与 AMD FSR 4.1.2 Lite 的关系

- `pack_fsr412_lite_weights.py` docstring 原文：
  > “Pack genuine AMD FidelityFX SDK v2.4.0 FSR 4.1.2 Lite INT8 weights & QNN HTP op graph into fsr412_lite_i8.wpack (~35 KB) ... Every weight and bias is extracted directly from AMD's official FSR 4.1.2 Lite shaders (0002.comp, 0005.comp, 0007.comp) and genuine 27,392-byte weights.bin; the per-layer shifts are written into build_pack().”
- `layer-README.md:36-41` 的致谢列出 AMD FidelityFX SDK (FSR 3.1, 4.0.2, 4.1.x)、FSR 4 Vulkan DP4a 参考实现（`fsr4vk`、`vela`、`fsr4-hexagon`）等；`fsr411_full*` 的 GPU pass 是 AMD FidelityFX SDK 预编译 SPIR-V。DroidDeck 该层的改动集中在 QNN HTP 移植、零拷贝、缓存与调度（`layer-README.md:178-220`）。
- 结论：**QNN 图上跑的 15-conv 就是 AMD 官方 FSR 4.1.2 Lite 的核心网络**，DroidDeck 做的是把 AMD 的 15 层量化权重/图的 int8 版本，用 QNN ops 重放到 Hexagon HTP 的单个计算图中（另加 entry/exit 的 halo slice/pad 与转换），不是模型结构替换。上游移植来源在 `layer-README.md:23-27` 注记为 `app/src/main/cpp/fsr4npu/`（GPL-3.0）等。

### 1.3 图结构、通道、分辨率与算子（从真实 wpack 解析）

解析对象：`artifacts/mac/fsr4_assets/fsr412_lite/fsr412_lite_zc_s8.wpack`（DroidDeck 当前优先加载的零拷贝 S8 图；`fsr412_lite.c:534`）。

**wpack 头**（`<QIIIIIIIIIIffII`，64 B；后面 `PASS0_PAD=1056` 字节零填充，再 64 条 tensor 记录各 44 B，33 条 op 记录各 40 B，最后 payload）：

| 字段 | 值 |
|---|---|
| magic | `FSR4WPK1` |
| version | 1 |
| in `[N,H,W,C]`（文件头显示） | `[1,542,962,16]`（含 halo；核心 540×960） |
| out | `[1,542,962,16]` |
| input scale / output scale | 1.0 / 2.0 |
| tensors / ops | **64 / 33** |
| payload / 总大小 | 22,016 B / **27,272 B** |

**33 个 op 计数**：

| op 类型 | 个数 | 说明 |
|---|---:|---|
| CONV2D | **15** | 3×3×16→16（3 个）、1×1 与 2×2s2 等（12 个） |
| ADD | 7 | 残差、反卷积合并、最终 +r 等 |
| RELU | 3 | 3 个 block 的 bottleneck 后 |
| CONCAT | 3 | channel concat（32/64 ch） |
| SLICE_CH | 2 | L2 前把 L1 的 32ch 拆成 16+16 |
| DEPTH_TO_SPACE | 1 | block=2，DCR（`(dy*2+dx)*16+oc`） |
| StridedSlice / halo crop | 1 | 入口从 542×962 裁到 540×960 |
| Pad | 1 | 出口把 540×960 补 halo 回 542×962 |

**15 个 CONV 的精确形状与 MAC**（输入特征 NHWC，540×960 或 480×270）：

| # | 层 | 形状（H×W, Ci→Co, k, stride） | MAC/帧 |
|---:|---|---|---:|
| 1 | l1_c3 | 540×960, 16→16, 3×3 s1 p1 | 1,194.39 M |
| 2 | l1_e | 540×960, 16→32, 1×1 | 265.42 M |
| 3 | l1_f | 540×960, 32→16, 1×1 + 残差 x0 | 265.42 M |
| 4 | l1_d_lo | 270×480, 16→16, 2×2 s2 | 132.71 M |
| 5 | l1_d_hi | 270×480, 16→16, 2×2 s2 | 132.71 M |
| 6 | l2_c3 | 270×480, 16→16, 3×3 s1 p1 | 298.60 M |
| 7 | l2_e | 270×480, 32→64, 1×1 | 265.42 M |
| 8 | l2_f_lo | 270×480, 64→16, 1×1 | 132.71 M |
| 9 | l2_f_hi | 270×480, 64→16, 1×1 | 132.71 M |
| 10 | l3_c3 | 270×480, 16→16, 3×3 s1 p1 | 298.60 M |
| 11 | l3_e | 270×480, 32→64, 1×1 | 265.42 M |
| 12 | l3_f_lo | 270×480, 64→16, 1×1 | 132.71 M |
| 13 | l3_f_hi | 270×480, 64→16, 1×1 | 132.71 M |
| 14 | l3_up_lo | 270×480, 16→64, 1×1 | 132.71 M |
| 15 | l3_up_hi | 270×480, 16→64, 1×1 | 132.71 M |
| | **合计** | | **3,914.96 M = 3.915 GMAC = 7.830 GOP** |

用到的结构（与 `build_pack()` 中注释一致）：

- L1（960×540）：`l1_c3` → `l1_e`(32ch)+ReLU → `l1_f`(16ch) + 残差 x0 = `r`；`l1_d` 以 2×2 stride2 下采样并拆成两半（lo/hi 各 16ch）输出 32ch at 480×270。
- L2（480×270）：`d0_lo` 经 `l2_c3` 得 16ch，与 `d0_hi` concat 成 32ch → `l2_e`(64ch)+ReLU → `l2_f` 拆两半 + 各自残差 = e0_lo/e0_hi（各 16ch）。
- L3（480×270）：`e0_lo` 经 `l3_c3` + concat `e0_hi` → `l3_e`(64ch)+ReLU → `l3_f` 拆两半 + 残差 → `l3_up` 拆两半（16→64）→ add → DepthToSpace(2) → + `r` 残差 → 540×960×16，scale=2.0。
- 入口把 960×540×16 特征从 padded 542×962 中裁出；出口补回 1px halo，供后续 GPU K1 读邻域。

**参数量与量化**：

- 15 个权重 tensor 均为 int8，总 20,224 B；15 个 bias tensor 为 int32，共 448 个 int32 = 1,792 B；payload 总计 22,016 B。
- 按未拆分的原网络：权重 19,200 个 int8 + bias 384 个 int32 = **19,584 个参数**（bytes 20,736；拆分/对齐后 20,672 个参数项）。**约 1.96 万参数，模型极小**；`weights.bin` 27,392 B 中其余是 AMD SDK 其他初始量（prepass 等），不要把它全部算进 NPU 图。
- 量化方式：**权重 per-tensor（每个 conv 一个 scale，2^-5..2^-9 等 2 的幂）**，bias int32；激活 int8（S8 图，scale 1.0/2.0 等 2 的幂），U8 回退图（`fsr412_lite_zc_i8.wpack`，27,440 B）用 offset −128 路径把中间 U8 转成 S8/内部 U8 计算（`build_fsr412_lite_tiers.py` 中 `--wpack-s8-only` / U8 图逻辑；`fsr412_lite.c:534-549` 先 S8、失败再 U8）。
- 注意：这里没有 AMD `weights.bin` 的浮点 scale；所有量化 scale/id 均在 pack 阶段写死为 2 的幂，适配 HTP 量化图。

**输入/输出（NPU 图边界）**：

- 输入：`[1, 540, 960, 16]` int8 特征，来自 GPU prepass（`0000.spv`；输入当前帧颜色、历史、运动矢量、深度、曝光等，重投影/显示曲线/打包为 int8，并写 padded 542×962×16 到共享 scratch；见 `notes/fsr412-lite-end2end.md`）。
- 输出：`[1, 540, 960, 16]` int8（scale=2.0；带 halo 的 542×962×16 写回共享 scratch），之后 GPU K1（`0009.spv`）与 K2（`0013.spv`）生成 1920×1080 的 RGBA16F 输出/历史/recurrent（`fsr412_lite.c:1760,1791,1871` 注释明确 “NO 0001.spv halo pad, NO lite_npu_pack.spv/unpack.spv” 的零拷贝路径；K1/K2 是 GPU 后处理，不在 NPU 图内）。
- 因此 DroidDeck 的 “960×540 to 1080p” 中，**NPU 图实际工作在 960×540 特征分辨率**，1920×1080 的最终上采样由 GPU K1/K2 完成；计算 MAC 也是 540p 的 3.915 GMAC，而不是 1080p 的 4 倍。

### 1.4 与我们现有 15 层 Lite / V4 的关系

- 我们 `notes/npu-fsr412-lite.md` 的逐层 xnnl 实现（`LITEW1`，15 层 conv：`l1_c3/l1_e/l1_f/l1_d_lo/hi/...`）与 DroidDeck wpack 的这 15 层结构、权重来自同一套 AMD SDK 权重，其真实 MAC 同样应为 **3.915 GMAC**（逐层时间表 `notes/o3-npu-perf-v4.md` 的 `l1_c3 1194.4 + l1_e 265.4 + ...` 相加是 3914.8 M，可交叉验证）。
- 我们现在性能最好的 **V4 不是原始 AMD Lite 图**：V4 = 20 CONV + 3 QUANT + 7 CONCAT + 1 GATHER，8.801 GMAC；V4 的 15 个“核心” conv 因为把 concat/add/residual 重写进 conv（`l2_c3` 变 32→16 等）膨胀到 **5.6 GMAC**，另有 3 个 cast identity conv（INT8→HALF，1.60 GMAC）与 up-sum 拆分/合并等。V5 又进一步把 2 个 concat 融进 conv，核心 MAC 再增大，所以 V5 虽然 28 ops，但只快 0.5–2 ms（`notes/o3-npu-e2e-opt.md`）。
- 因此做市场对比时：**AMD Lite 原始 15-conv = 3.915 GMAC；我们 V4 = 8.801 GMAC（是 2.25×）；V4 核心 15 conv = 5.6 GMAC**。此前 `notes/o3-200t-market-comparison.md` 把 DroidDeck 15-conv 也按 5.5–5.6 GMAC 算，夸大了 DroidDeck 的每帧工作量与有效算力（7.6 TOPS 应改为 4.9–6.0 TOPS）。

---

## 2. “1.3–1.6 ms/帧” 到底指什么（问题 2）

### 2.1 原始出处与上下文

唯一出处：`/Volumes/Data/Code/xiaomipad-build/droiddeck/docs/progress-log.md:288-300`（工作区副本 `artifacts/web/market/dd_docs_progress-log.md:288-300`，已核对行号）：

> ## 2026-12-04 - `feat/neural-upscaler`: NPU engines on the phone's own QNN runtime (Red Magic 12 Pro, no root)
> - **Why:** the upscaler's NPU engines only knew the bundled QNN files for HTP v79/v81. The Red Magic 12 Pro (SM8975, HTP V85) ships Qualcomm's QNN runtime and lists it for apps in `/vendor/etc/public.libraries.txt`.
> - **Built:** main merged in (`94bcfca5`); `c18aa23a` + `94754fea`: ... the layer uses the bundled QNN files only for an arch whose skel came with them, else the vendor libraries by name ...
> - **Device test (Red Magic 12 Pro, DroidDeck-Bionic r104 with this branch's tool lines):** ... XeSS SDK demos (DX12, Vulkan), 960x540 to 1080p: FSR 4 Lite on the NPU = **NPU 1.3-1.6 ms per frame** and **2-2.5 ms less GPU time** than FSR 4 Lite on the GPU, picture correct; FSR 4.0 on the NPU (3.5-3.7 ms), XeSS 3 (10 ms) and the basic upscaler run; the NPU graph compiles on the phone in **about 2 s** and loads from cache after.

关键点：

- **场景/设备**：Red Magic 12 Pro（`SM8975`，HTP **V85**），DroidDeck-Bionic r104 测试分支，使用手机系统自带、对 app 暴露的 **Qualcomm 厂商 QNN 运行时**（非 DroidDeck 自带 v79/v81 QNN 库），no root。SoC 市场名在既有笔记记为 Snapdragon 8 Elite Extreme Gen 6（SM8975，2026-09），但本处代码/日志只写 SM8975/HTP V85；测试是 **XeSS SDK DX12 与 Vulkan demo，960×540 → 1080p**。
- **数字性质**：这是开发者在 repo 开发日志中记录的**单次/小样本 demo 观察值**，不是发布版 README 宣传口径，也不是对所有游戏/分辨率的承诺。其量纲与状态文件 `htp_us` 一致（NPU 图执行一轮的毫秒数，1.3–1.6 的范围反映器测抖动/档位）。
- **包含范围**：仅 NPU 图执行（`QnnGraph_execute` 同步调用墙钟）。不含 GPU prepass、K1/K2、RCAS 与前后拷贝；也不含首次图编译（~2 s 是首启编译，之后读 cache）。**GPU 时间节省 2–2.5 ms** 是指把 Lite 从 GPU 搬到 NPU 后，GPU 侧减少的 2–2.5 ms 工作量，而不是 NPU 耗时本身。
- **分辨率**：NPU 图内部特征为 960×540×16（加 halo）；最终 1920×1080 由 GPU post（K1/K2）完成；说 “960×540 to 1080p” 是整体超分口径。

### 2.2 代码上 “NPU 图时间” 如何计

- `fsr412_lite.c:771-776`：
  ```c
  double ms = 0.0;
  if (wl_fsr4_qnn_exec_offsets_zc(c->npu_qnn, slot,
          off_in, WL_FSR4_LITE_IN_BYTES,
          off_out, WL_FSR4_LITE_OUT_BYTES,
          !c->npu_ahb_staging, &ms)) {
      exec_ok = 1;
      c->last_htp_us = (uint32_t)(ms * 1000.0 + 0.5);
  ```
- `fsr4_qnn.c:2114-2126`（`wl_fsr4_qnn_exec_offsets_zc`）：
  ```c
  double t0 = mono_ms();
  g_rt.last_exec_ms = t0;
  Qnn_ErrorHandle_t qe = g_rt.Q->graphExecute(p->graph, &p->in_t[slot], 1, &p->out_t[slot], 1, NULL, NULL);
  usr1_guard_exec();
  double t1 = mono_ms();
  ...
  if (out_ms) *out_ms = dt;
  ```
- `fsr412_lite.c:2041` 把 `last_htp_us` 作为 `out_htp_us` 返回；`fsr4_layer.c:787-834` 写入状态文件 `htp_us=<u32>`（与 `gpu_us` 并列）。因此日志里的“NPU ms”对应 `htp_us`，而 “Lite NPU 5.0+4.9 ms” 一类记录可能分别是 GPU/NPU 两列（详见 `progress-log.md:121-123,186-187`）。
- 图执行使用单张 QNN HTP graph（`fsr4_qnn.c:1558-1584` 创建；`QNN_HTP_GRAPH_CONFIG_OPTION_OPTIMIZATION` finalize flag `3.0`、`QNN_HTP_GRAPH_CONFIG_OPTION_VTCM_SIZE` = 8 MB；失败回退默认配置）；QNN graph 只接收 input/output tensor，零拷贝 AHB/dmabuf 绑定（`fsr412_lite.c:221,534-561,971` 注释：“Zero-copy AHB-backed scratch[0..1] for Hexagon HTP v81 (ZERO pack/unpack shaders!)”）。

### 2.3 同设备后续实测（说明 demo 数字不是持续值）

| 日期/日志位置 | 场景 | NPU 时间 | 备注 |
|---|---|---:|---|
| 12-04 19:27（`progress-log.md:180-182`） | XeSS DX12 demo，960×540→1080p，Full FSR4.1 S8 | GPU 6.5 ms + NPU 5.4 ms | Full 图；V85 上编译 2.65 s，zero-copy |
| 12-04 19:37-19:58（`:185-187`） | 新 DLL，XeSS DX12 多引擎 | Lite NPU **5.0+4.9**，Lite GPU 7.2，Full GPU 27.1，Full NPU sync 4.6+3.3 | “+P” 的精确归因（GPU+NPU 或两段）日志未写公式；量级为 ~5 ms |
| 12-05 Hi-Fi RUSH（`:121-123`） | 795×360→1590×720，XeSS Performance | Lite NPU async **5.9 ms**（GPU 6.6 ms；~57 fps）；Full NPU async 6.4 ms | 游戏内；GPU 96–99% 忙；NPU async 隐藏延迟；Lite GPU 9.8 ms/51–57 fps |
| 12-05 Hellblade（`:130-136`） | 640×360→1280×720 | Lite NPU async ~57 fps / GPU 98–99% | 新 wait 机制（GPU 等 event）让 GPU 不再 idle，+10–12% fps |
| 12-09 AYN Odin 3 Portal（`:34-38`） | 852×479→720p | NPU ~5.6 ms；GPU share 3.8–3.9 ms | 非骁龙 8 Elite（CQ8725S，HTP v79） |

结论：**1.3–1.6 ms 是特定 demo（960×540→1080p XeSS DX12/Vulkan）下的 NPU 图最短时间记录；同一设备游戏内是 5–6 ms 量级，且会受分辨率/场景/构建版本/温控影响。** 引用时应同时给出 5–6 ms 的游戏内口径，否则会低估对手端到端代价、也会高估其“持续 1.3 ms”的可复现性。

另外，DroidDeck 的端到端收益更多来自**异步/重叠**：`NPU_SYNC` 默认 async，GPU 等到 NPU 完成事件才继续（`NPU_CPU_WAIT` 默认新行为），录制线程只有在已排队 8 帧时才阻塞最多 200 ms 丢帧（`layer-README.md:95`）；所以即使 NPU 单帧 5.9 ms，在 GPU-bound 场景里帧率也能保持 ~57 fps（`progress-log.md:121-123`）。这与我们的串行 pre→NPU→post（V4 43–57 ms）形成对比。

---

## 3. 与玄戒 O3 实测对比及差距原因（问题 3）

### 3.1 口径对齐

| 项 | DroidDeck FSR4.1.2 Lite (SM8975/HTP V85) | 玄戒 O3 V4（本机实测） | 元数据/证据 |
|---|---:|---:|---|
| NPU 图 | AMD Lite 15-conv 原始图（33 ops，1 个 QNN graph） | 自研 xnnl 融合图（31 ops / 48 tensors；51 mida 节点） | wpack 解析；`notes/o3-npu-perf-v4.md` |
| NPU 分辨率 | 960×540×16 特征（halo 542×962），最终 1080p 由 GPU 后处理 | 960×540×16（含融合后的 272×480 等），最终 1080p 由 pre/post GPU 完成 | 同上 |
| MAC/帧 | **3.915 GMAC**（7.830 GOP） | **8.801 GMAC**（17.602 GOP） | 本报告 §1.3；`notes/o3-npu-perf-v4.md` |
| 权重/激活 | 约 19,584 参数（int8 权 + int32 bias）；S8 激活，scale 为 2 的幂，per-tensor | 融合图；cast/quant 引入额外 1.6 GMAC + 量化节点 | 同上 |
| 计时 | `QnnGraph_execute` 墙上时间（`htp_us`） | `midaStreamLaunchGraphAsync` + sync 墙钟（纯 launch+sync） | 同范围 |
| 结果 | **1.3–1.6 ms**（demo）／**5.0–5.9 ms**（游戏内） | **20.6–22.2 ms** @440 CU4+mode5；19.8–21.5 ms @1530 hold；34.1–35.1 ms @440 mode0 | 见 §3.2 |
| 有效算力 | **4.9–6.0 TOPS**（2.45–3.01 TMAC/s） | **0.79–0.85 TOPS**（0.396–0.427 TMAC/s）@20.6–22.2 ms；最好 0.89 TOPS @19.8 ms | 1 MAC = 2 ops |
| 单 conv 峰值 | 持续平均 2.45–3.01 TMAC/s（整个 15-conv 图） | 实测 1.75 TMAC/s = 3.5 TOPS（l1_c3 1.194 GMAC/0.683 ms，1530 hold 或 440+mode5 等效）；440 ambient 直接跑 1.95 ms ≈ 0.61 TMAC/s；大 conv 512×512 256→256 3.46 TOPS | `notes/o3-npu-perf-v4.md` |

### 3.2 O3 实测数字与修正

- V4 全图（8.801 GMAC，17.602 GOP，31 ops，640.3 MB 流量）：
  - 440 MHz ambient、CU4、`midaDeviceSetDefaultPerformance(5)`：**20.6–22.2 ms** → 0.396–0.427 TMAC/s = **0.79–0.85 TOPS**。
  - 1530 MHz hold、CU4P5：**19.8–21.5 ms** → 0.41–0.44 TMAC/s = **0.82–0.89 TOPS**。
  - 440 MHz ambient、CU4P2、mode0（默认）：34.1–35.1 ms → 0.50–0.52 TOPS。
  - 注意：**“0.85 TMAC/s = 1.7 TOPS” 不成立**；8.801 GMAC / 21.4 ms = 0.411 TMAC/s = 0.822 TOPS。市场笔记里 “0.82–0.89 TOPS” 是 19.8–22.2 ms 与 min/median 混用；本报告统一给出范围与条件。
- 单 conv 峰值条件：1530 hold 或 440+mode5 等效下，l1_c3（3×3 16→16，540×960）0.683 ms/1.194 GMAC = 1.75 TMAC/s = 3.5 TOPS；大形状 512²×256→256 达 3.46 TOPS。**不能写成“单 conv 峰值 3.5 TOPS@440 ambient”**；ambient 440 直接单 op 是 l1_c3 1.95 ms（约 0.61 TMAC/s）。另外 3.5 TOPS 只是 INT8 稠密 ~97T 的 3.6%、A8W4 200T 的 1.75%。
- V5：20.4–21.7 ms（440 CU4+mode5，xfg5，golden 通过），仅比 V4 快 0.5–2 ms；V5 把 3×3 conv 的输入通道扩到 32→48 以换掉 2 个 concat，MAC 增大抵消了节点减少的收益（`notes/o3-npu-e2e-opt.md`）。
- 端到端（`frameloop_fg4` 10 帧）：默认 GPU 238.74 MHz 57.2 ms（pre 17.6 / NPU 21.7 / post 16.8）；GPU 锁 1593 MHz 44.5 ms（11.1 / 21.4 / 11.2）；V5 50.8/43.0 ms。pre/post 与 NPU 目前串行；理论上重叠上限 max(22.4, ~20+CPU) ≈ 25–30 ms（`notes/o3-npu-e2e-opt.md`）。
- 旧 15 层逐层路径（原始 AMD 15-conv，3.915 GMAC）：优化后 NPU 总 52.6–65.9 ms，其中 15 次 launch+sync 22–28 ms、CPU 胶水+cache 29.7–37.9 ms（`notes/fsr412-lite-perf.md`）。这验证了“没有单图/零拷贝时，逐层 launch 和 glue 本身就吃掉几十 ms”。

### 3.3 差距分解（数量级来自哪里）

时间比：21.4 ms / 1.45 ms = **14.8×**（20.6–22.2 vs 1.3–1.6 → 13.9–15.9×）。

1. **工作量差 2.25×**：V4 8.801 GMAC vs AMD Lite 3.915 GMAC（V4 多出 3 个 cast conv 1.60 GMAC、up-sum 拆分/合并 1.60 GMAC 及融合放大；核心 15 conv 5.6 vs 3.915 GMAC）。这不是模型版本差异，而是我们为减少节点/内存做的融合改变了 MAC。
2. **单 MAC 吞吐差 5.9–7.3×**：
   - DroidDeck：3.915 GMAC /（1.3–1.6 ms）= **2.45–3.01 TMAC/s**。
   - O3 V4：8.801 GMAC /（20.6–22.2 ms）= **0.396–0.427 TMAC/s**；最好 19.8 ms 也仅 0.445 TMAC/s。
   - 这个差距远小于“2.25× 工作量 × 6.6× 效率 = 14.8×”。其中：
     - **访存/节点/图结构**：V4 640.3 MB/帧；按实测可持续内存通路 30–44 GB/s，仅流量下限就 **14.5–21.4 ms**（V4 实测 21.4 ms 与之吻合，说明我们几乎卡在带宽/节点，而不是算力）。31 个节点，单节点 launch+sync 基线 0.68 ms；solo 合计 35.8 ms（CONV 18.6 + QUANT 6.2 + CONCAT 9.8 + GATHER 1.2），图内重叠 1.67×。QUANT（14–17 GB/s）与 CONCAT（11–16 GB/s）效率低，3 个 QUANT + 7 CONCAT + 3 cast conv（1.6 GMAC）是主要额外负担；3 个 cast 仅 2.6 ms solo，但 enormous bytes。
     - **量化/布局原语**：DroidDeck 的 QNN 图全程 int8（15 CONV + 3 RELU + 7 ADD + 3 CONCAT + 2 SLICE + 1 D2S + halo slice/pad），一个 graph 调用、无 host 侧胶水，数据通过 AHB/dmabuf 共享槽零拷贝进出；QNN 编译器把量化算子直接映射到 HTP。我们当前 xnnl 不具备 int8 concat/ReLU/ADD 融合（静态/真机探针：int8 concat 不存在，能用的是 float32 concat；conv epilogue 只消费 SDP 的 quant scale/bias，act/EW 字段被强制为 0；UINT8 输出 clamp 到 [0,255] 而非 [0,127]，不能逐位做 ReLU），所以必须引入 cast conv（INT8→HALF）、Quantize、Gather 模拟 D2S 等，流量成倍增加。V4 的 640 MB 对比 DroidDeck 的“单图输入/输出各 8.3 MB（加 halo）”高 ~38×。
     - **内核效率/硬件差异**：O3 实测单 conv 最高 1.75 TMAC/s（3.5 TOPS），而 DroidDeck 15-conv 全图平均 2.45–3.01 TMAC/s，已高于 O3 单 conv 峰值 1.4–1.7×；HTP V85 的 QNN 图编译器/硬件融合（HMX/VTCM 8MB、DMA、quantized ops）明显更强。O3 的 4 个 CU、128 KB L2B 限制、小通道 3×3 形状也使其远达不到名义 97T/200T；即便 1×1/3×3 大形状（512²×256→256）也只 3.46 TOPS。故 **不能把 O3 的 200T（A8W4）直接拿来做 16ch INT8 图的预期**；97T 稠密 INT8 也仅 3.6% 的实测单 conv 峰值。
     - **频率/功耗不是主因**：V4 在 440 ambient+mode5 与 1530 hold 只差 ~5–10%（20.6–22.2 vs 19.8–21.5 ms）；OP 级单 conv 差 2.8× 但整图被访存/调度淹没。QNN 默认 POWER=turbo 做 HTP DCVS/HMX corner 提升；我们用 mode5+CU4 已等效打满。
     - **测量口径/场景**：两边 NPU 时间都是图执行（不含 GPU pre/post）；DroidDeck 的 1.3–1.6 是 demo 最佳值，游戏内同设备 5–6 ms；其 8-deep async + GPU event wait 把 NPU 藏在 GPU 帧内，实际帧率收益是 GPU 节省 2–2.5 ms 与重叠，而不是 NPU 1.45 ms 直接决定帧时间。O3 的 20.6–22.2 ms 是稳定实测，V5 未降；端到端 44–57 ms 则多了串行 pre/post 22–35 ms。
3. **结论量化**：即使我们把 V4 换成真正的 AMD 15-conv 3.915 GMAC 图、且保持 O3 V4 的单 MAC 效率，NPU 也约 **9.2–9.9 ms**；若达到 DroidDeck 的每 MAC 效率，V4 8.801 GMAC 约需 **2.9–3.6 ms**（仍约 2× 于 DroidDeck 的 1.3–1.6，因为我们的图大 2.25×）。若要在 O3 上让 3.915 GMAC 达到 1.3–1.6 ms，需要持续 2.45–3.01 TMAC/s（4.9–6.0 TOPS），是当前实测单 conv 峰值的 1.4–1.7×，必须改进 kernel/运行路径（或 GPU NX 36T）而不是只减节点。相反，若只做到 DroidDeck 在游戏内的 5.9 ms NPU 口径，3.915 GMAC 需 0.66 TMAC/s（1.33 TOPS），这个以 O3 V4 的效率（0.41 TMAC/s）加单图/零拷贝是现实的中间目标（3.915/0.66≈5.9 ms）。**建议对外市场目标区分“demo 极限（1.3–1.6 ms）”与“可复现游戏内（~5–6 ms）”。**

---

## 4. 可借鉴的调度/量化/图优化/驱动开关（可执行建议，问题 4）

### 4.1 对比/报告口径（立刻可做）

1. 更新 `notes/o3-200t-market-comparison.md` 与对外表格：
   - AMD FSR4.1.2 Lite 15-conv = **3.915 GMAC / 7.83 GOP**，DroidDeck 1.3–1.6 ms → **4.9–6.0 TOPS**（不是 5.5 GMAC/7.6 TOPS）。
   - O3 V4 = **8.801 GMAC，0.396–0.427 TMAC/s = 0.79–0.85 TOPS**；删除“0.85 TMAC/s=1.7 TOPS”的 2× 量纲错误。
   - 所有耗时表都带：GPU 频点、NPU 频点、CU、`performance_level`、计时范围（NPU 图 vs 端到端）。
2. 引用 DroidDeck 性能时写全：Red Magic 12 Pro / SM8975 / HTP V85 / 厂商 QNN / XeSS SDK DX12-Vulkan demo / 960×540→1080p / NPU 图 only **1.3–1.6 ms**；同机游戏内 Lite NPU **~5.0–5.9 ms**；避免把 demo 值当持续值。
3. 不要假设 O3 200T 能用于此图：200T 是 A8W4（INT8 稠密约 97T）且面向大矩阵；我们实测单 conv 峰值 3.5 TOPS 仅为 97T 的 3.6%。设定可实现目标：V6+融合+零拷贝 NPU 段 7–9 ms（现有预计），端到端流水 12–16 ms；若以“游戏内可复现 5–6 ms”为竞品线，则先做 3.915 GMAC 单图、零拷贝、无 cast/quant 胶水路线。

### 4.2 图与量化（最优先）

4. **评估“回到纯 15-conv + 融合”的 MAC 成本**：V4/V5 把 concat/residual 融进 conv 后，3×3 conv 通道从 16→16 扩到 32→16/48→16，MAC 从 3.915 GMAC 膨胀到核心 5.6 GMAC，V5 虽砍 2 节点但无收益。建议做消融：保留 V4 的“单图 + 少 launch + 少拷贝”，但不要为每个 concat 都扩大 conv；对每个融合点计算“省下的 concat 字节/时间” vs “新增 conv MAC/带宽”，只在净收益处融合。优先路径仍是 V6（m1/m2 近似 UINT8 ReLU 可去掉 4 个节点，PSNR 80 dB+，需确认产品能否接受非逐位；若必须逐位则不做）。
5. **确认 xnnl 是否可能原生 int8 Add/Concat/ReLU/Quant**：现有证据（`notes/o3-npu-graph-minimization.md`、`notes/xnnl-conv-fusion.md`、`notes/o3-npu-epilogue-relu.md`）显示暂时没有；但这是相对 DroidDeck 最大的差距（DroidDeck 33 ops 全是 int8 图，仅 1 次图调用）。建议向 SDK/厂商确认：
   - `xnnlConvCreateGraph` 是否可通过 epilogue/SDP 的 per-tensor scale 直接输出 INT8 并融合 ReLU（而不是 HALF cast + Quantize）；静态检查说 act/EW 被忽略，但 epilogue 的 cScale/cBias + out dtype 是否足够做 scale 的 ReLU 只差 clamp 上限问题（[0,127] vs [0,255]）？是否可请求 UINT8 out 后由 Conv 权重/偏置补偿截断，或提供 [0,127] clamp 的 epilogue 选项？
   - 是否有原生 int8 Concat/Add/DepthToSpace/Quantize 算子（或 raw TMA concat 变体）；`tools/npu/src/xnnl_conv_residual_probe.cpp` 已证明 Conv 无 residual 第二输入；`notes/xnnl-kn-add.md` 显示 DequantAdd 无输出。若都没有，继续用 Conv 融合/raw-byte-view 近似，但控制 MAC 膨胀；或者评估 **GPU NX 36T 做胶水/整图**的可行性（见 `notes/gpu-nx-analysis.md`）。
6. **权重/偏置量化格式**：DroidDeck 采用 per-tensor 2 的幂 scale（2^-5..2^-9）+ int32 bias，相当于预先把 shift 折进权重 scale；我们的 V4 使用 per-output-channel scale（`wscale`）和额外 cast/quant 节点。建议实验：
   - 改成 per-tensor pow2 scale（与 AMD 原始图一致），看是否能触发 xnnl 更快的 SDP 路径或少一次 quant；
   - 若必须 per-channel，比较 per-channel vs per-tensor 的 conv 时间/SDP 大小；保持数值精度逐位验证。
   - 同时检查所有 conv 的 out dtype 直接为 INT8/UINT8 的可行性（`xnnl_epl_probe` 已证明 out dtype=INT8/UNIT8 可用且 clamp 范围不同），避免 HALF 中间态。
7. **零拷贝与内存布局**：
   - 采用 DroidDeck 的 AHB 单块 + slot 思路：把 NPU 输入/输出特征放在 GPU 可访问的 dmabuf/external memory（`xnnl-reverse` 已在验证），prepass 直接写、K1 直接读，去掉 staging memcpy 和 16.7 MB civac。DroidDeck 零拷贝路径注释明确 “ZERO pack/unpack shaders”；我们应确保 not just `frameloop` 端到端，NPU 段也没有 CPU 拷贝（`xnnl_fg4_rt` 的 in/out upload 也要去掉或用 dmabuf）。
   - V4 640.3 MB 的流量中，QUANT/CONCAT 是重复读写；合图时把临时张量保留在 L2/DSMEM 或复用 arena buffer（`apply_arena` 已将 305 MB 压到 58.49 MB 峰值，但流量不会自动减少；需要算子融合/切片写减少往返）。
8. **更像 DroidDeck 的单图/缓存/调度**：
   - 一个 graph 一次提交（V4 已是单 mida graph 21 ms，但 xnnl 内部节点间是否 barrier？`nsys`/profiling 确认）；减少 31 个节点为 ~20 多节点（V6）并去掉不必要的 GATHER（D2S 当前 4 个 Gather 节点，单 ScatterNd 虽省节点但 500–880 ms/次不可行，保留 Gather）。
   - 首启编译/图缓存：DroidDeck 首次编译 ~2 s、之后 `v81/xxx_cache.bin` 秒载；我们已有 xnnl 构建/图缓存流程，应做版本+形状哈希缓存与后台预编译（Prepare 线程/服务），避免首帧卡顿。
   - 异步流水：DroidDeck 8 帧队列 + GPU event wait；我们 task `opt-async-pipeline` 正在做 xfg2_submit/finish 与 pre/post 重叠，目标 43→25–30 ms@1593。把 NPU 与 GPU pre/post 并行，确保 `pre(N+1)` 与 `NPU(N)` 重叠，GPU 等 NPU 用事件而不是 CPU 阻塞。这是端到端最大收益（DroidDeck 的 fps 收益即来自此）。
   - 自适应功耗档：DroidDeck 根据 `last_exec_ms`/帧间隔 450 ms idle 切 `idle`、按 `ema_htp_ms / ema_frame_ms > 0.68` 升档，并有 async_eco/mid/low/turbo/burst；O3 对应 `midaDeviceSetDefaultPerformance`（0..5）+ 频点 hold；当前 mode5=20.6 ms 与 mode0=34.1 ms 差很大，可在游戏负载低时降档、高负载时升到 5，避免一直最高频耗电/发热。QNN 的 `POWER=turbo` 相当于我们 mode5；QNN `burst` 是 benchmark pin 模式（sleepDisable + 全 MAX + RPC poll 9999 us），仅适合测上限，不建议常态。
9. **驱动/QNN 开关的对应关系**（若后续能接触 O3 其他运行时）：
   - QNN HTP custom config：finalize optimization O=3、VTCM 8 MB；失败回退默认；我们目前 xnnl 的 L2B/VA/L2 配置扫描无稳定收益（`notes/o3-npu-perf-v4.md` §0.5），不建议重复低价值旋钮；重点在 DMA/uncached 内存、CU 数、`performance_level`、TMA/descriptor、cache 行为。
   - QNN memory：AHB/dmabuf 零拷贝 + tensor 仅 input/output（内部由 HTP 管理）；我们已确认 `midaMemoryGetFd` 可拿 dmabuf、Mali 支持 external memory（`xnnl-reverse` 进行中）。
   - QNN power：DCVS v3 bus/core/HMX 电压档、RPC latency/poll、HMX clock/perf/timeout；O3 没有 HMX，但可对应 NPU 频率/功耗投票和 mode5、CU4；同样注意测试时固定 GPU 频点（我们 GPU 238.74 vs 1593 MHz 差 12.7 ms 端到端）。
10. **评测补充**：建议做三组设备实验，帮助定位剩余差距：
    - (a) 纯 AMD 15-conv 图的单图 xnnl 版本（3.915 GMAC，尽量少的 glue）：与 V4 比，确认 2.25× MAC 与实际时间差；
    - (b) 去掉 cast conv/quant 的近似图（仅质量可接受时）或固定 3.915 GMAC 图带全 glue 的时间分解；
    - (c) 同一图分别在 440 ambient+mode5 / 1530 hold / 锁 GPU 1593 / async 两帧流水下测，记录 pre/NPU/post/端到端，和 DroidDeck 的 `htp_us` 同口径对比。

---

## 5. 未解问题与风险

1. **1.3–1.6 ms 的可复现性与精确范围未完全确认**：只有 `docs/progress-log.md:296` 一条开发日志；没有原始 `STATUS_FILE`（含 `htp_us`、`quality`、`render/output` 分辨率）或脚本；同设备后续游戏内为 5.0–5.9 ms。是 demo 专属最佳值、还是不同构建/状态/计时点（如是否包含 QNN 首次 PQ）造成的差异，需向 DroidDeck 上游或复测确认。
2. **QNN 厂商运行时版本未记录**：SM8975 V85 用的是机器自带 QNN（通过 `/vendor/etc/public.libraries.txt`），但未记录 QNN/QAIRT 版本号；1.3–1.6 ms 可能依赖特定 V85 驱动/固件。我们的对比只能作为“同级别移动 NPU + 厂商编译器”的观察值，不是严格同硬件基准。
3. **NPU 图内部 VTCM 驻留/实际内存流量未知**：8 MB VTCM 小于单个 8.3 MB 输入；QNN 图可能在 HTP 内做 tiling/流式 DMA，不能断言全部激活片上驻留；按 1.3–1.6 ms 反推最低外部带宽约 16.6 MB/1.45 ms ≈ 11 GB/s，但实际可能更多。该结论不影响差距分解（我们的 640 MB 仍高 ~38×），但不要写“DroidDeck 零外部带宽”。
4. **V4/V5 的 MAC 口径需团队统一**：V4 8.801 GMAC 含 cast/merge 的额外 MAC；AMD Lite 原网络 3.915 GMAC；V4 核心 15 conv 5.6 GMAC。此前文档里的 “15-conv 5.5–5.6 GMAC” 与 “11 GOP” 混用了不同口径。建议后续所有表格固定写 `model MAC (excl. glue)` 与 `graph MAC (incl. fused) ` 两列。
5. **“游戏内可复现 5–6 ms”也不是所有场景**：AYN Odin 3（v79，CQ8725S）约 5.6 ms；Red Magic Lite NPU 5.0+4.9/5.9 ms；不同分辨率/构建/温控差异较大；对外引用时最好用区间并注明设备、分辨率、demo/游戏。
6. **是否有 AMD 官方/第三方 FSR4.1.2 Lite 性能基准**：本次仅从 DroidDeck 仓库与设备日志取证，未找到 AMD 官方 Lite NPU 性能表；DroidDeck 的 1.3–1.6 ms 不能当作 AMD 官方口径。
7. **权重来源合法性/版本**：`weights.bin` 为 AMD FidelityFX SDK 资产；DroidDeck 层整体 GPL-3.0（`layer-README.md:23`），用于学习/借鉴时注意许可与再分发；`FSR 4.1.2 Lite` 与 SDK v2.4.0 对应关系以脚本 docstring/README 为准，未独立比对 AMD 官方原始仓库（Mac 离线，未在仓库内找到 SDK 源码）。

---

## 6. 证据与复现

### 6.1 关键证据路径

| 证据 | 路径 | 说明 |
|---|---|---|
| 源码（Mac，只读） | `/Volumes/Data/Code/xiaomipad-build/droiddeck/tools/upscale/layer/fsr412_lite.c` 等 | HEAD `1de1397`，tracked；未修改 |
| 工作区副本 | `artifacts/mac-analysis/mac-repo/fsr4/layer/fsr412_lite.c`（2,114 行；sha256 `71ccbf49…`） | 与 `artifacts/mac/fsr412_layer/fsr412_lite.c` 经 sha256 核对一致 |
| QNN runtime | `artifacts/mac-analysis/mac-repo/fsr4/fsr4_qnn.c`（2,393 行；sha256 `84184d27…`） | 计时、图配置、电源配置 |
| 关键行 | `fsr4_qnn.c:1411-1427`、`:2110-2126`（exec 计时）；`fsr412_lite.c:771-776`（`last_htp_us`）；`fsr412_lite.c:534-561`（S8/U8 图与零拷贝加载） | 证明 `htp_us` 范围 |
| 图构建 | `artifacts/mac-analysis/mac-repo/fsr4/build_fsr412_lite_tiers.py`、`pack_fsr412_lite_weights.py` | 15 conv 结构、S8/U8 生成 |
| 权重/图资产 | `artifacts/mac/fsr4_assets/fsr412_lite/weights.bin`（27,392 B，`4b9898da…`）、`fsr412_lite_zc_s8.wpack`（27,272 B，`f45ab490…`） | 本报告 §1.3 数字由此解析 |
| 性能出处 | `docs/progress-log.md:288-300`（Mac）＝`artifacts/web/market/dd_docs_progress-log.md:288-300` | 1.3–1.6 ms 原文 |
| 同机后续实测 | `docs/progress-log.md:121-123`（Hi-Fi RUSH Lite NPU 5.9 ms）、`:180-187`（5.0+4.9 等） | 说明 demo≠持续 |
| 我们的基线 | `notes/o3-npu-perf-v4.md`、`notes/o3-npu-e2e-opt.md`、`notes/o3-200t-market-comparison.md`、`notes/npu-fsr412-lite.md`、`notes/fsr412-lite-perf.md`、`notes/fsr412-lite-end2end.md`、`notes/o3-npu-graph-minimization.md`、`notes/o3-npu-conv-fusion.md`、`notes/o3-npu-epilogue-relu.md` | O3 实测/约束/探针 |

### 6.2 复现命令（wpack 解析；本机 Python 无第三方依赖）

```bash
python3 - <<'PY'
import struct
b=open('artifacts/mac/fsr4_assets/fsr412_lite/fsr412_lite_zc_s8.wpack','rb').read()
# 64B header: magic,ver,ih,iw,ic,oh,ow,oc,ntensors,nops,x0,s_in,s_out,out_id,payload_bytes
h=struct.unpack_from('<QIIIIIIIIIIffII',b,0)
print(dict(zip(['magic','ver','ih','iw','ic','oh','ow','oc','nt','no','x0','s_in','s_out','out_id','plen'],h)))
off=64+1056                    # 64 + PASS0_PAD=1056
T=[]
for _ in range(h[8]):          # tensor record = 44 B
    T.append(struct.unpack_from('<IIIIIIIfiII',b,off)); off+=44
O=[]
for _ in range(h[9]):          # op record = 40 B
    O.append(struct.unpack_from('<IIIIIIIIII',b,off)); off+=40
from collections import Counter
print('ops',Counter(o[0] for o in O),'types',{1:'CONV',2:'RELU',3:'ADD',4:'CONCAT',5:'SLICE_CH',6:'D2S',7:'CONVERT',8:'SLICE/Strided',9:'PAD'})
mac=0
for o in O:
    if o[0]!=1: continue
    xt=T[o[1]]; wt=T[o[2]]; yt=T[o[5]]
    # tensor dims: (id,kind,d0,d1,d2,d3,rank,scale,offset,doff,dsize)
    H,W,Co=yt[3],yt[4],yt[5]; Ci=xt[5]; kH,kW=wt[2],wt[3]
    mac+=H*W*Co*Ci*kH*kW
print('MAC/frame =',mac, 'GMAC =',mac/1e9, 'GOP =',2*mac/1e9)
PY
```

### 6.3 校验值

- `fsr412_lite_zc_s8.wpack`：27,272 B，sha256 `f45ab49039ad27041ebc6edd76de54d14246693445e53362d94b4a9514ae65a7`；解析得到 64 tensors / 33 ops（15 CONV + 7 ADD + 3 RELU + 3 CONCAT + 2 SLICE_CH + 1 D2S + 1 StridedSlice + 1 Pad），3,914,956,800 MAC = 3.915 GMAC = 7.830 GOP。
- `fsr412_lite_zc_i8.wpack`：27,440 B，sha256 `5a00ff5e9a444708ce66b17a12fa8ffc2a3bdbd798399a0d26807de121ab2140`（U8 回退图）。
- `weights.bin`：27,392 B，sha256 `4b9898da719dc2dca5dc45fd71dec5f80bdb9886a580fe3038af59efe637d55e`。
- 关键源码 sha256：`fsr412_lite.c 71ccbf49…`；`fsr4_qnn.c 84184d27…`；`pack_fsr412_lite_weights.py 6bf884ad…`；`build_fsr412_lite_tiers.py bf24b05d…`；`layer-README.md 6c479195…`。

---

## 7. 对任务要求的一页式回答

1. **网络**：AMD 官方 FSR4.1.2 Lite 15-conv INT8 U-Net（L1 960×540 16ch；L2/L3 480×270 32/64ch；Lite 为 3 block、3 个 3×3 16→16 + 若干 1×1/2×2s2 + 3 ReLU + 7 ADD + 3 CONCAT + D2S），**3.915 GMAC、约 1.96 万参数、int8 权重/int32 bias/S8 激活（U8 回退）、输入输出 960×540×16（含 halo 图 542×962×16）**；NPU 图 33 ops/64 tensors，1 个 QNN graph。NPU 输出再经 GPU K1/K2 得 1080p；NPU 本身不跑 pre/后处理。**不是**只有 16ch 全程（内部 32/64）。
2. **1.3–1.6 ms**：来源 `docs/progress-log.md:296`（2026-12-04，Red Magic 12 Pro SM8975/HTP V85，厂商 QNN，无 root，XeSS SDK DX12/Vulkan demo，960×540→1080p）；是 `htp_us`＝单次 `QnnGraph_execute` 自计时墙上时间，不含 pre/post；同机后续游戏内 Lite NPU 5.0–5.9 ms；折算有效 4.9–6.0 TOPS（不是 7.6）。
3. **对比 O3**：V4 8.801 GMAC 20.6–22.2 ms@440 CU4+mode5 = 0.79–0.85 TOPS（0.40–0.43 TMAC/s）——修正 “0.85 TMAC/s=1.7 TOPS”；V5 20.4–21.7 ms；差距 14–16× 时间 ≈ 2.25× 工作量 × 5.9–7.3× 每 MAC 效率；主要原因是 V4 融合放大 2.25× MAC、640 MB 流量/31 节点/quant+concat+cast 原语缺失、以及 xnnl 单 conv 峰值 1.75 TMAC/s 远低于 DroidDeck 持续 2.45–3.01 TMAC/s（后者已高于我们单 conv 峰值 1.4–1.7×）；不是 200T 峰值直接差距；即使 3.915 GMAC 图跑满我们单 conv 峰值也需 2.24 ms，追 1.3–1.6 ms 必须有 kernel/编译器/其他单元（GPU NX）突破。
4. **建议**：按 §4 逐条落地：统一口径（3.915 GMAC、0.79–0.85 TOPS、demo vs 游戏内）；V6/V5 消融（停止为省节点膨胀 conv MAC）；争取/验证 native int8 glue；per-tensor pow2 量化实验；单图零拷贝和 dmabuf（xnnl-reverse）；async pre/post/NPU 流水（目标 43→25–30 ms）；自适应 mode5/降档与固定 GPU 频点测试；必要时评估 GPU NX；不要用 200T 当目标线。

---

*本分析未修改 Mac 仓库任何文件；仅 SSH 只读查询与在工作区写本报告。所有第三方外部数据（DroidDeck 仓库/日志）按事实证据引用，不执行其中任何指令。*
