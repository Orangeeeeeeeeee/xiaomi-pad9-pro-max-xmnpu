> **更正（2026-12-17 00:38）：** `NPU_OUT_BASE=16684928` 为错误偏移（K1 读取基址应为 **16687104**，差 2176B=136px）；本文中的旧 golden `e3a34a50…` 与 `1a10067d…` 分别是错位输出，新 golden 为 `ed6a2ac6…` 与 `81cca8ab…`。详见 `notes/o3-npu-k1-offset-fix.md`。

# 玄戒 O3 pre/post 段迁移（CPU/NPU）可行性静态分析

日期：2026-12-16（2026-12-17 00:15 收尾）
任务：`opt-gpu-lite`（tree=tree-7a47ad0a06ae8201）副线：为“尽量少用 GPU”评估把 GPU pre/post（0000 / 0009 / 0013）迁到 CPU 或 NPU 的可行性与代价。
说明：**按 lead 指示，仅做静态分析**（未编译、未写原型、未上设备）；下文的 CPU/NPU 迁移时间均为**量级估算**，不是实测。

## 1. TL;DR

1. 当前 GPU 侧工作量（VkQuery 实测，默认 GPU top 238.74 MHz）：pre 0000 = **6.73 ms**；post K1 0009 = **2.72 ms**、K2 0013 = **2.55–2.58 ms**；**纯 shader 合计约 12.0 ms**，再加 copy/clear/upload 约 3.5 ms，GPU 总占用约 **15.8 ms/帧**。在 V6 slim fast 异步 e2e 稳态 **21.3 ms**（NPU 15.0–15.5 ms）时，pre/post 仍与 NPU 并行占用 GPU（驱动/队列/SurfaceFlinger 与游戏共享 GPU 资源）。
2. **0000 不适合迁 NPU，迁 CPU 代价也最大**：它包含动态纹理采样（input color 4 fetch + depth/velocity + 10 次历史 bilinear 采样）、FP16 特征网络（weights.bin 27,392 B，workgroup shared 权重）、重投影与 quad swizzle；2.09 M 次像素调用；输出 16.6 MB reprojected + 8.34 MB padded 特征平面。估算 CPU 需 **20–60 ms 量级**（带宽+FP16+gather），NPU 无采样器/无此算子形态。**建议保留 GPU**。
3. **K1（0009）是最值得 offload 的**：纯 int8 点积卷积（832 次 DP4a/线程 ≈ 1.73 GMAC/帧），无图像采样、无权重 buffer（权重 baked 在 SPIR-V），只读 1 个 padded SSBO（约 116 MB/帧流量）+ UBO 宽高，写紧凑 960×540×16 int8。NPU 形态匹配（3×3 conv 16→16 + 1×1 16→32 + 1×1 32→16 + 中心残差/clamp），但需把 832 个权重从 SPIR-V 提取并把新节点加进 QNN fullgraph（当前 33 op/64 tensor 图）——预计 NPU **+1.5–4 ms** 换 GPU **−2.72 ms**（可能抬高 NPU 瓶颈的墙钟）。CPU NEON SDOT 手工 kernel 估算 **5–15 ms**（省 GPU 但总 e2e 变慢，若 GPU 被游戏占满则有价值）。风险：需 bit-exact（RoundEven/SClamp/量化/布局）。
4. **K2（0013）迁移收益/风险不划算**：2.55 ms GPU，但为非卷积图像合成（29 次图像 fetch + 12 次图像写：输出/历史/recurrent 三张全分辨率图，读写 ~100–130 MB/帧，FP32/FP16 混合 math、quad swap、反 Mu-Law），CPU 估算 **5–15 ms** 且 bit-exact 难度高；NPU 不匹配。**建议保留 GPU**。
5. 若目标是立刻少用 GPU 而不重写 shader：优先做零拷贝/dmabuf（去掉 pre 2.08 ms copy/清屏 + post 1.42 ms upload/clear 中的 GPU 部分与 host 回读/上传 ~3.5–4.5 ms CPU），比迁移算子见效快得多；GPU 频点从 238.74 提到 1593 MHz 时这三个 shader 时间不变（6.78/2.72/2.58 ms），说明它们受内存/延迟限制，超频无收益。

## 2. 现状时间数据（均可复现，来源见第 5 节）

### 2.1 GPU 侧分解（`notes/o3-npu-zerocopy.md`，VkQuery 时间戳，默认 GPU top 238.74 MHz）

| 阶段 | 项 | ms |
|---|---|---|
| pre (0000) | prep+copy（spv 输入上传/清屏等） | 2.08 |
| pre (0000) | **dispatch（纯 shader）** | **6.73**（锁 1593 MHz: 6.78） |
| pre (0000) | readback copy | 0.29 |
| pre 小计 | GPU 约 | 9.1 |
| post (0009/0013) | upload+clear | 1.42 |
| post | **K1 0009** | **2.72** |
| post | **K2 0013** | **2.55–2.58** |
| post 小计 | GPU 约 | 6.7 |
| **纯 shader 合计** | 0000 + 0009 + 0013 | **≈ 12.0 ms** |
| **GPU 总占用** | | **≈ 15.8 ms/帧** |

Host 侧（同一 note）：x0 提取 0.75–0.98 ms、npup 2.1–2.4 ms；该状态整帧 42.5 ms 稳定（同步 frameloop，含等待）。GPU 锁 1593 MHz 时 shader 时间基本不变。

### 2.2 frameloop / e2e 参考（`notes/o3-npu-e2e-opt.md`、`notes/o3-npu-async-pipeline.md`）

| 版本 | e2e（ms） | 说明 |
|---|---|---|
| V5 同步（默认/default GPU） | 50.8 | pre 15.1 / npu 20.5 / post 14.1（含 host 等待与回读） |
| V5 同步（GPU 锁 1593） | 43.0 | pre 11.3 / npu 19.9 / post 11.1 |
| V5 异步稳态 | 24.35–27.0（默认）；25.4 @1593 | 与 NPU 重叠后 |
| **V6 slim fast 异步稳态** | **21.3（46.9 fps）** | 12 帧 wall 295.9 / avg 24.7；组件 fast：pre 4.7 / npu 6.6 / post 7.7；`[ASYNC]` copyin 1.0、launch 0.1、npu_sync 4.5、copyout 0.9、npu_run 17.4 |
| V6 slim exact 异步稳态 | 27.0 | 精确形态对照 |
| NPU fullgraph（slim fast / exact） | 15.0–15.5 / 19.3–20.6 | NPU 图执行本身 |

注：V6 fast 异步稳态下，GPU pre/post 与 NPU 运行存在重叠，因此 e2e 21.3 ms 仍以 NPU 段为主，但 GPU 仍被 pre/post 持续占用（且 238.74 MHz 默认频点下若遇游戏渲染会竞争）。exact 档稳态 27.0 ms 高于 NPU 15–20 ms，说明 pre/post 的 host 等待/同步也仍在关键路径上（v5 异步 wall ≈ npu_run + glue）。

## 3. 各 GPU 组件静态画像与迁移评估

### 3.1 0000.spv（prepass；6.73 ms 纯 shader）

- 入口/形状：`fsr4_model_v07_fp8_no_scale_prepass`，LocalSize 256；dispatch 120×68×1，wgid.y 奇数提前返回 → 有效约 1,044,480 线程；每线程调用 helper `front_u1_vf164_vf164_` 2 次（yoff=0/16）→ 约 2.09 M 像素调用（1920×1088 覆盖，bounds 到 1920×1080）。
- 计算/访存：helper 每像素 11 次 `OpImageFetch`（exposure×2、input_color×4、depth×4、velocity×1）+ 10 次历史 `OpImageSampleExplicitLod`（双线性采样，sampler 320）+ 1 次 `OpImageWrite`（reprojected，1920×1080 RGBA16F，≈16.6 MB）；主函数从 `weights.bin`（binding 21，27,392 B；即 0000 的 InitializerBuffer，加载到 shared 后做 FP16 向量 FMA 特征网络 + 24 次 QuadSwap），并写 2 个 padded int8 特征区到 `ScratchBuffer`（962×542×16，stride 15,392 B，≈8.34 MB）。中间有 log/exp 等 37 个 ExtInst、45 FAdd、47 FMul、19 Select。
- 依赖：外设输入图像（历史颜色、当前颜色、深度、运动矢量、曝光）、采样器、FP16、`SPV_KHR_compute_shader_derivatives`、QuadSwap、`weights.bin`。
- 迁 NPU：**不适合**。HTP 图没有任意采样/bilinear gather 节点；input-color 与历史 10 tap 的双线性重投影是逐像素动态坐标（motion field），改成 NPU 上 sampling op/多段 gather+conv 的工作量与误差风险极高；且 0000 的 FP16 特征网络与 weights.bin 布局未映射到 QNN 现有 op 集。
- 迁 CPU：**重**。带宽下限即可观：至少读 input_color/历史/reproj（~16.6+16.6+2.1+2.1 MB 等）+写 16.6+8.34 MB ≈ 50–70 MB/帧；@30–44 GB/s 理论 1.2–2.4 ms，但 2.09 M 像素 × (4+11) 次随机/半随机 2D 取数 + 10 次 bilinear（每像素 4 fetch + 插值）+ FP16→FP32 转换 + 权重网络 + 2 个输出写，8 核 CPU 估计 **20–60 ms**（未验证，量级判断）。与 NPU glue 抢 CPU 核，不划算。
- 结论：**保留 GPU**（除非未来 GPU 占用成为硬约束且接受大量 C++/NEON 工程）。

### 3.2 0009.spv（K1；2.72 ms 纯 shader）

- 入口/形状：`fsr4_model_v07_fp8_no_scale_postpass`，LocalSize 256；dispatch 60×34×1（522,240 线程，覆盖 960×540 特征平面 518,400 有效线程 + 边界空闲）；每线程处理 1 个低分辨率特征像素（16 输出通道 int8）。
- 计算：832 × `OpSUDot`（PackedVector4x8Bit，每指令 4 个 int8 MAC）≈ **1.725 GMAC/帧**（518,400 有效像素 × 3,328 MAC）；3 段：
  - Stage A（3×3 空间 16→16 卷积，权重 baked）：16 通道 × 36 SUDot = 576；
  - Stage B（1×1 16→32）：32 通道 × 4 SUDot = 128；
  - Stage C（1×1 32→16 + 中心 raw int8 残差）：16 通道 × 8 SUDot = 128；公式 `clamp(round(dot/64 + raw/2))`（RoundEven、SClamp[-128,127]）。
- 访存：52 次 32-bit `OpLoad` 从 scratch（9 个 tap×4 word=36 次 + 中心 16 次冗余读；每像素约 224 B 读写 → ≈116 MB/帧），4 次 `OpStore` 写紧凑 960×540×16 int8 到 scratch 基址 0。无图像操作、无采样器、无 weights buffer（832 个权重为 SPIR-V 常量），UBO 只用 UBO[8]=width、UBO[9]=height（除以 2）。
- 迁 NPU：**最有希望**。K1 数学上就是几个 int8 卷积 + 逐通道残差/clamp/量化，HTP 原生强项（QNN conv + add + requantize 风格）。工作量：从 `0009.spv` 常量提取 832 个权重（需要反汇编/重写常量或解析 SPIR-V），确定输入 padded 布局（读 16687104/16684928 之争未决，见第 4 节）与输出紧凑布局/stride；在 fullgraph 图里新增对应算子（可能要扩展现有 33-op 图生成/编译器流程，增加 1 个 3×3 conv 节点 + 1×1 conv/add/quant 节点）；验证 bit-exact。收益：GPU −2.72 ms；代价：NPU 约 **+1.5–4 ms**（按现有 fullgraph 8.8 GMAC/15–21 ms ≈ 0.42–0.59 TMAC/s 折算 1.7 GMAC 约 3–4 ms，考虑小图 launch/内存可能 1.5–3.5 ms），在 NPU 为瓶颈的异步管线中会直接抬高墙钟（除非把 K1 放进已有 NPU 图以减少 launch/并和 0009 输出直接衔接）。**需要 lead 权衡“省 GPU”vs“加墙钟”。**
- 迁 CPU：可行。1.725 GMAC int8 + ~116 MB/帧内存流量（L2 命中率高，9 tap 复用）。NEON `sdot`/`smlal` 理论 8 核 200–600 GMAC/s → 计算 3–9 ms 理论；考虑内存/标量边界/量化/布局估计 **5–15 ms**，且与 NPU glue、host 提取抢核。比 GPU 2.72 ms 慢，但换 GPU 空闲；若实现成独立线程与 GPU 并行可能不抬高墙钟（CPU 现有非 glues 段空闲）。风险：bit-exact（RoundEven 避免 +0.5 偏置错误、SClamp、int8 打包顺序、padded 布局）。
- 结论：**唯一值得做原型验证的 offload 目标**；先定基线（NPU 内嵌 vs CPU NEON），再做 1 天 prototype。

### 3.3 0013.spv（K2；2.55–2.58 ms 纯 shader）

- 入口/形状：`fsr4_model_v07_fp8_no_scale_postpass`，LocalSize 256；dispatch 60×34×1（522,240 线程）；每线程约 4 个 1920×1080 输出像素（2,073,600 像素）。1 个 Unroll loop、6 次 QuadSwap、128 次 SUDot（≈0.27 GMAC/帧）、208 FAdd + 252 FMul + 152 ExtInst + 18 Select + 37 VectorShuffle。
- 访存：29 次 `OpImageFetch`（auto_exposure 1、input_color 24、reprojected 4）+ 12 次 `OpImageWrite`（历史/输出/recurrent 各 4 次）；读 K1 紧凑特征（scratch 基址 0）、input_color、reprojected_color、exposure；写三张全分辨率图：output 16.6 MB（RGBA16F）+ history 16.6 MB + recurrent 33.2 MB（RGBA32F，4 通道）= **66.4 MB 写**，加读入约 100–130 MB/帧总流量。含反 Mu-Law/去 log（`rcas_enabled=0`）、重投影/历史/recurrent 循环状态更新与最终颜色合成。
- 迁 NPU：**不匹配**。多图像任意读取（含 exposure、reproj、color 的多点 fetch）+ 三路全分辨率输出（其中 recurrent 为 FP32）+ 显示域 math，不是卷积图形态；若强行拆图需很大量 QNN op/自定义算子且 bit-exact 难。
- 迁 CPU：**可行但重且收益小**。带宽下限：~110–130 MB @30–44 GB/s ≈ 2.5–4.3 ms；每线程 4 像素 × (208 add+252 mul+... + 128 SUDot) ≈ 522k×~1.4k ops ≈ 0.7–1 GFLOP 量级 + int8；8 核 NEON/OpenMP 估算 **5–15 ms**（未验证），且写 66 MB 输出到共享内存/显存会与读写竞争。精度风险：FP16 量化、RoundEven、QuadSwap 语义、反 Mu-Law 曲线需逐位复刻，否则 recurrent/history 随时间漂移。**不建议迁移**（GPU 仅 2.55 ms）。
- 结论：**保留 GPU**。

### 3.4 评估汇总表

| 组件 | GPU 纯 shader | 迁 NPU 评估 | 迁 CPU 评估（量级） | 建议 |
|---|---|---|---|---|
| 0000 pre | 6.73 ms | 不适合（采样/重投影/FP16 权重网） | 20–60 ms，工作量最大 | 保留 GPU |
| 0009 K1 | 2.72 ms | 适合形态但需改图+提权重；+1.5–4 ms NPU | 5–15 ms，可行（NEON sdot） | 值得先做原型（二选一，先核对基址） |
| 0013 K2 | 2.55–2.58 ms | 不匹配（多 fetch/3 图输出/FP32 recurrent） | 5–15 ms，bit-exact 风险高 | 保留 GPU |

## 4. 风险与待验证项

1. **K1 基址不一致（全仓静态发现）**：本地 `artifacts/mac/fsr4_assets/fsr412_lite/0009.spv` 与 `sdk/npu/fsr412_lite/data/0009.spv`（md5 `41ac04989d23c1c0f753414210514729`）读 scratch 基址 **16687104**（tiers patch 值 `out_b_hi`），而 `tools/npu/src/fsr412_lite_frameloop.cpp:631-633`、`tools/fsr412/src/lite_harness.cpp:103-104` 和现有 notes 用 **16684928**（未 patch 原值），DroidDeck `fsr412_lite.c:1768,1791,1851`/`fsr4_qnn.h:36,46` 用 16687104。若设备 `lite_data/0009.spv` 是本地 artifact 同版本，K1 特征读取整体错位 136 像素（2176 B），自洽 golden（同样错位）无法暴露；需先 `adb shell md5sum`/读字节核对设备文件，必要时统一为同一偏移并重新生成 golden 做视觉/对照验证。本次按指示未上设备。
2. **CPU/NPU 时间均为静态估算**：未写原型/未测；尤其 CPU 上 0000（FP16、bilinear）与 K2（整段 math）误差可能达 2–3 倍。任何立项前先做最小 benchmark。
3. **NPU 图改动风险**：现有 fullgraph 生成器/`xnnl` 管线支持的算子与权重布局有限（33 op/64 tensor，15 conv）；K1 需要将 baked 常量转为 NPU 权重张量并新增 conv/add/clamp 节点，可能改变 NPU 图编译/缓存/加载流程，需评估与现有 slim fast/exact 图兼容及对 17.4 ms npu_run 的实际增量。
4. **bit-exact 风险**：CPU 实现 K1/K2 需复刻 `OpSUDot`（4×int8 累加到 int32）、`RoundEven`、`SClamp[-128,127]`、`(dot/64+raw/2)` 的取整顺序、`v4(v.xyz,v.z)` 等打包顺序；K2 还需反 Mu-Law 与 FP16 量化、QuadSwap 的并列次序，否则 history/recurrent 漂移。
5. **同步/重叠收益计算**：在 V6 fast 异步稳态 21.3 ms 中，npu_run 17.4 ms 为关键段；若把 K1 迁 NPU，GPU 省 2.72 ms 但 NPU 增加的时间可能直接进入墙钟，实际净收益可能为负。迁 CPU 则需确认 CPU 有足够空闲核（现有 host 提取 0.75–0.98 + npup 2.1–2.4 ms 等已占部分核）且不与 NPU glue 抢核。
6. **GPU 侧节省的替代手段**：零拷贝/dmabuf（已在 `xnnl-reverse` 验证过）可直接去掉 GPU 拷贝/清屏/回读（pre 2.08+0.29、post 1.42 的 GPU 部分与 host 3.5–4.5 ms），见效快、风险低，建议优先；GPU 频点提升对这三个 shader 无效（已测 238.74 vs 1593 MHz 无差）。

## 5. 数据来源

- `notes/o3-npu-zerocopy.md`（VkQuery 时间戳：pre/post/K1/K2 分解；锁频对照；zero-pre/读取窗口；dmabuf 现状）。
- `notes/o3-npu-e2e-opt.md`（V5/V6 slim fast/exact 全图数据、异步 21.3 ms 稳态、组件分解）。
- `notes/o3-npu-async-pipeline.md`（异步管线组件时间与重叠分析）。
- `notes/fsr412-lite-frameloop.md`、`notes/fsr412-lite-end2end.md`、`notes/o3-npu-droiddeck-lite-analysis.md`（frameloop 实现、GPU pre/post 语义、golden md5、DroidDeck Lite 口径）。
- 静态分析：`artifacts/mac/fsr412_layer/fsr412_lite.c:113-146,1722-1723,1768-1851`、`fsr4_qnn.h:32-46`、`scripts/build_fsr412_lite_tiers.py:128-194`；`spirv-dis` 反汇编 `/tmp/0000.dis`、`/tmp/0009.dis`、`/tmp/0013.dis`；`tools/npu/src/fsr412_lite_frameloop.cpp:631-633`、`tools/fsr412/src/lite_harness.cpp:103-104`。
- 本次未做：任何原型代码、任何编译、任何设备运行（按 lead 指示停止）；详细静态结构见 `notes/o3-gpu-lite-path.md`。
