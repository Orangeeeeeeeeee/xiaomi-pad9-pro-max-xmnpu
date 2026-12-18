> **更正（2026-12-17 00:38）：** `NPU_OUT_BASE=16684928` 为错误偏移（K1 读取基址应为 **16687104**，差 2176B=136px）；本文中的旧 golden `e3a34a50…` 与 `1a10067d…` 分别是错位输出，新 golden 为 `ed6a2ac6…` 与 `81cca8ab…`。详见 `notes/o3-npu-k1-offset-fix.md`。

# 玄戒 O3 Mali 全 GPU 路径（FSR 4.1.2 Lite，12 SPIR-V pass）静态调查报告

日期：2026-12-16（2026-12-17 00:15 收尾）
任务：`opt-gpu-lite`（tree=tree-7a47ad0a06ae8201）；状态：**按 lead 指示暂停在静态分析阶段**，未编译、未上设备、未在 `tools/gpulite/` 建代码。

## 结论（一句话）

全 GPU 模式要求 GPU 直接跑全部 12 个 pass（0010、0000、0001–0009、0013）；当前唯一有实测的 3 个 shader（0000/0009/0013）纯 shader 合计已达 **12.0 ms**，剩余 9 个 pass（含 15-conv 网络在 GPU 上的 SPIR-V 实现）未测但预计不会低于 NPU 全图 15 ms；加上 Mali 算力/带宽限制与占 GPU 主渲染，这条路线不作为 NPU 主线的替代，仅保留“若需混合/市面对比”的静态数据。

## 1. 12-pass GPU 模式清单（来源：`artifacts/mac/fsr412_layer/fsr412_lite.c:113-146` 的 `kL4Passes` 表）

`fsr412_lite.c` 头注释：Ludashi AMD FSR 4.1.2 Lite INT8 Pipeline（GPU DP4a + Hexagon HTP v81 NPU）；**GPU mode (use_npu=0) 直接在 GPU 上跑全部 12 个 compute pass**，NO shaderInt8 required（DP4a 由 `SPV_KHR_integer_dot_product` 的 `OpSDot`/`OpSUDot` 指令表达），`weights.bin` 27,392 B。

| idx | SPIR-V | entry（GPU mode） | dispatch | UBO | 备注（来自 pass 表） |
|---|---|---|---|---|---|
| 0 | 0010.spv | （未静态提取） | 15×9×1 | 256 / 32 B | 6 bindings；quad ops（sg32） |
| 1 | 0000.spv | `fsr4_model_v07_fp8_no_scale_prepass` | 120×68×1 | 257 / 104 B | 11 bindings；quad ops（sg32） |
| 2 | 0001.spv | （未提取） | 94×1×1 | — | 网络 pass |
| 3 | 0002.spv | （未提取） | 30×135×1 | — | 网络 pass（未逐 Op 分析） |
| 4 | 0003.spv | （未提取） | 94×1×1 | — | 网络 pass |
| 5 | 0004.spv | （未提取） | 47×1×1 | — | 网络 pass |
| 6 | 0005.spv | （未提取） | 8×270×1 | — | 网络 pass |
| 7 | 0006.spv | （未提取） | 47×1×1 | — | 网络 pass |
| 8 | 0007.spv | （未提取） | 8×270×1 | — | 网络 pass |
| 9 | 0008.spv | （未提取） | 94×1×1 | — | 网络 pass |
| 10 | 0009.spv | `fsr4_model_v07_fp8_no_scale_postpass` | 60×34×1 | 257 / 104 B | K1 postpass（9 bindings） |
| 11 | 0013.spv | `fsr4_model_v07_fp8_no_scale_postpass` | 60×34×1 | 257 / 104 B | K2 postpass（复用 dsl10，9 bindings） |

- 本地 12 个 SPIR-V 均存在于 `artifacts/mac/fsr4_assets/fsr412_lite/`（0000..0010、0013）；`sdk/npu/fsr412_lite/data/` 仅有 0000/0009/0013 + weights.bin。
- 体积：0000.spv 97,808 B（md5 4a5ccaab…）、0009.spv 104,052 B（md5 41ac0498…）、0013.spv 57,232 B（md5 79f1a045…）；0002/0005/0007 等在 121–279 KB 量级（未逐 Op 分析）。
- 绑定布局（DroidDeck 经典 descriptor set，`fsr412_lite.c:113-146`）：0000 用 sampled {0 history,1 velocity,2 depth,3 color,4 recurrent,17 exposure}、storage buffer {21 weights.bin,141 scratch}、storage image {131 reprojected}、UBO 257（104 B）、sampler 320；K1/K2（0009/0013）用 sampled {3 color,9 reprojected,17 exposure}、storage image {129 history,130 output,134 recurrent}、storage buffer {141 scratch}、UBO 257、sampler 320。

## 2. 本地静态分析（`spirv-dis`，脚本解析 `/tmp/0009.dis` 等）

### 0000.spv（prepass）
- 能力：`Shader`、`ComputeDerivativeGroupLinearKHR`、`Float16`、`StorageImageWriteWithoutFormat`、`GroupNonUniform`、`GroupNonUniformQuad`；扩展 `SPV_KHR_compute_shader_derivatives`；`LocalSize 256 1 1`，`DerivativeGroupLinearKHR` 执行模式。入口 `fsr4_model_v07_fp8_no_scale_prepass`；另含 helper `front_u1_vf164_vf164_`，每线程调用 2 次（yoff=0/16）。
- 几何：lid swizzle 成 16×16 像素块；wgid.y 为奇数的组提前返回（半数组空闲）。120×68 网格 → 有效约 1,044,480 线程 × 2 次 helper = 2,088,960 像素调用，bounds 检查覆盖 1920×1088 → 1920×1080。
- 行为：从 `weights.bin`（InitializerBuffer，binding 21）加载权重到 workgroup shared（QW，256+16 words，barrier 同步）做 FP16 特征计算；helper 用图像采样/取数：auto_exposure 2、input_color 4、depth 4、velocity 1 次 `OpImageFetch`，history 10 次 `OpImageSampleExplicitLod`（bilinear），并按 `log(1+150*x)*0.1174` 曲线 + 重投影/历史混合计算；写 `rw_reprojected_color`（1920×1080 RGBA16F，`v4(v.xyz,v.z)`）与 padded 16×int8 特征平面到 `ScratchBuffer` 基址 0（962×542×16，行 stride 15,392 B，写到 `16*(x+1)+15392*(y+1)` 附近布局；共 2 次 scratch store/线程）。主函数有 24 处 `OpGroupNonUniformQuadSwap`、45 FAdd/47 FMul/37 ExtInst/19 Select（helper）。
- UBO（binding 257）访问索引：{0:2,1:4,2:5,3:1,4:1,5:4,8:3,9:3,10:2,11:1,12:1,13:1,14:1}。

### 0009.spv（K1 postpass）
- 能力：`Shader`、`DotProductInput4x8BitPacked`、`DotProduct`；扩展 `SPV_KHR_integer_dot_product`；`LocalSize 256 1 1`；无图像操作、无权重 buffer（权重全部 baked 进 SPIR-V 常量），仅 UBO 取 UBO[8]=width、UBO[9]=height（除以 2 得低分辨率特征尺寸 960×540）。
- 几何：lid swizzle 16×16 tile；`p = wgid.xy*16 + (x,y)`；p ≥ (960,540) 提前返回；`tc = p-(1,1)`；3×3 邻域 9 个 tap（每 tap 边界检查后从 scratch 读 4 个 word = 16 个 int8 通道），再加中心像素原始字节 16 次冗余 word load（4 words × 4 次），共 **52 次 OpLoad**（9×4 + 16）；共 10 个不同像素地址（3×3 + 中心重读）。
- 计算：**832 次 `OpSUDot`（PackedVectorFormat4x8Bit，每个 4 个 int8 MAC）**/线程，64 次 `SClamp`，分三段：
  - Stage A：16 个输出通道 clamp，每通道 36 次 SUDot（9 tap × 4 word = 36 输入），= 3×3 空间卷积 16→16，权重 baked 常量；结果打包为 4 个 word（16 个 int8）。
  - Stage B：32 个输出通道 clamp，每通道 4 次 SUDot（4 个输入 word = 16 通道），= 1×1 16→32 点卷积；输出打包 8 个 word。
  - Stage C（带中心残差）：16 个输出通道 clamp，每通道 8 次 SUDot（Stage B 8 words 的 32 通道）+ 中心原始 16 个 int8（每个 word 右移 24/16/8/0 取字节）；每个通道公式 `clamp(round(16*(float(dot)/1024 + float(raw)/32)))` 即 `round(dot/64 + raw/2)`，范围 `[-128,127]`，4 字节打包成 1 word；写 4 个 word 到 scratch 基址 0 的紧凑 960×540×16 平面：word 偏移 `(p.y*960+p.x)*4`（`(16*p.x+15392*p.y+... )>>2` 的紧凑形式）。
- 读/写地址：读 `16687104 + 16*(tc.x+1) + 15392*(tc.y+1)`（`tc=p-(1,1)` 的 tap 再加回偏移）；写基址 0 紧凑区。**注意：这里读到的是 `16687104`，不是工具里的 `16684928`**（见第 4 节核对项）。

### 0013.spv（K2 postpass）
- 能力：`Shader`、`StorageImageWriteWithoutFormat`、`GroupNonUniform`、`GroupNonUniformQuad`、`DotProductInput4x8BitPacked`、`DotProduct`；扩展 `SPV_KHR_integer_dot_product`；`LocalSize 256 1 1`；1 个 `OpLoopMerge`（Unroll）。
- 静态计数：128 次 SUDot、6 次 QuadSwap、29 次 `OpImageFetch`（auto_exposure 1、input_color 24、reprojected 4）、12 次 `OpImageWrite`（向 history / output / recurrent 各 4 次）；208 FAdd、252 FMul、152 ExtInst、18 Select、37 VectorShuffle。60×34×256 线程组 → 522,240 线程（覆盖 1920×1080 = 2,073,600 像素，约 4 像素/线程）。
- 读：K1 输出的紧凑 960×540×16（scratch 基址 0）、input_color、reprojected_color、exposure；写：最终输出/历史/recurrent（RGBA16F 或 RGBA32F 等，取决于目标纹理格式）。`fsr412_lite.c:1722-1723` 注释：`rcas_enabled=0` 时 0013 做反 Mu-Law 去 log（保持线性 HDR）；`rcas_enabled≠0` 会跳过反 Mu-Law（我们管线固定 `rcas_enabled=0`）。

## 3. 设备能力与已有实测

- 设备：小米 Pad / 玄戒 O3，Mali-G2-Ultra-NX（DDK Avalon-r56p0-15bet0，Vulkan 1.4.345）；`adb -s 192.168.233.158:5555` root，`/data/local/tmp/fsr4_npu/`。
- 历史能力记录（`notes/o3-npu-zerocopy.md`、`notes/fsr412-lite-end2end.md`）：支持 `shaderFloat16`、`shaderInt8`、`storageBuffer8BitAccess`、`shaderIntegerDotProduct`、`shaderStorageImageWriteWithoutFormat`、`computeDerivativeGroupLinear=1`、`VK_KHR_compute_shader_derivatives`；`computeDerivativeGroupQuads` 不支持（DroidDeck 的 Lite 检测看 quads 因此拒绝；但我们的 0000/0009/0013 管线在设备上已跑通——0000/0013 只使用 `OpGroupNonUniformQuadSwap` 与 Linear derivative group，不要求 Quads 执行模式）。
- 实测 GPU 时间（`notes/o3-npu-zerocopy.md`，VkQuery 时间戳，默认 GPU top 238.74 MHz）：pre 0000 dispatch **6.73 ms**（prep+copy 2.08 + readback copy 0.29 → 约 9.1 ms 含拷贝）；post K1 0009 **2.72 ms**、K2 0013 **2.55–2.58 ms**（upload+clear 1.42 → 约 6.7 ms）；纯 shader 合计 **12.0 ms**，GPU 总占用约 **15.8 ms/帧**。锁 GPU 到 1593 MHz 时 shader 时间不变（6.78 / 2.72 / 2.58），说明受内存/延迟限制。
- 全 GPU 路径（12 pass）**没有实测**：按 lead 指示在静态分析阶段暂停，未写 `tools/gpulite/`、未编译、未跑设备。现有 frameloop 是“GPU pre (0000) → NPU 15-conv fullgraph → GPU K1+K2 (0009+0013)”，实测同步/异步 e2e 数据见 `notes/o3-prepost-offload-analysis.md` 与 `notes/o3-npu-e2e-opt.md`。

## 4. 重要核对项：K1 基址常量不一致（静态发现，未上设备验证）

- 本地 `artifacts/mac/fsr4_assets/fsr412_lite/0009.spv` 与 `sdk/npu/fsr412_lite/data/0009.spv`：同 md5 `41ac04989d23c1c0f753414210514729`，反汇编显示 K1 读基址 **16687104**（`= align_up(2*8342464, 4096)`）。
- 我们的 `tools/npu/src/fsr412_lite_frameloop.cpp:631-633`、`tools/fsr412/src/lite_harness.cpp:103-104` 定义 `NPU_OUT_BASE=16684928`（`= 2*8342464`，差 **2176 B = 136 像素**）。
- DroidDeck 源码 `artifacts/mac/fsr412_layer/fsr412_lite.c:1768,1791,1851` 与 `fsr4_qnn.h:36,46` 用 `16687104`（`WL_FSR4_LITE_OUT_OFFSET=16687104u`），`scripts/build_fsr412_lite_tiers.py:128,143,180,186,194` 把原值 `16684928` patch 成 `out_b_hi=16687104`。也就是说本地 artifact 是 tiers patch 版；我们工具沿用了未 patch 的原值。
- 影响：如果设备 `lite_data/0009.spv` 与本地 artifact 相同（16687104），而 NPU 输出由我们写在 16684928，则 K1 的 3×3 特征读取会整体错位 136 像素（输出仍可能“看起来变清晰”，且与同样错位的 host lavapipe 参考逐位一致，所以自洽 golden 不一定能暴露问题）。需核对设备实际 `0009.spv` 的 md5/字节：若是 16687104，要么把 `NPU_OUT_BASE` 改为 16687104（并同步 host 上传/X0 区域/测试），要么换回未 patch 的原版 0009.spv 后重新验证与 DroidDeck 输出/视觉质量。**本次按指示未上设备，未执行该验证。**

## 5. 若恢复全 GPU 探索的实验路线（未执行）

1. 设备只读核对：`adb -s 192.168.233.158:5555 shell 'md5sum /data/local/tmp/fsr4_npu/lite_data/0009.spv /data/local/tmp/fsr4_npu/data/0009.spv 2>/dev/null'`；确认 0000..0013 是否齐全、入口/绑定是否与 pass 表一致（见上表）。
2. 在 `tools/fsr412/src/lite_harness.cpp` 基础上，为 0001–0008、0010 解析 descriptor 布局（每个 pass 的 sampled/storage/UBO/sampler 绑定、UBO 大小与常量、图像格式与中间纹理尺寸）——这部分 chunk 未做，是后续主要工作量。
3. 依次离线跑 12 个 pass（需要重建中间纹理：reprojected/history/recurrent/exposure、padded 960×540 特征等），用 `0000+NPU+0009+0013` 的现有 golden（md5 e3a34a50… 等，见 `notes/fsr412-lite-frameloop.md`）作对照；再计 VkQuery/end-to-end 时间。
4. 注意设备锁 `.devlock`、`LD_LIBRARY_PATH`，不要改 GPU/NPU 频点（如改 gpufreq_top 需恢复 238740000），不要动系统分区。

## 6. 复现/来源

- 源码：`artifacts/mac/fsr412_layer/fsr412_lite.c`、`fsr412_lite.h`、`fsr4_qnn.h`、`scripts/build_fsr412_lite_tiers.py`、`artifacts/mac/fsr4_assets/fsr412_lite/`。
- 现有 harness：`tools/fsr412/src/lite_harness.cpp`（pre 0000 + post 0009/0013，含 `weights.bin` 与输入帧 `frames/f00000.rgba16f`）。
- 反汇编临时文件：`/tmp/0009.dis`（271 KB）、`/tmp/0000.dis`、`/tmp/0013.dis`（可用 `spirv-dis` 重建）。
