> **更正（2026-12-17 00:38）：** `NPU_OUT_BASE=16684928` 为错误偏移（K1 读取基址应为 **16687104**，差 2176B=136px）；本文中的旧 golden `e3a34a50…` 与 `1a10067d…` 分别是错位输出，新 golden 为 `ed6a2ac6…` 与 `81cca8ab…`。详见 `notes/o3-npu-k1-offset-fix.md`。

# FSR 4.1.2 Lite 在小米平板9 Pro Max（XRing O3）上的端到端混合实现

日期：2026-12-16。目标：按用户要求把 FSR 4.1.2 Lite 的神经网络部分放在 O3 NPU 上执行，
其余特殊 pass 放在 Mali GPU（Vulkan）上；验证整条 960×540 → 1920×1080 链路。

## 1. 结论

- **已完成端到端真机运行**：prepass（GPU 0000.spv）→ NPU 15 层 conv-int8 网络（xnnl）→ K1（GPU 0009.spv）
  → K2（GPU 0013.spv）→ 1920×1080 RGBA16F 输出。设备：Mali-G2-Ultra-NX MC16（Vulkan 1.4.345）+
  XRing O3 NPU（libxnnl/libxnumd，root 下 /dev/hpc-* 可访问）。
- NPU 网络本身：540×960×16 int8 输入，15 个 conv（3×3/1×1/2×2 stride2/k1s1），中间 ReLU（饱和截断）、
  concat、残差 add、depth_to_space2+残差，与 `tools/npu/lite_ref.py` **逐字节一致（ndiff=0/8,294,400）**，
  同输入 64×40、16×16 也逐位一致（见 notes/npu-fsr412-lite.md、notes/xnnl-conv-abi.md）。
- GPU pass 数值：lavapipe 主机 vs Mali 真机 prepass 输出 x0 仅 51/8,294,400 元素差 ±1 LSB（定点舍入边界），
  reproj 最大差 4.9e-4（fp16 舍入）；整链输出对齐良好：与最近邻 2× 上采样 RGB 的 RMSE=0.0153（修正前错位值 0.0218），
  R 通道相关 0.9985（旧 0.9953）（边界细节），Laplacian 方差 3.32e-4（旧错位值 7.14e-4）（最近邻 1.98e-4；双线性 1.91e-5 → FSR 细节增强明显），
  输出范围 [0.080, 0.950]，NaN/Inf=0；输出通道 3 恒等于通道 2（K1/K2 的 w=z 行为，Lite 输出的
  alpha/recurrent 约定；用于 LF 时需把 alpha 当 RGB 之外的第 4 通道处理）。
- 计时（真机，单帧进程级）：
  - `lite_harness pre`：总 ~171 ms；其中驱动/资源/pipeline ~136 ms，录制 ~21 ms，**GPU 执行 ~14 ms**。
  - NPU 15 层：总 ~279 ms；其中 15 次 launch+sync 打印合计 ~37 ms（单层 1.4–4.5 ms），其余为
    权重 reorder（xnnlConvDataReorder）、host↔device 上传、逐层 memcpy 与 CPU 胶水算子。
  - `lite_harness post`（K1+K2）：驱动/资源 ~225 ms，录制（含 staging 拷贝）~49 ms，**GPU 执行 ~14 ms**。
  - 一次完整帧（pre+NPU+post）约 0.85–1.0 s（含每进程初始化与 8–25 MB 数据搬运）；
    稳态 GPU 计算仅 ~28 ms/帧、NPU launch ~37 ms/帧，**性能优化重点是去掉 memcpy/reorder 与进程开销**。

## 2. 数据流（与 DroidDeck fsr412_lite.c 的 NPU 零拷贝路径一致，单帧 reset=1）

1. **prepass（0000.spv, entry `fsr4_model_v07_fp8_no_scale_prepass`, dispatch 120×68×1）**
   - 输入（binding）：history(0,采样)、velocity(1)、depth(2)、input_color(3)、recurrent(4)、exposure(17)、
     InitializerBuffer(21=weights.bin 27392 B)、ScratchBuffer(141)、UBO(257,104 B)、sampler(320)；
     输出：rw_reprojected_color(131, storage image RGBA16F 1920×1080)、ScratchBuffer 基址 0 的 padded 区域。
   - 对 input_color 做逆显示曲线 `log(1+150*x)*0.1174`（exposure=1 时），写 reproj 为 `vec4(v.xyz, v.z)`
     （第 4 通道=第 3 通道，与实测一致）；将 960×540×16 的 int8 特征写入 **padded 962×542**：
     像素 (x,y) 16 字节位于 `16*(x+1)+15392*(y+1)`（行 stride 15392=962×16），通道已按
     `round(clamp(x))` 转 int8。第一帧 reset=1 时不采样 history/recurrent（`_512` 分支）。
2. **NPU（xnnl，输入取 scratch 中 x0 连续抽取 960×540×16 int8；输出 padded 写回 scratch 基址 16684928）**
   - 15 卷积 = `fsr412_lite` 网络：l1_c3(3×3s1p1), l1_e(1×1→32), l1_f(1×1→16)+残差 x0,
     l1_d_lo/hi(k2s2 两半输出), l2_c3(3×3s1p1), l2_e(1×1→64), l2_f_lo/hi(1×1→16)，concat(32→64? 实为 16+16),
     l3 同构（concat、残差 add、两路 up 1×1→64），最后 depth_to_space2 + 残差 r。
   - 定点值域与量化：int8 输入 scale=1/32，权重 per-channel scale(1/2048)，输出 scale=1/32；
     RNE 舍入；`xnnlConvCreateGraph` 12 参 ABI 与 epilogue 配置见 notes/xnnl-conv-abi.md
     （关键：epl args `(xScaleMode=1,xBiasMode=0,0,0,0,0,0,0,cScaleMode=1,cBiasMode=0)`；
     量化 conv 需 xnnlConvDataReorder 生成的 SDP 数据；k3s2 的 OH 必须满足整除约束，270×480 时用 pad 272×480 规避）。
3. **K1（0009.spv, entry `fsr4_model_v07_fp8_no_scale_postpass`, dispatch 60×34×1）**
   - 从 scratch 偏移 **16684928** 的 padded 布局读 3×3/2×2 邻域（带 TC 坐标越界检查），做输出合成/锐化
     以及反曲线等，写回 scratch 基址 0 的 960×540×16 连续 feature plane（`_wb=((y*960)+x)*4` words）。
4. **K2（0013.spv, 同 entry、同 pass10 pipeline layout/绑定）**
   - 读 scratch 基址 0 的 960×540×16、input_color(3)、reproj(9)、exposure(17)；
     写 history(129)、output(130)、recurrent(134，storage 格式 **Rgba32f**，故宿主图像用 R32G32B32A32_SFLOAT)；
     每线程写 2 个输出像素；输出 1920×1080 RGBA16F。

## 3. 本仓库实现与文件

- `tools/fsr412/src/lite_harness.cpp`：自写 Vulkan 计算 harness（不依赖 DroidDeck 层）。
  - 设备特性：`shaderFloat16`, `shaderInt8`, `storageBuffer8BitAccess`, `uniformAndStorageBuffer8BitAccess`,
    `shaderIntegerDotProduct`, `shaderStorageImageWriteWithoutFormat`, `computeDerivativeGroupLinear=1`
    （扩展 `VK_KHR_compute_shader_derivatives`；注意 Mali **支持 Linear 不支持 Quads**，而 DroidDeck 层用
    `computeDerivativeGroupQuads` 判定导致本机拒绝 Lite，自建 runner 必需开启 Linear）。
  - 模式：`pre --data <spv+weights 目录> --in <vcol.rgba16f> --out <dir>` 与
    `post --data ... --in <vcol.rgba16f> --out <dir>`（`post` 从 `--out` 目录读 `reproj.rgba16f` 与
    `x0_npu.bin`）。`pre` 输出 `x0.bin`(960×540×16)、`reproj.rgba16f`(1920×1080)、`vcol.rgba16f`。
  - 资源：vcol 960×540 RGBA16F、vmv 960×540 RG16F(=0)、vdep 960×540 R32F(=0.5)、HISTORY/REPROJ/OUT
    1920×1080 RGBA16F、RECURRENT 1920×1080 RGBA32F、EXPOSURE 2×1 R32F（清 1.0）、scratch 25,030,656 B、
    weights 27,392 B、UBO 104 B（`L4OptConsts`：inv_size=1/1920,1/1080；scale=2,2；inv_scale=0.5,0.5；
    tex_size=1920,1080；max_render_size=960,540；width/height_lr=960/540；reset=1；mv_scale=1/960,1/540；
    pre_exposure=previous=1；rcas_enabled=0/sharpness=0）。
  - 主机编译：`g++ -O2 -std=c++17 -I nx/third_party/Vulkan-Headers/include tools/fsr412/src/lite_harness.cpp -o /tmp/lite_harness_host /usr/lib/x86_64-linux-gnu/libvulkan.so.1 -Wl,-rpath,/usr/lib/x86_64-linux-gnu`
    （lavapipe：`VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.json`；lavapipe 具备全部特性）。
  - Android 编译：`aarch64-linux-android35-clang++ -O2 -std=c++17 -I nx/third_party/Vulkan-Headers/include -fPIE -pie tools/fsr412/src/lite_harness.cpp -o lite_harness -lvulkan -Wl,--allow-shlib-undefined`
    （必须用 API≥24 的工具链如 android35 才有 libvulkan stub；NDK 自带旧 Vulkan 头缺 KHR derivatives 结构，
    需用 nx 下 1.4.341 头覆盖）。
- `tools/fsr412/make_test_input.py`：生成 960×540 RGBA16F 合成测试图（渐变+棋盘+圆形，写 `/tmp/ftest/vcol.rgba16f`）。
- `tools/fsr412/lite_demo.py`：统计与 PNG 对比（双线性/最近邻/输出、裁切对比图）。
- 设备端 NPU 二进制：`tools/npu/src/fsr412_lite_npu.cpp` + `lite_weights.bin`（导出脚本
  `tools/npu/export_lite_weights.py`，权重来自 `fsr412_lite_zc_s8.wpack`/`fsr412_lite.c` 的 15 层，
  见 notes/npu-fsr412-lite.md）。运行：
  `LD_LIBRARY_PATH=/data/local/tmp/fsr4_npu/lib:/vendor/lib64:/system/lib64 lite_harness` 与
  `fsr412_lite_npu --h 540 --w 960 --input x0.bin --output x0_npu.bin --weights lite_weights.bin`。
- 演示产物：`out/fsr412_lite_demo/`（input_960x540.png、nearest_1080p.png、bilinear_1080p.png、
  lite_o3_1080p.png、crop_bilinear_vs_lite.png、stats.json）。
- SDK 副本：`sdk/npu/fsr412_lite/`（导出的权重/runner 源码+二进制、lite_harness.cpp、脚本、demo PNG）；
  `sdk/npu/fsr412_lite/lite_harness` 为 arm64 可执行文件；SPIR-V 位于 `sdk/npu/fsr412_lite/spv/`
  或 `artifacts/mac/fsr4_assets/fsr412_lite/`（0000/0009/0013.spv、weights.bin 27392 B）。

## 4. 复现步骤（真机）

```bash
A="adb -s 192.168.233.158:5555"
# 1) 测试输入
tools/mlvenv/bin/python3 tools/fsr412/make_test_input.py /tmp/ftest/vcol.rgba16f
# 2) 推送
$A push lite_harness /data/local/tmp/fsr4_npu/lite_harness
$A push artifacts/mac/fsr4_assets/fsr412_lite/{0000,0009,0013}.spv
$A push artifacts/mac/fsr4_assets/fsr412_lite/weights.bin /data/local/tmp/fsr4_npu/lite_data/
$A push /tmp/ftest/vcol.rgba16f /data/local/tmp/fsr4_npu/ftest/vcol.rgba16f
# 3) pre（GPU prepass）
$A shell 'cd /data/local/tmp/fsr4_npu && export LD_LIBRARY_PATH=/data/local/tmp/fsr4_npu/lib:/vendor/lib64:/system/lib64;
  ./lite_harness pre --data lite_data --in ftest/vcol.rgba16f --out ftest'
# 4) NPU 15 层（读 ftest/x0.bin 写 ftest/x0_npu.bin）
$A shell 'cd /data/local/tmp/fsr4_npu && export LD_LIBRARY_PATH=/data/local/tmp/fsr4_npu/lib:/vendor/lib64:/system/lib64;
  ./fsr412_lite_npu --h 540 --w 960 --input ftest/x0.bin --output ftest/x0_npu.bin --weights lite_weights.bin'
# 5) post（GPU K1+K2，读 ftest/reproj.rgba16f + ftest/x0_npu.bin，写 ftest/out.rgba16f）
$A shell 'cd /data/local/tmp/fsr4_npu && export LD_LIBRARY_PATH=/data/local/tmp/fsr4_npu/lib:/vendor/lib64:/system/lib64;
  ./lite_harness post --data lite_data --in ftest/vcol.rgba16f --out ftest'
# 6) 取回并评估
$A pull /data/local/tmp/fsr4_npu/ftest/out.rgba16f /tmp/ftest_dev/out.rgba16f
tools/mlvenv/bin/python3 tools/fsr412/lite_demo.py /tmp/ftest_dev/out.rgba16f /tmp/ftest/vcol.rgba16f out/fsr412_lite_demo
```

## 5. 尚未完成 / 下一步（性能与工程化）

1. **NPU 提速（最高优先）**：消除每层 host↔device 拷贝（直接传设备 VA、中间结果留在 NPU 内存）、
   缓存每层 reorder 后的权重/SDP（启动时一次）、把 ReLU/concat/add/depth_to_space 融合为 NPU 可执行算子或用
   向量化 CPU 实现；预计可把 280 ms 降到 <60 ms。可试 `midaLaunchConfig.cu_num`/`performance_level`
   （当前 cu_num=1；未测）与减少同步（多 subgraph async 流水）。
2. **GPU/CPU 工程化**：把 pre/post 做成常驻进程或 Vulkan 层（复用 device/image/pipeline；staging 持久化，
   零拷贝 AHB/dmabuf 与 NPU scratch 共享），稳态 GPU 计算 ~28 ms/帧可继续优化；避免逐帧 25 MB scratch 清零/上传。
3. **接入 DroidDeck 层**：`fsr412_lite.c` 已有 NPU 同步/异步路径（run_spd→pass1→NPU→K1→K2→vout），
   只需替换 NPU 后端为 libxnnl 实现并处理本机 GPU 的 `computeDerivativeGroupLinear` 检测；
   本 harness 已证明 Shader+数据布局可行。
4. **alpha/recurrent 语义**：目前输出通道 3=通道 2（官方 Lite 设计如此）；若上游需要 alpha 保真，需确认
   DroidDeck 层对 output/recurrent RGBA 的语义（Alpha 与 HDR/后处理联动）在 FSR4.1.2 中的处理。
5. 动态分辨率/其他分辨率（非 960×540→1920×1080）需另测：0000/0009/0013 的 SPIR-V 内常量以 1080p 为准。
