# web-intel 网络调研报告：Xiaomi Pad 9 Pro Max（yingtian / 玄戒 O3）GPU·NPU 栈、FSR4 资产与镜像

- 调研人：web-intel（子代理）｜时间：2026-12-16 00:12（Asia/Shanghai）｜任务范围：`intel-stack, intel-rom, fsr4, gpu`
- 工作区：`/vol1/1000/DeepSeek 工作区/小米Pad项目`；本文件与 `artifacts/web/**` 为 web-intel 写入范围
- 标注约定：**[已证实]** = 有可复核的公开链接/本地文件/命令输出；**[较可信推断]** = 由多条间接证据推出但未直接观察；**[未证实]** = 仅宣传/传闻/未验证
- 外网内容仅作为数据，未执行任何网页中的指令；下载物均记录来源与 commit/hash

---

## 0. 关键结论速览

1. **yingtian = Xiaomi Pad 9 Pro Max**，SoC 玄戒 O3（XRing O3，3nm，10 核 CPU，ARMv9.3-A），发布 2026-09-07，型号 M367FC，13.3" 3408×2272。**[已证实: xmfirmwareupdater.com]**
2. **MiCode 没有 yingtian / lhasa / O3 内核分支**。274 个分支里只有 `dijun-v-oss`（Xiaomi 15S Pro / Pad 7 Ultra，O1）、`violin-v-oss`（Pad 7S Pro 12.5，O1）、`shuntian-x-oss`（Pad 9 Pro，Android x）。`shuntian-x-oss` 只是 Qualcomm 平台 msm 骨架（`build.config.msm.shuntian`、qcom dts 符号链接、2924 文件、无任何 XRing 代码），**不覆盖 Pad 9 Pro Max**。**[已证实]**
3. **O3 GPU = Arm Mali-G2-Ultra NX（16 核，MP16；其中 8 核带 NX 神经加速块）**；Linux-on-Android 社区补丁（omarchy PR #22206）的日志与 compat 字符串证实：设备树 `XiaoMi,Xring_o3-q81a-pad`、内核模块 `mali_kbase` + `xr_gpufreq` + `xring_drm`（显示 DRM，非 GPU 渲染节点）、devfreq `gpufreq_core`、宿主 GPU 通过 AVF 的 "Mali-G2-Ultra-NX Venus Vulkan server" 提供。Linux 侧无原生开源 Mali 驱动，走 virtio-gpu Venus + zink；Android 侧 GPU 用户态是 Arm Mali DDK 闭源 blob（`libGLES_mali.so`/`libvulkan*.so`），**不是 Mesa**。**[已证实: 内核模块/PR；Android UMD 为较可信推断]**
4. **O3 NPU 硬件是 VeriSilicon VIP9000 系列 IP**（设备文件 `VIP9000NANOQI_MP6_PID0X1000002B.config`：chipModel 0x9000、productID 0x0509000b、customerID 0x1000002b；MP6 字样），但小米用**自研 XNN/xnnl 软件栈**（`libxnnl.so` + `libxnumd.so`，`Xnn_*`/`xnnl*` API，`.k_text/.k_abi/.k_arg/.k_info` ELF kernel，`xnnlGetDiscreteElfData`），内核以 `bellv100` 工具在**小米构建机**预编译（`compile_discrete_mida_genrule` / `vendor/xring/ai/xnnl/bellv100/...`）。**设备上没有编译器，公开网络上也找不到玄戒 NPU 编译器或 SDK**。**[已证实: o3-experiments 文档 + O1 内核源码；NPU 编译器不公开为已证实]**
5. **全网没有玄戒 O3 上跑 FSR4 或使用其 NPU 编译器的先例**。唯一公开的 O3 NPU 逆向成果是 `j4ger/o3-experiments`（llama.cpp NPU 后端）与 `zsw125/o3root`（root 工具，支持 yingtian）。**[已证实（搜索范围内）]**
6. **FSR4 完整源码（MIT）已在社区镜像 `Uklosk/FidelityFX-SDK-2.0.0` 获取并落盘**：包含 6 个 FP8 与 6 个 INT8 变体的 ML 权重 `initializers.bin`（130088B / 89216B）与完整 ML2Code HLSL passes（`fsr4_model_v07_fp8_no_scale_passes_{1080,2160,4320}.hlsl` 等）。另有 FSR 4.1.0 权重/78 tensor 结构逆向仓库 `Rolaand-Jayz/RE-of-FSR-4.1.0-Upscaling`（已落盘）可辅助移植。**[已证实]**
7. **"玄戒专用 FSR4 文件" 的现实路径**：NPU 的 `.bell`/`.plan`/xnnl ELF 需闭源编译器，短期不可得；**最可行是 GPU 路线**：把 FSR4 的 HLSL/ML2Code（建议 INT8 变体，用 `VK_KHR_shader_integer_dot_product` dot4；或降精度 FP16）移植为 **Vulkan compute SPIR-V + initializers.bin**，输出 `fsr4_xring.spv`/`.comp` + 权重 bin（± 一个调用 `.so`），在 Mali-G2-Ultra NX 上运行；也可设备端用 `xnnl` 图 API 手工重建卷积网络（但 conv 仅 5 个 kernel，覆盖未知）。详见 §6。
8. **镜像源**：cdnorg 仍是单连接/多连接最优（NAS 实测单连接 8MB range ≈1.2 MB/s，多连接约 4 MiB/s）；XMF 的 `/go/` 短链经 base64 JSON 暴露了 **Aliyun 新加坡 OSS 镜像**（`bkt-sgp-miui-ota-update-alisgp.oss-ap-southeast-1.aliyuncs.com`，实测 ≈205 KB/s，慢）和 `bn.d.miui.com`（≈45 KB/s，慢）。**不要换源**，除非需要增量包（4.0.16→4.0.21 仅 2.38GB、4.0.19→4.0.21 仅 134MB，可用于拿差分）。

---

## 1. 玄戒 O3（yingtian）公开信息

### 1.1 设备与系统版本
- 设备页：`https://xmfirmwareupdater.com/hyperos/yingtian/`（HTTP 200，62KB，2026-12-15 抓取）。名称 "Xiaomi Pad 9 Pro Max"，代号 `yingtian`，XRing O3 3nm，13.3" 3408×2272，12000mAh，120Hz，内存 8/12/16GB，存储 256GB–1TB，型号 **M367FC**，发布 2026-09-07。**[已证实]**
- China Stable：`OS4.0.21.0.XBMCNXM`（Android 17.0，日期 2026-11-13，安全补丁 2026-10）；另有 `yingtian_demo` 的 `OS4.0.7.0.XBMCNDM`（2026-11-12）。**[已证实]**
- 全版本列表（miuirom.org，2026-11-14 页面）：`4.0.3.0 / 4.0.7.0 / 4.0.10.0 / 4.0.11.0 / 4.0.13.0 / 4.0.15.0 / 4.0.16.0 / 4.0.19.0 / 4.0.21.0`，后缀均为 **XBMCNXM**。**[已证实]**
- `OS4.0.21.0.XBMCNXM` 资产（XMF `/go/` 解码得到，均为 cdnorg 主链接 + Aliyun OSS 镜像 + bn 备用）：
  - Recovery/full OTA zip：`yingtian-ota_full-OS4.0.21.0.XBMCNXM-user-17.0-43f94e5be8.zip`，10,630,044,057 B（≈10.63GB），MD5 `43f94e5be8e23ef702d69c11d6fed67e`，日期 2026-11-13（即 lead 正在下载的包）**[已证实]**；`https://cdnorg.d.miui.com/OS4.0.21.0.XBMCNXM/yingtian-ota_full-OS4.0.21.0.XBMCNXM-user-17.0-43f94e5be8.zip`
  - Fastboot tgz：`yingtian-images-OS4.0.21.0.XBMCNXM-user-20261112.0000.00-17.0-cn-1153028aee.tgz`，12,933,577,141 B（≈12.93GB），MD5 `1153028aeea798d117471462ff35a51b`，日期 2026-11-12 **[已证实]**
  - 增量 4.0.16.0→4.0.21.0：`yingtian-ota_incremental-OS4.0.16.0.XBMCNXM-OS4.0.21.0.XBMCNXM-user-17.0-8bdbf26dbe.zip`，2,377,280,680 B（≈2.38GB），MD5 `8bdbf26dbec2ceeaefdca4ebcafef1fa` **[已证实]**
  - 增量 4.0.19.0→4.0.21.0：`yingtian-ota_incremental-OS4.0.19.0.XBMCNXM-OS4.0.21.0.XBMCNXM-user-17.0-f277711508.zip`，140,608,211 B（≈134MB），MD5 `f277711508490776c3386624559fb6b100` **[已证实]**
  - OSS 镜像前缀：`https://bkt-sgp-miui-ota-update-alisgp.oss-ap-southeast-1.aliyuncs.com/OS4.0.21.0.XBMCNXM/`；bn：`https://bn.d.miui.com/OS4.0.21.0.XBMCNXM/` **[已证实]**
- 镜像测速（NAS，2026-12-16 00:11，8MB range，8s 超时）：cdnorg 1,200,359 B/s（单连接）；Aliyun OSS 204,735 B/s；bn 44,951 B/s。→ 若需增量包，优先 cdnorg；不需要换源。**[已证实]**（注意单连接 cdnorg 较慢，多连接可达 ~4MiB/s）

### 1.2 SoC 公开报道（参考）
- Notebookcheck（2026-08-22 前后）：XRing O3 3nm、10 核 CPU（全大核，ARMv9.3-A）、**Mali-G2-Ultra NX MP16**、GPU 宣称 200 TOPS INT8（**注：该数值与来源未核实；用户侧宣传为 GPU 36 TOPS AI + 8 个 NX 神经加速器**）、NPU 独立 8MB cache、LPDDR6-10667、96-bit 内存控制器（113.8GB/s）。
- Toutiao/ZAKER/微博：四核 NPU、200 TOPS AI、3.3 TFLOPS 向量、CPU 双 SME2；2026-09-20 微博明确：小米**没有公开玄戒 NPU 的 SDK/编译器文档/PyTorch 后端/llama.cpp 后端**，仅自家 MiMo 深度调优。**[较可信]**（第三方汇总，未见官方 SDK）
- ChipINDEX 列表：XRing O1 = 6 核 NPU；XRing O3 = 4 核 NPU。**[未证实]**
- 用户背景里 GPU "G2-Ultra NX（16 核，8 个 NX 神经加速器，36 TOPS AI，GPU 内置 AI 超分/插帧）" 与 Arm/厂商宣传一致；**GPU 内的 "NX" 块是否有公开编程接口（Vulkan/OpenCL 扩展）未查到任何文档**。**[未证实/待查]**

### 1.3 设备端软件栈命名（来自既有逆向与 O1 内核源码）
- NPU 用户态（同 SoC 家族）：
  - `libxnnl.so`：xnnl 算子图 API（C++ 导出 `xnnlConv*`/`xnnlMatmul*`/`xnnlGridSample*`/`xnnlFrameInterpolation*`/`xnnlQuantize*` 等；预编译 64 个 ELF kernel 模块/686 个 kernel，`.k_text/.k_abi/.k_arg/.k_info`；`xnnlGetDiscreteElfCount/Name/Data/Size`）；依赖 `libxnumd.so`（mida 驱动接口 `midaModuleLoadData`/`midaModuleGetFunction`...）→ `/dev/hpc-cdev`。**[已证实: o3-experiments]**
  - `libxnumd.so` + `libxnnl.so` 可被普通 shell/root 进程加载（无需 NNAPI）；无 NNAPI 支持。**[已证实]**
  - `libxnn_runtime.so`（`Xnn_*` / `Xnn_Context*`，吃 `xnn.plan`/`.bell`，需要额外 `libxnnapi.so` 的 `XRingXnnApi`）；`libxnlm.so`（`config.json` + fp16 权重，仅 Qwen2_5_vl/Qwen3 等）。**[已证实: MODEL-FORMATS.md]**
  - VeriSilicon 路径：`libOpenVX.so`、`libovxlib.so`、`libNBGlinker.so`、`libOpenVXU.so`（不可读）；`vsi_nn_GenerateNBG` 在但 `vsi_nn_Init` 缺；`libOpenVX.so` 暴露 `cr_compile_*`/`compiler_*` 符号。**[已证实]**
  - `libmnne_crypto.so`、`libmisight.so`、`libxninfer.so`、`libbase.so` 等（待抓；O1 内核 `platform/O1/npu/mnne/include/xnn/c_api/XnnCommon.h` 显示 MNNE 即 XNN 运行时）。**[已证实路径]**
- 内核侧（O1 为参照；O3 内核未公开）：`xring-modules/drivers/hpc`（`hpc_mbox.c`、`hrp/*`：`hpc_aon/atf/boot/cdev/mdr/mem/rpmsg/tee_ca/virtio`；`xrp/*`；`mitee_crypto/*`）对应 `/dev/hpc-cdev`；`npufreq`（`npu_freq_drv.c`/`npu_freq_qos.c`）；GPU kbase 在 `xring-modules/drivers/gpu/arm/avalon_r49p1-00dev0` 与 `-04eac0`（Arm "Avalon" r49p1，即新一代 Mali kbase）；`platform/O1/{ipc_msg_npu_sh.h,ipc_tags_sh_npu.h,npu_bus.h,npu_crg.h,npu_lpctrl.h,npu_mcu_address_map.h,npu_top_dma_address_map.h,npu_vdsp_address_map.h,npu_DW_axi_dmac_header.h}`。**[已证实: O1 树]**

---

## 2. 小米开源内核与设备树（对应 lead 问题 1）

- 仓库：`MiCode/Xiaomi_Kernel_OpenSource`（GitHub, 默认分支 master 的 README；本地保存 `artifacts/web/kernel/Xiaomi_Kernel_OpenSource_README.md`，2026-12-15 抓取，commit 未记录）。
- 分支总数 274（`/tmp/xiaomi_branches.txt`）；README 相关行（原文）：
  - L220 `muyu-v-oss | Xiaomi Pad 7 Pro | Android U | LA.VENDOR.14.3.0.r1-14500-r1.0.r1_00042.0`
  - L221 `uke-v-oss | Xiaomi Pad 7 | Android V | LA.VENDOR.14.3.0.r1-14500-r1.0.r1_00042.0`
  - **L227 `dijun-v-oss | Xiaomi 15 SPro / Xiaomi Pad 7 Ultra | Android V | release-v-xring-O1`**（玄戒 O1；`Xiaomi 15 S Pro` 与 Pad 7 Ultra 共用）
  - L230 `violin-v-oss | Xiaomi Pad 7S Pro 12.5 | Android V | release-v-xring-O1`
  - **L269 `shuntian-x-oss | Xiaomi Pad 9 Pro | Android x | LA.VENDOR.16.2.0.r1-15300-r1.0.r1_000033.0`**
- **没有 yingtian / lhasa / O3 分支、tag 或代码**。Pad 9 Pro Max（yingtian，XRing O3，Android 17 / HyperOS 4）内核截至 2026-12-16 **未开源**。**[已证实]**
- `shuntian-x-oss` 内容检查（commit `9e766bdbc268e14a80c875f3c492632e19ec395b`，"Kernel: Xiaomi kernel changes for Xiaomi Pad 9 Pro Android X"，2026-12-01）：blobless shallow clone 在 `artifacts/web/kernel/shuntian-x-oss`，工作区为空（仅 `.git`，未 checkout；本地只做了树检查）。树仅 2924 文件/349 目录：`build.config.msm.shuntian`（Qualcomm msm 构建）、`arch/arm64/boot/dts/vendor -> ../../../../../qcom/opensource/devicetree`、`drivers/gpu/drm/msm/` 只有 Kconfig、Makefile 6.11、无 `fs/`/`security/`/`xring`。→ **Pad 9 Pro 是高通平台平板，与玄戒 O3 的 Pad 9 Pro Max 不是同一 SoC，不能用**。**[已证实]**
- `dijun-v-oss`（O1）是唯一公开的玄戒内核平台参考，已下载关键目录到 `artifacts/web/kernel/dijun-v-oss/`（868 文件，75MB；详见 §7 清单；89 个文件 403 失败列在 `_failed.txt`，待补）。O1 结构：`xring-modules/drivers/{gpu/arm/avalon_r49p1-00dev0, hpc, npufreq, gpufreq, display,...}`、`platform/O1/{gpu,npu/mnne/include,...}`、`xring-uapi/`、`xring-utils/`、`xring-dts/O1/`、`graphics/dpu*`。**[已证实]**
- 备注：O1 平板产品为 `pad_o80`（Pad 7 Ultra）；`dijun-v-oss` 的 `xring-configs/O1` 含 `dijun/jinghu/pad` 等产品配置。O1 的 `XnnCommon.h`、Mali `avalon_r49p1` 可作为 O3 的**同族参考**，但 O3 的 GPU 型号/驱动版本、NPU 固件/工具链必然有差异，不能直接当 O3 用。**[较可信]**
- 未找到：Gitee 镜像或第三方泄露的 O3 内核、`yingtian` dts、vendor dump（本轮受 GitHub API 限流，Gitee/酷安/Telegram 未系统检索，见 §9）。

---

## 3. GPU 驱动栈（对应 lead 问题 2）

- **正式名称/架构**：Arm Mali-G2-Ultra NX（MP16，16 shader cores，其中 8 个带 NX 神经加速块；XRing 宣传为 "G2-Ultra NX"，GPU 侧 AI 算力约 36 TOPS，支持 AI 超分/插帧）。架构属于 Arm 新一代（2026）Mali "G2 Ultra" 系列，带 NX（neural acceleration）扩展；与 O1 的 Mali-G925（"Avalon" r49p1 系）同属高端但代际更新。**[较可信：omarchy PR 日志 + 公开报道；精确微架构/扩展名未证实]**
- **HyperOS 4（Android 17）内核 GPU 驱动**（yingtian）：
  - 模块 `mali_kbase`（Arm Mali 内核态 DDK；omarchy PR 脚本 `# 1. GPU, audio, SPI touchscreen... mali_kbase xr_gpufreq ...`）**[已证实]**
  - `xr_gpufreq`（GPU 调频）、`devfreq` 设备 `gpufreq_core`（`/sys/class/devfreq/gpufreq_core/dynamic/policy_index`、`cur_freq`，PR 用它解锁 CPU/GPU/DDR 性能）**[已证实]**
  - 显示 DRM 驱动 `xring_drm`（DRM/KMS；面板背光 `ktz8866b`，`xring_drm` 会在 DSI 面板上下电时把亮度重置为 0）**[已证实]**
  - O1 参照：GPU kbase 模块源码 `drivers/gpu/arm/avalon_r49p1-00dev0` 与 `-04eac0`（Arm kbase r49p1）；display 在 `graphics/dpu`（X-Ring DPU，非上游 drm）；`platform/O1/gpu` 只有 3 个 GPU 处理器头（`XGPUCommon.h/XGPUProcessor.h/XGPUToolkit.h`，X-Ring GPU 固件/处理器接口，非 GPU 用户态驱动）。**[已证实]**
  - O3 的 kbase 版本号、DRM 驱动源码、GPU 固件 blob 名未知（内核未开源，需从线刷包 vendor 分区取）。**[未证实]**
- **用户态 UMD**：
  - Android（HyperOS 4）上 GPU 用户态由 **Arm Mali 闭源 DDK** 提供（`libGLES_mali.so`、`libvulkan.so` → Arm Vulkan ICD 等），不是 Mesa/panfrost（panfrost/panvk 只支持到 Mali G7x 世代，未支持 Mali-G2 Ultra；Linux 社区也没有原生驱动）。**[较可信推断；待从 vendor 镜像确认实际库名]**
  - Linux-on-Android（omarchy PR）：**AVF（Android Virtualization Framework）** 中运行 "Mali-G2-Ultra-NX Venus Vulkan server (Bionic virgl_test_server)"，Linux guest 设置 `VTEST_SOCKET_NAME=/run/venus/vtest.sock`、`VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/virtio_icd.aarch64.json`、`MESA_LOADER_DRIVER_OVERRIDE=zink`、`MESA_NO_ERROR=1`。说明 Mali DDK 只跑在 Android 宿主，Linux 通过 virtio-gpu/Venus 共享 Vulkan 能力。**[已证实]**
  - 设备识别：设备树 compatible 含 `XiaoMi,Xring_o3-q81a-pad`，或 ACPI 风格的 `xring,*` / `xiaomi,xring*`；Android 固件节点 `firmware/android/compatible`。**[已证实]**
- **Vulkan / OpenCL / SPIR-V 支持**：
  - Vulkan：支持（Android 原生 Mali DDK；Linux guest 通过 Venus 间接获得）。PR 使用 `virtio_icd` + Mesa zink 即可跑 OpenGL/Vulkan。**[已证实]**
  - OpenCL：Mali DDK 通常附带 OpenCL（`libOpenCL.so`/`libmali.so`），但 HyperOS 是否打包、是否可用**未证实**（需从镜像确认）。**[未证实]**
  - SPIR-V：Mali Vulkan 走 SPIR-V；OpenCL 可走 SPIR-V（cl_khr_spir）。**把 DXIL/HLSL 编到 Mali**：社区工具 `dxc`/`glslang` → SPIR-V，但 FSR4 的 HLSL 依赖 RDNA4 专属 FP8 WMMA/wave32 内建（`amdgcn` / DXC 的 `-enable_unbounded_descriptor_tables` + SM6.8 + `-fspv-target-env=vulkan1.3` 等），**不能直接编译到 Mali**；需要改写 ML2Code 运行时算子（见 §6）。**[已证实（技术约束）]**
  - "NX" 加速块：**没有任何公开文档/API/扩展名**；是否有 Vulkan 扩展或 Arm 的 ML 前端（如 2026 年 Arm 公布的神经网络加速接口）有待查 Arm 官方文档/NDA SDK。**[未证实]**
- **"Android 上是 Mesa、Vivante 还是自研"**：GPU 栈 = **Arm Mali 闭源（内核 kbase + 用户态 DDK blob）**，非 Mesa、非 Vivante；Vivante 仅出现在 NPU（VeriSilicon VIP9000）相关库。显示 DRM 为自研 `xring_drm`。**[已证实/较可信]**

---

## 4. 玄戒 O3 上 FSR4 / NPU 编译器的公开先例（对应 lead 问题 3）

- **FSR4 on O3**：GitHub/通用搜索未发现任何在玄戒 O3（yingtian 或 lhasa）上运行 AMD FSR4 的项目、帖子或情况下载。唯一相关是既有（用户方）项目：用 `xnnlGridSample` 做 2x upscale、用 `xnnlFrameInterpolation` 做 LSFG 插帧，均非 FSR4 ML 模型。**[已证实（搜索范围）]**
- **玄戒 NPU 编译器**：无公开 SDK/编译器/文档（微博 2026-09-20 亦指出小米未公开任何 NPU 开发工具）。`o3-experiments` 已证实：`xnnl` kernel 由小米用 `bellv100` 在构建时编译（`compile_discrete_mida_genrule` → `gen/bellv100/src/core/mida_elf.cpp`，源码 `vendor/xring/ai/xnnl/bellv100/src/layers/...`），设备上**没有**编译器；`libxnnl.so` 只含机器码 `.k_text` 与元数据。`libOpenVX.so` 虽含 `cr_compile_*` 符号，但 `libOpenVXU.so` 不可读、`vsi_nn_Init` 缺失，无法当编译器用。**[已证实]**
- **公开的 VIP9000 通用编译路线（不等于玄戒专用）**：VeriSilicon **ACUITY Toolkit**（Vivante Machine Learning SDK）在 x86_64 Linux/Docker 上把 ONNX/TF/TFLite/PyTorch 离线编译为 **NBG**（支持 UINT8/PCQ INT8/INT16/BF16/FP16/混合量化与算子融合）；Allwinner A733 / Radxa Cubie A7A（T527，VIP9000）博客与文档演示了该 Docker 流程。但它产出 NBG，**是否能在 O3 设备上加载运行未验证**（需要 `libOpenVXU.so` 或 `vsi_nn_Init`，目前均不可用；xnnl `.k_text` 与 NBG 格式不同）。**[已证实：工具存在；未证实：O3 可用]**
- 相关社区先例：`j4ger/o3-experiments`（lhasa/O3，VIP9000 MP6 + xnnl 逆向，llama.cpp NPU 后端、tools/xnnl API 抓取、XNLM 容器解析、686 kernel 清单）；`zsw125/o3root`（v3.2，CVE-2026-98260，支持 yingtian/lhasa，HyperOS 4/Android 17）；`ChaYeWuu/xring-CVE-2026-98260-OS4.0`（O1）；`Ronnie15143/lhasa-research`（解锁链，无写原语）。**[已证实]**
- O3 的 AI 超分/插帧是 GPU（NX 块）内置功能，只有系统相机/视频应用可用，**没有公开 API 或逆向接口**。**[未证实]**

---

## 5. FSR4 现状与可获取资产

### 5.1 开源/泄露现状
- FSR4 是 AMD 的 ML 超分/超分+插帧方案：用 ONNX 模型经 AMD 内部 **ML2Code** 编译器生成 HLSL compute shader，在 RDNA4 上用 FP8 WMMA（`V_WMMA_FP8` 等）运行；另有 INT8（dp4a）变体用于 RDNA2/RDNA3 等旧卡。模型内部名 `fsr4_model_v07_fp8_no_scale`（FP8）与 `fsr4_model_v07_i8_*`（INT8）。
- AMD 2025-08 在 FidelityFX SDK 2.0 中**短暂公开完整 FSR4 源码**（MIT）后撤回；社区镜像 `Uklosk/FidelityFX-SDK-2.0.0`（commit `a525cb7`，2025-08-20）保留了完整 `Kits/FidelityFX/upscalers/fsr4/`（已落盘，见 §7）。官方现行公开源码为 GPUOpen `fsr4-sdk-402-source`（FSR 4.0.2，MIT）与 FSR SDK 2.2/2.4。
- 模型格式：**不是通用 ONNX/GGUF**，而是 `initializers.bin`（权重/常量 blob，按 tensor 排列）+ 生成的 HLSL `passes_*.hlsl`（每个分辨率一个文件，内含 `#include "ml2code_runtime/..."` 的算子与逐层权重偏移/常量）。FP8 变体 initializers.bin 130088 B，INT8 变体 89216 B。另含 `pre_wmma.hlsl`/`post_wmma.hlsl`（WMMA 前后处理）、`rcas.hlsl`、`spd_auto_exposure.hlsl` 与运行时算子目录 `dx12/ml2code_runtime/operators/{float16_NHWC,float32,float32_NHWC,float8_NHWC,int8_NHWC,uint8_NHWC,templates}`，包括 `Conv2D`（k1/k1b/k2s2/k2s2b/k3p1/k3p1b/k3p1g）、`ConvTranspose2D_k2s2b`、`Resize`、`Pad`、`QuantizeLinear/DequantizeLinear`、`Fused/*`（ConvNextBlock、FasterNetBlock、FNB_CT2D、FusedConv2D_k2s2b_QuantizedOutput 等）。**[已证实：本地文件]**
- FSR 4.1.0（RX 6000/7000/9000 等）逆向：`Rolaand-Jayz/RE-of-FSR-4.1.0-Upscaling`（commit `8d82767`，2026-12-09）提供权重 blob `extracted/{fp8_initializers,fp8_weights,v402_initializers,v410_initializers}`（v402/v410 权重已从 DLL 提取）、78 tensors 的 tensor-map、pass/资源绑定/静态拓扑 spec（`spec/*.json`）、DXIL 分析文档（27 passes 等）。**明确声明仅研究用途、权重受 AMD 版权约束、不支持运行时替换**。**[已证实：README/LEGAL]**
- 其它参考：`OptiScaler/OptiScaler`（v0.9.5/2026-09/12，FFX 2.4、FSR 4.1.2、FSR-FG 4.0.2、`Fsr4ForceEnableInt8`、native FSR4 Vulkan）；`lhl/fsr4-rdna3-optimization`（INT8/FP8 性能与 passes 分析、`int8_NHWC Conv2D_k2s2b`、`tensor_float8.hlsli`）；`zgauthier2000/fsr4-shader-performance-overrides`（各 GPU 补丁 DLL）；`skare-sandbox/fsr4-free-model-selection-patch`。**[已证实：搜索结果]**

### 5.2 能不能把 FSR4 模型编到玄戒 NPU/GPU 上？
**NPU（xnnl / VIP9000）路线——不推荐/短期不可行：**
- 需要玄戒 `bellv100` 编译器或 VeriSilicon 的私有工具链才能生成 `.k_text`/`.bell`/xnn.plan；公开网络没有。
- 即使拿到通用 ACUITY NBG，设备上 `libOpenVXU.so` 不可读、`vsi_nn_Init` 缺失，加载路径被切断。**[已证实]**
- 设备端 `xnnl` 图 API 可免编译运行，但 kernel 覆盖偏 LLM：686 个 kernel 中 conv 仅 5 个、池化 26、pad/tile/copy 9；已跑通的有 RMSNorm/Softmax/Activation/Rope/LayerNorm/Gather/GroupNorm；Conv/FrameInterpolation/GridSample/Quantize 列为"未试"。FSR4 的 78 tensor 网络含大量 3×3/转置卷积、fused ConvNeXt/FasterNet 块与 FP8 量化/反量化，**xnnl 现有算子覆盖很可能不够**，且 FP8 支持未知。需上机实测确认。**[较可信]**
- 兜底 NPU 用法：只把网络的 GEMM/1×1 部分丢 NPU，其余在 GPU——工程量大、收益有限。

**GPU（Mali Vulkan compute）路线——推荐：**
- FSR4 的 ML2Code 算子本质是可移植的 compute shader（`int8_NHWC` 变体用 dp4a、`fp8` 变体用 FP8）；Mali-G2 Ultra（Arm 2026 新架构）是否原生支持 FP8 点积**未证实**；Vulkan 层面可靠的是 **INT8 dot**（`VK_KHR_shader_integer_dot_product`，Mali Valhall 已有 SDOT/DP4A 类指令）与 **FP16**（`VK_KHR_shader_float16_int8`/`VK_KHR_16bit_storage`）。
- 落地步骤建议：
  1. 取 SDK 里的 **INT8 变体**源码（`fsr4_model_v07_i8_*`，权重 89216B）为主参考，必要时用 FP8 变体校精度；
  2. 把 `ml2code_runtime` 的 `operators/int8_NHWC/{Conv2D_k1,k1b,k2s2b,k3p1b,k3p1g,ConvTranspose2D_k2s2b,Fused/...,QuantizeLinear,DequantizeLinear,Add,Pad,Resize,Relu}` 用 **GLSL/HLSL→SPIR-V** 重写为 Vulkan compute（存储缓冲 + `dot4`/`int8` 点积；不复用 RDNA4 WMMA intrinsics），可参考 `lhl/fsr4-rdna3-optimization` 的 INT8 实现思路；
  3. 用 `shader_selector`/`fsr4_permutations` 确定 pass 顺序、输入输出 layout（NHWC、权重 layout），权重来自 `initializers.bin`（按 tensor-map 偏移解析，可借助 RE 仓库的 `spec/tensor-map.json` 与 `weight-extraction.md`）；
  4. 输出：`fsr4_xring_core.spv`（或一组 pass 的 SPIR-V module）+ `fsr4_weights_i8.bin`（+ 可选 `libfsr4_xring.so` 负责 Vulkan 管线与 dispatch，类似 OptiScaler 的 provider）。这就是"玄戒专用 FSR4 文件"的 GPU 版。
- 前置验证（当前无设备也能做）：用 `glslangValidator`/`spirv-val` 验证 SPIR-V；用 Android GPU 模拟（SwiftShader/Lavapipe 上验证数值与参考 HLSL 一致，FP8/INT8 差异需 FP16/INT8 模拟）；在 O1 设备或 Mali 开发板（若有）上测 Vulkan 支持特性。
- 若"玄戒专用 fsr4 文件"特指 NPU 可加载的模型/内核 ELF：目前**无公开工具链可生成**，只能等拿到设备后 dump `libxnnl` 的 `.k_text` 并逆向其 ELF 封装（`mida_elf.cpp` 结构），或设法获取小米/VeriSilicon 的编译工具（NDA/内部）。需向 lead/用户确认目标形态。

---

## 6. 镜像与包源补充（对应任务 4）

- 官方/第三方页面：
  - `https://xmfirmwareupdater.com/hyperos/yingtian/`（主页）、`/hyperos/yingtian/stable/OS4.0.21.0.XBMCNXM/`、`/archive/hyperos/yingtian/`、`/firmware/yingtian/`、RSS `/rss/updates/yingtian.xml`。`xiaomifirmwareupdater.com` 从本 NAS 超时（30s）。**[已证实]**
  - `https://miuirom.org/tablets/xiaomi-pad-9-pro-max`（版本清单+大小/日期；下载按钮为 JS，静态 HTML 无直链）。**[已证实]**
  - `https://hyperos.fans/en/devices/yingtian` → 404。`https://dumps.tadiphone.dev/dumps/xiaomi` → 200（需进一步查是否有 yingtian；本轮未查）。**[已证实响应]**
- XMF 下载入口的实际机制：`/go/<id>/` 返回 302 到 `https://dl.xmfirmwareupdater.com/#<base64url(JSON)>`，JSON 字段：`n`(名称) `c`(yingtian) `v`(版本) `r`(China) `f`(文件名) `d`(日期) `s`(字节数) `m`(MD5) `u`(URL 数组：cdnorg、Aliyun OSS、bn) `exp`(过期) `g`(go id)。**[已证实]**（可用 python 解码 `#` 后的 base64url 得到 §1.1 的清单）
- 更快的源：**没有**。cdnorg 最好；Aliyun 新加坡 OSS（`bkt-sgp-miui-ota-update-alisgp.oss-ap-southeast-1.aliyuncs.com`）约 205KB/s；bn 约 45KB/s。若 lead 需要增量包（2.38GB/134MB），直连 cdnorg 即可。**[已证实]**
- 第三方已解压 vendor/system：未找到 yingtian 的公开 dump/解包仓库（搜索受限，GitHub search API 对本机出口 IP 限流严重；见 §9）。Xiaomi 固件本身需从线刷包（12.93GB）或 OTA 全量包（10.63GB）里解；lead 下载后可解 payload.bin。**[未证实/待补查]**

---

## 7. 已下载公开资产清单（`artifacts/web/`，合计约 134 MB，远低于 3GB 限额）

| 路径 | 大小 | 内容 | 来源 / commit / 日期 |
|---|---|---|---|
| `artifacts/web/npu/o3-experiments/` | 8.3 MB | `j4ger/o3-experiments` 稀疏 clone：`docs/`（含 ARCHITECTURE、DEVICE-EXTRACTION、FORMAT-XNLM、MODEL-FORMATS、NPU-STACK、VENDOR-API-MAP、MATMUL-*、GGML-* 等）、`tools/{npu,xnnl,xnlm,probe}`、`NOTICE`、`README.md` | https://github.com/j4ger/o3-experiments commit `0e469e8`（2026-11-22），MIT（代码）；文档为逆向笔记；**含对 O1/O3 NPU 栈的直接证据** |
| `artifacts/web/fsr4/fsr4-sdk-2.0.0/` | 16 MB（1156 文件） | FidelityFX SDK 2.0.0 完整 FSR4 源码稀疏 clone：`Kits/FidelityFX/upscalers/fsr4/`（internal/shaders 下 6 FP8+6 INT8 变体、`initializers.bin`、`passes_{1080,2160,4320}.hlsl`、`pre/post_wmma.hlsl`、`rcas.hlsl`、`spd_auto_exposure.hlsl`；`dx12/ml2code_runtime/` 全部算子；`include/gpu/fsr4/*`；`internal/{fsr4_permutations.h,shader_selector.*}`）、`Kits/FidelityFX/upscalers/include/`、`docs/techniques/super-resolution-upscaler.md`、`LICENSE` | https://github.com/Uklosk/FidelityFX-SDK-2.0.0 commit `a525cb7`（2025-08-20）；**MIT（AMD FidelityFX），为 AMD 2025-08 短暂发布的 SDK 2.0.0 镜像，合法性同 AMD 原始发布**；`fsr4_model_v07_fp8_no_scale_native/initializers.bin` sha256 `6f04596…c67`；`fsr4_model_v07_fp8_no_scale_passes_1080.hlsl` sha256 `743b2315…6f44` |
| `artifacts/web/fsr4/fsr4-re-4.1.0/` | 34 MB | `Rolaand-Jayz/RE-of-FSR-4.1.0-Upscaling`：权重 blob（`extracted/fp8_initializers`、`fp8_weights`、`v402_initializers`、`v410_initializers`）、`spec/*.json`（tensor-map、pipeline_spec、resource-bindings、pass-static-summaries、shader_analysis 等）、`docs/`（architecture、shader-internals、weight-extraction、implementation-guide 等）、`tools/`（D3D12 capture proxy 等）、`claims.json`、`evidence-manifest.json` | https://github.com/Rolaand-Jayz/RE-of-FSR-4.1.0-Upscaling commit `8d82767`（2026-12-09）；**代码/文档 MIT（研究用途）；`extracted/*` 权重为 AMD 衍生数据，非 MIT，见 `extracted/NOTICE.md`、`LEGAL.md`** |
| `artifacts/web/kernel/dijun-v-oss/` | 75 MB（868 文件） | `MiCode/Xiaomi_Kernel_OpenSource@dijun-v-oss` 关键目录（jsDelivr 逐文件下载）：`platform/O1/npu/`（15 个头）、`platform/O1/gpu/`（3 个头）、`platform/O1/*npu*.h`、`xring-modules/drivers/{hpc,npufreq,gpufreq}/`、`xring-modules/drivers/gpu/arm/avalon_r49p1-00dev0/`（499 文件）、`xring-uapi/`、`xring-utils/`、`xring-dts/O1/`、`xring-configs/O1/`、`graphics/dpu/`、`graphics/dpu_hw/`；89 个失败见 `_failed.txt`（多为 `graphics/dpu/litexdm/**` 返回 403） | https://github.com/MiCode/Xiaomi_Kernel_OpenSource （分量分支 `dijun-v-oss`；2026-12-15 抓取）；GPL-2.0；另 `artifacts/web/kernel/Xiaomi_Kernel_OpenSource_README.md`（45KB，README 快照） |
| `artifacts/web/kernel/shuntian-x-oss/` | 0（仅 .git） | `shuntian-x-oss` blobless shallow clone，未 checkout（工作树空）；仅用于树检查（2924 文件、Qualcomm 骨架） | 同上，commit `9e766bdb…`（2026-12-01） |
| `artifacts/web/misc/omarchy-pr22206.diff` | 188 KB | omarchy PR #22206（dhh）Linux-on-Android for yingtian 的完整 diff：Device detection（`XiaoMi,Xring_o3-q81a-pad`）、systemd 模块加载（mali_kbase、xr_gpufreq、xring_drm…）、AVF Venus 配置（`50-xring-venus.conf`、`loa-venus.service` "Mali-G2-Ultra-NX Venus Vulkan server"）、gpufreq_core 调优、xring_drm 背光 | https://github.com/basecamp/omarchy/pull/22206 （2026-12-06 前后；具体页面未保存，diff 来自 PR） |

> 说明：`artifacts/web/kernel/dijun-v-oss/platform-O1-npu/` 为早期手工抓取的少量文件（`xnn_c_api_XnnCommon.h` 等）。`_failed.txt` 里 89 个 `graphics/dpu/litexdm/**` 403 项不影响 NPU/GPU 头；如需可换 `avalon_r49p1-04eac0/` 或换镜像补。

---

## 8. 对"玄戒专用 FSR4 文件"的评估

- 可能形态与可行性：
  1. **Vulkan SPIR-V compute shader + 权重 bin（GPU 路线）** — **可行，建议**。输出类似 `fsr4_xring_*.spv` + `fsr4_model_v07_i8_*.bin`，由一层 `.so`（可仿 OptiScaler provider / `libfsr4`）加载到 Mali-G2-Ultra NX 的 Vulkan 设备上执行。工作量：移植 `ml2code_runtime` 的 ~20 个 int8_NHWC 算子（Conv2D 各变体、Fused 块、Resize/Pad/Quant/Dequant/Add/Relu）；挑战：无 FP8 指令时用 INT8 dot（dp4a）或 FP16 近似、Mali 的 wave/warp 大小与 LDS 布局、无 RDNA4 WMMA 需改为普通 dot 循环；可先在 PC 上用 Mesa/AMD 或 SwiftShader 做数值对照。
  2. **xnnl `.bell`/xnn.plan / xnnl ELF kernel（NPU 路线）** — **目前不可行**（需闭源编译器；设备端无编译器；公开无工具）；只有拿到设备后逆向 `mida_elf` 容器格式并复现 `bellv100` 编译器才有戏（长期研究项）。
  3. **通用 NBG（VeriSilicon ACUITY）** — 理论上有公开工具，但设备端 OpenVX/NBG 加载路径被 `libOpenVXU.so` 不可读阻断；可作为后续上机验证项。
  4. **`.so` 包装 + 现有开源超分**（如 FSR3.1/FSR2 的 shader 移植、或 xnnl 的 GridSample 2x）— 若只需"能跑的超分"，非 FSR4 ML，可作退路。
- 许可证注意：FSR4 源码 MIT（AMD 发布时即 MIT），但权重/模型数据来自 AMD（`initializers.bin`、RE 仓库 `extracted/` 标注非 MIT、受 AMD 版权约束）——自用研究无碍，分发需谨慎；FSR4.1 的 DLL 不可再分发（RE 仓库未包含原 DLL）。

---

## 9. 未解问题与下一步建议

未解问题：
1. O3 内核/驱动源码未公开（MiCode 无 yingtian 分支）；O3 的 `mali_kbase` 具体版本、`xring_drm` 源码、GPU/NPU 固件 blob 名需从线刷包 `vendor`/`odm` 分区提取确认（lead 下载包后）。
2. O3 GPU "NX" 神经加速块是否有公开/半公开编程接口（Vulkan/OpenCL 扩展、Arm 新 API）——未找到文档，需查 Arm 官方文档/NDA 资料。
3. O3 的 Mali DDK 是否带可用 OpenCL（`libOpenCL.so`）与 FP8 支持——待 vendor 镜像验证。
4. xnnl 的 Conv/Quantize/GridSample/FrameInterpolation 覆盖与精度（FP8?）未知；需有设备时用 `tools/probe` 与 `list-kernels.mjs` 验证。
5. 公开的 VIP9000 Acuity NBG 能否在 O3 上跑（`libOpenVXU.so` 权限/缺失 `vsi_nn_Init`）——待上机。
6. 第三方 yingtian 解压 dump/vendor（GitHub/Gitee/酷安/XDA/Telegram）未系统检索（GitHub API 限流、Gitee 未搜、酷安/Telegram 需登录），可第二轮补。
7. FSR4 78 tensor 到具体 pass/layout 的完整映射还需读 `fsr4-re-4.1.0/spec/tensor-map.json` 与 `docs/shader-internals.md`；INT8 vs FP8 在 Mali 上的精度/性能待测。

下一步建议（优先级）：
1. **（立刻可做，无需设备）** 搭 FSR4 GPU 移植骨架：解包 `fsr4-re-4.1.0/extracted` 权重 + `spec/tensor-map.json`，写 Python 解析 `initializers.bin`；选 INT8 变体（89216B weights）把 1 个基础 Conv2D_k1/k2s2b 用 GLSL→SPIR-V 在 PC（Lavapipe/SwiftShader 或 AMD Vulkan）上跑通并与 HLSL 参考对比，再逐步补 Fused 块。产出 `artifacts/web/fsr4/` 之外的新目录（如 `sdk/fsr4-xring/`，与 lead 协调写范围）。
2. **（lead 下载完固件后）** 从 `vendor` 分区抽 `libGLES_mali.so`/`libvulkan*.so`/`libOpenCL.so`、`firmware`（GPU/NPU）、`/vendor/etc/npu/compiler/*`、`libxnnl.so`/`libxnumd.so` 做 `readelf -s/-n` 对比 O1 与 o3-experiments 记录，确认 kbase 版本与 OpenCL/FP16/FP8 能力；`strings` 找 `xring_drm`/kbase 版本。
3. `o3-experiments/tools/npu/list-kernels.mjs` 结果与 `VENDOR-API-MAP.md` 的 xnnl op 清单整理成"算子覆盖表"（已有部分：conv 5、pool 26、quant 105 等），评估 xnnl 能否承载 FSR4 子图。
4. 补抓：`artifacts/web/kernel/dijun-v-oss/_failed.txt` 的 89 个 `graphics/dpu/litexdm` 文件（或跳过）；`Uklosk/FidelityFX-SDK-2.0.0` 中 `Kits/FidelityFX/upscalers/fsr4/dx12/ml2code_runtime/operators/` 完整已下（已含 int8_NHWC/Fused 等）；对照 `fsr4-sdk-402-source` 官方仓库（GPUOpen）核实与镜像一致性。
5. 等 GitHub 搜索限额恢复后补搜：`fsr4 onnx`、`xring`、`yingtian vendor`、`shuntian dump`、`xnnl compiler`；Gitee/酷安/Telegram/XDA 人工检索。

---

## 10. 关键 URL 清单

| 用途 | URL | 日期/备注 |
|---|---|---|
| XMF yingtian 主页 | https://xmfirmwareupdater.com/hyperos/yingtian/ | 200，2026-12-15 |
| XMF 最新稳定页 | https://xmfirmwareupdater.com/hyperos/yingtian/stable/OS4.0.21.0.XBMCNXM/ | 需解码 `/go/` 短链 |
| 全量 OTA（lead 正在下） | https://cdnorg.d.miui.com/OS4.0.21.0.XBMCNXM/yingtian-ota_full-OS4.0.21.0.XBMCNXM-user-17.0-43f94e5be8.zip | 10.63GB，MD5 43f94e5be8e23ef702d69c11d6fed67e |
| 线刷包 | https://cdnorg.d.miui.com/OS4.0.21.0.XBMCNXM/yingtian-images-OS4.0.21.0.XBMCNXM-user-20261112.0000.00-17.0-cn-1153028aee.tgz | 12.93GB，MD5 1153028aeea798d117471462ff35a51b |
| 增量 16→21 | https://cdnorg.d.miui.com/OS4.0.21.0.XBMCNXM/yingtian-ota_incremental-OS4.0.16.0.XBMCNXM-OS4.0.21.0.XBMCNXM-user-17.0-8bdbf26dbe.zip | 2.38GB |
| 增量 19→21 | https://cdnorg.d.miui.com/OS4.0.21.0.XBMCNXM/yingtian-ota_incremental-OS4.0.19.0.XBMCNXM-OS4.0.21.0.XBMCNXM-user-17.0-f277711508.zip | 134MB |
| Aliyun OSS 镜像 | https://bkt-sgp-miui-ota-update-alisgp.oss-ap-southeast-1.aliyuncs.com/OS4.0.21.0.XBMCNXM/ | 慢（≈205KB/s） |
| bn 镜像 | https://bn.d.miui.com/OS4.0.21.0.XBMCNXM/ | 慢（≈45KB/s） |
| 版本清单 | https://miuirom.org/tablets/xiaomi-pad-9-pro-max | 2026-11-14 |
| MiCode 内核 | https://github.com/MiCode/Xiaomi_Kernel_OpenSource | 274 分支，无 yingtian |
| shuntian-x-oss | https://github.com/MiCode/Xiaomi_Kernel_OpenSource/tree/shuntian-x-oss | Pad 9 Pro（高通），非 O3 |
| dijun-v-oss | https://github.com/MiCode/Xiaomi_Kernel_OpenSource/tree/dijun-v-oss | O1 参考平台 |
| omarchy PR #22206 | https://github.com/basecamp/omarchy/pull/22206 | Linux-on-Android yingtian，2026-12-06 |
| o3-experiments | https://github.com/j4ger/o3-experiments | commit 0e469e8 |
| FSR4 SDK 镜像 | https://github.com/Uklosk/FidelityFX-SDK-2.0.0 | commit a525cb7，2025-08-20，MIT |
| FSR4 RE 4.1 | https://github.com/Rolaand-Jayz/RE-of-FSR-4.1.0-Upscaling | commit 8d82767，2026-12-09 |
| OptiScaler | https://github.com/OptiScaler/OptiScaler | FSR 4.1.2 |
| lhl fsr4-rdna3 | https://github.com/lhl/fsr4-rdna3-optimization | INT8/FP8 对照 |
| zgauthier2000 | https://github.com/zgauthier2000/fsr4-shader-performance-overrides | 补丁 DLL |
| Habr VIP9000 Acuity | https://habr.com/en/articles/1113644/ | 2026-12-01 |
| Radxa Acuity 文档 | https://github.com/radxa-docs/docs/blob/837d3dc8503c8912c705a1589e9eb02b9ae57a9e/docs/common/ai/_cubie_acuity_sdk.mdx | VIP9000 NBG |
| o3root | https://github.com/zsw125/o3root | yingtian root |
| xring-CVE | https://github.com/ChaYeWuu/xring-CVE-2026-98260-OS4.0 | O1 系列 |
| lhasa-research | https://github.com/Ronnie15143/lhasa-research | O3/lena 解锁研究 |

---

## 11. 搜索受限说明（供 lead 评估覆盖度）

- GitHub API 未认证（共享出口 IP）：`core` 60/h、`search` 10/min 经常打满（本次多次 403/rate limit）；`grep.app` 返回 429（Vercel checkpoint）；`raw.githubusercontent.com` 从本 NAS DNS/连接不稳定，改用 `cdn.jsdelivr.net/gh/<repo>@<branch>/<path>`；`codeload`/tarball 慢且不支持 Range，改用 `git -c http.version=HTTP/1.1 clone --filter=blob:none --sparse`（可用）。
- 未系统检索：Gitee（gitee.com 搜索）、酷安、XDA 论坛、Telegram 频道、Bilibili、微博话题（仅搜索结果摘要）、Baidu/Google 直接查询（web_search 一度不可用后恢复部分）。建议第二轮用网页搜索补充"yingtian vendor dump / lhasa root / 玄戒 NPU 编译器"。
- `m00217` 前后 GitHub API 抓到的 `Uklosk/FidelityFX-SDK-2.0.0` 树清单显示 1373 条目；实际 sparse clone 后 `git ls-files` 1156 文件（含被稀疏拉下的 `fsr4/` 与 `include/`、docs、license 等），16MB。
