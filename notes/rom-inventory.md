# 小米 Pad 9 Pro Max（yingtian）澎湃OS 4.0.21.0 镜像盘点（Lead，2026-12-16 00:27）

## 包与元数据
- 卡刷包：`rom/yingtian-ota_full-OS4.0.21.0.XBMCNXM-user-17.0-43f94e5be8.zip`，10,591,930,521 B，MD5 `43f94e5be8e23ef702d69c11d6fed67e`（校验通过）。
- payload metadata：`post-build=Xiaomi/yingtian/yingtian:17/CP2A.260605.016/17OS4.0.261111.170143747.XRPDCN.S:user/release-keys`，sdk 37，security patch 2026-10-01，`pre-device=yingtian`。
- 解包：`rom/images/*.img`（45 个分区）；`product.img` 6.66GB、`odm.img` 3.1GB、`system.img` 945MB、`vendor.img` 675MB、`system_ext.img` 656MB、`mi_ext.img` 585MB、`vendor_boot.img` 205MB、`boot.img` 100MB、`vendor_dlkm.img` 40MB、`dtbo.img` 25MB、`init_boot.img` 16MB、`system_dlkm.img` 27MB。
- 镜像为 EROFS（LZ4_0PADDING）；已用 Debian 12 的 erofs-utils 1.5（`tools/erofs/usr/bin/fsck.erofs`）解出 `rom/vendor_root`（1.2GB）、`rom/vendor_dlkm_root`、`rom/system_ext_root`。

## GPU（Arm Mali-G2-Ultra NX）
- DDK：`# from vendor/xring/graphics/gpu/avalon_r56p0-15bet0/android/...`，即 **Mali DDK r56p0-15bet0**（"avalon"）。内核模块 `mali_kbase.ko` `.modinfo`: `version=r56p0-15bet0 (UK version 1.39)`，`import_ns=DMA_BUF`，含参数 `neural_allowed_mask`（"Additional optional bitmask to restrict which neural accelerator cores any CSG can enable" → 证实 CSG 可控制 NX 神经核）。
- 用户态：`vendor/lib64/egl/libGLES_mali.so`（101MB，GLES+Vulkan ICD 一体，Makefile 符号未查）、`vendor/lib64/hw/vulkan.mali.so`（133KB，Android Vulkan HAL）、`firmware/mali_csffw.bin`（344KB，CSF 固件）。`build.prop`: `ro.hardware.egl=mali`、`ro.hardware.vulkan=mali`、`ro.board.platform=xring_o3_asic`、`ro.soc.model=O3`、`ro.soc.manufacturer=XRing`、first_api_level=37、16K page。
- 内核：`mali_kbase`、`xr_gpufreq`（omarchy PR 证据）、`xring_drm`（显示）；O1 参考源码为 `drivers/gpu/arm/avalon_r49p1-*`。
- 已有 GPU 超分资产：`vendor/etc/gpu/xgameplus/` 下 `fsr1.0*.spv`、`xsr1.0.*.spv`、`xsr2.0.comp.spv`、`xsr2.0.{vert,frag}.spv`、`lut_128_128_R16F.bin`；`egl/libxgameplus.so`；`etc/gpu/vulkan_blur.bin`、`white_list/gpu_config.json`。

## NPU（VeriSilicon VIP9000 + 小米 xnnl/xnumd）
- `vendor/lib64/`：`libxnnl.so` 8,716,144B（与 Mac 拷贝同为 8.7MB，哈希待对）；`libxnumd.so` 1,008,128B；`libxnn.so` 1.36MB、`libxnn_llm.so` 6.05MB、`libxnn_op.so` 1.9MB、`libxnn_runtime.so` 765KB、`libxnn_cpu.so` 1.24MB、`libxnn_gpu.so` 35KB、`libxnn_mapping.so` 366KB、`libxnnapi.so` 35KB；`libNPURuntime.so` 186KB、`libNPURuntime_wrapper.so` 52KB、`libNBGlinker.so` 151KB；`libOpenVX.so` 6.6MB、`libOpenVXU.so` 52KB、`libovxlib.so` 5.7MB、`libVSC.so` 11.9MB、`libOpenCL.so` 199KB、`libSPIRV_viv.so` 3MB、`libCLC.so` 2.4MB、`libnpu_ainr.so` 200KB；`libNNArchPerf.so`、`libNNGPUBinary.so`、`libNNVXCBinary.so`、`libmnne_crypto.so`。
- `vendor/etc/npu/`：`compiler/VIP9000NANOQI_MP6_PID0X1000002B.config`、`compiler/include/CL/cl_viv_vx_ext.h`、`config/aon/config.json`、`models/ainr/*.bell`（AON 降噪模型）、`models/aon/*.nb`（FD/FLR/Gaze/HD/HG/LMK/QR 等）。
- `vendor/nnemodel/`：`aiclose_ecns`、`aiopen_ecns`（各 ~11.6MB）、`asc_int8`、`pad/`、`voiceprint`；`vendor/kwsmodel/main.so`、`xiaoai.so`。
- 内核模块：`hpc-boot.ko`、`hpc-mbox.ko`、`hpc-rpc.ko`、`hpc-xrp-boot.ko`、`hpc-xrp-task.ko`、`gpu_hotplug_cdev.ko` 等（`vendor_dlkm_root`），对应 `/dev/hpc-cdev`、xrp。

## 其他
- 工具：NDK r27c 已下载并解压 `tools/android-ndk-r27c`；`glslangValidator` 16.2、`spirv-val` 可用；Lavapipe（`lvp_icd.json` + `libvulkan_lvp.so`）可用于 CPU Vulkan 验证；无 clang/cmake/根权限，`apt-get download` 可用。
- 待办：提取 system/product/odm 中 vendor/prop、vulkan 扩展清单、system 内 gpu 相关；解析 boot/vendor_boot/dtbo；比对 libxnnl 哈希；查 libGLES_mali.so 的 Vulkan 扩展与 NX 符号；查 xnnl 内嵌 kernel 数。
