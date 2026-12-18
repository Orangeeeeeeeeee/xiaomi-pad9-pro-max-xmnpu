# 玄戒 O3 NPU（VIP9000 MP6）在 host 侧编译 NBG 的可行路径（2026-12-16）

## 结论（已验证）

在 x86_64 Linux 上，用 qemu-user 跑官方 Android aarch64 厂商库（libovxlib.so / libOpenVX.so / libGAL.so / libArchModelSw.so / libVSC.so / libCLC.so / libNBGlinker.so / libNNArchPerf.so + OpenVX 头 + `VIP9000NANOQI_MP6_PID0X1000002B.config`），配合开源 [TIM-VX 1.2.22](https://github.com/VeriSilicon/tim-vx) 构建一个小图并调用 `Graph::CompileToBinary`，**成功生成 VPMN NBG**（无需玄戒平板、无需在 pad 上运行编译器）：

```
IDENTITY status=0 chip_model=0x00009000 chip_revision=0x00009205 chip_product_id=0x0509000b chip_eco_id=0x60000000 customer_id=0x1000002b
SIZE status=1 size=8600
COMPILE status=1 written=8600
NBG magic=VPMN version=0x00010021 product=0x1000002b ... bytes=8600
```

（Erf 单算子，UINT8 4 元素；NBG 头部 version=0x10021，product 字段 = customer_id 0x1000002b，chip_model 显示 "dumm"（未设置时默认占位）。）

## 关键坑与解法

1. **libGAL 需要 `vendor.VIV_GPU_FILE` 属性**：`gcoHAL_QueryChipIdentityEx` → `gcoHAL_DeviceControl_NoKernel`(op 0x3a) → `gcoOS_GetEnv("VIV_GPU_FILE")`；`gcoOS_GetEnv` 实际调用 Android `property_get("vendor.VIV_GPU_FILE",...)`（VIV_ 开头的名字直接作为 property key，其它加 `vendor.` 前缀）读取 `os/config` 中 `VIP9000...config` 的路径，再 fopen/fscanf 解析 chipModel 等。qemu 下无 property 服务（无 `/dev/__properties__`），`property_get` 返回 0 → 该函数错误路径 **返回成功但输出指针为 NULL** → 调用者在 `libGAL.so+0xc4488` 解引用空指针 SIGSEGV。
   - 解法：`tools/npu/src/prop_shim.cc` 强符号覆盖 `property_get` / `__system_property_get`（`-rdynamic` 编译），把 `vendor.VIV_GPU_FILE` 指到 rootfs 内 config；其它属性返回空。许多 `vendor.*` 属性（VIV_*、VSI_*、NN_*）被查询，均返回空即默认值。
   - 设备上该属性由 vendor init 设置；`artifacts/web/npu/wave/waved_tools_npu-compiler_tim_vx_compile_erf.cc` 用 `VIVANTE_SDK_DIR` 等环境变量，Wave 的编译器采集脚本也检查 `VIV_GPU_FILE`。
2. **rootfs**：`tools/npu/make_rootfs.py` 把 `rom/vendor_root/lib64` + `rom/system_root/lib64`（bionic libc/libm/libdl/liblog/libc++/libcutils 等）+ NDK `libc++_shared.so` + `libtim-vx.so` 合入 `tools/npu/rootfs/{system/lib64,vendor/lib64,...}`；qemu 运行：`env -i PATH=/system/bin:/vendor/bin HOME=/data/local/tmp TMPDIR=/tmp tools/qemu-root/usr/bin/qemu-aarch64-static -L tools/npu/rootfs tools/npu/build/timvx_probe --op erf --out /tmp/erf.nbg`（注意 qemu `-L` 对 `/tmp/...` 写文件会落到宿主 `/tmp`，`/data/local/tmp` 之前写入失败即因此；用 `/tmp/...` 或绝对宿主路径即可）。
3. **libtim-vx.so**：从 `VeriSilicon/tim-vx`（v1.2.22 源码在 `artifacts/web/ovxlib/TIM-VX-main`）用 NDK r27c clang 18 编出 `libtim-vx.so`（`tools/npu/build/timvx-install`，18.7MB），链接未定义符号由 vendor+system 库闭包满足（qemu 运行时用 bionic linker64）。
4. **挂载/执行细节**：gdb-multiarch 在 `/tmp` 下用 `LC_ALL=C.8.8`；`tools/gdb/` 下解出 Debian bookworm gdb + 依赖。`id_probe` 单独调用 `gcoHAL_QueryChipIdentityEx` 返回 st=-1（无内核设备时），在 TIM-VX Context 创建后同一查询返回 0 且给出 chip 信息——说明 TIM-VX / OpenVX 初始化会把软件模型设为可用（不依赖 `/dev/galcore`）。
5. 设备/架构：config chipModel 0x9000（VIP9000）、chipRevision 0x9200（运行时报告 0x9205）、productID 0x0509000b、customerID 0x1000002b（打印为 product=0x1000002b 与 NBG 一致）、ecoID 0x60000000。设备侧 vendor 库 41 个（闭包），含 `libNNVXCBinary.so`（94MB，指令编织/代码生成？）、`libNNGPUBinary.so`、`libNPURuntime.so`、`libovxlib.so`（1.2.19）/`libOpenVX.so`/`libGAL.so`/`libVSC.so`/`libCLC.so`/`libNBGlinker.so`/`libArchModelSw.so`/`libmimodelsecurity.so` 等；无 TIM-VX 库（libtim-vx 为开源实现，运行时内部走 OVXLIB/OpenVX）。
6. 工具：`tools/npu/src/timvx_probe.cc`（TIM-VX 图 → CompileToBinary → NBG 文件）、`tools/npu/src/id_probe.cc`、`tools/npu/src/prop_shim.cc`、`tools/npu/make_rootfs.py`；编译命令：
   `$NDK/aarch64-linux-android35-clang++ -O2 -std=c++17 -rdynamic -I tools/npu/build/timvx-install/include -o tools/npu/build/timvx_probe tools/npu/src/timvx_probe.cc tools/npu/src/prop_shim.cc -L tools/npu/build/timvx-install/lib -ltim-vx -L tools/npu/vivsdk/lib -lGAL -Wl,--disable-new-dtags -Wl,-rpath,/vendor/lib64:/system/lib64 -Wl,--dynamic-linker=/system/bin/linker64 -Wl,--allow-shlib-undefined`
   （qemu 运行需 `-L tools/npu/rootfs`，env 清空并设 `PATH=/system/bin:/vendor/bin HOME=/data/local/tmp TMPDIR=/tmp`。）

## 下一步：FSR4 → TIM-VX → NBG

- TIM-VX 能力：`ops::Conv2d`（WHIcOc 权重 [KH,KW,CI,CO]，支持 stride/pad/dilation/multiplier=groups?，`multiplier = weights/group`；depthwise 用 `[WHIc(Oc)1]` 即 multiplier=1? 需看 conv2d.cc 与测试；另有 `ops::Deconv2d`、`ops::DataConvert`（quantize/dequantize/requantize，按 input/output tensor 的 Quantization 自动推断）、`ops::Add`/`AddN`、`ops::Pad`、`ops::Slice`、`ops::StridedSlice`、`ops::Concat`、`ops::Reshape`、`ops::Transpose`、`ops::Relu`/`Clip`/`Maximum`、`ops::Cast` 不存在但 `DataConvert` 承担类型/量化转换；量化类型：`QuantType::{NONE, ASYMMETRIC, SYMMETRIC_PER_CHANNEL, ASYMMETRIC_PER_CHANNEL, DYNAMIC_FIXED_POINT}`，tensor `Quantization(QuantType, scale, zero_point)` 或 per-channel `(type, channel_dim, scales, zero_points)`；权重/偏置也可作为 CONSTANT tensor 带量化；DataConvert 测试见 `src/tim/vx/ops/simple_operations_test.cc`）。
- FSR4 4.0.2 INT8 balanced 14 pass 的数据流已在 `notes/fsr4-frontend.md` 与 `tools/fsr4/lower_tosa.py` 中完整描述；目标是写 `tools/npu/fsr4_timvx`（C++ 生成器/计划由 Python 生成、权重二进制 + 层表）：
  1. p0：FP16 Conv2d k2s2b（7→16 ch，可 pad 输入到 8/16；fp16 输出），随后 Quant（fp16→int8，DataConvert）。
  2. p1..p12：int8 量化 conv（Conv2d + bias + output Quantization=out_scale/zero0）与残差 Add（int32? TIM-VX Add 支持 int8 带量化？不匹配时用 DataConvert 到 int32/fp16? 需验证）；CNB 的 3×3 稠密 conv 16→16；FNB 的 conv/pw、7×7? 按 model.json layer 定义；CT2D 用 Deconv2d；p13 输出 fp16：Deconv2d int8→int32 累加后 DataConvert 到 fp16 / 或 Deconv2d 输出 fp16（TIM-VX 支持 deconv 输出 float16？需试）；p9/p11 skip 连接（p5/p2 输出通道切片/拼接）。
  3. API 验证顺序：先用 `timvx_probe` 扩成逐 op 小图编译测试（Conv2d int8、Deconv2d、DataConvert、Add、Pad/Slice/Concat），确认 NBG 编译成功及布局；再拼 FSR4 全图，编译出 `out/fsr4_yingtian/fsr4_yingtian_npu.nbg`（目标 1080p 静态 shape）。
  4. 无设备，无法执行验证 NBG 数值；可做结构检查（VPMN header、大小、字符串/层数）并在真机后跑 `libxnn`/`xcx` 或 `sdk/device` 扩展。
- 安全/性能提示：NBG 仅由官方库生成（TIM-VX 调 libovxlib）；无真机无法验证 NPU 对 4/7/16 非 8 对齐通道、fp16 deconv、per-channel 量化的实际支持，编译阶段会报错即调整 pad。

---

> **更新（2026-12-16 03:08）**：FSR4 4.0.2 INT8 balanced 全 14 pass 已用本工具链编译为 NBG（64×40 417,360 B；1080p 6,307,384 B，VPMN 1.33，解析 layer_count=56）。完整记录见 `notes/npu-fsr4-nbg.md`；`notes/acuity-graph-plan.md` 中的“下一步”已由该文件替代。
