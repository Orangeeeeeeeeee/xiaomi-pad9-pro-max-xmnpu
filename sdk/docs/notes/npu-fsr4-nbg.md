# 玄戒 O3 NPU 离线 NBG 编译工具链 —— FSR4 全图编译成功（2026-12-16）

## 1. 成果摘要

- 用设备厂商的 VeriSilicon 编译器闭包（`libovxlib.so` 1.2.19 / `libOpenVX.so` / `libOpenVXU.so` / `libVSC.so` / `libCLC.so` / `libArchModelSw.so` / `libNBGlinker.so` / `libNNArchPerf.so` / `libGAL.so`）加开源 **TIM-VX 1.2.22**（NDK r27c 编译，`libtim-vx.so` 18.7 MB），在 x86_64 Linux 上用 **qemu-aarch64 user-mode** 执行，**无需平板**即可把图编译成该设备 NPU 可用的 VPMN NBG。
- **FSR4 4.0.2 INT8 balanced 全 14 pass 已编译为 NBG**（目标 VIP9000 MP6，`customerID=0x1000002b`）：

| 产物 | 大小 | sha256 | 编译耗时 (qemu) |
|---|---|---|---|
| `fsr4_64x40.nbg` | 417,360 B | `d9a1afb522b2e81394325da9609c15e5a90c3d48275e91add049ca8b58edca93` | 3.85 s |
| `fsr4_1080p.nbg` | 6,307,384 B | `071dbdbf8b4fb37dcfd2ce1bb553e803deb28be864942ab8f8d9a956403e78da` | 2 m 33 s |

- NBG 结构（用 Wave 仓库的严格解析器 `artifacts/web/npu/wave/waved_scripts_npu_nbg_format.py parse` 检查通过）：`magic=VPMN`、`version=0x00010021`（1.33）、`format_family=v1-fixed`、`product=0x1000002b`、**layer_count=56**、`input_count=1`、`output_count=1`、input 名为 `input/output[0]`、output 名为 `uid_103_out_0`；`operation_count` 与分辨率相关（64×40：328；1080p：17176），对应 `operation_table` 10,496 B→549,632 B、`patch_data` 106,200 B→3,198,440 B（OVXLIB 按张量尺寸展开 task/patch）。解析器仅给出 1 条 warning：`version exceeds pinned public TIM-VX parser maximum`（公开 TIM-VX 自带的 NBG 解析器上限低于设备 OVXLIB 1.2.19 输出的 1.33；结构与头部无异常）。
- 产物：`out/fsr4_yingtian_npu/`、`sdk/npu/out/`（NBG + manifest）；工作副本 `tools/npu/build/fsr4_timvx_gen*`。
- **设备端执行器已就绪（本轮新增）**：`fsr4_timvx_run`（`tools/npu/src/fsr4_timvx_run.cc`，已编入 `sdk/npu/bin/`）用 TIM-VX 的 `ops::NBG` 载入预编译 NBG 并 `Graph::Compile/Run`；在 qemu 下用它载入 64×40 NBG：`Compile()=1`（**NBG 被设备厂商 OVX/TIM-VX NBG 加载器接受**）、`Run()=1` 但为 no-op（无 NPU 硬件，输出全零），数值执行与性能对拍仍需真机（见 §5/§6）。IO 布局：TIM-VX WHCN 张量 `{W,H,8,1}` 的内存布局为 NCHW，即输入/输出文件为 `(8,H,W)` float16（非 NHWC），已备 64×40 测试向量与对拍脚本。

## 2. 工具链复现

### 2.1 TIM-VX
- 源码：`artifacts/web/ovxlib/TIM-VX-main`（VeriSilicon/tim-vx v1.2.22）。
- 配置（`tools/npu/build/timvx/CMakeCache.txt`）：
  `CMAKE_TOOLCHAIN_FILE=$PWD/tools/android-ndk-r27c/build/cmake/android.toolchain.cmake`、`ANDROID_ABI=arm64-v8a`、`ANDROID_PLATFORM=android-35`、`CMAKE_BUILD_TYPE=Release`、`CMAKE_INSTALL_PREFIX=$PWD/tools/npu/build/timvx-install`、`EXTERNAL_VIV_SDK=$PWD/tools/npu/vivsdk`、`OVXLIB_INC=$PWD/artifacts/web/ovxlib/TIM-VX-main/src/tim/vx/internal/include`、`OVXLIB_LIB=$PWD/rom/vendor_root/lib64/libovxlib.so`、`TIM_VX_USE_EXTERNAL_OVXLIB=ON`、`TIM_VX_ENABLE_LAYOUT_INFER=ON`、`TIM_VX_DBG_ENABLE_TENSOR_HNDL=ON`，其余示例/测试/GRPC/自定义算子关闭。
- `cmake --build tools/npu/build/timvx -j12 && cmake --install ...` 得到 `tools/npu/build/timvx-install/{include,lib/libtim-vx.so}`（19 MB）。
- `tools/npu/vivsdk/`：仅放链接所需的 `lib/{libGAL,libOpenVX,libOpenVXU,libVSC,libCLC,libArchModelSw,libNNArchPerf}.so` 与 `include/{CL,VX}` 头（共 1 MB）。

### 2.2 qemu rootfs
- `tools/npu/make_rootfs.py`：从 `rom/vendor_root/lib64`、`rom/system_root/lib64` 解析 NEEDED 闭包并以符号链接放进 `tools/npu/rootfs/system/lib64`（rootfs 总 5 MB）；`rootfs/system/bin/linker64` → `rom/system_root/system/bin/bootstrap/linker64`；`rootfs/vendor/etc/npu/compiler/VIP9000NANOQI_MP6_PID0X1000002B.config`。
- 运行：`env -i PATH=/system/bin:/vendor/bin HOME=/data/local/tmp TMPDIR=/tmp tools/qemu-root/usr/bin/qemu-aarch64-static -L tools/npu/rootfs <bin>`。
- **属性 shim**：`tools/npu/src/prop_shim.cc`（`-rdynamic` 编译，强符号覆盖 `property_get`/`__system_property_get`），把 `vendor.VIV_GPU_FILE` 指到 config 路径；否则 libGAL 的 `gcoOS_GetEnv` 在 qemu 下（无 property 服务）返回 0 但输出指针未写，后续空指针解引用 SIGSEGV（`libGAL.so+0xc4488`）。
- 身份查询（TIM-VX Context 初始化后）：`chip_model=0x00009000`、`chip_revision=0x00009205`、`chip_product_id=0x0509000b`、`chip_eco_id=0x60000000`、`customer_id=0x1000002b`；裸调 `gcoHAL_QueryChipIdentityEx` 的 `id_probe` 返回 -1（无内核设备），但 TIM-VX 的编译不需要它。
- **qemu 路径注意**：guest 写 `/tmp/xxx` 落到宿主 `/tmp/xxx`（不是 `rootfs/tmp`），所以 NBG 输出用 `/tmp/...` 直接取宿主文件；`/data/local/tmp` 之前写入失败即此因。

### 2.3 小探针
- `tools/npu/src/timvx_probe.cc`：Erf UINT8 单算子 → CompileToBinary → `8600 B` NBG（`VPMN`，version `0x00010021`，product `0x1000002b`）。
- `tools/npu/src/optest.cc`：逐 op 编译测试（见 §3）。

## 3. TIM-VX 算子支持矩阵（NBG 编译阶段，qemu）

| 测试 | 结果 |
|---|---|
| int8 Conv2d 3×3 (16→16) | OK |
| int8 Conv2d 1×1 (16→32) | OK |
| int8 Conv2d k2s2 (16→32) | OK |
| int8 Conv2d 32ch (32→32) | OK |
| fp16 Conv2d (8→16, k2s2, fp16 bias) | OK |
| int8→fp16 Conv2d（i8 输入 + fp16 输出的 conv） | **FAIL**（编译器拒绝；改为 int8 输出 + DataConvert 到 fp16） |
| fp16 偏置 int8 DeConv2d → fp16 | **FAIL**（bias 必须是 int32 量化） |
| int8 DeConv2d → int8 / → fp16（int32 bias） | OK |
| int8 DeConv2d 16→16 → fp16 | OK |
| DeConv2d 64→32、32→16 | OK |
| DataConvert fp16→int8、int8→int8、int8→fp16 | OK |
| Add int8、Relu int8、Slice+Concat int8 | OK |

结论：p0 用 fp16 conv → DataConvert（int8）；p1–p12 用 int8 conv（int32 bias）；p13 的 DeConv2d 用 int8 输入 + int32 bias + fp16 输出（编译通过，设备上是否需要改为 int8 输出 + DataConvert 待真机验证）。

## 4. FSR4 → TIM-VX 图生成器

文件：`tools/npu/gen_fsr4_timvx.py`（生成 C++ 与内嵌 base64 权重）、`tools/npu/src/fsr4_builder.h`、生成的 `tools/npu/build/fsr4_timvx_gen.cc`（195,505 B，104 个权重 blob，92 个张量语句，**103 个 op**）。

- 编译：`aarch64-linux-android35-clang++ -std=c++17 -O2 -rdynamic -I tools/npu/build/timvx-install/include -I tools/npu/src fsr4_timvx_gen.cc prop_shim.cc -L tools/npu/build/timvx-install/lib -ltim-vx -L tools/npu/vivsdk/lib -lGAL -Wl,-rpath,/vendor/lib64:/system/lib64 -Wl,--dynamic-linker=/system/bin/linker64 -Wl,--allow-shlib-undefined -o tools/npu/build/fsr4_timvx_gen`。
- 运行：`qemu-aarch64-static -L tools/npu/rootfs tools/npu/build/fsr4_timvx_gen --w 1920 --h 1080 --out /tmp/fsr4_1080p.nbg`（打印 `BUILD ok ops=103 weights=104 out_shape=1920x1080x8x1`、`SIZE/COMPILE status=1`、NBG 头解析；退出码 0）。形状在 C++ 侧按 H/W 运行时推导。
- 图语义与 TOSA 降级版本逐层一致：
  - p0：`conv_f16`（WHIO 权重 [2,2,8,16] 存储，实际输入 8ch 中第 8 通道为 0）→ `dc_f16_i8` @ 0.012475206516683102。
  - p1/p2/p12 ConvNextBlock：in→L0 3×3 16→16 → L1 1×1 16→32+Relu → L2 1×1 32→16 → `add_i8`（**Add 输出 scale 必须取 conv 的 out_scale**，初版曾误用 residual scale，OVXLIB `vsi_nn_QuantCheck` 报 `input_scale*weight_scale != bias_scale`）。
  - p3/p6 分组输出 conv：拆两个半通道 `conv_i8`（各自 out_scale 为 `out_scale_grouped[h]`）。
  - p4/p5/p7/p8/p10 FasterNetBlock：输入分组切片 A/B；L0 对每组做 3×3 partial conv 后 `concat_i8` 与 B 拼接；L1 1×1 + Relu；L2 1×1 contract 拆两半各自与 residual `add_i8`（A 或 B），输出 scale = conv out_scale。
  - p9/p11 FNB_CT2D_ADD：L0–L2 同上（输出 64/32ch）；L3 DeConv2d 拆两半（in 64/32→out 32/16 或 8）输出 int8；skip 来自 `outs[5]`（p5, 32ch）或 `outs[2]`（p2, 16ch）；skip 切片后与 deconv 输出 `add_i8`。
  - p13 CNB_CT2D：L0 3×3 16→16、L1 1×1 16→32+Relu、L2 1×1 32→16 + residual Add、L3 DeConv2d 16→8 int8→fp16（`out_f16=true`），作为唯一输出 `OUTPUT`。
- 权重/偏置：TIM-VX conv 权重按 OIHW（[co,kh,kw,ci]）重排；int32 bias `b_i32 = round(bias_f16 * in_scale * w_scale)`（zero_point=0），bias 量化 scale = `in_scale * w_scale`；per-tensor 非对称量化（zero_point=0）。
- 布局依据：OVXLIB/TIM-VX 张量内存顺序是 shape 维度的逆序——conv2d 测试（`conv2d_test.cc`）`weight_shape {W,H,I,O}` 而权重数据注释为 `oihw`；`docs/Programming_Guide.md` 明示 "WHCN in OpenVX is NCHW in Caffe"。因此输入/输出内存为 NCHW `(8,H,W)`，DeConv2d 按 `{KW,KH,CI,CO}` shape + `[co][ci][kh][kw]` 数据打包（与 conv 同规则；真机对拍时若 p13 异常优先核对 deconv 权重通道序）。
- 形态：单输入 `input/output[0]`（fp16，WHCN 张量 {W,H,8,1}）；单输出 fp16 {W,H,8,1}。

## 5. 验证状态与风险

- 编译级：NBG 头/结构/层数（56 layers）经独立解析器检查通过；Wave 解析器报告 `version exceeds pinned public TIM-VX parser maximum`，是版本号上限差异（1.33 > 公开解析器上限），未发现结构错误。
- 数值级：**未在 NPU 上执行**（qemu 无硬件、无 NPU 模拟器）。同语义的数值参考来自 TOSA 与 WGSL host 路径（见 `notes/fsr4-tosa-validation.md`、`notes/fsr4-frontend.md` §11），但在 NBG 路径上的 fp16 p0 累加顺序、int32 bias 折入、DeConv fp16 舍入与设备实际行为仍需真机对拍。
- NBG 加载级：`fsr4_timvx_run --nbg out/fsr4_64x40.nbg --w 64 --h 40 --input out/fsr4_64x40_input_nchw.f16` 在 qemu 下 `Compile status=1`、`Run status=1`，但真实输入/零输入输出均全零（qemu 无 NPU 硬件，Run 为 no-op，日志 `/tmp/run_nhwc.log` 无错误），因此这只证明 **OVX/TIM-VX NBG 加载器接受了该 NBG（56 层、328 op、VPMN 1.33）**，不等价于数值或性能验证。反证（2026-12-16 03:19）：把同一 NBG 截断到 100 B 后同一路径 `Compile status=0`，OVXLIB 报 `E [.../Vivante_ML_Toolkit_OVXLIB_dev/src/vsi_nn_graph.c:compute_node:447] Create node[0] NBG fail`；随机字节 NBG → SIGSEGV；改 magic → runner 直接拒绝（exit 2）。说明 `Compile()` 确实进入设备版 OVXLIB 1.2.19 的 NBG 解析/建图路径（源码路径含 `vendor/xring/ai/compiler1225`，印证小米构建布局）。`Run()` 无硬件时返回 1 但不写输出，不能作为执行成功依据。
- 执行器输入拷贝时机（03:23 修正）：`CopyDataToTensor` 改到 `Compile()` **之后**、`Run()` 之前（TIM-VX 张量 id 在 `CreateTensor` 时分配，但张量内存/句柄在 `SetupGraph` 才创建；canonical 顺序见 `conv2d_test.cc` 与 `samples/custom_lenet`：Compile → CopyDataToTensor → Run；`graph_test.cc` 的 NBG 示例把 Copy 放在 Compile 前，存在静默丢弃数据的风险，已有版本在 Compile 前拷贝会返回 true 但不保证写入）。qemu 复测：`Compile status=1`、`Run status=1`、`CopyDataToTensor` 成功、输出 40960 B 全零；新 runner sha256 `ccf38ad201939791…`，已同步 `tools/npu/build/`、`sdk/npu/bin/`、`sdk/npu/src/`。
- 风险：① 设备端加载/执行自编 NBG 的接口未验证（厂商运行时 `libNPURuntime`/`libxnn_runtime`/`libxnn` 与 OpenVX/TIM-VX 路线）；② NPU 需要 root/设备权限与正确的 `vendor.VIV_GPU_FILE` 等属性；③ 非 8 对齐通道、fp16 deconv、per-channel 量化在设备驱动上的实际支持未知；④ 性能未知（1080p 14 层）。

## 6. 设备端上机计划（待平板可连）

1. 推 `sdk/npu/{bin,out,lib}` 到 `/data/local/tmp/fsr4_npu`；设备 root 后设 `LD_LIBRARY_PATH=/vendor/lib64:/data/local/tmp/fsr4_npu/lib` 与 `VIV_GPU_FILE=/vendor/etc/npu/compiler/VIP9000NANOQI_MP6_PID0X1000002B.config`（或使用带 prop_shim 的二进制）；优先用设备自带 `/vendor/lib64` 闭包，若 `libtim-vx.so`/OVXLIB 版本冲突（设备是 libovxlib 1.2.19）则用 `sdk/npu/lib` 或 `sdk/npu/scripts/build_runner.sh` 现场重编。
2. 先复测编译：`fsr4_timvx_gen --w 64 --h 40 --out /tmp/t.nbg`；再跑执行器：`fsr4_timvx_run --nbg out/fsr4_64x40.nbg --w 64 --h 40 --input out/fsr4_64x40_input_nchw.f16 --output /tmp/out.f16`（IO 为 NCHW 平面 `(8,H,W)` float16；`--w/--h` 必须与 NBG 的编译分辨率一致）。
3. 对拍：`npu_compare.py --ref tools/fsr4/tests/fsr4_ref_64x40_seed0.npz --device-out /tmp/out.f16`（或直接与 `fsr4_64x40_ref_out_nchw.f16` 逐字节/浮点差对比）；目标 SNR ≈29 dB、约 96.5% 元素 0 差（p13 输出 fp16）。随后用种子按 1920×1080 生成输入（`fsr4_ref.py` 的 `input` 通道补 8 通道并转 `(8,H,W)`）测 1080p 端到端时延。
4. 若 NBG 执行失败：先查 `VIV_GPU_FILE`/权限/`/dev/galcore` 或 NPU 设备节点；再回退为「TIM-VX 运行时构图 + `Graph::Run`」（同生成器不改 NBG，去掉 `CompileToBinary` 改用 `Compile/Run`）或 NX/TOSA 路线（VGF 已就绪）。

## 7. 文件清单

- 脚本/源码：`tools/npu/{make_rootfs.py,gen_fsr4_timvx.py,npu_compare.py,build_runner.sh,src/{fsr4_builder.h,fsr4_timvx_gen.cc,fsr4_timvx_run.cc,prop_shim.cc,timvx_probe.cc,optest.cc,id_probe.cc}}`（同步在 `sdk/npu/{scripts,src}/`）
- 构建：`tools/npu/build/{fsr4_timvx_gen,fsr4_timvx_run,timvx_probe,optest,id_probe}`、`tools/npu/build/timvx-install/`、`tools/npu/vivsdk/`、`tools/npu/rootfs/`
- 产物：`out/fsr4_yingtian_npu/{fsr4_64x40.nbg,fsr4_1080p.nbg,fsr4_64x40_input_nchw.f16,fsr4_64x40_ref_out_nchw.f16,manifest_npu.json}`、`sdk/npu/out/`
- 解析记录：`artifacts/web/npu/nbg/fsr4_*.nbg`；`notes/npu-host-compiler.md`（工具链细节）、`notes/acuity-graph-plan.md`（方案背景）

## 8. 真机（2026-12-16，root）：NBG 编译在设备上逐字节复现；NBG 在当前 O3 内核 ABI 下不可执行，O3 NPU 实际栈为 xnnl/mida

- 设备连接：USB 调试接在 Mac + `adb tcpip 5555` → host 用 `adb -s 192.168.233.158:5555`。用户在 08:25 给 shell 授 root 后，`adb shell id` 为 `uid=0(root) context=u:r:ksu:s0`（KernelSU 已加载，`/system/bin/su` 可用）。**所有文件只写 `/data/local/tmp`，未触碰系统分区**（用户约束 m02349；bootloader 仍锁定）。
- 代码/库推送目录：`/data/local/tmp/fsr4_npu/`（`fsr4_timvx_gen`、`fsr4_timvx_run`、`optest`、`timvx_probe`、`libtim-vx.so` + 8 个厂商编译期库、NDK `libc++_shared.so`、64×40 NBG/输入）。运行时 `LD_LIBRARY_PATH=/data/local/tmp/fsr4_npu:/vendor/lib64:/system/lib64`。
- 设备端编译：`fsr4_timvx_gen --w 64 --h 40` 首次失败（`SIZE status=0`），原因是 `libovxlib.so` 在运行期 `dlopen("libNNVXCBinary.so")`，而设备 `/vendor/lib64/libNNVXCBinary.so`(94,732,208 B) 和 `libOvx12VXCBinary.so`(12,096,352 B) 是 `0600 root`、shell 不可读；从 `rom/vendor_root/lib64` 取 ROM 内同字节副本放到 `/data/local/tmp/fsr4_npu` 后成功。**设备生成的 `fsr4_64x40.nbg` 为 417,360 B，sha256 `d9a1afb522b2e81394325da9609c15e5a90c3d48275e91add049ca8b58edca93`，与 host qemu 产物逐字节一致**；`timvx_probe --op erf` 8600 B 成功；`optest` 在设备上只失败 `conv16_in8out`、`deconv8_f16bias`（与 qemu 一致）。
- 执行：`fsr4_timvx_run --nbg fsr4_64x40.nbg --w 64 --h 40 --input … --output out_dev.f16` → `Compile status=1`、`Run status=1`、写出 40960 B，但**输出全零**（与 qemu 一致）；logcat 只有 `v_gal: [galcore]: Warning: chipVersion mismatch, database chipRevision=0x9205 register read chipRevision=0x9200`，无其它 NPU 日志。即 NBG 加载器接受该 NBG，但没有真正执行。
- 失败根因（反汇编 + LD_PRELOAD ioctl 追踪）：
  - TIM-VX/OVXLIB 的 NBG 运行时 `libNPURuntime.so`（NEEDED `libNBGlinker.so` 等；日志 tag `mnne_runtime`；版本串 `VIPLite driver software version 1.16.7.xring_o1.0`）走 `device/platform/sft/*` 路径。用 `prop_shim` 把 `vendor.VIV_GPU_FILE` 指向 `/vendor/etc/npu/compiler/VIP9000NANOQI_MP6_PID0X1000002B.config` 后，`gcoHAL_QueryChipIdentityEx` 正常（chip_model 0x9000，productID 0x0509000b，chip_revision 0x9205）；`Device::Get` 绕过 O1 的 `/dev/hpc-heap` ioctl `0x80045800` 后返回 0；`Network::Create` 在 `memory_driver.cpp:246` 失败：`ioctl(fd = /dev/hpc-rpmsg, 0xc03c5800)` 返回 ENOTTY。
  - 内核现状：O3 的 `hpc-rpc.ko` 的 `hpcrpc_device_ioctl` 只支持命令 `{0x4806,0x4807,0x40184806,0x40604800,0x40604801,0x40604802,0x80184805,0xc0105201,0xc0105202,0xc0105203}`；`hpc-boot.ko` 的 hpc-mem-ctrl 只支持 `0x80105800`，hcdev `0x5800-0x5802`(+0x580a-c no-op)，hmdr `0xc0084d01/04/05,0xc01c4d03`。没有 O1 的 `/dev/ocm-buf`，没有 `hpc-heap 0x80045800` 或 `0xc03c5800/5801`（地址来自 `hpc_mem_ctrl_ioctl` 汇编）。
  - `libNPURuntime.so` 全部 ioctl 命令属于 O1/sft 集合：`{0x5800, 0xc0085802, 0x5801, 0x5802, 0x80045800, 0xc0084f01, 0xc0184800, 0xc03c5800, 0xc03c5801, 0x40086200, 0x40086201, 0xc0084d02}`，与 O3 `hpc-rpc` 无交集；而 `libxnumd.so` 命令集合 `{0x4807, 0x5800, 0x5802, 0x40086200, 0x40086201, 0x40184806, 0x40604801, 0x40604802, 0x80086b01, 0x80105800, 0x80184805, 0xc0184800, 0xc0405804, 0xc0405805, 0xc0405806}` 与 O3 内核匹配。结论：**libNPURuntime/libNBGlinker/OVXLIB 是 O1 遗留的 NBG 运行时，无法在 yingtian（O3）内核上执行**（设备上 XrCamProvider 虽加载这些库，但实际 NPU 执行走 xnumd/xnnl 路径）。
- O3 NPU 实际可执行路径：`libxnumd.so`（xnumd = XRing NPU UMD，xnrt/mida API）+ `libxnnl.so`（bellv100 图 API；内嵌 65 个 ET_EXEC `.mida` ELF、686 个预编译 kernel，含 `convSplitHW`、`dwConv*`、`pad`、`concat`、`quant`、unary、`transpose`、`crop`、`gridsample` 等；导出 `xnnlCreateTensorDescriptor`、`xnnlCreateConvDescriptor`、`xnnlSetConvDescriptor`、`xnnlConvCreateGraph`、`xnnlConvDataReorder`、`xnnlGetDataReorderSize` 等；`xnnlCreate` 时经 wrapper 表加载全部内嵌 ELF；xnnl 通过 `dlopen("libxnumd.so")` 解析 mida* 与 MIBox* 符号）。`j4ger/o3-experiments` 已在 18 Fold（O3）上用 xnnl 图 API + mida 子图跑通 RMSNorm/Softmax/GGML unary 等；`xnnlConvCreateGraph` 的 12 参数 ABI 与 conv descriptor 语义仍在逆向（`notes/xnnl-graph-api.md` §1.7）。
- 定位：TIM-VX + 厂商 OVX 编译器的 NBG 编译链是成功的**离线编译器**交付（设备与 host 产物逐字节一致），但 yingtian 上**没有可用的 NBG 执行路径**；FSR4 在 O3 NPU 上运行需改走 xnnl/mida 预编译 kernel 路线（后续工作，本轮未完成）。真机 GPU/NX 的 VGF 执行验证见 `notes/device-vgf-validation.md`（已成功，与 host 仿真逐位一致）。
