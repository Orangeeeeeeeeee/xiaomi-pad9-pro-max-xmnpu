# 小米平板9 Pro Max（yingtian / 玄戒O3）Mac 侧 NPU 逆向分析

- 分析者：mac-analyst（tree=tree-e030d91fe31aff2b，task=recon-analysis 的 Mac 侧）
- 工作区：`/vol1/1000/DeepSeek 工作区/小米Pad项目`
- 分析对象：工作区 `artifacts/mac/` + Mac `Orange@192.168.233.132` 上的 `/Volumes/Data/Code/xiaomipad项目`、`/Volumes/Data/Code/xiaomipad-build/droiddeck`
- 只读分析 Mac 原件；产物写入 `artifacts/mac-analysis/` 与本文件。
- 日期：2026-12-15

## 0. 摘要（先看这里）

1. **`npu-patch/` 补丁只是 ELF 动态链接元数据修补，不注入任何算子或代码。** `libxnnl.so` / `libxnumd.so` 的 `.text/.rodata` 未变，`dynsym` 符号表逐项一致（815 / 1350 项），只把 `DT_NEEDED` 从 `libc++.so` 改成新增字符串 `libc++_shared.so`，并把 `.note.*`、`.dynsym`、`.dynstr` 搬到文件末尾新加的 RW LOAD 段、旧区填 `0x5a`。BuildID 因 `.note.gnu.build-id` 原样拷贝而未变。**没有 FSR/upscale/frameInterpolation/gridSample 新符号被注入。**
2. **`libxnnl.so` 内嵌 65 个 NPU 内核 ELF**（自定义 machine=288，`ET_EXEC`，符号前缀 `llvm.xmnpu.kernel.*`，`.mida` 模块名）。已全部静态提取到 `artifacts/mac-analysis/kernels/`（66 个文件：65 个来自 libxnnl + 1 个来自 libxnumd 的 `copyData`）。这些是算子级内核（gridSample、frameInterpolation、CRR、Aisync3DLut、YUV2RGB、conv、concat、pad、quant、layernorm、gemm、softmax、pool 等），**其中没有任何 FSR4 / super-resolution 专用内核**。
3. **现有 NPU 应用链路**：`libxnumd.so` 提供 `mida*` 驱动 API（device/module/memory/graph/stream），`libxnnl.so` 提供 `xnnl*`（`xnnlGetDiscreteElfCount/Data/Size` 等）。`xnpu_api.c` 通过 `xnnlGetDiscreteElfData/Size` 拿内核 ELF → `midaModuleLoadData` → `midaModuleGetFunction`；`midaMemoryAlloc(..., flags=5, ...)` 分配 NPU 内存；`midaGraphAddKernelNode` + `midaGraphInstantiate` + `midaStreamLaunchGraphAsync` 下发。`xnpu_api.c` 只使用了两个内核（另有 `api_test.c` 对它们做正确性测试，本次未在 arm64 环境运行）：
   - `elf[33]` `gridSampleFloat`：2x 空间上采样（`xnpu_upscale2x`，C 通道、H×W→2H×2W，512 线程/块，sharedMem=0x20000）；
   - `elf[29]` `frameInterpolationFloat`：两帧+光流+mask 插帧（`xnpu_frame_interp`，3 个 64B TMA descriptor，31 个参数，sharedMem=0x20000）；
   - `elf[22]` `DemoAddKernel` 是示例/测试核。
4. **Mac 已有 FSR4 项目是 Qualcomm Hexagon HTP（QNN）路线**，不是玄戒路线：`tools/upscale/layer` 是 DroidDeck 从 Winlator-NeuralScale（r5）移植的 Vulkan 层，包含 FSR 3.1 / FSR 4.0.2 / 4.1.1 Full / 4.1.2 Lite、SGSR2、XeSS。它需要的“FSR4 专用文件”主要是：
   - **`.wpack`（魔数 `FSR4WPK1` = `0x314B505734525346`）** 神经网络图+权重包：`fsr4_v07_i8.wpack`（4.0.2）、`fsr412_lite/fsr412_lite_i8.wpack`（~35KB）、`fsr411_full/performance/fsr411_full_zc_{s8,i8}.wpack`、`fsr412_lite/fsr412_lite_zc_{s8,i8}.wpack`；
   - 运行时由 Qualcomm `libQnnHtpPrepare.so` 在设备上编译成 `<arch>/<name>_cache.bin`（仅 v79/v81 HTP）；
   - 以及配套的 SPIR-V（GPU 回退）、QNN 库/`adsp/libQnnHtpV81Skel.so`、48MB 级 `initializers.bin` 等。**这些文件都不在仓库里，Mac 上也未找到现成的 `.wpack`/`initializers.bin`/QNN 库。**
5. **仓库内未发现任何 FSR4 权重、wpack、QNN 二进制或 NPU 编译器/工具链**（无 `xnnc`、`xsi`、`xnn`、`npuc`、`qnn`、`qairt`、`snpe`、`adb`）；`~/.zsh_history` / `~/.bash_history` 无相关拉取命令；Mac 旧 DSH 会话（436B）解压后只有会话头与权限设置，**没有正文**。因此**没有找到从平板拉取 `libxnnl.so/libxnumd.so` 的原始命令/脚本**（推断为手动 `adb pull` 或已清空会话中执行，未留痕）。
6. 对玄戒的启示：QNN HTP 路线不可直接复用；`libxnnl.so` 本身已导出较完整的图 API（`xnnlConvCreateGraph`、`xnnlConcatCreateGraph`、`xnnlPadCreateGraph`、`xnnlMathCreateGraph`、`xnnlActivationCreateGraph`、`xnnlQuantizeCreateGraph`、`xnnlCreateTensorDescriptor` 等共 181 个 `xnnl*` 导出）和 65 个内嵌 kernel，理论上可以重建 FSR4 网络图，但需要解决 QNN wpack 算子（Conv2D/ReLU/Add/Concat/Slice/DepthToSpace/Convert/Pad）到 XNNL 算子/描述的映射、量化 layout 以及权重文件来源问题；当前没有 XNNL 编译器（xnnc 等）证据。

---

## 1. 哈希与关键证据路径

| 文件 | 大小(字节) | sha256 |
|---|---:|---|
| `artifacts/mac/npu/libxnnl.so` | 8,716,144 (0x84ff70) | `b21583ecefe1cf22f32676b837e4b0ef88b03a9a545a72b0a96954c53af50c09` |
| `artifacts/mac/npu-patch/libxnnl.so` | 8,782,017 (0x8600c1) | `8072e925b073d56634cb45566b2981396674f9b91a9185e244d9ccee7c7876db` |
| `artifacts/mac/npu/libxnumd.so` | 1,008,128 (0xf6200) | `135a5fe63468caf73ae2e68f8c185b8db5640635465033dc9815369d116d4c86` |
| `artifacts/mac/npu-patch/libxnumd.so` | 1,142,825 (0x117029) | `fc7c47effb90afa59c93f38125fa9a5a59605cdff5b2f74895fe13664bcbcd10` |
| `artifacts/mac/npu/libxnpu.so` | 14,672 | `fae41e7ea69c014e3e36bc3e89b5d0b8743f23fdbfe1bb663bcdbd7357b22741` |
| `artifacts/mac/npu/api_test_arm64` | 8,256 | `196a2bfc01033fe0883654b2b226a1d8c3857fbbf6bea26885ee7f72fdb5f09a` |
| `artifacts/mac/npu/xnpu_api.c`（= 项目 `npu/xnpu_api.c`） | 13,535 | `bb63d7dc883fd8c7159532a607cdb9c975a117549ad432f1febb40f74a5a002d` |
| `artifacts/mac/npu/xnpu_api.h` | 2,425 | `b359a48268e94200e270cd7384de8619ebb61cc77fa69ed27a9b2331c7555c60` |
| `artifacts/mac/npu/api_test.c` | 1,412 | `c16e646472b80d45e4d4d2e56cd76a10c8d9eac2437ae74fe3168b8ee59555eb` |
| 仓库版 `mac-repo/xnpu_api.c`（droiddeck） | 13,697 | `8ca17ce26d079f67442b0ee77eda2aea77a253a52bbb6c80b4050abcacfc075f`（仅日志宏不同） |
| `mac-repo/xnpu_bridge.c` | 9,708 | `3e92a5d570781bc27ec7e15aff052987c48971236f3efd14c95fa93b5fc44e9b` |
| `mac-repo/xnpu_bridge.h` | 534 | `a54709ce7e8ca177f066df37f629875c76e1647d4ae9f6dfc1c31f9b8622065a` |
| `mac-repo/xnpu_helper.c` | 4,551 | `9b98f1b9a54797d70472b58002ac62fbf14e89e3da09c091918071c2e6ead148` |

产物目录 `artifacts/mac-analysis/`：
- `kernels/`：65 个 `elfNN_<名字>.elf`（`elf00_nokernel.elf` … `elf64_DPPKernelHalf8Ch.elf`）+ `xnumd_elf_rel.elf`；`kernels_summary.json`（每个 ELF 的偏移/大小/section/符号），`kernels_list.md`（完整 65 内核表）。
- `mac-repo/`：Mac 仓库源文件拷贝（`xnpu_api.c/h`、`xnpu_bridge.c/h`、`xnpu_helper.c`、`droiddeck-waylandcomp-CMakeLists.txt`、`wl_cmake.diff`、`docs/` 4 篇文档、`fsr4/` 的 README、pack 脚本、`fsr4_qnn.c/h`、`fsr4_pipeline.h`、`fsr411_full_gpu.c`、`fsr412_lite.c`、`fsr4_layer.c`、`fsr4_pipeline.c`、`fsr4-extra.tar`、`libxnnl_exports.txt`、`libxnumd_exports.txt`）。
- `sessions/mac-old-session.v4.jsonl.zstd`：旧 DSH 会话原件（436B，已复制）。

Mac 原项目 `xiaomipad项目/npu/` 只有：`xnpu_api.c/h`、`api_test.c`、`api_test_arm64`、`libxnnl.so`、`libxnumd.so`、`libxnpu.so`，没有脚本/说明/权重。
Mac 工程仓库：`/Volumes/Data/Code/xiaomipad-build/droiddeck`（DroidDeck 0.8.0085 fork，baseline commit `1de1397`）；`xiaomipad项目` 下另有 `DroidDeck-0.8.0085-local-macos.apk`（199,597,239B）、`DroidDeck-0.8.0085-npu2x.apk`（202,698,129B）、`droiddeck-main.tar.gz`（297,549,316B）。

---

## 2. `npu-patch/` 补丁机制（任务1）

**结论：补丁器只重写了动态链接元数据（`.dynsym`/`.dynstr`/动态段/程序头/节头），把 `DT_NEEDED` 从 `libc++.so` 换成 `libc++_shared.so`；没有注入代码、符号或算子。**

### 2.1 libxnnl.so

| 项 | 原始 | 补丁后 |
|---|---|---|
| 文件大小 | 0x84ff70 (8,716,144) | 0x8600c1 (8,782,017)，尾部多 1 个 0 字节 |
| 程序头数 | 11 | 14（NOTE 段拆分/重排，新增 RW LOAD） |
| 节数 | 30 | 30（顺序改变） |
| `.dynsym` 项数 | 815 | 815（名称/值/大小完全一致） |
| `.dynstr` 大小 | 0xb3f7（位于 0x6c04..0x11ffa） | 0xb408（末尾追加 17 字节 `libc++_shared.so\0`） |
| `DT_NEEDED` | `libc++.so`（dynstr 偏移 0xb3e2） | `libc++_shared.so`（dynstr 偏移 0xb3f7） |

- 新 LOAD 段：文件偏移 **0x850000**，虚拟地址 **0x860000**，filesz **0x100c0**，align 0x10000，权限 RW。原文件 `.note.android.ident`、`.note.android.pad_segment`、`.note.gnu.build-id`、`.dynsym`、`.dynstr` 五个节被搬到该段（节索引 25–29），原位置（旧 `.dynsym` 0x2f8 起、旧 `.dynstr` 0x6c04 起）全部填 **0x5a（'Z'）**。
- `dynsym` 中 699 项的 `st_shndx` 因节搬移而重编号（原节号→新节号），其余字段不变；没有新增 `dynsym` 符号。
- 动态段 `DT_NEEDED` 项（文件偏移约 **0x845ac8**）值 `0xb3e2` → `0xb3f7`。
- `.note.gnu.build-id` 原样拷贝，因此 BuildID 保持 **`5ea0494c6c7e3ea34fca3c480e861a29`** 不变。
- 未改动任何代码/只读数据段；没有新增 `gridSample`/`frameInterpolation`/`fsr`/`upscale` 类符号。

### 2.2 libxnumd.so

| 项 | 原始 | 补丁后 |
|---|---|---|
| 文件大小 | 0xf6200 (1,008,128) | 0x117029 (1,142,825) |
| 节数 | 30 | 30（顺序改变） |
| `.dynsym` 项数 | 1350 | 1350（1200 项 `st_shndx` 重编号） |
| `.dynstr` | 0xabf8..0x19d2e（大小 0xf137） | 追加 17 字节，大小 0xf148 |
| `DT_NEEDED` | `libc++.so`（偏移 0xf110） | `libc++_shared.so`（偏移 0xf137，动态段文件偏移约 0xf0de0） |

- 新 LOAD 段：文件偏移 **0x100000**、虚拟地址 **0x100000**、filesz **0x17028**、align 0x10000、RW；同样搬移 `.note.*`、`.dynsym`、`.dynstr`（节索引 25–29），旧区（dynsym 0x2f8 起、dynstr 0xabf8 起）填 0x5a。
- BuildID 不变：**`188f1c13ca181d739ebfce5d9c85b9da`**。
- 同时保留了 `.note.android.pad_segment`（说明这些库被打包/处理过，带有 pad segment note）。
- 注意：libxnumd.so 文件内还含有一个内嵌 `ET_REL` ELF（见 3.3），补丁未动它。

### 2.3 补丁用途推断

原库 NEEDED `libc++.so`（Android 系统通常没有这个 SONAME，NDK 默认提供 `libc++_shared.so` 或静态链接），DroidDeck 的 jniLibs 里带有配套的 `libxnnl.so/libxnumd.so`（以及 `libxnpu_helper.so`）。补丁应为让这些设备库能在 app 的 NDK 运行环境中解析 C++ 运行时。**证据支持“只改依赖名”**；若需验证，可检查 APK 内 `lib/arm64-v8a/libc++_shared.so` 是否存在（本次未展开 APK）。

---

## 3. `libxnnl.so` 内嵌 NPU 内核提取（任务4）

### 3.1 方法

- **尝试在 Mac 上 dlopen**：用 `clang` 编译 `/tmp/dl_test.c` 调 `dlopen("/tmp/libxnnl_test.so", RTLD_NOW|RTLD_GLOBAL)`，结果 `h=0x0 err=dlopen(...): tried: '/tmp/libxnnl_test.so' (slice is not valid mach-o file)` —— macOS 动态加载器不识别 ELF，属预期失败。
- **改用静态扫描**：在 `libxnnl.so` 中搜索 `\x7fELF` 魔数，共 66 处：第 0 处是库自身 ELF 头，其余 **65 个**为内嵌内核 ELF（`e_type=2 ET_EXEC`，`e_machine=288` 自定义 XRing/xmnpu，`e_version=1`），偏移范围 0x46913–0x4f36c3，合计约 4.9MB。解析每个 ELF 的 header/section/symbol 表，按“ELF 头到最后一个节结束”切出并保存为 `artifacts/mac-analysis/kernels/elfNN_<主内核名>.elf`；索引与 `xnpu_api.c` 的 `elf_index` 一致（**0-based，等于魔数出现序号-1**，因此 `xnpu_api.c` 注释“22 DemoAdd、33 gridSample、29 frameInterp”与我们在 0-based 索引 22/29/33 找到的一致）。
- **ELF 结构**：每个内核 ELF 含
  - `.text`（公共代码，stub/公共函数），
  - `.k_text.<KernelName>`（每内核可执行代码段，一个 ELF 可含多个 kernel），
  - `.bss`（每内核/每模块共享本地内存预留，大小 0x20000 或更大，最大 LSTM 约 0x220000），
  - `.k_abi.<KernelName>`（固定 12 字节）、`.k_info.<KernelName>`（固定 12 字节）、`.k_arg.<KernelName>`（**大小 = 2 字节 × 参数个数**，对应 `xnpu_api.c` 的 `sizes[]` 参数序列；例如 DemoAdd 6 参数=12B，frameInterp 31 参数=62B，gridSampleFloat 24 参数=48B），
  - 符号含 `<module>.mida`（如 `gridsample.mida`、`frameinterpolationKernel.mida`、`demo_add_kernel.mida`）、`llvm.xmnpu.kernel.<Name>.dsmem`（动态共享内存 symbol）和内核函数名。
- `libxnnl.so` 源码路径字符串来自 `vendor/xring/ai/xnnl/bellv100/src/kernels/...` 和 `src/layers/{frameinterpolation,gridsample,aisync_3dlut}.cpp`，表明该库是 XRing（玄戒）XNNL、内部代号/架构 **bellv100**，LLVM 后端目标名 **xmnpu**。

### 3.2 关键内核（完整 65 个见本节末表及 `artifacts/mac-analysis/kernels_list.md`）

| idx | 文件偏移 | ELF大小 | 主要 section（偏移/大小） | .k_abi 16进制 | .k_info 16进制 | .k_arg | 内核/符号 |
|---:|---|---:|---|---|---|---|---|
| 0 | 0x46913 | 0x328 | `.text`（无内核段） | — | — | — | `all_headers.mida`（无内核名，疑似占位/头模块） |
| 12 | 0x7c10b | 0x2a70 | `.k_text.Aisync3DLutU8Kernel` 0x180/0x1000；`.k_text.Aisync3DLutU16Kernel` 0x1180/0x1200；`.bss` 0x9000/0x40000 | U8 `24120001102e000018000000`；U16 `6c200001106e000018000000` | U8 `000000000000000007000000`；U16 `008008000000000007040000` | U8 24B：`0013 0013 0013 0013 0012×8`；U16 同 | `Aisync3DLutU8Kernel`、`Aisync3DLutU16Kernel`（`aisync_3dlut.mida`） |
| 22 | 0xa8433 | 0xa28 | `.k_text.DemoAddKernel` 0x180/0x380；`.bss` 0x600/0x20000 | `200300013026000018000000` | `000000000000000007000000` | 12B：`0003 0203 0403 0602 0702 0802` | `DemoAddKernel`（`demo_add_kernel.mida`） |
| 29 | 0xe88e3 | 0x24c8 | `.text` 0x180/0x700；`.k_text.frameInterpolationFloat` 0x880/0x1780；`.bss` 0x2000/0x20000 | `6c2000011066000018000000` | `008000000000000007040000` | 62B：`0013 0013 0013 0013 0013 0012×9 0012×...`（31 项） | `frameInterpolationFloat`（`frameinterpolationKernel.mida`，另引用 `__fdiv_rn`） |
| 33 | 0x14045b | 0xcf40 | 5 个 `.k_text`：`gridSampleFloat` 0x9700/0x280、`gridSampleHalf` 0x9980/0x280、`gridSampleTmaAlignLinearZerosFloat` 0x9c00/0xf00、`gridSampleTmaGridOutputFloat` 0xab00/0x980、`gridSampleTmaGridOutputFloat_Cx` 0xb480/0xa80；`.bss` 0xc000/0x60000 | `gridSampleFloat/Half`：`801b00001066000018000000`；`TmaAlign...`：`281400011026000018000000`；`TmaGridOutput*`：`1c0f00011026000018000000`/`1c0e00011026000018000000` | Float/Half：`00002f000100000004040000`；TMA 三变体：`000000000000000007000000` | Float/Half 48B=24 参数；TMA 变体 52B=26 参数（`...0012`） | `gridSampleFloat`、`gridSampleHalf`、`gridSampleTmaAlignLinearZerosFloat`、`gridSampleTmaGridOutputFloat`、`gridSampleTmaGridOutputFloat_Cx`（`gridsample.mida`）；含 C++ 模板符号 `GridSampler2DKernel<float/IDF16_>`、`computeCoordinates`、`withinBounds2diiii` |
| — | — | — | 见 `kernels_list.md` | — | — | — | 其余 60 个见下表 |

- 索引 1 是 `CRRUint8/CRRUint8Folded`（`cropresizerotate.mida`）；其余包括 `MaxRoiPool`、`pad`、`quant`、`RoiAlign`、`rotate`、`copy/scatternd`、`TopK`、`unpool`、`AENorm`、`Affine`、`AtmCompress/Smooth`、`AttnMaskRepeat`、`llmBmm`、`concat`、`convSplitHW`、`correlation`、`crop`、`DecodeGRQ/RQ/RQM`、`DequantAdd/Quant`、`DPPKernelHalf`、`dwConv*`、`Fft`、`FA_OAdd/FA_OFinal`、`gather`、`gemmSplitMN*`、`OneDispatchGemm*`、`GroupNorm*`、`LayerNorm*`、`LSTM`、`Matmul*`、`MatmulRopeQuant*`、`OnlineSoftmaxQuant*`、`QKRMSNorm`、`Quant_*`、`RMSNorm*`、`RollSwin`、`Rope*`、`rotate90`、`Softmax*`、`swizzleToLinearLut*`、`Transpose*`、`unary*`、`YUV420ToRGB*`、`pool2D*`。
- **精度信息**可从内核名读出：`Float`/`Half`/`Int8`/`Uint8`/`Int16`/`F16`/`S8`/`S16`/`U16` 变体，同一 ELF 内多个精度共用 `.bss` 与 `.mida` 模块。输入输出/tile 由 host 侧 `xnnl*Descriptor`（如 `xnnlCreateGridSampleDescriptor`、`xnnlSetGridSampleDescriptor`）与 `.k_arg` 参数布局决定，**内核 ELF 内部不含可读的输入输出/tile 描述文本**；只有 `gridSampleFloat` / `frameInterpolationFloat` 的参数表通过 `xnpu_api.c` 已知（见下节）。
- **没有 FSR 相关内核**：在 `libxnnl.so` 与 `libxnumd.so` 的字符串与内核名中检索 `fsr`、`upscale`、`super`、`superresolution` 均无命中；仅有 `gridSample`、`frameInterpolation`、`Aisync3DLut`、`YUV2RGB`、`CRR`（crop/resize/rotate）等通用算子。`xnpu_api.c` 的 “2x upscale” 实际就是调用 `gridSampleFloat` 做双线性网格采样，并非超分网络。
- **libxnumd.so 内嵌内核**：在文件偏移 **0xf4008** 处有一个 `ET_REL` ELF（`e_machine=288`，0x239 字节，9 个节，`.k_text.copyData` 0x100、`.k_abi/.k_info/.k_arg.copyData`（12/12/6 字节）、符号 `copy.mida` / `copyData`），已保存为 `kernels/xnumd_elf_rel.elf`。它是 mida 驱动侧的 `copyData` 辅助核，不是 FSR 核。

### 3.3 libxnnl 内核完整表（`kernels_list.md`，表中 `idx` 为 0-based，`文件偏移` 相对 libxnnl.so 起点）

| idx | 文件偏移 | ELF大小 | .k_text合计 | .bss | .mida名 | 内核/算子符号 |
|---|---|---|---|---|---|---|
| 0 | 0x46913 | 0x328 | 0x0 | 0x0 | all_headers.mida |  |
| 1 | 0x46c3b | 0x2c30 | 0x1d80 | 0x40000 | cropresizerotate.mida | CRRUint8, CRRUint8Folded |
| 2 | 0x4986b | 0x2388 | 0x1580 | 0x0 | maxroipool.mida | MaxRoiPoolFloat, MaxRoiPoolHalf |
| 3 | 0x4bbf3 | 0x10a8 | 0xa00 | 0x0 | pad.mida | padFloat, padHalf |
| 4 | 0x4cc9b | 0xee00 | 0x9b00 | 0x0 | quant.mida | quantPerChannel__half__halfint16_t, quantPerChannel__half__halfint8_t, quantPerChannel__half__halfuint16_t, quantPerChannel__ha... |
| 5 | 0x5ba9b | 0x2d80 | 0x1f80 | 0x0 | roialign.mida | RoiAlignFloat, RoiAlignHalf |
| 6 | 0x5e81b | 0x2c60 | 0x1c00 | 0x0 | rotate.mida | rotateFloat, rotateHalf, rotateInt16, rotateInt32, rotateInt8, rotateUint16, rotateUint32, rotateUint8 |
| 7 | 0x6147b | 0x2b00 | 0x1900 | 0x0 | scatter_nd.mida | copyKernel, scatterndF16, scatterndF32, scatterndS16, scatterndS32, scatterndS8, scatterndU16, scatterndU32, scatterndU8 |
| 8 | 0x63f7b | 0x10c38 | 0xe900 | 0x0 | topk.mida | TopKBubbleSortLargestFloat, TopKBubbleSortLargestHalf, TopKBubbleSortLargestInt16, TopKBubbleSortLargestInt32, TopKBubbleSortLa... |
| 9 | 0x74bb3 | 0x10e8 | 0xa00 | 0x0 | unpool.mida | maxUnpoolFloat, maxUnpoolHalf |
| 10 | 0x75c9b | 0x1220 | 0xc80 | 0x20000 | aenorm.mida | AENormKernel1 |
| 11 | 0x76ebb | 0x5250 | 0x4600 | 0x1800 | affine.mida | AffineKernel |
| 12 | 0x7c10b | 0x2a70 | 0x2200 | 0x40000 | aisync_3dlut.mida | Aisync3DLutU16Kernel, Aisync3DLutU8Kernel |
| 13 | 0x7eb7b | 0x1a68 | 0x1100 | 0x40000 | atm_compress.mida | AtmCompressGeneralKernel, AtmCompressKernel |
| 14 | 0x805e3 | 0x1438 | 0xd80 | 0x20000 | atm_smooth.mida | AtmSmoothKernel |
| 15 | 0x81a1b | 0xcc0 | 0x400 | 0x40000 | attn_mask_repeat.mida | AttnMaskRepeatKernel_LongSeq, AttnMaskRepeatKernel_ShortSeq |
| 16 | 0x826db | 0x12130 | 0x10280 | 0x2c0000 | bmmMN.mida | llmBmmSplitMNKernel_DSMEM128, llmBmmSplitMNKernel_DSMEM256, llmBmmSplitMNKernel_DSMEM512, llmBmmSplitMNKernel_ViTQkv_DSMEM128, ... |
| 17 | 0x9480b | 0x6088 | 0x5000 | 0xa0000 | concat.mida | concatFloat_TMA_block_0, concatFloat_TMA_block_1, concatFloat_TMA_block_2, concatFloat_TMA_thread, concatFloat_TMA_warp, concat... |
| 18 | 0x9a893 | 0x1430 | 0xd00 | 0x20000 | conv.mida | convSplitHW |
| 19 | 0x9bcc3 | 0x1ca0 | 0xf00 | 0x40000 | correlation.mida | correlationFp16Kernel, correlationFp32Kernel |
| 20 | 0x9d963 | 0x7b18 | 0x2d80 | 0x1c0000 | crop.mida | cropKernelFloat, cropKernelFloatFolded, cropKernelHalf, cropKernelHalfFolded, cropKernelInt16, cropKernelInt16Folded, cropKerne... |
| 21 | 0xa547b | 0x2fb8 | 0x2500 | 0x60000 | decodeRQM.mida | DecodeGRQ, DecodeRQ, DecodeRQM |
| 22 | 0xa8433 | 0xa28 | 0x380 | 0x20000 | demo_add_kernel.mida | DemoAddKernel |
| 23 | 0xa8e5b | 0xe890 | 0xd280 | 0x120000 | dequant_add.mida | DequantAdd, DequantAdd_SC_1152x320, DequantAdd_SC_432x1280, DequantAdd_SC_576x640, DequantAdd_SC_576x768, DequantQuant_f16_s16,... |
| 24 | 0xb76eb | 0x1448 | 0xe80 | 0x20000 | dpp.mida | DPPKernelHalf |
| 25 | 0xb8b33 | 0x2890 | 0x1c80 | 0x60000 | dwconv.mida | dwConvGeneral, dwConvOptiK1x1C128, dwConvOptiK1x1C256, dwConvOptiK1x1Stride2 |
| 26 | 0xbb3c3 | 0x27c80 | 0x26000 | 0x1a0000 | fft.mida | FftF32_Col, FftF32_Row, FftU16_Col, FftU16_Row, FftU8_Col, FftU8_Row, IfftF32_Col, IfftF32_Col_OutputImage, IfftF32_Row, IfftU1... |
| 27 | 0xe3043 | 0x23f0 | 0x1a80 | 0x60000 | flashattn_oadd.mida | FA_OAddFP16, FA_OAddFP16Bulk, FA_OAddFP32 |
| 28 | 0xe5433 | 0x34b0 | 0x2680 | 0xa0000 | flashattn_ofinal.mida | FA_OFinalFP16, FA_OFinalFP16_WithOffset, FA_OFinalFP16_WithOffsetBulk, FA_OFinalFP16_WithOffsetS, FA_OFinalFP32 |
| 29 | 0xe88e3 | 0x24c8 | 0x1780 | 0x20000 | frameinterpolationKernel.mida | frameInterpolationFloat |
| 30 | 0xeadab | 0x5d18 | 0x3c00 | 0x100000 | gather.mida | gatherFloat, gatherFloatTmaSt, gatherHalf, gatherHalfTmaSt, gatherInt16, gatherInt16TmaSt, gatherInt32, gatherInt32TmaSt, gathe... |
| 31 | 0xf0ac3 | 0x44a78 | 0x3a300 | 0x7c0000 | gemmMN.mida | gemmSplitMNEpilogueFusedKernel, gemmSplitMNEpilogueFusedWithEwGwKernel, gemmSplitMNEpilogueFusedWithEwGwTransBKernel, gemmSplit... |
| 32 | 0x13553b | 0xaf20 | 0x7e00 | 0x200000 | gemm_splitK.mida | OneDispatchGemmOpHighPrecisionCompressGwKernel, OneDispatchGemmOpHighPrecisionCompressGwPartSumKernel, OneDispatchGemmOpHighPre... |
| 33 | 0x14045b | 0xcf40 | 0x2800 | 0x60000 | gridsample.mida | gridSampleFloat, gridSampleHalf, gridSampleTmaAlignLinearZerosFloat, gridSampleTmaGridOutputFloat, gridSampleTmaGridOutputFloat_Cx |
| 34 | 0x14d39b | 0x1f8a8 | 0x18780 | 0x500000 | group_norm.mida | GroupNormMeanFloat, GroupNormMeanHalf, GroupNormMeanInt16, GroupNormMeanInt8, GroupNormMeanUint16, GroupNormMeanUint8, GroupNor... |
| 35 | 0x16cc43 | 0x1f070 | 0x19700 | 0x646300 | group_norm_v2.mida | GroupNormV2_Float_Pass1_TMA, GroupNormV2_Float_Pass1_TMA_CpgFlex, GroupNormV2_Float_Pass2_TMA, GroupNormV2_Float_Pass2_TMA_CpgF... |
| 36 | 0x18bcb3 | 0x9c98 | 0x7f00 | 0x80400 | layernorm.mida | LayerNormFloat_BlockReduce, LayerNormFloat_BlockReduce_L2B, LayerNormFloat_ThreadReduce, LayerNormFloat_ThreadReduce_L2B, Layer... |
| 37 | 0x19594b | 0x5f320 | 0x57600 | 0x342000 | layernorm_quant.mida | LayerNormQ_In__half_Scale__half_Outint16_t_Gen, LayerNormQ_In__half_Scale__half_Outint16_t_Gen_SC, LayerNormQ_In__half_Scale__h... |
| 38 | 0x1f4c6b | 0x2213c8 | 0x215380 | 0x1000000 | lstm.mida | LSTM_Float_Layout0_Batch1, LSTM_Float_Layout0_Batch1_SeqBegin, LSTM_Float_Layout0_Batch1_SeqBeginEnd, LSTM_Float_Layout0_Batch1... |
| 39 | 0x416033 | 0x5b50 | 0x4f00 | 0x60000 | matmul.mida | MatmulOpKernelSpecializedN, MatmulOpPerChnSplitKernel, MatmulOpPerChnSplitKernelL1B |
| 40 | 0x41bb83 | 0x10c38 | 0xe880 | 0x140000 | matmul_rope_quant.mida | MatmulRopeQuant_F16_S16_General, MatmulRopeQuant_F16_S16_XM6B, MatmulRopeQuant_F16_S8_General, MatmulRopeQuant_F16_S8_XM6B, Mat... |
| 41 | 0x42c7bb | 0xae80 | 0x9480 | 0x140000 | online_softmax.mida | OnlineSoftmaxQuant, OnlineSoftmaxQuantBulk, OnlineSoftmaxQuantBulkS, OnlineSoftmaxQuantFirstBlk, OnlineSoftmaxQuantFirstBlkBulk... |
| 42 | 0x43763b | 0x2c98 | 0x1d80 | 0x40000 | qk_rmsnorm.mida | QKRMSNormFloat, QKRMSNormHalf_HighPrecision |
| 43 | 0x43a2d3 | 0x88d0 | 0x5800 | 0x200000 | quant_kernel.mida | Quant_In__half_Scale__half_Outint16_t_Gen, Quant_In__half_Scale__half_Outint8_t_Gen, Quant_In__half_Scale__half_Outuint16_t_Gen... |
| 44 | 0x442ba3 | 0xc8f8 | 0x9600 | 0x120170 | rmsnormalization.mida | RMSNormalizationFloat_BlockReduce_TMA, RMSNormalizationFloat_BlockReduce_TMA_L2B, RMSNormalizationFloat_BlockReduce_VLS, RMSNor... |
| 45 | 0x44f49b | 0x179a0 | 0x14100 | 0x440000 | rmsnormalization_quant.mida | RMSNormQ_In__half_Scale__half_Outint16_t_Gen, RMSNormQ_In__half_Scale__half_Outint16_t_XM6B, RMSNormQ_In__half_Scale__half_Outi... |
| 46 | 0x466e3b | 0x1840 | 0x1200 | 0x20000 | roll_swin.mida | RollSwinKernel |
| 47 | 0x46867b | 0x2560 | 0x1a00 | 0x40000 | rope.mida | RopeFloat, RopeFloatGeneral, RopeHalf, RopeHalfGeneral |
| 48 | 0x46abdb | 0x38d0 | 0x2c00 | 0x40000 | rope_transpose_quant.mida | OnlyTransposeKernel, RopeTransposeQuant |
| 49 | 0x46e4ab | 0x12d8 | 0xb00 | 0x20000 | rope_transpose_quant_mimo.mida | RopePartialTransposePerHeadQuant |
| 50 | 0x46f783 | 0xf0a8 | 0xca00 | 0x200000 | rotate90.mida | rotate90KernelFloat, rotate90KernelFloatFolded, rotate90KernelHalf, rotate90KernelHalfFolded, rotate90KernelInt16, rotate90Kern... |
| 51 | 0x47e82b | 0xb370 | 0x9580 | 0x100000 | softmax.mida | SoftmaxFP16, SoftmaxFP16Hp, SoftmaxFP16HpBulk1024align, SoftmaxFP32, SoftmaxFP32Bulk1024align, SoftmaxOtherAxisFP16, SoftmaxOth... |
| 52 | 0x489b9b | 0x1b410 | 0x17480 | 0x2a8800 | softmax_quant.mida | SoftmaxFP16HpQuantI16, SoftmaxFP16HpQuantI16Align1024RR, SoftmaxFP16HpQuantI16Align2048RR, SoftmaxFP16HpQuantI16Align256, Softm... |
| 53 | 0x4a4fab | 0xe90 | 0x600 | 0x20000 | swizzletolinear.mida | swizzleToLinearLut16BitKernel, swizzleToLinearLut8BitKernel |
| 54 | 0x4a5e3b | 0x4300 | 0x2f00 | 0xe0000 | transpose.mida | Transpose1Byte, Transpose2Bytes, Transpose4Bytes, TransposeSC_1728x8x80_1Byte, TransposeSC_1728x8x80_2Bytes, TransposeSC_432x8x... |
| 55 | 0x4aa13b | 0xb080 | 0x9900 | 0xc0000 | transpose_quant_add.mida | TransposeQuantAddKernelFloat, TransposeQuantAddKernelHalf, TransposeQuantAddKernelInt16, TransposeQuantAddKernelInt8, Transpose... |
| 56 | 0x4b51bb | 0x1aa00 | 0x13500 | 0x720000 | unary.mida | unaryABSFloat, unaryABSHalf, unaryATANFloat, unaryATANHalf, unaryATANHalfHighPrecision, unaryCOSFloat, unaryCOSHalf, unaryCOSHa... |
| 57 | 0x4cfbbb | 0xfd78 | 0xd500 | 0x200000 | yuv_to_rgb.mida | YUV420ToRGB2DBlockU16NV12, YUV420ToRGB2DBlockU16NV12FoldC, YUV420ToRGB2DBlockU16NV21, YUV420ToRGB2DBlockU16NV21FoldC, YUV420ToR... |
| 58 | 0x4df933 | 0x1780 | 0xd80 | 0x40000 | pooling_specialcase_c16_k2.mida | pool2D_specialcase_c16_k2x2_float_averagepool, pool2D_specialcase_c16_k2x2_float_maxpool |
| 59 | 0x4e10b3 | 0x5490 | 0x4500 | 0x80000 | pooling_specialcase_c32x_k1632.mida | pool2D_specialcase_c32x_k16_float_averagepool, pool2D_specialcase_c32x_k16_float_maxpool, pool2D_specialcase_c32x_k32_float_ave... |
| 60 | 0x4e6543 | 0x6828 | 0x4d00 | 0x100000 | pooling_specialcase_c32x_k248.mida | pool2D_specialcase_c32x_k2x2_oupWarp1x1_float_averagepool, pool2D_specialcase_c32x_k2x2_oupWarp1x1_float_maxpool, pool2D_specia... |
| 61 | 0x4ecd6b | 0x17a0 | 0xd00 | 0x40000 | pooling_specialcase_c32x_k3_s2.mida | pool2D_specialcase_c32x_k3_s2_float_averagepool, pool2D_specialcase_c32x_k3_s2_float_maxpool |
| 62 | 0x4ee50b | 0x2850 | 0x1900 | 0x80000 | pooling_specialcase_clt16_k2.mida | pool2D_specialcase_c3_k2_float_averagepool, pool2D_specialcase_c3_k2_float_maxpool, pool2D_specialcase_c6_k2_float_averagepool,... |
| 63 | 0x4f0d5b | 0x2968 | 0x2080 | 0x40000 | pooling_zkernel_default.mida | pool2D_kernel_default_float_averagepool, pool2D_kernel_default_float_maxpool |
| 64 | 0x4f36c3 | 0x1660 | 0x1080 | 0x20000 | dpp_8ch.mida | DPPKernelHalf8Ch |

（每行 `.bss`/`.k_text合计` 为各 section 大小之和；完整 section/符号明细见 `artifacts/mac-analysis/kernels_summary.json`。索引 1 `CRR` 含 `CRRUint8,CRRUint8Folded`；索引 17 `concatFloat_TMA_*`；索引 57 `YUV420ToRGB*` 含 16 个变体。）

---

## 4. 现有 NPU 应用工作方式（任务2）

### 4.1 三个层次

1. **`libxnumd.so`（mida 驱动 API，193 个 `mida*` 导出）**：设备/内存/模块/图/流/事件管理。关键函数：`midaDeviceGet`、`midaModuleLoadData`、`midaModuleGetFunction`、`midaMemoryAlloc`、`midaMemoryGetDeviceVa`、`midaMemoryGetPtr`、`midaMemoryCacheStart/End`、`midaGraphCreate/AddKernelNode/Instantiate/Destroy`、`midaStreamCreate/LaunchGraphAsync/Synchronize`、`midaDeviceSynchronize`。完整导出见 `mac-repo/libxnumd_exports.txt`。
2. **`libxnnl.so`（XNNL 算子库，181 个 `xnnl*` 导出）**：`xnnlGetDiscreteElfCount/Name/Data/Size` 提供 65 个内嵌 ELF；大量图/描述符 API（`xnnlCreate`、`xnnlCreateTensorDescriptor`、`xnnlCreateConvDescriptor`/`SetConvDescriptor`、`xnnlConvCreateGraph`、`xnnlConcatCreateGraph`、`xnnlPadCreateGraph`、`xnnlMathCreateGraph`、`xnnlActivationCreateGraph`、`xnnlQuantizeCreateGraph`、`xnnlFrameInterpolationCreateGraph`、`xnnlGridSampleCreateGraph` 等）。完整导出见 `mac-repo/libxnnl_exports.txt`。
3. **`xnpu_api.c`（自研封装，289 行）**：只用了上面两个库，实现初始化、按 ELF 索引加载内核、内存分配、图启动、2x gridSample 上采样、frameInterpolation 插帧。`libxnpu.so`（14,672B）就是这份代码的编译产物（导出 `xnpu_alloc`/`xnpu_cache_end`/`xnpu_cache_start` 等，依赖仅 `libdl.so/libc.so`，字符串含 `[xnpu] ... rc=%d` 日志），不是设备原库。

### 4.2 初始化与内核加载

- `xnpu_init()`：目录取 `XNPU_LIBDIR`，默认 `/data/local/tmp/npu`；`dlopen("<dir>/libxnnl.so", RTLD_NOW|RTLD_GLOBAL)` 和 `dlopen("<dir>/libxnumd.so", ...)`；缺任何符号打印 `missing symbols`；`midaDeviceGet(&dev, 0, cfg[512])`。
- `xnpu_function(c, elf_index, name)`：`xnnlGetDiscreteElfData(elf_index,&data)` + `xnnlGetDiscreteElfSize(elf_index,&size)` → `midaModuleLoadData(&mod, dev, data, size)`（按 elf_index 缓存 module）→ `midaModuleGetFunction(&fn, mod, name)`。索引上限 65。
- 内存：`xnpu_alloc` 将大小按 4096 向上取整，`midaMemoryAlloc(&m, dev, size, 5u, 0u, NULL)`（**flags=5**），随后 `midaMemoryGetDeviceVa` 和 `midaMemoryGetPtr` 保存 `va` 与 host 指针。`xnpu_cache_start/end` 在公开 API 中是空操作，内部 `do_cstart/do_cend` 调 `c->cstart/cend`（注释说明缓存同步放在需要的地方）。
- 启动：`xnpu_launch(xnpu_node_params *np)`：`midaGraphCreate(&graph,0,dev)` → `midaGraphAddKernelNode(&node, graph, NULL, 0, np)` → `midaGraphInstantiate(&exec, graph, NULL,0)` → `midaStreamCreate(&stream, {priority=1,type=1,mode=0})` → `midaStreamLaunchGraphAsync(exec, NULL, stream)` → `midaStreamSynchronize` → `midaDeviceSynchronize` → 销毁。
- `xnpu_node_params` 字段（`xnpu_api.h`）：`thdblkDim[3]`、`gridDim[3]`、`dispatchDim[3]`、`sharedMemBytes`、`interleave`、`traversal`、`func`、`params`（`xnpu_param{void* data; uint32_t size; uint32_t type;}` 数组，type=0 普通值/指针，type=1 TMA descriptor）。

### 4.3 `xnpu_upscale2x`（ELF 33 `gridSampleFloat`）

- 输入：`in`（float NCHW，C/H/W），`grid`（host 填充 2H×2W×2 个 float 的归一化坐标，`align_corners=1` 风格：`xn = 2*ox/(Wout-1)-1`，`yn = 2*oy/(Hout-1)-1`），`out`（C×2H×2W）。
- 24 个参数（`v[0..23]`，`sizes[]={4,8,8,8, 4,4,4,4,4, 4,4,4,4, 4,4,4,4, 4,4,4,4, 4,4,4}`）：`ngrid=Hout*Wout`，三个指针 `in.va/grid.va/out.va`，`C,H,W,Hout,Wout`，`C*H*W,H*W,W,1`，`2*Hout*Wout,2*Wout,2,1`，`C*Hout*Wout,Hout*Wout,Wout,1`，`0,0,1`（padding/align 等）。
- 调度：`gridDim=dispatchDim={blocks,1,1}`，`blocks=(C*Wout+511)>>9`；`thdblkDim={512,1,1}`；`sharedMemBytes=0x20000`；`interleave=1, traversal=0`。`build_grid2x` 后 `do_cend` 刷新 cache，启动后 `do_cstart(out)`。
- **它不是神经网络超分**，只是用 gridSample 做 2x 插值；与 FSR4 无关。

### 4.4 `xnpu_frame_interp`（ELF 29 `frameInterpolationFloat`）

- 输入/输出：`img0,img1`（float 图像，H×W×C），`flow`（4 通道光流，Hf×Wf），`mask`（Hf×Wf），`out`（H×W×C）；支持量化参数（`img0_scale/zp`、`img1_scale/zp`、`flow_scale`、`out_scale/zp`，uint8 零点）。
- 3 个 64B TMA descriptor（`xnpu_build_tma(va, fmt, p1, p2, p3, gid, out64)`）：**flow** 用 `fmt=2`（float?）`p1={4*Wf,Hf,1}`、`gid=0`；**mask** 用 `fmt=2`、`p1={Wf,Hf,1}`、`gid=1`；**out** 用 `fmt=1`、`p1={W*C,H,1}`、`p3={C*flowTileW,tileH,1,1}`、`gid=2`。
- TMA 位布局（`xnpu_api.c:59-66`）：`w0=(fmt&7)|(3<<3)|((gid&0xffff)<<5)|(1<<26)`；`p1` 三个 16 位存 at 8/10/12；`p2` 存 at 14/16/18 + 字节 20；40 位 VA（`va & 0xffffffffff`）低 24 位 at 21，高 16 位 at 24；`p3` 存 at 26/28/30 + 32/33 字节 + 34/36/38 重复；其余为 0。
- 31 个参数（3×TMA 64B type=1 + img0.va/img1.va + 13 个 int `I` + 标量 `F/Z` 交替）：`I[0..14]` 包括 `4*flowTileH*flowTileW`、`maskTileH*maskTileW`、`tileH*tileW`、`C,H,W,W,H-1,W-1`、`ceil(W/tileW)`、`tileW`、`tileH`、`C*W`、`Hf`、`Wf`；`F[0..7]` 包括四个 scale、`1/(W-1)`、`1/(H-1)`、`Hf/H`、`Wf/W`。`tileH=H, tileW=W`，`flowTileH=min(Hf,H+2)`，`flowTileW=min(Wf,W+2)`；`thdblkDim={flowTileW, tileH, 1}`；`gridDim=dispatchDim={1,1,1}`；`sharedMemBytes=0x20000`；`interleave=0`。
- `api_test.c`：用 2×2 输入 + 2x grid 检查 `xnpu_upscale2x` 输出 4×4（C=1）；再用 8×8×8 输入、mask 0.5 检查 `xnpu_frame_interp` 输出平均约 105（验证 NV12/量化/插帧链路）。`api_test_arm64` 为预编译 arm64 可执行。**本次在 NAS 未运行（x86_64 无 Android 运行环境），结论来自源码与静态分析。**

### 4.5 DroidDeck 集成（`xnpu_bridge.c` / `xnpu_helper.c`）

- `xnpu_bridge.c`（9.7KB）：`xnp_ready()` 在 `su -c` 下把 `libxnpu_helper.so`（复制为 `HELPER_PATH=/data/local/tmp/npu/xnpu_helper`）、`libxnumd.so`、`libxnnl.so` 复制到 `/data/local/tmp/npu/`（`chmod 755/644`），设 `LD_LIBRARY_PATH` 与 `XNPU_LIBDIR`，再 `exec` helper；helper 不存在时也接受已有的 `HELPER_PATH`（`LOGI` 里区分 `packaged helper` / `existing`）；通过管道与 helper 通信，请求 magic `0x58525550`（"XRPU"）、响应 magic `0x58525052`（"XRPR"），头部含宽高/flags；最大输入 1920×1080，输出 2x；有帧 hash 缓存；首帧日志 `first NPU 2x frame %dx%d -> %dx%d in %lld ms`；失败则回退。
- `xnpu_helper.c`（4.5KB）：root helper 进程，读入 RGBA8 图像，转为 3 通道 float NCHW（host buffer），调用 `xnpu_upscale2x(C=3)`，再转回 RGBA8（alpha=255），通过 `do_cstart/do_cend` 做缓存同步。
- **重要**：现有功能是“NPU 2x 实时上采样 + 插帧”，不是 FSR4；`docs/development/lsfg-hexagon-dsp.md` 讲的是 LSFG 运动估计跑在 Hexagon DSP（不是 XRing NPU）；`docs/development/vela-npu-bridge.md` 是 Vela 的 `fsr4npud` 在 Hexagon HTP v81（SM8850P）上的桥接；`docs/development/framegen-post-upscale.md` 是 GPU 空间上采样（FSR/GSR/NIS）与帧生成组合实验；`docs/fsr-steam-black-screen.md` 是 Thor Adreno 上 FSR1 Vulkan 黑屏修复。它们都不是玄戒 NPU 的 FSR4 实现。

---

## 5. Mac 项目中的 FSR4 资产（任务3 重点）

### 5.1 位置与组成

仓库：`/Volumes/Data/Code/xiaomipad-build/droiddeck`（DroidDeck 0.8.0085 fork）。FSR4 相关在：

- `tools/upscale/layer/`（Vulkan 层 `libVkLayer_droiddeck_upscale.so`，GPL-3.0，来自 `michaelisomer-cyber/Winlator-NeuralScale` upstream `a0ab6b0f...`/`71c140d9...` r5）：
  - `fsr4_layer.c`（138KB）：loader、设备/扩展注入、GPU/DLSS spoof、seam mailbox；
  - `fsr4_pipeline.c`（42KB）：后端选择/回退，FSR4.1.1 Full NPU（外部 pack）路径；
  - `fsr4_qnn.c`（102KB）：QNN/FastRPC/AHardwareBuffer 运行时；`fsr4_builtin.c`（FSR4.0.2 INT8 NPU，r5 后不再派发）；`fsr412_lite.c`（4.1.2 Lite，GPU DP4a 或 NPU）；`fsr411_full_gpu.c`（4.1.1 Full INT8 GPU）；`fsr3_gpu.c`、`sgsr2_gpu.c`；
  - `scripts/pack_fsr4_weights.py`、`pack_fsr412_lite_weights.py`、`pack_fsr411_full_npu.py`、`build_fsr412_lite_tiers.py`；
  - `shaders/*.comp` 与 `shaders/sgsr2_spv.h`；README 见 `mac-repo/fsr4/layer/README.md`。
- `tools/upscale/bridges/`：Windows 侧 `amd_fidelityfx_*.dll`、`nvngx.dll`、`libxess.dll` 桥接与 `fsr4_seam_proto.h` 协议（本次只读 README/源码，未逐一列出 DLL）。
- `tools/lsfg-npu/`：LSFG Hexagon 引擎的构建脚本（`build.sh`、`release.env`，固定 `lsfg-hexagon` 版本，产物 `liblsfg-hexagon.so` 等）；与 FSR4 不同路线。
- 文档：`docs/development/framegen-post-upscale.md`、`fsr-steam-black-screen.md`、`lsfg-hexagon-dsp.md`、`vela-npu-bridge.md`。

### 5.2 “FSR4 专用文件”清单（按 `fsr4_qnn.c` 与 README）

数据目录由 `DROIDDECK_UPSCALE_DIR`（或 `WINLATOR_FSR4_DIR`）指定，目录下要求的文件（**均不在仓库中，需运行时安装**）：

| 相对路径 | 用途 | 是否仓库生成 |
|---|---|---|
| `fsr4_v07_i8.wpack` | FSR 4.0.2 NPU 图（输入/输出 `SFIXED_POINT_8` 等） | `scripts/pack_fsr4_weights.py`（需 fsr4-hexagon + AMD 权重） |
| `fsr412_lite/fsr412_lite_i8.wpack` | FSR 4.1.2 Lite NPU 图（~35KB） | `pack_fsr412_lite_weights.py`（需 Vela lite converted shaders + `fsr412_lite/weights.bin`） |
| `fsr411_full/performance/fsr411_full_zc_{s8,i8}.wpack` | FSR 4.1.1 Full NPU 图（S8 优先，U8 回退） | 上游提供（`pack_fsr411_full_npu.py`） |
| `fsr412_lite/fsr412_lite_zc_{s8,i8}.wpack` | FSR 4.1.2 Lite NPU 图（zero-copy，S8/U8） | 上游提供（`build_fsr412_lite_tiers.py`） |
| `fsr412_lite/0000.spv`…`0010.spv`、`0013.spv`、`weights.bin` | FSR 4.1.2 Lite GPU 路径（AMD 预编译 SPIR-V + 27,392B 权重） | 否（AMD FidelityFX SDK） |
| `fsr411_full/{quality,performance}/pass-00..27.spv`、`initializers.bin` | FSR 4.1.1 Full GPU 路径（AMD 预编译 SPIR-V + 初始化权重） | 否（AMD FidelityFX SDK） |
| `fsr3_prepare/accumulate/rcas.spv` | FSR 3.1 GPU | 源码在 `shaders/` |
| `1080/{performance,ultraperf}/pass-00.spv`、`pass-01-npu.spv`、`pass-28.spv`、`initializers.bin`、`v81/nf4_k1h.bin`、`v81/nf4up_k1h.bin` | 可选外部 FSR 4.1.1 Full NPU pack（仅 v81） | 否 |
| `adsp/libQnnHtpV79Skel.so`、`adsp/libQnnHtpV81Skel.so` | Hexagon DSP skeleton（FastRPC 加载） | 否（Qualcomm QNN） |
| `jni/arm64-v8a/libQnnSystem.so`、`libQnnHtp.so`、`libQnnHtpV79Stub.so`、`libQnnHtpV81Stub.so`、`libQnnHtpPrepare.so` | QNN host 库（在设备上编译 `.wpack` 为 context cache） | 否（Qualcomm QAIRT） |
| `<arch>/fsr4_v07_i8_cache.bin`、`<arch>/fsr412_lite_i8_cache.bin` 等 | 设备首次运行编译产物 | 设备生成 |

- `<arch>` 由 `HTP_ARCH`、SoC（`SM8750`→v79、`SM8850`→v81）、vendor `libQnnHtpV<NN>Stub.so` 决定；`fsr4_qnn.c` 只接受 `v73/v75/v79/v81`。
- `.wpack` 格式（`fsr4_qnn.h` / `fsr4_qnn.c`）：魔数 `WPK_MAGIC=0x314B505734525346`（ASCII "FSR4WPK1"）、`version=1`；头部含 `ih,iw,ic,oh,ow,oc,n_tensors,n_ops` 等；tensor kind：`APP_WRITE(0)`、`APP_READ(1)`、`NATIVE(2)`、`STATIC_U8(3)`、`STATIC_S32(4)`、`APP_WRITE_S8(5)`、`APP_READ_S8(6)`、`NATIVE_S8(7)`、`STATIC_S8(8)`；op：`CONV2D(1)`、`RELU(2)`、`ADD(3)`、`CONCAT(4)`、`SLICE_CH(5)`、`DEPTH_TO_SPACE(6)`、`CONVERT(7)`、`SLICE_HW(8)`、`PAD_HW(9)`。`fsr4_qnn.c` 在设备上解析 `.wpack` 并通过 QNN `QnnGraph_create/addNode/finalize` 建图，编译后写到 `<arch>/<name>_cache.bin`，再以 context binary 方式加载。
- 示例几何（`pack_fsr411_full_npu.py`）：FSR 4.1.1 Full INT8（12-block U-Net，pass-03..25，540×960→1080p）输入 `SFIXED_POINT_8 [1,542,962,16]`（含 1px halo，scale=1.0，offset=0），输出同形状，零拷贝 AHB+0 / AHB+8343552，S8 与 U8 两种变体。FSR 4.1.2 Lite（`build_fsr412_lite_tiers.py`）：生成 1080p/900p/720p SPIR-V 与 zero-copy wpack，输入 `SFIXED_POINT_8 [1,Nh+2,Nw+2,16]`，图首 `StridedSlice` + `Convert(S8→U8, -128)`，尾部 `Pad` + `Convert(U8→S8)`。
- 打包脚本依赖的外部输入（不在本仓库/Mac 上）：
  - `pack_fsr411_full_npu.py`：`refs/vela/npu/graphs/params/performance/params_n1.pkl`、`p13_w.npz`、`fsr411_full/performance/initializers.bin`；
  - `pack_fsr412_lite_weights.py`：`vela provider/spirv-sources/lite/converted` 下的 `0002.comp/0005.comp/0007.comp`、`fsr412_lite/weights.bin`（27,392B）；
  - `pack_fsr4_weights.py`：fsr4-hexagon 与 AMD 权重（文件头引用，本次未展开）。
- `tools/upscale/layer` 的 CMake 被加入 `app/src/main/cpp/CMakeLists.txt`（`add_subdirectory(../../../../tools/upscale/layer upscale_layer)`，见 `mac-repo/wl_cmake.diff`）；另有 `framegen` 的 LSFG NPU 源（仅当对应目标存在时编译，见 `droiddeck-waylandcomp-CMakeLists.txt`）。

### 5.3 与玄戒/FSR4 的关系判断

- **Mac 项目没有为玄戒生成任何 FSR4 文件**。现有 FSR4 代码/权重全是为 Qualcomm Hexagon HTP（v79/v81）准备的，依赖 `libcdsprpc.so`、QDSP6 FastRPC、QNN HTP skel/stub，玄戒O3 无这些组件，不能直接运行。
- `libxnnl.so` 是玄戒自己的算子库，其内嵌内核覆盖不少通用算子（`convSplitHW`、`dwConv*`、`concat`、`pad`、`quant`、`Quant_*`、`DequantAdd/Quant`、`unary*`、`pool2D*`、`LayerNorm*`、`GroupNorm*`、`Softmax*` 等），host 侧还导出 `xnnlConvCreateGraph` 等图 API，**理论上具备搭建 FSR4 网络（Conv/Add/Concat/Slice/Pad/Activation）的部件**；但：
  1. `libxnnl.so` 没有 FSR4 图/权重，也没有 `.wpack` 解析器（它是通用 XNNL 运行库）；
  2. 不确定 `xnnlConvCreateGraph` 是否支持 FSR4 所需的任意 16 通道大 Conv（`convSplitHW` 内核名暗示可能是特定 split-HW/特定 C 的 kernel；FSR4.1.1 Full 是 542×962×16 的 U-Net，需要专门的 NHWC / 16 通道布局与量化）；
  3. 没有玄戒的图编译器/工具链（如 `xnnc`/`xsi`）可用于把 PyTorch/ONNX/AMD 权重转成 XNNL 可执行图；Mac 上未找到这类工具。
- **FSR4 专用文件的可能形态**（供 lead 决策）：
  - 若沿用 Mac 项目的 QNN 路线：需要上表所有 `.wpack` + QNN 库，且只能在 Hexagon 上跑；对玄戒无意义。
  - 若要为玄戒做 FSR4：需要把 FSR4.1.1 Full / 4.1.2 Lite 网络转换为 XNNL 图层（调用 `xnnl*CreateGraph`/kernel ELF + `mida*` 启动，类似 `xnpu_api.c` 的机制），并生成新的权重/图文件；也可以先用 `libxnnl` 做单个 Conv/Add 算子的原型验证（`xnpu_api.c` 已给出 TMA、graph launch、flags=5 内存的模板）。这需要 NPU 编译器/工具或手工图构建；目前 Mac 上无此工具。

---

## 6. Mac 残留资产搜索结果（任务3）

受控搜索范围（未全盘扫）：`/Volumes/Data/Code`（含其他项目）、`~/Downloads`、`~/Desktop`、`~/Documents`、`/Volumes/Data` 顶层、`/Volumes/Data/Working`、`/Volumes/Data/APP Data`（浅层）、`~/.zsh_history`、`~/.bash_history`、旧 DSH `sessions/`。

- `/Volumes/Data/Code` 顶层：`.vscode`、`JW_Data_Buckup`、`StudioProjects`、`blender`、`xiaomipad-build`、`xiaomipad项目`。在 `/Volumes/Data/Code`（maxdepth 5，排除 build/node_modules）搜索 `*fsr*`、`*xess*`、`*lsfg*`、`*npu*.so/bin`、`*.onnx`、`*.tflite`、`*.qnn`、`*.elf`、`*xring*`、`*yingtian*`、`*xnn*`：**只命中仓库内文档/测试和 `libxnnl.so/libxnumd.so/libxnpu.so` 本身**，没有 ROM、firmware、QNN 库、模型权重或 NPU 编译器。
- `~/Downloads`：仅 vlc.dmg、xls、学校资料等，无关；`~/Desktop` 空；`~/Documents` 只有 PDF/Codex 等；`/Volumes/Data` 顶层为 `APP Data`、`Code`、`OrangeCastFixTest`、`Working`、`oc-*`、`pixcake-re`、`rea-bundle`、`rea-setup`、`像素蛋糕`、`数据备份`、`数据集散`、`迁移与清理记录-20261111.txt` 等，无 NPU 相关。
- `~/Downloads`/`Applications` 中无独立 adb/NDK；Mac 上 `xnnc/xsi/xnn/npuc/qnn/qairt-converter/snpe-onnx-to-dlc/vela_cli/adb` 均不存在；`/Volumes/Data/Code`、`/Volumes/Data/Working`、`/Volumes/Data/APP Data`（maxdepth 4）无 `*qnn*`、`*qairt*`、`*xnnc*`、`*xring*`、`*yingtian*`、`*vela*` 目录/文件。
- `~/.zsh_history`（619 行，24KB，2026-11-26）仅见 `adb connect 192.168.233.200:5556` 等旧记录；`~/.bash_history`（418,500B，2026-06-15）无相关命中。**未发现从平板拉取库的命令/脚本**。
- Mac 旧 DSH 会话目录 `/Volumes/Data/APP Data/sessions/--Volumes-Data-Code-xiaomipad~9879~76EE--/session-ae3166d4-5968-4899-852a-ce694b8a9c34/session.v4.jsonl.zstd`：436 字节，已复制到 `artifacts/mac-analysis/sessions/mac-old-session.v4.jsonl.zstd`。用 NAS 的 `zstd -dc` 解压后只有 4 行：session 头（cwd=`/Volumes/Data/Code/xiaomipad项目`、agentPreset=blroot）、permission preset、sandbox mode、approval policy、agent preset —— **没有用户/助手正文**。全 sessions 目录明文 grep `xnnl|xnumd|yingtian|xring` 仅命中两个无关的 `StudioProjects-ALL IN` 会话（未展开）。
- 仓库内检索 `adb pull|/vendor/lib64|libxnnl|libxnumd`：仅命中本仓库新增的 `xnpu_api.c`/`xnpu_bridge.c` 和上游文档/测试，**无平板拉取步骤/脚本**。
- 有价值的残留小文件均已复制到 `artifacts/mac-analysis/`（见第1节产物目录）；未发现其他 NPU 工程/ROM/固件 dump。

---

## 7. 未解问题与下一步（给 lead/NPU/GPU 组）

1. **平板库来源未还原**：`libxnnl.so`/`libxnumd.so`/`libxnpu.so` 何时、从平板哪个路径（如 `/vendor/lib64/` 或 `/system/lib64/`）拉取，无命令/日志证据。建议：若设备可连，在 yingtian 上 `adb shell find /vendor /system -name '*xnn*' -o -name '*xnumd*' -o -name '*xnpu*' 2>/dev/null` 补证，并拉取配套目录（可能有 `libxnnl_*.so`、`xnnc`、固件/配置）；同时核对 `libxnpu.so` 是否设备随附或自编译产物（内容与 `xnpu_api.c` 一致，可能是自编译）。
2. **FSR4 专用文件缺失**：Mac 项目没有任何 `.wpack`、`initializers.bin`、QNN `.so`、`.spv`、`weights.bin`；需要向上游 `Winlator-NeuralScale`/`Vela` 或 AMD FidelityFX SDK 获取。若目标是玄戒 NPU，要先确认玄戒是否有可用的 NPU 图编译器/工具链（`xnnc/xsi` 等）以及 XNNL 图 API 是否支持 FSR4 的算子形状；当前 Mac 无该工具。
3. **XNNL 图接口未深挖**：`libxnnl.so` 的 181 个 `xnnl*` 导出、`xnnlCreateTensorDescriptor`/`xnnlConvCreateGraph`/`xnnlCreateGridSampleDescriptor` 等尚未逆向函数签名/参数布局（可用 Mac 上 `llvm-objdump` 或 Ghidra/反汇编进一步分析）；这是“为玄戒编译 FSR4 专用文件”最可能的入口。`libxnnl.so` 中 `gridSampleFloat`/`frameInterpolationFloat` 参数布局已从 `xnpu_api.c` 确认，可作为调用模板。
4. **内核参数/元信息编码**：`.k_abi`/`.k_info` 的 12 字节语义（版本、tile、寄存器/DSMEM 等）未完全解码；`.k_arg` 已确认是每参数 2 字节（共 N 参数×2B），但各字段含义（类型/大小/地址空间）需结合 xnnl 反汇编/其他内核验证。
5. **`elf[0] all_headers.mida`** 无 `.k_text`，作用未知（推测是头/占位模块）；`libxnumd.so` 内嵌 `copyData` 的调用方未定位。
6. **未做**：编译/运行 `api_test_arm64`（需要 Android arm64 设备或模拟，NAS x86_64 无法运行；Mac arm64 也无法直接执行 Android ELF）；在平板上实测 `libxnnl` 的 FSR4 算子可行性。

---

## 8. 复现命令（关键步骤）

```bash
# 1) 补丁对比
cd artifacts/mac
readelf -S -l -d npu/libxnnl.so > /tmp/a.txt; readelf -S -l -d npu-patch/libxnnl.so > /tmp/b.txt
cmp -l npu/libxnnl.so npu-patch/libxnnl.so | head
# 动态段 DT_NEEDED 偏移：0x845ac8（libxnnl）/ 0xf0de0（libxnumd），dynstr 追加 "libc++_shared.so\0"
# 2) 静态扫描内嵌 ELF
python3 - <<'PY'
d=open('npu/libxnnl.so','rb').read()
i=0;n=0
while True:
    i=d.find(b'\x7fELF',i)
    if i<0: break
    print(n, hex(i)); n+=1; i+=4
PY
# 3) 解析内核 ELF（mida 段/符号）
readelf -S artifacts/mac-analysis/kernels/elf33_gridSampleFloat.elf
readelf -sW artifacts/mac-analysis/kernels/elf33_gridSampleFloat.elf | head
# 4) 在 Mac 上试 dlopen（必然失败，因不是 Mach-O）
ssh -i ~/.ssh/mac_re Orange@192.168.233.132 'clang -o /tmp/dl_test /tmp/dl_test.c && /tmp/dl_test /tmp/libxnnl_test.so'
# 5) 读取 Mac 项目源码/文档（只读）
ssh -i ~/.ssh/mac_re Orange@192.168.233.132 'cd "/Volumes/Data/Code/xiaomipad-build/droiddeck"; git status --short; sed -n "1,120p" tools/upscale/layer/README.md'
# 6) 旧会话解压
zstd -dc artifacts/mac-analysis/sessions/mac-old-session.v4.jsonl.zstd
```

---

## 9. 产物索引

- 内核 ELF（65+1）：`artifacts/mac-analysis/kernels/`；明细：`kernels_summary.json`、`kernels_list.md`
- Mac 仓库源码/文档/脚本：`artifacts/mac-analysis/mac-repo/`（含 `xnpu_api.c`、`xnpu_api_project.c`、`xnpu_bridge.c/h`、`xnpu_helper.c`、`docs/`、`fsr4/`、`wl_cmake.diff`、`droiddeck-waylandcomp-CMakeLists.txt`、导出符号表）
- 旧会话：`artifacts/mac-analysis/sessions/mac-old-session.v4.jsonl.zstd`
- 本报告：`notes/mac-npu-analysis.md`
