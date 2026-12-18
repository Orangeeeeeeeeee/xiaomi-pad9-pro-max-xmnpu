# 小米平板 9 Pro Max（XRing O3）NPU 软件栈静态逆向报告

日期：2026-12-16
范围：`artifacts/mac/npu/libxnnl.so`（8,716,144 B，AArch64，stripped）、`libxnumd.so`（1,008,128 B）、`api_test_arm64`、`xnpu_api.c/h`、`artifacts/mac-analysis/kernels/` 65 个内嵌 ET_EXEC 内核、以及对照素材 `artifacts/web/npu/o3-experiments`（小米 18 Fold "lhasa"，同为 XRing O3 / VeriSilicon VIP9000 MP6）。
限制：本机 x86_64，无设备，无法执行 aarch64 代码；全部结论为静态分析（capstone 5.0.7 + pyelftools），标注"推测/待验证"的条目未经设备实测。

---

## 0. 结论摘要（TL;DR）

1. **内核 ABI 已完全解码**（65 个 ELF，686 个内核）。每个内核有 `.k_abi`（12 B = 3×u32）、`.k_info`（12 B = 3×u32）、`.k_arg`（2 B × N）。参数个数 N = `.k_arg` 长度 / 2，已用 3 个已知调用核对：`gridSampleFloat` = 24、`frameInterpolationFloat` = 31、`DemoAddKernel` = 6，与 `xnpu_api.c` 调用参数一一对应。
   - `.k_arg` 每项 u16：`[7:0]` = 内存参数区偏移/4（mem 模式）或 32-bit 字槽位（inline 模式）；`[11:8]` = 元素大小代码（0→1B, 1→2B, 2→4B, 3→8B）；`[15:12]` = 模式（1=内存参数区，0=inline IB 立即数）。
   - `.k_abi`：w0 = KernelResource（sreg 低 8 位、vreg 8..16、dsmem 17..27），w1 = KernelControl 位域，w2 = KernelMode（恒 0x18 ⇒ mode1=3）。
   - `.k_info`：w0 = StackSize（bytes，xnumd 加载时按 512 向上取整），w1 = GridDimEn 位图（gridDimEn[0..2] / dispatchDimEn[0..2] / baseThdblkIdEn[0..2] / printBufEn bit9），w2 = KernelCacheInfo（bit0 tma_ld_en, bit1 tma_st_en, bits2-9 ldkp_*, bits10-16 stkp_*）。
2. **xnnl 图 API 不是纯离线 builder**：每个 `xnnl*CreateGraph(handle, midaSubgraph_t sub, ...)` 在栈上建 ctx、校验、选内核名、算 tiling，然后通过内部 UMD wrapper（运行时 `dlopen("libxnumd.so")` + dlsym，无链接期 mida 导入）调用 `midaSubgraphAddKernelNode` 把节点追加到**调用者传入的 midaSubgraph_t**。它不返回自建节点描述符，也不负责执行；执行由调用者用 `midaSubgraphInstantiate` + `midaStreamLaunchSubgraph`（libxnumd.so 导出）完成。
3. **本机 libxnnl 与 o3-experiments 的 libxnlm 不是同一构建**：本机 188 个 xnnl 导出、`xnnlTensorDescriptor` 分配 0x80 B；o3 机的 libxnlm 9,278,376 B / 821 xnnl 导出、DWARF 中 TensorDescriptor = 0xa0 B。**尤其注意 `xnnlActivationCreateGraph`/`xnnlMathCreateGraph` 在本机是 out-first**（outDesc,outPtr,inDesc,inPtr），而 o3 shim 按 in-first 调用；`xnnlPadCreateGraph` 则是 in-first。使用本机库必须按本报告 §2 的签名。
4. **缺上层 runtime 时可以直接用 libxnnl 图 API 吗？** 能调用其校验/tiling/打包逻辑，但前提是自行提供 `midaDevice_t` 与 `midaSubgraph_t`（即 libxnumd.so 的 device/subgraph 对象），且图 API 仅是组装节点；仍需 libxnumd 的 `SubgraphInstantiate`/Stream 执行。若不使用 xnnl，则按 §1 的 `.k_arg` + libxnumd 的 `MIBox*ArgsInit` 规则自行构造 `midaKernelNodeParams` 是更可控的路径（FSR4 内核参数语义仍需逐内核确认，见 §3/§5）。
5. **FSR4 16 通道 U-Net 可行性**：内嵌内核集中包含 conv（仅 `convSplitHW` 1 个）、dwconv（4 个）、unary（57 个，含 20 种激活/一元运算 × Float/Half/HalfHighPrecision）、pad（2 个）、concat（6 个）、transpose（7 个）、crop（14 个）、quant（36+16 个）、rotate/rotate90、pooling 等；**没有独立 upsample/scale 内核**（需 transpose+pad 或 gridsample/crop 组合）。16 通道 int8 卷积的支持性未能在静态分析中确证（conv.mida 只有一个通用内核 `convSplitHW`，其 20 个参数中 5 个 u64 指针 + 15 个 u32 标量；dtype 分支位于 libxnnl 的 conv.cpp 计划器中，尚未完成反汇编，见 §5）。

---

## 1. 内核 ABI

### 1.1 模块与内核清单

- 65 个 ELF 中 `elf00_nokernel.elf` 为 `all_headers.mida`（无 `.k_text`/无内核，位于 libxnnl 文件偏移 0x46913），其余 64 个 ELF 含内核，共 **686 个内核**。
- 每个 ELF 是 ET_EXEC、`e_machine=0x120 (288)`，LLD 16.0.6 链接，含 `.k_abi`、`.k_info`、`.k_arg`、`.k_text`、`.bss`/栈等节。
- 映射：内核在 libxnnl.so 中的文件内嵌偏移与名字见 `artifacts/mac-analysis/kernels_list.md`、`artifacts/xnnl/modules_summary.md`；完整逐内核解码见 `artifacts/xnnl/kernel_abi_all.json`、`kernel_abi_table.tsv`、`key_kernels_abi.md`。
- `.k_*` 解码器：`tools/kernel_abi.py`（`python3 tools/kernel_abi.py <elf> [--kernel NAME] [--brief|--json]`；`--all` 扫描全部 65 个）。

### 1.2 `.k_abi` / `.k_info` 字段解码（证据：libxnumd.so `npu::umd::ModuleImpl::Load` @0x9363c，反汇编见 `artifacts/xnnl/xnumd_ModuleImpl_Load.txt`；`KernelImpl::PrintInfo` 见 `artifacts/xnnl/disasm/xnumd_KernelImpl_PrintInfo.txt`；`IBCommand::PrepareKernel` @0x96124 见 `artifacts/xnnl/xnumd_IBCommand_PrepareKernel.txt`）

XNNL 的 libxnumd.so 虽 stripped 但保留了 C++ 符号名（如 `_ZN3npu3umd10ModuleImpl4LoadEPKv`），可直接定位解析逻辑。

**`.k_abi`（12 B = u32×3）**，在 `ModuleImpl::Load` 中：
- `[0]` → KernelResource（节点偏移 +0x3c）：`sreg = w & 0xff`（低 8 位），`vreg = (w>>8)&0x1ff`（8..16 位），`dsmem = (w>>17)&0x7ff`（17..27 位，11 位上限 2047）。Load 里可见字段写入 `[x19,#0x3c]`，PrintInfo 用 `"sreg(%d) vreg(%d) dsmem(%d)"` 打印。
- `[1]` → KernelControl（+0x44）：9 个位域（PrintInfo 打印为 `control f0 f1 bits` 三段；具体语义见 §1.3 的节点位域，未在 Load 中展开解析，仅赋值拷贝）。
- `[2]` → KernelMode（+0x40）：`mode0=bits0-2, mode1=bits3-4, mode2=bits5-10, mode3=bits11-18`。全 686 个内核恒为 0x18 ⇒ `mode1=3`、其余 0（推测为 IB/指令发射模式，本机所有内核统一）。

**`.k_info`（12 B = u32×3）**，`ModuleImpl::Load` @0x944a0：
- `[0]` → StackSize（+0x54）：`((w + 0x1ff) & ~0x1ff)` 按 512 字节向上取整。
- `[1]` → GridDimEn（+0x48）位图：bit0-2 = gridDimEn[3]，bit3-5 = dispatchDimEn[3]，bit6-8 = baseThdblkIdEn[3]，bit9 = printBufEn，其余保留（+0x4c KernelCacheInfo 的低位不受影响）。
- `[2]` → KernelCacheInfo（+0x4c）：bit0 = tma_ld_en，bit1 = tma_st_en，bits2-9 = ldkp_ca, ldkp_cg, ldkp_cv_slc, ldkp_cv_ddr, ldkp_cs, ldkp_lu, ldkp_byp_slc, ldkp_byp_ddr，bits10-16 = stkp_wb, stkp_cg, stkp_wt_slc, stkp_wt_ddr, stkp_cs, stkp_byp_slc, stkp_byp_ddr（PrintInfo 字符串表见 `xnumd_KernelImpl_PrintInfo.txt`）。另外 Load 用 `word2 & 0x4c != 0` 置 +0x50=1、`word2 & 0x4c00 != 0` 置 +0x51=1（InsertCache 标志）。
- 全部 686 个内核 `.k_info` 长度均为 12（无 8 字节旧版本）。

**`.k_arg`（2 B × N）**：见 §1.3。

### 1.3 `.k_arg` 编码与参数个数

`IBCommand::PrepareKernel` @0x96124 的循环按 `KernelImpl` 的排序索引数组（`[kern+0x70]`，`ArgsSort` 生成；`[kern+0x68]` 为 `.k_arg` 指针，`[kern+0x78]` 为 SortArgs 标志）遍历参数，每项读 u16 `raw`：
- `dtype = (raw>>8)&0xf` → `size = 1 << dtype`（0=u8, 1=u16, 2=u32, 3=u64）。
- `mode = (raw>>12)&0xf`：`1` = **内存参数区（mem）**；`0` = **inline（IB 立即数）**。
- `[7:0]`：mem 模式恒为 0；inline 模式为 32-bit 字槽位索引（byte offset/4）。

**mem 模式（mode=1）参数打包**（`KernelPara` 24 B/项：data@0, val@8, size@0x10, type@0x14；最终经 `midaKernelParams{data@0, size@8, type@0xc}` 提交）：
- 依次写入参数缓冲，in-order 对齐：1 B 直接写；2 B 若偏移奇数补 1 字节；4 B 填充到 4 的倍数；8 B 同（按 4 字节对齐写入 8 字节）。这一布局与内核运行时读取 `.k_arg` 低 8 位的偏移/4 对应——但 `.k_arg` 低字节在 mem 模式下全为 0，实际内核参数偏移由 xnumd 打包决定。
- `type==1` 且大小 >8 B 的 struct 类参数（`KernelImpl::ParamsCheck` 中 type 0 严格大小、type 1 允许任意大小）：其内容被 `memcpy` 到独立 16 B 对齐的 struct 区，参数区填入偏移（+ 记录 stride 表，GetStructBufSize 计算）。
- 资源校验（`ParamsCheck`）：`sreg*warp <= 4096/8192`、`vreg*warp <= 1024/2048`（按 DeviceImpl+0x160 的 PU 代号）。

**inline 模式（mode=0）**：直接把值编码进 IB 指令字（每字 8 B：低 32 位指令、高 32 位立即数）：
- 1/2/4 B：1 个字，低字 `0x1002 | (raw<<8)`（bit 8-15 = slot，bit 16.. = dtype），高 32 位 = 值。
- 8 B：占 **2 个连续字槽**（slot 与 slot+0x10 各一个？实测槽位步进 2：arg0 u64 slot 0，arg1 u64 slot 2，arg2 u32 slot 4，arg3 u32 slot 5）。第一个字 `2 | ((slot+0x10)... )` 形式，低 32 位/高 32 位各放值的低/高半部；第二字低 16 位 = `0x1102 + (raw<<8)` 形式。
- 参数顺序：`SortArgs` 按 slot 排序（inline 模式下重新排序结果与声明顺序通常一致）；未知标志时按声明顺序。

**参数个数核对（已验证）**：
| 内核 | ELF | `.k_arg` 长度 | N | `.k_arg` 大小串 |
|---|---|---|---|---|
| gridSampleFloat | elf33 gridsample.mida | 48 | 24 | `w,q,q,q,w×20`（arg0 u32，arg1-3 u64，arg4-23 u32） |
| frameInterpolationFloat | elf29_frameInterpolationFloat.elf（frameinterpolationKernel.mida，0xe88e3） | 62 | 31 | 5×u64 + 23×u32 + 3×u8（`qqqqq`+23w+3b） |
| DemoAddKernel | elf22 demo_add_kernel.mida | 12 | 6 | `q,q,q,w,w,w` |
均与 `artifacts/mac/npu/xnpu_api.c` 中 `k_arg` 驱动的 xnpu_node_params 参数数量一致（`xnpu_api.c` 从 `.k_arg` 动态读取参数数量，见其 `get_num_args`/node 构造）。

### 1.4 FSR4 相关内核 ABI 表（详见 `artifacts/xnnl/key_kernels_abi.md`）

（`q`=u64 8B，`w`=u32 4B，`h`=u16 2B）

| 模块（文件偏移） | 内核 | N | 大小表 | k_abi resource sreg/vreg/dsmem | k_info w0/w1/w2（stack, grid mask, cache） | TMA ld/st |
|---|---|---|---|---|---|---|
| conv.mida (0x9a893) | convSplitHW | 20 | `qqqqq`+15w | 44/3/128 | 0 / 0 / 0x7 | 1/1 |
| dwconv.mida (0xb8b33) | dwConvGeneral | 19 | `qqqq`+15w | 44/11/0 | 0 / 0 / 0x404 | 0/0 |
| | dwConvOptiK1x1C128 | 29 | `qqqq`+23w+`qqqq` | 44/28/128 | 0 / 0 / 0x7 | 1/1 |
| | dwConvOptiK1x1C256 | 29 | 同上 | 44/21/128 | 0 / 0 / 0x7 | 1/1 |
| | dwConvOptiK1x1Stride2 | 29 | 同上 | 44/15/128 | 0 / 0 / 0x7 | 1/1 |
| pad.mida (0x4bbf3) | padFloat / padHalf | 15 | `qq`+12w+`w` / `qq`+12w+`h` | 24/10/0 | 0 / 0 / 0x404 | 0/0 |
| concat.mida (0x9480b) | concatFloat_normal | 8 | `qwqqwqww` | 28/21/0 | 0 / 0 / 0x404 | 0/0 |
| | concatFloat_normal_TMA_thread | 9 | `qqwwwwwqq` | 56/8/128 | 0 / 7 / 0x7 | 1/1 |
| | TMA_warp | 9 | `qqwwwwwqq` | 56/5/128 | 0 / 7 / 0x7 | 1/1 |
| | TMA_block_0 | 9 | `qqwwwwqqq` | 76/5/128 | 0 / 3 / 0x7 | 1/1 |
| | TMA_block_1 | 9 | `qqwwwwqqq` | 76/4/128 | 0 / 1 / 0x7 | 1/1 |
| | TMA_block_2 | 9 | `qqwwwwqqq` | 48/4/128 | 0 / 0 / 0x7 | 1/1 |
| unary.mida (0x4b51bb) | 57 个（20 op × Float/Half/HalfHighPrecision） | 4 | `qqww` | 28/10..30/128 | 0 / 0 / 0x7 | 1/1 |
| demo_add_kernel.mida (0xa8433) | DemoAddKernel | 6 | `qqqwww` | 32/3/128 | 0 / 0 / 0x7 | 1/1 |
| quant.mida (0x4cc9b) | 36 个 PerLayer/PerChannel/PerGroup | 6 / 10 | `qqqqww` / `qqqq`+6w | 108/16-24/0 | 0x8000 / 0 / 0x404 | 0/0 |
| quant_kernel.mida (0x43a2d3) | Quant_In{float,half}_Scale{float,half}_Out{int8,uint8,int16,uint16}_Gen | 9 | `qqwwwwwqq` | 108/11/128 | 0x8000 / 0 / 0x7 | 1/1 |
| transpose.mida (0x4a5e3b) | Transpose1/2/4Byte + 4 个 SC 特化 | 9 | `qq`+7w | 36/10,6,2/128 | 0 / 0 / 0x7 | 1/1 |
| gridsample.mida (0x14045b) | gridSampleFloat/Half | 24 | `wqqq`+20w | 128/27/0 | 0x2f0000 / 1 / 0x404 | 0/0 |
| | gridSampleTmaAlignLinearZerosFloat | 24 | `qqq`+21w | 40/20/128 | 0 / 0 / 0x404 | 0/1 |
| | gridSampleTmaGridOutputFloat / _Cx | 26 | `qqq`+23w | 28/15/128, 28/14/128 | 0 / 0 / 0x404 | 0/1 |
| crop.mida (0x9d963) | 14 个 cropKernel* | 8-9 | — | — | — | — |
| rotate.mida (0x5e81b) | 8 个 | 9 | — | — | — | — |
| rotate90.mida (0x46f783) | 16 个 | 15 | — | — | — | — |

注：`dsmem` 为 `.k_abi` resource 的 11 位字段，常见值 0/128（推测单位 KB），部分模块（group_norm_v2）出现 385/97/481 等值，字段完整语义/单位未定论；`stack` 数值单位为字节（0x2f0000 ≈ 3 MB 用于 gridSampleFloat；0x8000 用于 quant；0x8000 用于部分归一化）。`k_info w1` 为位图，表中给十进制（如 7 = gridDimEn[0..2] 全开？实际是 bit0-2 全 1 = gridDimEn[0..2]，后续字段 0）。

另：所有 kernel 名与文件内嵌 ELF 的对应关系已由 `tools/kernel_abi.py` 提取（内核函数名来自 ET_EXEC 的 `.symtab`，符号名即 kernel 名，如 `convSplitHW`、`unaryABSFloat`）。

---

## 2. xnnl 图 API 调用约定

### 2.1 库结构、导入/导出与 UMD wrapper

- `libxnnl.so` 导出 188 个 `xnnl*` 符号（`notes/xnnl_exports_flat.txt`，地址表 `artifacts/xnnl/xnnl_exports_addr.txt`），`.dynsym` 共 699 行。
- **不导入任何 `mida*` 或 `MIBox*` 符号**；DT_NEEDED 仅 libc/libc++/libm/libdl/liblog。所有 mida 符号在运行时通过 `dlopen("libxnumd.so")`（字符串 @0x3490b）+ `dlsym` 填入全局 wrapper 对象（单例 @0x848c58，初始化函数 0x577c6c–0x57bd34，源码路径字符串 `vendor/xring/ai/xnnl/bellv100/src/utils/xnnlUmdWrapper.cpp` @0x3de6b）。完整槽位表见 `notes/xnnl-graph-api.md` §1.6/§4，关键槽位：
  - +0x10 `midaSubgraphCreate`, +0x18 `Destroy`, +0x20 `midaSubgraphAddKernelNode`, +0xb8 `midaSubgraphInstantiate`, +0x108 `midaModuleLoadData`, +0x120 `midaModuleGetFunction`, +0x128 `MIBoxTmaLsArgsInit`, +0x130 `MIBoxConvArgsInit`, +0x138 `MIBoxMatmulArgsInit`, +0x140 `MIBoxTmaLsArgsUpdate`, +0x148 `midaMemoryAlloc`, +0x1f8 `midaStreamLaunchSubgraph`, +0x208 `midaStreamSynchronize`，以及一批 `midaDevice*`/`midaProfiler*`/`midaMap*` 槽位。
- 错误日志模板 `"xnnl error! call umd failed! umd status=%d"` @0x2e5bd；`libxnumd.so` 导出 193 个 `mida*` + 7 个 `MIBox*ArgsInit`（`MIBoxTmaCpArgsInit`@0x85e70、`MIBoxTmaLsArgsInit`@0x85fbc、`MIBoxTmaLsArgsUpdate`@0x861b4、`MIBoxConvArgsInit`@0x861dc、`MIBoxMatmulArgsInit`@0x86400、`MIBoxSdpArgsInit`@0x8651c、`MIBoxEwArgsInit`@0x865b4）。
- 证据：`artifacts/xnnl/disasm/sub_577000_dlsym_table.txt`（dlsym 表 + 符号名 + 槽位）、`artifacts/xnnl/disasm/xnumd_MIBox*.txt`。

### 2.2 句柄与张量描述符布局（本机 libxnnl）

- **句柄** `xnnlCreate(xnnlHandle_t* out, midaDevice_t dev)` @0x564c54：分配 0x48 B（`handle+0x00`?），`[+0x40]=1.0f`，`[+0x30]` 为模块列表；通过 `xnnlGetDiscreteElfCount/Name/Size/Data`（@0x83ea2c/0x83ec78/0x83eb98/0x83eab8）枚举 65 个内嵌 ELF，逐个 `midaModuleLoadData` 加载（wrapper+0x108）；日志 `"Created handle with %u discrete ELF modules"`。`xnnlDestroy` @0x565438。
- **TensorDescriptor**（`xnnlCreateTensorDescriptor` @0x570ef0 分配 **0x80 B** 并清零；`xnnlSetTensorDescriptor` @0x570ff8）：
  ```
  +0x00 const int* dims   ; 仅保存指针（不拷贝，调用方需保证生命周期）
  +0x08 uint32 rank
  +0x0c uint32 layout     ; 0 LINEAR,1 NCHW,2 NHWC,3 NHSWC,4 SWIZZLE
  +0x10 uint32 dtype      ; 0 FLOAT,1 HALF,2 INT4,3 UINT4,4 INT8,5 UINT8,6 INT16,7 UINT16,8 INT32,9 UINT32,10 INT64
  +0x14 uint32 memloc     ; 0 DDR, 1 L2B
  +0x18 double bytes      ; 元素字节数（0x849708 表 dtype→size）* ∏dims，作为 double 位模式存（xnnlGetTensorBytes 直接返回）
  +0x20 std::string       ; 第 7 参（名字）
  ```
  签名：`xnnlSetTensorDescriptor(desc, const int* dims, uint32 rank, layout, dtype, memloc, const std::string&)`（7 参）。
  其他 setter：`xnnlSetTensorDescriptorQuantParam(desc, bool perChn, bool asym, scale*, zp*, dtype, dtype)` @0x57116c；`xnnlSetTensorDescriptorGroupwiseParam(desc, uint32 groupSize, scale*)` @0x571214；`xnnlSetTensorDescriptorBoxInfo` @0x571314。
- o3-experiments 的 DWARF 中 `xnnlTensorDescriptor` = 0xa0（含 quant/box 内联字段），本机分配 0x80 且 quant 参数在别处，**布局不通用**。

### 2.3 图 API 签名总表（本机 libxnnl，全部 9/7/8/12 等参数均含句柄与 midaSubgraph_t）

所有图 API 返回 `xnnlStatus_t`（0 成功）。`sub` 为 `midaSubgraph_t`（libxnumd 对象）。参数传递按 AAPCS64：前 8 个整数参数在 x0–x7，其余在栈。

| API（VA） | 签名（按寄存器顺序 x0..） | 校验/内核名选择/备注 |
|---|---|---|
| `xnnlActivationCreateGraph` @0x5f93b4 | `(handle x0, sub x1, int l2b w2, outDesc x3, outPtr x4, inDesc x5, inPtr x6, int unaryType w7, int lastFlag [sp])` | **out-first**；校验非空+rank≤6+in/out shape 相等；名字 `unary`+表[unaryType]+`Float/Half/HalfHighPrecision`（按 inDesc dtype 与 lastFlag）；tiling 见 §3.2 |
| `xnnlMathCreateGraph` @0x5f9568 | `(handle, sub, l2b, outDesc, outPtr, inDesc, inPtr, int op w7, int lastFlag [sp])` | op0..6→unaryType 表 @0x461e8 = [10,11,12,13,14,16,18]（ATAN,COS,ERF,EXP,LOG,RSQRT,SIN），其余 0x13→SQRT |
| `xnnlAbsCreateGraph` @0x5f9738 | 同（9 参） | unaryType=9 |
| `xnnlNegCreateGraph` @0x5f98e0 | 同 | unaryType=15 |
| `xnnlSignCreateGraph` @0x5f9a88 | 同 | unaryType=17 |
| `xnnlPadCreateGraph` @0x5ddb50 | `(handle x0, sub x1, padDesc x2, inDesc x3, inPtr x4, outDesc x5, outPtr x6)` | **in-first**；校验见下；dtype 0→`padFloat`，1→`padHalf` |
| `xnnlCreatePadDescriptor(&desc)` @0x5dc848 | 分配 0x30 B | — |
| `xnnlSetPadDescriptor` @0x5dc8a4 | `(desc x0, int* pads x1→+0, int nPads w2→+8, int* axes x3→+0x10, int nAxes w4→+0x18, x5→+0x20, w6→+0x28, w7→+0x2c)` | 8 参；o3 shim: `(desc,pads,2,axes,1,nullptr,mode,vtype)` |
| `xnnlCreateConvDescriptor(&desc)` @0x586438 | 分配 0x38 B | — |
| `xnnlSetConvDescriptor` @0x586494 | `(desc; x1→+0, x2→+8, x3→+0x10, x4→+0x18, x5→+0x20, w6→+0x28, w7→+0x2c, [sp]→+0x30, [sp+8]→+0x34)` | 10 参；+0 kernelSize*, +8 stride*, +0x10 pad*, +0x18 dilation*, +0x20, +0x28 group |
| `xnnlConvCreateGraph` @0x58ba2c | 12 参（x0..x7 + 栈 3；x3=convDesc，x4=输入描述符数组成员指针，日志读 `[x3+0x28]` group、`[x4]->[+0xc]`） | 流水线见 §3.1；内核名 `convSplitHW`（函数 0x586580 写 ctx+0xa0） |
| `xnnlConcatCreateGraph` @0x5858b4 | x0=handle,x1=graph,w2(→ctx+0x10),x3(→+0x18),x4(→+0x20),x5=输入 desc 指针数组（拷贝 n*8 B 到 +0x28..0x38）,x6=输入数据指针数组(→+0x40),w7=n(→+0x48),arg8 [sp](→+0x114) | 校验 sub_57c880/sub_57db34；计划器 sub_584b94（含 `concatFloat_normal` @0x584d30 与 TMA 变体）；日志 concat.cpp:0x5e8–0x5ed |
| `xnnlCreateGridSampleDescriptor(&desc)` @0x5a25d4 | 分配 0xC B | — |
| `xnnlSetGridSampleDescriptor` @0x5a2630 | `(desc, w1→+0, w2→+8, w3→+4)` | 4 参 |
| `xnnlGridSampleCreateGraph` @0x5a3b0c | 见 §3.3（0x4120 B，大型，含 4 种内核名） | 名字 `gridSampleFloat/Half`、`gridSampleTmaAlignLinearZerosFloat`、`gridSampleTmaGridOutputFloat`、`_Cx` |
| `xnnlQuantizeCreateGraph` @0x5e06c4 | 14 参（o3 DWARF：handle,sub,int32×3, desc/ptr ×4, uint32）：见 §3.3 | 内核名 `quantPerLayer/PerChannel/PerGroup` 系列（quant.mida 36 个） |
| `xnnlTransposeCreateGraph` @0x5f6374 | 见 §3.3 | 名字 `Transpose1Byte/2Bytes/4Bytes`、`TransposeSC_*` |
| `xnnlMatmulCreateGraph` @0x5d386c | 15 参（o3 DWARF） | 大函数，涉及 `llmBmm*` 系列 kernel（未展开） |
| `xnnlCreateKernelInfo` @0x56eef0 | 分配 0x40 B（`xnnlCreateKernelInfo` 0x56eef0, `xnnlGetKernelInfo` @0x56efcc, `xnnlDestroyKernelInfo` @0x56f09c） | 输出：out1=*(u32)info, out2=*(u64)(info+8), out3=*(u64)(info+0x10), out4=12B(info+0x18 u64, +0x20 u32), out5=12B(info+0x24 u64, +0x2c u32), out6=*(u64)(info+0x30), out7=*(u32)(info+0x38) |
| `xnnlDemoAddCreateKernel` @0x61754c | 15 参（x0..x7 + 栈 arg8..arg15），3 组 desc/ptr + 校验 sub_616ad8 | 内核名 `DemoAddKernel`（字符串 @0x243f9） |
| `xnnlCreateEpilogueDescriptor`/`Params` @0x57155c/0x571638 | Params 分配 0x38 B | 供 conv/matmul epilogue 用 |

### 2.4 图 API 的返回语义与对象流

- **返回的不是节点描述符**：没有 `xnnlGraphNode`/`xnnlKernelInfo` 之类返回值；函数返回 `int` status。节点被直接通过 wrapper 的 `midaSubgraphAddKernelNode`（wrapper+0x20）或 `AddKernelNode` 风格函数（如 pad 路径 sub_5755d8、conv 路径 0x5765d8/0x5762b8）加入调用者给的 `midaSubgraph_t`。函数内部在栈上构造一个临时 ctx（例如 unary ctx 0xd8 B；pad ctx 0xe0 B；conv ctx ~0x2a8 B），填入内核名 std::string、thdblkDim/gridDim/sharedMem/参数块，然后提交；返回前销毁临时 ctx。
- **需要调用者提供**：`xnnlHandle_t`（由 `xnnlCreate(&h, midaDevice_t)` 建立，需要 midaDevice_t 来 `midaModuleLoadData` 加载内嵌 ELF）、`midaSubgraph_t`（`midaSubgraphCreate`）、以及执行时的 `midaSubgraphInstantiate` + stream launch。没有这些对象，图 API 走不到 `midaSubgraphAddKernelNode`。
- **依赖 wrapper 初始化的符号表**：xnnl 通过 dlopen("libxnumd.so") 获取全部 mida/MIBox 函数；若 libxnumd.so 不在加载路径或符号不全，`xnnlCreate`/图 API 直接报 umd 错误退出。
- **推理**：在缺少小米上层 runtime（只提供 midaDevice_t/Subgraph/Stream 的对象创建与调度）时，**可以直接调用 xnnl 图 API**，但需要自己用 libxnumd.so 的导出 API（`midaDevice`、`midaSubgraphCreate`、`midaSubgraphInstantiate`、`midaStream*`）搭出最薄的"driver"层并把 `midaDevice_t` 传进去。若连 libxnumd 的 device 创建也不可用（需要内核驱动 /dev 节点与固件加载），则需改用**自行生成 mida 图/KernelNode**或借助 xnpu_api.c 中已验证的 `midaKernelNodeParams` 组装方式（见 §3.4）。

### 2.5 各 API 的校验/字段证据（关键）

- unary 校验 `sub_5f7b6c`：依次报错 `handle_==nullptr`、`graph_==nullptr`、`outputDesc_==nullptr`、`output_==nullptr`、`inputDesc_==nullptr`、`input_==nullptr`、`unaryType > xnnlUnaryType::SQRT`；之后检查 inputDesc rank≤6、in/out rank 相等、逐维 dims 相等（非广播），存 `[ctx+0x68]=rank`、`[ctx+0x6c]=numel`。这证明在本机 `x3=outDesc,x4=outPtr,x5=inDesc,x6=inPtr`。
- pad 校验 `sub_5dc984`：非空顺序为 handle(+0), graph(+8), padDesc(+0x10), outputDesc(+0x38), output(+0x40), inputDesc(+0x18), input(+0x20)；pads([padDesc+0])/axes([padDesc+0x10]) 非空；in/out rank 都必须 4；`[padDesc+0x18]`(nAxes)<5；配置写入 ctx：+0x48..0x54（来自 pads/axes 解析，按 axis 索引），+0x58..+0x64 = inputDesc dims[0..3]，+0x68..+0x74 = outputDesc dims[0..3]。
- pad 的 dims 语义（证据 0x5dcf20 起）：`out[0] = in[0] + pad[0] + pad[?]` 等式校验；tiling（xnnlPadCreateGraph+0xe0 起）把 **dims[1]、dims[2]、dims[3]** 分别作为三个分块维度（对应输出 H/W/C 或 C/H/W），其中 dims[3] 的分块上限 128（`cmp w8,#0x80`）、dims[2] 的分块上限 `511/(2*blk_dims3)`、dims[1] 上限 `511/(2*blk_dims3*blk_dims2)`，上限均为 512 的 2 的幂；gridDim 取 `ceil((dim+blk-1)/blk)`。**dim 顺序判定**：dims[3] 带 128 上限且与通道并行一致 ⇒ 推测本机 xnnl 采用 **NHWC（dims = [N,H,W,C]）**，与 o3 shim 默认 `XNNL_TENSOR_NHWC` 一致；**未在设备上验证**。pad kernel（padFloat/padHalf）15 参中后 13 个 u32 是形状/填充/stride 等，具体语义未逐项解出（WIP）。
- pad 生成的内核名：`inDesc.dtype`（`[inDesc+0x10]`）==0 → `padFloat`（VA 0x1cac3），==1 → `padHalf`（VA 0x425dd）；其他 dtype 不选名（会报错）。
- concat：`ctx` 0x10 与 0x114 两处被 `sub_57c880`（校验，错误码行 0x2c–0x2f？0x70–0x90）读取和回写；`sub_57db34` 读 ctx+0x48(n)、ctx+0x114、ctx+0x110(0x20000)、ctx+0x8c(4)、ctx+0x9c(初值 0xa 后被 ctx+0x114 覆盖)；计划器 `sub_584b94` 读 ctx+0x9c 与 ctx+0x10。**轴参数是 w2(ctx+0x10) 还是 arg8(ctx+0x114) 尚未确证**（推测 w2 为 axis、arg8 为 fused-quant/输出参数；需设备测试或继续反汇编 concat.cpp）。o3 shim 的变参 sweep 把 axis 放在不同位置试探，说明他们的 lib 版本签名也不同/未确认。

---

## 3. 内核参数构造逻辑（内部函数与伪代码）

### 3.1 Conv 路径（xnnlConvCreateGraph @0x58ba2c，0x300 B 栈，ctx 基址 sp+0x48，约 0x2a8 B）

- 入口保存：x0=handle、x1=graph、w2、x3=convDesc、x4、x5、x6、x7、栈参 `[x29+0x60]`、`[x29+0x68]`、`[x29+0x70]`（12 个参数）。
- 读取 convDesc：`kernelSize = *(u32*)(*(void**)(convDesc+0)+0)`、`group = *(u32*)(convDesc+0x28)`（日志字符串 `"convDesc, kernelSize:%d group:%d"`，@0x192d8 附近的格式串），若 group≥2 则要求输入描述符 `[x4]->[+0xc]` 等于 group（否则报错跳 0x58bcb0）。
- 子对象清零：`xnnlSetEpilogueDescriptor`（@plt）以默认模式初始化 epilogue；`sub_56e538(ctx+0x180, 0x80, 0)` 清零子对象。
- 流水线（VA）：
  1. `sub_58caa0`（校验）
  2. `sub_587bf4`（~190 条指令，日志/布局）
  3. `sub_588950` → 调 `0x586910`
  4. `sub_588fc8`（419 条指令，多次 `0x588aec`，tiling/分块计算）
  5. `sub_58d13c`（82 次调用，其中多次 0x54c014，参数打包/提交）
  6. `sub_58e4b8`（长函数，两次 `0x5765d8` 解析内核函数句柄 = `midaModuleGetFunction` 包装；调用 0x5755d8、0x564328、0x563c44、0x53af08、0x53a02c、0x53a084、0x53a508、0x5383d4）
  7. `sub_58c048`（清理）
- 内核名写入：函数 `0x586580`：`ctx+0xa0 = "convSplitHW"`（字符串 @0x3b0e8，由 0x586598 和 0x590d28 引用）；内嵌 `conv.mida` 也确实只有 `convSplitHW` 一个内核（ELF 18，20 参数，见 §1.4）。
- **depthwise conv 走同一入口**（`sub_58e4b8` 的 dwconv 分支 @0x58e308，dwconv.cpp 日志 @0x2ba6b，行 0x19f）：`C = ctx+0x1e8`，`stride = ctx+0x1ec`；`stride==1` 时 `C < 0x81` → `dwConvOptiK1x1C128` 否则 `dwConvOptiK1x1C256`；`stride!=1` → `dwConvOptiK1x1Stride2`；其余 `dwConvGeneral`。action 记录 0x78 B/项（tileH/tileW/dataSize/subgridSize/ddrVa），`subgridInfos_` vector 位于 ctx+0x278/+0x280/+0x288。内嵌 dwconv.mida 的 4 个内核与此吻合。
- 12 参数与 ctx 映射（反汇编 0x58ba4c–0x58bb68）：栈参数 arg8..arg11 位于 x29+0x60..0x78；ctx 基址 sp+0x48：ctx+8=handle，+0x10=sub，+0x18=w2(l2b)，+0x20=convDesc(x3)，+0x28=x4，+0x30=x5，+0x38=x6，+0x40=x7，+0x48=arg8，+0x50=arg9，+0x58=arg10，+0x60=arg11；ctx+0 为内部 vtable（`*(0x845d60)+0x10`），ctx+0x18 起 memset 0x290 B，ctx+0x180 子结构 0x80 B，ctx+0x200=1.0f，ctx+0x208=0x800000（8 MiB）。group≥2 时要求 `*(u32*)(*(void**)x4 + 0xc) == group`。
- convDesc 校验字符串：`kernelSize[0] < 1 || > 8`@0x2b9c6、`kernelSize[id] != kernelSize[0]`@0x3c65a（方核 1..8）、`kernelSize[id] != weightDesc_->shape[id+1]`@0x2d2d5（xref 0x587eb4/0x5883b4，conv.cpp 校验段）；另存在 `kernelSize[1] != 3`、`kernelSize[0] != 3` 字符串（0x16902/0x2565b，可能为特定分支提示）。
- 失败日志：`xnnl error! xnnl status: %d` @0x192d8，`conv.cpp:0x526`（strrchr 定位文件路径字符串 `vendor/xring/ai/xnnl/bellv100/src/layers/conv.cpp`）。
- **尚未确认（WIP）**：convDesc 里 weight/bias/scale 指针位置（推测在 x4..x7/arg8..arg11 中）、各 u32 位域含义、dtype 分支（int8/fp16/fp32 是否共用 `convSplitHW`，静态字符串中未见 int8/conv 专门分支提示）、tiling 具体公式与 `sub_58e4b8` 中 action 字段含义。证据：`artifacts/xnnl/disasm/xnnlConvCreateGraph.txt`、`artifacts/xnnl/disasm/conv_planner_0x58df00.txt`（0x58df00–0x58ff00，含 dwconv 分支与 dwconv.cpp 日志）。继续方向：反汇编 `sub_587bf4`/`sub_588950`/`sub_588fc8`/`sub_58d13c` 并对照 `convSplitHW` 内核 `.k_text` 的参数偏移读取；`xnnlConvGetDataReorderSize`/`xnnlConvDataReorder`（0x58a300/0x58a6a8）也提示权重需要重排。

### 3.2 Activation/一元路径（以 xnnlActivationCreateGraph 为例，证据：0x5f93b4–0x5f9ab0 反汇编）

入口布局：`ctx`（d8 B，sp 基址）`+0=handle,+8=sub,+0x10=l2b(w2),+0x18=outDesc,+0x20=outPtr,+0x28=inDesc,+0x30=inPtr,+0x38=unaryType,+0x3c=lastFlag&1`，全局 id 计数器 `[0x848038]++` 后调 `sub_5f7b6c(ctx)` 校验，然后 `sub_5f8050(ctx)` 选内核名与算 tiling，`sub_5f8730(ctx)` 打印调试（非提交），最后经内部提交路径（`sub_576df0`→`MIBoxTmaLsArgsInit`，wrapper+0x128）打包参数并 `AddKernelNode`。

内核名选择（`sub_5f8050`，@0x5f8050–0x5f8430）：
```
name = "unary" + unary_name_table[unaryType] + suffix
dtype = inDesc->dtype   // [inDesc+0x10]
suffix = "Float" if dtype==0 else (lastFlag==1 ? "HalfHighPrecision" : "Half")
// unary_name_table @0x844e20 (20 项):
// 0 SILU, 1 GELU, 2 LeakyRELU, 3 MISH, 4 RELU, 5 RELU6, 6 SIGMOID, 7 SOFTPLUS,
// 8 TANH, 9 ABS, 10 ATAN, 11 COS, 12 ERF, 13 EXP, 14 LOG, 15 NEG, 16 RSQRT,
// 17 SIGN, 18 SIN, 19 SQRT
```
（对照 o3 实测枚举值：act 0=SWISH,1=GELU,2=LEAKY,4=RELU,5=RELU6,6=SIGMOID,8=TANH，与本表完全吻合；注意 o3 枚举的 "SWISH" 即本表 SILU 位置 0。）

tiling 伪代码（Float 分支；`numel = ctx+0x6c`）：
```
thdblkDim[0] = 4                    // Half 分支为 2 (sub_5f8448)
tiles = ceil(numel / 4096)
limit = ((l2b >> 1) & 0x7fff0000) >> 13     // = ((l2b>>17)&0x7fff) << 3
blk   = ((l2b >> 1) & 0x7fff0000) >> 14     // = ((l2b>>17)&0x7fff) << 2
if tiles <= limit:
    if tiles == 1: subgrid = 1, grid[0]=1, grid[1]=1
    else:  subgrid = 2, grid[0]=tiles>>1, grid[1]=tiles&1, grid[2]=tiles-(tiles>>1)
else:
    q, rem = divmod(tiles, blk)
    if rem: grid[0]=1, subgrid=ceil(tiles/blk), grid[2]=rem
    else:   subgrid=q, grid[0]=0
ctx+0xc4 = tiles; ctx+0xc8 = {1,1}; ctx+0xd0 = 0x20000
```
（字段偏移：ctx+0x98 存 thdblkDim[3]? 实测写入 +0x98/+0x9c/+0xa0 三个块大小；打印结构确认 ctx+0x98=thdblkDim、ctx+0xa4=gridDim、ctx+0xb0=sharedMemBytes、ctx+0x80=name std::string（`sub_5f8730`）。具体写到 midaKernelNodeParams 的映射：`sub_5f8584` 是实际提交 stub，校验 `w2∈{2,4}` 后调 `sub_576df0`（wrapper 0x848c58、ctx，栈上大量参数）；参数列表与 `midaKernelNodeParams{dispatchDim@0,thdblkDim@0xc,baseThdblkId@0x18,gridDim@0x24,sharedMemBytes@0x30,func@0x38,params@0x40,subGridId@0x48,gridId@0x4c,interleave@0x50,traversal@0x54}`（0x58 B）吻合，另 `KernelPara` 内部结构见 §1.3。）

### 3.3 Pad / Concat / GridSample / Quantize / Transpose 要点

- **Pad**（xnnlPadCreateGraph @0x5ddb50）：先校验（sub_5dc984），再按 inDesc dtype 选 `padFloat`/`padHalf` 写入 `ctx+0x80`（std::string）；tiling 用 **ctx+0x6c/+0x70/+0x74 = outputDesc dims[1..3]**，块大小取 2 的幂且满足 `blk3 ≤ 128`、`2*blk3*blk2 ≤ 511`、`2*blk3*blk2*blk1 ≤ 511`，并受各维尺寸限制；gridDim = 各维 `ceil(dim/blk)`（ctx+0x9c/+0xa0/+0xa4），ctx+0xac=0（sharedMem?），然后调 `sub_5dd348`（builder，0x5dd348–0x5ddb50）：构建 0xe0 B 的参数/描述符对象（多个指针槽 + 双精度字段来自 rodata 0x45000 附近），最终经 `sub_5765d8`（midaModuleGetFunction 包装）取函数句柄，`sub_5755d8` 或 `sub_5762b8` 提交节点；失败日志 pad.cpp:0x104/0x114/0x119。**pad 参数块的具体 15 个值语义未逐项解析（WIP）**。
- **Concat**（xnnlConcatCreateGraph @0x5858b4）：12 个寄存器/栈参（见 §2.3）；ctx+0x110=0x20000、+0x8c=4、+0x9c=-1 初值；调用 `sub_57c880`（校验，读 ctx+0x114、ctx+0x10）、`sub_57db34`（布局/选择，读 ctx+0x48(n)、ctx+0x114、ctx+0x110；写 ctx+0x9c=axis?）、`sub_584b94`（计划器：根据 n、dtype、对齐等决定使用 `concatFloat_normal`（8 参，无 TMA，dsmem 0）还是 5 个 TMA 变体（9 参，dsmem 128 KB，gridDimEn 7/3/1/0）；含 `concatFloat_normal` 字符串 @0x584d30）；失败日志 concat.cpp:0x5e8–0x5ed；析构 `sub_585cb4`。
  - **axis 已确证 = w2（ctx+0x10）**：`sub_57c880` @0x57ca0c–0x57caa4：`rank = outDesc->rank`（`[x8+8]`），`axis = ctx+0x10`；`axis >= rank` 报错（行 0x37，字符串 @0x3b000+0xaf）、`axis < -rank` 报错（行 0x38，@0x1d000+0xc4a），负轴归一化 `axis += rank` 后写回 ctx+0x10；随后检查除 axis 外各输入 dims 相等。
  - 尾参 arg8（ctx+0x114）被 `sub_57c880` 检查 `unsigned <= 0x800000`（8 MiB，超出报行 0x36），`sub_57db34` 复制到 ctx+0x9c 供 planner 使用；具体语义（buffer/quant）待确认。
- **GridSample**（xnnlGridSampleCreateGraph @0x5a3b0c，0x4120 B 超大函数）：描述符 `xnnlCreateGridSampleDescriptor` 0xC B，`xnnlSetGridSampleDescriptor(desc, w1→+0, w2→+8, w3→+4)`；内核名分支：`gridSampleFloat`/`gridSampleHalf`（VA 0x5a48c0 引用）、`gridSampleTmaAlignLinearZerosFloat`、`gridSampleTmaGridOutputFloat`（0x5a5028/0x5a5d5c 引用）、`gridSampleTmaGridOutputFloat_Cx`；gridSampleFloat 的 stack=0x2f0000（约 2.9 MB），TMA 变体 dsmem=128 KB。**参数 24/26 项，具体语义未解析（WIP）**。
- **Quantize**（xnnlQuantizeCreateGraph @0x5e06c4）：o3 DWARF 给出 14 参原型 `(handle, sub, int32 x3, desc/ptr x4 对, uint32)`；本机内核为 quant.mida 的 36 个（PerLayer 6 参、PerChannel/PerGroup 10 参）与 quant_kernel.mida 的 16 个 `Quant_In*_Scale*_Out*_Gen`（9 参，128 KB shared mem，stack 0x8000）。均为 u32/u64 混合，推测包含 scale/zp 指针与形状/stride；未逐项解析（WIP）。
- **Transpose**（xnnlTransposeCreateGraph @0x5f6374，0x93c B）：内核 7 个：`Transpose1Byte/2Bytes/4Bytes` 与 `TransposeSC_1728x8x80_1Byte/_2Bytes`、`TransposeSC_432x8x160_1Byte/_2Bytes`（9 参，128 KB，无栈）。**可用于 FSR4 的上采样/维度重排（与 pad/crop 组合）**。

### 3.4 与 `xnpu_api.c` 的 `xnpu_node_params` 对照

- `artifacts/mac/npu/xnpu_api.c` 的调用方式：加载 `libxnnl.so`（hx）与 `libxnumd.so`（hn），用 `hn` 的 `mida*` 创建 device/subgraph/kernel 节点，再用 `midaKernelNodeParams + midaKernelParams{data@0,size@8,type@0xc}` 填参（16 B 结构），其中每个参数的 `size`/`type` 来自内核 `.k_arg` 解码；`Msg`/`Setting` 结构与 `midaKernelNodeParams`（0x58 B）与 xnumd `NodeParams::PrintInfo` 一致。
- 自行生成 mida 图时，按 §1.3–1.4 的 `.k_arg` 表填参数即可：每个内核由 N 个参数（u64 指针/标量、u32 标量、u16 等）组成；`midaKernelParams.type`：0 = 值内联/直接拷贝、1 = struct（分配+memcpy，>8B 时用来传大结构如 TMA descriptor）。由于 `xnpu_api` 设备端验证过 `gridSampleFloat`/`frameInterpolationFloat`/`DemoAddKernel` 的调用，其参数顺序与 `.k_arg` 顺序一致。
- **关键限制**：`.k_arg` 只给出每个参数的大小/模式，**不给出语义**。对 conv/dwconv/pad/concat/gridsample 等需要从 libxnnl 对应层的参数打包代码（§3.1–3.3）或从 kernel 反汇编（每 kernel ELF `.k_text` 可用同样工具 dump）反推字段；kernel 结构体参数（type=1）的布局必须与 xnumd 的 struct 打包一致。

---

## 4. 库线索、执行路径与所需 ROM 库

- **libxnnl.so 只是"图构建+内核选择+参数打包"库**：导出 `xnnl*`（188 个），字符串含 `vendor/xring/ai/xnnl/bellv100/src/...`（如 layers/conv.cpp、layers/pad.cpp、layers/concat.cpp、layers/unary.cpp、models/aigc/unet/*.cpp、utils/xnnlUmdWrapper.cpp），不含任何 mida 符号导入；所有执行/设备操作在 `libxnumd.so`（`npu::umd::*`、`mida*`/`MIBox*` 导出）。
- **执行链**：上层 runtime（未在素材中）→ `xnnlCreate(&h, midaDevice_t)` → `midaSubgraphCreate` → `xnnl*CreateGraph(..., sub, ...)` → `midaSubgraphInstantiate` → `midaStreamLaunchSubgraph`/`midaStreamSynchronize`。`libxnumd.so` 本身需要设备驱动（/dev 节点、固件/ELF 加载）才能构建真实 midaDevice。
- **结构体/命名线索**：`xnnlKernelInfo`（`xnnlCreateKernelInfo`/`xnnlGetKernelInfo` 0x40 B 对象，字段见 §2.3）、`xnnlCreateEpilogueParams`（0x38 B）、wrapper 的 `midaSubgraphAddKernelNode` 等槽位、`MIBoxTmaLsArgsInit`/`MIBoxConvArgsInit` 等参数打包器——它们就是 libxnnl 与 libxnumd 之间的边界。`libxnnl` 内无 `xnnlGraphNode` 导出，图节点由 `mida` 侧的不透明节点类型承载（kernel node/immediate buffer/TMA 描述符）。
- **需要在 ROM 中找的库**：`libxnumd.so`（本机已有，1 MB，xnumd=XRing NPU UMD）、`libxnnl.so`（已有）、以及 o3 机同类的 `libxnlm.so`/libnpu 上层库（o3-experiments 从其 libxnlm 的 DWARF 拿到公开头；功能上相当于更高层的 op 库，可能含 `xnnl*` 的 wrapper 与 input/output 管线）、可能的 firmware/`libnpu` 驱动用户态、以及 `libmida` 若拆分（本机 mida 在 libxnumd 中）。没有 `midaDevice_t` 创建/stream 的实现，xnnl 图 API 无法真正下发；ROM 中至少还要 `libxnumd.so` 对应的驱动服务/固件（`.mida` ELF 已内嵌于 libxnnl，firmware 可能在内核驱动里）。

---

## 5. FSR4 所需的 16 通道 U-Net 支持评估

FSR4 的 U-Net 需要算子：conv（3x3/1x1，int8/fp16，含 16 通道）、add/residual、concat、slice、pad、upsample（nearest/bilinear 2x）、activation（relu/silu 等）、transpose/reshape、可能还有 gridSample。

| 需求 | 内嵌内核 | 主机 API | 状态 |
|---|---|---|---|
| Conv 3x3/1x1（含 int8/fp16，16ch） | `conv.mida`: 仅 `convSplitHW`（20 参，TMA，dsmem 128） | `xnnlConvCreateGraph`/convDesc（12 参，未完全解出） | 内核存在但只有一个变体；是否支持 int8/16 通道需看 conv.cpp 的 dtype/权重布局分支（WIP）；**不能仅凭内核表确认** |
| Depthwise conv（U-Net 可能不需要） | dwconv.mida: `dwConvGeneral`(19 参,非 TMA) + 3 个 `dwConvOptiK1x1*`(29 参,TMA) | **由 `xnnlConvCreateGraph` 内部 dwconv.cpp 分支处理**（`sub_58e308`：1x1 stride1 C≤128→C128，C>128→C256，stride≠1→Stride2，其余 dwConvGeneral；无独立 dwconv 导出） | 存在主机入口，已定位选择逻辑 |
| Add / residual | `demo_add_kernel.mida`: DemoAddKernel（6 参，TMA） | `xnnlDemoAddCreateKernel`（导出，参数 15 个，3 组 tensor） | 存在；另有 `xnnlAdd*KernelNode` 系列（量化/融合用的内核节点 API） |
| Activation | unary.mida 57 个（SILU/GELU/RELU/RELU6/SIGMOID/TANH/ABS/… × Float/Half/HalfHighPrecision） | `xnnlActivationCreateGraph`/`xnnlMathCreateGraph`（out-first） | 完整；这是最易走通的算子（参数打包/stub 已定位） |
| Pad | pad.mida: padFloat/padHalf（15 参，无 TMA） | `xnnlPadCreateGraph`（in-first）+ `xnnlCreatePadDescriptor/SetPadDescriptor` | 存在；pads/axes 顺序与 dtype 需按 §2.5 使用（NHWC 4 维，nAxes≤4） |
| Concat | concat.mida: concatFloat_normal（8 参）+ 5 个 TMA 变体（9 参） | `xnnlConcatCreateGraph`（签名/axis 参数位置待确证） | 存在，但 axis 参数位未确证，且内核名为 Float（fp16 是否支持？o3 的 concat 实测失败过） |
| Slice / crop | crop.mida 14 个 `cropKernel*` | `xnnlCropCreateKernel`/`xnnlGetCropKernelInfo`（导出；参数化内核 API） | 存在；但导出为 "CreateKernel" 而非 "CreateGraph"，可能直接生成 kernel 节点/描述符，需进一步逆向 |
| Upsample 2x | **无专用内核**（无 resize/upsample/interpolate ELF） | 无 | **缺失**；可行替代：`Transpose1/2/4Byte`（维度重排）+ `padFloat`（zero pad 后）+ 必要时 `gridSample*`（有 4 个内核，支持双线性/网格采样，但 gridSampleFloat 需 0x2f0000 栈/dsmem，TMA 变体需 128KB dsmem）；或利用 transpose+reshape 实现 nearest-2x（对 NCHW 广播式重复需要多个 kernel 组合） |
| Transpose / reshape | transpose.mida 7 个（9 参） | `xnnlTransposeCreateGraph` | 存在 |
| Quantize/Dequant | quant.mida 36 个 + quant_kernel.mida 16 个 | `xnnlQuantizeCreateGraph` + `xnnlSetTensorDescriptorQuantParam` | 存在；int8 路径可用量化 tensor + conv？conv 的 int8 支持仍待确认 |
| 其他 | rotate/rotate90（可用于 90° 旋转上采样不适合）、pooling（max/avg pool）、scatter_nd、group_norm/layernorm/rmsnorm/softmax（U-Net 不一定需要） | 对应导出 | 备用 |

结论：**大多数算子内核都存在，但以下三项是主要缺口/风险**：
1. **Conv int8 + 16 通道支持性未证**：只有一个 `convSplitHW` 内核，20 个参数（5×u64 指针 + 15×u32 标量），分布于 conv.mida；libxnnl 中有 `xnnlConvDataReorder`/`xnnlConvGetDataReorderSize`（0x58a6a8/0x58a300），说明 conv 权重可能需要重排（weight reorder）与特定布局；int8 权重/scale 可能依赖 conv descriptor + quant 字段。**必须继续反汇编 conv.cpp 的 dtype 分支与参数打包（下一步工作）**。
2. **没有原生 upsample 内核**：需要 kernel 组合（transpose + pad + 可能的 gridSample）或新增/复用 FSR4 自身的 barycentric 路径（如果 U-Net 的重采样能改写为 conv/transpose 形式）。
3. **缺上层 runtime**：xnnl 图 API 只能往 midaSubgraph 加节点，需要 libxnumd 的 device/subgraph/launch；或自行构造 mida kernel 节点（`xnpu_api.c` 的路线）。

---

## 6. 可执行路径建议

**路径 A（推荐先试）：复用 libxnnl 图 API + libxnumd 薄 driver**
- 在 Android 侧用 `dlopen("libxnnl.so")`（需保证其 `dlopen("libxnumd.so")` 可加载，把 libxnumd.so 放到库搜索路径或 `LD_LIBRARY_PATH`）。
- 用 libxnumd 的导出 API 创建 `midaDevice_t`（参考 `libxnumd.so` 的 `midaDevice*` 导出与 `xnpu_api.c` 的 device 初始化），`midaSubgraphCreate` 建子图，逐个调用 xnnl 图 API（按本报告 §2.3 的本机签名，注意 unary out-first / pad in-first 差异），再 `midaSubgraphInstantiate` + stream launch。
- 优点：内核选择、tiling、参数打包由 xnnl 官方代码完成；activation 等算子已被 o3 实测可用（act 枚举一致）。
- 风险：conv/concat 的参数/权重布局需要先用小形状在设备上试探；xnnl handle 初始化会加载全部 65 个内嵌 ELF（`xnnlCreate` 时做，需耗时与内存）；o3 那台机的 libxnlm 行为不一定完全等于本机 libxnnl。

**路径 B：自建 mida 图（按内核 ABI + xnpu_api.c 方式）**
- 直接从 libxnnl 提取内嵌 kernel ELF（已有解析），在设备上经 `midaModuleLoadData` 加载；用 `midaKernelNodeParams` + `midaKernelParams{data,size,type}` 按 `.k_arg` 表填参；tiling/参数值需从 §3 的 xnnl 代码移植或做模板。
- 优点：不依赖 xnnl 的 handle/子图构建代码，完全可控，可只加载所需内核模块（省内存/启动时间）；与 `xnpu_api.c` 已验证模式一致。
- 缺点：每个内核的参数语义需要逆向（conv/pad/concat/gridsample 等），前期工作量大；风险集中在 tiling/sharedMem/TMA descriptor 的正确性。

**路径 C：把 xnnl 图 API 当作"离线参数生成器"**
- 在 PC 上模拟/反汇编 xnnl 的 tiling 与参数打包（或写一个 arm64 模拟器跑图 API 的非设备路径，但 `xnnlCreate` 需要 midaDevice 传参、会调 dlsym；可 stub 掉 wrapper 的 mida 函数截获 `midaSubgraphAddKernelNode` 的参数）——这对理解 conv 参数最有效，但不直接产出设备可执行程序。
- 建议在设备侧正式落地时用 A，必要时用 B 对个别算子（如 conv）兜底。

**建议下一步（按优先级）**
1. 完成 conv.cpp 计划器（`sub_58d13c`/`sub_58e4b8`/`0x586910`/`0x588aec`）反汇编：确定 convDesc 字段语义、权重/偏置/scale 指针位置、int8/fp16 分支、convSplitHW 的 20 个参数布局；顺带从 `convSplitHW` 内核反汇编（`.k_text`）交叉验证参数读取偏移。
2. 用 o3 设备实测数据或本机反汇编确认 concat `w2` vs `arg8` 的 axis/quant 语义、pad 的 pads/axes 排列与 dtype 选择；gridsample 参数语义。
3. 验证自建 mida 路径（`xnpu_api.c` 的 `DemoAddKernel` 模式）在 16 通道小卷积上的可用性；若无 int8 conv，考虑 fp16 conv + quant/dequant 或走 FSR4 自身的 int8 路径。
4. 检查 ROM 中是否存在 `libxnumd.so` 的替代/更高层库（`libxnlm.so` 等）以补齐 device/stream 初始化。

---

## 7. 交付物与脚本

- `tools/kernel_abi.py`：可复用 ABI 解码模块。函数：`load_kernel(path)`（解析 `.k_abi`/`.k_info`/`.k_arg` 及符号名）、`decode_module`、`main`。CLI：`python3 tools/kernel_abi.py <elf> [--kernel NAME] [--brief] [--json]`；`--all`/`--dir` 扫描全部；输出资源/控制/模式/栈/grid/cache/逐参数表。
- `tools/aarch64.py`：capstone 反汇编辅助（VA→指令、字符串/xref 扫描、PLT/符号标注）。
- `artifacts/xnnl/`：`kernel_abi_all.json`（全量解码）、`kernel_abi_table.tsv`、`key_kernels_abi.md`、`modules_summary.md`、`xnnl_exports_addr.txt`、`dynsyms.pkl`，`disasm/` 下为关键函数反汇编（libxnnl 的 xnnl* 图 API、libxnumd 的 ModuleImpl::Load/PrintInfo/PrepareKernel/KernelPara 等、MIBoxUArgsInit）。
- `notes/xnnl-graph-api.md`：图 API/描述符布局/WIP 细节（与本报告互补）。
- 本报告 `notes/xnnl-reverse.md`。

### 关键证据文件索引
- `artifacts/xnnl/xnumd_ModuleImpl_Load.txt`（.k_abi/.k_info 解析）
- `artifacts/xnnl/xnumd_IBCommand_PrepareKernel.txt`（.k_arg 打包）
- `artifacts/xnnl/disasm/xnumd_KernelImpl_PrintInfo.txt`（字段语义/位域名）
- `artifacts/xnnl/xnumd_KernelImpl_ParamsCheck.txt`（参数大小/资源校验）
- `artifacts/xnnl/disasm/xnnlCreate.txt`、`xnnlCreateTensorDescriptor.txt`、`xnnlSetTensorDescriptor.txt`
- `artifacts/xnnl/disasm/xnnlActivationCreateGraph.txt`、`sub_5f7b6c_unary_validate.txt`、`sub_5f8050.txt`、`sub_5f8730.txt`
- `artifacts/xnnl/disasm/xnnlPadCreateGraph.txt`、`sub_5dc984_pad_validate.txt`、`sub_5dd348_pad_build.txt`
- `artifacts/xnnl/disasm/xnnlConcatCreateGraph.txt`、`sub_57c880_concat.txt`、`sub_57db34_concat.txt`、`sub_584b94_concat.txt`
- `artifacts/xnnl/disasm/xnnlConvCreateGraph.txt`、`sub_577000_dlsym_table.txt`、`xnnlQuantizeCreateGraph.txt`、`xnnlTransposeCreateGraph.txt`、`xnnlGridSampleCreateGraph.txt`
- `artifacts/mac-analysis/kernels_list.md`、`artifacts/mac-analysis/kernels/elf*.elf`
