# xnnl 图 API 逆向（WIP，2026-12-16）

> 对象：`artifacts/mac/npu/libxnnl.so`（AArch64 ELF，8,716,144 B，stripped，181 xnnl* 导出 / 共 188 个定义导出）。
> 对照：`artifacts/web/npu/o3-experiments` 的 `libxnlm.so`（9,278,376 B，821 xnnl 导出，带 DWARF），**不是同一构建**：
> - 本机 `xnnlCreateTensorDescriptor` 分配 0x80 B、`xnnlTensorDescriptor` 字段见下；o3-experiments DWARF 记录 `xnnlTensorDescriptor` 大小 0xa0。
> - 更正（2026-12-16 真机 ops-probe2 实测）：设备 `libxnnl.so` 的 `xnnlActivationCreateGraph(h,sub,l2b,inDesc,inPtr,outDesc,outPtr,unary,last)` 为 **in-first**（out-first 不写输出，旧 probe 因此全 0xCD）。下列 §1.4 的反汇编参数顺序记录作废，以实测签名为准（详见 notes/xnnl-ops-probe2.md）。
> - 本机 libxnnl 通过 `dlopen("libxnumd.so")`（字符串 VA 0x3490b）解析 mida* 与 MIBox* 符号，导入表只有 libc/libc++/libm/libdl/liblog，**不 import 任何 mida 符号**。

## 1. 调用约定与对象布局（已证实）

### 1.1 xnnlCreateTensorDescriptor / xnnlSetTensorDescriptor
- `xnnlCreateTensorDescriptor(xnnlTensorDescriptor_t* out)` @0x570ef0：`operator new(0x80)`，清零，要求 `*out==nullptr`。
- `xnnlSetTensorDescriptor(desc, const int* dims, uint rank, layout w3, dtype w4, memloc w5, const std::string& x6)` @0x570ff8：
  - `[desc+0x00]=dims`（不拷贝，仅保存指针）
  - `[desc+0x08]=rank`；`[desc+0x0c]=layout`；`[desc+0x10]=dtype`；`[desc+0x14]=memloc`
  - dtype→元素字节数：由 0x849708 表（每项 float @+0x14）查得；`bytes = (double)(∏ int32 dims) * dtype_size`，位模式存 `[desc+0x18]`（f64）；rank==0 时乘积=1。
  - `[desc+0x20]` = std::string 拷贝（SSO，24 B；overall `0x20+0x18=0x38`，但对象 0x80 含额外 quant/box 字段）。
- `xnnlGetTensorBytes(desc, uint64_t* out)` @0x5713e4：直接返回 `[desc+0x18]`。
- dtype/layout 枚举（o3 DWARF 与本机校验一致）：layout LINEAR=0,NCHW=1,NHWC=2,NHSWC=3,SWIZZLE=4；dtype FLOAT=0,HALF=1,INT4=2,UINT4=3,INT8=4,UINT8=5,INT16=6,UINT16=7,INT32=8,UINT32=9,INT64=10；memloc DDR=0,L2B=1。
- 其他 setter：`xnnlSetTensorDescriptorQuantParam` @0x57116c（desc, bool isPerChn, bool isAsym, scale*, zp*, dtype, dtype）、`xnnlSetTensorDescriptorGroupwiseParam` @0x571214（desc, uint groupSize, scale*）、`xnnlSetTensorDescriptorBoxInfo` @0x571314。

### 1.2 xnnlCreate/destroy
- `xnnlCreate(xnnlHandle_t* out, midaDevice_t dev)` @0x564c54：分配 0x48 B handle；`[+0x40]=1.0f`；枚举内嵌 ELF（`xnnlGetDiscreteElfCount/Name/Size/Data` @0x83ea2c/0x83ec78/0x83eb98/0x83eab8），逐个经 UMD wrapper `midaModuleLoadData`（slot +0x108）加载；日志 `"Created handle with %u discrete ELF modules"`；模块列表在 `[+0x30]`。
- `xnnlDestroy` @0x565438 释放。

### 1.3 图 API 的返回/提交机制（重要）
- 所有 `xnnl*CreateGraph(handle, midaSubgraph_t sub, ...)` **不是**返回自建节点描述符，而是：
  1. 在栈上构造本算子 ctx（清零）；
  2. 校验（`handle_==nullptr` 等字符串）；
  3. 选择内嵌 ELF 中的内核名（如 `unaryRELUFloat`），计算 tiling（thdblkDim/gridDim/sharedMem…）；
  4. 通过 UMD wrapper 调 `midaSubgraphAddKernelNode`（wrapper slot +0x20）把 KernelNode 追加进调用者传入的 `midaSubgraph_t`；
  5. 返回 xnnlStatus（0=成功）。
- 参数打包用 libxnumd 导出的 MIBox 辅助函数（xnnl wrapper 懒解析表，见 §4），如 `MIBoxTmaLsArgsInit`、`MIBoxConvArgsInit`、`MIBoxMatmulArgsInit`、`MIBoxEwArgsInit`、`MIBoxSdpArgsInit`。
- 因此执行由调用者负责：`midaSubgraphInstantiate` + `midaStreamLaunchSubgraph`/`midaSubgraphExec*`（libxnumd 导出）。上层 runtime 提供的就是 `midaDevice_t`、`midaSubgraph_t` 与 launch 循环；没有它们 xnnl 图 API 无法落地成可执行任务。

### 1.4 xnnlActivationCreateGraph / 一元族（**实测 in-first**；下方旧反汇编为 out-first 存疑）
- **实测签名**：`xnnlActivationCreateGraph(handle, sub, int l2b, xnnlTensorDescriptor_t inDesc, const void* inPtr, xnnlTensorDescriptor_t outDesc, void* outPtr, int unaryType, int lastFlag)`；f16/f32 可用，int8 rc=1；unary=4 RELU、9 ABS、15 NEG 等 512/512 逐位验证（notes/xnnl-ops-probe2.md）。
- 旧反汇编记录（参数顺序可能对应另一构建，勿照抄）：`xnnlActivationCreateGraph(handle, sub, int l2b, outDesc, outPtr, inDesc, inPtr, int unaryType, int lastFlag)` @0x5f93b4
  - 栈 ctx（0xd8 B）：+0=handle,+8=graph,+0x10=w2(l2b),+0x18=outDesc,+0x20=outPtr,+0x28=inDesc,+0x30=inPtr,+0x38=unaryType,+0x3c=lastFlag&1
  - 校验 sub_5f7b6c：`outputDesc_/output_/inputDesc_/input_` 非空；`unaryType <= 0x13`；inDesc rank≤6；input rank==output rank；逐维 dims 相等（无广播）；`[ctx+0x68]=rank`，`[ctx+0x6c]=numel`。
  - 名字 sub_5f8050：`"unary" + 名字表[unaryType] + ("Float" | "Half" | "HalfHighPrecision")`；dtype 取 **inputDesc**（`[inDesc+0x10]`）：0→Float，1→(lastFlag==1 ? HalfHighPrecision : Half)。名字表 @0x844e20：0 SILU,1 GELU,2 LeakyRELU,3 MISH,4 RELU,5 RELU6,6 SIGMOID,7 SOFTPLUS,8 TANH,9 ABS,10 ATAN,11 COS,12 ERF,13 EXP,14 LOG,15 NEG,16 RSQRT,17 SIGN,18 SIN,19 SQRT。
  - tiling（Float 分支）：thdblkDim[0]=4（Half 为 2）；tiles=ceil(numel/4096)；`limit = ((l2b>>1)&0x7fff0000)>>13`、`blk = ((l2b>>1)&0x7fff0000)>>14`；`tiles<=limit` 时 tiles==1→(1,1,1)，否则 `[+0x98]=2,[+0x8c]=tiles>>1,[+0x90]=tiles&1,[+0x94]=tiles-(tiles>>1)`（tiles 拆成 2 个 subgrid）；`tiles>limit` 时 `q=tiles/blk, rem=tiles%blk`，rem≠0→`[+0x90]=1,[+0x98]=ceil(tiles/blk),[+0x94]=rem`，rem=0→`[+0x98]=q,[+0x90]=0`；`[+0xc4]=tiles,[+0xc8]={1,1},[+0xd0]=0x20000`。
  - 节点输出结构（ctx 内偏移）：kernel 名 std::string @+0x80；thdblkDim[3] @+0x98；gridDim[3] @+0xa4；sharedMemBytes @+0xb0；其余打印字段见 sub_5f8730（`"TBhasResidue_: %d"` @+0x60、`lastTBElementNum_` @+0x64、`subgridL2BSize_` @+0x68、`subgridTBNum_` @+0x6c、`subgridHasTBResidue_` @+0x70、“subgrid…” 等）。
  - `xnnlMathCreateGraph` @0x5f9568：同 out-first 9 参；op map 表 @0x461e8=[10,11,12,13,14,16,18]（op 0..6），其余→0x13。
  - `xnnlAbsCreateGraph` @0x5f9738（unaryType=9）、`xnnlNegCreateGraph` @0x5f98e0（15）、`xnnlSignCreateGraph` @0x5f9a88（17）。
- 注意：`xnnlPadCreateGraph` 是 **in-first**（见 §1.5），与一元族相反。

### 1.5 xnnlPadCreateGraph / xnnlCreatePadDescriptor / xnnlSetPadDescriptor
- `xnnlPadCreateGraph(handle, sub, padDesc x2, inDesc x3, inPtr x4, outDesc x5, outPtr x6)` @0x5ddb50（7 参数，in-first）。
  - ctx（基址 sp+8）：+0=handle,+8=graph,+0x10=padDesc,+0x18=inDesc,+0x20=inPtr,+0x38=outDesc,+0x40=outPtr。
  - 校验 sub_5dc984 顺序：handle, graph, padDesc, outputDesc(+0x38), output(+0x40), inputDesc(+0x18), input(+0x20)；要求 in/out rank==4；`[padDesc+0]`(pads) 与 `[padDesc+0x10]`(axes) 非空；`[padDesc+0x18]`(nAxes)<5；`[padDesc+8]`(nPads) 与 2*nAxes 关联检查。
  - kernel 名：inputDesc dtype==0 → `padFloat`，否则 `padHalf`（0x5ddc14 引用 rodata 0x1cac3 / 0x425dd）。
- `xnnlCreatePadDescriptor(&desc)` @0x5dc848 分配 0x30 B。
- `xnnlSetPadDescriptor(desc, int* pads x1→+0x00, int nPads w2→+0x08, int* axes x3→+0x10, int nAxes w4→+0x18, x5→+0x20, w6→+0x28, w7→+0x2c)` @0x5dc8a4（8 参数）。字段含义（x5/w6/w7 对应 o3 shim 的 `nullptr, mode, vtype`）：+0x20=?, +0x28=mode（0=constant?）, +0x2c=vtype。
- 校验 `sub_5dc984` 对 pads/axes 的解析：`nAxes==0` 时把 `pads` 当 4 维默认各 (begin,end)，读取下标 0,2,4,6 和 8,10,12,14（共 16 int：4 维 × 2）；`nAxes>=1` 时逐轴读取 `axes[i]`（`w11`）与 pads 数组，`dim = (axis+4) mod 4`（支持负轴），把 pad 值写入内部数组；因此合理用法是 `pads = [begin_0,end_0, begin_1,end_1, ...]`（2*nAxes 个 int）、`axes = [axis_0, ...]`（nAxes 个 int），o3 shim 的 `(pads,2,axes,1,...)` 即单轴一对 (begin,end)。x5/w6/w7 的精确语义（mode/vtype）尚未从 builder 的 15 个内核参数映射中完全解出。

### 1.6 xnnlConcatCreateGraph
- 入口 `@0x5858b4`（0x400 B）：x0=handle, x1=graph, w2=int（存 ctx+0x10，待确认=axis 或其它）, x3=outDesc?（dtype 取 `[x3+0x10]`）, x4=outPtr?, x5=input 描述符指针数组, x6=input 数据指针数组, w7=n（输入数，用来拷贝 n*8 字节描述符数组）, arg8(stack)=尾部 int 标志。
  - ctx（sp+8）：+0=handle,+8=graph,+0x10=w2,+0x18=x3,+0x20=x4,+0x28..0x38=vector(拷贝 x5，n 项),+0x40=x6,+0x48=w7(n),+0x8c=4,+0x9c=-1,+0x110=0x20000,+0x114=arg8。
  - 调用 sub_57c880（校验1）、sub_57db34（校验/布局，写 +0x9c/+0x90 等）、sub_584b94（计划器，含 kernel 名 `concatFloat_normal` @0x584d30）；失败日志 concat.cpp:0x5e8/0x5eb/0x5ec/0x5ed；析构 sub_585cb4。**axis 究竟是 x2 还是 arg8 以及 fused-quant 支持待确认（WIP）**。
- 6 个内核：`concatFloat_normal`（8 参，dsmem 0）与 5 个 TMA 变体（9 参，dsmem 128 KB，grid flags 7/3/1/0）。
- **axis 已确认 = w2（第 3 个参数，ctx+0x10）**：`sub_57c880`（@0x57ca0c）：`rank = outDesc->rank`（`[x8+8]`），`axis = ctx+0x10`；`axis >= rank` 报错（concat.cpp:0x37 字符串 0x3b000+0xaf），`axis < -rank` 报错（concat.cpp:0x38 字符串 0x1d000+0xc4a），然后把负数归一化 `axis += rank`（`and w12,w9,w11,asr #31; add w11,w12,w11`）写回 ctx+0x10，并检查各输入 dims 在非 axis 维相等。
- 尾参 arg8（ctx+0x114）：`sub_57c880` 检查无符号 `arg8 <= 0x800000`（8 MiB，超出报 concat.cpp 行 0x36），`sub_57db34` 把它复制到 ctx+0x9c 并参与 planner 条件。推测为融合/中间 buffer 大小或 quant 相关参数，具体语义待确认。

### 1.7 xnnlConvCreateGraph
- @0x58ba2c（0x300 B 栈，ctx 基址 sp+0x48 起，~0x2a8 B），12 个参数（x0..x7 + 栈 x29+0x60..0x70；见函数头 `ldp x9,x27,[x29,#0x70]`、`[x29,#0x68]`、`[x29,#0x60]` 被保存）。从日志/结构看 x0=handle,x1=graph,x2=int,x3=convDesc,x4=输入描述符数组?（`[x4]->[+0xc]` 与 convDesc+0x28 比较 group 数）,x5,x6,x7,栈参数3个。
- convDesc（`xnnlCreateConvDescriptor` @0x586438 分配 0x38 B；`xnnlSetConvDescriptor(desc; x1→+0, x2→+8, x3→+0x10, x4→+0x18, x5→+0x20, w6→+0x28, w7→+0x2c, stack arg8→+0x30, stack arg9→+0x34)` @0x586494，10 参数）：+0 kernelSize 指针（`[desc+0]→[0]`）、+8 stride 指针、+0x10 pad、+0x18 dilation、+0x20 in/out channel 信息、+0x28=group（日志 `"convDesc, kernelSize:%d group:%d"` 读 `[x3+0x28]`）、+0x2c、+0x30、+0x34。**weight/bias/scale 布局与支持 dtype 待反汇编 conv.cpp 计划器确认（WIP）**。
- 流水线：`sub_58caa0`（校验）→ `sub_587bf4`（~190 insn，日志）→ `sub_588950`（调用 0x586910）→ `sub_588fc8`（419 insn，多次调 0x588aec）→ `sub_58d13c`（82 次调用，含 0x54c014 等）→ `sub_58e4b8`（调 0x5765d8 两次，解析内核函数句柄）→ `sub_58c048`（清理）。普通卷积内核名 `convSplitHW` 写入函数 0x586580 的 `ctx+0xa0`（字符串 @0x3b0e8，另在 0x590d28 被引用）。
- **同一入口也处理 depthwise conv**（dwconv.cpp 日志 `@0x2ba6b`）：`sub_58e4b8` 的 dwconv 分支（@0x58e308，日志 `[%d] action=%d tileH=%d tileW=%d dataSize=%d subgridSize=%d ddrVa=%d`，行 dwconv.cpp:0x19f，action 记录 0x78 B/项，`subgridInfos_` vector 在 ctx+0x278/+0x280/+0x288）：`C = ctx+0x1e8`, `stride = ctx+0x1ec`；若 `stride == 1`，`C < 0x81 (129)` → `dwConvOptiK1x1C128` 否则 `dwConvOptiK1x1C256`；若 `stride != 1` → `dwConvOptiK1x1Stride2`；否则 `dwConvGeneral`。即 1x1 stride1 且 C≤128 / >128 分别走 C128/C256，stride≠1 走 Stride2，其余通用。
- **12 个参数与 ctx 映射**（、`artifacts/xnnl/disasm/xnnlConvCreateGraph.txt`）：x29+0x60..0x78 = arg8..arg11；ctx（sp+0x48 基址）：+0x08=handle(x0)，+0x10=sub(x1)，+0x18=w2(l2b)，+0x20=convDesc(x3)，+0x28=x4，+0x30=x5，+0x38=x6，+0x40=x7，+0x48=arg8，+0x50=arg9，+0x58=arg10，+0x60=arg11；+0x00 为内部对象 vtable（`*(0x845d60)+0x10`），+0x68 起被清零（0x290 B），+0x180 子结构 0x80 B 清零，+0x1f8=0、+0x200=1.0f、+0x208=0x800000（8 MiB）。x3=convDesc、x4 指向某结构（其 `[x4]->[+0xc]` 在 group≥2 时被要求等于 group）；x5..x7/arg8..arg11 中哪些是 input/weight/bias/scale/output 尚未逐一确认。
- convDesc 的校验字符串（rodata）：`(convDesc_->kernelSize[0] < 1) || (convDesc_->kernelSize[0] > 8)`@0x2b9c6、`convDesc_->kernelSize[id] != convDesc_->kernelSize[0]`@0x3c65a、`convDesc_->kernelSize[id] != weightDesc_->shape[id + 1]`@0x2d2d5（xref 0x587eb4/0x5883b4/0x5883b4，位于 conv.cpp 校验函数 0x587bf4 区间），可见 conv 要求方形 kernel（1..8）、weight shape 与 kernelSize 匹配；`convDesc_->kernelSize[0] != 3` 字符串也存在（0x2565b，可能用于某特定分支/报错）——**没有发现显式 int8/fp16 dtype 分支字符串**，conv 的 dtype 支持需看 0x587bf4/0x588950 中对 tensor dtype 的读取（未完成）。
- 内嵌 conv.mida 只有唯一内核 `convSplitHW`（20 参数：arg0-4 u64，arg5-19 u32；resource sreg=44,vreg=3,dsmem=128；grid flags=0；TMA ld/st=1）。

## 2. 65 个内嵌内核的 ABI 解码（摘要，详见 notes/xnnl-reverse.md）
- `.k_abi`(12 B) = 3×u32：word0→KernelResource（sreg bits0-7, vreg bits8-16, dsmem bits17-27）；word1→KernelControl（9 个 bitfield）；word2→KernelMode（mode0 bits0-2, mode1 bits3-4, mode2 bits5-10, mode3 bits11-18，恒值 0x18⇒mode1=3）。
- `.k_info`(12 B)=3×u32：word0→StackSize（xnumd 加载时按 512 上取整）；word1→GridDimEn bitmask（bits0-2 gridDimEn, bits3-5 dispatchDimEn, bits6-8 baseThdblkIdEn, bit9 printBufEn）；word2→KernelCacheInfo（bit0 tma_ld_en, bit1 tma_st_en, bits2-9 ldkp_*, bits10-16 stkp_*）。
- `.k_arg`(2 B × N)：每参数 u16，bits0-7=mem-mode 时参数区字节偏移/4 或 inline slot；bits8-11=dtype(0:1B,1:2B,2:4B,3:8B)；bits12-15=mode（0=inline IB 立即数，1=内存参数区）。参数个数 N = `.k_arg` 长度/2；已核对：gridSampleFloat=24、frameInterpolationFloat=31、DemoAddKernel=6，与 xnpu_api.c 一致。
- 65 ELF 共 686 内核；关键 FSR4 内核：
  - `conv.mida`：`convSplitHW` n=20 (5×u64+15×u32)，dsmem=128，TMA。
  - `dwconv.mida`：`dwConvGeneral` n=19 (4×u64+15×u32, dsmem=0) + `dwConvOptiK1x1C128/256/Stride2` n=29（dsmem=128,TMA）。
  - `pad.mida`：`padFloat`/`padHalf` n=15（2×u64+12×u32+u16/u32），dsmem=0。
  - `concat.mida`：`concatFloat_normal` n=8，+5 个 TMA 变体 n=9（dsmem=128）。
  - `unary.mida`：20 ops×{Float,Half,HalfHighPrecision} 共 57 个可见内核（表中 58 行含重复? 实际 57），n=4（q,q,w,w），dsmem=128，TMA。
  - `demo_add_kernel.mida`：DemoAddKernel n=6（3×u64+3×u32），dsmem=128。
  - `quant.mida`：PerLayer n=6、PerChannel/PerGroup n=10，stack=0x8000。
  - `quant_kernel.mida`：`Quant_In{float,half}_Scale{float,half}_Out{int8,uint8,int16,uint16}_Gen` n=9，dsmem=128，stack=0x8000。
  - `transpose.mida`：Transpose1Byte/2Bytes/4Bytes + 4 个 SC 特化，n=9，dsmem=128，stack=0。
  - `gridsample.mida`：gridSampleFloat/Half n=24（stack=0x2f0000，非 TMA）+ TMA 变体 n=24/26（dsmem=128）。
  - `demo_add_kernel` 与 unary 的 kernel 名带 `Float/Half/HalfHighPrecision` 后缀说明 fp16/fp32 模板。

## 3. FSR4 16 通道 U-Net 可行性（初步）
- 需要：conv（3x3/1x1 等，含 16 通道 int8/fp16）、add/residual、concat、slice/crop、pad、upsample/transpose、activation。
- 内嵌内核里：conv/dwconv/quant/unary/transpose/pad/concat/crop/rotate 等都有；但 `conv.mida` 仅 1 个通用 `convSplitHW`，是否支持 16-channel int8 需要看 convSplitHW 参数/tiling 与 conv.cpp 的 dtype 分支（WIP）；无独立 upsample 内核，需用 transpose+pad 或 gridsample/crop 组合实现；无显式 slice 内核，可用 crop（crop.mida 14 个 cropKernel*）。
- 主机侧：可通过 libxnnl 图 API（需 libxnumd 的 midaDevice+midaSubgraph+launch）或自行按内核 .k_arg 表 + MIBox 参数打包规则直接构造 mida KernelNodeParams（离线生成 mida 图）。后者不依赖 xnnl 的内部模块加载/句柄，但需要知道每个内核参数语义与 tiling。

## 4. xnnl UMD wrapper 函数表（libxnnl 懒解析 dlsym；wrapper 对象布局）
`xnnlUmdWrapper.cpp`（VA 0x3de6b）；初始化在 0x577c6c 起（单例初始化函数），用 `dlopen("libxnumd.so")` + dlsym 填充函数指针表：
- +0x10 midaSubgraphCreate, +0x18 midaSubgraphDestroy, +0x20 midaSubgraphAddKernelNode, +0x28 AddLayerDumpNode, +0x30 AddL2bAllocNode, +0x38 AddL2bFreeNode, +0x40 AddL2bReadNode, +0x48 AddL2bWriteNode, +0x50 ExecL2BReadNodeSetParams, +0x58 ExecL2BWriteNodeSetParams, +0x60 ExecKernelNodeSetParams, +0x68 ExecL2BRWNodeParamsCheck, +0x70 AddCacheFlushNode, +0x78 AddTimeStampNode, +0x80 AddQueueWaitNode, +0x88 AddBarrierNode, +0x90 AddPerfNode, +0x98 AddFenceWriteNode, +0xa0 AddFenceWaitNode, +0xa8 AddRouterNode, +0xb0 AddNopNode, +0xb8 SubgraphInstantiate, +0xc0 DestroyNode, +0xc8 PrintInfo, +0xd0 ExecGetRouterInfo, +0xd8 ExecToVisualize, +0xe0 ExecClone, +0xe8 ExecDestroy, +0xf0 ExecDumpDataToFile, +0xf8 ExecPrintInfo, +0x100 FunctionGetAttributes, +0x108 ModuleLoadData, +0x110 ModuleLoad, +0x118 ModuleDestroy, +0x120 ModuleGetFunction,
- +0x128 MIBoxTmaLsArgsInit, +0x130 MIBoxConvArgsInit, +0x138 MIBoxMatmulArgsInit, +0x140 MIBoxTmaLsArgsUpdate,
- +0x148 midaMemoryAlloc, +0x150 Map, +0x158 AddMap, +0x160 UnMap, +0x168 Free, +0x170 CacheStart, +0x178 CacheEnd, +0x180 GetPtr, +0x188 Size, +0x190 GetDeviceVa, +0x198 ReplayCreate, +0x1a0 ReplayDestroy, +0x1a8 ReplaySet, +0x1b0 ReplayGenVectorFile, +0x1b8 ReplayGenBarementalFile, +0x1c0 ReplaySetOfflineMode, +0x1c8 DeviceGet, +0x1d0 DeviceRelease, +0x1d8 ProfilerCreate, +0x1e0 ProfilerToFile, +0x1e8 StreamCreate, +0x1f0 StreamDestroy, +0x1f8 StreamLaunchSubgraph, +0x200 StreamLaunchSubgraphAsync, +0x208 StreamSynchronize。
- libxnumd.so 导出 `MIBoxTmaCpArgsInit`@0x85e70、`MIBoxTmaLsArgsInit`@0x85fbc、`MIBoxTmaLsArgsUpdate`@0x861b4、`MIBoxConvArgsInit`@0x861dc、`MIBoxMatmulArgsInit`@0x86400、`MIBoxSdpArgsInit`@0x8651c、`MIBoxEwArgsInit`@0x865b4（均为打包 bitfield 的参数结构初始化器，x0=输出结构指针）。
- `sub_576df0`（unary 参数提交路径调用）：入参 wrapper, x1, w2..w7 + 栈；转发到 `[wrapper+0x128]`(=MIBoxTmaLsArgsInit) 后返回，栈上传入大量 int/指针/double（典型 TMA 参数块构造）。
