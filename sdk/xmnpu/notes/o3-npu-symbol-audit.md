# O3 NPU 符号审计：可复用 mida/xnnl 接口、冷门内核、conv/matmul 扩展与 FSR4 缺口

审计对象（均来自 `rom/vendor_root/lib64/`，与设备 SHA 一致，地址与 `artifacts/mac/npu/` 库相同）：
- `libxnnl.so` 8,716,144 B（SHA c3f96635…）；`libxnumd.so` 1,008,128 B（SHA 135a5fe6…）；`libNBGlinker.so` 151,152 B（stripped）。
- 方法：pyelftools 导出表 + capstone 定向反汇编（`tools/aarch64.py`、`tools/fastxref.py`）；内嵌内核元数据用 `artifacts/xnnl/kernel_abi_all.json`（65 模块 / 686 内核）。

## 1. 导出面盘点

| 库 | dynsym(FUNC) | 关键导出/结构 |
|---|---|---|
| libxnnl.so | 188 个 `xnnl*` C 导出（另 681 个内部 STT_FUNC） | 33 个 `*CreateGraph`、26 个 LLM/融合 `*KernelNode`、若干独立 `*CreateKernel`/`Get*KernelInfo` |
| libxnumd.so | 1350 dynsym / 1234 func | **193 个 `mida*`**；1157 个 `npu::umd::*` 内部 C++ 符号 |
| libNBGlinker.so | 26 个 `nbg_*` | 仅 linker/network/task/dma/capture 构建期接口，**无调度/性能接口** |

- libxnnl **没有**通用 `xnnlAddKernelNode`/elementwise 二元 API/`xnnlSlice*`/`xnnlResize*`/`xnnlUpsample*`/`xnnlDeconv*`；`xnnlMathCreateGraph` 只映射到一元 unary（20 种 unaryType，见 notes/xnnl-graph-api.md）。
- libxnnl 有 GPU 风格的 `xnnlGraphAdd*Node`？无——节点级 API 只有 LLM 专用 `xnnlAdd*KernelNode`/`xnnlUpdate*KernelNode`（26 个）以及 `xnnlGemmSplitKSubgraphNode`/`xnnlTransSubgraphNode`/`xnnlTransQAddSwinSubgraphNode` 等。

### 1.1 libxnumd 中与「多节点/并行/stream/性能」相关的 mida 接口（非导出内部也全在 dynsym）
这些是后续压 0.7–0.9 ms/node 开销最直接的工具（当前 libxnumd 全部导出，可直接 dlsym）：
- 启动/批处理：`midaStreamLaunchSubgraph`、`midaStreamLaunchSubgraphAsync`、`midaStreamLaunchSubgraphAsyncWithCallback`、`midaStreamLaunchSubgraphs`、`midaStreamLaunchSubgraphsAsync`、`midaStreamLaunchSubgraphsAsyncWithCallback`、`midaStreamLaunchKernel(Async)`、`midaStreamLaunchGraph(Async)`、`midaStreamLaunchStaticGraph(Async)`、`midaStreamSubmitAinrGraphsAsync`、`midaStreamSubmitAinrSubgraphsAsync`。
- 图构建/捕获：`midaStreamBeginCapture`/`midaStreamEndCapture`、`midaGraphAddChildGraphNode`、`midaGraphAddSubgraphNode`、`midaGraphAddKernelNode`、`midaGraphAddHostNode`、`midaGraphAddEmptyNode`、`midaGraphAddEventRecordNode`/`EventWaitNode`、`midaGraphAddDependencies`、`midaStaticGraphExecSerialize/Deserialize`。
- Subgraph 内部节点：`midaSubgraphAddBarrierNode`、`midaSubgraphAddPerfNode`、`midaSubgraphAddTimeStampNode`、`midaSubgraphAddNopNode`、`midaSubgraphAddCacheFlushNode`、`midaSubgraphAddQueueWaitNode`、`midaSubgraphAddRouterNode`、`midaSubgraphAddFenceWaitNode`/`FenceWriteNode`、`midaSubgraphAddSbiConfigNode`/`SbiWaitEventNode`/`SbiWriteEventNode`、`midaSubgraphAddLayerDumpNode`。
- L2B 显式驻留：`midaSubgraphAddL2bAllocNode/FreeNode/ReadNode/WriteNode` + 对应 `*SetParams`；`midaMemoryPartCacheStart/End`。中间张量若能在 L2B 内闭环可省 DDR 往返（16ch UNet 中间激活很小）。
- 调度/切分：`midaSubgraphSetDMASplitMode`（DMA 分块模式）、`midaStreamLaunchSubgraph*WithCallback`。
- profiling/回放：`midaProfilerCreate/Start/Stop/ToFile/AddAPIData/Destroy`、`midaDeviceGetTimeStampMs`、`midaDeviceSetDefaultPerformance`、`midaEvent*`、`midaReplay*`。
- ```midaStreamLaunchSubgraphAsync``` 等在本项目已有 fg2 运行器中使用；`midaSubgraphAddPerfNode`/`TimeStampNode`/`BarrierNode`/`SetDMASplitMode`/L2B 节点 **尚未在真机验证**，属于下一步可探针项（预期能减少节点间依赖与 DDR 访存）。

## 2. 内嵌内核模块清单（65 模块 / 686 内核）与 FSR4 相关性

完整元数据在 `artifacts/xnnl/kernel_abi_all.json`；模块名/内核名：

**强相关**
- `conv.mida`：1 内核 `convSplitHW`（20 参 = 5×u64 + 15×u32；abi[0x100032c,0x2e10,0x18]；sreg44/vreg3/dsmem128；tma_ld/st=1,1；grid_flags=0；stack 0x2e10）。
- `dwconv.mida`：4 内核 `dwConvGeneral`（19 参 = 4×u64+15×u32，tma=0,0，dsmem0）、`dwConvOptiK1x1C128`、`dwConvOptiK1x1C256`、`dwConvOptiK1x1Stride2`（29 参 = 4×u64+21×u32+4×u64；tma=1,1；dsmem128）——**xnnl 没有 dwconv 导出，只能走 raw mida**。
- `pad.mida`：2 内核 `padFloat`、`padHalf`（15 参 = 2×u64 + 13×u32；tma=0,0）。整图 xnnl `xnnlPadCreateGraph` 支持 FLOAT/HALF；验证要求 pad mode==3（XNNL_PAD_MODE_WRAP）。
- `concat.mida`：6 内核 `concatFloat_normal`（8 参 = 2×u64+6×u32）、`concatFloat_TMA_thread/warp/block_{0,1,2}`（9 参 = 3×u64+6×u32，TMA）。**仅 float**。
- `quant.mida`：36 内核 `quantPerLayer*`（6 参 = 4×u64+2×u32；input FLOAT/HALF × output INT8/UINT8/INT16/UINT16）与 `quantPerChannel*`/`quantPerGroup*`（10 参 = 4×u64+6×u32；scale/zp 为 per-channel/per-group）。`xnnlQuantizeCreateGraph` 14 参，仅 in FLOAT/HALF → out INT8/UINT8/INT16/UINT16，公式 clamp(round_half_away(x/scale))+zp（notes/xnnl-ops-probe2.md 实测）。
- `unary.mida`：57 内核（19 种 unary × Float/Half/HalfHighPrecision）。带 `unaryRELUFloat` 等激活、`unarySILU*`(SWISH)、`unaryGELU*`、`unaryLeakyRELU*`、`unarySIGMOID*`、`unaryTANH*`、`unaryABS/NEG/SIGN/SQRT/RSQRT/EXP/LOG/ERF/SIN/COS/ATAN/MISH/SOFTPLUS`。`xnnlActivationCreateGraph`/`xnnlMathCreateGraph` 选核规则已解（notes/xnnl-graph-api.md）。
- `gridsample.mida`：5 内核 `gridSampleFloat/Half`（24 参；含 TMA 版 `gridSampleTmaAlignLinearZerosFloat`、`gridSampleTmaGridOutputFloat(_Cx)`）。双线性/最近邻采样可作「上采样」替代方案（仅 float/half）。
- `gather.mida`：16 内核 `gather{Float,Half,Int8,Uint8,Int16,Uint16,Int32,Uint32}` 及各自 **`TmaSt` 变体**（8 个 TMA 版；均 11 参 = 3×u64+8×u32，tma flag 0/0）。xnnl 图 API 选的是非 TmaSt 版；已知 K>65536 行号 mod 65536 回绕，可拆节点或换 TmaSt 试试。
- `crop.mida`：14 内核 `cropKernel{Float,Uint8,Int8,Uint16,Int16,Int32,Half}` + `*Folded`（13 参 = 4×u64+9×u32）；`xnnlCropCreateKernel`/`xnnlGetCropKernelInfo` 导出，**未经图 API，是 kernel-node 级 API**。可作 slice/crop（含 int8）。
- `transpose.mida`：7 内核 `Transpose1Byte/2Bytes/4Bytes` + `TransposeSC_1728x8x80_{1,2}Bytes` + `TransposeSC_432x8x160_{1,2}Bytes`（均 9 参 = 2×u64+7×u32，tma=0、dsmem0）。xnnl `xnnlTransposeCreateGraph` 走另一套 Vmem 命名，本库缺失 → rc=3；但 raw 内核存在。参数推断见 §5。
- `rotate.mida`：8 内核 `rotate{Float,Half,Int8,Uint8,Int16,Uint16,Int32,Int32?}`；`scatter_nd.mida` 仅 1 内核 **`copyKernel`（3 参 = 3×u64，无 TMA）**，被内部 rotate 打包函数引用（0x5ed2f8/0x5ed33c）。`rotate90.mida` 16 内核；`xnnlRotateCreateGraph`/`xnnlRotate90CreateKernel` 导出。
- `dequant_add.mida`：9 内核 `DequantAdd_SC_*`（4 个 SC 形状）+ `DequantAdd`（7 参 = 5×u64+2×u32）、`DequantQuant_f16_s8`/`f16_s16`/`f32_s8`/`f32_s16`（8 参 = 4×u64+2×u32+2×u64）。`xnnlAddDequantAddKernelNode`/`xnnlUpdateDequantAddKernelNode` 导出（LLM 用，签名未解）。
- `transpose_quant_add.mida`：6 内核 `TransposeQuantAddKernel{Float,Half,Int16,Uint16,Int8,Uint8}`（22 参）；`rope_transpose_quant.mida`（2 内核，28 参）；`matmul_rope_quant.mida`（10 内核，31 参）。
- `gemmMN.mida`：62 内核（`gemmSplitMNEpilogueFused*` 含 `WithEw/WithGw/WithSdp/Silu/TransB` 组合，`llmGemmSplitMNWithSilu/Gelu` 等）；`gemm_splitK.mida` 16 内核；`matmul.mida` 3 内核。用于 matmul-add 的 Epilogue 融合（见 §4）。
- `redis`/`misc`：`scatter_nd.mida` scatternd 8 内核（8 参 = 4×u64+4×u32）；`roll_swin.mida`、`rope.mida`、`swizzletolinear.mida`、`yuv_to_rgb.mida`、`fft.mida`、`topk.mida`、`lstm.mida`、`rmsnormalization*.mida`、`layernorm*.mida`、`group_norm*.mida`、`softmax*.mida` 等 LLM/ISP 内核。

**无内嵌内核对应的能力**：upsample/resize/bilinear-conv-transpose/slice（除 crop/rotate/gather/copyKernel）/int8 concat/int8 pad/deconv/eltwise 二元 add。

## 3. Conv 参数扩展与残差结论（给 kn-add）

反汇编（`xnnlConvCreateGraph`=0x58ba2c，校验/规划 0x586528–0x58bxxx，`conv.cpp`）：
- **硬性约束**：`convDesc_->kernelSize[0]==3` 且 `kernelSize[1]==3`（0x586704/0x586748，报错 `kernelSize[0] != 3`）、`stride==1,1`（0x58678c/0x5867d0）、`dilation==1,1`（0x586814/0x586858）、`group==1`（0x5880e0）、`nbDims==4`、`weightDesc->rank==4`、`outputDesc->rank==4`、`input shape[3]==weight shape[3]`、`output shape[3]==weight shape[0]`、`pad ∈ [0,63]`（0x58802c）、`padVal ∈ [0,4]`（0x5880ac）。另有 0x587ce0 `kernelSize[0] <1 || >8` 的通用检查（在 data reorder 入口校验）。
- **Epilogue 结构**：`xnnlCreateEpilogueDescriptor`（0x57155c）分配 0x28B；`xnnlSetEpilogueDescriptor`（0x571714）11 参（desc + 10 个值）；`xnnlCreateEpilogueParams`（0x571638）分配 0x38B、`xnnlSetEpilogueParams`（0x5717c4）desc + 7 个指针（notes/xnnl-abi.md 已给出字段偏移表：descriptor 各模式/op 字段按传入顺序落 +0x00/+0x04/…/+0x24，params 七个指针连续落 +0x00..+0x30；o3 设备 DWARF 原型 `xnnlSetEpilogueDescriptor(desc, DataMode×3, Act1Type, EwOp, DataMode, DataMode, DataMode, Act2Type, DataMode, DataMode)` 见 o3-experiments vendor/xnnl_api.h）。
  - 校验点：`epilogueDesc_->act1Op != XNNL_ACT1_TYPE_DISABLE`（0x5cfa8c matmul 区）、`epilogueDesc_->ewOp < XNNL_EW_OP_DISABLE || > XNNL_EW_OP_SUB`（0x5cffa8）、`ewOp > 6` 检查（`cmp w14,#7; b.lo` 0x5cff80）——`xnnlEwOp_t{DISABLE=0,CAST=1,MUL=2,MIN=3,MAX=4,ADD=5,SUB=6}`。
  - conv 校验日志（0x587910–0x587a9c）：`xScaleMode/xBiasMode/cScaleMode/cBiasMode` 分别可为 disable/perTensor/perChannel；`sdp complex mode`/`sdp simple mode, use M output`/`sdp simple mode, use EW cast`/`Invalid xScaleMode/xBiasMode combination!!!`（0x589874–0x589a24）。
- **conv 没有残差张量输入字段**：`xnnlConvCreateGraph` 12 参 `(h, sub, l2bMaxSize, convDesc, inDesc, inData, wDesc, wData, eplDesc, eplDataVA, outDesc, outData)`（ctx sp+0x48 布局：+0x18=w2、+0x20=convDesc、+0x28=inDesc、+0x30=w3、+0x38=wDesc、+0x40=w4、+0x48=eplDesc、+0x50=arg9、+0x58=outDesc、+0x60=arg11；group<2 走 0x58bcb0 正常路径）。epilogue 里只有 scale/bias/activation/cast 参数，**无 ewDataDesc / residual tensor 字段**（字符串 `ewDataDesc`/`ewData` 只出现在 matmul 校验 0x5cf8c0–0x5d0xxx 及 LLM kernel-node 内部函数；`residual dim:`/`residual data address:` @0x653f30/0x653ef4 属于 `xnnlDecodeRQMKernelReorder`@0x6531e8，与 conv 无关）。
- `xnnlConvDataReorder`（0x58a6a8，0x1310B）与 `xnnlConvGetDataReorderSize`（0x58a300，0x330B）在内部构造临时 epilogue desc（0x587bf4/0x586910/0x588aec/0x5875e8 等），把权重重排进 16B/32B 对齐 TMA 权重缓冲并把 epilogue 参数（xScale/xBias/ewScale/ewBias/actScale/cScale/cBias）打包成 SDP 缓冲；日志 "Copy user xScale!!!"（0x58ab04）、"Copy user xBias!!!"（0x58ab48）。SDP 数据布局（notes/xnnl-conv-abi.md）：头 16×float（[xScale,xBias,ewScale,ewBias,actScale,cScale,cBias,0×9]）+ 可选 per-channel 数组（64B 对齐），per-tensor sdpSize=64，per-chn OC=16 sdpSize=192。**因此残差 add 必须另起内核或把残差作为 matmul/ew 融合**。
- 对 kn-add：conv 残差路径不可行（无字段）；可行的 int8/f16 残差 add 途径仍是 raw `DequantAdd`/`DequantQuant`（已验证）或 matmul ew（见 §4）；可评估 `xnnlAddDequantAddKernelNode`/`xnnlUpdateDequantAddKernelNode`（0x654688/0x654d30，LLM int16 专用；需在真机探针其参数布局是否可复用到 int8）。

`xnnlConvCreateGraph` 相关近邻导出地址：`xnnlConvCreateGraph` 0x58ba2c、`xnnlConvDataReorder` 0x58a6a8、`xnnlConvGetDataReorderSize` 0x58a300、`xnnlCreateConvDescriptor` 0x586438、`xnnlSetConvDescriptor` 0x586494（10 值参：desc + 8 字段 + 2 stack）、`xnnlCreateEpilogueDescriptor` 0x57155c、`xnnlSetEpilogueDescriptor` 0x571714（11 值参）、`xnnlCreateEpilogueParams` 0x571638（0x38B）、`xnnlSetEpilogueParams` 0x5717c4（desc+7 指针）。

## 4. Matmul 扩展与 Quantize（给 matmul-add / kn-add）

- `xnnlMatmulCreateGraph`（0x5d386c，15 参）：`(h, sub, descA, ptrA, descB, ptrB, descC, ptrC, ewDataDesc(x8?), ewDataPtr, descD/outDesc, outData, ..., bool transposedW, uint32 flags)`（详见 notes/xnnl-matmul-add.md；参数槽 7/8 = ewDataDesc/ewDataPtr，9/10 为保留/gw，14=transposedW，15=flags）。残差加：ewOp=5 ADD / 6 SUB，ew tensor 必须是 HALF（或与 matmul 输出匹配），输出 INT8 时在 epilogue 内 RNE+saturate 到 [-128,127]——**即 matmul 路径原生支持「matmul + 残差 add + quant」融合**（已实测；需要 ew HALF 输入）。
- `gemmMN.mida` 62 内核证明 epilogue 融合族（Silu/Gelu/WithEw/WithGw/WithSdp/TransB）存在；`xnnlGetGemmSplitMNKernelName`/`xnnlGetGemmSplitMNKernelReorderSize` 等导出。
- `xnnlQuantizeCreateGraph`（0x5e06c4，14 参；o3 DWARF 原型）：`(h, sub, int32 w3, int32 w4, int32 w5, desc1,ptr1, desc2,ptr2, int32 w6?, desc3,ptr3, desc4,ptr4, uint32)`；量化参数经 `xnnlSetTensorDescriptorQuantParam` 挂在 desc 上（+0x38 isPerChn, +0x39 isAsym, +0x40 scale ptr, +0x48 scaleDtype, +0x50 zp ptr, +0x58 zpDtype）；mode: PERTENSOR=1/PERCHANNEL=2/PERGROUP=3/PERHEAD=4。
- 其它导出相关：`xnnlAddQuantKernelNode`(0x67a824)、`xnnlAddDequantAddKernelNode`(0x654688)、`xnnlUpdateQuantKernelNode`、`xnnlAddLayerNormQuantKernelNode`、`xnnlAddRMSNormQuantKernelNode`、`xnnlAddSoftmaxQuantKernelNode` 等 26 个 LLM 融合节点——签名未系统解；若 matmul-add 想追求比 xnnlMatmul 更细的控图，可绕过 xnnl 用 `xnnlGetGemmSplitMNKernelName` + raw `gemmSplitMN*` 内核节点，但当前 xnnlMatmul 已可用。

## 5. 冷门内核可复用性与参数推断

- **Transpose（FSR4 int8 常用）**：根因是 `xnnlTransposeCreateGraph`（0x5f6374，7 参）走 Vmem 命名的规划器而本库内部无对应 Vmem 内核（内嵌只有 7 个 Transpose 内核）→ 恒 rc=3。但 **raw 内核参数可推断**：transpose_kernel.cpp 的 LLM 类（0x685ee8 tiling + `xnnlTransSubgraphNode` 0x6863c0 打包）显示 9 参 = 2×u64 数据指针 + 7×u32，顺序为 **(n, c, h, w, tileC, tileH, w)**：
  - 来源：UMD wrapper 参数表（stack sp+0x178..0x208，9×16B `{ptr,size,type}`）依次指向 class+0xb0(n)、+0xb4(c)、+0xb8(h)、+0xbc(w)、+0xc4(tileC)、+0xc8(tileH)、+0xc0(w)；前两项为 64B tensor struct（type=1），raw mida kernel node 应为两个 8B 指针。
  - 通用 tiling：候选表 @0x46720 9 项，按 `tileC*elemB*... ≤ 0x10000` 选最大 tileC/tileH（`+0x0=ceil(c/tileC)`, `+0x4=ceil(h/tileH)`, `+0x8=n`…）；SC 快路仅针对 c=1728,h=8,w=80 或 c=432,h=8,w=160 的固定形状（+0xc4=64 / 16/32，+0xc8=1）。
  - dtype→内核：dtype∈{HALF(1),INT16(6),UINT16(7)}→`Transpose2Bytes`；∈{FLOAT(0),INT32(8),UINT32(9)}→`Transpose4Bytes`；∈{INT8(4),UINT8(5)}→`Transpose1Byte`。
  - **未真机验证**：下一步可写 raw probe：为 2×u64 + (n,c,h,w,tileC,tileH,w) 组合，试 tileC/tileH 取 tiling 公式算出的值，对比输出。
- **gather 的 TmaSt 变体**：`gather.mida` 中 8 个 `*TmaSt` 内核（同 11 参 ABI）可能解决 K>65536 回绕/性能问题；可先用 raw mida kernel node 试 `gatherInt8TmaSt`（11 参 = 3×u64 + 8×u32）。xnnl `xnnlGatherCreateGraph`（0x59a9d8，9 参）只选非 TmaSt 版。
- **slice/crop**：`xnnlCropCreateKernel`/`xnnlGetCropKernelInfo`（0x6155b4/0x615348）是 **kernel-node 级**（不是 `*CreateGraph`）——输出可与 midaSubgraphAddKernelNode 配合；底层 14 个 `cropKernel*` 覆盖 int8/uint8/int16/uint16/int32/float/half，可当 slice 用。签名未探针。
- **copyKernel**（`scatter_nd.mida`，3×u64）被内部 rotate 路径引用，疑似 (src, dst, len/desc?)；若确为通用 copy，可作 pad 的「写入子块」原语（配合预清零缓冲），值得真机探针。
- **rotate90 / transpose_quant_add**：`rotate90.mida` 16 内核、`transpose_quant_add.mida` 6 内核（22 参）可实现「转置+量化+加」融合；仅 LLM 路径使用，对 FSR4 意义较小。
- **gridsample**：5 内核（含 3 个 TMA 版），float/half；若 FSR4 需要双线性上采样/网格变形，可用它替代（需构造 grid tensor）。`xnnlGridSampleCreateGraph` 导出。

## 6. 对 FSR4 16 通道 U-Net 的支持评估与缺口

| 算子 | xnnl 图 API / 内核 | 现状与缺口 |
|---|---|---|
| 3×3 conv（stride1, pad 内建） | `xnnlConvCreateGraph` + `convSplitHW` | 可用（要求 NHWC、C/OC 为 16 倍数、group1、kernel 3×3、dilation1、padVal≤4）。残差不在 epilogue 内。 |
| 1×1 conv / depthwise conv | 无 xnnl 图 API；raw `dwConvGeneral`/`dwConvOptiK1x1*` / matmul | dwconv 只能 raw mida（参数 19 或 29）；1×1 可用 conv？**kernelSize 必须==3** → 1×1 只能走 matmul 或 dwConvOptiK1x1*。 |
| conv 残差 add | 无（epilogue 仅有参数 scale/bias/act/cast） | 需单独 add 内核：float→`DemoAddKernel`；f16/int8→raw `DequantAdd` 或 matmul `ewData`（HALF 残差）融合。 |
| 通用 add / elementwise | 无 `xnnl*Graph` 二元 add；raw `DemoAddKernel`(float)、`DequantAdd/DequantQuant`(LLM) | 已验证 `DemoAddKernel` float32；int8 无通用 add 内核 → 需 DequantAdd/Quant 组合或 matmul ew。 |
| concat | `xnnlConcatCreateGraph`（仅 float，kernel `concatFloat_*`；axis 0/1/3 可用，axis=2 rc=2） | **无 int8 concat 内核** → int8 UNet 的 concat 需改用其他布局（如通道维拼到 matmul 输入）或 float 路径/自写 kernel。 |
| pad | `xnnlPadCreateGraph`（仅 float/half，mode==3） | **无 int8 pad**；但 conv 自带 pad 字段，可吸收卷积边界；独立 pad 可考虑预清零缓冲 + copyKernel/crop。 |
| slice/crop | `xnnlCropCreateKernel`（kernel-node 级）+ 14 个 cropKernel | 可用（含 int8），参数未验证。 |
| gather | `xnnlGatherCreateGraph`（8 dtype）；另有 TmaSt 版 | 可用；K>65536 有已知回绕，可拆节点或 TmaSt。 |
| transpose | `xnnlTransposeCreateGraph` 恒 rc=3；raw 7 内核 | raw 调用待验证 §5 参数假设。 |
| upsample / resize / deconv | 无任何 resize/upsample 内核 | 用 gridsample 或 gather+matmul 模拟；无 stride2 反卷积。 |
| quantize/dequantize | `xnnlQuantizeCreateGraph`（float/half→int8/u8/i16/u16，perLayer/perChannel/perGroup） | 可用；quant.mida 36 内核。 |

结论：以 **int8 16 通道 U-Net** 为目标，3×3 conv（`xnnlConvCreateGraph` 或 raw `convSplitHW`）、量化（`xnnlQuantizeCreateGraph`）、gather、crop、dwconv（raw）都有底；**主要缺口是 int8 域的 add / concat / pad / transpose / upsample**。其中 transpose 与 add 可通过 raw 内核解决，concat/pad int8 没有现成内核，需要规避（用布局/设计绕开）或自写固件 kernel。短期最可行路径：**conv+quant 走 xnnl 图 API/raw convSplitHW，add 走 raw DequantAdd 或 matmul ew，避免 int8 concat/pad**。

## 7. 对调度优化的直接线索（回应 71ms→… 目标）

1. 当前 fg2 为单 subgraph + 逐节点 kernel launch；`libxnumd` 导出的 `midaSubgraphAddBarrierNode`、`midaSubgraphSetDMASplitMode`、`midaSubgraphAddTimeStampNode`/`PerfNode`、`midaGraphAddSubgraphNode` 等可能省去每节点 launch 的 0.7–0.9ms——建议在真机用小探针依次验证（先 `midaSubgraphAddBarrierNode` 和 `SetDMASplitMode`）。
2. 显式 L2B 驻留节点（`midaSubgraphAddL2bAllocNode/L2bWriteNode/L2bReadNode/L2bFreeNode`）理论上可让 U-Net 中间激活留在 L2B 而不用 DDR（先确认地址/参数布局，可从 `midaSubgraphL2B*NodeSetParams` 符号/反汇编入手）。
3. `midaStreamBeginCapture/EndCapture` + `midaGraphInstantiate` 捕获整图，再 `midaStreamLaunchGraphAsync` 一次提交（替代 subgraph 逐节点）：若 capture 支持 kernel 节点，可能等同于更轻量的整图启动。
4. 硬件/固件自带的 `ToFile`/Profiler 可用来量化 launch 开销来源（`midaProfilerCreate/Start/Stop`）。

## 8. 待验证清单（建议 lead 分配）
- [ ] raw `Transpose1Byte` 参数顺序验证（§5 假设 (n,c,h,w,tileC,tileH,w)；先试 tileC/tileH 取自类 tiling 公式）。
- [ ] `DequantAdd`/`DequantQuant` 融合残差 add + quant 的 int8 路径（kn-add 已有 f16/int16 结果）。
- [ ] `gatherInt8TmaSt` 是否修复 K>65536 回绕 / 吞吐。
- [ ] `xnnlCropCreateKernel`、`xnnlRotateCreateGraph`、`xnnlGetDemoAddKernelInfo`、`xnnlAddDequantAddKernelNode` 真机签名探针（产物 → notes/xnnl-ops-probe3.md）。
- [ ] mida `BarrierNode`/`DMASplitMode`/L2B 节点/`StreamBeginCapture` 真机可用性探针。
- [ ] conv 对 int8 输入/权重的实际支持（`convSplitHW` 单内核名，类型通过 desc dtype/quant 参数；尚未真机验证 int8 conv）。
