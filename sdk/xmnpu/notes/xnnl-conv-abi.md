# xnnlConvCreateGraph / DataReorder / Epilogue ABI（真机验证）

设备：小米平板 9 Pro Max (yingtian)，adb TCP `192.168.233.158:5555`，uid 0 (u:r:ksu:s0, Enforcing)。
库：`/vendor/lib64/libxnumd.so`（mida UMD）+ `/vendor/lib64/libxnnl.so`（xnnl 图 API + 预编译 kernel）。
探针源码：`tools/npu/src/xnnl_conv_probe.cpp`（构建：NDK r27c `aarch64-linux-android35-clang++ -std=c++17 -O2 -fPIE -pie -Wl,--dynamic-linker=/system/bin/linker64 -Wl,--allow-shlib-undefined -Wl,-rpath,/vendor/lib64:/system/lib64`，push 到 `/data/local/tmp/fsr4_npu/`，运行时 `LD_LIBRARY_PATH=/data/local/tmp/fsr4_npu/lib:/vendor/lib64:/system/lib64`；`/vendor` 下 `libNNVXCBinary.so`/`libOvx12VXCBinary.so` 为 root-only，最初需 `/data/local/tmp/fsr4_npu` 中的可读副本，root shell 后可直接用 vendor 库）。

## 1. 初始化（已验证，真机）
```c
void *dev=0,*h=0,*stream=0; midaDeviceConfig dc={0}; midaStreamConfig sc={0};
midaDeviceGet(&dev,0,&dc);            // -> 0
xnnlCreate(&h,dev);                  // -> 0
sc.type=1; midaStreamCreate(&stream,dev,&sc);
```
内存：`midaMemoryAlloc(&mem, dev, size, 5 /*flags*/, 0 /*align*/, name)` → `mem_ptr`(CPU VA)、`mem_va`(设备 VA，direct，透传给 conv/xnnl)；写 CPU 侧前后 `midaMemoryCacheStart/End`（或依赖 direct + sync）。启动：`midaSubgraphInstantiate(&exec, sub, &execParams)`（0x20 结构，允许全 0）、`midaSubgraphLaunch(exec, &lc, stream)` 或 async + `midaStreamSynchronize`。

## 2. xnnlConvCreateGraph（12 参数，`0x58ba2c`）
```c
int xnnlConvCreateGraph(xnnlHandle h, void *sub, uint32_t l2bMaxSize,
                        xnnlConvDescriptor_t convDesc, xnnlTensorDescriptor_t inDesc, void *inDataVA,
                        xnnlTensorDescriptor_t wDesc, void *wDataVA,
                        xnnlEpilogueDescriptor_t eplDesc, void *eplDataVA,   // SDP/epilogue 重排后的数据（i8 量化必需）
                        xnnlTensorDescriptor_t outDesc, void *outDataVA);
```
- `l2bMaxSize` 0 可用（检查范围 64KiB..8MiB 仅当非 0 路径）。成功返回 0；失败返回 1（错误条件见 `notes/xnnl-reverse.md` §3 与 conv.cpp 日志）。
- 普通 conv 要求 `group==1`；kernel 名 `convSplitHW`。输入/输出/权重 tensor 需 `layout=2 (NHWC)`、`memloc=0 (DDR)`；dims 顺序 `{N,H,W,C}`，权重 dims `{OC,KH,KW,IC}`。C 与 OC 需为 16 的倍数（实测 C=16/32/64 OK，C=8 reorder/create 失败；OC=8 在 C=16 时可用）；H,W 任意满足 stride 整除条件 `(H+pad0+pad2-(k-1)*dil-1) % stride == 0`。
- dtype 组合：`fp16 in + fp16 w`（out fp16）；`int8 in + int8 w`（out int8，需 SDP/epilogue 重排数据）。

## 3. 描述符字段（反汇编验证）
- `xnnlCreateConvDescriptor` 分配 0x38 B；`xnnlSetConvDescriptor(desc, nbDims, kernelSize, pad, stride, dilation, group, flag2c, padVal, flag34)`：
  `+0=nbDims(w1), +8=kernelSize*, +0x10=stride*, +0x18=pad*, +0x20=dilation*, +0x28=group, +0x2c=flag2c(byte，强制 SDP 检测), +0x30=padVal, +0x34=flag34(byte)`；`pad` 为 4 个 int（dim0 用 pad[0]+pad[2]，dim1 用 pad[1]+pad[3]；对称卷积传 `{p,p,p,p}`）。
- `xnnlCreateTensorDescriptor` 分配 0x80 B；`xnnlSetTensorDescriptor(desc, dims, rank, layout, dtype, memloc, std::string name)`：`+0=dims*, +8=rank, +0xc=layout, +0x10=dtype, +0x14=memloc, +0x18=bytes, +0x20=name`。枚举：layout LINEAR=0,NCHW=1,NHWC=2,NHSWC=3,SWIZZLE=4；dtype FLOAT=0,HALF=1,INT4=2,UINT4=3,INT8=4,UINT8=5,INT16=6,UINT16=7,INT32=8,UINT32=9,INT64=10；memloc DDR=0,L2B=1。
- `xnnlSetTensorDescriptorQuantParam(desc, isPerChn, isAsym, float *scales, void *zps, int scaleDtype, int zpDtype)`：`+0x38=isPerChn, +0x39=isAsym, +0x40=scale*, +0x48=scaleDtype, +0x50=zp*, +0x58=zpDtype`。i8 conv 必须给 in/w/out 设置 scale（触发 SDP）。

## 4. EpilogueDescriptor / EpilogueParams（i8 量化必需）
- `xnnlSetEpilogueDescriptor(epl, w1..w7, stack0..stack2)` 字段映射：
  `desc+0x0c=ea[0](xScaleMode), +0x10=ea[1](xBiasMode), +0x00=ea[2], +0x08=ea[3], +0x14=ea[4](ewScaleMode), +0x18=ea[5](ewBiasMode), +0x1c=ea[6](actScaleMode), +0x04=ea[7], +0x20=ea[8](cScaleMode), +0x24=ea[9](cBiasMode)`。
- 模式值：`0=INVALID, 1=PERTENSOR, 2=PERCHN`（`dequant`: xs=1/xb=0 SCALE_PERTENSOR；xs=2/xb=0 SCALE_PERCHN；xs=1/xb=1 SCALE_PERTENSOR_BIAS_PERTENSOR；xs=0/xb=1 BIAS_PERTENSOR 等；quant 同理 cScaleMode/cBiasMode）。**xs/xb 不可同时为 0**（会触发 INVALID 分支）。
- `xnnlCreateEpilogueParams` 分配 0x38 B；`xnnlSetEpilogueParams(ep, xScale*, xBias*, ewScale*, ewBias*, actScale*, cScale*, cBias*)` 7 指针存 `+0..+0x30`。
- `xnnlConvGetDataReorderSize(convDesc,inDesc,wDesc,outDesc,eplDesc,&weightSize,&sdpSize)`（第 4 参可空）。
- `xnnlConvDataReorder(convDesc,inDesc,wDesc, srcWeightHost, biasDesc,nullptr, outDesc,eplDesc, epParams, weightDstHost, sdpDstHost)`：产出重排后的权重（`weightSize` 字节，布局不透明，按原样上传设备）与 SDP 数据（`sdpSize` 字节，上传设备后作为 `eplDataVA`/arg9）。
- **SDP 数据布局（实测）**：头部 16 float（64B）：`[xScale_perTensor, xBias, ewScale, ewBias, actScale, cScale, cBias, 0×9]`；随后按 per-channel 模式追加 `OC` 个 float 数组（每数组 64B 对齐块；per-chn 时 `sdpSize=192` 对 OC=16，含头部 64B + xs 数组 64B + 64B 保留区；全 per-tensor 时 `sdpSize=64`）。当 xScale 为 per-chn 时，头部 xScale 为 0，数组 `xs[oc]` 即有效值。

## 5. 数值公式（i8 已验证 bit-exact 于 CPU 参考，maxdiff≤0.5 LSB）
`out_q = clamp_round( acc_int * xScale_eff * cScale )`，其中单次乘加在 SDP 内完成：
- `xScale_eff = in_scale * w_scale[oc]`（per-chn，`ea[0]=2`；per-tensor 时为 `in_scale*w_scale` 常数）
- `cScale = 1 / out_scale`（out_scale 为 tensor 量化描述符里的 `+0x40` 标量）
- 实测工作配置：`PROBE_EPL_ARGS=2,1,0,0,1,1,1,0,1,1`，`PROBE_EP_XS_MODE=2`（`xs_arr[oc]=1*in_scale*wscale[oc]`），`PROBE_EP_XB=0`，`PROBE_EP_EWS=1`，`PROBE_EP_EWB=0`，`PROBE_EP_ACTS=1`，`PROBE_EP_CS=32`（=1/out_scale），`PROBE_EP_CB=0`；`xBias/cBias/ew*` 的语义与带 bias 情形尚未完整测试（见"待办"）。
- 测试结果（`./xnnl_conv_probe --dtype i8 ...`，全部 `RESULT ok`）：
  - 1x1 16→16 ident：maxdiff 0（第一次 per-chn 验证）
  - 3x3 16→16 pad1：maxdiff 0.015625（=0.5 LSB，mean 0.0078）
  - 3x3 16→32、3x3 32→32、1x1 32→32：同样 maxdiff 0.015625
  - k2s2 16→16 stride2 pad0：maxdiff 0.015625
  - 1x1 16→8（OC=8）：maxdiff 0.015625
- 权重重排大小（`GetDataReorderSize` 输出 `weightSize`，按原样拷贝设备即可，无需理解内部布局）：1x1 16→16=512B；3x3 16→16=3072B；3x3 16→32=6144B；3x3 32→32=9216B；1x1 32→32=1024B；k2s2 16→16=1024B；1x1 16→8=512B。`sdpSize`：全 per-tensor=64B；含 per-chn 数组=192B（OC=16）。

## 6. 待办 / 未解
1. **Bias**：FSR4 每层有 bias（fp16/int32）。需测 `xBias`（`ea[1]=1/2`）语义：是 `(acc*xs + xBias)*cs` 还是 `acc*xs*cs + xBias`，以及 `xBiasMode=2` 时 per-chn 数组布局；`ew*`/`act*` 模式也待确认。
2. **ConvTranspose2D（p9/p11/p13）**：xnnl 无 deconv 图 API（libxnnl 仅有 `xnnlConvCreateGraph`；内嵌 kernel 仅 `convSplitHW`，无 deconv kernel）。需用 4 个 1x1 conv（相位）+ 像素重排实现，或由 GPU/后处理完成重排（transpose 重排 + 分相输出）。
3. **residual add / activation**：候选 `xnnlMathCreateGraph`（add 等）、`xnnlActivationCreateGraph`（relu/relu6 等）——签名待反汇编（可参照 `xnnlConvCreateGraph` 12 参模式 + `artifacts/xnnl/disasm`）；或利用 conv epilogue 的 ew/act 字段融合。
4. **grouped_partial_conv**：xnnl conv 强制 group=1 → 用块对角权重的完整 conv 等价实现（C 为 16 的倍数即可），或拆分 conv + concat。
5. **p0（7ch fp16 → 16ch int8）**：输入补零到 16ch 做 fp16 conv（f16 conv 已可用），再 `xnnlQuantizeCreateGraph`（签名待测）或单独 quantize kernel 转 int8。
6. 整链 FSR4 xnnl 图构建与真机验证（目标与 `tools/fsr4` 的 14 pass 参考 NPZ 比对）；完成后在 `tools/npu/` 写 `fsr4_xnnl.py`（host 侧描述图、权重/SDP 重排、生成产物）+ Android runner。
