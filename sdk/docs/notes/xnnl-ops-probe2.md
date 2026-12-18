# xnnl 图 API 原语实测（Activation / Quantize / Transpose / Concat / Pad / Gather / ScatterNd / SwizzleToLinear）

探针：`tools/npu/src/xnnl_ops_probe2.cpp`（2336 行），二进制 `tools/npu/out/xnnl_ops_probe2`。
设备：adb `-s 192.168.233.158:5555`，运行目录 `/data/local/tmp/fsr4_npu/ops2/`。
运行方式：

```
adb -s 192.168.233.158:5555 push tools/npu/out/xnnl_ops_probe2 /data/local/tmp/fsr4_npu/ops2/
adb -s 192.168.233.158:5555 shell \
  'LD_LIBRARY_PATH=/vendor/lib64:/system/lib64 timeout 30 /data/local/tmp/fsr4_npu/ops2/xnnl_ops_probe2 quant'
```

子命令：`act actscan quant transpose concat pad gather scatter swizzle swizzle2 swizzle3 swizzle4`（`all` 全跑）。
注意：`PROBE_Q13_ONLY`、`PROBE_ACT_OUTFIRST` 等调试环境变量已废弃/不用；在已启动 mida 的设备进程中 **不要 fork()**（fork 后子进程 launch/sync 会挂死，见 Q13 排查）。

## 可用性矩阵（真机实测）

| 原语 | float | half | int8/uint8 | 说明 |
|---|---|---|---|---|
| Activation | ✅ 512/512 | ✅ 512/512 | ❌ rc=1 | 输入/输出 dtype 必须相同且 ∈{FLOAT,HALF}；RELU 逐位正确（-0.0→+0.0）；unary=4 RELU、9 ABS、15 NEG；支持 rank3/4 |
| Quantize | ✅ in FLOAT | ✅ in HALF | 输出支持 INT8/UINT8/INT16/UINT16 | in∈{FLOAT,HALF}，out∈{INT8,UINT8,INT16,UINT16}（zp dtype 必须==out dtype）；公式 `clamp(round_half_away(f32(x/scale))+zp)`；scale dtype float 或 half（HALF 输入+float scale 也支持；FLOAT 输入+half scale → rc=3）；不支持 int8 输入（rc=1） |
| Transpose | ❌ rc=3 | ❌ rc=3 | ❌ rc=3 | 签名/校验通过（合法输入 rc=3 内核缺失；非法参数 rc=1）。本机 libxnnl 未内嵌 `*Vmem` / `TransposeFloat_0*` 核，只有 elf54 的 7 个 `Transpose{1Byte,2Bytes,4Bytes,SC_*}`，builder 查核失败 |
| Concat | ✅ axis 0/1/3/-1，逐位 32/32 | ❌ rc=1 | ❌ rc=1 | 仅 FLOAT 输入输出；axis=2 → rc=2；n=1 进程 SIGSEGV；arg8=0 或 0x800000 可用，0x20000 → rc=1 |
| Pad | ✅ 64/64 | ✅ 64/64 | ❌ rc=1（int8 输入被校验拒） | 输入 dtype ∈{FLOAT,HALF}；mode 必须==3 (XNNL_PAD_MODE_WRAP)；支持 useConst/w6=1 常量填充；输出 desc dtype 被忽略（half→int8 desc 实际仍按 half 写字节） |
| Gather | ✅ 逐位对拍 | ✅ | ✅ int8 | axis 归一化（负值可用）；indices 必须 LAYOUT_LINEAR(int32)；不支持负索引（不 wrap，直接用，输出不符）；indices 秩 1/2 均通过 |
| ScatterNd | ✅ 32/32 | ✅ | ✅ i8/u8 | 仅 reduction=0 (NONE) 可用（逐位 out=copy(input), out[indices]=updates，覆盖）；reduction=1/2 → rc=2；int8/uint8 支持（overwrite） |
| SwizzleToLinear | ❌ rc=1 | ❌ | ⚠️ rc=0 仅前 512 字节正确 | 校验：input/output dtype ∈{INT8,UINT8} 且相等、lut dtype INT16(shape[0]==4096)、input rank==output rank==4，layout 可 LINEAR 或 SWIZZLE；实测 shape {1,4,16,32} 时 out 前 512 字节(=W*C) 与输入一致，其余 ~1500 字节为越界/随机数据；shape {1,4,64,32}、{1,16,16,64} 运行 rc=14（kernel fault）；lut 超范围值导致 sync rc=14。当前不可用 |

## 1. Activation — `xnnlActivationCreateGraph`

精确签名（9 参 **in-first**，实测确认；`notes/xnnl-graph-api.md` 的 out-first 描述与实测不符）：

```c
int xnnlActivationCreateGraph(void *h, void *sub, int l2b,
                              void *inDesc, void *inPtr,
                              void *outDesc, void *outPtr,
                              int unary, int last);
```

- in-first 实测：`A1 half relu` 512/512，`A2 float relu` 512/512；out-first 调用不写输出（旧 `xnnl_ops_probe` 因此输出全 0xCD）。
- `l2b`：测试用 0x100000（内存/L2 预算类参数，rc 不受影响）；`last`：0/1 均逐位正确（语义未细分）。
- unary：4=RELU（half/float 一致，-0.0→+0.0，NaN 等未测）；15=NEG（bit^0x8000）；9=ABS（bit&0x7fff）；20 与 -1 → rc=1。
- 语法约束（rc=1）：in/out dtype 必须∈{FLOAT,HALF} 且相等（int8 输入 rc=1，即使 set_quant 也 rc=1；half↔float 混用 rc=1）；rank 必须相等；dims 必须相等；unary 越界 rc=1。rank=3 {1,1,64}→四维描述通过并逐位 64/64（valid rank3 测试）。
- 用法示例见 `tools/npu/src/xnnl_ops_probe2.cpp` 的 `act_call()`（约 365 行起）、`test_act()`。

## 2. Quantize — `xnnlQuantizeCreateGraph`

精确签名（13 参）：

```c
int xnnlQuantizeCreateGraph(void *h, void *sub,
                            int axis, int group, int precision,
                            void *inDesc, void *inPtr,
                            void *scaleDesc, void *scalePtr,
                            void *zpDesc, void *zpPtr,
                            void *outDesc, void *outPtr);
```

- 反汇编 `artifacts/xnnl/disasm/xnnlQuantizeCreateGraph.txt` 与 0x5de0ec 校验器确认上述参数映射（x2=axis, x3=group, x4=w4/precision, x5=inDesc, x6=inPtr, x7=scaleDesc, stack: scalePtr, zpDesc, zpPtr, outDesc, outPtr）；不存在第 14 个 uint32 参数。
- **语义（逐位对拍结果）**：

  `out = clamp_to_out_dtype( round_half_away_from_zero( f32(x / scale) ) + zp )`

  其中输入按 f32 读（half 输入先升为 f32），scale 按 f32 读（half scale 升 f32），除法在 f32 完成（变体 d0 与 d3=f32(x*(1/s)) 在大量样本上同为 64/64；f16 除法或 RNE 均对不上：Q1 d1=52/64；Q2c 非 2 幂 scale 1/3 时 f16 除法 55/64、f32 64/64）。
  即 scale 是**除数**（不是乘数）：scale=2 → x/2；zp 直接相加；结果饱和到目标整型范围（i8 [-128,127]，u8 [0,255]，i16/u16 同理）。舍入为 ties away from zero（0.5→1, 1.5→2, -0.5→-1, -1.5→-2；0.49999997→0）。
  证据：Q1 f32→i8 s=1 zp=0 64/64；Q2 s=2 zp=7 64/64；Q2b s=0.5 zp=-5 64/64；Q2c s=1/3 zp=3 64/64；Q3/Q3b half→i8（scale f32 / half）64/64；Q5 f32→u8 s=1 zp=128 64/64；Q6 f32→i16 s=1 zp=-100 64/64；Q7 f32→u16 s=0.5 zp=1000 64/64；Q8 half→i16 s=2 zp=-3 64/64。
- **模式由 scale 元素数决定**（不是参数）：设 `scaleNumel = scaleDesc bytes / elemSize`，`axis` 归一化到 `[0,rank)`：
  - scaleNumel == 1 → per-layer（kernel 前缀 `quantPerLayer`）
  - scaleNumel == inDims[axis] → per-channel（`quantPerChannel`，scale 沿 axis 索引，支持 scale rank 1 扁平或 rank==inRank；Q10/Q10b/Q10c 均 64/64，rank4 与 rank1 输出逐位相同）
  - 否则若 scaleNumel == inAxis/group 的分组数（scale dims 除 axis 外等于 input dims，axis 维为组数 g）→ per-group（`quantPerGroup`）。组索引 = `c / group`（Q13 shape {1,2,4,8}, scale dims {1,2,4,4}, g=4, group=2：g=c/2 64/64；Q13b shape {1,1,1,8}, scale {1,1,1,2}, g=2, group=5：g=i/5 8/8）。group 取值约束：`ceil(inAxis/g) ≤ group ≤ floor((inAxis-1)/(g-1))`（Q13 inAxis=8: g=4 只允许 group=2，group=1/3/5 → rc=1；g=2 时 group=5 通过）。
  - Q13b（g=2, inAxis=8）group=5 通过 → 说明上界公式允许非整除。
- 参数 `precision`(w4)：0/1/2/7/16 输出逐位相同（Q14）→ 当前核忽略。
- dtype 组合：
  - 输入 dtype 必须 FLOAT(0) 或 HALF(1)（int8/u8 输入 rc=1，Q15/Q16：i8→u8/i8/i16、u8→u8/i8 全部 rc=1）——**因此不能用 Quantize 做 int8→uint8 RELU**。
  - 输出 dtype ∈{INT8(4),UINT8(5),INT16(6),UINT16(7)}；out=float/half rc=1；zp dtype 必须==out dtype（否则 rc=1）。
  - scale dtype 可 FLOAT/HALF，但组合受 kernel 表限制：HALF 输入+float/half scale、FLOAT 输入+float scale 可用；FLOAT 输入+half scale → rc=3（无对应 quantPerLayerfloat...half 核）。scale dtype 非 float/half（如 int8）→ rc=3。
- 其他校验（rc=1）：rank(out)==rank(in)、in/out dims 全等、rank(scale)==rank(zp) 且 ≤rank(out)、scale dims==zp dims、非 axis 维 scale dims==input dims（per-channel/group）、axis ∈[-rank,rank)（axis=4 或 -5 对 rank4 rc=1）。
- 调用示例（见 `quant_call()` / `test_quant()`）：
  ```cpp
  // input {1,1,1,8} f32, scale {1} f32, zp {1} int8, out {1,1,1,8} int8
  int rc = xnnlQuantizeCreateGraph(h, sub, /*axis*/3, /*group*/1, /*precision*/0,
                                   inDesc, inPtr, scaleDesc, scalePtr, zpDesc, zpPtr, outDesc, outPtr);
  ```
  scale 张量按 `enc_dt(scale_dt, value)` 写入；zp 按 out dtype 写入；输出缓冲尾部留 >=128 字节 canary。

局限性：Quantize 只有量化语义（除 scale、加 zp、饱和舍入），无法直接做 int8→half/float 反量化（输出只允许整型），也不能做 int8→int8。

## 3. Transpose — `xnnlTransposeCreateGraph`

精确签名（8 参，**in-first**；反汇编 + 校验器确认）：

```c
int xnnlTransposeCreateGraph(void *h, void *sub, int flag,
                             void *inDesc, void *inPtr,
                             void *outDesc, void *outPtr,
                             const int32_t *perm); // NULL → 默认 reverse [rank-1..0]
```

- 校验器 0x5f44a4：各指针非空；rank 1..6；perm[i] ∈[0,rank)（逐项），perm=NULL 时 wrapper 生成逆序 perm；input dtype ∉{2,3}（支持 0,1,4..9）；in/out rank 应一致（未在 validator 严格校验时由 builder 失败）。
- 内核选择（反汇编 0x5f65ec 起）：dtype 0→`TransposeFloatVmem`，1→`TransposeHalfVmem`，4→`TransposeInt8Vmem`，5→`TransposeUint8Vmem`，6→`TransposeInt16Vmem`，7→`TransposeUint16Vmem`，8→`TransposeInt32Vmem`，9→`TransposeUint32Vmem`；float rank4 且 perm 为 {0,2,3,1}/{0,2,1,3} 等特例选 `TransposeFloat_0231_C*`/`TransposeFloat_0213_C*` 专用核（含 C=9/64/128 等）。
- 真机结果：合法输入（f32/f16/i8/u8/u16，rank1..5，identity/0213/0312/0213-逆序/任意 perm，perm=NULL，w2=0/1/0x100000）**全部 rc=3**（builder 查核失败）；非法输入（perm 越界/perm=-1、INT4、dtype 2/3）rc=1。原因：本机 `/vendor/lib64/libxnnl.so` 只内嵌 7 个转置核（来自 elf54 transpose.mida）：`Transpose1Byte`, `Transpose2Bytes`, `Transpose4Bytes`, `TransposeSC_1728x8x80_1Byte/2Bytes`, `TransposeSC_432x8x160_1Byte/2Bytes`；没有 `*Vmem` 或 `TransposeFloat_0*` 模块实现，无法在 O3 上执行 xnnl Transpose。
- 样例：`A->transpose(g_xh, sub, 0, id, (void*)bi.va, od, (void*)bo.va, perm)`（`test_transpose()`，约 1378 行）。

## 4. Concat — `xnnlConcatCreateGraph`

精确签名（9 参，验证过的调用顺序）：

```c
int xnnlConcatCreateGraph(void *h, void *sub, int axis,
                          void *outDesc, void *outPtr,
                          void **inDescs, void **inPtrs, int n, int arg8);
```

- 反汇编 0x57c408.. + 校验器确认：axis 与 arg8 在 wrapper 中做范围检查；arg8 是某种标志/预算（0 / 0x800000 可用，0x20000 → rc=1）。
- 语法：仅输入/输出 dtype==FLOAT(0) 可通过（half/int8 输入 rc=1；输出 dtype 由校验器检查 float）；axis 归一化：axis=0/1/3/-1 成功且逐位 32/32；axis=2（rank4 NHWC 的 W 轴）稳定 rc=2；n=1 时进程 SIGSEGV（wrapper 未校验，崩溃点 0x57c588）→ 不可传 n=1。
- 输出 dims shape 不匹配也可能返回 rc=0 并写越界（C13 错误输出维仍 rc=0），调用方必须自己保证输出 dims 正确。
- 调用示例 `test_concat()`（约 1626 行）：
  ```cpp
  void *idescs[3] = {d0, d1, d2}; void *iptrs[3] = {p0, p1, p2};
  int rc = xnnlConcatCreateGraph(h, sub, /*axis*/3, outDesc, outPtr, idescs, iptrs, 3, 0);
  ```
- 只能做 nan/f32 通道拼接，不能拼 half/int8（concat kernel 仅 `concatFloat*`）。

## 5. Pad — `xnnlPadCreateGraph` + `xnnlSetPadDescriptor`

```c
int xnnlPadCreateGraph(void *h, void *sub, void *padDesc,
                       void *inDesc, void *inPtr,
                       void *outDesc, void *outPtr);
int xnnlCreatePadDescriptor(void **pd);
int xnnlSetPadDescriptor(void *pd, const int64_t *pads, int padsLen,
                         const int64_t *axes, int axesLen,
                         const void *constVal, int useConst, int mode);
```

- 校验器（0x5f10xx；`padDesc` 字段）：mode 必须 ==3 (XNNL_PAD_MODE_WRAP)，否则 rc=1；输入 dtype ∈{FLOAT,HALF}（int8 输入 rc=1）；rank==4（其他 rc=1）、layout NHWC；`outDims[i] == inDims[i] + low[i] + high[i]`（否则 rc=1）；axes 值 ∈[-rank,rank)；padsLen：axesLen>0 时 ==2*axesLen，axesLen==0 时 ==2*rank。
- **pads 布局**：axesLen>0 时传入 `pads = [low(axes[0]), low(axes[1]), ..., high(axes[0]), high(axes[1]), ...]`（低半在前、高半在后）；axesLen==0 时 `pads[0..rank-1]=low`, `pads[rank..2rank-1]=high`。probe 中 `pad_case()` 先组 `pads64[a]=pads[2a]`（低）、`pads64[naxes+a]=pads[2a+1]`（高）再调用。
- useConst(w6)=1 时 constVal 指针必须非空且按输入 dtype 读取该标量写入 pad 区域（P2 f32 常量 7.5 64/64；P4 f16 常量 1.5 64/64）；useConst=0 时不读 constVal，填充值看不出（测试为 0/未定义）。
- 输出 desc dtype 被 Pad 路径忽略：f16 输入 + int8 输出 desc 仍 rc=0 并写入 half 字节（P9c；canary 未被破坏）。f16→f16 P3 64/64。
- 轴映射：in_dims={1,H,W,C}；pads 对应 axis（NW 轴几乎无操作意义）。实测 f32 非对称与矩阵：P1 64/64、P5 16/16、P6 (C 轴 pads {1,2}) 28/28、P8 naxes=0 pads 全 0 16/16。
- 已知边界 bug：单轴 high > inDim（如 inW=2, highW=3）时输出错误（P2b/P2g 80/100）：有效 pad 被限制为单次回绕，坐标夹到 inW-1（出现重复/固定值）；inW=4, low=1, high=2（P2f 56/56）正常；high==inW（P2c 32/32）与 low==inW（P2d 40/40）正常；low=3>inW=2（P2e）出错。使用时应保证 `low[i] ≤ inDims[i]` 且 `high[i] ≤ inDims[i]`，最好 < inDim 避免回绕边界问题。
- 调用示例见 `pad_case()`（约 1640–1740 行）；输出缓冲 must be padded/allocated with canary（probe 用 `nout*max(esz)+256`）。

## 6. Gather — `xnnlGatherCreateGraph`

```c
int xnnlGatherCreateGraph(void *h, void *sub, int axis,
                          void *inDesc, void *inPtr,
                          void *indicesDesc, void *indicesPtr,
                          void *outDesc, void *outPtr);  // 9 参数
```

- 校验器 0x5999bc：指针非空；axis ∈[-inRank, inRank) 归一化；`rank(out) == rank(in) + rank(indices) - 1`；shape 约束标准 ONNX Gather：`in.shape[i]==out.shape[i] (i<ax)`、`in.shape[i]==out.shape[i+idxRank-1] (i>ax)`、`indices.shape[k]==out.shape[ax+k]`；否则 rc=1。
- **indicesDesc 必须 LAYOUT_LINEAR(0)**（用 NHWC 描述符会 rc=1，"indicesDesc_->layout" 校验）；indices dtype 应为 INT32(8)（不校验时也按 int32 解释；probe 传 int32）。
- 内核表：gatherFloat/Half/Int8/Uint8/Int16/Uint16/Int32/Uint32（elf30，16 个含 TMA 变体）；实测 f32/f16/int8 逐位对拍通过：G1 axis1 16/16、G2 axis3 12/12、G3 axis-1 12/12、G4 f16 16/16、G5 i8 16/16、G6 f32 axis3 12/12、G7 indices rank2 {2,1}, input {1,2,2,4}, axis2 → 16/16、G10 标量 indices 8/8。
- 负索引不 wrap（G6b indices {-1,1,0} 时只有非负项正确 8/12）→ 输入 index 必须 0 ≤ idx < inDims[axis]。
- out-of-range 错误：axis=4 rc=1；输出 shape 不符 rc=1。
- 调用示例 `gather_case()`（约 1908 行）：
  ```cpp
  int rc = A->gather(g_xh, sub, axis, id, (void*)bi.va, ind, (void*)bind.va, od, (void*)bo.va);
  ```
  indicesDesc 用 `mkdesc(ind_dims, ind_rank, LAYOUT_LINEAR, DT_INT32, ...)`。

## 7. ScatterNd — `xnnlScatterNdCreateGraph`

```c
int xnnlScatterNdCreateGraph(void *h, void *sub,
                             void *inDesc, void *inPtr,
                             void *indicesDesc, void *indicesPtr,
                             void *updatesDesc, void *updatesPtr,
                             void *outDesc, void *outPtr,
                             int reduction);  // 11 参数
```

- 校验器 0x5ec438：所有指针非空；rank ∈1..6；dtype：out dtype==in dtype、updates dtype==in dtype、indices dtype==INT32(8)；indices 秩 ≥1；updates rank == rank(indices)-1 + rank(in) - indices.shape[last]；shape 约束（updates.shape = indices.shape[:-1] + data.shape[indices.shape[-1]:]；输出 shape==输入 shape）；reduction 只有 0 (NONE) 通过，其他值返回 rc=2。
- 内核表 elf07 scatter_nd.mida：scatterndF16/F32/U8/S8/U16/S16/U32/S32（half/float/uint8/int8/uint16/int16/uint32/int32）。
- 实测：S0 f32 reduction=0：rc=0，输出 = copy(input) 后 `out[indices[i]] = updates[i]`，overwrite 32/32（逐位一致，非 indices 位置保留原输入）；S1 red=1 rc=2；S1b red=2 rc=2；S2 f16 32/32；S3 int8 32/32；S4 uint8 32/32。
- 调用示例 `scatter_case()`（约 2019 行）：
  ```cpp
  int rc = A->scatternd(g_xh, sub, id, (void*)bi.va, indd, (void*)bind.va,
                        ud, (void*)bu.va, od, (void*)bo.va, 0 /*reduction NONE*/);
  ```
  测试用 indices {2,1} int32, input {2,2,2,4} f32, updates {2,2,2,4}（即 indices 指向每个 (n,h) 的整个 C 维）。

## 8. SwizzleToLinear — `xnnlSwizzleToLinearCreateGraph`

```c
int xnnlSwizzleToLinearCreateGraph(void *h, void *sub,
                                   void *inDesc, void *inPtr,
                                   void *lutDesc, void *lutPtr,
                                   void *outDesc, void *outPtr);  // 8 参数
```

- 校验器 0x5f106c：input/output rank==4，in/out dims 全等；lut rank==1 且 shape[0]==4096；input C (shape[3]) ≥ 32 (DIMC_ALIGN)，W (shape[2]) ≥ 16 (DIMW_ALIGN) 等对齐约束；dtype：input/output ∈{INT8(4),UINT8(5)} 且相等，lut dtype==INT16(6)；layout 不限（LINEAR/SWIZZLE 都可）；否则 rc=1。
- 内核表 elf53 swizzletolinear.mida：`swizzleToLinearLut8BitKernel` / `swizzleToLinearLut16BitKernel`（12 参，[u64,u64,u64,u32*9]）。
- 实测（identity LUT int16[4096]）：shape {1,4,16,32} 时 rc=0、lr=0，输入可读回、无 canary 破坏；但只有输出前 512 字节（=W*C=16*32）等于输入，其余 1536 字节是越界/随机值（多次运行不同）。LUT 越界值（>4095）→ sync rc=14（kernel fault）。shape {1,4,64,32}、{1,16,16,64} → lr(sync) rc=14（kernel fault）；LUT shape 2048/f32、C=16、input f32 等 → rc=1。结论：当前核行为不符合预期（疑似需要特定 SWIZZLE layout 描述符或额外配置），**不可直接用**；只可用于实验。

## 阻塞项 / 给 FSR 图实现的建议

1. **Transpose**：本机 libxnnl 不含所需 `*Vmem` 内核 → 任何合法 Transpose 都 rc=3，O3 上不可用。需用其他原语替代（或 Conv 的权重/特征重排技巧）。
2. **Concat**：仅 FLOAT；int8/half 拼接不可用（rc=1）。若图中有 int8 通道拼接，需要：
   - 改用 FP16 路径再 Quantize（但图内 D2S/ADD 需要 int8 或 f16...），或
   - 用 **ScatterNd overwrite** 模拟拼接（int8 支持、逐位正确，但需要构造 indices 张量；每个输出位置更新整个 C 维块），或
   - 用 Pad + 逐点运算 / 多次 Conv 把通道拼起来；或
   - 用 int8 路径的 Gather（索引 int32，单通道内 gather 可用；Gather 按 axis 输出：axis=3 且 outC = indices count 可做**通道拼接**，前提是输入 C 相同且每个输出通道可取任意输入通道的索引——Gather 的 in/out shape 要求 axis 维由 indices.shape 替换，G 系列验证了 axis3/axis2/axis1 都可用；indices dtype int32、LAYOUT_LINEAR）。
3. **Concat n=1 段错误**、**Transpose dtype 检查缺失**（dtype 2/3 报 rc=1 可以，但输出 dims 等错误只在后面报）：调用前自行校验。
4. **Quantize** 不能 int8→half/float、不能 int8→int8；只支持 float/half 输入、整型输出。所以量化层的激活（int8 重定标）不能直接用 Quantize（除非先转 half/f32，但当前没有 int8→half 的图 API，除了 Activation 也不支持 int8 输入）。
5. **SwizzleToLinear**：结果只正确 512 字节且某些 shape 触发 kernel fault；不建议用于 FSR 图。
6. 其他：**Pad** 高 pad 不超过 inDim；**Gather** 负索引不 wrap；**ScatterNd** 只支持 overwrite（无 add/mul reduction）。
7. 备注：`notes/xnnl-graph-api.md` 中 Activation 参数顺序标为 out-first，实测为 **in-first**（见上）；该文件不在本任务写权限内，未修改。

## 复现命令与关键输出摘录

```
# 编译
tools/android-ndk-r27c/toolchains/llvm/prebuilt/linux-x86_64/bin/aarch64-linux-android35-clang++ \
  -std=c++17 -O2 -fPIE -pie -Wl,--dynamic-linker=/system/bin/linker64 \
  -Wl,--allow-shlib-undefined -Wl,-rpath,/vendor/lib64:/system/lib64 -ldl \
  tools/npu/src/xnnl_ops_probe2.cpp -o tools/npu/out/xnnl_ops_probe2
# 推送
adb -s 192.168.233.158:5555 push tools/npu/out/xnnl_ops_probe2 /data/local/tmp/fsr4_npu/ops2/
# 运行（示例：quant / act / gather / scatter / concat / pad / swizzle）
adb -s 192.168.233.158:5555 shell 'LD_LIBRARY_PATH=/vendor/lib64:/system/lib64 timeout 30 \
  /data/local/tmp/fsr4_npu/ops2/xnnl_ops_probe2 quant'
```

关键结果（真机）：

- Act：`[A1_half_relu_last0] match=512/512`、`[A2_float_relu_last0] match=512/512`、`[A5_int8_relu_noquant] rc=1`、`[A3_half_neg(unary=15)] 512/512`、`[A3_half_abs(unary=9)] 512/512`、`[A7_rank3_valid] match=64/64`。
- Quant：Q1 `match/64: d0=64 ...`；Q2 `[Q2] match/64: d0=64 d1=64 d2=64 d3=64 d4=40 d5=34 d6=64 d7=64 d8=3 d9=60`；Q13 `map=0(g=c/2) best d0=64/64`；Q13b `match/8: d0=8 ...`；Q14 `same_as_w4_0=1`；Q15 summary 全 rc=1（除 `scale_INT8 rc=3`）；Q16 全 rc=1。
- Transpose：全部合法用例 `rc=3`；非法 perm `rc=1`。
- Concat：axis=3 32/32、axis=0/1/-1 逐位通过；half/int8 `rc=1`；axis=2 `rc=2`；n=1 SIGSEGV。
- Pad：`P1 f32 64/64`、`P3 f16 64/64`、`P9a int8 in rc=1`、`P9c f16 in + int8 desc out rc=0`、`P2b asym W high>inW 80/100`（已知回绕 bug）。
- Gather：G1 16/16、G2 12/12、G3 12/12、G4 f16 16/16、G5 i8 16/16、G7 16/16、G10 8/8；G6b 负索引 8/12。
- Scatter：S0 overwrite 32/32、S2 f16 32/32、S3 i8 32/32、S4 u8 32/32；red=1/2 rc=2。
- Swizzle：identity LUT {1,4,16,32} 只有前 512 字节正确；{1,4,64,32}/{1,16,16,64} rc=14。

原始日志（本机临时文件，非持久交付）：`/tmp/qfinal2.txt`（quant 全量）、`/tmp/actfinal.txt`（act）、`/tmp/run2_*.txt`（各原语运行日志；若被清理可重跑设备得到）。
