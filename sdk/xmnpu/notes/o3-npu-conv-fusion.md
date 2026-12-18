# O3 NPU conv 融合 / ADD_SHIFT 多节点替代 静态调查（task=conv-residual）

工作目录：`/vol1/1000/DeepSeek 工作区/小米Pad项目`；库：`rom/vendor_root/lib64/libxnnl.so`
(sha256 c3f96635…，与设备 `/vendor/lib64/libxnnl.so` 同)；反汇编助手 `tools/aarch64.py`。
本文件为静态结论；探针 `tools/npu/src/xnnl_conv_residual_probe.cpp` 已编好
(`tools/npu/out/xnnl_conv_residual_probe`)，**按 lead 要求尚未上真机**（等设备时段）。

## 0. 三句话结论

1. **Conv 不能做 residual ADD / activation 融合**：`xnnlConvCreateGraph` 12 参无第二输入
   (ew/residual) 指针；convex 内部 helper `sub_587474` 只读用户 EpilogueDescriptor 的
   `xScaleMode/xBiasMode/cScaleMode/cBiasMode`（+0xc/+0x10/+0x20/+0x24），调用
   `xnnlSetEpilogueDescriptor(internal, xsMode, xbMode, 0,0,0,0,0, 0, csMode, cbMode)` 时把
   **act1Op / ewOp / ewScaleMode / ewBiasMode / actScaleMode / act2Op 全部强制写 0(DISABLE)**；
   planner 也只读这 4 个 mode 字段。kernel `convSplitHW` 20 参 (5×u64+15×u32) 中无 residual/ew 指针。
   唯一可选是 SDP 的 dequant/quant scale+bias（已有）；实测 out dtype=UINT8 是 `clamp_u8(RNE(q))`
   (饱和到 [0,255])，**没有 [0,127] 双端 clamp 手段**；真实 540x960 输入在 l1_e/l2_e/l3_e 的 raw
   值分别有 6/52/17119 个 >127（max 138/136/205），故 producer conv 改 UINT8 输出**不逐位等价，不可用**。
   UINT8 输入 + INT8 权重被接受（unsigned zp=0，值 0..127 与 INT8 输入逐位等价）。
2. **没有漏掉的通用多输入 add 图 API**：`libxnnl.so` 181 个导出里无 ConvAdd/Eltwise/Ew/Add
   图 API；kernel-node 级 `xnnlDemoAddCreateKernel`(f32-only 图) / `xnnlDequantAdd*`(int8 图,
   实测无输出，见 `notes/xnnl-kn-add.md`) 已查；matmul 路径有 `ewDataDesc/ewDataPtr`（HALF
   residual ADD/SUB，见 `notes/xnnl-matmul-add.md`）；`transpose_quant_add.mida` 是 LLM
   rope 专用 22 参 kernel，不能当通用 add。
3. **ADD_SHIFT 节点数最小化**：当前 fg3 (`xnnlc_fg3.py`) 已用 **FLOAT raw-byte-view concat**
   把 7 个 ADD_SHIFT 的 Gather+conv 变成 concat+conv（1 个 concat 节点 + 1 个 conv 节点）；
   剩余可砍：**RELU 融合（3×2=6 节点，若 UINT8 out 生效：36→30）**、**D2S 的 4 个 Gather
   节点 → 1 个 ScatterNd（若可行：30→27；8x12/64x40 无需 chunk，仅省 relu 6 节点）**。
   1×1 sparse 32×16 conv 不可能替代 Gather（conv 只有单输入，无法读两段离散内存），且
   计算量不是瓶颈（7 个 add conv dense 合计仅 869M MAC ≈ 8.7µs@200TOPS；时间是节点调度
   ~0.7–0.9ms/节点）。

## 1. Conv epilogue / residual 静态证据（精确地址）

### 1.1 调用链与 ctx 布局
`xnnlConvCreateGraph @0x58ba2c` 把参数收进栈上 ctx（sp+0x48 起，0x290 字节）：
- `+0x08` handle, `+0x10` subgraph, `+0x18` l2bMaxSize(w2), `+0x20` convDesc(x3),
  `+0x28` inDesc(x4), `+0x30` inDataVA(x5), `+0x38` wDesc(x6), `+0x40` wDataVA(x7),
  `+0x48` **user eplDesc**(stack arg9, `[x29+0x60]`), `+0x50` eplDataVA(arg10),
  `+0x58` outDesc(arg11), `+0x60` outDataVA(arg12),
  `+0x68..+0x8f` 内部 EpilogueDescriptor (0x28 B), `+0x90` 指向 `&ctx+0x68`,
  `+0x98` byte sdpEnabled。
- 建图前先用全 0 初始化内部 EpilogueDescriptor：
  `xnnlSetEpilogueDescriptor(ctx+0x68, 0,0,0,0,0,0,0,0,0,0)`（`0x571714` 为 setter）。
- 普通卷积路径 (group<2 或 group!=inC)：`sub_587bf4`(校验/phase1, conv.cpp:0x533)、
  `sub_588950`(phase2, 0x534)、`sub_588fc8`(plan/build, 0x535)；depthwise 路径：
  `sub_58caa0/sub_58d13c/sub_58e4b8`。全部失败返回非 0，成功 0。

### 1.2 SDP enable 与 epilogue 模式推导 helper `sub_587474`
在 `sub_588950` 的 `0x588614..0x588660`：
```
x8 = ctx->inDesc (+0x28);  x8 = x8->scale (+0x40);  if (x8) goto sdp_on;
x8 = ctx->wDesc (+0x38);   x8 = x8->scale (+0x40);  if (x8) goto sdp_on;
x8 = ctx->outDesc (+0x58); x8 = x8->scale (+0x40);  if (x8) goto sdp_on;
x8 = ctx->convDesc (+0x20); if (*(u8*)(x8+0x2c)==1) goto sdp_on;
sdpEnabled=0; ... ; goto 0x588850 (无 SDP 分支，0x5886f0 报 unsupported dtype 等)
sdp_on (0x588658):
  *(u8*)(ctx+0x98) = 1;
  w22 = sub_587474(ctx);   // 填充 internal EpilogueDescriptor；失败返回 1 记录日志
```
`sub_587474(ctx)` 反汇编（`0x587474..0x5876e0`）只和用户 eplDesc(`ctx+0x48`) 的字段：
- `w20 = userEpl->xScaleMode (+0x0c)`；`w21 = userEpl->xBiasMode (+0x10)`；
  `w24 = userEpl->cScaleMode (+0x20)`；`w25 = userEpl->cBiasMode (+0x24)`。
- 若 `w20==0`：wDesc isPerChn(+0x38 bit0) → 2；否则 inDesc+0x40(scale) 或
  wDesc+0x40(scale) 非空 → 1；否则报错（"xScaleMode ..."）。
- 若 `w21==0`：inDesc+0x40 或 wDesc+0x40 非空 → 2；否则 convDesc+0x2c==1 → 2；否则报错。
- 若 `w24==0`：outDesc isPerChn(+0x38 bit0) → 2；否则 outDesc+0x40(scale) 非空 → 1；否则 0。
- 若 `w25==0`：outDesc isPerChn → 2；否则 outDesc+0x50(zp) 非空 → 1；否则 0。
- 最后调用 `xnnlSetEpilogueDescriptor(ctx+0x90, w1=w20, w2=w21, w3=0, w4=0, w5=0, w6=0,
  w7=0, stack0=0, stack1=w24, stack2=w25)`（0x5875b8 附近；寄存器 w3..w7=wzr，
  [sp]=wzr, [sp+8]=w24, [sp+0x10]=w25）。
  → **act1Op(+0x00), ewOp(+0x08), ewScaleMode(+0x14), ewBiasMode(+0x18),
  actScaleMode(+0x1c), act2Op(+0x04) 恒被置 0(DISABLE)**；用户设 `ewOp=5(ADD)`、
  `act1Op=1(RELU)`、`act2Op=1(SIGMOID)` 全部被丢弃。
- planner `sub_588fc8`（`cr_conv_plan.txt`）只读 `[ctx+0x90]` 的 `+0x0c/+0x10/+0x20/+0x24`
  映射 dequantMode/quantMode（DEQUANT_INVALID..SCALE_PERCHN_BIAS_PERCHN / QUANT_*），
  无任何 ewOp/act 读取，也没有调用 `xnnlSetEpilogueParams`。

### 1.3 为什么没有 residual（ABI 级）
- `xnnlConvCreateGraph` 12 参：`(handle, sub, l2bMaxSize, convDesc, inDesc, inDataVA,
  wDesc, wDataVA, eplDesc, eplDataVA, outDesc, outDataVA)`，无 ewDesc/ewData。
- 字符串检索 `libxnnl.so`：`residual data address: %p`(0x41585)、`residual dim: ...`(0x320ef)
  仅 xref 于 `sub_653874`(dequant_add.cpp planner)，不在 conv；`epilogueDesc_->ewOp <
  DISABLE || > SUB`(0x16d5d) 等只在 matmul 校验（`notes/xnnl-reverse.md`）。
- 内嵌 kernel：`conv.mida` 仅 `convSplitHW` 20 参 `[5×u64 + 15×u32]`（全为 mem 模式参数，
  json `kernel_abi_all.json` elf18）；`dwconv.mida` `dwConvGeneral` 19 参、
  `dwConvOptiK1x1C128/256/Stride2` 29 参；均无第二数据指针/act 标量。
- SDP 数据 (`xnnlConvDataReorder` @0x58a6a8) 只含 16 float 头 `[xScale,xBias,ewScale,
  ewBias,actScale,cScale,cBias,0×9]` + per-chn 数组；`xnnlConvGetDataReorderSize` @0x58a300。
  "Copy user xScale!!!"/"Copy user xBias!!!" 字符串 xref 0x58ab04/0x58ab48 证实 reorder
  只填 scale/bias 头；ew/act 槽位即使非零也进不了 kernel。
- 因此：**conv 内做 `out = conv(in)+residual` 不可行；in-place RELU 也不可行**。

### 1.4 已证伪的融合假说：outDesc dtype=UINT8 自带 clamp[0,255]
- `sub_588950` 的无 SDP 分支检查 out dtype `dtype<=9 && (1<<dtype)&0x301`（FLOAT/INT32/
  UINT32，否则 EW cast）；有 SDP 分支不限制 out dtype，直接由 `sub_588aec` 用 outDesc->dtype
  构建 TMA/输出描述；SDP 数据只有 scales/bias，无 zero-point 标量（`cBias` 是 bias 不是 zp）。
- 假说：设 `outDesc->dtype = XNNL_DATA_UINT8 (5)`，SDP `xs=in_scale*w_scale[oc]`,
  `cScale=1/out_scale`, `cBias=0`，输出若为 `clamp_u8(RNE(acc*xs*cScale))`，则对 int8 输入
  负值变 0、正值 0..127 字节不变 = 精确 ReLU，且下游 int8 conv 读同一字节（0..127 位型相同），
  于是 fg3 的 3 处 `relu_block`（identity conv int8→HALF + Quantize HALF→UINT8 = 2 节点 ×3）
  可直接由 producer conv（l1_e/l2_e/l3_e，输出仅被 relu 消费）改 out dtype=UINT8 取代
  → **36 → 30 节点**（若输出变 `clamp(q+128)` 零偏置 128 或 signed wrap 则不可用）。
- **实测（§4.2，2026-12-16）**：UINT8 out 确为 `clamp_u8(RNE(q))`（负值→0，正值>255→255，
  无 +128/wrap），但上界是 255 不是 127；SDP 无 min/max 参数，无法得到 [0,127] 双端 clamp。
  真实 540x960 输入中 l1_e/l2_e/l3_e 在 relu 前分别有 6/52/17119 个 raw 值 >127
  （max 138/136/205；l3_e min=-290），旧路径截到 127、UINT8 路径保留 128..255 → **不逐位
  等价，不可用**。RELU 仍用原 2 节点/relu（identity conv int8→HALF + Quantize HALF→UINT8；
  `xnnlQuantizeCreateGraph` 输入只支持 FLOAT/HALF，无 int8→relu 量化 kernel，`unary.mida`
  的 RELU 仅 Float/Half）。

## 2. 原语盘点（181 exports, libxnnl.so）

| 类别 | 结论 |
|---|---|
| Conv 图 API | 仅 `xnnlConvCreateGraph`；无 ConvTranspose/Deconv/Resize/Upsample；anchors bank 里无 deconv 内核。 |
| Add/Eltwise | **无** Add/ConvAdd/Eltwise/Ew graph API。kernel-node 级：`xnnlDemoAddCreateKernel`(f32-only，实测逐位一致)、`xnnlAddDequantAddKernelNode`(int8 图，实测输出恒零/bit22 TMA 触发条件，见 `notes/xnnl-kn-add.md`)。`xnnlAddQuantKernelNode` 是 quant 域；`xnnlAddFAOadd/FAOFinal` 是 FlashAttention O (f16) 专用；`xnnlTransQAddSwinSubgraphNode` 是 Swin 专用。 |
| Matmul | `xnnlMatmulCreateGraph` 15 参含 `ewDataDesc/ewDataPtr`(参数 7/8), `ewOp=ADD(5)/SUB(6)`，ew 输入必须 HALF，int8 out RNE+饱和，实测逐位一致；限制 M,K,N≤32768；32768×{16,64}² add ~0.9–1.4ms (`notes/xnnl-matmul-add.md`)。可作 HALF residual 路径，但 int8 输入/输出仍需额外转换节点，不优于 concat+conv。 |
| Concat | `xnnlConcatCreateGraph` 校验只允许 FLOAT dtype；但 **FLOAT raw-byte-view**（C 按 4B 打包成 FLOAT 通道，C%4==0）对 int8 字节级 concat 完全等价，fg3 已用；rank-4 大图 TMA 会 rc=2/超时，rank-2 固定走 `concatFloat_normal` 任意尺寸可用（`xnnl_fg3_rt.cpp` 注释, `notes/o3-npu-perf-profile.md`）。1 个 concat 节点/op。 |
| Pad | `xnnlPadCreateGraph` 仅 FLOAT/HALF（无 int8）；H 维补零用 FLOAT-view concat 1 节点替代。 |
| Gather | `xnnlGatherCreateGraph` int8 可用，单输入；Gather K 行受 TMA 16-bit 维限制 ≤65536（K 超限模/回绕），大张量需手动分 chunk（fg3 D2S 4 节点；fg2 16 节点）。`gather.mida` 另有 8 个 `*TmaSt` 变体（同 11 参 ABI）未探。 |
| ScatterNd | `xnnlScatterNdCreateGraph(handle, sub, dataDesc, dataVA, indicesDesc, indicesVA, updatesDesc, updatesVA, outDesc, outVA, reduction)` 11 参；int8/uint8 reduction=0(NONE)；设计文档 §9 用 1 个 scatter 做 D2S（indices `[H*W,2]` int32 4.15MB @540x960，逐 16B 像素向量）→ 若成立 D2S 4 Gather→1 scatter（-3 节点，且 540x960 省 4.15MB? 仍支出）。需设备核实索引格式/性能（ops-graph 口径）。 |
| Slice/Crop | `xnnlCropCreateKernel`(kernel-node, 15 参) 用 crop.mida 14 个 `cropKernel*`(含 Int8, 13 参=4×u64+9×u32)；是拷贝/裁剪，不产生新数据，可用于裁掉 pad 行/切片但需额外输出 buffer 和节点；不如在 concat/conv 上游直接省掉。 |
| Transpose | `xnnlTransposeCreateGraph @0x5f6374` 校验通过但内部选不到 kernel → rc=3（全合法输入失败）；raw kernel-node 可走 transpose.mida 的 `Transpose1Byte/2Bytes/4Bytes`(9 参) 但需自建 TMA node，未探。 |
| Other | `xnnlQuantizeCreateGraph`(HALF/FLOAT→int8/uint8，fg3 relu 用)；`xnnlMathCreateGraph`/`xnnlActivationCreateGraph` 一元(f16/f32 only，int8 rc=1)；`xnnlSwizzleToLinear` broken；无 upsample/resize/deconv；gridSample f16 可替代 resize。 |

### 2.1 1×1 sparse 32×16 conv 替代 Gather 不可行
- conv 只有一个输入张量（权重 + in），无法同时读 a、b 两段离散内存；Gather/Concat 必须
  先把两段拼成一个连续缓冲区，或使用两个 conv 但 conv 输出不能累加到同一 buffer。
- 算力账：ADD_SHIFT 7 个 conv（540x960：level0 N0=522240×2 个 + level1 N1=130560×5 个），
  dense MAC = 2*522240*16*32 + 5*130560*16*32 = 534.8M + 334.2M = 869M MAC = 1.74 GFLOP；
  O3 200 TOPS int8 理论仅 ~8.7µs；即使 block-diagonal 只有 32/512 非零也无法利用（硬件
  dense 阵列不跳零）。真正开销是 ~104 节点 ×0.7–0.9ms 的调度/启动；因此方向应是**减节点**，
  不是减 MAC。

## 3. ADD_SHIFT 方案（节点数对比）

现状（540x960，Hp0=544/W0=960/Hp1=272/W1=480，Hpad>0）：
- fg2 (`xnnlc_fg2.py`): 104 物理 kernel 节点 = 72 Gather + 27 conv + 5 quant（12 gather ops 被
  xnnl 按 16 chunk/大张量拆分）。~71.3ms。
- fg3 (`xnnlc_fg3.py`, 另一位成员): 36 op = 17 conv + 9 concat(FLOAT视图) + 3×(2 relu) +
  4 D2S Gather；7 个 ADD_SHIFT 现在每个 = 1 concat(1 节点) + 1 conv(1 节点)，相比 fg2
  的 Gather(2/4/16 chunks)+conv 已砍掉 ~53 个 gather 节点。8x12/64x40 的 D2S K≤65536 只 1 gather。

本调查新增可砍项（均在 fg3 36 基础上）：
| 项 | 节点变化 | 条件 |
|---|---|---|
| ~~conv out dtype UINT8 融合 RELU~~ | ~~36→30 (-6)~~ **不可用** | 实测 UINT8 out 上界 255 无法 clamp 127；真实数据 3 个 relu 前 raw 有 6/52/17119 个值 >127（max 138/136/205），改 UINT8 与旧路径不一致 |
| D2S Gather 4 → ScatterNd 1 | 36→33 (-3) | scatter 支持 16B/像素向量 + 性能 ≤4 Gather；8x12/64x40 已单节点无收益 |
| Hpad concat / pair concat / 2-way concat | 每 op 1 节点 | 已做（fg3）。无法再融合进 conv（concat 列零重排已在权重里做掉，但 concat 仍占 1 节点） |
| 彻底去掉 concat？ | 不可行 | conv 单输入；两条流必须先落连续内存。 |

- 预期：relu 融合不可用后，fg3 36 只剩 scatter -3（540x960）可争取；每省 1 节点 ~0.7–0.9ms。
  8x12/64x40 已单 scatter/gather 节点，无进一步节点收益。
- note: conv epilogue ew 字段被强制 0，不能把 ADD_SHIFT 合并进相邻 conv，也无法用
  residual ADD。

## 4. 探针 `tools/npu/src/xnnl_conv_residual_probe.cpp`（已上真机，2026-12-16 20:19–20:24）

- 编译产物：`tools/npu/out/xnnl_conv_residual_probe`（NDK r27c clang++，-O2 -fPIE -pie）；
  推到设备 `/data/local/tmp/fsr4_npu/kn_add/`；运行：
```
LD_LIBRARY_PATH=/data/local/tmp/fsr4_npu/lib:/vendor/lib64:/system/lib64 \
  timeout 30 ./xnnl_conv_residual_probe --mode all
```
- 结构：1×1 identity conv，C=OC=16，int8 输入覆盖 [-128,127]，w_q=64/w_scale=1/64，
  in_scale=1/32，SDP xs per-chn = in_scale*wscale[oc] (1/2048)，cs=32*gain (out_scale=1/(32*gain))；
  每 case 先 `xnnlConvGetDataReorderSize`(weightSize=512, sdpSize=192) +
  `xnnlConvDataReorder`；alloc 后立即 `midaMemoryCacheStart/End`，写/读前后 flush。
  SDP 头实测 `sdp[0..7] = [0,0,0,0,0,32*gain,0,0]`（每-通道 xs 在追加数组）。
- **设备实测结果**（均 `xnnlConvCreateGraph -> 0`, instantiate 0, launch=0 sync=0）：

### 4.1 Epilogue act / ew 忽略（实测闭环）
`ea_ctrl={2,1,0,0,0,0,0,0,1,1}` vs `ea_act={2,1,1,5,1,1,1,1,1,1}`（act1=RELU, ewOp=ADD, ewS=1,
ewB=1, actS=1, act2=SIGMOID，SDP 头确实写入 `sdp[2]=1`）：
- 两 case 输出逐字节相同（act_vs_ctrl mismatch=0/128）；
- ctrl 输出 vs CPU clamp_i8(RNE(q)) mismatch=0/128。
→ **conv planner 确实把 act1/act2/ewOp/ewScale/ewBias/actScale 强制 DISABLE，与静态结论一致。**

### 4.2 out dtype=UINT8 语义（gain=1/2/3）
| gain | 期望 q*in | 实测 vs 候选 | 结论 |
|---|---|---|---|
| 1 | [-128,127] | clamp_u8(q) mismatch 0/128（q+128 候选 128 diff，wrap 65 diff） | 负值吞 0，正值保持 |
| 2 | [-256,254] | clamp_u8(q) mismatch 0/128；旧 clamp[0,127] 候选 33 diff | 128..254 原样保留（**不会**截到 127） |
| 3 | [-384,381] | clamp_u8(q) mismatch 0/128；旧 [0,127] 候选 41 diff | 上界饱和 **255**（如 q=381→255）；负值 0 |

→ **UINT8 out 精确语义 = `clamp(RNE(acc*xs*cScale), 0, 255)`（无 +128 偏移、无 wrap、
RNE 舍入），上界 255。**（SDP 头只有 `[xScale,xBias,ewScale,ewBias,actScale,cScale,cBias]`，
无 min/max/zp 字段；INT8 上界 127 且下界 -128，无法实现 [0,127] 双端 clamp；任何 affine+饱和
也不能模拟 clamp(q,0,127)，故 **UINT8 融合 ReLU 不可用**。）
- lead 给的真实 540x960 数据统计（lite_ref）：l1_e raw max=138（6 个 >127）、l2_e max=136（52 个）、
  l3_e max=205（17119 个，min=-290）→ 旧路径 clamp_i8 到 127 后再 relu，UINT8 路径保留 128..255，
  3 个 relu 都有不一致点 → **不可用**（除非改模型/算法规格，不在 bit-exact 范围）。
- `quant.mida` 的 `quantPerChannel__half__halfuint8_t` 等输入均为 HALF/FLOAT，无 int8→relu
  量化 kernel；`unary.mida` RELU 只有 Float/Half。无更短 relu 路径（仍 2 节点：cast conv + quant）。

### 4.3 UINT8 输入 + INT8 权重（u8in）
同一字节 ramp 0..255 分别以 inDesc dtype INT8(4) 与 UINT8(5) 跑 1×1 identity conv（out INT8）：
- `xnnlConvCreateGraph -> 0`（**接受**）；输出分别与预测对比：
  - INT8-in：输出字节 == 输入字节（signed identity，0 失配）；
  - UINT8-in：输出 == `clamp_i8(U)`（mismatch_vs_unsigned_clamp_i8=0/128；与 (U-128) 100% 不符）；
  - 对 U∈[0,127]：UINT8-in 与 INT8-in 输出逐字节**完全等价**（mismatch 0/65）。
→ **UINT8 输入按 unsigned (zp=0) 解释；对于 0..127 的字节值与 INT8 输入位级等价**（可供
  downsample/quant 等下游用 UINT8 输入直接接 relu 输出，但不减少 relu 自身节点）。

## 5. 证据文件索引

- `artifacts/xnnl/disasm/cr_conv_plan.txt`：`sub_588fc8` conv planner（0x587bf4..0x58a2cc 注释版；
  0x588614..0x588660 SDP enable；0x5886d0 调 sub_587474；0x588e.. TMA/SDP 输出）。
- `artifacts/xnnl/disasm/cr_conv_create.txt`：`xnnlConvCreateGraph` 12 参 & ctx 布局。
- `artifacts/xnnl/disasm/cr_conv_helpers.txt`：`sub_587bf4/588950/58c...` 等。
- `artifacts/xnnl/disasm/cr_epl_set_desc.txt` / `cr_epl_set_params.txt`：EpilogueDescriptor/Params。
- `artifacts/xnnl/disasm/xnnlConvDataReorder.txt`、`xnnlConvCreateGraph.txt`。
- `artifacts/xnnl/kernel_abi_all.json`：elf18 convSplitHW 20 参、elf25 dwConvGeneral 19 参。
- `notes/xnnl-conv-abi.md`（公式/描述符/实测）、`notes/xnnl-kn-add.md`（kernel-node add 调查）、
  `notes/xnnl-matmul-add.md`（matmul ew residual）、`notes/xnnl-fullgraph-design.md` §9（fg scatter/SDP）、
  `notes/o3-npu-perf-profile.md`（fg3 节点/耗时基线）。

## 6. 待办 / 阻塞

1. **设备时段**：向 lead 申请；当前 ops-graph 独占真机 profiling。拿到后先跑上面探针
   （`--mode all`，加 `timeout 30`），把输出追加到本文件 §4。
2. ScatterNd D2S 1 节点方案：索引语义/性能需 ops-graph 或本组在设备验证；若成功 fg3 36→30→27。
3. conv UINT8 out 若仅支持 clamp+offset(128) 或 wrap，则 relu 融合失败；备选：`xnnlQuantizeCreateGraph`
   只接受 FLOAT/HALF 输入，int8→uint8 relu 仍需 identity conv(INT8→HALF)+quant(2 节点)。
4. 如有设备时段且 UINT8 out 生效：需改 `xnnlc_fg3.py`/`xnnl_fg3_rt.cpp`（另一位成员的写域，
   由 lead 协调，不直接改）。
