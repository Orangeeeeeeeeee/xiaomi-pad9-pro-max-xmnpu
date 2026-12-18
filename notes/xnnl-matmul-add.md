# xnnlMatmulCreateGraph + ewData 残差作为 NPU 双目加法后备（O3 / bellv100）

日期：2026-12-16
库：`rom/vendor_root/lib64/libxnnl.so`（设备 `/vendor/lib64/libxnnl.so` md5 278c8a12...，一致）
探针：`tools/npu/src/xnnl_matmul_probe.cpp` → `tools/npu/out/xnnl_matmul_probe`
反汇编：`artifacts/xnnl/disasm/xnnlMatmulCreateGraph.txt`、`mm_paramcheck.txt`、`mm_policy.txt`、`mm_policy_tile.txt`、`mm_mm_reorder.txt`、`mm_mm_reorder_size.txt`、`mm_mmopimpl_ctor.txt`、`mm_buildnode.txt`、`mm_splitmn_head.txt`、`mm_gemm_splitmn_helpers.txt`、`mm_tensordesc.txt`

## 结论

1. **xnnlMatmulCreateGraph 实为 15 参（不是 16 参）**；第 7/8 参是 `ewDataDesc`/`ewDataPtr`（epilogue 第二操作数），第 9/10 参为保留（gw 描述符/指针，实测传 nullptr 可用），第 14 参 `bool transposedW`，第 15 参 `uint32_t` 标志（实测 0 可用）。
2. **早期通用 matmul 的 `midaStreamSynchronize` FWTimeout(10) 根因 = arg7/arg8 `ewDataDesc/ewDataPtr` 为 null**。隔离实验（M=K=N=64 f16，恒等权重）：
   - `basic`：ewDesc=null、ewPtr=null、epl=null → create/instantiate rc=0，**sync rc=10（10001 ms 超时）**；
   - `MM_EW=1 MM_EPL=0`：**只传 ewDesc+ewPtr（epl 仍为 null、无 ewOp）** → sync rc=0（0.830 ms），输出=in（4096/4096 匹配）——**仅补 ew 指针即解除超时**；
   - `MM_EW=1 MM_EPL=1 MM_EWOP=0`（epl ewOp=disable）→ sync rc=0（0.596 ms），匹配；
   - `MM_EW=1 MM_EPL=1 MM_EWOP=5`（epl ewOp=ADD）→ sync rc=0（0.771 ms），匹配 4096/4096。
   传了 ew 描述符+指针后（即使 ewOp=0 未启用），f16/int8、方阵/非方阵、transposedW=0/1 均 `createGraph rc=0 → instantiate rc=0 → launch rc=0 → sync rc=0`，CPU bit-exact。**不需要权重 reorder**，也未见 launch/TMA 参数配置错误。旧 o3 文档中“权重需 reorder”的假设在本库/本机 FW 上不是 FWTimeout 的原因（o3 实验的库版本/调用签名可能不同，需注意 16 vs 15 参差异）。
3. **恒等权重 + ewData 残差加法可用且在设备上逐位正确**：
   - HALF：`out = in + ew`（ewOp=5）与 `in - ew`（ewOp=6）bit-exact，支持任意 Matmul `W`（随机权重、`W` 转置两种布局）与任意 M/K/N（受维度上限），残差 shape 必须与输出一致 `[1,1,M,N]`。
   - INT8 输出（in/w/out=INT8，ew=HALF）等价于 **RNE（ties-to-even）+饱和到 [-128,127]**：65536 元素含 tie/±0.25/±0.5/±1.5/±100/127.5 的用例 65536/65536 逐位一致，其中饱和高位 1734 次、低位 592 次；大 shape 32768×16×16 和 32768×64×64 均 0 mismatch。
   - **ew 必须是 HALF**：ew=INT8 输出乱码（如 expected 4 got -128），不可用；`out=HALF, ew=INT8` 之前实测亦失败，`out=INT8, ew=HALF` 正常。因此残差操作数必须以 fp16 缓冲提供。
4. **无本路径所需的权重 reorder**；库中 `xnnlMatmulGetDataReorderSize`(0x5d3440)/`xnnlMatmulDataReorder`(0x5d27a8) 是 epilogue/SDP（scale）数据重排（o3 用于 per-channel SDP/GW 权重 scale），本路径不调用即可 bit-exact。

## 1. 精确 ABI（静态 + 真机双向确认）

`xnnlMatmulCreateGraph` @ `0x5d386c`：

```c
int xnnlMatmulCreateGraph(
    const xnnlHandle_t handle,          // x0
    midaSubgraph_t   subgraph,          // x1
    const xnnlTensorDescriptor_t inDesc,// x2   -> obj+0x30
    const void      *inPtr,             // x3   -> obj+0x50
    const xnnlTensorDescriptor_t wDesc, // x4   -> obj+0x38
    const void      *wPtr,              // x5   -> obj+0x58
    const xnnlTensorDescriptor_t ewDataDesc, // x6 -> obj+0x40
    const void      *ewDataPtr,         // x7   -> obj+0x60
    const void      *gwDesc_or_rsvd,    // stack [sp+0] -> obj+0x68 (传 nullptr)
    const void      *gwPtr_or_rsvd,     // stack [sp+8] -> obj+0x70 (传 nullptr)
    const xnnlTensorDescriptor_t outDesc,// stack [sp+0x10] -> obj+0x48
    void            *outPtr,            // stack [sp+0x18] -> obj+0x78
    const xnnlEpilogueDescriptor_t eplDesc, // stack [sp+0x20] -> obj+0x80
    const bool       transposedW,       // stack [sp+0x28] byte -> obj+0x88
    const uint32_t   flag               // stack [sp+0x30] -> obj+0x8c
);
```

- 生成的头文件声明 `docs/generated/xnnl_api.h:141` 与此一致（15 参）。o3 旧文档的“16 参”多列/错位了一参（待对照其库），以本库反汇编+实测为准。
- 参数到内部对象（`ParamCheck` 0x5cf8c0 直接读取，字段偏移）：`+0x20` handle、`+0x28` subgraph、`+0x30/0x38/0x40/0x48` in/w/ew/out desc、`+0x50/0x58/0x60/0x70/0x78` in/w/ew/gw/out 指针、`+0x80` epl desc、`+0x88` transposedW、`+0x8c` flag、`+0x148/0x14c/0x150` M/K/N。
- `xnnlMatmulCreateGraph` 内顺序：`ParamCheck(obj,1)` @0x5cf8c0（3 次不同 desc 检查）→ `PolicyFunc(obj,1)` @0x5d23e4（3 次）→ builder @0x5d20d8 → 根据策略分派 `0x5d53dc`（SpecializedN）或 `0x5d871c`（SplitMN, w1=1）。

## 2. ParamCheck（0x5cf8c0 起，`mm_paramcheck.txt`）

- 必需非空：inDesc、wDesc、outDesc；handle→ `handle_` 错误串等；非空检查错误串：`handle_ == nullptr`、`graph_ == nullptr`、`input_ == nullptr`、`weight_ == nullptr`。
- rank=4、layout=NHWC（`vendor/xring/ai/xnnl/bellv100/src/layers/matmul.cpp` 错误日志行号 159..205）。
- shape：in `[1,1,M,K]`、out `[1,1,M,N]`、ew `[1,1,M,N]`（out 与 in 的 dim0/1/2 一致）；weight `tw=0: [1,1,K,N]`，`tw=1: [1,1,N,K]`。
- dtype：in/w/out/ew 支持 `HALF(1), INT8(4), UINT8(5), INT16(6), UINT16(7)`（实测覆盖 HALF、INT8）。
- 维度上限：
  - `M <= 0x8000`：否则日志 `M_ > kTmaGlobalStridesMNK`（0x3e1b2）返回 rc=2；
  - `K <= 0x8000`：否则 `K_ > kTmaGlobalStridesMNK`（0x2eb8b）rc=2；
  - 实测 `M=32768` OK、`M=32769` rc=2（K=N=16）。K 同理应为 32768 上限。
  - N>0x8000 走特殊分支：要求 `transposedW==1`，否则日志 `N=%d should transposed weight, out N bytes:%d is not divisible by %d`（0x1f8d1）并需 N 的字节数整除 64；且该分支要求 `ewDataPtr==nullptr`（错误串 `ewDataDesc_ != nullptr` 位于 0x43e82；对应 N<=0x8000 普通 SplitMN 路径则要求 ew 成对提供）。
- eplDesc 非空时：act1Op=0、act2Op=0、ewOp∈[0,6]、actScaleMode=0（否则拒绝）。
- ew 结构：`ewDataDesc`（obj+0x40）/`ewDataPtr`（obj+0x60）。N≤0x8000 普通路径下，仅传 ewDesc+ewPtr（epl=null）即可正常执行，不传则 sync FWTimeout=10。`ewDataDesc_ != nullptr`（0x43e82）与 `ewData_ != nullptr` 两个错误串出现在 N>0x8000 特殊分支，表示该分支要求 ew 两者均为 null；普通路径下“只给 desc 不给 ptr（或反之）”的行为未单测。

## 3. PolicyFunc（0x5d23e4）与分派

- 读取 `[obj+0x148/0x14c/0x150]`=M/K/N，把 M/N 复制到 `+0x164/+0x16c`，设 `+0xd4 = 0x20000`（kTmaGlobalStrides 阈值/默认 tile），调用辅助 0x5d0508 计算 tile/block；日志 `blkN_=%d N_=%d`（0x19875）。
- 辅助 0x5d0508 写策略模式 `obj+0x174`：
  - 0 = SplitMN（默认，N≤0x8000 且总维度不超限时的路径；builder 0x5d871c）
  - 1 = SpecializedN（N>0x8000 分支；builder 0x5d53dc）
  - 2 = 错误/拒绝分支（createGraph 打印 `xnnl error! condition` 并返回 2）。
- createGraph 分派（0x5d410c 起）：mode==1 → `0x5d53dc`；mode==2 → 日志并 rc=2；否则 → `0x5d871c`(SplitMN)。
- 本轮所有可用用例（N≤64）均走 SplitMN 0 路径。

## 4. Epilogue 描述符（`xnnlSetEpilogueDescriptor` 0x5717c4 / Create 0x5714e8 附近）

`xnnlSetEpilogueDescriptor(ep, xScaleMode, xBiasMode, act1Op, ewOp, ewScaleMode, ewBiasMode, actScaleMode, act2Op, cScaleMode, cBiasMode)` 写入字段：

| 偏移 | 字段 | 入参序 |
|---|---|---|
| +0x00 | act1Op | 4 |
| +0x04 | act2Op | 9 |
| +0x08 | ewOp | 5 |
| +0x0c | xScaleMode | 1 |
| +0x10 | xBiasMode | 2 |
| +0x14 | ewScaleMode | 6 |
| +0x18 | ewBiasMode | 7 |
| +0x1c | actScaleMode | 8 |
| +0x20 | cScaleMode | 10 |
| +0x24 | cBiasMode | 11 |

- 枚举：`xnnlEwOp_t{DISABLE=0,CAST=1,MUL=2,MIN=3,MAX=4,ADD=5,SUB=6}`；`xnnlEpilogueDataMode_t{DISABLE=0,PER_TENSOR=1,PER_CHANNEL=2}`。
- 实测有效：`xScaleMode=...=0`（全 disable），只改 `ewOp=5`（ADD）或 `6`（SUB），配合 arg7/8 ew 指针即可；MUL 尚未单测。
- `xnnlSetEpilogueParams(params, xScale, xBias, ewScale, ewBias, actScale, cScale, cBias)`（0x5717c4，7 个指针写入 params+0x00..+0x30；params 56B）。未跑通 scale 模式，走默认常量缩放。

## 5. 权重重排 API 调查

导出符号（`llvm-objdump -T` / `artifacts/xnnl/xnnl-exports*.txt`）中 matmul 相关：

- `xnnlMatmulGetDataReorderSize` @0x5d3440、`xnnlMatmulDataReorder` @0x5d27a8：**epilogue/SDP 数据重排**（o3 shim 的 d3/p3/d4/p4 即 SDP/GW 数据；内部创建 xnnlEpilogueParams、调用 0x56f428/0x557380 写 SDP 与 GW scale 缓冲；日志 `weightDesc->groupwiseCnt=%d reroderedGwScale=%p`）。对 f16 或 int8 恒等权重 + ew 残差 **无需调用**（实测 bit-exact）。
- 内部 kernel-node 重排：`xnnlGetGemmSplitMNKernelReorderSize`/`xnnlGemmSplitMNKernelReorder`/`xnnlAddGemmSplitMNKernelNode`（0x666638 附近，见 `mm_gemm_splitmn_helpers.txt`）——SplitMN GEMM 内核节点的 TMA/布局重排辅助，非通用权重格式重排；本轮未使用。
- 另有 `xnnlGetMatmulRopeQuantKernelReorderSize`/`xnnlMatmulRopeQuantKernelReorder`（RoPE/量化权重路径）。
- 结论：**没有暴露给应用层的 matmul 权重 transpose/reorder API**；权重直接以 int8/f16 原布局传入，`transposedW` 布尔切换 K×N / N×K。

## 6. 真机测试矩阵（设备 192.168.233.158:5555，O3 NPU）

命令模板：

```sh
adb -s 192.168.233.158:5555 push tools/npu/out/xnnl_matmul_probe /data/local/tmp/fsr4_npu/matmul/
adb -s 192.168.233.158:5555 shell 'cd /data/local/tmp/fsr4_npu/matmul && \
  env LD_LIBRARY_PATH=/data/local/tmp/fsr4_npu/lib:/vendor/lib64:/system/lib64 \
  [MM_M=.. MM_K=.. MM_N=.. MM_DT_IN=.. MM_DT_W=.. MM_DT_OUT=.. MM_DT_EW=.. MM_TW=..] \
  timeout 30 ./xnnl_matmul_probe <mode>'
```

`MM_DT`: 1=HALF, 4=INT8。`mode`: `basic`、`add`（恒等权重+ew ADD）、`add_tw`、`sub`、`add_i8`、`rne`（含 tie/饱和统计）。

关键结果（每例独立进程，`createGraph rc` / `instantiate rc` / `sync rc` 均 0，除非注明）：

| 用例 | 配置 | 结果 |
|---|---|---|
| 基础 f16（ew 缺失） | 64³, f16, ew=null,epl=null | create 0, instantiate 0, launch 0, **sync rc=10 FWTimeout** |
| A 仅 ew（MM_EW=1, MM_EPL=0, epl=null） | 64³, f16, 恒等权重 | sync 0 (0.830 ms)，4096/4096 |
| B ew+epl 但 ewOp=0（disable） | 64³, f16, 恒等权重 | sync 0 (0.596 ms)，4096/4096 |
| C ew+epl, ewOp=5（ADD） | 64³, f16, 恒等权重 | sync 0 (0.771 ms)，4096/4096 |
| add（恒等权重 + ew ADD） | 64×64×64, HALF in/w/out/ew | sync 0 (1.089 ms)，4096/4096，max_err=0 |
| add，M=32768 K=N=16 | HALF | sync 0 (1.405 ms)，524288/524288，max_err=0 |
| add，M=32768 K=N=64 | INT8 in/w/out, ew HALF, ewOp=5 | sync 0 (1.257 ms)，2097152/2097152，max_err=0 |
| add，M=32768 K=N=16 | INT8 in/w/out, ew HALF, ewOp=5 | sync 0 (0.915 ms)，524288/524288，max_err=0 |
| add_tw（tw=1） | 64³ f16 | 匹配（先前实测 4096/4096） |
| sub（ewOp=6） | 64³ INT8 out/ew HALF | 4096/4096 匹配 |
| add_i8（ew=INT8） | 64³ 全 INT8 | 乱码：匹配 12/4096，expected 4 got -128 |
| rne（tie+饱和） | M=1024 K=N=64, INT8 out/ew HALF | 65536/65536，RNE-STATS: rne 2678, floor 2571, trunc 2572, half_away 2576, sat_hi 1734, sat_lo 592 |
| 非方阵 f16 add（tw=0/tw=1，随机权重） | M=16 K=16 N=64 | 两布局均 1024/1024，max_err=0 |
| 上限测试 | M=32768 OK；M=32769 K=N=16 | createGraph rc=2（对应 `M_ > kTmaGlobalStridesMNK`） |

注：`RNE-STATS` 中 `rne` 是逐位相等数，`half_away`/`floor`/`trunc` 仅统计非一致舍入的取值方向，最终对拍结果为 0 mismatch。

## 7. 对 FSR ADD_SHIFT（7 个双目 add）的可行性含义

FSR 语义 `add_q(a,ea,b,eb,eo) = clamp_i8(RNE((a·2^ea + b·2^eb)/2^eo))`。硬件本路径提供：

`y = clamp_i8(RNE(Σ_k in[r,k]·W[k,n] + ew[r,n]))`，输出/舍入确认 RNE+饱和；`ew` 必须 fp16，形状 `[1,1,M,N]`。

- 恒等权重 `W = I_N`（int8/f16）即可做 `RNE(x + ew)`；`W` 可同时充当 matmul 操作数缩放：`W = 2^k · I`（k≤6，避免 int8 溢出）得到 `RNE(2^k·x + ew)`。
- 7 个 add 的映射（`x0` 为图输入，可 host 侧直接准备 HALF 副本；中间 int8 张量要作为 ew 需 fp16 缓冲）：
  - `r`（`RNE(f1 + x0/2)`）：`in=f1`（int8 恒等 W），`ew=half(x0)·0.5`；host 可准备，或插入一次 int8→HALF 恒等转换。
  - `e0_lo/e0_hi`（`RNE(f2_lo(d0_lo) + d0_lo/2)`）：`in=f2_lo`，`ew=half(d0_lo)·0.5`；需要把前级 conv 输出转为 HALF（增加 1 个恒等 conv/cast 节点，或把对应 conv 的输出 dtype 改成 HALF/scale 0.5，需验证 conv HALF 输出语义）。
  - `z3_lo`、`up_sum`/`D2S_ADD` 等同理，`ew=half(另操作数)`。
  - `z3_hi`（`RNE(f3_hi + 2·b)`）：两种方式——(a) 对调：`in=b`、`W=2·I`（int8）、`ew=half(f3_hi)`；(b) `in=f3_hi`、`ew=half(2b)`。
- 约束/风险：
  1. **M ≤ 32768**（ParamCheck 0x5d008c，`M_ > kTmaGlobalStridesMNK`）；若某 add 的空间元素数 `H·W > 32768`，需沿行切分成多个 matmul 节点（每个 M≤32768）或改用其他方案。K=N 同样 ≤32768。
  2. ew 必须是 fp16 且与 out 同 shape `[1,1,M,N]`（NHWC，末端连续），额外占 2 字节/元素显存。
  3. 每个 add 至少 1 个 matmul 节点（外加把 int8 中间结果变 fp16 的转换节点/或 host 预转换）；weight I 可共享常量。
  4. 性能（含 instantiate+launch+sync）~0.9–1.4 ms/次（32768×{16,64}²），多次 add 累积开销需按 FSR 实际 tensor 形状评估；AOT/图内共享实例化可能摊薄。
  5. `transposedW` 与布局均可用；非方阵/随机权重已验证通用性；但 ew 仅测 HALF，且 scale/bias epilogue 模式未启用（默认常量）。

## 8. 阻塞项 / 后续

- 需要把「int8 中间张量→fp16」的转换节点验证（如恒等 conv 输出 HALF、xScale=1/0.5 的语义），或确认能否在 `xnnlMatmulCreateGraph` 内通过 xScale/epilogue 模式（per-tensor/per-channel）直接缩放 ew，以省去转换节点。
- 尚未实测 epilogue scale 模式（xScaleMode/ewScaleMode/cScaleMode + xnnlSetEpilogueParams）与 `xnnlMatmulDataReorder`；如需 `2^eo` 除法或 per-channel coeff 可能用到，但复杂度高、有 FW 风险。
- M>32768 的高分辨率张量需切块方案确认（多节点同一 subgraph 或多次调用），以及全图 27 ops 的实例化/调度细节属其他任务。

## 9. 优化阶段补充实测（2026-12-16 21:25–21:27，探针 `tools/npu/src/xnnl_matmul_add_probe.cpp` → `tools/npu/out/xnnl_matmul_add_probe`，md5 ad6ab13727896d2d0f1062ccd36e8bcc）

> 说明：本节所有大 M 测试都在同一 subgraph 内把行切成 ≤32640 的 chunk，每 chunk 一个 `xnnlMatmulCreateGraph` 节点，再统一 instantiate + launch/sync；`out INT8 无 ew` 仍传 dummy HALF ewDesc/ewPtr + eplDesc=null（ew 为 null 会 FWTimeout，见 §6）。频率由 `/sys/class/devfreq/npu_freq/governor` + `max_freq` 控制：1530MHz=performance，440MHz=powersave；测后已 restore（`gov=npu_freq_qos max=1530MHz cur=440MHz`）。

### 9.1 A：INT8 恒等 matmul（out INT8，无 ewOp）

- 单节点上限实证：`xnnlMatmulCreateGraph(M=522240,K=32,N=32)` → **rc=2**；`(M=261120,K=64,N=64)` → **rc=2**（ParamCheck 0x5d008c `M > 0x8000`；对象布局见 §2，M 只能放 dim[2]，batch/H 强制 1 无法换维度规避）。
- 分块后结果 **逐位一致**：`.xnnl_matmul_add_probe a1/a2 4 <perf> 3`：
  - a1：M=522240, K=N=32 → 16 节点，match 16711680/16711680 hash 0x1def476cd8d59383
  - a2：M=261120, K=N=64 → 8 节点，match 16711680/16711680 hash 0x08f8a47c40028b83
- 计时（launch+sync 均值；单位 ms）：

| mode | 节点 | 1530 P0 | 1530 P2 | 440 P0 | 440 P2 |
|---|---|---|---|---|---|
| a1 (M=522240,K=N=32) | 16 | 1.569 (min1.418) | 1.505 | 3.784 | 2.700 |
| a2 (M=261120,K=N=64) | 8 | 1.946 | 2.375 | 3.264 | — |

- 结论：INT8→INT8 恒等通路可用、结果精确，但吞吐受 **M≤32768/节点** 限制必须切 16/8 节点；16 个节点一次 sync 仅 1.5–3.8 ms（含 16 节点调度），远低于同数据量 cast conv+quant 的量级（待与 fg3 逐节点实测对齐）。

### 9.2 B：ewOp=MAX(4)/MIN(3) + HALF ew（单节点 relu 语义）

`.xnnl_matmul_add_probe b 4 0 3`（ewOp=4 MAX，M=128,K=N=32，ewDesc HALF [1,1,128,32]，ew 内容 4 组：0 / -100 / 127 / 混合）全部 **4096/4096 逐位一致**：

- ew=0：out=0..127（zeros=2065, pos=2031，neg=0）→ `clamp_i8(RNE(max(acc,0)))`，等价 ReLU 且输出 0..127。
- ew=-100：out 最小 -100（neg=2048）→ `clamp_i8(max(acc,-100))`。
- ew=127：out 全 127。
- ew=mixed：out min=-128 max=127。
- `bmin`（ewOp=3 MIN）：ew=0 → out -128..0（若 acc 负则保留）；ew=-100 → out 全 -100（全 ≤ -100 取 -100）；ew=127 → out -128..127（acc≤127 取 acc）。全部 4096/4096 一致。
- **语义确认**：`out_int8 = clamp_i8(RNE( max/min(acc_int8?, ew_f16) ))`（MAX/MIN 在反量化后的同一数值域比较，out 再做 int8 饱和）。计时：1530 P0 0.433ms（4 组合并一张图，M=128）；440 P0 0.719ms。
- **scale 模式标志测试**（`bmodes 4 0 2`，ewOp=4，15 种 xs/xb/ews/ewb/cs/cb ∈{0,1,2} 组合，未设置 descriptor quant param）：全部 **4096/4096 一致且 hash 相同**（0x9616a473541cc39d）→ 只改 epilogue 的 mode 枚举值（没有通过 `xnnlSetTensorDescriptorQuantParam` 挂 scale/zp 时）不影响结果；scale/bias 的实际效果需配合 descriptor 量化参数才生效，本日未测出数值差异。

### 9.3 C：ewDesc dtype=INT8（ewOp=5 ADD / 4 MAX）——不可用

- ParamCheck **接受** INT8 ewDesc（create rc=0、instantiate rc=0、launch/sync rc=0，无 FWTimeout），但输出 **数值错误**：
  - `c_add`（M=128,K=N=16，ewOp=5，ew INT8）：仅 308/2048 一致；got 多为 ±128/127（如 exp=-54 got=127、exp=36 got=-128）。
  - `c_max`（同形状，ewOp=4，ew INT8）：549/2048 一致；got 127/-99/-46 等。
- 两节点链 `c_chain`（`r=matmul(f1,W=2I,ew=x0 INT8 ADD)`，`out=matmul(r,I,ew=d2s INT8 ADD)`）：节点创建/实例化/同步均 rc=0，但 r 299/2048、out 285/2048 一致 → 错误来自 INT8 ew 数据通路本身，不是 createGraph 拒绝。
- 结论：**INT8 ew 被校验器放行但内核按错误格式读取（疑按 HALF 字节解释），不可用于替换 int8 加法**；两个 INT8 输入做逐元素 sum 仍必须走 **HALF ew**（需把其中一个 int8 操作数转 HALF，+1 转换节点）。

### 9.4 D：按 V3 形状的替代概念耗时（逐位对拍全通过）

节点数 = 每 op 的 ceil(M/32640)：

- `d1`（3 个 ReLU：relu_m1 M=522240 K=N=32 ×1 + relu_m2/m3 M=130560 K=N=64 ×2）：节点 16+4+4=**24**；全部 match 100%；节点=24；1530 P0 **2.590ms** / P2 3.076ms；440 P0 5.054ms / P2 4.392ms。
- `d2`（2 个 L0 add：add_r、add_out，均 M=522240 K=N=16，恒等 W + HALF ew，ewOp=5）：节点 16+16=**32**；match 8355840/8355840 ×2；1530 P0 **1.843ms** / P2 2.387ms；440 P0 3.544ms。
- `d3` = d1+d2：节点 **56**（24+32）；1530 P0 **4.507ms** / P2 3.702ms；440 P0 7.102ms / P2 4.944ms。
- 重要保留：d2 是**概念验证**（恒等权重 + ew=HALF 操作数）；真实 add_r/add_out 的 1x1 conv 权重含通道映射/shift，且第二操作数是 int8 中间张量时需要额外 int8→HALF 转换节点（d2 未计入），故 d1/d2/d3 只证明数值可行与量级，不是最终端到端节点数。

### 9.5 测试命令（设备 192.168.233.158:5555）

```
adb push tools/npu/out/xnnl_matmul_add_probe /data/local/tmp/fsr4_npu/matmul/
adb shell 'cd /data/local/tmp/fsr4_npu/matmul && export LD_LIBRARY_PATH=/data/local/tmp/fsr4_npu/lib:/vendor/lib64:/system/lib64 && \
  ./xnnl_matmul_add_probe setfreq perf1530 && \
  ./xnnl_matmul_add_probe a1 4 0 3 && ./xnnl_matmul_add_probe a2 4 0 3 && \
  ./xnnl_matmul_add_probe b 4 0 3 && ./xnnl_matmul_add_probe bmin 4 0 3 && \
  ./xnnl_matmul_add_probe bmodes 4 0 2 && \
  ./xnnl_matmul_add_probe c_add 4 0 3 && ./xnnl_matmul_add_probe c_max 4 0 3 && ./xnnl_matmul_add_probe c_chain 1 0 1 && \
  ./xnnl_matmul_add_probe d1 4 0 3 && ./xnnl_matmul_add_probe d2 4 0 3 && ./xnnl_matmul_add_probe d3 4 0 3'
```

### 9.6 对 V3 的判定建议

- relu 单节点化：**可精确**（MAX + HALF ew=0），但 3 处 relu 需 24 个 matmul 节点（M 切块硬限），总耗时 2.6–5ms@1530、4.4–5ms@440；需与现有 3×（cast conv+Quantize）6 节点实测比较才能决定是否划算；且 relu 需要输出为 INT8，与 V3 里 relu 后接的 int8 张量一致。
- 双输入 int8 add 单节点化：**不可行**（C 的 INT8 ew 失败）；HALF ew 方案需要先转 HALF，节点数爆炸（16+16）且 add_r/add_out 还需处理权重 shift，收益需对照现有 concat+conv 实测。
