# xnnl fg-semantics 实测（conv int8→HALF、ScatterNd/Gather rank2、单 subgraph 多节点）

探针：`tools/npu/src/xnnl_fg_semantics_probe.cpp`（约 1450 行）→ `tools/npu/out/xnnl_fg_semantics_probe`
设备目录：`/data/local/tmp/fsr4_npu/fg/`（只读系统分区，仅推此目录；每个 alloc 后 CacheStart+CacheEnd）
子命令：`cast`（A）、`quant`（Quantize dtype/layout 矩阵）、`scatter`（B ScatterNd）、`gather`（B Gather）、`chain`（C1/C2/C3）、`time`（C4）；`all` 全跑。

## 复现命令

```bash
CC=tools/android-ndk-r27c/toolchains/llvm/prebuilt/linux-x86_64/bin/aarch64-linux-android35-clang++
$CC -std=c++17 -O2 -fPIE -pie -Wl,--dynamic-linker=/system/bin/linker64 \
    -Wl,--allow-shlib-undefined -Wl,-rpath,/vendor/lib64:/system/lib64 -ldl \
    -o tools/npu/out/xnnl_fg_semantics_probe tools/npu/src/xnnl_fg_semantics_probe.cpp
adb -s 192.168.233.158:5555 push tools/npu/out/xnnl_fg_semantics_probe /data/local/tmp/fsr4_npu/fg/
adb -s 192.168.233.158:5555 shell 'cd /data/local/tmp/fsr4_npu/fg && \
  LD_LIBRARY_PATH=/data/local/tmp/fsr4_npu/lib:/vendor/lib64:/system/lib64 timeout 30 \
  ./xnnl_fg_semantics_probe all'
# 错误日志在 logcat（tag [XNNL]），不在 stdout/stderr：
adb -s 192.168.233.158:5555 shell 'logcat -c; <run>; logcat -d | grep "\[XNNL\]"'
```

## 关键 ABI 坑（本轮最重要发现）

**xnnl 的 desc（tensorDesc / convDesc / padDesc / epilogue desc / epilogue params / quant scale 等）只保存调用者传入数组/标量的指针，不拷贝内容。**
这些数组必须在 desc（乃至已创建节点/子图）的整个生命周期内保持有效。

- 探针里 `mkdesc()` 现在把 dims 复制到 `new int[rank]` 再传给 `xnnlSetTensorDescriptor`。
- `conv_prepare()` 的 `ksize/strv/padv/dilv`、`in_dims/w_dims/out_dims` 用 `static` 数组；`xs/xb/wscale/in_scale/out_scale/ews/ewb/acts/cs/cb` 存在 `conv_inst`（生命周期覆盖 create/instantiate/launch）。
- 否则的典型症状（已验证）：
  - `conv_reorder()` 恒返回 1，logcat 报 `[conv.cpp:414]: condition: convDesc_->kernelSize[id] != weightDesc_->shape[id + 1]`（栈数组被编译器复用覆盖）。
  - ScatterNd 校验器报 `[scatter_nd.cpp:86]: updatesDesc_->rank != (indicesDesc_->rank - 1 + inputDesc_->rank - rank_indices)`（indices dims 被覆盖导致 rank_indices 读成垃圾）。
- 失效栈数组时的崩溃排查：stdout 缓冲会在 SIGSEGV 时丢尾部，`setvbuf(stdout, nullptr, _IONBF, 0)` 已在探针 main 中设置；日志一定查 logcat。

## 可复用 conv 配置（对齐 `tools/npu/src/xnnl_rt.cpp` 的 init_conv）

`conv_prepare()` 实测成功（复用于 A/B/C 全部测试）：

- convDesc：`nbDims=4`，ksize `{KH,KW,1,1}`，pad `{P,P,P,P}`，stride `{S,S,1,1}`，dil `{1,1,1,1}`，`set_conv_desc(cd,4,ksize,padv,strv,dilv,1,0,0,0)`。
- 输入 desc：`[1,Hp,Wp,IC]` NHWC INT8；权重 desc：`[OC,KH,KW,IC]` NHWC INT8（权重布局 `[OC][KH][KW][IC]`，1×1 identity 即 `w[oc*IC+ic] = (oc==ic)`）；输出 desc：`[1,OHp,OWp,OC]` NHWC，dtype=INT8 或 HALF。
- 量化：`set_quant(di, false,false, &in_scale(=1.0f), nullptr, FLOAT, FLOAT)`；`set_quant(dw, true,false, wscale(=2^-shift 的 OC float 数组), nullptr, FLOAT, FLOAT)`；输出 INT8 时 `set_quant(dout,false,false,&out_scale(=1.0f),nullptr,FLOAT,FLOAT)`（输出 HALF 时 set_quant 与否结果相同）。
- Epilogue：`ea[10] = {2,2,0,0,1,1,1,0,1,1}`（xScaleMode=PERCHN, xBiasMode=PERCHN, ewScale/ewBias=1/0, actScale=1, cScale=1, cBias=0）；`set_epl_params(ep, xs[OC], xb[OC], &ews=1, &ewb=0, &acts=1, &cs=1, &cb=0)`，`xs[oc]=2^-shift`，`xb[oc]=bias[oc]*2^-shift`。
- Padding/tiling 搜索：对 `dh,dx ∈ [0,16]` 找第一个 `(H+dh+2P-KH)%S==0 && (W+dx+2P-KW)%S==0` 且 `conv_reorder_size()==0 && s1>0` 的 `Hp=H+dh, Wp=W+dx`；本次全部 1×1 / S=1 / P=0 用例取 `Hp=H, Wp=W`，`s1=wsize`，`s2=320`（sdp 大小）。
- `conv_reorder(cd, di, dw, w_host, nullptr, nullptr, dout, epl, ep, wdst, sdp)` 产出 `wdst[s1]` 与 `sdp[s2]`，各自 alloc 设备 buffer、cache start 写、cache end。
- 建节点：`xnnlConvCreateGraph(h, sub, /*l2b*/0x100000, cd, di, in_va, dw, w_va, epl, sdp_va, dout, out_va)`。
- 同一 sub：`sub_create` → 多次 `conv_create`（/其他节点）→ `sub_instantiate` 一次 → `stream_launch(exec,&lc,stream)` + `stream_sync`；`lc.cu_num=1, performance_level=0, ddr_ratio=1.0, fw_timeout=10000`（`FG_CU`/`FG_PERF` 可覆盖）。

## A) conv int8 → HALF 语义（子命令 `cast`，全部通过）

### A1 恒等 cast（1×1 conv，identity weight，bias=0，shift=0 → xs=1, xb=0, cScale=1）

| 用例 | 配置 | 结果 |
|---|---|---|
| A1_c16_noq | C=16, H=W=16, outq=0 | `identity_cast HALF match=4096/4096 canary_ok=1` |
| A1_c16_q | C=16, H=W=16, outq=1 | 4096/4096 canary_ok=1 |
| A1b_c32_q | C=32, H=W=8, outq=1 | 2048/2048 canary_ok=1 |

输入序列覆盖 int8 全值域 `((i%256)-128)`；期望 `f16((float)inlog[i])` 逐位比较。结论：**int8 输入/权重、HALF 输出时，在 shift=0、xScale=1、bias=0 下输出与 `f16(int8 输入值)` 逐位一致**；enable `set_quant(dout)` 无影响。

### A2 producer 风格（1×1 conv 16→32，shift=9，非零 bias）

配置：H=W=8，IC=16，OC=32，随机 int8 权重 `w[oc*16+ic]=((oc*7+ic*13+3)%255)-127`，`bias[oc]=((oc*37)%701)-350`（int32 域），`xs[oc]=2^-9=0.001953125`，`xb[oc]=bias[oc]*2^-9`（xb0=-0.683594：bias[0]=-350），out dtype HALF。

两个用例 `A2_prod_noq`（out_quant=0）与 `A2_prod_q`（out_quant=1）结果完全相同：

```
outputs=2048 sum=[135087,-88886] clamp_lo=84 clamp_hi=100 canary_ok=1
cand raw_f16=2048  f16(clamp_rne)=92  f16(rne_unclamped)=112
     f16(clamp_rha)=92  f16(rha_unclamped)=112  f16(f32_nearbyint_clamp)=92
```

**精确结论**：HALF 输出 = `f16( (acc_int32 + bias_int32) * 2^-shift )`，即 f32 实数域直接转 half，**不 clamp 到 int8 范围，也不做 RNE/RHA 取整**。`acc` 为整数累加（未乘 xs），在 epilogue/SDP 中乘 `xs[oc]=2^-shift` 并加 `xb[oc]=bias*2^-shift`，然后直接按输出 dtype（HALF）写回。`clamp_lo=84, clamp_hi=100` 说明有 184 个输出真实值超出 int8 范围（>127 或 <-128），但仍以原始实数保留在 HALF 中（例如 135087/512=263.84）。因此：
- 恒等 cast（A1）可作 int8↔HALF 数据搬移/反量化；
- 1×1 producer 风格 conv 输出 HALF 时，下游 RELU/Quantize 得到的正是未截断实数的正确结果（L7(c) 直接 HALF 融合路径成立，不会出现 clamp-to-int8 后 relu 的 0.298%/0.310%/0.500% 偏差）。

## B) ScatterNd / Gather rank2（子命令 `scatter`、`gather`）

### ScatterNd — 签名（11 参，反汇编 0x5ee6e8 确认）与约束

```c
int xnnlScatterNdCreateGraph(void *h, void *sub,
                             void *inDesc, void *inPtr,
                             void *indicesDesc, void *indicesPtr,
                             void *updatesDesc, void *updatesPtr,
                             void *outDesc, void *outPtr,
                             int reduction);
```
- 校验器 0x5ec438（logcat 条件）：全部指针非空；所有 desc rank 1..6；`out.dtype==in.dtype`、`updates.dtype==in.dtype`、`indices.dtype==INT32(8)`；`indices.rank>=1`；`updates.rank == indices.rank - 1 + in.rank - indices.shape[last]`；`updates.shape = indices.shape[:-1] + in.shape[indices.shape[-1]:]`；`out.shape == in.shape`；`reduction` 必须为 0（`XNNL_REDUCE_NONE`），其他返回 **rc=2**；语义是 `out = copy(in)` 再对每个 index 写入 updates（overwrite；原地时先复制 in 到 out 为 no-op）。
- 注意 `indices` 的最后一维语义是“索引元组长度”（通常 1），不是索引个数。indices desc 必须 `LAYOUT_LINEAR`（NHWC 对 indices 被拒 rc=1）。
- 内核：elf07 `scatter_nd.mida` 8 个核（F16/F32/U8/S8/U16/S16/U32/S32）。
- `indicesDesc` 用 `mkdesc({K,1}, 2, LAYOUT_LINEAR, DT_INT32, ...)`；`updatesDesc` 与 data/out 同 layout（实测 LINEAR 和 NHWC 均可）。

实测（全部 rc=0，逐位对拍）：

| 用例 | 配置 | 结果 |
|---|---|---|
| B1_inplace_line | rank2 [16,16] int8，indices [8,1] int32 = {0,2,..,14}，updates [8,16] int8，outPtr==inPtr，LINEAR | match=256/256 canary_ok=1 |
| B1b_inplace_nhwc | 同上但 layout=NHWC | 256/256 canary_ok=1 |
| B1c_separate_line | 独立 out buffer | 256/256 canary_ok=1，input_unchanged=1 |
| B2_partial_K4of16 | rows=cols=16，K=4，indices={15,0,7,3}，独立 out（未更新行保留 base/零填） | 256/256 canary_ok=1 input_unchanged=1 |
| B2b_partial_inplace | K=4 非单调 indices，outPtr==inPtr | 256/256 canary_ok=1 |
| B3_chain_sep | 两节点链：node1 写偶数行 {0,2,..14} → 独立 mid；node2 读 mid 写奇数行 {1,3,..15} | rc1=0 rc2=0 final 256/256 mid 256/256 canary_ok=1 |
| B3b_chain_inplace | 两节点链原地（同一 VA 覆盖） | rc1=0 rc2=0 final 256/256 canary_ok=1 |
| B4_scatter_conv_same_sub | base [16,16] int8 原地 scatter（K=8 偶数行，updates=pattern），**同一 VA 以 rank4 NHWC [1,2,4,32] 描述喂 1×1 int8 identity conv（32→32，IO=32,C=32）**，同 subgraph | scatter rc=0 conv rc=0；`conv_view match=256/256 canary_ok=1`；`scatter base match=256/256 canary_ok=1` |

B4 视图映射：rank2 行 `r` 列 `c` 对应 rank4 像素 `p=r>>1`，通道 `ch = (r&1)*16 + c`；输出期望 `ref[2p + (ch>=16)][ch%16]` 全 256 匹配。⇒ 同缓冲双描述符（rank2 scatter + rank4 conv）在同一子图稳定工作。

### Gather — 签名（9 参）与实测

```c
int xnnlGatherCreateGraph(void *h, void *sub, int axis,
                          void *inDesc, void *inPtr,
                          void *indicesDesc, void *indicesPtr,
                          void *outDesc, void *outPtr);
```
- `axis` 归一化到 [0,rank)；`rank(out)=rank(in)+rank(indices)-1`；标准 ONNX Gather 形状约束；`indicesDesc` 必须 `LAYOUT_LINEAR`（rank1 int32 直接 `LAYOUT_LINEAR` 即可）；负索引不 wrap（需保证 0≤idx<inDims[axis]）。内核 elf30 `gather.mida`（Float/Half/Int8/Uint8/Int16/Uint16/Int32/Uint32 + TMA 变体）。

实测 B5（spec 第 2 项）：
- `B5a_gather_conv_line`：data [16,16] int8 (LAYOUT_LINEAR), indices rank1 [16] int32 = `{0,8,1,9,2,10,3,11,4,12,5,13,6,14,7,15}`（非单调 D2S 风格），axis=0，out [16,16] int8 → `gather rc=0`，`gather out match=256/256 canary_ok=1`；同 VA 以 [1,4,4,16] rank4 NHWC 喂 1×1 identity conv（16→16）同 subgraph → `conv rc=0`，`conv(view [1,4,4,16]) out match=256/256 canary_ok=1`。
- `B5b_gather_conv_nhwc`：data/out desc 改为 LAYOUT_NHWC（indices 仍 LINEAR） → 同样 rc=0，gather 256/256，conv view 256/256。

## C) 单 subgraph 多节点依赖/顺序（子命令 `chain`、`time`，全部通过）

所有 C 用例均为：同一 `midaSubgraph` 内顺序创建多个节点 → `midaSubgraphInstantiate` 一次 → 单次 `midaStreamLaunchGraphAsync` + `midaStreamSync`。

- **C1**（2 conv 节点同 subgraph，H=W=4,C=16，identity int8→int8，A→B→C）：
  `[C1] create rc=0,0 ins=0.24ms run=1.41ms launch_rc=0`；`B match=256/256 (canary=1) C match=256/256 (canary=1)`。节点间依赖顺序正确。
- **C2**（4 节点链，同 subgraph）：`conv1(int8→HALF identity)` → `Activation(RELU, in-first, unary=4, last=0, HALF→HALF)` → `Quantize(axis=3, group=1, precision=0, HALF→INT8, scale=1.0, zp=0)` → `conv2(int8→int8 identity)`；H=W=4,C=16,n=256：
  - `C2a_scaleHALF`（scale desc dtype=HALF）：create rc=0,0,0,0；launch_rc=0；stage matches: `conv1_half=256/256 act_relu_half=256/256 quant_int8=256/256 conv2_out=256/256 canary_out=1`
  - `C2b_scaleFLOAT`（scale desc dtype=FLOAT）：同上全部 256/256，canary=1
  - 即整链逐位等于 `ref = conv2(relu(conv1(x)))`（identity conv 下=max(x,0)）。
- **C3**（N 节点同 subgraph 的逐节点旋转链，每节点 weight `w[oc*16+(oc+1)%16]=1`，H=W=4,C=16；验证 16 节点内无上限/顺序问题）：
  - N=8：build_fail=-1（无失败），ins=0.21ms，run=1.03ms，rotation match=256/256 canary_ok=1
  - N=12：ins=0.23ms，run=0.82ms，256/256
  - N=15：ins=0.24ms，run=1.07ms，256/256
  - N=16：ins=0.48ms，run=0.87ms，256/256
  （`build_fail=-1` 表示所有节点创建成功；失败时打印节点号。）
- **C4**（8 节点链，H=W=4,C=16，旋转 weight，launch+sync 耗时对比）：
  - 单 subgraph 8 节点：`instantiate rc=0 0.334ms`；`warm launch rc=0 launch#2 rc=0 match=256/256 (reuse_exec)`（exec 可重复 launch）；`N=8 launch+sync avg=0.734 ms min=0.703 ms over 20 iters`。
  - 逐节点 8 个单节点 subgraph：create=0.423ms，instantiate_total=1.983ms；warm launch match=256/256；顺序逐节点 launch+sync：`per-iter avg=5.567ms min=5.327ms (per-node avg=0.696ms)`；队列式（一次 launch 8 个 exec 再单次 sync）：`per-iter avg=4.232ms min=4.141ms final_match=256/256 (rot 8)`（计数已修正：warmup+seq 10 轮+queue 10 轮共 21×8=168 次旋转，168%16=8；验证队列顺序正确）。
  - 结论：单 subgraph 8 节点 launch+sync ≈0.73ms，逐节点分 subgraph 顺序 launch ≈5.6ms（约 7.6×），且只有单 subgraph 方案能符合延迟预算；跨 exec 同 stream 队列顺序正确。

## D) Quantize scaleDesc dtype/layout（子命令 `quant`，供参考）

调用：`inDesc {1,1,1,8} rank4 NHWC`，`scaleDesc {1} rank1`，`zpDesc {1} rank1 DT_INT8`，`outDesc {1,1,1,8} rank4 NHWC DT_INT8`，`xnnlQuantizeCreateGraph(h, sub, axis=3, group=1, precision=0, inDesc, inPtr, scaleDesc, scalePtr, zpDesc, zpPtr, outDesc, outPtr)`；scale 内存 1.0f/1.0half，zp=0 int8。
- `Qm1 half in + half scale + NHWC`：rc=0，8/8
- `Qm2 half in + float scale + NHWC`：rc=0，8/8
- `Qm3 half in + half scale + LINEAR`：rc=0，8/8
- `Qm4 half in + float scale + LINEAR`：rc=0，8/8
- `Qm5 float in + float scale + NHWC`：rc=0，8/8
- `Qm6 float in + half scale`：rc=3（无对应内核）
⇒ HALF 输入 scaleDesc dtype HALF 与 FLOAT 都可用（NHWC/LINEAR layout 都可）；FLOAT 输入需 float scale；输出仅 INT8/UINT8/INT16/UINT16；scale 语义见 `notes/xnnl-ops-probe2.md`（`out=clamp(round_half_away(f32(x/scale))+zp)`；scale 为除数；按 scale 元素数自动选 per-layer/per-channel/per-group）。

## 结论 / 给 FSR 整网实现的要点

1. **HALF 输出 conv 不做 clamp/RNE**：输出 = `f16((acc+bias)*2^-shift)` 原始实数；只有 out dtype=INT8 时才做量化饱和。整网混合精度路径（conv int8→HALF、Activation HALF RELU、Quantize HALF→INT8 scale=1 zp=0）逐位正确，4 节点同 subgraph 实测通过。
2. **ScatterNd / Gather 可用于数据搬移与 flat-rank2 ↔ NHWC-rank4 视图共享**：同 VA 双描述符在单 subgraph 内正常，两层依赖（scatter→conv、gather→conv）均逐位对拍 256/256。
3. **必须保证 desc 引用的数组生命周期**（本轮踩坑根因）：dims/ksize/padv/strv/dilv、quant scale/zp、epilogue xs/xb 等均是指针存储；用 static 或堆分配并保持到 desc/exec 销毁。`mkdesc` 已内置 dims 拷贝。
4. **错误信息在 logcat**（tag `[XNNL]`）：stdout 只有探针打印；失败时查 `logcat -d | grep "\[XNNL\]"` 可看到精确校验条件和文件行号。
5. 复用本探针的 `conv_prepare()` / `mkdesc()` / `sdesc_make()` / `gather_then_conv()` / `scatter_then_conv()` / `chain_rotation()` 作为整网探针的构件。
