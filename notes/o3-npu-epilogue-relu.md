# O3 NPU conv epilogue / ReLU 融合精确性探查

日期：2026-12-16。探针：`tools/npu/src/xnnl_epl_probe.cpp`（编到 `tools/npu/out/xnnl_epl_probe`）。
设备：`adb -s 192.168.233.158:5555`，锁 `( { flock -x 0; <cmd>; } < /data/local/tmp/fsr4_npu/.devlock )`，测时 `npu_cur_freq=440MHz`（测后已恢复，无 hold）。
所有结论均为真机 1x1 / 3x3 确定性小张量实测（逐位对拍 CPU），并附静态反汇编证据。

## 0. 结论 TL;DR

1. **conv 的 epilogue 激活/逐元素运算在 xnnl conv 路径上完全不生效**：`xnnlConvCreateGraph` 规划器只读 `xScaleMode/xBiasMode/cScaleMode/cBiasMode`，内部调用 `xnnlSetEpilogueDescriptor` 时把 `act1Op/act2Op/ewOp/ewScaleMode/ewBiasMode/actScaleMode` 全部强制为 0；真机 `RELU/RELU6/LEAKY/SWISH/SIGMOID/TANH/MAX/MIN/ADD/MUL/SUB/CAST` + combo 在 INT8/UINT8/HALF 输出下与基线 diff 全为 **0**（字面相等），SDP 字节也完全不变。
2. **conv 输出按 out dtype 做统一量化**：`y = clamp_{outdtype}( RNE( (acc * xs + xb) * cs ) )`（per-oc xs 数组、xScaleMode=2；xBiasMode=1 只用 xb[0] 标量，Mode=2 用 per-oc xb；cScaleMode=1 per-tensor cs）。out dtype：
   - `INT8`：clamp `[-128,127]`；逐位验证 RNE（ties-to-even），非 RHA。
   - `UINT8`：clamp `[0,255]`（负值→0，>127/ >255→饱和 255）；同样 RNE。
   - `HALF`：**精确** `f16((acc * xs + xb) * cs)`（float32 乘加后转 f16，无 clamp、无 int8 截断）；可表示 >127/-256/1016 等。
   - `FLOAT`：Graph 能建/编译，但 launch sync=14（FW 失败），不可用。
3. **UINT8 输入 + INT8 权重**：内核按**无符号** `u∈[0,255]` 直接参与 `Σ w_q·u`（不是 int8 重解释，也不做 zp 减法）；输出同上按 out dtype clamp/RNE/HALF。
   - `isAsym=true` + zp 指针：**只影响 3x3 padding 越界填充值**（OOB fill=zp；对称路径 fill=0），**不影响**有效区累加/公式/1x1 行为。胶水如用 asym zp 做 zero-point 校正会与标准量化语义不符，需注意。
4. **1 节点替代 (cast conv + Quantize) 实现精确 ReLU 不可行**：
   - ReluA（producer conv 直接 out UINT8，1 节点）：闭区间 `[0,255]`，>127 的值保留 128..255 而非截到 127 → 在 3 个 relu 点有 ~10⁻³ 量级元素失配（具体见 §5），且误差随层放大；quality 仿真见 o3_graph_min.py。
   - ReluB（producer conv 直接 out HALF + Quantize HALF→UINT8，2 节点，本来就要 2 节点且没省节点；且 conv HALF 的 f16 舍入 + Quantize 的 RHA 与目标 RNE+clamp127 有双舍入失配）：误差更大。
   - 没有 activation/ew 融合、也没有 HALF 输入 + INT8 权重的 conv（静态 dtype 组合仅允许：in/weight 同为 INT8/UINT8、同为 HALF、或 in INT16/UINT16 + w INT8/UINT8），所以 HALF 输出必须经过 Quantize 才能回到 next int8 conv。
5. Quantize 语义（真机）：`out = clamp_outdtype( RHA(x / scale) + zp )`，**RHA 半值远离零**；scale=1/2/别的都按除法；HALF 输入+INT8/UINT8 输出、FLOAT 输入+HALF/FLOAT scale 均可（scale dtype 需与输入 dtype 匹配：FLOAT 输入 + HALF scale create=3）。这与 conv 的 RNE 是两套舍入，也是 ReluB 失配来源。

## 1. 静态 ABI（已复核）

### 1.1 Epilogue 描述符/参数
`int xnnlSetEpilogueDescriptor(EplDesc* d, int xScaleMode, int xBiasMode, int act1Op, int ewOp, int ewScaleMode, int ewBiasMode, int actScaleMode, int act2Op, int cScaleMode, int cBiasMode)` @0x571714（结构 0x28B）：

| desc 偏移 | 字段 | 来源参数 |
|---|---|---|
| +0x00 | act1Op | arg3 |
| +0x04 | act2Op | arg8 |
| +0x08 | ewOp | arg4 |
| +0x0c | xScaleMode | arg1 |
| +0x10 | xBiasMode | arg2 |
| +0x14 | ewScaleMode | arg5 |
| +0x18 | ewBiasMode | arg6 |
| +0x1c | actScaleMode | arg7 |
| +0x20 | cScaleMode | arg9 |
| +0x24 | cBiasMode | arg10 |

枚举：epilogue data mode `DISABLE=0, PER_TENSOR=1, PER_CHANNEL=2`；act1 `DISABLE=0, RELU=1, RELU6=2, LEAKY_RELU=3, PRELU=4, SWISH=5`；act2 `DISABLE=0, SIGMOID=1, TANH=2, RELU=3`；ewOp `DISABLE=0, CAST=1, MUL=2, MIN=3, MAX=4, ADD=5, SUB=6`。
`int xnnlSetEpilogueParams(EplParams* p, void* xScale, void* xBias, void* ewScale, void* ewBias, void* actScale, void* cScale, void* cBias)` @0x5717c4，偏移 +0x00/+0x08/+0x10/+0x18/+0x20/+0x28/+0x30（结构 0x38B）。

### 1.2 conv 规划器实际消费的字段
- `xnnlConvCreateGraph` 对 `group<2 || group != inC` 走普通 conv：`sub_587bf4`（验证/phase1，conv.cpp 0x1f9 等）→ `sub_588950`（tiling/资源约束，ctx+0xdc=0x20000）→ `sub_588fc8`（SDP 与 kernel-node 构建）。depthwise 走 `sub_58caa0/sub_58d13c/sub_58e4b8`（dwconv.cpp）。
- `sub_587474` 从用户 epilogue desc（ctx+0x48）只读 4 个字节：`+0x0c/+0x10/+0x20/+0x24`，结合 in/out tensor 的 quant 指针重写 **内部 desc**（ctx+0x90，由 `xnnlSetEpilogueDescriptor` 重新初始化）到 9 种 dequant/quant mode 组合（INVALID / BIAS_PERTENSOR / BIAS_PERCHN / SCALE_PERTENSOR / SCALE_PERCHN / ...），调用时把其余字段（act1Op/ewOp/act2Op/ewScaleMode/ewBiasMode/actScaleMode）传 0。因此 epilogue 的激活/EW 融合从设计上就不在 conv 路径，只有 SDP 的 dequant(scale/bias) + output quant(scale/bias)。
- SDP 启用条件：in/w/out desc 任一 `+0x40` (scale ptr) 非空 或 convDesc `+0x2c==1`。SDP 关闭时 out dtype 只有在 `{0 FLOAT, 8 INT32, 9 UINT32}` 走 "M output"，否则走 "EW cast"（也是量化 cast，不是 ewOp）。SDP 头 7 个 float：`[xScale, xBias, ewScale, ewBias, actScale, cScale, cBias]`；per-oc xScale 数组在 float[16..31]（字节 64..127），per-oc xBias 在 float[32..47]（字节 128..191，size 320）；仅 per-oc xs 时 size 192。
- conv dtype 校验（cr_conv_plan.txt 0x588544 起）：`(in&~1)==4 && (w&~1)==4` → "datatype: inp:int8/uint8 weight:int8/uint8"；`in==1 && w==1` → "inp:fp16 weight:fp16"；还有 int16/uint16 + int8/uint8 路径。输出 dtype 不被该分支拒绝，交给 SDP/EW cast 映射（映射 dtype→byte shift：4/5→1B, 1/6/7→2B, 0/8/9→4B, 10→8B）。
- kernel 参数里无 residual/second-input；convSplitHW 20 参 = 5×u64 + 15×u32，dwConvGeneral 19 参 = 4×u64+15×u32，无激活/EW 字段。
- `xnnlConvDataReorder` 真机：act/ew 变体 output weight 哈希、SDP 字节、reorder 全部相同（wdiff=0, sdiff=0）；per-oc xs / cScale 改变 SDP；out dtype 改变不改变 SDP/weight hash；out_scale 不改变 SDP/reorder。即 reorder 与 epilogue 激活/EW 无关。

## 2. 真机测试命令

```
# build
tools/android-ndk-r27c/toolchains/llvm/prebuilt/linux-x86_64/bin/aarch64-linux-android35-clang++ \
  -std=c++17 -O2 -fPIE -pie -Wl,--dynamic-linker=/system/bin/linker64 \
  -Wl,--allow-shlib-undefined -Wl,-rpath,/vendor/lib64:/system/lib64 -ldl \
  tools/npu/src/xnnl_epl_probe.cpp -o tools/npu/out/xnnl_epl_probe
adb -s 192.168.233.158:5555 push tools/npu/out/xnnl_epl_probe /data/local/tmp/fsr4_npu/
# run (device lock)
adb -s 192.168.233.158:5555 shell '( { flock -x 0; cd /data/local/tmp/fsr4_npu; \
  export LD_LIBRARY_PATH=/data/local/tmp/fsr4_npu:/vendor/lib64:/system/lib64; \
  timeout 30 ./xnnl_epl_probe --mode epi; } < /data/local/tmp/fsr4_npu/.devlock )'
```
模式：`epi`、`scaled`、`reorder`、`quant2`、`asym`、`u8formula`（及旧 `shape/half/pc/quant/act`）。
日志：`/tmp/epl_epi.txt`、`/tmp/epl_scaled.txt`、`/tmp/epl_reorder.txt`、`/tmp/epl_quant2.txt`、`/tmp/epl_asym.txt`、`/tmp/epl_u8formula.txt`。

## 3. Epilogue 激活/EW 真机结果（mode epi）

构造：1x1 conv 16→16 对角权重（恒等），`in_scale=1/32, wscale=1/64, xs=1/2048, cs=32` → raw 输入样本 `[-128,-100,-5,-2,-1,0,1,2,3,5,64,100,127,-256,-4,1016]`（经 SDP 乘 1 后进量化）。
- INT8 输出：`out = clamp_i8(raw)`: `[-128,-100,-5,-2,-1,0,1,2,3,5,64,100,127,-128,-4,127]`；16 个激活/EW/combo 变体 `diff_vs_base=0`（wsize=512 sdp=320 全同）。
- UINT8 输出：`out = clamp_u8(raw)`: `[0,0,0,0,0,0,1,2,3,5,64,100,127,0,0,255]`；所有变体 diff=0。
- HALF 输出：`out = f16(raw)`: `[-128,-100,-5,-2,-1,0,1,2,3,5,64,100,127,-256,-4,1016]`；diff=0（无 clamp）。
- FLOAT 输出：create/inst/launch=0，所有变体 sync=14（FW 错误）。
→ 结论：conv epilogue 的 act1/act2/ew 全部无效；只有一个数据类型量化 clamp + SDP 线性缩放。

## 4. 量化/舍入/缩放语义（mode scaled / pc / quant2 / asym / u8formula）

### 4.1 conv SDP 输出（int8 输入/权重）
- 公式：`raw = (acc * xs + xb) * cs`；`out = clamp_range(RNE(raw))`，`acc = Σ q_in * q_w`（int32 累加）。
- `xs`：xScaleMode=2 时 per-OC 数组（mode pc `xsper` mism_rne=0/512）；`xb`：xBiasMode=1 仅用数组第 0 个标量（`xb1diff` mism_scalar=0，mism_rne=378/512 → 不是 per-oc）；xBiasMode=2 用 per-oc xb（`xb2` mism_rne=0）；`xs`+per-oc `xb`+`cs` 组合同样 mism_rne=0（`shift_b`）。
- 舍入：tie 测试 `shift=1, xs=0.5`（raw = acc/2）：
  - INT8：`mism_rne=0, mism_rha=1, mism_trunc=5`（RNE，ties-to-even）。
  - UINT8：`mism_rne=0, mism_rha=1, mism_trunc=2`。
- 确定性 UINT8 输出（mode u8formula，已知权重/偏置/缩放，256 输出点）：
  - UINT8 out：`mism=0/256`，其中 ties=64（mism_rha=48）验证 ties-to-even，`hi255=32`（如 f=331 → 255，>127 不截 127 而是 255），`lo0=80`（负值→0）。
  - INT8 out：`mism=0/256`，`neg128=48`（大负值/越界→-128）。
  - HALF out：`mism=0/256`，`f16((acc*xs)*cs)` 精确（含 10.5/3.5 等）。
- `cs`/`xs` 通过 per-OC xs + per-tensor cs 工作（mode scaled xs=0.5/shift1 与 shift9 样本）；out_scale 仅在 `set_quant(dout)` 里设置，但结果只依赖 SDP 的 cs/xs/xb。

### 4.2 UINT8 输入 + INT8 权重（mode u8formula / asym）
- 1x1 conv，`u∈[0,255]` 已知模式（含 127/128/129/200/254/255），4 个 OC：sum+1、sum-1、单通道、mix (1,-2,3,-1)，xs per-oc={0.5,0.5,1.5,0.25}，cs=1：
  - `U8F1x1 u8out_sym mism=0/256` vs `clamp_u8(RNE(Σ w_q·u * xs * cs))`；`mism_rha=48`；`hi255=32`；`lo0=80`。
  - `U8F1x1 i8out_sym mism=0/256` vs `clamp_i8(...)`；`neg128=48`。
  - `U8F1x1 halfout_sym mism=0/256` vs `f16(acc*xs)`（如 p1 oc2 acc=7*1.5=10.5→10.5）。
  - `u8out_zp128`（isAsym=true, zp=128, dtype=UINT8）与 sym **完全一致** mism=0/256：zp 不参与累加。
- 3x3 pad1（in=200..203, 权重 corner/center/all/bottom-right）：
  - sym：`mism=0/64`，pad fill=0；corner(0,0) oc0=0, oc1=200, oc2=255；center(1,1) oc1=200, oc2=255。
  - asym zp=128：`mism=0/64` vs CPU“OOB fill=128、有效区仍用 u 无符号”；corner oc0=**128**（证明 pad fill=zp），center oc1=200 不变（证明内点不扣 zp）。
- INT8 输入 asym zp=-128（mode asym）：1x1 有效区 mism_sym=0（输出仍按 q*w，非 (q+128)*w）；3x3p1 仅 border 448 个点变为 zp=-128 填充结果（mism_padfill=0, mism_sym=448(border=448)）。
→ **asym zp 只是 padding/OOB 填充值，不是 zero-point 减法**；UINT8 与 INT8 输入的差别只是位模式解释（u vs int8）。

### 4.3 Quantize（xnnlQuantizeCreateGraph，mode quant2）
- 所有支持组合：HALF→UINT8/INT8、FLOAT→UINT8/INT8（scale dtype 必须与输入类型同：FLOAT 输入+HALF scale create=3）。
- 公式：`y = clamp_outdtype( RHA(x / scale) + zp )`（**RHA 远离零**；`x/scale` 是除法）。
  - HALF→UINT8 scale=1 zp=0 全表：`-0.5→0, 0.5→1, 1.5→2, 2.5→3, 127.5→128, 254.5→255, 255.5→255, 300→255`；`mism_div_rha=0`，`mism_div_rne=4`（0.5/2.5/128.5/254.5），`mism_mul_rha=0`。
  - scale=2：x=1→0, 2→1, 3→2, 5→3, 7→4, 9→5（除法）；`mism_div_rha=0`。
  - zp=3：`-1.5 -> 0`（clamp 0），`-0.5+3?` 等；clamp 在加 zp 后按 out dtype 范围。
- 注意：`notes/o3-npu-graph-minimization.md` 中仿真 `npu_quantize_half()` helper 用 `np.rint`（RNE）不准确；`fullgraph_model.run_xfg2_plan` 的 QUANT handler 用 RHA（`_round_half_away_f32`）且 out dtype 4/5 clamp [-128,127]/[0,255] 与真机一致（本次 device 验证）。Relu 统计依赖该 handler 的 RHA。

## 5. 3 个 ReLU 点融合的逐位误差数量与整图影响

ReLU 目标（fg4 精确路径）：producer conv（INT8 输出）后接 `cast` 恒等 conv（INT8→HALF）+ `Quantize` HALF→UINT8(scale=1,zp=0) = 2 节点；数值上 `target = clip(RNE(q), 0, 127)`（3 点 shape：m1 540x960x32 等，见下）。
注意实际 3 个点：
- m1（l1_e→cast_m1）：540x960x32（n=16,711,680）
- m2（l2_e→cast_m2）：272x480x64（n=8,355,840）
- m3（l3_e→cast_m3）：272x480x64（n=8,355,840）
（270x480 形状对应 l1 270x480x32 n=4,147,200、l2/m2/m3 共享 270x480x64 n=4,177,920? 实测 270x480 l2 n=... 见 o3_graph_min 输出。）

### 5.1 原始 relu 点失配统计（simulator `o3_graph_min.py --relu-stats` + `--variants` amp48 seed0）
每个点统计：
- `gt127` = target=127 但候选值 >127 的元素数（ReluA 必然失配数，因为 UINT8 clamp 到 255 保留 128..255）。
- `ReluA mism = # RNE(q) > 127`（ReluA 输出 `clamp_u8(RNE(q))` vs target `clip(RNE(q),0,127)`；负值两边都 0，相同）。
- `ReluB mism` = producer conv HALF `f16(q)` + Quantize RHA→`clamp_u8(RHA(f16(q)))` vs target；由 double rounding（f16 + RHA vs RNE）与 >127 组成；来自 `--relu-stats` 的 `B_mismatch` / `B_gt127`。

| 形状 | 点 | n | gt127 | ReluA mism | ReluB mism (B_gt127) |
|---|---|---|---|---|---|
| 540x960 amp48 | l1 (32ch) | 16,711,680 | 8,006 | 8,006 | 69,160 (8,030) |
| 540x960 amp48 | l2 (64ch) | 8,355,840 | 638 | 638 | 34,774 (645) |
| 540x960 amp48 | l3 (64ch) | 8,355,840 | 85,078 | 85,078 | 138,454 (85,154) |
| 270x480 amp48 | l1 | 4,147,200 | 1,943 | 1,943 | 17,054 |
| 270x480 amp48 | l2 | 4,177,920 | 147 | 147 | 8,827 |
| 270x480 amp48 | l3 | 4,177,920 | 21,301 | 21,301 | 34,451 |
| 64x40 amp48 | l1 | 81,920 | 36 | 36 | 326 |
| 64x40 amp48 | l2 | 40,960 | 2 | 2 | 151 |
| 64x40 amp48 | l3 | 40,960 | 383 | 383 | 646 |

（amp24/其他 seed 见 `notes/o3-npu-graph-minimization.md` §2：540x960 amp24 l1 6 / 36,585；l2 52 / 25,805；l3 17,119 / 57,275。）

### 5.2 整图输出误差（o3_graph_min.py --variants，amp48 seed0，golden ndiff=0 for exact V3）
540x960（V3 35 ops 精确；RELU-A 29 ops；RELU-B 32 ops；RELU-A+L2F+UP 27；RELU-B+L2F+UP 30）：
- **RELU-A (29 ops)**：out ndiff=5,504,809 / 8,355,840 (66.4%)，maxabs=63，PSNR 33.3 dB；cap r ndiff=66,859 (0.8001%)，maxabs=66；cap up_sum ndiff=6,165,685 (73.79%)，maxabs=62。
- **RELU-B (32 ops)**：out ndiff=6,252,761 (75.4%)，maxabs=64，PSNR 33.1 dB；cap r ndiff=435,573 (5.2128%)，maxabs=66；cap up_sum ndiff=6,967,854 (83.39%)，maxabs=64。
- RELU-A+L2F+UP (27 ops)：out ndiff=5,680,240 (68.5%)，maxabs=78，cap r=66,859；RELU-B+L2F+UP (30 ops)：out ndiff=6,235,118 (75.2%)，maxabs=79，cap r=435,573。
270x480：RELU-A (26 ops) out ndiff=1,371,139 (66.1%) maxabs=68，cap r=16,199/2,088,960；RELU-B (29 ops) out ndiff=1,563,435 (75.4%) maxabs=69，cap r=107,924/2,088,960。
64x40：RELU-A (24 ops) out ndiff=25,637/40,960 (62.6%) maxabs=53，cap r=322/40,960；RELU-B (27 ops) out ndiff=30,587 (74.7%) maxabs=53，cap r=2,057/40,960。
（完整日志 `/tmp/relu_variants.txt`。）

注：单点失配数不等于整图失配数，因为后续卷积会传播/饱和/抵消；上面的 ndiff/PSNR 是整网最终输出张量对精确 V3 的统计。lead 的“PSNR 80dB+”应是图像级归一化后指标，本文件保留 int8 张量原始单位下的 ndiff/maxabs 供对照。

### 5.3 是否有 ≤1 节点精确替代？
- 融合 activation/ew 到 conv：**静态+真机双双否定**（§1.2/§3）。
- ReluA（conv UINT8 out）1 节点：语义 `clamp[0,255](RNE(raw))`，无法把上界压到 127；且 >127 值保留而非饱和到 127，但恰好对下游可能通过饱和/权重掩盖一部分（整图统计见 §5.2）。不是逐位精确方案。
- ReluB（conv HALF + Quantize）2 节点：不省节点（本来 cast+Quantize 就是 2 节点），且 f16 舍入 + RHA 双舍入引入比 ReluA 更多的失配（如 l1 69,160 vs 8,006）。若真要 2 节点，保持原 cast+Quantize 已精确。
- `Activation` HALF 单节点不能替代 cast+Quantize，且需要 HALF 输入；单独直测还发现重复执行时输出异常（第一次正确、重复启动后输出==输入），不适合放入性能路径。
- Quantize 单独也无法 clamp 到 127：UINT8 输出上界固定 255（RHA），INT8 下界固定 -128（且会把 >127 数值截到 127 但负值变成负数而非 0）。要让下界变 0 只能用 UINT8，上界就无法 127。
- conv HALF 输出若想直接进下一层 int8 conv：dtype 组合不支持 HALF in + INT8 w（仅 HALF+HALF 或 INT8/UINT8 + INT8/UINT8 或 INT16 + INT8）；所以仍必须 Quantize。Quantize HALF→UINT8 的舍入是 RHA，与生产 conv 的 RNE 不同 → 即便全 0..127 无 >127，也有双舍入 tie 失配（ReluB 的 B_mismatch 在 [0,127] 内也很大：amp24 l1 36,579、l2 25,753、l3 40,121）。
- 结论：**不能全网逐位精确地用 ≤1 节点替代 6 节点 (3×cast+3×Quantize)**；若接受非逐位误差，ReluA（producer conv 直接 UINT8，省 4 节点/全图 35→? fg4 31 中 3 relu 各替换 cast+quant：3 个 relu 点各省 cast+quant→direct u8 省 1 节点×3 = 3 节点？注意 fg4 还有 l1/m1 等 6 节点：cast_m1/2/3 + quant_m1/2/3 共 6 节点，每个 relu 从 2 节点变 1 节点省 3 节点，不是 4；若 fg4 每点 2 节点，最多省 3 节点。lead 提到省 4 节点可能是别的结构。请以实际图节点计数为准）。质量影响的 PSNR 以 lead 仿真为准，本报告只给语义与逐位统计。
- 建议若采用 ReluA：必须确认 3 个 relu 点下游 conv 权重/输入会把 >127 值用作无符号 UINT8 输入；下游第一个 conv 的 in_dtype=UINT8、权重 INT8、其公式 Σ w·u（§4.2）正确，但 >127 的值不再被 relu 截断，形成非逐位误差。对 m1/m2/m3 3 点全用 ReluA 可省 3 节点（31→28 ops 级别，具体看 graph_min）；若只把两层接 UINT8 需处理 desc dtype 链接。

## 6. 未决/注意
- FLOAT 输出 conv 始终 sync=14（FW 失败）原因未查（可能 dtype 路径未实现/资源参数不匹配），不作为方案。
- conv HALF 输入 + HALF 权重（全 HALF conv）可用，但 FSR 主路径是 int8 权重；若混用 HALF 输入 + INT8 权重会被 dtype 校验拒绝（返回 2）。
- Quantize 的 scale 是 `x / scale` 除法（scale=2 实测），且 HALF 输入时除法和 RHA 在 f16 输入上执行；与 conv 的 SDP 乘法 `(acc*xs+xb)*cs` 数学上可互相校准但不改变舍入差异。
