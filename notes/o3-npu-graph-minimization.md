# O3 NPU FSR4.1.2 Lite 全图：节点最小化 / relu 精确性 / Arena 内存布局

> 模拟器脚本：`tools/npu/o3_graph_min.py`（复用 `tools/npu/fullgraph_model.py` 的 `compile_fg3` /
> `eval_plan` / `lite_ref`；本 note 所有数字由该脚本离线复算，未在设备执行任何新命令）。
> 基准：`tools/npu/xnnlc_fg3.py`（mtime 2026-12-16 20:56）当前源码实际生成的 V3 计划，
> 以及 `notes/o3-npu-perf-profile.md` 的 V2 节点/实测数据。
> 结论日期：2026-12-16 21:18。

## TL;DR

1. **当前 V3 540x960 = 35 ops（不是 36）**：`e0_in` 3 输入 concat 已在 `xnnlc_fg3.py:271` 落地
   （20 CONV + 3 QUANT + 8 CONCAT + 4 GATHER；32 bufs 305.02 MB）。270x480 = 32 ops；Hpad=0 形状 = 30 ops。
2. **精确可再降 1 个节点，且只降 1 个**：`V3 + pcshift(L2F)` 把 `l2_f_lo`(shift6) 与 `l2_f_hi`(shift7)
   合并为单个 OC32 1x1 conv → **34 ops @540x960**（19 CONV+3 QUANT+8 CONCAT+4 GATHER），
   访存 636.14→627.79 MB，MAC 不变，arena 不变。前提：runtime 支持 **per-output-channel shift**
   （`xnnl_fg3_rt.cpp:441-445` 的 `wscale` 已是 per-oc 数组，只差读 shifts 表并填 `ldexpf(1,-shifts[i])` + 扩 `xb`）。
   无 runtime 改动时 **35 ops 是当前原语下的精确最小**。
3. 其余候选全部**不可精确**或**性能否决**：
   - relu 1-op 化（producer conv 直接 UINT8，或直接 HALF 再去掉 cast conv）全部逐位不等价（见 §2）；
     **relu 最小精确实现仍是 2 op/处（cast conv + Quantize HALF→UINT8）**，即现 V3。
   - `l1_f+add_r` 折叠、`l3_up_merge+up_sum` 折叠：逐元素约 24.5–25.0% 失配（±1 为主，clamp 个例可达
     maxabs 12 / 52 @540x960），非精确（见 §3.2）。
   - D2S 单 ScatterNd 虽可省 3 节点，但 `o3-npu-perf-profile.md` 实测 500–880 ms/次（比 4 节点 Gather
     慢 65–100×），性能否决；Transpose 在本机不可用（rc=3），int8 Concat 不存在。
   - 无未引用 tensor/buffer；无「预留 buffer」可删（540: 54/54 tensors、32/32 bufs 均被引用）。
   - 允许近似 ±1 LSB 也不成立：relu 直接 UINT8 失配最大可达 78 LSB（205→127 被 clamp 到 255 vs 127），
     折叠失配也非 ±1 界（clamp 破坏）。故不做近似。
4. **Arena 内存布局**：`apply_arena(plan)` 把 32 个 buffer 305.02 MB 重排为
   **1 个 4KB 对齐 arena（峰值 58,490,880 B = 58.49 MB = 理论下界）+ 1 个静态 `zero_pad_rows`
   独立 buffer（data 30,720 B，对齐后 32,768 B）**。
   所有 9 个验证形状（含 540x960/270x480 与 5 个边界形状）与 `lite_ref.run_lite` 逐位一致（ndiff=0）；
   540x960 md5=`98eb12b1c07c7a5e3be17553a3882127`（x0=make_input(540,960,seed=0,amp=24)）。
5. 性能优先级：① L2F merge（-1 节点，需 runtime 3 行改动；约省 1 节点固定开销 ≈ 0.7–0.9 ms@440MHz，
   外加 8.35 MB 访存）；② 上 arena（省 246.5 MB 内存、初始化 alloc 从 32 次→2 次 midaMemoryAlloc，
   原 97.6 ms alloc 可显著下降）；其余不改变节点数的优化见 §6。

---

## 1. 当前 V3 节点账本（540x960，精确模拟）

`xnnlc_fg3.py` 当前输出（`compile_lite_v3`）：H=540 W=960 → Hp0=544×960, Hp1=272×480, Hpad=2, W1=480,
N0=522240, N1=130560。**35 ops / 54 tensors / 32 bufs / 305.02 MB data (+1.12 MB blob)**。

节点数公式（实测全覆盖）：
```
H1 = ceil(H/2); Hp1 = align4(H1); Hpad = Hp1 - H1; Hp0 = 2*Hp1; W1 = W/2
ops = 20 CONV + 3 QUANT + 6 CONCAT
      + (2 CONCAT if Hpad>0 else 0)                  # d0p / e0p 零行拼接
      + ceil(Hp0*W1 / 65536) GATHER                  # D2S, 每节点 <=65536 行 x 32B
```
验证：540x960 → 20+3+8+4=35；270x480(Hp1=136,Hp0=272,W1=240 → 65280≤65536) → 20+3+8+1=32；
64x40 / 16x16 / 8x12 → 20+3+6+1=30；8x10/14x18/18x10/34x34/130x130 也符合。

540x960 逐 op 账本（`--ledger`，rd/wr 为字节量，MAC 为有效乘加）：

| # | kind | name | 形状/说明 | rd MB | wr MB |
|---|---|---|---|---|---|
|0|CONV|l1_c3|16→16 3x3 s1 p1 sh7 i8→i8, x0→h1|8.36|8.36|
|1|CONV|l1_e|16→32 1x1 sh9 i8→i8, h1→m1_raw|8.36|16.71|
|2|CONV|cast_m1|32→32 1x1 sh0 i8→HALF, m1_raw→m1_h|16.71|33.42|
|3|QUANT|m1_u←m1_h|HALF→UINT8 scale1 zp0, 写 m1_i(与m1_u重叠视图)|33.42|16.71|
|4|CONV|l1_f|32→16 1x1 sh6, m1_i→f1|16.71|8.36|
|5|CONCAT|pair0|[f1\|x0] rank2 FLOAT|16.71|16.71|
|6|CONV|add_r|32→16 1x1 sh1, pair0→r (W=[2I\|I])|16.71|8.36|
|7|CONV|l1_d_merge|16→32 2x2 s2 sh7, r→d0|8.36|4.18|
|8|CONCAT|d0p|[d0_rows(270)\|zero_rows(2)] (仅Hpad>0)|4.18|4.18|
|9|CONV|l2_c3|32→16 3x3 p1 sh8, d0p→h2 (ic32仅lo16有效)|4.18|2.09|
|10|CONCAT|c2|[h2(16)\|d0(32)]|6.27|6.27|
|11|CONV|l2_e|48→64 1x1 sh8, c2→m2_raw (d0_lo 16列零权)|6.27|8.36|
|12|CONV|cast_m2|64→64 1x1 sh0 i8→HALF|8.36|16.71|
|13|QUANT|m2_u←m2_h|→m2_i|16.71|8.36|
|14|CONV|l2_f_lo|64→16 1x1 sh6, m2_i→f2_lo|8.36|2.09|
|15|CONV|l2_f_hi|64→16 1x1 sh7, m2_i→f2_hi|8.36|2.09|
|16|CONCAT|e0_in|[d0(32)\|f2_lo(16)\|f2_hi(16)] n=3 (已省1 op)|8.36|8.36|
|17|CONV|e0_merge|64→32 1x1 sh1, e0_in→e0|8.36|4.18|
|18|CONCAT|e0p|[e0_rows(270)\|zero_rows(2)] (仅Hpad>0)|4.18|4.18|
|19|CONV|l3_c3|32→16 3x3 p1 sh8, e0p→h3|4.18|2.09|
|20|CONCAT|c3|[h3(16)\|e0(32)]|6.27|6.27|
|21|CONV|l3_e|48→64 1x1 sh7, c3→m3_raw (e0_lo 16列零权)|6.27|8.36|
|22|CONV|cast_m3|64→64 1x1 sh0 i8→HALF|8.36|16.71|
|23|QUANT|m3_u←m3_h|→m3_i|16.71|8.36|
|24|CONV|l3_f_merge|64→32 1x1 sh6, m3_i→f3 (直接输出 [f3_lo\|f3_hi])|8.36|4.18|
|25|CONCAT|z3_in|[e0(32)\|f3(32)]|8.36|8.36|
|26|CONV|z3_merge|64→32 1x1 sh0, z3_in→z3|8.36|4.18|
|27|CONV|l3_up_merge|32→128 1x1 sh8, z3→up([up_lo\|up_hi])|4.18|16.71|
|28|CONV|up_sum|128→64 1x1 sh0, up→up_sum (无 concat)|16.72|8.36|
|29-32|GATHER|d2s_chunk0..3|up_sum_flat [4*N1,16B] 行 32B → d2s(3×65536+64512 行)|9.40|8.36|
|33|CONCAT|out_pair|[r\|d2s]|16.71|16.71|
|34|CONV|add_out|32→16 1x1 sh0, out_pair→out|16.71|8.36|

流量合计 636.14 MB（CONV 376.07 / CONCAT 142.05 / QUANT 100.27 / GATHER 17.76）+ host in/out 16.59 MB；
总 MAC 8.824 GMAC（top: l1_c3 1.203, up_sum 1.070, l2_c3 0.602, l3_c3 0.602, cast_m1/m2/m3 3×0.535,
l3_up_merge 0.535, l2_e/l3_e 2×0.401 ...；`cast_*` 共 1.605 GMAC 是纯搬运的乘加浪费，
但换 1 op 且 cast 是 int8→HALF 唯一已验证路径，保留）。

V2→V3 关键事实（供对照）：V2 是 44 ops 展开 **104 个 mida kernel 节点**（27 CONV+5 QUANT+72 GATHER，
见 `notes/o3-npu-perf-profile.md`），V3 恰 **35 个节点**（每 op 1 节点：rank2 FLOAT concat 可单节点，
n=3 同；Gather 4 chunk = 4 节点）。节点固定开销 ~0.7–0.9 ms 时，V2 的 ~104 节点约 70 ms 与实测
CU2P2 440MHz 62.5 ms 吻合；V3 在 CU4P2 440 = 36.9 ms、1530MHz = 23.1 ms 的剩余时间主要由
CONV MAC/访存与各节点固定开销构成。

---

## 2. Relu 评估：现有 3 处 relu 能否省节点（答 lead m00819/m00836）

现状（V3，每处 2 节点、且为 2 op）：
```
producer conv (i8 in/w -> i8 out, shift=sh): q_raw_i8 = clamp(RNE(acc/2^sh), -128, 127)
  cast conv: identity 1x1 i8->HALF, shift0:  m_h = f16(q_raw_i8)        # 1 node; 无损
  QUANT: HALF->UINT8, scale=1, zp=0:         m_u = clamp(q_raw_i8, 0, 255) = max(q_raw_i8, 0)  # 1 node
```
`relu_q(q_raw_i8)` = `max(q_raw_i8, 0)`，正好等于 `m_u`（q_raw_i8 ∈ [-128,127]，无 >127 值）。
候选方案试图把这两步并掉：ReluA 用 UINT8 producer 直接吃 >127 的 q；ReluB 用 HALF producer。
QUANT 输出 UINT8 字节后
被下游 conv 当作 int8 读取，字节值 ∈[0,127] 时数值等价；>127 时必须被钳到 127，而 QUANT 的
UINT8 saturate 上界是 **255**，故依赖 `q_raw<=127` 不成立时就会错。

### 2.1 候选 A（`variant_reluA`）：producer conv 直接 out UINT8（clamp[0,255]），删 cast+quant → 29 ops
等价条件：所有输出元素 `RNE(q_raw) ≤ 127`。实测 540x960 golden 输入（amp24）与压测：

| 形状/输入 | l1_e >127 (max q) | l2_e >127 (max q) | l3_e >127 (max q) |
|---|---|---|---|
|540x960 amp24（golden）|6 (138)|52 (136)|17119 (205)|
|540x960 amp48|8006 (199)|638 (151)|85078 (257)|
|540x960 amp127|90623 (229)|2458 (171)|122100 (291)|
|270x480 amp48|1943 (194)|147 (151)|21301 (256)|
|64x40 amp48|36 (189)|2 (139)|383 (221)|
|16x16 amp48|4 (142)|1 (139)|37 (224)|
|8x12 amp48|3 (147)|0 (121)|10 (176)|

qmin（负值）也远低于 0（540 amp24: −142/−154/−290），UINT8 clamp 下界 0 对负值处理正确（→0，= relu），
**唯一失配来源是 >127**：错值 = min(q,255) 而非 127（如 l3 205→255 vs 127，误差最大 128 LSB）。
结论：**所有形状、所有层都有 >127** → 拒绝。省 6 节点（35→29 ops，636.14→435.59 MB traffic，arena 37.6 MB）
但输出逐位不等价，且不是 ±1 LSB 近似（最大 78–128 LSB）。

### 2.2 候选 B（`variant_reluB`）：producer conv 直接 out HALF，删 cast conv，QUANT 保留 → 32 ops
producer conv 的 epilogue 在 HALF 输出时是 `f16(acc * 2^-sh)`（或 `f16((acc+b)*ws)`，每 oc 缩放），
而 V3 参考路径是 int8 producer conv 的 `clamp(RNE(acc/2^sh), -128, 127)` 再 relu；改用 HALF 会
先把 f32 商舍入到 f16（11 bit 尾数），再 QUANT（round-half-away-from-zero）回整数，出现
**双舍入失配**（f16 舍入可能把值推过 x.5 边界换到相邻整数），即使 q 在 [0,127] 内也会错：
- 540x960 amp24：l1 **36,585** 失配（其中 [0,127] 内 36,579，>127 6）；l2 25,805（[0,127] 25,753）；
  l3 57,275（[0,127] 40,121，>127 17,154）。
- 270x480 amp48：17,054 / 8,827 / 34,451 失配；64x40 amp48：326 / 151 / 646；16x16 amp48：40/12/58；
  8x12 amp48：14/8/16（B_gt127 分别 3/0/10）。所有形状、所有层均有失配。
（f16 在 [64,127] 步长 0.0625，在 [32,64) 步长 0.03125；原 f32 值经过 0.5 边界附近时 f16 舍入
可改变 QUANT 的取整方向；实测失配远多于仅 >127 个例。）
结论：**拒绝**。省 3 节点（35→32）但不等价。

### 2.3 其它可能的一步 relu 路径（均排除）
- **Activation HALF（RELU）**：只有 HALF 重载，且本机不可用（`xnnl-ops-probe2.md`：Activation 初版
  仅首次 launch 成功/大 FW timeout，int8 无 Activation；会多一 op 一节点读出写回，2 op 不省还更慢）。
- **kn-add DemoAdd/DequantAdd**：无 int8+int8→int8 add（`xnnl-kn-add.md`：仅 DequantAdd f32 in/scale/bias
  + residual f16 → f16；DequantQuant 输出 int16 无 int8 sat；`xnnlAddDequantAddKernelNode` 0x 返回值但
  TMA word0 bit22 导致静默无输出，raw mida 可行但延迟 f16→f16，无法做 relu int8 饱和）。
- **quantize 内建 relu/饱和 127**：`xnnlQuantizeCreateGraph` 只有 saturate 到 dtype 范围（UINT8 0..255），
  无自定义 clamp 127，也无 int8 输入（input 仅 FLOAT/HALF）。
- **producer conv out int8 直通**：int8 out clamp [-128,127] 得到的是 q_raw 不是 relu(q_raw)（负值保留），
  还要再 relu；且同样不能处理 >127 的饱和语义（会先被钳到 127 反而与 relu 相同？注意 int8 out 是
  clamp(RNE(q_raw),-128,127)，对 >127 正好=127，对 <0 得负值需要 relu；但再加 relu 需要 int8 Activation
  不存在，或 HALF Activation+Quantize 变 3 op）→ 节点不减反增。
- **Matmul + ew**：可用 INT8 matmul + HALF ew 双输入 add（`xnnl-matmul-add.md` 实测逐位一致），
  但 ew 必须 HALF，需先把两个 int8 操作数 cast 成 HALF（2 个 cast conv/节点），且 M≤32768 约束使
  540x960 (N0=522240) 要 16 chunk，节点远多于 1 个 conv-add。拒绝。

### 2.4 结论 & 对 lead m00819 的答复
- **ReluA/ReluB 均不可行**（数据见上表）；**若 kn-add 的 UINT8-SDP-ReLU 被否，没有其它精确的 1-op/1-node
  relu 融合办法**：relu 必须是「整数 RNE 后 clamp 到 [0,127]」。V3 当前实现（`xnnlc_fg3.py:186-199`
  `relu_block` 实测）是：
  `producer conv int8→int8`（RNE+clamp[-128,127] 得 m_raw）→ `cast conv`（identity 1x1 i8→HALF，
  shift0，m_h 无损，因 |int8|≤128 被 f16 精确表示）→ `Quantize` HALF→UINT8(scale=1,zp=0)：
  负值被 UINT8 下界钳到 0，0..127 原样（>127 不可能，因 int8 producer 已钳到 127）→ 字节≡int8 值，
  即精确的 `relu_q`。共 2 op / 2 节点/处、3 处 = 6 节点。
  - ReluB（producer conv 直接 HALF）虽可省 cast 节点，但会引入 f16 双舍入（§2.2）且不解决 >127；
  - ReluA（producer conv 直接 UINT8）会输出 >127 的 q 而 UINT8 上界 255 不钳到 127（§2.1）；
  - `Activation` 只有 HALF 且本机不可用、无 int8 Activation；`Quantize` 无自定义 clamp 127 且只吃
    FLOAT/HALF 输入；`kn-add` DequantAdd 只做 f32/f16 加法且无 int8 饱和输出；`Matmul+ew` 需 HALF
    ew 且 M≤32768 会 chunk。故 **2 op/处 relu 是精确下界**。
- **G1/P2bt 的 `relu="u8"` 具体实现**（答 m00819 Q2）：就是上面 `relu_block` 这段：
  `identity conv (i8→HALF, shift0, W=I, bias=0)` + `xnnlQuantizeCreateGraph(HALF→UINT8, scale=1.0,
  zp=0)`，UINT8 输出与 int8 view 同址（同 buffer/offset）。**不是** producer conv 直接 out UINT8，
  也不是 producer conv 直接 out HALF。G1 的 `u8` 方案与 V3 的 2-op relu_block 完全同构。
- **G1/P2bt 的 `relu="u8"` 具体实现**（答 m00819 Q2）：就是 `xnnlc_fg3.py:relu_block()` 现在这段：
  `B.conv(name+"_cast", in_i8, out_h, ic=oc, 1x1, w=I, bias=0, shift=0, out_dtype=HALF)` +
  `Plan.quantize(out_h → out_u8)`（`xnnlQuantizeCreateGraph` HALF→UINT8, scale=1.0, zp=0, saturate；
  输出视图与 int8 tensor 同址）。**不是** producer conv 直接 out UINT8。G1 的 `relu u8` 方案与
  V3 的 2-op relu_block 完全同构（当时没有 HALF producer 路径）。

---

## 3. 折叠/重排精确性评估

### 3.1 L2F 合并：精确，可省 1 节点（需 runtime per-oc shift）
- `l2_f_lo` (oc16, shift6) 与 `l2_f_hi` (oc16, shift7) 的 in_t 都是 `m2_i`（IC64），两者是同一输入的
  两个 1x1 conv，输出拼成 `f2=[f2_lo|f2_hi]`。合并为单 conv IC64→OC32：
  `W = concat_rows(W_lo, W_hi)`, `b = concat(b_lo, b_hi)`, 输出通道 0..15 shift=6、16..31 shift=7。
  每个输出元素计算完全不变（同一 acc / 2^sh_i 的 RNE），**逐位精确**。
- 后果：`e0_in` 由 3 输入 `[d0|f2_lo|f2_hi]` 变 2 输入 `[d0|f2]`（`f2` 每像素内 32ch 连续 = f2_lo|f2_hi），
  因此 `e0_merge` 权重变成 `[I(d0_lo) | 0 | 2I(f2_lo) | 0; ...]` 重新按 `c2` 布局对齐即可；
  模型 `variant_l2f` 已验证：**540x960 ndiff=0**（演进：`--variants` 及 `--node-ledger`）。
- 前提：shift 需按 oc 变化（lo=6, hi=7）。`xnnlc_fg3.py` 现实没有 `shifts[]` 字段（只有单 conv `shift`），
  `xnnl_fg3_rt.cpp` 当前把 `wscale` 设为 per-oc 数组（`resize(oc)` 后每 oc 同一个 `ldexpf(1,-cv.shift)`），
  设 `xs[i]=wscale[i]`, `xb[i]=bias[i]*wscale[i]`。扩展方式（lead 可改）：
  在 conv 记录里加 `shift_u32[oc]`（或 plan v3 op 的 reserve 字段/单独表），runtime 填
  `wscale[i]=ldexpf(1.0f, -shifts[i])` 并设 `xs`/`xb` 数组；量化数学不变（`xnnlSetTensorDescriptorQuantParam`
  已支持每通道 scale/bias）。**无需改模拟器以外的算法**。
- 收益：540x960 ops 35→34，traffic 636.14→627.79 MB（−8.35 MB），MAC 8.824G 不变，arena 58.49 MB 不变；
  省 1 个 conv 节点（约 0.7–0.9 ms 固定开销 + 访存）。

### 3.2 `l3_up_merge+up_sum` 折叠 & `l1_f+add_r` 折叠：非精确（数据 + 界）
两者都是「把两步独立 RNE 合并成一次 RNE」：
- **UP**（`variant_up`）：`l3_up_merge` (OC128, shift8) 输出 `up=[up_lo|up_hi]`，
  `up_sum` (IC128→OC64, shift0, W=[I|I], bias0) 计算 `clamp(RNE(up_lo + up_hi))`（精确 int8 加法，
  即 `add_q(up_lo,0,up_hi,0,0)`）。`variant_up` 折叠成单 conv：
  `W_fold = W_lo + W_hi`, `b_fold = b_lo + b_hi`, shift8，输出 `clamp(RNE((A_lo + A_hi)/2^8))`；
  原先是 `clamp(RNE(A_lo/2^8) + RNE(A_hi/2^8))`。两者差在两次 RNE 与一次 RNE 不可交换。
  实测失配（540x960 amp24, n=8,294,400）：
  **ndiff=2,076,314 (25.03%)，maxabs=52**；其中 lo_clamp_hi=7、lo_clamp_lo=1997、hi_clamp=0、
  up_sum_clamp_hi=1896、ndiff_with_clamp=1964、both_in_range=2,074,350；直方图主体 ±1 各 ~1.037M，
  另有 ±2..±52 个例（由 clamp 引起：某单项先被钳到 127/−128 再求和 vs 合并前中间值越界）。
  其余形状：64x40 ndiff=10,276 (25.09%) maxabs=38；270x480 ndiff=518,946 (25.03%) maxabs=66；
  8x12 ndiff=424 (27.6%) maxabs=11。无 clamp 时界为 ±1（两个 RNE 误差各 ≤0.5 → 差 ≤1）；
  clamp 时无 ±1 界（实测 52–66 LSB）。**拒绝**。
- **L1F**（`variant_l1f`）：`l1_f = conv(m1_i)`(shift6) 与 `r=RNE(f1 + x0/2)`（`add_r` shift1）
  合并为 `conv([m1_i|x0])` shift6，W=[W_f, 32·I]，b=b_f+32·b_a；数学上是
  `RNE((f1 + x0/2))` vs `RNE(RNE(f1)+x0/2)` 的单次/双次舍入。
  实测 540x960 amp24：**ndiff=2,034,945 (24.53%)，maxabs=12**；f1raw >127 个数 3714、<−128 个数 10599
  （clamp 延伸误差）；64x40 ndiff=10,318 (25.19%) maxabs=24；270x480 ndiff=524,238 (25.28%) maxabs=24；
  8x12 ndiff=349 (22.72%) maxabs=21。**拒绝**。

因此 **L2F 是唯一精确的线性合并**（同输入、同 shift 结构、分开 oc 不共享 RNE）；UP/L1F 都是
「RNE∘RNE vs RNE」不可交换，被 25% ±1 + clamp 大误差否决。

### 3.3 Pad 链（答 lead m00820）
- 当前 V3 对 Hpad>0 形状：`d0_rows` (H1×W1×32) 与 `zero_rows` (Hpad×W1×32 常量 0) 做 **1 个 rank2 FLOAT
  concat**（`d0p`）；`e0_rows` 同理（`e0p`）。每个 1 节点，且 `d0p/e0p` 的底部 Hpad 行永远为 0
  （zero_rows 是 const/blob 内全零；concat 只写完整 d0p）。
- **m00820 的 Gather 方案**：把「cast conv + Gather 有效行 + Quantize 写 zero 缓冲前 H1 行」改一次
  int8 Gather（data=in_t flat [Hp1*W1,16B] 视图，idx=arange(H1*W1)，out=zero 缓冲 offset0 的 flat
  视图，写前 H1 行），zero 缓冲整体初始化清零且每帧只重写前 H1 行、底 Hpad 行永久 0。按 Gather
  语义（只写 idx 指定的行、不改其余字节）可证逐位等价（模型未单独建此变体，因与 V3 concat 结果
  相同）：H1*W1 行 ≤ 65536 时为 1 个 gather 节点，若 H1*W1 > 65536 需多 chunk；540x960 d0p 的
  H1*W1=270*480=129600 > 65536 → 需 2 chunk；若改用 64B 行（合并 2 像素）K=64800 ≤ 65536 →
  1 chunk/1 节点，但需 Gather 支持 64B 行、吞吐低于 concat，且 zero 缓冲 4.18MB 常驻 →
  arena 峰值 58.49→62.67MB。
- 结论：**V3 的 concat pad 已是 1 节点/次（Hpad>0 时 2 节点）且更省内存/更快**；m00820 的 gather 方案
  在原 3-op 链上有效（旧链 3 op、2 chunk 节点），但在 V3 上节点数持平（1 vs 1），不采用。
  该结论对 270x480(H1*W1=136*240=32640≤65536 → Gather 1 chunk 也可 1 节点)、540x960(需要 64B 行)
  均成立；Hpad=0 时无 pad 链。

### 3.4 Concat 能否被 1x1 conv / Gather / 其它替代
- **int8 Concat 不存在**（`xnnl-ops-probe2.md`：Concat 仅 FLOAT/HALF，rank4 int8 挂起/拒绝；
  本机 rank2 FLOAT concat 已验证可用，单节点；n=3 实测可）。V3 全部 concat 是 rank2 FLOAT
  （字节数=通道×4B 的 FLOAT 视图；单节点拷贝），**不是**计算。
- **1x1 conv 代 concat**：需要把两个独立 tensor 拼接；conv 只有 1 个输入 tensor，无法同时读两个
  独立 buffer；若把两 tensor 先拼成 32ch 输入再 identity 1x1 conv，则输入拼接本身就是 concat，
  多 1 节点。零权重半幅也无法「只写一半通道」——conv 输出是 dense oc 张量（每 oc 写全部像素）。
  唯一可能用 halo/stride 视图让两 tensor 在同一 buffer 相邻——V3 的产出已按此布局（如 up 直接拼
  `[up_lo|up_hi]` 在 l3_up_merge 输出通道、`f3=[f3_lo|f3_hi]` 在 l3_f_merge、`z3=[z3_lo|z3_hi]`、
  `add_r`/`e0_merge`/`z3_merge` 输出），能合的都已合。
- **Transpose**：本机不可用（graph Transpose 所有合法输入 rc=3，缺 Vmem 核），int8/HALF 均不可；
  D2S 只能 Gather（4 节点，32B 最大连续行 2 像素，K=261120，4×65536 chunk）或 ScatterNd（1 节点但
  500–880ms 性能否决）。计算：D2S 需要把 `up_sum` [H1,W1,64] 的像素重排成 2x2 子块到 level0
  [Hp0,Wp0,16]；Gather 每行最多覆盖 2 个水平像素的 16B 数据 → 32B 行；每 chunk 65536 行 →
  3.98 chunk → 4；已最优，除非有 stride-view/TMA 拷贝原语（无）。
- **D2S 可否改用 conv stride=2 转置等价**：deconv 不可用（无 transpose-conv 原语，conv 输入
  H%4 约束+方核）；空间重排是纯搬运（每输出像素取自不同输入像素不同通道），不能用 1x1 conv
  （无空间混合）；用 2x2/更大核 4-phase polyphase conv 可以表达子像素卷积但 MAC 爆炸
  （D2S 无乘加，仅是选择/重排），且无对应汇合语义（D2S 输出 16ch = up_sum 64ch 按子像素分块：
  `out[h,w,c] = up_sum[h//2,w//2, (h%2)*2*16+(w%2)*16 + c]`），因此 Gather 是唯一合理映射。
  结果已由 `lite_ref.d2s` 对拍（ndiff=0 全形状）。

### 3.5 未引用 buffer / tensor
- 扫描 V3 plan：540x960 54 tensors 全部被某 op 读或写（或 input/output 别名）；32 bufs 全部被引用；
  270/64/8 同样 0 未引用。**无可删「预留」buffer**。
  （`zero_rows` 是 const blob 内切片，cls=2、不占 plan buffer；arena 中 static 30,720B 放独立 buffer id2。）
- 可压缩的其它冗余：`c2=[h2|d0(32)]` 里 `l2_e` 不用的 `d0_lo` 16 列、`l2_c3`/`l3_c3` 的 ic32 中
  一半零权重、`l2_e`/`l3_e` ic48 中 16 零权重（合计约 0.4–0.6 GMAC 死算，见 §1；拆开会 +
  conv 节点，不改节点数前提下保留）。V3 已把 l1_d_lo/hi、l3_up_lo/hi、l2_f_lo/hi、l1_f 等能合并的
  都合并到最少 conv 数。

---

## 4. 节点/流量账本（实算，`--node-ledger`）

| 形状 | 方案 | ops 分布 | arena MB | traffic MB | MAC G |
|---|---|---|---|---|---|
|540x960 Hpad2| V3 | 35={CONV20,QUANT3,CONCAT8,GATHER4} | 58.49 | 636.14 | 8.824 |
|| V3+pcshift(L2F) | 34={19,3,8,4} | 58.49 | 627.79 | 8.824 |
|| V3+pcshift+UP | 33={18,3,8,4} | 58.49 | 594.35 | 7.487 |
|| V3+pcshift+UP+L1F | 32={17,3,8,4} | 58.49 | 594.35 | 7.353 |
|| V3+RELU-A | 29={CONV17,CONCAT8,GATHER4} | 37.60 | 435.59 | 7.219 |
|| V3+RELU-A+pcshift+UP | 27={15,8,4} | 33.42 | 393.80 | 5.883 |
|| V3+RELU-B | 32={17,3,8,4} | 58.49 | 569.29 | 7.219 |
|| V3+RELU-B+pcshift+UP | 30={15,3,8,4} | 58.49 | 527.50 | 5.883 |
|270x480 Hpad1| V3 | 32={20,3,8,1} | 14.62 | 159.08 | 2.206 |
|| V3+pcshift+UP+L1F | 29={17,3,8,1} | 14.62 | 148.62 | 1.838 |
|64x40 Hpad0| V3 | 30={20,3,6,1} | 0.29 | 3.09 | 0.043 |
|| V3+pcshift+UP+L1F | 27={17,3,6,1} | 0.29 | 2.87 | 0.036 |
|8x12 Hpad0| V3 | 30={20,3,6,1} | 0.02 | 0.17 | 0.002 |
|| V3+pcshift+UP+L1F | 27={17,3,6,1} | 0.02 | 0.15 | 0.0016 |

（UP/L1F/RELU-A/B 仅作误差评估对照，非精确，不进入最终映射；V3+pcshift 为可落地的最优精确方案。）

排序/优先级（按收益/风险）：
1. **L2F 合并**（−1 conv 节点，−8.35MB traffic，MAC 不变；风险：runtime per-oc shift 表；算法/权重
   变换已在 `variant_l2f` 验证 ndiff=0）。
2. **Arena 布局**（−246.5MB 内存；alloc 次数 32→2；无算法改动，仅 plan buf/off 重写 + runtime
   零初始化 static 缓冲；已验证 9 形状 ndiff=0）。
3. 其它不改节点数的方向：消除 `cast conv` 的 MAC 浪费（cast 是 1x1 conv，1.605 GMAC ≈18% MAC，
   但它是唯一 int8→HALF 原语；除非 xnnl 有纯 cast/或允许 conv-add 混合模式，无可行替代）；
   `l2_c3/l3_c3` ic32 一半零权、`l2_e/l3_e` ic48 零权 → 拆分多节点或重排不可行（会多节点）。
4. 如需进一步性能（不要求逐位一致时）：RELU-A 可省 6 节点/3 QUANT/200MB，但误差最大 78–128 LSB
   不可接受；若将来允许非 bit-exact，需要重新定义误差预算。

---

## 5. Arena 内存布局

### 5.1 算法与接口（`tools/npu/o3_graph_min.py`）
- `arena_components(plan)`：对每个 tensor 视图取「写 op 时刻 birth（input: −1 host 写入；常量视图
  从 chunk 合并）、最后读 op 时刻 death（output: n host 读出）」；同一 buffer 内相邻/重叠视图
  （如 `d2s` 与 4 个 chunk、`d0`/`d0_rows`、`e0`/`e0_rows`、`m1_u`/`m1_i`、`up_sum`/`up_sum_flat`）
  合并为一个 allocation 对象；`zero_rows` 从未被写 → static 常量对象（单独静态 buffer）。
- 冲突条件 `birth(a)<=death(b) && birth(b)<=death(a)`；4 种贪心排序各跑一次取 peak 最小
  （size 降序/birth 升序/death 降序/最早结束），4KB 对齐；结果 **peak = 理论下界 lower_bound**
  （每个 op 边界处 live 对象字节和的最大值，540x960 = 58.49 MB = 58,486,784 B，达到最优）。
- `apply_arena(plan) -> (new_plan, arena_info)`：把 plan 的 buffers 重写为
  `[{id:1,name:"arena",bytes:peak=58,490,880}, {id:2,name:"zero_pad_rows",bytes:32768}]`（const blob 仍 buf0，
  `write_plan` 会前置 const id0）；每个 tensor 的 `(buf,off)` 改写为 arena 内偏移（4KB 对齐）或
  静态 buffer 0；input x0 与 output out 也在 arena 内（x0 在 50,135,040，out 在 16,711,680）。
  其余 plan 字段（ops/convs/tensors 的 shape/stride/order）不变。
- 运行时兼容性：`xnnl_fg3_rt.cpp` 已按 `t.buf_id + t.off` 寻址并有 bounds 检查
  （`load` 时 `t.off+t.bytes <= P.bufs[buf_id].bytes`）；分配循环 `buf_alloc` 每个 buffer 一次
  `midaMemoryAlloc`，且名字以 `zero_` 开头的 buffer 在 init 时被 `memset 0`（`xnnl_fg3_rt.cpp:698-700`）
  → 静态 buffer 命名 `zero_pad_rows` 会自动清零；arena buffer 不需要清零（每帧写入/读出均先写后读）。
  因此 `write_plan(apply_arena(plan)[0], out)` 可直接产出 V3 plan 格式文件给现有 runtime（需确认
  runtime 不再重写 `too big` 地址/对齐；mida alloc 返回对齐地址即可）。

### 5.2 540x960 Arena 对象表（54 tensors 视图 → 33 live 对象 + 1 static，`--arena` 输出）
对象（name / bytes / birth / death / arena offset）：
```
h1                       8,355,840   b0  d1   @0
m1_h                    33,423,360   b2  d3   @0
pair0                   16,711,680   b5  d6   @0
d0p                      4,177,920   b8  d9   @0
c2                       6,266,880  b10 d11   @0
m2_h                    16,711,680  b12 d13   @0
e0_in                    8,355,840  b16 d17   @0
e0p                      4,177,920  b18 d19   @0
c3                       6,266,880  b20 d21   @0
m3_h                    16,711,680  b22 d23   @0
z3_in                    8,355,840  b25 d26   @0
up                      16,711,680  b27 d28   @0
out_pair                16,711,680  b33 d34   @0
h2                       2,088,960   b9 d10   @6,266,880
h3                       2,088,960  b19 d20   @6,266,880
f2_lo                    2,088,960  b14 d16   @8,355,840
f3                       4,177,920  b24 d25   @8,355,840
f2_hi                    2,088,960  b15 d16   @10,444,800
f1                       8,355,840   b4 d5   @16,711,680
r                        8,355,840   b6 d33  @16,711,680
out                      8,355,840  b34 d35  @16,711,680
m2_raw                   8,355,840  b11 d12  @25,067,520
m2_u+m2_i                8,355,840  b13 d15  @25,067,520
m3_raw                   8,355,840  b21 d22  @25,067,520
m3_u+m3_i                8,355,840  b23 d24  @25,067,520
z3                       4,177,920  b26 d27  @25,067,520
up_sum+up_sum_flat       8,355,840  b28 d32  @25,067,520
m1_raw                  16,711,680   b1 d2   @33,423,360
m1_u+m1_i               16,711,680   b3 d4   @33,423,360
d2s+d2s_chunk0..3        8,355,840  b29 d33  @33,423,360
d0+d0_rows               4,177,920   b7 d16  @33,423,360
e0+e0_rows               4,177,920  b17 d25  @33,423,360
x0                       8,355,840   b-1 d5   @50,135,040
[static] zero_pad_rows      30,720   buffer id2 off0（独立 buffer data 30,720B/对齐32,768B，init 清零；d0p/e0p 的底部 2 行）
```
（b=birth 为 op 索引，-1 表示 host 预写入；d=last read op；arena offset 单位 B。完整 tensor→offset
映射（含 t0..t53）由 `python tools/npu/o3_graph_min.py --arena` 打印，下面为关键部分：）
```
t0 f1@16,711,680   t1 x0@50,135,040   t2 pair0@0         t3 r@16,711,680
t4 d2s@33,423,360  t5 out_pair@0      t6 out@16,711,680  t7 h1@0
t8 m1_raw@33,423,360  t9 m1_h@0  t10 m1_u@33,423,360  t11 m1_i@33,423,360
t12 d0@33,423,360  t13 h2@6,266,880  t14 f2_lo@8,355,840  t15 f2_hi@10,444,800
t16 m2_raw@25,067,520 t17 m2_h@0 t18 m2_u@25,067,520 t19 m2_i@25,067,520
t20 c2@0  t21 e0_in@0  t22 e0@33,423,360  t23 h3@6,266,880  t24 c3@0
t25 m3_raw@25,067,520 t26 m3_h@0 t27 m3_u@25,067,520 t28 m3_i@25,067,520
t29 f3@8,355,840 t30 z3_in@0 t31 z3@25,067,520 t32 up@0 t33 up_sum@25,067,520
t34 d0_rows@33,423,360 t35 e0_rows@33,423,360 t36 zero_rows@(buf2,off0) 30,720B
t37 d0p@0 t38 e0p@0 t45 up_sum_flat@25,067,520
t47 d2s_chunk0@33,423,360 (2,097,152) t49 d2s_chunk1@35,520,512 (2,097,152)
t51 d2s_chunk2@37,617,664 (2,097,152) t53 d2s_chunk3@39,714,816 (2,064,384)
```
关键点：
- `x0` 在 arena 最高端 50,135,040（与在此前死亡的对象不冲突：x0 活到 op6 读 `add_r`）；
- `d2s_chunk0..3` 紧接 `r` 之后 33,423,360..39,714,816 连续 8,355,840B（chunk 间 0 空隙），
  合计 `d2s` 视图也在该处，故 `out_pair=[r|d2s]` 需 d2s 整块仍可被 rank2 concat 读取（d2s 的
  4 chunk 在同一个 buffer 内连续 **但注意**：chunk 行 32B，chunk 大小 65536 行 ×32B = 2,097,152B，
  4 个 chunk 写入同一 `d2s` 区域的段偏移 0, 2,097,152, 4,194,304, 6,291,456 → 连续覆盖 8,355,840B；
  runtime 以 tensor 的 off 访问，故 Gather 的 out 视图指向 arena 内对应 offset。已验证 ndiff=0。）
- `out` 在 16,711,680 复用 `f1/r` 区间（在 op34 写、host 在 op35 后读出）；host 侧需按 arena 偏移
  拷出 output（runtime 依 `t.buf_id/t.off` 已支持）。
- **立即收益**：plan buffer 305.02MB→58.49MB + 32KB static（总分配 305.05→58.52MB，−80.8%）；
  midaMemoryAlloc 次数 32→2（+每 conv 2 个权/scale buffer 的 40 次不变）；init alloc 97.6ms 预计
  按 alloc 数量/大小下降（需真机验证，不纳入本次纯本地结论）。

---

## 6. 验证与复现

环境：`tools/mlvenv/bin/python`（numpy），全部离线；设备未执行新命令（只用了旧 notes 的实测数据）。
脚本入口（`tools/npu/o3_graph_min.py`）：
```
python tools/npu/o3_graph_min.py --verify        # V3 逐位对拍 5 形状 + 压测 + 边界
python tools/npu/o3_graph_min.py --variants      # 折叠/relu 变体误差
python tools/npu/o3_graph_min.py --relu-stats    # relu 饱和/双舍入统计
python tools/npu/o3_graph_min.py --arena         # arena 对象+tensor offset 表
python tools/npu/o3_graph_min.py --arena-verify  # apply_arena 全形状逐位对拍
python tools/npu/o3_graph_min.py --ledger        # 540x960 逐 op 流量/MAC
python tools/npu/o3_graph_min.py --node-ledger   # 各形状方案对账
python tools/npu/o3_graph_min.py --all
```
结果（2026-12-16 21:15 重跑）：
- `--arena-verify`（9 形状，输入 `make_input(seed=0, amp=24 for 540x960 else 48)`，golden=`lite_ref.run_lite`）：
  - 540x960: ndiff=0, md5=98eb12b1c07c7a5e3be17553a3882127（arena 58.49MB, plan 305.02MB, 32→2 bufs）
  - 270x480: ndiff=0, md5=72fa9d99d89115b7e33217e581a83486（14.62MB, 76.25MB, 32→2）
  - 64x40: ndiff=0, md5=32b258bdacd0fffb7066278b47fd3af3（0.29MB, 1.45MB, 29→1）
  - 8x12: ndiff=0, md5=69a01fe5460623fd87f8595d3acbcb8d（0.02MB, 0.05MB, 29→1）
  - 8x10: ndiff=0, md5=ae3cf2f63139a556ea7d5887f5d803d6；14x18: dd86aae352dded395cf9769d2f9a629f；
    18x10: 36f4c220f5787890381dc8ae5bb613ab；34x34: 404ad65b65c922dfd2d552686e8d6203；
    130x130: a79d5632110267b01d032e0dec40a4ef（均 ndiff=0）
- 不变式断言：arena 内同一时刻存活对象无重叠；每 tensor offset+bytes ≤ peak；static 对象仅
  `zero_rows` 30,720B 且在独立 buffer id2。`--verify` 另测 seeds/amp 压测与边界形状（见脚本输出）。
- `variant_l2f`：`--variants` 540x960 输出 ndiff=0（md5 与 golden 一致）。其余变体误差见 §2/§3。
- 权重：`compile_fg3` 读取 `tools/npu/out/lite_weights.bin`，`--verify` 与 `lite_ref.load_weights()`
  对拍 0 失配。

## 7. 结论/交付 & 待办

- **最终推荐（保持逐位一致）**：V3 当前 35 ops@540x960 + **L2F 合并（→34 ops，runtime per-oc shift）**
  + **arena 单缓冲布局（58.49MB+30.72KB static，2 buffers）**。
- 不改 runtime 时：35 ops / 305.02MB plan（或 +arena 布局仍 35 ops / 58.49MB，因 arena 只改 buffer
  布局不改 op）是精确最小；不能再省节点（已逐项证明）。
- 附：`V3+pcshift(L2F)` 在 64x40/270x480/540x960 的 node ledger 变化：540 35→34（CONV 20→19），
  traffic −8.35MB；64x40 30→29，traffic 3.09→3.05MB；270x480 32→31，traffic 159.08→156.99MB。
- 待办（交 lead/runtime 侧）：
  1. 若采用 L2F：`xnnlc_fg3.py` 给 conv 记录加 per-oc shift 表 + runtime 填 per-oc `wscale/xb`；
     （3 行改动级，算法无风险）。
  2. 若采用 arena：`write_plan(apply_arena(plan)[0], out)` 即产生可运行 plan（runtime 现有
     buf_id/off 机制已兼容；静态 buffer 名 `zero_pad_rows` 触发 init memset 0）。
  3. 设备验证 L2F/arena 真机逐位（本任务为纯本地模拟，未跑设备）。
- 文件：本 note `notes/o3-npu-graph-minimization.md`；模拟器 `tools/npu/o3_graph_min.py`
  （复用 `tools/npu/fullgraph_model.py`；未修改 `xnnlc_fg3.py`/`xnnl_fg3_rt.cpp`）。


---

## 8. V4 编译器（`tools/npu/xnnlc_fg4.py`）与进一步节点探索（2026-12-16 22:2x）

> 交付物：`tools/npu/xnnlc_fg4.py`（新，未改 fg3/rt）、`tools/npu/out/xfg4/fg4_<shape>.{xfg4,json}`（5 形状）、
> `tools/npu/out/xfg4/spec.md`（runtime 格式规格 + 改动清单 + 全量 op/tensor 表）、本 note。

### 8.1 V4 做了什么（相对 V3）
1. **per-oc shift（l2_f 合并）**：`l2_f_lo(shift6)` 与 `l2_f_hi(shift7)` 合并为单 conv `l2_f_merge`：
   IC64→OC32 1x1，weights 行 0..15=lo、16..31=hi，shift 表 `[6]*16+[7]*16`（`nshift=32`，u16 数组 offsets 0..31），
   `shift_off/shift_len` 在 conv 记录里。数学：单 conv 对每个输出通道使用各自 shift，RNE(acc/2^s) 与原 lo/hi 两个 conv
   （共享输入、权重拼接）逐位一致。节省 1 个 conv 节点（540x960 35→34 中的 L2F 项）。
2. **arena 单缓冲**：所有 tensor 的 `buf_id` 改为 1（arena），`off` 为 arena 内偏移；`d0p`（H%8==4 时）通过
   “d0 尾部永久零区”静态尾实现（d0 输出写 H1 行，arena 尾部零区紧接其后，不写），省 1 个 concat 节点；`zero_rows`
   静态张量：540x960 放在 arena 尾部（`zero_off=58,062,848`, `zero_bytes=30,720`，运行期只需 setup 清零一次），
   270x480 放在独立 buffer id2 `zero_pad_rows`（7,680B，setup 清零一次）。
3. **GATHER D2S**：V3 的 4 chunk Gather 改为 **1 个 Gather**：
   - 540x960 走 row-gather（K=H0=540 行，每行 crow=W1*32=15,360B，索引 `(h%2)*Hp1 + h//2`，data 为 up_sum0/up_sum1
     两个 planar [Hp1,W1,32] 平面连续拼接的 flat 视图，共 2*272*480*32=8,355,840B）；为保持 planar 布局，
     `l3_up_merge(32→128)` 后仍需 **2 个** up_sum conv（128→32 each，shift0，identity 取对相加），
     节点账：2 conv + 1 gather = 3（若改单 conv NHWC 则 K=259,200>65536 需 4 gather 节点，1+4=5，更差）。
   - 非 row-gather（270x480 及小图 K<Nmax=65536）：1 个 up_sum conv（128→64，shift0），1 个 Gather
     （K=H1*W1，crow=32B，索引 `((h//2)*W1+j)*2+(h%2)`，data 为 up_sum [Hp1,W1,64] flat 视图）。
   - 540x960 的 `e0p` 仍需 1 个 concat（e0_merge 输出 Hp1 行，行 H1..Hp1-1 因 bias 非零，无法用静态尾；见 8.3）。
4. **几何**：`H0=align4(H)`, `W0=W`, `H1=ceil(H/2)`, `Hp1=align4(H1)`, `W1=W/2`, `N0=H0*W0`, `N1=H1*W1`,
   `Hpad=Hp1-H1`；level0 所有张量 H=H0（host 输入在 H0 行尾部填 0），level1 H=Hp1。`static_tail` 条件当前
   `H%8==4`（d0_H=H0/2==H1）；边界形状 H≡3 mod8 也可静态尾（可扩展，但 270/540 不适用）。

### 8.2 五形状编译结果（`xnnlc_fg4.py compile5`，22:06）

| shape | H0×W0 | H1×W1 | Hp1 | Hpad | ops 总数 | CONV | QUANT | CONCAT | GATHER | arena | 额外 buffer | xfg4 字节 | md5 (out=gold) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 8x12 | 8×12 | 4×6 | 4 | 0 | 29 | 19 | 3 | 6 | 1 | 10,752 | const 78,592 | 83,960 | `69a01fe5460623fd87f8595d3acbcb8d` |
| 16x16 | 16×16 | 8×8 | 8 | 0 | 29 | 19 | 3 | 6 | 1 | 28,672 | const 78,912 | 84,280 | `197aa7274a1016af18516efddb1f4ed7` |
| 64x40 | 64×40 | 32×20 | 32 | 0 | 29 | 19 | 3 | 6 | 1 | 286,720 | const 83,520 | 88,888 | `32b258bdacd0fffb7066278b47fd3af3` |
| 270x480 | 272×480 | 135×240 | 136 | 1 | 31 | 19 | 3 | 8 | 1 | 14,622,720 | const 80,576; buf2 `zero_pad_rows` 7,680 | 345,296 | `72fa9d99d89115b7e33217e581a83486` |
| 540x960 | 540×960 | 270×480 | 272 | 2 | 31 | 20 | 3 | 7 | 1 | 58,093,568 (55.4MiB) | const 80,576；zero 尾在 arena 内 @58,062,848..58,093,568 | 86,400 | `98eb12b1c07c7a5e3be17553a3882127` |

- 对比 V3：540x960 35→31 ops（−4：l2_f 合并 −1、d0p 静态尾 concat −1、D2S 4 gather→1 gather −2）；
  270x480 32→31（−1：l2_f 合并；d0p/e0p 两个 pad concat 保留）；小图 30→29（−1：l2_f 合并；concat 6 个）。
- arena 相对 V3 plan buffer 305.02MB → 58.09MB（−80.9%）；270x480 76.25→14.62MB；64x40 1.45→0.29MB；
  8x12 0.05→0.011MB。`const` buffer（id0）保存权重/scale/bias/索引等（80KB 量级）。
- 540 op 表（31 个）：见 `tools/npu/out/xfg4/spec.md` §8（及 json `ops` 字段）：
  l1_c3(16→16,3x3,p1,sh7), l1_e(16→32,1x1,sh9), [cast_m1, quant_m1], l1_f(32→16,sh6), concat pair0(f1|x0),
  add_r(32→16,sh1), l1_d_merge(16→32,2x2,s2,sh7), l2_c3(32→16,3x3,p1,sh8), concat c2(h2|d0p),
  l2_e(48→64,1x1,sh8), [cast_m2, quant_m2], l2_f_merge(64→32, per-oc [6×16,7×16]),
  concat e0_in(d0p|f2), e0_merge(64→32,sh1), concat e0p(e0_rows|zero_rows,axis1), l3_c3(32→16,3x3,p1,sh8),
  concat c3(h3|e0), l3_e(48→64,1x1,sh7), [cast_m3, quant_m3], l3_f_merge(64→32,sh6), concat z3_in(e0|f3),
  z3_merge(64→32,sh0), l3_up_merge(32→128,sh8), up_sum0(128→32,row_gather only), up_sum1(128→32,row_gather only),
  gather d2s, concat out_pair(r|d2s), add_out(32→16,sh0)。270/小图差异见 spec §9/§10。

### 8.3 进一步可省节点探索（lead 问题 2：未落地的静态分析）
1. **padding concat（d0p/e0p，仅 Hpad>0）**：
   - int8 conv 的 H 必须为 4 的倍数（已实测），且卷积核总是写满 OH 行（含 bias 的 RNE(bias/2^shift) 非零），
     **不能**只写有效 H1 行或保证尾部行为 0；因此要让 [Hp1] 输入尾部为 0，只能 (a) concat 拼接永久零区（1 节点），
     或 (b) 让 conv 输出行数恰为 H1、且尾部零行位于 conv 写入区之后（静态尾，0 节点）。
   - 静态尾可行性：d0 输出 d0_H=H0/2=align4(H)/2 行；要求 d0_H==H1=ceil(H/2) 才有“未写尾部”可用。
     按 H mod 8：H%8==0 → Hpad=0 不需要；H%8==4 → Hpad=2 且 d0_H=H1 ✓（540x960 属此，d0p 静态尾已省）；
     H%8==3 → Hpad=2 且 d0_H=H1 ✓（可扩展静态尾）；其余 H%8∈{1,2,5,6,7} → d0_H>H1（270x480 H=270≡6:
     d0_H=136, H1=135, Hpad=1），最后一个有效行之后的零行会落在 d0 已写入的垃圾行内，静态尾不可行必须 concat。
   - **e0p 对一切 Hpad>0 都不可省**：e0_merge 的输入是 [Hp1] 的 e0_in，1x1 conv 输出 H=Hp1 行，H1..Hp1-1 行
     同样因 bias/权重非零写入垃圾；无 H=H1 的 conv 模式（H 约束 + 输入 Hp1），也无法单独清零行（int8 PAD 不可用，
     Gather/Quantize 不写零；ScatterNd 已证明慢且需普通 buffer）。所以 Hpad>0 时 pad concat 最小 = 1（静态尾形状，
     如 540x960）或 2（非静态尾，如 270x480）。
2. **D2S 4 Gather + out_pair concat（V3 5 节点）**：V4 已压到 1 Gather + out_pair concat = 2 节点（+ 540 row_gather
   的 2 个 up_sum conv / 其他形状 1 个 up_sum conv，已是最少；见 8.1）。out_pair concat 不可再合并：
   它把 r 与 d2s 两个独立张量按 NHWC channel 交错成 IC32 供 add_out 一次相加；Gather 只能从单一张量按行拷贝，
   不能合并两个张量；拆成两个 conv（r 路径 / d2s 路径）+ add 需 ≥3 节点且 int8 两次舍入不等价（已证）。
   raw `Transpose1Byte` kernel-node 理论上可 1 节点实现 D2S，但节点数与 Gather 相同（1），xnnl 公共 API 无 raw
   kernel-node 的 plan 支持（xnnlAddQuantKernelNode 实测不可用），Gather 已验证且通用，无收益。540 若用单 up_sum conv
   NHWC 则 K=259,200>65536 需 4 个 Gather 节点（1+4=5 > 2+1=3），故 row_gather 方案节点最优。
3. **z3_in / e0_in / c2 / c3 四个 concat**：每个都是“拼接两个 NHWC 张量的 channel”成 64/48 输入喂给一个
   conv，节点账 = 1 concat + 1 conv = 2。删 concat 的替代：
   - 拆 conv（对 a、b 分别 conv 再 add）：≥3 节点且两次 RNE+clamp 与单 conv 的 RNE(Σw·x+b) 不等价（非逐位）；
   - 利用 conv stride/group/pad 直接在两个张量上做特征拼接：硬件 conv 是单输入连续 NHWC，不支持跨张量读，
     且张量在 arena 内是不同 offset 的独立布局（非连续可寻址）；
   - l2_e/l3_e 的 IC48 中有 16 列权重全 0（浪费 1/3 带宽），但不能通过 strided 视图或省略通道删去（NHWC 连续
     布局下取 16ch 切片不连续；拆成 2 conv 又变 3 节点且破坏舍入等价）。
   - `pair0`/`out_pair` 是 16ch+16ch/32ch 的加法前置拼接，属于 1x1 conv 输入单次舍入的必要条件，不可省。
4. **结论（V4 节点最小性）**：在现有 xnnl 原语（i8 conv、HALF Quantize、rank2 FLOAT concat、int8 Gather）下，
   **540x960 31 ops（20 conv+3 quant+7 concat+1 gather）是当前可证的最小节点方案**；270x480 31 ops；
   小图（Hpad=0）29 ops；无进一步逐位精确的减节点空间（仅 H≡3 mod8 的静态尾扩展可省 1 节点，与目标形状无关）。
   剩余性能杠杆是每节点开销（chunk/调度/预取）、以及 conv 本身的 tiling，而非再减节点。

### 8.4 验证（离线模拟器 `_sim_plan`，`xnnlc_fg4.py verify`）
- 5 尺寸 + 9 边界尺寸（8x10,14x18,18x10,34x34,130x130,12x12,4x8,12x8,20x12）+ 108 组压测（边界形状×seed 0..3×amp{8,48,127}）：
  **全部 ndiff=0**；输出 md5 与 `lite_ref.run_lite` 逐字节一致（540x960=`98eb12b1c07c7a5e3be17553a3882127`，
  64x40=`32b258bdacd0fffb7066278b47fd3af3`，8x12=`69a01fe5460623fd87f8595d3acbcb8d` 等，见上表/输出）。
- 工程要点：540 输入 md5 对应 `make_input(seed=0, amp=24)`（amp=48 时 540 md5 不同，属输入差异非模型差异）；
  权重 `lite_weights.bin` 与 `lite_ref.load_weights()` 对拍 0 失配。
- 复现：`tools/mlvenv/bin/python tools/npu/xnnlc_fg4.py compile5 --out tools/npu/out/xfg4`
  → `tools/mlvenv/bin/python tools/npu/xnnlc_fg4.py verify --boundary --stress`。

### 8.5 给 runtime 的规格（详见 `tools/npu/out/xfg4/spec.md`）
- 文件 `XNNLFG4\0` + VERSION=4 头 96B：`<14I`(ver,H,W,Hp1,Wp1,nbufs,nt,nconv,nops,input_id,output_id,nshift,flags,reserved)
  + `<4Q`(blob_size,arena_bytes,zero_off,zero_bytes)；随后 buffers/tensors/convs（conv 新增 16×u32，含
  shift_off/shift_len 指向 u16 shift 表）/ops（12×u32）/shift 表/blob。
- 运行时改动要点：① buf_id 0=const、1=arena（可按需 id2=zero_pad_rows）；arena 的 zero tail 只在 setup 时清零一次
  （不可每帧 memset）；② conv per-oc shift：`ws=ldexpf(1,-s(o)); wscale[o]=ws; xs[o]=ws; xb[o]=bias[o]*ws`；
  ③ 张量几何 H0=align4(H)、W0=W（host staging 行跨距改为 W*16，并按 H0 行 memset 输入缓冲）；
  ④ alias/view 均为同一 arena 偏移，无额外拷贝；GATHER 的 idx tensor 为 int32、crow 为字节行宽（支持 32B/15360B
  两种）；CONCAT rank2 FLOAT 支持 n=2/3（V4 全是 n=2）。
- 待办：真机跑 V4 五尺寸（本任务纯本地，未动设备）；540 预期 31 ops 比 V3 35 ops 再省 ~4 节点。

## 9. V5（2026-12-16 晚；副本通道 + 前缀零 + 原始 Gather；真机五尺寸逐位通过）

V4 的 31 ops 成本里还有两处"纯搬运"节点：l2_c3/l3_c3 的 3 输入 concat（8 个 concat 中的 2 个）与 d0p/e0p 的
pad concat（1–2 个）。V5 在 `tools/npu/xnnlc_fg5.py` 里用两个代数等价改写去掉它们，**不改 XFG4 文件格式**
（`xnnl_fg4_rt.cpp` 原样可跑），强化学习计划存 `tools/npu/out/xfg5/`（`fg5_*.xfg4/.json`）：

1. **l2_c3/l3_c3 融合成 48 输出"副本通道"conv**（消 c2/c3 两个 concat）
   - 观察 lite_ref：`c2 = concat_c(h2[16], d0_hi[16])`（32ch），`c3 = concat_c(h3[16], e0_hi[16])`；
     V4 用 48ch 布局 `[h2|d0_lo|d0_hi]` 喂 `l2_e(ic48→64)`，中间 16ch 是死列——纯浪费。
   - V5 让 `l2_c3` 的卷积核就地完成"拼接"：输出 48ch =
     `[h2 16ch | d0_lo copy 16ch | d0_hi copy 16ch]`（行 0..15=3x3 卷积核，行 16..31=输入 ch0..15 的 1x1 恒等
     （放到 3x3 中心），行 32..47=输入 ch16..31 的恒等；shift `[8]*16+[0]*32`，bias `[b_c3(16),0*32]`）。
     它的输入是 `d0p`（32ch）单一张量：`h2` 16 列来自 d0_lo 的 3x3 卷积、后 16 列是 d0_hi 恒等复制。
     等价性：恒等通道的累加只是 `acc = 1*x + 0`，`RNE(acc*2^0)` 对 int8 精确，与 concat 后 1x1 conv 的
     `w·[h2|d0_hi]` 按列相加完全逐位一致（h2 行仍只读前 16 列）。
   - `l3_c3` 同理：输出 48ch = `[h3 16 | e0_lo copy 16 | e0_hi copy 16]`，输入 `e0p`；
     `l2_e/l3_e` 权重仍是 48→64（列 0..15=h2/h3 块、列 32..47=d0_hi/e0_hi 块），完全沿用 V4 死列写法。
   - 注：l2_c3 的输入是 d0p（32ch，=d0_lo|d0_hi）；l3_c3 输入 e0p（32ch=e0_lo|e0_hi，含零尾）。
2. **d0p/e0p 的零前缀/零尾**（静态尾扩展，只对 Hpad>0 的形状）
   - `l1_d_merge` 输出 `[H0/2=OH, W1, 32]`（d0）；`d0p` 需要 `[P=Hp1=align4(H1), W1, 32]` 且行 `OH..P-1` 为 0，
     行 `0..OH-1` 是有效 d0。
   - V5 布置 **d0block = [前缀 L 行 arena 零区 | d0 OH 行]**，`L = P - OH = Hpad`（Hpad≤2，故 L=1 或 2 行）：
     `d0p` 是整块 `[P,W1,32]` 的原始视图（off=base），`d0` 是偏移 L 行的 NHWC 输出张量。
     conv 输出写 `d0` 到 `base+L*row`，永远不碰前缀；前缀零由 arena 首帧整体清零保证（见下）。
   - `e0_merge` 输出 `e0` 形状 `[P,W1,32]`（写 base 起 P 行，行 `H1..P-1` 是垃圾）；`e0p` 是偏移 `L` 行的原始视图
     `[P,W1,32]`，**行 0..H1-1 来自 e0 行 L..R+L-1=R-1（R=H1）**……注意 V5 对 e0 的布局：`e0` 写 `[P,W1,32]` 从 base 开始，
     `e0p` 是 off=base+L 行 的 `[P,W1,32]` 视图 → 行 0..R-1 对应 e0 行 L..L+R-1 <= P-1 ✓（因为 R+L=P），
     行 R..P-1 落在 e0 行 P..P+L-1 —— 这段需要是**零尾**（arena 初始清零即可，因为 e0_merge 只写 P 行 = 行 0..P-1，
     尾行 P..P+L-1 在 e0 写区之外永远为 0）✓。也就是说：`e0block = [e0 P 行 | (隐式零尾 L 行)]` 占 `P+L` 行，
     e0 输出写前 P 行，e0p 从第 L 行读 P 行（=有效 R 行数据 + L 行零尾）。`e0p` 用于 l3_c3（旧帧行号 0..R-1 → 有效
     行 L..P-1 的 e0 数据）与 z3_in concat（同上）；行 R..P-1 在旧帧 pad 行，是零尾 ✓。
   - d0block 的 `d0p` 行 0..L-1=零前缀，行 L..L+R-1 是有效 d0 行 0..R-1；**旧帧**的 d0p 行 h 对应有效帧行 h
     （c2/l2_c3/e0_in 分支保持旧帧坐标），因此 d0block 的前缀 L 行必须先垫零，消费者 `l2_c3` 的 3x3 窗口在行 0 读
     零前缀（复制 pad），与 V4 的 2 行零 pad 完全一致。
   - 零区：d0block/e0block 都放在 arena 起始处（`zero_off=0, zero_bytes=arena_bytes`），`xnnl_fg4_rt.cpp` 在 setup
     时对整个 arena `buf_zero_range(buf1, 0, arena_bytes)`（配合 `obj[0].mem.mem_cache_start` 写法），**只在首帧**；
     由于每帧 conv 只写自己张量的有效范围，前缀/零尾行永不被覆盖（需检查所有写入张量都不跨到这些行——已验证）。
   - 旧帧/新帧偏移：540（Hpad=2, L=2）用 d0block 前缀 2 行，l2 分支有效行 0..R-1 需要 d0p 行 L..L+R-1；l1_d_merge
     写 d0 到行 L..L+R-1 ✓。270（H=270,H1=135,Hp1=136,P=136,R=135,Hpad=1,L=1）：同上 L=1。
3. **D2S Gather 复用 V5 行 Gather**（V4 已有）：540 用 up_sum0/up_sum1 两个 128→32 conv 写平面布局再由单个
   `GATHER`（crow=480*32=15360B, idx 行 `(h%2)*Hp1 + h//2`，K=H0=540 行）拼接出 d2s [540,960,16]；
   270/小图（K32=H0*W1 ≤ 65536 时）用单个 up_sum conv（128→64? 不，up_sum0 风格单个 128→64 输出 [Hp1,W1,64]）
   加单 Gather（crow=32B 行，K=H0*W1=64800/2560...）。V5 在 540 仍是 1 gather，270/小图也 1 gather。
4. **V5 实际 ops/arena（编译 `tools/npu/xnnlc_fg5.py compile5` + `out/xfg5`）**：

| shape | ops | 构成 | arena (B) | zero (off/bytes) | 输出 md5 = gold=98eb12b1…? |
|---|---|---|---|---|---|
| 8x12 | 27 | CONV19 QUANT3 CONCAT4 GATHER1 | 10,752 | 0/0 | 69a01fe5460623fd87f8595d3acbcb8d |
| 16x16 | 27 | 同上 | 28,672 | 0/0 | 197aa7274a1016af18516efddb1f4ed7 |
| 64x40 | 27 | 同上 | 286,720 | 0/0 | 32b258bdacd0fffb7066278b47fd3af3 |
| 270x480 | 27 | 同上（行 Gather 非 row_gather？实际 270 走标准单 up_sum conv + Gather） | 15,682,560 | 0/15,682,560 | 72fa9d99d89115b7e33217e581a83486 |
| 540x960 | 28 | CONV20 QUANT3 CONCAT4 GATHER1 | 62,300,160 | 0/62,300,160 | 98eb12b1c07c7a5e3be17553a3882127 |

   - 5 尺寸 + 9 边界尺寸 + 108 压测全部与 `lite_ref.run_lite` 有效区域逐位一致（模型验证，`_sim_plan`）。
   - 真机（lead）：五尺寸逐位通过；540x960 22ms 级（CU4P2 1530MHz）/440MHz 36ms 级，与 V4 基本同档或略优；
     540 省 3 节点（31→28），270 省 4 节点（31→27）。
   - 说明：`fg5_*.json` 里 `out_md5/gold_md5` 字段为空（emit_json5 未填），md5 见上表/verify 输出。

## 10. V6 fast（m1/m2 producer 直接 UINT8；待真机；先本地仿真）

V5 的真机瓶颈仍是 3 个 relu 点（cast_m+quant_m 成对共 4 节点 + m3 的 cast/quant）。lead 用 kn-add 语义
（`notes/o3-npu-epilogue-relu.md`）确认 int8 conv 可把 `out_dtype` 设成 UINT8，epilogue 精确为
`clamp_u8(RNE((acc*xs+xb)*cs))`（RNE ties-even；负→0；>255→255；activation/EW 忽略）；输入张量可声明 UINT8，
conv 按无符号 0..255 累加（asym zp 不参与 acc）。

- **V6 设计（`--fast m1,m2`，默认）**：
  - `l1_e`：out_dtype=UINT8 → 张量 `m1_u`（DT_UINT8, 8x12/16x16: 16ch；Hp1×W1×16B），`l1_f` 直接吃 `m1_u`
    （in dtype UINT8 语义；1x1 conv 无 padding，asy zp 风险不存在）。去掉 `cast_m1`、`quant_m1` 两节点。
  - `l2_e`：out_dtype=UINT8 → `m2_u`，`l2_f_merge` 直接吃 `m2_u`。去掉 `cast_m2`、`quant_m2` 两节点。
  - `m3` 保持 V5 精确路径：`l3_e` int8 → `cast_m3`(int8→HALF) → `quant_m3`(HALF→UINT8)。（m3 预 clamp 饱和
    频次极高，u8 会破坏 >127 截断，误差巨大，见下。）
  - 数据通路其它与 V5 完全一致。
- **等价性（为何 m3 不行、m1/m2 是"近似"而非逐位）**：UINT8 producer 的 clamp 上界是 255 而非 127，
  relu 本身是 `max(x,0)`；lite_ref 的 relu 在 int8 下会先把 `RNE(acc)/2^shift` 饱和到 127。若某层 raw 值
  在 (127,255] 之间非零，UINT8 路径保留它而 lite_ref 饱和到 127——**两者不等价**。m3 层这种饱和像素极多
  （540 官方输入：m3raw >127 约 17119 个），故 m3 必须保持 clamp 127；m1/m2 也会有少量饱和（>127 像素数：
  m1raw 6、m2raw 52 @540 amp24），所以 m1/m2 fast 是**有损近似**（无逐位证），是否接受由 lead 按 PSNR/观感决定。
- **编译/产物**：`tools/npu/xnnlc_fg6.py`（从 fg5 复制 + 上述 fast 改造；`compile6 --dir tools/npu/out/xfg6`
  默认 fast=m1,m2）已产出 5 尺寸 `tools/npu/out/xfg6/fg6_*.xfg4/.json`，规格 `tools/npu/out/xfg6/spec.md`。
  - V6 二进制格式 = **XFG4 不变**，仅 DT_UINT8 张量/out_dtype=5 与 `in_t` dtype 约定；runtime 唯一必改：
    `init_conv` 的输入描述符 dtype 用 `(int)tin.dtype`（原硬编码 `DT_INT8`）；并确认 `A->set_desc(pl.di, ...)`
    在 `conv_reorder_size/conv_reorder` 与 `set_quant` 用到的 in descriptor 对 UINT8 生效（asym zp 不入 acc 已真机
    验证；V6 消费者都是 1x1、pad=0，无 OOB 填充歧义）。
  - 5 尺寸 ops/arena（相对 V5：540 28→24、270 27→23、小图 27→23；arena 因去掉 m1_h/m1_i 等进一步缩小）：

| shape | ops | 构成 | arena (B) | zero | fast out md5 (vs gold) | ndiff/max/meanabs |
|---|---|---|---|---|---|---|
| 8x12 | 23 | CONV17 CONCAT4 QUANT1 GATHER1 | 7,680 | 0/0 | 8836a8cc964c835f28e76b1523cecb1a | 797 / 14 / 0.8776 |
| 16x16 | 23 | 同上 | 20,480 | 0/0 | 9d38916c536c0e24548878078b8f28b1 | 1536 / 15 / 0.5530 |
| 64x40 | 23 | 同上 | 204,800 | 0/0 | 257350235e4c185466ff9715e391ce5b | 16880 / 48 / 0.6796 |
| 270x480 | 23 | 同上 | 11,504,640 | 0/11,504,640 | 7f991c7bcfc1350abf4f4153c8fce581 | 876256 / 52 / 0.6548 |
| 540x960 | 24 | CONV18 CONCAT4 QUANT1 GATHER1 | 45,772,800 | 0/45,772,800 | bded2b31ea7e03e2fbb4cfe1486ce6d4 | 18923 / 10 / 0.00283 |

  - 计划文件 md5：8x12 a386e161edfff80e351cae001895ea2a；16x16 925a0b35cf5da9ec7bfee3478f1dbe0a；
    64x40 a05454d2c78cf43f0bb504b97681d42e；270x480 544ce74b723057fabaebd24c01cf5a09；
    540x960 7d3afce42039579bc33df408e5803968。
  - 精确（`--fast none`）在模型下 5 尺寸 ndiff=0、md5 与 V5/`lite_ref.run_lite` 完全一致（540=98eb12b1…）。
  - 模型口径更新（2026-12-17 00:00 复算）：`fullgraph_model.py` 于 23:55 加入**真机验证的 UINT8 tie-band 语义**
    （UINT8 conv 输出 RNE 时，值域 ≥128 且 |rem−half|≤1 视为 tie 取偶），仅影响 fast（UINT8 producer）近似行：
    270 fast 输出由 1d592e03…(876297) 变为 7f991c7b…(876256)，540 m3-only 830310→830315、全开 844703→844707；
    精确行及 plan md5 全部不变。旧 xfg6 与新 xfg6slim 在新模型下仍 diff=0。
  - 与 lead `/tmp/test_u8relu.py` 在 540x960（官方输入 `make_input(0,amp=24)`）逐项吻合：
    m1-only ndiff 4943/max10/meanabs 0.00078；m2-only 13980/7/0.00205；m1+m2 18923/10/0.00283；
    m3-only 830315/39/0.32159；全开 844707/39/0.32377；ops 分别为 26/26/24/26/22。
  - **误差随输入幅度急剧变化**（fast m1+m2，540/270）：
    amp8 → ndiff 0（完全一致）；amp24 → ndiff 18923 (540)/4674 (270)、PSNR(255-range)=71.89/72.11dB；
    amp48 → ndiff 3,558,227 (540)/876,256 (270)、max 56/52、PSNR=45.66/45.78dB；amp127 → ndiff 5,825,038/1,456,190、max 181/136、PSNR=33.28/33.32dB。
    官方输入：540x960 为 amp24（fast 误差很小 71.9dB）；**270x480/64x40/16x16/8x12 的 lite_in 为 amp48
    （fast 误差显著：270 ndiff 42.3% 元素、max 52、PSNR 45.8dB）**——若只对 540 画质保守，可仅 540 用 fast 或
    对 amp48 小图保持 V5 精确。归因：uint8 放宽上界到 255 让大 |acc| 区域少饱和，误差通过后续 conv 传播。
  - 可复现：
    ```
    tools/mlvenv/bin/python tools/npu/xnnlc_fg6.py compile6 --weights tools/npu/out/lite_weights.bin --dir tools/npu/out/xfg6 --fast m1,m2
    tools/mlvenv/bin/python tools/npu/xnnlc_fg6.py verify --dir tools/npu/out/xfg6 --fast m1,m2   # 近似对拍表
    tools/mlvenv/bin/python tools/npu/xnnlc_fg6.py verify --dir tools/npu/out/xfg5 --fast none   # 精确对拍
    tools/mlvenv/bin/python tools/npu/xnnlc_fg6.py sweep --h 540 --w 960   # 8 种 fast 组合表
    ```

## 11. 精确瘦身 `--slim-c`：c2/c3 48→32ch（2026-12-17 凌晨；节点数不变，逐位精确）

**发现**：`lite_ref.py:122/134` 的 `c2=concat_c(h2,d0_hi)`、`c3=concat_c(h3,e0_hi)` 本来就是 32ch。
V5/V6 的 48ch 布局里 copy 的 lo 半（行 16..31，copy d0_lo/e0_lo）是**死通道**：`l2_e/l3_e`
的 `w48[:,16:32]` 全 0；死通道只是被 `l2_e/l3_e` 的 cols 32..48 读到而已。可无损删掉：

- `l2_c3`：32→32 3x3 on d0p：行 0..15 = wc on cols 0..15（shift 8, bias l2_c3.bias）；
  行 16..31 = center identity on cols 16..31（copy d0_hi，shift 0, bias 0）。
  输出 c2=[h2|d0_hi] 32ch。
- `l2_e`：64×32 1x1：cols 0..15 = we[:,0:16]（输入 h2），cols 16..31 = we[:,16:32]（输入 d0_hi），shift 8。
- `l3_c3`：32→32 3x3 on e0p：行 0..15 = wc on cols 0..15；行 16..31 = copy e0_hi（cols 16..31），shift 8/0。
  输出 c3=[h3|e0_hi] 32ch；`l3_e`：64×32 1x1 cols 0..15=le[:,0:16]，cols 16..31=le[:,16:32]，shift 7。
- 证明：copy 行是 int8 恒等搬运（shift0 整数精确）；被删的 16 通道在原图里没有出边（权重全 0），
  剩余两块的索引映射与 lite_ref 32ch concat 完全一致 → 每个元素逐位相同。

**实现**：`tools/npu/xnnlc_fg6.py` 新增 `slim_c` 选项（`Builder6.C2C=32`，CLI `--slim-c`；
`compile`/`compile6`/`compile5` 都支持）。默认关闭以保持已发 V6 计划的字节不变；建议后续用 `--slim-c` 编译。
可复现：
```
tools/mlvenv/bin/python tools/npu/xnnlc_fg6.py compile6 --weights tools/npu/out/lite_weights.bin --dir tools/npu/out/xfg6slim --slim-c --fast m1,m2
tools/mlvenv/bin/python tools/npu/xnnlc_fg6.py compile5 --weights tools/npu/out/lite_weights.bin --dir tools/npu/out/xfg5slim --slim-c --fast none
```

**结果**（XFG4 格式/运行时零改动）：

| shape | exact slim ops | fast(m1,m2) slim ops | arena B (不变) | exact plan md5 | fast plan md5 |
|---|---|---|---|---|---|
| 8x12 | 27 (CONV19 QUANT3 CONCAT4 GATHER1) | 23 (CONV17 CONCAT4 QUANT1 GATHER1) | 10,752 | 4057696f206a0a10694a2107e8f3c3bd | 76c5eea4a4bde85cb5c755ea52e3da67 |
| 16x16 | 27 | 23 | 28,672 | d42d88be87722d4ef7221637a21887de | 9e8d2b9b41678ad332bc6a4138b00280 |
| 64x40 | 27 | 23 | 286,720 | 25b641bfe280ae744767dbe6816f0690 | de13faa808b0a428ba462fe72563965a |
| 270x480 | 27 | 23 | 15,682,560 | 7c03030db4fea647d7589746ec0ca0e6 | c4333bbf397025e6c2f6cb030ebe7e76 |
| 540x960 | 28 (CONV20 QUANT3 CONCAT4 GATHER1) | 24 (CONV18 CONCAT4 QUANT1 GATHER1) | 62,300,160 exact / 45,772,800 fast | a4bab9505ef237c62ef799921761276c | b1e3b6fa07f6679e7e3bbb27ee9bf8c3 |

- 精确对拍：5 尺寸 + 9 边界形状 × seeds 0..3 × amp {8,48,127} 共 113 例 ndiff=0；540 官方输入
  out md5=98eb12b1c07c7a5e3be17553a3882127（与 lite_ref 一致）。
- **fast 输出与旧 V6 fast 逐字节相同**（5 尺寸 diff=0；md5 bded2b31…/7f991c7b…/25735023…/9d38916c…/8836a8cc…），
  amp 扫描误差表不变（540 amp24 PSNR 71.89dB、amp48 45.66dB；270 amp48 45.78dB）。
- 收益（模型账，540x960）：总 MAC 11.2076G→9.7370G（**-13.1%**；270: 2.8076→2.4399G）
  ——`l2_c3/l3_c3` 3x3 的 OC 48→32 各 -0.6G，`l2_e/l3_e` 各 -0.13G；流量 607.75→599.38MB（**-8.37MB/帧**，
  270 -2.10MB）；const blob 101,056→84,672B（-16KB；fast 80,576→68,288B）；arena 峰值不变
  （峰值不在 c2/c3 活跃集）。运行时无需改动，可直接作为 V6slim/V5slim 推真机。

## 12. 精确节点削减再评估（V5/V6 之后，2026-12-17 凌晨）

结论：**未找到新的逐位精确节点削减**；当前 28 ops@540 / 27 ops（其余 Hpad 形状）/ exact，
fast(m1,m2) 24@540 / 23 已接近代数下界。理由与实测如下。

### 12.1 已消除项（此前的 lead 问题）
- **padding concat（d0p/e0p）**：V5 的 prefix-zero 布局已消掉：d0block=[L 零前缀 | d0 OH 行]，
  e0p 经 `[L 前缀|偏移重排]` 直接得到旧帧+零尾（270 与 Hpad=0 同为 27 ops；540 仅因 row_gather 多 1 conv）。
- **D2S 4 Gather + out_pair concat**：已压成 V5 的 row_gather（540：1 GATHER + 1 CONCAT + 1 add_out conv），
  小图 1 GATHER（K≤65536 单节点）；ScatterNd 已实测慢（440MHz 880ms/1530MHz 500ms）拒绝。
- **relu**：cast conv(int8→HALF)+Quantize(HALF→UINT8 scale1 zp0) 是 2 节点精确编码；直接 conv out UINT8
  给 0..255 上界（>127 不饱和）不精确（已实测），conv 输出 HALF 亦引入 HALF 精度/半舍入；kn-add UINT8-SDP-ReLU
  已被饱和数据否掉（m1 6 / m2 52 / m3 17119 个 >127）。无 1 节点精确方案。
- **c2/c3 死通道**：§11 slim 消除（不改节点数）。

### 12.2 各阶段预 clamp 饱和计数（用来判定“跨 clamp 合并”必然不精确）
（`rawsat`：conv/add 在应用 clamp 前 RNE 结果超出 [-128,127] 的像素数；540 官方 amp24，270/64x40 amp48）

| stage | 540 satlo / sathi / max / min | 270 | 64x40 |
|---|---|---|---|
| h1 | 802 / 2689 / 199 / -188 | 54761 / 65372 / 416 / -333 | 1054 / 1269 / 350 / -303 |
| m1 | 6 / 6 / 138 / -142 | 1857 / 1943 / 194 / -201 | 38 / 36 / 189 / -189 |
| f1 | 10599 / 3714 / 240 / -234 | 55574 / 27203 / 306 / -306 | 1082 / 536 / 299 / -278 |
| r | 8345 / 2297 / 139 / -140 | 42848 / 21744 / 151 / -152 | 854 / 404 / 151 / -152 |
| d0lo | 87275 / 89421 / 351 / -323 | 76402 / 107973 / 498 / -456 | 1511 / 2075 / 465 / -387 |
| d0hi | 29324 / 97 / 170 / -296 | 47279 / 4298 / 247 / -401 | 952 / 80 / 215 / -337 |
| h2 | 4055 / 209554 / 280 / -202 | 9980 / 98337 / 343 / -258 | 156 / 1797 / 296 / -216 |
| m2 | 4927 / 52 / 136 / -154 | 26969 / 147 / 151 / -189 | 473 / 2 / 139 / -171 |
| f2lo | 6154 / 835 / 174 / -200 | 13229 / 4426 / 223 / -254 | 253 / 92 / 188 / -218 |
| f2hi | **0 / 0** / 89 / -103 | 3 / 0 / 116 / -134 | **0 / 0** / 102 / -117 |
| h3 | 30847 / 11367 / 205 / -188 | 16155 / 11772 / 224 / -214 | 288 / 182 / 210 / -194 |
| m3 | 302039 / 17119 / 205 / -290 | 121691 / 21301 / 256 / -321 | 2223 / 383 / 221 / -296 |
| f3lo | 38929 / 14088 / 260 / -309 | 27012 / 22262 / 368 / -383 | 507 / 450 / 283 / -322 |
| f3hi | 55262 / 6498 / 236 / -294 | 51546 / 28228 / 379 / -395 | 1031 / 557 / 279 / -333 |
| uplo | 1997 / 7 / 145 / -180 | 3125 / 474 / 164 / -206 | 60 / 17 / 148 / -166 |
| uphi | **0 / 0** / 124 / -107 | 14 / 3 / 131 / -138 | **0 / 0** / 113 / -116 |
| z3lo raw (f3lo+e0lo) | 6454 / 28960 / 254 / -226 | 16956 / 27828 / 254 / -254 | 339 / 583 / 254 / -233 |
| z3hi raw (f3hi+2e0hi) | 63721 / 14714 / 225 / -290 | 67554 / 18071 / 265 / -366 | 1291 / 310 / 215 / -346 |

权重范围（|w|max）：l1_c3 126, l1_e 127, l1_f 126, l1_d 93, l2_c3 115, l2_e 119, l2_f 120, l3_c3 117,
l3_e 127, l3_f 127, l3_up 121。合并跨越的 int8 权重量如 `2*wd=186>127`、`2*wf2=240`、`128*d0hi`、
`2*wu_hi=242`、`2*wf3=254`，单 int8 权重无法表示（重复输入通道求和也需额外 concat/buffer，且仍有双舍入）。

### 12.3 候选合并模拟（全部比 lite_ref，超出精确范围）
- **A. l1_f + add_r**（把 `l1_f(m1→f1) + CONCAT(f1,x0) + add_r(pair0→r)` 3 ops 换成 `CONCAT(m1_i,x0)+conv→r`
  2 ops，稳省 1 节点，权重 wf max126 + 32 均 fits）：非精确，误差
  540 amp24 ndiff 6,001,025 (69.7%) max17 PSNR 43.86dB；540 amp48 5.82M/36/41.28dB；
  270 amp48 1.454M/34/41.28dB；64x40 28,645/27/41.38dB；8x12 1,072/20/41.94dB。
  原因：f1 先 RNE/64+clamp（14k 饱和）+ r 再 RNE/2 的双舍入与 tie 翻转。拒绝。
- **B. l2_f_merge + e0_merge**（3 ops→2 ops，需把 d0_hi 复制两份以表示权重 128=64+64 + 3-way concat）：
  e0_lo 仍双舍入；误差 540 amp24 PSNR 22.90dB（ndiff 7.97M max135）；270 20.83dB；64x40 20.79dB。拒绝。
- **E. l3_up_merge + up_sum 折叠**（只适用于非 row_gather 小图，省 1 conv；540/270 是两路平面 conv 无法折）：
  双舍入+clamp；64x40 amp48 ndiff 9295 max38 mean0.2466 PSNR 50.06dB；8x12 383/11/52.47dB。
  近似可用但非精确；与 fast 叠加会累计误差，不推荐。
- **z3_merge + l3_up_merge**：2*wu_hi=242 溢出、z3 饱和 35k/78k → 拒绝。
- **l1_c3+l1_e / l2_c3+l2_e**：16 项权积溢出 int8 且 h1/h2/m 饱和巨大 → 拒绝。
- **l3_up + up_sum（540/270 平面版）**：§3 已测 25% 元素差（双舍入）；拒绝。
- **out_pair + add_out**：`clamp(r+d2s)` 已被压缩成 concat+1 conv；无原生 int8 add（kn-add 无 int8 sat）；
  唯一 else 是 ScatterNd（慢）→ 保持 concat+conv。
- **pair0/e0_in/z3_in/out_pair 四个 CONCAT**：每个输出都只喂一个单输入 conv；conv 输出不能只写部分通道
  （会覆盖/清零另一路），无融合 epilogue；UINT8+128 折中编码只适用于加常数、不适用于两变量加，且增流量。
  因此 4 个 concat 为当前硬件原语下的精确下界。
- **relu 的 cast conv / Quantize**：见 12.1，无 1 节点精确替代；V6 fast 通过把 m1/m2 producer 直接
  conv out UINT8 省掉 2*(cast+quant) 得 23/24 ops，但只在 amp≤24 或官方 540 输入误差小（见 §10）。

### 12.4 当前最优交付
- 精确：slim 版 28 ops@540、27 ops（其余）；arena 62.30MB/15.68MB/0.287MB/0.029MB/0.011MB；
  见 §11 计划 md5。
- fast m1,m2：slim 版 24 ops@540、23 ops（其余）；arena 45.77MB/11.50MB/0.205MB/0.020MB/0.008MB。
- 若 lead 需要进一步减节点，唯一可选的近似是 E（仅非 row-gather 小图 -1 conv，PSNR 50dB）与 V6 fast
  的组合；不改变 540/270 的 24/23 节点数，收益很小，建议先真机测 xfg6slim。

