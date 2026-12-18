# FSR 4.1.2 Lite 整图无 CPU 胶水 · 全 NPU 重写设计（xnnl / 玄戒 O3）

日期：2026-12-16 · 作者：algebra（逆向 team 子任务 fg-rewrite）
配套模拟器：`tools/npu/fullgraph_model.py`（纯 CPU、逐位对拍当前 `tools/npu/lite_ref.py:run_lite`）
任务：把 FSR 4.1.2 Lite 整张 int8 图（15 conv + 3 RELU + 6 ADD_SHIFT + 2 CONCAT + 1 D2S_ADD = 27 ops / 25 tensors）
映射为**全部在 O3 NPU 上执行**的 xnnl 图，无 CPU glue，且输出与原参考逐位一致。

---

> **⚠️ 2026-12-16 18:20 重大更新（最终结论以 §9 为准）**：17:52 `ops-probe2` 证实 graph int8 **Concat 不存在（FLOAT only）**、int8 **Activation 不存在（FLOAT/HALF only）**、**Transpose 任何合法输入 rc=3**（lib 缺 `Transpose*Vmem` kernel）；18:11 `kn-add` 证实 **无 int8 双目加法 kernel-node**（`DequantAdd` 输出恒 f16、`DequantQuant` 输出 int16 且 half-away 舍入），`matmul-add`（18:02）证实 **Matmul int8 in/w/out + HALF ew=ADD 逐位精确（M≤32768/launch）**。因此本文 §0–§8 中依赖 int8 Concat / int8 Transpose / int8/f16 add kernel-node 的方案（P3t、P2bt、P3、P1、P2b、F2、F3、P5 等）**作废**；**最终推荐改为 §9 的 `G1-scatter-convadd`（41 ops，仅用 conv + Quantize(HALF→UINT8) + ConvAdd + 已在真机验证的 `xnnlScatterNdCreateGraph(int8, reduction=NONE)`），四个尺寸（8x12/16x16/64x40/540x960）与极端输入压测逐位一致（ndiff=0）。** §1–§2 的复核/证明仍然有效；§3–§5 中"concat + 块对角 1×1 conv（ConvAdd）"与"relu cast+quantize"的代数部分被 §9 直接沿用。

## 0. 结论速览

**推荐方案 `P3t-addquant-transcat`：27 逻辑 op → 31 NPU op，8x12 / 16x16 / 64x40 / 540x960 全部逐位一致（ndiff=0）。**
（P3t = `P3-addquant-u8` 把两处 concat 从 `xnnlConcatCreateGraph(int8)` 换成 **5D int8 transpose 拼接**：lead 17:17 探针结论 "Concat 仅 Float"——见下方 17:17 更新；其余完全相同。）

| 逻辑算子 | 数量 | 重写为 NPU 原语（推荐方案 P3） | 额外 NPU ops | 依赖状态 |
|---|---|---|---|---|
| CONV | 15 | `xnnlConvCreateGraph` int8 in/w→int8 out（已验证逐位一致） | 0 | ✅ 已验证 |
| CONCAT | 2 | **5D int8 Transpose**：连续对缓冲 `[2,H',W',16]` perm `(1,2,0,3)` → `[H',W',2,16]` ≡ `[H',W',32]`（`Transpose1Byte`，int8；若 `xnnlConcatCreateGraph` int8 可用则 1:1 换回，未证实） | 0 | ⚠️ 5D rank/perm 待验证（1-byte transpose 存在） |
| ADD_SHIFT + D2S_ADD 的尾加 | 6+1=7 | AddQuant/DequantAdd **kernel-node**（`DequantQuant_f16_s8` 数据通路，scale=(2^ea,2^eb,2^eo)） | 0 | ⚠️ 语义/API 待验证 |
| RELU | 3 | 恒等 1×1 conv int8→**HALF** + `xnnlQuantizeCreateGraph` **HALF→UINT8**（scale=1, zp=0, clamp[0,255], 再按位视作 int8） | +3（每 relu 2 ops） | ⚠️ conv→HALF、quantize 待验证 |
| D2S | 1（含于 D2S_ADD） | `xnnlTransposeCreateGraph` int8 4D perm `(0,2,1,3)`（view [H',W',2,32]→[H',2,W',32]→[2H',2W',16]） | 0 | ⚠️ int8/perm 待验证 |
| 合计 | 27 | — | **31 NPU ops** | — |

**17:17 探针更新（来自 lead 的 `notes/xnnl-fullgraph-plan.md`，设备已修复 cache-clean 非确定性）**：
- graph op：**Concat 仅 Float**（无 int8）；**Activation unary 仅 Float/Half**（无 int8 relu）；int8 专用 add/relu/concat graph op 不存在；**Transpose int8 存在**（`Transpose1Byte`）；**conv int8→HALF out 可用**（int8→half 反量化；`xScaleMode=2` per-channel、`xBias` 在实数域：`real=acc·xs+xb`，再乘 cScale 量化）；conv 的 `act1Type/act2Type/ew` 对 int8 输出无影响。
- kernel 侧已有：`DequantAdd` / `DequantQuant_f16_s8` / `TransposeQuantAddKernel{Int8,Uint8}` / `Transpose1Byte` / `CRRUint8` / `DPPKernelHalf` 等；`kn-add`（AddQuant/DequantAdd kernel-node）仍在验证。
- lead 的候选映射（concat=5D transpose、D2S=5D transpose、add=concat+1×1 conv、relu=Quantize int8→uint8）与本文一致：**add=concat+1×1 conv 即本文 P2b/P2bt（ConvAdd，严格逐位）**；D2S 的 [H/2,W/2,2,2,16]→[H/2,2,W/2,2,16] 5D perm 与本文 4D perm `(0,2,1,3)` 字节等价（见 §2 L6）；relu 的 "Quantize int8→uint8" 注意内核清单 `Quant_In{float,half}` 输入只有 float/half，故本文 P3t 先用 **identity conv int8→HALF**（lead 已确认 HALF out 可用）再 `Quantize HALF→UINT8`。P3t 全部数值上逐位验证（§5），仅剩内核 rank/量化细节待设备探针。

**关键重写决策（每条都有数学证明与数值验证，见 §2–§6）：**

1. **CONCAT 不能被 split-conv "消掉"（至少不能逐位一致）。** 把 concat 后 1×1 conv 拆成两分支再 add 会引入**二次 RNE 舍入**，且 int8 分支输出会**提前饱和**（部分和溢出 int8），实测 l2_e 25.07% 不一致（max|Δ|=1）、l3_e 25.07% 不一致（max|Δ|=69，2148 个饱和点）；即使分支输出放 HALF 仍有 1.27%/1.75% max|Δ|=1；"bias 放一个分支"也只能消掉二级 RNE（24.67%/25.43% 仍错）。**结论：concat 保留为 1 个纯字节重排 op——推荐 5D int8 Transpose（`[2,H',W',16]` perm `(1,2,0,3)`），graph 的 int8 Concat 已因 "Concat 仅 Float" 按不可用处理（若探针打脸则 1:1 换回）。** 只有整网误差容限放宽到 ±1 才可考虑 split-conv（不推荐）。
2. **ADD_SHIFT 用 kernel-node 一步完成**：`out = clamp_i8(RNE((a·2^ea + b·2^eb)/2^eo))` 正好就是 `DequantQuant_f16_s8`（f16 数据通路；公式与证明见 §2 L4）的公式。**前提**：(a) 数据通路是 fp16/fp32 而不是饱和 int8（z3_hi 的 b 支路 `2·b` 可达 ±254，超出 int8）；(b) RNE ties-to-even（r / e0_lo / e0_hi 有 .5 tie）；(c) 饱和到 int8 [-128,127]。**备选（不依赖新原语、只依赖已验证 conv+concat）：ConvAdd = concat(a,b) + 块对角 1×1 conv**（权重 `[wa·I_C | wb·I_C]`，shift=eo−g，g=min(ea,eb,eo)，偏置 0），整数恒等，**严格逐位精确**（已数值验证 0 diff；代价是 38 ops 与 +1.792 GMAC）。若 kernel-node 不可用或被证伪，立刻切 ConvAdd。
3. **RELU 用 "恒等 conv cast + quantize 技巧"**：`relu_q(x) = max(x,0)`，对 int8 x，`x → HALF(x) → Quantize(scale=1, zp=0, out=UINT8, clamp [0,255])` 得到 uint8 值 `max(x,0) ∈ [0,127]`，按位 reinterpret 成 int8 就是精确的 relu。对任意 int8 输入**恒等**（HALF 表示 [-128,127] 整数无损；uint8 clamp 下界 0 实现 relu，上界 255 永不触发）。**不能**把 relu 折进产生它的 conv 的 HALF 输出（除非 conv 的 HALF epilogue 先做 RNE+clamp 到 int8；实测 raw-HALF 直接 relu→quantize 有 0.298%/0.310%/0.500% 不一致，max|Δ|=1）。备选路线：3-op `conv→HALF` + `xnnlActivationCreateGraph(RELU, HALF)` + `Quantize HALF→int8`（P1，34 ops）；或 matmul epilogue RELU（未验证，1 op 但需 identity matmul，省不掉 MAC）。
4. **D2S 一次 int8 4D transpose 完成**（严格恒等，见 §2.6）：DCR 布局 `out[2y+dy, 2x+dx, oc] = x[y, x, (2·dy+dx)·16 + oc]`；把 `x` 视作 4D `[H', W', 2, 32]`（c = dy·32 + (dx·16+oc)），转置 perm `(0,2,1,3)` → `[H', 2, W', 32]`，再按 row-major 视作 `[2H', 2W', 16]` 即得结果。**1 个 transpose op 同时完成空间上采样与通道重排**；最终 add 变成普通 ADD_SHIFT（scales 2,2,2）。
5. **3×3 conv 在 H'=270 的存储对齐**：lead 已验证 3×3 在 H=270 需补 2 行到 272。方案：conv 输入存储零填充到 4 的倍数（底/右），conv 跑在 padded 存储上，取有效区；多出的行/列只影响被丢弃的输出（卷积零填充不改变有效区）→ 逐位无损。模型统计需要对齐的 conv 数：540x960 为 10 个（level-2 全部 270 行输入），8x12 为 10 个，64x40/16x16 为 0；如果 runtime 的 conv wrapper 不能内部完成，需要显式 crop（`cropKernelInt8` 待验证）或 buffer 策略（§3.5）。
6. **"零权重恒等 conv" 作为 cast/搬运工具**：权重 int8 单位矩阵 `I_C`（1×1，shift=0，bias=0，输出 epilogue scale=1）用于 `int8→HALF`（relu 需要）；同样也用于 fallback 的 `int8→FLOAT` / `HALF→int8`。无论 conv 的 HALF epilogue 是 raw 还是先 clamp-RNE 到 int8，输出都是 `fp16(x)`（对整数 x 两者恒等），因此 identity cast 对 epilogue 细节**鲁棒**。
7. **没有使用任何 CPU 胶水**：全部计算与数据重排都映射到 xnnl 图/ kernel-node；如果 `concat(int8)`、`transpose(int8)`、`quantize(HALF→UINT8)`、conv→HALF 这几个原语被证伪，需要的最小自定义 kernel 见 §8（分别：字节 concat、字节 transpose、cast+relu 融合、cast）。在不写自定义 kernel 的前提下的系统级 fallback 是 `P2b-convadd-u8`（38 ops，只需 conv(int8) + concat；concat 若只剩 float 版还需 conv→FLOAT identity + float concat + quantize，F1=65 ops）或 `F3/F2`。

---

## 1. 复核：IR、参考语义与量化参数

### 1.1 IR 文件与字段核实（修正任务描述里的疑点）

`out/xnnlc/fsr412_lite.ir.json`：顶层键 `name, input_id, output_id, tensors(25 个空 {})， convs(15), ops(27)`。
**`ops` 里 CONV 的 `a` 字段是 `convs` 表的下标（0..14），不是 tensor id**——这就是它"与 convs 的 in_t 看起来不一致"的原因（任务书疑点已核实）。证据（`tools/mlvenv/bin/python` 打印 op 与 convs 表对照）：

- `op[1] = {kind:CONV, a:1, out:2}` → `convs[1] = {name:l1_e, in_t:1, out_t:2}`（`a=1` 对应 conv 序号 1，输入其实是 tensor 1）
- `op[3] = {kind:CONV, a:2, out:3}` → `convs[2] = {l1_f, in_t:2, out_t:3}`
- `op[23] = {CONV, a:13, out:21}` → `convs[13] = {l3_up_lo, in_t:19, out_t:21}`
- `op[24] = {CONV, a:14, out:22}` → `convs[14] = {l3_up_hi, in_t:20, out_t:22}`

其余 op 的 `a/b` 是 **tensor id**：RELU `a=out=tensor`（原地）；ADD_SHIFT `(a=左值, b=右值, p0=ea, p1=eb, p2=eo)`；CONCAT `(a, b, p0=各16通道)`；D2S_ADD `a=23 (up_sum), b=4 (r)`。**所有 shape/通道/量化参数以 `convs` 表和 `lite_ref.py` 为准**（IR 本身不含 tensor shape）。
对应生成器：`tools/npu/xnnlc.py`；导出脚本 `tools/npu/export_lite_weights.py`（把 [OC,IC,KH,KW] 转 [OC,KH,KW,IC] 即 OHWI 供 `xnnlConvDataReorder`）。

### 1.2 张量表（25 tensors；scale 是绝对校准 scale，tensor 浮点值 = q·s_t；e_t = log2 s_t）

`H'=H/2, W'=W/2`；540x960 时 H'=270, W'=480。scale 来自 `artifacts/mac/fsr412_layer/scripts/pack_fsr412_lite_weights.py:build_pack()`（QNN 图，offset=-128；本工程 int8 无零点 zp=0）。
所有 scale 都是 2 的幂（`s_t = 2^{e_t}`）；15 个 conv 的 shift 严格满足 `shift = e_out − e_in − log2 s_w`，与 `lite_ref.py` 中硬编码 shift 逐一核对一致（§1.4）。

| tid | tensor | shape | 绝对 scale s_t | e_t | 产生者 | 备注 |
|---|---|---|---|---|---|---|
| 0 | x0 | [H,W,16] | 1 | 0 | 输入（app 写入，`lite_in_*.bin`） | int8 |
| 1 | h1 | [H,W,16] | 1 | 0 | conv l1_c3 | |
| 2 | m1 | [H,W,32] | 1 | 0 | relu(l1_e) | relu 后 32ch |
| 3 | f1 | [H,W,16] | 2 | 1 | conv l1_f | |
| 4 | r | [H,W,16] | 2 | 1 | add(f1,1, x0,0, o=1) | 残差 |
| 5 | d0_lo | [H',W',16] | 1 | 0 | conv l1_d_lo (stride2) | |
| 6 | d0_hi | [H',W',16] | 1 | 0 | conv l1_d_hi (stride2) | |
| 7 | h2 | [H',W',16] | 1 | 0 | conv l2_c3 | |
| 8 | c2 | [H',W',32] | 1 | 0 | concat(h2,d0_hi) | 两路同 scale |
| 9 | m2 | [H',W',64] | 1 | 0 | relu(l2_e) | |
| 10 | f2_lo | [H',W',16] | 2 | 1 | conv l2_f_lo | |
| 11 | f2_hi | [H',W',16] | 2 | 1 | conv l2_f_hi | |
| 12 | e0_lo | [H',W',16] | 2 | 1 | add(f2_lo,1, d0_lo,0, o=1) | |
| 13 | e0_hi | [H',W',16] | 2 | 1 | add(f2_hi,1, d0_hi,0, o=1) | |
| 14 | h3 | [H',W',16] | 2 | 1 | conv l3_c3 | |
| 15 | c3 | [H',W',32] | 2 | 1 | concat(h3,e0_hi) | 两路同 scale |
| 16 | m3 | [H',W',64] | 1 | 0 | relu(l3_e) | |
| 17 | f3_lo | [H',W',16] | 2 | 1 | conv l3_f_lo | |
| 18 | f3_hi | [H',W',16] | 1 | 0 | conv l3_f_hi | |
| 19 | z3_lo | [H',W',16] | 2 | 1 | add(f3_lo,1, e0_lo,1, o=1) | |
| 20 | z3_hi | [H',W',16] | 1 | 0 | add(f3_hi,0, e0_hi,1, o=0) | 注意 ea=eo=0、eb=1 |
| 21 | up_lo | [H',W',64] | 2 | 1 | conv l3_up_lo | |
| 22 | up_hi | [H',W',64] | 2 | 1 | conv l3_up_hi | bias=0 |
| 23 | up_sum | [H',W',64] | 2 | 1 | add(up_lo,1, up_hi,1, o=1) | |
| （无 id） | up_d2s | [2H',2W',16] | 2 | 1 | D2S(up_sum) 隐式在 op26 内 | 非 IR tensor |
| 24 | out | [H,W,16] | 2 | 1 | add(up_d2s,1, r,1, o=1) | 输出（app 读，scale 2.0） |

540x960 单 tensor 字节数：full-res（H=540）C=16 → 8.29 MB；C=32 → 16.6 MB；half-res（H'=270）C=16 → 2.07 MB，C=32 → 4.15 MB，C=64 → 8.29 MB。

### 1.3 依赖图（27 ops，按拓扑序）

```
 0 CONV  l1_c3:   0(x0)   -> 1(h1)     k3 s1 p1 shift7
 1 CONV  l1_e:    1(h1)   -> 2(m1)     1x1 16->32 shift9
 2 RELU  m1:      2 -> 2  (in-place)
 3 CONV  l1_f:    2(m1)   -> 3(f1)     1x1 32->16 shift6
 4 ADD   r:       a=3(f1,ea=1) + b=0(x0,eb=0) -> 4(r), eo=1      [IR op4: a=3,b=0,out=4,p=(1,0,1)]
 5 CONV  l1_d_lo: 4(r)    -> 5(d0_lo)  2x2 s2 16->16 shift6
 6 CONV  l1_d_hi: 4(r)    -> 6(d0_hi)  2x2 s2 16->16 shift7
 7 CONV  l2_c3:   5(d0_lo)-> 7(h2)     3x3 s1 p1 shift8
 8 CONCAT c2:     7(h2,16) ++ 6(d0_hi,16) -> 8(c2,32)
 9 CONV  l2_e:    8(c2)   -> 9(m2)     1x1 32->64 shift8
10 RELU  m2:      9 -> 9
11 CONV  l2_f_lo: 9(m2)   -> 10(f2_lo) 1x1 64->16 shift6
12 CONV  l2_f_hi: 9(m2)   -> 11(f2_hi) 1x1 64->16 shift7
13 ADD   e0_lo:   a=10(f2_lo,1) + b=5(d0_lo,0) -> 12, eo=1
14 ADD   e0_hi:   a=11(f2_hi,1) + b=6(d0_hi,0) -> 13, eo=1
15 CONV  l3_c3:   12(e0_lo)-> 14(h3)   3x3 s1 p1 shift8
16 CONCAT c3:     14(h3,16) ++ 13(e0_hi,16) -> 15(c3,32)
17 CONV  l3_e:    15(c3)  -> 16(m3)    1x1 32->64 shift7
18 RELU  m3:      16 -> 16
19 CONV  l3_f_lo: 16(m3)  -> 17(f3_lo) 1x1 64->16 shift6
20 CONV  l3_f_hi: 16(m3)  -> 18(f3_hi) 1x1 64->16 shift6
21 ADD   z3_lo:   a=17(f3_lo,1) + b=12(e0_lo,1) -> 19, eo=1
22 ADD   z3_hi:   a=18(f3_hi,0) + b=13(e0_hi,1) -> 20, eo=0
23 CONV  l3_up_lo: 19(z3_lo) -> 21(up_lo) 1x1 16->64 shift8
24 CONV  l3_up_hi: 20(z3_hi) -> 22(up_hi) 1x1 16->64 shift8
25 ADD   up_sum:  a=21(up_lo,1) + b=22(up_hi,1) -> 23, eo=1
26 D2S_ADD:       a=23(up_sum) --D2S--> up_d2s, + b=4(r) -> 24(out), scales (1,1,1)
```

**纯线性/可合并分析**：15 个 conv + 6 个 add + 1 个 D2S+add 都是（分段）线性整数运算；但**非线性**来自 3 个 RELU（3 个断开点）与每个 conv/add 末端的 int8 clamp（饱和）。理论上 relu 前的 conv 不能跨过 relu 合并；relu 后 1x1 conv 也不能跨过 saturating 舍入合并（饱和/舍入破坏线性）。每个 add 的两个分支都来自不同 conv 输出（均已 saturating 量化），所以 add 前的两个 conv **不能**与其合并而不改变语义（除非做输入通道扩展的重参数化，见 §2.9 反例：会改变双重舍入）。因此可合并空间只剩：
- add(up_lo,up_hi) 的两个分支都源于 z3_lo/z3_hi 再各过 1 个 1x1 conv（线性！中间无 relu/clamp），**但** z3 已经 saturating 量化过，两个 conv 权重可拼成 [128,32]... 实际上 `up_sum = conv(z3_lo, wu[:, :16]) + conv(z3_hi, wu[:, 16:])` 是**和**（同输出位置，scale 相同：都是 shift8, 输出 scale 2）→ **可以先对 z3_lo 和 z3_hi 做 concat（32ch），再做单个 1x1 conv [OC=64, IC=32]**，然后整体 shift 由 8 保留！等等：up_lo = RNE((acc_lo + b)/2^8)，up_hi = RNE(acc_hi/2^8)，up_sum = RNE(up_lo + up_hi) （ea=eb=eo=1 → 就是 RNE(up_lo+up_hi)，整数加法**无舍入**！因为 up_lo, up_hi 是整数 → RNE(整数)=整数）。所以 up_sum = clamp( (RNE((acc_lo+b)/2^8) + RNE(acc_hi/2^8)) )。如果合并成单 conv `RNE((acc_lo+acc_hi+b)/2^8)`，会有**二次舍入差异**（两个 RNE 相加 vs 一次 RNE）。所以**不能**合并而不改变逐位结果！数字上 up_lo/up_hi 各自 clamp 到 int8 且 up_sum clamp 到 int8，都是饱和点。结论：up_sum 的合并**不逐位精确**，保留为 2 conv + 1 add（本方案如此）。唯一真正无操作的合并候选是 `z3_hi = f3_hi + 2*e0_hi` 的 add（ea=0 → a 无缩放，eb=1, eo=0 → 就是 `f3_hi + 2*e0_hi`，整数且无舍入）——但 b 支路 `2*e0_hi` 可达 ±256 需饱和语义；保留为 1 个 add-kernel（或 ConvAdd）最简单。所以设计上**不做跨 op 合并**（除 relu 的 cast 与 D2S/尾加的重写）。
- 3 个 RELU 是真正的非线性断点（在 m1、m2、m3 后）；6 个 add + D2S 是线性但受饱和整数舍入约束。

### 1.4 15 个 CONV 精确参数表

权重文件：`out/fsr412_lite_weights.npz`（键 `l1_c3`, `l1_e`, `l1_f`, `l1_d`, `l2_c3`, `l2_e`, `l2_f`, `l3_c3`, `l3_e`, `l3_f`, `l3_up`，每个 `(W_int8 [OC,IC,KH,KW], b_int32 [OC])`；由 `tools/npu/export_lite_weights.py` 从 `artifacts/mac/fsr412_layer/.../weights.bin` 提取）。内核权重布局：**kernel 要求输入/输出/权重 tensor `layout=NHWC(2)`、权重 dims `{OC,KH,KW,IC}`**（`notes/xnnl-conv-abi.md`），即由 [OC,IC,KH,KW] `transpose(0,2,3,1)`，然后权重/偏置/SDP 需经 `xnnlConvDataReorder` 重排成不透明字节上传（`GetDataReorderSize`：1x1 16→16=512B；3x3 16→16=3072B；1x1 16→32?；k2s2 16→16=1024B 等）。下表 `w_exp` 是权重绝对 scale 的指数（`s_w = 2^{w_exp}`），`b_len` 为 int32 偏置长度（全部落在 epilogue per-channel bias；conv 不支持 act/ew 融合）。

| # | name | in→out（540x960 的 shape） | k,s,p | s_in→s_out | s_w | shift | b_len | 备注 |
|---|---|---|---|---|---|---|---|---|
| 0 | l1_c3 | [540,960,16]→[540,960,16] | 3,1,1 | 1→1 | 2^-7 | 7 | 16 | 3x3 p1 |
| 1 | l1_e | [540,960,16]→[540,960,32] | 1,1,0 | 1→1 | 2^-9 | 9 | 32 | |
| 2 | l1_f | [540,960,32]→[540,960,16] | 1,1,0 | 1→2 | 2^-5 | 6 | 16 | |
| 3 | l1_d_lo | [540,960,16]→[270,480,16] | 2,2,0 | 2→1 | 2^-7 | 6 | 16 | stride2 k2 |
| 4 | l1_d_hi | [540,960,16]→[270,480,16] | 2,2,0 | 2→1 | 2^-8 | 7 | 16 | bias=原 b[16:] |
| 5 | l2_c3 | [270,480,16]→[270,480,16] | 3,1,1 | 1→1 | 2^-8 | 8 | 16 | 3x3 p1 |
| 6 | l2_e | [270,480,32]→[270,480,64] | 1,1,0 | 1→1 | 2^-8 | 8 | 64 | |
| 7 | l2_f_lo | [270,480,64]→[270,480,16] | 1,1,0 | 1→2 | 2^-5 | 6 | 16 | w[:16] |
| 8 | l2_f_hi | [270,480,64]→[270,480,16] | 1,1,0 | 1→2 | 2^-6 | 7 | 16 | w[16:] |
| 9 | l3_c3 | [270,480,16]→[270,480,16] | 3,1,1 | 2→2 | 2^-8 | 8 | 16 | 3x3 p1 |
| 10 | l3_e | [270,480,32]→[270,480,64] | 1,1,0 | 2→1 | 2^-8 | 7 | 64 | |
| 11 | l3_f_lo | [270,480,64]→[270,480,16] | 1,1,0 | 1→2 | 2^-5 | 6 | 16 | w[:16] |
| 12 | l3_f_hi | [270,480,64]→[270,480,16] | 1,1,0 | 1→1 | 2^-6 | 6 | 16 | w[16:]; 注意 s_out=1 |
| 13 | l3_up_lo | [270,480,16]→[270,480,64] | 1,1,0 | 2→2 | 2^-8 | 8 | 64 | wu[:, :16], bias=bu |
| 14 | l3_up_hi | [270,480,16]→[270,480,64] | 1,1,0 | 1→2 | 2^-7 | 8 | 0 | wu[:, 16:], bias=0（全零） |

**NPU 映射**：每个 conv 直接是 `xnnlConvCreateGraph` 节点（int8 in、int8 out、per-channel SDP：`xs[oc]=2^-shift`，`xb[oc]=b[oc]·2^-shift`，`cs=1`），结果 `clamp_i8(RNE((acc+b)/2^shift))`，与 `lite_ref.conv2d_q` 逐位一致（已验证：单 conv & 整图都 bit-exact；模型内同时用 fp32 SDP 模拟 `(acc·2^-shift + b·2^-shift)` 交叉检查，mismatch=0；`max|acc+b|` 实测 97,016 ≪ 2^24，见 §5/§6）。偏置由 SDP per-channel xBias（192B，OC=16 时），scale 是 2 的幂所以 `b·2^-shift` 在 fp32 里精确。

> 备注：`xnnl_conv_abi.md` 记录 k2s2 stride2 的 maxdiff 0.015625（早期 float/量化试验的差），后来 runtime 的 int8 路径已验证逐位一致；生产用 int8 in/out。权重布局 fact：原始 [OC,IC,KH,KW] → [OC,KH,KW,IC] → `xnnlConvDataReorder` 不透明设备字节。

### 1.5 7 个 ADD_SHIFT（含 D2S_ADD 的尾加）语义与参数

`lite_ref.add_q(a,ea,b,eb,eo) = clamp_i8(RNE((a·2^ea + b·2^eb) / 2^eo))`，ea/eb/eo 为 scale 指数（不是移位；`2^ea`）。由 `s_a·2^{-ea} = s_b·2^{-eb} = s_out·2^{-eo}` 校验（数值见 §1.2）。把 7 个 add 全部写成输出单位：
`a' = a·2^{ea-eo}, b' = b·2^{eb-eo} → out = clamp_i8(RNE(a' + b'))`。

| IR op | name | a（tid, ea） | b（tid, eb） | eo | 输出单位形式 out=clamp(RNE(·)) | 值域（分析） |
|---|---|---|---|---|---|---|
| 4 | r | f1 (3), 1 | x0 (0), 0 | 1 | RNE(a + b/2) | a∈[-128,127] 整数，b/2∈[-64,64] 半整数 → 有 .5 tie |
| 13 | e0_lo | f2_lo (10), 1 | d0_lo (5), 0 | 1 | RNE(a + b/2) | 同上，有 tie |
| 14 | e0_hi | f2_hi (11), 1 | d0_hi (6), 0 | 1 | RNE(a + b/2) | 同上，有 tie |
| 21 | z3_lo | f3_lo (17), 1 | e0_lo (12), 1 | 1 | RNE(a + b) = a+b（整数） | 整数和 ∈[-256,254] → 需 clamp 到 [-128,127] |
| 22 | z3_hi | f3_hi (18), 0 | e0_hi (13), 1 | 0 | RNE(a + 2b) | `2b` ∈[-256,256] **超出 int8**（b 支路必须用宽数据类型）；和 ∈[-384,381] → clamp |
| 25 | up_sum | up_lo (21), 1 | up_hi (22), 1 | 1 | RNE(a+b) 整数 | 和 ∈[-256,254] → clamp |
| 26 | out（D2S 尾加） | up_d2s, 1 | r (4), 1 | 1 | RNE(a+b) 整数 | 和 ∈[-256,254] → clamp |

（`op26` 在 `lite_ref` 里是 `r = add_q(f1,1,x0,0,1)` 之后 `out = add_q(up_d2s,1,r,1,1)`：最后一步只是整数加法 + clamp。）

### 1.6 D2S（DCR depth_to_space2）布局

`lite_ref.depth_to_space2(x)`：x 为 [H',W',64]，
```
x5 = x.reshape(H', W', 2, 2, 16)   # [H',W',dy,dx,oc]，c = (dy*2+dx)*16 + oc
out[2y+dy, 2x+dx, oc] = x5[y, x, dy, dx, oc]
```
即输出 [2H',2W',16]；DCR 语义为 c = ((dy*2+dx)·16 + oc)：16 个输出通道的 4 个 2×2 子像素在输入通道上交错（每组 16 通道）。与 `lite_ref.py:94-104` 一致（注释写 "(dy*2+dx)*16 + oc (C=64 -> 16)"）。

---

## 2. 代数引理（重写正确性证明）

记号：`RNE(·)` 为 round-half-to-even（numpy `rint` 及 NPU SDP/量化 RNE），`clamp_i8` 饱和到 [-128,127]，`f16(·)` 为 IEEE half 表示。

**L1（conv SDP 语义与 fp32 模拟等价）.** 对 int8 输入，`xnnlConvCreateGraph` 的逐位输出为
`out = clamp_i8(RNE(acc·2^-shift + b·2^-shift))`，其中 `acc = Σ_{k} x_k·w_k` 为精确整数（卷积核 int8；runtime 累加器足够宽）。
**证明要点**：xnnl SDP 在 float32 计算 `(acc·xs + xb)·cs`，`xs=2^-shift`，`xb=b·2^-shift`，`cs=1`。由于 `xs` 是 2 的幂，`acc·xs` 在 fp32 中只是指数移位，**精确**（当 |acc| < 2^24 时——实测 max |acc+b| = 97,016 在 64x40、97,016 级别，540x960 为 72,700；远小于 2^24=16,777,216）。相加 `acc·xs + b·xs`：两数同为 2^-shift 的整数倍，若 |acc+b| ≤ 2^24 则 fp32 和也精确。故 fp32 SDP 值 = 精确有理数 `(acc+b)/2^shift`，`RNE` 在 fp32→int8 的量化步中完成，与整数 `rne_div_pow2(acc+b, shift)` 逐位一致。**模型交叉验证**：15 个 conv 全数据 fp32 模拟 vs 整数 RNE 的 mismatch = 0（四个分辨率，§6）。若某层 |acc+b| 超过 2^24，需改大 shift 或拆核；当前数据远未达到（估计上界 OC·IC·127·127 ≈ 64·64·16129 ≈ 6.6e7 < 2^24 也成立？ 64*64*127*127 = 66,064,384 < 16,777,216? 不，6.6e7 > 1.68e7——理论最坏上界超过 2^24 但实测 9.7e4；生产 data-dependent，若担心可用 f32 尾数下界分析：任意实际输入最大约 1e5；风险低，且整数 RNE 模型是 kernel 的语义定义）。
**结论**：只要 kernel 的 SDP 按浮点 epilogue 执行且累加器精确，int8 conv 输出与 `lite_ref.conv2d_q` 逐位相同（真机已验证）；模型中 15 conv 全部直接采用该语义。

**L2（RNE 的平移/缩放/饱和相容性）.** 对整数 n、整数 k、b∈Z：
(a) `RNE(n + x) = n + RNE(x)`（n 为偶数平移时成立；若 n 为奇整数，`RNE(n + 0.5) = n` 但 `n + RNE(0.5)=n` ✓；对任意半整数 x，整数平移保持半奇偶性——RNE 对整数平移：`RNE(x+n) = RNE(x)+n` 对所有整数 n 成立，因为 round-to-even 只依赖小数部分奇偶且整数部分平移不改变小数部分）。
(b) `RNE(2^m·x)/2^m` 关系：对 m≥0，`RNE(2^{−m}·n)` 与 `RNE(n)/2^m` 不同（前者对 n 做一次舍入到 2^m 的倍数），所以**不**能随意加/去舍入。反之若 n 已是 2^m 的倍数，`RNE(n/2^m) = n/2^m` 精确。
(c) clamp 与整数平移相容：`clamp_i8(clamp_i8(x)+n)` 不恒等于 `clamp_i8(x+n)`；但本图 7 个 add 的 clamp 都只作用于最后结果，我们不拆。
**使用**：L2(b) 用于 §2.5（ConvAdd 的整数缩放精确）；L2(a) 用于 §2.1 relu 路径。

**L3（fp16 精确整数域与半整数域）.** fp16 尾数 10+1=11 bit，区间 [2^e, 2^{e+1}) 的 ulp = 2^{e-10}。故 (a) 整数 |v| ≤ 2048 精确（[1024,2048) ulp=1）；(b) 半整数 |v| < 1024 精确（[512,1024) ulp=0.5；[1024,2048) 的 ulp=1 只能表示整数）；(c) （更粗）0.25 倍数 |v| < 512 精确。**本图需要的界**：add 的 fp16 中间量是整数且 |v| ≤ 512（最坏 up_sum 2(a+b) ∈[-512,508]；r/z3_hi 等的缩放后和 ∈[-384,381]）或半整数且 |v| ≤ 256（输出单位 a+b/2 ∈[-192,190.5]）→ 全部在精确域内。**结论**：本图所有 add 的输出单位操作数 `a'∈[-128,127]`（int8）和 `b'∈[-128,127]`（r/e0 的 b/2 ∈[-64,64] 半整数）都在 fp16 精确域内；和 `a'+b' ∈ [-384,383]` 半整数，半整数在 ±512 内精确 ✓。因此 **DequantQuant_f16 数据通路对任意 int8 输入都精确**，唯一决定输出的步骤是最后对精确半整数做 RNE。
（Proof: fp16 的 11 位有效二进制在指数 ≤ 8（|v|<512）时分辨到 2^{-1}，在指数 ≤ 10 时分辨到 1；给定二进制表示的半整数 v，|v|<512 时其最低可能位 2^-1 在 11 位内 → 精确。）

**L4（ADD_SHIFT 的 kernel-node 逐位精确条件，以及 int8 数据通路的危险）.** 
- 若 `DequantQuant_f16_s8` 做 `out = clamp_i8(RNE(f16(a·2^ea) + f16(b·2^eb)) · 2^-eo)`（先 dequant 到 f16、相加、乘 2^-eo、再 RNE→int8）：由 L3，7 个 add 的 ea,eb ∈{0,1}，故 `a·2^ea`, `b·2^eb` ∈ [-256,254] 整数 → f16 精确；相加后 ∈ [-512,508] 整数 → f16 精确；`×2^-eo`（eo∈{0,1}）是 2 的幂缩放，结果仍为精确的半整数/整数（且落在 f16 精确域）；最后 RNE→int8 + clamp → 精确等于 `clamp_i8(RNE((a·2^ea+b·2^eb)/2^eo))` = `add_q` ✓。（若 kernel 改为先归一到输出单位再相加，和 ∈[-192,190.5]/[-384,381] 同样在 f16 精确域，结论不变。）
- 若 kernel 是 **int8 内部数据通路**（先把 a·2^ea / b·2^eb 量化成 int8 再相加）：z3_hi 的 b' = 2·e0_hi ∈ [-256,256] **溢出 int8**（真值域）→ 对部分输入会饱和出错；r/e0_lo/e0_hi 的 b/2 半整数被整数化会丢 0.5 造成 RNE 偏差（比如 2.5 应 round 到 2；若先 RNE(b/2) 再相加，则得 a + RNE(b/2) 的双重舍入，数字上与 gold 不同——尽管在 eo 端还会再 RNE）。所以必须确认 kernel 数据通路是 f16/f32（dequant_add.mida 中确有 `DequantQuant_f16_s8` / `_f32_s8` 内核），且 RNE ties-to-even、clamp 到 int8。
- **fpx 数据通路的清点**：我们的模型中 `npu_addquant(a, ea, b, eb, eo, acc_dtype='f16')` 按该公式模拟；对所有数据包括对抗（all-127/all-128）与 7 个 add × 所有分辨率都对拍（addchk=7, addmis=0，且真值 `add_q` 逐位相等——见 §5 的 per-add 检查）。`acc_dtype='f32'` 亦精确（f32 自动满足）。
- **风险**：若 kernel 语义不同（例如带 ReLU 融合、不同 clamp、int8 datapath、或需要额外 eps/zp），则切 §2.5 ConvAdd 或 §3.2 的 4-op half 方案（后者由 L3 证明同样逐位精确，只依赖 cast+half add+quant）。

**L5（ConvAdd：concat + 块对角 1×1 conv = 任意整数缩放 add）.** 
命题：对任意 int8 a,b 与 ea,eb,eo∈Z，令 g=min(ea,eb,eo)，`wa=2^{ea-g}`, `wb=2^{eb-g}`, `shift=eo-g`。构造 `S = concat(a,b)`（通道维，[H,W,2C]），权重 `W ∈ Z^{C×2C×1×1}` 满足 `W[o,0,0,i] = wa·[i=o]`（i<C），`W[o,0,0,C+i] = wb·[i=o]`，bias=0。则 `out = clamp_i8(RNE((Σ_i W·S)/2^shift)) = clamp_i8(RNE((a·2^{ea-g} + b·2^{eb-g})/2^{eo-g})) = clamp_i8(RNE((a·2^ea + b·2^eb)/2^eo))`。
证明：卷积精确整数 `acc = wa·a + wb·b = a·2^{ea-g} + b·2^{eb-g}`；对分子分母同乘 `2^g` 得 `(a·2^ea + b·2^eb)/2^eo`；RNE 是有理数舍入函数，值相同则结果相同；clamp 相同 ✓。**无二次舍入**（单次 RNE，整数系数），对任意 int8 输入包括饱和点**逐位精确**；与 L2(b) 无关，只用到整数缩放 = 分子同为 2^g 倍。
要求：`wa,wb ≤ 127`（本图最大 2 ✓）；`2C` 是 16 的倍数（C=16/64 → 32/128 ✓）；`shift = eo-g ∈ {0,1}` ✓；输入 concat 是 int8 字节拷贝。模型对 7 个 add 全部验证（P2b/P2/P4 等，ndiff=0；`max|acc|` 等通过）。
- **重量/代价**：每个 ConvAdd 是 [C,2C,1,1] 的 1×1 conv：MAC 数 2C²HW；对 7 个 add 在 540x960 合计 1.792 GMAC（+46% 于 baseline conv 3.915 GMAC），且每个 add 需要 1 次 concat 和 1 次 conv（+2 NPU ops）。仅当 add-kernel 不可用时启用。
- 若用 **HALF 路线**（DemoAdd/AddQuant kernel-node：cast a→f16、cast b→f16、f16 add、quantize→int8）：由 L3 对任意 int8 精确；4 ops/add（7×4=28 ops 增量）但不需要 concat+conv；在 `DequantQuant_f16_s8` 可用时是 1 op；本方案不需要。

**L6（D2S = 一次 4D transpose）.** 
把张量 `x`（[H',W',64]，行序 c=(dy·2+dx)·16+oc）重塑为 `X4[h,w,s,c2]`，其中 s=dy∈{0,1}，c2 = dx·16+oc ∈ [0,32)（即 c = s·32 + c2 ✓）。对任意 (h,w,s,c2)：
`X4[h,w,s,c2] = x[h,w,s·32+c2] = x5[h,w, dy=s, dx=c2//16, oc=c2%16]`。
转置 perm (0,2,1,3) 得 `Y[h,s,w,c2] = X4[h,w,s,c2] = x5[h,w,s,c2//16,c2%16]`。
按行序重塑 `Y` 为 [2H', 2W', 16]：行号 `i = 2h+s`（dy=s ✓），列号 `j = 2w + (c2//16)`（dx = c2//16 ✓）？注意 reshape [H',2,W',32] → [2H',2W',16] 时，行优先展平：`[h][s][w][c2]`，令 r=2h+s，q=2w+dx，oc→ 输出位置 `(r,q,oc)` 对应 `Y[h,s,w,dx*16+oc]` ✓ 正是 `out[2h+dy,2w+dx,oc]`。**恒等**。所需 transpose 次数=1，copy 次数=1（即该 transpose 本身）；perm (0,2,1,3) 是轴 1↔2 交换（合法的任意 4D perm）。输入视为 [H',W',2,32]，输出视为 [H',2,W',32]（连续内存即 [2H',2W',16]）。**前提**：NPU transpose 支持 INT8 1-byte、4D 任意 perm、以及 H'=W'=任意（非 4 倍数，如 270×480）→ 待验证；若只支持 half/float，则加 cast（F2，33 ops）或自定义 bytes-transpose kernel。
（注：`xnnlTransposeCreateGraph` 的参数签名反汇编初读为 `(ctx, sub, w2, inDesc, inPtr, outDesc, outPtr, const int* perm)`；perm 的长度/rank 由 descriptor 决定。见 §8。）

**L7（RELU 的 NPU 恒等实现；以及为什么不能由 raw HALF conv 融合）.** 
(a) 对 int8 x：`f16(x)` 精确（|x|≤128<2048，L3(a)）；`Quantize(HALF→UINT8, scale=1, zp=0, clamp[0,255])` 的输出 `u = clip(RNE(f16(x)), 0, 255)`。因 f16(x) 为整数，RNE 不动；x<0 → 0；x∈[0,127] → u=x；`u ≤ 127 ≤ 255` 上界不触发。按位把 uint8 当 int8（0..127 的位模式相同）→ `u = max(x,0) = relu_q(x)` ✓（对任意 int8 x 逐位恒等）。
(b) 若用 `xnnlActivationCreateGraph(RELU=4, HALF)`：对 f16(x) 做 max(·,0)，仍是整数 0..127 的 f16；再 `Quantize(HALF→INT8, scale=1, zp=0)` → 逐位等于 relu_q ✓（模型 P1 验证，额外 3 ops）。
(c) **为什么不能只用产生 relu 的 conv 的 HALF 输出（省掉 identity cast）**：若 conv 的 HALF 输出是 SDP **未先**对 int8 取整/截断的 raw fp16 `f16(acc·2^-shift + b·2^-shift)`，它在 ±0.5 舍入边界附近与整数 RNE 不等价：epilogue 实值的 fp16 网格（[64,128): 0.0625；[128,256): 0.125）会把"略高于 .5 的值"舍到恰好 .5（随后 RNE 取偶）或反之 → ±1。实测 64x40 上 l1_e/l2_e/l3_e raw-HALF→relu→quantize 与 gold 不一致率 0.298% / 0.310% / 0.500%，max|Δ|=1（pre-quant 范围 ±190 / -172..140 / -297..221）。此外若 kernel 把 **整数累加器** 在缩放前就转 fp16，|acc+b| 实测 max 97,016（l1_e，64x40 有 66,985 个元素 >2048）会大幅丢精度（探针需确认缩放/转换顺序）。若 conv HALF 输出语义是"先 clamp_i8(RNE(...)) 再转 f16"，则与 int8 输出一致（诊断 "if conv HALF-out rounds+clamps to int8 first: mismatch 0"；f16 精确容纳 int8）→ 此时可把 relu 融进产生 conv 的 HALF 输出，省 3 个 identity conv（31→28 ops，−1.593 GMAC）。**这是待验证项**：探针对比 `conv_i8_out` 与 `conv_HALF_out` 在 |值|>127 的饱和点、.5 tie 点与 |acc+b|>2048 点上的行为；不满足就用 identity conv cast（本方案 P3 的假设）。
(d) 同理 identity cast 的鲁棒性：对 int8 输入做恒等 1×1 conv（w=I, bias=0, shift=0, epilogue xs=1,xb=0,cs=1）int8→HALF 输出，无论 epilogue 先 clamp-RNE-int8 还是 raw，输出都是 f16(x)（L2：整数 x 上的 clamp/RNE 恒等）✓。

**L8（split-conv 不能逐位等价 —— 为什么不消除 CONCAT）.** 
把 `m2 = relu(conv(c2,W))`（c2=[h2,d0_hi]）拆成 `P = conv(h2, W_a)`、`Q = conv(d0_hi, W_b)`、`m2 = relu(add_q(P, ?, Q, ?, ?))`：
- 原始：`m2 = clamp(relu(clamp_i8(RNE((A_a + A_b + b)/2^shift))))`（单次 RNE + 单次饱和）。
- 拆分：`P = clamp_i8(RNE((A_a + b)/2^shift))`，`Q = clamp_i8(RNE(A_b/2^shift))`，再 `add_q(P,ea,Q,eb,eo)` 一次 RNE/clamp（尺度上 P 需截到 16ch? 输出 64ch 的贡献通道按输出分块：W_a 的 64 个输出都用 h2 的 16ch，Q 同；两组 64ch 同 scale；其实还要对两路 64ch 分别做 concat→? 拆分后 P,Q 都是 [H,W,64]，add 后 relu）。误差源：(i) 每一支路独立 RNE 后相加 → 双重舍入（±1）；(ii) 每支路独立 clamp_i8，若部分和超过 127 或低于 -128，**提前饱和**再相加，造成大误差（例如 A_a/2^s=200→127，A_b/2^s=-100→-100，原值 100→100；拆分得 27 ≠ 100，误差 73）。实测 l3_e：25.07% 元素不一致，max|Δ|=69，2148 个 (1/40960*?) 饱和点——量级巨大。把偏置只放一个支路只消掉常量偏置重复（仍 24.67%/25.43% 错）；把两支路中间结果放 fp16 不饱和可消 (ii) 但仍有 (i) 双重 RNE（1.27%/1.75% 错，max 1）。**结论**：除非任务允许 ±1 LSB 的近似（不符"逐位一致"验收），CONCAT 必须保留。因此不存在"消除 CONCAT"的精确方案；性能上 split-conv 反而增 +1 add（或+2 conv? 两分支 conv MAC 总和相同：因为每个 1×1 conv 的 IC 分半，总 MAC 不变）且多 1 个 add op 与误差，**无收益**。

**L9（把加数吸收进 conv bias/通道扩展不逐位精确 —— 反例）.** 
若把 `r = RNE(f1 + x0/2)` 重参数化为在 l1_f 的输入里 concat x0（权重 1/2 不可为整数 → 用 shift+1 和权重 1 吸收）并调 shift，使 `r = RNE((A + 32·x0)/64)`：原链路是 `f1 = RNE(A/64)`，`r = RNE(f1 + x0/2)`（两次 RNE）。反例：`A/64 = 0.5`（即 A=32），x0=1 → f1=RNE(0.5)=0，r=RNE(0+0.5)=0；合并式 `RNE((32+32)/64)=RNE(1)=1` ≠ 0。故吸收会改变输出（双重舍入差异），不能做。

---

## 3. 逐类 glue 的重写方案

### 3.1 CONCAT（2 处：c2、c3）

**17:17 探针结论**：graph `xnnlConcatCreateGraph` 仅 Float（`concat.mida` 只有 `concatFloat_normal`+TMA）→ **原 "F-A int8 直通" 判为不可用**；改推荐下面的 **F-0：5D int8 transpose 拼接**（Transpose1Byte 已存在，1 op，字节精确，零算术）。

**推荐（F-0，P3t/P2bt 用的路线）**：两个输入张量在连续缓冲里按 `[2, H', W', 16]` 排布（h2/d0_hi 或 h3/e0_hi 两个 producer conv 的 out tensor 分别写到该缓冲的 0 / H'·W'·16 偏移——两个 `[H',W',16]` 连续块，各 producer 的 out stride 不变，只需 buffer 基址偏移），然后一次 `xnnlTransposeCreateGraph`（int8，1-byte，5D perm `[1,2,0,3]`）：`[2,H',W',16] → [H',W',2,16]`，row-major 展平即 `[H',W',32]`（c = i·16 + oc，i=0→h2/h3，i=1→d0_hi/e0_hi）。逐字节恒等：`out[y,x,i·16+oc] = buf[i,y,x,oc]`。两个输入同 scale、无量化算术。数据量 2×[H',W',16] 读 + [H',W',32] 写；540x960 为 2×4.15MB→8.29MB。若 5D transpose 不被支持，退到 4D 两段或在缓冲层用 2 个 4D transpose + 直写（每输入 `[H',W',16]→[H',W',1,16]` 不需 perm，实际只需 stride-0 视图，零拷贝）；最差用 kernel-node/自定义。注意 5D rank 上限与 perm 参数个数（w6?）待设备验证。**若 `xnnlConcatCreateGraph` 后续被发现支持 int8，则 1:1 换回（op 数不变）。**
**Fallback 矩阵（按优先级）**：
- **F-A（17:17 探针：graph Concat 仅 Float → 已按不可用处理）**：`xnnlConcatCreateGraph` 直接收 int8 tensor descriptor 并正确拼接（若后续打脸可 1:1 换回 F-0）。
- **F-B（float 路线，F1 计划）**：`h2`、`d0_hi` 各先用恒等 1×1 conv int8→FLOAT（或 HALF→ `concatFloat_normal` 需要 float！）→ `concatFloat` → 量化回 int8（`Quant_InFloat_ScaleFloat_OutInt8/EwQuant`；scale=1，zp=0）→ relu 可以合在量化后。代价：每 concat 需要 2 个 cast conv + 1 float concat + 1 quantize = +4 ops（2 处 +8），且 float 数据量翻倍/4 倍；F1 整图 65 ops（若 conv→FLOAT 与 quantize FLOAT→int8 可用）。若 conv 只支持 HALF 输出（不支持 FLOAT），用 HALF 版 concat（若 `concat.mida` 有 half 变体则用 half；清单里 `concat` 有 6 个内核，名称可能含 half；待 probe）。
- **F-C（HALF 路线，F3 计划）**：int8→HALF identity conv ×2 + `concat(HALF)`（kernel 名待查）+ `Quantize(HALF→INT8, scale=1)` → 后续 relu/conv 需要再 cast 回 int8（每 concat +6 ops：4 cast + concat + quant）。37 ops。
- **F-D（不需要 concat 原语：预分配输出 buffer + 两次 crop/拷贝写入）**：若 `cropKernelInt8` 支持 dst 偏移/stride（或能构造 1x1x16 的 "slice 写入"）或存在 TMA 写入路径，可以把 h2 写入 c2[..., 0:16]、d0_hi 写入 c2[..., 16:32]（stride 写 C 轴交错？注意 NHWC 内存中 channel 在最低维连续，两个 16ch 块**不是**连续块：c2[y,x,0:16] 与 c2[y,x,16:32] 交错，每像素 32B，不能按大块 memcpy——除非 NHWC→NCHW 交换布局或使用带外 stride 的 TMA 2D copy（外层 stride 32B、内层 16B），TMA 有可能支持）。**不推荐**（依赖未验证的 stride 写原语）。
- **F-E（自定义 kernel，最后手段）**：`concat_i8` 一个纯字节拷贝 kernel（读两个 in buffer、按 (H,W,C) 拼到 out；zero arithmetic）——最小、最容易写正确（用 xnnl kernel compiler；可行性见 `notes/xnnl-kernel-compiler-feasibility.md`）。若允许写一个自定义 kernel，这比 F-B/F-C 的 8/6 op 开销划算（1 op/处）。
- **F-F（split-conv，不采用）**：见 L8，非逐位；若产品可接受 ±1 LSB 再考虑，且需 +1 add/处、无 MAC 节省。

### 3.2 ADD_SHIFT（6 个）与 D2S_ADD 尾加（1 个）

**推荐**：单个 kernel-node（AddQuant/DequantAdd；推荐 `DequantQuant_f16_s8` 内核，f32 亦可）：
`out = clamp_i8(RNE((a·2^ea + b·2^eb)/2^eo))`，逐 add 参数见 §1.5。硬件公式要求：两输入同一 shape [H,W,C]（均为 [H,W,16] 或 [H,W,64]；C∈{16,64} 为 16 的倍数 ✓），per-tensor 三个 scale（可直接给出 ea,eb,eo 或等价 xs_a/xs_b/xs_out；注意 kernel 的 scale 参数约定可能是 dequant scale = 2^ea 与输出 quant scale = 2^-eo，或单一 scale 数组——待 probe 确认它到底接受什么）；fp16/fp32 数据通路；RNE；饱和 int8（z3_hi 的 b' 可达 ±256，非饱和 int8 会错）。
**为什么 1 op 是下界**：如果不使用该 kernel-node，卷积/量化路径里没有"两个 int8 张量相加"的原语（conv 只能做加权和 unbounded 输入通道、concat 对输入通道扩展后 1×1 conv 可行但那是 §2.5 的 2-op ConvAdd）；matmul+residual 也需要额外 cast 与乘法。所以推荐 1-op add-kernel。

**备选 A（不依赖 add kernel-node；推荐 fallback）：ConvAdd（2 ops/add）**
`c = concat(a,b)`（int8，[H,W,2C]）→ `out = conv1x1(c, W_add, shift=eo-g, bias=0)`，`W_add = [2^{ea-g}·I_C | 2^{eb-g}·I_C]` in OHWI（[C,2C,1,1]）。由 L5 严格逐位。7 个 add 的系数：

| add | ea,eb,eo | g | wa | wb | shift | 输入 concat ch | MAC 540x960 |
|---|---|---|---|---|---|---|---|
| r | 1,0,1 | 0 | 2 | 1 | 1 | 32 | 265.4 M |
| e0_lo | 1,0,1 | 0 | 2 | 1 | 1 | 32 | 66.4 M |
| e0_hi | 1,0,1 | 0 | 2 | 1 | 1 | 32 | 66.4 M |
| z3_lo | 1,1,1 | 1 | 1 | 1 | 0 | 32 | 66.4 M |
| z3_hi | 0,1,0 | 0 | 1 | 2 | 0 | 32 | 66.4 M |
| up_sum | 1,1,1 | 1 | 1 | 1 | 0 | 128 | 1,061.7 M |
| out | 1,1,1 | 1 | 1 | 1 | 0 | 32 | 265.4 M |

（wa=2 的权重 2 在 int8 ✓，wb=2 ✓。权重也可以用"每输出 2 个非零 + 其余 0"实现，因为 xnnl 权重必须 16 通道对齐：2C=32 或 128 全部按 16 对齐 ✓；用 OHWI 转置 + xnnlConvDataReorder 生成不透明设备权重。bias=0 的 conv：kernel 允许 bias 全 0 / 或省略 bias（l3_up_hi 已验证 bias=0 可用）。）
**备选 B（不依赖 concat 也不依赖 add kernel-node：HALF 4-op/add）**：cast a→HALF（identity conv）、cast b→HALF、`xnnlAdd(HALF)`（DemoAddKernel/HALF add），`Quantize(HALF→INT8)`；每 add 4 ops，7 个 +21 ops（P4=52）；由 L3 精确（所有操作数 f16 精确域）。`DequantAdd` kernel-node（`DequantAdd_SC_*`）可能把 cast+add 融合成 1 op（7 个 DequantAdd 内核名）；若 `DequantQuant_f16_s8` 不可用但 `DequantAdd` 可用，可 `DequantAdd(f16)` + `Quant_InHalf_ScaleHalf_OutInt8`（2 ops/add）→ 总 38 ops 且无额外 conv MAC，作为备选 C。
**备选 D（fp32 路线 P5）**：与 f16 相同但 f32（`DequantQuant_f32_s8` 或 cast→F32 + add F32 + quantize float→int8）；31 ops（若 1-op kernel-node）或更多。f32 带宽 ×2 于 f16 但同样 bit-exact。

**数值风险**：若 add kernel 的 scale 参数是 f16 表示，`2^ea` 等是 2 的幂（精确）；大不了 2^1=2 ✓。输出量化时 `RNE(x·2^-eo)`：是 2 的幂乘，精确；RNE 对半整数（.5）在 f16 精确域内 → ties-to-even 是否被硬件采用需 probe（如 r: a=3,b=? 构造和=2.5 → 期望 2；3.5→4 等）。如 kernel 用 RNE（xnnl 量化文档的 round mode 需确认）则逐位；若用 round-away 等则在 tie 点差 1（约 1e-3 数量级），必须验证。

### 3.3 RELU（3 处：m1、m2、m3）

**推荐（P3，2 ops/relu）**：
1. `conv_ident_cast`: xnnlConvCreateGraph，1×1，权重 `I_C`（[OC=C, KH=1, KW=1, IC=C]，C=32/64），bias=0，shift=0，输入 int8 [H,W,C]，输出 descriptor dtype=**HALF**（int8 in / int8 w / HALF out），epilogue xs=1,xb=0,cs=1（模型：`f16(x)`）。
2. `quantize`: xnnlQuantizeCreateGraph，输入 HALF，`scale=1.0`（HALF），`zp=0`（UINT32/UINT8 0），输出 dtype=**UINT8**，饱和 clamp [0,255]，RNE。输出内存视作 int8（值域 [0,127]，位模式一致）。
由 L7(a) 对任意 int8 输入逐位恒等。ops 数 +3（相对基线 28? 基线 15+2+7+1=25 → 31 = 25 + 6）。
**备选（P1，3 ops/relu）**：在上面第 1 步后加 `xnnlActivationCreateGraph(unaryType=RELU(4), HALF)`，再 `Quantize(HALF→INT8, scale=1, zp=0)`（输出 dtype=INT8，饱和 clamp[-128,127]，正值域不变）。由 L7(b) 精确；34 ops。适合 quantize(HALF→UINT8) 不可用或 uint8 位序/零点语义有坑时。
**备选（matmul epilogue）**：int8 恒等 matmul + epilogue act=RELU（`xnnlSetEpilogueDescriptor` 的封装/反汇编见 `xnnl-kernel-compiler-feasibility` 等；matmul 仅 1 op/relu，省一个 quantize，但需 matmul int8 输入、权重布局与 epilogue 支持 int8 输出做 RELU——未验证）。若可用可把 31→28? 不，是每 relu 1 op（identity matmul 的 C×C MAC 与 identity conv 相同）。如果 matmul 支持 epilogue 且直接输出 int8（在 epilogue 中 clamp 到 int8），就是 1 op 替代 2 op，总 ops 31→28；但同样需要验证 epilogue RELU 语义在 int8 输出上的处理顺序（quantize 后 relu）。列为可选优化，不纳入主方案。
**不可行**：conv 不支持 act 融合（`notes/xnnl-conv-abi.md`）；把 relu 融进产生 conv 的 HALF 输出不可行，除非验证该 HALF 输出已做 int8 clamp-RNE（见 L7(c)，若验证为"是"则 3 个 relu 可各省 1 个 identity conv：31→28 ops 且 −1.593 GMAC，值得 probe）。

### 3.4 D2S（1 处，含于 op26）

**推荐**：`xnnlTransposeCreateGraph`，dtype INT8（1-byte），输入 shape 视作 4D `[H', W', 2, 32]`（= [270,480,2,32] 在 540x960；8x12 为 [4,6,2,32]），perm = `[0, 2, 1, 3]`，输出 4D `[H', 2, W', 32]`，连续行优先等价于 `[2H', 2W', 16]`。由 L6 精确。只要 1 次 transpose（不额外 copy；若 API 需显式 buffer，则由 runtime 分配 8.29 MB）。
**备选（F2，33 ops）**：int8→HALF identity conv → `Transpose(HALF, perm)` → `Quantize(HALF→INT8, scale=1)`（+2 ops）。若 `Transpose1Byte` 不支持任意 perm（如仅 2D）或不支持 4D 非方/非 4 倍数维度，而 half transpose 支持，则走此路；由 L3/L6 精确。再不行自定义字节 transpose kernel（单 kernel，纯搬运）。

### 3.5 CONV 的存储对齐（3×3 在 H'=270 需要 272；小尺寸）

lead 已验证：3×3 conv 在 H=270 需要把存储补 2 行到 272（`conv_reorder_size` 在 Hp=H+dh, Wp=W+dw, dh,dw∈[0,16] 中找可行尺寸；`xnnl_conv_abi` 记录 H,W 任意但 runtime reorder 实际有约束）。我们的方案（模型 `npu_conv_graph` 精确模拟）：
- 对每个 conv，输入存储若 (H,W) 不是 4 的倍数，就把输入零填充到 `(Hp,Wp) = (ceil4(H), ceil4(W))`（底/右补 0），conv 以 [Hp,Wp] 输入运行（pad 参数不变），输出 OH'×OW'，再取有效区 `[0:OH, 0:OW]`（OH/OW 按原公式）。零填充不改变有效区输出（卷积的 out-of-range 视为 0）→ 逐位无损。
- 若 runtime 的 conv wrapper 自己处理存储 padding（它 probe 了 Hp/Wp），则零填充只是 buffer 层面的预处理（无 NPU op）；若不能，则需显式把张量 zero-pad 到 [Hp,Wp]（无 int8 pad kernel！可用：预分配清零 buffer + crop/写入有效区（若 crop 支持 dst offset），或 1×1 conv 从零填充输入算...输入本身要用）；以及 conv 输出裁回有效区（`cropKernelInt8`，内核名存在，需 probe 4D crop/offset；或者让下一级 conv 直接接受 padded 输入 buffer，跳过 crop，只要 padded 区的额外输出行被下一次 conv 的零填充语义忽略——但 padded 区的值是 conv 对零行算出的 bias 输出，**非零**，若被下一层 conv 当有效输入会污染边界 → 必须保证 padding 行送入下一层时为 0，因此需要清零/crop 策略）。
- **模型统计**：需要存储对齐的 conv 数（输入 H 或 W 非 4 倍数）：8x12 → 10 个（level-2 的 4×6 输入）；16x16 → 0；64x40 → 0（level-2 为 32×20 ✓）；540x960 → 10 个（level-2 270×480，H=270）。若显式 crop：每层约 1 次（conv 输出 272→270），上限 ~2×pads（crop 输入或输出侧）。这些 crop 是纯搬运 op，不影响 MAC 数；是否计入 op 数取决于 runtime（"31 NPU ops" 不含 crop/pad 对齐操作；若把 pad/crop 视为图内 op，对齐成本见 §7）。
- 对齐规则还需确认：conv/output/quantize/concat/transpose 各自对 H,W,C 的对齐要求（4 倍数？8？C 16 倍数已满足：C∈{16,32,64,128}）。若 transpose/quantize/concat 不要求 4 倍数（很可能，1-byte），则只需 conv 对齐。

### 3.6 恒等 conv 做搬运/扩展（zero/identity weights）

- **cast**：1×1 identity conv 用于所有 int8↔HALF/FLOAT 转换（本方案 3 处 relu cast；fallback F1/F3 用更多）。权重 `I_C` 为 int8，非零对角；C 需为 16 的倍数（C=32/64 ✓）；输出 dtype 由 descriptor 决定（HALF/FLOAT）；shift=0、bias=0、epilogue scale=1。也可用来"扩展到 16 通道的倍数"或置换通道（任意置换矩阵 int8）——本任务不需要。
- **搬运/布局**：1×1 conv 不能改变空间 H,W（stride=1,pad=0）；stride=2 的 k2 conv 可下采样（网络已用）。跨空间重排由 transpose 完成。零权重 conv 可当"清零 + bias 生成常量"使用（没有用到）。

### 3.7 方案空间一览（模型全部实现并对拍）

| 方案 | 说明 | ops | 依赖的原语（未验证项 ⚠） | MAC@540x960 | 状态 |
|---|---|---|---|---|---|
| **P3t-addquant-transcat** ⭐ | **推荐**：同 P3，唯 concat 改成 5D int8 transpose（`[2,H',W',16]` perm `(1,2,0,3)`）；add-kernel f16 + relu(ident cast→HALF + quant u8) + D2S int8 transpose | **31** | 5D-transpose(int8)⚠, add-kernel⚠, conv→HALF(已验证✓), quant(HALF→u8)⚠, transpose(int8)(1-byte 存在)⚠ | 5.507 G | **bit-exact** 4 尺寸（含 540x960）+ stress |
| **P2bt-convadd-transcat** | 同 P3t，但 7 个 add 用 ConvAdd（concat 5D-transpose + 块对角 1×1 conv），不依赖 add-kernel | **38** | 5D-transpose(int8)⚠, conv→HALF✓, quant(HALF→u8)⚠, transpose(int8)⚠ | 7.299 G | **bit-exact** 4 尺寸 + stress |
| P3-addquant-u8 | 同 P3t，但 concat 用 `xnnlConcatCreateGraph(int8)`（若该 op 支持 int8 则与 P3t 等价） | 31 | concat(int8)⚠, add-kernel⚠, conv→HALF✓, quant(HALF→u8)⚠, transpose(int8)⚠ | 5.507 G | bit-exact 4 尺寸 |
| P1-addquant-act | relu 用 Activation RELU(HALF) + quantize HALF→INT8 | 34 | 同上 + act(HALF)⚠ | 5.507 G | bit-exact |
| P2-convadd-act | add 用 ConvAdd（+7 concat +7 conv），relu 用 act | 41 | 仅需已验 conv + concat(int8)⚠ + act⚠ | 7.299 G | bit-exact |
| **P2b-convadd-u8** | add 用 ConvAdd，relu 用 ident cast + quantize u8 | 38 | conv(已验) + concat(int8)⚠ + quant(HALF→u8)⚠ | 7.299 G | bit-exact |
| P4-halfdemo-u8 | add 用 cast→HALF + DemoAdd(HALF) + quantize（每 add 4 op） | 52 | conv→HALF⚠ + add(HALF)⚠ + quantize⚠ | 11.35 G（+14 个 cast conv = +7.43 G） | bit-exact |
| P5-addf32-u8 | AddQuant 用 f32 数据通路 | 31 | add-kernel(f32)⚠ 等 | 5.507 G | bit-exact |
| F1-fconcat-convadd | concat 走 FLOAT 路线；add 用 ConvAdd；relu 同 P3 | 65 | conv→FLOAT⚠ + concat(FLOAT)（kernel 已见） + quant(FLOAT→i8)⚠ | ≈9.6 G（7.299 + 18 个 float cast conv ≈2.26 G） | bit-exact |
| F2-halfd2s | D2S 走 HALF transpose + quantize | 33 | 同 P3 + transpose(HALF)⚠ | ≈6.04 G（+1 个 cast） | bit-exact |
| F3-halfconcat | concat 走 HALF 路线 | 37 | conv→HALF⚠ + concat(HALF)? + quant(HALF→i8)⚠ | ≈5.64 G（+4 个 cast） | bit-exact |

（F1/F2/F3 的 op 数按 emit table 的结构统计；模型中全部 bit-exact，仅用于证明"即使某原语不可用也有路可走"。）

---

## 4. 完整映射表（推荐方案 P3t-addquant-transcat；8x12 形状示例，括号为 540x960 对应形状）

NPU ops 拓扑序（31 个）。"参数"列：k/s/p、shift、权重、输出 dtype。"依赖"标注哪些原语尚待设备验证（⚠ 待验证，✅ 已验证）。
（下表 #10/#19 写的是 `xnnlConcatCreateGraph`；P3t 改为 **5D int8 Transpose**：`[2,4,6,16]` perm `(1,2,0,3)` → `[4,6,2,16]`≡`[4,6,32]`（540x960：`[2,270,480,16]`→`[270,480,32]`），其余不变。）

| # | 逻辑 op | NPU kernel / op | 输入 shape → 输出 shape（8x12；大图同心） | 参数 | 依赖 |
|---|---|---|---|---|---|
| 1 | CONV l1_c3 (op0) | `xnnlConvCreateGraph` | [8,12,16]→[8,12,16]（[540,960,16]） | k3x3 s1 p1 shift=7；bias=W0.b (int32,16)；w=OHWI(reorder)；int8→int8 | ✅ |
| 2 | CONV l1_e (op1) | 同上 | [8,12,16]→[8,12,32] | k1 s1 p0 shift=9 bias=W1.b w transpose | ✅ |
| 3 | RELU m1 (op2) 第1步 | 恒等 conv `xnnlConvCreateGraph` | [8,12,32]→[8,12,32] | 1x1 w=I_32 int8 shift=0 bias=0；**out dtype=HALF**；xs=1,xb=0,cs=1 | ⚠ conv int8→HALF |
| 4 | RELU m1 第2步 | `xnnlQuantizeCreateGraph` | [8,12,32] HALF→[8,12,32] UINT8 | scale=1.0 (HALF), zp=0, RNE, clamp[0,255]；结果按位当 int8 | ⚠ quant HALF→UINT8 |
| 5 | CONV l1_f (op3) | `xnnlConvCreateGraph` | [8,12,32]→[8,12,16] | k1 s1 p0 shift=6 bias=W2.b | ✅ |
| 6 | ADD r (op4) | AddQuant/DequantAdd kernel-node（`DequantQuant_f16_s8`） | [8,12,16]+[8,12,16]→[8,12,16] | scales (ea=1, eb=0, eo=1) → (2.0,1.0,2.0)；f16 datapath, RNE, clamp i8 | ⚠ add kernel-node |
| 7 | CONV l1_d_lo (op5) | `xnnlConvCreateGraph` | [8,12,16]→[4,6,16]（[540,960,16]→[270,480,16]） | k2 s2 p0 shift=6 bias=W3.b[:16]；输入 level-1 H,W 为 4 倍数（8×12、540×960），不需 pad | ✅ |
| 8 | CONV l1_d_hi (op6) | 同上 | [8,12,16]→[4,6,16] | k2 s2 p0 shift=7 bias=W3.b[16:]；同上 | ✅ |
| 9 | CONV l2_c3 (op7) | 同上 | [4,6,16]→[4,6,16]（[270,480,16]→[270,480,16]） | k3 s1 p1 shift=8 bias=W4.b；输入 level-2 H,W 非 4 倍数（6、270）→对齐（注1） | ✅（+对齐⚠） |
| 10 | CONCAT c2 (op8) | P3t: `xnnlTransposeCreateGraph`（5D int8）；P3: `xnnlConcatCreateGraph` | [2,4,6,16]→perm (1,2,0,3)→[4,6,2,16]≡[4,6,32] | int8 1-byte；两 producer 写对缓冲两半；无算术 | ⚠ 5D transpose int8（1-byte 存在；rank 待验证） |
| 11 | CONV l2_e (op9) | `xnnlConvCreateGraph` | [4,6,32]→[4,6,64]（[270,480,32]→[270,480,64]） | k1 s1 p0 shift=8 bias=W5.b；level-2 对齐（注1） | ✅（+对齐⚠） |
| 12 | RELU m2 (op10) 第1步 | 恒等 conv | [4,6,64]→[4,6,64] | 1x1 w=I_64 shift=0 bias=0 out HALF | ⚠ conv→HALF |
| 13 | RELU m2 第2步 | Quantize | HALF→[4,6,64] UINT8 | scale=1, zp=0, RNE, clamp[0,255] | ⚠ |
| 14 | CONV l2_f_lo (op11) | `xnnlConvCreateGraph` | [4,6,64]→[4,6,16] | k1 s1 p0 shift=6 bias=W6.b[:16]；level-2 对齐（注1） | ✅（+对齐⚠） |
| 15 | CONV l2_f_hi (op12) | 同上 | [4,6,64]→[4,6,16] | k1 s1 p0 shift=7 bias=W6.b[16:]；同上 | ✅（+对齐⚠） |
| 16 | ADD e0_lo (op13) | AddQuant kernel-node | [4,6,16]+[4,6,16]→[4,6,16] | (2.0,1.0,2.0) | ⚠ |
| 17 | ADD e0_hi (op14) | AddQuant kernel-node | [4,6,16]+[4,6,16]→[4,6,16] | (2.0,1.0,2.0) | ⚠ |
| 18 | CONV l3_c3 (op15) | `xnnlConvCreateGraph` | [4,6,16]→[4,6,16] | k3 s1 p1 shift=8 bias=W7.b；level-2 对齐（注1） | ✅（+对齐⚠） |
| 19 | CONCAT c3 (op16) | P3t: 5D int8 Transpose；P3: Concat | [2,4,6,16]→[4,6,32] | 同 #10 | ⚠ 同上 |
| 20 | CONV l3_e (op17) | `xnnlConvCreateGraph` | [4,6,32]→[4,6,64] | k1 s1 p0 shift=7 bias=W8.b；level-2 对齐（注1） | ✅（+对齐⚠） |
| 21 | RELU m3 (op18) 第1步 | 恒等 conv | [4,6,64]→[4,6,64] | 1x1 w=I_64 shift=0 bias=0 out HALF | ⚠ conv→HALF |
| 22 | RELU m3 第2步 | Quantize | HALF→[4,6,64] UINT8 | scale=1, zp=0, RNE, clamp[0,255] | ⚠ |
| 23 | CONV l3_f_lo (op19) | `xnnlConvCreateGraph` | [4,6,64]→[4,6,16] | k1 s1 p0 shift=6 bias=W9.b[:16]；level-2 对齐（注1） | ✅（+对齐⚠） |
| 24 | CONV l3_f_hi (op20) | 同上 | [4,6,64]→[4,6,16] | k1 s1 p0 shift=6 bias=W9.b[16:]；同上 | ✅（+对齐⚠） |
| 25 | ADD z3_lo (op21) | AddQuant kernel-node | [4,6,16]+[4,6,16]→[4,6,16] | (ea,eb,eo)=(1,1,1) → (2.0,2.0,2.0) | ⚠ |
| 26 | ADD z3_hi (op22) | AddQuant kernel-node | [4,6,16]+[4,6,16]→[4,6,16] | (ea,eb,eo)=(0,1,0) → (1.0,2.0,1.0)；**b 支路 f16（±256）** | ⚠ |
| 27 | CONV l3_up_lo (op23) | `xnnlConvCreateGraph` | [4,6,16]→[4,6,64] | k1 s1 p0 shift=8 bias=W10.b；w=W10.w[:, :16]；level-2 对齐（注1） | ✅（+对齐⚠） |
| 28 | CONV l3_up_hi (op24) | 同上 | [4,6,16]→[4,6,64] | k1 s1 p0 shift=8 **bias=0**；w=W10.w[:, 16:]；同上 | ✅（+对齐⚠） |
| 29 | ADD up_sum (op25) | AddQuant kernel-node | [4,6,64]+[4,6,64]→[4,6,64] | (1,1,1) → (2.0,2.0,2.0) | ⚠ |
| 30 | D2S (op26 内) | `xnnlTransposeCreateGraph` | [4,6,64] view [4,6,2,32] → [4,2,6,32] ≡ [8,12,16]（540x960: [270,480,64]→[540,960,16]） | dtype INT8 (1-byte)，4D perm=[0,2,1,3] | ⚠ transpose int8 |
| 31 | ADD out (op26 尾加) | AddQuant kernel-node | [8,12,16]+[8,12,16]→[8,12,16] | (1,1,1) → (2.0,2.0,2.0) | ⚠ |

注1：对齐用到的存储 zero-pad 到 4 的倍数只在 conv 输入 H,W 非 4 倍数时发生（模型 `npu_conv_graph`）：8x12 有 10 个 conv 触发；540x960 有 10 个（level-2 270 行）；64x40 与 16x16 为 0。若 runtime 层自动处理则不需要额外 NPU op；否则需 crop/pad 策略（§3.5，⚠ crop int8 待验证）。
注2：所有 conv 权重以 `[OC,IC,KH,KW]` int8 起始，`transpose(0,2,3,1)` → `[OC,KH,KW,IC]`，再 `xnnlConvDataReorder` 重排（不透明设备布局）+ SDP 上传；epilogue per-channel：`xs[oc]=2^-shift`，`xb[oc]=bias[oc]·2^-shift`，`cs=1`。恒等 conv 的权重 `I_C` 以同法重排（1x1 int8 权重重排后 512B/1024B）。
注3：量化参数在 descriptor 里的具体字段（`xnnlSetTensorDescriptorQuantParam` 等）与 per-channel scale 数组顺序（OC=16/64）沿用已验证的 int8 conv runtime。

### 4.1 ConvAdd 备选映射（P2b/P2bt，38 ops）新增/替换关系

P2b = P3，但把表中 6 个 AddQuant（#6,16,17,25,26,29,31 —— 共 7 个 add，含 #31 尾加）替换为 `concat(a,b)` + `conv1x1(W_add, shift)` 对（共 +7 concat +7 conv = +14 ops，去 7 add-kernel → 31 − 7 + 14 = 38 ops）。**P2bt = P2b 且所有 concat（2 处原 concat + 7 处 add concat）走 §3.1 的 5D int8 transpose 路线；因此 P2bt 只依赖 conv(int8→int8/int8→HALF)、quantize(HALF→u8)、5D int8 transpose。** 对应插入：
- r：`concat(f1,x0)[H,W,32]` → conv W=[2I|I] shift 1；e0_lo/e0_hi：`concat(f2_lo,d0_lo)`/`concat(f2_hi,d0_hi)` → W=[2I|I] shift 1；z3_lo：`concat(f3_lo,e0_lo)` → W=[I|I] shift 0；z3_hi：`concat(f3_hi,e0_hi)` → W=[I|2I] shift 0；up_sum：`concat(up_lo,up_hi)[H,W,128]` → W=[I|I] shift 0；out：`concat(up_d2s,r)` → W=[I|I] shift 0。
- 权重均 1×1、OC=C、IC=2C（32/128）、bias=0。其余 op（conv/relu/transpose）与 P3 相同。

---

## 5. 数值验证（CPU 模拟，不依赖设备）

**基线**：以当前 `tools/npu/lite_ref.py` 的 `run_lite(load_weights())` 现算结果为唯一 golden；
- 输入来自 `tools/npu/out/lite_in_{8x12,16x16,64x40,540x960}.bin`（8x12/16x16 为文件原样；64x40 与 `make_input(64,40,0,48)` 相同；540x960 与 `make_input(540,960,0,24)` 相同）。64x40/540x960 模型中直接 `make_input(seed=0, amp=48/24)` 构造，与打开文件逐字节一致。
- **`lite_ref_*.bin` 是否过期**：本机复核（2026-12-16 17:09）：四个尺寸现算 `run_lite` 的 md5 **同时等于** `tools/npu/out/lite_ref_*.bin` 与 `lite_out_*.bin` 文件内容（`refbin_eq=True outbin_eq=True`）。之前 16:45 也得到相同结论。所以当前 `lite_ref_*.bin` **不是**过期 golden，与现参考逐位一致；本文档仍以现算 `run_lite` 为准（不依赖磁盘 golden）。

**逐位对拍结果（`tools/mlvenv/bin/python tools/npu/fullgraph_model.py [--large]`）**：

| 尺寸 | 输入 md5 | golden（run_lite）md5 | P3 md5 | ndiff | 备注 |
|---|---|---|---|---|---|
| 8x12 | 6e648e0f757e9d7d4db310bd8467e295 | e81e7c8f6192b756ede2b28e39fb42a4 | 同 | **0** | 31 ops；addchk 7/7；fp32mis 0；max\|acc+b\| 78,833；pads 10 |
| 16x16 | 18af46d2880eee599d22c85d2de5e0fd | a4f89a922ff727571a4e28caec97159e | 同 | **0** | pads 0；max\|acc\| 80,261 |
| 64x40 | 0a4278d6bea5aaa247a500e16e56804d | 32b258bdacd0fffb7066278b47fd3af3 | 同 | **0** | pads 0；max\|acc\| 97,016 |
| 540x960 | 679befa260bee78f80f994f76cddf27c | 98eb12b1c07c7a5e3be17553a3882127 | 同 | **0** | pads 10；max\|acc\| 72,700；run_lite 2.3s，模型 P3 4.8s |

- 所有方案在 4 个尺寸都 ndiff=0：`P3t-addquant-transcat` 与 `P2bt-convadd-transcat` 在 8x12/16x16/64x40/540x960 全部 bit-exact（540x960 分别 4.34s / 4.22s，md5 均 `98eb12b1c07c7a5e3be17553a3882127`）；P3t/P2bt 压测（seed 1/2 amp=127、seed 3 amp=64、全 +127、全 −128）ndiff=0。原 P3/P2b/P1 等亦全部 bit-exact。
- **压力测试**（`--stress`，64x40）：seed 1/2 amp=127（满幅）、seed 3 amp=64、全 +127、全 −128 → P3 与 P2b 均 ndiff=0（覆盖饱和边界与 tie）。
- **诊断**（`--diag` / 默认打印）：
  - conv SDP fp32 模拟（`acc·2^-s + b·2^-s`） vs 整数 RNE：mismatch=0（全部 15 conv × 4 尺寸）。
  - `add_q` 对 7 个 add 的实时检查：4 尺寸 addchk=7、addmis=0。
  - 半域精确性：add 的输出单位操作数 |a'|≤128、|b'|≤128（z3_hi 的 b' 到 ±256），和 ≤384 → 全在 f16 精确域（§L3）。
  - raw HALF-conv 融合 relu：mismatch 0.298%（l1_e）/0.310%（l2_e）/0.500%（l3_e），max|Δ|=1；若 conv HALF 输出先做 int8 RNE+clamp 则 mismatch 0（不可区分时保持 identity conv cast）。
  - split-conv（消 concat）：l2_e int8 拆分 25.07% 错（max 1，10 饱和点），偏置单支路 24.67%，fp16 部分和 1.27%；l3_e int8 拆分 25.07% 错（max 69，2148 饱和点），偏置单支路 25.43%，fp16 1.75%（max 1）。
  - "融合进 conv 重参数化"（L9 反例）：数学反例已给，不逐位。
- **可复现命令**：
```
tools/mlvenv/bin/python tools/npu/fullgraph_model.py                # 8x12,16x16,64x40 + 所有方案 + 诊断
tools/mlvenv/bin/python tools/npu/fullgraph_model.py --large        # + 540x960
tools/mlvenv/bin/python tools/npu/fullgraph_model.py --plans P3t-addquant-transcat,P2bt-convadd-transcat,P1-addquant-act
tools/mlvenv/bin/python tools/npu/fullgraph_model.py --stress --no-diag
tools/mlvenv/bin/python tools/npu/fullgraph_model.py --emit-table --plan P3t-addquant-transcat   # 本表 §4
```

---

## 6. 性能 / 内存评估

**MAC（540x960）**（`--cost`）：
- 原始 15 conv 基线：3,914,956,800 MAC = **3.915 GMAC**（l1_c3 1.194G；l1_d/l2_f/l3_f 等 1x1 各 132.7M–265.4M；l2_c3/l3_c3 各 298.6M）。
- P3/P1 的 3 个 relu 恒等 cast conv：+1,592,524,800 MAC = **1.593 GMAC（+40.7%）** → 合计 **5.507 GMAC**。
  - 可省途径：若 conv HALF-out 语义验证为"先 clamp-RNE int8 再转 f16"，可把 relu 融进产生它的 conv 的 HALF 输出（P3 变体 28 ops，−1.593 GMAC）；或自定义 `cast+relu` / `quantize+relu` 小 kernel（数据搬运，无 MAC）。否则 identity conv 是唯一不写 kernel 的 cast 途径。
- P2b/P2（ConvAdd）额外：+1,791,590,400 MAC = **1.792 GMAC（+45.8%）** → 合计 **7.299 GMAC（+86.4%）**；且 7 个 add 变 14 个 op（+7 concat+7 conv）。
- P4（half demo）：7 个 add 各 2 个 identity cast（共 14 个，每个 530.8M MAC：C=32 的 [540,960] 或 C=64 的 [270,480] 都是 32·32·HW = 530.84M? 注意 C=64 的 cast 是 64×64×129600 = 530.84M，C=32 是 32×32×518400 = 530.84M，巧合同值）→ +7.43 GMAC → 合计 **11.35 GMAC（+190%）**；仅作 fallback。
- 对照：split-conv 不省 MAC（IC 分半求和 = 原 MAC）且多 add op，还破坏逐位一致 → 无性能理由。

**op 数 / 启动开销**：P3=31 NPU ops vs 原 27 逻辑 ops；多出的 6 = 3 relu × 2。若 add-kernel 不可用：P2b=38；若 concat 只能 float：F1=65（+ 更多的 cast conv MAC，因为每 concat 2 个 full-res/level-2 cast）。kernel 越小启动开销占比越大；每层 1x1 conv 已是单 kernel，31→38 的增量应可接受。

**内存**：最坏同时活跃：full-res x0/h1/f1/r/out 各 8.29MB（C=16），m1 16.6MB（C=32），半分辨率 C=64 的 up_lo/up_hi/up_sum/m2/m3 各 8.29MB；总张量池（25 tensors）在 540x960 约 ~150MB（粗略：full-res C16×6=49.7MB + full-res C32×1=16.6MB + half-res C16×7=14.5MB + half-res C32×2=8.3MB + half-res C64×6=49.8MB ≈ 139MB）→ 可复用 buffer 后更小；HALF cast 临时 buffer 每 relu 8.29/16.6MB（可复用 1 块）；transpose 输出 8.29MB（可与 out 复用/直接写 out? out 还要与 r 做 add，所以 up_d2s 需单独 8.29MB）。D2S 的 transpose 是 8.29MB 读+写。整体不构成压力（O3 内存充足）。

---

## 7. 待验证原语清单（给 lead / 并行 probe）

按对方案的阻塞程度排序。每个给最小验证用例和"若不成立"的 fallback。

| # | 假设 | 用于 | 最小探针 | 若失败 fallback |
|---|---|---|---|---|
| 1 | **（17:17 探针）graph Concat 仅 Float → int8 直通不可用**；已改走 #2 的 5D int8 transpose 拼接（[2,H',W',16] perm (1,2,0,3) → [H',W',32]）。若 Concat 实际支持 int8 则 1:1 换回 P3 | P3t/P2bt 的 c2/c3 与 7 处 ConvAdd concat | 5D int8 transpose 验证见 #2；man 验证两 producer 写同一缓冲两半（out buffer 基址偏移 H'·W'·16）与 conv out stride 兼容 | F1/F3/F-0 仍不行则自定义 `concat_i8` 字节拷贝 kernel |
| 2 | `xnnlTransposeCreateGraph` 支持 INT8（1-byte）、**rank 4 与 rank 5**、perm `[0,2,1,3]`（D2S 4D；等价 5D `[0,2,1,3,4]` on `[H',W',2,2,16]`）与 `[1,2,0,3]`（5D concat on `[2,H',W',16]`）、任意 H'/W'（270×480）、输出连续 | D2S（#30）+ 2 处 concat（#10/#19）；P3t 全部 | 小张量 [4,6,2,32] int8 填递增字节，perm (0,2,1,3) 对照 numpy；[2,4,6,16] perm (1,2,0,3)；再测 [270,480,2,32] 与 [2,270,480,16]；确认 perm 参数类型/长度与 w2/w6 含义、rank 上限（5 是否支持） | 4D 可用但 5D 不可用：concat 可用 4D/stride 视图拷贝替代；D2S 仍 4D；若 int8 1-byte transpose 都不行 → F2（HALF transpose + quantize）或自定义 bytes-transpose kernel |
| 3 | `xnnlQuantizeCreateGraph` HALF→UINT8（scale=1, zp=0, clamp[0,255], RNE）可配置，且 HALF→INT8 同理 | 3 个 relu（#4,13,22）；F1/F2/F3 也需要 | input half 值 {-128,-1,-0.5,0,0.5,1,2.5,3.5,127,127.5,128,200} → 检查 RNE 与 clamp（负数→0，127.5→127?/128? 对 uint8 clamp[0,255] 时 127.5→128，但我们的 half 输入是整数 ≤127 所以不出现；-0.5→0, 0.5→0, 1.5→2, 2.5→2）；确认 zp 是标量参数还是 descriptor 数组、scale dtype 要求 | 若 HALF→UINT8 不支持但 HALF→INT8 支持：改 P1（act RELU + quant int8），需 Activation HALF 可用；若 quantize 整体不可用：matmul epilogue RELU 或自定义 cast/relu kernel |
| 4 | **（17:17 探针：conv int8→HALF out 可用；xScaleMode=2 per-chn，xBias 实数域 real=acc·xs+xb 再乘 cScale）** 还需确认 identity I_C（xs=1,xb=0,cs=1）输出 = f16(x)（全部 [-128,127]），以及 conv HALF-out 的 epilogue 语义是 raw 还是先 clamp-RNE int8（#11） | 3 个 relu 的 identity cast（#3,12,21）；F1/F2/F3 | identity 1×1 conv int8→HALF，比较 f16 值与 int8 输出（含 x=-128..127 全值域）；顺便测 conv→HALF 对产生 relu 的 conv（l1_e/l2_e/l3_e）raw 输出，判断能否直接融合 relu 省 3 个 cast | 若 identity HALF 语义不符（应不会）：自定义 cast kernel 或 matmul→HALF；若 HALF 输出是 raw 而带 clamp 不支持 → 保持 P3t identity cast（逐位）；若先 clamp-RNE int8 → 可把 relu 融进 producer conv（省 3 ops & 1.59G） |
| 5 | AddQuant / DequantAdd **kernel-node**：`DequantQuant_f16_s8`（或 f32）实现 `out=clamp_i8(RNE((a·2^ea+b·2^eb)/2^eo))`，fp16/fp32 数据通路（非 int8 饱和）、RNE ties-to-even、饱和 int8；API 可挂 2 个输入 tensor + 3 个 scale + 输出 int8 | 7 个 add（#6,16,17,25,26,29,31） | (a) 小张量 C=16/H=4/W=6（已知值）对照 numpy 公式；(b) 边界：a=127,ea=0;b=127,eb=1;eo=0 → 127（381 clamp）；a=1,b=1,ea=0,eb=0,eo=1 → 1；tie：a=3,b=1,eb=0? 构造和 2.5→2,3.5→4（ea=eo=0, b=1, eb=0, a=2→2.5? RNE(2.5)=2；a=3→3.5→4）；z3_hi 情形 a=0,ea=0,b=64,eb=1→128→clamp 127；负半 -2.5→-2, -1.5→-2；(c) 确认 scale 参数是 f16 数组还是指数、计数；确认形状限制（C 16 倍数、H,W 对齐）；(d) 确认 kernel-node 与 graph-node 的区别（kn_AddDequantAddKernelNode / xnnlAddQuantKernelNode 哪个可直接进图、是否要求 substream 等） | 若 kernel-node 不可用/语义不符：P2b ConvAdd（38 ops；仅需 conv+concat），逐位保证；或 P4 half-demo（52 ops，需 HALF add kernel 与 cast） |
| 6 | `xnnlActivationCreateGraph` unaryType=RELU(4) 支持 HALF 输入/输出、lastFlag=0 | P1 备选 relu（3 op） | half 值含负、-128、127 → max(0,x)；确认输出 dtype HALF、参数 (l2bMaxSize, unaryType, lastFlag) 顺序与 lastFlag 语义 | 不需要（P3 不用）；若 quant HALF→INT8 支持则 P1 失败可退回 P3 u8 路线 |
| 7 | `cropKernelInt8` 支持 4D NHWC crop（[H,W,C] 取 [OH,OW,C]）或 runtime 的 conv padding 方案 | 对齐：8x12 的 10 个 conv、540x960 的 level-2 10 个 conv | crop [272,480,16]→[270,480,16] 左上，对照 numpy；也测 4x8→4x6 | 若 crop 不可用：让 conv 的输出 buffer 就是 padded 尺寸，下一次 conv 前需要把 padded 行清零（哪个 op 可清零 int8？无 pad int8 kernel —— 可用 1×1 conv 对 padded 区…不干净；或自定义 kernel / TMA zero-fill）；或只对 3x3 conv 做 padding（如果 1x1 conv 在 H=270 不需要 272，则只有 l2_c3/l3_c3 2 处需要；lead 说 "3x3 在 H=270 需要 272" 暗示 1x1 可能不需要——需确认）。若 runtime 层自动处理（如 xnnl wrapper 内部 reorder-size probe 后自动 pad），则无需 crop，但需要确认 padding 区域值/是否清零 |
| 8 | 各 glue kernel 的对齐/维度限制：quantize/transpose/concat/activation 是否要求 H,W 为 4/8 的倍数、C 16 的倍数；add kernel 的 H,W,C 限制 | 全部 glue 在小/奇异尺寸上的可用性 | 以 [4,6,16]、[4,6,64]、[270,480,16]、[8,12,2,32] 各测一遍 | 通过 buffer stride/pad 或调整 view 规避；必要时自定义 kernel |
| 9 | （可选）恒等 conv 的 weight reorder：1x1 C→C identity（C=32/64）及 2C→C 块对角（32→16、128→64）都能正常 reorder 并执行 | 3 个 relu cast + 7 个 ConvAdd | 用 `xnnlConvDataReorder` 对 I_C、[2I|I]、[I|2I]、[I|I] 生成并跑，与 numpy 对拍 | 若 identity 权重重排有问题（不太可能）：用其它合法权重；若 ConvAdd 权重超出（值 2 合法）→ 用 shift 调整（wa/wb ∈{1,2} 都可） |
| 10 | （可选）matmul epilogue RELU int8（用 1 op 做 relu） | relu 优化 | 1x1 int8 matmul identity + epilogue act=RELU → 输出 int8，比较 max(x,0) | 不需要；P3 已解决 |
| 11 | （可选）conv HALF-out 语义（先 clamp-RNE 到 int8 还是 raw） | 决定能否省 3 个 cast conv | 对 l1_e/l2_e/l3_e 在满幅输入下比较 int8-out 与 HALF-out（转 int8 后） | 若 raw → 保持 P3 的 identity cast；若已 clamp → 省 3 ops & 1.59 GMAC |

**不写自定义 kernel 就能完成全图**：若 #1–#4 与 #7 成立（其中 #4 只要 int8→HALF 的 identity cast 成立，不需要融合），#5 任选 add-kernel 或 ConvAdd，则整图全 NPU、无 CPU glue。若 #1/#2/#3 中任一项失败且 fallback 路线中的相应依赖也失败，则需要写的最小自定义 kernel 分别是：`concat_i8`（字节拼接）、`transpose_i8_perm`（字节转置）、`relu_quant_i8`（`out=max(x,0)` 或 `cast+relu`，一个极简 kernel）。这些建议让 lead 评估 xnnl kernel compiler 的投入（已有 `notes/xnnl-kernel-compiler-feasibility.md`）。

---

## 8. 交付物与复现

- 设计文档（本文件）：`notes/xnnl-fullgraph-design.md`
- 模拟器：`tools/npu/fullgraph_model.py`（纯 CPU numpy，无设备依赖；含 `--plans/--emit-table/--stress/--diag/--large/--cost`；内部实现 9 种方案 + 全部诊断）
- 关键事实来源：`tools/npu/lite_ref.py`、`tools/npu/export_lite_weights.py`、`out/xnnlc/fsr412_lite.ir.json`、`artifacts/mac/fsr412_layer/scripts/pack_fsr412_lite_weights.py`、`notes/xnnl-conv-abi.md`、`notes/xnnl-graph-api.md`、`notes/npu-fsr412-lite.md` 等。
- 未验证原语的实测结论由并行队友（ops-graph / kn-add 等）提供后，把 §7 表格的 ⚠ 换成 ✅/❌ 并更新 §0 的选择即可；模型方案不变。

### 附：给 lead 的决策请求
1. 请确认/转发 ops-graph 的 `xnnl_ops_probe2`（Activation/Quantize/Transpose/Concat/Pad）与 kn-add 的 `xnnl_kn_add_probe`（AddQuant/DequantAdd kernel-node）结果；若某原语不可用，按 §7 表格直接选 fallback（最差情况 P2b/F1 + 自定义 kernel）。
2. 推荐实现顺序：先做 P3 的 31-op 图的 runtime（conv + concat-int8 + add-kernel + relu cast/quant + transpose）并在 8x12/64x40/540x960 逐位对拍；若 add-kernel 阻塞，先落 P2b（只依赖 conv + concat）。
3. 确认是否允许为失败原语写自定义 kernel（`concat_i8`/`transpose_i8`/`relu_i8` 三选一或全部），以便在设备上给最终确定性结论。

---

## 9. 18:20 原语复核后的最终映射：`G1-scatter-convadd`（41 ops，取代 §3–§5 的 P3t/P2bt）

### 9.1 原语复核结论汇总（peer 探针，均为设备实测）

| 原语 | 结论 | 证据/限制 | 对方案的影响 |
|---|---|---|---|
| graph `xnnlConcatCreateGraph` int8/HALF | ❌ 不可用 | **仅 FLOAT**（int8/half rc=1；axis=2 rc=2；n=1 SIGSEGV；arg8 0/0x800000） | 原 P3 的 concat(int8)、P2b、F3 全部作废 |
| graph `xnnlActivationCreateGraph` | ❌ 无 int8 | 仅 FLOAT/HALF 且 in/out 同 dtype；unary 4=RELU | 原 P2/P2b 的 relu 不能走 Activation；`half_act` 仍可用（经 conv→HALF） |
| graph `xnnlQuantizeCreateGraph` | ✅（有约束） | **in ∈ {FLOAT, HALF}**（无 int8 输入），out ∈ {INT8,UINT8,INT16,UINT16}；公式 `clamp(round_half_away(f32(x/scale)) + zp)`；scale dtype float/half（HALF in + float 或 half scale OK；FLOAT in + half scale rc=3）；zp dtype=out | relu 路线：`conv(ident, HALF out)` → `Quantize(HALF→UINT8, scale=1.0, zp=0)`，整数 HALF 输入下 round_half_away 无 .5 误差、clamp[0,255] 即 relu 且结果 ∈[0,127] → 按位 reinterpret 为 int8 |
| graph `xnnlTransposeCreateGraph` | ❌ 不可用 | 8 参签名正确（in-first），但**所有合法输入 rc=3**：builder 选的 `Transpose*Vmem` 不在 lib；lib elf54 `transpose.mida` 只有 7 个：`Transpose1Byte/2Bytes/4Bytes`、`TransposeSC_1728x8x80_1Byte/2Bytes`、`TransposeSC_432x8x160_1Byte/2Bytes`；validator rank 1..6 dtype 0,1,4..9 | 原 P3t/P2bt 的 5D concat transpose、D2S 4D transpose 全部作废（除非 kn-add 能用 raw kernel-node 直接绑 `Transpose1Byte`，见 §9.4） |
| graph `xnnlGatherCreateGraph` | ✅（FLOAT/HALF/INT8/UINT8/INT16/UINT16/INT32） | indices int32 LAYOUT_LINEAR、无负索引；out rank = rank(in)+rank(indices)-1；可做单操作数搬运/扩展，但不能把两个独立缓冲拼进一个（只是单输入 gather） | 可用于把单张量扩到双倍大小（配 junk 第二半），但不能替代双输入 concat |
| graph `xnnlScatterNdCreateGraph` | ✅ **int8/uint8 可用，本方案核心** | **仅 reduction=0（NONE）**：`out = copy(input)` 后 `out[indices[i]] = updates[i]`（覆盖，无累加）；rank≤6；indices int32 linear `[...,k]`，`k=indices.shape[-1] ≤ rank(in)`；`updates.shape = indices.shape[:-1] + in.shape[k:]`；out dtype = in = updates | concat、D2S 全部用 ScatterNd(int8) 做纯字节搬移（§9.2） |
| kernel-node int8 add | ❌ 不存在 | `DemoAddKernel` 仅 f32（[1,1,R,512]）；`DequantAdd` 输出恒 f16；`DequantQuant` 输出 int16（2B/elem）、round-half-away（非 RNE）、+zp、无 int8 饱和；`xnnlAddDequantAddKernelNode` 返回 0 但 TMA word0 bit22 导致静默不写（raw midaGraphAddKernelNode 自建 TMA 才工作） | 原 P1/P3/P5 的 int8/f16 kernel-node add 作废 |
| kernel-node `DequantQuant_f16_s8` | ⚠️ 不能用作本任务的 add | half-away 舍入（本网 r/e0_lo/e0_hi 有 .5 ties）+ 输出 int16 非 int8 饱和；且需 raw TMA 绕过 bit22 | 不用 |
| graph `xnnlMatmulCreateGraph` | ✅ **int8 in/w/out + HALF ew=ADD 逐位精确** | 15 参，ew 必须 HALF 且 shape=out shape；`y=clamp_i8(RNE(Σ in·W + ew))`，fraction/tie/sat 全对（65536/65536，M≤32768）；W int8（可 `2^k·I`）；0.9–1.4 ms/launch；epilogue scale/bias 未启用；M>32768 rc=2 | 备选 `G2-matmulew-scatter`（§9.2.5）：小尺寸 38 ops；540x960 因 M 上限 52 次 matmul → 83 ops，仅作 fallback |
| graph conv int8 in/w→int8 / HALF out | ✅ 已验证 | `xnnlConvCreateGraph`：int8 逐位一致；int8→HALF out 可用（xScaleMode=2 per-chn、xBias 实数域）；epilogue act/ew 对 int8 输出无影响 | ConvAdd（1×1 块对角权重）与 relu 的 identity cast 都基于 conv |

### 9.2 `G1-scatter-convadd`：27 逻辑 op → 41 NPU op

**依赖原语（全部已验证或已实测可用）**：`xnnlConvCreateGraph`（int8→int8 与 int8→HALF）、`xnnlQuantizeCreateGraph`（HALF→UINT8）、`xnnlScatterNdCreateGraph`（int8, reduction=NONE）。**零 kernel-node、零 int8 Transpose/Concat、零 CPU 胶水、无自定义 kernel。**

| 逻辑 op | 数量 | 重写 | NPU ops |
|---|---|---|---|
| CONV | 15 | 原样 `xnnlConvCreateGraph`（含 l1_d/l2_f/l3_f/l3_up 的通道拆分 16/16、k3 的 H'=270 存储对齐） | 15 |
| RELU | 3 | `conv(ident I_C, int8→HALF, xs=1)` + `Quantize(HALF→UINT8, scale=1.0, zp=0, clamp[0,255])`，uint8 位按位 reinterpret 成 int8 | 6 |
| ADD_SHIFT + 尾加 | 6+1=7 | **concat(a,b)（ScatterNd）+ 块对角 1×1 ConvAdd**：`W=[2^{ea−g}·I_C | 2^{eb−g}·I_C]`（OHWI），`shift=eo−g`，`g=min(ea,eb,eo)`，bias=0 | 7 + concat 的 scatter |
| CONCAT | 2（c2、c3） | 同上的 ScatterNd concat（混合 1-scatter/2-scatter） | 2（各 1 scatter） |
| D2S_ADD 的 D2S | 1 | `ScatterNd(int8)` 一步完成 DCR 像素重排（§9.2.3） | 1 |
| **合计** | **27** | — | **15+6+7+12+1 = 41** |

#### 9.2.1 ADD_SHIFT → ConvAdd（代数精确，1 次 RNE）

令 `g = min(ea, eb, eo)`，`wa = 2^{ea−g}`，`wb = 2^{eb−g}`，`sh = eo − g`。7 个 add 的参数均使 `wa, wb ∈ {1, 2}`（≤127），具体为：
`r:(1,0,1)→wa=2,wb=1,sh=1`；`e0_lo/e0_hi:(1,0,1)→(2,1,1)`；`z3_lo:(1,1,1)→(1,1,0)`；`z3_hi:(0,1,0)→(1,2,1)`；`up_sum:(1,1,1)→(1,1,0)`；`out:(1,1,1)→(1,1,0)`。

卷积浮点累加精确：`acc = Σ_c [a_c·(wa·δ_{oc,c}) + b_c·(wb·δ_{oc,c})] = wa·a_oc + wb·b_oc`（整数，|acc|≤2·128·2=512 < 2^24）。epilogue：`clamp_i8(RNE((acc+0)/2^sh)) = clamp_i8(RNE((wa·a + wb·b)/2^{eo−g})) = clamp_i8(RNE((2^ea·a + 2^eb·b)/2^eo))`（分子分母同乘 2^g，RNE 对 2 的幂缩放不变，tie 保持不变）。**逐位恒等**：7/7 addchk、0 mismatch，压测 all-127/all−128/amp=127 也 0 diff。
（bias=0；原网络 add 无 bias 项。）

#### 9.2.2 CONCAT → ScatterNd（1-scatter / 2-scatter 两种形态，均精确）

目标字节：`out[h,w,c] = a[h,w,c] (c<C)`，`out[h,w,C+c]=b[h,w,c]`（对 `[H,W,C]` 操作数，C=16/64）。把 out 视作 4D `[H,W,2,C]`（字节序与 `[H,W,2C]` 完全一致）。

- **2-scatter（通用，不要求操作数在特定缓冲）**：
  1. `buf1 = ScatterNd(int8)`：`inp=junk([H,W,2,C])`，`updates=a.reshape(HW,C)`，`indices[i]=(y,x,0)`（i=y·W+x）→ `buf1[h,w,0,:]=a[h,w,:]`，slot1 为 junk。
  2. `buf2 = ScatterNd(int8)`：`inp=buf1`，`updates=b.reshape(HW,C)`，`indices[i]=(y,x,1)` → `buf2[h,w,1,:]=b[h,w,:]`，slot0 保留 a。
  因为每步只覆盖一半位置，junk 内容无关；输出 `buf2` 视作 `[H,W,2C]` 即 concat。`indices` 常量 `[HW,3]` int32（12·HW 字节/张量）。
  精确性：两步各覆盖互不相交的对称位置集合，最终每个 `out[h,w,c]` 均被恰好写入一次；无计算、无舍入。
- **1-scatter（省 1 个 op 和 1 次整缓冲拷贝；要求 a、b 的产者 conv 的输出指针能分别放在配对的 updates 缓冲 P 的两块连续区）**：
  `updates = P viewed [2·HW, C]`（P 为 `[2,H,W,C]` 连续缓冲：a 块在 P[0..HW·C)，b 块在 P[HW·C..2HW·C)），`indices[0..HW)=(y,x,0)`，`indices[HW..2HW)=(y,x,1)`；`out = ScatterNd(inp=junk, indices, updates)` → `out[y,x,0,:]=a[y,x,:]`，`out[y,x,1,:]=b[y,x,:]`。**1 个 scatter op**。
  产者 conv 的 `[H,W,C]` 连续输出写入 P 的第 0 块 / 第 1 块（仅仅是 out 指针的偏移选择，不是算子）——因此该张量在别处被消费时直接以 P 块指针读取，字节与普通 `[H,W,C]` 张量相同。
  共享约束：一个张量只有一个"家"缓冲；若同一操作数被两个 concat 使用（d0_hi、e0_hi），只能满足其中一个的配对布局。
  **本网缓冲配置（可行且无冲突）**：

  | 配对缓冲 | 第一块（a） | 第二块（b） | concat | 方式 |
  |---|---|---|---|---|
  | P_c2 | h2（l2_c3 conv 输出） | d0_hi（l1_d_hi conv 输出） | c2 | 1-scatter |
  | P_c3 | h3（l3_c3 conv 输出） | e0_hi（e0_hi ConvAdd conv 输出） | c3 | 1-scatter |
  | P_e0lo | f2_lo（l2_f_lo conv 输出） | d0_lo（l1_d_lo conv 输出） | e0_lo | 1-scatter |
  | P_z3lo | f3_lo（l3_f_lo conv 输出） | e0_lo（e0_lo ConvAdd conv 输出） | z3_lo | 1-scatter |
  | P_upsum | up_lo（l3_up_lo conv 输出） | up_hi（l3_up_hi conv 输出） | up_sum | 1-scatter |
  | P_out | up_d2s（D2S scatter 输出） | r（r ConvAdd conv 输出） | out | 1-scatter |
  | — | f1（conv 输出） | x0（**外部输入**，不在配对缓冲） | r | 2-scatter |
  | — | f2_hi（conv 输出） | d0_hi（家已在 P_c2） | e0_hi | 2-scatter |
  | — | f3_hi（conv 输出） | e0_hi（家已在 P_c3） | z3_hi | 2-scatter |

  ⇒ 6 个 1-scatter + 3 个 2-scatter = **12 个 scatter op**。
  可选：如宿主运行时能把外部输入 x0 直接加载到某一配对缓冲的第二块（输入本来就要从 CPU 上传到 NPU 缓冲，仅改上传目标偏移），则 r 也变 1-scatter → **40 ops**；需确认宿主上传路径允许。

#### 9.2.3 D2S → 1 个 ScatterNd（DCR 布局精确）

DCR：`out[2y+dy, 2x+dx, oc] = x[y,x,(2·dy+dx)·16+oc]`（`x:[H',W',64]`，`out:[2H',2W',16]`）。
- `updates = x.reshape(4·H'W', 16)`（行号 `(y·W'+x)·4 + g`，`g=dy·2+dx`，因 x 最后 64 维按 4 组 16 分块）；
- `indices[(y·W'+x)·4+g] = (2y+dy, 2x+dx)` int32，`[4H'W', 2]`；
- `out = ScatterNd(inp=junk([2H',2W',16]), indices, updates)`。

映射 `(y,x,g) → (2y+dy, 2x+dx)` 是 `{0..2H'−1}×{0..2W'−1}` 上的双射（逆映射：`y=⌊u/2⌋, x=⌊v/2⌋, dy=u mod 2, dx=v mod 2`），故 out 每个字节被恰好覆盖一次，junk 任意。**1 op**，同时完成空间上采样与通道重排，尾加变普通 ADD_SHIFT(2,2,2) 由 ConvAdd 完成（见上表 out 行）。
`updates` 直接是 `up_sum` 张量（其本身是 up_sum.concat 的 scatter 输出，`[H',W',2,64]` 连续 = `[4H'W',16]` 行序 ✓）。`indices` 常量 `[4H'W',2]` int32（540x960: 4×129600×2×4 = 4.15 MB）。

#### 9.2.4 完整映射表（8x12 形状；`--emit-table --plan G1-scatter-convadd` 原样输出）

> 说明：表中一行 = 一个逻辑 op 的记录；3 行 `2-scatter` 各对应 **2 个物理 ScatterNd op**，所以 38 行记录 = 41 个物理 NPU op（25 conv + 3 quant + 13 scatter）。540x960 时各行形状按 `H,W` 放大（level-0 为 540x960，level-1 为 270x480）。

| # | 逻辑 op | NPU op | 参数 / 说明 |
|---|---|---|---|
| 1 | `l1_c3` | `xnnlConvCreateGraph` | in_shape=[8, 12, 16] out_shape=[8, 12, 16] k=[3, 3] stride=1 pad=1 shift=7 bias=1132 out_dtype=int8 w=OHWI reorder of w_int8[OC,IC,KH,KW] |
| 2 | `l1_e` | `xnnlConvCreateGraph` | in_shape=[8, 12, 16] out_shape=[8, 12, 32] k=[1, 1] stride=1 pad=0 shift=9 bias=2087 out_dtype=int8 w=OHWI reorder of w_int8[OC,IC,KH,KW] |
| 3 | `relu_m1.cast` | `xnnlConvCreateGraph` | kernel=convSplitHW in_shape=[8, 12, 32] out_shape=[8, 12, 32] k=[1, 1] stride=1 pad=0 shift=0 bias=0 out_dtype=HALF w=identity I_C int8 |
| 4 | `relu_m1.quant` | `xnnlQuantizeCreateGraph` | in_dtype=HALF out_dtype=UINT8 scale=1.0 zp=0 rounding=RNE clamp=[0,255] note=reinterpret uint8 bits as int8 |
| 5 | `l1_f` | `xnnlConvCreateGraph` | in_shape=[8, 12, 32] out_shape=[8, 12, 16] k=[1, 1] stride=1 pad=0 shift=6 bias=457 out_dtype=int8 w=OHWI reorder of w_int8[OC,IC,KH,KW] |
| 6 | `r.concat` | `xnnlScatterNdCreateGraph(int8, reduction=NONE, 2-scatter)` | in_shape=[[8, 12, 16], [8, 12, 16]] out_shape=[8, 12, 32] indices=[96,3] int32 x2 updates=[96,16] int8 x2 |
| 7 | `r.convadd` | `xnnlConvCreateGraph` | kernel=convSplitHW in_shape=[8, 12, 32] out_shape=[8, 12, 16] k=[1, 1] stride=1 pad=0 shift=1 bias=0 out_dtype=int8 w=block diag 1x1: [wa*I_C \| wb*I_C] in OHWI, wa=2 wb=1 |
| 8 | `l1_d_lo` | `xnnlConvCreateGraph` | in_shape=[8, 12, 16] out_shape=[4, 6, 16] k=[2, 2] stride=2 pad=0 shift=6 bias=754 out_dtype=int8 w=OHWI reorder of w_int8[OC,IC,KH,KW] |
| 9 | `l1_d_hi` | `xnnlConvCreateGraph` | in_shape=[8, 12, 16] out_shape=[4, 6, 16] k=[2, 2] stride=2 pad=0 shift=7 bias=946 out_dtype=int8 w=OHWI reorder of w_int8[OC,IC,KH,KW] |
| 10 | `l2_c3` | `xnnlConvCreateGraph` | in_shape=[4, 6, 16] out_shape=[4, 6, 16] k=[3, 3] stride=1 pad=1 shift=8 bias=27 out_dtype=int8 w=OHWI reorder of w_int8[OC,IC,KH,KW] |
| 11 | `c2` | `xnnlScatterNdCreateGraph(int8, reduction=NONE, 1-scatter)` | in_shape=[[4, 6, 16], [4, 6, 16]] out_shape=[4, 6, 32] out_view=[4,6,2,16] indices=[48,3] int32 (y,x,0/1) updates=[48,16] int8 pair-buffer (a\|b blocks) |
| 12 | `l2_e` | `xnnlConvCreateGraph` | in_shape=[4, 6, 32] out_shape=[4, 6, 64] k=[1, 1] stride=1 pad=0 shift=8 bias=3143 out_dtype=int8 w=OHWI reorder of w_int8[OC,IC,KH,KW] |
| 13 | `relu_m2.cast` | `xnnlConvCreateGraph` | kernel=convSplitHW in_shape=[4, 6, 64] out_shape=[4, 6, 64] k=[1, 1] stride=1 pad=0 shift=0 bias=0 out_dtype=HALF w=identity I_C int8 |
| 14 | `relu_m2.quant` | `xnnlQuantizeCreateGraph` | in_dtype=HALF out_dtype=UINT8 scale=1.0 zp=0 rounding=RNE clamp=[0,255] note=reinterpret uint8 bits as int8 |
| 15 | `l2_f_lo` | `xnnlConvCreateGraph` | in_shape=[4, 6, 64] out_shape=[4, 6, 16] k=[1, 1] stride=1 pad=0 shift=6 bias=8 out_dtype=int8 w=OHWI reorder of w_int8[OC,IC,KH,KW] |
| 16 | `l2_f_hi` | `xnnlConvCreateGraph` | in_shape=[4, 6, 64] out_shape=[4, 6, 16] k=[1, 1] stride=1 pad=0 shift=7 bias=8 out_dtype=int8 w=OHWI reorder of w_int8[OC,IC,KH,KW] |
| 17 | `e0_lo.concat` | `xnnlScatterNdCreateGraph(int8, reduction=NONE, 1-scatter)` | in_shape=[[4, 6, 16], [4, 6, 16]] out_shape=[4, 6, 32] out_view=[4,6,2,16] indices=[48,3] int32 updates=[48,16] int8 |
| 18 | `e0_lo.convadd` | `xnnlConvCreateGraph` | kernel=convSplitHW in_shape=[4, 6, 32] out_shape=[4, 6, 16] k=[1, 1] stride=1 pad=0 shift=1 bias=0 out_dtype=int8 w=block diag 1x1: [wa*I_C \| wb*I_C] in OHWI, wa=2 wb=1 |
| 19 | `e0_hi.concat` | `xnnlScatterNdCreateGraph(int8, reduction=NONE, 2-scatter)` | in_shape=[[4, 6, 16], [4, 6, 16]] out_shape=[4, 6, 32] indices=[24,3] int32 x2 updates=[24,16] int8 x2 |
| 20 | `e0_hi.convadd` | `xnnlConvCreateGraph` | kernel=convSplitHW in_shape=[4, 6, 32] out_shape=[4, 6, 16] k=[1, 1] stride=1 pad=0 shift=1 bias=0 out_dtype=int8 w=block diag 1x1: [wa*I_C \| wb*I_C] in OHWI, wa=2 wb=1 |
| 21 | `l3_c3` | `xnnlConvCreateGraph` | in_shape=[4, 6, 16] out_shape=[4, 6, 16] k=[3, 3] stride=1 pad=1 shift=8 bias=20 out_dtype=int8 w=OHWI reorder of w_int8[OC,IC,KH,KW] |
| 22 | `c3` | `xnnlScatterNdCreateGraph(int8, reduction=NONE, 1-scatter)` | in_shape=[[4, 6, 16], [4, 6, 16]] out_shape=[4, 6, 32] out_view=[4,6,2,16] indices=[48,3] int32 (y,x,0/1) updates=[48,16] int8 pair-buffer (a\|b blocks) |
| 23 | `l3_e` | `xnnlConvCreateGraph` | in_shape=[4, 6, 32] out_shape=[4, 6, 64] k=[1, 1] stride=1 pad=0 shift=7 bias=1244 out_dtype=int8 w=OHWI reorder of w_int8[OC,IC,KH,KW] |
| 24 | `relu_m3.cast` | `xnnlConvCreateGraph` | kernel=convSplitHW in_shape=[4, 6, 64] out_shape=[4, 6, 64] k=[1, 1] stride=1 pad=0 shift=0 bias=0 out_dtype=HALF w=identity I_C int8 |
| 25 | `relu_m3.quant` | `xnnlQuantizeCreateGraph` | in_dtype=HALF out_dtype=UINT8 scale=1.0 zp=0 rounding=RNE clamp=[0,255] note=reinterpret uint8 bits as int8 |
| 26 | `l3_f_lo` | `xnnlConvCreateGraph` | in_shape=[4, 6, 64] out_shape=[4, 6, 16] k=[1, 1] stride=1 pad=0 shift=6 bias=6 out_dtype=int8 w=OHWI reorder of w_int8[OC,IC,KH,KW] |
| 27 | `l3_f_hi` | `xnnlConvCreateGraph` | in_shape=[4, 6, 64] out_shape=[4, 6, 16] k=[1, 1] stride=1 pad=0 shift=6 bias=36 out_dtype=int8 w=OHWI reorder of w_int8[OC,IC,KH,KW] |
| 28 | `z3_lo.concat` | `xnnlScatterNdCreateGraph(int8, reduction=NONE, 1-scatter)` | in_shape=[[4, 6, 16], [4, 6, 16]] out_shape=[4, 6, 32] out_view=[4,6,2,16] indices=[48,3] int32 updates=[48,16] int8 |
| 29 | `z3_lo.convadd` | `xnnlConvCreateGraph` | kernel=convSplitHW in_shape=[4, 6, 32] out_shape=[4, 6, 16] k=[1, 1] stride=1 pad=0 shift=0 bias=0 out_dtype=int8 w=block diag 1x1: [wa*I_C \| wb*I_C] in OHWI, wa=1 wb=1 |
| 30 | `z3_hi.concat` | `xnnlScatterNdCreateGraph(int8, reduction=NONE, 2-scatter)` | in_shape=[[4, 6, 16], [4, 6, 16]] out_shape=[4, 6, 32] indices=[24,3] int32 x2 updates=[24,16] int8 x2 |
| 31 | `z3_hi.convadd` | `xnnlConvCreateGraph` | kernel=convSplitHW in_shape=[4, 6, 32] out_shape=[4, 6, 16] k=[1, 1] stride=1 pad=0 shift=0 bias=0 out_dtype=int8 w=block diag 1x1: [wa*I_C \| wb*I_C] in OHWI, wa=1 wb=2 |
| 32 | `l3_up_lo` | `xnnlConvCreateGraph` | in_shape=[4, 6, 16] out_shape=[4, 6, 64] k=[1, 1] stride=1 pad=0 shift=8 bias=1528 out_dtype=int8 w=OHWI reorder of w_int8[OC,IC,KH,KW] |
| 33 | `l3_up_hi` | `xnnlConvCreateGraph` | in_shape=[4, 6, 16] out_shape=[4, 6, 64] k=[1, 1] stride=1 pad=0 shift=8 bias=0 out_dtype=int8 w=OHWI reorder of w_int8[OC,IC,KH,KW] |
| 34 | `up_sum.concat` | `xnnlScatterNdCreateGraph(int8, reduction=NONE, 1-scatter)` | in_shape=[[4, 6, 64], [4, 6, 64]] out_shape=[4, 6, 128] out_view=[4,6,2,64] indices=[48,3] int32 updates=[48,64] int8 |
| 35 | `up_sum.convadd` | `xnnlConvCreateGraph` | kernel=convSplitHW in_shape=[4, 6, 128] out_shape=[4, 6, 64] k=[1, 1] stride=1 pad=0 shift=0 bias=0 out_dtype=int8 w=block diag 1x1: [wa*I_C \| wb*I_C] in OHWI, wa=1 wb=1 |
| 36 | `d2s` | `xnnlScatterNdCreateGraph(int8, reduction=NONE)` | in_shape=[4, 6, 64] out_shape=[8, 12, 16] updates=[96,16] int8 (x viewed [H*W*4,16], g=dy*2+dx) indices=[96,2] int32 (2y+dy, 2x+dx) note=DCR depth_to_space2 exact; junk input overwritten bijectively |
| 37 | `out.concat` | `xnnlScatterNdCreateGraph(int8, reduction=NONE, 1-scatter)` | in_shape=[[8, 12, 16], [8, 12, 16]] out_shape=[8, 12, 32] out_view=[8,12,2,16] indices=[192,3] int32 updates=[192,16] int8 |
| 38 | `out.convadd` | `xnnlConvCreateGraph` | kernel=convSplitHW in_shape=[8, 12, 32] out_shape=[8, 12, 16] k=[1, 1] stride=1 pad=0 shift=0 bias=0 out_dtype=int8 w=block diag 1x1: [wa*I_C \| wb*I_C] in OHWI, wa=1 wb=1 |

（conv 行 `bias=` 为该层原 bias 的 max|b|，仅示意；真实 bias 向量逐通道见 §1.4；`w=OHWI reorder of w_int8[OC,IC,KH,KW]` 即原权重逐层交付 `xnnlConvDataReorder`。3×3 conv 在 270 行的输入对齐见 §3.5。）

#### 9.2.5 备选 `G2-matmulew-scatter` 与 `G1all2-convadd`

- **`G2-matmulew-scatter`**：add 改走 `xnnlMatmulCreateGraph`：`W = 2^{ea−eo}·I_C`（int8，7 个 add 均满足 `ea≥eo`），`ew = HALF(b·2^{eb−eo})`（`b` 经恒等 conv int8→HALF，scale=`2^{eb−eo}∈{0.5,1,2}`；结果 0.5 步长/≤254 在 fp16 中精确）；matmul 输出 `clamp_i8(RNE(a·2^{ea−eo} + ew))`。由 `(a·2^ea+b·2^eb)/2^eo = a·2^{ea−eo} + b·2^{eb−eo}` 得逐位恒等（proof: 右端为精确值，matmul 累加 f32 对 ≤2^24 整数精确 + HALF ew 的 0.5 步长精确 + RNE+clamp i8，probe 逐位验证）。
  - 需 `M=H'W' ≤ 32768` 单次；否则按行分块 `ceil(M/32768)` 次。**540x960**：r 16 + e0_lo 4 + e0_hi 4 + z3_lo 1 + z3_hi 1 + up_sum 1 + out 16 = **52 次 matmul** → 83 ops（0.9–1.4ms/次 ⇒ +47–73ms，仅小尺寸/低帧率可用；64x40 及以下 = 38 ops，7 次 matmul）。若 `M` 上限未来被探针放宽或 matmul 吞吐远高于单次 1ms，可重评。
  - 540x960 ops：15 conv + 10 ident cast conv（3 relu + 7 ew）+ 3 quant + 2 concat scatter + 1 D2S scatter + 52 matmul = **83**；小尺寸（≤32768 行/张量）：同结构但 7 matmul = **38 ops**。
- **`G1all2-convadd`**：全部 9 个 concat 用 2-scatter（18 scatter）+ D2S 1 = 19 scatter → **47 ops**；不需要"配对缓冲"分配，只需产者输出在任意独立缓冲（适合 runtime 不来做指针布局规划时；scatter 字节数比 G1 多 2-scatter 的整缓冲拷贝）。数值同样逐位一致（已测）。

### 9.3 数值验证（CPU 模拟器，`tools/npu/fullgraph_model.py`）

```
$ python3 tools/npu/fullgraph_model.py --large --plans G1-scatter-convadd,G1all2-convadd,G2-matmulew-scatter --no-diag
8x12    ref md5=e81e7c8f6192b756ede2b28e39fb42a4
  G1-scatter-convadd   md5=e81e7c8f... ndiff=0 ops=41 [conv(ident->HALF)=3, conv=22, quant(HALF->u8)=3, scatterNd(i8)=13]
  G1all2-convadd       md5=e81e7c8f... ndiff=0 ops=47 [conv(ident->HALF)=3, conv=22, quant(HALF->u8)=3, scatterNd(i8)=19]
  G2-matmulew-scatter  md5=e81e7c8f... ndiff=0 ops=38 [conv(ident->HALF)=10, conv=15, matmul(ew ADD)=7, quant(HALF->u8)=3, scatterNd(i8)=3]
16x16   ref md5=a4f89a922ff727571a4e28caec97159e   G1/G1all2/G2 ndiff=0
64x40   ref md5=32b258bdacd0fffb7066278b47fd3af3   G1/G1all2/G2 ndiff=0
540x960 ref md5=98eb12b1c07c7a5e3be17553a3882127
  G1-scatter-convadd   ndiff=0 ops=41 (4.14s)
  G1all2-convadd       ndiff=0 ops=47 (4.15s)
  G2-matmulew-scatter  ndiff=0 ops=83 [matmul(ew ADD)=52, ...] (4.11s)
[stress 64x40] seed=1/2 amp=127, seed=3 amp=64, all-127, all--128: G1/G1all2/G2/G1 全部 ndiff=0
SUMMARY: ALL BIT-EXACT
```
所有 `addchk=7/addmis=0`，四尺寸 md5 与原 `lite_ref.run_lite` 一致；7 个 ConvAdd 严格逐位（整数恒等 + 单次 RNE，不依赖随机容差）。模拟器用 numpy 精确整数/float64 实现 ConvAdd 与 ScatterNd，`rint`=RNE。

### 9.4 性能/内存评估与风险（需设备确认的点）

1. **计算量（540x960，H·W=518400）**：原 15 conv = 7552·HW = **3.915 GMAC**；G1 加：3 个 relu cast conv = 768·HW = 0.398 GMAC；7 个 ConvAdd = 3584·HW = 1.858 GMAC（r/out 各 512HW、e0_lo/e0_hi 各 128HW、z3_lo/z3_hi 各 128HW、up_sum 2048HW）。**G1 合计 11904·HW = 6.170 GMAC（+57.6%）**。G2 相同总 MAC（10 cast conv 2560HW + matmul 1792HW = 4352HW = 与 G1 的 768+3584 相同）但 540x960 多 52 次 matmul launch（~47–73ms）→ 不如 G1。
2. **ScatterNd 带宽是 G1 主要风险**：`ScatterNd` 必做 `out=copy(inp)`（整 out 缓冲读+写）+ 读 updates + 读 indices。540x960 每帧流量估算：

   | scatter | 输出字节 B_out | 流量/op | 次数 | 小计 |
   |---|---|---|---|---|
   | c2、c3、e0_lo、z3_lo（half-res [270,480,32]，1-scatter） | 4.15 MB | 2·B_out + B_out/2 + 24·HW≈13.5 MB | 4 | 54 MB |
   | up_sum（half-res [270,480,128]，1-scatter） | 16.6 MB | 16.6+16.6+8.3+3.1 = 44.6 MB | 1 | 44.6 MB |
   | out（[540,960,32]，1-scatter） | 16.6 MB | 16.6+16.6+8.3+12.4 = 53.9 MB | 1 | 53.9 MB |
   | r（[540,960,32]，2-scatter） | 16.6 MB | 2×(16.6+16.6+8.3+6.2)=95.4 MB | 1 | 95.4 MB |
   | e0_hi、z3_hi（half-res [270,480,32]，2-scatter） | 4.15 MB | 2×(4.15+4.15+2.07+1.56)=23.9 MB | 2 | 47.7 MB |
   | D2S（out [540,960,16]） | 8.29 MB | 8.29+8.29+8.29+4.15 = 29.0 MB | 1 | 29.0 MB |
   | **合计** | | | **13** | **≈ 324 MB/帧** |

   按 10–20 GB/s 有效带宽 ≈ **16–32 ms/帧**（若 5 GB/s 则 ~65 ms），相对当前整图 46.6 ms 不可忽略。**必须设备实测 int8 ScatterNd 吞吐**（用最大 out 16.6MB 的一个 concat scatter 计时即可）。缓解/待探针：
   - `inp` 可用任意同形状存活缓冲（G1 中 1-scatter 与 D2S 每字节都被覆盖，2-scatter 两次后每字节也都被覆盖 → 无需零初始化/额外 junk 分配；但读取带宽仍在）。
   - 请求 ops-graph 探针：① `ScatterNd` 是否允许 `inp == out`（原地自拷贝）或 `inp` 被忽略（若 kernel 在某条件下跳过 copy，可省 2·B_out 读）；② int8 ScatterNd 实测带宽；③ 1-scatter 的 `indices`/`updates` 能否换成 rank-2 视图减少 index 字节（如 out 视作 [H,W,2,C] 已是最小 k=3）。
   - **raw `Transpose1Byte` kernel-node（请求 kn-add 配合）**：lib 存在 `Transpose1Byte/2Bytes/4Bytes`（`notes/xnnl-ops-probe2.md`）。若 kn-add 能用 raw midaGraphAddKernelNode + 自建 TMA 绑 `Transpose1Byte` 完成 5D `[2,H,W,C]→[H,W,2,C]` perm `(1,2,0,3)` 与 D2S 4D perm `(0,2,1,3)`，则：concat 1-scatter → 1 transpose（无整 out copy，仅读输入+写输出 ≈ 1.5·B_out vs 1-scatter ≈ 3.3·B_out），2-scatter → 2 transpose；13 scatter ops → 10 transpose ops → **38 ops** 且带宽约减半以上。这是若 ScatterNd 慢于预算时的首选优化；依赖 kn-add 对 raw kernel-node 的支持（Transpose1Byte 的参数布局未探）。
   - 若 ScatterNd 吞吐可接受且不想分配配对缓冲：用 `G1all2-convadd`（47 ops，全 2-scatter 流量：c2/c3/e0_lo/z3_lo 各 27MB → 108 + up_sum 89 + out 108 + r 95 + e0_hi/z3_hi 48 + D2S 29 ≈ 477 MB/帧，比 G1 多 ~47%）。推荐 G1。
   - 宿主把 x0 直接放在 r 配对缓冲第二块 → r 1-scatter：G1 变 **40 ops**、流量 ≈ 277 MB/帧。
3. **不用 ConvAdd 的 fallback**：若 ConvAdd 的 epilogue/权重布局在真机上有意外，回退到 G2（matmul-ew add）；若 matmul 的 M>32768 或半分 ew 有意外，则只剩自定义 kernel 路（§8）。当前所有依赖原语（conv、Quantize HALF→UINT8、ScatterNd int8、matmul-ew）均已被独立探针实测，**没有未验证的新假设**；待确认的只是对齐细节（§3.5 的 10 个 conv 的 crop/对齐、relu 的 Quantize 参数在 conv→HALF raw 输出上是否真的无 epilogue clamp 干预——quantize 公式是 half-away，但输入是整数 HALF 值故无 ties）与性能（ScatterNd 带宽、inp==out 语义）。
4. **对其它路线的最终取舍**：P3t/P2bt 依赖的 5D int8 Transpose 作为 graph op 已被证否（rc=3）；P2b/P3/F3 依赖 int8 Concat graph op 已被证否；P1/P3/P5 依赖 int8/f16 kernel-node add 已被证否（DequantQuant half-away + int16）。因此本文最终交付方案为 **G1（推荐）/ G1all2（无需配对缓冲）/ G2（小尺寸 fallback）**，全部在 `tools/npu/fullgraph_model.py` 的 `PLANS` 中并默认参与验收。

### 9.5 复现

```bash
cd "小米Pad项目"
tools/mlvenv/bin/python tools/npu/fullgraph_model.py --large --no-diag \
  --plans G1-scatter-convadd,G1all2-convadd,G2-matmulew-scatter   # 4 尺寸逐位一致
tools/mlvenv/bin/python tools/npu/fullgraph_model.py --no-diag --plans G1-scatter-convadd --stress
tools/mlvenv/bin/python tools/npu/fullgraph_model.py --emit-table --plan G1-scatter-convadd
```
