# XNNLFG2-G：FSR 4.1.2 Lite 全 NPU 单子图方案（无 CPU 胶水）

状态（2026-12-16 19:00）：
- 方案与编译器 `tools/npu/xnnlc_fg2.py`、NumPy 设备语义模拟器 `tools/npu/fullgraph_model.py`
  （`--fg2` / `--fg2-stress` / `--fg2-table`）三处一致。
- 模拟器对拍当前 `lite_ref.run_lite`：8x12、16x16、64x40、540x960、270x480(Hpad=1)、8x10、
  14x14、12x10、10x10、6x6、18x12、32x24 以及 14 组随机/极端输入 **全部 ndiff=0（逐字节一致）**。
- Lead 真机实测（18:56 消息）：8x12、16x16、64x40、270x480(Hp0=272)、540x960（md5
  `98eb12b1c07c7a5e3be17553a3882127`，连续 5/5）全部 bit-exact，run 89–90 ms（CU2P2）。
  真机验证时的两颗坑与最终实现：① ACT(HALF) 大形状挂死 → 改用 cast conv(i8→f16) + Quantize
  (f16→UINT8, scale=1, zp=0) 再别名 INT8，等价 `relu_q`；② Pad mode3 是 wrap 不是清零 → 去掉
  Pad，改 `zero_` 前缀缓冲预清零 + Quantize 只写有效 H1 行；③ Gather K>65536 时 runtime 自动
  按 65536 行/节点拆 chunk。
- 本文件描述的就是最终版本（无 ACT、无 PAD）：**Hpad=0 38 ops，Hpad>0 44 ops**。
  （18:36 草案的 "27 conv+12 gather+3 act+5 quant+2 pad" 是已被替换的旧路线；FG1
  ScatterNd/Gather 旧方案见 `notes/xnnl-fullgraph-design.md`，已被本方案取代。）

## 1. 形状与 padding 约定

H、W 偶数。设：

```
H1 = H/2,  W1 = W/2
Hp1 = align4(H1) = ceil(H1/4)*4,  Hpad = Hp1 - H1 ∈ {0,1,2,3}
Hp0 = 2*Hp1,  Wp0 = 2*W1 = W
N0 = Hp0*Wp0 (level0 像素数),  N1 = Hp1*W1 (level1 像素数)
```

所有 NHWC 张量形状 `[1,Hp,Wp,C]`（level0 用 Hp0×Wp0，level1 用 Hp1×W1），dtype 为 int8 或
fp16(HALF)。**所有 int8 张量的 H 都是 4 的倍数**（Hp1 是 4 的倍数；Hp0=2Hp1 是 8 的倍数），
满足真机 i8 conv 对输入 H 的对齐要求（W 任意，但本网络 W 偶数）。

- 输入：host 把 `x0 [H,W,16]` 拷贝进 `x0` 视图 `[Hp0,Wp0,16]`（偏移 `br + N0*16`），
  右下超界区（行 H..Hp0-1）补 0。
- 输出：`out` 视图 `[Hp0,Wp0,16]`，host 只拷回有效区 `out[:H, :W, :]`（行 H..Hp0-1 是废数据，
  不参与任何有效输出）。

| 用例 | H×W | H1×W1 | Hp1×W1 | Hpad | Hp0×Wp0 | N0 | N1 | ops |
|---|---|---|---|---|---|---|---|---|
| 8x12 | 8×12 | 4×6 | 4×6 | 0 | 8×12 | 96 | 24 | 38 |
| 16x16 | 16×16 | 8×8 | 8×8 | 0 | 16×16 | 256 | 64 | 38 |
| 64x40 | 64×40 | 32×20 | 32×20 | 0 | 64×40 | 2560 | 640 | 38 |
| 270x480 | 270×480 | 135×240 | 136×240 | 1 | 272×480 | 130560 | 32640 | 44 |
| 540x960 | 540×960 | 270×480 | 272×480 | 2 | 544×960 | 522240 | 130560 | 44 |
| 8x10 | 8×10 | 4×5 | 4×5 | 0 | 8×10 | 80 | 20 | 38 |
| 14x14 | 14×14 | 7×7 | 8×7 | 1 | 16×14 | 224 | 56 | 44 |
| 12x10 | 12×10 | 6×5 | 8×5 | 2 | 16×10 | 160 | 40 | 44 |
| 10x10 | 10×10 | 5×5 | 8×5 | 3 | 16×10 | 160 | 40 | 44 |
| 6x6 | 6×6 | 3×3 | 4×3 | 1 | 8×6 | 48 | 12 | 44 |
| 18x12 | 18×12 | 9×6 | 12×6 | 3 | 24×12 | 288 | 72 | 44 |
| 32x24 | 32×24 | 16×12 | 16×12 | 0 | 32×24 | 768 | 192 | 38 |

### 有效性不变式（对拍证明的关键）

- level0：有效区 `rows < H, cols < W`。`x0` 有效区 = 原输入，底部 pad 行 = 0。
- level1：有效区 `rows < H1, cols < W1`。
- 归纳不变式：所有 level0 张量有效区（`h<H,w<W`）与 `lite_ref` 对应张量逐位相同；所有
  level1 张量有效区（`h<H1,w<W1`）逐位相同。超界行（level0 `h≥H`，level1 `h≥H1`）是任意值，
  **唯一可能把超界行读进有效区的算子**是：
  - 3x3 conv（pad=1，纵向会看 `y-1,y,y+1`）：`l2_c3`、`l3_c3` 的输入在 Hpad>0 时经 pad 链把
    `rows ≥ H1` 强制成 0（恰好等于 `lite_ref` 在 `[H1,W1]` 上 conv 的零边界）；`l1_c3` 的输入
    `x0` 本身在 `h≥H` 为 0（恰好等于 `lite_ref` 在 `[H,W]` 上 conv 的零边界）。
  - `l1_d_lo/l1_d_hi`（2x2 stride2）：输出有效行 `y<H1` 只读输入行 `2y,2y+1 ≤ 2H1-1 = H-1`，
    不读超界行（W 方向 `2x,2x+1 < W`，因为 W 偶数）。
  - 其余 1x1 conv、Gather（含 pair 和 d2s）、RELU、QUANT 都是逐像素/按行，不会把一个像素的
    数据混到另一个像素。
- 因此 Hpad>0 时必须在 `l2_c3` 和 `l3_c3` 前把 level1 输入的底部 Hpad 行清零（见 §4 的 pad 链），
  其余张量的超界行可以保留垃圾，不影响任何有效输出。

## 2. Buffer / 视图布局（别名复用）

所有 buffer 在分配时清零（runtime 语义）。各 buffer 的组成（`[A | B]` 表示连续存放）：

| buffer | 大小 | 布局（偏移） | 写入者 → 用途 |
|---|---|---|---|
| `br` | 2·N0·16 | `[f1 @0 \| x0 @N0·16]` | f1←l1_f；x0←host；flat `r_pair`（2N0 行 16B）供 r_in Gather |
| `bout` | 2·N0·16 | `[r @0 \| d2s @N0·16]` | r←add_r；d2s←d2s Gather；flat `out_pair`（2N0 行）供 out_in Gather |
| `h1` | N0·16 | `h1` | l1_c3 → l1_e |
| `m1_raw`,`m1_h`,`m1_r`,`m1_i` | N0·(32,64B,64B,32B) | — | l1_e→m1_raw；cast_m1→m1_h；m1_u 别名 m1_i（m1_r 未用） |
| `r_in` | 2·N0·16 | `r_in [Hp0,Wp0,32]` | pair Gather → add_r |
| `out_in` | 2·N0·16 | `out_in [Hp0,Wp0,32]` | pair Gather → add_out |
| `out` | N0·16 | `out [Hp0,Wp0,16]` | add_out 输出 |
| `b_e0lo` | 2·N1·16 | `[f2_lo @0 \| d0_lo @N1·16]` | f2_lo←l2_f_lo；d0_lo←l1_d_lo；flat `e0lo_pair`(2N1 行 16B) 供 e0lo_in Gather |
| `b_c2e0hi` | 3·N1·16 | `[h2 @0 \| d0_hi @N1·16 \| f2_hi @2N1·16]` | h2←l2_c3；d0_hi←l1_d_hi；f2_hi←l2_f_hi；`c2_pair`=前 2N1 行 `[h2\|d0_hi]`；`e0hi_pair`=从 N1·16 起 2N1 行 `[d0_hi\|f2_hi]` |
| `b_z3lo` | 2·N1·16 | `[e0_lo @0 \| f3_lo @N1·16]` | e0_lo←add_e0lo；f3_lo←l3_f_lo；flat `z3lo_pair` 供 z3lo_in Gather |
| `b_c3z3hi` | 3·N1·16 | `[h3 @0 \| e0_hi @N1·16 \| f3_hi @2N1·16]` | h3←l3_c3；e0_hi←add_e0hi；f3_hi←l3_f_hi；`c3_pair`=前 2N1 行 `[h3\|e0_hi]`；`z3hi_pair`=从 N1·16 起 `[e0_hi\|f3_hi]` |
| `b_up` | 2·N1·64 | `[up_lo @0 \| up_hi @N1·64]` | up_lo←l3_up_lo；up_hi←l3_up_hi；flat `up_pair`(2N1 行 64B) 供 up_in Gather |
| `e0lo_in` | 2·N1·16 | `[Hp1,W1,32]` | pair Gather → add_e0lo |
| `c2_in` | 2·N1·16 | `[Hp1,W1,32]` | pair Gather → l2_e |
| `e0hi_in` | 2·N1·16 | `[Hp1,W1,32]` | pair Gather → add_e0hi |
| `c3_in` | 2·N1·16 | `[Hp1,W1,32]` | pair Gather → l3_e |
| `z3lo_in` | 2·N1·16 | `[Hp1,W1,32]` | pair Gather → add_z3lo |
| `z3hi_in` | 2·N1·16 | `[Hp1,W1,32]` | pair Gather → add_z3hi |
| `up_in` | 2·N1·64 | `[Hp1,W1,128]` | pair Gather → add_up |
| `up_sum` | N1·64 | `[Hp1,W1,64]` | add_up → d2s Gather (+ flat `up_sum_flat` 4N1 行 16B) |
| `m2_raw/m2_h/m2_r/m2_i` | N1·(64,128B,128B,64B) | — | l2_e→m2_raw→cast_m2→m2_h→m2_u(m2_i) (m2_r 未用) |
| `m3_raw/m3_h/m3_r/m3_i` | N1·(64,128B,128B,64B) | — | l3_e→…→m3_u(m3_i) (m3_r 未用) |
| `z3_lo`, `z3_hi` | N1·16 each | `[Hp1,W1,16]` | add_z3lo / add_z3hi 输出 → l3_up_lo / l3_up_hi |
| Hpad>0：`p1_hf`(Hp1·W1·32B), `p1_hv`(H1·W1·32B), `p1_hp`(未用), `zero_p1_q`(Hp1·W1·16B) | | 见 §4 pad 链 | `zero_` 前缀：runtime 分配时清零；Quantize 只写前 H1 行 |
| Hpad>0：`p2_hf`, `p2_hv`, `p2_hp`(未用), `zero_p2_q` | | 同上 | 同上 |

注：`m1_r/m2_r/m3_r/p1_hp/p2_hp` 目前是未被引用的预留 buffer（可省内存，不影响正确性）。

### Gather 索引公式

- **pair Gather**（通用，level L ∈ {0,1}，N = N0 或 N1）：data 是某 buffer 的 flat 行序列
  （2N 行，每行 `crow = C` 字节，前 N 行是 a 张量逐像素行，后 N 行是 b 张量逐像素行）；
  `idx[2t] = t`，`idx[2t+1] = N + t`（len=2N）；输出视图 `[H,W,2C]`。
  于是输出像素 t 的通道块 = `[a_t (C ch) | b_t (C ch)]`，等价 `concat_c(a,b)` 的一种
  channel-interleave 排列，恰好作为 1x1 conv-add 的输入通道排列。
- **d2s Gather**：data = `up_sum` flat（N1·4 行，每行 16B，行号 = pixel·4 + (dy·2+dx)，
  因为 `up_sum[y,x,(dy*2+dx)*16 + oc]` 在内存里就是 `up_sum_flat[(y*W1+x)*4 + (dy*2+dx)]` 行）；
  `idx` 长度 N0，对输出像素 `(h,w)`：
  ```
  h < H and w < W : idx[h*Wp0+w] = ((h>>1)*W1 + (w>>1))*4 + ((h&1)<<1) + (w&1)
  其他（超界行）  : idx = 0 (任意合法行；这些像素最终被输出拷贝丢弃)
  ```
  输出视图 `d2s [Hp0,Wp0,16]`，于是 `d2s[2y+dy, 2x+dx, oc] = up_sum[y,x,(dy*2+dx)*16+oc]`
  = `lite_ref.depth_to_space2` 的 DCR 语义。有效区 `(h<H,w<W)` 的行号一定在
  `[0,H1)×[0,W1)` 内，不读超界行。
- **pad 链 Gather**（仅 Hpad>0）：data = `p{k}_hf` flat `[Hp1·W1,16]` HALF（每行 32B），
  `idx = arange(H1*W1)`（len=H1·W1），输出 `p{k}_hv [H1,W1,16]` HALF。
- K 值规模（540x960）：pair Gather K=2N1=261120（c2/c3/e0lo/e0hi/z3lo/z3hi/up）、
  K=2N0=1044480（r_in/out_in）、d2s K=N0=522240、pad 链 K=H1·W1=129600。
  runtime 把 K>65536 的 Gather 按 65536 行/节点拆分执行（结果等价，设备已验证）。

## 3. 权重表

### 3.1 真实 conv（15 个，来自 `out/lite_weights.bin` / `xnnlc.read_litew1`）

blob 中权重布局：int8 `[OC, KH, KW, IC]` 连续（= lite_ref 的 `[OC,IC,KH,KW]` 做 transpose），
bias int32 `[OC]`（小端），按 4B 对齐追加在 blob 末尾；模型/运行时按
`[oc,kh,kw,ic]` 读取后转 `[oc,ic,kh,kw]`。`check_fg2_weights()` 校验 15 个真实 conv 的
W/bias 与 `lite_ref.load_weights()` 完全一致（含 `l1_d→lo/hi`、`l2_f/l3_f→lo/hi` 通道切分、
`l3_up_hi` bias=0）：

| conv name | 输入 → 输出 | ic→oc | k/s/p | shift | 权重来源 |
|---|---|---|---|---|---|
| `l1_c3` | x0 → h1 | 16→16 | 3x3 /1 /1 | 7 | l1_c3 |
| `l1_e` | h1 → m1_raw | 16→32 | 1x1 /1 /0 | 9 | l1_e |
| `l1_f` | m1_i → f1 | 32→16 | 1x1 /1 /0 | 6 | l1_f |
| `l1_d_lo` | r → d0_lo | 16→16 | 2x2 /2 /0 | 6 | l1_d 前 16 oc |
| `l1_d_hi` | r → d0_hi | 16→16 | 2x2 /2 /0 | 7 | l1_d 后 16 oc |
| `l2_c3` | d0_lo(pad链) → h2 | 16→16 | 3x3 /1 /1 | 8 | l2_c3 |
| `l2_e` | c2 → m2_raw | 32→64 | 1x1 /1 /0 | 8 | l2_e |
| `l2_f_lo` | m2_i → f2_lo | 64→16 | 1x1 /1 /0 | 6 | l2_f 前 16 oc |
| `l2_f_hi` | m2_i → f2_hi | 64→16 | 1x1 /1 /0 | 7 | l2_f 后 16 oc |
| `l3_c3` | e0_lo(pad链) → h3 | 16→16 | 3x3 /1 /1 | 8 | l3_c3 |
| `l3_e` | c3 → m3_raw | 32→64 | 1x1 /1 /0 | 7 | l3_e |
| `l3_f_lo` | m3_i → f3_lo | 64→16 | 1x1 /1 /0 | 6 | l3_f 前 16 oc |
| `l3_f_hi` | m3_i → f3_hi | 64→16 | 1x1 /1 /0 | 6 | l3_f 后 16 oc |
| `l3_up_lo` | z3_lo → up_lo | 16→64 | 1x1 /1 /0 | 8 | l3_up 前 16 ic（bias 全量） |
| `l3_up_hi` | z3_hi → up_hi | 16→64 | 1x1 /1 /0 | 8 | l3_up 后 16 ic（bias=0） |

### 3.2 合成 conv（Hpad=0 共 10 个 = 3 cast + 7 add；Hpad>0 共 12 个 = 5 cast + 7 add）

- **cast conv**（`cast_m1` 32ch、`cast_m2`/`cast_m3` 64ch；Hpad>0 另有 `cast_p1`/`cast_p2` 16ch）：
  1x1 恒等权重 `W[o,0,0,o]=1`，bias=0，shift=0，`out_dtype = HALF`。
- **add conv**（7 个）：1x1，`ic=2C, oc=C`，bias=0，块对角权重
  `W[o,0,0,o] = 2^ea`，`W[o,0,0,C+o] = 2^eb`，epilogue shift = `eo`：

| conv name | lite_ref 表达式 | pair 输入（a→前 C，b→后 C） | W | shift | acc 范围 |
|---|---|---|---|---|---|
| `add_r` | `add_q(f1,1,x0,0,1)` | `[f1 \| x0]` (`br`) | `[2I₁₆ \| 1I₁₆]` | 1 | ±384 |
| `add_e0lo` | `add_q(f2_lo,1,d0_lo,0,1)` | `[f2_lo \| d0_lo]` (`b_e0lo`) | `[2I₁₆ \| 1I₁₆]` | 1 | ±384 |
| `add_e0hi` | `add_q(f2_hi,1,d0_hi,0,1)` | `[d0_hi \| f2_hi]` (`b_c2e0hi+16N1`) | `[1I₁₆ \| 2I₁₆]` | 1 | ±384 |
| `add_z3lo` | `add_q(f3_lo,1,e0_lo,1,1)` | `[e0_lo \| f3_lo]` (`b_z3lo`) | `[2I₁₆ \| 2I₁₆]` | 1 | ±512 |
| `add_z3hi` | `add_q(f3_hi,0,e0_hi,1,0)` | `[e0_hi \| f3_hi]` (`b_c3z3hi+16N1`) | `[2I₁₆ \| 1I₁₆]` | 0 | ±384 |
| `add_up` | `add_q(up_lo,1,up_hi,1,1)` | `[up_lo \| up_hi]` (`b_up`) | `[2I₆₄ \| 2I₆₄]` | 1 | ±512 |
| `add_out` | `add_q(up_d2s,1,r,1,1)` | `[r \| d2s]` (`bout`) | `[2I₁₆ \| 2I₁₆]` | 1 | ±512 |

校验：`check_fg2_weights()` 对以上 7 个 add conv 检查 `kh=kw=1, ic=2*oc, bias=0`、权重严格为
块对角常数且 `wa,wb ∈ [1,127]`；8x12 上输出
`add_r [2,1] shift1`、`add_e0lo [2,1] shift1`、`add_e0hi [1,2] shift1`、`add_z3lo [2,2] shift1`、
`add_z3hi [2,1] shift0`、`add_up [2,2] shift1`、`add_out [2,2] shift1`，`mismatches=0`。
权重最大值 2（int8 安全）；acc 绝对值上界 512（int32 安全，无溢出）；实际 540x960 模拟统计
`max_add_acc=508, max_conv_acc=72700, add_wmax=2`。

## 4. 等价性证明（逐位）

约定 `RNE_k(x)` = 整数 x 除以 2^k 的 round-half-to-even（k≥0），
`clamp_i8` = 饱和到 [-128,127]；这与 `lite_ref.rne_div_pow2` 恒等（`lite_ref` 的
`(x + 2^(k-1) - 1 + ((x>>k)&1)) >> k` 即 RNE）。conv 的 int8 输出 epilogue 为
`clamp_i8(RNE_shift(Σ w·x + bias))`（int32 精确累加；shift 与 bias 由 xnnlSetConvDescriptor
的 per-channel scale/bias 设置，等价于纯右移 + bias；设备已在前序 conv 探针与本次 540x960
真机 5/5 中逐位验证，该输入下 RNE 恰好出现 6,691,854 个 half-way tie 仍一致）。

### 4.1 真实 conv
与 `lite_ref.conv2d_q` 相同公式，权重/bias 经 `check_fg2_weights` 逐一核对相等。唯一差别是
工作域：输入/输出画布是 `[Hp0,Wp0]` / `[Hp1,W1]`，按 §1 不变式，有效区不受画布 pad 行影响。

### 4.2 1x1 conv-add 实现 add_q（含 tie 分析）
`add_q(a,ea,b,eb,eo) = clamp_i8(RNE_{eo}(a·2^ea + b·2^eb))`（`lite_ref.rne_scaled_sum`，数学上
即 `RNE((a·2^ea+b·2^eb)/2^eo)`）。pair Gather 后 conv 输入为 `[a | b]`（每像素 2C 通道），块对角
权重给出 `acc_o = 2^ea·a_o + 2^eb·b_o`（bias=0），epilogue 做 `clamp_i8(RNE_{eo}(acc_o))`，
逐元素恒等。缩放全为 2 的整数幂且 `2^ea,2^eb ∈{1,2}` 在 int8 权重内；积累加为整数 int32，
没有浮点误差，tie（acc mod 2^eo == 2^(eo-1)）在 conv epilogue 中与 `lite_ref` 用同一 RNE 规则，
不产生 1 LSB 偏差（模拟中 540x960 经历 6.69M 个 tie 仍逐位一致）。

### 4.3 RELU（`cast conv + QUANT UINT8 + INT8 别名`）
输入 `x ∈ [-128,127]` int8。`cast` conv（1x1 恒等，shift=0）输出 HALF：
`(acc·2^0).astype(float16)`；所有 [-128,127] 整数在 fp16 中精确可表示（尾数 11 bit，精确到
±2048），故 HALF 值 = x 精确。随后 `Quantize(HALF→UINT8, scale=1.0, zp=0)` 设备语义
（ops-probe2 已探明）为 `clamp_u8(round_half_away(f32(x/1.0)) + 0)` = `clamp_u8(x)`：
- x ≥ 0 → x（0..127），uint8 0..127 比特串与 int8 0..127 相同；
- x < 0 → 0，作为 int8 解释也是 0。
因此把输出 buffer 重新视作 INT8 视图恰好是 `relu_q(x) = max(x,0)`，逐位相等。
（QUANT 的 scale=1 是 HALF 常量 0x3C00，zp 为 UINT8 0；输出张量在原 `zero_`/普通 buffer 上
别名成 INT8 视图给下一层 conv 用。）

### 4.4 底部 Hpad 行清零（pad 链，Hpad>0 仅 `l2_c3`/`l3_c3` 输入）
目标：把 level1 输入 `t [Hp1,W1,16]`（有效行 0..H1-1，底部 Hpad 行任意）变成
`t' = [t[0:H1] ; 0_{Hpad}]`。流程：
1. `cast_{p{k}}`：1x1 恒等 conv int8→HALF（精确表示每一整数，同 §4.3）输出 `hf [Hp1,W1,16]`；
2. Gather HALF：`idx=0..H1*W1-1`，crow=32B（16ch×2B），输出 `hv [H1,W1,16]` HALF（拷贝所有有效行）；
3. Quantize(HALF→INT8, scale=1, zp=0)：round_half_away(整数)=自身，clamp_i8 不触发，写回
   `zero_` 前缀 buffer 的前 H1 行视图（`[H1,W1,16]` 大小），输出 int8 与该整数逐位相等；
   buffer 在分配时已清零，底部 Hpad 行从未被写 → 保持全 0。
随后以 `[Hp1,W1,16]` 全视图作为 3x3 pad=1 conv 的输入。由 §1 证明，有效输出行与
`lite_ref` 在 `[H1,W1]` 画布上 pad=0 边界（即外部补零）的 3x3 conv 逐位相同；水平方向的
左右零边界由 conv 的 pad=1 完成（`W1` 方向不扩边）。

### 4.5 Gather 等价
- pair Gather：按行拷贝，`idx[2t]=t, idx[2t+1]=N+t`，data 行 `[a|b]`（各 N 行、每行 C 字节），
  输出 `[H,W,2C]` 像素 t 的 2C 通道恰是 `concat_c(a,b)[t]` 的通道排列（前 C 是 a，后 C 是 b），
  即 `concat_c` 的重排/拷贝版（无需真正做 split conv；后续 1x1 conv 在该排列上做块对角乘加）。
- d2s Gather：如 §2 公式，输出有效区每个 `(h,w)` 取 `up_sum[floor(h/2), floor(w/2)]` 的
  `((h&1)*2+(w&1))` 号 16 通道块，与 `lite_ref.depth_to_space2` 的 DCR 定义
  `channel c=(dy*2+dx)*16+oc → out[2y+dy,2x+dx,oc]` 完全相同。

### 4.6 与真实网络 27 op 的一一对应

| lite_ref op | XNNLFG2-G 实现 |
|---|---|
| 15 个 `conv2d_q` | 15 个真实 conv（含 `l1_d` 2x2 s2 拆 lo/hi，`l2_f/l3_f/l3_up` 按通道拆 lo/hi；拆分仅通道切片，不改变数学） |
| `relu_q` ×3（m1,m2,m3） | `cast` conv(HALF) + `QUANT` UINT8(scale1,zp0) + INT8 别名 = 2 ops/个 |
| `concat_c` ×2（c2=h2‖d0_hi，c3=h3‖e0_hi） | pair Gather → `*_in [H,W,32]`（后续 `l2_e`/`l3_e` 原 32 通道权重直接吃拼好的通道顺序，无需改权重） |
| `add_q` ×7（r, e0_lo, e0_hi, z3_lo, z3_hi, up_sum, out） | 每个 = pair Gather（若输入不在同一 buffer 则先经各自 buffer 布局）+ 1x1 block-diag conv-add |
| `depth_to_space2` ×1 | d2s Gather（1 个 Gather，idx 见 §2） |
| 输出 out | add_out conv → `out [Hp0,Wp0,16]`，host 拷有效区 |

对照 `lite_ref.run_lite` 的语句顺序：`l1_c3→l1_e→relu(m1)→l1_f→add_r→l1_d_lo/hi→l2_c3→
concat(c2)→l2_e→relu(m2)→l2_f_lo/hi→add_e0lo/hi→l3_c3→concat(c3)→l3_e→relu(m3)→
l3_f_lo/hi→add_z3lo/z3hi→l3_up_lo/hi→add_up→d2s→add_out`，与 §5 表中依赖顺序完全一致。

## 5. 完整逐 op 映射表（270x480，Hpad=1，44 ops）

以下 `bN` 为 buffer 名（与 §2 对应）；offset 省略时见 §2。括号内是参数量：
conv: `ic→oc k×k s p shift out_dtype`；gather: `crow`（每行字节）、`K`（idx 行数）、idx 张量。
Hpad=0（38 ops）删去表中 **#10–12 与 #24–26**（cast_p1/p1_hv/p1_qv、cast_p2/p2_hv/p2_qv），并把
#13 `l2_c3` 输入改为 `d0_lo [H1,W1,16]`、#27→#21 `l3_c3` 输入改为 `e0_lo [H1,W1,16]`（其余 op
顺序与参数不变，序号前移 6）。该表即 `tools/mlvenv/bin/python tools/npu/fullgraph_model.py
--fg2-table 270x480` 的机器可读输出版本（略去权重 blob 偏移等字节级细节，可由该命令再生成）。

| # | op | kernel / name | 输入 view → 输出 view | 参数 |
|---|---|---|---|---|
| 1 | CONV | l1_c3 | x0[272×480×16]@br+2088960 → h1[272×480×16]@h1+0 | ic16→oc16, k3, s1, p1, shift7, i8, 学得 W/b |
| 2 | CONV | l1_e | h1 → m1_raw[272×480×32]@m1_raw | ic16→32, k1, s1, p0, shift9, i8, 学得 |
| 3 | CONV | cast_m1 | m1_raw → m1_h[272×480×32]@m1_h | ic32→32, k1, shift0, **out=HALF**, W=I₃₂, b=0 |
| 4 | QUANT | m1_u←m1_h | m1_h(HALF) → m1_u[272×480×32]@m1_i (UINT8) | scale=1(zp=0), axis3, group1, prec0, HALF→**UINT8**；m1_i 为同址 INT8 别名 |
| 5 | CONV | l1_f | m1_i[272×480×32] → f1[272×480×16]@br+0 | ic32→16, k1, shift6, i8, 学得 |
| 6 | GATHER | r_in←r_pair | r_pair(flat br+0, 2N0 行 16B) → r_in[272×480×32]@r_in | idx_pair_L0(len 2N0=261120), crow=16B, i8 |
| 7 | CONV | add_r | r_in → r[272×480×16]@bout+0 | ic32→16, k1, shift1, i8, W=[2I₁₆\|1I₁₆], b=0；=add_q(f1,1,x0,0,1) |
| 8 | CONV | l1_d_lo | r → d0_lo[136×240×16]@b_e0lo+522240 | ic16→16, k2, s2, p0, shift6, i8, 学得(前16oc) |
| 9 | CONV | l1_d_hi | r → d0_hi[136×240×16]@b_c2e0hi+522240 | ic16→16, k2, s2, p0, shift7, i8, 学得(后16oc) |
| 10 | CONV | cast_p1 | d0_lo → p1_hf[136×240×16]@p1_hf | ic16→16, k1, shift0, **out=HALF**, W=I₁₆, b=0 (Hpad>0 only) |
| 11 | GATHER | p1_hv←p1_dfull | p1_dfull(flat p1_hf, 32640 行 32B) → p1_hv[135×240×16]@p1_hv | idx_p1_rows=0..32399 (K=32400=H1·W1), crow=32B, HALF |
| 12 | QUANT | p1_qv←p1_hv | p1_hv(HALF) → p1_qv[135×240×16]@**zero_p1_q** (INT8) | scale=1,zp=0, HALF→INT8；只写前 H1 行；底部 Hpad 行保持 0；p1_qi[136×240×16] 为同址别名 |
| 13 | CONV | l2_c3 | p1_qi[136×240×16]@zero_p1_q → h2[136×240×16]@b_c2e0hi+0 | ic16→16, k3, s1, p1, shift8, i8, 学得 |
| 14 | GATHER | c2←c2_pair | c2_pair(flat b_c2e0hi+0, 2N1 行 16B = [h2\|d0_hi]) → c2_in[136×240×32]@c2_in | idx_pair_L1(len 2N1=65280), crow=16B, i8 |
| 15 | CONV | l2_e | c2 → m2_raw[136×240×64]@m2_raw | ic32→64, k1, shift8, i8, 学得（权重原样吃 [h2\|d0_hi] 通道序） |
| 16 | CONV | cast_m2 | m2_raw → m2_h[136×240×64]@m2_h | ic64→64, k1, shift0, **HALF**, W=I₆₄, b=0 |
| 17 | QUANT | m2_u←m2_h | m2_h → m2_u[136×240×64]@m2_i (UINT8) | scale=1,zp=0, HALF→UINT8；m2_i 同址 INT8 别名 |
| 18 | CONV | l2_f_lo | m2_i → f2_lo[136×240×16]@b_e0lo+0 | ic64→16, k1, shift6, i8, 学得 |
| 19 | CONV | l2_f_hi | m2_i → f2_hi[136×240×16]@b_c2e0hi+1044480 | ic64→16, k1, shift7, i8, 学得 |
| 20 | GATHER | e0lo_in←e0lo_pair | e0lo_pair(flat b_e0lo+0, 2N1 行 16B = [f2_lo\|d0_lo]) → e0lo_in[136×240×32]@e0lo_in | idx_pair_L1, crow=16B |
| 21 | CONV | add_e0lo | e0lo_in → e0_lo[136×240×16]@b_z3lo+0 | ic32→16, k1, shift1, W=[2I₁₆\|1I₁₆], b=0；=add_q(f2_lo,1,d0_lo,0,1) |
| 22 | GATHER | e0hi_in←e0hi_pair | e0hi_pair(flat b_c2e0hi+522240, 2N1 行 16B = [d0_hi\|f2_hi]) → e0hi_in[136×240×32]@e0hi_in | idx_pair_L1, crow=16B |
| 23 | CONV | add_e0hi | e0hi_in → e0_hi[136×240×16]@b_c3z3hi+522240 | ic32→16, k1, shift1, W=[1I₁₆\|2I₁₆], b=0；=add_q(f2_hi,1,d0_hi,0,1) |
| 24 | CONV | cast_p2 | e0_lo → p2_hf[136×240×16]@p2_hf | ic16→16, k1, shift0, **HALF**, W=I₁₆, b=0 (Hpad>0 only) |
| 25 | GATHER | p2_hv←p2_dfull | p2_dfull(flat p2_hf, 32640 行 32B) → p2_hv[135×240×16]@p2_hv | idx_p2_rows=0..32399 (K=32400), crow=32B, HALF |
| 26 | QUANT | p2_qv←p2_hv | p2_hv → p2_qv[135×240×16]@**zero_p2_q** (INT8) | scale=1,zp=0, HALF→INT8；底部 Hpad 行保持 0；p2_qi[136×240×16] 别名 |
| 27 | CONV | l3_c3 | p2_qi[136×240×16]@zero_p2_q → h3[136×240×16]@b_c3z3hi+0 | ic16→16, k3, s1, p1, shift8, i8, 学得 |
| 28 | GATHER | c3←c3_pair | c3_pair(flat b_c3z3hi+0, 2N1 行 16B = [h3\|e0_hi]) → c3_in[136×240×32]@c3_in | idx_pair_L1, crow=16B |
| 29 | CONV | l3_e | c3 → m3_raw[136×240×64]@m3_raw | ic32→64, k1, shift7, i8, 学得 |
| 30 | CONV | cast_m3 | m3_raw → m3_h[136×240×64]@m3_h | ic64→64, k1, shift0, **HALF**, W=I₆₄, b=0 |
| 31 | QUANT | m3_u←m3_h | m3_h → m3_u[136×240×64]@m3_i (UINT8) | scale=1,zp=0, HALF→UINT8；m3_i 别名 |
| 32 | CONV | l3_f_lo | m3_i → f3_lo[136×240×16]@b_z3lo+522240 | ic64→16, k1, shift6, i8, 学得 |
| 33 | CONV | l3_f_hi | m3_i → f3_hi[136×240×16]@b_c3z3hi+1044480 | ic64→16, k1, shift6, i8, 学得 |
| 34 | GATHER | z3lo_in←z3lo_pair | z3lo_pair(flat b_z3lo+0, 2N1 行 16B = [e0_lo\|f3_lo]) → z3lo_in[136×240×32]@z3lo_in | idx_pair_L1, crow=16B |
| 35 | CONV | add_z3lo | z3lo_in → z3_lo[136×240×16]@z3_lo | ic32→16, k1, shift1, W=[2I₁₆\|2I₁₆], b=0；=add_q(f3_lo,1,e0_lo,1,1) |
| 36 | GATHER | z3hi_in←z3hi_pair | z3hi_pair(flat b_c3z3hi+522240, 2N1 行 16B = [e0_hi\|f3_hi]) → z3hi_in[136×240×32]@z3hi_in | idx_pair_L1, crow=16B |
| 37 | CONV | add_z3hi | z3hi_in → z3_hi[136×240×16]@z3_hi | ic32→16, k1, shift0, W=[2I₁₆\|1I₁₆], b=0；=add_q(f3_hi,0,e0_hi,1,0) |
| 38 | CONV | l3_up_lo | z3_lo → up_lo[136×240×64]@b_up+0 | ic16→64, k1, shift8, i8, 学得(前16ic, 带 bias) |
| 39 | CONV | l3_up_hi | z3_hi → up_hi[136×240×64]@b_up+1044480 | ic16→64, k1, shift8, i8, 学得(后16ic, bias=0) |
| 40 | GATHER | up_in←up_pair | up_pair(flat b_up+0, 2N1 行 64B = [up_lo\|up_hi]) → up_in[136×240×128]@up_in | idx_pair_L1, crow=64B, i8 |
| 41 | CONV | add_up | up_in → up_sum[136×240×64]@up_sum | ic128→64, k1, shift1, W=[2I₆₄\|2I₆₄], b=0；=add_q(up_lo,1,up_hi,1,1) |
| 42 | GATHER | d2s←up_sum_flat | up_sum_flat(flat up_sum, 4N1=130560 行 16B) → d2s[272×480×16]@bout+2088960 | idx_d2s(len N0=130560), crow=16B, i8 |
| 43 | GATHER | out_in←out_pair | out_pair(flat bout+0, 2N0 行 16B = [r\|d2s]) → out_in[272×480×32]@out_in | idx_pair_L0(len 2N0=261120), crow=16B |
| 44 | CONV | add_out | out_in → out[272×480×16]@out | ic32→16, k1, shift1, W=[2I₁₆\|2I₁₆], b=0；=add_q(up_d2s,1,r,1,1) |

op 计数：`Hpad>0` = CONV 27（15 真实 + 5 cast + 7 add）+ GATHER 12 + QUANT 5 = **44**；
`Hpad=0` = CONV 25（15 真实 + 3 cast + 7 add）+ GATHER 10 + QUANT 3 = **38**。
（无 ACT、无 PAD；`fullgraph_model.py` 仍兼容旧 ACT/PAD 路线，但当前编译器不产生。）

## 6. 验收证据（模拟器 vs 当前 `lite_ref.run_lite`）

命令：

```
tools/mlvenv/bin/python tools/npu/fullgraph_model.py --fg2 --fg2-stress
tools/mlvenv/bin/python tools/npu/fullgraph_model.py --fg2-table 270x480   # 任意 HxW
```

`fullgraph_model.py --fg2` 流程：加载/编译 live `xnnlc_fg2.compile_lite` → 校验 blob 中真实/
合成 conv 权重 → 设备精确语义解释执行（int32 整数累加 + RNE；CONV HALF 输出/QUANT/ACT/
GATHER/PAD 语义与真机探针结论一致）→ 与 `ref.run_lite(x, Wt)` 逐字节比较。

### 6.1 固定用例（`make_input(H,W,seed=0,amp=48)`；gold = 当前 `lite_ref.run_lite`）

| 用例 | gold md5 | model md5 | ndiff | ops (CONV/GATHER/QUANT) |
|---|---|---|---|---|
| 8x12 | e81e7c8f6192b756ede2b28e39fb42a4 | e81e7c8f6192b756ede2b28e39fb42a4 | 0 | 38 (25/10/3) |
| 16x16 | a4f89a922ff727571a4e28caec97159e | 同 | 0 | 38 (25/10/3) |
| 64x40 | 32b258bdacd0fffb7066278b47fd3af3 | 同 | 0 | 38 (25/10/3) |
| 540x960 | 98eb12b1c07c7a5e3be17553a3882127 | 同 | 0 | 44 (27/12/5) |
| 270x480 | 72fa9d99d89115b7e33217e581a83486 | 同 | 0 | 44 (27/12/5) |
| 8x10 | ae3cf2f63139a556ea7d5887f5d803d6 | 同 | 0 | 38 (25/10/3) |
| 14x14 | d4fd36b8ab3aedf06c92c728ce5e968a | 同 | 0 | 44 (27/12/5) |
| 12x10 | dfdf8d20d2f214668b3151980f8564d9 | 同 | 0 | 44 (27/12/5) |
| 10x10 | b9f7e8c502e59c53ad170c72e78e1d9b | 同 | 0 | 44 (27/12/5) |
| 6x6 | 6d9595963b293a286e9ab9f51942165d | 同 | 0 | 44 (27/12/5) |
| 18x12 | f42ec499ec9c8a61cf8e1d4e9dd1c788 | 同 | 0 | 44 (27/12/5) |
| 32x24 | 6316c2561142b02cdded3bd5d84e55e9 | 同 | 0 | 38 (25/10/3) |

其中 8x12/16x16/64x40/540x960 的 golden 文件 `out/lite_out_*.bin` 与当前 `run_lite` 一致
（golden_bin=same）；270x480、8x10 等由 `run_lite` 现场重算（`lite_ref_*.bin` 曾确认与当前
`run_lite` 一致，但以现场计算为准）。540x960 模拟统计：
`max_conv_acc=72700, max_add_acc=508, add_wmax=2, RNE_ties=6691854, max_idx=1044479`。
540x960 `--fg2` 全程（含 golden 重算、模型与截断检查）约 15 s。

### 6.2 压测（14 组，全部 ndiff=0）

| 用例 | seed/amp 或极值 | md5 |
|---|---|---|
| 64x40 s1 a127 | | e2b6a44ca64623c27195823add50cc1f |
| 64x40 s2 a127 | | 470b880de5ba3c7261d167f4c56bc605 |
| 64x40 s3 a127 | | 0cac132e170fc467390b9dc013bc166a |
| 64x40 s4 a64 | | c1228fbe6ecf80b7ca0d779f43682f78 |
| 64x40 s5 a1 | | ba682b515a095a8e09005a4c7b2e58ed |
| 64x40 s6 a127 | | a50b5d04b36adf86148693d325f37dbd |
| 8x10 s1 a127 | | 44028c6b3bc07d02efa9613d1afdaecf |
| 8x10 s2 a127 | | da5413abb557411fa8299aa0e20a175f |
| 8x10 s3 a127 | | 1f50c4f3bfaa49a84c5a63eb97a44dee |
| 8x10 all-127 | | 5fe46715a5dbeea9c0b124f36e855fa2 |
| 8x10 all--128 | | 49a0d79aa7516eadd38573cd70d493fc |
| 64x40 all-127 | | 2e30eeb857c88b29f3a6d5750dfec2da |
| 64x40 all--128 | | ece6e593c38f83938c265f5dc842471c |
| 270x480 s1 a127 | | 58c96b28c08d9eb9f4a29949f0fbbc26 |
| SUMMARY | **ALL BIT-EXACT**（rc=0） | |

### 6.3 真机验证（Lead，18:56）

8x12、16x16、64x40、270x480(Hp0=272) md5 全等于当前 `lite_ref.run_lite`；540x960 md5
`98eb12b1c07c7a5e3be17553a3882127` 连续 5/5；run 89–90 ms（CU2P2）；整网单子图、无 CPU glue、
15 conv 全在 NPU（+ 其余 32 个 op 同图）。实测中 ACT(HALF) 大形状挂死改走 UINT8 Quantize-
RELU 路线、Pad 改 `zero_` 预清零、Gather 大 K 自动 chunk，均与本文件方案对应。

## 7. 运行时（XNNLFG2）原语依赖清单

1. **CONV**（i8 in，权重 int8 布局 `[OC,KH,KW,IC]`，bias int32 per-channel，shift∈[0,9]）：
   - 输出 INT8（真实 conv、1x1 add conv）；输出 HALF（cast conv；shift=0）。
   - k∈{1,2,3} 方核（本图 1x1/2x2/3x3），stride∈{1,2}，pad∈{0,1}；C 为 16 的倍数；输入 H 是
     4 的倍数。
   - 语义：`out = clamp_i8(RNE((Σ w·x + b)/2^shift))`（i8 路径）或
     `(Σ w·x + b)/2^shift`（HALF 路径）。
2. **QUANT**（HALF in，INT8 或 UINT8 out，scale=1.0(HALF)，zp=0，axis=3，group=1，prec=0）：
   `clamp_out(round_half_away(f32(x)/1.0) + 0)`；输出张量是 buffer 上一个视图，可只覆盖部分
   行（pad 链只写前 H1 行），其余字节保持分配时的清零状态。
3. **GATHER**（axis=0 行拷贝，int8 或 HALF；`crow`（每行字节）= 16/32/64；idx int32，
   K=len(idx)）：`out[k,:] = data[idx[k],:]`；K>65536 由 runtime 自动拆 65536 行/节点 chunk；
   data 是 buffer 起点/偏移决定的 flat 行视图（不要求额外拷贝）。
4. **Buffer/view 别名 + 分配清零**：同一 buffer 上按 offset/64B 对齐建多个形状/类型视图
   （int8 与 uint8 同址别名、flat 与 NHWC 同址、`[a|b]` 分段视图）；`zero_*` 命名 buffer（或
   全部 buffer）分配时清零。
5. **Host 侧**：输入 `x0 [H,W,16]` → 零填充拷贝进 `[Hp0,Wp0,16]` 视图；输出从
   `[Hp0,Wp0,16]` 拷贝有效 `[H,W,16]` 区。

不再需要：ScatterNd、Pad、ACT、Matmul+ew、Concat、Transpose、kernel-node add、floating
双精度/CPU 后处理。全部 44（或 38）个 op 在同一张 NPU 子图内执行。

## 8. 备注 / 待办

- `out/xfg2/` 旧 `.json/.xfg2` 产物为 18:44–18:47 旧 ACT/PAD 路线，已被清理；`--fg2` 的
  artifact 交叉检查只在存在时运行（当前不存在，仅跑 live 编译 + 解释器）。
- 未用预留 buffer：`m1_r`(N0·64B)、`m2_r`/`m3_r`(各 N1·128B)、`p1_hp`/`p2_hp`(各
  Hp1·W1·32B)，540x960 下合计 75,202,560 B（≈71.7 MiB）可删，不影响 bit-exact。
- `fullgraph_model.py` 的 FG2 解释器同时保留旧 ACT/PAD 语义，便于对拍历史 `.xfg2` 产物；
  新编译器不产生这两类 op。
- 后续泛化到 FSR 4.0.2 / frameloop：本方案只依赖 XNNLFG2 的 5 类 op（CONV/QUANT/GATHER/
  view 别名/清零），新网络只需换拓扑与权重即可复用同一解释器/编译器骨架。
