# FSR4 4.0.2 Stage 2: CT2D 上采样/转置卷积的图编译器离线图与 stock 原语映射

> 子任务 task-12（kc-conv，2026-12-18）。目标：用已接入图编译器的 stock 原语
> （conv/gather/dense/tile/elem/stock_quant/phase_int_f16）在 **numpy interpret 离线图**
> 上跑通 FSR4 p9/p11/p13 的 CT2D（2x2 上采样）及 64x40、320x240 两种输入形状，
> 对齐 `notes/xmnpu-fsr402-approx.md` 的 primary 近似与 `fsr4_ref` 精确参考。
> 新代码：`tools/xmnpu_fsr402_ct2d_e2e.py`、`tools/test_xmnpu_fsr402_ct2d.py`；
> 证据：`artifacts/xmnpu/fsr402_ct2d_e2e/results.json`。

## 1. 结论摘要

| pass | 形状 64x40 / 320x240 | 图节点 | 主路线（B2） | vs approx primary | vs exact ref |
|---|---|---|---|---|---|
| p9 CT2D (FNB, 2 路 grouped scale) | body out [H2,W2,64] → out [2H2,2W2,32] | 10 / 10*2块 | 单 1x1 f16 conv OC=4*32=128 + gather 交错 + f32 epilogue | **0 / 0**（212480B 全等） | 31/5120 (0.61%) max 1 LSB；320x240 844/153600 (0.55%) max 1 |
| p11 CT2D (FNB, 单 scale) | [H2,W2,32] → [2H2,2W2,16] | 10 / 10*3块 | 同 B2；OC=64 | **0 / 0** | 48/10240 (0.47%) max 1；320x240 1444/307200 (0.47%) max 1 |
| p13 CT2D (CNB, i8→f16) | [H2,W2,16] → [2H2,2W2,8] | 7 / 40块 | 同 B2；OC=32 + `dense_f16_f32`→`elem_affine_f32`→`dense_f32_f16`→`tile_add_f16`（task-16） | **0 / 0**（task-16；旧 f16 标量乘/加基线 7.77%/7.63%） | 8537/20480 (41.68%) max 0.015625；320x240 257309/614400 (41.88%) max 0.015625；真机见 §9 |

- p9/p11 图路线与 approx primary **逐字节一致**（64x40 + 320x240）。p9/p11 图 vs 精确 reference 的残差是 approx 路线本身 f16 相位舍入造成的（与 `primary_vs_exact` 完全相同的 mismatch 数），不是图语义错误。
- p13（task-16 更新，见 §9）：原图路线（`tile_mul_f16` + `tile_add_f16`）与 primary 有 7.7%/7.6% 1-ULP 差异，根因是缺 `dense_f32_f16`（标量 `cnb_scale=0.1292647719` 被舍入为 f16 `0x30C3` 且乘法在 f16 域）。task-16 已补 `dense_f32_f16` 稠密原语并把 p13 epilogue 改为 `dense_f16_f32 → elem_affine_f32(ka=cnb_scale,kb=0) → dense_f32_f16 → tile_add_f16(bias16)`：**离线图 vs primary 两形状 0 差异**（与 p9/p11 相同）；图 vs exact 的 41.7–41.9% 是 primary f16 相位累加近似本身。真机 vs primary 剩 1.35%/1.22%（max 1–2 ULP），已归因于 stock f16 相位 conv 的 1-ULP（§9.3）。
- 相位顺序/布局验证通过：B2 的 conv 输出 `[H2,W2,4,Cout]`（g=py*2+px）经 gather 交错得到的 `[2H2,2W2,Cout]` f16 中间结果，与 host 重排出的 `[4,H2,W2,Cout]` 经 `phase_int_f16` 输出 **逐元素完全一致**（p9/p11/p13 64x40 均 0 mismatch；见 §5）。`phase_deint_f16`/`phase_int_f16` 的单测也精确。
- 全分辨率 320x240 无需 phase_int：p9/p11/p13 的 B2 图按列分块（每块 `Wc<=32`，gather K=2Wc≤64，**列切片在 conv 之前**，使 conv 每块 `p5+p6=368640 < 0x80000`）输出与单块图基本等价（`--local-only`：p11/p13 全等，p9 1/153600 1-LSB；`--verify` 真机 PASS，见 §7）。task-16 起图编译器对 f16 conv 加了 `p5+p6<0x80000` guard；320x240 的 p11/p13 单块图会被 guard 拒绝，`evaluate_shape` 自动改用列分块计划（p9 单块 `p5+p6=491520<0x80000` 合法，离线保留单块；设备仍走分块）。
- **真机已验证 PASS**（08:29–08:35 基线；task-16 重跑结果见 §9，设备 root，`su` uid=0 ksu；flock 串行）：
  - 64x40 三 pass 全部跑通：p9 device vs host `1/5120` (0.02%, max 1 LSB)，vs primary `1/5120` (max1)，vs exact `30/5120` (0.59%, max1)；p11 vs host `1/10240` (0.01%)，vs primary `1/10240`，vs exact `49/10240` (0.48%)；p13 vs host `275/20480` (1.34%, max 0.0078125)，vs primary `1835/20480` (8.96%, max 0.0078125)，vs exact `8577/20480` (41.88%, max 0.015625)。
  - 320x240 列分块三 pass 全部跑通：p9 device vs host `29/153600` (0.019%, max 1 LSB)，vs primary `28/153600` (0.018%)，vs exact `848/153600` (0.55%)；p11 vs host `68/307200` (0.022%)，vs primary `68/307200`，vs exact `1444/307200` (0.47%)；p13 vs host `7446/614400` (1.21%, max 0.015625)，vs primary `53436/614400` (8.70%, max 0.015625)，vs exact `259931/614400` (42.31%, max 0.015625)。全部 max_abs 1 LSB（i8）/≤0.015625（f16）→ 真机与 interpret 一致，无数据流/相位错误。
  - 修复项：设备目录需同时 push `demo_add_f16_mul.elf`（p13 `tile_mul_f16`）与 `demo_add_f16_add.elf`；chunked 图原先先全量 conv 再列切，导致 320x240 全量 conv 输出被 stock 尺寸限制破坏（如 p9 co 153600 f16 中 62900 不等，p11/p13 更严重），改为**先 gather 切 body 列再做块内 conv**（§6）后全部 PASS。

## 2. 模型与 pass 配置（精确值）

`tools/fsr4/model.json`，`fsr4_ref` 逻辑输入 `x [H,W,7]` f16（H=2*p0.H2=2*p9.H2? 见下），p0..p13 链：

- p0: `conv2d_k2s2b_fp16`：in f16 [1920,1080,7] → out i8 [960,540,16]，out_scale `0.012475206516683102`。
- p3/p6: `conv2d_k2s2b_quantized_output`（2x2 stride2，per-half-group output scale）。
- p9: `fasternet_block_ct2d_add`（FNB）：
  - inputs：body 输入（上一步 FNB 输出 `pass08`，i8 [H2,W2,64]）；skip = encoder3（`pass06`/`pass?`；实际脚本按 `manifest` skip 规格取 `z['pass%02d'%producer]`），i8 [2H2,2W2,32]。
  - scalars：`fnbOutputScale=0.02685534581542015`，`quantOutputScale0=0.02135251834988594`，`quantOutputScale1=0.028955304995179176`；`skip_scale=0.017254404723644257`。
  - L0 分组卷积 groups=2（16→32），L1 1x1 32→16? 等价 FNB body；L2 1x1 + residual；L3 CT2D i8→i8。
- p11: `fasternet_block_ct2d_add`：body in i8 [H2,W2,32]；skip i8 [2H2,2W2,16] scale `0.021448098123073578`；`fnbOutputScale=0.026322178542613983`；单一 `quantOutputScale=0.024364154785871506`。L3 CT2D `[2,2,16,32]` raw `[ky][kx][cout][cin]`，w_scale `0.0028482277411967516`，bias f16[16]。
- p13: `convnext_block_ct2d`：body in i8 [H2,W2,16]；`cnbOutputScale=0.12926477193832397`（= input scale）；L3 CT2D i8→f16：w raw `[2,2,8,16]`，w_scale `0.00706574646756053`，bias f16[8]；out f16 [2H2,2W2,8]，公式 `out = f16(acc_f32*cnb_scale*w_scale? 见 fsr4_ref)`。
- 16 位原始权重文件：`tools/fsr4/tests/...` / `artifacts` 由 `xmnpu_fsr402_manifest.py` 提取（`weights` 原始字节 + shape 元数据）；脚本直接调用 `fsr4_ref` 读取层参数，不手工重排权重。
- CT2D 通用公式（primary 近似）：`out[2y+py,2x+px,f] = (sum_c x[y,x,c] * W[f,c,py,px]) * (x_scale * w_scale) [+ bias[f]]`，再按 output scale 量化到 i8 或 cast f16；`W` raw 布局 `[ky][kx][cout][cin]`（`fsr4_ref._conv2d_transpose_int32`/approx `_ct2d_phases` 为权威）。

body 形状（修正后；此前一度把 pass12 当 body 输出导致形状错）：

| pass | 64x40: body in → out | 320x240: body in → out | gather K=2W2 (64x40 / 320x240) |
|---|---|---|---|
| p9 | (5,8,64) → (10,16,32) | (30,40,64) → (60,80,32) | 16 / 80 |
| p11 | (10,16,32) → (20,32,16) | (60,80,32) → (120,160,16) | 32 / 160 |
| p13 | (20,32,16) → (40,64,8) | (120,160,16) → (240,320,8) | 64 / 320 |

## 3. 图结构（B2：单 1x1 f16 conv + gather 交错）

### 3.1 p9 / p11（10 节点/块）
1. `dense_s8_f16`：body i8 → f16（L 元素，stock dense cvt）。
2. `conv`（stock convSplitHW f16，1x1，C=body C，OC=4*Cout，pad=0，权重堆叠 `oc = g*Cout + f`，`g=py*2+px`，权重按 conv ABI 重排为 f16 `[KH][KW][OC][C]`；不缩放、raw x f16 值）。
3. `gather`：`dims=[H2,W2,4*Cout]`，axis=1，K=2*W2，`dtype=f16`；将 conv 输出 `[H2,W2,4,Cout]`（视为 `[H2, 2W2, 2Cout]` 的 3D 视图）交错成输出 `[H2,2W2,2Cout]`，线性重解释为 `[2H2,2W2,Cout]`。
   - 索引 `idx[j] = (j % W2)*2 + (j // W2)`（j=0..2W2-1），即 `slice(2*x2+ky)` 的 `ky=0` 全部 x2 后接 `ky=1` 全部 x2；每 slice 的 2*Cout 内层是 `(kx, f)`。
   - 此公式对 K≤64 的 64x40 单块有效；320x240 K>64 用 §6 列分块。
4. `dense_f16_f32`：交错 f16 → f32（L 元素）。
5. `dense_s8_f32`：skip i8 → f32。
6. `elem_affine_f32` ×3：严格按 primary 左结合顺序：
   - `t1 = inter * fnb_scale`（标量 `fnbOutputScale`）；
   - `t2 = t1 + bias_rep`（bias[x] = bias_f16[x] 按 Cout 重复；f32 值）；
   - `v = t2 + skip * skip_scale`（skip f32 × 标量 `skip_scale`，加）。
7. p9 两路 grouped scale：**一次** `elem_mul_f32(v, inv_rep)`，`inv_rep` 按通道重复 `1/q0`（前 16 通道）与 `1/q1`（后 16 通道）；p11 单 scale：`elem_affine_f32(v, ka=1/scale, kb=0)`。
8. `stock_quant_f32_i8`：`scale=1.0, zp=0, scale_dtype=f32`（RNE 饱和）；p9 每半组各一次 `stock_quant_f32_i8`（两块输出拼回 `[2H2,2W2,32]`）；p11 单次。

### 3.2 p13（7 节点/块；task-16 起）
1. `dense_s8_f16`（body i8 → f16）。
2. `conv` 1x1 f16，C=16 → OC=4*8=32（堆叠 g），权重 f16 `[1][1][32][16]`（不预乘）。
3. `gather` f16 K=2*W2 交错（同 §3.1）。
4. `dense_f16_f32`：`inter` f16 卷积结果转 f32（`inter32`，len=2H2*2W2*Cout）。
5. `elem_affine_f32`：`scaled32 = inter32 * cnb_scale + 0`（标量 `ka=float(cnb_scale)`，kb/bias=0；`elem_affine_f32` 单输入+标量自动生成 per-graph `elem_<md5>.elf`；等价 primary 的 `out_arr.astype(f32)*cnb_scale`）。
6. `dense_f32_f16`：f32→f16 RNE（`a16`；一次 cast，对应 primary `(out_arr*cnb_scale).astype(f16)`）。
7. `tile_add_f16`：`a16 + bias16`（f16 加法，初 epilogue 完全一致）；输出 `y`/`out_0..N`。
- 旧实现（task-12 基线，已替换）：`tile_mul_f16(inter, f16(cnb_scale))` + `tile_add_f16(bias16)`；因标量舍入 f16 与 f16 域乘法，vs primary 7.77%/7.63% 1-ULP。`prescaled`（host 预乘权重）更差，弃用。
- **dense_f32_f16 已存在**（task-16，`tools/xmnpu_kernels_dense.py` 的 `DenseF32ToF16Kernel`，`dense_cvt.elf`），本路线与 primary p13 两形状 0 差异（见 §9）。

### 3.3 p9/p11/p13 图节点清单
`GC.compile_graph(ir)` 支持 ops：`dense_s8_f16`、`dense_f16_f32`、`dense_f32_f16`、`dense_s8_f32`、`conv`、`gather`、`tile_mul_f16`、`tile_add_f16`、`elem_*`、`stock_quant_f32_i8`、`phase_int_f16`、`phase_deint_f16`。每 shape/pass 节点数记录在 results.json `passes[pNN]["nodes"]`（task-16 后 64x40：p9=10, p11=10, p13=7；320x240：p9=10 单块 interpret / 设备分块 20，p11=33 分块，p13=40 分块）。

## 4. 离线结果与误差归因

所有比较均为 `xmnpu_fsr402_ct2d_e2e.py --local-only --shape both` 的 numpy interpret 结果（`GC.interpret`，f32 参考实现）。指标定义：i8 用 `mismatch/mismatch_pct/max_abs_lsb/mae_lsb`；f16 用 `value_mismatch/value_mismatch_pct/max_abs/mae/rmse/psnr_db`；`graph_vs_exact` 对比 npz `pass09/11/13`，`primary_vs_exact` 对比 `notes/xmnpu-fsr402-approx.md` primary 近似模型。

### 64x40
| pass | nodes K | graph vs primary | graph vs exact | primary vs exact |
|---|---|---|---|---|
| p09 | 10 / 16 | 0/5120 (0.00%) max 0 | 31/5120 (0.61%) max 1 LSB | 31 (0.61%) max 1 |
| p11 | 10 / 32 | 0/10240 (0.00%) max 0 | 48/10240 (0.47%) max 1 LSB | 48 (0.47%) max 1 |
| p13 | 7 / 64 | **0/20480 (0.00%) max 0**（task-16；旧 f16 标量乘基线 1591/20480） | 8537/20480 (41.68%) max 0.015625 | 8537/20480 (41.68%) max 0.015625 |

### 320x240
| pass | nodes / chunks Kmax | graph vs primary | graph vs exact | primary vs exact |
|---|---|---|---|---|
| p09 | 10 单块 interpret（设备列分块 2 块 Kmax 64；单块 gather K=80 只用于 interpret） | 0/153600 (0.00%) max 0（chunked vs single 1/153600 max1） | 844/153600 (0.55%) max 1 LSB | 844 (0.55%) max 1 |
| p11 | 33 / 3块 Kmax 64 | 0/307200 (0.00%) max 0 | 1444/307200 (0.47%) max 1 LSB | 1444 (0.47%) max 1 |
| p13 | 40 / 5块 Kmax 64 | **0/614400 (0.00%) max 0**（task-16；旧基线 46862/614400） | 257309/614400 (41.88%) max 0.015625 | 257309/614400 (41.88%) max 0.015625 |

解读：
- p9/p11 图路线与 primary 0 差异（两 shape 共 215040 个 i8 元素全部相等），说明图的 conv/gather/交错/尺度/epilogue 与 `notes/xmnpu-fsr402-approx.md` 定义的 primary 数学完全一致；vs 精确的 0.5% 1-LSB 是 primary f16 相位/量化近似本身。
- p13 task-16 起图 vs primary 两形状 **0 差异**；primary vs exact 41.7% 是 CT2D i8→f16 的 f16 相位累加舍入（与 `notes/xmnpu-fsr402-approx.md` 一致），不是图语义错误。旧 7.7% 1-ULP 归因见 §3.2/§9。
- 结果文件还含 `chunked`：`vs_single` p11/p13 全 0，p09 1/153600 1-LSB（见 §6）。

## 5. 相位布局验证（phase_int_f16 / phase_deint_f16）

`results.json` 中每个 pass 的 `phase_*` 字段：
- 64x40 p9/p11/p13：`phase_int_exact=True`、`phase_int_mismatch=0`、`phase_deint_exact=True`、`phase_deint_mismatch=0`（`phase_int_f16` 输入 `[4,H2,W2,C]` 输出 `[2H2,2W2,C]` 与 `phase_deint_f16` 互逆；p=py*2+px；布局声明 `[4][H2][W2][C]`）。
- `phase_pipeline_vs_primary_exact`：p9/p13 True 0；p11 False 1/10240——该单元素是 f32 matmul 累加顺序与 `AP.f16_mm` 的 1-ULP f16 舍入差异，不是布局问题。
- 320x240：W*C=2560 > 2048，phase 内核限宽跳过（`skipped`）；主路线用 gather 交错不受 W*C 限制（受限的是 gather K，见 §6）。
- 微信/逻辑布局：`phase_layout="[4][H2][W2][C], p=py*2+px; interleave [2H2,2W2,C]"`。
- **实际 conv 输出验证** `phase_conv_check`（64x40）：从 env 取真实 conv 输出 `[H2,W2,4,Cout]`，host 重排为 `[4,H2,W2,Cout]` 喂 `phase_int_f16`，与 gather 交错产生的 f16 中间结果（epilogue 前）比较：p9/p11/p13 均 `phase_int_vs_gather_inter_exact=True`、`mismatch=0`。这直接证明 B2 的 conv 相位堆叠顺序、gather 索引与 CT2D 数学（p=py*2+px）一致。

## 6. 320x240 全分辨率：先切列再 conv 的列分块

- 超限有两处：stock gather 真机上限 K≤64（`notes/xmnpu-gather-raw.md`），320x240 p9/p11/p13 的 `2*W2`=80/160/320 超限；stock conv f16 1x1 在全分辨率下 `p5+p6` 超尺寸限制（`notes/xmnpu-fsr402-p0-e2e.md` §3.2，p11/p13 明显 >0x80000，p9 全量 co 也被破坏：co 153600 f16 中 62900 个设备值与 host 不一致）。离线单块可得数学正确结果（interpret 无 K 限制），但真机必须分块。
- 分块方案 `max_col=32`（6 个 `chunks` 参数）：
  1. **先 gather 切 body 列**：`body [H2,W2,C]` i8，axis=1，K=Wc≤32，idx=`arange(x0,x1)` → `body_c [H2,Wc,C]`；
  2. 块内 `dense_s8_f16`（L_body=H2*Wc*C）→ `conv` 1x1 `[H2,Wc,C] → [H2,Wc,4Cout]`（块内 conv `p5=H2*C*align16(Wc)*2`，`p6=H2*align512(Wc*4Cout*2)`；p9/p11/p13 均为 `p5=122880, p6=245760, sum=368640 < 0x80000`）；
  3. **单 gather 交错**：conv 块输出视为 `[H2,2Wc,2Cout]`（`dims=[H2,2Wc,2*Cout]`，axis=1，K=2Wc≤64，idx=`(j%Wc)*2+j//Wc`），输出 `[H2,2Wc,2Cout]` 线性重解释为列块 `[2H2,2Wc,Cout]`（无需第一级 gather）；
  4. skip 图输入按列切 `skip[:, 2*x0:2*x1, :]`，bias/inv 向量按 2*H2*2*Wc 重复；
  5. 每块 `L=4*H2*Wc*Cout` 均满足 512 整除（脚本校验）；host 把各列块 `[2H2,2Wc,Cout]` 沿 width 拼接成 `[2H2,2W2,Cout]`。
- 本地结果（`--local-only`）：320x240 p9 chunks=2 nodes=22 Kmax=64，p11 chunks=3 nodes=33 Kmax=64，p13 chunks=5 nodes=30 Kmax=64；`chunked.vs_single`：p11/p13 全 0，p09 1/153600 (max 1 LSB)（分块/单块 conv 的 f32 累加顺序差异）。
- 64x40 时 W2≤32 → chunks=1，走原单块图（p9/p11 10 节点、p13 5 节点）。

## 7. 真机验证结果（2026-12-18 08:29–08:35，设备 root 恢复后）

- 设备：`192.168.233.158:5555`，08:27 `su -c id` = uid=0 ksu；串行执行经 `flock /data/local/tmp/fsr4_npu/.devlock`；设备目录 `/data/local/tmp/fsr4_npu/xmnpu/fsr402_ct2d/`，本地证据 `/tmp/xmnpu_fsr402_ct2d_e2e/` 与 `artifacts/xmnpu/fsr402_ct2d_e2e/results.json` 的 `device` 字段（含 device.log/输出 bin 路径）。
- 命令：
  - `tools/mlvenv/bin/python tools/test_xmnpu_fsr402_ct2d.py --verify --shape 64x40 --diag`
  - `tools/mlvenv/bin/python tools/test_xmnpu_fsr402_ct2d.py --verify --shape 320x240`
  - 脚本自动 push runner + 6 ELF（`convSplitHW.elf`、`elf30_gatherFloat.elf`、`demo_add_f16_add.elf`、`demo_add_f16_mul.elf`、`dense_cvt.elf`、`quant.elf`，以及每图动态生成并 push 的 `elem_*.elf`），生成 plan、运行、拉回输出并计算指标。
- **64x40 真机（全部 PASS）**：
  | pass | nodes/ELF | device vs host | device vs primary | device vs exact |
  |---|---|---|---|---|
  | p09 | 10 / 6 ELF | 1/5120 (0.02%) max 1 LSB | 1/5120 (0.02%) max 1 | 30/5120 (0.59%) max 1 |
  | p11 | 10 / 6 ELF | 1/10240 (0.01%) max 1 | 1/10240 (0.01%) max 1 | 49/10240 (0.48%) max 1 |
  | p13 | 5 / 6 ELF | 275/20480 (1.34%) max 0.0078125 | 1835/20480 (8.96%) max 0.0078125 | 8577/20480 (41.88%) max 0.015625 |
- **320x240 真机（列分块，全部 PASS）**：
  | pass | nodes / chunks / Kmax | device vs host | device vs primary | device vs exact |
  |---|---|---|---|---|
  | p09 | 22 / 2 / 64 | 29/153600 (0.019%) max 1 LSB | 28/153600 (0.018%) max 1 | 848/153600 (0.55%) max 1 |
  | p11 | 33 / 3 / 64 | 68/307200 (0.022%) max 1 LSB | 68/307200 (0.022%) max 1 | 1444/307200 (0.47%) max 1 |
  | p13 | 30 / 5 / 64 | 7446/614400 (1.21%) max 0.015625 | 53436/614400 (8.70%) max 0.015625 | 259931/614400 (42.31%) max 0.015625 |
- 解读：device vs host 的 0.01–0.02%（i8）1-LSB 是 NPU f32/f16 累加与 numpy interpret 的舍入差异；p13 的 1.2%≤2 ULP 是 f16 conv/`tile_mul_f16` 累加差异。device vs primary/exact 的量级与离线预测一致。**无相位/布局/分块数据流错误**。
- 新发现的真机入口问题及修复：
  1. p13 的 `tile_mul_f16` 需要 `demo_add_f16_mul.elf`，最初 `ELFS` 未包含导致 `load kernel demo_add_f16_mul.elf/DemoAddKernel failed rc=5`；已加入 `ELFS`（连同 `demo_add_f16_add.elf`）。
  2. 旧 320x240 列分块先对全量 body 做 conv，再切列，p09 co 设备输出与 host 在 W2 列≥16 起出现大面积不一致（co 153600 中 62900 不等），p11/p13 全量 conv `p5+p6` 超 512KiB 边界更大面积损坏；改为**先切 body 列再 conv**（§6）后全部 PASS。这补充了 `notes/xmnpu-fsr402-p0-e2e.md` §3.2：不仅 f16 1x1 16→16 有 512KiB 边界，C=64/OC=128 在 p5+p6=491520 的 30×40 形状也观察到损坏（具体触发条件待扫描）。
- （task-12 基线记录）当时 `dense_f32_f16` 缺失，p13 图 vs primary 7.7%/7.6%；task-16 已补该原语并清零图 vs primary（§9），真机残余 1.35%/1.22% 归因于 stock f16 相位 conv 的 1-ULP。

## 8. 修改文件与后续建议

- 新增/修改（task-16 后）：`tools/xmnpu_fsr402_ct2d_e2e.py`（p13 7 节点 epilogue + guard 触发时自动切列分块）、`tools/xmnpu_graph_compiler.py`（`_conv_mem_check` f16 `p5+p6<0x80000` guard）、`tools/xmnpu_kernels_dense.py`/`tools/xmnpu_dense.py`（`dense_f32_f16`）、`tools/test_xmnpu_conv_guard.py`（9 用例 guard 回归）、`tools/test_xmnpu_dense_cvt.py`（f32_f16 6 例，30/30）；`tools/test_xmnpu_fsr402_ct2d.py`（wrapper），`notes/xmnpu-fsr402-ct2d-e2e.md`（本文）。
- 结果：`artifacts/xmnpu/fsr402_ct2d_e2e/results.json`（含 `local_only` 指标、`chunked`、`phase_*`、`phase_conv_check`、`device` 两 shape 真机结果）。
- 共享文件：task-12 未改；task-16 经 lead 指派，只改 `tools/xmnpu_graph_compiler.py` 的 conv 校验 hunk（新增 `_conv_mem_check`），未动 ONNX 前端/approx/kc-asm dense/exactconv/elem 块。
- 建议：
  1. ~~补 `dense_f32_f16`~~（task-16 已完成）：p13 图路线与 primary 两形状 0 差异；真机残余 1.35%/1.22% 来自 stock f16 conv 相位累加的 1-ULP（§9）。
  2. 真机已 PASS；可把 p9/p11/p13 列分块流程并入 stage1 p0 e2e 的 stage2 框架（`notes/xmnpu-fsr402-p0-e2e.md`），并把 epilogue 的 `elem_*` 三段融合为单 kernel（或映射 SDP 若未来发现 bias/scale 支持，参见 `notes/xmnpu-mvs-probe.md`：只支持 i8→i8 仿射，不支持 f32/残差/双尺度）。
  3. 精度决策：task-16 后 p13 图 vs primary 离线 0，真机 vs primary 1.35%/1.22%（max 2 ULP，PSNR 101/103 dB）；p9/p11 真机 1-LSB 残差 0.01–0.02%。若需真机完全 bit-exact 可评估 exactconv 逐相位 f16 输出（`ExactConvSpec phases=1, out_kind=f16, f16 权重`；成对累加顺序与 primary 一致，但属 kc-asm task-15 块）。
 4. ~~图编译器加 guard~~（task-16 已加 f16 `p5+p6<0x80000` guard + 9 用例回归）；`convSplitHW` 更精细的边界扫描（C=64/OC=128、i8、3x3）仍建议后续做；当前 guard 仅 f16，阈值取已扫描到的 0x80000。

## 9. task-16：dense_f32_f16、p13 精度收敛与 conv guard（2026-12-18 09:00–09:28）

### 9.1 改动

- `tools/xmnpu_kernels_dense.py`：新增 `DenseF32ToF16Kernel`（f32 tile → `744/0c` RNE → f16
  低 16 位），修复 602/33 语义为「v0 按 dtype code 左移」；`dense_cvt.elf` 重建为 9200 B
  （md5 `4856593d0e149a38ab519310b348a76a`）；`dense_f32_f16` 6 个用例（512/300/1024/sha/
  specials/f32→f16→f32 链）真机全 PASS（`test_xmnpu_dense_cvt.py --verify` **30/30**）。
- `tools/xmnpu_fsr402_ct2d_e2e.py` p13 epilogue 改为 7 节点/块：
  `dense_s8_f16 → conv 1x1 f16 (OC=32) → gather 交错 → dense_f16_f32 →
  elem_affine_f32(ka=float(cnb_scale), kb=0) → dense_f32_f16 → tile_add_f16(bias16)`。
  `evaluate_shape` 捕获编译期 `p5+p6` 拒绝，自动改用列分块计划（`max_col=32`），
  记录 `plan: single|chunked`。64x40 p13=7 节点；320x240 p11/p13 分块（33/40 节点），
  p9 单块 `p5+p6=491520<0x80000`（interpret 保留单块，设备仍分块）。
- `tools/xmnpu_graph_compiler.py`：新增 `_conv_mem_check`（仅 `dt=="f16"`），按
  `p5=Hp*C*align(Wp,16)*2`、`p6=OH*align(OW*OC*2,512)`（`Hp=H+2pad` 等 3x3 通用）；
  `p5+p6 >= 0x80000` 时在 `compile_graph` 抛 `SystemExit`（消息含 node 名、p5/p6、shape 与
  分块建议），`interpret` 的 conv 分支开头也调用同一检查。
- 新增 `tools/test_xmnpu_conv_guard.py`（9 用例）：51x160 16→16 pass（0x7F800）、
  52x160 reject（0x82000）、64x128 16→16 reject（0x80000 严格 <）、40x160 pass、
  40x128 16→32 pass、64x128 16→8 pass、60x160 reject、64x128 i8 1x1 不拦、26x62 3x3 pad1 pass
  → **9/9**；`test_xmnpu_conv_graph.py` **12/12**、`test_xmnpu_onnx_conv.py` **9/9**（本地）。
- 边界依据：`notes/xmnpu-fsr402-p0-e2e.md` §3.2 扫描（C=16/OC=16/1x1/pad0；f16）。

### 9.2 离线结果（`tools/xmnpu_fsr402_ct2d_e2e.py --local-only --shape both`）

| shape | pass | 节点/计划 | graph vs primary | graph vs exact | primary vs exact |
|---|---|---|---|---|---|
| 64x40 | p09 | 10 / single, K16 | 0/5120 | 31/5120 (0.61%) max1 | 31 |
| 64x40 | p11 | 10 / single, K32 | 0/10240 | 48/10240 (0.47%) max1 | 48 |
| 64x40 | p13 | 7 / single, K64 | **0/20480** | 8537/20480 (41.68%) max 0.015625 | 8537 (同) |
| 320x240 | p09 | 10 / single, K80（设备分块 2 块 K64） | 0/153600 | 844/153600 (0.55%) max1 | 844 |
| 320x240 | p11 | 33 / chunked 3 块 K64 | 0/307200 | 1444/307200 (0.47%) max1 | 1444 |
| 320x240 | p13 | 40 / chunked 5 块 K64 | **0/614400** | 257309/614400 (41.88%) max 0.015625 | 257309 (同) |

- 结果文件 `artifacts/xmnpu/fsr402_ct2d_e2e/results.json` 更新为 task-16 数字（旧 task-12
  的 p13 7.7%/7.6% 基线保留在 git/历史记录，本文 §1/§4 已标注）。

### 9.3 真机结果（`tools/test_xmnpu_fsr402_ct2d.py --verify --shape both`，09:21，flock 串行）

| shape | pass | device vs host | device vs primary | device vs exact |
|---|---|---|---|---|
| 64x40 | p09 | 1/5120 (0.020%) max1 | 1/5120 | 30/5120 (0.59%) max1 |
| 64x40 | p11 | 1/10240 (0.010%) max1 | 1/10240 | 49/10240 (0.48%) max1 |
| 64x40 | p13 | 276/20480 (1.35%) max 0.0078125 PSNR 101.11 dB | **276/20480 (1.35%) max 0.0078125** | 8545/20480 (41.72%) max 0.015625 PSNR 88.52 dB |
| 320x240 | p09 | 29/153600 (0.019%) max1 | 28/153600 (0.018%) | 848/153600 (0.55%) max1 |
| 320x240 | p11 | 68/307200 (0.022%) max1 | 68/307200 | 1444/307200 (0.47%) max1 |
| 320x240 | p13 | 7473/614400 (1.22%) max 0.015625 PSNR 103.15 dB | **7473/614400 (1.22%) max 0.015625** | 257506/614400 (41.91%) max 0.015625 PSNR 90.46 dB |

- 旧 p13 真机（task-12 基线）：64x40 vs primary 1835/20480 (8.96%)；320x240 vs primary
  53436/614400 (8.70%)；task-16 降到 276 (1.35%) / 7473 (1.22%)，与 device vs host 相同
  → epilogue（dense_f16_f32 + elem_affine_f32 + dense_f32_f16 + tile_add_f16）在真机与
  host 图完全一致；剩余全部来自 stock f16 相位 conv。
- **误差归因表**（p13）：
  - primary vs exact 的 41.68%/41.88% 是 primary 近似本身（f16 相位卷积舍入，见
    `notes/xmnpu-fsr402-approx.md`；与图无关）。
  - 离线 graph vs primary = **0**（两形状）；所以 off-line 图无误差。
  - 真机 device vs host（=vs primary）= 276（64x40）/7473（320x240）；单独导出 64x40
    chunked 图设备 `co`（conv 相位输出 20480 f16，buffer 45056B 含 4096B padding）vs
    `GC.interpret`：**304/20480 (1.48%) 不等，max_abs 0.0625**（约为 magnitude≈64 的
    1 个 f16 ULP；大值处 1-ULP）→ 残差唯一来源是 stock conv f16 相位累加顺序/舍入
    （1-ULP 级），不是 interleave/epilogue/分块。
  - p9/p11 device vs host 0.01–0.02%（i8 1-LSB）是 NPU f32 累加与 numpy interpret 的
    舍入差，与 task-12 一致。
- 真机命令（脚本自动 push/ext PF）；本次手动确认设备目录：
  `/data/local/tmp/fsr4_npu/xmnpu/fsr402_ct2d`，`su -c "{ flock -x 0; cd ...; timeout 60
  ../xmnpu_kgraph_run --plan plan.xkg --elf-dir .. ...; } 0< .devlock"`。

### 9.4 后续

- 可选：用 exactconv 逐相位（phases=1、out_kind=f16、f16 权重，4 次调用）+ gather 交错
  评估真机 p13 bit-exact；成对累加顺序与 primary 相同（见 `tools/xmnpu_exactconv_ops.py`），
  但 exactconv 当前属 kc-asm task-15 块，未在本轮修改。
- `convSplitHW` guard 目前仅覆盖 f16；i8/3x3 边界未扫描，建议后续补齐（已知 C=64/OC=128
  p5+p6=491520 的 30×40 旧路径曾损坏，现 p9 单块 491520 被图路径使用但设备用列分块）。
- 真机 p13 残余若需进一步降低：可把 phase conv 换成 exactconv f32 累加（或 SDP 无 bias/scale
  支持，不适用）；当前 1.35%/1.22% max 2 ULP 已满足近似路线。
