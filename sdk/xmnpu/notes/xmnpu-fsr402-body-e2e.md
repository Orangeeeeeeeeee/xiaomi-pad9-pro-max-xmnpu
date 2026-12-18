# FSR4 4.0.2 精确 body 线：stock 原语图级 bit-exact（task-13，kc-elem）

状态（2026-12-18 09:45，task-13 + task-18 更新）：**8 个 body pass 本地 + 真机全部 bit-exact
PASS**（GC.interpret 与设备 out 文件 vs `fsr4_ref` / golden npz 均 0 mismatch）：
- 64×40：8/8 PASS（§7.1，每 pass 3.3–6.3 ms）。
- 320×240：8/8 PASS（§7.2；p01/p02/p12 行分块 4×30 行、p04/p05/p10 行分块 2×30 行、
  p07/p08 单图 299 节点；每 pass 12–40 ms）。
真机接入方式与所需 ELF 见 §4；根因/分块 workaround 见 §7.3。共享文件未改（仅追加
`notes/xmnpu-fsr402-approx.md` §11 / §12）。

文件：
- `tools/xmnpu_fsr402_body_e2e.py`：body IR 构建器 + CLI（`--selftest` / `--emit-dir DIR`）。
- `tools/test_xmnpu_fsr402_body.py`：离线测试（分解数学、IR 结构、独立 op 计数、逐 pass
  bit-exact、plan 文本一致性、ELF 需求、`--emit-dir` CLI）。
- `notes/xmnpu-fsr402-approx.md` §11：approx 线状态更新。

## 1. 结果（64x40 seed0 npz；body pass 输入取自 npz 上一 pass 的 golden i8）

| pass | op | in shape | out shape | nodes | bufs | buf KB | 输出 fnv64 | elem ELF | 结果 |
|---|---|---|---|---|---|---|---|---|---|
| 1 | convnext_block | 20x32x16 | 20x32x16 | 103 | 191 | 5520.8 | `99701bc99b92d64c` | elem_2dfe4298.elf | PASS 0/10240 |
| 2 | convnext_block | 20x32x16 | 20x32x16 | 103 | 191 | 5520.8 | `ca852f3b85d16be3` | elem_097ba941.elf | PASS 0/10240 |
| 4 | fasternet_block | 10x16x32 | 10x16x32 | 137 | 255 | 3272.6 | `b485eaecc0cd57f8` | elem_285b835c.elf | PASS 0/5120 |
| 5 | fasternet_block | 10x16x32 | 10x16x32 | 137 | 255 | 3268.6 | `5a25322f27857bc6` | elem_3c67d0db.elf | PASS 0/5120 |
| 7 | fasternet_block | 5x8x64 | 5x8x64 | 241 | 442 | 3169.5 | `4d206f30cf303515` | elem_02fa592f.elf | PASS 0/2560 |
| 8 | fasternet_block | 5x8x64 | 5x8x64 | 241 | 442 | 3169.5 | `6ae54f3e91d70bde` | elem_4c2aa1a5.elf | PASS 0/2560 |
| 10 | fasternet_block | 10x16x32 | 10x16x32 | 137 | 255 | 3272.6 | `125ccef42a278b89` | elem_4dfda4ed.elf | PASS 0/5120 |
| 12 | convnext_block | 20x32x16 | 20x32x16 | 103 | 191 | 5520.8 | `53ce187e673fe81a` | elem_6fc16413.elf | PASS 0/10240 |

fnv64 与 `--emit-dir` 产出的 `pNN.expected.json` 一致（FNV-1a，basis 1469598103934665603，
与 runner 一致，见 GC.fnv64）。8 pass 总耗时 < 0.3 s（本地 interpret）。

各 pass 的 op 计数（独立公式重算并断言一致，`--selftest` 检查）：
- p1/p2/p12（CNB）：conv 24, dense_f16_f32 24, dense_i8_f16 6, dense_s8_f32 6,
  elem_affine_f32 34, stock_quant_f32_i8 9；无 gather / elem_mul。
- p4/p5/p10（FNB ng=1）：conv 30, dense_f16_f32 30, dense_i8_f16 10, dense_s8_f32 10,
  elem_affine 40/41/40（p5 的 residual 标量恰相等 → 少 1 个 elem_mul）, elem_mul 1/2/2,
  gather 2, stock_quant 13。
- p7/p8（FNB ng=2）：conv 56, dense_f16_f32 56, dense_i8_f16 16, dense_s8_f32 16,
  elem_affine 70, elem_mul 2, gather 5, stock_quant 20。

## 2. 图设计（只用 stock 原语）

允许的节点：`conv`(dtype=f16, convSplitHW)、`dense_f16_f32` / `dense_s8_f32` /
`dense_i8_f16`（dense_cvt.elf）、`elem_affine_f32` / `elem_mul_f32`（elem.elf 或 per-graph
elem ELF）、`stock_quant_f32_i8`（quant.elf，scale=1 或 16，zp=0，W=16）、`gather`(i8,
elf30_gatherFloat.elf)。不涉及 i8 SDP 融合 conv（无法表达 residual/残差/分组量化，且
GC.interpret 的 i8 conv 是 f64 参考）。

### 2.1 精确整数卷积 = f16 卷积 × 数位分解

f16 精确表示所有绝对值 ≤ 2048 的整数（11-bit significand）。把 int8 输入和 int8 权重各自
拆成「数位」，每对 (x_digit, w_digit) 做一次 stock f16 conv，用 f32 精确整数加权求和。

- 输入 x (int8) 拆 base-16 两位（每张量拆一次，复用于该层所有卷积）：
  `h = rint(x/16)`（`stock_quant_f32_i8(scale=16)`，1/16 为 2 的幂精确），d0 = x - 16h
  （`elem_affine(ka=1, kb=-16)`），d0,h ∈ [-8,8]；再 `stock_quant(scale=1)` 回 i8，
  经 `dense_i8_f16` 变 f16。节点序列（7 个）：`dense_s8_f32 → quant(16) → dense_s8_f32 →
  elem_affine(1,-16) → quant(1) → dense_i8_f16 ×2`；`xf`(f32) 同时供 residual 用。
  x = d0 + 16·h 精确（所有 256 个 int8 值已在测试中枚举验证）。
- 权重按每层卷积项数 `T = KH·KW·Cin` 选分解，保证 `T · Bx · Bw ≤ 2048`（Bx=8 为输入
  base-16 数位界，Bw 为权重数位界）：
  | T 范围 | 权重方案 | Bw | 权重数位 | 每层 conv 次数 (×2 个 x 数位) |
  |---|---|---|---|---|
  | T ≤ 32 | 平衡 base-16，2 位 | 8 | e0,e1 ∈ [-8,8] | 4 |
  | T ≤ 64 | 平衡 base-8，3 位 | 4 | e0,e1 ∈ [-4,4], e2 ∈ [-2,2] | 6 |
  | T ≤ 144 | 8 个二值位平面（含符号位 -(w<0)·128） | 1 | 0/±1 | 16 |

  本模型实际 T：CNB l0=3·3·16=144→bitplane 16 conv，l1=16→base16 4，l2=32→base16 4；
  FNB l0=3·3·16=144→16，l1 分片(16/32)→4，l2 分块 64→base8 6。每个 conv 输出经
  `dense_f16_f32` 得精确 f32 整数；部分和按 place 加权：
  `elem_affine(ka=place)`（place=1 时省）或 `elem_affine(ka=1, kb=place)` 累加。
  单 conv 输出界 ≤2048 精确 f16；加权累加总界 ≤ 2048·数位对数 ≤ 32768 < 2^24，f32 精确；
  `elem_affine` 的乘法/加法各自 f32 舍入也精确（结果仍是整数）。测试逐值验证 int8 全范围
  重建、数位界、T 界，并在 `conv_digitized` 内断言重组成原始权重与部分和界。
- 权重以 f16 数位值写入 conv 节点 `w_hex`（GC 自动建 `c_...__w` 输入 buffer，+4096 padding）。
- 3x3 conv（pad=1）与 1x1 conv（pad=0）都满足 stock convSplitHW 设备约束：
  C%16==0、OC%16==0（或 OC∈{1,2,4,8}，本图全为 16 的倍数）、KH==KW∈{1,3}、stride=1。

### 2.2 f32 epilogue 逐 op 复刻 fsr4_ref（关键：舍入顺序）

- 层 affine：ref `v = (acc*ws)*isc + b`（b=load_bias，f16→f32；numpy f32 运算各自 RNE）。
  图：`t1 = elem_affine(acc, ka=ws)`（round(acc*ws)）；
  `v = elem_affine(t1, b, ka=isc, kb=1)` = round(round(t1*isc) + b)；b 用 `tile_vec(b,h,w)`
  平铺成与 HWC 同 length 的 f32 常量输入。
- FNB l0 分组卷积 epilogue：`s0 = np.float32(q0 * np.float32(weights.scale))`
  （q0=scalars.quantScale0；与 ref 顺序一致：先 f32 乘再用于乘 acc）；
  `v = elem_affine(acc, b0g, ka=s0, kb=1)` = round(round(acc*s0)+b0g)；
  `wq = elem_affine(v, ka=inv0)`，inv0 = `np.float32(1.0 / l0["out_scale"])`
  （Python float 除法即 f64，再 cast f32，与 fsr4_ref 相同！）；`stock_quant(scale=1)`。
- ReLU（CNB l1、FNB l1）：ref 是 `clamp(rint(round(v*inv)), 0, 127)`；图在同一个
  `elem_affine(v, ka=inv, lo=0, hi=127)` 里先 round 再 clamp，然后 `stock_quant(scale=1)`
  （此时值已是 [0,127] 整数，quant 的 rint/clip 幂等）。clamp 与 rint 可交换（单调+端点整数）。
- 非 ReLU 输出：`elem_affine(v, ka=inv)`（lo/hi=±inf）+ `stock_quant(scale=1)`，得到
  `clip(rint(v*inv), -128, 127)` = ref 的 `rint_s8`。
- Residual（raw 输入 x 的 f32 副本 xf 已由 digitize 得到，不额外转换）：
  - 单标量范围（CNB l2 全 16 通道同 scale、p5 等若各范围 scale 相同）：直接
    `elem_affine(v, xf, ka=1, kb=sc)` = round(v + round(xf*sc))，v 本身 f32 精确整数/原值，
    与 ref `y + xf*sc` 的 f32 顺序一致。
  - 分组 per-channel（FNB l2 两半不同 scale）：构造 sc 向量 `tile_vec(scvec,h,w)` 为常量输入，
    `r = elem_mul_f32(xf, sc_buf)`（round(xf*sc)），`v = elem_affine(v, r, ka=1, kb=1)`
    （round(v + r)）；ref 同样是 `(xf*sc)` 再 `+ v`，两图都是 1 次乘法+1 次加法逐元素 f32。
- 输出分组量化（FNB：`out_scale=None`，用 scalars.quantOutputScale0/1 两半）：
  `invvec[c<half]=np.float32(1.0/quantOutputScale0)`，另一半同理（f64 除法后 cast f32，
  与 fsr4_ref `_quant_grouped_or_single` 一致）；`elem_mul_f32(vr, tile_vec(invvec,h,w))`
  然后 `stock_quant(scale=1)`。单输出 scale（CNB）走 `elem_affine(ka=inv)`。
- 分组 partial conv（FNB l0）：`gather` i8 取 `l0.group_input_channels` 的连续通道段
  （K=16/32 ≤64），分别 digitize + conv + epilogue + quant，得每 group 的 qp；l1 的输入
  被拆为「各 group 输出 qp + 原始输入 copy 段（`copy_input_channels`，gather 或直接用 x）」，
  每片单独 digitize + 1x1 conv（权重沿输入通道切片），f32 部分和相加（elem_affine ka=1,kb=1）。
  从而避免 concat。l2 按 ≤64 输入通道分块（64/32/16），各块 gather+digitize+conv，
  f32 求和，避免 T>64 的权重分解失败。

### 2.3 节点数公式（测试 `expected_op_counts()` 独立重算，不用 builder 逻辑）

- digitize 一次：dense_s8_f32 2、stock_quant 2、elem_affine 1、dense_i8_f16 2（共 7）。
- conv_digitized(T)：k = 4 (T≤32) / 6 (T≤64) / 16 (T≤144)；conv k、dense_f16_f32 k、
  elem_affine k-1。
- 每层 affine 2 个 elem_affine；每个 requant/output 1 elem + 1 quant；residual 1（标量）
  或 2（分组，mul+affine）；FNB l1 组合 n_parts-1 个 elem_affine；l2 分块组合 nchunks-1。
- p1: 24 conv = 16+4+4；p4: 30 = 16+4+4+4+? 实际 l0 16 + l1 两片各 4 + l2 6 = 30；
  p7: l0 2×16 + l1 三片各 4 + l2 2×6 = 56。p1 节点 103、p4/5/10 137、p7/8 241，与上表一致。

## 3. 验证

```bash
tools/mlvenv/bin/python tools/test_xmnpu_fsr402_body.py --selftest
tools/mlvenv/bin/python tools/xmnpu_fsr402_body_e2e.py --selftest
tools/mlvenv/bin/python tools/xmnpu_fsr402_body_e2e.py --emit-dir /tmp/body_e2e   # 输出 pNN.xkg/ir.json/expected.json
```

测试覆盖（全部 PASS）：
1. 分解：256 个 int8 全值在 bal16/bal8/bitplane 下精确重建、数位界、T 界 ≤2048；
   x base-16 数位化与硬件路径 `rint(x/16), d0=x-16h` 一致；8 pass 所有层 T 合法。
2. IR 结构：允许 op 集；conv 必 f16、w_hex 字节数=OC·KH·KW·C·2、权重均为整数数位且 |·|≤8、
   C/OC 16 倍数、KH=KW∈{1,3}、pad∈{0,1}；stock_quant scale∈{1,16}、zp=0、W=16、
   R·16=len；gather i8/axis=2/K≤C；所有输入先定义后使用、无未用 hex 输入；输出是最后一个
   stock_quant 且 len=h·w·oc；op 计数与独立公式一致。
3. 逐 pass：GC.compile_graph + GC.interpret 输出与 fsr4_ref（及 golden npz）0 mismatch。
4. plan 文本：`node` 三元组与 compiled 节点一致、edge 数一致、每个节点 arg 引用的 buffer
   （tma/va/va5，含 conv `__w`）都在 `buf` 行中、buf 大小/init 与 compiled 一致。
5. ELF：所需 ELF 均存在且为 ELF 魔数（见 §4）；per-graph elem ELF 字节等于
   `KE.build_elf_bytes(elem_configs)` 且必含非 canonical config；canonical 时用 elem.elf。
6. `--emit-dir` CLI：pNN.xkg == GC.compile_graph 输出；p07（输出 2560 B < 4096 buffer 最小
   尺寸）验证 expected.json size/fnv64/hex64 按 n 字节截取（不是 padding 后 4096 B），
   并与 GC.fnv64 一致。

注意：GC.interpret 返回的图 buffer 可能被 padding（`max(4096, n)` 或 `+4096`），输出比较
必须取前 `h*w*oc` 字节；`expected.json` 已按 n 字节生成。

## 4. 与 kc-conv / 真机的接入契约

调用（离线/设备共用）：
```python
import xmnpu_fsr402_body_e2e as B, xmnpu_graph_compiler as GC
model = B.load_model()
ir, oshape = B.build_body_ir(model, pi, x_i8_hwc)   # x: HWC int8；pi ∈ {1,2,4,5,7,8,10,12}
compiled = GC.compile_graph(ir)                      # 设备前先在 host 跑通即可
plan = compiled["plan"]                              # 写 plan.xkg
# 输入文件：对所有 init 以 hex: 开头的 buffer，写 原始 bytes + 0 padding 到 buf["size"]
#   （包括 x（n+4096）、bias/scale 向量（含 +4096）、conv 权重 __w（含 +4096））
# elem ELF：GC.write_elem_elf(compiled, elf_dir) -> elem_<hash>.elf
# 期望输出：output_name=ir["outputs"][0]；前 n=prod(oshape) 字节的 raw；fnv64 见 B.emit_dir 或 test 生成的 expected.json
```
所需 ELF（与 plan 内节点一致；源路径同 `xmnpu_fsr402_ct2d_e2e.py` ELFS 列表）：
- `dense_cvt.elf` ← `artifacts/xmnpu/kernels/dense_cvt.elf`
- `quant.elf` ← `artifacts/xmnpu/quantraw/quant.elf`
- `convSplitHW.elf` ← `artifacts/xmnpu/conv_raw/conv_16x16_c16_oc16_3x3_f16.elf`
  （与 `artifacts/mac-analysis/kernels/elf18_convSplitHW.elf` 同款 stock 内核）
- `elf30_gatherFloat.elf` ← `artifacts/mac-analysis/kernels/elf30_gatherFloat.elf`
- per-graph elem ELF：`elem_<md5(排序 kernel 名列表)[:8]>.elf`，由 `GC.write_elem_elf` 生成；
  每个 pass 名字不同（上表）：p1 elem_2dfe4298.elf、p2 elem_097ba941.elf、p4 elem_285b835c.elf、
  p5 elem_3c67d0db.elf、p7 elem_02fa592f.elf、p8 elem_4c2aa1a5.elf、p10 elem_4dfda4ed.elf、
  p12 elem_6fc16413.elf。8 pass 的 elem configs 并集 80 个（仅 2 个属于 canonical 5，即
  identity/mul 之类），并集 ELF `elem_1eaca351.elf` (132200 B) 可用于单一 ELF 部署，但 plan
  行里的 ELF 名由 GC 按单图 configs 哈希生成，如要共用一个 ELF 需在集成端统一 plan 的 ELF
  名（未改 GC，不在 task-13 范围内）。
- 约定：设备目录 `--elf-dir ..` 即上述 ELF 所在目录；runner 命令模板见
  `xmnpu_fsr402_ct2d_e2e.py` `verify_device()`（`flock -x 0 … timeout … xmnpu_kgraph_run --plan
  plan.xkg --elf-dir .. --in-file name:name.bin … --out-file out:out.bin …` 0< .devlock）。
- 输出比对：设备 out 文件前 `n=H·W·OC` 字节与 `fsr4_ref`/npz golden 逐字节比较（或 fnv64）。
  真机流程已落地并验证：`tools/xmnpu_fsr402_body_e2e.py --verify --shape {64x40,320x240,both}
  --iters 3`（`--no-push` 跳过 runner/ELF 推送，`--local-only` 只跑本地）；结果与日志见 §7
  与 `artifacts/xmnpu/fsr402_body_e2e/results.json`。

## 5. 限制 / 风险 / 后续优化

- **真机已验证**（task-18，见 §7）：64×40 8/8 PASS（3.45–5.98 ms/pass），320×240 8/8 PASS
  （15.8–39.7 ms/pass）。每 pass 103–241 节点（320×240 分块后 274–440 节点）；全链 8 pass
  约 1100 节点（64×40）。内存：64×40 单 pass buffer 合计 3.2–5.5 MB；320×240 分块后单块
  buffer 合计 < 3 MB（每 buffer 含 +4096 padding；最大单 tensor 307 KB < 0x80000 单 buffer
  限制，但 conv 的 p5+p6 需 < 0x80000 → 大分辨率行分块，见 §7.4）。所有节点形状均满足
  stock 约束（C/OC 16 倍数、gather K≤64、quant W=16 且 W·R=n、elem 任意 len 由
  ceil(len/512) 个 512-lane 块处理）；320×240 的 p07/p08 走 `l1_split`（§7.4）。
- 精确性依据：f16 数位 conv 单输出 ≤2048、f32 加权部分和 ≤32768（精确整数），全部归约与
  epilogue 的舍入顺序逐 op 对齐 fsr4_ref；测试直接对 fsr4_ref 与 golden npz 双比对。
- 与 approx 线（notes/xmnpu-fsr402-approx.md）的关系：approx 用 f16 卷积直算（权重/输入
  f16 量化）存在 ~1 LSB 误差；本 e2e 用数位分解+精确 f32 epilogue 达到 bit-exact，代价是
  conv 数量 ×数位对数（6–16×）。若后续批准近似，可复用同一套图骨架把 conv_digitized 换成
  单 f16 conv（权重 w_scale f16 预乘）以降低节点数；但非 bit-exact。
- 可优化点（不改变 bit-exact）：CNB l0/l2 与 FNB l0 的 T=144 用 bitplane 16 conv，是节点数
  大头（p01 24 conv 中 16 个来自 l0；p07 56 conv 中 32 个来自 2 组 l0）。受 f16 卷积 C%16==0
  与 2048 精确界限制，无更少 conv 的分解；如将来 stock 支持 f32 conv 或 i8 SDP 精确融合
  可再压缩。l2 分块（p7 2×64）是 stock convSplitHW i8/f16 C 约束与 2048 界共同决定。
- `tools/xmnpu_graph_compiler.py` 仍归 kc-conv（task-12）所有；本任务未修改它，集成时需
  rebase 到最新 GC（当前使用 elem/dense/quant/gather/conv 既有接口，无私有 API 依赖）。

## 6. README 建议（给 lead 统一改）

- 工具表新增：
  - `tools/xmnpu_fsr402_body_e2e.py`：FSR4 body pass {1,2,4,5,7,8,10,12} 的 stock 原语图
    （精确数位分解 f16 conv + f32 epilogue + stock_quant），`--selftest` / `--emit-dir`。
  - `tools/test_xmnpu_fsr402_body.py`：body 图离线测试（分解、结构、独立 op 计数、
    bit-exact vs fsr4_ref/npz、plan/ELF/emit-dir 检查、320×240 分块 `test_large_shape`）。
  - `tools/xmnpu_fsr402_body_e2e.py --verify --shape {64x40,320x240,both} --iters N [--no-push]`：
    真机 bit-exact 验证（自动推送 runner/ELF、flock 持锁、结果落
    `artifacts/xmnpu/fsr402_body_e2e/results.json`）。
- 笔记索引：`notes/xmnpu-fsr402-body-e2e.md`（本文件，含真机接入契约 §4）。
- `notes/xmnpu-fsr402-approx.md` 追加 §11 指向本文件与 task-13 结果。

## 7. 真机验证结果（task-18，2026-12-18 09:45，kc-elem）

设备：Mi Pad 9 Pro Max（192.168.233.158:5555，root 已恢复；`su -c` 执行，持
`/data/local/tmp/fsr4_npu/.devlock` flock，timeout 300 s）。所有 8 pass 设备输出与
`fsr4_ref`、golden npz、host `GC.interpret` 均 **0 mismatch**（逐字节 + fnv64 双比对）。
完整数据 `artifacts/xmnpu/fsr402_body_e2e/results.json`；每 pass 日志与 out 文件在设备
`/data/local/tmp/fsr4_npu/xmnpu/fsr402_body/<shape>_pNN/`，host 侧临时目录
`/tmp/xmnpu_fsr402_body_e2e/<shape>_pNN/`。

命令（host，工作区根）：
```bash
tools/mlvenv/bin/python tools/xmnpu_fsr402_body_e2e.py --verify --shape both --iters 3
tools/mlvenv/bin/python tools/xmnpu_fsr402_body_e2e.py --verify --shape 64x40 --iters 1 --no-push
tools/mlvenv/bin/python tools/test_xmnpu_fsr402_body.py --selftest            # 本地，5.5 s
```
`--verify` 流程：对每个 pass 调 `build_body_ir` → `GC.compile_graph` → 写 `plan.xkg` 与
in-files（init `hex:` 的 buffer 原始 bytes + 0 padding 到 `size`；raw 输入 `xp*`/`xc*`/`x`）
→ `GC.write_elem_elf` 写 `elem_<hash>.elf` → `adb push` 到设备自定目录 → `su -c` 下
`flock -x 0` + `timeout 300 xmnpu_kgraph_run --plan plan.xkg --elf-dir .. --in-file ... --out-file ...`
→ `adb pull` out 文件 → 截前 `n=H·W·OC` 字节比对（fnv64 + 逐字节）并解析 runner 计时
（`iters=3` 取多次 device avg_ms）。首次运行 `push_elfs` 推送所需 5 个 ELF + 每图 elem ELF
（`--no-push` 复用已推好的版本）。

### 7.1 64×40（seed0 npz；body 输入 = 上一 pass golden i8）

| pass | op | 节点 | 输出字节 | device avg ms | sync ms | 设备 fnv64 | 结果 |
|---|---|---|---|---|---|---|---|
| 1 | convnext_block | 103 | 10240 | 3.454 | 3.618 | `99701bc99b92d64c` | PASS 0/10240 |
| 2 | convnext_block | 103 | 10240 | 3.510 | 3.627 | `ca852f3b85d16be3` | PASS 0/10240 |
| 4 | fasternet_block | 137 | 5120 | 3.863 | 4.034 | `b485eaecc0cd57f8` | PASS 0/5120 |
| 5 | fasternet_block | 137 | 5120 | 3.972 | 4.328 | `5a25322f27857bc6` | PASS 0/5120 |
| 7 | fasternet_block | 241 | 2560 | 5.825 | 5.905 | `4d206f30cf303515` | PASS 0/2560 |
| 8 | fasternet_block | 241 | 2560 | 5.983 | 6.105 | `6ae54f3e91d70bde` | PASS 0/2560 |
| 10 | fasternet_block | 137 | 5120 | 3.807 | 4.045 | `125ccef42a278b89` | PASS 0/5120 |
| 12 | convnext_block | 103 | 10240 | 3.575 | 4.022 | `53ce187e673fe81a` | PASS 0/10240 |

elem ELF 按 §4 表（每 pass 一图一 ELF；plan 的 `elf` 名与设备目录一致）。

### 7.2 320×240（seed7 npz；8/8 PASS）

| pass | op | 节点 | 输出字节 | device avg ms | sync ms | 块结构 | 结果 |
|---|---|---|---|---|---|---|---|
| 1 | convnext_block | 440 | 307200 | 36.354 | 34.406 | 4 行块×30 行（0–30/30–60/60–90/90–120），每块输出 76800 B | PASS |
| 2 | convnext_block | 440 | 307200 | 39.728 | 39.762 | 同上 | PASS |
| 4 | fasternet_block | 274 | 153600 | 24.326 | 24.543 | 2 行块×30 行（0–30/30–60），每块输出 76800 B | PASS |
| 5 | fasternet_block | 274 | 153600 | 24.638 | 25.336 | 同上 | PASS |
| 7 | fasternet_block | 299 | 76800 | 15.815 | 16.132 | 单图（行未分块；`l1_split` 2×64） | PASS |
| 8 | fasternet_block | 299 | 76800 | 15.844 | 16.080 | 同上 | PASS |
| 10 | fasternet_block | 274 | 153600 | 25.374 | 25.321 | 2 行块×30 行 | PASS |
| 12 | convnext_block | 440 | 307200 | 39.679 | 40.069 | 4 行块×30 行 | PASS |

行分块（`cnb_row_chunks`/`fnb_row_chunks`）：CNB 对 [0,120) 找最大块高 hc（本例 30），
再均分成 4 块；FNB [0,60) 均分 2×30。`build_cnb_chunk_ir` 对 L0 3×3 手工零填充
([hc+2,W+2,C]，pad=0) 使单图 conv 不触碰 stock 512 KiB 限制；残差用未填充中心行
`xc=x[r0:r1]`。`build_fnb_chunk_ir` 同构，输出各块 concat 成完整输出（`xp%d`/`xc%d`/`x%d`
作为输入，块输出 `q_pNNcR0...`）。`build_body_ir` 在 `max(_cnb_conv_sums) >= 0x80000`
（或 FNB 对应值）时自动走分块图入口；否则单图。

### 7.3 根因与 workaround（320×240 首次失败的定位）

1. **stock convSplitHW f16 在 OC > 64 时输出损坏（触发器比原先记录的复杂）**：320×240 FNB
   （H=40,W=80,C=64）p07/p08 首次设备 FAIL（p07 36330/76800、p08 35667/76800 与
   npz/ref/host 不一致），首个分叉 buffer 是 L1 1×1 expand（16→128 / 32→128 的 1×1
   conv）。当时探针（`/tmp/xmnpu_fsr402_body_e2e/probe/`）记录 W=40 时 OC=80/96/112/128
   全坏、W=24 时 OC=96/128 坏、W=56 OC=128 坏、OC≤64/W=8/W%16==0 通过，于是用了
   `l1_split = (w % 16 == 8 and w > 8 and oc1 > 64)`。
   **480×360（task-20）修正**：H=23,W=60,C=16,OC=128 的 1×1 conv 也损坏（坏区为 16 对齐
   阶梯，oc 块按 64 周期重复；oc16–31/80–95 全好，其余 part 坏；坏值越界）。设备探针
   （`/tmp/xmnpu_fsr402_scale/probe_conv.json`）：H=4,C=16,OC=128 时坏 W=36,52,56,60,68,
   72,76，好 W=8,12,16,20,24,28,32,40,44,48,64,80；H=23 时 W=40/60 坏、W=32/48/64 好；
   OC=64 对 H=4/23、W=40/60/32/48/64、C=16/32/64、1×1/3×3 全部通过；OC=80/96/112 在
   W=60 坏；3×3 OC=128 通过。结论：触发器依赖 (H,W,OC) 组合而非简单 W%16==8，但
   **OC ≤ 64 在全部探针中均安全**。修复：`l1_split = (oc1 > 64)`（恒拆 ≤64，`chunk=64`），
   每块独立 `conv_digitized` + 加法树 + affine + requant；L2 直接消费这些通道块（见
   `build_fnb_ir`/`build_fnb_chunk_ir` 及 `_fnb_conv_sums` 的 l1_split 分支），不引入
   concat。代价：64×40 p07/p08 241→299 节点、p09 317→307；480×360 p07/p08 482→598 节点
   （2 块）；全部形状稳定 PASS。480×360 p07/p08/p09 设备 bit-exact 0 mismatch。
2. **stock conv 的 512 KiB 边界（p5+p6 < 0x80000）**：320×240 CNB L0（3×3, H=120,W=160,
   C=16→16）单图 conv 输入+输出 TMA span 超限（与 notes 中 conv 限制一致，`_conv_sum_f16`
   计算 `p5+p6`）。修复：按行分块（上述 4×30 / 2×30），块内 conv sum < 0x80000；
   手工 halo 保持 3×3 卷积边界正确。p07/p08 的 conv sum 已在界内（单图 299 节点）。
3. 附带发现：`verify_pass_device` 的 `device_ok` 原先只看 `device_vs_npz==0` 且 `adb_rc==0`，
   对 320×240 分块输出还需 `--out-file` 逐块拉取；已改为按 `out_name` 累加/拼接后统一比对
   （单图路径不变）。测试新增 `test_large_shape` 校验分块图、输出拼接等于 golden，并打印
   分块表；`--selftest` 5.45 s 全 PASS。

### 7.4 与其他线的接口说明

- 本任务只增补 `tools/xmnpu_fsr402_body_e2e.py`（`verify_device`/`verify_pass_device`/
  `push_elfs`/`--verify` CLI）、`tools/test_xmnpu_fsr402_body.py`（`test_large_shape`/
  `--skip-large`）、本 note 与 `artifacts/xmnpu/fsr402_body_e2e/`（results.json + 本地
  `emit/` 输出）。未改 `tools/xmnpu_graph_compiler.py` 或 kc-conv/kc-asm 文件；`--verify`
  依赖的 GC 接口均为既有公开函数（`compile_graph/interpret/write_elem_elf/fnv64`）。
- 320×240 分块图的 plan 节点数 274–440、单块输出 76800 B；如集成端（kc-conv stage 2/3）
  用整链 320×240，注意把 body `build_body_ir` 返回的 IR 直接拼到 CT2D/skip 上游（分块时
  输入是各块 `xp%d`/`xc%d`/`x%d`，需由上游 gather/切片准备；块输出按行拼接 i8）。
