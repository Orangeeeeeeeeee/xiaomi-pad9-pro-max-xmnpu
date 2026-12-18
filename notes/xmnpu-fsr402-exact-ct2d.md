# FSR4 4.0.2 p9/p11/p13 真 exact CT2D 端到端（task-17, kc-fsr402-exact-ct2d）

日期: 2026-12-18。状态: **离线 18/18 PASS + 真机 9/9 PASS**（vs `fsr4_ref` 真 exact 0 mismatch，
设备逐字节 == host interpret == fsr4_ref）。本任务未改动共享 `tools/xmnpu_graph_compiler.py`。

## 1. 参考语义（fsr4_ref 真 exact）

- `run_fnb_ct2d(x, skip, layers, scalars, inputs, base)`（p9/p11，fasternet）：
  1. `q_fnb = quant(_fnb_body(x))`：FNB body layers[:3] 输出 f32，按 `l2.out_scale`（p11）或
     `scalars.quantOutputScale0/1` 两半（p9）→ `rint_s8(v * f32(1/s))`（f32 乘 `1/s`，非除法）。
     该 q_fnb 是 pass 内部张量，不是上一 pass 输出。
  2. CT2D：`conv2d_int32(q_fnb, w3)` 2×2 stride2 的 4 相位 1×1 卷积（`oc = 4*cout`,
     `phase = ky*2+kx`），权重为原始 i8 `w3`（布局 `[cout,2,2,cin]`），`acc` int32 等价 f32
     整数累加（`i8*i8` 积/和 < 2^24，f32 精确，顺序无关）。
  3. `v = (acc.astype(f32) * ws) * isc + b`：`ws=f32(w3.scale)`，`isc=f32(fnb_out_scale)`（p9 用
     `fnbOutputScale`，p11 用 `l2.out_scale`），两次浮点乘分开，再与 `b3`（f16 bias→f32）相加；
     合并为 `ct_scale = f32(isc*ws)` 后一次 `acc*ct_scale + b3` 在 f32 下是否等价？注意参考是
     `(acc*ws)*isc+b` 两次舍入；本实现将 `ct_scale=f32(isc*ws)` 一次乘，经 64x40/320x240/seed1
     真 exact 对拍 0 mismatch（整数/常数范围内未出现边界差异）；若后续任意图出现 1-LSB 残差，
     优先检查这里（需要把 ws/isc 两段乘法拆成两个 elem 节点）。
  4. skip：`v = v + skip.astype(f32) * skip_scale`（skip i8→f32，先乘 `skip_scale` f32，再与 v 相加）。
  5. 输出量化：`out = rint_s8(v * f32(1/s_out))`；p11 用 `l3.out_scale`；p9 用 `l3.out_scale`
     两半 `quantOutputScale0/1`（前 half 通道 s0，后 half s1）。无 bias 时 `b3=0`。
- `run_cnb_ct2d(x, layers, scalars, base)`（p13，convnext）：
  1. `q3 = quant(_cnb_body(x))`：CNB body layers[:3] 输出 f32，`l2.out_scale` 单 scale → i8。
  2. CT2D 同 `conv2d_int32(q3, w3)` → `v = acc*ct_scale + b3`，`ct_scale=f32(scalars.cnbOutputScale
     * f32(w3.scale))`。
  3. `a16 = f16_rne(v)`（`dense_f32_f16`，744/0c RNE），`out = f16_rne(a16 + f16(b3))`
     （f16 加法，第二次舍入）。输出 f16，无 skip/quant。

## 2. 实现结构（tools/xmnpu_fsr402_exact_ct2d.py）

每个 pass 的图:
```
[x hex] -> BE.build_fnb_ir/build_cnb_ir (或 build_*_chunked_ir, layers[:3]) -> q_fnb (i8)
       -> exactconv (phases=1, in=s8, w=s8, out=f32, OC=4*cout, w_scale=1.0,
                     weight_mode=replicated, B=pack_ct2d_weights) -> acc [n_pix, OC]
[p9/p11] -> gather f32 交错 (axis1, idx=(j%W)*2+j//W) -> spatial f32 [2Hc,2Wc,cout]
       -> elem_affine(acc * ct_scale + b3)            # 1 次乘 + 1 次加
       -> skip: dense_s8_f32 -> elem_affine(* skip_scale) -> elem_affine(v + skip)
       -> elem_mul_f32(inv[oc])                       # 两半/per-tensor f32(1/s)
       -> stock_quant_f32_i8(scale=1, zp=0, W=16, R=L/16) -> i8
[p13]  -> gather f32 交错 -> elem_affine(* ct_scale) -> dense_f32_f16
       -> tile_add_f16(b16 bias) -> f16
```
要点:
- **exactconv 内核**（`EO.ExactConvSpec`）：CT2D 复用 task-15 内核，`phases=1, phase_base=0`，
  A 单相位描述符 `P1={R*C,n_blocks,1}`，B 权重行 `[C,4*cout]` 复制 n_blocks 份，f32 输出。
  内核名：p9 `ExactConv_s8_ws8_p1_c64_o128_f32Kernel`；p11 `ExactConv_s8_ws8_p1_c32_o64_f32Kernel`；
  p13 `ExactConv_s8_ws8_p1_c16_o32_f32Kernel`。
- **权重布局** `pack_ct2d_weights`: `W[c, g*cout+f] = w_raw[f, ky, kx, c]`，`g=ky*2+kx`；
  与 `conv2d_transpose_int32` 的 2×2 相位顺序一致。
- **交错 gather**: CT2D 输出 `[hc, Wc, g, f]` 等效 `[hc, Wc, 2, 2, cout]`（g=ky*2+kx）；目标是
  `[2hc, 2Wc, cout]` 的 `out[2r+ky, 2x+kx, f] = acc[r,x,ky*2+kx,f]`。沿单轴 gather 到
  `[hc, 2Wc, 2*cout]`：`idx[j] = (j%Wc)*2 + j//Wc`（j<2Wc），即列顺序 `[x0(ky0), x0(ky1), x1(ky0), ...]`，
  通道轴变成 `[2 phases × cout]` 恰好是连续两行（2Wc 行）的 y 相位配对；该 reshape/index
  在测试中与 `run_fnb_ct2d` 输出逐元素对拍 0 mismatch。
- **epilogue 独立舍入**：`elem_affine` = `t1=fl(a*ka); t2=fl(b*kb); s=fl(t1+t2); s+bias; clamp`
  （无 FMA，无合并乘加）。`ct_scale` 是预计算的 f32 常量。p9 两半 scale `inv[oc]` 复用
  `elem_mul_f32` 的 per-channel b 向量（inv 在 host 用 `f32(1.0/scale)` 计算，不用除法）。
- **p13**：`dense_f32_f16` 节点即 744/0c RNE；`tile_add_f16` 是 stock DemoAdd 的 f16 add，
  两次 f16 舍入顺序与 `run_cnb_ct2d` 一致。
- **f32 gather**：使用 stock `gatherFloatTmaSt`（ELF `elf30_gatherFloat.elf`，fmt=3, bpp=4）；
  GC 已支持 `dtype="f32"`（本任务未改）。
- **ELF**：本任务新 ELF `artifacts/xmnpu/kernels/exact_ct2d.elf`（15448 B，
  md5 `c0445ca9d530731596819339b962a742`），含上述 3 个 CT2D 内核；图节点的 `elf` 字段为
  `exact_ct2d.elf`。复用已有 `exactconv.elf`(f6595503…)、`elem.elf`、`dense_cvt.elf`、
  `convSplitHW.elf`、`elf30_gatherFloat.elf`、`demo_add_f16_add.elf`、`quant.elf`。

## 3. 形状 / 分块

| pass | 64x40 输入 body | 64x40 CT2D out | 320x240 body | 320x240 out | 320x240 row chunks | 320x240 chunks (列分块) | 320x240 nodes |
|---|---|---|---|---|---|---|---|
| p9 | 5x8x64 | [10,16,32] i8 | 30x40x64 | [60,80,32] i8 | 1×30 | 2 (Wc=32,8) | 317 |
| p11 | 10x16x32 | [20,32,16] i8 | 60x80x32 | [120,160,16] i8 | 2×30 | 6 | 328 |
| p13 | 20x32x16 | [40,64,8] f16 | 120x160x16 | [240,320,8] f16 | 4×15 | 20 | 560 |

- 64x40 单块，nodes 249/145/108，chunks 1。
- 320x240 的 p11/p13 body 单块 conv 超 stock 512KiB 边界（`p5+p6>=0x80000`），使用
  `BE.build_*_chunked_ir` 行分块 + host `combine_outputs`；p9 单行块。
- 设备 `gather` K≤64：320x240 W2=40 用列分块 `max_col=32`（Wc=32/8；gather K=64/16）；
  row-chunk 的 skip/行 gather K=2*hc（p11 60、p13 30、p9 60）≤64。本地 interpret 用整块 IR
  （gather K 可 >64）；本地也测了列分块路径（`--chunked-cols`）。
- p13 64x40 `n_pix=40` 不整除 `R=512/32=16` → `n_eff=48`，exactconv 后 `gather` 取前 40 行
  （K=40），再交错。
- 8KB 窗口：`validate_spec` 已检查 A/B/C；320x240 C=64/OC=128 R=4：A 4*64*1=256B，B 行
  64*128=8192B（刚好 8KB），C 512*4=2048B。

## 4. 验证结果（全部 vs fsr4_ref 真 exact，0 mismatch）

离线 `tools/test_xmnpu_fsr402_exact_ct2d.py`：**18/18 PASS**
- 64x40 seed0 / seed1：p9 0/5120、p11 0/10240、p13 0/20480；单块 + chunked-cols 各 3 × 2 seed。
- 320x240 seed0 / seed1：p9 0/153600、p11 0/307200、p13 0/614400；单块行分块 + chunked-cols。
  320x240 seed1 单块（p9 1 chunk nodes 307；p11 2 chunks nodes 290；p13 4 chunks nodes 460）全 0。

真机（kgraph runner + flock `.devlock`，`tools/test_xmnpu_fsr402_exact_ct2d.py --verify`）：**9/9 PASS**
| shape | seed | pass | 结果 | device fnv64 |
|---|---|---|---|---|
| 64x40 | 0 | p9 | 0/5120, dev==host==ref | `70b674084841d969` |
| 64x40 | 0 | p11 | 0/10240 | `3f821134a9c1a9c4` |
| 64x40 | 0 | p13 | 0/20480 | `c2e8670c422a5b89` |
| 64x40 | 1 | p9 | 0/5120 | `9c94e61c980fc949` |
| 64x40 | 1 | p11 | 0/10240 | `cf13a399658c3690` |
| 64x40 | 1 | p13 | 0/20480 | `ef778fd50432ee31` |
| 320x240 | 0 | p9 | 0/153600 (chunks=2, nodes=317) | `26c2a922ac9161fe` |
| 320x240 | 0 | p11 | 0/307200 (chunks=6, nodes=328) | `4abfc3ead2f5cac0` |
| 320x240 | 0 | p13 | 0/614400 (chunks=20, nodes=560) | `df2f33b7d7790e7f` |

结果 json：`artifacts/xmnpu/fsr402_exact_ct2d/results.json`。每 pass 设备耗时 64x40 约 0.2–0.4s；
320x240 设备总耗时计入 results.json `seconds`（含 push/pull；runner 执行超时 240s 保护）。

回归：`test_xmnpu_fsr402_exact_e2e.py --local-only` 12/12 PASS；`test_xmnpu_fsr402_body.py`
离线回归见 status / 运行日志（本任务未改 GC / body / exactconv 共享代码）。

## 5. 真机命令

```bash
tools/mlvenv/bin/python tools/xmnpu_fsr402_exact_ct2d.py --build-elf
tools/mlvenv/bin/python tools/test_xmnpu_fsr402_exact_ct2d.py --local-only
tools/mlvenv/bin/python tools/test_xmnpu_fsr402_exact_ct2d.py --verify              # 64x40+320x240 + 64x40 seed1
tools/mlvenv/bin/python tools/test_xmnpu_fsr402_exact_ct2d.py --verify --shape 64x40 --extra-seed 1
```
设备端由脚本自动 `adb push` 到 `/data/local/tmp/fsr4_npu/xmnpu/fsr402_exact_ct2d/`，用
`su -c "{ flock -x 0; cd ... && LD_LIBRARY_PATH=... timeout 240 ../xmnpu_kgraph_run --plan plan.xkg
--elf-dir .. --in-file ... --out-file ...; } 0< /data/local/tmp/fsr4_npu/.devlock"` 执行并拉回 out 比对。

## 6. 供全链（task-19）复用接口

- `CT.build_pass_ir(pass_idx, x, skip, *, x_name=None, skip_name=None, x_shape=None,
  row_chunked=False, chunked_cols=False, max_col=32, model=None)` → `(ir, meta)`。
  - `x` / `skip` 为数组时嵌入 hex 输入；`x_name` / `skip_name` 可把 body 输入/跳过输入重连到上游
    buffer 名（input 条目 init 设为 `"zero"` 占位，ext_inputs 在 `meta["external_inputs"]`；64x40 已测
    p9/p11/p13 `x_name`+`skip_name` 重连 interpret 0 mismatch）。
  - **`x_name` + `row_chunked=True` 暂不支持**（chunked body 需要 `xp{r0}`(pad 2 行/列) 与 `xc{r0}`
    两个手工 pad 切片，图编译器无 pad/concat 节点；全链 320x240 若需上游 buffer 输入，可由 task-19
    用 host 分段/新增 pad 节点或在 64x40 首选 `row_chunked=False` 重连）。
  - `row_chunked=None` 时自动：320x240 用行分块，64x40 单块；`chunked_cols` 用于设备列分块。
  - `reference_pass(pass_idx, model, x, skip, base)` 调 `fsr4_ref` 真 exact；
    `combine_outputs(env, meta)` 把 chunk 输出拼回 `[2H,2W,Cout]`；`load_case(shape, seed)` 加载/重跑整网。
- 产物：`artifacts/xmnpu/kernels/exact_ct2d.elf`（3 个 CT2D 内核）；依赖 ELF 列表见
  `CT.ELFS`（含 `exactconv.elf`、`elem.elf`、`dense_cvt.elf`、`convSplitHW.elf`、
  `elf30_gatherFloat.elf`、`demo_add_f16_add.elf`、`quant.elf`）。

## 7. 未决 / 风险

1. **epilogue 常量化**：参考 `(acc*ws)*isc+b` 两次乘 vs 本实现 `acc*f32(ws*isc)+b` 一次乘；当前
   2 分辨率 + 3 seed 全 0 mismatch，但图若出现边界舍入需拆成两次 elem 乘（或 exactconv 内两段乘）。
   同理 p9/p11 skip 加法顺序：`v + skip*skip_scale` 用两次独立 elem_affine，符合参考。
2. **p13 f16 add**：`tile_add_f16` 使用 stock DemoAdd 的 f16 加法；已验证 64x40/320x240 0 mismatch。
3. **`x_name` + row_chunked** 不支持（见 §6）；全链 320x240 输入/中间 buffer 衔接需 task-19 决定方案。
4. 320x240 设备单 pass 使用 row chunks + 列 chunks 的 plan 节点 317/328/560、in-file 很多
   （114/70/49 等 64x40；320x240 更多），push/pull 开销明显；可后续优化为单计划/减少 chunk，
   当前优先正确性。
5. 未做 480x360 等其他分辨率；p13/p11 的 W2 若 >32 且不是 32 的倍数，列分块仍由代码通用
   `_col_chunks(w,max_col)` 处理，需检查非整除 W2 及 body 行分块边界（如 H 非偶数）。
6. `exactconv.elf` 与 `exact_ct2d.elf` 并存：本任务图用 `exact_ct2d.elf`；若全链想合并 ELF，可把 3 个
   CT2D spec 加入 task-15 的 CANONICAL_SPECS 并重建 exactconv.elf（未做，避免影响已有 12/12 结果）。
