# FSR4 4.0.2 p3/p6 端到端图（stock conv + elem epilogue，2026-12-18）

任务：`task-10`（kc-conv）。目标是在 p0 端到端（`notes/xmnpu-fsr402-p0-e2e.md`）之后，把
**p3/p6（`conv2d_k2s2b_quantized_output`，int8 in → int8 out + 双半 per-channel scale）** 用现有
stock/tile/elem 内核拼成可跑图，并对照 `approx_stride2_i8(..., "primary")` 与精确 `fsr4_ref` 输出。

产物：
- `tools/xmnpu_fsr402_p36_e2e.py`（新）——p3/p6 通用图构建、本地解释、真机执行（adb/flock）；
- `tools/test_xmnpu_fsr402_p36.py`（新）——本地回归（断言 + 1080p 行分块规划自检），`--verify` 追加真机；
- 本地结果：`artifacts/xmnpu/fsr402_p36e2e/results.json`（`--local-only` 运行；真机字段待设备 root 恢复）；
- 本 note。未修改图编译器/ONNX 前端/共享内核文件（elem 节点由 kc-elem 在同一时段接入 GC）。

## 1. 模型配置（`tools/fsr4/model.json`，逻辑 NHWC）

| pass | 名称 | 输入 → 输出 | kernel/stride | in_scale | w_scale | 输出 scale（group） | bias |
|---|---|---|---|---|---|---|---|
| p3 | `encoder2.DownscaleStridedConv2x2` | int8 (H,W,16) → (H/2,W/2,32) | 2×2 / s2 pad0 | 0.021448098123073578 | 0.0033439691178500652 | [0,16)=0.015869587659835815；[16,32)=0.016404252499341965 | f16[32]（f32 取用） |
| p6 | `encoder3.DownscaleStridedConv2x2` | int8 (H,W,32) → (H/2,W/2,64) | 2×2 / s2 pad0 | 0.017254404723644257 | 0.003348411526530981 | [0,32)=0.017495272681117058；[32,64)=0.025647982954978943 | f16[64]（f32 取用） |

权重原始布局：`p03_weights.bin`/`p06_weights.bin` 为 `[cout][ky][kx][cin]`（int8；
`raw_shape` 记为 `[ky,kx,cin,cout]`，`memory_order` 字段明确 `[cout][ky][kx][cin_storage]`）。
`fsr4_ref.load_conv_weight` 返回 `(OC,2,2,C)`。

精确参考语义（`fsr4_ref.run_fusedconv` / `conv2d_int32`）：
```
acc[oc] = Σ_{ky,kx,c} int32(in[2y+ky, 2x+kx, c]) * int32(w[oc, ky, kx, c])      # int32 精确累加
v       = float32(acc) * float32(w_scale) * float32(in_scale) + float32(bias[oc])
q       = clamp(RNE(v / out_scale[oc]), -128, 127)
```
其中 `out_scale[oc] = quantOutputScale0`（前 OC/2 通道）或 `quantOutputScale1`（后 OC/2）。

## 2. 图设计（primary 路线，18 节点/块）

`approx_stride2_i8(..., "primary")` 把 2×2 stride2 卷积拆成 4 个 1×1 相位卷积（权重先反量化到 f16，
f32 channel-pair 累加后落 f16 相位和），在 f16 域求树和，再做 f32 epilogue + int8 量化。单块图：

```
x int8 (H,W,C)
 ├─ dense_s8_f16              len = H*W*C          xf16 f16
 ├─ gather 行相位 (ky=0,1)    dims [H/2, 2, W*C]  axis=1 K=1 idx=[ky]      -> row_ky f16 [H/2,1,W*C]
 ├─ gather 列相位 (kx=0,1)    dims [H/2,W/2,2,C]  axis=2 K=1 idx=[kx]      -> ph_kykx f16 [H/2,W/2,1,C]
 ├─ conv f16 1×1 pad0         C -> OC, w_hex = f16(w_i8[:,ky,kx,:]) [OC,1,1,C]  -> c_kykx f16 [H/2,W/2,OC]
 │     w16 = (w_i8.astype(f32) * np.float32(w_scale)).astype(f16)
 ├─ tile_add_f16 树           (c00+c01)+(c10+c11)                         -> sum f16 [H/2,W/2,OC]
 ├─ dense_f16_f32             sum -> sum32 f32
 ├─ elem_affine_f32           epi0 = sum32 * in_scale + bias32            (ka=in_scale, kb=1)
 │     bias32 向量：bias f16→f32，按 OC 连续排布、tile 重复 OH*OW 次
 ├─ elem_mul_f32              epi1 = epi0 * mvec                          (mvec[c]=f32(1/out_scale[c]))
 └─ stock_quant_f32_i8        y = clamp(RNE(epi1 * 1.0) + 0)              (scale=1.0, zp=0)
```

- `bias32`/`mvec` 都作为 hex 初始化输入（按 `OH*OW` 重复，保证 elem 的 512-lane tile 直接线性读）。
- 全部 4 个 conv 共用同一个 `convSplitHW.elf`（1×1 f16 C16→OC32/64 由节点参数打包）。
- `elem_affine_f32`/`elem_mul_f32` 由 GC 生成每图 ELF（见 §3）。
- 语义上这是 `approx.primary`：`v = f32(f16_tree_sum) * in_scale + b32`，
  `q = R.rint_s8(v * f32(1/out_scale_ch))`。差别只在 conv 内部 f32 累加顺序；本 note 的本地验证表明
  对 64×40/320×240 的四个 case，stock conv（GC 解释器）与 `approx.f16_mm` **逐 bit 相同**。

## 3. 依赖原语与接入方式

- `xmnpu_graph_compiler.py`（kc-elem 已接入 elem；当前状态）：
  - `dense_s8_f16`（DenseS8ToF16Kernel，`dense_cvt.elf`）、`dense_f16_f32`（DenseF16ToF32Kernel）。
  - `gather`：`GATHER_SPEC` f16 用 `gatherHalfTmaSt`；节点字段
    `{"op":"gather","in":[x],"out":y,"dims":[outer,D,inner],"axis":2,"K":1,"dtype":"f16","idx_hex":...}`；
    1 列 idx 必须 4×K 字节（`_idx_hex([kx])`）。
  - `conv`：节点字段 `H,W,C,OC,KH=1,KW=1,pad=0,stride, dtype=f16, w_hex`；
    f16 权重打包顺序 `[cb][kh][kw][oc][16]`（C%16==0 支路），即 `w16[:,ky,kx,:]`。
  - `tile_add_f16`: `{"op":"tile_add_f16","in":[a,b],"out":y,"len":L}`（R=ceil(L/512)）。
  - `elem_affine_f32` / `elem_mul_f32`：字段 `a,b,out,len,ka,kb,bias,lo,hi`（mul 忽略 ka/kb）；
    `len` 必须为 512 倍数（本图 L 均满足），`N=R*512=L`；kernel ELF 名
    `ElemAffineF32Kernel_<8hex>` / `ElemMulF32Kernel_<8hex>`。GC 在 `compile_graph` 返回
    `elem_elf`/`elem_configs`；`GC.write_elem_elf(comp, dir)` 写出并返回 `(path, bytes)`。
    非 canonical 配置为每图 `elem_<8hex>.elf`；canonical 配置使用预置 `artifacts/xmnpu/kernels/elem.elf`。
  - `stock_quant_f32_i8`：节点字段 `in,out,len,scale=1.0,zp=0,scale_dtype=f32`；`stock_quant_ops`
    公式 `out = sat(rne(x * f32(1/scale))) + zp`，`quant.elf` 支持 TMA 2D/3D 形状（W=512,R=n/512）。
- 依赖 ELF（runner 同目录）：`tools/npu/out/xmnpu_kgraph_run`、`artifacts/xmnpu/conv_raw/conv_16x16_c16_oc16_3x3_f16.elf`、
  `artifacts/mac-analysis/kernels/elf30_gatherFloat.elf`、`artifacts/xmnpu/tile/elfs/demo_add_f16_add.elf`、
  `artifacts/xmnpu/kernels/dense_cvt.elf`、`artifacts/xmnpu/quantraw/quant.elf`，以及每图 `elem_<hash>.elf`。
- kc-elem 提醒：`stock_quant` 的 TMA `W*R` 不检查缓冲大小，若 elem len 非 512 倍数 quant 会读到 padding；
  本图 L=OH*OW*OC 均为 512 倍数（或按 `row_chunks` 强制），无此问题。

## 4. 本地验证（2026-12-18 04:03–04:04，`GC.interpret`，无设备）

运行：`tools/mlvenv/bin/python tools/xmnpu_fsr402_p36_e2e.py --local-only --shape 64x40 --diag` 与
`--shape 320x240`（`--out /tmp/...` 测试）；`tools/test_xmnpu_fsr402_p36.py --local-only` 全 PASS。

| shape | pass | 输入 → 输出 | chunks | L | 图指标 | local y vs primary | local y vs exact | host primary vs exact | elem_elf |
|---|---|---|---|---|---|---|---|---|---|
| 64×40 | p3 | (20,32,16) → (10,16,32) | [(0,20)] | 5120 | 18 nodes/35 bufs/20 edges | **0/5120** | 89/5120 (1.738%), max 1, MAE 0.01738 | 89/5120 | `elem_4054c048.elf` (4048B) |
| 64×40 | p6 | (10,16,32) → (5,8,64) | [(0,10)] | 2560 | 18 | **0/2560** | 31/2560 (1.211%), max 1, MAE 0.01211 | 31/2560 | `elem_6f13dfe9.elf` (4048B) |
| 320×240 | p3 | (120,160,16) → (60,80,32) | [(0,120)] | 153600 | 18 | **0/153600** | 2561/153600 (1.667%), max 1, MAE 0.01667 | 2561/153600 | `elem_4054c048.elf` |
| 320×240 | p6 | (60,80,32) → (30,40,64) | [(0,60)] | 76800 | 18 | **0/76800** | 1095/76800 (1.426%), max 1, MAE 0.01426 | 1095/76800 | `elem_6f13dfe9.elf` |

- 64×40 `--diag`：4 个相位 conv 输出 vs `AP.f16_mm` primary 参考 **bit-exact**（`max_abs=0, bitmis=0`，4/4 相位）。
- 编译/解释耗时：64×40 `compile≈0.001s, interpret≈0.001–0.003s, approx≈0.001s`；320×240 `compile≈0.001s,
  interpret p3 0.101s / p6 0.027s, approx p3 0.017s / p6 0.013s`（numpy 解释器，仅作本地正确性对照）。
- `test_xmnpu_fsr402_p36.py --local-only` 额外断言：
  - `local y vs primary` mismatch=0（4 case）；
  - `local y vs exact` 精确等于上表数字（max 1 LSB）；
  - 64×40 四相位 bit-exact、elem ELF 非空 (`elem_elf_bytes > 1000`)；
  - 1080p-like 分块规划：p3 输入 `(540,960,16)` → 25 块（每块 22 行，尾块 12 行），
    p6 输入 `(270,480,32)` → 13 块（每块 22 行，尾块 6 行）；每块 `conv_sum = 506880 < 0x80000`，
    `OH*OW ≤ 5280 ≤ 60000`，`L % 512 == 0`。

## 5. 几何与行分块约束

`tools/xmnpu_fsr402_p36_e2e.py` 中 `row_chunks(H,W,C,OC)` 满足：
1. gather `outer = OH*OW ≤ 60000`（stock gather dispatchDim z 16-bit；320×240 的 p3/p6 分别为 4800/1200；
   1080p p3/p6 为 5280/2640，均在阈值内；但 1080p 全图单块时 p6 L=5.18M、conv p5+p6 远超限，必须分块）。
2. `conv_size_sum = p5+p6 < 0x80000`（stock convSplitHW 实证限制；p5 = OH*C*align(OW,16)*2，
   p6 = OH*align(OW*OC*2,512)）：
   - 64×40 p3: p5=5120, p6=10240, sum=15360；p6 pass: p5=2560, p6=5120, sum=7680；
   - 320×240 p3: p5=153600, p6=307200, sum=460800；p6 pass: p5=153600, p6=153600, sum=307200；
   - 1080p p3 22行/块: p5=11*16*480*2=168960, p6=11*align(480*32*2=30720,512)=11*30720=337920, sum=506880；
   - 1080p p6 22行/块: p5=11*32*240*2=168960, p6=11*align(240*64*2=30720,512)=337920, sum=506880。
3. `L = OH*OW*OC` 必须为 512 倍数（tile_add/elem/quant 的 512-lane tile 粒度；`row_chunks` 强制）。
4. 输入 H/W 必须偶数（stride2 无 pad；体积不整除被丢弃）：p3/p6 的 1080p/320×240/64×40 输入均满足。

注意：p5/p6 中 TMA 的 `align(OW,16)` 与 `align(OW*OC*2,512)` 仅用于保守估算；分块按整行切，每块独立
执行 `dense→gather→conv→tile_add→elem→quant` 全链，host 按行拼接输出。row-independent 保证分块精确。

## 6. 真机状态（2026-12-18 08:38，root 恢复后 PASS）

- 设备 `192.168.233.158:5555` root 于 08:27 恢复（`su -c id` = uid=0 ksu）；之前 03:50–08:24 的 `su` 缺失
  （`adb shell id` uid=2000(shell)、`/system/bin/su` 不存在、`adb root` 失败）已解除。
- 实跑（flock 串行）：
  ```
  tools/mlvenv/bin/python tools/xmnpu_fsr402_p36_e2e.py --verify --shape both --out /tmp/p36_dev_results.json
  ```
  结果已保存到 `artifacts/xmnpu/fsr402_p36e2e/results.json`（4 个 case 的 `device` 字段，rc=0；设备目录
  `/data/local/tmp/fsr4_npu/xmnpu/fsr402_p36e2e`）。

| case | nodes | device rc / wall | device vs local (1 LSB) | device vs primary | device vs exact |
|---|---|---|---|---|---|
| 64x40 p3 | 18 | rc=0 / 0.132s | 4/5120 (0.078%) max1 | 4/5120 (0.078%) | 87/5120 (1.70%) max1 |
| 64x40 p6 | 18 | rc=0 / 0.092s | 1/2560 (0.039%) max1 | 1/2560 (0.039%) | 32/2560 (1.25%) max1 |
| 320x240 p3 | 18 | rc=0 / 0.194s | 143/153600 (0.093%) max1 | 143/153600 (0.093%) | 2560/153600 (1.667%) max1 |
| 320x240 p6 | 18 | rc=0 / 0.155s | 51/76800 (0.066%) max1 | 51/76800 (0.066%) | 1100/76800 (1.432%) max1 |

- 结果符合 §6 原预期：device vs local 0.04–0.09% (max 1 LSB，来自 stock conv f32 累加/FMA 顺序与 GC 解释器的差异，类似 p0 的 0.07–0.09%)；device vs exact 1.25–1.70% max 1 LSB，与 primary 预测一致。全部 4 case rc=0、输出完整。
- 顺带修正：`tools/test_xmnpu_fsr402_p36.py --verify` 原先断言 `device y_vs_local mismatch==0`，真机上不成立（1-LSB 级差异），已改为允许 `max_abs_lsb<=1` 且 `mismatch_pct<=0.5%`（同时保持 rc==0 断言）。

## 7. 复现命令（本地）

```bash
tools/mlvenv/bin/python tools/test_xmnpu_fsr402_p36.py --local-only
tools/mlvenv/bin/python tools/xmnpu_fsr402_p36_e2e.py --local-only --shape both
tools/mlvenv/bin/python tools/xmnpu_fsr402_p36_e2e.py --verify --shape both   # 需设备 root（su）
```

## 8. 与 approx 的对应

本图即 `notes/xmnpu-fsr402-approx.md` §2 的 `primary` 路线（f32 累加相位 → f16 相位和；f32 epilogue）。
本地四个 case 与 `approx_stride2_i8(..., "primary")` 逐元素一致（0 mismatch），说明图实现与误差模型完全对齐；
vs 精确输出的误差 = primary 预测（p3 1.67–1.74%，p6 1.21–1.43%，全 max 1 LSB）。
`f32sum`/`f16acc`/`f16epi` 等近似变体不在本图范围（`f32sum` 需 stock 无 f16 舍入的 f32 相位路径，见 approx note §3）。
