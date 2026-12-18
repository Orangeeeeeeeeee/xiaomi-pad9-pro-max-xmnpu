# FSR4.0.2 完整 14-pass 在 O3 NPU 的集成与验证计划（lead，2026-12-18 08:00 草稿）

目标：把 FSR4 4.0.2 `passes_1080.hlsl`（i8_balanced，14 pass）完整编译到玄戒 O3 NPU 上运行，
既能出**精确**（对 fsr4_ref 逐位一致）结果，也给出 stock 近似路线（用于对比/备选）。
本文件是集成交付的计划骨架；各阶段细节见对应 notes，完成后回填。

## 1. 输入/输出与 buffer 尺寸（1080p，NHWC，i8）
| pass | 角色 | 形状 (C,H,W) | 字节 (i8) | 说明 |
|---|---|---|---|---|
| in | 输入 | 7×1080×1920 f16? | 29.0MB (f16) | 来自 prepass，通道 7 |
| p0 | k2s2 conv | 7→16 @540×960 | 8.29MB | f16 输入/输出（pad 7→16） |
| p1,p2 | CNB | 16 @540×960 | 8.29MB | 3x3+1x1+1x1 + ReLU + residual |
| p3 | k2s2 + i8 out | 16→32 @270×480 | 4.15MB | 双 half scale |
| p4,p5 | FNB | 32 @270×480 | 4.15MB | partial 3x3 (group1)+expand/contract+residual |
| p6 | k2s2 + i8 out | 32→64 @135×240 | 2.07MB | |
| p7,p8 | FNB | 64 @135×240 | 2.07MB | partial 3x3 (group2) |
| p9 | FNB+CT2D+skip | 64 @135×240 → 32 @270×480 | 4.15MB | 需 p4? skip 源待确认（manifest：skip 是 pass 输入角色） |
| p10 | FNB | 32 @270×480 | 4.15MB | |
| p11 | FNB+CT2D+skip | 32 @270×480 → 16 @540×960 | 8.29MB | skip 源待确认 |
| p12 | CNB | 16 @540×960 | 8.29MB | |
| p13 | CNB+CT2D | 16 @540×960 → 8 @1080×1920 | 16.6MB | 最终 f16 8ch（输出前两步舍入） |
总计常驻中间 buffer ~50–80MB（可以按生命周期复用）；设备内存足够，但单 subgraph 节点数/描述符/plan 大小
需要在集成时实测（p0 320×240 已用 114 节点/6 块 OK）。

## 2. 分阶段（与 manifest staged_plan / 当前任务对应）
- **Stage 1 — special pass 近似 + p0**：p0（f16 相位 1x1 ×4 + 树和 + 量化）真机 PASS（64×40、320×240 分块）。
- **Stage 2 — 特殊 pass p3/p6/p9/p11/p13**：
  - p3/p6：i8→f16 相位 + 4×1x1 f16 conv + 树和 + per-channel 两半 scale 量化（本地 PASS，真机 blocked）。
  - p9/p11：FNB body（exact i8）+ CT2D（相位 f16 1x1 conv）+ skip add + 两半 scale/per-tensor quant + interleave。
  - p13：CNB body + CT2D（i8→f16 两步舍入）+ interleave。
- **Stage 3 — exact i8 body**：p1/p2/p12 CNB，p4/p5/p7/p8/p10 FNB（partial conv+concat、ReLU、residual、
  两半 per-channel/grouped quant），全部用 stock conv + elem/dense/quant 图组合，目标 0 mismatch vs fsr4_ref。
- **Stage 4 — 精确相位卷积**：自研 f16 1x1 conv（f32 累加）内核替代 stock f16 相位 conv，消除 1-LSB 翻转
  （p0/p3/p6 及 CT2D 的 p9/p11/p13），f32 树和/量化/交错写回，目标全链 bit-exact。
- **Stage 5 — 全 14-pass 集成**：
  - 把 14 个 pass 的图构建拼成一个 `tools/xmnpu_fsr402_full.py`（或 compile+e2e 分离）：
    生成整网 xkg/plan（多 subgraph 或单图），含所有 stock/自研 ELF（elem/phase/dense/quant/conv/gather）。
  - 分块策略：1080p 下单 pass 内部按行分块（p0/p3/p6 已定：p3 25 块、p6 13 块、p0 6 块级别）；
    stage3 body pass 与 CT2D 需要按行分块+halo（3×3 pad1 需 ±1 行；CT2D 输出 2 倍行，需对应输入行），
    并在块间保持 skip 行对齐。
  - 验收：64×40/320×240 本地 host GC.interpret 全链 vs fsr4_ref（exact 路线 0 mismatch）；
    真机（待解锁）bit-exact vs host，并测 720p/1080p 性能。
- **Stage 6 — 性能与交付**：把整网 graph 编译/运行封装成 CLI（如 `tools/xmnpu_fsr402_run.py --shape 1920x1080`），
  同步 SDK/notes/final report；给出与 stock 近似路线、FSR4 Lite 的对比。

## 3. 关键接口/约定（待各任务回填）
- manifest：`artifacts/xmnpu/fsr402_manifest/fsr402_manifest.json`（weights、scalars、decomposition）。
- 参考：`tools/fsr4/fsr4_ref.py`、`artifacts/xmnpu/fsr402_approx/approx_results.json`。
- 图编译器新增节点：`conv`（i8 SDP p17/p18；f16 1x1）、`gather`/`slice`、`dense_*`、`stock_quant_*`、
  `tile_add_f16/f32`、`elem_affine_f32`/`elem_mul_f32`（per-graph ELF）、`phase_deint_f16`/`phase_int_f16`。
- 单图 ELF 写出：stock 除外，elem/phase/dense 的 per-graph ELF 需在产出目录随 plan 一起落盘并推送设备。

## 4. 风险与未解问题（随时更新）
1. 设备当前锁屏且 root 丢失（03:50 重启）；所有真机验证 blocked，恢复后按各 note 命令重跑。
2. phase_deint/phase_int（task-8）与 elem 图节点（task-11）仅本地仿真/interpret 通过，真机行为未验证；
   p3/p6 与 CT2D 路线真机可能需修。
3. p9/p11 的 skip 源、p13 的 CT2D/两步舍入精度、p4/p7 两半 per-channel 输出量化需 stage2/stage3 结果确认。
4. i8 partial conv + copy 通道拼接：stock 无 i8 concat；暂用 Slice/Gather 拼接或分通道写入/重解释方案。
5. stock conv 限制：f16 1×1 `p5+p6<0x80000`；gather outer≤65535；i8 3x3 C/OC 约束、per-channel OC≤224；
   分块时需统一 guard（图编译器/构建脚本）。
6. 精确路线自研相位卷积（task-14）是最大新增内核工作量；若设备解锁前无法真机调通，至少交付仿真+设计。

## 5. 验证门（每次阶段交付）
- host 参考对拍（fsr4_ref / approx primary）→ 误差表与 mismatch 表写 notes。
- 本地图编译回归（test_xmnpu_*.py --local-only）保持全 PASS。
- 真机（解锁后）：`--verify` 逐字节 PASS、记录 launch/DeviceSync 时间与节点数。
- SDK 同步（tools/notes/artifacts/src）与 status note 更新、README 增补。

## 6. 真 exact 语义定位（2026-12-18 08:52 修订）

此前 p0/p3/p6/CT2D 的近似路线以 `approx f32sum` 为参考对拍，f32sum 仅是诊断模型，与 `fsr4_ref` 真 exact 语义不同：
- **p0**：f16 x/w→f32，按 ky/kx 顺序、每通道成对 `(x[c0]*w[c0] + x[c0+1]*w[c0+1])` 加到 acc（顺序累加），
  `v=(acc+b)*f32(1/out_scale)` → RNE int8。树和/一次乘合并均可能在边界产生 1 LSB 差异。
- **p3/p6/CT2D（i8×i8 卷积）**：参考 `conv2d_int32` 精确 int32 累加 → `acc_f32`；`v=(acc_f32*ws)*isc + b`
  （两次独立 f32 乘法，不可合并为 ws*isc）；CT2D：`ct_scale = f32(base_scale)*f32(ws)`，`v=acc*ct_scale+b`；
  skip：`v += skip_f32 * skip_scale`（在 bias 之后独立舍入）；再乘 `f32(1/out_scale)`（或 per-half）RNE。
  **精确实现建议**：exactconv 增加 i8 权重模式（B 传原始 w_i8，s8→f32 加载），x 仍 i8→f16→f32；
  f32 整数积与和 ≤ ~2.1e6 < 2^24，与 int32 累加逐位相同，加法顺序无关；epilogue 按上述顺序用独立 f32 乘/加
  （bias、两个 scale 在 kernel 内或 elem 两节点实现，禁止合并乘）。
- **CNB/FNB body**：int32 卷积 → `(acc*ws)*isc+b`；residual `v += res_f32*scale`；`v *= f32(1/out_scale)`；
  RNE；ReLU `rint_u7`；FNB partial conv 先 `s0=f32(quantScale0)*f32(w_scale)` 合并再 `acc*s0+b0`；
  copy 通道直接拷贝 i8；concat 为 i8 拼接（Slice/Gather 或目标缓冲区直写）。
- **p13**：`a16 = f16(acc*ct_scale + b3)`（先 f32 乘加，再一次舍入 f16），`out = f16(a16 + f16(b3))`
  （两次 f16 舍入），相位交错写回 f16 输出。
- **参考数据**：`tools/fsr4/tests/fsr4_ref_{64x40_seed0,320x240_seed7}.npz`（input、pass00..13、scales）；
  必要时应增加更多/自然图测试 seeds（重跑 tools/fsr4/fsr4_ref.py 生成）。

**现阶段两条路线**：
1) 精确路线（目标与 fsr4_ref 全链 bit-exact）：自研 exactconv（i8 权重/顺序累加变体）+ elem/dense/quant 的精确
   浮点顺序组合；body pass 需验证 stock conv 的 SDP 运算顺序是否与参考 `(acc*ws)*isc+b` 一致（如不一致，
   可让 conv 关闭/简化 epilogue 输出 int32→f32 或 acc 变换，再由 elem 精确复现顺序；或扩展自研 conv）。
2) 近似/性能路线（stock 1x1 相位分解 f16 + primary 图）：现 p0/p3/p6/CT2D 真机 PASS（vs f32sum），
   但在 320x240 整链因 p6 3 点 1LSB 翻转被 p7/p8/p10 放大到 ~11.6% 最终像素差异，仅作性能参考/备选。

验收更新：Stage 4/5 精确路线统一以 `fsr4_ref` 真 exact 为 0 mismatch 基准；近似路线单独报告误差表，不混用
「exact」命名。task-15 已按此修正（kc-asm）。
