# FSR4 4.0.2 fast（近似）14-pass 整链原型 — task-25（kc-elem）

日期：2026-12-18（Round 7）。真机设备：`adb -s 192.168.233.158:5555`（root，全程只写
`/data/local/tmp/fsr4_npu/**` 与 `/tmp`，不 remount/写系统分区；所有 NPU 运行持 `.devlock`）。
写范围：`tools/xmnpu_fsr402_fast.py`、`tools/test_xmnpu_fsr402_fast.py`、
`notes/xmnpu-fsr402-fast.md`、`artifacts/xmnpu/fsr402_fast/`；未修改任何共享模块
（`xmnpu_graph_compiler.py` 等由 kc-conv/kc-asm 维护的文件只 import / 读 plan 文本）。

## 0. 一句话结论

- **一条近似 14-pass 链**：候选“快跑”路线不追求 bit-exact，而用 stock f16 1x1 conv
  （`convSplitHW`）承受 all-1x1 的 CT2D/stride 阶段误差，body 阶段（8 个 pass）复用
  `xmnpu_fsr402_body_e2e` 的精确 int8-digit 分解；14 个 pass 在**一个 kgraph plan** 内串起来，
  跨块拼接用 kc-conv task-22 的 `copy2d` 图节点。
- **本地（CPU 解释，numpy）**：64×40 / 320×240 / 480×360 全部 14 pass **与
  `xmnpu_fsr402_approx.run_chain(primary)` 逐值 0 mismatch**（证明整链搭建/分块拼接没有
  语义错误）；相对 `fsr4_ref` 的最终 PSNR：**47.58 / 49.46 / 51.66 dB**。
- **真机 64×40**：一次 `xmnpu_kgraph_run` 全链跑通（1942 节点/3586 buffer，DeviceSync=0，
  launch 42.2 ms，instantiate 284.5 ms，脚本 device 耗时 1.9 s）；相对 `fsr4_ref`
  **PSNR 47.87 dB、mismatch 20307/20480、max=1.152**（本地 47.58 dB / 20275 / 1.283），
  与本地处于同一误差带、且与 `xmnpu_fsr402_p0-e2e.md` 记录的“p0 f16 路线 device vs 本地
  7/10240 1-LSB 差异级联”一致（见 §5）。
- **真机 320×240**：单 plan（4088 IR 节点 / 7510 buffer / plan 2.58 MB）PASS：PSNR 49.48 dB
  （本地 49.46），mismatch 609180/614400（本地 609110），device_vs_host 804934 字节，
  device_s=7.72 s（见 §5）。
- **真机 480×360**：**两 plan split@9**（A=p00–p09，compiled 6678 节点 / plan 3.84 MB；
  B=p10–p13，compiled 4318 节点 / plan 2.48 MB），配新 runner `--split-nodes 3000
  --no-inspect` PASS：PSNR 51.64 dB（本地 51.66），mismatch 1370645/1382400（本地
  1370170），max=2.77（本地 2.35），device_s=20.25 s，graph-launch avg A 498 ms / B 283 ms
  （instantiate 末次 130 / 213 ms）。期间修掉 p09 CT2D 的 f16 conv 列宽 bug（OC=128 用
  max_col=16；见 §9）。
- **1080p**：只做静态估算（不在本轮构建 plan）：14 pass 合计 **948 个 chunk draw**
  （p0 180 块，每块仅 6 行；p09 30 块）；按 480×360 实测外推 **≈9.4 万 IR 节点、plan ≈64 MB、
  输入 hex ≈1 GB、全部逻辑 buffer 合计 ≈29 GB**；配合 `GC.pack_arena`（§10）设备侧总占用
  可压到 ≈1.7 GB（15.7 GB 设备内存可容纳），瓶颈变成主机 CPU 解释（29 GB 逻辑 buffer）与
  1 GB hex 传输/plan 解析；本轮未实测 1080p 真机（见 §6/§10）。
- **真机 640×480 / 960×544**：单 plan + `GC.pack_arena` + runner `--split-nodes 3000
  --no-inspect` PASS：640×480 PSNR 50.64 dB（本地 50.64），mismatch 2436445/2457600
  （本地 2436718），device_s=14.65 s；960×544 PSNR 50.76 dB（本地 50.78），
  mismatch 4142209/4177920（本地 4141908），device_s=31.47 s（见 §5.3/§9.3）。
- **显存/内存**：逻辑 buffer 2911 MB（480×360）/5197 MB（640×480）/8953 MB（960×544），
  `GC.pack_arena` 后设备侧合计 ≈170/288/492 MB（17–18×↓，见 §10）。

## 1. 14 pass 的路线映射（与 exact 链的差别）

| pass | 模块（复用，只读） | 路线 | 语义/精度 |
|---|---|---|---|
| 0 | `xmnpu_fsr402_p0_e2e.build_ir(..., routes=("primary",))` | gather 相位拆分 + 4× 1×1 f16 conv + tile_add_f16 + f32 epilogue | **近似**（f16 conv 累加与 tile_add_f16） |
| 1,2,4,5,7,8,10,12 | `xmnpu_fsr402_body_e2e.build_cnb_ir / build_fnb_ir` | int8 权重 base16 digit 分解 → f16 小整数 conv → f32 组合 + 标量/向量 epilogue | 数学精确（body 内部 int8 语义 bit-exact；输入来自近似上游） |
| 3,6 | `xmnpu_fsr402_p36_e2e.build_ir` | 相位卷积 + f32 epilogue（digit 分解） | **primary 近似路线**（与 approx primary 定义一致） |
| 9,11,13 | `xmnpu_fsr402_body_e2e`（CT2D 前的 body 部分）+ `xmnpu_fsr402_ct2d_e2e.build_pass_ir` | body 精确；CT2D 的 1×1 conv 用 stock f16 conv（4 phase 叠到通道）+ f32 epilogue | **近似**（p13 是最终误差主项，与 `xmnpu_fsr402-approx.md` 预测一致） |

`xmnpu_fsr402_ct2d_e2e.build_pass_ir` 只造了最后一级 1×1 conv（`layer3`）的节点，CT2D 的
body（`p9b`/`p11b`/`p13b`）由本模块用 `body_model_for(model, pidx)` 复用
`body_e2e` 的 builder 拼出，再喂给 `ct2d_e2e.build_pass_ir(...)`；因此 9/11/13 的 body
部分仍是**精确线**的 body 语义（对上游输入），只有 CT2D conv 是近似。

## 2. 分块与 `copy2d` 拼接（单 plan 内）

约束（已有笔记/实测）：f16 conv 单节点 `p5+p6 < 0x80000`（512 KiB）；gather `outer ≤ 60000`
（`p0` 的 `phase_deint` gather）；stock_quant `R ≤ 32767`（16-bit 行号，`notes/xmnpu-fsr402-scale.md` §1）；
`copy2d` 节点最多 `copy=4096` 元素/段、`copy%32==0`、`src_row/dst_row` 可跨行（由 GC 编译成
subbuf alias 的 512 元素小段序列，见 `notes/xmnpu-fsr402-full-chain.md` / task-22 记录）。

每个 pass 的 chunk 计划由 `plan_pass_chunks(pidx, shapes, model)` 给出（与 `_add_*` 一致）：

- **p0**：`P0E.row_chunks(H,W)`（受 `outer≤60000` 与 conv `p5+p6<0x80000` 限制；64×40 1 块，
  320×240 6 块，480×360 15 块，1080p 180 块每块 6 行）。
- **body passes**：`BE.cnb_row_chunks` / `BE.fnb_row_chunks`（H 行切分；fnb 的 l1 1×1 conv
  OC=128 的 l1_split 判定现为 `oc1 > 64`（task-27 起 body_e2e 三处同步修正，见
  `notes/xmnpu-fsr402-body-e2e.md` §7.3 与本文 §9）。
- **p3/p6**：`p36_plan`（`P36E` 的 `row_ok` 要求 rows 偶数且 `OH*OW*OC%512==0` → rows%4==0，
  conv `p5+p6<0x80000`）。若原 H 不满足，允许把输入 **pad 到 Hpad**（如 480×360 的 p6：
  H=90→Hpad=92，chunk=[(0,48),(48,92)]，有效 OH=45），图输入用零 pad 后的 `x`；输出用
  `copy2d` 裁剪有效行（`src_off=(o0-r0//2)*OW*OC`）。320×240 p6 保持单块 Hpad=60。
- **p9/p11/p13**：`ct2d_plan` 对 CT2D body（`H2×W2×C`，`C=64/32/16`，`cout=4*oc`）做
  **列分块**（`Wc≤32` 保证 gather `K≤64`；p09 的 CT2D conv OC=128 时改用 `Wc≤16`，见 §9）
  和**行分块**（conv `p5+p6<0x80000`、`L=4*hc*Wc*cout%512==0`；非 16 倍数列宽还要求
  `hc≤45`）；每块重建 body 与 epilogue。64×40：p9/p11/p13 均单块；
  320×240：p9 3、p11 3、p13 5；480×360：p9 4（1 行×4 列）、p11 8、p13 16。

块间拼接全部在 plan 内用 `_copy2d(src, out, dtype, src_off, dst_off, rows, copy, src_row, dst_row)`
完成（不经过 host）：p0/p36 的 out 先由 `copy2d` 写入同一输出 buffer 的对应偏移（GC 让 out
buffer 零初始化，超出写区的区域保持 0；多个 copy2d 的位于同一 buffer 时由 plan 的
`out_bytes`/alias 机制拼起来）。对 p13（输出 H×W×8 f16）与 p9/p11 同理。

`copy2d` 节点字段（GC 编译）：`op="copy2d"`，`src/out` 为 buffer 名，`dtype ∈ {u8,f16,f32}`，
`src_off/dst_off/rows/copy/src_row/dst_row/out_bytes`（元素单位）。GC 编译时把每段
`copy>4096` 或跨 stride 的情况拆成 512 元素段 + `alias`（`comp["aliases"]`，480×360 共 3585 个），
真机 runner 里体现为 `n*_copy2d_0..7` 子节点。

## 3. 本地对拍结果（`tools/mlvenv/bin/python tools/test_xmnpu_fsr402_fast.py --selftest-large`）

| shape | 14 pass vs approx primary | final mismatch vs `fsr4_ref` | max abs | PSNR (dB) | IR nodes | hex input bytes | plan bytes | buffers | buffer bytes | chunks (≠1) |
|---|---|---|---|---|---|---|---|---|---|---|
| 64×40 | 0 mismatch | 20275 / 20480 | 1.283 | **47.58** | 1942 | 1,484,800 | 1,125,740 | 3586 | 49.3 MB | 无（全单块） |
| 320×240 | 0 mismatch | 609110 / 614400 | 1.680 | **49.46** | 4101 | 44,544,000 | 2,579,304 | 7510 | 1.277 GB | p00 6, p01/02 4, p04/05 2, p09 3, p10 2, p11 3, p12 4, p13 5 |
| 480×360 | 0 mismatch | 1370170 / 1382400 | 2.352 | **51.66** | 9370 | 100,254,720 | 6,327,160 | 17109 | 2.911 GB | p00 15, p01/02/12 9, p03 3, p04/05/10 5, p06 2, p07/08 2, p09 4, p11 8, p13 16 |

每 pass 相对 `fsr4_ref` 的 mismatch 明细（64×40，`results_64x40.json`）：p00 128, p01 1360,
p02 4413, p03 2529, p04 2836, p05 3261, p06 1403, p07 1610, p08 1777, p09 3525, p10 3734,
p11 6408, p12 6699, p13 20275（均 max 1 LSB；PSNR=47.58 落在任务预期 47–50 dB）。

本地耗时（解释器）：64×40 build 0.05 / compile 0.05 / interpret 0.25 s；320×240 0.22 / 0.11 /
6.91 s；480×360 0.48 / 0.27 / 15.54 s。产物：
`artifacts/xmnpu/fsr402_fast/results_{64x40,320x240,480x360}.json`（含每 pass 的 mismatch / fnv64）。

## 4. 真机验证 — 64×40 PASS

`tools/mlvenv/bin/python tools/test_xmnpu_fsr402_fast.py --verify --shapes 64x40`
（内部 `xmnpu_fsr402_fast.verify_device`：生成 plan + in-list/out-list → adb push → flock 内
`su -c "cd /data/local/tmp/fsr4_npu/xmnpu/fsr402_fast/64x40 && xmnpu_kgraph_run --plan plan.xkg
--elf-dir .. --in-list in_list.txt --out-list out_list.txt"` → pull `out_p13.bin`）。

- E200 设备日志：`nodes=1942 bufs=3586`；`midaGraphInstantiate -> 0 (284.500 ms)`；
  `LaunchGraphAsync=0 StreamSync=0 DeviceSync=0 (42.179 ms)`；返回码 ok。
- 结果（`artifacts/xmnpu/fsr402_fast/verify_64x40.json`）：`device_s=1.9`（含 adb 往返）；
  相对 `fsr4_ref`：mismatch **20307/20480**、max=1.152、**PSNR 47.87 dB**（本地 20275 / 1.283 /
  47.58 dB）；`device_vs_host_bytes_mismatch=26863`（20133 个 u16 值）。
- ELF 清单（GC 自动汇总）：`convSplitHW.elf`, `demo_add_f16_add.elf`,
  `demo_add_f32_add.elf`, `demo_add_u8_copy.elf`, `dense_cvt.elf`, `elem_eeb4fcd0.elf`
  （按本图 configs 现生成）, `elf30_gatherFloat.elf`, `quant.elf`。
- 验证判据（`verify_device` / `test_device`）：**不要求 device==host bitwise**，而是
  `DeviceSync=0` 且 `|PSNR_dev - PSNR_host| ≤ 1.0 dB` 且 mismatch 相对差 ≤5%
  （`host_match_ok`）。原因见下。

### 4.1 为什么 device ≠ host（且不应要求相等）

逐 pass 让设备输出 14 个 pass 的结果与 host 解释器对拍（`artifacts/xmnpu/fsr402_fast/tmp/64x40diag/`）：

| pass | device vs host bytes (diff/total) | pass | device vs host bytes |
|---|---|---|---|
| p00 | **7 / 10240** | p07 | 1272 / 2560 |
| p01 | 96 / 10240 | p08 | 1471 / 2560 |
| p02 | 524 / 10240 | p09 | 2814 / 5120 |
| p03 | 305 / 5120 | p10 | 3331 / 5120 |
| p04 | 687 / 5120 | p11 | 4668 / 10240 |
| p05 | 1244 / 5120 | p12 | 5714 / 10240 |
| p06 | 703 / 2560 | p13 | 26863 / 40960 |

p00 的 **7/10240**（0.068%，max 1 LSB）与 `notes/xmnpu-fsr402-p0-e2e.md` 记录的
“64×40 y32 device vs 离线 primary **7/10240**；来自 `tile_add_f16`/f16 conv 在设备上的
f16 舍入顺序”完全一致（320×240 时该文档记录 290/307200）。本链的近似路线正是 `primary`
定义（`xmnpu_fsr402_approx.run_chain(primary)`），所以这个设备差异是路线固有的，不是本链的
新 bug；误差经 14 pass 级联后被放大到 p13 的 65% 字节（但数值仍 max≈1、PSNR 同带）。
因此 `verify_device` 以 `PSNR 在 47–50 dB / 与 host 指标同带` 判定 PASS（任务验收要求的就是
PSNR 47–50 dB），并在 JSON 中保留了 `device_vs_host_*`、`host_final` 全量字段。

## 5. 真机验证 — 320×240 / 480×360 PASS（单 plan / 两 plan split）

### 5.1 320×240（单 plan）

`tools/mlvenv/bin/python tools/test_xmnpu_fsr402_fast.py --verify --shapes 320x240`
（`artifacts/xmnpu/fsr402_fast/verify_320x240.json`）：

- 单 plan：4088 IR 节点 / 7510 buffer / plan 2.58 MB / hex 输入 44.5 MB；`DeviceSync=0`；
  device_s=7.72 s（含 push/pull）。
- 相对 `fsr4_ref`：mismatch **609180/614400**（本地 609110）、max=2.031、**PSNR 49.48 dB**
  （本地 49.46）；device_vs_host 804934 字节（603489 个 u16）。判据同 §4（PSNR 同带）。

### 5.2 480×360（两 plan split@9；原单 plan 失败与修复见 §9.1）

`tools/mlvenv/bin/python tools/test_xmnpu_fsr402_fast.py --verify --shapes 480x360`：

- 本模块默认 `split_after=9`：A=p00–p09（IR 5684 / **compiled 6678 节点**，plan 3.84 MB，
  buffer 1.66 GB，`elem_5ad429a2.elf`），B=p10–p13（IR 3686 / **compiled 4318 节点**，plan
  2.48 MB，buffer 1.25 GB，`elem_dfacc0b5.elf`）；A 的 `p02_out`/`p09_out` 落到设备文件后
  作为 B 的 `--in-list` 输入；两个 plan 均带 `--split-nodes 3000 --no-inspect`（compiled
  >4096 时自动加，runner md5 `2397e51c6ce0a74816c788c504407415`）。
- 本地 `build_chain_split_ir` 与单链逐值 bit-exact（`test_split` 断言；A/B 拼接等价）。
- 真机结果（`verify_480x360.json`）：A/B 均 `DeviceSync=0`；`graph-launch` avg
  **A 498.3 ms / B 283.2 ms**（instantiate 末次 130.2 / 213.4 ms）；device_s=20.25 s
  （含两次 131 MB tar 传输与 pull）。相对 `fsr4_ref`：mismatch **1370645/1382400**
  （本地 1370170）、max=2.770（本地 2.352）、**PSNR 51.64 dB**（本地 51.66）；device_vs_host
  1810601 字节（1357376 个 u16）；ok=True。
- 480×360 之前真机失败的两层原因：① 旧 runner 对 n>4096 的 graph inspection O(n²) 分配
  （n=11020 → 1.94 GB）SIGABRT，kc-conv 已加 `--no-inspect` 门控；② **p09 CT2D 1×1 f16 conv
  OC=128 在非 16 对齐列块（Wc=28）上被 stock convSplitHW 算错**，本模块改用 `max_col=16`
  修复（§9.2）。

### 5.3 640×480 / 960×544 / 1080p

640×480 / 960×544 均为**单 plan + arena** 真机 PASS（`verify_device` 默认路径：
`GC.pack_arena(comp)` 重写 plan + compiled>4096 时自动 `--split-nodes 3000 --no-inspect`）：

- **640×480**（`verify_640x480.json`）：IR 14934 / compiled 18252 节点，plan 12.23 MB（arena
  后），arena 23.93 MB + zero 0.66 MB + kept 263.36 MB（逻辑 buffer 5.20 GB → ≈288 MB）；
  7 次 instantiate（末次 37 ms，其余 ~560 ms），graph-launch avg **1310.1 ms**，脚本
  device_s=**14.65 s**；PSNR **50.64 dB**（本地 50.64），mismatch 2436445/2457600
  （本地 2436718），max=1.9375，dev_vs_host 3.22 MB，`ok=True`。
- **960×544**（`verify_960x544.json`）：IR 24896 / compiled 33600 节点，plan 22.07 MB，
  arena 43.97 MB + zero 0.68 MB + kept 447.33 MB（逻辑 buffer 8.95 GB → ≈492 MB）；
  instantiate 分 12 段，graph-launch avg **2313.6 ms**，脚本 device_s=**31.47 s**；
  PSNR **50.76 dB**（本地 50.78），mismatch 4142209/4177920（本地 4141908），max=2.406，
  dev_vs_host 5.47 MB，`ok=True`。
- 本地链（task-27 重跑）：640×480 final PSNR 50.643 dB vs AP primary 50.647 dB（p00
  3/1228800、p13 164512/2457600 的 host-sim 舍入差，见 §9.3）；960×544 需重跑
  `--local --shapes 960x544` 落 `results_960x544.json`（此前无该文件）。
- 1080p：只做静态估算（§6/§10），未构建 plan。

## 6. 1080p 静态估算（`--estimate 1080p`，`estimate_1080p.json`）

pass 形状：p00/p01/p02/p11/p12 (540,960,16)；p03/p04/p05/p09/p10 (270,480,32)；
p06/p07/p08 (135,240,64)；p13 (1080,1920,8) f16。

| pass | chunk 数 | 备注 |
|---|---|---|
| p00 | **180** | P0E 约束下每块仅 6 行（gather outer 60000 与 conv 512 KiB 双重限制） |
| p01/02/12 | 108 | body 行分块 |
| p03 | 25 | p36（H=540；rows 22/20 交替） |
| p04/05/10 | 54 | body 行分块 |
| p06 | 13 | p36（H=270，rows≈20-22） |
| p07/08 | 17 | body 行分块（含 l1 OC=128 split） |
| p09 | 30 | CT2D rows 2 × cols 15（OC=128 列宽 ≤16，§9.2） |
| p11 | 60 | CT2D rows 4 × cols 15 |
| p13 | 120 | CT2D rows 4 × cols 30 |
| 合计 | **948 chunk draws** | |

按 480×360（94 chunk draws：9371 IR 节点 / plan 6.34 MB / hex 输入 100.3 MB / buffer 合计
2.91 GB）等比例外推 1080p（×948/94 ≈ 10.1）：

- IR 节点 ≈ **9.4 万**（plan 展开 copy2d 后 ≈11 万+，单 plan 完全不可行；需多 plan/行带）；
- plan 文本 ≈ **64 MB**（另加每块 tiled 常量 hex 在 plan 内/输入里，实际更大）；
- 输入 hex ≈ **1.0 GB**（其中大量是每块重复的 f32 bias/mvec 等常量；4320 个 chunk 的 tiled
  bias 以每块 L 为准，实际会明显超过 1 GB，估算仅按比例）；
- 全部逻辑 buffer 合计 ≈ **29 GB**（无复用时设备 15.7 GB 放不下）；但 `GC.pack_arena`
  打包后设备侧 ≈ **1.7 GB**（arena ≈184 MB + kept ≈1.5 GB），见 §10，内存不再是硬阻塞；
  真正的瓶颈是主机 interpret 的 29 GB 逻辑 buffer（可分段/分带规避）与 1 GB hex 传输/plan
  解析；runner 的 >4096 节点问题用 `--split-nodes 3000 --no-inspect`（compiled ≈11 万 →
  ~37 次 instantiate）规避。

**建议（1080p 及更大分辨率）**：
1. 分 pass 发射（每 pass 单独 plan，host 只做边界切片/拼接），或按行带（例如 1/4 屏高）分段
   发射；1080p 单 pass 的 buffer 也应按行带切（p0/p13 的大中间 buffer 最大 2.7 MB×块数）；
2. 常量不塞 plan：在设备端生成 tiled bias/mvec（或 G_ 图内 broadcast/mul 节点），把 hex 输入
   ~1 GB 降下来；注意 1080p p0 的 6 行 chunk 是 P0E 限制的瓶颈（180 块发射开销），若做
   p0 专用 f32 累加内核可减少 chunk 数；
3. 640×480 / 960×544 已真机 PASS（§5.3），chunk 数线性外推成立；1080p 只剩主机解释内存/
   时间与 hex 传输两项工程问题，需先决定是否值得投入（或按行带分 2–4 段发射）。

## 7. 使用命令 / 产物

```bash
# 本地（CPU 解释；~27s 含三 shape）
tools/mlvenv/bin/python tools/test_xmnpu_fsr402_fast.py --selftest-large
# 单 shape 本地
tools/mlvenv/bin/python tools/xmnpu_fsr402_fast.py --local-only --shapes 64x40
# 真机（持 .devlock；只写 /data/local/tmp）
tools/mlvenv/bin/python tools/test_xmnpu_fsr402_fast.py --verify --shapes 64x40
tools/mlvenv/bin/python tools/xmnpu_fsr402_fast.py --verify --shapes 64x40
tools/mlvenv/bin/python tools/xmnpu_fsr402_fast.py --verify --shapes 320x240
tools/mlvenv/bin/python tools/xmnpu_fsr402_fast.py --verify --shapes 480x360
# 1080p 静态估算
tools/mlvenv/bin/python tools/xmnpu_fsr402_fast.py --estimate 1080p
```

产物（`artifacts/xmnpu/fsr402_fast/`）：`results_{64x40,320x240,480x360}.json`、
`verify_{64x40,320x240,480x360}.json`、`estimate_1080p.json`、`tmp/<shape>/{plan.xkg,
device.log,out_p13.bin,in_list.txt,out_list.txt,inputs.tar}`（64×40、320×240、480×360 的设备
日志；480×360 在 `tmp/480x360_split/{A,B}/`）、`tmp/64x40diag/`（逐 pass device-vs-host 对拍）。

## 8. 限制与后续

- 本链是**近似路线**（候选“快速档”）：相对 `fsr4_ref` max 误差 p13 约 1.3–2.4 LSB、
  PSNR 47.6–51.7 dB（64×40→480×360）；不是 bit-exact。bit-exact 线见
  `notes/xmnpu-fsr402-full-chain.md`。
- 设备 vs host 不 bitwise（p0 f16 路线 7/10240 固有差异，§4.1）；真机验收标准为 PSNR 带与
  host 指标同带。
- 64×40 / 320×240 / 480×360 均已真机 PASS（§4/§5）；480×360 需两 plan split@9（新 runner
  `--split-nodes 3000 --no-inspect`）。640×480/960×544/1080p 单 plan 超出设备图规模上限，
  需多 plan / 行带发射（§9）。
- p09 CT2D 的 f16 conv 受 stock convSplitHW OC>64 列宽 bug 限制，当前用 max_col=16 规避
  （§9.2）；若 stock conv 修复可放宽到 32 减少 chunk。

## 9. task-27 追加：480×360 真机闭环与 p09 CT2D 列宽修复

### 9.1 runner 图规模限制与 `--split-nodes 3000`

- 旧 runner 在 graph inspection 里对 n=11020 分配 `vector<void*>(n*n)`（1.94 GB）→ SIGABRT；
  kc-conv 已加 `--no-inspect` 门控（md5 `2397e51c6ce0a74816c788c504407415`）。同版新增
  `--split-nodes N`：把 plan 的节点表按 N 分片、逐片 instantiate（480×360 split 的 A 6678
  节点 → 3 次 instantiate，B 4318 → 2 次，与 device.log 的多条 `midaGraphInstantiate` 对应）。
- 边界探针（旧 runner，p09+p10[:K] 前缀）：compiled 7081 节点/argbytes 1,622,452 OK，
  compiled 7082 节点/argbytes 1,622,560 FAIL；纯合成 8000 节点单 buffer OK、多 buffer 6000
  节点即崩 → 多个内部资源上限叠加，不做单点归因。结论：单次 instantiate 节点数 **≤3000**
  最稳；fast.py 对 compiled>4096 的 plan 自动加 `--split-nodes 3000 --no-inspect`。
- 内存：480×360 单链 buffer 合计 2.91 GB；split 后 A 1.66 GB + B 1.25 GB（顺序执行），
  设备 15.7 GB RAM 可用约 7.6 GB 没问题。1080p 仍需多 plan/行带（§6）。

### 9.2 p09 CT2D 1×1 f16 conv：stock convSplitHW 的 OC>64 列宽 bug

现象：480×360 真机 split 链的 p09 输出含稀疏饱和错（16100 个 ±127/-128），隔离 p09 设备
结果 16180/345600 mismatch；逐节点探针（`tmp/probe_p09_node.py`）定位到第一处错误为
`p09_r0_c1` 的 1×1 f16 conv（H=23, Wc=28, C=64, OC=128）。用整数输入/权重（无 f16 舍入
歧义）的 conv 探针（`tmp/probe_conv_w.py`、`probe_conv_grid.py`、`probe_conv_tall.py`）：

- OC=128 时：W=8,16,32（及大 H 下）OK；W=20,24,28,36,40,44,52,56 等非 16 倍数列宽
  FAIL；W=12 在 H≤45 时 OK、H≥90 FAIL；W=48 在 H≤30 时 OK；OC=64 时全 OK；
  C=16/64 均会触发；3×3 conv 不触发。**触发条件：f16 1×1 conv，OC>64，列宽不是 16 的倍数
  且足够大**（坏区按 16 列/16 通道块呈阶梯分布）。body_e2e 的 l1 1×1 OC=128 早已用
  `l1_split=(oc1>64)` 规避（本次把 3 处判定从 `w%16==8 and w>8 and oc1>64` 统一为 `oc1>64`）；
  CT2D 的 p09 conv OC=4*cout=128 且列块曾取 32/28 → 中招。
- 修复（仅 fast.py）：`_ct2d_max_col(OC)`：`OC>64` 用 16 列块，否则 32；`ct2d_plan.ok(hc)`
  额外要求“列宽非 16 倍数时 hc≤45”。`_add_ct2d` 把同一 max_col 传给
  `CTE.build_ct2d_ir`。p09 chunk 变化：64×40 单块；320×240 3 块（16,16,8）；
  480×360 4 块（1 行×4 列 16,16,16,12，H=45 安全）；640×480 5 块；960×544 16 块
  （2 行×8 列）；1080p 30 块（2 行×15 列）。其余 pass（p11 cout=16→OC=64、p13 OC=32）
  不变。
- 影响：480×360 真机 p09 错误消失，最终 PSNR 51.64（host 51.66）；320×240 重跑 PASS；
  本地链与 AP primary 仍逐值 0 mismatch（test_plan/test_large 通过）。

### 9.3 640×480 / 960×544

- 640×480 本地链（`results_640x480.json`，task-27 重跑）：IR 14934 节点 / 27270 buffer /
  plan 10.49 MB / 5.20 GB buffer 级；final mismatch 2436718/2457600、max=2.1875、
  **PSNR 50.643 dB**（AP primary 50.647 dB）。链 vs AP primary 非零（p00 3/1228800，
  p13 164512/2457600）是 host 解释器 f16 conv 累加顺序（GC BLAS vs AP pair-wise）的舍入
  差异级联，不是图错误；故 `test_large` 只对 320×240/480×360 断言 AP 逐值相等。
- **640×480 / 960×544 真机 PASS（单 plan + arena）**：见 §5.3 数据。关键在两项配合：
  `GC.pack_arena(comp)` 把逻辑 buffer 压到 1/18（640：5197→288 MB；960：8953→492 MB），
  runner `--split-nodes 3000 --no-inspect` 把 compiled 节点分 5/12 次 instantiate 规避
  >4096 节点 midaGraphInstantiate SIGSEGV（§9.1）。arena 只改 plan 文本（buf 行换成
  `__arena0` 子视图），不改 `comp["bufs"]`/`comp["nodes"]`/interpret 语义（`_compile_device`
  在 verify 与 split 路径都走 arena；本地 interpret 仍用逻辑 buffer，二者数值一致）。
- 480×360 目前仍用 split@9（A 6678 / B 4318，各需 3/2 次 instantiate）；重跑（arena 路径）
  PASS：PSNR 51.64 dB，device_s 9.59 s（首次 20.25 s，受设备负载影响）。理论上新 runner +
  arena 下单 plan 480×360（compiled 10996 → 4 段）也可行，未测（split 已够用）。

### 9.4 测试更新

- `test_plan`：320×240 p09 chunk 2→3；1080p p09 32→30、total draws 950→948；新增
  480×360 p09 列块断言（[(0,16),(16,32),(32,48),(48,60)]，单行块 H=45）。
- `test_split`：480×360 split compiled 节点 A/B = (6678, 4318)；`_verify_split_device`
  的规模检查改用 compiled 节点数（原误用 IR 节点数），并自动追加 `--split-nodes 3000
  --no-inspect`。
- `--selftest --selftest-large` 全 PASS（30.6 s）；真机 `--verify --shapes 320x240`、
  `480x360` PASS（§5）。

### 9.5 遗留

- stock convSplitHW 的 OC>64 列宽 bug 根因未修（属 conv_raw / kc-conv 范围），当前全部通过
  分块规避；修好后 p09 可用 32 列块（chunk 减半）。
- 1080p 真机未测（只静态估算）：需先解决主机解释 29 GB 逻辑 buffer（可分段/分带）与
  ~1 GB hex 传输；设备侧 arena 后 ≈1.7 GB 可行。另可在设备端生成 tiled bias/mvec 常量
  以压低 hex 输入。
- 输入 hex / plan 较大（480×360：100 MB hex、6.3 MB plan），push/解析耗时（480×360 push
  ~131 MB tar）仍需优化。

## 10. 内存分析（buffer 生命周期 / `GC.pack_arena`）

**逻辑分配的问题**：`GC.compile_graph` 给每个节点输出一个独立 buffer（out-init），且图里
还有大量 zero-init 占位 buffer、每块重复的 tiled f32 常量 hex（bias/mvec）。单 plan 一次
性分配全部逻辑 buffer → 480×360 就要 2.91 GB、640×480 5.20 GB、960×544 8.95 GB（960 的
`inputs.tar` 约 386 MB，含 303 MB hex 常量）。

**复用机制**：`GC.pack_arena(comp)`（kc-conv task-22，`tools/xmnpu_graph_compiler.py`）
按定义/最后引用生命期把互不重叠的 out-init buffer best-fit 进一个 `__arena0`，把所有
只读 zero-init buffer 合进一个 `__zero0`（其余为 `__zero0` 子视图），hex 常量与输入/
输出保留为 kept；只重写 `comp["plan"]` 的 buf 行，逻辑 `comp["bufs"]` 与 `interpret`
不变。`comp["arena"]` 给出实测打包结果：`arena_size` 即 out-init buffer 生命期重叠峰值
（复用后峰值）；脚本 `_compile_device()` 默认调用并记录。

| shape | 逻辑 buffer 合计 | out / zero / hex | `__arena0` | `__zero0` | kept | 设备侧合计 | 压缩 | compiled 节点 | 真机 device_s |
|---|---|---|---|---|---|---|---|---|---|
| 480×360 | 2911.1 MB | 2206.8 / 579.4 / 124.9 | 18.24 MB | 0.61 MB | 150.73 MB | ≈170 MB | 17× | 10996 | 9.6–20.3 s |
| 640×480 | 5197.3 MB | 3945.1 / 1034.8 / 217.4 | 23.93 MB | 0.66 MB | 263.36 MB | ≈288 MB | 18× | 18252 | 14.65 s |
| 960×544 | 8953.3 MB | 6804.8 / ~1701 / 302.9 | 43.97 MB | 0.68 MB | 447.33 MB | ≈492 MB | 18× | 33600 | 31.47 s |
| 1080p（外推） | ≈29.4 GB | — | ≈184 MB | ≈0.7 MB | ≈1.5 GB | ≈1.7 GB | ≈17× | ≈111k | 未测 |

- **复用后峰值**：out-init buffer 的生命期重叠峰值实测为 arena_size（480×360 18 MB、
  640×480 24 MB、960×544 44 MB），远小于“全部 out 求和”；zero-init 去重后 <1 MB。
  注意这依赖节点的拓扑顺序（`GC.pack_arena` 的顺序放置）；若改图节点顺序需重新打包。
- **kept 是大头**（150/263/447 MB）：几乎全是 hex 常量（每 chunk 的 tiled f32 bias/mvec，
  124.9/217.4/302.9 MB）与逻辑输入/最终输出；1080p 约 1 GB hex，需设备端生成常量或共享
  bias/mvec 缓冲 + 图内 broadcast 才能降下来（另一条路是分 pass 发射，每 pass 常量更小）。
- **split A/B（480×360）**：A 1658 MB → arena 14.18 MB + kept 88.06 MB ≈ 102 MB；
  B 1254 MB → arena 11.46 MB + kept 63.72 MB ≈ 75 MB（本次 split 验证未开 arena，数据为
  `GC.pack_arena` 离线统计）。
- 另：480×360 曾用离线生命期扫描粗算峰值 680.9 MB，因跨度/引用统计不全而偏大，仅作参考；
  以 `GC.pack_arena` 的 `arena_size/kept_bytes` 实测为准。
