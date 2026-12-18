# FSR4 4.0.2 全链独立复核 + 480x360+ 尺度测试 (task-20, kc-elem)

写范围：`tools/xmnpu_fsr402_review.py`、`tools/test_xmnpu_fsr402_scale.py`、
`artifacts/xmnpu/fsr402_scale/`、本 note。另修了 `tools/xmnpu_fsr402_body_e2e.py`
的 `l1_split` 规则（见 §5.2，被 exact_ct2d/full.py 复用，已向后兼容且全部回归重测）。

## 1. 目标与方法

- **独立复核**：用 `tools/fsr4/fsr4_ref.py` 的 `make_input + run_model` 独立生成参考
  （不读 kc-conv 产出的 golden），再与 golden npz 交叉核对（`build_reference` 中
  `golden` 字段，全部 `OK`）。
- **逐 pass inline 链**（`RV.run_chain`）：按 pass 顺序，每个 pass 的输入取自上一 pass
  的**图输出**（不是 npz）；p5→p9、p2→p11 的 skip 取上上游图输出。每个 pass 输出与
  `fsr4_ref` 对应 pass 输出 bit-exact 比较（`mismatch`），并校验链输入 `chain_input_ok`。
- **组件映射**（未改 kc-conv/kc-asm 代码，仅 import）：
  - p0/p3/p6：`xmnpu_fsr402_exact_e2e.build_pass_ir`（exactconv，1 相位/4 相位/2 相位）
  - p1/2/4/5/7/8/10/12：`xmnpu_fsr402_body_e2e`（CNB/FNB，自动行分块 + L1 OC 拆分）
  - p9/p11/p13：`xmnpu_fsr402_exact_ct2d.build_pass_ir`（真 exact CT2D，行+列分块）
  - p6 在 480x360 n_pix%R!=0 时走 `review._p6_chunked_ir` 列分块兜底（Wc=8, Wpad=64, 8 块）
- **参考 npz**（`artifacts/xmnpu/fsr402_scale/`，`fsr4_ref.py --w W --h H --seed S`）：
  `ref_64x40_seed0.npz`(197 KB)、`ref_320x240_seed7.npz`(5.7 MB)、
  `ref_480x360_seed0.npz`(12.8 MB)、`ref_640x480_seed0.npz`(22.7 MB)、
  `ref_960x544_seed0.npz`(38.6 MB)、`ref_1920x1080_seed0.npz`(153 MB)。
  注：960x540 不可用（fsr4_ref 要求 H%、W% 均为 8；960x544 合法）。
  参考耗时（host 12 核）：480x360 0.92 s，1920x1080 11.1 s。

## 2. 结果总览

| shape | 参考 | 本地 inline 链 | 真机 (持锁串行) |
|---|---|---|---|
| 64x40 seed0 | OK | 14/14 PASS, final p13 fnv64=c2e8670c422a5b89 | 14/14 PASS (前次 task-11) |
| 320x240 seed7 | OK | 14/14 PASS, final fnv64=df2f33b7d7790e7f | 14/14 PASS (task-18) |
| 480x360 seed0 | OK | 14/14 PASS, final fnv64=6086b5ead78cade0 | **14/14 PASS**, final fnv64 同左 |
| 640x480 seed0 | OK | 14/14 PASS, final fnv64=1db8b9e6f479922f, 27.35 s | 未跑（约束表通过） |
| 960x544 seed0 | OK | 14/14 PASS, final fnv64=56eff91651b3122a, 46.15 s | 未跑（约束表通过） |
| 1920x1080 seed0 | OK (11 s) | 未跑（约束表通过） | 未跑 |

### 2.1 480x360 本地链（seed0）

| pass | 组件 | nodes | bufs | chunks | mismatch | compile/interpret |
|---|---|---|---|---|---|---|
| p00 | ee (phase host pack) | 3 | 8 | 1 | 0/691200 | 0.01/0.04 s |
| p01/p02/p12 | body CNB | 990 | 1863 | 9 (20 行×9) | 0/691200 | 0.07/2.02 s |
| p03 | ee | 3 | 8 | 1 | 0/345600 | 0.0/0.01 s |
| p04/p05/p10 | body FNB | 685 | 1280 | 5 (18 行×5) | 0/345600 | 0.04/0.91 s |
| p06 | ee_chunked (列 8 块) | 57 | 122 | 8 | 0/172800 | 0.01/0.05 s |
| p07/p08 | body FNB | 598 | 1104 | 2 (23+22 行) | 0/172800 | 0.05/0.7 s |
| p09 | ct (真 exact CT2D) | 634 | 1180 | 4 (2 行×2 列) | 0/345600 | 0.07/0.72 s |
| p11 | ct | 865 | 1660 | 20 (5×4) | 0/691200 | 0.07/1.03 s |
| p13 | ct | 1422 | 2727 | 72 (9×8) | 0/1382400 | 0.1/1.92 s |

整链本地 elapsed 14.67 s（含参考与约束）；results 见
`artifacts/xmnpu/fsr402_scale/results_480x360.json`。

640x480 本地链 14/14 PASS（27.35 s）：p01/p02/p12 1650 nodes/15 块、
p04/p05/p10 1096 nodes/8 块、p07/p08 897 nodes/3 块、p09 978 nodes/9 分支、
p11 1456 nodes/40 分支、p13 2550 nodes/150 分支。
960x544 本地链 14/14 PASS（46.15 s）：p01/p02/p12 2750 nodes/25 块、
p04/p05/p10 1781 nodes/13 块、p07/p08 1495 nodes/5 块、p09 1675 nodes/20 分支、
p11 2717 nodes/104 分支、p13 5000 nodes/375 分支。
两 shape 均逐 pass 0 mismatch、链输入全一致；results_640x480.json /
results_960x544.json。

### 2.2 480x360 真机结果（`--verify`，flock 串行，2026-12-18 11:08）

runner 命令模板：`su -c "{ flock -x 0; cd /data/local/tmp/fsr4_npu/xmnpu/fsr402_scale
&& LD_LIBRARY_PATH=/data/local/tmp/fsr4_npu:/vendor/lib64:/system/lib64 timeout 240
../xmnpu_kgraph_run --plan plan.xkg --elf-dir .. ...; } 0< ../.devlock"`；每 pass 单独
plan，输入 hex 文件推送到设备（p00/p3/p6 输入由 host 打包，p01 等输入为上游输出）。
比对三路：device vs npz、device vs fsr4_ref、device vs host interpret，均 0 mismatch。

| pass | dev vs ref | dev vs host | fnv64 | device ms |
|---|---|---|---|---|
| p00 | 0/691200 | 0 | 51dbbe730d525b62 | 540 |
| p01 | 0/691200 | 0 | 0a54460359b6e6fe | 13760 |
| p02 | 0/691200 | 0 | e5c1f85f58c89690 | 13830 |
| p03 | 0/345600 | 0 | 94902f1fd68ccf40 | 590 |
| p04 | 0/345600 | 0 | d1b1a0d4bb34a0ae | 10320 |
| p05 | 0/345600 | 0 | 06ea12e905377950 | 9510 |
| p06 | 0/172800 | 0 | 7068eb091fa83c8f | 2230 |
| p07 | 0/172800 | 0 | f3b31764d695088b | 8290 |
| p08 | 0/172800 | 0 | c1ac96391bc24ac6 | 7530 |
| p09 | 0/345600 | 0 | 0c18b781b245956b | 9190 |
| p10 | 0/345600 | 0 | 581ae5f8807842ac | 9990 |
| p11 | 0/691200 | 0 | 3908f7509232fe55 | 13950 |
| p12 | 0/691200 | 0 | af26736fb0612c42 | 15870 |
| p13 | 0/1382400 | 0 | 6086b5ead78cade0 | 23950 |

14 pass 设备总耗时约 140 s（含每 pass 进程启动/实例化/同步）。fnv64 定义为
`h = 0xcbf29ce484222325; for b: h = (h ^ b) * 0x100000001b3 (mod 2^64)`。

**修复前失败**（同一 480x360，见 §5）：
- p00: 165575/691200 坏（stock_quant R=43200 > 32767）。
- p07: 106460/172800、p08: 102437/172800、p09: 209981/345600 坏（L1 1×1 conv
  OC=128、H=23/W=60 的 stock conv f16 损坏）。
修复后全部 0/全量 bit-exact。

## 3. 约束表（chunks/rows/分支/node）

来源：`--constraints`（`RV.analyze_shape`，不构建图）；结果 JSON 中的 `constraints_*`。

### 3.1 480x360 (H=360,W=480)

| pass | kind | chunks | rows / branches | max conv/chunk | 备注 |
|---|---|---|---|---|---|
| p00 | ee | 1 | host pack (W*16=7680>2048) | — | quant W=1024,R=675 修复 |
| p03 | ee | 1 | host pack | — | OC=32,R=16,n_pix=10800, geom ok |
| p06 | ee | 8 列块 | n_pix=2700, R=8 → 2700%8=4 | — | 列分块兜底 Wc=8,Wpad=64 |
| p07/p08 | body | 2 | [23,22] | 365056 | l1_split=True (2×64) |
| p09 | ct | 2 行×2 列=4 分支 | max_blocks=184, total=675, K=64 | 365056 | |
| p11 | ct | 5×4=20 分支 | max_blocks=72, total=1350, K=64 | 433152 | |
| p13 | ct | 9×8=72 分支 | max_blocks=40, total=2700, K=64 | 460800 | |

### 3.2 640x480 (H=480,W=640)

| pass | chunks | rows/branches | max conv/chunk |
|---|---|---|---|
| p01/p02/p12 | 15 | 16 行×15 | 491520 |
| p04/p05/p10 | 8 | 15 行×8 | 460800 |
| p07/p08 | 3 | 20 行×3, l1_split | 409600 |
| p09 | 3×3=9 分支 | max_blocks=160, total=1200, K=64 | 409600 |
| p11 | 8×5=40 分支 | max_blocks=60, total=2400 | 460800 |
| p13 | 15×10=150 分支 | max_blocks=32, total=4800 | 491520 |
| p00 quant | W=1024,R=1200 | p03 n_pix=19200 ok, p06 ok (4800%8=0) | |

### 3.3 960x544 (H=544,W=960)

| pass | chunks | rows/branches | max conv/chunk |
|---|---|---|---|
| p01/p02/p12 | 25 | 11×22 + 10×3 | 506880 |
| p04/p05/p10 | 13 | 11×6 + 10×7 | 506880 |
| p07/p08 | 5 | [14,14,14,13,13], l1_split | 444416 |
| p09 | 5×4=20 分支 | max_blocks=112, total=2040, K=64 | 444416 |
| p11 | 13×8=104 分支 | max_blocks=44, total=4080 | 506880 |
| p13 | 25×15=375 分支 | max_blocks=22, total=8160 | 506880 |
| p00 quant | W=1024,R=2040 | p03 n_pix=32640 ok, p06 n_pix=8160 ok | |

### 3.4 1920x1080 (H=1080,W=1920) 可行性

- p00 host pack (W*16=30720>2048), quant W=1024,R=8100 修复；
  p03 n_pix=129600 → quant 修复 W=1024,R=4050；p06 n_pix=32400 → 闪烁 quant
  修复（W=1024? 实际见 constraints 输出 `_fix_quant_rows` 自动处理，R 会降到 ≤32767）。
- p01/p02/p12: 108 块 (5 行)，max 460800；p04/p05/p10: 54 块，max 460800；
  p07/p08: 17 块 (8 行×16+7 行, l1_split)，max 491520；
  p09: 17×8=136 分支，total_blocks=8100；p11: 54×15=810 分支，total=16200；
  p13: 108×30=3240 分支，total=32400；K=64 全部 ok；conv 全部 < 0x80000；
  geometry_ok（p3/p6）全部 True。
- 结论：**约束上 1080p 可通过现有分块接口实现**（全链单 plan 需 kc-conv full.py
  集成；节点数/分支数很大：p13 的 3240 分支 × 每 branch ~10 nodes 量级，plan 与
  设备时间需实测；按 480x360 设备 140 s 对 6× 像素估计 ~14 min 级）。
  设备未跑 1080p（分块数大、单计划未集成，且需 kc-conv full.py 协作）。

## 4. 复核结论

1. 480x360 全 14 pass：本地 inline 链 14/14 bit-exact；真机 14/14 三路 (npz/ref/host)
   0 mismatch。全链 uint8/int8/f16 输出与 fsr4_ref 一致（p13 f16 也 bit-exact）。
2. 640x480、960x544：约束表全部通过（chunk_ok、K_ok、geometry_ok、quant rows 修复后
   合规）；本地 inline 链 14/14 PASS（见 results_640x480.json / results_960x544.json）；
   设备未跑。
3. 修复/限制（详见 §5）：
   - stock_quant_f32_i8 行数 R ≤ 32767：payload 大于 512 KiB（R=32768+）时行数
     溢出（具体是 16-bit 行坐标/批量维度），480x360 p00 R=43200 实测损坏；修复
     为 W/R 重排（W≤1024, W*R==len，平坦布局不变），设备验证 p00 bit-exact。
     1080p 的 p00/p03/p06 都触发，`review._fix_quant_rows` 自动处理。
   - stock conv f16 OC>64 损坏：触发器不仅 W%16==8；OC≤64 全探针安全；修复为
     body_e2e 恒在 oc1>64 时把 L1 1×1 拆 2×64 并与 L2 融合；480x360 p07/p08/p09
     设备验证 bit-exact；64x40/320x240 回归 PASS。
   - p0/p3/p6 在 W*16>2048 时仍只能 host pack_a（phase_deint_f16 窗口限制），
     单 plan 设备全链需 kc-conv full.py 的 i8/f16 打包方案；本模块按 inline 链
     把打包后的 hex 作为 pass 输入。
   - 480x360 p6 n_pix=2700 不被 R=8 整除，走 `_p6_chunked_ir` 列分块兜底（8 块，
     pad 到 Wpad=64），设备 PASS。
   - 每 pass 独立 plan（本模块），全链单 plan、skip 边的单图执行由 kc-conv full.py
     负责（test 的 `--full-review` 可复核）。
4. **kc-conv full.py 复核**（`--full-review --shapes 64x40,320x240`，只读）： 
   - 64x40：单图全 14 pass，`evaluate_local` all_zero=True，final fnv64=
     c2e8670c422a5b89（与 fsr4_ref 一致）；nodes=1897、plan_bytes=1,094,747、
     elem_elf=elem_072e8e87.elf、phase_elf=phase_453626fd.elf；无 skip 输入以 hex
     静态嵌入（skip 为图中边）。
   - 320x240：per-pass-static 全 14 pass all_zero=True，final fnv64=
     df2f33b7d7790e7f。
   - 注意：full.py 复用 body_e2e，本次 `l1_split = oc1>64` 改动使 64x40 单图节点数
     1723→1897（+174，来自 p07/p08/p09 的 L1 拆 2×64）；结果仍 bit-exact，
     但 full.py 的节点数/plan 大小基线需 kc-conv 更新（已通知）。

## 5. 关键发现与证据

### 5.1 stock_quant_f32_i8 的 R 限制（p00 480x360 首次失败）

- 现象：480x360 p00 设备输出 165575/691200 坏，与 host interpret 完全一致
  (`device==host`)，host 与 fsr4_ref 一致（0）→ 是设备 kernel 的硬件/坐标限制，
  不是公式问题。坏区为平坦 int8 偏移 ≥ 524288 = 行 32768（W=16, R=43200），
  即行 32768..43199（44/180 个图像行）损坏，坏值与通道无关。
- 对照：320x240 p00 n_pix=19200（R=19200）正常；64x40 正常。
- 修复：`review._fix_quant_rows` 把 R>32767 的 quant 节点改成 W=1024（或
  512/256/...，取能整除且 R≤32767 的最大 W），R=len/W。480x360 p00: (16,43200)
  → (1024,675)；960x544 p00: → (1024,2040)；1920x1080 p00: → (1024,8100)，
  p03/p06 同理。设备 480x360 p00 修复后 `vs_ref=0/691200, dev_vs_host=0`。
- 约束：W≤1024（stock_quant 参数范围）；W*R==len；W 取 1024 时要求 len 可被
  1024 整除（p0 len = n_pix*16；n_pix=H/2*W/2，通常满足；不满足时自动降级
  到 512/256/...）。

### 5.2 stock conv f16 在 OC>64 时损坏（p07/p08/p09 480x360 失败）

- 现象：480x360 p07 chunk0 首个分叉 buffer 是 q_p07c0180 上游的
  conv c_p07c0153（H=23,W=60,C=16,OC=128, 1×1, f16）。
- 复现（单节点，`/tmp/xmnpu_fsr402_scale/single_h23w60/`，设备持锁）：
  conv h23 w60 c16 oc128 1x1 f16 输出 39197/176640 坏；坏区为 16 对齐阶梯，oc 块
  按 64 周期重复：oc16–31/80–95 全好；oc0–15/64–79 仅 rows16–22 × cols48–59 坏；
  oc32–47/96–111 rows0–22 × cols16–59 坏；oc48–63/112–127 rows0–22 × cols32–59 坏。
  坏值超出合法范围（如 1178, -110），疑似读/写越界或未初始化数据。
- 设备探针矩阵（f16 1×1 pad0 或 3×3 pad1，逐 (H,W,C,OC) 单节点比对 host）：
  - OC=128,C=16,H=4：坏 W=36,52,56,60,68,72,76；好 W=8,12,16,20,24,28,32,40,44,
    48,64,80。
  - OC=128,C=16,H=23：W=40 坏、W=60 坏；W=32,48,64 好。
  - OC=64：H=4/23，W=40/60/32/48/64，C=16/32/64，1×1 与 3×3 全部 PASS。
  - W=60：OC=80/96/112 坏，OC=32/64 好；C=32,OC=128 坏；3×3 pad1 OC=128 好。
  - 25×62(16→16,3×3 pad0) 等小 conv 块 PASS。
  - 结论：触发器与 (H,W,OC) 组合相关，非简单 W%16==8；**OC≤64 全部探针安全**。
- 修复：`tools/xmnpu_fsr402_body_e2e.py` 中 3 处
  `l1_split = (w % 16 == 8 and w > 8 and oc1 > 64)` → `l1_split = (oc1 > 64)`
  （build_fnb_ir / build_fnb_chunk_ir / _fnb_plan_shapes）。影响：p07/p08/p09
  的 L1 1×1 恒按 ≤64 OC 拆 2 块，L2 直接消费通道块（无 concat）。回归：
  64x40/320x240/480x360 本地链全部 0 mismatch；480x360 真机 p07/p08/p09 0 mismatch。
  节点数：64x40 p07/p08 241→299、p09 317→307；480x360 p07/p08 482→598、
  p09 634 保持 4 分支。
- 备注：root cause（为何 16-bit 行/TMA 会阶梯坏）未完全定论；工作区对全 FSR4
  形状（CE/H/W 约束见 §3）有效，全链使用 `l1_split = oc1 > 64` 即可。

### 5.3 其它

- p6 列分块兜底：480x360 时 p6 exactconv n_pix=2700、OC=64、R=8，2700%8=4，
  `exact_e2e` 抛 `n_pix=2700 not divisible by R=8`；`review._p6_chunked_ir`
  取 Wc=R/gcd(Hp,R)=8、Wpad=64，8 列块 pad 零列后各生成完整 exactconv 图，
  设备 0/172800 bit-exact。更一般地，1080p p6 n_pix=32400%8=0 无需兜底。
- 全链占用：480x360 各 pass plan buffer 最大 ~430 MB 级（host 侧），设备端逐 pass
  plan 运行；plan 文本 p13 等较大（分支 72）。
- 设备锁：所有真机运行用 `flock -x 0` + `.devlock`、timeout、小规模先行；本次
  480x360 verify 与 kc-conv task-22 串行无冲突（flock 内执行）。

## 6. 使用命令

```bash
# 约束表（不建图）
tools/mlvenv/bin/python tools/test_xmnpu_fsr402_scale.py --constraints \
    --shapes 480x360,640x480,960x544,1920x1080
# 本地逐 pass inline 链（bit-exact vs fsr4_ref）
tools/mlvenv/bin/python tools/test_xmnpu_fsr402_scale.py --shapes 480x360 --local
# 真机逐 pass 验证（需 root su；持 .devlock；自动推送 ELF/输入）
tools/mlvenv/bin/python tools/test_xmnpu_fsr402_scale.py --shapes 480x360 --verify
# 自测（64x40+320x240，约 7.7 s） / 大形状自测（+480x360，约 16 s）
tools/mlvenv/bin/python tools/test_xmnpu_fsr402_scale.py --selftest
tools/mlvenv/bin/python tools/test_xmnpu_fsr402_scale.py --selftest-large
# 复核 kc-conv full.py（若存在）
tools/mlvenv/bin/python tools/test_xmnpu_fsr402_scale.py --full-review
```

`review.py` 也可单独用：`--shape 480x360 --local`、`--analyze`、`--passes`、
`--seed`（结果 JSON 在 `artifacts/xmnpu/fsr402_scale/results_<shape>.json`）。

## 7. 待办/边界

- 640x480 / 960x544 / 1920x1080 设备真机未跑（约束通过；480x360 设备 14/14 足以
  验证组件在 2.5× 像素尺度上的 bit-exact；更大尺度需考虑设备时间/内存与单 plan
  规模）。
- 全链单 plan + skip 边 + i8/f16 打包（p0/p3/p6）设备端执行由 kc-conv full.py
  负责（task-19；本模块 `--full-review` 复核）。
- 1080p 的 p00/p03/p06 quant R 修复、p6 geometry 均已由约束表确认可自动处理。
- 480x360 p6 的 Wc 兜底采用 `Hp=45,Wp=60,R=8 → Wc=8` 的规则；若 shape 不同，
  `_p6_chunked_ir` 自动计算。

## 8. 性能数据与外推（480x360 真机，`--perf`）

设备 `graph-launch avg`（纯执行）与整体 wall（含 plan 加载/实例化、adb 推拉）：

| pass | device ms | wall s | nodes | chunks |
|---|---|---|---|---|
| p00 | 3.9 | 0.54 | 3 | 1 |
| p01 | 89.3 | 13.76 | 990 | 9 |
| p02 | 89.1 | 13.83 | 990 | 9 |
| p03 | 3.6 | 0.59 | 3 | 1 |
| p04 | 55.8 | 10.32 | 685 | 5 |
| p05 | 55.4 | 9.51 | 685 | 5 |
| p06 | 3.2 | 2.23 | 57 | 8 |
| p07 | 35.5 | 8.29 | 598 | 2 |
| p08 | 34.5 | 7.53 | 598 | 2 |
| p09 | 39.4 | 9.19 | 634 | 4 |
| p10 | 56.2 | 9.99 | 685 | 5 |
| p11 | 63.3 | 13.95 | 865 | 20 |
| p12 | 89.5 | 15.87 | 990 | 9 |
| p13 | 98.1 | 23.95 | 1422 | 72 |

- 480x360 纯执行合计 755.8 ms；14 pass wall 合计 ~140 s（约 99% 是每 pass
  进程/plan 加载实例化与 adb 往返，不是 NPU 计算）。
- **1080p 外推**（面积比 12×，纯执行）：~9.1 s；瓶颈 top5：p13(~1.18 s)、
  p12(~1.07 s)、p01(~1.07 s)、p02(~1.07 s)、p11(~0.76 s)。若按分支数增长
  （p13 72→3240 分支 = 45×）可能会显著高于 12×，需实测。
- 优化建议：(1) 合单 plan（full.py）：省去 14 次实例化/wall 开销，1080p 端到端
  目标 ~10 s 量级；(2) 优先优化 p01/p02/p12/p13/p11（conv+dequant+quant
  链节点多 865–1422 个，可做 elem/quant 融合或减少中间 dense/quant 往返）；
  (3) p13 分支数随 (rows×cols) 增长，列窗口 32 受 gather K≤64 约束，若后续
  支持更大 K/更宽 gather 可减半分支；(4) 权重/常量 hex 静态嵌入使单图 plan
  达 MB 级，可考虑常驻权重 buffer 复用。
