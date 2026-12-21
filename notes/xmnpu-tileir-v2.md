# Tile IR v2：运行时按行参数数组（rowparam）+ f32→u8/i8 输出

- 日期：2026-12-21
- 任务：task-56（kc-elem）后半段；前段 reduce v1 见 `notes/xmnpu-tileir-reduce.md`
- 基线：Tile IR v1（`notes/xmnpu-tileir-v1.md`，task-48）；v0（`notes/xmnpu-tileir.md`，task-45）
- 相关文件：
  - `tools/xmnpu_tileir.py`（`rowparam()`、`OUT_CLAMP_F32`、`_build_body_v1` 的 u8/i8 分支、`
    `_V1Emitter.eval_expr` rowparam 分支、`interpret_buffer` 的 param 输入、`runner_args` P 描述符）
  - `tools/xmnpu_tileir_ops.py`（节点 `tile_pointwise` 末尾输入 P 缓冲、`node_ref`/`node_node`）
  - `tools/xmnpu_graph_compiler.py`（沿用 task-48/56 reduce 的 tileir 最小挂钩，未新增行）
  - `tools/test_xmnpu_tileir_ops.py`（新增 c15–c20 + 负例；`--emit-elf DIR --v2`）
  - `artifacts/xmnpu/tileir/v2/`（6 个确定性 ELF + `manifest.json`）
- 状态：**完成**。本地 32/32 PASS；真机 21/21 逐字节 PASS（连跑 3 次）；kc-guard 已将
  6 个新 ELF 加入 `REVIEWED_P1_ELF_SHA256`（guard §9.18，task-60）；`preflight --allow-waiver`
  对 6 个 plan + 6 个 ELF **PASS**（targets=18、unwaived_errors=0、waived=210）；QA 26/26 PASS。

## 1. 运行时按行参数数组 rowparam

- 表达式：`T.rowparam(index)`（`index` 0..511 = `ROWPARAM_MAX_W-1`；f32 语义；`compute` 必须 f32）。
- 节点：`tile_pointwise` 的 `in` 列表末尾追加参数缓冲 P（`in=[a(,b), p]`），
  P 内容为 `[R, kW]` 小端 f32（`kW = max(index)+1`，GC 缓冲 `bytes ≥ R*kW*4`）；
  `in=[p]` 仅用参数也可（c16）。
- 硬件通路：desc1（B 窗口 0x2000）由 TMA 以 f32（fmt=3）载入 P 行 r：
  `P1={kW,R,1}`、`P2={kW,R,1,1}`、`P3={kW,1,1,1}`；kernel 用
  `movi_v(9, 0x2000 + 4*index)` + `a00 T=9`（偏移寄存器 v9 全 lane 同值 → 512-lane 广播读同址）。
- 约束：rowparam 与 `ld("b")` 互斥（都用 B 窗口；编译期报错 `... cannot also load tensor 'b'`）；
  rowparam 不占 A 窗口，可与 `ld("a")` 组合（c15/c20）。
- 参考：`interpret_buffer(inputs["param"])` 按行 `r = i // W` 取 `p[r, index]`，f32 运算，
  与真机 c15/c16/c20 逐字节一致。

## 2. f32 → u8 / i8 输出（真机验证配方）

真机 probe（`/tmp/kc_elem/probe_sat.py`）结论：

| 语义 | 编码 | 结果 |
|---|---|---|
| f32 clamp（min/max f32 位型常数） | `602/03` max、`602/02` min，`low=(srcB<<12)\|0x100\|srcA` | ★ 真机验证（c01–c03/c17–c20） |
| f32 → s32 RNE（Inf→0x7fffffff，NaN→0） | `756/0c`，`low=0x100\|reg`，dst=reg | ★ 真机验证（cvt 模式 + c17/c18） |
| s32 min/max（`602/1d`/`1f` 裸位型） | 原探针中 `sat_srcA1` 输出全 1、`sat_v0` 全 0x2000（异常，疑似该 op 在 0x602 家族/操作数字段上另有约定） | ✗ 不采用（未确认，勿用） |

采用配方（与 `notes/xmnpu-isa-quant.md` §0 真机配方一致）：
`f32 域 clamp[min,max]`（u8: [0.0, 255.0]；i8: [-128.0, 127.0]）→ `756/0c`（RNE）→
`sync,nop,sync` → 1B 宽 store 的低字节（`a20` 按 out dtype `u8`/`i8` 的 b4/b3；u8 255=0xff，
i8 两补码）。
- 生成代码（`_build_body_v1`）：`movi_v(2, f32bits(bound))` + `602/03`（max）+ `movi_v(2, f32bits(bound))` + `602/02`（min）→ `756/0c` → `sync+nop+sync`；之后走通用收尾 `sync + v0<-v10 + a20 T=0 + SYNC7 + SYNC3`。
- 边界：±Inf、NaN（→0）、0.5/1.5/2.5 银行家舍入、±128.5/-127.5、255.5 等 c17/c18 真机
  全部逐字节与 numpy 参考一致；u8→f32→u8（c19）与 rowparam+f32→u8（c20）同样 PASS。
- f16→u8/i8 仍未验证（编译期拒绝：`f16 compute`/`out_dt` 组合校验）。

## 3. GC 集成

- 复用既有 tileir 挂钩（`xmnpu_graph_compiler.py` L49 import TO；L574-575 `TO.collect_funcs`/
  `elf_name_for`；L907-911 `tile_pointwise`/`tile_reduce` 编译节点；L1290-1292 `TO.node_ref`
  解释分支；L1762 `TO.write_tile_elf` `--emit-elf`）。本次**未再改 GC**（只用了原挂钩字段）。
- 节点输出缓冲按 `buf_bytes_c = ((R-1)*sc+W)*ec` 建；P 缓冲由输入 hex 提供（GC 按输入
  buffer bytes≥... 处理；`node_ref` 取前 `R*kW*4` 字节）。

## 4. 真机验证与证据

```bash
cd "/vol1/1000/DeepSeek 工作区/小米Pad项目"
tools/mlvenv/bin/python tools/test_xmnpu_tileir_ops.py --local-only   # 32/32 PASS
tools/mlvenv/bin/python tools/test_xmnpu_tileir_ops.py --device-only  # 21/21 PASS ×3 连跑
tools/mlvenv/bin/python tools/test_xmnpu_tileir_ops.py --emit-elf artifacts/xmnpu/tileir/v2 --v2
tools/mlvenv/bin/python tools/test_xmnpu_tileir_reduce.py --local-only # 15 PASS（未退化）
tools/mlvenv/bin/python tools/test_xmnpu_tileir.py --local            # offline PASS（未退化）
tools/mlvenv/bin/python artifacts/xmnpu/qa/run_local_tests.py         # 26/26 PASS（35.5s）
```

- 真机流程：`adb -s 192.168.233.158:5555`，持 `/data/local/tmp/fsr4_npu/.devlock`
  （`flock -x 0`）、`timeout 20`、单次执行；`xmnpu_kgraph_run --plan ... --elf-dir ...`，
  ELF 由 GC 确定性 `tile_<hash>.elf` 提供；结果与 `GC.interpret` 逐字节比对。
- 新 ELF（6 个，`artifacts/xmnpu/tileir/v2/manifest.json`）：

| ELF | bytes | sha256 | case |
|---|---|---|---|
| tile_7d8639a40d74.elf | 2344 | ebed72d31de727400c1978d08a4b745ddb8b86fd64d55dc7ca81c5f61974c6be | c15_rowparam_affine_f32 |
| tile_bbc427602f07.elf | 2344 | 3e98da64288c44a329b5db1b8624dfca276ad0356aedb8724528c7771e922684 | c16_rowparam_only_f32 |
| tile_f780e4860d63.elf | 2344 | bee919763a12394855c80109b805fd629733d0ea066e3829b0fc30d769743ec3 | c17_f32_to_u8_sat |
| tile_5340051c83d0.elf | 2344 | 1e093ca333ee4fa4fe2dc0cc52a8671bf42772b3b3a0f3bbe11d005fca7add4c | c18_f32_to_i8_sat |
| tile_8c9df4b10957.elf | 2472 | 6cb5e7335ade5fcda98ef30d341defad2c1b966184d50c1ae4d3ff51ca2142eb | c19_u8_f32_u8 |
| tile_bea3653ee316.elf | 2472 | d8895a22c11db57eed5cf3240b6e4757b3e056835b8864a8db7209890b5c455a | c20_rowparam_u8_out |

- `xmnpu_preflight.py /tmp/kc_elem/pf6 artifacts/xmnpu/tileir/v2 --allow-waiver --summary`：
  **PASS**（targets=18 plans=6 elfs=12、unwaived_errors=0、waived=210；kc-guard 21:03 已把
  6 个 SHA 加入 `REVIEWED_P1_ELF_SHA256` 白名单，各 ELF waived=13，无未豁免项）。

## 5. 限制与后续（未做项）

- 循环/多 tile（rows > 单次 dispatch/TMA 限制）与 predication 仍走调用方分块/外部多节点；
  TileIR v2 的“循环分块”部分未做（本段聚焦 rowparam + u8/i8 输出 + reduce 已落地）。
- i8 min/max（逐点 int 计算）未验证（校验拒绝）；f16→u8/i8 未验证；fp8 未接入。
- rowparam：每行 `kW≤512` 个 f32、索引必须编译期常量；无跨行/多段参数表；f32 之外 dtype
  不支持。
- reduce v1 仅 512-lane 行内归约、宽度必须 512、树形 9 阶段；f16 累加/精度与多行带见
  `notes/xmnpu-tileir-reduce.md`。
- 未改/未碰：`xmnpu_graph_compiler.py` 无新编辑（只用既有 tileir 挂钩）；v0/v1 ELF 与测试
  未退化。

## 6. v2b 扩展（task-59，离线；见 notes/xmnpu-tileir-v2b.md）

- 新增（离线 PASS，真机待 lead 放行 + kc-guard 白名单 `notes/xmnpu-guard.md §9.19`）：
  ① f16→u8/i8/f32 输出（`758/02` 扩宽 + f32 域 clamp + `756/0c` RNE；或 `758/02` f16→f32）；
  ② i8 逐点 min/max/relu/clamp（`758/09` s8→f32 → `602/02|03` → `756/0c`，不用 `602/1d/1f`）。
- `tools/test_xmnpu_tileir_ops.py --local-only` → **41 checks PASS**（新增 `v2b_c21..c28` 8 用例；
  device 端 `--include-v2b` 才跑 v2b_*，默认跳过）。
- 8 个新 ELF 落盘 `artifacts/xmnpu/tileir/v2b/`（manifest.json，sha 清单见 v2b 笔记）；
  GC 无新挂钩（仍用既有 `tile_pointwise` 节点/配置）。

## 7. v2c：row_tiles 多行 tile 尝试（task-59 ①，真机单次失败 → 已撤除）

**结论：真机否定，已撤除**（原“离线完成待放行”假设错误，保留记录）。

- 背景与假设：v1/v2 每个 dispatch block 只处理 1 行（dispatch=R，R≤65535，单行宽≤512
  元素）。曾假设 TMA 多行 box（P3={W,rpb,1,1}）时 block b 装入 GMEM 行
  `b*rpb .. b*rpb+rpb-1`（行 k 在 SMEM 偏移 k*W*elem），从而单 block 展开 rpb 行、
  `dispatch=R/rpb`。
- 离线实现（已删）：`tile_pointwise.row_tiles` + body 展开/行间 `602/14` INT_ADD 更新
  v8/v9/v10；3 个 ELF（tile_ad6e261e3fdf / tile_1f269c71ea9f / tile_a1edf812b6a7，
  sha 43c70a0a… / e58e9ef7… / 99744994…）曾入白名单 §9.20、c29–c31 离线 49/49 PASS。
- **真机单次结果（2026-12-21 22:32，lead 放行；`--device-only --include-v2c --only
  v2c_c29_f32_rowtiles2`，持 `.devlock`、timeout 30、每 case 20s）**：
  内核正常执行（midaGraphInstantiate 0.288ms、LaunchGraphAsync=0、StreamSync=0、
  DeviceSync=0、1.354ms），但逐字节对比失败 `ndiff=384/4096`：**rows 0..4 完全正确
  （前 640B），rows 5,6,7 保持 0x55 未写**。异常即停：未跑 c30/c31/回归；设备
  root/boot_id `26dedf3e-08ea-45fa-84f7-a615a0c1101a`/uptime 连续，`.devlock` 已释放。
- 根因（离线由真机输出 out_y.bin 验证）：**TMA 多行 box 的行起点 = blockIdx（单位步长），
  不是 blockIdx*rpb**：block b 访问行 b..b+rpb-1（窗口行 k 在 k*W*elem）→ dispatch=4
  时覆盖行 0..4（重叠、写入相同正确值），行 5..7 永不写。若 origin=b*rpb 应写全 8 行
  （观测不符）。与 `notes/xmnpu-multiblock.md` “P3[1] 必须 1”“=2/4→多行错误/2 行 tile
  失败”一致：NEG_boxrows2（DemoAdd 只写 row0，第 2 行 SMEM 为 0x55 垃圾，行重叠竞态）
  diff 2038/8192 ≈ 1 行坏。
- 处置：`_validate_v1` 对 `row_tiles>1` 抛 `TileIRError`（消息含真机证据摘要与替代方案；
  reduce 同样拒绝）；移除 v2c 正例/`--include-v2c`/`--emit-v2c`/meta `row_tiles`；
  测试改为 2 个拒绝用例 `rowtiles_unsupported`/`rowtiles_unsupported_u8`（保留
  `rowtiles_reduce`）；删除 `artifacts/xmnpu/tileir/v2c/`；请 kc-guard 撤 §9.20 三 SHA
  （作废，不再有可执行 v2c ELF）。
- 生产替代（已验证）：多行用 `dispatch=R`（每 block 一行、R≤65535）+ 调用方按行带拆
  节点/plan；真机证据保留 `/tmp/kc_elem/c29_out.bin`（rows 5..7=0x55555555）与
  `/tmp/kc_elem/v2c_c29_dev.log`。
- 后续：真正内核循环（counted loop/条件分支/多 TMA）见 §8（离线规格/探针，不进生产）。

## 8. 内核循环/多 tile 机制（离线调研 + 与 kc-asm 机制对齐；不进生产，真机探针待批准）

- **结论（2026-12-22 00:00）**：现阶段“循环/多 tile”**统一走 plan 级**——每 block 仍
  一行/单 tile，跨行/跨宽由多条节点 + `subbuf` 别名视图 + 串行边（TileIR §9）或行带
  copy2d/gather（kc-asm `tools/xmnpu_ops.py`）表达；**不在设备内核内引入新循环/TMA
  迭代**（无 guard 模板契约、标量循环 ALU 未解码、TMA 坐标在循环内如何推进未证）。
- **stock 语料证据**（`artifacts/**/*.elf|*.mida` 扫描）：304 文件、3460 个内核含 TMA
  指令（0xa00/0xa20），其中 **383 个内核在循环区间内出现 TMA load/store**（判据：
  d44/d4c/d54 b4=2 且 target<i 的回边）。例：
  - `artifacts/mac-analysis/kernels/elf17_concatFloat_TMA_block_0.elf`
    `concatFloat_TMA_thread`（368 words，7 回边）：循环体 idx 180–187：
    idx180 `602/14` v6 → idx181 `a00 b4=0x30 low=0x01106000 reg=6`（u8，SMEM
    offset 0x6000=TMA load）→ idx183 `d60/01 b5l=4`（TMA wait）→ idx184
    `a20 b4=0x30 low=0x01107000 reg=6`（SMEM 0x7000=TMA store）→ idx186
    `d00/14 ...` 标量/地址更新 → idx187 `d4c/02` back-edge → idx180，循环计数经
    `d20/01 MOVI.S` + `d00` b4∈{0x13,0x15,0x17,0x20,0x21,0x23,0x2b} 标量 ALU 与
    `d02/06 S_LD.ADDRSTREAM` 地址流，另用 0x6000/0x7000 窗口（超出 TileIR
    A/B/C=0x0000/0x2000/0x4000）。
  - 另有 `elf23_DequantAdd.elf DequantQuant_f16_s8`（1104w，3 回边，loop 147→211
    内 a00/a20；36 TMA）、`elf12_Aisync3DLutU16Kernel.elf Aisync3DLutU8Kernel`
    （512w，58 TMA，回边 221→455）、`elf26_FftF32_Col.elf` 各 FFT 内核等。
  - 读结论：stock 确有“标量计数循环 + TMA load/store”，但循环控制依赖未解码的
    `d00` 标量 ALU 与特殊 sreg（r247/r250/r249 等）、0x6000+ 窗口与流式参数，**不能**
    在当前 guard 白名单（仅 d60/(a00,a20) 的既有 TMA 配方、无 loop/条件执行）下
    照搬；kc-asm 的 convSplitHW 机制（task-58）同样含 `d00` 标量循环 + 固定功能
    描述符绑定（`c00/50`/`c00/20`，无 a00/a20），与本结论一致。
- **与 kc-asm 机制对齐**：`tools/xmnpu_ops.py`（task-53，kc-asm，23:15 落盘）8 个高层
  节点全部在 `expand_ir` 展开成既有已验证原语（copy2d/gather/dense_cvt/tile_*/
  scale_f32/bcast），**不新增 ELF**：`_bands(total, limit=MAX_ROWS=60000)` 行带拆
  copy2d（stock copy2d/gather 行上限 60000）、`MAX_DIM=65535`、`gather K<=32` 列块、
  reduce/softmax/exp 用 pairwise copy2d/tile 树、LRN/IN 用 pixel-band + f32 统计树、
  per-channel quant 用预构 512-lane `mvec`（perchannel 折成 f32 逐 lane 乘）。与
  TileIR §9（宽行列向多 tile + `subbuf` 别名 + 节点链）同属 **plan 级展开** 机制：
  节点数上限受 guard/pack_arena/plan 大小约束（kc-asm `MAX_TREE_NODES=80000` 仅主机侧
  保护；真机大图仍需分段/`--split-nodes` 经验）。
- **guard 契约现状**：`tma_pointwise_v1` 只覆盖单 tile 点式无循环（TMA 配方 + SYNC7/
  SYNC3；禁 d4c/02/d54/02/d44/04 等控制流、禁 loop）；`counted_loop_v1` 仅覆盖 stock
  copyKernel/fillKernel 的 VMEM 循环骨架（body 仅 3–4 words、无 TMA/ALU）；其余含
  TMA-in-loop 的内核会触发 TEMPLATE_* / ISA_*硬错误（新 SHA 无白名单即拒）。
- **§8 后续（需 lead/kc-guard/kc-asm 协同，未做）**：
  1. 若必须内核内循环/多 TMA：先由 kc-asm 解码 stock 标量循环（d00 family 子操作、
     sreg 计数/回边、TMA 坐标推进/多描述符绑定），给出新模板契约草案
     （建议名 `tiled_loop_v1`：明确 prologue/循环体允许 op 集与 sync 配方、只允许
     已验证的标量计数/地址更新、禁任意控制流）；host 静态校验 + interpret 参考；
     最小真机探针（如 1 block 2 行、循环 2 次 TMA load/store）须 lead 批准并持锁，
     不批量试错。
  2. 若走 plan 级（推荐，当前已支持）：宽行 >512 用 §9；行数 >R/dispatch 上限用
     `subbuf`/多节点（每节点 `dispatch=R_t`，R_t≤65535）；大行/多输入用到
     copy2d/gather 时按 kc-asm `_bands(<=60000)`；本任务不再新增内核循环代码。
  3. 与 kc-asm 对齐状态：已发消息询问 loop/TMA 机制结论（m07724）；待回。

## 9. task-59 ①：宽行（width>512）列向多 tile + subbuf 别名 + TMA 尾块截断（离线 PASS；真机待放行）

- 状态（2026-12-22 00:00）：**离线完成**，本地 `test_xmnpu_tileir_ops.py --local-only`
  **51/51 PASS**（旧 41 + 2 宽行正例 + 1 reduce 拒绝 + 4 local-wide + runner_args 拒绝 +
  v0 宽行拒绝等）；**preflight 实测（更正 §9 初稿）**：
    * `wide_c30`（`tile_dbd4f042642e.elf` sha256 71256a94…d961）：`--allow-waiver
      --template-policy` **PASS**（waived=11，reason=`template-policy:
      tileir_pointwise_v1`，无需 SHA 入册）；不带 `--template-policy` 时 FAIL
      （未入册 ISA_SYNC x18/ISA_CTRL x4）。
    * `wide_c31`（`tile_755d2fda1724.elf` sha256 4d0c1f00…6a1e）：`--allow-waiver
      --template-policy` **FAIL**（unwaived：ISA_SYNC x11、ISA_CTRL x2、TEMPLATE_OP
      x1 [idx23 `756/0c` f32→s32]、TEMPLATE_CONTROL x1 [idx25 `d40/00` NOP 垫片]、
      TEMPLATE_BODY x1 [a00 载入混合 b4 f16=0x50 + f32 rowparam=0x0]、TEMPLATE_SYNC
      x1 [“flushed load vregs [3] lack required 758 CVT”]）；plain `--allow-waiver`
      也 FAIL（ISA_SYNC x22/ISA_CTRL x4，SHA 未入册）。
    → 已发消息更正 kc-guard（m07801）：请复核 `tile_755d2fda1724.elf` 后入
    `REVIEWED_P1_ELF_SHA256` 或扩展模板覆盖“f16-in+f32-rowparam+u8/i8-out +
    body NOP 垫片/756/0c”配方；之前 23:49 信里“两 plan 均 template-policy PASS”为
    误述，已更正。
    * **00:06 更新：kc-guard 已复核并双双入册**（`REVIEWED_P1_ELF_SHA256`，guard
      task-68，notes/xmnpu-guard.md §9.23；备注 device NOT RUN）。现 preflight：
      c30 `--allow-waiver` PASS（waived=11）且 `--template-policy` PASS；
      c31 **plain `--allow-waiver` PASS（waived=13）**，`--template-policy` 仍报
      TEMPLATE_*（按 kc-guard 备注：c31 用 plain `--allow-waiver`；模板扩展另行）。
      **真机仍未跑**：等 lead 队列（squeeze 定位后统一排）。
- 背景：§7 已否定 TMA 多行 box（行起点=blockIdx 单位步长，重叠）；v1 pointwise 原限
  width≤512（一行一 block），宽于 512 的行无法表达。采用**列向切 tile**：同一逻辑行
  `W>512` 拆成 `ceil(W/512)` 个 512-lane 列 tile（TMA P3 box `Wt=min(512, 剩余)` 截断
  尾块 load/store），每 tile 仍 `dispatch=R`、每 block 一行。
- 修改（最小 hunk）：
  - `tools/xmnpu_tileir.py`：`MAX_WIDTH=65535`；`TileFunc.validate` pointwise v1 允许
    `1<=width<=MAX_WIDTH`（v0 仍 1..512，reduce 仍必须 512）；`runner_args` 对
    `width>512` 抛 `TileIRError(... wide row ...)`（宽行仅经 TO/GC plan）；
    `canonical_func_key` 对宽行（v1 pointwise width>512）规范化为
    `n=512, rows=1, width=512, stride_{a,b,c}=512`（body 不依赖 W/R/stride，保证同
    recipe 一个确定性 kernel/ELF，窄行 key 逐字节不变）。
  - `tools/xmnpu_tileir_ops.py`：新增 `node_nodes(nd, nid, tile_elf)` → 节点条目列表：
    `W<=512` 返回 1 条（字段/args 与旧 `node_node` 等价）；`W>512` 生成 `ceil(W/512)` 条：
    t=0 直接父缓冲；t>0 的 A/B/C 用别名 `"<nid>__t<t>_a/b/c"`（`off=t*512*elem`）并在
    条目 `aliases=[(alias,parent,off_bytes)]` 暴露；args 中 TMA 引用别名；P（rowparam）
    仍直接父缓冲 box=kW；node id 为 `<nid>_t<t>`（单 tile 时仍 `<nid>`）；`W=Wt`。
    旧 `node_node` 保留（单 tile），宽行调用时抛 `TileOpError` 提示改用 `node_nodes`。
  - `tools/xmnpu_graph_compiler.py`（tile 分支 L907–947 最小 hunk）：遍历 `TO.node_nodes`；
    父缓冲（out/a/b/p）只 `add_buf` 一次；对每个 tile 的 `aliases` 调
    `add_alias(an, par, off, bufs[par]["size"]-off)`（plan `subbuf` 行）；按 `in_names`
    接生产者边 + 列 tile 串行链 `t-1 → t`（末 tile 为 `producers[out]`）；interpret 分支
    不改（`TO.node_ref`/`T.interpret_buffer` 原生支持任意 W/stride）。
  - `tools/test_xmnpu_tileir_ops.py`：新增 `wide_` 用例 2 个（不进入 v1/v2/v2b 的
    manifest 过滤）：`wide_c30_f32_affine_relu_800`（f32 W=800 → 2 tile 512+288，rows=3，
    `relu(a*p6+p7)`，p6=1.5,p7=-0.5，常数缓冲 4B+4B）、
    `wide_c31_rowparam_f16_u8_1100`（f16→u8 W=1100 → 3 tile 512+512+76，rows=3，
    rowparam[3,2] f32，`a*p0+p1` RNE+sat）；负例 `reduce_width_1024`；`local-wide`
    断言 plan 结构（c30: 2 node/2 subbuf；c31: 3 node/4 subbuf）与 `runner_args`
    拒绝、v0 width=800 拒绝；新增 `--emit-wide DIR`（`emit_artifacts(wide_only=True)`）。
- 产物 `artifacts/xmnpu/tileir/wide/`（2 ELF 各 2472B，重 emit 逐字节一致）：
  - `tile_dbd4f042642e.elf` sha256 `71256a94120dd74027b562e73681a788f3e5f2e0be1551038e170abb5765d961`
    （kernel `tile_dbd4f04264`，wide_c30）；
  - `tile_755d2fda1724.elf` sha256 `4d0c1f0029ee6a1e8780ac2467fee0287b032d4ff8b8b5f36fce00e0ddfe6969`
    （kernel `tile_755d2fda17`，wide_c31）；
  - `manifest.json`（task/count/elfs/checks；device 标 NOT RUN）。
- 生成 plan 检查（c30 847B / c31 1238B）：`subbuf` 偏移/大小与父缓冲一致（如 c30
  `subbuf n0_tile_pointwise__t1_a a 2048 11648`、`..._c y 2048 7552`；c31 4 条）；
  尾 tile P3=`288,1,1,1` / `76,1,1,1`；desc0/1 相同输入视图（未用 desc1 合法）。
- preflight（离线，`--allow-waiver --template-policy --summary`）：两 plan 均 PASS
  （waived 22；仅模板既有 `ISA_SYNC_UNVERIFIED` b4=2 low=0 b5l=1 与 `d4c/06` at 0x1f8）；
  不带 `--template-policy` 时因新 SHA 未入白名单 FAIL（`unwaived ISA_CTRL/ISA_SYNC`），
  属流程预期，待 kc-guard 复核加白。
- 限制/风险：`width<=65535`（TMA u16 stride/rows 限制）；宽行仅 v1 pointwise（reduce 仍
  512、v0 仍 512）；内存为父缓冲全宽行（stride≥width，subbuf 视图不复制）；TMA 尾块
  box 截断与多节点同 ELF 的列 tile 顺序执行**尚无真机证据**（本地 interpret 与
  numpy/GC 对拍一致），真机须逐字节验证 c30/c31。
- 下一步：kc-guard 复核 c31 ELF（入 `REVIEWED_P1_ELF_SHA256` 或扩模板；c30 已可经
  `--template-policy`）；lead 放行后单次真机（`wide_` plan 模式/脚本
  `artifacts/xmnpu/tileir/wide/device/run_device.sh`，最小用例、持锁/timeout、先 c30
  后 c31），通过后更新 `notes/xmnpu-toolchain-status.md` 与 task-59 标 complete；若尾块/
  多节点在真机失败，保留日志并离线定位（不要反复试错）。
- lead 确认（00:09）：c30 用 `--allow-waiver --template-policy`，c31 仅 `--allow-waiver`
  （模板策略另议，不要求现在扩）；真机批次排在 squeeze 根因修复验证之后（先 squeeze 新
  plan，再 wide_c30/c31，再其他模型/ops 单测）；`tools/` 冻结期间配合不改工具文件。
- 设备用例（已备好，离线生成，未真机）：`artifacts/xmnpu/tileir/wide/device/`
  - `wide_c30_f32_affine_relu_800/`：plan.xkg(sha256 d8cf571a…)、tile_dbd4f042642e.elf、
    a.bin(9600B)、expected_y.bin(9600B, sha256 a3eb6e26…)、meta.json；
  - `wide_c31_rowparam_f16_u8_1100/`：plan.xkg(sha256 8540e611…)、tile_755d2fda1724.elf、
    a.bin(10696B)、p.bin(4120B)、expected_y.bin(4096B, sha256 d4b6444b…)、meta.json
    （out buf 4096B：有效 3300B + 尾 0x55 填充；runner out 初值 0x55，见
    `tools/npu/src/xmnpu_kgraph_run.cpp:294/323/960` 与 notes/xmnpu-runner.md:52）；
  - `run_device.sh`（`bash -n` 语法已查）：持 `.devlock` flock -x + timeout 30、外
    timeout 120、前后健康检查（adb state/su id/boot_id/uptime/锁状态）、boot_id/root
    异动立即 abort、cmp 逐字节比对 sha256。
- 测试：`tools/test_xmnpu_tileir_ops.py --local-only` → 51 checks PASS（复跑确认）；
  `--emit-wide DIR` 重 emit 与 artifacts/xmnpu/tileir/wide 逐字节一致。

## 10. README/交付建议（给 lead；我未改 README）

- 状态建议加一行：TileIR v1（dtype 组合/params/rowparam/stride/f16→u8）、v2b
  （f16→u8/i8、i8 逐点 min/max 安全配方，真机 8/8）、**宽行列向多 tile（width>512
  ≤65535，`subbuf` 别名 + TMA 尾块截断；离线 PASS，真机待 kc-guard 入册 c31 + 队列）**；
  已否决项：TMA 多行 box（row_tiles>1；§7）。
- 命令建议：
  * `tools/mlvenv/bin/python tools/test_xmnpu_tileir_ops.py --local-only`（51 checks）
  * `tools/mlvenv/bin/python tools/test_xmnpu_tileir_ops.py --emit-wide artifacts/xmnpu/tileir/wide`
  * 真机（批准后）：`bash artifacts/xmnpu/tileir/wide/device/run_device.sh`
   * 预检：c30 用 `xmnpu_preflight.py PLAN ELF --allow-waiver --template-policy`；
     c31 用 plain `--allow-waiver`（已入白名单；模板扩展另议），见 §9 更正与 §9.23。
- 其他交付线索：`notes/xmnpu-tileir.md`（v0）、`-v1.md`（v1）、`-v2.md`（v2/§7 v2c 失败/
  §8 循环调研/§9 宽行）、`-v2b.md`（f16→u8、i8 min/max、真机 8/8）、`-reduce.md`、
  `notes/xmnpu-elem-kernels.md`（task-9/11 elem affine/per-channel 方案，真机 PASS）、
  白名单与模板见 `notes/xmnpu-guard.md` §9.12/§9.14–§9.19（§9.20 已撤）。
- 待办清单：kc-guard 复核 c31（已完成，task-68：c30/c31 均入 `REVIEWED_P1_ELF_SHA256`，
  guard §9.23、guard 82/82、preflight 23/23）；lead 排 wide 真机（队列：kc-model M1
  tinyyolov2→superres→googlenet 完成后经 lead 放行；01:29 解冻 tools 可写，但真机仍等
  lead 放行）；通过后更新 notes/toolchain-status 并标 task-59 complete。

## 11. task-59 ① 规格与本地验收矩阵（2026-12-22 00:55，补充 §8/§9）

- **内核内循环/多 TMA 迭代：明确不支持（fail-closed）**。与 kc-asm 对齐（m07877）：
  stock copyKernel/fillKernel 的 `counted_loop_v1` 是既有特例；convSplitHW 主路径为固定
  引擎配置（c00/50+c00/20 绑定描述符 + OP50/OP51/f00/f10/e00），无 a00/a20 或向量循环；
  `tools/xmnpu_ops.py` 与 TileIR 的做法一致——**plan 级展开**（节点串行链 + `subbuf`
  别名 + band 拆分），生成器不产出含分支/回边/循环计数的内核。负例由 guard/preflight
  与生成器静态校验拒绝（无新模板 `tiled_loop_v1` 前不实现内核循环）。
- **列向多 tile 规格**（v1 pointwise，`width>512`；v0 与 reduce 仍限 512）：
  1. 条件：`kind=pointwise`、`mode=v1`、`1<=width<=65535`、`width<=stride<=65535`、
     `1<=rows<=65535`。
  2. 切分：`nt=ceil(W/512)`，tile `t=0..nt-1`：`off_t=t*512*elem`，
     `Wt=min(512, W-512*t)`。`t=0` 直接父缓冲；`t>0` 用别名
     `<nid>__t<t>_a|b|c`（`subbuf NAME PARENT OFF SIZE`，`off=off_t`，
     `size=parent_size-off_t`）；rowparam 的 P 描述符对每个 tile 相同（`box=kW`）。
  3. TMA：`P1=(stride,R,1)`、`P2=(stride,R,1,1)`、`P3=(Wt,1,1,1)`；`dispatch=R`、
     `block=512`、`traversal=0`、`shared=0x20000` 不变（每 block 一行）。尾 tile 的
     `Wt<512` 由 TMA box 边界截断 load/store；tile 外字节保持初始值（`0x55`）。
  4. kernel/ELF：`canonical_func_key` 对宽行规范化为
     `n=512, rows=1, width=512, stride_a=stride_b=stride_c=512`（内核体不依赖 W/R/stride）
     → 同一 recipe 只产 1 个确定性 kernel/ELF（`tile_<key[:10]>` / `tile_<key[:12]>.elf`）；
     窄行 key 逐字节不变。
  5. 校验：`width>65535`、`width>stride`、`stride>65535`、v0 `width>512`、
     reduce `width!=512` 均抛 `TileIRError`；`runner_args` 对 `width>512` 明确拒绝（宽行
     只能经 `TO.node_nodes` + GC plan）；`TO.node_node` 对宽行抛 `TileOpError`（改用
     `node_nodes`）。
  6. 参考语义：逐点算子各列 tile 无跨 lane 依赖，GC `interpret` 对原宽节点整行解释与
     设备上 nt 个 tile 节点串行执行**逐位等价**（本地 `local-wide` 已对拍 numpy 参考）。
     行维度由 `dispatch=R` 的独立 block 完成（R 行、每行 nt 个 tile 串行），非块内循环。
- **本地验收矩阵**（`tools/mlvenv/bin/python tools/test_xmnpu_tileir_ops.py --local-only`
  → **51/51 PASS**；`--emit-wide` 重 emit 2 ELF 与 `artifacts/xmnpu/tileir/wide/` 逐字节一致）：
  * `wide_c30_f32_affine_relu_800`：f32 affine+relu，W=800（2 tile 512+288），rows=3，
    常量 ka=1.5/kb=0.0/bias=-0.5；plan 2 node/2 subbuf；p6/p7 C 缓冲 4B+4B。
  * `wide_c31_rowparam_f16_u8_1100`：f16→u8，W=1100（3 tile 512+512+76），rows=3，
    rowparam[3,2] f32，`a*p0+p1` RNE+sat；plan 3 node/4 subbuf。
  * 负例/拒绝：`reduce_width_1024`、`runner_args` 宽行拒绝、v0 width=800 拒绝；
    窄行 `node_nodes` 返回单条且 `node_node` 字段等价（旧 41 例回归全过）。
  * 真机用例（脚本就绪，待 lead 队列）：`wide/device/wide_c30_*`、`wide/device/wide_c31_*`
    （plan sha256 `d8cf571a…`/`8540e611…`；期望输出 sha256 `a3eb6e26…`/`d4b6444b…`；
    持 `.devlock`+timeout+boot_id 校验+cmp 逐字节）。
- **② i8 min/max 与 f16→i8/u8 输出（此前 v2b 已完成，真机 8/8 PASS，c21–c28）**：
  i8 min/max 走 `758/09`（s8→f32）+ `602/02|03`（f32 min/max）+ `756/0c`（f32→s32 RNE）
  安全链，未使用异常的 `602/1d/1f`；f16→i8/u8 走 `758/02`（f16→f32）+ f32 clamp +
  `756/0c` 低字节 store；详见 `notes/xmnpu-tileir-v2b.md` §3–§5。

## 12. 循环/多 tile 真机语义约束、predication 与 P2 代码生成缺口清单（2026-12-22 01:35，离线）

### 12.1 循环/坐标机制：已验证 / 不可用 / 未验证
- **已验证**：plan 级展开（多节点串行链 + `subbuf` 别名 + `dispatch=R` + TMA 静态描述符）
  是唯一真机验证过的多 tile 机制（v1/v2/v2b 全部真机 PASS；wide c30/c31 离线 PASS 待真机）；
  `a00/a20` 用 vreg 偏移在窗口内寻址；reduce v2 在 kernel 体内用固定 9 阶段移位 + SMEM
  重载折叠（展开、无回边）；同步配方（SYNC3+SYNC7 等）。
- **stock 计数循环特例**：`counted_loop_v1`（guard 模板）仅覆盖 copyKernel/fillKernel；
  观察到的循环机制为 `d20/01`(MOVI.S 计数) + `d00` 标量 ALU（b4∈{0x13,0x15,0x17,0x20,
  0x21,0x23,0x2b}）+ `d4c/02` 回边 + `d02/06`(S_LD.ADDRSTREAM) 等（见
  `/tmp/kc_elem_tma_loop_disasm.txt` 与 `notes/xmnpu-isa-codegen-patterns.md`）；TileIR
  生成器不产这种形态，**不作为通用循环能力**。
- **不可用（有证据）**：TMA 多行 box（v2c row_tiles 真机证伪，§7）；convSplitHW 的
  a00/a20 循环（kc-asm m07877：固定引擎配置，无循环内 TMA）；`602/1d/1f` s32 min/max。
- **未验证（P2 引入前须静态解码+guard 模板+小规模单次真机探针）**：
  1. 内核内受控计数循环（`movi/inc/cmp/branch` 语义、嵌套循环、loop-carried 寄存器/
     同步约束）；目前只有 stock 模板示例，无自有生成配方。
  2. 循环体内重发 TMA / 更新 TMA 描述符坐标与长度（描述符在 kernel args 静态给出；
     未见运行时改写描述符或坐标寄存器的已验证编码）。
  3. 标量条件分支（if/else）、由 runtime 参数（slot 6/7 u32）给定的动态循环上限。
  4. lane 级比较/选择（cmp/sel/cmov）与 masked load/store（谓词化）。
  5. 双缓冲/与 DMA 迭代重叠的流水（ST 语义未验证）。
- **真机语义约束（现有机制下必须遵守）**：
  * 尾 tile（`Wt<512`）中 lane≥Wt 的 SMEM/窗口值是旧值/未定义；逐点点算直接 store 由
    TMA box 截断安全，但任何跨 lane 运算/归约/移位不能在 `Wt<512` 下进行（reduce 固定
    width=512）。
  * `dispatch=R` 精确匹配行数；超出 R 的 block 会写 0，不能依赖。
  * `P3` box 行数必须 1；`stride/R` u16≤65535；box 宽度截断 load/store。
  * `a20` 存后重载 `a00`：必须 `SYNC3(b4=2,low=0,b5l=3)` 后再 `SYNC7(b4=1,low=0,b5l=7)`；
    A 窗口 store 后 stale；CVT/ALU→store 至少 2 个 sync 槽。
  * rowparam 需要 f32 compute，且 P 必须是最后输入；`kW<=512`。
  * 宽行（`W>512`）仅经 `TO.node_nodes`/GC plan（`runner_args`/`node_node` 拒绝/报错）。

### 12.2 Predication 现状与缺口
- **已有**：TMA box 尾块截断（load 零填/store 不写越界字节）、OOB 零填；标量常量（C 缓冲）
  与 runtime u32 参数；`min/max` 做 clamp/relu（f32/f16/u8；i8 走 f32 链）；plan 级
  条件形状（每节点 box 不同）。
- **缺口**：lane mask/比较选择（Where/条件/非连续有效 lane）；masked store（仅连续前缀
  可用 box 截断替代）；可变行宽（每行不同 W）或动态边界；scatter/predicated 写回；非连续
  掩码归约。
- **当前 workaround**：尾部用 box 截断；激活/clamp 用 min/max/代数等价（relu= max(x,0)）；
  结构化重排（transpose/concat/pad/slice/interleave）用 layout/phase/gather plan 级展开；
  不规则写回用 kc-asm interleave/phase 内核（task-8）；条件赋值在缺 sel 前不生成。

### 12.3 P2 通用代码生成需补的 IR/内核原语清单（按优先级）
1. **计数循环模板 `tile_loop_v1`**：for/嵌套循环（计数 mv/inc/cmp/branch）、loop 寄存器与
   同步约束、guard 模板；先在本地仿真 + stock 解码，再最小真机探针（N=1..4 累加、分支
   跳过），验证前生成器只用 plan 级展开。
2. **TMA/坐标更新原语**：运行时坐标/偏移更新或确认仅能 plan 级静态描述符；3D/多维
   stride、per-row 变长边界；绕开 u16 65535 限制（多段/多节点拼接）。
3. **Predication/选择**：lane 比较 + 选择、masked load/store、有效 lane mask 传递
   （尾部/Where/激活/量化分组）。
4. **dtype/CVT/ALU 补全**：i8/u8 原生 min/max/sat/compare（现 i8 走 f32 链、u8 已有 0x02/
   0x03）、f16→i8/u8 直连 CVT（现经 f32）、f16 域 ALU 完整集、位运算/移位、fp8、
   s32 向量 min/max 替代（禁用 602/1d/1f）。
5. **参数数组/广播**：per-channel/多维参数（现 rowparam f32 [R,kW] kW≤512 仅 f32
   compute + 2 个 u32 scalar 槽）；通用 xparam/va5 数组读取；常量/权重不经 rowparam 的
   加载方式。
6. **归约/扫描生成化**：一般宽度/多行归约、C 维归约、prefix/scan（Softmax/IN/LN/LRN
   生成式实现）；kc-asm ops 内核 plan 级组合可用，P2 需模板生成。
7. **scatter/interleave**：kc-asm phase 内核（task-8）可复用；若非连续/任意 stride
   scatter 写回需 TMA strided store 或 SMEM 重排+store（未验证）。
8. **图/内存/调度**：多行/多 band 自动切分（宽行列向切分已实现，可推广）；自动 subbuf
   别名；L2/SMEM 双缓冲/流水；大图自动 split（instantiate 上限 ~7081 节点；e2e 侧
   >4096 用 `--split-nodes 3000 --no-inspect`）；ELF 去重（canonical key 已有）。
9. **guard/评审规模化**：新 recipe 模板契约（c31 f16-in+f32-rowparam+u8-out 目前不在
   `tileir_pointwise_v1` grammar，需扩模板或 SHA 入册）；P2 自动 ELF 需结构化模板校验
   （kc-guard task-55 方向）替代逐 SHA。
10. **算子缺口（与 kc-asm 对齐）**：layout 10 节点（plan 展开，已真机）；kc-asm ops
    （lrn/instance_norm/exp/softmax/div_bcast/resize/pad_reflect/reduce 等，本地 8/8
    PASS，待真机/接入）；per-channel quant 无 stock 直连 → `elem_affine_f32`/
    `elem_mul_f32`（mvec）+ `stock_quant_f32_i8(scale=1)`（kc-elem task-9/11，真机
    PASS）；Resize/Cast/量化传播见 kc-ir lowering 缺口。

### 12.4 与 kc-asm 的分工/协调
- kc-asm：ops 内核/池化/bcast、plan 级 banding（MAX_ROWS=60000）、convSplitHW 机制、
  counted_loop 模板；已确认 ops/tileir 均 plan 级展开、无已验证的内核内 TMA 循环
  （m07877）；若要做 tile_loop/坐标更新探针，需先静态解码 stock 循环内核再设计单次
  真机探针（报 lead 批准）。
- kc-elem：TileIR 表达式/宽行多 tile/别名/rowparam/reduce/predication 生成器与仿真；
  elem_affine_f32/elem_mul_f32（per-channel f32，task-9/11）。
- 待办：向 kc-asm 发 §12.3 缺口清单对齐（循环计数/TMA 坐标更新/scatter/i8-u8 算子）；
  收到反馈后补记；真机 wide c30/c31 等 lead 放行。
