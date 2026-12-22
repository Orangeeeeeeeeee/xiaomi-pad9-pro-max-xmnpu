# P2 生成式循环内核设计（tile_loop / alu_loop_v1 / tma_loop_v1）

作者：kc-elem（2026-12-22 11:10，lead 指示的设计稿，**先评审、后实现**）
状态：**设计稿（离线）**。不修改 GC / 不新建 ISA 编码 / 不触设备；本轮只落设计、待
kc-ir（task-90）、kc-asm（task-87）、kc-guard2 评审后再排实现任务。

依据材料：
- `notes/xmnpu-p2-loop-semantics.md`（kc-asm：copyKernel 计数循环骨架、d00/d02/d4c 边界、c00 绑定、模板建议）
- `notes/xmnpu-p2-loop-research.md`（kc-elem：stock 扫描、方案对比、模板草案）
- `notes/xmnpu-p2-probes.md`（P-M1-loop 真机 PASS、P-L1 multi-pass FAIL 归档、P-L2 语义缺口）
- `notes/xmnpu-p2-tileir-interface.md`（kc-ir 的 lowering↔backend 接口与 LoopSpec 提议）
- `notes/xmnpu-p2-rowfallback.md`（已验证的 plan 级行回退与 GC 集成）
- `notes/xmnpu-p2-tileir-loop.md` + `tools/xmnpu_tileir_loop.py`（kc-ir task-90，评审时以其最新落盘为准）
- `tools/xmnpu_tileir.py` / `tools/xmnpu_tileir_ops.py` / `tools/xmnpu_tilegen.py` 当前实现

---

## 0. 结论摘要（供排期/评审）

1. **两层命名分开**：
   - `tile_loop`：IR / 编译期描述（对应 kc-ir task-90 的 `LoopSpec`/loop program，可含 compile-time
     `serial` 循环与保留的 kernel-loop 模式；只影响生成与 canonical key，不是 guard 模板名）。
   - **guard 模板/设备模板名**：`alu_loop_v1`（档 A，ALU-only 计数循环，VMEM/寄存器路径）与
     `tma_loop_v1`（档 B，循环内 TMA load/store + 描述符/偏移推进）。**不复用** `counted_loop_v1`
     （现仅允许 stock copy/fill）、**不使用** `multi_tma_pass_v1/v2`（P-L1 双 pass 真机 FAIL 已归档：
     pass1 未生效、sync7+sync3 仅末段收尾，见 `notes/xmnpu-p2-probes.md` §8）。
2. **现状基线**（只有这四类有真机 PASS 证据，其余必须 fail-closed）：
   - 单 pass `tile_pointwise` v1（含行参数/宽行列向 multi-node + `subbuf` 别名）；
   - `row_fallback`（GC TILE 分支按行展开多节点；真机 09:51/09:53 两组合 PASS；`E_ROW_ALIGN` 校验）；
   - `tile_reduce` v2（已验证）；
   - **P-M1-loop（`aluLoopProbe`）**：copyKernel 计数循环骨架 + `pre_prologue`/`pre_store` ALU 钩子，
     真机单次 PASS（06:20，`len=8`、`block=128`、out[0:8]=1..8、其余 0，4096/4096 字节一致）。
3. **第一阶段落地顺序**（评审通过后）：
   - **Step 1（可立即做，离线）**：`TileIR loop` 接口/校验/canonical key（kc-ir task-90）+
     `xmnpu_tileir_loopgen.py` 的 **compile-time 展开/静态模板复用**（不产生新 ISA 编码）+
     `alu_loop_v1` 的 **P-M1 同构生成器**（仅限与 P-M1 完全相同的骨架/指令；先只做
     本地生成、guard 契约评审、再决定是否单独开真机窗口）。
   - **Step 2（等 kc-asm task-87）**：P-L2a 最小 TMA-in-loop 探针（2 描述符/固定计数）语义表 →
     `tma_loop_v1` guard 契约 → kernel 生成器。**在 P-L2a 真机 PASS 前，生成器 `supports()` 返回
     False（明确报错），不生成任何含 TMA 循环/回边的 ELF**。
   - **Step 3**：GC 最小 hunk 接入 `loop=` 元信息（opt-in；默认 plan sha 逐字节不变），
     `row_fallback` 继续作为已验证的保底/回退路径。
4. **关键硬件硬约束（已确认，设计必须遵守）**：
   - 计数循环的 64-bit 计数**必须走参数流 word4（`u64@slot4`）**：`d02/13 low=0x6004`（初值）与
     每轮 tail `d02/13 low=0xc004`（更新 s250）；`d4c/02 reg=fa` 回跳（20-bit signed PC 偏移）；
     `d44/02 reg=f7` 早退；`s247=0` epilogue 哨兵；**不得自造 `d00` 算术/减一**；
   - 这与当前 TMA v1 ABI `[0x0300,0x0302,0x0304,0x0206,0x0207,0x0208]` 的 **C 描述符占 slot4**
     冲突 → `tma_loop_v1` 必须声明 `abi`/`desc_slots`（候选 `[0x0300,0x0302,0x0304,0x0306]`：
     A@0、B@2、count@4、C@6，C 绑定 low 改 `0x806/0x20806`；**均未验证**，P-L2a 前禁止生成）；
   - `sync7+sync3` 只允许出现在**末段收尾**并紧接 stock suffix 的 `d4c/06`（stock 语料 727/727
     对均如此；P-L1 FAIL 的核心教训之一）；循环体/非末段不得发 `sync7/sync3`；
   - TMA box 行宽 ≤512（无 `box>512` 证据）；多行 TMA box 失败（`row_tiles` 已否定）；
     `a00/a20` 窗口语义仅 3 窗口 A=0x0000/B=0x2000/C=0x4000 已验证；更多描述符窗口映射未验证；
   - 已知验证过的同步：TMA load 等待 `sync(1,4)`；ALU→store 前需 `sync(1,7)+sync(2,3)`（末段）；
     `sync(1,1)` 用于 CVT 后；body 中段的其它 sync 组合在 `tma_loop_v1` 中未经真机验证。
5. **性能/收益定位**：真正减少 plan 节点数的是 **档 B（TMA-in-loop 多行/多 tile）**；档 A
   `alu_loop_v1` 主要减少指令/ELF 体积（不减少节点数）。`row_fallback` 不减少节点数但已在真机
   证明且无需新 ISA；因此在 P-L2a 未通过前，模型层多行仍走 `row_fallback`/现有展开。

---

## 1. 能力基线与失败教训（设计边界）

### 1.1 已验证（可作为生成规则）

| 项 | 证据 | 设计用途 |
|---|---|---|
| `tile_pointwise` v1（单 pass、TMA load→ALU→a20→sync7+sync3→suffix store；f32/f16/u8/i8 输出；rowparam f32 [R,kW]；运行期 u32 slot6/7） | 21/21+ 真机 PASS（v1/v2/v2b） | `tile_loop` 的 body 生成器复用同一批 ALU/CVT/sync 配方 |
| 宽行 `node_nodes` 列向 512 tile + subbuf 别名（W>512） | 真机/集成证据（v1/v2 宽行） | loopgen 的宽度上限仍 512/box；宽行优先用外部列 tile |
| `row_fallback` 逐行节点展开（scalar/rowparam/f16→u8） | 09:51/09:53 真机 PASS，1024/1024 字节一致 | 作为多行保底；loopgen 不替代它，直到 `tma_loop_v1` 真机过 |
| `alu_loop_v1` 同构骨架：copyKernel 计数循环 + ALU 钩子 | P-M1-loop 06:20 真机 PASS | **仅限同构生成**；泛化规则须 guard 模板复核 |
| `tile_reduce` v2 | 真机 21/21+ | 归约继续使用现有 reduce 路径，不放进首版循环 |

### 1.2 已失败/禁止（fail-closed）

- **P-L1 multi-pass（v1/v2）**：同内核体内顺序两段 TMA load→ALU→a20，非末段带 sync7+sync3；
  真机输出与 pass0 完全相同（pass1 未生效），并发现 stock `sync7→sync3` 总紧跟 suffix `d4c/06`。
  结论：**单内核多 pass 复用 TMA 窗口不成立**；`multi_tma_pass_v1` 模板契约未落地、v2 已冻结；
  不再把多 pass 作为 TMA-in-loop 的替代实现。
- **`row_tiles>1` 多行 TMA box**：真机结果行起点/步长错乱（rows 5..7 未写）；`row_tiles` 字段已移除/拒绝。
- **`d00` 手拼计数/比较**：语义未解；P-M1 能 PASS 是因为完全沿用 copyKernel 已验证骨架，
  未引入新 `d00`。任何生成器不得合成新的 `d00` 编码。
- **c00 描述符绑定外推**：slot→窗口映射仅 stock DemoAdd 3 槽已验；`c00/50` 的 reg 不固定；
  4+ 描述符/窗口地址（slot8、低位 `0x808` 等）未验证。
- **动态 predication/mask**：未验证；首版不生成（尾块用外部节点或已验证的 box 截断）。

### 1.3 未验证/待探针（`tma_loop_v1` 的阻塞项，归 kc-asm task-87 / P-L2a）

- TMA load/store 在循环体中的指令顺序、TMA 与 `sync(1,4)`/其它同步的交互；
- 每轮 TMA 坐标/地址推进机制（描述符内坐标寄存器？`d00`/`d02` 流更新？还是每轮 `a00/a20` 的
  `low`/reg 偏移？）；`advance` 的精确编码与单位（元素/字节）；
- 循环计数与 TMA 描述符共存的参数槽 ABI（见 §4.2 候选方案）；
- 循环内 store 的 sink 语义（`per_iter` 是否安全；是否可能只有 epilogue store 可重启）；
- `len` 对 TMA 循环的截断/越界/早退行为（P-M1 仅验证 VMEM 1D `len=8`）。

---

## 2. 角色与交付边界

| 角色 | 范围 | 产物 |
|---|---|---|
| kc-ir（task-90） | loop/predication IR schema、校验、序列化、canonical key、guard contract 输出 | `tools/xmnpu_tileir_loop.py`、`tools/test_xmnpu_tileir_loop.py`、`notes/xmnpu-p2-tileir-loop.md` |
| kc-elem（本设计） | 生成后端（把 loop IR 变成 ELF/plan 片段/interpret 参考）、`alu_loop_v1`/`tma_loop_v1` 发射器、与现有 tile_pointwise/row_fallback 衔接、测试 | `tools/xmnpu_tileir_loopgen.py`、`tools/test_xmnpu_tileir_loopgen.py`、本设计后续实现笔记 |
| kc-asm（task-87） | TMA-in-loop 语义表、P-L2a 探针、ABI/推进编码确认、guard 契约草案 | `notes/xmnpu-p2-loop-semantics.md`、`tools/xmnpu_p2_probes.py` 等（已有） |
| kc-guard2 | `alu_loop_v1` / `tma_loop_v1` 结构模板、负例、SHA 白名单、真机放行前复核 | `tools/xmnpu_guard.py`、`notes/xmnpu-guard.md` |
| lead | 放行设计/实现/真机窗口；裁决跨人接口 | 消息/任务单 |

**写范围仲裁**：首版 loopgen 新文件 `tools/xmnpu_tileir_loopgen.py` 独立；不改
`tools/xmnpu_tileir.py`（除 kc-ir/kc-elem 协调后的最小集成点）、不改
`tools/xmnpu_graph_compiler.py`（直到 Step 3 获 lead 批准的最小 hunk）、不改 guard。

---

## 3. 循环 IR（`tile_loop`）设计期望

与 kc-ir task-90 的字段对齐（已通过消息确认，最终以 `notes/xmnpu-p2-tileir-loop.md` 为准）：

```
LoopSpec / TileLoop:
  template: "alu_loop_v1" | "tma_loop_v1"       # 与 guard 模板同名（唯一 supported）
  abi:      "alu_vmem_loop_u64_slot4" | "tma_loop_abi_v1"（候选，未验证）
  count:    {"kind": "u64_argv4", "value": int|None}   # 计数位固定 slot4；value 仅 plan 期常量
            # 注意：编译期常量与运行期长度在 kernel 指令上同构（仍 u64@slot4），
            # kernel canonical key 不包含 count 数值；plan/node hash 才包含
  tiling:   {"width": int, "box_width": int, "rows_per_block": int,
             "row_stride_bytes": int, "in_dtype": ..., "out_dtype": ...,
             "desc_slots": {"a": 0, "b": 2, "c": ?}}
  body:     [ {"op": "tma_load", "src": "a"|"b", "dst": "smem"|..., "slot": ...},
              {"op": "alu", "expr": <TileIR expr 子集>, "sink": ...},
              {"op": "tma_store", "src": ..., "dst": "c", "sink": "epilogue"|"per_iter"} ]
  advance:  {"target": "tma_coord"|"offset_reg"|"none", "delta_bytes": int, "unit": ...}  # 首版占位/待 P-L2a
  predication: {"kind": "none"|"external_nodes"|"tail_box", "tail": ...}  # "mask" 拒绝
  sync:     {"prologue": [...], "per_iter": [...], "epilogue": [...]}  # 符号名，校验受 guard 配方约束
  loop:     {"var": "i", "start": 0, "step": 1, "depth": 0}   # 嵌套首版仅 depth=0 单循环
```

**校验规则（IR 层，fail-closed）**：
1. `template` 只允许 `alu_loop_v1`（且仅当 `abi="alu_vmem_loop_u64_slot4"`、无 TMA op）或
   `tma_loop_v1`（仅当 P-L2a 已通过且 guard 契约登记的 `abi`；否则 `validate()` 就报
   `E_LOOP_UNVERIFIED`，生成器不可达）。
2. `count.kind` 只允许 `u64_argv4`（slot 固定 4）；任何其它 slot/来源（slot 8、u32 len+dummy）
   直接 `E_LOOP_COUNT_SLOT`（kc-asm 已证失败）。
3. `body` 的 op 顺序在 `tma_loop_v1` 中必须匹配 P-L2a 已验证序列；`tma_store sink="per_iter"`
   在 P-L2a 证明前拒绝（`E_LOOP_SYNC_UNVERIFIED`）。
4. `sync` 只接受 guard 模板登记的符号配方；出现 `sync7`/`sync3` 仅允许 epilogue 位置；
   禁止中段 `sync(1,7)/(2,3)`（P-L1 教训）。
5. `predication.kind == "mask"` 拒绝；`tail_box` 仅允许 compile-time 静态尾块且需探针；
   首版只允许 `none` / `external_nodes`（外部节点/行切分，沿用现有 box 截断/row_fallback）。
6. `box_width <= 512`、`width <= 512`（宽行由外部列向 tile 处理）、`rows_per_block >= 1`、
   `row_stride_bytes` 受 TMA 步长字段位宽/对齐约束（≤65535，具体单位以 kc-asm 语义表为准；
   a/c 行别名需 16B 对齐（E_ROW_ALIGN 同类规则））。
7. 嵌套循环首版 `len(loops) <= 1`；编译期 `serial`（tilegen `loops_mode="expand"`）保持现状，
   不经 guard 模板、不产生回边。
8. 与 `row_fallback` 互斥：同一 `tile_pointwise` 节点不得同时 `row_fallback: True` 和 `loop=...`；
   `loop` 字段为显式 opt-in。

**canonical key / 命名**：
- kernel ELF key 包含：template、abi、dtypes、body op 序列与表达式归一化形、box_width、
  `advance` 形式、sync 配方、desc_slots 布局、predication 形式；**不包含** count 数值、
  buffer VA、buffer 长度、节点 id、plan 参数值。
- 与现有 `canonical_func_key`（tile_pointwise）分域命名（例如 `loop_<template>_<hash>`），避免
  与真实 `tile_<hash>` 冲突；node dict 新增 `loop=` 元信息，GC 的 plan 行仍沿用
  `node <id> <elf> <kernel> args... extra...` 协议。

**对 kc-ir task-90 的具体反馈**（已消息发出）：
- `arg_u64_slot` 只能是 4；descriptor slots 必须显式（3 desc 与 count 冲突）；
- `const_int` 也走 u64@slot4，kernel hash 不需 count 值；
- `tma_store per_iter`、循环内 sync7/sync3、TMA `advance` 在 P-L2a 前均标 pending 并拒绝；
- `tail_policy` 增 `external_nodes`（沿用已验证行切分），`tail_box` 待验证，`mask` 拒绝；
- guard contract 输出 `tma_loop_v1` + plan_args 契约（desc slots/u64@slot4/sync 配方）。

---

## 4. 生成后端设计（`tools/xmnpu_tileir_loopgen.py`，Step 1 起）

### 4.1 编译管线

```
TileProgram / TileEmit (loops_mode="expand" 保持现有)
        │
        ├─ loops_mode="alu_kernel"  ──► LoopIR (template=alu_loop_v1)  ──► AluLoopEmitter
        │                                   │
        │                                   ├─ emit body words（复用 TileIR ALU/CVT 配方）
        │                                   ├─ stock copyKernel 计数循环骨架（P-M1 同构）
        │                                   └─ ELF bytes + plan args + interpret（numpy 参考）
        │
        └─ loops_mode="tma_kernel"  ──► LoopIR (template=tma_loop_v1)  ──► TmaLoopEmitter
                                            （P-L2a 未过：supports=False 抛出 E_LOOP_UNVERIFIED，
                                              不产生任何 ELF/回边；P-L2a 通过后按语义表实现）
```

- **入口**：`compile_tile_loop(prog_or_ir, template=None) -> LoopEmit`；
  `LoopEmit` 包含 `program`, `template`, `func`, `elf_bytes`, `elf_name`, `sha256`,
  `kernel_name`, `plan_args`（对应 `arg=` 串列表）, `extra`（`block=... dispatch=... ...`）,
  `interpret(inputs) -> dict`、`canonical_key`、`diagnostics`。
  不写临时文件；确定性（同 IR → 同 ELF 字节/SHA）。
- **与 GC 的边界**：首版只提供库 API 与自测（CLI `--selftest`），不接入 `xmnpu_graph_compiler.py`；
  Step 3 才在 GC TILE 分支增加 `TO.node_loop(...)` 最小 hunk（先读最新文件、协调 kc-ir/kc-asm）。
- **与 kc-ir 模块边界**：kc-ir 的 `xmnpu_tileir_loop.py` 负责 parse/serialize/validate/canonical key；
  loopgen import 它做验证/哈希，不重复实现 IR 校验；若 kc-ir 未就绪，loopgen 仅用其稳定 API
  测试桩，不私自改其文件。

### 4.2 `alu_loop_v1`（档 A，Step 1 可做）

**已验证骨架（P-M1-loop，48 words，sha `6502085d…22ba2`）**：
- `pre_prologue`（3w）：`movi_v(4,0); movi_v(12,1.0); sync`（每 block 一次）；
- stock copyKernel 前缀/循环骨架（words 3..19，含 word11 `d02/13 reg=fa low=0x6004` 读 u64@slot4、
  word12..19 流/条件初始化、word20 循环体入口）；
- 循环体：VMEM load (`800/00`) → `pre_store` ALU（P-M1：`v4 += v12`、sync、`512/00 v4→v0`）→
  VMEM store (`820/00`)；
- 循环 tail（words 26..33）：`d02/06` 流读（copyKernel 专用）、`d02/13 0xc004` 更新 s250、
  `d4c/02 reg=fa` 回跳；
- epilogue（word34..35）：`d00/21 reg=f7`、`d40/01 EXIT`；尾部 NOP 到 128B 对齐。

**生成规则/限制（首版）**：
- **仅允许与 P-M1 完全同构的指令模板**：固定前缀/骨架（从 `tools/xmnpu_kernels_asm.py` 的
  `copykernel_asm` 构造器重建，逐字节可验证）；可变的只有 `pre_prologue`/`pre_store` 的
  ALU 序列（复用 TileIR v1 表达式子集：f32 add/mul/relu/min/max/neg/abs 及常量 immediate/CVT）。
- `abi/args`：`make_arg([0,2,4], dtype=3)`（out@slot0、in@slot2、count u64@slot4）；
  plan `arg=ptr:...` + `arg=u64:N`；`block=128/...` 默认沿用 P-M1，仅在 guard 模板允许的
  参数网格内变化（P-M1 只验 `block=128,1,1 dispatch=1,1,1 traversal=1`、`len=8` → 泛化前必须
  先有 guard 负例/新模板与探针；**生成器默认只对白名单内的 (len,block) 组合放行，其余报错**）。
- **寄存器约定**：沿用 P-M1：v4 累加/状态、v12 常量、v0 store 偏移（`512/00` 计算），
  prologue/ALU 不得覆盖循环骨架使用的标量流寄存器（copyKernel 骨架内 s4/s0/s2/s250/s247 等
  由骨架独占；生成器对硅片寄存器的分配表在代码里固定并做静态冲突检查）。
- **计数/边界**：`len`（u64@slot4）由骨架自动控制循环次数；VMEM 侧越界行为未验证（P-M1 只有
  len=8、buffer 4096B）。首版限制：`len <= buffer_len/4` 由 plan/参考检查；尾部字节保持零填充
  （与 P-M1 一致），不承诺任意 len 截断/多行。
- **不支持**：TMA、多行/多列地址推进、动态 predication、多个循环（嵌套）、归约；
  这些留给 `tma_loop_v1` 或现有 `tile_pointwise`/`row_fallback`/`tile_reduce`。
- **guard 需求**：`alu_loop_v1` 结构契约（建议由 kc-guard2 基于 P-M1 精确 word 模板收紧）：
  固定 prefix/loop-tail/epilogue 字模；允许 body 仅含 VMEM load/store + 已批准 ALU/CVT/sync
  配方；禁止任意新的 `d00`/分支；分支目标必须指向循环入口、计数初始化/更新必须为
  `d02/13` 槽 4 配方；meta/arg 必须匹配 `make_arg([0,2,4], dtype=3)`；SHA 白名单流程；
  负例覆盖非法 count slot、自造 d00、错误回跳目标、非批准 sync。

### 4.3 `tma_loop_v1`（档 B，Step 2，待 P-L2a）

**设计目标**：一个 block 在一个内核体内循环 `count` 次，每轮做 TMA load → ALU → TMA store
（或多 tile/多行），`dispatch` 不再逐行增加；减少 plan 节点（目标：DemoAdd 占多数的逐点
多行从 R 节点→ceil(R/rpb) 节点）。

**阻塞项与候选（P-L2a 需回答）**：
1. **ABI/槽位**：
   - count 必须 `u64@slot4`；TMA v1 的 C 槽（slot4）冲突。
   - 候选 A（3 TMA + count）：`arg=[0x0300,0x0302,0x0304,0x0306]`（A@0、B@2、count@4、C@6），
     C 绑定 `c00/50 low=0x806` + `c00/20 low=0x20806`（仿 stock C 绑定改 slot 6；未验证）。
   - 候选 B（2 描述符 + count）：少一个操作数/输出经共享窗口；需新绑定/窗口映射（未验证）。
   - 候选 C（compile-time count）：仍可能走 copyKernel 风格计数（需从流/常量生成），SLP；
     但 `d02/13` 固定读 word4 的约束是否允许常量流需探针。
   → IR 中必须显式 `abi`/`desc_slots`，未列入已验证集合的 `abi` 一律验证失败。
2. **TMA 坐标/偏移推进**：每轮把 A/B/C 的行坐标或 `a00/a20` 的偏移推进 `delta`；
   可能机制（按 kc-asm 语义表确认，不得猜测）：描述符内坐标字段更新、`d00` 寄存器
   算术更新、`d02` 流重读、或每轮固定 `movi/add` + `a00`/`a20` 的寄存器偏移。
   P-L2a 必须给出最小（例如 count=2、1 block、A→ALU→C 或 A/B→ALU→C、2 行）的精确 word 序列
   与真机结果；在确认前 loopgen `advance` 只接受 `"none"`（静态）或拒绝。
3. **sync 位置**：已验证的单 pass 配方：prologue 绑定/加载 → `sync(1,4)` → ALU →（末段）
   `sync(1,7)`+`sync(2,3)` → suffix store。循环内是否需要每轮 load-wait/store 同步、以及
   `sync` 是否可在循环中重复，P-L2a 必须给出语义与反例分析（stale/RAW/flush 风险）。
4. **store sink**：`epilogue`（循环只更新 shared C 窗口，末段一次 store）与 `per_iter`
   （每轮 store 到 GMEM）风险不同；P-L1 的失败表明 TMA store 只能由 suffix 收尾，
   因此首版 `tma_loop_v1` 只考虑 `epilogue` 语义（循环迭代在 shared/寄存器累积/分段
   shared 偏移，最后 suffix store 一次），除非 P-L2a 证明 `per_iter` 可行。

> **P-L2a 更新（kc-asm 11:25 落盘，`tools/xmnpu_p2_tmaloop.py` / `notes/xmnpu-p2-tmaloop.md`）**：
> 上述候选按 P-L2a 实证修正：
> - **ABI 采用 2 描述符 + count@slot4**：A@slot0 / C@slot2（`k_arg=[0x0300,0x0302,0x0304]`，
>   与 v1 ABI 同 sreg32/vreg16/dsmem128/control 0x2630/mode 0x18/info 7）；不再设计 3 TMA +
>   count 的冲突 ABI；3 描述符循环需另探针。绑定：A c00/50 low=0x800 s16 + c00/20 low=0x20800 v0；
>   C 0x802 s16 + 0x20802 v2；窗口假设 A=0x0/C=0x2000 未真机验证。
> - **`d4c/06` 是 stock 固定段终止 marker**，不是分支/屏障，也不是循环结束必需；循环尾用
>   `d02/13 0xc004` + `d4c/02` 回跳，末轮落出后 `SYNC7(1,0,0,7)`+`SYNC3(2,0,0,3)` → `d00/21`→EXIT；
>   循环体不生成 `d4c/06`；循环内 `d02/06`（VMEM 指针流专用）禁止；`d02/13` 可与 TMA 共存待 P-L2a。
> - **每轮 TMA 同步配方**：`a00`(f32 T=4 偏移 vreg, low=0x04104000) → `d60/01 b5l=4` →
>   f32 ALU（`602/01` v1=v1+1.0）→ `d60/01 b5l=1` → 偏移推进（`602/14` v4/v5 += 2048）→
>   `a20`(T=0, v0=C 偏移, low=0x04100000)；每轮不再加 SYNC7/SYNC3；`tma_loop_v1` 初版
>   `sink=epilogue`，单 pass 单 body，advance 仅 ALU 偏移 vreg（+delta_bytes/iter），
>   不允许重载描述符/多描述符。
> - 当前状态：P-L2a 仅离线落盘（本地 246 checks PASS）；guard strict 因 `d60/01 b5l=4`
>   未登记待 kc-guard2 契约，真机待 lead 窗口。`tma_loop_v1` 在 P-L2a 真机 PASS 与 guard
>   模板前仍 `supports()=False` / `E_TMA_LOOP_UNVERIFIED`。

> **P-L2a 12:16 真机 FAIL 与根因（12:37 更新，task-93）**：冻结探针输出 c 全零（runner 健康、
> rc=0/StreamSync=0/DeviceSync=0）。离线根因：探针只做了 `c00/50`+`c00/20` 描述符绑定便直接
> `a00/a20`，缺少 stock DemoAdd / `t_add_f32_512` 的每描述符 setup/config 块（`d20/01`、
> `d00/23`、`d60/02 b5l=1`、`d00/20`、`d00/21`、`702/01`、`502/00`(OP50)、`702/04`、
> `d20/00` 等；`c00/30` 属其他内核的 8B 描述符槽装载，DemoAdd/`t_add_f32_512` 不用）以及
> `f00`（A/B load 发射）与 `f10`（C store 发射）触发；`a00/a20` 只是 SMEM 窗口↔vreg 搬运，
> 没有 `f00` 时 A 窗口读 0、没有 `f10` 时 C 窗口不回写 GMEM。另注意 stock 3-desc ABI 把 slot4
> 留给 C 描述符，与 `count u64@slot4` 冲突，v2 必须明确 ABI 取舍（2 desc + count@slot4 需给出
> 逐字 stock 对应 recipe；或 3 desc + count 放 u32 槽 6/7/8 未验证）。task-93（kc-asm P-L2a v2，
> 完整 TMA setup，新目录 `artifacts/xmnpu/p2tmaloop_v2/`）进行中；本侧待其设计做只读逐指令复核。
> `tma_loop_v1` 仍 fail-closed：`TMA_LOOP_VERIFIED=False`、`supports()=False`、
> `E_TMA_LOOP_UNVERIFIED`，草稿生成器仅 `allow_unverified=True` 离线复现失败冻结字节；
> 详见 `notes/xmnpu-p2-loopgen.md` §11。

**生成器接口（P-L2a 后实现）**：
- `TmaLoopEmitter`：按 kc-asm 语义表生成 prologue（3 个 TMA 绑定/描述符读取 + 计数初始化）、
  循环体（每轮 TMA 指令 + ALU + 偏移推进 + 同步）、tail（`d02/13 0xc004` + `d4c/02` 回跳）、
  epilogue（`sync7+sync3` + stock suffix store）；复用 TileIR 的 ALU/CVT 表达式发射与
  interpret 参考；参数校验覆盖 `box_width<=512`、行对齐、ABI 槽位、尾块策略。
- 测试：先仅 `supports()==False` 的负例/契约测试；P-L2a PASS 后加入 emitter 与本地
  interpret 对拍、plan 冒烟、guard 负例；模型级收益用 `tilegen` 统计（节点数/ELF 数/plan 字节）。

### 4.4 offset/advance 与边界（跨模板约定）

- **编译期循环展开**（`loops_mode="expand"`，现有 `tilegen`）：保持现状，不产生回边/新 ELF；
  可继续用于小规模静态循环；`LoopSpec` 元数据留存但 canonical key 与 plan 不因此变化。
- **内核循环**只用于 P-M1 同构 ALU 路径与 P-L2a 后的 TMA 路径；静态 shape 下尾块按
  **外部节点/行切分** 处理（例如 rows=100、rpb=16 → 6 节点×16 行 + 1 节点×4 行；
  与 kc-ir 建议一致），不引入动态 branch/predication；`tail_box` 仅在 P-L2a 证明 box 尾块
  安全后开放。
- **对齐**：沿用 `E_ROW_ALIGN`（`W*ea%16==0`、`W*ec%16==0`）；TMA 行步长/别名偏移必须满足
  guard 模板与 P-L2a 结论；p/kW 行参沿用 pl1_row_param 证据（非 16B p 别名已验证）。

---

## 5. 与现有 `tile_pointwise` / `row_fallback` 的关系

1. **默认 `tile_pointwise` 不变**：无 `loop=`/无 `row_fallback` 的节点路径与 plan 逐字节不变
   （15 冻结模型 plan sha 必须保持，作为每次改动的硬回归）。
2. **`row_fallback`（已上线）**：GC 按行展开多节点，无需新 ISA/模板；适用于 R 较小或
   P-L2a 未就绪的多行需求；与 `loop` 互斥（同一节点只能选一种）；默认先走 row_fallback。
3. **`alu_loop_v1`**：仅同构生成 + guard 模板后启用；用于状态/重复 ALU 的紧凑循环，
   不作为节点数优化手段。
4. **`tma_loop_v1`**：P-L2a 通过后的节点数主优化；GC 集成后作为 opt-in lowering 选项
   （与 `tile_backend=tileir` 的关系由 kc-ir/lead 决定；默认不改变既有模型 plan sha，直到
   单独开启/放行）。
5. **归约**继续走 `tile_reduce`；不把归约折进 loopgen 首版，避免与现有 reduce 稳定路径冲突。

---

## 6. 测试计划

### 6.1 本地（不触设备）
- `tools/test_xmnpu_tileir_loop.py`（kc-ir，task-90）：合法/非法 loop IR、count slot、desc slots、
  sync 配方、predication 拒绝、canonical key 与既有 v1 不冲突（plan sha 不变）。
- `tools/test_xmnpu_tileir_loopgen.py`（kc-elem，实现时）：
  1. **回归冻结**：默认 15 模型 `--dry-run` plan sha+bytes 与 P4 报告 15/15 一致；既有
     tileir_ops/tilegen/rowfallback/p2_probes/QA 全绿；
  2. `alu_loop_v1` 同构生成：从 P-M1 IR 生成 → 逐字节等于 `probe_aluLoopProbe_6502085d...elf`
     （或明确差异仅 module 元数据并记录 sha）；interpret 对 `len=8` 输出 1..8/其余 0；
     负例：count slot≠4、自造 d00、非法回跳目标、非批准 sync、多循环/嵌套、TMA op 混入；
  3. `tma_loop_v1`：P-L2a 未就绪前 `supports=False`（明确 `E_LOOP_UNVERIFIED`）；
     P-L2a 通过后：合法/非法 ABI/desc slots/advance/sink/tail 用例、box>512 拒绝、
     中段 sync7/sync3 拒绝、与 row_fallback 互斥；
  4. plan 片段生成：节点 `loop=` 元信息、args 串（TMA 3 描述符+u32/u64），节点/ELF 去重；
  5. 模型级统计（dry-run）：对 DemoAdd 多行 shape 比较 row_fallback vs loopgen 节点数/字节
     （仅统计，不改变默认计划）。
- guard：`xmnpu_preflight.py --template-policy` 对生成 ELF/plan 负例/正例（P-L2a 前不产出可
  上机 ELF）。

### 6.2 真机（每项单独 lead 窗口 + 持锁/timeout/健康检查/单次）
- 先决：kc-guard2 模板复核 + ELF SHA 入册 + lead 放行；P-L2a（kc-asm）先于 `tma_loop_v1`。
- `alu_loop_v1` 若只在 P-M1 同构范围内：优先复用 P-M1 已验证 ELF/参数；若泛化 len/block/
  表达式，需新 guard 模板 + 单独最小探针（单次），失败立即停并回退到 row_fallback/静态。
- `tma_loop_v1`：P-L2a 最小探针 → emitter 生成的 1 block×count=2 探针 → 多行小 shape
  （如 R=16,W=64 或 W=256）→ 模型集成；每步记录 `device_*.log`、out sha/bit-exact、健康、
  耗时/inst/launch。
- 设备纪律继续：`.devlock` flock、`su -c`、`timeout`、不写系统分区、boot_id/root/uptime
  前后核对、失败不重试。

---

## 7. guard 契约需求（提给 kc-guard2）

1. **`alu_loop_v1`**（建议在 P-L2a 前先落，不阻塞当前模型）：
   - 固定 prefix/loop-tail/epilogue 字模（基于 P-M1 48w 与 copyKernel 配方），只允许
     `pre_prologue`/body ALU 钩子变化；
   - 计数：`d02/13` low `0x6004`/`0xc004`、`d4c/02 reg=fa` 回跳到循环体入口、`d44/02 reg=f7`
     早退目标固定；禁止任何其它 `d00`/未批准控制流；
   - sync 仅允许 P-M1 配方；meta `abi/info/arg` 精确（`arg=000302030403` 等）；
   - 负例：slot≠4、非法分支/目标、自造 d00、非批准 sync、错误 meta、混入 TMA。
2. **`tma_loop_v1`**（P-L2a 语义表确认后）：
   - stock prefix/suffix 固定位、允许的 TMA 绑定/描述符槽位（候选 `[0x0300,0x0302,0x0304,0x0306]`）、
     `count u64@slot4`、循环 tail word 模、回跳目标；
   - 循环内 TMA load/store 顺序与 sync 位置（只允许 P-L2a 验证的序列）；
   - `epilogue` 收尾固定 `sync7+sync3` + stock suffix `d4c/06`，禁止中段出现；
   - plan args 契约（descriptor slots、u32 槽、u64 len/count）、box≤512、对齐/行步长校验；
   - 负例：per_iter 未验证、中段 sync7/3、count 非 slot4、多描述符超白名单、多 pass 形态。
3. **白名单流程不变**：新 ELF SHA 交 kc-guard2 复核入册/模板；无模板的探针仅限单次 lead 窗口。
   GC row_fallback 新 ELF **已入册**（kc-guard2 10:54 §9.33）：`9028b0fa…83e7`→
   `tileir_pointwise_v1`、`c87ec569…51e9`→`tileir_pointwise_v1_rowparam`、`170d58ef…11b8`→
   仅 REVIEWED（template-policy FAIL 4 codes，waiver only；与 c31 同边界）。
4. **kc-guard2 对 loopgen 设计的评审（§9.34）**：接受 `tile_loop`/`alu_loop_v1`/`tma_loop_v1`
   两层命名；首版 `alu_loop_v1` 严格固定 P-M1 48w 骨架/长度，仅允许已批准的 body ALU 钩子与
   pre_prologue 常量；若允许 hook 变长必须动态校验 `d4c/02` target==body 入口、`d44/02`
   target==epilogue，且只允许骨架内 d00；`tma_loop_v1` 在 P-L2a 前 `supports()=False` 报
   `E_LOOP_UNVERIFIED`；负例清单见 `notes/xmnpu-guard.md` §9.34。

---

## 8. 里程碑与协作接口

| 阶段 | 内容 | Owner | 依赖/验收 |
|---|---|---|---|
| D0 | 本设计稿评审 | kc-elem → kc-ir/kc-asm/kc-guard2/lead | 评审意见回填本文 §9 |
| S1 | `xmnpu_tileir_loop.py` IR/校验/canonical key + tests | kc-ir | task-90 |
| S2 | `xmnpu_tileir_loopgen.py` 框架 + `alu_loop_v1` 同构生成 + 本地测试 | kc-elem | 新任务（评审后）；guard `alu_loop_v1` 契约评审 |
| S3 | P-L2a 最小 TMA-in-loop 探针 + 语义表 + guard 草案 | kc-asm | task-87；本地 PASS/guard 审阅，真机单独窗口 |
| S4 | `tma_loop_v1` guard 模板 + emitter + 本地测试 | kc-elem/kc-guard2 | S3 PASS + lead 放行 |
| S5 | GC 最小 hunk（opt-in `loop=`）+ 模型级统计/选定模型真机 | kc-elem/kcmodel | 默认 plan sha 不变；guard 入册；lead 放行 |

**协作约定**：`loopgen` 只 import kc-ir 的 `xmnpu_tileir_loop.py` 与纯函数，不并发改共享文件；
对 `tools/xmnpu_tileir.py` 的 ALU 发射器只做必要最小接口（若需新增 helper，先与 kc-ir 协调）；
`tools/xmnpu_p2_probes.py` 归 kc-asm（task-87），本设计不与其并发修改。

---

## 9. 开放问题 / 风险（待评审）

1. **P-L2a 语义未知**：TMA 坐标推进与循环内 sync 是最大风险；若不成立，`tma_loop_v1`
   可能降级为静态多描述符展开（需另开模板与 ABI 研究，见 `loop-research` §4 备选），
   不影响 `row_fallback` 保底路线。
2. **count/描述符槽冲突**：候选 ABI `[0x0300,0x0302,0x0304,0x0306]` 的 C 绑定与窗口映射未验证；
   若 C 绑定/窗口不成立，可能只能做 2 描述符 loop 或暂缓。
3. **ALU loop 泛化边界**：P-M1 只证明 `len=8/block=128` 的固定骨架；不同 block/len/表达式
   在未见新模板前保持受限；`alu_loop_v1` 是否值得为少量 ALU 引入（相对静态展开）需评估
   收益（主要看 ELF 体积/compile 时间，不减少节点数）。
4. **性能数据**：loopgen 减少节点数后的 instantiate/launch/耗时收益需要真机 bench 验证
   （尤其 TMA-in-loop 的流水/同步开销）；在 M2 数据出来前不做性能承诺。
5. **版本/兼容**：`loop=` 字段与 `row_fallback` 的优先级、默认关闭策略、如何与
   `tile_backend=tileir`/`--split-nodes` 交互，需 lead/kc-ir 在 GC 集成阶段定稿。
6. **guard 维护成本**：两个新模板 + SHA 白名单；优先让 `alu_loop_v1` 只覆盖 P-M1 已验形状，
   `tma_loop_v1` 等 P-L2a 后再定，避免一次性开太大模板面。

---

## 10. 附：证据索引

- P-M1-loop 真机 PASS：`notes/xmnpu-p2-probes.md` §4.2、`artifacts/xmnpu/p2probes/device_pm1*`；
  ELF `probe_aluLoopProbe_6502085dd8.elf` sha256 `6502085d…22ba2`（48 words）。
- P-L1 FAIL 归档：`notes/xmnpu-p2-probes.md` §8（v1/v2 均输出 pass0，pass1 未生效；
  stock 727/727 sync7+sync3 紧邻 `d4c/06`）。
- row_fallback 真机 PASS + GC 集成：`notes/xmnpu-p2-rowfallback.md`（§2–§6.2）；
  ELF sha `d3568187…`/`c25b43fb…` 与 GC 封装 sha `9028b0fa…`/`c87ec569…`/`170d58ef…`。
- kc-asm 语义表：`notes/xmnpu-p2-loop-semantics.md`（copyKernel 骨架、d02/13、d4c/02、c00 绑定）。
- kc-ir 接口稿：`notes/xmnpu-p2-tileir-interface.md`（需求/接口 A/B/多行策略）；task-90
  字段以 `notes/xmnpu-p2-tileir-loop.md` 为准（评审时更新）。

---

## 11. 实施记录（S2，task-91，2026-12-22 11:20–11:40）

- **已落盘**：`tools/xmnpu_tileir_loopgen.py`（框架 + `alu_loop_v1` 同构生成 + 静态校验 +
  参考解释器 + LoopBackend + CLI）、`tools/test_xmnpu_tileir_loopgen.py`、`notes/xmnpu-p2-loopgen.md`。
  **未改** GC / tilegen / guard / 既有 plan；`tools/xmnpu_tileir_loop.py`（kc-ir task-90，11:27 落盘）
  接口对齐留待下一步（当前 loopgen 独立 LoopSpec，不与 kc-ir 并发改文件）。
- **默认 ELF 逐字节 = P-M1**：`loop_alu_6502085dd8f7.elf`（48w/384B text/1696B，kernel
  `aluLoopProbe`，module `kc.alu.loop.mida`，k_arg `000302030403`，abi `101000002026000018000000`，
  info `000000000000000004040000`，sha256 `6502085dd8f78a51cc0e60b8126d295fb33d1b1cd29bd849a52f6763d8a22ba2`）。
- **非默认 immediate recipe**：`init_f32=1.0/step_f32=0.5` → `loop_alu_350bd9127601.elf`
  sha `350bd91276010ee8d8955c205aef906aa84f46b4445a337de92d25c7643b39a2`（仅 word0/1 不同，
  其余 46 words 与 P-M1 全同；kernel/module 名不变）。
- **校验器**：`validate_alu_loop_words/elf` 实现 P-M1 48w 固定骨架 + 动态分支目标
  （d44@18→34、d4c@33→20）+ count d02/13 slot4 + meta/arg/abi/info/name + NOP padding；
  负例覆盖 kc-guard2 §9.34 清单。
- **测试**：`test_xmnpu_tileir_loopgen.py` 默认 300 PASS / 0 FAIL；`--full` 316 PASS（15 模型冻结
  plan sha 与 P4 期望一致：13 个 off 默认 + densenet121/googlenet tileir）；`--selftest` 40 checks；
  QA 26/26 PASS。
- **未决**：guard2 `alu_loop_v1` 契约落盘（需新 SHA 入册/模板 + 负例）；P-L2a 真机窗口；
  kc-ir task-90 LoopSpec 适配；S4 `tma_loop_v1` 等 P-L2a PASS。

### S2.1 接口适配与报告隔离（12:00–12:02）
- `xmnpu_tileir_loopgen.py` 接入 kc-ir task-90：`is_kcir_loop/parse_kcir_loop/kcir_loop_status/
  cross_module_contract` + `LoopEmit.kernel_dict/canonical_json/kernel_hash/canonical_key/
  plan_args_dict/guard_contract`（schema `xmnpu-tileir-loop-alu-v1`，独立于
  `xmnpu-tileir-loop-v1`）；`tma_loop_v1` 保持 fail-closed（E_TMA_LOOP_UNVERIFIED）。
- `test_xmnpu_tileir_loopgen.py` 增 kc-ir 互操作测试；`--full` 子进程加 `--no-report
  --report-dir/--work-root` 临时目录 + `models/reports` 快照不变断言（修复 11:36 m1 报告覆盖
  事故）；默认 374 PASS、`--full` 391 PASS，复跑 `models/reports` 93 文件不变。
