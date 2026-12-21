# xmnpu 生成式内核控制流 / 同步 / 标量运算 ISA 模式与安全模板（task-51 / kc-codegen-isa）

> 范围（2026-12-21）：**仅主机静态分析、生成器与 guard 扩展；未接触设备、未执行真机探针。**
> 交付：语料模式证据表、两个安全代码模板（`counted_loop_v1` / `tma_pointwise_v1`）及生成器、
> guard 模板契约与测试扩展。相关背景见 `notes/xmnpu-isa-ctrl-sync.md`（task-50）、
> `notes/xmnpu-isa-vmem-alu.md`、`notes/xmnpu-asm.md`、`notes/xmnpu-tileir.md`、
> `notes/xmnpu-tileir-v1.md`、`notes/xmnpu-bcast.md`、`notes/xmnpu-guard.md` §9.13/§9.14。

## 0. 结论摘要（先读）

1. **控制流**：全语料 3,701 个内核、29,649 条分支中只出现三种分支形式
   (`0xd44/0x02`、`0xd4c/0x02`、`0xd54/0x02`)，全部按 `target = idx + sign_extend20(low[19:0])`
   （**当前指令索引基址**，无 delay slot）自洽，且 0 条越界 / 0 条自环。循环回边共 **2,555** 条
   （d54 1,266 + d4c 911 + d44 378），分布在 **579** 个内核（420 个内核含多条回边）。
   这是语料不变量，不是硬件 ISA 定论（G-01 仍保留）。
2. **同步**：`d60` 共 73,982 条；只有 `(op=0xd60, b4=0x01, reg=0, low=0, b5l=0x01)` 的
   20,997 条为 guard 的 `VERIFIED_SYNC`，其余 52,985 条为已知未验证变体。语料观测到 10 组
   `(b4,b5l)` 字段组合，但**不能据此生成新的 sync 模式**（G-04）。
3. **标量/条件**：`0xd00`、`0xd02`、`0xd20` 族（sreg 算术、比较、常量、指针流）在语料中大量出现
   （如 `d00/21` 38,493、`d00/20` 35,601、`d00/23` 28,947、`d02/06` 831、`d02/13` 299），但除
   stock copyKernel / dense / bcast / tileir 已实测子集外，**单条语义与条件谓词并未验证**；
   本 task **不生成任何未验证的 sreg 算术/比较/if-else/嵌套循环/lane 谓词**。
4. **安全模板**（只由已验证骨架 + 已验证/受限配方组成，生成器在 `tools/xmnpu_codegen_patterns.py`）：
   - `counted_loop_v1`：stock copyKernel/fillKernel 计数循环骨架（运行时长度在 arg 槽 4/5，
     stock prologue/guard/loop/epilogue，循环体只允许已验证 VMEM 访存与 canonical sync）。
     生成 `copy_loop_probe.elf`（3 内核×32 words）与 `fill_loop_probe.elf`（3 内核×48 words）。
   - `tma_pointwise_v1`：stock DemoAdd TMA 点式配方（TMA load → `sync(b4=1,b5l=4)` → vector
     compute → TMA store → SYNC7+SYNC3，无循环）；不生成新 TMA ELF，仅以 stock
     `elf22_DemoAddKernel.elf` 为参考并由 guard 模板契约校验 DemoAdd/bcast。
5. **guard 扩展**：`template` 子命令与 `validate_template_words` / `validate_template_elf`；
   所有模板违例使用 `TEMPLATE_*` 码并加入不可豁免集合，既有 `validate_elf`/`validate_plan`/
   `host_constraints` 的 policy waiver 语义与计数**不变**。
6. **设备状态**：按任务要求，本代理**未申请/未执行真机探针**；`codegen_probe/manifest.json`
   明确 `device_probe.status = "not run"`。模板依赖的 stock copyKernel / DemoAdd / bcast 配方
   已有真机历史证据，但本 task 新生成的 probe ELF 自身尚未真机验证。最小探针设计见 §10，
   仅在 lead 放行、持锁 + 单次 + timeout 下执行。

## 1. 语料与可复现性

扫描器：`tools/xmnpu_codegen_patterns.py analyze`（只读；使用
`xmnpu_guard._parse_elf_raw_cached` / `_extract_kernel_raws` 解析 ELF 与 `.k_text.*`，不依赖
pyelftools，不调用 loader/graph compiler）。机器可读快照：
`artifacts/xmnpu/codegen_probe/corpus_patterns.json`（schema `xmnpu.isa_codegen_patterns.v1`）。

2026-12-21 快照统计（`analyze` 输出 `counts`）：

| 项 | 值 | 说明 |
|---|---:|---|
| `files_elf` / `files_parsed` | 254 / 254 | `artifacts/` 全部 `*.elf`（不含生成后新增的 `codegen_probe` 与 `tileir/v1` 15 个 ELF，因 `file_list` 在快照时固定） |
| `parse_errors` | 0 | xnumd 坏节表与无 kernel ELF 由后续提取阶段记为 `kernels_no_text`（2），不产生分支统计 |
| `kernels` | 3,701 | 每个可解析 `.k_text.*` 一条；与 `notes/xmnpu-isa-ctrl-sync.md` §1 一致 |
| `words` | 1,003,616 | 8 B/word；只统计含文本内核 |
| `kernels_with_loops` | 579 | 至少 1 条向后的三种分支 |
| `multi_back_kernels` | 420 | 含 ≥2 条回边 |
| `back_edges` | 2,555 | 全部 backward 分支 |
| `loop_interval_overlap_pairs` | 4,280 | 循环区间两两重叠的粗计数（同一内核可多次计入；不是嵌套结构定理） |

> 与 `notes/xmnpu-isa-ctrl-sync.md` §1 的差异仅来自 `files_parsed` 记账：task-50 把
> `xnumd_elf_rel.elf` 记为解析失败（253 可解析），本扫描器把它记为无可提取文本（254 计数，
> `kernels_no_text=2`）；有效内核数（3,701）与总 word 数完全相同。快照不包含后来新增的
> `artifacts/xmnpu/tileir/v1/*.elf`（15）与 `artifacts/xmnpu/codegen_probe/*.elf`（2）；新增文件
> 后重新运行 `analyze` 会更新计数，测试只校验固定 `file_list` 与快照一致。

复现命令见 §12。

## 2. 控制流模式

### 2.1 三种分支形式与 PC 基址

`xmnpu_guard._decode_word` / `classify_control_word` 与 `xmnpu_decode.decode_word` 的字段解码：
`op=[63:52]`、`reg=[51:44]`、`b5l=[43:40]`、`b4=[39:32]`、`low=[31:0]`；
分支目标 `idx + signed20(low[19:0])`（8 B word 单位，**当前指令为基址**）。语料统计
（`branches`，与 task-50 一致）：

| 形式 | 总数 | 观测字段约束 | forward / backward / target=EXIT |
|---|---:|---|---|
| `0xd44/0x02` | 11,938 | `reg=0xf7`（全部）、`b5l=0xf`、`low[31:20]=0` | 11,560 / 378 / 1 |
| `0xd4c/0x02` | 14,050 | `reg∈{0xf6:510, 0xf7:578, 0xfa:12,962}`、`b5l=0xf` | 13,139 / 911 / 223 |
| `0xd54/0x02` | 3,661 | `reg=0`（全部）、`b5l=0xf` | 2,395 / 1,266 / 0 |

- 所有形式 `self=0`、`oob_low=0`；29,649 条分支没有目标越出文本。
- 无 delay slot 证据（task-50 `notes/xmnpu-isa-ctrl-sync.md` §2.2）：`d54/02` 有 14 条位于最后一个 raw
  word、235 条位于最后非 NOP word；`d54` 后紧跟 `EXIT` 有 10 条、`d4c` 后紧跟 `EXIT` 57 条。
  guard CFG 按无 delay slot 建模；`d54/02` 仍保留 `ISA_CTRL_UNCONFIRMED`，`d44/04`、`d4c/06`
  仍保留 `ISA_CTRL_UNVERIFIED`（均见 `notes/xmnpu-isa-gaps.md` G-01/G-03）。
- 语料中 `d44/02` 仅以 `reg=0xf7` 出现，`d4c/02` 仅以 `reg∈{0xf6,0xf7,0xfa}` 出现，`d54/02`
  字段固定；**不把这些 reg 值解释为通用条件码**。分支条件（`s247`/`s250`/`f6` 等）的精确语义
  特别是 `reg=0xf6` 仅 1 条回边、`reg=0xf7` 同时用于前向/后向，仍属未验证项。

### 2.2 循环回边

- 回边形式/reg 组合（`branches.back_edge_combos`）：
  `d54/02/0x0`: 1,266；`d4c/02/0xfa`: 497；`d4c/02/0xf7`: 413；`d44/02/0xf7`: 378；
  `d4c/02/0xf6`: 1。
- 579 个内核至少含 1 个回边，420 个内核含多条回边；2,555 条回边、4,280 对重叠循环区间。
- 典型 pattern：`d54/02` 无条件跳转本身可构成自循环/布局跳转；`d4c/02` 是 stock copyKernel 的
  循环回边（`notes/xmnpu-asm.md` 的 `d4c/02 reg=0xfa`、`d02/13` 读计数器、`d44/02 reg=0xf7`
  早退 guard 已由 stock copyKernel 子集支持）；原生 `xnnl` 内核出现大量嵌套/多回边，但这是
  **观测现象**，不能作为生成嵌套循环安全性的证据。
- `loop_examples` 样例（JSON）：
  `artifacts/mac-analysis/kernels/elf01_CRRUint8.elf` `CRRUint8` 464 words、2 条回边
  (`target=276, branch=286, d54/02/0`; `target=361, branch=413, d54/02/0`)；`CRRUint8Folded`
  480 words、2 条回边 (276/286, 362/414)。这类布局循环没有已确认的运行时计数语义。

### 2.3 分支前指令上下文（`pred_op_b4_by_form` 前 20 项）

- `d44/02`：`d20/00` 11,296、`d00/22` 642（合计 11,938）。即 `d44` 前绝大多数是 MOVI.S8 之类
  的立即数装载；条件来源寄存器/公式不能由“前一条常见”推断。
- `d4c/02`：`d00/13` 5,793、`d00/15` 3,130、`d00/17` 1,201、`d00/20` 1,013、`d00/11` 951、
  `702/01` 509、`d20/01` 461、`d20/00` 243、`d02/13` 201、`d00/1b` 143、`d00/06` 136、
  `d02/11` 64（另有长尾）。stock copyKernel 使用 `d02/13` 读计数/状态；其余标量算术未验证。
- `d54/02`：`d4c/02` 2,192、`d20/01` 773、`702/01` 195、`d00/21` 146、`d20/00` 115、
  `f10/00` 54、`820/00` 50、`702/04` 18、`a20/00` 16、`a20/50` 11、`f00/00` 10、`d60/00` 9。
  常见“零开销布局/循环结构”，无通用条件语义。
- 结论：这些 predecessor 统计只用于风险分析（如确认哪些形式在原生内核中出现），**不是**条件
  等价类，不足以支持生成 `if/else`、边界判断（`if lane < len`）或 while 嵌套循环。

### 2.4 非分支控制标记 `d44/04` 与 `d4c/06`

- `d44/04` 266 次、`d4c/06` 8,381 次（合计 8,647；`control.markers`）。
- task-50 观测不变量（`notes/xmnpu-isa-ctrl-sync.md` §2.3）：
  - `d44/04` 邻域固定为 `d60/01 b5l=15` → `d60/02 b5l=3` → `d44/04` → `d60/01 b5l=15`
    → `d60/02 b5l=3`（266/266）；字段 `reg=0x64,b5l=0`，low 可变。
  - `d4c/06` 观测均为精确 word `0xd4c00f0600000000`，其前一条 8,381/8,381 为
    `d60/01 b5l=7 low=0`（4,740）或 `d60/02 b5l=3 low=0`（3,641）；本扫描器与 guard 按
    fallthrough 处理 `d4c/06`。
- **不生成**这两个标记的新模式；模板 `tma_pointwise_v1` 只允许 stock 的精确 `d4c/06` 邻域
  （详见 §7），`counted_loop_v1` 不允许任何 `d4c/06`/`d44/04`。语义仍属 G-03。

## 3. 同步（d60）模式

### 3.1 语料变体表

`sync` 统计（`xmnpu_codegen_patterns.py analyze`；`b4,b5l` 完整表，`reg=0`）：

| `(b4,b5l)` | 数量 | low 观测 | guard 状态 |
|---|---:|---|---|
| `(0x00,0x03)` | 4,405 | 仅 0 | known unverified |
| `(0x00,0x08)` | 108 | 仅 0 | known unverified |
| `(0x00,0x0f)` | 22 | 仅 0 | known unverified |
| `(0x01,0x01)` | 21,070 | 0:20,997；其余 73（low=1/2/3/8..15/0xf 各少量） | **仅 low=0 的 20,997 条为 `VERIFIED_SYNC`**；其余 unverified |
| `(0x01,0x04)` | 13,638 | 0:11,856；`0x1000*k`（k=1..15 及 0x11000）共 1,782 | known unverified（TMA 配方观察） |
| `(0x01,0x05)` | 8 | 仅 0 | known unverified |
| `(0x01,0x07)` | 8,452 | 仅 0 | known unverified（TMA SYNC7） |
| `(0x01,0x0f)` | 532 | 仅 0 | known unverified |
| `(0x02,0x01)` | 16,812 | 0:13,470；其余 low=1..15 | known unverified |
| `(0x02,0x03)` | 8,935 | 仅 0 | known unverified（TMA SYNC3） |

- 合计 73,982 条：verified 20,997 + known_unverified 52,985；无 unknown_fields/unknown_variant。
- 唯一 verified 形式由 `xmnpu_guard.VERIFIED_SYNC` 固定为
  `(op=0xd60, b4=0x01, reg=0, low=0, b5l=0x01)`；`classify_sync_word` 返回 `verified` /
  `known_unverified` / `unknown_fields` / `unknown_variant`，后几类报 `ISA_SYNC_*` policy。
- 注意 `(0x01,0x04)` 的 low 高位模式与 TMA tile/块偏移有关，但**作用域/等待集合语义未确认**
  （G-04）；不得把“在 stock DemoAdd 内有效”推广到任意 load/store（stock 配方复用需模板约束）。
- `sync.prev_op_context_top` 见 JSON；常见前置向量/标量操作与 `d60` 上下文不是屏障正确性的证明。

### 3.2 可安全生成的 sync 边界

- **可直接生成**：`canonical sync` = `word(0xd60, b4=0x01, low=0, reg=0, b5l=1)`，仅在已验证骨架内
  按 stock 位置使用（例如 copy/fill 循环的 loop 体内、DemoAdd/bcast 模板配方的固定上下文）。
- **仅限模板**：`tma_pointwise_v1` 契约允许的 sync recipe 集合（`TEMPLATE_TMA_SYNC_RECIPES`）：
  `(b4,b5l)` ∈ `{(1,1), (2,1), (0,3), (2,3), (1,7), (1,4)}`，且 `reg=0`、`low=0`，并且必须出现在
  audit 过的 stock TMA 序列位置（load 后等待 `(1,4)`；store 后紧接 `(1,7)`+`(2,3)`）。
  这是**上下文内允许**，不是把 `(1,4)/(1,7)/(2,3)` 加入全局 `VERIFIED_SYNC`。
- **禁止生成**：其他所有 `d60` 字段组合（尤其带非零 low/reg 的变体、`(0,3)/(2,1)` 等），以及没有
  已验证 semantic basis 的新 TMA sync 配方。guard 仍逐条报 `ISA_SYNC_UNVERIFIED` 并按精确 SHA
  决定是否 waiver；模板检查另加 `TEMPLATE_SYNC` / `TEMPLATE_TMA` 硬错误。

## 4. 标量 / 常量 / 向量运算指令频次与可证边界

`scalar_top`（top 60 见 JSON；下表列 >250 次及关键项）：

| op/b4 | 频次 | 已知角色（仅限已验证子集） |
|---|---:|---|
| `0xd20/0x01` | 94,538 | MOVI.S imm32（stock copy 骨架 stride 常量等） |
| `0xd40/0x00` | 89,012 | NOP |
| `0xd20/0x00` | 72,250 | MOVI.S8 imm8（stock copy guard 置 s8=0xF7 等） |
| `0xd00/0x21` | 38,493 | 标量 ALU 族（语义未解） |
| `0xd00/0x20` | 35,601 | 标量 ALU 族（语义未解） |
| `0xd00/0x23` | 28,947 | 标量 ALU 族（语义未解） |
| `0xd00/0x06` | 11,896 | 标量 ALU 族（语义未解） |
| `0xd00/0x07` | 10,927 | 标量 ALU 族（语义未解） |
| `0xd00/0x13` | 6,710 | 标量 ALU 族（语义未解） |
| `0xd00/0x00` | 4,132 | 标量 ALU 族（语义未解） |
| `0xd00/0x29` | 4,090 | 标量 ALU 族（语义未解） |
| `0xd40/0x01` | 3,701 | EXIT（每内核 1 条） |
| `0xd00/0x15` | 3,443 | 标量 ALU 族（语义未解） |
| `0xd00/0x11` | 3,042 | 标量 ALU 族（语义未解） |
| `0xd20/0x02` | 1,819 | other control/const variant（语料存在，未纳入模板） |
| `0xd00/0x17` | 1,578 | 标量 ALU 族（语义未解） |
| `0xd00/0x22` | 1,457 | 标量 ALU 族（语义未解） |
| `0xd00/0x26` | 885 | 标量 ALU 族（语义未解） |
| `0xd02/0x06` | 831 | pointer/arg stream load（stock copyKernel `0x6000/0x6002`） |
| `0xd34/0x00` | 702 | 标量/控制族（语义未解） |
| `0xd00/0x24` | 678 | 标量 ALU 族（语义未解） |
| `0xd02/0x23` | 614 | 标量/流族（语义未解） |
| `0xd00/0x16` | 531 | 标量 ALU 族（语义未解） |
| `0xd22/0x00` | 525 | 标量族（语义未解） |
| `0xd00/0x02` | 440 | 标量 ALU 族（语义未解） |
| `0xd00/0x14` | 358 | 标量 ALU 族（语义未解） |
| `0xd00/0x1a` | 314 | 标量 ALU 族（语义未解） |
| `0xd00/0x0c` | 302 | 标量 ALU 族（语义未解） |
| `0xd02/0x13` | 299 | loop 计数/状态读（stock copyKernel `0x6004/0xc004`） |
| `0xd00/0x25` | 296 | 标量 ALU 族（语义未解） |
| `0xd02/0x07` | 279 | 标量/流族（语义未解） |
| `0xd00/0x04` | 271 | 标量 ALU 族（语义未解） |
| `0xd44/0x04` | 266 | 上下文标记（未验证，G-03） |

补充（来自已验证 cx 配方，`notes/xmnpu-asm.md` §115 与 `notes/xmnpu-isa-vmem-alu.md`）：
- `0x702/0x02` MOVI.V imm32、`0x602` vector ALU（b4 已验证子操作见 notes §115）、`0x600` f16 对应
  形式、`0x800/0x820` VMEM load/store、TMA `0xa00/0xa20` 及 `0x602/0x33` RAMP 配方、`0x758/0x02`
  等属于已验证/已验证模板配方子集；**不在此处重新推广语义**。
- sreg 占用陷阱（`notes/xmnpu-asm.md`）：stock copyKernel 骨架内 s0(out)，s2(in)，s4/s5(循环计数/流
  状态)，s6(stride)，s7/s10 写即挂死，s1 写入触发 StreamSync；安全可写 s3/s8/s9/s11–s15。
  模板不要求用户写任何 sreg：所有骨架字都固定为 stock 已验证序列。
- **不生成**：任意 `d00` 标量运算（add/sub/cmp/min/max 等）、新 `d20` 常量变体、条件寄存器
  语义（s247/s250/f6 等）、嵌套循环、`if lane < len`、min/max clamp 地址、lane 谓词、任意
  `d4c/02` 条件 class 等。TileIR/编译器若需这些能力，应列入 P2 后续任务并先做真机最小探针。

## 5. 已证 / 推断 / 未知 总表

| 能力 | 状态 | 证据与边界 |
|---|---|---|
| stock copyKernel 计数循环骨架（prologue + early-exit `d44/02` + loop `d4c/02`+`d02/13` + epilogue + canonical sync + VMEM load/store） | 已验证（真机，历史 notes） | `notes/xmnpu-asm.md` §115、§182：copyKernel len=1/8、fill 0xAB、stride2Kernel 等真机通过；本 task `copy_loop_probe.elf`/`fill_loop_probe.elf` 只是把该骨架重新生成并对 f16/f32/u8 参数化，**probe 自身未真机跑** |
| `d44/02` 条件跳转 / `d4c/02` 循环条件 / `d54/02` 无条件跳转，PC 相对无 delay slot | 语料强自洽 + 部分真机（copy 骨架 d44/d4c）；G-01 正式语义未完全确认 | task-50 统计 29,649 条 0 越界；`d54/02` 仍报 `ISA_CTRL_UNCONFIRMED`；不得泛化分支条件 |
| `d44/04`、`d4c/06` | 仅格式/邻域不变量，语义未知（G-03） | task-50 §2.3；模板只允许 stock d4c/06 精确字 + 前邻 SYNC7/SYNC3（tma 模板），不生成新形式 |
| canonical sync `0xd60 b4=1 reg=0 low=0 b5l=1` | 已验证（有限上下文） | `notes/xmnpu-asm.md`；guard `VERIFIED_SYNC` |
| 其它 9 组 sync 变体 / `(1,4)` low 高位 | 语料已知未验证（G-04） | 语料表 §3.1；TMA 模板仅在其 stock 序列上下文内允许固定配方；不进入全局白名单 |
| TMA load/store + wait `(1,4)` + SYNC7 `(1,7)` + SYNC3 `(2,3)` | 仅 stock DemoAdd / bcast / TileIR 配方内有设备证据 | `notes/xmnpu-tileir.md`、`notes/xmnpu-bcast.md`；模板 `tma_pointwise_v1` 限制 metadata/字序列；不推广任意 descriptor/loop |
| `d00/02/13` sreg 算术、比较、条件码、lane 谓词、if-else、嵌套循环 | **未验证**（不生成） | 语料频率高不等于语义已验证；本 task 明确列为未验项（P2 后续） |
| scatter/异步 DMA/multi-block 等 | 未涉及 | 见 `notes/xmnpu-isa-gaps.md`；模板不生成 |

## 6. 安全模板 A：`counted_loop_v1`

### 6.1 语义与布局

- 来源：stock `tools/xmnpu_asm.py:copykernel_asm()` / `COPY_KERNEL_WORDS`（__init__ 32 words =
  prologue 15 + guard `d44` + loop body 3 + loop tail 7 + epilogue/EXIT + 2 NOP）。生成器：
  `tools/xmnpu_codegen_patterns.py::copy_loop_kernel(name, elem_bytes, stride=None)` 与
  `fill_loop_kernel(...)`。
- 参数：`elem_bytes ∈ {1,2,4}` → VMEM b4 ∈ `{0x30,0x50,0x00}`；`stride` 默认 = `elem_bytes`
  （stock copyKernel 规则）；`fill` 的 `value`（u8 0xAB / f16 0x3C00 / f32 0x3F800000）。
- 元数据（`_copy_meta()`）：ABI `make_abi(16, 2, dsmem=0, control_raw=0x2620, mode_raw=0x18)`
  = `100200002026000018000000`；INFO `000000000000000004040000`（`make_info(0x404)`）；
  ARG `000302030403`（`make_arg([0,2,4], dtype=3)`）。文本对齐到 128 B（32 words = 256 B；
  fill 48 words = 384 B）。
- word 布局（copy）：
  - idx 0–14：stock prologue（常量 s0–s2、s7、s8、`d02/13` 等，**原样来自已验证 stock**）；
  - idx 15：`d44/02` forward guard → epilogue（target 由 `copykernel_asm` 标签回填）；
  - idx 16：`d20/01` MOVI.S s6, stride；17–18：VMEM load (v0 ← 0x800 配方) + canonical sync；
    19：VMEM store；20–27：loop tail 7 字（`d20/00` s11、`d02/06`×3、`d20/00` s12/s13、
    `d02/13` 0xc004）+ `d4c/02` back-edge；28：epilogue `d00/21`；29：EXIT；30–31：NOP pad。
  - `fill_loop_kernel` 在 idx 16 后：17 `NOP`（替换 load）、18 canonical sync、19 `movi_v(0,value)`、
    20 canonical sync、21 VMEM store、22–29 loop tail 7 字 + `d4c/02` back-edge、30 epilogue、
    31 EXIT、32–47 NOP pad（共 48 words）。
- `copy_loop_kernel`/`fill_loop_kernel` 是"生成式"的最小验证基础：它们不改写任何未验证标量语义，
  只把 stock 骨架参数化为 `elem_bytes`/`stride`/fill value。**无运行时参数扩展的额外逻辑**：
  运行时长度仍由 runner/调用方通过 `len`（arg 槽 4/5 对应 stock copyKernel 数据布局）提供。

### 6.2 `counted_loop_v1` 契约（由 `validate_template_words/elf` 强制）

模板检查是独立于 SHA waiver 的硬结构检查（全部 `TEMPLATE_*` 不可豁免）：

- 必须恰好 1 条 `d40/01 EXIT`，之后只允许 NOP pad；禁止不可达非 NOP / CFG falloff/self/oob
  （`TEMPLATE_CFG_*`）。
- **骨架字精确**：idx 0–15 必须与 `TEMPLATE_COPY_PREFIX15` 相同；分支目标必须正确指向
  epilogue（可由 `_tp_branch_forms`/CFG 验证）；不允许非 allowed 的 `d54/02`、`d4c/06`、`d44/04`
  等控制字（`TEMPLATE_CONTROL`）。
- **body 形状精确**：idx 16..N 必须匹配 stock 模板中允许的循环体（`copy`：3 word；`fill`：5 word），
  包括 `movi_s(6, elem)`、VMEM load/store 的 b4 与 `d02`/`602`/`820`/`800` 字段、fill 的
  `movi_v(0,value)` 等；违反 → `TEMPLATE_BODY`。
- **sync 仅 canonical**（`(b4=1,low=0,reg=0,b5l=1)`）；其它 sync → `TEMPLATE_SYNC`。
- **未知 op / 未验证向量/标量** → `TEMPLATE_OP`；vreg 索引须在 metadata 声明的 vreg 范围内
  （无 metadata 时无法校验 reg 上界，仅做形状）→ `TEMPLATE_REG`；元数据必须匹配
  `TEMPLATE_COUNTED_ABI/INFO/ARG` → `TEMPLATE_META`；空/对齐/长度非法 → `TEMPLATE_LAYOUT`。
- 模板检查不改变 base guard 对 stock 策略字（`d4c/06` 等）的 policy 报告；对 `counted_loop_v1`
  生成的字合法（无 `d4c/06`/`d44/04`/`d54`/未验证 sync），因此 `validate_elf(strict=True, waiver=False)`
  可 **0 未豁免 errors** 通过（probe ELF 如下）。

### 6.3 生成器与测试

`tools/xmnpu_codegen_patterns.py`:
- `copy_loop_kernel(name=None, elem_bytes=1, stride=None)` / `fill_loop_kernel(...)`
- `probe_kernels()` → `copy_loop_probe.elf` 3 kernels（`copy_loop_u8/f16/f32`）、`fill_loop_probe.elf`
  3 kernels（`fill_loop_u8/f16/f32`）
- `emit_probes(out_dir=PROBE_DIR)` → 写 ELF + manifest.json（确定性；重复 emit 字节一致）
- CLI：`emit-probes [--out-dir]`、`check-probes [--dir]`

模板负例（`tools/test_xmnpu_codegen_patterns.py::TestGuardTemplateContracts`）：
prologue 改位→`TEMPLATE_SKELETON`；body sync 改→`TEMPLATE_SYNC`；stride 改→`TEMPLATE_BODY`；
early-exit target 破坏→`TEMPLATE_SKELETON`；插 `d54/02`→`TEMPLATE_CONTROL`；未知 op→`TEMPLATE_OP`；
store reg 越界→`TEMPLATE_REG`；ABI/info/arg 改→`TEMPLATE_META`；移除 EXIT→`TEMPLATE_CFG_NO_EXIT`；
EXIT 后非 NOP pad→`TEMPLATE_LAYOUT`。

## 7. 安全模板 B：`tma_pointwise_v1`

### 7.1 语义与参考来源

- 参考：设备已验证 stock `artifacts/mac-analysis/kernels/elf22_DemoAddKernel.elf`（sha256
  `fdb457e0fc75d85d6914e2bc4c1115c1a6f72e1e3a08a214b638260217c6aa84`）及按同款模板生成的
  `bcast_f16.elf`（sha256 `5b6e4d87…`，复核见 `notes/xmnpu-guard.md` §9.11）。
- 结构（stock DemoAdd 112 words）：prologue 前 12 words（向量/同步/TMA RAMP 设置），
  TMA load A/B（`a00` + `b4∈{0x50,0x00}`）→ wait sync `(b4=1,b5l=4)` → vector compute
  （`758/02`、`602/14` 等已验证 dense/TMA 配方）→ TMA store（`a20`）→ SYNC7
  （`d60/01 b5l=7 low=0`）→ SYNC3（`d60/02 b5l=3 low=0`）→ `d4c/06` marker，外加 stock 的
  `d44/02` forward guard 与 epilogue + EXIT。
- 本模板**不生成新 ELF**；`tma_pointwise_template_kernel_def(name)` 直接从 stock DemoAdd 读
  words/metadata 并做回归对照。TMA load/store 的 low 必须符合
  `(low>>24)==elem_bytes`、`((low>>16)&0xff)==0x10`，低 16 位为块/偏移（stock A=0, B=0x2000）。

### 7.2 `tma_pointwise_v1` 契约（`tools/xmnpu_guard.py`）

- metadata 必须命中 `TEMPLATE_TMA_ALLOWED_META` 两元组之一（stock DemoAdd 与 bcast/TileIR 的
  ABI/INFO/ARG 形状）；否则 `TEMPLATE_META`。
- 只允许 `a00` TMA load / `a20` TMA store；禁止通用 VMEM `0x800/0x820`（`TEMPLATE_TMA`）；
  TMA load 的 b4 只能 `{0x00(f32), 0x50(f16)}`（不支持 u8/f64 等未验证 TMA 类型）。
- 每次 TMA store 必须：(1) 有已 wait 的 load；(2) b4 与被等待 load 的 b4 集合匹配；
  (3) 紧接 `SYNC7`（`0xd600070100000000`）然后 `SYNC3`（`0xd600030200000000`）；否则
  `TEMPLATE_TMA`。TMA load 必须被 `sync(b4=1,b5l=4)` wait，否则 `TEMPLATE_TMA`。
- sync 必须落在 `TEMPLATE_TMA_SYNC_RECIPES` 且 `reg=0,low=0`；仅在该序列上下文内允许，否则
  `TEMPLATE_SYNC`。`d4c/06` 必须是精确字 `0xD4C00F0600000000` 且前一条为 SYNC7 或 SYNC3
  （`TEMPLATE_CONTROL`）。
- 禁止循环/无条件跳转/标记：`d4c/02`、`d54/02`、`d44/04` → `TEMPLATE_CONTROL`；
  `d44/02` 只允许 stock 字段（`reg=0xf7,b5l=0xf`）且 forward in-range（`TEMPLATE_CONTROL`）。
- 未知 op → `TEMPLATE_OP`；vector/寄存器/字段违反 → `TEMPLATE_REG` / `TEMPLATE_CONTROL`；
  至少 1 load + 1 store（`TEMPLATE_TMA`）。
- 测试负例：去掉 wait、store 后缺 SYNC7+SYNC3、`d44` 反向、破坏 `d4c/06`、删除两个 guard、
  通用 VMEM、TMA b4/描述符 elem 不匹配、未知 op、metadata 改、非法 sync、插 `d54/02` /
  `d4c/02` 等，逐项断言对应 `TEMPLATE_*` 错误。

### 7.3 新 ELF 的边界（与 kc-elem TileIR v1 的关系）

- 15 个 `artifacts/xmnpu/tileir/v1/tile_*.elf`（kc-elem task-48）沿用 stock prefix/suffix 与
  v1 body，**已经按其精确 SHA-256 复核并登记到 `notes/xmnpu-guard.md` §9.14 /
  `REVIEWED_P1_ELF_SHA256`**；本 task 没有把它们自动纳入 `tma_pointwise_v1`（它们含循环/2D/stride、
  且有两函数 ELF；不同契约），也不把 "stock 模板继承" 作为通用豁免规则。其 15 个 sha 均不在
  `TEMPLATE_ELF_CONTRACTS`（除非未来单独审核）。
- TMA 模板仅覆盖单 tile 点式、无循环；需要 loop/2D/stride 的 TMA 内核必须走新的模板契约或
  `counted_loop_v1` 之外的审计流程（待 P2）。

## 8. guard 集成（`tools/xmnpu_guard.py` / `tools/test_xmnpu_guard.py`）

### 8.1 常量与不可豁免集合

- `TEMPLATE_COPY_PREFIX15`、`TEMPLATE_LOOP_TAIL7`、`TEMPLATE_EPILOGUE_WORD`、`TEMPLATE_EXIT_WORD`、
  `TEMPLATE_NOP_WORD`、`TEMPLATE_SYNC_CANON`、`TEMPLATE_SYNC7_WORD`、`TEMPLATE_SYNC3_WORD`、
  `TEMPLATE_VMEM_B4`/`TEMPLATE_B4_ELEM`、`TEMPLATE_COUNTED_*`（ABI/INFO/ARG）。
- `TEMPLATE_TMA_ALLOWED_META`（2 组）、`TEMPLATE_TMA_SYNC_RECIPES`（6 组）、
  `TEMPLATE_TMA_SYNC7_PAIR = {(0x01,0x07),(0x02,0x03)}`、`TEMPLATE_602_VECTOR_B4`。
- `TEMPLATE_CONTRACTS` 仅含 `counted_loop_v1` 与 `tma_pointwise_v1`；
  `TEMPLATE_ELF_CONTRACTS` 精确 SHA→契约表：
  - DemoAdd `fdb457e0…c6aa84` → `tma_pointwise_v1`
  - bcast `5b6e4d87…d8fa7f` → `tma_pointwise_v1`
  - probe copy `f69f361a…744925bc6` → `counted_loop_v1`
  - probe fill `0a3dc247…2310baf3` → `counted_loop_v1`
- 新增 `TEMPLATE_NONWAIVABLE_CODES`（`TEMPLATE_CONTRACT_UNKNOWN`、`TEMPLATE_SHA_UNKNOWN`、
  `TEMPLATE_NAME`、`TEMPLATE_LAYOUT`、`TEMPLATE_META`、`TEMPLATE_SKELETON`、`TEMPLATE_CONTROL`、
  `TEMPLATE_BODY`、`TEMPLATE_SYNC`、`TEMPLATE_TMA`、`TEMPLATE_CFG*`、`TEMPLATE_UNREACHABLE`、
  `TEMPLATE_REG`、`TEMPLATE_OP`、`TEMPLATE_TARGET`），并并入 `NONWAIVABLE_CODES`；
  baseline SHA waiver 不能隐藏模板结构错误。`Report` 类型/`waived_count` 语义不变。

### 8.2 Python API 与 CLI

- `validate_template_words(words, contract, name="kernel", abi_raw=None, info_raw=None, arg_raw=None) -> Report`
  - 只做指令/契约结构检查（无 base ELF policy 检查）；未知合约报 `TEMPLATE_CONTRACT_UNKNOWN`；
    若传 metadata 则校验 `TEMPLATE_META`；`report.kind == "template"`。
- `validate_template_elf(path, contract=None, kernel=None, strict=True, waiver=True) -> Report`
  - 先跑 `validate_elf(path, strict=strict, waiver=waiver)`（base ELF/ISA/ABI/CFG policy + SHA waiver），
    再加模板检查；`contract=None` 按 `TEMPLATE_ELF_CONTRACTS[sha256]` 自动匹配，未知 SHA 报
    `TEMPLATE_SHA_UNKNOWN`（不会因 baseline policy waiver 降级）；`kernel` 指定时只检查该内核，
    未知内核报 `TEMPLATE_NAME`。
- CLI：
  - `xmnpu_guard.py template ELF [--contract counted_loop_v1|tma_pointwise_v1] [--kernel NAME] [--strict] [--no-waiver] [--json [FILE]] [--summary]`
  - `xmnpu_guard.py elf` / `plan` / `scan` / `host` 的既有行为不变。
  - 失败（ERROR）返回非 0；--json 输出 Report dict（含新 Findings）。
- `test_xmnpu_guard.py::TestTemplateContracts` 2 项新增：stock DemoAdd auto lookup/CLI + probe
  strict/no-waiver pass；wrong contract 拒绝。总测试 **65/65 PASS**。
- 既有白名单不变：本次复跑 `test_xmnpu_guard.py` 与 `test_xmnpu_preflight.py` 均通过；新模板
  checks 不改变 `validate_elf` 的既有 waived 统计（详见 §12）。本 task 未修改 `xmnpu_asm.py`/
  `xmnpu_decode.py`/graph compiler/conv 内核库/现有内核 ELF。

## 9. 生成器 / 探针产物 / 快照

### 9.1 `tools/xmnpu_codegen_patterns.py` 模块

- 版本 `1.0`；仅主机；import `xmnpu_asm`, `xmnpu_guard`。
- 常量：`DEMOADD_ELF`、`PROBE_DIR=artifacts/xmnpu/codegen_probe`、`COPY_PROBE_ELF`、
  `FILL_PROBE_ELF`、`CORPUS_JSON`、`MANIFEST_JSON`。
- 生成函数：`_copy_meta()`；`copy_loop_kernel` / `fill_loop_kernel` / `probe_kernels()`;
  `tma_pointwise_template_kernel_def(name="DemoAddKernel")`；`build_probe_elf_bytes`；
  `emit_probes`。
- 分析函数：`analyze_corpus(roots=None, include_probe=False, file_list=None) -> dict`；
  `main()` CLI 子命令 `analyze`, `emit-probes`, `check-probes`。
  - `analyze --root ... --include-probe --file-list corpus.json --out FILE --summary`
    → 写/打印 `xmnpu.isa_codegen_patterns.v1` JSON；`file_list` 固定时只分析该列表。
  - `emit-probes --out-dir DIR` → 写两个 probe ELF + manifest.json 到目录（默认
    `artifacts/xmnpu/codegen_probe`）。
  - `check-probes --dir DIR` → 对 copy/fill probe 用 `validate_template_elf(strict=True,
    waiver=False)`、对 DemoAdd/bcast 用 `strict=True, waiver=True`，所有通过输出
    `TEMPLATE CHECK: PASS`，否则非 0。
- 当前 `corpus_patterns.json` 由 `analyze --out` 生成并固定 254 文件 `file_list`。
  `test_committed_corpus_patterns_fresh_match` 用固定 file_list 重新分析逐项比对（防漂移）。

### 9.2 Probe 产物（`artifacts/xmnpu/codegen_probe/`）

| 文件 | 大小 | SHA-256 | 内核 | 每内核 words/bytes |
|---|---:|---|---|---:|
| `copy_loop_probe.elf` | 2,904 B | `f69f361ae6b45ac52e5e5d13e1b67591d3ceb0e9c21927f2a99ff3f744925bc6` | `copy_loop_u8`/`copy_loop_f16`/`copy_loop_f32` | 32 / 256 |
| `fill_loop_probe.elf` | 3,288 B | `0a3dc247beeb42b447798bd86248c01438ac7ac9716e7c5150255fff2310baf3` | `fill_loop_u8`/`fill_loop_f16`/`fill_loop_f32` | 48 / 384 |

- 三个内核 ABI `100200002026000018000000`、INFO `000000000000000004040000`、
  ARG `000302030403`（与 stock copyKernel 一致，用户 arg 槽 0/2/4）。
- 模块名 `codegen_probe_loop.mida`；probe ELF **未加入** `BASELINE_ELF_SHA256` / guard notes 的
  P1 复核清单（它们 `validate_elf` strict/no-waiver 0 ERROR，故无需 waiver），只在
  `TEMPLATE_ELF_CONTRACTS` 中用于 `template` 自动匹配。
- `manifest.json`（schema `xmnpu.codegen_probe.v1`）记录两个 ELF 的 sha/大小/内核字段/证据、
  `contracts`、以及 `device_probe: {status: "not run", reason: "requires explicit lead approval
  (minimal probe, lock + timeout); ..."}`。
- 确定性：`test_emit_probes_reproducible_in_tempdir` 在临时目录重生成逐字节一致；
  `check-probes` 结果：copy/fill PASS waived=0 errors={}，DemoAdd PASS waived=11，
  bcast PASS waived=33。

## 10. 未实现 / 未验证项与最小真机探针设计（本 task 不执行）

未验证/未生成（后续任务）：
1. `d00`/`d20`/`d02` 标量算术、比较、条件码、sreg 常量 var 的语义与安全寄存器约束；
2. `if lane < len` / min-max-clamp 地址 / 谓词执行 / 任意 if-else；只支持 host 侧 padding 或
   不越界整 tile（既有 `xmnpu_layout_ops`/script 约定）；
3. 嵌套循环 / 多循环体 / 运行时 stride 变化（`counted_loop_v1` 仅单层 stock 计数循环）；
4. TMA 2D/stride/block 切换/多 tile 循环（`tma_pointwise_v1` 仅 stock 单 tile 配方）；
5. `d4c/02 reg=f6`、`reg=f7` 条件语义与 `d44/04` 语义；
6. sync 变体的完整屏障作用域、与 MMA/vector/TMA 的等待集合（G-04）；
7. scatter / 异步 DMA / multi-block / 多 kernel 调度（见 `notes/xmnpu-isa-gaps.md`）。

**最小真机探针设计（待 lead 放行；本代理未运行任何 adb/设备命令）**：
- 目的：验证 `counted_loop_v1` 的 probe ELF 在真机上与预期逐字节一致（f32/f16/u8 的 copy/fill，
  len=0/1/8/`N`，stride=elem_bytes 与单测 get=2*elem_bytes 可选），并验证 stock d4c/06
  / TMA 配方未被本次生成器改变（DemoAdd/bcast 历史已过，不必重复）。
- 前置：先 `preflight` 静态 PASS + 主机全量 guard/preflight/codegen 测试通过 + lead 放行 +
  设备 `su -c id` 探活 + 持 `/data/local/tmp/fsr4_npu/.devlock`；最小数据（≤2 KiB）；单次执行、
  `timeout 20`；异常立即停，不重试；执行完清理 `/data/local/tmp` 临时输出并 `log`。
- 不做的探针：任何未验证 sync 变体、未验证标量 ALU/分支条件、嵌套循环、无界循环。
- 任何设备级异常（StreamSync/DeviceSync≠0、异常输出、设备重启/root 丢失）立即停止并上报 lead；
  不重试、不刷机、不改系统分区。

## 11. 已知限制 / 假阳性 / 风险

1. **语料不是 ISA 证明**：分支基址/delay-slot/同步作用域均保留 G-01/G-03/G-04；模板只是把
   已验证序列限定得更严，不新增架构断言。
2. **`counted_loop_v1` 依赖 stock copyKernel 的寄存器/参数约定**：s0/s2/s4/s5/s6/s7/s10/s1 等
   被骨架占用，调用方/模板使用者不得在 body 随意写 sreg；guard 模板锁定骨架字 + 禁止未知 op，
   但参数 ABI 语义（arg 槽 0/2/4）仍由 runner/loader 合约保证。
3. **`tma_pointwise_v1` 只接受两种 metadata 组合与固定 sync 配方**；bcast 3 个内核与 DemoAdd
   单内核可通过；u8 TMA / 2D TMA / 多 load-store 流水未涵盖。TileIR v1 的 15 个 ELF 走精确
   SHA 复核（§9.14 guard notes）；task-55 另加**显式启用**的 `tileir_pointwise_v1` 结构契约
   （`--template-policy`，默认关闭，不改变既有 SHA 行为），覆盖 v1 pointwise 当前语法（§9.15 guard notes）。
4. **guard 模板检查是结构/字级检查**，不是完整模拟器：它不证明边界计算/数值语义，也不替代
   `host_constraints`（后者检查 loader 文本布局/grid/资源配额，独立 API/CLI，不套用 policy waiver）。
5. **SHAs 精确绑定**：生成器/模板字表/元数据任何改动都会改变 probe ELF SHA，`TEMPLATE_ELF_CONTRACTS`
   自动失配（正确行为）；需按 §9.5 重新生成、复核、更新文档常量。不要用通配/按文件名豁免。
6. **本 task 写范围外的必要同步**：为处理 kc-elem 的 task-48 请求，已在本代理前序工作之外更新
   `tools/xmnpu_guard.py`/`tools/test_xmnpu_guard.py`/`notes/xmnpu-guard.md`（§3.1 计数 + §9.14），
   并新增本文件的 task-51 交付；未修改 graph compiler/conv 内核库/ELF 内核。详见 §13。
7. **`corpus_patterns.json` 固定快照**不包含后来新增的 `tileir/v1` 与 `codegen_probe` ELF；新增
   产物后重跑 `analyze` 会得到更大计数，不应当作回归失败（测试以固定 file_list 对比）。
8. **无设备验证**：probe ELF 与模板仅在主机静态通过；manifest 明示 `device_probe.status="not run"`。
9. **结构合法 ≠ 数值正确**：kc-ir 2026-12-21 19:52 单节点复现了 stock `convSplitHW` 在特定几何
   （f16 K3 pad1 C64 OC64 H16/28 W56）的静默错误输出（见 `notes/xmnpu-conv-geometry.md`）。
   任何模板/SHA 白名单都不能单独作为数值安全证明；后续 unsafe convSplitHW 几何静态拦截规则见
   `notes/xmnpu-guard.md`（待接入）。

## 12. 复现命令与本次验证结果（2026-12-21）

```bash
cd "/vol1/1000/DeepSeek 工作区/小米Pad项目"
PY=tools/mlvenv/bin/python

# 生成器/分析器/契约测试（13 项）
$PY tools/test_xmnpu_codegen_patterns.py
# 模板自检（strict/no-waiver on probe ELFs; waiver on DemoAdd/bcast）
$PY tools/xmnpu_codegen_patterns.py check-probes
# 单独模板契约检查
$PY tools/xmnpu_codegen_patterns.py emit-probes
$PY tools/xmnpu_guard.py template artifacts/xmnpu/codegen_probe/copy_loop_probe.elf --summary
$PY tools/xmnpu_guard.py template artifacts/xmnpu/codegen_probe/fill_loop_probe.elf --summary
$PY tools/xmnpu_guard.py template artifacts/mac-analysis/kernels/elf22_DemoAddKernel.elf --summary
$PY tools/xmnpu_guard.py template artifacts/xmnpu/kernels/bcast_f16.elf --summary
# 语料分析（固定 file_list → 与 corpus_patterns.json 对比）
$PY tools/xmnpu_codegen_patterns.py analyze --summary
# 回归
$PY tools/test_xmnpu_guard.py        # 71 tests (含 TestTileirV1Policy 5 + reduce whitelist 1)
$PY tools/test_xmnpu_preflight.py    # 19 tests (含 TestTileirPolicy 2)
$PY artifacts/xmnpu/qa/run_local_tests.py   # 本地 QA 26 项

# task-55 结构模板 policy（opt-in；默认仍按 SHA 白名单）
$PY tools/xmnpu_guard.py elf artifacts/xmnpu/tileir/v1/tile_14688a7f55ad.elf \
    --no-waiver --template-policy --summary
$PY tools/xmnpu_guard.py template artifacts/xmnpu/tileir/v1/tile_14688a7f55ad.elf \
    --contract tileir_pointwise_v1 --no-waiver --summary
```

已验证记录（本 task 主机结果）：
- `tools/test_xmnpu_codegen_patterns.py`：**13/13 PASS**（generator/analyzer/template contract）。
- `tools/xmnpu_codegen_patterns.py check-probes`：`TEMPLATE CHECK: PASS`（copy/fill waived=0；
  DemoAdd waived=11；bcast waived=33）。
- `tools/test_xmnpu_guard.py`：**65/65 PASS**（task-50 62 项 + tileir v1 1 项 + template 2 项；
  前置 kc-elem v1 whitelist 见 §13/`notes/xmnpu-guard.md` §9.14）。
- `tools/test_xmnpu_preflight.py`：**17/17 PASS**。
- task-55 更新（19:55）：`tools/test_xmnpu_guard.py` 70/70 PASS、`tools/test_xmnpu_preflight.py`
  19/19 PASS；15 个 v1 ELF 在 `--template-policy --no-waiver` 下全部通过（不加 SHA 豁免），
  `tileir_pointwise_v1` 对 6+ 类结构负例均报非豁免 `TEMPLATE_*` ERROR；DemoAdd/bcast/CVT 型等
  共享前缀的 stock 模板不被误识别为 v1。
- task-56 复核追加（20:02）：TileIR reduce 14 个 ELF 按精确 SHA 登记（`REVIEWED_P1_ELF_SHA256`
  43→57，`BASELINE_ELF_SHA256` 224→238），`tools/test_xmnpu_guard.py` **71/71 PASS**；
  详见 `notes/xmnpu-guard.md` §9.16。
- 语料分析：`files_elf=254, files_parsed=254, kernels=3701, words=1003616, loops=579,
  multi_back=420, back_edges=2555, overlap_pairs=4280, branches.total=29649
  (forward=27094, backward=2555, self=0, oob_low=0), sync.total=73982
  (verified=20997, known_unverified=52985)`。
- 模板 probe strict/no-waiver：`copy_loop_probe.elf` 与 `fill_loop_probe.elf` 均
  `validate_template_elf(..., strict=True, waiver=False)` ok、`waived_count=0`、无 `TEMPLATE_*`；
  `validate_elf(..., strict=True, waiver=False)` 对这些 ELF 也无 ERROR（生成时不依赖 SHA waiver）。
- 未执行：任何 adb/设备/真机探针；未运行 `--device` 用例；`device_probe.status="not run"`。

## 13. 范围外但仍在本代理工作内的变更（kc-elem task-48 请求）

kc-elem 在 17:04（task-48）请求把 `artifacts/xmnpu/tileir/v1/` 的 15 个 `tile_*.elf` 按精确
SHA-256 加入复核白名单。按 `notes/xmnpu-guard.md` §9.5/§9.14 已处理：
- 独立复现：`test_xmnpu_tileir_ops.py --emit-elf /tmp/kc_tileir_v1_repro` 生成 15 个 ELF 与仓库
  逐字节相同；`--local-only` 22/22 PASS；无设备操作。
- `validate_elf(strict=True, waiver=False)`：15 个各仅 2 类 policy（`ISA_CTRL_UNVERIFIED` 为 stock
  `d4c/06`；`ISA_SYNC_UNVERIFIED` 为 stock/TMA 配方形式）+ INFO `CFG_SEMANTICS_ASSUMPTION`；
  无 hard/CFG/ABI 错误；逐文件 waived=sync+ctrl，合计 `(sync,ctrl,waived)=(146,32,178)`。
- 15 个精确 SHA 已加入 `tools/xmnpu_guard.py::REVIEWED_P1_ELF_SHA256`（并入 `BASELINE_ELF_SHA256`，
  总数 224；`REVIEWED_P1_ELF_SHA256` 43），`notes/xmnpu-guard.md` §3.1 已更新并新增 §9.14；
  `tools/test_xmnpu_guard.py` 新增 `test_reviewed_p1_tileir_v1_elfs`（无通配豁免，精确 SHA）。
- 核对结果：`xmnpu_preflight.py artifacts/xmnpu/tileir/v1 --allow-waiver --summary` → PASS
  targets=15, waived=178；无豁免 → FAIL（`ISA_CTRL_UNVERIFIED x32, ISA_SYNC_UNVERIFIED x146`）。
- 注：kc-elem 原说明称 "v1 正文 sync 仅已验证形式、guard findings 全部来自 stock prefix/suffix"；
  实测不准确（body 含未验证的 `(1,4)/(1,7)/(2,3)` 配方形式，stock prefix/suffix 也含未验证变体），
  已在 §9.14 记录并在给 kc-elem 的回复中纠正；登记依据仅为精确 SHA + 实测/设备证据，不引入
  模板继承豁免，不将这些 sync 加入 `VERIFIED_SYNC`。

## 14. 交付文件与证据索引

- `notes/xmnpu-isa-codegen-patterns.md`（本文件）
- `tools/xmnpu_codegen_patterns.py`（分析器 + 安全模板生成器）
- `tools/test_xmnpu_codegen_patterns.py`（13 项）
- `artifacts/xmnpu/codegen_probe/copy_loop_probe.elf`、`fill_loop_probe.elf`、`manifest.json`、
  `corpus_patterns.json`
- `tools/xmnpu_guard.py`（模板契约 + `template` CLI + task-48 v1 精确 SHA 登记）
- `tools/test_xmnpu_guard.py`（65 项，含 `TestTemplateContracts` 2 项、tileir v1 1 项）
- task-55 追加：`tools/xmnpu_guard.py`/`tools/xmnpu_preflight.py` 的 `template_policy` 路径、
  `tools/test_xmnpu_guard.py` 的 `TestTileirV1Policy` 5 项、`tools/test_xmnpu_preflight.py` 的
  `TestTileirPolicy` 2 项、`notes/xmnpu-guard.md` §9.15；task-56 reduce 14 个 ELF 精确 SHA
  登记（`notes/xmnpu-guard.md` §9.16，`TestReviewedP1.test_reviewed_p1_tileir_reduce_elfs`）。
- `notes/xmnpu-guard.md`（§3.1 计数、§9.14 v1 复核；历史 §9.13 已有 host/template 背景）
- 关联但未由本 task 修改：`notes/xmnpu-isa-ctrl-sync.md`、`notes/xmnpu-asm.md`、
  `notes/xmnpu-tileir-v1.md`、`notes/xmnpu-guard.md` 旧章节、`tools/xmnpu_tileir_ops.py`、
  `tools/test_xmnpu_tileir_ops.py`、graph compiler/conv 内核库/已有内核 ELF。
