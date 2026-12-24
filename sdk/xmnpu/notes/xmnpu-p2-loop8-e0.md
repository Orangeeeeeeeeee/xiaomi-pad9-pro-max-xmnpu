# xmnpu P2 loop8 控制/计数语义 E0（纯离线）

> tree: `tree-68568ca40b3dca2a`；Team task-11 / `e0-decode`（owner kc-asm）。
> 写范围：仅本文件。**纯离线**：未触设备、未调用 adb/runner、未 push、未生成新 ELF/plan、未改 guard/源码/已有 notes/artifacts、未 commit、未申请设备窗口。
> 目标：补齐 loop8 所需的 `d44/02`、`d4c/02`、`d02/13`、`d00`/copyKernel 零迭代链语义；证据分为**真机实测 / 静态解码与语料 / 推断 / 未解**。loop8 仍为离线冻结，禁止真机运行。

## 0. 结论摘要

1. **`d44/02` 不是可随意删除的“条件早退”**：真机单变量证据（S1f：static8 仅把 word8 `d44` 改为同长 NOP）把 A 数据通路打坏（全 1.0、37.868 ms）；保留它的 S1c_a/S1d/S1h/S1g 均 PASS。当前只能确定它**必需**，精确条件/副作用语义未解（G-03 邻域）。
2. **`d4c/02` 是循环回边分支**，条件推断依赖 `d02/13` 更新的 s250；**loop8 入口前没有 zero-trip 保护，也没有上界**。`d4c/02` 的精确谓词、`d02/13` 在 0/异常 count 的行为都未验证；不能把“不走回边”当成安全证明。
3. **copyKernel 是已真机验证的 VMEM 零迭代安全先例**：`d02/13 0x6004` 读 u64@slot4 → `d44/02` 在 len==0 时跳到 epilogue（len=0 out 全 0x55）；但它完全不是 TMA 内核，不能直接外推到 TMA 循环。
4. **`d02/13` 的计数必须占参数流 word4（u64@slot4）**：改 slot8 或把 word5 置非零已出现 `StreamSync=14`；`0x6004`（初值）和 `0xc004`（循环尾/续值）在 stock 语料中仅 copyKernel 成对出现，stock 的 TMA 内核与 `d02/13` 交集为 0。
5. **S1g 的 PASS 只证明了很窄的一点**：保留 word8 `d44`，在 A_SETUP 之后的 word35 插入 `d02/13 0x6004`（无循环、无回边、计划 count=0），8 行静态 A/C 通路仍正确。它不证明 count 非零、循环、zero-trip 或 `d02/13` 的计算语义。
6. **允许运行时计数 TMA 循环仍缺关键语义、边界/零点保护、循环体配方与 guard 模板**。最小下一实验 E1 应是 **VMEM 计数循环（复用 stock 早退链）的零迭代/有界计数探针**，不是 TMA 循环；E1 设计/契约草案见 §6（不执行）。

### 0.1 证据分层、置信度与反例

| 结论 | 类别 | 置信度 | 反例 / 适用边界 |
|---|---|---|---|
| word8 `d44` 在 static8 TMA 静态 A/C 通路中必需（改 NOP 导致全 1.0） | **真机单变量实测**（S1f vs static8） | 高（限该骨架） | S1f FAIL；S1c_b 的 count-read 替换同样 FAIL；不能外推到其它前缀或证明具体副作用 |
| 保留 word8 `d44` 的 static8/S1g/AB1a/AB1b 及 AB2a（d44@12/75）输出正确 | **真机单窗实测** | 高 | 均是独立单窗证据；失败历史（旧 tma_loop/S1c/S1f）说明不能跨骨架外推 |
| copyKernel len=0 经 `d44/02` 跳到 epilogue、输出保持 0x55 | **真机实测**（copyKernel VMEM） | 高（限该 VMEM 内核） | 反例：slot8/u32+dummy 等参数形态 StreamSync=14；无 TMA 版本先例 |
| `d02/13 0x6004` 在 copyKernel word8 读 u64@slot4，word8 u64 放错位置/高位非零会失败 | **真机反例 + 静态解码** | 高（ABI 约束）/中（精确语义） | `notes/xmnpu-param-abi.md:16-18,72-76`；S1g 的 count 固定 0 未证非零行为 |
| S1g 仅证 A_SETUP 后插 `d02/13` 不破坏静态 A/C 8 行通路 | **真机单窗实测** | 高（限定 count=0、无回边） | 未证循环/回边/非零 count/count<8 输出；不可作 TMA 循环安全证据 |
| `d4c/02 reg=fa` 是循环回边、条件是“s250 非零”推断 | **静态解码 + 语料观测/推断** | 中（目标数据 OOB=0 高；谓词/宽度未直接实测） | `loop8` 无 zero-trip、无上界；`d4c/02` 精确谓词、0 时行为未验证（G-03/G-04） |
| `d4c/06` 恒为精确 marker，按 fallthrough 处理 | **静态语料 + guard 策略** | 高（语料形状）/低（硬件语义） | 不是条件分支，不能代替 d44；旧 `TMA_LOOP_V1` 仍不允许；G-03 |
| `d02/13` 在 0/满/异常 count 下的行为 | **未验证/未知** | 低 | 没有直接真机实验；禁止在 TMA 上试探；现有 copyKernel 只覆盖 len=0/1/8 且 VMEM |
| 运行时计数 TMA 循环目前不得放行 | **基于实测失败 + 静态缺证的安全结论** | 高（阻断门） | 不是“证明永不可以用”，而是“证据不足 + 无 guard 模板”；loop8 未登记、未真机运行 |

## 1. 证据来源与扫描口径

只读引用的主要文件（sha256 以磁盘复算为准）：

| 文件 | 用途 |
|---|---|
| `notes/xmnpu-p2-loop8-analysis.md` | loop8 布局、四个阻断项、E0–E4 建议（`:14-21`, `:57-81`, `:109-126`, `:133-138`, `:175-197`） |
| `notes/xmnpu-p2-gemm-static.md` | S1c/S1d/S1f/S1g/S1h/S1i 真机表与机制（`:503-517`, `:524-571`, `:665-683`, `:1095-1127`） |
| `notes/xmnpu-p2-loop-semantics.md` | copyKernel 32-word 布局、slot4/u64 硬约束、d00/d02/d4c 边界（`:8-32`, `:36-40`, `:65-72`） |
| `notes/xmnpu-isa-ctrl-sync.md` | 分支字段/PC 基址、无 delay slot 语料、d4c/06 与 d60 变体（`:38-90`, `:94-154`, `:204-210`） |
| `notes/xmnpu-isa-vmem-alu.md` | copyKernel 反汇编、d44/d4c 探针、d00/d02 语义边界（`:143-147`, `:204-241`, `:390-393`） |
| `notes/xmnpu-isa-draft.md` | 分支基址历史争议、d00 epilogue、未决项（`:212-224`, `:240`, `:283-284`） |
| `notes/xmnpu-asm.md` | copyKernel 早退设备证据与 d44 目标必须随插入更新（`:195-216`, `:244`） |
| `notes/xmnpu-param-abi.md` | slot4 u64 要求、StreamSync=14 反例（`:16-18`, `:47-49`, `:72-76`, `:136-137`） |
| `notes/xmnpu-p2-gemm-ab1.md`, `notes/xmnpu-p2-gemm-ab1b.md`, `notes/xmnpu-p2-gemm-ab2.md` | AB1a/AB1b/AB2a 对 stock 前缀和 d44 的保留策略（`:89`, `:114-115` / `:12`, `:122`, `:148` / `:15`, `:104-107`, `:231-233`） |

本次离线语料统计（686 个 stock kernel 的快照口径，引自 `notes/xmnpu-isa-ctrl-sync.md:20-29` 与本会话只读扫描）：

- 分支：`d44/02` 11,938、`d4c/02` 14,050、`d54/02` 3,661；全部 29,649 条 `targets_oob=0`（`:51-53`）。
- `d44/02` 观测形状：`reg=0xf7`、`b5l=0xf`、`low[31:20]=0`（`:51`）。
- `d4c/02` 观测 `reg∈{f6,f7,fa}`、`b5l=0xf`；`d4c/06` 恒为精确 word `0xd4c00f0600000000`，其前一条恒为 `sync7` 或 `sync3`（`:52`, `:84-87`）。
- stock 语料中 573 个 TMA 内核，与含 `d02/13` 的 64 个内核**交集为 0**（`notes/xmnpu-p2-gemm-static.md:548`；同一扫描口径见 `notes/xmnpu-p2-loop8-analysis.md:16`, `:128-131`）。`0x6004`/`0xc004` 配对只见于 copyKernel 家族。

> 语料口径边界：这些是“存在性/形状/邻域”统计，不是硬件语义证明；`d4c/06`、`d44/04`、`d60` 非 verified 变体仍是 G-03/G-04 policy 未决项。

## 2. 逐问回答

### Q1：`d44/02` 的字段、副作用、与 load descriptor/prefix 的关系；为何 S1g/AB1a/AB1b/AB2a 保留；替代形式？

**字段（静态解码，高置信形状）**

- 编码样例：`d44f7f0200000017`（stock unary/static8 word8）与 `d44f7f0200000018`（C 清理早退）；`d4c`/`d44`/`d54` b4=02 的通用字段：`op=bits[63:52]`、`reg=bits[51:44]`、`b5l=bits[43:40]`、`b4=bits[39:32]`、`low=bits[31:0]`、`imm=sign_extend20(low[19:0])`（`notes/xmnpu-isa-ctrl-sync.md:38-45`；`low[19:0]` 使用有符号 20-bit，`low[31:20]=0`）。
- `d44/02` 的 `reg=0xf7`（s247 条件）、`b5l=0xf`、`b4=0x02`；`imm` 为 PC 相对 word 位移。当前 `tools/xmnpu_decode.py` 的 `branch_target()` 按 `target_index = index + s20(imm)` 计算（“PC 基址”），与 `notes/xmnpu-isa-vmem-alu.md:21-22,180` 的真机探针对齐；`notes/xmnpu-isa-draft.md:212-224` 记录过 next-PC/PC 两种历史口径及探针修正，正式 ISA 定论仍属 G-01 风险提示，但**本任务按已验证的 PC 基址口径**引用 stock 目标。
- stock unary word8：word8 `d44f7f0200000017`（imm=+23）→ word31（`d00f7f21000050f7`，A_SETUP 后的 epilogue/控制词）；word106 `d44f7f0200000018`（+24）→ word130（C 清理后位置）。loop8 对应位置 word8 被 `d02/13 0x6004` 替换，word61 保留 +24 的 d44（`notes/xmnpu-p2-loop8-analysis.md:57-81`）。
- copyKernel word15 `d44f7f020000000d`（imm=+13）→ word28（`d00/21` epilogue），word8 是 `d02/13 0x6004`（`notes/xmnpu-p2-loop-semantics.md:8-27`；本次反汇编见 §3）。即 copyKernel 的 `d44` 晚于 count 读取和 prologue 条件链，而 stock TMA 的 word8 `d44` 位于 A_SETUP 之前。

**已知作用与副作用边界**

- 语料/笔记把 `d44/02`（reg=s247）描述为 `s247` 条件分支；copyKernel 中 len==0 时跳到 epilogue、len=8 时不跳（`notes/xmnpu-asm.md:139-143,203-216`；`notes/xmnpu-isa-vmem-alu.md:143,174,204`）。这是“已观测的早退用途”，不是完整条件语义证明。
- **真机单变量新证据（S1f，2026-12-23 17:58）**：`static8` 与 `S1f` 的 144 个词**只有 word8 不同**（本次 ElF 逐词复核）：
  - static8 word8 = `d44f7f0200000017`（`artifacts/xmnpu/p2tmaloop_v5/probe_ProbeTmaLoopV5Static8F32_61bfad37a3.elf`，SHA `61bfad37a38e5e5a8c14f56db9a8209d43247045590ced9482f29f7fffcf7cde`，以磁盘为准）
  - S1f word8 = `d400000000000000`（合法 NOP），其余 143 词逐词相同；S1f ELF SHA `cecfef5a7fb6e3d8c13322b1f93ef3755cce7e47211558a6b74dfcf31399f777`、plan `4f45f79f…`（`notes/xmnpu-p2-gemm-static.md:589-593`）。
  - S1f 真机 **FAIL**：runner rc=0、launch/sync 37.868 ms，4096 个 f32 全部为 1.0（out SHA `3035aac5…`），而保留 d44 的 static8/S1c_a/S1d/S1h/S1g 均 PASS（`notes/xmnpu-p2-gemm-static.md:672-679`；`static8` 的 PASS：`notes/xmnpu-p2-loop8-analysis.md:90`）。因此 **word8 `d44` 是必需指令；不能把它“只是分支、不跳就无害”作为模型**。
- 为什么 NOP 化会造成全 1.0：S1c_b（word8 换成 count read）同样全 1.0（39.750 ms），二者共同点是 word8 d44 被破坏；结果与 A 窗口未交付数据（`abs(0)+1=1.0`）一致。可确定的是 d44 缺失导致 A 数据通路失败；**不能确定** d44 是否携带握手/同步副作用，或其在流式 load/描述符启动中的时序角色。`d44` 与 load descriptor 没有已解码的显式字段连接（无 descriptor/slot 字段），但与 stock prologue 的 `s247` 条件链以及 A_SETUP 的先后位置强相关（`notes/xmnpu-p2-loop8-analysis.md:101-103,135-138`；`notes/xmnpu-isa-ctrl-sync.md:75-90`）。

**为何 S1g 和 AB 系列保留 d44**

- **S1g**（静态 count-read 隔离）：以已 PASS 的 static8 为基准，保留 word8 stock `d44`，只在 word34 marker 后插入 `d02/13 0x6004`（后续整体 +1、补 NOP 到 160 词；无循环/回边；4 参数 plan）。它在 2026-12-24 08:49 单窗真机 PASS（全 16384 B `x+1`，expected `06d97fbc…`，launch/sync 1.462 ms；`notes/xmnpu-p2-gemm-static.md:1095-1127`）。保留 d44 是**为了不改变已 PASS 的 A_SETUP/前缀这一单变量**，把失败因子限定为“count read 位置”，而不是声称 d44 已被解码。
- **AB1a / AB1b**：复用 stock/S1i 的 0..34 prefix 和 A/C setup，**保留 word8 d44**，无 count read/update、无 `d4c/02` 回边；AB1a（192 词，8×13 行组，T=4/T=9）已于 06:29 单窗 PASS，AB1b（576 词，8×61 行组，T=4/T=9，K=7 静态累加）沿用相同前缀，**保留 word8 d44** 并作为精确契约/负例的一部分（`notes/xmnpu-p2-gemm-ab1.md:89,114-115,242-250`；`notes/xmnpu-p2-gemm-ab1b.md:12,122,148`）。保留原因是：(a) 与已 PASS 的 stock 前缀逐词一致，避免“新 word8 形态”；(b) S1f/S1c_b 已证删除/替换会破坏 TMA A 通路；(c) 静态展开方案不依赖循环，不需要改早退前缀。
- **AB2a**：采用已验证的 3 描述符 `DemoAdd` 前缀，其 **word8 是 load-config**（`60209f2000002101`），不是 d44；**d44 保留在 word12 和 word75**（`notes/xmnpu-p2-gemm-ab2.md:15,104-107,231-233`）。lead 决策以已验证 DemoAdd 前缀为准，不追求字面 word8=d44，但保留该前缀中的两处 d44。因此“AB2a 保留 d44”准确说是**保留 DemoAdd 前缀中的 d44@12/75**，而不是字面 word8。AB2a 已登记并 08:27 单窗 PASS（`notes/xmnpu-p2-gemm-ab2.md:6,7`；本次未重新登记/未触设备）。
  - 字面词（`notes/xmnpu-p2-gemm-ab2.md:271,279`）：word12=`d44f7f0200000026`（imm=+38，按 PC 基址口径→word50）、word75=`d44f7f0200000018`（imm=+24→word99）；这与 AB1a/AB1b/S1g 的 word8=`d44f7f0200000017` 是不同位置的 d44 保留。

**有无替代形式？**

- 已验证可行/不可行：保留原字面及更新后的目标 → 可行（static8/S1g/AB1a/AB1b/AB2a/AB0/S1i 证据）；word8 改 NOP → S1f FAIL；word8 改 `d02/13` count read → S1c_b FAIL。没有任何已验证的替代分支/同步词可替换 word8 d44。
- `d44/04`（`reg=0x64`，low 为负 s32）与 `d4c/06`（精确 marker `d4c00f0600000000`）是不同家族；`d4c/06` 在 guard 中按 fallthrough 处理并被列 G-03，**不能当成 d44 替代**；`d54/02` 是无条件跳转（`reg=0`），未见用于 TMA 早退；`d4c/02` 是依赖 s250 的回边，不是 word8 的安全替代。若未来需要新形式，必须列为 G-03/E4 新探针并逐 SHA 登记，不能从现有语料推演。
- 实务要求：**任何插入/删除 word 后都必须重新计算并验证两处 d44 的 imm 目标**（`notes/xmnpu-asm.md:214-216`；`notes/xmnpu-isa-draft.md:223-224` 给出了 d44@0x78 的目标示例）。loop8 之所以把 word8 d44 替换掉，正是当前首要阻断项（`notes/xmnpu-p2-loop8-analysis.md:14-16`）。

### Q2：`d4c/02` 的精确条件、zero-trip、上界、delay slot；`d4c/06` 是什么？

**字段与观测**

- `d4c/02` 样例：copyKernel word27 `d4cfaf02000ffff6`（`reg=0xfa`，s20=-10）→ word17；loop8 word54 `d4cfaf02000ffff5`（`reg=0xfa`，s20=-11）→ word43；`d4cf7f02...` 等少量 `reg=f7`。全语料 14,050 条，`targets_oob=0`（`notes/xmnpu-isa-ctrl-sync.md:52`；`notes/xmnpu-p2-loop8-analysis.md:73-74`）。
- 字段/目标为 PC 基址：`target_index = idx + s20(low)`；分支后是否执行 slot：**无 delay slot**——语料中 235 条 d54 位于最后一个非 NOP 字、10 条 d54 与 57 条 d4c 后面紧跟 EXIT 等；guard CFG 按无 delay slot 建模（`notes/xmnpu-isa-ctrl-sync.md:61-73,94-105`）。这是当前静态/既有探针口径，正式 ISA 仍是 G-01 风险提示。
- 条件：笔记/解码器将 `d4c/02`（reg=0xfa → s250）称为循环条件分支，**推断**为 `s250 != 0` 时回跳；但 `s250` 的更新由 `d02/13 0xc004` 经流引擎完成，精确谓词、减量时机、零时行为未直接验证（`notes/xmnpu-p2-loop-semantics.md:30-32,36-40`；`notes/xmnpu-isa-vmem-alu.md:174-175,204-205`；`notes/xmnpu-p2-loop8-analysis.md:110-111`）。不能把它写死成 guard/后端已有已验证语义。

**zero-trip、上界、延迟槽**

- **无 zero-trip guard**：loop8 在 word43 循环入口前没有任何条件分支（`conditional_branches_before_loop=[]`）；word8 读 count 后顺序经过 setup 进入 word43，即使 count=0 也至少执行一次循环体。`d4c/02` 在尾部是否立即退出取决于 s250 的实际更新/条件，未验证；**当前不能假定 count=0 会安全退出**（`notes/xmnpu-p2-loop8-analysis.md:109-111`）。
- **无上界**：loop8 的 `v4`/`v5` 偏移每轮加 `0x800`（512×4 B 行 stride，word49/50），没有比较/夹紧/截断；A/C 窗口均为 8 行（A 0x0000..0x3fff、C 0x10000..0x13fff），第 9 次进入时 `v4=0x4000`/`v5=0x14000`，越出窗口；若 count>8，a00/a20 将使用未定义 T 偏移（`notes/xmnpu-p2-loop8-analysis.md:113-116`；loop8 布局见 `:57-81`）。即使 `d4c` 精确条件未来证实为“减到 0 退出”，也仍需在 ELF/plan/guard 层保证 count∈[1,8] 或补零保护。
- **delay slot**：无证据支持 delay slot；语料和 CFG 用无 delay slot 模型，且新增 guard hard 项检查分支 OOB/自环/落入文本（`notes/xmnpu-isa-ctrl-sync.md:61-73,94-105,165-168`）。但 d4c exact return/fallthrough 仍受 G-03/G-04 语义未决限制。

**`d4c/06`**

- 语料中为**精确 word** `0xd4c00f0600000000`（8,381 条，227 ELF；`reg=0`、`b5l=0xf`、`low=0`），不是通用位移分支；其前一条在全部观测中为 `d60/01 b5l=7 low=0`（`d600070100000000`）或 `d60/02 b5l=3 low=0`（`d600030200000000`），否则形式异常（`notes/xmnpu-isa-ctrl-sync.md:84-90`）。
- 真实作用（控制标记/结束/同步占位/其它）**未解**，guard 当前按 fallthrough 处理并报 `ISA_CTRL_UNVERIFIED`（G-03）。loop8 的 word34/57 等均带该 marker；strict guard 的 13 errors 中 2 个即是 d4c/06（另 11 个是 `d60/02 b5l=1` sync），这是 loop8 未登记的直接表现之一（`notes/xmnpu-p2-loop8-analysis.md:45-47`）。
- 与 count==0 的 zero-trip 退出**没有已证关系**：它是固定 marker/fallthrough，既不是条件分支，也不是 copyKernel 的 d44 早退；不得用 `d4c/06` 代替 d44 的早退，也不得根据“stock 中常见”把它升级为已验证。

### Q3：copyKernel 的 d00/s247=6/d44 早退链与 count=0 安全先例有多大适用性？

**已核实布局**（`artifacts/mac-analysis/kernels/elf07_copyKernel.elf`，kernel `copyKernel` 为 32 词；本次加载确认 `kernels[8]`，96 词是前 8 个 scatternd kernel，勿混用）：

逐词记录（本次 MidaElf 只读解包，32 词、96 是误解包对象；后续表格语义标签除 count/d44/d4c/d00/21 外仍属未解或仅观测）：

```text
w0  70000f1000000008  w1  70201f0200000fff  w2  6020013000001100  w3  60200f310000000a
w4  70201f0200000000  w5  60208f2000001100  w6  d2007f0100000000  w7  d2006f0000000007
w8  d02faf1300006004  w9  d200af01ffffffff  w10 d0006f290000700a  w11 d000602000008006
w12 d2008f00000000f7  w13 d0006f2000006008  w14 d20f7f0000000006  w15 d44f7f020000000d
w16 d2006f0100000001  w17 80000f3001000802  w18 d600010100000000  w19 82000f3001000800
w20 d200bf000000000a  w21 d0204f060000a004  w22 d0200f0600006000  w23 d0202f0600006002
w24 d200cf0000000007  w25 d200df0000000007  w26 d02faf130000c004  w27 d4cfaf02000ffff6
w28 d00f7f21000080f7  w29 d400000100000000  w30 d400000000000000  w31 d400000000000000
```

| word | 观测 | 说明 |
|---:|---|---|
| 0–7 | stock prologue | 与 notes 一致 |
| 8 | `d02faf1300006004` | `d02/13` 从 slot4 读 u64 到 s250（循环计数初值） |
| 9 | `d200af01ffffffff` | `d20/01` s10=-1（prologue 条件链的一部分） |
| 10–14 | `d00/...`、`d20/...`（当时只读扫描确认） | 含 `d00/29`、`d00/20`、`d20/00 s8=0xf7`、`d00/20`、`d20/00 s247=6` 等；具体算术语义未解（见 `notes/xmnpu-isa-vmem-alu.md:390-393`、`notes/xmnpu-p2-loop-semantics.md:13-25`） |
| 15 | `d44f7f020000000d` | `d44/02` reg=f7，imm=+13 → word28（epilogue）；len==0 时跳过循环体 |
| 16–19 | VMEM load/store 探针体片段（`800/30`、`d60/01`、`820/30` 等） | 用 VMEM 而不是 TMA |
| 20 | `d200bf000000000a` | s11=10 |
| 21–23 | `d02/06` 读参数/指针流（`0xa004/0x6000/0x6002`） | 每轮重读指针；TMA 不需要照搬 |
| 24–25 | s12=7、s13=7 | copyKernel 独有尾部设置 |
| 26 | `d02faf130000c004` | 循环尾计数更新（读 0xc004 到 s250，扣减/推进由流引擎） |
| 27 | `d4cfaf02000ffff6` | `d4c/02` reg=fa，imm=-10 → word17（循环回边） |
| 28 | `d00f7f21000080f7` | `d00/21` epilogue 清理（语义未解） |
| 29 | EXIT | |
| 30–31 | NOP | |

（与 `notes/xmnpu-p2-loop-semantics.md:8-27` 一致；字段边界/计数硬约束见该文件 `:28-40`。）

**真机安全先例**

- len=0：`d44/02` 走目标 word28（epilogue），不进入循环体，输出保持调用方初始化值（out 全 0x55）；len=1/8 正常执行。记录见 `notes/xmnpu-asm.md:203-215` 与 `notes/xmnpu-param-abi.md:16-18,47-49`。这证明 copyKernel 的早退链在**其 VMEM 语境**下安全处理 count=0。
- 硬约束：count/len 必须位于参数流 **word4（slot4）且为 u64**（word4+5，word5=0）。把 len 放到 slot8（改 `0x6008/0xc008`）或 `u32 len@slot4` 后接非零 dummy 已有 `StreamSync=14` 失败记录（`notes/xmnpu-param-abi.md:16-18,72-76`；详见 §Q4）。
- `notes/xmnpu-p2-loop-semantics.md:65-72` 的 P-M1 `aluLoopProbe`（48 词，ELF SHA `6502085dd8f78a51cc0e60b8126d295fb33d1b1cd29bd849a52f6763d8a22ba2`）把 VMEM 计数循环骨架用于 ALU：48 词，含 `d02/13` 读/更新、`d4c/02` 回边；真机单窗 PASS len=8，输出前 8 个 f32 = 1..8。它证明“重建的 VMEM 计数循环 + ALU 体”可运行，但仍未证明 count=0 的独立契约/TMA 循环。
- **不可外推**：copyKernel 是 VMEM（`800/30`、`820/30`、d02/06 指针流），没有 A/C TMA 描述符、f00/f10 setup、a00/a20 或 8 行窗口；其 prefix 在 TMA 语境下的副作用/同步兼容性未知。因此它提供的是“VMEM 早退链先例”，不是 TMA 循环安全证明（`notes/xmnpu-p2-loop8-analysis.md:128-131`；`notes/xmnpu-p2-loop-semantics.md:28-32`）。

### Q4：`d02/13` 在 0/满/异常 count 时行为？`0x6004` 编码；S1g 证明了什么/没证明什么？

**编码与语料事实**

- `d02/13` 字段观测：`op=0xd02, b4=0x13`，**结果寄存器 reg=0xfa（s250）**，`low=0x6004`（初值）/`0xc004`（循环尾/续值），`b5l=0`。`low[15:0]` 是 inline 参数流地址偏移：`0x6000+slot*2` 形式；`0x6004` 对应 word4（u64 word4+word5），`0xc004` 是循环尾部/下一块的计数值（`notes/xmnpu-isa-vmem-alu.md:147,160,204-205,221-241`；`notes/xmnpu-p2-loop8-analysis.md:83-84`）。
- `d02/06` 是读流/地址指针（如 0x6000/0x6002/0xa004），每轮读取会推进/改变指针；`d02/13` 是计数读取/更新；`d02/06` 不能当作 `d02/13` 的计数替代（`notes/xmnpu-isa-vmem-alu.md:147,393`；`notes/xmnpu-p2-loop-semantics.md:21-30`）。
- 全 stock 语料中 573 个 TMA 内核与 64 个含 `d02/13` 内核**交集 0**；`0x6004`/`0xc004` 各只在 copyKernel 家族成对出现。stock TMA 循环使用 `d00` 家族计数/指针（如 `d00/06`、`d00/13`、`d00/14`、`d00/15`），但这些均未解，不能随意复用（`notes/xmnpu-p2-loop8-analysis.md:128-131`；`notes/xmnpu-p2-loop-semantics.md:37-40`）。

**count 为 0 / 满 / 异常时**

- **count=0**：copyKernel 已实测通过 d44 早退跳过循环，输出保持 0x55；这是唯一真机“零迭代”证据，且依赖 d44 链、VMEM 语境。loop8 无入口零检查，count=0 会至少执行一次 body；`d02/13 0xc004` 遇到 0 时是保持、回绕还是其它，以及 `d4c/02` 是否终止，**未验证/未知**；禁止在 TMA 上试探（`notes/xmnpu-p2-loop8-analysis.md:109-111`）。
- **count>8/满/溢出**：无界循环（见 Q2）；u64 计数的上界在 ELF 内没有截断；`v4/v5` 每轮 +0x800，退出条件只可能来自 s250 与 d4c，无法从当前证据保证不发生越界或长循环。不得用真机试 count=0/9/超限。
- **异常/高位**：slot4 必须 u64 且 word5=0。u32@slot4 + dummy 非零、slot8 变体均已有 `StreamSync=14`（`notes/xmnpu-param-abi.md:16-18,72-76`）；因此 `0x6004`/`0xc004` 的 64-bit 连续性/word5=0 是硬 ABI 约束，不是可随意改为 slot8/32-bit 的字段。count 溢出、非对齐流、异常值行为未验证。
- 其他未解：`d02/13` 的精确装载宽度（从 u64 约束推断为 64-bit）、读后 s250 装载/扣减的硬件时序、`0xc004` 与 0x6004+0x6000 的地址生成规则、以及 `d00/29/20/21/06` 等前置/尾随标量链的算术语义均未有完整文档（`notes/xmnpu-p2-loop-semantics.md:36-40`；`notes/xmnpu-param-abi.md:136-137`；`notes/xmnpu-p2-loop8-analysis.md:200-207`）。

**S1g 的真机证据边界（2026-12-24 08:49）**

- 真机单窗 PASS：ELF `517223eddb6fefe1f6e847799cbb20a8b023611e0f838a68b7edf53e27695881`、plan `17513d04e29046989618e98070a20d24acf6c99cabc784f894c0b7d5f0ba8a74`、input `927d0b92…`、expected `06d97fbc…`；输出 16,384/16,384 B 逐字节一致，runner rc=0、launch/sync 1.462 ms、全 8 行 `x+1`（`notes/xmnpu-p2-gemm-static.md:1095-1123`；evidence `artifacts/xmnpu/p2gemm_static/evidence_s1g_20261224_084903/`）。
- 词形：static8（144 词）保留 word8 `d44`，在 word34 `d4c/06` marker 后插入 word35 `d02/13 0x6004`，其余后半整体 +1，补 NOP 到 160 词；无回边、无循环、无 `d02/13 0xc004`；plan 4 参数，slot4/5 为两个 u32:0（即 u64 值 0），A/C box 512×8（`notes/xmnpu-p2-gemm-static.md:567-571,1095-1098`）。
- **证明**：在保留 word8 d44 的静态 8 行 TMA A/C 通路里，把 `d02/13 0x6004` 放在 A_SETUP 之后不破坏正确性；与 S1f（仅 d44→NOP FAIL）和 S1c_b（word8 d44→count 读 FAIL）合起来，说明 S1c_b 的失败可归因于 **word8 d44 被替换/缺失**，而不是“count read 指令本身必然破坏 A 通路”的结论（`notes/xmnpu-p2-gemm-static.md:1119-1127`）。
- **未证明**：count 非零时的行为、`d02/13` 的扣减/更新语义、count=0 的 zero-trip、循环/回边、循环内 a00/a20 单行/偏移重用、`sync7+sync3` 每轮位置、上界保护、以及 TMA 8 行 box 下 count<8 的输出完整性。S1g 是“静态 count-read 隔离”，**不能作为 loop8/TMA 循环安全证据**（`notes/xmnpu-p2-gemm-static.md:1124-1127`）。

### Q5：若要允许有界 TMA 循环，还缺哪些条件？最小 E1 验证什么？E1 契约草案

**目前仍缺（阻断项，均未解/未验证）**

1. **控制语义**：`d44/02` 的精确条件与为何有“必需副作用”；`d4c/02` 的精确谓词（reg/fa）与终止语义；`d02/13 0xc004` 对 s250 的更新/扣减规则，含 0/上界/异常 count；`d00` 家族（copyKernel 前缀中的 `d00/29`、`d00/20`、`d00/21` 以及 TMA stock 的计数词）没有完整算术/同步语义（`notes/xmnpu-isa-ctrl-sync.md:145-154,204-210`；`notes/xmnpu-p2-loop8-analysis.md:20,133-138`）。
2. **有界/零迭代保护**：loop8 入口前无 zero-trip 分支，ELF 内无上界/夹紧；plan 字面 count 不能代替 ELF 静态保护；若允许运行时 count，必须证明 count=0 安全退出、count≤8 不越界，或者在 guard/plan/ELF 中以硬约束钉死 count∈[1,8] 且零值早退（`notes/xmnpu-p2-loop8-analysis.md:108-116`）。
3. **ABI/流布局**：count 固定 u64@slot4+word5=0；禁止 slot8/u32+dummy；TMA 参数（A slot0、C slot2）与 count slot 的绑定要逐字段校验；目前 TMA 与 d02/13 无 stock 先例（`notes/xmnpu-param-abi.md:16-18,72-76,136-137`；`notes/xmnpu-p2-gemm-static.md:548`）。
4. **循环体数据流与同步**：已验证 static8 是静态 8 行展开/A_SETUP 8 行 box + 多个 a00/a20 + row 级 sync 配方；loop8 的单行 a00 T=4 + a20 T=5、单数据 vreg 复用、T 指向每轮递增的偏移 vreg、循环体内 sync4 low0 与 sync7/sync3 的位置，都**没有循环真机证据**；旧 tma_loop_v1 的 store-ready sync 配方也未能复现通过（`notes/xmnpu-p2-loop8-analysis.md:122-126`）。
5. **输出契约**：C TMA box 是 8 行；count<8 时未写 C 行属于未定义残留（除非明确清零/padding）。loop8 参考只定义 count=8 的 `x+1`，count<8 部分不能用旧 expected（`notes/xmnpu-p2-loop8-analysis.md:118-120`；`notes/xmnpu-p2-gemm-static.md:555-556`）。
6. **guard/登记**：loop8 未登记，strict guard 报 13 errors（2×d4c/06、11×sync）；任何 TMA 计数模板不能从 old `TMA_LOOP_CONTRACT` 推导出安全；必须先有 `tma_loop_bounded_v1` 类逐词白名单/负例与精确 SHA 登记（本任务不改 guard、不生成候选）。`TMA_LOOP_V1` 仅是旧失败候选的 exact 契约，不是可用模板（`notes/xmnpu-p2-loop8-analysis.md:45-47,140-159,190`；`notes/xmnpu-p2-loop-semantics.md:44-63`）。

**最小 E1 应验证什么（只做设计）**

- E1 是 **VMEM 计数循环/零迭代早退** 的最小隔离探针，优先复用已真机验证的 stock copyKernel 早退链（15-word prefix，含 `d02/13 0x6004`、s247 链、`d44/02`）与 `d4c/02` 回边，**不引入 TMA/A_SETUP、不引入 a00/a20、不引入 8 行 box、不引入 count>N 上限以外的控件**。目的不是证明 TMA 循环，而是回答：
  1. count=0 时 `d44/02` 是否按契约跳到 epilogue、是否零迭代/无挂死（以输出 canary 未改为判据）；
  2. count=1、count=2（或最小档）时循环是否恰好执行 N 次、输出/长度/hash 是否与预先钉死的期望一致；
  3. 验证 slot4 u64 的一次性读取与尾更新（`0x6004`/`0xc004`）搭配 `d4c/02` 的终止行为（特别是 0 值边界）；
  4. 所有被验证 ELF/plan 的词、参数、目标必须被 guard 逐词白名单/负例覆盖（不靠 waiver）。
- 若复用现有 copyKernel 原始 ELF/plan 仅复核旧证据，则只能更新“已 PASS”的登记材料；如要覆盖 count=0/1/2 的新输出契约，应新建最小 VMEM 探针并重新做纯离线 guard 校验+lead 单窗批准。
- E1 之后才谈 E3（TMA bounded loop）：必须先有 E0 的精确语义、E1 的零迭代/计数 PASS、E3 所需的 sync/cycle 配方证据；loop8 原 ELF 不参与任何阶段（`notes/xmnpu-p2-loop8-analysis.md:171-181`）。

**E1 契约草案（纯设计，不执行；具体 buffer/期望值待 E1 任务定稿）**

- **精确产物 pin**：ELF SHA256、plan SHA256、input/expected SHA256、meta SHA256；任何未登记/改字/复用旧 hash 拒绝；plan 必须绑定该 ELF（`--elf-root` 不能靠 plan waiver 绕过）。（参考 `notes/xmnpu-p2-loop8-analysis.md:146-150`。）
- **形态白名单**：
  - 仅 VMEM；禁止 TMA 描述符/f00/f10/a00/a20/C_SETUP/TMA box 相关字段；禁止多描述符、`d02/06` 指针流之外新增流读取；
  - count 只允许 plan 里的 u64@slot4（word4/word5，word5=0）；允许的测试值先限定 `{0,1,2}`（具体集合由 E1 登记表钉死），拒绝 u64 高位非零、u32+dummy、slot8 变体；
  - 前缀/尾部保留 stock copyKernel 的逐词形状；`d44/02` 的目标必须指向 epilogue/exact 允许目标；`d4c/02` 回边目标固定为循环入口；禁止修改 `d02/13` 的 `0x6004`/`0xc004` 编码、禁止新 d00 家族词；允许的 stock d00 词只用精确字面量白名单；
  - 输出 buffer 大小/初始化 canary/比较范围明确；count=0 期望为 canary 原样，count=N 期望逐字节 pin；不比较未写区域为“通过”。
- **执行前/执行纪律（供 future lead 窗口）**：纯离线测试先过；guard strict 必须 errors=0（不靠 lax/waiver）；仅单次窗口、持 `/data/local/tmp/fsr4_npu/.devlock`、`timeout 30`、前后健康检查（boot_id/uptime/uid）、失败/超时立即停、不重试、不换 variant；由 lead 批准，本 E0 不申请窗口。
- **判定标准（契约草案，供 E1 任务定稿）**：
  - **PASS（每个 count 档）**：runner rc=0、LaunchGraph/StreamSync/DeviceSync 均 0、输出字节数等于声明值且哈希等于预先 pin 的 expected；count=0 时全部输出保持 canary（无部分写），count=1/2 时恰有前 N 个输出单元为参考值、其余保持 canary；执行时间有界（`timeout 30` 内）且前后健康证据一致。
  - **FAIL/立即冻结**：任一哈希/长度/同步错误、任意未写区域被改、超时、设备健康异常或输出越界；不得重试、不得改 count 或换 ELF 后重试。
  - **拒收（不进入真机）**：ELF/plan/meta/input/expected 任一 SHA 不符、出现白名单外的词/参数类型、count 非 u64@slot4 或 word5!=0、guard strict 有 errors/依赖 waiver；静态比较无证据即视为未通过。
- **停止/升级条件**：E1 任一 FAIL/超时即冻结配方并回 E0；E1 PASS 之前不得构造 TMA 计数循环；E1 通过后仍需 E3 的逐迭代 TMA/sync 证据、`d4c/06`/sync 语义与 guard 模板审查（`notes/xmnpu-p2-loop8-analysis.md:171-181,183-192`）。

## 3. 风险与未决（当前状态）

1. **设备安全**：loop8 入口无 zero-trip、无上界；禁止任何真机尝试 count=0 的 TMA 循环（`notes/xmnpu-p2-loop8-analysis.md:109-116,185`）。
2. **d44 副作用未解**：虽然 S1f 已证 NOP 化会破坏 A 通路，但“为什么”仍是 G-03 未决；在理解前不能改 word8/前缀，也不能声称任何新分支形态等价。
3. **跨配方失配**：copyKernel 的 VMEM `d02/13`+`d4c/02` 骨架与 stock TMA 的 `d00` 循环来源不同（交集 0）；移植到 TMA 的兼容性未证。
4. **sync/标记语义**：`d4c/06`（G-03）与 `d60/02 b5l=1` 等（G-04）未验证；loop8 strict 13 errors 不能被解读为“只是格式问题”。
5. **输出完整性**：TMA 8 行 box 与 count<8 的未写行未定义。
6. **证据时效**：语料是 686 个 stock kernel 快照；`DRY` 静态统计不等于硬件行为。所有“已验证”结论均附原始 SHA/evidence；S1e/loop8 仍禁止复用或重试。
7. **未决问题**：`d44/02` 条件与副作用；`d4c/02` 谓词；`d02/13` 0/满/异常行为；`d00` 家族算术/同步；TMA 循环体 a00/a20 偏移与 sync 配方；count<8 C 输出契约；新旧 guard 模板/审查（待 lead/kc-guard 决定）。

## 4. 参考索引（可直接跳转）

- loop8 布局/阻断：`notes/xmnpu-p2-loop8-analysis.md:14-21`、`:57-81`、`:108-126`、`:133-159`、`:171-207`。
- S1 真机结果：`notes/xmnpu-p2-gemm-static.md:503-549`（S1c_a/b/c）、`:563-571`（S1d–S1g 设计）、`:665-683`（S1d/S1f/S1g）、`:1095-1127`（S1g PASS 与边界）。
- copyKernel/计数 ABI：`notes/xmnpu-p2-loop-semantics.md:8-32`、`:36-40`、`:65-72`；`notes/xmnpu-asm.md:195-216`；`notes/xmnpu-param-abi.md:16-18,47-49,72-76,136-137`。
- 分支/同步语料：`notes/xmnpu-isa-ctrl-sync.md:38-105,111-154,165-168,204-210`；`notes/xmnpu-isa-vmem-alu.md:143-147,174-180,204-241,390-393`。
- AB 系列：`notes/xmnpu-p2-gemm-ab1.md:89,114-115,242-250`；`notes/xmnpu-p2-gemm-ab1b.md:12,122,148`；`notes/xmnpu-p2-gemm-ab2.md:15,104-107,231-233`。

> 本文件仅记录 E0 离线结论；不改变任何 ELF/plan 的冻结状态，不改变 guard，不构成任何设备执行批准。
